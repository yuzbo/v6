"""A normalized six-dimensional posterior with conditional rational-quadratic spline couplings."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .batched_physics import DTYPE, MU_EARTH_M3_S2, state_scale
from .reprojection import build_los_frame


def standard_normal_log_prob(z):
    return -0.5 * (z.square() + math.log(2 * math.pi)).sum(-1)


def _knots(logits, bound):
    # Linear tails preserve support over the entire real line. A machine-scale
    # minimum width prevents coincident knots in the working precision.
    eps = torch.finfo(logits.dtype).eps * 8
    fractions = logits.softmax(-1) * (1 - logits.shape[-1] * eps) + eps
    inside = fractions.cumsum(-1)[..., :-1] * (2 * bound) - bound
    edge = torch.full_like(logits[..., :1], bound)
    return torch.cat((-edge, inside, edge), dim=-1)


def monotone_spline(value, raw, bins, *, inverse=False, bound=4.0):
    """C1 scalar bijection, analytic inverse and log derivative (Durkan et al., 2019)."""
    shift, log_scale = raw[..., 0], torch.asinh(raw[..., 1])
    xk = _knots(raw[..., 2 : 2 + bins], bound)
    yk = _knots(raw[..., 2 + bins : 2 + 2 * bins], bound)
    inner = torch.asinh(raw[..., 2 + 2 * bins :]).exp()
    edge = torch.ones_like(xk[..., :1])
    slopes = torch.cat((edge, inner, edge), dim=-1)
    v = (value - shift) * (-log_scale).exp() if inverse else value
    # Selecting a bin is piecewise constant; values and first derivatives agree at its edges.
    grid = yk if inverse else xk
    index = (v.unsqueeze(-1) >= grid[..., 1:-1]).sum(-1, keepdim=True)

    def take(table, offset=0):
        return table.gather(-1, index + offset).squeeze(-1)

    x0, y0 = take(xk), take(yk)
    width, height = take(xk, 1) - x0, take(yk, 1) - y0
    d0, d1 = take(slopes), take(slopes, 1)
    secant = height / width
    bend = d0 + d1 - 2 * secant
    inside = (v >= -bound) & (v <= bound)
    if inverse:
        y = ((v - y0) / height).clamp(0, 1)
        a = y * bend + secant - d0
        b = d0 - y * bend
        c = -secant * y
        disc = (b.square() - 4 * a * c).clamp_min(0).sqrt()
        # The two equivalent roots avoid cancellation when b is negative.
        small = torch.finfo(v.dtype).tiny
        t = torch.where(
            b >= 0,
            -2 * c / (b + disc).clamp_min(small),
            (-b + disc) / (2 * torch.where(a > 0, a, torch.ones_like(a))),
        )
        t = t.clamp(0, 1)
    else:
        t = ((v - x0) / width).clamp(0, 1)
    cross = t * (1 - t)
    denom = secant + bend * cross
    derivative = (
        secant.square() * (d1 * t.square() + 2 * secant * cross + d0 * (1 - t).square()) / denom.square()
    )
    ld = torch.where(inside, derivative.log(), 0.0) + log_scale
    if inverse:
        return torch.where(inside, x0 + t * width, v), -ld
    y = y0 + height * (secant * t.square() + d0 * cross) / denom
    return torch.where(inside, y, v) * log_scale.exp() + shift, ld


class ConditionalOrbitWarp(nn.Module):
    """Complementary three-coordinate couplings; zero track shape is the identity."""

    def __init__(self, bins=8, hidden=32, dtype=DTYPE):
        super().__init__()
        self.bins = bins
        self.coefficients = 3 * bins + 1
        self.shape_size = 6 * self.coefficients
        self.conditioners = nn.ModuleList(
            nn.Sequential(
                nn.Linear(3, hidden, dtype=dtype),
                nn.SiLU(),
                nn.Linear(hidden, 3 * self.coefficients, dtype=dtype),
            )
            for _ in range(2)
        )
        for net in self.conditioners:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        self.register_buffer("order", torch.tensor([0, 2, 4, 1, 3, 5]))
        self.register_buffer("undo_order", torch.tensor([0, 3, 1, 4, 2, 5]))

    def map(self, value, shape, *, inverse=False):
        if value.shape[-1] != 6 or shape.shape[-1] != self.shape_size:
            raise ValueError("Expected six coordinates and the track's spline coefficients")
        left, right = value.index_select(-1, self.order).chunk(2, dim=-1)
        raw = shape.unflatten(-1, (2, 3, self.coefficients))
        ld = value.new_zeros(value.shape[:-1])
        for layer in (1, 0) if inverse else (0, 1):
            active, fixed = (left, right) if layer == 0 else (right, left)
            modulation = self.conditioners[layer](torch.asinh(fixed)).unflatten(-1, (3, self.coefficients))
            params = raw[..., layer, :, :] * (1 + modulation.tanh())
            active, log_jac = monotone_spline(active, params, self.bins, inverse=inverse)
            if layer == 0:
                left = active
            else:
                right = active
            ld = ld + log_jac.sum(-1)
        return torch.cat((left, right), dim=-1).index_select(-1, self.undo_order), ld

    def log_prob(self, value, shape):
        z, ld = self.map(value, shape, inverse=True)
        return standard_normal_log_prob(z) + ld

    def velocity(self, at, tau, old, new):
        """Eulerian velocity of the residual path T(z; old + tau*(new-old))."""
        direction = new - old
        shape = old + tau * direction
        base, _ = self.map(at, shape, inverse=True)
        _, velocity = torch.func.jvp(
            lambda a: self.map(base, a)[0], (shape,), (direction.expand_as(shape),)
        )
        return velocity


@dataclass(frozen=True)
class WarpedOrbitPosterior:
    """Normalized 6D continuous orbit density.

    Standard affine chart: x_SI = center + D root T(z; shape).
    When ray_prior is provided: x_SI = ray_prior.transform(T(z; shape)), preserving exact
    heavy-tail positive slant range and negative specific energy support (E < 0) without
    Gaussianization leakage.
    """

    center: Tensor
    root: Tensor
    shape: Tensor
    warp: ConditionalOrbitWarp
    ray_prior: ContinuousRayPrior | None = None

    @property
    def scale(self):
        return state_scale(device=self.center.device, dtype=self.center.dtype)

    def standardize(self, x):
        y = (x - self.center) / self.scale
        return torch.linalg.solve(self.root, y.reshape(-1, 6).T).T.reshape_as(y)

    def from_chart(self, coordinates):
        return self.center + self.scale * (coordinates @ self.root.T)

    def transform(self, z):
        y, ld = self.warp.map(z, self.shape)
        if self.ray_prior is not None:
            x, ld_ray = self.ray_prior.transform(y)
            return x, ld + ld_ray
        return self.from_chart(y), ld + self.log_affine_volume()

    def inverse(self, x):
        if self.ray_prior is not None:
            y, inv_ray = self.ray_prior.inverse(x)
            z, inv_w = self.warp.map(y, self.shape, inverse=True)
            inv_total = torch.where(torch.isfinite(inv_ray), inv_ray + inv_w, inv_ray)
            return z, inv_total
        z, ld = self.warp.map(self.standardize(x), self.shape, inverse=True)
        return z, ld - self.log_affine_volume()

    def log_affine_volume(self):
        return torch.linalg.slogdet(self.root).logabsdet + self.scale.log().sum()

    def log_prob(self, x):
        z, ld = self.inverse(x)
        return torch.where(
            torch.isfinite(ld),
            standard_normal_log_prob(z) + ld,
            torch.full_like(ld, -torch.inf),
        )

    def sample(self, count, *, generator=None):
        z = torch.randn((count, 6), dtype=self.center.dtype, device=self.center.device, generator=generator)
        return self.transform(z)[0]

    def moments(self, nodes):
        if self.ray_prior is not None:
            states, _ = self.transform(nodes)
            mean = states.mean(0)
            offsets = states - mean
            return mean, offsets.T @ offsets / len(states)
        # Center in chart space before converting large ECI components back to SI.
        y, _ = self.warp.map(nodes, self.shape)
        mean = y.mean(0)
        offsets = ((y - mean) @ self.root.T) * self.scale
        return self.from_chart(mean), offsets.T @ offsets / len(y)

    def detached(self):
        return WarpedOrbitPosterior(
            self.center.detach(),
            self.root.detach(),
            self.shape.detach(),
            self.warp,
            self.ray_prior,
        )


@dataclass(frozen=True)
class ContinuousRayPrior:
    """Closed-form normalizable 6D continuous ray-prior bijection (no external Gauss-LS B0).

    Maps standard normal z ~ N(0, I_6) to a strictly bound (E < 0) six-dimensional ECI orbit:
      - rho = rho_median_m * exp(log_rho_std * z_0)
      - eta = angle_std_rad * z_{1:3},  u = ((1 - ||eta||^2/4) u_0 + E eta) / (1 + ||eta||^2/4)
      - r   = station_pos_si + rho * u
      - v   = v_esc(r) * z_{3:6} / sqrt(1 + ||z_{3:6}||^2),   v_esc(r) = sqrt(2 * mu / ||r||)

    Exact block-triangular log|det DF(z)| allows exact log-density evaluation and projection into
    a single WarpedOrbitPosterior chart for continuous cold-start filtering.
    """

    station_pos_si: Tensor
    obs_ray: Tensor
    rho_median_m: float = 3.0e6
    log_rho_std: float = 0.7
    angle_std_rad: float = 5.0e-4

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.rho_median_m)
            or not math.isfinite(self.log_rho_std)
            or not math.isfinite(self.angle_std_rad)
            or self.rho_median_m <= 0.0
            or self.log_rho_std <= 0.0
            or self.angle_std_rad <= 0.0
        ):
            raise ValueError("Ray prior scales (rho_median_m, log_rho_std, angle_std_rad) must be finite and positive")
        if self.station_pos_si.ndim != 1 or self.station_pos_si.shape[0] < 3 or not bool(
            torch.isfinite(self.station_pos_si[:3]).all()
        ):
            raise ValueError("station_pos_si must have finite 3D coordinates")
        if (
            self.obs_ray.shape != (3,)
            or not bool(torch.isfinite(self.obs_ray).all())
            or float(self.obs_ray.norm().item()) <= 0.0
        ):
            raise ValueError("obs_ray must be a finite non-zero 3D direction vector")

    def _frame(self) -> tuple[Tensor, Tensor]:
        u0 = F.normalize(self.obs_ray.to(dtype=torch.float64), dim=0)
        _, axes = build_los_frame(u0)
        return u0.to(self.station_pos_si), axes.to(self.station_pos_si)

    def transform(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Map z [..., 6] -> (states_si [..., 6], log_abs_det [...])."""
        squeeze = z.ndim == 1
        zb = z.unsqueeze(0) if squeeze else z
        dtype = zb.dtype
        stn = self.station_pos_si[:3].to(device=zb.device, dtype=dtype)
        u0, axes = self._frame()
        u0, axes = u0.to(device=zb.device, dtype=dtype), axes.to(device=zb.device, dtype=dtype)

        rho = float(self.rho_median_m) * torch.exp(float(self.log_rho_std) * zb[..., 0])
        eta = float(self.angle_std_rad) * zb[..., 1:3]
        b = 0.25 * eta.square().sum(dim=-1)
        u = ((1.0 - b).unsqueeze(-1) * u0 + eta @ axes.T) / (1.0 + b).unsqueeze(-1)
        r = stn + rho.unsqueeze(-1) * u
        r_norm = torch.linalg.vector_norm(r, dim=-1).clamp_min(1.0)
        v_esc = torch.sqrt(2.0 * float(MU_EARTH_M3_S2) / r_norm)
        w = zb[..., 3:6]
        w_sq = w.square().sum(dim=-1)
        v = (v_esc / torch.sqrt(1.0 + w_sq)).unsqueeze(-1) * w
        states = torch.cat((r, v), dim=-1)

        log_det = (
            3.0 * torch.log(rho)
            + math.log(float(self.log_rho_std))
            + 2.0 * math.log(float(self.angle_std_rad))
            - 2.0 * torch.log1p(b)
            + 3.0 * torch.log(v_esc)
            - 2.5 * torch.log1p(w_sq)
        )
        if squeeze:
            return states.squeeze(0), log_det.squeeze(0)
        return states, log_det

    def inverse(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Exact analytical inverse x [..., 6] -> (z [..., 6], -log_abs_det [...])."""
        squeeze = x.ndim == 1
        xb = x.unsqueeze(0) if squeeze else x
        dtype = xb.dtype
        stn = self.station_pos_si[:3].to(device=xb.device, dtype=dtype)
        u0, axes = self._frame()
        u0, axes = u0.to(device=xb.device, dtype=dtype), axes.to(device=xb.device, dtype=dtype)

        r, v = xb[..., :3], xb[..., 3:6]
        rel = r - stn
        rho_raw = torch.linalg.vector_norm(rel, dim=-1)
        r_norm_raw = torch.linalg.vector_norm(r, dim=-1)
        rho = rho_raw.clamp_min(1.0e-12)
        u = rel / rho.unsqueeze(-1)
        r_norm = r_norm_raw.clamp_min(1.0)
        v_esc_sq = 2.0 * float(MU_EARTH_M3_S2) / r_norm
        v_sq = v.square().sum(dim=-1)
        dot_u = (u * u0).sum(dim=-1)
        valid = (
            torch.isfinite(xb).all(dim=-1)
            & (rho_raw > 0.0)
            & (r_norm_raw > 0.0)
            & (v_sq < v_esc_sq)
            & (dot_u > -1.0 + 1.0e-12)
        )

        safe_gap = (v_esc_sq - v_sq).clamp_min(1.0e-30)
        safe_den = (1.0 + dot_u).clamp_min(1.0e-12)
        z0 = torch.log(rho / float(self.rho_median_m)) / float(self.log_rho_std)
        eta = 2.0 * (u @ axes) / safe_den.unsqueeze(-1)
        z12 = eta / float(self.angle_std_rad)
        w = v / torch.sqrt(safe_gap).unsqueeze(-1)
        z = torch.cat((z0.unsqueeze(-1), z12, w), dim=-1)

        b = 0.25 * eta.square().sum(dim=-1)
        w_sq = w.square().sum(dim=-1)
        v_esc = torch.sqrt(v_esc_sq)
        log_det_fwd = (
            3.0 * torch.log(rho)
            + math.log(float(self.log_rho_std))
            + 2.0 * math.log(float(self.angle_std_rad))
            - 2.0 * torch.log1p(b)
            + 3.0 * torch.log(v_esc)
            - 2.5 * torch.log1p(w_sq)
        )
        inv_ld = torch.where(valid, -log_det_fwd, torch.full_like(log_det_fwd, -torch.inf))
        if squeeze:
            return z.squeeze(0), inv_ld.squeeze(0)
        return z, inv_ld

    def log_prob(self, x: Tensor) -> Tensor:
        z, inv_ld = self.inverse(x)
        return torch.where(
            torch.isfinite(inv_ld),
            standard_normal_log_prob(z) + inv_ld,
            torch.full_like(inv_ld, -torch.inf),
        )

    def to_warped_posterior(
        self, warp: Any, *, nodes: Tensor, exact_ray_base: bool = True
    ) -> WarpedOrbitPosterior:
        """Build a single WarpedOrbitPosterior from this ray prior.

        When exact_ray_base=True (default), attaches this ContinuousRayPrior directly as the exact
        invertible base chart so zero shape preserves exact heavy-tail positive slant range and
        bound energy E < 0 with zero Gaussianization leakage; center/root store moment-matched
        reference coordinates only.
        When exact_ray_base=False, returns a pure moment-matched Gaussian affine chart (note: at
        log_rho_std=0.7 this Gaussian approximation places ~9.33% mass behind the station and
        ~22.18% on unbound E >= 0 states).
        """
        from ..reference_prior import los_state_basis

        states, _ = self.transform(nodes)
        center = states.mean(dim=0)
        scale = state_scale(device=center.device, dtype=center.dtype)
        offsets = (states - center) / scale
        cov_eci = offsets.T @ offsets / float(len(states))
        basis = los_state_basis(center, self.station_pos_si[:3].to(center))
        cov_los = 0.5 * (basis.T @ cov_eci @ basis + (basis.T @ cov_eci @ basis).T)
        eye6 = torch.eye(6, device=center.device, dtype=center.dtype)
        root = basis @ torch.linalg.cholesky(cov_los + 1.0e-12 * eye6)
        return WarpedOrbitPosterior(
            center,
            root,
            center.new_zeros(warp.shape_size),
            warp,
            ray_prior=self if exact_ray_base else None,
        )
