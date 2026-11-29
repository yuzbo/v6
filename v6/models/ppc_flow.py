"""Compact, per-observation posterior transport with a Gaussian QR reference."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..data.observation_clock import FrameNumericalError, observation_frames
from .batched_physics import DTYPE, state_scale
from .diffusion_orbit import (
    make_angular_model,
    FrameOrbitFilter,
    build_diagonal_los_prior_covariance,
    safe_cholesky_spd,
)
from .posterior_warp import (
    ConditionalOrbitWarp,
    ContinuousRayPrior,
    WarpedOrbitPosterior,
    standard_normal_log_prob,
)
from .reprojection import (
    ComputeLedger,
    RunningLOSNoise,
    build_los_frame,
    propagate_si_with_stm,
    propagate_reference_jet,
)


def qr_reference(prior, H, innovation, power):
    """Update a scaled Gaussian reference by one fraction of a whitened likelihood."""
    if not 0 < power <= 1:
        raise ValueError("likelihood power must be in (0, 1]")
    B = H @ prior.root
    eye = torch.eye(6, device=B.device, dtype=B.dtype)
    q, upper = torch.linalg.qr(torch.cat((eye, math.sqrt(power) * B)), mode="reduced")
    signs = torch.where(upper.diag() < 0, -torch.ones_like(upper.diag()), torch.ones_like(upper.diag()))
    upper = signs[:, None] * upper
    rhs = signs * (q[6:].T @ (math.sqrt(power) * innovation))
    shift = torch.linalg.solve_triangular(upper, rhs[:, None], upper=True)[:, 0]
    root = torch.linalg.solve_triangular(upper.T, prior.root.T, upper=False).T
    return WarpedOrbitPosterior(prior.from_chart(shift), root, prior.shape, prior.warp)


class IdentityOrbitWarp(nn.Module):
    """Gaussian reference for exactly the same frame and observation adapter."""

    shape_size = 0

    def map(self, value, shape, *, inverse=False):
        return value, value.new_zeros(value.shape[:-1])

    def log_prob(self, value, shape):
        return standard_normal_log_prob(value)


class SphericalLOS:
    """A normalized spherical emission with the sensor's bias and local covariance.

    A fixed rotation and a projective linear map send the measured sphere to a
    von Mises--Fisher model. Their Jacobian is independent of the candidate state.
    """

    def __init__(self, nominal, axes, bias, covariance, sigma):
        self.sigma = sigma
        root = safe_cholesky_spd(covariance)
        self.A = axes @ torch.linalg.solve_triangular(root, axes.T, upper=False) + torch.outer(
            nominal, nominal
        )
        shifted = F.normalize(nominal + axes @ (sigma * bias), dim=0)
        a, b, c = torch.linalg.cross(nominal, shifted).unbind()
        zero = a.new_zeros(())
        skew = torch.stack((zero, -c, b, c, zero, -a, -b, a, zero)).reshape(3, 3)
        identity = torch.eye(3).to(nominal)
        self.rotation = identity + skew + skew @ skew / (1 + nominal @ shifted)

    def observation(self, obs):
        mapped = F.normalize(obs, dim=-1) @ self.rotation @ self.A.T
        norm = mapped.norm(dim=-1)
        kappa = 1.0 / self.sigma**2
        normalizer = math.log(kappa / (2 * math.pi)) - math.log(-math.expm1(-2 * kappa))
        return (
            mapped / norm[..., None],
            normalizer + torch.linalg.slogdet(self.A).logabsdet - 3 * norm.log(),
        )

    def rays(self, states, station):
        raw = F.normalize(states[..., :3] - station[:3], dim=-1)
        return F.normalize(raw @ self.A.T, dim=-1)

    def log_kernel(self, states, station, measured):
        return -0.5 * ((self.rays(states, station) - measured) / self.sigma).square().sum(-1)

    def reference_rows(self, law, station, measured):
        rel = law.center[:3] - station[:3]
        rho = rel.norm().clamp_min(1.0)
        ray = rel / rho
        mapped = self.A @ ray
        unit = F.normalize(mapped, dim=0)
        _, axes = build_los_frame(unit)
        Hpos = (axes.T @ self.A) @ (torch.eye(3).to(ray) - torch.outer(ray, ray))
        Hpos = Hpos * law.scale[:3] / (rho * mapped.norm() * self.sigma)
        H = torch.cat((Hpos, torch.zeros_like(Hpos)), dim=-1)
        residual = axes.T @ (measured - unit) / self.sigma
        # Local chord curvature is non-positive on the opposite hemisphere.
        trust = (unit @ measured).clamp_min(0.0).sqrt()
        return trust * H, trust * residual

    def predictive(self, states, station, uniform, measured, obs, normalizer):
        directions = self.rays(states, station)
        log_kernel = -0.5 * ((directions - measured) / self.sigma).square().sum(-1)
        nll = math.log(len(directions)) - torch.logsumexp(log_kernel, 0) - normalizer
        # Invert the 3-D vMF polar CDF and the spherical whitening transform.
        kappa = 1.0 / self.sigma**2
        d = -torch.log1p(uniform[:, 0] * math.expm1(-2 * kappa)) / kappa
        angle = 2 * math.pi * uniform[:, 1]
        _, axes = build_los_frame(directions)
        azimuth = axes[..., 0] * angle.cos()[:, None] + axes[..., 1] * angle.sin()[:, None]
        sample = directions * (1 - d[:, None]) + (d * (2 - d)).clamp_min(0).sqrt()[:, None] * azimuth
        physical = F.normalize(torch.linalg.solve(self.A, sample.T).T, dim=-1) @ self.rotation.T
        mean = F.normalize(physical.mean(0), dim=0)
        theta = torch.atan2(
            torch.linalg.cross(mean.expand_as(physical), physical).norm(dim=-1), physical @ mean
        )
        radius = torch.quantile(theta, 0.9)
        error = torch.atan2(torch.linalg.cross(mean, obs).norm(), mean @ obs)
        return mean, nll, radius, error


class ResidualShapeUpdate(nn.Module):
    """Amortized change of spline coefficients from a difference of distribution statistics."""

    def __init__(self, shape_size, bins=8, hidden=96, dtype=DTYPE):
        super().__init__()
        points = (torch.arange(bins, dtype=dtype) + 0.5) / bins
        self.register_buffer("thresholds", torch.special.ndtri(points))
        self.register_buffer("feature_pairs", torch.tril_indices(6, 6))
        self.embedding = nn.Sequential(
            nn.Linear(6, 32, dtype=dtype), nn.SiLU(), nn.Linear(32, 32, dtype=dtype)
        )
        features = 6 + 21 + 12 * bins + 32
        self.network = nn.Sequential(
            nn.Linear(features + shape_size + 14, hidden, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden, hidden, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden, shape_size, dtype=dtype),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def statistics(self, y):
        x = torch.asinh(y)
        i, j = self.feature_pairs
        # Smooth marginal CDF probes distinguish two peaks from a Gaussian with the same moments.
        cdf = torch.sigmoid((self.thresholds - y.unsqueeze(-1)) * len(self.thresholds)).flatten(-2)
        return torch.cat((x, x[..., i] * x[..., j], cdf, self.embedding(x)), dim=-1)

    def marginal_quantiles(self, y, weights):
        values, order = y.T.contiguous().sort(dim=-1, stable=True)
        mass = weights[order]
        positions = (mass.cumsum(-1) - 0.5 * mass).contiguous()
        p = torch.special.ndtr(self.thresholds).expand(6, -1).contiguous()
        hi = torch.searchsorted(positions, p).clamp(1, len(weights) - 1)
        lo = hi - 1
        p0, p1 = positions.gather(1, lo), positions.gather(1, hi)
        frac = ((p - p0) / (p1 - p0).clamp_min(torch.finfo(y.dtype).eps)).clamp(0, 1)
        return torch.lerp(values.gather(1, lo), values.gather(1, hi), frac)

    def forward(self, old, source, target, source_weights, target_weights, geometry):
        left = self.statistics(source)
        right = left if target is source else self.statistics(target)
        change = (target_weights - source_weights) @ right + source_weights @ (right - left)
        quantile_change = self.marginal_quantiles(target, target_weights) - self.marginal_quantiles(
            source, source_weights
        )
        change = torch.cat((change, torch.asinh(quantile_change).flatten()))
        fixed = torch.cat((torch.asinh(old), torch.asinh(geometry)))
        # Matched measures produce an exact identity residual for any trained network.
        inputs = torch.stack((torch.cat((change, fixed)), torch.cat((torch.zeros_like(change), fixed))))
        step, origin = self.network(inputs).unbind(0)
        return old + (step - origin)


@dataclass
class TransportTeacher:
    source: Tensor
    target: Tensor
    source_weights: Tensor
    target_weights: Tensor
    old_shape: Tensor
    new_shape: Tensor
    ordering: Tensor

    def flow_matching_loss(self, warp, samples):
        # A shared uniform quantile couples the two finite quadrature measures.
        # Sorting selects a training coupling; it never splits the deployed density.
        with torch.no_grad():
            p = (
                torch.arange(samples, device=self.source.device, dtype=self.source.dtype)
                + torch.rand(samples, device=self.source.device, dtype=self.source.dtype)
            ) / samples

            def quantiles(x, weights):
                order = (x @ self.ordering).argsort(stable=True)
                cdf = weights[order].cumsum(0)
                cdf[-1] = 1.0
                ix = torch.searchsorted(cdf, p, right=True).clamp_max(len(cdf) - 1)
                return x[order[ix]]

            start = quantiles(self.source, self.source_weights)
            end = quantiles(self.target, self.target_weights)
            tau = torch.rand((samples, 1), device=p.device, dtype=p.dtype)
            at = torch.lerp(start, end, tau)
        velocity = warp.velocity(at, tau, self.old_shape, self.new_shape)
        return (velocity - (end - start)).square().mean()


@dataclass
class PPCTrack:
    epoch: float
    posterior: WarpedOrbitPosterior
    previous_innovation: Tensor
    noise: RunningLOSNoise
    generator: torch.Generator
    ledger: ComputeLedger
    count: int = 0
    initial_ray_prior: ContinuousRayPrior | None = None
    initial_obs_ray: Tensor | None = None
    initial_obs_epoch: float | None = None


@dataclass(frozen=True)
class HistoricalPosteriorQuery:
    """Strictly read-only delayed smoothed posterior readout with explicit (query, cutoff) epochs."""

    query_time_sec: float
    info_cutoff_time_sec: float
    mean: Tensor
    covariance: Tensor
    interval: Tensor
    used_mode: str
    quadratic_flip_count: int


@dataclass(frozen=True)
class WindowBoundarySnapshot:
    """Uncontaminated left-boundary prior q_{b|b} frozen strictly before window observations."""

    epoch: float
    posterior: WarpedOrbitPosterior
    consumed_count: int = 0


@dataclass(frozen=True)
class WindowObservationRecord:
    """Causal observation and frozen pre-update emission model for zero-double-counting calibration."""

    epoch: float
    station_state_si: Tensor
    emission: SphericalLOS
    measured: Tensor
    arrival_index: int | None = None


class PPCOrbitFilter(FrameOrbitFilter):
    """One invertible orbit density. Temporary integration nodes are never carried as tracks."""

    def __init__(
        self,
        *,
        steps=4,
        sensor_samples=8,
        nodes=128,
        estimator="ppc",
        observation_model="diffusion",
        initial_bias="none",
        dtype=DTYPE,
    ):
        super().__init__()
        if steps < 1 or sensor_samples < 1 or nodes < 8:
            raise ValueError(
                "Positive steps/sensor samples and at least 8 six-dimensional nodes are required"
            )
        self.steps, self.sensor_samples = steps, sensor_samples
        if estimator not in ("ppc", "qr", "gaussian") or initial_bias not in ("none", "train_mean"):
            raise ValueError("Unknown density or initialization control")
        self.estimator, self.initial_bias = estimator, initial_bias
        self.sensor = make_angular_model(observation_model, dtype)
        self.warp = ConditionalOrbitWarp(dtype=dtype) if estimator == "ppc" else IdentityOrbitWarp()
        self.update_shape = (
            ResidualShapeUpdate(self.warp.shape_size, self.warp.bins, dtype=dtype)
            if estimator == "ppc"
            else None
        )
        # Fixed normal cubature, standardized once so Gaussian readouts reproduce I.
        uniform = torch.quasirandom.SobolEngine(6, scramble=True, seed=17).draw(nodes, dtype=torch.float64)
        z = torch.special.ndtri(
            uniform.clamp(torch.finfo(torch.float64).eps, 1 - torch.finfo(torch.float64).eps)
        )
        z = z - z.mean(0)
        z = torch.linalg.solve_triangular(torch.linalg.cholesky(z.T @ z / nodes), z.T, upper=False).T
        self.register_buffer("nodes", z.contiguous().to(dtype))
        self.register_buffer(
            "sensor_uniform",
            torch.rand(nodes, 2, dtype=dtype, generator=torch.Generator().manual_seed(3941)),
        )
        self.reference_prior = None

    def sequence_metadata(self):
        return {
            "model_family": self.estimator,
            "likelihood_steps": self.steps,
            "integration_nodes": len(self.nodes),
        }

    def start_track(
        self,
        initial_state_si,
        init_time_sec,
        *,
        initial_ref_cov_scaled=None,
        initial_station_si=None,
        seed=20261028,
    ):
        from ..reference_prior import los_state_basis

        x = torch.as_tensor(initial_state_si).to(self.nodes)
        t0 = float(init_time_sec)
        if x.shape != (6,) or not math.isfinite(t0):
            raise ValueError("Expected a six-dimensional initial state and finite epoch")
        station = (
            x.new_zeros(6) if initial_station_si is None else torch.as_tensor(initial_station_si).to(x)
        )
        basis = los_state_basis(x, station[:3])
        scale = state_scale(device=x.device, dtype=x.dtype)
        if self.reference_prior is not None and self.initial_bias == "train_mean":
            x = x + scale * (basis @ self.reference_prior["mean_los"].to(x))
        if initial_ref_cov_scaled is not None:
            covariance = basis.T @ torch.as_tensor(initial_ref_cov_scaled).to(x) @ basis
        elif self.reference_prior is not None:
            covariance = self.reference_prior["cov_los"].to(x)
            if self.initial_bias == "none":
                mean = self.reference_prior["mean_los"].to(x)
                covariance = covariance + torch.outer(mean, mean)
        else:
            covariance = basis.T @ build_diagonal_los_prior_covariance(x, station[:3]) @ basis
        # The first base coordinate points along the initial LOS, and the full factor
        # may rotate under the STM. Its orientation is part of the learned chart.
        root = basis @ safe_cholesky_spd(covariance)
        posterior = WarpedOrbitPosterior(x, root, x.new_zeros(self.warp.shape_size), self.warp)
        return PPCTrack(
            t0,
            posterior,
            x.new_zeros(3),
            RunningLOSNoise(),
            torch.Generator(device=x.device).manual_seed(seed),
            ComputeLedger(),
        )

    def start_track_from_ray(
        self,
        first_time_sec: float,
        first_observed_los: Tensor,
        first_station_state_si: Tensor,
        *,
        rho_median_m: float = 3.0e6,
        log_rho_std: float = 0.7,
        angle_std_rad: float = 5.0e-4,
        exact_ray_base: bool = True,
        station_id: int | None = None,
        station_id_reliable: bool | None = None,
        seed: int = 20261028,
    ) -> PPCTrack:
        """Initialize a continuous single-posterior track from a single LOS ray without external Gauss-LS B0.

        By default (exact_ray_base=True), attaches ContinuousRayPrior directly as the exact invertible
        base chart of track.posterior (preserving 100% positive slant range, bound energy E < 0, and
        heavy log-range tail without Gaussianization leakage). Consumes this first LOS arrival once
        (count=1) and prevents re-assimilating the identical first LOS at the same epoch.
        """
        t0 = float(first_time_sec)
        if not math.isfinite(t0):
            raise ValueError("Expected a finite initial epoch")
        obs = torch.as_tensor(first_observed_los).to(self.nodes)
        station = torch.as_tensor(first_station_state_si).to(self.nodes)
        if (
            obs.shape != (3,)
            or not bool(torch.isfinite(obs).all())
            or float(obs.norm().item()) <= 0.0
        ):
            raise ValueError("Expected finite non-zero 3D observed LOS")
        if station.ndim != 1 or station.shape[0] < 3 or not bool(torch.isfinite(station[:3]).all()):
            raise ValueError("Expected finite station state with >=3 position entries")
        u0 = F.normalize(obs.detach(), dim=0)
        ray_prior = ContinuousRayPrior(
            station_pos_si=station[:3].detach().clone(),
            obs_ray=u0,
            rho_median_m=rho_median_m,
            log_rho_std=log_rho_std,
            angle_std_rad=angle_std_rad,
        )
        posterior = ray_prior.to_warped_posterior(
            self.warp, nodes=self.nodes, exact_ray_base=exact_ray_base
        )
        noise = RunningLOSNoise()
        noise.observe(
            t0,
            obs.detach().cpu().numpy(),
            station.detach().cpu().numpy(),
            station_id,
            station_id_reliable,
        )
        return PPCTrack(
            t0,
            posterior,
            obs.new_zeros(3),
            noise,
            torch.Generator(device=obs.device).manual_seed(seed),
            ComputeLedger(),
            count=1,
            initial_ray_prior=ray_prior,
            initial_obs_ray=u0,
            initial_obs_epoch=t0,
        )

    def _project(self, reference, source, target, base_weights, weights, geometry, ordering, want_teacher):
        if self.estimator == "gaussian":
            # Same integration budget and likelihood, projected back onto one Gaussian.
            ms, mt = base_weights @ source, weights @ target
            ys, yt = source - ms, target - mt
            Cs = ys.T @ (base_weights[:, None] * ys)
            Ct = yt.T @ (weights[:, None] * yt)
            ls, lt = safe_cholesky_spd(Cs), safe_cholesky_spd(Ct)
            affine = torch.linalg.solve_triangular(ls.T, lt.T, upper=True).T
            return (
                WarpedOrbitPosterior(
                    reference.from_chart(mt - affine @ ms),
                    reference.root @ affine,
                    reference.shape,
                    self.warp,
                ),
                None,
            )
        # The control-variate displacement is zero for matched measures.
        shift = (weights - base_weights) @ target + base_weights @ (target - source)
        reference = WarpedOrbitPosterior(
            reference.from_chart(shift), reference.root, reference.shape, self.warp
        )
        target = target - shift
        shape = self.update_shape(reference.shape, source, target, base_weights, weights, geometry)
        law = WarpedOrbitPosterior(reference.center, reference.root, shape, self.warp)
        teacher = None
        if want_teacher:
            teacher = TransportTeacher(
                source.detach(),
                target.detach(),
                base_weights.detach(),
                weights.detach(),
                reference.shape.detach(),
                shape,
                ordering.detach(),
            )
        return law, teacher

    def predict(self, posterior, dt):
        return self._predict(posterior, dt)[0]

    def _predict(self, posterior, dt, *, ledger=None, want_teacher=False):
        """Push the warped measure through RK4 and project its nonlinear departure from the STM chart."""
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Observation times must be finite and nondecreasing")
        if dt == 0:
            return posterior, None
        with torch.no_grad():
            scale = posterior.scale
            if posterior.ray_prior is not None:
                # Exact nonlinear pushforward of the heavy-tail bound ray prior before entering the affine+warp chart.
                x0, _ = posterior.transform(self.nodes)
                x1, _ = propagate_si_with_stm(x0, dt, compute_stm=False, ledger=ledger)
                if not bool(torch.isfinite(x1).all()):
                    raise FloatingPointError("Non-finite ray-prior propagation")
                mean1 = x1.mean(0)
                offsets = (x1 - mean1) / scale
                cov1 = offsets.T @ offsets / float(len(x1))
                root1 = safe_cholesky_spd(cov1)
                ref1 = WarpedOrbitPosterior(mean1, root1, posterior.shape, self.warp)
                if self.estimator == "qr":
                    return ref1, None
                source = self.nodes
                target = ref1.standardize(x1)
                uniform = source.new_full((len(source),), 1.0 / len(source))
                geometry = source.new_zeros(14)
                ordering = F.normalize(root1[:3].T @ F.normalize(mean1[:3], dim=0), dim=0)
                return self._project(ref1, source, target, uniform, uniform, geometry, ordering, want_teacher)
            if self.estimator == "qr":
                center, phi = propagate_si_with_stm(posterior.center, dt, compute_stm=True, ledger=ledger)
                root = (phi * scale[None, :] / scale[:, None]) @ posterior.root
                return WarpedOrbitPosterior(center, root, posterior.shape, self.warp), None
            center, J, S = propagate_reference_jet(
                posterior.center, scale[:, None] * posterior.root, dt, ledger=ledger
            )
            root = J / scale[:, None]
            reference = WarpedOrbitPosterior(center, root, posterior.shape, self.warp)
            source, _ = self.warp.map(self.nodes, posterior.shape)
            # Nodes integrate a local chart polynomial. Only one reference orbit was propagated.
            displacement = 0.5 * torch.einsum("ijk,nj,nk->ni", S, source, source)
            target = source + torch.linalg.solve(J, displacement.T).T
            uniform = source.new_full((len(source),), 1.0 / len(source))
            geometry = source.new_zeros(14)
            ordering = F.normalize(root[:3].T @ F.normalize(center[:3], dim=0), dim=0)
        return self._project(reference, source, target, uniform, uniform, geometry, ordering, want_teacher)

    def condition(self, prior, H, innovation, log_likelihood, *, power=1.0):
        return self._condition(prior, H, innovation, log_likelihood, power=power)[0]

    def _condition(
        self,
        prior,
        H,
        innovation,
        log_likelihood,
        *,
        power=1.0,
        ordering=None,
        want_teacher=False,
        position_only=False,
    ):
        """One likelihood power. H and innovation are whitened and use D-scaled state increments."""
        if prior.ray_prior is not None:
            # Transition exact ray-prior chart cleanly into affine+warp representation on zero-dt assimilation.
            with torch.no_grad():
                x0, _ = prior.transform(self.nodes)
                ref0 = WarpedOrbitPosterior(prior.center, prior.root, prior.shape, self.warp)
                if self.estimator == "qr":
                    prior = ref0
                else:
                    unif = self.nodes.new_full((len(self.nodes),), 1.0 / len(self.nodes))
                    ord0 = (
                        ordering
                        if ordering is not None
                        else F.normalize(ref0.root[:3].T @ F.normalize(ref0.center[:3], dim=0), dim=0)
                    )
                    prior, _ = self._project(
                        ref0, self.nodes, ref0.standardize(x0), unif, unif, self.nodes.new_zeros(14), ord0, False
                    )
        with torch.no_grad():
            reference = qr_reference(prior, H, innovation, power)
            if self.estimator == "qr":
                return reference, None
            z = self.nodes
            base, log_jac = self.warp.map(z, prior.shape)
            # One fixed latent rule evaluated in two affine charts for balanced integration.
            # Transform between charts algebraically. No support node is propagated as an orbit.
            transfer = torch.linalg.solve(prior.root, reference.root)
            offset = prior.standardize(reference.center)
            prior_in_ref = torch.linalg.solve(transfer, (base - offset).T).T
            ref_in_prior = offset + base @ transfer.T
            previous_y = torch.cat((base, ref_in_prior))
            chart_y = torch.cat((prior_in_ref, base))
            forward_log = standard_normal_log_prob(z) - log_jac
            cross_prior, cross_ref = self.warp.log_prob(
                torch.cat((ref_in_prior, prior_in_ref)), prior.shape
            ).chunk(2)
            prior_chart_log = torch.cat((forward_log, cross_prior))
            ref_chart_log = torch.cat((cross_ref, forward_log))
            difference = prior_chart_log - ref_chart_log + torch.linalg.slogdet(transfer).logabsdet
            base_log_weights = -torch.logaddexp(torch.zeros_like(difference), difference)
            base_weights = base_log_weights.softmax(0)
            linear_residual = innovation - previous_y @ (H @ prior.root).T
            points = (
                reference.center[:3] + reference.scale[:3] * (chart_y @ reference.root[:3].T)
                if position_only
                else reference.from_chart(chart_y)
            )
            remaining = (
                prior_chart_log
                - standard_normal_log_prob(previous_y)
                - (ref_chart_log - standard_normal_log_prob(chart_y))
                + power * (log_likelihood(points) + 0.5 * linear_residual.square().sum(-1))
            )
            weights = (base_log_weights + remaining).softmax(0)
            if not torch.isfinite(weights).all():
                raise FloatingPointError("No finite posterior mass on this frame's integration nodes")
            design, residual = math.sqrt(power) * (H @ prior.root), math.sqrt(power) * innovation
            geometry = torch.cat(
                (
                    design.T @ residual,
                    design.square().sum(0),
                    residual.norm().reshape(1),
                    design.norm().reshape(1),
                )
            )
            if ordering is None:
                ordering = chart_y.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return self._project(
            reference, chart_y, chart_y, base_weights, weights, geometry, ordering, want_teacher
        )

    def readout(self, posterior, *, mass=0.9):
        """Return deterministic moment and marginal equal-tail interval estimates; preserve track state."""
        if not 0 < mass < 1:
            raise ValueError("Interval mass must be between zero and one")
        values, _ = posterior.transform(self.nodes)
        mean = values.mean(0)
        offsets = values - mean
        quantiles = torch.quantile(values, values.new_tensor([(1 - mass) / 2, (1 + mass) / 2]), dim=0)
        return dict(mean=mean, covariance=offsets.T @ offsets / len(values), interval=quantiles)

    @torch.no_grad()
    def query_historical_log_prob(
        self,
        track: PPCTrack,
        query_time_sec: float,
        states_si: Tensor,
        *,
        max_substep_sec: float = 5.0,
    ) -> Tensor:
        """Read-only delayed smoothed log-density under the discrete forward map at query_time_sec <= track.epoch.

        Evaluates log q_k(F_{k<-j}(x_j)) + log|det D F_{k<-j}(x_j)| without mutating track state,
        noise statistics, compute ledger, or RNG stream. Rejects non-positive/non-finite Jacobian
        determinants with -inf.
        """
        t_q = float(query_time_sec)
        if not math.isfinite(t_q) or t_q > track.epoch:
            raise ValueError("Historical query epoch must be finite and <= track.epoch")
        if not math.isfinite(max_substep_sec) or max_substep_sec <= 0.0:
            raise ValueError("max_substep_sec must be finite and positive")
        x = torch.as_tensor(states_si).to(self.nodes)
        dt_fwd = track.epoch - t_q
        if dt_fwd == 0.0:
            return track.posterior.log_prob(x)
        x_fwd, F_stm = propagate_si_with_stm(
            x, dt_fwd, compute_stm=True, max_substep_sec=max_substep_sec
        )
        assert F_stm is not None
        sign, logdet = torch.linalg.slogdet(F_stm)
        valid = torch.isfinite(x_fwd).all(dim=-1) & (sign > 0) & torch.isfinite(logdet)
        lp = track.posterior.log_prob(torch.where(valid.unsqueeze(-1), x_fwd, track.posterior.center))
        return torch.where(valid, lp + logdet, torch.full_like(logdet, -torch.inf))

    @torch.no_grad()
    def query_historical_moments(
        self,
        track: PPCTrack,
        query_time_sec: float,
        *,
        mode: str = "exact",
        mass: float = 0.9,
        max_substep_sec: float = 5.0,
    ) -> HistoricalPosteriorQuery:
        """Read-only delayed smoothed posterior moments at query_time_sec <= track.epoch.

        Modes:
          - 'exact' (default): vectorized nonlinear backward RK4 transport G_{j|k}(z) = F_{j<-k}(G_k(z))
            on temporary Sobol nodes (faster than 2nd-order jet in FP64 CPU benchmarks and free of
            polynomial truncation or orientation-flip artifacts).
          - 'jet'  : optional single-reference 2nd-order backward jet on temporary Sobol nodes.
          - 'auto' : runs 2nd-order jet with strict orientation/finiteness guard; falls back to
                     nonlinear backward RK4 if any node flips orientation, is singular, or is non-finite.
        Strictly read-only: preserves track posterior, RNG state, noise stats, and ledger bitwise.
        """
        t_q = float(query_time_sec)
        if not math.isfinite(t_q) or t_q > track.epoch:
            raise ValueError("Historical query epoch must be finite and <= track.epoch")
        if not 0.0 < mass < 1.0:
            raise ValueError("Interval mass must be between zero and one")
        if not math.isfinite(max_substep_sec) or max_substep_sec <= 0.0:
            raise ValueError("max_substep_sec must be finite and positive")
        if mode not in ("exact", "jet", "auto"):
            raise ValueError("mode must be one of 'exact', 'jet', 'auto'")

        dt = track.epoch - t_q
        law = track.posterior
        if dt == 0.0:
            rd = self.readout(law, mass=mass)
            return HistoricalPosteriorQuery(
                query_time_sec=t_q,
                info_cutoff_time_sec=track.epoch,
                mean=rd["mean"],
                covariance=rd["covariance"],
                interval=rd["interval"],
                used_mode="current",
                quadratic_flip_count=0,
            )

        flip_count = 0
        nonfinite_jet = False
        if mode in ("auto", "jet") and law.ray_prior is None:
            c_back, J_back, S_back = propagate_reference_jet(
                law.center,
                law.scale[:, None] * law.root,
                -dt,
                max_substep_sec=max_substep_sec,
            )
            u, _ = law.warp.map(self.nodes, law.shape)
            deriv = J_back[None] + torch.einsum("ijk,nk->nij", S_back, u)
            j_sign, j_ld = torch.linalg.slogdet(J_back)
            d_sign, d_ld = torch.linalg.slogdet(deriv)
            bad_orient = (
                (d_sign * j_sign <= 0)
                | (~torch.isfinite(d_ld))
                | (~torch.isfinite(j_ld))
            )
            flip_count = int(bad_orient.sum().item())
            y_jet = c_back + u @ J_back.T + 0.5 * torch.einsum("ijk,nj,nk->ni", S_back, u, u)
            nonfinite_jet = not bool(torch.isfinite(y_jet).all())
            if mode == "jet" or (flip_count == 0 and not nonfinite_jet):
                if nonfinite_jet:
                    raise FloatingPointError("Non-finite 2nd-order backward jet historical moments")
                mean = y_jet.mean(0)
                offsets = y_jet - mean
                cov = offsets.T @ offsets / float(len(y_jet))
                if not bool(torch.isfinite(mean).all() & torch.isfinite(cov).all()):
                    raise FloatingPointError("Non-finite historical jet statistics")
                interval = torch.quantile(
                    y_jet, y_jet.new_tensor([(1.0 - mass) / 2.0, (1.0 + mass) / 2.0]), dim=0
                )
                return HistoricalPosteriorQuery(
                    query_time_sec=t_q,
                    info_cutoff_time_sec=track.epoch,
                    mean=mean,
                    covariance=cov,
                    interval=interval,
                    used_mode="jet",
                    quadratic_flip_count=flip_count,
                )

        x_k, _ = law.transform(self.nodes)
        y_exact, _ = propagate_si_with_stm(
            x_k, -dt, compute_stm=False, max_substep_sec=max_substep_sec
        )
        if not bool(torch.isfinite(y_exact).all()):
            raise FloatingPointError("Non-finite nonlinear backward RK4 states in historical query")
        mean = y_exact.mean(0)
        offsets = y_exact - mean
        cov = offsets.T @ offsets / float(len(y_exact))
        if not bool(torch.isfinite(mean).all() & torch.isfinite(cov).all()):
            raise FloatingPointError("Non-finite nonlinear historical moments")
        interval = torch.quantile(
            y_exact, y_exact.new_tensor([(1.0 - mass) / 2.0, (1.0 + mass) / 2.0]), dim=0
        )
        if mode == "auto":
            if flip_count > 0:
                used = "exact_fallback"
            elif nonfinite_jet:
                used = "exact_fallback_nonfinite"
            else:
                used = "exact"
        else:
            used = "exact"
        return HistoricalPosteriorQuery(
            query_time_sec=t_q,
            info_cutoff_time_sec=track.epoch,
            mean=mean,
            covariance=cov,
            interval=interval,
            used_mode=used,
            quadratic_flip_count=flip_count,
        )

    @torch.no_grad()
    def snapshot_window_boundary(self, track: PPCTrack) -> WindowBoundarySnapshot:
        """Freeze uncontaminated left-boundary prior q_{b|b} strictly prior to subsequent window LOS."""
        return WindowBoundarySnapshot(
            epoch=float(track.epoch),
            posterior=track.posterior.detached(),
            consumed_count=int(track.count),
        )

    @torch.no_grad()
    def calibrate_window_from_boundary(
        self,
        boundary: WindowBoundarySnapshot,
        coarse_posterior: WarpedOrbitPosterior,
        coarse_epoch: float,
        window_records: Sequence[WindowObservationRecord],
        *,
        project_to_spline: bool = True,
        min_ess_for_projection: float = 2.0,
        max_substep_sec: float = 5.0,
    ) -> dict[str, Any]:
        """Zero-double-counting left-boundary window calibration with balanced defensive mixture proposal.

        Target at boundary epoch t_b:
            p_u(xi) = q_{b|b}(xi) * prod_{i in window} ell_i(F_{t_i <- t_b}(xi))
        Proposal (preserving full node budget N = n_c + n_b with w_c = n_c/N, w_b = n_b/N):
            g_bal(xi) = w_c * q_coarse^{back}(xi) + w_b * q_{b|b}(xi)
        Uses a SINGLE unified segmented forward RK4 map & composed STM across the window grid (zero
        segmented-vs-single-shot mismatch) and full-window reference STM geometry at each observation's
        exact epoch (preserving rank 6 even when window_records[-1].epoch < coarse_epoch).
        Note: p_u / g_bal <= (1/w_b) * prod ell_i bounds the UNNORMALIZED importance ratio (preventing
        coarse-drift proposal zeros); normalized ESS can still drop under stiff 6D likelihood products,
        so spline projection is skipped cleanly when ess < min_ess_for_projection.
        """
        t_b = float(boundary.epoch)
        t_k = float(coarse_epoch)
        if not (math.isfinite(t_b) and math.isfinite(t_k)) or t_k < t_b:
            raise ValueError("coarse_epoch must be finite and >= boundary.epoch")
        if not math.isfinite(max_substep_sec) or max_substep_sec <= 0.0:
            raise ValueError("max_substep_sec must be finite and positive")
        if not window_records:
            return dict(
                calibrated_posterior=coarse_posterior,
                window_states_k=coarse_posterior.transform(self.nodes)[0],
                valid_node_mask=torch.ones(len(self.nodes), device=self.nodes.device, dtype=torch.bool),
                target_weights=self.nodes.new_full((len(self.nodes),), 1.0 / len(self.nodes)),
                base_weights=self.nodes.new_full((len(self.nodes),), 1.0 / len(self.nodes)),
                ess=float(len(self.nodes)),
                ess_fraction=1.0,
                projection_applied=False,
                valid_node_count=len(self.nodes),
                boundary_epoch=t_b,
                target_epoch=t_k,
            )

        prev_t = t_b
        prev_idx = boundary.consumed_count
        for rec in window_records:
            t_r = float(rec.epoch)
            if not math.isfinite(t_r) or t_r > t_k or t_r < prev_t:
                raise ValueError(
                    "Window observations must have nondecreasing finite epochs in [boundary.epoch, coarse_epoch]"
                )
            if rec.arrival_index is not None:
                if int(rec.arrival_index) <= prev_idx:
                    raise ValueError(
                        "Window observation arrival_index must strictly exceed boundary.consumed_count and prior records"
                    )
                prev_idx = int(rec.arrival_index)
            elif t_r <= prev_t:
                raise ValueError(
                    "Window observations without arrival_index must have strictly increasing epochs > boundary.epoch"
                )
            prev_t = t_r

        # Preserve full node budget N = n_c + n_b (even for odd N) using complementary Sobol slices,
        # avoiding rank-deficient Cholesky re-whitening on small halves (N = 8..13).
        n_total = len(self.nodes)
        n_coarse = n_total // 2
        n_boundary = n_total - n_coarse
        w_c = float(n_coarse) / float(n_total)
        w_b = float(n_boundary) / float(n_total)
        z_coarse = self.nodes[:n_coarse]
        z_boundary = self.nodes[n_coarse:]

        x_k_half, _ = coarse_posterior.transform(z_coarse)
        if t_k > t_b:
            xi_from_coarse, _ = propagate_si_with_stm(
                x_k_half, t_b - t_k, compute_stm=False, max_substep_sec=max_substep_sec
            )
        else:
            xi_from_coarse = x_k_half
        xi_from_boundary, _ = boundary.posterior.transform(z_boundary)
        xi_all = torch.cat((xi_from_coarse, xi_from_boundary), dim=0)

        # Single unified segmented forward RK4 map & composed STM across t_b -> t_1 -> ... -> t_m -> t_k!
        curr_states = xi_all
        curr_t = t_b
        F_kb = torch.eye(6, device=xi_all.device, dtype=xi_all.dtype).unsqueeze(0).expand(n_total, 6, 6).clone()
        ll_all = xi_all.new_zeros(n_total)
        for rec in window_records:
            dt_step = float(rec.epoch) - curr_t
            if dt_step > 0.0:
                curr_states, phi_step = propagate_si_with_stm(
                    curr_states, dt_step, compute_stm=True, max_substep_sec=max_substep_sec
                )
                assert phi_step is not None
                F_kb = phi_step @ F_kb
                curr_t = float(rec.epoch)
            ll_all = ll_all + rec.emission.log_kernel(
                curr_states, rec.station_state_si.to(curr_states), rec.measured.to(curr_states)
            )
        if t_k > curr_t:
            curr_states, phi_tail = propagate_si_with_stm(
                curr_states, t_k - curr_t, compute_stm=True, max_substep_sec=max_substep_sec
            )
            assert phi_tail is not None
            F_kb = phi_tail @ F_kb
        x_k_all = curr_states

        # Pre-softmax finiteness & positive-orientation check on the composed discrete forward map
        sign_kb, logdet_kb = torch.linalg.slogdet(F_kb)
        valid_map = (
            torch.isfinite(xi_all).all(dim=-1)
            & torch.isfinite(x_k_all).all(dim=-1)
            & torch.isfinite(F_kb).all(dim=(-2, -1))
            & (sign_kb > 0)
            & torch.isfinite(logdet_kb)
            & torch.isfinite(ll_all)
        )
        if not bool(valid_map.any()):
            raise FloatingPointError("No valid finite forward trajectories in left-boundary window calibration")

        safe_xk = torch.where(valid_map.unsqueeze(-1), x_k_all, coarse_posterior.center)
        safe_xi = torch.where(valid_map.unsqueeze(-1), xi_all, boundary.posterior.center)
        log_q_coarse_raw = coarse_posterior.log_prob(safe_xk) + torch.where(
            valid_map, logdet_kb, torch.zeros_like(logdet_kb)
        )
        log_q_coarse_at_b = torch.where(
            valid_map & torch.isfinite(log_q_coarse_raw),
            log_q_coarse_raw,
            torch.full_like(log_q_coarse_raw, -torch.inf),
        )
        log_q_boundary_raw = boundary.posterior.log_prob(safe_xi)
        log_q_boundary = torch.where(
            valid_map & torch.isfinite(log_q_boundary_raw),
            log_q_boundary_raw,
            torch.full_like(log_q_boundary_raw, -torch.inf),
        )
        log_g_mix = torch.logaddexp(
            math.log(w_c) + log_q_coarse_at_b,
            math.log(w_b) + log_q_boundary,
        )
        mix_valid = valid_map & torch.isfinite(log_g_mix)
        if not bool(mix_valid.any()):
            raise FloatingPointError("Zero finite mixture support in left-boundary window calibration")

        log_w_target = torch.where(
            mix_valid & torch.isfinite(log_q_boundary),
            log_q_boundary + ll_all - log_g_mix,
            torch.full_like(log_g_mix, -torch.inf),
        )
        log_w_base = torch.where(
            mix_valid & torch.isfinite(log_q_coarse_at_b),
            log_q_coarse_at_b - log_g_mix,
            torch.full_like(log_g_mix, -torch.inf),
        )
        if not bool(torch.isfinite(log_w_target).any() & torch.isfinite(log_w_base).any()):
            raise FloatingPointError("Zero finite target or base weight in left-boundary window calibration")

        target_weights = log_w_target.softmax(0)
        base_weights = log_w_base.softmax(0)
        ess = float(1.0 / target_weights.square().sum())
        ess_fraction = ess / float(n_total)

        calibrated = coarse_posterior
        projection_applied = False
        if (
            project_to_spline
            and self.estimator != "qr"
            and coarse_posterior.ray_prior is None
            and ess >= float(min_ess_for_projection)
        ):
            # Full-window reference STM geometry pulled back cleanly to coarse_epoch (rank 6, exact epochs!)
            scale = coarse_posterior.scale
            ref_x = coarse_posterior.center
            ref_t = t_k
            phi_ref_scaled = torch.eye(6, device=ref_x.device, dtype=ref_x.dtype)
            g_sum = ref_x.new_zeros(6)
            d_sum = ref_x.new_zeros(6)
            b_sq_sum = ref_x.new_zeros(())
            B_sq_sum = ref_x.new_zeros(())
            for rec in reversed(window_records):
                dt_back = float(rec.epoch) - ref_t
                if dt_back < 0.0:
                    ref_x, phi_seg = propagate_si_with_stm(
                        ref_x, dt_back, compute_stm=True, max_substep_sec=max_substep_sec
                    )
                    assert phi_seg is not None
                    phi_seg_scaled = phi_seg * scale[None, :] / scale[:, None]
                    phi_ref_scaled = phi_seg_scaled @ phi_ref_scaled
                    ref_t = float(rec.epoch)
                ref_at_i = WarpedOrbitPosterior(
                    ref_x,
                    phi_ref_scaled @ coarse_posterior.root,
                    coarse_posterior.shape,
                    coarse_posterior.warp,
                )
                H_i, b_i = rec.emission.reference_rows(
                    ref_at_i,
                    rec.station_state_si.to(ref_x),
                    rec.measured.to(ref_x),
                )
                B_i = H_i @ ref_at_i.root
                g_sum = g_sum + B_i.T @ b_i
                d_sum = d_sum + B_i.square().sum(0)
                b_sq_sum = b_sq_sum + b_i.square().sum()
                B_sq_sum = B_sq_sum + B_i.square().sum()

            geometry = torch.cat(
                (g_sum, d_sum, b_sq_sum.sqrt().reshape(1), B_sq_sum.sqrt().reshape(1))
            )
            chart_k = coarse_posterior.standardize(safe_xk)
            last_rec = window_records[-1]
            ray = F.normalize(
                coarse_posterior.center[:3] - last_rec.station_state_si[:3].to(coarse_posterior.center),
                dim=0,
            )
            ordering = F.normalize(coarse_posterior.root[:3].T @ ray, dim=0)
            calibrated, _ = self._project(
                coarse_posterior, chart_k, chart_k, base_weights, target_weights, geometry, ordering, False
            )
            projection_applied = True

        return dict(
            calibrated_posterior=calibrated,
            window_states_k=safe_xk,
            valid_node_mask=mix_valid,
            target_weights=target_weights,
            base_weights=base_weights,
            ess=ess,
            ess_fraction=ess_fraction,
            projection_applied=projection_applied,
            valid_node_count=int(mix_valid.sum().item()),
            boundary_epoch=t_b,
            target_epoch=t_k,
        )

    def _advance(self, state, now, raw, station, station_id, reliable, *, truth=None):
        dt = now - state.epoch
        if (
            state.initial_obs_ray is not None
            and state.initial_obs_epoch is not None
            and dt == 0.0
            and abs(now - state.initial_obs_epoch) == 0.0
            and torch.allclose(F.normalize(raw, dim=0), state.initial_obs_ray.to(raw), atol=1.0e-12, rtol=0.0)
        ):
            raise ValueError(
                "The initial LOS ray used by start_track_from_ray was already consumed at this epoch"
            )
        learning = truth is not None
        # Sample one residual stage per frame for CFM; all stages still execute.
        selected = int(torch.randint(self.steps + 1, ()).item()) if learning else -1
        prior, teacher = self._predict(
            state.posterior, dt, ledger=state.ledger, want_teacher=(selected == 0)
        )
        with torch.no_grad():
            states, _ = prior.transform(self.nodes)
            prior_mean = states.mean(0)
            nominal = F.normalize(prior_mean[:3] - station[:3], dim=0)
            _, sensor_axes = build_los_frame(nominal)
            sigma = state.noise.sigma
            ctx = self.sensor.context(nominal, station, state.previous_innovation, dt, sigma)
            bias, R = self.sensor.moments(ctx, self.steps, self.sensor_samples, state.generator)
            emission = SphericalLOS(nominal, sensor_axes, bias, R, sigma)
            obs = F.normalize(raw, dim=0)
            measured, normalizer = emission.observation(obs)
            predicted_los, obs_nll, cone, error = emission.predictive(
                states, station, self.sensor_uniform, measured, obs, normalizer
            )
        law = prior
        for stage in range(1, self.steps + 1):
            with torch.no_grad():
                H, b = emission.reference_rows(law, station, measured)
                ray = F.normalize(law.center[:3] - station[:3], dim=0)
                direction = F.normalize(law.root[:3].T @ ray, dim=0)
            law, auxiliary = self._condition(
                law,
                H,
                b,
                lambda x: emission.log_kernel(x, station, measured),
                power=1 / self.steps,
                ordering=direction,
                want_teacher=(selected == stage),
                position_only=True,
            )
            if auxiliary is not None:
                teacher = auxiliary
        with torch.no_grad():
            mean, covariance = law.moments(self.nodes)
            if not bool(torch.isfinite(mean).all() & torch.isfinite(covariance).all()):
                raise FloatingPointError("Non-finite warped orbit moments")
            state.previous_innovation = obs - F.normalize(mean[:3] - station[:3], dim=0)
            state.noise.observe(
                now, raw.detach().cpu().numpy(), station.detach().cpu().numpy(), station_id, reliable
            )
            state.epoch, state.posterior = now, law if learning else law.detached()
            state.count += 1
        result = dict(
            prior_state_si=prior_mean,
            posterior_state_si=mean,
            covariance_si=covariance,
            predicted_los=predicted_los,
            angular_covariance=sigma**2 * R,
            observation_nll=obs_nll,
            distribution=law,
            emission=emission,
            measured=measured,
            los_cone90_rad=cone,
            los_error_rad=error,
        )
        if learning:
            true_ray = F.normalize(truth[:3] - station[:3], dim=0)
            angular = sensor_axes.T @ (obs - true_ray) / sigma
            # SI units add a constant to the density loss; normalize by state dimension.
            density_loss = -law.log_prob(truth) / 6
            cfm = (
                teacher.flow_matching_loss(self.warp, self.sensor_samples)
                if teacher is not None
                else density_loss.new_zeros(())
            )
            result["loss"] = density_loss + cfm + self.sensor.loss(angular[None], ctx[None]) / 2
        return result

    @torch.no_grad()
    def step(
        self, state, time_sec, observed_los, station_state_si, *, station_id=None, station_id_reliable=None
    ):
        raw = torch.as_tensor(observed_los).to(self.nodes)
        station = torch.as_tensor(station_state_si).to(self.nodes)
        return self._advance(state, float(time_sec), raw, station, station_id, station_id_reliable)

    def _frames(self, record, *, training=False, unroll=1):
        state = self.start_track(
            record["initial_state_si"],
            record["init_time_sec"],
            initial_station_si=record.get("initial_station_si"),
            initial_ref_cov_scaled=record.get("initial_ref_cov_scaled"),
            seed=record.get("seed", 20261028),
        )
        times = record["times_sec"]
        obs = torch.as_tensor(record["observed_los"]).to(self.nodes)
        stations = torch.as_tensor(record["station_states_si"]).to(self.nodes)
        ids, reliable = record.get("station_ids"), record.get("station_id_reliable")
        truth = torch.as_tensor(record["truth_states_si"]).to(self.nodes) if training else None
        for frame in observation_frames(times, record.get("valid_mask"), state.epoch):
            k = frame.index
            try:
                out = self._advance(
                    state,
                    frame.time_sec,
                    obs[k],
                    stations[k],
                    None if ids is None else int(ids[k]),
                    None if reliable is None else bool(reliable[k]),
                    truth=None if truth is None else truth[k],
                )
            except (FloatingPointError, torch.linalg.LinAlgError, OverflowError) as error:
                raise FrameNumericalError(frame, error) from error
            if training and state.count % unroll == 0:
                state.posterior = state.posterior.detached()
            yield k, out

    def training_loss_chunks(self, record, unroll=2):
        """Sum each truncated chunk; shape credit passes between consecutive valid arrivals."""
        if unroll < 1:
            raise ValueError("Unroll length must be positive")
        terms = []
        for _, out in self._frames(record, training=True, unroll=unroll):
            terms.append(out["loss"])
            if len(terms) == unroll:
                yield torch.stack(terms).sum()
                terms = []
        if terms:
            yield torch.stack(terms).sum()

    @torch.no_grad()
    def rollout_track(
        self,
        *,
        initial_state_si,
        init_time_sec,
        times_sec,
        observed_los,
        station_states_si,
        valid_mask=None,
        initial_station_si=None,
        initial_ref_cov_scaled=None,
        station_ids=None,
        station_id_reliable=None,
        seed=20261028,
        score_states_si=None,
    ):
        record = dict(
            initial_state_si=initial_state_si,
            init_time_sec=init_time_sec,
            times_sec=times_sec,
            observed_los=observed_los,
            station_states_si=station_states_si,
            valid_mask=valid_mask,
            initial_station_si=initial_station_si,
            initial_ref_cov_scaled=initial_ref_cov_scaled,
            station_ids=station_ids,
            station_id_reliable=station_id_reliable,
            seed=seed,
        )
        n = len(times_sec)
        priors, posts = self.nodes.new_zeros((n, 6)), self.nodes.new_zeros((n, 6))
        rays, nll = self.nodes.new_zeros((n, 3)), self.nodes.new_zeros(n)
        density_nll = self.nodes.new_zeros(n) if score_states_si is not None else None
        affine_nll = self.nodes.new_zeros(n) if score_states_si is not None else None
        hpd = self.nodes.new_zeros(n) if score_states_si is not None else None
        cone, angle = self.nodes.new_zeros(n), self.nodes.new_zeros(n)
        count = 0
        for k, out in self._frames(record):
            priors[k], posts[k] = out["prior_state_si"], out["posterior_state_si"]
            nll[k], rays[k] = out["observation_nll"], out["predicted_los"]
            cone[k], angle[k] = out["los_cone90_rad"], out["los_error_rad"]
            if density_nll is not None:
                # Evaluation only: predictions and the next track state are already committed.
                value = torch.as_tensor(score_states_si[k]).to(self.nodes)
                posterior = out["distribution"]
                density_nll[k] = -posterior.log_prob(value)
                affine_nll[k] = posterior.log_affine_volume() - standard_normal_log_prob(
                    posterior.standardize(value)
                )
                _, ld = posterior.transform(self.nodes)
                hpd[k] = -density_nll[k] >= torch.quantile(standard_normal_log_prob(self.nodes) - ld, 0.10)
            count += 1
        return dict(
            prior_states_si=priors,
            posterior_states_si=posts,
            predicted_los=rays,
            observation_nll=nll,
            posterior_nll_si=density_nll,
            reference_nll_si=affine_nll,
            posterior_hpd90=hpd,
            los_cone90_rad=cone,
            los_error_rad=angle,
            processed_frames=count,
        )
