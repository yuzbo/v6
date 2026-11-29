"""Tests for Round 9/10 read-only historical smoothing, defensive window calibration, and ray cold start."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from tests.test_v1_v2_models import _make_synthetic_two_block_record
from v6.models.batched_physics import MU_EARTH_M3_S2, state_scale
from v6.models.posterior_warp import ContinuousRayPrior, WarpedOrbitPosterior
from v6.models.ppc_flow import (
    PPCOrbitFilter,
    WindowObservationRecord,
)
from v6.models.reprojection import propagate_si_with_stm


class TestPPCSmoothingCalibrationAndRayPrior(unittest.TestCase):
    def setUp(self) -> None:
        self.dtype = torch.float64

    def test_continuous_ray_prior_exact_bijection_domain_and_cold_start(self) -> None:
        # 1) Exact Round 8 non-axis-aligned checkpoint (log|det| = 56.12837693075541)
        z = torch.tensor([0.3, 0.4, -0.2, 0.6, -0.5, 0.3], dtype=self.dtype)
        station = torch.tensor([7.0e6, 0.0, 0.0], dtype=self.dtype)
        ray = torch.tensor([0.0, 1.0, 0.0], dtype=self.dtype)
        prior = ContinuousRayPrior(
            station_pos_si=station,
            obs_ray=ray,
            rho_median_m=3.0e6,
            log_rho_std=0.7,
            angle_std_rad=5.0e-4,
        )
        x, ld = prior.transform(z)
        z_back, inv_ld = prior.inverse(x)
        jac = torch.autograd.functional.jacobian(lambda v: prior.transform(v)[0], z)
        numeric_ld = torch.linalg.slogdet(jac).logabsdet
        self.assertAlmostEqual(float(ld), 56.12837693075541, places=10)
        self.assertAlmostEqual(float(ld), float(numeric_ld), places=10)
        self.assertLess(float((z_back - z).abs().max()), 1.0e-12)
        self.assertAlmostEqual(float(ld + inv_ld), 0.0, places=11)

        # Strictly bound specific energy E < 0
        energy = 0.5 * float(x[3:].square().sum()) - float(MU_EARTH_M3_S2) / float(x[:3].norm())
        self.assertLess(energy, 0.0)

        # Unbound state (v >= v_esc) and zero-range station state (rho == 0) return -inf cleanly
        x_unbound = x.clone()
        x_unbound[3:] = x_unbound[3:] * 20.0
        self.assertEqual(float(prior.log_prob(x_unbound)), -math.inf)
        x_at_station = torch.cat((station, torch.zeros(3, dtype=self.dtype)))
        self.assertEqual(float(prior.log_prob(x_at_station)), -math.inf)

        # Invalid zero LOS vector rejected cleanly
        with self.assertRaises(ValueError):
            ContinuousRayPrior(station_pos_si=station, obs_ray=torch.zeros(3, dtype=self.dtype))

        # 2) Exact ray-base cold-start preserves 100% positive range, 100% E < 0, and heavy tail!
        model = PPCOrbitFilter(steps=2, sensor_samples=2, nodes=32).eval()
        track_ray = model.start_track_from_ray(
            first_time_sec=0.0,
            first_observed_los=ray,
            first_station_state_si=torch.cat((station, torch.zeros(3, dtype=self.dtype))),
            rho_median_m=3.0e6,
            log_rho_std=0.7,
            exact_ray_base=True,
            seed=19,
        )
        self.assertEqual(track_ray.count, 1)
        self.assertIsNotNone(track_ray.posterior.ray_prior)
        gen = torch.Generator().manual_seed(123)
        samples = track_ray.posterior.sample(2048, generator=gen)
        rel = samples[:, :3] - station
        along_ray = rel @ ray
        energies = 0.5 * samples[:, 3:].square().sum(-1) - float(MU_EARTH_M3_S2) / samples[:, :3].norm(dim=-1)
        self.assertEqual(int((along_ray <= 0.0).sum()), 0)
        self.assertEqual(int((energies >= 0.0).sum()), 0)
        self.assertGreater(float(torch.quantile(along_ray, 0.99)) / 1000.0, 13000.0)

        # 3) Re-feeding identical first LOS at same epoch raises ValueError (no double counting!),
        #    while a genuinely distinct arrival at t0 or strictly later epochs work cleanly.
        with self.assertRaises(ValueError):
            model.step(
                track_ray,
                0.0,
                ray,
                torch.cat((station, torch.zeros(3, dtype=self.dtype))),
            )

        rec = _make_synthetic_two_block_record()
        track2 = model.start_track_from_ray(
            first_time_sec=float(rec["times_sec"][0]),
            first_observed_los=rec["observed_los"][0],
            first_station_state_si=rec["station_states_si"][0],
            rho_median_m=1.2e6,
            seed=19,
        )
        for k in (1, 2, 12, 13):
            out = model.step(
                track2,
                float(rec["times_sec"][k]),
                rec["observed_los"][k],
                rec["station_states_si"][k],
            )
            self.assertTrue(bool(torch.isfinite(out["posterior_state_si"]).all()))
        self.assertEqual(track2.count, 5)  # 1 initial ray + 4 stepped arrivals

    def test_historical_smoothing_exact_density_and_zero_causality_mutation(self) -> None:
        torch.manual_seed(41)
        rec = _make_synthetic_two_block_record()
        model = PPCOrbitFilter(steps=2, sensor_samples=2, nodes=32).eval()
        ix = [0, 1, 2, 12, 13]

        def _run_with_or_without_queries(do_queries: bool):
            track = model.start_track(rec["initial_state_si"], 0.0, seed=77)
            posts = []
            q_log = None
            for step_i, k in enumerate(ix):
                out = model.step(
                    track,
                    float(rec["times_sec"][k]),
                    rec["observed_los"][k],
                    rec["station_states_si"][k],
                )
                posts.append(out["posterior_state_si"].clone())
                if do_queries and step_i == 3:
                    rng_before = track.generator.get_state().clone()
                    rk4_before = track.ledger.rk4_substeps
                    t_hist = float(rec["times_sec"][0])
                    q_def = model.query_historical_moments(track, t_hist)
                    self.assertEqual(q_def.used_mode, "exact")
                    self.assertEqual(q_def.query_time_sec, t_hist)
                    self.assertEqual(q_def.info_cutoff_time_sec, float(rec["times_sec"][k]))
                    self.assertTrue(bool(torch.isfinite(q_def.mean).all()))
                    self.assertTrue(bool(torch.isfinite(q_def.covariance).all()))
                    lp = model.query_historical_log_prob(track, t_hist, rec["truth_states_si"][0])
                    self.assertTrue(bool(torch.isfinite(lp)))
                    with self.assertRaises(ValueError):
                        model.query_historical_moments(track, track.epoch + 1.0)
                    with self.assertRaises(ValueError):
                        model.query_historical_log_prob(track, track.epoch + 1.0, rec["truth_states_si"][0])
                    with self.assertRaises(ValueError):
                        model.query_historical_moments(track, t_hist, max_substep_sec=0.0)
                    torch.testing.assert_close(rng_before, track.generator.get_state())
                    self.assertEqual(rk4_before, track.ledger.rk4_substeps)
                    q_log = lp
            return torch.stack(posts), track.posterior.shape.clone(), q_log

        posts_plain, shape_plain, _ = _run_with_or_without_queries(False)
        posts_query, shape_query, q_log = _run_with_or_without_queries(True)
        self.assertIsNotNone(q_log)
        torch.testing.assert_close(posts_plain, posts_query, atol=0.0, rtol=0.0)
        torch.testing.assert_close(shape_plain, shape_query, atol=0.0, rtol=0.0)

    def test_historical_moments_default_exact_substep_wiring_and_auto_fallback(self) -> None:
        model = PPCOrbitFilter(nodes=64).eval()
        target = torch.tensor([7.8e6, 2.5e5, 1.2e5, -200.0, 7100.0, 1400.0], dtype=self.dtype)
        center_640, _ = propagate_si_with_stm(target, 640.0, compute_stm=False)
        center_3300, _ = propagate_si_with_stm(target, 3300.0, compute_stm=False)
        scale = state_scale(device=target.device, dtype=self.dtype)

        # 1) 640 s / 1000 km: default mode='exact' avoids 0-flip polynomial truncation error,
        #    AND max_substep_sec genuinely propagates into BOTH exact and jet modes!
        wide_root = torch.diag(torch.tensor([1.0e6] * 3 + [1000.0] * 3, dtype=self.dtype)) / scale[:, None]
        track_640 = model.start_track(target, 640.0, seed=5)
        track_640.posterior = WarpedOrbitPosterior(
            center_640, wide_root, torch.zeros(model.warp.shape_size, dtype=self.dtype), model.warp
        )
        res_default = model.query_historical_moments(track_640, 0.0)
        self.assertEqual(res_default.used_mode, "exact")
        res_jet_5 = model.query_historical_moments(track_640, 0.0, mode="jet", max_substep_sec=5.0)
        res_jet_80 = model.query_historical_moments(track_640, 0.0, mode="jet", max_substep_sec=80.0)
        self.assertGreater(float((res_jet_5.mean[:3] - res_jet_80.mean[:3]).norm()), 0.0)

        # 2) 3,300 s / 1000 km: mode='auto' detects orientation flips and falls back bitwise to exact
        track_3300 = model.start_track(target, 3300.0, seed=5)
        track_3300.posterior = WarpedOrbitPosterior(
            center_3300, wide_root, torch.zeros(model.warp.shape_size, dtype=self.dtype), model.warp
        )
        res_jet = model.query_historical_moments(track_3300, 0.0, mode="jet")
        res_auto = model.query_historical_moments(track_3300, 0.0, mode="auto")
        res_exact = model.query_historical_moments(track_3300, 0.0, mode="exact")
        self.assertGreater(res_jet.quadratic_flip_count, 0)
        self.assertEqual(res_auto.used_mode, "exact_fallback")
        torch.testing.assert_close(res_auto.mean, res_exact.mean, atol=0.0, rtol=0.0)
        torch.testing.assert_close(res_auto.covariance, res_exact.covariance, atol=0.0, rtol=0.0)

    def test_defensive_calibration_odd_min_budgets_heterogeneous_epoch_and_arrivals(self) -> None:
        torch.manual_seed(53)
        rec = _make_synthetic_two_block_record(
            pos_offset_m=(20000.0, -30000.0, 15000.0), vel_offset_mps=(-15.0, 20.0, -10.0)
        )

        # 1) Odd & minimum node budgets (N in {8, 9, 13, 17}): zero dropped nodes, finite weights!
        for n_nodes in (8, 9, 13, 17):
            m_small = PPCOrbitFilter(steps=2, sensor_samples=2, nodes=n_nodes).eval()
            tr = m_small.start_track(rec["initial_state_si"], 0.0, initial_station_si=rec["station_states_si"][0], seed=11)
            m_small.step(tr, float(rec["times_sec"][0]), rec["observed_los"][0], rec["station_states_si"][0])
            bnd = m_small.snapshot_window_boundary(tr)
            o1 = m_small.step(tr, float(rec["times_sec"][1]), rec["observed_los"][1], rec["station_states_si"][1])
            wrec = WindowObservationRecord(
                epoch=float(rec["times_sec"][1]),
                station_state_si=rec["station_states_si"][1],
                emission=o1["emission"],
                measured=o1["measured"],
                arrival_index=tr.count,
            )
            cal_s = m_small.calibrate_window_from_boundary(bnd, tr.posterior, tr.epoch, [wrec])
            self.assertEqual(len(cal_s["target_weights"]), n_nodes)
            self.assertEqual(len(cal_s["window_states_k"]), n_nodes)
            self.assertTrue(bool(torch.isfinite(cal_s["target_weights"]).all()))

        # 2) Heterogeneous end epoch (last obs at 660 s, coarse_epoch = 960 s) + same-epoch distinct arrival
        model = PPCOrbitFilter(steps=2, sensor_samples=2, nodes=64).eval()
        track = model.start_track(rec["initial_state_si"], 0.0, initial_station_si=rec["station_states_si"][0], seed=11)
        out0 = model.step(track, float(rec["times_sec"][0]), rec["observed_los"][0], rec["station_states_si"][0])
        boundary = model.snapshot_window_boundary(track)

        # Same-epoch distinct arrival allowed with explicit arrival_index > boundary.consumed_count,
        # while duplicate arrival_index <= boundary.consumed_count is rejected!
        dup_rec = WindowObservationRecord(
            epoch=boundary.epoch,
            station_state_si=rec["station_states_si"][0],
            emission=out0["emission"],
            measured=out0["measured"],
            arrival_index=boundary.consumed_count,
        )
        with self.assertRaises(ValueError):
            model.calibrate_window_from_boundary(boundary, track.posterior, track.epoch, [dup_rec])
        distinct_same_t = WindowObservationRecord(
            epoch=boundary.epoch,
            station_state_si=rec["station_states_si"][0],
            emission=out0["emission"],
            measured=out0["measured"],
            arrival_index=boundary.consumed_count + 1,
        )
        cal_same_t = model.calibrate_window_from_boundary(boundary, track.posterior, track.epoch, [distinct_same_t])
        self.assertTrue(bool(torch.isfinite(cal_same_t["target_weights"]).all()))

        # Multi-frame window ending at 660 s, calibrated at coarse_epoch = 960 s (300 s later!)
        win_records: list[WindowObservationRecord] = []
        for k in (1, 2, 12, 23):
            out_k = model.step(track, float(rec["times_sec"][k]), rec["observed_los"][k], rec["station_states_si"][k])
            win_records.append(
                WindowObservationRecord(
                    epoch=float(rec["times_sec"][k]),
                    station_state_si=rec["station_states_si"][k],
                    emission=out_k["emission"],
                    measured=out_k["measured"],
                    arrival_index=track.count,
                )
            )
        t_last = float(rec["times_sec"][23])
        t_future = t_last + 300.0
        coarse_future = model.predict(track.posterior, 300.0)
        rng_before = track.generator.get_state().clone()
        cal_het = model.calibrate_window_from_boundary(boundary, coarse_future, t_future, win_records)
        torch.testing.assert_close(rng_before, track.generator.get_state())
        self.assertEqual(cal_het["target_epoch"], t_future)
        self.assertTrue(bool(torch.isfinite(cal_het["target_weights"]).all()))
        self.assertTrue(bool(torch.isfinite(cal_het["calibrated_posterior"].center).all()))
        self.assertEqual(tuple(cal_het["valid_node_mask"].shape), (64,))

        # 3) Zero-weight non-finite node protection: weights @ window_states_k must stay finite (no 0 * NaN)!
        m8 = PPCOrbitFilter(steps=2, sensor_samples=2, nodes=8).eval()
        tr8 = m8.start_track(rec["initial_state_si"], 0.0, initial_station_si=rec["station_states_si"][0], seed=11)
        m8.step(tr8, float(rec["times_sec"][0]), rec["observed_los"][0], rec["station_states_si"][0])
        bnd8 = m8.snapshot_window_boundary(tr8)
        o8 = m8.step(tr8, float(rec["times_sec"][1]), rec["observed_los"][1], rec["station_states_si"][1])
        w8 = WindowObservationRecord(
            epoch=float(rec["times_sec"][1]),
            station_state_si=rec["station_states_si"][1],
            emission=o8["emission"],
            measured=o8["measured"],
            arrival_index=tr8.count,
        )
        orig_nodes = m8.nodes.clone()
        try:
            m8.nodes[0, 0] = float("nan")
            cal_nan = m8.calibrate_window_from_boundary(bnd8, tr8.posterior, tr8.epoch, [w8])
        finally:
            m8.nodes.copy_(orig_nodes)
        self.assertEqual(cal_nan["valid_node_count"], 7)
        self.assertFalse(bool(cal_nan["valid_node_mask"][0]))
        self.assertEqual(float(cal_nan["target_weights"][0]), 0.0)
        mean_cal = cal_nan["target_weights"] @ cal_nan["window_states_k"]
        self.assertTrue(bool(torch.isfinite(mean_cal).all()))

    def test_strict_checkpoint_backward_compatibility(self) -> None:
        ckpt_path = Path(__file__).resolve().parents[2] / "outputs/research_codex/ppc_validation/seed17_range_slice.pt"
        if not ckpt_path.exists():
            self.skipTest("Optional private validation checkpoint not present in standalone tree")
        model = PPCOrbitFilter(nodes=256).eval()
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)


if __name__ == "__main__":
    unittest.main()
