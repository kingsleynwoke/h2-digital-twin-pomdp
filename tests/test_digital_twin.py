"""Automated verification tests for h2-digital-twin-pomdp."""
import unittest
import numpy as np

from src.physics_prior import (
    PipeSpec,
    damkohler_number,
    bs7910_air_dadN_mm,
    paper6_modified_paris_dadN_mm,
    newman_raju_pipe_sif,
    bs7910_fad_margin,
    emat_pod,
)
from src.surrogate import load_nist_dataset, benchmark_surrogates
from src.digital_twin import BayesianDigitalTwin, InspectionReading
from src.pomdp_planner import simulate_cohort_policies


class TestDigitalTwinSuite(unittest.TestCase):
    def test_physics_monotonicity_and_air_limit(self):
        dK = np.array([10.0, 15.0, 20.0, 25.0])
        air = bs7910_air_dadN_mm(dK)
        fast = paper6_modified_paris_dadN_mm(dK, freq_Hz=10.0, p_H2_MPa=5.5, grade="X52")
        slow = paper6_modified_paris_dadN_mm(dK, freq_Hz=1e-4, p_H2_MPa=5.5, grade="X52")
        self.assertTrue(np.all(slow >= fast))
        self.assertTrue(np.all(fast >= air - 1e-15))
        zero_h2 = paper6_modified_paris_dadN_mm(dK, freq_Hz=1.0, p_H2_MPa=0.0, grade="X52")
        np.testing.assert_allclose(zero_h2, air)

    def test_pod_frailty_ordering(self):
        p_neg = emat_pod(0.00318, 0.020, frailty_eta=-1.5)
        p_zero = emat_pod(0.00318, 0.020, frailty_eta=0.0)
        p_pos = emat_pod(0.00318, 0.020, frailty_eta=+1.5)
        self.assertLess(p_neg, p_zero)
        self.assertLess(p_zero, p_pos)
        self.assertAlmostEqual(float(p_zero), 0.81, places=2)

    def test_surrogate_pigrp_beats_blackbox_ood(self):
        df = load_nist_dataset()
        self.assertEqual(len(df), 65)
        metrics, fitted, _ = benchmark_surrogates(df)
        pi_m = [m for m in metrics if "Physics-Informed" in m.name][0]
        bb_m = [m for m in metrics if "Black-Box" in m.name][0]
        # PI-GP must beat black-box GP on both high-dK extrapolation and blind X52->X70 transfer
        self.assertLess(pi_m.ood_rmse_log10, bb_m.ood_rmse_log10)
        self.assertLess(pi_m.logo_rmse_log10, 0.5 * bb_m.logo_rmse_log10)
        self.assertGreaterEqual(pi_m.cv_picp95, 0.85)

    def test_particle_filter_contraction_and_frailty_conservatism(self):
        pipe = PipeSpec()
        twin_f = BayesianDigitalTwin(pipe=pipe, n_particles=512, frailty_aware=True, seed=11)
        twin_n = BayesianDigitalTwin(pipe=pipe, n_particles=512, frailty_aware=False, seed=11)
        # Apply three consecutive missed inspections -> frailty-aware twin stays more conservative
        for yr in (0.0, 2.0, 4.0):
            if yr > 0:
                twin_f.propagate(2.0)
                twin_n.propagate(2.0)
            twin_f.update(InspectionReading(t_yr=yr, detected=False))
            twin_n.update(InspectionReading(t_yr=yr, detected=False))
        snap_f = twin_f.snapshot()
        snap_n = twin_n.snapshot()
        self.assertGreater(snap_f.a_p95_mm, snap_n.a_p95_mm)
        self.assertLess(snap_f.eta_mean, 0.0)  # Negative evidence shifts posterior frailty downward!

        # A surprise deep detection shifts posterior mean upward; a precise UT detection contracts CI
        twin_f.update(InspectionReading(t_yr=4.0, detected=True, a_meas_m=0.0050, c_meas_m=0.025))
        snap_det = twin_f.snapshot()
        self.assertGreater(snap_det.a_mean_mm, snap_f.a_mean_mm)
        twin_ut = BayesianDigitalTwin(pipe=pipe, n_particles=512, frailty_aware=True, sizing_sigma_frac=0.03, seed=11)
        w0 = twin_ut.snapshot().a_p95_mm - twin_ut.snapshot().a_p05_mm
        twin_ut.update(InspectionReading(t_yr=0.0, detected=True, a_meas_m=0.0025, c_meas_m=0.014))
        w1 = twin_ut.snapshot().a_p95_mm - twin_ut.snapshot().a_p05_mm
        self.assertLess(w1, w0)

    def test_pomdp_paired_rollout_runs_cleanly(self):
        df = simulate_cohort_policies(n_assets=400, true_frailty_sigma=0.8, seed=99)
        self.assertEqual(len(df), 6)
        self.assertTrue(np.all(np.isfinite(df["expected_cost"].values)))
        self.assertTrue(np.all(df["mean_inspections"].values >= 1.0))


if __name__ == "__main__":
    unittest.main()
