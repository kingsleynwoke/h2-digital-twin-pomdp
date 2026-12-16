"""Automated verification tests for h2-digital-twin-pomdp."""
import unittest
import numpy as np

from src.physics_prior import (
    PipeSpec,
    bs7910_air_dadN_mm,
    paper6_modified_paris_dadN_mm,
    emat_pod,
)
from src.surrogate import load_nist_dataset, benchmark_surrogates
from src.digital_twin import BayesianDigitalTwin, InspectionReading
from src.pomdp_planner import CostModel, GridBayesDynamics, simulate_cohort_policies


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

    def test_surrogate_pigrp_beats_baselines_ood(self):
        df = load_nist_dataset()
        self.assertEqual(len(df), 65)
        metrics, fitted, _ = benchmark_surrogates(df)
        self.assertEqual(len(metrics), 5)
        by_name = {m.name: m for m in metrics}
        pi_m = by_name["Physics-Informed GP (PI-GP)"]
        bb_m = by_name["Black-Box GP (Const. Mean)"]
        lin_m = by_name["Log-Linear-Mean GP (Paris)"]
        phys_m = by_name["Pure Physics Prior (Paper 6)"]
        # PI-GP beats Pure Physics on CV and X52->X70, beats Black-Box on high-dK & X52->X70, beats Linear on freq & X52->X70
        self.assertLess(pi_m.cv_rmse, 0.5 * phys_m.cv_rmse)
        self.assertLess(pi_m.ood_dk_rmse, bb_m.ood_dk_rmse)
        self.assertLess(pi_m.x52_to_x70_rmse, phys_m.x52_to_x70_rmse)
        self.assertLess(pi_m.x52_to_x70_rmse, lin_m.x52_to_x70_rmse)
        self.assertLess(pi_m.freq_1to01_rmse, lin_m.freq_1to01_rmse)
        self.assertGreaterEqual(pi_m.cv_picp95, 0.85)

    def test_particle_filter_pigrp_liuwest_and_frailty(self):
        pipe = PipeSpec()
        _, fitted, _ = benchmark_surrogates()
        gp = fitted["Physics-Informed GP (PI-GP)"]
        twin_f = BayesianDigitalTwin(pipe=pipe, n_particles=512, frailty_aware=True, surrogate=gp, seed=11)
        twin_n = BayesianDigitalTwin(pipe=pipe, n_particles=512, frailty_aware=False, surrogate=gp, seed=11)
        for yr in (0.0, 2.0, 4.0):
            if yr > 0:
                twin_f.propagate(2.0, use_surrogate=True)
                twin_n.propagate(2.0, use_surrogate=True)
            twin_f.update(InspectionReading(t_yr=yr, detected=False))
            twin_n.update(InspectionReading(t_yr=yr, detected=False))
        snap_f = twin_f.snapshot(compute_rul=False)
        snap_n = twin_n.snapshot(compute_rul=False)
        self.assertGreater(snap_f.a_p95_mm, snap_n.a_p95_mm)
        self.assertLess(snap_f.eta_mean, 0.0)

        # Precise UT detection strictly contracts credible interval width
        twin_ut = BayesianDigitalTwin(pipe=pipe, n_particles=512, frailty_aware=True, sizing_sigma_frac=0.03, seed=11)
        w0 = twin_ut.snapshot(compute_rul=False).a_p95_mm - twin_ut.snapshot(compute_rul=False).a_p05_mm
        twin_ut.update(InspectionReading(t_yr=0.0, detected=True, a_meas_m=0.0025, c_meas_m=0.014))
        w1 = twin_ut.snapshot(compute_rul=False).a_p95_mm - twin_ut.snapshot(compute_rul=False).a_p05_mm
        self.assertLess(w1, w0)

    def test_grid_bayes_pomdp_discounting_and_false_calls(self):
        pipe = PipeSpec()
        dyn = GridBayesDynamics(pipe=pipe)
        opt = {"fixed_opt_d_acc": {"periodic_2y": 2.0, "pareto_14": 2.0}, "pomdp_opt": {"r_insp": 0.004, "r_rep": 0.006}, "pomdp_derate_opt": {"r_insp": 0.004, "r_rep": 0.010, "r_der": 0.018}}
        df0 = simulate_cohort_policies(n_assets=400, pipe=pipe, costs=CostModel(discount_rate=0.0), dynamics=dyn, opt_params=opt, true_frailty_sigma=0.8, false_call_rate=0.5, seed=99)
        df3 = simulate_cohort_policies(n_assets=400, pipe=pipe, costs=CostModel(discount_rate=0.03), dynamics=dyn, opt_params=opt, true_frailty_sigma=0.8, false_call_rate=0.5, seed=99)
        self.assertEqual(len(df0), 8)
        self.assertTrue(np.all(np.isfinite(df0["expected_cost"].values)))
        # Discounted NPV cost must be strictly lower than undiscounted cost
        self.assertLess(float(df3["expected_cost"].mean()), float(df0["expected_cost"].mean()))
        # Repair-All must incur strictly more false excavations than Frailty-Aware POMDP
        rep_all_fc = float(df0.loc[df0["policy"] == "Fixed: Periodic 2y (Repair-All)", "mean_false_repairs"].iloc[0])
        pomdp_fc = float(df0.loc[df0["policy"] == "Adaptive POMDP (Frailty-Aware)", "mean_false_repairs"].iloc[0])
        self.assertGreater(rep_all_fc, pomdp_fc)


if __name__ == "__main__":
    unittest.main()
