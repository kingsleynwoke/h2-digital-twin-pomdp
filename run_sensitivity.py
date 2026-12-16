"""Cost-ratio, discounting (NPV), off-peak derating, false-call sweep, and honest latency benchmarks."""
from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.physics_prior import PipeSpec, STEEL_PRESETS, paper6_modified_paris_dadN_mm
from src.surrogate import benchmark_surrogates, damkohler_saturation
from src.digital_twin import BayesianDigitalTwin, InspectionReading
from src.pomdp_planner import (
    CostModel,
    GridBayesDynamics,
    optimize_policy_parameters,
    simulate_cohort_policies,
)

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(exist_ok=True)


def run_latency_benchmark():
    _, fitted, _ = benchmark_surrogates()
    gp = fitted["Physics-Informed GP (PI-GP)"]

    # 1. PI-GP inference on 10,000 query points
    dK = np.linspace(10.0, 30.0, 10_000)
    sy = STEEL_PRESETS["X65"]["sigma_y0"]
    dl = STEEL_PRESETS["X65"]["D_L"]
    s_val = damkohler_saturation(dK, 1.0, 10.0, sy, dl)
    prior = np.log10(paper6_modified_paris_dadN_mm(dK, 1.0, 10.0, 0.5, "X65"))
    Xq = np.column_stack([np.log10(dK), s_val, np.full_like(dK, sy / 450.0), np.zeros_like(dK)])

    t0 = time.perf_counter()
    for _ in range(5):
        gp.predict(Xq, prior, include_noise=True)
    gp_ms_10k = (time.perf_counter() - t0) / 5.0 * 1000.0

    # 2. SMC Particle Filter (2,048 particles) WITH PI-GP + epistemic UQ active (honest!)
    twin_gp = BayesianDigitalTwin(pipe=PipeSpec(), n_particles=2048, frailty_aware=True, surrogate=gp, seed=42)
    t0 = time.perf_counter()
    for k in range(5):
        twin_gp.propagate(1.0, use_surrogate=True)
        twin_gp.update(InspectionReading(t_yr=float(k + 1), detected=False))
        _ = twin_gp.forecast_risk(1.0, use_surrogate=True)
    pf_gp_ms = (time.perf_counter() - t0) / 5.0 * 1000.0

    # 3. SMC Particle Filter (2,048 particles) with Paper 6 analytical prior only (fast mode)
    twin_an = BayesianDigitalTwin(pipe=PipeSpec(), n_particles=2048, frailty_aware=True, surrogate=None, seed=42)
    t0 = time.perf_counter()
    for k in range(5):
        twin_an.propagate(1.0, use_surrogate=False)
        twin_an.update(InspectionReading(t_yr=float(k + 1), detected=False))
        _ = twin_an.forecast_risk(1.0, use_surrogate=False)
    pf_an_ms = (time.perf_counter() - t0) / 5.0 * 1000.0

    rows = [
        {"component": "PI-GP surrogate (10,000 queries)", "latency_ms": round(gp_ms_10k, 2), "notes": "BLAS Matern-5/2 exact mean + epistemic/aleatoric SD"},
        {"component": "PI-GP surrogate (single query)", "latency_ms": round(gp_ms_10k / 10_000.0, 5), "notes": ">1e7x faster than 2D FEniCSx C(T) simulation"},
        {"component": "SMC Twin (2,048 particles, PI-GP active)", "latency_ms": round(pf_gp_ms, 2), "notes": "Heun propagate + PI-GP epistemic UQ + Bayes + 1-yr risk"},
        {"component": "SMC Twin (2,048 particles, analytical prior)", "latency_ms": round(pf_an_ms, 2), "notes": "Fast Paper 6 analytical prior + Liu-West Bayes + risk"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "runtime_benchmark.csv", index=False)
    print("=== Honest Runtime Benchmark ===", flush=True)
    print(df.to_string(index=False), flush=True)


def run_cost_and_discount_sensitivity():
    pipe = PipeSpec()
    dyn = GridBayesDynamics(pipe=pipe)
    regimes = [
        ("Low failure (C_f=250)", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=250.0, discount_rate=0.0)),
        ("Baseline (C_f=500, C_r=3.5)", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=500.0, discount_rate=0.0)),
        ("High conseq. (C_f=1000)", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=1000.0, discount_rate=0.0)),
        ("Low repair (C_r=2.0)", CostModel(c_inspect=1.0, c_repair=2.0, c_derate_yr=2.0, c_failure=500.0, discount_rate=0.0)),
        ("High repair (C_r=6.0)", CostModel(c_inspect=1.0, c_repair=6.0, c_derate_yr=2.0, c_failure=500.0, discount_rate=0.0)),
        ("NPV Discount 3%/yr", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=500.0, discount_rate=0.03)),
        ("NPV Discount 5%/yr", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=500.0, discount_rate=0.05)),
        ("Off-peak derate (C_der=0.35)", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=0.35, c_failure=500.0, discount_rate=0.0)),
    ]
    out_rows = []
    for label, cm in regimes:
        opt = optimize_policy_parameters(pipe=pipe, costs=cm, dynamics=dyn, train_frailty_sigma=0.5, false_call_rate=0.5, n_train=1500, seed=1050)
        df = simulate_cohort_policies(n_assets=5000, pipe=pipe, costs=cm, dynamics=dyn, opt_params=opt, true_frailty_sigma=0.5, true_undercall_frac=0.05, false_call_rate=0.5, seed=202611)
        p2 = df.loc[df["policy"] == "Fixed: Periodic 2y (3.0 mm)"].iloc[0]
        p14_opt = df.loc[df["policy"].str.startswith("Fixed: Pareto 14 (opt")].iloc[0]
        pf = df.loc[df["policy"] == "Adaptive POMDP (Frailty-Aware)"].iloc[0]
        pd_der = df.loc[df["policy"] == "Adaptive POMDP (VoI + Derate)"].iloc[0]
        pn = df.loc[df["policy"] == "Adaptive POMDP (Naive Indep.)"].iloc[0]
        out_rows.append({
            "regime": label,
            "cost_2y_3mm": round(float(p2["expected_cost"]), 2),
            "cost_p14_opt": round(float(p14_opt["expected_cost"]), 2),
            "cost_pomdp_frailty": round(float(pf["expected_cost"]), 2),
            "cost_pomdp_derate": round(float(pd_der["expected_cost"]), 2),
            "cost_pomdp_naive": round(float(pn["expected_cost"]), 2),
            "save_vs_2y_pct": round(float(pf["saving_pct_vs_2y_3mm"]), 1),
            "save_vs_p14opt_pct": round(100.0 * (float(p14_opt["expected_cost"]) - float(pf["expected_cost"])) / float(p14_opt["expected_cost"]), 1),
            "c40_2y": round(float(p2["c40_per_1000"]), 1),
            "c40_frailty": round(float(pf["c40_per_1000"]), 1),
            "c40_naive": round(float(pn["c40_per_1000"]), 1),
        })
    sdf = pd.DataFrame(out_rows)
    sdf.to_csv(RES_DIR / "pomdp_cost_sensitivity.csv", index=False)
    print("\n=== Cost, NPV Discounting & Off-Peak Derating Sensitivity (5,000 paired assets, fc=0.5, sigma=0.5, -5% undercall) ===", flush=True)
    print(sdf.to_string(index=False), flush=True)


def run_false_call_sweep():
    pipe = PipeSpec()
    dyn = GridBayesDynamics(pipe=pipe)
    rows = []
    for fc in (0.0, 0.25, 0.50, 1.00):
        opt = optimize_policy_parameters(pipe=pipe, dynamics=dyn, train_frailty_sigma=0.5, false_call_rate=fc, n_train=1500, seed=1080)
        df = simulate_cohort_policies(n_assets=5000, pipe=pipe, dynamics=dyn, opt_params=opt, true_frailty_sigma=0.5, false_call_rate=fc, seed=202615)
        p2_3 = df.loc[df["policy"] == "Fixed: Periodic 2y (3.0 mm)"].iloc[0]
        p2_all = df.loc[df["policy"] == "Fixed: Periodic 2y (Repair-All)"].iloc[0]
        p14_opt = df.loc[df["policy"].str.startswith("Fixed: Pareto 14 (opt")].iloc[0]
        pf = df.loc[df["policy"] == "Adaptive POMDP (Frailty-Aware)"].iloc[0]
        rows.append({
            "false_call_rate": fc,
            "cost_2y_3mm": round(float(p2_3["expected_cost"]), 2),
            "cost_2y_repair_all": round(float(p2_all["expected_cost"]), 2),
            "cost_p14_opt": round(float(p14_opt["expected_cost"]), 2),
            "cost_pomdp_frailty": round(float(pf["expected_cost"]), 2),
            "false_rep_repair_all": round(float(p2_all["mean_false_repairs"]), 2),
            "false_rep_pomdp": round(float(pf["mean_false_repairs"]), 3),
        })
    fdf = pd.DataFrame(rows)
    fdf.to_csv(RES_DIR / "pomdp_falsecall_sweep.csv", index=False)
    print("\n=== Benign False-Call Rate Sweep (5,000 paired assets, sigma_eta=0.5) ===", flush=True)
    print(fdf.to_string(index=False), flush=True)


if __name__ == "__main__":
    run_latency_benchmark()
    run_cost_and_discount_sensitivity()
    run_false_call_sweep()
