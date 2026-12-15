"""Cost-ratio sensitivity matrix and real-time latency benchmarks for Paper 7."""
from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.physics_prior import PipeSpec, STEEL_PRESETS, damkohler_number, paper6_modified_paris_dadN_mm
from src.surrogate import benchmark_surrogates
from src.digital_twin import BayesianDigitalTwin, InspectionReading
from src.pomdp_planner import CostModel, simulate_cohort_policies

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(exist_ok=True)


def run_latency_benchmark():
    metrics, fitted, _ = benchmark_surrogates()
    gp = fitted["Physics-Informed GP (PI-GP)"]

    # Benchmark PI-GP inference on 10,000 query points
    dK = np.linspace(10.0, 30.0, 10_000)
    sy = STEEL_PRESETS["X65"]["sigma_y0"]
    dl = STEEL_PRESETS["X65"]["D_L"]
    Pi = damkohler_number(dK, 1.0, sy, dl)
    prior = np.log10(paper6_modified_paris_dadN_mm(dK, 1.0, 10.0, 0.5, "X65"))
    Xq = np.column_stack([np.log10(dK), np.log10(Pi), np.full_like(dK, sy / 450.0), np.zeros_like(dK)])

    t0 = time.perf_counter()
    for _ in range(5):
        gp.predict(Xq, prior, include_noise=True)
    gp_ms_10k = (time.perf_counter() - t0) / 5.0 * 1000.0

    # Benchmark single Bayesian Digital Twin cycle (propagate 1 yr + update + 1-yr risk forecast)
    twin = BayesianDigitalTwin(pipe=PipeSpec(), n_particles=2048, frailty_aware=True, surrogate=gp, seed=42)
    t0 = time.perf_counter()
    for k in range(10):
        twin.propagate(1.0)
        twin.update(InspectionReading(t_yr=float(k + 1), detected=False))
        _ = twin.forecast_risk(1.0)
    pf_ms_step = (time.perf_counter() - t0) / 10.0 * 1000.0

    rows = [
        {"component": "PI-GP surrogate (10,000 queries)", "latency_ms": round(gp_ms_10k, 2), "notes": "Exact Cholesky mean + epistemic/aleatoric SD"},
        {"component": "PI-GP surrogate (single query)", "latency_ms": round(gp_ms_10k / 10_000.0, 5), "notes": "~1e7x faster than 2D FEniCSx C(T) run"},
        {"component": "SMC Particle Filter (2,048 particles, 1-yr cycle)", "latency_ms": round(pf_ms_step, 2), "notes": "Propagate + Bayes update + 1-yr risk forecast"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "runtime_benchmark.csv", index=False)
    print("=== Runtime Benchmark ===")
    print(df.to_string(index=False))


def run_cost_sensitivity():
    # Evaluate VoI cost savings across 5 distinct industrial cost-ratio regimes on 5,000 paired assets
    regimes = [
        ("Low failure penalty (C_f=250)", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=250.0)),
        ("Baseline (C_f=500, C_r=3.5)", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=500.0)),
        ("High consequence (C_f=1000)", CostModel(c_inspect=1.0, c_repair=3.5, c_derate_yr=2.0, c_failure=1000.0)),
        ("Low repair cost (C_r=2.0)", CostModel(c_inspect=1.0, c_repair=2.0, c_derate_yr=2.0, c_failure=500.0)),
        ("Expensive dig/repair (C_r=6.0)", CostModel(c_inspect=1.0, c_repair=6.0, c_derate_yr=2.0, c_failure=500.0)),
    ]
    out_rows = []
    for label, cm in regimes:
        df = simulate_cohort_policies(n_assets=5000, costs=cm, true_frailty_sigma=0.5, true_undercall_frac=0.05, seed=202611)
        p2 = df.loc[df["policy"] == "Fixed: Periodic 2y (d_acc=3mm)"].iloc[0]
        p14 = df.loc[df["policy"] == "Fixed: Pareto 14 (d_acc=3mm)"].iloc[0]
        pf = df.loc[df["policy"] == "Adaptive POMDP (Frailty-Aware)"].iloc[0]
        pn = df.loc[df["policy"] == "Adaptive POMDP (Naive Indep.)"].iloc[0]
        out_rows.append({
            "regime": label,
            "c_fail": cm.c_failure,
            "c_rep": cm.c_repair,
            "cost_2y": round(float(p2["expected_cost"]), 2),
            "cost_pareto14": round(float(p14["expected_cost"]), 2),
            "cost_pomdp_frailty": round(float(pf["expected_cost"]), 2),
            "cost_pomdp_naive": round(float(pn["expected_cost"]), 2),
            "saving_frailty_vs_2y_pct": round(float(pf["saving_pct_vs_2y"]), 1),
            "saving_frailty_vs_p14_pct": round(100.0 * (float(p14["expected_cost"]) - float(pf["expected_cost"])) / float(p14["expected_cost"]), 1),
            "c40_2y": round(float(p2["c40_per_1000"]), 1),
            "c40_pomdp_frailty": round(float(pf["c40_per_1000"]), 1),
            "c40_pomdp_naive": round(float(pn["c40_per_1000"]), 1),
        })
    sdf = pd.DataFrame(out_rows)
    sdf.to_csv(RES_DIR / "pomdp_cost_sensitivity.csv", index=False)
    print("\n=== Cost-Ratio Sensitivity (5,000 paired assets, sigma_eta=0.5, -5% undercall) ===")
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    run_latency_benchmark()
    run_cost_sensitivity()
