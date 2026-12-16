"""End-to-end experiment runner and 600 DPI publication figure suite for Paper 7.

Executes:
  1. Multi-fidelity surrogate benchmark (5 models x 5 interpolation/OOD splits on 65 NIST X52/X70 points).
  2. Live Bayesian Digital Twin tracking (PI-GP active, Heun truth, true Liu-West shrinkage, realistic
     noisy EMAT depth & length) + 200-flaw statistical calibration & coverage audit.
  3. 10,000-asset strictly out-of-sample paired CRN Grid-Bayes POMDP vs. Paper 3 open-loop schedules
     (at 3.0 mm, cost-optimal d_acc*, and Repair-All) under realistic benign false calls, severe
     persistent NDT frailty, systematic -10% EMAT undercall, and zero-false-call reference.
  4. Saves verified CSV tables in results/ and 4 multi-panel publication figures (PDF + 600 DPI PNG).
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from src.physics_prior import PipeSpec, STEEL_PRESETS, paper6_modified_paris_dadN_mm
from src.surrogate import (
    PhysicsInformedGP,
    benchmark_surrogates,
    damkohler_saturation,
    FEATURE_COLS,
)
from src.digital_twin import (
    BayesianDigitalTwin,
    InspectionReading,
    step_single_true_flaw_heun,
    run_smc_calibration_audit,
)
from src.pomdp_planner import (
    GridBayesDynamics,
    optimize_policy_parameters,
    simulate_cohort_policies,
)

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.size": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#5a6b78",
    "pdf.fonttype": 42,
    "axes.labelcolor": "#162936",
    "xtick.color": "#2f4150",
    "ytick.color": "#2f4150",
})
BLUE, RED, TEAL, AMBER, PURPLE, INK = "#156481", "#b8431b", "#248263", "#c4841d", "#6a4c93", "#182736"


def run_study1_surrogate():
    print("=== Study 1: 5-Model x 5-Split Multi-Fidelity Surrogate Benchmark (65 NIST X52/X70) ===", flush=True)
    metrics, fitted, df = benchmark_surrogates()
    mdf = pd.DataFrame([m.__dict__ for m in metrics])
    mdf.to_csv(RES_DIR / "surrogate_benchmark.csv", index=False)
    print(mdf[["name", "cv_rmse", "cv_nlpd", "ood_dk_rmse", "x52_to_x70_rmse", "x70_to_x52_rmse", "freq_1to01_rmse"]].to_string(index=False), flush=True)

    # Fig 1: (a) X52 OOD extrapolation curve (trained dK<=18, tested to 34) comparing PI-GP, Log-Linear GP, Black-Box GP
    #        (b) Grouped RMSE bar chart across 5-fold CV, High-dK OOD, Blind X52->X70, and 1Hz->0.1Hz
    tr_ood = df["dK"].values <= 18.0
    X = df[FEATURE_COLS].values
    y = df["log10_y"].values
    prior = df["log10_prior"].values

    gp_pi = PhysicsInformedGP(mean_mode="physics").fit(X[tr_ood], y[tr_ood], prior[tr_ood], n_restarts=5, seed=77)
    gp_lin = PhysicsInformedGP(mean_mode="linear").fit(X[tr_ood], y[tr_ood], prior[tr_ood], n_restarts=5, seed=77)
    gp_bb = PhysicsInformedGP(mean_mode="constant").fit(X[tr_ood], y[tr_ood], prior[tr_ood], n_restarts=5, seed=77)

    dK_grid = np.linspace(11.0, 34.0, 120)
    sy52 = STEEL_PRESETS["X52"]["sigma_y0"]
    dl52 = STEEL_PRESETS["X52"]["D_L"]
    s_grid = damkohler_saturation(dK_grid, 1.0, 5.5, sy52, dl52)
    prior_grid = np.log10(paper6_modified_paris_dadN_mm(dK_grid, 1.0, p_H2_MPa=5.5, R_ratio=0.5, grade="X52"))
    Xq = np.column_stack([np.log10(dK_grid), s_grid, np.full_like(dK_grid, sy52 / 450.0), np.zeros_like(dK_grid)])

    mu_pi, sd_pi, _ = gp_pi.predict(Xq, prior_grid, include_noise=True)
    mu_lin, _, _ = gp_lin.predict(Xq, prior_grid, include_noise=True)
    mu_bb, sd_bb, _ = gp_bb.predict(Xq, prior_grid, include_noise=True)

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.25))
    ax = axs[0]
    sub52 = df[(df["grade"] == "X52") & (df["condition"].str.contains("modern"))]
    tr_m = sub52["dK"] <= 18.0
    ax.axvspan(18.0, 34.0, color="#f2ece6", alpha=0.72, label="Extrapolation zone")
    ax.plot(dK_grid, 10 ** prior_grid, ":", color="#677884", lw=1.2, label="Damköhler prior")
    ax.plot(dK_grid, 10 ** mu_pi, "-", color=BLUE, lw=1.8, label="PI-GP (+95% CI)")
    ax.fill_between(dK_grid, 10 ** (mu_pi - 1.96 * sd_pi), 10 ** (mu_pi + 1.96 * sd_pi), color=BLUE, alpha=0.18)
    ax.plot(dK_grid, 10 ** mu_lin, "-.", color=TEAL, lw=1.35, label="Log-Linear GP")
    ax.plot(dK_grid, 10 ** mu_bb, "--", color=RED, lw=1.45, label="Black-Box GP")
    ax.scatter(sub52.loc[tr_m, "dK"], sub52.loc[tr_m, "da_dN"], s=20, color=INK, zorder=5, label="NIST train ($\\Delta K\\leq 18$)")
    ax.scatter(sub52.loc[~tr_m, "dK"], sub52.loc[~tr_m, "da_dN"], s=26, facecolors="white", edgecolors=RED, lw=1.2, zorder=6, label="NIST OOD test")
    ax.set_yscale("log")
    ax.set_xlim(11.5, 33.5)
    ax.set_ylim(4e-5, 1.5e-2)
    ax.set_xlabel("$\\Delta K$ (MPa$\\sqrt{\\mathrm{m}}$)")
    ax.set_ylabel("$da/dN$ (mm/cycle)")
    ax.set_title("(a)  NIST X52 high-$\\Delta K$ extrapolation", loc="left", fontsize=9.2, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.2, ncol=1)

    ax = axs[1]
    cats = ["5-fold\nCV", "High-$\\Delta K$\nOOD", "X52$\\to$X70\nTransfer", "1$\\to$0.1 Hz\nFreq."]
    by_name = {m.name: m for m in metrics}
    plot_models = [
        ("Physics-Informed GP (PI-GP)", "PI-GP (ours)", BLUE),
        ("Pure Physics Prior (Paper 6)", "Pure Physics", "#7a8b96"),
        ("Log-Linear-Mean GP (Paris)", "Log-Linear GP", TEAL),
        ("PI-Residual MLP Ensemble", "PI-MLP Ens.", PURPLE),
        ("Black-Box GP (Const. Mean)", "Black-Box GP", RED),
    ]
    x = np.arange(len(cats))
    w = 0.16
    for j, (full_name, short_lbl, col) in enumerate(plot_models):
        m = by_name[full_name]
        vals = [m.cv_rmse, m.ood_dk_rmse, m.x52_to_x70_rmse, m.freq_1to01_rmse]
        ax.bar(x + (j - 2.0) * w, vals, width=w, color=col, alpha=0.92, label=short_lbl)
    ax.set_xticks(x, cats, fontsize=7.6)
    ax.set_ylabel("RMSE ($\\log_{10}\\,da/dN$)")
    ax.set_ylim(0, 0.76)
    ax.set_title("(b)  Interpolation vs. multi-regime OOD", loc="left", fontsize=9.2, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, ncol=2, columnspacing=0.8)

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.17, top=0.88, wspace=0.28)
    fig.savefig(FIG_DIR / "fig1_surrogate_uq.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig1_surrogate_uq.png", dpi=600)
    plt.close(fig)
    return fitted["Physics-Informed GP (PI-GP)"]


def run_study2_twin_tracking(surrogate):
    print("\n=== Study 2: Real-Time PI-GP SMC Digital Twin Tracking + 200-Flaw Calibration Audit ===", flush=True)
    pipe = PipeSpec()
    # Ground-truth hard-to-detect, fast-growing flaw integrated via Heun's method on PI-GP plant
    a_true = 0.0031        # 3.1 mm initial depth
    c_true = 0.0165        # 33 mm length
    xc_true = 1.75
    eta_true = -1.6        # persistently hard-to-detect flaw

    twin_f = BayesianDigitalTwin(pipe=pipe, n_particles=2048, frailty_aware=True, frailty_sigma=1.0, surrogate=surrogate, seed=2026)
    twin_n = BayesianDigitalTwin(pipe=pipe, n_particles=2048, frailty_aware=False, surrogate=surrogate, seed=2026)

    # Realistic EMAT sizing noise draws (sigma_e = 2.48 mm depth, 20% length noise) for detections at yrs 6, 8
    rng_demo = np.random.default_rng(77)
    sig_e = (0.20 / 1.2816) * pipe.wall_m
    scan_events = {
        0.0: "miss",
        2.0: "miss",
        4.0: "miss",
        6.0: "det",
        8.0: "det",
    }

    records = []
    dt = 0.5
    for step in range(25):  # 0 to 12 years
        t = step * dt
        if t in scan_events:
            kind = scan_events[t]
            if kind == "miss":
                rd = InspectionReading(t_yr=t, detected=False)
            else:
                a_m = max(a_true + rng_demo.normal(0.0, sig_e), 0.0005)
                c_m = max(c_true + rng_demo.normal(0.0, max(0.20 * c_true, 0.005)), 0.004)
                rd = InspectionReading(t_yr=t, detected=True, a_meas_m=a_m, c_meas_m=c_m)
            twin_f.update(rd)
            twin_n.update(rd)
            meas_mm = rd.a_meas_m * 1000.0 if rd.detected else np.nan
            ev_lbl = kind
        else:
            meas_mm = np.nan
            ev_lbl = ""

        sf = twin_f.snapshot(compute_rul=False)
        sn = twin_n.snapshot(compute_rul=False)
        records.append({
            "t_yr": t,
            "a_true_mm": a_true * 1000.0,
            "event": ev_lbl,
            "a_meas_mm": meas_mm,
            "f_p50_mm": sf.a_p50_mm,
            "f_p05_mm": sf.a_p05_mm,
            "f_p95_mm": sf.a_p95_mm,
            "f_risk1yr_1000": sf.p_fail_next_1yr * 1000.0,
            "f_eta_mean": sf.eta_mean,
            "n_p50_mm": sn.a_p50_mm,
            "n_p05_mm": sn.a_p05_mm,
            "n_p95_mm": sn.a_p95_mm,
            "n_risk1yr_1000": sn.p_fail_next_1yr * 1000.0,
        })

        if step < 24:
            a_true, c_true = step_single_true_flaw_heun(a_true, c_true, xc_true, pipe, dt, n_substeps=4, surrogate=surrogate)
            twin_f.propagate(dt, n_substeps=4, use_surrogate=True)
            twin_n.propagate(dt, n_substeps=4, use_surrogate=True)

    tdf = pd.DataFrame(records)
    tdf.to_csv(RES_DIR / "twin_tracking.csv", index=False)
    print(tdf[tdf["t_yr"].isin([0, 2, 4, 6, 8, 10])][["t_yr", "a_true_mm", "a_meas_mm", "f_p50_mm", "f_p95_mm", "n_p50_mm", "n_p95_mm", "f_eta_mean"]].to_string(index=False), flush=True)

    # Run 200-flaw statistical calibration & coverage audit with PI-GP active
    audit = run_smc_calibration_audit(n_flaws=200, n_particles=512, true_frailty_sigma=1.0, surrogate=surrogate, seed=202620)
    adf = pd.DataFrame([audit])
    adf.to_csv(RES_DIR / "smc_calibration_audit.csv", index=False)
    print("\n--- 200-Flaw SMC Calibration Audit (PI-GP Active, sigma_eta=1.0) ---", flush=True)
    print(adf.to_string(index=False), flush=True)

    # Plot Fig 2: (a) Real-time posterior crack-depth tracking; (b) 1-yr failure risk & frailty belief
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2))
    ax = axs[0]
    ax.plot(tdf["t_yr"], tdf["a_true_mm"], "-", color=INK, lw=2.0, label="Hidden true flaw")
    ax.plot(tdf["t_yr"], tdf["f_p50_mm"], "-", color=BLUE, lw=1.7, label="Frailty-aware DT (P50)")
    ax.fill_between(tdf["t_yr"], tdf["f_p05_mm"], tdf["f_p95_mm"], color=BLUE, alpha=0.18, label="Frailty-aware 90% CI")
    ax.plot(tdf["t_yr"], tdf["n_p50_mm"], "--", color=RED, lw=1.5, label="Naive indep. DT (P50)")
    ax.fill_between(tdf["t_yr"], tdf["n_p05_mm"], tdf["n_p95_mm"], color=RED, alpha=0.10)
    dets = tdf[tdf["event"] == "det"]
    ax.scatter(dets["t_yr"], dets["a_meas_mm"], s=42, marker="D", color=AMBER, edgecolor=INK, lw=0.7, zorder=6, label="Noisy EMAT reading")
    for tm in [0.0, 2.0, 4.0]:
        ax.axvline(tm, color="#8a9aa6", ls=":", lw=0.9)
    ax.text(0.3, 5.4, "3 missed scans\n(negative evidence)", fontsize=6.7, color="#495a66",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#c5d0d8", alpha=0.9))
    ax.axhline(0.8 * pipe.wall_m * 1000.0, color=RED, ls="-.", lw=0.9)
    ax.text(9.8, 13.05, "Limit ($0.8t$)", fontsize=6.9, color=RED, ha="center")
    ax.set_xlabel("Operating time (years)")
    ax.set_ylabel("Crack depth $a$ (mm)")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 15.2)
    ax.set_title("(a)  PI-GP SMC Digital Twin tracking", loc="left", fontsize=9.2, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, loc="upper left", fontsize=6.4)

    ax = axs[1]
    ax.plot(tdf["t_yr"], tdf["f_risk1yr_1000"], "-o", ms=3.0, color=BLUE, lw=1.7, label="Frailty-aware 1-yr risk")
    ax.plot(tdf["t_yr"], tdf["n_risk1yr_1000"], "--s", ms=2.8, color=RED, lw=1.5, label="Naive indep. 1-yr risk")
    ax.axhline(1.0, color="#677884", ls="--", lw=0.9, label="Risk limit (1.0/1,000)")
    ax.set_xlabel("Operating time (years)")
    ax.set_ylabel("Predicted 1-yr failure risk (per 1,000)")
    ax.set_xlim(0, 12)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.set_ylim(-0.05, 1100.0)
    ax.set_title("(b)  Early warning after missed scans", loc="left", fontsize=9.2, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    ins = ax.inset_axes([0.58, 0.08, 0.39, 0.25])
    ins.set_facecolor("white")
    ins.patch.set_alpha(0.95)
    ins.plot(tdf["t_yr"], tdf["f_eta_mean"], color=TEAL, lw=1.5)
    ins.axhline(0.0, color="#99a8b2", ls=":", lw=0.8)
    ins.set_title("Posterior frailty $\\mathbb{E}[\\eta]$", fontsize=6.2, pad=2, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ins.tick_params(labelsize=5.8)
    ins.set_xlim(0, 12)
    ins.set_ylim(-0.60, 0.08)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.88, wspace=0.31)
    fig.savefig(FIG_DIR / "fig2_digital_twin_tracking.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig2_digital_twin_tracking.png", dpi=600)
    plt.close(fig)


def run_study3_pomdp_benchmarks():
    print("\n=== Study 3: Exact Grid-Bayes Out-of-Sample POMDP vs. Paper 3 Fixed Schedules (10,000 assets) ===", flush=True)
    pipe = PipeSpec()
    dyn = GridBayesDynamics(pipe=pipe)

    # Optimize policy parameters strictly on independent training cohorts (n_train=2,500, seed=1001)
    opt_fc = optimize_policy_parameters(pipe=pipe, dynamics=dyn, train_frailty_sigma=0.5, false_call_rate=0.5, n_train=2500, seed=1001)
    opt_zero = optimize_policy_parameters(pipe=pipe, dynamics=dyn, train_frailty_sigma=0.5, false_call_rate=0.0, n_train=2500, seed=1002)
    print("Optimized out-of-sample params (realistic fc=0.5):", opt_fc, flush=True)
    print("Optimized out-of-sample params (zero fc=0.0):", opt_zero, flush=True)

    pd.DataFrame([
        {"regime": "realistic_fc0.5", "fixed_2y_opt_mm": opt_fc["fixed_opt_d_acc"]["periodic_2y"], "fixed_p14_opt_mm": opt_fc["fixed_opt_d_acc"]["pareto_14"], **opt_fc["pomdp_opt"], "der_r_rep": opt_fc["pomdp_derate_opt"]["r_rep"], "der_r_der": opt_fc["pomdp_derate_opt"]["r_der"]},
        {"regime": "ideal_fc0.0", "fixed_2y_opt_mm": opt_zero["fixed_opt_d_acc"]["periodic_2y"], "fixed_p14_opt_mm": opt_zero["fixed_opt_d_acc"]["pareto_14"], **opt_zero["pomdp_opt"], "der_r_rep": opt_zero["pomdp_derate_opt"]["r_rep"], "der_r_der": opt_zero["pomdp_derate_opt"]["r_der"]},
    ]).to_csv(RES_DIR / "pomdp_opt_params.csv", index=False)

    # Evaluate strictly out-of-sample on 10,000 paired unseen assets
    df_base = simulate_cohort_policies(n_assets=10000, dynamics=dyn, opt_params=opt_fc, true_frailty_sigma=0.5, true_undercall_frac=0.0, false_call_rate=0.5, seed=202607)
    df_fra = simulate_cohort_policies(n_assets=10000, dynamics=dyn, opt_params=opt_fc, true_frailty_sigma=1.0, true_undercall_frac=0.0, false_call_rate=0.5, seed=202608)
    df_und = simulate_cohort_policies(n_assets=10000, dynamics=dyn, opt_params=opt_fc, true_frailty_sigma=0.5, true_undercall_frac=0.10, false_call_rate=0.5, seed=202609)
    df_zero = simulate_cohort_policies(n_assets=10000, dynamics=dyn, opt_params=opt_zero, true_frailty_sigma=0.0, true_undercall_frac=0.0, false_call_rate=0.0, seed=202610)

    df_base.to_csv(RES_DIR / "pomdp_baseline_realistic.csv", index=False)
    df_fra.to_csv(RES_DIR / "pomdp_frailty.csv", index=False)
    df_und.to_csv(RES_DIR / "pomdp_undercall.csv", index=False)
    df_zero.to_csv(RES_DIR / "pomdp_nominal_zero_fc.csv", index=False)

    cols_p = ["policy", "mean_inspections", "mean_false_repairs", "c40_per_1000", "roll_peak_per_1000", "expected_cost", "voi_vs_2y_3mm", "voi_se_paired", "saving_pct_vs_2y_3mm"]
    print("\n--- Baseline Realistic EMAT (sigma_eta=0.5, fc=0.5/run) ---", flush=True)
    print(df_base[cols_p].to_string(index=False), flush=True)
    print("\n--- Severe Persistent Frailty (sigma_eta=1.0, fc=0.5/run) ---", flush=True)
    print(df_fra[cols_p].to_string(index=False), flush=True)
    print("\n--- Frailty + EMAT -10% Wall Undercall (fc=0.5/run) ---", flush=True)
    print(df_und[cols_p].to_string(index=False), flush=True)
    print("\n--- Idealized Zero-False-Call Reference (sigma_eta=0, fc=0) ---", flush=True)
    print(df_zero[cols_p].to_string(index=False), flush=True)

    # Fig 3: Realistic EMAT benchmark (cost decomposition + visits-vs-risk trade-off)
    fig, axs = plt.subplots(1, 2, figsize=(7.7, 3.65))
    ax = axs[0]
    short_names = [
        "Periodic 2y\n(3.0 mm)",
        "Periodic 2y\n(opt 2.0 mm)",
        "Pareto 14\n(3.0 mm)",
        "Pareto 14\n(opt 2.0 mm)",
        "Periodic 2y\n(Repair-All)",
        "POMDP\n(Frailty)",
        "POMDP\n(VoI+Der.)",
        "POMDP\n(Naive)",
    ]
    y_pos = np.arange(len(df_base))
    c_insp = df_base["cost_insp"].values
    c_rep = df_base["cost_rep"].values
    c_der = df_base["cost_derate"].values
    c_fail = df_base["cost_fail"].values
    ax.barh(y_pos, c_insp, color=BLUE, label="Inspection")
    ax.barh(y_pos, c_rep, left=c_insp, color=TEAL, label="Repair (incl. false)")
    ax.barh(y_pos, c_der, left=c_insp + c_rep, color=AMBER, label="Derating")
    ax.barh(y_pos, c_fail, left=c_insp + c_rep + c_der, color=RED, label="Failure risk")
    for yi, tot in zip(y_pos, df_base["expected_cost"].values):
        ax.text(tot + 0.4, yi, f"{tot:.1f}", va="center", ha="left", fontsize=7.1, fontweight="bold", color=INK)
    ax.set_yticks(y_pos, short_names, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Expected 40-yr lifecycle cost (EMAT units)")
    ax.set_xlim(0, float(df_base["expected_cost"].max()) * 1.18)
    ax.set_title("(a)  Cost decomposition (realistic EMAT)", loc="left", fontsize=9.0, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.20), fontsize=6.6, ncol=2, columnspacing=1.0)

    ax = axs[1]
    sel_scatter = [0, 1, 3, 4, 5, 7]  # Periodic 3mm, Periodic opt, Pareto opt, Repair-All, POMDP Frailty, POMDP Naive
    offsets = {
        0: (-0.25, 1.5, "right"),   # Periodic 2y (3.0 mm)
        1: (-0.25, 1.8, "right"),   # Periodic 2y (opt 2.0 mm)
        3: (-0.25, -1.6, "right"),  # Pareto 14 (opt 2.0 mm)
        4: (0.28, -0.5, "left"),    # Periodic 2y (Repair-All)
        5: (0.28, 0.2, "left"),     # POMDP (Frailty)
        7: (0.28, -0.5, "left"),    # POMDP (Naive)
    }
    for i in sel_scatter:
        r = df_base.iloc[i]
        is_p = r["kind"] == "pomdp"
        col = BLUE if "Frailty" in r["policy"] else (RED if "Naive" in r["policy"] else (INK if "Repair-All" in r["policy"] else (TEAL if "Pareto" in r["policy"] else AMBER)))
        mk = "o" if is_p else "s"
        ax.scatter(r["mean_inspections"], r["c40_per_1000"], s=54, color=col, marker=mk, edgecolor=INK, lw=0.7, zorder=5)
        dx, dy, ha = offsets[i]
        ax.text(r["mean_inspections"] + dx, r["c40_per_1000"] + dy, short_names[i].replace("\n", " "), fontsize=6.5, ha=ha, color=col, fontweight="bold")
    ax.set_xlabel("Mean inspection runs per asset (40 yr)")
    ax.set_ylabel("40-year failure probability (per 1,000)")
    ax.set_xlim(4.4, 12.6)
    ax.set_ylim(4.0, float(df_base["c40_per_1000"].max()) * 1.18)
    ax.set_title("(b)  Visits vs. 40-year failure risk", loc="left", fontsize=9.0, fontweight="bold")

    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.25, top=0.90, wspace=0.29)
    fig.savefig(FIG_DIR / "fig3_pomdp_benchmark.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig3_pomdp_benchmark.png", dpi=600)
    plt.close(fig)

    # Fig 4: Stress test across Realistic Baseline, Severe Frailty (sigma=1.0), and Frailty + -10% Undercall
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    p14_opt_name = [p for p in df_base["policy"] if "Pareto 14 (opt" in p][0]
    sel = ["Fixed: Periodic 2y (3.0 mm)", p14_opt_name, "Adaptive POMDP (Frailty-Aware)", "Adaptive POMDP (Naive Indep.)"]
    lbls = ["Periodic 2y (3mm)", "Pareto 14 (opt)", "POMDP (Frailty)", "POMDP (Naive)"]
    cols = [INK, TEAL, BLUE, RED]
    scenarios = [("Baseline\n($\\sigma_\\eta=0.5$)", df_base), ("Severe frailty\n($\\sigma_\\eta=1.0$)", df_fra), ("Frailty +\n-10% undercall", df_und)]
    x = np.arange(len(scenarios))
    w = 0.19

    for panel_idx, (metric_col, ylabel, title) in enumerate([
        ("c40_per_1000", "40-year failure prob. (per 1,000)", "(a)  Safety under frailty & undercall"),
        ("expected_cost", "Expected lifecycle cost (EMAT units)", "(b)  Total cost robustness"),
    ]):
        ax = axs[panel_idx]
        for j, (pol, lbl, col) in enumerate(zip(sel, lbls, cols)):
            vals = [float(sdf.loc[sdf["policy"] == pol, metric_col].iloc[0]) for _, sdf in scenarios]
            errs = [1.96 * float(sdf.loc[sdf["policy"] == pol, "cost_se"].iloc[0]) if metric_col == "expected_cost" else 0.0 for _, sdf in scenarios]
            ax.bar(x + (j - 1.5) * w, vals, width=w, yerr=errs if metric_col == "expected_cost" else None, capsize=2, color=col, alpha=0.9, label=lbl)
        ax.set_xticks(x, [s[0] for s in scenarios], fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold")
        ax.legend(frameon=False, loc="upper left", fontsize=6.7)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.88, wspace=0.28)
    fig.savefig(FIG_DIR / "fig4_frailty_and_bias_stress.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig4_frailty_and_bias_stress.png", dpi=600)
    plt.close(fig)


def main():
    t0 = time.time()
    surrogate = run_study1_surrogate()
    run_study2_twin_tracking(surrogate)
    run_study3_pomdp_benchmarks()
    print(f"\nAll Paper 7 experiments & 600 DPI figures completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
