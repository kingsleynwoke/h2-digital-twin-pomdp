"""End-to-end experiment runner and 600 DPI publication figure suite for Paper 7.

Executes:
  1. Multi-fidelity Physics-Informed GP vs. Black-Box GP surrogate benchmark on 65 real NIST X52/X70 points.
  2. Live Bayesian Digital Twin tracking demo (Frailty-Aware vs. Naive Independent Particle Filter).
  3. 10,000-asset paired closed-loop POMDP vs. Paper 3 Fixed Schedule benchmarks under:
     - Nominal independence
     - Persistent NDT detectability frailty (Paper 1, sigma_eta = 1.0)
     - Systematic EMAT undercall bias (Paper 3, -10% wall)
  4. Saves verified CSV tables in results/ and 4 multi-panel publication figures (vector PDF + 600 DPI PNG) in figures/.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from src.physics_prior import (
    PipeSpec,
    STEEL_PRESETS,
    damkohler_number,
    paper6_modified_paris_dadN_mm,
    newman_raju_pipe_sif,
    bs7910_fad_margin,
    emat_pod,
)
from src.surrogate import benchmark_surrogates, FEATURE_COLS
from src.digital_twin import BayesianDigitalTwin, InspectionReading
from src.pomdp_planner import simulate_cohort_policies

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.size": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#5a6b78",
    "pdf.fonttype": 42,
    "axes.labelcolor": "#162936",
    "xtick.color": "#2f4150",
    "ytick.color": "#2f4150",
})
BLUE, RED, TEAL, AMBER, INK = "#156481", "#b8431b", "#248263", "#c4841d", "#182736"


def run_study1_surrogate():
    print("=== Study 1: Physics-Informed GP vs. Black-Box GP (65 real NIST X52/X70 points) ===", flush=True)
    metrics, fitted, df = benchmark_surrogates()
    mdf = pd.DataFrame([m.__dict__ for m in metrics])
    mdf.to_csv(RES_DIR / "surrogate_benchmark.csv", index=False)
    print(mdf.to_string(index=False), flush=True)

    # Plot Fig 1: (a) Extrapolation curve (trained dK<=20, tested up to dK=35) for X52 5.5 MPa 1 Hz;
    #             (b) 5-fold CV vs. OOD RMSE & 95% coverage bar summary
    from src.surrogate import PhysicsInformedGP
    tr_ood = df["dK"].values <= 18.0
    X = df[FEATURE_COLS].values
    y = df["log10_y"].values
    prior = df["log10_prior"].values

    gp_pi = PhysicsInformedGP(True).fit(X[tr_ood], y[tr_ood], prior[tr_ood], n_restarts=5, seed=77)
    gp_bb = PhysicsInformedGP(False).fit(X[tr_ood], y[tr_ood], prior[tr_ood], n_restarts=5, seed=77)

    dK_grid = np.linspace(11.0, 34.0, 120)
    sy52 = STEEL_PRESETS["X52"]["sigma_y0"]
    dl52 = STEEL_PRESETS["X52"]["D_L"]
    Pi_grid = damkohler_number(dK_grid, 1.0, sy52, dl52)
    prior_grid = np.log10(paper6_modified_paris_dadN_mm(dK_grid, 1.0, p_H2_MPa=5.5, R_ratio=0.5, grade="X52"))
    Xq = np.column_stack([np.log10(dK_grid), np.log10(Pi_grid), np.full_like(dK_grid, sy52 / 450.0), np.zeros_like(dK_grid)])

    mu_pi, sd_pi, _ = gp_pi.predict(Xq, prior_grid, include_noise=True)
    mu_bb, sd_bb, _ = gp_bb.predict(Xq, prior_grid, include_noise=True)

    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.15))
    ax = axs[0]
    sub52 = df[(df["grade"] == "X52") & (df["condition"].str.contains("modern"))]
    tr_m = sub52["dK"] <= 18.0
    ax.axvspan(18.0, 34.0, color="#f2ece6", alpha=0.7, label="Extrapolation zone")
    ax.plot(dK_grid, 10 ** prior_grid, ":", color="#677884", lw=1.2, label="Paper 6 physics prior")
    ax.plot(dK_grid, 10 ** mu_pi, "-", color=BLUE, lw=1.8, label="PI-GP mean + 95% CI")
    ax.fill_between(dK_grid, 10 ** (mu_pi - 1.96 * sd_pi), 10 ** (mu_pi + 1.96 * sd_pi), color=BLUE, alpha=0.18)
    ax.plot(dK_grid, 10 ** mu_bb, "--", color=RED, lw=1.5, label="Black-box GP")
    ax.fill_between(dK_grid, 10 ** (mu_bb - 1.96 * sd_bb), 10 ** (mu_bb + 1.96 * sd_bb), color=RED, alpha=0.12)
    ax.scatter(sub52.loc[tr_m, "dK"], sub52.loc[tr_m, "da_dN"], s=22, color=INK, zorder=5, label="NIST train ($\\Delta K\\leq 18$)")
    ax.scatter(sub52.loc[~tr_m, "dK"], sub52.loc[~tr_m, "da_dN"], s=28, facecolors="white", edgecolors=RED, lw=1.2, zorder=6, label="NIST OOD test")
    ax.set_yscale("log")
    ax.set_xlim(11.5, 33.5)
    ax.set_ylim(4e-5, 1.5e-2)
    ax.set_xlabel("$\\Delta K$ (MPa$\\sqrt{\\mathrm{m}}$)")
    ax.set_ylabel("$da/dN$ (mm/cycle)")
    ax.set_title("(a)  NIST X52 extrapolation & UQ", loc="left", fontsize=9.4, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.6, ncol=1)

    ax = axs[1]
    cats = ["5-fold CV\nRMSE", "High-$\\Delta K$\nOOD RMSE", "Blind X52$\\to$X70\nRMSE"]
    pi_vals = [metrics[0].cv_rmse_log10, metrics[0].ood_rmse_log10, metrics[0].logo_rmse_log10]
    bb_vals = [metrics[1].cv_rmse_log10, metrics[1].ood_rmse_log10, metrics[1].logo_rmse_log10]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, pi_vals, width=w, color=BLUE, label="Physics-Informed GP")
    ax.bar(x + w / 2, bb_vals, width=w, color=RED, alpha=0.85, label="Black-Box GP")
    for xi, v1, v2 in zip(x, pi_vals, bb_vals):
        ax.text(xi - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BLUE)
        ax.text(xi + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=RED)
    ax.set_xticks(x, cats, fontsize=7.8)
    ax.set_ylabel("RMSE ($\\log_{10}\\,da/dN$)")
    ax.set_ylim(0, max(bb_vals) * 1.25)
    ax.set_title("(b)  Interpolation vs. OOD error", loc="left", fontsize=9.4, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)

    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.17, top=0.88, wspace=0.30)
    fig.savefig(FIG_DIR / "fig1_surrogate_uq.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig1_surrogate_uq.png", dpi=600)
    plt.close(fig)
    return fitted["Physics-Informed GP (PI-GP)"]


def run_study2_twin_tracking(surrogate):
    print("\n=== Study 2: Real-Time Bayesian Digital Twin Tracking (Frailty-Aware vs. Naive) ===", flush=True)
    pipe = PipeSpec()
    # Ground-truth hard-to-detect, moderately fast-growing flaw (Paper 1 frailty + Paper 3 X65 pipe)
    a_true = 0.0029        # 2.9 mm initial depth
    c_true = 0.0155        # 31 mm length
    xc_true = 1.45
    K_true = 100.0
    sy_true = 470.0
    eta_true = -1.6        # persistently hard-to-detect flaw!

    twin_f = BayesianDigitalTwin(pipe=pipe, n_particles=2048, frailty_aware=True, frailty_sigma=1.0, surrogate=surrogate, seed=2026)
    twin_n = BayesianDigitalTwin(pipe=pipe, n_particles=2048, frailty_aware=False, surrogate=surrogate, seed=2026)

    # Scheduled inspection sequence: missed at t=0, 2, 4 yr; noisy detection at t=6, 8 yr
    scan_events = {
        0.0: ("miss", None),
        2.0: ("miss", None),
        4.0: ("miss", None),
        6.0: ("det", -0.0004),  # slight sizing noise
        8.0: ("det", +0.0003),
    }

    records = []
    dt = 0.5
    for step in range(25):  # 0 to 12 years
        t = step * dt
        if t in scan_events:
            kind, noise = scan_events[t]
            if kind == "miss":
                rd = InspectionReading(t_yr=t, detected=False)
            else:
                rd = InspectionReading(t_yr=t, detected=True, a_meas_m=max(a_true + noise, 0.0005), c_meas_m=c_true)
            twin_f.update(rd)
            twin_n.update(rd)
            meas_mm = rd.a_meas_m * 1000.0 if rd.detected else np.nan
            ev_lbl = kind
        else:
            meas_mm = np.nan
            ev_lbl = ""

        sf = twin_f.snapshot()
        sn = twin_n.snapshot()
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
            "f_rul_p10": sf.rul_p10_yr,
            "n_p50_mm": sn.a_p50_mm,
            "n_p05_mm": sn.a_p05_mm,
            "n_p95_mm": sn.a_p95_mm,
            "n_risk1yr_1000": sn.p_fail_next_1yr * 1000.0,
            "n_rul_p10": sn.rul_p10_yr,
        })

        # Propagate ground-truth flaw & twins by dt
        if step < 24:
            for _ in range(4):
                dN = (dt * pipe.cycles_per_year) / 4.0
                ka, kc, _ = newman_raju_pipe_sif(a_true, c_true, pipe.hoop_max_MPa, pipe.diameter_m, pipe.wall_m)
                ra = xc_true * float(paper6_modified_paris_dadN_mm((1.0 - pipe.R_ratio) * ka, pipe.ramp_freq_Hz, pipe.p_max_MPa, pipe.R_ratio, pipe.grade)) * 1e-3
                rc = xc_true * float(paper6_modified_paris_dadN_mm((1.0 - pipe.R_ratio) * kc, pipe.ramp_freq_Hz, pipe.p_max_MPa, pipe.R_ratio, pipe.grade)) * 1e-3
                a_true = min(a_true + dN * ra, 0.90 * pipe.wall_m)
                c_true = c_true + dN * rc
            twin_f.propagate(dt)
            twin_n.propagate(dt)

    tdf = pd.DataFrame(records)
    tdf.to_csv(RES_DIR / "twin_tracking.csv", index=False)
    print(tdf[tdf["t_yr"].isin([0, 2, 4, 6, 8, 10])][["t_yr", "a_true_mm", "f_p50_mm", "f_p95_mm", "n_p50_mm", "n_p95_mm", "f_eta_mean"]].to_string(index=False), flush=True)

    # Plot Fig 2: (a) Real-time posterior crack-depth tracking; (b) 1-yr failure risk & frailty belief
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.15))
    ax = axs[0]
    ax.plot(tdf["t_yr"], tdf["a_true_mm"], "-", color=INK, lw=2.0, label="Hidden true flaw")
    ax.plot(tdf["t_yr"], tdf["f_p50_mm"], "-", color=BLUE, lw=1.7, label="Frailty-aware DT (P50)")
    ax.fill_between(tdf["t_yr"], tdf["f_p05_mm"], tdf["f_p95_mm"], color=BLUE, alpha=0.18, label="Frailty-aware 90% CI")
    ax.plot(tdf["t_yr"], tdf["n_p50_mm"], "--", color=RED, lw=1.5, label="Naive indep. DT (P50)")
    ax.fill_between(tdf["t_yr"], tdf["n_p05_mm"], tdf["n_p95_mm"], color=RED, alpha=0.10)
    dets = tdf[tdf["event"] == "det"]
    ax.scatter(dets["t_yr"], dets["a_meas_mm"], s=42, marker="D", color=AMBER, edgecolor=INK, lw=0.7, zorder=6, label="EMAT detection")
    for tm in [0.0, 2.0, 4.0]:
        ax.axvline(tm, color="#8a9aa6", ls=":", lw=0.9)
    ax.text(0.3, 5.4, "3 missed scans\n(negative evidence)", fontsize=6.8, color="#495a66",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#c5d0d8", alpha=0.9))
    ax.axhline(0.8 * pipe.wall_m * 1000.0, color=RED, ls="-.", lw=0.9)
    ax.text(9.8, 13.05, "Limit ($0.8t$)", fontsize=6.9, color=RED, ha="center")
    ax.set_xlabel("Operating time (years)")
    ax.set_ylabel("Crack depth $a$ (mm)")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 15.2)
    ax.set_title("(a)  Live Bayesian Digital Twin tracking", loc="left", fontsize=9.4, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, loc="upper left", fontsize=6.5)

    ax = axs[1]
    ax.plot(tdf["t_yr"], tdf["f_risk1yr_1000"], "-o", ms=3.2, color=BLUE, lw=1.7, label="Frailty-aware 1-yr risk")
    ax.plot(tdf["t_yr"], tdf["n_risk1yr_1000"], "--s", ms=3.0, color=RED, lw=1.5, label="Naive indep. 1-yr risk")
    ax.axhline(1.0, color="#677884", ls="--", lw=0.9, label="Risk limit (1.0/1,000)")
    ax.set_xlabel("Operating time (years)")
    ax.set_ylabel("Predicted 1-yr failure risk (per 1,000)")
    ax.set_xlim(0, 12)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.set_ylim(-0.05, max(float(tdf["f_risk1yr_1000"].max()) * 2.2, 300.0))
    ax.set_title("(b)  Early warning after missed scans", loc="left", fontsize=9.4, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Inset showing posterior frailty shift eta_mean
    ins = ax.inset_axes([0.54, 0.11, 0.43, 0.30])
    ins.set_facecolor("white")
    ins.plot(tdf["t_yr"], tdf["f_eta_mean"], color=TEAL, lw=1.5)
    ins.axhline(0.0, color="#99a8b2", ls=":", lw=0.8)
    ins.set_title("Posterior frailty $\\mathbb{E}[\\eta]$", fontsize=6.5, pad=2)
    ins.tick_params(labelsize=6.1)
    ins.set_xlim(0, 12)
    ins.set_ylim(-0.55, 0.08)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.88, wspace=0.31)
    fig.savefig(FIG_DIR / "fig2_digital_twin_tracking.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig2_digital_twin_tracking.png", dpi=600)
    plt.close(fig)


def run_study3_pomdp_benchmarks():
    print("\n=== Study 3: Closed-Loop Adaptive POMDP vs. Paper 3 Fixed Schedules (10,000 assets) ===", flush=True)
    df_nom = simulate_cohort_policies(n_assets=10000, true_frailty_sigma=0.0, true_undercall_frac=0.0, seed=202607)
    df_fra = simulate_cohort_policies(n_assets=10000, true_frailty_sigma=1.0, true_undercall_frac=0.0, seed=202608)
    df_und = simulate_cohort_policies(n_assets=10000, true_frailty_sigma=0.5, true_undercall_frac=0.10, seed=202609)

    df_nom.to_csv(RES_DIR / "pomdp_nominal.csv", index=False)
    df_fra.to_csv(RES_DIR / "pomdp_frailty.csv", index=False)
    df_und.to_csv(RES_DIR / "pomdp_undercall.csv", index=False)

    print("--- Nominal independence ---", flush=True)
    print(df_nom[["policy", "mean_inspections", "c40_per_1000", "expected_cost", "saving_pct_vs_2y"]].to_string(index=False), flush=True)
    print("--- Persistent NDT frailty (sigma_eta = 1.0) ---", flush=True)
    print(df_fra[["policy", "mean_inspections", "c40_per_1000", "expected_cost", "saving_pct_vs_2y"]].to_string(index=False), flush=True)
    print("--- Frailty + EMAT -10% wall undercall ---", flush=True)
    print(df_und[["policy", "mean_inspections", "c40_per_1000", "expected_cost", "saving_pct_vs_2y"]].to_string(index=False), flush=True)

    # Fig 3: Nominal lifecycle cost breakdown & Cost-Risk-Visits Pareto comparison
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.40))
    ax = axs[0]
    short_names = ["Periodic 2y\n(3mm cut)", "Pareto 14\n(3mm cut)", "Periodic 2y\n(repair-all)", "POMDP\n(Frailty)", "POMDP\n(VoI+Der.)", "POMDP\n(Naive)"]
    y_pos = np.arange(len(df_nom))
    c_insp = df_nom["cost_insp"].values
    c_rep = df_nom["cost_rep"].values
    c_der = df_nom["cost_derate"].values
    c_fail = df_nom["cost_fail"].values
    ax.barh(y_pos, c_insp, color=BLUE, label="Inspection")
    ax.barh(y_pos, c_rep, left=c_insp, color=TEAL, label="Repair")
    ax.barh(y_pos, c_der, left=c_insp + c_rep, color=AMBER, label="Derating")
    ax.barh(y_pos, c_fail, left=c_insp + c_rep + c_der, color=RED, label="Failure risk")
    for yi, tot in zip(y_pos, df_nom["expected_cost"].values):
        ax.text(tot + 0.35, yi, f"{tot:.1f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=INK)
    ax.set_yticks(y_pos, short_names, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("Expected 40-yr lifecycle cost (EMAT units)")
    ax.set_xlim(0, float(df_nom["expected_cost"].max()) * 1.18)
    ax.set_title("(a)  Lifecycle cost decomposition", loc="left", fontsize=9.2, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.21), fontsize=6.9, ncol=4, columnspacing=0.9, handlelength=1.2)

    ax = axs[1]
    offsets = [
        (-0.25, 1.5, "right"),   # Periodic 2y (3mm)
        (-0.25, -2.1, "right"),  # Pareto 14 (3mm)
        (0.28, -0.6, "left"),    # Periodic 2y (repair-all)
        (-0.28, 1.1, "right"),   # POMDP (Frailty)
        (0.28, 0.9, "left"),     # POMDP (VoI+Der.)
        (0.30, -0.5, "left"),    # POMDP (Naive)
    ]
    for i, r in df_nom.iterrows():
        is_p = r["kind"] == "pomdp"
        col = BLUE if "Frailty" in r["policy"] else (TEAL if "VoI" in r["policy"] else (AMBER if "Naive" in r["policy"] else (INK if "Repair-All" in r["policy"] else RED)))
        mk = "o" if is_p else "s"
        ax.scatter(r["mean_inspections"], r["c40_per_1000"], s=52, color=col, marker=mk, edgecolor=INK, lw=0.7, zorder=5)
        dx, dy, ha = offsets[i]
        ax.text(r["mean_inspections"] + dx, r["c40_per_1000"] + dy, short_names[i].replace("\n", " "), fontsize=6.7, ha=ha, color=col, fontweight="bold")
    ax.set_xlabel("Mean inspection runs per asset (40 yr)")
    ax.set_ylabel("40-year failure probability (per 1,000)")
    ax.set_xlim(3.5, 12.6)
    ax.set_ylim(-1.0, float(df_nom["c40_per_1000"].max()) * 1.20)
    ax.set_title("(b)  Adaptive POMDP vs. fixed plans", loc="left", fontsize=9.2, fontweight="bold")

    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.24, top=0.89, wspace=0.30)
    fig.savefig(FIG_DIR / "fig3_pomdp_benchmark.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig3_pomdp_benchmark.png", dpi=600)
    plt.close(fig)

    # Fig 4: Stress test across Nominal, Persistent Frailty (Paper 1), and Undercall Bias (Paper 3)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.15))
    sel = ["Fixed: Periodic 2y (d_acc=3mm)", "Fixed: Pareto 14 (d_acc=3mm)", "Adaptive POMDP (Frailty-Aware)", "Adaptive POMDP (Naive Indep.)"]
    lbls = ["Periodic 2y", "Pareto 14", "POMDP (Frailty)", "POMDP (Naive)"]
    cols = [INK, TEAL, BLUE, RED]
    scenarios = [("Nominal\n(indep.)", df_nom), ("Persistent frailty\n($\\sigma_\\eta=1.0$)", df_fra), ("Frailty +\n-10% undercall", df_und)]
    x = np.arange(len(scenarios))
    w = 0.19

    for panel_idx, (metric_col, ylabel, title) in enumerate([
        ("c40_per_1000", "40-year failure prob. (per 1,000)", "(a)  Safety under frailty & sizing bias"),
        ("expected_cost", "Expected lifecycle cost (EMAT units)", "(b)  Total cost robustness"),
    ]):
        ax = axs[panel_idx]
        for j, (pol, lbl, col) in enumerate(zip(sel, lbls, cols)):
            vals = [float(sdf.loc[sdf["policy"] == pol, metric_col].iloc[0]) for _, sdf in scenarios]
            ax.bar(x + (j - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
        ax.set_xticks(x, [s[0] for s in scenarios], fontsize=7.6)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=9.3, fontweight="bold")
        ax.legend(frameon=False, loc="upper left", fontsize=6.9)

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
