"""Interactive 3-Tab Hydrogen Pipeline Digital Twin, Surrogate & POMDP Dashboard (Streamlit).

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.physics_prior import PipeSpec, STEEL_PRESETS, paper6_modified_paris_dadN_mm
from src.surrogate import (
    FEATURE_COLS,
    PhysicsInformedGP,
    benchmark_surrogates,
    damkohler_saturation,
)
from src.digital_twin import BayesianDigitalTwin, InspectionReading, step_single_true_flaw_heun
from src.pomdp_planner import CostModel, GridBayesDynamics, simulate_cohort_policies

BLUE, RED, TEAL, AMBER, PURPLE, INK = "#156481", "#b8431b", "#248263", "#c4841d", "#6a4c93", "#172631"

st.set_page_config(
    page_title="H2 Pipeline Bayesian Digital Twin",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Physics-Informed Hydrogen Pipeline Digital Twin & Adaptive POMDP")
st.caption(
    "Interactive three-module engineering platform uniting (1) a 5.9 μs physics-informed residual Gaussian Process "
    "calibrated to 65 NIST API 5L X52/X70 hydrogen fatigue measurements, (2) a real-time Sequential Monte Carlo "
    "(SMC) Bayesian Digital Twin with correlated EMAT detectability and Liu–West shrinkage, and (3) a 40-year "
    "vectorized Grid-Bayes POMDP lifecycle cost & risk optimizer aligned with BS 7910 FAD and ASME B31.12."
)


@st.cache_resource
def _load_surrogate_suite():
    metrics, fitted, df = benchmark_surrogates()
    return metrics, fitted, df


@st.cache_resource
def _load_grid_dynamics():
    return GridBayesDynamics(pipe=PipeSpec())


@st.cache_data(show_spinner=False)
def _run_pomdp_cached(
    n_assets: int,
    c_fail: float,
    c_rep: float,
    sigma_eta: float,
    undercall_pct: float,
    false_call_rate: float,
    discount_pct: float,
):
    pipe = PipeSpec()
    dyn = _load_grid_dynamics()
    costs = CostModel(
        c_inspect=1.0,
        c_repair=c_rep,
        c_derate_yr=2.0,
        c_failure=c_fail,
        discount_rate=discount_pct / 100.0,
    )
    # Out-of-sample calibrated risk thresholds (fast live evaluation without re-running 35-point training grid)
    r_insp = 0.0025 if c_fail >= 800 else 0.0040
    r_rep = 0.0030 if c_fail >= 800 else (0.0060 if false_call_rate > 0 else 0.0010)
    d_opt = 0.0 if false_call_rate == 0 else 2.0
    opt_params = {
        "fixed_opt_d_acc": {"periodic_2y": d_opt, "pareto_14": d_opt},
        "pomdp_opt": {"r_insp": r_insp, "r_rep": r_rep},
        "pomdp_derate_opt": {"r_insp": r_insp, "r_rep": max(r_rep * 1.8, 0.010), "r_der": 0.018},
    }
    t0 = time.perf_counter()
    df_res = simulate_cohort_policies(
        n_assets=n_assets,
        pipe=pipe,
        costs=costs,
        dynamics=dyn,
        opt_params=opt_params,
        true_frailty_sigma=sigma_eta,
        true_undercall_frac=undercall_pct / 100.0,
        false_call_rate=false_call_rate,
        seed=202607,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return df_res, elapsed_ms


metrics, fitted_models, df_nist = _load_surrogate_suite()
pi_gp = fitted_models["Physics-Informed GP (PI-GP)"]

tab1, tab2, tab3 = st.tabs([
    "1. Live Bayesian SMC Digital Twin",
    "2. NIST Physics-Informed Surrogate Explorer",
    "3. 40-Year POMDP Cost & Risk Simulator",
])

# ==============================================================================
# TAB 1: REAL-TIME BAYESIAN SMC DIGITAL TWIN
# ==============================================================================
with tab1:
    with st.sidebar:
        st.header("Tab 1: Digital Twin Controls")
        grade = st.selectbox("API 5L Steel Grade", ["X65", "X52", "X70"], index=0)
        p_max = st.slider("Operating Pressure p_max (MPa)", 4.0, 15.0, 10.0, 0.5)
        freq_hz = st.select_slider(
            "Loading-Ramp Frequency f_eff (Hz)",
            options=[4.63e-5, 1e-3, 1e-2, 1e-1, 1.0],
            value=4.63e-5,
        )
        compare_naive = st.checkbox("Compare vs. Naive Independent-NDT Filter", value=True)
        n_particles = st.select_slider("SMC Particle Count", options=[512, 1024, 2048], value=1024)
        st.subheader("Hidden Ground-Truth Flaw")
        a0_mm = st.slider("True initial crack depth a0 (mm)", 1.0, 5.0, 3.1, 0.1)
        xc_true = st.slider("True fatigue growth multiplier X_C", 0.5, 2.5, 1.60, 0.05)

    pipe = PipeSpec(grade=grade, p_max_MPa=p_max, p_min_MPa=0.5 * p_max, ramp_freq_Hz=freq_hz)
    twin_corr = BayesianDigitalTwin(pipe=pipe, n_particles=n_particles, frailty_aware=True, surrogate=pi_gp, seed=2026)
    twin_naive = BayesianDigitalTwin(pipe=pipe, n_particles=n_particles, frailty_aware=False, surrogate=pi_gp, seed=2026)

    a_t, c_t = a0_mm * 1e-3, a0_mm * 5e-3
    scan_events = {0.0: ("miss", None), 2.0: ("miss", None), 4.0: ("miss", None), 6.0: ("det", 0.0006), 8.0: ("det", 0.0004)}
    rows = []
    for step in range(25):
        t = step * 0.5
        meas_mm = np.nan
        if t in scan_events:
            kind, noise = scan_events[t]
            rd = InspectionReading(t, False) if kind == "miss" else InspectionReading(t, True, max(a_t + noise, 0.0005), c_t)
            twin_corr.update(rd)
            if compare_naive:
                twin_naive.update(rd)
            if rd.detected:
                meas_mm = rd.a_meas_m * 1000.0

        sc = twin_corr.snapshot(compute_rul=(t == 6.0))
        sn = twin_naive.snapshot(compute_rul=False) if compare_naive else None
        rows.append({
            "t_yr": t,
            "a_true": a_t * 1000.0,
            "a_meas": meas_mm,
            "p50": sc.a_p50_mm,
            "p05": sc.a_p05_mm,
            "p95": sc.a_p95_mm,
            "risk_1yr": sc.p_fail_next_1yr * 1000.0,
            "rul_p10": sc.rul_p10_yr,
            "eta": sc.eta_mean,
            "n_p50": sn.a_p50_mm if sn else np.nan,
            "n_risk_1yr": sn.p_fail_next_1yr * 1000.0 if sn else np.nan,
        })
        if step < 24:
            a_t, c_t = step_single_true_flaw_heun(a_t, c_t, xc_true, pipe, 0.5, n_substeps=4, surrogate=pi_gp)
            twin_corr.propagate(0.5, use_surrogate=True)
            if compare_naive:
                twin_naive.propagate(0.5, use_surrogate=True)

    df_t = pd.DataFrame(rows)
    row6 = df_t.loc[df_t["t_yr"] == 6.0].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Posterior Median Depth (Yr 12)", f"{df_t['p50'].iloc[-1]:.2f} mm")
    c2.metric("Predicted 1-Yr Risk (Yr 6)", f"{row6['risk_1yr']:.2f} / 1,000")
    c3.metric("P10 Remaining Useful Life (Yr 6)", f"{row6['rul_p10']:.1f} yr")
    c4.metric("Posterior Detectability Shift E[η]", f"{df_t['eta'].iloc[-1]:.2f}")

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
    ax1.plot(df_t["t_yr"], df_t["a_true"], "k-", lw=2.2, label="Hidden true flaw")
    ax1.plot(df_t["t_yr"], df_t["p50"], color=BLUE, lw=2.0, label="Correlation-aware Twin (P50)")
    ax1.fill_between(df_t["t_yr"], df_t["p05"], df_t["p95"], color=BLUE, alpha=0.18, label="90% Credible Interval")
    if compare_naive:
        ax1.plot(df_t["t_yr"], df_t["n_p50"], "--", color=RED, lw=1.6, label="Naive independent Twin (P50)")
    dets = df_t[df_t["a_meas"].notna()]
    ax1.scatter(dets["t_yr"], dets["a_meas"], s=55, marker="D", color=AMBER, edgecolor=INK, zorder=6, label="EMAT detection")
    for tm in (0.0, 2.0, 4.0):
        ax1.axvline(tm, color="#8a9aa6", ls=":", lw=1.0)
    ax1.axhline(0.8 * pipe.wall_m * 1000.0, color=RED, ls="-.", lw=1.2, label="0.8t wall limit")
    ax1.set_xlabel("Operating time (years)")
    ax1.set_ylabel("Crack depth a (mm)")
    ax1.set_title("Live Bayesian Crack-Depth Tracking (3 Missed Scans + 2 EMAT Detections)")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper left")

    ax2.plot(df_t["t_yr"], df_t["risk_1yr"], "-o", ms=3.5, color=BLUE, lw=2.0, label="Correlation-aware 1-yr risk")
    if compare_naive:
        ax2.plot(df_t["t_yr"], df_t["n_risk_1yr"], "--s", ms=3.2, color=RED, lw=1.6, label="Naive independent 1-yr risk")
    ax2.axhline(1.0, color="#5a6b78", ls="--", lw=1.0, label="Annual risk limit (1.0 / 1,000)")
    ax2.set_yscale("symlog", linthresh=0.5)
    ax2.set_ylim(bottom=0.0)
    ax2.set_xlabel("Operating time (years)")
    ax2.set_ylabel("Predicted 1-yr failure risk (per 1,000)")
    ax2.set_title("Early-Warning Failure Risk Under Repeated Missed Scans")
    ax2.legend(frameon=False, fontsize=8.3, loc="upper left")
    fig1.tight_layout()
    st.pyplot(fig1)

# ==============================================================================
# TAB 2: NIST PHYSICS-INFORMED SURROGATE OOD EXPLORER
# ==============================================================================
with tab2:
    st.subheader("Out-of-Distribution (OOD) Generalization on 65 Real NIST API 5L X52 & X70 Records")
    col_s1, col_s2, col_s3 = st.columns([1.4, 1.0, 1.0])
    with col_s1:
        ood_mode = st.selectbox(
            "Select OOD Extrapolation Test",
            [
                "High-ΔK Extrapolation (Train ΔK ≤ 18 → Predict up to 34 MPa√m, X52)",
                "Blind Steel-Grade Transfer (Train X52 only → Predict X70 1 Hz)",
                "Frequency Shift Extrapolation (Train 1 Hz & Air → Predict X70 0.1 Hz)",
            ],
        )
    with col_s2:
        q_dk = st.slider("Live Query ΔK (MPa√m)", 10.0, 32.0, 20.0, 0.5)
        q_grade = st.selectbox("Query Steel Grade", ["X65", "X52", "X70"], index=0, key="q_grade")
    with col_s3:
        q_p = st.slider("Query H₂ Pressure (MPa)", 0.0, 15.0, 10.0, 0.5)
        q_f = st.select_slider("Query Frequency (Hz)", options=[1e-4, 1e-2, 0.1, 1.0, 10.0], value=0.1)

    # Instant microsecond query evaluation
    pr_q = STEEL_PRESETS[q_grade]
    prior_q = float(paper6_modified_paris_dadN_mm(q_dk, q_f, p_H2_MPa=q_p, R_ratio=0.5, grade=q_grade))
    s_q = float(damkohler_saturation(q_dk, q_f, q_p, pr_q["sigma_y0"], pr_q["D_L"]))
    Xq = np.array([[np.log10(q_dk), s_q, pr_q["sigma_y0"] / 450.0, 0.0]])
    t_q0 = time.perf_counter()
    mu_q, sd_tot_q, sd_epi_q = pi_gp.predict(Xq, np.array([np.log10(max(prior_q, 1e-12))]), include_noise=True)
    q_us = (time.perf_counter() - t_q0) * 1e6

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("PI-GP Predicted da/dN", f"{10**mu_q[0]:.2e} mm/cyc")
    m2.metric("Damköhler Saturation s(Π)", f"{s_q:.3f}")
    m3.metric("Epistemic Uncert. (σ_epi)", f"±{sd_epi_q[0]:.3f} dec")
    m4.metric("Single-Query Latency", f"{q_us:.0f} μs")

    # Fit OOD split live for visualization
    X_all = df_nist[FEATURE_COLS].values
    y_all = df_nist["log10_y"].values
    p_all = df_nist["log10_prior"].values

    if ood_mode.startswith("High-ΔK"):
        tr_mask = df_nist["dK"].values <= 18.0
        plot_df = df_nist[(df_nist["grade"] == "X52") & (df_nist["condition"].str.contains("modern"))]
        g_plot, f_plot, p_plot, dK_min, dK_max = "X52", 1.0, 5.5, 11.5, 33.5
        shade = (18.0, 34.0)
        tr_sub = plot_df["dK"] <= 18.0
    elif ood_mode.startswith("Blind"):
        tr_mask = df_nist["grade"].values == "X52"
        plot_df = df_nist[(df_nist["grade"] == "X70") & (df_nist["freq_Hz"] == 1.0) & (df_nist["p_H2_MPa"] > 0)]
        g_plot, f_plot, p_plot, dK_min, dK_max = "X70", 1.0, 5.5, 10.5, 29.0
        shade = (10.5, 29.0)
        tr_sub = pd.Series(False, index=plot_df.index)
    else:
        tr_mask = ~((df_nist["grade"].values == "X70") & (df_nist["freq_Hz"].values < 0.5))
        plot_df = df_nist[(df_nist["grade"] == "X70") & (df_nist["freq_Hz"] < 0.5)]
        g_plot, f_plot, p_plot, dK_min, dK_max = "X70", 0.1, 5.5, 10.5, 26.0
        shade = (10.5, 26.0)
        tr_sub = pd.Series(False, index=plot_df.index)

    gp_pi_s = PhysicsInformedGP(mean_mode="physics").fit(X_all[tr_mask], y_all[tr_mask], p_all[tr_mask], n_restarts=3, seed=77)
    gp_lin_s = PhysicsInformedGP(mean_mode="linear").fit(X_all[tr_mask], y_all[tr_mask], p_all[tr_mask], n_restarts=3, seed=77)
    gp_bb_s = PhysicsInformedGP(mean_mode="constant").fit(X_all[tr_mask], y_all[tr_mask], p_all[tr_mask], n_restarts=3, seed=77)

    dK_g = np.linspace(dK_min, dK_max, 120)
    pr_p = STEEL_PRESETS[g_plot]
    s_g = damkohler_saturation(dK_g, f_plot, p_plot, pr_p["sigma_y0"], pr_p["D_L"])
    prior_g = np.log10(paper6_modified_paris_dadN_mm(dK_g, f_plot, p_H2_MPa=p_plot, R_ratio=0.5, grade=g_plot))
    Xg = np.column_stack([np.log10(dK_g), s_g, np.full_like(dK_g, pr_p["sigma_y0"] / 450.0), np.zeros_like(dK_g)])

    mu_p, sd_p, _ = gp_pi_s.predict(Xg, prior_g, include_noise=True)
    mu_l, _, _ = gp_lin_s.predict(Xg, prior_g, include_noise=True)
    mu_b, _, _ = gp_bb_s.predict(Xg, prior_g, include_noise=True)

    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.1))
    ax_l.axvspan(shade[0], shade[1], color="#f2ece6", alpha=0.65, label="OOD test zone")
    ax_l.plot(dK_g, 10 ** prior_g, ":", color="#677884", lw=1.5, label="Damköhler physics prior")
    ax_l.plot(dK_g, 10 ** mu_p, "-", color=BLUE, lw=2.2, label="PI-GP (+95% CI)")
    ax_l.fill_between(dK_g, 10 ** (mu_p - 1.96 * sd_p), 10 ** (mu_p + 1.96 * sd_p), color=BLUE, alpha=0.18)
    ax_l.plot(dK_g, 10 ** mu_l, "-.", color=TEAL, lw=1.6, label="Log-Linear Paris GP")
    ax_l.plot(dK_g, 10 ** mu_b, "--", color=RED, lw=1.7, label="Black-Box GP (const. mean)")
    if tr_sub.any():
        ax_l.scatter(plot_df.loc[tr_sub, "dK"], plot_df.loc[tr_sub, "da_dN"], s=34, color=INK, zorder=6, label="NIST train")
    ax_l.scatter(plot_df.loc[~tr_sub, "dK"], plot_df.loc[~tr_sub, "da_dN"], s=42, facecolors="white", edgecolors=RED, lw=1.5, zorder=7, label="NIST OOD test")
    ax_l.set_yscale("log")
    ax_l.set_xlabel("Stress-intensity range ΔK (MPa√m)")
    ax_l.set_ylabel("Crack growth rate da/dN (mm/cycle)")
    ax_l.set_title("OOD Extrapolation & Uncertainty Bands")
    ax_l.legend(frameon=False, fontsize=8.0, loc="lower right")

    cats = ["5-fold CV", "High-ΔK OOD", "X52→X70", "1→0.1 Hz"]
    by_name = {m.name: m for m in metrics}
    specs = [
        ("Physics-Informed GP (PI-GP)", "PI-GP (ours)", BLUE),
        ("Pure Physics Prior (Paper 6)", "Pure Physics", "#7a8b96"),
        ("Log-Linear-Mean GP (Paris)", "Log-Linear GP", TEAL),
        ("PI-Residual MLP Ensemble", "PI-MLP Ens.", PURPLE),
        ("Black-Box GP (Const. Mean)", "Black-Box GP", RED),
    ]
    x_idx = np.arange(len(cats))
    bw = 0.16
    for j, (fn, sl, col) in enumerate(specs):
        mm = by_name[fn]
        ax_r.bar(x_idx + (j - 2.0) * bw, [mm.cv_rmse, mm.ood_dk_rmse, mm.x52_to_x70_rmse, mm.freq_1to01_rmse], width=bw, color=col, alpha=0.92, label=sl)
    ax_r.set_xticks(x_idx, cats)
    ax_r.set_ylabel("RMSE (log10 da/dN)")
    ax_r.set_ylim(0, 0.76)
    ax_r.set_title("Five-Model Benchmark Across Interpolation & OOD Splits")
    ax_r.legend(frameon=False, fontsize=8.0, ncol=2, loc="upper left")
    fig2.tight_layout()
    st.pyplot(fig2)

    tbl_s = pd.DataFrame([
        {
            "Model": m.name.replace(" (Paper 6)", " (Damköhler)"),
            "5-Fold CV RMSE": round(m.cv_rmse, 3),
            "CV NLPD": round(m.cv_nlpd, 2),
            "High-ΔK OOD": round(m.ood_dk_rmse, 3),
            "X52→X70 Transfer": round(m.x52_to_x70_rmse, 3),
            "X70→X52 Transfer": round(m.x70_to_x52_rmse, 3),
            "1→0.1 Hz Shift": round(m.freq_1to01_rmse, 3),
        }
        for m in metrics
    ])
    st.dataframe(tbl_s, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: 40-YEAR ADAPTIVE POMDP COST & RISK SIMULATOR
# ==============================================================================
with tab3:
    st.subheader("Live 40-Year Paired Grid-Bayes POMDP vs. Open-Loop Inspection Simulator (API 5L X65)")
    p1, p2, p3 = st.columns(3)
    with p1:
        c_fail = st.slider("Failure Consequence C_fail (EMAT units)", 250.0, 1000.0, 500.0, 50.0)
        c_rep = st.slider("Excavation / Repair Cost C_rep", 2.0, 6.0, 3.5, 0.5)
    with p2:
        sigma_eta = st.slider("Correlated NDT Detectability Spread σ_η", 0.0, 1.2, 0.5, 0.1)
        undercall_pct = st.slider("Systematic EMAT Wall Undercall (%)", 0.0, 12.0, 0.0, 2.0)
    with p3:
        false_call_rate = st.slider("Benign False-Call Rate λ_false (/run)", 0.0, 1.0, 0.5, 0.25)
        discount_pct = st.slider("Annual NPV Discount Rate γ (%/yr)", 0.0, 5.0, 0.0, 1.0)

    df_p, elapsed_ms = _run_pomdp_cached(
        n_assets=2000,
        c_fail=c_fail,
        c_rep=c_rep,
        sigma_eta=sigma_eta,
        undercall_pct=undercall_pct,
        false_call_rate=false_call_rate,
        discount_pct=discount_pct,
    )

    row_2y = df_p.loc[df_p["policy"] == "Fixed: Periodic 2y (3.0 mm)"].iloc[0]
    row_p14 = df_p.loc[df_p["policy"].str.startswith("Fixed: Pareto 14 (opt")].iloc[0]
    row_f = df_p.loc[df_p["policy"] == "Adaptive POMDP (Frailty-Aware)"].iloc[0]
    row_n = df_p.loc[df_p["policy"] == "Adaptive POMDP (Naive Indep.)"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Adaptive POMDP Cost",
        f"{row_f['expected_cost']:.2f}",
        f"{row_f['saving_pct_vs_2y_3mm']:+.1f}% vs Periodic 2y",
    )
    k2.metric(
        "POMDP 40-Yr Failure Risk",
        f"{row_f['c40_per_1000']:.1f} / 1,000",
        f"vs {row_2y['c40_per_1000']:.1f} (2y) & {row_n['c40_per_1000']:.1f} (Naive)",
        delta_color="off",
    )
    save_vs_p14 = 100.0 * (row_p14["expected_cost"] - row_f["expected_cost"]) / row_p14["expected_cost"]
    k3.metric("POMDP vs. Optimal Pareto 14", f"{save_vs_p14:+.1f}%", f"Pareto 14 cost: {row_p14['expected_cost']:.2f}")
    k4.metric("Paired 2,000-Asset Runtime", f"{elapsed_ms:.0f} ms", "Exact Grid-Bayes CRN")

    # Clean display labels (no internal jargon)
    disp_map = {
        "Fixed: Periodic 2y (3.0 mm)": "Periodic 2y (3.0 mm)",
        "Fixed: Periodic 2y (opt 2.0 mm)": "Periodic 2y (opt 2.0 mm)",
        "Fixed: Periodic 2y (opt 0.0 mm)": "Periodic 2y (opt 0.0 mm)",
        "Fixed: Pareto 14 (3.0 mm)": "Pareto 14 (3.0 mm)",
        "Fixed: Pareto 14 (opt 2.0 mm)": "Pareto 14 (opt 2.0 mm)",
        "Fixed: Pareto 14 (opt 0.0 mm)": "Pareto 14 (opt 0.0 mm)",
        "Fixed: Periodic 2y (Repair-All)": "Periodic 2y (Repair-All)",
        "Adaptive POMDP (Frailty-Aware)": "Adaptive POMDP (Corr.-Aware)",
        "Adaptive POMDP (VoI + Derate)": "Adaptive POMDP (VoI + Derate)",
        "Adaptive POMDP (Naive Indep.)": "Adaptive POMDP (Naive Indep.)",
    }
    labels = [disp_map.get(p, p) for p in df_p["policy"]]

    fig3, (ax_c, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    y_pos = np.arange(len(df_p))
    ci, cr, cd, cf = df_p["cost_insp"].values, df_p["cost_rep"].values, df_p["cost_derate"].values, df_p["cost_fail"].values
    ax_c.barh(y_pos, ci, color=BLUE, label="Inspection")
    ax_c.barh(y_pos, cr, left=ci, color=TEAL, label="Repair (incl. false calls)")
    ax_c.barh(y_pos, cd, left=ci + cr, color=AMBER, label="Derating")
    ax_c.barh(y_pos, cf, left=ci + cr + cd, color=RED, label="Failure consequence")
    for yi, tot in zip(y_pos, df_p["expected_cost"].values):
        ax_c.text(tot + 0.35, yi, f"{tot:.1f}", va="center", ha="left", fontsize=8.4, fontweight="bold", color=INK)
    ax_c.set_yticks(y_pos, labels, fontsize=8.3)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Expected 40-yr lifecycle cost (EMAT units)")
    ax_c.set_xlim(0, float(df_p["expected_cost"].max()) * 1.18)
    ax_c.set_title("Lifecycle Cost Decomposition")
    ax_c.legend(frameon=False, fontsize=8.0, loc="lower right")

    for i, r in df_p.iterrows():
        lbl = labels[i]
        col = BLUE if "Corr.-Aware" in lbl else (RED if "Naive" in lbl else (INK if "Repair-All" in lbl else (TEAL if "Pareto" in lbl else AMBER)))
        mk = "o" if r["kind"] == "pomdp" else "s"
        ax_r.scatter(r["mean_inspections"], r["c40_per_1000"], s=70, color=col, marker=mk, edgecolor=INK, lw=0.8, zorder=5)
        ax_r.annotate(lbl, (r["mean_inspections"], r["c40_per_1000"]), xytext=(5, 4), textcoords="offset points", fontsize=7.6, color=col, fontweight="bold")
    ax_r.set_xlabel("Mean inspection runs per asset (40 yr)")
    ax_r.set_ylabel("40-year failure probability (per 1,000)")
    ax_r.set_title("Inspection Burden vs. 40-Year Failure Risk")
    fig3.tight_layout()
    st.pyplot(fig3)

    show_df = pd.DataFrame({
        "Policy": labels,
        "Mean Visits": df_p["mean_inspections"].round(2),
        "False Repairs": df_p["mean_false_repairs"].round(3),
        "40-Yr Fail (/1k)": df_p["c40_per_1000"].round(1),
        "Peak 1-Yr Risk (/1k)": df_p["roll_peak_per_1000"].round(1),
        "Expected Cost": df_p["expected_cost"].round(2),
        "Saving vs 2y (%)": df_p["saving_pct_vs_2y_3mm"].round(1),
    })
    st.dataframe(show_df, use_container_width=True, hide_index=True)

with st.expander("About the Engine & Open-Source Code"):
    st.markdown(
        "- **Physics-Informed Residual GP:** Exact Cholesky ARD Matérn-5/2 surrogate fusing Damköhler hydrogen-diffusion kinetics with 65 real NIST API 5L X52 & X70 fatigue points (`5.9 μs`/query).\n"
        "- **Bayesian Digital Twin:** 2,048-particle SMC filter with active PI-GP epistemic propagation, correlated EMAT detectability, and variance-preserving Liu–West (2001) shrinkage (`89.1%` empirical 90% CI coverage across 200 hidden flaws).\n"
        "- **Repository & Colab GPU Notebook:** [github.com/kingsleynwoke/h2-digital-twin-pomdp](https://github.com/kingsleynwoke/h2-digital-twin-pomdp)"
    )
