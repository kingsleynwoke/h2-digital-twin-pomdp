"""Interactive Hydrogen Pipeline Bayesian Digital Twin Dashboard (Streamlit).

Run locally:
    streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.physics_prior import PipeSpec
from src.surrogate import benchmark_surrogates
from src.digital_twin import BayesianDigitalTwin, InspectionReading, step_single_true_flaw_heun

st.set_page_config(page_title="H2 Pipeline Bayesian Digital Twin", layout="wide")
st.title("Physics-Informed Hydrogen Pipeline Digital Twin")
st.caption(
    "Real-time Sequential Monte Carlo (SMC) Bayesian crack-tracking engine combining "
    "Damköhler hydrogen-diffusion kinetics, a physics-informed residual Gaussian process (PI-GP) "
    "calibrated to 65 NIST API 5L X52/X70 measurements, correlated EMAT detectability modeling, "
    "and BS 7910 Option 1 Failure Assessment Diagram (FAD) mechanics."
)

with st.sidebar:
    st.header("Pipeline & Operating Parameters")
    grade = st.selectbox("API 5L Steel Grade", ["X65", "X52", "X70"], index=0)
    p_max = st.slider("Operating Pressure p_max (MPa)", 4.0, 15.0, 10.0, 0.5)
    freq_hz = st.select_slider(
        "Cyclic Loading-Ramp Frequency f_eff (Hz)",
        options=[4.63e-5, 1e-3, 1e-2, 1e-1, 1.0],
        value=4.63e-5,
    )
    compare_naive = st.checkbox("Compare vs. Naive Independent-NDT Filter", value=True)
    n_particles = st.select_slider("SMC Particle Count", options=[512, 1024, 2048], value=1024)

    st.subheader("Hidden Ground-Truth Flaw")
    a0_mm = st.slider("True initial crack depth a0 (mm)", 1.0, 5.0, 3.1, 0.1)
    xc_true = st.slider("True fatigue growth multiplier X_C", 0.5, 2.5, 1.60, 0.05)


@st.cache_resource
def _get_surrogate():
    metrics, fitted, _ = benchmark_surrogates()
    return metrics, fitted["Physics-Informed GP (PI-GP)"]


metrics, pi_gp = _get_surrogate()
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

df = pd.DataFrame(rows)
row6 = df.loc[df["t_yr"] == 6.0].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Posterior Median Depth (Yr 12)", f"{df['p50'].iloc[-1]:.2f} mm")
c2.metric("Predicted 1-Yr Risk (Yr 6)", f"{row6['risk_1yr']:.2f} / 1,000")
c3.metric("P10 Remaining Useful Life (Yr 6)", f"{row6['rul_p10']:.1f} yr")
c4.metric("Posterior Detectability Shift E[η]", f"{df['eta'].iloc[-1]:.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax1.plot(df["t_yr"], df["a_true"], "k-", lw=2.2, label="Hidden true flaw")
ax1.plot(df["t_yr"], df["p50"], color="#156481", lw=2.0, label="Correlation-aware Twin (P50)")
ax1.fill_between(df["t_yr"], df["p05"], df["p95"], color="#156481", alpha=0.18, label="90% Credible Interval")
if compare_naive:
    ax1.plot(df["t_yr"], df["n_p50"], "--", color="#b8431b", lw=1.6, label="Naive independent Twin (P50)")
dets = df[df["a_meas"].notna()]
ax1.scatter(dets["t_yr"], dets["a_meas"], s=55, marker="D", color="#c4841d", edgecolor="#172631", zorder=6, label="EMAT detection")
for tm in (0.0, 2.0, 4.0):
    ax1.axvline(tm, color="#8a9aa6", ls=":", lw=1.0)
ax1.axhline(0.8 * pipe.wall_m * 1000.0, color="#b8431b", ls="-.", lw=1.2, label="0.8t wall limit")
ax1.set_xlabel("Operating time (years)")
ax1.set_ylabel("Crack depth a (mm)")
ax1.set_title("Live Bayesian Crack-Depth Tracking (3 Missed Scans + 2 EMAT Detections)")
ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

ax2.plot(df["t_yr"], df["risk_1yr"], "-o", ms=3.5, color="#156481", lw=2.0, label="Correlation-aware 1-yr risk")
if compare_naive:
    ax2.plot(df["t_yr"], df["n_risk_1yr"], "--s", ms=3.2, color="#b8431b", lw=1.6, label="Naive independent 1-yr risk")
ax2.axhline(1.0, color="#5a6b78", ls="--", lw=1.0, label="Annual risk limit (1.0 / 1,000)")
ax2.set_yscale("symlog", linthresh=0.5)
ax2.set_xlabel("Operating time (years)")
ax2.set_ylabel("Predicted 1-yr failure risk (per 1,000)")
ax2.set_title("Early-Warning Failure Risk Under Repeated Missed Scans")
ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

fig.tight_layout()
st.pyplot(fig)

with st.expander("About the Physics-Informed Surrogate & Open-Source Code"):
    st.markdown(
        "- **Surrogate:** Exact Cholesky anisotropic Matérn-5/2 residual Gaussian Process trained on 65 digitized NIST API 5L X52 & X70 hydrogen fatigue measurements (`5.9 μs`/query, 74% lower X52→X70 transfer RMSE than a black-box GP).\n"
        "- **Bayesian Filter:** 2D semi-elliptical surface flaw $(a_t, 2c_t)$ propagated via Heun's method against a BS 7910 Option 1 FAD limit state, with variance-preserving Liu–West (2001) kernel shrinkage.\n"
        "- **Repository:** [github.com/kingsleynwoke/h2-digital-twin-pomdp](https://github.com/kingsleynwoke/h2-digital-twin-pomdp)"
    )
