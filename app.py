"""Interactive Hydrogen Pipeline Bayesian Digital Twin Dashboard (Streamlit).

Run locally:
    streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.physics_prior import PipeSpec, STEEL_PRESETS, newman_raju_pipe_sif, paper6_modified_paris_dadN_mm
from src.surrogate import benchmark_surrogates
from src.digital_twin import BayesianDigitalTwin, InspectionReading

st.set_page_config(page_title="H2 Pipeline Bayesian Digital Twin", layout="wide")
st.title("Physics-Informed Hydrogen Pipeline Digital Twin & Adaptive POMDP")
st.caption("Multiscale engine combining Paper 6 Damkohler kinetics, real NIST X52/X70 PI-GP UQ, Paper 1 NDT frailty, and Paper 3 BS 7910 FAD mechanics.")

with st.sidebar:
    st.header("Pipeline & Inspection Parameters")
    grade = st.selectbox("API 5L Steel Grade", ["X65", "X52", "X70"], index=0)
    p_max = st.slider("Operating Pressure p_max (MPa)", 4.0, 15.0, 10.0, 0.5)
    freq_hz = st.select_slider("Loading-Ramp Frequency f_eff (Hz)", options=[4.63e-5, 1e-3, 1e-2, 1e-1, 1.0], value=4.63e-5)
    frailty_aware = st.checkbox("Frailty-Aware Digital Twin (Paper 1)", value=True)
    n_particles = st.select_slider("SMC Particle Count", options=[512, 1024, 2048], value=1024)
    st.subheader("Hidden Ground-Truth Flaw")
    a0_mm = st.slider("True initial depth a0 (mm)", 1.0, 5.0, 2.9, 0.1)
    xc_true = st.slider("True rate multiplier X_C", 0.5, 2.5, 1.45, 0.05)

@st.cache_resource
def _get_surrogate():
    metrics, fitted, _ = benchmark_surrogates()
    return metrics, fitted["Physics-Informed GP (PI-GP)"]

metrics, pi_gp = _get_surrogate()
pipe = PipeSpec(grade=grade, p_max_MPa=p_max, p_min_MPa=0.5 * p_max, ramp_freq_Hz=freq_hz)
twin = BayesianDigitalTwin(pipe=pipe, n_particles=n_particles, frailty_aware=frailty_aware, surrogate=pi_gp, seed=2026)

a_t, c_t = a0_mm * 1e-3, a0_mm * 5e-3
scan_events = {0.0: ("miss", None), 2.0: ("miss", None), 4.0: ("miss", None), 6.0: ("det", -0.0004), 8.0: ("det", 0.0003)}
rows = []
for step in range(25):
    t = step * 0.5
    if t in scan_events:
        kind, noise = scan_events[t]
        rd = InspectionReading(t, False) if kind == "miss" else InspectionReading(t, True, max(a_t + noise, 0.0005), c_t)
        twin.update(rd)
    snap = twin.snapshot()
    rows.append({"t_yr": t, "a_true": a_t * 1000, "p50": snap.a_p50_mm, "p05": snap.a_p05_mm, "p95": snap.a_p95_mm, "risk_1yr": snap.p_fail_next_1yr * 1000, "rul_p10": snap.rul_p10_yr, "eta": snap.eta_mean})
    if step < 24:
        for _ in range(4):
            dN = 0.5 * pipe.cycles_per_year / 4.0
            ka, kc, _ = newman_raju_pipe_sif(a_t, c_t, pipe.hoop_max_MPa, pipe.diameter_m, pipe.wall_m)
            ra = xc_true * float(paper6_modified_paris_dadN_mm((1 - pipe.R_ratio) * ka, pipe.ramp_freq_Hz, pipe.p_max_MPa, pipe.R_ratio, pipe.grade)) * 1e-3
            rc = xc_true * float(paper6_modified_paris_dadN_mm((1 - pipe.R_ratio) * kc, pipe.ramp_freq_Hz, pipe.p_max_MPa, pipe.R_ratio, pipe.grade)) * 1e-3
            a_t = min(a_t + dN * ra, 0.90 * pipe.wall_m)
            c_t += dN * rc
        twin.propagate(0.5)

df = pd.DataFrame(rows)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Final Posterior Depth (P50)", f"{df['p50'].iloc[-1]:.2f} mm")
c2.metric("1-Yr Failure Risk (Year 6)", f"{df.loc[df['t_yr']==6.0, 'risk_1yr'].iloc[0]:.2f} / 1,000")
c3.metric("P10 RUL at Year 6", f"{df.loc[df['t_yr']==6.0, 'rul_p10'].iloc[0]:.1f} yr")
c4.metric("Posterior Frailty E[eta]", f"{df['eta'].iloc[-1]:.2f}")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(df["t_yr"], df["a_true"], "k-", lw=2, label="Hidden true flaw")
ax.plot(df["t_yr"], df["p50"], color="#156481", lw=2, label="Digital Twin P50")
ax.fill_between(df["t_yr"], df["p05"], df["p95"], color="#156481", alpha=0.2, label="90% Credible Interval")
ax.axhline(0.8 * pipe.wall_m * 1000, color="#b8431b", ls="--", label="0.8t limit")
ax.set_xlabel("Operating time (years)")
ax.set_ylabel("Crack depth (mm)")
ax.legend()
st.pyplot(fig)
