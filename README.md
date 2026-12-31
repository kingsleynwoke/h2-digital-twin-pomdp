> **Paper under revision.** The earlier paper is being replaced by a new study, which is in preparation. The text below describes the earlier version. The earlier paper is kept in the [archive-old-version](https://github.com/kingsleynwoke/h2-digital-twin-pomdp/tree/archive-old-version) branch.

# Physics-Informed Residual Surrogate Digital Twin & Adaptive POMDP Inspection Planning for Pressurized Hydrogen Pipelines

[![Live Digital Twin Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://h2-digital-twin-pomdp-bcyryqk2w3ybqgnxvacehx.streamlit.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/h2-digital-twin-pomdp/blob/main/notebooks/colab_runner.ipynb)

**Live Interactive Dashboard:** https://h2-digital-twin-pomdp-bcyryqk2w3ybqgnxvacehx.streamlit.app/

Closed-loop **Physics-Informed Digital Twin** and **Adaptive Grid-Bayes POMDP** inspection planner uniting coupled chemo-elastoplastic hydrogen fracture kinetics ([h2-phasefield-paris](https://github.com/kingsleynwoke/h2-phasefield-paris)), correlated NDT detectability bounds ([repeated-inspection-bounds](https://github.com/kingsleynwoke/repeated-inspection-bounds)), and 2-axis API 5L X65 pipeline fracture/risk mechanics ([hydrogen-inspection-windows](https://github.com/kingsleynwoke/hydrogen-inspection-windows)).

## Key Verified Results

### 1. Five-Model × Five-Split Multi-Fidelity Surrogate Benchmark (65 NIST API 5L X52 & X70 Points)
| Model | 5-Fold CV RMSE | High-$\Delta K$ OOD | Blind X52→X70 | Reverse X70→X52 | 1→0.1 Hz Freq. |
|---|---:|---:|---:|---:|---:|
| Pure Physics Prior (Damköhler law) | 0.281 | 0.347 | 0.204 | 0.325 | **0.067** |
| **Physics-Informed GP (PI-GP)** | 0.062 | 0.264 | **0.163** | 0.254 | 0.106 |
| PI-Residual MLP Ensemble (5-member) | 0.057 | **0.237** | 0.590 | 0.252 | 0.406 |
| Log-Linear-Mean GP (Paris trend) | **0.057** | 0.247 | 0.269 | **0.225** | 0.373 |
| Black-Box GP (Constant Mean) | 0.060 | 0.443 | 0.631 | 0.621 | 0.098 |

- **Latency (single CPU, BLAS):** `58.98 ms` for 10,000 PI-GP queries (`5.9 μs`/query, $>10^7\times$ faster than 2D FEniCSx FEM); `346.8 ms` per 1-year 2,048-particle SMC Digital Twin cycle with live PI-GP epistemic propagation (`21.3 ms` in fast analytical prior mode).
- **200-Flaw SMC Calibration Audit ($\sigma_\eta=1.0$, PI-GP active):** Frailty-Aware SMC with exact Liu–West (2001) shrinkage achieves **89.1%** empirical 90% CI coverage (`0.785 mm` RMSE) vs. **79.6%** under-coverage (`0.839 mm` RMSE) for a naive independent SMC filter.

### 2. Out-of-Sample 10,000-Asset Paired Grid-Bayes POMDP Benchmark (Realistic EMAT, $\lambda_{\rm false}=0.5$/run)
| Regime & Policy | Visits | False Rep. | $C_{40}$ (/1k) | $r_{\rm roll}$ (/1k) | Cost | Saving vs. 2y (3mm) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline ($\sigma_\eta=0.5$):** Fixed Periodic 2y (3.0 mm) | 10.52 | 0.002 | 22.9 | 5.0 | 24.23 | 0.0% |
| **Baseline ($\sigma_\eta=0.5$):** Fixed Pareto 14 (opt 2.0 mm) | 8.25 | 0.208 | 15.2 | 1.2 | 18.82 | +22.3% |
| **Baseline ($\sigma_\eta=0.5$):** Fixed Periodic 2y (Repair-All) | 8.11 | 4.084 | 7.0 | 0.4 | 28.52 | -17.7% |
| **Baseline ($\sigma_\eta=0.5$):** **Adaptive POMDP (Frailty-Aware)** | **9.13** | **0.038** | **9.6** | **0.8** | **16.49** | **+31.9%** |
| **Baseline ($\sigma_\eta=0.5$):** Adaptive POMDP (Naive Indep.) | 5.52 | 0.374 | 31.4 | 1.8 | 24.63 | -1.7% |
| **Severe Frailty ($\sigma_\eta=1.0$):** **Adaptive POMDP (Frailty-Aware)** | **9.04** | **0.037** | **41.9** | **2.0** | **32.40** | **+18.1%** |
| **Severe Frailty ($\sigma_\eta=1.0$):** Adaptive POMDP (Naive Indep.) | 5.26 | 0.348 | 69.3 | 2.9 | 43.16 | -9.1% |
| **Frailty + -10% Undercall:** **Adaptive POMDP (Frailty-Aware)** | **11.25** | **0.049** | **16.8** | **1.0** | **22.06** | **+41.9%** |

Across all eight cost-ratio, 3%–5% NPV discounting, off-peak derating, and benign false-call ($\lambda_{\rm false}\in[0,1]$) sensitivity regimes, Frailty-Aware POMDP beats both Periodic 2y (**+28.0% to +49.8%**) and cost-optimal Pareto 14 (**+5.7% to +30.8%**).

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest tests/test_digital_twin.py -v   # 5/5 automated checks
python run_experiments.py                          # Studies 1-3 + 600 DPI figures
python run_sensitivity.py                          # Latency, NPV, cost & false-call sweeps
streamlit run app.py                               # Interactive Digital Twin dashboard
```

## Repository Layout
- `src/physics_prior.py` — Damköhler Modified Paris' Law, BS 7910 FAD, Newman–Raju/Folias SIF, frailty-augmented EMAT POD.
- `src/surrogate.py` — Exact BLAS Cholesky PI-GP, Pure Physics, Log-Linear GP, 5-member Heteroscedastic MLP Ensemble, and Black-Box GP benchmarks.
- `src/pinn_ensemble.py` — Optional PyTorch GPU Physics-Informed Residual Deep Ensemble (used on Google Colab GPU).
- `src/digital_twin.py` — 2,048-particle SMC Digital Twin with active PI-GP epistemic propagation, exact Liu–West shrinkage, and 200-flaw calibration audit.
- `src/pomdp_planner.py` — Vectorized exact Grid-Bayes belief-space POMDP, out-of-sample policy optimization, discounting, and benign false-call simulation.
- `manuscript/Paper_7.tex` & `manuscript/Paper_7.pdf` — Complete 10-page Q1 manuscript (0 warnings) + Overleaf ZIP.
- `app.py` & `Dockerfile` — Containerized interactive Streamlit Bayesian Digital Twin dashboard.
- `notebooks/colab_runner.ipynb` — One-click Google Colab GPU notebook with Google Drive export and 600 DPI figure previews.
