# h2-digital-twin-pomdp

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/h2-digital-twin-pomdp/blob/main/notebooks/colab_runner.ipynb)

**Physics-Informed Multi-Fidelity Surrogate Digital Twin and Adaptive POMDP Inspection Planning for Hydrogen-Assisted Fatigue** (Paper 7 — Frontier SciML & Digital Twin Companion to Papers 1, 2, 3, and 6).

## Architecture Overview

This repository bridges continuum chemo-elastoplastic fracture physics, probabilistic non-destructive testing (NDT) reliability, and closed-loop sequential decision-making into a unified industrial Digital Twin:

1. **Physics-Informed Multi-Fidelity Residual GP Surrogate (`src/surrogate.py`, `src/pinn_ensemble.py`):**
   - Trains an exact Cholesky ARD Matérn-5/2 Gaussian Process on the residual between **65 real NIST API 5L X52 & X70 hydrogen fatigue observations** (`data/`) and the physics-derived **Damköhler Modified Paris' Law** prior from `h2-phasefield-paris` (Paper 6).
   - Cuts high-$\Delta K$ out-of-distribution extrapolation RMSE by **31%** (`0.243` vs. `0.352`) and **blind X52 $\to$ X70 steel-grade transfer RMSE by 71%** (`0.204` vs. `0.697`, $3.4\times$ better) relative to a black-box GP while preserving 100% OOD 95% CI coverage.
   - Includes a **PyTorch Physics-Informed Residual Deep Ensemble** (`src/pinn_ensemble.py`) for GPU benchmarking in Google Colab.
2. **Real-Time Bayesian Digital Twin (`src/digital_twin.py`):**
   - Vectorized Sequential Monte Carlo (Particle Filter) tracking the joint hidden flaw state $(a_t, c_t, \ln X_C, \eta_{\rm pod})$ over 40 years of hydrogen service with BS 7910 FAD mechanics (`src/physics_prior.py`).
   - Explicitly incorporates **persistent flaw-level detectability frailty** ($\eta_{\rm pod}$, Paper 1) during negative-evidence (missed-scan) updates, preventing the dangerous overconfidence of naive independent-NDT filters.
3. **Closed-Loop Adaptive POMDP Planner & Value of Information (`src/pomdp_planner.py`):**
   - Benchmarks belief-space adaptive policies (`WAIT`, `INSPECT_EMAT`, `DERATE`, `REPAIR`) against Paper 3's fixed open-loop schedules (`Periodic 2y`, `Pareto 14`) across **10,000 paired 40-year asset lifecycles**:
     - **Nominal ($d_{\rm acc}=3\text{ mm}$):** Frailty-Aware POMDP cuts inspections by **32%** (`7.12` vs. `10.54`), cuts 40-year failures by **58%** (`6.2` vs. `14.6` per 1,000), and lowers expected lifecycle cost by **37.6%** (`12.55` vs. `20.12`).
     - **Persistent NDT frailty ($\sigma_\eta = 1.0$):** Frailty-Aware POMDP saves **11.3%** over Periodic 2y (`35.08` vs. `39.56`), whereas a Naive Independent POMDP suffers a failure explosion (`81.4/1,000`, `-18.8%` cost penalty).
     - **Frailty + EMAT $-10\%$ wall undercall bias:** Frailty-Aware POMDP halves 40-year failures (`24.6` vs. `47.8/1,000`) and cuts lifecycle cost by **41.0%** (`22.42` vs. `37.99`).
4. **Interactive Digital Twin Dashboard & Docker Deployment (`app.py`, `Dockerfile`):**
   - Ready-to-run Streamlit application for real-time crack depth tracking, posterior RUL, and frailty belief inspection.

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest tests/test_digital_twin.py -v
python run_experiments.py
streamlit run app.py
```

## Run in Google Colab (with PyTorch GPU Deep Ensemble Benchmark)

Click the **Open in Colab** badge above to run [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb), which mounts Google Drive, runs all unit tests, executes the full PI-GP + PyTorch Deep Ensemble benchmark on GPU, runs the 10,000-asset POMDP comparisons, and previews all 600 DPI figures inline.
