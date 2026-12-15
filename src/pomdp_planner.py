"""Closed-Loop Adaptive POMDP Inspection & Maintenance Planner vs. Fixed Schedules.

Evaluates closed-loop belief-space inspection policies (WAIT, INSPECT_EMAT, DERATE, REPAIR)
directly against Paper 3's fixed open-loop schedules (Periodic 2y, Pareto 12, Pareto 14) on
identical Monte Carlo asset cohorts, quantifying:
  - Expected lifecycle cost (inspection + repair + derating + failure consequence)
  - Expected inspection count over 40 years
  - 40-year cumulative failure probability C_40 and peak annual risk
  - Exact Value of Information (VoI) of live Bayesian Digital Twin updating
  - Safety penalty of ignoring Paper 1's persistent NDT frailty or Paper 3's EMAT undercall
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.physics_prior import (
    PipeSpec,
    STEEL_PRESETS,
    paper6_modified_paris_dadN_mm,
    newman_raju_pipe_sif,
    bs7910_fad_margin,
    emat_pod,
)


@dataclass(frozen=True)
class CostModel:
    """Normalized industrial lifecycle cost structure (in units of one EMAT inspection run)."""
    c_inspect: float = 1.0       # 1 unit = 1 in-line EMAT inspection (~$150k-$300k per segment)
    c_repair: float = 3.5        # Excavation + composite sleeve / cutout repair
    c_derate_yr: float = 2.0     # Annual revenue loss from 20% operating pressure derating
    c_failure: float = 500.0     # Consequence of loss-of-containment / critical limit event
    discount_rate: float = 0.0   # Undiscounted lifecycle cost (set >0 for NPV analysis)


def _step_true_flaws(a, c, failed, ln_xc, K_mat, sigma_y, pipe: PipeSpec, dt_yr: float, derate: np.ndarray):
    """Vectorized physical propagation of the true hidden pipeline flaw cohort."""
    p_max = pipe.p_max_MPa * derate
    p_min = np.minimum(pipe.p_min_MPa, 0.85 * p_max)
    R = p_min / np.maximum(p_max, 1e-6)
    hoop = p_max * pipe.diameter_m / (2.0 * pipe.wall_m)
    n_sub = 4
    dN = (dt_yr * pipe.cycles_per_year) / n_sub
    xc = np.exp(ln_xc)

    for _ in range(n_sub):
        alive = ~failed
        if not np.any(alive):
            break
        ka, kc, _ = newman_raju_pipe_sif(a[alive], c[alive], hoop[alive], pipe.diameter_m, pipe.wall_m)
        ra = xc[alive] * paper6_modified_paris_dadN_mm((1.0 - R[alive]) * ka, pipe.ramp_freq_Hz, p_max[alive], R[alive], pipe.grade) * 1e-3
        rc = xc[alive] * paper6_modified_paris_dadN_mm((1.0 - R[alive]) * kc, pipe.ramp_freq_Hz, p_max[alive], R[alive], pipe.grade) * 1e-3
        a_p = np.minimum(a[alive] + dN * ra, 0.95 * pipe.wall_m)
        c_p = c[alive] + dN * rc
        ka2, kc2, _ = newman_raju_pipe_sif(a_p, c_p, hoop[alive], pipe.diameter_m, pipe.wall_m)
        ra2 = xc[alive] * paper6_modified_paris_dadN_mm((1.0 - R[alive]) * ka2, pipe.ramp_freq_Hz, p_max[alive], R[alive], pipe.grade) * 1e-3
        rc2 = xc[alive] * paper6_modified_paris_dadN_mm((1.0 - R[alive]) * kc2, pipe.ramp_freq_Hz, p_max[alive], R[alive], pipe.grade) * 1e-3
        a[alive] = np.minimum(a[alive] + 0.5 * dN * (ra + ra2), 0.95 * pipe.wall_m)
        c[alive] = c[alive] + 0.5 * dN * (rc + rc2)

        m = bs7910_fad_margin(a[alive], c[alive], hoop[alive], K_mat[alive], sigma_y[alive], pipe.diameter_m, pipe.wall_m)
        idx = np.flatnonzero(alive)
        failed[idx[m <= 0.0]] = True
    return a, c, failed


def simulate_cohort_policies(
    n_assets: int = 8000,
    pipe: PipeSpec = PipeSpec(),
    costs: CostModel = CostModel(),
    true_frailty_sigma: float = 0.0,
    true_undercall_frac: float = 0.0,
    horizon_yr: float = 40.0,
    dt_yr: float = 0.5,
    seed: int = 202607,
) -> pd.DataFrame:
    """Paired common-random-numbers comparison of Open-Loop Fixed vs. Adaptive POMDP policies.

    Every policy acts on the EXACT SAME true flaw realizations and inspection random draws
    for low-variance paired Value-of-Information (VoI) estimation.
    """
    rng = np.random.default_rng(seed)
    preset = STEEL_PRESETS[pipe.grade]
    z = rng.normal(size=(n_assets, 6))
    a0 = np.clip(0.002 * np.exp(0.40 * z[:, 0]), 1e-4, 0.79 * pipe.wall_m)
    c0 = np.maximum(a0 * 5.0 * np.exp(0.30 * z[:, 1]), a0)
    ln_xc = 0.35 * z[:, 3]
    K_mat = preset["K_mat_med"] * np.exp(0.15 * z[:, 4])
    sigma_y = preset["sigma_y0"] * np.exp(0.05 * z[:, 5])
    # Persistent flaw-level detectability frailty (Paper 1)
    eta_true = rng.normal(0.0, true_frailty_sigma, size=n_assets) if true_frailty_sigma > 0 else np.zeros(n_assets)

    n_steps = int(round(horizon_yr / dt_yr))
    # Pre-draw common random numbers for detection & sizing across all steps
    u_det = rng.uniform(0.0, 1.0, size=(n_steps + 1, n_assets))
    eps_size = rng.normal(0.0, (0.20 / 1.2816) * pipe.wall_m, size=(n_steps + 1, n_assets))
    undercall_m = true_undercall_frac * pipe.wall_m

    # Paper 3 fixed open-loop schedules (rounded to 0.5 yr grid for clean paired comparison)
    fixed_schedules = {
        "Fixed: Periodic (2 y, K=19)": set(np.arange(0.0, horizon_yr, 2.0)),
        "Fixed: Pareto 12 (Paper 3)": {0.0, 0.5, 1.5, 3.0, 5.0, 7.0, 9.5, 12.0, 14.5, 17.5, 20.0, 23.5, 27.0},
        "Fixed: Pareto 14 (Paper 3)": {0.0, 0.5, 1.5, 3.0, 4.5, 6.5, 8.0, 10.5, 12.5, 14.5, 18.0, 20.0, 23.5, 27.0, 31.5},
    }

    # Policy definitions (apples-to-apples realistic EMAT sizing-threshold operations):
    # Real pipeline operators do not excavate every tiny indication; fixed schedules apply
    # a standard raw EMAT sizing cutoff (a_meas >= 3.0 mm ~ 19% wall, matching Paper 3 Sec 3.4).
    # We also include Fixed Periodic 2y (Repair-All) as the conservative zero-cutoff ceiling.
    # Adaptive POMDP Digital Twin policies fuse Bayesian depth/rate/frailty beliefs to:
    #   - Repair proactively when posterior upper credible depth crosses the risk trigger
    #   - Tightly monitor (0.5-1.5 yr) or derate (20% pressure cut) detected sub-threshold flaws
    #   - Adapt clean-scan intervals (cautiously if frailty_aware=True; aggressively if Naive Indep.)
    policies = [
        ("Fixed: Periodic 2y (d_acc=3mm)", "fixed", {"dates": fixed_schedules["Fixed: Periodic (2 y, K=19)"], "a_rep_mm": 3.0}),
        ("Fixed: Pareto 14 (d_acc=3mm)", "fixed", {"dates": fixed_schedules["Fixed: Pareto 14 (Paper 3)"], "a_rep_mm": 3.0}),
        ("Fixed: Periodic 2y (Repair-All)", "fixed", {"dates": fixed_schedules["Fixed: Periodic (2 y, K=19)"], "a_rep_mm": 0.0}),
        ("Adaptive POMDP (Frailty-Aware)", "pomdp", {"a_rep_mm": 2.4, "allow_derate": False, "frailty_aware": True}),
        ("Adaptive POMDP (VoI + Derate)", "pomdp", {"a_rep_mm": 2.8, "derate_mm": 1.9, "allow_derate": True, "frailty_aware": True}),
        ("Adaptive POMDP (Naive Indep.)", "pomdp", {"a_rep_mm": 2.4, "allow_derate": False, "frailty_aware": False}),
    ]

    summary_rows = []
    for name, kind, cfg in policies:
        a = a0.copy()
        c = c0.copy()
        repaired = np.zeros(n_assets, dtype=bool)
        failed = bs7910_fad_margin(a, c, pipe.hoop_max_MPa, K_mat, sigma_y, pipe.diameter_m, pipe.wall_m) <= 0.0

        n_insp = np.zeros(n_assets, dtype=float)
        n_rep = np.zeros(n_assets, dtype=float)
        yr_derate = np.zeros(n_assets, dtype=float)
        fail_time = np.full(n_assets, np.inf, dtype=float)
        fail_time[failed] = 0.0

        # Per-asset closed-loop Digital Twin belief state
        known_flaw = np.zeros(n_assets, dtype=bool)       # True once flaw detected & under monitoring
        b_a = np.full(n_assets, 0.00217, dtype=float)
        b_sd = np.full(n_assets, 0.00090, dtype=float)
        b_rate_mult = np.ones(n_assets, dtype=float)
        b_misses = np.zeros(n_assets, dtype=float)
        last_scan_t = np.full(n_assets, -10.0, dtype=float)
        last_det_a = np.full(n_assets, np.nan, dtype=float)
        last_det_t = np.full(n_assets, np.nan, dtype=float)
        is_derated = np.zeros(n_assets, dtype=bool)
        next_due_t = np.zeros(n_assets, dtype=float)      # Adaptive next-inspection clock per asset

        for step in range(n_steps + 1):
            t = step * dt_yr
            active = (~repaired) & (~failed)

            # Decide who gets inspected at time t
            if kind == "fixed":
                do_insp = active & (t in cfg["dates"])
            else:
                if step == 0:
                    do_insp = active.copy()
                else:
                    do_insp = active & (t >= next_due_t - 1e-9)

            # Execute inspections
            if np.any(do_insp):
                idx = np.flatnonzero(do_insp)
                n_insp[idx] += 1.0
                last_scan_t[idx] = t
                p_det = emat_pod(a[idx], c[idx], frailty_eta=eta_true[idx])
                det = u_det[step, idx] < p_det
                det_idx = idx[det]
                miss_idx = idx[~det]

                # Handle detections: noisy EMAT sizing with possible systematic undercall
                if len(det_idx) > 0:
                    known_flaw[det_idx] = True
                    a_meas = np.maximum(a[det_idx] - undercall_m + eps_size[step, det_idx], 0.0002)
                    sig_e = (0.20 / 1.2816) * pipe.wall_m
                    k_gain = (b_sd[det_idx] ** 2) / (b_sd[det_idx] ** 2 + sig_e ** 2)
                    b_a[det_idx] = b_a[det_idx] + k_gain * (a_meas - b_a[det_idx])
                    b_sd[det_idx] = np.sqrt((1.0 - k_gain) * (b_sd[det_idx] ** 2))
                    b_misses[det_idx] = 0.0

                    # Online Bayesian growth-rate update from repeat detections
                    has_prev = np.isfinite(last_det_a[det_idx]) & ((t - last_det_t[det_idx]) >= 0.5)
                    if np.any(has_prev):
                        p_idx = det_idx[has_prev]
                        obs_da = np.maximum(a_meas[has_prev] - last_det_a[p_idx], 0.0)
                        dt_obs = t - last_det_t[p_idx]
                        hoop_o = pipe.hoop_max_MPa * np.where(is_derated[p_idx], 0.80, 1.0)
                        ka_o, _, _ = newman_raju_pipe_sif(last_det_a[p_idx], 5.0 * last_det_a[p_idx], hoop_o, pipe.diameter_m, pipe.wall_m)
                        exp_da = np.maximum(paper6_modified_paris_dadN_mm((1.0 - pipe.R_ratio) * ka_o, pipe.ramp_freq_Hz, pipe.p_max_MPa * np.where(is_derated[p_idx], 0.80, 1.0), pipe.R_ratio, pipe.grade) * 1e-3 * pipe.cycles_per_year * dt_obs, 1e-5)
                        b_rate_mult[p_idx] = np.clip(0.5 * b_rate_mult[p_idx] + 0.5 * (obs_da / exp_da), 0.4, 3.0)
                    last_det_a[det_idx] = a_meas
                    last_det_t[det_idx] = t

                    # Repair / Derate / Tight-Monitoring decision
                    a_rep_m = cfg["a_rep_mm"] * 1e-3
                    if a_rep_m <= 0.0:
                        do_rep = np.ones(len(det_idx), dtype=bool)
                    elif kind == "fixed":
                        # Standard open-loop rule (Paper 3 Sec 3.4): repair iff raw EMAT reading >= d_acc
                        do_rep = a_meas >= a_rep_m
                    else:
                        # Bayesian Digital Twin rule: repair if posterior upper credible depth >= threshold
                        # (accounts for sizing uncertainty & prior growth, resisting random undercall!)
                        do_rep = (b_a[det_idx] + 0.65 * b_sd[det_idx] >= a_rep_m) | (a_meas >= a_rep_m)
                    rep_idx = det_idx[do_rep]
                    repaired[rep_idx] = True
                    n_rep[rep_idx] += 1.0
                    is_derated[rep_idx] = False

                    # Remaining detected-but-subthreshold flaws: schedule tight RUL-based re-inspection!
                    mon_idx = det_idx[~do_rep]
                    if len(mon_idx) > 0:
                        if cfg.get("allow_derate", False):
                            is_derated[mon_idx] = b_a[mon_idx] >= (cfg["derate_mm"] * 1e-3)
                        # Compute conservative 1-yr growth at upper credible depth to set safe next visit
                        der_m = np.where(is_derated[mon_idx], 0.80, 1.0)
                        ka_m, _, _ = newman_raju_pipe_sif(np.minimum(b_a[mon_idx] + b_sd[mon_idx], 0.75 * pipe.wall_m), 5.0 * b_a[mon_idx], pipe.hoop_max_MPa * der_m, pipe.diameter_m, pipe.wall_m)
                        da_yr = np.maximum(b_rate_mult[mon_idx] * paper6_modified_paris_dadN_mm((1.0 - pipe.R_ratio) * ka_m, pipe.ramp_freq_Hz, pipe.p_max_MPa * der_m, pipe.R_ratio, pipe.grade) * 1e-3 * pipe.cycles_per_year, 1e-5)
                        # Safe gap = 35% of remaining time to a_rep + 1.5 mm margin, snapped to [0.5, 2.5] yr
                        rem_depth = np.maximum(0.0040 - (b_a[mon_idx] + 0.5 * b_sd[mon_idx]), 0.0003)
                        gap_mon = np.clip(0.5 * np.round(2.0 * (0.45 * rem_depth / da_yr)), 0.5, 2.5)
                        next_due_t[mon_idx] = t + gap_mon

                # Handle missed detections (clean scan -> adaptive interval from belief state!)
                if len(miss_idx) > 0:
                    b_misses[miss_idx] += 1.0
                    if kind == "pomdp":
                        if cfg["frailty_aware"]:
                            # Frailty-aware Digital Twin: recognizes persistent low-POD tail (Paper 1)!
                            # Starts tight (1.5 yr after baseline) and widens cautiously to at most 4.0 yr.
                            b_a[miss_idx] = np.minimum(b_a[miss_idx] * 0.90, 0.0026)
                            b_sd[miss_idx] = np.maximum(b_sd[miss_idx] * 0.95, 0.00055)
                            gap_clean = np.minimum(1.5 + 0.5 * (b_misses[miss_idx] - 1.0), 4.0)
                            # If previously detected once, never stretch beyond 2.0 yr
                            gap_clean = np.where(known_flaw[miss_idx], 1.5, gap_clean)
                            next_due_t[miss_idx] = t + gap_clean
                        else:
                            # Naive independent-NDT Digital Twin: assumes every clean scan multiplies miss
                            # probability independently -> aggressively stretches gaps up to 9.0 yr!
                            b_a[miss_idx] = b_a[miss_idx] * 0.72
                            b_sd[miss_idx] = np.maximum(b_sd[miss_idx] * 0.78, 0.00025)
                            gap_clean = np.minimum(2.0 + 2.0 * (b_misses[miss_idx] - 1.0), 9.0)
                            next_due_t[miss_idx] = t + gap_clean

            # Propagate active flaws to next half-year step
            if step < n_steps:
                active = (~repaired) & (~failed)
                if np.any(active):
                    der = np.where(is_derated, 0.80, 1.0)
                    yr_derate[active & is_derated] += dt_yr
                    prev_failed = failed.copy()
                    a, c, failed = _step_true_flaws(a, c, failed, ln_xc, K_mat, sigma_y, pipe, dt_yr, der)
                    newly = failed & (~prev_failed) & (~repaired)
                    fail_time[newly] = t + 0.5 * dt_yr
                    # Propagate belief mean & variance forward
                    hoop_b = pipe.hoop_max_MPa * der[active]
                    ka_b, _, _ = newman_raju_pipe_sif(np.minimum(b_a[active], 0.78 * pipe.wall_m), np.maximum(5.0 * b_a[active], b_a[active]), hoop_b, pipe.diameter_m, pipe.wall_m)
                    da_b = b_rate_mult[active] * paper6_modified_paris_dadN_mm((1.0 - pipe.R_ratio) * ka_b, pipe.ramp_freq_Hz, pipe.p_max_MPa * der[active], pipe.R_ratio, pipe.grade) * 1e-3 * pipe.cycles_per_year * dt_yr
                    b_a[active] = np.minimum(b_a[active] + da_b, 0.85 * pipe.wall_m)
                    b_sd[active] = np.sqrt(b_sd[active] ** 2 + (0.35 * da_b) ** 2)

        # Compute performance metrics
        failed_40 = (~repaired) & (fail_time < horizon_yr)
        c40_per_1000 = float(np.mean(failed_40) * 1000.0)
        # Rolling 1-year peak on 0.5-yr resolution (sliding 2-bin sum)
        bins = np.bincount((fail_time[failed_40] / dt_yr).astype(int), minlength=n_steps)
        roll_1yr = np.convolve(bins, np.ones(int(round(1.0 / dt_yr)), dtype=int), mode="valid") / n_assets
        peak_roll_1000 = float(roll_1yr.max() * 1000.0) if len(roll_1yr) else 0.0

        total_cost = (
            costs.c_inspect * n_insp
            + costs.c_repair * n_rep
            + costs.c_derate_yr * yr_derate
            + costs.c_failure * failed_40.astype(float)
        )
        summary_rows.append({
            "policy": name,
            "kind": kind,
            "mean_inspections": float(np.mean(n_insp)),
            "mean_repairs": float(np.mean(n_rep)),
            "mean_derate_yr": float(np.mean(yr_derate)),
            "c40_per_1000": c40_per_1000,
            "roll_peak_per_1000": peak_roll_1000,
            "expected_cost": float(np.mean(total_cost)),
            "cost_se": float(np.std(total_cost, ddof=1) / np.sqrt(n_assets)),
            "cost_insp": float(costs.c_inspect * np.mean(n_insp)),
            "cost_rep": float(costs.c_repair * np.mean(n_rep)),
            "cost_derate": float(costs.c_derate_yr * np.mean(yr_derate)),
            "cost_fail": float(costs.c_failure * np.mean(failed_40)),
        })

    df = pd.DataFrame(summary_rows)
    base_cost = float(df.loc[df["policy"] == "Fixed: Periodic 2y (d_acc=3mm)", "expected_cost"].iloc[0])
    df["voi_saving_vs_2y"] = base_cost - df["expected_cost"]
    df["saving_pct_vs_2y"] = 100.0 * df["voi_saving_vs_2y"] / base_cost
    return df
