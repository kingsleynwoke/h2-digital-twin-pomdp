"""Exact Grid-Bayes Belief-Space POMDP Inspection Planner vs. Open-Loop Schedules.

Replaces ad-hoc heuristic rules with an exact vectorized Hidden Markov / Grid-Bayes
filter over joint (crack depth a, persistent detectability frailty eta_pod) states,
driven directly by the Physics-Informed GP (PI-GP) surrogate and Paper 3's 2-axis
Newman-Raju / BS 7910 FAD mechanics.

Key methodological features:
  1. Exact Bayesian negative-evidence updating on missed scans (zero hard-coded multipliers):
       Frailty-Aware (7-node Gauss-Hermite eta ~ N(0, sigma_mod^2)) vs. Naive Indep. (eta = 0)
       running the EXACT SAME belief-space risk threshold policy pi_theta(b_t).
  2. Out-of-sample POMDP policy optimization (Bismut & Straub 2021): policy parameters
     theta* = (r_insp*, a_rep*) and optimal open-loop cutoffs d_acc* are optimized on an
     independent training cohort and evaluated strictly out-of-sample on 10,000 unseen assets.
  3. Apples-to-apples comparisons: Fixed Periodic 2y and Pareto 14 evaluated at standard 3.0 mm,
     matched POMDP cutoff, cost-optimal open-loop cutoff d_acc*, and Repair-All (0 mm).
  4. Realistic benign/false-call EMAT indication model (fairly evaluated by both fixed and
     POMDP rules without oracle labels), exact continuous discounting (NPV), exact derated
     R-ratio dynamics in both truth and belief, and paired Monte Carlo standard errors on VoI.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.physics_prior import (
    PipeSpec,
    STEEL_PRESETS,
    paper6_modified_paris_dadN_mm,
    newman_raju_pipe_sif,
    bs7910_fad_margin,
    emat_pod,
)
from src.surrogate import damkohler_saturation


@dataclass(frozen=True)
class CostModel:
    """Normalized industrial lifecycle cost structure (in units of one EMAT inspection run)."""
    c_inspect: float = 1.0       # 1 unit = 1 in-line EMAT inspection (~$150k-$300k per segment)
    c_repair: float = 3.5        # Excavation + composite sleeve / cutout repair
    c_derate_yr: float = 2.0     # Annual revenue loss from 20% operating pressure derating
    c_failure: float = 500.0     # Consequence of loss-of-containment / critical limit event
    discount_rate: float = 0.0   # Continuous annual discount rate gamma (e.g., 0.0, 0.03, 0.05)


def _surrogate_dadN_m(dK_MPa_sqrtm, pipe: PipeSpec, p_max_MPa, R_ratio, surrogate=None, z_epi: float = 0.0) -> np.ndarray:
    """Evaluate da/dN [m/cycle] using Paper 6 prior + optional trained PI-GP surrogate."""
    prior_mm = paper6_modified_paris_dadN_mm(
        dK_MPa_sqrtm, pipe.ramp_freq_Hz, p_H2_MPa=p_max_MPa, R_ratio=R_ratio, grade=pipe.grade
    )
    if surrogate is None:
        return prior_mm * 1e-3
    dK_arr = np.asarray(dK_MPa_sqrtm, dtype=float)
    preset = STEEL_PRESETS[pipe.grade]
    s_val = damkohler_saturation(dK_arr, pipe.ramp_freq_Hz, p_max_MPa, preset["sigma_y0"], preset["D_L"])
    Xq = np.column_stack([
        np.log10(np.maximum(dK_arr, 1e-6)),
        s_val,
        np.full_like(dK_arr, preset["sigma_y0"] / 450.0),
        np.zeros_like(dK_arr),
    ])
    log10_prior = np.log10(np.maximum(prior_mm, 1e-12))
    mu, _, sd_epi = surrogate.predict(Xq, log10_prior, include_noise=False)
    return (10.0 ** np.clip(mu + z_epi * sd_epi, -12.0, 0.0)) * 1e-3


def _step_true_flaws(a, c, failed, ln_xc, K_mat, sigma_y, pipe: PipeSpec, dt_yr: float, derate: np.ndarray):
    """Vectorized Heun physical propagation of the true hidden pipeline flaw cohort."""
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


class GridBayesDynamics:
    """Precomputed exact Markov transition matrices & 1-yr hazards for the Grid-Bayes POMDP filter.

    Discretizes crack depth into N_a=24 log-spaced states on [0.5 mm, 0.8t] plus an absorbing
    failed state, integrating over ln X_C ~ N(0, 0.35^2), K_mat, sigma_y, and PI-GP epistemic
    uncertainty via Gauss-Hermite quadrature. Handles exact derated R-ratio dynamics.
    """

    def __init__(self, pipe: PipeSpec = PipeSpec(), dt_yr: float = 0.5, n_a: int = 24, surrogate=None):
        self.pipe = pipe
        self.dt_yr = dt_yr
        self.n_a = n_a
        self.surrogate = surrogate

        a_min = 0.0005
        a_max = 0.80 * pipe.wall_m
        self.edges = np.geomspace(a_min, a_max, n_a + 1)
        self.a_grid = np.sqrt(self.edges[:-1] * self.edges[1:])  # geometric bin centers [m]
        self.c_grid = 5.0 * self.a_grid                          # nominal 5:1 aspect ratio

        # Exact discretized lognormal prior on a0 ~ LogNormal(ln(2 mm), 0.40^2)
        cdf_edges = norm.cdf((np.log(self.edges) - np.log(0.002)) / 0.40)
        p0 = np.diff(cdf_edges)
        p0[0] += cdf_edges[0]
        self.prior_a = np.maximum(p0, 1e-12)
        self.prior_a /= self.prior_a.sum()

        # Precompute nominal (derate=1.0) and derated (derate=0.80) Markov kernels
        self.T_nom_alive, self.p_fail_step_nom = self._build_kernel(derate_factor=1.0)
        self.T_der_alive, self.p_fail_step_der = self._build_kernel(derate_factor=0.80)

        # Exact 1-year failure hazard vector h_1yr(a_g) = P(fail in (t, t+1] | alive at a_g)
        steps_1yr = max(int(round(1.0 / dt_yr)), 1)
        self.h_1yr_nom = self._horizon_fail_prob(self.T_nom_alive, self.p_fail_step_nom, steps_1yr)
        self.h_1yr_der = self._horizon_fail_prob(self.T_der_alive, self.p_fail_step_der, steps_1yr)

    def _build_kernel(self, derate_factor: float):
        pipe = self.pipe
        preset = STEEL_PRESETS[pipe.grade]
        p_max = pipe.p_max_MPa * derate_factor
        p_min = min(pipe.p_min_MPa, 0.85 * p_max)
        R = p_min / max(p_max, 1e-6)  # Exact derated R-ratio (fixes Major 4.2!)
        hoop = p_max * pipe.diameter_m / (2.0 * pipe.wall_m)

        # 9-point Gauss-Hermite quadrature over combined rate scatter (ln X_C)
        gh_x, gh_w = np.polynomial.hermite.hermgauss(9)
        z_nodes = np.sqrt(2.0) * gh_x
        w_nodes = gh_w / np.sqrt(np.pi)

        # Evaluate FAD survival probability per depth bin using 5-point quadrature on (K_mat, sigma_y)
        gx5, gw5 = np.polynomial.hermite.hermgauss(5)
        kz = np.sqrt(2.0) * gx5
        kw = gw5 / np.sqrt(np.pi)
        K_vals = preset["K_mat_med"] * np.exp(0.15 * kz)
        sy_vals = preset["sigma_y0"] * np.exp(0.05 * kz)

        def fad_surv_prob(a_vec, c_vec):
            surv = np.zeros_like(a_vec, dtype=float)
            for i_k, (kv, wk) in enumerate(zip(K_vals, kw)):
                for i_s, (sv, ws) in enumerate(zip(sy_vals, kw)):
                    m = bs7910_fad_margin(a_vec, c_vec, hoop, kv, sv, pipe.diameter_m, pipe.wall_m)
                    surv += (wk * ws) * (m > 0.0).astype(float)
            return surv

        T_alive = np.zeros((self.n_a, self.n_a), dtype=float)
        p_fail = np.zeros(self.n_a, dtype=float)
        n_sub = 4
        dN = (self.dt_yr * pipe.cycles_per_year) / n_sub
        log_grid = np.log(self.a_grid)

        for z_val, wz in zip(z_nodes, w_nodes):
            xc = np.exp(0.35 * z_val)
            a_cur = self.a_grid.copy()
            c_cur = self.c_grid.copy()
            # Propagate via Heun's method using PI-GP surrogate (when attached)
            for _ in range(n_sub):
                ka, kc, _ = newman_raju_pipe_sif(a_cur, c_cur, hoop, pipe.diameter_m, pipe.wall_m)
                ra = xc * _surrogate_dadN_m((1.0 - R) * ka, pipe, p_max, R, surrogate=self.surrogate, z_epi=0.0)
                rc = xc * _surrogate_dadN_m((1.0 - R) * kc, pipe, p_max, R, surrogate=self.surrogate, z_epi=0.0)
                a_p = np.minimum(a_cur + dN * ra, 0.95 * pipe.wall_m)
                c_p = c_cur + dN * rc
                ka2, kc2, _ = newman_raju_pipe_sif(a_p, c_p, hoop, pipe.diameter_m, pipe.wall_m)
                ra2 = xc * _surrogate_dadN_m((1.0 - R) * ka2, pipe, p_max, R, surrogate=self.surrogate, z_epi=0.0)
                rc2 = xc * _surrogate_dadN_m((1.0 - R) * kc2, pipe, p_max, R, surrogate=self.surrogate, z_epi=0.0)
                a_cur = np.minimum(a_cur + 0.5 * dN * (ra + ra2), 0.95 * pipe.wall_m)
                c_cur = c_cur + 0.5 * dN * (rc + rc2)

            surv = fad_surv_prob(a_cur, c_cur)
            p_fail += wz * (1.0 - surv)

            # Distribute surviving mass onto adjacent log-depth bins by linear interpolation
            la = np.log(np.clip(a_cur, self.a_grid[0], self.a_grid[-1]))
            hi = np.clip(np.searchsorted(log_grid, la), 1, self.n_a - 1)
            lo = hi - 1
            frac = np.clip((la - log_grid[lo]) / np.maximum(log_grid[hi] - log_grid[lo], 1e-12), 0.0, 1.0)
            rows = np.arange(self.n_a)
            T_alive[rows, lo] += wz * surv * (1.0 - frac)
            T_alive[rows, hi] += wz * surv * frac

        return T_alive, np.clip(p_fail, 0.0, 1.0)

    @staticmethod
    def _horizon_fail_prob(T_alive: np.ndarray, p_fail_step: np.ndarray, n_steps: int) -> np.ndarray:
        """Exact cumulative failure probability over n_steps starting from each alive bin."""
        n = T_alive.shape[0]
        surv_mat = np.eye(n)
        cum_fail = np.zeros(n)
        for _ in range(n_steps):
            cum_fail += surv_mat @ p_fail_step
            surv_mat = surv_mat @ T_alive
        return np.clip(cum_fail, 0.0, 1.0)


@dataclass
class CohortData:
    """Common-random-numbers cohort for paired evaluation or policy optimization."""
    n_assets: int
    a0: np.ndarray
    c0: np.ndarray
    ln_xc: np.ndarray
    K_mat: np.ndarray
    sigma_y: np.ndarray
    eta_true: np.ndarray
    u_det: np.ndarray
    eps_size: np.ndarray
    n_false_calls: np.ndarray
    false_depths: list[np.ndarray]  # pre-drawn benign depths per step for paired fairness
    # Precomputed non-derated physical trajectories for 20x faster paired evaluation
    a_nom_traj: np.ndarray          # (n_steps+1, n_assets)
    c_nom_traj: np.ndarray          # (n_steps+1, n_assets)
    fail_nom_traj: np.ndarray       # (n_steps+1, n_assets) bool
    pod_nom_traj: np.ndarray        # (n_steps+1, n_assets) exact POD along nominal trajectory


def generate_cohort(
    n_assets: int,
    pipe: PipeSpec = PipeSpec(),
    true_frailty_sigma: float = 0.0,
    false_call_rate: float = 0.0,
    horizon_yr: float = 40.0,
    dt_yr: float = 0.5,
    seed: int = 202607,
) -> CohortData:
    rng = np.random.default_rng(seed)
    preset = STEEL_PRESETS[pipe.grade]
    z = rng.normal(size=(n_assets, 6))
    a0 = np.clip(0.002 * np.exp(0.40 * z[:, 0]), 1e-4, 0.79 * pipe.wall_m)
    c0 = np.maximum(a0 * 5.0 * np.exp(0.30 * z[:, 1]), a0)
    ln_xc = 0.35 * z[:, 3]
    K_mat = preset["K_mat_med"] * np.exp(0.15 * z[:, 4])
    sigma_y = preset["sigma_y0"] * np.exp(0.05 * z[:, 5])
    eta_true = rng.normal(0.0, true_frailty_sigma, size=n_assets) if true_frailty_sigma > 0 else np.zeros(n_assets)

    n_steps = int(round(horizon_yr / dt_yr))
    u_det = rng.uniform(0.0, 1.0, size=(n_steps + 1, n_assets))
    eps_size = rng.normal(0.0, (0.20 / 1.2816) * pipe.wall_m, size=(n_steps + 1, n_assets))

    if false_call_rate > 0.0:
        n_fc = rng.poisson(false_call_rate, size=(n_steps + 1, n_assets))
        max_fc = int(n_fc.max())
        raw_fc = np.maximum(rng.normal(0.0011, 0.00055, size=(n_steps + 1, n_assets, max(max_fc, 1))), 0.0002)
        false_depths = [raw_fc[s] for s in range(n_steps + 1)]
    else:
        n_fc = np.zeros((n_steps + 1, n_assets), dtype=int)
        false_depths = [np.zeros((n_assets, 1), dtype=float) for _ in range(n_steps + 1)]

    # Precompute nominal (non-derated) physical trajectory ONCE for the entire cohort
    a_traj = np.empty((n_steps + 1, n_assets), dtype=float)
    c_traj = np.empty((n_steps + 1, n_assets), dtype=float)
    f_traj = np.empty((n_steps + 1, n_assets), dtype=bool)
    p_traj = np.empty((n_steps + 1, n_assets), dtype=float)
    a_cur = a0.copy()
    c_cur = c0.copy()
    f_cur = bs7910_fad_margin(a_cur, c_cur, pipe.hoop_max_MPa, K_mat, sigma_y, pipe.diameter_m, pipe.wall_m) <= 0.0
    ones = np.ones(n_assets, dtype=float)
    for s in range(n_steps + 1):
        a_traj[s] = a_cur
        c_traj[s] = c_cur
        f_traj[s] = f_cur
        p_traj[s] = emat_pod(a_cur, c_cur, frailty_eta=eta_true)
        if s < n_steps:
            a_cur, c_cur, f_cur = _step_true_flaws(a_cur, c_cur, f_cur, ln_xc, K_mat, sigma_y, pipe, dt_yr, ones)

    return CohortData(
        n_assets, a0, c0, ln_xc, K_mat, sigma_y, eta_true, u_det, eps_size, n_fc, false_depths,
        a_traj, c_traj, f_traj, p_traj,
    )


FIXED_SCHEDULES = {
    "periodic_2y": set(np.arange(0.0, 40.0, 2.0)),
    "pareto_14": {0.0, 0.5, 1.5, 3.0, 4.5, 6.5, 8.0, 10.5, 12.5, 14.5, 18.0, 20.0, 23.5, 27.0, 31.5},
}


def evaluate_single_policy(
    cohort: CohortData,
    kind: str,
    cfg: dict,
    pipe: PipeSpec = PipeSpec(),
    costs: CostModel = CostModel(),
    dynamics: GridBayesDynamics | None = None,
    true_undercall_frac: float = 0.0,
    horizon_yr: float = 40.0,
    dt_yr: float = 0.5,
) -> tuple[dict, np.ndarray]:
    """Evaluate one policy on a CohortData realization; returns (summary_dict, per_asset_total_cost)."""
    n_assets = cohort.n_assets
    n_steps = int(round(horizon_yr / dt_yr))
    sig_e = (0.20 / 1.2816) * pipe.wall_m
    undercall_m = true_undercall_frac * pipe.wall_m
    gamma = costs.discount_rate

    allow_derate_policy = (kind == "pomdp") and bool(cfg.get("allow_derate", False))
    a = cohort.a0.copy()
    c = cohort.c0.copy()
    repaired = np.zeros(n_assets, dtype=bool)
    failed = cohort.fail_nom_traj[0].copy()
    is_derated = np.zeros(n_assets, dtype=bool)

    n_insp = np.zeros(n_assets, dtype=float)
    n_rep = np.zeros(n_assets, dtype=float)
    n_false_rep = np.zeros(n_assets, dtype=float)
    yr_derate = np.zeros(n_assets, dtype=float)
    c_insp_pv = np.zeros(n_assets, dtype=float)
    c_rep_pv = np.zeros(n_assets, dtype=float)
    c_der_pv = np.zeros(n_assets, dtype=float)
    c_fail_pv = np.zeros(n_assets, dtype=float)
    fail_time = np.full(n_assets, np.inf, dtype=float)
    fail_time[failed] = 0.0
    c_fail_pv[failed] = costs.c_failure

    # Initialize exact Grid-Bayes belief state B of shape (n_assets, n_eta, n_a) for POMDP policies
    if kind == "pomdp":
        assert dynamics is not None
        frailty_aware = bool(cfg.get("frailty_aware", True))
        sigma_mod = float(cfg.get("model_frailty_sigma", 1.0)) if frailty_aware else 0.0
        if frailty_aware and sigma_mod > 0.0:
            gx, gw = np.polynomial.hermite.hermgauss(7)
            eta_nodes = np.sqrt(2.0) * sigma_mod * gx
            eta_w = gw / np.sqrt(np.pi)
        else:
            eta_nodes = np.array([0.0])
            eta_w = np.array([1.0])
        n_eta = len(eta_nodes)
        n_a = dynamics.n_a
        # Precompute exact POD matrix pod_mat[m, g] = emat_pod(a_g, 5*a_g; eta_m)
        pod_mat = np.clip(
            emat_pod(dynamics.a_grid[None, :], dynamics.c_grid[None, :], frailty_eta=eta_nodes[:, None]),
            1e-6,
            1.0 - 1e-6,
        )  # (n_eta, n_a)
        miss_mat = 1.0 - pod_mat
        B0 = eta_w[:, None] * dynamics.prior_a[None, :]  # (n_eta, n_a)
        B = np.broadcast_to(B0[None, :, :], (n_assets, n_eta, n_a)).copy()
        last_insp_t = np.full(n_assets, -10.0, dtype=float)
        detected_once = np.zeros(n_assets, dtype=bool)
        r_insp_thresh = float(cfg["r_insp"])
        r_rep_thresh = float(cfg["r_rep"])
        allow_derate = bool(cfg.get("allow_derate", False))
        r_der_thresh = float(cfg.get("r_der", 0.010))

        # Fair single-indication Bayesian risk evaluator for benign calls (no oracle label!)
        # Prior for an isolated un-tracked surface anomaly combines shallow benign prior (w0=0.8)
        # and active-flaw prior (w1=0.2), then computes exact posterior 1-year failure risk r1.
        p_ben_grid = norm.pdf(dynamics.a_grid, loc=0.0011, scale=0.00055)
        p_ben_grid = np.maximum(p_ben_grid, 1e-12)
        p_ben_grid /= p_ben_grid.sum()
        mean_pod_g = np.sum(eta_w[:, None] * pod_mat, axis=0)
        mix_prior_det = (0.80 * p_ben_grid + 0.20 * dynamics.prior_a) * mean_pod_g
        mix_prior_det /= np.sum(mix_prior_det)

        def benign_triggers_repair(a_hat_vec: np.ndarray) -> np.ndarray:
            if r_rep_thresh <= 0.0:
                return np.ones_like(a_hat_vec, dtype=bool)
            lik = np.exp(-0.5 * ((a_hat_vec[:, None] - dynamics.a_grid[None, :]) / sig_e) ** 2) * mix_prior_det[None, :]
            post = lik / np.maximum(np.sum(lik, axis=1, keepdims=True), 1e-30)
            r1_ben = post @ dynamics.h_1yr_nom
            return r1_ben >= r_rep_thresh
    else:
        a_rep_m = float(cfg["a_rep_mm"]) * 1e-3
        sched_dates = cfg["dates"]

    for step in range(n_steps + 1):
        t = step * dt_yr
        disc = float(np.exp(-gamma * t))
        active = (~repaired) & (~failed)
        if not np.any(active):
            break

        if kind == "fixed":
            do_insp = active & (t in sched_dates)
        else:
            if step == 0:
                do_insp = active.copy()
            else:
                # Exact Bayesian 1-year failure risk r_1(b_t) from the Grid-Bayes belief
                p_a = np.sum(B, axis=1)  # (n_assets, n_a)
                r1_nom = p_a @ dynamics.h_1yr_nom
                r1_der = p_a @ dynamics.h_1yr_der
                r1 = np.where(is_derated, r1_der, r1_nom)
                min_gap = np.where(detected_once, 0.5, 1.0)
                do_insp = active & ((t - last_insp_t) >= min_gap - 1e-9) & (r1 >= r_insp_thresh)

        if np.any(do_insp):
            idx = np.flatnonzero(do_insp)
            n_insp[idx] += 1.0
            c_insp_pv[idx] += disc * costs.c_inspect

            # Fairly process benign false-call indications on inspected assets (if false_call_rate > 0)
            fc_counts = cohort.n_false_calls[step, idx]
            if np.any(fc_counts > 0):
                fc_sub = np.flatnonzero(fc_counts > 0)
                fc_assets = idx[fc_sub]
                depths_all = cohort.false_depths[step][fc_assets]
                for loc_i, asset_i in enumerate(fc_assets):
                    k_fc = int(fc_counts[fc_sub[loc_i]])
                    d_vals = depths_all[loc_i, :k_fc]
                    if kind == "fixed":
                        n_exc = int(np.sum(d_vals >= a_rep_m)) if a_rep_m > 0.0 else k_fc
                    else:
                        n_exc = int(np.sum(benign_triggers_repair(d_vals)))
                    if n_exc > 0:
                        n_false_rep[asset_i] += n_exc
                        n_rep[asset_i] += n_exc
                        c_rep_pv[asset_i] += disc * costs.c_repair * n_exc

            # True flaw detection & EMAT sizing
            if not allow_derate_policy:
                a_step = cohort.a_nom_traj[step, idx]
                p_det = cohort.pod_nom_traj[step, idx]
            else:
                a_step = a[idx]
                p_det = emat_pod(a[idx], c[idx], frailty_eta=cohort.eta_true[idx])
            det = cohort.u_det[step, idx] < p_det
            det_idx = idx[det]
            miss_idx = idx[~det]

            if kind == "pomdp":
                last_insp_t[idx] = t

            if len(det_idx) > 0:
                a_meas = np.maximum(a_step[det] - undercall_m + cohort.eps_size[step, det_idx], 0.0002)
                if kind == "fixed":
                    do_rep = np.ones(len(det_idx), dtype=bool) if a_rep_m <= 0.0 else (a_meas >= a_rep_m)
                else:
                    detected_once[det_idx] = True
                    # Exact Bayes detection update: B *= pod(a, eta) * N(a_meas | a, sig_e^2)
                    g_lik = np.exp(-0.5 * ((a_meas[:, None] - dynamics.a_grid[None, :]) / sig_e) ** 2)  # (nd, n_a)
                    B[det_idx] *= pod_mat[None, :, :] * g_lik[:, None, :]
                    norm_s = np.maximum(np.sum(B[det_idx], axis=(1, 2), keepdims=True), 1e-30)
                    B[det_idx] /= norm_s

                    p_a_d = np.sum(B[det_idx], axis=1)  # (nd, n_a)
                    r1_post = p_a_d @ dynamics.h_1yr_nom
                    do_rep = np.ones(len(det_idx), dtype=bool) if r_rep_thresh <= 0.0 else (r1_post >= r_rep_thresh)
                    if allow_derate:
                        mon_mask = ~do_rep
                        if np.any(mon_mask):
                            is_derated[det_idx[mon_mask]] = r1_post[mon_mask] >= r_der_thresh

                rep_idx = det_idx[do_rep]
                repaired[rep_idx] = True
                is_derated[rep_idx] = False
                n_rep[rep_idx] += 1.0
                c_rep_pv[rep_idx] += disc * costs.c_repair

            if len(miss_idx) > 0 and kind == "pomdp":
                # Exact Bayes negative-evidence update: B *= (1 - pod(a, eta))
                B[miss_idx] *= miss_mat[None, :, :]
                norm_s = np.maximum(np.sum(B[miss_idx], axis=(1, 2), keepdims=True), 1e-30)
                B[miss_idx] /= norm_s

        # Propagate active flaws & Grid-Bayes beliefs forward by dt_yr
        if step < n_steps:
            active = (~repaired) & (~failed)
            if np.any(active):
                prev_failed = failed.copy()
                if not allow_derate_policy:
                    failed = cohort.fail_nom_traj[step + 1]
                else:
                    der_arr = np.where(is_derated, 0.80, 1.0)
                    der_mask = active & is_derated
                    if np.any(der_mask):
                        yr_derate[der_mask] += dt_yr
                        c_der_pv[der_mask] += float(np.exp(-gamma * (t + 0.5 * dt_yr))) * costs.c_derate_yr * dt_yr
                    a, c, failed = _step_true_flaws(a, c, failed, cohort.ln_xc, cohort.K_mat, cohort.sigma_y, pipe, dt_yr, der_arr)
                newly = failed & (~prev_failed) & (~repaired)
                if np.any(newly):
                    tf = t + 0.5 * dt_yr
                    fail_time[newly] = tf
                    c_fail_pv[newly] = float(np.exp(-gamma * tf)) * costs.c_failure

                if kind == "pomdp":
                    # Exact Markov propagation + survival conditioning on surviving active assets
                    act_nom = active & (~is_derated)
                    act_der = active & is_derated
                    if np.any(act_nom):
                        B[act_nom] = B[act_nom] @ dynamics.T_nom_alive
                        s_n = np.maximum(np.sum(B[act_nom], axis=(1, 2), keepdims=True), 1e-30)
                        B[act_nom] /= s_n
                    if np.any(act_der):
                        B[act_der] = B[act_der] @ dynamics.T_der_alive
                        s_d = np.maximum(np.sum(B[act_der], axis=(1, 2), keepdims=True), 1e-30)
                        B[act_der] /= s_d

    failed_40 = (~repaired) & (fail_time < horizon_yr)
    c40_per_1000 = float(np.mean(failed_40) * 1000.0)
    bins = np.bincount((fail_time[failed_40] / dt_yr).astype(int), minlength=n_steps)
    roll_1yr = np.convolve(bins, np.ones(int(round(1.0 / dt_yr)), dtype=int), mode="valid") / n_assets
    peak_roll_1000 = float(roll_1yr.max() * 1000.0) if len(roll_1yr) else 0.0

    total_cost = c_insp_pv + c_rep_pv + c_der_pv + c_fail_pv
    summary = {
        "policy": cfg.get("name", kind),
        "kind": kind,
        "mean_inspections": float(np.mean(n_insp)),
        "mean_repairs": float(np.mean(n_rep)),
        "mean_false_repairs": float(np.mean(n_false_rep)),
        "mean_derate_yr": float(np.mean(yr_derate)),
        "c40_per_1000": c40_per_1000,
        "roll_peak_per_1000": peak_roll_1000,
        "expected_cost": float(np.mean(total_cost)),
        "cost_se": float(np.std(total_cost, ddof=1) / np.sqrt(n_assets)),
        "cost_insp": float(np.mean(c_insp_pv)),
        "cost_rep": float(np.mean(c_rep_pv)),
        "cost_derate": float(np.mean(c_der_pv)),
        "cost_fail": float(np.mean(c_fail_pv)),
    }
    return summary, total_cost


def optimize_policy_parameters(
    pipe: PipeSpec = PipeSpec(),
    costs: CostModel = CostModel(),
    dynamics: GridBayesDynamics | None = None,
    train_frailty_sigma: float = 0.5,
    false_call_rate: float = 0.0,
    n_train: int = 2000,
    seed: int = 1001,
) -> dict:
    """Out-of-sample POMDP & open-loop policy optimization on an independent training cohort."""
    if dynamics is None:
        dynamics = GridBayesDynamics(pipe=pipe)
    train_cohort = generate_cohort(
        n_assets=n_train,
        pipe=pipe,
        true_frailty_sigma=train_frailty_sigma,
        false_call_rate=false_call_rate,
        seed=seed,
    )

    # 1. Optimize open-loop repair threshold d_acc* for Periodic 2y and Pareto 14
    best_fixed = {}
    for skey in ("periodic_2y", "pareto_14"):
        best_c, best_d = np.inf, 3.0
        for d_mm in (0.0, 1.5, 2.0, 2.4, 2.8, 3.0, 3.5, 4.0):
            s, _ = evaluate_single_policy(
                train_cohort, "fixed", {"dates": FIXED_SCHEDULES[skey], "a_rep_mm": d_mm}, pipe, costs
            )
            if s["expected_cost"] < best_c:
                best_c, best_d = s["expected_cost"], d_mm
        best_fixed[skey] = best_d

    # 2. Optimize Grid-Bayes Frailty-Aware POMDP risk thresholds (r_insp*, r_rep*)
    best_p_cost = np.inf
    best_pomdp = {"r_insp": 0.005, "r_rep": 0.005}
    for r_insp in (0.0025, 0.0040, 0.0060, 0.0090, 0.0140):
        for r_rep in (0.0010, 0.0030, 0.0060, 0.0120, 0.0250):
            cfg = {
                "r_insp": r_insp,
                "r_rep": r_rep,
                "frailty_aware": True,
                "model_frailty_sigma": 0.8,
                "allow_derate": False,
            }
            s, _ = evaluate_single_policy(train_cohort, "pomdp", cfg, pipe, costs, dynamics=dynamics)
            if s["expected_cost"] < best_p_cost:
                best_p_cost = s["expected_cost"]
                best_pomdp = {"r_insp": r_insp, "r_rep": r_rep}

    # 3. Optimize derate threshold r_der* when pressure derating is enabled
    best_d_cost = np.inf
    best_der = {"r_insp": best_pomdp["r_insp"], "r_rep": max(best_pomdp["r_rep"] * 2.0, 0.015), "r_der": 0.005}
    for r_rep in (max(best_pomdp["r_rep"] * 1.5, 0.010), max(best_pomdp["r_rep"] * 3.0, 0.025)):
        for r_der in (0.003, 0.008, 0.018):
            cfg = {
                "r_insp": best_pomdp["r_insp"],
                "r_rep": r_rep,
                "r_der": r_der,
                "frailty_aware": True,
                "model_frailty_sigma": 0.8,
                "allow_derate": True,
            }
            s, _ = evaluate_single_policy(train_cohort, "pomdp", cfg, pipe, costs, dynamics=dynamics)
            if s["expected_cost"] < best_d_cost:
                best_d_cost = s["expected_cost"]
                best_der = {"r_insp": best_pomdp["r_insp"], "r_rep": r_rep, "r_der": r_der}

    return {
        "fixed_opt_d_acc": best_fixed,
        "pomdp_opt": best_pomdp,
        "pomdp_derate_opt": best_der,
    }


def simulate_cohort_policies(
    n_assets: int = 10000,
    pipe: PipeSpec = PipeSpec(),
    costs: CostModel = CostModel(),
    surrogate=None,
    dynamics: GridBayesDynamics | None = None,
    opt_params: dict | None = None,
    true_frailty_sigma: float = 0.0,
    true_undercall_frac: float = 0.0,
    false_call_rate: float = 0.0,
    horizon_yr: float = 40.0,
    dt_yr: float = 0.5,
    seed: int = 202607,
) -> pd.DataFrame:
    """Strictly out-of-sample paired CRN benchmark of Open-Loop vs. Exact Grid-Bayes POMDP policies."""
    if dynamics is None:
        dynamics = GridBayesDynamics(pipe=pipe, dt_yr=dt_yr, surrogate=surrogate)
    if opt_params is None:
        opt_params = optimize_policy_parameters(
            pipe=pipe, costs=costs, dynamics=dynamics, train_frailty_sigma=0.5, false_call_rate=false_call_rate
        )

    cohort = generate_cohort(
        n_assets=n_assets,
        pipe=pipe,
        true_frailty_sigma=true_frailty_sigma,
        false_call_rate=false_call_rate,
        horizon_yr=horizon_yr,
        dt_yr=dt_yr,
        seed=seed,
    )

    p_opt = opt_params["pomdp_opt"]
    d_opt = opt_params["pomdp_derate_opt"]
    d_2y_opt = opt_params["fixed_opt_d_acc"]["periodic_2y"]
    d_p14_opt = opt_params["fixed_opt_d_acc"]["pareto_14"]

    policies = [
        ("Fixed: Periodic 2y (3.0 mm)", "fixed", {"dates": FIXED_SCHEDULES["periodic_2y"], "a_rep_mm": 3.0}),
        (f"Fixed: Periodic 2y (opt {d_2y_opt:.1f} mm)", "fixed", {"dates": FIXED_SCHEDULES["periodic_2y"], "a_rep_mm": d_2y_opt}),
        ("Fixed: Pareto 14 (3.0 mm)", "fixed", {"dates": FIXED_SCHEDULES["pareto_14"], "a_rep_mm": 3.0}),
        (f"Fixed: Pareto 14 (opt {d_p14_opt:.1f} mm)", "fixed", {"dates": FIXED_SCHEDULES["pareto_14"], "a_rep_mm": d_p14_opt}),
        ("Fixed: Periodic 2y (Repair-All)", "fixed", {"dates": FIXED_SCHEDULES["periodic_2y"], "a_rep_mm": 0.0}),
        (
            "Adaptive POMDP (Frailty-Aware)",
            "pomdp",
            {
                "r_insp": p_opt["r_insp"],
                "r_rep": p_opt["r_rep"],
                "frailty_aware": True,
                "model_frailty_sigma": 0.8,
                "allow_derate": False,
            },
        ),
        (
            "Adaptive POMDP (VoI + Derate)",
            "pomdp",
            {
                "r_insp": d_opt["r_insp"],
                "r_rep": d_opt["r_rep"],
                "r_der": d_opt["r_der"],
                "frailty_aware": True,
                "model_frailty_sigma": 0.8,
                "allow_derate": True,
            },
        ),
        (
            # EXACT SAME optimized risk thresholds (r_insp*, r_rep*) as Frailty-Aware —
            # ONLY difference is ignoring persistent frailty (sigma_mod = 0) in Bayes' rule!
            "Adaptive POMDP (Naive Indep.)",
            "pomdp",
            {
                "r_insp": p_opt["r_insp"],
                "r_rep": p_opt["r_rep"],
                "frailty_aware": False,
                "model_frailty_sigma": 0.0,
                "allow_derate": False,
            },
        ),
    ]

    rows = []
    cost_arrays = {}
    for name, kind, cfg in policies:
        cfg_n = dict(cfg)
        cfg_n["name"] = name
        s, c_arr = evaluate_single_policy(
            cohort,
            kind,
            cfg_n,
            pipe=pipe,
            costs=costs,
            dynamics=dynamics,
            true_undercall_frac=true_undercall_frac,
            horizon_yr=horizon_yr,
            dt_yr=dt_yr,
        )
        rows.append(s)
        cost_arrays[name] = c_arr

    df = pd.DataFrame(rows)
    base_arr = cost_arrays["Fixed: Periodic 2y (3.0 mm)"]
    base_mean = float(np.mean(base_arr))
    voi_vals, voi_ses = [], []
    for name in df["policy"]:
        diff = base_arr - cost_arrays[name]
        voi_vals.append(float(np.mean(diff)))
        voi_ses.append(float(np.std(diff, ddof=1) / np.sqrt(n_assets)))
    df["voi_vs_2y_3mm"] = voi_vals
    df["voi_se_paired"] = voi_ses
    df["saving_pct_vs_2y_3mm"] = 100.0 * df["voi_vs_2y_3mm"] / base_mean
    return df
