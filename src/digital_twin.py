"""Real-Time Bayesian Digital Twin via Sequential Monte Carlo (Particle Filter).

Tracks the joint latent state z_t = (a_t, c_t, ln X_C, eta_pod, z_epi, K_mat, sigma_y)
of an axial surface flaw in a hydrogen transmission pipeline over a 40-year horizon, driven by:
  - Paper 6's Damkohler physics prior + PI-GP residual surrogate (mean + epistemic UQ)
  - Paper 3's 2-axis Newman-Raju/Folias & BS 7910 FAD mechanics (Heun integration)
  - Paper 1's persistent flaw-level detectability frailty eta_pod
  - Exact variance-preserving Liu-West (2001) kernel shrinkage during systematic resampling
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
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


@dataclass
class InspectionReading:
    """Outcome of a single in-line EMAT inspection at time t_yr."""
    t_yr: float
    detected: bool
    a_meas_m: float | None = None
    c_meas_m: float | None = None


@dataclass
class TwinSnapshot:
    """Real-time Digital Twin diagnostic state at time t_yr."""
    t_yr: float
    a_mean_mm: float
    a_p05_mm: float
    a_p50_mm: float
    a_p95_mm: float
    xc_mean: float
    eta_mean: float
    p_fail_now: float
    p_fail_next_1yr: float
    rul_p10_yr: float
    rul_p50_yr: float
    ess: float


class BayesianDigitalTwin:
    """Sequential Monte Carlo (Particle Filter) Digital Twin for a single pipeline flaw.

    Supports both:
      - frailty_aware=True  (models Paper 1's persistent flaw detectability heterogeneity eta_pod)
      - frailty_aware=False (naive independent-NDT baseline with eta_pod = 0)
    When a trained PI-GP surrogate is supplied, propagate() and forecast_risk() use the
    surrogate mean + particle-level epistemic uncertainty z_epi * sigma_epi(x) by default.
    """

    def __init__(
        self,
        pipe: PipeSpec = PipeSpec(),
        n_particles: int = 1024,
        frailty_aware: bool = True,
        frailty_sigma: float = 1.0,
        sizing_sigma_frac: float = 0.20 / 1.2816,  # Paper 3 EMAT 80% tolerance +-20% wall
        surrogate=None,
        lw_bandwidth: float = 0.15,  # Liu-West (2001) kernel shrinkage bandwidth h
        seed: int = 2026,
    ):
        self.pipe = pipe
        self.n_particles = n_particles
        self.frailty_aware = frailty_aware
        self.frailty_sigma = frailty_sigma if frailty_aware else 0.0
        self.sizing_sigma_m = sizing_sigma_frac * pipe.wall_m
        self.surrogate = surrogate
        self.lw_bandwidth = lw_bandwidth
        self.rng = np.random.default_rng(seed)

        preset = STEEL_PRESETS[pipe.grade]
        self.sigma_y = np.full(n_particles, preset["sigma_y0"], dtype=float)
        self.K_mat = np.full(n_particles, preset["K_mat_med"], dtype=float)
        self.reset()

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.n_particles
        preset = STEEL_PRESETS[self.pipe.grade]
        # Paper 3 Table 1 prior distributions
        z = self.rng.normal(size=(n, 7))
        self.a = np.clip(0.002 * np.exp(0.40 * z[:, 0]), 1e-4, 0.79 * self.pipe.wall_m)
        self.c = np.maximum(self.a * 5.0 * np.exp(0.30 * z[:, 1]), self.a)
        self.ln_xc = 0.35 * z[:, 3]
        self.K_mat = preset["K_mat_med"] * np.exp(0.15 * z[:, 4])
        self.sigma_y = preset["sigma_y0"] * np.exp(0.05 * z[:, 5])
        # Particle-level correlated GP epistemic surrogate latent draw z_epi ~ N(0, 1)
        self.z_epi = np.clip(z[:, 6], -2.5, 2.5)
        # Paper 1 persistent flaw detectability frailty (zero-mean latent log-odds shift)
        self.eta = self.rng.normal(0.0, self.frailty_sigma, size=n) if self.frailty_aware else np.zeros(n)
        self.log_w = np.full(n, -np.log(n), dtype=float)
        self.failed = bs7910_fad_margin(
            self.a, self.c, self.pipe.hoop_max_MPa, self.K_mat, self.sigma_y, self.pipe.diameter_m, self.pipe.wall_m
        ) <= 0.0
        self.t_yr = 0.0

    @property
    def weights(self) -> np.ndarray:
        lw = self.log_w - np.max(self.log_w)
        w = np.exp(lw)
        return w / np.sum(w)

    @property
    def ess(self) -> float:
        w = self.weights
        return float(1.0 / np.sum(w * w))

    def _growth_rate_pair_m(
        self,
        dka: np.ndarray,
        dkc: np.ndarray,
        sigma_y: np.ndarray,
        z_epi: np.ndarray,
        p_max_MPa: float,
        R_ratio: float,
        use_surrogate: bool = True,
    ):
        """Evaluate (da/dN, dc/dN) [m/cycle] jointly via Paper 6 prior + PI-GP surrogate + epistemic UQ."""
        n = len(dka)
        dk_both = np.concatenate([dka, dkc])
        prior_mm = paper6_modified_paris_dadN_mm(
            dk_both,
            self.pipe.ramp_freq_Hz,
            p_H2_MPa=p_max_MPa,
            R_ratio=R_ratio,
            grade=self.pipe.grade,
        )
        if self.surrogate is not None and use_surrogate:
            preset = STEEL_PRESETS[self.pipe.grade]
            s_val = damkohler_saturation(dk_both, self.pipe.ramp_freq_Hz, p_max_MPa, preset["sigma_y0"], preset["D_L"])
            sy_both = np.concatenate([sigma_y, sigma_y])
            z_both = np.concatenate([z_epi, z_epi])
            Xq = np.column_stack([
                np.log10(np.maximum(dk_both, 1e-6)),
                s_val,
                sy_both / 450.0,
                np.zeros_like(dk_both),
            ])
            log10_prior = np.log10(np.maximum(prior_mm, 1e-12))
            mu, _, sd_epi = self.surrogate.predict(Xq, log10_prior, include_noise=False)
            # Propagate both PI-GP residual mean and epistemic surrogate standard deviation
            log10_rate = np.clip(mu + z_both * sd_epi, -12.0, 0.0)
            rate_m = (10.0 ** log10_rate) * 1e-3
            return rate_m[:n], rate_m[n:]
        rate_m = prior_mm * 1e-3
        return rate_m[:n], rate_m[n:]

    def propagate(self, dt_yr: float, derate_factor: float = 1.0, n_substeps: int = 4, use_surrogate: bool = True):
        """Advance particle cloud forward by dt_yr years via Heun's method (PI-GP active by default)."""
        p_max = self.pipe.p_max_MPa * derate_factor
        p_min = min(self.pipe.p_min_MPa, 0.85 * p_max)
        R = p_min / max(p_max, 1e-6)
        hoop = p_max * self.pipe.diameter_m / (2.0 * self.pipe.wall_m)
        dN = (dt_yr * self.pipe.cycles_per_year) / n_substeps
        xc = np.exp(self.ln_xc)

        for _ in range(n_substeps):
            alive = ~self.failed
            if not np.any(alive):
                break
            ka, kc, _ = newman_raju_pipe_sif(self.a[alive], self.c[alive], hoop, self.pipe.diameter_m, self.pipe.wall_m)
            ga, gc = self._growth_rate_pair_m(
                (1.0 - R) * ka, (1.0 - R) * kc, self.sigma_y[alive], self.z_epi[alive], p_max, R, use_surrogate=use_surrogate
            )
            ra = xc[alive] * ga
            rc = xc[alive] * gc

            # Heun predictor-corrector step in (a, c)
            a_pred = np.minimum(self.a[alive] + dN * ra, 0.95 * self.pipe.wall_m)
            c_pred = self.c[alive] + dN * rc
            ka2, kc2, _ = newman_raju_pipe_sif(a_pred, c_pred, hoop, self.pipe.diameter_m, self.pipe.wall_m)
            ga2, gc2 = self._growth_rate_pair_m(
                (1.0 - R) * ka2, (1.0 - R) * kc2, self.sigma_y[alive], self.z_epi[alive], p_max, R, use_surrogate=use_surrogate
            )
            ra2 = xc[alive] * ga2
            rc2 = xc[alive] * gc2

            self.a[alive] = np.minimum(self.a[alive] + 0.5 * dN * (ra + ra2), 0.95 * self.pipe.wall_m)
            self.c[alive] = self.c[alive] + 0.5 * dN * (rc + rc2)

            m = bs7910_fad_margin(
                self.a[alive], self.c[alive], hoop, self.K_mat[alive], self.sigma_y[alive],
                self.pipe.diameter_m, self.pipe.wall_m,
            )
            newly_failed = m <= 0.0
            if np.any(newly_failed):
                idx = np.flatnonzero(alive)
                self.failed[idx[newly_failed]] = True

        self.t_yr += dt_yr

    def update(self, reading: InspectionReading, assumed_undercall_m: float = 0.0):
        """Bayesian likelihood update from EMAT inspection (detection + sizing OR missed detection)."""
        pod_vals = np.clip(emat_pod(self.a, self.c, frailty_eta=self.eta), 1e-6, 1.0 - 1e-6)
        if reading.detected and reading.a_meas_m is not None:
            log_lik = np.log(pod_vals) + norm.logpdf(
                reading.a_meas_m, loc=self.a - assumed_undercall_m, scale=self.sizing_sigma_m
            )
            if reading.c_meas_m is not None:
                sig_c = max(0.20 * reading.c_meas_m, 0.005)
                log_lik += norm.logpdf(reading.c_meas_m, loc=self.c, scale=sig_c)
        else:
            # Negative evidence: flaw survived to inspection and was NOT detected
            log_lik = np.log(1.0 - pod_vals)

        # Survival conditioning: pipeline has not failed prior to inspection
        log_lik = np.where(self.failed, log_lik - 30.0, log_lik)
        self.log_w += log_lik
        if self.ess < 0.5 * self.n_particles:
            self._systematic_resample()

    def _liu_west_shrink(self, param: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Exact variance-preserving Liu-West (2001) kernel shrinkage for static parameters."""
        mean_p = float(np.sum(w * param))
        var_p = float(np.sum(w * ((param - mean_p) ** 2)))
        if var_p <= 1e-12:
            return param[idx].copy()
        h = self.lw_bandwidth
        alpha = np.sqrt(max(1.0 - h * h, 0.0))
        return alpha * param[idx] + (1.0 - alpha) * mean_p + self.rng.normal(0.0, h * np.sqrt(var_p), size=len(idx))

    def _systematic_resample(self):
        """Low-variance systematic resampling with exact Liu-West (2001) shrinkage."""
        n = self.n_particles
        w = self.weights
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        u0 = self.rng.uniform(0.0, 1.0 / n)
        positions = u0 + np.arange(n) / n
        idx = np.searchsorted(cdf, positions)

        # Static parameters get exact Liu-West variance-preserving kernel shrinkage
        new_ln_xc = self._liu_west_shrink(self.ln_xc, idx, w)
        new_z_epi = np.clip(self._liu_west_shrink(self.z_epi, idx, w), -2.5, 2.5)
        new_eta = self._liu_west_shrink(self.eta, idx, w) if self.frailty_aware else np.zeros(n)

        self.a = self.a[idx].copy()
        self.c = self.c[idx].copy()
        self.K_mat = self.K_mat[idx].copy()
        self.sigma_y = self.sigma_y[idx].copy()
        self.failed = self.failed[idx].copy()
        self.ln_xc = new_ln_xc
        self.z_epi = new_z_epi
        self.eta = new_eta
        self.log_w = np.full(n, -np.log(n), dtype=float)

    def forecast_risk(self, horizon_yr: float = 1.0, derate_factor: float = 1.0, n_substeps: int = 2, use_surrogate: bool = True) -> float:
        """Non-destructive lookahead of incremental failure probability over (t, t + horizon_yr]."""
        w = self.weights
        a = self.a.copy()
        c = self.c.copy()
        failed = self.failed.copy()
        p_max = self.pipe.p_max_MPa * derate_factor
        p_min = min(self.pipe.p_min_MPa, 0.85 * p_max)
        R = p_min / max(p_max, 1e-6)
        hoop = p_max * self.pipe.diameter_m / (2.0 * self.pipe.wall_m)
        dN = (horizon_yr * self.pipe.cycles_per_year) / n_substeps
        xc = np.exp(self.ln_xc)

        for _ in range(n_substeps):
            alive = ~failed
            if not np.any(alive):
                break
            ka, kc, _ = newman_raju_pipe_sif(a[alive], c[alive], hoop, self.pipe.diameter_m, self.pipe.wall_m)
            ga, gc = self._growth_rate_pair_m(
                (1.0 - R) * ka, (1.0 - R) * kc, self.sigma_y[alive], self.z_epi[alive], p_max, R, use_surrogate=use_surrogate
            )
            ra = xc[alive] * ga
            rc = xc[alive] * gc
            a_p = np.minimum(a[alive] + dN * ra, 0.95 * self.pipe.wall_m)
            c_p = c[alive] + dN * rc
            ka2, kc2, _ = newman_raju_pipe_sif(a_p, c_p, hoop, self.pipe.diameter_m, self.pipe.wall_m)
            ga2, gc2 = self._growth_rate_pair_m(
                (1.0 - R) * ka2, (1.0 - R) * kc2, self.sigma_y[alive], self.z_epi[alive], p_max, R, use_surrogate=use_surrogate
            )
            a[alive] = np.minimum(a[alive] + 0.5 * dN * (ra + xc[alive] * ga2), 0.95 * self.pipe.wall_m)
            c[alive] = c[alive] + 0.5 * dN * (rc + xc[alive] * gc2)
            m = bs7910_fad_margin(a[alive], c[alive], hoop, self.K_mat[alive], self.sigma_y[alive], self.pipe.diameter_m, self.pipe.wall_m)
            idx = np.flatnonzero(alive)
            failed[idx[m <= 0.0]] = True

        return float(np.sum(w[failed & (~self.failed)]))

    def estimate_rul_quantiles(self, max_horizon_yr: float = 40.0, step_yr: float = 0.5, use_surrogate: bool = False):
        """Estimate posterior (P10, P50) Remaining Useful Life from current particle cloud."""
        w = self.weights
        a = self.a.copy()
        c = self.c.copy()
        failed = self.failed.copy()
        rul = np.where(failed, 0.0, max_horizon_yr)
        p_max = self.pipe.p_max_MPa
        R = self.pipe.R_ratio
        hoop = self.pipe.hoop_max_MPa
        dN = step_yr * self.pipe.cycles_per_year
        xc = np.exp(self.ln_xc)

        elapsed = 0.0
        n_steps = int(round(max_horizon_yr / step_yr))
        for _ in range(n_steps):
            elapsed += step_yr
            alive = ~failed
            if not np.any(alive):
                break
            ka, kc, _ = newman_raju_pipe_sif(a[alive], c[alive], hoop, self.pipe.diameter_m, self.pipe.wall_m)
            ga, gc = self._growth_rate_pair_m(
                (1.0 - R) * ka, (1.0 - R) * kc, self.sigma_y[alive], self.z_epi[alive], p_max, R, use_surrogate=use_surrogate
            )
            a[alive] = np.minimum(a[alive] + dN * xc[alive] * ga, 0.95 * self.pipe.wall_m)
            c[alive] = c[alive] + dN * xc[alive] * gc
            m = bs7910_fad_margin(a[alive], c[alive], hoop, self.K_mat[alive], self.sigma_y[alive], self.pipe.diameter_m, self.pipe.wall_m)
            newly = m <= 0.0
            if np.any(newly):
                idx = np.flatnonzero(alive)[newly]
                failed[idx] = True
                rul[idx] = elapsed

        order = np.argsort(rul)
        cdf = np.cumsum(w[order])
        p10 = float(rul[order][min(np.searchsorted(cdf, 0.10), len(rul) - 1)])
        p50 = float(rul[order][min(np.searchsorted(cdf, 0.50), len(rul) - 1)])
        return p10, p50

    def snapshot(self, compute_rul: bool = True) -> TwinSnapshot:
        w = self.weights
        order = np.argsort(self.a)
        cdf = np.cumsum(w[order])
        a_mm = self.a[order] * 1000.0
        p05 = float(a_mm[min(np.searchsorted(cdf, 0.05), len(a_mm) - 1)])
        p50 = float(a_mm[min(np.searchsorted(cdf, 0.50), len(a_mm) - 1)])
        p95 = float(a_mm[min(np.searchsorted(cdf, 0.95), len(a_mm) - 1)])
        if compute_rul:
            p10_rul, p50_rul = self.estimate_rul_quantiles(max_horizon_yr=max(40.0 - self.t_yr, 1.0), step_yr=0.5, use_surrogate=False)
        else:
            p10_rul, p50_rul = np.nan, np.nan
        return TwinSnapshot(
            t_yr=self.t_yr,
            a_mean_mm=float(np.sum(w * self.a) * 1000.0),
            a_p05_mm=p05,
            a_p50_mm=p50,
            a_p95_mm=p95,
            xc_mean=float(np.sum(w * np.exp(self.ln_xc))),
            eta_mean=float(np.sum(w * self.eta)),
            p_fail_now=float(np.sum(w[self.failed])),
            p_fail_next_1yr=self.forecast_risk(horizon_yr=1.0, use_surrogate=self.surrogate is not None),
            rul_p10_yr=p10_rul,
            rul_p50_yr=p50_rul,
            ess=self.ess,
        )


def step_single_true_flaw_heun(a: float, c: float, xc: float, pipe: PipeSpec, dt_yr: float, n_substeps: int = 4, surrogate=None):
    """Exact Heun's method integration for a single ground-truth flaw (matches Section 3.1)."""
    dN = (dt_yr * pipe.cycles_per_year) / n_substeps
    hoop = pipe.hoop_max_MPa
    R = pipe.R_ratio
    p_max = pipe.p_max_MPa
    preset = STEEL_PRESETS[pipe.grade]

    def _rate(dk_val: float) -> float:
        prior_mm = float(paper6_modified_paris_dadN_mm(dk_val, pipe.ramp_freq_Hz, p_max, R, pipe.grade))
        if surrogate is None:
            return prior_mm * 1e-3
        s_val = float(damkohler_saturation(dk_val, pipe.ramp_freq_Hz, p_max, preset["sigma_y0"], preset["D_L"]))
        Xq = np.array([[np.log10(max(dk_val, 1e-6)), s_val, preset["sigma_y0"] / 450.0, 0.0]])
        mu, _, _ = surrogate.predict(Xq, np.array([np.log10(max(prior_mm, 1e-12))]), include_noise=False)
        return float(10.0 ** np.clip(mu[0], -12.0, 0.0)) * 1e-3

    for _ in range(n_substeps):
        ka, kc, _ = newman_raju_pipe_sif(a, c, hoop, pipe.diameter_m, pipe.wall_m)
        ra = xc * _rate((1.0 - R) * float(ka))
        rc = xc * _rate((1.0 - R) * float(kc))
        a_p = min(a + dN * ra, 0.95 * pipe.wall_m)
        c_p = c + dN * rc
        ka2, kc2, _ = newman_raju_pipe_sif(a_p, c_p, hoop, pipe.diameter_m, pipe.wall_m)
        ra2 = xc * _rate((1.0 - R) * float(ka2))
        rc2 = xc * _rate((1.0 - R) * float(kc2))
        a = min(a + 0.5 * dN * (ra + ra2), 0.95 * pipe.wall_m)
        c = c + 0.5 * dN * (rc + rc2)
    return a, c


def run_smc_calibration_audit(
    n_flaws: int = 200,
    n_particles: int = 512,
    true_frailty_sigma: float = 1.0,
    surrogate=None,
    seed: int = 202620,
) -> dict:
    """Multi-flaw statistical calibration audit of Frailty-Aware vs. Naive SMC Digital Twin.

    Simulates n_flaws random hidden flaws over 8 years with 2-year EMAT inspections using
    realistic noisy EMAT sizing (depth sigma_e = 2.48 mm, length 20% relative noise) and
    evaluates empirical 90% CI coverage, depth RMSE, and 1-year failure-risk Brier score.
    """
    pipe = PipeSpec()
    preset = STEEL_PRESETS[pipe.grade]
    rng = np.random.default_rng(seed)
    sig_e = (0.20 / 1.2816) * pipe.wall_m

    cov_f, cov_n = [], []
    err_f, err_n = [], []
    brier_f, brier_n = [], []
    pred_f, pred_n, obs_fail = [], [], []
    # Also track coverage specifically after >= 2 consecutive missed scans (the frailty stress subset)
    cov_f_miss, cov_n_miss = [], []

    for i in range(n_flaws):
        z = rng.normal(size=6)
        a = float(np.clip(0.002 * np.exp(0.40 * z[0]), 1e-4, 0.79 * pipe.wall_m))
        c = float(max(a * 5.0 * np.exp(0.30 * z[1]), a))
        xc = float(np.exp(0.35 * z[3]))
        K_mat = float(preset["K_mat_med"] * np.exp(0.15 * z[4]))
        sy = float(preset["sigma_y0"] * np.exp(0.05 * z[5]))
        eta = float(rng.normal(0.0, true_frailty_sigma))

        twin_f = BayesianDigitalTwin(pipe=pipe, n_particles=n_particles, frailty_aware=True, frailty_sigma=true_frailty_sigma, surrogate=surrogate, seed=seed + 2 * i)
        twin_n = BayesianDigitalTwin(pipe=pipe, n_particles=n_particles, frailty_aware=False, surrogate=surrogate, seed=seed + 2 * i + 1)

        consec_misses = 0
        for yr in (0.0, 2.0, 4.0, 6.0):
            if float(bs7910_fad_margin(a, c, pipe.hoop_max_MPa, K_mat, sy, pipe.diameter_m, pipe.wall_m)) <= 0.0:
                break
            p_det = float(emat_pod(a, c, frailty_eta=eta))
            if rng.uniform() < p_det:
                a_m = max(a + rng.normal(0.0, sig_e), 0.0002)
                c_m = max(c + rng.normal(0.0, max(0.20 * c, 0.005)), 0.002)
                rd = InspectionReading(t_yr=yr, detected=True, a_meas_m=a_m, c_meas_m=c_m)
                consec_misses = 0
            else:
                rd = InspectionReading(t_yr=yr, detected=False)
                consec_misses += 1
            twin_f.update(rd)
            twin_n.update(rd)

            # Evaluate posterior calibration at t = yr (after scan) for yr >= 2
            if yr >= 2.0:
                sf = twin_f.snapshot(compute_rul=False)
                sn = twin_n.snapshot(compute_rul=False)
                a_mm = a * 1000.0
                cf = float(sf.a_p05_mm <= a_mm <= sf.a_p95_mm)
                cn = float(sn.a_p05_mm <= a_mm <= sn.a_p95_mm)
                cov_f.append(cf)
                cov_n.append(cn)
                err_f.append(sf.a_p50_mm - a_mm)
                err_n.append(sn.a_p50_mm - a_mm)
                if consec_misses >= 2:
                    cov_f_miss.append(cf)
                    cov_n_miss.append(cn)

                # Check actual 1-year survival over (yr, yr + 1] under matched plant physics
                a1, c1 = step_single_true_flaw_heun(a, c, xc, pipe, 1.0, n_substeps=4, surrogate=surrogate)
                y_fail = float(bs7910_fad_margin(a1, c1, pipe.hoop_max_MPa, K_mat, sy, pipe.diameter_m, pipe.wall_m) <= 0.0)
                obs_fail.append(y_fail)
                pred_f.append(sf.p_fail_next_1yr)
                pred_n.append(sn.p_fail_next_1yr)
                brier_f.append((sf.p_fail_next_1yr - y_fail) ** 2)
                brier_n.append((sn.p_fail_next_1yr - y_fail) ** 2)

            # Propagate truth and twins to next 2-year inspection
            a, c = step_single_true_flaw_heun(a, c, xc, pipe, 2.0, n_substeps=4, surrogate=surrogate)
            twin_f.propagate(2.0, n_substeps=4, use_surrogate=surrogate is not None)
            twin_n.propagate(2.0, n_substeps=4, use_surrogate=surrogate is not None)

    return {
        "n_flaws": n_flaws,
        "n_evals": len(cov_f),
        "n_miss_evals": len(cov_f_miss),
        "frailty_cov90": float(np.mean(cov_f)),
        "naive_cov90": float(np.mean(cov_n)),
        "frailty_cov90_after_misses": float(np.mean(cov_f_miss)) if cov_f_miss else np.nan,
        "naive_cov90_after_misses": float(np.mean(cov_n_miss)) if cov_n_miss else np.nan,
        "frailty_depth_rmse_mm": float(np.sqrt(np.mean(np.square(err_f)))),
        "naive_depth_rmse_mm": float(np.sqrt(np.mean(np.square(err_n)))),
        "frailty_brier": float(np.mean(brier_f)),
        "naive_brier": float(np.mean(brier_n)),
        "obs_1yr_fail_rate": float(np.mean(obs_fail)),
        "frailty_pred_1yr_fail_rate": float(np.mean(pred_f)),
        "naive_pred_1yr_fail_rate": float(np.mean(pred_n)),
    }
