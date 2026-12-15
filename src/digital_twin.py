"""Real-Time Bayesian Digital Twin via Sequential Monte Carlo (Particle Filter).

Tracks the joint latent state z_t = (a_t, c_t, ln X_C, eta_pod) of an axial surface flaw
in a hydrogen transmission pipeline over a 40-year horizon, driven by Paper 6's Damkohler
physics + PI-GP surrogate uncertainty, Paper 3's 2-axis Newman-Raju/BS 7910 FAD mechanics,
and Paper 1's persistent flaw-level detectability frailty eta_pod.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import norm

from src.physics_prior import (
    PipeSpec,
    STEEL_PRESETS,
    damkohler_number,
    paper6_modified_paris_dadN_mm,
    newman_raju_pipe_sif,
    bs7910_fad_margin,
    emat_pod,
)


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
    """

    def __init__(
        self,
        pipe: PipeSpec = PipeSpec(),
        n_particles: int = 1024,
        frailty_aware: bool = True,
        frailty_sigma: float = 1.0,
        sizing_sigma_frac: float = 0.20 / 1.2816,  # Paper 3 EMAT 80% tolerance +-20% wall
        surrogate=None,
        seed: int = 2026,
    ):
        self.pipe = pipe
        self.n_particles = n_particles
        self.frailty_aware = frailty_aware
        self.frailty_sigma = frailty_sigma if frailty_aware else 0.0
        self.sizing_sigma_m = sizing_sigma_frac * pipe.wall_m
        self.surrogate = surrogate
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
        z = self.rng.normal(size=(n, 6))
        self.a = np.clip(0.002 * np.exp(0.40 * z[:, 0]), 1e-4, 0.79 * self.pipe.wall_m)
        self.c = np.maximum(self.a * 5.0 * np.exp(0.30 * z[:, 1]), self.a)
        self.ln_xc = 0.35 * z[:, 3]
        self.K_mat = preset["K_mat_med"] * np.exp(0.15 * z[:, 4])
        self.sigma_y = preset["sigma_y0"] * np.exp(0.05 * z[:, 5])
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

    def _growth_rate_m(self, dK_MPa_sqrtm: np.ndarray, p_max_MPa: float, R_ratio: float, include_epi: bool = True) -> np.ndarray:
        """Evaluate da/dN [m/cycle] using Paper 6 physics prior + optional PI-GP epistemic shift."""
        prior_mm = paper6_modified_paris_dadN_mm(
            dK_MPa_sqrtm,
            self.pipe.ramp_freq_Hz,
            p_H2_MPa=p_max_MPa,
            R_ratio=R_ratio,
            grade=self.pipe.grade,
        )
        if self.surrogate is not None and include_epi:
            preset = STEEL_PRESETS[self.pipe.grade]
            Pi = damkohler_number(dK_MPa_sqrtm, self.pipe.ramp_freq_Hz, preset["sigma_y0"], preset["D_L"])
            Xq = np.column_stack([
                np.log10(np.maximum(dK_MPa_sqrtm, 1e-6)),
                np.log10(np.maximum(Pi, 1e-6)),
                self.sigma_y / 450.0,
                np.zeros_like(dK_MPa_sqrtm),
            ])
            log10_prior = np.log10(np.maximum(prior_mm, 1e-12))
            mu, _, sd_epi = self.surrogate.predict(Xq, log10_prior, include_noise=False)
            # Sample correlated epistemic correction per particle (kept bounded for stability)
            rate_mm = 10.0 ** np.clip(mu, -12.0, 0.0)
            return rate_mm * 1e-3
        return prior_mm * 1e-3

    def propagate(self, dt_yr: float, derate_factor: float = 1.0, n_substeps: int = 4, use_surrogate: bool = False):
        """Advance particle cloud forward by dt_yr years under operating pressure derate_factor."""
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
            dka = (1.0 - R) * ka
            dkc = (1.0 - R) * kc
            ra = xc[alive] * self._growth_rate_m(dka, p_max, R, include_epi=use_surrogate)
            rc = xc[alive] * self._growth_rate_m(dkc, p_max, R, include_epi=use_surrogate)
            # Heun predictor-corrector step in (a, c)
            a_pred = np.minimum(self.a[alive] + dN * ra, 0.95 * self.pipe.wall_m)
            c_pred = self.c[alive] + dN * rc
            ka2, kc2, _ = newman_raju_pipe_sif(a_pred, c_pred, hoop, self.pipe.diameter_m, self.pipe.wall_m)
            ra2 = xc[alive] * self._growth_rate_m((1.0 - R) * ka2, p_max, R, include_epi=use_surrogate)
            rc2 = xc[alive] * self._growth_rate_m((1.0 - R) * kc2, p_max, R, include_epi=use_surrogate)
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
            # Likelihood = POD(a, c, eta) * N(a_meas | a - undercall, sigma_e^2) * N(c_meas | c, sigma_c^2)
            log_lik = np.log(pod_vals) + norm.logpdf(reading.a_meas_m, loc=self.a - assumed_undercall_m, scale=self.sizing_sigma_m)
            if reading.c_meas_m is not None:
                sig_c = max(0.20 * reading.c_meas_m, 0.005)
                log_lik += norm.logpdf(reading.c_meas_m, loc=self.c, scale=sig_c)
        else:
            # Negative evidence: flaw survived to inspection and was NOT detected
            log_lik = np.log(1.0 - pod_vals)

        # Also condition on survival (flaw has not already failed before inspection)
        log_lik = np.where(self.failed, log_lik - 30.0, log_lik)
        self.log_w += log_lik
        if self.ess < 0.5 * self.n_particles:
            self._systematic_resample()

    def _systematic_resample(self):
        """Low-variance systematic resampling with gentle Liu-West kernel jittering."""
        n = self.n_particles
        w = self.weights
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        u0 = self.rng.uniform(0.0, 1.0 / n)
        positions = u0 + np.arange(n) / n
        idx = np.searchsorted(cdf, positions)

        self.a = self.a[idx].copy()
        self.c = self.c[idx].copy()
        self.ln_xc = self.ln_xc[idx].copy()
        self.eta = self.eta[idx].copy()
        self.K_mat = self.K_mat[idx].copy()
        self.sigma_y = self.sigma_y[idx].copy()
        self.failed = self.failed[idx].copy()

        # Gentle regularization (1% bandwidth) to avoid particle impoverishment on static params
        self.ln_xc += self.rng.normal(0.0, 0.02, size=n)
        if self.frailty_aware:
            self.eta += self.rng.normal(0.0, 0.03, size=n)
        self.log_w = np.full(n, -np.log(n), dtype=float)

    def forecast_risk(self, horizon_yr: float = 1.0, derate_factor: float = 1.0, n_substeps: int = 4) -> float:
        """Non-destructive lookahead of failure probability over the next horizon_yr years."""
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
            ra = xc[alive] * self._growth_rate_m((1.0 - R) * ka, p_max, R, include_epi=False)
            rc = xc[alive] * self._growth_rate_m((1.0 - R) * kc, p_max, R, include_epi=False)
            a[alive] = np.minimum(a[alive] + dN * ra, 0.95 * self.pipe.wall_m)
            c[alive] = c[alive] + dN * rc
            m = bs7910_fad_margin(a[alive], c[alive], hoop, self.K_mat[alive], self.sigma_y[alive], self.pipe.diameter_m, self.pipe.wall_m)
            idx = np.flatnonzero(alive)
            failed[idx[m <= 0.0]] = True

        # Incremental probability of failing during (t, t + horizon_yr]
        return float(np.sum(w[failed & (~self.failed)]))

    def estimate_rul_quantiles(self, max_horizon_yr: float = 40.0, step_yr: float = 0.5):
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
            ra = xc[alive] * self._growth_rate_m((1.0 - R) * ka, p_max, R, include_epi=False)
            rc = xc[alive] * self._growth_rate_m((1.0 - R) * kc, p_max, R, include_epi=False)
            a[alive] = np.minimum(a[alive] + dN * ra, 0.95 * self.pipe.wall_m)
            c[alive] = c[alive] + dN * rc
            m = bs7910_fad_margin(a[alive], c[alive], hoop, self.K_mat[alive], self.sigma_y[alive], self.pipe.diameter_m, self.pipe.wall_m)
            newly = m <= 0.0
            if np.any(newly):
                idx = np.flatnonzero(alive)[newly]
                failed[idx] = True
                rul[idx] = elapsed

        order = np.argsort(rul)
        cdf = np.cumsum(w[order])
        p10 = float(rul[order][np.searchsorted(cdf, 0.10)])
        p50 = float(rul[order][np.searchsorted(cdf, 0.50)])
        return p10, p50

    def snapshot(self) -> TwinSnapshot:
        w = self.weights
        order = np.argsort(self.a)
        cdf = np.cumsum(w[order])
        a_mm = self.a[order] * 1000.0
        p05 = float(a_mm[min(np.searchsorted(cdf, 0.05), len(a_mm) - 1)])
        p50 = float(a_mm[min(np.searchsorted(cdf, 0.50), len(a_mm) - 1)])
        p95 = float(a_mm[min(np.searchsorted(cdf, 0.95), len(a_mm) - 1)])
        p10_rul, p50_rul = self.estimate_rul_quantiles(max_horizon_yr=max(40.0 - self.t_yr, 1.0), step_yr=0.5)
        return TwinSnapshot(
            t_yr=self.t_yr,
            a_mean_mm=float(np.sum(w * self.a) * 1000.0),
            a_p05_mm=p05,
            a_p50_mm=p50,
            a_p95_mm=p95,
            xc_mean=float(np.sum(w * np.exp(self.ln_xc))),
            eta_mean=float(np.sum(w * self.eta)),
            p_fail_now=float(np.sum(w[self.failed])),
            p_fail_next_1yr=self.forecast_risk(horizon_yr=1.0),
            rul_p10_yr=p10_rul,
            rul_p50_yr=p50_rul,
            ess=self.ess,
        )
