"""Physics-Informed Multi-Fidelity Residual Gaussian Process (PI-GP) Surrogate.

Trains an exact ARD Matern-5/2 Gaussian Process on the residual between real NIST
API 5L X52 & X70 hydrogen fatigue crack growth data and Paper 6's physics-derived
Damkohler Modified Paris' Law prior mean. Provides millisecond da/dN predictions
with calibrated epistemic uncertainty sigma_epi(x) and aleatoric noise sigma_ale.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from src.physics_prior import damkohler_number, paper6_modified_paris_dadN_mm, STEEL_PRESETS


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_nist_dataset() -> pd.DataFrame:
    """Load the 65 real sub-pixel digitized NIST API 5L X52 & X70 FCGR observations."""
    rows = []
    # X52: 5.5 MPa H2 (1 Hz modern & vintage) and Air
    df52 = pd.read_csv(DATA_DIR / "nist_x52_5.5MPa_R05.csv", comment="#")
    for _, r in df52.iterrows():
        cond = str(r["condition"])
        is_air = "Air" in cond
        is_vintage = "vintage" in cond.lower()
        p_h2 = 0.0 if is_air else 5.5
        freq = 10.0 if is_air else 1.0
        sy = STEEL_PRESETS["X52"]["sigma_y0"]
        dl = STEEL_PRESETS["X52"]["D_L"]
        pi_val = 1e-6 if is_air else float(damkohler_number(r["dK"], freq, sy, dl))
        prior = float(paper6_modified_paris_dadN_mm(r["dK"], freq, p_H2_MPa=p_h2, R_ratio=0.5, grade="X52"))
        rows.append({
            "grade": "X52",
            "condition": cond,
            "is_air": int(is_air),
            "is_vintage": int(is_vintage),
            "p_H2_MPa": p_h2,
            "freq_Hz": freq,
            "dK": float(r["dK"]),
            "da_dN": float(r["da_dN"]),
            "log10_dK": float(np.log10(r["dK"])),
            "log10_Pi": float(np.log10(max(pi_val, 1e-6))),
            "sigma_y_norm": sy / 450.0,
            "log10_prior": float(np.log10(max(prior, 1e-12))),
            "log10_y": float(np.log10(float(r["da_dN"]))),
        })

    # X70: 5.5 MPa H2 (1 Hz & 0.1 Hz) and Air
    df70 = pd.read_csv(DATA_DIR / "nist_x70_5.5MPa_R05.csv", comment="#")
    for _, r in df70.iterrows():
        cond = str(r["condition"])
        is_air = "Air" in cond
        p_h2 = 0.0 if is_air else 5.5
        freq = 10.0 if is_air else (0.1 if "0.1 Hz" in cond else 1.0)
        sy = STEEL_PRESETS["X70"]["sigma_y0"]
        dl = STEEL_PRESETS["X70"]["D_L"]
        pi_val = 1e-6 if is_air else float(damkohler_number(r["dK"], freq, sy, dl))
        prior = float(paper6_modified_paris_dadN_mm(r["dK"], freq, p_H2_MPa=p_h2, R_ratio=0.5, grade="X70"))
        rows.append({
            "grade": "X70",
            "condition": cond,
            "is_air": int(is_air),
            "is_vintage": 0,
            "p_H2_MPa": p_h2,
            "freq_Hz": freq,
            "dK": float(r["dK"]),
            "da_dN": float(r["da_dN"]),
            "log10_dK": float(np.log10(r["dK"])),
            "log10_Pi": float(np.log10(max(pi_val, 1e-6))),
            "sigma_y_norm": sy / 450.0,
            "log10_prior": float(np.log10(max(prior, 1e-12))),
            "log10_y": float(np.log10(float(r["da_dN"]))),
        })
    return pd.DataFrame(rows)


def _matern52_ard(X1: np.ndarray, X2: np.ndarray, ell: np.ndarray, sf2: float) -> np.ndarray:
    """Anisotropic ARD Matern-5/2 covariance matrix."""
    d = (X1[:, None, :] - X2[None, :, :]) / ell[None, None, :]
    r = np.sqrt(np.maximum(np.sum(d * d, axis=-1), 0.0) + 1e-14)
    s5 = np.sqrt(5.0) * r
    return sf2 * (1.0 + s5 + (5.0 / 3.0) * (r * r)) * np.exp(-s5)


@dataclass
class SurrogateMetrics:
    name: str
    cv_rmse_log10: float
    cv_picp95: float
    cv_nlpd: float
    ood_rmse_log10: float
    ood_picp95: float
    logo_rmse_log10: float
    logo_picp95: float


class PhysicsInformedGP:
    """Exact Cholesky ARD Matern-5/2 Gaussian Process with optional physics prior mean.

    When physics_informed=True, learns the residual r(x) = log10(da/dN) - m_phys(x),
    so outside the training convex hull the mean smoothly reverts to the thermodynamically
    valid Damkohler / Modified Paris law while epistemic variance grows smoothly to sf^2.
    """

    def __init__(self, physics_informed: bool = True):
        self.physics_informed = physics_informed
        self.X_train: np.ndarray | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_offset: float = 0.0
        self.ell: np.ndarray | None = None
        self.sf2: float = 0.25
        self.sn2: float = 0.01
        self.cho = None
        self.alpha: np.ndarray | None = None

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.x_mean) / self.x_std

    def fit(self, X: np.ndarray, y: np.ndarray, prior_mean: np.ndarray | None = None, n_restarts: int = 5, seed: int = 42):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.x_mean = X.mean(axis=0)
        self.x_std = np.maximum(X.std(axis=0), 1e-6)
        Xs = self._standardize(X)
        self.X_train = Xs

        if self.physics_informed and prior_mean is not None:
            target = y - np.asarray(prior_mean, dtype=float)
            self.y_offset = 0.0
        else:
            self.y_offset = float(np.mean(y))
            target = y - self.y_offset

        n, d = Xs.shape

        def neg_lml(theta):
            ell = np.exp(theta[:d])
            sf2 = np.exp(2.0 * theta[d])
            sn2 = np.exp(2.0 * theta[d + 1])
            K = _matern52_ard(Xs, Xs, ell, sf2) + (sn2 + 1e-8) * np.eye(n)
            try:
                c = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve(c, target, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.diag(c[0]))))
            return 0.5 * float(target @ alpha) + 0.5 * logdet + 0.5 * n * np.log(2.0 * np.pi)

        bounds = [(-1.5, 3.5)] * d + [(-3.0, 1.5), (-4.0, 0.5)]
        rng = np.random.default_rng(seed)
        best_val = np.inf
        best_theta = None
        inits = [np.r_[np.full(d, 0.5), -0.7, -2.2]]
        for _ in range(n_restarts - 1):
            inits.append(np.r_[rng.uniform(-0.5, 2.0, size=d), rng.uniform(-1.5, 0.5), rng.uniform(-3.0, -1.0)])

        for th0 in inits:
            res = minimize(neg_lml, th0, method="L-BFGS-B", bounds=bounds)
            if res.fun < best_val:
                best_val = float(res.fun)
                best_theta = res.x.copy()

        self.ell = np.exp(best_theta[:d])
        self.sf2 = float(np.exp(2.0 * best_theta[d]))
        self.sn2 = float(np.exp(2.0 * best_theta[d + 1]))
        K = _matern52_ard(Xs, Xs, self.ell, self.sf2) + (self.sn2 + 1e-8) * np.eye(n)
        self.cho = cho_factor(K, lower=True, check_finite=False)
        self.alpha = cho_solve(self.cho, target, check_finite=False)
        return self

    def predict(self, X: np.ndarray, prior_mean: np.ndarray | None = None, include_noise: bool = True):
        """Return (mean, std) of log10(da/dN [mm/cycle])."""
        Xs = self._standardize(np.asarray(X, dtype=float))
        Ks = _matern52_ard(Xs, self.X_train, self.ell, self.sf2)
        res_mean = Ks @ self.alpha
        v = cho_solve(self.cho, Ks.T, check_finite=False)
        var_epi = np.maximum(self.sf2 - np.sum(Ks * v.T, axis=1), 1e-10)
        var_tot = var_epi + (self.sn2 if include_noise else 0.0)
        if self.physics_informed and prior_mean is not None:
            mu = np.asarray(prior_mean, dtype=float) + res_mean
        else:
            mu = self.y_offset + res_mean
        return mu, np.sqrt(var_tot), np.sqrt(var_epi)


FEATURE_COLS = ["log10_dK", "log10_Pi", "sigma_y_norm", "is_vintage"]


def benchmark_surrogates(df: pd.DataFrame | None = None):
    """Run 5-fold stratified CV and out-of-distribution high-dK extrapolation benchmark."""
    if df is None:
        df = load_nist_dataset()
    X = df[FEATURE_COLS].values
    y = df["log10_y"].values
    prior = df["log10_prior"].values

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(df))
    folds = np.array_split(perm, 5)

    # Out-of-distribution split 1: high-dK extrapolation (train dK <= 18, test dK > 21)
    tr_ood = df["dK"].values <= 18.0
    te_ood = df["dK"].values > 21.0
    # Out-of-distribution split 2: blind grade transfer (train X52 -> test X70)
    tr_logo = (df["grade"].values == "X52")
    te_logo = ~tr_logo

    results = []
    fitted = {}
    for label, pi_flag in [("Physics-Informed GP (PI-GP)", True), ("Black-Box Data-Driven GP", False)]:
        # 5-fold CV
        preds = np.zeros(len(df))
        stds = np.zeros(len(df))
        for k in range(5):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            gp = PhysicsInformedGP(physics_informed=pi_flag).fit(X[tr], y[tr], prior[tr], n_restarts=4, seed=100 + k)
            mu, sd, _ = gp.predict(X[te], prior[te], include_noise=True)
            preds[te] = mu
            stds[te] = sd

        err = y - preds
        cv_rmse = float(np.sqrt(np.mean(err ** 2)))
        cv_picp = float(np.mean(np.abs(err) <= 1.96 * stds))
        cv_nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * stds ** 2) + 0.5 * (err / stds) ** 2))

        # OOD 1: High-dK extrapolation
        gp_ood = PhysicsInformedGP(physics_informed=pi_flag).fit(X[tr_ood], y[tr_ood], prior[tr_ood], n_restarts=5, seed=77)
        mu_ood, sd_ood, _ = gp_ood.predict(X[te_ood], prior[te_ood], include_noise=True)
        err_ood = y[te_ood] - mu_ood
        ood_rmse = float(np.sqrt(np.mean(err_ood ** 2)))
        ood_picp = float(np.mean(np.abs(err_ood) <= 1.96 * sd_ood))

        # OOD 2: Blind multi-grade transfer (X52 -> X70)
        gp_logo = PhysicsInformedGP(physics_informed=pi_flag).fit(X[tr_logo], y[tr_logo], prior[tr_logo], n_restarts=5, seed=77)
        mu_logo, sd_logo, _ = gp_logo.predict(X[te_logo], prior[te_logo], include_noise=True)
        err_logo = y[te_logo] - mu_logo
        logo_rmse = float(np.sqrt(np.mean(err_logo ** 2)))
        logo_picp = float(np.mean(np.abs(err_logo) <= 1.96 * sd_logo))

        results.append(SurrogateMetrics(label, cv_rmse, cv_picp, cv_nlpd, ood_rmse, ood_picp, logo_rmse, logo_picp))
        # Fit full model on all 65 NIST observations
        fitted[label] = PhysicsInformedGP(physics_informed=pi_flag).fit(X, y, prior, n_restarts=6, seed=42)

    return results, fitted, df
