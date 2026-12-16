"""Physics-Informed Multi-Fidelity Residual Gaussian Process (PI-GP) & Benchmarks.

Trains an exact Cholesky ARD Matern-5/2 Gaussian Process on the residual between 65 real
sub-pixel digitized NIST API 5L X52 & X70 hydrogen fatigue measurements and Paper 6's
Damkohler Modified Paris' Law prior mean.

Benchmarks 5 models head-to-head across 5 rigorous interpolation & OOD splits:
  1. Pure Physics Prior (Paper 6 Modified Paris' Law alone)
  2. Physics-Informed GP (PI-GP: Paper 6 prior + ARD Matern-5/2 residual)
  3. PI-Residual MLP Ensemble (5-member heteroscedastic neural residual ensemble)
  4. Log-Linear-Mean GP (empirical linear-in-features Paris trend + ARD Matern-5/2)
  5. Black-Box GP (constant-mean ARD Matern-5/2)

Splits:
  - 5-fold random CV (interpolation)
  - High-dK OOD extrapolation (train dK <= 18, test dK > 21 MPa sqrt(m))
  - Blind cross-grade transfer (X52 -> X70)
  - Reverse cross-grade transfer (X70 -> X52)
  - Frequency extrapolation (train 1 Hz & Air -> test 0.1 Hz X70 H2)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from src.physics_prior import (
    PAPER6_MOD_PARIS,
    STEEL_PRESETS,
    damkohler_number,
    paper6_modified_paris_dadN_mm,
)


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Smooth, dimensionless, bounded feature vector:
#   [log10(dK), s_H2(Pi) in [0,1], sigma_y0/450, is_vintage]
FEATURE_COLS = ["log10_dK", "s_damkohler", "sigma_y_norm", "is_vintage"]
# Physically meaningful fallback scales when a feature is constant in an OOD training split
PHYS_FALLBACK_SCALES = np.array([0.22, 0.35, 0.15, 0.50], dtype=float)


def damkohler_saturation(dK_MPa_sqrtm, freq_Hz, p_H2_MPa, sigma_y_MPa: float, D_L_mm2_s: float) -> np.ndarray:
    """Smooth bounded Damkohler saturation factor s(Pi) in [0, 1], identically 0 in air."""
    p_arr = np.asarray(p_H2_MPa, dtype=float)
    dK_arr = np.asarray(dK_MPa_sqrtm, dtype=float)
    Pi = damkohler_number(dK_arr, freq_Hz, sigma_y_MPa=sigma_y_MPa, D_L_mm2_s=D_L_mm2_s)
    k = PAPER6_MOD_PARIS["hill_k"]
    pc = PAPER6_MOD_PARIS["Pi_crit"]
    s = (Pi ** k) / ((Pi ** k) + (pc ** k))
    return np.where(p_arr <= 0.0, 0.0, s)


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
        s_val = float(damkohler_saturation(r["dK"], freq, p_h2, sy, dl))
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
            "s_damkohler": s_val,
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
        s_val = float(damkohler_saturation(r["dK"], freq, p_h2, sy, dl))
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
            "s_damkohler": s_val,
            "sigma_y_norm": sy / 450.0,
            "log10_prior": float(np.log10(max(prior, 1e-12))),
            "log10_y": float(np.log10(float(r["da_dN"]))),
        })
    return pd.DataFrame(rows)


def _matern52_ard(X1: np.ndarray, X2: np.ndarray, ell: np.ndarray, sf2: float) -> np.ndarray:
    """Fast BLAS-vectorized anisotropic ARD Matern-5/2 covariance matrix."""
    A = X1 / ell
    B = X2 / ell
    sq = np.sum(A * A, axis=1, keepdims=True) + np.sum(B * B, axis=1, keepdims=True).T - 2.0 * (A @ B.T)
    r2 = np.maximum(sq, 0.0)
    r = np.sqrt(r2 + 1e-14)
    s5 = np.sqrt(5.0) * r
    return sf2 * (1.0 + s5 + (5.0 / 3.0) * r2) * np.exp(-s5)


def _safe_standardize_fit(X: np.ndarray):
    """Compute mean and physically valid scale without dividing zero-variance columns by 1e-6."""
    x_mean = X.mean(axis=0)
    raw_std = X.std(axis=0)
    fallback = PHYS_FALLBACK_SCALES[: X.shape[1]] if X.shape[1] <= len(PHYS_FALLBACK_SCALES) else np.ones(X.shape[1])
    x_std = np.where(raw_std > 1e-3, raw_std, fallback)
    return x_mean, x_std


@dataclass
class SurrogateMetrics:
    name: str
    cv_rmse: float
    cv_nlpd: float
    cv_picp95: float
    ood_dk_rmse: float
    ood_dk_nlpd: float
    ood_dk_picp95: float
    x52_to_x70_rmse: float
    x52_to_x70_nlpd: float
    x52_to_x70_picp95: float
    x70_to_x52_rmse: float
    freq_1to01_rmse: float


class PurePhysicsPrior:
    """Paper 6 analytical Damkohler Modified Paris' Law baseline (zero GP residual)."""

    def __init__(self):
        self.sn2: float = 0.04

    def fit(self, X: np.ndarray, y: np.ndarray, prior_mean: np.ndarray, **_kwargs):
        r = np.asarray(y, dtype=float) - np.asarray(prior_mean, dtype=float)
        self.sn2 = float(max(np.mean(r * r), 1e-4))
        return self

    def predict(self, X: np.ndarray, prior_mean: np.ndarray, include_noise: bool = True):
        mu = np.asarray(prior_mean, dtype=float).copy()
        sd = np.full_like(mu, np.sqrt(self.sn2) if include_noise else 1e-6)
        return mu, sd, np.zeros_like(mu)


class PhysicsInformedGP:
    """Exact Cholesky ARD Matern-5/2 GP with configurable mean function.

    mean_mode:
      - 'physics': Paper 6 Damkohler Modified Paris' Law prior mean (PI-GP)
      - 'linear' : Ridge-stabilized log-linear mean m(x) = b0 + b^T x_s (Paris-trend GP)
      - 'constant': Constant sample-mean prior (Black-Box GP)
    """

    def __init__(self, physics_informed: bool = True, mean_mode: str | None = None):
        if mean_mode is None:
            self.mean_mode = "physics" if physics_informed else "constant"
        else:
            self.mean_mode = mean_mode
        self.physics_informed = self.mean_mode == "physics"
        self.X_train: np.ndarray | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_offset: float = 0.0
        self.beta_lin: np.ndarray | None = None
        self.ell: np.ndarray | None = None
        self.sf2: float = 0.25
        self.sn2: float = 0.01
        self.cho = None
        self.alpha: np.ndarray | None = None

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.x_mean) / self.x_std

    def _eval_mean(self, Xs: np.ndarray, prior_mean: np.ndarray | None) -> np.ndarray:
        if self.mean_mode == "physics" and prior_mean is not None:
            return np.asarray(prior_mean, dtype=float)
        if self.mean_mode == "linear":
            return self.y_offset + Xs @ self.beta_lin
        return np.full(Xs.shape[0], self.y_offset, dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray, prior_mean: np.ndarray | None = None, n_restarts: int = 5, seed: int = 42):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.x_mean, self.x_std = _safe_standardize_fit(X)
        Xs = self._standardize(X)
        self.X_train = Xs

        n, d = Xs.shape
        if self.mean_mode == "physics" and prior_mean is not None:
            self.y_offset = 0.0
            self.beta_lin = np.zeros(d)
            target = y - np.asarray(prior_mean, dtype=float)
        elif self.mean_mode == "linear":
            self.y_offset = float(np.mean(y))
            yc = y - self.y_offset
            # Slight ridge penalty keeps zero-variance columns at zero slope cleanly
            self.beta_lin = np.linalg.solve(Xs.T @ Xs + 1e-3 * np.eye(d), Xs.T @ yc)
            target = yc - Xs @ self.beta_lin
        else:
            self.y_offset = float(np.mean(y))
            self.beta_lin = np.zeros(d)
            target = y - self.y_offset

        # Weakly informative MAP-II log-normal prior on lengthscales (centers unidentifiable
        # zero-variance dimensions smoothly at ell = 1.5 instead of arbitrary random draws)
        log_ell_prior = np.log(1.5)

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
            nll = 0.5 * float(target @ alpha) + 0.5 * logdet + 0.5 * n * np.log(2.0 * np.pi)
            # Mild MAP-II prior on log-lengthscales (sigma = 1.2) and noise floor
            reg = 0.5 * float(np.sum(((theta[:d] - log_ell_prior) / 1.2) ** 2))
            return nll + reg

        bounds = [(-1.2, 3.0)] * d + [(-3.0, 1.5), (-3.5, 0.5)]
        rng = np.random.default_rng(seed)
        best_val = np.inf
        best_theta = None
        inits = [np.r_[np.full(d, log_ell_prior), -0.8, -2.2]]
        for _ in range(n_restarts - 1):
            inits.append(np.r_[rng.uniform(-0.3, 1.8, size=d), rng.uniform(-1.5, 0.3), rng.uniform(-2.8, -1.2)])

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
        """Return (mean, std_total, std_epistemic) of log10(da/dN [mm/cycle])."""
        Xs = self._standardize(np.asarray(X, dtype=float))
        Ks = _matern52_ard(Xs, self.X_train, self.ell, self.sf2)
        res_mean = Ks @ self.alpha
        v = cho_solve(self.cho, Ks.T, check_finite=False)
        var_epi = np.maximum(self.sf2 - np.sum(Ks * v.T, axis=1), 1e-10)
        var_tot = var_epi + (self.sn2 if include_noise else 0.0)
        mu = self._eval_mean(Xs, prior_mean) + res_mean
        return mu, np.sqrt(var_tot), np.sqrt(var_epi)


class PhysicsInformedMLPEnsemble:
    """5-member heteroscedastic Physics-Informed Residual MLP Ensemble (pure NumPy/SciPy).

    Each member learns residual r(x) = y - m_phys(x) and log-variance via analytic-gradient
    L-BFGS-B minimization of Gaussian negative log-likelihood + L2 weight decay (matching
    src/pinn_ensemble.py for CPU-reproducible benchmarking without GPU dependencies).
    """

    def __init__(self, n_members: int = 5, n_hidden: int = 10, l2: float = 0.06):
        self.n_members = n_members
        self.n_hidden = n_hidden
        self.l2 = l2
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.members: list[np.ndarray] = []

    def _unpack(self, w: np.ndarray, d: int):
        h = self.n_hidden
        i0 = d * h
        W1 = w[:i0].reshape(d, h)
        b1 = w[i0 : i0 + h]
        i1 = i0 + h
        W2 = w[i1 : i1 + h * 2].reshape(h, 2)
        b2 = w[i1 + h * 2 : i1 + h * 2 + 2]
        return W1, b1, W2, b2

    def _forward(self, Xs: np.ndarray, w: np.ndarray):
        W1, b1, W2, b2 = self._unpack(w, Xs.shape[1])
        z1 = Xs @ W1 + b1
        a1 = np.tanh(z1)
        out = a1 @ W2 + b2
        mu = out[:, 0]
        lv = np.clip(out[:, 1], -5.5, 0.5)
        return mu, lv, a1, out[:, 1]

    def fit(self, X: np.ndarray, y: np.ndarray, prior_mean: np.ndarray, seed: int = 42, **_kwargs):
        X = np.asarray(X, dtype=float)
        r = np.asarray(y, dtype=float) - np.asarray(prior_mean, dtype=float)
        self.x_mean, self.x_std = _safe_standardize_fit(X)
        Xs = (X - self.x_mean) / self.x_std
        n, d = Xs.shape
        h = self.n_hidden
        n_params = d * h + h + h * 2 + 2

        self.members = []
        rng = np.random.default_rng(seed)

        def loss_and_grad(w, idx):
            Xb = Xs[idx]
            rb = r[idx]
            nb = len(idx)
            W1, b1, W2, b2 = self._unpack(w, d)
            a1 = np.tanh(Xb @ W1 + b1)
            out = a1 @ W2 + b2
            mu = out[:, 0]
            raw_lv = out[:, 1]
            lv = np.clip(raw_lv, -5.5, 0.5)
            inv_v = np.exp(-lv)
            err = mu - rb
            nll = 0.5 * np.mean(inv_v * (err * err) + lv)
            reg = 0.5 * self.l2 * (np.sum(W1 * W1) + np.sum(W2 * W2)) / nb
            loss = float(nll + reg)

            d_mu = (inv_v * err) / nb
            d_lv = (0.5 * (1.0 - inv_v * err * err) * ((raw_lv > -5.5) & (raw_lv < 0.5))) / nb
            d_out = np.column_stack([d_mu, d_lv])
            gW2 = a1.T @ d_out + (self.l2 / nb) * W2
            gb2 = np.sum(d_out, axis=0)
            da1 = d_out @ W2.T
            dz1 = da1 * (1.0 - a1 * a1)
            gW1 = Xb.T @ dz1 + (self.l2 / nb) * W1
            gb1 = np.sum(dz1, axis=0)
            grad = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])
            return loss, grad

        for m in range(self.n_members):
            # Mild bootstrap diversity + random initialization (Lakshminarayanan et al. 2017)
            idx = np.arange(n) if m == 0 else rng.choice(n, size=n, replace=True)
            w0 = rng.normal(0.0, 0.25, size=n_params)
            w0[-1] = -3.0  # start near small residual variance
            res = minimize(loss_and_grad, w0, args=(idx,), jac=True, method="L-BFGS-B", options={"maxiter": 180})
            self.members.append(res.x.copy())
        return self

    def predict(self, X: np.ndarray, prior_mean: np.ndarray, include_noise: bool = True):
        Xs = (np.asarray(X, dtype=float) - self.x_mean) / self.x_std
        mus = []
        v_ales = []
        for w in self.members:
            mu, lv, _, _ = self._forward(Xs, w)
            mus.append(mu)
            v_ales.append(np.exp(lv))
        mus = np.stack(mus, axis=0)
        v_ales = np.stack(v_ales, axis=0)
        mu_ens = np.asarray(prior_mean, dtype=float) + mus.mean(axis=0)
        var_epi = mus.var(axis=0) + 1e-6
        var_ale = v_ales.mean(axis=0)
        var_tot = var_epi + (var_ale if include_noise else 0.0)
        return mu_ens, np.sqrt(var_tot), np.sqrt(var_epi)


def _eval_preds(y_true: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    err = y_true - mu
    rmse = float(np.sqrt(np.mean(err ** 2)))
    picp = float(np.mean(np.abs(err) <= 1.96 * sd))
    nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * sd ** 2) + 0.5 * (err / sd) ** 2))
    return rmse, nlpd, picp


def benchmark_surrogates(df: pd.DataFrame | None = None):
    """Run all 5 models across 5 rigorous interpolation & OOD generalization splits."""
    if df is None:
        df = load_nist_dataset()
    X = df[FEATURE_COLS].values
    y = df["log10_y"].values
    prior = df["log10_prior"].values

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(df))
    folds = np.array_split(perm, 5)

    # OOD splits
    tr_dk = df["dK"].values <= 18.0
    te_dk = df["dK"].values > 21.0
    tr_52 = df["grade"].values == "X52"
    te_70 = ~tr_52
    tr_70 = df["grade"].values == "X70"
    te_52 = ~tr_70
    te_f01 = (df["grade"].values == "X70") & (df["freq_Hz"].values < 0.5)
    tr_f01 = ~te_f01

    model_specs = [
        ("Pure Physics Prior (Paper 6)", lambda: PurePhysicsPrior()),
        ("Physics-Informed GP (PI-GP)", lambda: PhysicsInformedGP(mean_mode="physics")),
        ("PI-Residual MLP Ensemble", lambda: PhysicsInformedMLPEnsemble(n_members=5, n_hidden=10, l2=0.06)),
        ("Log-Linear-Mean GP (Paris)", lambda: PhysicsInformedGP(mean_mode="linear")),
        ("Black-Box GP (Const. Mean)", lambda: PhysicsInformedGP(mean_mode="constant")),
    ]

    results = []
    fitted = {}
    for label, ctor in model_specs:
        # 1. 5-fold CV
        preds = np.zeros(len(df))
        stds = np.zeros(len(df))
        for k in range(5):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            m = ctor().fit(X[tr], y[tr], prior[tr], n_restarts=4, seed=100 + k)
            mu, sd, _ = m.predict(X[te], prior[te], include_noise=True)
            preds[te] = mu
            stds[te] = sd
        cv_rmse, cv_nlpd, cv_picp = _eval_preds(y, preds, stds)

        # 2. High-dK OOD extrapolation
        m_dk = ctor().fit(X[tr_dk], y[tr_dk], prior[tr_dk], n_restarts=5, seed=77)
        mu_dk, sd_dk, _ = m_dk.predict(X[te_dk], prior[te_dk], include_noise=True)
        dk_rmse, dk_nlpd, dk_picp = _eval_preds(y[te_dk], mu_dk, sd_dk)

        # 3. Blind grade transfer X52 -> X70
        m_52 = ctor().fit(X[tr_52], y[tr_52], prior[tr_52], n_restarts=5, seed=77)
        mu_70, sd_70, _ = m_52.predict(X[te_70], prior[te_70], include_noise=True)
        g52_rmse, g52_nlpd, g52_picp = _eval_preds(y[te_70], mu_70, sd_70)

        # 4. Reverse blind grade transfer X70 -> X52
        m_70 = ctor().fit(X[tr_70], y[tr_70], prior[tr_70], n_restarts=5, seed=77)
        mu_52, sd_52, _ = m_70.predict(X[te_52], prior[te_52], include_noise=True)
        g70_rmse, _, _ = _eval_preds(y[te_52], mu_52, sd_52)

        # 5. Frequency extrapolation (1 Hz & Air -> 0.1 Hz X70 H2)
        m_fr = ctor().fit(X[tr_f01], y[tr_f01], prior[tr_f01], n_restarts=5, seed=77)
        mu_fr, sd_fr, _ = m_fr.predict(X[te_f01], prior[te_f01], include_noise=True)
        fr_rmse, _, _ = _eval_preds(y[te_f01], mu_fr, sd_fr)

        results.append(SurrogateMetrics(
            name=label,
            cv_rmse=cv_rmse,
            cv_nlpd=cv_nlpd,
            cv_picp95=cv_picp,
            ood_dk_rmse=dk_rmse,
            ood_dk_nlpd=dk_nlpd,
            ood_dk_picp95=dk_picp,
            x52_to_x70_rmse=g52_rmse,
            x52_to_x70_nlpd=g52_nlpd,
            x52_to_x70_picp95=g52_picp,
            x70_to_x52_rmse=g70_rmse,
            freq_1to01_rmse=fr_rmse,
        ))
        fitted[label] = ctor().fit(X, y, prior, n_restarts=6, seed=42)

    return results, fitted, df
