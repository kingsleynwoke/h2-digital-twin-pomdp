"""Optional PyTorch Physics-Informed Residual Deep Ensemble (for Google Colab GPU benchmark).

Learns the residual log10(da/dN) - m_phys(x) with an M-member heteroscedastic neural ensemble
(Gaussian NLL loss) so users on Google Colab GPU can benchmark Deep Ensembles directly
against the exact Cholesky Physics-Informed Gaussian Process (PI-GP) in src/surrogate.py.
"""
from __future__ import annotations

import numpy as np


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def fit_and_eval_pinn_ensemble(X_tr, y_tr, prior_tr, X_te, prior_te, n_members: int = 5, epochs: int = 400, lr: float = 3e-3, seed: int = 42):
    """Train an M-member PyTorch heteroscedastic Physics-Informed Residual MLP ensemble."""
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from src.surrogate import _safe_standardize_fit
    x_mean, x_std = _safe_standardize_fit(np.asarray(X_tr, dtype=float))
    Xs_tr = torch.tensor((X_tr - x_mean) / x_std, dtype=torch.float32, device=device)
    r_tr = torch.tensor(y_tr - prior_tr, dtype=torch.float32, device=device).unsqueeze(1)
    Xs_te = torch.tensor((X_te - x_mean) / x_std, dtype=torch.float32, device=device)

    d = X_tr.shape[1]
    preds_mu = []
    preds_var = []

    for m in range(n_members):
        torch.manual_seed(seed + 17 * m)
        net = nn.Sequential(
            nn.Linear(d, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 2),  # [residual_mean, log_var]
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            out = net(Xs_tr)
            mu = out[:, :1]
            log_var = torch.clamp(out[:, 1:], -6.0, 1.5)
            # Gaussian NLL loss + slight L2 residual regularization toward physics prior
            loss = 0.5 * torch.mean(torch.exp(-log_var) * ((r_tr - mu) ** 2) + log_var) + 1e-3 * torch.mean(mu ** 2)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            out_te = net(Xs_te)
            preds_mu.append(out_te[:, 0].cpu().numpy())
            preds_var.append(np.exp(np.clip(out_te[:, 1].cpu().numpy(), -6.0, 1.5)))

    mus = np.stack(preds_mu, axis=0)
    vars_ale = np.stack(preds_var, axis=0)
    ens_mean = prior_te + mus.mean(axis=0)
    var_epi = mus.var(axis=0)
    var_ale = vars_ale.mean(axis=0)
    return ens_mean, np.sqrt(var_epi + var_ale), np.sqrt(var_epi)
