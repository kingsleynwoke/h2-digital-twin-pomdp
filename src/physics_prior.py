"""Exact multiscale physics priors linking Paper 6 (Modified Paris' Law),
Paper 1 (persistent flaw detectability frailty), and Paper 3 (2-axis X65/X52 pipe FAD).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr


# Paper 6 calibrated Modified Paris' Law parameters (Nwokebirinwa & Peschka, 2026)
PAPER6_MOD_PARIS = {
    "dK_pivot": 18.0,
    "log10_Cpiv_air": -4.109,
    "dlog10_Csat": 1.136,
    "Pi_crit": 2.222,
    "hill_k": 0.450,
    "m_air": 1.944,
    "dm_sat": 0.216,
    "n_eff": 1.98,
}

# API 5L steel presets matching Paper 6 (Table 1) and Paper 3 (X65)
STEEL_PRESETS = {
    "X52": {"sigma_y0": 380.0, "sigma_u": 460.0, "D_L": 1.27e-2, "K_mat_med": 100.0},
    "X65": {"sigma_y0": 450.0, "sigma_u": 531.0, "D_L": 9.50e-3, "K_mat_med": 100.0},
    "X70": {"sigma_y0": 510.0, "sigma_u": 570.0, "D_L": 6.40e-3, "K_mat_med": 100.0},
}


@dataclass(frozen=True)
class PipeSpec:
    """Transmission pipeline geometry and operating specification."""
    grade: str = "X65"
    diameter_m: float = 0.610      # 24-inch OD (Paper 3)
    wall_m: float = 0.0159         # 15.9 mm wall
    p_max_MPa: float = 10.0
    p_min_MPa: float = 5.0
    cycles_per_year: float = 1460.0
    ramp_freq_Hz: float = 1.0 / 21600.0  # 6-hourly diurnal ramp (4.63e-5 Hz)

    @property
    def hoop_max_MPa(self) -> float:
        return self.p_max_MPa * self.diameter_m / (2.0 * self.wall_m)

    @property
    def R_ratio(self) -> float:
        return self.p_min_MPa / self.p_max_MPa


def abel_noble_fugacity(p_H2_MPa: np.ndarray | float, T_K: float = 293.15) -> np.ndarray:
    """Abel-Noble gaseous H2 fugacity in MPa (San Marchi / Bortot)."""
    p = np.asarray(p_H2_MPa, dtype=float)
    return p * np.exp(15.84e-6 * (p * 1e6) / (8.314 * T_K))


def damkohler_number(dK_MPa_sqrtm, freq_Hz, sigma_y_MPa: float = 450.0, D_L_mm2_s: float = 1.27e-2):
    """Crack-tip Damkohler number Pi = D_L / (f * r_p^2) from Paper 6."""
    dK = np.maximum(np.asarray(dK_MPa_sqrtm, dtype=float), 1e-6)
    f = np.maximum(np.asarray(freq_Hz, dtype=float), 1e-12)
    # r_p in mm: dK [MPa sqrt(m)] * sqrt(1000) -> MPa sqrt(mm)
    r_p = np.maximum((1.0 / (3.0 * np.pi)) * (((dK * np.sqrt(1000.0)) / (2.0 * sigma_y_MPa)) ** 2), 1e-6)
    return D_L_mm2_s / (f * (r_p ** 2))


def bs7910_air_dadN_mm(dK_MPa_sqrtm) -> np.ndarray:
    """BS 7910 two-stage ferritic steel in-air mean curve [mm/cycle]."""
    dK = np.maximum(np.asarray(dK_MPa_sqrtm, dtype=float), 1e-6)
    x = dK * np.sqrt(1000.0)
    return np.where(x < 196.0, 4.80e-18 * (x ** 5.10), 5.86e-13 * (x ** 2.88))


def asme_cc2938_dadN_mm(dK_MPa_sqrtm, R_ratio=0.5, p_H2_MPa=10.0) -> np.ndarray:
    """ASME CC 2938 / Bortot fugacity-scaled H2 fatigue crack growth rate [mm/cycle]."""
    dK = np.maximum(np.asarray(dK_MPa_sqrtm, dtype=float), 1e-6)
    R = np.clip(np.asarray(R_ratio, dtype=float), 0.0, 0.95)
    air = bs7910_air_dadN_mm(dK)
    fug = abel_noble_fugacity(p_H2_MPa)
    g1 = 3.5e-11 * ((1.0 + 0.4286 * R) / (1.0 - R)) * (dK ** 6.5) * np.sqrt(np.maximum(fug, 0.0) / 211.0)
    g2 = 1.5e-8 * ((1.0 + 2.0 * R) / (1.0 - R)) * (dK ** 3.66)
    return np.maximum(air, np.minimum(g1, g2))


def paper6_modified_paris_dadN_mm(
    dK_MPa_sqrtm,
    freq_Hz,
    p_H2_MPa: float = 5.5,
    R_ratio: float = 0.5,
    grade: str = "X52",
) -> np.ndarray:
    """Physics prior da/dN [mm/cycle] combining Paper 6's Damkohler kinetics with Sieverts scaling."""
    dK = np.maximum(np.asarray(dK_MPa_sqrtm, dtype=float), 1e-6)
    preset = STEEL_PRESETS[grade]
    air = bs7910_air_dadN_mm(dK)
    if np.all(np.asarray(p_H2_MPa) <= 0.0):
        return air

    Pi = damkohler_number(dK, freq_Hz, sigma_y_MPa=preset["sigma_y0"], D_L_mm2_s=preset["D_L"])
    p6 = PAPER6_MOD_PARIS
    s = (Pi ** p6["hill_k"]) / ((Pi ** p6["hill_k"]) + (p6["Pi_crit"] ** p6["hill_k"]))

    # Smooth log-rate Damkohler interpolation between BS 7910 air and fugacity-scaled CC 2938 envelope
    h2_sat = asme_cc2938_dadN_mm(dK, R_ratio=R_ratio, p_H2_MPa=p_H2_MPa)
    return air * ((h2_sat / np.maximum(air, 1e-30)) ** s)


def newman_raju_pipe_sif(a_m, c_m, hoop_MPa, diameter_m: float = 0.610, wall_m: float = 0.0159):
    """Wide-plate Newman-Raju + Folias/Kiefner bulging SIF (K_a, K_c, M_s) from Paper 3."""
    a = np.asarray(a_m, dtype=float)
    c = np.asarray(c_m, dtype=float)
    r = np.minimum(1.0, a / np.maximum(c, 1e-9))
    x = np.clip(a / wall_m, 1e-6, 0.98)
    x2 = x * x
    z = 4.0 * c * c / ((diameter_m - wall_m) * wall_m)
    mt = np.where(z <= 50.0, np.sqrt(np.maximum(1.0 + 0.6275 * z - 0.003375 * z * z, 1.0)), 0.032 * z + 3.3)
    ms = (1.0 - x / mt) / (1.0 - x)
    poly = (
        (1.13 - 0.09 * r)
        + (-0.54 + 0.89 / (0.2 + r)) * x2
        + (0.5 - 1.0 / (0.65 + r) + 14.0 * ((1.0 - r) ** 24)) * x2 * x2
    )
    k_unit = poly * np.sqrt(np.pi * a / (1.0 + 1.464 * (r ** 1.65))) * ms
    k_a = hoop_MPa * k_unit
    k_c = k_a * np.sqrt(r) * (1.1 + 0.35 * x2)
    return k_a, k_c, ms


def bs7910_fad_margin(a_m, c_m, hoop_MPa, K_mat_MPa_sqrtm, sigma_y_MPa, diameter_m=0.610, wall_m=0.0159):
    """Positive inside safe BS 7910 FAD & a < 0.8t envelope; <= 0 means limit state reached."""
    k_a, _, ms = newman_raju_pipe_sif(a_m, c_m, hoop_MPa, diameter_m, wall_m)
    lr = hoop_MPa * ms / sigma_y_MPa
    mu = np.minimum(207.0 / sigma_y_MPa, 0.6)
    lim = (1.0 + 531.0 / 448.0) / 2.0
    fad = (0.3 + 0.7 * np.exp(-mu * (lr ** 6))) / np.sqrt(1.0 + 0.5 * lr * lr) - k_a / K_mat_MPa_sqrtm
    depth_m = 0.8 * wall_m - np.asarray(a_m, dtype=float)
    return np.minimum(np.minimum(fad, (lim - lr) / lim), depth_m / wall_m)


def emat_pod(a_m, c_m, frailty_eta=0.0, a_star_mm: float = 3.18, L_star_mm: float = 40.0, s: float = 0.4, z: float = 1.2816):
    """EMAT 2D POD surface with Paper 1's persistent flaw-level log-odds frailty shift eta.

    When frailty_eta == 0, recovers Paper 3's exact independent EMAT POD (81% joint at a*, L*).
    Negative frailty_eta represents a persistently hard-to-detect flaw (e.g., tight closure or orientation).
    """
    a_mm = np.maximum(np.asarray(a_m, dtype=float) * 1000.0, 1e-6)
    L_mm = np.maximum(np.asarray(c_m, dtype=float) * 2000.0, 1e-6)
    eta = np.asarray(frailty_eta, dtype=float)
    return ndtr(np.log(a_mm / a_star_mm) / s + z + eta) * ndtr(np.log(L_mm / L_star_mm) / s + z + eta)
