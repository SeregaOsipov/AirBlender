"""Rutgers ROMS vertical s-coordinate transforms (`Vtransform=1, 2`; `Vstretching=2, 4`)."""
from __future__ import annotations

import numpy as np


def compute_roms_stretching(
    n_levels: int,
    *,
    vtransform: int = 2,
    vstretching: int = 4,
    theta_s: float = 7.0,
    theta_b: float = 2.0,
    tcline: float = 25.0,
    hmin: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute `(s_rho, s_w, Cs_r, Cs_w, hc)` matching Rutgers ROMS `set_scoord.F`."""
    n = int(n_levels)
    if n < 2:
        raise ValueError(f"n_levels must be >= 2, got {n}")
    vt = int(vtransform)
    vs = int(vstretching)
    if vt not in (1, 2):
        raise ValueError(f"Unsupported Vtransform={vt}; expected 1 or 2")
    if vs not in (1, 2, 4):
        raise ValueError(f"Unsupported Vstretching={vs}; expected 1, 2, or 4")

    s_w = np.linspace(-1.0, 0.0, n + 1, dtype=np.float64)
    s_rho = -1.0 + (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    hc = float(tcline) if vt == 2 else min(float(hmin), float(tcline))

    def _stretch(s: np.ndarray) -> np.ndarray:
        if vs == 4:
            if theta_s > 0.0:
                csur = (1.0 - np.cosh(theta_s * s)) / (np.cosh(theta_s) - 1.0)
            else:
                csur = -(s**2)
            if theta_b > 0.0:
                return (np.exp(theta_b * csur) - 1.0) / (1.0 - np.exp(-theta_b))
            return csur
        if vs == 2:
            a_coef = 1.0
            b_coef = 1.0
            if theta_s > 0.0:
                csur = (1.0 - np.cosh(theta_s * s)) / (np.cosh(theta_s) - 1.0)
                if theta_b > 0.0:
                    cbot = -1.0 + np.sinh(theta_b * (s + 1.0)) / np.sinh(theta_b)
                    weight = (s + 1.0) ** a_coef * (
                        1.0 + (a_coef / b_coef) * (1.0 - (s + 1.0) ** b_coef)
                    )
                    return weight * csur + (1.0 - weight) * cbot
                return csur
            return s
        # Vstretching == 1 (Song & Haidvogel 1994)
        if theta_s > 0.0:
            cff1 = 1.0 / np.sinh(theta_s)
            cff2 = 0.5 / np.tanh(0.5 * theta_s)
            return (1.0 - theta_b) * cff1 * np.sinh(theta_s * s) + theta_b * (
                cff2 * np.tanh(theta_s * (s + 0.5)) - 0.5
            )
        return s

    cs_w = _stretch(s_w)
    cs_r = _stretch(s_rho)
    cs_w[0] = -1.0
    cs_w[-1] = 0.0
    return s_rho, s_w, cs_r, cs_w, hc


def compute_depths_and_hz(
    h: np.ndarray,
    zeta: np.ndarray,
    hc: float,
    s_rho: np.ndarray,
    s_w: np.ndarray,
    cs_r: np.ndarray,
    cs_w: np.ndarray,
    *,
    vtransform: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(z_rho, z_w, Hz)` in meters (negative downward) on shape `(N, ...)`."""
    h_arr = np.asarray(h, dtype=np.float64)
    z0_arr = np.asarray(zeta, dtype=np.float64)
    vt = int(vtransform)

    s_r = s_rho[:, None, None] if h_arr.ndim == 2 else s_rho[:, None]
    c_r = cs_r[:, None, None] if h_arr.ndim == 2 else cs_r[:, None]
    s_w_b = s_w[:, None, None] if h_arr.ndim == 2 else s_w[:, None]
    c_w_b = cs_w[:, None, None] if h_arr.ndim == 2 else cs_w[:, None]

    h_safe = np.maximum(h_arr, 0.1)[None, ...]
    z0_b = z0_arr[None, ...]

    if vt == 2:
        s_rho_term = (hc * s_r + h_safe * c_r) / (hc + h_safe)
        s_w_term = (hc * s_w_b + h_safe * c_w_b) / (hc + h_safe)
        z_rho = z0_b + (z0_b + h_safe) * s_rho_term
        z_w = z0_b + (z0_b + h_safe) * s_w_term
    elif vt == 1:
        z_r0 = hc * (s_r - c_r) + h_safe * c_r
        z_w0 = hc * (s_w_b - c_w_b) + h_safe * c_w_b
        z_rho = z_r0 + z0_b * (1.0 + z_r0 / h_safe)
        z_w = z_w0 + z0_b * (1.0 + z_w0 / h_safe)
    else:
        raise ValueError(f"Unsupported Vtransform={vt}")

    hz = np.maximum(z_w[1:] - z_w[:-1], 1e-4)
    return z_rho, z_w, hz
