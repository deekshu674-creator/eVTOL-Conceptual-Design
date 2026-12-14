"""International Standard Atmosphere (ISA) troposphere model with Sutherland viscosity."""

from __future__ import annotations

import numpy as np

G0: float = 9.80665


def isa_atmosphere(h_m: float, delta_t_k: float = 0.0) -> dict[str, float]:
    """Compute ISA thermodynamic properties and dynamic viscosity at geometric altitude ``h_m`` [m]."""
    t0, p0, lapse, r_gas = 288.15, 101325.0, 0.0065, 287.058
    h_clamped = float(max(0.0, min(h_m, 11000.0)))
    t_std = t0 - lapse * h_clamped
    p = p0 * (t_std / t0) ** (G0 / (lapse * r_gas))
    t_actual = t_std + float(delta_t_k)
    rho = p / (r_gas * t_actual)
    a_ms = float(np.sqrt(1.4 * r_gas * t_actual))
    mu = float(1.458e-6 * (t_actual**1.5) / (t_actual + 110.4))
    return {"T_K": float(t_actual), "p_Pa": float(p), "rho": float(rho), "a_ms": a_ms, "mu": mu}
