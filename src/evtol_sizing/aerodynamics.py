"""3D finite-wing, slotted-flap, stopped-rotor polars and Glauert rotor-to-wing transition power."""

from __future__ import annotations

import numpy as np

from .atmosphere import G0, isa_atmosphere

AR_WING: float = 8.0
E_OSWALD_CLEAN: float = 0.84
CD0_AIRFRAME_CLEAN: float = 0.0210
DCD0_STOPPED_ROTORS: float = 0.0045


def wing_drag_polar(
    cl: float | np.ndarray,
    flap_deg: float = 0.0,
    stopped_rotors: bool = True,
    ar_wing: float = AR_WING,
) -> float | np.ndarray:
    """Compute 3D aircraft drag coefficient including profile camber shift, flaps, and stopped lift rotors."""
    cd0 = CD0_AIRFRAME_CLEAN + (DCD0_STOPPED_ROTORS if stopped_rotors else 0.0)
    if abs(flap_deg) < 1e-6:
        e_eff = E_OSWALD_CLEAN
        cl_shift = 0.35
        k_visc = 0.0035
    elif abs(flap_deg - 15.0) < 1e-6:
        cd0 += 0.0120
        e_eff = 0.79
        cl_shift = 0.75
        k_visc = 0.0045
    else:
        cd0 += 0.0280
        e_eff = 0.74
        cl_shift = 1.15
        k_visc = 0.0060
    cd_prof = k_visc * (cl - cl_shift) ** 2
    cd_ind = (cl**2) / (np.pi * ar_wing * e_eff)
    return cd0 + cd_prof + cd_ind


def compute_transition_power_curve(
    m0_kg: float,
    s_m2: float,
    a_disk_m2: float,
    v_grid_ms: np.ndarray | None = None,
    h_m: float = 450.0,
    v_handoff_ms: float = 38.0,
    eta_elec_chain: float = 0.9027375,
    eta_prop_cruise: float = 0.82,
    k_int_hover: float = 1.045,
) -> dict[str, np.ndarray]:
    """Compute electrical bus power [kW] across hover, Glauert blown transition, and wing-borne cruise."""
    if v_grid_ms is None:
        v_grid_ms = np.linspace(0.0, 72.0, 145)
    rho_cr = isa_atmosphere(h_m)["rho"]
    w_n = m0_kg * G0
    w_wing_share = np.clip((v_grid_ms / v_handoff_ms) ** 2, 0.0, 1.0)
    t_rot_v = w_n * (1.0 - w_wing_share)

    v_tip_nom = 190.0
    sigma_rot = 0.115
    cd0_blade = 0.012
    p_prof_0_kw = ((sigma_rot * cd0_blade / 8.0) * rho_cr * a_disk_m2 * (v_tip_nom**3)) / eta_elec_chain / 1e3

    p_blend = np.zeros_like(v_grid_ms, dtype=float)
    for idx, vv in enumerate(v_grid_ms):
        if vv < v_handoff_ms:
            t_r = t_rot_v[idx]
            v_h_local = np.sqrt(max(t_r / (2.0 * rho_cr * a_disk_m2), 0.0))
            v_i = v_h_local if vv < 1e-3 else (v_h_local**2) / np.hypot(vv, v_h_local)
            mu_adv = vv / v_tip_nom
            rpm_scale = 1.0 - 0.55 * (vv / v_handoff_ms) ** 3
            p_ind_kw = (k_int_hover * t_r * v_i) / (0.86 * eta_elec_chain) / 1e3
            p_prof_kw = p_prof_0_kw * (rpm_scale**3) * (1.0 + 4.65 * (mu_adv**2))
            cl_t = 2.0 * (w_n * w_wing_share[idx]) / max(rho_cr * vv**2 * s_m2, 1.0)
            d_t = 0.5 * rho_cr * vv**2 * s_m2 * float(wing_drag_polar(min(cl_t, 1.8), 15.0, False))
            p_blend[idx] = p_ind_kw + p_prof_kw + (d_t * vv) / (eta_prop_cruise * eta_elec_chain) / 1e3
        else:
            cl_t = 2.0 * w_n / (rho_cr * vv**2 * s_m2)
            p_blend[idx] = (
                0.5 * rho_cr * vv**3 * s_m2 * float(wing_drag_polar(cl_t, 0.0, True))
            ) / (eta_prop_cruise * eta_elec_chain) / 1e3

    return {"V_ms": v_grid_ms, "P_elec_kw": p_blend, "wing_lift_share": w_wing_share}
