"""Class-II composite mass estimation, 7-segment UAM energy budget, and coupled fixed-point sizing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq

from .aerodynamics import AR_WING, wing_drag_polar
from .atmosphere import G0, isa_atmosphere


@dataclass(frozen=True)
class UrbanLift4Config:
    """Design specification for the 5-seat (1 pilot + 4 pax) UrbanLift-4 Lift+Cruise eVTOL."""

    m_payload_kg: float = 500.0
    range_km: float = 60.0
    v_cruise_ms: float = 55.0
    h_cruise_m: float = 450.0
    dl_design_pa: float = 620.0
    ws_design_pa: float = 1300.0
    e_pack_wh_kg: float = 205.0
    dod_max: float = 0.80
    n_ult: float = 5.7
    n_lift_rotors: int = 6
    eta_inv: float = 0.975
    eta_mot: float = 0.940
    eta_gear_cable: float = 0.985
    fm_hover: float = 0.74
    eta_prop_cruise: float = 0.82
    k_int_hover: float = 1.045

    @property
    def eta_elec_chain(self) -> float:
        return self.eta_inv * self.eta_mot * self.eta_gear_cable


def class2_structural_and_systems_mass(
    m0_kg: float,
    s_m2: float,
    a_disk_m2: float,
    p_lift_kw: float,
    p_cruise_kw: float,
    cfg: UrbanLift4Config | None = None,
) -> dict[str, float]:
    """Dimensionally consistent SI adaptation of Raymer/Roskam Class-II composite & electric mass models."""
    cfg = cfg or UrbanLift4Config()
    w0_lb = m0_kg * 2.20462262
    s_ft2 = s_m2 * 10.7639104
    tc = 0.15
    lam = 0.45
    q_cr_psf = 0.5 * isa_atmosphere(cfg.h_cruise_m)["rho"] * (cfg.v_cruise_ms**2) * 0.0208854

    # Raymer Eq. 15.46 GA Wing (0.85 CFRP factor + 1.18 twin-boom torsion-box reinforcement)
    w_wing_lb = (
        0.036
        * (s_ft2**0.758)
        * (AR_WING**0.6)
        * (q_cr_psf**0.006)
        * (lam**0.04)
        * ((100.0 * tc) ** (-0.3))
        * ((cfg.n_ult * w0_lb) ** 0.49)
    )
    m_wing = (w_wing_lb / 2.20462262) * 0.85 * 1.18

    # Composite fuselage shell + 5 SC-VTOL crashworthy energy-attenuating seats & cabin structure
    l_ft, d_ft = 7.8 * 3.28084, 1.58 * 3.28084
    s_f_ft2 = np.pi * d_ft * l_ft * 0.84
    w_fuse_lb = (
        0.052
        * (s_f_ft2**1.086)
        * ((cfg.n_ult * w0_lb) ** 0.177)
        * (l_ft ** (-0.051))
        * (q_cr_psf**0.241)
    )
    m_fuselage = (w_fuse_lb / 2.20462262) * 0.88 + 75.0

    m_empennage = 0.022 * m0_kg
    m_gear = 0.038 * m0_kg
    m_motors_inv = (p_lift_kw + p_cruise_kw) / 5.5

    r_rot = np.sqrt(a_disk_m2 / (float(cfg.n_lift_rotors) * np.pi))
    m_rotors_booms = float(cfg.n_lift_rotors) * (5.2 * (r_rot**2.1)) + 2.0 * 7.5 + 0.028 * m0_kg
    m_avionics_hv_tms = 96.0 + 0.028 * m0_kg

    return {
        "wing_kg": float(m_wing),
        "fuselage_kg": float(m_fuselage),
        "empennage_kg": float(m_empennage),
        "landing_gear_kg": float(m_gear),
        "motors_inverters_kg": float(m_motors_inv),
        "rotors_booms_kg": float(m_rotors_booms),
        "avionics_hv_tms_kg": float(m_avionics_hv_tms),
    }


def evaluate_mission_energy(
    m0_kg: float,
    s_m2: float,
    a_disk_m2: float,
    range_km: float | None = None,
    v_cr: float | None = None,
    cfg: UrbanLift4Config | None = None,
) -> dict[str, Any]:
    """Evaluate 7-segment UAM ConOps electrical power and energy budget including SC-VTOL reserves."""
    cfg = cfg or UrbanLift4Config()
    range_km = cfg.range_km if range_km is None else float(range_km)
    v_cr = cfg.v_cruise_ms if v_cr is None else float(v_cr)

    w_n = m0_kg * G0
    rho_sl = isa_atmosphere(50.0)["rho"]
    rho_cr = isa_atmosphere(cfg.h_cruise_m)["rho"]

    p_ideal_hov = (cfg.k_int_hover * w_n) ** 1.5 / np.sqrt(2.0 * rho_sl * a_disk_m2)
    p_hov_elec_kw = float((p_ideal_hov / (cfg.fm_hover * cfg.eta_elec_chain)) / 1e3)
    p_lift_installed_kw = float(p_hov_elec_kw * (1.18**1.5))

    v_cl, roc = 42.0, 3.5
    rho_cl = isa_atmosphere(275.0)["rho"]
    cl_cl = 2.0 * w_n / (rho_cl * v_cl**2 * s_m2)
    cd_cl = float(wing_drag_polar(cl_cl, flap_deg=15.0, stopped_rotors=True))
    d_cl = 0.5 * rho_cl * v_cl**2 * s_m2 * cd_cl
    p_cl_elec_kw = float(((d_cl * v_cl + w_n * roc) / (cfg.eta_prop_cruise * cfg.eta_elec_chain)) / 1e3)
    t_cl_s = 350.0 / roc
    d_cl_km = (v_cl * t_cl_s) / 1e3

    t_desc_s = 115.0
    rod = -350.0 / t_desc_s
    d_desc = 0.5 * rho_cl * v_cl**2 * s_m2 * float(wing_drag_polar(cl_cl, flap_deg=0.0, stopped_rotors=True))
    p_desc_aero = max(d_desc * v_cl + w_n * rod, 4000.0)
    p_desc_elec_kw = float((p_desc_aero / (cfg.eta_prop_cruise * cfg.eta_elec_chain)) / 1e3)
    d_desc_km = (v_cl * t_desc_s) / 1e3

    t_tr_up_s = 60.0
    p_tr_up_kw = 0.90 * p_hov_elec_kw
    d_tr_up_km = (0.5 * v_cl * t_tr_up_s) / 1e3

    t_hov_to_s, t_hov_ld_s = 90.0, 90.0
    p_tr_dn_kw = 0.78 * p_hov_elec_kw
    d_tr_dn_km = (0.5 * v_cl * 45.0) / 1e3

    d_cr_km = max(range_km - (d_tr_up_km + d_cl_km + d_desc_km + d_tr_dn_km), 5.0)
    t_cr_s = (d_cr_km * 1e3) / v_cr
    cl_cr = float(2.0 * w_n / (rho_cr * v_cr**2 * s_m2))
    cd_cr = float(wing_drag_polar(cl_cr, flap_deg=0.0, stopped_rotors=True))
    ld_cr = cl_cr / cd_cr
    p_cr_elec_kw = float(((w_n * v_cr / ld_cr) / (cfg.eta_prop_cruise * cfg.eta_elec_chain)) / 1e3)
    p_cruise_installed_kw = float(max(p_cl_elec_kw * 1.15, p_cr_elec_kw * 1.35))

    v_grid = np.linspace(30.0, 65.0, 71)
    cl_g = 2.0 * w_n / (rho_cr * v_grid**2 * s_m2)
    cd_g = np.array([wing_drag_polar(c, 0.0, True) for c in cl_g])
    p_loit_grid = (0.5 * rho_cr * v_grid**3 * s_m2 * cd_g) / (cfg.eta_prop_cruise * cfg.eta_elec_chain) / 1e3
    idx_minp = int(np.argmin(p_loit_grid))
    v_min_p = float(v_grid[idx_minp])
    p_loit_kw = float(p_loit_grid[idx_minp])

    segments = [
        {"id": 1, "name": "Pad Takeoff & Hover", "dur_s": t_hov_to_s, "P_kw": p_hov_elec_kw, "E_kwh": p_hov_elec_kw * t_hov_to_s / 3600.0, "dist_km": 0.0, "h0": 0.0, "h1": 30.0, "v0": 0.0, "v1": 0.0},
        {"id": 2, "name": "Transition Climb", "dur_s": t_tr_up_s, "P_kw": p_tr_up_kw, "E_kwh": p_tr_up_kw * t_tr_up_s / 3600.0, "dist_km": d_tr_up_km, "h0": 30.0, "h1": 100.0, "v0": 0.0, "v1": v_cl},
        {"id": 3, "name": "Corridor Climb", "dur_s": t_cl_s, "P_kw": p_cl_elec_kw, "E_kwh": p_cl_elec_kw * t_cl_s / 3600.0, "dist_km": d_cl_km, "h0": 100.0, "h1": 450.0, "v0": v_cl, "v1": v_cl},
        {"id": 4, "name": "Wing-Borne Cruise", "dur_s": t_cr_s, "P_kw": p_cr_elec_kw, "E_kwh": p_cr_elec_kw * t_cr_s / 3600.0, "dist_km": d_cr_km, "h0": 450.0, "h1": 450.0, "v0": v_cr, "v1": v_cr},
        {"id": 5, "name": "Corridor Descent", "dur_s": t_desc_s, "P_kw": p_desc_elec_kw, "E_kwh": p_desc_elec_kw * t_desc_s / 3600.0, "dist_km": d_desc_km, "h0": 450.0, "h1": 100.0, "v0": v_cl, "v1": v_cl},
        {"id": 6, "name": "Transition & Pad Landing", "dur_s": t_hov_ld_s, "P_kw": p_tr_dn_kw, "E_kwh": p_tr_dn_kw * t_hov_ld_s / 3600.0, "dist_km": d_tr_dn_km, "h0": 100.0, "h1": 0.0, "v0": v_cl, "v1": 0.0},
        {
            "id": 7,
            "name": "Reserve (90s Hover + 15m Loiter)",
            "dur_s": 990.0,
            "P_kw": (p_hov_elec_kw * 90.0 + p_loit_kw * 900.0) / 990.0,
            "E_kwh": (p_hov_elec_kw * 90.0 + p_loit_kw * 900.0) / 3600.0,
            "dist_km": 0.0,
            "h0": 300.0,
            "h1": 300.0,
            "v0": v_min_p,
            "v1": v_min_p,
        },
    ]
    e_mission_kwh = float(sum(s["E_kwh"] for s in segments[:6]))
    e_reserve_kwh = float(segments[6]["E_kwh"])
    e_usable_kwh = e_mission_kwh + e_reserve_kwh
    e_pack_kwh = e_usable_kwh / cfg.dod_max

    return {
        "segments": segments,
        "E_mission_kwh": e_mission_kwh,
        "E_reserve_kwh": e_reserve_kwh,
        "E_usable_kwh": e_usable_kwh,
        "E_pack_kwh": e_pack_kwh,
        "P_hov_kw": p_hov_elec_kw,
        "P_cl_kw": p_cl_elec_kw,
        "P_cr_kw": p_cr_elec_kw,
        "P_loit_kw": p_loit_kw,
        "P_lift_inst_kw": p_lift_installed_kw,
        "P_cruise_inst_kw": p_cruise_installed_kw,
        "CL_cr": cl_cr,
        "CD_cr": cd_cr,
        "LD_cr": ld_cr,
        "V_minP": v_min_p,
    }


def solve_coupled_evtol_sizing(
    e_pack_whkg: float | None = None,
    m_payload: float | None = None,
    dl_pa: float | None = None,
    ws_pa: float | None = None,
    range_km: float | None = None,
    cfg: UrbanLift4Config | None = None,
) -> dict[str, Any]:
    """Solve coupled fixed-point MTOW, wing area, rotor disk area, and battery mass closure via Brent's method."""
    cfg = cfg or UrbanLift4Config()
    e_pack = cfg.e_pack_wh_kg if e_pack_whkg is None else float(e_pack_whkg)
    payload = cfg.m_payload_kg if m_payload is None else float(m_payload)
    dl = cfg.dl_design_pa if dl_pa is None else float(dl_pa)
    ws = cfg.ws_design_pa if ws_pa is None else float(ws_pa)
    rng = cfg.range_km if range_km is None else float(range_km)

    def mass_residual(m0_guess: float) -> float:
        w = m0_guess * G0
        s = w / ws
        a_disk = w / dl
        perf = evaluate_mission_energy(m0_guess, s, a_disk, range_km=rng, cfg=cfg)
        m_batt = (perf["E_pack_kwh"] * 1e3) / e_pack
        comp = class2_structural_and_systems_mass(
            m0_guess, s, a_disk, perf["P_lift_inst_kw"], perf["P_cruise_inst_kw"], cfg=cfg
        )
        return m0_guess - (sum(comp.values()) + m_batt + payload)

    m0_star = float(brentq(mass_residual, 1200.0, 12000.0))
    w_star = m0_star * G0
    s_star = w_star / ws
    b_star = float(np.sqrt(AR_WING * s_star))
    a_disk_star = w_star / dl
    r_rot_star = float(np.sqrt(a_disk_star / (float(cfg.n_lift_rotors) * np.pi)))
    perf = evaluate_mission_energy(m0_star, s_star, a_disk_star, range_km=rng, cfg=cfg)
    m_batt_star = float((perf["E_pack_kwh"] * 1e3) / e_pack)
    comp = class2_structural_and_systems_mass(
        m0_star, s_star, a_disk_star, perf["P_lift_inst_kw"], perf["P_cruise_inst_kw"], cfg=cfg
    )
    oew_kg = float(sum(comp.values()))
    return {
        "M0_kg": m0_star,
        "S_m2": s_star,
        "b_m": b_star,
        "c_mac_m": s_star / b_star,
        "A_disk_m2": a_disk_star,
        "R_rot_m": r_rot_star,
        "m_batt_kg": m_batt_star,
        "batt_frac": m_batt_star / m0_star,
        "m_payload_kg": payload,
        "oew_kg": oew_kg,
        "components": comp,
        "perf": perf,
    }
