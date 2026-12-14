"""1-second mission trajectory discretization and 1D lumped-parameter 800V Li-ion pack electro-thermal ODE solver."""

from __future__ import annotations

from typing import Any

import numpy as np


def build_mission_timeline(segments: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Discretize the 7-segment UAM mission + reserve profile onto a 1-second time grid."""
    t_list, h_list, v_list, p_kw_list, seg_id_list = [], [], [], [], []
    t_cum = 0.0
    for s in segments:
        n_st = max(int(round(s["dur_s"])), 1)
        ts = np.linspace(0.0, s["dur_s"], n_st, endpoint=False)
        frac = ts / max(s["dur_s"], 1.0)
        t_list.append(t_cum + ts)
        h_list.append(s["h0"] + frac * (s["h1"] - s["h0"]))
        v_list.append(s["v0"] + frac * (s["v1"] - s["v0"]))
        p_kw_list.append(np.full(n_st, s["P_kw"], dtype=float))
        seg_id_list.append(np.full(n_st, s["id"], dtype=int))
        t_cum += s["dur_s"]
    return {
        "t_s": np.concatenate(t_list),
        "h_m": np.concatenate(h_list),
        "v_ms": np.concatenate(v_list),
        "p_kw": np.concatenate(p_kw_list),
        "seg_id": np.concatenate(seg_id_list),
    }


def simulate_battery_thermal(
    t_arr: np.ndarray,
    p_kw_arr: np.ndarray,
    e_pack_kwh: float,
    m_batt_kg: float,
    t_amb_c: float = 15.0,
    ua_cool_wk: float = 420.0,
    v_nom_pack: float = 800.0,
    r_pack_25c_ohm: float = 0.066,
    cp_cell_j_kgk: float = 1020.0,
    active_cell_mass_frac: float = 0.78,
    soc_init: float = 0.98,
) -> dict[str, np.ndarray]:
    """Integrate coupled Thevenin/Ohmic 800V pack discharge and Arrhenius cell thermal dynamics.

    Solves quadratic power-current closure ``P = I (V_oc(SoC) - I R_eff(T))`` at each step
    and marches ``dSoC/dt = -I / Q`` and ``m_c c_p dT/dt = I^2 R_eff(T) - UA max(T - T_amb, 0)``.
    """
    n = len(t_arr)
    e_pack_wh = e_pack_kwh * 1e3
    m_cells_thermal = active_cell_mass_frac * m_batt_kg
    q_ah = e_pack_wh / v_nom_pack

    soc = np.zeros(n, dtype=float)
    t_cell = np.zeros(n, dtype=float)
    v_term = np.zeros(n, dtype=float)
    c_rate = np.zeros(n, dtype=float)
    i_curr = np.zeros(n, dtype=float)

    soc[0] = float(soc_init)
    t_cell[0] = float(t_amb_c + 2.0)

    for k in range(n):
        voc = 720.0 + 135.0 * soc[k] - 18.0 * np.exp(-14.0 * soc[k])
        r_eff = r_pack_25c_ohm * np.exp(1600.0 * (1.0 / (t_cell[k] + 273.15) - 1.0 / 298.15))
        p_w = p_kw_arr[k] * 1e3
        disc = max(voc**2 - 4.0 * r_eff * p_w, 1e4)
        i_amp = (voc - np.sqrt(disc)) / (2.0 * r_eff)
        i_curr[k] = i_amp
        v_term[k] = voc - i_amp * r_eff
        c_rate[k] = i_amp / q_ah
        q_joule = (i_amp**2) * r_eff
        q_rej = ua_cool_wk * max(t_cell[k] - t_amb_c, 0.0)
        if k < n - 1:
            dt = t_arr[k + 1] - t_arr[k]
            soc[k + 1] = soc[k] - (i_amp * dt) / (q_ah * 3600.0)
            t_cell[k + 1] = t_cell[k] + dt * (q_joule - q_rej) / (m_cells_thermal * cp_cell_j_kgk)

    return {"soc": soc, "T_C": t_cell, "V_term": v_term, "C_rate": c_rate, "I_A": i_curr}
