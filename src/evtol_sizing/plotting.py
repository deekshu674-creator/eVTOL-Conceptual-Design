"""Self-contained engineering visualization module for eVTOL conceptual design and mission analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from .aerodynamics import compute_transition_power_curve, wing_drag_polar
from .atmosphere import G0, isa_atmosphere
from .electro_thermal import build_mission_timeline, simulate_battery_thermal
from .hess_smith_panel import hess_smith_solve
from .sizing import UrbanLift4Config, evaluate_mission_energy, solve_coupled_evtol_sizing

PALETTE = {
    "blue": "#004488",
    "gold": "#DDAA33",
    "red": "#BB5566",
    "green": "#009988",
    "orange": "#EE7733",
    "cyan": "#33BBEE",
    "purple": "#AA3377",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.0,
            "axes.labelsize": 9.2,
            "axes.titlesize": 9.6,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.4,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "figure.dpi": 200,
            "savefig.dpi": 300,
        }
    )


def generate_benchmark_figures(output_dir: str | Path) -> list[Path]:
    """Execute full UrbanLift-4 benchmark suite and save genuine computed PNG figures."""
    _apply_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = UrbanLift4Config()
    baseline = solve_coupled_evtol_sizing(cfg=cfg)
    saved: list[Path] = []

    # 1. Hess-Smith Cp distributions & 3D Wing/Flap/Stopped-Rotor Polars
    sec_6415 = hess_smith_solve(0.06, 0.40, 0.15, alpha_deg=5.0, n_panels=200)
    sec_4415 = hess_smith_solve(0.04, 0.40, 0.15, alpha_deg=5.0, n_panels=200)
    sec_0012 = hess_smith_solve(0.00, 0.00, 0.12, alpha_deg=5.0, n_panels=200)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    n_half = 100
    ax1.plot(sec_6415["xc"][n_half:], sec_6415["Cp"][n_half:], "-", color=PALETTE["blue"], lw=1.7, label="NACA 6415")
    ax1.plot(sec_6415["xc"][:n_half], sec_6415["Cp"][:n_half], "-", color=PALETTE["blue"], lw=1.3)
    ax1.plot(sec_4415["xc"][n_half:], sec_4415["Cp"][n_half:], "--", color=PALETTE["green"], lw=1.5, label="NACA 4415")
    ax1.plot(sec_4415["xc"][:n_half], sec_4415["Cp"][:n_half], "--", color=PALETTE["green"], lw=1.1)
    ax1.plot(sec_0012["xc"][n_half:], sec_0012["Cp"][n_half:], ":", color=PALETTE["red"], lw=1.5, label="NACA 0012")
    ax1.plot(sec_0012["xc"][:n_half], sec_0012["Cp"][:n_half], ":", color=PALETTE["red"], lw=1.1)
    ax1.invert_yaxis()
    ax1.set_xlabel("Normalized Chord x/c")
    ax1.set_ylabel("Pressure Coefficient Cp (alpha = 5 deg)")
    ax1.set_title("(a) 200-Panel Hess-Smith Cp Distribution", fontweight="bold")
    ax1.legend(loc="lower right")

    cl_c = np.linspace(-0.1, 1.55, 80)
    cl_f15 = np.linspace(0.2, 1.85, 80)
    cl_f30 = np.linspace(0.4, 2.15, 80)
    ax2.plot([wing_drag_polar(c, 0.0, False) for c in cl_c], cl_c, "--", color="#566573", lw=1.3, label="Clean Wing (0 deg)")
    ax2.plot([wing_drag_polar(c, 0.0, True) for c in cl_c], cl_c, "-", color=PALETTE["blue"], lw=1.8, label="Cruise w/ Stopped Rotors")
    ax2.plot([wing_drag_polar(c, 15.0, True) for c in cl_f15], cl_f15, "-.", color=PALETTE["green"], lw=1.6, label="Climb Flap (15 deg)")
    ax2.plot([wing_drag_polar(c, 30.0, True) for c in cl_f30], cl_f30, ":", color=PALETTE["red"], lw=1.7, label="Approach Flap (30 deg)")
    ax2.plot(
        baseline["perf"]["CD_cr"],
        baseline["perf"]["CL_cr"],
        "*",
        color=PALETTE["gold"],
        mec="black",
        ms=10,
        zorder=6,
        label=f"Cruise Point (L/D = {baseline['perf']['LD_cr']:.1f})",
    )
    ax2.set_xlabel("Aircraft Drag Coefficient CD")
    ax2.set_ylabel("Wing Lift Coefficient CL")
    ax2.set_xlim(0.015, 0.25)
    ax2.set_title("(b) 3D Wing, Flap & Stopped-Rotor Polars", fontweight="bold")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    p1 = out / "hess_smith_cp_and_wing_polars.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Planform Layout, Constraint Space & Transition Power Bucket
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 3.9))
    ax1.set_xlim(-6.8, 6.8)
    ax1.set_ylim(-5.2, 4.4)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("(a) UrbanLift-4 Planform", fontweight="bold")
    hb = 0.5 * baseline["b_m"]
    ax1.add_patch(
        Polygon(
            [(-hb, 0.2), (-0.75, 0.82), (0.75, 0.82), (hb, 0.2), (hb, -0.75), (0.75, -1.08), (-0.75, -1.08), (-hb, -0.75)],
            facecolor="#D6EAF8",
            edgecolor="#1B2631",
            lw=1.0,
        )
    )
    ax1.add_patch(
        Polygon(
            [(0.0, 3.65), (0.78, 2.2), (0.82, -0.8), (0.32, -3.95), (-0.32, -3.95), (-0.82, -0.8), (-0.78, 2.2)],
            facecolor="#EAEDED",
            edgecolor="#1B2631",
            lw=1.1,
        )
    )
    ax1.add_patch(Rectangle((-0.48, -0.6), 0.96, 1.9, facecolor="#FCF3CF", edgecolor="#B7950B", lw=0.9))
    ax1.add_patch(Polygon([(-1.85, -3.55), (1.85, -3.55), (1.55, -4.15), (-1.55, -4.15)], facecolor="#D6EAF8", edgecolor="#1B2631", lw=0.9))
    for yb in (-2.15, 2.15):
        ax1.plot([yb, yb], [-2.55, 2.40], color="#2C3E50", lw=1.8)
    for yb in (-4.85, 4.85):
        ax1.plot([yb, yb], [-0.45, 2.15], color="#2C3E50", lw=1.6)
    r_draw = baseline["R_rot_m"]
    for rx, ry in [(-2.15, 2.40), (-2.15, -2.55), (-4.85, 2.15), (2.15, 2.40), (2.15, -2.55), (4.85, 2.15)]:
        ax1.add_patch(Circle((rx, ry), r_draw, facecolor=(0.0, 0.60, 0.53, 0.18), edgecolor=PALETTE["green"], lw=1.0, ls="--"))
        ax1.plot(rx, ry, "o", color=PALETTE["green"], ms=3.2)
    for sx in (-hb, hb):
        ax1.plot([sx - 0.55, sx + 0.55], [-0.95, -0.95], color=PALETTE["red"], lw=2.2)

    ws_vec = np.linspace(700.0, 2000.0, 120)
    rho_sl = isa_atmosphere(50.0)["rho"]
    rho_cr = isa_atmosphere(cfg.h_cruise_m)["rho"]
    p_hov_spec = (G0 * (cfg.k_int_hover**1.5) * np.sqrt(cfg.dl_design_pa / (2.0 * rho_sl)) / (cfg.fm_hover * cfg.eta_elec_chain)) * (1.18**1.5)
    cl_ws = 2.0 * ws_vec / (rho_cr * cfg.v_cruise_ms**2)
    cd_ws = np.array([wing_drag_polar(c, 0.0, True) for c in cl_ws])
    p_cr_spec = G0 * cfg.v_cruise_ms * (cd_ws / cl_ws) / (cfg.eta_prop_cruise * cfg.eta_elec_chain) * 1.35
    cl_clb = 2.0 * ws_vec / (isa_atmosphere(275.0)["rho"] * 42.0**2)
    cd_clb = np.array([wing_drag_polar(c, 15.0, True) for c in cl_clb])
    p_clb_spec = G0 * (42.0 * (cd_clb / cl_clb) + 3.5) / (cfg.eta_prop_cruise * cfg.eta_elec_chain) * 1.15
    ws_stall = 0.5 * rho_sl * (31.5**2) * 2.22

    ax2.axhline(p_hov_spec, color=PALETTE["red"], lw=1.7, label="OEI Hover Limit")
    ax2.plot(ws_vec, p_clb_spec, "--", color=PALETTE["green"], lw=1.5, label="Corridor Climb")
    ax2.plot(ws_vec, p_cr_spec, "-.", color=PALETTE["blue"], lw=1.5, label="Cruise (1.35x)")
    ax2.axvline(ws_stall, color=PALETTE["purple"], ls=":", lw=1.6, label="Transition Stall")
    ax2.fill_between(ws_vec[ws_vec <= ws_stall], p_hov_spec, 460.0, color="#EAFAF1", alpha=0.6)
    p_inst_spec = (baseline["perf"]["P_lift_inst_kw"] * 1e3) / baseline["M0_kg"]
    ax2.plot(cfg.ws_design_pa, p_inst_spec, "*", color=PALETTE["gold"], mec="black", ms=10, label="Design Point")
    ax2.set_xlabel("Wing Loading W/S (N/m^2)")
    ax2.set_ylabel("Specific Power P/M0 (W/kg)")
    ax2.set_ylim(40, 450)
    ax2.set_title("(b) Sizing Constraint Space", fontweight="bold")
    ax2.legend(loc="lower right")

    tr = compute_transition_power_curve(baseline["M0_kg"], baseline["S_m2"], baseline["A_disk_m2"])
    v_wing = np.linspace(31.5, 72.0, 100)
    cl_wv = 2.0 * baseline["M0_kg"] * G0 / (rho_cr * v_wing**2 * baseline["S_m2"])
    p_wing_v = (0.5 * rho_cr * v_wing**3 * baseline["S_m2"] * np.array([wing_drag_polar(c, 0.0, True) for c in cl_wv])) / (cfg.eta_prop_cruise * cfg.eta_elec_chain) / 1e3
    ax3.plot(tr["V_ms"][:77], tr["P_elec_kw"][:77], "--", color=PALETTE["red"], lw=1.7, label="Rotor + Transition")
    ax3.plot(v_wing, p_wing_v, "-", color=PALETTE["blue"], lw=1.8, label="Wing-Borne Cruise")
    ax3.plot(baseline["perf"]["V_minP"], baseline["perf"]["P_loit_kw"], "o", color=PALETTE["green"], ms=6, label=f"Loiter ({baseline['perf']['V_minP']:.0f} m/s)")
    ax3.plot(cfg.v_cruise_ms, baseline["perf"]["P_cr_kw"], "*", color=PALETTE["gold"], mec="black", ms=10, label=f"Cruise ({cfg.v_cruise_ms:.0f} m/s)")
    ax3.set_xlabel("True Airspeed V (m/s)")
    ax3.set_ylabel("Electrical Bus Power (kW)")
    ax3.set_title("(c) Transition & Cruise Power Bucket", fontweight="bold")
    ax3.legend(loc="upper right")
    fig.tight_layout()
    p2 = out / "sizing_constraints_and_transition_bucket.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. Class-II Mass Breakdown & Mass-Snowballing Closure
    ep_grid = np.linspace(185.0, 300.0, 20)
    sweeps = [solve_coupled_evtol_sizing(e_pack_whkg=float(ep), cfg=cfg) for ep in ep_grid]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    c_dict = baseline["components"]
    labels_m = ["Wing", "Fuselage", "Tail & LG", "Motors/Inv", "Rotors/Booms", "Avionics/BTMS", "Battery", "Payload"]
    vals_m = [
        c_dict["wing_kg"],
        c_dict["fuselage_kg"],
        c_dict["empennage_kg"] + c_dict["landing_gear_kg"],
        c_dict["motors_inverters_kg"],
        c_dict["rotors_booms_kg"],
        c_dict["avionics_hv_tms_kg"],
        baseline["m_batt_kg"],
        baseline["m_payload_kg"],
    ]
    y_p = np.arange(len(labels_m))
    ax1.barh(
        y_p,
        vals_m,
        color=[PALETTE["blue"], PALETTE["cyan"], "#566573", PALETTE["orange"], PALETTE["green"], PALETTE["purple"], PALETTE["red"], PALETTE["gold"]],
        edgecolor="black",
        lw=0.5,
    )
    ax1.set_yticks(y_p)
    ax1.set_yticklabels(labels_m)
    ax1.set_xlabel(f"Component Mass (kg) [Converged MTOW = {baseline['M0_kg']:.0f} kg]")
    ax1.set_title("(a) Class-II Mass Breakdown", fontweight="bold")

    ax2.plot(ep_grid, [s["M0_kg"] for s in sweeps], "-", color=PALETTE["blue"], lw=1.8, label="Converged MTOW (kg)")
    ax2.plot(ep_grid, [s["m_batt_kg"] for s in sweeps], "--", color=PALETTE["red"], lw=1.7, label="Battery Mass (kg)")
    ax2.axvline(cfg.e_pack_wh_kg, color="black", ls=":", lw=1.1, label=f"Baseline ({cfg.e_pack_wh_kg:.0f} Wh/kg)")
    ax2.set_xlabel("Pack Specific Energy (Wh/kg)")
    ax2.set_ylabel("Converged Mass (kg)")
    ax2.set_title("(b) Battery Mass-Snowballing Closure", fontweight="bold")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    p3 = out / "mass_breakdown_and_snowballing.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # 4. 7-Segment Trajectory & Coupled 800V Pack Electro-Thermal Response
    tl = build_mission_timeline(baseline["perf"]["segments"])
    th_isa_uncooled = simulate_battery_thermal(tl["t_s"], tl["p_kw"], baseline["perf"]["E_pack_kwh"], baseline["m_batt_kg"], t_amb_c=15.0, ua_cool_wk=12.0)
    th_isa_cooled = simulate_battery_thermal(tl["t_s"], tl["p_kw"], baseline["perf"]["E_pack_kwh"], baseline["m_batt_kg"], t_amb_c=15.0, ua_cool_wk=420.0)
    th_hot_uncooled = simulate_battery_thermal(tl["t_s"], tl["p_kw"], baseline["perf"]["E_pack_kwh"], baseline["m_batt_kg"], t_amb_c=35.0, ua_cool_wk=12.0)
    th_hot_cooled = simulate_battery_thermal(tl["t_s"], tl["p_kw"], baseline["perf"]["E_pack_kwh"], baseline["m_batt_kg"], t_amb_c=35.0, ua_cool_wk=620.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    t_min = tl["t_s"] / 60.0
    ax1.plot(t_min, th_isa_cooled["soc"] * 100.0, "-", color=PALETTE["blue"], lw=1.8, label="Pack SoC (%)")
    ax1.axhline(18.0, color="black", ls=":", lw=1.0, label="18% Reserve Floor")
    ax1_c = ax1.twinx()
    ax1_c.plot(t_min, th_isa_cooled["C_rate"], "--", color=PALETTE["orange"], lw=1.4, label="Discharge C-Rate")
    ax1_c.grid(False)
    ax1.set_xlabel("Mission Time (min)")
    ax1.set_ylabel("State of Charge (%)", color=PALETTE["blue"])
    ax1_c.set_ylabel("Discharge C-Rate (1/h)", color=PALETTE["orange"])
    ax1.set_ylim(10, 104)
    ax1.set_title("(a) 60-km Mission + Reserve SoC & C-Rate", fontweight="bold")

    ax2.plot(t_min, th_hot_uncooled["T_C"], "--", color=PALETTE["red"], lw=1.7, label="Hot Day (35 C), Uncooled")
    ax2.plot(t_min, th_hot_cooled["T_C"], "-", color=PALETTE["orange"], lw=1.7, label="Hot Day (35 C), Liquid BTMS")
    ax2.plot(t_min, th_isa_uncooled["T_C"], "-.", color=PALETTE["purple"], lw=1.5, label="ISA (15 C), Uncooled")
    ax2.plot(t_min, th_isa_cooled["T_C"], "-", color=PALETTE["blue"], lw=1.7, label="ISA (15 C), Liquid BTMS")
    ax2.axhline(45.0, color="black", ls=":", lw=1.1, label="45 C Degradation Threshold")
    ax2.set_xlabel("Mission Time (min)")
    ax2.set_ylabel("Cell Core Temperature (C)")
    ax2.set_title("(b) 800V Pack Electro-Thermal Dynamics", fontweight="bold")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    p4 = out / "mission_soc_and_electro_thermal.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    return saved
