"""Command-line interface for UrbanLift-4 Lift+Cruise eVTOL conceptual sizing and electro-thermal analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .electro_thermal import build_mission_timeline, simulate_battery_thermal
from .hess_smith_panel import hess_smith_solve
from .plotting import generate_benchmark_figures
from .sizing import UrbanLift4Config, solve_coupled_evtol_sizing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UrbanLift-4 Lift+Cruise eVTOL Conceptual Sizing, Hess-Smith Panel & Electro-Thermal Suite"
    )
    parser.add_argument("--range-km", type=float, default=60.0, help="Nominal UAM sector range [km]")
    parser.add_argument("--payload-kg", type=float, default=500.0, help="Payload mass including pilot [kg]")
    parser.add_argument("--pack-wh-kg", type=float, default=205.0, help="Installed pack specific energy [Wh/kg]")
    parser.add_argument("--dl-pa", type=float, default=620.0, help="Hover disk loading [N/m^2]")
    parser.add_argument("--ws-pa", type=float, default=1300.0, help="Wing loading [N/m^2]")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for JSON summary and benchmark figures",
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    args = parser.parse_args()

    cfg = UrbanLift4Config(
        m_payload_kg=args.payload_kg,
        range_km=args.range_km,
        e_pack_wh_kg=args.pack_wh_kg,
        dl_design_pa=args.dl_pa,
        ws_design_pa=args.ws_pa,
    )
    panel = hess_smith_solve(0.06, 0.40, 0.15, alpha_deg=5.0, n_panels=200)
    sizing = solve_coupled_evtol_sizing(cfg=cfg)
    tl = build_mission_timeline(sizing["perf"]["segments"])
    th = simulate_battery_thermal(
        tl["t_s"], tl["p_kw"], sizing["perf"]["E_pack_kwh"], sizing["m_batt_kg"], t_amb_c=15.0, ua_cool_wk=420.0
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "naca6415_alpha5_200panel": {
            "Cl": panel["Cl"],
            "Cm_c4": panel["Cm_c4"],
            "Cp_min": panel["Cp_min"],
            "kutta_residual": panel["kutta_residual"],
        },
        "converged_vehicle": {
            "MTOW_kg": sizing["M0_kg"],
            "OEW_kg": sizing["oew_kg"],
            "battery_mass_kg": sizing["m_batt_kg"],
            "battery_mass_fraction": sizing["batt_frac"],
            "wing_area_m2": sizing["S_m2"],
            "wingspan_m": sizing["b_m"],
            "rotor_disk_area_m2": sizing["A_disk_m2"],
            "rotor_radius_m": sizing["R_rot_m"],
            "hover_power_kw": sizing["perf"]["P_hov_kw"],
            "cruise_power_kw": sizing["perf"]["P_cr_kw"],
            "cruise_LD": sizing["perf"]["LD_cr"],
            "pack_energy_kwh": sizing["perf"]["E_pack_kwh"],
        },
        "electro_thermal_isa_cooled": {
            "final_soc_pct": float(th["soc"][-1] * 100.0),
            "peak_c_rate": float(th["C_rate"].max()),
            "peak_cell_temp_C": float(th["T_C"].max()),
            "min_terminal_voltage_V": float(th["V_term"].min()),
        },
    }
    json_path = args.output_dir / "urbanlift4_sizing_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"NACA 6415 (200 panels, alpha=5 deg): Cl = {panel['Cl']:.4f}, Cm_c4 = {panel['Cm_c4']:.4f}")
    print(
        f"Converged UrbanLift-4 MTOW = {sizing['M0_kg']:.1f} kg | Wing S = {sizing['S_m2']:.2f} m^2 "
        f"(b = {sizing['b_m']:.2f} m) | Battery = {sizing['m_batt_kg']:.1f} kg ({sizing['batt_frac']*100:.1f}%)"
    )
    print(
        f"P_hover = {sizing['perf']['P_hov_kw']:.1f} kW | P_cruise = {sizing['perf']['P_cr_kw']:.1f} kW "
        f"(L/D = {sizing['perf']['LD_cr']:.2f}) | Final SoC = {th['soc'][-1]*100:.1f}% | Peak T_cell = {th['T_C'].max():.1f} C"
    )
    print(f"Saved summary JSON -> {json_path}")

    if not args.no_figures:
        figs = generate_benchmark_figures(args.output_dir / "figures")
        for fp in figs:
            print(f"Generated figure -> {fp}")


if __name__ == "__main__":
    main()
