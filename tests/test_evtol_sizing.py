"""Automated scientific verification suite for evtol_sizing (Hess-Smith panel, sizing closure, electro-thermal)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from evtol_sizing import (
    G0,
    UrbanLift4Config,
    build_mission_timeline,
    compute_transition_power_curve,
    hess_smith_solve,
    isa_atmosphere,
    naca4_geometry,
    simulate_battery_thermal,
    solve_coupled_evtol_sizing,
    wing_drag_polar,
)


def test_isa_sea_level_and_altitude_lapse() -> None:
    sl = isa_atmosphere(0.0)
    assert sl["T_K"] == pytest.approx(288.15, rel=1e-9)
    assert sl["p_Pa"] == pytest.approx(101325.0, rel=1e-9)
    assert sl["rho"] == pytest.approx(1.225, rel=1e-3)
    cr = isa_atmosphere(450.0)
    assert cr["rho"] < sl["rho"]
    assert cr["T_K"] == pytest.approx(288.15 - 0.0065 * 450.0, rel=1e-9)


def test_naca4_closed_trailing_edge() -> None:
    xp, yp, _, _ = naca4_geometry(0.06, 0.40, 0.15, n_panels=200)
    assert len(xp) == 201
    assert abs(xp[0] - 1.0) < 1e-12 and abs(xp[-1] - 1.0) < 1e-12
    assert abs(yp[0] - yp[-1]) < 1e-12


def test_hess_smith_symmetric_zero_lift_and_kutta_condition() -> None:
    sym_zero = hess_smith_solve(0.00, 0.00, 0.12, alpha_deg=0.0, n_panels=160)
    assert abs(sym_zero["Cl"]) < 1e-12
    assert abs(sym_zero["Cm_c4"]) < 1e-12
    assert sym_zero["kutta_residual"] < 1e-12

    sym_pos = hess_smith_solve(0.00, 0.00, 0.12, alpha_deg=5.0, n_panels=200)
    # Thick symmetric NACA 0012 potential lift exceeds thin-airfoil 2*pi*alpha (~0.548) by thickness factor ~1.09
    assert 0.58 < sym_pos["Cl"] < 0.62
    assert abs(sym_pos["Cl"] - sym_pos["Cl_pressure"]) < 0.015
    assert sym_pos["kutta_residual"] < 1e-12


def test_hess_smith_panel_mesh_convergence_naca6415() -> None:
    r40 = hess_smith_solve(0.06, 0.40, 0.15, alpha_deg=5.0, n_panels=40)
    r80 = hess_smith_solve(0.06, 0.40, 0.15, alpha_deg=5.0, n_panels=80)
    r160 = hess_smith_solve(0.06, 0.40, 0.15, alpha_deg=5.0, n_panels=160)
    r640 = hess_smith_solve(0.06, 0.40, 0.15, alpha_deg=5.0, n_panels=640)
    err_40 = abs(r40["Cl"] - r640["Cl"])
    err_80 = abs(r80["Cl"] - r640["Cl"])
    err_160 = abs(r160["Cl"] - r640["Cl"])
    assert err_160 < err_80 < err_40
    assert err_160 < 2.5e-3
    assert r640["Cm_c4"] < -0.10


def test_wing_drag_polar_flap_and_stopped_rotor_increments() -> None:
    cd_clean = wing_drag_polar(0.6, flap_deg=0.0, stopped_rotors=False)
    cd_stopped = wing_drag_polar(0.6, flap_deg=0.0, stopped_rotors=True)
    cd_flap30 = wing_drag_polar(0.6, flap_deg=30.0, stopped_rotors=True)
    assert (cd_stopped - cd_clean) == pytest.approx(0.0045, abs=1e-12)
    assert cd_flap30 > cd_stopped


def test_coupled_evtol_mass_energy_closure_and_snowballing() -> None:
    sol_205 = solve_coupled_evtol_sizing(e_pack_whkg=205.0)
    mass_sum = sol_205["oew_kg"] + sol_205["m_batt_kg"] + sol_205["m_payload_kg"]
    assert sol_205["M0_kg"] == pytest.approx(mass_sum, rel=1e-9)
    assert sol_205["S_m2"] == pytest.approx((sol_205["M0_kg"] * G0) / 1300.0, rel=1e-9)
    assert sol_205["perf"]["LD_cr"] > 11.0

    # Higher pack specific energy reduces converged MTOW monotonically (snowball effect)
    sol_260 = solve_coupled_evtol_sizing(e_pack_whkg=260.0)
    assert sol_260["M0_kg"] < sol_205["M0_kg"]
    assert sol_260["m_batt_kg"] < sol_205["m_batt_kg"]


def test_transition_power_bucket_and_electro_thermal_conservation() -> None:
    sol = solve_coupled_evtol_sizing()
    tr = compute_transition_power_curve(sol["M0_kg"], sol["S_m2"], sol["A_disk_m2"])
    # Hover power exceeds wing-borne cruise power significantly
    assert tr["P_elec_kw"][0] > 2.0 * np.min(tr["P_elec_kw"])

    tl = build_mission_timeline(sol["perf"]["segments"])
    th_uncooled = simulate_battery_thermal(
        tl["t_s"], tl["p_kw"], sol["perf"]["E_pack_kwh"], sol["m_batt_kg"], t_amb_c=35.0, ua_cool_wk=12.0
    )
    th_cooled = simulate_battery_thermal(
        tl["t_s"], tl["p_kw"], sol["perf"]["E_pack_kwh"], sol["m_batt_kg"], t_amb_c=35.0, ua_cool_wk=620.0
    )
    # SoC stays strictly above reserve floor (~15-20%) and active liquid BTMS lowers peak cell temperature
    assert 0.14 < th_cooled["soc"][-1] < 0.25
    assert float(np.max(th_cooled["T_C"])) < float(np.max(th_uncooled["T_C"]))
    assert float(np.max(th_cooled["T_C"])) < 45.0
