"""Coupled Hess-Smith Vortex-Panel, Class-II Lift+Cruise eVTOL Sizing, and Pack Electro-Thermal Suite."""

from .atmosphere import G0, isa_atmosphere
from .hess_smith_panel import hess_smith_solve, naca4_geometry
from .aerodynamics import (
    AR_WING,
    CD0_AIRFRAME_CLEAN,
    DCD0_STOPPED_ROTORS,
    E_OSWALD_CLEAN,
    compute_transition_power_curve,
    wing_drag_polar,
)
from .sizing import (
    UrbanLift4Config,
    class2_structural_and_systems_mass,
    evaluate_mission_energy,
    solve_coupled_evtol_sizing,
)
from .electro_thermal import build_mission_timeline, simulate_battery_thermal

__version__ = "1.0.0"
__author__ = "M Sai Deekshit"

__all__ = [
    "G0",
    "isa_atmosphere",
    "naca4_geometry",
    "hess_smith_solve",
    "AR_WING",
    "E_OSWALD_CLEAN",
    "CD0_AIRFRAME_CLEAN",
    "DCD0_STOPPED_ROTORS",
    "wing_drag_polar",
    "compute_transition_power_curve",
    "UrbanLift4Config",
    "class2_structural_and_systems_mass",
    "evaluate_mission_energy",
    "solve_coupled_evtol_sizing",
    "build_mission_timeline",
    "simulate_battery_thermal",
]
