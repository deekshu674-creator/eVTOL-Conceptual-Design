# Verification and Validation Matrix

All checks follow the four-level aerospace scientific verification taxonomy.

| Level | Category | Status | Evidence & Test Reference |
| :-: | :--- | :---: | :--- |
| **A** | **Code Correctness** | **Verified** | Clean PEP 621 installable package (`evtol_sizing`); `pytest` passes **7/7 tests** (`tests/test_evtol_sizing.py`) with zero warnings/errors; CLI executes end-to-end. |
| **B** | **Numerical Verification** | **Verified** | Closed trailing-edge NACA 4-digit geometry (`a4 = -0.1036`), Kutta residual $< 10^{-12}$, monotonic panel-refinement convergence on NACA 6415 ($N = 40 \to 80 \to 160 \to 640$), and Brent fixed-point mass closure residual $< 10^{-9}$ relative. |
| **C** | **Physical Verification** | **Verified** | Exact zero lift & zero pitching moment for symmetric NACA 0012 at $\alpha = 0^\circ$; standard aerodynamic nose-down $C_{m,c/4} < 0$ for positively cambered NACA 6415; monotonic battery mass-snowballing reduction with increasing $e_{\text{pack}}$; active liquid BTMS keeps core temperature strictly below uncooled trajectory and $45^\circ\text{C}$ threshold. |
| **D** | **Experimental / Flight Validation** | **Not Applicable / Future Work** | UrbanLift-4 is a conceptual Lift+Cruise aircraft design study; no full-scale flight-test telemetry or wind-tunnel campaign exists yet. Sub-models are anchored to published textbook regressions (Raymer, Roskam, Hess & Smith 1967, SC-VTOL reserve criteria). |

## Verified Baseline Numerical Outputs (v1.0.0)

From running `evtol-sizing --output-dir results` (`results/urbanlift4_sizing_summary.json`):

- **NACA 6415 (200 panels, $\alpha = 5^\circ$)**: $C_l = 1.4161$, $C_{m,c/4} = -0.1761$
- **Converged Vehicle**: $M_{\text{MTOW}} = 2086.6\text{ kg}$, $S = 15.74\text{ m}^2$ ($b = 11.22\text{ m}$), $M_{\text{batt}} = 611.2\text{ kg}$ ($29.3\%$)
- **Aerodynamic & Power Summary**: $P_{\text{hover}} = 521.8\text{ kW}$, $P_{\text{cruise}} = 106.7\text{ kW}$, $(L/D)_{\text{cr}} = 14.24$
- **ISA Liquid-Cooled Pack ($UA = 420\text{ W/K}$)**: Final $\text{SoC} = 15.5\%$, Peak $T_{\text{cell}} = 24.9^\circ\text{C}$
