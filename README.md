# eVTOL-Conceptual-Design

**Coupled 2D Hess–Smith Vortex-Panel Aerodynamics, Class-II Lift+Cruise Sizing, and 800 V Li-Ion Pack Electro-Thermal Mission Simulation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--6354--6872-A6CE39.svg)](https://orcid.org/0009-0009-6354-6872)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25559820.svg)](https://doi.org/10.5281/zenodo.25559820)

A modular, reproducible Python engineering framework for multidisciplinary conceptual design and mission simulation of Lift+Cruise electric vertical take-off and landing (eVTOL) urban air mobility (UAM) aircraft. The reference vehicle (**UrbanLift-4**, 5 occupants / 500 kg payload, 60 km city-to-airport sector) couples airfoil potential-flow analysis, 3D stopped-rotor/flap drag polars, dimensionally consistent Raymer/Roskam Class-II composite mass estimation, SC-VTOL reserve sizing, and a 1D lumped-parameter battery electro-thermal ODE simulator.

---

## Engineering Problem & Physical Background

Lift+Cruise eVTOL aircraft must satisfy competing aerodynamic, structural, propulsion, and thermal constraints across fundamentally different flight regimes:

- **Vertical hover & transition:** High disk-loading electrical power demand drives peak motor/inverter sizing, high battery C-rates, and Ohmic Joule heating.
- **Wing-borne cruise:** Efficiency depends on finite-wing lift-to-drag ratio while carrying parasitic drag penalties from six stopped/feathered lift rotors.
- **Battery mass snowballing:** Every additional kilogram of battery mass increases required hover thrust, structural mass, and cruise drag, creating a nonlinear fixed-point closure problem.

---

## Governing Equations

- **Hess–Smith (1967) Source–Vortex Panel Method:**
  $$\mathbf{V} \cdot \mathbf{n}_i = 0 \quad (i=1,\dots,N), \qquad V_{t,1} + V_{t,N} = 0, \qquad C_{p,i} = 1 - V_{t,i}^2$$
- **Coupled Fixed-Point Mass Closure:**
  $$M_0 - \left(M_{\text{OEW}}(M_0, S, A_{\text{disk}}, P_{\text{inst}}) + \frac{1000\,(E_{\text{mission}} + E_{\text{reserve}})}{\text{DoD}_{\max}\,e_{\text{pack}}} + M_{\text{payload}}\right) = 0$$
- **Hover Electrical Power (Momentum Theory + Interference):**
  $$P_{\text{hov,elec}} = \frac{(k_{\text{int}} W)^{3/2}}{FM\,\eta_{\text{elec}}\sqrt{2\rho A_{\text{disk}}}}$$
- **Coupled 800 V Pack Electro-Thermal Dynamics:**
  $$I = \frac{V_{\text{oc}}(\text{SoC}) - \sqrt{V_{\text{oc}}^2 - 4 R_{\text{eff}}(T) P}}{2 R_{\text{eff}}(T)}, \qquad m_c c_p \frac{dT}{dt} = I^2 R_{\text{eff}}(T) - UA\max(T - T_{\text{amb}}, 0)$$

Full derivations, assumptions, and sign conventions are documented in [`docs/methodology.md`](docs/methodology.md).

---

## Computational Workflow & Software Architecture

```mermaid
flowchart LR
    A["Mission ConOps & Constraints<br/>(60 km, 500 kg, DL, W/S)"] --> B["Hess-Smith 2D Panel<br/>(hess_smith_panel.py)"]
    B --> C["3D Flap & Stopped-Rotor<br/>Polars (aerodynamics.py)"]
    C --> D["7-Segment Energy &<br/>Class-II Mass (sizing.py)"]
    D --> E["Brent Fixed-Point<br/>Closure (brentq)"]
    E --> F["1-s Pack Electro-Thermal<br/>ODE (electro_thermal.py)"]
    F --> G["JSON Summary & Plots<br/>(cli.py / plotting.py)"]
```

```text
eVTOL-Conceptual-Design/
├── src/evtol_sizing/
│   ├── atmosphere.py          # ISA troposphere + Sutherland viscosity
│   ├── hess_smith_panel.py    # 200-panel closed-TE source+vortex solver
│   ├── aerodynamics.py        # 3D wing/flap/stopped-rotor polars & transition power
│   ├── sizing.py              # Raymer/Roskam Class-II mass & brentq MTOW closure
│   ├── electro_thermal.py     # 800 V Li-ion Ohmic + Arrhenius thermal ODE
│   ├── plotting.py            # Self-contained benchmark figure generator
│   └── cli.py                 # `evtol-sizing` command-line interface
├── examples/run_urbanlift4_benchmark.py
├── tests/test_evtol_sizing.py
├── docs/{methodology.md, verification.md}
├── results/{urbanlift4_sizing_summary.json, figures/*.png}
└── CITATION.cff | .zenodo.json | AUTHORS.md | CONTRIBUTING.md | CHANGELOG.md | LICENSE
```

---

## Technical Capabilities

| Module | Capability | Numerical Method |
| :--- | :--- | :--- |
| `hess_smith_panel` | Inviscid NACA 4-digit $C_p$, $C_l$, $C_{m,c/4}$ | Dense $(N+1)\times(N+1)$ LU solve, closed-TE Kutta closure |
| `aerodynamics` | 3D flap & stopped-rotor polars; hover-to-cruise power bucket | Parabolic/profile drag polar + Glauert transition blending |
| `sizing` | Coupled $M_{\text{MTOW}}, S, A_{\text{disk}}, M_{\text{batt}}$ closure | Brent's root finder (`scipy.optimize.brentq`) |
| `electro_thermal` | 1-s SoC, terminal voltage, C-rate, core $T_{\text{cell}}(t)$ | Explicit time marching w/ Arrhenius $R_{\text{eff}}(T)$ |

---

## Installation & Quick Start

```bash
git clone https://github.com/deekshu674-creator/eVTOL-Conceptual-Design.git
cd eVTOL-Conceptual-Design
pip install -e ".[dev]"

# Run automated verification suite (7/7 tests)
pytest -v

# Run reproducible UrbanLift-4 benchmark and regenerate plots
evtol-sizing --output-dir results
# or customize mission parameters:
evtol-sizing --range-km 80 --payload-kg 450 --pack-wh-kg 230 --output-dir results_custom
```

---

## Representative Computational Results

Generated directly from `evtol-sizing --output-dir results` (baseline: 500 kg payload, 60 km range, $DL = 620\text{ N/m}^2$, $W/S = 1300\text{ N/m}^2$, $e_{\text{pack}} = 205\text{ Wh/kg}$):

- **NACA 6415 (200 panels, $\alpha=5^\circ$):** $C_l = 1.4161$, $C_{m,c/4} = -0.1761$
- **Converged Vehicle:** $M_{\text{MTOW}} = 2086.6\text{ kg}$, $S = 15.74\text{ m}^2$ ($b = 11.22\text{ m}$), $M_{\text{batt}} = 611.2\text{ kg}$ ($29.3\%$)
- **Propulsion & Cruise:** $P_{\text{hover}} = 521.8\text{ kW}$, $P_{\text{cruise}} = 106.7\text{ kW}$, $(L/D)_{\text{cr}} = 14.24$
- **ISA Liquid-Cooled Pack ($UA = 420\text{ W/K}$):** Final $\text{SoC} = 15.5\%$, Peak $T_{\text{cell}} = 24.9^\circ\text{C}$

![Hess-Smith Cp and 3D Wing Polars](results/figures/hess_smith_cp_and_wing_polars.png)
![Sizing Constraints and Transition Power Bucket](results/figures/sizing_constraints_and_transition_bucket.png)
![Class-II Mass Breakdown and Snowballing](results/figures/mass_breakdown_and_snowballing.png)
![Mission SoC and Pack Electro-Thermal Dynamics](results/figures/mission_soc_and_electro_thermal.png)

---

## Scientific Verification & Validation

| Level | Status | Summary |
| :--- | :---: | :--- |
| **A. Code Correctness** | Verified | PEP 621 installable package; `pytest` passes **7/7 tests**. |
| **B. Numerical Verification** | Verified | Kutta residual $<10^{-12}$; monotonic panel convergence ($N=40\to 640$); mass closure residual $<10^{-9}$. |
| **C. Physical Verification** | Verified | Symmetric zero-lift exactness; nose-down cambered $C_{m,c/4}$; snowballing reduction; BTMS thermal clamping. |
| **D. Experimental Validation** | Not Applicable | Conceptual design study; anchored to published textbook regressions and SC-VTOL reserve criteria. |

See [`docs/verification.md`](docs/verification.md) for full details.

---

## Limitations

- The Hess–Smith solver is inviscid and incompressible; viscous separation and compressibility require higher-fidelity solvers.
- Structural mass estimation uses empirical Raymer/Roskam Class-II regressions rather than detailed composite FEA.
- The battery thermal model is a 1D lumped-parameter core temperature ODE and does not capture cell-to-cell thermal gradients or thermal-runaway propagation.

---

## How to Cite This Software

If you use this software in academic research, engineering analysis, publications or derivative computational studies, please acknowledge the original software and cite the appropriate version.

- **APA Citation:**  
  Deekshit, M. S. (2026). *eVTOL-Conceptual-Design: Coupled Hess-Smith Vortex-Panel, Class-II Lift+Cruise Sizing, and Battery Pack Electro-Thermal Framework* (Version 1.0.0) [Computer software]. GitHub. https://github.com/deekshu674-creator/eVTOL-Conceptual-Design (ORCID: https://orcid.org/0009-0009-6354-6872)

- **BibTeX:**
```bibtex
@software{Deekshit2026_eVTOL,
  author  = {Deekshit, M Sai},
  title   = {{eVTOL-Conceptual-Design}: Coupled Hess--Smith Vortex-Panel, Class-II Lift+Cruise Sizing, and Battery Pack Electro-Thermal Framework},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/deekshu674-creator/eVTOL-Conceptual-Design},
  orcid   = {https://orcid.org/0009-0009-6354-6872},
  license = {MIT}
}
```

- **Zenodo Archiving:** Release metadata is configured in [`.zenodo.json`](.zenodo.json) for automated GitHub–Zenodo concept/version DOI minting upon public release.
- **Associated Research:** Independent modular implementation accompanying a 2025 conference presentation and extended manuscript in preparation (see [`AUTHORS.md`](AUTHORS.md)).

---

## Research Applications and External Acknowledgements

No external research applications have been registered yet. If you use this software in a study or publication and would like it acknowledged here, please open a GitHub Issue or Pull Request as described in [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## References

1. Hess, J. L., & Smith, A. M. O. (1967). *Calculation of potential flow about arbitrary bodies.* Progress in Aerospace Sciences, 8, 1–138.
2. Raymer, D. P. (2018). *Aircraft Design: A Conceptual Approach* (6th ed.). AIAA Education Series.
3. Roskam, J. (2002). *Airplane Design, Part V: Component Weight Estimation.* DARcorporation.
4. EASA (2019). *Special Condition for Small-Category VTOL Aircraft (SC-VTOL-01).*
