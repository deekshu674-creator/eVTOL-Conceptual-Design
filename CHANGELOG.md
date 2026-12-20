# Changelog

All notable changes to `eVTOL-Conceptual-Design` are documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-14

### Added
- Modular `evtol_sizing` Python package (`pyproject.toml`, CLI `evtol-sizing`, and reproducible example runner).
- `hess_smith_panel.py`: Exact 2D Hess–Smith constant-source + uniform-vortex panel solver with closed trailing-edge NACA 4-digit geometry (`a4 = -0.1036`), tangential-velocity Kutta condition, and standard aerodynamic nose-up quarter-chord pitching-moment convention.
- `aerodynamics.py`: 3D finite-wing, slotted-flap (`0°`, `15°`, `30°`), and stopped-lift-rotor drag polars plus Glauert rotor-to-wing transition power bucket computation.
- `sizing.py`: Dimensionally consistent SI Raymer/Roskam Class-II composite airframe and electric propulsion mass buildup coupled with 7-segment UAM ConOps + SC-VTOL reserve energy closure via Brent's root finder (`brentq`).
- `electro_thermal.py`: 1-second trajectory discretization and 1D lumped-parameter 800 V (`216S` NMC-811) battery pack Ohmic + Arrhenius thermal ODE simulator comparing passive vs. active liquid BTMS cooling under ISA and hot-day (`35 °C`) conditions.
- `tests/test_evtol_sizing.py`: Automated `pytest` verification suite covering ISA thermodynamics, closed-TE geometry, symmetric zero-lift & Kutta exactness, panel mesh convergence, coupled mass-snowballing closure, and electro-thermal conservation.
- Complete academic citation and Zenodo archival metadata (`CITATION.cff`, `.zenodo.json`, `AUTHORS.md`).
