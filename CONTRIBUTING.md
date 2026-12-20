# Contributing to `eVTOL-Conceptual-Design`

Contributions from aerospace engineers, UAM researchers, and students are welcome.

## How to Contribute

1. **Bug Reports & Numerical Discrepancies**: Open a GitHub Issue including your Python/SciPy versions, exact input parameters (`UrbanLift4Config` or CLI arguments), observed numerical output, and analytical/reference benchmark comparison.
2. **Code & Model Extensions**:
   - Fork the repository and create a feature branch (`git checkout -b feat/tiltrotor-transition-model`).
   - Follow PEP 8 conventions and preserve SI unit consistency (`kg`, `m`, `s`, `N`, `Pa`, `W`, `K`) across all solver interfaces.
   - Add corresponding unit and physical-invariant tests in `tests/` and verify that `pytest` passes completely.
   - Document governing equations, assumptions, and verification bounds for any new aerodynamic, structural, or battery sub-model.
3. **Reporting External Research Applications (Optional & Transparent)**:
   - This repository contains **zero telemetry, covert tracking, or personal-data collection**.
   - If you use or extend `evtol_sizing` in an academic paper, thesis, student competition, or conceptual design study and wish to have your work listed in the `Research Applications and External Acknowledgements` section of `README.md`, please open an Issue or Pull Request with the citation details and permission to list it.
