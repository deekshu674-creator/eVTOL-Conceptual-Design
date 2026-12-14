#!/usr/bin/env python3
"""Reproducible benchmark example for the UrbanLift-4 Lift+Cruise eVTOL sizing & electro-thermal suite."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from evtol_sizing.cli import main


if __name__ == "__main__":
    main()
