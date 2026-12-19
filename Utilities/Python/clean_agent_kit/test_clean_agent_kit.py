#!/usr/bin/env python3
"""Automated unit & CLI tests for Utilities/Python/clean_agent_kit."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/alexshefferman/Documents/FDS Development/fds_fpe_prototypes")
sys.path.insert(0, str(ROOT / "Utilities" / "Python"))

from clean_agent_kit import AGENT_LIBRARY, CleanAgentDesigner


def test_all_agents_generation_and_ramps() -> None:
    designer = CleanAgentDesigner(volume_m3=50.0, structural_limit_pa=250.0)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    for key, spec in AGENT_LIBRARY.items():
        mass = designer.compute_flooding_mass_kg(key)
        assert mass > 0.0, f"Zero flooding mass for {key}"

        pts, _ = designer.build_blowdown_ramp("TEST_RAMP", spec.discharge_time_s, spec.mechanism)
        ts = np.array([p[0] for p in pts])
        fs = np.array([p[1] for p in pts])
        integral = float(trap(fs, ts))
        assert abs(integral - spec.discharge_time_s) / spec.discharge_time_s < 1.0e-3, (
            f"Blowdown integral mismatch for {key}: {integral} vs {spec.discharge_time_s}"
        )

        damper = designer.size_pressure_relief_damper(key)
        assert damper.recommended_total_free_area_m2 >= 0.005

        fds_txt = designer.generate_fds_block(key, enable_damper=True)
        assert "&ZONE" in fds_txt and "&HVAC" in fds_txt and "DAMPER=.TRUE." in fds_txt
        if key == "FK-5-1-12":
            assert "&PART" in fds_txt and "HEAT_OF_VAPORIZATION=88.0" in fds_txt
        if key == "WATER_MIST_BIMODAL":
            assert "MIST_FINE_45UM" in fds_txt and "MIST_COARSE_160UM" in fds_txt

    # CLI check
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "Utilities" / "Python" / "clean_agent_kit" / "clean_agent_designer.py"),
            "generate",
            "--agent",
            "FK-5-1-12",
            "--volume",
            "40.0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "FK_LIQ_DROPS" in res.stdout and "PRV_DUCT" in res.stdout
    print("All clean_agent_kit unit and CLI tests PASSED.")


if __name__ == "__main__":
    test_all_agents_generation_and_ramps()
