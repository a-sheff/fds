#!/usr/bin/env python3
"""
Live Two-Way Coupled FDS <-> 3D scikit-fem Fire-Structure Simulation (`twoway_fds_skfem.py`).

Uses upstream FDS's native lockstep external file + heartbeat synchronization:
  - &TIME DT_EXTERNAL=..., DT_EXTERNAL_HEARTBEAT=..., EXTERNAL_HEARTBEAT_FILENAME='...' /
  - &MISC EXTERNAL_FILENAME='...' /
  - Zoned 3D structural surface temperature RAMPs (&RAMP ID='...', EXTERNAL_FILE=.TRUE. /)
  - Thermomechanical limit-state breach CTRL (&CTRL ID='BREACH_CTRL', FUNCTION_TYPE='EXTERNAL' /)
    controlling a compartment facade glazing/partition &OBST!

At every lockstep interval (DT_EXTERNAL):
  1. FDS pauses inside READ_EXTERNAL_FILE waiting for EXTERNAL_HEARTBEAT_FILENAME.
  2. Python parses the freshly flushed multi-mesh FDS binary .bf files (AST and h_c).
  3. Directional surface-normal-aware KD-tree maps (AST, h_c) onto the 3D structural steel
     header I-beam mesh in scikit-fem.
  4. 3D scikit-fem advances nonlinear transient heat conduction (Wickstrom AST flux +
     Eurocode 3 k(T), c_p(T)) and solves 3D thermomechanical equilibrium (Eurocode 3 E(T)
     degradation + nonlinear thermal expansion + gravity load).
  5. Python writes updated 3D structural surface temperature RAMP factors F = (T_surf_C - 20)/1000
     AND evaluates the IBC L/175 brittle curtain-wall glazing breach criterion
     (|delta_z,mid| >= delta_crit or T_flange >= T_crit), flipping CTRL,"BREACH_CTRL",-1.0
     when exceeded to remove the glazing &OBST and open a new compartment ventilation path!
  6. Python touches EXTERNAL_HEARTBEAT_FILENAME and confirms FDS consumes & deletes it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .bndf_to_fem import (
    DirectionalBNDFMapper,
    KELVIN_OFFSET,
    Skfem3DThermomechanicalSolver,
    build_3d_structural_beam_mesh,
)
from .fds_vtkhdf_exporter import extract_consolidated_bndf, parse_smv_file


def generate_compartment_breach_fds_deck(
    chid: str,
    two_way: bool,
    t_end: float = 48.0,
    dt_external: float = 2.0,
    external_filename: str = "fem_to_fds.csv",
    heartbeat_filename: str = "fds_wake.txt",
) -> str:
    """
    Generate a 2-mesh under-ventilated compartment fire FDS input deck with:
      - 3.2 m x 2.0 m x 2.2 m fire enclosure split across 2 MPI meshes (14,080 cells, dx=0.10 m)
      - 1,250 kW propane burner offset toward the front/west to create asymmetric 3D exposure
      - Narrow low floor makeup-air slot (0.8 m x 0.30 m) -> oxygen-starved (Kawagoe ~300 kW limit)
        while the upper facade curtain-wall glazing panel (1.2 m x 1.2 m) remains intact!
      - Overhead 3D structural steel glazing-header beam spanning across both meshes
        (x = 0.2..3.0 m, y = 0.9..1.1 m, z = 1.80..2.00 m), divided into 3 longitudinal zones
        for spatial 2-way surface temperature feedback when two_way=True.
    """
    lines: List[str] = [
        f"&HEAD CHID='{chid}', TITLE='{'Two-Way' if two_way else 'One-Way'} Coupled Fire-Structure Compartment Glazing Breach' /",
        "",
        "&MESH IJK=8,10,11,  XB=0.0,1.6, 0.0,2.0, 0.0,2.2 /",
        "&MESH IJK=11,10,11, XB=1.6,3.8, 0.0,2.0, 0.0,2.2 /  Includes east facade & exterior ambient plenum",
        "",
    ]

    if two_way:
        lines.extend(
            [
                f"&TIME T_END={t_end:.1f}, DT_EXTERNAL={dt_external:.2f}, EXTERNAL_HEARTBEAT_FILENAME='{heartbeat_filename}', DT_EXTERNAL_HEARTBEAT=120.0 /",
                f"&MISC EXTERNAL_FILENAME='{external_filename}' /",
            ]
        )
    else:
        lines.append(f"&TIME T_END={t_end:.1f} /")

    lines.extend(
        [
            "",
            "&DUMP DT_BNDF=1.0, DT_SLCF=2.0, DT_DEVC=0.2, DT_HRR=0.5, DT_FLUSH=0.2, SIG_FIGS=5 /",
            "",
            "&REAC FUEL='PROPANE', SOOT_YIELD=0.015, CO_YIELD=0.02 /",
            "",
            "&MATL ID='GYPSUM_BOARD', CONDUCTIVITY=0.25, SPECIFIC_HEAT=1.09, DENSITY=800.0, EMISSIVITY=0.90 /",
            "&MATL ID='STEEL_1D', CONDUCTIVITY=45.0, SPECIFIC_HEAT=0.50, DENSITY=7850.0, EMISSIVITY=0.80 /",
            "&MATL ID='FLOAT_GLASS', CONDUCTIVITY=1.05, SPECIFIC_HEAT=0.84, DENSITY=2500.0, EMISSIVITY=0.88 /",
            "",
            "&SURF ID='WALL_LINING', DEFAULT=.TRUE., MATL_ID='GYPSUM_BOARD', THICKNESS=0.025, COLOR='IVORY' /",
            "&SURF ID='BURNER', HRRPUA=2250.0, RAMP_Q='FIRE_RAMP', COLOR='ORANGE' /  0.8 m2 * 2250 = 1800 kW fuel demand",
            "&RAMP ID='FIRE_RAMP', T=0.0, F=0.0 /",
            "&RAMP ID='FIRE_RAMP', T=1.5, F=1.0 /",
            f"&RAMP ID='FIRE_RAMP', T={t_end:.1f}, F=1.0 /",
            "",
        ]
    )

    if two_way:
        # TMP_FRONT=1020.0 C -> TMP_F = 20.0 + F * (1020.0 - 20.0) = 20.0 + 1000.0 * F [degC]
        lines.extend(
            [
                "&RAMP ID='TSURF_BEAM_W', EXTERNAL_FILE=.TRUE., INITIAL_VALUE=0.0 /",
                "&RAMP ID='TSURF_BEAM_M', EXTERNAL_FILE=.TRUE., INITIAL_VALUE=0.0 /",
                "&RAMP ID='TSURF_BEAM_E', EXTERNAL_FILE=.TRUE., INITIAL_VALUE=0.0 /",
                "&RAMP ID='TSURF_GLAZING', EXTERNAL_FILE=.TRUE., INITIAL_VALUE=0.0 /",
                "&CTRL ID='BREACH_CTRL', FUNCTION_TYPE='EXTERNAL', INITIAL_STATE=.TRUE. /",
                "",
                "&SURF ID='BEAM_SURF_W', TMP_FRONT=1020.0, RAMP_T='TSURF_BEAM_W', EMISSIVITY=0.80, COLOR='GRAY 30' /",
                "&SURF ID='BEAM_SURF_M', TMP_FRONT=1020.0, RAMP_T='TSURF_BEAM_M', EMISSIVITY=0.80, COLOR='GRAY 30' /",
                "&SURF ID='BEAM_SURF_E', TMP_FRONT=1020.0, RAMP_T='TSURF_BEAM_E', EMISSIVITY=0.80, COLOR='GRAY 30' /",
                "&SURF ID='GLAZING_SURF', TMP_FRONT=1020.0, RAMP_T='TSURF_GLAZING', EMISSIVITY=0.88, COLOR='CYAN', TRANSPARENCY=0.45 /",
            ]
        )
    else:
        lines.extend(
            [
                "&SURF ID='BEAM_SURF_W', MATL_ID='STEEL_1D', THICKNESS=0.003, BACKING='EXPOSED', COLOR='GRAY 30' /",
                "&SURF ID='BEAM_SURF_M', MATL_ID='STEEL_1D', THICKNESS=0.003, BACKING='EXPOSED', COLOR='GRAY 30' /",
                "&SURF ID='BEAM_SURF_E', MATL_ID='STEEL_1D', THICKNESS=0.003, BACKING='EXPOSED', COLOR='GRAY 30' /",
                "&SURF ID='GLAZING_SURF', MATL_ID='FLOAT_GLASS', THICKNESS=0.006, COLOR='CYAN', TRANSPARENCY=0.45 /",
            ]
        )

    lines.extend(
        [
            "",
            "! Exterior open boundaries on east ambient plenum (x = 3.2..3.8 m)",
            "&VENT XB=3.8,3.8, 0.0,2.0, 0.0,2.2, SURF_ID='OPEN' /",
            "&VENT XB=3.2,3.8, 0.0,0.0, 0.0,2.2, SURF_ID='OPEN' /",
            "&VENT XB=3.2,3.8, 2.0,2.0, 0.0,2.2, SURF_ID='OPEN' /",
            "&VENT XB=3.2,3.8, 0.0,2.0, 2.2,2.2, SURF_ID='OPEN' /",
            "",
            "! East facade wall separating compartment (x <= 3.0) from exterior plenum (x >= 3.2)",
            "&OBST XB=3.0,3.2, 0.0,2.0, 0.0,2.2, SURF_ID='WALL_LINING' /",
            "! Permanent narrow low air-inlet leakage slot near floor (0.8 m wide x 0.20 m tall -> Kawagoe ~110 kW limit!)",
            "&HOLE XB=2.95,3.25, 0.6,1.4, 0.0,0.20 /",
            "! Upper facade window rough opening (1.2 m wide x 1.2 m tall), initially sealed by glazing panel (PERMIT_HOLE=F)!",
            "&HOLE XB=2.95,3.25, 0.4,1.6, 0.60,1.80 /",
        ]
    )

    if two_way:
        lines.append(
            "&OBST XB=3.0,3.2, 0.4,1.6, 0.60,1.80, SURF_ID='GLAZING_SURF', PERMIT_HOLE=.FALSE., CTRL_ID='BREACH_CTRL', BNDF_OBST=.TRUE. /"
        )
    else:
        lines.append(
            "&OBST XB=3.0,3.2, 0.4,1.6, 0.60,1.80, SURF_ID='GLAZING_SURF', PERMIT_HOLE=.FALSE., BNDF_OBST=.TRUE. /"
        )

    lines.extend(
        [
            "",
            "! Compartment fuel burner (1.0 m x 0.8 m = 0.8 m^2 -> 1250 kW fuel demand)",
            "&OBST XB=0.6,1.6, 0.6,1.4, 0.0,0.20, SURF_IDS='BURNER','WALL_LINING','WALL_LINING' /",
            "",
            "! Overhead 3D structural steel glazing-header beam mounted flush against ceiling soffit (z = 2.00..2.20 m)",
            "&OBST XB=0.2,1.0, 0.8,1.2, 2.00,2.20, SURF_ID='BEAM_SURF_W', BNDF_OBST=.TRUE. /",
            "&OBST XB=1.0,2.0, 0.8,1.2, 2.00,2.20, SURF_ID='BEAM_SURF_M', BNDF_OBST=.TRUE. /",
            "&OBST XB=2.0,3.0, 0.8,1.2, 2.00,2.20, SURF_ID='BEAM_SURF_E', BNDF_OBST=.TRUE. /",
            "",
            "! Gas & surface diagnostic devices (TC_UPPER_MID placed in ceiling jet beside header beam)",
            "&DEVC ID='TC_UPPER_MID', XYZ=1.5,0.5,2.05, QUANTITY='THERMOCOUPLE' /",
            "&DEVC ID='TC_NEAR_WINDOW', XYZ=2.8,1.0,1.60, QUANTITY='THERMOCOUPLE' /",
            "&DEVC ID='O2_UPPER', XYZ=1.5,0.5,1.80, QUANTITY='VOLUME FRACTION', SPEC_ID='OXYGEN' /",
            "&DEVC ID='O2_LOWER', XYZ=1.5,1.0,0.30, QUANTITY='VOLUME FRACTION', SPEC_ID='OXYGEN' /",
            "&DEVC ID='AST_BEAM_BOT_MID', XYZ=1.5,1.0,2.00, IOR=-3, QUANTITY='ADIABATIC SURFACE TEMPERATURE' /",
            "&DEVC ID='TWALL_BEAM_BOT_MID', XYZ=1.5,1.0,2.00, IOR=-3, QUANTITY='WALL TEMPERATURE' /",
            "",
            "&BNDF QUANTITY='ADIABATIC SURFACE TEMPERATURE', CELL_CENTERED=.TRUE. /",
            "&BNDF QUANTITY='WALL TEMPERATURE', CELL_CENTERED=.TRUE. /",
            "&BNDF QUANTITY='HEAT TRANSFER COEFFICIENT', CELL_CENTERED=.TRUE. /",
            "&BNDF QUANTITY='NET HEAT FLUX', CELL_CENTERED=.TRUE. /",
            "",
            "&SLCF PBY=1.0, QUANTITY='TEMPERATURE', CELL_CENTERED=.TRUE. /",
            "&SLCF PBY=1.0, QUANTITY='VOLUME FRACTION', SPEC_ID='OXYGEN', CELL_CENTERED=.TRUE. /",
            "",
            "&TAIL /",
            "",
        ]
    )
    return "\n".join(lines)


def _write_external_control_file(
    ext_path: Path,
    ramp_temps_C: Dict[str, float],
    intact_glazing: bool,
) -> None:
    """Atomically write FDS EXTERNAL_FILENAME with updated surface temperature RAMPs & breach CTRL."""
    tmp_path = ext_path.with_suffix(".csv.tmp")
    lines: List[str] = []
    for ramp_id, temp_C in ramp_temps_C.items():
        # F = (T_C - 20.0) / (1020.0 - 20.0) = (T_C - 20.0) / 1000.0
        f_val = max(0.0, (float(temp_C) - 20.0) / 1000.0)
        lines.append(f'RAMP,"{ramp_id}",{f_val:.6f}')
    ctrl_val = 1.0 if intact_glazing else -1.0
    lines.append(f'CTRL,"BREACH_CTRL",{ctrl_val:.1f}')
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_path, ext_path)


def _read_latest_devc_time(devc_path: Path) -> Optional[float]:
    """Read the latest flushed simulation timestamp from CHID_devc.csv without locking."""
    if not devc_path.exists():
        return None
    try:
        lines = devc_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(lines) < 3:
            return None
        last = lines[-1].strip()
        if not last:
            return None
        return float(last.split(",")[0])
    except Exception:
        return None


def _parse_csv_series(csv_path: Path) -> Dict[str, List[float]]:
    """Parse FDS _hrr.csv or _devc.csv (units row 0, header row 1, numeric rows 2+)."""
    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        return {}
    headers = [h.strip().strip('"') for h in next(csv.reader([lines[1]]))]
    out: Dict[str, List[float]] = {h: [] for h in headers}
    for row in csv.reader(lines[2:]):
        if len(row) < len(headers):
            continue
        try:
            vals = [float(x) for x in row[: len(headers)]]
        except ValueError:
            continue
        for h, v in zip(headers, vals):
            out[h].append(v)
    return out


def run_twoway_vs_oneway_study(
    fds_bin_path: str | Path,
    work_dir: str | Path,
    t_end: float = 48.0,
    dt_external: float = 2.0,
    deflection_breach_limit_mm: float = 9.0,
    temp_breach_limit_C: float = 360.0,
) -> Dict[str, Any]:
    """
    Execute both:
      1. Live 2-way lockstep coupled FDS <-> 3D scikit-fem simulation (`twoway_coupled`), and
      2. Baseline 1-way uncoupled FDS -> 3D scikit-fem simulation (`oneway_baseline`)
    under identical compartment geometry, burner fuel demand, and structural header properties,
    returning full quantitative fire & 3D structural comparison metrics.
    """
    fds_bin = Path(fds_bin_path).resolve()
    if not fds_bin.exists():
        raise FileNotFoundError(f"Compiled FDS executable not found: {fds_bin}")

    base_dir = Path(work_dir).resolve()
    twoway_dir = base_dir / "twoway_live_run"
    oneway_dir = base_dir / "oneway_baseline_run"
    for d in (twoway_dir, oneway_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # Clean macOS OpenMPI runtime environment
    env = os.environ.copy()
    env.pop("OPAL_PREFIX", None)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"

    # Build identical 3D light-gauge steel ceiling-soffit glazing-header I-beam (L=2.8 m, z=2.06..2.20 m)
    def make_header_solver() -> Tuple[Any, Skfem3DThermomechanicalSolver]:
        beam = build_3d_structural_beam_mesh(
            span_L=2.8,
            x_origin=0.2,
            y_center=1.0,
            z_bottom=2.06,
            flange_width=0.10,
            flange_thick=0.0018,
            web_height=0.1364,
            web_thick=0.0016,
            nx=24,
            include_concrete_slab=False,
        )
        solver = Skfem3DThermomechanicalSolver(
            beam,
            T_init_C=20.0,
            steel_emissivity=0.80,
            distributed_load_N_m=3200.0,
            use_quadratic_mechanics=False,  # Fast 3D Hex1 (~0.15s/step) during live lockstep!
        )
        return beam, solver

    # -----------------------------------------------------------------------
    # PART A: LIVE TWO-WAY LOCKSTEP FDS <-> 3D SCIKIT-FEM SIMULATION
    # -----------------------------------------------------------------------
    chid_2w = "twoway_coupled"
    ext_fn = "fem_to_fds.csv"
    hb_fn = "fds_wake.txt"
    fds_2w_path = twoway_dir / f"{chid_2w}.fds"
    fds_2w_path.write_text(
        generate_compartment_breach_fds_deck(
            chid=chid_2w,
            two_way=True,
            t_end=t_end,
            dt_external=dt_external,
            external_filename=ext_fn,
            heartbeat_filename=hb_fn,
        ),
        encoding="utf-8",
    )

    ext_path = twoway_dir / ext_fn
    hb_path = twoway_dir / hb_fn
    devc_2w_path = twoway_dir / f"{chid_2w}_devc.csv"
    smv_2w_path = twoway_dir / f"{chid_2w}.smv"
    log_2w_path = twoway_dir / f"{chid_2w}.log"

    _write_external_control_file(
        ext_path,
        {
            "TSURF_BEAM_W": 20.0,
            "TSURF_BEAM_M": 20.0,
            "TSURF_BEAM_E": 20.0,
            "TSURF_GLAZING": 20.0,
        },
        intact_glazing=True,
    )

    beam_2w, solver_2w = make_header_solver()
    init_m2 = solver_2w.solve_thermomechanics()

    twoway_exchange_log: List[Dict[str, Any]] = []
    twoway_fem_history = {
        "time_s": [0.0],
        "midspan_deflection_mm": [round(init_m2["midspan_deflection_mm"], 3)],
        "T_bottom_flange_mean_C": [20.0],
        "T_bottom_flange_max_C": [20.0],
        "T_web_mean_C": [20.0],
        "T_top_flange_mean_C": [20.0],
        "glazing_intact": [True],
    }

    t0_2w = time.perf_counter()
    log_fh = log_2w_path.open("w", encoding="utf-8")
    proc_2w = subprocess.Popen(
        ["mpirun", "-np", "2", str(fds_bin), f"{chid_2w}.fds"],
        cwd=str(twoway_dir),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )

    last_coupled_devc_t = 0.0
    glazing_intact = True
    breach_time_s: Optional[float] = None
    breach_trigger_reason: Optional[str] = None
    heartbeats_consumed = 0

    x_zones = [
        ("TSURF_BEAM_W", 0.2, 1.0),
        ("TSURF_BEAM_M", 1.0, 2.0),
        ("TSURF_BEAM_E", 2.0, 3.0),
    ]

    try:
        # Wait for FDS initialization (.smv creation)
        wait_start = time.perf_counter()
        while not smv_2w_path.exists():
            if proc_2w.poll() is not None:
                raise RuntimeError(f"FDS exited prematurely before creating .smv; check {log_2w_path}")
            if time.perf_counter() - wait_start > 60.0:
                raise TimeoutError("Timed out waiting for FDS .smv creation")
            time.sleep(0.05)

        # Lockstep coupling loop while FDS is running
        prev_seen_t: Optional[float] = None
        stable_since: Optional[float] = None

        while proc_2w.poll() is None:
            cur_t = _read_latest_devc_time(devc_2w_path)
            now = time.perf_counter()

            if cur_t is not None and cur_t >= last_coupled_devc_t + dt_external - 0.25:
                if prev_seen_t is None or cur_t > prev_seen_t + 1e-6:
                    prev_seen_t = cur_t
                    stable_since = now
                elif stable_since is not None and (now - stable_since) >= 0.16:
                    # FDS has reached T > T_EXTERNAL and is parked in READ_EXTERNAL_FILE!
                    case_live = parse_smv_file(smv_2w_path)
                    bndf_live = extract_consolidated_bndf(case_live)
                    mapper_live = DirectionalBNDFMapper(
                        bndf_live,
                        obst_only=True,
                        bbox_filter=(0.15, 3.05, 0.65, 1.35, 1.90, 2.25),
                    )
                    mapped_live = mapper_live.project_onto_facets(
                        solver_2w.f_centers,
                        solver_2w.f_normals,
                        k_neighbors=4,
                        max_search_radius=0.5,
                        unexposed_z_top=2.20,
                    )

                    # Advance 3D scikit-fem model from solver_2w.current_time to cur_t
                    dt_fem = max(0.01, float(cur_t - solver_2w.current_time))
                    ast_latest_K = mapped_live["ast_K"][-1]
                    hc_latest = mapped_live["hc"][-1]
                    n_sub = max(1, int(np.ceil(dt_fem / 1.0)))
                    for _ in range(n_sub):
                        solver_2w.advance_thermal_step(dt_fem / n_sub, ast_latest_K, hc_latest)

                    mech_live = solver_2w.solve_thermomechanics()
                    zone_temps = solver_2w.get_zone_surface_temperatures_C(x_zones)
                    # Estimate glazing header-adjacent temperature
                    zone_temps["TSURF_GLAZING"] = 0.75 * zone_temps["TSURF_BEAM_E"] + 0.25 * 20.0

                    abs_uz_mm = abs(mech_live["midspan_deflection_mm"])
                    t_max_flange = mech_live["T_bottom_flange_max_C"]

                    if glazing_intact and (
                        abs_uz_mm >= deflection_breach_limit_mm or t_max_flange >= temp_breach_limit_C
                    ):
                        glazing_intact = False
                        breach_time_s = float(cur_t)
                        if abs_uz_mm >= deflection_breach_limit_mm:
                            breach_trigger_reason = (
                                f"3D mid-span deflection |uz|={abs_uz_mm:.2f} mm >= glazing pocket clearance limit ({deflection_breach_limit_mm:.1f} mm)"
                            )
                        else:
                            breach_trigger_reason = (
                                f"Flange peak temperature {t_max_flange:.1f} C >= {temp_breach_limit_C:.1f} C"
                            )

                    # Write updated EXTERNAL_FILENAME and touch EXTERNAL_HEARTBEAT_FILENAME
                    _write_external_control_file(ext_path, zone_temps, intact_glazing=glazing_intact)
                    hb_path.write_text("", encoding="utf-8")

                    # Confirm FDS consumes & deletes heartbeat file (or finishes T_END)
                    w0 = time.perf_counter()
                    while hb_path.exists() and proc_2w.poll() is None:
                        if time.perf_counter() - w0 > 15.0:
                            break
                        time.sleep(0.02)
                    if not hb_path.exists():
                        heartbeats_consumed += 1

                    last_coupled_devc_t = cur_t
                    prev_seen_t = None
                    stable_since = None

                    twoway_fem_history["time_s"].append(round(float(cur_t), 3))
                    twoway_fem_history["midspan_deflection_mm"].append(
                        round(mech_live["midspan_deflection_mm"], 3)
                    )
                    twoway_fem_history["T_bottom_flange_mean_C"].append(
                        round(mech_live["T_bottom_flange_mean_C"], 2)
                    )
                    twoway_fem_history["T_bottom_flange_max_C"].append(
                        round(mech_live["T_bottom_flange_max_C"], 2)
                    )
                    twoway_fem_history["T_web_mean_C"].append(round(mech_live["T_web_mean_C"], 2))
                    twoway_fem_history["T_top_flange_mean_C"].append(
                        round(mech_live["T_top_flange_mean_C"], 2)
                    )
                    twoway_fem_history["glazing_intact"].append(bool(glazing_intact))

                    twoway_exchange_log.append(
                        {
                            "sync_time_s": round(float(cur_t), 3),
                            "mean_beam_ast_C": round(float(np.mean(mapped_live["ast_C"][-1])), 2),
                            "zone_surface_temps_C": {k: round(v, 2) for k, v in zone_temps.items()},
                            "midspan_deflection_mm": round(mech_live["midspan_deflection_mm"], 3),
                            "glazing_intact": bool(glazing_intact),
                        }
                    )
            time.sleep(0.03)

        rc_2w = proc_2w.wait(timeout=30)
    finally:
        log_fh.close()
        if proc_2w.poll() is None:
            proc_2w.kill()
        if hb_path.exists():
            hb_path.unlink()

    if rc_2w != 0:
        raise RuntimeError(f"Two-way FDS run failed with exit code {rc_2w}; see {log_2w_path}")

    # Final step to T_END if FDS completed final partial interval after last sync
    case_2w_final = parse_smv_file(smv_2w_path)
    bndf_2w_final = extract_consolidated_bndf(case_2w_final)
    t_final_2w = float(bndf_2w_final["times"][-1])
    if t_final_2w > solver_2w.current_time + 0.05:
        mapper_2w_f = DirectionalBNDFMapper(
            bndf_2w_final, obst_only=True, bbox_filter=(0.15, 3.05, 0.65, 1.35, 1.90, 2.25)
        )
        mapped_2w_f = mapper_2w_f.project_onto_facets(
            solver_2w.f_centers, solver_2w.f_normals, unexposed_z_top=2.20
        )
        solver_2w.advance_thermal_step(
            t_final_2w - solver_2w.current_time, mapped_2w_f["ast_K"][-1], mapped_2w_f["hc"][-1]
        )
        m_f = solver_2w.solve_thermomechanics()
        twoway_fem_history["time_s"].append(round(t_final_2w, 3))
        twoway_fem_history["midspan_deflection_mm"].append(round(m_f["midspan_deflection_mm"], 3))
        twoway_fem_history["T_bottom_flange_mean_C"].append(round(m_f["T_bottom_flange_mean_C"], 2))
        twoway_fem_history["T_bottom_flange_max_C"].append(round(m_f["T_bottom_flange_max_C"], 2))
        twoway_fem_history["T_web_mean_C"].append(round(m_f["T_web_mean_C"], 2))
        twoway_fem_history["T_top_flange_mean_C"].append(round(m_f["T_top_flange_mean_C"], 2))
        twoway_fem_history["glazing_intact"].append(bool(glazing_intact))

    wall_2w = time.perf_counter() - t0_2w

    # -----------------------------------------------------------------------
    # PART B: ONE-WAY BASELINE FDS + 3D SCIKIT-FEM SIMULATION
    # -----------------------------------------------------------------------
    chid_1w = "oneway_baseline"
    fds_1w_path = oneway_dir / f"{chid_1w}.fds"
    fds_1w_path.write_text(
        generate_compartment_breach_fds_deck(chid=chid_1w, two_way=False, t_end=t_end),
        encoding="utf-8",
    )
    t0_1w = time.perf_counter()
    with (oneway_dir / f"{chid_1w}.log").open("w", encoding="utf-8") as lf1:
        subprocess.run(
            ["mpirun", "-np", "2", str(fds_bin), f"{chid_1w}.fds"],
            cwd=str(oneway_dir),
            env=env,
            stdout=lf1,
            stderr=subprocess.STDOUT,
            check=True,
        )

    case_1w = parse_smv_file(oneway_dir / f"{chid_1w}.smv")
    bndf_1w = extract_consolidated_bndf(case_1w)
    beam_1w, solver_1w = make_header_solver()
    mapper_1w = DirectionalBNDFMapper(
        bndf_1w, obst_only=True, bbox_filter=(0.15, 3.05, 0.65, 1.35, 1.90, 2.25)
    )
    mapped_1w = mapper_1w.project_onto_facets(
        solver_1w.f_centers, solver_1w.f_normals, unexposed_z_top=2.20
    )

    init_m1 = solver_1w.solve_thermomechanics()
    oneway_fem_history = {
        "time_s": [0.0],
        "midspan_deflection_mm": [round(init_m1["midspan_deflection_mm"], 3)],
        "T_bottom_flange_mean_C": [20.0],
        "T_bottom_flange_max_C": [20.0],
        "T_web_mean_C": [20.0],
        "T_top_flange_mean_C": [20.0],
    }
    for s in range(1, len(mapper_1w.times)):
        dt_s = float(mapper_1w.times[s] - mapper_1w.times[s - 1])
        ast_mid = 0.5 * (mapped_1w["ast_K"][s - 1] + mapped_1w["ast_K"][s])
        hc_mid = 0.5 * (mapped_1w["hc"][s - 1] + mapped_1w["hc"][s])
        solver_1w.advance_thermal_step(dt_s, ast_mid, hc_mid)
        m1 = solver_1w.solve_thermomechanics()
        oneway_fem_history["time_s"].append(round(float(mapper_1w.times[s]), 3))
        oneway_fem_history["midspan_deflection_mm"].append(round(m1["midspan_deflection_mm"], 3))
        oneway_fem_history["T_bottom_flange_mean_C"].append(round(m1["T_bottom_flange_mean_C"], 2))
        oneway_fem_history["T_bottom_flange_max_C"].append(round(m1["T_bottom_flange_max_C"], 2))
        oneway_fem_history["T_web_mean_C"].append(round(m1["T_web_mean_C"], 2))
        oneway_fem_history["T_top_flange_mean_C"].append(round(m1["T_top_flange_mean_C"], 2))

    wall_1w = time.perf_counter() - t0_1w

    # -----------------------------------------------------------------------
    # PART C: QUANTITATIVE 1-WAY VS 2-WAY COMPARISON METRICS
    # -----------------------------------------------------------------------
    hrr_2w = _parse_csv_series(twoway_dir / f"{chid_2w}_hrr.csv")
    hrr_1w = _parse_csv_series(oneway_dir / f"{chid_1w}_hrr.csv")
    devc_2w = _parse_csv_series(devc_2w_path)
    devc_1w = _parse_csv_series(oneway_dir / f"{chid_1w}_devc.csv")

    t_hrr_2w = np.asarray(hrr_2w["Time"])
    q_hrr_2w = np.asarray(hrr_2w["HRR"])
    t_hrr_1w = np.asarray(hrr_1w["Time"])
    q_hrr_1w = np.asarray(hrr_1w["HRR"])

    post_t = (breach_time_s + 4.0) if breach_time_s is not None else (0.5 * t_end)
    post_hrr_2w = float(np.mean(q_hrr_2w[t_hrr_2w >= post_t]))
    post_hrr_1w = float(np.mean(q_hrr_1w[t_hrr_1w >= post_t]))

    t_d2 = np.asarray(devc_2w["Time"])
    t_d1 = np.asarray(devc_1w["Time"])
    post_tc_2w = float(np.mean(np.asarray(devc_2w["TC_UPPER_MID"])[t_d2 >= post_t]))
    post_tc_1w = float(np.mean(np.asarray(devc_1w["TC_UPPER_MID"])[t_d1 >= post_t]))
    post_o2_2w = float(np.mean(np.asarray(devc_2w["O2_LOWER"])[t_d2 >= post_t]))
    post_o2_1w = float(np.mean(np.asarray(devc_1w["O2_LOWER"])[t_d1 >= post_t]))

    peak_def_2w = float(np.min(twoway_fem_history["midspan_deflection_mm"]))
    peak_def_1w = float(np.min(oneway_fem_history["midspan_deflection_mm"]))
    peak_T_2w = float(np.max(twoway_fem_history["T_bottom_flange_mean_C"]))
    peak_T_1w = float(np.max(oneway_fem_history["T_bottom_flange_mean_C"]))

    return {
        "coupling_mechanism": {
            "fds_namelists": ["&TIME DT_EXTERNAL, DT_EXTERNAL_HEARTBEAT, EXTERNAL_HEARTBEAT_FILENAME", "&MISC EXTERNAL_FILENAME"],
            "dt_external_s": dt_external,
            "heartbeats_consumed_by_fds": heartbeats_consumed,
            "total_sync_exchanges": len(twoway_exchange_log),
            "breach_triggered": not glazing_intact,
            "breach_time_s": breach_time_s,
            "breach_trigger_reason": breach_trigger_reason,
            "deflection_limit_mm": deflection_breach_limit_mm,
        },
        "comparison_summary": {
            "post_breach_mean_HRR_oneway_kW": round(post_hrr_1w, 2),
            "post_breach_mean_HRR_twoway_kW": round(post_hrr_2w, 2),
            "post_breach_HRR_amplification_ratio": round(post_hrr_2w / max(1.0, post_hrr_1w), 3),
            "post_breach_upper_gas_temp_oneway_C": round(post_tc_1w, 2),
            "post_breach_upper_gas_temp_twoway_C": round(post_tc_2w, 2),
            "post_breach_lower_O2_volfrac_oneway": round(post_o2_1w, 4),
            "post_breach_lower_O2_volfrac_twoway": round(post_o2_2w, 4),
            "peak_steel_flange_mean_temp_oneway_C": round(peak_T_1w, 2),
            "peak_steel_flange_mean_temp_twoway_C": round(peak_T_2w, 2),
            "peak_midspan_deflection_oneway_mm": round(peak_def_1w, 3),
            "peak_midspan_deflection_twoway_mm": round(peak_def_2w, 3),
            "deflection_amplification_ratio": round(abs(peak_def_2w) / max(0.01, abs(peak_def_1w)), 3),
            "twoway_wall_time_s": round(wall_2w, 2),
            "oneway_wall_time_s": round(wall_1w, 2),
        },
        "twoway_exchange_log": twoway_exchange_log,
        "twoway_fem_history": twoway_fem_history,
        "oneway_fem_history": oneway_fem_history,
        "twoway_fire_series": {
            "time_hrr_s": [round(float(x), 3) for x in t_hrr_2w],
            "hrr_kW": [round(float(x), 2) for x in q_hrr_2w],
            "time_devc_s": [round(float(x), 3) for x in t_d2[::2]],
            "upper_gas_temp_C": [round(float(x), 2) for x in devc_2w["TC_UPPER_MID"][::2]],
            "lower_O2_volfrac": [round(float(x), 5) for x in devc_2w["O2_LOWER"][::2]],
            "beam_ast_mid_C": [round(float(x), 2) for x in devc_2w["AST_BEAM_BOT_MID"][::2]],
            "beam_twall_fds_mid_C": [round(float(x), 2) for x in devc_2w["TWALL_BEAM_BOT_MID"][::2]],
        },
        "oneway_fire_series": {
            "time_hrr_s": [round(float(x), 3) for x in t_hrr_1w],
            "hrr_kW": [round(float(x), 2) for x in q_hrr_1w],
            "time_devc_s": [round(float(x), 3) for x in t_d1[::2]],
            "upper_gas_temp_C": [round(float(x), 2) for x in devc_1w["TC_UPPER_MID"][::2]],
            "lower_O2_volfrac": [round(float(x), 5) for x in devc_1w["O2_LOWER"][::2]],
            "beam_ast_mid_C": [round(float(x), 2) for x in devc_1w["AST_BEAM_BOT_MID"][::2]],
            "beam_twall_fds_mid_C": [round(float(x), 2) for x in devc_1w["TWALL_BEAM_BOT_MID"][::2]],
        },
        "artifacts": {
            "twoway_fds_deck": str(fds_2w_path),
            "twoway_smv": str(smv_2w_path),
            "twoway_external_csv": str(ext_path),
            "oneway_fds_deck": str(fds_1w_path),
            "oneway_smv": str(oneway_dir / f"{chid_1w}.smv"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run live lockstep two-way coupled FDS <-> 3D scikit-fem fire-structure simulation."
    )
    parser.add_argument("--fds-bin", type=Path, required=True, help="Path to compiled FDS binary")
    parser.add_argument("--work-dir", type=Path, required=True, help="Working directory for runs")
    parser.add_argument("--t-end", type=float, default=48.0)
    parser.add_argument("--dt-external", type=float, default=2.0)
    args = parser.parse_args()

    res = run_twoway_vs_oneway_study(
        fds_bin_path=args.fds_bin,
        work_dir=args.work_dir,
        t_end=args.t_end,
        dt_external=args.dt_external,
    )
    print(json.dumps(res["comparison_summary"], indent=2))


if __name__ == "__main__":
    main()
