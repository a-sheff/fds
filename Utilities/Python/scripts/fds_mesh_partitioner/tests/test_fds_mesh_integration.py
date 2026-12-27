#!/usr/bin/env python3
"""End-to-end verification and live MPI FDS integration test suite for fds_mesh_partitioner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PARENT_DIR = os.path.dirname(PKG_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from fds_mesh_partitioner.fds_deck_mesher import (
    compute_fire_d_star,
    mesh_fds_deck,
    parse_fds_namelists,
    run_fds_setup_check,
)
from fds_mesh_partitioner.mesh_tiler import partition_and_balance_building, prepare_conformal_grid
from fds_mesh_partitioner.mpi_balancer import (
    build_mesh_graph,
    evaluate_rank_loads,
    factor_5_smooth,
)


def _resolve_fds_and_mpirun() -> tuple[str | None, str | None]:
    """Locate FDS and mpirun binaries from env overrides, repo Build dir, or PATH."""
    fds_bin = os.environ.get("FDS_BIN")
    if not fds_bin:
        repo_fds = os.path.abspath(
            os.path.join(PKG_ROOT, "..", "..", "..", "..", "Build", "ompi_gnu_osx", "fds_ompi_gnu_osx")
        )
        if os.path.isfile(repo_fds) and os.access(repo_fds, os.X_OK):
            fds_bin = repo_fds
        else:
            fds_bin = shutil.which("fds")
    mpirun_bin = os.environ.get("MPIRUN_BIN")
    if not mpirun_bin:
        for cand in ("/opt/homebrew/bin/mpirun", shutil.which("mpirun")):
            if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
                mpirun_bin = cand
                break
    return fds_bin, mpirun_bin


def test_5_smooth_and_conformal_transition_ring() -> None:
    """Verify 5-smooth factorization, automatic 1-2-4 buffer injection, and MILP halo parity."""
    for bad_n in (1, 2, 3, 7, 11, 14, 21, 28, 56):
        ok, *_ = factor_5_smooth(bad_n)
        assert not ok, f"Expected {bad_n} to fail 5-smooth rule"

    for good_n in (4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 27, 30, 32, 36, 40, 48, 64):
        ok, a, b, c = factor_5_smooth(good_n)
        assert ok and (2**a) * (3**b) * (5**c) == good_n

    # Direct 1-touching-4 input must automatically receive an >= 8-unit req==2 buffer so no 4:1 jump occurs
    raw_req = np.zeros((48, 32, 32), dtype=np.uint8)
    raw_req[:, :, :] = 4
    raw_req[16:32, 8:24, 0:16] = 1
    prepped = prepare_conformal_grid(raw_req)
    assert np.all(prepped[16:32, 8:24, 0:16] == 1)
    # Check that no req==1 voxel is adjacent to a req==4 voxel
    assert not np.any((prepped[:-1, :, :] == 1) & (prepped[1:, :, :] == 4))
    assert not np.any((prepped[:, :-1, :] == 1) & (prepped[:, 1:, :] == 4))
    assert not np.any((prepped[:, :, :-1] == 1) & (prepped[:, :, 1:] == 4))

    meshes, stats = partition_and_balance_building(raw_req, n_ranks=8, require_all_ranks=True, milp_time_limit=1.0)
    w_arr, e_list = build_mesh_graph(meshes, check_alignment=True)
    ranks = [m["rank"] for m in meshes]
    # Monotonic contiguous MPI_PROCESS check (FDS READ_MESH ERROR 117/118/122)
    assert ranks[0] == 0
    for i in range(1, len(ranks)):
        assert 0 <= ranks[i] - ranks[i - 1] <= 1
    loads = evaluate_rank_loads(w_arr, e_list, ranks, n_ranks=8)
    assert abs(float(np.max(loads)) + 400.0 * len(meshes) - stats["step_cost"]) < 1e-6


def test_pyrosim_deck_mesher_void_carving_and_zone_pres() -> None:
    """Verify PyroSim/FDS deck parsing, D* sizing, exterior OBST carving, and &ZONE &PRES injection."""
    sample_deck = """
&HEAD CHID='l_rack_warehouse', TITLE='PyroSim L-Warehouse with Exterior Solid Dead-Space' /
&TIME T_END=30.0 /
&DUMP DT_DEVC=1.0, SMOKE3D=.TRUE. /

! Original coarse uniform single bounding-box mesh (32m x 24m x 8m)
&MESH ID='RAW_BBOX', IJK=64,48,16, XB=0.0,32.0,0.0,24.0,0.0,8.0 /

&REAC FUEL='PROPANE', SOOT_YIELD=0.015 /
&SURF ID='RACK_BURNER', HRRPUA=1000.0, COLOR='ORANGE' /

! Exterior solid dead-space block carving the NE quadrant [16..32, 12..24, 0..8] into an L-shape
&OBST XB=16.0,32.0,12.0,24.0,0.0,8.0, SURF_ID='INERT' /

! Thin interior partition wall with doorway &HOLE (must remain covered, doorway buffered at <=2x)
&OBST XB=15.6,16.0,0.0,12.0,0.0,8.0, SURF_ID='INERT' /
&HOLE XB=15.5,16.1,4.0,8.0,0.0,4.0 /

! Flue-space design fire (2m x 2m = 4 m^2 * 1000 kW/m^2 = 4000 kW)
&OBST XB=7.0,9.0,11.0,13.0,0.0,1.0, SURF_IDS='RACK_BURNER','INERT','INERT' /
&VENT XB=32.0,32.0,2.0,10.0,0.0,4.0, SURF_ID='OPEN' /
&ZONE ID='WEST_HALL', XYZ=4.0,4.0,2.0 /
&DEVC ID='TC_CEIL', XYZ=8.0,12.0,7.5, QUANTITY='TEMPERATURE' /
&TAIL /
"""
    d_star_expected = compute_fire_d_star(4000.0)
    assert 1.60 < d_star_expected < 1.75

    out_deck, meshes, summary = mesh_fds_deck(
        sample_deck,
        mpi_ranks=8,
        cli_dx_fine=0.25,
        tighten_zone_pres=True,
        milp_time_limit=1.5,
    )

    assert "\r" not in out_deck
    assert abs(summary["d_star"] - d_star_expected) <= 1e-4 * d_star_expected
    assert summary["n_meshes"] >= 8
    assert summary["mpi_ranks_used"] == 8

    # Uniform 0.25m bounding box has 128 * 96 * 32 = 393,216 cells; void carving + grading must cut >80%!
    assert summary["total_cells"] < 0.20 * (128 * 96 * 32)

    parsed = parse_fds_namelists(out_deck)
    mesh_recs = [r for r in parsed if r.group == "MESH"]
    pres_recs = [r for r in parsed if r.group == "PRES"]
    assert len(mesh_recs) == len(meshes)
    assert all(r.params.get("CHECK_MESH_ALIGNMENT") is True for r in mesh_recs)
    if summary["has_2to1_interface"]:
        assert len(pres_recs) == 1
        assert int(pres_recs[0].params["MAX_PRESSURE_ITERATIONS"]) >= 100


def test_live_mpi_fds_setup_and_transient_poisson() -> None:
    """Run a live 4-rank transient FDS simulation (T_END=0.05 s) across a void-carved
    conformal 1:1 + 2:1 multi-mesh fire compartment to exercise FFT + MESH_EXCHANGE.
    """
    fds_bin, mpirun_bin = _resolve_fds_and_mpirun()
    if not fds_bin or not mpirun_bin:
        raise unittest.SkipTest("FDS or mpirun binary not available")

    raw_transient_deck = """
&HEAD CHID='transient_conformal_check', TITLE='Live MPI Conformal 2:1 Transient FDS Test' /
&TIME T_END=0.05 /
&DUMP SMOKE3D=.TRUE. /
&MESH ID='RAW', IJK=32,24,16, XB=0.0,16.0,0.0,12.0,0.0,8.0 /
&OBST XB=8.0,16.0,6.0,12.0,0.0,8.0, SURF_ID='INERT' /
&REAC FUEL='PROPANE', SOOT_YIELD=0.01 /
&SURF ID='BURNER', HRRPUA=800.0, COLOR='RED' /
&OBST XB=3.0,5.0,5.0,7.0,0.0,1.0, SURF_IDS='BURNER','INERT','INERT' /
&VENT XB=16.0,16.0,1.0,5.0,0.0,4.0, SURF_ID='OPEN' /
&TAIL /
"""
    meshed_deck, _ms, _sum = mesh_fds_deck(
        raw_transient_deck,
        mpi_ranks=4,
        cli_dx_fine=0.25,
        milp_time_limit=1.0,
    )
    res_trans = run_fds_setup_check(
        meshed_deck,
        t_end=0.05,
        fds_bin=fds_bin,
        mpirun_bin=mpirun_bin,
        timeout_sec=90.0,
    )
    assert res_trans["passed"], f"Live transient MPI FDS run failed: {res_trans['stderr_summary']}"
    assert "FDS completed successfully" in (res_trans["stderr_summary"] + "\n" + res_trans["out_tail"])


def test_cli_end_to_end_file_workflow() -> None:
    """Test fds_deck_mesher.py as a standalone CLI subprocess with --verify-fds."""
    fds_bin, mpirun_bin = _resolve_fds_and_mpirun()
    if not fds_bin or not mpirun_bin:
        raise unittest.SkipTest("FDS or mpirun binary not available")

    deck_content = """
&HEAD CHID='cli_tunnel_test', TITLE='CLI Twin-Tube Segment' /
&TIME T_END=10.0 /
&REAC FUEL='METHANE' /
&SURF ID='POOL_FIRE', HRRPUA=1500.0 /
&OBST XB=9.0,11.0,1.0,3.0,0.0,0.5, SURF_IDS='POOL_FIRE','INERT','INERT' /
&VENT XB=0.0,0.0,0.0,4.0,0.0,4.0, SURF_ID='OPEN' /
&VENT XB=20.0,20.0,0.0,4.0,0.0,4.0, SURF_ID='OPEN' /
&TAIL /
"""
    with tempfile.TemporaryDirectory(prefix="fds_cli_test_") as tmpdir:
        in_fds = os.path.join(tmpdir, "tunnel_in.fds")
        out_fds = os.path.join(tmpdir, "tunnel_out.fds")
        rep_json = os.path.join(tmpdir, "report.json")
        with open(in_fds, "w", encoding="utf-8", newline="\n") as f:
            f.write(deck_content)

        proc = subprocess.run(
            [
                sys.executable,
                "fds_deck_mesher.py",
                in_fds,
                "-o",
                out_fds,
                "--mpi-ranks",
                "4",
                "--dx-fine",
                "0.25",
                "--fluid-xb",
                "0,20,0,4,0,4",
                "--fluid-xb",
                "0,20,8,12,0,4",
                "--fluid-xb",
                "8,12,4,8,0,4",
                "--verify-fds",
                "--fds-bin",
                fds_bin,
                "--mpirun-bin",
                mpirun_bin,
                "--json-report",
                rep_json,
            ],
            cwd=PKG_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed: {proc.stdout}\n{proc.stderr}"
        cli_out = json.loads(proc.stdout)
        assert cli_out["fds_verified"] is True
        assert os.path.isfile(out_fds)
        assert os.path.isfile(rep_json)


class FDSMeshPartitionerIntegrationSuite(unittest.TestCase):
    """Standard-library unittest wrapper so `python3 -m unittest` and direct execution work."""

    def test_01_5_smooth_and_conformal_transition_ring(self) -> None:
        test_5_smooth_and_conformal_transition_ring()

    def test_02_pyrosim_deck_mesher_void_carving_and_zone_pres(self) -> None:
        test_pyrosim_deck_mesher_void_carving_and_zone_pres()

    def test_03_live_mpi_fds_setup_and_transient_poisson(self) -> None:
        test_live_mpi_fds_setup_and_transient_poisson()

    def test_04_cli_end_to_end_file_workflow(self) -> None:
        test_cli_end_to_end_file_workflow()


if __name__ == "__main__":
    unittest.main(verbosity=2)
