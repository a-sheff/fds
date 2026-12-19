#!/usr/bin/env python3
"""
Verification & Unit Test Suite for Prototype 4 (`Utilities/Python/structural_vtkhdf/`).

Tests:
  1. Strict SI unit consistency (Kelvin vs Celsius, W/m^2) of Wickstrom's nonlinear AST flux
     and 3D transient thermal energy conservation in `scikit-fem`.
  2. Analytical 3D I-beam thermal-bowing benchmark (< 0.5% error vs exact curvature L^2/8).
  3. Directional surface-normal-aware KD-tree projection isolation across -Z, +Z, -Y, +Y faces.
  4. End-to-end inspection of generated ParaView VTKHDF v2.1 archives (chunk compression > 3x),
     CalculiX (.inp), OpenSeesPy (.py), SAFIR (.tem), and live 2-way coupled FDS results.
"""

from __future__ import annotations

import ast as py_ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
from skfem import Basis, ElementHexS2, ElementVector, LinearForm, asm, condense, solve
from skfem.helpers import sym_grad, trace
from skfem.models.elasticity import lame_parameters, linear_elasticity

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "Utilities" / "Python"))

from structural_vtkhdf.bndf_to_fem import (
    DirectionalBNDFMapper,
    KELVIN_OFFSET,
    STEFAN_BOLTZMANN,
    Skfem3DThermomechanicalSolver,
    build_3d_structural_beam_mesh,
    export_calculix_inp,
    export_openseespy_script,
    find_ccx_binary,
    find_openseespy_python,
    run_calculix_subprocess,
    run_oneway_bndf_to_fem,
    run_openseespy_subprocess,
    steel_conductivity_ec3,
    steel_specific_heat_ec3,
    steel_thermal_strain_ec3,
    steel_youngs_modulus_ec3,
    wickstrom_net_heat_flux_w_m2,
)
from structural_vtkhdf.fds_vtkhdf_exporter import inspect_vtkhdf_compliance, quantize_float32


class TestPrototype4StructuralVTKHDF(unittest.TestCase):
    def test_wickstrom_ast_units_and_ec3_properties(self) -> None:
        """Verify strict Kelvin/W-m2 Wickstrom AST flux and Eurocode 3 steel properties."""
        # At thermal equilibrium T_surf == T_AST, net flux must vanish to machine precision
        T_ast_K = np.array([293.15, 873.15, 1173.15])
        q_eq = wickstrom_net_heat_flux_w_m2(T_ast_K, T_ast_K, np.array([25.0, 35.0, 40.0]), 0.80)
        np.testing.assert_allclose(q_eq, 0.0, atol=1e-10)

        # Check explicit numeric value at T_AST = 800 C (1073.15 K), T_s = 20 C (293.15 K), eps=0.8, hc=25 W/m2/K
        q_hot = float(
            wickstrom_net_heat_flux_w_m2(
                np.array([800.0 + KELVIN_OFFSET]),
                np.array([20.0 + KELVIN_OFFSET]),
                np.array([25.0]),
                0.80,
            )[0]
        )
        expected_q = 0.80 * STEFAN_BOLTZMANN * (1073.15**4 - 293.15**4) + 25.0 * (800.0 - 20.0)
        self.assertAlmostEqual(q_hot, expected_q, places=5)
        self.assertGreater(q_hot, 70_000.0)  # ~79.3 kW/m^2 in SI W/m^2 (not 79.3 W/m^2!)

        # Eurocode 3 Table 3.1 Young's modulus retention at 20 C (1.0) and 600 C (0.31)
        E_vals = steel_youngs_modulus_ec3(np.array([293.15, 873.15]), E_20=210.0e9)
        self.assertAlmostEqual(E_vals[0] / 210.0e9, 1.00, places=5)
        self.assertAlmostEqual(E_vals[1] / 210.0e9, 0.31, places=5)

        # Eurocode 3 thermal strain vanishes at 20 C (293.15 K) and hits 0.011 plateau at 750-860 C
        eps_20 = float(steel_thermal_strain_ec3(np.array([293.15]))[0])
        eps_800 = float(steel_thermal_strain_ec3(np.array([800.0 + KELVIN_OFFSET]))[0])
        self.assertAlmostEqual(eps_20, 0.0, places=7)
        self.assertAlmostEqual(eps_800, 0.011, places=5)

    def test_3d_ibeam_analytical_thermal_bowing(self) -> None:
        """Verify 3D ElementHexS2 I-beam mid-span thermal bowing matches exact -alpha*(dT/H)*L^2/8."""
        beam = build_3d_structural_beam_mesh(
            span_L=3.0,
            x_origin=0.0,
            y_center=0.0,
            z_bottom=0.0,
            flange_width=0.15,
            flange_thick=0.010,
            web_height=0.18,
            web_thick=0.008,
            nx=16,
            include_concrete_slab=False,
        )
        H = beam.steel_height
        basis = Basis(beam.mesh, ElementVector(ElementHexS2()))
        E, nu, alpha, dT = 210.0e9, 0.30, 1.4e-5, 400.0
        lam, mu = lame_parameters(E, nu)
        K = asm(linear_elasticity(lam, mu), basis)

        @LinearForm
        def th_load(v, w):
            return (3.0 * lam + 2.0 * mu) * (alpha * dT * (1.0 - w.x[2] / H)) * trace(sym_grad(v))

        f = asm(th_load, basis)
        p = beam.mesh.p
        n0 = np.where(np.isclose(p[0], 0.0) & np.isclose(p[2], 0.0))[0]
        nL = np.where(np.isclose(p[0], 3.0) & np.isclose(p[2], 0.0))[0]
        D = np.unique(
            np.concatenate(
                [
                    basis.nodal_dofs[0, n0],
                    basis.nodal_dofs[2, n0],
                    [basis.nodal_dofs[1, n0[0]]],
                    basis.nodal_dofs[2, nL],
                    [basis.nodal_dofs[1, nL[0]]],
                ]
            )
        )
        u = solve(*condense(K, f, D=D))
        mid = np.where(np.isclose(p[0], 1.5) & np.isclose(p[2], 0.0))[0]
        uz_fem = float(np.mean(u[basis.nodal_dofs[2, mid]]))
        uz_exact = -alpha * (dT / H) * (3.0**2) / 8.0
        rel_err = abs(uz_fem - uz_exact) / abs(uz_exact)
        self.assertLess(rel_err, 0.005, f"Expected <0.5% error, got {rel_err*100:.3f}%")

    def test_directional_kdtree_mapper_isolation(self) -> None:
        """Verify surface-normal-aware KD-tree separates bottom (-Z), +/-Y web, and top (+Z) AST."""
        synthetic_bndf = {
            "times": np.array([0.0, 60.0], dtype=np.float32),
            "cell_centers": np.array(
                [
                    [1.5, 0.0, 1.80],   # Bottom flange (-Z, IOR=-3) -> 850 C
                    [1.5, -0.05, 1.90], # Fire-side web (-Y, IOR=-2) -> 720 C
                    [1.5, 0.05, 1.90],  # Shadow-side web (+Y, IOR=+2) -> 410 C
                    [1.5, 0.0, 2.00],   # Top surface (+Z, IOR=+3) -> 180 C
                ],
                dtype=np.float32,
            ),
            "iors": np.array([-3, -2, 2, 3], dtype=np.int32),
            "obst_ids": np.array([1, 1, 1, 1], dtype=np.int32),
            "fields": {
                "ADIABATIC SURFACE TEMPERATURE": np.array(
                    [[20.0, 20.0, 20.0, 20.0], [850.0, 720.0, 410.0, 180.0]], dtype=np.float32
                ),
                "HEAT TRANSFER COEFFICIENT": np.array(
                    [[10.0, 10.0, 10.0, 10.0], [35.0, 28.0, 16.0, 9.0]], dtype=np.float32
                ),
            },
        }
        mapper = DirectionalBNDFMapper(synthetic_bndf)
        query_pts = np.array(
            [[1.5, 0.0, 1.80], [1.5, -0.004, 1.90], [1.5, 0.004, 1.90], [1.5, 0.0, 2.00]],
            dtype=np.float64,
        )
        query_normals = np.array(
            [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        res = mapper.project_onto_facets(query_pts, query_normals, k_neighbors=1)
        np.testing.assert_allclose(res["ast_C"][1], [850.0, 720.0, 410.0, 180.0], atol=1e-4)

    def test_3d_transient_thermal_energy_conservation(self) -> None:
        """Verify 3D scikit-fem nonlinear Wickstrom-AST transient solver conserves thermal energy."""
        beam = build_3d_structural_beam_mesh(span_L=1.0, nx=6, include_concrete_slab=False)
        solver = Skfem3DThermomechanicalSolver(beam, distributed_load_N_m=0.0, use_quadratic_mechanics=False)
        nf = solver.f_centers.shape[0]
        ast_K = np.full(nf, 750.0 + KELVIN_OFFSET)
        hc = np.full(nf, 25.0)
        for _ in range(10):
            solver.advance_thermal_step(5.0, ast_K, hc)
        dE = solver.compute_internal_enthalpy_change_J()
        Q_in = solver.cumulative_boundary_energy_J
        rel_err = abs(dE - Q_in) / max(1.0, Q_in)
        self.assertLess(rel_err, 0.01, f"Energy mismatch {rel_err*100:.3f}% exceeded 1%")

    def test_end_to_end_p4_artifacts_if_generated(self) -> None:
        """If p4_fem_vtkhdf_results.json exists, verify VTKHDF v2.1, FEM decks, and 2-way metrics."""
        res_path = REPO_ROOT / "Prototypes_Output" / "P4_Structural_FEM_VTKHDF" / "p4_fem_vtkhdf_results.json"
        if not res_path.exists():
            self.skipTest("End-to-end suite output not yet generated")

        data = json.loads(res_path.read_text(encoding="utf-8"))

        # 1. Verify VTKHDF v2.1 compliance & compression > 3x across EVERY .vtkhdf file in vtkhdf_exports/
        vtk_bench = data["deliverable_1_vtkhdf_v21_benchmark"]
        self.assertGreater(vtk_bench["vtkhdf_v21_gzip"]["overall_hdf5_chunk_compression_ratio"], 3.0)
        vtkhdf_dir = res_path.parent / "vtkhdf_exports"
        all_vtkhdf = sorted(vtkhdf_dir.glob("*.vtkhdf"))
        self.assertGreaterEqual(len(all_vtkhdf), 4)
        for vpath in all_vtkhdf:
            self.assertNotIn("_lzf", vpath.name)
            chk = inspect_vtkhdf_compliance(vpath)
            self.assertTrue(chk["valid_vtkhdf_v21"], f"VTKHDF compliance failed for {vpath.name}: {chk}")
            self.assertEqual(chk["version"], [2, 1])
            self.assertTrue(chk["type_is_ascii"])
            self.assertGreater(
                chk["hdf5_chunk_compression_ratio"],
                3.0,
                f"Chunk ratio {chk['hdf5_chunk_compression_ratio']} <= 3.0 for {vpath.name}",
            )

        # 2. Verify CalculiX, OpenSeesPy (integer tsTag + 5-point -source .dat), and SAFIR .tem syntax
        decks = data["deliverable_2_oneway_bndf_to_3d_fem"]["exported_fem_decks"]
        inp_txt = Path(decks["calculix"]["calculix_inp_path"]).read_text(encoding="utf-8")
        self.assertIn("*COUPLED TEMPERATURE-DISPLACEMENT", inp_txt)
        self.assertIn("*FILM", inp_txt)
        self.assertIn("*RADIATE", inp_txt)

        ops_txt = Path(decks["openseespy"]["openseespy_path"]).read_text(encoding="utf-8")
        py_ast.parse(ops_txt)
        self.assertIn("-beamThermal", ops_txt)
        self.assertIn('ops.timeSeries("Linear", 2)', ops_txt)
        self.assertIn('ops.pattern("Plain", 2, 2)', ops_txt)
        self.assertNotIn('ops.pattern("Plain", 2, "Linear")', ops_txt)
        dat_path = Path(decks["openseespy"]["thermal_dat_path"])
        self.assertTrue(dat_path.exists())
        dat_first_row = dat_path.read_text(encoding="utf-8").splitlines()[0].split()
        self.assertEqual(len(dat_first_row), 6)  # time + 5 depth temperatures

        tem_txt = Path(decks["safir"]["safir_tem_path"]).read_text(encoding="utf-8")
        self.assertIn("NFIBER", tem_txt)
        self.assertIn("NODELINE", tem_txt)
        self.assertIn("YC_ZC", tem_txt)
        self.assertNotIn("FIBER_GEOMETRY_Y_Z_AREA_MAT", tem_txt)
        self.assertIn("TIME", tem_txt)

        # 3. Verify live 2-way lockstep heartbeats & breach feedback
        tw = data["deliverable_3_live_twoway_fds_skfem"]
        self.assertGreater(tw["coupling_mechanism"]["heartbeats_consumed_by_fds"], 5)
        self.assertTrue(tw["coupling_mechanism"]["breach_triggered"])
        self.assertGreater(tw["comparison_summary"]["post_breach_HRR_amplification_ratio"], 2.0)
        self.assertGreater(tw["comparison_summary"]["deflection_amplification_ratio"], 1.20)

    def test_live_calculix_and_openseespy_subprocesses(self) -> None:
        """Execute live CalculiX (ccx) and OpenSeesPy subprocess solves and cross-verify vs 3D scikit-fem."""
        ccx_bin = find_ccx_binary()
        ops_runner = find_openseespy_python()
        self.assertIsNotNone(ccx_bin, "Expected local CalculiX (`ccx`) binary to be installed")
        self.assertIsNotNone(ops_runner, "Expected local `openseespy` Python runner to be installed")

        beam = build_3d_structural_beam_mesh(
            span_L=3.0,
            x_origin=0.0,
            y_center=0.0,
            z_bottom=0.0,
            nx=10,
            include_concrete_slab=True,
        )
        solver = Skfem3DThermomechanicalSolver(
            beam,
            T_init_C=20.0,
            steel_emissivity=0.80,
            concrete_emissivity=0.70,
            distributed_load_N_m=10_000.0,
            use_quadratic_mechanics=True,
        )

        times = np.linspace(0.0, 360.0, 13, dtype=np.float64)
        nf = solver.f_centers.shape[0]
        n_steps = len(times)
        ast_K = np.full((n_steps, nf), 20.0 + KELVIN_OFFSET, dtype=np.float64)
        hc = np.full((n_steps, nf), 9.0, dtype=np.float64)

        bot_set = set(int(v) for v in beam.facet_region_tags["bottom_flange_underside"])
        web_neg_set = set(int(v) for v in beam.facet_region_tags["web_minus_y"])
        web_pos_set = set(int(v) for v in beam.facet_region_tags["web_plus_y"])
        up_set = set(int(v) for v in beam.facet_region_tags["upper_underside"])

        for jf, fid in enumerate(solver.fire_facets):
            ramp = np.minimum(1.0, times / 90.0)
            fid_i = int(fid)
            if fid_i in bot_set:
                ast_K[:, jf] = (20.0 + 580.0 * ramp) + KELVIN_OFFSET
                hc[:, jf] = 10.0 + 20.0 * ramp
            elif fid_i in web_neg_set:
                ast_K[:, jf] = (20.0 + 540.0 * ramp) + KELVIN_OFFSET
                hc[:, jf] = 10.0 + 18.0 * ramp
            elif fid_i in web_pos_set:
                ast_K[:, jf] = (20.0 + 460.0 * ramp) + KELVIN_OFFSET
                hc[:, jf] = 10.0 + 15.0 * ramp
            elif fid_i in up_set:
                ast_K[:, jf] = (20.0 + 140.0 * ramp) + KELVIN_OFFSET
                hc[:, jf] = 10.0 + 6.0 * ramp

        mapped_bc = {
            "ast_K": ast_K,
            "ast_C": ast_K - KELVIN_OFFSET,
            "hc": hc,
            "dominant_ior": np.full(nf, -3, dtype=np.int32),
        }

        T_hist = {"bottom_flange": [], "web": [], "top_flange": [], "slab": []}
        skfem_uz_mm: list[float] = []
        m0 = solver.solve_thermomechanics()
        skfem_uz_mm.append(m0["midspan_deflection_mm"])
        T_hist["bottom_flange"].append(m0["T_bottom_flange_mean_C"])
        T_hist["web"].append(m0["T_web_mean_C"])
        T_hist["top_flange"].append(m0["T_top_flange_mean_C"])
        T_hist["slab"].append(m0["T_slab_mean_C"] or 20.0)

        for s in range(1, n_steps):
            dt = float(times[s] - times[s - 1])
            solver.advance_thermal_step(0.5 * dt, 0.5 * (ast_K[s - 1] + ast_K[s]), 0.5 * (hc[s - 1] + hc[s]))
            solver.advance_thermal_step(0.5 * dt, ast_K[s], hc[s])
            ms = solver.solve_thermomechanics()
            skfem_uz_mm.append(ms["midspan_deflection_mm"])
            T_hist["bottom_flange"].append(ms["T_bottom_flange_mean_C"])
            T_hist["web"].append(ms["T_web_mean_C"])
            T_hist["top_flange"].append(ms["T_top_flange_mean_C"])
            T_hist["slab"].append(ms["T_slab_mean_C"] or 20.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            inp_path = tmp / "live_beam_calculix.inp"
            ops_path = tmp / "live_beam_opensees.py"

            export_calculix_inp(beam, times, mapped_bc, inp_path, distributed_load_N_m=10_000.0)
            export_openseespy_script(beam, times, T_hist, ops_path, distributed_load_N_m=10_000.0)

            ccx_res = run_calculix_subprocess(inp_path, n_structural_nodes=int(beam.mesh.p.shape[1]))
            ops_res = run_openseespy_subprocess(ops_path)

            self.assertTrue(ccx_res["executed"])
            self.assertTrue(ccx_res["job_finished"], f"CalculiX failed: {ccx_res}")
            self.assertEqual(ccx_res["returncode"], 0)
            self.assertTrue(Path(ccx_res["frd_path"]).is_file())

            self.assertTrue(ops_res["executed"])
            self.assertTrue(ops_res["converged"], f"OpenSeesPy failed: {ops_res}")
            self.assertEqual(ops_res["returncode"], 0)
            self.assertEqual(ops_res["n_steps_completed"], n_steps)

            sk_final = skfem_uz_mm[-1]
            ccx_final = ccx_res["final_deflection_mm"]
            ops_final = ops_res["final_midspan_uz_mm"]

            self.assertLess(sk_final, -10.0)
            self.assertLess(ccx_final, -10.0)
            self.assertLess(ops_final, -10.0)

            # 3D CalculiX (C3D8I) vs 3D scikit-fem (HexS2) agreement within 6%
            ccx_rel_diff = abs(ccx_final - sk_final) / abs(sk_final)
            self.assertLess(
                ccx_rel_diff,
                0.06,
                f"CalculiX ({ccx_final:.3f} mm) vs scikit-fem ({sk_final:.3f} mm) diff {ccx_rel_diff*100:.2f}% > 6%",
            )
            # 1D FiberThermal OpenSeesPy vs 3D scikit-fem agreement within 12%
            ops_rel_diff = abs(ops_final - sk_final) / abs(sk_final)
            self.assertLess(
                ops_rel_diff,
                0.12,
                f"OpenSeesPy ({ops_final:.3f} mm) vs scikit-fem ({sk_final:.3f} mm) diff {ops_rel_diff*100:.2f}% > 12%",
            )

    def test_oneway_pipeline_external_solvers_if_smv_exists(self) -> None:
        """Exercise run_oneway_bndf_to_fem(..., run_external_solvers=True) against real 4-mesh FDS BNDF output."""
        smv_path = (
            REPO_ROOT
            / "Prototypes_Output"
            / "P4_Structural_FEM_VTKHDF"
            / "multimesh_compartment_spray_beam"
            / "compartment_spray_beam.smv"
        )
        if not smv_path.is_file():
            self.skipTest("4-mesh FDS benchmark .smv output not yet generated")

        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_oneway_bndf_to_fem(
                smv_path,
                tmpdir,
                span_L=3.6,
                x_origin=0.2,
                y_center=1.2,
                z_bottom=1.80,
                include_concrete_slab=True,
                distributed_load_N_m=12_000.0,
                nx_elements=12,
                run_external_solvers=True,
            )
            ext = res["external_solver_runs"]
            self.assertTrue(ext["calculix"]["executed"])
            self.assertTrue(ext["calculix"]["job_finished"], f"CalculiX pipeline run failed: {ext['calculix']}")
            self.assertTrue(ext["openseespy"]["executed"])
            self.assertTrue(ext["openseespy"]["converged"], f"OpenSeesPy pipeline run failed: {ext['openseespy']}")

            sk_peak = res["peak_response"]["peak_downward_deflection_mm"]
            ccx_peak = ext["calculix"]["peak_downward_deflection_mm"]
            ops_peak = ext["openseespy"]["peak_downward_deflection_mm"]
            self.assertLess(abs(ccx_peak - sk_peak) / abs(sk_peak), 0.05)
            self.assertLess(abs(ops_peak - sk_peak) / abs(sk_peak), 0.10)


if __name__ == "__main__":
    unittest.main()
