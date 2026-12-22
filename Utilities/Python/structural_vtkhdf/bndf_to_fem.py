#!/usr/bin/env python3
"""
One-Way BNDF-AST to Open-Source 3D Structural FEM Mapper, Live scikit-fem Nonlinear
Thermomechanical Solver, and Open-Source FEM Exporters (CalculiX, OpenSeesPy, SAFIR).

Key capabilities:
1. Surface-normal-aware directional KD-tree projection (scipy.spatial.cKDTree) mapping
   multi-mesh FDS BNDF patches (AST in degC -> K, h_c in W/m2/K) onto 3D structural
   boundary facets so bottom flange, +/-Y web faces, upper flange underside, and concrete
   deck receive distinct directional thermal exposure without manual DEVC placement.
2. Live 3D transient nonlinear thermal + 3D thermomechanical FEM analysis in scikit-fem:
   - Exact Wickstrom nonlinear AST boundary heat flux (strict SI: Kelvin, W/m2):
       q'' = eps * sigma * (T_AST_K^4 - T_FEM_K^4) + h_c * (T_AST_K - T_FEM_K)
     solved implicitly via Newton-Raphson at every time step.
   - Eurocode 3 (EN 1993-1-2) / AISC 360 structural steel and Eurocode 2/4 concrete
     temperature-dependent k(T), c_p(T), E(T), and nonlinear thermal strain eps_th(T).
   - 3D conformal hexahedral I-beam & composite steel-concrete slab mesh with 20-node
     serendipity quadratic mechanics (ElementHexS2, zero shear locking) or fast trilinear
     ElementHex1 mechanics.
3. Ready-to-run open-source FEM deck exporters:
   - CalculiX (.inp) with *COUPLED TEMPERATURE-DISPLACEMENT, *FILM, and *RADIATE driven by AST
   - OpenSeesPy (.py) with Steel01Thermal / FiberThermal and -beamThermal ThermalAction
   - SAFIR (.tem) transient cross-section fiber temperature history file
"""

from __future__ import annotations

import argparse
import ast as py_ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import skfem
from skfem import Basis, BilinearForm, ElementHex1, ElementHexS2, ElementVector, LinearForm, MeshHex, asm, condense, solve
from skfem.helpers import ddot, dot, grad, sym_grad, trace

if __package__:
    from .fds_vtkhdf_exporter import (
        FDSSmvCase,
        IOR_TO_NORMAL,
        extract_consolidated_bndf,
        parse_smv_file,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from structural_vtkhdf.fds_vtkhdf_exporter import (
        FDSSmvCase,
        IOR_TO_NORMAL,
        extract_consolidated_bndf,
        parse_smv_file,
    )

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 * K^4)
KELVIN_OFFSET = 273.15  # T[K] = T[degC] + 273.15


# ---------------------------------------------------------------------------
# Eurocode 3 (EN 1993-1-2) / AISC 360 Steel & Eurocode 2/4 Concrete Properties
# All functions take T_K in Kelvin and return strict SI units (W/m/K, J/kg/K, Pa, m/m).
# ---------------------------------------------------------------------------


def steel_conductivity_ec3(T_K: np.ndarray) -> np.ndarray:
    """Eurocode 3 (EN 1993-1-2 Sec 3.4.1.3) steel thermal conductivity k(T) [W/(m*K)]."""
    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    return np.where(Tc < 800.0, 54.0 - 3.33e-2 * Tc, 27.3)


def steel_specific_heat_ec3(T_K: np.ndarray, include_phase_peak: bool = True) -> np.ndarray:
    """Eurocode 3 (EN 1993-1-2 Sec 3.4.1.2) steel specific heat c_p(T) [J/(kg*K)]."""
    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    cp = np.empty_like(Tc)
    m1 = Tc < 600.0
    m2 = (Tc >= 600.0) & (Tc < 735.0)
    m3 = (Tc >= 735.0) & (Tc < 900.0)
    m4 = Tc >= 900.0

    t1 = Tc[m1]
    cp[m1] = 425.0 + 0.773 * t1 - 1.69e-3 * (t1**2) + 2.22e-6 * (t1**3)
    if include_phase_peak:
        cp[m2] = np.minimum(5000.0, 666.0 + 13002.0 / np.maximum(2.6, 738.0 - Tc[m2]))
        cp[m3] = np.minimum(5000.0, 545.0 + 17820.0 / np.maximum(3.6, Tc[m3] - 731.0))
    else:
        cp[m2] = 760.0 + (Tc[m2] - 600.0) * 1.2
        cp[m3] = 922.0 - (Tc[m3] - 735.0) * 1.65
    cp[m4] = 650.0
    return cp


def steel_youngs_modulus_ec3(T_K: np.ndarray, E_20: float = 210.0e9) -> np.ndarray:
    """Eurocode 3 (EN 1993-1-2 Table 3.1) / AISC 360 Table A-4.2.1 E(T) [Pa]."""
    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    t_tab = np.array([20.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0])
    k_E = np.array([1.00, 1.00, 0.90, 0.80, 0.70, 0.60, 0.31, 0.13, 0.09, 0.0675, 0.045, 0.0225, 0.01])
    return E_20 * np.interp(Tc, t_tab, k_E)


def steel_yield_strength_ec3(T_K: np.ndarray, fy_20: float = 355.0e6) -> np.ndarray:
    """Eurocode 3 (EN 1993-1-2 Table 3.1) effective yield strength f_y(T) [Pa]."""
    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    t_tab = np.array([20.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0])
    k_y = np.array([1.00, 1.00, 1.00, 1.00, 1.00, 0.78, 0.47, 0.23, 0.11, 0.06, 0.04, 0.02, 0.01])
    return fy_20 * np.interp(Tc, t_tab, k_y)


def steel_thermal_strain_ec3(T_K: np.ndarray, T_ref_K: float = 293.15) -> np.ndarray:
    """Eurocode 3 (EN 1993-1-2 Eq 3.1a-c) nonlinear uniaxial thermal strain eps_th(T) [-]."""
    def _raw_strain(Tc: np.ndarray) -> np.ndarray:
        out = np.empty_like(Tc)
        m1 = Tc < 750.0
        m2 = (Tc >= 750.0) & (Tc <= 860.0)
        m3 = Tc > 860.0
        t1 = Tc[m1]
        out[m1] = -2.416e-4 + 1.2e-5 * t1 + 0.4e-8 * (t1**2)
        out[m2] = 1.1e-2
        out[m3] = -6.2e-3 + 2.0e-5 * Tc[m3]
        return out

    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    Tc_ref = np.array([max(20.0, T_ref_K - KELVIN_OFFSET)], dtype=np.float64)
    return _raw_strain(Tc) - _raw_strain(Tc_ref)[0]


def concrete_conductivity_ec2(T_K: np.ndarray) -> np.ndarray:
    """Eurocode 2/4 lower-limit concrete thermal conductivity k_c(T) [W/(m*K)]."""
    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    return np.maximum(0.50, 1.36 - 0.136 * (Tc / 100.0) + 0.0057 * ((Tc / 100.0) ** 2))


def concrete_specific_heat_ec2(T_K: np.ndarray) -> np.ndarray:
    """Eurocode 2/4 concrete specific heat c_p,c(T) [J/(kg*K)] (1.5% moisture content)."""
    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    t_tab = np.array([20.0, 100.0, 115.0, 200.0, 400.0, 1200.0])
    c_tab = np.array([900.0, 900.0, 1470.0, 1000.0, 1100.0, 1100.0])
    return np.interp(Tc, t_tab, c_tab)


def concrete_youngs_modulus_ec2(T_K: np.ndarray, E_20: float = 28.0e9) -> np.ndarray:
    """Eurocode 2/4 concrete secant modulus E_c(T) [Pa]."""
    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    t_tab = np.array([20.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1200.0])
    k_Ec = np.array([1.00, 0.90, 0.75, 0.60, 0.45, 0.30, 0.18, 0.10, 0.06, 0.04, 0.02])
    return E_20 * np.interp(Tc, t_tab, k_Ec)


def concrete_thermal_strain_ec2(T_K: np.ndarray, T_ref_K: float = 293.15) -> np.ndarray:
    """Eurocode 2/4 siliceous concrete thermal strain eps_th,c(T) [-]."""
    def _raw(Tc: np.ndarray) -> np.ndarray:
        return np.where(
            Tc <= 700.0,
            -1.8e-4 + 9.0e-6 * Tc + 2.3e-11 * (Tc**3),
            1.4e-2,
        )

    Tc = np.clip(np.asarray(T_K, dtype=np.float64) - KELVIN_OFFSET, 20.0, 1200.0)
    Tc_ref = np.array([max(20.0, T_ref_K - KELVIN_OFFSET)], dtype=np.float64)
    return _raw(Tc) - _raw(Tc_ref)[0]


def wickstrom_net_heat_flux_w_m2(
    T_ast_K: np.ndarray,
    T_surf_K: np.ndarray,
    h_c_w_m2_k: np.ndarray,
    emissivity: np.ndarray | float,
) -> np.ndarray:
    """
    Exact Wickstrom Adiabatic Surface Temperature (AST) boundary heat flux [W/m^2]:
        q'' = eps * sigma * (T_AST_K^4 - T_surf_K^4) + h_c * (T_AST_K - T_surf_K)
    """
    return (
        emissivity * STEFAN_BOLTZMANN * (np.power(T_ast_K, 4) - np.power(T_surf_K, 4))
        + h_c_w_m2_k * (T_ast_K - T_surf_K)
    )


# ---------------------------------------------------------------------------
# Directional Surface-Normal-Aware KD-Tree Mapper (BNDF -> 3D FEM Facets)
# ---------------------------------------------------------------------------


class DirectionalBNDFMapper:
    """
    Maps multi-mesh FDS BNDF patches (ADIABATIC SURFACE TEMPERATURE and HEAT TRANSFER
    COEFFICIENT) onto arbitrary 3D structural FEM boundary facets via orientation-partitioned
    KD-trees (scipy.spatial.cKDTree) and cosine-squared directional projection.
    """

    def __init__(
        self,
        bndf_data: Dict[str, Any],
        obst_only: bool = True,
        bbox_filter: Optional[Tuple[float, float, float, float, float, float]] = None,
        default_hc_w_m2_k: float = 15.0,
        min_hc_w_m2_k: float = 4.0,
        ambient_temp_C: float = 20.0,
    ) -> None:
        self.times = np.asarray(bndf_data["times"], dtype=np.float64)
        centers = np.asarray(bndf_data["cell_centers"], dtype=np.float64)
        iors = np.asarray(bndf_data["iors"], dtype=np.int32)
        obst_ids = np.asarray(bndf_data["obst_ids"], dtype=np.int32)

        fields = bndf_data["fields"]
        if "ADIABATIC SURFACE TEMPERATURE" in fields:
            ast_C = np.asarray(fields["ADIABATIC SURFACE TEMPERATURE"], dtype=np.float64)
        elif "WALL TEMPERATURE" in fields:
            ast_C = np.asarray(fields["WALL TEMPERATURE"], dtype=np.float64)
        else:
            raise ValueError("BNDF archive must contain ADIABATIC SURFACE TEMPERATURE or WALL TEMPERATURE")

        if "HEAT TRANSFER COEFFICIENT" in fields:
            hc = np.maximum(min_hc_w_m2_k, np.asarray(fields["HEAT TRANSFER COEFFICIENT"], dtype=np.float64))
        else:
            hc = np.full_like(ast_C, max(min_hc_w_m2_k, default_hc_w_m2_k), dtype=np.float64)

        mask = np.ones(len(iors), dtype=bool)
        if obst_only and np.any(obst_ids > 0):
            mask &= obst_ids > 0
        if bbox_filter is not None:
            x0, x1, y0, y1, z0, z1 = bbox_filter
            mask &= (
                (centers[:, 0] >= x0)
                & (centers[:, 0] <= x1)
                & (centers[:, 1] >= y0)
                & (centers[:, 1] <= y1)
                & (centers[:, 2] >= z0)
                & (centers[:, 2] <= z1)
            )
        if not np.any(mask):
            mask = np.ones(len(iors), dtype=bool)

        self.centers = centers[mask]
        self.iors = iors[mask]
        # Convert AST strictly from FDS Celsius to Kelvin right at ingestion!
        self.ast_C = ast_C[:, mask]
        self.ast_K = self.ast_C + KELVIN_OFFSET
        self.hc = hc[:, mask]
        self.ambient_K = ambient_temp_C + KELVIN_OFFSET
        self.min_hc = min_hc_w_m2_k

        # Build directional KD-trees keyed by FDS IOR in {-3, -2, -1, 1, 2, 3}
        self.trees: Dict[int, cKDTree] = {}
        self.tree_indices: Dict[int, np.ndarray] = {}
        for ior_val in (-3, -2, -1, 1, 2, 3):
            idx = np.where(self.iors == ior_val)[0]
            if idx.size > 0:
                self.trees[ior_val] = cKDTree(self.centers[idx])
                self.tree_indices[ior_val] = idx

        self.global_tree = cKDTree(self.centers)

    def project_onto_facets(
        self,
        facet_centers: np.ndarray,
        facet_normals: np.ndarray,
        k_neighbors: int = 4,
        max_search_radius: float = 0.75,
        unexposed_z_top: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Project directional (AST_K(t), h_c(t)) onto 3D FEM boundary facets (n_facets, 3).

        Returns dict with:
          - ast_K: (NSteps, n_facets) in Kelvin
          - ast_C: (NSteps, n_facets) in Celsius
          - hc:    (NSteps, n_facets) in W/(m^2*K)
          - dominant_ior: (n_facets,) matched FDS orientation tag
        """
        f_centers = np.asarray(facet_centers, dtype=np.float64)
        f_normals = np.asarray(facet_normals, dtype=np.float64)
        norms = np.linalg.norm(f_normals, axis=1, keepdims=True)
        f_normals = f_normals / np.maximum(1e-12, norms)

        n_steps = len(self.times)
        n_facets = f_centers.shape[0]
        mapped_ast_K = np.full((n_steps, n_facets), self.ambient_K, dtype=np.float64)
        mapped_hc = np.full((n_steps, n_facets), self.min_hc, dtype=np.float64)
        dom_ior = np.zeros(n_facets, dtype=np.int32)

        for jf in range(n_facets):
            pt = f_centers[jf]
            nf = f_normals[jf]

            # Optional unexposed top of concrete slab (above ceiling fire compartment)
            if unexposed_z_top is not None and pt[2] >= unexposed_z_top - 1e-4 and nf[2] > 0.7:
                mapped_ast_K[:, jf] = self.ambient_K
                mapped_hc[:, jf] = self.min_hc
                dom_ior[jf] = 3
                continue

            # Evaluate directional alignment cos(theta) = nf . n_ior across all 6 FDS directions
            dir_weights: List[Tuple[int, float]] = []
            for ior_val, nvec in IOR_TO_NORMAL.items():
                cos_th = float(nf[0] * nvec[0] + nf[1] * nvec[1] + nf[2] * nvec[2])
                if cos_th > 0.15 and ior_val in self.trees:
                    dir_weights.append((ior_val, cos_th * cos_th))

            if not dir_weights:
                # Fallback to nearest available patch regardless of orientation
                d_val, g_idx = self.global_tree.query(pt, k=1)
                mapped_ast_K[:, jf] = self.ast_K[:, int(g_idx)]
                mapped_hc[:, jf] = self.hc[:, int(g_idx)]
                dom_ior[jf] = int(self.iors[int(g_idx)])
                continue

            dom_ior[jf] = max(dir_weights, key=lambda item: item[1])[0]
            ast4_acc = np.zeros(n_steps, dtype=np.float64)
            hc_acc = np.zeros(n_steps, dtype=np.float64)
            w_total = 0.0

            for ior_val, dir_w in dir_weights:
                tree = self.trees[ior_val]
                sub_idx = self.tree_indices[ior_val]
                k_q = min(k_neighbors, len(sub_idx))
                dists, loc_ids = tree.query(pt, k=k_q)
                dists = np.atleast_1d(np.asarray(dists, dtype=np.float64))
                loc_ids = np.atleast_1d(np.asarray(loc_ids, dtype=np.int64))

                in_rad = dists <= max_search_radius
                if not np.any(in_rad):
                    in_rad[0] = True  # Keep closest directional neighbor
                dists = dists[in_rad]
                g_ids = sub_idx[loc_ids[in_rad]]

                inv_d = 1.0 / np.maximum(0.015, dists) ** 2
                inv_d /= np.sum(inv_d)

                # Radiative-flux-preserving T_AST^4 weighted average in Kelvin
                ast4_dir = np.power(self.ast_K[:, g_ids], 4.0) @ inv_d
                hc_dir = self.hc[:, g_ids] @ inv_d
                ast4_acc += dir_w * ast4_dir
                hc_acc += dir_w * hc_dir
                w_total += dir_w

            mapped_ast_K[:, jf] = np.power(np.maximum(0.0, ast4_acc / w_total), 0.25)
            mapped_hc[:, jf] = hc_acc / w_total

        return {
            "ast_K": mapped_ast_K,
            "ast_C": mapped_ast_K - KELVIN_OFFSET,
            "hc": mapped_hc,
            "dominant_ior": dom_ior,
        }


# ---------------------------------------------------------------------------
# 3D Conformal Hexahedral Structural I-Beam & Composite Beam-Slab Mesh
# ---------------------------------------------------------------------------


@dataclass
class StructuralBeamMesh3D:
    mesh: MeshHex
    span_L: float
    x_origin: float
    y_center: float
    z_bottom: float
    steel_height: float
    total_height: float
    flange_width: float
    flange_thick: float
    web_thick: float
    slab_width: float
    slab_thick: float
    has_concrete_slab: bool
    elem_material_id: np.ndarray  # 0 = steel, 1 = concrete (len = n_elements)
    elem_region_tag: List[str]  # 'bottom_flange', 'web', 'top_flange', 'concrete_slab'
    abaqus_hex_conn: np.ndarray  # (n_elements, 8) standard CCW C3D8 connectivity (0-based)
    facet_region_tags: Dict[str, np.ndarray]  # boundary facet indices by structural face


def build_3d_structural_beam_mesh(
    span_L: float = 3.6,
    x_origin: float = 0.2,
    y_center: float = 1.2,
    z_bottom: float = 1.85,
    flange_width: float = 0.16,
    flange_thick: float = 0.012,
    web_height: float = 0.176,
    web_thick: float = 0.008,
    nx: int = 24,
    include_concrete_slab: bool = False,
    slab_width: float = 0.60,
    slab_thick: float = 0.10,
) -> StructuralBeamMesh3D:
    """
    Generate a conformal 3D 8-node hexahedral structural mesh for a steel I-beam or
    monolithic composite steel I-beam + concrete floor slab.
    """
    bf = flange_width
    tf = flange_thick
    hw = web_height
    tw = web_thick
    H_steel = 2.0 * tf + hw

    if include_concrete_slab:
        bs = max(slab_width, bf + 0.08)
        ys_rel = np.array([-0.5 * bs, -0.5 * bf, -0.5 * tw, 0.5 * tw, 0.5 * bf, 0.5 * bs], dtype=np.float64)
        zs_rel = np.array(
            [0.0, tf, tf + 0.5 * hw, tf + hw, H_steel, H_steel + 0.5 * slab_thick, H_steel + slab_thick],
            dtype=np.float64,
        )
        # (j, k, mat_id, region)
        cross_cells: List[Tuple[int, int, int, str]] = [
            (1, 0, 0, "bottom_flange"),
            (2, 0, 0, "bottom_flange"),
            (3, 0, 0, "bottom_flange"),
            (2, 1, 0, "web"),
            (2, 2, 0, "web"),
            (1, 3, 0, "top_flange"),
            (2, 3, 0, "top_flange"),
            (3, 3, 0, "top_flange"),
        ]
        for j_slab in range(5):
            cross_cells.append((j_slab, 4, 1, "concrete_slab"))
            cross_cells.append((j_slab, 5, 1, "concrete_slab"))
        H_total = H_steel + slab_thick
    else:
        ys_rel = np.array([-0.5 * bf, -0.5 * tw, 0.5 * tw, 0.5 * bf], dtype=np.float64)
        zs_rel = np.array([0.0, tf, tf + 0.5 * hw, tf + hw, H_steel], dtype=np.float64)
        cross_cells = [
            (0, 0, 0, "bottom_flange"),
            (1, 0, 0, "bottom_flange"),
            (2, 0, 0, "bottom_flange"),
            (1, 1, 0, "web"),
            (1, 2, 0, "web"),
            (0, 3, 0, "top_flange"),
            (1, 3, 0, "top_flange"),
            (2, 3, 0, "top_flange"),
        ]
        H_total = H_steel

    xs = np.linspace(x_origin, x_origin + span_L, nx + 1, dtype=np.float64)
    ys = y_center + ys_rel
    zs = z_bottom + zs_rel

    node_map: Dict[Tuple[int, int, int], int] = {}
    pts: List[List[float]] = []

    def get_node(i: int, j: int, k: int) -> int:
        key = (i, j, k)
        if key not in node_map:
            node_map[key] = len(pts)
            pts.append([float(xs[i]), float(ys[j]), float(zs[k])])
        return node_map[key]

    skfem_hexes: List[List[int]] = []
    abaqus_hexes: List[List[int]] = []
    mat_ids: List[int] = []
    reg_tags: List[str] = []

    for i in range(nx):
        for j, k, mid, rtag in cross_cells:
            n000 = get_node(i, j, k)
            n100 = get_node(i + 1, j, k)
            n010 = get_node(i, j + 1, k)
            n110 = get_node(i + 1, j + 1, k)
            n001 = get_node(i, j, k + 1)
            n101 = get_node(i + 1, j, k + 1)
            n011 = get_node(i, j + 1, k + 1)
            n111 = get_node(i + 1, j + 1, k + 1)

            # scikit-fem MeshHex native tensor vertex order: [000, 010, 100, 001, 110, 011, 101, 111]
            skfem_hexes.append([n000, n010, n100, n001, n110, n011, n101, n111])
            # CalculiX / Abaqus C3D8 CCW vertex order: [000, 100, 110, 010, 001, 101, 111, 011]
            abaqus_hexes.append([n000, n100, n110, n010, n001, n101, n111, n011])
            mat_ids.append(mid)
            reg_tags.append(rtag)

    mesh = MeshHex(np.asarray(pts, dtype=np.float64).T, np.asarray(skfem_hexes, dtype=np.int64).T)

    # Classify boundary facets into structural sub-surfaces by centroid & outward normal
    b_facets = mesh.boundary_facets()
    f_coords = mesh.p[:, mesh.facets[:, b_facets]]  # (3, 4, n_bfacets)
    f_centers = f_coords.mean(axis=1).T  # (n_bfacets, 3)

    # Compute true outward unit normal for each boundary facet using owning element center
    elem_of_facet = mesh.f2t[0, b_facets]
    elem_centers = mesh.p[:, mesh.t[:, elem_of_facet]].mean(axis=1).T
    v1 = (f_coords[:, 1, :] - f_coords[:, 0, :]).T
    v2 = (f_coords[:, 3, :] - f_coords[:, 0, :]).T
    raw_n = np.cross(v1, v2)
    raw_n /= np.maximum(1e-12, np.linalg.norm(raw_n, axis=1, keepdims=True))
    flip_sign = np.where(np.sum(raw_n * (f_centers - elem_centers), axis=1) < 0.0, -1.0, 1.0)
    out_normals = raw_n * flip_sign[:, None]

    zc_rel = f_centers[:, 2] - z_bottom
    yc_rel = f_centers[:, 1] - y_center

    is_end = np.abs(out_normals[:, 0]) > 0.8
    is_bot_flange_down = (~is_end) & (out_normals[:, 2] < -0.8) & (zc_rel < 0.5 * tf)
    is_web_minus_y = (~is_end) & (out_normals[:, 1] < -0.8) & (zc_rel > tf) & (zc_rel < tf + hw)
    is_web_plus_y = (~is_end) & (out_normals[:, 1] > 0.8) & (zc_rel > tf) & (zc_rel < tf + hw)
    is_upper_underside = (~is_end) & (out_normals[:, 2] < -0.8) & (zc_rel >= tf + 0.5 * hw)
    is_top_surface = (~is_end) & (out_normals[:, 2] > 0.8) & (zc_rel > H_total - 0.25 * tf)

    facet_tags = {
        "all_fire_exposed": b_facets[~is_end],
        "ends": b_facets[is_end],
        "bottom_flange_underside": b_facets[is_bot_flange_down],
        "web_minus_y": b_facets[is_web_minus_y],
        "web_plus_y": b_facets[is_web_plus_y],
        "upper_underside": b_facets[is_upper_underside],
        "top_surface": b_facets[is_top_surface],
    }

    return StructuralBeamMesh3D(
        mesh=mesh,
        span_L=span_L,
        x_origin=x_origin,
        y_center=y_center,
        z_bottom=z_bottom,
        steel_height=H_steel,
        total_height=H_total,
        flange_width=bf,
        flange_thick=tf,
        web_thick=tw,
        slab_width=slab_width if include_concrete_slab else bf,
        slab_thick=slab_thick if include_concrete_slab else 0.0,
        has_concrete_slab=include_concrete_slab,
        elem_material_id=np.asarray(mat_ids, dtype=np.int32),
        elem_region_tag=reg_tags,
        abaqus_hex_conn=np.asarray(abaqus_hexes, dtype=np.int64),
        facet_region_tags=facet_tags,
    )


def compute_boundary_facet_geometry(mesh: MeshHex, facet_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (centers [nf,3], outward_normals [nf,3], areas [nf]) for given mesh facet indices."""
    f_pts = mesh.p[:, mesh.facets[:, facet_ids]]  # (3, 4, nf)
    centers = f_pts.mean(axis=1).T
    elem_ids = mesh.f2t[0, facet_ids]
    elem_centers = mesh.p[:, mesh.t[:, elem_ids]].mean(axis=1).T

    v1 = (f_pts[:, 1, :] - f_pts[:, 0, :]).T
    v2 = (f_pts[:, 2, :] - f_pts[:, 0, :]).T
    v3 = (f_pts[:, 3, :] - f_pts[:, 0, :]).T
    c1 = np.cross(v1, v2)
    c2 = np.cross(v2, v3)
    areas = 0.5 * (np.linalg.norm(c1, axis=1) + np.linalg.norm(c2, axis=1))
    raw_n = c1 + c2
    raw_n /= np.maximum(1e-12, np.linalg.norm(raw_n, axis=1, keepdims=True))
    flip = np.where(np.sum(raw_n * (centers - elem_centers), axis=1) < 0.0, -1.0, 1.0)
    return centers, raw_n * flip[:, None], areas


# ---------------------------------------------------------------------------
# Live 3D scikit-fem Nonlinear Transient Thermal + Thermomechanical Solver
# ---------------------------------------------------------------------------


class Skfem3DThermomechanicalSolver:
    """
    Incremental/full 3D transient nonlinear thermal + thermomechanical FEM solver in scikit-fem.

    Supports both:
      - Full time-history batch execution (one-way BNDF-AST -> 3D FEM analysis)
      - Step-by-step live lockstep advancement `step_to(t_next, ast_K_facets, hc_facets)`
        for live two-way FDS <-> scikit-fem coupling!
    """

    def __init__(
        self,
        beam: StructuralBeamMesh3D,
        T_init_C: float = 20.0,
        steel_emissivity: float = 0.80,
        concrete_emissivity: float = 0.70,
        steel_density: float = 7850.0,
        concrete_density: float = 2000.0,
        distributed_load_N_m: float = 8000.0,
        use_quadratic_mechanics: bool = True,
    ) -> None:
        self.beam = beam
        self.mesh = beam.mesh
        self.T_ref_K = T_init_C + KELVIN_OFFSET
        self.T_K = np.full(self.mesh.p.shape[1], self.T_ref_K, dtype=np.float64)
        self.current_time = 0.0
        self.cumulative_boundary_energy_J = 0.0

        self.steel_eps = steel_emissivity
        self.concrete_eps = concrete_emissivity
        self.steel_rho = steel_density
        self.concrete_rho = concrete_density
        self.distributed_load_N_m = distributed_load_N_m

        # Thermal scalar basis (8-node Hex1)
        self.th_elem = ElementHex1()
        self.th_basis = Basis(self.mesh, self.th_elem)
        self.fire_facets = beam.facet_region_tags["all_fire_exposed"]
        self.f_centers, self.f_normals, self.f_areas = compute_boundary_facet_geometry(
            self.mesh, self.fire_facets
        )
        self.th_fb = self.th_basis.boundary(self.fire_facets)

        # Assign emissivity per exposed boundary facet according to owning element material
        f_elems = self.mesh.f2t[0, self.fire_facets]
        self.facet_mat_id = beam.elem_material_id[f_elems]
        self.facet_eps = np.where(self.facet_mat_id == 1, self.concrete_eps, self.steel_eps)

        # Top surface facet basis for distributed gravity/live load
        self.top_facets = beam.facet_region_tags["top_surface"]
        _, _, top_areas = compute_boundary_facet_geometry(self.mesh, self.top_facets)
        total_top_area = float(np.sum(top_areas))
        # Downward surface traction p_z [Pa] corresponding to line load distributed_load_N_m [N/m]
        self.top_pressure_Pa = (distributed_load_N_m * beam.span_L) / max(1e-8, total_top_area)

        # 3D Mechanics vector basis (20-node serendipity HexS2 or fast 8-node Hex1)
        self.use_quadratic_mechanics = use_quadratic_mechanics
        mech_scalar_elem = ElementHexS2() if use_quadratic_mechanics else ElementHex1()
        self.mech_scalar_basis = Basis(self.mesh, mech_scalar_elem)
        self.mech_basis = Basis(self.mesh, ElementVector(mech_scalar_elem))
        self.mech_top_fb = self.mech_basis.boundary(self.top_facets)
        self._th_on_mech_q = (
            Basis(self.mesh, self.th_elem, quadrature=self.mech_basis.quadrature)
            if use_quadratic_mechanics
            else self.th_basis
        )
        self._gl4_pts, self._gl4_wts = np.polynomial.legendre.leggauss(4)

        # Precompute simply-supported pin-roller Dirichlet DOFs on bottom flange ends (x=x0, x=x0+L, z=z_bottom)
        x0 = beam.x_origin
        xL = beam.x_origin + beam.span_L
        z0 = beam.z_bottom
        yc = beam.y_center
        dl = self.mech_basis.doflocs

        # nodal_dofs has shape (3, n_vertices) for both Hex1 and HexS2 vertex nodes
        v_p = self.mesh.p
        n_pin = np.where(np.isclose(v_p[0], x0, atol=1e-5) & np.isclose(v_p[2], z0, atol=1e-5))[0]
        n_rol = np.where(np.isclose(v_p[0], xL, atol=1e-5) & np.isclose(v_p[2], z0, atol=1e-5))[0]
        pin_center = n_pin[np.argmin(np.abs(v_p[1, n_pin] - yc))]
        rol_center = n_rol[np.argmin(np.abs(v_p[1, n_rol] - yc))]

        self.dirichlet_dofs = np.unique(
            np.concatenate(
                [
                    self.mech_basis.nodal_dofs[0, n_pin],  # u_x = 0 at pin end
                    self.mech_basis.nodal_dofs[2, n_pin],  # u_z = 0 at pin end
                    [self.mech_basis.nodal_dofs[1, pin_center]],  # u_y = 0 at symmetry node
                    self.mech_basis.nodal_dofs[2, n_rol],  # u_z = 0 at roller end
                    [self.mech_basis.nodal_dofs[1, rol_center]],  # u_y = 0 at roller symmetry node
                ]
            )
        )

        # Midspan bottom-flange & region node groups for diagnostics
        x_mid = x0 + 0.5 * beam.span_L
        x_nodal_tol = 0.6 * (beam.span_L / max(1, len(np.unique(np.round(v_p[0], 5))) - 1))
        self.midspan_bot_nodes = np.where(
            (np.abs(v_p[0] - x_mid) <= x_nodal_tol + 1e-6) & np.isclose(v_p[2], z0, atol=1e-5)
        )[0]
        self.bot_flange_nodes = np.where(v_p[2] <= z0 + beam.flange_thick + 1e-5)[0]
        self.web_nodes = np.where(
            (v_p[2] > z0 + beam.flange_thick + 1e-5)
            & (v_p[2] < z0 + beam.steel_height - beam.flange_thick - 1e-5)
        )[0]
        self.top_flange_nodes = np.where(
            (v_p[2] >= z0 + beam.steel_height - beam.flange_thick - 1e-5)
            & (v_p[2] <= z0 + beam.steel_height + 1e-5)
        )[0]
        self.slab_nodes = np.where(v_p[2] > z0 + beam.steel_height + 1e-5)[0]

        # Precompute constant gravity traction vector
        if self.distributed_load_N_m != 0.0:
            p_val = self.top_pressure_Pa

            @LinearForm
            def mech_load(v, _w):
                return -p_val * v[2]

            self.f_gravity = asm(mech_load, self.mech_top_fb)
        else:
            self.f_gravity = np.zeros(self.mech_basis.N, dtype=np.float64)

        self.u_vec = np.zeros(self.mech_basis.N, dtype=np.float64)

    def _thermal_elem_props(self, T_qp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate volumetric heat capacity rho*cp(T) and conductivity k(T) at 3D quadrature points."""
        is_conc = (self.beam.elem_material_id == 1)[:, None]  # (nelems, 1)
        k_s = steel_conductivity_ec3(T_qp)
        cp_s = steel_specific_heat_ec3(T_qp)
        if np.any(is_conc):
            k_c = concrete_conductivity_ec2(T_qp)
            cp_c = concrete_specific_heat_ec2(T_qp)
            k_val = np.where(is_conc, k_c, k_s)
            rhocp_val = np.where(is_conc, self.concrete_rho * cp_c, self.steel_rho * cp_s)
        else:
            k_val = k_s
            rhocp_val = self.steel_rho * cp_s
        return rhocp_val, k_val

    def compute_internal_enthalpy_change_J(self) -> float:
        """Integrate volumetric enthalpy change int_Omega int_{T_ref}^{T} rho*c_p(tau) dtau dV."""
        T_qp = self.th_basis.interpolate(self.T_K).value  # (nelems, nqp)
        # 8-point Gauss-Legendre integration along temperature path [T_ref_K, T_qp]
        gl_pts, gl_wts = np.polynomial.legendre.leggauss(8)
        dT = T_qp - self.T_ref_K
        enth_qp = np.zeros_like(T_qp)
        for xi, wi in zip(gl_pts, gl_wts):
            T_mid = self.T_ref_K + 0.5 * (xi + 1.0) * dT
            rhocp_mid, _ = self._thermal_elem_props(T_mid)
            enth_qp += 0.5 * wi * rhocp_mid * dT
        return float(np.sum(enth_qp * self.th_basis.dx))

    def _chord_thermal_capacity(self, T_old_qp: np.ndarray, T_cur_qp: np.ndarray) -> np.ndarray:
        """
        Conservative chord volumetric heat capacity (H(T_cur) - H(T_old)) / (T_cur - T_old)
        via 4-point Gauss-Legendre integration so narrow phase-change peaks (EC3 steel 735 C
        Curie peak and EC2 concrete 115 C moisture peak) are never skipped.
        """
        dT = T_cur_qp - T_old_qp
        rhocp_avg = np.zeros_like(T_cur_qp)
        for xi, wi in zip(self._gl4_pts, self._gl4_wts):
            T_mid = T_old_qp + 0.5 * (xi + 1.0) * dT
            rc_mid, _ = self._thermal_elem_props(T_mid)
            rhocp_avg += 0.5 * wi * rc_mid
        return rhocp_avg

    def advance_thermal_step(
        self,
        dt: float,
        ast_K_facets: np.ndarray,
        hc_facets: np.ndarray,
        max_newton_iter: int = 12,
        tol_K: float = 1e-3,
    ) -> Dict[str, float]:
        """
        Advance 3D nonlinear transient heat conduction by dt [s] using conservative enthalpy
        Backward Euler with Newton-Raphson linearization of Wickstrom's AST flux.
        """
        if dt <= 0.0:
            return {"newton_iters": 0, "max_delta_T_K": 0.0, "step_boundary_power_W": 0.0}

        T_old = self.T_K.copy()
        T_cur = self.T_K.copy()
        T_old_qp = self.th_basis.interpolate(T_old).value

        # Broadcast facet arrays (n_fire_facets, 1) to match boundary quadrature points (n_fire_facets, n_bqp)
        ast_qp = np.asarray(ast_K_facets, dtype=np.float64)[:, None]
        hc_qp = np.asarray(hc_facets, dtype=np.float64)[:, None]
        eps_qp = self.facet_eps[:, None]

        iters_used = 0
        max_dT = 0.0

        for it in range(1, max_newton_iter + 1):
            iters_used = it
            T_vol_qp = self.th_basis.interpolate(T_cur).value
            _, k_qp = self._thermal_elem_props(T_vol_qp)
            rhocp_qp = self._chord_thermal_capacity(T_old_qp, T_vol_qp)

            @BilinearForm
            def lhs_vol(u, v, w):
                return (w["rhocp"] / dt) * u * v + w["k"] * dot(grad(u), grad(v))

            @LinearForm
            def rhs_vol(v, w):
                return (w["rhocp"] / dt) * w["T_old"] * v

            A_vol = asm(lhs_vol, self.th_basis, rhocp=rhocp_qp, k=k_qp)
            b_vol = asm(rhs_vol, self.th_basis, rhocp=rhocp_qp, T_old=T_old_qp)

            # Boundary Wickstrom AST Newton linearization around T_surf_qp:
            # q(T) ~= q(T_m) - h_tan * (T - T_m) = (q(T_m) + h_tan * T_m) - h_tan * T
            T_surf_qp = np.maximum(200.0, self.th_fb.interpolate(T_cur).value)
            q_m = wickstrom_net_heat_flux_w_m2(ast_qp, T_surf_qp, hc_qp, eps_qp)
            h_tan = hc_qp + 4.0 * eps_qp * STEFAN_BOLTZMANN * (T_surf_qp**3)
            rhs_flux_eff = q_m + h_tan * T_surf_qp

            @BilinearForm
            def lhs_bnd(u, v, w):
                return w["h_tan"] * u * v

            @LinearForm
            def rhs_bnd(v, w):
                return w["q_eff"] * v

            A_bnd = asm(lhs_bnd, self.th_fb, h_tan=h_tan)
            b_bnd = asm(rhs_bnd, self.th_fb, q_eff=rhs_flux_eff)

            T_next = solve(A_vol + A_bnd, b_vol + b_bnd)
            max_dT = float(np.max(np.abs(T_next - T_cur)))
            T_cur = T_next
            if max_dT < tol_K:
                break

        self.T_K = T_cur
        self.current_time += dt

        # Exact integrated Wickstrom boundary heat rate [W] at converged T^{n+1}
        T_conv_qp = self.th_fb.interpolate(self.T_K).value
        q_conv_qp = wickstrom_net_heat_flux_w_m2(ast_qp, T_conv_qp, hc_qp, eps_qp)
        power_W = float(np.sum(q_conv_qp * self.th_fb.dx))
        self.cumulative_boundary_energy_J += power_W * dt

        return {
            "newton_iters": iters_used,
            "max_delta_T_K": max_dT,
            "step_boundary_power_W": power_W,
        }

    def solve_thermomechanics(self) -> Dict[str, Any]:
        """
        Solve 3D thermomechanical equilibrium under temperature-dependent Eurocode 3 / AISC 360
        stiffness degradation E(T), nonlinear thermal expansion eps_th(T), and applied load.
        """
        # Project nodal Hex1 temperature onto mechanics quadrature points via cached Basis
        T_qp = self._th_on_mech_q.interpolate(self.T_K).value

        is_conc = (self.beam.elem_material_id == 1)[:, None]
        E_s = steel_youngs_modulus_ec3(T_qp)
        eps_s = steel_thermal_strain_ec3(T_qp, T_ref_K=self.T_ref_K)

        if np.any(is_conc):
            E_c = concrete_youngs_modulus_ec2(T_qp)
            eps_c = concrete_thermal_strain_ec2(T_qp, T_ref_K=self.T_ref_K)
            E_qp = np.where(is_conc, E_c, E_s)
            nu_qp = np.where(is_conc, 0.20, 0.30)
            eps_th_qp = np.where(is_conc, eps_c, eps_s)
        else:
            E_qp = E_s
            nu_qp = np.full_like(E_s, 0.30)
            eps_th_qp = eps_s

        lam_qp = E_qp * nu_qp / ((1.0 + nu_qp) * (1.0 - 2.0 * nu_qp))
        mu_qp = E_qp / (2.0 * (1.0 + nu_qp))
        bulk3_eps_qp = (3.0 * lam_qp + 2.0 * mu_qp) * eps_th_qp

        @BilinearForm
        def stiffness(u, v, w):
            eu = sym_grad(u)
            ev = sym_grad(v)
            return w["lam"] * trace(eu) * trace(ev) + 2.0 * w["mu"] * ddot(eu, ev)

        @LinearForm
        def thermal_force(v, w):
            return w["b3_eps"] * trace(sym_grad(v))

        K_mat = asm(stiffness, self.mech_basis, lam=lam_qp, mu=mu_qp)
        f_th = asm(thermal_force, self.mech_basis, b3_eps=bulk3_eps_qp)

        self.u_vec = solve(*condense(K_mat, f_th + self.f_gravity, D=self.dirichlet_dofs))

        uz_mid_m = float(np.mean(self.u_vec[self.mech_basis.nodal_dofs[2, self.midspan_bot_nodes]]))
        ux_rol_m = float(
            np.mean(
                self.u_vec[
                    self.mech_basis.nodal_dofs[
                        0,
                        np.where(
                            np.isclose(self.mesh.p[0], self.beam.x_origin + self.beam.span_L, atol=1e-5)
                            & np.isclose(self.mesh.p[2], self.beam.z_bottom, atol=1e-5)
                        )[0],
                    ]
                ]
            )
        )
        T_C = self.T_K - KELVIN_OFFSET

        return {
            "time_s": float(self.current_time),
            "midspan_deflection_mm": uz_mid_m * 1000.0,
            "roller_axial_expansion_mm": ux_rol_m * 1000.0,
            "T_bottom_flange_mean_C": float(np.mean(T_C[self.bot_flange_nodes])),
            "T_bottom_flange_max_C": float(np.max(T_C[self.bot_flange_nodes])),
            "T_web_mean_C": float(np.mean(T_C[self.web_nodes])),
            "T_top_flange_mean_C": float(np.mean(T_C[self.top_flange_nodes])),
            "T_slab_mean_C": float(np.mean(T_C[self.slab_nodes])) if self.slab_nodes.size > 0 else None,
            "min_steel_E_retention_ratio": float(
                np.min(steel_youngs_modulus_ec3(self.T_K[self.bot_flange_nodes]) / 210.0e9)
            ),
        }

    def get_zone_surface_temperatures_C(self, x_zones: List[Tuple[str, float, float]]) -> Dict[str, float]:
        """Return area/node-averaged structural surface temperatures [degC] per longitudinal zone."""
        T_C = self.T_K - KELVIN_OFFSET
        px = self.mesh.p[0]
        out: Dict[str, float] = {}
        for zname, xa, xb in x_zones:
            mask = (px >= xa - 1e-6) & (px <= xb + 1e-6)
            bot_m = mask & (self.mesh.p[2] <= self.beam.z_bottom + self.beam.flange_thick + 1e-5)
            if np.any(bot_m):
                out[zname] = float(np.mean(T_C[bot_m]))
            elif np.any(mask):
                out[zname] = float(np.mean(T_C[mask]))
            else:
                out[zname] = float(np.mean(T_C))
        return out


# ---------------------------------------------------------------------------
# Open-Source Structural FEM Exporters: CalculiX (.inp), OpenSeesPy (.py), SAFIR (.tem)
# ---------------------------------------------------------------------------


def export_calculix_inp(
    beam: StructuralBeamMesh3D,
    times: np.ndarray,
    mapped_bc: Dict[str, np.ndarray],
    output_path: str | Path,
    T_init_C: float = 20.0,
    steel_emissivity: float = 0.80,
    concrete_emissivity: float = 0.70,
    distributed_load_N_m: float = 8000.0,
    n_span_zones: int = 6,
) -> Dict[str, Any]:
    """
    Export a valid, self-contained CalculiX (.inp) 3D coupled temperature-displacement
    input deck with Eurocode 3 / Eurocode 2 materials, C3D8I incompatible-modes bricks
    (full 2x2x2 thermal capacity without 1-point thermal hourglassing + zero bending
    shear locking), and directional *FILM + *RADIATE boundary loads driven by mapped
    FDS AST(t) and h_c(t) (all temperatures in Kelvin with ABSOLUTE ZERO=0.0).
    """
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pts = beam.mesh.p.T  # (n_nodes, 3)
    conn = beam.abaqus_hex_conn  # (n_elems, 8), 0-based
    n_nodes = pts.shape[0]
    n_elems = conn.shape[0]

    # Group exposed boundary facets by structural sub-region (BFLG/WEB/TFLG/SLAB),
    # true outward normal direction, and longitudinal span zone so bottom flange,
    # +/-Y web faces, upper flange soffit, and concrete slab never cross-average AST.
    fire_facets = beam.facet_region_tags["all_fire_exposed"]
    f_centers, f_normals, _ = compute_boundary_facet_geometry(beam.mesh, fire_facets)

    # Map each boundary facet to its CalculiX C3D8/C3D8I element (1-based) and local face S1..S6:
    # C3D8 faces (0-based local vertex tuples):
    #   1: (0,3,2,1) [-Z], 2: (4,5,6,7) [+Z], 3: (0,1,5,4) [-Y],
    #   4: (1,2,6,5) [+X], 5: (2,3,7,6) [+Y], 6: (3,0,4,7) [-X]
    c3d8_face_sets = [
        frozenset([0, 3, 2, 1]),
        frozenset([4, 5, 6, 7]),
        frozenset([0, 1, 5, 4]),
        frozenset([1, 2, 6, 5]),
        frozenset([2, 3, 7, 6]),
        frozenset([3, 0, 4, 7]),
    ]

    n_span_zones = max(1, int(n_span_zones))
    x_edges = np.linspace(beam.x_origin, beam.x_origin + beam.span_L, n_span_zones + 1)
    reg_short = {
        "bottom_flange": "BFLG",
        "web": "WEB",
        "top_flange": "TFLG",
        "concrete_slab": "SLAB",
    }
    axes_names = ("X", "Y", "Z")

    zone_facets: Dict[str, List[Tuple[int, int, int]]] = {}  # zone_key -> [(jf_idx, elem_1based, face_1to6)]
    for jf, fid in enumerate(fire_facets):
        elem_id = int(beam.mesh.f2t[0, fid])
        f_verts = set(int(v) for v in beam.mesh.facets[:, fid])
        e_verts = list(int(v) for v in conn[elem_id])
        loc_set = frozenset(e_verts.index(v) for v in f_verts)
        ccx_face = 1
        for k_face, ref_set in enumerate(c3d8_face_sets, start=1):
            if loc_set == ref_set:
                ccx_face = k_face
                break

        nvec = f_normals[jf]
        axis_idx = int(np.argmax(np.abs(nvec)))
        sgn_tag = "POS" if nvec[axis_idx] >= 0.0 else "NEG"
        dir_label = f"{sgn_tag}{axes_names[axis_idx]}"
        xz = int(np.clip(np.searchsorted(x_edges[1:], f_centers[jf, 0]), 0, n_span_zones - 1)) + 1
        rtag = reg_short.get(beam.elem_region_tag[elem_id], "CONC" if beam.elem_material_id[elem_id] == 1 else "STL")
        z_key = f"{rtag}_{dir_label}_Z{xz}"
        zone_facets.setdefault(z_key, []).append((jf, elem_id + 1, ccx_face))

    lines: List[str] = [
        "*HEADING",
        "FDS BNDF-AST to CalculiX 3D Coupled Thermomechanical Model (SI Units: m, N, s, K)",
        f"** Nodes: {n_nodes}, C3D8I Elements: {n_elems}, Exposure Zones: {len(zone_facets)}",
        "*PHYSICAL CONSTANTS, ABSOLUTE ZERO=0.0, STEFAN BOLTZMANN=5.6703744E-08",
        "*NODE, NSET=NALL",
    ]
    for nid, (x, y, z) in enumerate(pts, start=1):
        lines.append(f"{nid}, {x:.6f}, {y:.6f}, {z:.6f}")

    steel_elems = [eid + 1 for eid in range(n_elems) if beam.elem_material_id[eid] == 0]
    conc_elems = [eid + 1 for eid in range(n_elems) if beam.elem_material_id[eid] == 1]

    lines.append("*ELEMENT, TYPE=C3D8I, ELSET=E_STEEL")
    for eid in steel_elems:
        c = conn[eid - 1] + 1
        lines.append(f"{eid}, {c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}")

    if conc_elems:
        lines.append("*ELEMENT, TYPE=C3D8I, ELSET=E_CONCRETE")
        for eid in conc_elems:
            c = conn[eid - 1] + 1
            lines.append(f"{eid}, {c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}")

    # Support & midspan node sets matching 3D simply-supported pin-roller restraints
    pin_idx = np.where(
        np.isclose(pts[:, 0], beam.x_origin, atol=1e-5) & np.isclose(pts[:, 2], beam.z_bottom, atol=1e-5)
    )[0]
    rol_idx = np.where(
        np.isclose(pts[:, 0], beam.x_origin + beam.span_L, atol=1e-5)
        & np.isclose(pts[:, 2], beam.z_bottom, atol=1e-5)
    )[0]
    pin_nodes = pin_idx + 1
    rol_nodes = rol_idx + 1
    pin_center_nid = int(pin_idx[np.argmin(np.abs(pts[pin_idx, 1] - beam.y_center))]) + 1
    rol_center_nid = int(rol_idx[np.argmin(np.abs(pts[rol_idx, 1] - beam.y_center))]) + 1

    nx_unique = max(1, len(np.unique(np.round(pts[:, 0], 5))) - 1)
    x_nodal_tol = 0.6 * (beam.span_L / nx_unique)
    mid_nodes = (
        np.where(
            (np.abs(pts[:, 0] - (beam.x_origin + 0.5 * beam.span_L)) <= x_nodal_tol + 1e-6)
            & np.isclose(pts[:, 2], beam.z_bottom, atol=1e-5)
        )[0]
        + 1
    )

    lines.append("*NSET, NSET=NPIN")
    lines.append(", ".join(str(int(n)) for n in pin_nodes))
    lines.append("*NSET, NSET=NROLLER")
    lines.append(", ".join(str(int(n)) for n in rol_nodes))
    lines.append("*NSET, NSET=NMIDSPAN")
    lines.append(", ".join(str(int(n)) for n in mid_nodes))

    # Eurocode 3 Steel Material (all temperatures in Kelvin!)
    t_grid_C = [20.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 735.0, 800.0, 900.0, 1000.0]
    t_grid_K = np.array(t_grid_C) + KELVIN_OFFSET
    lines.extend(
        [
            "*MATERIAL, NAME=EC3_STEEL",
            "*DENSITY",
            "7850.0",
            "*CONDUCTIVITY",
        ]
    )
    for tk, kv in zip(t_grid_K, steel_conductivity_ec3(t_grid_K)):
        lines.append(f"{kv:.3f}, {tk:.2f}")
    lines.append("*SPECIFIC HEAT")
    for tk, cpv in zip(t_grid_K, steel_specific_heat_ec3(t_grid_K)):
        lines.append(f"{cpv:.2f}, {tk:.2f}")
    lines.append("*ELASTIC")
    for tk, ev in zip(t_grid_K, steel_youngs_modulus_ec3(t_grid_K)):
        lines.append(f"{ev:.4E}, 0.30, {tk:.2f}")
    lines.append(f"*EXPANSION, ZERO={T_init_C + KELVIN_OFFSET:.2f}")
    for tk, epsv in zip(t_grid_K[1:], steel_thermal_strain_ec3(t_grid_K[1:], T_init_C + KELVIN_OFFSET)):
        sec_alpha = epsv / max(1.0, tk - (T_init_C + KELVIN_OFFSET))
        lines.append(f"{sec_alpha:.5E}, {tk:.2f}")
    lines.append("*PLASTIC")
    for tk, fyv in zip(t_grid_K, steel_yield_strength_ec3(t_grid_K)):
        lines.append(f"{fyv:.4E}, 0.000, {tk:.2f}")
        lines.append(f"{1.05 * fyv:.4E}, 0.020, {tk:.2f}")

    lines.append("*SOLID SECTION, ELSET=E_STEEL, MATERIAL=EC3_STEEL")

    if conc_elems:
        lines.extend(
            [
                "*MATERIAL, NAME=EC2_CONCRETE",
                "*DENSITY",
                "2000.0",
                "*CONDUCTIVITY",
            ]
        )
        for tk, kv in zip(t_grid_K, concrete_conductivity_ec2(t_grid_K)):
            lines.append(f"{kv:.3f}, {tk:.2f}")
        lines.append("*SPECIFIC HEAT")
        for tk, cpv in zip(t_grid_K, concrete_specific_heat_ec2(t_grid_K)):
            lines.append(f"{cpv:.2f}, {tk:.2f}")
        lines.append("*ELASTIC")
        for tk, ev in zip(t_grid_K, concrete_youngs_modulus_ec2(t_grid_K)):
            lines.append(f"{ev:.4E}, 0.20, {tk:.2f}")
        lines.append(f"*EXPANSION, ZERO={T_init_C + KELVIN_OFFSET:.2f}")
        for tk, epsv in zip(t_grid_K[1:], concrete_thermal_strain_ec2(t_grid_K[1:], T_init_C + KELVIN_OFFSET)):
            sec_alpha = epsv / max(1.0, tk - (T_init_C + KELVIN_OFFSET))
            lines.append(f"{sec_alpha:.5E}, {tk:.2f}")
        lines.append("*SOLID SECTION, ELSET=E_CONCRETE, MATERIAL=EC2_CONCRETE")

    # Initial Conditions (Temperature = DOF 11 in CalculiX)
    T0_K = T_init_C + KELVIN_OFFSET
    lines.extend(
        [
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            f"NALL, {T0_K:.2f}",
        ]
    )

    # Amplitudes for radiative-effective AST(t) [K] and h_c(t) [W/m2/K] per zone
    t_arr = np.asarray(times, dtype=np.float64)
    # Subsample up to 40 points per amplitude so lines stay clean
    stride = max(1, len(t_arr) // 40)
    s_idx = np.unique(np.append(np.arange(0, len(t_arr), stride), len(t_arr) - 1))

    for z_key, flist in sorted(zone_facets.items()):
        jf_arr = np.array([item[0] for item in flist], dtype=np.int64)
        ast_z = np.power(np.mean(np.power(mapped_bc["ast_K"][:, jf_arr], 4.0), axis=1), 0.25)
        hc_z = np.mean(mapped_bc["hc"][:, jf_arr], axis=1)

        lines.append(f"*AMPLITUDE, NAME=AMP_AST_{z_key}")
        pairs_ast = [f"{t_arr[i]:.2f}, {ast_z[i]:.2f}" for i in s_idx]
        for k in range(0, len(pairs_ast), 4):
            lines.append(", ".join(pairs_ast[k : k + 4]))

        lines.append(f"*AMPLITUDE, NAME=AMP_HC_{z_key}")
        pairs_hc = [f"{t_arr[i]:.2f}, {hc_z[i]:.3f}" for i in s_idx]
        for k in range(0, len(pairs_hc), 4):
            lines.append(", ".join(pairs_hc[k : k + 4]))

    dt_init = max(0.5, float(t_arr[-1]) / 60.0)
    t_total = max(1.0, float(t_arr[-1]))
    dt_max = max(dt_init, t_total / 30.0)
    lines.extend(
        [
            "*STEP, NLGEOM, INC=500",
            "*COUPLED TEMPERATURE-DISPLACEMENT",
            f"{dt_init:.2f}, {t_total:.2f}, 1.0E-04, {dt_max:.2f}",
            "*BOUNDARY",
            "NPIN, 1, 1, 0.0",
            "NPIN, 3, 3, 0.0",
            f"{pin_center_nid}, 2, 2, 0.0",
            "NROLLER, 3, 3, 0.0",
            f"{rol_center_nid}, 2, 2, 0.0",
        ]
    )

    if distributed_load_N_m > 0.0:
        top_p = (distributed_load_N_m * beam.span_L) / max(1e-6, beam.slab_width * beam.span_L)
        lines.append("*DLOAD")
        for eid in (conc_elems if conc_elems else steel_elems):
            # Apply downward pressure on top elements (+Z face S2 -> P2)
            z_top_e = np.max(pts[conn[eid - 1], 2])
            if z_top_e >= beam.z_bottom + beam.total_height - 1e-4:
                lines.append(f"{eid}, P2, {top_p:.2f}")

    # *FILM and *RADIATE driven by directional FDS AST!
    for z_key, flist in sorted(zone_facets.items()):
        eps_val = concrete_emissivity if z_key.startswith(("SLAB_", "CONC_")) else steel_emissivity
        lines.append(f"*FILM, AMPLITUDE=AMP_AST_{z_key}, FILM AMPLITUDE=AMP_HC_{z_key}")
        for _, eid1, fnum in flist:
            lines.append(f"{eid1}, F{fnum}, 1.0, 1.0")
        lines.append(f"*RADIATE, AMPLITUDE=AMP_AST_{z_key}")
        for _, eid1, fnum in flist:
            lines.append(f"{eid1}, R{fnum}, 1.0, {eps_val:.3f}")

    lines.extend(
        [
            "*NODE PRINT, NSET=NMIDSPAN",
            "U, NT",
            "*NODE FILE",
            "U, NT",
            "*EL FILE",
            "S, E",
            "*END STEP",
            "",
        ]
    )

    text = "\n".join(lines)
    out_file.write_text(text, encoding="utf-8")
    return {
        "calculix_inp_path": str(out_file),
        "element_type": "C3D8I",
        "n_nodes": n_nodes,
        "n_elements": n_elems,
        "n_exposure_zones": len(zone_facets),
        "file_size_bytes": out_file.stat().st_size,
        "has_film_and_radiate": ("*FILM" in text and "*RADIATE" in text and "*COUPLED TEMPERATURE-DISPLACEMENT" in text),
    }


def export_openseespy_script(
    beam: StructuralBeamMesh3D,
    times: np.ndarray,
    T_history_C: Dict[str, List[float]],
    output_path: str | Path,
    distributed_load_N_m: float = 8000.0,
    n_span_elems: int = 12,
) -> Dict[str, Any]:
    """
    Export a valid, executable OpenSeesPy (.py) structural fire analysis script + companion
    5-point temperature history (.dat) file using Steel01Thermal / Concrete02Thermal,
    FiberThermal cross-sections, Lobatto beamIntegration, dispBeamColumnThermal, and
    5-point -beamThermal ThermalAction stepped from the companion .dat file.
    """
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    dat_file = out_file.with_name(f"{out_file.stem}_thermal.dat")

    t_list = [float(t) for t in times]
    dt_bot = [float(v) - 20.0 for v in T_history_C["bottom_flange"]]
    dt_web = [float(v) - 20.0 for v in T_history_C["web"]]
    dt_top = [float(v) - 20.0 for v in T_history_C["top_flange"]]
    dt_slab = [float(v) - 20.0 for v in T_history_C.get("slab", T_history_C["top_flange"])]

    H_st = beam.steel_height
    if beam.has_concrete_slab and beam.slab_thick > 1e-6:
        y1 = -0.5 * H_st
        y2 = -0.25 * H_st
        y3 = 0.0
        y4 = 0.5 * H_st
        y5 = 0.5 * H_st + beam.slab_thick
        dt_rows = [
            (
                t_list[i],
                dt_bot[i],
                0.5 * (dt_bot[i] + dt_web[i]),
                dt_web[i],
                dt_top[i],
                dt_slab[i],
            )
            for i in range(len(t_list))
        ]
    else:
        y1 = -0.5 * H_st
        y2 = -0.25 * H_st
        y3 = 0.0
        y4 = 0.25 * H_st
        y5 = 0.5 * H_st
        dt_rows = [
            (
                t_list[i],
                dt_bot[i],
                0.5 * (dt_bot[i] + dt_web[i]),
                dt_web[i],
                0.5 * (dt_web[i] + dt_top[i]),
                dt_top[i],
            )
            for i in range(len(t_list))
        ]

    dat_lines = [
        f"{row[0]:.3f} {row[1]:.3f} {row[2]:.3f} {row[3]:.3f} {row[4]:.3f} {row[5]:.3f}"
        for row in dt_rows
    ]
    dat_file.write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    script = f'''#!/usr/bin/env python3
"""
Auto-generated OpenSeesPy Structural Fire Analysis Deck (from FDS BNDF-AST Mapper).
Uses Steel01Thermal, FiberThermal, dispBeamColumnThermal, and 5-point -beamThermal ThermalAction.
"""
import json
from pathlib import Path
import sys
import openseespy.opensees as ops

THERMAL_DAT_FILE = Path(__file__).resolve().with_name("{dat_file.name}")
T_END = {t_list[-1]:.3f}
N_DATA_STEPS = {len(t_list)}
Y_DEPTH_COORDS = ({y1:.6f}, {y2:.6f}, {y3:.6f}, {y4:.6f}, {y5:.6f})


def build_and_run_opensees_fire_model():
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)

    L = {beam.span_L:.6f}
    n_ele = {int(n_span_elems)}
    dx = L / n_ele
    for i in range(n_ele + 1):
        ops.node(i + 1, i * dx, 0.0)

    # Simply-supported pin-roller restraints
    ops.fix(1, 1, 1, 0)
    ops.fix(n_ele + 1, 0, 1, 0)

    # Eurocode 3 thermal steel & concrete uniaxial materials
    ops.uniaxialMaterial("Steel01Thermal", 1, 355.0e6, 210.0e9, 0.01)
    ops.uniaxialMaterial("Concrete02Thermal", 2, -30.0e6, -0.002, -6.0e6, -0.005, 0.1, 3.0e6, 1.5e9)

    # 3D I-beam (+ optional composite slab) FiberThermal section
    bf, tf, tw = {beam.flange_width:.6f}, {beam.flange_thick:.6f}, {beam.web_thick:.6f}
    H_st = {H_st:.6f}
    hw = H_st - 2.0 * tf

    ops.section("FiberThermal", 1)
    ops.patch("rect", 1, 4, 2, -0.5 * H_st, -0.5 * bf, -0.5 * H_st + tf, 0.5 * bf)
    ops.patch("rect", 1, 8, 2, -0.5 * hw, -0.5 * tw, 0.5 * hw, 0.5 * tw)
    ops.patch("rect", 1, 4, 2, 0.5 * H_st - tf, -0.5 * bf, 0.5 * H_st, 0.5 * bf)
'''
    if beam.has_concrete_slab:
        script += f'''    ops.patch("rect", 2, 6, 4, 0.5 * H_st, -0.5 * {beam.slab_width:.6f}, 0.5 * H_st + {beam.slab_thick:.6f}, 0.5 * {beam.slab_width:.6f})
'''

    script += '''
    ops.geomTransf("Corotational", 1)
    ops.beamIntegration("Lobatto", 1, 1, 5)
    for e in range(1, n_ele + 1):
        ops.element("dispBeamColumnThermal", e, e, e + 1, 1, 1)

    # Gravity mechanical load pattern
    ops.timeSeries("Constant", 1)
    ops.pattern("Plain", 1, 1)
    for e in range(1, n_ele + 1):
'''
    script += f'''        ops.eleLoad("-ele", e, "-type", "-beamUniform", {-abs(distributed_load_N_m):.3f})
'''
    script += '''
    ops.system("BandGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.test("NormDispIncr", 1.0e-8, 50)
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Newton")
    ops.analysis("Static")
    rc_grav = ops.analyze(1)
    if rc_grav != 0:
        raise RuntimeError(f"OpenSeesPy gravity step failed to converge (rc={rc_grav})")
    ops.loadConst("-time", 0.0)

    # Transient 5-point Beam2dThermalAction loaded from companion .dat file
    rows = [
        [float(tok) for tok in ln.split()]
        for ln in THERMAL_DAT_FILE.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    y1, y2, y3, y4, y5 = Y_DEPTH_COORDS

    ops.wipeAnalysis()
    ops.system("BandGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.test("NormDispIncr", 1.0e-6, 50)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ops.timeSeries("Linear", 2)

    mid_node = n_ele // 2 + 1
    end_node = n_ele + 1
    history = []
    for step_idx, row in enumerate(rows):
        t_phys, dt1, dt2, dt3, dt4, dt5 = row[:6]
        if step_idx > 0:
            ops.remove("loadPattern", 2)
        ops.setTime(0.0)
        ops.pattern("Plain", 2, 2)
        for e in range(1, n_ele + 1):
            ops.eleLoad(
                "-ele",
                e,
                "-type",
                "-beamThermal",
                dt1,
                y1,
                dt2,
                y2,
                dt3,
                y3,
                dt4,
                y4,
                dt5,
                y5,
            )
        rc = ops.analyze(1)
        if rc != 0:
            ops.algorithm("ModifiedNewton")
            rc = ops.analyze(1)
            ops.algorithm("Newton")
        if rc != 0:
            raise RuntimeError(f"OpenSeesPy thermal step {step_idx} (t={t_phys}s) failed (rc={rc})")
        history.append((t_phys, ops.nodeDisp(mid_node, 2), ops.nodeDisp(end_node, 1)))
    return history


if __name__ == "__main__":
    res = build_and_run_opensees_fire_model()
    if "--json" in sys.argv:
        uz_mm = [round(item[1] * 1000.0, 4) for item in res]
        ux_mm = [round(item[2] * 1000.0, 4) for item in res]
        payload = {
            "opensees_version": getattr(ops, "version", lambda: "unknown")(),
            "n_steps_completed": len(res),
            "time_s": [round(item[0], 3) for item in res],
            "midspan_uz_mm": uz_mm,
            "roller_ux_mm": ux_mm,
            "initial_gravity_uz_mm": uz_mm[0] if uz_mm else 0.0,
            "final_midspan_uz_mm": uz_mm[-1] if uz_mm else 0.0,
            "peak_downward_deflection_mm": min(uz_mm) if uz_mm else 0.0,
            "final_roller_ux_mm": ux_mm[-1] if ux_mm else 0.0,
        }
        print(json.dumps(payload))
    else:
        print(f"Completed {len(res)} OpenSeesPy thermal steps; final midspan uz={res[-1][1]*1000:.2f} mm")
'''
    out_file.write_text(script, encoding="utf-8")
    # Verify valid Python AST syntax
    py_ast.parse(script)
    return {
        "openseespy_path": str(out_file),
        "thermal_dat_path": str(dat_file),
        "n_depth_points": 5,
        "depth_coords_m": [round(y1, 6), round(y2, 6), round(y3, 6), round(y4, 6), round(y5, 6)],
        "valid_python_ast": True,
        "file_size_bytes": out_file.stat().st_size,
        "thermal_dat_size_bytes": dat_file.stat().st_size,
        "has_thermal_action": ("-beamThermal" in script and "dispBeamColumnThermal" in script),
    }


def export_safir_tem(
    beam: StructuralBeamMesh3D,
    times: np.ndarray,
    T_nodes_history_K: np.ndarray,
    output_path: str | Path,
) -> Dict[str, Any]:
    """
    Export a valid SAFIR (.tem) cross-section fiber temperature history file from the
    mid-span 3D FEM cross-section for direct use by SAFIR 3D BEAM structural elements.
    """
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Extract mid-span cross-section elements (elements straddling x_mid)
    x_mid = beam.x_origin + 0.5 * beam.span_L
    pts = beam.mesh.p.T
    conn = beam.abaqus_hex_conn
    elem_centers = pts[conn].mean(axis=1)  # (n_elems, 3)
    x_unique = np.unique(np.round(elem_centers[:, 0], 6))
    x_closest = x_unique[np.argmin(np.abs(x_unique - x_mid))]
    sec_elems = np.where(np.isclose(elem_centers[:, 0], x_closest, atol=1e-4))[0]

    # Compute 2D cross-section fiber coordinates (y_sec, z_sec), cross-sectional area, and material
    fibers: List[Tuple[float, float, float, int, np.ndarray]] = []
    z_gc = beam.z_bottom + 0.5 * beam.steel_height
    for eid in sec_elems:
        enodes = conn[eid]
        epts = pts[enodes]
        dy = float(np.max(epts[:, 1]) - np.min(epts[:, 1]))
        dz = float(np.max(epts[:, 2]) - np.min(epts[:, 2]))
        area = dy * dz
        yc = float(np.mean(epts[:, 1]) - beam.y_center)
        zc = float(np.mean(epts[:, 2]) - z_gc)
        mat_num = int(beam.elem_material_id[eid]) + 1  # SAFIR 1-based material ID (1=STEELEC3, 2=SILCONC_EN)
        fibers.append((yc, zc, area, mat_num, enodes))

    # Torsional St-Venant constant J ~= sum(b * t^3 / 3) for I-section
    hw = beam.steel_height - 2.0 * beam.flange_thick
    J_torsion = (2.0 * beam.flange_width * (beam.flange_thick**3) + hw * (beam.web_thick**3)) / 3.0

    lines: List[str] = [
        "SAFIR_THERMAL_SECTION_FROM_FDS_BNDF_AST",
        f"   NFIBER    {len(fibers)}",
        "   FIBERS",
        "   NODELINE  0.000000  0.000000",
        "   YC_ZC     0.000000  0.000000",
        f"   GJ        {80.77e9 * J_torsion:.6E}",
        "   NMAT   2" if beam.has_concrete_slab else "   NMAT   1",
        "   STEELEC3",
    ]
    if beam.has_concrete_slab:
        lines.append("   SILCONC_EN")

    for yc, zc, area, mat_num, _ in fibers:
        lines.append(f"   {yc:12.6f}  {zc:12.6f}  {area:12.7f}  {mat_num:2d}")

    for s_idx, t_val in enumerate(times):
        lines.append(f"   TIME   {float(t_val):10.3f}")
        T_step_C = T_nodes_history_K[s_idx] - KELVIN_OFFSET
        for idx_f, (_, _, _, _, enodes) in enumerate(fibers, start=1):
            tf_C = float(np.mean(T_step_C[enodes]))
            lines.append(f"   {idx_f:5d}  {tf_C:10.3f}")

    text = "\n".join(lines) + "\n"
    out_file.write_text(text, encoding="utf-8")
    return {
        "safir_tem_path": str(out_file),
        "n_fibers": len(fibers),
        "n_time_steps": int(len(times)),
        "file_size_bytes": out_file.stat().st_size,
        "valid_safir_tem": ("NFIBER" in text and "TIME" in text and "STEELEC3" in text),
    }


# ---------------------------------------------------------------------------
# Direct Subprocess Discovery & Execution: CalculiX (ccx) and OpenSeesPy
# ---------------------------------------------------------------------------

_CACHED_OPENSEES_RUNNER: Optional[List[str]] = None
_OPENSEES_PROBED: bool = False


def find_ccx_binary() -> Optional[str]:
    """
    Locate an installed CalculiX (`ccx`) solver executable.

    Search precedence:
      1. `CCX_BIN` environment variable
      2. `shutil.which` across `ccx`, `ccx_2.23`, `ccx_2.22`, `ccx_2.21`
      3. Standard macOS Homebrew / Linux local paths (`/opt/homebrew/bin/ccx`,
         `/opt/homebrew/opt/calculix@2.23/bin/ccx`, `/usr/local/bin/ccx`, `~/.local/bin/ccx`)
    """
    env_bin = os.environ.get("CCX_BIN", "").strip()
    candidates: List[str] = []
    if env_bin:
        candidates.append(env_bin)
    for name in ("ccx", "ccx_2.23", "ccx_2.22", "ccx_2.21"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    candidates.extend(
        [
            "/opt/homebrew/bin/ccx",
            "/opt/homebrew/opt/calculix@2.23/bin/ccx",
            "/usr/local/bin/ccx",
            str(Path.home() / ".local" / "bin" / "ccx"),
        ]
    )
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
    return None


def _parse_calculix_dat_and_frd(
    inp_file: Path,
    n_structural_nodes: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse CalculiX `.dat` (NMIDSPAN history) and `.frd` (full 3D nodal NT & U fields)."""
    dat_file = inp_file.with_suffix(".dat")
    frd_file = inp_file.with_suffix(".frd")

    disp_by_time: Dict[float, Tuple[float, float]] = {}
    temp_by_time: Dict[float, float] = {}

    if dat_file.is_file():
        dat_lines = dat_file.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        n_ln = len(dat_lines)
        while i < n_ln:
            line = dat_lines[i].strip()
            if line.startswith("displacements (vx,vy,vz) for set NMIDSPAN and time"):
                t_val = float(line.split()[-1])
                i += 1
                ux_vals: List[float] = []
                uz_vals: List[float] = []
                while i < n_ln:
                    row = dat_lines[i].strip()
                    if not row:
                        if ux_vals:
                            break
                        i += 1
                        continue
                    parts = row.split()
                    if len(parts) >= 4 and parts[0].isdigit():
                        ux_vals.append(float(parts[1]) * 1000.0)
                        uz_vals.append(float(parts[3]) * 1000.0)
                        i += 1
                    else:
                        break
                if uz_vals:
                    disp_by_time[t_val] = (float(np.mean(ux_vals)), float(np.mean(uz_vals)))
                continue

            if line.startswith("temperatures for set NMIDSPAN and time"):
                t_val = float(line.split()[-1])
                i += 1
                nt_vals: List[float] = []
                while i < n_ln:
                    row = dat_lines[i].strip()
                    if not row:
                        if nt_vals:
                            break
                        i += 1
                        continue
                    parts = row.split()
                    if len(parts) >= 2 and parts[0].isdigit():
                        nt_vals.append(float(parts[1]) - KELVIN_OFFSET)
                        i += 1
                    else:
                        break
                if nt_vals:
                    temp_by_time[t_val] = float(np.mean(nt_vals))
                continue
            i += 1

    times_sorted = sorted(disp_by_time.keys())
    hist_uz_mm = [round(disp_by_time[t][1], 4) for t in times_sorted]
    hist_ux_mm = [round(disp_by_time[t][0], 4) for t in times_sorted]
    hist_temp_C: List[float] = []
    for t in times_sorted:
        if t in temp_by_time:
            hist_temp_C.append(round(temp_by_time[t], 3))
        elif temp_by_time:
            nearest_t = min(temp_by_time.keys(), key=lambda tk: abs(tk - t))
            hist_temp_C.append(round(temp_by_time[nearest_t], 3))

    frd_peak_temp_C: Optional[float] = None
    frd_final_max_temp_C: Optional[float] = None
    frd_n_disp_blocks = 0

    if frd_file.is_file():
        # Stream line-by-line over fixed-width CalculiX ASCII .frd blocks
        in_ndtemp = False
        block_max_K = -1.0e30
        global_max_K = -1.0e30
        with frd_file.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                if raw.startswith(" -4  DISP"):
                    frd_n_disp_blocks += 1
                    in_ndtemp = False
                elif raw.startswith(" -4  NDTEMP"):
                    in_ndtemp = True
                    block_max_K = -1.0e30
                elif in_ndtemp:
                    if raw.startswith(" -1"):
                        nid = int(raw[3:13])
                        if n_structural_nodes is None or nid <= n_structural_nodes:
                            val_K = float(raw[13:25])
                            if val_K > block_max_K:
                                block_max_K = val_K
                            if val_K > global_max_K:
                                global_max_K = val_K
                    elif raw.startswith(" -3"):
                        in_ndtemp = False
        if global_max_K > -1.0e20:
            frd_peak_temp_C = round(global_max_K - KELVIN_OFFSET, 3)
        if block_max_K > -1.0e20:
            frd_final_max_temp_C = round(block_max_K - KELVIN_OFFSET, 3)

    peak_downward_mm = float(min(hist_uz_mm)) if hist_uz_mm else 0.0
    final_uz_mm = float(hist_uz_mm[-1]) if hist_uz_mm else 0.0
    final_mid_temp_C = float(hist_temp_C[-1]) if hist_temp_C else 20.0
    peak_temp_C = (
        frd_peak_temp_C
        if frd_peak_temp_C is not None
        else (float(max(hist_temp_C)) if hist_temp_C else 20.0)
    )

    return {
        "dat_path": str(dat_file) if dat_file.is_file() else None,
        "frd_path": str(frd_file) if frd_file.is_file() else None,
        "n_increments": max(len(times_sorted), frd_n_disp_blocks),
        "peak_downward_deflection_mm": round(peak_downward_mm, 3),
        "final_deflection_mm": round(final_uz_mm, 3),
        "final_roller_or_midspan_ux_mm": round(float(hist_ux_mm[-1]), 3) if hist_ux_mm else 0.0,
        "peak_temperature_C": round(peak_temp_C, 2),
        "final_max_temperature_C": round(frd_final_max_temp_C, 2) if frd_final_max_temp_C is not None else round(peak_temp_C, 2),
        "final_midspan_temp_C": round(final_mid_temp_C, 2),
        "time_history": {
            "time_s": [round(t, 3) for t in times_sorted],
            "midspan_uz_mm": hist_uz_mm,
            "midspan_ux_mm": hist_ux_mm,
            "midspan_temp_C": hist_temp_C,
        },
    }


def run_calculix_subprocess(
    inp_path: str | Path,
    ccx_bin: Optional[str] = None,
    timeout_s: float = 300.0,
    n_structural_nodes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute CalculiX (`ccx -i <job_stem>`) directly on an exported `.inp` deck via subprocess
    and parse the resulting `.dat` / `.frd` nodal temperatures (`NT`) and 3D displacements (`U`).
    """
    inp_file = Path(inp_path).resolve()
    if not inp_file.is_file():
        raise FileNotFoundError(f"CalculiX input deck not found: {inp_file}")

    binary = ccx_bin or find_ccx_binary()
    if not binary:
        return {
            "available": False,
            "executed": False,
            "inp_path": str(inp_file),
            "reason": "CalculiX (ccx) binary not found on PATH or standard install locations",
        }

    # Infer structural vertex count from *NODE block if not explicitly supplied
    if n_structural_nodes is None:
        in_node = False
        cnt = 0
        for ln in inp_file.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s.upper().startswith("*NODE") and not s.upper().startswith(("*NODE PRINT", "*NODE FILE")):
                in_node = True
                continue
            if in_node:
                if s.startswith("*"):
                    if not s.startswith("**"):
                        break
                elif s:
                    cnt += 1
        if cnt > 0:
            n_structural_nodes = cnt

    # Clean stale outputs for this stem so parsed outputs strictly correspond to this run
    for ext in (".dat", ".frd", ".sta", ".cvg", ".12d"):
        stale = inp_file.with_suffix(ext)
        if stale.exists():
            stale.unlink()

    env = os.environ.copy()
    # Keep SPOOLES + OpenBLAS single-threaded to avoid pthreads/OpenMP contention in non-MT SPOOLES builds
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["CCX_NPROC_EQUATION_SOLVER"] = "1"
    job_stem = inp_file.stem

    t0 = time.perf_counter()
    proc = subprocess.run(
        [binary, "-i", job_stem],
        cwd=str(inp_file.parent),
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    wall_s = time.perf_counter() - t0

    ver_match = re.search(r"CalculiX Version\s+([0-9.]+)", proc.stdout)
    ccx_version = ver_match.group(1) if ver_match else "unknown"
    job_finished = ("Job finished" in proc.stdout) and (proc.returncode == 0)

    parsed = _parse_calculix_dat_and_frd(inp_file, n_structural_nodes=n_structural_nodes)
    result: Dict[str, Any] = {
        "available": True,
        "executed": True,
        "job_finished": job_finished,
        "returncode": int(proc.returncode),
        "binary": str(binary),
        "version": ccx_version,
        "wall_time_s": round(wall_s, 3),
        "inp_path": str(inp_file),
        **parsed,
    }
    if not job_finished:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-25:])
        result["error_tail"] = tail
    return result


def find_openseespy_python(force_refresh: bool = False) -> Optional[List[str]]:
    """
    Locate a Python interpreter command list capable of importing `openseespy.opensees`.

    Checks `OPENSEES_PYTHON` env var, active `sys.executable`, `fds_fpe_prototypes/.venv`,
    sibling `fds/.github/fds_python_env`, `/opt/homebrew/bin/python3`, and Rosetta
    `arch -x86_64` fallback if needed on macOS.
    """
    global _CACHED_OPENSEES_RUNNER, _OPENSEES_PROBED
    if _OPENSEES_PROBED and not force_refresh:
        return list(_CACHED_OPENSEES_RUNNER) if _CACHED_OPENSEES_RUNNER is not None else None

    repo_root = Path(__file__).resolve().parents[3]
    candidates: List[List[str]] = []

    env_py = os.environ.get("OPENSEES_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py.split())

    # Fast in-process check for current interpreter first
    if not env_py:
        try:
            import importlib.util

            if importlib.util.find_spec("openseespy") is not None:
                _CACHED_OPENSEES_RUNNER = [sys.executable]
                _OPENSEES_PROBED = True
                return [sys.executable]
        except Exception:
            pass

    candidates.append([sys.executable])
    known_bins = [
        repo_root / ".venv" / "bin" / "python3",
        repo_root.parent / "fds" / ".github" / "fds_python_env" / "bin" / "python3",
        Path("/opt/homebrew/bin/python3.13"),
        Path("/opt/homebrew/bin/python3"),
    ]
    for p in known_bins:
        if p.is_file() and os.access(p, os.X_OK):
            cmd = [str(p)]
            if cmd not in candidates:
                candidates.append(cmd)

    # Optional macOS Rosetta fallback if an x86_64-only OpenSeesPy wheel is installed
    if sys.platform == "darwin" and shutil.which("arch"):
        for p in known_bins:
            if p.is_file() and os.access(p, os.X_OK):
                candidates.append(["arch", "-x86_64", str(p)])

    for cmd in candidates:
        try:
            chk = subprocess.run(
                [*cmd, "-c", "import openseespy.opensees as ops; print(ops.version())"],
                check=False,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            if chk.returncode == 0:
                _CACHED_OPENSEES_RUNNER = list(cmd)
                _OPENSEES_PROBED = True
                return list(cmd)
        except Exception:
            continue

    _CACHED_OPENSEES_RUNNER = None
    _OPENSEES_PROBED = True
    return None


def run_openseespy_subprocess(
    script_path: str | Path,
    python_cmd: Optional[Sequence[str] | str] = None,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    """
    Execute an exported `{chid}_opensees.py` script via subprocess and parse its transient
    mid-span vertical deflection (`uz_mm`) and roller expansion (`ux_mm`) history.
    """
    script_file = Path(script_path).resolve()
    if not script_file.is_file():
        raise FileNotFoundError(f"OpenSeesPy script not found: {script_file}")

    if isinstance(python_cmd, str):
        runner: Optional[List[str]] = python_cmd.split()
    elif python_cmd is not None:
        runner = list(python_cmd)
    else:
        runner = find_openseespy_python()

    if not runner:
        return {
            "available": False,
            "executed": False,
            "script_path": str(script_file),
            "reason": "No Python environment with `openseespy` installed was found",
        }

    t0 = time.perf_counter()
    proc = subprocess.run(
        [*runner, str(script_file), "--json"],
        cwd=str(script_file.parent),
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    wall_s = time.perf_counter() - t0

    payload: Dict[str, Any] = {}
    if proc.returncode == 0:
        for ln in reversed(proc.stdout.strip().splitlines()):
            ln_s = ln.strip()
            if ln_s.startswith("{") and ln_s.endswith("}"):
                try:
                    payload = json.loads(ln_s)
                    break
                except json.JSONDecodeError:
                    pass
        if not payload:
            m = re.search(
                r"Completed\s+(\d+)\s+OpenSeesPy thermal steps;\s+final midspan uz=([-+0-9.eE]+)\s*mm",
                proc.stdout,
            )
            if m:
                n_st = int(m.group(1))
                fin_uz = float(m.group(2))
                payload = {
                    "opensees_version": "3.x",
                    "n_steps_completed": n_st,
                    "final_midspan_uz_mm": fin_uz,
                    "peak_downward_deflection_mm": min(0.0, fin_uz),
                }

    converged = (proc.returncode == 0) and (payload.get("n_steps_completed", 0) > 0)
    result: Dict[str, Any] = {
        "available": True,
        "executed": True,
        "converged": converged,
        "returncode": int(proc.returncode),
        "runner": runner,
        "opensees_version": payload.get("opensees_version", "unknown"),
        "wall_time_s": round(wall_s, 3),
        "script_path": str(script_file),
        "n_steps_completed": int(payload.get("n_steps_completed", 0)),
        "initial_gravity_uz_mm": round(float(payload.get("initial_gravity_uz_mm", 0.0)), 3),
        "final_midspan_uz_mm": round(float(payload.get("final_midspan_uz_mm", 0.0)), 3),
        "peak_downward_deflection_mm": round(float(payload.get("peak_downward_deflection_mm", 0.0)), 3),
        "final_roller_ux_mm": round(float(payload.get("final_roller_ux_mm", 0.0)), 3),
    }
    if "time_s" in payload and "midspan_uz_mm" in payload:
        result["time_history"] = {
            "time_s": payload["time_s"],
            "midspan_uz_mm": payload["midspan_uz_mm"],
            "roller_ux_mm": payload.get("roller_ux_mm", []),
        }
    if not converged:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-25:])
        result["error_tail"] = tail
    return result


# ---------------------------------------------------------------------------
# End-to-End One-Way BNDF-AST -> 3D scikit-fem Pipeline
# ---------------------------------------------------------------------------


def run_oneway_bndf_to_fem(
    smv_path: str | Path,
    output_dir: str | Path,
    span_L: float = 3.6,
    x_origin: float = 0.2,
    y_center: float = 1.2,
    z_bottom: float = 1.85,
    include_concrete_slab: bool = True,
    time_scale_factor: float = 1.0,
    distributed_load_N_m: float = 12000.0,
    nx_elements: int = 20,
    mech_eval_stride: int = 2,
    run_ccx: bool = False,
    run_opensees: bool = False,
    run_external_solvers: bool | str = False,
    ccx_timeout_s: float = 300.0,
    opensees_timeout_s: float = 180.0,
) -> Dict[str, Any]:
    """
    Execute a full one-way FDS BNDF-AST -> 3D nonlinear transient thermal + thermomechanical
    scikit-fem structural analysis, emit CalculiX (.inp), OpenSeesPy (.py), and SAFIR (.tem),
    and optionally execute CalculiX (`ccx`) and/or OpenSeesPy directly via subprocesses.

    `time_scale_factor` optionally converts FDS accelerated fluid time (when FDS runs without
    TIME_SHRINK_FACTOR over a short fluid window) into structural heating exposure duration,
    or defaults to 1.0 when FDS already uses TIME_SHRINK_FACTOR / physical time.
    """
    t0_wall = time.perf_counter()
    case = parse_smv_file(smv_path)
    bndf_data = extract_consolidated_bndf(case)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    beam = build_3d_structural_beam_mesh(
        span_L=span_L,
        x_origin=x_origin,
        y_center=y_center,
        z_bottom=z_bottom,
        flange_width=0.16,
        flange_thick=0.012,
        web_height=0.176,
        web_thick=0.008,
        nx=nx_elements,
        include_concrete_slab=include_concrete_slab,
        slab_width=0.60,
        slab_thick=0.10,
    )

    mapper = DirectionalBNDFMapper(
        bndf_data,
        obst_only=True,
        bbox_filter=(
            x_origin - 0.3,
            x_origin + span_L + 0.3,
            y_center - 0.6,
            y_center + 0.6,
            z_bottom - 0.3,
            z_bottom + beam.total_height + 0.3,
        ),
    )

    solver = Skfem3DThermomechanicalSolver(
        beam,
        T_init_C=20.0,
        steel_emissivity=0.80,
        concrete_emissivity=0.70,
        distributed_load_N_m=distributed_load_N_m,
        use_quadratic_mechanics=True,
    )

    mapped_bc = mapper.project_onto_facets(
        solver.f_centers,
        solver.f_normals,
        k_neighbors=4,
        max_search_radius=0.8,
        unexposed_z_top=(z_bottom + beam.total_height) if include_concrete_slab else None,
    )

    # Diagnostic directional AST breakdown across distinct structural sub-faces
    def _mean_face_ast_C(tag_name: str) -> List[float]:
        tag_fids = set(int(v) for v in beam.facet_region_tags[tag_name])
        sub = [j for j, fid in enumerate(solver.fire_facets) if int(fid) in tag_fids]
        if not sub:
            return [20.0] * len(mapper.times)
        return np.mean(mapped_bc["ast_C"][:, sub], axis=1).round(3).tolist()

    directional_ast_C = {
        "bottom_flange_underside_IOR_neg3": _mean_face_ast_C("bottom_flange_underside"),
        "web_fire_side_minus_y_IOR_neg2": _mean_face_ast_C("web_minus_y"),
        "web_shadow_side_plus_y_IOR_pos2": _mean_face_ast_C("web_plus_y"),
        "upper_flange_slab_underside_IOR_neg3": _mean_face_ast_C("upper_underside"),
        "top_unexposed_surface_IOR_pos3": _mean_face_ast_C("top_surface"),
    }

    struct_times = mapper.times * float(time_scale_factor)
    n_steps = len(struct_times)

    T_nodes_history_K = np.zeros((n_steps, beam.mesh.p.shape[1]), dtype=np.float64)
    T_nodes_history_K[0] = solver.T_K.copy()

    history_times: List[float] = []
    history_deflection_mm: List[float] = []
    history_T_bot_C: List[float] = []
    history_T_web_C: List[float] = []
    history_T_top_C: List[float] = []
    history_T_slab_C: List[float] = []
    history_E_ret: List[float] = []

    init_mech = solver.solve_thermomechanics()
    history_times.append(float(struct_times[0]))
    history_deflection_mm.append(init_mech["midspan_deflection_mm"])
    history_T_bot_C.append(init_mech["T_bottom_flange_mean_C"])
    history_T_web_C.append(init_mech["T_web_mean_C"])
    history_T_top_C.append(init_mech["T_top_flange_mean_C"])
    history_T_slab_C.append(init_mech["T_slab_mean_C"] if init_mech["T_slab_mean_C"] is not None else 20.0)
    history_E_ret.append(init_mech["min_steel_E_retention_ratio"])

    last_def = init_mech["midspan_deflection_mm"]
    last_er = init_mech["min_steel_E_retention_ratio"]

    for s in range(1, n_steps):
        dt_total = float(struct_times[s] - struct_times[s - 1])
        # Sub-step if dt_total > 15s for tight implicit time accuracy
        n_sub = max(1, int(np.ceil(dt_total / 15.0)))
        dt_sub = dt_total / n_sub
        for isub in range(1, n_sub + 1):
            w = isub / n_sub
            ast_sub = (1.0 - w) * mapped_bc["ast_K"][s - 1] + w * mapped_bc["ast_K"][s]
            hc_sub = (1.0 - w) * mapped_bc["hc"][s - 1] + w * mapped_bc["hc"][s]
            solver.advance_thermal_step(dt_sub, ast_sub, hc_sub)

        T_nodes_history_K[s] = solver.T_K.copy()

        if (s % max(1, mech_eval_stride) == 0) or (s == n_steps - 1):
            m_res = solver.solve_thermomechanics()
            last_def = m_res["midspan_deflection_mm"]
            last_er = m_res["min_steel_E_retention_ratio"]

        T_C = solver.T_K - KELVIN_OFFSET
        history_times.append(float(struct_times[s]))
        history_deflection_mm.append(last_def)
        history_T_bot_C.append(float(np.mean(T_C[solver.bot_flange_nodes])))
        history_T_web_C.append(float(np.mean(T_C[solver.web_nodes])))
        history_T_top_C.append(float(np.mean(T_C[solver.top_flange_nodes])))
        history_T_slab_C.append(
            float(np.mean(T_C[solver.slab_nodes])) if solver.slab_nodes.size > 0 else float(np.mean(T_C[solver.top_flange_nodes]))
        )
        history_E_ret.append(last_er)

    dE_internal_J = solver.compute_internal_enthalpy_change_J()
    q_integrated_J = solver.cumulative_boundary_energy_J
    energy_rel_mismatch = abs(dE_internal_J - q_integrated_J) / max(1.0, abs(q_integrated_J))

    ccx_inp_file = out_dir / f"{case.chid}_calculix.inp"
    ops_py_file = out_dir / f"{case.chid}_opensees.py"

    ccx_info = export_calculix_inp(
        beam,
        struct_times,
        mapped_bc,
        ccx_inp_file,
        distributed_load_N_m=distributed_load_N_m,
    )
    ops_info = export_openseespy_script(
        beam,
        struct_times,
        {
            "bottom_flange": history_T_bot_C,
            "web": history_T_web_C,
            "top_flange": history_T_top_C,
            "slab": history_T_slab_C,
        },
        ops_py_file,
        distributed_load_N_m=distributed_load_N_m,
    )
    safir_info = export_safir_tem(
        beam,
        struct_times,
        T_nodes_history_K,
        out_dir / f"{case.chid}_safir.tem",
    )

    auto_ext = (run_external_solvers is True) or (
        isinstance(run_external_solvers, str) and run_external_solvers.lower() in ("auto", "all", "true", "1")
    )
    do_ccx = bool(run_ccx or auto_ext)
    do_ops = bool(run_opensees or auto_ext)

    if do_ccx:
        ccx_run = run_calculix_subprocess(
            ccx_inp_file,
            timeout_s=ccx_timeout_s,
            n_structural_nodes=int(beam.mesh.p.shape[1]),
        )
    else:
        ccx_bin_found = find_ccx_binary()
        ccx_run = {
            "available": ccx_bin_found is not None,
            "executed": False,
            "binary": ccx_bin_found,
            "inp_path": str(ccx_inp_file),
        }

    if do_ops:
        ops_run = run_openseespy_subprocess(
            ops_py_file,
            timeout_s=opensees_timeout_s,
        )
    else:
        ops_runner_found = find_openseespy_python()
        ops_run = {
            "available": ops_runner_found is not None,
            "executed": False,
            "runner": ops_runner_found,
            "script_path": str(ops_py_file),
        }

    return {
        "chid": case.chid,
        "structural_mesh": {
            "n_vertices": int(beam.mesh.p.shape[1]),
            "n_hex_elements": int(beam.mesh.t.shape[1]),
            "thermal_dofs": int(solver.th_basis.N),
            "mechanics_dofs_HexS2": int(solver.mech_basis.N),
            "has_concrete_slab": beam.has_concrete_slab,
            "span_m": beam.span_L,
            "steel_height_m": beam.steel_height,
            "total_height_m": beam.total_height,
        },
        "unit_and_energy_audit": {
            "internal_temperature_unit": "Kelvin (K)",
            "wickstrom_flux_unit": "W/m^2",
            "cumulative_wickstrom_boundary_energy_J": round(q_integrated_J, 2),
            "volume_integrated_enthalpy_rise_J": round(dE_internal_J, 2),
            "energy_balance_relative_error": round(energy_rel_mismatch, 6),
        },
        "directional_ast_C": directional_ast_C,
        "time_history": {
            "time_s": history_times,
            "midspan_deflection_mm": [round(v, 3) for v in history_deflection_mm],
            "T_bottom_flange_C": [round(v, 2) for v in history_T_bot_C],
            "T_web_C": [round(v, 2) for v in history_T_web_C],
            "T_top_flange_C": [round(v, 2) for v in history_T_top_C],
            "T_concrete_slab_C": [round(v, 2) for v in history_T_slab_C],
            "min_steel_E_retention": [round(v, 4) for v in history_E_ret],
        },
        "peak_response": {
            "peak_downward_deflection_mm": round(float(np.min(history_deflection_mm)), 3),
            "max_abs_deflection_mm": round(float(np.max(np.abs(history_deflection_mm))), 3),
            "peak_bottom_flange_temp_C": round(float(np.max(history_T_bot_C)), 2),
            "peak_web_temp_C": round(float(np.max(history_T_web_C)), 2),
            "peak_top_flange_temp_C": round(float(np.max(history_T_top_C)), 2),
            "peak_concrete_slab_temp_C": round(float(np.max(history_T_slab_C)), 2),
            "min_steel_E_retention": round(float(np.min(history_E_ret)), 4),
        },
        "exported_fem_decks": {
            "calculix": ccx_info,
            "openseespy": ops_info,
            "safir": safir_info,
        },
        "external_solver_runs": {
            "calculix": ccx_run,
            "openseespy": ops_run,
        },
        "solver_wall_time_s": round(time.perf_counter() - t0_wall, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Map directional FDS BNDF (AST, h_c) onto a 3D scikit-fem structural model and emit/run CalculiX & OpenSeesPy decks."
    )
    parser.add_argument("smv", type=Path, help="Path to FDS .smv file")
    parser.add_argument("-o", "--output-dir", type=Path, default=None)
    parser.add_argument("--span", type=float, default=3.6)
    parser.add_argument("--x-origin", type=float, default=0.2)
    parser.add_argument("--y-center", type=float, default=1.2)
    parser.add_argument("--z-bottom", type=float, default=1.85)
    parser.add_argument("--no-slab", action="store_true")
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--run-ccx", action="store_true", help="Execute CalculiX (ccx) subprocess on exported .inp deck")
    parser.add_argument("--run-opensees", action="store_true", help="Execute OpenSeesPy subprocess on exported .py deck")
    parser.add_argument(
        "--run-solvers",
        action="store_true",
        help="Execute both CalculiX (ccx) and OpenSeesPy subprocesses on exported decks",
    )
    args = parser.parse_args()

    out_dir = args.output_dir or args.smv.resolve().parent
    res = run_oneway_bndf_to_fem(
        args.smv,
        out_dir,
        span_L=args.span,
        x_origin=args.x_origin,
        y_center=args.y_center,
        z_bottom=args.z_bottom,
        include_concrete_slab=not args.no_slab,
        time_scale_factor=args.time_scale,
        run_ccx=args.run_ccx,
        run_opensees=args.run_opensees,
        run_external_solvers=args.run_solvers,
    )
    summary: Dict[str, Any] = {"scikit_fem_peak_response": res["peak_response"]}
    if args.run_ccx or args.run_opensees or args.run_solvers:
        ext = res["external_solver_runs"]
        summary["external_solver_runs"] = {
            k: {fk: fv for fk, fv in v.items() if fk != "time_history"}
            for k, v in ext.items()
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
