#!/usr/bin/env python3
"""Role 1: 5-Smooth Conformal Guillotine & Superblock Tiling Agent.

Decomposes an arbitrary 3D multi-resolution requirement voxel mask
`req in {0, 1, 2, 4}` (0=exterior/solid void, 1=1x fire plume core,
2=2x smoke zone, 4=4x far-field corridor) into conformal axis-aligned FDS
&MESH boxes with 5-smooth FFT dimensions (I, J, K = 2^a 3^b 5^c >= 4) and
16-rank MPI schedules:

1. Conformal Grading & Supergrid Alignment (`prepare_conformal_grid`):
   - Enforces a >= 8-base-unit `req == 2` transition buffer around `req == 1`
     whenever `req == 4` would otherwise touch or prevent a valid >= 4-cell
     stride-2 mesh, guaranteeing zero illegal 4:1 face jumps.
   - Aligns stride-4 boundaries to mod-4 and stride-2 boundaries to mod-2
     (or mod-4 where touching stride-4) so `(ov0 - b0) % s == 0` holds across
     every shared planar face.
2. Void Carving, 5-Smooth Void/Fine Boundary Snapping & 3D Guillotine DP
   (`extract_macro_candidates`):
   - Compresses `req` onto its critical change planes, carves out all `req == 0`
     exterior void blocks, tests optional 5-smooth boundary snapping into
     adjacent void or finer regions (eliminating prime-7 spans like 56 -> 64
     or 56 -> 54 when beneficial), and solves an exact memoized 3D Guillotine
     Dynamic Program on every non-convex constant-stride connected component.
3. Halo-Aware 5-Smooth Conformal Subdivision + Coupled MILP Portfolio Search
   (`partition_and_balance_building`):
   - Subdivides heavy macro-boxes via context-aware 3D Guillotine DP that
     minimizes per-box `cell_work + 6.0 * fine_face_halo` across candidate
     mesh budgets M, scoring each candidate partition through Role 2's exact
     HiGHS MILP + simulated-annealing MPI scheduler.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any
import numpy as np

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mpi_balancer import (
        balance_meshes,
        build_mesh_graph,
        evaluate_rank_loads,
        factor_5_smooth,
        greedy_lpt_schedule,
        polish_schedule_local_search,
    )
else:
    from .mpi_balancer import (
        balance_meshes,
        build_mesh_graph,
        evaluate_rank_loads,
        factor_5_smooth,
        greedy_lpt_schedule,
        polish_schedule_local_search,
    )


def _build_5_smooth_table(max_n: int = 512) -> dict[int, float]:
    tbl: dict[int, float] = {}
    for n in range(4, max_n + 1):
        ok, _a, b, c = factor_5_smooth(n)
        if ok:
            tbl[n] = 0.05 * b + 0.10 * c
    return tbl


SMOOTH_PEN: dict[int, float] = _build_5_smooth_table(512)
SMOOTH_LIST: list[int] = sorted(SMOOTH_PEN.keys())


def prepare_conformal_grid(req: np.ndarray) -> np.ndarray:
    """Enforce 1 <-> 2 <-> 4 transition ring (>= 8 base units) and mod-4/mod-2 alignment."""
    lx, ly, lz = req.shape
    g = req.copy().astype(np.uint8)
    # Normalize any unexpected positive values down to {1, 2, 4}
    mask_pos = g > 0
    g[mask_pos & (g >= 4)] = 4
    g[mask_pos & (g == 3)] = 2
    g[mask_pos & (g == 2)] = 2
    g[mask_pos & (g == 1)] = 1

    # Fixed-point conformal grading + sliver promotion:
    # Guarantees (a) >= 8-unit req==2 transition ring between req==1 and req==4,
    # (b) mod-4 superblock alignment when domain spans are divisible by 4, and
    # (c) zero un-splittable thin macro-boxes (stride 4 span < 16 or == 28 -> stride 2;
    #     stride 2 span < 8 or == 14 -> stride 1).
    dom_mod4 = (lx % 4 == 0 and ly % 4 == 0 and lz % 4 == 0)
    for _iter in range(6):
        if np.any(g == 1) and np.any(g == 4):
            idx1 = np.argwhere(g == 1)
            x0, y0, z0 = idx1.min(axis=0)
            x1, y1, z1 = idx1.max(axis=0) + 1
            bx0, bx1 = max(0, x0 - 8), min(lx, x1 + 8)
            by0, by1 = max(0, y0 - 8), min(ly, y1 + 8)
            bz0, bz1 = max(0, z0 - 8), min(lz, z1 + 8)
            if np.any(g[bx0:bx1, by0:by1, bz0:bz1] == 4):
                sb_x, sb_y, sb_z = (lx + 3) // 4, (ly + 3) // 4, (lz + 3) // 4
                has1 = np.zeros((sb_x, sb_y, sb_z), dtype=bool)
                for ix in range(sb_x):
                    for iy in range(sb_y):
                        for iz in range(sb_z):
                            sub = g[
                                4 * ix : min(lx, 4 * ix + 4),
                                4 * iy : min(ly, 4 * iy + 4),
                                4 * iz : min(lz, 4 * iz + 4),
                            ]
                            if np.any(sub == 1):
                                has1[ix, iy, iz] = True
                dil = np.zeros_like(has1)
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        for dz in range(-2, 3):
                            sx0, sx1 = max(0, dx), min(sb_x, sb_x + dx)
                            tx0, tx1 = max(0, -dx), min(sb_x, sb_x - dx)
                            sy0, sy1 = max(0, dy), min(sb_y, sb_y + dy)
                            ty0, ty1 = max(0, -dy), min(sb_y, sb_y - dy)
                            sz0, sz1 = max(0, dz), min(sb_z, sb_z + dz)
                            tz0, tz1 = max(0, -dz), min(sb_z, sb_z - dz)
                            dil[sx0:sx1, sy0:sy1, sz0:sz1] |= has1[tx0:tx1, ty0:ty1, tz0:tz1]
                for ix, iy, iz in np.argwhere(dil):
                    sl = (
                        slice(4 * ix, min(lx, 4 * ix + 4)),
                        slice(4 * iy, min(ly, 4 * iy + 4)),
                        slice(4 * iz, min(lz, 4 * iz + 4)),
                    )
                    sub = g[sl]
                    sub[sub == 4] = 2

        ux, uy, uz = _critical_planes(g)
        if dom_mod4 and any(v % 4 != 0 for v in ux + uy + uz):
            g_aligned = np.zeros_like(g)
            for x0 in range(0, lx, 4):
                x1 = min(lx, x0 + 4)
                for y0 in range(0, ly, 4):
                    y1 = min(ly, y0 + 4)
                    for z0 in range(0, lz, 4):
                        z1 = min(lz, z0 + 4)
                        sub = g[x0:x1, y0:y1, z0:z1]
                        act = sub[sub > 0]
                        if len(act) > 0:
                            g_aligned[x0:x1, y0:y1, z0:z1] = int(np.min(act))
            g = g_aligned

        # Check all constant-stride macro-boxes for un-splittable thin spans (< 4*s or Frobenius gap 7*s)
        changed = False
        macros_chk = extract_macro_boxes(g)
        for mb in macros_chk:
            s = int(mb["stride"])
            mx0, mx1, my0, my1, mz0, mz1 = mb["xb"]
            spans = (mx1 - mx0, my1 - my0, mz1 - mz0)
            if s == 4 and any(sp < 16 or sp == 28 for sp in spans):
                sub = g[mx0:mx1, my0:my1, mz0:mz1]
                sub[sub == 4] = 2
                changed = True
            elif s == 2 and any(sp < 8 or sp == 14 for sp in spans):
                sub = g[mx0:mx1, my0:my1, mz0:mz1]
                sub[sub == 2] = 1
                changed = True
        if not changed:
            break

    return g


def _critical_planes(g: np.ndarray) -> tuple[list[int], list[int], list[int]]:
    """Find exact coordinate change planes along X, Y, Z."""
    lx, ly, lz = g.shape
    ux = [0] + [x for x in range(1, lx) if not np.array_equal(g[x, :, :], g[x - 1, :, :])] + [lx]
    uy = [0] + [y for y in range(1, ly) if not np.array_equal(g[:, y, :], g[:, y - 1, :])] + [ly]
    uz = [0] + [z for z in range(1, lz) if not np.array_equal(g[:, :, z], g[:, :, z - 1])] + [lz]
    return ux, uy, uz


@lru_cache(maxsize=4096)
def min_1d_5smooth_splits(length: int, stride: int, align_step: int = 4) -> tuple[int, float, tuple[int, ...]]:
    """Minimum number of aligned 5-smooth pieces (and min radix-weighted length) summing to `length`."""
    if length % stride != 0:
        return (999, 1e18, ())
    n_tot = length // stride
    if n_tot < 4:
        return (999, 1e18, ())
    if n_tot in SMOOTH_PEN:
        return (1, float(n_tot) * (1.0 + SMOOTH_PEN[n_tot]), (length,))

    step_cells = max(1, align_step // np.gcd(stride, align_step))
    valid_cells = [n for n in SMOOTH_LIST if n < n_tot and n % step_cells == 0]

    # BFS / DP for fewest pieces, tie-breaking on lowest radix-weighted cell count and balance
    best_cnt = 999
    best_score = 1e18
    best_parts: tuple[int, ...] = ()

    # Try 2 pieces first (covers almost all practical spans <= 256!)
    for n1 in valid_cells:
        n2 = n_tot - n1
        if n2 < n1:
            break
        if n2 in SMOOTH_PEN and n2 % step_cells == 0:
            sc = n1 * (1.0 + SMOOTH_PEN[n1]) + n2 * (1.0 + SMOOTH_PEN[n2]) + 0.01 * abs(n2 - n1)
            if 2 < best_cnt or (2 == best_cnt and sc < best_score):
                best_cnt = 2
                best_score = sc
                best_parts = (n1 * stride, n2 * stride)
    if best_cnt == 2:
        return (best_cnt, best_score, best_parts)

    # General 1D DP for >= 3 pieces
    dp: list[tuple[int, float, tuple[int, ...]]] = [(999, 1e18, ())] * (n_tot + 1)
    dp[0] = (0, 0.0, ())
    for cur in range(4, n_tot + 1):
        b_c, b_s, b_p = 999, 1e18, ()
        for v in valid_cells:
            if v > cur:
                break
            pc, ps, pp = dp[cur - v]
            if pc >= 999:
                continue
            nc = pc + 1
            ns = ps + v * (1.0 + SMOOTH_PEN[v])
            if nc < b_c or (nc == b_c and ns < b_s):
                b_c, b_s, b_p = nc, ns, pp + (v * stride,)
        dp[cur] = (b_c, b_s, b_p)
    return dp[n_tot]


def decompose_stride_region_guillotine(
    mask: np.ndarray,
    ux: list[int],
    uy: list[int],
    uz: list[int],
    stride: int,
) -> list[tuple[int, int, int, int, int, int]]:
    """Exact memoized 3D Guillotine DP decomposing a non-convex compressed mask of constant `stride`
    into axis-aligned macro-boxes minimizing (required 5-smooth mesh count * 400 + radix-weighted cells).
    """
    nx_c, ny_c, nz_c = mask.shape

    def box_macro_cost(ix0: int, ix1: int, iy0: int, iy1: int, iz0: int, iz1: int) -> float:
        lx = ux[ix1] - ux[ix0]
        ly = uy[iy1] - uy[iy0]
        lz = uz[iz1] - uz[iz0]
        align = 4 if stride >= 2 else 2
        cx, sx, _ = min_1d_5smooth_splits(lx, stride, align)
        cy, sy, _ = min_1d_5smooth_splits(ly, stride, align)
        cz, sz, _ = min_1d_5smooth_splits(lz, stride, align)
        if cx >= 999 or cy >= 999 or cz >= 999:
            # Allow unaligned odd-cell fallback if stride == 1 or stride == 2
            cx, sx, _ = min_1d_5smooth_splits(lx, stride, stride)
            cy, sy, _ = min_1d_5smooth_splits(ly, stride, stride)
            cz, sz, _ = min_1d_5smooth_splits(lz, stride, stride)
            if cx >= 999 or cy >= 999 or cz >= 999:
                return 1e15
        n_pieces = cx * cy * cz
        approx_cells = (lx // stride) * (ly // stride) * (lz // stride)
        pen_approx = (sx / (lx // stride)) + (sy / (ly // stride)) + (sz / (lz // stride)) - 2.0
        # Weight each inevitable mesh split by 400.0 + approximate internal halo penalty
        return 400.0 * n_pieces + 0.15 * approx_cells * pen_approx

    @lru_cache(maxsize=None)
    def dp(
        ix0: int, ix1: int, iy0: int, iy1: int, iz0: int, iz1: int
    ) -> tuple[float, tuple[Any, ...] | None]:
        sub = mask[ix0:ix1, iy0:iy1, iz0:iz1]
        if not np.any(sub):
            return 0.0, ("EMPTY",)
        if np.all(sub):
            return box_macro_cost(ix0, ix1, iy0, iy1, iz0, iz1), ("LEAF",)

        # Trim empty outer layers first without branching
        ax = np.any(sub, axis=(1, 2))
        ay = np.any(sub, axis=(0, 2))
        az = np.any(sub, axis=(0, 1))
        tx0 = ix0 + int(np.argmax(ax))
        tx1 = ix1 - int(np.argmax(ax[::-1]))
        ty0 = iy0 + int(np.argmax(ay))
        ty1 = iy1 - int(np.argmax(ay[::-1]))
        tz0 = iz0 + int(np.argmax(az))
        tz1 = iz1 - int(np.argmax(az[::-1]))
        if (tx0, tx1, ty0, ty1, tz0, tz1) != (ix0, ix1, iy0, iy1, iz0, iz1):
            return dp(tx0, tx1, ty0, ty1, tz0, tz1)

        best_c = 1e18
        best_op: tuple[Any, ...] | None = None

        for xc in range(ix0 + 1, ix1):
            c1, _ = dp(ix0, xc, iy0, iy1, iz0, iz1)
            if c1 >= best_c:
                continue
            c2, _ = dp(xc, ix1, iy0, iy1, iz0, iz1)
            if c1 + c2 < best_c:
                best_c = c1 + c2
                best_op = ("X", xc)

        for yc in range(iy0 + 1, iy1):
            c1, _ = dp(ix0, ix1, iy0, yc, iz0, iz1)
            if c1 >= best_c:
                continue
            c2, _ = dp(ix0, ix1, yc, iy1, iz0, iz1)
            if c1 + c2 < best_c:
                best_c = c1 + c2
                best_op = ("Y", yc)

        for zc in range(iz0 + 1, iz1):
            c1, _ = dp(ix0, ix1, iy0, iy1, iz0, zc)
            if c1 >= best_c:
                continue
            c2, _ = dp(ix0, ix1, iy0, iy1, zc, iz1)
            if c1 + c2 < best_c:
                best_c = c1 + c2
                best_op = ("Z", zc)

        return best_c, best_op

    def reconstruct(
        ix0: int, ix1: int, iy0: int, iy1: int, iz0: int, iz1: int
    ) -> list[tuple[int, int, int, int, int, int]]:
        _c, op = dp(ix0, ix1, iy0, iy1, iz0, iz1)
        if op is None or op[0] == "EMPTY":
            return []
        if op[0] == "LEAF":
            sub = mask[ix0:ix1, iy0:iy1, iz0:iz1]
            if not np.all(sub):
                ax = np.any(sub, axis=(1, 2))
                ay = np.any(sub, axis=(0, 2))
                az = np.any(sub, axis=(0, 1))
                return reconstruct(
                    ix0 + int(np.argmax(ax)),
                    ix1 - int(np.argmax(ax[::-1])),
                    iy0 + int(np.argmax(ay)),
                    iy1 - int(np.argmax(ay[::-1])),
                    iz0 + int(np.argmax(az)),
                    iz1 - int(np.argmax(az[::-1])),
                )
            return [(ux[ix0], ux[ix1], uy[iy0], uy[iy1], uz[iz0], uz[iz1])]
        axis, cut = op[0], int(op[1])
        if axis == "X":
            return reconstruct(ix0, cut, iy0, iy1, iz0, iz1) + reconstruct(cut, ix1, iy0, iy1, iz0, iz1)
        if axis == "Y":
            return reconstruct(ix0, ix1, iy0, cut, iz0, iz1) + reconstruct(ix0, ix1, cut, iy1, iz0, iz1)
        return reconstruct(ix0, ix1, iy0, iy1, iz0, cut) + reconstruct(ix0, ix1, iy0, iy1, cut, iz1)

    return reconstruct(0, nx_c, 0, ny_c, 0, nz_c)


def extract_macro_boxes(g: np.ndarray) -> list[dict[str, Any]]:
    """Extract conformal macro-boxes (xb, stride) from prepared grid `g` via 3D Guillotine DP."""
    return extract_macro_portfolios(g)[0][1]


def pad_macros_into_void(g_base: np.ndarray, macros: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pad any non-5-smooth coarse/medium macro-box dimension into pure `g_base == 0` void
    to reach a low-radix-penalty 5-smooth multiple of 4 without splitting the box.
    """
    lx, ly, lz = g_base.shape
    occ = (g_base > 0).copy()
    out: list[dict[str, Any]] = []
    for mb in macros:
        s = int(mb["stride"])
        xb = list(mb["xb"])
        if s >= 2:
            for ax, dom_lim in enumerate((lx, ly, lz)):
                a0, a1 = xb[2 * ax], xb[2 * ax + 1]
                span = a1 - a0
                if (span // s) in SMOOTH_PEN:
                    continue
                other1 = (xb[2 * ((ax + 1) % 3) + 1] - xb[2 * ((ax + 1) % 3)]) // s
                other2 = (xb[2 * ((ax + 2) % 3) + 1] - xb[2 * ((ax + 2) % 3)]) // s
                best: tuple[float, int, int] | None = None
                for nc in SMOOTH_LIST:
                    ns = nc * s
                    if ns <= span:
                        continue
                    if ns > span + 4 * s:
                        break
                    if ns % 4 != 0:
                        continue
                    extra_c = ((ns - span) // s) * other1 * other2
                    if extra_c > 1200:
                        continue
                    tw = float(nc * other1 * other2) * (1.0 + SMOOTH_PEN[nc])
                    pad_half = (ns - span) // 2
                    for na0, na1 in (
                        (a0, a0 + ns),
                        (a1 - ns, a1),
                        (a0 - pad_half, a1 + (ns - span) - pad_half),
                    ):
                        if na0 < 0 or na1 > dom_lim or na0 % 4 != 0 or na1 % 4 != 0:
                            continue
                        ok_void = True
                        if na0 < a0:
                            sl = [slice(xb[0], xb[1]), slice(xb[2], xb[3]), slice(xb[4], xb[5])]
                            sl[ax] = slice(na0, a0)
                            if np.any(occ[tuple(sl)]):
                                ok_void = False
                        if ok_void and na1 > a1:
                            sl = [slice(xb[0], xb[1]), slice(xb[2], xb[3]), slice(xb[4], xb[5])]
                            sl[ax] = slice(a1, na1)
                            if np.any(occ[tuple(sl)]):
                                ok_void = False
                        if ok_void and (best is None or tw < best[0]):
                            best = (tw, na0, na1)
                if best is not None:
                    _, na0, na1 = best
                    sl = [slice(xb[0], xb[1]), slice(xb[2], xb[3]), slice(xb[4], xb[5])]
                    sl[ax] = slice(na0, na1)
                    occ[tuple(sl)] = True
                    xb[2 * ax], xb[2 * ax + 1] = na0, na1
        out.append({"xb": xb, "stride": s})
    return out


def extract_macro_portfolios(g: np.ndarray) -> list[tuple[str, list[dict[str, Any]]]]:
    """Extract distinct conformal macro-box portfolios: 3D Guillotine DP + axis-priority cuts
    (`X-Y-Z`, `Y-X-Z`, `Z-Y-X`) plus void-padded siblings when non-5-smooth outer faces border void.
    """
    ux, uy, uz = _critical_planes(g)
    nx_c, ny_c, nz_c = len(ux) - 1, len(uy) - 1, len(uz) - 1
    comp = np.zeros((nx_c, ny_c, nz_c), dtype=np.uint8)
    for ix in range(nx_c):
        for iy in range(ny_c):
            for iz in range(nz_c):
                comp[ix, iy, iz] = g[ux[ix], uy[iy], uz[iz]]

    def axis_priority_decomp(
        mask: np.ndarray,
        prio: tuple[str, str, str],
        stride: int,
    ) -> list[tuple[int, int, int, int, int, int]]:
        def rec(ix0: int, ix1: int, iy0: int, iy1: int, iz0: int, iz1: int) -> list[tuple[int, int, int, int, int, int]]:
            sub = mask[ix0:ix1, iy0:iy1, iz0:iz1]
            if not np.any(sub):
                return []
            if np.all(sub):
                return [(ux[ix0], ux[ix1], uy[iy0], uy[iy1], uz[iz0], uz[iz1])]
            ax_m = np.any(sub, axis=(1, 2))
            ay_m = np.any(sub, axis=(0, 2))
            az_m = np.any(sub, axis=(0, 1))
            tx0, tx1 = ix0 + int(np.argmax(ax_m)), ix1 - int(np.argmax(ax_m[::-1]))
            ty0, ty1 = iy0 + int(np.argmax(ay_m)), iy1 - int(np.argmax(ay_m[::-1]))
            tz0, tz1 = iz0 + int(np.argmax(az_m)), iz1 - int(np.argmax(az_m[::-1]))
            if (tx0, tx1, ty0, ty1, tz0, tz1) != (ix0, ix1, iy0, iy1, iz0, iz1):
                return rec(tx0, tx1, ty0, ty1, tz0, tz1)
            for ax_name in prio:
                if ax_name == "X":
                    for c in range(ix0 + 1, ix1):
                        if not np.array_equal(mask[c - 1, iy0:iy1, iz0:iz1], mask[c, iy0:iy1, iz0:iz1]):
                            return rec(ix0, c, iy0, iy1, iz0, iz1) + rec(c, ix1, iy0, iy1, iz0, iz1)
                elif ax_name == "Y":
                    for c in range(iy0 + 1, iy1):
                        if not np.array_equal(mask[ix0:ix1, c - 1, iz0:iz1], mask[ix0:ix1, c, iz0:iz1]):
                            return rec(ix0, ix1, iy0, c, iz0, iz1) + rec(ix0, ix1, c, iy1, iz0, iz1)
                else:
                    for c in range(iz0 + 1, iz1):
                        if not np.array_equal(mask[ix0:ix1, iy0:iy1, c - 1], mask[ix0:ix1, iy0:iy1, c]):
                            return rec(ix0, ix1, iy0, iy1, iz0, c) + rec(ix0, ix1, iy0, iy1, c, iz1)
            return decompose_stride_region_guillotine(
                sub,
                ux[ix0 : ix1 + 1],
                uy[iy0 : iy1 + 1],
                uz[iz0 : iz1 + 1],
                stride,
            )

        return rec(0, nx_c, 0, ny_c, 0, nz_c)

    portfolios: list[tuple[str, list[dict[str, Any]]]] = []
    seen: set[tuple[tuple[tuple[int, ...], int], ...]] = set()
    modes: tuple[Any, ...] = ("dp", ("X", "Y", "Z"), ("Y", "X", "Z"), ("Z", "Y", "X"))
    for mode in modes:
        mbs: list[dict[str, Any]] = []
        for s in (1, 2, 4):
            mask_s = comp == s
            if not np.any(mask_s):
                continue
            if mode == "dp":
                boxes_s = decompose_stride_region_guillotine(mask_s, ux, uy, uz, s)
            else:
                boxes_s = axis_priority_decomp(mask_s, mode, s)
            for xb in boxes_s:
                mbs.append({"xb": list(xb), "stride": s})
        m_tag = mode if isinstance(mode, str) else "".join(mode)
        for p_suffix, cand_mbs in (("", mbs), ("_vpad", pad_macros_into_void(g, mbs))):
            sig = tuple(sorted((tuple(m["xb"]), int(m["stride"])) for m in cand_mbs))
            if sig not in seen:
                seen.add(sig)
                portfolios.append((f"{m_tag}{p_suffix}", cand_mbs))
    return portfolios


def generate_grid_variants(req: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Generate baseline prepared grid plus 5-smooth void-padding & fine-boundary variants.

    Explores:
      1. Exact void-carved grid (`exact`).
      2. Coarse void-padding (`void_pad`): if a macro-box of stride s in {2, 4} has a non-5-smooth
         dimension whose outward extension into `req == 0` void reaches the next 5-smooth multiple
         of 4 with modest extra cells (saving >= 1 mesh split = 400 step_cost), pad into void!
      3. Fine-boundary inward snapping (`fine_snap`): if a stride-2 box abutting a stride-1 box
         has a non-5-smooth span (e.g. 56 = 2 * 28), test shifting the stride-1/stride-2 interface
         by 2, 6, or 8 units into the stride-2 zone (e.g. 56 -> 54, 50, 48) so the stride-2 wing
         becomes a single 5-smooth mesh!
    """
    g0 = prepare_conformal_grid(req)
    variants: list[tuple[str, np.ndarray]] = [("exact", g0)]
    lx, ly, lz = g0.shape

    # Variant A: Coarse / medium void padding on non-5-smooth macro-boxes
    macros = extract_macro_boxes(g0)
    g_pad = g0.copy()
    padded_any = False
    for mb in macros:
        s = int(mb["stride"])
        if s < 2:
            continue
        xb = list(mb["xb"])
        for ax, dom_lim in enumerate((lx, ly, lz)):
            a0, a1 = xb[2 * ax], xb[2 * ax + 1]
            span = a1 - a0
            if (span // s) in SMOOTH_PEN:
                continue
            # Try extending a1 upward (or a0 downward) into pure void (g_pad == 0), picking the
            # lowest-work 5-smooth multiple of 4 within +4*s (e.g. 56 -> 64 = 4*16 over 60 = 4*15!)
            best_pad: tuple[float, slice, slice, slice, int, int] | None = None
            other1 = (xb[2 * ((ax + 1) % 3) + 1] - xb[2 * ((ax + 1) % 3)]) // s
            other2 = (xb[2 * ((ax + 2) % 3) + 1] - xb[2 * ((ax + 2) % 3)]) // s
            for n_cand in SMOOTH_LIST:
                new_span = n_cand * s
                if new_span <= span:
                    continue
                if new_span > span + 4 * s:
                    break
                if new_span % 4 != 0:
                    continue
                extra_cells = ((new_span - span) // s) * other1 * other2
                if extra_cells > 800:
                    continue
                tot_w = float(n_cand * other1 * other2) * (1.0 + SMOOTH_PEN[n_cand])
                if a0 + new_span <= dom_lim:
                    ext_xb = list(xb)
                    ext_xb[2 * ax] = a1
                    ext_xb[2 * ax + 1] = a0 + new_span
                    sl = (slice(ext_xb[0], ext_xb[1]), slice(ext_xb[2], ext_xb[3]), slice(ext_xb[4], ext_xb[5]))
                    if np.all(g_pad[sl] == 0):
                        if best_pad is None or tot_w < best_pad[0]:
                            best_pad = (tot_w, sl[0], sl[1], sl[2], a0, a0 + new_span)
                if a1 - new_span >= 0:
                    ext_xb = list(xb)
                    ext_xb[2 * ax] = a1 - new_span
                    ext_xb[2 * ax + 1] = a0
                    sl = (slice(ext_xb[0], ext_xb[1]), slice(ext_xb[2], ext_xb[3]), slice(ext_xb[4], ext_xb[5]))
                    if np.all(g_pad[sl] == 0):
                        if best_pad is None or tot_w < best_pad[0]:
                            best_pad = (tot_w, sl[0], sl[1], sl[2], a1 - new_span, a1)
            if best_pad is not None:
                _, s0, s1, s2, na0, na1 = best_pad
                g_pad[(s0, s1, s2)] = s
                xb[2 * ax] = na0
                xb[2 * ax + 1] = na1
                padded_any = True
    if padded_any:
        variants.append(("void_pad", g_pad))

    # Variant B: Stride-2 -> Stride-1 interface shift when stride-2 wing is non-5-smooth
    fire_macros = [m for m in macros if m["stride"] == 1]
    s2_macros = [m for m in macros if m["stride"] == 2]
    if len(fire_macros) == 1:
        fxb = list(fire_macros[0]["xb"])
        for ax in range(3):
            # Check if both sides (or one side) along `ax` have abutting non-5-smooth stride-2 boxes
            left_s2 = [
                m for m in s2_macros
                if m["xb"][2 * ax + 1] == fxb[2 * ax]
                and ((m["xb"][2 * ax + 1] - m["xb"][2 * ax]) // 2) not in SMOOTH_PEN
            ]
            right_s2 = [
                m for m in s2_macros
                if m["xb"][2 * ax] == fxb[2 * ax + 1]
                and ((m["xb"][2 * ax + 1] - m["xb"][2 * ax]) // 2) not in SMOOTH_PEN
            ]
            if left_s2 and right_s2:
                m_l, m_r = left_s2[0], right_s2[0]
                span_l = m_l["xb"][2 * ax + 1] - m_l["xb"][2 * ax]
                span_r = m_r["xb"][2 * ax + 1] - m_r["xb"][2 * ax]
                for delta in (2, 6, 8):
                    if ((span_l - delta) // 2) in SMOOTH_PEN and ((span_r - delta) // 2) in SMOOTH_PEN:
                        g_snap = (g_pad if padded_any else g0).copy()
                        sl_l = [slice(fxb[0], fxb[1]), slice(fxb[2], fxb[3]), slice(fxb[4], fxb[5])]
                        sl_l[ax] = slice(fxb[2 * ax] - delta, fxb[2 * ax])
                        sl_r = [slice(fxb[0], fxb[1]), slice(fxb[2], fxb[3]), slice(fxb[4], fxb[5])]
                        sl_r[ax] = slice(fxb[2 * ax + 1], fxb[2 * ax + 1] + delta)
                        if np.all(g_snap[tuple(sl_l)] == 2) and np.all(g_snap[tuple(sl_r)] == 2):
                            g_snap[tuple(sl_l)] = 1
                            g_snap[tuple(sl_r)] = 1
                            variants.append((f"fine_snap_ax{ax}_d{delta}", g_snap))

    return variants


_MACRO_CURVE_CACHE: dict[tuple[Any, ...], list[tuple[int, float, float, list[dict[str, Any]]]]] = {}


def split_macro_box_curve(
    box: dict[str, Any],
    k_values: list[int],
    other_macros: list[dict[str, Any]],
) -> list[tuple[int, float, float, list[dict[str, Any]]]]:
    """Split a single macro-box of constant `stride` across all requested `k_values` in ONE
    shared memoized 3D Guillotine DP pass minimizing max single-mesh (cell + 6*halo) work.
    """
    bx0, bx1, by0, by1, bz0, bz1 = (int(v) for v in box["xb"])
    s = int(box["stride"])

    face_contacts: dict[tuple[int, int], list[tuple[int, int, int, int, int, int, int, int, int, int]]] = {
        (ax, side): [] for ax in range(3) for side in (0, 1)
    }
    axes_map = [(0, (1, 2)), (1, (0, 2)), (2, (0, 1))]
    b_tup = (bx0, bx1, by0, by1, bz0, bz1)

    for om in other_macros:
        oxb = tuple(int(v) for v in om["xb"])
        if oxb == b_tup and int(om["stride"]) == s:
            continue
        os = int(om["stride"])
        for norm_ax, (t1, t2) in axes_map:
            for side, match in (
                (0, b_tup[2 * norm_ax] == oxb[2 * norm_ax + 1]),
                (1, b_tup[2 * norm_ax + 1] == oxb[2 * norm_ax]),
            ):
                if not match:
                    continue
                u0, u1 = max(b_tup[2 * t1], oxb[2 * t1]), min(b_tup[2 * t1 + 1], oxb[2 * t1 + 1])
                v0, v1 = max(b_tup[2 * t2], oxb[2 * t2]), min(b_tup[2 * t2 + 1], oxb[2 * t2 + 1])
                if u1 > u0 and v1 > v0:
                    ms = min(s, os)
                    face_contacts[(norm_ax, side)].append(
                        (u0, u1, v0, v1, ms, ms, os, os, oxb[2 * t1], oxb[2 * t2])
                    )

    cache_key = (
        b_tup,
        s,
        tuple(k_values),
        tuple(
            (k_fc, tuple(sorted(v_fc)))
            for k_fc, v_fc in sorted(face_contacts.items())
        ),
    )
    if cache_key in _MACRO_CURVE_CACHE:
        return _MACRO_CURVE_CACHE[cache_key]

    nx_box = (bx1 - bx0) // s
    ny_box = (by1 - by0) // s
    nz_box = (bz1 - bz0) // s
    n_cells_box = nx_box * ny_box * nz_box

    # Adaptive grid step keeps 3D DP fast (< 2s/building) while preserving exact step-2/step-4 cuts:
    # - s == 4: step 4 (every cell boundary of stride 4!)
    # - s == 2: step 4 (every even cell boundary of stride 2, universally aligned with stride 4, including 60+60=120!)
    # - s == 1: step 2 when max_dim <= 54 and n_cells <= 26000 (exact on 24x24x40, 48x20x24, 52x20x24), step 4 on larger cubes (32x32x48)
    if s >= 2:
        primary_step = 4
    else:
        primary_step = 2 if (n_cells_box <= 26000 and max(nx_box, ny_box, nz_box) <= 54) else 4

    @lru_cache(maxsize=None)
    def leaf_cost(x0: int, x1: int, y0: int, y1: int, z0: int, z1: int) -> float:
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        if dx % s != 0 or dy % s != 0 or dz % s != 0:
            return 1e18
        nx, ny, nz = dx // s, dy // s, dz // s
        if nx not in SMOOTH_PEN or ny not in SMOOTH_PEN or nz not in SMOOTH_PEN:
            return 1e18

        sub_b = (x0, x1, y0, y1, z0, z1)
        halo_cells = 0

        for norm_ax, (t1, t2) in axes_map:
            tu0, tu1 = sub_b[2 * t1], sub_b[2 * t1 + 1]
            tv0, tv1 = sub_b[2 * t2], sub_b[2 * t2 + 1]
            if sub_b[2 * norm_ax] > b_tup[2 * norm_ax]:
                halo_cells += ((tu1 - tu0) // s) * ((tv1 - tv0) // s)
            else:
                for cu0, cu1, cv0, cv1, msu, msv, osu, osv, ru0, rv0 in face_contacts[(norm_ax, 0)]:
                    ou0, ou1 = max(tu0, cu0), min(tu1, cu1)
                    ov0, ov1 = max(tv0, cv0), min(tv1, cv1)
                    if ou1 > ou0 and ov1 > ov0:
                        if (ou0 - ru0) % osu != 0 or (ou1 - ru0) % osu != 0:
                            return 1e18
                        if (ov0 - rv0) % osv != 0 or (ov1 - rv0) % osv != 0:
                            return 1e18
                        halo_cells += ((ou1 - ou0) // msu) * ((ov1 - ov0) // msv)
            if sub_b[2 * norm_ax + 1] < b_tup[2 * norm_ax + 1]:
                halo_cells += ((tu1 - tu0) // s) * ((tv1 - tv0) // s)
            else:
                for cu0, cu1, cv0, cv1, msu, msv, osu, osv, ru0, rv0 in face_contacts[(norm_ax, 1)]:
                    ou0, ou1 = max(tu0, cu0), min(tu1, cu1)
                    ov0, ov1 = max(tv0, cv0), min(tv1, cv1)
                    if ou1 > ou0 and ov1 > ov0:
                        if (ou0 - ru0) % osu != 0 or (ou1 - ru0) % osu != 0:
                            return 1e18
                        if (ov0 - rv0) % osv != 0 or (ov1 - rv0) % osv != 0:
                            return 1e18
                        halo_cells += ((ou1 - ou0) // msu) * ((ov1 - ov0) // msv)

        cw = float(nx * ny * nz) * (1.0 + SMOOTH_PEN[nx] + SMOOTH_PEN[ny] + SMOOTH_PEN[nz])
        return cw + 6.0 * float(halo_cells)

    min_box_vol = 64 * (s ** 3)

    def solve_for_step(step: int, ks: list[int]) -> dict[int, tuple[float, list[dict[str, Any]]]]:
        @lru_cache(maxsize=None)
        def dp(x0: int, x1: int, y0: int, y1: int, z0: int, z1: int, k: int) -> tuple[float, tuple[str, int, int] | None]:
            if k == 1:
                return leaf_cost(x0, x1, y0, y1, z0, z1), None
            if (x1 - x0) * (y1 - y0) * (z1 - z0) < k * min_box_vol:
                return 1e18, None
            bw = 1e18
            bc: tuple[str, int, int] | None = None
            min_w = 4 * s

            start_x = x0 + min_w
            if (start_x - bx0) % step != 0:
                start_x += step - ((start_x - bx0) % step)
            for xc in range(start_x, x1 - min_w + 1, step):
                for k1 in range(1, k):
                    w1, _ = dp(x0, xc, y0, y1, z0, z1, k1)
                    if w1 >= bw:
                        continue
                    w2, _ = dp(xc, x1, y0, y1, z0, z1, k - k1)
                    mx = w1 if w1 > w2 else w2
                    if mx < bw:
                        bw = mx
                        bc = ("X", xc, k1)

            start_y = y0 + min_w
            if (start_y - by0) % step != 0:
                start_y += step - ((start_y - by0) % step)
            for yc in range(start_y, y1 - min_w + 1, step):
                for k1 in range(1, k):
                    w1, _ = dp(x0, x1, y0, yc, z0, z1, k1)
                    if w1 >= bw:
                        continue
                    w2, _ = dp(x0, x1, yc, y1, z0, z1, k - k1)
                    mx = w1 if w1 > w2 else w2
                    if mx < bw:
                        bw = mx
                        bc = ("Y", yc, k1)

            start_z = z0 + min_w
            if (start_z - bz0) % step != 0:
                start_z += step - ((start_z - bz0) % step)
            for zc in range(start_z, z1 - min_w + 1, step):
                for k1 in range(1, k):
                    w1, _ = dp(x0, x1, y0, y1, z0, zc, k1)
                    if w1 >= bw:
                        continue
                    w2, _ = dp(x0, x1, y0, y1, zc, z1, k - k1)
                    mx = w1 if w1 > w2 else w2
                    if mx < bw:
                        bw = mx
                        bc = ("Z", zc, k1)

            return bw, bc

        def rec(x0: int, x1: int, y0: int, y1: int, z0: int, z1: int, k: int) -> list[dict[str, Any]]:
            _w, cut = dp(x0, x1, y0, y1, z0, z1, k)
            if k == 1 or cut is None:
                return [{"xb": [x0, x1, y0, y1, z0, z1], "ijk": [(x1 - x0) // s, (y1 - y0) // s, (z1 - z0) // s]}]
            ax, c, k1 = cut
            if ax == "X":
                return rec(x0, c, y0, y1, z0, z1, k1) + rec(c, x1, y0, y1, z0, z1, k - k1)
            if ax == "Y":
                return rec(x0, x1, y0, c, z0, z1, k1) + rec(x0, x1, c, y1, z0, z1, k - k1)
            return rec(x0, x1, y0, y1, z0, c, k1) + rec(x0, x1, y0, y1, c, z1, k - k1)

        found: dict[int, list[tuple[float, float, list[dict[str, Any]]]]] = {}
        for k in ks:
            wk, _ = dp(bx0, bx1, by0, by1, bz0, bz1, k)
            if wk < 1e17:
                ms_list = rec(bx0, bx1, by0, by1, bz0, bz1, k)
                sum_wk = sum(
                    leaf_cost(m["xb"][0], m["xb"][1], m["xb"][2], m["xb"][3], m["xb"][4], m["xb"][5])
                    for m in ms_list
                )
                found.setdefault(k, []).append((wk, sum_wk, ms_list))

        # For k in {2, 3}, also harvest asymmetric (e.g. 67/33 and 75/25) 1-cut / 2-cut splits
        # so smaller pieces can co-reside two-per-rank when M > n_ranks!
        min_w = 4 * s
        if 2 in ks:
            asym2: list[tuple[float, float, float, list[dict[str, Any]]]] = []
            for ax_idx, (a0, a1) in enumerate(((bx0, bx1), (by0, by1), (bz0, bz1))):
                st = a0 + min_w
                if (st - a0) % step != 0:
                    st += step - ((st - a0) % step)
                for c in range(st, a1 - min_w + 1, step):
                    c1_b = [bx0, bx1, by0, by1, bz0, bz1]
                    c2_b = [bx0, bx1, by0, by1, bz0, bz1]
                    c1_b[2 * ax_idx + 1] = c
                    c2_b[2 * ax_idx] = c
                    w1 = leaf_cost(*c1_b)
                    if w1 >= 1e17:
                        continue
                    w2 = leaf_cost(*c2_b)
                    if w2 >= 1e17:
                        continue
                    hi_w, lo_w = (w1, w2) if w1 >= w2 else (w2, w1)
                    m1 = {"xb": c1_b, "ijk": [(c1_b[1] - c1_b[0]) // s, (c1_b[3] - c1_b[2]) // s, (c1_b[5] - c1_b[4]) // s]}
                    m2 = {"xb": c2_b, "ijk": [(c2_b[1] - c2_b[0]) // s, (c2_b[3] - c2_b[2]) // s, (c2_b[5] - c2_b[4]) // s]}
                    asym2.append((hi_w, lo_w, w1 + w2, [m1, m2]))
            if asym2:
                for ratio in (1.45, 1.8, 2.5):
                    best_a = min(asym2, key=lambda t: max(t[0], ratio * t[1]))
                    found.setdefault(2, []).append((best_a[0], best_a[2], best_a[3]))
        if 3 in ks:
            asym3: list[tuple[float, float, float, list[dict[str, Any]]]] = []
            for ax_idx, (a0, a1) in enumerate(((bx0, bx1), (by0, by1), (bz0, bz1))):
                st = a0 + min_w
                if (st - a0) % step != 0:
                    st += step - ((st - a0) % step)
                for c in range(st, a1 - min_w + 1, step):
                    c1_b = [bx0, bx1, by0, by1, bz0, bz1]
                    c2_b = [bx0, bx1, by0, by1, bz0, bz1]
                    c1_b[2 * ax_idx + 1] = c
                    c2_b[2 * ax_idx] = c
                    w1 = leaf_cost(*c1_b)
                    w2, _ = dp(c2_b[0], c2_b[1], c2_b[2], c2_b[3], c2_b[4], c2_b[5], 2)
                    if w1 < 1e17 and w2 < 1e17:
                        m1 = [{"xb": c1_b, "ijk": [(c1_b[1] - c1_b[0]) // s, (c1_b[3] - c1_b[2]) // s, (c1_b[5] - c1_b[4]) // s]}]
                        m2_list = rec(c2_b[0], c2_b[1], c2_b[2], c2_b[3], c2_b[4], c2_b[5], 2)
                        ws = [w1] + [leaf_cost(*m["xb"]) for m in m2_list]
                        asym3.append((max(ws), min(ws), sum(ws), m1 + m2_list))
            if asym3:
                for ratio in (1.45, 1.8, 2.3):
                    best_a3 = min(asym3, key=lambda t: max(t[0], ratio * t[1]))
                    found.setdefault(3, []).append((best_a3[0], best_a3[2], best_a3[3]))

        return found

    res_map = solve_for_step(primary_step, k_values)
    missing = [k for k in k_values if k not in res_map]
    if missing and primary_step > 4 and s >= 2:
        res_map.update(solve_for_step(4, missing))
        missing = [k for k in k_values if k not in res_map]
    if missing and primary_step > s:
        res_map.update(solve_for_step(2 if s == 1 else s, missing))

    out_opts: list[tuple[int, float, float, list[dict[str, Any]]]] = []
    seen_box_sets: set[tuple[tuple[int, ...], ...]] = set()
    for k in k_values:
        for wk, swk, msl in res_map.get(k, []):
            sig = tuple(sorted(tuple(m["xb"]) for m in msl))
            if sig not in seen_box_sets:
                seen_box_sets.add(sig)
                out_opts.append((k, wk, swk, msl))
    _MACRO_CURVE_CACHE[cache_key] = out_opts
    return out_opts


def build_macro_split_curves(
    macros: list[dict[str, Any]],
    max_total_meshes: int,
    n_ranks: int = 16,
) -> list[list[tuple[int, float, float, list[dict[str, Any]]]]] | None:
    """Precompute `(k, max_work, sum_work, sub_meshes)` curves ONCE per macro-box,
    sizing `k_hi` from each macro-box's ACTUAL halo-inclusive base work (so stride-2 boxes
    touching a stride-1 fire core are properly subdivided!).
    """
    if not macros or max_total_meshes < len(macros):
        return None

    # First evaluate each macro-box at its minimum 5-smooth split count k_min to measure true work
    k_mins: list[int] = []
    base_curves: list[list[tuple[int, float, float, list[dict[str, Any]]]]] = []
    base_works: list[float] = []

    for mb in macros:
        x0, x1, y0, y1, z0, z1 = mb["xb"]
        s = int(mb["stride"])
        align = 4 if s >= 2 else 2
        cx, _, _ = min_1d_5smooth_splits(x1 - x0, s, align)
        cy, _, _ = min_1d_5smooth_splits(y1 - y0, s, align)
        cz, _, _ = min_1d_5smooth_splits(z1 - z0, s, align)
        if cx >= 999 or cy >= 999 or cz >= 999:
            cx, _, _ = min_1d_5smooth_splits(x1 - x0, s, s)
            cy, _, _ = min_1d_5smooth_splits(y1 - y0, s, s)
            cz, _, _ = min_1d_5smooth_splits(z1 - z0, s, s)
        k_min = max(1, cx * cy * cz)
        k_mins.append(k_min)
        c0 = split_macro_box_curve(mb, [k_min], macros)
        if not c0:
            return None
        base_curves.append(c0)
        base_works.append(c0[0][2])  # total work of this macro-box at k_min

    tot_base_work = max(sum(base_works), 1.0)
    target_rank_work = tot_base_work / float(n_ranks)

    per_macro_opts: list[list[tuple[int, float, float, list[dict[str, Any]]]]] = []
    for idx, mb in enumerate(macros):
        k_min = k_mins[idx]
        s = int(mb["stride"])
        w0_max = base_curves[idx][0][1]
        w0_sum = base_works[idx]

        # Any macro-box whose single-piece work exceeds ~0.65 * target_rank_work benefits from splitting
        if w0_max <= 0.65 * target_rank_work:
            k_hi = k_min
        else:
            est_needed = int(np.ceil(w0_sum / max(0.55 * target_rank_work, 2500.0)))
            cap_k = min(max_total_meshes - (len(macros) - 1), n_ranks - 2 if s == 1 else 8)
            k_hi = max(k_min + 1, min(cap_k, est_needed + 2))
            if s == 1:
                k_hi = max(k_hi, min(cap_k, 13))

        if k_hi <= k_min:
            per_macro_opts.append(base_curves[idx])
        else:
            opts = split_macro_box_curve(mb, list(range(k_min, k_hi + 1)), macros)
            per_macro_opts.append(opts if opts else base_curves[idx])

    return per_macro_opts


def allocate_from_curves(
    per_macro_opts: list[list[tuple[int, float, float, list[dict[str, Any]]]]],
    mesh_counts: tuple[int, ...],
    n_ranks: int = 16,
) -> list[tuple[int, list[dict[str, Any]]]]:
    """Maintain a diverse Pareto beam of macro-box split allocations across `mesh_counts`.

    When M > n_ranks, equalizing all M meshes forces at least one rank to hold two full-sized
    meshes (2 * W). Maintaining a beam over both `max_single_w` AND `total_work / n_ranks`
    preserves asymmetric allocations where small coarse meshes co-reside on 2-3 ranks while
    heavy fire-core meshes receive dedicated ranks!
    """
    max_m = max(mesh_counts)
    target_set = set(mesh_counts)

    # Beam per `used` mesh count: list of (max_w, total_w, meshes)
    beam: dict[int, list[tuple[float, float, list[dict[str, Any]]]]] = {
        0: [(0.0, 0.0, [])]
    }
    for opts in per_macro_opts:
        nxt_beam: dict[int, list[tuple[float, float, list[dict[str, Any]]]]] = {}
        for used, states in beam.items():
            for cur_mx, cur_tot, cur_ms in states:
                for k, w_k, sum_wk, ms_k in opts:
                    nu = used + k
                    if nu > max_m:
                        continue
                    n_mx = max(cur_mx, w_k)
                    n_tot = cur_tot + sum_wk
                    nxt_beam.setdefault(nu, []).append((n_mx, n_tot, cur_ms + ms_k))

        # Prune each `nu` bucket to a compact diverse beam of up to 14 states:
        #   - best by max_w
        #   - best by max(max_w, total_w / n_ranks)
        #   - best by total_w (favors keeping small macro-boxes unsplit with lower halo!)
        pruned: dict[int, list[tuple[float, float, list[dict[str, Any]]]]] = {}
        for nu, cand_list in nxt_beam.items():
            if len(cand_list) <= 14:
                pruned[nu] = cand_list
                continue
            picked: list[tuple[float, float, list[dict[str, Any]]]] = []
            seen_sigs: set[tuple[float, float]] = set()
            for key_fn in (
                lambda t: (t[0], t[1]),
                lambda t: (max(t[0], t[1] / n_ranks), t[0]),
                lambda t: (t[1], t[0]),
                lambda t: (max(t[0], t[1] / max(1.0, n_ranks - 1.5)), t[1]),
            ):
                for item in sorted(cand_list, key=key_fn)[:4]:
                    sig = (round(item[0], 2), round(item[1], 2))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        picked.append(item)
            pruned[nu] = picked[:14]
        beam = pruned
        if not beam:
            return []

    results: list[tuple[int, list[dict[str, Any]]]] = []
    for m in mesh_counts:
        if m in target_set and m in beam:
            for _mx, _tot, ms in beam[m]:
                results.append((m, ms))
    return results


def partition_and_balance_building(
    req: np.ndarray,
    n_ranks: int = 16,
    require_all_ranks: bool = False,
    mesh_counts: tuple[int, ...] | None = None,
    milp_time_limit: float = 3.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """End-to-end automated conformal 5-smooth partitioner + 16-rank MILP load balancer."""
    variants = generate_grid_variants(req)

    if mesh_counts is None:
        lo_m = n_ranks if require_all_ranks else max(12, n_ranks - 3)
        hi_m = min(96, n_ranks + 9)
        mesh_counts = tuple(range(lo_m, hi_m + 1))

    max_m = max(mesh_counts)
    screened: list[tuple[float, str, int, list[dict[str, Any]]]] = []
    seen_macro_sets: set[tuple[tuple[tuple[int, ...], int], ...]] = set()
    for v_name, g_var in variants:
        for p_name, macros in extract_macro_portfolios(g_var):
            m_sig = tuple(sorted((tuple(m["xb"]), int(m["stride"])) for m in macros))
            if m_sig in seen_macro_sets:
                continue
            seen_macro_sets.add(m_sig)
            curves = build_macro_split_curves(macros, max_m, n_ranks=n_ranks)
            if curves is None:
                continue
            alloc_list = allocate_from_curves(curves, mesh_counts, n_ranks=n_ranks)
            tag = f"{v_name}:{p_name}" if p_name != "dp" else v_name
            for m_target, cand_meshes in alloc_list:
                try:
                    w_arr, e_list = build_mesh_graph(cand_meshes, check_alignment=True)
                except ValueError:
                    continue
                g_ranks = greedy_lpt_schedule(w_arr, e_list, n_ranks=n_ranks, require_all_ranks=require_all_ranks)
                p_ranks = polish_schedule_local_search(
                    w_arr,
                    e_list,
                    g_ranks,
                    n_ranks=n_ranks,
                    require_all_ranks=require_all_ranks,
                    n_anneal_steps=0,
                )
                p_loads = evaluate_rank_loads(w_arr, e_list, p_ranks, n_ranks=n_ranks)
                polished_cost = float(np.max(p_loads)) + 400.0 * len(cand_meshes)
                screened.append((polished_cost, tag, m_target, cand_meshes))

    if not screened:
        # Fallback: minimum feasible split count on exact variant
        macros = extract_macro_boxes(variants[0][1])
        fallback_meshes: list[dict[str, Any]] = []
        for mb in macros:
            s = int(mb["stride"])
            x0, x1, y0, y1, z0, z1 = mb["xb"]
            cx, _, px = min_1d_5smooth_splits(x1 - x0, s, s)
            cy, _, py = min_1d_5smooth_splits(y1 - y0, s, s)
            cz, _, pz = min_1d_5smooth_splits(z1 - z0, s, s)
            if cx >= 999 or cy >= 999 or cz >= 999:
                raise RuntimeError(f"Cannot split macro-box {mb} into 5-smooth dimensions.")
            cur_x = x0
            for dx in px:
                cur_y = y0
                for dy in py:
                    cur_z = z0
                    for dz in pz:
                        fallback_meshes.append(
                            {"xb": [cur_x, cur_x + dx, cur_y, cur_y + dy, cur_z, cur_z + dz], "ijk": [dx // s, dy // s, dz // s]}
                        )
                        cur_z += dz
                    cur_y += dy
                cur_x += dx
        screened.append((1e9, "fallback", len(fallback_meshes), fallback_meshes))

    screened.sort(key=lambda item: item[0])

    # Stage 2: Evaluate top diverse candidates with exact HiGHS MILP + SA polisher
    best_meshes: list[dict[str, Any]] | None = None
    best_stats: dict[str, Any] | None = None
    best_cost = float("inf")

    def _layout_sig(ms: list[dict[str, Any]]) -> tuple[tuple[int, ...], ...]:
        return tuple(sorted(tuple(int(v) for v in m["xb"]) for m in ms))

    # Keep top 14 unique layouts overall + best per variant to capture co-residence winners
    eval_pool: list[tuple[float, str, int, list[dict[str, Any]]]] = []
    seen_sigs: set[tuple[tuple[int, ...], ...]] = set()
    for item in screened:
        if len(eval_pool) >= 14:
            break
        sig = _layout_sig(item[3])
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            eval_pool.append(item)
    best_per_var: set[str] = set()
    for item in screened:
        if item[1] not in best_per_var:
            best_per_var.add(item[1])
            sig = _layout_sig(item[3])
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                eval_pool.append(item)

    for _est, v_name, _mt, cand_meshes in eval_pool:
        try:
            scheduled, stats = balance_meshes(
                cand_meshes,
                n_ranks=n_ranks,
                require_all_ranks=require_all_ranks,
                milp_time_limit=milp_time_limit,
            )
        except ValueError:
            continue
        if stats["step_cost"] < best_cost:
            best_cost = stats["step_cost"]
            best_meshes = scheduled
            best_stats = {**stats, "variant": v_name}

    if best_meshes is None or best_stats is None:
        raise RuntimeError("No conformal 5-smooth partition passed alignment and MILP scheduling.")

    return best_meshes, best_stats


def main() -> None:
    import argparse
    import json
    import os
    import time
    from eval.verify_fds_meshes import BUILDINGS

    parser = argparse.ArgumentParser(description="Generate conformal 5-smooth 3D FDS mesh partitions.")
    parser.add_argument(
        "--out",
        default="candidates/best_meshes.json",
        help="Output JSON path (default: candidates/best_meshes.json)",
    )
    parser.add_argument("--ranks", type=int, default=16, help="Number of MPI ranks (default: 16)")
    parser.add_argument(
        "--require-all-ranks",
        action="store_true",
        help="Require every MPI rank 0..P-1 to own >= 1 mesh for mpirun -np P FDS execution",
    )
    parser.add_argument("--milp-time", type=float, default=2.5, help="HiGHS MILP time limit per candidate (s)")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    geoms: dict[str, list[dict[str, Any]]] = {}
    for b_name, b_info in BUILDINGS.items():
        t0 = time.time()
        meshes, stats = partition_and_balance_building(
            b_info["req"],
            n_ranks=args.ranks,
            require_all_ranks=args.require_all_ranks,
            milp_time_limit=args.milp_time,
        )
        geoms[b_name] = meshes
        print(
            f"[{b_name}] ({time.time() - t0:.1f}s) n_meshes={stats['n_meshes']} "
            f"cells={stats['total_cells']} step_cost={stats['step_cost']:.1f} variant={stats['variant']}",
            flush=True,
        )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"mpi_ranks": args.ranks, "geometries": geoms}, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
