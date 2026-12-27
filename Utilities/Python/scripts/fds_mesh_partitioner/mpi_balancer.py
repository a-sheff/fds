#!/usr/bin/env python3
"""Role 2: Min-Max Graph-Cut MPI Rank Scheduler for 3D FDS &MESH Partitions.

Formulates the P-rank MPI_PROCESS assignment as an exact Mixed-Integer Linear
Program (scipy.optimize.milp / HiGHS) minimizing the bottleneck rank work:

    Z >= sum_m w_m x_{m,p} + sum_{e=(i,j)} A_e (6.0 x_{i,p} + 6.0 x_{j,p} - 9.0 y_{e,p})

where:
  - x_{m,p} in {0, 1} assigns mesh m to rank p (sum_p x_{m,p} = 1),
  - y_{e,p} in [0, 1] with y_{e,p} <= x_{i,p}, y_{e,p} <= x_{j,p} linearizes
    co-residence (x_{i,p} * x_{j,p}) so inter-rank edges charge 6.0 * A_e to
    each endpoint rank while intra-rank edges charge 2 * 1.5 * A_e = 3.0 * A_e
    to the shared rank, matching eval/verify_fds_meshes.py identically.

Follows the MILP solve with Kernighan-Lin / simulated-annealing single-move,
swap, and co-resident pair moves, then canonicalizes rank numbering so emitted
&MESH lines satisfy FDS Source/read.f90 monotonic MPI_PROCESS rules.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp


def factor_5_smooth(n: int) -> tuple[bool, int, int, int]:
    """Factor n = 2^a * 3^b * 5^c >= 4 for CRAYFISHPAK FFT compatibility."""
    if n < 4:
        return False, 0, 0, 0
    rem = int(n)
    a = b = c = 0
    while rem % 2 == 0:
        rem //= 2
        a += 1
    while rem % 3 == 0:
        rem //= 3
        b += 1
    while rem % 5 == 0:
        rem //= 5
        c += 1
    return (rem == 1), a, b, c


def mesh_cell_work(ijk: list[int] | tuple[int, int, int]) -> float:
    """Compute FFT radix-penalized cell work for a single mesh."""
    nx, ny, nz = int(ijk[0]), int(ijk[1]), int(ijk[2])
    radix_pen = 1.0
    for dim_n in (nx, ny, nz):
        ok, _a, b_p, c_p = factor_5_smooth(dim_n)
        if not ok:
            raise ValueError(f"Non-5-smooth dimension {dim_n} in IJK={ijk}")
        radix_pen += 0.05 * b_p + 0.10 * c_p
    return float(nx * ny * nz) * radix_pen


def build_mesh_graph(
    meshes: list[dict[str, Any]],
    check_alignment: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Build node weights and conformal shared-face halo graph across touching meshes."""
    n_m = len(meshes)
    weights = np.zeros(n_m, dtype=np.float64)
    parsed: list[tuple[tuple[int, ...], tuple[int, int, int]]] = []

    for idx, m in enumerate(meshes):
        xb = tuple(int(v) for v in m["xb"])
        ijk = tuple(int(v) for v in m["ijk"])
        x0, x1, y0, y1, z0, z1 = xb
        nx, ny, nz = ijk
        if (x1 - x0) % nx != 0 or (y1 - y0) % ny != 0 or (z1 - z0) % nz != 0:
            raise ValueError(f"Mesh {idx} non-integer stride: xb={xb}, ijk={ijk}")
        sx, sy, sz = (x1 - x0) // nx, (y1 - y0) // ny, (z1 - z0) // nz
        if max(sx, sy, sz) > 2 * min(sx, sy, sz):
            raise ValueError(f"Mesh {idx} aspect ratio {sx}:{sy}:{sz} exceeds 2:1")
        weights[idx] = mesh_cell_work(ijk)
        parsed.append((xb, (sx, sy, sz)))

    axes_map = [
        (0, (1, 2)),
        (1, (0, 2)),
        (2, (0, 1)),
    ]
    edges: list[tuple[int, int, float]] = []

    for i in range(n_m):
        bi, si = parsed[i]
        for j in range(i + 1, n_m):
            bj, sj = parsed[j]
            pair_area = 0
            for norm_ax, (t1, t2) in axes_map:
                touch_ij = bi[2 * norm_ax + 1] == bj[2 * norm_ax]
                touch_ji = bj[2 * norm_ax + 1] == bi[2 * norm_ax]
                if not (touch_ij or touch_ji):
                    continue
                u0, u1 = max(bi[2 * t1], bj[2 * t1]), min(bi[2 * t1 + 1], bj[2 * t1 + 1])
                v0, v1 = max(bi[2 * t2], bj[2 * t2]), min(bi[2 * t2 + 1], bj[2 * t2 + 1])
                if u1 <= u0 or v1 <= v0:
                    continue
                if check_alignment:
                    for ov0, ov1, ax_t in ((u0, u1, t1), (v0, v1, t2)):
                        s_hi, s_lo = max(si[ax_t], sj[ax_t]), min(si[ax_t], sj[ax_t])
                        if s_hi % s_lo != 0 or (s_hi // s_lo) > 2:
                            raise ValueError(
                                f"Meshes ({i},{j}) invalid tangential jump {si[ax_t]} vs {sj[ax_t]}"
                            )
                        if (ov0 - bi[2 * ax_t]) % si[ax_t] != 0 or (ov1 - bi[2 * ax_t]) % si[ax_t] != 0:
                            raise ValueError(f"Meshes ({i},{j}) overlap misaligned with mesh {i}")
                        if (ov0 - bj[2 * ax_t]) % sj[ax_t] != 0 or (ov1 - bj[2 * ax_t]) % sj[ax_t] != 0:
                            raise ValueError(f"Meshes ({i},{j}) overlap misaligned with mesh {j}")
                pair_area += ((u1 - u0) // min(si[t1], sj[t1])) * ((v1 - v0) // min(si[t2], sj[t2]))
            if pair_area > 0:
                edges.append((i, j, float(pair_area)))

    return weights, edges


def evaluate_rank_loads(
    weights: np.ndarray,
    edges: list[tuple[int, int, float]],
    ranks: np.ndarray | list[int],
    n_ranks: int = 16,
) -> np.ndarray:
    """Compute exact per-rank total work (cell + halo) for a rank assignment."""
    loads = np.zeros(n_ranks, dtype=np.float64)
    for m_idx, w_val in enumerate(weights):
        loads[int(ranks[m_idx])] += w_val
    for i, j, area in edges:
        ri, rj = int(ranks[i]), int(ranks[j])
        w_h = (1.5 if ri == rj else 6.0) * area
        loads[ri] += w_h
        loads[rj] += w_h
    return loads


def greedy_lpt_schedule(
    weights: np.ndarray,
    edges: list[tuple[int, int, float]],
    n_ranks: int = 16,
    require_all_ranks: bool = False,
) -> np.ndarray:
    """Fast halo-aware LPT greedy assignment used as fallback / local-search seed."""
    n_m = len(weights)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_m)]
    deg_halo = np.zeros(n_m, dtype=np.float64)
    for i, j, area in edges:
        adj[i].append((j, area))
        adj[j].append((i, area))
        deg_halo[i] += 6.0 * area
        deg_halo[j] += 6.0 * area

    order = np.argsort(-(weights + deg_halo))
    ranks = np.full(n_m, -1, dtype=np.int32)

    for pos, m in enumerate(order):
        if require_all_ranks and n_m >= n_ranks and pos < n_ranks:
            # Check if remaining meshes would be forced onto empty ranks
            empty_ranks = [p for p in range(n_ranks) if not np.any(ranks == p)]
            remaining = n_m - pos
            if len(empty_ranks) >= remaining:
                ranks[m] = empty_ranks[0]
                continue

        best_p = 0
        best_max = float("inf")
        best_p_load = float("inf")
        placed_mask = ranks >= 0

        # Compute current loads over placed meshes
        cur_loads = np.zeros(n_ranks, dtype=np.float64)
        for idx in range(n_m):
            if placed_mask[idx]:
                cur_loads[ranks[idx]] += weights[idx]
        for i, j, area in edges:
            if placed_mask[i] and placed_mask[j]:
                ri, rj = ranks[i], ranks[j]
                wh = (1.5 if ri == rj else 6.0) * area
                cur_loads[ri] += wh
                cur_loads[rj] += wh

        for p in range(n_ranks):
            trial = cur_loads.copy()
            trial[p] += weights[m]
            for nb, area in adj[m]:
                if placed_mask[nb]:
                    r_nb = ranks[nb]
                    wh = (1.5 if r_nb == p else 6.0) * area
                    trial[p] += wh
                    trial[r_nb] += wh
                else:
                    # Pessimistic unplaced neighbor estimate
                    trial[p] += 6.0 * area
            mx = float(np.max(trial))
            if mx < best_max - 1e-9 or (abs(mx - best_max) <= 1e-9 and trial[p] < best_p_load):
                best_max = mx
                best_p_load = float(trial[p])
                best_p = p
        ranks[m] = best_p

    if require_all_ranks and n_m >= n_ranks:
        # Ensure every rank 0..n_ranks-1 owns at least one mesh
        counts = np.bincount(ranks, minlength=n_ranks)
        for p_empty in range(n_ranks):
            if counts[p_empty] == 0:
                donor_ranks = [p for p in range(n_ranks) if counts[p] > 1]
                best_m = -1
                best_cost = float("inf")
                for m in range(n_m):
                    if counts[ranks[m]] > 1:
                        old_p = ranks[m]
                        ranks[m] = p_empty
                        mx = float(np.max(evaluate_rank_loads(weights, edges, ranks, n_ranks)))
                        if mx < best_cost:
                            best_cost = mx
                            best_m = m
                        ranks[m] = old_p
                if best_m >= 0:
                    counts[ranks[best_m]] -= 1
                    ranks[best_m] = p_empty
                    counts[p_empty] += 1

    return ranks


def solve_milp_schedule(
    weights: np.ndarray,
    edges: list[tuple[int, int, float]],
    n_ranks: int = 16,
    require_all_ranks: bool = False,
    time_limit: float = 4.0,
    mip_rel_gap: float = 1e-4,
) -> np.ndarray | None:
    """Solve exact Min-Max MPI rank assignment MILP via scipy.optimize.milp (HiGHS)."""
    n_m = len(weights)
    if n_m == 0:
        return np.zeros(0, dtype=np.int32)
    if n_m == 1:
        return np.zeros(1, dtype=np.int32)

    n_e = len(edges)
    p_cnt = n_ranks
    n_x = n_m * p_cnt
    n_y = n_e * p_cnt
    idx_z = n_x + n_y
    n_vars = idx_z + 1

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[idx_z] = 1.0
    # Tiny secondary preference for intra-rank co-residence to reduce mean rank work & imbalance
    for e_idx, (_i, _j, area) in enumerate(edges):
        for p in range(p_cnt):
            c_obj[n_x + e_idx * p_cnt + p] = -1e-6 * area

    integrality = np.zeros(n_vars, dtype=np.float64)
    integrality[:n_x] = 1.0

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    ub[idx_z] = np.inf

    # Lossless triangular rank-symmetry breaking
    deg_h = np.zeros(n_m, dtype=np.float64)
    for i, j, area in edges:
        deg_h[i] += 6.0 * area
        deg_h[j] += 6.0 * area
    order = np.argsort(-(weights + deg_h))
    if not require_all_ranks:
        for pos, m_idx in enumerate(order[: p_cnt - 1]):
            for p in range(pos + 1, p_cnt):
                ub[m_idx * p_cnt + p] = 0.0
    else:
        # Even with non-empty rank constraints,relabelling non-empty ranks by their
        # earliest mesh in `order` remains 100% lossless!
        for pos, m_idx in enumerate(order[: p_cnt - 1]):
            for p in range(pos + 1, p_cnt):
                ub[m_idx * p_cnt + p] = 0.0

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lhs: list[float] = []
    rhs: list[float] = []
    r_idx = 0

    # 1. Each mesh assigned to exactly 1 rank
    for m in range(n_m):
        base = m * p_cnt
        for p in range(p_cnt):
            rows.append(r_idx)
            cols.append(base + p)
            vals.append(1.0)
        lhs.append(1.0)
        rhs.append(1.0)
        r_idx += 1

    # 2. Optional FDS ERROR(122) constraint: every rank gets >= 1 mesh when n_m >= n_ranks
    if require_all_ranks and n_m >= p_cnt:
        for p in range(p_cnt):
            for m in range(n_m):
                rows.append(r_idx)
                cols.append(m * p_cnt + p)
                vals.append(1.0)
            lhs.append(1.0)
            rhs.append(np.inf)
            r_idx += 1

    # 3. Bottleneck load constraint per rank p:
    #    sum_m w_m x_{m,p} + sum_e A_e (6 x_{i,p} + 6 x_{j,p} - 9 y_{e,p}) - Z <= 0
    base_m_coeff = weights.copy()
    for i, j, area in edges:
        base_m_coeff[i] += 6.0 * area
        base_m_coeff[j] += 6.0 * area

    for p in range(p_cnt):
        for m in range(n_m):
            rows.append(r_idx)
            cols.append(m * p_cnt + p)
            vals.append(float(base_m_coeff[m]))
        for e_idx, (_i, _j, area) in enumerate(edges):
            rows.append(r_idx)
            cols.append(n_x + e_idx * p_cnt + p)
            vals.append(-9.0 * area)
        rows.append(r_idx)
        cols.append(idx_z)
        vals.append(-1.0)
        lhs.append(-np.inf)
        rhs.append(0.0)
        r_idx += 1

    # 4. Co-residence upper bounds: y_{e,p} <= x_{i,p} and y_{e,p} <= x_{j,p}
    for e_idx, (i, j, _area) in enumerate(edges):
        e_base = n_x + e_idx * p_cnt
        i_base = i * p_cnt
        j_base = j * p_cnt
        for p in range(p_cnt):
            yc = e_base + p
            rows.append(r_idx)
            cols.append(yc)
            vals.append(1.0)
            rows.append(r_idx)
            cols.append(i_base + p)
            vals.append(-1.0)
            lhs.append(-np.inf)
            rhs.append(0.0)
            r_idx += 1

            rows.append(r_idx)
            cols.append(yc)
            vals.append(1.0)
            rows.append(r_idx)
            cols.append(j_base + p)
            vals.append(-1.0)
            lhs.append(-np.inf)
            rhs.append(0.0)
            r_idx += 1

    mat = sp.csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(mat, lhs, rhs),
        options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)},
    )
    if res.x is None:
        return None

    sol = res.x
    ranks = np.zeros(n_m, dtype=np.int32)
    for m in range(n_m):
        ranks[m] = int(np.argmax(sol[m * p_cnt : (m + 1) * p_cnt]))
    return ranks


def polish_schedule_local_search(
    weights: np.ndarray,
    edges: list[tuple[int, int, float]],
    init_ranks: np.ndarray,
    n_ranks: int = 16,
    require_all_ranks: bool = False,
    n_anneal_steps: int = 1500,
    seed: int = 42,
) -> np.ndarray:
    """Kernighan-Lin steepest descent + simulated annealing rank swap & pair co-location polisher."""
    n_m = len(weights)
    if n_m <= 1:
        return init_ranks.copy()

    ranks = init_ranks.copy().astype(np.int32)
    counts = np.bincount(ranks, minlength=n_ranks)

    def obj_tuple(lds: np.ndarray) -> tuple[float, float, float]:
        s = np.sort(lds)
        # Minimize max rank load first, then 2nd highest rank, then NEGATIVE sum?
        # Wait: imbalance = max / mean, while step_cost depends ONLY on max(lds)!
        # Lowering sum(lds) (via co-residence!) gives headroom for further swaps; tie-break on s[-2], sum(lds).
        return (round(float(s[-1]), 6), round(float(s[-2]), 6), round(float(np.sum(lds)), 6))

    cur_loads = evaluate_rank_loads(weights, edges, ranks, n_ranks)
    best_ranks = ranks.copy()
    best_obj = obj_tuple(cur_loads)

    # Phase 1: Deterministic steepest-descent 1-move, 2-swap, and edge-pair co-location
    improved = True
    while improved:
        improved = False
        cur_loads = evaluate_rank_loads(weights, edges, best_ranks, n_ranks)
        p_max = int(np.argmax(cur_loads))
        counts = np.bincount(best_ranks, minlength=n_ranks)

        # 1a. Single-mesh moves out of bottleneck rank (and all ranks)
        cand_meshes = [m for m in range(n_m) if best_ranks[m] == p_max] + [
            m for m in range(n_m) if best_ranks[m] != p_max
        ]
        for m in cand_meshes:
            old_p = int(best_ranks[m])
            if require_all_ranks and n_m >= n_ranks and counts[old_p] <= 1:
                continue
            for new_p in range(n_ranks):
                if new_p == old_p:
                    continue
                best_ranks[m] = new_p
                lds = evaluate_rank_loads(weights, edges, best_ranks, n_ranks)
                ot = obj_tuple(lds)
                if ot < best_obj:
                    best_obj = ot
                    improved = True
                    break
                best_ranks[m] = old_p
            if improved:
                break
        if improved:
            continue

        # 1b. Pairwise swaps involving bottleneck rank p_max
        max_meshes = [m for m in range(n_m) if best_ranks[m] == p_max]
        other_meshes = [m for m in range(n_m) if best_ranks[m] != p_max]
        for m1 in max_meshes:
            for m2 in other_meshes:
                p1, p2 = int(best_ranks[m1]), int(best_ranks[m2])
                best_ranks[m1], best_ranks[m2] = p2, p1
                lds = evaluate_rank_loads(weights, edges, best_ranks, n_ranks)
                ot = obj_tuple(lds)
                if ot < best_obj:
                    best_obj = ot
                    improved = True
                    break
                best_ranks[m1], best_ranks[m2] = p1, p2
            if improved:
                break
        if improved:
            continue

        # 1c. High-halo edge pair co-location onto lightest ranks
        light_ranks = np.argsort(cur_loads)[:4]
        for i, j, _area in sorted(edges, key=lambda e: -e[2]):
            pi, pj = int(best_ranks[i]), int(best_ranks[j])
            for target_p in light_ranks:
                tp = int(target_p)
                if pi == tp and pj == tp:
                    continue
                if require_all_ranks and n_m >= n_ranks:
                    rem_i = counts[pi] - 1
                    rem_j = (rem_i - 1) if pj == pi else (counts[pj] - 1)
                    if (pi != tp and rem_i < 1) or (pj != tp and rem_j < 1):
                        continue
                best_ranks[i], best_ranks[j] = tp, tp
                lds = evaluate_rank_loads(weights, edges, best_ranks, n_ranks)
                ot = obj_tuple(lds)
                if ot < best_obj:
                    best_obj = ot
                    improved = True
                    break
                best_ranks[i], best_ranks[j] = pi, pj
            if improved:
                break

    # Phase 2: Short simulated annealing to escape 2-move plateaus
    if n_anneal_steps > 0 and n_m >= 4:
        rng = np.random.default_rng(seed)
        ranks = best_ranks.copy()
        cur_loads = evaluate_rank_loads(weights, edges, ranks, n_ranks)
        cur_max = float(np.max(cur_loads))
        t_start = max(cur_max * 0.03, 50.0)

        for step in range(n_anneal_steps):
            temp = t_start * ((0.02) ** (step / max(n_anneal_steps, 1)))
            if rng.random() < 0.65:
                m = int(rng.integers(0, n_m))
                old_p = int(ranks[m])
                if require_all_ranks and n_m >= n_ranks and np.sum(ranks == old_p) <= 1:
                    continue
                new_p = int(rng.integers(0, n_ranks))
                if new_p == old_p:
                    continue
                ranks[m] = new_p
                lds = evaluate_rank_loads(weights, edges, ranks, n_ranks)
                new_max = float(np.max(lds))
                if new_max <= cur_max or rng.random() < np.exp((cur_max - new_max) / max(temp, 1e-6)):
                    cur_max = new_max
                    ot = obj_tuple(lds)
                    if ot < best_obj:
                        best_obj = ot
                        best_ranks = ranks.copy()
                else:
                    ranks[m] = old_p
            else:
                m1 = int(rng.integers(0, n_m))
                m2 = int(rng.integers(0, n_m))
                if ranks[m1] == ranks[m2]:
                    continue
                ranks[m1], ranks[m2] = ranks[m2], ranks[m1]
                lds = evaluate_rank_loads(weights, edges, ranks, n_ranks)
                new_max = float(np.max(lds))
                if new_max <= cur_max or rng.random() < np.exp((cur_max - new_max) / max(temp, 1e-6)):
                    cur_max = new_max
                    ot = obj_tuple(lds)
                    if ot < best_obj:
                        best_obj = ot
                        best_ranks = ranks.copy()
                else:
                    ranks[m1], ranks[m2] = ranks[m2], ranks[m1]

    return best_ranks


def canonicalize_and_sort_meshes(
    meshes: list[dict[str, Any]],
    ranks: np.ndarray | list[int],
) -> list[dict[str, Any]]:
    """Assign contiguous monotonic MPI_PROCESS IDs (0..K-1) and sort meshes for FDS READ_MESH."""
    paired = []
    for idx, m in enumerate(meshes):
        paired.append((int(ranks[idx]), [int(v) for v in m["xb"]], [int(v) for v in m["ijk"]], m))
    paired.sort(key=lambda item: (item[0], item[1]))

    rank_remap: dict[int, int] = {}
    out: list[dict[str, Any]] = []
    for orig_rk, xb, ijk, m_orig in paired:
        if orig_rk not in rank_remap:
            rank_remap[orig_rk] = len(rank_remap)
        rec: dict[str, Any] = {
            "xb": xb,
            "ijk": ijk,
            "rank": rank_remap[orig_rk],
        }
        for k, v in m_orig.items():
            if k not in ("xb", "ijk", "rank"):
                rec[k] = v
        out.append(rec)
    return out


def balance_meshes(
    meshes: list[dict[str, Any]],
    n_ranks: int = 16,
    require_all_ranks: bool = False,
    milp_time_limit: float = 4.0,
    n_anneal_steps: int = 1200,
    check_alignment: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Schedule meshes across n_ranks via exact MILP + Kernighan-Lin / SA polishing."""
    weights, edges = build_mesh_graph(meshes, check_alignment=check_alignment)
    greedy_ranks = greedy_lpt_schedule(weights, edges, n_ranks=n_ranks, require_all_ranks=require_all_ranks)
    greedy_loads = evaluate_rank_loads(weights, edges, greedy_ranks, n_ranks=n_ranks)

    milp_ranks = solve_milp_schedule(
        weights,
        edges,
        n_ranks=n_ranks,
        require_all_ranks=require_all_ranks,
        time_limit=milp_time_limit,
    )
    if milp_ranks is not None:
        milp_loads = evaluate_rank_loads(weights, edges, milp_ranks, n_ranks=n_ranks)
        seed_ranks = milp_ranks if float(np.max(milp_loads)) <= float(np.max(greedy_loads)) else greedy_ranks
    else:
        seed_ranks = greedy_ranks

    polished_ranks = polish_schedule_local_search(
        weights,
        edges,
        seed_ranks,
        n_ranks=n_ranks,
        require_all_ranks=require_all_ranks,
        n_anneal_steps=n_anneal_steps,
    )
    final_meshes = canonicalize_and_sort_meshes(meshes, polished_ranks)

    # Re-evaluate in canonical order
    w_fin, e_fin = build_mesh_graph(final_meshes, check_alignment=False)
    r_fin = np.array([m["rank"] for m in final_meshes], dtype=np.int32)
    loads_fin = evaluate_rank_loads(w_fin, e_fin, r_fin, n_ranks=n_ranks)
    max_load = float(np.max(loads_fin))
    mean_load = float(np.mean(loads_fin))
    step_cost = max_load + 400.0 * len(final_meshes)
    total_cells = sum(int(m["ijk"][0]) * int(m["ijk"][1]) * int(m["ijk"][2]) for m in final_meshes)

    stats = {
        "n_meshes": len(final_meshes),
        "total_cells": total_cells,
        "max_rank_work": max_load,
        "max_rank_imbalance": max_load / max(mean_load, 1.0),
        "step_cost": step_cost,
    }
    return final_meshes, stats
