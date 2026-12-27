#!/usr/bin/env python3
"""Role 3: PyroSim / .fds Deck Pre-Processor & Conformal 5-Smooth &MESH Generator CLI.

Parses an existing PyroSim or hand-authored FDS input file (`.fds`), extracts domain
bounds, obstructions (`&OBST` / `&HOLE`), vents (`&VENT`), burning surfaces
(`&SURF HRRPUA=...` / `MLRPUA`), volumetric heat sources (`&INIT HRRPUV=...`), and
sealed pressure zones (`&ZONE`), then:

1. Computes total design Heat Release Rate Q_dot (kW) and characteristic plume
   diameter D* = (Q_dot / (rho_inf * c_p * T_inf * sqrt(g)))^(2/5).
2. Selects base fine cell size dx_1 <= D* / 16 (or user `--dx-fine`) and voxelizes
   the domain into multi-resolution requirement classes `req in {0, 1, 2, 4}`:
     - `0`: carved exterior void / outer solid dead-space blocks,
     - `1`: 1x fire-plume core (D* / dx >= 16),
     - `2`: 2x upper smoke layer, plume entrainment shell, and doorway/&HOLE/&VENT
            buffers (keeping 2:1 mesh seams away from major doorway/vent planes),
     - `4`: 4x far-field corridors / non-incident wings.
3. Invokes Role 1 (`mesh_tiler.partition_and_balance_building`) and Role 2
   (`mpi_balancer.balance_meshes`) to emit verified conformal 5-smooth
   `&MESH ID=..., IJK=..., XB=..., MPI_PROCESS=..., CHECK_MESH_ALIGNMENT=.TRUE. /`
   records satisfying FDS `Source/read.f90` (`ERROR(117/118/122)`) and
   `Source/init.f90` (`CHECK_POISSON_COMPATIBILITY` & `CHECK_MESH_ALIGNMENT`).
4. Optionally runs a live MPI FDS stop-at-t=0 (`&TIME T_END=0. /` +
   `&DUMP SMOKE3D=.TRUE. /`) setup and `.smv` generation check (`--verify-fds`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any
import numpy as np

import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mesh_tiler import partition_and_balance_building
    from mpi_balancer import balance_meshes, build_mesh_graph, factor_5_smooth
else:
    from .mesh_tiler import partition_and_balance_building
    from .mpi_balancer import balance_meshes, build_mesh_graph, factor_5_smooth


# Standard ambient air properties at 20 deg C (FDS Technical Reference Guide)
RHO_INF = 1.204       # kg/m^3
CP_INF = 1.005        # kJ/(kg*K)
T_INF = 293.15        # K
GRAV = 9.80665        # m/s^2
AMBIENT_PLUME_DENOM = RHO_INF * CP_INF * T_INF * math.sqrt(GRAV)  # ~1110.30 kW / m^(5/2)


@dataclass
class NamelistRecord:
    """Parsed Fortran namelist record with byte/char offsets into original deck."""

    group: str
    params: dict[str, Any]
    start: int
    end: int
    raw: str


def compute_fire_d_star(hrr_kw: float) -> float:
    """Compute characteristic fire diameter D* (m) from total HRR Q_dot (kW)."""
    if hrr_kw <= 0.0:
        return 0.0
    return float((hrr_kw / AMBIENT_PLUME_DENOM) ** 0.4)


def _strip_fortran_comments(text: str) -> str:
    """Replace `! ...` comments outside quotes with spaces of identical length to preserve offsets."""
    chars = list(text)
    in_quote: str | None = None
    in_comment = False
    for idx, ch in enumerate(chars):
        if in_comment:
            if ch == "\n":
                in_comment = False
            elif ch != "\r":
                chars[idx] = " "
            continue
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
        else:
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "!":
                in_comment = True
                chars[idx] = " "
    return "".join(chars)


def _parse_scalar_token(tok: str) -> Any:
    t = tok.strip()
    if not t:
        return None
    if (t.startswith("'") and t.endswith("'")) or (t.startswith('"') and t.endswith('"')):
        return t[1:-1]
    tu = t.upper()
    if tu in (".TRUE.", "T"):
        return True
    if tu in (".FALSE.", "F"):
        return False
    # Handle Fortran double precision exponent 1.0D-3 -> 1.0E-3
    if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?", t):
        t_num = t.replace("D", "E").replace("d", "e")
        if any(c in t_num for c in (".", "E", "e")):
            return float(t_num)
        return int(t_num)
    return t


def _split_top_level_tokens(body: str) -> list[str]:
    """Split namelist body into tokens respecting quoted strings."""
    tokens: list[str] = []
    cur: list[str] = []
    in_quote: str | None = None
    for ch in body:
        if in_quote is not None:
            cur.append(ch)
            if ch == in_quote:
                in_quote = None
        else:
            if ch in ("'", '"'):
                in_quote = ch
                cur.append(ch)
            elif ch in (",", "\n", "\r", "\t", " "):
                if cur:
                    tokens.append("".join(cur))
                    cur = []
            elif ch == "=":
                if cur:
                    tokens.append("".join(cur))
                    cur = []
                tokens.append("=")
            else:
                cur.append(ch)
    if cur:
        tokens.append("".join(cur))
    return tokens


def _parse_namelist_body(body: str) -> dict[str, Any]:
    """Parse key = val1, val2, ... pairs from a Fortran namelist body."""
    toks = _split_top_level_tokens(body)
    params: dict[str, Any] = {}
    i = 0
    n = len(toks)
    while i < n:
        if i + 1 < n and toks[i + 1] == "=":
            raw_key = toks[i].upper()
            # Normalize indexed keys like SURF_IDS(1) -> base key or keep clean
            base_key = raw_key.split("(")[0].strip()
            i += 2
            vals: list[Any] = []
            while i < n and not (i + 1 < n and toks[i + 1] == "="):
                parsed_v = _parse_scalar_token(toks[i])
                if parsed_v is not None:
                    vals.append(parsed_v)
                i += 1
            val_out: Any = vals[0] if len(vals) == 1 else vals
            if "(" in raw_key and base_key in params:
                prev = params[base_key]
                prev_list = prev if isinstance(prev, list) else [prev]
                add_list = val_out if isinstance(val_out, list) else [val_out]
                params[base_key] = prev_list + add_list
            else:
                params[base_key] = val_out
        else:
            i += 1
    return params


def parse_fds_namelists(deck_text: str) -> list[NamelistRecord]:
    """Parse all Fortran `&GROUP ... /` namelist records in an FDS input deck."""
    masked = _strip_fortran_comments(deck_text)
    records: list[NamelistRecord] = []
    n = len(masked)
    idx = 0
    while idx < n:
        # Find next `&` at start of line or after whitespace (outside quotes)
        m = re.search(r"(?:^|(?<=\s))&([A-Za-z][A-Za-z0-9_]*)", masked[idx:])
        if not m:
            break
        rec_start = idx + m.start()
        if masked[rec_start] != "&":
            rec_start = masked.find("&", rec_start)
        group = m.group(1).upper()
        body_start = idx + m.end()

        # Scan forward to terminating `/` outside quotes
        pos = body_start
        in_quote: str | None = None
        while pos < n:
            ch = masked[pos]
            if in_quote is not None:
                if ch == in_quote:
                    in_quote = None
            else:
                if ch in ("'", '"'):
                    in_quote = ch
                elif ch == "/":
                    pos += 1
                    break
            pos += 1

        rec_end = pos
        body = masked[body_start : rec_end - 1 if rec_end > body_start and masked[rec_end - 1] == "/" else rec_end]
        params = _parse_namelist_body(body)
        records.append(
            NamelistRecord(
                group=group,
                params=params,
                start=rec_start,
                end=rec_end,
                raw=deck_text[rec_start:rec_end],
            )
        )
        if group == "TAIL":
            break
        idx = rec_end
    return records


def _as_float_list(val: Any, expected_len: int | None = None) -> list[float] | None:
    if val is None:
        return None
    seq = val if isinstance(val, (list, tuple)) else [val]
    try:
        out = [float(x) for x in seq]
    except (TypeError, ValueError):
        return None
    if expected_len is not None and len(out) != expected_len:
        return None
    return out


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    return [str(val)]


def extract_fire_sources_and_hrr(
    records: list[NamelistRecord],
    cli_fire_xbs: list[list[float]] | None = None,
    cli_hrr_kw: float | None = None,
) -> tuple[float, list[tuple[list[float], float]]]:
    """Identify fire-source bounding boxes and compute total design HRR Q_dot (kW)."""
    default_hoc = 50000.0  # kJ/kg fallback when MLRPUA is used without explicit HOC
    for rec in records:
        if rec.group == "REAC" and "HEAT_OF_COMBUSTION" in rec.params:
            try:
                default_hoc = float(rec.params["HEAT_OF_COMBUSTION"])
            except (TypeError, ValueError):
                pass

    # Map SURF ID -> effective HRRPUA (kW/m^2)
    fire_surfs: dict[str, float] = {}
    for rec in records:
        if rec.group != "SURF":
            continue
        sid = str(rec.params.get("ID", "")).strip()
        if not sid:
            continue
        hrrpua = 0.0
        if "HRRPUA" in rec.params:
            try:
                hrrpua = float(rec.params["HRRPUA"])
            except (TypeError, ValueError):
                hrrpua = 0.0
        elif "MLRPUA" in rec.params:
            try:
                hoc = float(rec.params.get("HEAT_OF_COMBUSTION", default_hoc))
                hrrpua = float(rec.params["MLRPUA"]) * hoc
            except (TypeError, ValueError):
                hrrpua = 0.0
        elif "TMP_FRONT" in rec.params:
            try:
                tmp_f = float(rec.params["TMP_FRONT"])
                if tmp_f >= 500.0:
                    # High-temperature hot plate / burner proxy
                    hrrpua = 250.0
            except (TypeError, ValueError):
                pass
        if hrrpua > 0.0:
            fire_surfs[sid] = hrrpua

    fire_boxes: list[tuple[list[float], float]] = []
    total_hrr = 0.0

    for rec in records:
        if rec.group == "VENT":
            xb = _as_float_list(rec.params.get("XB"), 6)
            sid = str(rec.params.get("SURF_ID", "")).strip()
            if xb is not None and sid in fire_surfs:
                dx, dy, dz = abs(xb[1] - xb[0]), abs(xb[3] - xb[2]), abs(xb[5] - xb[4])
                dims = sorted([dx, dy, dz], reverse=True)
                area = max(dims[0] * dims[1], 1e-6)
                q_i = fire_surfs[sid] * area
                fire_boxes.append((xb, q_i))
                total_hrr += q_i
        elif rec.group == "OBST":
            xb = _as_float_list(rec.params.get("XB"), 6)
            if xb is None:
                continue
            dx, dy, dz = abs(xb[1] - xb[0]), abs(xb[3] - xb[2]), abs(xb[5] - xb[4])
            top_area = max(dx * dy, 1e-6)
            sids_all = (
                _as_str_list(rec.params.get("SURF_ID"))
                + _as_str_list(rec.params.get("SURF_IDS"))
                + _as_str_list(rec.params.get("SURF_ID6"))
            )
            matched = [fire_surfs[s] for s in sids_all if s in fire_surfs]
            if matched:
                # Top burner face is standard in FDS/PyroSim (&OBST ... SURF_IDS='FIRE','INERT','INERT' /)
                if "SURF_ID" in rec.params and str(rec.params["SURF_ID"]) in fire_surfs:
                    burn_area = 2.0 * (dx * dy + dx * dz + dy * dz)
                else:
                    burn_area = top_area
                q_i = max(matched) * max(burn_area, top_area)
                fire_boxes.append((xb, q_i))
                total_hrr += q_i
        elif rec.group == "INIT":
            xb = _as_float_list(rec.params.get("XB"), 6)
            if xb is not None and "HRRPUV" in rec.params:
                try:
                    hrrpuv = float(rec.params["HRRPUV"])
                except (TypeError, ValueError):
                    hrrpuv = 0.0
                if hrrpuv > 0.0:
                    vol = max(abs(xb[1] - xb[0]) * abs(xb[3] - xb[2]) * abs(xb[5] - xb[4]), 1e-6)
                    q_i = hrrpuv * vol
                    fire_boxes.append((xb, q_i))
                    total_hrr += q_i

    if cli_fire_xbs:
        per_box_q = (cli_hrr_kw / len(cli_fire_xbs)) if (cli_hrr_kw and cli_hrr_kw > 0) else 2500.0
        for fxb in cli_fire_xbs:
            fire_boxes.append((list(fxb), per_box_q))
            if total_hrr <= 0.0:
                total_hrr += per_box_q

    if cli_hrr_kw is not None and cli_hrr_kw > 0.0:
        total_hrr = float(cli_hrr_kw)

    return total_hrr, fire_boxes


def choose_fine_dx(
    d_star: float,
    domain_bounds: list[float],
    existing_meshes: list[NamelistRecord],
    cli_dx_fine: float | None = None,
    target_dstar_ratio: float = 16.0,
) -> float:
    """Select base 1x cell size dx_1 satisfying D* / dx_1 >= target_dstar_ratio."""
    if cli_dx_fine is not None and cli_dx_fine > 0.0:
        return float(cli_dx_fine)

    lx = domain_bounds[1] - domain_bounds[0]
    ly = domain_bounds[3] - domain_bounds[2]
    lz = domain_bounds[5] - domain_bounds[4]
    min_span = max(min(lx, ly, lz), 1e-3)

    if d_star > 0.0:
        raw_dx = d_star / max(target_dstar_ratio, 4.0)
    elif existing_meshes:
        dxs: list[float] = []
        for m in existing_meshes:
            xb = _as_float_list(m.params.get("XB"), 6)
            ijk = _as_float_list(m.params.get("IJK"), 3)
            if xb and ijk and min(ijk) > 0:
                dxs.extend([(xb[1] - xb[0]) / ijk[0], (xb[3] - xb[2]) / ijk[1], (xb[5] - xb[4]) / ijk[2]])
        raw_dx = min(dxs) if dxs else (min_span / 32.0)
    else:
        raw_dx = min_span / 32.0

    # Clamp so base lattice stays practical (16 <= max_dim/dx <= 240) and snap to clean metric step
    max_span = max(lx, ly, lz)
    raw_dx = max(raw_dx, max_span / 200.0)
    raw_dx = min(raw_dx, min_span / 16.0)

    clean_steps = [0.02, 0.025, 0.04, 0.05, 0.0625, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.4, 0.5, 0.75, 1.0]
    below = [s for s in clean_steps if s <= raw_dx * 1.02]
    return below[-1] if below else raw_dx


def _flood_fill_exterior_solid(solid: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Identify exterior solid dead-space blocks connected to the domain boundary so only
    genuine exterior OBST void is carved out while thin interior walls remain inside fluid meshes.
    """
    lx, ly, lz = solid.shape
    # Operate at 4x4x4 superblock granularity so thin interior walls (1-3 cells) never become void holes
    sx, sy, sz = lx // 4, ly // 4, lz // 4
    if sx == 0 or sy == 0 or sz == 0:
        return np.zeros_like(solid, dtype=bool)

    sb_void_cand = np.zeros((sx, sy, sz), dtype=bool)
    for ix in range(sx):
        for iy in range(sy):
            for iz in range(sz):
                sl = (slice(4 * ix, 4 * ix + 4), slice(4 * iy, 4 * iy + 4), slice(4 * iz, 4 * iz + 4))
                # Superblock is carvable void if completely outside original active meshes OR 100% solid OBST
                if not np.any(active_mask[sl]) or np.all(solid[sl]):
                    sb_void_cand[ix, iy, iz] = True

    # BFS from the 6 outer boundary faces of the bounding box
    ext_sb = np.zeros_like(sb_void_cand)
    stack: list[tuple[int, int, int]] = []
    for ix in range(sx):
        for iy in range(sy):
            for iz in range(sz):
                if (ix in (0, sx - 1) or iy in (0, sy - 1) or iz in (0, sz - 1)) and sb_void_cand[ix, iy, iz]:
                    ext_sb[ix, iy, iz] = True
                    stack.append((ix, iy, iz))

    while stack:
        cx, cy, cz = stack.pop()
        for nx_i, ny_i, nz_i in (
            (cx - 1, cy, cz),
            (cx + 1, cy, cz),
            (cx, cy - 1, cz),
            (cx, cy + 1, cz),
            (cx, cy, cz - 1),
            (cx, cy, cz + 1),
        ):
            if 0 <= nx_i < sx and 0 <= ny_i < sy and 0 <= nz_i < sz:
                if sb_void_cand[nx_i, ny_i, nz_i] and not ext_sb[nx_i, ny_i, nz_i]:
                    ext_sb[nx_i, ny_i, nz_i] = True
                    stack.append((nx_i, ny_i, nz_i))

    carved = np.zeros_like(solid, dtype=bool)
    for ix, iy, iz in np.argwhere(ext_sb):
        carved[4 * ix : 4 * ix + 4, 4 * iy : 4 * iy + 4, 4 * iz : 4 * iz + 4] = True
    return carved


def build_deck_voxel_grid(
    records: list[NamelistRecord],
    cli_fire_xbs: list[list[float]] | None = None,
    cli_fluid_xbs: list[list[float]] | None = None,
    cli_hrr_kw: float | None = None,
    cli_dx_fine: float | None = None,
) -> dict[str, Any]:
    """Voxelize an FDS deck into a conformal base lattice and `req in {0, 1, 2, 4}` mask."""
    mesh_recs = [r for r in records if r.group == "MESH"]
    obst_recs = [r for r in records if r.group == "OBST"]
    hole_recs = [r for r in records if r.group == "HOLE"]
    vent_recs = [r for r in records if r.group == "VENT"]
    zone_recs = [r for r in records if r.group == "ZONE"]

    # Determine physical domain bounding box
    bound_boxes: list[list[float]] = []
    if cli_fluid_xbs:
        bound_boxes.extend(cli_fluid_xbs)
    elif mesh_recs:
        for r in mesh_recs:
            xb = _as_float_list(r.params.get("XB"), 6)
            if xb:
                bound_boxes.append(xb)
    if not bound_boxes:
        for r in obst_recs + vent_recs:
            xb = _as_float_list(r.params.get("XB"), 6)
            if xb:
                bound_boxes.append(xb)
    if not bound_boxes:
        raise ValueError("Deck contains no &MESH, &OBST, &VENT, or --fluid-xb geometry bounds.")

    x_min = min(b[0] for b in bound_boxes)
    x_max = max(b[1] for b in bound_boxes)
    y_min = min(b[2] for b in bound_boxes)
    y_max = max(b[3] for b in bound_boxes)
    z_min = min(b[4] for b in bound_boxes)
    z_max = max(b[5] for b in bound_boxes)
    raw_bounds = [x_min, x_max, y_min, y_max, z_min, z_max]

    total_hrr, fire_boxes = extract_fire_sources_and_hrr(records, cli_fire_xbs=cli_fire_xbs, cli_hrr_kw=cli_hrr_kw)
    d_star = compute_fire_d_star(total_hrr)
    dx = choose_fine_dx(d_star, raw_bounds, mesh_recs, cli_dx_fine=cli_dx_fine)

    # Snap domain spans upward to multiples of 16 * dx (or >= 16 and multiple of 4 * dx)
    def _snap_grid_count(span: float) -> int:
        n_raw = max(16, int(math.ceil(span / dx - 1e-9)))
        if n_raw % 4 != 0:
            n_raw += 4 - (n_raw % 4)
        return n_raw

    nx_dom = _snap_grid_count(x_max - x_min)
    ny_dom = _snap_grid_count(y_max - y_min)
    nz_dom = _snap_grid_count(z_max - z_min)

    def _to_idx_box(xb: list[float], pad_cells: int = 0) -> tuple[int, int, int, int, int, int]:
        ix0 = max(0, int(math.floor((min(xb[0], xb[1]) - x_min) / dx + 1e-9)) - pad_cells)
        ix1 = min(nx_dom, int(math.ceil((max(xb[0], xb[1]) - x_min) / dx - 1e-9)) + pad_cells)
        iy0 = max(0, int(math.floor((min(xb[2], xb[3]) - y_min) / dx + 1e-9)) - pad_cells)
        iy1 = min(ny_dom, int(math.ceil((max(xb[2], xb[3]) - y_min) / dx - 1e-9)) + pad_cells)
        iz0 = max(0, int(math.floor((min(xb[4], xb[5]) - z_min) / dx + 1e-9)) - pad_cells)
        iz1 = min(nz_dom, int(math.ceil((max(xb[4], xb[5]) - z_min) / dx - 1e-9)) + pad_cells)
        if ix1 <= ix0:
            ix1 = min(nx_dom, ix0 + 1)
            ix0 = max(0, ix1 - 1)
        if iy1 <= iy0:
            iy1 = min(ny_dom, iy0 + 1)
            iy0 = max(0, iy1 - 1)
        if iz1 <= iz0:
            iz1 = min(nz_dom, iz0 + 1)
            iz0 = max(0, iz1 - 1)
        return ix0, ix1, iy0, iy1, iz0, iz1

    # 1. Active fluid mask from --fluid-xb or existing &MESH volumes (or entire bounding box)
    active_mask = np.zeros((nx_dom, ny_dom, nz_dom), dtype=bool)
    if cli_fluid_xbs:
        for fxb in cli_fluid_xbs:
            ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(fxb)
            active_mask[ix0:ix1, iy0:iy1, iz0:iz1] = True
    elif mesh_recs:
        for r in mesh_recs:
            xb = _as_float_list(r.params.get("XB"), 6)
            if xb:
                ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(xb)
                active_mask[ix0:ix1, iy0:iy1, iz0:iz1] = True
    else:
        active_mask[:, :, :] = True

    # 2. Solid &OBST minus &HOLE cutouts (excluding burning fire OBSTs so burner pads stay covered!)
    fire_xbs_set = {tuple(round(v, 5) for v in fb[0]) for fb in fire_boxes}
    solid = np.zeros((nx_dom, ny_dom, nz_dom), dtype=bool)
    for r in obst_recs:
        xb = _as_float_list(r.params.get("XB"), 6)
        if not xb:
            continue
        if tuple(round(v, 5) for v in xb) in fire_xbs_set:
            continue
        # Only mark 3D volumetric OBSTs (>= 4*dx thick in all 3 axes) as potential exterior void blocks
        if min(abs(xb[1] - xb[0]), abs(xb[3] - xb[2]), abs(xb[5] - xb[4])) < 4.0 * dx - 1e-9:
            continue
        ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(xb)
        solid[ix0:ix1, iy0:iy1, iz0:iz1] = True

    for r in hole_recs:
        xb = _as_float_list(r.params.get("XB"), 6)
        if xb:
            ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(xb, pad_cells=1)
            solid[ix0:ix1, iy0:iy1, iz0:iz1] = False

    # Protect any superblock containing a VENT, ZONE point, or fire source from void carving
    for fb, _q in fire_boxes:
        ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(fb, pad_cells=2)
        solid[ix0:ix1, iy0:iy1, iz0:iz1] = False
        active_mask[ix0:ix1, iy0:iy1, iz0:iz1] = True

    for r in vent_recs:
        xb = _as_float_list(r.params.get("XB"), 6)
        if xb:
            ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(xb, pad_cells=1)
            solid[ix0:ix1, iy0:iy1, iz0:iz1] = False

    for r in zone_recs:
        xyz = _as_float_list(r.params.get("XYZ"), 3)
        xb = _as_float_list(r.params.get("XB"), 6)
        if xyz:
            pt_xb = [xyz[0], xyz[0], xyz[1], xyz[1], xyz[2], xyz[2]]
            ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(pt_xb, pad_cells=2)
            solid[ix0:ix1, iy0:iy1, iz0:iz1] = False
        elif xb:
            ix0, ix1, iy0, iy1, iz0, iz1 = _to_idx_box(xb)
            solid[ix0:ix1, iy0:iy1, iz0:iz1] = False

    carved_void = _flood_fill_exterior_solid(solid, active_mask)
    fluid_mask = active_mask & (~carved_void)
    if not np.any(fluid_mask):
        fluid_mask = active_mask.copy()

    # 3. Assign multi-resolution requirement classes: 4=far corridor, 2=smoke/doorway zone, 1=fire core
    req = np.zeros((nx_dom, ny_dom, nz_dom), dtype=np.uint8)
    req[fluid_mask] = 4

    plume_rad_cells = max(8, int(math.ceil(max(d_star, 4.0 * dx) / dx)))
    smoke_rad_cells = max(16, int(math.ceil(max(3.5 * d_star, 12.0 * dx) / dx)))
    plume_h_cells = max(16, int(math.ceil(max(3.5 * d_star, 0.8 * (z_max - z_min)) / dx)))
    upper_layer_z0 = (int(0.55 * nz_dom) // 4) * 4

    # Upper ceiling smoke accumulation zone within broad smoke radius (or full ceiling if no fire)
    if fire_boxes:
        for fb, _q in fire_boxes:
            fx0, fx1, fy0, fy1, fz0, fz1 = _to_idx_box(fb)
            # Smoke & entrainment zone (req <= 2)
            sx0 = max(0, ((fx0 - smoke_rad_cells) // 4) * 4)
            sx1 = min(nx_dom, ((fx1 + smoke_rad_cells + 3) // 4) * 4)
            sy0 = max(0, ((fy0 - smoke_rad_cells) // 4) * 4)
            sy1 = min(ny_dom, ((fy1 + smoke_rad_cells + 3) // 4) * 4)
            sub_s = req[sx0:sx1, sy0:sy1, :]
            sub_s[sub_s > 2] = 2

            # Upper hot-gas ceiling layer across connected hall when domain height supports two valid tiers
            if upper_layer_z0 >= 16 and (nz_dom - upper_layer_z0) >= 8:
                ux0 = max(0, ((fx0 - 2 * smoke_rad_cells) // 4) * 4)
                ux1 = min(nx_dom, ((fx1 + 2 * smoke_rad_cells + 3) // 4) * 4)
                uy0 = max(0, ((fy0 - 2 * smoke_rad_cells) // 4) * 4)
                uy1 = min(ny_dom, ((fy1 + 2 * smoke_rad_cells + 3) // 4) * 4)
                sub_u = req[ux0:ux1, uy0:uy1, upper_layer_z0:nz_dom]
                sub_u[sub_u > 2] = 2

            # 1x fire plume core (req == 1, snapped to mod-4 for clean conformal box boundaries)
            px0 = max(0, ((fx0 - plume_rad_cells) // 4) * 4)
            px1 = min(nx_dom, ((fx1 + plume_rad_cells + 3) // 4) * 4)
            py0 = max(0, ((fy0 - plume_rad_cells) // 4) * 4)
            py1 = min(ny_dom, ((fy1 + plume_rad_cells + 3) // 4) * 4)
            pz0 = max(0, (fz0 // 4) * 4)
            pz1 = min(nz_dom, ((min(nz_dom, fz1 + plume_h_cells) + 3) // 4) * 4)
            if px1 - px0 < 8:
                px0 = max(0, px0 - 4)
                px1 = min(nx_dom, px0 + 8)
            if py1 - py0 < 8:
                py0 = max(0, py0 - 4)
                py1 = min(ny_dom, py0 + 8)
            if pz1 - pz0 < 8:
                pz0 = max(0, pz0 - 4)
                pz1 = min(nz_dom, pz0 + 8)
            sub_p = req[px0:px1, py0:py1, pz0:pz1]
            sub_p[sub_p > 0] = 1
    else:
        # Cold-flow / geometry-only deck: keep interior at 2x medium resolution
        req[req > 2] = 2

    # 4. Doorway / &HOLE / OPEN-&VENT buffer (Section 4 pres.f90 hygiene: keep 2:1 coarse-to-fine
    #    mesh transitions buffered away from doorway and open vent planes!)
    for r in hole_recs + [
        vr for vr in vent_recs if str(vr.params.get("SURF_ID", "")).upper() in ("OPEN", "HVAC")
    ]:
        xb = _as_float_list(r.params.get("XB"), 6)
        if xb:
            hx0, hx1, hy0, hy1, hz0, hz1 = _to_idx_box(xb, pad_cells=8)
            hx0, hy0, hz0 = (hx0 // 4) * 4, (hy0 // 4) * 4, (hz0 // 4) * 4
            hx1 = min(nx_dom, ((hx1 + 3) // 4) * 4)
            hy1 = min(ny_dom, ((hy1 + 3) // 4) * 4)
            hz1 = min(nz_dom, ((hz1 + 3) // 4) * 4)
            sub_h = req[hx0:hx1, hy0:hy1, hz0:hz1]
            sub_h[sub_h > 2] = 2

    return {
        "origin": (x_min, y_min, z_min),
        "dx": dx,
        "shape": (nx_dom, ny_dom, nz_dom),
        "total_hrr_kw": total_hrr,
        "d_star": d_star,
        "d_star_over_dx": (d_star / dx) if d_star > 0.0 else 0.0,
        "n_zones": len(zone_recs),
        "req": req,
    }


def _fmt_coord(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{float(round(val)):.1f}"
    s = f"{val:.6f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s


def format_fds_mesh_lines(
    meshes: list[dict[str, Any]],
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dx: float = 1.0,
    check_mesh_alignment: bool = True,
    header_comment: str | None = None,
) -> str:
    """Format conformal 5-smooth partitions into FDS `&MESH` namelist lines (7-bit ASCII, LF)."""
    x0_o, y0_o, z0_o = origin
    lines: list[str] = []
    if header_comment:
        for cl in header_comment.splitlines():
            lines.append(f"! {cl}")

    align_clause = ", CHECK_MESH_ALIGNMENT=.TRUE." if check_mesh_alignment else ""
    width_id = max(2, len(str(len(meshes))))
    for idx, m in enumerate(meshes, start=1):
        xb_i = m["xb"]
        ijk = m["ijk"]
        rk = int(m["rank"])
        pxb = [
            x0_o + xb_i[0] * dx,
            x0_o + xb_i[1] * dx,
            y0_o + xb_i[2] * dx,
            y0_o + xb_i[3] * dx,
            z0_o + xb_i[4] * dx,
            z0_o + xb_i[5] * dx,
        ]
        xb_str = ",".join(_fmt_coord(v) for v in pxb)
        ijk_str = f"{int(ijk[0])},{int(ijk[1])},{int(ijk[2])}"
        m_id = f"MESH_{idx:0{width_id}d}"
        lines.append(
            f"&MESH ID='{m_id}', IJK={ijk_str}, XB={xb_str}, MPI_PROCESS={rk}{align_clause} /"
        )
    return "\n".join(lines)


def _has_2to1_interface(meshes: list[dict[str, Any]]) -> bool:
    for i, mi in enumerate(meshes):
        bi = mi["xb"]
        si = (bi[1] - bi[0]) // mi["ijk"][0]
        for j in range(i + 1, len(meshes)):
            mj = meshes[j]
            bj = mj["xb"]
            sj = (bj[1] - bj[0]) // mj["ijk"][0]
            if si == sj:
                continue
            for nax, (t1, t2) in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
                if bi[2 * nax + 1] == bj[2 * nax] or bj[2 * nax + 1] == bi[2 * nax]:
                    u0, u1 = max(bi[2 * t1], bj[2 * t1]), min(bi[2 * t1 + 1], bj[2 * t1 + 1])
                    v0, v1 = max(bi[2 * t2], bj[2 * t2]), min(bi[2 * t2 + 1], bj[2 * t2 + 1])
                    if u1 > u0 and v1 > v0:
                        return True
    return False


def inject_meshes_into_deck(
    deck_text: str,
    records: list[NamelistRecord],
    mesh_block_str: str,
    dx_fine: float,
    tighten_zone_pres: bool = False,
) -> str:
    """Replace existing `&MESH` records (or insert after `&HEAD` / `&TIME`) and optionally
    inject `&PRES` tolerance guidance when sealed `&ZONE` compartments span 2:1 seams.
    """
    text = deck_text.replace("\r\n", "\n").replace("\r", "\n")
    mesh_recs = [r for r in records if r.group == "MESH"]
    zone_recs = [r for r in records if r.group == "ZONE"]
    pres_recs = [r for r in records if r.group == "PRES"]

    extra_pres = ""
    if tighten_zone_pres and zone_recs and not pres_recs:
        vel_tol = _fmt_coord(0.2 * dx_fine)
        extra_pres = (
            f"\n! Tightened FFT+H interface tolerance for sealed &ZONE spanning 2:1 meshes (Source/pres.f90)\n"
            f"&PRES VELOCITY_TOLERANCE={vel_tol}, MAX_PRESSURE_ITERATIONS=100 /\n"
        )

    if mesh_recs:
        # Remove all existing &MESH records cleanly and insert new block at the first &MESH position
        first_start = mesh_recs[0].start
        pieces: list[str] = []
        cursor = 0
        for idx, mr in enumerate(mesh_recs):
            chunk = text[cursor : mr.start]
            if idx > 0:
                chunk = chunk.lstrip(" \t")
                if chunk.startswith("\n"):
                    chunk = chunk[1:]
            pieces.append(chunk)
            if idx == 0:
                pieces.append(mesh_block_str + extra_pres)
            cursor = mr.end
        pieces.append(text[cursor:])
        out = "".join(pieces)
    else:
        # Insert right after &TIME or &HEAD
        anchor_recs = [r for r in records if r.group in ("TIME", "HEAD")]
        if anchor_recs:
            ins_pos = anchor_recs[-1].end
            out = text[:ins_pos] + "\n\n" + mesh_block_str + extra_pres + "\n" + text[ins_pos:]
        else:
            out = mesh_block_str + extra_pres + "\n\n" + text

    # Normalize excess blank lines and guarantee trailing Unix LF
    out = re.sub(r"\n{3,}", "\n\n", out).strip() + "\n"
    return out


def discover_fds_and_mpirun(
    fds_bin: str | None = None,
    mpirun_bin: str | None = None,
) -> tuple[str, str | None]:
    """Locate a working FDS executable and compatible OpenMPI `mpirun` launcher."""
    here = os.path.dirname(os.path.abspath(__file__))
    ws_root = os.path.abspath(os.path.join(here, "..", ".."))

    fds_candidates = [
        fds_bin,
        os.environ.get("FDS_EXE"),
        os.path.join(ws_root, "fds", "Build", "ompi_gnu_osx", "fds_ompi_gnu_osx"),
        "/Applications/FDS/FDS6/bin/fds",
        shutil.which("fds"),
    ]
    chosen_fds: str | None = None
    for cand in fds_candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            chosen_fds = cand
            break
    if chosen_fds is None:
        raise FileNotFoundError("Could not locate an executable FDS binary (checked fds/Build/ompi_gnu_osx and /Applications/FDS/FDS6/bin/fds).")

    mpi_candidates = [
        mpirun_bin,
        os.environ.get("MPIRUN_EXE"),
        shutil.which("mpirun"),
        "/Applications/FDS/FDS6/bin/openmpi/bin/mpirun",
        "/opt/homebrew/bin/mpirun",
        "/usr/local/bin/mpirun",
    ]
    # If using /Applications/FDS/FDS6/bin/fds, prefer its bundled OpenMPI mpirun first
    if chosen_fds.startswith("/Applications/FDS/FDS6/"):
        mpi_candidates.insert(0, "/Applications/FDS/FDS6/bin/openmpi/bin/mpirun")

    chosen_mpi: str | None = None
    for cand in mpi_candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            chosen_mpi = cand
            break
    return chosen_fds, chosen_mpi


def prepare_setup_check_deck(deck_text: str, chid: str = "mesh_setup_check") -> str:
    """Create a stop-at-t=0 (`&TIME T_END=0. /` + `&DUMP SMOKE3D=.TRUE. /`) setup verification deck."""
    records = parse_fds_namelists(deck_text)
    text = deck_text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace or insert &HEAD, &TIME, &DUMP from back to front so offsets stay valid
    edits: list[tuple[int, int, str]] = []
    head_recs = [r for r in records if r.group == "HEAD"]
    time_recs = [r for r in records if r.group == "TIME"]
    dump_recs = [r for r in records if r.group == "DUMP"]

    if head_recs:
        edits.append((head_recs[0].start, head_recs[0].end, f"&HEAD CHID='{chid}', TITLE='FDS Conformal Mesh Setup Check' /"))
    if time_recs:
        edits.append((time_recs[0].start, time_recs[0].end, "&TIME T_END=0.0 /"))
    if dump_recs:
        edits.append((dump_recs[0].start, dump_recs[0].end, "&DUMP SMOKE3D=.TRUE. /"))

    for st, en, rep in sorted(edits, key=lambda x: -x[0]):
        text = text[:st] + rep + text[en:]

    prefix_lines: list[str] = []
    if not head_recs:
        prefix_lines.append(f"&HEAD CHID='{chid}', TITLE='FDS Conformal Mesh Setup Check' /")
    if not time_recs:
        prefix_lines.append("&TIME T_END=0.0 /")
    if not dump_recs:
        prefix_lines.append("&DUMP SMOKE3D=.TRUE. /")
    if prefix_lines:
        # Insert after &HEAD if &HEAD existed, otherwise at top
        if head_recs:
            records2 = parse_fds_namelists(text)
            h0 = [r for r in records2 if r.group == "HEAD"][0]
            text = text[: h0.end] + "\n" + "\n".join(prefix_lines) + "\n" + text[h0.end :]
        else:
            text = "\n".join(prefix_lines) + "\n" + text
    if "&TAIL" not in text.upper():
        text = text.rstrip() + "\n&TAIL /\n"
    return text


def run_fds_setup_check(
    deck_text: str,
    fds_bin: str | None = None,
    mpirun_bin: str | None = None,
    t_end: float = 0.0,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Execute real MPI FDS on `deck_text` (at `T_END=0.0` setup mode or short `t_end > 0`)
    with `OMP_NUM_THREADS=1` and `ulimit -s 65532`, verifying `.smv` creation and zero FDS errors.
    """
    records = parse_fds_namelists(deck_text)
    mesh_recs = [r for r in records if r.group == "MESH"]
    if not mesh_recs:
        raise ValueError("Cannot run FDS setup check on a deck with zero &MESH records.")

    ranks = [int(r.params.get("MPI_PROCESS", 0)) for r in mesh_recs]
    n_procs = max(ranks) + 1

    chosen_fds, chosen_mpi = discover_fds_and_mpirun(fds_bin=fds_bin, mpirun_bin=mpirun_bin)
    chid = "fds_mesh_check"
    check_deck = prepare_setup_check_deck(deck_text, chid=chid)
    if t_end > 0.0:
        check_deck = check_deck.replace("&TIME T_END=0.0 /", f"&TIME T_END={t_end:.4f} /")

    with tempfile.TemporaryDirectory(prefix="fds_mesh_verify_") as tmpdir:
        deck_path = os.path.join(tmpdir, f"{chid}.fds")
        with open(deck_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(check_deck)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"

        if n_procs > 1:
            if chosen_mpi is None:
                raise RuntimeError(f"Deck uses {n_procs} MPI processes but no mpirun executable was found.")
            # Use --oversubscribe so 16-rank checks succeed on <16-core workstations
            cmd_str = (
                f'ulimit -s 65532 2>/dev/null || true; '
                f'"{chosen_mpi}" --oversubscribe -np {n_procs} "{chosen_fds}" "{chid}.fds"'
            )
        else:
            cmd_str = f'ulimit -s 65532 2>/dev/null || true; "{chosen_fds}" "{chid}.fds"'

        proc = subprocess.run(
            ["/bin/zsh", "-c", cmd_str],
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        combined_err = (proc.stdout or "") + "\n" + (proc.stderr or "")
        err_file = os.path.join(tmpdir, f"{chid}.err")
        if os.path.isfile(err_file):
            with open(err_file, "r", encoding="utf-8", errors="replace") as ef:
                combined_err += "\n" + ef.read()
        out_file = os.path.join(tmpdir, f"{chid}.out")
        out_tail = ""
        if os.path.isfile(out_file):
            with open(out_file, "r", encoding="utf-8", errors="replace") as of:
                out_tail = of.read()[-2000:]

        smv_exists = os.path.isfile(os.path.join(tmpdir, f"{chid}.smv"))
        has_error = (
            proc.returncode != 0
            or "ERROR(" in combined_err
            or "FDS was improperly set-up" in combined_err
            or not smv_exists
        )
        return {
            "passed": not has_error,
            "returncode": proc.returncode,
            "n_mpi_processes": n_procs,
            "n_meshes": len(mesh_recs),
            "fds_binary": chosen_fds,
            "mpirun_binary": chosen_mpi,
            "smv_generated": smv_exists,
            "stderr_summary": combined_err.strip()[-1500:],
            "out_tail": out_tail.strip()[-800:],
        }


def build_benchmark_fds_deck(
    building_name: str,
    meshes: list[dict[str, Any]],
    dx: float = 0.25,
    t_end: float = 0.0,
) -> str:
    """Export one of the 3 benchmark buildings (`atrium_mall_stair`, `l_warehouse_dock`,
    `twin_tunnel_crosspassage`) and its conformal 5-smooth mesh partition into a runnable `.fds` deck.
    """
    fire_specs: dict[str, tuple[str, list[int], float]] = {
        "atrium_mall_stair": ("Atrium Mall Concourse and Egress Stair", [56, 64, 44, 52, 0, 4], 5000.0),
        "l_warehouse_dock": ("L-Shaped High-Rack Warehouse and Loading Dock", [28, 36, 44, 52, 0, 4], 10000.0),
        "twin_tunnel_crosspassage": ("Twin Road Tunnel with Central Cross-Passage", [76, 84, 6, 14, 0, 4], 15000.0),
    }
    title, f_idx, q_kw = fire_specs.get(
        building_name,
        (f"Benchmark {building_name}", [meshes[0]["xb"][0], meshes[0]["xb"][0] + 4, meshes[0]["xb"][2], meshes[0]["xb"][2] + 4, 0, 4], 2500.0),
    )
    f_phys = [v * dx for v in f_idx]
    area = max((f_phys[1] - f_phys[0]) * (f_phys[3] - f_phys[2]), 1e-3)
    hrrpua = round(q_kw / area, 2)

    # Remap ranks contiguously 0..K-1 so mpirun -np K matches FDS READ_MESH ERROR(122)
    used_ranks = sorted({int(m["rank"]) for m in meshes})
    rmap = {rk: idx for idx, rk in enumerate(used_ranks)}
    remapped = sorted(
        [{**m, "rank": rmap[int(m["rank"])]} for m in meshes],
        key=lambda m: (m["rank"], m["xb"]),
    )
    tot_cells = sum(int(m["ijk"][0]) * int(m["ijk"][1]) * int(m["ijk"][2]) for m in remapped)
    hdr = (
        f"Conformal 5-Smooth FDS Partition for {building_name}: "
        f"{len(remapped)} meshes, {tot_cells} total cells across {len(used_ranks)} MPI ranks (dx={dx} m)"
    )
    mesh_str = format_fds_mesh_lines(remapped, origin=(0.0, 0.0, 0.0), dx=dx, check_mesh_alignment=True, header_comment=hdr)
    fxb_str = ",".join(_fmt_coord(v) for v in f_phys)

    lines = [
        f"&HEAD CHID='{building_name}', TITLE='{title}' /",
        f"&TIME T_END={_fmt_coord(t_end)} /",
        "&DUMP SMOKE3D=.TRUE. /",
        "",
        mesh_str,
        "",
        "&REAC FUEL='PROPANE', SOOT_YIELD=0.02 /",
        f"&SURF ID='DESIGN_FIRE', HRRPUA={_fmt_coord(hrrpua)}, COLOR='RED' /",
        f"&OBST XB={fxb_str}, SURF_IDS='DESIGN_FIRE','INERT','INERT' /",
        "&TAIL /",
        "",
    ]
    return "\n".join(lines)


def mesh_fds_deck(
    deck_text: str,
    mpi_ranks: int = 16,
    cli_fire_xbs: list[list[float]] | None = None,
    cli_fluid_xbs: list[list[float]] | None = None,
    cli_hrr_kw: float | None = None,
    cli_dx_fine: float | None = None,
    check_mesh_alignment: bool = True,
    tighten_zone_pres: bool = False,
    milp_time_limit: float = 2.5,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """End-to-end pre-processor converting an input `.fds` deck into a conformal 5-smooth
    multi-mesh `.fds` deck scheduled across `mpi_ranks` MPI processes.
    """
    records = parse_fds_namelists(deck_text)
    vox = build_deck_voxel_grid(
        records,
        cli_fire_xbs=cli_fire_xbs,
        cli_fluid_xbs=cli_fluid_xbs,
        cli_hrr_kw=cli_hrr_kw,
        cli_dx_fine=cli_dx_fine,
    )
    req = vox["req"]

    # Partition & balance; require_all_ranks=True ensures ranks 0..P_eff-1 are all populated for mpirun -np P_eff
    meshes, stats = partition_and_balance_building(
        req,
        n_ranks=mpi_ranks,
        require_all_ranks=False,
        milp_time_limit=milp_time_limit,
    )
    if len(meshes) >= mpi_ranks:
        used_r = len({int(m["rank"]) for m in meshes})
        if used_r < mpi_ranks:
            meshes, stats = balance_meshes(
                meshes,
                n_ranks=mpi_ranks,
                require_all_ranks=True,
                milp_time_limit=milp_time_limit,
            )

    # Validate 5-smoothness and alignment via build_mesh_graph
    for m in meshes:
        for d in m["ijk"]:
            ok, *_ = factor_5_smooth(int(d))
            if not ok:
                raise RuntimeError(f"Generated non-5-smooth mesh IJK={m['ijk']}")
    build_mesh_graph(meshes, check_alignment=True)

    has_2to1 = _has_2to1_interface(meshes)
    used_ranks = len({int(m["rank"]) for m in meshes})
    hdr_lines = [
        f"Generated by fds_deck_mesher.py: {len(meshes)} conformal 5-smooth meshes, "
        f"{stats['total_cells']} cells across {used_ranks} MPI ranks (base dx={_fmt_coord(vox['dx'])} m)",
    ]
    if vox["total_hrr_kw"] > 0.0:
        hdr_lines.append(
            f"Design fire Q={vox['total_hrr_kw']:.1f} kW, D*={vox['d_star']:.3f} m, "
            f"core D*/dx={vox['d_star_over_dx']:.1f}"
        )
    if vox["n_zones"] > 0 and has_2to1:
        hdr_lines.append(
            "NOTE (Source/pres.f90): Deck declares &ZONE across 2:1 mesh interfaces; consider "
            "&PRES VELOCITY_TOLERANCE / MAX_PRESSURE_ITERATIONS tightening or GLMAT/UGLMAT."
        )

    mesh_block = format_fds_mesh_lines(
        meshes,
        origin=vox["origin"],
        dx=vox["dx"],
        check_mesh_alignment=check_mesh_alignment,
        header_comment="\n".join(hdr_lines),
    )
    out_deck = inject_meshes_into_deck(
        deck_text,
        records,
        mesh_block,
        dx_fine=vox["dx"],
        tighten_zone_pres=tighten_zone_pres and has_2to1,
    )

    summary = {
        **stats,
        "mpi_ranks_used": used_ranks,
        "dx_fine": vox["dx"],
        "origin": vox["origin"],
        "lattice_shape": vox["shape"],
        "total_hrr_kw": vox["total_hrr_kw"],
        "d_star": vox["d_star"],
        "d_star_over_dx": vox["d_star_over_dx"],
        "has_2to1_interface": has_2to1,
    }
    return out_deck, meshes, summary


def _parse_xb_arg(raw: str) -> list[float]:
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 6:
        raise argparse.ArgumentTypeError(f"XB must have 6 comma-separated floats, got '{raw}'")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Conformal 5-smooth 3D &MESH pre-processor and 16-rank MPI balancer for PyroSim/FDS decks."
    )
    parser.add_argument("input_fds", nargs="?", help="Path to input .fds file")
    parser.add_argument("-o", "--output", help="Output .fds file path (default: <input>_meshed.fds)")
    parser.add_argument("--mpi-ranks", type=int, default=16, help="Target MPI process count (default: 16)")
    parser.add_argument("--dx-fine", type=float, default=None, help="Override 1x fire-core cell size dx (m)")
    parser.add_argument("--hrr-kw", type=float, default=None, help="Override design fire HRR Q_dot (kW)")
    parser.add_argument(
        "--fire-xb",
        type=_parse_xb_arg,
        action="append",
        default=None,
        help="Explicit fire ROI box x0,x1,y0,y1,z0,z1 (repeatable)",
    )
    parser.add_argument(
        "--fluid-xb",
        type=_parse_xb_arg,
        action="append",
        default=None,
        help="Explicit active fluid compartment box x0,x1,y0,y1,z0,z1 for void carving (repeatable)",
    )
    parser.add_argument(
        "--tighten-zone-pres",
        action="store_true",
        help="Inject tightened &PRES VELOCITY_TOLERANCE / MAX_PRESSURE_ITERATIONS when &ZONE spans 2:1 seams",
    )
    parser.add_argument(
        "--verify-fds",
        action="store_true",
        help="Run live MPI FDS T_END=0.0 + SMOKE3D=.TRUE. setup check on the generated deck",
    )
    parser.add_argument("--fds-bin", default=None, help="Optional explicit path to FDS binary")
    parser.add_argument("--mpirun-bin", default=None, help="Optional explicit path to mpirun binary")
    parser.add_argument("--milp-time", type=float, default=2.5, help="HiGHS MILP time limit (s)")
    parser.add_argument("--json-report", default=None, help="Optional path to write JSON meshing report")
    parser.add_argument(
        "--export-benchmarks-dir",
        default=None,
        help="Export candidates/best_meshes.json benchmark buildings as runnable .fds decks into directory",
    )
    parser.add_argument(
        "--candidates-json",
        default="candidates/best_meshes.json",
        help="Candidate JSON used with --export-benchmarks-dir (default: candidates/best_meshes.json)",
    )
    args = parser.parse_args()

    if args.export_benchmarks_dir:
        with open(args.candidates_json, "r", encoding="utf-8") as f:
            cand_data = json.load(f)
        os.makedirs(args.export_benchmarks_dir, exist_ok=True)
        for b_name, b_meshes in cand_data["geometries"].items():
            deck_str = build_benchmark_fds_deck(b_name, b_meshes, dx=0.25, t_end=0.0)
            out_p = os.path.join(args.export_benchmarks_dir, f"{b_name}.fds")
            with open(out_p, "w", encoding="utf-8", newline="\n") as outf:
                outf.write(deck_str)
            msg = f"Exported {out_p} ({len(b_meshes)} meshes)"
            if args.verify_fds:
                chk = run_fds_setup_check(deck_str, fds_bin=args.fds_bin, mpirun_bin=args.mpirun_bin)
                if not chk["passed"]:
                    raise RuntimeError(f"FDS setup check failed on {b_name}:\n{chk['stderr_summary']}")
                msg += f" -> FDS T_END=0 check PASSED ({chk['n_mpi_processes']} MPI ranks, .smv OK)"
            print(msg)
        if not args.input_fds:
            return

    if not args.input_fds:
        parser.error("Provide an input_fds path or --export-benchmarks-dir.")

    with open(args.input_fds, "r", encoding="utf-8") as f:
        in_text = f.read()

    out_deck, meshes, summary = mesh_fds_deck(
        in_text,
        mpi_ranks=args.mpi_ranks,
        cli_fire_xbs=args.fire_xb,
        cli_fluid_xbs=args.fluid_xb,
        cli_hrr_kw=args.hrr_kw,
        cli_dx_fine=args.dx_fine,
        tighten_zone_pres=args.tighten_zone_pres,
        milp_time_limit=args.milp_time,
    )

    out_path = args.output
    if not out_path:
        base, ext = os.path.splitext(args.input_fds)
        out_path = f"{base}_meshed{ext or '.fds'}"

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(out_deck)

    if args.verify_fds:
        chk = run_fds_setup_check(out_deck, fds_bin=args.fds_bin, mpirun_bin=args.mpirun_bin)
        summary["fds_setup_check"] = chk
        if not chk["passed"]:
            raise RuntimeError(f"FDS setup check failed on {out_path}:\n{chk['stderr_summary']}")

    if args.json_report:
        with open(args.json_report, "w", encoding="utf-8") as jf:
            json.dump({"summary": summary, "meshes": meshes}, jf, indent=2)

    print(
        json.dumps(
            {
                "output_fds": out_path,
                "n_meshes": summary["n_meshes"],
                "total_cells": summary["total_cells"],
                "mpi_ranks_used": summary["mpi_ranks_used"],
                "dx_fine": summary["dx_fine"],
                "d_star": round(summary["d_star"], 4),
                "d_star_over_dx": round(summary["d_star_over_dx"], 2),
                "step_cost": round(summary["step_cost"], 1),
                "fds_verified": summary.get("fds_setup_check", {}).get("passed", None),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
