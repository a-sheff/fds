#!/usr/bin/env python3
"""
Binary FDS Multi-Mesh Output Reader & Single-File Compressed ParaView VTKHDF v2.1 Exporter.

Parses FDS Smokeview metadata (.smv) and multi-mesh Fortran unformatted binary outputs:
  - .bf   (BNDF / BNDC boundary surface patches: ADIABATIC SURFACE TEMPERATURE,
           WALL TEMPERATURE, HEAT TRANSFER COEFFICIENT, NET HEAT FLUX / TOTAL HEAT FLUX, etc.)
  - .sf   (SLCF / SLCC 2D planar and 3D volumetric structured slices)
  - .prt5 (PART Lagrangian droplets / aerosols / particles across classes & meshes)

Consolidates fragmented per-mesh FDS outputs into single-file compressed ParaView VTKHDF v2.1
(.vtkhdf) archives with HDF5 byte-shuffle + gzip/lzf chunk compression, IEEE-754 float32
mantissa quantization, static-mesh deduplication, and transient /VTKHDF/Steps time indexing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np


# Orientation unit normal vectors (pointing from solid face into FDS gas cell, matching PA%IOR)
IOR_TO_NORMAL: Dict[int, Tuple[float, float, float]] = {
    1: (1.0, 0.0, 0.0),
    -1: (-1.0, 0.0, 0.0),
    2: (0.0, 1.0, 0.0),
    -2: (0.0, -1.0, 0.0),
    3: (0.0, 0.0, 1.0),
    -3: (0.0, 0.0, -1.0),
}


def sanitize_vtk_name(name: str) -> str:
    """Convert an FDS quantity label (e.g. 'TOTAL HEAT FLUX') into a clean VTK array name."""
    cleaned = name.strip().upper()
    if cleaned == "TOTAL HEAT FLUX":
        cleaned = "NET HEAT FLUX"
    out = []
    for ch in cleaned:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    res = "".join(out)
    while "__" in res:
        res = res.replace("__", "_")
    return res.strip("_") or "SCALAR"


def canonical_quantity_name(name: str) -> str:
    """Normalize FDS Smokeview quantity aliases (e.g. TOTAL HEAT FLUX <-> NET HEAT FLUX)."""
    q = " ".join(name.strip().upper().split())
    if q == "TOTAL HEAT FLUX":
        return "NET HEAT FLUX"
    return q


def quantize_float32(arr: np.ndarray, mantissa_bits: Optional[int] = 14) -> np.ndarray:
    """
    Quantize float32 mantissa bits for high-ratio byte-shuffled HDF5 chunk compression.

    Keeping 14 of 23 IEEE-754 float32 mantissa bits limits relative error to <= 2^-15 (~3.05e-5,
    < 0.03 K at 900 K) while zeroing trailing noisy mantissa bits so HDF5 shuffle + gzip/lzf
    achieves 5x-20x chunk compression on scientific fields.
    """
    f32 = np.asarray(arr, dtype=np.float32)
    if mantissa_bits is None or mantissa_bits >= 23 or f32.size == 0:
        return f32
    bits = int(max(6, min(22, mantissa_bits)))
    finite = np.isfinite(f32) & (f32 != 0.0)
    if not np.any(finite):
        return f32
    out = f32.copy()
    mant, exp = np.frexp(out[finite])
    scale = float(1 << bits)
    q_mant = np.round(mant * scale) / scale
    out[finite] = np.ldexp(q_mant, exp).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Data structures for parsed .smv and FDS binary files
# ---------------------------------------------------------------------------


@dataclass
class FDSMeshGrid:
    mesh_id: int
    label: str
    ibar: int
    jbar: int
    kbar: int
    pdim: Tuple[float, float, float, float, float, float]
    x: np.ndarray  # shape (ibar + 1,)
    y: np.ndarray  # shape (jbar + 1,)
    z: np.ndarray  # shape (kbar + 1,)
    obsts: List[Tuple[float, float, float, float, float, float]] = field(default_factory=list)


@dataclass
class SmvBndfEntry:
    mesh_id: int
    filename: str
    quantity: str
    short_name: str
    units: str
    cell_centered: bool


@dataclass
class SmvSlcfEntry:
    mesh_id: int
    filename: str
    quantity: str
    short_name: str
    units: str
    cell_centered: bool
    bounds: Tuple[int, int, int, int, int, int]  # (i1, i2, j1, j2, k1, k2)
    slcf_index: int = 0
    ior: int = 0


@dataclass
class SmvParticleClass:
    name: str
    quantities: List[Tuple[str, str, str]] = field(default_factory=list)  # (label, short, units)


@dataclass
class SmvPrt5Entry:
    mesh_id: int
    filename: str
    class_indices: List[int] = field(default_factory=list)


@dataclass
class FDSSmvCase:
    smv_path: Path
    root_dir: Path
    chid: str
    title: str
    fds_version: str
    nmeshes: int
    meshes: Dict[int, FDSMeshGrid]
    bndf_entries: List[SmvBndfEntry]
    slcf_entries: List[SmvSlcfEntry]
    particle_classes: List[SmvParticleClass]
    prt5_entries: List[SmvPrt5Entry]


# ---------------------------------------------------------------------------
# .smv Parser
# ---------------------------------------------------------------------------


def _read_trn_axis(lines: List[str], idx: int, n_expected: int) -> Tuple[np.ndarray, int]:
    """Parse a TRNX / TRNY / TRNZ block in an FDS .smv file."""
    n_deriv = int(lines[idx].strip().split()[0])
    idx += 1 + max(0, n_deriv)
    coords = np.zeros(n_expected + 1, dtype=np.float64)
    count = 0
    while idx < len(lines) and count < n_expected + 1:
        s = lines[idx].strip()
        idx += 1
        if not s:
            continue
        parts = s.split()
        if len(parts) >= 2:
            k = int(parts[0])
            val = float(parts[1])
            if 0 <= k <= n_expected:
                coords[k] = val
            count += 1
    return coords, idx


def parse_smv_file(smv_path: str | Path) -> FDSSmvCase:
    """Parse an FDS Smokeview (.smv) file for multi-mesh grids, BNDF, SLCF, and PRT5 records."""
    smv_file = Path(smv_path).resolve()
    if not smv_file.exists():
        raise FileNotFoundError(f"SMV file not found: {smv_file}")

    lines = smv_file.read_text(encoding="utf-8", errors="replace").splitlines()
    n_lines = len(lines)

    chid = smv_file.stem
    title = ""
    fds_version = ""
    nmeshes = 0
    meshes: Dict[int, FDSMeshGrid] = {}
    bndf_entries: List[SmvBndfEntry] = []
    slcf_entries: List[SmvSlcfEntry] = []
    particle_classes: List[SmvParticleClass] = []
    prt5_entries: List[SmvPrt5Entry] = []

    cur_mesh_id = 0
    cur_grid_dims = (0, 0, 0)
    cur_grid_label = ""
    cur_pdim = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    cur_x: Optional[np.ndarray] = None
    cur_y: Optional[np.ndarray] = None
    cur_z: Optional[np.ndarray] = None
    cur_obsts: List[Tuple[float, float, float, float, float, float]] = []

    def finalize_current_mesh() -> None:
        nonlocal cur_x, cur_y, cur_z, cur_obsts
        if cur_mesh_id > 0 and cur_x is not None and cur_y is not None and cur_z is not None:
            meshes[cur_mesh_id] = FDSMeshGrid(
                mesh_id=cur_mesh_id,
                label=cur_grid_label,
                ibar=cur_grid_dims[0],
                jbar=cur_grid_dims[1],
                kbar=cur_grid_dims[2],
                pdim=cur_pdim,
                x=cur_x,
                y=cur_y,
                z=cur_z,
                obsts=list(cur_obsts),
            )

    idx = 0
    while idx < n_lines:
        raw = lines[idx]
        stripped = raw.strip()
        idx += 1
        if not stripped:
            continue

        tokens = stripped.split()
        kw = tokens[0]

        if kw == "TITLE" and idx < n_lines:
            title = lines[idx].strip()
            idx += 1
        elif kw == "FDSVERSION" and idx < n_lines:
            fds_version = lines[idx].strip()
            idx += 1
        elif kw == "CHID" and idx < n_lines:
            chid = lines[idx].strip()
            idx += 1
        elif kw == "NMESHES" and idx < n_lines:
            nmeshes = int(lines[idx].strip().split()[0])
            idx += 1
        elif kw == "CLASS_OF_PARTICLES" and idx + 2 < n_lines:
            cls_name = lines[idx].strip()
            # idx+1 is RGB color, idx+2 is N_QUANTITIES
            nq = int(lines[idx + 2].strip().split()[0])
            idx += 3
            q_list: List[Tuple[str, str, str]] = []
            for _ in range(nq):
                if idx + 2 < n_lines:
                    q_label = lines[idx].strip()
                    q_short = lines[idx + 1].strip()
                    q_units = lines[idx + 2].strip()
                    q_list.append((q_label, q_short, q_units))
                    idx += 3
            particle_classes.append(SmvParticleClass(name=cls_name, quantities=q_list))
        elif kw == "GRID" and idx < n_lines:
            finalize_current_mesh()
            cur_mesh_id += 1
            cur_grid_label = tokens[1] if len(tokens) > 1 else f"MESH_{cur_mesh_id}"
            gparts = lines[idx].strip().split()
            idx += 1
            cur_grid_dims = (int(gparts[0]), int(gparts[1]), int(gparts[2]))
            cur_x = cur_y = cur_z = None
            cur_obsts = []
        elif kw == "PDIM" and idx < n_lines:
            pparts = [float(v) for v in lines[idx].strip().split()[:6]]
            idx += 1
            cur_pdim = (pparts[0], pparts[1], pparts[2], pparts[3], pparts[4], pparts[5])
        elif kw == "TRNX":
            cur_x, idx = _read_trn_axis(lines, idx, cur_grid_dims[0])
        elif kw == "TRNY":
            cur_y, idx = _read_trn_axis(lines, idx, cur_grid_dims[1])
        elif kw == "TRNZ":
            cur_z, idx = _read_trn_axis(lines, idx, cur_grid_dims[2])
        elif kw == "OBST" and idx < n_lines:
            nobst = int(lines[idx].strip().split()[0])
            idx += 1
            for _ in range(nobst):
                if idx < n_lines:
                    oparts = lines[idx].strip().split()
                    if len(oparts) >= 6:
                        cur_obsts.append(
                            (
                                float(oparts[0]),
                                float(oparts[1]),
                                float(oparts[2]),
                                float(oparts[3]),
                                float(oparts[4]),
                                float(oparts[5]),
                            )
                        )
                    idx += 1
            # Skip index lines for each OBST
            idx += nobst
        elif kw in ("BNDF", "BNDC") and idx + 3 < n_lines:
            m_id = int(tokens[1])
            fn = lines[idx].strip()
            qty = lines[idx + 1].strip()
            short = lines[idx + 2].strip()
            units = lines[idx + 3].strip()
            idx += 4
            bndf_entries.append(
                SmvBndfEntry(
                    mesh_id=m_id,
                    filename=fn,
                    quantity=qty,
                    short_name=short,
                    units=units,
                    cell_centered=(kw == "BNDC"),
                )
            )
        elif kw in ("SLCF", "SLCC") and idx + 3 < n_lines:
            m_id = int(tokens[1])
            # Example header: SLCC  1 # STRUCTURED &  0 10  6  6  0 10 !  1  1  2
            bounds = (0, 0, 0, 0, 0, 0)
            slcf_idx = 0
            cc_val = 1 if kw == "SLCC" else 0
            ior = 0
            if "&" in stripped:
                after_amp = stripped.split("&", 1)[1]
                if "!" in after_amp:
                    b_part, meta_part = after_amp.split("!", 1)
                    mparts = meta_part.strip().split()
                    if len(mparts) >= 1:
                        slcf_idx = int(mparts[0])
                    if len(mparts) >= 2:
                        cc_val = int(mparts[1])
                    if len(mparts) >= 3:
                        ior = int(mparts[2])
                else:
                    b_part = after_amp
                b_nums = [int(v) for v in b_part.strip().split()[:6]]
                if len(b_nums) == 6:
                    bounds = (b_nums[0], b_nums[1], b_nums[2], b_nums[3], b_nums[4], b_nums[5])
            fn = lines[idx].strip()
            qty = lines[idx + 1].strip()
            short = lines[idx + 2].strip()
            units = lines[idx + 3].strip()
            idx += 4
            slcf_entries.append(
                SmvSlcfEntry(
                    mesh_id=m_id,
                    filename=fn,
                    quantity=qty,
                    short_name=short,
                    units=units,
                    cell_centered=(kw == "SLCC" or cc_val == 1),
                    bounds=bounds,
                    slcf_index=slcf_idx,
                    ior=ior,
                )
            )
        elif kw == "PRT5" and idx + 1 < n_lines:
            m_id = int(tokens[1])
            fn = lines[idx].strip()
            n_cls = int(lines[idx + 1].strip().split()[0])
            idx += 2
            cls_ids: List[int] = []
            for _ in range(n_cls):
                if idx < n_lines:
                    cls_ids.append(int(lines[idx].strip().split()[0]))
                    idx += 1
            prt5_entries.append(SmvPrt5Entry(mesh_id=m_id, filename=fn, class_indices=cls_ids))

    finalize_current_mesh()
    if nmeshes == 0:
        nmeshes = len(meshes)

    return FDSSmvCase(
        smv_path=smv_file,
        root_dir=smv_file.parent,
        chid=chid,
        title=title,
        fds_version=fds_version,
        nmeshes=nmeshes,
        meshes=meshes,
        bndf_entries=bndf_entries,
        slcf_entries=slcf_entries,
        particle_classes=particle_classes,
        prt5_entries=prt5_entries,
    )


# ---------------------------------------------------------------------------
# Fortran Unformatted Sequential Binary Readers (.bf, .sf, .prt5)
# ---------------------------------------------------------------------------


def _detect_fortran_endian(f: BinaryIO, expected_first_len: Optional[int] = None) -> str:
    """Detect little-endian ('<') vs big-endian ('>') from the first 4-byte Fortran record header."""
    pos = f.tell()
    hdr = f.read(4)
    f.seek(pos)
    if len(hdr) < 4:
        return "<"
    le_val = struct.unpack("<i", hdr)[0]
    be_val = struct.unpack(">i", hdr)[0]
    if expected_first_len is not None:
        if le_val == expected_first_len:
            return "<"
        if be_val == expected_first_len:
            return ">"
    if 0 <= le_val < 100_000_000:
        return "<"
    if 0 <= be_val < 100_000_000:
        return ">"
    return "<"


def _read_fortran_record(f: BinaryIO, endian: str = "<") -> Optional[bytes]:
    """Read one Fortran sequential unformatted record; returns None on clean EOF or partial write."""
    hdr = f.read(4)
    if len(hdr) < 4:
        return None
    rec_len = struct.unpack(f"{endian}i", hdr)[0]
    if rec_len < 0:
        return None
    payload = f.read(rec_len)
    if len(payload) < rec_len:
        return None
    ftr = f.read(4)
    if len(ftr) < 4:
        return None
    ftr_len = struct.unpack(f"{endian}i", ftr)[0]
    if ftr_len != rec_len:
        raise ValueError(f"Corrupt Fortran record marker: header={rec_len}, footer={ftr_len}")
    return payload


def read_bf_binary(filepath: str | Path) -> Dict[str, Any]:
    """
    Read an FDS Fortran unformatted boundary file (.bf).

    Returns a dictionary containing:
      - quantity, short_name, units
      - patches: list of 9-tuples (i1, i2, j1, j2, k1, k2, ior, obst_index, mesh_index)
      - times: float32 array of shape (NSteps,)
      - patch_data: list (len=n_patches) of float32 arrays of shape (NSteps, nN_nodes, nL_nodes)
        Note: for CELL_CENTERED=.TRUE. (BNDC), valid cell values occupy [:, :-1, :-1],
        because FDS DUMP_BNDF writes ((PP(L,N), L=L1,L2+1), N=N1,N2+1) with ambient padding
        in the final row and column.
    """
    path = Path(filepath)
    with path.open("rb") as f:
        endian = _detect_fortran_endian(f, expected_first_len=30)
        r_qty = _read_fortran_record(f, endian)
        r_bar = _read_fortran_record(f, endian)
        r_uni = _read_fortran_record(f, endian)
        r_np = _read_fortran_record(f, endian)
        if r_qty is None or r_bar is None or r_uni is None or r_np is None:
            raise ValueError(f"Incomplete .bf header in {path}")

        quantity = r_qty.decode("ascii", errors="replace").strip()
        short_name = r_bar.decode("ascii", errors="replace").strip()
        units = r_uni.decode("ascii", errors="replace").strip()
        n_patches = struct.unpack(f"{endian}i", r_np)[0]

        patches: List[Tuple[int, int, int, int, int, int, int, int, int]] = []
        dims: List[Tuple[int, int]] = []
        for _ in range(n_patches):
            rec = _read_fortran_record(f, endian)
            if rec is None:
                raise ValueError(f"Incomplete patch table in {path}")
            vals = struct.unpack(f"{endian}{len(rec)//4}i", rec)
            p9 = (
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                vals[5],
                vals[6],
                vals[7] if len(vals) > 7 else 0,
                vals[8] if len(vals) > 8 else 1,
            )
            patches.append(p9)
            aior = abs(p9[6])
            if aior == 1:
                nL, nN = (p9[3] - p9[2] + 1), (p9[5] - p9[4] + 1)
            elif aior == 2:
                nL, nN = (p9[1] - p9[0] + 1), (p9[5] - p9[4] + 1)
            else:
                nL, nN = (p9[1] - p9[0] + 1), (p9[3] - p9[2] + 1)
            dims.append((nL, nN))

        times: List[float] = []
        per_patch_steps: List[List[np.ndarray]] = [[] for _ in range(n_patches)]

        while True:
            t_rec = _read_fortran_record(f, endian)
            if t_rec is None:
                break
            t_val = struct.unpack(f"{endian}f", t_rec)[0]
            step_arrays: List[np.ndarray] = []
            complete = True
            for ip in range(n_patches):
                p_rec = _read_fortran_record(f, endian)
                if p_rec is None:
                    complete = False
                    break
                nL, nN = dims[ip]
                # Fortran writes ((PP(L,N), L=...), N=...), so L varies fastest -> reshape (nN, nL) in C order
                arr = np.frombuffer(p_rec, dtype=f"{endian}f4").astype(np.float32, copy=True).reshape((nN, nL))
                step_arrays.append(arr)
            if not complete:
                break
            times.append(t_val)
            for ip in range(n_patches):
                per_patch_steps[ip].append(step_arrays[ip])

    stacked = [
        np.stack(per_patch_steps[ip], axis=0) if times else np.zeros((0, dims[ip][1], dims[ip][0]), dtype=np.float32)
        for ip in range(n_patches)
    ]
    return {
        "quantity": quantity,
        "canonical_quantity": canonical_quantity_name(quantity),
        "short_name": short_name,
        "units": units,
        "patches": patches,
        "times": np.asarray(times, dtype=np.float32),
        "patch_data": stacked,
    }


def read_sf_binary(filepath: str | Path) -> Dict[str, Any]:
    """
    Read an FDS Fortran unformatted slice file (.sf).

    Returns:
      - quantity, short_name, units
      - bounds: (i1, i2, j1, j2, k1, k2)
      - times: float32 array (NSteps,)
      - data: float32 array (NSteps, nk, nj, ni) where ni=i2-i1+1, nj=j2-j1+1, nk=k2-k1+1
    """
    path = Path(filepath)
    with path.open("rb") as f:
        endian = _detect_fortran_endian(f, expected_first_len=30)
        r_qty = _read_fortran_record(f, endian)
        r_bar = _read_fortran_record(f, endian)
        r_uni = _read_fortran_record(f, endian)
        r_ijk = _read_fortran_record(f, endian)
        if r_qty is None or r_bar is None or r_uni is None or r_ijk is None:
            raise ValueError(f"Incomplete .sf header in {path}")

        quantity = r_qty.decode("ascii", errors="replace").strip()
        short_name = r_bar.decode("ascii", errors="replace").strip()
        units = r_uni.decode("ascii", errors="replace").strip()
        i1, i2, j1, j2, k1, k2 = struct.unpack(f"{endian}6i", r_ijk)
        ni, nj, nk = (i2 - i1 + 1), (j2 - j1 + 1), (k2 - k1 + 1)

        times: List[float] = []
        frames: List[np.ndarray] = []
        while True:
            t_rec = _read_fortran_record(f, endian)
            if t_rec is None:
                break
            q_rec = _read_fortran_record(f, endian)
            if q_rec is None:
                break
            t_val = struct.unpack(f"{endian}f", t_rec)[0]
            # Fortran (((QQ(I,J,K), I=I1,I2), J=J1,J2), K=K1,K2) -> C order (nk, nj, ni)
            arr = np.frombuffer(q_rec, dtype=f"{endian}f4").astype(np.float32, copy=True).reshape((nk, nj, ni))
            times.append(t_val)
            frames.append(arr)

    data = np.stack(frames, axis=0) if frames else np.zeros((0, nk, nj, ni), dtype=np.float32)
    return {
        "quantity": quantity,
        "canonical_quantity": canonical_quantity_name(quantity),
        "short_name": short_name,
        "units": units,
        "bounds": (i1, i2, j1, j2, k1, k2),
        "times": np.asarray(times, dtype=np.float32),
        "data": data,
    }


def read_prt5_binary(filepath: str | Path) -> Dict[str, Any]:
    """
    Read an FDS Fortran unformatted Lagrangian particle file (.prt5).

    Returns:
      - fds_version_int, n_classes
      - classes: list of dicts {'n_quantities': int, 'quantities': [(label, units), ...]}
      - times: float32 array (NSteps,)
      - steps: list (len=NSteps) of per-class dicts {'xyz': (N,3), 'tags': (N,), 'qp': (N, nq)}
    """
    path = Path(filepath)
    with path.open("rb") as f:
        endian = _detect_fortran_endian(f, expected_first_len=4)
        r_one = _read_fortran_record(f, endian)
        if r_one is None:
            raise ValueError(f"Empty .prt5 file: {path}")
        one_val = struct.unpack(f"{endian}i", r_one)[0]
        if one_val != 1:
            endian = ">" if endian == "<" else "<"
        r_ver = _read_fortran_record(f, endian)
        r_ncls = _read_fortran_record(f, endian)
        if r_ver is None or r_ncls is None:
            raise ValueError(f"Incomplete .prt5 header: {path}")
        ver_int = struct.unpack(f"{endian}i", r_ver)[0]
        n_classes = struct.unpack(f"{endian}i", r_ncls)[0]

        classes_meta: List[Dict[str, Any]] = []
        for _ in range(n_classes):
            r_nq = _read_fortran_record(f, endian)
            if r_nq is None:
                raise ValueError(f"Incomplete .prt5 class metadata: {path}")
            nq, _ = struct.unpack(f"{endian}2i", r_nq)
            q_meta: List[Tuple[str, str]] = []
            for _ in range(nq):
                ql = _read_fortran_record(f, endian)
                qu = _read_fortran_record(f, endian)
                if ql is None or qu is None:
                    raise ValueError(f"Incomplete .prt5 quantity header: {path}")
                q_meta.append(
                    (
                        ql.decode("ascii", errors="replace").strip(),
                        qu.decode("ascii", errors="replace").strip(),
                    )
                )
            classes_meta.append({"n_quantities": nq, "quantities": q_meta})

        times: List[float] = []
        steps: List[List[Dict[str, np.ndarray]]] = []
        while True:
            t_rec = _read_fortran_record(f, endian)
            if t_rec is None:
                break
            t_val = struct.unpack(f"{endian}f", t_rec)[0]
            step_classes: List[Dict[str, np.ndarray]] = []
            complete = True
            for ic in range(n_classes):
                nq = classes_meta[ic]["n_quantities"]
                r_np = _read_fortran_record(f, endian)
                r_xyz = _read_fortran_record(f, endian)
                r_tag = _read_fortran_record(f, endian)
                if r_np is None or r_xyz is None or r_tag is None:
                    complete = False
                    break
                nplim = struct.unpack(f"{endian}i", r_np)[0]
                if nq > 0:
                    r_qp = _read_fortran_record(f, endian)
                    if r_qp is None:
                        complete = False
                        break
                else:
                    r_qp = b""

                if nplim > 0:
                    xyz_flat = np.frombuffer(r_xyz, dtype=f"{endian}f4").astype(np.float32, copy=True)
                    xyz = xyz_flat.reshape((3, nplim)).T.copy()
                    tags = np.frombuffer(r_tag, dtype=f"{endian}i4").astype(np.int32, copy=True)
                    if nq > 0:
                        qp = (
                            np.frombuffer(r_qp, dtype=f"{endian}f4")
                            .astype(np.float32, copy=True)
                            .reshape((nq, nplim))
                            .T.copy()
                        )
                    else:
                        qp = np.zeros((nplim, 0), dtype=np.float32)
                else:
                    xyz = np.zeros((0, 3), dtype=np.float32)
                    tags = np.zeros((0,), dtype=np.int32)
                    qp = np.zeros((0, nq), dtype=np.float32)
                step_classes.append({"xyz": xyz, "tags": tags, "qp": qp})
            if not complete:
                break
            times.append(t_val)
            steps.append(step_classes)

    return {
        "fds_version_int": ver_int,
        "n_classes": n_classes,
        "classes": classes_meta,
        "times": np.asarray(times, dtype=np.float32),
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# HDF5 Chunked Compression Helper & VTKHDF v2.1 Writers
# ---------------------------------------------------------------------------


def _write_h5_dataset(
    group: h5py.Group,
    name: str,
    data: np.ndarray,
    compression: Optional[str] = "gzip",
    compression_opts: int = 6,
    min_compress_bytes: int = 256,
) -> h5py.Dataset:
    """Create an HDF5 dataset using byte-shuffle + chunk compression for non-trivial arrays."""
    arr = np.asarray(data)
    if compression is None or arr.size == 0 or arr.nbytes < min_compress_bytes:
        return group.create_dataset(name, data=arr)

    # Choose cache-friendly chunk dimensions
    if arr.ndim == 1:
        chunk_shape = (min(arr.shape[0], 65536),)
    elif arr.ndim == 2:
        c0 = min(arr.shape[0], max(1, 65536 // max(1, arr.shape[1])))
        chunk_shape = (c0, arr.shape[1])
    elif arr.ndim == 4:
        # Temporal ImageData (NSteps, NZ, NY, NX): chunk across time + spatial blocks
        c0 = min(arr.shape[0], 16)
        chunk_shape = (c0, arr.shape[1], arr.shape[2], arr.shape[3])
    else:
        chunk_shape = tuple(min(s, 64) for s in arr.shape)

    kwargs: Dict[str, Any] = {
        "chunks": chunk_shape,
        "shuffle": True,
        "compression": compression,
    }
    if compression == "gzip":
        kwargs["compression_opts"] = int(compression_opts)
    return group.create_dataset(name, data=arr, **kwargs)


def _create_empty_poly_group(root: h5py.Group, name: str, n_steps_geom: int = 1) -> None:
    """Create an empty Vertices / Lines / Polygons / Strips group compliant with VTKHDF PolyData."""
    g = root.create_group(name)
    g.create_dataset("NumberOfCells", data=np.zeros((n_steps_geom,), dtype=np.int64))
    g.create_dataset("NumberOfConnectivityIds", data=np.zeros((n_steps_geom,), dtype=np.int64))
    g.create_dataset("Connectivity", data=np.zeros((0,), dtype=np.int64))
    g.create_dataset("Offsets", data=np.zeros((n_steps_geom,), dtype=np.int64))


def build_patch_quad_geometry(
    mesh: FDSMeshGrid,
    patch: Tuple[int, int, int, int, int, int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build deduplicated 3D quad vertices, local quad connectivity (n_cells, 4), and cell centers
    for one BNDF patch using exact mesh TRNX/TRNY/TRNZ coordinates.

    Quad winding is oriented so right-hand-rule normal matches PA%IOR.
    """
    i1, i2, j1, j2, k1, k2, ior = patch[:7]
    xs = mesh.x[i1 : i2 + 1]
    ys = mesh.y[j1 : j2 + 1]
    zs = mesh.z[k1 : k2 + 1]

    aior = abs(ior)
    if aior == 1:
        # L = Y (j1..j2), N = Z (k1..k2), X = const
        L_coords, N_coords = ys, zs
        nL, nN = len(L_coords), len(N_coords)
        LL, NN = np.meshgrid(L_coords, N_coords, indexing="xy")  # shape (nN, nL)
        XX = np.full_like(LL, xs[0])
        pts = np.column_stack([XX.ravel(), LL.ravel(), NN.ravel()]).astype(np.float32)
        flip = ior < 0
    elif aior == 2:
        # L = X (i1..i2), N = Z (k1..k2), Y = const; e_x x e_z = -e_y -> flip when ior > 0
        L_coords, N_coords = xs, zs
        nL, nN = len(L_coords), len(N_coords)
        LL, NN = np.meshgrid(L_coords, N_coords, indexing="xy")
        YY = np.full_like(LL, ys[0])
        pts = np.column_stack([LL.ravel(), YY.ravel(), NN.ravel()]).astype(np.float32)
        flip = ior > 0
    else:
        # L = X (i1..i2), N = Y (j1..j2), Z = const; e_x x e_y = +e_z -> flip when ior < 0
        L_coords, N_coords = xs, ys
        nL, nN = len(L_coords), len(N_coords)
        LL, NN = np.meshgrid(L_coords, N_coords, indexing="xy")
        ZZ = np.full_like(LL, zs[0])
        pts = np.column_stack([LL.ravel(), NN.ravel(), ZZ.ravel()]).astype(np.float32)
        flip = ior < 0

    n_cells_L = max(0, nL - 1)
    n_cells_N = max(0, nN - 1)
    if n_cells_L == 0 or n_cells_N == 0:
        return pts, np.zeros((0, 4), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)

    ll_idx, nn_idx = np.meshgrid(np.arange(n_cells_L), np.arange(n_cells_N), indexing="xy")
    v00 = (nn_idx * nL + ll_idx).ravel()
    v10 = (nn_idx * nL + (ll_idx + 1)).ravel()
    v11 = ((nn_idx + 1) * nL + (ll_idx + 1)).ravel()
    v01 = ((nn_idx + 1) * nL + ll_idx).ravel()

    if flip:
        quads = np.column_stack([v00, v01, v11, v10]).astype(np.int64)
    else:
        quads = np.column_stack([v00, v10, v11, v01]).astype(np.int64)

    centers = pts[quads].mean(axis=1).astype(np.float32)
    return pts, quads, centers


def extract_consolidated_bndf(case: FDSSmvCase) -> Dict[str, Any]:
    """
    Parse and consolidate all multi-mesh .bf boundary files in an FDS case onto a single
    global surface mesh with aligned time steps and directional patch metadata.
    """
    if not case.bndf_entries:
        raise ValueError(f"No BNDF/BNDC entries found in {case.smv_path}")

    # Group BNDF entries by mesh_id and canonical quantity
    by_mesh: Dict[int, Dict[str, Tuple[SmvBndfEntry, Dict[str, Any]]]] = {}
    all_quantities: List[str] = []
    units_map: Dict[str, str] = {}
    reference_times: Optional[np.ndarray] = None

    for entry in case.bndf_entries:
        bf_path = case.root_dir / entry.filename
        if not bf_path.exists():
            continue
        parsed = read_bf_binary(bf_path)
        cqty = parsed["canonical_quantity"]
        if cqty not in all_quantities:
            all_quantities.append(cqty)
            units_map[cqty] = parsed["units"]
        by_mesh.setdefault(entry.mesh_id, {})[cqty] = (entry, parsed)
        if reference_times is None or len(parsed["times"]) < len(reference_times):
            reference_times = parsed["times"]

    if not by_mesh or reference_times is None or len(reference_times) == 0:
        raise ValueError(f"No readable .bf data with valid timesteps found for {case.smv_path}")

    n_steps = len(reference_times)
    times = reference_times[:n_steps].astype(np.float32)

    pts_list: List[np.ndarray] = []
    quads_list: List[np.ndarray] = []
    centers_list: List[np.ndarray] = []
    ior_list: List[np.ndarray] = []
    mesh_id_list: List[np.ndarray] = []
    obst_id_list: List[np.ndarray] = []

    qty_cell_blocks: Dict[str, List[np.ndarray]] = {q: [] for q in all_quantities}
    pt_offset = 0

    for mesh_id in sorted(by_mesh.keys()):
        mesh_grid = case.meshes[mesh_id]
        mesh_qdict = by_mesh[mesh_id]
        first_entry, first_bf = next(iter(mesh_qdict.values()))
        patches = first_bf["patches"]

        for ip, patch in enumerate(patches):
            pts, quads, centers = build_patch_quad_geometry(mesh_grid, patch)
            n_cells = quads.shape[0]
            if n_cells == 0:
                continue

            pts_list.append(pts)
            quads_list.append(quads + pt_offset)
            centers_list.append(centers)
            pt_offset += pts.shape[0]

            ior_list.append(np.full(n_cells, patch[6], dtype=np.int32))
            mesh_id_list.append(np.full(n_cells, mesh_id, dtype=np.int32))
            obst_id_list.append(np.full(n_cells, patch[7], dtype=np.int32))

            for q in all_quantities:
                if q in mesh_qdict:
                    q_entry, q_bf = mesh_qdict[q]
                    raw = q_bf["patch_data"][ip][:n_steps]  # (n_steps, nN, nL)
                    if q_entry.cell_centered:
                        # Valid cell-centered values are in [:, :-1, :-1]
                        cvals = raw[:, :-1, :-1].reshape(n_steps, n_cells)
                    else:
                        # Vertex values: average 4 corners per quad cell
                        cvals = (
                            0.25
                            * (raw[:, :-1, :-1] + raw[:, :-1, 1:] + raw[:, 1:, 1:] + raw[:, 1:, :-1])
                        ).reshape(n_steps, n_cells)
                else:
                    cvals = np.zeros((n_steps, n_cells), dtype=np.float32)
                qty_cell_blocks[q].append(cvals.astype(np.float32))

    points = np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float32)
    quads_all = np.vstack(quads_list) if quads_list else np.zeros((0, 4), dtype=np.int64)
    centers_all = np.vstack(centers_list) if centers_list else np.zeros((0, 3), dtype=np.float32)
    iors_all = np.concatenate(ior_list) if ior_list else np.zeros((0,), dtype=np.int32)
    mesh_ids_all = np.concatenate(mesh_id_list) if mesh_id_list else np.zeros((0,), dtype=np.int32)
    obst_ids_all = np.concatenate(obst_id_list) if obst_id_list else np.zeros((0,), dtype=np.int32)

    normals_all = np.zeros((len(iors_all), 3), dtype=np.float32)
    for ior_val, nvec in IOR_TO_NORMAL.items():
        mask = iors_all == ior_val
        if np.any(mask):
            normals_all[mask] = nvec

    cell_fields: Dict[str, np.ndarray] = {}
    for q in all_quantities:
        if qty_cell_blocks[q]:
            # Concatenate across patches -> (n_steps, total_cells)
            cell_fields[q] = np.concatenate(qty_cell_blocks[q], axis=1).astype(np.float32)
        else:
            cell_fields[q] = np.zeros((n_steps, 0), dtype=np.float32)

    return {
        "times": times,
        "points": points,
        "quads": quads_all,
        "cell_centers": centers_all,
        "iors": iors_all,
        "normals": normals_all,
        "mesh_ids": mesh_ids_all,
        "obst_ids": obst_ids_all,
        "fields": cell_fields,
        "units": units_map,
    }


def export_bndf_to_vtkhdf(
    case: FDSSmvCase,
    output_path: str | Path,
    compression: Optional[str] = "gzip",
    compression_opts: int = 9,
    mantissa_bits: Optional[int] = 14,
) -> Dict[str, Any]:
    """
    Export all multi-mesh FDS .bf boundary quantities into a single compressed ParaView
    VTKHDF v2.1 PolyData file with static surface topology and transient Steps indexing.
    """
    t0 = time.perf_counter()
    bndf = extract_consolidated_bndf(case)
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    times = bndf["times"]
    points = bndf["points"]
    quads = bndf["quads"]
    n_steps = int(len(times))
    n_pts = int(points.shape[0])
    n_cells = int(quads.shape[0])

    conn = quads.ravel().astype(np.int64)
    offsets = (np.arange(n_cells + 1, dtype=np.int64) * 4)

    max_quant_abs_err: Dict[str, float] = {}

    with h5py.File(out_file, "w") as f:
        root = f.create_group("VTKHDF")
        root.attrs["Version"] = np.array([2, 1], dtype=np.int64)
        root.attrs.create("Type", np.bytes_("PolyData"))
        root.attrs.create("FDS_CHID", np.bytes_(case.chid.encode("ascii", errors="ignore")))

        root.create_dataset("NumberOfPoints", data=np.array([n_pts], dtype=np.int64))
        _write_h5_dataset(root, "Points", points, compression=compression, compression_opts=compression_opts)

        _create_empty_poly_group(root, "Vertices", 1)
        _create_empty_poly_group(root, "Lines", 1)
        _create_empty_poly_group(root, "Strips", 1)

        pg = root.create_group("Polygons")
        pg.create_dataset("NumberOfCells", data=np.array([n_cells], dtype=np.int64))
        pg.create_dataset("NumberOfConnectivityIds", data=np.array([conn.size], dtype=np.int64))
        _write_h5_dataset(pg, "Connectivity", conn, compression=compression, compression_opts=compression_opts)
        _write_h5_dataset(pg, "Offsets", offsets, compression=compression, compression_opts=compression_opts)

        root.create_group("PointData")
        cd = root.create_group("CellData")
        fd = root.create_group("FieldData")

        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = np.int64(n_steps)
        steps.create_dataset("Values", data=times.astype(np.float32))
        steps.create_dataset("PartOffsets", data=np.zeros((n_steps,), dtype=np.int64))
        steps.create_dataset("NumberOfParts", data=np.ones((n_steps,), dtype=np.int64))
        steps.create_dataset("PointOffsets", data=np.zeros((n_steps,), dtype=np.int64))
        steps.create_dataset("CellOffsets", data=np.zeros((n_steps, 4), dtype=np.int64))
        steps.create_dataset("ConnectivityIdOffsets", data=np.zeros((n_steps, 4), dtype=np.int64))
        steps.create_group("PointDataOffsets")
        cdo = steps.create_group("CellDataOffsets")
        steps.create_group("FieldDataOffsets")

        step_cell_offsets = (np.arange(n_steps, dtype=np.int64) * n_cells)

        for q_name, arr_2d in bndf["fields"].items():
            vtk_name = sanitize_vtk_name(q_name)
            flat_raw = arr_2d.ravel().astype(np.float32)
            flat_q = quantize_float32(flat_raw, mantissa_bits=mantissa_bits)
            max_quant_abs_err[vtk_name] = float(np.max(np.abs(flat_raw - flat_q))) if flat_raw.size else 0.0
            ds = _write_h5_dataset(cd, vtk_name, flat_q, compression=compression, compression_opts=compression_opts)
            ds.attrs.create("Units", np.bytes_(bndf["units"].get(q_name, "").encode("ascii", errors="ignore")))
            cdo.create_dataset(vtk_name, data=step_cell_offsets)

        # Static patch metadata arrays (stored once with offset 0 for every step)
        zero_offsets = np.zeros((n_steps,), dtype=np.int64)
        for m_name, m_arr in [
            ("PATCH_IOR", bndf["iors"]),
            ("MESH_ID", bndf["mesh_ids"]),
            ("OBST_INDEX", bndf["obst_ids"]),
        ]:
            _write_h5_dataset(cd, m_name, m_arr, compression=compression, compression_opts=compression_opts)
            cdo.create_dataset(m_name, data=zero_offsets)

    elapsed = time.perf_counter() - t0
    compliance = inspect_vtkhdf_compliance(out_file)
    return {
        "vtkhdf_path": str(out_file),
        "type": "PolyData",
        "modality": "BNDF",
        "n_steps": n_steps,
        "n_points": n_pts,
        "n_cells": n_cells,
        "quantities": list(bndf["fields"].keys()),
        "max_quantization_abs_error": max_quant_abs_err,
        "export_wall_time_s": elapsed,
        **compliance,
    }


def export_slcf_imagedata_to_vtkhdf(
    case: FDSSmvCase,
    output_path: str | Path,
    compression: Optional[str] = "gzip",
    compression_opts: int = 9,
    mantissa_bits: Optional[int] = 14,
) -> Dict[str, Any]:
    """
    Stitch multi-mesh volumetric (3D) or co-planar (2D) structured FDS .sf slices onto a
    unified global Cartesian lattice and export a single compressed ParaView VTKHDF v2.1
    ImageData file (4D arrays [NSteps, NZ, NY, NX] with transient Steps indexing).
    """
    t0 = time.perf_counter()
    if not case.slcf_entries:
        raise ValueError(f"No SLCF/SLCC entries found in {case.smv_path}")

    # Prefer 3D volumetric slices across meshes; fallback to largest co-planar 2D slice group
    parsed_entries: List[Tuple[SmvSlcfEntry, Dict[str, Any]]] = []
    for entry in case.slcf_entries:
        sf_path = case.root_dir / entry.filename
        if sf_path.exists():
            parsed_entries.append((entry, read_sf_binary(sf_path)))

    if not parsed_entries:
        raise ValueError(f"No readable .sf files found for {case.smv_path}")

    vol_entries = [
        (e, d)
        for (e, d) in parsed_entries
        if (d["bounds"][1] > d["bounds"][0])
        and (d["bounds"][3] > d["bounds"][2])
        and (d["bounds"][5] > d["bounds"][4])
    ]

    if vol_entries:
        selected = vol_entries
    else:
        # Group 2D slices by normal axis & physical plane coordinate
        groups: Dict[Tuple[int, float], List[Tuple[SmvSlcfEntry, Dict[str, Any]]]] = {}
        for e, d in parsed_entries:
            m = case.meshes[e.mesh_id]
            i1, i2, j1, j2, k1, k2 = d["bounds"]
            if i1 == i2:
                key = (1, round(float(m.x[i1]), 5))
            elif j1 == j2:
                key = (2, round(float(m.y[j1]), 5))
            else:
                key = (3, round(float(m.z[k1]), 5))
            groups.setdefault(key, []).append((e, d))
        selected = max(groups.values(), key=len)

    # Determine global grid spacing and cell-center / node lattice coordinates across selected meshes
    n_steps = min(len(d["times"]) for _, d in selected)
    times = selected[0][1]["times"][:n_steps].astype(np.float32)

    all_xc: List[np.ndarray] = []
    all_yc: List[np.ndarray] = []
    all_zc: List[np.ndarray] = []

    block_coords: List[Tuple[SmvSlcfEntry, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []
    for e, d in selected:
        m = case.meshes[e.mesh_id]
        i1, i2, j1, j2, k1, k2 = d["bounds"]
        if e.cell_centered:
            xc = 0.5 * (m.x[i1:i2] + m.x[i1 + 1 : i2 + 1]) if i2 > i1 else np.array([m.x[i1]])
            yc = 0.5 * (m.y[j1:j2] + m.y[j1 + 1 : j2 + 1]) if j2 > j1 else np.array([m.y[j1]])
            zc = 0.5 * (m.z[k1:k2] + m.z[k1 + 1 : k2 + 1]) if k2 > k1 else np.array([m.z[k1]])
        else:
            xc = m.x[i1 : i2 + 1]
            yc = m.y[j1 : j2 + 1]
            zc = m.z[k1 : k2 + 1]
        all_xc.append(xc)
        all_yc.append(yc)
        all_zc.append(zc)
        block_coords.append((e, d, xc, yc, zc))

    gx = np.unique(np.round(np.concatenate(all_xc), 6))
    gy = np.unique(np.round(np.concatenate(all_yc), 6))
    gz = np.unique(np.round(np.concatenate(all_zc), 6))

    dx = float(np.min(np.diff(gx))) if len(gx) > 1 else 0.1
    dy = float(np.min(np.diff(gy))) if len(gy) > 1 else 0.1
    dz = float(np.min(np.diff(gz))) if len(gz) > 1 else 0.1

    nx = int(round((gx[-1] - gx[0]) / dx)) + 1 if len(gx) > 1 else 1
    ny = int(round((gy[-1] - gy[0]) / dy)) + 1 if len(gy) > 1 else 1
    nz = int(round((gz[-1] - gz[0]) / dz)) + 1 if len(gz) > 1 else 1

    origin = np.array([float(gx[0]), float(gy[0]), float(gz[0])], dtype=np.float64)
    spacing = np.array([dx, dy, dz], dtype=np.float64)
    gx_full = origin[0] + np.arange(nx, dtype=np.float64) * dx
    gy_full = origin[1] + np.arange(ny, dtype=np.float64) * dy
    gz_full = origin[2] + np.arange(nz, dtype=np.float64) * dz

    # Assemble stitched 4D field arrays (NSteps, nz, ny, nx) per quantity
    quantities: List[str] = []
    units_map: Dict[str, str] = {}
    for _, d, _, _, _ in block_coords:
        cq = d["canonical_quantity"]
        if cq not in quantities:
            quantities.append(cq)
            units_map[cq] = d["units"]

    fields_4d: Dict[str, np.ndarray] = {
        q: np.full((n_steps, nz, ny, nx), np.nan, dtype=np.float32) for q in quantities
    }

    # Write coarser meshes first so finer meshes overwrite overlap cleanly while coarse regions upsample completely
    def _block_cell_vol(item: Tuple[SmvSlcfEntry, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]) -> float:
        bx, by, bz = item[2], item[3], item[4]
        dbx = float(np.median(np.diff(bx))) if len(bx) > 1 else dx
        dby = float(np.median(np.diff(by))) if len(by) > 1 else dy
        dbz = float(np.median(np.diff(bz))) if len(bz) > 1 else dz
        return dbx * dby * dbz

    for e, d, xc, yc, zc in sorted(block_coords, key=_block_cell_vol, reverse=True):
        cq = d["canonical_quantity"]
        raw = d["data"][:n_steps]  # (n_steps, nk, nj, ni)
        i1, i2, j1, j2, k1, k2 = d["bounds"]
        if e.cell_centered:
            s_k = slice(1, None) if k2 > k1 else slice(0, 1)
            s_j = slice(1, None) if j2 > j1 else slice(0, 1)
            s_i = slice(1, None) if i2 > i1 else slice(0, 1)
            sub = raw[:, s_k, s_j, s_i]
        else:
            sub = raw

        m = case.meshes[e.mesh_id]
        x_lo, x_hi = float(m.x[i1]), float(m.x[i2])
        y_lo, y_hi = float(m.y[j1]), float(m.y[j2])
        z_lo, z_hi = float(m.z[k1]), float(m.z[k2])

        ix_cov = np.where((gx_full >= x_lo - 1e-6) & (gx_full <= x_hi + 1e-6))[0] if nx > 1 else np.array([0])
        iy_cov = np.where((gy_full >= y_lo - 1e-6) & (gy_full <= y_hi + 1e-6))[0] if ny > 1 else np.array([0])
        iz_cov = np.where((gz_full >= z_lo - 1e-6) & (gz_full <= z_hi + 1e-6))[0] if nz > 1 else np.array([0])
        if ix_cov.size == 0 or iy_cov.size == 0 or iz_cov.size == 0:
            continue

        # Nearest-cell index mapping handles both 1:1 uniform blocks and coarse-to-fine upsampling
        src_i = np.clip(np.argmin(np.abs(xc[None, :] - gx_full[ix_cov, None]), axis=1), 0, sub.shape[3] - 1)
        src_j = np.clip(np.argmin(np.abs(yc[None, :] - gy_full[iy_cov, None]), axis=1), 0, sub.shape[2] - 1)
        src_k = np.clip(np.argmin(np.abs(zc[None, :] - gz_full[iz_cov, None]), axis=1), 0, sub.shape[1] - 1)
        fields_4d[cq][:, iz_cov[:, None, None], iy_cov[None, :, None], ix_cov[None, None, :]] = sub[
            :, src_k[:, None, None], src_j[None, :, None], src_i[None, None, :]
        ]

    for q_name, arr_4d in fields_4d.items():
        fields_4d[q_name] = arr_4d

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    max_quant_abs_err: Dict[str, float] = {}

    with h5py.File(out_file, "w") as f:
        root = f.create_group("VTKHDF")
        root.attrs["Version"] = np.array([2, 1], dtype=np.int64)
        root.attrs.create("Type", np.bytes_("ImageData"))
        root.attrs["WholeExtent"] = np.array([0, nx - 1, 0, ny - 1, 0, nz - 1], dtype=np.int64)
        root.attrs["Origin"] = origin
        root.attrs["Spacing"] = spacing
        root.attrs["Direction"] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        pd = root.create_group("PointData")
        root.create_group("CellData")
        root.create_group("FieldData")

        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = np.int64(n_steps)
        steps.create_dataset("Values", data=times)
        pdo = steps.create_group("PointDataOffsets")
        steps.create_group("CellDataOffsets")
        steps.create_group("FieldDataOffsets")

        step_idx_offsets = np.arange(n_steps, dtype=np.int64)
        for q_name, arr_4d in fields_4d.items():
            vtk_name = sanitize_vtk_name(q_name)
            q_arr = quantize_float32(arr_4d, mantissa_bits=mantissa_bits)
            fin = np.isfinite(arr_4d)
            max_quant_abs_err[vtk_name] = float(np.max(np.abs(arr_4d[fin] - q_arr[fin]))) if np.any(fin) else 0.0
            ds = _write_h5_dataset(pd, vtk_name, q_arr, compression=compression, compression_opts=compression_opts)
            ds.attrs.create("Units", np.bytes_(units_map.get(q_name, "").encode("ascii", errors="ignore")))
            pdo.create_dataset(vtk_name, data=step_idx_offsets)

    elapsed = time.perf_counter() - t0
    compliance = inspect_vtkhdf_compliance(out_file)
    return {
        "vtkhdf_path": str(out_file),
        "type": "ImageData",
        "modality": "SLCF_ImageData",
        "n_steps": int(n_steps),
        "grid_dimensions": [nx, ny, nz],
        "n_points": int(nx * ny * nz),
        "quantities": quantities,
        "max_quantization_abs_error": max_quant_abs_err,
        "export_wall_time_s": elapsed,
        **compliance,
    }


def export_slcf_polydata_to_vtkhdf(
    case: FDSSmvCase,
    output_path: str | Path,
    compression: Optional[str] = "gzip",
    compression_opts: int = 9,
    mantissa_bits: Optional[int] = 14,
) -> Dict[str, Any]:
    """
    Consolidate all 2D planar FDS .sf slices across arbitrary orientations (X/Y/Z planes)
    and multiple meshes into a single compressed ParaView VTKHDF v2.1 PolyData file.
    """
    t0 = time.perf_counter()
    planar: List[Tuple[SmvSlcfEntry, Dict[str, Any]]] = []
    for entry in case.slcf_entries:
        sf_path = case.root_dir / entry.filename
        if not sf_path.exists():
            continue
        d = read_sf_binary(sf_path)
        i1, i2, j1, j2, k1, k2 = d["bounds"]
        if (i1 == i2) or (j1 == j2) or (k1 == k2):
            planar.append((entry, d))

    if not planar:
        raise ValueError(f"No 2D planar SLCF/SLCC slices found in {case.smv_path}")

    n_steps = min(len(d["times"]) for _, d in planar)
    times = planar[0][1]["times"][:n_steps].astype(np.float32)

    # Group planar slices by (mesh_id, bounds) so multiple quantities on the same plane share geometry
    plane_groups: Dict[Tuple[int, Tuple[int, int, int, int, int, int]], Dict[str, Tuple[SmvSlcfEntry, Dict[str, Any]]]] = {}
    all_quantities: List[str] = []
    units_map: Dict[str, str] = {}

    for e, d in planar:
        cq = d["canonical_quantity"]
        if cq not in all_quantities:
            all_quantities.append(cq)
            units_map[cq] = d["units"]
        key = (e.mesh_id, d["bounds"])
        plane_groups.setdefault(key, {})[cq] = (e, d)

    pts_list: List[np.ndarray] = []
    quads_list: List[np.ndarray] = []
    mesh_ids_list: List[np.ndarray] = []
    qty_blocks: Dict[str, List[np.ndarray]] = {q: [] for q in all_quantities}
    pt_offset = 0

    for (mesh_id, bounds), qdict in sorted(plane_groups.items()):
        m = case.meshes[mesh_id]
        i1, i2, j1, j2, k1, k2 = bounds
        if i1 == i2:
            ior = 1
        elif j1 == j2:
            ior = 2
        else:
            ior = 3
        pts, quads, _ = build_patch_quad_geometry(m, (i1, i2, j1, j2, k1, k2, ior, 0, mesh_id))
        n_cells = quads.shape[0]
        if n_cells == 0:
            continue
        pts_list.append(pts)
        quads_list.append(quads + pt_offset)
        pt_offset += pts.shape[0]
        mesh_ids_list.append(np.full(n_cells, mesh_id, dtype=np.int32))

        for q in all_quantities:
            if q in qdict:
                qe, qd = qdict[q]
                raw = qd["data"][:n_steps]  # (n_steps, nk, nj, ni)
                if i1 == i2:
                    plane2d = raw[:, :, :, 0]  # (n_steps, nk, nj) -> N=Z, L=Y
                elif j1 == j2:
                    plane2d = raw[:, :, 0, :]  # (n_steps, nk, ni) -> N=Z, L=X
                else:
                    plane2d = raw[:, 0, :, :]  # (n_steps, nj, ni) -> N=Y, L=X

                if qe.cell_centered:
                    cvals = plane2d[:, 1:, 1:].reshape(n_steps, n_cells)
                else:
                    cvals = (
                        0.25
                        * (
                            plane2d[:, :-1, :-1]
                            + plane2d[:, :-1, 1:]
                            + plane2d[:, 1:, 1:]
                            + plane2d[:, 1:, :-1]
                        )
                    ).reshape(n_steps, n_cells)
            else:
                cvals = np.full((n_steps, n_cells), np.nan, dtype=np.float32)
            qty_blocks[q].append(cvals.astype(np.float32))

    points = np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float32)
    quads_all = np.vstack(quads_list) if quads_list else np.zeros((0, 4), dtype=np.int64)
    mesh_ids_all = np.concatenate(mesh_ids_list) if mesh_ids_list else np.zeros((0,), dtype=np.int32)
    n_pts = int(points.shape[0])
    n_cells = int(quads_all.shape[0])
    conn = quads_all.ravel().astype(np.int64)
    offsets = np.arange(n_cells + 1, dtype=np.int64) * 4

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    max_quant_abs_err: Dict[str, float] = {}

    with h5py.File(out_file, "w") as f:
        root = f.create_group("VTKHDF")
        root.attrs["Version"] = np.array([2, 1], dtype=np.int64)
        root.attrs.create("Type", np.bytes_("PolyData"))

        root.create_dataset("NumberOfPoints", data=np.array([n_pts], dtype=np.int64))
        _write_h5_dataset(root, "Points", points, compression=compression, compression_opts=compression_opts)

        _create_empty_poly_group(root, "Vertices", 1)
        _create_empty_poly_group(root, "Lines", 1)
        _create_empty_poly_group(root, "Strips", 1)

        pg = root.create_group("Polygons")
        pg.create_dataset("NumberOfCells", data=np.array([n_cells], dtype=np.int64))
        pg.create_dataset("NumberOfConnectivityIds", data=np.array([conn.size], dtype=np.int64))
        _write_h5_dataset(pg, "Connectivity", conn, compression=compression, compression_opts=compression_opts)
        _write_h5_dataset(pg, "Offsets", offsets, compression=compression, compression_opts=compression_opts)

        root.create_group("PointData")
        cd = root.create_group("CellData")
        root.create_group("FieldData")

        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = np.int64(n_steps)
        steps.create_dataset("Values", data=times)
        steps.create_dataset("PartOffsets", data=np.zeros((n_steps,), dtype=np.int64))
        steps.create_dataset("NumberOfParts", data=np.ones((n_steps,), dtype=np.int64))
        steps.create_dataset("PointOffsets", data=np.zeros((n_steps,), dtype=np.int64))
        steps.create_dataset("CellOffsets", data=np.zeros((n_steps, 4), dtype=np.int64))
        steps.create_dataset("ConnectivityIdOffsets", data=np.zeros((n_steps, 4), dtype=np.int64))
        steps.create_group("PointDataOffsets")
        cdo = steps.create_group("CellDataOffsets")
        steps.create_group("FieldDataOffsets")

        step_cell_offsets = np.arange(n_steps, dtype=np.int64) * n_cells
        for q in all_quantities:
            vtk_name = sanitize_vtk_name(q)
            arr = np.concatenate(qty_blocks[q], axis=1).ravel().astype(np.float32)
            # Preserve NaN for missing planes instead of writing fake 0.0 data
            q_arr = quantize_float32(arr, mantissa_bits=mantissa_bits)
            fin = np.isfinite(arr)
            max_quant_abs_err[vtk_name] = float(np.max(np.abs(arr[fin] - q_arr[fin]))) if np.any(fin) else 0.0
            ds = _write_h5_dataset(cd, vtk_name, q_arr, compression=compression, compression_opts=compression_opts)
            ds.attrs.create("Units", np.bytes_(units_map.get(q, "").encode("ascii", errors="ignore")))
            cdo.create_dataset(vtk_name, data=step_cell_offsets)

        _write_h5_dataset(cd, "MESH_ID", mesh_ids_all, compression=compression, compression_opts=compression_opts)
        cdo.create_dataset("MESH_ID", data=np.zeros((n_steps,), dtype=np.int64))

    elapsed = time.perf_counter() - t0
    compliance = inspect_vtkhdf_compliance(out_file)
    return {
        "vtkhdf_path": str(out_file),
        "type": "PolyData",
        "modality": "SLCF_PolyData",
        "n_steps": int(n_steps),
        "n_points": n_pts,
        "n_cells": n_cells,
        "quantities": all_quantities,
        "max_quantization_abs_error": max_quant_abs_err,
        "export_wall_time_s": elapsed,
        **compliance,
    }


def export_prt5_to_vtkhdf(
    case: FDSSmvCase,
    output_path: str | Path,
    compression: Optional[str] = "gzip",
    compression_opts: int = 9,
    mantissa_bits: Optional[int] = 14,
) -> Dict[str, Any]:
    """
    Consolidate multi-mesh FDS Lagrangian particle / droplet files (.prt5) into a single
    compressed ParaView VTKHDF v2.1 PolyData transient point-cloud file.
    """
    t0 = time.perf_counter()
    if not case.prt5_entries:
        raise ValueError(f"No PRT5 entries found in {case.smv_path}")

    parsed_prt: List[Tuple[SmvPrt5Entry, Dict[str, Any]]] = []
    for entry in case.prt5_entries:
        p_path = case.root_dir / entry.filename
        if p_path.exists():
            parsed_prt.append((entry, read_prt5_binary(p_path)))

    if not parsed_prt:
        raise ValueError(f"No readable .prt5 files found for {case.smv_path}")

    n_steps = min(len(d["times"]) for _, d in parsed_prt)
    times = parsed_prt[0][1]["times"][:n_steps].astype(np.float32)

    # Collect union of particle quantities across all particle classes
    qty_names: List[str] = []
    units_map: Dict[str, str] = {}
    for _, d in parsed_prt:
        for cls_meta in d["classes"]:
            for qlab, quni in cls_meta["quantities"]:
                cq = canonical_quantity_name(qlab)
                if cq not in qty_names:
                    qty_names.append(cq)
                    units_map[cq] = quni

    num_pts_per_step = np.zeros((n_steps,), dtype=np.int64)
    pts_steps: List[np.ndarray] = []
    conn_steps: List[np.ndarray] = []
    off_steps: List[np.ndarray] = []
    tags_steps: List[np.ndarray] = []
    mesh_steps: List[np.ndarray] = []
    cls_steps: List[np.ndarray] = []
    qty_steps: Dict[str, List[np.ndarray]] = {q: [] for q in qty_names}

    for istep in range(n_steps):
        step_xyz: List[np.ndarray] = []
        step_tag: List[np.ndarray] = []
        step_msh: List[np.ndarray] = []
        step_cls: List[np.ndarray] = []
        step_q: Dict[str, List[np.ndarray]] = {q: [] for q in qty_names}

        for entry, d in parsed_prt:
            for ic, cls_data in enumerate(d["steps"][istep]):
                xyz = cls_data["xyz"]
                np_c = xyz.shape[0]
                if np_c == 0:
                    continue
                step_xyz.append(xyz)
                step_tag.append(cls_data["tags"])
                step_msh.append(np.full(np_c, entry.mesh_id, dtype=np.int32))
                step_cls.append(np.full(np_c, ic + 1, dtype=np.int32))

                local_qmap = {
                    canonical_quantity_name(ql): j
                    for j, (ql, _) in enumerate(d["classes"][ic]["quantities"])
                }
                for q in qty_names:
                    if q in local_qmap:
                        step_q[q].append(cls_data["qp"][:, local_qmap[q]])
                    else:
                        step_q[q].append(np.zeros(np_c, dtype=np.float32))

        if step_xyz:
            xyz_cat = np.vstack(step_xyz).astype(np.float32)
            n_cur = int(xyz_cat.shape[0])
            num_pts_per_step[istep] = n_cur
            pts_steps.append(xyz_cat)
            conn_steps.append(np.arange(n_cur, dtype=np.int64))
            off_steps.append(np.arange(n_cur + 1, dtype=np.int64))
            tags_steps.append(np.concatenate(step_tag))
            mesh_steps.append(np.concatenate(step_msh))
            cls_steps.append(np.concatenate(step_cls))
            for q in qty_names:
                qty_steps[q].append(np.concatenate(step_q[q]).astype(np.float32))
        else:
            num_pts_per_step[istep] = 0
            off_steps.append(np.array([0], dtype=np.int64))

    all_points = np.vstack(pts_steps).astype(np.float32) if pts_steps else np.zeros((0, 3), dtype=np.float32)
    all_conn = np.concatenate(conn_steps).astype(np.int64) if conn_steps else np.zeros((0,), dtype=np.int64)
    all_offs = np.concatenate(off_steps).astype(np.int64) if off_steps else np.zeros((n_steps,), dtype=np.int64)
    all_tags = np.concatenate(tags_steps).astype(np.int32) if tags_steps else np.zeros((0,), dtype=np.int32)
    all_msh = np.concatenate(mesh_steps).astype(np.int32) if mesh_steps else np.zeros((0,), dtype=np.int32)
    all_cls = np.concatenate(cls_steps).astype(np.int32) if cls_steps else np.zeros((0,), dtype=np.int32)

    point_offsets = np.zeros((n_steps,), dtype=np.int64)
    if n_steps > 1:
        point_offsets[1:] = np.cumsum(num_pts_per_step[:-1])

    cell_offsets = np.zeros((n_steps, 4), dtype=np.int64)
    cell_offsets[:, 0] = point_offsets  # Column 0 = Vertices
    conn_id_offsets = cell_offsets.copy()

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    max_quant_abs_err: Dict[str, float] = {}

    with h5py.File(out_file, "w") as f:
        root = f.create_group("VTKHDF")
        root.attrs["Version"] = np.array([2, 1], dtype=np.int64)
        root.attrs.create("Type", np.bytes_("PolyData"))

        root.create_dataset("NumberOfPoints", data=num_pts_per_step)
        # Never quantize geometric Points coordinates
        _write_h5_dataset(
            root,
            "Points",
            all_points,
            compression=compression,
            compression_opts=compression_opts,
        )

        vg = root.create_group("Vertices")
        vg.create_dataset("NumberOfCells", data=num_pts_per_step)
        vg.create_dataset("NumberOfConnectivityIds", data=num_pts_per_step)
        _write_h5_dataset(vg, "Connectivity", all_conn, compression=compression, compression_opts=compression_opts)
        _write_h5_dataset(vg, "Offsets", all_offs, compression=compression, compression_opts=compression_opts)

        _create_empty_poly_group(root, "Lines", n_steps)
        _create_empty_poly_group(root, "Polygons", n_steps)
        _create_empty_poly_group(root, "Strips", n_steps)

        pd = root.create_group("PointData")
        root.create_group("CellData")
        root.create_group("FieldData")

        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = np.int64(n_steps)
        steps.create_dataset("Values", data=times)
        steps.create_dataset("PartOffsets", data=np.arange(n_steps, dtype=np.int64))
        steps.create_dataset("NumberOfParts", data=np.ones((n_steps,), dtype=np.int64))
        steps.create_dataset("PointOffsets", data=point_offsets)
        steps.create_dataset("CellOffsets", data=cell_offsets)
        steps.create_dataset("ConnectivityIdOffsets", data=conn_id_offsets)
        pdo = steps.create_group("PointDataOffsets")
        steps.create_group("CellDataOffsets")
        steps.create_group("FieldDataOffsets")

        for q in qty_names:
            vtk_name = sanitize_vtk_name(q)
            raw_q = np.concatenate(qty_steps[q]).astype(np.float32) if qty_steps[q] else np.zeros((0,), dtype=np.float32)
            quant_q = quantize_float32(raw_q, mantissa_bits=mantissa_bits)
            max_quant_abs_err[vtk_name] = float(np.max(np.abs(raw_q - quant_q))) if raw_q.size else 0.0
            ds = _write_h5_dataset(pd, vtk_name, quant_q, compression=compression, compression_opts=compression_opts)
            ds.attrs.create("Units", np.bytes_(units_map.get(q, "").encode("ascii", errors="ignore")))
            pdo.create_dataset(vtk_name, data=point_offsets)

        for meta_name, meta_arr in [("PARTICLE_TAG", all_tags), ("MESH_ID", all_msh), ("CLASS_ID", all_cls)]:
            _write_h5_dataset(pd, meta_name, meta_arr, compression=compression, compression_opts=compression_opts)
            pdo.create_dataset(meta_name, data=point_offsets)

    elapsed = time.perf_counter() - t0
    compliance = inspect_vtkhdf_compliance(out_file)
    return {
        "vtkhdf_path": str(out_file),
        "type": "PolyData",
        "modality": "PRT5",
        "n_steps": int(n_steps),
        "total_particle_instances": int(all_points.shape[0]),
        "peak_particles_single_step": int(np.max(num_pts_per_step)) if n_steps else 0,
        "quantities": qty_names,
        "max_quantization_abs_error": max_quant_abs_err,
        "export_wall_time_s": elapsed,
        **compliance,
    }


def inspect_vtkhdf_compliance(vtkhdf_path: str | Path) -> Dict[str, Any]:
    """
    Audit a .vtkhdf file with h5py for ParaView VTKHDF v2.1 specification compliance
    and compute internal HDF5 chunk compression ratios.
    """
    path = Path(vtkhdf_path)
    file_bytes = path.stat().st_size
    uncompressed_bytes = 0
    allocated_chunk_bytes = 0

    with h5py.File(path, "r") as f:
        has_root = "VTKHDF" in f
        if not has_root:
            return {"valid_vtkhdf_v21": False, "error": "Missing /VTKHDF root group"}
        root = f["VTKHDF"]
        version = root.attrs["Version"].tolist() if "Version" in root.attrs else None
        raw_type = root.attrs.get("Type", None)
        attr_id = root.attrs.get_id("Type") if "Type" in root.attrs else None
        is_ascii = bool(attr_id is not None and attr_id.get_type().get_cset() == h5py.h5t.CSET_ASCII)
        type_str = raw_type.decode("ascii") if isinstance(raw_type, (bytes, np.bytes_)) else str(raw_type)

        has_steps = "Steps" in root and "NSteps" in root["Steps"].attrs and "Values" in root["Steps"]
        n_steps = int(root["Steps"].attrs["NSteps"]) if has_steps else 1

        if type_str == "PolyData":
            geom_ok = (
                "NumberOfPoints" in root
                and "Points" in root
                and all(g in root for g in ("Vertices", "Lines", "Polygons", "Strips"))
                and all(
                    k in root["Polygons"]
                    for k in ("NumberOfCells", "NumberOfConnectivityIds", "Connectivity", "Offsets")
                )
            )
        elif type_str == "ImageData":
            geom_ok = all(a in root.attrs for a in ("WholeExtent", "Origin", "Spacing"))
        else:
            geom_ok = False

        def acc_sizes(_name: str, obj: Any) -> None:
            nonlocal uncompressed_bytes, allocated_chunk_bytes
            if isinstance(obj, h5py.Dataset) and obj.nbytes >= 256:
                uncompressed_bytes += int(obj.nbytes)
                storage = int(obj.id.get_storage_size())
                allocated_chunk_bytes += storage if storage > 0 else int(obj.nbytes)

        f.visititems(acc_sizes)

    chunk_ratio = (
        float(uncompressed_bytes) / float(max(1, allocated_chunk_bytes))
        if uncompressed_bytes > 0
        else 1.0
    )
    valid = bool(has_root and version == [2, 1] and is_ascii and geom_ok and has_steps)
    return {
        "valid_vtkhdf_v21": valid,
        "version": version,
        "dataset_type": type_str,
        "type_is_ascii": is_ascii,
        "has_steps_group": has_steps,
        "steps_count": n_steps,
        "file_size_bytes": int(file_bytes),
        "uncompressed_payload_bytes": int(uncompressed_bytes),
        "compressed_chunk_bytes": int(allocated_chunk_bytes),
        "hdf5_chunk_compression_ratio": round(chunk_ratio, 3),
    }


def export_case_to_vtkhdf(
    smv_path: str | Path,
    output_dir: str | Path,
    compression: Optional[str] = "gzip",
    compression_opts: int = 9,
    mantissa_bits: Optional[int] = 14,
) -> Dict[str, Any]:
    """Export all available BNDF, SLCF (ImageData & PolyData), and PRT5 outputs of an FDS case."""
    case = parse_smv_file(smv_path)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exports: Dict[str, Any] = {}
    if case.bndf_entries:
        exports["bndf"] = export_bndf_to_vtkhdf(
            case,
            out_dir / f"{case.chid}_bndf.vtkhdf",
            compression=compression,
            compression_opts=compression_opts,
            mantissa_bits=mantissa_bits,
        )
    if case.slcf_entries:
        exports["slcf_imagedata"] = export_slcf_imagedata_to_vtkhdf(
            case,
            out_dir / f"{case.chid}_slcf_imagedata.vtkhdf",
            compression=compression,
            compression_opts=compression_opts,
            mantissa_bits=mantissa_bits,
        )
        try:
            exports["slcf_polydata"] = export_slcf_polydata_to_vtkhdf(
                case,
                out_dir / f"{case.chid}_slcf_polydata.vtkhdf",
                compression=compression,
                compression_opts=compression_opts,
                mantissa_bits=mantissa_bits,
            )
        except ValueError:
            pass
    if case.prt5_entries:
        exports["prt5"] = export_prt5_to_vtkhdf(
            case,
            out_dir / f"{case.chid}_prt5.vtkhdf",
            compression=compression,
            compression_opts=compression_opts,
            mantissa_bits=mantissa_bits,
        )

    return {
        "chid": case.chid,
        "nmeshes": case.nmeshes,
        "smv_path": str(case.smv_path),
        "exports": exports,
    }


def _write_legacy_ascii_vtk_benchmark(case: FDSSmvCase, scratch_dir: Path) -> Tuple[int, int]:
    """
    Write genuine legacy ASCII VTK (.vtk) per-mesh per-timestep files for BNDF, SLCF, and PRT5
    to measure exact file count and byte footprint of traditional multi-file ASCII VTK workflows.
    """
    file_count = 0
    total_bytes = 0

    # 1. Per-mesh per-step legacy ASCII VTK for BNDF
    bndf_by_mesh: Dict[int, List[Tuple[SmvBndfEntry, Dict[str, Any]]]] = {}
    for entry in case.bndf_entries:
        p = case.root_dir / entry.filename
        if p.exists():
            bndf_by_mesh.setdefault(entry.mesh_id, []).append((entry, read_bf_binary(p)))

    for mesh_id, mlist in bndf_by_mesh.items():
        m = case.meshes[mesh_id]
        first_e, first_d = mlist[0]
        pts_l, quads_l = [], []
        off = 0
        for patch in first_d["patches"]:
            pts, quads, _ = build_patch_quad_geometry(m, patch)
            if quads.shape[0] == 0:
                continue
            pts_l.append(pts)
            quads_l.append(quads + off)
            off += pts.shape[0]
        if not pts_l:
            continue
        pts_m = np.vstack(pts_l)
        quads_m = np.vstack(quads_l)
        n_pts, n_cells = pts_m.shape[0], quads_m.shape[0]
        pts_block = "\n".join(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" for p in pts_m)
        cells_block = "\n".join(f"4 {q[0]} {q[1]} {q[2]} {q[3]}" for q in quads_m)

        n_steps = min(len(d["times"]) for _, d in mlist)
        for s in range(n_steps):
            fn = scratch_dir / f"{case.chid}_m{mesh_id}_bndf_{s:04d}.vtk"
            parts = [
                "# vtk DataFile Version 3.0\nFDS BNDF Legacy ASCII\nASCII\nDATASET POLYDATA\n",
                f"POINTS {n_pts} float\n{pts_block}\n",
                f"POLYGONS {n_cells} {5 * n_cells}\n{cells_block}\n",
                f"CELL_DATA {n_cells}\n",
            ]
            for qe, qd in mlist:
                qname = sanitize_vtk_name(qd["canonical_quantity"])
                vals_l = []
                for ip, patch in enumerate(qd["patches"]):
                    raw = qd["patch_data"][ip][s]
                    if raw.shape[0] <= 1 or raw.shape[1] <= 1:
                        continue
                    cvals = raw[:-1, :-1].ravel() if qe.cell_centered else (
                        0.25 * (raw[:-1, :-1] + raw[:-1, 1:] + raw[1:, 1:] + raw[1:, :-1])
                    ).ravel()
                    vals_l.append(cvals)
                vcat = np.concatenate(vals_l)
                v_str = "\n".join(f"{v:.4f}" for v in vcat)
                parts.append(f"SCALARS {qname} float 1\nLOOKUP_TABLE default\n{v_str}\n")
            content = "".join(parts).encode("ascii")
            fn.write_bytes(content)
            file_count += 1
            total_bytes += len(content)

    # 2. Per-mesh per-slice per-step legacy ASCII VTK STRUCTURED_POINTS for SLCF
    for idx_sl, entry in enumerate(case.slcf_entries):
        p = case.root_dir / entry.filename
        if not p.exists():
            continue
        d = read_sf_binary(p)
        m = case.meshes[entry.mesh_id]
        i1, i2, j1, j2, k1, k2 = d["bounds"]
        nx = max(1, i2 - i1) if entry.cell_centered else (i2 - i1 + 1)
        ny = max(1, j2 - j1) if entry.cell_centered else (j2 - j1 + 1)
        nz = max(1, k2 - k1) if entry.cell_centered else (k2 - k1 + 1)
        dx = float(m.x[1] - m.x[0])
        dy = float(m.y[1] - m.y[0])
        dz = float(m.z[1] - m.z[0])
        ox, oy, oz = float(m.x[i1]), float(m.y[j1]), float(m.z[k1])
        qname = sanitize_vtk_name(d["canonical_quantity"])

        for s in range(len(d["times"])):
            raw = d["data"][s]
            if entry.cell_centered:
                sub = raw[
                    slice(1, None) if k2 > k1 else slice(0, 1),
                    slice(1, None) if j2 > j1 else slice(0, 1),
                    slice(1, None) if i2 > i1 else slice(0, 1),
                ].ravel()
            else:
                sub = raw.ravel()
            fn = scratch_dir / f"{case.chid}_m{entry.mesh_id}_slcf{idx_sl}_{s:04d}.vtk"
            v_str = "\n".join(f"{v:.4f}" for v in sub)
            content = (
                "# vtk DataFile Version 3.0\nFDS SLCF Legacy ASCII\nASCII\nDATASET STRUCTURED_POINTS\n"
                f"DIMENSIONS {nx} {ny} {nz}\nORIGIN {ox:.5f} {oy:.5f} {oz:.5f}\nSPACING {dx:.5f} {dy:.5f} {dz:.5f}\n"
                f"POINT_DATA {sub.size}\nSCALARS {qname} float 1\nLOOKUP_TABLE default\n{v_str}\n"
            ).encode("ascii")
            fn.write_bytes(content)
            file_count += 1
            total_bytes += len(content)

    # 3. Per-mesh per-step legacy ASCII VTK POLYDATA for PRT5
    for entry in case.prt5_entries:
        p = case.root_dir / entry.filename
        if not p.exists():
            continue
        d = read_prt5_binary(p)
        for s in range(len(d["times"])):
            cls0 = d["steps"][s][0] if d["steps"][s] else None
            if cls0 is None or cls0["xyz"].shape[0] == 0:
                continue
            xyz = cls0["xyz"]
            np_s = xyz.shape[0]
            pts_str = "\n".join(f"{pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}" for pt in xyz)
            v_str = "\n".join(f"1 {i}" for i in range(np_s))
            parts = [
                "# vtk DataFile Version 3.0\nFDS PRT5 Legacy ASCII\nASCII\nDATASET POLYDATA\n",
                f"POINTS {np_s} float\n{pts_str}\nVERTICES {np_s} {2 * np_s}\n{v_str}\nPOINT_DATA {np_s}\n",
            ]
            for j, (qlab, _) in enumerate(d["classes"][0]["quantities"]):
                qn = sanitize_vtk_name(qlab)
                q_str = "\n".join(f"{val:.4f}" for val in cls0["qp"][:, j])
                parts.append(f"SCALARS {qn} float 1\nLOOKUP_TABLE default\n{q_str}\n")
            fn = scratch_dir / f"{case.chid}_m{entry.mesh_id}_prt5_{s:04d}.vtk"
            content = "".join(parts).encode("ascii")
            fn.write_bytes(content)
            file_count += 1
            total_bytes += len(content)

    return file_count, total_bytes


def benchmark_vtkhdf_vs_legacy(
    smv_path: str | Path,
    output_dir: str | Path,
    mantissa_bits: Optional[int] = 14,
) -> Dict[str, Any]:
    """
    Export multi-mesh FDS outputs to compressed ParaView VTKHDF v2.1 (both gzip and lzf)
    and benchmark file count, disk size, and internal HDF5 chunk compression ratio against
    raw FDS multi-mesh binary outputs and legacy per-frame ASCII VTK files.
    """
    case = parse_smv_file(smv_path)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Measure raw FDS binary + sidecar output files (.bf, .bf.bnd, .sf, .sf.bnd, .prt5, .prt5.bnd, .smv)
    raw_fds_files: List[Path] = [case.smv_path]
    for e in case.bndf_entries:
        for suf in ("", ".bnd"):
            p = case.root_dir / (e.filename + suf)
            if p.exists() and p not in raw_fds_files:
                raw_fds_files.append(p)
    for e in case.slcf_entries:
        for suf in ("", ".bnd"):
            p = case.root_dir / (e.filename + suf)
            if p.exists() and p not in raw_fds_files:
                raw_fds_files.append(p)
    for e in case.prt5_entries:
        for suf in ("", ".bnd"):
            p = case.root_dir / (e.filename + suf)
            if p.exists() and p not in raw_fds_files:
                raw_fds_files.append(p)

    raw_fds_count = len(raw_fds_files)
    raw_fds_bytes = sum(p.stat().st_size for p in raw_fds_files)

    # Export gzip-compressed VTKHDF v2.1 suite (primary single-file outputs per modality)
    gzip_export = export_case_to_vtkhdf(
        smv_path, out_dir, compression="gzip", compression_opts=9, mantissa_bits=mantissa_bits
    )
    # Use the canonical 3 single-file archives (BNDF PolyData + SLCF ImageData + PRT5 PolyData)
    primary_keys = [k for k in ("bndf", "slcf_imagedata", "prt5") if k in gzip_export["exports"]]
    vtkhdf_gzip_count = len(primary_keys)
    vtkhdf_gzip_bytes = sum(gzip_export["exports"][k]["file_size_bytes"] for k in primary_keys)
    vtkhdf_uncomp_payload = sum(gzip_export["exports"][k]["uncompressed_payload_bytes"] for k in primary_keys)
    vtkhdf_chunk_bytes = sum(gzip_export["exports"][k]["compressed_chunk_bytes"] for k in primary_keys)

    # Also test fast ParaView-native DEFLATE level-1 (gzip1) compression on BNDF for throughput/ratio comparison
    # (Avoids h5py-private filter 32000 LZF which standard C++ libhdf5 in ParaView vtkHDFReader does not ship)
    fast_gzip_bndf_info = None
    if case.bndf_entries:
        fast_gzip_path = out_dir / f"{case.chid}_bndf_gzip1.vtkhdf"
        fast_gzip_bndf_info = export_bndf_to_vtkhdf(
            case, fast_gzip_path, compression="gzip", compression_opts=1, mantissa_bits=mantissa_bits
        )

    # Measure genuine legacy multi-file ASCII VTK in temporary folder (cleaned up after sizing)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp_vtk_dir:
        legacy_vtk_count, legacy_vtk_bytes = _write_legacy_ascii_vtk_benchmark(case, Path(tmp_vtk_dir))

    return {
        "chid": case.chid,
        "nmeshes": case.nmeshes,
        "raw_fds_binary": {
            "file_count": raw_fds_count,
            "total_bytes": raw_fds_bytes,
            "total_mb": round(raw_fds_bytes / (1024 * 1024), 4),
        },
        "legacy_ascii_vtk": {
            "file_count": legacy_vtk_count,
            "total_bytes": legacy_vtk_bytes,
            "total_mb": round(legacy_vtk_bytes / (1024 * 1024), 4),
        },
        "vtkhdf_v21_gzip": {
            "file_count": vtkhdf_gzip_count,
            "total_bytes": vtkhdf_gzip_bytes,
            "total_mb": round(vtkhdf_gzip_bytes / (1024 * 1024), 4),
            "uncompressed_payload_bytes": vtkhdf_uncomp_payload,
            "compressed_chunk_bytes": vtkhdf_chunk_bytes,
            "overall_hdf5_chunk_compression_ratio": round(
                vtkhdf_uncomp_payload / max(1, vtkhdf_chunk_bytes), 3
            ),
            "size_reduction_vs_raw_fds_binary_x": round(raw_fds_bytes / max(1, vtkhdf_gzip_bytes), 3),
            "size_reduction_vs_legacy_ascii_vtk_x": round(legacy_vtk_bytes / max(1, vtkhdf_gzip_bytes), 3),
            "file_count_reduction_vs_raw_fds_x": round(raw_fds_count / max(1, vtkhdf_gzip_count), 2),
            "file_count_reduction_vs_legacy_vtk_x": round(legacy_vtk_count / max(1, vtkhdf_gzip_count), 2),
        },
        "vtkhdf_v21_gzip1_fast_bndf": fast_gzip_bndf_info,
        "exports": gzip_export["exports"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consolidate multi-mesh FDS binary outputs (.bf, .sf, .prt5) into ParaView VTKHDF v2.1."
    )
    parser.add_argument("smv", type=Path, help="Path to FDS .smv file")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Output directory for .vtkhdf files")
    parser.add_argument("--compression", choices=["gzip", "lzf", "none"], default="gzip")
    parser.add_argument("--quantize-bits", type=int, default=14, help="Float32 mantissa bits to retain (6-23)")
    parser.add_argument("--benchmark", action="store_true", help="Run size & file-count benchmark vs legacy VTK")
    args = parser.parse_args()

    out_dir = args.output_dir or args.smv.resolve().parent
    comp = None if args.compression == "none" else args.compression

    if args.benchmark:
        res = benchmark_vtkhdf_vs_legacy(args.smv, out_dir, mantissa_bits=args.quantize_bits)
    else:
        res = export_case_to_vtkhdf(args.smv, out_dir, compression=comp, mantissa_bits=args.quantize_bits)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
