#!/usr/bin/env python3
"""Convert Gmsh (.msh v2.2/v4.1) or VTU/VTK tetrahedral meshes to FDS &GEOM
inputs (.fds inline namelist or .bingeom binary file), and convert FDS solid
FEA .vtu outputs to VTKHDF v2.1 (.vtkhdf) for ParaView / structural coupling.
"""

from __future__ import annotations

import argparse
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _tet_volume(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> float:
    return float(np.dot(np.cross(v1 - v0, v2 - v0), v3 - v0) / 6.0)


def _ensure_positive_tets(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Reorder local nodes (3,4) on any tetrahedron with negative signed volume."""
    out = tets.copy()
    for i in range(out.shape[0]):
        n0, n1, n2, n3 = out[i, 0] - 1, out[i, 1] - 1, out[i, 2] - 1, out[i, 3] - 1
        if _tet_volume(verts[n0], verts[n1], verts[n2], verts[n3]) < 0.0:
            out[i, 2], out[i, 3] = out[i, 3], out[i, 2]
    return out


def _extract_external_faces(
    verts: np.ndarray,
    tets: np.ndarray,
    surf_map: Optional[Dict[Tuple[int, int, int], int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract oriented outward boundary triangles from 1-based P1 tetrahedra."""
    face_defs = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))
    counts: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}
    for tet in tets:
        c = verts[tet - 1].mean(axis=0)
        for a, b, d in face_defs:
            tri = (int(tet[a]), int(tet[b]), int(tet[d]))
            p0, p1, p2 = verts[tri[0] - 1], verts[tri[1] - 1], verts[tri[2] - 1]
            normal = np.cross(p1 - p0, p2 - p0)
            fcen = (p0 + p1 + p2) / 3.0
            if np.dot(normal, fcen - c) < 0.0:
                tri = (tri[0], tri[2], tri[1])
            key = tuple(sorted(tri))
            counts.setdefault(key, []).append(tri)

    faces: List[Tuple[int, int, int]] = []
    surfs: List[int] = []
    for key, entries in counts.items():
        if len(entries) == 1:
            tri = entries[0]
            faces.append(tri)
            sid = 1
            if surf_map is not None and key in surf_map:
                sid = surf_map[key]
            surfs.append(sid)
    return np.asarray(faces, dtype=np.int32), np.asarray(surfs, dtype=np.int32)


def read_gmsh_msh(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read Gmsh ASCII v2.2 or v4.1 tetrahedral mesh.

    Returns (verts [N,3], faces [F,3] 1-based, surfs [F], tets [E,4] 1-based, matls [E]).
    """
    text = path.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    idx = 0
    version = 2.2
    nodes: Dict[int, List[float]] = {}
    tris: List[Tuple[int, int, int, int]] = []
    tets: List[Tuple[int, int, int, int, int]] = []

    while idx < len(lines):
        tok = lines[idx]
        if tok == "$MeshFormat":
            version = float(lines[idx + 1].split()[0])
            idx += 3
        elif tok == "$Nodes":
            idx += 1
            if version < 4.0:
                n_nodes = int(lines[idx])
                idx += 1
                for _ in range(n_nodes):
                    parts = lines[idx].split()
                    nid = int(parts[0])
                    nodes[nid] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    idx += 1
            else:
                header = lines[idx].split()
                n_blocks = int(header[0])
                idx += 1
                for _ in range(n_blocks):
                    binfo = lines[idx].split()
                    n_in_block = int(binfo[3])
                    idx += 1
                    tags = [int(lines[idx + k]) for k in range(n_in_block)]
                    idx += n_in_block
                    for nid in tags:
                        xyz = lines[idx].split()
                        nodes[nid] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                        idx += 1
            idx += 1  # $EndNodes
        elif tok == "$Elements":
            idx += 1
            if version < 4.0:
                n_elem = int(lines[idx])
                idx += 1
                for _ in range(n_elem):
                    parts = [int(x) for x in lines[idx].split()]
                    etype = parts[1]
                    ntags = parts[2]
                    phys = parts[3] if ntags > 0 else 1
                    conn = parts[3 + ntags :]
                    if etype == 2 and len(conn) >= 3:
                        tris.append((conn[0], conn[1], conn[2], phys))
                    elif etype == 4 and len(conn) >= 4:
                        tets.append((conn[0], conn[1], conn[2], conn[3], phys))
                    idx += 1
            else:
                header = lines[idx].split()
                n_blocks = int(header[0])
                idx += 1
                for _ in range(n_blocks):
                    binfo = lines[idx].split()
                    etype = int(binfo[2])
                    ent_tag = int(binfo[1])
                    n_in_block = int(binfo[3])
                    idx += 1
                    for _ in range(n_in_block):
                        parts = [int(x) for x in lines[idx].split()]
                        conn = parts[1:]
                        if etype == 2 and len(conn) >= 3:
                            tris.append((conn[0], conn[1], conn[2], ent_tag))
                        elif etype == 4 and len(conn) >= 4:
                            tets.append((conn[0], conn[1], conn[2], conn[3], ent_tag))
                        idx += 1
            idx += 1  # $EndElements
        else:
            idx += 1

    if not tets:
        raise ValueError(f"No linear tetrahedra (type 4) found in {path}")

    used_node_ids = sorted(nodes.keys())
    id_map = {nid: i + 1 for i, nid in enumerate(used_node_ids)}
    verts = np.asarray([nodes[nid] for nid in used_node_ids], dtype=np.float64)

    tet_arr = np.asarray(
        [[id_map[t[0]], id_map[t[1]], id_map[t[2]], id_map[t[3]]] for t in tets],
        dtype=np.int32,
    )
    raw_matls = [t[4] for t in tets]
    matl_ids_unique = sorted(set(raw_matls))
    matl_remap = {m: i + 1 for i, m in enumerate(matl_ids_unique)}
    matl_arr = np.asarray([matl_remap[m] for m in raw_matls], dtype=np.int32)

    tet_arr = _ensure_positive_tets(verts, tet_arr)

    surf_map: Dict[Tuple[int, int, int], int] = {}
    if tris:
        raw_surfs = sorted(set(tr[3] for tr in tris))
        surf_remap = {s: i + 1 for i, s in enumerate(raw_surfs)}
        for n0, n1, n2, s in tris:
            key = tuple(sorted((id_map[n0], id_map[n1], id_map[n2])))
            surf_map[key] = surf_remap[s]

    faces, surfs = _extract_external_faces(verts, tet_arr, surf_map if surf_map else None)
    return verts, faces, surfs, tet_arr, matl_arr


def read_vtu_tet_mesh(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read ASCII XML .vtu mesh containing VTK_TETRA (10) or VTK_QUADRATIC_TETRA (24)."""
    tree = ET.parse(path)
    root = tree.getroot()
    piece = root.find(".//Piece")
    if piece is None:
        raise ValueError(f"Invalid VTU file (missing Piece): {path}")

    pts_el = piece.find("./Points/DataArray")
    if pts_el is None or pts_el.text is None:
        raise ValueError(f"Invalid VTU file (missing Points): {path}")
    verts = np.fromstring(pts_el.text, sep=" ", dtype=np.float64).reshape(-1, 3)

    cells_el = piece.find("./Cells")
    arrays = {da.attrib["Name"]: da for da in cells_el.findall("DataArray")}
    conn = np.fromstring(arrays["connectivity"].text, sep=" ", dtype=np.int32)
    offsets = np.fromstring(arrays["offsets"].text, sep=" ", dtype=np.int32)
    ctypes = np.fromstring(arrays["types"].text, sep=" ", dtype=np.int32)

    tets: List[List[int]] = []
    start = 0
    for off, ct in zip(offsets, ctypes):
        c = conn[start:off]
        if ct in (10, 24) and len(c) >= 4:
            tets.append([int(c[0]) + 1, int(c[1]) + 1, int(c[2]) + 1, int(c[3]) + 1])
        start = int(off)
    if not tets:
        raise ValueError(f"No tetrahedral cells found in {path}")
    tet_arr = _ensure_positive_tets(verts, np.asarray(tets, dtype=np.int32))
    matl_arr = np.ones(tet_arr.shape[0], dtype=np.int32)
    faces, surfs = _extract_external_faces(verts, tet_arr)
    return verts, faces, surfs, tet_arr, matl_arr


def _write_fortran_record(f, payload: bytes) -> None:
    hdr = struct.pack("<i", len(payload))
    f.write(hdr)
    f.write(payload)
    f.write(hdr)


def write_bingeom(
    out_path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    surfs: np.ndarray,
    tets: np.ndarray,
) -> None:
    """Write FDS unformatted .bingeom file readable by READ_GEOM(BINARY_FILE=...)."""
    n_verts = int(verts.shape[0])
    n_faces = int(faces.shape[0])
    n_volus = int(tets.shape[0])
    n_surf_id = int(surfs.max()) if surfs.size > 0 else 1
    geom_type = 1  # CAD_GEOM_TYPE

    with out_path.open("wb") as f:
        _write_fortran_record(f, struct.pack("<i", geom_type))
        _write_fortran_record(f, struct.pack("<4i", n_verts, n_faces, n_surf_id, n_volus))
        _write_fortran_record(f, np.asarray(verts, dtype="<f8").ravel().tobytes())
        _write_fortran_record(f, np.asarray(faces, dtype="<i4").ravel().tobytes())
        _write_fortran_record(f, np.asarray(surfs, dtype="<i4").ravel().tobytes())
        if n_volus > 0:
            _write_fortran_record(f, np.asarray(tets, dtype="<i4").ravel().tobytes())


def write_fds_snippet(
    out_path: Path,
    geom_id: str,
    surf_ids: List[str],
    matl_ids: List[str],
    verts: np.ndarray,
    faces: np.ndarray,
    surfs: np.ndarray,
    tets: np.ndarray,
    matls: np.ndarray,
    fea_order: int = 1,
    cell_size: Optional[float] = None,
) -> None:
    """Write inline &GEOM namelist with VERTS, FACES, VOLUS, and MATLS."""
    lines: List[str] = [f"&GEOM ID='{geom_id}', HT3D=T, FEA_ORDER={fea_order}"]
    if cell_size is not None and cell_size > 0.0:
        lines.append(f"      CELL_SIZE={cell_size:.6g}")
    if len(surf_ids) == 1:
        lines.append(f"      SURF_ID='{surf_ids[0]}'")
    else:
        s_str = ",".join(f"'{s}'" for s in surf_ids)
        lines.append(f"      SURF_ID={s_str}")
    if len(matl_ids) == 1:
        lines.append(f"      MATL_ID='{matl_ids[0]}'")
    else:
        m_str = ",".join(f"'{m}'" for m in matl_ids)
        lines.append(f"      MATL_ID={m_str}")

    v_flat = ",".join(f"{x:.8g}" for x in verts.ravel())
    lines.append(f"      VERTS={v_flat}")

    f_entries: List[str] = []
    for i in range(faces.shape[0]):
        f_entries.append(f"{faces[i,0]},{faces[i,1]},{faces[i,2]},{surfs[i]}")
    lines.append("      FACES=" + ",".join(f_entries))

    t_flat = ",".join(str(int(x)) for x in tets.ravel())
    lines.append(f"      VOLUS={t_flat}")

    if len(matl_ids) > 1 or np.any(matls != 1):
        ml_flat = ",".join(str(int(x)) for x in matls.ravel())
        lines.append(f"      MATLS={ml_flat}")

    lines.append("      /")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def convert_vtu_to_vtkhdf(vtu_path: Path, out_path: Path) -> None:
    """Convert an ASCII XML .vtu UnstructuredGrid file to VTKHDF v2.1."""
    import h5py  # Optional dependency only needed for --to-vtkhdf

    tree = ET.parse(vtu_path)
    root = tree.getroot()
    piece = root.find(".//Piece")
    if piece is None:
        raise ValueError(f"Invalid VTU file: {vtu_path}")

    n_pts = int(piece.attrib["NumberOfPoints"])
    n_cells = int(piece.attrib["NumberOfCells"])

    pts_el = piece.find("./Points/DataArray")
    points = np.fromstring(pts_el.text, sep=" ", dtype=np.float64).reshape(n_pts, 3)

    cells_el = piece.find("./Cells")
    c_arrays = {da.attrib["Name"]: da for da in cells_el.findall("DataArray")}
    conn = np.fromstring(c_arrays["connectivity"].text, sep=" ", dtype=np.int64)
    offsets_raw = np.fromstring(c_arrays["offsets"].text, sep=" ", dtype=np.int64)
    offsets = np.concatenate(([0], offsets_raw))
    ctypes = np.fromstring(c_arrays["types"].text, sep=" ", dtype=np.uint8)

    with h5py.File(out_path, "w") as h5:
        grp = h5.create_group("VTKHDF")
        grp.attrs["Version"] = np.asarray([2, 1], dtype=np.int64)
        grp.attrs["Type"] = np.bytes_("UnstructuredGrid")

        grp.create_dataset("NumberOfPoints", data=np.asarray([n_pts], dtype=np.int64))
        grp.create_dataset("NumberOfCells", data=np.asarray([n_cells], dtype=np.int64))
        grp.create_dataset(
            "NumberOfConnectivityIds", data=np.asarray([conn.size], dtype=np.int64)
        )
        grp.create_dataset("Points", data=points)
        grp.create_dataset("Connectivity", data=conn)
        grp.create_dataset("Offsets", data=offsets)
        grp.create_dataset("Types", data=ctypes)

        pd_el = piece.find("./PointData")
        if pd_el is not None:
            pd_grp = grp.create_group("PointData")
            for da in pd_el.findall("DataArray"):
                if da.text is None:
                    continue
                ncomp = int(da.attrib.get("NumberOfComponents", "1"))
                arr = np.fromstring(da.text, sep=" ", dtype=np.float64)
                if ncomp > 1:
                    arr = arr.reshape(n_pts, ncomp)
                pd_grp.create_dataset(da.attrib["Name"], data=arr)

        cd_el = piece.find("./CellData")
        if cd_el is not None:
            cd_grp = grp.create_group("CellData")
            for da in cd_el.findall("DataArray"):
                if da.text is None:
                    continue
                ncomp = int(da.attrib.get("NumberOfComponents", "1"))
                arr = np.fromstring(da.text, sep=" ", dtype=np.float64)
                if ncomp > 1:
                    arr = arr.reshape(n_cells, ncomp)
                cd_grp.create_dataset(da.attrib["Name"], data=arr)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input .msh or .vtu file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output file path")
    parser.add_argument("--format", choices=("fds", "bingeom", "vtkhdf"), default="fds")
    parser.add_argument("--id", default="geom_fea", help="GEOM ID for .fds output")
    parser.add_argument("--surf-id", default="INERT", help="Comma-separated SURF_ID list")
    parser.add_argument("--matl-id", default="STEEL", help="Comma-separated MATL_ID list")
    parser.add_argument("--fea-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--cell-size", type=float, default=None)
    args = parser.parse_args(argv)

    if args.format == "vtkhdf":
        convert_vtu_to_vtkhdf(args.input, args.output)
        return 0

    suffix = args.input.suffix.lower()
    if suffix == ".msh":
        verts, faces, surfs, tets, matls = read_gmsh_msh(args.input)
    elif suffix == ".vtu":
        verts, faces, surfs, tets, matls = read_vtu_tet_mesh(args.input)
    else:
        print(f"Unsupported input suffix: {suffix}", file=sys.stderr)
        return 2

    if args.format == "bingeom":
        write_bingeom(args.output, verts, faces, surfs, tets)
    else:
        surf_ids = [s.strip() for s in args.surf_id.split(",") if s.strip()]
        matl_ids = [m.strip() for m in args.matl_id.split(",") if m.strip()]
        write_fds_snippet(
            args.output,
            args.id,
            surf_ids,
            matl_ids,
            verts,
            faces,
            surfs,
            tets,
            matls,
            fea_order=args.fea_order,
            cell_size=args.cell_size,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
