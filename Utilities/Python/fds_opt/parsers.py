"""
Unit-aware parsers for FDS output artifacts (*_devc.csv, *_hrr.csv, *_hvac.csv, *_tga.csv, *.out)
and experimental CSV benchmarks.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


_KNOWN_UNIT_TOKENS = {
    "s", "c", "k", "m", "m/s", "m2", "m3", "m3/s", "kg", "g", "kg/s", "g/s",
    "kg/kg", "g/g", "kg/m2", "kg/m3", "kw", "w", "kw/m2", "w/m2", "kw/m3",
    "pa", "1/s", "w/g", "j/g", "", "---", "mol/mol", "ppm",
}


def _clean_token(tok: str) -> str:
    return tok.strip().strip('"').strip("'").strip()


@dataclass
class FDSCSVData:
    """Parsed FDS (2-header-row) or standard (1-header-row) CSV dataset with explicit units."""

    path: Path
    columns: Dict[str, np.ndarray]
    units: Dict[str, str]
    column_order: List[str] = field(default_factory=list)

    def has_column(self, col_id: str) -> bool:
        return col_id in self.columns

    def get_series(self, col_id: str, target_unit: Optional[str] = None) -> np.ndarray:
        """
        Retrieve column data with optional strict unit conversion:
        - Temperature: 'C' <-> 'K'
        - Heat Flux / Power density: 'W/m2' <-> 'kW/m2', 'W' <-> 'kW'
        - Mass: 'kg' <-> 'g'
        """
        if col_id not in self.columns:
            raise KeyError(
                f"Column '{col_id}' not found in {self.path.name}. "
                f"Available: {list(self.columns.keys())}"
            )
        arr = np.array(self.columns[col_id], dtype=float, copy=True)
        if target_unit is None:
            return arr

        src_unit = self.units.get(col_id, "").strip()
        if not src_unit or src_unit.lower() == target_unit.strip().lower():
            return arr

        su = src_unit.lower()
        tu = target_unit.strip().lower()

        # Temperature conversions
        if su in ("c", "degc", "°c") and tu == "k":
            return arr + 273.15
        if su == "k" and tu in ("c", "degc", "°c"):
            return arr - 273.15

        # Heat flux conversions
        if su in ("w/m2", "w/m^2") and tu in ("kw/m2", "kw/m^2"):
            return arr * 1.0e-3
        if su in ("kw/m2", "kw/m^2") and tu in ("w/m2", "w/m^2"):
            return arr * 1.0e3

        # Power conversions
        if su == "w" and tu == "kw":
            return arr * 1.0e-3
        if su == "kw" and tu == "w":
            return arr * 1.0e3

        # Mass conversions
        if su == "kg" and tu == "g":
            return arr * 1.0e3
        if su == "g" and tu == "kg":
            return arr * 1.0e-3

        raise ValueError(
            f"Unsupported unit conversion for column '{col_id}' in {self.path.name}: "
            f"'{src_unit}' -> '{target_unit}'"
        )


def _looks_like_fds_units_row(row0: List[str], row1: List[str]) -> bool:
    """Detect FDS 2-line header format (row 0 = units, row 1 = column IDs)."""
    if not row0 or not row1:
        return False
    # If row1 starts with numeric data, row0 is a single header row
    first_r1 = _clean_token(row1[0])
    try:
        float(first_r1)
        return False
    except ValueError:
        pass

    # Both row0 and row1 are non-numeric strings -> standard FDS 2-row header
    t0 = _clean_token(row0[0]).lower()
    t1 = _clean_token(row1[0]).lower()
    if t0 in _KNOWN_UNIT_TOKENS or t1 in ("time", "f", "temp"):
        return True
    return False


def parse_fds_csv(csv_path: str | Path) -> FDSCSVData:
    """
    Parse an FDS CSV (*_devc.csv, *_hrr.csv, *_hvac.csv, *_tga.csv) or 1-header experimental CSV.
    Handles missing/blank cells gracefully as NaN.
    """
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"CSV file does not exist: {p}")

    rows: List[List[str]] = []
    with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            rows.append(r)

    if len(rows) < 2:
        raise ValueError(f"CSV file {p} has fewer than 2 non-empty rows.")

    is_two_row = _looks_like_fds_units_row(rows[0], rows[1])
    if is_two_row:
        raw_units = [_clean_token(c) for c in rows[0]]
        raw_cols = [_clean_token(c) for c in rows[1]]
        data_rows = rows[2:]
    else:
        raw_cols = [_clean_token(c) for c in rows[0]]
        raw_units = ["" for _ in raw_cols]
        data_rows = rows[1:]

    # Deduplicate column names if needed while preserving order
    col_names: List[str] = []
    seen: Dict[str, int] = {}
    for c in raw_cols:
        if c in seen:
            seen[c] += 1
            col_names.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            col_names.append(c)

    units_map: Dict[str, str] = {}
    for idx, cname in enumerate(col_names):
        units_map[cname] = raw_units[idx] if idx < len(raw_units) else ""

    n_cols = len(col_names)
    n_rows = len(data_rows)
    mat = np.full((n_rows, n_cols), np.nan, dtype=float)

    for i, r in enumerate(data_rows):
        lim = min(len(r), n_cols)
        for j in range(lim):
            val_s = r[j].strip()
            if not val_s or val_s.lower() == "nan":
                mat[i, j] = math.nan
            else:
                try:
                    mat[i, j] = float(val_s)
                except ValueError:
                    mat[i, j] = math.nan

    columns = {cname: mat[:, j] for j, cname in enumerate(col_names)}
    return FDSCSVData(path=p, columns=columns, units=units_map, column_order=col_names)


@dataclass
class FDSOutSummary:
    """Parsed diagnostics and timing metrics from an FDS *.out file."""

    path: Path
    completed_normally: bool
    error_message: Optional[str]
    fds_revision: str
    total_wall_clock_s: Optional[float]
    total_cpu_time_s: Optional[float]
    total_cells: int
    mesh_dimensions: List[tuple[int, int, int]]
    num_time_steps: int


_RE_REVISION = re.compile(r"Revision\s*:\s*(.+)")
_RE_WALL_CLOCK = re.compile(r"Total Elapsed Wall Clock Time \(s\):\s*([0-9.Ee+-]+)")
_RE_CPU_TIME = re.compile(r"Total CPU Time \(s\):\s*([0-9.Ee+-]+)")
_RE_GRID_DIMS = re.compile(
    r"Cells in the X Direction\s+(\d+)\s+"
    r"Cells in the Y Direction\s+(\d+)\s+"
    r"Cells in the Z Direction\s+(\d+)"
)
_RE_TOTAL_CELLS = re.compile(r"Total Number of Grid Cells\s+(\d+)")
_RE_TIMESTEP = re.compile(r"Time Step\s+(\d+)\s+")
_RE_ERROR = re.compile(r"(ERROR(?:\(\d+\))?:.+)")


def parse_fds_out(out_path: str | Path, is_tga: bool = False) -> FDSOutSummary:
    """Parse FDS *.out (and companion *_cpu.csv) for completion status, grid cells, and timing."""
    p = Path(out_path)
    if not p.exists():
        return FDSOutSummary(
            path=p,
            completed_normally=False,
            error_message=f"Missing .out file: {p}",
            fds_revision="unknown",
            total_wall_clock_s=None,
            total_cpu_time_s=None,
            total_cells=0,
            mesh_dimensions=[],
            num_time_steps=0,
        )

    text = p.read_text(encoding="utf-8", errors="replace")

    rev_match = _RE_REVISION.search(text)
    revision = rev_match.group(1).strip() if rev_match else "unknown"

    wall_match = _RE_WALL_CLOCK.search(text)
    wall_s = float(wall_match.group(1)) if wall_match else None

    cpu_match = _RE_CPU_TIME.search(text)
    cpu_s = float(cpu_match.group(1)) if cpu_match else None
    if cpu_s is None:
        cpu_csv = p.with_name(f"{p.stem}_cpu.csv")
        if cpu_csv.exists():
            try:
                lines = [ln.strip() for ln in cpu_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if len(lines) >= 2:
                    cpu_s = sum(float(ln.split(",")[-1].strip()) for ln in lines[1:])
            except (ValueError, IndexError):
                pass

    mesh_dims: List[tuple[int, int, int]] = []
    total_cells = 0
    for m in _RE_GRID_DIMS.finditer(text):
        nx, ny, nz = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mesh_dims.append((nx, ny, nz))
        total_cells += nx * ny * nz
    if total_cells == 0:
        tc_match = _RE_TOTAL_CELLS.search(text)
        if tc_match:
            total_cells = int(tc_match.group(1))

    ts_matches = _RE_TIMESTEP.findall(text)
    max_ts = max((int(t) for t in ts_matches), default=0)

    err_matches = _RE_ERROR.findall(text)
    err_msg = "; ".join(e.strip() for e in err_matches) if err_matches else None

    completed = (
        "STOP: FDS completed normally" in text
        or "STOP: FDS completed successfully" in text
    )
    if not completed and is_tga and ("STOP: TGA" in text or "TGA analysis" in text):
        completed = True
    if err_msg:
        completed = False

    return FDSOutSummary(
        path=p,
        completed_normally=completed,
        error_message=err_msg,
        fds_revision=revision,
        total_wall_clock_s=wall_s,
        total_cpu_time_s=cpu_s,
        total_cells=total_cells,
        mesh_dimensions=mesh_dims,
        num_time_steps=max_ts,
    )
