#!/usr/bin/env python3
"""Cross-platform FDS automatic radiation solver configurator & live Pareto sweep CLI.

Standard-library-only Python 3.8+ tool (Windows, Linux, macOS) that:
1. Parses any .fds input deck to estimate D*/dx, Hottel mean beam length L_dom,
   optical depth tau, and Kim & Trouve (2023) critical angle count N_crit.
2. Recommends an accuracy-targeted &RADI configuration using Baum's Rule
   (either the single-switch RADIATION_ACCURACY='AUTO' block for unified FDS
   or an explicit stock NIST FDS 6 compatible block via --stock-fds).
3. Optionally runs a short live frozen-snapshot Pareto calibration sweep via
   --live-sweep --fds <fds_binary> [--mpiexec <mpiexec>] [--np <N>].
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

NAMELIST_RE = re.compile(r"&([A-Za-z_][A-Za-z0-9_]*)\s*(.*?)/", re.DOTALL)
KV_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*=\s*"
    r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|[^,\n]+(?:,\s*[-+0-9.eEdD]+)*)",
    re.DOTALL,
)


def _strip_comments(text: str) -> str:
    lines: List[str] = []
    for raw in text.splitlines():
        in_s = False
        in_d = False
        out: List[str] = []
        for ch in raw:
            if ch == "'" and not in_d:
                in_s = not in_s
            elif ch == '"' and not in_s:
                in_d = not in_d
            elif ch == "!" and not in_s and not in_d:
                break
            out.append(ch)
        lines.append("".join(out))
    return "\n".join(lines)


def _parse_floats(val: str) -> List[float]:
    cleaned = val.strip().strip("'\"")
    nums: List[float] = []
    for tok in re.split(r"[,\s]+", cleaned):
        if not tok:
            continue
        try:
            nums.append(float(tok.replace("D", "E").replace("d", "e")))
        except ValueError:
            pass
    return nums


def _parse_bool(val: str) -> Optional[bool]:
    u = val.strip().strip("'\"").upper()
    if u in (".TRUE.", "TRUE", "T"):
        return True
    if u in (".FALSE.", "FALSE", "F"):
        return False
    return None


def _parse_str(val: str) -> str:
    return val.strip().strip("'\"")


def parse_fds_namelists(text: str) -> List[Tuple[str, Dict[str, str]]]:
    clean = _strip_comments(text)
    records: List[Tuple[str, Dict[str, str]]] = []
    for m in NAMELIST_RE.finditer(clean):
        group = m.group(1).upper()
        body = m.group(2)
        params: Dict[str, str] = {}
        # Split key=value pairs respecting quotes
        i = 0
        n = len(body)
        while i < n:
            while i < n and body[i] in " \t\r\n,":
                i += 1
            if i >= n:
                break
            eq = body.find("=", i)
            if eq < 0:
                break
            key = body[i:eq].strip().upper()
            j = eq + 1
            while j < n and body[j] in " \t\r\n":
                j += 1
            # Scan value until next key= token outside quotes
            in_s = False
            in_d = False
            val_start = j
            val_end = n
            k = j
            while k < n:
                ch = body[k]
                if ch == "'" and not in_d:
                    in_s = not in_s
                elif ch == '"' and not in_s:
                    in_d = not in_d
                elif not in_s and not in_d and ch in ", \t\r\n":
                    # Peek ahead to see if next token is KEY=
                    m_next = re.match(r"[\s,]*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*=", body[k:])
                    if m_next:
                        val_end = k
                        break
                k += 1
            params[key] = body[val_start:val_end].strip().rstrip(",").strip()
            i = val_end
        records.append((group, params))
    return records


@dataclass
class AutoRadiationRecommendation:
    chid: str
    accuracy_mode: str
    tolerance: float
    mesh_count: int
    total_cells: int
    dx_fire_m: float
    domain_l_dom_m: float
    estimated_hrr_kw: float
    d_star_m: float
    d_star_over_dx: float
    flame_area_m2: float
    max_target_dist_m: float
    n_crit_est: float
    tau_est: float
    spectral_model: str
    number_spectral_bands: int
    number_radiation_angles: int
    thurgood_order: int
    time_step_increment: int
    band_increment: int
    radiation_fp32: bool
    farfield_radiation_coarsen: bool
    adaptive_radiation_stepping: bool
    radiation_source_split: bool
    radiation_bg_angle_increment: int
    predictive_chi_r: bool
    auto_path_length: bool
    ray_trace_rays: int
    hybrid_qmc_recommended: bool
    kba_compatible: bool


def analyze_fds_deck(
    fds_path: Path,
    accuracy: str = "AUTO",
    tolerance: Optional[float] = None,
) -> AutoRadiationRecommendation:
    fds_path = fds_path.resolve()
    text = fds_path.read_text(encoding="utf-8", errors="replace")
    records = parse_fds_namelists(text)

    chid = fds_path.stem
    meshes: List[Tuple[Tuple[int, int, int], Tuple[float, float, float, float, float, float]]] = []
    surfs: Dict[str, Dict[str, str]] = {}
    vents: List[Dict[str, str]] = []
    inits: List[Dict[str, str]] = []
    reacs: List[Dict[str, str]] = []
    devcs: List[Dict[str, str]] = []
    parts: List[Dict[str, str]] = []
    has_radf = False
    has_geom = False
    kappa0 = -1.0

    for grp, p in records:
        if grp == "HEAD" and "CHID" in p:
            chid = _parse_str(p["CHID"])
        elif grp == "MESH":
            ijk = [int(round(v)) for v in _parse_floats(p.get("IJK", ""))]
            xb = _parse_floats(p.get("XB", ""))
            if len(ijk) == 3 and len(xb) == 6:
                meshes.append(((ijk[0], ijk[1], ijk[2]), (xb[0], xb[1], xb[2], xb[3], xb[4], xb[5])))
        elif grp == "SURF" and "ID" in p:
            surfs[_parse_str(p["ID"]).upper()] = p
        elif grp == "VENT":
            vents.append(p)
        elif grp == "INIT":
            inits.append(p)
        elif grp == "REAC":
            reacs.append(p)
        elif grp == "DEVC":
            devcs.append(p)
        elif grp == "PART":
            parts.append(p)
        elif grp == "RADF":
            has_radf = True
        elif grp == "GEOM":
            has_geom = True
        elif grp == "RADI" and "KAPPA0" in p:
            vals = _parse_floats(p["KAPPA0"])
            if vals:
                kappa0 = vals[0]

    if not meshes:
        raise ValueError(f"No valid &MESH lines found in {fds_path}")

    xs_min = min(xb[0] for _, xb in meshes)
    xf_max = max(xb[1] for _, xb in meshes)
    ys_min = min(xb[2] for _, xb in meshes)
    yf_max = max(xb[3] for _, xb in meshes)
    zs_min = min(xb[4] for _, xb in meshes)
    zf_max = max(xb[5] for _, xb in meshes)

    lx = max(1e-6, xf_max - xs_min)
    ly = max(1e-6, yf_max - ys_min)
    lz = max(1e-6, zf_max - zs_min)
    vol_dom = lx * ly * lz
    area_dom = 2.0 * (lx * ly + ly * lz + lz * lx)
    l_dom = min(3.84, max(0.015, 3.6 * vol_dom / max(area_dom, 1e-12)))

    total_cells = sum(ijk[0] * ijk[1] * ijk[2] for ijk, _ in meshes)
    dx_list = []
    for (ni, nj, nk), (x1, x2, y1, y2, z1, z2) in meshes:
        dx = abs(x2 - x1) / max(1, ni)
        dy = abs(y2 - y1) / max(1, nj)
        dz = abs(z2 - z1) / max(1, nk)
        dx_list.append((dx * dy * dz) ** (1.0 / 3.0))
    dx_fire = min(dx_list) if dx_list else 0.1

    # Estimate fire area, HRR (kW), centroid
    a_fire = 0.0
    q_est_kw = 0.0
    xf_sum = yf_sum = zf_sum = 0.0
    for v in vents:
        sid = _parse_str(v.get("SURF_ID", "")).upper()
        if sid not in surfs:
            continue
        sf = surfs[sid]
        hrrpua_vals = _parse_floats(sf.get("HRRPUA", ""))
        hrrpua = hrrpua_vals[0] if hrrpua_vals else 0.0
        if hrrpua <= 0.0:
            continue
        xb = _parse_floats(v.get("XB", ""))
        if len(xb) != 6:
            continue
        dxv = abs(xb[1] - xb[0])
        dyv = abs(xb[3] - xb[2])
        dzv = abs(xb[5] - xb[4])
        if dxv < 1e-6:
            da = dyv * dzv
        elif dyv < 1e-6:
            da = dxv * dzv
        else:
            da = dxv * dyv
        if da > 0.0:
            a_fire += da
            q_est_kw += da * hrrpua
            xf_sum += da * 0.5 * (xb[0] + xb[1])
            yf_sum += da * 0.5 * (xb[2] + xb[3])
            zf_sum += da * 0.5 * (xb[4] + xb[5])

    for ini in inits:
        hpv = _parse_floats(ini.get("HRRPUV", ""))
        if not hpv or hpv[0] <= 0.0:
            continue
        xb = _parse_floats(ini.get("XB", ""))
        if len(xb) != 6:
            continue
        vol_i = abs(xb[1] - xb[0]) * abs(xb[3] - xb[2]) * abs(xb[5] - xb[4])
        da = vol_i ** (2.0 / 3.0)
        if da > 0.0:
            a_fire += da
            q_est_kw += vol_i * hpv[0]
            xf_sum += da * 0.5 * (xb[0] + xb[1])
            yf_sum += da * 0.5 * (xb[2] + xb[3])
            zf_sum += da * 0.5 * (xb[4] + xb[5])

    if a_fire > 1e-9:
        x_fire = xf_sum / a_fire
        y_fire = yf_sum / a_fire
        z_fire = zf_sum / a_fire
        d_eq = math.sqrt(4.0 * a_fire / math.pi)
        if q_est_kw > 1e-9:
            d_star = (q_est_kw / 1116.0) ** 0.4
            l_flame = max(0.1, 0.235 * (q_est_kw ** 0.4) - 1.02 * d_eq)
        else:
            d_star = d_eq
            l_flame = max(0.1, d_eq)
        s_flame = max(a_fire, l_flame * d_eq)
        z_fire += 0.5 * l_flame
    else:
        x_fire = 0.5 * (xs_min + xf_max)
        y_fire = 0.5 * (ys_min + yf_max)
        z_fire = 0.5 * (zs_min + zf_max)
        d_star = 0.0
        s_flame = max(0.25, 0.04 * (vol_dom ** (2.0 / 3.0)))

    d_star_dx = d_star / max(dx_fire, 1e-9)

    acc_upper = accuracy.strip().upper()
    if tolerance is not None and tolerance > 0.0:
        eps_tol = min(0.25, max(0.005, tolerance))
    elif acc_upper in ("SCOPING", "FAST"):
        eps_tol = 0.10
    elif acc_upper in ("ENGINEERING", "BALANCED"):
        eps_tol = 0.05
    elif acc_upper in ("BENCHMARK", "VV", "HIGH"):
        eps_tol = 0.02
    else:
        acc_upper = "AUTO"
        eps_tol = min(0.10, max(0.02, 0.5 * dx_fire / d_star)) if d_star > 0.05 else 0.05

    # Max target distance for heat-flux / radiometer devices
    r_max = 0.0
    n_hf = 0
    for dv in devcs:
        q = _parse_str(dv.get("QUANTITY", "")).upper()
        is_hf = (
            ("HEAT FLUX" in q and "CONVECTIVE" not in q and "CONDENSATION" not in q)
            or "RADIOMETER" in q
            or "INTEGRATED INTENSITY" in q
        )
        if not is_hf:
            continue
        xyz = _parse_floats(dv.get("XYZ", ""))
        xb = _parse_floats(dv.get("XB", ""))
        if len(xyz) == 3:
            xd, yd, zd = xyz
        elif len(xb) == 6:
            xd, yd, zd = 0.5 * (xb[0] + xb[1]), 0.5 * (xb[2] + xb[3]), 0.5 * (xb[4] + xb[5])
        else:
            continue
        dist = math.sqrt((xd - x_fire) ** 2 + (yd - y_fire) ** 2 + (zd - z_fire) ** 2)
        if dist > 1e-9:
            n_hf += 1
            r_max = max(r_max, dist)
    if n_hf == 0:
        r_max = 0.5 * math.sqrt(lx * lx + ly * ly + lz * lz)

    c_ncrit = min(12.0, max(4.0, 0.25 / max(eps_tol, 0.005)))
    n_crit = c_ncrit * 4.0 * math.pi * (r_max * r_max) / max(s_flame, 0.01)

    max_soot = 0.0
    for rc in reacs:
        sy = _parse_floats(rc.get("SOOT_YIELD", ""))
        if sy:
            max_soot = max(max_soot, sy[0])
    has_spray = any(
        "WATER" in _parse_str(pt.get("SPEC_ID", "")).upper() or "DIAMETER" in pt
        for pt in parts
    )
    has_combustible = any("MATL_ID" in sf or _parse_bool(sf.get("BURN_AWAY", "")) for sf in surfs.values())
    has_fire = (len(reacs) > 0) or (q_est_kw > 0.0) or has_combustible
    tau_est = (0.35 + 8.0 * max_soot) * l_dom if has_fire else 0.02 * l_dom

    predictive_chi_r = False
    auto_path_length = False
    band_inc = 1
    if eps_tol >= 0.08 or (tau_est < 0.05 and not has_spray):
        spectral_model = "GRAY"
        nsb = 1
        auto_path_length = kappa0 < 0.0
    elif eps_tol > 0.025 and has_fire:
        spectral_model = "FSK-3"
        nsb = 3
        band_inc = 1
    elif has_fire:
        if eps_tol > 0.010:
            spectral_model = "FSK-4"
            nsb = 4
            band_inc = 1
        else:
            nsb = 10
            spectral_model = f"SWG-{nsb}"
            if d_star_dx >= 18.0 and eps_tol <= 0.015:
                predictive_chi_r = True
    else:
        spectral_model = "GRAY"
        nsb = 1
        auto_path_length = kappa0 < 0.0

    if n_crit <= 32.0:
        nra = 32
    elif n_crit <= 96.0:
        nra = 96
    elif n_crit <= 128.0:
        nra = 128
    else:
        nra = 96 if eps_tol >= 0.04 else 128
    hybrid_qmc = n_crit > float(nra)

    if eps_tol <= 0.025:
        tsi = 2
    elif eps_tol <= 0.06:
        tsi = 3
    else:
        tsi = 4

    rad_fp32 = (eps_tol >= 0.015) and (not has_geom) and (not has_radf)
    coarsen = (len(meshes) > 1) and (eps_tol >= 0.03) and (not has_geom)
    adapt = (len(meshes) > 1) and (eps_tol >= 0.03)
    split = (eps_tol >= 0.04) and (not has_geom) and (not has_radf)
    bg_inc = 4 if eps_tol >= 0.06 else 2
    rt_rays = min(2048, max(128, 64 * int(round(1.5 / max(64.0 * eps_tol * eps_tol, 1e-6)))))

    return AutoRadiationRecommendation(
        chid=chid,
        accuracy_mode=acc_upper,
        tolerance=round(eps_tol, 4),
        mesh_count=len(meshes),
        total_cells=total_cells,
        dx_fire_m=round(dx_fire, 4),
        domain_l_dom_m=round(l_dom, 4),
        estimated_hrr_kw=round(q_est_kw, 2),
        d_star_m=round(d_star, 4),
        d_star_over_dx=round(d_star_dx, 2),
        flame_area_m2=round(s_flame, 4),
        max_target_dist_m=round(r_max, 3),
        n_crit_est=round(n_crit, 1),
        tau_est=round(tau_est, 4),
        spectral_model=spectral_model,
        number_spectral_bands=nsb,
        number_radiation_angles=nra,
        thurgood_order=0,
        time_step_increment=tsi,
        band_increment=band_inc,
        radiation_fp32=rad_fp32,
        farfield_radiation_coarsen=coarsen,
        adaptive_radiation_stepping=adapt,
        radiation_source_split=split,
        radiation_bg_angle_increment=bg_inc,
        predictive_chi_r=predictive_chi_r,
        auto_path_length=auto_path_length,
        ray_trace_rays=rt_rays,
        hybrid_qmc_recommended=hybrid_qmc,
        kba_compatible=(not has_geom),
    )


def format_fds_radi_block(rec: AutoRadiationRecommendation, stock_fds: bool = False) -> str:
    if stock_fds:
        # Stock NIST FDS 6 compatible block (standard keywords only)
        nra_stock = min(500, max(100, int(math.ceil(rec.n_crit_est / 20.0) * 20)))
        parts = [
            f"NUMBER_RADIATION_ANGLES={nra_stock}",
            f"TIME_STEP_INCREMENT={rec.time_step_increment}",
            "ANGLE_INCREMENT=1",
        ]
        if rec.spectral_model.startswith("WSGG") or rec.spectral_model.startswith("FSK"):
            parts.append("WSGG_MODEL=.TRUE.")
        elif rec.spectral_model.startswith("SWG"):
            parts.append("WIDE_BAND_MODEL=.TRUE.")
        return "&RADI " + ", ".join(parts) + " /"

    parts = [f"RADIATION_ACCURACY='{rec.accuracy_mode}'"]
    if rec.accuracy_mode == "AUTO":
        parts.append("AUTO_RADIATION_SWEEP=.TRUE.")
    else:
        parts.append(f"RADIATION_TOLERANCE={rec.tolerance:.4g}")
        parts.append("AUTO_RADIATION_SWEEP=.TRUE.")
    return "&RADI " + ", ".join(parts) + " /"


def run_live_sweep(
    fds_path: Path,
    fds_bin: Path,
    mpiexec: Optional[str],
    np_ranks: int,
    t_end: float,
    accuracy: str,
    tolerance: Optional[float],
) -> Tuple[int, Optional[List[Dict[str, str]]]]:
    fds_path = fds_path.resolve()
    fds_bin = fds_bin.resolve()
    text = fds_path.read_text(encoding="utf-8", errors="replace")
    # Rewrite T_END and inject &RADI RADIATION_ACCURACY=... AUTO_RADIATION_SWEEP=.TRUE. /
    t_end_re = re.compile(r"(T_END\s*=\s*)[-+]?[0-9.]+(?:[eEdD][-+]?[0-9]+)?", re.IGNORECASE)
    if t_end_re.search(text):
        mod_text = t_end_re.sub(rf"\g<1>{t_end:.4g}", text, count=1)
    else:
        mod_text = text.replace("&TAIL /", f"&TIME T_END={t_end:.4g} /\n&TAIL /")

    radi_line = f"&RADI RADIATION_ACCURACY='{accuracy.upper()}', AUTO_RADIATION_SWEEP=.TRUE."
    if tolerance is not None and tolerance > 0.0:
        radi_line += f", RADIATION_TOLERANCE={tolerance:.4g}"
    radi_line += " /"
    # Replace existing &RADI or insert before &TAIL
    radi_re = re.compile(r"&RADI\b.*?/", re.IGNORECASE | re.DOTALL)
    if radi_re.search(mod_text):
        mod_text = radi_re.sub(radi_line, mod_text, count=1)
    else:
        mod_text = mod_text.replace("&TAIL /", f"{radi_line}\n&TAIL /")

    rec = analyze_fds_deck(fds_path, accuracy=accuracy, tolerance=tolerance)
    with tempfile.TemporaryDirectory(prefix="fds_rad_auto_sweep_") as tmpdir:
        tmp_fds = Path(tmpdir) / fds_path.name
        tmp_fds.write_text(mod_text, encoding="utf-8")

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        if np_ranks > 1:
            mpi_cmd = mpiexec or shutil.which("mpiexec") or shutil.which("mpirun")
            if not mpi_cmd:
                raise RuntimeError("mpiexec/mpirun not found in PATH for --np > 1")
            cmd = [mpi_cmd, "-np", str(np_ranks), str(fds_bin), tmp_fds.name]
        else:
            cmd = [str(fds_bin), tmp_fds.name]

        proc = subprocess.run(cmd, cwd=tmpdir, env=env, capture_output=True, text=True)
        sweep_csv = Path(tmpdir) / f"{rec.chid}_rad_auto_sweep.csv"
        rows: Optional[List[Dict[str, str]]] = None
        if sweep_csv.exists():
            with sweep_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr[-2000:] if proc.stderr else proc.stdout[-2000:])
        return proc.returncode, rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="OS-agnostic FDS Automatic Radiation Solver Configurator & Live Pareto Sweep CLI"
    )
    parser.add_argument("--input", "-i", required=True, type=Path, help="Path to .fds input deck")
    parser.add_argument(
        "--accuracy",
        default="AUTO",
        choices=["AUTO", "SCOPING", "ENGINEERING", "BENCHMARK"],
        help="Target accuracy tier (default: AUTO via Baum's Rule dx/D*)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Explicit relative heat-flux/divergence error tolerance (e.g., 0.05)",
    )
    parser.add_argument("--emit-fds", action="store_true", help="Print only the ready-to-paste &RADI line")
    parser.add_argument("--stock-fds", action="store_true", help="Emit stock NIST FDS 6 compatible &RADI line")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    parser.add_argument("--live-sweep", action="store_true", help="Run live in-solver frozen-snapshot Pareto sweep")
    parser.add_argument("--fds", type=Path, default=None, help="Path to FDS executable for --live-sweep")
    parser.add_argument("--mpiexec", type=str, default=None, help="Path to mpiexec/mpirun (optional)")
    parser.add_argument("--np", type=int, default=1, help="Number of MPI ranks for --live-sweep")
    parser.add_argument("--t-end", type=float, default=1.0, help="Short simulation T_END (s) for --live-sweep")
    args = parser.parse_args(argv)

    rec = analyze_fds_deck(args.input, accuracy=args.accuracy, tolerance=args.tolerance)

    if args.live_sweep:
        if args.fds is None or not args.fds.exists():
            parser.error("--live-sweep requires --fds pointing to an existing FDS binary")
        rc, rows = run_live_sweep(
            args.input, args.fds, args.mpiexec, max(1, args.np), args.t_end, args.accuracy, args.tolerance
        )
        if args.json:
            print(json.dumps({"recommendation": asdict(rec), "exit_code": rc, "sweep_rows": rows}, indent=2))
            return rc
        print(f"Live sweep exit code: {rc}")
        if rows:
            print(f"{'Candidate':<20} {'WallTime(s)':>11} {'Speedup':>8} {'ErrMax':>10} {'Pass':>5} {'Selected':>8}")
            for r in rows:
                p_val = (r.get("Pass") or "").strip()
                s_val = (r.get("Selected") or "").strip()
                print(
                    f"{(r.get('Candidate') or ''):<20} {float(r.get('WallTime_s') or 0.0):11.4f} "
                    f"{float(r.get('Speedup') or 0.0):7.2f}x {float(r.get('ErrMax') or 0.0):10.4e} "
                    f"{p_val:>5} {s_val:>8}"
                )
        else:
            print("No *_rad_auto_sweep.csv produced (fire/wall power may not have exceeded 5 kW within T_END).")
        return rc

    if args.emit_fds:
        print(format_fds_radi_block(rec, stock_fds=args.stock_fds))
        return 0

    if args.json:
        payload = asdict(rec)
        payload["fds_radi_block"] = format_fds_radi_block(rec, stock_fds=args.stock_fds)
        print(json.dumps(payload, indent=2))
        return 0

    print(f"FDS Automatic Radiation Analysis: {args.input.name} (CHID={rec.chid})")
    print(f"  Meshes / Cells         : {rec.mesh_count} meshes, {rec.total_cells:,} cells (dx_fire={rec.dx_fire_m} m)")
    print(f"  Fire / Optical Metrics : Q={rec.estimated_hrr_kw:.1f} kW, D*/dx={rec.d_star_over_dx:.2f}, "
          f"L_dom={rec.domain_l_dom_m:.3f} m, tau={rec.tau_est:.3f}")
    print(f"  Kim-Trouve N_crit      : {rec.n_crit_est:.1f} (R_max={rec.max_target_dist_m:.2f} m, S_flame={rec.flame_area_m2:.3f} m2)")
    print(f"  Accuracy Tier / Tol    : {rec.accuracy_mode} (eps_tol={rec.tolerance:.4f})")
    print(f"  Spectral Closure       : {rec.spectral_model} (NSB={rec.number_spectral_bands}, "
          f"AUTO_PATH_LENGTH={rec.auto_path_length}, PREDICTIVE_CHI_R={rec.predictive_chi_r})")
    print(f"  Angular & QMC Hybrid   : S3 conical Laguerre (NRA={rec.number_radiation_angles}), "
          f"QMC hybrid={rec.hybrid_qmc_recommended} (RAY_TRACE_RAYS={rec.ray_trace_rays})")
    print(f"  KBA-Safe Reductions    : KBA={rec.kba_compatible}, FP32={rec.radiation_fp32}, "
          f"COARSEN={rec.farfield_radiation_coarsen}, ADAPT={rec.adaptive_radiation_stepping}, "
          f"SPLIT={rec.radiation_source_split}, TSI={rec.time_step_increment}, BINC={rec.band_increment}")
    print(f"  Recommended &RADI      : {format_fds_radi_block(rec, stock_fds=args.stock_fds)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
