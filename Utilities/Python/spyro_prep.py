#!/usr/bin/env python3
"""Prepare, diagnose, and convert cone calorimeter CSV datasets into FDS SPyro input blocks.

Features:
- Accepts one or more cone calorimeter CSV files (time vs. HRRPUA in kW/m2).
- Trims pre-ignition baselines using --t-ign (auto-detected if omitted).
- Computes total heat release (THR), warns on non-zero truncated tails, and builds
  normalized conversion curves xi in [0, 1] -> eta(xi) = HRRPUA / q_ref'' for collapse checks.
- Fits Flux-Time Product parameters (FTP_Q_CR, FTP_N, FTP_CR) and an effective
  IGNITION_TEMPERATURE when two or more irradiance levels with --t-ign are provided.
- Emits ready-to-paste FDS &SURF and &RAMP blocks (optionally to --out-fds).
- Optionally renders a Type-1-font diagnostic PDF via fdsplotlib (--plot-pdf).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _load_curve(path: Path, time_col: int, hrr_col: int) -> Tuple[np.ndarray, np.ndarray]:
    """Read a two-column numeric CSV curve (skipping non-numeric header rows)."""
    t_vals: List[float] = []
    q_vals: List[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) <= max(time_col, hrr_col):
                continue
            try:
                t_val = float(row[time_col].strip())
                q_val = float(row[hrr_col].strip())
            except ValueError:
                continue
            if math.isfinite(t_val) and math.isfinite(q_val):
                t_vals.append(t_val)
                q_vals.append(max(0.0, q_val))
    if len(t_vals) < 2:
        raise ValueError(f"Insufficient numeric data points in {path}")
    t_arr = np.asarray(t_vals, dtype=float)
    q_arr = np.asarray(q_vals, dtype=float)
    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    q_arr = q_arr[order]
    uniq_t, uniq_idx = np.unique(t_arr, return_index=True)
    return uniq_t, q_arr[uniq_idx]


def _trim_baseline(
    t_arr: np.ndarray,
    q_arr: np.ndarray,
    t_ign: Optional[float],
    threshold_kwm2: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Shift time so ignition starts at t=0 s, prepending (0, 0) if absent."""
    if t_ign is None:
        idx_hits = np.where(q_arr >= threshold_kwm2)[0]
        if idx_hits.size > 0:
            t_ign_eff = float(t_arr[max(0, int(idx_hits[0]) - 1)])
        else:
            t_ign_eff = float(t_arr[0])
    else:
        t_ign_eff = float(t_ign)

    mask = t_arr >= t_ign_eff
    if np.count_nonzero(mask) < 2:
        raise ValueError("Trimming at t_ign leaves fewer than 2 data points")
    t_trim = t_arr[mask] - t_ign_eff
    q_trim = q_arr[mask].copy()
    if t_trim[0] > 1.0e-9:
        t_trim = np.concatenate(([0.0], t_trim))
        q_trim = np.concatenate(([0.0], q_trim))
    else:
        t_trim[0] = 0.0
    return t_trim, q_trim, t_ign_eff


def _compute_conversion_curve(
    t_arr: np.ndarray,
    q_arr: np.ndarray,
    q_ref_kwm2: float,
    n_pts: int = 200,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (xi, eta, THR_MJ_m2) on a uniform xi grid in [0, 1]."""
    cum = np.zeros_like(t_arr)
    cum[1:] = np.cumsum(0.5 * (q_arr[1:] + q_arr[:-1]) * (t_arr[1:] - t_arr[:-1]))
    thr_kj = float(cum[-1])
    if thr_kj <= 1.0e-12:
        xi = np.linspace(0.0, 1.0, n_pts)
        return xi, np.zeros_like(xi), 0.0
    xi_raw = cum / thr_kj
    xi = np.linspace(0.0, 1.0, n_pts)
    q_interp = np.interp(xi, xi_raw, q_arr)
    eta = q_interp / max(q_ref_kwm2, 1.0e-6)
    return xi, eta, thr_kj * 1.0e-3


def fit_ftp_parameters(
    fluxes_kwm2: Sequence[float],
    t_ign_s: Sequence[float],
) -> Optional[Dict[str, float]]:
    """Fit FTP_CR (kW/m2)^n*s, FTP_Q_CR (kW/m2), and FTP_N using golden-section + n sweep."""
    pairs: Dict[float, List[float]] = {}
    for q_val, t_val in zip(fluxes_kwm2, t_ign_s):
        if q_val > 0.0 and t_val > 0.0:
            key = round(float(q_val), 3)
            pairs.setdefault(key, []).append(float(t_val))
    if len(pairs) < 2:
        return None
    qs = np.array(sorted(pairs.keys()), dtype=float)
    ts = np.array([float(np.mean(pairs[k])) for k in qs], dtype=float)
    log_t = np.log(ts)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    n_grid = [2.0, 1.0] if qs.size == 2 else np.linspace(0.5, 2.5, 201)

    best_err = float("inf")
    best_n = 2.0
    best_qcr = 0.0
    best_ftp = 0.0

    def _sse(n_exp: float, q_cr: float) -> Tuple[float, float]:
        log_dq = np.log(np.maximum(1.0e-3, qs - q_cr))
        ln_ftp = float(np.mean(log_t + n_exp * log_dq))
        resid = log_t - (ln_ftp - n_exp * log_dq)
        return float(np.sum(resid * resid)), math.exp(ln_ftp)

    q_upper = 0.95 * float(np.min(qs))
    for n_exp in n_grid:
        a_lo = 0.0
        b_hi = q_upper
        c_pt = b_hi - phi * (b_hi - a_lo)
        d_pt = a_lo + phi * (b_hi - a_lo)
        for _ in range(40):
            err_c, _ = _sse(float(n_exp), c_pt)
            err_d, _ = _sse(float(n_exp), d_pt)
            if err_c < err_d:
                b_hi = d_pt
                d_pt = c_pt
                c_pt = b_hi - phi * (b_hi - a_lo)
            else:
                a_lo = c_pt
                c_pt = d_pt
                d_pt = a_lo + phi * (b_hi - a_lo)
        q_mid = 0.5 * (a_lo + b_hi)
        err_m, ftp_m = _sse(float(n_exp), q_mid)
        if err_m < best_err - 1.0e-10:
            best_err = err_m
            best_n = float(n_exp)
            best_qcr = q_mid
            best_ftp = ftp_m

    return {
        "FTP_Q_CR": best_qcr,
        "FTP_N": best_n,
        "FTP_CR": best_ftp,
        "log_rmse": math.sqrt(best_err / max(1, qs.size)),
    }


def _estimate_t_ign_c(
    flux_kwm2: float,
    t_ign_s: float,
    k_wm_k: float,
    rho_kg_m3: float,
    cp_j_kgk: float,
    emissivity: float,
    t_amb_c: float,
    thickness_m: float,
    h_conv_wm2k: float = 10.0,
) -> float:
    """Estimate effective surface ignition temperature (C) via 1-D finite-thickness slab conduction.

    Uses a quadratically graded 20-interval vertex mesh and 48 Rannacher-smoothed Crank-Nicolson
    steps (insulated ASTM E1354 backing, exact nonlinear radiation + convection), matching FDS
    Source/read.f90 SINGLE_IGN_BLK seamlessly across thermally thick, intermediate (Fo ~ 0.3-1.5),
    and thermally thin regimes.
    """
    sigma = 5.670374419e-8
    t_amb_k = t_amb_c + 273.15
    q_abs = emissivity * flux_kwm2 * 1000.0
    k_eff = max(0.01, k_wm_k)
    rho_eff = max(1.0, rho_kg_m3)
    cp_eff = max(100.0, cp_j_kgk)
    alpha = k_eff / max(1.0, rho_eff * cp_eff)
    n_slab = 20
    nt_slab = 48
    l_pen = 6.0 * math.sqrt(max(1.0e-12, alpha * max(1.0e-6, t_ign_s)))
    l_eff = max(1.0e-5, min(max(1.0e-5, thickness_m), l_pen))

    x_nodes = [l_eff * (i / n_slab) ** 2 for i in range(n_slab + 1)]
    cv = [0.0] * (n_slab + 1)
    cv[0] = 0.5 * (x_nodes[1] - x_nodes[0])
    for i in range(1, n_slab):
        cv[i] = 0.5 * (x_nodes[i + 1] - x_nodes[i - 1])
    cv[n_slab] = 0.5 * (x_nodes[n_slab] - x_nodes[n_slab - 1])
    k_int = [k_eff / max(1.0e-12, x_nodes[i + 1] - x_nodes[i]) for i in range(n_slab)]

    t_sl = [t_amb_k] * (n_slab + 1)
    for m_step in range(1, nt_slab + 1):
        dt = max(1.0e-6, t_ign_s) * (2 * m_step - 1) / (nt_slab * nt_slab)
        th = 1.0 if m_step <= 2 else 0.5
        t_old = t_sl[:]
        q_s_old = q_abs - h_conv_wm2k * (t_old[0] - t_amb_k) - emissivity * sigma * (t_old[0] ** 4 - t_amb_k**4)
        for _ in range(2):
            a_tri = [0.0] * (n_slab + 1)
            b_tri = [0.0] * (n_slab + 1)
            c_tri = [0.0] * (n_slab + 1)
            d_tri = [0.0] * (n_slab + 1)
            t0 = t_sl[0]
            q_s_new = q_abs - h_conv_wm2k * (t0 - t_amb_k) - emissivity * sigma * (t0**4 - t_amb_k**4)
            dq_s = h_conv_wm2k + 4.0 * emissivity * sigma * (t0**3)
            q_s_eff = th * q_s_new + (1.0 - th) * q_s_old
            b_tri[0] = rho_eff * cp_eff * cv[0] / dt + th * (k_int[0] + dq_s)
            c_tri[0] = -th * k_int[0]
            d_tri[0] = -(
                rho_eff * cp_eff * cv[0] * (t0 - t_old[0]) / dt
                + th * k_int[0] * (t0 - t_sl[1])
                + (1.0 - th) * k_int[0] * (t_old[0] - t_old[1])
                - q_s_eff
            )
            for i in range(1, n_slab):
                a_tri[i] = -th * k_int[i - 1]
                b_tri[i] = rho_eff * cp_eff * cv[i] / dt + th * (k_int[i - 1] + k_int[i])
                c_tri[i] = -th * k_int[i]
                fl_new = k_int[i - 1] * (t_sl[i] - t_sl[i - 1]) + k_int[i] * (t_sl[i] - t_sl[i + 1])
                fl_old = k_int[i - 1] * (t_old[i] - t_old[i - 1]) + k_int[i] * (t_old[i] - t_old[i + 1])
                d_tri[i] = -(
                    rho_eff * cp_eff * cv[i] * (t_sl[i] - t_old[i]) / dt
                    + th * fl_new
                    + (1.0 - th) * fl_old
                )
            a_tri[n_slab] = -th * k_int[n_slab - 1]
            b_tri[n_slab] = rho_eff * cp_eff * cv[n_slab] / dt + th * k_int[n_slab - 1]
            d_tri[n_slab] = -(
                rho_eff * cp_eff * cv[n_slab] * (t_sl[n_slab] - t_old[n_slab]) / dt
                + th * k_int[n_slab - 1] * (t_sl[n_slab] - t_sl[n_slab - 1])
                + (1.0 - th) * k_int[n_slab - 1] * (t_old[n_slab] - t_old[n_slab - 1])
            )
            for i in range(1, n_slab + 1):
                w = a_tri[i] / max(1.0e-12, b_tri[i - 1])
                b_tri[i] -= w * c_tri[i - 1]
                d_tri[i] -= w * d_tri[i - 1]
            sol = [0.0] * (n_slab + 1)
            sol[n_slab] = d_tri[n_slab] / max(1.0e-12, b_tri[n_slab])
            for i in range(n_slab - 1, -1, -1):
                sol[i] = (d_tri[i] - c_tri[i] * sol[i + 1]) / max(1.0e-12, b_tri[i])
            for i in range(n_slab + 1):
                t_sl[i] = max(200.0, min(3000.0, t_sl[i] + sol[i]))

    t_ign_c = t_sl[0] - 273.15
    return min(1000.0, max(t_amb_c + 20.0, t_ign_c))


def _downsample(t_arr: np.ndarray, q_arr: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly thin a long cone ramp while preserving endpoints and peak."""
    if max_points <= 0 or t_arr.size <= max_points:
        return t_arr, q_arr
    idx = np.unique(
        np.concatenate((
            np.linspace(0, t_arr.size - 1, max_points, dtype=int),
            np.array([int(np.argmax(q_arr))], dtype=int),
        ))
    )
    return t_arr[idx], q_arr[idx]


def _render_diagnostics(
    plot_path: Path,
    curves: List[Dict[str, object]],
    surf_id: str,
) -> None:
    """Render normalized eta(xi) collapse and trimmed HRRPUA curves via fdsplotlib."""
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import fdsplotlib  # type: ignore[import-not-found]
    import matplotlib.pyplot as plt

    fdsplotlib.configure_fds_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    ax_hrr, ax_eta = axes
    for item in curves:
        label = f"{item['flux']:.0f} kW/m$^2$, {item['thickness']*1000.0:.1f} mm"
        ax_hrr.plot(item["t_trim"], item["q_trim"], linewidth=1.3, label=label)
        ax_eta.plot(item["xi"], item["eta"], linewidth=1.3, label=label)

    ax_hrr.set_xlabel("Time since ignition (s)")
    ax_hrr.set_ylabel("HRRPUA (kW/m$^2$)")
    ax_hrr.set_title(f"{surf_id}: Trimmed cone curves")
    ax_hrr.grid(True, linestyle=":", alpha=0.5)
    ax_hrr.legend(fontsize=8)

    ax_eta.set_xlabel(r"Normalized conversion $\xi$ (-)")
    ax_eta.set_ylabel(r"Scaling ratio $\eta = \dot{Q}'' / \dot{q}''_{\rm ref}$ (-)")
    ax_eta.set_title(f"{surf_id}: Conversion collapse")
    ax_eta.set_xlim(0.0, 1.0)
    ax_eta.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, format="pdf")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare cone calorimeter CSV datasets for FDS SPyro simulations."
    )
    parser.add_argument("--csv", action="append", required=True, help="Input cone CSV file (repeat per test)")
    parser.add_argument("--flux", action="append", type=float, required=True, help="Cone flux in kW/m2 (repeat per CSV)")
    parser.add_argument("--thickness", action="append", type=float, required=True, help="Sample thickness in m (repeat or single)")
    parser.add_argument("--t-ign", dest="t_ign", action="append", type=float, default=None, help="Ignition time in s (optional)")
    parser.add_argument("--t-ign-c", dest="t_ign_c", type=float, default=None, help="Explicit ignition temperature in C (optional)")
    parser.add_argument("--time-col", type=int, default=0, help="0-based CSV column index for time (default 0)")
    parser.add_argument("--hrr-col", type=int, default=1, help="0-based CSV column index for HRRPUA in kW/m2 (default 1)")
    parser.add_argument("--surf-id", default="SPYRO_MATL", help="FDS SURF ID")
    parser.add_argument("--matl-id", default="SAMPLE_MATL", help="FDS MATL ID")
    parser.add_argument("--conductivity", type=float, default=0.2, help="Thermal conductivity W/(m*K)")
    parser.add_argument("--density", type=float, default=500.0, help="Density kg/m3")
    parser.add_argument("--specific-heat", type=float, default=1.5, help="Specific heat kJ/(kg*K)")
    parser.add_argument("--emissivity", type=float, default=0.9, help="Surface emissivity")
    parser.add_argument("--tmpa", type=float, default=20.0, help="Ambient temperature C")
    parser.add_argument("--max-points", type=int, default=200, help="Max points per emitted RAMP (0 keeps all)")
    parser.add_argument("--conversion-mode", action="store_true", help="Enable SPYRO_CONVERSION_MODE=.TRUE. in output SURF")
    parser.add_argument("--net-flux", action="store_true", help="Enable SPYRO_NET_FLUX_SCALING=.TRUE. in output SURF")
    parser.add_argument("--implied-sink", action="store_true", help="Enable SPYRO_IMPLIED_GASIFICATION_SINK=.TRUE.")
    parser.add_argument("--biot-scaling", action="store_true", help="Enable SPYRO_BIOT_SCALING=.TRUE.")
    parser.add_argument("--out-fds", default=None, help="Optional output file path for FDS snippet")
    parser.add_argument("--plot-pdf", default=None, help="Optional PDF path for diagnostic collapse plot")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    n_csv = len(args.csv)
    if len(args.flux) != n_csv:
        raise SystemExit("Number of --flux arguments must match number of --csv arguments.")
    if len(args.thickness) == 1:
        thicknesses = args.thickness * n_csv
    elif len(args.thickness) == n_csv:
        thicknesses = list(args.thickness)
    else:
        raise SystemExit("Provide either one --thickness or one per --csv.")

    if args.t_ign is None:
        t_ign_list: List[Optional[float]] = [None] * n_csv
    elif len(args.t_ign) == n_csv:
        t_ign_list = [float(v) for v in args.t_ign]
    else:
        raise SystemExit("Provide either zero --t-ign values or one per --csv.")

    records: List[Dict[str, object]] = []
    for i, (csv_str, flux_kw, thick_m, t_ign_in) in enumerate(zip(args.csv, args.flux, thicknesses, t_ign_list)):
        t_raw, q_raw = _load_curve(Path(csv_str), args.time_col, args.hrr_col)
        t_trim, q_trim, t_ign_eff = _trim_baseline(t_raw, q_raw, t_ign_in)
        peak_q = float(np.max(q_trim))
        tail_q = float(q_trim[-1])
        truncated = peak_q > 1.0 and tail_q > 0.10 * peak_q
        xi, eta, thr_mj = _compute_conversion_curve(t_trim, q_trim, flux_kw)
        t_out, q_out = _downsample(t_trim, q_trim, args.max_points)
        ramp_id = f"{args.surf_id}_CONE_{int(round(thick_m * 1000.0))}MM_{int(round(flux_kw))}KW_{i+1}"
        records.append({
            "ramp_id": ramp_id,
            "flux": float(flux_kw),
            "thickness": float(thick_m),
            "t_ign": t_ign_eff,
            "t_ign_supplied": t_ign_in is not None,
            "t_trim": t_trim,
            "q_trim": q_trim,
            "t_out": t_out,
            "q_out": q_out,
            "peak_kwm2": peak_q,
            "tail_kwm2": tail_q,
            "truncated": truncated,
            "thr_mjm2": thr_mj,
            "xi": xi,
            "eta": eta,
        })

    # Sort by (thickness, flux) as required by SPyro input rules
    records.sort(key=lambda r: (float(r["thickness"]), float(r["flux"])))

    supplied_fluxes = [float(r["flux"]) for r in records if r["t_ign_supplied"]]
    supplied_tigns = [float(r["t_ign"]) for r in records if r["t_ign_supplied"]]
    ftp_fit = fit_ftp_parameters(supplied_fluxes, supplied_tigns)
    t_ign_unknown = (
        args.t_ign_c is None
        and ftp_fit is None
        and not bool(records[0]["t_ign_supplied"])
        and float(records[0]["t_ign"]) <= 0.5
    )
    if args.t_ign_c is not None:
        eff_t_ign_c = float(args.t_ign_c)
    elif t_ign_unknown:
        eff_t_ign_c = 350.0
    else:
        eff_t_ign_c = _estimate_t_ign_c(
            float(records[0]["flux"]),
            float(records[0]["t_ign"]),
            args.conductivity,
            args.density,
            args.specific_heat * 1000.0,
            args.emissivity,
            args.tmpa,
            float(records[0]["thickness"]),
        )

    lines: List[str] = []
    lines.append(f"! Generated by Utilities/Python/spyro_prep.py for {args.surf_id}")
    for r in records:
        trunc_note = " [TRUNCATED TAIL]" if r["truncated"] else ""
        lines.append(
            f"! Curve {r['ramp_id']}: flux={r['flux']:.1f} kW/m2, "
            f"thickness={r['thickness']*1000.0:.2f} mm, t_ign={r['t_ign']:.1f} s, "
            f"peak={r['peak_kwm2']:.1f} kW/m2, THR={r['thr_mjm2']:.2f} MJ/m2, "
            f"tail={r['tail_kwm2']:.1f} kW/m2{trunc_note}"
        )

    ramp_ids_str = ",".join(f"'{r['ramp_id']}'" for r in records)
    flux_str = ",".join(f"{float(r['flux']):.3f}" for r in records)
    thick_str = ",".join(f"{float(r['thickness']):.5f}" for r in records)
    tign_str = ",".join(f"{float(r['t_ign']):.3f}" for r in records)

    lines.append(
        f"&MATL ID='{args.matl_id}', CONDUCTIVITY={args.conductivity:.4g}, "
        f"DENSITY={args.density:.4g}, SPECIFIC_HEAT={args.specific_heat:.4g}, "
        f"EMISSIVITY={args.emissivity:.3f} /"
    )

    surf_parts = [
        f"&SURF ID='{args.surf_id}'",
        f"MATL_ID='{args.matl_id}'",
        f"THICKNESS={float(records[0]['thickness']):.5f}",
        f"EMISSIVITY={args.emissivity:.3f}",
        "HRRPUA=1.0",
        f"RAMP_Q={ramp_ids_str}",
        f"REFERENCE_HEAT_FLUX={flux_str}",
        f"REFERENCE_THICKNESS={thick_str}",
    ]
    if all(bool(r["t_ign_supplied"]) for r in records):
        surf_parts.append(f"REFERENCE_T_IGN={tign_str}")
    if args.t_ign_c is None and ftp_fit is not None:
        lines.append(
            f"! Auto-fit FTP: FTP_Q_CR={ftp_fit['FTP_Q_CR']:.2f} kW/m2, "
            f"FTP_N={ftp_fit['FTP_N']:.3f}, FTP_CR={ftp_fit['FTP_CR']:.2f} (kW/m2)^n*s, "
            f"log_rmse={ftp_fit['log_rmse']:.4f}"
        )
        surf_parts.append(f"FTP_Q_CR={ftp_fit['FTP_Q_CR']:.2f}")
        surf_parts.append(f"FTP_N={ftp_fit['FTP_N']:.3f}")
        surf_parts.append(f"FTP_CR={ftp_fit['FTP_CR']:.2f}")
    else:
        if t_ign_unknown:
            lines.append(
                "! WARNING: Input CSV is already trimmed at t=0 without --t-ign or --t-ign-c; "
                "using placeholder IGNITION_TEMPERATURE=350.0 C (supply --t-ign or --t-ign-c for calibrated ignition)."
            )
        surf_parts.append(f"IGNITION_TEMPERATURE={eff_t_ign_c:.1f}")
    if args.conversion_mode:
        surf_parts.append("SPYRO_CONVERSION_MODE=.TRUE.")
    if args.net_flux:
        surf_parts.append("SPYRO_NET_FLUX_SCALING=.TRUE.")
    if args.implied_sink:
        surf_parts.append("SPYRO_IMPLIED_GASIFICATION_SINK=.TRUE.")
    if args.biot_scaling:
        surf_parts.append("SPYRO_BIOT_SCALING=.TRUE.")
    lines.append(", ".join(surf_parts) + " /")
    lines.append("")

    for r in records:
        for t_v, q_v in zip(r["t_out"], r["q_out"]):
            lines.append(f"&RAMP ID='{r['ramp_id']}', T={float(t_v):.3f}, F={float(q_v):.3f} /")
        lines.append("")

    output_text = "\n".join(lines).rstrip() + "\n"
    if args.out_fds:
        out_path = Path(args.out_fds)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(output_text)

    if args.plot_pdf:
        _render_diagnostics(Path(args.plot_pdf), records, args.surf_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
