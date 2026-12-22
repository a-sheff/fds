"""
AHJ Peer-Review Package Generator for fds_opt.

Produces:
1. Structured JSON AHJ peer-review report (optimal design, code-compliance audit table,
   Pareto front, Kennedy-O'Hagan co-kriging discrepancy diagnostics, Sobol S1 & ST indices,
   and coarse-vs-fine CPU/wall-clock timing summary);
2. Pareto Front & Coarse-to-Fine BO Convergence Plot (PNG);
3. Variance-based Sobol First-Order (S1) & Total-Effect (ST) Sensitivity Tornado Plot (PNG).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Configure publication-grade Type-1 PostScript / serif fonts matching FDS manuals
try:
    import fdsplotlib as _fdsplot
    _fdsplot.configure_fds_fonts()
except Exception:
    matplotlib.rcParams["pdf.fonttype"] = 3
    matplotlib.rcParams["ps.fonttype"] = 3
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"]

from .multifidelity_bo import MFOptimizationSummary, SobolSensitivityResult
from .study import SimulationResult, StudyManifest


def plot_sobol_tornado(
    sobol: SobolSensitivityResult,
    manifest: StudyManifest,
    out_png: Path,
    title_override: Optional[str] = None,
) -> Path:
    """
    Render variance-based Sobol First-Order (S1) and Total-Effect (ST) Sensitivity Tornado Plot.
    Parameters are sorted top-to-bottom by Total-Effect index ST.
    """
    desc_map = {
        p.name: (f"{p.description} [{p.units}]" if p.description and p.units
                 else (p.description or p.name))
        for p in manifest.parameters
    }

    names_sorted = sorted(sobol.param_names, key=lambda k: sobol.st[k])
    labels = [desc_map.get(k, k) for k in names_sorted]
    s1_vals = [sobol.s1[k] for k in names_sorted]
    st_vals = [sobol.st[k] for k in names_sorted]
    s1_err = [sobol.s1_ci95[k] for k in names_sorted]
    st_err = [sobol.st_ci95[k] for k in names_sorted]

    y_pos = np.arange(len(names_sorted), dtype=float)
    bar_h = 0.36

    fig, ax = plt.subplots(figsize=(9.2, max(4.8, 0.95 * len(names_sorted) + 1.5)), dpi=180)
    ax.barh(
        y_pos - bar_h / 2,
        st_vals,
        height=bar_h,
        xerr=st_err,
        capsize=3,
        color="#1f4e79",
        alpha=0.90,
        label=r"Total-Effect Sobol Index $S_{T}$ (main + interactions)",
    )
    ax.barh(
        y_pos + bar_h / 2,
        s1_vals,
        height=bar_h,
        xerr=s1_err,
        capsize=3,
        color="#e07a2b",
        alpha=0.90,
        label=r"First-Order Sobol Index $S_{1}$ (main effect alone)",
    )

    for idx, (s1_v, st_v) in enumerate(zip(s1_vals, st_vals)):
        ax.text(
            min(st_v + st_err[idx] + 0.018, 1.12),
            y_pos[idx] - bar_h / 2,
            f"ST={st_v:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#102a43",
            fontweight="bold",
        )
        ax.text(
            min(s1_v + s1_err[idx] + 0.018, 1.12),
            y_pos[idx] + bar_h / 2,
            f"S1={s1_v:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#7c3a0a",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0.0, 1.26)
    ax.set_xlabel("Variance-Based Sobol Sensitivity Index (Saltelli / QMC Sobol, N=4096)", fontsize=10.0)
    default_title = (
        f"AHJ Global Sensitivity Tornado — Parameters Governing {sobol.target_name}\n"
        f"{manifest.study_name}"
    )
    ax.set_title(title_override or default_title, fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9.0)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_pareto_and_convergence(
    summary: MFOptimizationSummary,
    manifest: StudyManifest,
    out_png: Path,
    baseline_fine_results: Optional[Sequence[SimulationResult]] = None,
    baseline_wall_s: Optional[float] = None,
) -> Path:
    """
    Render 2-panel AHJ Peer-Review figure:
    Left: Multi-Objective Design Space & Verified Pareto Front (Coarse vs Fine FDS runs);
    Right: Best Feasible Objective Convergence vs Cumulative Wall-Clock Time (MF-BO vs Fine Brute Force).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)

    if manifest.study_type == "fpe_smoke_control":
        x_key, y_key = "exhaust_flow_m3s", "aset_s"
        x_label = r"Total Mechanical Smoke Exhaust Rate $Q_{\mathrm{exh}}$ [m$^3$/s]"
        y_label = "Available Safe Egress Time (ASET at 1.8 m) [s]"
        y_sign = 1.0
    else:
        x_key, y_key = "tga_mass_rmse", "gasif_tback_nrmse"
        x_label = "MaCFP-4 Wood 10 K/min TGA Mass Fraction RMSE [-]"
        y_label = "UMD 50 kW/m$^2$ Gasification Back-Temp NRMSE [-]"
        y_sign = 1.0

    def _xy(r: SimulationResult) -> tuple[float, float]:
        if manifest.study_type == "fpe_smoke_control":
            xv = float(r.secondary_objectives.get(x_key, r.params.get("exhaust_flow_m3s", r.objective)))
            yv = float(r.secondary_objectives.get(y_key, r.aset_margin_s))
        else:
            xv = float(r.secondary_objectives.get(x_key, r.objective))
            yv = float(r.secondary_objectives.get(y_key, r.objective))
        return xv, y_sign * yv

    # Left panel: Design scatter + Pareto front
    c_feas = [r for r in summary.coarse_results if r.feasible]
    c_infeas = [r for r in summary.coarse_results if not r.feasible]
    f_feas = [r for r in summary.fine_results if r.feasible]
    f_infeas = [r for r in summary.fine_results if not r.feasible]

    if c_infeas:
        pts = np.array([_xy(r) for r in c_infeas])
        ax1.scatter(pts[:, 0], pts[:, 1], marker="x", s=45, color="#b0b7c0", label="Coarse (2dx) Non-Compliant")
    if c_feas:
        pts = np.array([_xy(r) for r in c_feas])
        ax1.scatter(pts[:, 0], pts[:, 1], marker="o", s=50, facecolors="none", edgecolors="#2b6cb0", linewidths=1.5,
                    label="Coarse (2dx) Code-Compliant")
    if f_infeas:
        pts = np.array([_xy(r) for r in f_infeas])
        ax1.scatter(pts[:, 0], pts[:, 1], marker="v", s=65, color="#d9534f", alpha=0.8, label="Fine (dx) Non-Compliant")
    if f_feas:
        pts = np.array([_xy(r) for r in f_feas])
        ax1.scatter(pts[:, 0], pts[:, 1], marker="s", s=75, color="#1b9e77", edgecolor="#0b4f3a", zorder=4,
                    label="Fine (dx) AHJ-Verified Compliant")

    if summary.pareto_fine and len(summary.pareto_fine) >= 1:
        p_pts = np.array([_xy(r) for r in summary.pareto_fine])
        order = np.argsort(p_pts[:, 0])
        ax1.plot(p_pts[order, 0], p_pts[order, 1], "--", color="#0b4f3a", linewidth=1.8, zorder=3,
                 label="Verified Fine-Grid Pareto Front")

    bx, by = _xy(summary.best_fine_result)
    ax1.scatter([bx], [by], marker="*", s=240, color="#ffb703", edgecolor="#111111", linewidths=1.2, zorder=6,
                label=f"Optimal Verified Design ({summary.best_fine_result.eval_id})")

    if manifest.study_type == "fpe_smoke_control" and manifest.compliance_config is not None:
        req_aset = manifest.compliance_config.aset_safety_factor * manifest.compliance_config.rset_s
        ax1.axhline(req_aset, color="#c1121f", linestyle=":", linewidth=1.5,
                    label=f"Required 1.5*RSET = {req_aset:.1f} s")

    ax1.set_xlabel(x_label, fontsize=10.0)
    ax1.set_ylabel(y_label, fontsize=10.0)
    ax1.set_title("Multi-Fidelity FDS Trade-Off Space & Verified Pareto Front", fontsize=11.0, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8.0, frameon=True)

    # Right panel: Convergence vs cumulative FDS CPU / Wall time
    # Track Stage-1 coarse incumbent and Stage-2 fine verified incumbent separately
    coarse_times: List[float] = []
    coarse_best: List[float] = []
    fine_times: List[float] = []
    fine_best: List[float] = []
    cur_c = float("inf")
    cur_f = float("inf")
    for step in summary.convergence_history:
        t_el = float(step["elapsed_wall_s"])
        if step["best_coarse_feasible"] and step["best_coarse_objective"] is not None:
            cur_c = min(cur_c, float(step["best_coarse_objective"]))
        if math.isfinite(cur_c):
            coarse_times.append(t_el)
            coarse_best.append(cur_c)
        if step["best_fine_feasible"] and step["best_fine_objective"] is not None:
            cur_f = min(cur_f, float(step["best_fine_objective"]))
        if math.isfinite(cur_f):
            fine_times.append(t_el)
            fine_best.append(cur_f)

    if coarse_times:
        ax2.step(coarse_times, coarse_best, where="post", color="#6c91bf", linestyle=":", linewidth=1.8, marker="o",
                 markersize=4, label="MF-BO Stage 1 Coarse (2dx) Incumbent")
    if fine_times:
        ax2.step(fine_times, fine_best, where="post", color="#1f4e79", linewidth=2.4, marker="s", markersize=5,
                 label=f"MF-BO Stage 2 Verified Fine (dx) (Total={summary.total_wall_time_s:.1f} s, "
                       f"rho={summary.learned_rho_objective:.2f})")

    if baseline_fine_results:
        bf_times: List[float] = []
        bf_best: List[float] = []
        n_par = max(1, manifest.max_parallel_runs)
        cum_t = 0.0
        b_cur = float("inf")
        # Account for parallel batching of size n_par so wall-clock comparison is 100% apples-to-apples
        for i in range(0, len(baseline_fine_results), n_par):
            chunk = baseline_fine_results[i : i + n_par]
            if baseline_wall_s is not None and len(baseline_fine_results) > 0:
                cum_t = baseline_wall_s * min(i + len(chunk), len(baseline_fine_results)) / len(baseline_fine_results)
            else:
                cum_t += max(r.wall_time_s for r in chunk)
            for r in chunk:
                if r.feasible:
                    b_cur = min(b_cur, r.objective)
            if math.isfinite(b_cur):
                bf_times.append(cum_t)
                bf_best.append(b_cur)
        if bf_times:
            ax2.step(bf_times, bf_best, where="post", color="#c1121f", linestyle="--", linewidth=2.2,
                     marker="s", markersize=5,
                     label=f"Brute-Force Fine-Grid Sweep (Total={bf_times[-1]:.1f} s)")

    ax2.axvline(summary.stage1_wall_s if hasattr(summary, "stage1_wall_s") else summary.stage1_wall_time_s,
                color="#6c757d", linestyle="-.", linewidth=1.3, label="Stage 1 (2dx) -> Stage 2 (dx) Promotion")
    ax2.set_xlabel("Cumulative Campaign Wall-Clock Time [s]", fontsize=10.0)
    ax2.set_ylabel("Best Code-Compliant Objective Found (Minimize)", fontsize=10.0)
    ax2.set_title("Optimization Convergence & Coarse-to-Fine Speedup", fontsize=11.0, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="best", fontsize=8.2, frameon=True)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def generate_ahj_peer_review_package(
    summary: MFOptimizationSummary,
    manifest: StudyManifest,
    package_dir: Path,
    prefix: str = "ahj",
    baseline_fine_results: Optional[Sequence[SimulationResult]] = None,
    baseline_wall_s: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Generate the complete AHJ Peer-Review Package:
    - <prefix>_peer_review_package.json
    - <prefix>_pareto_convergence.png
    - <prefix>_sobol_tornado.png
    """
    package_dir.mkdir(parents=True, exist_ok=True)
    pareto_png = package_dir / f"{prefix}_pareto_convergence.png"
    sobol_png = package_dir / f"{prefix}_sobol_tornado.png"
    json_path = package_dir / f"{prefix}_peer_review_package.json"

    plot_pareto_and_convergence(
        summary=summary,
        manifest=manifest,
        out_png=pareto_png,
        baseline_fine_results=baseline_fine_results,
        baseline_wall_s=baseline_wall_s,
    )
    plot_sobol_tornado(
        sobol=summary.sobol_aset_margin,
        manifest=manifest,
        out_png=sobol_png,
    )

    baseline_block: Optional[Dict[str, Any]] = None
    if baseline_fine_results:
        feas_bf = [r for r in baseline_fine_results if r.feasible]
        best_bf = min(feas_bf, key=lambda r: r.objective) if feas_bf else min(
            baseline_fine_results, key=lambda r: r.objective
        )
        bf_cpu = float(sum(r.fds_cpu_time_s for r in baseline_fine_results))
        bf_wall = float(baseline_wall_s) if baseline_wall_s is not None else float(
            sum(r.wall_time_s for r in baseline_fine_results)
        )
        baseline_block = {
            "num_fine_runs": len(baseline_fine_results),
            "num_feasible_found": len(feas_bf),
            "total_wall_time_s": bf_wall,
            "total_fds_cpu_time_s": bf_cpu,
            "best_eval_id": best_bf.eval_id,
            "best_feasible": bool(best_bf.feasible),
            "best_objective": float(best_bf.objective),
            "best_params": best_bf.params,
            "wall_clock_speedup_factor": bf_wall / max(summary.total_wall_time_s, 1e-6),
            "cpu_time_speedup_factor": bf_cpu / max(summary.total_fds_cpu_time_s, 1e-6),
            "objective_improvement_vs_brute_force": float(best_bf.objective - summary.best_fine_result.objective),
        }

    payload: Dict[str, Any] = {
        "study_name": manifest.study_name,
        "study_type": manifest.study_type,
        "description": manifest.description,
        "fidelities": {
            k: {"dx": v.dx, "cost_weight": v.cost_weight, "context": v.context}
            for k, v in manifest.fidelities.items()
        },
        "campaign_metrics": {
            "n_coarse_runs": len(summary.coarse_results),
            "n_fine_runs": len(summary.fine_results),
            "stage1_wall_time_s": summary.stage1_wall_time_s,
            "stage2_wall_time_s": summary.stage2_wall_time_s,
            "total_wall_time_s": summary.total_wall_time_s,
            "total_fds_cpu_time_s": summary.total_fds_cpu_time_s,
            "mean_coarse_run_wall_s": summary.mean_coarse_run_wall_s,
            "mean_fine_run_wall_s": summary.mean_fine_run_wall_s,
            "coarse_to_fine_per_run_speedup": summary.coarse_to_fine_per_run_speedup,
        },
        "co_kriging_surrogate_diagnostics": {
            "model": "Kennedy-O'Hagan Autoregressive Co-Kriging (Matern 5/2 ARD)",
            "equation": "f_fine(x) = rho * f_coarse(x) + delta(x)",
            "rho_objective": summary.learned_rho_objective,
            "mean_discrepancy_objective": summary.learned_mu_delta_objective,
            "rho_aset_margin": summary.learned_rho_aset,
            "mean_discrepancy_aset_margin": summary.learned_mu_delta_aset,
        },
        "verified_optimal_design": summary.best_fine_result.to_dict(),
        "best_stage1_coarse_design": summary.best_coarse_result.to_dict(),
        "verified_fine_pareto_front": [r.to_dict() for r in summary.pareto_fine],
        "sobol_sensitivity_aset_margin": summary.sobol_aset_margin.to_dict(),
        "sobol_sensitivity_objective": summary.sobol_objective.to_dict(),
        "brute_force_fine_grid_comparison": baseline_block,
        "convergence_history": summary.convergence_history,
        "plots": {
            "pareto_and_convergence_png": str(pareto_png),
            "sobol_tornado_png": str(sobol_png),
        },
        "all_coarse_runs": [r.to_dict() for r in summary.coarse_results],
        "all_fine_runs": [r.to_dict() for r in summary.fine_results],
    }

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["ahj_package_json"] = str(json_path)
    return payload
