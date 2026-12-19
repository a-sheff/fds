#!/usr/bin/env python3
"""
Master Live Benchmark Runner for Prototype 6 (fds-opt):
1. Benchmark B: Live Multi-Fidelity BO Inverse Solid Pyrolysis Calibration on MaCFP-4 Eastern
   White Pine (10 K/min Multi-Lab N2 TGA + 50 kW/m2 UMD CAPA-II N2 Slab Gasification) +
   Fine-Grid LHS Baseline Comparison;
2. Benchmark A: Live Multi-Fidelity BO 3D Atrium & Communicating Corridor Smoke-Control
   Optimization (Coarse 2*dx=0.40 m -> Fine dx=0.20 m) + Live Brute-Force Fine-Grid
   Latin Hypercube Sweep Comparison;
3. Consolidates all metrics, CPU/wall-clock speedups, verified optimal parameters, Sobol
   sensitivity indices, and AHJ peer-review plot paths into:
   Prototypes_Output/P6_Design_Optimizer/p6_optimizer_results.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from fds_opt.ahj_report import generate_ahj_peer_review_package
from fds_opt.multifidelity_bo import MultiFidelityBayesianOptimizer
from fds_opt.parsers import parse_fds_csv
from fds_opt.study import FDSStudyRunner, SimulationResult, StudyManifest


def plot_benchmark_b_experimental_fit(
    manifest_b: StudyManifest,
    best_fine: SimulationResult,
    worst_init: SimulationResult,
    out_png: Path,
) -> Path:
    """Plot 3-panel MaCFP-4 Eastern White Pine experimental vs calibrated FDS comparison."""
    tga_exp = parse_fds_csv(manifest_b.calibration_config["tga_exp_csv"])
    gas_exp = parse_fds_csv(manifest_b.calibration_config["gasification_exp_csv"])

    best_tga = parse_fds_csv(best_fine.run_dir / f"{best_fine.eval_id}_tga_tga.csv")
    best_gas = parse_fds_csv(best_fine.run_dir / f"{best_fine.eval_id}_gasif_devc.csv")

    init_tga = parse_fds_csv(worst_init.run_dir / f"{worst_init.eval_id}_tga_tga.csv")
    init_gas = parse_fds_csv(worst_init.run_dir / f"{worst_init.eval_id}_gasif_devc.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), dpi=180)

    # Panel 1: Multi-Lab 10 K/min N2 TGA
    ax = axes[0]
    t_exp_k = tga_exp.get_series("Temperature_K")
    for col, lbl, col_hex in [
        ("NIST_Mass_Fraction", "Exp: NIST (10 K/min N2)", "#264653"),
        ("UMD_Mass_Fraction", "Exp: UMD (10 K/min N2)", "#2a9d8f"),
        ("FSRI_Mass_Fraction", "Exp: UL FSRI (10 K/min N2)", "#457b9d"),
    ]:
        if tga_exp.has_column(col):
            y = tga_exp.get_series(col)
            m = np.isfinite(t_exp_k) & np.isfinite(y)
            ax.scatter(t_exp_k[m], y[m], s=14, alpha=0.75, color=col_hex, label=lbl)

    ax.plot(
        init_tga.get_series("Temp", target_unit="K"),
        init_tga.get_series("Total Mass"),
        "--",
        color="#9e9e9e",
        linewidth=1.6,
        label="Uncalibrated LHS Sample",
    )
    ax.plot(
        best_tga.get_series("Temp", target_unit="K"),
        best_tga.get_series("Total Mass"),
        "-",
        color="#d62828",
        linewidth=2.3,
        label=f"Calibrated Fine FDS (RMSE={best_fine.metrics['rmse_tga_mass_frac']:.3f})",
    )
    ax.set_xlim(300, 1050)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Temperature [K]", fontsize=10)
    ax.set_ylabel("Normalized Residual Mass $m/m_0$ [-]", fontsize=10)
    ax.set_title("MaCFP-4 White Pine TGA (10 K/min N$_2$)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.8)

    # Panel 2: UMD CAPA-II 50 kW/m2 Mass Loss
    ax = axes[1]
    t_g_exp = gas_exp.get_series("Time")
    m_g_exp = gas_exp.get_series("Mass")
    m0 = float(m_g_exp[0])
    ax.scatter(t_g_exp, m_g_exp, s=16, color="#1d3557", alpha=0.80, label="Exp: UMD CAPA-II (50 kW/m$^2$ N$_2$)")
    ax.plot(
        init_gas.get_series("Time"),
        m0 * init_gas.get_series("NORM_MASS"),
        "--",
        color="#9e9e9e",
        linewidth=1.6,
        label="Uncalibrated LHS Sample",
    )
    ax.plot(
        best_gas.get_series("Time"),
        m0 * best_gas.get_series("NORM_MASS"),
        "-",
        color="#d62828",
        linewidth=2.3,
        label=f"Calibrated Fine FDS (RMSE={best_fine.metrics['rmse_gasif_mass_g']:.2f} g)",
    )
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylabel("Sample Mass [g]", fontsize=10)
    ax.set_title("UMD CAPA-II 50 kW/m$^2$ Anaerobic Mass Loss", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel 3: UMD CAPA-II 50 kW/m2 Back-Surface Temperature
    ax = axes[2]
    tb_exp_k = gas_exp.get_series("TC_back_1")
    ax.scatter(t_g_exp, tb_exp_k, s=16, color="#1d3557", alpha=0.80, label="Exp: UMD CAPA-II $T_{\\mathrm{back}}$")
    ax.plot(
        init_gas.get_series("Time"),
        init_gas.get_series("T_BACK", target_unit="K"),
        "--",
        color="#9e9e9e",
        linewidth=1.6,
        label="Uncalibrated LHS Sample",
    )
    ax.plot(
        best_gas.get_series("Time"),
        best_gas.get_series("T_BACK", target_unit="K"),
        "-",
        color="#d62828",
        linewidth=2.3,
        label=f"Calibrated Fine FDS (RMSE={best_fine.metrics['rmse_gasif_tback_k']:.1f} K)",
    )
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylabel("Back-Surface Temperature [K]", fontsize=10)
    ax.set_title("UMD CAPA-II 50 kW/m$^2$ Back-Surface Temp", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_benchmark_a_tenability_comparison(
    manifest_a: StudyManifest,
    best_fine: SimulationResult,
    failed_run: SimulationResult,
    out_png: Path,
) -> Path:
    """Plot 3-panel FPE tenability time-series comparison from live FDS *_devc.csv outputs."""
    opt_csv = parse_fds_csv(best_fine.run_dir / f"{best_fine.eval_id}_devc.csv")
    bad_csv = parse_fds_csv(failed_run.run_dir / f"{failed_run.eval_id}_devc.csv")

    t_opt = opt_csv.get_series("Time", target_unit="s")
    t_bad = bad_csv.get_series("Time", target_unit="s")

    assert manifest_a.compliance_config is not None
    req_aset = manifest_a.compliance_config.aset_safety_factor * manifest_a.compliance_config.rset_s

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=180)

    # Panel 1: 1.8 m Visibility
    ax = axes[0]
    vis_opt = np.minimum(
        opt_csv.get_series("VIS_ATRIUM_1P8", target_unit="m"),
        opt_csv.get_series("VIS_CORR_1P8", target_unit="m"),
    )
    vis_bad = np.minimum(
        bad_csv.get_series("VIS_ATRIUM_1P8", target_unit="m"),
        bad_csv.get_series("VIS_CORR_1P8", target_unit="m"),
    )
    ax.plot(t_opt, vis_opt, "-", color="#1b9e77", linewidth=2.3,
            label=f"Optimal Fine ({best_fine.params['exhaust_flow_m3s']:.2f} m$^3$/s, "
                  f"{best_fine.params['num_exhaust_vents']} vents)")
    ax.plot(t_bad, vis_bad, "--", color="#d9534f", linewidth=2.0,
            label=f"Inadequate Design ({failed_run.params['exhaust_flow_m3s']:.2f} m$^3$/s)")
    ax.axhline(manifest_a.compliance_config.min_visibility_m, color="#111111", linestyle=":",
               label="Tenability Limit (10.0 m)")
    ax.axvline(req_aset, color="#6c757d", linestyle="-.", label=f"1.5*RSET = {req_aset:.1f} s")
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylabel("Min Egress Visibility at z=1.8 m [m]", fontsize=10)
    ax.set_title("Occupant Visibility at 1.8 m Head Height", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=7.8)

    # Panel 2: 1.8 m Gas Temperature
    ax = axes[1]
    tg_opt = np.maximum(
        opt_csv.get_series("TGAS_ATRIUM_1P8", target_unit="C"),
        opt_csv.get_series("TGAS_CORR_1P8", target_unit="C"),
    )
    tg_bad = np.maximum(
        bad_csv.get_series("TGAS_ATRIUM_1P8", target_unit="C"),
        bad_csv.get_series("TGAS_CORR_1P8", target_unit="C"),
    )
    ax.plot(t_opt, tg_opt, "-", color="#1b9e77", linewidth=2.3, label="Optimal Fine Design")
    ax.plot(t_bad, tg_bad, "--", color="#d9534f", linewidth=2.0, label="Inadequate Design")
    ax.axhline(manifest_a.compliance_config.max_gas_temp_c, color="#111111", linestyle=":",
               label="Tenability Limit (60.0 °C)")
    ax.axvline(req_aset, color="#6c757d", linestyle="-.", label=f"1.5*RSET = {req_aset:.1f} s")
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylabel("Max Gas Temperature at z=1.8 m [°C]", fontsize=10)
    ax.set_title("Occupant Thermal Exposure at 1.8 m", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.0)

    # Panel 3: Atrium Smoke Layer Interface Height
    ax = axes[2]
    ax.plot(t_opt, opt_csv.get_series("LAYER_Z_ATRIUM", target_unit="m"), "-", color="#1b9e77",
            linewidth=2.3, label="Optimal Fine Smoke Layer")
    ax.plot(t_bad, bad_csv.get_series("LAYER_Z_ATRIUM", target_unit="m"), "--", color="#d9534f",
            linewidth=2.0, label="Inadequate Smoke Layer")
    ax.axhline(1.8, color="#111111", linestyle=":", label="Occupant Head Height (1.8 m)")
    ax.set_ylim(0.0, 4.1)
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylabel("Smoke Layer Interface Height [m]", fontsize=10)
    ax.set_title("Atrium Smoke Layer Stratification", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.0)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> int:
    p6_root = Path(
        "/Users/alexshefferman/Documents/FDS Development/fds_fpe_prototypes/Prototypes_Output/P6_Design_Optimizer"
    )
    t_all_start = time.perf_counter()

    # =========================================================================
    # 1. BENCHMARK B: Inverse Solid Pyrolysis Calibration on MaCFP-4 White Pine
    # =========================================================================
    print("\n=== Starting Benchmark B: MaCFP-4 White Pine Inverse Pyrolysis Calibration ===", flush=True)
    yaml_b = p6_root / "Benchmark_B_Pyrolysis_Calibration" / "study_macfp_wood.yaml"
    manifest_b = StudyManifest.from_yaml(yaml_b)
    runner_b = FDSStudyRunner(manifest=manifest_b)
    opt_b = MultiFidelityBayesianOptimizer(manifest=manifest_b, runner=runner_b, seed=2026)
    summary_b = opt_b.run()

    # Run an equal-budget 28-sample Fine-Grid LHS baseline on Benchmark B for direct wall-clock & loss comparison
    print("[Benchmark B] Running 28-sample Brute-Force Fine-Grid LHS baseline...", flush=True)
    lhs_b = qmc.LatinHypercube(d=manifest_b.dim, scramble=True, seed=9090)
    u_bf_b = lhs_b.random(n=28)
    t_bf_b0 = time.perf_counter()
    bf_results_b: List[SimulationResult] = runner_b.evaluate_batch(u_bf_b, fidelity_name="fine", tag="bf_fine")
    bf_wall_b = time.perf_counter() - t_bf_b0

    pkg_b = generate_ahj_peer_review_package(
        summary=summary_b,
        manifest=manifest_b,
        package_dir=manifest_b.output_dir,
        prefix="benchmark_b",
        baseline_fine_results=bf_results_b,
        baseline_wall_s=bf_wall_b,
    )
    worst_b = max(summary_b.coarse_results[:16], key=lambda r: r.objective)
    fit_png_b = plot_benchmark_b_experimental_fit(
        manifest_b=manifest_b,
        best_fine=summary_b.best_fine_result,
        worst_init=worst_b,
        out_png=manifest_b.output_dir / "benchmark_b_macfp_wood_fit.png",
    )
    pkg_b["plots"]["experimental_calibration_fit_png"] = str(fit_png_b)
    print(
        f"[Benchmark B Done] MF-BO wall={summary_b.total_wall_time_s:.2f}s vs Fine-LHS wall={bf_wall_b:.2f}s | "
        f"Best joint loss={summary_b.best_fine_result.objective:.4f} "
        f"(TGA RMSE={summary_b.best_fine_result.metrics['rmse_tga_mass_frac']:.4f}, "
        f"CAPA Mass RMSE={summary_b.best_fine_result.metrics['rmse_gasif_mass_g']:.3f} g, "
        f"CAPA T_back RMSE={summary_b.best_fine_result.metrics['rmse_gasif_tback_k']:.2f} K)",
        flush=True,
    )

    # =========================================================================
    # 2. BENCHMARK A: Live 3D Atrium & Corridor Multi-Fidelity Smoke-Control BO
    # =========================================================================
    print("\n=== Starting Benchmark A: 3D Atrium/Corridor Multi-Fidelity Smoke-Control BO ===", flush=True)
    yaml_a = p6_root / "Benchmark_A_Atrium_Smoke_Control" / "study_atrium.yaml"
    manifest_a = StudyManifest.from_yaml(yaml_a)
    runner_a = FDSStudyRunner(manifest=manifest_a)
    opt_a = MultiFidelityBayesianOptimizer(manifest=manifest_a, runner=runner_a, seed=42)
    summary_a = opt_a.run()

    print(
        f"[Benchmark A MF-BO Done] Coarse={len(summary_a.coarse_results)}, Fine={len(summary_a.fine_results)} | "
        f"Wall={summary_a.total_wall_time_s:.2f}s, CPU={summary_a.total_fds_cpu_time_s:.2f}s | "
        f"Best Fine={summary_a.best_fine_result.eval_id} (feasible={summary_a.best_fine_result.feasible}, "
        f"obj={summary_a.best_fine_result.objective:.3f})",
        flush=True,
    )

    # Live Brute-Force Fine-Grid Latin Hypercube / Factorial Sweep (18 live fine dx=0.20m FDS runs!)
    print("[Benchmark A] Running 18-run Live Brute-Force Fine-Grid (dx=0.20 m) Sweep...", flush=True)
    lhs_a = qmc.LatinHypercube(d=manifest_a.dim, scramble=True, seed=777)
    u_bf_a = lhs_a.random(n=18)
    t_bf_a0 = time.perf_counter()
    bf_results_a: List[SimulationResult] = runner_a.evaluate_batch(u_bf_a, fidelity_name="fine", tag="bf_fine")
    bf_wall_a = time.perf_counter() - t_bf_a0

    pkg_a = generate_ahj_peer_review_package(
        summary=summary_a,
        manifest=manifest_a,
        package_dir=manifest_a.output_dir,
        prefix="benchmark_a",
        baseline_fine_results=bf_results_a,
        baseline_wall_s=bf_wall_a,
    )

    infeas_pool = [r for r in (summary_a.fine_results + bf_results_a + summary_a.coarse_results) if not r.feasible]
    failed_ref = (
        min(infeas_pool, key=lambda r: r.aset_margin_s)
        if infeas_pool
        else max(summary_a.coarse_results, key=lambda r: r.objective)
    )
    ten_png_a = plot_benchmark_a_tenability_comparison(
        manifest_a=manifest_a,
        best_fine=summary_a.best_fine_result,
        failed_run=failed_ref,
        out_png=manifest_a.output_dir / "benchmark_a_tenability_timehistory.png",
    )
    pkg_a["plots"]["tenability_timehistory_png"] = str(ten_png_a)

    # Also copy primary plots to top-level Prototypes_Output/P6_Design_Optimizer/ for quick inspection
    import shutil
    top_plots: Dict[str, str] = {}
    for key, src_str in [
        ("benchmark_a_pareto_convergence_png", pkg_a["plots"]["pareto_and_convergence_png"]),
        ("benchmark_a_sobol_tornado_png", pkg_a["plots"]["sobol_tornado_png"]),
        ("benchmark_a_tenability_timehistory_png", str(ten_png_a)),
        ("benchmark_b_pareto_convergence_png", pkg_b["plots"]["pareto_and_convergence_png"]),
        ("benchmark_b_sobol_tornado_png", pkg_b["plots"]["sobol_tornado_png"]),
        ("benchmark_b_macfp_wood_fit_png", str(fit_png_b)),
    ]:
        src_p = Path(src_str)
        dst_p = p6_root / src_p.name
        if src_p.resolve() != dst_p.resolve():
            shutil.copy2(src_p, dst_p)
        top_plots[key] = str(dst_p)

    # Equal-evaluation fine-grid equivalent cost metrics (24 fine runs for A, 52 fine runs for B)
    n_total_a = len(summary_a.coarse_results) + len(summary_a.fine_results)
    n_bf_a = len(bf_results_a)
    equiv_24_fine_cpu_a = n_total_a * float(np.mean([r.fds_cpu_time_s for r in bf_results_a]))
    equiv_24_fine_wall_a = (n_total_a / float(n_bf_a)) * bf_wall_a

    consolidated: Dict[str, Any] = {
        "prototype": "P6_Multi_Fidelity_Bayesian_FDS_Design_Optimizer_and_AHJ_Suite",
        "package_path": "Utilities/Python/fds_opt",
        "cli_entrypoint": "Utilities/Python/fds_opt/fds_opt_cli.py",
        "fds_binary_used": str(p6_root / "fds_runner"),
        "total_suite_wall_time_s": time.perf_counter() - t_all_start,
        "plots": top_plots,
        "benchmark_a_atrium_smoke_control": {
            "manifest": str(yaml_a),
            "ahj_package_json": pkg_a["ahj_package_json"],
            "n_coarse_fds_runs": len(summary_a.coarse_results),
            "n_fine_fds_runs": len(summary_a.fine_results),
            "n_brute_force_fine_fds_runs": len(bf_results_a),
            "per_run_coarse_wall_s": summary_a.mean_coarse_run_wall_s,
            "per_run_fine_wall_s": summary_a.mean_fine_run_wall_s,
            "per_run_coarse_vs_fine_speedup": summary_a.coarse_to_fine_per_run_speedup,
            "mf_bo_wall_time_s": summary_a.total_wall_time_s,
            "mf_bo_fds_cpu_time_s": summary_a.total_fds_cpu_time_s,
            "brute_force_18_fine_wall_time_s": bf_wall_a,
            "brute_force_18_fine_fds_cpu_time_s": pkg_a["brute_force_fine_grid_comparison"]["total_fds_cpu_time_s"],
            "measured_wall_clock_speedup_vs_18_fine": pkg_a["brute_force_fine_grid_comparison"]["wall_clock_speedup_factor"],
            "measured_cpu_speedup_vs_18_fine": pkg_a["brute_force_fine_grid_comparison"]["cpu_time_speedup_factor"],
            "equivalent_23_eval_fine_wall_speedup": equiv_24_fine_wall_a / max(summary_a.total_wall_time_s, 1e-6),
            "equivalent_23_eval_fine_cpu_speedup": equiv_24_fine_cpu_a / max(summary_a.total_fds_cpu_time_s, 1e-6),
            "co_kriging_rho_objective": summary_a.learned_rho_objective,
            "co_kriging_rho_aset_margin": summary_a.learned_rho_aset,
            "verified_optimal_design": summary_a.best_fine_result.to_dict(),
            "brute_force_best_design": pkg_a["brute_force_fine_grid_comparison"],
            "verified_fine_pareto_front": [r.to_dict() for r in summary_a.pareto_fine],
            "sobol_sensitivity_aset_margin": summary_a.sobol_aset_margin.to_dict(),
            "sobol_sensitivity_objective": summary_a.sobol_objective.to_dict(),
        },
        "benchmark_b_macfp_wood_pyrolysis_calibration": {
            "manifest": str(yaml_b),
            "ahj_package_json": pkg_b["ahj_package_json"],
            "experimental_datasets": {
                "tga_10kmin_n2": manifest_b.calibration_config["tga_exp_csv"],
                "umd_capa_50kw_n2": manifest_b.calibration_config["gasification_exp_csv"],
            },
            "n_coarse_fds_evals": len(summary_b.coarse_results),
            "n_fine_fds_evals": len(summary_b.fine_results),
            "n_brute_force_fine_evals": len(bf_results_b),
            "per_run_coarse_vs_fine_speedup": summary_b.coarse_to_fine_per_run_speedup,
            "mf_bo_wall_time_s": summary_b.total_wall_time_s,
            "mf_bo_fds_cpu_time_s": summary_b.total_fds_cpu_time_s,
            "brute_force_28_fine_wall_time_s": bf_wall_b,
            "measured_wall_clock_speedup_vs_28_fine": pkg_b["brute_force_fine_grid_comparison"]["wall_clock_speedup_factor"],
            "measured_cpu_speedup_vs_28_fine": pkg_b["brute_force_fine_grid_comparison"]["cpu_time_speedup_factor"],
            "co_kriging_rho_objective": summary_b.learned_rho_objective,
            "calibrated_optimal_parameters": summary_b.best_fine_result.params,
            "calibrated_fit_metrics": summary_b.best_fine_result.metrics,
            "brute_force_comparison": pkg_b["brute_force_fine_grid_comparison"],
            "sobol_sensitivity_accuracy": summary_b.sobol_aset_margin.to_dict(),
        },
    }

    results_json_path = p6_root / "p6_optimizer_results.json"
    results_json_path.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")
    print(f"\n=== ALL PROTOTYPE 6 BENCHMARKS COMPLETE! Saved {results_json_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
