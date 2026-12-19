#!/usr/bin/env python3
"""
Re-runs ONLY Benchmark A's Multi-Fidelity BO campaign (cleaning old s1_* and s2_* directories)
while preserving the already-completed live FDS runs for Benchmark A's 18-run Brute-Force
Fine-Grid LHS baseline (bf_fine_fine_*) and Benchmark B's MaCFP-4 Wood calibration, then
regenerates all AHJ peer-review packages, PNG plots, and p6_optimizer_results.json.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from fds_opt.ahj_report import generate_ahj_peer_review_package
from fds_opt.compliance import evaluate_fpe_compliance
from fds_opt.multifidelity_bo import MultiFidelityBayesianOptimizer
from fds_opt.parsers import parse_fds_csv
from fds_opt.run_p6_benchmarks import plot_benchmark_a_tenability_comparison
from fds_opt.study import FDSStudyRunner, SimulationResult, StudyManifest


def main() -> int:
    p6_root = Path(
        "/Users/alexshefferman/Documents/FDS Development/fds_fpe_prototypes/Prototypes_Output/P6_Design_Optimizer"
    )
    prev_json_path = p6_root / "p6_optimizer_results.json"
    prev_data = json.loads(prev_json_path.read_text(encoding="utf-8"))
    prev_pkg_a = json.loads(
        (p6_root / "Benchmark_A_Atrium_Smoke_Control" / "benchmark_a_peer_review_package.json").read_text(
            encoding="utf-8"
        )
    )

    yaml_a = p6_root / "Benchmark_A_Atrium_Smoke_Control" / "study_atrium.yaml"
    manifest_a = StudyManifest.from_yaml(yaml_a)
    runs_a_dir = manifest_a.output_dir / "runs"

    # Rehydrate the 18 live Brute-Force Fine-Grid runs already executed on disk
    a_prev = prev_data["benchmark_a_atrium_smoke_control"]
    bf_wall_a = float(a_prev.get("brute_force_18_fine_wall_time_s", a_prev.get("brute_force_16_fine_wall_time_s", 245.64)))
    bf_results_a: List[SimulationResult] = []

    # Read saved bf_fine_fine_* records directly from disk artifacts to verify 100% live files
    from scipy.stats import qmc
    lhs_a = qmc.LatinHypercube(d=manifest_a.dim, scramble=True, seed=777)
    u_bf_a = lhs_a.random(n=18)

    bf_dirs = sorted([d for d in runs_a_dir.iterdir() if d.is_dir() and d.name.startswith("bf_fine_")])
    assert len(bf_dirs) == 18, f"Expected 18 bf_fine dirs, found {len(bf_dirs)}"

    runner_a = FDSStudyRunner(manifest=manifest_a)
    for idx, bdir in enumerate(bf_dirs):
        eid = bdir.name
        u_vec = u_bf_a[idx]
        params = manifest_a.decode_vector(u_vec)
        obj, feas, margins, sec_obj, aset_m, comp_res, metrics = runner_a._eval_fpe_smoke_control(
            bdir, eid, params
        )
        from fds_opt.parsers import parse_fds_out
        out_s = parse_fds_out(bdir / f"{eid}.out")
        assert out_s.completed_normally, f"BF run {eid} did not complete normally!"
        w_s = float(out_s.total_wall_clock_s or out_s.total_cpu_time_s or 80.0)
        c_s = float(out_s.total_cpu_time_s or w_s)
        artifacts = {
            "fds_main": str(bdir / f"{eid}.fds"),
            "main_out": str(bdir / f"{eid}.out"),
            "main_devc_csv": str(bdir / f"{eid}_devc.csv"),
            "main_hrr_csv": str(bdir / f"{eid}_hrr.csv"),
        }
        bf_results_a.append(
            SimulationResult(
                eval_id=eid,
                fidelity="fine",
                u_vector=[float(v) for v in u_vec],
                params=params,
                objective=obj,
                feasible=feas,
                constraint_margins=margins,
                secondary_objectives=sec_obj,
                aset_margin_s=aset_m,
                wall_time_s=w_s,
                fds_cpu_time_s=c_s,
                total_cells=out_s.total_cells,
                run_dir=bdir,
                artifacts=artifacts,
                compliance=comp_res,
                metrics=metrics,
            )
        )

    # Remove old s1_* and s2_* directories before running fresh Multi-Fidelity BO
    for d in list(runs_a_dir.iterdir()):
        if d.is_dir() and (d.name.startswith("s1_") or d.name.startswith("s2_")):
            shutil.rmtree(d)

    print("=== Running Fresh Benchmark A Multi-Fidelity BO Campaign ===", flush=True)
    opt_a = MultiFidelityBayesianOptimizer(manifest=manifest_a, runner=runner_a, seed=42)
    summary_a = opt_a.run()

    print(
        f"[Benchmark A MF-BO Done] Coarse={len(summary_a.coarse_results)}, Fine={len(summary_a.fine_results)} | "
        f"Wall={summary_a.total_wall_time_s:.2f}s, CPU={summary_a.total_fds_cpu_time_s:.2f}s | "
        f"Best Fine={summary_a.best_fine_result.eval_id} (feasible={summary_a.best_fine_result.feasible}, "
        f"obj={summary_a.best_fine_result.objective:.3f}, params={summary_a.best_fine_result.params})",
        flush=True,
    )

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

    for src_str in [
        pkg_a["plots"]["pareto_and_convergence_png"],
        pkg_a["plots"]["sobol_tornado_png"],
        str(ten_png_a),
    ]:
        src_p = Path(src_str)
        dst_p = p6_root / src_p.name
        if src_p.resolve() != dst_p.resolve():
            shutil.copy2(src_p, dst_p)

    n_total_a = len(summary_a.coarse_results) + len(summary_a.fine_results)
    n_bf_a = len(bf_results_a)
    equiv_fine_cpu_a = n_total_a * float(np.mean([r.fds_cpu_time_s for r in bf_results_a]))
    equiv_fine_wall_a = (n_total_a / float(n_bf_a)) * bf_wall_a

    prev_data["benchmark_a_atrium_smoke_control"] = {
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
        "equivalent_23_eval_fine_wall_speedup": equiv_fine_wall_a / max(summary_a.total_wall_time_s, 1e-6),
        "equivalent_23_eval_fine_cpu_speedup": equiv_fine_cpu_a / max(summary_a.total_fds_cpu_time_s, 1e-6),
        "co_kriging_rho_objective": summary_a.learned_rho_objective,
        "co_kriging_rho_aset_margin": summary_a.learned_rho_aset,
        "verified_optimal_design": summary_a.best_fine_result.to_dict(),
        "brute_force_best_design": pkg_a["brute_force_fine_grid_comparison"],
        "verified_fine_pareto_front": [r.to_dict() for r in summary_a.pareto_fine],
        "sobol_sensitivity_aset_margin": summary_a.sobol_aset_margin.to_dict(),
        "sobol_sensitivity_objective": summary_a.sobol_objective.to_dict(),
    }

    prev_json_path.write_text(json.dumps(prev_data, indent=2), encoding="utf-8")
    print(f"Updated {prev_json_path} successfully!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
