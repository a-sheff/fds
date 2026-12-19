#!/usr/bin/env python3
"""
Command-Line Interface for fds_opt:
Declarative Parameterized FDS Study, FPE Code-Compliance Evaluator, and
Multi-Fidelity Coarse-to-Fine Bayesian Optimizer.

Usage:
    python fds_opt_cli.py run --manifest path/to/study.yaml [--seed 42] [--prefix ahj]
    python fds_opt_cli.py check-compliance --manifest path/to/study.yaml --run-dir path/to/run --chid case_id
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as a script or as a module
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from fds_opt.ahj_report import generate_ahj_peer_review_package
    from fds_opt.compliance import evaluate_fpe_compliance
    from fds_opt.multifidelity_bo import MultiFidelityBayesianOptimizer
    from fds_opt.parsers import parse_fds_csv
    from fds_opt.study import FDSStudyRunner, StudyManifest
else:
    from .ahj_report import generate_ahj_peer_review_package
    from .compliance import evaluate_fpe_compliance
    from .multifidelity_bo import MultiFidelityBayesianOptimizer
    from .parsers import parse_fds_csv
    from .study import FDSStudyRunner, StudyManifest


def cmd_run(args: argparse.Namespace) -> int:
    manifest = StudyManifest.from_yaml(args.manifest)
    runner = FDSStudyRunner(manifest=manifest)
    optimizer = MultiFidelityBayesianOptimizer(
        manifest=manifest,
        runner=runner,
        seed=args.seed,
    )
    summary = optimizer.run()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else manifest.output_dir
    pkg = generate_ahj_peer_review_package(
        summary=summary,
        manifest=manifest,
        package_dir=out_dir,
        prefix=args.prefix,
    )
    best = summary.best_fine_result
    print(f"[fds_opt] Study '{manifest.study_name}' completed in {summary.total_wall_time_s:.2f} s.")
    print(f"[fds_opt] Coarse runs: {len(summary.coarse_results)} | Fine runs: {len(summary.fine_results)}")
    print(f"[fds_opt] Per-run speedup (coarse vs fine): {summary.coarse_to_fine_per_run_speedup:.2f}x")
    print(f"[fds_opt] Optimal Fine Design ({best.eval_id}): feasible={best.feasible}, objective={best.objective:.4f}")
    print(f"[fds_opt] Optimal Parameters: {json.dumps(best.params)}")
    print(f"[fds_opt] AHJ Package JSON: {pkg['ahj_package_json']}")
    return 0


def cmd_check_compliance(args: argparse.Namespace) -> int:
    manifest = StudyManifest.from_yaml(args.manifest)
    if manifest.compliance_config is None:
        print("Error: Manifest does not define a 'compliance' block.", file=sys.stderr)
        return 1
    run_dir = Path(args.run_dir).resolve()
    chid = args.chid
    devc = parse_fds_csv(run_dir / f"{chid}_devc.csv")
    hrr_p = run_dir / f"{chid}_hrr.csv"
    hrr = parse_fds_csv(hrr_p) if hrr_p.exists() else None
    hvac_p = run_dir / f"{chid}_hvac.csv"
    hvac = parse_fds_csv(hvac_p) if hvac_p.exists() else None
    params = json.loads(args.params_json) if args.params_json else {}
    res = evaluate_fpe_compliance(
        cfg=manifest.compliance_config,
        devc_data=devc,
        hrr_data=hrr,
        hvac_data=hvac,
        design_params=params,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.all_passed else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fds_opt_cli",
        description="Multi-Fidelity Coarse-to-Fine Surrogate-Assisted Bayesian FDS Design Optimizer & AHJ Suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Execute two-stage Multi-Fidelity BO campaign on a study.yaml manifest")
    p_run.add_argument("--manifest", "-m", required=True, help="Path to declarative study.yaml")
    p_run.add_argument("--seed", type=int, default=42, help="Random seed for LHS / Sobol / GP restarts")
    p_run.add_argument("--prefix", default="ahj", help="Filename prefix for AHJ peer-review outputs")
    p_run.add_argument("--output-dir", default=None, help="Optional override output directory")
    p_run.set_defaults(func=cmd_run)

    p_chk = sub.add_parser("check-compliance", help="Audit an existing FDS run directory against FPE code rules")
    p_chk.add_argument("--manifest", "-m", required=True, help="Path to study.yaml containing compliance rules")
    p_chk.add_argument("--run-dir", required=True, help="Directory containing <CHID>_devc.csv")
    p_chk.add_argument("--chid", required=True, help="FDS CHID prefix")
    p_chk.add_argument("--params-json", default=None, help="JSON dict of design parameters")
    p_chk.set_defaults(func=cmd_check_compliance)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
