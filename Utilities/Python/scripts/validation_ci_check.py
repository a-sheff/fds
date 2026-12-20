#!/usr/bin/env python3
"""Check representative FDS CI validation runs for completion, drift, and
subset scatterplot baseline regressions.

Complements Utilities/Python/scripts/validation_git_stats.py by preventing
dilution from untouched datasets in the full `out/` repository and by covering
non-scatterplot and multi-case-aggregator benchmarks directly via CSV drift.
"""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_DIR = SCRIPT_DIR.parent
FDS_ROOT = SCRIPT_DIR.parents[2]
VAL_DIR = FDS_ROOT / "Validation"
DATAPLOT_CSV = PYTHON_DIR / "FDS_validation_dataplot_inputs.csv"
SCATPLOT_CSV = PYTHON_DIR / "FDS_validation_scatterplot_inputs.csv"
DEFAULT_BASELINE = (
    FDS_ROOT
    / "Manuals"
    / "FDS_Validation_Guide"
    / "SCRIPT_FIGURES"
    / "Scatterplots"
    / "validation_ci_baseline.csv"
)

sys.path.insert(0, str(SCRIPT_DIR))
import validation_ci_select as selector


# Match exact case stem before standard FDS output suffixes (avoids e.g. Test_1 matching Test_10)
OUTPUT_SUFFIX_RE = r"(?:_cat)?(?:_devc|_hrr|_line|_ctrl|_HGL|_git|_flux|_rad|_mass|_evac|\.|_)"
FATAL_OUT_RE = re.compile(
    r"(?:^|\b)(?:ERROR:|STOP:.*(?:error|instability|NaN)|forrtl:|SIGSEGV|SIGFPE|Floating-point exception)\b",
    re.IGNORECASE,
)


def find_matching_dataplot_rows(cases, dataplot_csv=DATAPLOT_CSV):
    """Return 1-based CSV row numbers in FDS_validation_dataplot_inputs.csv
    that directly correspond to the selected CI cases."""
    patterns_by_ds = {}
    for c in cases:
        stem = c["file"][:-4] if c["file"].endswith(".fds") else c["file"]
        pat = re.compile(r"(?:^|/)" + re.escape(stem) + OUTPUT_SUFFIX_RE, re.IGNORECASE)
        patterns_by_ds.setdefault(c["dataset"], []).append((c["id"], pat))

    matched_rows = []
    case_row_counts = {c["id"]: 0 for c in cases}
    quantities = set()
    aggregated_warnings = []

    with Path(dataplot_csv).open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_num, row in enumerate(reader, start=2):
            if (row.get("switch_id") or "").strip() != "d":
                continue
            d2 = (row.get("d2_Filename") or "").strip()
            ver = (row.get("VerStr_Filename") or "").strip()
            ds = d2.split("/")[0] if "/" in d2 else (ver.split("/")[0] if "/" in ver else "")
            if ds not in patterns_by_ds:
                continue
            for cid, pat in patterns_by_ds[ds]:
                if pat.search(d2) or pat.search(ver):
                    matched_rows.append(row_num)
                    case_row_counts[cid] += 1
                    q = (row.get("Quantity") or "").strip()
                    if q and q != "0":
                        quantities.add(q)
                    if any(tok in d2 for tok in ("All_Tests", "Table_")):
                        aggregated_warnings.append((cid, d2, q))
                    break

    return {
        "row_numbers": sorted(set(matched_rows)),
        "case_row_counts": case_row_counts,
        "quantities": sorted(quantities),
        "aggregated_rows": aggregated_warnings,
    }


def check_run_health(cases, val_dir=VAL_DIR, results_subdir="CI_Results", allow_dirty=False):
    """Verify each selected case finished cleanly without errors or dirty git hash."""
    errors = []
    warnings = []
    checked = 0

    for c in cases:
        checked += 1
        stem = c["file"][:-4]
        run_dir = Path(val_dir) / c["dataset"] / results_subdir
        # Handle &CATF cases where FDS writes <stem>_cat.out or <stem>.out
        out_candidates = [run_dir / f"{stem}.out", run_dir / f"{stem}_cat.out"]
        out_file = next((p for p in out_candidates if p.exists()), None)

        if out_file is None:
            errors.append(f"{c['id']}: missing .out file in {run_dir}")
            continue

        text = out_file.read_text(encoding="utf-8", errors="ignore")
        if "STOP: FDS completed successfully" not in text:
            errors.append(f"{c['id']}: did not complete successfully ({out_file.name})")
        if FATAL_OUT_RE.search(text):
            errors.append(f"{c['id']}: fatal error signature found in {out_file.name}")

        git_candidates = [run_dir / f"{stem}_git.txt", run_dir / f"{stem}_cat_git.txt"]
        git_file = next((p for p in git_candidates if p.exists()), None)
        if git_file is None:
            warnings.append(f"{c['id']}: missing *_git.txt in {run_dir}")
        else:
            git_rev = git_file.read_text(encoding="utf-8", errors="ignore").strip()
            if "dirty" in git_rev.lower() and not allow_dirty:
                errors.append(f"{c['id']}: dirty git revision '{git_rev}' (pass --allow-dirty for local checks)")

    return checked, errors, warnings


def _parse_fds_csv(path):
    """Read an FDS CSV (unit row + header row, or single header row) into {col: [floats]}."""
    with Path(path).open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        return {}

    # Detect whether row 0 is units (e.g., s, C, kW) and row 1 is column names
    def is_float_row(row):
        vals = [v.strip() for v in row if v.strip()]
        if not vals:
            return False
        good = 0
        for v in vals[: min(5, len(vals))]:
            try:
                float(v)
                good += 1
            except ValueError:
                pass
        return good >= max(1, min(5, len(vals)) // 2)

    if len(rows) >= 3 and not is_float_row(rows[0]) and not is_float_row(rows[1]) and is_float_row(rows[2]):
        headers = [h.strip() for h in rows[1]]
        data_rows = rows[2:]
    else:
        headers = [h.strip() for h in rows[0]]
        data_rows = rows[1:]

    cols = {h: [] for h in headers if h}
    for row in data_rows:
        for h, val in zip(headers, row):
            if not h:
                continue
            s = val.strip()
            if not s:
                continue
            try:
                x = float(s)
            except ValueError:
                continue
            cols[h].append(x)
    return cols


def check_csv_drift(
    cases,
    val_dir=VAL_DIR,
    results_subdir="CI_Results",
    out_dir=None,
    rel_warn=0.05,
    rel_err=0.10,
    abs_floor=1e-4,
):
    """Direct per-case CSV comparison against baseline `out/` (zero dilution)."""
    errors = []
    warnings = []
    compared_files = 0
    out_root = Path(out_dir) if out_dir else (FDS_ROOT.parent / "out")

    if not out_root.exists():
        warnings.append(f"Baseline out directory not found at {out_root}; skipping per-case CSV drift check.")
        return compared_files, errors, warnings

    skip_cols = {"Time", "s", "FDS Time", "x", "y", "z", "Position", "Height", "Distance"}
    suffixes = ("_devc.csv", "_hrr.csv", "_line.csv", "_ctrl.csv", "_cat_devc.csv", "_cat_hrr.csv", "_cat_line.csv")

    for c in cases:
        stem = c["file"][:-4]
        run_dir = Path(val_dir) / c["dataset"] / results_subdir
        base_dir = out_root / c["dataset"]
        if not run_dir.exists() or not base_dir.exists():
            continue

        matched_any = False
        for suf in suffixes:
            cur_csv = run_dir / f"{stem}{suf}"
            base_csv = base_dir / f"{stem}{suf}"
            if not cur_csv.exists() or not base_csv.exists():
                continue
            matched_any = True
            compared_files += 1
            cur_cols = _parse_fds_csv(cur_csv)
            base_cols = _parse_fds_csv(base_csv)

            for col, base_vals in base_cols.items():
                if col in skip_cols or not base_vals or col not in cur_cols:
                    continue
                cur_vals = cur_cols[col]
                if not cur_vals:
                    errors.append(f"{c['id']} ({cur_csv.name}:{col}): empty current series")
                    continue
                if any(not math.isfinite(v) for v in cur_vals):
                    errors.append(f"{c['id']} ({cur_csv.name}:{col}): non-finite value (NaN/Inf)")
                    continue

                base_peak = max(abs(v) for v in base_vals)
                cur_peak = max(abs(v) for v in cur_vals)
                if base_peak < abs_floor and cur_peak < abs_floor:
                    continue
                denom = max(base_peak, abs_floor)
                rel_diff = (cur_peak - base_peak) / denom
                if abs(rel_diff) > rel_err:
                    errors.append(
                        f"{c['id']} ({cur_csv.name}:{col}): peak drift {rel_diff:+.2%} "
                        f"exceeds {rel_err:.0%} (current={cur_peak:.4g}, baseline={base_peak:.4g})"
                    )
                elif abs(rel_diff) > rel_warn:
                    warnings.append(
                        f"{c['id']} ({cur_csv.name}:{col}): peak drift {rel_diff:+.2%} "
                        f"(current={cur_peak:.4g}, baseline={base_peak:.4g})"
                    )

        if not matched_any:
            warnings.append(f"{c['id']}: no overlapping CSV files found between {run_dir} and {base_dir}")

    return compared_files, errors, warnings


def compare_against_ci_baseline(stats_csv, baseline_csv, threshold=Decimal("0.10")):
    """Compare subset scatterplot stats against CI baseline using validation_git_stats.py rules."""
    errors = []
    warnings = []
    if not Path(baseline_csv).exists():
        warnings.append(f"CI baseline file not found ({baseline_csv}); run with --update-baseline to create it.")
        return errors, warnings

    with Path(baseline_csv).open("r", encoding="utf-8", newline="") as handle:
        baseline = {row["Quantity"]: row for row in csv.DictReader(handle)}
    with Path(stats_csv).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        qty = row["Quantity"]
        if qty not in baseline:
            warnings.append(f"{qty}: not present in CI baseline {baseline_csv}")
            continue
        for metric in ("Sigma_Model", "Bias"):
            try:
                cur = Decimal(row[metric])
                ref = Decimal(baseline[qty][metric])
                if not cur.is_finite() or not ref.is_finite():
                    raise ValueError("non-finite")
            except (KeyError, TypeError, ValueError, InvalidOperation):
                errors.append(f"{qty}: invalid {metric} in scatterplot output or baseline")
                continue

            diff = Decimal(0) if (ref == 0 and cur == 0) else (
                Decimal("Infinity").copy_sign(cur) if ref == 0 else (cur - ref) / abs(ref)
            )
            if abs(diff) > threshold:
                cur_err = cur if metric == "Sigma_Model" else abs(cur - 1)
                ref_err = ref if metric == "Sigma_Model" else abs(ref - 1)
                msg = (
                    f"{qty}: {metric} relative diff {diff:+.2%} exceeds {threshold:.0%} "
                    f"(current={cur}, baseline={ref})"
                )
                if cur_err > ref_err:
                    errors.append(msg)
                else:
                    warnings.append("Improvement: " + msg)
    return errors, warnings


def run_subset_dataplot(
    cases,
    val_dir=VAL_DIR,
    results_subdir="CI_Results",
    exp_dir=None,
    out_dir=None,
    baseline_csv=DEFAULT_BASELINE,
    update_baseline=False,
):
    """Run fdsplotlib.dataplot + scatplot strictly on matched CI rows."""
    row_info = find_matching_dataplot_rows(cases)
    row_nums = row_info["row_numbers"]
    if not row_nums:
        return [], ["No direct dataplot rows matched selected cases; skipping dataplot check."]

    exp_root = Path(exp_dir) if exp_dir else (FDS_ROOT.parent / "exp")
    if not exp_root.exists():
        return [f"Experimental data directory not found at {exp_root}; cannot run --check-dataplot."], []

    sys.path.insert(0, str(PYTHON_DIR))
    try:
        import fdsplotlib
    except ImportError as exc:
        return [f"Cannot import fdsplotlib ({exc}); activate the FDS Python environment for --check-dataplot."], []

    # Stage freshly run outputs into a temporary cmpdir mirroring out/<Dataset>/
    with tempfile.TemporaryDirectory(prefix="fds-ci-val-") as tmp:
        tmp_path = Path(tmp)
        cmp_dir = tmp_path / "cmp"
        plt_dir = tmp_path / "plt"
        scat_dir = tmp_path / "scat"
        cmp_dir.mkdir()
        plt_dir.mkdir()
        scat_dir.mkdir()

        out_root = Path(out_dir) if out_dir else (FDS_ROOT.parent / "out")
        for c in cases:
            ds_cmp = cmp_dir / c["dataset"]
            ds_cmp.mkdir(exist_ok=True)
            run_dir = Path(val_dir) / c["dataset"] / results_subdir
            # If refreshing baseline directly from out/, fall back to out_root when CI_Results absent
            src_dir = run_dir if run_dir.exists() else (out_root / c["dataset"])
            if not src_dir.exists():
                continue
            for item in src_dir.iterdir():
                if item.is_file() and (item.name.endswith(".csv") or item.name.endswith("_git.txt")):
                    shutil.copy2(item, ds_cmp / item.name)

        saved_data, drange = fdsplotlib.dataplot(
            config_filename=str(DATAPLOT_CSV),
            expdir=str(exp_root) + "/",
            cmpdir=str(cmp_dir) + "/",
            pltdir=str(plt_dir) + "/",
            close_figs=True,
            verbose=False,
            plot_range=row_nums,
        )
        fdsplotlib.scatplot(
            saved_data,
            drange,
            Manuals_Dir=str(plt_dir) + "/",
            Scatterplot_Inputs_File=str(SCATPLOT_CSV),
            Stats_Output="Validation",
            Scatterplot_Dir=str(scat_dir) + "/",
            verbose=False,
        )

        stats_csv = scat_dir / "validation_scatterplot_output.csv"
        if not stats_csv.exists():
            return ["fdsplotlib.scatplot did not produce validation_scatterplot_output.csv."], []

        if update_baseline:
            Path(baseline_csv).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stats_csv, baseline_csv)
            return [], [f"Updated CI scatterplot baseline: {baseline_csv}"]

        return compare_against_ci_baseline(stats_csv, baseline_csv)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Verify representative FDS CI validation runs and check for accuracy regressions."
    )
    parser.add_argument("--manifest", default=str(selector.DEFAULT_MANIFEST))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tier", type=int, choices=(1, 2), default=None)
    group.add_argument("--git-diff", nargs="+", metavar="REF")
    group.add_argument("--files", nargs="+", metavar="PATH")
    group.add_argument("--files-from", metavar="FILE")

    parser.add_argument("--tier-cap", type=int, choices=(1, 2), default=2)
    parser.add_argument("--escalate-tier", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-ranks", type=int, default=None)
    parser.add_argument("--full-tables", action="store_true")

    parser.add_argument("--results-subdir", default="CI_Results", help="Per-dataset output subdir (default: CI_Results)")
    parser.add_argument("--out-dir", default=None, help="Path to baseline out/ repository")
    parser.add_argument("--exp-dir", default=None, help="Path to experimental data exp/ repository")
    parser.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE), help="Path to CI scatterplot baseline CSV")

    parser.add_argument("--show-plot-range", action="store_true", help="Print matched dataplot CSV row numbers and exit")
    parser.add_argument("--check-runs", action="store_true", help="Verify .out completion and git revision cleanliness")
    parser.add_argument("--check-drift", action="store_true", help="Direct per-case CSV drift check against baseline out/")
    parser.add_argument("--check-dataplot", action="store_true", help="Run subset fdsplotlib dataplot/scatplot baseline check")
    parser.add_argument("--update-baseline", action="store_true", help="Write/refresh CI scatterplot baseline CSV")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow dirty git strings during local developer checks")
    parser.add_argument("--rel-warn", type=float, default=0.05, help="Relative CSV peak drift warning threshold (default: 0.05)")
    parser.add_argument("--rel-err", type=float, default=0.10, help="Relative CSV peak drift error threshold (default: 0.10)")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    manifest = selector.load_manifest(args.manifest)

    if args.git_diff:
        base_ref = args.git_diff[0]
        head_ref = args.git_diff[1] if len(args.git_diff) == 2 else None
        changed = selector.git_diff_files(base_ref, head_ref)
        sel = selector.select_for_changed_files(
            manifest, changed, tier_cap=args.tier_cap,
            escalate_tier=args.escalate_tier, max_ranks=args.max_ranks,
            full_tables=args.full_tables,
        )
    elif args.files:
        sel = selector.select_for_changed_files(
            manifest, args.files, tier_cap=args.tier_cap,
            escalate_tier=args.escalate_tier, max_ranks=args.max_ranks,
            full_tables=args.full_tables,
        )
    elif args.files_from:
        changed = Path(args.files_from).read_text(encoding="utf-8").splitlines()
        sel = selector.select_for_changed_files(
            manifest, changed, tier_cap=args.tier_cap,
            escalate_tier=args.escalate_tier, max_ranks=args.max_ranks,
            full_tables=args.full_tables,
        )
    else:
        tier = args.tier if args.tier is not None else 1
        sel = selector.select_by_tier(manifest, tier=tier, max_ranks=args.max_ranks, full_tables=args.full_tables)

    cases = sel["cases"]
    if not cases:
        print("No CI validation cases selected.")
        return 0

    if args.show_plot_range:
        info = find_matching_dataplot_rows(cases)
        no_rows = [cid for cid, cnt in info["case_row_counts"].items() if cnt == 0]
        print(f"Selected cases          : {len(cases)}")
        print(f"Matched dataplot rows   : {len(info['row_numbers'])}")
        print(f"Matched quantities      : {len(info['quantities'])}")
        print(f"Non-scatterplot cases   : {len(no_rows)} ({', '.join(no_rows)})")
        if info["aggregated_rows"]:
            print("Multi-case aggregator rows (use --check-drift or --full-tables for subset runs):")
            for cid, d2, q in info["aggregated_rows"]:
                print(f"  - {cid} -> {d2} ({q})")
        print(f"plot_range              : {info['row_numbers']}")
        return 0

    # Default to --check-runs + --check-drift if no specific action flag was set
    do_runs = args.check_runs or not (args.check_drift or args.check_dataplot or args.update_baseline)
    do_drift = args.check_drift or not (args.check_runs or args.check_dataplot or args.update_baseline)

    all_errors = []
    all_warnings = []

    if do_runs:
        n_chk, errs, warns = check_run_health(
            cases, results_subdir=args.results_subdir, allow_dirty=args.allow_dirty
        )
        print(f"[check-runs] Checked {n_chk} cases: {len(errs)} error(s), {len(warns)} warning(s)")
        all_errors.extend(errs)
        all_warnings.extend(warns)

    if do_drift:
        n_cmp, errs, warns = check_csv_drift(
            cases,
            results_subdir=args.results_subdir,
            out_dir=args.out_dir,
            rel_warn=args.rel_warn,
            rel_err=args.rel_err,
        )
        print(f"[check-drift] Compared {n_cmp} CSV file(s): {len(errs)} error(s), {len(warns)} warning(s)")
        all_errors.extend(errs)
        all_warnings.extend(warns)

    if args.check_dataplot or args.update_baseline:
        errs, warns = run_subset_dataplot(
            cases,
            results_subdir=args.results_subdir,
            exp_dir=args.exp_dir,
            out_dir=args.out_dir,
            baseline_csv=args.baseline_csv,
            update_baseline=args.update_baseline,
        )
        print(f"[check-dataplot] Completed: {len(errs)} error(s), {len(warns)} warning(s)")
        all_errors.extend(errs)
        all_warnings.extend(warns)

    for w in all_warnings:
        print(f"Warning: {w}")
    for e in all_errors:
        print(f"Error: {e}")

    if all_errors:
        print(f"\nCI validation check FAILED with {len(all_errors)} error(s).")
        return 1
    print("\nCI validation check PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
