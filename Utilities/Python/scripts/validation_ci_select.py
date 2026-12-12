#!/usr/bin/env python3
"""Select representative FDS validation cases for Firebot and targeted PR CI.

Standard-library only so it can run on lightweight CI runners (for example,
GitHub Actions ubuntu-24.04) as well as Firebot HPC hosts without activating
a scientific Python environment.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
FDS_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_MANIFEST = FDS_ROOT / "Validation" / "FDS_CI_Val_Cases.json"

SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+\Z")


def load_manifest(path=DEFAULT_MANIFEST):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_repo_path(path_str):
    p = path_str.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def expand_companions(selected_cases, full_tables=False):
    """Optionally expand multi-case table companions (e.g., Ranz_Marshall Table 2)."""
    if not full_tables:
        return list(selected_cases)
    expanded = []
    seen = set()
    for case in selected_cases:
        if case["id"] not in seen:
            expanded.append(case)
            seen.add(case["id"])
        for comp in case.get("companion_cases", []):
            comp_id = f"{case['dataset']}/{comp}"
            if comp_id in seen:
                continue
            comp_entry = dict(case)
            comp_entry["id"] = comp_id
            comp_entry["file"] = comp
            comp_entry["companion_cases"] = []
            comp_entry["is_companion"] = True
            expanded.append(comp_entry)
            seen.add(comp_id)
    return expanded


def filter_cases(cases, max_ranks=None):
    if max_ranks is None:
        return list(cases), []
    kept = []
    dropped = []
    for case in cases:
        if int(case.get("mpi_ranks", 1)) <= max_ranks:
            kept.append(case)
        else:
            dropped.append(case["id"])
    return kept, dropped


def select_by_tier(manifest, tier=1, domains=None, tags=None, max_ranks=None, full_tables=False):
    domains_set = set(domains or [])
    tags_set = set(tags or [])
    selected = []
    for case in manifest["cases"]:
        if int(case["tier"]) > tier:
            continue
        if domains_set and case["domain"] not in domains_set:
            continue
        if tags_set and not (tags_set & set(case.get("tags", []))):
            continue
        selected.append(case)
    selected = expand_companions(selected, full_tables=full_tables)
    selected, dropped = filter_cases(selected, max_ranks=max_ranks)
    return {
        "mode": f"tier{tier}",
        "run_simulations": len(selected) > 0,
        "run_post_check": len(selected) > 0,
        "escalated": False,
        "cases": selected,
        "dropped_by_max_ranks": dropped,
        "reasons": [f"Explicit tier <= {tier} selection"],
        "unmapped_validation_datasets": [],
        "changed_files_count": 0,
    }


def select_for_changed_files(
    manifest,
    changed_files,
    complete=True,
    tier_cap=2,
    escalate_tier=1,
    max_ranks=None,
    full_tables=False,
):
    """Map changed repository paths to a targeted subset of CI validation cases."""
    rules = manifest["source_rules"]
    cases_by_id = {c["id"]: c for c in manifest["cases"]}
    cases_by_dataset = {}
    for c in manifest["cases"]:
        cases_by_dataset.setdefault(c["dataset"], []).append(c)

    escalate_paths = set(rules.get("escalate_tier1_paths", []))
    escalate_prefixes = tuple(rules.get("escalate_tier1_prefixes", []))
    ignore_prefixes = tuple(rules.get("ignore_prefixes", []))
    ignore_files = set(rules.get("ignore_files", []))
    subsystem_map = rules.get("subsystem_map", {})

    norm_files = sorted({normalize_repo_path(p) for p in changed_files if p and p.strip()})

    selected_ids = set()
    reasons = []
    escalated = False
    run_post_check = False
    unmapped_val_datasets = set()

    if not complete:
        escalated = True
        reasons.append(f"Incomplete changed-file list; failing safe to Tier {escalate_tier}")
        for c in manifest["cases"]:
            if int(c["tier"]) <= escalate_tier:
                selected_ids.add(c["id"])

    for path in norm_files:
        if path in ignore_files or path.startswith(ignore_prefixes):
            continue

        # Escalation paths (core driver, types, build system, GPU kernels)
        if path in escalate_paths or path.startswith(escalate_prefixes):
            escalated = True
            reasons.append(f"{path}: core/build change -> Tier {escalate_tier} suite")
            for c in manifest["cases"]:
                if int(c["tier"]) <= escalate_tier:
                    selected_ids.add(c["id"])
            continue

        # Specific Source subsystem mapping
        if path in subsystem_map:
            spec = subsystem_map[path]
            reasons.append(f"{path}: {spec.get('reason', 'subsystem match')}")
            req_tags = set(spec.get("tags", []))
            req_cases = set(spec.get("cases", []))
            for cid in req_cases:
                if cid in cases_by_id and int(cases_by_id[cid]["tier"]) <= tier_cap:
                    selected_ids.add(cid)
            if req_tags:
                for c in manifest["cases"]:
                    if int(c["tier"]) <= tier_cap and (req_tags & set(c.get("tags", []))):
                        selected_ids.add(c["id"])
            continue

        # Unknown Source file -> fail safe to Tier 1 (or escalate_tier)
        if path.startswith("Source/"):
            escalated = True
            reasons.append(f"{path}: unmapped Source file -> fail safe to Tier {escalate_tier}")
            for c in manifest["cases"]:
                if int(c["tier"]) <= escalate_tier:
                    selected_ids.add(c["id"])
            continue

        # Direct edits to Validation/<Dataset>/...
        if path.startswith("Validation/"):
            parts = path.split("/")
            if len(parts) >= 2:
                ds = parts[1]
                if ds in cases_by_dataset:
                    reasons.append(f"{path}: modified CI validation dataset {ds}")
                    for c in cases_by_dataset[ds]:
                        if int(c["tier"]) <= tier_cap:
                            selected_ids.add(c["id"])
                elif ds in ("FDS_CI_Val_Cases.json", "FDS_CI_Val_Cases.sh", "Common_Run_All.sh"):
                    reasons.append(f"{path}: CI validation harness modified -> Tier 1 smoke set")
                    for c in manifest["cases"]:
                        if int(c["tier"]) <= 1:
                            selected_ids.add(c["id"])
                elif "." not in ds:
                    unmapped_val_datasets.add(ds)
                    reasons.append(f"{path}: dataset {ds} is outside CI manifest (run Validation/{ds}/Run_All.sh separately)")
            continue

        # Python plotting/validation utilities -> post-check only unless Source also changed
        if path.startswith("Utilities/Python/"):
            run_post_check = True
            reasons.append(f"{path}: validation post-processing/plotting script changed")
            continue

        # qfds.sh or cluster scripts -> light smoke check
        if path == "Utilities/Scripts/qfds.sh":
            reasons.append(f"{path}: job submission wrapper changed -> 1 serial + 1 parallel smoke case")
            for cid in ("CAROLFIRE/CAROLFIRE_PT_17.fds", "NIST_NRC/NIST_NRC_16.fds"):
                if cid in cases_by_id:
                    selected_ids.add(cid)
            continue

    # Preserve manifest order
    ordered = [c for c in manifest["cases"] if c["id"] in selected_ids]
    ordered = expand_companions(ordered, full_tables=full_tables)
    ordered, dropped = filter_cases(ordered, max_ranks=max_ranks)

    if not reasons:
        reasons.append("No Source, Build, or CI validation files modified; skipping validation simulations")

    return {
        "mode": "targeted",
        "run_simulations": len(ordered) > 0,
        "run_post_check": run_post_check or len(ordered) > 0,
        "escalated": escalated,
        "cases": ordered,
        "dropped_by_max_ranks": dropped,
        "reasons": reasons,
        "unmapped_validation_datasets": sorted(unmapped_val_datasets),
        "changed_files_count": len(norm_files),
    }


def git_diff_files(base_ref, head_ref=None, repo_root=FDS_ROOT):
    cmd = ["git", "-C", str(repo_root), "diff", "--name-only", base_ref]
    if head_ref:
        cmd.append(head_ref)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def github_pr_files():
    """Fetch changed PR filenames via the GitHub REST API (mirrors pr_security.py)."""
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not event_path or not repository or not token:
        raise RuntimeError("GITHUB_EVENT_PATH, GITHUB_REPOSITORY, and GH_TOKEN are required for --github-pr")
    if not REPO_RE.fullmatch(repository):
        raise ValueError(f"Invalid repository name: {repository}")

    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    number = int(event["number"])
    head_sha = event["pull_request"]["head"]["sha"]
    if not SHA_RE.fullmatch(head_sha):
        raise ValueError(f"Invalid head SHA: {head_sha}")

    def api_get(path):
        req = urllib.request.Request(
            "https://api.github.com" + path,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": "Bearer " + token,
                "User-Agent": "fds-validation-ci-selector",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())

    pull = api_get(f"/repos/{repository}/pulls/{number}")
    files = []
    for page in range(1, 31):
        batch = api_get(f"/repos/{repository}/pulls/{number}/files?per_page=100&page={page}")
        files.extend(batch)
        if len(batch) < 100:
            break
    paths = []
    for item in files:
        if item.get("filename"):
            paths.append(item["filename"])
        if item.get("previous_filename"):
            paths.append(item["previous_filename"])
    complete = len(files) == int(pull.get("changed_files", len(files)))
    return paths, complete


def format_output(result, fmt="text"):
    cases = result["cases"]
    total_ranks = sum(int(c["mpi_ranks"]) for c in cases)
    max_ranks = max((int(c["mpi_ranks"]) for c in cases), default=0)

    if fmt == "json":
        payload = dict(result)
        payload["case_count"] = len(cases)
        payload["total_mpi_ranks"] = total_ranks
        payload["max_mpi_ranks"] = max_ranks
        return json.dumps(payload, indent=2)

    if fmt == "case-ids":
        return "\n".join(c["id"] for c in cases)

    if fmt == "tsv":
        lines = []
        for c in cases:
            aux = ",".join(c.get("aux_files", []))
            lines.append(f"{c['dataset']}\t{c['file']}\t{c['mpi_ranks']}\t{c['omp_threads']}\t{aux}")
        return "\n".join(lines)

    if fmt == "qfds":
        lines = []
        for c in cases:
            pflag = f"-p {c['mpi_ranks']} " if int(c["mpi_ranks"]) > 1 else ""
            oflag = f"-o {c['omp_threads']} " if int(c["omp_threads"]) > 1 else ""
            lines.append(f"$QFDS {pflag}{oflag}-d {c['dataset']}/CI_Results {c['file']}")
        return "\n".join(lines)

    if fmt == "github":
        kv = {
            "run_simulations": str(result["run_simulations"]).lower(),
            "run_post_check": str(result["run_post_check"]).lower(),
            "escalated": str(result["escalated"]).lower(),
            "case_count": str(len(cases)),
            "max_mpi_ranks": str(max_ranks),
            "total_mpi_ranks": str(total_ranks),
            "case_ids_csv": ",".join(c["id"] for c in cases),
            "unmapped_datasets_csv": ",".join(result["unmapped_validation_datasets"]),
        }
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as stream:
                for k, v in kv.items():
                    stream.write(f"{k}={v}\n")
        return "\n".join(f"{k}={v}" for k, v in kv.items())

    # Default human-readable text summary
    lines = [
        f"Selection mode : {result['mode']}",
        f"Run simulations: {result['run_simulations']} ({len(cases)} cases, sum_ranks={total_ranks}, max_ranks={max_ranks})",
        f"Run post-check : {result['run_post_check']}",
        f"Escalated      : {result['escalated']}",
        "Reasons:",
    ]
    for r in result["reasons"]:
        lines.append(f"  - {r}")
    if result["dropped_by_max_ranks"]:
        lines.append(f"Dropped by --max-ranks ({len(result['dropped_by_max_ranks'])}): {', '.join(result['dropped_by_max_ranks'])}")
    if result["unmapped_validation_datasets"]:
        lines.append(f"Unmapped Validation/ datasets: {', '.join(result['unmapped_validation_datasets'])}")
    if cases:
        lines.append("Selected cases:")
        for c in cases:
            comp_mark = " [companion]" if c.get("is_companion") else ""
            lines.append(f"  [T{c['tier']}] p={c['mpi_ranks']:2d}  {c['id']} ({c['domain']}){comp_mark}")
    return "\n".join(lines)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Select representative FDS CI validation cases by tier or PR/git diff."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to FDS_CI_Val_Cases.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tier", type=int, choices=(1, 2), help="Select static Tier 1 or Tier 1+2 suite")
    group.add_argument("--git-diff", nargs="+", metavar="REF", help="Git diff range: <base> [head]")
    group.add_argument("--files", nargs="+", metavar="PATH", help="Explicit list of changed repo-relative paths")
    group.add_argument("--files-from", metavar="FILE", help="File containing one changed repo-relative path per line")
    group.add_argument("--github-pr", action="store_true", help="Read changed files from GitHub PR event/API")

    parser.add_argument("--domain", action="append", help="Filter static tier selection by domain (repeatable)")
    parser.add_argument("--tag", action="append", help="Filter static tier selection by physics tag (repeatable)")
    parser.add_argument("--tier-cap", type=int, choices=(1, 2), default=2, help="Max tier included in targeted PR selection (default: 2)")
    parser.add_argument("--escalate-tier", type=int, choices=(1, 2), default=1, help="Tier run on global/core escalation (default: 1)")
    parser.add_argument("--max-ranks", type=int, default=None, help="Exclude cases requiring more than N MPI ranks")
    parser.add_argument("--full-tables", action="store_true", help="Include companion cases (e.g., all 9 Ranz_Marshall Table 2 cases)")
    parser.add_argument("--format", choices=("text", "json", "case-ids", "tsv", "qfds", "github"), default="text")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)

    if args.git_diff:
        if len(args.git_diff) > 2:
            parser.error("--git-diff accepts 1 or 2 refs: <base> [head]")
        base_ref = args.git_diff[0]
        head_ref = args.git_diff[1] if len(args.git_diff) == 2 else None
        changed = git_diff_files(base_ref, head_ref)
        result = select_for_changed_files(
            manifest, changed, complete=True,
            tier_cap=args.tier_cap, escalate_tier=args.escalate_tier,
            max_ranks=args.max_ranks, full_tables=args.full_tables,
        )
    elif args.files:
        result = select_for_changed_files(
            manifest, args.files, complete=True,
            tier_cap=args.tier_cap, escalate_tier=args.escalate_tier,
            max_ranks=args.max_ranks, full_tables=args.full_tables,
        )
    elif args.files_from:
        changed = Path(args.files_from).read_text(encoding="utf-8").splitlines()
        result = select_for_changed_files(
            manifest, changed, complete=True,
            tier_cap=args.tier_cap, escalate_tier=args.escalate_tier,
            max_ranks=args.max_ranks, full_tables=args.full_tables,
        )
    elif args.github_pr:
        changed, complete = github_pr_files()
        result = select_for_changed_files(
            manifest, changed, complete=complete,
            tier_cap=args.tier_cap, escalate_tier=args.escalate_tier,
            max_ranks=args.max_ranks, full_tables=args.full_tables,
        )
    else:
        tier = args.tier if args.tier is not None else 1
        result = select_by_tier(
            manifest, tier=tier, domains=args.domain, tags=args.tag,
            max_ranks=args.max_ranks, full_tables=args.full_tables,
        )

    output = format_output(result, fmt=args.format)
    if output:
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
