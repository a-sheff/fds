#!/usr/bin/env python3
"""Unit and repository-integrity tests for the FDS representative CI validation harness."""

import csv
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
FDS_ROOT = SCRIPT_DIR.parents[2]
VAL_DIR = FDS_ROOT / "Validation"
SRC_DIR = FDS_ROOT / "Source"
MANIFEST_PATH = VAL_DIR / "FDS_CI_Val_Cases.json"
RUNNER_SH = VAL_DIR / "FDS_CI_Val_Cases.sh"
BASELINE_CSV = (
    FDS_ROOT
    / "Manuals"
    / "FDS_Validation_Guide"
    / "SCRIPT_FIGURES"
    / "Scatterplots"
    / "validation_scatterplot_output_baseline.csv"
)

sys.path.insert(0, str(SCRIPT_DIR))
import validation_ci_select as sel
import validation_ci_check as chk


class TestManifestIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = sel.load_manifest(MANIFEST_PATH)

    def test_unique_ids_and_files_exist(self):
        seen = set()
        for case in self.manifest["cases"]:
            cid = case["id"]
            self.assertNotIn(cid, seen, f"Duplicate case id: {cid}")
            seen.add(cid)
            self.assertEqual(cid, f"{case['dataset']}/{case['file']}")
            in_dir = VAL_DIR / case["dataset"] / "FDS_Input_Files"
            fds_path = in_dir / case["file"]
            self.assertTrue(fds_path.is_file(), f"Missing FDS file: {fds_path}")

            # Verify every &CATF OTHER_FILES entry is listed in aux_files and exists
            txt = fds_path.read_text(encoding="utf-8", errors="ignore")
            catf_files = set()
            for block in re.findall(r"&CATF(.*?)/", txt, re.IGNORECASE | re.DOTALL):
                m = re.search(r"OTHER_FILES\s*=\s*(.+)", block, re.IGNORECASE | re.DOTALL)
                if m:
                    catf_files.update(re.findall(r"['\"]([^'\"]+)['\"]", m.group(1)))
            aux_set = set(case.get("aux_files", []))
            self.assertTrue(
                catf_files.issubset(aux_set),
                f"{cid}: CATF files {catf_files} missing from aux_files {aux_set}",
            )
            for aux in aux_set:
                self.assertTrue((in_dir / aux).is_file(), f"{cid}: missing aux file {in_dir / aux}")

            for comp in case.get("companion_cases", []):
                self.assertTrue((in_dir / comp).is_file(), f"{cid}: missing companion {in_dir / comp}")

    def test_mpi_ranks_match_run_all(self):
        for case in self.manifest["cases"]:
            ra = VAL_DIR / case["dataset"] / "Run_All.sh"
            self.assertTrue(ra.is_file(), f"Missing Run_All.sh for {case['dataset']}")
            found_ranks = None
            for line in ra.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("#") or "$QFDS" not in s:
                    continue
                if re.search(r"(?:^|\s)" + re.escape(case["file"]) + r"(?:\s|$)", s):
                    mp = re.search(r"-p\s+(\d+)", s)
                    found_ranks = int(mp.group(1)) if mp else 1
                    break
            self.assertIsNotNone(found_ranks, f"{case['id']} not found in {ra}")
            self.assertEqual(
                case["mpi_ranks"],
                found_ranks,
                f"{case['id']}: manifest mpi_ranks={case['mpi_ranks']} != Run_All.sh {found_ranks}",
            )

    def test_every_source_file_is_mapped(self):
        rules = self.manifest["source_rules"]
        mapped = (
            set(rules["escalate_tier1_paths"])
            | set(rules["ignore_files"])
            | set(rules["subsystem_map"].keys())
        )
        source_files = sorted(
            f"Source/{p.name}"
            for p in SRC_DIR.iterdir()
            if p.is_file() and p.suffix in (".f90", ".m", ".c")
        )
        unmapped = [f for f in source_files if f not in mapped]
        self.assertEqual(unmapped, [], f"Unmapped Source files: {unmapped}")

    def test_all_44_baseline_quantities_covered(self):
        with BASELINE_CSV.open("r", encoding="utf-8", newline="") as handle:
            baseline_qtys = {row["Quantity"] for row in csv.DictReader(handle)}
        res = sel.select_by_tier(self.manifest, tier=2)
        info = chk.find_matching_dataplot_rows(res["cases"])
        missing = sorted(baseline_qtys - set(info["quantities"]))
        self.assertEqual(missing, [], f"Tier 1+2 missing baseline quantities: {missing}")


class TestTargetedPRSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = sel.load_manifest(MANIFEST_PATH)

    def test_docs_only_skips(self):
        res = sel.select_for_changed_files(
            self.manifest,
            ["Manuals/FDS_User_Guide/FDS_User_Guide.tex", "README.md"],
        )
        self.assertFalse(res["run_simulations"])
        self.assertFalse(res["run_post_check"])
        self.assertEqual(len(res["cases"]), 0)

    def test_python_only_runs_post_check_only(self):
        res = sel.select_for_changed_files(
            self.manifest,
            ["Utilities/Python/fdsplotlib.py"],
        )
        self.assertFalse(res["run_simulations"])
        self.assertTrue(res["run_post_check"])

    def test_single_subsystem_targeting(self):
        # HVAC -> small focused set
        hvac = sel.select_for_changed_files(self.manifest, ["Source/hvac.f90"])
        self.assertFalse(hvac["escalated"])
        hvac_ids = {c["id"] for c in hvac["cases"]}
        self.assertEqual(
            hvac_ids,
            {
                "LLNL_Enclosure/LLNL_03.fds",
                "ATF_Corridors/ATF_Corridors_100_kW.fds",
                "PRISME/PRS_D4.fds",
                "PRISME/PR2_FES_PA2a.fds",
            },
        )

        # Finite-rate chemistry -> includes Smyth_AM_coarse
        chem = sel.select_for_changed_files(self.manifest, ["Source/chem.f90"])
        self.assertIn("Smyth_Slot_Burner/Smyth_AM_coarse.fds", {c["id"] for c in chem["cases"]})

        # RadCal wide-band -> includes BRE25_Test_1_1mm
        rcal = sel.select_for_changed_files(self.manifest, ["Source/rcal.f90"])
        self.assertIn("UMD_Burning_Rate_Emulator/BRE25_Test_1_1mm.fds", {c["id"] for c in rcal["cases"]})

        # Wildland vegetation -> only wildland cases
        vege = sel.select_for_changed_files(self.manifest, ["Source/vege.f90"])
        vege_ids = {c["id"] for c in vege["cases"]}
        self.assertEqual(
            vege_ids,
            {
                "CSIRO_Grassland_Fires/Case_C064_LS.fds",
                "CSIRO_Grassland_Fires/Case_F19_BFM_crude.fds",
                "USFS_Catchpole/EXMC23.fds",
                "NIST_Douglas_Firs/tree_2_m_14_pc.fds",
            },
        )

    def test_core_escalation_and_unknown_source_failsafe(self):
        core = sel.select_for_changed_files(self.manifest, ["Source/main.f90"])
        self.assertTrue(core["escalated"])
        self.assertEqual(len(core["cases"]), 30)

        unknown = sel.select_for_changed_files(self.manifest, ["Source/brand_new_solver.f90"])
        self.assertTrue(unknown["escalated"])
        self.assertEqual(len(unknown["cases"]), 30)

        incomplete = sel.select_for_changed_files(self.manifest, ["README.md"], complete=False)
        self.assertTrue(incomplete["escalated"])
        self.assertEqual(len(incomplete["cases"]), 30)

    def test_validation_dataset_edits(self):
        in_ci = sel.select_for_changed_files(self.manifest, ["Validation/PRISME/FDS_Input_Files/PRS_D1.fds"])
        self.assertEqual({c["dataset"] for c in in_ci["cases"]}, {"PRISME"})

        unmapped = sel.select_for_changed_files(
            self.manifest,
            ["Validation/Memorial_Tunnel/FDS_Input_Files/Test_606A.fds"],
        )
        self.assertEqual(unmapped["unmapped_validation_datasets"], ["Memorial_Tunnel"])

    def test_max_ranks_and_full_tables(self):
        capped = sel.select_by_tier(self.manifest, tier=2, max_ranks=36)
        self.assertIn("Shell_LNG_Fireballs/Exp_2.fds", capped["dropped_by_max_ranks"])
        self.assertTrue(all(c["mpi_ranks"] <= 36 for c in capped["cases"]))

        expanded = sel.select_by_tier(self.manifest, tier=1, full_tables=True)
        self.assertEqual(len(expanded["cases"]), 38)  # 30 Tier 1 + 8 Ranz_Marshall Table 2 companions


class TestCheckerAndRunner(unittest.TestCase):
    def test_run_health_and_csv_drift_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val_dir = root / "val"
            out_dir = root / "out"
            run_dir = val_dir / "CAROLFIRE" / "CI_Results"
            base_dir = out_dir / "CAROLFIRE"
            run_dir.mkdir(parents=True)
            base_dir.mkdir(parents=True)

            (run_dir / "CAROLFIRE_PT_17.out").write_text("STOP: FDS completed successfully\n", encoding="utf-8")
            (run_dir / "CAROLFIRE_PT_17_git.txt").write_text("FDS-6.10.0-12-gabcdef1\n", encoding="utf-8")
            (base_dir / "CAROLFIRE_PT_17_devc.csv").write_text("s,C\nTime,T_cable\n0,20.0\n100,200.0\n", encoding="utf-8")
            (run_dir / "CAROLFIRE_PT_17_devc.csv").write_text("s,C\nTime,T_cable\n0,20.0\n100,204.0\n", encoding="utf-8")

            cases = [{"id": "CAROLFIRE/CAROLFIRE_PT_17.fds", "dataset": "CAROLFIRE", "file": "CAROLFIRE_PT_17.fds"}]
            _, errs, warns = chk.check_run_health(cases, val_dir=val_dir)
            self.assertEqual(errs, [])
            self.assertEqual(warns, [])

            n_cmp, errs, warns = chk.check_csv_drift(cases, val_dir=val_dir, out_dir=out_dir)
            self.assertEqual(n_cmp, 1)
            self.assertEqual(errs, [])
            self.assertEqual(warns, [])

            # Inject a 15% drift -> must error
            (run_dir / "CAROLFIRE_PT_17_devc.csv").write_text("s,C\nTime,T_cable\n0,20.0\n100,230.0\n", encoding="utf-8")
            _, errs, _ = chk.check_csv_drift(cases, val_dir=val_dir, out_dir=out_dir)
            self.assertEqual(len(errs), 1)

    def test_baseline_comparison_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.csv"
            cur = root / "cur.csv"
            base.write_text(
                "Quantity,Number of Datasets,Number of Points,Sigma_Experiment,Sigma_Model,Bias\n"
                "HGL Depth,2,10,0.05,0.10,1.05\n"
                "Velocity,2,10,0.08,0.20,1.20\n",
                encoding="utf-8",
            )
            # HGL Depth worsens >10% (0.10 -> 0.12); Velocity improves >10% (0.20 -> 0.15)
            cur.write_text(
                "Quantity,Number of Datasets,Number of Points,Sigma_Experiment,Sigma_Model,Bias\n"
                "HGL Depth,2,10,0.05,0.12,1.05\n"
                "Velocity,2,10,0.08,0.15,1.20\n",
                encoding="utf-8",
            )
            errs, warns = chk.compare_against_ci_baseline(cur, base, threshold=Decimal("0.10"))
            self.assertEqual(len(errs), 1)
            self.assertIn("HGL Depth", errs[0])
            self.assertEqual(len(warns), 1)
            self.assertIn("Improvement", warns[0])

    def test_runner_shell_dry_run(self):
        res = subprocess.run(
            ["bash", str(RUNNER_SH), "--files", "Source/hvac.f90", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Dry-run complete: 4 case(s) ready.", res.stdout)
        self.assertIn("PRISME/CI_Results PRS_D4.fds", res.stdout)


if __name__ == "__main__":
    unittest.main()
