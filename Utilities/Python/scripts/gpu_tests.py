"""Collect HRR and CPU timing checks for Verification/GPU_Tests cases."""

import os
import pandas as pd

CASES = [
    "test_gpu",
    "test_4mesh",
    "test_4mesh_RS4",
    "test_8mesh_NOFRPG",
    "test_8mesh_RS2",
    "test_16mesh_NOFRPG",
    "test_16mesh_RS4",
    "test_32mesh_NOFRPG",
    "test_32mesh_RS8",
]

BASE_DIR = "../../Verification/GPU_Tests/"


def main():
    rows = []
    for chid in CASES:
        hrr_path = os.path.join(BASE_DIR, f"{chid}_hrr.csv")
        cpu_path = os.path.join(BASE_DIR, f"{chid}_cpu.csv")
        if not os.path.isfile(hrr_path):
            print(f"Notice: Skipping {chid}; {hrr_path} not present.")
            continue

        hrr_df = pd.read_csv(hrr_path, skiprows=1)
        final_hrr = float(hrr_df["HRR"].iloc[-1])
        row = {"chid": chid, "final_hrr_kw": final_hrr}

        if os.path.isfile(cpu_path):
            cpu_df = pd.read_csv(cpu_path, skiprows=1, header=None)
            row["wall_time_s"] = float(cpu_df.iloc[-1, -1])

        rows.append(row)

    if rows:
        summary_df = pd.DataFrame(rows)
        summary_df.to_csv(os.path.join(BASE_DIR, "gpu_tests_summary.csv"), index=False)


if __name__ == "__main__":
    main()
