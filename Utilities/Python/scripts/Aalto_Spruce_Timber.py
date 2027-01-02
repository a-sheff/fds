#!/usr/bin/env python3
"""Pre-dataplot reduction for Aalto Spruce Timber Room Corner M12.

Subtracts the 100 kW propane corner burner output from the total modeled HRR so
the resulting curve matches the burner-subtracted experimental measurement CSV.
"""
from pathlib import Path
import pandas as pd

BURNER_HRR_KW = 100.0


def main():
    out_dir = Path("../../../out/Aalto_Spruce_Timber")
    src = out_dir / "Aalto_Spruce_Roomcorner_M12_hrr.csv"
    dst = out_dir / "Aalto_Spruce_Roomcorner_M12_timber_hrr.csv"
    if not src.exists():
        return
    df = pd.read_csv(src, skiprows=1)
    hrr_timber = (df["HRR"].astype(float) - BURNER_HRR_KW).clip(lower=0.0)
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("s,kW\n")
        fh.write("Time,HRR\n")
        for t_val, q_val in zip(df["Time"].astype(float), hrr_timber):
            fh.write(f"{t_val:.6E},{q_val:.6E}\n")


if __name__ == "__main__":
    main()
