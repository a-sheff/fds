#!/usr/bin/env python3
"""Pre-dataplot reduction for general-storage subgrid corner ignition quartet."""

import os
import pandas as pd

VERIF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../Verification'))
HT_DIR = os.path.join(VERIF_DIR, 'Heat_Transfer')


def first_ign_time(df, col, threshold=10.0):
    hits = df.loc[df[col] >= threshold, 'Time']
    if len(hits) > 0:
        return float(hits.iloc[0])
    return float(df['Time'].iloc[-1])


def main():
    grids = [
        (10, 'corner_ign_dx010mm'),
        (25, 'corner_ign_dx025mm'),
        (50, 'corner_ign_dx050mm'),
        (100, 'corner_ign_dx100mm'),
    ]
    rows = []
    t_ref = None
    for dx_mm, stem in grids:
        path = os.path.join(HT_DIR, f'{stem}_devc.csv')
        if not os.path.exists(path):
            return
        df = pd.read_csv(path, skiprows=1)
        df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
        t_c = first_ign_time(df, 'Q_CORNER_X')
        t_f = first_ign_time(df, 'Q_FLAT_X')
        if t_ref is None:
            t_ref = t_c
        rows.append({
            'dx_mm': float(dx_mm),
            'T_ign_ref': t_ref,
            'T_ign_corner': t_c,
            'T_ign_flat': t_f,
        })
    out_path = os.path.join(HT_DIR, 'corner_ign_convergence.csv')
    pd.DataFrame(rows).to_csv(out_path, index=False, float_format='%.3f', lineterminator='\n')


if __name__ == '__main__':
    main()
