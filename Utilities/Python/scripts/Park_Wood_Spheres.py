#!/usr/bin/env python3
"""
Compute normalized residual solid mass fraction Y_mass = 1 - M_lost_kg / m_0
for the Park, Atreya & Baum (2010) 25.4 mm maple wood sphere experiments.
"""

import csv
import math
import os

R_SPHERE = 0.0127
RHO_WOOD = 630.0
M0_KG = (4.0 / 3.0) * math.pi * (R_SPHERE ** 3) * RHO_WOOD

OUT_DIR = '../../../out/Park_Wood_Spheres'
CASES = ['Park_Sphere_688K', 'Park_Sphere_783K', 'Park_Sphere_879K']

for case in CASES:
    in_path = os.path.join(OUT_DIR, f'{case}_devc.csv')
    out_path = os.path.join(OUT_DIR, f'{case}_mass.csv')
    if not os.path.exists(in_path):
        continue
    rows_out = []
    with open(in_path, 'r', newline='') as f:
        reader = csv.reader(f)
        _units = next(reader)
        header = [h.strip() for h in next(reader)]
        i_t = header.index('Time')
        i_m = header.index('M_lost_kg')
        for row in reader:
            if not row or len(row) <= max(i_t, i_m):
                continue
            t_val = float(row[i_t])
            m_lost = float(row[i_m])
            y_mass = 1.0 - m_lost / M0_KG
            rows_out.append((f'{t_val:.6f}', f'{y_mass:.6f}'))
    with open(out_path, 'w', newline='\n') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['Time', 'Y_mass'])
        writer.writerows(rows_out)
