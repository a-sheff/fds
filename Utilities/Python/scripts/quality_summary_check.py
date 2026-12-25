import os
import re
import math
import pandas as pd

# Post-process quality_summary_check.out and emit a dataplot-ready CSV
# comparing extracted Pre-Run and End-of-Run Practitioner Quality Summary
# metrics against closed-form analytical targets.

datadir = '../../Verification/Miscellaneous/'
out_path = os.path.join(datadir, 'quality_summary_check.out')
parsed_csv = os.path.join(datadir, 'quality_summary_check_parsed.csv')

if not os.path.exists(out_path):
    raise FileNotFoundError(f'Missing FDS output file: {out_path}')

with open(out_path, 'r', encoding='utf-8', errors='replace') as fh:
    text = fh.read()

has_prerun = 'Practitioner Simulation Quality Summary (Pre-Run)' in text
has_endrun = 'Practitioner Simulation Quality Summary (End-of-Run)' in text
if not (has_prerun and has_endrun):
    raise RuntimeError('Practitioner Simulation Quality Summary blocks not found in .out')

m_qnom = re.search(r'Q_nom=\s*([0-9.E+-]+)\s*kW,\s*D\*=\s*([0-9.E+-]+)\s*m,\s*dx=\s*([0-9.E+-]+)\s*m,\s*D\*/dx=\s*([0-9.E+-]+)', text)
m_ar = re.search(r'Max Cell Aspect Ratio\s*:\s*([0-9.E+-]+)', text)
m_bal = re.search(r'MPI Load Balance \(max/avg cells\)\s*:\s*([0-9.E+-]+)', text)
m_cfl = re.search(r'Peak CFL Number\s*:\s*([0-9.E+-]+)', text)
m_e = re.search(r'Global Energy Closure\s*:.*rel residual=\s*([0-9.E+-]+)%', text)

if not (m_qnom and m_ar and m_bal and m_cfl and m_e):
    raise RuntimeError('Required Practitioner Simulation Quality Summary fields missing in .out')

q_nom_kw = float(m_qnom.group(1))
d_star = float(m_qnom.group(2))
dx_val = float(m_qnom.group(3))
dstar_dx = float(m_qnom.group(4))
max_ar = float(m_ar.group(1))
load_bal = float(m_bal.group(1))
peak_cfl = float(m_cfl.group(1))
energy_res_pct = float(m_e.group(1))

# Emit summary points along a clean index axis for dataplot tolerance verification
# Index 1: Q_nom / 100 (5.00), Index 2: D*/dx (~7.28), Index 3: Max AR (1.00), Index 4: Load Balance (1.00)
rows = [
    {'Metric_Idx': 1, 'Value': q_nom_kw / 100.0},
    {'Metric_Idx': 2, 'Value': dstar_dx},
    {'Metric_Idx': 3, 'Value': max_ar},
    {'Metric_Idx': 4, 'Value': load_bal},
]
df = pd.DataFrame(rows)
df.to_csv(parsed_csv, index=False, lineterminator='\n')

print(f'quality_summary_check: Q_nom={q_nom_kw:.2f} kW, D*={d_star:.4f} m, dx={dx_val:.4f} m, '
      f'D*/dx={dstar_dx:.2f}, AR={max_ar:.2f}, peak_CFL={peak_cfl:.3e}, E_res={energy_res_pct:.3f}%')
