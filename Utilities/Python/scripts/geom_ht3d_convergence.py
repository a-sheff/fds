#!/usr/bin/env python3
"""
Post-process and plot 3-D tetrahedral GEOM HT3D FEA P1 spatial convergence
on a uniformly heated cube against the exact 3-D Fourier series solution.
Writes reduced summary CSV for dataplot tolerance gating and plots log-log O(h^2) convergence.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import fdsplotlib

datadir = '../../Verification/Heat_Transfer/'
pltdir = '../../Manuals/FDS_Verification_Guide/SCRIPT_FIGURES/'

# Exact 3-D steady-state Poisson solution at cube center (L/2, L/2, L/2):
# -k * nabla^2 T = Q on [0, L]^3, T = T0 on boundary
L_box = 0.2
Q_vol = 100.0e3  # 100 kW/m^3 = 1e5 W/m^3
k_val = 1.0
T0 = 20.0
series_sum = 0.0
for m in range(1, 60, 2):
    sm = (-1) ** ((m - 1) // 2)
    for n in range(1, 60, 2):
        sn = (-1) ** ((n - 1) // 2)
        for p in range(1, 60, 2):
            sp = (-1) ** ((p - 1) // 2)
            series_sum += (sm * sn * sp) / (m * n * p * (m * m + n * n + p * p))
T_exact = T0 + (Q_vol / k_val) * (64.0 / (np.pi ** 5)) * (L_box ** 2) * series_sum

cases = [
    ('geom_ht3d_box_conv_1', 0.05),
    ('geom_ht3d_box_conv_2', 0.025),
    ('geom_ht3d_box_conv_3', 0.0125),
]

h_list = []
T_fds_list = []
err_list = []
for chid, h_val in cases:
    df = pd.read_csv(os.path.join(datadir, f'{chid}_devc.csv'), skiprows=1)
    T_num = float(df['T_center'].iloc[-1])
    h_list.append(h_val)
    T_fds_list.append(T_num)
    err_list.append(abs(T_num - T_exact))

h_arr = np.array(h_list)
err_arr = np.array(err_list)
p_obs = np.log2(err_arr[1] / err_arr[2])
# Grid Convergence Index (Roache, Fs=1.25, r=2)
gci_fine = 1.25 * abs(T_fds_list[2] - T_fds_list[1]) / (T_exact * (2.0 ** p_obs - 1.0))

# Write reduced summary CSV for FDS_verification_dataplot_inputs.csv (ordered coarse -> fine so Metric=end evaluates finest mesh)
summary_df = pd.DataFrame({
    'N_per_L': np.array([L_box / h for h in h_arr]),
    'h': h_arr,
    'T_exact': np.full_like(h_arr, T_exact),
    'T_fds': np.array(T_fds_list),
    'Abs_Diff': err_arr,
    'Rel_Diff': err_arr / T_exact,
    'Order_p': np.array([np.log2(err_arr[0] / err_arr[1]), p_obs, p_obs]),
    'GCI_fine': np.full_like(h_arr, gci_fine),
})
summary_df.to_csv(os.path.join(datadir, 'geom_ht3d_box_conv_summary.csv'), index=False)

version_string = fdsplotlib.get_version_string(os.path.join(datadir, 'geom_ht3d_box_conv_3_git.txt'))
ref_h = np.array([0.01, 0.06])
ref_o2 = err_arr[2] * (ref_h / h_arr[2]) ** 2

fig = fdsplotlib.plot_to_fig(
    x_data=h_arr,
    y_data=err_arr,
    marker_style='ko-',
    data_label=f'FDS P1 FEA ($p={p_obs:.2f}$)',
    x_min=0.008, x_max=0.08, y_min=1.0, y_max=60.0,
    plot_type='loglog',
    revision_label=version_string,
    plot_title='3-D Tetrahedral FEA Spatial Convergence (Cube)',
    x_label='Element Size $h$ (m)',
    y_label=r'$|T_{\mathrm{FDS}} - T_{\mathrm{exact}}|$ ($^\circ$C)',
    legend_location='lower right',
)
fdsplotlib.plot_to_fig(
    x_data=ref_h,
    y_data=ref_o2,
    marker_style='r--',
    data_label=r'$O(h^2)$',
    figure_handle=fig,
)
os.makedirs(pltdir, exist_ok=True)
fig.savefig(os.path.join(pltdir, 'geom_ht3d_box_conv_order.pdf'), format='pdf')
plt.close(fig)
