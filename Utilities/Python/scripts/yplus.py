
# Create comparison CSV using the output of Verification/Turbulence/yplus_N.fds
# Plotted and tolerance-gated by FDS_verification_dataplot_inputs.csv (Dataname: yplus)

import os
import numpy as np
import pandas as pd

outdir = '../../Verification/Turbulence/'

M_32 = pd.read_csv(os.path.join(outdir, 'yplus_32_devc.csv'), skiprows=2)
M_16 = pd.read_csv(os.path.join(outdir, 'yplus_16_devc.csv'), skiprows=2)
M_8  = pd.read_csv(os.path.join(outdir, 'yplus_8_devc.csv'),  skiprows=2)

yp = np.array([M_32.iloc[-1, 1], M_16.iloc[-1, 1], M_8.iloc[-1, 1]])

n = np.array([32, 16, 8])
y = 0.5 * (1.0 / n)
mu = 1.0
rho = 1.199
tau_w = 0.5
u_tau = np.sqrt(tau_w / rho)
d_nu = (mu / rho) / u_tau
yp_exact = y / d_nu

df_out = pd.DataFrame({'yp_exact': yp_exact, 'yp_fds': yp})
df_out.to_csv(os.path.join(outdir, 'yplus_comparison.csv'), index=False, float_format='%.8e', lineterminator='\n')
