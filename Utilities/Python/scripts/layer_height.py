import os
import numpy as np

validation_dir = '../../Validation/'
output_base_dir = '../../../out/'

list_dir = os.listdir(validation_dir)
output_dir = []
input_file = []
k = 0

for name in list_dir:
    output_directory = os.path.join(output_base_dir, name)
    if os.path.exists(output_directory) and os.path.isdir(output_directory):
        list_files = [f for f in os.listdir(output_directory) if f.endswith('HGL.input')]
        if list_files:
            for file_name in list_files:
                if not file_name.startswith('.'):  # ignore hidden files
                    k += 1
                    output_dir.append(os.path.join(output_base_dir, name) + '/')
                    input_file.append(file_name)

# Uncomment the following line to just list the files for testing purposes
# exit()

for idx in range(len(input_file)):  # input_file loop
    input_path = os.path.join(output_dir[idx], input_file[idx])
    with open(input_path, 'r') as fid:
        # Read number of trees
        ntrees = int(fid.readline())

        # Read number of TCs in the tree
        ntc = int(fid.readline())
        ztc = np.zeros(ntc)
        icol = np.zeros((ntc, ntrees), dtype=int)
        for n in range(ntc):
            line = fid.readline()
            S = line.strip().split()
            ztc[n] = float(S[0])
            for nn in range(ntrees):
                icol[n, nn] = int(S[nn + 1]) - 1

        # Read weight of each tree
        line = fid.readline()
        S = line.strip().split()
        wgt = np.array([float(s) for s in S[:ntrees]])

        # Read data file name
        infile = fid.readline().strip()

        # Read number of columns in data file
        nc = int(fid.readline())

        # Read row number where data starts
        nr = int(fid.readline())

        # Read ceiling height
        z_h = float(fid.readline())

        # Read starting time
        t_start = float(fid.readline())

        # Read name of output file
        outfile = fid.readline().strip()

    # Read data from file (no hard-coded 20,000-row or 500-column limit)
    data_path = os.path.join(output_dir[idx], infile)
    M = np.atleast_2d(np.loadtxt(data_path, delimiter=',', skiprows=nr - 1))
    t = M[:, 0]
    d = M[:, 1:nc]

    mask_t = t >= t_start
    t_sel = t[mask_t]
    d_sel = d[mask_t]

    z_hi = np.empty(ntc, dtype=float)
    z_hi[:-1] = 0.5 * (ztc[:-1] + ztc[1:])
    z_hi[-1] = z_h
    z_lo = np.empty(ntc, dtype=float)
    z_lo[0] = 0.0
    z_lo[1:] = z_hi[:-1]
    dz = z_hi - z_lo

    # Weighted Kelvin temperature profile shape (n_times, ntc)
    tmp = np.zeros((len(t_sel), ntc), dtype=float)
    for nn in range(ntrees):
        tmp += (273.15 + d_sel[:, icol[:, nn] - 1]) * wgt[nn]

    i1 = np.sum(tmp * dz[None, :], axis=1)
    i2 = np.sum((1.0 / np.maximum(tmp, 1.0)) * dz[None, :], axis=1)
    tmpl = tmp[:, 0]
    zint = tmpl * (i1 * i2 - z_h**2) / (1.0e-5 + i1 + i2 * tmpl**2 - 2.0 * tmpl * z_h)
    zint = np.clip(zint, 0.0, z_h - 1.0e-6)

    # Vectorized upper-layer integral over [max(z_lo, zint), z_hi]
    overlap = np.maximum(0.0, z_hi[None, :] - np.maximum(z_lo[None, :], zint[:, None]))
    i1_up = np.sum(tmp * overlap, axis=1)
    tmph = np.maximum(tmpl, i1_up / np.maximum(z_h - zint, 1.0e-6))

    fout_path = os.path.join(output_dir[idx], outfile)
    with open(fout_path, 'w', newline='\n') as fout:
        fout.write('Time, Height, T_lower, T_upper\n')
        for ti, zi, tl, th in zip(t_sel, zint, tmpl - 273.15, tmph - 273.15):
            fout.write(f'{ti}, {zi}, {tl}, {th}\n')

