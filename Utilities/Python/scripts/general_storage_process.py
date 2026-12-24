# Post-process general-storage multi-grid flame-spread validation outputs into
# unit-aligned derived CSVs in out/ for automated plotting via fdsplotlib.dataplot.

import os
import numpy as np
import pandas as pd

outdir = (
    '../../../out/'
    if os.path.isdir('../../../out/FM_Global_Rack_2x6x3')
    else os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../out/'))
)


def _read_fds_hrr(path):
    df = pd.read_csv(path, skiprows=1, na_values=['**********', '***********', '************'])
    df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    return df


def _find_hrr(series_dir, stem):
    for suffix in ('_hrr.csv', '_cat_hrr.csv'):
        cand = os.path.join(series_dir, stem + suffix)
        if os.path.exists(cand):
            return cand
    return None


def _total_hrr(df):
    hrr = df['HRR'].values.astype(float)
    if 'HRR_OX' in df.columns:
        hrr = hrr + df['HRR_OX'].values.astype(float)
    return hrr


def _write_csv(path, df, fmt='%.4f'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = df.to_csv(index=False, float_format=fmt, lineterminator='\n')
    with open(path, 'w', newline='\n', encoding='ascii') as f:
        f.write(text)


# 1. FM_Global_Rack_2x6x3: 2x4x3 free-burn multi-grid HRR converted from kW to MW
fm_dir = os.path.join(outdir, 'FM_Global_Rack_2x6x3')
fm_paths = {
    'FDS_dx20cm_MW': _find_hrr(fm_dir, 'FM_Rack_2x4x3_FreeBurn_dx20cm'),
    'FDS_dx10cm_MW': _find_hrr(fm_dir, 'FM_Rack_2x4x3_FreeBurn_dx10cm'),
    'FDS_dx05cm_MW': _find_hrr(fm_dir, 'FM_Rack_2x4x3_FreeBurn_dx05cm'),
}
if any(fm_paths.values()):
    tg = np.linspace(0.0, 160.0, 161)
    data = {'Time_s': tg}
    for col, path in fm_paths.items():
        if path:
            df = _read_fds_hrr(path)
            data[col] = np.interp(tg, df['Time'].values, _total_hrr(df) / 1000.0, right=np.nan)
        else:
            data[col] = np.full_like(tg, np.nan)
    _write_csv(os.path.join(fm_dir, 'FM_Rack_2x4x3_FreeBurn_MultiGrid_MW.csv'), pd.DataFrame(data))

# 2. NISTIR_6439_GroupA_Plastic: Test 1 free-burn 4-grid convergence (15, 7.5, 5, 2.5 cm)
n64_dir = os.path.join(outdir, 'NISTIR_6439_GroupA_Plastic')
n64_paths = {
    'FDS_dx15cm_kW': _find_hrr(n64_dir, 'NISTIR_6439_Test_01_FreeBurn_dx15cm'),
    'FDS_dx7p5cm_kW': _find_hrr(n64_dir, 'NISTIR_6439_Test_01_FreeBurn_dx7p5cm'),
    'FDS_dx5cm_kW': _find_hrr(n64_dir, 'NISTIR_6439_Test_01_FreeBurn'),
    'FDS_dx2p5cm_kW': _find_hrr(n64_dir, 'NISTIR_6439_Test_01_FreeBurn_dx2p5cm'),
}
if any(n64_paths.values()):
    tg = np.linspace(0.0, 220.0, 111)
    data = {'Time_s': tg}
    for col, path in n64_paths.items():
        if path:
            df = _read_fds_hrr(path)
            data[col] = np.interp(tg, df['Time'].values, _total_hrr(df), right=np.nan)
        else:
            data[col] = np.full_like(tg, np.nan)
    _write_csv(os.path.join(n64_dir, 'NISTIR_6439_Test01_MultiGrid_kW.csv'), pd.DataFrame(data))

# 3. NRC_Shielded_Office: Solid-shelf 4/8/12-box peak summary & 8-box 3-grid convergence
nrc_dir = os.path.join(outdir, 'NRC_Shielded_Office')
shelf_counts, shelf_peaks = [], []
for nbox, stem in ((4, 'NRC_Shelf_4Box'), (8, 'NRC_Shelf_8Box'), (12, 'NRC_Shelf_12Box')):
    path = _find_hrr(nrc_dir, stem)
    if path:
        df = _read_fds_hrr(path)
        shelf_counts.append(float(nbox))
        shelf_peaks.append(float(np.max(_total_hrr(df))))
if shelf_counts:
    _write_csv(
        os.path.join(nrc_dir, 'NRC_Shelf_Boxes_FDS_Summary.csv'),
        pd.DataFrame({'Num_Boxes': shelf_counts, 'FDS_Peak_HRR_kW': shelf_peaks}),
        fmt='%.2f',
    )

nrc_grid_paths = {
    'FDS_dx10cm_kW': _find_hrr(nrc_dir, 'NRC_Shelf_8Box_dx10cm'),
    'FDS_dx5cm_kW': _find_hrr(nrc_dir, 'NRC_Shelf_8Box'),
    'FDS_dx2p5cm_kW': _find_hrr(nrc_dir, 'NRC_Shelf_8Box_dx2p5cm'),
}
if any(nrc_grid_paths.values()):
    tg = np.linspace(0.0, 240.0, 121)
    data = {'Time_s': tg}
    for col, path in nrc_grid_paths.items():
        if path:
            df = _read_fds_hrr(path)
            data[col] = np.interp(tg, df['Time'].values, _total_hrr(df), right=np.nan)
        else:
            data[col] = np.full_like(tg, np.nan)
    _write_csv(os.path.join(nrc_dir, 'NRC_Shelf_8Box_MultiGrid_kW.csv'), pd.DataFrame(data))

# 4. NIST_NRC_Transient_Combustibles: Solid-piled CUP 2x2x2 & Pallet 1x1x4 3-grid convergence
tc_dir = os.path.join(outdir, 'NIST_NRC_Transient_Combustibles')
cup_paths = {
    'FDS_dx18cm_kW': _find_hrr(tc_dir, 'cup_box_2x2x2_dx18cm'),
    'FDS_dx9cm_kW': _find_hrr(tc_dir, 'cup_box_2x2x2'),
    'FDS_dx4p5cm_kW': _find_hrr(tc_dir, 'cup_box_2x2x2_dx4p5cm'),
}
if any(cup_paths.values()):
    tg = np.linspace(0.0, 600.0, 121)
    data = {'Time_s': tg}
    for col, path in cup_paths.items():
        if path:
            df = _read_fds_hrr(path)
            data[col] = np.interp(tg, df['Time'].values, _total_hrr(df), right=np.nan)
        else:
            data[col] = np.full_like(tg, np.nan)
    _write_csv(os.path.join(tc_dir, 'CUP_2x2x2_MultiGrid_kW.csv'), pd.DataFrame(data))

pal_paths = {
    'FDS_dx12cm_kW': _find_hrr(tc_dir, 'pallet_1x1x4_dx12cm'),
    'FDS_dx6cm_kW': _find_hrr(tc_dir, 'pallet_1x1x4_sgs_dx6cm'),
    'FDS_dx3cm_kW': _find_hrr(tc_dir, 'pallet_1x1x4_dx3cm'),
}
if any(pal_paths.values()):
    tg = np.linspace(0.0, 720.0, 145)
    data = {'Time_s': tg}
    for col, path in pal_paths.items():
        if path:
            df = _read_fds_hrr(path)
            data[col] = np.interp(tg, df['Time'].values, _total_hrr(df), right=np.nan)
        else:
            data[col] = np.full_like(tg, np.nan)
    _write_csv(os.path.join(tc_dir, 'Pallet_1x1x4_MultiGrid_kW.csv'), pd.DataFrame(data))

# 5. SP_Wood_Cribs: Test 3 remote object-to-object gap jump 3-grid convergence (8, 4, 2 cm)
sp_dir = os.path.join(outdir, 'SP_Wood_Cribs')
sp_paths = {
    'FDS_dx8cm_kW': _find_hrr(sp_dir, 'SP_Test_3_sgs_dx8cm'),
    'FDS_dx4cm_kW': _find_hrr(sp_dir, 'SP_Test_3_sgs_dx4cm'),
    'FDS_dx2cm_kW': _find_hrr(sp_dir, 'SP_Test_3_sgs_dx2cm'),
}
if any(sp_paths.values()):
    tg = np.linspace(0.0, 600.0, 121)
    data = {'Time_s': tg}
    for col, path in sp_paths.items():
        if path:
            df = _read_fds_hrr(path)
            data[col] = np.interp(tg, df['Time'].values, _total_hrr(df), right=np.nan)
        else:
            data[col] = np.full_like(tg, np.nan)
    _write_csv(os.path.join(sp_dir, 'SP_Test3_MultiGrid_kW.csv'), pd.DataFrame(data))
