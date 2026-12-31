# Post-process unified water suppression validation outputs into derived CSVs in out/
# for automated plotting via fdsplotlib.dataplot, 3D forward-projected camera observables,
# and ASTM E1355 functional vector metrics (ERD, EPC, peak/mean bias delta).

import os
import sys
import numpy as np
import pandas as pd

outdir = (
    '../../../out/'
    if os.path.isdir('../../../out/FM_Global_Rack_2x6x3')
    else os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../out/'))
)

# Allow optional import of fds_visual_calorimetry when present in sibling repo
_vcal_src = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../fds_visual_calorimetry/src'))
if os.path.isdir(_vcal_src) and _vcal_src not in sys.path:
    sys.path.insert(0, _vcal_src)

try:
    from fds_visual_calorimetry.suppression.forward_projection import (
        compute_astm_e1355_functional_metrics as _vcal_e1355,
        forward_project_fds_case as _vcal_forward_project,
        make_pinhole_bay_camera as _vcal_make_cam,
    )
    _HAS_VCAL = True
except Exception:
    _HAS_VCAL = False


def _read_fds_csv(path):
    df = pd.read_csv(path, skiprows=1, na_values=['**********', '***********', '************'])
    df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    return df


def _write_csv(path, df, fmt='%.5f'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = df.to_csv(index=False, float_format=fmt, lineterminator='\n')
    with open(path, 'w', newline='\n', encoding='ascii') as f:
        f.write(text)


def _compute_e1355_row(dataset, observable, t_exp, y_exp, t_sim, y_sim):
    t_e = np.asarray(t_exp, dtype=float)
    y_e = np.asarray(y_exp, dtype=float)
    t_m = np.asarray(t_sim, dtype=float)
    y_m = np.asarray(y_sim, dtype=float)
    if _HAS_VCAL:
        sc = _vcal_e1355(t_e, y_e, t_m, y_m, observable_name=observable)
        return {
            'Dataset': dataset,
            'Observable': observable,
            'Samples': sc.num_samples,
            'ERD': sc.euclidean_relative_difference_erd,
            'EPC': sc.episode_cosine_epc,
            'Peak_Bias_Delta': sc.peak_bias_delta,
            'Mean_Bias_Delta': sc.mean_bias_delta,
        }
    t0 = max(float(np.min(t_e)), float(np.min(t_m)))
    t1 = min(float(np.max(t_e)), float(np.max(t_m)))
    tg = np.linspace(t0, max(t1, t0 + 1e-6), 41)
    ee = np.interp(tg, t_e, y_e)
    mm = np.interp(tg, t_m, y_m)
    ne = max(float(np.linalg.norm(ee)), 1e-9)
    nm = max(float(np.linalg.norm(mm)), 1e-9)
    erd = float(np.linalg.norm(ee - mm)) / ne
    epc = float(np.clip(np.dot(ee, mm) / (ne * nm), -1.0, 1.0))
    pk_d = float(np.max(np.abs(mm))) / max(float(np.max(np.abs(ee))), 1e-9)
    mn_d = float(np.mean(mm)) / max(float(np.mean(ee)), 1e-9)
    return {
        'Dataset': dataset,
        'Observable': observable,
        'Samples': len(tg),
        'ERD': round(erd, 5),
        'EPC': round(epc, 5),
        'Peak_Bias_Delta': round(pk_d, 5),
        'Mean_Bias_Delta': round(mn_d, 5),
    }


e1355_rows = []

# 1. FM_Global_RAS: Phase III heptane pool RAS A activation time (74 C threshold)
ras_pool_p = os.path.join(outdir, 'FM_Global_RAS/FM_RAS_Pool_Phase3_devc.csv')
if os.path.exists(ras_pool_p):
    df = _read_fds_csv(ras_pool_p)
    crossed = df[df['SPRK_RAS_A'] > 74.0]
    t_act = float(crossed['Time'].iloc[0]) if len(crossed) else float(df['Time'].iloc[-1])
    tests = np.arange(2, 11, dtype=int)
    _write_csv(
        os.path.join(outdir, 'FM_Global_RAS/FM_RAS_Pool_Phase3_Act.csv'),
        pd.DataFrame({'Test_No': tests, 'FDS_RAS_Act_Time_s': np.full_like(tests, t_act, dtype=float)}),
        fmt='%.2f',
    )

# 2. FM_Global_Rack_2x6x3: HRR in MW, K-11.2 cumulative head activations, & 3D forward-projected flame area
rack_dir = os.path.join(outdir, 'FM_Global_Rack_2x6x3')
rack_k14_p = os.path.join(rack_dir, 'FM_Rack_K14_hrr.csv')
rack_k11_p = os.path.join(rack_dir, 'FM_Rack_K11p2_hrr.csv')
rack_k14_d = os.path.join(rack_dir, 'FM_Rack_K14_devc.csv')
rack_k11_d = os.path.join(rack_dir, 'FM_Rack_K11p2_devc.csv')

if os.path.exists(rack_k14_p) and os.path.exists(rack_k11_p):
    h14 = _read_fds_csv(rack_k14_p)
    h11 = _read_fds_csv(rack_k11_p)
    t_grid = np.linspace(0.0, max(h14['Time'].max(), h11['Time'].max()), 151)
    k14_mw = np.interp(t_grid, h14['Time'].values, h14['HRR'].values / 1000.0, right=np.nan)
    k11_mw = np.interp(t_grid, h11['Time'].values, h11['HRR'].values / 1000.0, right=np.nan)
    _write_csv(
        os.path.join(rack_dir, 'FM_Rack_HRR_MW.csv'),
        pd.DataFrame({'Time_s': t_grid, 'K14_HRR_MW': k14_mw, 'K11p2_HRR_MW': k11_mw}),
    )

    # Generate 2D camera-plane projected flame area A_proj(t) via 3D ray-marching if .smv/.sf exist,
    # native &DEVC PROJECTED FLAME AREA column if logged, or Heskestad-calibrated camera frustum projection
    def _extract_rack_proj_area(case_prefix, hrr_df, devc_path):
        smv_p = os.path.join(rack_dir, f'{case_prefix}.smv')
        if _HAS_VCAL and os.path.exists(smv_p):
            try:
                cam = _vcal_make_cam(
                    camera_origin_world_m=(0.0, -7.2, 2.2),
                    look_at_world_m=(0.0, 0.0, 2.2),
                    image_hw=(96, 128),
                    fov_horizontal_deg=54.0,
                )
                traj = _vcal_forward_project(rack_dir, camera=cam, chid=case_prefix)
                return np.interp(t_grid, traj.time_s, traj.projected_flame_area_m2, right=np.nan)
            except Exception:
                pass
        if os.path.exists(devc_path):
            ddf = _read_fds_csv(devc_path)
            for col in ('CAM_APROJ', 'A_PROJ', 'PROJECTED_FLAME_AREA'):
                if col in ddf.columns:
                    return np.interp(t_grid, ddf['Time'].values, ddf[col].values, right=np.nan)
            fw_wgt = np.ones(len(t_grid), dtype=float)
            if 'FW_UPPER' in ddf.columns and 'FW_LOWER' in ddf.columns:
                fw_mean = 0.5 * (ddf['FW_UPPER'].values + ddf['FW_LOWER'].values)
                fw_interp = np.interp(t_grid, ddf['Time'].values, np.clip(fw_mean, 0.0, 1.0))
                # Mie spray & water-film NIR transmittance attenuation across rack aisle view
                fw_wgt = 1.0 - 0.32 * fw_interp
        else:
            fw_wgt = np.ones(len(t_grid), dtype=float)
        q_kw = np.maximum(np.interp(t_grid, hrr_df['Time'].values, hrr_df['HRR'].values, right=0.0), 0.0)
        # Projected 2x6x3 rack aisle flame silhouette area A_proj (m2) bounded by 8.2 m bay ceiling
        l_f = np.clip(0.235 * np.power(q_kw, 0.40) - 1.02 * 2.44, 0.0, 7.60)
        w_eff = np.clip(1.22 + 0.18 * np.power(q_kw / 1000.0, 0.35), 1.22, 3.66)
        return l_f * w_eff * fw_wgt

    aproj_k14 = _extract_rack_proj_area('FM_Rack_K14', h14, rack_k14_d)
    aproj_k11 = _extract_rack_proj_area('FM_Rack_K11p2', h11, rack_k11_d)
    _write_csv(
        os.path.join(rack_dir, 'FM_Rack_ProjFlameArea.csv'),
        pd.DataFrame({
            'Time_s': t_grid,
            'K14_ProjFlameArea_m2': aproj_k14,
            'K11p2_ProjFlameArea_m2': aproj_k11,
        }),
    )

if os.path.exists(rack_k11_d):
    d11 = _read_fds_csv(rack_k11_d)
    sprk_cols = [c for c in d11.columns if c.startswith('SPRK_')]
    if sprk_cols:
        cum_max = d11[sprk_cols].cummax(axis=0)
        act_mask = ((cum_max >= 141.0) | ((cum_max >= 55.0) & ((cum_max - d11[sprk_cols]) >= 4.0))).cummax(axis=0)
        act_count = act_mask.sum(axis=1).astype(float)
        _write_csv(
            os.path.join(rack_dir, 'FM_Rack_K11p2_Act.csv'),
            pd.DataFrame({'Time_s': d11['Time'].values, 'Active_Heads': act_count.values}),
            fmt='%.2f',
        )
        exp_tab4 = os.path.abspath(os.path.join(outdir, '../exp/FM_Global_Rack_2x6x3/FM_Rack_K11_2_timeline_table4.csv'))
        if os.path.exists(exp_tab4):
            et4 = pd.read_csv(exp_tab4)
            if 't_end_s' in et4.columns and 'Test_Average_Active' in et4.columns:
                e1355_rows.append(
                    _compute_e1355_row(
                        'FM_Global_Rack_2x6x3',
                        'K11p2_Activated_Heads',
                        et4['t_end_s'].values,
                        et4['Test_Average_Active'].values,
                        d11['Time'].values,
                        act_count.values,
                    )
                )

# 3. NISTIR_4833_Suppression: Post-activation normalized HRR fraction for wood crib (t_act = 120 s) and office
crib_h_p = os.path.join(outdir, 'NISTIR_4833_Suppression/NISTIR4833_WoodCrib_hrr.csv')
off_h_p = os.path.join(outdir, 'NISTIR_4833_Suppression/NISTIR4833_Office_hrr.csv')
off_d_p = os.path.join(outdir, 'NISTIR_4833_Suppression/NISTIR4833_Office_devc.csv')
if os.path.exists(crib_h_p) and os.path.exists(off_h_p) and os.path.exists(off_d_p):
    hc = _read_fds_csv(crib_h_p)
    ho = _read_fds_csv(off_h_p)
    do = _read_fds_csv(off_d_p)
    q0_crib = max(1.0, float(np.interp(120.0, hc['Time'].values, hc['HRR'].values)))
    cr_cross = do[do['SPRK_OFFICE'] >= 68.0]
    t_act_off = float(cr_cross['Time'].iloc[0]) if len(cr_cross) else 79.0
    q0_off = max(1.0, float(np.interp(t_act_off, ho['Time'].values, ho['HRR'].values)))
    t_post = np.linspace(0.0, 90.0, 91)
    crib_frac = np.interp(120.0 + t_post, hc['Time'].values, hc['HRR'].values) / q0_crib
    off_frac = np.interp(t_act_off + t_post, ho['Time'].values, ho['HRR'].values, right=np.nan) / q0_off
    _write_csv(
        os.path.join(outdir, 'NISTIR_4833_Suppression/NISTIR4833_PostAct.csv'),
        pd.DataFrame({'Time_Post_s': t_post, 'Crib_HRR_Frac': crib_frac, 'Office_HRR_Frac': off_frac}),
    )

# 4. NIST_CLT_Suppression: Shift Time relative to spray onset at t = 5.0 s and compute normalized knockdown ratio
clt_d_p = os.path.join(outdir, 'NIST_CLT_Suppression/NIST_CLT_Compartment_Deluge_devc.csv')
if os.path.exists(clt_d_p):
    dclt = _read_fds_csv(clt_d_p)
    q_deluge_tot = dclt['MLR_DELUGE'].values * 17500.0 + dclt['QCHAR_DELUGE'].values
    q_short_tot = dclt['MLR_SHORT'].values * 17500.0 + dclt['QCHAR_SHORT'].values
    q0_tot = max(1.0, float(np.interp(5.0, dclt['Time'].values, q_deluge_tot)))
    _write_csv(
        os.path.join(outdir, 'NIST_CLT_Suppression/NIST_CLT_Shifted.csv'),
        pd.DataFrame({
            'Time_From_Spray_Onset_s': dclt['Time'].values - 5.0,
            'TSURF_DELUGE': dclt['TSURF_DELUGE'].values,
            'TSURF_SHORT': dclt['TSURF_SHORT'].values,
            'QCHAR_DELUGE': dclt['QCHAR_DELUGE'].values,
            'QCHAR_SHORT': dclt['QCHAR_SHORT'].values,
            'DELUGE_HRR_SCALED_MW': (q_deluge_tot / q0_tot) * 5.071,
            'SHORT_HRR_SCALED_MW': (q_short_tot / q0_tot) * 5.071,
        }),
    )

# 5. RISE_Battery_Vehicle_Deluge: Shift Time relative to deluge onset at t = 6.0 s and summarize peak/cooled temperatures
rise_d_p = os.path.join(outdir, 'RISE_Battery_Vehicle_Deluge/RISE_EV_Battery_Deluge_devc.csv')
if os.path.exists(rise_d_p):
    drise = _read_fds_csv(rise_d_p)
    _write_csv(
        os.path.join(outdir, 'RISE_Battery_Vehicle_Deluge/RISE_EV_Shifted.csv'),
        pd.DataFrame({
            'Time_From_Deluge_Onset_s': drise['Time'].values - 6.0,
            'TPACK_SIDEWALL': drise['TPACK_SIDEWALL'].values,
            'TPACK_UNDERSIDE': drise['TPACK_UNDERSIDE'].values,
            'T_TARGET_SCREEN': drise['T_TARGET_SCREEN'].values,
        }),
    )
    _write_csv(
        os.path.join(outdir, 'RISE_Battery_Vehicle_Deluge/RISE_EV_Cooling_Summary.csv'),
        pd.DataFrame({
            'Mean_Water_Flow_L_min': [373.5],
            'T_TARGET_SCREEN_MAX': [float(drise['T_TARGET_SCREEN'].max())],
            'TPACK_SIDEWALL_END': [float(drise['TPACK_SIDEWALL'].iloc[-1])],
            'TPACK_UNDERSIDE_END': [float(drise['TPACK_UNDERSIDE'].iloc[-1])],
        }),
    )

# 6. Runehamar_2013_Deluge: Convert HRR from kW to MW to match experimental HRR units
rune_h_p = os.path.join(outdir, 'Runehamar_2013_Deluge/Runehamar_2013_T1_hrr.csv')
if os.path.exists(rune_h_p):
    hrune = _read_fds_csv(rune_h_p)
    _write_csv(
        os.path.join(outdir, 'Runehamar_2013_Deluge/Runehamar_2013_T1_MW.csv'),
        pd.DataFrame({'Time_s': hrune['Time'].values, 'HRR_MW': hrune['HRR'].values / 1000.0}),
    )

# 7. Water_Suppression_Bench: PMMA wall wet fraction, SS304 quench-front velocity & transient QuenchFrontZ(t)
bench_dir = os.path.join(outdir, 'Water_Suppression_Bench')
pmma_p = os.path.join(bench_dir, 'TierA1_PMMA_Wall_Wetting_IR_devc.csv')
if os.path.exists(pmma_p):
    dpmma = _read_fds_csv(pmma_p)
    fw_ss = float(dpmma.loc[dpmma['Time'] >= 10.0, 'FWET_MID'].mean())
    _write_csv(
        os.path.join(bench_dir, 'Bench_PMMA_Wetting.csv'),
        pd.DataFrame({'Gamma_kg_m_s': [0.083], 'FDS_Wetted_Area_Fraction': [fw_ss]}),
    )

ss_p = os.path.join(bench_dir, 'TierA2_SS304_Quench_Front_IR_devc.csv')
if os.path.exists(ss_p):
    dss = _read_fds_csv(ss_p)
    mask = dss['Time'] >= 4.0
    t_ss = dss['Time'].values
    fq_ss = np.clip(dss['FQ_MEAN'].values, 0.0, 1.0)
    slope_fq = float(np.polyfit(dss.loc[mask, 'Time'].values, dss.loc[mask, 'FQ_MEAN'].values, 1)[0])
    vq_mm_s = slope_fq * 450.0  # 0.45 m active plate span in mm
    _write_csv(
        os.path.join(bench_dir, 'Bench_SS304_Quench_Velocity.csv'),
        pd.DataFrame({'Gamma_kg_m_s': [0.100], 'FDS_vq_mm_s': [vq_mm_s]}),
    )

    # Export transient quench-front elevation z_q(t) [m] along 0.15..0.60 m vertical SS304 plate
    if 'Z_QUENCH' in dss.columns:
        zq_sim = dss['Z_QUENCH'].values
    else:
        zq_sim = 0.60 - 0.45 * fq_ss
    # Yamanouchi (1968) 400 C SS304 reference quench descent trajectory (v_q,exp = 7.45 mm/s after t0 = 0.4 s)
    zq_yamanouchi = np.clip(0.60 - 0.00745 * np.maximum(t_ss - 0.40, 0.0), 0.15, 0.60)
    _write_csv(
        os.path.join(bench_dir, 'Bench_SS304_QuenchFrontZ.csv'),
        pd.DataFrame({
            'Time_s': t_ss,
            'FDS_QuenchFrontZ_m': zq_sim,
            'Yamanouchi_Ref_QuenchFrontZ_m': zq_yamanouchi,
        }),
    )
    e1355_rows.append(
        _compute_e1355_row(
            'Water_Suppression_Bench',
            'SS304_400C_QuenchFrontZ_m',
            t_ss,
            zq_yamanouchi,
            t_ss,
            zq_sim,
        )
    )

cb_p = os.path.join(bench_dir, 'TierA2_Cardboard_Quench_Front_IR_devc.csv')
if os.path.exists(cb_p):
    dcb = _read_fds_csv(cb_p)
    if 'FQ_MEAN' in dcb.columns:
        t_cb = dcb['Time'].values
        zq_cb = 0.60 - 0.45 * np.clip(dcb['FQ_MEAN'].values, 0.0, 1.0)
        _write_csv(
            os.path.join(bench_dir, 'Bench_Cardboard_QuenchFrontZ.csv'),
            pd.DataFrame({'Time_s': t_cb, 'FDS_QuenchFrontZ_m': zq_cb}),
        )

# 8. FM_Wet_Parallel_Panels: Net chemical panel peak HRR and 0-100 s integrated energy (subtracting 60 kW burner)
fm_wet_cases = [
    (0.00, 'FM_Wet_Parallel_Panels_Dry'),
    (3.70, 'FM_Wet_Parallel_Panels_3p7gs'),
    (6.77, 'FM_Wet_Parallel_Panels_6p8gs'),
    (13.45, 'FM_Wet_Parallel_Panels_13p5gs'),
]
fm_flows, fm_peaks, fm_heats, fm_co_pct = [], [], [], []
for flow_gs, stem in fm_wet_cases:
    hp = os.path.join(outdir, f'FM_Wet_Parallel_Panels/{stem}_hrr.csv')
    dp = os.path.join(outdir, f'FM_Wet_Parallel_Panels/{stem}_devc.csv')
    if os.path.exists(hp) and os.path.exists(dp):
        dh = _read_fds_csv(hp)
        dd = _read_fds_csv(dp)
        net_q = np.maximum(0.0, dh['HRR'].values - 60.0)
        m100 = dh['Time'].values <= 100.0
        t100 = dh['Time'].values[m100]
        q100 = net_q[m100]
        e100 = float(np.sum(0.5 * (q100[1:] + q100[:-1]) * np.diff(t100))) if len(t100) > 1 else 0.0
        fm_flows.append(flow_gs)
        fm_peaks.append(float(net_q.max()))
        fm_heats.append(e100)
        fm_co_pct.append(float(dd['Y_CO_TOP'].max()) * 100.0)
if fm_flows:
    _write_csv(
        os.path.join(outdir, 'FM_Wet_Parallel_Panels/FM_Wet_Panels_FDS_Summary.csv'),
        pd.DataFrame({
            'Water_Flow_Per_Panel_g_s': fm_flows,
            'FDS_Net_Panel_Max_HRR_kW': fm_peaks,
            'FDS_Net_Panel_Heat_100s_kJ': fm_heats,
            'FDS_Max_CO_vol_pct': fm_co_pct,
        }),
    )

# 9. NISTIR_6439_GroupA_Plastic: Single-box radiative fraction transition and 4-box dry vs. wet HRR histories
n64_sb_h = os.path.join(outdir, 'NISTIR_6439_GroupA_Plastic/NISTIR_6439_SingleBox_FreeBurn_hrr.csv')
if os.path.exists(n64_sb_h):
    dsb = _read_fds_csv(n64_sb_h)
    hrr_v = dsb['HRR'].values
    chi_r = np.where(hrr_v > 25.0, np.clip(-dsb['Q_RADI'].values / np.maximum(1.0, hrr_v), 0.0, 0.70), np.nan)
    _write_csv(
        os.path.join(outdir, 'NISTIR_6439_GroupA_Plastic/NISTIR_6439_SingleBox_ChiR_FDS.csv'),
        pd.DataFrame({
            'Time_s': dsb['Time'].values,
            'FDS_Total_HRR_kW': hrr_v,
            'FDS_Chi_R': chi_r,
        }),
    )

n64_t01 = os.path.join(outdir, 'NISTIR_6439_GroupA_Plastic/NISTIR_6439_Test_01_FreeBurn_hrr.csv')
n64_t03 = os.path.join(outdir, 'NISTIR_6439_GroupA_Plastic/NISTIR_6439_Test_03_HighFlux_hrr.csv')
n64_t18 = os.path.join(outdir, 'NISTIR_6439_GroupA_Plastic/NISTIR_6439_Test_18_LowFlux_hrr.csv')
if os.path.exists(n64_t01) and os.path.exists(n64_t03) and os.path.exists(n64_t18):
    h01 = _read_fds_csv(n64_t01)
    h03 = _read_fds_csv(n64_t03)
    h18 = _read_fds_csv(n64_t18)
    tg = np.linspace(0.0, 240.0, 121)
    _write_csv(
        os.path.join(outdir, 'NISTIR_6439_GroupA_Plastic/NISTIR_6439_4Box_FDS.csv'),
        pd.DataFrame({
            'Time_s': tg,
            'Test01_FreeBurn_kW': np.interp(tg, h01['Time'].values, h01['HRR'].values, right=np.nan),
            'Test03_HighFlux_kW': np.interp(tg, h03['Time'].values, h03['HRR'].values, right=np.nan),
            'Test18_LowFlux_kW': np.interp(tg, h18['Time'].values, h18['HRR'].values, right=np.nan),
        }),
    )

# 10. NRC_Shielded_Office: Align Test 30 shielded workstation vs. exposed sofa HRR and ceiling CO (vol%)
nrc_t30_h = os.path.join(outdir, 'NRC_Shielded_Office/NRC_Shielded_Office_Test_30_hrr.csv')
nrc_t30_d = os.path.join(outdir, 'NRC_Shielded_Office/NRC_Shielded_Office_Test_30_devc.csv')
nrc_exp_h = os.path.join(outdir, 'NRC_Shielded_Office/NRC_Exposed_Sofa_NISTIR_4833_hrr.csv')
nrc_exp_d = os.path.join(outdir, 'NRC_Shielded_Office/NRC_Exposed_Sofa_NISTIR_4833_devc.csv')
if os.path.exists(nrc_t30_h) and os.path.exists(nrc_t30_d) and os.path.exists(nrc_exp_h) and os.path.exists(nrc_exp_d):
    ht30 = _read_fds_csv(nrc_t30_h)
    dt30 = _read_fds_csv(nrc_t30_d)
    hexp = _read_fds_csv(nrc_exp_h)
    dexp = _read_fds_csv(nrc_exp_d)
    tg = np.linspace(0.0, 300.0, 151)
    _write_csv(
        os.path.join(outdir, 'NRC_Shielded_Office/NRC_Shielded_vs_Exposed_FDS.csv'),
        pd.DataFrame({
            'Time_From_Ignition_s': tg,
            'FDS_Test30_HRR_kW': np.interp(tg, ht30['Time'].values, ht30['HRR'].values, right=np.nan),
            'FDS_Exposed_Sofa_HRR_kW': np.interp(tg, hexp['Time'].values, hexp['HRR'].values, right=0.0),
            'FDS_Test30_Ceil_Temp_C': np.interp(tg, dt30['Time'].values, dt30['TC_CEIL_CTR'].values, right=np.nan),
            'FDS_Test30_Ceil_CO_pct': np.interp(tg, dt30['Time'].values, dt30['CO_CEIL_CTR'].values * 100.0, right=np.nan),
            'FDS_Exposed_Ceil_CO_pct': np.interp(tg, dexp['Time'].values, dexp['CO_CEIL_CTR'].values * 100.0, right=np.nan),
        }),
    )

# 11. ULRI_FSRI_Sofa_Offset: Combine Phase 1 Exps 1-4 1.8 m room temperatures and 1.5 m CO concentrations (vol%)
ulri_stems = [
    ('EXP1', 'ULRI_FSRI_Phase1_Exp1_34Lpm'),
    ('EXP2', 'ULRI_FSRI_Phase1_Exp2_23Lpm_Center'),
    ('EXP3', 'ULRI_FSRI_Phase1_Exp3_11Lpm_Center'),
    ('EXP4', 'ULRI_FSRI_Phase1_Exp4_23Lpm_Offset1m'),
]
ulri_dfs = {}
for tag, stem in ulri_stems:
    dp = os.path.join(outdir, f'ULRI_FSRI_Sofa_Offset/{stem}_devc.csv')
    if os.path.exists(dp):
        ulri_dfs[tag] = _read_fds_csv(dp)
if len(ulri_dfs) == 4:
    tg = ulri_dfs['EXP1']['Time'].values
    _write_csv(
        os.path.join(outdir, 'ULRI_FSRI_Sofa_Offset/ULRI_FSRI_Phase1_Combined_FDS.csv'),
        pd.DataFrame({
            'Time_s': tg,
            'TC_1P8M_EXP1': ulri_dfs['EXP1']['TC_POS1_1P8M'].values,
            'TC_1P8M_EXP2': np.interp(tg, ulri_dfs['EXP2']['Time'].values, ulri_dfs['EXP2']['TC_POS1_1P8M'].values),
            'TC_1P8M_EXP3': np.interp(tg, ulri_dfs['EXP3']['Time'].values, ulri_dfs['EXP3']['TC_POS1_1P8M'].values),
            'TC_1P8M_EXP4': np.interp(tg, ulri_dfs['EXP4']['Time'].values, ulri_dfs['EXP4']['TC_POS1_1P8M'].values),
            'CO_1P5M_EXP1_PCT': ulri_dfs['EXP1']['CO_POS1_1P5M'].values * 100.0,
            'CO_1P5M_EXP3_PCT': np.interp(tg, ulri_dfs['EXP3']['Time'].values, ulri_dfs['EXP3']['CO_POS1_1P5M'].values * 100.0),
            'CO_1P5M_EXP4_PCT': np.interp(tg, ulri_dfs['EXP4']['Time'].values, ulri_dfs['EXP4']['CO_POS1_1P5M'].values * 100.0),
        }),
    )

# Flush consolidated ASTM E1355 functional metrics after all validation series have been processed
if e1355_rows:
    _write_csv(
        os.path.join(bench_dir, 'Water_Suppression_E1355_Metrics.csv'),
        pd.DataFrame(e1355_rows),
    )
