// Source/metal_ext_kernels.m
// Extended Apple Silicon Metal 4 GPU Physics Kernels for FDS:
//   1. RADI_KAPPA    : 5-band WSGG (Bordbar 2014) + Gray RadCal GET_KAPPA + KFST4 + reductions
//   2. TURB_EXT      : Fused MU_DNS + WALE / VREMAN + KRES, and 9-stage float4 VARDEN_DYNSMAG
//   3. HT3D & CFACE  : Per-line Crank-Nicolson (NWP<=128, RHO_C_S writeback) + CSR HT3D exchange
//   4. RAYTRACE      : Target-only QMC Roberts-R2 Backward 3D Amanatides-Woo DDA Ray-Tracing
//   5. RESIDENT_STEP : VELOCITY_PREDICTOR, VELOCITY_CORRECTOR, and KRES GPU kernels
//   6. CC_IBM flags  : Env-var feature toggles for clean A/B ablation & verification

#ifdef WITH_APPLE_SILICON

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_solver_shared.h"
#include <math.h>
#include <fenv.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 0. Feature Toggle Environment Helpers
// ============================================================================

static int env_bool_default(const char *name, int def_val) {
    const char *v = getenv(name);
    if (!v || v[0] == '\0') return def_val;
    return (atoi(v) != 0) ? 1 : 0;
}

int fds_apple_ext_flag(int feature_id) {
    if (fds_apple_get_mode() != FDS_BACKEND_METAL) return 0;
    switch (feature_id) {
        case 1: return env_bool_default("FDS_METAL_CC_IBM", 1);
        case 2: return env_bool_default("FDS_METAL_RADI_KAPPA", 1);
        case 3: return env_bool_default("FDS_METAL_TURB_EXT", 1);
        case 4: return env_bool_default("FDS_METAL_HT3D", 1);
        case 5: {
            const char *v = getenv("FDS_METAL_RAYTRACE");
            if (v && v[0] != '\0') return (atoi(v) != 0) ? 1 : 0;
            const char *nr = getenv("FDS_METAL_RAYTRACE_NRAYS");
            if (nr && atoi(nr) > 0) return 1;
            return 0;
        }
        case 6: return env_bool_default("FDS_METAL_RESIDENT_STEP", 0);
        default: return 0;
    }
}

int fds_apple_raytrace_nrays(void) {
    const char *v = getenv("FDS_METAL_RAYTRACE_NRAYS");
    int nr = (v && v[0] != '\0') ? atoi(v) : 512;
    if (nr < 32) nr = 32;
    if (nr > 16384) nr = 16384;
    return nr;
}

// ============================================================================
// 1. Metal 4 MSL Shader Library for Extended Physics Kernels
// ============================================================================

static const char *kExtPhysicsMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 1A. Bordbar et al. (2014) 5-Band WSGG Constants & Horner Evaluators\n"
"// ------------------------------------------------------------------------\n"
"constant float c_B1[4][5] = {\n"
"    {  8.425766e-1f, -1.442229e+0f,  1.286974e+0f, -5.202712e-1f,  7.581559e-2f },\n"
"    { -3.023864e-2f,  5.264245e-1f, -6.209696e-1f,  2.704755e-1f, -4.090690e-2f },\n"
"    {  1.070243e-1f, -1.989596e-1f,  3.101602e-1f, -1.737230e-1f,  3.081180e-2f },\n"
"    {  3.108972e-2f,  1.981489e-1f, -2.543676e-1f,  1.061331e-1f, -1.498231e-2f }\n"
"};\n"
"constant float c_B2[4][5] = {\n"
"    {  7.129509e-1f, -1.378353e+0f,  1.555028e+0f, -6.636291e-1f,  9.773674e-2f },\n"
"    {  1.589917e-1f,  5.635578e-2f,  2.666874e-1f, -2.040335e-1f,  3.742408e-2f },\n"
"    { -1.196373e-1f,  1.349665e+0f, -1.544797e+0f,  6.397595e-1f, -9.153650e-2f },\n"
"    {  3.078250e-1f, -6.003555e-1f,  4.441261e-1f, -1.468813e-1f,  1.824702e-2f }\n"
"};\n"
"constant float c_C[4][5][5] = {\n"
"    {\n"
"        {  0.7412956f, -0.5244441f,  0.5822860f, -0.2096994f,  0.0242031f },\n"
"        { -0.9412652f,  0.2799577f, -0.7672319f,  0.3204027f, -0.0391017f },\n"
"        {  0.8531866f,  0.0823075f,  0.5289430f, -0.2468463f,  0.0310940f },\n"
"        { -0.3342806f,  0.1474987f, -0.4160689f,  0.1697627f, -0.0204066f },\n"
"        {  0.0431436f, -0.0688622f,  0.1109773f, -0.0420861f,  0.0049188f }\n"
"    },\n"
"    {\n"
"        {  0.1552073f, -0.4862117f,  0.3668088f, -0.1055508f,  0.0105857f },\n"
"        {  0.6755648f,  1.4092710f, -1.3834490f,  0.4575210f, -0.0501976f },\n"
"        { -1.1253940f, -0.5913199f,  0.9085441f, -0.3334201f,  0.0384236f },\n"
"        {  0.6040543f, -0.0553385f, -0.1733014f,  0.0791608f, -0.0098934f },\n"
"        { -0.1105453f,  0.0464663f, -0.0016129f, -0.0035398f,  0.0006121f }\n"
"    },\n"
"    {\n"
"        {  0.2550242f,  0.3805403f, -0.4249709f,  0.1429446f, -0.0157408f },\n"
"        { -0.6065428f,  0.3494024f,  0.1853509f, -0.1013694f,  0.0130244f },\n"
"        {  0.8123855f, -1.1020090f,  0.4046178f, -0.0811822f,  0.0062981f },\n"
"        { -0.4532290f,  0.6784475f, -0.3432603f,  0.0883088f, -0.0084152f },\n"
"        {  0.0869309f, -0.1306996f,  0.0741446f, -0.0202929f,  0.0020110f }\n"
"    },\n"
"    {\n"
"        { -0.0345199f,  0.2656726f, -0.1225365f,  0.0300151f, -0.0028205f },\n"
"        {  0.4112046f, -0.5728350f,  0.2924490f, -0.0798076f,  0.0079966f },\n"
"        { -0.5055995f,  0.4579559f, -0.2616436f,  0.0764841f, -0.0079084f },\n"
"        {  0.2317509f, -0.1656759f,  0.1052608f, -0.0321935f,  0.0033870f },\n"
"        { -0.0375491f,  0.0229520f, -0.0160047f,  0.0050463f, -0.0005364f }\n"
"    }\n"
"};\n"
"constant float c_KAPPAP1[5] = { 3.388079e-2f, 4.544269e-1f, 4.680226f, 1.038439e2f, 0.0f };\n"
"constant float c_KAPPAP2[5] = { 7.703541e-2f, 8.242941e-1f, 6.854761f, 6.593653e1f, 0.0f };\n"
"constant float c_D[4][5] = {\n"
"    {   0.0340429f,   0.0652305f, -0.0463685f,  0.0138684f, -0.0014450f },\n"
"    {   0.3509457f,   0.7465138f, -0.5293090f,  0.1594423f, -0.0166326f },\n"
"    {   4.5707400f,   2.1680670f, -1.4989010f,  0.4917165f, -0.0542999f },\n"
"    { 109.8169000f, -50.9235900f, 23.4323600f, -5.1638920f,  0.4393889f }\n"
"};\n"
"\n"
"static inline float eval_a_wsgg_single(float tr, float mr, uint j) {\n"
"    if (mr < 0.01f) {\n"
"        return fma(tr, fma(tr, fma(tr, fma(tr, c_B1[j][4], c_B1[j][3]), c_B1[j][2]), c_B1[j][1]), c_B1[j][0]);\n"
"    } else if (mr > 4.0f) {\n"
"        return fma(tr, fma(tr, fma(tr, fma(tr, c_B2[j][4], c_B2[j][3]), c_B2[j][2]), c_B2[j][1]), c_B2[j][0]);\n"
"    } else {\n"
"        float c4 = fma(mr, fma(mr, fma(mr, fma(mr, c_C[j][4][4], c_C[j][4][3]), c_C[j][4][2]), c_C[j][4][1]), c_C[j][4][0]);\n"
"        float c3 = fma(mr, fma(mr, fma(mr, fma(mr, c_C[j][3][4], c_C[j][3][3]), c_C[j][3][2]), c_C[j][3][1]), c_C[j][3][0]);\n"
"        float c2 = fma(mr, fma(mr, fma(mr, fma(mr, c_C[j][2][4], c_C[j][2][3]), c_C[j][2][2]), c_C[j][2][1]), c_C[j][2][0]);\n"
"        float c1 = fma(mr, fma(mr, fma(mr, fma(mr, c_C[j][1][4], c_C[j][1][3]), c_C[j][1][2]), c_C[j][1][1]), c_C[j][1][0]);\n"
"        float c0 = fma(mr, fma(mr, fma(mr, fma(mr, c_C[j][0][4], c_C[j][0][3]), c_C[j][0][2]), c_C[j][0][1]), c_C[j][0][0]);\n"
"        return fma(tr, fma(tr, fma(tr, fma(tr, c4, c3), c2), c1), c0);\n"
"    }\n"
"}\n"
"\n"
"static inline float eval_a_wsgg(float tmp, float mr, uint ibnd0) {\n"
"    float tr = tmp * (1.0f / 1200.0f);\n"
"    if (ibnd0 == 4u) {\n"
"        float s = eval_a_wsgg_single(tr, mr, 0u) + eval_a_wsgg_single(tr, mr, 1u)\n"
"                + eval_a_wsgg_single(tr, mr, 2u) + eval_a_wsgg_single(tr, mr, 3u);\n"
"        return 1.0f - s;\n"
"    }\n"
"    return eval_a_wsgg_single(tr, mr, ibnd0);\n"
"}\n"
"\n"
"static inline float eval_kappa_wsgg(float x_h2o, float x_co2, float mr, float pp, uint ibnd0) {\n"
"    if (x_h2o <= 4.440892e-15f && x_co2 <= 4.440892e-15f) return 0.0f;\n"
"    float sk = 0.0f;\n"
"    if (mr < 0.01f) {\n"
"        sk = c_KAPPAP1[ibnd0];\n"
"    } else if (mr > 4.0f) {\n"
"        sk = c_KAPPAP2[ibnd0];\n"
"    } else if (ibnd0 < 4u) {\n"
"        sk = fma(mr, fma(mr, fma(mr, fma(mr, c_D[ibnd0][4], c_D[ibnd0][3]), c_D[ibnd0][2]), c_D[ibnd0][1]), c_D[ibnd0][0]);\n"
"    }\n"
"    return sk * pp;\n"
"}\n"
"\n"
"struct WsggParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint nx_p, ny_p, nz_p;\n"
"    uint n_tracked, ibnd0, n_pzone, do_corr;\n"
"    float four_sigma, inv_p_stp, qr_clip, corr_fac;\n"
"    float rcon_h2o, rcon_co2;\n"
"    uint n_cells;\n"
"};\n"
"\n"
"kernel void radi_wsgg_band(\n"
"    device const float *zz          [[buffer(0)]],\n"
"    device const float *tmp         [[buffer(1)]],\n"
"    device const float *rsum        [[buffer(2)]],\n"
"    device const float *rho         [[buffer(3)]],\n"
"    device const float *h_arr       [[buffer(4)]],\n"
"    device const float *kres        [[buffer(5)]],\n"
"    device const float *pbar        [[buffer(6)]],\n"
"    device const int   *pzone       [[buffer(7)]],\n"
"    device const float *chi_r       [[buffer(8)]],\n"
"    device const float *q_arr       [[buffer(9)]],\n"
"    device const float *uiid_b      [[buffer(10)]],\n"
"    device const float *alpha_cc    [[buffer(11)]],\n"
"    device const float *z2y_vecs    [[buffer(12)]], // 3 * n_tracked: h2o, co2, soot\n"
"    device const float *geom1d      [[buffer(13)]], // r[0..ibar], dx[0..ibp1], dy[0..jbp1], dz[0..kbp1]\n"
"    device float       *kappa_out   [[buffer(14)]],\n"
"    device float       *kfst4_out   [[buffer(15)]],\n"
"    device float2      *tg_sums     [[buffer(16)]],\n"
"    constant WsggParams &p          [[buffer(17)]],\n"
"    uint gid                        [[thread_position_in_grid]],\n"
"    uint lid                        [[thread_position_in_threadgroup]],\n"
"    uint tgid                       [[threadgroup_position_in_grid]])\n"
"{\n"
"    threadgroup float2 s_red[256];\n"
"    float2 loc = float2(0.0f, 0.0f);\n"
"\n"
"    if (gid < p.n_cells) {\n"
"        uint ij_n = p.ibar * p.jbar;\n"
"        uint k0 = gid / ij_n;\n"
"        uint rem = gid - k0 * ij_n;\n"
"        uint j0 = rem / p.ibar;\n"
"        uint i0 = rem - j0 * p.ibar;\n"
"        uint I = i0 + 1u, J = j0 + 1u, K = k0 + 1u;\n"
"        uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"        float acc = alpha_cc[gid];\n"
"        if (acc >= 0.0f) {\n"
"            uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"            uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"            float yh2o = 0.0f, yco2 = 0.0f, ysoot = 0.0f;\n"
"            uint nt = p.n_tracked;\n"
"            for (uint m = 0u; m < nt; ++m) {\n"
"                float z = zz[m * n_pad + pi];\n"
"                yh2o  = fma(z2y_vecs[m], z, yh2o);\n"
"                yco2  = fma(z2y_vecs[nt + m], z, yco2);\n"
"                ysoot = fma(z2y_vecs[2u * nt + m], z, ysoot);\n"
"            }\n"
"            yh2o  = clamp(yh2o,  0.0f, 1.0f);\n"
"            yco2  = clamp(yco2,  0.0f, 1.0f);\n"
"            ysoot = clamp(ysoot, 0.0f, 1.0f);\n"
"\n"
"            float inv_rsum = 1.0f / max(rsum[gi], 1.0e-12f);\n"
"            float x_h2o = (p.rcon_h2o * yh2o) * inv_rsum;\n"
"            float x_co2 = (p.rcon_co2 * yco2) * inv_rsum;\n"
"            float mol_rat = x_h2o / (x_co2 + 4.440892e-15f);\n"
"\n"
"            int pz = clamp(pzone[gi], 0, (int)p.n_pzone);\n"
"            float pb = pbar[K + (uint)pz * p.nz_g];\n"
"            float rhov = rho[pi];\n"
"            float total_p = pb + rhov * (h_arr[gi] - kres[gi]);\n"
"            float partial_p = total_p * (x_h2o + x_co2) * p.inv_p_stp;\n"
"\n"
"            float tv = tmp[pi];\n"
"            float bbf = eval_a_wsgg(tv, mol_rat, p.ibnd0);\n"
"            float k_wsgg = eval_kappa_wsgg(x_h2o, x_co2, mol_rat, partial_p, p.ibnd0);\n"
"            float k_soot = (rhov * ysoot) * fma(0.591552f, tv - 2000.0f, 1232.4f);\n"
"            float kg = k_wsgg + k_soot;\n"
"            float t2 = tv * tv;\n"
"            float kfst4_raw = bbf * kg * p.four_sigma * (t2 * t2);\n"
"\n"
"            float crq = chi_r[gi] * q_arr[gi];\n"
"            float kfst4_final = kfst4_raw;\n"
"            if (crq > p.qr_clip) {\n"
"                uint off_r  = 0u;\n"
"                uint off_dx = p.ibar + 1u;\n"
"                uint off_dy = off_dx + p.nx_g;\n"
"                uint off_dz = off_dy + p.ny_g;\n"
"                float vol = geom1d[off_r + I] * geom1d[off_dx + I] * geom1d[off_dy + J] * geom1d[off_dz + K] * acc;\n"
"                loc.x = fma(bbf, crq, kg * uiid_b[gi]) * vol;\n"
"                loc.y = kfst4_raw * vol;\n"
"                if (p.do_corr != 0u) kfst4_final = kfst4_raw * p.corr_fac;\n"
"            }\n"
"            kappa_out[gi] = kg;\n"
"            kfst4_out[gi] = kfst4_final;\n"
"        }\n"
"    }\n"
"\n"
"    s_red[lid] = loc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
"        if (lid < s) s_red[lid] += s_red[lid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (lid == 0u) tg_sums[tgid] = s_red[0];\n"
"}\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 1B. Gray-Gas RadCal GET_KAPPA + KFST4_GAS + Reduction\n"
"// ------------------------------------------------------------------------\n"
"struct GrayParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint nx_p, ny_p, nz_p;\n"
"    uint n_tracked, n_species, n_radcal;\n"
"    uint n_kappa_x, n_kappa_t;\n"
"    uint do_corr, use_kappa0;\n"
"    float kappa0, rtmpmin, tyy_fac;\n"
"    float kappa_c_min, inv_log_kc, kappa_x_min, inv_log_kx;\n"
"    float four_sigma, qr_clip, corr_fac;\n"
"    uint n_cells;\n"
"};\n"
"\n"
"kernel void radi_gray_kappa_kfst4(\n"
"    device const float *zz          [[buffer(0)]],\n"
"    device const float *tmp         [[buffer(1)]],\n"
"    device const float *chi_r       [[buffer(2)]],\n"
"    device const float *q_arr       [[buffer(3)]],\n"
"    device const float *uii         [[buffer(4)]],\n"
"    device const float *alpha_cc    [[buffer(5)]],\n"
"    device const float *z2y         [[buffer(6)]],  // n_species * n_tracked (row=prim, col=tracked)\n"
"    device const float *y2radcal    [[buffer(7)]],  // n_radcal * n_species\n"
"    device const float *kappa_cond  [[buffer(8)]],  // n_tracked\n"
"    device const float *mwr_z       [[buffer(9)]],  // n_tracked\n"
"    device const int   *radcal_idx  [[buffer(10)]], // n_radcal\n"
"    device const float *radcal_tab  [[buffer(11)]], // [tyy][lx][n_radcal]\n"
"    device const float *geom1d      [[buffer(12)]],\n"
"    device float       *kappa_out   [[buffer(13)]],\n"
"    device float       *kfst4_out   [[buffer(14)]],\n"
"    device float2      *tg_sums     [[buffer(15)]],\n"
"    constant GrayParams &p          [[buffer(16)]],\n"
"    uint gid                        [[thread_position_in_grid]],\n"
"    uint lid                        [[thread_position_in_threadgroup]],\n"
"    uint tgid                       [[threadgroup_position_in_grid]])\n"
"{\n"
"    threadgroup float2 s_red[256];\n"
"    float2 loc = float2(0.0f, 0.0f);\n"
"\n"
"    if (gid < p.n_cells) {\n"
"        uint ij_n = p.ibar * p.jbar;\n"
"        uint k0 = gid / ij_n;\n"
"        uint rem = gid - k0 * ij_n;\n"
"        uint j0 = rem / p.ibar;\n"
"        uint i0 = rem - j0 * p.ibar;\n"
"        uint I = i0 + 1u, J = j0 + 1u, K = k0 + 1u;\n"
"        uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"        float acc = alpha_cc[gid];\n"
"        if (acc >= 0.0f) {\n"
"            uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"            uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"            float tv = tmp[pi];\n"
"            float kg = 0.0f;\n"
"            if (p.use_kappa0 != 0u) {\n"
"                kg = p.kappa0;\n"
"            } else if (p.n_radcal > 0u) {\n"
"                float z_in[16];\n"
"                float mwr_sum = 0.0f;\n"
"                for (uint m = 0u; m < p.n_tracked; ++m) {\n"
"                    float zc = zz[m * n_pad + pi] * kappa_cond[m];\n"
"                    z_in[m] = zc;\n"
"                    mwr_sum = fma(mwr_z[m], zc, mwr_sum);\n"
"                }\n"
"                float mwa = (mwr_sum > 1.0e-12f) ? (1.0f / mwr_sum) : 28.97f;\n"
"                float y_out[32];\n"
"                for (uint s = 0u; s < p.n_species; ++s) {\n"
"                    float ys = 0.0f;\n"
"                    uint row = s * p.n_tracked;\n"
"                    for (uint m = 0u; m < p.n_tracked; ++m) ys = fma(z2y[row + m], z_in[m], ys);\n"
"                    y_out[s] = clamp(ys, 0.0f, 1.0f);\n"
"                }\n"
"                int tyy = clamp((int)((tv - p.rtmpmin) * p.tyy_fac), 0, (int)p.n_kappa_t);\n"
"                uint x_stride = p.n_radcal;\n"
"                uint t_stride = (p.n_kappa_x + 1u) * x_stride;\n"
"                uint t_base = (uint)tyy * t_stride;\n"
"                for (uint n = 0u; n < p.n_radcal; ++n) {\n"
"                    float sx = 0.0f;\n"
"                    uint rrow = n * p.n_species;\n"
"                    for (uint s = 0u; s < p.n_species; ++s) sx = fma(y2radcal[rrow + s], y_out[s], sx);\n"
"                    if (sx < 4.440892e-15f) continue;\n"
"                    float int_fac;\n"
"                    if (radcal_idx[n] == 16) {\n"
"                        int_fac = clamp(log(sx / p.kappa_c_min) * p.inv_log_kc + 1.0f, 0.0f, (float)p.n_kappa_x);\n"
"                    } else {\n"
"                        int_fac = clamp(log((sx * mwa) / p.kappa_x_min) * p.inv_log_kx + 1.0f, 0.0f, (float)p.n_kappa_x);\n"
"                    }\n"
"                    uint lb = min((uint)int_fac, p.n_kappa_x);\n"
"                    float frac = int_fac - (float)lb;\n"
"                    uint ub = min(lb + 1u, p.n_kappa_x);\n"
"                    float k0v = radcal_tab[t_base + lb * x_stride + n];\n"
"                    float k1v = radcal_tab[t_base + ub * x_stride + n];\n"
"                    kg += fma(frac, k1v - k0v, k0v);\n"
"                }\n"
"            }\n"
"            kappa_out[gi] = kg;\n"
"            float crq = chi_r[gi] * q_arr[gi];\n"
"            if (p.do_corr != 0u) {\n"
"                float t2 = tv * tv;\n"
"                float kfst4_raw = kg * p.four_sigma * (t2 * t2);\n"
"                float kfst4_fin = kfst4_raw;\n"
"                if (crq > p.qr_clip) {\n"
"                    uint off_r  = 0u;\n"
"                    uint off_dx = p.ibar + 1u;\n"
"                    uint off_dy = off_dx + p.nx_g;\n"
"                    uint off_dz = off_dy + p.ny_g;\n"
"                    float vol = geom1d[off_r + I] * geom1d[off_dx + I] * geom1d[off_dy + J] * geom1d[off_dz + K] * acc;\n"
"                    loc.x = fma(kg, uii[gi], crq) * vol;\n"
"                    loc.y = kfst4_raw * vol;\n"
"                    kfst4_fin = kfst4_raw * p.corr_fac;\n"
"                }\n"
"                kfst4_out[gi] = kfst4_fin;\n"
"            } else {\n"
"                kfst4_out[gi] = fma(kg, uii[gi], crq);\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    s_red[lid] = loc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
"        if (lid < s) s_red[lid] += s_red[lid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (lid == 0u) tg_sums[tgid] = s_red[0];\n"
"}\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 2A. Fused MU_DNS + WALE / VREMAN + KRES\n"
"// ------------------------------------------------------------------------\n"
"struct WaleVremanParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint nx_p, ny_p, nz_p;\n"
"    uint nx_u, ny_v, nz_w;\n"
"    uint n_tracked, i_max_temp, tab_stride;\n"
"    uint turb_mode;  // 1=WALE, 2=VREMAN\n"
"    uint svles_mode; // 1=constant mu_air_0\n"
"    uint do_kres;\n"
"    float c_turb, mu_air_0;\n"
"};\n"
"\n"
"kernel void velo_wale_vreman_kres(\n"
"    device const float *u_vel       [[buffer(0)]],\n"
"    device const float *v_vel       [[buffer(1)]],\n"
"    device const float *w_vel       [[buffer(2)]],\n"
"    device const float *rho         [[buffer(3)]],\n"
"    device const float *tmp         [[buffer(4)]],\n"
"    device const float *zz          [[buffer(5)]],\n"
"    device const float *les_fw      [[buffer(6)]],\n"
"    device const int   *cell_index  [[buffer(7)]],\n"
"    device const uchar *cell_solid  [[buffer(8)]],\n"
"    device const float *mursqmw_tab [[buffer(9)]],\n"
"    device const float *rsq_mw      [[buffer(10)]],\n"
"    device const float *geom1d      [[buffer(11)]], // dx[nx_g], dy[ny_g], dz[nz_g], rdx[nx_g], rdy[ny_g], rdz[nz_g]\n"
"    device float       *mu_dns      [[buffer(12)]],\n"
"    device float       *mu_out      [[buffer(13)]],\n"
"    device float       *kres_out    [[buffer(14)]],\n"
"    constant WaleVremanParams &p    [[buffer(15)]],\n"
"    uint3 gid                       [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"\n"
"    // 1. MU_DNS\n"
"    float mud;\n"
"    if (p.svles_mode != 0u) {\n"
"        mud = p.mu_air_0;\n"
"        mu_dns[gi] = mud;\n"
"    } else {\n"
"        int ic = cell_index[gi];\n"
"        if (ic > 0 && cell_solid[ic] != 0) {\n"
"            mud = mu_dns[gi];\n"
"        } else {\n"
"            int it_ni = clamp((int)rint(tmp[pi]), 0, (int)p.i_max_temp);\n"
"            float num = 0.0f, den = 0.0f;\n"
"            for (uint m = 0u; m < p.n_tracked; ++m) {\n"
"                float z = zz[m * n_pad + pi];\n"
"                num = fma(mursqmw_tab[m * p.tab_stride + (uint)it_ni], z, num);\n"
"                den = fma(rsq_mw[m], z, den);\n"
"            }\n"
"            mud = (den > 1.0e-12f) ? (num / den) : 0.0f;\n"
"            mu_dns[gi] = mud;\n"
"        }\n"
"    }\n"
"\n"
"    // 2. Staggered velocity indices & gradient tensor\n"
"    uint sJ_u = p.nx_u, sK_u = p.nx_u * p.ny_g;\n"
"    uint sJ_v = p.nx_g, sK_v = p.nx_g * p.ny_v;\n"
"    uint ui = (I + 1u) + J * sJ_u + K * sK_u;\n"
"    uint vi = I + (J + 1u) * sJ_v + K * sK_v;\n"
"    uint wi = I + J * sJ_g + (K + 1u) * sK_g;\n"
"\n"
"    float u_p = u_vel[ui], u_m = u_vel[ui - 1u];\n"
"    float v_p = v_vel[vi], v_m = v_vel[vi - sJ_v];\n"
"    float w_p = w_vel[wi], w_m = w_vel[wi - sK_g];\n"
"\n"
"    if (p.do_kres != 0u) {\n"
"        float uc = 0.5f * (u_p + u_m);\n"
"        float vc = 0.5f * (v_p + v_m);\n"
"        float wc = 0.5f * (w_p + w_m);\n"
"        kres_out[gi] = 0.5f * (uc * uc + vc * vc + wc * wc);\n"
"    }\n"
"\n"
"    uint off_dx  = 0u;\n"
"    uint off_dy  = p.nx_g;\n"
"    uint off_dz  = off_dy + p.ny_g;\n"
"    uint off_rdx = off_dz + p.nz_g;\n"
"    uint off_rdy = off_rdx + p.nx_g;\n"
"    uint off_rdz = off_rdy + p.ny_g;\n"
"    float dxi = geom1d[off_dx + I], dyj = geom1d[off_dy + J], dzk = geom1d[off_dz + K];\n"
"    float rdxi = geom1d[off_rdx + I], rdyj = geom1d[off_rdy + J], rdzk = geom1d[off_rdz + K];\n"
"\n"
"    float dudx = rdxi * (u_p - u_m);\n"
"    float dvdy = rdyj * (v_p - v_m);\n"
"    float dwdz = rdzk * (w_p - w_m);\n"
"    float dudy = 0.25f * rdyj * ((u_vel[ui + sJ_u] - u_vel[ui - sJ_u]) + (u_vel[ui - 1u + sJ_u] - u_vel[ui - 1u - sJ_u]));\n"
"    float dudz = 0.25f * rdzk * ((u_vel[ui + sK_u] - u_vel[ui - sK_u]) + (u_vel[ui - 1u + sK_u] - u_vel[ui - 1u - sK_u]));\n"
"    float dvdx = 0.25f * rdxi * ((v_vel[vi + 1u] - v_vel[vi - 1u]) + (v_vel[vi - sJ_v + 1u] - v_vel[vi - sJ_v - 1u]));\n"
"    float dvdz = 0.25f * rdzk * ((v_vel[vi + sK_v] - v_vel[vi - sK_v]) + (v_vel[vi - sJ_v + sK_v] - v_vel[vi - sJ_v - sK_v]));\n"
"    float dwdx = 0.25f * rdxi * ((w_vel[wi + 1u] - w_vel[wi - 1u]) + (w_vel[wi - sK_g + 1u] - w_vel[wi - sK_g - 1u]));\n"
"    float dwdy = 0.25f * rdyj * ((w_vel[wi + sJ_g] - w_vel[wi - sJ_g]) + (w_vel[wi - sK_g + sJ_g] - w_vel[wi - sK_g - sJ_g]));\n"
"\n"
"    float nu_eddy = 0.0f;\n"
"    if (p.turb_mode == 1u) {\n"
"        // Scale-normalized WALE (Nicoud & Ducros 1999) — overflow/underflow free in FP32!\n"
"        float gmax = max(max(max(fabs(dudx), fabs(dvdy)), max(fabs(dwdz), fabs(dudy))),\n"
"                         max(max(fabs(dudz), fabs(dvdx)), max(fabs(dvdz), max(fabs(dwdx), fabs(dwdy)))));\n"
"        if (gmax > 1.0e-15f) {\n"
"            float inv_g = 1.0f / gmax;\n"
"            float g11 = dudx * inv_g, g12 = dudy * inv_g, g13 = dudz * inv_g;\n"
"            float g21 = dvdx * inv_g, g22 = dvdy * inv_g, g23 = dvdz * inv_g;\n"
"            float g31 = dwdx * inv_g, g32 = dwdy * inv_g, g33 = dwdz * inv_g;\n"
"\n"
"            float s11 = g11, s22 = g22, s33 = g33;\n"
"            float s12 = 0.5f * (g12 + g21), s13 = 0.5f * (g13 + g31), s23 = 0.5f * (g23 + g32);\n"
"            float o12 = 0.5f * (g12 - g21), o13 = 0.5f * (g13 - g31), o23 = 0.5f * (g23 - g32);\n"
"\n"
"            float s2 = s11*s11 + s22*s22 + s33*s33 + 2.0f*(s12*s12 + s13*s13 + s23*s23);\n"
"            float o2 = 2.0f*(o12*o12 + o13*o13 + o23*o23);\n"
"\n"
"            // SS = S*S (symmetric), OO = O*O (symmetric)\n"
"            float ss11 = s11*s11 + s12*s12 + s13*s13;\n"
"            float ss22 = s12*s12 + s22*s22 + s23*s23;\n"
"            float ss33 = s13*s13 + s23*s23 + s33*s33;\n"
"            float ss12 = s11*s12 + s12*s22 + s13*s23;\n"
"            float ss13 = s11*s13 + s12*s23 + s13*s33;\n"
"            float ss23 = s12*s13 + s22*s23 + s23*s33;\n"
"\n"
"            float oo11 = -(o12*o12 + o13*o13);\n"
"            float oo22 = -(o12*o12 + o23*o23);\n"
"            float oo33 = -(o13*o13 + o23*o23);\n"
"            float oo12 = -(o13*o23);\n"
"            float oo13 =  (o12*o23);\n"
"            float oo23 = -(o12*o13);\n"
"\n"
"            float iv_so = ss11*oo11 + ss22*oo22 + ss33*oo33 + 2.0f*(ss12*oo12 + ss13*oo13 + ss23*oo23);\n"
"            float sd2 = (1.0f / 6.0f) * (s2*s2 + o2*o2) + (2.0f / 3.0f) * s2*o2 + 2.0f * iv_so;\n"
"            if (sd2 < 0.0f) sd2 = 0.0f;\n"
"\n"
"            float s2_25 = s2 * s2 * sqrt(s2);\n"
"            float sd2_025 = sqrt(sqrt(sd2));\n"
"            float sd2_125 = sd2 * sd2_025;\n"
"            float denom_n = s2_25 + sd2_125;\n"
"            float g2 = gmax * gmax;\n"
"            float denom_phys = (g2 * g2 * gmax) * denom_n;\n"
"            if (denom_n > 1.0e-20f && denom_phys > 4.440892e-15f) {\n"
"                float cdel = p.c_turb * les_fw[gi];\n"
"                nu_eddy = (cdel * cdel) * gmax * (sd2 * sqrt(sd2)) / denom_n;\n"
"            }\n"
"        }\n"
"    } else {\n"
"        // Vreman (2004)\n"
"        float aa = dudx*dudx + dudy*dudy + dudz*dudz\n"
"                 + dvdx*dvdx + dvdy*dvdy + dvdz*dvdz\n"
"                 + dwdx*dwdx + dwdy*dwdy + dwdz*dwdz;\n"
"        float dx2 = dxi * dxi, dy2 = dyj * dyj, dz2 = dzk * dzk;\n"
"        float b11 = dx2*dudx*dudx + dy2*dudy*dudy + dz2*dudz*dudz;\n"
"        float b22 = dx2*dvdx*dvdx + dy2*dvdy*dvdy + dz2*dvdz*dvdz;\n"
"        float b33 = dx2*dwdx*dwdx + dy2*dwdy*dwdy + dz2*dwdz*dwdz;\n"
"        float b12 = dx2*dudx*dvdx + dy2*dudy*dvdy + dz2*dudz*dvdz;\n"
"        float b13 = dx2*dudx*dwdx + dy2*dudy*dwdy + dz2*dudz*dwdz;\n"
"        float b23 = dx2*dvdx*dwdx + dy2*dvdy*dwdy + dz2*dvdz*dwdz;\n"
"        float bb = (b11*b22 - b12*b12) + (b11*b33 - b13*b13) + (b22*b33 - b23*b23);\n"
"        if (aa > 4.440892e-15f && bb > 4.440892e-15f) {\n"
"            nu_eddy = p.c_turb * sqrt(bb / aa);\n"
"        }\n"
"    }\n"
"\n"
"    mu_out[gi] = mud + rho[pi] * nu_eddy;\n"
"}\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 2B. 9-Stage float4 VARDEN_DYNSMAG (Dynamic Smagorinsky)\n"
"// ------------------------------------------------------------------------\n"
"struct DynSmagParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint nx_p, ny_p, nz_p;\n"
"    uint nx_u, ny_v, nz_w;\n"
"    float tf_w0, tf_w1;\n"
"};\n"
"\n"
"struct Ex2gParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    float amin0, amin1, amin2, amin3;\n"
"    float amax0, amax1, amax2, amax3;\n"
"    uint  m0, m1, m2, m3;\n"
"};\n"
"\n"
"kernel void dynsmag_init_fields(\n"
"    device const float *u_vel [[buffer(0)]],\n"
"    device const float *v_vel [[buffer(1)]],\n"
"    device const float *w_vel [[buffer(2)]],\n"
"    device const float *rho   [[buffer(3)]],\n"
"    device const float *srate [[buffer(4)]],\n"
"    device const float *geom  [[buffer(5)]], // rdx[nx_g], rdy[ny_g], rdz[nz_g]\n"
"    device float4 *v_u4       [[buffer(6)]], // (UP, VP, WP, SS)\n"
"    device float4 *v_sA       [[buffer(7)]], // (S11, S22, S33, S12)\n"
"    device float4 *v_sB       [[buffer(8)]], // (S13, S23, RHOP, 0)\n"
"    constant DynSmagParams &p [[buffer(9)]],\n"
"    uint3 gid                 [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I >= p.nx_g || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"    float rhov = rho[pi];\n"
"\n"
"    if (I == 0u || I > p.ibar || J == 0u || J > p.jbar || K == 0u || K > p.kbar) {\n"
"        v_u4[gi] = float4(0.0f);\n"
"        v_sA[gi] = float4(0.0f);\n"
"        v_sB[gi] = float4(0.0f, 0.0f, rhov, 0.0f);\n"
"        return;\n"
"    }\n"
"    uint sJ_u = p.nx_u, sK_u = p.nx_u * p.ny_g;\n"
"    uint sJ_v = p.nx_g, sK_v = p.nx_g * p.ny_v;\n"
"    uint ui = (I + 1u) + J * sJ_u + K * sK_u;\n"
"    uint vi = I + (J + 1u) * sJ_v + K * sK_v;\n"
"    uint wi = I + J * sJ_g + (K + 1u) * sK_g;\n"
"\n"
"    float up = 0.5f * (u_vel[ui] + u_vel[ui - 1u]);\n"
"    float vp = 0.5f * (v_vel[vi] + v_vel[vi - sJ_v]);\n"
"    float wp = 0.5f * (w_vel[wi] + w_vel[wi - sK_g]);\n"
"\n"
"    float rdxi = geom[I];\n"
"    float rdyj = geom[p.nx_g + J];\n"
"    float rdzk = geom[p.nx_g + p.ny_g + K];\n"
"\n"
"    float s11 = rdxi * (u_vel[ui] - u_vel[ui - 1u]);\n"
"    float s22 = rdyj * (v_vel[vi] - v_vel[vi - sJ_v]);\n"
"    float s33 = rdzk * (w_vel[wi] - w_vel[wi - sK_g]);\n"
"    float onthdiv = (1.0f / 3.0f) * (s11 + s22 + s33);\n"
"    s11 -= onthdiv; s22 -= onthdiv; s33 -= onthdiv;\n"
"\n"
"    float dudy = 0.25f * rdyj * ((u_vel[ui + sJ_u] - u_vel[ui - sJ_u]) + (u_vel[ui - 1u + sJ_u] - u_vel[ui - 1u - sJ_u]));\n"
"    float dudz = 0.25f * rdzk * ((u_vel[ui + sK_u] - u_vel[ui - sK_u]) + (u_vel[ui - 1u + sK_u] - u_vel[ui - 1u - sK_u]));\n"
"    float dvdx = 0.25f * rdxi * ((v_vel[vi + 1u] - v_vel[vi - 1u]) + (v_vel[vi - sJ_v + 1u] - v_vel[vi - sJ_v - 1u]));\n"
"    float dvdz = 0.25f * rdzk * ((v_vel[vi + sK_v] - v_vel[vi - sK_v]) + (v_vel[vi - sJ_v + sK_v] - v_vel[vi - sJ_v - sK_v]));\n"
"    float dwdx = 0.25f * rdxi * ((w_vel[wi + 1u] - w_vel[wi - 1u]) + (w_vel[wi - sK_g + 1u] - w_vel[wi - sK_g - 1u]));\n"
"    float dwdy = 0.25f * rdyj * ((w_vel[wi + sJ_g] - w_vel[wi - sJ_g]) + (w_vel[wi - sK_g + sJ_g] - w_vel[wi - sK_g - sJ_g]));\n"
"\n"
"    v_u4[gi] = float4(up, vp, wp, rhov * srate[gi]);\n"
"    v_sA[gi] = float4(s11, s22, s33, 0.5f * (dudy + dvdx));\n"
"    v_sB[gi] = float4(0.5f * (dudz + dwdx), 0.5f * (dvdz + dwdy), rhov, 0.0f);\n"
"}\n"
"\n"
"static inline float4 blend_ex2g(float4 orig, float4 ext, constant Ex2gParams &p) {\n"
"    float4 amin = float4(p.amin0, p.amin1, p.amin2, p.amin3);\n"
"    float4 amax = float4(p.amax0, p.amax1, p.amax2, p.amax3);\n"
"    float4 c = clamp(ext, amin, amax);\n"
"    return float4(p.m0 ? c.x : orig.x, p.m1 ? c.y : orig.y, p.m2 ? c.z : orig.z, p.m3 ? c.w : orig.w);\n"
"}\n"
"\n"
"kernel void dynsmag_ex2g_x(\n"
"    device float4 *a [[buffer(0)]], constant Ex2gParams &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint J = gid.x, K = gid.y;\n"
"    if (J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint base = J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    uint ib = p.ibar;\n"
"    a[base + 0u]       = blend_ex2g(a[base + 0u],       2.0f * a[base + 1u] - a[base + min(2u, ib)],         p);\n"
"    a[base + ib + 1u]  = blend_ex2g(a[base + ib + 1u],  2.0f * a[base + ib] - a[base + max(1u, ib - 1u)],    p);\n"
"}\n"
"\n"
"kernel void dynsmag_ex2g_y(\n"
"    device float4 *a [[buffer(0)]], constant Ex2gParams &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, K = gid.y;\n"
"    if (I >= p.nx_g || K >= p.nz_g) return;\n"
"    uint sJ = p.nx_g, base = I + K * (p.nx_g * p.ny_g);\n"
"    uint jb = p.jbar;\n"
"    a[base + 0u]             = blend_ex2g(a[base + 0u],             2.0f * a[base + 1u * sJ] - a[base + min(2u, jb) * sJ],      p);\n"
"    a[base + (jb + 1u) * sJ] = blend_ex2g(a[base + (jb + 1u) * sJ], 2.0f * a[base + jb * sJ] - a[base + max(1u, jb - 1u) * sJ], p);\n"
"}\n"
"\n"
"kernel void dynsmag_ex2g_z(\n"
"    device float4 *a [[buffer(0)]], constant Ex2gParams &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y;\n"
"    if (I >= p.nx_g || J >= p.ny_g) return;\n"
"    uint sK = p.nx_g * p.ny_g, base = I + J * p.nx_g;\n"
"    uint kb = p.kbar;\n"
"    a[base + 0u]             = blend_ex2g(a[base + 0u],             2.0f * a[base + 1u * sK] - a[base + min(2u, kb) * sK],      p);\n"
"    a[base + (kb + 1u) * sK] = blend_ex2g(a[base + (kb + 1u) * sK], 2.0f * a[base + kb * sK] - a[base + max(1u, kb - 1u) * sK], p);\n"
"}\n"
"\n"
"kernel void dynsmag_tf_x(\n"
"    device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],\n"
"    constant DynSmagParams &p [[buffer(2)]], uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    dst[gi] = fma(p.tf_w0, src[gi - 1u] + src[gi + 1u], p.tf_w1 * src[gi]);\n"
"}\n"
"\n"
"kernel void dynsmag_tf_y(\n"
"    device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],\n"
"    constant DynSmagParams &p [[buffer(2)]], uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K >= p.nz_g) return;\n"
"    uint sJ = p.nx_g, gi = I + J * sJ + K * (sJ * p.ny_g);\n"
"    dst[gi] = fma(p.tf_w0, src[gi - sJ] + src[gi + sJ], p.tf_w1 * src[gi]);\n"
"}\n"
"\n"
"kernel void dynsmag_tf_z(\n"
"    device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],\n"
"    constant DynSmagParams &p [[buffer(2)]], uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sK = p.nx_g * p.ny_g, gi = I + J * p.nx_g + K * sK;\n"
"    dst[gi] = fma(p.tf_w0, src[gi - sK] + src[gi + sK], p.tf_w1 * src[gi]);\n"
"}\n"
"\n"
"kernel void dynsmag_beta_and_ruu(\n"
"    device const float4 *v_u4  [[buffer(0)]],\n"
"    device const float4 *v_sA  [[buffer(1)]],\n"
"    device const float4 *v_sB  [[buffer(2)]],\n"
"    device float4 *betaA       [[buffer(3)]],\n"
"    device float4 *betaB       [[buffer(4)]],\n"
"    device float4 *ruuA        [[buffer(5)]],\n"
"    device float4 *ruuB        [[buffer(6)]],\n"
"    device float4 *ru4         [[buffer(7)]],\n"
"    constant DynSmagParams &p  [[buffer(8)]],\n"
"    uint3 gid                  [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I >= p.nx_g || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    float4 u4 = v_u4[gi];\n"
"    float4 sA = v_sA[gi];\n"
"    float4 sB = v_sB[gi];\n"
"    float ss = u4.w;\n"
"    float rh = sB.z;\n"
"    betaA[gi] = ss * sA;\n"
"    betaB[gi] = float4(ss * sB.x, ss * sB.y, 0.0f, 0.0f);\n"
"    ruuA[gi]  = rh * float4(u4.x * u4.x, u4.y * u4.y, u4.z * u4.z, u4.x * u4.y);\n"
"    ruuB[gi]  = rh * float4(u4.x * u4.z, u4.y * u4.z, 0.0f, 0.0f);\n"
"    ru4[gi]   = rh * float4(u4.x, u4.y, u4.z, 0.0f);\n"
"}\n"
"\n"
"kernel void dynsmag_ml_mm(\n"
"    device const float4 *shatA    [[buffer(0)]],\n"
"    device const float4 *shatB    [[buffer(1)]],\n"
"    device const float4 *betahatA [[buffer(2)]],\n"
"    device const float4 *betahatB [[buffer(3)]],\n"
"    device const float4 *ruuhatA  [[buffer(4)]],\n"
"    device const float4 *ruuhatB  [[buffer(5)]],\n"
"    device const float4 *ruhat4   [[buffer(6)]],\n"
"    device float4 *mlmm_out       [[buffer(7)]],\n"
"    constant DynSmagParams &p     [[buffer(8)]],\n"
"    uint3 gid                     [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I >= p.nx_g || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    if (I == 0u || I > p.ibar || J == 0u || J > p.jbar || K == 0u || K > p.kbar) {\n"
"        mlmm_out[gi] = float4(0.0f);\n"
"        return;\n"
"    }\n"
"    float4 sA = shatA[gi];\n"
"    float4 sB = shatB[gi];\n"
"    float4 bA = betahatA[gi];\n"
"    float4 bB = betahatB[gi];\n"
"    float4 rA = ruuhatA[gi];\n"
"    float4 rB = ruuhatB[gi];\n"
"    float4 ru = ruhat4[gi];\n"
"\n"
"    float rhoph = sB.z;\n"
"    float sshat = sqrt(2.0f * (sA.x*sA.x + sA.y*sA.y + sA.z*sA.z + 2.0f*(sA.w*sA.w + sB.x*sB.x + sB.y*sB.y)));\n"
"    float tt = 6.0f * rhoph * sshat;\n"
"\n"
"    float m11 = 2.0f * (bA.x - tt * sA.x);\n"
"    float m22 = 2.0f * (bA.y - tt * sA.y);\n"
"    float m33 = 2.0f * (bA.z - tt * sA.z);\n"
"    float m12 = 2.0f * (bA.w - tt * sA.w);\n"
"    float m13 = 2.0f * (bB.x - tt * sB.x);\n"
"    float m23 = 2.0f * (bB.y - tt * sB.y);\n"
"\n"
"    float inv_r = 1.0f / max(rhoph, 1.0e-12f);\n"
"    float l11 = rA.x - ru.x * ru.x * inv_r;\n"
"    float l22 = rA.y - ru.y * ru.y * inv_r;\n"
"    float l33 = rA.z - ru.z * ru.z * inv_r;\n"
"    float l12 = rA.w - ru.x * ru.y * inv_r;\n"
"    float l13 = rB.x - ru.x * ru.z * inv_r;\n"
"    float l23 = rB.y - ru.y * ru.z * inv_r;\n"
"\n"
"    float ml = m11*l11 + m22*l22 + m33*l33 + 2.0f*(m12*l12 + m13*l13 + m23*l23);\n"
"    float mm = m11*m11 + m22*m22 + m33*m33 + 2.0f*(m12*m12 + m13*m13 + m23*m23);\n"
"    mlmm_out[gi] = float4(ml, mm, 0.0f, 0.0f);\n"
"}\n"
"\n"
"kernel void dynsmag_csd2(\n"
"    device const float4 *mlmm_hat [[buffer(0)]],\n"
"    device float *csd2_out        [[buffer(1)]],\n"
"    constant DynSmagParams &p     [[buffer(2)]],\n"
"    uint3 gid                     [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    float2 v = mlmm_hat[gi].xy;\n"
"    float mlh = max(0.0f, v.x);\n"
"    csd2_out[gi] = (v.y <= 4.440892e-15f) ? 0.0f : (mlh / v.y);\n"
"}\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 3A. Per-Line Solid Conduction Crank-Nicolson (HT3D & CFACE, NWP <= 128)\n"
"// ------------------------------------------------------------------------\n"
"struct Ht3dParams {\n"
"    uint n_lines;\n"
"    uint mat_stride;\n"
"    uint i_max_temp;\n"
"    uint radiation;\n"
"    uint check_substep;\n"
"    uint wall_inc;\n"
"    float dt_eff;\n"
"    float sigma;\n"
"    float tmp_min;\n"
"    float tmp_max;\n"
"};\n"
"\n"
"kernel void ht3d_crank_nicolson(\n"
"    device float *tmp_all             [[buffer(0)]],\n"
"    device float *dtmp_all            [[buffer(1)]],\n"
"    device float *rcs_all             [[buffer(2)]],  // total_nodes (writes final RHO_C_S per node!)\n"
"    device float *line_dyn            [[buffer(3)]],  // 16 floats/line\n"
"    device const uint *line_uint      [[buffer(4)]],  // 6 uints/line: nwp, tmp_off, rdx_off, rdxn_off, node_off, backing\n"
"    device const float *line_flt      [[buffer(5)]],  // 4 floats/line: dxf, dxb, dtmp_max_sf, ts_factor\n"
"    device const float *line_rdx      [[buffer(6)]],\n"
"    device const float *line_rdxn     [[buffer(7)]],\n"
"    device const float *line_dxwgt    [[buffer(8)]],\n"
"    device const float *node_qs       [[buffer(9)]],  // total_nodes (pre-weighted by HT3D_WEIGHT)\n"
"    device const uint *node_mat_ptr   [[buffer(10)]],\n"
"    device const uint *mat_idx_arr    [[buffer(11)]],\n"
"    device const float *mat_rho_arr   [[buffer(12)]],\n"
"    device const float *mat_vfrac_arr [[buffer(13)]],\n"
"    device const float *mat_k_s       [[buffer(14)]],\n"
"    device const float *mat_c_s       [[buffer(15)]],\n"
"    constant Ht3dParams &p            [[buffer(16)]],\n"
"    uint lid                          [[thread_position_in_grid]])\n"
"{\n"
"    if (lid >= p.n_lines) return;\n"
"    uint nwp      = line_uint[lid * 6u + 0u];\n"
"    uint tmp_off  = line_uint[lid * 6u + 1u];\n"
"    uint rdx_off  = line_uint[lid * 6u + 2u];\n"
"    uint rdxn_off = line_uint[lid * 6u + 3u];\n"
"    uint node_off = line_uint[lid * 6u + 4u];\n"
"    uint backing  = line_uint[lid * 6u + 5u];\n"
"    if (nwp == 0u || nwp > 128u) return;\n"
"\n"
"    float dxf         = line_flt[lid * 4u + 0u];\n"
"    float dxb         = line_flt[lid * 4u + 1u];\n"
"    float dtmp_max_sf = line_flt[lid * 4u + 2u];\n"
"    float ts_factor   = line_flt[lid * 4u + 3u];\n"
"\n"
"    uint db = lid * 16u;\n"
"    float tmp_g      = line_dyn[db + 0u];\n"
"    float htcf       = line_dyn[db + 1u];\n"
"    float q_rad_in   = line_dyn[db + 2u];\n"
"    float emiss_f    = line_dyn[db + 3u];\n"
"    float q_liq_f    = line_dyn[db + 4u];\n"
"    float tmp_gas_b  = line_dyn[db + 5u];\n"
"    float htcb_in    = line_dyn[db + 6u];\n"
"    float q_rad_in_b = line_dyn[db + 7u];\n"
"    float emiss_b    = line_dyn[db + 8u];\n"
"    float q_liq_b    = line_dyn[db + 9u];\n"
"    float tmp_f      = line_dyn[db + 10u];\n"
"    float tmp_b      = line_dyn[db + 11u];\n"
"    float tmp_f_old  = tmp_f;\n"
"\n"
"    float tmp_l[130];\n"
"    float dtmp_acc[130];\n"
"    float ks[130];\n"
"    float rcs[128];\n"
"    float aas[128];\n"
"    float bbs[128];\n"
"    float ccs[128];\n"
"    float ddt[128];\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        tmp_l[i] = tmp_all[tmp_off + i];\n"
"        dtmp_acc[i] = 0.0f;\n"
"    }\n"
"\n"
"    float t_sub = 0.0f;\n"
"    float dt_sub = p.dt_eff;\n"
"    uint  n_sub = 1u;\n"
"    uint  max_sub = (uint)max(1, (int)rint(ts_factor * (float)p.wall_inc));\n"
"    float q_con_acc = 0.0f;\n"
"    float q_rad_acc = 0.0f;\n"
"\n"
"    for (uint iter = 0u; iter < max_sub + 4u; ++iter) {\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            int itmp = clamp((int)tmp_l[i], 0, (int)p.i_max_temp - 1);\n"
"            uint m0 = node_mat_ptr[node_off + (i - 1u)];\n"
"            uint m1 = node_mat_ptr[node_off + i];\n"
"            float volsum = 0.0f, k_val = 0.0f, rc_val = 0.0f;\n"
"            for (uint m = m0; m < m1; ++m) {\n"
"                uint midx = mat_idx_arr[m];\n"
"                float vf = mat_vfrac_arr[m];\n"
"                float rv = mat_rho_arr[m];\n"
"                uint tidx = midx * p.mat_stride + (uint)itmp;\n"
"                volsum += vf;\n"
"                k_val  = fma(vf, mat_k_s[tidx], k_val);\n"
"                rc_val = fma(rv, mat_c_s[tidx], rc_val);\n"
"            }\n"
"            if (volsum > 0.0f) k_val /= volsum;\n"
"            if (k_val  <= 1.0e-12f) k_val  = 10000.0f;\n"
"            if (rc_val <= 1.0e-12f) rc_val = 0.001f;\n"
"            ks[i] = k_val;\n"
"            rcs[i - 1u] = rc_val;\n"
"        }\n"
"        ks[0] = ks[1];\n"
"        ks[nwp + 1u] = ks[nwp];\n"
"        for (uint i = 1u; i < nwp; ++i) {\n"
"            float w = line_dxwgt[rdxn_off + i];\n"
"            ks[i] = 1.0f / (w / ks[i] + (1.0f - w) / ks[i + 1u]);\n"
"        }\n"
"\n"
"        float htcb = 0.0f, tgb = tmp_gas_b, qrib = q_rad_in_b, em_b = emiss_b, qlb = q_liq_b;\n"
"        if (backing == 0u) {\n"
"            htcb = 0.0f; qrib = 0.0f; em_b = 0.0f; qlb = 0.0f; tgb = tmp_b;\n"
"        } else if (htcb_in >= 0.0f) {\n"
"            htcb = htcb_in;\n"
"        } else {\n"
"            htcb = 1.31f * pow(fabs(tgb - tmp_b), 1.0f / 3.0f);\n"
"        }\n"
"\n"
"        if (p.check_substep != 0u) {\n"
"            float q_net_f = htcf * (tmp_g - tmp_f);\n"
"            float q_net_b = htcb * (tgb - tmp_b);\n"
"            if (p.radiation != 0u) {\n"
"                float tf2 = tmp_f * tmp_f, tb2 = tmp_b * tmp_b;\n"
"                q_net_f += q_rad_in - (emiss_f * p.sigma) * tf2 * tf2;\n"
"                q_net_b += qrib     - (em_b    * p.sigma) * tb2 * tb2;\n"
"            }\n"
"            float max_dtmp = 0.0f;\n"
"            if (nwp == 1u) {\n"
"                float d1 = (p.dt_eff / rcs[0]) * (line_rdx[rdx_off + 1u] * (q_net_f - q_net_b) + node_qs[node_off]);\n"
"                max_dtmp = fabs(d1);\n"
"            } else {\n"
"                float d1 = (p.dt_eff / rcs[0]) * (line_rdx[rdx_off + 1u] * (ks[1] * line_rdxn[rdxn_off + 1u] * (tmp_l[2] - tmp_l[1]) + q_net_f) + node_qs[node_off]);\n"
"                max_dtmp = max(max_dtmp, fabs(d1));\n"
"                for (uint i = 2u; i < nwp; ++i) {\n"
"                    float di = (p.dt_eff / rcs[i - 1u]) * (line_rdx[rdx_off + i] * (\n"
"                        ks[i]      * line_rdxn[rdxn_off + i]      * (tmp_l[i + 1u] - tmp_l[i]) -\n"
"                        ks[i - 1u] * line_rdxn[rdxn_off + i - 1u] * (tmp_l[i] - tmp_l[i - 1u])) + node_qs[node_off + i - 1u]);\n"
"                    max_dtmp = max(max_dtmp, fabs(di));\n"
"                }\n"
"                float dn = (p.dt_eff / rcs[nwp - 1u]) * (line_rdx[rdx_off + nwp] * (\n"
"                    -q_net_b - ks[nwp - 1u] * line_rdxn[rdxn_off + nwp - 1u] * (tmp_l[nwp] - tmp_l[nwp - 1u])) + node_qs[node_off + nwp - 1u]);\n"
"                max_dtmp = max(max_dtmp, fabs(dn));\n"
"            }\n"
"            float ratio = max(1.0e-12f, max_dtmp / dtmp_max_sf);\n"
"            uint n_div = min(max_sub, (uint)max(1, (int)rint(ratio)));\n"
"            dt_sub = min(p.dt_eff - t_sub, p.dt_eff / (float)n_div);\n"
"            dt_sub = max(dt_sub, 1.0e-6f * p.dt_eff);\n"
"        }\n"
"        t_sub += dt_sub;\n"
"\n"
"        // Delta-form Crank-Nicolson (A * dT = res) to eliminate FP32 T0 cancellation over 1000+ steps!\n"
"        float kodxf = ks[0] / dxf;\n"
"        float kodxb = ks[nwp] / dxb;\n"
"        float rfacf, rfacf2, flux_err_f;\n"
"        if (p.radiation == 0u) {\n"
"            rfacf      = 0.5f * htcf;\n"
"            rfacf2     = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            flux_err_f = (htcf * (tmp_l[1] - tmp_g) - q_liq_f) / (kodxf + rfacf);\n"
"        } else {\n"
"            float tf3  = tmp_f * tmp_f * tmp_f;\n"
"            rfacf      = 0.5f * htcf + 2.0f * emiss_f * p.sigma * tf3;\n"
"            rfacf2     = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            flux_err_f = (htcf * (tmp_l[1] - tmp_g) - q_liq_f - q_rad_in + emiss_f * p.sigma * tf3 * (4.0f * tmp_l[1] - 3.0f * tmp_f)) / (kodxf + rfacf);\n"
"        }\n"
"        float rfacb, rfacb2, flux_err_b;\n"
"        if (p.radiation == 0u) {\n"
"            rfacb      = 0.5f * htcb;\n"
"            rfacb2     = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            flux_err_b = (htcb * (tmp_l[nwp] - tgb) - qlb) / (kodxb + rfacb);\n"
"        } else {\n"
"            float tb3  = tmp_b * tmp_b * tmp_b;\n"
"            rfacb      = 0.5f * htcb + 2.0f * em_b * p.sigma * tb3;\n"
"            rfacb2     = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            flux_err_b = (htcb * (tmp_l[nwp] - tgb) - qlb - qrib + em_b * p.sigma * tb3 * (4.0f * tmp_l[nwp] - 3.0f * tmp_b)) / (kodxb + rfacb);\n"
"        }\n"
"\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            float inv_rc = 1.0f / rcs[i - 1u];\n"
"            float rdx_i  = line_rdx[rdx_off + i];\n"
"            float bb = -0.5f * dt_sub * ks[i - 1u] * line_rdxn[rdxn_off + i - 1u] * rdx_i * inv_rc;\n"
"            float aa = -0.5f * dt_sub * ks[i]      * line_rdxn[rdxn_off + i]      * rdx_i * inv_rc;\n"
"            bbs[i - 1u] = bb;\n"
"            aas[i - 1u] = aa;\n"
"            ddt[i - 1u] = 1.0f - aa - bb;\n"
"            float r_i = dt_sub * node_qs[node_off + i - 1u] * inv_rc;\n"
"            if (i == 1u) {\n"
"                r_i += bb * ((tmp_l[1] - tmp_l[0]) + flux_err_f);\n"
"            } else {\n"
"                r_i += 2.0f * bb * (tmp_l[i] - tmp_l[i - 1u]);\n"
"            }\n"
"            if (i == nwp) {\n"
"                r_i += aa * (-(tmp_l[nwp + 1u] - tmp_l[nwp]) + flux_err_b);\n"
"            } else {\n"
"                r_i -= 2.0f * aa * (tmp_l[i + 1u] - tmp_l[i]);\n"
"            }\n"
"            ccs[i - 1u] = r_i;\n"
"        }\n"
"\n"
"        ddt[0]        += bbs[0] * rfacf2;\n"
"        ddt[nwp - 1u] += aas[nwp - 1u] * rfacb2;\n"
"\n"
"        for (uint i = 1u; i < nwp; ++i) {\n"
"            float rr = bbs[i] / ddt[i - 1u];\n"
"            ddt[i] -= rr * aas[i - 1u];\n"
"            ccs[i] -= rr * ccs[i - 1u];\n"
"        }\n"
"        ccs[nwp - 1u] /= ddt[nwp - 1u];\n"
"        for (int i = (int)nwp - 2; i >= 0; --i) {\n"
"            ccs[i] = (ccs[i] - aas[i] * ccs[i + 1]) / ddt[i];\n"
"        }\n"
"\n"
"        float d1_applied = 0.0f, dn_applied = 0.0f;\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            float d_i = ccs[i - 1u];\n"
"            float tn  = clamp(tmp_l[i] + d_i, p.tmp_min, p.tmp_max);\n"
"            if (tn == p.tmp_min || tn == p.tmp_max) d_i = tn - tmp_l[i];\n"
"            if (i == 1u) d1_applied = d_i;\n"
"            if (i == nwp) dn_applied = d_i;\n"
"            tmp_l[i] = tn;\n"
"            dtmp_acc[i] += d_i;\n"
"        }\n"
"        // Exact ghost: T0_new - T0_old = (T1_old - T0_old) - flux_err_f + rfacf2 * d1_applied (GPU-M8)\n"
"        float d0 = (tmp_l[1] - d1_applied - tmp_l[0]) - flux_err_f + rfacf2 * d1_applied;\n"
"        float t0_new = max(p.tmp_min, tmp_l[0] + d0);\n"
"        if (t0_new == p.tmp_min) d0 = t0_new - tmp_l[0];\n"
"        tmp_l[0] = t0_new;\n"
"        dtmp_acc[0] += d0;\n"
"        float dn1 = (tmp_l[nwp] - dn_applied - tmp_l[nwp + 1u]) - flux_err_b + rfacb2 * dn_applied;\n"
"        float tn1_new = max(p.tmp_min, tmp_l[nwp + 1u] + dn1);\n"
"        if (tn1_new == p.tmp_min) dn1 = tn1_new - tmp_l[nwp + 1u];\n"
"        tmp_l[nwp + 1u] = tn1_new;\n"
"        dtmp_acc[nwp + 1u] += dn1;\n"
"\n"
"        q_con_acc += htcf * dt_sub * (tmp_g - 0.5f * tmp_f);\n"
"        tmp_f_old = tmp_f;\n"
"        float dtf_step = 0.5f * (d0 + d1_applied);\n"
"        tmp_f = 0.5f * (tmp_l[0] + tmp_l[1]);\n"
"        tmp_b = 0.5f * (tmp_l[nwp] + tmp_l[nwp + 1u]);\n"
"        q_con_acc -= 0.5f * htcf * dt_sub * tmp_f;\n"
"        if (p.radiation != 0u) {\n"
"            float tfo3 = tmp_f_old * tmp_f_old * tmp_f_old;\n"
"            q_rad_acc += dt_sub * (tfo3 * tmp_f_old + 2.0f * tfo3 * dtf_step);\n"
"        }\n"
"        tmp_f = clamp(tmp_f, p.tmp_min, p.tmp_max);\n"
"        tmp_b = clamp(tmp_b, p.tmp_min, p.tmp_max);\n"
"        if (tmp_f == p.tmp_min || tmp_f == p.tmp_max) {\n"
"            float t0_cl = 2.0f * tmp_f - tmp_l[1];\n"
"            dtmp_acc[0] += t0_cl - tmp_l[0];\n"
"            tmp_l[0] = t0_cl;\n"
"        }\n"
"        if (tmp_b == p.tmp_min || tmp_b == p.tmp_max) {\n"
"            float tn_cl = 2.0f * tmp_b - tmp_l[nwp];\n"
"            dtmp_acc[nwp + 1u] += tn_cl - tmp_l[nwp + 1u];\n"
"            tmp_l[nwp + 1u] = tn_cl;\n"
"        }\n"
"\n"
"        if (t_sub >= p.dt_eff - 1.0e-6f * p.dt_eff) break;\n"
"        n_sub++;\n"
"    }\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        tmp_all[tmp_off + i]  = tmp_l[i];\n"
"        dtmp_all[tmp_off + i] = dtmp_acc[i];\n"
"    }\n"
"    for (uint i = 0u; i < nwp; ++i) {\n"
"        rcs_all[node_off + i] = rcs[i];\n"
"    }\n"
"    line_dyn[db + 10u] = tmp_f;\n"
"    line_dyn[db + 11u] = tmp_b;\n"
"    line_dyn[db + 12u] = tmp_f_old;\n"
"    line_dyn[db + 13u] = q_con_acc / p.dt_eff;\n"
"    line_dyn[db + 14u] = (p.radiation != 0u) ? ((q_rad_acc / p.dt_eff) * p.sigma * emiss_f) : 0.0f;\n"
"    line_dyn[db + 15u] = (float)n_sub;\n"
"}\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 3B. Delta-Form CSR HT3D_TEMPERATURE_EXCHANGE Kernel (Zero FP32 Base Drift)\n"
"// ------------------------------------------------------------------------\n"
"kernel void ht3d_exchange_csr(\n"
"    device float       *tgt_dtmp   [[buffer(0)]], // per-node [0..total_nodes-1] output delta_T\n"
"    device const float *tgt_rcs    [[buffer(1)]], // per-node [0..total_nodes-1]\n"
"    device const float *src_prod   [[buffer(2)]], // src ONE_D2%RHO_C_S * ONE_D2%DELTA_TMP\n"
"    device const uint  *wall_meta  [[buffer(3)]], // 3 uints/wall: nwp, tmp_off, node_off\n"
"    device const uint  *row_ptr    [[buffer(4)]], // total_nodes + 1\n"
"    device const uint  *col_src    [[buffer(5)]],\n"
"    device const float *edge_wgt   [[buffer(6)]],\n"
"    constant uint      &n_walls    [[buffer(7)]],\n"
"    uint wid                       [[thread_position_in_grid]])\n"
"{\n"
"    if (wid >= n_walls) return;\n"
"    uint nwp      = wall_meta[wid * 3u + 0u];\n"
"    uint node_off = wall_meta[wid * 3u + 2u];\n"
"    if (nwp == 0u) return;\n"
"\n"
"    for (uint i = 0u; i < nwp; ++i) {\n"
"        uint nid = node_off + i;\n"
"        uint e0 = row_ptr[nid];\n"
"        uint e1 = row_ptr[nid + 1u];\n"
"        if (e0 == e1) {\n"
"            tgt_dtmp[nid] = 0.0f;\n"
"            continue;\n"
"        }\n"
"        float rcs = tgt_rcs[nid];\n"
"        float acc = 0.0f;\n"
"        for (uint e = e0; e < e1; ++e) {\n"
"            acc = fma(edge_wgt[e], src_prod[col_src[e]], acc);\n"
"        }\n"
"        tgt_dtmp[nid] = (rcs > 1.0e-30f) ? (acc / rcs) : 0.0f;\n"
"    }\n"
"}\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 4. Target-Only QMC Roberts-R2 Backward 3D Amanatides-Woo DDA Ray-Tracing\n"
"// ------------------------------------------------------------------------\n"
"struct RaytraceParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint n_targets;\n"
"    uint n_rays;\n"
"    float rfpi;\n"
"    float amb_il;\n"
"};\n"
"\n"
"static inline int find_cell_1d(device const float *nodes, uint nbar, float pos) {\n"
"    if (pos <= nodes[0]) return 1;\n"
"    if (pos >= nodes[nbar]) return (int)nbar;\n"
"    uint lo = 0u, hi = nbar;\n"
"    while (hi - lo > 1u) {\n"
"        uint mid = (lo + hi) >> 1;\n"
"        if (pos < nodes[mid]) hi = mid;\n"
"        else lo = mid;\n"
"    }\n"
"    return (int)lo + 1;\n"
"}\n"
"\n"
"kernel void radi_raytrace_qmc(\n"
"    device const float *targets     [[buffer(0)]], // 8 floats/target: x,y,z, nx,ny,nz, mu_min, vaf_scale\n"
"    device const float *x_nodes     [[buffer(1)]], // ibar+1\n"
"    device const float *y_nodes     [[buffer(2)]], // jbar+1\n"
"    device const float *z_nodes     [[buffer(3)]], // kbar+1\n"
"    device const float *extcoe      [[buffer(4)]], // regular (nx_g*ny_g*nz_g)\n"
"    device const float *rte_src     [[buffer(5)]], // regular\n"
"    device const int   *cell_index  [[buffer(6)]], // regular\n"
"    device const uchar *cell_solid  [[buffer(7)]], // 0..n_cells_ic\n"
"    device const float *face_il     [[buffer(8)]], // (n_cells_ic+1)*6\n"
"    device const uchar *face_btype  [[buffer(9)]], // (n_cells_ic+1)*6: 0=none,1=wall/open,2=mirror\n"
"    device float       *q_inc_out   [[buffer(10)]],\n"
"    constant RaytraceParams &p      [[buffer(11)]],\n"
"    uint lid                        [[thread_position_in_threadgroup]],\n"
"    uint tgid                       [[threadgroup_position_in_grid]])\n"
"{\n"
"    threadgroup float s_acc[256];\n"
"    if (tgid >= p.n_targets) return;\n"
"\n"
"    uint tb = tgid * 8u;\n"
"    float3 orig = float3(targets[tb + 0u], targets[tb + 1u], targets[tb + 2u]);\n"
"    float3 nrm  = normalize(float3(targets[tb + 3u], targets[tb + 4u], targets[tb + 5u]));\n"
"    float mu_min = clamp(targets[tb + 6u], 0.0f, 0.9999f);\n"
"    float vaf_sc = targets[tb + 7u];\n"
"\n"
"    // Branchless Duff et al. (2017) orthonormal basis\n"
"    float sg = (nrm.z >= 0.0f) ? 1.0f : -1.0f;\n"
"    float a_onb = -1.0f / (sg + nrm.z);\n"
"    float b_onb = nrm.x * nrm.y * a_onb;\n"
"    float3 t1 = float3(1.0f + sg * nrm.x * nrm.x * a_onb, sg * b_onb, -sg * nrm.x);\n"
"    float3 t2 = float3(b_onb, sg + nrm.y * nrm.y * a_onb, -nrm.y);\n"
"\n"
"    int i_start = find_cell_1d(x_nodes, p.ibar, orig.x);\n"
"    int j_start = find_cell_1d(y_nodes, p.jbar, orig.y);\n"
"    int k_start = find_cell_1d(z_nodes, p.kbar, orig.z);\n"
"\n"
"    uint sJ = p.nx_g, sK = p.nx_g * p.ny_g;\n"
"    float one_m_mu2 = 1.0f - mu_min * mu_min;\n"
"    const float two_pi = 6.2831853071795865f;\n"
"\n"
"    float local_sum = 0.0f;\n"
"    for (uint m = lid; m < p.n_rays; m += 256u) {\n"
"        // GPU-H15: Exact 32-bit integer Roberts R2 Weyl hash (full 24-bit precision for any n_rays)\n"
"        uint m1 = m + 1u;\n"
"        float u1 = (float)(0x80000000u + m1 * 0xC13FA9A9u) * 2.3283064365386963e-10f;\n"
"        float u2 = (float)(0x80000000u + m1 * 0x91E10DA6u) * 2.3283064365386963e-10f;\n"
"        float cos_th = sqrt(fma(u1, one_m_mu2, mu_min * mu_min));\n"
"        float sin_th = sqrt(max(0.0f, 1.0f - cos_th * cos_th));\n"
"        float phi = two_pi * u2;\n"
"        float3 dir = normalize(sin_th * cos(phi) * t1 + sin_th * sin(phi) * t2 + cos_th * nrm);\n"
"\n"
"        int ci = i_start, cj = j_start, ck = k_start;\n"
"        float3 pos = orig;\n"
"        float t_cur = 0.0f;\n"
"        float I_ray = 0.0f;\n"
"        float T_ray = 1.0f;\n"
"        uint bounces = 0u;\n"
"        bool terminated = false;\n"
"        uint max_steps = 4u * (p.ibar + p.jbar + p.kbar) + 32u;\n"
"\n"
"        for (uint step_it = 0u; step_it < max_steps; ++step_it) {\n"
"            // Distance to exit current cell (ci, cj, ck) along x, y, z\n"
"            float tx = 1.0e30f, ty = 1.0e30f, tz = 1.0e30f;\n"
"            int sx = 0, sy = 0, sz = 0;\n"
"            if (dir.x > 1.0e-12f)       { sx =  1; tx = (x_nodes[ci]     - pos.x) / dir.x; }\n"
"            else if (dir.x < -1.0e-12f) { sx = -1; tx = (x_nodes[ci - 1] - pos.x) / dir.x; }\n"
"            if (dir.y > 1.0e-12f)       { sy =  1; ty = (y_nodes[cj]     - pos.y) / dir.y; }\n"
"            else if (dir.y < -1.0e-12f) { sy = -1; ty = (y_nodes[cj - 1] - pos.y) / dir.y; }\n"
"            if (dir.z > 1.0e-12f)       { sz =  1; tz = (z_nodes[ck]     - pos.z) / dir.z; }\n"
"            else if (dir.z < -1.0e-12f) { sz = -1; tz = (z_nodes[ck - 1] - pos.z) / dir.z; }\n"
"\n"
"            float ds;\n"
"            uint axis;\n"
"            int sgn;\n"
"            if (tx <= ty && tx <= tz)      { ds = max(0.0f, tx); axis = 0u; sgn = sx; }\n"
"            else if (ty <= tz)             { ds = max(0.0f, ty); axis = 1u; sgn = sy; }\n"
"            else                           { ds = max(0.0f, tz); axis = 2u; sgn = sz; }\n"
"\n"
"            uint gi = (uint)ci + (uint)cj * sJ + (uint)ck * sK;\n"
"            float kv = max(0.0f, extcoe[gi]);\n"
"            float sv = max(0.0f, rte_src[gi]) * p.rfpi;\n"
"            float tau = kv * ds;\n"
"            float att, emit;\n"
"            if (tau > 1.0e-4f) {\n"
"                att  = exp(-tau);\n"
"                emit = (sv / kv) * (1.0f - att);\n"
"            } else {\n"
"                att  = 1.0f - tau + 0.5f * tau * tau;\n"
"                emit = sv * ds * (1.0f - 0.5f * tau + (1.0f / 6.0f) * tau * tau);\n"
"            }\n"
"            I_ray = fma(T_ray, emit, I_ray);\n"
"            T_ray *= att;\n"
"            if (T_ray < 1.0e-5f) { terminated = true; break; }\n"
"\n"
"            pos += dir * ds;\n"
"            t_cur += ds;\n"
"\n"
"            int ni = ci + ((axis == 0u) ? sgn : 0);\n"
"            int nj = cj + ((axis == 1u) ? sgn : 0);\n"
"            int nk = ck + ((axis == 2u) ? sgn : 0);\n"
"\n"
"            bool hit = (ni < 1 || ni > (int)p.ibar || nj < 1 || nj > (int)p.jbar || nk < 1 || nk > (int)p.kbar);\n"
"            if (!hit) {\n"
"                uint ngi = (uint)ni + (uint)nj * sJ + (uint)nk * sK;\n"
"                int nic = cell_index[ngi];\n"
"                if (nic > 0 && cell_solid[nic] != 0) hit = true;\n"
"            }\n"
"            // Also check thin obstruction face attached to current gas cell (ci,cj,ck)!\n"
"            int cic = cell_index[gi];\n"
"            uint fslot = axis * 2u + ((sgn > 0) ? 1u : 0u);\n"
"            uchar bt = (cic > 0) ? face_btype[(uint)cic * 6u + fslot] : (uchar)0;\n"
"            if (bt != 0) hit = true;\n"
"\n"
"            if (hit) {\n"
"                if (bt == 2 && bounces < 8u) {\n"
"                    // Mirror reflection\n"
"                    if (axis == 0u) dir.x = -dir.x;\n"
"                    else if (axis == 1u) dir.y = -dir.y;\n"
"                    else dir.z = -dir.z;\n"
"                    bounces++;\n"
"                    continue;\n"
"                }\n"
"                float wil = (cic > 0 && bt != 0) ? face_il[(uint)cic * 6u + fslot] : p.amb_il;\n"
"                I_ray = fma(T_ray, wil, I_ray);\n"
"                terminated = true;\n"
"                break;\n"
"            }\n"
"            ci = ni; cj = nj; ck = nk;\n"
"        }\n"
"        if (!terminated) I_ray = fma(T_ray, p.amb_il, I_ray);\n"
"        local_sum += I_ray;\n"
"    }\n"
"\n"
"    s_acc[lid] = local_sum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
"        if (lid < s) s_acc[lid] += s_acc[lid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (lid == 0u) {\n"
"        q_inc_out[tgid] = (s_acc[0] / (float)p.n_rays) * vaf_sc;\n"
"    }\n"
"}\n"
"\n"
"struct RaytraceMMParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint n_targets;\n"
"    uint n_rays;\n"
"    uint tgt_global_base;\n"
"    uint max_out_rays;\n"
"    float rfpi;\n"
"    float amb_il;\n"
"};\n"
"\n"
"kernel void radi_raytrace_qmc_mm(\n"
"    device const float *targets     [[buffer(0)]],\n"
"    device const float *x_nodes     [[buffer(1)]],\n"
"    device const float *y_nodes     [[buffer(2)]],\n"
"    device const float *z_nodes     [[buffer(3)]],\n"
"    device const float *extcoe      [[buffer(4)]],\n"
"    device const float *rte_src     [[buffer(5)]],\n"
"    device const int   *cell_index  [[buffer(6)]],\n"
"    device const uchar *cell_solid  [[buffer(7)]],\n"
"    device const float *face_il     [[buffer(8)]],\n"
"    device const uchar *face_btype  [[buffer(9)]],\n"
"    device const int   *face_nom    [[buffer(10)]],\n"
"    device float       *q_inc_out   [[buffer(11)]],\n"
"    device float       *out_pkt_f   [[buffer(12)]], // 9 floats/ray: px,py,pz, dx,dy,dz, t_ray, w_scale, fb_il\n"
"    device int         *out_pkt_i   [[buffer(13)]], // 3 ints/ray:   dest_mesh, global_tgt, bounces\n"
"    device atomic_uint *out_count   [[buffer(14)]],\n"
"    constant RaytraceMMParams &p    [[buffer(15)]],\n"
"    uint lid                        [[thread_position_in_threadgroup]],\n"
"    uint tgid                       [[threadgroup_position_in_grid]])\n"
"{\n"
"    threadgroup float s_acc[256];\n"
"    if (tgid >= p.n_targets) return;\n"
"\n"
"    uint tb = tgid * 8u;\n"
"    float3 orig = float3(targets[tb + 0u], targets[tb + 1u], targets[tb + 2u]);\n"
"    float3 nrm  = normalize(float3(targets[tb + 3u], targets[tb + 4u], targets[tb + 5u]));\n"
"    float mu_min = clamp(targets[tb + 6u], 0.0f, 0.9999f);\n"
"    float vaf_sc = targets[tb + 7u];\n"
"    float w_scale = vaf_sc / (float)p.n_rays;\n"
"    int global_tgt = (int)(p.tgt_global_base + tgid);\n"
"\n"
"    float sg = (nrm.z >= 0.0f) ? 1.0f : -1.0f;\n"
"    float a_onb = -1.0f / (sg + nrm.z);\n"
"    float b_onb = nrm.x * nrm.y * a_onb;\n"
"    float3 t1 = float3(1.0f + sg * nrm.x * nrm.x * a_onb, sg * b_onb, -sg * nrm.x);\n"
"    float3 t2 = float3(b_onb, sg + nrm.y * nrm.y * a_onb, -nrm.y);\n"
"\n"
"    int i_start = find_cell_1d(x_nodes, p.ibar, orig.x);\n"
"    int j_start = find_cell_1d(y_nodes, p.jbar, orig.y);\n"
"    int k_start = find_cell_1d(z_nodes, p.kbar, orig.z);\n"
"\n"
"    uint sJ = p.nx_g, sK = p.nx_g * p.ny_g;\n"
"    float one_m_mu2 = 1.0f - mu_min * mu_min;\n"
"    const float two_pi = 6.2831853071795865f;\n"
"\n"
"    float local_sum = 0.0f;\n"
"    for (uint m = lid; m < p.n_rays; m += 256u) {\n"
"        uint m1 = m + 1u;\n"
"        float u1 = (float)(0x80000000u + m1 * 0xC13FA9A9u) * 2.3283064365386963e-10f;\n"
"        float u2 = (float)(0x80000000u + m1 * 0x91E10DA6u) * 2.3283064365386963e-10f;\n"
"        float cos_th = sqrt(fma(u1, one_m_mu2, mu_min * mu_min));\n"
"        float sin_th = sqrt(max(0.0f, 1.0f - cos_th * cos_th));\n"
"        float phi = two_pi * u2;\n"
"        float3 dir = normalize(sin_th * cos(phi) * t1 + sin_th * sin(phi) * t2 + cos_th * nrm);\n"
"\n"
"        int ci = i_start, cj = j_start, ck = k_start;\n"
"        float3 pos = orig;\n"
"        float I_ray = 0.0f;\n"
"        float T_ray = 1.0f;\n"
"        uint bounces = 0u;\n"
"        bool terminated = false;\n"
"        uint max_steps = 4u * (p.ibar + p.jbar + p.kbar) + 32u;\n"
"\n"
"        for (uint step_it = 0u; step_it < max_steps; ++step_it) {\n"
"            float tx = 1.0e30f, ty = 1.0e30f, tz = 1.0e30f;\n"
"            int sx = 0, sy = 0, sz = 0;\n"
"            if (dir.x > 1.0e-12f)       { sx =  1; tx = (x_nodes[ci]     - pos.x) / dir.x; }\n"
"            else if (dir.x < -1.0e-12f) { sx = -1; tx = (x_nodes[ci - 1] - pos.x) / dir.x; }\n"
"            if (dir.y > 1.0e-12f)       { sy =  1; ty = (y_nodes[cj]     - pos.y) / dir.y; }\n"
"            else if (dir.y < -1.0e-12f) { sy = -1; ty = (y_nodes[cj - 1] - pos.y) / dir.y; }\n"
"            if (dir.z > 1.0e-12f)       { sz =  1; tz = (z_nodes[ck]     - pos.z) / dir.z; }\n"
"            else if (dir.z < -1.0e-12f) { sz = -1; tz = (z_nodes[ck - 1] - pos.z) / dir.z; }\n"
"\n"
"            float ds;\n"
"            uint axis;\n"
"            int sgn;\n"
"            if (tx <= ty && tx <= tz)      { ds = max(0.0f, tx); axis = 0u; sgn = sx; }\n"
"            else if (ty <= tz)             { ds = max(0.0f, ty); axis = 1u; sgn = sy; }\n"
"            else                           { ds = max(0.0f, tz); axis = 2u; sgn = sz; }\n"
"\n"
"            uint gi = (uint)ci + (uint)cj * sJ + (uint)ck * sK;\n"
"            float kv = max(0.0f, extcoe[gi]);\n"
"            float sv = max(0.0f, rte_src[gi]) * p.rfpi;\n"
"            float tau = kv * ds;\n"
"            float att, emit;\n"
"            if (tau > 1.0e-4f) {\n"
"                att  = exp(-tau);\n"
"                emit = (sv / kv) * (1.0f - att);\n"
"            } else {\n"
"                att  = 1.0f - tau + 0.5f * tau * tau;\n"
"                emit = sv * ds * (1.0f - 0.5f * tau + (1.0f / 6.0f) * tau * tau);\n"
"            }\n"
"            I_ray = fma(T_ray, emit, I_ray);\n"
"            T_ray *= att;\n"
"            if (T_ray < 1.0e-5f) { terminated = true; break; }\n"
"\n"
"            pos += dir * ds;\n"
"\n"
"            int ni = ci + ((axis == 0u) ? sgn : 0);\n"
"            int nj = cj + ((axis == 1u) ? sgn : 0);\n"
"            int nk = ck + ((axis == 2u) ? sgn : 0);\n"
"\n"
"            bool hit = (ni < 1 || ni > (int)p.ibar || nj < 1 || nj > (int)p.jbar || nk < 1 || nk > (int)p.kbar);\n"
"            if (!hit) {\n"
"                uint ngi = (uint)ni + (uint)nj * sJ + (uint)nk * sK;\n"
"                int nic = cell_index[ngi];\n"
"                if (nic > 0 && cell_solid[nic] != 0) hit = true;\n"
"            }\n"
"            int cic = cell_index[gi];\n"
"            uint fslot = axis * 2u + ((sgn > 0) ? 1u : 0u);\n"
"            uint fidx = (cic > 0) ? ((uint)cic * 6u + fslot) : 0u;\n"
"            uchar bt = (cic > 0) ? face_btype[fidx] : (uchar)0;\n"
"            if (bt != 0) hit = true;\n"
"\n"
"            if (hit) {\n"
"                if (bt == 2 && bounces < 8u) {\n"
"                    if (axis == 0u) dir.x = -dir.x;\n"
"                    else if (axis == 1u) dir.y = -dir.y;\n"
"                    else dir.z = -dir.z;\n"
"                    bounces++;\n"
"                    continue;\n"
"                }\n"
"                float wil = (cic > 0 && bt != 0) ? face_il[fidx] : p.amb_il;\n"
"                if (bt == 3 && cic > 0) {\n"
"                    int nom = face_nom[fidx];\n"
"                    if (nom > 0) {\n"
"                        uint oslot = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);\n"
"                        if (oslot < p.max_out_rays) {\n"
"                            uint fb = oslot * 9u;\n"
"                            out_pkt_f[fb + 0u] = pos.x;\n"
"                            out_pkt_f[fb + 1u] = pos.y;\n"
"                            out_pkt_f[fb + 2u] = pos.z;\n"
"                            out_pkt_f[fb + 3u] = dir.x;\n"
"                            out_pkt_f[fb + 4u] = dir.y;\n"
"                            out_pkt_f[fb + 5u] = dir.z;\n"
"                            out_pkt_f[fb + 6u] = T_ray;\n"
"                            out_pkt_f[fb + 7u] = w_scale;\n"
"                            out_pkt_f[fb + 8u] = wil;\n"
"                            uint ib = oslot * 3u;\n"
"                            out_pkt_i[ib + 0u] = nom;\n"
"                            out_pkt_i[ib + 1u] = global_tgt;\n"
"                            out_pkt_i[ib + 2u] = (int)bounces;\n"
"                            terminated = true;\n"
"                            break;\n"
"                        }\n"
"                    }\n"
"                }\n"
"                I_ray = fma(T_ray, wil, I_ray);\n"
"                terminated = true;\n"
"                break;\n"
"            }\n"
"            ci = ni; cj = nj; ck = nk;\n"
"        }\n"
"        if (!terminated) I_ray = fma(T_ray, p.amb_il, I_ray);\n"
"        local_sum += I_ray;\n"
"    }\n"
"\n"
"    s_acc[lid] = local_sum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
"        if (lid < s) s_acc[lid] += s_acc[lid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (lid == 0u) {\n"
"        q_inc_out[tgid] = s_acc[0] * w_scale;\n"
"    }\n"
"}\n"
"\n"
"struct RaytraceContParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint n_in_rays;\n"
"    uint max_out_rays;\n"
"    uint is_last_hop;\n"
"    float rfpi;\n"
"    float amb_il;\n"
"};\n"
"\n"
"kernel void radi_raytrace_continue(\n"
"    device const float *in_pkt_f    [[buffer(0)]],\n"
"    device const int   *in_pkt_i    [[buffer(1)]],\n"
"    device const float *x_nodes     [[buffer(2)]],\n"
"    device const float *y_nodes     [[buffer(3)]],\n"
"    device const float *z_nodes     [[buffer(4)]],\n"
"    device const float *extcoe      [[buffer(5)]],\n"
"    device const float *rte_src     [[buffer(6)]],\n"
"    device const int   *cell_index  [[buffer(7)]],\n"
"    device const uchar *cell_solid  [[buffer(8)]],\n"
"    device const float *face_il     [[buffer(9)]],\n"
"    device const uchar *face_btype  [[buffer(10)]],\n"
"    device const int   *face_nom    [[buffer(11)]],\n"
"    device float       *out_contrib [[buffer(12)]],\n"
"    device float       *out_pkt_f   [[buffer(13)]],\n"
"    device int         *out_pkt_i   [[buffer(14)]],\n"
"    device atomic_uint *out_count   [[buffer(15)]],\n"
"    constant RaytraceContParams &p  [[buffer(16)]],\n"
"    uint gid                        [[thread_position_in_grid]])\n"
"{\n"
"    if (gid >= p.n_in_rays) return;\n"
"\n"
"    uint fb0 = gid * 9u;\n"
"    float3 pos = float3(in_pkt_f[fb0 + 0u], in_pkt_f[fb0 + 1u], in_pkt_f[fb0 + 2u]);\n"
"    float3 dir = normalize(float3(in_pkt_f[fb0 + 3u], in_pkt_f[fb0 + 4u], in_pkt_f[fb0 + 5u]));\n"
"    float T_ray   = in_pkt_f[fb0 + 6u];\n"
"    float w_scale = in_pkt_f[fb0 + 7u];\n"
"    float fb_il   = in_pkt_f[fb0 + 8u];\n"
"    int global_tgt = in_pkt_i[gid * 3u + 1u];\n"
"    uint bounces   = (uint)max(0, in_pkt_i[gid * 3u + 2u]);\n"
"\n"
"    // GPU-H15: Use local boundary cell widths (stretched-grid safe) & test entry face before advancing\n"
"    float dx_loc = min(x_nodes[1] - x_nodes[0], x_nodes[p.ibar] - x_nodes[p.ibar - 1u]);\n"
"    float dy_loc = min(y_nodes[1] - y_nodes[0], y_nodes[p.jbar] - y_nodes[p.jbar - 1u]);\n"
"    float dz_loc = min(z_nodes[1] - z_nodes[0], z_nodes[p.kbar] - z_nodes[p.kbar - 1u]);\n"
"    float min_h = max(1.0e-12f, min(dx_loc, min(dy_loc, dz_loc)));\n"
"    float eps = 1.0e-5f * min_h;\n"
"    float cpad = 1.0e-6f * min_h;\n"
"\n"
"    // Identify which boundary face the ray entered through to catch thin obstructions flush on the seam\n"
"    float d_xm = fabs(pos.x - x_nodes[0]),      d_xp = fabs(pos.x - x_nodes[p.ibar]);\n"
"    float d_ym = fabs(pos.y - y_nodes[0]),      d_yp = fabs(pos.y - y_nodes[p.jbar]);\n"
"    float d_zm = fabs(pos.z - z_nodes[0]),      d_zp = fabs(pos.z - z_nodes[p.kbar]);\n"
"    uint entry_fslot = 0u;\n"
"    float d_min_face = d_xm;\n"
"    if (d_xp < d_min_face) { d_min_face = d_xp; entry_fslot = 1u; }\n"
"    if (d_ym < d_min_face) { d_min_face = d_ym; entry_fslot = 2u; }\n"
"    if (d_yp < d_min_face) { d_min_face = d_yp; entry_fslot = 3u; }\n"
"    if (d_zm < d_min_face) { d_min_face = d_zm; entry_fslot = 4u; }\n"
"    if (d_zp < d_min_face) { d_min_face = d_zp; entry_fslot = 5u; }\n"
"\n"
"    pos += dir * eps;\n"
"    pos.x = clamp(pos.x, x_nodes[0] + cpad, x_nodes[p.ibar] - cpad);\n"
"    pos.y = clamp(pos.y, y_nodes[0] + cpad, y_nodes[p.jbar] - cpad);\n"
"    pos.z = clamp(pos.z, z_nodes[0] + cpad, z_nodes[p.kbar] - cpad);\n"
"\n"
"    int ci = find_cell_1d(x_nodes, p.ibar, pos.x);\n"
"    int cj = find_cell_1d(y_nodes, p.jbar, pos.y);\n"
"    int ck = find_cell_1d(z_nodes, p.kbar, pos.z);\n"
"\n"
"    uint sJ = p.nx_g, sK = p.nx_g * p.ny_g;\n"
"    uint gi0 = (uint)ci + (uint)cj * sJ + (uint)ck * sK;\n"
"    int ic0 = cell_index[gi0];\n"
"    if (ic0 > 0 && cell_solid[ic0] != 0) {\n"
"        // Entered a solid obstruction flush with the mesh interface\n"
"        out_contrib[gid] = (T_ray * fb_il) * w_scale;\n"
"        return;\n"
"    }\n"
"    // Check thin solid/open obstruction sitting directly on the entry seam face (GPU-H15)\n"
"    if (ic0 > 0 && d_min_face <= 1.0e-3f * min_h) {\n"
"        uint efidx = (uint)ic0 * 6u + entry_fslot;\n"
"        uchar ebt = face_btype[efidx];\n"
"        if (ebt == 4 || ebt == 1) {\n"
"            out_contrib[gid] = (T_ray * face_il[efidx]) * w_scale;\n"
"            return;\n"
"        }\n"
"    }\n"
"\n"
"    float I_rem = 0.0f;\n"
"    bool terminated = false;\n"
"    uint max_steps = 4u * (p.ibar + p.jbar + p.kbar) + 32u;\n"
"\n"
"    for (uint step_it = 0u; step_it < max_steps; ++step_it) {\n"
"        float tx = 1.0e30f, ty = 1.0e30f, tz = 1.0e30f;\n"
"        int sx = 0, sy = 0, sz = 0;\n"
"        if (dir.x > 1.0e-12f)       { sx =  1; tx = (x_nodes[ci]     - pos.x) / dir.x; }\n"
"        else if (dir.x < -1.0e-12f) { sx = -1; tx = (x_nodes[ci - 1] - pos.x) / dir.x; }\n"
"        if (dir.y > 1.0e-12f)       { sy =  1; ty = (y_nodes[cj]     - pos.y) / dir.y; }\n"
"        else if (dir.y < -1.0e-12f) { sy = -1; ty = (y_nodes[cj - 1] - pos.y) / dir.y; }\n"
"        if (dir.z > 1.0e-12f)       { sz =  1; tz = (z_nodes[ck]     - pos.z) / dir.z; }\n"
"        else if (dir.z < -1.0e-12f) { sz = -1; tz = (z_nodes[ck - 1] - pos.z) / dir.z; }\n"
"\n"
"        float ds;\n"
"        uint axis;\n"
"        int sgn;\n"
"        if (tx <= ty && tx <= tz)      { ds = max(0.0f, tx); axis = 0u; sgn = sx; }\n"
"        else if (ty <= tz)             { ds = max(0.0f, ty); axis = 1u; sgn = sy; }\n"
"        else                           { ds = max(0.0f, tz); axis = 2u; sgn = sz; }\n"
"\n"
"        uint gi = (uint)ci + (uint)cj * sJ + (uint)ck * sK;\n"
"        float kv = max(0.0f, extcoe[gi]);\n"
"        float sv = max(0.0f, rte_src[gi]) * p.rfpi;\n"
"        float tau = kv * ds;\n"
"        float att, emit;\n"
"        if (tau > 1.0e-4f) {\n"
"            att  = exp(-tau);\n"
"            emit = (sv / kv) * (1.0f - att);\n"
"        } else {\n"
"            att  = 1.0f - tau + 0.5f * tau * tau;\n"
"            emit = sv * ds * (1.0f - 0.5f * tau + (1.0f / 6.0f) * tau * tau);\n"
"        }\n"
"        I_rem = fma(T_ray, emit, I_rem);\n"
"        T_ray *= att;\n"
"        if (T_ray < 1.0e-5f) { terminated = true; break; }\n"
"\n"
"        pos += dir * ds;\n"
"\n"
"        int ni = ci + ((axis == 0u) ? sgn : 0);\n"
"        int nj = cj + ((axis == 1u) ? sgn : 0);\n"
"        int nk = ck + ((axis == 2u) ? sgn : 0);\n"
"\n"
"        bool hit = (ni < 1 || ni > (int)p.ibar || nj < 1 || nj > (int)p.jbar || nk < 1 || nk > (int)p.kbar);\n"
"        if (!hit) {\n"
"            uint ngi = (uint)ni + (uint)nj * sJ + (uint)nk * sK;\n"
"            int nic = cell_index[ngi];\n"
"            if (nic > 0 && cell_solid[nic] != 0) hit = true;\n"
"        }\n"
"        int cic = cell_index[gi];\n"
"        uint fslot = axis * 2u + ((sgn > 0) ? 1u : 0u);\n"
"        uint fidx = (cic > 0) ? ((uint)cic * 6u + fslot) : 0u;\n"
"        uchar bt = (cic > 0) ? face_btype[fidx] : (uchar)0;\n"
"        if (bt != 0) hit = true;\n"
"\n"
"        if (hit) {\n"
"            if (bt == 2 && bounces < 8u) {\n"
"                if (axis == 0u) dir.x = -dir.x;\n"
"                else if (axis == 1u) dir.y = -dir.y;\n"
"                else dir.z = -dir.z;\n"
"                bounces++;\n"
"                continue;\n"
"            }\n"
"            float wil = (cic > 0 && bt != 0) ? face_il[fidx] : p.amb_il;\n"
"            if (bt == 3 && cic > 0 && p.is_last_hop == 0u) {\n"
"                int nom = face_nom[fidx];\n"
"                if (nom > 0) {\n"
"                    uint oslot = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);\n"
"                    if (oslot < p.max_out_rays) {\n"
"                        uint fb = oslot * 9u;\n"
"                        out_pkt_f[fb + 0u] = pos.x;\n"
"                        out_pkt_f[fb + 1u] = pos.y;\n"
"                        out_pkt_f[fb + 2u] = pos.z;\n"
"                        out_pkt_f[fb + 3u] = dir.x;\n"
"                        out_pkt_f[fb + 4u] = dir.y;\n"
"                        out_pkt_f[fb + 5u] = dir.z;\n"
"                        out_pkt_f[fb + 6u] = T_ray;\n"
"                        out_pkt_f[fb + 7u] = w_scale;\n"
"                        out_pkt_f[fb + 8u] = wil;\n"
"                        uint ib = oslot * 3u;\n"
"                        out_pkt_i[ib + 0u] = nom;\n"
"                        out_pkt_i[ib + 1u] = global_tgt;\n"
"                        out_pkt_i[ib + 2u] = (int)bounces;\n"
"                        terminated = true;\n"
"                        break;\n"
"                    }\n"
"                }\n"
"            }\n"
"            I_rem = fma(T_ray, wil, I_rem);\n"
"            terminated = true;\n"
"            break;\n"
"        }\n"
"        ci = ni; cj = nj; ck = nk;\n"
"    }\n"
"    if (!terminated) I_rem = fma(T_ray, fb_il, I_rem);\n"
"    out_contrib[gid] = I_rem * w_scale;\n"
"}\n"
"\n"
"// ------------------------------------------------------------------------\n"
"// 5. Resident-Step VELOCITY_PREDICTOR, VELOCITY_CORRECTOR, and KRES\n"
"// ------------------------------------------------------------------------\n"
"struct VeloStepParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint nx_u, ny_v, nz_w;\n"
"    float dt;\n"
"};\n"
"\n"
"kernel void velo_step_pred(\n"
"    device const float *u_in  [[buffer(0)]],\n"
"    device const float *v_in  [[buffer(1)]],\n"
"    device const float *w_in  [[buffer(2)]],\n"
"    device const float *fvx   [[buffer(3)]],\n"
"    device const float *fvy   [[buffer(4)]],\n"
"    device const float *fvz   [[buffer(5)]],\n"
"    device const float *h_arr [[buffer(6)]],\n"
"    device const float *rdxn  [[buffer(7)]],\n"
"    device const float *rdyn  [[buffer(8)]],\n"
"    device const float *rdzn  [[buffer(9)]],\n"
"    device float *us_out      [[buffer(10)]],\n"
"    device float *vs_out      [[buffer(11)]],\n"
"    device float *ws_out      [[buffer(12)]],\n"
"    constant VeloStepParams &p [[buffer(13)]],\n"
"    uint3 gid                 [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    if (J >= 1u && K >= 1u) {\n"
"        uint ui = (I + 1u) + J * p.nx_u + K * (p.nx_u * p.ny_g);\n"
"        us_out[ui] = u_in[ui] - p.dt * (fvx[gi] + rdxn[I] * (h_arr[gi + 1u] - h_arr[gi]));\n"
"    }\n"
"    if (I >= 1u && K >= 1u) {\n"
"        uint vi = I + (J + 1u) * p.nx_g + K * (p.nx_g * p.ny_v);\n"
"        vs_out[vi] = v_in[vi] - p.dt * (fvy[gi] + rdyn[J] * (h_arr[gi + sJ_g] - h_arr[gi]));\n"
"    }\n"
"    if (I >= 1u && J >= 1u) {\n"
"        uint wi = I + J * p.nx_g + (K + 1u) * sK_g;\n"
"        ws_out[wi] = w_in[wi] - p.dt * (fvz[gi] + rdzn[K] * (h_arr[gi + sK_g] - h_arr[gi]));\n"
"    }\n"
"}\n"
"\n"
"kernel void velo_step_corr(\n"
"    device float *u_io        [[buffer(0)]],\n"
"    device float *v_io        [[buffer(1)]],\n"
"    device float *w_io        [[buffer(2)]],\n"
"    device const float *us_in [[buffer(3)]],\n"
"    device const float *vs_in [[buffer(4)]],\n"
"    device const float *ws_in [[buffer(5)]],\n"
"    device const float *fvx   [[buffer(6)]],\n"
"    device const float *fvy   [[buffer(7)]],\n"
"    device const float *fvz   [[buffer(8)]],\n"
"    device const float *hs    [[buffer(9)]],\n"
"    device const float *rdxn  [[buffer(10)]],\n"
"    device const float *rdyn  [[buffer(11)]],\n"
"    device const float *rdzn  [[buffer(12)]],\n"
"    constant VeloStepParams &p [[buffer(13)]],\n"
"    uint3 gid                 [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    if (J >= 1u && K >= 1u) {\n"
"        uint ui = (I + 1u) + J * p.nx_u + K * (p.nx_u * p.ny_g);\n"
"        u_io[ui] = 0.5f * (u_io[ui] + us_in[ui] - p.dt * (fvx[gi] + rdxn[I] * (hs[gi + 1u] - hs[gi])));\n"
"    }\n"
"    if (I >= 1u && K >= 1u) {\n"
"        uint vi = I + (J + 1u) * p.nx_g + K * (p.nx_g * p.ny_v);\n"
"        v_io[vi] = 0.5f * (v_io[vi] + vs_in[vi] - p.dt * (fvy[gi] + rdyn[J] * (hs[gi + sJ_g] - hs[gi])));\n"
"    }\n"
"    if (I >= 1u && J >= 1u) {\n"
"        uint wi = I + J * p.nx_g + (K + 1u) * sK_g;\n"
"        w_io[wi] = 0.5f * (w_io[wi] + ws_in[wi] - p.dt * (fvz[gi] + rdzn[K] * (hs[gi + sK_g] - hs[gi])));\n"
"    }\n"
"}\n"
"\n"
"kernel void velo_kres_only(\n"
"    device const float *u_vel [[buffer(0)]],\n"
"    device const float *v_vel [[buffer(1)]],\n"
"    device const float *w_vel [[buffer(2)]],\n"
"    device float *kres_out    [[buffer(3)]],\n"
"    constant VeloStepParams &p [[buffer(4)]],\n"
"    uint3 gid                 [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uint ui = (I + 1u) + J * p.nx_u + K * (p.nx_u * p.ny_g);\n"
"    uint vi = I + (J + 1u) * p.nx_g + K * (p.nx_g * p.ny_v);\n"
"    uint wi = I + J * p.nx_g + (K + 1u) * sK_g;\n"
"    float uc = 0.5f * (u_vel[ui] + u_vel[ui - 1u]);\n"
"    float vc = 0.5f * (v_vel[vi] + v_vel[vi - p.nx_g]);\n"
"    float wc = 0.5f * (w_vel[wi] + w_vel[wi - sK_g]);\n"
"    kres_out[gi] = 0.5f * (uc * uc + vc * vc + wc * wc);\n"
"}\n";

// ============================================================================
// 2. Global Pipeline State Initialization
// ============================================================================

static int g_ext_init_ok = 0;

static id<MTLComputePipelineState> g_pso_wsgg_band = nil;
static id<MTLComputePipelineState> g_pso_gray_kappa = nil;
static id<MTLComputePipelineState> g_pso_wale_vreman = nil;
static id<MTLComputePipelineState> g_pso_ds_init = nil;
static id<MTLComputePipelineState> g_pso_ds_ex2g_x = nil;
static id<MTLComputePipelineState> g_pso_ds_ex2g_y = nil;
static id<MTLComputePipelineState> g_pso_ds_ex2g_z = nil;
static id<MTLComputePipelineState> g_pso_ds_tf_x = nil;
static id<MTLComputePipelineState> g_pso_ds_tf_y = nil;
static id<MTLComputePipelineState> g_pso_ds_tf_z = nil;
static id<MTLComputePipelineState> g_pso_ds_beta_ruu = nil;
static id<MTLComputePipelineState> g_pso_ds_ml_mm = nil;
static id<MTLComputePipelineState> g_pso_ds_csd2 = nil;
static id<MTLComputePipelineState> g_pso_ht3d_cn = nil;
static id<MTLComputePipelineState> g_pso_ht3d_exch = nil;
static id<MTLComputePipelineState> g_pso_raytrace = nil;
static id<MTLComputePipelineState> g_pso_raytrace_mm = nil;
static id<MTLComputePipelineState> g_pso_raytrace_cont = nil;
static id<MTLComputePipelineState> g_pso_velo_pred = nil;
static id<MTLComputePipelineState> g_pso_velo_corr = nil;
static id<MTLComputePipelineState> g_pso_velo_kres = nil;

static int ensure_ext_pipelines(void) {
    static dispatch_once_t ext_once;
    dispatch_once(&ext_once, ^{
        if (!fds_metal_ensure_ready()) return;
        id<MTLDevice> dev = fds_metal_get_device();
        if (!dev) return;
        fenv_t saved; feholdexcept(&saved);
        @autoreleasepool {
            NSError *err = nil;
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            fds_metal_set_math_mode(opts, 0);
            NSString *src = [NSString stringWithUTF8String:kExtPhysicsMSL];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "[FDS Metal Ext] MSL compile error: %s\n",
                        err ? [[err localizedDescription] UTF8String] : "unknown");
            } else {
                const char *ext_srcs[1] = { kExtPhysicsMSL };
                id ext_arch = fds_metal_archive_open(dev, "ext", ext_srcs, 1, 0);
                #define MKPSO(var, name) do { \
                    var = fds_metal_make_pso_cached(dev, lib, @name, ext_arch, &err); \
                    if (!var) { fprintf(stderr, "[FDS Metal Ext] PSO error %s: %s\n", name, err ? [[err localizedDescription] UTF8String] : "?"); goto ext_fail; } \
                } while (0)

                MKPSO(g_pso_wsgg_band,   "radi_wsgg_band");
                MKPSO(g_pso_gray_kappa,  "radi_gray_kappa_kfst4");
                MKPSO(g_pso_wale_vreman, "velo_wale_vreman_kres");
                MKPSO(g_pso_ds_init,     "dynsmag_init_fields");
                MKPSO(g_pso_ds_ex2g_x,   "dynsmag_ex2g_x");
                MKPSO(g_pso_ds_ex2g_y,   "dynsmag_ex2g_y");
                MKPSO(g_pso_ds_ex2g_z,   "dynsmag_ex2g_z");
                MKPSO(g_pso_ds_tf_x,     "dynsmag_tf_x");
                MKPSO(g_pso_ds_tf_y,     "dynsmag_tf_y");
                MKPSO(g_pso_ds_tf_z,     "dynsmag_tf_z");
                MKPSO(g_pso_ds_beta_ruu, "dynsmag_beta_and_ruu");
                MKPSO(g_pso_ds_ml_mm,    "dynsmag_ml_mm");
                MKPSO(g_pso_ds_csd2,     "dynsmag_csd2");
                MKPSO(g_pso_ht3d_cn,     "ht3d_crank_nicolson");
                MKPSO(g_pso_ht3d_exch,   "ht3d_exchange_csr");
                MKPSO(g_pso_raytrace,      "radi_raytrace_qmc");
                MKPSO(g_pso_raytrace_mm,   "radi_raytrace_qmc_mm");
                MKPSO(g_pso_raytrace_cont, "radi_raytrace_continue");
                MKPSO(g_pso_velo_pred,   "velo_step_pred");
                MKPSO(g_pso_velo_corr,   "velo_step_corr");
                MKPSO(g_pso_velo_kres,   "velo_kres_only");
                #undef MKPSO
                g_ext_init_ok = 1;
            ext_fail:
                fds_metal_archive_finish(ext_arch);
            }
        }
        fesetenv(&saved);
    });
    return g_ext_init_ok;
}

#define ALLOC_SH(ptr, buf, type, count) do { \
    size_t cnt_ = ((size_t)(count) > 0) ? (size_t)(count) : 1UL; \
    size_t sz_ = 0; \
    (ptr) = (type *)fds_metal_shared_alloc(cnt_ * sizeof(type), &sz_); \
    (buf) = fds_metal_wrap_shared_buf((ptr), sz_); \
} while (0)

#define FREE_SH(ptr, buf) do { (buf) = nil; free(ptr); (ptr) = NULL; } while (0)

// ============================================================================
// 3. Feature 1: RADI_KAPPA (5-Band WSGG + Gray RadCal)
// ============================================================================

typedef struct {
    int ready;
    int ibar, jbar, kbar, n_tracked, n_pzone;
    size_t n_pad, n_reg, n_cells, n_tgs;

    float *zz;        id<MTLBuffer> buf_zz;
    float *tmp;       id<MTLBuffer> buf_tmp;
    float *rsum;      id<MTLBuffer> buf_rsum;
    float *rho;       id<MTLBuffer> buf_rho;
    float *h_arr;     id<MTLBuffer> buf_h;
    float *kres;      id<MTLBuffer> buf_kres;
    float *pbar;      id<MTLBuffer> buf_pbar;
    int   *pzone;     id<MTLBuffer> buf_pzone;
    float *chi_r;     id<MTLBuffer> buf_chi_r;
    float *q_arr;     id<MTLBuffer> buf_q;
    float *uiid_b;    id<MTLBuffer> buf_uiid_b;
    float *alpha_cc;  id<MTLBuffer> buf_alpha_cc;
    float *z2y_vecs;  id<MTLBuffer> buf_z2y_vecs;
    float *geom1d;    id<MTLBuffer> buf_geom1d;
    float *kappa;     id<MTLBuffer> buf_kappa;
    float *kfst4;     id<MTLBuffer> buf_kfst4;
    float *tg_sums;   id<MTLBuffer> buf_tg_sums; // float2 * n_tgs
} RadiKappaMeshCache;

static RadiKappaMeshCache **g_rk_cache = NULL;
static int g_rk_cap = 0;
static pthread_mutex_t g_rk_lock = PTHREAD_MUTEX_INITIALIZER;

static void free_rk_cache(RadiKappaMeshCache *c) {
    if (!c) return;
    FREE_SH(c->zz, c->buf_zz);
    FREE_SH(c->tmp, c->buf_tmp);
    FREE_SH(c->rsum, c->buf_rsum);
    FREE_SH(c->rho, c->buf_rho);
    FREE_SH(c->h_arr, c->buf_h);
    FREE_SH(c->kres, c->buf_kres);
    FREE_SH(c->pbar, c->buf_pbar);
    FREE_SH(c->pzone, c->buf_pzone);
    FREE_SH(c->chi_r, c->buf_chi_r);
    FREE_SH(c->q_arr, c->buf_q);
    FREE_SH(c->uiid_b, c->buf_uiid_b);
    FREE_SH(c->alpha_cc, c->buf_alpha_cc);
    FREE_SH(c->z2y_vecs, c->buf_z2y_vecs);
    FREE_SH(c->geom1d, c->buf_geom1d);
    FREE_SH(c->kappa, c->buf_kappa);
    FREE_SH(c->kfst4, c->buf_kfst4);
    FREE_SH(c->tg_sums, c->buf_tg_sums);
    c->ready = 0;
}

static RadiKappaMeshCache *get_rk_cache(int nm, int ibar, int jbar, int kbar, int n_tracked, int n_pzone) {
    if (nm < 0) return NULL;
    pthread_mutex_lock(&g_rk_lock);
    if (nm >= g_rk_cap) {
        int nc = (nm + 8 > g_rk_cap * 2) ? (nm + 8) : (g_rk_cap * 2);
        RadiKappaMeshCache **arr = (RadiKappaMeshCache **)calloc((size_t)nc, sizeof(RadiKappaMeshCache *));
        if (g_rk_cache) {
            memcpy(arr, g_rk_cache, (size_t)g_rk_cap * sizeof(RadiKappaMeshCache *));
            free(g_rk_cache);
        }
        g_rk_cache = arr;
        g_rk_cap = nc;
    }
    if (!g_rk_cache[nm]) g_rk_cache[nm] = (RadiKappaMeshCache *)calloc(1, sizeof(RadiKappaMeshCache));
    RadiKappaMeshCache *c = g_rk_cache[nm];
    if (!c->ready || c->ibar != ibar || c->jbar != jbar || c->kbar != kbar ||
        c->n_tracked != n_tracked || c->n_pzone < n_pzone) {
        fenv_t saved; feholdexcept(&saved);
        @autoreleasepool {
            free_rk_cache(c);
            int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
            int nx_p = ibar + 4, ny_p = jbar + 4, nz_p = kbar + 4;
            c->ibar = ibar; c->jbar = jbar; c->kbar = kbar;
            c->n_tracked = n_tracked; c->n_pzone = n_pzone;
            c->n_pad   = (size_t)nx_p * (size_t)ny_p * (size_t)nz_p;
            c->n_reg   = (size_t)nx_g * (size_t)ny_g * (size_t)nz_g;
            c->n_cells = (size_t)ibar * (size_t)jbar * (size_t)kbar;
            c->n_tgs   = (c->n_cells + 255UL) / 256UL;

            ALLOC_SH(c->zz,       c->buf_zz,       float, c->n_pad * (size_t)n_tracked);
            ALLOC_SH(c->tmp,      c->buf_tmp,      float, c->n_pad);
            ALLOC_SH(c->rsum,     c->buf_rsum,     float, c->n_reg);
            ALLOC_SH(c->rho,      c->buf_rho,      float, c->n_pad);
            ALLOC_SH(c->h_arr,    c->buf_h,        float, c->n_reg);
            ALLOC_SH(c->kres,     c->buf_kres,     float, c->n_reg);
            ALLOC_SH(c->pbar,     c->buf_pbar,     float, (size_t)nz_g * (size_t)(n_pzone + 1));
            ALLOC_SH(c->pzone,    c->buf_pzone,    int,   c->n_reg);
            ALLOC_SH(c->chi_r,    c->buf_chi_r,    float, c->n_reg);
            ALLOC_SH(c->q_arr,    c->buf_q,        float, c->n_reg);
            ALLOC_SH(c->uiid_b,   c->buf_uiid_b,   float, c->n_reg);
            ALLOC_SH(c->alpha_cc, c->buf_alpha_cc, float, c->n_cells);
            ALLOC_SH(c->z2y_vecs, c->buf_z2y_vecs, float, 3UL * (size_t)n_tracked);
            ALLOC_SH(c->geom1d,   c->buf_geom1d,   float, (size_t)(ibar + 1 + nx_g + ny_g + nz_g));
            ALLOC_SH(c->kappa,    c->buf_kappa,    float, c->n_reg);
            ALLOC_SH(c->kfst4,    c->buf_kfst4,    float, c->n_reg);
            ALLOC_SH(c->tg_sums,  c->buf_tg_sums,  float, 2UL * c->n_tgs);
            c->ready = 1;
        }
        fesetenv(&saved);
    }
    pthread_mutex_unlock(&g_rk_lock);
    return c;
}

int fds_apple_radi_wsgg_band(
    int nm, int ibar, int jbar, int kbar, int n_tracked,
    int ibnd, int upload_state, int n_pzone, int do_corr,
    double four_sigma, double p_stp, double qr_clip, double corr_fac,
    double rcon_h2o, double rcon_co2,
    const double *z2y_h2o64, const double *z2y_co264, const double *z2y_soot64,
    const double *r_cyl64, const double *dx64, const double *dy64, const double *dz64,
    const float *alpha_cc_in,
    const double *zz64, const double *tmp64, const double *rsum64, const double *rho64,
    const double *h64, const double *kres64, const double *pbar64, const int *pzone_in,
    const double *chi_r64, const double *q64, const double *uiid_band64,
    double *kappa_gas64, double *kfst4_gas64, double *rad_q_sum_out, double *kfst4_sum_out)
{
    if (!ensure_ext_pipelines()) return 0;
    if (ibnd < 1 || ibnd > 5 || n_tracked <= 0) return 0;
    RadiKappaMeshCache *c = get_rk_cache(nm, ibar, jbar, kbar, n_tracked, n_pzone);
    if (!c || !c->ready) return 0;

    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    int nx_p = ibar + 4, ny_p = jbar + 4, nz_p = kbar + 4;

    if (upload_state) {
        fds_metal_fast_f64_to_f32(zz64,    c->zz,    c->n_pad * (size_t)n_tracked);
        fds_metal_fast_f64_to_f32(tmp64,   c->tmp,   c->n_pad);
        fds_metal_fast_f64_to_f32(rsum64,  c->rsum,  c->n_reg);
        fds_metal_fast_f64_to_f32(rho64,   c->rho,   c->n_pad);
        fds_metal_fast_f64_to_f32(h64,     c->h_arr, c->n_reg);
        fds_metal_fast_f64_to_f32(kres64,  c->kres,  c->n_reg);
        fds_metal_fast_f64_to_f32(pbar64,  c->pbar,  (size_t)nz_g * (size_t)(n_pzone + 1));
        memcpy(c->pzone,    pzone_in,    c->n_reg * sizeof(int));
        fds_metal_fast_f64_to_f32(chi_r64, c->chi_r, c->n_reg);
        fds_metal_fast_f64_to_f32(q64,     c->q_arr, c->n_reg);
        memcpy(c->alpha_cc, alpha_cc_in, c->n_cells * sizeof(float));
        for (int m = 0; m < n_tracked; ++m) {
            c->z2y_vecs[m]               = (float)z2y_h2o64[m];
            c->z2y_vecs[n_tracked + m]   = (float)z2y_co264[m];
            c->z2y_vecs[2*n_tracked + m] = (float)z2y_soot64[m];
        }
        int off = 0;
        for (int i = 0; i <= ibar; ++i) c->geom1d[off++] = (float)r_cyl64[i];
        for (int i = 0; i < nx_g; ++i)  c->geom1d[off++] = (float)dx64[i];
        for (int j = 0; j < ny_g; ++j)  c->geom1d[off++] = (float)dy64[j];
        for (int k = 0; k < nz_g; ++k)  c->geom1d[off++] = (float)dz64[k];
    }

    fds_metal_fast_f64_to_f32(uiid_band64, c->uiid_b, c->n_reg);
    memset(c->kappa, 0, c->n_reg * sizeof(float));
    memset(c->kfst4, 0, c->n_reg * sizeof(float));

    struct {
        uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, nx_p, ny_p, nz_p;
        uint32_t n_tracked, ibnd0, n_pzone, do_corr;
        float four_sigma, inv_p_stp, qr_clip, corr_fac, rcon_h2o, rcon_co2;
        uint32_t n_cells;
    } wp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)nx_g, (uint32_t)ny_g, (uint32_t)nz_g,
        (uint32_t)nx_p, (uint32_t)ny_p, (uint32_t)nz_p,
        (uint32_t)n_tracked, (uint32_t)(ibnd - 1), (uint32_t)n_pzone, (uint32_t)(do_corr ? 1 : 0),
        (float)four_sigma, (float)(1.0 / p_stp), (float)qr_clip, (float)corr_fac,
        (float)rcon_h2o, (float)rcon_co2, (uint32_t)c->n_cells
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_wsgg_band];
        [enc setBuffer:c->buf_zz       offset:0 atIndex:0];
        [enc setBuffer:c->buf_tmp      offset:0 atIndex:1];
        [enc setBuffer:c->buf_rsum     offset:0 atIndex:2];
        [enc setBuffer:c->buf_rho      offset:0 atIndex:3];
        [enc setBuffer:c->buf_h        offset:0 atIndex:4];
        [enc setBuffer:c->buf_kres     offset:0 atIndex:5];
        [enc setBuffer:c->buf_pbar     offset:0 atIndex:6];
        [enc setBuffer:c->buf_pzone    offset:0 atIndex:7];
        [enc setBuffer:c->buf_chi_r    offset:0 atIndex:8];
        [enc setBuffer:c->buf_q        offset:0 atIndex:9];
        [enc setBuffer:c->buf_uiid_b   offset:0 atIndex:10];
        [enc setBuffer:c->buf_alpha_cc offset:0 atIndex:11];
        [enc setBuffer:c->buf_z2y_vecs offset:0 atIndex:12];
        [enc setBuffer:c->buf_geom1d   offset:0 atIndex:13];
        [enc setBuffer:c->buf_kappa    offset:0 atIndex:14];
        [enc setBuffer:c->buf_kfst4    offset:0 atIndex:15];
        [enc setBuffer:c->buf_tg_sums  offset:0 atIndex:16];
        [enc setBytes:&wp length:sizeof(wp) atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fds_metal_fast_f32_to_f64(c->kappa, kappa_gas64, c->n_reg);
    fds_metal_fast_f32_to_f64(c->kfst4, kfst4_gas64, c->n_reg);

    double rq_sum = 0.0, kf_sum = 0.0;
    for (size_t t = 0; t < c->n_tgs; ++t) {
        rq_sum += (double)c->tg_sums[2UL * t + 0UL];
        kf_sum += (double)c->tg_sums[2UL * t + 1UL];
    }
    *rad_q_sum_out = rq_sum;
    *kfst4_sum_out = kf_sum;
    return 1;
}

// Gray-gas RadCal table cache
typedef struct {
    int ready;
    int n_tracked, n_species, n_radcal, n_kappa_x, n_kappa_t;
    float *z2y;         id<MTLBuffer> buf_z2y;
    float *y2radcal;    id<MTLBuffer> buf_y2radcal;
    float *kappa_cond;  id<MTLBuffer> buf_kappa_cond;
    float *mwr_z;       id<MTLBuffer> buf_mwr_z;
    int   *radcal_idx;  id<MTLBuffer> buf_radcal_idx;
    float *radcal_tab;  id<MTLBuffer> buf_radcal_tab;
} GrayRadCalCache;

static GrayRadCalCache g_gray_tab = {0};

int fds_apple_radi_gray_upload_tables(
    int n_tracked, int n_species, int n_radcal, int n_kappa_x, int n_kappa_t,
    const double *z2y64, const double *y2radcal64, const double *kappa_cond64,
    const double *mwr_z64, const int *radcal_idx_in, const double *radcal_tab64)
{
    if (!ensure_ext_pipelines()) return 0;
    if (n_tracked <= 0 || n_tracked > 16 || n_species <= 0 || n_species > 32) return 0;
    if (n_radcal < 0 || n_radcal > 16) return 0;

    pthread_mutex_lock(&g_rk_lock);
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        FREE_SH(g_gray_tab.z2y,        g_gray_tab.buf_z2y);
        FREE_SH(g_gray_tab.y2radcal,   g_gray_tab.buf_y2radcal);
        FREE_SH(g_gray_tab.kappa_cond, g_gray_tab.buf_kappa_cond);
        FREE_SH(g_gray_tab.mwr_z,      g_gray_tab.buf_mwr_z);
        FREE_SH(g_gray_tab.radcal_idx, g_gray_tab.buf_radcal_idx);
        FREE_SH(g_gray_tab.radcal_tab, g_gray_tab.buf_radcal_tab);

        ALLOC_SH(g_gray_tab.z2y,        g_gray_tab.buf_z2y,        float, (size_t)n_species * (size_t)n_tracked);
        ALLOC_SH(g_gray_tab.y2radcal,   g_gray_tab.buf_y2radcal,   float, (size_t)(n_radcal > 0 ? n_radcal : 1) * (size_t)n_species);
        ALLOC_SH(g_gray_tab.kappa_cond, g_gray_tab.buf_kappa_cond, float, (size_t)n_tracked);
        ALLOC_SH(g_gray_tab.mwr_z,      g_gray_tab.buf_mwr_z,      float, (size_t)n_tracked);
        ALLOC_SH(g_gray_tab.radcal_idx, g_gray_tab.buf_radcal_idx, int,   (size_t)(n_radcal > 0 ? n_radcal : 1));
        size_t tab_n = (n_radcal > 0) ? ((size_t)n_radcal * (size_t)(n_kappa_x + 1) * (size_t)(n_kappa_t + 1)) : 1UL;
        ALLOC_SH(g_gray_tab.radcal_tab, g_gray_tab.buf_radcal_tab, float, tab_n);

        // Fortran Z2Y(1:N_SPECIES, 1:N_TRACKED) is col-major; store row-major [s * n_tracked + m]
        for (int s = 0; s < n_species; ++s) {
            for (int m = 0; m < n_tracked; ++m) {
                g_gray_tab.z2y[s * n_tracked + m] = (float)z2y64[s + m * n_species];
            }
        }
        // Fortran Y2RADCAL_SPECIES(1:N_RADCAL, 1:N_SPECIES) col-major -> row-major [n * n_species + s]
        for (int n = 0; n < n_radcal; ++n) {
            for (int s = 0; s < n_species; ++s) {
                g_gray_tab.y2radcal[n * n_species + s] = (float)y2radcal64[n + s * n_radcal];
            }
            g_gray_tab.radcal_idx[n] = radcal_idx_in[n];
        }
        for (int m = 0; m < n_tracked; ++m) {
            g_gray_tab.kappa_cond[m] = kappa_cond64 ? (float)kappa_cond64[m] : 0.0f;
            g_gray_tab.mwr_z[m]      = mwr_z64 ? (float)mwr_z64[m] : 0.0f;
        }
        if (n_radcal > 0) {
            // Fortran RADCAL_SPECIES2KAPPA(1:N_RADCAL, 0:N_KAPPA_X, 0:N_KAPPA_T, 1)
            // is ALREADY contiguous in [n + lx*n_radcal + tyy*(n_kappa_x+1)*n_radcal]!
            fds_metal_fast_f64_to_f32(radcal_tab64, g_gray_tab.radcal_tab, tab_n);
        }
        g_gray_tab.n_tracked = n_tracked;
        g_gray_tab.n_species = n_species;
        g_gray_tab.n_radcal  = n_radcal;
        g_gray_tab.n_kappa_x = n_kappa_x;
        g_gray_tab.n_kappa_t = n_kappa_t;
        g_gray_tab.ready     = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_rk_lock);
    return 1;
}

int fds_apple_radi_gray_kappa_kfst4(
    int nm, int ibar, int jbar, int kbar,
    int do_corr, int use_kappa0, double kappa0,
    double rtmpmin, double tyy_fac,
    double kappa_c_min, double log_kappa_c_fac,
    double kappa_x_min, double log_kappa_x_fac,
    double four_sigma, double qr_clip, double corr_fac,
    const double *r_cyl64, const double *dx64, const double *dy64, const double *dz64,
    const float *alpha_cc_in,
    const double *zz64, const double *tmp64, const double *chi_r64, const double *q64, const double *uii64,
    double *kappa_gas64, double *kfst4_gas64, double *rad_q_sum_out, double *kfst4_sum_out)
{
    if (!ensure_ext_pipelines() || !g_gray_tab.ready) return 0;
    RadiKappaMeshCache *c = get_rk_cache(nm, ibar, jbar, kbar, g_gray_tab.n_tracked, 1);
    if (!c || !c->ready) return 0;

    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    int nx_p = ibar + 4, ny_p = jbar + 4, nz_p = kbar + 4;

    if (!use_kappa0 && g_gray_tab.n_radcal > 0) {
        fds_metal_fast_f64_to_f32(zz64, c->zz, c->n_pad * (size_t)g_gray_tab.n_tracked);
    }
    fds_metal_fast_f64_to_f32(tmp64,   c->tmp,    c->n_pad);
    fds_metal_fast_f64_to_f32(chi_r64, c->chi_r,  c->n_reg);
    fds_metal_fast_f64_to_f32(q64,     c->q_arr,  c->n_reg);
    fds_metal_fast_f64_to_f32(uii64,   c->uiid_b, c->n_reg);
    memcpy(c->alpha_cc, alpha_cc_in, c->n_cells * sizeof(float));

    int off = 0;
    for (int i = 0; i <= ibar; ++i) c->geom1d[off++] = (float)r_cyl64[i];
    for (int i = 0; i < nx_g; ++i)  c->geom1d[off++] = (float)dx64[i];
    for (int j = 0; j < ny_g; ++j)  c->geom1d[off++] = (float)dy64[j];
    for (int k = 0; k < nz_g; ++k)  c->geom1d[off++] = (float)dz64[k];

    if (use_kappa0) {
        float k0f = (float)kappa0;
        for (size_t idx = 0; idx < c->n_reg; ++idx) c->kappa[idx] = k0f;
    } else {
        fds_metal_fast_f64_to_f32(kappa_gas64, c->kappa, c->n_reg);
    }
    memset(c->kfst4, 0, c->n_reg * sizeof(float));

    struct {
        uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, nx_p, ny_p, nz_p;
        uint32_t n_tracked, n_species, n_radcal, n_kappa_x, n_kappa_t;
        uint32_t do_corr, use_kappa0;
        float kappa0, rtmpmin, tyy_fac;
        float kappa_c_min, inv_log_kc, kappa_x_min, inv_log_kx;
        float four_sigma, qr_clip, corr_fac;
        uint32_t n_cells;
    } gp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)nx_g, (uint32_t)ny_g, (uint32_t)nz_g,
        (uint32_t)nx_p, (uint32_t)ny_p, (uint32_t)nz_p,
        (uint32_t)g_gray_tab.n_tracked, (uint32_t)g_gray_tab.n_species, (uint32_t)g_gray_tab.n_radcal,
        (uint32_t)g_gray_tab.n_kappa_x, (uint32_t)g_gray_tab.n_kappa_t,
        (uint32_t)(do_corr ? 1 : 0), (uint32_t)(use_kappa0 ? 1 : 0),
        (float)kappa0, (float)rtmpmin, (float)tyy_fac,
        (float)kappa_c_min, (float)(fabs(log_kappa_c_fac) > 1e-30 ? 1.0 / log_kappa_c_fac : 0.0),
        (float)kappa_x_min, (float)(fabs(log_kappa_x_fac) > 1e-30 ? 1.0 / log_kappa_x_fac : 0.0),
        (float)four_sigma, (float)qr_clip, (float)corr_fac, (uint32_t)c->n_cells
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_gray_kappa];
        [enc setBuffer:c->buf_zz               offset:0 atIndex:0];
        [enc setBuffer:c->buf_tmp              offset:0 atIndex:1];
        [enc setBuffer:c->buf_chi_r            offset:0 atIndex:2];
        [enc setBuffer:c->buf_q                offset:0 atIndex:3];
        [enc setBuffer:c->buf_uiid_b           offset:0 atIndex:4];
        [enc setBuffer:c->buf_alpha_cc         offset:0 atIndex:5];
        [enc setBuffer:g_gray_tab.buf_z2y      offset:0 atIndex:6];
        [enc setBuffer:g_gray_tab.buf_y2radcal offset:0 atIndex:7];
        [enc setBuffer:g_gray_tab.buf_kappa_cond offset:0 atIndex:8];
        [enc setBuffer:g_gray_tab.buf_mwr_z    offset:0 atIndex:9];
        [enc setBuffer:g_gray_tab.buf_radcal_idx offset:0 atIndex:10];
        [enc setBuffer:g_gray_tab.buf_radcal_tab offset:0 atIndex:11];
        [enc setBuffer:c->buf_geom1d           offset:0 atIndex:12];
        [enc setBuffer:c->buf_kappa            offset:0 atIndex:13];
        [enc setBuffer:c->buf_kfst4            offset:0 atIndex:14];
        [enc setBuffer:c->buf_tg_sums          offset:0 atIndex:15];
        [enc setBytes:&gp length:sizeof(gp) atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fds_metal_fast_f32_to_f64(c->kappa, kappa_gas64, c->n_reg);
    fds_metal_fast_f32_to_f64(c->kfst4, kfst4_gas64, c->n_reg);

    double rq_sum = 0.0, kf_sum = 0.0;
    for (size_t t = 0; t < c->n_tgs; ++t) {
        rq_sum += (double)c->tg_sums[2UL * t + 0UL];
        kf_sum += (double)c->tg_sums[2UL * t + 1UL];
    }
    *rad_q_sum_out = rq_sum;
    *kfst4_sum_out = kf_sum;
    return 1;
}

// ============================================================================
// 4. Feature 2: TURB_EXT (WALE / VREMAN + 9-Stage VARDEN_DYNSMAG)
// ============================================================================

typedef struct {
    int ready;
    int ibar, jbar, kbar, n_tracked, n_cells_ic;
    size_t n_u, n_v, n_w, n_pad, n_reg;

    float   *u;           id<MTLBuffer> buf_u;
    float   *v;           id<MTLBuffer> buf_v;
    float   *w;           id<MTLBuffer> buf_w;
    float   *rho;         id<MTLBuffer> buf_rho;
    float   *tmp;         id<MTLBuffer> buf_tmp;
    float   *zz;          id<MTLBuffer> buf_zz;
    float   *les_fw;      id<MTLBuffer> buf_les_fw;
    int     *cell_index;  id<MTLBuffer> buf_cell_index;
    uint8_t *cell_solid;  id<MTLBuffer> buf_cell_solid;
    float   *geom1d;      id<MTLBuffer> buf_geom1d;
    float   *mu_dns;      id<MTLBuffer> buf_mu_dns;
    float   *mu_out;      id<MTLBuffer> buf_mu_out;
    float   *kres;        id<MTLBuffer> buf_kres;

    // DynSmag buffers (allocated lazily only if VARDEN_DYNSMAG is called)
    int ds_ready;
    float *srate;         id<MTLBuffer> buf_srate;
    float *csd2;          id<MTLBuffer> buf_csd2;
    float *ds_u4;         id<MTLBuffer> buf_ds_u4;
    float *ds_sA;         id<MTLBuffer> buf_ds_sA;
    float *ds_sB;         id<MTLBuffer> buf_ds_sB;
    float *ds_shatA;      id<MTLBuffer> buf_ds_shatA;
    float *ds_shatB;      id<MTLBuffer> buf_ds_shatB;
    float *ds_betaA;      id<MTLBuffer> buf_ds_betaA;
    float *ds_betaB;      id<MTLBuffer> buf_ds_betaB;
    float *ds_ruuA;       id<MTLBuffer> buf_ds_ruuA;
    float *ds_ruuB;       id<MTLBuffer> buf_ds_ruuB;
    float *ds_ru4;        id<MTLBuffer> buf_ds_ru4;
    float *ds_tmp1;       id<MTLBuffer> buf_ds_tmp1;
    float *ds_tmp2;       id<MTLBuffer> buf_ds_tmp2;
} TurbExtCache;

static TurbExtCache **g_te_cache = NULL;
static int g_te_cap = 0;
static pthread_mutex_t g_te_lock = PTHREAD_MUTEX_INITIALIZER;

static void free_te_cache(TurbExtCache *c) {
    if (!c) return;
    FREE_SH(c->u, c->buf_u); FREE_SH(c->v, c->buf_v); FREE_SH(c->w, c->buf_w);
    FREE_SH(c->rho, c->buf_rho); FREE_SH(c->tmp, c->buf_tmp); FREE_SH(c->zz, c->buf_zz);
    FREE_SH(c->les_fw, c->buf_les_fw); FREE_SH(c->cell_index, c->buf_cell_index);
    FREE_SH(c->cell_solid, c->buf_cell_solid); FREE_SH(c->geom1d, c->buf_geom1d);
    FREE_SH(c->mu_dns, c->buf_mu_dns); FREE_SH(c->mu_out, c->buf_mu_out); FREE_SH(c->kres, c->buf_kres);
    FREE_SH(c->srate, c->buf_srate); FREE_SH(c->csd2, c->buf_csd2);
    FREE_SH(c->ds_u4, c->buf_ds_u4); FREE_SH(c->ds_sA, c->buf_ds_sA); FREE_SH(c->ds_sB, c->buf_ds_sB);
    FREE_SH(c->ds_shatA, c->buf_ds_shatA); FREE_SH(c->ds_shatB, c->buf_ds_shatB);
    FREE_SH(c->ds_betaA, c->buf_ds_betaA); FREE_SH(c->ds_betaB, c->buf_ds_betaB);
    FREE_SH(c->ds_ruuA, c->buf_ds_ruuA); FREE_SH(c->ds_ruuB, c->buf_ds_ruuB); FREE_SH(c->ds_ru4, c->buf_ds_ru4);
    FREE_SH(c->ds_tmp1, c->buf_ds_tmp1); FREE_SH(c->ds_tmp2, c->buf_ds_tmp2);
    c->ready = 0;
    c->ds_ready = 0;
}

static TurbExtCache *get_te_cache(int nm, int ibar, int jbar, int kbar, int n_tracked, int n_cells_ic, int need_ds) {
    if (nm < 0) return NULL;
    pthread_mutex_lock(&g_te_lock);
    if (nm >= g_te_cap) {
        int nc = (nm + 8 > g_te_cap * 2) ? (nm + 8) : (g_te_cap * 2);
        TurbExtCache **arr = (TurbExtCache **)calloc((size_t)nc, sizeof(TurbExtCache *));
        if (g_te_cache) {
            memcpy(arr, g_te_cache, (size_t)g_te_cap * sizeof(TurbExtCache *));
            free(g_te_cache);
        }
        g_te_cache = arr;
        g_te_cap = nc;
    }
    if (!g_te_cache[nm]) g_te_cache[nm] = (TurbExtCache *)calloc(1, sizeof(TurbExtCache));
    TurbExtCache *c = g_te_cache[nm];

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        if (!c->ready || c->ibar != ibar || c->jbar != jbar || c->kbar != kbar ||
            c->n_tracked != n_tracked || c->n_cells_ic < n_cells_ic) {
            free_te_cache(c);
            int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
            int nx_p = ibar + 4, ny_p = jbar + 4, nz_p = kbar + 4;
            int nx_u = ibar + 3, ny_v = jbar + 3, nz_w = kbar + 3;
            c->ibar = ibar; c->jbar = jbar; c->kbar = kbar;
            c->n_tracked = n_tracked; c->n_cells_ic = n_cells_ic;
            c->n_u   = (size_t)nx_u * (size_t)ny_g * (size_t)nz_g;
            c->n_v   = (size_t)nx_g * (size_t)ny_v * (size_t)nz_g;
            c->n_w   = (size_t)nx_g * (size_t)ny_g * (size_t)nz_w;
            c->n_pad = (size_t)nx_p * (size_t)ny_p * (size_t)nz_p;
            c->n_reg = (size_t)nx_g * (size_t)ny_g * (size_t)nz_g;

            ALLOC_SH(c->u,          c->buf_u,          float,   c->n_u);
            ALLOC_SH(c->v,          c->buf_v,          float,   c->n_v);
            ALLOC_SH(c->w,          c->buf_w,          float,   c->n_w);
            ALLOC_SH(c->rho,        c->buf_rho,        float,   c->n_pad);
            ALLOC_SH(c->tmp,        c->buf_tmp,        float,   c->n_pad);
            ALLOC_SH(c->zz,         c->buf_zz,         float,   c->n_pad * (size_t)(n_tracked > 0 ? n_tracked : 1));
            ALLOC_SH(c->les_fw,     c->buf_les_fw,     float,   c->n_reg);
            ALLOC_SH(c->cell_index, c->buf_cell_index, int,     c->n_reg);
            ALLOC_SH(c->cell_solid, c->buf_cell_solid, uint8_t, (size_t)(n_cells_ic + 1));
            ALLOC_SH(c->geom1d,     c->buf_geom1d,     float,   2UL * (size_t)(nx_g + ny_g + nz_g));
            ALLOC_SH(c->mu_dns,     c->buf_mu_dns,     float,   c->n_reg);
            ALLOC_SH(c->mu_out,     c->buf_mu_out,     float,   c->n_reg);
            ALLOC_SH(c->kres,       c->buf_kres,       float,   c->n_reg);
            c->ready = 1;
        }
        if (need_ds && !c->ds_ready) {
            size_t n4 = 4UL * c->n_reg;
            ALLOC_SH(c->srate,    c->buf_srate,    float, c->n_reg);
            ALLOC_SH(c->csd2,     c->buf_csd2,     float, c->n_reg);
            ALLOC_SH(c->ds_u4,    c->buf_ds_u4,    float, n4);
            ALLOC_SH(c->ds_sA,    c->buf_ds_sA,    float, n4);
            ALLOC_SH(c->ds_sB,    c->buf_ds_sB,    float, n4);
            ALLOC_SH(c->ds_shatA, c->buf_ds_shatA, float, n4);
            ALLOC_SH(c->ds_shatB, c->buf_ds_shatB, float, n4);
            ALLOC_SH(c->ds_betaA, c->buf_ds_betaA, float, n4);
            ALLOC_SH(c->ds_betaB, c->buf_ds_betaB, float, n4);
            ALLOC_SH(c->ds_ruuA,  c->buf_ds_ruuA,  float, n4);
            ALLOC_SH(c->ds_ruuB,  c->buf_ds_ruuB,  float, n4);
            ALLOC_SH(c->ds_ru4,   c->buf_ds_ru4,   float, n4);
            ALLOC_SH(c->ds_tmp1,  c->buf_ds_tmp1,  float, n4);
            ALLOC_SH(c->ds_tmp2,  c->buf_ds_tmp2,  float, n4);
            c->ds_ready = 1;
        }
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_te_lock);
    return c;
}

int fds_apple_velo_wale_vreman(
    int nm, int ibar, int jbar, int kbar, int n_tracked, int n_cells_ic,
    int turb_mode, int svles_mode, int do_kres,
    double c_turb, double mu_air_0,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *tmp64, const double *zz64,
    const double *les_fw64, const int *cell_index_in, const uint8_t *cell_solid_in,
    const double *dx64, const double *dy64, const double *dz64,
    const double *rdx64, const double *rdy64, const double *rdz64,
    double *mu_dns64, double *mu64, double *kres64)
{
    if (!ensure_ext_pipelines()) return 0;
    id<MTLBuffer> buf_mursqmw = nil, buf_rsqmw = nil;
    int i_max_temp = 0, n_tr_tab = 0;
    if (!svles_mode) {
        if (!fds_metal_get_thermo_mu_bufs(&buf_mursqmw, &buf_rsqmw, &i_max_temp, &n_tr_tab)) return 0;
        if (n_tr_tab < n_tracked) return 0;
    }

    TurbExtCache *c = get_te_cache(nm, ibar, jbar, kbar, n_tracked, n_cells_ic, 0);
    if (!c || !c->ready) return 0;

    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    int nx_p = ibar + 4, ny_p = jbar + 4, nz_p = kbar + 4;
    int nx_u = ibar + 3, ny_v = jbar + 3, nz_w = kbar + 3;

    fds_metal_fast_f64_to_f32(u64,      c->u,      c->n_u);
    fds_metal_fast_f64_to_f32(v64,      c->v,      c->n_v);
    fds_metal_fast_f64_to_f32(w64,      c->w,      c->n_w);
    fds_metal_fast_f64_to_f32(rho64,    c->rho,    c->n_pad);
    if (!svles_mode) {
        fds_metal_fast_f64_to_f32(tmp64, c->tmp, c->n_pad);
        fds_metal_fast_f64_to_f32(zz64,  c->zz,  c->n_pad * (size_t)n_tracked);
    }
    fds_metal_fast_f64_to_f32(les_fw64, c->les_fw, c->n_reg);
    memcpy(c->cell_index, cell_index_in, c->n_reg * sizeof(int));
    memcpy(c->cell_solid, cell_solid_in, (size_t)(n_cells_ic + 1) * sizeof(uint8_t));
    fds_metal_fast_f64_to_f32(mu_dns64, c->mu_dns, c->n_reg);
    fds_metal_fast_f64_to_f32(mu64,     c->mu_out, c->n_reg);
    if (do_kres) fds_metal_fast_f64_to_f32(kres64, c->kres, c->n_reg);

    int off = 0;
    for (int i = 0; i < nx_g; ++i) c->geom1d[off++] = (float)dx64[i];
    for (int j = 0; j < ny_g; ++j) c->geom1d[off++] = (float)dy64[j];
    for (int k = 0; k < nz_g; ++k) c->geom1d[off++] = (float)dz64[k];
    for (int i = 0; i < nx_g; ++i) c->geom1d[off++] = (float)rdx64[i];
    for (int j = 0; j < ny_g; ++j) c->geom1d[off++] = (float)rdy64[j];
    for (int k = 0; k < nz_g; ++k) c->geom1d[off++] = (float)rdz64[k];

    struct {
        uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, nx_p, ny_p, nz_p, nx_u, ny_v, nz_w;
        uint32_t n_tracked, i_max_temp, tab_stride;
        uint32_t turb_mode, svles_mode, do_kres;
        float c_turb, mu_air_0;
    } wp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)nx_g, (uint32_t)ny_g, (uint32_t)nz_g,
        (uint32_t)nx_p, (uint32_t)ny_p, (uint32_t)nz_p,
        (uint32_t)nx_u, (uint32_t)ny_v, (uint32_t)nz_w,
        (uint32_t)n_tracked, (uint32_t)i_max_temp, (uint32_t)(i_max_temp + 1),
        (uint32_t)turb_mode, (uint32_t)(svles_mode ? 1 : 0), (uint32_t)(do_kres ? 1 : 0),
        (float)c_turb, (float)mu_air_0
    };

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_wale_vreman];
            [enc setBuffer:c->buf_u          offset:0 atIndex:0];
            [enc setBuffer:c->buf_v          offset:0 atIndex:1];
            [enc setBuffer:c->buf_w          offset:0 atIndex:2];
            [enc setBuffer:c->buf_rho        offset:0 atIndex:3];
            [enc setBuffer:c->buf_tmp        offset:0 atIndex:4];
            [enc setBuffer:c->buf_zz         offset:0 atIndex:5];
            [enc setBuffer:c->buf_les_fw     offset:0 atIndex:6];
            [enc setBuffer:c->buf_cell_index offset:0 atIndex:7];
            [enc setBuffer:c->buf_cell_solid offset:0 atIndex:8];
            [enc setBuffer:(buf_mursqmw ? buf_mursqmw : c->buf_geom1d) offset:0 atIndex:9];
            [enc setBuffer:(buf_rsqmw   ? buf_rsqmw   : c->buf_geom1d) offset:0 atIndex:10];
            [enc setBuffer:c->buf_geom1d     offset:0 atIndex:11];
            [enc setBuffer:c->buf_mu_dns     offset:0 atIndex:12];
            [enc setBuffer:c->buf_mu_out     offset:0 atIndex:13];
            [enc setBuffer:c->buf_kres       offset:0 atIndex:14];
            [enc setBytes:&wp length:sizeof(wp) atIndex:15];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_wale_vreman, 8, 8, 4)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "wale_vreman");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    // GPU-M12: Write ONLY interior (1..ibar, 1..jbar, 1..kbar) back so untouched ghost cells don't
    // round-trip through FP32, and initialize full MU_DNS = mu_air_0 in SVLES_MODE!
    if (svles_mode) {
        for (size_t gi = 0; gi < c->n_reg; ++gi) mu_dns64[gi] = mu_air_0;
    }
    size_t sJ_g = (size_t)nx_g, sK_g = (size_t)nx_g * (size_t)ny_g;
    for (int k = 1; k <= kbar; ++k) {
        for (int j = 1; j <= jbar; ++j) {
            size_t base = 1UL + (size_t)j * sJ_g + (size_t)k * sK_g;
            if (!svles_mode) fds_metal_fast_f32_to_f64(c->mu_dns + base, mu_dns64 + base, (size_t)ibar);
            fds_metal_fast_f32_to_f64(c->mu_out + base, mu64 + base, (size_t)ibar);
            if (do_kres) fds_metal_fast_f32_to_f64(c->kres + base, kres64 + base, (size_t)ibar);
        }
    }
    return 1;
}

typedef struct {
    uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g;
    float amin[4];
    float amax[4];
    uint32_t mask[4];
} Ex2gParamsHost;

static void encode_ex2g3d(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> buf,
    int ibar, int jbar, int kbar,
    float min0, float min1, float min2, float min3,
    float max0, float max1, float max2, float max3,
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3)
{
    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    Ex2gParamsHost ep = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)nx_g, (uint32_t)ny_g, (uint32_t)nz_g,
        { min0, min1, min2, min3 }, { max0, max1, max2, max3 },
        { m0, m1, m2, m3 }
    };
    [enc setComputePipelineState:g_pso_ds_ex2g_x];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&ep length:sizeof(ep) atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)ny_g, (NSUInteger)nz_g, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:g_pso_ds_ex2g_y];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&ep length:sizeof(ep) atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)nx_g, (NSUInteger)nz_g, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:g_pso_ds_ex2g_z];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&ep length:sizeof(ep) atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)nx_g, (NSUInteger)ny_g, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

typedef struct {
    uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, nx_p, ny_p, nz_p, nx_u, ny_v, nz_w;
    float tf_w0, tf_w1;
} DynSmagParamsHost;

static void encode_tf3d(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src, id<MTLBuffer> tmp1, id<MTLBuffer> tmp2, id<MTLBuffer> dst,
    const DynSmagParamsHost *dp)
{
    [enc setComputePipelineState:g_pso_ds_tf_x];
    [enc setBuffer:src  offset:0 atIndex:0];
    [enc setBuffer:tmp1 offset:0 atIndex:1];
    [enc setBytes:dp length:sizeof(*dp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)dp->ibar, (NSUInteger)dp->ny_g, (NSUInteger)dp->nz_g)
   threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:g_pso_ds_tf_y];
    [enc setBuffer:tmp1 offset:0 atIndex:0];
    [enc setBuffer:tmp2 offset:0 atIndex:1];
    [enc setBytes:dp length:sizeof(*dp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)dp->ibar, (NSUInteger)dp->jbar, (NSUInteger)dp->nz_g)
   threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:g_pso_ds_tf_z];
    [enc setBuffer:tmp2 offset:0 atIndex:0];
    [enc setBuffer:dst  offset:0 atIndex:1];
    [enc setBytes:dp length:sizeof(*dp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)dp->ibar, (NSUInteger)dp->jbar, (NSUInteger)dp->kbar)
   threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

int fds_apple_varden_dynsmag(
    int nm, int ibar, int jbar, int kbar,
    double tf_w0, double tf_w1,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *srate64,
    const double *rdx64, const double *rdy64, const double *rdz64,
    double *csd2_64)
{
    if (!ensure_ext_pipelines()) return 0;
    if (ibar < 2 || jbar < 2 || kbar < 2) return 0;
    TurbExtCache *c = get_te_cache(nm, ibar, jbar, kbar, 1, 1, 1);
    if (!c || !c->ready || !c->ds_ready) return 0;

    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    int nx_p = ibar + 4, ny_p = jbar + 4, nz_p = kbar + 4;
    int nx_u = ibar + 3, ny_v = jbar + 3, nz_w = kbar + 3;

    // GPU-H16: Subtract mesh-mean velocity in FP64 before FP32 upload (exact Galilean invariance of
    // S_ij, M_ij, and L_ij = <rho u u> - <rho u><rho u>/<rho>) -> eliminates FP32 Leonard cancellation!
    double u_sum = 0.0, v_sum = 0.0, w_sum = 0.0;
    for (size_t i = 0; i < c->n_u; ++i) u_sum += u64[i];
    for (size_t i = 0; i < c->n_v; ++i) v_sum += v64[i];
    for (size_t i = 0; i < c->n_w; ++i) w_sum += w64[i];
    double u_mean = (c->n_u > 0) ? (u_sum / (double)c->n_u) : 0.0;
    double v_mean = (c->n_v > 0) ? (v_sum / (double)c->n_v) : 0.0;
    double w_mean = (c->n_w > 0) ? (w_sum / (double)c->n_w) : 0.0;
    for (size_t i = 0; i < c->n_u; ++i) c->u[i] = (float)(u64[i] - u_mean);
    for (size_t i = 0; i < c->n_v; ++i) c->v[i] = (float)(v64[i] - v_mean);
    for (size_t i = 0; i < c->n_w; ++i) c->w[i] = (float)(w64[i] - w_mean);
    fds_metal_fast_f64_to_f32(rho64,   c->rho,   c->n_pad);
    fds_metal_fast_f64_to_f32(srate64, c->srate, c->n_reg);
    fds_metal_fast_f64_to_f32(csd2_64, c->csd2,  c->n_reg);

    int off = 0;
    for (int i = 0; i < nx_g; ++i) c->geom1d[off++] = (float)rdx64[i];
    for (int j = 0; j < ny_g; ++j) c->geom1d[off++] = (float)rdy64[j];
    for (int k = 0; k < nz_g; ++k) c->geom1d[off++] = (float)rdz64[k];

    DynSmagParamsHost dp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)nx_g, (uint32_t)ny_g, (uint32_t)nz_g,
        (uint32_t)nx_p, (uint32_t)ny_p, (uint32_t)nz_p,
        (uint32_t)nx_u, (uint32_t)ny_v, (uint32_t)nz_w,
        (float)tf_w0, (float)tf_w1
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Init UP/VP/WP/SS, traceless S_ij, and full RHOP
        [enc setComputePipelineState:g_pso_ds_init];
        [enc setBuffer:c->buf_u      offset:0 atIndex:0];
        [enc setBuffer:c->buf_v      offset:0 atIndex:1];
        [enc setBuffer:c->buf_w      offset:0 atIndex:2];
        [enc setBuffer:c->buf_rho    offset:0 atIndex:3];
        [enc setBuffer:c->buf_srate  offset:0 atIndex:4];
        [enc setBuffer:c->buf_geom1d offset:0 atIndex:5];
        [enc setBuffer:c->buf_ds_u4  offset:0 atIndex:6];
        [enc setBuffer:c->buf_ds_sA  offset:0 atIndex:7];
        [enc setBuffer:c->buf_ds_sB  offset:0 atIndex:8];
        [enc setBytes:&dp length:sizeof(dp) atIndex:9];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)nx_g, (NSUInteger)ny_g, (NSUInteger)nz_g)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. EX2G3D on u4, sA, sB.xy (keep sB.z = RHOP untouched!)
        encode_ex2g3d(enc, c->buf_ds_u4, ibar, jbar, kbar, -1e10f, -1e10f, -1e10f, 0.0f, 1e10f, 1e10f, 1e10f, 1e10f, 1,1,1,1);
        encode_ex2g3d(enc, c->buf_ds_sA, ibar, jbar, kbar, -1e10f, -1e10f, -1e10f, -1e10f, 1e10f, 1e10f, 1e10f, 1e10f, 1,1,1,1);
        encode_ex2g3d(enc, c->buf_ds_sB, ibar, jbar, kbar, -1e10f, -1e10f, 0.0f, 0.0f, 1e10f, 1e10f, 0.0f, 0.0f, 1,1,0,0);

        // 3. Test-filter sA -> shatA, sB (including RHOP!) -> shatB
        encode_tf3d(enc, c->buf_ds_sA, c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_shatA, &dp);
        encode_tf3d(enc, c->buf_ds_sB, c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_shatB, &dp);

        // 4. Compute betaA/B = SS*S_ij and ruuA/B, ru4 over full 0..IBP1
        [enc setComputePipelineState:g_pso_ds_beta_ruu];
        [enc setBuffer:c->buf_ds_u4    offset:0 atIndex:0];
        [enc setBuffer:c->buf_ds_sA    offset:0 atIndex:1];
        [enc setBuffer:c->buf_ds_sB    offset:0 atIndex:2];
        [enc setBuffer:c->buf_ds_betaA offset:0 atIndex:3];
        [enc setBuffer:c->buf_ds_betaB offset:0 atIndex:4];
        [enc setBuffer:c->buf_ds_ruuA  offset:0 atIndex:5];
        [enc setBuffer:c->buf_ds_ruuB  offset:0 atIndex:6];
        [enc setBuffer:c->buf_ds_ru4   offset:0 atIndex:7];
        [enc setBytes:&dp length:sizeof(dp) atIndex:8];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)nx_g, (NSUInteger)ny_g, (NSUInteger)nz_g)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 5. EX2G3D on ruuA, ruuB, ru4 (beta already has extrapolated ghosts)
        encode_ex2g3d(enc, c->buf_ds_ruuA, ibar, jbar, kbar, 0.0f, 0.0f, 0.0f, -1e10f, 1e10f, 1e10f, 1e10f, 1e10f, 1,1,1,1);
        encode_ex2g3d(enc, c->buf_ds_ruuB, ibar, jbar, kbar, -1e10f, -1e10f, 0.0f, 0.0f, 1e10f, 1e10f, 0.0f, 0.0f, 1,1,0,0);
        encode_ex2g3d(enc, c->buf_ds_ru4,  ibar, jbar, kbar, -1e10f, -1e10f, -1e10f, 0.0f, 1e10f, 1e10f, 1e10f, 0.0f, 1,1,1,0);

        // 6. Test-filter betaA/B, ruuA/B, ru4 in-place via tmp1/tmp2
        encode_tf3d(enc, c->buf_ds_betaA, c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_betaA, &dp);
        encode_tf3d(enc, c->buf_ds_betaB, c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_betaB, &dp);
        encode_tf3d(enc, c->buf_ds_ruuA,  c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_ruuA,  &dp);
        encode_tf3d(enc, c->buf_ds_ruuB,  c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_ruuB,  &dp);
        encode_tf3d(enc, c->buf_ds_ru4,   c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_ru4,   &dp);

        // 7. Compute ML & MM into buf_ds_u4 (reused!)
        [enc setComputePipelineState:g_pso_ds_ml_mm];
        [enc setBuffer:c->buf_ds_shatA offset:0 atIndex:0];
        [enc setBuffer:c->buf_ds_shatB offset:0 atIndex:1];
        [enc setBuffer:c->buf_ds_betaA offset:0 atIndex:2];
        [enc setBuffer:c->buf_ds_betaB offset:0 atIndex:3];
        [enc setBuffer:c->buf_ds_ruuA  offset:0 atIndex:4];
        [enc setBuffer:c->buf_ds_ruuB  offset:0 atIndex:5];
        [enc setBuffer:c->buf_ds_ru4   offset:0 atIndex:6];
        [enc setBuffer:c->buf_ds_u4    offset:0 atIndex:7];
        [enc setBytes:&dp length:sizeof(dp) atIndex:8];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)nx_g, (NSUInteger)ny_g, (NSUInteger)nz_g)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 8. EX2G3D + Test-filter ML, MM -> buf_ds_sA (reused!)
        encode_ex2g3d(enc, c->buf_ds_u4, ibar, jbar, kbar, 0.0f, 0.0f, 0.0f, 0.0f, 1e10f, 1e10f, 0.0f, 0.0f, 1,1,0,0);
        encode_tf3d(enc, c->buf_ds_u4, c->buf_ds_tmp1, c->buf_ds_tmp2, c->buf_ds_sA, &dp);

        // 9. Final CSD2 = max(0, MLHAT) / MMHAT
        [enc setComputePipelineState:g_pso_ds_csd2];
        [enc setBuffer:c->buf_ds_sA offset:0 atIndex:0];
        [enc setBuffer:c->buf_csd2  offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fds_metal_fast_f32_to_f64(c->csd2, csd2_64, c->n_reg);
    return 1;
}

// ============================================================================
// 5. Feature 4: HT3D & CFACE Per-Line Crank-Nicolson + CSR HT3D Exchange
// ============================================================================

typedef struct {
    int ready;
    int n_lines, total_tmp, total_nodes;
    uint32_t *line_uint;     id<MTLBuffer> buf_line_uint;
    float    *line_flt;      id<MTLBuffer> buf_line_flt;
    float    *line_rdx;      id<MTLBuffer> buf_line_rdx;
    float    *line_rdxn;     id<MTLBuffer> buf_line_rdxn;
    float    *line_dxwgt;    id<MTLBuffer> buf_line_dxwgt;
    float    *node_qs;       id<MTLBuffer> buf_node_qs;
    uint32_t *node_mat_ptr;  id<MTLBuffer> buf_node_mat_ptr;
    uint32_t *mat_idx_arr;   id<MTLBuffer> buf_mat_idx_arr;
    float    *mat_rho_arr;   id<MTLBuffer> buf_mat_rho_arr;
    float    *mat_vfrac_arr; id<MTLBuffer> buf_mat_vfrac_arr;

    float    *tmp_all;       id<MTLBuffer> buf_tmp_all;
    float    *dtmp_all;      id<MTLBuffer> buf_dtmp_all;
    float    *rcs_all;       id<MTLBuffer> buf_rcs_all;
    float    *line_dyn;      id<MTLBuffer> buf_line_dyn;
} Ht3dSlotCache;

static Ht3dSlotCache **g_ht3d_slots = NULL;
static int g_ht3d_cap = 0;
static pthread_mutex_t g_ht3d_lock = PTHREAD_MUTEX_INITIALIZER;

static void free_ht3d_slot(Ht3dSlotCache *c) {
    if (!c) return;
    FREE_SH(c->line_uint,     c->buf_line_uint);
    FREE_SH(c->line_flt,      c->buf_line_flt);
    FREE_SH(c->line_rdx,      c->buf_line_rdx);
    FREE_SH(c->line_rdxn,     c->buf_line_rdxn);
    FREE_SH(c->line_dxwgt,    c->buf_line_dxwgt);
    FREE_SH(c->node_qs,       c->buf_node_qs);
    FREE_SH(c->node_mat_ptr,  c->buf_node_mat_ptr);
    FREE_SH(c->mat_idx_arr,   c->buf_mat_idx_arr);
    FREE_SH(c->mat_rho_arr,   c->buf_mat_rho_arr);
    FREE_SH(c->mat_vfrac_arr, c->buf_mat_vfrac_arr);
    FREE_SH(c->tmp_all,       c->buf_tmp_all);
    FREE_SH(c->dtmp_all,      c->buf_dtmp_all);
    FREE_SH(c->rcs_all,       c->buf_rcs_all);
    FREE_SH(c->line_dyn,      c->buf_line_dyn);
    c->ready = 0;
}

int fds_apple_ht3d_prepare(
    int slot_id, int n_lines, int total_tmp, int total_rdx, int total_rdxn,
    int total_nodes, int total_nmats,
    const int *line_uint_in, const float *line_flt_in,
    const float *line_rdx_in, const float *line_rdxn_in, const float *line_dxwgt_in,
    const float *node_qs_in, const int *node_mat_ptr_in,
    const int *mat_idx_in, const float *mat_rho_in, const float *mat_vfrac_in)
{
    if (!ensure_ext_pipelines() || slot_id < 0 || n_lines <= 0) return 0;
    pthread_mutex_lock(&g_ht3d_lock);
    if (slot_id >= g_ht3d_cap) {
        int nc = (slot_id + 16 > g_ht3d_cap * 2) ? (slot_id + 16) : (g_ht3d_cap * 2);
        Ht3dSlotCache **arr = (Ht3dSlotCache **)calloc((size_t)nc, sizeof(Ht3dSlotCache *));
        if (g_ht3d_slots) {
            memcpy(arr, g_ht3d_slots, (size_t)g_ht3d_cap * sizeof(Ht3dSlotCache *));
            free(g_ht3d_slots);
        }
        g_ht3d_slots = arr;
        g_ht3d_cap = nc;
    }
    if (!g_ht3d_slots[slot_id]) g_ht3d_slots[slot_id] = (Ht3dSlotCache *)calloc(1, sizeof(Ht3dSlotCache));
    Ht3dSlotCache *c = g_ht3d_slots[slot_id];

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        free_ht3d_slot(c);
        ALLOC_SH(c->line_uint,     c->buf_line_uint,     uint32_t, (size_t)n_lines * 6UL);
        ALLOC_SH(c->line_flt,      c->buf_line_flt,      float,    (size_t)n_lines * 4UL);
        ALLOC_SH(c->line_rdx,      c->buf_line_rdx,      float,    (size_t)total_rdx);
        ALLOC_SH(c->line_rdxn,     c->buf_line_rdxn,     float,    (size_t)total_rdxn);
        ALLOC_SH(c->line_dxwgt,    c->buf_line_dxwgt,    float,    (size_t)total_rdxn);
        ALLOC_SH(c->node_qs,       c->buf_node_qs,       float,    (size_t)total_nodes);
        ALLOC_SH(c->node_mat_ptr,  c->buf_node_mat_ptr,  uint32_t, (size_t)(total_nodes + 1));
        ALLOC_SH(c->mat_idx_arr,   c->buf_mat_idx_arr,   uint32_t, (size_t)total_nmats);
        ALLOC_SH(c->mat_rho_arr,   c->buf_mat_rho_arr,   float,    (size_t)total_nmats);
        ALLOC_SH(c->mat_vfrac_arr, c->buf_mat_vfrac_arr, float,    (size_t)total_nmats);

        memcpy(c->line_uint,     line_uint_in,    (size_t)n_lines * 6UL * sizeof(uint32_t));
        memcpy(c->line_flt,      line_flt_in,     (size_t)n_lines * 4UL * sizeof(float));
        if (total_rdx > 0)   memcpy(c->line_rdx,      line_rdx_in,     (size_t)total_rdx * sizeof(float));
        if (total_rdxn > 0) {
            memcpy(c->line_rdxn,  line_rdxn_in,  (size_t)total_rdxn * sizeof(float));
            memcpy(c->line_dxwgt, line_dxwgt_in, (size_t)total_rdxn * sizeof(float));
        }
        if (total_nodes > 0) memcpy(c->node_qs,       node_qs_in,      (size_t)total_nodes * sizeof(float));
        memcpy(c->node_mat_ptr, node_mat_ptr_in, (size_t)(total_nodes + 1) * sizeof(uint32_t));
        if (total_nmats > 0) {
            memcpy(c->mat_idx_arr,   mat_idx_in,   (size_t)total_nmats * sizeof(uint32_t));
            memcpy(c->mat_rho_arr,   mat_rho_in,   (size_t)total_nmats * sizeof(float));
            memcpy(c->mat_vfrac_arr, mat_vfrac_in, (size_t)total_nmats * sizeof(float));
        }

        ALLOC_SH(c->tmp_all,  c->buf_tmp_all,  float, (size_t)total_tmp);
        ALLOC_SH(c->dtmp_all, c->buf_dtmp_all, float, (size_t)total_tmp);
        ALLOC_SH(c->rcs_all,  c->buf_rcs_all,  float, (size_t)total_nodes);
        ALLOC_SH(c->line_dyn, c->buf_line_dyn, float, (size_t)n_lines * 16UL);

        c->n_lines = n_lines;
        c->total_tmp = total_tmp;
        c->total_nodes = total_nodes;
        c->ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_ht3d_lock);
    return 1;
}

int fds_apple_ht3d_solve(
    int slot_id, int n_lines, int total_tmp, int total_nodes,
    int radiation, int check_substep, int wall_inc,
    double dt_eff, double sigma, double tmp_min, double tmp_max,
    float *tmp_all_io, float *dtmp_all_out, float *rcs_all_out, float *line_dyn_io)
{
    if (!ensure_ext_pipelines() || slot_id < 0) return 0;
    pthread_mutex_lock(&g_ht3d_lock);
    Ht3dSlotCache *c = (g_ht3d_slots && slot_id < g_ht3d_cap) ? g_ht3d_slots[slot_id] : NULL;
    if (!c || !c->ready || c->n_lines != n_lines || c->total_tmp != total_tmp || c->total_nodes != total_nodes) {
        pthread_mutex_unlock(&g_ht3d_lock);
        return 0;
    }
    pthread_mutex_unlock(&g_ht3d_lock);

    id<MTLBuffer> buf_k = nil, buf_c = nil;
    int i_max_temp = 0, n_matl = 0;
    if (!fds_metal_get_ht1d_matl_bufs(&buf_k, &buf_c, &i_max_temp, &n_matl)) return 0;

    memcpy(c->tmp_all,  tmp_all_io,  (size_t)total_tmp * sizeof(float));
    memcpy(c->line_dyn, line_dyn_io, (size_t)n_lines * 16UL * sizeof(float));

    struct {
        uint32_t n_lines, mat_stride, i_max_temp, radiation, check_substep, wall_inc;
        float dt_eff, sigma, tmp_min, tmp_max;
    } hp = {
        (uint32_t)n_lines, (uint32_t)(i_max_temp + 1), (uint32_t)i_max_temp,
        (uint32_t)(radiation ? 1 : 0), (uint32_t)(check_substep ? 1 : 0), (uint32_t)wall_inc,
        (float)dt_eff, (float)sigma, (float)tmp_min, (float)tmp_max
    };

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_ht3d_cn];
            [enc setBuffer:c->buf_tmp_all       offset:0 atIndex:0];
            [enc setBuffer:c->buf_dtmp_all      offset:0 atIndex:1];
            [enc setBuffer:c->buf_rcs_all       offset:0 atIndex:2];
            [enc setBuffer:c->buf_line_dyn      offset:0 atIndex:3];
            [enc setBuffer:c->buf_line_uint     offset:0 atIndex:4];
            [enc setBuffer:c->buf_line_flt      offset:0 atIndex:5];
            [enc setBuffer:c->buf_line_rdx      offset:0 atIndex:6];
            [enc setBuffer:c->buf_line_rdxn     offset:0 atIndex:7];
            [enc setBuffer:c->buf_line_dxwgt    offset:0 atIndex:8];
            [enc setBuffer:c->buf_node_qs       offset:0 atIndex:9];
            [enc setBuffer:c->buf_node_mat_ptr  offset:0 atIndex:10];
            [enc setBuffer:c->buf_mat_idx_arr   offset:0 atIndex:11];
            [enc setBuffer:c->buf_mat_rho_arr   offset:0 atIndex:12];
            [enc setBuffer:c->buf_mat_vfrac_arr offset:0 atIndex:13];
            [enc setBuffer:buf_k                offset:0 atIndex:14];
            [enc setBuffer:buf_c                offset:0 atIndex:15];
            [enc setBytes:&hp length:sizeof(hp) atIndex:16];
            NSUInteger tgs = fds_metal_clamp_tgs_1d(g_pso_ht3d_cn, (n_lines < 128) ? 64UL : 128UL);
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_lines, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "ht3d_cn");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    memcpy(tmp_all_io,   c->tmp_all,  (size_t)total_tmp * sizeof(float));
    memcpy(dtmp_all_out, c->dtmp_all, (size_t)total_tmp * sizeof(float));
    memcpy(rcs_all_out,  c->rcs_all,  (size_t)total_nodes * sizeof(float));
    memcpy(line_dyn_io,  c->line_dyn, (size_t)n_lines * 16UL * sizeof(float));
    return 1;
}

// CSR HT3D_TEMPERATURE_EXCHANGE cache
typedef struct {
    int ready;
    int n_walls, total_tmp, total_nodes, n_src, n_edges;
    uint32_t *wall_meta; id<MTLBuffer> buf_wall_meta;
    uint32_t *row_ptr;   id<MTLBuffer> buf_row_ptr;
    uint32_t *col_src;   id<MTLBuffer> buf_col_src;
    float    *edge_wgt;  id<MTLBuffer> buf_edge_wgt;
    float    *tgt_tmp;   id<MTLBuffer> buf_tgt_tmp;
    float    *tgt_rcs;   id<MTLBuffer> buf_tgt_rcs;
    float    *src_prod;  id<MTLBuffer> buf_src_prod;
} Ht3dExchSlot;

static Ht3dExchSlot **g_exch_slots = NULL;
static int g_exch_cap = 0;

static void free_exch_slot(Ht3dExchSlot *c) {
    if (!c) return;
    FREE_SH(c->wall_meta, c->buf_wall_meta);
    FREE_SH(c->row_ptr,   c->buf_row_ptr);
    FREE_SH(c->col_src,   c->buf_col_src);
    FREE_SH(c->edge_wgt,  c->buf_edge_wgt);
    FREE_SH(c->tgt_tmp,   c->buf_tgt_tmp);
    FREE_SH(c->tgt_rcs,   c->buf_tgt_rcs);
    FREE_SH(c->src_prod,  c->buf_src_prod);
    c->ready = 0;
}

int fds_apple_ht3d_exch_prepare(
    int slot_id, int n_walls, int total_tmp, int total_nodes, int n_src, int n_edges,
    const int *wall_meta_in, const int *row_ptr_in, const int *col_src_in, const float *edge_wgt_in)
{
    if (!ensure_ext_pipelines() || slot_id < 0 || n_walls <= 0 || n_edges <= 0) return 0;
    pthread_mutex_lock(&g_ht3d_lock);
    if (slot_id >= g_exch_cap) {
        int nc = (slot_id + 16 > g_exch_cap * 2) ? (slot_id + 16) : (g_exch_cap * 2);
        Ht3dExchSlot **arr = (Ht3dExchSlot **)calloc((size_t)nc, sizeof(Ht3dExchSlot *));
        if (g_exch_slots) {
            memcpy(arr, g_exch_slots, (size_t)g_exch_cap * sizeof(Ht3dExchSlot *));
            free(g_exch_slots);
        }
        g_exch_slots = arr;
        g_exch_cap = nc;
    }
    if (!g_exch_slots[slot_id]) g_exch_slots[slot_id] = (Ht3dExchSlot *)calloc(1, sizeof(Ht3dExchSlot));
    Ht3dExchSlot *c = g_exch_slots[slot_id];

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        free_exch_slot(c);
        ALLOC_SH(c->wall_meta, c->buf_wall_meta, uint32_t, (size_t)n_walls * 3UL);
        ALLOC_SH(c->row_ptr,   c->buf_row_ptr,   uint32_t, (size_t)(total_nodes + 1));
        ALLOC_SH(c->col_src,   c->buf_col_src,   uint32_t, (size_t)n_edges);
        ALLOC_SH(c->edge_wgt,  c->buf_edge_wgt,  float,    (size_t)n_edges);
        ALLOC_SH(c->tgt_tmp,   c->buf_tgt_tmp,   float,    (size_t)total_tmp);
        ALLOC_SH(c->tgt_rcs,   c->buf_tgt_rcs,   float,    (size_t)total_nodes);
        ALLOC_SH(c->src_prod,  c->buf_src_prod,  float,    (size_t)n_src);

        memcpy(c->wall_meta, wall_meta_in, (size_t)n_walls * 3UL * sizeof(uint32_t));
        memcpy(c->row_ptr,   row_ptr_in,   (size_t)(total_nodes + 1) * sizeof(uint32_t));
        memcpy(c->col_src,   col_src_in,   (size_t)n_edges * sizeof(uint32_t));
        memcpy(c->edge_wgt,  edge_wgt_in,  (size_t)n_edges * sizeof(float));

        c->n_walls = n_walls; c->total_tmp = total_tmp; c->total_nodes = total_nodes;
        c->n_src = n_src; c->n_edges = n_edges;
        c->ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_ht3d_lock);
    return 1;
}

int fds_apple_ht3d_exch_solve(
    int slot_id, int n_walls, int total_tmp, int total_nodes, int n_src,
    float *tgt_dtmp_out, const float *tgt_rcs_in, const float *src_prod_in)
{
    if (!ensure_ext_pipelines() || slot_id < 0) return 0;
    pthread_mutex_lock(&g_ht3d_lock);
    Ht3dExchSlot *c = (g_exch_slots && slot_id < g_exch_cap) ? g_exch_slots[slot_id] : NULL;
    if (!c || !c->ready || c->n_walls != n_walls || c->total_tmp != total_tmp ||
        c->total_nodes != total_nodes || c->n_src != n_src) {
        pthread_mutex_unlock(&g_ht3d_lock);
        return 0;
    }
    pthread_mutex_unlock(&g_ht3d_lock);

    memcpy(c->tgt_rcs,  tgt_rcs_in,  (size_t)total_nodes * sizeof(float));
    memcpy(c->src_prod, src_prod_in, (size_t)n_src * sizeof(float));
    uint32_t nw = (uint32_t)n_walls;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_ht3d_exch];
            [enc setBuffer:c->buf_tgt_tmp   offset:0 atIndex:0];
            [enc setBuffer:c->buf_tgt_rcs   offset:0 atIndex:1];
            [enc setBuffer:c->buf_src_prod  offset:0 atIndex:2];
            [enc setBuffer:c->buf_wall_meta offset:0 atIndex:3];
            [enc setBuffer:c->buf_row_ptr   offset:0 atIndex:4];
            [enc setBuffer:c->buf_col_src   offset:0 atIndex:5];
            [enc setBuffer:c->buf_edge_wgt  offset:0 atIndex:6];
            [enc setBytes:&nw length:sizeof(nw) atIndex:7];
            NSUInteger tgs = fds_metal_clamp_tgs_1d(g_pso_ht3d_exch, (n_walls < 128) ? 64UL : 128UL);
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_walls, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "ht3d_exch");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    memcpy(tgt_dtmp_out, c->tgt_tmp, (size_t)total_nodes * sizeof(float));
    return 1;
}

// ============================================================================
// 6. Feature 5: Target-Only QMC Roberts-R2 Backward 3D DDA Ray-Tracing
// ============================================================================

typedef struct {
    int ready;
    int ibar, jbar, kbar, n_cells_ic, max_targets;
    size_t n_reg;

    float   *x_nodes;    id<MTLBuffer> buf_x;
    float   *y_nodes;    id<MTLBuffer> buf_y;
    float   *z_nodes;    id<MTLBuffer> buf_z;
    float   *extcoe;     id<MTLBuffer> buf_extcoe;
    float   *rte_src;    id<MTLBuffer> buf_rte_src;
    int     *cell_index; id<MTLBuffer> buf_cell_index;
    uint8_t *cell_solid; id<MTLBuffer> buf_cell_solid;
    float   *face_il;    id<MTLBuffer> buf_face_il;
    uint8_t *face_btype; id<MTLBuffer> buf_face_btype;
    int     *face_nom;   id<MTLBuffer> buf_face_nom;
    float   *targets;    id<MTLBuffer> buf_targets;
    float   *q_inc_out;  id<MTLBuffer> buf_q_inc;
    float    rfpi, amb_il;
} RaytraceMeshCache;

static RaytraceMeshCache **g_rt_cache = NULL;
static int g_rt_cap = 0;
static pthread_mutex_t g_rt_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    size_t cap_in;
    size_t cap_out;
    float    *in_f;    id<MTLBuffer> buf_in_f;
    int      *in_i;    id<MTLBuffer> buf_in_i;
    float    *contrib; id<MTLBuffer> buf_contrib;
    float    *out_f;   id<MTLBuffer> buf_out_f;
    int      *out_i;   id<MTLBuffer> buf_out_i;
    uint32_t *out_cnt; id<MTLBuffer> buf_out_cnt;
} RaytracePktScratch;

static RaytracePktScratch g_rt_pkt = {0};

static void ensure_rt_pkt_scratch(size_t need_in, size_t need_out) {
    if (need_in < 1024UL) need_in = 1024UL;
    if (need_out < 1024UL) need_out = 1024UL;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        if (need_in > g_rt_pkt.cap_in) {
            FREE_SH(g_rt_pkt.in_f, g_rt_pkt.buf_in_f);
            FREE_SH(g_rt_pkt.in_i, g_rt_pkt.buf_in_i);
            FREE_SH(g_rt_pkt.contrib, g_rt_pkt.buf_contrib);
            size_t nc = (need_in > g_rt_pkt.cap_in * 2UL) ? need_in : (g_rt_pkt.cap_in * 2UL);
            g_rt_pkt.cap_in = nc;
            ALLOC_SH(g_rt_pkt.in_f,    g_rt_pkt.buf_in_f,    float, nc * 9UL);
            ALLOC_SH(g_rt_pkt.in_i,    g_rt_pkt.buf_in_i,    int,   nc * 3UL);
            ALLOC_SH(g_rt_pkt.contrib, g_rt_pkt.buf_contrib, float, nc);
        }
        if (need_out > g_rt_pkt.cap_out) {
            FREE_SH(g_rt_pkt.out_f, g_rt_pkt.buf_out_f);
            FREE_SH(g_rt_pkt.out_i, g_rt_pkt.buf_out_i);
            size_t nc = (need_out > g_rt_pkt.cap_out * 2UL) ? need_out : (g_rt_pkt.cap_out * 2UL);
            g_rt_pkt.cap_out = nc;
            ALLOC_SH(g_rt_pkt.out_f, g_rt_pkt.buf_out_f, float, nc * 9UL);
            ALLOC_SH(g_rt_pkt.out_i, g_rt_pkt.buf_out_i, int,   nc * 3UL);
        }
        if (!g_rt_pkt.out_cnt) {
            ALLOC_SH(g_rt_pkt.out_cnt, g_rt_pkt.buf_out_cnt, uint32_t, 4UL);
        }
    }
    fesetenv(&saved);
}

static void free_rt_cache(RaytraceMeshCache *c) {
    if (!c) return;
    FREE_SH(c->x_nodes, c->buf_x); FREE_SH(c->y_nodes, c->buf_y); FREE_SH(c->z_nodes, c->buf_z);
    FREE_SH(c->extcoe, c->buf_extcoe); FREE_SH(c->rte_src, c->buf_rte_src);
    FREE_SH(c->cell_index, c->buf_cell_index); FREE_SH(c->cell_solid, c->buf_cell_solid);
    FREE_SH(c->face_il, c->buf_face_il); FREE_SH(c->face_btype, c->buf_face_btype);
    FREE_SH(c->face_nom, c->buf_face_nom);
    FREE_SH(c->targets, c->buf_targets); FREE_SH(c->q_inc_out, c->buf_q_inc);
    c->ready = 0;
}

static RaytraceMeshCache *get_rt_cache(int slot, int ibar, int jbar, int kbar, int n_cells_ic, int n_targets) {
    if (slot < 0) return NULL;
    pthread_mutex_lock(&g_rt_lock);
    if (slot >= g_rt_cap) {
        int nc = (slot + 16 > g_rt_cap * 2) ? (slot + 16) : (g_rt_cap * 2);
        RaytraceMeshCache **arr = (RaytraceMeshCache **)calloc((size_t)nc, sizeof(RaytraceMeshCache *));
        if (g_rt_cache) {
            memcpy(arr, g_rt_cache, (size_t)g_rt_cap * sizeof(RaytraceMeshCache *));
            free(g_rt_cache);
        }
        g_rt_cache = arr;
        g_rt_cap = nc;
    }
    if (!g_rt_cache[slot]) g_rt_cache[slot] = (RaytraceMeshCache *)calloc(1, sizeof(RaytraceMeshCache));
    RaytraceMeshCache *c = g_rt_cache[slot];

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        if (!c->ready || c->ibar != ibar || c->jbar != jbar || c->kbar != kbar || c->n_cells_ic < n_cells_ic) {
            free_rt_cache(c);
            c->ibar = ibar; c->jbar = jbar; c->kbar = kbar; c->n_cells_ic = n_cells_ic;
            c->n_reg = (size_t)(ibar + 2) * (size_t)(jbar + 2) * (size_t)(kbar + 2);
            c->max_targets = (n_targets > 64) ? n_targets : 64;

            ALLOC_SH(c->x_nodes,    c->buf_x,          float,   (size_t)(ibar + 1));
            ALLOC_SH(c->y_nodes,    c->buf_y,          float,   (size_t)(jbar + 1));
            ALLOC_SH(c->z_nodes,    c->buf_z,          float,   (size_t)(kbar + 1));
            ALLOC_SH(c->extcoe,     c->buf_extcoe,     float,   c->n_reg);
            ALLOC_SH(c->rte_src,    c->buf_rte_src,    float,   c->n_reg);
            ALLOC_SH(c->cell_index, c->buf_cell_index, int,     c->n_reg);
            ALLOC_SH(c->cell_solid, c->buf_cell_solid, uint8_t, (size_t)(n_cells_ic + 1));
            ALLOC_SH(c->face_il,    c->buf_face_il,    float,   (size_t)(n_cells_ic + 1) * 6UL);
            ALLOC_SH(c->face_btype, c->buf_face_btype, uint8_t, (size_t)(n_cells_ic + 1) * 6UL);
            ALLOC_SH(c->face_nom,   c->buf_face_nom,   int,     (size_t)(n_cells_ic + 1) * 6UL);
            ALLOC_SH(c->targets,    c->buf_targets,    float,   (size_t)c->max_targets * 8UL);
            ALLOC_SH(c->q_inc_out,  c->buf_q_inc,      float,   (size_t)c->max_targets);
            c->ready = 1;
        } else if (n_targets > c->max_targets) {
            FREE_SH(c->targets,   c->buf_targets);
            FREE_SH(c->q_inc_out, c->buf_q_inc);
            c->max_targets = n_targets * 2;
            ALLOC_SH(c->targets,   c->buf_targets, float, (size_t)c->max_targets * 8UL);
            ALLOC_SH(c->q_inc_out, c->buf_q_inc,   float, (size_t)c->max_targets);
        }
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_rt_lock);
    return c;
}

int fds_apple_radi_raytrace_band(
    int nm, int ibar, int jbar, int kbar, int n_cells_ic, int n_targets, int n_rays,
    double rfpi, double amb_il,
    const double *x64, const double *y64, const double *z64,
    const double *extcoe64, const double *rte_src64,
    const int *cell_index_in, const uint8_t *cell_solid_in,
    const float *face_il_in, const uint8_t *face_btype_in,
    const float *targets_in, double *q_inc_out64)
{
    if (!ensure_ext_pipelines() || n_targets <= 0) return 0;
    RaytraceMeshCache *c = get_rt_cache(nm, ibar, jbar, kbar, n_cells_ic, n_targets);
    if (!c || !c->ready) return 0;

    for (int i = 0; i <= ibar; ++i) c->x_nodes[i] = (float)x64[i];
    for (int j = 0; j <= jbar; ++j) c->y_nodes[j] = (float)y64[j];
    for (int k = 0; k <= kbar; ++k) c->z_nodes[k] = (float)z64[k];
    fds_metal_fast_f64_to_f32(extcoe64,  c->extcoe,  c->n_reg);
    fds_metal_fast_f64_to_f32(rte_src64, c->rte_src, c->n_reg);
    memcpy(c->cell_index, cell_index_in, c->n_reg * sizeof(int));
    memcpy(c->cell_solid, cell_solid_in, (size_t)(n_cells_ic + 1) * sizeof(uint8_t));
    memcpy(c->face_il,    face_il_in,    (size_t)(n_cells_ic + 1) * 6UL * sizeof(float));
    memcpy(c->face_btype, face_btype_in, (size_t)(n_cells_ic + 1) * 6UL * sizeof(uint8_t));
    memcpy(c->targets,    targets_in,    (size_t)n_targets * 8UL * sizeof(float));

    struct {
        uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, n_targets, n_rays;
        float rfpi, amb_il;
    } rp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)(ibar + 2), (uint32_t)(jbar + 2), (uint32_t)(kbar + 2),
        (uint32_t)n_targets, (uint32_t)n_rays, (float)rfpi, (float)amb_il
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_raytrace];
        [enc setBuffer:c->buf_targets    offset:0 atIndex:0];
        [enc setBuffer:c->buf_x          offset:0 atIndex:1];
        [enc setBuffer:c->buf_y          offset:0 atIndex:2];
        [enc setBuffer:c->buf_z          offset:0 atIndex:3];
        [enc setBuffer:c->buf_extcoe     offset:0 atIndex:4];
        [enc setBuffer:c->buf_rte_src    offset:0 atIndex:5];
        [enc setBuffer:c->buf_cell_index offset:0 atIndex:6];
        [enc setBuffer:c->buf_cell_solid offset:0 atIndex:7];
        [enc setBuffer:c->buf_face_il    offset:0 atIndex:8];
        [enc setBuffer:c->buf_face_btype offset:0 atIndex:9];
        [enc setBuffer:c->buf_q_inc      offset:0 atIndex:10];
        [enc setBytes:&rp length:sizeof(rp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_targets, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    for (int t = 0; t < n_targets; ++t) q_inc_out64[t] = (double)c->q_inc_out[t];
    return 1;
}

int fds_apple_radi_raytrace_stage_band(
    int slot, int ibar, int jbar, int kbar, int n_cells_ic,
    double rfpi, double amb_il,
    const double *x64, const double *y64, const double *z64,
    const double *extcoe64, const double *rte_src64,
    const int *cell_index_in, const uint8_t *cell_solid_in,
    const float *face_il_in, const uint8_t *face_btype_in, const int *face_nom_in)
{
    if (!ensure_ext_pipelines()) return 0;
    RaytraceMeshCache *c = get_rt_cache(slot, ibar, jbar, kbar, n_cells_ic, 64);
    if (!c || !c->ready) return 0;

    c->rfpi = (float)rfpi;
    c->amb_il = (float)amb_il;
    for (int i = 0; i <= ibar; ++i) c->x_nodes[i] = (float)x64[i];
    for (int j = 0; j <= jbar; ++j) c->y_nodes[j] = (float)y64[j];
    for (int k = 0; k <= kbar; ++k) c->z_nodes[k] = (float)z64[k];
    fds_metal_fast_f64_to_f32(extcoe64,  c->extcoe,  c->n_reg);
    fds_metal_fast_f64_to_f32(rte_src64, c->rte_src, c->n_reg);
    memcpy(c->cell_index, cell_index_in, c->n_reg * sizeof(int));
    memcpy(c->cell_solid, cell_solid_in, (size_t)(n_cells_ic + 1) * sizeof(uint8_t));
    memcpy(c->face_il,    face_il_in,    (size_t)(n_cells_ic + 1) * 6UL * sizeof(float));
    memcpy(c->face_btype, face_btype_in, (size_t)(n_cells_ic + 1) * 6UL * sizeof(uint8_t));
    memcpy(c->face_nom,   face_nom_in,   (size_t)(n_cells_ic + 1) * 6UL * sizeof(int));
    return 1;
}

int fds_apple_radi_raytrace_mm_init(
    int slot, int n_targets, int n_rays, int tgt_global_base, int max_out_rays,
    const float *targets_in, double *q_inc_out64,
    float *out_pkt_f_host, int *out_pkt_i_host, int *n_out_rays)
{
    *n_out_rays = 0;
    if (!ensure_ext_pipelines() || n_targets <= 0 || slot < 0) return 0;
    pthread_mutex_lock(&g_rt_lock);
    RaytraceMeshCache *c = (g_rt_cache && slot < g_rt_cap) ? g_rt_cache[slot] : NULL;
    if (!c || !c->ready) { pthread_mutex_unlock(&g_rt_lock); return 0; }
    int need_grow = (n_targets > c->max_targets);
    int c_ibar = c->ibar, c_jbar = c->jbar, c_kbar = c->kbar, c_nic = c->n_cells_ic;
    pthread_mutex_unlock(&g_rt_lock);
    if (need_grow) {
        c = get_rt_cache(slot, c_ibar, c_jbar, c_kbar, c_nic, n_targets);
        if (!c || !c->ready) return 0;
    }
    pthread_mutex_lock(&g_rt_lock);
    ensure_rt_pkt_scratch(1024UL, (size_t)max_out_rays);
    memcpy(c->targets, targets_in, (size_t)n_targets * 8UL * sizeof(float));
    g_rt_pkt.out_cnt[0] = 0u;

    struct {
        uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, n_targets, n_rays, tgt_global_base, max_out_rays;
        float rfpi, amb_il;
    } rp = {
        (uint32_t)c->ibar, (uint32_t)c->jbar, (uint32_t)c->kbar,
        (uint32_t)(c->ibar + 2), (uint32_t)(c->jbar + 2), (uint32_t)(c->kbar + 2),
        (uint32_t)n_targets, (uint32_t)n_rays, (uint32_t)tgt_global_base, (uint32_t)max_out_rays,
        c->rfpi, c->amb_il
    };

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_raytrace_mm];
            [enc setBuffer:c->buf_targets        offset:0 atIndex:0];
            [enc setBuffer:c->buf_x              offset:0 atIndex:1];
            [enc setBuffer:c->buf_y              offset:0 atIndex:2];
            [enc setBuffer:c->buf_z              offset:0 atIndex:3];
            [enc setBuffer:c->buf_extcoe         offset:0 atIndex:4];
            [enc setBuffer:c->buf_rte_src        offset:0 atIndex:5];
            [enc setBuffer:c->buf_cell_index     offset:0 atIndex:6];
            [enc setBuffer:c->buf_cell_solid     offset:0 atIndex:7];
            [enc setBuffer:c->buf_face_il        offset:0 atIndex:8];
            [enc setBuffer:c->buf_face_btype     offset:0 atIndex:9];
            [enc setBuffer:c->buf_face_nom       offset:0 atIndex:10];
            [enc setBuffer:c->buf_q_inc          offset:0 atIndex:11];
            [enc setBuffer:g_rt_pkt.buf_out_f    offset:0 atIndex:12];
            [enc setBuffer:g_rt_pkt.buf_out_i    offset:0 atIndex:13];
            [enc setBuffer:g_rt_pkt.buf_out_cnt  offset:0 atIndex:14];
            [enc setBytes:&rp length:sizeof(rp) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_targets, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "raytrace_mm_init");
        }
    }
    fesetenv(&saved);

    if (cb_ok) {
        for (int t = 0; t < n_targets; ++t) q_inc_out64[t] = (double)c->q_inc_out[t];
        uint32_t raw_cnt = g_rt_pkt.out_cnt[0];
        int n_out = (raw_cnt > (uint32_t)max_out_rays) ? max_out_rays : (int)raw_cnt;
        if (n_out > 0) {
            memcpy(out_pkt_f_host, g_rt_pkt.out_f, (size_t)n_out * 9UL * sizeof(float));
            memcpy(out_pkt_i_host, g_rt_pkt.out_i, (size_t)n_out * 3UL * sizeof(int));
        }
        *n_out_rays = n_out;
    }
    pthread_mutex_unlock(&g_rt_lock);
    return cb_ok;
}

int fds_apple_radi_raytrace_mm_continue(
    int slot, int n_in_rays, int max_out_rays, int is_last_hop, int n_global_tgts,
    const float *in_pkt_f_host, const int *in_pkt_i_host,
    double *global_q_add64,
    float *out_pkt_f_host, int *out_pkt_i_host, int *n_out_rays)
{
    *n_out_rays = 0;
    if (!ensure_ext_pipelines() || n_in_rays <= 0 || slot < 0) return 0;
    pthread_mutex_lock(&g_rt_lock);
    RaytraceMeshCache *c = (g_rt_cache && slot < g_rt_cap) ? g_rt_cache[slot] : NULL;
    if (!c || !c->ready) { pthread_mutex_unlock(&g_rt_lock); return 0; }

    ensure_rt_pkt_scratch((size_t)n_in_rays, (size_t)max_out_rays);
    memcpy(g_rt_pkt.in_f, in_pkt_f_host, (size_t)n_in_rays * 9UL * sizeof(float));
    memcpy(g_rt_pkt.in_i, in_pkt_i_host, (size_t)n_in_rays * 3UL * sizeof(int));
    g_rt_pkt.out_cnt[0] = 0u;

    struct {
        uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, n_in_rays, max_out_rays, is_last_hop;
        float rfpi, amb_il;
    } cp = {
        (uint32_t)c->ibar, (uint32_t)c->jbar, (uint32_t)c->kbar,
        (uint32_t)(c->ibar + 2), (uint32_t)(c->jbar + 2), (uint32_t)(c->kbar + 2),
        (uint32_t)n_in_rays, (uint32_t)max_out_rays, (uint32_t)(is_last_hop ? 1u : 0u),
        c->rfpi, c->amb_il
    };

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_raytrace_cont];
            [enc setBuffer:g_rt_pkt.buf_in_f    offset:0 atIndex:0];
            [enc setBuffer:g_rt_pkt.buf_in_i    offset:0 atIndex:1];
            [enc setBuffer:c->buf_x             offset:0 atIndex:2];
            [enc setBuffer:c->buf_y             offset:0 atIndex:3];
            [enc setBuffer:c->buf_z             offset:0 atIndex:4];
            [enc setBuffer:c->buf_extcoe        offset:0 atIndex:5];
            [enc setBuffer:c->buf_rte_src       offset:0 atIndex:6];
            [enc setBuffer:c->buf_cell_index    offset:0 atIndex:7];
            [enc setBuffer:c->buf_cell_solid    offset:0 atIndex:8];
            [enc setBuffer:c->buf_face_il       offset:0 atIndex:9];
            [enc setBuffer:c->buf_face_btype    offset:0 atIndex:10];
            [enc setBuffer:c->buf_face_nom      offset:0 atIndex:11];
            [enc setBuffer:g_rt_pkt.buf_contrib offset:0 atIndex:12];
            [enc setBuffer:g_rt_pkt.buf_out_f   offset:0 atIndex:13];
            [enc setBuffer:g_rt_pkt.buf_out_i   offset:0 atIndex:14];
            [enc setBuffer:g_rt_pkt.buf_out_cnt offset:0 atIndex:15];
            [enc setBytes:&cp length:sizeof(cp) atIndex:16];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_in_rays, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_raytrace_cont, 256), 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "raytrace_mm_cont");
        }
    }
    fesetenv(&saved);

    if (cb_ok) {
        for (int r = 0; r < n_in_rays; ++r) {
            int gt = in_pkt_i_host[r * 3 + 1];
            if (gt >= 0 && gt < n_global_tgts) {
                global_q_add64[gt] += (double)g_rt_pkt.contrib[r];
            }
        }
        uint32_t raw_cnt = g_rt_pkt.out_cnt[0];
        int n_out = (raw_cnt > (uint32_t)max_out_rays) ? max_out_rays : (int)raw_cnt;
        if (n_out > 0) {
            memcpy(out_pkt_f_host, g_rt_pkt.out_f, (size_t)n_out * 9UL * sizeof(float));
            memcpy(out_pkt_i_host, g_rt_pkt.out_i, (size_t)n_out * 3UL * sizeof(int));
        }
        *n_out_rays = n_out;
    }
    pthread_mutex_unlock(&g_rt_lock);
    return cb_ok;
}

// ============================================================================
// 7. Feature 6: Resident-Step VELOCITY_PREDICTOR / CORRECTOR / KRES
// ============================================================================

typedef struct {
    int ready;
    int ibar, jbar, kbar;
    size_t n_u, n_v, n_w, n_reg;
    float *u;    id<MTLBuffer> buf_u;
    float *v;    id<MTLBuffer> buf_v;
    float *w;    id<MTLBuffer> buf_w;
    float *us;   id<MTLBuffer> buf_us;
    float *vs;   id<MTLBuffer> buf_vs;
    float *ws;   id<MTLBuffer> buf_ws;
    float *fvx;  id<MTLBuffer> buf_fvx;
    float *fvy;  id<MTLBuffer> buf_fvy;
    float *fvz;  id<MTLBuffer> buf_fvz;
    float *h;    id<MTLBuffer> buf_h;
    float *rdxn; id<MTLBuffer> buf_rdxn;
    float *rdyn; id<MTLBuffer> buf_rdyn;
    float *rdzn; id<MTLBuffer> buf_rdzn;
    float *kres; id<MTLBuffer> buf_kres;
} VeloStepCache;

static VeloStepCache **g_vs_cache = NULL;
static int g_vs_cap = 0;
static pthread_mutex_t g_vs_lock = PTHREAD_MUTEX_INITIALIZER;

static void free_vs_cache(VeloStepCache *c) {
    if (!c) return;
    FREE_SH(c->u, c->buf_u); FREE_SH(c->v, c->buf_v); FREE_SH(c->w, c->buf_w);
    FREE_SH(c->us, c->buf_us); FREE_SH(c->vs, c->buf_vs); FREE_SH(c->ws, c->buf_ws);
    FREE_SH(c->fvx, c->buf_fvx); FREE_SH(c->fvy, c->buf_fvy); FREE_SH(c->fvz, c->buf_fvz);
    FREE_SH(c->h, c->buf_h); FREE_SH(c->rdxn, c->buf_rdxn); FREE_SH(c->rdyn, c->buf_rdyn);
    FREE_SH(c->rdzn, c->buf_rdzn); FREE_SH(c->kres, c->buf_kres);
    c->ready = 0;
}

static VeloStepCache *get_vs_cache(int nm, int ibar, int jbar, int kbar) {
    if (nm < 0) return NULL;
    pthread_mutex_lock(&g_vs_lock);
    if (nm >= g_vs_cap) {
        int nc = (nm + 8 > g_vs_cap * 2) ? (nm + 8) : (g_vs_cap * 2);
        VeloStepCache **arr = (VeloStepCache **)calloc((size_t)nc, sizeof(VeloStepCache *));
        if (g_vs_cache) {
            memcpy(arr, g_vs_cache, (size_t)g_vs_cap * sizeof(VeloStepCache *));
            free(g_vs_cache);
        }
        g_vs_cache = arr;
        g_vs_cap = nc;
    }
    if (!g_vs_cache[nm]) g_vs_cache[nm] = (VeloStepCache *)calloc(1, sizeof(VeloStepCache));
    VeloStepCache *c = g_vs_cache[nm];
    if (!c->ready || c->ibar != ibar || c->jbar != jbar || c->kbar != kbar) {
        fenv_t saved; feholdexcept(&saved);
        @autoreleasepool {
            free_vs_cache(c);
            int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
            int nx_u = ibar + 3, ny_v = jbar + 3, nz_w = kbar + 3;
            c->ibar = ibar; c->jbar = jbar; c->kbar = kbar;
            c->n_u   = (size_t)nx_u * (size_t)ny_g * (size_t)nz_g;
            c->n_v   = (size_t)nx_g * (size_t)ny_v * (size_t)nz_g;
            c->n_w   = (size_t)nx_g * (size_t)ny_g * (size_t)nz_w;
            c->n_reg = (size_t)nx_g * (size_t)ny_g * (size_t)nz_g;
            ALLOC_SH(c->u,    c->buf_u,    float, c->n_u);
            ALLOC_SH(c->v,    c->buf_v,    float, c->n_v);
            ALLOC_SH(c->w,    c->buf_w,    float, c->n_w);
            ALLOC_SH(c->us,   c->buf_us,   float, c->n_u);
            ALLOC_SH(c->vs,   c->buf_vs,   float, c->n_v);
            ALLOC_SH(c->ws,   c->buf_ws,   float, c->n_w);
            ALLOC_SH(c->fvx,  c->buf_fvx,  float, c->n_reg);
            ALLOC_SH(c->fvy,  c->buf_fvy,  float, c->n_reg);
            ALLOC_SH(c->fvz,  c->buf_fvz,  float, c->n_reg);
            ALLOC_SH(c->h,    c->buf_h,    float, c->n_reg);
            ALLOC_SH(c->rdxn, c->buf_rdxn, float, (size_t)(ibar + 1));
            ALLOC_SH(c->rdyn, c->buf_rdyn, float, (size_t)(jbar + 1));
            ALLOC_SH(c->rdzn, c->buf_rdzn, float, (size_t)(kbar + 1));
            ALLOC_SH(c->kres, c->buf_kres, float, c->n_reg);
            c->ready = 1;
        }
        fesetenv(&saved);
    }
    pthread_mutex_unlock(&g_vs_lock);
    return c;
}

int fds_apple_velo_step_pred(
    int nm, int ibar, int jbar, int kbar, double dt,
    const double *u64, const double *v64, const double *w64,
    const double *fvx64, const double *fvy64, const double *fvz64, const double *h64,
    const double *rdxn64, const double *rdyn64, const double *rdzn64,
    double *us64, double *vs64, double *ws64)
{
    // GPU-H16: FP32 differencing of H/HS degrades discrete div(u)-D conservation from 1e-12 to 1e-5..1e-3.
    // Keep CPU FP64 path active unless explicitly opted-in for experimental FP32 benchmarking.
    const char *allow_fp32_step = getenv("FDS_METAL_RESIDENT_STEP_UNSAFE_FP32");
    if (!allow_fp32_step || atoi(allow_fp32_step) == 0) return 0;
    if (!ensure_ext_pipelines()) return 0;
    VeloStepCache *c = get_vs_cache(nm, ibar, jbar, kbar);
    if (!c || !c->ready) return 0;

    fds_metal_fast_f64_to_f32(u64,   c->u,   c->n_u);
    fds_metal_fast_f64_to_f32(v64,   c->v,   c->n_v);
    fds_metal_fast_f64_to_f32(w64,   c->w,   c->n_w);
    fds_metal_fast_f64_to_f32(us64,  c->us,  c->n_u);
    fds_metal_fast_f64_to_f32(vs64,  c->vs,  c->n_v);
    fds_metal_fast_f64_to_f32(ws64,  c->ws,  c->n_w);
    fds_metal_fast_f64_to_f32(fvx64, c->fvx, c->n_reg);
    fds_metal_fast_f64_to_f32(fvy64, c->fvy, c->n_reg);
    fds_metal_fast_f64_to_f32(fvz64, c->fvz, c->n_reg);
    fds_metal_fast_f64_to_f32(h64,   c->h,   c->n_reg);
    for (int i = 0; i <= ibar; ++i) c->rdxn[i] = (float)rdxn64[i];
    for (int j = 0; j <= jbar; ++j) c->rdyn[j] = (float)rdyn64[j];
    for (int k = 0; k <= kbar; ++k) c->rdzn[k] = (float)rdzn64[k];

    struct { uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, nx_u, ny_v, nz_w; float dt; } sp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)(ibar + 2), (uint32_t)(jbar + 2), (uint32_t)(kbar + 2),
        (uint32_t)(ibar + 3), (uint32_t)(jbar + 3), (uint32_t)(kbar + 3), (float)dt
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_velo_pred];
        [enc setBuffer:c->buf_u    offset:0 atIndex:0];
        [enc setBuffer:c->buf_v    offset:0 atIndex:1];
        [enc setBuffer:c->buf_w    offset:0 atIndex:2];
        [enc setBuffer:c->buf_fvx  offset:0 atIndex:3];
        [enc setBuffer:c->buf_fvy  offset:0 atIndex:4];
        [enc setBuffer:c->buf_fvz  offset:0 atIndex:5];
        [enc setBuffer:c->buf_h    offset:0 atIndex:6];
        [enc setBuffer:c->buf_rdxn offset:0 atIndex:7];
        [enc setBuffer:c->buf_rdyn offset:0 atIndex:8];
        [enc setBuffer:c->buf_rdzn offset:0 atIndex:9];
        [enc setBuffer:c->buf_us   offset:0 atIndex:10];
        [enc setBuffer:c->buf_vs   offset:0 atIndex:11];
        [enc setBuffer:c->buf_ws   offset:0 atIndex:12];
        [enc setBytes:&sp length:sizeof(sp) atIndex:13];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fds_metal_fast_f32_to_f64(c->us, us64, c->n_u);
    fds_metal_fast_f32_to_f64(c->vs, vs64, c->n_v);
    fds_metal_fast_f32_to_f64(c->ws, ws64, c->n_w);
    return 1;
}

int fds_apple_velo_step_corr(
    int nm, int ibar, int jbar, int kbar, double dt,
    double *u64, double *v64, double *w64,
    const double *us64, const double *vs64, const double *ws64,
    const double *fvx64, const double *fvy64, const double *fvz64, const double *hs64,
    const double *rdxn64, const double *rdyn64, const double *rdzn64)
{
    const char *allow_fp32_step = getenv("FDS_METAL_RESIDENT_STEP_UNSAFE_FP32");
    if (!allow_fp32_step || atoi(allow_fp32_step) == 0) return 0;
    if (!ensure_ext_pipelines()) return 0;
    VeloStepCache *c = get_vs_cache(nm, ibar, jbar, kbar);
    if (!c || !c->ready) return 0;

    fds_metal_fast_f64_to_f32(u64,   c->u,   c->n_u);
    fds_metal_fast_f64_to_f32(v64,   c->v,   c->n_v);
    fds_metal_fast_f64_to_f32(w64,   c->w,   c->n_w);
    fds_metal_fast_f64_to_f32(us64,  c->us,  c->n_u);
    fds_metal_fast_f64_to_f32(vs64,  c->vs,  c->n_v);
    fds_metal_fast_f64_to_f32(ws64,  c->ws,  c->n_w);
    fds_metal_fast_f64_to_f32(fvx64, c->fvx, c->n_reg);
    fds_metal_fast_f64_to_f32(fvy64, c->fvy, c->n_reg);
    fds_metal_fast_f64_to_f32(fvz64, c->fvz, c->n_reg);
    fds_metal_fast_f64_to_f32(hs64,  c->h,   c->n_reg);
    for (int i = 0; i <= ibar; ++i) c->rdxn[i] = (float)rdxn64[i];
    for (int j = 0; j <= jbar; ++j) c->rdyn[j] = (float)rdyn64[j];
    for (int k = 0; k <= kbar; ++k) c->rdzn[k] = (float)rdzn64[k];

    struct { uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, nx_u, ny_v, nz_w; float dt; } sp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)(ibar + 2), (uint32_t)(jbar + 2), (uint32_t)(kbar + 2),
        (uint32_t)(ibar + 3), (uint32_t)(jbar + 3), (uint32_t)(kbar + 3), (float)dt
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_velo_corr];
        [enc setBuffer:c->buf_u    offset:0 atIndex:0];
        [enc setBuffer:c->buf_v    offset:0 atIndex:1];
        [enc setBuffer:c->buf_w    offset:0 atIndex:2];
        [enc setBuffer:c->buf_us   offset:0 atIndex:3];
        [enc setBuffer:c->buf_vs   offset:0 atIndex:4];
        [enc setBuffer:c->buf_ws   offset:0 atIndex:5];
        [enc setBuffer:c->buf_fvx  offset:0 atIndex:6];
        [enc setBuffer:c->buf_fvy  offset:0 atIndex:7];
        [enc setBuffer:c->buf_fvz  offset:0 atIndex:8];
        [enc setBuffer:c->buf_h    offset:0 atIndex:9];
        [enc setBuffer:c->buf_rdxn offset:0 atIndex:10];
        [enc setBuffer:c->buf_rdyn offset:0 atIndex:11];
        [enc setBuffer:c->buf_rdzn offset:0 atIndex:12];
        [enc setBytes:&sp length:sizeof(sp) atIndex:13];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fds_metal_fast_f32_to_f64(c->u, u64, c->n_u);
    fds_metal_fast_f32_to_f64(c->v, v64, c->n_v);
    fds_metal_fast_f32_to_f64(c->w, w64, c->n_w);
    return 1;
}

int fds_apple_velo_kres_3d(
    int nm, int ibar, int jbar, int kbar,
    const double *u64, const double *v64, const double *w64, double *kres64)
{
    if (!ensure_ext_pipelines()) return 0;
    VeloStepCache *c = get_vs_cache(nm, ibar, jbar, kbar);
    if (!c || !c->ready) return 0;

    fds_metal_fast_f64_to_f32(u64,    c->u,    c->n_u);
    fds_metal_fast_f64_to_f32(v64,    c->v,    c->n_v);
    fds_metal_fast_f64_to_f32(w64,    c->w,    c->n_w);
    fds_metal_fast_f64_to_f32(kres64, c->kres, c->n_reg);

    struct { uint32_t ibar, jbar, kbar, nx_g, ny_g, nz_g, nx_u, ny_v, nz_w; float dt; } sp = {
        (uint32_t)ibar, (uint32_t)jbar, (uint32_t)kbar,
        (uint32_t)(ibar + 2), (uint32_t)(jbar + 2), (uint32_t)(kbar + 2),
        (uint32_t)(ibar + 3), (uint32_t)(jbar + 3), (uint32_t)(kbar + 3), 0.0f
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [fds_metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_velo_kres];
        [enc setBuffer:c->buf_u    offset:0 atIndex:0];
        [enc setBuffer:c->buf_v    offset:0 atIndex:1];
        [enc setBuffer:c->buf_w    offset:0 atIndex:2];
        [enc setBuffer:c->buf_kres offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fds_metal_fast_f32_to_f64(c->kres, kres64, c->n_reg);
    return 1;
}

void fds_apple_ext_shutdown(void) {
    @autoreleasepool {
        pthread_mutex_lock(&g_rk_lock);
        if (g_rk_cache) {
            for (int i = 0; i < g_rk_cap; ++i) {
                if (g_rk_cache[i]) { free_rk_cache(g_rk_cache[i]); free(g_rk_cache[i]); }
            }
            free(g_rk_cache); g_rk_cache = NULL; g_rk_cap = 0;
        }
        FREE_SH(g_gray_tab.z2y,        g_gray_tab.buf_z2y);
        FREE_SH(g_gray_tab.y2radcal,   g_gray_tab.buf_y2radcal);
        FREE_SH(g_gray_tab.kappa_cond, g_gray_tab.buf_kappa_cond);
        FREE_SH(g_gray_tab.mwr_z,      g_gray_tab.buf_mwr_z);
        FREE_SH(g_gray_tab.radcal_idx, g_gray_tab.buf_radcal_idx);
        FREE_SH(g_gray_tab.radcal_tab, g_gray_tab.buf_radcal_tab);
        g_gray_tab.ready = 0;
        pthread_mutex_unlock(&g_rk_lock);

        pthread_mutex_lock(&g_te_lock);
        if (g_te_cache) {
            for (int i = 0; i < g_te_cap; ++i) {
                if (g_te_cache[i]) { free_te_cache(g_te_cache[i]); free(g_te_cache[i]); }
            }
            free(g_te_cache); g_te_cache = NULL; g_te_cap = 0;
        }
        pthread_mutex_unlock(&g_te_lock);

        pthread_mutex_lock(&g_ht3d_lock);
        if (g_ht3d_slots) {
            for (int i = 0; i < g_ht3d_cap; ++i) {
                if (g_ht3d_slots[i]) { free_ht3d_slot(g_ht3d_slots[i]); free(g_ht3d_slots[i]); }
            }
            free(g_ht3d_slots); g_ht3d_slots = NULL; g_ht3d_cap = 0;
        }
        if (g_exch_slots) {
            for (int i = 0; i < g_exch_cap; ++i) {
                if (g_exch_slots[i]) { free_exch_slot(g_exch_slots[i]); free(g_exch_slots[i]); }
            }
            free(g_exch_slots); g_exch_slots = NULL; g_exch_cap = 0;
        }
        pthread_mutex_unlock(&g_ht3d_lock);

        pthread_mutex_lock(&g_rt_lock);
        if (g_rt_cache) {
            for (int i = 0; i < g_rt_cap; ++i) {
                if (g_rt_cache[i]) { free_rt_cache(g_rt_cache[i]); free(g_rt_cache[i]); }
            }
            free(g_rt_cache); g_rt_cache = NULL; g_rt_cap = 0;
        }
        FREE_SH(g_rt_pkt.in_f,    g_rt_pkt.buf_in_f);
        FREE_SH(g_rt_pkt.in_i,    g_rt_pkt.buf_in_i);
        FREE_SH(g_rt_pkt.contrib, g_rt_pkt.buf_contrib);
        FREE_SH(g_rt_pkt.out_f,   g_rt_pkt.buf_out_f);
        FREE_SH(g_rt_pkt.out_i,   g_rt_pkt.buf_out_i);
        FREE_SH(g_rt_pkt.out_cnt, g_rt_pkt.buf_out_cnt);
        g_rt_pkt.cap_in = 0; g_rt_pkt.cap_out = 0;
        pthread_mutex_unlock(&g_rt_lock);

        pthread_mutex_lock(&g_vs_lock);
        if (g_vs_cache) {
            for (int i = 0; i < g_vs_cap; ++i) {
                if (g_vs_cache[i]) { free_vs_cache(g_vs_cache[i]); free(g_vs_cache[i]); }
            }
            free(g_vs_cache); g_vs_cache = NULL; g_vs_cap = 0;
        }
        pthread_mutex_unlock(&g_vs_lock);
    }
}

#endif // WITH_APPLE_SILICON
