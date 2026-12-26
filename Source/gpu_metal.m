// Apple Metal 3+ & Accelerate Unified-Memory Backend for FDS
// Compatible with macOS 13.0+ (ARC) and Apple M1-M5 hardware.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#include <fenv.h>
#include <mach-o/dyld.h>
#include <simd/simd.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t ibar;
    uint32_t jbar;
    uint32_t kbar;
    uint32_t nti;
    uint32_t ntj;
    uint32_t ntk;
    uint32_t na_total;
    uint32_t na_oct;
    uint32_t n_chunks;
    uint32_t a_stride;
    int32_t  istep;
    int32_t  jstep;
    int32_t  kstep;
    uint32_t rad_diff_scheme;
    uint32_t n_exp_weight;
    uint32_t diag_offset;
    uint32_t ang_base;
    uint32_t n_cells;
    float    f_exp_weight_max;
    float    rdtau_exp_weight;
    float    il_ambient_f;
    float    two_eps_f;
    simd_float2 f_exp_weight_max_df;
    simd_float2 rdtau_exp_weight_df;
    simd_float2 il_ambient_df;
    simd_float2 two_eps_df;
    uint32_t uiid_base_chunk;
    uint32_t pad0;
} FVDOMSweepParams;

typedef struct {
    simd_float2 axl_df;
    simd_float2 ayl_df;
    simd_float2 azl_df;
    simd_float2 rx_df;
    simd_float2 ry_df;
    simd_float2 rz_df;
    simd_float2 rsa_df;
    simd_float2 src_fac_df;
    simd_float2 weight_df;
    float    axl_f;
    float    ayl_f;
    float    azl_f;
    float    rx_f;
    float    ry_f;
    float    rz_f;
    float    rsa_f;
    float    src_fac_f;
    float    weight_f;
    uint32_t orig_ia;
    uint32_t pad0;
} AngleData;

static inline simd_float2 double_to_df64(double d) {
    float hi = (float)d;
    float lo = (float)(d - (double)hi);
    return (simd_float2){hi, lo};
}

static inline double df64_to_double(simd_float2 v) {
    return (double)v.x + (double)v.y;
}

// Embedded fallback MSL source identical to Source/gpu_metal_kernels.metal
static const char* kFdsMetalKernelSource =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"#pragma clang fp reassociate(off)\n"
"#pragma clang fp contract(off)\n"
"inline float2 df_from_f(float a) { return float2(a, 0.0f); }\n"
"inline float2 df_two_sum(float a, float b) {\n"
"    float s = a + b; float v = s - a;\n"
"    return float2(s, (a - (s - v)) + (b - v));\n"
"}\n"
"inline float2 df_quick_two_sum(float a, float b) {\n"
"    float s = a + b; return float2(s, b - (s - a));\n"
"}\n"
"inline float2 df_two_prod(float a, float b) {\n"
"    float p = a * b; return float2(p, fma(a, b, -p));\n"
"}\n"
"inline float2 df_add(float2 a, float2 b) {\n"
"    float2 s = df_two_sum(a.x, b.x); float2 t = df_two_sum(a.y, b.y);\n"
"    s.y += t.x; s = df_quick_two_sum(s.x, s.y); s.y += t.y;\n"
"    return df_quick_two_sum(s.x, s.y);\n"
"}\n"
"inline float2 df_sub(float2 a, float2 b) { return df_add(a, float2(-b.x, -b.y)); }\n"
"inline float2 df_mul(float2 a, float2 b) {\n"
"    float2 p = df_two_prod(a.x, b.x); p.y += a.x * b.y + a.y * b.x;\n"
"    return df_quick_two_sum(p.x, p.y);\n"
"}\n"
"inline float2 df_mul_f(float2 a, float b) {\n"
"    float2 p = df_two_prod(a.x, b); p.y += a.y * b;\n"
"    return df_quick_two_sum(p.x, p.y);\n"
"}\n"
"inline float2 df_div(float2 a, float2 b) {\n"
"    float q1 = a.x / b.x; float2 r = df_sub(a, df_mul_f(b, q1));\n"
"    float q2 = r.x / b.x; r = df_sub(r, df_mul_f(b, q2));\n"
"    float q3 = r.x / b.x;\n"
"    return df_add(df_two_sum(q1, q2), df_from_f(q3));\n"
"}\n"
"inline float2 df_max0(float2 a) {\n"
"    return (a.x > 0.0f || (a.x == 0.0f && a.y > 0.0f)) ? a : float2(0.0f, 0.0f);\n"
"}\n"
"inline bool df_is_neg(float2 a) {\n"
"    return (a.x < 0.0f) || (a.x == 0.0f && a.y < 0.0f);\n"
"}\n"
"inline float2 df_simd_sum(float2 v) {\n"
"    for (ushort mask = 16; mask > 0; mask >>= 1) {\n"
"        v = df_add(v, simd_shuffle_xor(v, mask));\n"
"    }\n"
"    return v;\n"
"}\n"
"struct FVDOMSweepParams {\n"
"    uint ibar; uint jbar; uint kbar; uint nti; uint ntj; uint ntk;\n"
"    uint na_total; uint na_oct; uint n_chunks; uint a_stride;\n"
"    int istep; int jstep; int kstep;\n"
"    uint rad_diff_scheme; uint n_exp_weight; uint diag_offset; uint ang_base; uint n_cells;\n"
"    float f_exp_weight_max; float rdtau_exp_weight; float il_ambient_f; float two_eps_f;\n"
"    float2 f_exp_weight_max_df; float2 rdtau_exp_weight_df; float2 il_ambient_df; float2 two_eps_df;\n"
"    uint uiid_base_chunk; uint pad0;\n"
"};\n"
"struct AngleData {\n"
"    float2 axl_df; float2 ayl_df; float2 azl_df; float2 rx_df; float2 ry_df; float2 rz_df;\n"
"    float2 rsa_df; float2 src_fac_df; float2 weight_df;\n"
"    float axl_f; float ayl_f; float azl_f; float rx_f; float ry_f; float rz_f;\n"
"    float rsa_f; float src_fac_f; float weight_f;\n"
"    uint orig_ia; uint pad0;\n"
"};\n"
"kernel void fvdom_fill_entry_planes_fp32(\n"
"    constant FVDOMSweepParams& P [[buffer(0)]], device const AngleData* angles [[buffer(1)]],\n"
"    device const float* xf_bval [[buffer(2)]], device const float* yf_bval [[buffer(3)]], device const float* zf_bval [[buffer(4)]],\n"
"    device const int* xf_interp_slot [[buffer(5)]], device const int* yf_interp_slot [[buffer(6)]], device const int* zf_interp_slot [[buffer(7)]],\n"
"    device const float* interp_bval [[buffer(8)]],\n"
"    device float* xf_planes [[buffer(9)]], device float* yf_planes [[buffer(10)]], device float* zf_planes [[buffer(11)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint idx2 = gid.x; uint a_loc = gid.y;\n"
"    if (a_loc >= P.a_stride) return;\n"
"    uint orig_ia = (a_loc < P.na_oct) ? angles[P.ang_base + a_loc].orig_ia : 0u;\n"
"    uint jk_max = P.jbar * P.kbar;\n"
"    if (idx2 < jk_max) {\n"
"        float val = P.il_ambient_f;\n"
"        if (a_loc < P.na_oct) { int islot = xf_interp_slot[idx2]; val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : xf_bval[idx2]; }\n"
"        xf_planes[idx2 * P.a_stride + a_loc] = val;\n"
"    }\n"
"    uint ik_max = P.ibar * P.kbar;\n"
"    if (idx2 < ik_max) {\n"
"        float val = P.il_ambient_f;\n"
"        if (a_loc < P.na_oct) { int islot = yf_interp_slot[idx2]; val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : yf_bval[idx2]; }\n"
"        yf_planes[idx2 * P.a_stride + a_loc] = val;\n"
"    }\n"
"    uint ij_max = P.ibar * P.jbar;\n"
"    if (idx2 < ij_max) {\n"
"        float val = P.il_ambient_f;\n"
"        if (a_loc < P.na_oct) { int islot = zf_interp_slot[idx2]; val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : zf_bval[idx2]; }\n"
"        zf_planes[idx2 * P.a_stride + a_loc] = val;\n"
"    }\n"
"}\n"
"kernel void fvdom_fill_entry_planes_df64(\n"
"    constant FVDOMSweepParams& P [[buffer(0)]], device const AngleData* angles [[buffer(1)]],\n"
"    device const float2* xf_bval [[buffer(2)]], device const float2* yf_bval [[buffer(3)]], device const float2* zf_bval [[buffer(4)]],\n"
"    device const int* xf_interp_slot [[buffer(5)]], device const int* yf_interp_slot [[buffer(6)]], device const int* zf_interp_slot [[buffer(7)]],\n"
"    device const float2* interp_bval [[buffer(8)]],\n"
"    device float2* xf_planes [[buffer(9)]], device float2* yf_planes [[buffer(10)]], device float2* zf_planes [[buffer(11)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint idx2 = gid.x; uint a_loc = gid.y;\n"
"    if (a_loc >= P.a_stride) return;\n"
"    uint orig_ia = (a_loc < P.na_oct) ? angles[P.ang_base + a_loc].orig_ia : 0u;\n"
"    uint jk_max = P.jbar * P.kbar;\n"
"    if (idx2 < jk_max) {\n"
"        float2 val = P.il_ambient_df;\n"
"        if (a_loc < P.na_oct) { int islot = xf_interp_slot[idx2]; val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : xf_bval[idx2]; }\n"
"        xf_planes[idx2 * P.a_stride + a_loc] = val;\n"
"    }\n"
"    uint ik_max = P.ibar * P.kbar;\n"
"    if (idx2 < ik_max) {\n"
"        float2 val = P.il_ambient_df;\n"
"        if (a_loc < P.na_oct) { int islot = yf_interp_slot[idx2]; val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : yf_bval[idx2]; }\n"
"        yf_planes[idx2 * P.a_stride + a_loc] = val;\n"
"    }\n"
"    uint ij_max = P.ibar * P.jbar;\n"
"    if (idx2 < ij_max) {\n"
"        float2 val = P.il_ambient_df;\n"
"        if (a_loc < P.na_oct) { int islot = zf_interp_slot[idx2]; val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : zf_bval[idx2]; }\n"
"        zf_planes[idx2 * P.a_stride + a_loc] = val;\n"
"    }\n"
"}\n"
"kernel void fvdom_sweep_tile_fp32(\n"
"    constant FVDOMSweepParams& P [[buffer(0)]], device const uint* tile_coords [[buffer(1)]], device const AngleData* angles [[buffer(2)]],\n"
"    device const float* dx [[buffer(3)]], device const float* dy [[buffer(4)]], device const float* dz [[buffer(5)]],\n"
"    device const float* rdx [[buffer(6)]], device const float* rdy [[buffer(7)]], device const float* rdz [[buffer(8)]],\n"
"    device const float* exp_a [[buffer(9)]], device const float* exp_b [[buffer(10)]],\n"
"    device const float* extcoe [[buffer(11)]], device const float* rte_src [[buffer(12)]],\n"
"    device const int* cell_spec [[buffer(13)]], device const int* spec_walls [[buffer(14)]], device const float* wall_bval [[buffer(15)]],\n"
"    device const uint* cell_cap [[buffer(16)]], device const uint* cap_slot [[buffer(17)]], device const uchar* cap_kind [[buffer(18)]],\n"
"    device float* xf_planes [[buffer(19)]], device float* yf_planes [[buffer(20)]], device float* zf_planes [[buffer(21)]],\n"
"    device float* uiid_chunks [[buffer(22)]], device float* cap_out [[buffer(23)]],\n"
"    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    threadgroup float tg_zf[64][32]; threadgroup float tg_ext[512]; threadgroup float tg_src[512]; threadgroup int tg_spec[512];\n"
"    uint packed = tile_coords[P.diag_offset + tgid.x];\n"
"    uint ti_s = packed & 0x3FFu; uint tj_s = (packed >> 10) & 0x3FFu; uint tk_s = (packed >> 20) & 0x3FFu;\n"
"    uint chunk = tgid.y; uint a_loc = chunk * 32u + tid; bool active = (a_loc < P.na_oct);\n"
"    uint ibar = P.ibar; uint jbar = P.jbar; uint kbar = P.kbar;\n"
"    for (uint m = tid; m < 512u; m += 32u) {\n"
"        uint il = m & 7u; uint jl = (m >> 3) & 7u; uint kl = (m >> 6) & 7u;\n"
"        uint isw = ti_s * 8u + il; uint jsw = tj_s * 8u + jl; uint ksw = tk_s * 8u + kl;\n"
"        if (isw < ibar && jsw < jbar && ksw < kbar) {\n"
"            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"            uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);\n"
"            uint gidx = ig + ibar * (jg + jbar * kg);\n"
"            tg_ext[m] = extcoe[gidx]; tg_src[m] = rte_src[gidx]; tg_spec[m] = cell_spec[gidx];\n"
"        } else { tg_ext[m] = 0.0f; tg_src[m] = 0.0f; tg_spec[m] = -1; }\n"
"    }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    AngleData ang = angles[P.ang_base + (active ? a_loc : 0u)];\n"
"    float axl = ang.axl_f; float ayl = ang.ayl_f; float azl = ang.azl_f;\n"
"    float rx = ang.rx_f; float ry = ang.ry_f; float rz = ang.rz_f;\n"
"    float rsa = ang.rsa_f; float src_fac = ang.src_fac_f;\n"
"    float weight = active ? ang.weight_f : 0.0f; uint orig_ia = ang.orig_ia;\n"
"    uint face_x_idx = (P.istep > 0) ? 0u : 1u; uint face_y_idx = (P.jstep > 0) ? 2u : 3u; uint face_z_idx = (P.kstep > 0) ? 4u : 5u;\n"
"    uint ni_lim = min(8u, ibar - ti_s * 8u); uint nj_lim = min(8u, jbar - tj_s * 8u); uint nk_lim = min(8u, kbar - tk_s * 8u);\n"
"    for (uint jl = 0; jl < nj_lim; ++jl) {\n"
"        uint jsw = tj_s * 8u + jl; uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"        for (uint il = 0; il < ni_lim; ++il) {\n"
"            uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"            uint z_off = ((tk_s * jbar + jg) * ibar + ig) * P.a_stride + a_loc;\n"
"            tg_zf[(jl << 3) | il][tid] = active ? zf_planes[z_off] : 0.0f;\n"
"        }\n"
"    }\n"
"    for (uint kl = 0; kl < nk_lim; ++kl) {\n"
"        uint ksw = tk_s * 8u + kl; uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);\n"
"        float dzk = dz[kg]; float rdzk = rdz[kg]; float az = azl * rdzk; float cz = dzk * rz;\n"
"        float yf_k[8];\n"
"        for (uint il = 0; il < ni_lim; ++il) {\n"
"            uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"            uint y_off = ((tj_s * kbar + kg) * ibar + ig) * P.a_stride + a_loc;\n"
"            yf_k[il] = active ? yf_planes[y_off] : 0.0f;\n"
"        }\n"
"        for (uint jl = 0; jl < nj_lim; ++jl) {\n"
"            uint jsw = tj_s * 8u + jl; uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"            float dyj = dy[jg]; float rdyj = rdy[jg]; float ay = ayl * rdyj; float cy = dyj * ry;\n"
"            uint x_off = ((ti_s * kbar + kg) * jbar + jg) * P.a_stride + a_loc;\n"
"            float xu = active ? xf_planes[x_off] : 0.0f;\n"
"            for (uint il = 0; il < ni_lim; ++il) {\n"
"                uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"                uint m = (kl << 6) | (jl << 3) | il; uint gidx = ig + ibar * (jg + jbar * kg);\n"
"                float kap = tg_ext[m]; float src = tg_src[m]; int sp = tg_spec[m];\n"
"                float ilc = 0.0f, xd = 0.0f, yd = 0.0f, zd = 0.0f;\n"
"                if (sp < 0) { ilc = P.il_ambient_f; xd = ilc; yd = ilc; zd = ilc; }\n"
"                else {\n"
"                    float dxi = dx[ig]; float rdxi = rdx[ig]; float ax = axl * rdxi; float cx = dxi * rx;\n"
"                    float fx = 2.0f, fy = 2.0f, fz = 2.0f;\n"
"                    if (P.rad_diff_scheme == 1u) { fx = 1.0f; fy = 1.0f; fz = 1.0f; }\n"
"                    else if (kap > P.two_eps_f) {\n"
"                        float fx_raw = kap * cx;\n"
"                        if (fx_raw >= P.f_exp_weight_max) { float t = fx_raw / P.rdtau_exp_weight; fx = t / (t - 1.0f); }\n"
"                        else { int it = clamp((int)fx_raw, 0, (int)P.n_exp_weight - 1); fx = exp_a[it] + fx_raw * exp_b[it]; }\n"
"                        float fy_raw = kap * cy;\n"
"                        if (fy_raw >= P.f_exp_weight_max) { float t = fy_raw / P.rdtau_exp_weight; fy = t / (t - 1.0f); }\n"
"                        else { int it = clamp((int)fy_raw, 0, (int)P.n_exp_weight - 1); fy = exp_a[it] + fy_raw * exp_b[it]; }\n"
"                        float fz_raw = kap * cz;\n"
"                        if (fz_raw >= P.f_exp_weight_max) { float t = fz_raw / P.rdtau_exp_weight; fz = t / (t - 1.0f); }\n"
"                        else { int it = clamp((int)fz_raw, 0, (int)P.n_exp_weight - 1); fz = exp_a[it] + fz_raw * exp_b[it]; }\n"
"                    }\n"
"                    float xul = xu; float yul = yf_k[il]; float zul = tg_zf[(jl << 3) | il][tid];\n"
"                    if (sp > 0) {\n"
"                        uint bw = (uint)(sp - 1) * 6u;\n"
"                        int iwx = spec_walls[bw + face_x_idx]; int iwy = spec_walls[bw + face_y_idx]; int iwz = spec_walls[bw + face_z_idx];\n"
"                        if (iwx > 0) xul = wall_bval[iwx - 1]; if (iwy > 0) yul = wall_bval[iwy - 1]; if (iwz > 0) zul = wall_bval[iwz - 1];\n"
"                    }\n"
"                    float bx = ax * fx; float by = ay * fy; float bz = az * fz;\n"
"                    float rap = 1.0f / (bx + by + bz + kap * rsa);\n"
"                    ilc = rap * (bx * xul + by * yul + bz * zul + src_fac * src);\n"
"                    if (sp > 0) ilc = max(0.0f, ilc);\n"
"                    xd = fx * ilc - (fx - 1.0f) * xul; yd = fy * ilc - (fy - 1.0f) * yul; zd = fz * ilc - (fz - 1.0f) * zul;\n"
"                    if (min(min(ilc, xd), min(yd, zd)) < 0.0f) {\n"
"                        ilc = max(0.0f, ilc);\n"
"                        if (P.rad_diff_scheme != 1u) {\n"
"                            bool m0 = false, m1 = false, m2 = false;\n"
"                            float fwx = fx, fwy = fy, fwz = fz, fwxd = fx, fwyd = fy, fwzd = fz;\n"
"                            for (int nit = 0; nit < 3; ++nit) {\n"
"                                bool added = false;\n"
"                                if (!m0 && xd < 0.0f) { m0 = true; added = true; }\n"
"                                if (!m1 && yd < 0.0f) { m1 = true; added = true; }\n"
"                                if (!m2 && zd < 0.0f) { m2 = true; added = true; }\n"
"                                if (!added) break;\n"
"                                if (m0) { xd = 0.0f; fwx = 1.0f; fwxd = 0.0f; }\n"
"                                if (m1) { yd = 0.0f; fwy = 1.0f; fwyd = 0.0f; }\n"
"                                if (m2) { zd = 0.0f; fwz = 1.0f; fwzd = 0.0f; }\n"
"                                float asum = ax * fwxd + ay * fwyd + az * fwzd;\n"
"                                float aiusum = ax * fwx * xul + ay * fwy * yul + az * fwz * zul;\n"
"                                ilc = max(0.0f, (aiusum + src_fac * src) / (asum + kap * rsa));\n"
"                                if (!m0) xd = fwx * ilc - (fwx - 1.0f) * xul;\n"
"                                if (!m1) yd = fwy * ilc - (fwy - 1.0f) * yul;\n"
"                                if (!m2) zd = fwz * ilc - (fwz - 1.0f) * zul;\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                }\n"
"                xu = xd; yf_k[il] = yd; tg_zf[(jl << 3) | il][tid] = zd;\n"
"                uint cap_meta = cell_cap[gidx];\n"
"                if (cap_meta != 0u && active) {\n"
"                    uint cnt = cap_meta >> 24; uint start = cap_meta & 0xFFFFFFu;\n"
"                    for (uint c = 0u; c < cnt; ++c) {\n"
"                        uint sl = cap_slot[start + c]; uchar kd = cap_kind[start + c];\n"
"                        float cval = ilc;\n"
"                        if (kd == 1u) cval = xd; else if (kd == 2u) cval = yd; else if (kd == 3u) cval = zd;\n"
"                        cap_out[sl * P.na_total + orig_ia] = cval;\n"
"                    }\n"
"                }\n"
"                float gsum = simd_sum(weight * ilc);\n"
"                if (tid == 0u) uiid_chunks[(P.uiid_base_chunk + chunk) * P.n_cells + gidx] += gsum;\n"
"            }\n"
"            if (ti_s + 1u < P.nti && active) xf_planes[(((ti_s + 1u) * kbar + kg) * jbar + jg) * P.a_stride + a_loc] = xu;\n"
"        }\n"
"        if (tj_s + 1u < P.ntj && active) {\n"
"            for (uint il = 0; il < ni_lim; ++il) {\n"
"                uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"                yf_planes[(((tj_s + 1u) * kbar + kg) * ibar + ig) * P.a_stride + a_loc] = yf_k[il];\n"
"            }\n"
"        }\n"
"    }\n"
"    if (tk_s + 1u < P.ntk && active) {\n"
"        for (uint jl = 0; jl < nj_lim; ++jl) {\n"
"            uint jsw = tj_s * 8u + jl; uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"            for (uint il = 0; il < ni_lim; ++il) {\n"
"                uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"                zf_planes[(((tk_s + 1u) * jbar + jg) * ibar + ig) * P.a_stride + a_loc] = tg_zf[(jl << 3) | il][tid];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"kernel void fvdom_sweep_tile_df64(\n"
"    constant FVDOMSweepParams& P [[buffer(0)]], device const uint* tile_coords [[buffer(1)]], device const AngleData* angles [[buffer(2)]],\n"
"    device const float2* dx [[buffer(3)]], device const float2* dy [[buffer(4)]], device const float2* dz [[buffer(5)]],\n"
"    device const float2* rdx [[buffer(6)]], device const float2* rdy [[buffer(7)]], device const float2* rdz [[buffer(8)]],\n"
"    device const float2* exp_a [[buffer(9)]], device const float2* exp_b [[buffer(10)]],\n"
"    device const float2* extcoe [[buffer(11)]], device const float2* rte_src [[buffer(12)]],\n"
"    device const int* cell_spec [[buffer(13)]], device const int* spec_walls [[buffer(14)]], device const float2* wall_bval [[buffer(15)]],\n"
"    device const uint* cell_cap [[buffer(16)]], device const uint* cap_slot [[buffer(17)]], device const uchar* cap_kind [[buffer(18)]],\n"
"    device float2* xf_planes [[buffer(19)]], device float2* yf_planes [[buffer(20)]], device float2* zf_planes [[buffer(21)]],\n"
"    device float2* uiid_chunks [[buffer(22)]], device float2* cap_out [[buffer(23)]],\n"
"    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    threadgroup float2 tg_zf[64][32]; threadgroup float2 tg_ext[512]; threadgroup float2 tg_src[512]; threadgroup int tg_spec[512];\n"
"    uint packed = tile_coords[P.diag_offset + tgid.x];\n"
"    uint ti_s = packed & 0x3FFu; uint tj_s = (packed >> 10) & 0x3FFu; uint tk_s = (packed >> 20) & 0x3FFu;\n"
"    uint chunk = tgid.y; uint a_loc = chunk * 32u + tid; bool active = (a_loc < P.na_oct);\n"
"    uint ibar = P.ibar; uint jbar = P.jbar; uint kbar = P.kbar;\n"
"    for (uint m = tid; m < 512u; m += 32u) {\n"
"        uint il = m & 7u; uint jl = (m >> 3) & 7u; uint kl = (m >> 6) & 7u;\n"
"        uint isw = ti_s * 8u + il; uint jsw = tj_s * 8u + jl; uint ksw = tk_s * 8u + kl;\n"
"        if (isw < ibar && jsw < jbar && ksw < kbar) {\n"
"            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"            uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);\n"
"            uint gidx = ig + ibar * (jg + jbar * kg);\n"
"            tg_ext[m] = extcoe[gidx]; tg_src[m] = rte_src[gidx]; tg_spec[m] = cell_spec[gidx];\n"
"        } else { tg_ext[m] = float2(0.0f); tg_src[m] = float2(0.0f); tg_spec[m] = -1; }\n"
"    }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    AngleData ang = angles[P.ang_base + (active ? a_loc : 0u)];\n"
"    float2 axl = ang.axl_df; float2 ayl = ang.ayl_df; float2 azl = ang.azl_df;\n"
"    float2 rx = ang.rx_df; float2 ry = ang.ry_df; float2 rz = ang.rz_df;\n"
"    float2 rsa = ang.rsa_df; float2 src_fac = ang.src_fac_df;\n"
"    float2 weight = active ? ang.weight_df : float2(0.0f); uint orig_ia = ang.orig_ia;\n"
"    uint face_x_idx = (P.istep > 0) ? 0u : 1u; uint face_y_idx = (P.jstep > 0) ? 2u : 3u; uint face_z_idx = (P.kstep > 0) ? 4u : 5u;\n"
"    uint ni_lim = min(8u, ibar - ti_s * 8u); uint nj_lim = min(8u, jbar - tj_s * 8u); uint nk_lim = min(8u, kbar - tk_s * 8u);\n"
"    for (uint jl = 0; jl < nj_lim; ++jl) {\n"
"        uint jsw = tj_s * 8u + jl; uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"        for (uint il = 0; il < ni_lim; ++il) {\n"
"            uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"            uint z_off = ((tk_s * jbar + jg) * ibar + ig) * P.a_stride + a_loc;\n"
"            tg_zf[(jl << 3) | il][tid] = active ? zf_planes[z_off] : float2(0.0f);\n"
"        }\n"
"    }\n"
"    float2 one_df = float2(1.0f, 0.0f); float2 two_df = float2(2.0f, 0.0f);\n"
"    for (uint kl = 0; kl < nk_lim; ++kl) {\n"
"        uint ksw = tk_s * 8u + kl; uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);\n"
"        float2 dzk = dz[kg]; float2 rdzk = rdz[kg]; float2 az = df_mul(azl, rdzk); float2 cz = df_mul(dzk, rz);\n"
"        float2 yf_k[8];\n"
"        for (uint il = 0; il < ni_lim; ++il) {\n"
"            uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"            uint y_off = ((tj_s * kbar + kg) * ibar + ig) * P.a_stride + a_loc;\n"
"            yf_k[il] = active ? yf_planes[y_off] : float2(0.0f);\n"
"        }\n"
"        for (uint jl = 0; jl < nj_lim; ++jl) {\n"
"            uint jsw = tj_s * 8u + jl; uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"            float2 dyj = dy[jg]; float2 rdyj = rdy[jg]; float2 ay = df_mul(ayl, rdyj); float2 cy = df_mul(dyj, ry);\n"
"            uint x_off = ((ti_s * kbar + kg) * jbar + jg) * P.a_stride + a_loc;\n"
"            float2 xu = active ? xf_planes[x_off] : float2(0.0f);\n"
"            for (uint il = 0; il < ni_lim; ++il) {\n"
"                uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"                uint m = (kl << 6) | (jl << 3) | il; uint gidx = ig + ibar * (jg + jbar * kg);\n"
"                float2 kap = tg_ext[m]; float2 src = tg_src[m]; int sp = tg_spec[m];\n"
"                float2 ilc = float2(0.0f), xd = float2(0.0f), yd = float2(0.0f), zd = float2(0.0f);\n"
"                if (sp < 0) { ilc = P.il_ambient_df; xd = ilc; yd = ilc; zd = ilc; }\n"
"                else {\n"
"                    float2 dxi = dx[ig]; float2 rdxi = rdx[ig]; float2 ax = df_mul(axl, rdxi); float2 cx = df_mul(dxi, rx);\n"
"                    float2 fx = two_df, fy = two_df, fz = two_df;\n"
"                    if (P.rad_diff_scheme == 1u) { fx = one_df; fy = one_df; fz = one_df; }\n"
"                    else if (df_is_neg(df_sub(P.two_eps_df, kap))) {\n"
"                        float2 fx_raw = df_mul(kap, cx);\n"
"                        if (!df_is_neg(df_sub(fx_raw, P.f_exp_weight_max_df))) { float2 t = df_div(fx_raw, P.rdtau_exp_weight_df); fx = df_div(t, df_sub(t, one_df)); }\n"
"                        else { int it = clamp((int)fx_raw.x, 0, (int)P.n_exp_weight - 1); fx = df_add(exp_a[it], df_mul(fx_raw, exp_b[it])); }\n"
"                        float2 fy_raw = df_mul(kap, cy);\n"
"                        if (!df_is_neg(df_sub(fy_raw, P.f_exp_weight_max_df))) { float2 t = df_div(fy_raw, P.rdtau_exp_weight_df); fy = df_div(t, df_sub(t, one_df)); }\n"
"                        else { int it = clamp((int)fy_raw.x, 0, (int)P.n_exp_weight - 1); fy = df_add(exp_a[it], df_mul(fy_raw, exp_b[it])); }\n"
"                        float2 fz_raw = df_mul(kap, cz);\n"
"                        if (!df_is_neg(df_sub(fz_raw, P.f_exp_weight_max_df))) { float2 t = df_div(fz_raw, P.rdtau_exp_weight_df); fz = df_div(t, df_sub(t, one_df)); }\n"
"                        else { int it = clamp((int)fz_raw.x, 0, (int)P.n_exp_weight - 1); fz = df_add(exp_a[it], df_mul(fz_raw, exp_b[it])); }\n"
"                    }\n"
"                    float2 xul = xu; float2 yul = yf_k[il]; float2 zul = tg_zf[(jl << 3) | il][tid];\n"
"                    if (sp > 0) {\n"
"                        uint bw = (uint)(sp - 1) * 6u;\n"
"                        int iwx = spec_walls[bw + face_x_idx]; int iwy = spec_walls[bw + face_y_idx]; int iwz = spec_walls[bw + face_z_idx];\n"
"                        if (iwx > 0) xul = wall_bval[iwx - 1]; if (iwy > 0) yul = wall_bval[iwy - 1]; if (iwz > 0) zul = wall_bval[iwz - 1];\n"
"                    }\n"
"                    float2 bx = df_mul(ax, fx); float2 by = df_mul(ay, fy); float2 bz = df_mul(az, fz);\n"
"                    float2 denom = df_add(df_add(bx, by), df_add(bz, df_mul(kap, rsa)));\n"
"                    float2 numer = df_add(df_add(df_mul(bx, xul), df_mul(by, yul)), df_add(df_mul(bz, zul), df_mul(src_fac, src)));\n"
"                    ilc = df_div(numer, denom);\n"
"                    if (sp > 0) ilc = df_max0(ilc);\n"
"                    xd = df_sub(df_mul(fx, ilc), df_mul(df_sub(fx, one_df), xul));\n"
"                    yd = df_sub(df_mul(fy, ilc), df_mul(df_sub(fy, one_df), yul));\n"
"                    zd = df_sub(df_mul(fz, ilc), df_mul(df_sub(fz, one_df), zul));\n"
"                    if (df_is_neg(ilc) || df_is_neg(xd) || df_is_neg(yd) || df_is_neg(zd)) {\n"
"                        ilc = df_max0(ilc);\n"
"                        if (P.rad_diff_scheme != 1u) {\n"
"                            bool m0 = false, m1 = false, m2 = false;\n"
"                            float2 fwx = fx, fwy = fy, fwz = fz, fwxd = fx, fwyd = fy, fwzd = fz;\n"
"                            for (int nit = 0; nit < 3; ++nit) {\n"
"                                bool added = false;\n"
"                                if (!m0 && df_is_neg(xd)) { m0 = true; added = true; }\n"
"                                if (!m1 && df_is_neg(yd)) { m1 = true; added = true; }\n"
"                                if (!m2 && df_is_neg(zd)) { m2 = true; added = true; }\n"
"                                if (!added) break;\n"
"                                if (m0) { xd = float2(0.0f); fwx = one_df; fwxd = float2(0.0f); }\n"
"                                if (m1) { yd = float2(0.0f); fwy = one_df; fwyd = float2(0.0f); }\n"
"                                if (m2) { zd = float2(0.0f); fwz = one_df; fwzd = float2(0.0f); }\n"
"                                float2 asum = df_add(df_mul(ax, fwxd), df_add(df_mul(ay, fwyd), df_mul(az, fwzd)));\n"
"                                float2 aiusum = df_add(df_mul(df_mul(ax, fwx), xul), df_add(df_mul(df_mul(ay, fwy), yul), df_mul(df_mul(az, fwz), zul)));\n"
"                                ilc = df_max0(df_div(df_add(aiusum, df_mul(src_fac, src)), df_add(asum, df_mul(kap, rsa))));\n"
"                                if (!m0) xd = df_sub(df_mul(fwx, ilc), df_mul(df_sub(fwx, one_df), xul));\n"
"                                if (!m1) yd = df_sub(df_mul(fwy, ilc), df_mul(df_sub(fwy, one_df), yul));\n"
"                                if (!m2) zd = df_sub(df_mul(fwz, ilc), df_mul(df_sub(fwz, one_df), zul));\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                }\n"
"                xu = xd; yf_k[il] = yd; tg_zf[(jl << 3) | il][tid] = zd;\n"
"                uint cap_meta = cell_cap[gidx];\n"
"                if (cap_meta != 0u && active) {\n"
"                    uint cnt = cap_meta >> 24; uint start = cap_meta & 0xFFFFFFu;\n"
"                    for (uint c = 0u; c < cnt; ++c) {\n"
"                        uint sl = cap_slot[start + c]; uchar kd = cap_kind[start + c];\n"
"                        float2 cval = ilc;\n"
"                        if (kd == 1u) cval = xd; else if (kd == 2u) cval = yd; else if (kd == 3u) cval = zd;\n"
"                        cap_out[sl * P.na_total + orig_ia] = cval;\n"
"                    }\n"
"                }\n"
"                float2 gsum = df_simd_sum(df_mul(weight, ilc));\n"
"                if (tid == 0u) {\n"
"                    uint u_idx = (P.uiid_base_chunk + chunk) * P.n_cells + gidx;\n"
"                    uiid_chunks[u_idx] = df_add(uiid_chunks[u_idx], gsum);\n"
"                }\n"
"            }\n"
"            if (ti_s + 1u < P.nti && active) xf_planes[(((ti_s + 1u) * kbar + kg) * jbar + jg) * P.a_stride + a_loc] = xu;\n"
"        }\n"
"        if (tj_s + 1u < P.ntj && active) {\n"
"            for (uint il = 0; il < ni_lim; ++il) {\n"
"                uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"                yf_planes[(((tj_s + 1u) * kbar + kg) * ibar + ig) * P.a_stride + a_loc] = yf_k[il];\n"
"            }\n"
"        }\n"
"    }\n"
"    if (tk_s + 1u < P.ntk && active) {\n"
"        for (uint jl = 0; jl < nj_lim; ++jl) {\n"
"            uint jsw = tj_s * 8u + jl; uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);\n"
"            for (uint il = 0; il < ni_lim; ++il) {\n"
"                uint isw = ti_s * 8u + il; uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);\n"
"                zf_planes[(((tk_s + 1u) * jbar + jg) * ibar + ig) * P.a_stride + a_loc] = tg_zf[(jl << 3) | il][tid];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"kernel void fvdom_reduce_uiid_fp32(constant uint& n_cells [[buffer(0)]], constant uint& n_chunks [[buffer(1)]], device float* uiid_chunks [[buffer(2)]], uint id [[thread_position_in_grid]]) {\n"
"    if (id >= n_cells) return;\n"
"    float s = uiid_chunks[id]; for (uint c = 1u; c < n_chunks; ++c) s += uiid_chunks[c * n_cells + id]; uiid_chunks[id] = s;\n"
"}\n"
"kernel void fvdom_reduce_uiid_df64(constant uint& n_cells [[buffer(0)]], constant uint& n_chunks [[buffer(1)]], device float2* uiid_chunks [[buffer(2)]], uint id [[thread_position_in_grid]]) {\n"
"    if (id >= n_cells) return;\n"
"    float2 s = uiid_chunks[id]; for (uint c = 1u; c < n_chunks; ++c) s = df_add(s, uiid_chunks[c * n_cells + id]); uiid_chunks[id] = s;\n"
"}\n";

@interface FdsPooledBuffer : NSObject
@property (nonatomic, strong) id<MTLBuffer> buf;
@property (nonatomic, assign) size_t capacity;
@end

@implementation FdsPooledBuffer
@end

@interface FdsMeshStaticCache : NSObject
@property (nonatomic, assign) uint32_t ibar;
@property (nonatomic, assign) uint32_t jbar;
@property (nonatomic, assign) uint32_t kbar;
@property (nonatomic, assign) uint32_t nti;
@property (nonatomic, assign) uint32_t ntj;
@property (nonatomic, assign) uint32_t ntk;
@property (nonatomic, assign) int64_t topoStamp;
@property (nonatomic, assign) int isDf64;
@property (nonatomic, assign) uint32_t nDiag;
@property (nonatomic, assign) uint32_t *diagOffset;
@property (nonatomic, assign) uint32_t *diagCount;
@property (nonatomic, strong) FdsPooledBuffer *tileCoords;
@property (nonatomic, strong) FdsPooledBuffer *dx;
@property (nonatomic, strong) FdsPooledBuffer *dy;
@property (nonatomic, strong) FdsPooledBuffer *dz;
@property (nonatomic, strong) FdsPooledBuffer *rdx;
@property (nonatomic, strong) FdsPooledBuffer *rdy;
@property (nonatomic, strong) FdsPooledBuffer *rdz;
@property (nonatomic, strong) FdsPooledBuffer *cellSpec;
@property (nonatomic, strong) FdsPooledBuffer *specWalls;
@property (nonatomic, strong) FdsPooledBuffer *cellCap;
@property (nonatomic, strong) FdsPooledBuffer *capSlot;
@property (nonatomic, strong) FdsPooledBuffer *capKind;
@end

@implementation FdsMeshStaticCache
- (instancetype)init {
    self = [super init];
    if (self) {
        _topoStamp = -1;
        _isDf64 = -1;
        _tileCoords = [[FdsPooledBuffer alloc] init];
        _dx = [[FdsPooledBuffer alloc] init];
        _dy = [[FdsPooledBuffer alloc] init];
        _dz = [[FdsPooledBuffer alloc] init];
        _rdx = [[FdsPooledBuffer alloc] init];
        _rdy = [[FdsPooledBuffer alloc] init];
        _rdz = [[FdsPooledBuffer alloc] init];
        _cellSpec = [[FdsPooledBuffer alloc] init];
        _specWalls = [[FdsPooledBuffer alloc] init];
        _cellCap = [[FdsPooledBuffer alloc] init];
        _capSlot = [[FdsPooledBuffer alloc] init];
        _capKind = [[FdsPooledBuffer alloc] init];
    }
    return self;
}
- (void)dealloc {
    free(_diagOffset);
    free(_diagCount);
}
@end

static int g_initialized = 0;
static int g_available = 0;
static int g_n_local_ranks = 1;
static int64_t g_mem_budget_bytes = 0;
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_library = nil;
static id<MTLComputePipelineState> g_pso_fill_fp32 = nil;
static id<MTLComputePipelineState> g_pso_fill_df64 = nil;
static id<MTLComputePipelineState> g_pso_sweep_fp32 = nil;
static id<MTLComputePipelineState> g_pso_sweep_df64 = nil;
static id<MTLComputePipelineState> g_pso_reduce_fp32 = nil;
static id<MTLComputePipelineState> g_pso_reduce_df64 = nil;

static FdsPooledBuffer *g_exp_a = nil;
static FdsPooledBuffer *g_exp_b = nil;
static int g_exp_cached_n = -1;
static int g_exp_cached_df64 = -1;

static FdsPooledBuffer *g_angles = nil;
static FdsPooledBuffer *g_extcoe = nil;
static FdsPooledBuffer *g_rte_src = nil;
static FdsPooledBuffer *g_wall_bval = nil;
static FdsPooledBuffer *g_xf_bval = nil;
static FdsPooledBuffer *g_yf_bval = nil;
static FdsPooledBuffer *g_zf_bval = nil;
static FdsPooledBuffer *g_xf_interp = nil;
static FdsPooledBuffer *g_yf_interp = nil;
static FdsPooledBuffer *g_zf_interp = nil;
static FdsPooledBuffer *g_interp_bval = nil;
static FdsPooledBuffer *g_xf_planes = nil;
static FdsPooledBuffer *g_yf_planes = nil;
static FdsPooledBuffer *g_zf_planes = nil;
static FdsPooledBuffer *g_uiid_chunks = nil;
static FdsPooledBuffer *g_cap_out = nil;

static NSMutableDictionary<NSNumber *, FdsMeshStaticCache *> *g_mesh_caches = nil;

static int ensure_buffer(FdsPooledBuffer *pb, size_t needed_bytes) {
    if (needed_bytes == 0) needed_bytes = 64;
    if (pb.buf != nil && pb.capacity >= needed_bytes) return 1;
    size_t alloc_bytes = needed_bytes + (needed_bytes >> 2);
    if (alloc_bytes < 4096) alloc_bytes = 4096;
    id<MTLBuffer> new_buf = [g_device newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    if (new_buf == nil) return 0;
    pb.buf = new_buf;
    pb.capacity = alloc_bytes;
    return 1;
}

static id<MTLComputePipelineState> make_pso(NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:name];
    if (fn == nil) return nil;
    id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (err != nil) return nil;
    return pso;
}

static id<MTLLibrary> load_fds_metallib(id<MTLDevice> dev) {
    NSError *err = nil;
    const char *env_path = getenv("FDS_METAL_LIB");
    if (env_path != NULL && env_path[0] != '\0') {
        NSURL *u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:env_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:u error:&err];
        if (lib != nil) return lib;
    }

    uint32_t exe_sz = 0;
    _NSGetExecutablePath(NULL, &exe_sz);
    if (exe_sz > 0) {
        char *exe_buf = (char *)malloc((size_t)exe_sz + 1);
        if (exe_buf != NULL) {
            if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
                NSString *exeStr = [NSString stringWithUTF8String:exe_buf];
                NSString *dirStr = [exeStr stringByDeletingLastPathComponent];
                NSString *libPath = [dirStr stringByAppendingPathComponent:@"fds_metal_kernels.metallib"];
                if ([[NSFileManager defaultManager] fileExistsAtPath:libPath]) {
                    NSURL *u = [NSURL fileURLWithPath:libPath];
                    id<MTLLibrary> lib = [dev newLibraryWithURL:u error:&err];
                    if (lib != nil) {
                        free(exe_buf);
                        return lib;
                    }
                }
            }
            free(exe_buf);
        }
    }

    NSString *cwdLib = @"fds_metal_kernels.metallib";
    if ([[NSFileManager defaultManager] fileExistsAtPath:cwdLib]) {
        NSURL *u = [NSURL fileURLWithPath:cwdLib];
        id<MTLLibrary> lib = [dev newLibraryWithURL:u error:&err];
        if (lib != nil) return lib;
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    NSString *src = [NSString stringWithUTF8String:kFdsMetalKernelSource];
    return [dev newLibraryWithSource:src options:opts error:&err];
}

static int fds_metal_init_impl(int my_rank, int n_local_ranks, int64_t *mem_budget_bytes_out) {
    (void)my_rank;
    @autoreleasepool {
        if (g_initialized) {
            if (mem_budget_bytes_out) *mem_budget_bytes_out = g_mem_budget_bytes;
            return g_available;
        }
        g_initialized = 1;
        g_available = 0;
        g_n_local_ranks = (n_local_ranks > 0) ? n_local_ranks : 1;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            if (mem_budget_bytes_out) *mem_budget_bytes_out = 0;
            return 0;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLLibrary> lib = load_fds_metallib(dev);
        if (q == nil || lib == nil) {
            if (mem_budget_bytes_out) *mem_budget_bytes_out = 0;
            return 0;
        }

        g_device = dev;
        g_queue = q;
        g_library = lib;
        g_pso_fill_fp32 = make_pso(@"fvdom_fill_entry_planes_fp32");
        g_pso_fill_df64 = make_pso(@"fvdom_fill_entry_planes_df64");
        g_pso_sweep_fp32 = make_pso(@"fvdom_sweep_tile_fp32");
        g_pso_sweep_df64 = make_pso(@"fvdom_sweep_tile_df64");
        g_pso_reduce_fp32 = make_pso(@"fvdom_reduce_uiid_fp32");
        g_pso_reduce_df64 = make_pso(@"fvdom_reduce_uiid_df64");

        if (!g_pso_fill_fp32 || !g_pso_fill_df64 ||
            !g_pso_sweep_fp32 || !g_pso_sweep_df64 ||
            !g_pso_reduce_fp32 || !g_pso_reduce_df64) {
            g_library = nil;
            g_queue = nil;
            g_device = nil;
            if (mem_budget_bytes_out) *mem_budget_bytes_out = 0;
            return 0;
        }

        g_exp_a = [[FdsPooledBuffer alloc] init];
        g_exp_b = [[FdsPooledBuffer alloc] init];
        g_angles = [[FdsPooledBuffer alloc] init];
        g_extcoe = [[FdsPooledBuffer alloc] init];
        g_rte_src = [[FdsPooledBuffer alloc] init];
        g_wall_bval = [[FdsPooledBuffer alloc] init];
        g_xf_bval = [[FdsPooledBuffer alloc] init];
        g_yf_bval = [[FdsPooledBuffer alloc] init];
        g_zf_bval = [[FdsPooledBuffer alloc] init];
        g_xf_interp = [[FdsPooledBuffer alloc] init];
        g_yf_interp = [[FdsPooledBuffer alloc] init];
        g_zf_interp = [[FdsPooledBuffer alloc] init];
        g_interp_bval = [[FdsPooledBuffer alloc] init];
        g_xf_planes = [[FdsPooledBuffer alloc] init];
        g_yf_planes = [[FdsPooledBuffer alloc] init];
        g_zf_planes = [[FdsPooledBuffer alloc] init];
        g_uiid_chunks = [[FdsPooledBuffer alloc] init];
        g_cap_out = [[FdsPooledBuffer alloc] init];
        g_mesh_caches = [NSMutableDictionary dictionary];

        uint64_t rec_ws = [dev recommendedMaxWorkingSetSize];
        if (rec_ws == 0) rec_ws = 1024ULL * 1024ULL * 1024ULL;
        int64_t budget = (int64_t)(rec_ws / (uint64_t)g_n_local_ranks);
        budget = (budget * 3) / 4;
        if (budget < 128LL * 1024LL * 1024LL) budget = 128LL * 1024LL * 1024LL;
        g_mem_budget_bytes = budget;
        g_exp_cached_n = -1;
        g_exp_cached_df64 = -1;
        g_available = 1;
        if (mem_budget_bytes_out) *mem_budget_bytes_out = g_mem_budget_bytes;
        return 1;
    }
}

int fds_metal_init(int my_rank, int n_local_ranks, int64_t *mem_budget_bytes_out) {
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    int rc = fds_metal_init_impl(my_rank, n_local_ranks, mem_budget_bytes_out);
    fesetenv(&saved_fenv);
    return rc;
}

static void fds_metal_finalize_impl(void) {
    @autoreleasepool {
        if (!g_initialized) return;
        [g_mesh_caches removeAllObjects];
        g_mesh_caches = nil;

        g_exp_a = nil; g_exp_b = nil;
        g_angles = nil;
        g_extcoe = nil; g_rte_src = nil;
        g_wall_bval = nil;
        g_xf_bval = nil; g_yf_bval = nil; g_zf_bval = nil;
        g_xf_interp = nil; g_yf_interp = nil; g_zf_interp = nil;
        g_interp_bval = nil;
        g_xf_planes = nil; g_yf_planes = nil; g_zf_planes = nil;
        g_uiid_chunks = nil; g_cap_out = nil;

        g_pso_fill_fp32 = nil; g_pso_fill_df64 = nil;
        g_pso_sweep_fp32 = nil; g_pso_sweep_df64 = nil;
        g_pso_reduce_fp32 = nil; g_pso_reduce_df64 = nil;
        g_library = nil;
        g_queue = nil;
        g_device = nil;
        g_available = 0;
        g_initialized = 0;
    }
}

void fds_metal_finalize(void) {
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    fds_metal_finalize_impl();
    fesetenv(&saved_fenv);
}

static FdsMeshStaticCache *get_mesh_cache(int mesh_id) {
    NSNumber *key = @(mesh_id);
    FdsMeshStaticCache *mc = g_mesh_caches[key];
    if (mc == nil) {
        mc = [[FdsMeshStaticCache alloc] init];
        g_mesh_caches[key] = mc;
    }
    return mc;
}

static void convert_d2f(const double *src, float *dst, size_t n) {
    if (n == 0) return;
    vDSP_vdpsp(src, 1, dst, 1, (vDSP_Length)n);
}

static void convert_d2df64(const double *src, simd_float2 *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = double_to_df64(src[i]);
    }
}

static int g_last_is_df64 = 0;

void *fds_metal_get_uiid_ptr(int *is_df64_out) {
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    if (is_df64_out) *is_df64_out = g_last_is_df64;
    void *ptr = g_uiid_chunks ? g_uiid_chunks.buf.contents : NULL;
    fesetenv(&saved_fenv);
    return ptr;
}

void *fds_metal_get_cap_ptr(int *is_df64_out) {
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    if (is_df64_out) *is_df64_out = g_last_is_df64;
    void *ptr = g_cap_out ? g_cap_out.buf.contents : NULL;
    fesetenv(&saved_fenv);
    return ptr;
}

static int fds_metal_fvdom_sweep_impl(
    int mesh_id,
    int ibar, int jbar, int kbar,
    int na_total, int rad_diff_scheme, int n_exp_weight,
    int use_fp32, int64_t topo_stamp,
    double rdtau_exp_weight, double f_exp_weight_max, double il_ambient, double two_eps,
    const double *dx, const double *dy, const double *dz,
    const double *rdx, const double *rdy, const double *rdz,
    const double *exp_a, const double *exp_b,
    const double *extcoe_in, const double *rte_src_in,
    const int *cell_spec, const int *spec_walls, int n_special,
    const uint32_t *cell_cap, const uint32_t *cap_slot, const uint8_t *cap_kind, int n_cap, int n_slot,
    const double *wall_bval, int n_wall_tot,
    const int *oct_counts, const int *oct_steps,
    const double *ang_axl, const double *ang_ayl, const double *ang_azl,
    const double *ang_rx, const double *ang_ry, const double *ang_rz,
    const double *ang_rsa, const double *ang_src_fac, const double *ang_weight,
    const int *ang_orig_ia,
    const double *xf_bval_faces, const double *yf_bval_faces, const double *zf_bval_faces,
    const int *xf_interp_faces, const int *yf_interp_faces, const int *zf_interp_faces,
    const double *interp_bval, int n_interp_slots,
    double *uiid_inout, double *cap_out_host)
{
    @autoreleasepool {
        if (!g_available) return 0;
        if (ibar <= 0 || jbar <= 0 || kbar <= 0 || na_total <= 0) return 0;

        int is_df64 = use_fp32 ? 0 : 1;
        size_t elem_sz = is_df64 ? sizeof(simd_float2) : sizeof(float);
        size_t n_cells = (size_t)ibar * (size_t)jbar * (size_t)kbar;
        uint32_t nti = (uint32_t)((ibar + 7) / 8);
        uint32_t ntj = (uint32_t)((jbar + 7) / 8);
        uint32_t ntk = (uint32_t)((kbar + 7) / 8);

        int max_oct = 0;
        for (int o = 0; o < 8; ++o) {
            if (oct_counts[o] > max_oct) max_oct = oct_counts[o];
        }
        if (max_oct <= 0) return 1;
        uint32_t a_stride = (uint32_t)(((max_oct + 31) / 32) * 32);
        uint32_t max_chunks = a_stride / 32u;

        size_t jk_sz = (size_t)jbar * (size_t)kbar;
        size_t ik_sz = (size_t)ibar * (size_t)kbar;
        size_t ij_sz = (size_t)ibar * (size_t)jbar;
        size_t xf_oct_sz = (size_t)nti * jk_sz * (size_t)a_stride * elem_sz;
        size_t yf_oct_sz = (size_t)ntj * ik_sz * (size_t)a_stride * elem_sz;
        size_t zf_oct_sz = (size_t)ntk * ij_sz * (size_t)a_stride * elem_sz;
        size_t one_oct_plane_sz = xf_oct_sz + yf_oct_sz + zf_oct_sz;
        size_t one_oct_uiid_sz = (size_t)max_chunks * n_cells * elem_sz;
        size_t fixed_sz = 2u * n_cells * elem_sz + (size_t)n_slot * (size_t)na_total * elem_sz;

        int n_active_octs = 0;
        for (int o = 0; o < 8; ++o) if (oct_counts[o] > 0) n_active_octs++;
        int k_oct_par = n_active_octs;
        while (k_oct_par > 1) {
            size_t need = fixed_sz + (size_t)k_oct_par * (one_oct_plane_sz + one_oct_uiid_sz);
            if ((int64_t)need <= g_mem_budget_bytes) break;
            k_oct_par >>= 1;
        }
        if (k_oct_par < 1) k_oct_par = 1;
        size_t min_est = fixed_sz + one_oct_plane_sz + one_oct_uiid_sz;
        if ((int64_t)min_est > g_mem_budget_bytes) return 0;

        FdsMeshStaticCache *mc = get_mesh_cache(mesh_id);
        if (!mc) return 0;

        if (mc.topoStamp != topo_stamp || mc.isDf64 != is_df64 ||
            mc.ibar != (uint32_t)ibar || mc.jbar != (uint32_t)jbar || mc.kbar != (uint32_t)kbar) {
            mc.ibar = (uint32_t)ibar; mc.jbar = (uint32_t)jbar; mc.kbar = (uint32_t)kbar;
            mc.nti = nti; mc.ntj = ntj; mc.ntk = ntk;

            uint32_t n_diag = nti + ntj + ntk - 2u;
            uint32_t total_tiles = nti * ntj * ntk;
            free(mc.diagOffset);
            free(mc.diagCount);
            mc.diagOffset = (uint32_t *)calloc(n_diag, sizeof(uint32_t));
            mc.diagCount = (uint32_t *)calloc(n_diag, sizeof(uint32_t));
            if (!mc.diagOffset || !mc.diagCount) return 0;
            mc.nDiag = n_diag;

            for (uint32_t tk = 0; tk < ntk; ++tk)
                for (uint32_t tj = 0; tj < ntj; ++tj)
                    for (uint32_t ti = 0; ti < nti; ++ti)
                        mc.diagCount[ti + tj + tk]++;

            uint32_t off = 0;
            for (uint32_t d = 0; d < n_diag; ++d) {
                mc.diagOffset[d] = off;
                off += mc.diagCount[d];
                mc.diagCount[d] = 0;
            }
            if (!ensure_buffer(mc.tileCoords, (size_t)total_tiles * sizeof(uint32_t))) return 0;
            uint32_t *tc = (uint32_t *)mc.tileCoords.buf.contents;
            for (uint32_t tk = 0; tk < ntk; ++tk) {
                for (uint32_t tj = 0; tj < ntj; ++tj) {
                    for (uint32_t ti = 0; ti < nti; ++ti) {
                        uint32_t d = ti + tj + tk;
                        uint32_t pos = mc.diagOffset[d] + mc.diagCount[d]++;
                        tc[pos] = (ti & 0x3FFu) | ((tj & 0x3FFu) << 10) | ((tk & 0x3FFu) << 20);
                    }
                }
            }

            if (!ensure_buffer(mc.dx, (size_t)ibar * elem_sz) ||
                !ensure_buffer(mc.dy, (size_t)jbar * elem_sz) ||
                !ensure_buffer(mc.dz, (size_t)kbar * elem_sz) ||
                !ensure_buffer(mc.rdx, (size_t)ibar * elem_sz) ||
                !ensure_buffer(mc.rdy, (size_t)jbar * elem_sz) ||
                !ensure_buffer(mc.rdz, (size_t)kbar * elem_sz)) return 0;
            if (is_df64) {
                convert_d2df64(dx, (simd_float2 *)mc.dx.buf.contents, (size_t)ibar);
                convert_d2df64(dy, (simd_float2 *)mc.dy.buf.contents, (size_t)jbar);
                convert_d2df64(dz, (simd_float2 *)mc.dz.buf.contents, (size_t)kbar);
                convert_d2df64(rdx, (simd_float2 *)mc.rdx.buf.contents, (size_t)ibar);
                convert_d2df64(rdy, (simd_float2 *)mc.rdy.buf.contents, (size_t)jbar);
                convert_d2df64(rdz, (simd_float2 *)mc.rdz.buf.contents, (size_t)kbar);
            } else {
                convert_d2f(dx, (float *)mc.dx.buf.contents, (size_t)ibar);
                convert_d2f(dy, (float *)mc.dy.buf.contents, (size_t)jbar);
                convert_d2f(dz, (float *)mc.dz.buf.contents, (size_t)kbar);
                convert_d2f(rdx, (float *)mc.rdx.buf.contents, (size_t)ibar);
                convert_d2f(rdy, (float *)mc.rdy.buf.contents, (size_t)jbar);
                convert_d2f(rdz, (float *)mc.rdz.buf.contents, (size_t)kbar);
            }

            size_t spec_sz = (size_t)(n_special > 0 ? n_special : 1) * 6u * sizeof(int32_t);
            size_t cap_sz = (size_t)(n_cap > 0 ? n_cap : 1);
            if (!ensure_buffer(mc.cellSpec, n_cells * sizeof(int32_t)) ||
                !ensure_buffer(mc.specWalls, spec_sz) ||
                !ensure_buffer(mc.cellCap, n_cells * sizeof(uint32_t)) ||
                !ensure_buffer(mc.capSlot, cap_sz * sizeof(uint32_t)) ||
                !ensure_buffer(mc.capKind, cap_sz * sizeof(uint8_t))) return 0;

            memcpy(mc.cellSpec.buf.contents, cell_spec, n_cells * sizeof(int32_t));
            if (n_special > 0) memcpy(mc.specWalls.buf.contents, spec_walls, (size_t)n_special * 6u * sizeof(int32_t));
            memcpy(mc.cellCap.buf.contents, cell_cap, n_cells * sizeof(uint32_t));
            if (n_cap > 0) {
                memcpy(mc.capSlot.buf.contents, cap_slot, (size_t)n_cap * sizeof(uint32_t));
                memcpy(mc.capKind.buf.contents, cap_kind, (size_t)n_cap * sizeof(uint8_t));
            }
            mc.topoStamp = topo_stamp;
            mc.isDf64 = is_df64;
        }

        if (g_exp_cached_n != n_exp_weight || g_exp_cached_df64 != is_df64) {
            size_t exp_cnt = (size_t)n_exp_weight + 1u;
            if (!ensure_buffer(g_exp_a, exp_cnt * elem_sz) ||
                !ensure_buffer(g_exp_b, exp_cnt * elem_sz)) return 0;
            if (is_df64) {
                convert_d2df64(exp_a, (simd_float2 *)g_exp_a.buf.contents, exp_cnt);
                convert_d2df64(exp_b, (simd_float2 *)g_exp_b.buf.contents, exp_cnt);
            } else {
                convert_d2f(exp_a, (float *)g_exp_a.buf.contents, exp_cnt);
                convert_d2f(exp_b, (float *)g_exp_b.buf.contents, exp_cnt);
            }
            g_exp_cached_n = n_exp_weight;
            g_exp_cached_df64 = is_df64;
        }

        size_t w_cnt = (size_t)(n_wall_tot > 0 ? n_wall_tot : 1);
        size_t islot_cnt = (size_t)(n_interp_slots > 0 ? n_interp_slots : 1);
        size_t slot_cnt = (size_t)(n_slot > 0 ? n_slot : 1);
        uint32_t total_uiid_slices = (uint32_t)k_oct_par * max_chunks;

        if (!ensure_buffer(g_angles, (size_t)na_total * sizeof(AngleData)) ||
            !ensure_buffer(g_extcoe, n_cells * elem_sz) ||
            !ensure_buffer(g_rte_src, n_cells * elem_sz) ||
            !ensure_buffer(g_wall_bval, w_cnt * elem_sz) ||
            !ensure_buffer(g_xf_bval, 2u * jk_sz * elem_sz) ||
            !ensure_buffer(g_yf_bval, 2u * ik_sz * elem_sz) ||
            !ensure_buffer(g_zf_bval, 2u * ij_sz * elem_sz) ||
            !ensure_buffer(g_xf_interp, 2u * jk_sz * sizeof(int32_t)) ||
            !ensure_buffer(g_yf_interp, 2u * ik_sz * sizeof(int32_t)) ||
            !ensure_buffer(g_zf_interp, 2u * ij_sz * sizeof(int32_t)) ||
            !ensure_buffer(g_interp_bval, islot_cnt * (size_t)na_total * elem_sz) ||
            !ensure_buffer(g_xf_planes, (size_t)k_oct_par * xf_oct_sz) ||
            !ensure_buffer(g_yf_planes, (size_t)k_oct_par * yf_oct_sz) ||
            !ensure_buffer(g_zf_planes, (size_t)k_oct_par * zf_oct_sz) ||
            !ensure_buffer(g_uiid_chunks, (size_t)total_uiid_slices * n_cells * elem_sz) ||
            !ensure_buffer(g_cap_out, slot_cnt * (size_t)na_total * elem_sz)) {
            return 0;
        }

        AngleData *ang_dst = (AngleData *)g_angles.buf.contents;
        for (int ia = 0; ia < na_total; ++ia) {
            ang_dst[ia].axl_df = double_to_df64(ang_axl[ia]);
            ang_dst[ia].ayl_df = double_to_df64(ang_ayl[ia]);
            ang_dst[ia].azl_df = double_to_df64(ang_azl[ia]);
            ang_dst[ia].rx_df = double_to_df64(ang_rx[ia]);
            ang_dst[ia].ry_df = double_to_df64(ang_ry[ia]);
            ang_dst[ia].rz_df = double_to_df64(ang_rz[ia]);
            ang_dst[ia].rsa_df = double_to_df64(ang_rsa[ia]);
            ang_dst[ia].src_fac_df = double_to_df64(ang_src_fac[ia]);
            ang_dst[ia].weight_df = double_to_df64(ang_weight[ia]);
            ang_dst[ia].axl_f = (float)ang_axl[ia];
            ang_dst[ia].ayl_f = (float)ang_ayl[ia];
            ang_dst[ia].azl_f = (float)ang_azl[ia];
            ang_dst[ia].rx_f = (float)ang_rx[ia];
            ang_dst[ia].ry_f = (float)ang_ry[ia];
            ang_dst[ia].rz_f = (float)ang_rz[ia];
            ang_dst[ia].rsa_f = (float)ang_rsa[ia];
            ang_dst[ia].src_fac_f = (float)ang_src_fac[ia];
            ang_dst[ia].weight_f = (float)ang_weight[ia];
            ang_dst[ia].orig_ia = (uint32_t)ang_orig_ia[ia];
            ang_dst[ia].pad0 = 0u;
        }

        if (is_df64) {
            convert_d2df64(extcoe_in, (simd_float2 *)g_extcoe.buf.contents, n_cells);
            convert_d2df64(rte_src_in, (simd_float2 *)g_rte_src.buf.contents, n_cells);
            if (n_wall_tot > 0) convert_d2df64(wall_bval, (simd_float2 *)g_wall_bval.buf.contents, (size_t)n_wall_tot);
            convert_d2df64(xf_bval_faces, (simd_float2 *)g_xf_bval.buf.contents, 2u * jk_sz);
            convert_d2df64(yf_bval_faces, (simd_float2 *)g_yf_bval.buf.contents, 2u * ik_sz);
            convert_d2df64(zf_bval_faces, (simd_float2 *)g_zf_bval.buf.contents, 2u * ij_sz);
            if (n_interp_slots > 0) {
                convert_d2df64(interp_bval, (simd_float2 *)g_interp_bval.buf.contents,
                               (size_t)n_interp_slots * (size_t)na_total);
            }
        } else {
            convert_d2f(extcoe_in, (float *)g_extcoe.buf.contents, n_cells);
            convert_d2f(rte_src_in, (float *)g_rte_src.buf.contents, n_cells);
            if (n_wall_tot > 0) convert_d2f(wall_bval, (float *)g_wall_bval.buf.contents, (size_t)n_wall_tot);
            convert_d2f(xf_bval_faces, (float *)g_xf_bval.buf.contents, 2u * jk_sz);
            convert_d2f(yf_bval_faces, (float *)g_yf_bval.buf.contents, 2u * ik_sz);
            convert_d2f(zf_bval_faces, (float *)g_zf_bval.buf.contents, 2u * ij_sz);
            if (n_interp_slots > 0) {
                convert_d2f(interp_bval, (float *)g_interp_bval.buf.contents,
                            (size_t)n_interp_slots * (size_t)na_total);
            }
        }
        memcpy(g_xf_interp.buf.contents, xf_interp_faces, 2u * jk_sz * sizeof(int32_t));
        memcpy(g_yf_interp.buf.contents, yf_interp_faces, 2u * ik_sz * sizeof(int32_t));
        memcpy(g_zf_interp.buf.contents, zf_interp_faces, 2u * ij_sz * sizeof(int32_t));
        memset(g_uiid_chunks.buf.contents, 0, (size_t)total_uiid_slices * n_cells * elem_sz);

        id<MTLCommandBuffer> cmdBuf = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        if (cmdBuf == nil || enc == nil) return 0;

        id<MTLComputePipelineState> pso_fill = is_df64 ? g_pso_fill_df64 : g_pso_fill_fp32;
        id<MTLComputePipelineState> pso_sweep = is_df64 ? g_pso_sweep_df64 : g_pso_sweep_fp32;
        id<MTLComputePipelineState> pso_reduce = is_df64 ? g_pso_reduce_df64 : g_pso_reduce_fp32;

        [enc setBuffer:g_angles.buf offset:0 atIndex:1];
        [enc setBuffer:mc.dx.buf offset:0 atIndex:3];
        [enc setBuffer:mc.dy.buf offset:0 atIndex:4];
        [enc setBuffer:mc.dz.buf offset:0 atIndex:5];
        [enc setBuffer:mc.rdx.buf offset:0 atIndex:6];
        [enc setBuffer:mc.rdy.buf offset:0 atIndex:7];
        [enc setBuffer:mc.rdz.buf offset:0 atIndex:8];
        [enc setBuffer:g_exp_a.buf offset:0 atIndex:9];
        [enc setBuffer:g_exp_b.buf offset:0 atIndex:10];
        [enc setBuffer:g_extcoe.buf offset:0 atIndex:11];
        [enc setBuffer:g_rte_src.buf offset:0 atIndex:12];
        [enc setBuffer:mc.cellSpec.buf offset:0 atIndex:13];
        [enc setBuffer:mc.specWalls.buf offset:0 atIndex:14];
        [enc setBuffer:g_wall_bval.buf offset:0 atIndex:15];
        [enc setBuffer:mc.cellCap.buf offset:0 atIndex:16];
        [enc setBuffer:mc.capSlot.buf offset:0 atIndex:17];
        [enc setBuffer:mc.capKind.buf offset:0 atIndex:18];
        [enc setBuffer:g_uiid_chunks.buf offset:0 atIndex:22];
        [enc setBuffer:g_cap_out.buf offset:0 atIndex:23];

        FVDOMSweepParams P;
        memset(&P, 0, sizeof(P));
        P.ibar = (uint32_t)ibar;
        P.jbar = (uint32_t)jbar;
        P.kbar = (uint32_t)kbar;
        P.nti = nti;
        P.ntj = ntj;
        P.ntk = ntk;
        P.na_total = (uint32_t)na_total;
        P.a_stride = a_stride;
        P.rad_diff_scheme = (uint32_t)rad_diff_scheme;
        P.n_exp_weight = (uint32_t)n_exp_weight;
        P.n_cells = (uint32_t)n_cells;
        P.f_exp_weight_max = (float)f_exp_weight_max;
        P.rdtau_exp_weight = (float)rdtau_exp_weight;
        P.il_ambient_f = (float)il_ambient;
        P.two_eps_f = (float)two_eps;
        P.f_exp_weight_max_df = double_to_df64(f_exp_weight_max);
        P.rdtau_exp_weight_df = double_to_df64(rdtau_exp_weight);
        P.il_ambient_df = double_to_df64(il_ambient);
        P.two_eps_df = double_to_df64(two_eps);

        NSUInteger max2d = jk_sz;
        if (ik_sz > max2d) max2d = ik_sz;
        if (ij_sz > max2d) max2d = ij_sz;

        // Gather non-empty octants and their starting angle offset
        int act_o[8], act_base[8];
        uint32_t cur_base = 0;
        int n_act = 0;
        for (int o = 0; o < 8; ++o) {
            if (oct_counts[o] > 0) {
                act_o[n_act] = o;
                act_base[n_act] = (int)cur_base;
                n_act++;
                cur_base += (uint32_t)oct_counts[o];
            }
        }

        // Dispatch up to k_oct_par octants concurrently per diagonal wavefront
        for (int g_start = 0; g_start < n_act; g_start += k_oct_par) {
            int g_end = g_start + k_oct_par;
            if (g_end > n_act) g_end = n_act;
            int k_grp = g_end - g_start;

            // Step 1: fill upwind entry planes for all octants in this concurrent group
            [enc setComputePipelineState:pso_fill];
            [enc setBuffer:g_angles.buf offset:0 atIndex:1];
            [enc setBuffer:g_interp_bval.buf offset:0 atIndex:8];
            for (int s = 0; s < k_grp; ++s) {
                int o = act_o[g_start + s];
                int na_oct = oct_counts[o];
                int istep = oct_steps[3 * o + 0];
                int jstep = oct_steps[3 * o + 1];
                int kstep = oct_steps[3 * o + 2];
                P.na_oct = (uint32_t)na_oct;
                P.n_chunks = (uint32_t)((na_oct + 31) / 32);
                P.istep = istep; P.jstep = jstep; P.kstep = kstep;
                P.ang_base = (uint32_t)act_base[g_start + s];
                P.diag_offset = 0;
                P.uiid_base_chunk = (uint32_t)s * max_chunks;

                size_t xf_face_off = (istep > 0 ? 0u : 1u) * jk_sz * elem_sz;
                size_t yf_face_off = (jstep > 0 ? 0u : 1u) * ik_sz * elem_sz;
                size_t zf_face_off = (kstep > 0 ? 0u : 1u) * ij_sz * elem_sz;
                size_t xf_int_off = (istep > 0 ? 0u : 1u) * jk_sz * sizeof(int32_t);
                size_t yf_int_off = (jstep > 0 ? 0u : 1u) * ik_sz * sizeof(int32_t);
                size_t zf_int_off = (kstep > 0 ? 0u : 1u) * ij_sz * sizeof(int32_t);

                [enc setBytes:&P length:sizeof(P) atIndex:0];
                [enc setBuffer:g_xf_bval.buf offset:xf_face_off atIndex:2];
                [enc setBuffer:g_yf_bval.buf offset:yf_face_off atIndex:3];
                [enc setBuffer:g_zf_bval.buf offset:zf_face_off atIndex:4];
                [enc setBuffer:g_xf_interp.buf offset:xf_int_off atIndex:5];
                [enc setBuffer:g_yf_interp.buf offset:yf_int_off atIndex:6];
                [enc setBuffer:g_zf_interp.buf offset:zf_int_off atIndex:7];
                [enc setBuffer:g_xf_planes.buf offset:(size_t)s * xf_oct_sz atIndex:9];
                [enc setBuffer:g_yf_planes.buf offset:(size_t)s * yf_oct_sz atIndex:10];
                [enc setBuffer:g_zf_planes.buf offset:(size_t)s * zf_oct_sz atIndex:11];
                [enc dispatchThreads:MTLSizeMake(max2d, (NSUInteger)a_stride, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Step 2: sweep diagonals 0..nDiag-1 across all k_grp octants concurrently
            [enc setComputePipelineState:pso_sweep];
            [enc setBuffer:mc.tileCoords.buf offset:0 atIndex:1];
            [enc setBuffer:g_angles.buf offset:0 atIndex:2];
            [enc setBuffer:mc.dx.buf offset:0 atIndex:3];
            [enc setBuffer:mc.dy.buf offset:0 atIndex:4];
            [enc setBuffer:mc.dz.buf offset:0 atIndex:5];
            [enc setBuffer:mc.rdx.buf offset:0 atIndex:6];
            [enc setBuffer:mc.rdy.buf offset:0 atIndex:7];
            [enc setBuffer:mc.rdz.buf offset:0 atIndex:8];
            [enc setBuffer:g_exp_a.buf offset:0 atIndex:9];
            [enc setBuffer:g_exp_b.buf offset:0 atIndex:10];
            [enc setBuffer:g_extcoe.buf offset:0 atIndex:11];

            for (uint32_t d = 0; d < mc.nDiag; ++d) {
                uint32_t cnt = mc.diagCount[d];
                if (cnt == 0) continue;
                for (int s = 0; s < k_grp; ++s) {
                    int o = act_o[g_start + s];
                    int na_oct = oct_counts[o];
                    uint32_t n_chunks = (uint32_t)((na_oct + 31) / 32);
                    P.na_oct = (uint32_t)na_oct;
                    P.n_chunks = n_chunks;
                    P.istep = oct_steps[3 * o + 0];
                    P.jstep = oct_steps[3 * o + 1];
                    P.kstep = oct_steps[3 * o + 2];
                    P.ang_base = (uint32_t)act_base[g_start + s];
                    P.diag_offset = mc.diagOffset[d];
                    P.uiid_base_chunk = (uint32_t)s * max_chunks;

                    [enc setBytes:&P length:sizeof(P) atIndex:0];
                    [enc setBuffer:g_xf_planes.buf offset:(size_t)s * xf_oct_sz atIndex:19];
                    [enc setBuffer:g_yf_planes.buf offset:(size_t)s * yf_oct_sz atIndex:20];
                    [enc setBuffer:g_zf_planes.buf offset:(size_t)s * zf_oct_sz atIndex:21];
                    [enc dispatchThreadgroups:MTLSizeMake(cnt, n_chunks, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        if (total_uiid_slices > 1u) {
            uint32_t nc = (uint32_t)n_cells;
            [enc setComputePipelineState:pso_reduce];
            [enc setBytes:&nc length:sizeof(nc) atIndex:0];
            [enc setBytes:&total_uiid_slices length:sizeof(total_uiid_slices) atIndex:1];
            [enc setBuffer:g_uiid_chunks.buf offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_cells, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status == MTLCommandBufferStatusError) return 0;

        g_last_is_df64 = is_df64;

        if (uiid_inout != NULL) {
            if (is_df64) {
                const simd_float2 *u_src = (const simd_float2 *)g_uiid_chunks.buf.contents;
                for (size_t i = 0; i < n_cells; ++i) uiid_inout[i] += df64_to_double(u_src[i]);
            } else {
                const float *u_src = (const float *)g_uiid_chunks.buf.contents;
                for (size_t i = 0; i < n_cells; ++i) uiid_inout[i] += (double)u_src[i];
            }
        }
        if (cap_out_host != NULL && n_slot > 0) {
            size_t cap_len = (size_t)n_slot * (size_t)na_total;
            if (is_df64) {
                const simd_float2 *c_src = (const simd_float2 *)g_cap_out.buf.contents;
                for (size_t i = 0; i < cap_len; ++i) cap_out_host[i] = df64_to_double(c_src[i]);
            } else {
                vDSP_vspdp((const float *)g_cap_out.buf.contents, 1, cap_out_host, 1, (vDSP_Length)cap_len);
            }
        }

        return 1;
    }
}

int fds_metal_fvdom_sweep(
    int mesh_id,
    int ibar, int jbar, int kbar,
    int na_total, int rad_diff_scheme, int n_exp_weight,
    int use_fp32, int64_t topo_stamp,
    double rdtau_exp_weight, double f_exp_weight_max, double il_ambient, double two_eps,
    const double *dx, const double *dy, const double *dz,
    const double *rdx, const double *rdy, const double *rdz,
    const double *exp_a, const double *exp_b,
    const double *extcoe_in, const double *rte_src_in,
    const int *cell_spec, const int *spec_walls, int n_special,
    const uint32_t *cell_cap, const uint32_t *cap_slot, const uint8_t *cap_kind, int n_cap, int n_slot,
    const double *wall_bval, int n_wall_tot,
    const int *oct_counts, const int *oct_steps,
    const double *ang_axl, const double *ang_ayl, const double *ang_azl,
    const double *ang_rx, const double *ang_ry, const double *ang_rz,
    const double *ang_rsa, const double *ang_src_fac, const double *ang_weight,
    const int *ang_orig_ia,
    const double *xf_bval_faces, const double *yf_bval_faces, const double *zf_bval_faces,
    const int *xf_interp_faces, const int *yf_interp_faces, const int *zf_interp_faces,
    const double *interp_bval, int n_interp_slots,
    double *uiid_inout, double *cap_out_host)
{
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    int rc = fds_metal_fvdom_sweep_impl(
        mesh_id, ibar, jbar, kbar, na_total, rad_diff_scheme, n_exp_weight,
        use_fp32, topo_stamp, rdtau_exp_weight, f_exp_weight_max, il_ambient, two_eps,
        dx, dy, dz, rdx, rdy, rdz, exp_a, exp_b, extcoe_in, rte_src_in,
        cell_spec, spec_walls, n_special, cell_cap, cap_slot, cap_kind, n_cap, n_slot,
        wall_bval, n_wall_tot, oct_counts, oct_steps,
        ang_axl, ang_ayl, ang_azl, ang_rx, ang_ry, ang_rz,
        ang_rsa, ang_src_fac, ang_weight, ang_orig_ia,
        xf_bval_faces, yf_bval_faces, zf_bval_faces,
        xf_interp_faces, yf_interp_faces, zf_interp_faces,
        interp_bval, n_interp_slots, uiid_inout, cap_out_host);
    fesetenv(&saved_fenv);
    return rc;
}
