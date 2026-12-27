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

enum {
    FDS_DYN_ANGLES = 0,
    FDS_DYN_EXTCOE,
    FDS_DYN_SRC,
    FDS_DYN_WALL_BVAL,
    FDS_DYN_XF_BVAL,
    FDS_DYN_YF_BVAL,
    FDS_DYN_ZF_BVAL,
    FDS_DYN_XF_INTERP,
    FDS_DYN_YF_INTERP,
    FDS_DYN_ZF_INTERP,
    FDS_DYN_INTERP_BVAL,
    FDS_DYN_UIID_OUT,
    FDS_DYN_CAP_OUT,
    FDS_DYN_COUNT
};

typedef struct {
    uint32_t ibar;
    uint32_t jbar;
    uint32_t kbar;
    uint32_t na_total;
    uint32_t rad_diff_scheme;
    uint32_t n_ew;
    uint32_t n_simd_max;
    uint32_t n_cells;
    uint32_t has_special;
    uint32_t has_interp;
    float    il_ambient_f;
    float    f_exp_weight_max_f;
    float    rdtau_exp_weight_f;
    float    two_eps_f;
    uint32_t has_interior_cap;
    uint32_t pad1;
    simd_float2 il_ambient_df;
    simd_float2 f_exp_weight_max_df;
    simd_float2 rdtau_exp_weight_df;
    simd_float2 two_eps_df;
    uint32_t oct_off[8];
    uint32_t oct_cnt[8];
    uint64_t xf_off[8];
    uint64_t yf_off[8];
    uint64_t zf_off[8];
} FvdomParamsHost;

_Static_assert(sizeof(FvdomParamsHost) == 352, "FvdomParamsHost size mismatch with Metal struct");

typedef struct {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
} FdsUInt4;

typedef struct {
    uint32_t x;
    uint32_t y;
} FdsUInt2;

static inline simd_float2 double_to_df64(double d) {
    float hi = (float)d;
    float lo = (float)(d - (double)hi);
    return (simd_float2){hi, lo};
}

// Embedded fallback MSL source identical to Source/gpu_metal_kernels.metal
static const char* kFdsMetalKernelSource =
"// Apple Metal 3+ Compute Kernels for FDS FVDOM Radiation Transport\n"
"// High-occupancy 4x4x4 register-resident 8-octant concurrent 2D-front wavefront kernels.\n"
"// Supports both exact-grade double-float (df64 = float2 hi+lo) and native FP32 modes.\n"
"\n"
"#pragma clang fp reassociate(off)\n"
"#pragma clang fp contract(off)\n"
"\n"
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"typedef float2 df64;\n"
"\n"
"inline df64 df_from_f(float a)\n"
"{\n"
"    return df64(a, 0.0f);\n"
"}\n"
"\n"
"inline df64 df_two_sum(float a, float b)\n"
"{\n"
"    float s = a + b;\n"
"    float v = s - a;\n"
"    float e = (a - (s - v)) + (b - v);\n"
"    return df64(s, e);\n"
"}\n"
"\n"
"inline df64 df_quick_two_sum(float a, float b)\n"
"{\n"
"    float s = a + b;\n"
"    float e = b - (s - a);\n"
"    return df64(s, e);\n"
"}\n"
"\n"
"inline df64 df_two_prod(float a, float b)\n"
"{\n"
"    float p = a * b;\n"
"    float e = fma(a, b, -p);\n"
"    return df64(p, e);\n"
"}\n"
"\n"
"inline df64 df_add(df64 a, df64 b)\n"
"{\n"
"    df64 s = df_two_sum(a.x, b.x);\n"
"    df64 t = df_two_sum(a.y, b.y);\n"
"    s.y += t.x;\n"
"    s = df_quick_two_sum(s.x, s.y);\n"
"    s.y += t.y;\n"
"    return df_quick_two_sum(s.x, s.y);\n"
"}\n"
"\n"
"inline df64 df_sub(df64 a, df64 b)\n"
"{\n"
"    return df_add(a, df64(-b.x, -b.y));\n"
"}\n"
"\n"
"inline df64 df_mul(df64 a, df64 b)\n"
"{\n"
"    df64 p = df_two_prod(a.x, b.x);\n"
"    p.y += fma(a.x, b.y, a.y * b.x);\n"
"    return df_quick_two_sum(p.x, p.y);\n"
"}\n"
"\n"
"inline df64 df_mul_f(df64 a, float b)\n"
"{\n"
"    df64 p = df_two_prod(a.x, b);\n"
"    p.y += a.y * b;\n"
"    return df_quick_two_sum(p.x, p.y);\n"
"}\n"
"\n"
"inline df64 df_div(df64 a, df64 b)\n"
"{\n"
"    float q1 = a.x / b.x;\n"
"    df64 r = df_sub(a, df_mul_f(b, q1));\n"
"    float q2 = r.x / b.x;\n"
"    r = df_sub(r, df_mul_f(b, q2));\n"
"    float q3 = r.x / b.x;\n"
"    df64 out = df_two_sum(q1, q2);\n"
"    return df_add(out, df_from_f(q3));\n"
"}\n"
"\n"
"inline df64 df_max0(df64 a)\n"
"{\n"
"    return (a.x > 0.0f || (a.x == 0.0f && a.y > 0.0f)) ? a : df64(0.0f, 0.0f);\n"
"}\n"
"\n"
"inline bool df_is_neg(df64 a)\n"
"{\n"
"    return (a.x < 0.0f) || (a.x == 0.0f && a.y < 0.0f);\n"
"}\n"
"\n"
"struct FvdomParams\n"
"{\n"
"    uint ibar;\n"
"    uint jbar;\n"
"    uint kbar;\n"
"    uint na_total;\n"
"    uint rad_diff_scheme;\n"
"    uint n_ew;\n"
"    uint n_simd_max;\n"
"    uint n_cells;\n"
"    uint has_special;\n"
"    uint has_interp;\n"
"    float il_ambient_f;\n"
"    float f_exp_weight_max_f;\n"
"    float rdtau_exp_weight_f;\n"
"    float two_eps_f;\n"
"    uint has_interior_cap;\n"
"    uint pad1;\n"
"    df64 il_ambient_df;\n"
"    df64 f_exp_weight_max_df;\n"
"    df64 rdtau_exp_weight_df;\n"
"    df64 two_eps_df;\n"
"    uint oct_off[8];\n"
"    uint oct_cnt[8];\n"
"    ulong xf_off[8];\n"
"    ulong yf_off[8];\n"
"    ulong zf_off[8];\n"
"};\n"
"\n"
"struct AngleDataFP32\n"
"{\n"
"    float axl;\n"
"    float ayl;\n"
"    float azl;\n"
"    float rx;\n"
"    float ry;\n"
"    float rz;\n"
"    float rsa;\n"
"    float src_fac;\n"
"    float w;\n"
"    uint orig_ia;\n"
"    uint pad0;\n"
"    uint pad1;\n"
"};\n"
"\n"
"struct AngleDataDF64\n"
"{\n"
"    df64 axl;\n"
"    df64 ayl;\n"
"    df64 azl;\n"
"    df64 rx;\n"
"    df64 ry;\n"
"    df64 rz;\n"
"    df64 rsa;\n"
"    df64 src_fac;\n"
"    df64 w;\n"
"    uint orig_ia;\n"
"    uint pad0;\n"
"};\n"
"\n"
"// Initialize 2D upwind exterior boundary fronts for all 8 octants (FP32)\n"
"kernel void fvdom_init_faces_fp32(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const AngleDataFP32* angles [[buffer(1)]],\n"
"    device const float* xf_bval [[buffer(2)]],\n"
"    device const float* yf_bval [[buffer(3)]],\n"
"    device const float* zf_bval [[buffer(4)]],\n"
"    device const int* xf_interp_slot [[buffer(5)]],\n"
"    device const int* yf_interp_slot [[buffer(6)]],\n"
"    device const int* zf_interp_slot [[buffer(7)]],\n"
"    device const float* interp_bval [[buffer(8)]],\n"
"    device float* il_xf [[buffer(9)]],\n"
"    device float* il_yf [[buffer(10)]],\n"
"    device float* il_zf [[buffer(11)]],\n"
"    uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    const uint a_loc = gid.x;\n"
"    const uint idx = gid.y;\n"
"    const uint oct = gid.z;\n"
"    if (oct >= 8u) return;\n"
"    const uint m_oct = p.oct_cnt[oct];\n"
"    if (a_loc >= m_oct) return;\n"
"\n"
"    const uint orig_ia = angles[p.oct_off[oct] + a_loc].orig_ia;\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint xf_side = (sx > 0) ? 0u : 1u;\n"
"    const uint yf_side = (sy > 0) ? 0u : 1u;\n"
"    const uint zf_side = (sz > 0) ? 0u : 1u;\n"
"\n"
"    const uint jk = p.jbar * p.kbar;\n"
"    const uint ik = p.ibar * p.kbar;\n"
"    const uint ij = p.ibar * p.jbar;\n"
"\n"
"    if (idx < jk) {\n"
"        const uint uy = idx % p.jbar;\n"
"        const uint uz = idx / p.jbar;\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const ulong fidx = (ulong)xf_side * (ulong)jk + (ulong)(iy + p.jbar * iz);\n"
"        float val = xf_bval[fidx];\n"
"        if (p.has_interp != 0u) {\n"
"            const int islot = xf_interp_slot[fidx];\n"
"            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];\n"
"        }\n"
"        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ik) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uz = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const ulong fidx = (ulong)yf_side * (ulong)ik + (ulong)(ix + p.ibar * iz);\n"
"        float val = yf_bval[fidx];\n"
"        if (p.has_interp != 0u) {\n"
"            const int islot = yf_interp_slot[fidx];\n"
"            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];\n"
"        }\n"
"        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ij) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uy = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const ulong fidx = (ulong)zf_side * (ulong)ij + (ulong)(ix + p.ibar * iy);\n"
"        float val = zf_bval[fidx];\n"
"        if (p.has_interp != 0u) {\n"
"            const int islot = zf_interp_slot[fidx];\n"
"            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];\n"
"        }\n"
"        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;\n"
"    }\n"
"}\n"
"\n"
"// Initialize 2D upwind exterior boundary fronts for all 8 octants (DF64)\n"
"kernel void fvdom_init_faces_df64(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const AngleDataDF64* angles [[buffer(1)]],\n"
"    device const df64* xf_bval [[buffer(2)]],\n"
"    device const df64* yf_bval [[buffer(3)]],\n"
"    device const df64* zf_bval [[buffer(4)]],\n"
"    device const int* xf_interp_slot [[buffer(5)]],\n"
"    device const int* yf_interp_slot [[buffer(6)]],\n"
"    device const int* zf_interp_slot [[buffer(7)]],\n"
"    device const df64* interp_bval [[buffer(8)]],\n"
"    device df64* il_xf [[buffer(9)]],\n"
"    device df64* il_yf [[buffer(10)]],\n"
"    device df64* il_zf [[buffer(11)]],\n"
"    uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    const uint a_loc = gid.x;\n"
"    const uint idx = gid.y;\n"
"    const uint oct = gid.z;\n"
"    if (oct >= 8u) return;\n"
"    const uint m_oct = p.oct_cnt[oct];\n"
"    if (a_loc >= m_oct) return;\n"
"\n"
"    const uint orig_ia = angles[p.oct_off[oct] + a_loc].orig_ia;\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint xf_side = (sx > 0) ? 0u : 1u;\n"
"    const uint yf_side = (sy > 0) ? 0u : 1u;\n"
"    const uint zf_side = (sz > 0) ? 0u : 1u;\n"
"\n"
"    const uint jk = p.jbar * p.kbar;\n"
"    const uint ik = p.ibar * p.kbar;\n"
"    const uint ij = p.ibar * p.jbar;\n"
"\n"
"    if (idx < jk) {\n"
"        const uint uy = idx % p.jbar;\n"
"        const uint uz = idx / p.jbar;\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const ulong fidx = (ulong)xf_side * (ulong)jk + (ulong)(iy + p.jbar * iz);\n"
"        df64 val = xf_bval[fidx];\n"
"        if (p.has_interp != 0u) {\n"
"            const int islot = xf_interp_slot[fidx];\n"
"            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];\n"
"        }\n"
"        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ik) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uz = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const ulong fidx = (ulong)yf_side * (ulong)ik + (ulong)(ix + p.ibar * iz);\n"
"        df64 val = yf_bval[fidx];\n"
"        if (p.has_interp != 0u) {\n"
"            const int islot = yf_interp_slot[fidx];\n"
"            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];\n"
"        }\n"
"        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ij) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uy = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const ulong fidx = (ulong)zf_side * (ulong)ij + (ulong)(ix + p.ibar * iy);\n"
"        df64 val = zf_bval[fidx];\n"
"        if (p.has_interp != 0u) {\n"
"            const int islot = zf_interp_slot[fidx];\n"
"            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];\n"
"        }\n"
"        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;\n"
"    }\n"
"}\n"
"\n"
"// Blocked 4x4x4 register-resident wavefront FVDOM sweep kernel (FP32)\n"
"// Grid: (n_tiles_diag, n_simd_max, 8), Threadgroup: (32, 1, 1), Zero threadgroup memory.\n"
"kernel void fvdom_sweep_fp32(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const uint4* all_tiles [[buffer(1)]],\n"
"    device const AngleDataFP32* angles [[buffer(2)]],\n"
"    device const float* grid_m [[buffer(3)]],\n"
"    device const float* ew_ab [[buffer(4)]],\n"
"    device const float* extcoe [[buffer(5)]],\n"
"    device const float* rte_src [[buffer(6)]],\n"
"    device const int* cell_spec [[buffer(7)]],\n"
"    device const int* spec_walls [[buffer(8)]],\n"
"    device const float* wall_bval [[buffer(9)]],\n"
"    device const uint* cell_cap [[buffer(10)]],\n"
"    device const uint* cap_slot [[buffer(11)]],\n"
"    device const uchar* cap_kind [[buffer(12)]],\n"
"    device float* il_xf [[buffer(13)]],\n"
"    device float* il_yf [[buffer(14)]],\n"
"    device float* il_zf [[buffer(15)]],\n"
"    device float* uiid_sg [[buffer(16)]],\n"
"    device float* cap_out [[buffer(17)]],\n"
"    constant uint2& diag_info [[buffer(18)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    const uint tile_idx = tgid.x;\n"
"    const uint sg_idx = tgid.y;\n"
"    const uint oct = tgid.z;\n"
"    if (tile_idx >= diag_info.y || oct >= 8u) return;\n"
"\n"
"    const uint m_oct = p.oct_cnt[oct];\n"
"    const uint a_loc = sg_idx * 32u + tid;\n"
"    if (sg_idx * 32u >= m_oct) return;\n"
"\n"
"    const uint4 tile = all_tiles[diag_info.x + tile_idx];\n"
"    const uint ux0 = tile.x * 4u;\n"
"    const uint uy0 = tile.y * 4u;\n"
"    const uint uz0 = tile.z * 4u;\n"
"    const uint lx_end = min(4u, p.ibar - ux0);\n"
"    const uint ly_end = min(4u, p.jbar - uy0);\n"
"    const uint lz_end = min(4u, p.kbar - uz0);\n"
"\n"
"    const bool active = (a_loc < m_oct);\n"
"    AngleDataFP32 ang;\n"
"    if (active) {\n"
"        ang = angles[p.oct_off[oct] + a_loc];\n"
"    } else {\n"
"        ang.axl = 0.0f; ang.ayl = 0.0f; ang.azl = 0.0f;\n"
"        ang.rx = 0.0f; ang.ry = 0.0f; ang.rz = 0.0f;\n"
"        ang.rsa = 1.0f; ang.src_fac = 0.0f; ang.w = 0.0f; ang.orig_ia = 0u;\n"
"    }\n"
"\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u;\n"
"    const uint f_y_up = (sy > 0) ? 2u : 3u;\n"
"    const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"\n"
"    const uint rdx_off = p.ibar;\n"
"    const uint dy_off  = 2u * p.ibar;\n"
"    const uint rdy_off = dy_off + p.jbar;\n"
"    const uint dz_off  = rdy_off + p.jbar;\n"
"    const uint rdz_off = dz_off + p.kbar;\n"
"\n"
"    const uint ew_b_off = p.n_ew + 1u;\n"
"    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)p.n_cells;\n"
"    const ulong xf_base = p.xf_off[oct];\n"
"    const ulong yf_base = p.yf_off[oct];\n"
"    const ulong zf_base = p.zf_off[oct];\n"
"\n"
"    float xu_reg[4][4];\n"
"    float yf_reg[4][4];\n"
"    float zf_reg[4][4];\n"
"\n"
"    if (active) {\n"
"        for (uint lz = 0u; lz < lz_end; ++lz) {\n"
"            const uint uz = uz0 + lz;\n"
"            for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"                const uint uy = uy0 + ly;\n"
"                xu_reg[lz][ly] = il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)];\n"
"            }\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                yf_reg[lz][lx] = il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)];\n"
"            }\n"
"        }\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                zf_reg[ly][lx] = il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)];\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    for (uint lz = 0u; lz < lz_end; ++lz) {\n"
"        const uint uz = uz0 + lz;\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const float dz_k  = grid_m[dz_off + iz];\n"
"        const float rdz_k = grid_m[rdz_off + iz];\n"
"        const float az = ang.azl * rdz_k;\n"
"        const float cz = dz_k * ang.rz;\n"
"\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"            const float dy_j  = grid_m[dy_off + iy];\n"
"            const float rdy_j = grid_m[rdy_off + iy];\n"
"            const float ay = ang.ayl * rdy_j;\n"
"            const float cy = dy_j * ang.ry;\n"
"            float xu = active ? xu_reg[lz][ly] : 0.0f;\n"
"\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"                const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"\n"
"                const int sp = (p.has_special != 0u) ? cell_spec[c] : 0;\n"
"                float ilc = p.il_ambient_f;\n"
"                float xd = ilc;\n"
"                float yd = ilc;\n"
"                float zd = ilc;\n"
"\n"
"                if (sp >= 0 && active) {\n"
"                    const float dx_i  = grid_m[ix];\n"
"                    const float rdx_i = grid_m[rdx_off + ix];\n"
"                    const float kap = extcoe[c];\n"
"                    const float src = rte_src[c];\n"
"                    float xul = xu;\n"
"                    float yul = yf_reg[lz][lx];\n"
"                    float zul = zf_reg[ly][lx];\n"
"\n"
"                    if (sp > 0) {\n"
"                        const ulong bw = (ulong)(uint)(sp - 1) * 6ul;\n"
"                        const int iwx = spec_walls[bw + f_x_up];\n"
"                        const int iwy = spec_walls[bw + f_y_up];\n"
"                        const int iwz = spec_walls[bw + f_z_up];\n"
"                        if (iwx > 0) xul = wall_bval[iwx - 1];\n"
"                        if (iwy > 0) yul = wall_bval[iwy - 1];\n"
"                        if (iwz > 0) zul = wall_bval[iwz - 1];\n"
"                    }\n"
"\n"
"                    const float ax = ang.axl * rdx_i;\n"
"                    if (p.rad_diff_scheme == 1u) {\n"
"                        const float rap = 1.0f / (ax + ay + az + kap * ang.rsa);\n"
"                        ilc = max(0.0f, rap * (ax * xul + ay * yul + az * zul + ang.src_fac * src));\n"
"                        xd = ilc;\n"
"                        yd = ilc;\n"
"                        zd = ilc;\n"
"                    } else {\n"
"                        float fx = 2.0f;\n"
"                        float fy = 2.0f;\n"
"                        float fz = 2.0f;\n"
"                        float fm1x = 1.0f;\n"
"                        float fm1y = 1.0f;\n"
"                        float fm1z = 1.0f;\n"
"                        if (p.rad_diff_scheme == 3u && kap > p.two_eps_f) {\n"
"                            const float kx = kap * (dx_i * ang.rx);\n"
"                            if (!isfinite(kx) || kx >= p.f_exp_weight_max_f) {\n"
"                                const float tau = kx / p.rdtau_exp_weight_f;\n"
"                                fm1x = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));\n"
"                                fx = 1.0f + fm1x;\n"
"                            } else {\n"
"                                const uint itx = min(uint(kx), p.n_ew);\n"
"                                fx = ew_ab[itx] + kx * ew_ab[ew_b_off + itx];\n"
"                                fm1x = fx - 1.0f;\n"
"                            }\n"
"\n"
"                            const float ky = kap * cy;\n"
"                            if (!isfinite(ky) || ky >= p.f_exp_weight_max_f) {\n"
"                                const float tau = ky / p.rdtau_exp_weight_f;\n"
"                                fm1y = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));\n"
"                                fy = 1.0f + fm1y;\n"
"                            } else {\n"
"                                const uint ity = min(uint(ky), p.n_ew);\n"
"                                fy = ew_ab[ity] + ky * ew_ab[ew_b_off + ity];\n"
"                                fm1y = fy - 1.0f;\n"
"                            }\n"
"\n"
"                            const float kz = kap * cz;\n"
"                            if (!isfinite(kz) || kz >= p.f_exp_weight_max_f) {\n"
"                                const float tau = kz / p.rdtau_exp_weight_f;\n"
"                                fm1z = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));\n"
"                                fz = 1.0f + fm1z;\n"
"                            } else {\n"
"                                const uint itz = min(uint(kz), p.n_ew);\n"
"                                fz = ew_ab[itz] + kz * ew_ab[ew_b_off + itz];\n"
"                                fm1z = fz - 1.0f;\n"
"                            }\n"
"                        }\n"
"\n"
"                        const float bx = ax * fx;\n"
"                        const float by = ay * fy;\n"
"                        const float bz = az * fz;\n"
"                        const float rap = 1.0f / (bx + by + bz + kap * ang.rsa);\n"
"                        ilc = rap * (bx * xul + by * yul + bz * zul + ang.src_fac * src);\n"
"                        if (sp > 0) ilc = max(0.0f, ilc);\n"
"                        xd = fx * ilc - fm1x * xul;\n"
"                        yd = fy * ilc - fm1y * yul;\n"
"                        zd = fz * ilc - fm1z * zul;\n"
"\n"
"                        if (min(min(ilc, xd), min(yd, zd)) < 0.0f) {\n"
"                            float ilv = max(0.0f, ilc);\n"
"                            xd = fx * ilv - fm1x * xul;\n"
"                            yd = fy * ilv - fm1y * yul;\n"
"                            zd = fz * ilv - fm1z * zul;\n"
"                            bool m0 = false, m1 = false, m2 = false;\n"
"                            float fwx = fx, fwy = fy, fwz = fz;\n"
"                            float fwxd = fx, fwyd = fy, fwzd = fz;\n"
"                            for (int nit = 0; nit < 3; ++nit) {\n"
"                                bool added = false;\n"
"                                if (!m0 && xd < 0.0f) { m0 = true; added = true; }\n"
"                                if (!m1 && yd < 0.0f) { m1 = true; added = true; }\n"
"                                if (!m2 && zd < 0.0f) { m2 = true; added = true; }\n"
"                                if (!added) break;\n"
"                                if (m0) { xd = 0.0f; fwx = 1.0f; fwxd = 0.0f; }\n"
"                                if (m1) { yd = 0.0f; fwy = 1.0f; fwyd = 0.0f; }\n"
"                                if (m2) { zd = 0.0f; fwz = 1.0f; fwzd = 0.0f; }\n"
"                                const float asum = ax * fwxd + ay * fwyd + az * fwzd;\n"
"                                const float aiusum = ax * fwx * xul + ay * fwy * yul + az * fwz * zul;\n"
"                                const float denom_n = asum + kap * ang.rsa;\n"
"                                ilv = (denom_n > p.two_eps_f)\n"
"                                    ? max(0.0f, (aiusum + ang.src_fac * src) / denom_n)\n"
"                                    : 0.0f;\n"
"                                if (!m0) xd = fwx * ilv - fm1x * xul;\n"
"                                if (!m1) yd = fwy * ilv - fm1y * yul;\n"
"                                if (!m2) zd = fwz * ilv - fm1z * zul;\n"
"                            }\n"
"                            ilc = ilv;\n"
"                        }\n"
"                    }\n"
"                }\n"
"\n"
"                if (active && (p.has_interior_cap != 0u || ux == p.ibar - 1u || uy == p.jbar - 1u || uz == p.kbar - 1u)) {\n"
"                    const uint cap_meta = cell_cap[c];\n"
"                    if (cap_meta != 0u) {\n"
"                        const uint cnt = cap_meta >> 24;\n"
"                        const uint start = cap_meta & 0xFFFFFFu;\n"
"                        for (uint k = 0u; k < cnt; ++k) {\n"
"                            const uchar kd_raw = cap_kind[start + k];\n"
"                            if ((kd_raw & 4u) != 0u) {\n"
"                                const uint axis = (uint)((kd_raw >> 3) & 3u);\n"
"                                const uint want = (uint)((kd_raw >> 5) & 1u);\n"
"                                if (((oct >> axis) & 1u) != want) continue;\n"
"                            }\n"
"                            const uint sl = cap_slot[start + k];\n"
"                            const uchar kd = kd_raw & 3u;\n"
"                            float cval = ilc;\n"
"                            if (kd == 1u) cval = xd;\n"
"                            else if (kd == 2u) cval = yd;\n"
"                            else if (kd == 3u) cval = zd;\n"
"                            cap_out[(ulong)sl * (ulong)p.na_total + (ulong)ang.orig_ia] = cval;\n"
"                        }\n"
"                    }\n"
"                }\n"
"\n"
"                const float g_simd = simd_sum(active ? (ang.w * ilc) : 0.0f);\n"
"                if (lane == 0u) {\n"
"                    uiid_sg[uiid_base + (ulong)c] = g_simd;\n"
"                }\n"
"\n"
"                if (active) {\n"
"                    xu = xd;\n"
"                    yf_reg[lz][lx] = yd;\n"
"                    zf_reg[ly][lx] = zd;\n"
"                }\n"
"            }\n"
"            if (active) {\n"
"                xu_reg[lz][ly] = xu;\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    if (active) {\n"
"        for (uint lz = 0u; lz < lz_end; ++lz) {\n"
"            const uint uz = uz0 + lz;\n"
"            for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"                const uint uy = uy0 + ly;\n"
"                il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = xu_reg[lz][ly];\n"
"            }\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = yf_reg[lz][lx];\n"
"            }\n"
"        }\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = zf_reg[ly][lx];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// Blocked 4x4x4 register-resident wavefront FVDOM sweep kernel (DF64 double-float)\n"
"kernel void fvdom_sweep_df64(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const uint4* all_tiles [[buffer(1)]],\n"
"    device const AngleDataDF64* angles [[buffer(2)]],\n"
"    device const df64* grid_m [[buffer(3)]],\n"
"    device const df64* ew_ab [[buffer(4)]],\n"
"    device const df64* extcoe [[buffer(5)]],\n"
"    device const df64* rte_src [[buffer(6)]],\n"
"    device const int* cell_spec [[buffer(7)]],\n"
"    device const int* spec_walls [[buffer(8)]],\n"
"    device const df64* wall_bval [[buffer(9)]],\n"
"    device const uint* cell_cap [[buffer(10)]],\n"
"    device const uint* cap_slot [[buffer(11)]],\n"
"    device const uchar* cap_kind [[buffer(12)]],\n"
"    device df64* il_xf [[buffer(13)]],\n"
"    device df64* il_yf [[buffer(14)]],\n"
"    device df64* il_zf [[buffer(15)]],\n"
"    device df64* uiid_sg [[buffer(16)]],\n"
"    device df64* cap_out [[buffer(17)]],\n"
"    constant uint2& diag_info [[buffer(18)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]])\n"
"{\n"
"    const uint tile_idx = tgid.x;\n"
"    const uint sg_idx = tgid.y;\n"
"    const uint oct = tgid.z;\n"
"    if (tile_idx >= diag_info.y || oct >= 8u) return;\n"
"\n"
"    const uint m_oct = p.oct_cnt[oct];\n"
"    const uint a_loc = sg_idx * 32u + tid;\n"
"    if (sg_idx * 32u >= m_oct) return;\n"
"\n"
"    const uint4 tile = all_tiles[diag_info.x + tile_idx];\n"
"    const uint ux0 = tile.x * 4u;\n"
"    const uint uy0 = tile.y * 4u;\n"
"    const uint uz0 = tile.z * 4u;\n"
"    const uint lx_end = min(4u, p.ibar - ux0);\n"
"    const uint ly_end = min(4u, p.jbar - uy0);\n"
"    const uint lz_end = min(4u, p.kbar - uz0);\n"
"\n"
"    const bool active = (a_loc < m_oct);\n"
"    AngleDataDF64 ang;\n"
"    if (active) {\n"
"        ang = angles[p.oct_off[oct] + a_loc];\n"
"    } else {\n"
"        const df64 z = df64(0.0f, 0.0f);\n"
"        ang.axl = z; ang.ayl = z; ang.azl = z;\n"
"        ang.rx = z; ang.ry = z; ang.rz = z;\n"
"        ang.rsa = df64(1.0f, 0.0f); ang.src_fac = z; ang.w = z; ang.orig_ia = 0u;\n"
"    }\n"
"\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u;\n"
"    const uint f_y_up = (sy > 0) ? 2u : 3u;\n"
"    const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"\n"
"    const uint rdx_off = p.ibar;\n"
"    const uint dy_off  = 2u * p.ibar;\n"
"    const uint rdy_off = dy_off + p.jbar;\n"
"    const uint dz_off  = rdy_off + p.jbar;\n"
"    const uint rdz_off = dz_off + p.kbar;\n"
"\n"
"    const uint ew_b_off = p.n_ew + 1u;\n"
"    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)p.n_cells;\n"
"    const ulong xf_base = p.xf_off[oct];\n"
"    const ulong yf_base = p.yf_off[oct];\n"
"    const ulong zf_base = p.zf_off[oct];\n"
"    const df64 one_df = df64(1.0f, 0.0f);\n"
"    const df64 two_df = df64(2.0f, 0.0f);\n"
"\n"
"    df64 xu_reg[4][4];\n"
"    df64 yf_reg[4][4];\n"
"    df64 zf_reg[4][4];\n"
"\n"
"    if (active) {\n"
"        for (uint lz = 0u; lz < lz_end; ++lz) {\n"
"            const uint uz = uz0 + lz;\n"
"            for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"                const uint uy = uy0 + ly;\n"
"                xu_reg[lz][ly] = il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)];\n"
"            }\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                yf_reg[lz][lx] = il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)];\n"
"            }\n"
"        }\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                zf_reg[ly][lx] = il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)];\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    for (uint lz = 0u; lz < lz_end; ++lz) {\n"
"        const uint uz = uz0 + lz;\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const df64 dz_k  = grid_m[dz_off + iz];\n"
"        const df64 rdz_k = grid_m[rdz_off + iz];\n"
"        const df64 az = df_mul(ang.azl, rdz_k);\n"
"        const df64 cz = df_mul(dz_k, ang.rz);\n"
"\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"            const df64 dy_j  = grid_m[dy_off + iy];\n"
"            const df64 rdy_j = grid_m[rdy_off + iy];\n"
"            const df64 ay = df_mul(ang.ayl, rdy_j);\n"
"            const df64 cy = df_mul(dy_j, ang.ry);\n"
"            df64 xu = active ? xu_reg[lz][ly] : df64(0.0f, 0.0f);\n"
"\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"                const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"\n"
"                const int sp = (p.has_special != 0u) ? cell_spec[c] : 0;\n"
"                df64 ilc = p.il_ambient_df;\n"
"                df64 xd = ilc;\n"
"                df64 yd = ilc;\n"
"                df64 zd = ilc;\n"
"\n"
"                if (sp >= 0 && active) {\n"
"                    const df64 dx_i  = grid_m[ix];\n"
"                    const df64 rdx_i = grid_m[rdx_off + ix];\n"
"                    const df64 kap = extcoe[c];\n"
"                    const df64 src = rte_src[c];\n"
"                    df64 xul = xu;\n"
"                    df64 yul = yf_reg[lz][lx];\n"
"                    df64 zul = zf_reg[ly][lx];\n"
"\n"
"                    if (sp > 0) {\n"
"                        const ulong bw = (ulong)(uint)(sp - 1) * 6ul;\n"
"                        const int iwx = spec_walls[bw + f_x_up];\n"
"                        const int iwy = spec_walls[bw + f_y_up];\n"
"                        const int iwz = spec_walls[bw + f_z_up];\n"
"                        if (iwx > 0) xul = wall_bval[iwx - 1];\n"
"                        if (iwy > 0) yul = wall_bval[iwy - 1];\n"
"                        if (iwz > 0) zul = wall_bval[iwz - 1];\n"
"                    }\n"
"\n"
"                    const df64 ax = df_mul(ang.axl, rdx_i);\n"
"                    if (p.rad_diff_scheme == 1u) {\n"
"                        const df64 denom = df_add(df_add(ax, ay), df_add(az, df_mul(kap, ang.rsa)));\n"
"                        const df64 numer = df_add(df_add(df_mul(ax, xul), df_mul(ay, yul)),\n"
"                                                  df_add(df_mul(az, zul), df_mul(ang.src_fac, src)));\n"
"                        ilc = df_max0(df_div(numer, denom));\n"
"                        xd = ilc;\n"
"                        yd = ilc;\n"
"                        zd = ilc;\n"
"                    } else {\n"
"                        df64 fx = two_df;\n"
"                        df64 fy = two_df;\n"
"                        df64 fz = two_df;\n"
"                        df64 fm1x = one_df;\n"
"                        df64 fm1y = one_df;\n"
"                        df64 fm1z = one_df;\n"
"                        if (p.rad_diff_scheme == 3u && df_is_neg(df_sub(p.two_eps_df, kap))) {\n"
"                            const df64 kx = df_mul(kap, df_mul(dx_i, ang.rx));\n"
"                            if (!isfinite(kx.x) || !df_is_neg(df_sub(kx, p.f_exp_weight_max_df))) {\n"
"                                const df64 tau = df_div(kx, p.rdtau_exp_weight_df);\n"
"                                fm1x = (!isfinite(tau.x) || tau.x >= 1.0e20f)\n"
"                                     ? df64(0.0f, 0.0f)\n"
"                                     : df_div(one_df, df_sub(tau, one_df));\n"
"                                fx = df_add(one_df, fm1x);\n"
"                            } else {\n"
"                                const uint itx = min(uint(kx.x), p.n_ew);\n"
"                                fx = df_add(ew_ab[itx], df_mul(kx, ew_ab[ew_b_off + itx]));\n"
"                                fm1x = df_sub(fx, one_df);\n"
"                            }\n"
"\n"
"                            const df64 ky = df_mul(kap, cy);\n"
"                            if (!isfinite(ky.x) || !df_is_neg(df_sub(ky, p.f_exp_weight_max_df))) {\n"
"                                const df64 tau = df_div(ky, p.rdtau_exp_weight_df);\n"
"                                fm1y = (!isfinite(tau.x) || tau.x >= 1.0e20f)\n"
"                                     ? df64(0.0f, 0.0f)\n"
"                                     : df_div(one_df, df_sub(tau, one_df));\n"
"                                fy = df_add(one_df, fm1y);\n"
"                            } else {\n"
"                                const uint ity = min(uint(ky.x), p.n_ew);\n"
"                                fy = df_add(ew_ab[ity], df_mul(ky, ew_ab[ew_b_off + ity]));\n"
"                                fm1y = df_sub(fy, one_df);\n"
"                            }\n"
"\n"
"                            const df64 kz = df_mul(kap, cz);\n"
"                            if (!isfinite(kz.x) || !df_is_neg(df_sub(kz, p.f_exp_weight_max_df))) {\n"
"                                const df64 tau = df_div(kz, p.rdtau_exp_weight_df);\n"
"                                fm1z = (!isfinite(tau.x) || tau.x >= 1.0e20f)\n"
"                                     ? df64(0.0f, 0.0f)\n"
"                                     : df_div(one_df, df_sub(tau, one_df));\n"
"                                fz = df_add(one_df, fm1z);\n"
"                            } else {\n"
"                                const uint itz = min(uint(kz.x), p.n_ew);\n"
"                                fz = df_add(ew_ab[itz], df_mul(kz, ew_ab[ew_b_off + itz]));\n"
"                                fm1z = df_sub(fz, one_df);\n"
"                            }\n"
"                        }\n"
"\n"
"                        const df64 bx = df_mul(ax, fx);\n"
"                        const df64 by = df_mul(ay, fy);\n"
"                        const df64 bz = df_mul(az, fz);\n"
"                        const df64 denom = df_add(df_add(bx, by), df_add(bz, df_mul(kap, ang.rsa)));\n"
"                        const df64 numer = df_add(df_add(df_mul(bx, xul), df_mul(by, yul)),\n"
"                                                  df_add(df_mul(bz, zul), df_mul(ang.src_fac, src)));\n"
"                        ilc = df_div(numer, denom);\n"
"                        if (sp > 0) ilc = df_max0(ilc);\n"
"                        xd = df_sub(df_mul(fx, ilc), df_mul(fm1x, xul));\n"
"                        yd = df_sub(df_mul(fy, ilc), df_mul(fm1y, yul));\n"
"                        zd = df_sub(df_mul(fz, ilc), df_mul(fm1z, zul));\n"
"\n"
"                        if (df_is_neg(ilc) || df_is_neg(xd) || df_is_neg(yd) || df_is_neg(zd)) {\n"
"                            df64 ilv = df_max0(ilc);\n"
"                            xd = df_sub(df_mul(fx, ilv), df_mul(fm1x, xul));\n"
"                            yd = df_sub(df_mul(fy, ilv), df_mul(fm1y, yul));\n"
"                            zd = df_sub(df_mul(fz, ilv), df_mul(fm1z, zul));\n"
"                            bool m0 = false, m1 = false, m2 = false;\n"
"                            df64 fwx = fx, fwy = fy, fwz = fz;\n"
"                            df64 fwxd = fx, fwyd = fy, fwzd = fz;\n"
"                            for (int nit = 0; nit < 3; ++nit) {\n"
"                                bool added = false;\n"
"                                if (!m0 && df_is_neg(xd)) { m0 = true; added = true; }\n"
"                                if (!m1 && df_is_neg(yd)) { m1 = true; added = true; }\n"
"                                if (!m2 && df_is_neg(zd)) { m2 = true; added = true; }\n"
"                                if (!added) break;\n"
"                                if (m0) { xd = df64(0.0f, 0.0f); fwx = one_df; fwxd = df64(0.0f, 0.0f); }\n"
"                                if (m1) { yd = df64(0.0f, 0.0f); fwy = one_df; fwyd = df64(0.0f, 0.0f); }\n"
"                                if (m2) { zd = df64(0.0f, 0.0f); fwz = one_df; fwzd = df64(0.0f, 0.0f); }\n"
"                                const df64 asum = df_add(df_mul(ax, fwxd), df_add(df_mul(ay, fwyd), df_mul(az, fwzd)));\n"
"                                const df64 aiusum = df_add(df_mul(df_mul(ax, fwx), xul),\n"
"                                                           df_add(df_mul(df_mul(ay, fwy), yul), df_mul(df_mul(az, fwz), zul)));\n"
"                                const df64 denom_n = df_add(asum, df_mul(kap, ang.rsa));\n"
"                                ilv = df_is_neg(df_sub(p.two_eps_df, denom_n))\n"
"                                    ? df_max0(df_div(df_add(aiusum, df_mul(ang.src_fac, src)), denom_n))\n"
"                                    : df64(0.0f, 0.0f);\n"
"                                if (!m0) xd = df_sub(df_mul(fwx, ilv), df_mul(fm1x, xul));\n"
"                                if (!m1) yd = df_sub(df_mul(fwy, ilv), df_mul(fm1y, yul));\n"
"                                if (!m2) zd = df_sub(df_mul(fwz, ilv), df_mul(fm1z, zul));\n"
"                            }\n"
"                            ilc = ilv;\n"
"                        }\n"
"                    }\n"
"                }\n"
"\n"
"                if (active && (p.has_interior_cap != 0u || ux == p.ibar - 1u || uy == p.jbar - 1u || uz == p.kbar - 1u)) {\n"
"                    const uint cap_meta = cell_cap[c];\n"
"                    if (cap_meta != 0u) {\n"
"                        const uint cnt = cap_meta >> 24;\n"
"                        const uint start = cap_meta & 0xFFFFFFu;\n"
"                        for (uint k = 0u; k < cnt; ++k) {\n"
"                            const uchar kd_raw = cap_kind[start + k];\n"
"                            if ((kd_raw & 4u) != 0u) {\n"
"                                const uint axis = (uint)((kd_raw >> 3) & 3u);\n"
"                                const uint want = (uint)((kd_raw >> 5) & 1u);\n"
"                                if (((oct >> axis) & 1u) != want) continue;\n"
"                            }\n"
"                            const uint sl = cap_slot[start + k];\n"
"                            const uchar kd = kd_raw & 3u;\n"
"                            df64 cval = ilc;\n"
"                            if (kd == 1u) cval = xd;\n"
"                            else if (kd == 2u) cval = yd;\n"
"                            else if (kd == 3u) cval = zd;\n"
"                            cap_out[(ulong)sl * (ulong)p.na_total + (ulong)ang.orig_ia] = cval;\n"
"                        }\n"
"                    }\n"
"                }\n"
"\n"
"                df64 acc = active ? df_mul(ang.w, ilc) : df64(0.0f, 0.0f);\n"
"                for (ushort offset = 16u; offset > 0u; offset >>= 1u) {\n"
"                    const float ox = simd_shuffle_down(acc.x, offset);\n"
"                    const float oy = simd_shuffle_down(acc.y, offset);\n"
"                    acc = df_add(acc, df64(ox, oy));\n"
"                }\n"
"                if (lane == 0u) {\n"
"                    uiid_sg[uiid_base + (ulong)c] = acc;\n"
"                }\n"
"\n"
"                if (active) {\n"
"                    xu = xd;\n"
"                    yf_reg[lz][lx] = yd;\n"
"                    zf_reg[ly][lx] = zd;\n"
"                }\n"
"            }\n"
"            if (active) {\n"
"                xu_reg[lz][ly] = xu;\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    if (active) {\n"
"        for (uint lz = 0u; lz < lz_end; ++lz) {\n"
"            const uint uz = uz0 + lz;\n"
"            for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"                const uint uy = uy0 + ly;\n"
"                il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = xu_reg[lz][ly];\n"
"            }\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = yf_reg[lz][lx];\n"
"            }\n"
"        }\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = zf_reg[ly][lx];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// Reduce uiid_sg slices across all active octants and SIMD groups into uiid_out (FP32)\n"
"kernel void fvdom_reduce_uiid_fp32(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const float* uiid_sg [[buffer(1)]],\n"
"    device float* uiid_out [[buffer(2)]],\n"
"    uint c [[thread_position_in_grid]])\n"
"{\n"
"    if (c >= p.n_cells) return;\n"
"    float s = 0.0f;\n"
"    for (uint oct = 0u; oct < 8u; ++oct) {\n"
"        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;\n"
"        const uint ob = oct * p.n_simd_max;\n"
"        for (uint sg = 0u; sg < n_sg; ++sg) {\n"
"            s += uiid_sg[(ulong)(ob + sg) * (ulong)p.n_cells + (ulong)c];\n"
"        }\n"
"    }\n"
"    uiid_out[c] = s;\n"
"}\n"
"\n"
"// Reduce uiid_sg slices across all active octants and SIMD groups into uiid_out (DF64)\n"
"kernel void fvdom_reduce_uiid_df64(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const df64* uiid_sg [[buffer(1)]],\n"
"    device df64* uiid_out [[buffer(2)]],\n"
"    uint c [[thread_position_in_grid]])\n"
"{\n"
"    if (c >= p.n_cells) return;\n"
"    df64 s = df64(0.0f, 0.0f);\n"
"    for (uint oct = 0u; oct < 8u; ++oct) {\n"
"        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;\n"
"        const uint ob = oct * p.n_simd_max;\n"
"        for (uint sg = 0u; sg < n_sg; ++sg) {\n"
"            s = df_add(s, uiid_sg[(ulong)(ob + sg) * (ulong)p.n_cells + (ulong)c]);\n"
"        }\n"
"    }\n"
"    uiid_out[c] = s;\n"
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
@property (nonatomic, assign) uint32_t ntx;
@property (nonatomic, assign) uint32_t nty;
@property (nonatomic, assign) uint32_t ntz;
@property (nonatomic, assign) int64_t topoStamp;
@property (nonatomic, assign) int isDf64;
@property (nonatomic, assign) uint32_t hasSpecial;
@property (nonatomic, assign) uint32_t hasInteriorCap;
@property (nonatomic, assign) uint32_t nDiag;
@property (nonatomic, assign) uint32_t *diagOffset;
@property (nonatomic, assign) uint32_t *diagCount;
@property (nonatomic, strong) FdsPooledBuffer *tileCoords;
@property (nonatomic, strong) FdsPooledBuffer *gridM;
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
        _gridM = [[FdsPooledBuffer alloc] init];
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
static int g_last_is_df64 = 0;

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_library = nil;
static id<MTLComputePipelineState> g_pso_init_fp32 = nil;
static id<MTLComputePipelineState> g_pso_init_df64 = nil;
static id<MTLComputePipelineState> g_pso_sweep_fp32 = nil;
static id<MTLComputePipelineState> g_pso_sweep_df64 = nil;
static id<MTLComputePipelineState> g_pso_reduce_fp32 = nil;
static id<MTLComputePipelineState> g_pso_reduce_df64 = nil;

static FdsPooledBuffer *g_exp_ab = nil;
static int g_exp_cached_n = -1;
static int g_exp_cached_df64 = -1;

static FdsPooledBuffer *g_dyn[FDS_DYN_COUNT];
static FdsPooledBuffer *g_il_xf = nil;
static FdsPooledBuffer *g_il_yf = nil;
static FdsPooledBuffer *g_il_zf = nil;
static FdsPooledBuffer *g_uiid_sg = nil;

static NSMutableDictionary<NSNumber *, FdsMeshStaticCache *> *g_mesh_caches = nil;

static int ensure_buffer(FdsPooledBuffer *pb, size_t needed_bytes) {
    if (pb == nil) return 0;
    if (needed_bytes < 64u) needed_bytes = 64u;
    if (pb.buf != nil && pb.capacity >= needed_bytes) return 1;
    size_t alloc_bytes = needed_bytes + (needed_bytes >> 2);
    if (alloc_bytes < 4096u) alloc_bytes = 4096u;
    if (g_mem_budget_bytes > 0 && alloc_bytes > (size_t)g_mem_budget_bytes) {
        if (needed_bytes > (size_t)g_mem_budget_bytes) return 0;
        alloc_bytes = needed_bytes;
    }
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
        char *exe_buf = (char *)malloc((size_t)exe_sz + 1u);
        if (exe_buf != NULL) {
            if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
                char *real_exe = realpath(exe_buf, NULL);
                const char *use_path = real_exe ? real_exe : exe_buf;
                NSString *exeStr = [NSString stringWithUTF8String:use_path];
                NSString *dirStr = [exeStr stringByDeletingLastPathComponent];
                NSString *libPath = [dirStr stringByAppendingPathComponent:@"fds_metal_kernels.metallib"];
                if ([[NSFileManager defaultManager] fileExistsAtPath:libPath]) {
                    NSURL *u = [NSURL fileURLWithPath:libPath];
                    id<MTLLibrary> lib = [dev newLibraryWithURL:u error:&err];
                    if (lib != nil) {
                        free(real_exe);
                        free(exe_buf);
                        return lib;
                    }
                }
                free(real_exe);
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
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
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
        if (dev == nil || ![dev hasUnifiedMemory]) {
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
        g_pso_init_fp32 = make_pso(@"fvdom_init_faces_fp32");
        g_pso_init_df64 = make_pso(@"fvdom_init_faces_df64");
        g_pso_sweep_fp32 = make_pso(@"fvdom_sweep_fp32");
        g_pso_sweep_df64 = make_pso(@"fvdom_sweep_df64");
        g_pso_reduce_fp32 = make_pso(@"fvdom_reduce_uiid_fp32");
        g_pso_reduce_df64 = make_pso(@"fvdom_reduce_uiid_df64");

        if (!g_pso_init_fp32 || !g_pso_init_df64 ||
            !g_pso_sweep_fp32 || !g_pso_sweep_df64 ||
            !g_pso_reduce_fp32 || !g_pso_reduce_df64 ||
            [g_pso_sweep_fp32 threadExecutionWidth] != 32u ||
            [g_pso_sweep_df64 threadExecutionWidth] != 32u ||
            [g_pso_sweep_fp32 maxTotalThreadsPerThreadgroup] < 32u ||
            [g_pso_sweep_df64 maxTotalThreadsPerThreadgroup] < 32u) {
            g_pso_init_fp32 = nil; g_pso_init_df64 = nil;
            g_pso_sweep_fp32 = nil; g_pso_sweep_df64 = nil;
            g_pso_reduce_fp32 = nil; g_pso_reduce_df64 = nil;
            g_library = nil;
            g_queue = nil;
            g_device = nil;
            if (mem_budget_bytes_out) *mem_budget_bytes_out = 0;
            return 0;
        }

        g_exp_ab = [[FdsPooledBuffer alloc] init];
        for (int i = 0; i < FDS_DYN_COUNT; ++i) {
            g_dyn[i] = [[FdsPooledBuffer alloc] init];
        }
        g_il_xf = [[FdsPooledBuffer alloc] init];
        g_il_yf = [[FdsPooledBuffer alloc] init];
        g_il_zf = [[FdsPooledBuffer alloc] init];
        g_uiid_sg = [[FdsPooledBuffer alloc] init];
        g_mesh_caches = [NSMutableDictionary dictionary];

        uint64_t rec_ws = [dev recommendedMaxWorkingSetSize];
        if (rec_ws == 0u) rec_ws = 1024ULL * 1024ULL * 1024ULL;
        int64_t budget = (int64_t)(rec_ws / (uint64_t)g_n_local_ranks);
        budget = (budget * 3) / 4;
        if (budget < 256LL * 1024LL * 1024LL) budget = 256LL * 1024LL * 1024LL;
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

        g_exp_ab = nil;
        for (int i = 0; i < FDS_DYN_COUNT; ++i) g_dyn[i] = nil;
        g_il_xf = nil; g_il_yf = nil; g_il_zf = nil; g_uiid_sg = nil;

        g_pso_init_fp32 = nil; g_pso_init_df64 = nil;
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

void *fds_metal_get_dyn_buffer(int slot, int64_t bytes) {
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    void *ptr = NULL;
    @autoreleasepool {
        if (g_available && slot >= 0 && slot < FDS_DYN_COUNT) {
            size_t need = (bytes <= 0) ? 64u : (size_t)bytes;
            if (ensure_buffer(g_dyn[slot], need)) {
                ptr = g_dyn[slot].buf.contents;
            }
        }
    }
    fesetenv(&saved_fenv);
    return ptr;
}

void *fds_metal_get_uiid_ptr(int *is_df64_out) {
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    if (is_df64_out) *is_df64_out = g_last_is_df64;
    void *ptr = (g_dyn[FDS_DYN_UIID_OUT] && g_dyn[FDS_DYN_UIID_OUT].buf)
        ? g_dyn[FDS_DYN_UIID_OUT].buf.contents : NULL;
    fesetenv(&saved_fenv);
    return ptr;
}

void *fds_metal_get_cap_ptr(int *is_df64_out) {
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    if (is_df64_out) *is_df64_out = g_last_is_df64;
    void *ptr = (g_dyn[FDS_DYN_CAP_OUT] && g_dyn[FDS_DYN_CAP_OUT].buf)
        ? g_dyn[FDS_DYN_CAP_OUT].buf.contents : NULL;
    fesetenv(&saved_fenv);
    return ptr;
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
    if (n == 0u) return;
    vDSP_vdpsp(src, 1, dst, 1, (vDSP_Length)n);
}

static void convert_d2df64(const double *src, simd_float2 *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = double_to_df64(src[i]);
    }
}

static int fds_metal_fvdom_sweep_impl(
    int mesh_id,
    int ibar, int jbar, int kbar,
    int na_total, int rad_diff_scheme, int n_exp_weight,
    int use_fp32, int64_t topo_stamp,
    int has_special, int has_interp,
    int n_special, int n_cap, int n_slot,
    double rdtau_exp_weight, double f_exp_weight_max, double il_ambient, double two_eps,
    const double *dx, const double *dy, const double *dz,
    const double *rdx, const double *rdy, const double *rdz,
    const double *exp_a, const double *exp_b,
    const int *cell_spec, const int *spec_walls,
    const uint32_t *cell_cap, const uint32_t *cap_slot, const uint8_t *cap_kind,
    const int *oct_off, const int *oct_cnt)
{
    @autoreleasepool {
        if (!g_available) return 0;
        if (ibar <= 0 || jbar <= 0 || kbar <= 0 || na_total <= 0 ||
            n_exp_weight < 0 || n_special < 0 || n_cap < 0 || n_slot < 0) return 0;

        const int is_df64 = use_fp32 ? 0 : 1;
        const size_t elem_sz = is_df64 ? sizeof(simd_float2) : sizeof(float);
        const uint32_t ui = (uint32_t)ibar;
        const uint32_t uj = (uint32_t)jbar;
        const uint32_t uk = (uint32_t)kbar;
        const uint64_t ij_sz = (uint64_t)ui * (uint64_t)uj;
        if (ij_sz == 0ULL || ij_sz > (uint64_t)UINT32_MAX) return 0;
        const uint64_t n_cells64 = ij_sz * (uint64_t)uk;
        if (n_cells64 == 0ULL || n_cells64 > (uint64_t)UINT32_MAX) return 0;
        const size_t n_cells = (size_t)n_cells64;
        const uint32_t ntx = (ui + 3u) / 4u;
        const uint32_t nty = (uj + 3u) / 4u;
        const uint32_t ntz = (uk + 3u) / 4u;

        const uint64_t jk_sz = (uint64_t)uj * (uint64_t)uk;
        const uint64_t ik_sz = (uint64_t)ui * (uint64_t)uk;

        FvdomParamsHost P;
        memset(&P, 0, sizeof(P));
        P.ibar = ui;
        P.jbar = uj;
        P.kbar = uk;
        P.na_total = (uint32_t)na_total;
        P.rad_diff_scheme = (uint32_t)rad_diff_scheme;
        P.n_ew = (uint32_t)n_exp_weight;
        P.n_cells = (uint32_t)n_cells;
        P.has_special = 0u;
        P.has_interp = (uint32_t)(has_interp ? 1u : 0u);
        P.il_ambient_f = (float)il_ambient;
        P.f_exp_weight_max_f = (float)f_exp_weight_max;
        P.rdtau_exp_weight_f = (float)rdtau_exp_weight;
        P.two_eps_f = (float)two_eps;
        P.il_ambient_df = double_to_df64(il_ambient);
        P.f_exp_weight_max_df = double_to_df64(f_exp_weight_max);
        P.rdtau_exp_weight_df = double_to_df64(rdtau_exp_weight);
        P.two_eps_df = double_to_df64(two_eps);

        uint32_t n_simd_max = 1u;
        uint32_t max_oct_cnt = 0u;
        uint64_t xf_acc = 0u, yf_acc = 0u, zf_acc = 0u;
        for (int o = 0; o < 8; ++o) {
            if (oct_cnt[o] < 0 || oct_off[o] < 0) return 0;
            const uint32_t cnt = (uint32_t)oct_cnt[o];
            const uint32_t off = (uint32_t)oct_off[o];
            if ((uint64_t)off + (uint64_t)cnt > (uint64_t)na_total) return 0;
            P.oct_off[o] = off;
            P.oct_cnt[o] = cnt;
            P.xf_off[o] = xf_acc;
            P.yf_off[o] = yf_acc;
            P.zf_off[o] = zf_acc;
            const uint64_t x_add = (uint64_t)cnt * jk_sz;
            const uint64_t y_add = (uint64_t)cnt * ik_sz;
            const uint64_t z_add = (uint64_t)cnt * ij_sz;
            if (x_add > UINT64_MAX - xf_acc || y_add > UINT64_MAX - yf_acc || z_add > UINT64_MAX - zf_acc) return 0;
            xf_acc += x_add;
            yf_acc += y_add;
            zf_acc += z_add;
            if (cnt > max_oct_cnt) max_oct_cnt = cnt;
            const uint32_t nsg = (cnt + 31u) / 32u;
            if (nsg > n_simd_max) n_simd_max = nsg;
        }
        if (max_oct_cnt == 0u) return 0;
        P.n_simd_max = n_simd_max;

        const size_t n_uiid_sg = (size_t)(8u * n_simd_max);
        const uint64_t slot_cnt64 = (uint64_t)(n_slot > 0 ? n_slot : 1);
        const uint64_t na64 = (uint64_t)na_total;
        if (slot_cnt64 > UINT64_MAX / na64) return 0;
        const uint64_t cap_elems64 = slot_cnt64 * na64;
        if (cap_elems64 > (uint64_t)SIZE_MAX / (uint64_t)elem_sz) return 0;
        if ((uint64_t)n_uiid_sg > UINT64_MAX / n_cells64) return 0;
        const uint64_t uiid_sg_elems64 = (uint64_t)n_uiid_sg * n_cells64;
        if (uiid_sg_elems64 > (uint64_t)SIZE_MAX / (uint64_t)elem_sz) return 0;
        if (xf_acc > (uint64_t)SIZE_MAX / (uint64_t)elem_sz ||
            yf_acc > (uint64_t)SIZE_MAX / (uint64_t)elem_sz ||
            zf_acc > (uint64_t)SIZE_MAX / (uint64_t)elem_sz) return 0;
        const uint64_t max_elems = UINT64_MAX / (uint64_t)elem_sz;
        uint64_t tot_elems = xf_acc;
        if (yf_acc > max_elems - tot_elems) return 0; tot_elems += yf_acc;
        if (zf_acc > max_elems - tot_elems) return 0; tot_elems += zf_acc;
        if (uiid_sg_elems64 > max_elems - tot_elems) return 0; tot_elems += uiid_sg_elems64;
        if (3ULL * n_cells64 > max_elems - tot_elems) return 0; tot_elems += 3ULL * n_cells64;
        if (cap_elems64 > max_elems - tot_elems) return 0; tot_elems += cap_elems64;
        const uint64_t est_bytes = tot_elems * (uint64_t)elem_sz;
        if (g_mem_budget_bytes > 0 && est_bytes > (uint64_t)g_mem_budget_bytes) return 0;

        FdsMeshStaticCache *mc = get_mesh_cache(mesh_id);
        if (!mc) return 0;

        if (mc.topoStamp != topo_stamp || mc.isDf64 != is_df64 ||
            mc.ibar != ui || mc.jbar != uj || mc.kbar != uk) {
            const uint32_t n_diag = ntx + nty + ntz - 2u;
            const uint32_t total_tiles = ntx * nty * ntz;
            uint32_t *offs = (uint32_t *)calloc((size_t)n_diag, sizeof(uint32_t));
            uint32_t *cnts = (uint32_t *)calloc((size_t)n_diag, sizeof(uint32_t));
            uint32_t *curs = (uint32_t *)calloc((size_t)n_diag, sizeof(uint32_t));
            if (!offs || !cnts || !curs) {
                free(offs); free(cnts); free(curs);
                return 0;
            }
            for (uint32_t tz = 0; tz < ntz; ++tz)
                for (uint32_t ty = 0; ty < nty; ++ty)
                    for (uint32_t tx = 0; tx < ntx; ++tx)
                        cnts[tx + ty + tz]++;

            uint32_t acc = 0u;
            for (uint32_t d = 0; d < n_diag; ++d) {
                offs[d] = acc;
                curs[d] = acc;
                acc += cnts[d];
            }
            if (!ensure_buffer(mc.tileCoords, (size_t)total_tiles * sizeof(FdsUInt4))) {
                free(offs); free(cnts); free(curs);
                return 0;
            }
            FdsUInt4 *tc = (FdsUInt4 *)mc.tileCoords.buf.contents;
            for (uint32_t tz = 0; tz < ntz; ++tz) {
                for (uint32_t ty = 0; ty < nty; ++ty) {
                    for (uint32_t tx = 0; tx < ntx; ++tx) {
                        const uint32_t d = tx + ty + tz;
                        const uint32_t pos = curs[d]++;
                        tc[pos].x = tx;
                        tc[pos].y = ty;
                        tc[pos].z = tz;
                        tc[pos].w = 0u;
                    }
                }
            }
            free(curs);
            free(mc.diagOffset);
            free(mc.diagCount);
            mc.diagOffset = offs;
            mc.diagCount = cnts;
            mc.nDiag = n_diag;

            const size_t grid_cnt = 2u * ((size_t)ui + (size_t)uj + (size_t)uk);
            if (!ensure_buffer(mc.gridM, grid_cnt * elem_sz)) return 0;
            if (is_df64) {
                simd_float2 *gm = (simd_float2 *)mc.gridM.buf.contents;
                size_t p_off = 0u;
                convert_d2df64(dx, gm + p_off, (size_t)ui); p_off += (size_t)ui;
                convert_d2df64(rdx, gm + p_off, (size_t)ui); p_off += (size_t)ui;
                convert_d2df64(dy, gm + p_off, (size_t)uj); p_off += (size_t)uj;
                convert_d2df64(rdy, gm + p_off, (size_t)uj); p_off += (size_t)uj;
                convert_d2df64(dz, gm + p_off, (size_t)uk); p_off += (size_t)uk;
                convert_d2df64(rdz, gm + p_off, (size_t)uk);
            } else {
                float *gm = (float *)mc.gridM.buf.contents;
                size_t p_off = 0u;
                convert_d2f(dx, gm + p_off, (size_t)ui); p_off += (size_t)ui;
                convert_d2f(rdx, gm + p_off, (size_t)ui); p_off += (size_t)ui;
                convert_d2f(dy, gm + p_off, (size_t)uj); p_off += (size_t)uj;
                convert_d2f(rdy, gm + p_off, (size_t)uj); p_off += (size_t)uj;
                convert_d2f(dz, gm + p_off, (size_t)uk); p_off += (size_t)uk;
                convert_d2f(rdz, gm + p_off, (size_t)uk);
            }

            const size_t spec_sz = (size_t)(n_special > 0 ? n_special : 1) * 6u * sizeof(int32_t);
            const size_t cap_sz = (size_t)(n_cap > 0 ? n_cap : 1);
            if (!ensure_buffer(mc.cellSpec, n_cells * sizeof(int32_t)) ||
                !ensure_buffer(mc.specWalls, spec_sz) ||
                !ensure_buffer(mc.cellCap, n_cells * sizeof(uint32_t)) ||
                !ensure_buffer(mc.capSlot, cap_sz * sizeof(uint32_t)) ||
                !ensure_buffer(mc.capKind, cap_sz * sizeof(uint8_t))) return 0;

            memcpy(mc.cellSpec.buf.contents, cell_spec, n_cells * sizeof(int32_t));
            uint32_t any_spec = (n_special > 0) ? 1u : 0u;
            if (!any_spec) {
                for (size_t i = 0; i < n_cells; ++i) {
                    if (cell_spec[i] != 0) { any_spec = 1u; break; }
                }
            }
            mc.hasSpecial = any_spec;
            if (n_special > 0) memcpy(mc.specWalls.buf.contents, spec_walls, (size_t)n_special * 6u * sizeof(int32_t));
            memcpy(mc.cellCap.buf.contents, cell_cap, n_cells * sizeof(uint32_t));
            if (n_cap > 0) {
                memcpy(mc.capSlot.buf.contents, cap_slot, (size_t)n_cap * sizeof(uint32_t));
                memcpy(mc.capKind.buf.contents, cap_kind, (size_t)n_cap * sizeof(uint8_t));
            }
            uint32_t has_int_cap = 0u;
            if (n_cap > 0) {
                for (uint32_t iz = 0u; iz < uk && !has_int_cap; ++iz) {
                    for (uint32_t iy = 0u; iy < uj && !has_int_cap; ++iy) {
                        const size_t row_base = (size_t)ui * ((size_t)iy + (size_t)uj * (size_t)iz);
                        for (uint32_t ix = 0u; ix < ui; ++ix) {
                            const uint32_t cm = cell_cap[row_base + (size_t)ix];
                            if (cm == 0u) continue;
                            const uint32_t cnt = cm >> 24;
                            const uint32_t start = cm & 0xFFFFFFu;
                            for (uint32_t k = 0u; k < cnt; ++k) {
                                const uint8_t kd_raw = cap_kind[start + k];
                                if ((kd_raw & 4u) == 0u) { has_int_cap = 1u; break; }
                                const uint32_t axis = (uint32_t)((kd_raw >> 3) & 3u);
                                const uint32_t want = (uint32_t)((kd_raw >> 5) & 1u);
                                int on_ext_face = 0;
                                if (axis == 0u) on_ext_face = want ? (ix == 0u) : (ix == ui - 1u);
                                else if (axis == 1u) on_ext_face = want ? (iy == 0u) : (iy == uj - 1u);
                                else if (axis == 2u) on_ext_face = want ? (iz == 0u) : (iz == uk - 1u);
                                if (!on_ext_face) { has_int_cap = 1u; break; }
                            }
                            if (has_int_cap) break;
                        }
                    }
                }
            }
            mc.hasInteriorCap = has_int_cap;
            mc.ibar = ui; mc.jbar = uj; mc.kbar = uk;
            mc.ntx = ntx; mc.nty = nty; mc.ntz = ntz;
            mc.topoStamp = topo_stamp;
            mc.isDf64 = is_df64;
        }
        P.has_special = (has_special || mc.hasSpecial) ? 1u : 0u;
        P.has_interior_cap = mc.hasInteriorCap;

        if (g_exp_cached_n != n_exp_weight || g_exp_cached_df64 != is_df64) {
            const size_t exp_cnt = (size_t)n_exp_weight + 1u;
            if (!ensure_buffer(g_exp_ab, 2u * exp_cnt * elem_sz)) return 0;
            if (is_df64) {
                simd_float2 *ew = (simd_float2 *)g_exp_ab.buf.contents;
                convert_d2df64(exp_a, ew, exp_cnt);
                convert_d2df64(exp_b, ew + exp_cnt, exp_cnt);
            } else {
                float *ew = (float *)g_exp_ab.buf.contents;
                convert_d2f(exp_a, ew, exp_cnt);
                convert_d2f(exp_b, ew + exp_cnt, exp_cnt);
            }
            g_exp_cached_n = n_exp_weight;
            g_exp_cached_df64 = is_df64;
        }

        // Ensure valid backing buffers for all dynamic and transient slots
        for (int i = 0; i < FDS_DYN_COUNT; ++i) {
            if (g_dyn[i].buf == nil && !ensure_buffer(g_dyn[i], 64u)) return 0;
        }
        if (!ensure_buffer(g_il_xf, (size_t)xf_acc * elem_sz) ||
            !ensure_buffer(g_il_yf, (size_t)yf_acc * elem_sz) ||
            !ensure_buffer(g_il_zf, (size_t)zf_acc * elem_sz) ||
            !ensure_buffer(g_uiid_sg, n_uiid_sg * n_cells * elem_sz) ||
            !ensure_buffer(g_dyn[FDS_DYN_UIID_OUT], n_cells * elem_sz) ||
            !ensure_buffer(g_dyn[FDS_DYN_CAP_OUT], (size_t)cap_elems64 * elem_sz)) {
            return 0;
        }

        id<MTLCommandBuffer> cmdBuf = [g_queue commandBuffer];
        if (cmdBuf == nil) return 0;
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        if (enc == nil) return 0;

        id<MTLComputePipelineState> pso_init   = is_df64 ? g_pso_init_df64   : g_pso_init_fp32;
        id<MTLComputePipelineState> pso_sweep  = is_df64 ? g_pso_sweep_df64  : g_pso_sweep_fp32;
        id<MTLComputePipelineState> pso_reduce = is_df64 ? g_pso_reduce_df64 : g_pso_reduce_fp32;

        // 1. Initialize 2D upwind boundary fronts across all 8 octants in one dispatch
        uint64_t max2d = jk_sz;
        if (ik_sz > max2d) max2d = ik_sz;
        if (ij_sz > max2d) max2d = ij_sz;

        [enc setComputePipelineState:pso_init];
        [enc setBytes:&P length:sizeof(P) atIndex:0];
        [enc setBuffer:g_dyn[FDS_DYN_ANGLES].buf offset:0 atIndex:1];
        [enc setBuffer:g_dyn[FDS_DYN_XF_BVAL].buf offset:0 atIndex:2];
        [enc setBuffer:g_dyn[FDS_DYN_YF_BVAL].buf offset:0 atIndex:3];
        [enc setBuffer:g_dyn[FDS_DYN_ZF_BVAL].buf offset:0 atIndex:4];
        [enc setBuffer:g_dyn[FDS_DYN_XF_INTERP].buf offset:0 atIndex:5];
        [enc setBuffer:g_dyn[FDS_DYN_YF_INTERP].buf offset:0 atIndex:6];
        [enc setBuffer:g_dyn[FDS_DYN_ZF_INTERP].buf offset:0 atIndex:7];
        [enc setBuffer:g_dyn[FDS_DYN_INTERP_BVAL].buf offset:0 atIndex:8];
        [enc setBuffer:g_il_xf.buf offset:0 atIndex:9];
        [enc setBuffer:g_il_yf.buf offset:0 atIndex:10];
        [enc setBuffer:g_il_zf.buf offset:0 atIndex:11];

        MTLSize initGrid = MTLSizeMake((NSUInteger)max_oct_cnt, (NSUInteger)max2d, 8u);
        MTLSize initTG = MTLSizeMake((NSUInteger)(max_oct_cnt < 32u ? max_oct_cnt : 32u), 1u, 1u);
        [enc dispatchThreads:initGrid threadsPerThreadgroup:initTG];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. Wavefront 4x4x4 diagonal sweep across all 8 octants concurrently in one encoder
        [enc setComputePipelineState:pso_sweep];
        [enc setBytes:&P length:sizeof(P) atIndex:0];
        [enc setBuffer:mc.tileCoords.buf offset:0 atIndex:1];
        [enc setBuffer:g_dyn[FDS_DYN_ANGLES].buf offset:0 atIndex:2];
        [enc setBuffer:mc.gridM.buf offset:0 atIndex:3];
        [enc setBuffer:g_exp_ab.buf offset:0 atIndex:4];
        [enc setBuffer:g_dyn[FDS_DYN_EXTCOE].buf offset:0 atIndex:5];
        [enc setBuffer:g_dyn[FDS_DYN_SRC].buf offset:0 atIndex:6];
        [enc setBuffer:mc.cellSpec.buf offset:0 atIndex:7];
        [enc setBuffer:mc.specWalls.buf offset:0 atIndex:8];
        [enc setBuffer:g_dyn[FDS_DYN_WALL_BVAL].buf offset:0 atIndex:9];
        [enc setBuffer:mc.cellCap.buf offset:0 atIndex:10];
        [enc setBuffer:mc.capSlot.buf offset:0 atIndex:11];
        [enc setBuffer:mc.capKind.buf offset:0 atIndex:12];
        [enc setBuffer:g_il_xf.buf offset:0 atIndex:13];
        [enc setBuffer:g_il_yf.buf offset:0 atIndex:14];
        [enc setBuffer:g_il_zf.buf offset:0 atIndex:15];
        [enc setBuffer:g_uiid_sg.buf offset:0 atIndex:16];
        [enc setBuffer:g_dyn[FDS_DYN_CAP_OUT].buf offset:0 atIndex:17];

        MTLSize sweepTG = MTLSizeMake(32u, 1u, 1u);
        for (uint32_t d = 0; d < mc.nDiag; ++d) {
            FdsUInt2 dinfo = { mc.diagOffset[d], mc.diagCount[d] };
            if (dinfo.y == 0u) continue;
            [enc setBytes:&dinfo length:sizeof(dinfo) atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)dinfo.y, (NSUInteger)n_simd_max, 8u)
                threadsPerThreadgroup:sweepTG];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // 3. Reduce SIMD-group partial sums into uiid_out
        [enc setComputePipelineState:pso_reduce];
        [enc setBytes:&P length:sizeof(P) atIndex:0];
        [enc setBuffer:g_uiid_sg.buf offset:0 atIndex:1];
        [enc setBuffer:g_dyn[FDS_DYN_UIID_OUT].buf offset:0 atIndex:2];
        NSUInteger redTGW = [pso_reduce threadExecutionWidth];
        if (redTGW == 0u || redTGW > 256u) redTGW = 64u;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_cells, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(redTGW, 1u, 1u)];

        [enc endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.status == MTLCommandBufferStatusError) return 0;

        g_last_is_df64 = is_df64;
        return 1;
    }
}

int fds_metal_fvdom_sweep(
    int mesh_id,
    int ibar, int jbar, int kbar,
    int na_total, int rad_diff_scheme, int n_exp_weight,
    int use_fp32, int64_t topo_stamp,
    int has_special, int has_interp,
    int n_special, int n_cap, int n_slot,
    double rdtau_exp_weight, double f_exp_weight_max, double il_ambient, double two_eps,
    const double *dx, const double *dy, const double *dz,
    const double *rdx, const double *rdy, const double *rdz,
    const double *exp_a, const double *exp_b,
    const int *cell_spec, const int *spec_walls,
    const uint32_t *cell_cap, const uint32_t *cap_slot, const uint8_t *cap_kind,
    const int *oct_off, const int *oct_cnt)
{
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    int rc = fds_metal_fvdom_sweep_impl(
        mesh_id, ibar, jbar, kbar, na_total, rad_diff_scheme, n_exp_weight,
        use_fp32, topo_stamp, has_special, has_interp, n_special, n_cap, n_slot,
        rdtau_exp_weight, f_exp_weight_max, il_ambient, two_eps,
        dx, dy, dz, rdx, rdy, rdz, exp_a, exp_b,
        cell_spec, spec_walls, cell_cap, cap_slot, cap_kind,
        oct_off, oct_cnt);
    fesetenv(&saved_fenv);
    return rc;
}

// =========================================================================
// Single-Command-Buffer Metal CSR Chebyshev Polynomial Preconditioner (FP32)
// =========================================================================
typedef struct {
    uint32_t n;
    uint32_t _pad;
    float c0;
    float c1;
} FdsPolyChebParams;

typedef struct {
    int slot_id;
    int n;
    int nnz;
    id<MTLBuffer> buf_rp;
    id<MTLBuffer> buf_ci;
    id<MTLBuffer> buf_val;
    id<MTLBuffer> buf_dsqrt;
    id<MTLBuffer> buf_r;
    id<MTLBuffer> buf_t0;
    id<MTLBuffer> buf_t1;
    id<MTLBuffer> buf_t2;
    id<MTLBuffer> buf_z;
} FdsPolySlot;

#define FDS_POLY_MAX_SLOTS 64
static FdsPolySlot g_poly_slots[FDS_POLY_MAX_SLOTS];
static int g_poly_init_done = 0;
static id<MTLDevice> g_poly_dev = nil;
static id<MTLCommandQueue> g_poly_queue = nil;
static id<MTLComputePipelineState> g_poly_pso_scale = nil;
static id<MTLComputePipelineState> g_poly_pso_step1 = nil;
static id<MTLComputePipelineState> g_poly_pso_stepk = nil;
static id<MTLComputePipelineState> g_poly_pso_finish = nil;

static NSString *const kFdsPolyChebMSL = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct PolyChebParams { uint n; uint _pad; float c0; float c1; };\n"
"kernel void fds_poly_cheb_scale(constant PolyChebParams& p [[buffer(0)]],\n"
"    device const float* dsqrt [[buffer(1)]], device const float* r_in [[buffer(2)]],\n"
"    device float* t0 [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (i >= p.n) return; t0[i] = dsqrt[i] * r_in[i]; }\n"
"kernel void fds_poly_cheb_step1(constant PolyChebParams& p [[buffer(0)]],\n"
"    device const int* rp [[buffer(1)]], device const int* ci [[buffer(2)]],\n"
"    device const float* val [[buffer(3)]], device const float* dsqrt [[buffer(4)]],\n"
"    device const float* t0 [[buffer(5)]], device float* t1 [[buffer(6)]],\n"
"    device float* z_acc [[buffer(7)]], uint i [[thread_position_in_grid]]) {\n"
"    if (i >= p.n) return; int s = rp[i], e = rp[i+1]; float ax = 0.0f;\n"
"    for (int k = s; k < e; ++k) { int j = ci[k]; ax += val[k] * (dsqrt[j] * t0[j]); }\n"
"    float v0 = t0[i]; float v1 = v0 - dsqrt[i] * ax; t1[i] = v1;\n"
"    z_acc[i] = p.c0 * v0 + p.c1 * v1; }\n"
"kernel void fds_poly_cheb_stepk(constant PolyChebParams& p [[buffer(0)]],\n"
"    device const int* rp [[buffer(1)]], device const int* ci [[buffer(2)]],\n"
"    device const float* val [[buffer(3)]], device const float* dsqrt [[buffer(4)]],\n"
"    device const float* tp [[buffer(5)]], device const float* tc [[buffer(6)]],\n"
"    device float* tn [[buffer(7)]], device float* z_acc [[buffer(8)]],\n"
"    uint i [[thread_position_in_grid]]) {\n"
"    if (i >= p.n) return; int s = rp[i], e = rp[i+1]; float ax = 0.0f;\n"
"    for (int k = s; k < e; ++k) { int j = ci[k]; ax += val[k] * (dsqrt[j] * tc[j]); }\n"
"    float res = 2.0f * (tc[i] - dsqrt[i] * ax) - tp[i]; tn[i] = res;\n"
"    z_acc[i] += p.c0 * res; }\n"
"kernel void fds_poly_cheb_finish(constant PolyChebParams& p [[buffer(0)]],\n"
"    device const float* dsqrt [[buffer(1)]], device float* z_acc [[buffer(2)]],\n"
"    uint i [[thread_position_in_grid]]) {\n"
"    if (i >= p.n) return; z_acc[i] *= dsqrt[i]; }\n";

static int fds_poly_ensure_metal(void) {
    if (g_poly_init_done) return (g_poly_pso_scale && g_poly_pso_step1 && g_poly_pso_stepk && g_poly_pso_finish) ? 1 : 0;
    g_poly_init_done = 1;
    memset(g_poly_slots, 0, sizeof(g_poly_slots));
    for (int i = 0; i < FDS_POLY_MAX_SLOTS; ++i) g_poly_slots[i].slot_id = -1;

    @autoreleasepool {
        g_poly_dev = (g_device != nil) ? g_device : MTLCreateSystemDefaultDevice();
        if (!g_poly_dev || ![g_poly_dev hasUnifiedMemory]) return 0;
        g_poly_queue = (g_queue != nil) ? g_queue : [g_poly_dev newCommandQueue];
        if (!g_poly_queue) return 0;

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [g_poly_dev newLibraryWithSource:kFdsPolyChebMSL options:opts error:&err];
        if (!lib) return 0;

        id<MTLFunction> fn_scale  = [lib newFunctionWithName:@"fds_poly_cheb_scale"];
        id<MTLFunction> fn_step1  = [lib newFunctionWithName:@"fds_poly_cheb_step1"];
        id<MTLFunction> fn_stepk  = [lib newFunctionWithName:@"fds_poly_cheb_stepk"];
        id<MTLFunction> fn_finish = [lib newFunctionWithName:@"fds_poly_cheb_finish"];
        if (!fn_scale || !fn_step1 || !fn_stepk || !fn_finish) return 0;

        g_poly_pso_scale  = [g_poly_dev newComputePipelineStateWithFunction:fn_scale  error:&err];
        g_poly_pso_step1  = [g_poly_dev newComputePipelineStateWithFunction:fn_step1  error:&err];
        g_poly_pso_stepk  = [g_poly_dev newComputePipelineStateWithFunction:fn_stepk  error:&err];
        g_poly_pso_finish = [g_poly_dev newComputePipelineStateWithFunction:fn_finish error:&err];
        return (g_poly_pso_scale && g_poly_pso_step1 && g_poly_pso_stepk && g_poly_pso_finish) ? 1 : 0;
    }
}

static FdsPolySlot *fds_poly_find_slot(int slot_id, int create) {
    int free_idx = -1;
    for (int i = 0; i < FDS_POLY_MAX_SLOTS; ++i) {
        if (g_poly_slots[i].slot_id == slot_id) return &g_poly_slots[i];
        if (free_idx < 0 && g_poly_slots[i].slot_id < 0) free_idx = i;
    }
    if (create && free_idx >= 0) {
        g_poly_slots[free_idx].slot_id = slot_id;
        return &g_poly_slots[free_idx];
    }
    return NULL;
}

static void fds_poly_clear_slot(FdsPolySlot *s) {
    if (!s) return;
    s->buf_rp = nil; s->buf_ci = nil; s->buf_val = nil; s->buf_dsqrt = nil;
    s->buf_r = nil; s->buf_t0 = nil; s->buf_t1 = nil; s->buf_t2 = nil; s->buf_z = nil;
    s->n = 0; s->nnz = 0; s->slot_id = -1;
}

void fds_gpu_metal_poly_free_c(int slot_id) {
    if (!g_poly_init_done) return;
    @autoreleasepool {
        fds_poly_clear_slot(fds_poly_find_slot(slot_id, 0));
    }
}

int fds_gpu_metal_poly_setup_c(
    int slot_id, int n, int nnz,
    const int *rp1, const int *ci1, const double *val64, double omega_l1)
{
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    int ok = 0;
    @autoreleasepool {
        do {
            if (slot_id < 0 || n <= 0 || nnz <= 0 || !rp1 || !ci1 || !val64 || !isfinite(omega_l1)) break;
            if (omega_l1 < 0.0) omega_l1 = 0.0;
            if (omega_l1 > 2.0) omega_l1 = 2.0;
            if (!fds_poly_ensure_metal()) break;
            FdsPolySlot *s = fds_poly_find_slot(slot_id, 1);
            if (!s) break;
            fds_poly_clear_slot(s);
            s->slot_id = slot_id;
            s->n = n;
            s->nnz = nnz;

            MTLResourceOptions opt = MTLResourceStorageModeShared;
            s->buf_rp    = [g_poly_dev newBufferWithLength:((size_t)n + 1u) * sizeof(int)  options:opt];
            s->buf_ci    = [g_poly_dev newBufferWithLength:(size_t)nnz     * sizeof(int)   options:opt];
            s->buf_val   = [g_poly_dev newBufferWithLength:(size_t)nnz     * sizeof(float) options:opt];
            s->buf_dsqrt = [g_poly_dev newBufferWithLength:(size_t)n       * sizeof(float) options:opt];
            s->buf_r     = [g_poly_dev newBufferWithLength:(size_t)n       * sizeof(float) options:opt];
            s->buf_t0    = [g_poly_dev newBufferWithLength:(size_t)n       * sizeof(float) options:opt];
            s->buf_t1    = [g_poly_dev newBufferWithLength:(size_t)n       * sizeof(float) options:opt];
            s->buf_t2    = [g_poly_dev newBufferWithLength:(size_t)n       * sizeof(float) options:opt];
            s->buf_z     = [g_poly_dev newBufferWithLength:(size_t)n       * sizeof(float) options:opt];
            if (!s->buf_rp || !s->buf_ci || !s->buf_val || !s->buf_dsqrt ||
                !s->buf_r || !s->buf_t0 || !s->buf_t1 || !s->buf_t2 || !s->buf_z) {
                fds_poly_clear_slot(s);
                break;
            }

            int *rp0 = (int *)[s->buf_rp contents];
            int *ci0 = (int *)[s->buf_ci contents];
            float *vf = (float *)[s->buf_val contents];
            float *ds = (float *)[s->buf_dsqrt contents];

            for (int i = 0; i <= n; ++i) rp0[i] = rp1[i] - 1;
            int valid = 1;
            for (int i = 0; i < n && valid; ++i) {
                double a_ii = 0.0, off_abs = 0.0;
                int rs = rp0[i], re = rp0[i + 1];
                if (rs < 0 || re < rs || re > nnz) { valid = 0; break; }
                for (int k = rs; k < re; ++k) {
                    int j = ci1[k] - 1;
                    if (j < 0 || j >= n) { valid = 0; break; }
                    ci0[k] = j;
                    double v = val64[k];
                    if (!isfinite(v)) { valid = 0; break; }
                    vf[k] = (float)v;
                    if (j == i) a_ii += v;
                    else off_abs += fabs(v);
                }
                double d1 = a_ii + omega_l1 * off_abs;
                double d2 = 0.5 * (a_ii + off_abs);
                double d_guard = (d1 > d2) ? d1 : d2;
                ds[i] = (isfinite(d_guard) && d_guard > 4.440892098500626e-15) ? (float)(1.0 / sqrt(d_guard)) : 1.0f;
            }
            if (!valid) {
                fds_poly_clear_slot(s);
                break;
            }
            ok = 1;
        } while (0);
    }
    fesetenv(&saved_fenv);
    return ok;
}

int fds_gpu_metal_poly_apply_c(
    int slot_id, int n, int m_deg,
    const double *coeffs, const double *r64, double *z64)
{
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    int ok = 0;
    @autoreleasepool {
        do {
            if (!g_poly_init_done || slot_id < 0 || n <= 0 || m_deg < 0 || !coeffs || !r64 || !z64) break;
            FdsPolySlot *s = fds_poly_find_slot(slot_id, 0);
            if (!s || s->n != n) break;
            int fin_ok = 1;
            for (int k = 0; k <= m_deg; ++k) {
                if (!isfinite(coeffs[k])) { fin_ok = 0; break; }
            }
            if (!fin_ok) break;

            double r_max = 0.0;
            for (int i = 0; i < n; ++i) {
                double rv = r64[i];
                if (!isfinite(rv)) { fin_ok = 0; break; }
                double av = fabs(rv);
                if (av > r_max) r_max = av;
            }
            if (!fin_ok || !isfinite(r_max)) break;
            if (r_max < 1.0e-30) {
                for (int i = 0; i < n; ++i) z64[i] = 0.0;
                ok = 1;
                break;
            }
            const double inv_r = 1.0 / r_max;
            float *rf = (float *)[s->buf_r contents];
            for (int i = 0; i < n; ++i) rf[i] = (float)(r64[i] * inv_r);

            if (m_deg == 0) {
                const float *ds = (const float *)[s->buf_dsqrt contents];
                const double c0 = coeffs[0];
                for (int i = 0; i < n; ++i) {
                    double d = (double)ds[i];
                    z64[i] = c0 * d * d * r64[i];
                }
                ok = 1;
                break;
            }

            id<MTLCommandBuffer> cmd = [g_poly_queue commandBuffer];
            if (!cmd) break;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) break;

            NSUInteger tgw = [g_poly_pso_stepk threadExecutionWidth];
            if (tgw == 0u || tgw > 256u) tgw = 64u;
            MTLSize grid = MTLSizeMake((NSUInteger)n, 1u, 1u);
            MTLSize tgs  = MTLSizeMake(tgw, 1u, 1u);

            FdsPolyChebParams p;
            p.n = (uint32_t)n; p._pad = 0u;
            p.c0 = (float)coeffs[0]; p.c1 = (float)coeffs[1];

            [enc setComputePipelineState:g_poly_pso_scale];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc setBuffer:s->buf_dsqrt offset:0 atIndex:1];
            [enc setBuffer:s->buf_r     offset:0 atIndex:2];
            [enc setBuffer:s->buf_t0    offset:0 atIndex:3];
            [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:g_poly_pso_step1];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc setBuffer:s->buf_rp    offset:0 atIndex:1];
            [enc setBuffer:s->buf_ci    offset:0 atIndex:2];
            [enc setBuffer:s->buf_val   offset:0 atIndex:3];
            [enc setBuffer:s->buf_dsqrt offset:0 atIndex:4];
            [enc setBuffer:s->buf_t0    offset:0 atIndex:5];
            [enc setBuffer:s->buf_t1    offset:0 atIndex:6];
            [enc setBuffer:s->buf_z     offset:0 atIndex:7];
            [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            id<MTLBuffer> b_prev = s->buf_t0;
            id<MTLBuffer> b_curr = s->buf_t1;
            id<MTLBuffer> b_next = s->buf_t2;
            for (int k = 2; k <= m_deg; ++k) {
                p.c0 = (float)coeffs[k]; p.c1 = 0.0f;
                [enc setComputePipelineState:g_poly_pso_stepk];
                [enc setBytes:&p length:sizeof(p) atIndex:0];
                [enc setBuffer:s->buf_rp    offset:0 atIndex:1];
                [enc setBuffer:s->buf_ci    offset:0 atIndex:2];
                [enc setBuffer:s->buf_val   offset:0 atIndex:3];
                [enc setBuffer:s->buf_dsqrt offset:0 atIndex:4];
                [enc setBuffer:b_prev       offset:0 atIndex:5];
                [enc setBuffer:b_curr       offset:0 atIndex:6];
                [enc setBuffer:b_next       offset:0 atIndex:7];
                [enc setBuffer:s->buf_z     offset:0 atIndex:8];
                [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                id<MTLBuffer> tmp = b_prev; b_prev = b_curr; b_curr = b_next; b_next = tmp;
            }

            [enc setComputePipelineState:g_poly_pso_finish];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc setBuffer:s->buf_dsqrt offset:0 atIndex:1];
            [enc setBuffer:s->buf_z     offset:0 atIndex:2];
            [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] == MTLCommandBufferStatusError) break;

            const float *zf = (const float *)[s->buf_z contents];
            int out_ok = 1;
            for (int i = 0; i < n; ++i) {
                float zfv = zf[i];
                double zv = (double)zfv * r_max;
                if (!isfinite(zfv) || !isfinite(zv)) { out_ok = 0; break; }
                z64[i] = zv;
            }
            if (!out_ok) break;
            ok = 1;
        } while (0);
    }
    fesetenv(&saved_fenv);
    return ok;
}
