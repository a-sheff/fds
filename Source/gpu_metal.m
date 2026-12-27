#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach-o/dyld.h>
#include <fenv.h>
#include <libgen.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    FDS_BUF_TILES = 0,
    FDS_BUF_ANGLES,
    FDS_BUF_EXTCOE,
    FDS_BUF_SRC,
    FDS_BUF_GRID,
    FDS_BUF_SOLID,
    FDS_BUF_WALL,
    FDS_BUF_WEMIT,
    FDS_BUF_EW,
    FDS_BUF_XF,
    FDS_BUF_YF,
    FDS_BUF_ZF,
    FDS_BUF_UIID_SG,
    FDS_BUF_UIID_OUT,
    FDS_BUF_WCAP,
    FDS_BUF_COUNT
};

typedef struct {
    uint32_t ibar;
    uint32_t jbar;
    uint32_t kbar;
    uint32_t na;
    uint32_t n_ext_wall;
    uint32_t n_wall_tot;
    uint32_t rad_diff_scheme;
    uint32_t n_ew;
    uint32_t n_simd_max;
    uint32_t has_internal_walls;
    uint32_t tile_diag;
    uint32_t ntx;
    uint32_t nty;
    uint32_t ntz;
    float il_ghost_hi;
    float il_ghost_lo;
    float f_exp_weight_max;
    float rdtau_exp_weight;
    float two_eps;
    uint32_t n_uiid_sg;
    uint32_t oct_off[8];
    uint32_t oct_cnt[8];
    uint64_t xf_off[8];
    uint64_t yf_off[8];
    uint64_t zf_off[8];
} FvdomParamsHost;

_Static_assert(sizeof(FvdomParamsHost) == 336, "FvdomParamsHost size mismatch with Metal struct");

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

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_library = nil;
static id<MTLComputePipelineState> g_pso_init_fp32 = nil;
static id<MTLComputePipelineState> g_pso_init_df64 = nil;
static id<MTLComputePipelineState> g_pso_sweep_fp32 = nil;
static id<MTLComputePipelineState> g_pso_sweep_df64 = nil;
static id<MTLComputePipelineState> g_pso_red_fp32 = nil;
static id<MTLComputePipelineState> g_pso_red_df64 = nil;

static id<MTLBuffer> g_buffers[FDS_BUF_COUNT];
static size_t g_buf_sizes[FDS_BUF_COUNT];
static uint64_t g_total_pool_bytes = 0;
static uint64_t g_max_rank_bytes = 0;
static int g_initialized = 0;
static int g_ready = 0;

// Cached wavefront tile schedule for (ibar, jbar, kbar)
static uint32_t g_cached_ibar = 0;
static uint32_t g_cached_jbar = 0;
static uint32_t g_cached_kbar = 0;
static uint32_t g_cached_ntx = 0;
static uint32_t g_cached_nty = 0;
static uint32_t g_cached_ntz = 0;
static uint32_t g_cached_n_diags = 0;
static uint32_t *g_diag_offsets = NULL;
static uint32_t *g_diag_counts = NULL;

static const char *kFallbackMetalSource =
"#pragma clang fp reassociate(off)\n"
"#pragma clang fp contract(off)\n"
"\n"
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"// Double-float (df64) representation: (hi, lo) ~ 48 bits mantissa precision\n"
"typedef float2 df64;\n"
"\n"
"inline df64 quick_two_sum(float a, float b)\n"
"{\n"
"    float s = a + b;\n"
"    float e = b - (s - a);\n"
"    return df64(s, e);\n"
"}\n"
"\n"
"inline df64 two_sum(float a, float b)\n"
"{\n"
"    float s = a + b;\n"
"    float v = s - a;\n"
"    float e = (a - (s - v)) + (b - v);\n"
"    return df64(s, e);\n"
"}\n"
"\n"
"inline df64 two_prod(float a, float b)\n"
"{\n"
"    float p = a * b;\n"
"    float e = fma(a, b, -p);\n"
"    return df64(p, e);\n"
"}\n"
"\n"
"inline df64 df_add(df64 a, df64 b)\n"
"{\n"
"    df64 s = two_sum(a.x, b.x);\n"
"    df64 t = two_sum(a.y, b.y);\n"
"    s.y += t.x;\n"
"    s = quick_two_sum(s.x, s.y);\n"
"    s.y += t.y;\n"
"    return quick_two_sum(s.x, s.y);\n"
"}\n"
"\n"
"inline df64 df_sub(df64 a, df64 b)\n"
"{\n"
"    return df_add(a, df64(-b.x, -b.y));\n"
"}\n"
"\n"
"inline df64 df_mul(df64 a, df64 b)\n"
"{\n"
"    df64 p = two_prod(a.x, b.x);\n"
"    p.y += fma(a.x, b.y, a.y * b.x);\n"
"    return quick_two_sum(p.x, p.y);\n"
"}\n"
"\n"
"inline df64 df_div(df64 a, df64 b)\n"
"{\n"
"    float q1 = a.x / b.x;\n"
"    df64 r = df_sub(a, df_mul(b, df64(q1, 0.0f)));\n"
"    float q2 = r.x / b.x;\n"
"    r = df_sub(r, df_mul(b, df64(q2, 0.0f)));\n"
"    float q3 = r.x / b.x;\n"
"    df64 res = two_sum(q1, q2);\n"
"    return df_add(res, df64(q3, 0.0f));\n"
"}\n"
"\n"
"inline df64 df_max0(df64 a)\n"
"{\n"
"    return (a.x < 0.0f || (a.x == 0.0f && a.y < 0.0f)) ? df64(0.0f, 0.0f) : a;\n"
"}\n"
"\n"
"inline bool df_lt0(df64 a)\n"
"{\n"
"    return (a.x < 0.0f) || (a.x == 0.0f && a.y < 0.0f);\n"
"}\n"
"\n"
"struct FvdomParams\n"
"{\n"
"    uint ibar;\n"
"    uint jbar;\n"
"    uint kbar;\n"
"    uint na;\n"
"    uint n_ext_wall;\n"
"    uint n_wall_tot;\n"
"    uint rad_diff_scheme;\n"
"    uint n_ew;\n"
"    uint n_simd_max;\n"
"    uint has_internal_walls;\n"
"    uint tile_diag;\n"
"    uint ntx;\n"
"    uint nty;\n"
"    uint ntz;\n"
"    float il_ghost_hi;\n"
"    float il_ghost_lo;\n"
"    float f_exp_weight_max;\n"
"    float rdtau_exp_weight;\n"
"    float two_eps;\n"
"    uint n_uiid_sg;\n"
"    uint oct_off[8];\n"
"    uint oct_cnt[8];\n"
"    ulong xf_off[8];\n"
"    ulong yf_off[8];\n"
"    ulong zf_off[8];\n"
"};\n"
"\n"
"struct AngleDataFP32\n"
"{\n"
"    float adlx;\n"
"    float adly;\n"
"    float adlz;\n"
"    float rdlx;\n"
"    float rdly;\n"
"    float rdlz;\n"
"    float rsa;\n"
"    float src_fac;\n"
"    float w;\n"
"    uint orig_a;\n"
"    uint pad0;\n"
"    uint pad1;\n"
"};\n"
"\n"
"struct AngleDataDF64\n"
"{\n"
"    df64 adlx;\n"
"    df64 adly;\n"
"    df64 adlz;\n"
"    df64 rdlx;\n"
"    df64 rdly;\n"
"    df64 rdlz;\n"
"    df64 rsa;\n"
"    df64 src_fac;\n"
"    df64 w;\n"
"    uint orig_a;\n"
"    uint pad0;\n"
"};\n"
"\n"
"// Initialize upwind exterior faces (IL_XF, IL_YF, IL_ZF) for all 8 octants (FP32)\n"
"kernel void fvdom_init_faces_fp32(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const int* cell_wall [[buffer(1)]],\n"
"    device const float* wall_emit [[buffer(2)]],\n"
"    device float* il_xf [[buffer(3)]],\n"
"    device float* il_yf [[buffer(4)]],\n"
"    device float* il_zf [[buffer(5)]],\n"
"    uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    const uint a_loc = gid.x;\n"
"    const uint idx = gid.y;\n"
"    const uint oct = gid.z;\n"
"    if (oct >= 8u) return;\n"
"    const uint m_oct = p.oct_cnt[oct];\n"
"    if (a_loc >= m_oct) return;\n"
"\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u;\n"
"    const uint f_y_up = (sy > 0) ? 2u : 3u;\n"
"    const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"\n"
"    const uint jk = p.jbar * p.kbar;\n"
"    const uint ik = p.ibar * p.kbar;\n"
"    const uint ij = p.ibar * p.jbar;\n"
"\n"
"    if (idx < jk) {\n"
"        const uint uy = idx % p.jbar;\n"
"        const uint uz = idx / p.jbar;\n"
"        const uint ix = (sx > 0) ? 0u : (p.ibar - 1u);\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"        const int iw = cell_wall[6ul * (ulong)c + f_x_up];\n"
"        float val = p.il_ghost_hi;\n"
"        if (iw != 0) {\n"
"            const uint u_iw = uint(abs(iw));\n"
"            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];\n"
"        }\n"
"        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ik) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uz = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iy = (sy > 0) ? 0u : (p.jbar - 1u);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"        const int iw = cell_wall[6ul * (ulong)c + f_y_up];\n"
"        float val = p.il_ghost_hi;\n"
"        if (iw != 0) {\n"
"            const uint u_iw = uint(abs(iw));\n"
"            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];\n"
"        }\n"
"        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ij) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uy = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const uint iz = (sz > 0) ? 0u : (p.kbar - 1u);\n"
"        const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"        const int iw = cell_wall[6ul * (ulong)c + f_z_up];\n"
"        float val = p.il_ghost_hi;\n"
"        if (iw != 0) {\n"
"            const uint u_iw = uint(abs(iw));\n"
"            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];\n"
"        }\n"
"        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;\n"
"    }\n"
"}\n"
"\n"
"// Initialize upwind exterior faces for all 8 octants (DF64)\n"
"kernel void fvdom_init_faces_df64(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const int* cell_wall [[buffer(1)]],\n"
"    device const df64* wall_emit [[buffer(2)]],\n"
"    device df64* il_xf [[buffer(3)]],\n"
"    device df64* il_yf [[buffer(4)]],\n"
"    device df64* il_zf [[buffer(5)]],\n"
"    uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    const uint a_loc = gid.x;\n"
"    const uint idx = gid.y;\n"
"    const uint oct = gid.z;\n"
"    if (oct >= 8u) return;\n"
"    const uint m_oct = p.oct_cnt[oct];\n"
"    if (a_loc >= m_oct) return;\n"
"\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u;\n"
"    const uint f_y_up = (sy > 0) ? 2u : 3u;\n"
"    const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"\n"
"    const uint jk = p.jbar * p.kbar;\n"
"    const uint ik = p.ibar * p.kbar;\n"
"    const uint ij = p.ibar * p.jbar;\n"
"    const df64 il_ghost = df64(p.il_ghost_hi, p.il_ghost_lo);\n"
"\n"
"    if (idx < jk) {\n"
"        const uint uy = idx % p.jbar;\n"
"        const uint uz = idx / p.jbar;\n"
"        const uint ix = (sx > 0) ? 0u : (p.ibar - 1u);\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"        const int iw = cell_wall[6ul * (ulong)c + f_x_up];\n"
"        df64 val = il_ghost;\n"
"        if (iw != 0) {\n"
"            const uint u_iw = uint(abs(iw));\n"
"            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];\n"
"        }\n"
"        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ik) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uz = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iy = (sy > 0) ? 0u : (p.jbar - 1u);\n"
"        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"        const int iw = cell_wall[6ul * (ulong)c + f_y_up];\n"
"        df64 val = il_ghost;\n"
"        if (iw != 0) {\n"
"            const uint u_iw = uint(abs(iw));\n"
"            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];\n"
"        }\n"
"        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;\n"
"    }\n"
"\n"
"    if (idx < ij) {\n"
"        const uint ux = idx % p.ibar;\n"
"        const uint uy = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"        const uint iz = (sz > 0) ? 0u : (p.kbar - 1u);\n"
"        const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"        const int iw = cell_wall[6ul * (ulong)c + f_z_up];\n"
"        df64 val = il_ghost;\n"
"        if (iw != 0) {\n"
"            const uint u_iw = uint(abs(iw));\n"
"            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];\n"
"        }\n"
"        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;\n"
"    }\n"
"}\n"
"\n"
"// Blocked 4x4x4 tile wavefront FVDOM sweep kernel (FP32)\n"
"// Grid: (n_tiles_diag, n_simd_max, 8), Threadgroup: (32, 1, 1)\n"
"kernel void fvdom_sweep_fp32(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const uint4* all_tiles [[buffer(1)]],\n"
"    device const AngleDataFP32* angles [[buffer(2)]],\n"
"    device const float* extcoe [[buffer(3)]],\n"
"    device const float* rte_source [[buffer(4)]],\n"
"    device const float* grid_m [[buffer(5)]],       // DX, RDX, DY, RDY, DZ, RDZ\n"
"    device const uchar* cell_solid [[buffer(6)]],\n"
"    device const int* cell_wall [[buffer(7)]],\n"
"    device const float* wall_emit [[buffer(8)]],\n"
"    device const float* ew_ab [[buffer(9)]],        // EXP_WEIGHT_A(0:n_ew), EXP_WEIGHT_B(0:n_ew)\n"
"    device float* il_xf [[buffer(10)]],\n"
"    device float* il_yf [[buffer(11)]],\n"
"    device float* il_zf [[buffer(12)]],\n"
"    device float* uiid_sg [[buffer(13)]],           // (n_uiid_sg, ibar*jbar*kbar)\n"
"    device float* wall_il_cap [[buffer(14)]],       // (na, n_wall_tot)\n"
"    constant uint2& diag_info [[buffer(15)]],       // (offset, count)\n"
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
"        ang.adlx = 0.0f; ang.adly = 0.0f; ang.adlz = 0.0f;\n"
"        ang.rdlx = 0.0f; ang.rdly = 0.0f; ang.rdlz = 0.0f;\n"
"        ang.rsa = 1.0f; ang.src_fac = 0.0f; ang.w = 0.0f; ang.orig_a = 0u;\n"
"    }\n"
"\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u;\n"
"    const uint f_x_dn = (sx > 0) ? 1u : 0u;\n"
"    const uint f_y_up = (sy > 0) ? 2u : 3u;\n"
"    const uint f_y_dn = (sy > 0) ? 3u : 2u;\n"
"    const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"    const uint f_z_dn = (sz > 0) ? 5u : 4u;\n"
"\n"
"    const uint rdx_off = p.ibar;\n"
"    const uint dy_off  = 2u * p.ibar;\n"
"    const uint rdy_off = dy_off + p.jbar;\n"
"    const uint dz_off  = rdy_off + p.jbar;\n"
"    const uint rdz_off = dz_off + p.kbar;\n"
"\n"
"    const uint ew_b_off = p.n_ew + 1u;\n"
"    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)(p.ibar * p.jbar * p.kbar);\n"
"\n"
"    float yf_reg[4][4];\n"
"    float zf_reg[4][4];\n"
"    float xu_reg[4][4];\n"
"\n"
"    if (active) {\n"
"        const ulong xf_base = p.xf_off[oct];\n"
"        const ulong yf_base = p.yf_off[oct];\n"
"        const ulong zf_base = p.zf_off[oct];\n"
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
"        const float ayz_z = ang.adlz * rdz_k;\n"
"        const float cz_k  = dz_k * ang.rdlz;\n"
"\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"            const float dy_j  = grid_m[dy_off + iy];\n"
"            const float rdy_j = grid_m[rdy_off + iy];\n"
"            const float ayz_y = ang.adly * rdy_j;\n"
"            const float cy_j  = dy_j * ang.rdly;\n"
"            float xu = active ? xu_reg[lz][ly] : 0.0f;\n"
"\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"                const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"\n"
"                const bool is_solid = (cell_solid[c] != 0u);\n"
"                float ilc = p.il_ghost_hi;\n"
"                float xd = ilc;\n"
"                float yd = ilc;\n"
"                float zd = ilc;\n"
"\n"
"                float yu = active ? yf_reg[lz][lx] : 0.0f;\n"
"                float zu = active ? zf_reg[ly][lx] : 0.0f;\n"
"\n"
"                if (!is_solid && active) {\n"
"                    const float dx_i  = grid_m[ix];\n"
"                    const float rdx_i = grid_m[rdx_off + ix];\n"
"                    const float kap = extcoe[c];\n"
"                    const float src = rte_source[c];\n"
"\n"
"                    if (p.has_internal_walls != 0u) {\n"
"                        const int iwx = cell_wall[6ul * (ulong)c + f_x_up];\n"
"                        const int iwy = cell_wall[6ul * (ulong)c + f_y_up];\n"
"                        const int iwz = cell_wall[6ul * (ulong)c + f_z_up];\n"
"                        if (iwx != 0 && uint(abs(iwx)) > p.n_ext_wall) xu = wall_emit[uint(abs(iwx)) - 1u];\n"
"                        if (iwy != 0 && uint(abs(iwy)) > p.n_ext_wall) yu = wall_emit[uint(abs(iwy)) - 1u];\n"
"                        if (iwz != 0 && uint(abs(iwz)) > p.n_ext_wall) zu = wall_emit[uint(abs(iwz)) - 1u];\n"
"                    }\n"
"\n"
"                    const float ax_i = ang.adlx * rdx_i;\n"
"                    if (p.rad_diff_scheme == 1u) {\n"
"                        const float rap = 1.0f / (ax_i + ayz_y + ayz_z + kap * ang.rsa);\n"
"                        ilc = max(0.0f, rap * (ayz_y * yu + ayz_z * zu + ang.src_fac * src + ax_i * xu));\n"
"                        xd = ilc; yd = ilc; zd = ilc;\n"
"                    } else {\n"
"                        float fx = 2.0f;\n"
"                        float fy = 2.0f;\n"
"                        float fz = 2.0f;\n"
"                        float fm1x = 1.0f;\n"
"                        float fm1y = 1.0f;\n"
"                        float fm1z = 1.0f;\n"
"                        if (p.rad_diff_scheme == 3u && kap > p.two_eps) {\n"
"                            const float kx = kap * (dx_i * ang.rdlx);\n"
"                            if (!isfinite(kx) || kx >= p.f_exp_weight_max) {\n"
"                                const float tau = kx / p.rdtau_exp_weight;\n"
"                                fm1x = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));\n"
"                                fx = 1.0f + fm1x;\n"
"                            } else {\n"
"                                const uint itx = min(uint(kx), p.n_ew);\n"
"                                fx = ew_ab[itx] + kx * ew_ab[ew_b_off + itx];\n"
"                                fm1x = fx - 1.0f;\n"
"                            }\n"
"\n"
"                            const float ky = kap * cy_j;\n"
"                            if (!isfinite(ky) || ky >= p.f_exp_weight_max) {\n"
"                                const float tau = ky / p.rdtau_exp_weight;\n"
"                                fm1y = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));\n"
"                                fy = 1.0f + fm1y;\n"
"                            } else {\n"
"                                const uint ity = min(uint(ky), p.n_ew);\n"
"                                fy = ew_ab[ity] + ky * ew_ab[ew_b_off + ity];\n"
"                                fm1y = fy - 1.0f;\n"
"                            }\n"
"\n"
"                            const float kz = kap * cz_k;\n"
"                            if (!isfinite(kz) || kz >= p.f_exp_weight_max) {\n"
"                                const float tau = kz / p.rdtau_exp_weight;\n"
"                                fm1z = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));\n"
"                                fz = 1.0f + fm1z;\n"
"                            } else {\n"
"                                const uint itz = min(uint(kz), p.n_ew);\n"
"                                fz = ew_ab[itz] + kz * ew_ab[ew_b_off + itz];\n"
"                                fm1z = fz - 1.0f;\n"
"                            }\n"
"                        }\n"
"\n"
"                        const float bx = ax_i * fx;\n"
"                        const float by = ayz_y * fy;\n"
"                        const float bz = ayz_z * fz;\n"
"                        const float rap = 1.0f / (bx + by + bz + kap * ang.rsa);\n"
"                        ilc = rap * (by * yu + bz * zu + ang.src_fac * src + bx * xu);\n"
"                        xd = fx * ilc - fm1x * xu;\n"
"                        yd = fy * ilc - fm1y * yu;\n"
"                        zd = fz * ilc - fm1z * zu;\n"
"\n"
"                        if (min(min(ilc, xd), min(yd, zd)) < 0.0f) {\n"
"                            float ilv = max(0.0f, ilc);\n"
"                            xd = fx * ilv - fm1x * xu;\n"
"                            yd = fy * ilv - fm1y * yu;\n"
"                            zd = fz * ilv - fm1z * zu;\n"
"                            bool mask_x = false, mask_y = false, mask_z = false;\n"
"                            float fxd = fx, fyd = fy, fzd = fz;\n"
"                            const float vc = dx_i * dy_j * dz_k;\n"
"                            const float ax = dy_j * dz_k * ang.adlx;\n"
"                            const float ay = dx_i * dz_k * ang.adly;\n"
"                            const float az = dx_i * dy_j * ang.adlz;\n"
"                            for (int iter = 0; iter < 3; ++iter) {\n"
"                                bool new_neg = false;\n"
"                                if (!mask_x && xd < 0.0f) { mask_x = true; new_neg = true; }\n"
"                                if (!mask_y && yd < 0.0f) { mask_y = true; new_neg = true; }\n"
"                                if (!mask_z && zd < 0.0f) { mask_z = true; new_neg = true; }\n"
"                                if (!new_neg) break;\n"
"                                if (mask_x) { xd = 0.0f; fx = 1.0f; fxd = 0.0f; }\n"
"                                if (mask_y) { yd = 0.0f; fy = 1.0f; fyd = 0.0f; }\n"
"                                if (mask_z) { zd = 0.0f; fz = 1.0f; fzd = 0.0f; }\n"
"                                const float a_sum = ax * fxd + ay * fyd + az * fzd;\n"
"                                const float aiu_sum = ax * fx * xu + ay * fy * yu + az * fz * zu;\n"
"                                const float denom_n = a_sum + kap * vc * ang.rsa;\n"
"                                ilv = (denom_n > p.two_eps)\n"
"                                    ? max(0.0f, (aiu_sum + vc * ang.src_fac * src) / denom_n)\n"
"                                    : 0.0f;\n"
"                                if (!mask_x) xd = fx * ilv - fm1x * xu;\n"
"                                if (!mask_y) yd = fy * ilv - fm1y * yu;\n"
"                                if (!mask_z) zd = fz * ilv - fm1z * zu;\n"
"                            }\n"
"                            ilc = ilv;\n"
"                        }\n"
"                    }\n"
"\n"
"                    // Capture downwind wall intensities (solid face or open-boundary cell intensity)\n"
"                    if (p.has_internal_walls != 0u || ux == p.ibar - 1u) {\n"
"                        const int iwx_dn = cell_wall[6ul * (ulong)c + f_x_dn];\n"
"                        if (iwx_dn != 0) {\n"
"                            const uint u_iw = uint(abs(iwx_dn));\n"
"                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =\n"
"                                (iwx_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : xd;\n"
"                        }\n"
"                    }\n"
"                    if (p.has_internal_walls != 0u || uy == p.jbar - 1u) {\n"
"                        const int iwy_dn = cell_wall[6ul * (ulong)c + f_y_dn];\n"
"                        if (iwy_dn != 0) {\n"
"                            const uint u_iw = uint(abs(iwy_dn));\n"
"                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =\n"
"                                (iwy_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : yd;\n"
"                        }\n"
"                    }\n"
"                    if (p.has_internal_walls != 0u || uz == p.kbar - 1u) {\n"
"                        const int iwz_dn = cell_wall[6ul * (ulong)c + f_z_dn];\n"
"                        if (iwz_dn != 0) {\n"
"                            const uint u_iw = uint(abs(iwz_dn));\n"
"                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =\n"
"                                (iwz_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : zd;\n"
"                        }\n"
"                    }\n"
"                }\n"
"\n"
"                const float contrib = active ? (ang.w * ilc) : 0.0f;\n"
"                const float g_simd = simd_sum(contrib);\n"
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
"        const ulong xf_base = p.xf_off[oct];\n"
"        const ulong yf_base = p.yf_off[oct];\n"
"        const ulong zf_base = p.zf_off[oct];\n"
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
"// Blocked 4x4x4 tile wavefront FVDOM sweep kernel (DF64 double-float)\n"
"kernel void fvdom_sweep_df64(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const uint4* all_tiles [[buffer(1)]],\n"
"    device const AngleDataDF64* angles [[buffer(2)]],\n"
"    device const df64* extcoe [[buffer(3)]],\n"
"    device const df64* rte_source [[buffer(4)]],\n"
"    device const df64* grid_m [[buffer(5)]],\n"
"    device const uchar* cell_solid [[buffer(6)]],\n"
"    device const int* cell_wall [[buffer(7)]],\n"
"    device const df64* wall_emit [[buffer(8)]],\n"
"    device const df64* ew_ab [[buffer(9)]],\n"
"    device df64* il_xf [[buffer(10)]],\n"
"    device df64* il_yf [[buffer(11)]],\n"
"    device df64* il_zf [[buffer(12)]],\n"
"    device df64* uiid_sg [[buffer(13)]],\n"
"    device df64* wall_il_cap [[buffer(14)]],\n"
"    constant uint2& diag_info [[buffer(15)]],\n"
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
"        ang.adlx = z; ang.adly = z; ang.adlz = z;\n"
"        ang.rdlx = z; ang.rdly = z; ang.rdlz = z;\n"
"        ang.rsa = df64(1.0f, 0.0f); ang.src_fac = z; ang.w = z; ang.orig_a = 0u;\n"
"    }\n"
"\n"
"    const int sx = (oct & 1u) ? -1 : 1;\n"
"    const int sy = (oct & 2u) ? -1 : 1;\n"
"    const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u;\n"
"    const uint f_x_dn = (sx > 0) ? 1u : 0u;\n"
"    const uint f_y_up = (sy > 0) ? 2u : 3u;\n"
"    const uint f_y_dn = (sy > 0) ? 3u : 2u;\n"
"    const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"    const uint f_z_dn = (sz > 0) ? 5u : 4u;\n"
"\n"
"    const uint rdx_off = p.ibar;\n"
"    const uint dy_off  = 2u * p.ibar;\n"
"    const uint rdy_off = dy_off + p.jbar;\n"
"    const uint dz_off  = rdy_off + p.jbar;\n"
"    const uint rdz_off = dz_off + p.kbar;\n"
"\n"
"    const uint ew_b_off = p.n_ew + 1u;\n"
"    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)(p.ibar * p.jbar * p.kbar);\n"
"    const df64 il_ghost = df64(p.il_ghost_hi, p.il_ghost_lo);\n"
"    const df64 one_df = df64(1.0f, 0.0f);\n"
"    const df64 two_df = df64(2.0f, 0.0f);\n"
"\n"
"    df64 yf_reg[4][4];\n"
"    df64 zf_reg[4][4];\n"
"    df64 xu_reg[4][4];\n"
"\n"
"    if (active) {\n"
"        const ulong xf_base = p.xf_off[oct];\n"
"        const ulong yf_base = p.yf_off[oct];\n"
"        const ulong zf_base = p.zf_off[oct];\n"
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
"        const df64 ayz_z = df_mul(ang.adlz, rdz_k);\n"
"        const df64 cz_k  = df_mul(dz_k, ang.rdlz);\n"
"\n"
"        for (uint ly = 0u; ly < ly_end; ++ly) {\n"
"            const uint uy = uy0 + ly;\n"
"            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);\n"
"            const df64 dy_j  = grid_m[dy_off + iy];\n"
"            const df64 rdy_j = grid_m[rdy_off + iy];\n"
"            const df64 ayz_y = df_mul(ang.adly, rdy_j);\n"
"            const df64 cy_j  = df_mul(dy_j, ang.rdly);\n"
"            df64 xu = active ? xu_reg[lz][ly] : df64(0.0f, 0.0f);\n"
"\n"
"            for (uint lx = 0u; lx < lx_end; ++lx) {\n"
"                const uint ux = ux0 + lx;\n"
"                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);\n"
"                const uint c = ix + p.ibar * (iy + p.jbar * iz);\n"
"\n"
"                const bool is_solid = (cell_solid[c] != 0u);\n"
"                df64 ilc = il_ghost;\n"
"                df64 xd = ilc;\n"
"                df64 yd = ilc;\n"
"                df64 zd = ilc;\n"
"\n"
"                df64 yu = active ? yf_reg[lz][lx] : df64(0.0f, 0.0f);\n"
"                df64 zu = active ? zf_reg[ly][lx] : df64(0.0f, 0.0f);\n"
"\n"
"                if (!is_solid && active) {\n"
"                    const df64 dx_i  = grid_m[ix];\n"
"                    const df64 rdx_i = grid_m[rdx_off + ix];\n"
"                    const df64 kap = extcoe[c];\n"
"                    const df64 src = rte_source[c];\n"
"\n"
"                    if (p.has_internal_walls != 0u) {\n"
"                        const int iwx = cell_wall[6ul * (ulong)c + f_x_up];\n"
"                        const int iwy = cell_wall[6ul * (ulong)c + f_y_up];\n"
"                        const int iwz = cell_wall[6ul * (ulong)c + f_z_up];\n"
"                        if (iwx != 0 && uint(abs(iwx)) > p.n_ext_wall) xu = wall_emit[uint(abs(iwx)) - 1u];\n"
"                        if (iwy != 0 && uint(abs(iwy)) > p.n_ext_wall) yu = wall_emit[uint(abs(iwy)) - 1u];\n"
"                        if (iwz != 0 && uint(abs(iwz)) > p.n_ext_wall) zu = wall_emit[uint(abs(iwz)) - 1u];\n"
"                    }\n"
"\n"
"                    const df64 ax_i = df_mul(ang.adlx, rdx_i);\n"
"                    if (p.rad_diff_scheme == 1u) {\n"
"                        const df64 denom = df_add(df_add(ax_i, ayz_y), df_add(ayz_z, df_mul(kap, ang.rsa)));\n"
"                        const df64 num = df_add(df_add(df_mul(ayz_y, yu), df_mul(ayz_z, zu)),\n"
"                                                df_add(df_mul(ang.src_fac, src), df_mul(ax_i, xu)));\n"
"                        ilc = df_max0(df_div(num, denom));\n"
"                        xd = ilc; yd = ilc; zd = ilc;\n"
"                    } else {\n"
"                        df64 fx = two_df;\n"
"                        df64 fy = two_df;\n"
"                        df64 fz = two_df;\n"
"                        df64 fm1x = one_df;\n"
"                        df64 fm1y = one_df;\n"
"                        df64 fm1z = one_df;\n"
"                        if (p.rad_diff_scheme == 3u && kap.x > p.two_eps) {\n"
"                            const df64 cx_i = df_mul(dx_i, ang.rdlx);\n"
"                            const df64 kx = df_mul(kap, cx_i);\n"
"                            if (!isfinite(kx.x) || kx.x >= p.f_exp_weight_max) {\n"
"                                const df64 tau = df_div(kx, df64(p.rdtau_exp_weight, 0.0f));\n"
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
"                            const df64 ky = df_mul(kap, cy_j);\n"
"                            if (!isfinite(ky.x) || ky.x >= p.f_exp_weight_max) {\n"
"                                const df64 tau = df_div(ky, df64(p.rdtau_exp_weight, 0.0f));\n"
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
"                            const df64 kz = df_mul(kap, cz_k);\n"
"                            if (!isfinite(kz.x) || kz.x >= p.f_exp_weight_max) {\n"
"                                const df64 tau = df_div(kz, df64(p.rdtau_exp_weight, 0.0f));\n"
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
"                        const df64 bx = df_mul(ax_i, fx);\n"
"                        const df64 by = df_mul(ayz_y, fy);\n"
"                        const df64 bz = df_mul(ayz_z, fz);\n"
"                        const df64 denom = df_add(df_add(bx, by), df_add(bz, df_mul(kap, ang.rsa)));\n"
"                        const df64 num = df_add(df_add(df_mul(by, yu), df_mul(bz, zu)),\n"
"                                                df_add(df_mul(ang.src_fac, src), df_mul(bx, xu)));\n"
"                        ilc = df_div(num, denom);\n"
"                        xd = df_sub(df_mul(fx, ilc), df_mul(fm1x, xu));\n"
"                        yd = df_sub(df_mul(fy, ilc), df_mul(fm1y, yu));\n"
"                        zd = df_sub(df_mul(fz, ilc), df_mul(fm1z, zu));\n"
"\n"
"                        if (df_lt0(ilc) || df_lt0(xd) || df_lt0(yd) || df_lt0(zd)) {\n"
"                            df64 ilv = df_max0(ilc);\n"
"                            xd = df_sub(df_mul(fx, ilv), df_mul(fm1x, xu));\n"
"                            yd = df_sub(df_mul(fy, ilv), df_mul(fm1y, yu));\n"
"                            zd = df_sub(df_mul(fz, ilv), df_mul(fm1z, zu));\n"
"                            bool mask_x = false, mask_y = false, mask_z = false;\n"
"                            df64 fxd = fx, fyd = fy, fzd = fz;\n"
"                            const df64 vc = df_mul(df_mul(dx_i, dy_j), dz_k);\n"
"                            const df64 ax = df_mul(df_mul(dy_j, dz_k), ang.adlx);\n"
"                            const df64 ay = df_mul(df_mul(dx_i, dz_k), ang.adly);\n"
"                            const df64 az = df_mul(df_mul(dx_i, dy_j), ang.adlz);\n"
"                            for (int iter = 0; iter < 3; ++iter) {\n"
"                                bool new_neg = false;\n"
"                                if (!mask_x && df_lt0(xd)) { mask_x = true; new_neg = true; }\n"
"                                if (!mask_y && df_lt0(yd)) { mask_y = true; new_neg = true; }\n"
"                                if (!mask_z && df_lt0(zd)) { mask_z = true; new_neg = true; }\n"
"                                if (!new_neg) break;\n"
"                                if (mask_x) { xd = df64(0.0f, 0.0f); fx = one_df; fxd = df64(0.0f, 0.0f); }\n"
"                                if (mask_y) { yd = df64(0.0f, 0.0f); fy = one_df; fyd = df64(0.0f, 0.0f); }\n"
"                                if (mask_z) { zd = df64(0.0f, 0.0f); fz = one_df; fzd = df64(0.0f, 0.0f); }\n"
"                                const df64 a_sum = df_add(df_add(df_mul(ax, fxd), df_mul(ay, fyd)), df_mul(az, fzd));\n"
"                                const df64 aiu_sum = df_add(df_add(df_mul(df_mul(ax, fx), xu), df_mul(df_mul(ay, fy), yu)),\n"
"                                                            df_mul(df_mul(az, fz), zu));\n"
"                                const df64 denom_n = df_add(a_sum, df_mul(df_mul(kap, vc), ang.rsa));\n"
"                                const df64 num_n = df_add(aiu_sum, df_mul(df_mul(vc, ang.src_fac), src));\n"
"                                ilv = (denom_n.x > p.two_eps) ? df_max0(df_div(num_n, denom_n)) : df64(0.0f, 0.0f);\n"
"                                if (!mask_x) xd = df_sub(df_mul(fx, ilv), df_mul(fm1x, xu));\n"
"                                if (!mask_y) yd = df_sub(df_mul(fy, ilv), df_mul(fm1y, yu));\n"
"                                if (!mask_z) zd = df_sub(df_mul(fz, ilv), df_mul(fm1z, zu));\n"
"                            }\n"
"                            ilc = ilv;\n"
"                        }\n"
"                    }\n"
"\n"
"                    if (p.has_internal_walls != 0u || ux == p.ibar - 1u) {\n"
"                        const int iwx_dn = cell_wall[6ul * (ulong)c + f_x_dn];\n"
"                        if (iwx_dn != 0) {\n"
"                            const uint u_iw = uint(abs(iwx_dn));\n"
"                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =\n"
"                                (iwx_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : xd;\n"
"                        }\n"
"                    }\n"
"                    if (p.has_internal_walls != 0u || uy == p.jbar - 1u) {\n"
"                        const int iwy_dn = cell_wall[6ul * (ulong)c + f_y_dn];\n"
"                        if (iwy_dn != 0) {\n"
"                            const uint u_iw = uint(abs(iwy_dn));\n"
"                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =\n"
"                                (iwy_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : yd;\n"
"                        }\n"
"                    }\n"
"                    if (p.has_internal_walls != 0u || uz == p.kbar - 1u) {\n"
"                        const int iwz_dn = cell_wall[6ul * (ulong)c + f_z_dn];\n"
"                        if (iwz_dn != 0) {\n"
"                            const uint u_iw = uint(abs(iwz_dn));\n"
"                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =\n"
"                                (iwz_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : zd;\n"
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
"        const ulong xf_base = p.xf_off[oct];\n"
"        const ulong yf_base = p.yf_off[oct];\n"
"        const ulong zf_base = p.zf_off[oct];\n"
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
"// Reduce uiid_sg slices across all octants and SIMD groups into uiid_out (FP32)\n"
"kernel void fvdom_reduce_uiid_fp32(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const float* uiid_sg [[buffer(1)]],\n"
"    device float* uiid_out [[buffer(2)]],\n"
"    uint c [[thread_position_in_grid]])\n"
"{\n"
"    const uint ncells = p.ibar * p.jbar * p.kbar;\n"
"    if (c >= ncells) return;\n"
"    float sum = 0.0f;\n"
"    for (uint oct = 0u; oct < 8u; ++oct) {\n"
"        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;\n"
"        const uint oct_base = oct * p.n_simd_max;\n"
"        for (uint sg = 0u; sg < n_sg; ++sg) {\n"
"            sum += uiid_sg[(ulong)(oct_base + sg) * (ulong)ncells + (ulong)c];\n"
"        }\n"
"    }\n"
"    uiid_out[c] = sum;\n"
"}\n"
"\n"
"// Reduce uiid_sg slices across all octants and SIMD groups into uiid_out (DF64)\n"
"kernel void fvdom_reduce_uiid_df64(\n"
"    constant FvdomParams& p [[buffer(0)]],\n"
"    device const df64* uiid_sg [[buffer(1)]],\n"
"    device df64* uiid_out [[buffer(2)]],\n"
"    uint c [[thread_position_in_grid]])\n"
"{\n"
"    const uint ncells = p.ibar * p.jbar * p.kbar;\n"
"    if (c >= ncells) return;\n"
"    df64 sum = df64(0.0f, 0.0f);\n"
"    for (uint oct = 0u; oct < 8u; ++oct) {\n"
"        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;\n"
"        const uint oct_base = oct * p.n_simd_max;\n"
"        for (uint sg = 0u; sg < n_sg; ++sg) {\n"
"            sum = df_add(sum, uiid_sg[(ulong)(oct_base + sg) * (ulong)ncells + (ulong)c]);\n"
"        }\n"
"    }\n"
"    uiid_out[c] = sum;\n"
"}\n";

static id<MTLComputePipelineState> make_pipeline(id<MTLLibrary> lib, NSString *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "GPU Metal: missing kernel function %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "GPU Metal: failed pipeline %s: %s\n", [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

static id<MTLLibrary> load_metal_library(id<MTLDevice> device)
{
    NSError *err = nil;

    // 1. Search next to executable via _NSGetExecutablePath
    uint32_t exe_sz = 0;
    _NSGetExecutablePath(NULL, &exe_sz);
    if (exe_sz > 0) {
        char *exe_buf = (char *)malloc((size_t)exe_sz + 1);
        if (exe_buf && _NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
            char *real_exe = realpath(exe_buf, NULL);
            const char *path_use = real_exe ? real_exe : exe_buf;
            char *dir_copy = strdup(path_use);
            if (dir_copy) {
                char *dir = dirname(dir_copy);
                NSString *libPath = [NSString stringWithFormat:@"%s/fds_metal_kernels.metallib", dir];
                if ([[NSFileManager defaultManager] fileExistsAtPath:libPath]) {
                    NSURL *url = [NSURL fileURLWithPath:libPath];
                    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
                    if (lib) {
                        free(dir_copy);
                        free(real_exe);
                        free(exe_buf);
                        return lib;
                    }
                }
                free(dir_copy);
            }
            free(real_exe);
        }
        free(exe_buf);
    }

    // 2. Search current working directory
    NSString *cwdPath = @"fds_metal_kernels.metallib";
    if ([[NSFileManager defaultManager] fileExistsAtPath:cwdPath]) {
        NSURL *url = [NSURL fileURLWithPath:cwdPath];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
        if (lib) return lib;
    }

    // 3. Compile embedded Metal kernel source via newLibraryWithSource:options:error:
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    NSString *src = [NSString stringWithUTF8String:kFallbackMetalSource];
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "GPU Metal: runtime shader compile failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return lib;
}

static void *get_buffer_internal(int slot, size_t req_bytes)
{
    if (!g_ready || slot < 0 || slot >= FDS_BUF_COUNT) return NULL;
    size_t need = (req_bytes < 64u) ? 64u : ((req_bytes + 63u) & ~(size_t)63u);
    if (g_buffers[slot] != nil && g_buf_sizes[slot] >= need) {
        return [g_buffers[slot] contents];
    }
    size_t alloc_sz = need;
    if (g_buf_sizes[slot] > 0 && alloc_sz < g_buf_sizes[slot] * 3u / 2u) {
        size_t grown = g_buf_sizes[slot] * 3u / 2u;
        if (grown > alloc_sz) alloc_sz = grown;
    }
    uint64_t new_total = g_total_pool_bytes - (uint64_t)g_buf_sizes[slot] + (uint64_t)alloc_sz;
    if (g_max_rank_bytes > 0 && new_total > g_max_rank_bytes) {
        if (g_total_pool_bytes - (uint64_t)g_buf_sizes[slot] + (uint64_t)need > g_max_rank_bytes) {
            return NULL;
        }
        alloc_sz = need;
        new_total = g_total_pool_bytes - (uint64_t)g_buf_sizes[slot] + (uint64_t)alloc_sz;
    }
    id<MTLBuffer> buf = [g_device newBufferWithLength:(NSUInteger)alloc_sz options:MTLResourceStorageModeShared];
    if (!buf) return NULL;
    g_buffers[slot] = buf;
    g_buf_sizes[slot] = alloc_sz;
    g_total_pool_bytes = new_total;
    return [buf contents];
}

void *fds_gpu_metal_get_buffer(int slot, int64_t bytes)
{
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    void *ptr = get_buffer_internal(slot, (bytes <= 0) ? 64u : (size_t)bytes);
    fesetenv(&saved_fenv);
    return ptr;
}

int fds_gpu_metal_is_ready(void)
{
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);
    int ready = g_ready;
    fesetenv(&saved_fenv);
    return ready;
}

int fds_gpu_metal_init(int rank, int nranks, int rs_ranks, char *dev_name, int dev_name_len)
{
    (void)rank;
    if (dev_name && dev_name_len > 0) dev_name[0] = '\0';
    if (g_initialized) return g_ready;
    g_initialized = 1;
    g_ready = 0;

    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);

    @autoreleasepool {
        do {
            g_device = MTLCreateSystemDefaultDevice();
            if (!g_device) break;
            if (![g_device hasUnifiedMemory]) {
                g_device = nil;
                break;
            }

            int share_ranks = (rs_ranks > 1) ? rs_ranks : ((nranks > 1) ? nranks : 1);
            uint64_t wss = (uint64_t)[g_device recommendedMaxWorkingSetSize];
            if (wss > 0) {
                g_max_rank_bytes = (wss * 3u / 4u) / (uint64_t)share_ranks;
                if (g_max_rank_bytes < (uint64_t)256u * 1024u * 1024u) {
                    g_max_rank_bytes = (uint64_t)256u * 1024u * 1024u;
                }
            }

            g_queue = [g_device newCommandQueue];
            if (!g_queue) {
                g_device = nil;
                break;
            }

            g_library = load_metal_library(g_device);
            if (!g_library) {
                g_queue = nil;
                g_device = nil;
                break;
            }

            g_pso_init_fp32  = make_pipeline(g_library, @"fvdom_init_faces_fp32");
            g_pso_init_df64  = make_pipeline(g_library, @"fvdom_init_faces_df64");
            g_pso_sweep_fp32 = make_pipeline(g_library, @"fvdom_sweep_fp32");
            g_pso_sweep_df64 = make_pipeline(g_library, @"fvdom_sweep_df64");
            g_pso_red_fp32   = make_pipeline(g_library, @"fvdom_reduce_uiid_fp32");
            g_pso_red_df64   = make_pipeline(g_library, @"fvdom_reduce_uiid_df64");

            if (!g_pso_init_fp32 || !g_pso_init_df64 || !g_pso_sweep_fp32 ||
                !g_pso_sweep_df64 || !g_pso_red_fp32 || !g_pso_red_df64 ||
                [g_pso_sweep_fp32 threadExecutionWidth] != 32u ||
                [g_pso_sweep_df64 threadExecutionWidth] != 32u ||
                [g_pso_sweep_fp32 maxTotalThreadsPerThreadgroup] < 32u ||
                [g_pso_sweep_df64 maxTotalThreadsPerThreadgroup] < 32u) {
                g_pso_init_fp32 = nil; g_pso_init_df64 = nil;
                g_pso_sweep_fp32 = nil; g_pso_sweep_df64 = nil;
                g_pso_red_fp32 = nil; g_pso_red_df64 = nil;
                g_library = nil; g_queue = nil; g_device = nil;
                break;
            }

            if (dev_name && dev_name_len > 1) {
                const char *cname = [[g_device name] UTF8String];
                if (cname) {
                    strncpy(dev_name, cname, (size_t)(dev_name_len - 1));
                    dev_name[dev_name_len - 1] = '\0';
                }
            }
            g_ready = 1;
        } while (0);
    }

    fesetenv(&saved_fenv);
    return g_ready;
}

void fds_gpu_metal_finalize(void)
{
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);

    @autoreleasepool {
        for (int i = 0; i < FDS_BUF_COUNT; ++i) {
            g_buffers[i] = nil;
            g_buf_sizes[i] = 0;
        }
        g_total_pool_bytes = 0;
        g_max_rank_bytes = 0;
        free(g_diag_offsets); g_diag_offsets = NULL;
        free(g_diag_counts); g_diag_counts = NULL;
        g_cached_ibar = 0; g_cached_jbar = 0; g_cached_kbar = 0;
        g_cached_n_diags = 0;
        g_pso_init_fp32 = nil; g_pso_init_df64 = nil;
        g_pso_sweep_fp32 = nil; g_pso_sweep_df64 = nil;
        g_pso_red_fp32 = nil; g_pso_red_df64 = nil;
        g_library = nil;
        g_queue = nil;
        g_device = nil;
        g_ready = 0;
        g_initialized = 0;
    }

    fesetenv(&saved_fenv);
}

static int ensure_tile_schedule(uint32_t ibar, uint32_t jbar, uint32_t kbar)
{
    if (g_cached_ibar == ibar && g_cached_jbar == jbar && g_cached_kbar == kbar &&
        g_diag_offsets != NULL && g_diag_counts != NULL && g_buffers[FDS_BUF_TILES] != nil) {
        return 1;
    }

    uint32_t ntx = (ibar + 3u) / 4u;
    uint32_t nty = (jbar + 3u) / 4u;
    uint32_t ntz = (kbar + 3u) / 4u;
    uint32_t n_tiles = ntx * nty * ntz;
    uint32_t n_diags = ntx + nty + ntz - 2u;

    uint32_t *offs = (uint32_t *)calloc((size_t)n_diags, sizeof(uint32_t));
    uint32_t *cnts = (uint32_t *)calloc((size_t)n_diags, sizeof(uint32_t));
    uint32_t *curs = (uint32_t *)calloc((size_t)n_diags, sizeof(uint32_t));
    if (!offs || !cnts || !curs) {
        free(offs); free(cnts); free(curs);
        return 0;
    }

    for (uint32_t tz = 0; tz < ntz; ++tz) {
        for (uint32_t ty = 0; ty < nty; ++ty) {
            for (uint32_t tx = 0; tx < ntx; ++tx) {
                cnts[tx + ty + tz] += 1u;
            }
        }
    }
    uint32_t sum = 0;
    for (uint32_t d = 0; d < n_diags; ++d) {
        offs[d] = sum;
        curs[d] = sum;
        sum += cnts[d];
    }

    FdsUInt4 *tiles = (FdsUInt4 *)get_buffer_internal(FDS_BUF_TILES, (size_t)n_tiles * sizeof(FdsUInt4));
    if (!tiles) {
        free(offs); free(cnts); free(curs);
        return 0;
    }

    for (uint32_t tz = 0; tz < ntz; ++tz) {
        for (uint32_t ty = 0; ty < nty; ++ty) {
            for (uint32_t tx = 0; tx < ntx; ++tx) {
                uint32_t d = tx + ty + tz;
                uint32_t idx = curs[d]++;
                tiles[idx].x = tx;
                tiles[idx].y = ty;
                tiles[idx].z = tz;
                tiles[idx].w = 0u;
            }
        }
    }
    free(curs);

    free(g_diag_offsets);
    free(g_diag_counts);
    g_diag_offsets = offs;
    g_diag_counts = cnts;
    g_cached_ibar = ibar;
    g_cached_jbar = jbar;
    g_cached_kbar = kbar;
    g_cached_ntx = ntx;
    g_cached_nty = nty;
    g_cached_ntz = ntz;
    g_cached_n_diags = n_diags;
    return 1;
}

int fds_gpu_metal_fvdom_sweep(
    int ibar, int jbar, int kbar, int na, int n_ext_wall, int n_wall_tot,
    int rad_diff_scheme, int n_ew, int has_internal_walls, int fp32_mode,
    double il_ghost, double f_exp_max, double rdtau_ew, double two_eps,
    const int *oct_off, const int *oct_cnt)
{
    if (!g_ready || ibar <= 0 || jbar <= 0 || kbar <= 0 || na <= 0 ||
        n_ew < 0 || n_ext_wall < 0 || n_wall_tot < 0 || n_ext_wall > n_wall_tot) return 0;

    int ok = 0;
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);

    @autoreleasepool {
        do {
            uint32_t u_i = (uint32_t)ibar;
            uint32_t u_j = (uint32_t)jbar;
            uint32_t u_k = (uint32_t)kbar;
            uint64_t ij64 = (uint64_t)u_i * (uint64_t)u_j;
            if (ij64 == 0ULL || ij64 > (uint64_t)UINT32_MAX) break;
            uint64_t ncells64 = ij64 * (uint64_t)u_k;
            if (ncells64 == 0ULL || ncells64 > (uint64_t)UINT32_MAX) break;
            if (!ensure_tile_schedule(u_i, u_j, u_k)) break;

            FvdomParamsHost p;
            memset(&p, 0, sizeof(p));
            p.ibar = u_i;
            p.jbar = u_j;
            p.kbar = u_k;
            p.na = (uint32_t)na;
            p.n_ext_wall = (uint32_t)n_ext_wall;
            p.n_wall_tot = (uint32_t)n_wall_tot;
            p.rad_diff_scheme = (uint32_t)rad_diff_scheme;
            p.n_ew = (uint32_t)n_ew;
            p.has_internal_walls = (uint32_t)(has_internal_walls ? 1u : 0u);
            p.ntx = g_cached_ntx;
            p.nty = g_cached_nty;
            p.ntz = g_cached_ntz;
            p.il_ghost_hi = (float)il_ghost;
            p.il_ghost_lo = (float)(il_ghost - (double)p.il_ghost_hi);
            p.f_exp_weight_max = (float)f_exp_max;
            p.rdtau_exp_weight = (float)rdtau_ew;
            p.two_eps = (float)two_eps;

            uint32_t n_simd_max = 1u;
            uint32_t max_oct_cnt = 0u;
            uint64_t xf_acc = 0u, yf_acc = 0u, zf_acc = 0u;
            uint64_t jk = (uint64_t)u_j * (uint64_t)u_k;
            uint64_t ik = (uint64_t)u_i * (uint64_t)u_k;
            uint64_t ij = ij64;
            int oct_bad = 0;
            for (int o = 0; o < 8; ++o) {
                if (oct_cnt[o] < 0 || oct_off[o] < 0) { oct_bad = 1; break; }
                uint32_t cnt = (uint32_t)oct_cnt[o];
                uint32_t off = (uint32_t)oct_off[o];
                if ((uint64_t)off + (uint64_t)cnt > (uint64_t)na) { oct_bad = 1; break; }
                p.oct_off[o] = off;
                p.oct_cnt[o] = cnt;
                p.xf_off[o] = xf_acc;
                p.yf_off[o] = yf_acc;
                p.zf_off[o] = zf_acc;
                uint64_t x_add = (uint64_t)cnt * jk;
                uint64_t y_add = (uint64_t)cnt * ik;
                uint64_t z_add = (uint64_t)cnt * ij;
                if (x_add > UINT64_MAX - xf_acc || y_add > UINT64_MAX - yf_acc || z_add > UINT64_MAX - zf_acc) {
                    oct_bad = 1;
                    break;
                }
                xf_acc += x_add;
                yf_acc += y_add;
                zf_acc += z_add;
                if (cnt > max_oct_cnt) max_oct_cnt = cnt;
                uint32_t nsg = (cnt + 31u) / 32u;
                if (nsg > n_simd_max) n_simd_max = nsg;
            }
            if (oct_bad || max_oct_cnt == 0u) break;
            p.n_simd_max = n_simd_max;
            p.n_uiid_sg = 8u * n_simd_max;

            size_t elem_sz = fp32_mode ? sizeof(float) : (2u * sizeof(float));
            if ((uint64_t)xf_acc > (uint64_t)SIZE_MAX / elem_sz ||
                (uint64_t)yf_acc > (uint64_t)SIZE_MAX / elem_sz ||
                (uint64_t)zf_acc > (uint64_t)SIZE_MAX / elem_sz) break;
            if ((uint64_t)p.n_uiid_sg > (uint64_t)SIZE_MAX / elem_sz / ncells64) break;
            size_t ncells = (size_t)ncells64;
            uint64_t wcap_walls = (uint64_t)(n_wall_tot > 0 ? n_wall_tot : 1);
            if ((uint64_t)na > (uint64_t)SIZE_MAX / elem_sz / wcap_walls) break;
            uint64_t wcap_cnt64 = (uint64_t)na * wcap_walls;
            if (!get_buffer_internal(FDS_BUF_XF, (size_t)xf_acc * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_YF, (size_t)yf_acc * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_ZF, (size_t)zf_acc * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_UIID_SG, (size_t)p.n_uiid_sg * ncells * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_UIID_OUT, ncells * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_WCAP, (size_t)wcap_cnt64 * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_WEMIT, ((n_wall_tot > 0) ? (size_t)n_wall_tot : 1u) * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_EW, (size_t)(2u * (n_ew + 1u)) * elem_sz)) break;

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            if (!cmd) break;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) break;

            id<MTLComputePipelineState> pso_init  = fp32_mode ? g_pso_init_fp32  : g_pso_init_df64;
            id<MTLComputePipelineState> pso_sweep = fp32_mode ? g_pso_sweep_fp32 : g_pso_sweep_df64;
            id<MTLComputePipelineState> pso_red   = fp32_mode ? g_pso_red_fp32   : g_pso_red_df64;

            // 1. Initialize upwind exterior faces for all 8 octants
            uint64_t max_face = jk;
            if (ik > max_face) max_face = ik;
            if (ij > max_face) max_face = ij;

            [enc setComputePipelineState:pso_init];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc setBuffer:g_buffers[FDS_BUF_WALL] offset:0 atIndex:1];
            [enc setBuffer:g_buffers[FDS_BUF_WEMIT] offset:0 atIndex:2];
            [enc setBuffer:g_buffers[FDS_BUF_XF] offset:0 atIndex:3];
            [enc setBuffer:g_buffers[FDS_BUF_YF] offset:0 atIndex:4];
            [enc setBuffer:g_buffers[FDS_BUF_ZF] offset:0 atIndex:5];

            MTLSize initGrid = MTLSizeMake((NSUInteger)max_oct_cnt, (NSUInteger)max_face, 8u);
            MTLSize initTG = MTLSizeMake(32u, 1u, 1u);
            if (max_oct_cnt < 32u) initTG = MTLSizeMake((NSUInteger)max_oct_cnt, 1u, 1u);
            [enc dispatchThreads:initGrid threadsPerThreadgroup:initTG];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. Wavefront tile diagonal sweep across all 8 octants inside one encoder
            [enc setComputePipelineState:pso_sweep];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc setBuffer:g_buffers[FDS_BUF_TILES] offset:0 atIndex:1];
            [enc setBuffer:g_buffers[FDS_BUF_ANGLES] offset:0 atIndex:2];
            [enc setBuffer:g_buffers[FDS_BUF_EXTCOE] offset:0 atIndex:3];
            [enc setBuffer:g_buffers[FDS_BUF_SRC] offset:0 atIndex:4];
            [enc setBuffer:g_buffers[FDS_BUF_GRID] offset:0 atIndex:5];
            [enc setBuffer:g_buffers[FDS_BUF_SOLID] offset:0 atIndex:6];
            [enc setBuffer:g_buffers[FDS_BUF_WALL] offset:0 atIndex:7];
            [enc setBuffer:g_buffers[FDS_BUF_WEMIT] offset:0 atIndex:8];
            [enc setBuffer:g_buffers[FDS_BUF_EW] offset:0 atIndex:9];
            [enc setBuffer:g_buffers[FDS_BUF_XF] offset:0 atIndex:10];
            [enc setBuffer:g_buffers[FDS_BUF_YF] offset:0 atIndex:11];
            [enc setBuffer:g_buffers[FDS_BUF_ZF] offset:0 atIndex:12];
            [enc setBuffer:g_buffers[FDS_BUF_UIID_SG] offset:0 atIndex:13];
            [enc setBuffer:g_buffers[FDS_BUF_WCAP] offset:0 atIndex:14];

            MTLSize sweepTG = MTLSizeMake(32u, 1u, 1u);
            for (uint32_t d = 0; d < g_cached_n_diags; ++d) {
                FdsUInt2 dinfo = { g_diag_offsets[d], g_diag_counts[d] };
                [enc setBytes:&dinfo length:sizeof(dinfo) atIndex:15];
                MTLSize tgs = MTLSizeMake((NSUInteger)dinfo.y, (NSUInteger)n_simd_max, 8u);
                [enc dispatchThreadgroups:tgs threadsPerThreadgroup:sweepTG];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 3. Reduce SIMD-group partial sums into uiid_out
            [enc setComputePipelineState:pso_red];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc setBuffer:g_buffers[FDS_BUF_UIID_SG] offset:0 atIndex:1];
            [enc setBuffer:g_buffers[FDS_BUF_UIID_OUT] offset:0 atIndex:2];
            NSUInteger redTGW = [pso_red threadExecutionWidth];
            if (redTGW == 0u || redTGW > 256u) redTGW = 64u;
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ncells, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(redTGW, 1u, 1u)];

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            if ([cmd status] == MTLCommandBufferStatusError) {
                NSError *cerr = [cmd error];
                fprintf(stderr, "GPU Metal: command buffer error: %s\n",
                        cerr ? [[cerr localizedDescription] UTF8String] : "unknown");
                break;
            }
            ok = 1;
        } while (0);
    }

    fesetenv(&saved_fenv);
    return ok;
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
