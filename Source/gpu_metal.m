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
    uint32_t oct_off[8];
    uint32_t oct_cnt[8];
    uint32_t xf_off[8];
    uint32_t yf_off[8];
    uint32_t zf_off[8];
    uint32_t n_uiid_sg;
} FvdomParamsHost;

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
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"typedef float2 df64;\n"
"inline df64 quick_two_sum(float a, float b) { float s = a + b; float e = b - (s - a); return df64(s, e); }\n"
"inline df64 two_sum(float a, float b) { float s = a + b; float v = s - a; float e = (a - (s - v)) + (b - v); return df64(s, e); }\n"
"inline df64 two_prod(float a, float b) { float p = a * b; float e = fma(a, b, -p); return df64(p, e); }\n"
"inline df64 df_add(df64 a, df64 b) { df64 s = two_sum(a.x, b.x); df64 t = two_sum(a.y, b.y); s.y += t.x; s = quick_two_sum(s.x, s.y); s.y += t.y; return quick_two_sum(s.x, s.y); }\n"
"inline df64 df_sub(df64 a, df64 b) { return df_add(a, df64(-b.x, -b.y)); }\n"
"inline df64 df_mul(df64 a, df64 b) { df64 p = two_prod(a.x, b.x); p.y += fma(a.x, b.y, a.y * b.x); return quick_two_sum(p.x, p.y); }\n"
"inline df64 df_div(df64 a, df64 b) {\n"
"    float q1 = a.x / b.x; df64 r = df_sub(a, df_mul(b, df64(q1, 0.0f)));\n"
"    float q2 = r.x / b.x; r = df_sub(r, df_mul(b, df64(q2, 0.0f)));\n"
"    float q3 = r.x / b.x; df64 res = quick_two_sum(q1, q2); return df_add(res, df64(q3, 0.0f));\n"
"}\n"
"inline df64 df_max0(df64 a) { return (a.x < 0.0f || (a.x == 0.0f && a.y < 0.0f)) ? df64(0.0f, 0.0f) : a; }\n"
"inline bool df_lt0(df64 a) { return (a.x < 0.0f) || (a.x == 0.0f && a.y < 0.0f); }\n"
"struct FvdomParams {\n"
"    uint ibar; uint jbar; uint kbar; uint na; uint n_ext_wall; uint n_wall_tot;\n"
"    uint rad_diff_scheme; uint n_ew; uint n_simd_max; uint has_internal_walls;\n"
"    uint tile_diag; uint ntx; uint nty; uint ntz;\n"
"    float il_ghost_hi; float il_ghost_lo; float f_exp_weight_max; float rdtau_exp_weight; float two_eps;\n"
"    uint oct_off[8]; uint oct_cnt[8]; uint xf_off[8]; uint yf_off[8]; uint zf_off[8]; uint n_uiid_sg;\n"
"};\n"
"struct AngleDataFP32 { float adlx, adly, adlz, rdlx, rdly, rdlz, rsa, src_fac, w; uint orig_a, pad0, pad1; };\n"
"struct AngleDataDF64 { df64 adlx, adly, adlz, rdlx, rdly, rdlz, rsa, src_fac, w; uint orig_a, pad0; };\n"
"kernel void fvdom_init_faces_fp32(constant FvdomParams& p [[buffer(0)]], device const int* cell_wall [[buffer(1)]],\n"
"    device const float* wall_emit [[buffer(2)]], device float* il_xf [[buffer(3)]], device float* il_yf [[buffer(4)]],\n"
"    device float* il_zf [[buffer(5)]], uint3 gid [[thread_position_in_grid]]) {\n"
"    const uint a_loc = gid.x; const uint idx = gid.y; const uint oct = gid.z;\n"
"    if (oct >= 8u) return; const uint m_oct = p.oct_cnt[oct]; if (a_loc >= m_oct) return;\n"
"    const int sx = (oct & 1u) ? -1 : 1; const int sy = (oct & 2u) ? -1 : 1; const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u; const uint f_y_up = (sy > 0) ? 2u : 3u; const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"    if (idx < p.jbar * p.kbar) {\n"
"        const uint uy = idx % p.jbar; const uint uz = idx / p.jbar;\n"
"        const uint ix = (sx > 0) ? 0u : (p.ibar - 1u); const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy); const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const int iw = cell_wall[6u * (ix + p.ibar * (iy + p.jbar * iz)) + f_x_up];\n"
"        float val = p.il_ghost_hi; if (iw != 0 && uint(abs(iw)) <= p.n_ext_wall) val = wall_emit[uint(abs(iw)) - 1u];\n"
"        il_xf[p.xf_off[oct] + a_loc + m_oct * (uy + p.jbar * uz)] = val;\n"
"    }\n"
"    if (idx < p.ibar * p.kbar) {\n"
"        const uint ux = idx % p.ibar; const uint uz = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux); const uint iy = (sy > 0) ? 0u : (p.jbar - 1u); const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const int iw = cell_wall[6u * (ix + p.ibar * (iy + p.jbar * iz)) + f_y_up];\n"
"        float val = p.il_ghost_hi; if (iw != 0 && uint(abs(iw)) <= p.n_ext_wall) val = wall_emit[uint(abs(iw)) - 1u];\n"
"        il_yf[p.yf_off[oct] + a_loc + m_oct * (ux + p.ibar * uz)] = val;\n"
"    }\n"
"    if (idx < p.ibar * p.jbar) {\n"
"        const uint ux = idx % p.ibar; const uint uy = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux); const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy); const uint iz = (sz > 0) ? 0u : (p.kbar - 1u);\n"
"        const int iw = cell_wall[6u * (ix + p.ibar * (iy + p.jbar * iz)) + f_z_up];\n"
"        float val = p.il_ghost_hi; if (iw != 0 && uint(abs(iw)) <= p.n_ext_wall) val = wall_emit[uint(abs(iw)) - 1u];\n"
"        il_zf[p.zf_off[oct] + a_loc + m_oct * (ux + p.ibar * uy)] = val;\n"
"    }\n"
"}\n"
"kernel void fvdom_init_faces_df64(constant FvdomParams& p [[buffer(0)]], device const int* cell_wall [[buffer(1)]],\n"
"    device const df64* wall_emit [[buffer(2)]], device df64* il_xf [[buffer(3)]], device df64* il_yf [[buffer(4)]],\n"
"    device df64* il_zf [[buffer(5)]], uint3 gid [[thread_position_in_grid]]) {\n"
"    const uint a_loc = gid.x; const uint idx = gid.y; const uint oct = gid.z;\n"
"    if (oct >= 8u) return; const uint m_oct = p.oct_cnt[oct]; if (a_loc >= m_oct) return;\n"
"    const int sx = (oct & 1u) ? -1 : 1; const int sy = (oct & 2u) ? -1 : 1; const int sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u; const uint f_y_up = (sy > 0) ? 2u : 3u; const uint f_z_up = (sz > 0) ? 4u : 5u;\n"
"    const df64 il_ghost = df64(p.il_ghost_hi, p.il_ghost_lo);\n"
"    if (idx < p.jbar * p.kbar) {\n"
"        const uint uy = idx % p.jbar; const uint uz = idx / p.jbar;\n"
"        const uint ix = (sx > 0) ? 0u : (p.ibar - 1u); const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy); const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const int iw = cell_wall[6u * (ix + p.ibar * (iy + p.jbar * iz)) + f_x_up];\n"
"        df64 val = il_ghost; if (iw != 0 && uint(abs(iw)) <= p.n_ext_wall) val = wall_emit[uint(abs(iw)) - 1u];\n"
"        il_xf[p.xf_off[oct] + a_loc + m_oct * (uy + p.jbar * uz)] = val;\n"
"    }\n"
"    if (idx < p.ibar * p.kbar) {\n"
"        const uint ux = idx % p.ibar; const uint uz = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux); const uint iy = (sy > 0) ? 0u : (p.jbar - 1u); const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);\n"
"        const int iw = cell_wall[6u * (ix + p.ibar * (iy + p.jbar * iz)) + f_y_up];\n"
"        df64 val = il_ghost; if (iw != 0 && uint(abs(iw)) <= p.n_ext_wall) val = wall_emit[uint(abs(iw)) - 1u];\n"
"        il_yf[p.yf_off[oct] + a_loc + m_oct * (ux + p.ibar * uz)] = val;\n"
"    }\n"
"    if (idx < p.ibar * p.jbar) {\n"
"        const uint ux = idx % p.ibar; const uint uy = idx / p.ibar;\n"
"        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux); const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy); const uint iz = (sz > 0) ? 0u : (p.kbar - 1u);\n"
"        const int iw = cell_wall[6u * (ix + p.ibar * (iy + p.jbar * iz)) + f_z_up];\n"
"        df64 val = il_ghost; if (iw != 0 && uint(abs(iw)) <= p.n_ext_wall) val = wall_emit[uint(abs(iw)) - 1u];\n"
"        il_zf[p.zf_off[oct] + a_loc + m_oct * (ux + p.ibar * uy)] = val;\n"
"    }\n"
"}\n"
"kernel void fvdom_sweep_fp32(constant FvdomParams& p [[buffer(0)]], device const uint4* all_tiles [[buffer(1)]],\n"
"    device const AngleDataFP32* angles [[buffer(2)]], device const float* extcoe [[buffer(3)]],\n"
"    device const float* rte_source [[buffer(4)]], device const float* grid_m [[buffer(5)]],\n"
"    device const uchar* cell_solid [[buffer(6)]], device const int* cell_wall [[buffer(7)]],\n"
"    device const float* wall_emit [[buffer(8)]], device const float* ew_ab [[buffer(9)]],\n"
"    device float* il_xf [[buffer(10)]], device float* il_yf [[buffer(11)]], device float* il_zf [[buffer(12)]],\n"
"    device float* uiid_sg [[buffer(13)]], device float* wall_il_cap [[buffer(14)]], constant uint2& diag_info [[buffer(15)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
"    const uint tile_idx = tgid.x; const uint sg_idx = tgid.y; const uint oct = tgid.z;\n"
"    if (tile_idx >= diag_info.y || oct >= 8u) return;\n"
"    const uint m_oct = p.oct_cnt[oct]; const uint a_loc = sg_idx * 32u + tid; if (sg_idx * 32u >= m_oct) return;\n"
"    const uint4 tile = all_tiles[diag_info.x + tile_idx];\n"
"    const uint ux0 = tile.x * 4u, uy0 = tile.y * 4u, uz0 = tile.z * 4u;\n"
"    const uint lx_end = min(4u, p.ibar - ux0), ly_end = min(4u, p.jbar - uy0), lz_end = min(4u, p.kbar - uz0);\n"
"    const bool active = (a_loc < m_oct);\n"
"    AngleDataFP32 ang; if (active) ang = angles[p.oct_off[oct] + a_loc];\n"
"    else { ang.adlx=0; ang.adly=0; ang.adlz=0; ang.rdlx=0; ang.rdly=0; ang.rdlz=0; ang.rsa=1; ang.src_fac=0; ang.w=0; ang.orig_a=0; }\n"
"    const int sx = (oct & 1u) ? -1 : 1, sy = (oct & 2u) ? -1 : 1, sz = (oct & 4u) ? -1 : 1;\n"
"    const uint f_x_up = (sx > 0) ? 0u : 1u, f_x_dn = (sx > 0) ? 1u : 0u;\n"
"    const uint f_y_up = (sy > 0) ? 2u : 3u, f_y_dn = (sy > 0) ? 3u : 2u;\n"
"    const uint f_z_up = (sz > 0) ? 4u : 5u, f_z_dn = (sz > 0) ? 5u : 4u;\n"
"    const uint rdx_off = p.ibar, dy_off = 2u*p.ibar, rdy_off = dy_off+p.jbar, dz_off = rdy_off+p.jbar, rdz_off = dz_off+p.kbar;\n"
"    const uint ew_b_off = p.n_ew + 1u; const uint uiid_base = (oct * p.n_simd_max + sg_idx) * (p.ibar * p.jbar * p.kbar);\n"
"    float yf_reg[4][4], zf_reg[4][4], xu_reg[4][4];\n"
"    if (active) {\n"
"        for (uint lz=0; lz<lz_end; ++lz) { const uint uz = uz0+lz;\n"
"            for (uint ly=0; ly<ly_end; ++ly) xu_reg[lz][ly] = il_xf[p.xf_off[oct] + a_loc + m_oct * ((uy0+ly) + p.jbar * uz)];\n"
"            for (uint lx=0; lx<lx_end; ++lx) yf_reg[lz][lx] = il_yf[p.yf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * uz)];\n"
"        }\n"
"        for (uint ly=0; ly<ly_end; ++ly) for (uint lx=0; lx<lx_end; ++lx)\n"
"            zf_reg[ly][lx] = il_zf[p.zf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * (uy0+ly))];\n"
"    }\n"
"    for (uint lz=0; lz<lz_end; ++lz) { const uint uz=uz0+lz, iz=(sz>0)?uz:(p.kbar-1u-uz);\n"
"        const float dz_k=grid_m[dz_off+iz], rdz_k=grid_m[rdz_off+iz], ayz_z=ang.adlz*rdz_k, cz_k=dz_k*ang.rdlz;\n"
"        for (uint ly=0; ly<ly_end; ++ly) { const uint uy=uy0+ly, iy=(sy>0)?uy:(p.jbar-1u-uy);\n"
"            const float dy_j=grid_m[dy_off+iy], rdy_j=grid_m[rdy_off+iy], ayz_y=ang.adly*rdy_j, cy_j=dy_j*ang.rdly;\n"
"            float xu = active ? xu_reg[lz][ly] : 0.0f;\n"
"            for (uint lx=0; lx<lx_end; ++lx) { const uint ux=ux0+lx, ix=(sx>0)?ux:(p.ibar-1u-ux), c=ix+p.ibar*(iy+p.jbar*iz);\n"
"                const bool is_solid = (cell_solid[c] != 0u);\n"
"                float ilc = p.il_ghost_hi, xd = ilc, yd = ilc, zd = ilc;\n"
"                float yu = active ? yf_reg[lz][lx] : 0.0f, zu = active ? zf_reg[ly][lx] : 0.0f;\n"
"                if (!is_solid && active) {\n"
"                    const float dx_i=grid_m[ix], rdx_i=grid_m[rdx_off+ix], kap=extcoe[c], src=rte_source[c];\n"
"                    if (p.has_internal_walls != 0u) {\n"
"                        const int iwx=cell_wall[6u*c+f_x_up], iwy=cell_wall[6u*c+f_y_up], iwz=cell_wall[6u*c+f_z_up];\n"
"                        if (iwx != 0 && uint(abs(iwx)) > p.n_ext_wall) xu = wall_emit[uint(abs(iwx)) - 1u];\n"
"                        if (iwy != 0 && uint(abs(iwy)) > p.n_ext_wall) yu = wall_emit[uint(abs(iwy)) - 1u];\n"
"                        if (iwz != 0 && uint(abs(iwz)) > p.n_ext_wall) zu = wall_emit[uint(abs(iwz)) - 1u];\n"
"                    }\n"
"                    const float ax_i = ang.adlx * rdx_i;\n"
"                    if (p.rad_diff_scheme == 1u) {\n"
"                        const float rap = 1.0f / (ax_i + ayz_y + ayz_z + kap * ang.rsa);\n"
"                        ilc = max(0.0f, rap * (ayz_y*yu + ayz_z*zu + ang.src_fac*src + ax_i*xu));\n"
"                        xd = ilc; yd = ilc; zd = ilc;\n"
"                    } else {\n"
"                        float fx=2.0f, fy=2.0f, fz=2.0f;\n"
"                        if (p.rad_diff_scheme == 3u && kap > p.two_eps) {\n"
"                            const float cx_i=dx_i*ang.rdlx, fx_arg=min(kap*cx_i, p.f_exp_weight_max); const uint itx=min(uint(fx_arg), p.n_ew);\n"
"                            fx = ew_ab[itx] + fx_arg * ew_ab[ew_b_off + itx];\n"
"                            if (kap*cx_i >= p.f_exp_weight_max) { const float t=kap*cx_i/p.rdtau_exp_weight; fx=t/(t-1.0f); }\n"
"                            const float fy_arg=min(kap*cy_j, p.f_exp_weight_max); const uint ity=min(uint(fy_arg), p.n_ew);\n"
"                            fy = ew_ab[ity] + fy_arg * ew_ab[ew_b_off + ity];\n"
"                            if (kap*cy_j >= p.f_exp_weight_max) { const float t=kap*cy_j/p.rdtau_exp_weight; fy=t/(t-1.0f); }\n"
"                            const float fz_arg=min(kap*cz_k, p.f_exp_weight_max); const uint itz=min(uint(fz_arg), p.n_ew);\n"
"                            fz = ew_ab[itz] + fz_arg * ew_ab[ew_b_off + itz];\n"
"                            if (kap*cz_k >= p.f_exp_weight_max) { const float t=kap*cz_k/p.rdtau_exp_weight; fz=t/(t-1.0f); }\n"
"                        }\n"
"                        const float bx=ax_i*fx, by=ayz_y*fy, bz=ayz_z*fz, rap=1.0f/(bx+by+bz+kap*ang.rsa);\n"
"                        ilc = rap * (by*yu + bz*zu + ang.src_fac*src + bx*xu);\n"
"                        xd = fx*ilc - (fx-1.0f)*xu; yd = fy*ilc - (fy-1.0f)*yu; zd = fz*ilc - (fz-1.0f)*zu;\n"
"                        if (min(min(ilc, xd), min(yd, zd)) < 0.0f) {\n"
"                            float ilv = max(0.0f, ilc);\n"
"                            xd=fx*ilv-(fx-1.0f)*xu; yd=fy*ilv-(fy-1.0f)*yu; zd=fz*ilv-(fz-1.0f)*zu;\n"
"                            bool mx=false, my=false, mz=false; float fxd=fx, fyd=fy, fzd=fz;\n"
"                            const float vc=dx_i*dy_j*dz_k, ax=dy_j*dz_k*ang.adlx, ay=dx_i*dz_k*ang.adly, az=dx_i*dy_j*ang.adlz;\n"
"                            for (int iter=0; iter<3; ++iter) { bool nn=false;\n"
"                                if (!mx && xd<0.0f){mx=true;nn=true;} if (!my && yd<0.0f){my=true;nn=true;} if (!mz && zd<0.0f){mz=true;nn=true;}\n"
"                                if (!nn) break;\n"
"                                if (mx){xd=0;fx=1;fxd=0;} if (my){yd=0;fy=1;fyd=0;} if (mz){zd=0;fz=1;fzd=0;}\n"
"                                const float asum=ax*fxd+ay*fyd+az*fzd, aius=ax*fx*xu+ay*fy*yu+az*fz*zu;\n"
"                                ilv = max(0.0f, (aius + vc*ang.src_fac*src)/(asum + kap*vc*ang.rsa));\n"
"                                if (!mx) xd=fx*ilv-(fx-1.0f)*xu; if (!my) yd=fy*ilv-(fy-1.0f)*yu; if (!mz) zd=fz*ilv-(fz-1.0f)*zu;\n"
"                            } ilc = ilv;\n"
"                        }\n"
"                    }\n"
"                    if (p.has_internal_walls != 0u || ux == p.ibar - 1u) { const int iw=cell_wall[6u*c+f_x_dn]; if (iw!=0) wall_il_cap[ang.orig_a+p.na*(uint(abs(iw))-1u)] = (iw<0||p.rad_diff_scheme==1u)?ilc:xd; }\n"
"                    if (p.has_internal_walls != 0u || uy == p.jbar - 1u) { const int iw=cell_wall[6u*c+f_y_dn]; if (iw!=0) wall_il_cap[ang.orig_a+p.na*(uint(abs(iw))-1u)] = (iw<0||p.rad_diff_scheme==1u)?ilc:yd; }\n"
"                    if (p.has_internal_walls != 0u || uz == p.kbar - 1u) { const int iw=cell_wall[6u*c+f_z_dn]; if (iw!=0) wall_il_cap[ang.orig_a+p.na*(uint(abs(iw))-1u)] = (iw<0||p.rad_diff_scheme==1u)?ilc:zd; }\n"
"                }\n"
"                const float g_simd = simd_sum(active ? (ang.w * ilc) : 0.0f);\n"
"                if (lane == 0u) uiid_sg[uiid_base + c] = g_simd;\n"
"                if (active) { xu = xd; yf_reg[lz][lx] = yd; zf_reg[ly][lx] = zd; }\n"
"            }\n"
"            if (active) xu_reg[lz][ly] = xu;\n"
"        }\n"
"    }\n"
"    if (active) {\n"
"        for (uint lz=0; lz<lz_end; ++lz) { const uint uz = uz0+lz;\n"
"            for (uint ly=0; ly<ly_end; ++ly) il_xf[p.xf_off[oct] + a_loc + m_oct * ((uy0+ly) + p.jbar * uz)] = xu_reg[lz][ly];\n"
"            for (uint lx=0; lx<lx_end; ++lx) il_yf[p.yf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * uz)] = yf_reg[lz][lx];\n"
"        }\n"
"        for (uint ly=0; ly<ly_end; ++ly) for (uint lx=0; lx<lx_end; ++lx)\n"
"            il_zf[p.zf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * (uy0+ly))] = zf_reg[ly][lx];\n"
"    }\n"
"}\n"
"kernel void fvdom_sweep_df64(constant FvdomParams& p [[buffer(0)]], device const uint4* all_tiles [[buffer(1)]],\n"
"    device const AngleDataDF64* angles [[buffer(2)]], device const df64* extcoe [[buffer(3)]],\n"
"    device const df64* rte_source [[buffer(4)]], device const df64* grid_m [[buffer(5)]],\n"
"    device const uchar* cell_solid [[buffer(6)]], device const int* cell_wall [[buffer(7)]],\n"
"    device const df64* wall_emit [[buffer(8)]], device const df64* ew_ab [[buffer(9)]],\n"
"    device df64* il_xf [[buffer(10)]], device df64* il_yf [[buffer(11)]], device df64* il_zf [[buffer(12)]],\n"
"    device df64* uiid_sg [[buffer(13)]], device df64* wall_il_cap [[buffer(14)]], constant uint2& diag_info [[buffer(15)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
"    const uint tile_idx = tgid.x; const uint sg_idx = tgid.y; const uint oct = tgid.z;\n"
"    if (tile_idx >= diag_info.y || oct >= 8u) return;\n"
"    const uint m_oct = p.oct_cnt[oct]; const uint a_loc = sg_idx * 32u + tid; if (sg_idx * 32u >= m_oct) return;\n"
"    const uint4 tile = all_tiles[diag_info.x + tile_idx];\n"
"    const uint ux0=tile.x*4u, uy0=tile.y*4u, uz0=tile.z*4u;\n"
"    const uint lx_end=min(4u, p.ibar-ux0), ly_end=min(4u, p.jbar-uy0), lz_end=min(4u, p.kbar-uz0);\n"
"    const bool active = (a_loc < m_oct);\n"
"    AngleDataDF64 ang; if (active) ang = angles[p.oct_off[oct] + a_loc];\n"
"    else { df64 z=df64(0,0); ang.adlx=z;ang.adly=z;ang.adlz=z;ang.rdlx=z;ang.rdly=z;ang.rdlz=z;ang.rsa=df64(1,0);ang.src_fac=z;ang.w=z;ang.orig_a=0; }\n"
"    const int sx=(oct&1u)?-1:1, sy=(oct&2u)?-1:1, sz=(oct&4u)?-1:1;\n"
"    const uint f_x_up=(sx>0)?0u:1u, f_x_dn=(sx>0)?1u:0u, f_y_up=(sy>0)?2u:3u, f_y_dn=(sy>0)?3u:2u, f_z_up=(sz>0)?4u:5u, f_z_dn=(sz>0)?5u:4u;\n"
"    const uint rdx_off=p.ibar, dy_off=2u*p.ibar, rdy_off=dy_off+p.jbar, dz_off=rdy_off+p.jbar, rdz_off=dz_off+p.kbar;\n"
"    const uint ew_b_off=p.n_ew+1u, uiid_base=(oct*p.n_simd_max+sg_idx)*(p.ibar*p.jbar*p.kbar);\n"
"    const df64 il_ghost=df64(p.il_ghost_hi, p.il_ghost_lo), one_df=df64(1.0f,0.0f), two_df=df64(2.0f,0.0f);\n"
"    df64 yf_reg[4][4], zf_reg[4][4], xu_reg[4][4];\n"
"    if (active) {\n"
"        for (uint lz=0; lz<lz_end; ++lz) { const uint uz = uz0+lz;\n"
"            for (uint ly=0; ly<ly_end; ++ly) xu_reg[lz][ly] = il_xf[p.xf_off[oct] + a_loc + m_oct * ((uy0+ly) + p.jbar * uz)];\n"
"            for (uint lx=0; lx<lx_end; ++lx) yf_reg[lz][lx] = il_yf[p.yf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * uz)];\n"
"        }\n"
"        for (uint ly=0; ly<ly_end; ++ly) for (uint lx=0; lx<lx_end; ++lx)\n"
"            zf_reg[ly][lx] = il_zf[p.zf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * (uy0+ly))];\n"
"    }\n"
"    for (uint lz=0; lz<lz_end; ++lz) { const uint uz=uz0+lz, iz=(sz>0)?uz:(p.kbar-1u-uz);\n"
"        const df64 dz_k=grid_m[dz_off+iz], rdz_k=grid_m[rdz_off+iz], ayz_z=df_mul(ang.adlz, rdz_k), cz_k=df_mul(dz_k, ang.rdlz);\n"
"        for (uint ly=0; ly<ly_end; ++ly) { const uint uy=uy0+ly, iy=(sy>0)?uy:(p.jbar-1u-uy);\n"
"            const df64 dy_j=grid_m[dy_off+iy], rdy_j=grid_m[rdy_off+iy], ayz_y=df_mul(ang.adly, rdy_j), cy_j=df_mul(dy_j, ang.rdly);\n"
"            df64 xu = active ? xu_reg[lz][ly] : df64(0.0f, 0.0f);\n"
"            for (uint lx=0; lx<lx_end; ++lx) { const uint ux=ux0+lx, ix=(sx>0)?ux:(p.ibar-1u-ux), c=ix+p.ibar*(iy+p.jbar*iz);\n"
"                const bool is_solid = (cell_solid[c] != 0u);\n"
"                df64 ilc=il_ghost, xd=ilc, yd=ilc, zd=ilc;\n"
"                df64 yu = active ? yf_reg[lz][lx] : df64(0,0), zu = active ? zf_reg[ly][lx] : df64(0,0);\n"
"                if (!is_solid && active) {\n"
"                    const df64 dx_i=grid_m[ix], rdx_i=grid_m[rdx_off+ix], kap=extcoe[c], src=rte_source[c];\n"
"                    if (p.has_internal_walls != 0u) {\n"
"                        const int iwx=cell_wall[6u*c+f_x_up], iwy=cell_wall[6u*c+f_y_up], iwz=cell_wall[6u*c+f_z_up];\n"
"                        if (iwx != 0 && uint(abs(iwx)) > p.n_ext_wall) xu = wall_emit[uint(abs(iwx)) - 1u];\n"
"                        if (iwy != 0 && uint(abs(iwy)) > p.n_ext_wall) yu = wall_emit[uint(abs(iwy)) - 1u];\n"
"                        if (iwz != 0 && uint(abs(iwz)) > p.n_ext_wall) zu = wall_emit[uint(abs(iwz)) - 1u];\n"
"                    }\n"
"                    const df64 ax_i = df_mul(ang.adlx, rdx_i);\n"
"                    if (p.rad_diff_scheme == 1u) {\n"
"                        const df64 denom=df_add(df_add(ax_i, ayz_y), df_add(ayz_z, df_mul(kap, ang.rsa)));\n"
"                        const df64 num=df_add(df_add(df_mul(ayz_y,yu), df_mul(ayz_z,zu)), df_add(df_mul(ang.src_fac,src), df_mul(ax_i,xu)));\n"
"                        ilc=df_max0(df_div(num, denom)); xd=ilc; yd=ilc; zd=ilc;\n"
"                    } else {\n"
"                        df64 fx=two_df, fy=two_df, fz=two_df;\n"
"                        if (p.rad_diff_scheme == 3u && kap.x > p.two_eps) {\n"
"                            const df64 cx_i=df_mul(dx_i, ang.rdlx), kx=df_mul(kap, cx_i);\n"
"                            if (kx.x >= p.f_exp_weight_max) { const df64 t=df_div(kx, df64(p.rdtau_exp_weight,0)); fx=df_div(t, df_sub(t,one_df)); }\n"
"                            else { const uint it=min(uint(kx.x), p.n_ew); fx=df_add(ew_ab[it], df_mul(kx, ew_ab[ew_b_off+it])); }\n"
"                            const df64 ky=df_mul(kap, cy_j);\n"
"                            if (ky.x >= p.f_exp_weight_max) { const df64 t=df_div(ky, df64(p.rdtau_exp_weight,0)); fy=df_div(t, df_sub(t,one_df)); }\n"
"                            else { const uint it=min(uint(ky.x), p.n_ew); fy=df_add(ew_ab[it], df_mul(ky, ew_ab[ew_b_off+it])); }\n"
"                            const df64 kz=df_mul(kap, cz_k);\n"
"                            if (kz.x >= p.f_exp_weight_max) { const df64 t=df_div(kz, df64(p.rdtau_exp_weight,0)); fz=df_div(t, df_sub(t,one_df)); }\n"
"                            else { const uint it=min(uint(kz.x), p.n_ew); fz=df_add(ew_ab[it], df_mul(kz, ew_ab[ew_b_off+it])); }\n"
"                        }\n"
"                        const df64 bx=df_mul(ax_i,fx), by=df_mul(ayz_y,fy), bz=df_mul(ayz_z,fz);\n"
"                        const df64 denom=df_add(df_add(bx,by), df_add(bz, df_mul(kap,ang.rsa)));\n"
"                        const df64 num=df_add(df_add(df_mul(by,yu), df_mul(bz,zu)), df_add(df_mul(ang.src_fac,src), df_mul(bx,xu)));\n"
"                        ilc=df_div(num, denom);\n"
"                        xd=df_sub(df_mul(fx,ilc), df_mul(df_sub(fx,one_df),xu));\n"
"                        yd=df_sub(df_mul(fy,ilc), df_mul(df_sub(fy,one_df),yu));\n"
"                        zd=df_sub(df_mul(fz,ilc), df_mul(df_sub(fz,one_df),zu));\n"
"                        if (df_lt0(ilc) || df_lt0(xd) || df_lt0(yd) || df_lt0(zd)) {\n"
"                            df64 ilv=df_max0(ilc);\n"
"                            xd=df_sub(df_mul(fx,ilv), df_mul(df_sub(fx,one_df),xu));\n"
"                            yd=df_sub(df_mul(fy,ilv), df_mul(df_sub(fy,one_df),yu));\n"
"                            zd=df_sub(df_mul(fz,ilv), df_mul(df_sub(fz,one_df),zu));\n"
"                            bool mx=false, my=false, mz=false; df64 fxd=fx, fyd=fy, fzd=fz;\n"
"                            const df64 vc=df_mul(df_mul(dx_i,dy_j),dz_k), ax=df_mul(df_mul(dy_j,dz_k),ang.adlx),\n"
"                                       ay=df_mul(df_mul(dx_i,dz_k),ang.adly), az=df_mul(df_mul(dx_i,dy_j),ang.adlz);\n"
"                            for (int iter=0; iter<3; ++iter) { bool nn=false;\n"
"                                if (!mx && df_lt0(xd)){mx=true;nn=true;} if (!my && df_lt0(yd)){my=true;nn=true;} if (!mz && df_lt0(zd)){mz=true;nn=true;}\n"
"                                if (!nn) break;\n"
"                                if (mx){xd=df64(0,0);fx=one_df;fxd=df64(0,0);} if (my){yd=df64(0,0);fy=one_df;fyd=df64(0,0);} if (mz){zd=df64(0,0);fz=one_df;fzd=df64(0,0);}\n"
"                                const df64 asum=df_add(df_add(df_mul(ax,fxd),df_mul(ay,fyd)),df_mul(az,fzd));\n"
"                                const df64 aius=df_add(df_add(df_mul(df_mul(ax,fx),xu),df_mul(df_mul(ay,fy),yu)),df_mul(df_mul(az,fz),zu));\n"
"                                ilv=df_max0(df_div(df_add(aius, df_mul(df_mul(vc,ang.src_fac),src)), df_add(asum, df_mul(df_mul(kap,vc),ang.rsa))));\n"
"                                if (!mx) xd=df_sub(df_mul(fx,ilv), df_mul(df_sub(fx,one_df),xu));\n"
"                                if (!my) yd=df_sub(df_mul(fy,ilv), df_mul(df_sub(fy,one_df),yu));\n"
"                                if (!mz) zd=df_sub(df_mul(fz,ilv), df_mul(df_sub(fz,one_df),zu));\n"
"                            } ilc = ilv;\n"
"                        }\n"
"                    }\n"
"                    if (p.has_internal_walls != 0u || ux == p.ibar - 1u) { const int iw=cell_wall[6u*c+f_x_dn]; if (iw!=0) wall_il_cap[ang.orig_a+p.na*(uint(abs(iw))-1u)] = (iw<0||p.rad_diff_scheme==1u)?ilc:xd; }\n"
"                    if (p.has_internal_walls != 0u || uy == p.jbar - 1u) { const int iw=cell_wall[6u*c+f_y_dn]; if (iw!=0) wall_il_cap[ang.orig_a+p.na*(uint(abs(iw))-1u)] = (iw<0||p.rad_diff_scheme==1u)?ilc:yd; }\n"
"                    if (p.has_internal_walls != 0u || uz == p.kbar - 1u) { const int iw=cell_wall[6u*c+f_z_dn]; if (iw!=0) wall_il_cap[ang.orig_a+p.na*(uint(abs(iw))-1u)] = (iw<0||p.rad_diff_scheme==1u)?ilc:zd; }\n"
"                }\n"
"                df64 acc = active ? df_mul(ang.w, ilc) : df64(0.0f, 0.0f);\n"
"                for (ushort offset=16u; offset>0u; offset>>=1u) acc = df_add(acc, df64(simd_shuffle_down(acc.x, offset), simd_shuffle_down(acc.y, offset)));\n"
"                if (lane == 0u) uiid_sg[uiid_base + c] = acc;\n"
"                if (active) { xu = xd; yf_reg[lz][lx] = yd; zf_reg[ly][lx] = zd; }\n"
"            }\n"
"            if (active) xu_reg[lz][ly] = xu;\n"
"        }\n"
"    }\n"
"    if (active) {\n"
"        for (uint lz=0; lz<lz_end; ++lz) { const uint uz = uz0+lz;\n"
"            for (uint ly=0; ly<ly_end; ++ly) il_xf[p.xf_off[oct] + a_loc + m_oct * ((uy0+ly) + p.jbar * uz)] = xu_reg[lz][ly];\n"
"            for (uint lx=0; lx<lx_end; ++lx) il_yf[p.yf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * uz)] = yf_reg[lz][lx];\n"
"        }\n"
"        for (uint ly=0; ly<ly_end; ++ly) for (uint lx=0; lx<lx_end; ++lx)\n"
"            il_zf[p.zf_off[oct] + a_loc + m_oct * ((ux0+lx) + p.ibar * (uy0+ly))] = zf_reg[ly][lx];\n"
"    }\n"
"}\n"
"kernel void fvdom_reduce_uiid_fp32(constant FvdomParams& p [[buffer(0)]], device const float* uiid_sg [[buffer(1)]],\n"
"    device float* uiid_out [[buffer(2)]], uint c [[thread_position_in_grid]]) {\n"
"    const uint ncells = p.ibar * p.jbar * p.kbar; if (c >= ncells) return;\n"
"    float sum = 0.0f;\n"
"    for (uint oct=0u; oct<8u; ++oct) { const uint n_sg=(p.oct_cnt[oct]+31u)/32u, ob=oct*p.n_simd_max;\n"
"        for (uint sg=0u; sg<n_sg; ++sg) sum += uiid_sg[(ob+sg)*ncells + c]; }\n"
"    uiid_out[c] = sum;\n"
"}\n"
"kernel void fvdom_reduce_uiid_df64(constant FvdomParams& p [[buffer(0)]], device const df64* uiid_sg [[buffer(1)]],\n"
"    device df64* uiid_out [[buffer(2)]], uint c [[thread_position_in_grid]]) {\n"
"    const uint ncells = p.ibar * p.jbar * p.kbar; if (c >= ncells) return;\n"
"    df64 sum = df64(0.0f, 0.0f);\n"
"    for (uint oct=0u; oct<8u; ++oct) { const uint n_sg=(p.oct_cnt[oct]+31u)/32u, ob=oct*p.n_simd_max;\n"
"        for (uint sg=0u; sg<n_sg; ++sg) sum = df_add(sum, uiid_sg[(ob+sg)*ncells + c]); }\n"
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
    opts.fastMathEnabled = NO;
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
                !g_pso_sweep_df64 || !g_pso_red_fp32 || !g_pso_red_df64) {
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
    if (!g_ready || ibar <= 0 || jbar <= 0 || kbar <= 0 || na <= 0) return 0;

    int ok = 0;
    fenv_t saved_fenv;
    fegetenv(&saved_fenv);
    fesetenv(FE_DFL_ENV);

    @autoreleasepool {
        do {
            uint32_t u_i = (uint32_t)ibar;
            uint32_t u_j = (uint32_t)jbar;
            uint32_t u_k = (uint32_t)kbar;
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
            uint32_t max_oct_cnt = 1u;
            uint32_t xf_acc = 0u, yf_acc = 0u, zf_acc = 0u;
            uint32_t jk = u_j * u_k, ik = u_i * u_k, ij = u_i * u_j;
            for (int o = 0; o < 8; ++o) {
                p.oct_off[o] = (uint32_t)oct_off[o];
                p.oct_cnt[o] = (uint32_t)oct_cnt[o];
                p.xf_off[o] = xf_acc;
                p.yf_off[o] = yf_acc;
                p.zf_off[o] = zf_acc;
                xf_acc += p.oct_cnt[o] * jk;
                yf_acc += p.oct_cnt[o] * ik;
                zf_acc += p.oct_cnt[o] * ij;
                if (p.oct_cnt[o] > max_oct_cnt) max_oct_cnt = p.oct_cnt[o];
                uint32_t nsg = (p.oct_cnt[o] + 31u) / 32u;
                if (nsg > n_simd_max) n_simd_max = nsg;
            }
            p.n_simd_max = n_simd_max;
            p.n_uiid_sg = 8u * n_simd_max;

            size_t elem_sz = fp32_mode ? sizeof(float) : (2u * sizeof(float));
            size_t ncells = (size_t)u_i * (size_t)u_j * (size_t)u_k;
            if (!get_buffer_internal(FDS_BUF_XF, (size_t)xf_acc * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_YF, (size_t)yf_acc * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_ZF, (size_t)zf_acc * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_UIID_SG, (size_t)p.n_uiid_sg * ncells * elem_sz)) break;
            if (!get_buffer_internal(FDS_BUF_UIID_OUT, ncells * elem_sz)) break;
            size_t wcap_cnt = (n_wall_tot > 0) ? ((size_t)na * (size_t)n_wall_tot) : 1u;
            if (!get_buffer_internal(FDS_BUF_WCAP, wcap_cnt * elem_sz)) break;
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
            uint32_t max_face = jk;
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
