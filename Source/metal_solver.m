// Source/metal_solver.m
// Apple Silicon Unified-Memory Metal 4 GPU & Accelerate AMX Backend for FDS
// Provides zero-copy MTLResourceStorageModeShared GPU compute pipelines and
// hardware AMX (Accelerate BLAS) solvers via ISO_C_BINDING.

#ifdef WITH_APPLE_SILICON

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <fenv.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FDS_BACKEND_CPU   0
#define FDS_BACKEND_ACCEL 1
#define FDS_BACKEND_METAL 2

#define APPLE_PAGE_ALIGN 16384UL
#define MAX_OCT_ANGLES   32

static int g_backend_mode = FDS_BACKEND_METAL;
static int g_backend_explicit = 0;
static int g_backend_env_checked = 0;
static const char *g_backend_source = "default";
static int g_metal_checked = 0;
static int g_metal_ok = 0;
static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;

// Metal compute pipelines (Phase 1: Poisson + DOM Radiation)
static id<MTLComputePipelineState> g_pso_pois_z_fwd = nil;
static id<MTLComputePipelineState> g_pso_pois_y_fwd_T = nil;
static id<MTLComputePipelineState> g_pso_pois_x_trid = nil;
static id<MTLComputePipelineState> g_pso_pois_x_trid_per = nil;
static id<MTLComputePipelineState> g_pso_pois_y_inv_T = nil;
static id<MTLComputePipelineState> g_pso_pois_z_inv = nil;

static id<MTLComputePipelineState> g_pso_radi_init_oct = nil;
static id<MTLComputePipelineState> g_pso_radi_wall_out = nil;
static id<MTLComputePipelineState> g_pso_radi_slice = nil;
static id<MTLComputePipelineState> g_pso_radi_accum_uiid = nil;
static id<MTLComputePipelineState> g_pso_radi_wall_in = nil;

// Metal compute pipelines (Phase 2: Batched HT1D + Explicit 3D Transport)
static id<MTLComputePipelineState> g_pso_ht1d_cn = nil;
static id<MTLComputePipelineState> g_pso_trans_build_rhoz = nil;
static id<MTLComputePipelineState> g_pso_trans_flux_lim = nil;
static id<MTLComputePipelineState> g_pso_trans_mw_corr = nil;
static id<MTLComputePipelineState> g_pso_divg_diff_props = nil;
static id<MTLComputePipelineState> g_pso_divg_kp_bc = nil;
static id<MTLComputePipelineState> g_pso_divg_fluxes = nil;
static id<MTLComputePipelineState> g_pso_divg_enthalpy_div = nil;
static id<MTLComputePipelineState> g_pso_divg_species_adv_dp = nil;
static id<MTLComputePipelineState> g_pso_velo_mudns_uc = nil;
static id<MTLComputePipelineState> g_pso_velo_uc_bc = nil;
static id<MTLComputePipelineState> g_pso_velo_uc_edges = nil;
static id<MTLComputePipelineState> g_pso_velo_tf_x = nil;
static id<MTLComputePipelineState> g_pso_velo_tf_y = nil;
static id<MTLComputePipelineState> g_pso_velo_tf_z_deardorff = nil;
static id<MTLComputePipelineState> g_pso_velo_vort_stress = nil;
static id<MTLComputePipelineState> g_pso_velo_flux_xyz = nil;

// Embedded Metal Shading Language (MSL) compute kernels compiled at runtime
static NSString *const kFdsMetalShaderSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct PoisParams {\n"
"    uint L;\n"
"    uint M;\n"
"    uint N;\n"
"    uint MN;\n"
"};\n"
"\n"
"// W1(i, j, pz) = sum_k RHS(i, j, k) * UZ(k, pz)\n"
"// Column-major: RHS is (LM x N), UZ is (N x N), W1 is (LM x N)\n"
"kernel void pois_z_fwd(\n"
"    device const float *rhs [[buffer(0)]],\n"
"    device float *w1        [[buffer(1)]],\n"
"    device const float *uz  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint2 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint LM = p.L * p.M;\n"
"    uint ij = gid.x;\n"
"    uint pz = gid.y;\n"
"    if (ij >= LM || pz >= p.N) return;\n"
"    float acc = 0.0f;\n"
"    uint uz_col = pz * p.N;\n"
"    for (uint k = 0; k < p.N; ++k) {\n"
"        acc = fma(rhs[ij + k * LM], uz[uz_col + k], acc);\n"
"    }\n"
"    w1[ij + pz * LM] = acc;\n"
"}\n"
"\n"
"// Forward Y transform + transpose into coalesced line layout:\n"
"// FT(line, i) = sum_j W1(i, j, pz) * UY(j, py), where line = py + pz * M\n"
"kernel void pois_y_fwd_T(\n"
"    device const float *w1  [[buffer(0)]],\n"
"    device float *ft        [[buffer(1)]],\n"
"    device const float *uy  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint3 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint py = gid.x;\n"
"    uint pz = gid.y;\n"
"    uint i  = gid.z;\n"
"    if (py >= p.M || pz >= p.N || i >= p.L) return;\n"
"    uint L = p.L;\n"
"    uint LM = L * p.M;\n"
"    uint base = i + pz * LM;\n"
"    uint uy_col = py * p.M;\n"
"    float acc = 0.0f;\n"
"    for (uint j = 0; j < p.M; ++j) {\n"
"        acc = fma(w1[base + j * L], uy[uy_col + j], acc);\n"
"    }\n"
"    uint line = py + pz * p.M;\n"
"    ft[line + i * p.MN] = acc;\n"
"}\n"
"\n"
"// Coalesced Batched Prefactored Thomas Solver (non-periodic X)\n"
"// Adjacent threads solve adjacent (py, pz) lines at unit stride!\n"
"kernel void pois_x_trid(\n"
"    device float *ft           [[buffer(0)]],\n"
"    device const float *ax     [[buffer(1)]],\n"
"    device const float *cx     [[buffer(2)]],\n"
"    device const float *fctrdT [[buffer(3)]],\n"
"    constant PoisParams &p     [[buffer(4)]],\n"
"    uint line                  [[thread_position_in_grid]])\n"
"{\n"
"    uint MN = p.MN;\n"
"    if (line >= MN) return;\n"
"    uint L = p.L;\n"
"    float prev = ft[line] * fctrdT[line];\n"
"    ft[line] = prev;\n"
"    for (uint i = 1; i < L; ++i) {\n"
"        uint idx = line + i * MN;\n"
"        prev = (ft[idx] - ax[i] * prev) * fctrdT[idx];\n"
"        ft[idx] = prev;\n"
"    }\n"
"    for (int i = (int)L - 2; i >= 0; --i) {\n"
"        uint idx = line + (uint)i * MN;\n"
"        prev = ft[idx] - cx[i] * fctrdT[idx] * prev;\n"
"        ft[idx] = prev;\n"
"    }\n"
"}\n"
"\n"
"// Coalesced Batched Prefactored Periodic X Solver (LBC == 0)\n"
"kernel void pois_x_trid_per(\n"
"    device float *ft           [[buffer(0)]],\n"
"    device const float *ax     [[buffer(1)]],\n"
"    device const float *cx     [[buffer(2)]],\n"
"    device const float *fctrdT [[buffer(3)]],\n"
"    constant PoisParams &p     [[buffer(4)]],\n"
"    uint line                  [[thread_position_in_grid]])\n"
"{\n"
"    uint MN = p.MN;\n"
"    if (line >= MN) return;\n"
"    int L = (int)p.L;\n"
"    int lh = (L + 1) / 2;\n"
"    int lq = (lh - 1) / 2;\n"
"    for (int i = 1; i <= lq; ++i) {\n"
"        uint idx_i    = line + (uint)(i - 1) * MN;\n"
"        uint idx_2lhi = line + (uint)(2 * lh - i - 1) * MN;\n"
"        uint idx_lhi  = line + (uint)(lh - i - 1) * MN;\n"
"        uint idx_lhpi = line + (uint)(lh + i - 1) * MN;\n"
"        float wi    = ft[idx_i]   - ft[idx_2lhi];\n"
"        float wlhi  = ft[idx_lhi] - ft[idx_lhpi];\n"
"        float wlhpi = wlhi + 2.0f * ft[idx_lhpi];\n"
"        float w2lhi = wi   + 2.0f * ft[idx_2lhi];\n"
"        ft[idx_i]    = wlhi;\n"
"        ft[idx_lhi]  = wi;\n"
"        ft[idx_lhpi] = wlhpi;\n"
"        ft[idx_2lhi] = w2lhi;\n"
"    }\n"
"    ft[line + (uint)(lh - 1) * MN] *= 2.0f;\n"
"    if ((L & 1) == 0) ft[line + (uint)(L - 1) * MN] *= 2.0f;\n"
"    if ((lh & 1) == 0) {\n"
"        uint idx1 = line + (uint)(lh / 2 - 1) * MN;\n"
"        uint idx2 = line + (uint)((3 * lh) / 2 - 1) * MN;\n"
"        float t1 = ft[idx1];\n"
"        float t2 = ft[idx2];\n"
"        ft[idx1] = t1 - t2;\n"
"        ft[idx2] = t1 + 2.0f * t2;\n"
"    }\n"
"    float prev = 0.5f * ft[line] * fctrdT[line];\n"
"    ft[line] = prev;\n"
"    for (int i = 1; i < L; ++i) {\n"
"        uint idx = line + (uint)i * MN;\n"
"        prev = (0.5f * ft[idx] - ax[i] * prev) * fctrdT[idx];\n"
"        ft[idx] = prev;\n"
"    }\n"
"    for (int i = L - 2; i >= 0; --i) {\n"
"        uint idx = line + (uint)i * MN;\n"
"        prev = ft[idx] - cx[i] * fctrdT[idx] * prev;\n"
"        ft[idx] = prev;\n"
"    }\n"
"    for (int i = 1; i <= lq; ++i) {\n"
"        uint idx_i    = line + (uint)(i - 1) * MN;\n"
"        uint idx_2lhi = line + (uint)(2 * lh - i - 1) * MN;\n"
"        uint idx_lhi  = line + (uint)(lh - i - 1) * MN;\n"
"        uint idx_lhpi = line + (uint)(lh + i - 1) * MN;\n"
"        float fi    = ft[idx_lhpi] + ft[idx_i];\n"
"        float flhi  = ft[idx_2lhi] + ft[idx_lhi];\n"
"        float f2lhi = 2.0f * ft[idx_2lhi] - flhi;\n"
"        float flhpi = 2.0f * ft[idx_lhpi] - fi;\n"
"        ft[idx_i]    = flhi;\n"
"        ft[idx_lhi]  = fi;\n"
"        ft[idx_lhpi] = flhpi;\n"
"        ft[idx_2lhi] = f2lhi;\n"
"    }\n"
"    if ((lh & 1) == 0) {\n"
"        uint idx1 = line + (uint)(lh / 2 - 1) * MN;\n"
"        uint idx2 = line + (uint)((3 * lh) / 2 - 1) * MN;\n"
"        float t1 = ft[idx1];\n"
"        float t2 = ft[idx2];\n"
"        float v1 = t2 + t1;\n"
"        ft[idx1] = v1;\n"
"        ft[idx2] = 2.0f * t2 - v1;\n"
"    }\n"
"}\n"
"\n"
"// Inverse Y transform from transposed FT(line, i) -> W1(i, j, pz)\n"
"// W1(i, j, pz) = sum_py FT(py + pz*M, i) * UY(j, py)\n"
"kernel void pois_y_inv_T(\n"
"    device const float *ft  [[buffer(0)]],\n"
"    device float *w1        [[buffer(1)]],\n"
"    device const float *uy  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint3 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint i  = gid.x;\n"
"    uint j  = gid.y;\n"
"    uint pz = gid.z;\n"
"    if (i >= p.L || j >= p.M || pz >= p.N) return;\n"
"    uint M = p.M;\n"
"    uint ft_base = pz * M + i * p.MN;\n"
"    float acc = 0.0f;\n"
"    for (uint py = 0; py < M; ++py) {\n"
"        acc = fma(ft[ft_base + py], uy[j + py * M], acc);\n"
"    }\n"
"    w1[i + j * p.L + pz * (p.L * M)] = acc;\n"
"}\n"
"\n"
"// Inverse Z transform: OUT(i, j, k) = sum_pz W1(i, j, pz) * UZ(k, pz)\n"
"kernel void pois_z_inv(\n"
"    device const float *w1  [[buffer(0)]],\n"
"    device float *out_u     [[buffer(1)]],\n"
"    device const float *uz  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint2 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint LM = p.L * p.M;\n"
"    uint ij = gid.x;\n"
"    uint k  = gid.y;\n"
"    if (ij >= LM || k >= p.N) return;\n"
"    float acc = 0.0f;\n"
"    for (uint pz = 0; pz < p.N; ++pz) {\n"
"        acc = fma(w1[ij + pz * LM], uz[k + pz * p.N], acc);\n"
"    }\n"
"    out_u[ij + k * LM] = acc;\n"
"}\n"
"\n"
"// =========================================================================\n"
"// Metal 4 Octant-Fused Wavefront DOM Radiation Kernels (3D Cartesian)\n"
"// =========================================================================\n"
"struct RadiOctParams {\n"
"    uint ibar;\n"
"    uint jbar;\n"
"    uint kbar;\n"
"    uint nx_g;     // ibp1 + 1\n"
"    uint ny_g;     // jbp1 + 1\n"
"    uint nz_g;     // kbp1 + 1\n"
"    uint k_o;      // angles in this octant\n"
"    uint n_walls;\n"
"    uint n_cells_ic;\n"
"    int  istep;\n"
"    int  jstep;\n"
"    int  kstep;\n"
"    float amb_il;\n"
"    float rfpi;\n"
"    float rpi;\n"
"    float weigh_cyl;\n"
"};\n"
"\n"
"struct RadiSliceParams {\n"
"    uint slice_offset;\n"
"    uint slice_len;\n"
"};\n"
"\n"
"kernel void radi_init_oct(\n"
"    device float *il_oct        [[buffer(0)]],\n"
"    device float *cell_ilw_oct  [[buffer(1)]],\n"
"    constant RadiOctParams &p   [[buffer(2)]],\n"
"    uint gid                    [[thread_position_in_grid]])\n"
"{\n"
"    uint total_il = p.nx_g * p.ny_g * p.nz_g * p.k_o;\n"
"    uint total_cw = p.n_cells_ic * 3u * p.k_o;\n"
"    if (gid < total_il) il_oct[gid] = p.amb_il;\n"
"    if (gid < total_cw) cell_ilw_oct[gid] = -1.0e30f;\n"
"}\n"
"\n"
"// Pre-populated boundary intensity injection for all K_O angles in octant\n"
"kernel void radi_wall_out(\n"
"    device float *il_oct              [[buffer(0)]],\n"
"    device float *cell_ilw_oct        [[buffer(1)]],\n"
"    device const int *wall_info       [[buffer(2)]], // 9 ints/wall: btype, ior, ii, jj, kk, iig, jjg, kkg, ic_gas\n"
"    device const float *wall_rad_out  [[buffer(3)]], // k_o floats/wall (precomputed leaving intensity if dln>=0, else -1)\n"
"    constant RadiOctParams &p         [[buffer(4)]],\n"
"    uint2 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint a  = gid.x;\n"
"    uint iw = gid.y;\n"
"    if (a >= p.k_o || iw >= p.n_walls) return;\n"
"    float val = wall_rad_out[iw * p.k_o + a];\n"
"    if (val < -0.5f) return;\n"
"    int bbase = (int)(iw * 9u);\n"
"    int btype = wall_info[bbase + 0];\n"
"    int ior   = wall_info[bbase + 1];\n"
"    int ii    = wall_info[bbase + 2];\n"
"    int jj    = wall_info[bbase + 3];\n"
"    int kk    = wall_info[bbase + 4];\n"
"    int ic    = wall_info[bbase + 8];\n"
"    // btype: 1=OPEN, 2=MIRROR, 3=INTERPOLATED, 4=SOLID\n"
"    if (btype == 4) {\n"
"        if (ic > 0) {\n"
"            uint aior = (uint)(abs(ior) - 1);\n"
"            cell_ilw_oct[((uint)(ic - 1) * 3u + aior) * p.k_o + a] = val;\n"
"        }\n"
"    } else {\n"
"        uint c_idx = (uint)ii + (uint)jj * p.nx_g + (uint)kk * (p.nx_g * p.ny_g);\n"
"        il_oct[c_idx * p.k_o + a] = val;\n"
"    }\n"
"}\n"
"\n"
"// Coalesced diagonal hyperplane wavefront kernel:\n"
"// gid = c_local * k_o + a, so adjacent threads sweep angles a = 0..k_o-1\n"
"// of the same cell at unit stride while sharing cell geometry & extinction!\n"
"kernel void radi_wavefront_slice(\n"
"    device float *il_oct              [[buffer(0)]],\n"
"    device const float *cell_ilw_oct  [[buffer(1)]],\n"
"    device const int *slice_ijk       [[buffer(2)]], // 3 ints per interior cell\n"
"    device const int *cell_index      [[buffer(3)]],\n"
"    device const uchar *cell_solid    [[buffer(4)]],\n"
"    device const float *dx            [[buffer(5)]],\n"
"    device const float *dy            [[buffer(6)]],\n"
"    device const float *dz            [[buffer(7)]],\n"
"    device const float *extcoe        [[buffer(8)]],\n"
"    device const float *rte_src       [[buffer(9)]],\n"
"    device const float4 *ang_params   [[buffer(10)]], // (|dlx|, |dly|, |dlz|, rsa)\n"
"    constant RadiOctParams &p         [[buffer(11)]],\n"
"    constant RadiSliceParams &sp      [[buffer(12)]],\n"
"    uint gid                          [[thread_position_in_grid]])\n"
"{\n"
"    uint total = sp.slice_len * p.k_o;\n"
"    if (gid >= total) return;\n"
"    uint a = gid % p.k_o;\n"
"    uint c = sp.slice_offset + (gid / p.k_o);\n"
"    int i_f = slice_ijk[c * 3u + 0];\n"
"    int j_f = slice_ijk[c * 3u + 1];\n"
"    int k_f = slice_ijk[c * 3u + 2];\n"
"    int I = (p.istep > 0) ? i_f : ((int)p.ibar + 1 - i_f);\n"
"    int J = (p.jstep > 0) ? j_f : ((int)p.jbar + 1 - j_f);\n"
"    int K = (p.kstep > 0) ? k_f : ((int)p.kbar + 1 - k_f);\n"
"\n"
"    uint stride_j = p.nx_g;\n"
"    uint stride_k = p.nx_g * p.ny_g;\n"
"    uint cell_g   = (uint)I + (uint)J * stride_j + (uint)K * stride_k;\n"
"    int ic = cell_index[cell_g];\n"
"    if (ic > 0 && cell_solid[ic] != 0) return;\n"
"\n"
"    uint up_x = (uint)(I - p.istep) + (uint)J * stride_j + (uint)K * stride_k;\n"
"    uint up_y = (uint)I + (uint)(J - p.jstep) * stride_j + (uint)K * stride_k;\n"
"    uint up_z = (uint)I + (uint)J * stride_j + (uint)(K - p.kstep) * stride_k;\n"
"\n"
"    float ilxu = il_oct[up_x * p.k_o + a];\n"
"    float ilyu = il_oct[up_y * p.k_o + a];\n"
"    float ilzu = il_oct[up_z * p.k_o + a];\n"
"    if (ic > 0) {\n"
"        uint cw_base = (uint)(ic - 1) * 3u * p.k_o + a;\n"
"        float wx = cell_ilw_oct[cw_base];\n"
"        float wy = cell_ilw_oct[cw_base + p.k_o];\n"
"        float wz = cell_ilw_oct[cw_base + 2u * p.k_o];\n"
"        if (wx > -1.0e6f) ilxu = wx;\n"
"        if (wy > -1.0e6f) ilyu = wy;\n"
"        if (wz > -1.0e6f) ilzu = wz;\n"
"    }\n"
"\n"
"    float dxi = dx[I];\n"
"    float dyj = dy[J];\n"
"    float dzk = dz[K];\n"
"    float vc  = dxi * dyj * dzk;\n"
"    float4 ap = ang_params[a];\n"
"    float ax  = dyj * dzk * ap.x;\n"
"    float ay  = dxi * dzk * ap.y;\n"
"    float az  = dxi * dyj * ap.z;\n"
"    float rsa = ap.w;\n"
"\n"
"    float a_sum   = ax + ay + az;\n"
"    float aiu_sum = fma(ax, ilxu, fma(ay, ilyu, az * ilzu));\n"
"    float denom   = fma(extcoe[cell_g], vc * rsa, a_sum);\n"
"    float numer   = fma(vc * rsa * p.rfpi, rte_src[cell_g], aiu_sum);\n"
"    float il_new  = max(0.0f, numer / denom);\n"
"    il_oct[cell_g * p.k_o + a] = il_new;\n"
"}\n"
"\n"
"// Race-free accumulation of octant intensities into UIID\n"
"kernel void radi_accum_uiid(\n"
"    device const float *il_oct   [[buffer(0)]],\n"
"    device float *uiid           [[buffer(1)]],\n"
"    device const float4 *ang_p   [[buffer(2)]],\n"
"    constant RadiOctParams &p    [[buffer(3)]],\n"
"    uint cell_g                  [[thread_position_in_grid]])\n"
"{\n"
"    uint total_cells = p.nx_g * p.ny_g * p.nz_g;\n"
"    if (cell_g >= total_cells) return;\n"
"    uint base = cell_g * p.k_o;\n"
"    float sum_u = 0.0f;\n"
"    for (uint a = 0; a < p.k_o; ++a) {\n"
"        sum_u = fma(p.weigh_cyl * ang_p[a].w, il_oct[base + a], sum_u);\n"
"    }\n"
"    uiid[cell_g] += sum_u;\n"
"}\n"
"\n"
"// Gather gas-cell intensities adjacent to walls for incoming flux update\n"
"kernel void radi_wall_in(\n"
"    device const float *il_oct   [[buffer(0)]],\n"
"    device const int *wall_info  [[buffer(1)]],\n"
"    device float *wall_il_gas    [[buffer(2)]], // k_o floats per wall\n"
"    constant RadiOctParams &p    [[buffer(3)]],\n"
"    uint2 gid                    [[thread_position_in_grid]])\n"
"{\n"
"    uint a  = gid.x;\n"
"    uint iw = gid.y;\n"
"    if (a >= p.k_o || iw >= p.n_walls) return;\n"
"    int bbase = (int)(iw * 9u);\n"
"    int iig = wall_info[bbase + 5];\n"
"    int jjg = wall_info[bbase + 6];\n"
"    int kkg = wall_info[bbase + 7];\n"
"    uint c_idx = (uint)iig + (uint)jjg * p.nx_g + (uint)kkg * (p.nx_g * p.ny_g);\n"
"    wall_il_gas[iw * p.k_o + a] = il_oct[c_idx * p.k_o + a];\n"
"}\n";

// Embedded Metal Shading Language (MSL) compute kernels for Phase 2:
// Batched 1D Solid Conduction (HT1D) & Explicit 3D Transport (MASS, DIVG, VELO)
static NSString *const kFdsPhase2ShaderSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"// =========================================================================\n"
"// 1. Batched 1D Solid Wall Conduction (Crank-Nicolson Tridiagonal Solver)\n"
"// =========================================================================\n"
"struct Ht1dParams {\n"
"    uint  n_lines;\n"
"    uint  mat_stride;   // I_MAX_TEMP + 1\n"
"    uint  i_max_temp;\n"
"    uint  radiation;\n"
"    uint  check_substep;\n"
"    uint  wall_inc;\n"
"    float dt_bc;\n"
"    float sigma;\n"
"    float tmp_min;\n"
"    float tmp_max;\n"
"};\n"
"\n"
"kernel void ht1d_crank_nicolson(\n"
"    device float *tmp_all             [[buffer(0)]],\n"
"    device float *dtmp_all            [[buffer(1)]],\n"
"    device float *line_dyn            [[buffer(2)]],  // 16 floats/line\n"
"    device const uint *line_meta      [[buffer(3)]],  // 3 uints/line: surf_slot, tmp_off, backing\n"
"    device const uint *surf_uint      [[buffer(4)]],  // 4 uints/surf: nwp, rdx_off, rdxn_off, node_off\n"
"    device const float *surf_flt      [[buffer(5)]],  // 4 floats/surf: dxf, dxb, delta_tmp_max, time_step_factor\n"
"    device const float *surf_rdx      [[buffer(6)]],\n"
"    device const float *surf_rdxn     [[buffer(7)]],\n"
"    device const float *surf_dxwgt    [[buffer(8)]],\n"
"    device const uint *node_mat_ptr   [[buffer(9)]],\n"
"    device const uint *mat_idx_arr    [[buffer(10)]],\n"
"    device const float *mat_rho_arr   [[buffer(11)]],\n"
"    device const float *mat_vfrac_arr [[buffer(12)]],\n"
"    device const float *mat_k_s       [[buffer(13)]],\n"
"    device const float *mat_c_s       [[buffer(14)]],\n"
"    constant Ht1dParams &p            [[buffer(15)]],\n"
"    uint lid                          [[thread_position_in_grid]])\n"
"{\n"
"    if (lid >= p.n_lines) return;\n"
"    uint surf_slot = line_meta[lid * 3u + 0u];\n"
"    uint tmp_off   = line_meta[lid * 3u + 1u];\n"
"    uint backing   = line_meta[lid * 3u + 2u]; // 0=INSULATED, 1=VOID, 2=EXPOSED\n"
"\n"
"    uint nwp      = surf_uint[surf_slot * 4u + 0u];\n"
"    uint rdx_off  = surf_uint[surf_slot * 4u + 1u];\n"
"    uint rdxn_off = surf_uint[surf_slot * 4u + 2u];\n"
"    uint node_off = surf_uint[surf_slot * 4u + 3u];\n"
"    if (nwp == 0u || nwp > 64u) return;\n"
"\n"
"    float dxf         = surf_flt[surf_slot * 4u + 0u];\n"
"    float dxb         = surf_flt[surf_slot * 4u + 1u];\n"
"    float dtmp_max_sf = surf_flt[surf_slot * 4u + 2u];\n"
"    float ts_factor   = surf_flt[surf_slot * 4u + 3u];\n"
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
"    float tmp_l[66];\n"
"    float dtmp_acc[66];\n"
"    float ks[66];\n"
"    float rcs[64];\n"
"    float aas[64];\n"
"    float bbs[64];\n"
"    float ccs[64];\n"
"    float ddt[64];\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        tmp_l[i] = tmp_all[tmp_off + i];\n"
"        dtmp_acc[i] = 0.0f;\n"
"    }\n"
"\n"
"    float t_sub = 0.0f;\n"
"    float dt_sub = p.dt_bc;\n"
"    uint  n_sub = 1u;\n"
"    uint  max_sub = (uint)max(1, (int)rint(ts_factor * (float)p.wall_inc));\n"
"    float q_con_acc = 0.0f;\n"
"    float q_rad_acc = 0.0f;\n"
"\n"
"    for (uint iter = 0u; iter < max_sub + 4u; ++iter) {\n"
"        // 1. Evaluate temperature-dependent K_S and RHO_C_S\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            int itmp = clamp((int)tmp_l[i], 0, (int)p.i_max_temp - 1);\n"
"            uint m0 = node_mat_ptr[node_off + (i - 1u)];\n"
"            uint m1 = node_mat_ptr[node_off + i];\n"
"            float volsum = 0.0f;\n"
"            float k_val = 0.0f;\n"
"            float rc_val = 0.0f;\n"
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
"            float w = surf_dxwgt[rdxn_off + i];\n"
"            ks[i] = 1.0f / (w / ks[i] + (1.0f - w) / ks[i + 1u]);\n"
"        }\n"
"\n"
"        // 2. Backside HTC\n"
"        float htcb = 0.0f;\n"
"        float tgb  = tmp_gas_b;\n"
"        float qrib = q_rad_in_b;\n"
"        float em_b = emiss_b;\n"
"        float qlb  = q_liq_b;\n"
"        if (backing == 0u) {\n"
"            htcb = 0.0f; qrib = 0.0f; em_b = 0.0f; qlb = 0.0f; tgb = tmp_b;\n"
"        } else if (htcb_in >= 0.0f) {\n"
"            htcb = htcb_in;\n"
"        } else {\n"
"            htcb = 1.31f * pow(fabs(tgb - tmp_b), 1.0f / 3.0f);\n"
"        }\n"
"\n"
"        // 3. Adaptive substep check matching wall.f90:2337-2356\n"
"        if (p.check_substep != 0u) {\n"
"            float q_con_f_cur = htcf * (tmp_g - tmp_f);\n"
"            float q_con_b_cur = htcb * (tgb - tmp_b);\n"
"            float q_net_f = q_con_f_cur;\n"
"            float q_net_b = q_con_b_cur;\n"
"            if (p.radiation != 0u) {\n"
"                float tf2 = tmp_f * tmp_f;\n"
"                float tb2 = tmp_b * tmp_b;\n"
"                q_net_f += q_rad_in - (emiss_f * p.sigma) * tf2 * tf2;\n"
"                q_net_b += qrib     - (em_b    * p.sigma) * tb2 * tb2;\n"
"            }\n"
"            float max_dtmp = 0.0f;\n"
"            if (nwp == 1u) {\n"
"                float d1 = (p.dt_bc / rcs[0]) * (surf_rdx[rdx_off + 1u] * (q_net_f - q_net_b));\n"
"                max_dtmp = fabs(d1);\n"
"            } else {\n"
"                float d1 = (p.dt_bc / rcs[0]) * (surf_rdx[rdx_off + 1u] * (ks[1] * surf_rdxn[rdxn_off + 1u] * (tmp_l[2] - tmp_l[1]) + q_net_f));\n"
"                max_dtmp = max(max_dtmp, fabs(d1));\n"
"                for (uint i = 2u; i < nwp; ++i) {\n"
"                    float di = (p.dt_bc / rcs[i - 1u]) * (surf_rdx[rdx_off + i] * (\n"
"                        ks[i]      * surf_rdxn[rdxn_off + i]      * (tmp_l[i + 1u] - tmp_l[i]) -\n"
"                        ks[i - 1u] * surf_rdxn[rdxn_off + i - 1u] * (tmp_l[i] - tmp_l[i - 1u])));\n"
"                    max_dtmp = max(max_dtmp, fabs(di));\n"
"                }\n"
"                float dn = (p.dt_bc / rcs[nwp - 1u]) * (surf_rdx[rdx_off + nwp] * (\n"
"                    -q_net_b - ks[nwp - 1u] * surf_rdxn[rdxn_off + nwp - 1u] * (tmp_l[nwp] - tmp_l[nwp - 1u])));\n"
"                max_dtmp = max(max_dtmp, fabs(dn));\n"
"            }\n"
"            float ratio = max(1.0e-12f, max_dtmp / dtmp_max_sf);\n"
"            uint n_div = min(max_sub, (uint)max(1, (int)rint(ratio)));\n"
"            dt_sub = min(p.dt_bc - t_sub, p.dt_bc / (float)n_div);\n"
"            dt_sub = max(dt_sub, 1.0e-6f * p.dt_bc);\n"
"        }\n"
"        t_sub += dt_sub;\n"
"\n"
"        // 4. Assemble Crank-Nicolson tridiagonal matrix\n"
"        float kodxf = ks[0] / dxf;\n"
"        float kodxb = ks[nwp] / dxb;\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            float inv_rc = 1.0f / rcs[i - 1u];\n"
"            float rdx_i  = surf_rdx[rdx_off + i];\n"
"            float bb = -0.5f * dt_sub * ks[i - 1u] * surf_rdxn[rdxn_off + i - 1u] * rdx_i * inv_rc;\n"
"            float aa = -0.5f * dt_sub * ks[i]      * surf_rdxn[rdxn_off + i]      * rdx_i * inv_rc;\n"
"            bbs[i - 1u] = bb;\n"
"            aas[i - 1u] = aa;\n"
"            ddt[i - 1u] = 1.0f - aa - bb;\n"
"            ccs[i - 1u] = tmp_l[i] - aa * (tmp_l[i + 1u] - tmp_l[i]) + bb * (tmp_l[i] - tmp_l[i - 1u]);\n"
"        }\n"
"\n"
"        float rfacf, rfacf2, qdxkf;\n"
"        if (p.radiation == 0u) {\n"
"            rfacf  = 0.5f * htcf;\n"
"            rfacf2 = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            qdxkf  = (htcf * tmp_g + q_liq_f) / (kodxf + rfacf);\n"
"        } else {\n"
"            float tf2 = tmp_f * tmp_f;\n"
"            float em_sig_tf3 = (emiss_f * p.sigma) * tf2 * tmp_f;\n"
"            rfacf  = 0.5f * htcf + 2.0f * em_sig_tf3;\n"
"            rfacf2 = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            qdxkf  = (htcf * tmp_g + q_liq_f + q_rad_in + 3.0f * em_sig_tf3 * tmp_f) / (kodxf + rfacf);\n"
"        }\n"
"\n"
"        float rfacb, rfacb2, qdxkb;\n"
"        if (p.radiation == 0u) {\n"
"            rfacb  = 0.5f * htcb;\n"
"            rfacb2 = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            qdxkb  = (htcb * tgb + qlb) / (kodxb + rfacb);\n"
"        } else {\n"
"            float tb2 = tmp_b * tmp_b;\n"
"            float em_sig_tb3 = (em_b * p.sigma) * tb2 * tmp_b;\n"
"            rfacb  = 0.5f * htcb + 2.0f * em_sig_tb3;\n"
"            rfacb2 = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            qdxkb  = (htcb * tgb + qlb + qrib + 3.0f * em_sig_tb3 * tmp_b) / (kodxb + rfacb);\n"
"        }\n"
"\n"
"        ccs[0]        -= bbs[0] * qdxkf;\n"
"        ccs[nwp - 1u] -= aas[nwp - 1u] * qdxkb;\n"
"        ddt[0]        += bbs[0] * rfacf2;\n"
"        ddt[nwp - 1u] += aas[nwp - 1u] * rfacb2;\n"
"\n"
"        // 5. Thomas Tridiagonal Forward + Backward Sweep\n"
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
"        // 6. Update temperatures & fluxes\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            float t_new = clamp(ccs[i - 1u], p.tmp_min, p.tmp_max);\n"
"            dtmp_acc[i] += t_new - tmp_l[i];\n"
"            tmp_l[i] = t_new;\n"
"        }\n"
"        float t0_new = max(p.tmp_min, tmp_l[1] * rfacf2 + qdxkf);\n"
"        dtmp_acc[0] += t0_new - tmp_l[0];\n"
"        tmp_l[0] = t0_new;\n"
"        float tn_new = max(p.tmp_min, tmp_l[nwp] * rfacb2 + qdxkb);\n"
"        dtmp_acc[nwp + 1u] += tn_new - tmp_l[nwp + 1u];\n"
"        tmp_l[nwp + 1u] = tn_new;\n"
"\n"
"        q_con_acc += htcf * dt_sub * (tmp_g - 0.5f * tmp_f);\n"
"        tmp_f_old = tmp_f;\n"
"        tmp_f = 0.5f * (tmp_l[0] + tmp_l[1]);\n"
"        tmp_b = 0.5f * (tmp_l[nwp] + tmp_l[nwp + 1u]);\n"
"        q_con_acc -= 0.5f * htcf * dt_sub * tmp_f;\n"
"        if (p.radiation != 0u) {\n"
"            float tf2 = tmp_f_old * tmp_f_old;\n"
"            float tf3 = tf2 * tmp_f_old;\n"
"            q_rad_acc += dt_sub * (tf3 * tmp_f_old + 2.0f * tf3 * (tmp_f - tmp_f_old));\n"
"        }\n"
"        tmp_f = clamp(tmp_f, p.tmp_min, p.tmp_max);\n"
"        tmp_b = clamp(tmp_b, p.tmp_min, p.tmp_max);\n"
"        if (tmp_f == p.tmp_min || tmp_f == p.tmp_max) tmp_l[0] = 2.0f * tmp_f - tmp_l[1];\n"
"        if (tmp_b == p.tmp_min || tmp_b == p.tmp_max) tmp_l[nwp + 1u] = 2.0f * tmp_b - tmp_l[nwp];\n"
"\n"
"        if (t_sub >= p.dt_bc * (1.0f - 1.0e-5f)) break;\n"
"        n_sub += 1u;\n"
"    }\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        tmp_all[tmp_off + i]  = tmp_l[i];\n"
"        dtmp_all[tmp_off + i] = dtmp_acc[i];\n"
"    }\n"
"    line_dyn[db + 10u] = tmp_f;\n"
"    line_dyn[db + 11u] = tmp_b;\n"
"    line_dyn[db + 12u] = tmp_f_old;\n"
"    line_dyn[db + 13u] = q_con_acc / p.dt_bc;\n"
"    line_dyn[db + 14u] = (p.radiation != 0u) ? ((q_rad_acc / p.dt_bc) * p.sigma * emiss_f) : 0.0f;\n"
"    line_dyn[db + 15u] = (float)n_sub;\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 2. Fused 3-Axis Flux Limiter & Species Scalar Builder (MASS + DIVG)\n"
"// =========================================================================\n"
"struct TransParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;   // ibar+2, jbar+2, kbar+2\n"
"    uint nx_p, ny_p, nz_p;   // ibar+4, jbar+4, kbar+4\n"
"    uint nx_u, ny_v, nz_w;   // ibar+3, jbar+3, kbar+3\n"
"    uint n_total_scalars;\n"
"    uint n_tracked_species;\n"
"    uint n_fields;           // fields to flux-limit\n"
"    uint mw_corr;            // 1 if slot n_total_scalars holds RHO/MW\n"
"    uint limiter;            // 0=CENTRAL, 1=GODUNOV, 2=MINMOD, 3=SUPERBEE, 4=CHARM\n"
"    uint i_max_temp;\n"
"    uint tab_stride;         // I_MAX_TEMP + 1\n"
"    uint sim_mode;           // 0=DNS, 1=LES, 2=VLES/SVLES\n"
"    uint const_gamma;\n"
"    uint check_vn;\n"
"    uint compute_enthalpy;\n"
"    uint do_diff_zerosum;\n"
"    uint n_ext_walls;\n"
"    uint n_cells_ic;\n"
"    uint n_edges;\n"
"    float rsc_t;\n"
"    float rpr_t;\n"
"    float cpopr;\n"
"    float c_deardorff;\n"
"    float tf_w0;\n"
"    float tf_w1;\n"
"    float foth;\n"
"};\n"
"\n"
"inline float eval_flux_limiter(float a, float um1, float u0, float up1, float up2, uint lim) {\n"
"    if (lim == 0u) return 0.5f * (u0 + up1);\n"
"    if (lim == 1u) return (a > 0.0f) ? u0 : up1;\n"
"    float du_loc = up1 - u0;\n"
"    float du_up  = (a > 0.0f) ? (u0 - um1) : (up2 - up1);\n"
"    float b = 0.0f;\n"
"    if (lim == 2u) { // MINMOD\n"
"        float r = clamp(du_up / (du_loc + copysign(1.0e-12f, du_loc)), -1.0e6f, 1.0e6f);\n"
"        b = max(0.0f, min(r, 1.0f));\n"
"        return (a > 0.0f) ? fma(0.5f * b, du_loc, u0) : fma(-0.5f * b, du_loc, up1);\n"
"    } else if (lim == 3u) { // SUPERBEE\n"
"        float r = clamp(du_up / (du_loc + copysign(1.0e-12f, du_loc)), -1.0e6f, 1.0e6f);\n"
"        b = max(0.0f, max(min(2.0f * r, 1.0f), min(r, 2.0f)));\n"
"        return (a > 0.0f) ? fma(0.5f * b, du_loc, u0) : fma(-0.5f * b, du_loc, up1);\n"
"    } else { // CHARM (lim == 4)\n"
"        if (fabs(du_up) > 1.0e-12f) {\n"
"            float r = du_loc / du_up;\n"
"            if (r > 0.0f) {\n"
"                if (r > 1.0e6f) {\n"
"                    b = 3.0f;\n"
"                } else {\n"
"                    float rp1 = r + 1.0f;\n"
"                    b = (r * (3.0f * r + 1.0f)) / (rp1 * rp1);\n"
"                }\n"
"            }\n"
"        }\n"
"        return (a > 0.0f) ? fma(0.5f * b, du_up, u0) : fma(-0.5f * b, du_up, up1);\n"
"    }\n"
"}\n"
"\n"
"// Build RHO*ZZ(:,:,:,0..n_total_scalars-1) and optional RHO/MW in slot n_total_scalars\n"
"kernel void trans_build_rhoz(\n"
"    device const float *rho     [[buffer(0)]],\n"
"    device const float *zz      [[buffer(1)]],\n"
"    device const float *mwr_z   [[buffer(2)]],\n"
"    device float *scalar_pad    [[buffer(3)]],\n"
"    constant TransParams &p     [[buffer(4)]],\n"
"    uint idx                    [[thread_position_in_grid]])\n"
"{\n"
"    uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"    if (idx >= n_pad) return;\n"
"    float r = rho[idx];\n"
"    float rmw = 0.0f;\n"
"    for (uint n = 0u; n < p.n_total_scalars; ++n) {\n"
"        float z = zz[n * n_pad + idx];\n"
"        scalar_pad[n * n_pad + idx] = r * z;\n"
"        if (p.mw_corr != 0u && n < p.n_tracked_species) {\n"
"            rmw = fma(mwr_z[n], z, rmw);\n"
"        }\n"
"    }\n"
"    if (p.mw_corr != 0u) {\n"
"        scalar_pad[p.n_total_scalars * n_pad + idx] = r * rmw;\n"
"    }\n"
"}\n"
"\n"
"// Fused X+Y+Z Flux Limiter across all n_fields in a single GPU pass (with off-wall clamp!)\n"
"kernel void trans_flux_limiter_3d(\n"
"    device const float *u_vel         [[buffer(0)]],\n"
"    device const float *v_vel         [[buffer(1)]],\n"
"    device const float *w_vel         [[buffer(2)]],\n"
"    device const float *sc_pad        [[buffer(3)]],\n"
"    device float *fx                  [[buffer(4)]],\n"
"    device float *fy                  [[buffer(5)]],\n"
"    device float *fz                  [[buffer(6)]],\n"
"    device const uchar *offwall_mask  [[buffer(7)]],\n"
"    constant TransParams &p           [[buffer(8)]],\n"
"    uint3 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint i = gid.x;\n"
"    uint j = gid.y;\n"
"    uint k_tot = p.kbar + 1u;\n"
"    uint s = gid.z / k_tot;\n"
"    uint k = gid.z - s * k_tot;\n"
"    if (i > p.ibar || j > p.jbar || s >= p.n_fields) return;\n"
"\n"
"    uint sJ_p = p.nx_p;\n"
"    uint sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint sJ_g = p.nx_g;\n"
"    uint sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"\n"
"    uint p_base = s * n_pad + (i + 1u) + (j + 1u) * sJ_p + (k + 1u) * sK_p;\n"
"    uint g_cell = i + j * sJ_g + k * sK_g;\n"
"    uint g_idx  = s * n_reg + g_cell;\n"
"    float u0 = sc_pad[p_base];\n"
"    uchar ow_c = offwall_mask[g_cell];\n"
"\n"
"    if (j >= 1u && k >= 1u) {\n"
"        float a = u_vel[(i + 1u) + j * p.nx_u + k * (p.nx_u * p.ny_g)];\n"
"        float up1 = sc_pad[p_base + 1u];\n"
"        float um1 = (a > 0.0f && (ow_c & 1u) != 0u) ? u0 : sc_pad[p_base - 1u];\n"
"        float up2 = (a < 0.0f && (offwall_mask[g_cell + 1u] & 2u) != 0u) ? up1 : sc_pad[p_base + 2u];\n"
"        fx[g_idx] = eval_flux_limiter(a, um1, u0, up1, up2, p.limiter);\n"
"    }\n"
"    if (i >= 1u && k >= 1u) {\n"
"        float a = v_vel[i + (j + 1u) * p.nx_g + k * (p.nx_g * p.ny_v)];\n"
"        float up1 = sc_pad[p_base + sJ_p];\n"
"        float um1 = (a > 0.0f && (ow_c & 4u) != 0u) ? u0 : sc_pad[p_base - sJ_p];\n"
"        float up2 = (a < 0.0f && (offwall_mask[g_cell + sJ_g] & 8u) != 0u) ? up1 : sc_pad[p_base + 2u * sJ_p];\n"
"        fy[g_idx] = eval_flux_limiter(a, um1, u0, up1, up2, p.limiter);\n"
"    }\n"
"    if (i >= 1u && j >= 1u) {\n"
"        float a = w_vel[i + j * p.nx_g + (k + 1u) * sK_g];\n"
"        float up1 = sc_pad[p_base + sK_p];\n"
"        float um1 = (a > 0.0f && (ow_c & 16u) != 0u) ? u0 : sc_pad[p_base - sK_p];\n"
"        float up2 = (a < 0.0f && (offwall_mask[g_cell + sK_g] & 32u) != 0u) ? up1 : sc_pad[p_base + 2u * sK_p];\n"
"        fz[g_idx] = eval_flux_limiter(a, um1, u0, up1, up2, p.limiter);\n"
"    }\n"
"}\n"
"\n"
"// In-place GPU MAXLOC MW correction so SUM(RHO*ZZ/MW)_face == (RHO/MW)_face\n"
"kernel void trans_mw_corr_3d(\n"
"    device float *fx            [[buffer(0)]],\n"
"    device float *fy            [[buffer(1)]],\n"
"    device float *fz            [[buffer(2)]],\n"
"    device const float *mwr_z   [[buffer(3)]],\n"
"    constant TransParams &p     [[buffer(4)]],\n"
"    uint3 gid                   [[thread_position_in_grid]])\n"
"{\n"
"    uint i = gid.x, j = gid.y, k = gid.z;\n"
"    if (i > p.ibar || j > p.jbar || k > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"    uint gi = i + j * sJ_g + k * sK_g;\n"
"    uint slot0 = p.n_total_scalars * n_reg + gi;\n"
"    if (j >= 1u && k >= 1u) {\n"
"        uint nm = 0u; float vm = fx[gi];\n"
"        for (uint m = 1u; m < p.n_tracked_species; ++m) {\n"
"            float v = fx[m * n_reg + gi]; if (v > vm) { vm = v; nm = m; }\n"
"        }\n"
"        float smw = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            if (m != nm) smw = fma(fx[m * n_reg + gi], mwr_z[m], smw);\n"
"        }\n"
"        fx[nm * n_reg + gi] = max(0.0f, fx[slot0] - smw) / mwr_z[nm];\n"
"    }\n"
"    if (i >= 1u && k >= 1u) {\n"
"        uint nm = 0u; float vm = fy[gi];\n"
"        for (uint m = 1u; m < p.n_tracked_species; ++m) {\n"
"            float v = fy[m * n_reg + gi]; if (v > vm) { vm = v; nm = m; }\n"
"        }\n"
"        float smw = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            if (m != nm) smw = fma(fy[m * n_reg + gi], mwr_z[m], smw);\n"
"        }\n"
"        fy[nm * n_reg + gi] = max(0.0f, fy[slot0] - smw) / mwr_z[nm];\n"
"    }\n"
"    if (i >= 1u && j >= 1u) {\n"
"        uint nm = 0u; float vm = fz[gi];\n"
"        for (uint m = 1u; m < p.n_tracked_species; ++m) {\n"
"            float v = fz[m * n_reg + gi]; if (v > vm) { vm = v; nm = m; }\n"
"        }\n"
"        float smw = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            if (m != nm) smw = fma(fz[m * n_reg + gi], mwr_z[m], smw);\n"
"        }\n"
"        fz[nm * n_reg + gi] = max(0.0f, fz[slot0] - smw) / mwr_z[nm];\n"
"    }\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 3. Fused 3D DIVG Diffusion, Thermal Conductivity & Sensible Enthalpy\n"
"// =========================================================================\n"
"kernel void divg_diff_and_props(\n"
"    device const float *rho        [[buffer(0)]],\n"
"    device const float *tmp        [[buffer(1)]],\n"
"    device const float *zz         [[buffer(2)]],\n"
"    device const float *mu         [[buffer(3)]],\n"
"    device const float *mu_dns     [[buffer(4)]],\n"
"    device const int *cell_index   [[buffer(5)]],\n"
"    device const uchar *cell_solid [[buffer(6)]],\n"
"    device const float *dz_tab     [[buffer(7)]],\n"
"    device const float *hsens_tab  [[buffer(8)]],\n"
"    device const float *cpz_tab    [[buffer(9)]],\n"
"    device const float *krsqmw_tab [[buffer(10)]],\n"
"    device const float *rsq_mw     [[buffer(11)]],\n"
"    device const float *sct_fac    [[buffer(12)]],\n"
"    device float *rho_d            [[buffer(13)]],\n"
"    device float *cp_out           [[buffer(14)]],\n"
"    device float *rhg_out          [[buffer(15)]],\n"
"    device float *kp_out           [[buffer(16)]],\n"
"    device float *dzmax_out        [[buffer(17)]],\n"
"    device float *rho_hs_pad       [[buffer(18)]],\n"
"    constant TransParams &p        [[buffer(19)]],\n"
"    uint3 gid                      [[thread_position_in_grid]])\n"
"{\n"
"    uint ix = gid.x, iy = gid.y, iz = gid.z;\n"
"    if (ix >= p.nx_p || iy >= p.ny_p || iz >= p.nz_p) return;\n"
"    uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"    uint idx_p = ix + iy * p.nx_p + iz * (p.nx_p * p.ny_p);\n"
"    float r = rho[idx_p];\n"
"    float T = tmp[idx_p];\n"
"\n"
"    // A) Precompute RHO_H_S_P over full -1:IBP1+1 for ENTHALPY_ADVECTION_NEW\n"
"    if (p.compute_enthalpy != 0u) {\n"
"        int it_fl = clamp((int)T, 0, (int)p.i_max_temp - 1);\n"
"        float frac = T - (float)it_fl;\n"
"        float hs = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            float z = zz[m * n_pad + idx_p];\n"
"            uint off = m * p.tab_stride + (uint)it_fl;\n"
"            float h0 = hsens_tab[off];\n"
"            float h1 = hsens_tab[off + 1u];\n"
"            hs = fma(z, fma(frac, h1 - h0, h0), hs);\n"
"        }\n"
"        rho_hs_pad[idx_p] = r * hs;\n"
"    }\n"
"\n"
"    // B) Regular grid (0..IBP1, 0..JBP1, 0..KBP1)\n"
"    if (ix < 1u || ix > p.nx_g || iy < 1u || iy > p.ny_g || iz < 1u || iz > p.nz_g) return;\n"
"    uint I = ix - 1u, J = iy - 1u, K = iz - 1u;\n"
"    uint n_reg = p.nx_g * p.ny_g * p.nz_g;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    float mu_v = mu[gi];\n"
"    float mud_v = mu_dns[gi];\n"
"    float mu_turb = max(0.0f, mu_v - mud_v);\n"
"    float dzm = 0.0f;\n"
"\n"
"    // Species diffusivity RHO_D\n"
"    if (p.n_total_scalars > 1u) {\n"
"        int it_fl = clamp((int)T, 0, (int)p.i_max_temp - 1);\n"
"        float frac = T - (float)it_fl;\n"
"        for (uint n = 0u; n < p.n_total_scalars; ++n) {\n"
"            float rd;\n"
"            if (p.sim_mode == 0u || p.sim_mode == 1u) {\n"
"                uint off = n * p.tab_stride + (uint)it_fl;\n"
"                float d0 = dz_tab[off];\n"
"                float d1 = dz_tab[off + 1u];\n"
"                rd = r * fma(frac, d1 - d0, d0);\n"
"                if (p.sim_mode == 1u) rd = fma(mu_turb, sct_fac[n], rd);\n"
"            } else {\n"
"                rd = max(0.0f, mu_v) * p.rsc_t;\n"
"            }\n"
"            rho_d[n * n_reg + gi] = rd;\n"
"            if (p.check_vn != 0u) dzm = max(dzm, rd / (r + 1.0e-12f));\n"
"        }\n"
"    }\n"
"\n"
"    // Interior CP, R_H_G, KP\n"
"    bool interior = (I >= 1u && I <= p.ibar && J >= 1u && J <= p.jbar && K >= 1u && K <= p.kbar);\n"
"    float kp = 0.0f;\n"
"    if (p.sim_mode == 2u) {\n"
"        kp = mu_v * p.cpopr;\n"
"    }\n"
"    if (interior) {\n"
"        int it_ni = clamp((int)rint(T), 0, (int)p.i_max_temp);\n"
"        float cp_v = 1.0f;\n"
"        if (p.const_gamma == 0u) {\n"
"            cp_v = 0.0f;\n"
"            for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"                cp_v = fma(cpz_tab[m * p.tab_stride + (uint)it_ni], zz[m * n_pad + idx_p], cp_v);\n"
"            }\n"
"            cp_out[gi]  = cp_v;\n"
"            rhg_out[gi] = 1.0f / (cp_v * T);\n"
"        }\n"
"        if (p.sim_mode == 0u || p.sim_mode == 1u) {\n"
"            int ic = cell_index[gi];\n"
"            bool is_solid = (ic > 0 && cell_solid[ic] != 0);\n"
"            if (!is_solid) {\n"
"                float num = 0.0f, den = 0.0f;\n"
"                for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"                    float z = zz[m * n_pad + idx_p];\n"
"                    num = fma(krsqmw_tab[m * p.tab_stride + (uint)it_ni], z, num);\n"
"                    den = fma(rsq_mw[m], z, den);\n"
"                }\n"
"                kp = (den > 1.0e-12f) ? (num / den) : 0.0f;\n"
"            }\n"
"            if (p.sim_mode == 1u) {\n"
"                kp += mu_turb * ((p.const_gamma == 0u) ? (cp_v * p.rpr_t) : p.cpopr);\n"
"            }\n"
"        }\n"
"        if (p.check_vn != 0u && p.const_gamma == 0u) {\n"
"            dzm = max(dzm, kp / (cp_v * r));\n"
"        }\n"
"    }\n"
"    kp_out[gi] = kp;\n"
"    if (p.check_vn != 0u) dzmax_out[gi] = dzm;\n"
"}\n"
"\n"
"kernel void divg_kp_ext_bc(\n"
"    device float *kp             [[buffer(0)]],\n"
"    device const uint *ext_pairs [[buffer(1)]], // 2 uints/ext_wall: ghost_gi, gas_gi\n"
"    constant TransParams &p      [[buffer(2)]],\n"
"    uint iw                      [[thread_position_in_grid]])\n"
"{\n"
"    if (iw >= p.n_ext_walls) return;\n"
"    kp[ext_pairs[iw * 2u + 0u]] = kp[ext_pairs[iw * 2u + 1u]];\n"
"}\n"
"\n"
"kernel void divg_diff_and_kdtd_flux(\n"
"    device const float *tmp     [[buffer(0)]],\n"
"    device const float *zz      [[buffer(1)]],\n"
"    device const float *rho_d   [[buffer(2)]],\n"
"    device const float *kp      [[buffer(3)]],\n"
"    device const float *rdxn    [[buffer(4)]],\n"
"    device const float *rdyn    [[buffer(5)]],\n"
"    device const float *rdzn    [[buffer(6)]],\n"
"    device float *rd_dzdx       [[buffer(7)]],\n"
"    device float *rd_dzdy       [[buffer(8)]],\n"
"    device float *rd_dzdz       [[buffer(9)]],\n"
"    device float *kdtdx         [[buffer(10)]],\n"
"    device float *kdtdy         [[buffer(11)]],\n"
"    device float *kdtdz         [[buffer(12)]],\n"
"    constant TransParams &p     [[buffer(13)]],\n"
"    uint3 gid                   [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"\n"
"    float rxn = rdxn[I], ryn = rdyn[J], rzn = rdzn[K];\n"
"    float t0 = tmp[pi];\n"
"    float k0 = kp[gi];\n"
"    kdtdx[gi] = 0.5f * (kp[gi + 1u]   + k0) * ((tmp[pi + 1u]   - t0) * rxn);\n"
"    kdtdy[gi] = 0.5f * (kp[gi + sJ_g] + k0) * ((tmp[pi + sJ_p] - t0) * ryn);\n"
"    kdtdz[gi] = 0.5f * (kp[gi + sK_g] + k0) * ((tmp[pi + sK_p] - t0) * rzn);\n"
"\n"
"    if (p.n_total_scalars > 1u) {\n"
"        uint nx_m = 0u, ny_m = 0u, nz_m = 0u;\n"
"        float zx_m = -1.0e30f, zy_m = -1.0e30f, zz_m = -1.0e30f;\n"
"        float dx_at_m = 0.0f, dy_at_m = 0.0f, dz_at_m = 0.0f;\n"
"        float sum_dx = 0.0f, sum_dy = 0.0f, sum_dz = 0.0f;\n"
"        for (uint n = 0u; n < p.n_total_scalars; ++n) {\n"
"            uint gb = n * n_reg + gi;\n"
"            uint pb = n * n_pad + pi;\n"
"            float z0 = zz[pb];\n"
"            float zx = zz[pb + 1u];\n"
"            float zy = zz[pb + sJ_p];\n"
"            float zz1 = zz[pb + sK_p];\n"
"            float r0 = rho_d[gb];\n"
"            float fxv = 0.5f * (rho_d[gb + 1u]   + r0) * ((zx  - z0) * rxn);\n"
"            float fyv = 0.5f * (rho_d[gb + sJ_g] + r0) * ((zy  - z0) * ryn);\n"
"            float fzv = 0.5f * (rho_d[gb + sK_g] + r0) * ((zz1 - z0) * rzn);\n"
"            rd_dzdx[gb] = fxv;\n"
"            rd_dzdy[gb] = fyv;\n"
"            rd_dzdz[gb] = fzv;\n"
"            if (p.do_diff_zerosum != 0u && n < p.n_tracked_species) {\n"
"                sum_dx += fxv; sum_dy += fyv; sum_dz += fzv;\n"
"                float sx = z0 + zx;  if (sx > zx_m) { zx_m = sx; nx_m = n; dx_at_m = fxv; }\n"
"                float sy = z0 + zy;  if (sy > zy_m) { zy_m = sy; ny_m = n; dy_at_m = fyv; }\n"
"                float sz = z0 + zz1; if (sz > zz_m) { zz_m = sz; nz_m = n; dz_at_m = fzv; }\n"
"            }\n"
"        }\n"
"        if (p.do_diff_zerosum != 0u && p.n_tracked_species > 0u) {\n"
"            rd_dzdx[nx_m * n_reg + gi] = -(sum_dx - dx_at_m);\n"
"            rd_dzdy[ny_m * n_reg + gi] = -(sum_dy - dy_at_m);\n"
"            rd_dzdz[nz_m * n_reg + gi] = -(sum_dz - dz_at_m);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// Fused interior enthalpy advection divergence U_DOT_DEL_RHO_H_S (eliminates 3D FX/FY/FZ readback!)\n"
"kernel void divg_enthalpy_div(\n"
"    device const float *u_vel         [[buffer(0)]],\n"
"    device const float *v_vel         [[buffer(1)]],\n"
"    device const float *w_vel         [[buffer(2)]],\n"
"    device const float *rho_hs_pad    [[buffer(3)]],\n"
"    device const float *fx            [[buffer(4)]],\n"
"    device const float *fy            [[buffer(5)]],\n"
"    device const float *fz            [[buffer(6)]],\n"
"    device const uchar *wall_mask     [[buffer(7)]],\n"
"    device const float *geom_1d       [[buffer(8)]],\n"
"    device float *u_dot_del_hs        [[buffer(9)]],\n"
"    constant TransParams &p           [[buffer(10)]],\n"
"    uint3 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uchar wm = wall_mask[gi];\n"
"    if ((wm & 64u) != 0u) { u_dot_del_hs[gi] = 0.0f; return; }\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    float hs0 = rho_hs_pad[(I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p];\n"
"    uint sK_u = p.nx_u * p.ny_g;\n"
"    uint sK_v = p.nx_g * p.ny_v;\n"
"    float du_p = ((wm &  1u) == 0u) ? (fx[gi]        - hs0) * u_vel[(I + 1u) + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float du_m = ((wm &  2u) == 0u) ? (fx[gi - 1u]   - hs0) * u_vel[ I       + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float dv_p = ((wm &  4u) == 0u) ? (fy[gi]        - hs0) * v_vel[I + (J + 1u) * p.nx_g + K * sK_v] : 0.0f;\n"
"    float dv_m = ((wm &  8u) == 0u) ? (fy[gi - sJ_g] - hs0) * v_vel[I +  J       * p.nx_g + K * sK_v] : 0.0f;\n"
"    float dw_p = ((wm & 16u) == 0u) ? (fz[gi]        - hs0) * w_vel[I + J * p.nx_g + (K + 1u) * sK_g] : 0.0f;\n"
"    float dw_m = ((wm & 32u) == 0u) ? (fz[gi - sK_g] - hs0) * w_vel[I + J * p.nx_g +  K       * sK_g] : 0.0f;\n"
"    float rx = geom_1d[I];\n"
"    float ry = geom_1d[p.nx_g + J];\n"
"    float rz = geom_1d[p.nx_g + p.ny_g + K];\n"
"    u_dot_del_hs[gi] = fma(du_p - du_m, rx, fma(dv_p - dv_m, ry, (dw_p - dw_m) * rz));\n"
"}\n"
"\n"
"// Fused interior species advection divergence contribution to DP across ALL tracked species!\n"
"// Eliminates 12x 3D FX/FY/FZ readbacks AND N_TRACKED_SPECIES CPU passes in SPECIES_ADVECTION_PART_2.\n"
"kernel void divg_species_adv_dp(\n"
"    device const float *u_vel         [[buffer(0)]],\n"
"    device const float *v_vel         [[buffer(1)]],\n"
"    device const float *w_vel         [[buffer(2)]],\n"
"    device const float *rho           [[buffer(3)]],\n"
"    device const float *tmp           [[buffer(4)]],\n"
"    device const float *zz            [[buffer(5)]],\n"
"    device const float *rhg           [[buffer(6)]],\n"
"    device const float *fx            [[buffer(7)]],\n"
"    device const float *fy            [[buffer(8)]],\n"
"    device const float *fz            [[buffer(9)]],\n"
"    device const uchar *wall_mask     [[buffer(10)]],\n"
"    device const float *geom_1d       [[buffer(11)]],\n"
"    device const float *hsens_tab     [[buffer(12)]],\n"
"    device const float *mwr_z         [[buffer(13)]],\n"
"    device float *dp_spec_adv         [[buffer(14)]],\n"
"    constant TransParams &p           [[buffer(15)]],\n"
"    uint3 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uchar wm = wall_mask[gi];\n"
"    if ((wm & 64u) != 0u) { dp_spec_adv[gi] = 0.0f; return; }\n"
"\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"    float r = rho[pi];\n"
"    float T = tmp[pi];\n"
"    float rhg_v = rhg[gi];\n"
"    int it_fl = clamp((int)T, 0, (int)p.i_max_temp - 1);\n"
"    float frac = T - (float)it_fl;\n"
"\n"
"    float rmw_sum = 0.0f;\n"
"    for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"        rmw_sum = fma(zz[m * n_pad + pi], mwr_z[m], rmw_sum);\n"
"    }\n"
"    float inv_rmw = (rmw_sum > 1.0e-12f) ? (1.0f / rmw_sum) : 0.0f;\n"
"\n"
"    uint sK_u = p.nx_u * p.ny_g;\n"
"    uint sK_v = p.nx_g * p.ny_v;\n"
"    float u_p = ((wm &  1u) == 0u) ? u_vel[(I + 1u) + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float u_m = ((wm &  2u) == 0u) ? u_vel[ I       + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float v_p = ((wm &  4u) == 0u) ? v_vel[I + (J + 1u) * p.nx_g + K * sK_v] : 0.0f;\n"
"    float v_m = ((wm &  8u) == 0u) ? v_vel[I +  J       * p.nx_g + K * sK_v] : 0.0f;\n"
"    float w_p = ((wm & 16u) == 0u) ? w_vel[I + J * p.nx_g + (K + 1u) * sK_g] : 0.0f;\n"
"    float w_m = ((wm & 32u) == 0u) ? w_vel[I + J * p.nx_g +  K       * sK_g] : 0.0f;\n"
"    float rx = geom_1d[I];\n"
"    float ry = geom_1d[p.nx_g + J];\n"
"    float rz = geom_1d[p.nx_g + p.ny_g + K];\n"
"\n"
"    float dp_acc = 0.0f;\n"
"    for (uint n = 0u; n < p.n_tracked_species; ++n) {\n"
"        float rz0 = r * zz[n * n_pad + pi];\n"
"        uint fn = n * n_reg + gi;\n"
"        float du_p = (fx[fn]        - rz0) * u_p;\n"
"        float du_m = (fx[fn - 1u]   - rz0) * u_m;\n"
"        float dv_p = (fy[fn]        - rz0) * v_p;\n"
"        float dv_m = (fy[fn - sJ_g] - rz0) * v_m;\n"
"        float dw_p = (fz[fn]        - rz0) * w_p;\n"
"        float dw_m = (fz[fn - sK_g] - rz0) * w_m;\n"
"        float u_dot_del = fma(du_p - du_m, rx, fma(dv_p - dv_m, ry, (dw_p - dw_m) * rz));\n"
"        uint hoff = n * p.tab_stride + (uint)it_fl;\n"
"        float h0 = hsens_tab[hoff];\n"
"        float hs_n = fma(frac, hsens_tab[hoff + 1u] - h0, h0);\n"
"        float coeff = fma(-hs_n, rhg_v, mwr_z[n] * inv_rmw);\n"
"        dp_acc = fma(coeff, -u_dot_del, dp_acc);\n"
"    }\n"
"    dp_spec_adv[gi] = dp_acc / r;\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 4. Fused 3D VELO Deardorff Viscosity + Separable float4 TEST_FILTER\n"
"// =========================================================================\n"
"kernel void velo_mudns_and_uc(\n"
"    device const float *u_vel       [[buffer(0)]],\n"
"    device const float *v_vel       [[buffer(1)]],\n"
"    device const float *w_vel       [[buffer(2)]],\n"
"    device const float *tmp         [[buffer(3)]],\n"
"    device const float *zz          [[buffer(4)]],\n"
"    device const int *cell_index    [[buffer(5)]],\n"
"    device const uchar *cell_solid  [[buffer(6)]],\n"
"    device const float *mursqmw_tab [[buffer(7)]],\n"
"    device const float *rsq_mw      [[buffer(8)]],\n"
"    device float *mu_dns            [[buffer(9)]],\n"
"    device float4 *uc0              [[buffer(10)]],\n"
"    constant TransParams &p         [[buffer(11)]],\n"
"    uint3 gid                       [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I >= p.nx_g || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    if (I == 0u || I > p.ibar || J == 0u || J > p.jbar || K == 0u || K > p.kbar) {\n"
"        uc0[gi] = float4(0.0f);\n"
"        return;\n"
"    }\n"
"    uint ui = (I + 1u) + J * p.nx_u + K * (p.nx_u * p.ny_g);\n"
"    uint vi = I + (J + 1u) * p.nx_g + K * (p.nx_g * p.ny_v);\n"
"    uint wi = I + J * p.nx_g + (K + 1u) * sK_g;\n"
"    uc0[gi] = float4(\n"
"        0.5f * (u_vel[ui] + u_vel[ui - 1u]),\n"
"        0.5f * (v_vel[vi] + v_vel[vi - p.nx_g]),\n"
"        0.5f * (w_vel[wi] + w_vel[wi - sK_g]),\n"
"        0.0f);\n"
"\n"
"    int ic = cell_index[gi];\n"
"    if (ic > 0 && cell_solid[ic] != 0) return;\n"
"    uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"    int it_ni = clamp((int)rint(tmp[pi]), 0, (int)p.i_max_temp);\n"
"    float num = 0.0f, den = 0.0f;\n"
"    for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"        float z = zz[m * n_pad + pi];\n"
"        num = fma(mursqmw_tab[m * p.tab_stride + (uint)it_ni], z, num);\n"
"        den = fma(rsq_mw[m], z, den);\n"
"    }\n"
"    mu_dns[gi] = (den > 1.0e-12f) ? (num / den) : 0.0f;\n"
"}\n"
"\n"
"kernel void velo_uc_ext_bc(\n"
"    device float4 *uc0           [[buffer(0)]],\n"
"    device const uint *ext_bc    [[buffer(1)]], // 3 uints: btype(0=skip,1=copy,2=interp), ghost_gi, gas_gi\n"
"    device const float4 *ext_uvw [[buffer(2)]],\n"
"    constant TransParams &p      [[buffer(3)]],\n"
"    uint iw                      [[thread_position_in_grid]])\n"
"{\n"
"    if (iw >= p.n_ext_walls) return;\n"
"    uint btype = ext_bc[iw * 3u + 0u];\n"
"    if (btype == 1u) {\n"
"        uc0[ext_bc[iw * 3u + 1u]] = uc0[ext_bc[iw * 3u + 2u]];\n"
"    } else if (btype == 2u) {\n"
"        uc0[ext_bc[iw * 3u + 1u]] = ext_uvw[iw];\n"
"    }\n"
"}\n"
"\n"
"kernel void velo_uc_fill_edges(\n"
"    device float4 *a        [[buffer(0)]],\n"
"    constant TransParams &p [[buffer(1)]],\n"
"    uint tid                [[thread_position_in_grid]])\n"
"{\n"
"    uint sJ = p.nx_g, sK = p.nx_g * p.ny_g;\n"
"    uint ibp1 = p.ibar + 1u, jbp1 = p.jbar + 1u, kbp1 = p.kbar + 1u;\n"
"    uint idx1 = tid + 1u;\n"
"    // x edges\n"
"    if (idx1 <= p.ibar) {\n"
"        a[idx1 + 0u   * sJ + 0u   * sK] = a[idx1 + 1u         * sJ + 0u         * sK] + a[idx1 + 0u   * sJ + 1u         * sK] - a[idx1 + 1u         * sJ + 1u         * sK];\n"
"        a[idx1 + 0u   * sJ + kbp1 * sK] = a[idx1 + 1u         * sJ + kbp1       * sK] + a[idx1 + 0u   * sJ + (kbp1-1u)  * sK] - a[idx1 + 1u         * sJ + (kbp1-1u)  * sK];\n"
"        a[idx1 + jbp1 * sJ + 0u   * sK] = a[idx1 + (jbp1-1u)  * sJ + 0u         * sK] + a[idx1 + jbp1 * sJ + 1u         * sK] - a[idx1 + (jbp1-1u)  * sJ + 1u         * sK];\n"
"        a[idx1 + jbp1 * sJ + kbp1 * sK] = a[idx1 + (jbp1-1u)  * sJ + kbp1       * sK] + a[idx1 + jbp1 * sJ + (kbp1-1u)  * sK] - a[idx1 + (jbp1-1u)  * sJ + (kbp1-1u)  * sK];\n"
"    }\n"
"    // y edges\n"
"    if (idx1 <= p.jbar) {\n"
"        a[0u   + idx1 * sJ + 0u   * sK] = a[1u         + idx1 * sJ + 0u         * sK] + a[0u   + idx1 * sJ + 1u         * sK] - a[1u         + idx1 * sJ + 1u         * sK];\n"
"        a[0u   + idx1 * sJ + kbp1 * sK] = a[1u         + idx1 * sJ + kbp1       * sK] + a[0u   + idx1 * sJ + (kbp1-1u)  * sK] - a[1u         + idx1 * sJ + (kbp1-1u)  * sK];\n"
"        a[ibp1 + idx1 * sJ + 0u   * sK] = a[(ibp1-1u)  + idx1 * sJ + 0u         * sK] + a[ibp1 + idx1 * sJ + 1u         * sK] - a[(ibp1-1u)  + idx1 * sJ + 1u         * sK];\n"
"        a[ibp1 + idx1 * sJ + kbp1 * sK] = a[(ibp1-1u)  + idx1 * sJ + kbp1       * sK] + a[ibp1 + idx1 * sJ + (kbp1-1u)  * sK] - a[(ibp1-1u)  + idx1 * sJ + (kbp1-1u)  * sK];\n"
"    }\n"
"    // z edges\n"
"    if (idx1 <= p.kbar) {\n"
"        a[0u   + 0u   * sJ + idx1 * sK] = a[1u         + 0u   * sJ + idx1 * sK] + a[0u   + 1u        * sJ + idx1 * sK] - a[1u         + 1u        * sJ + idx1 * sK];\n"
"        a[0u   + jbp1 * sJ + idx1 * sK] = a[1u         + jbp1 * sJ + idx1 * sK] + a[0u   + (jbp1-1u) * sJ + idx1 * sK] - a[1u         + (jbp1-1u) * sJ + idx1 * sK];\n"
"        a[ibp1 + 0u   * sJ + idx1 * sK] = a[(ibp1-1u)  + 0u   * sJ + idx1 * sK] + a[ibp1 + 1u        * sJ + idx1 * sK] - a[(ibp1-1u)  + 1u        * sJ + idx1 * sK];\n"
"        a[ibp1 + jbp1 * sJ + idx1 * sK] = a[(ibp1-1u)  + jbp1 * sJ + idx1 * sK] + a[ibp1 + (jbp1-1u) * sJ + idx1 * sK] - a[(ibp1-1u)  + (jbp1-1u) * sJ + idx1 * sK];\n"
"    }\n"
"    // 8 corners (requires ibar,jbar,kbar >= 2)\n"
"    if (tid == 0u && p.ibar >= 2u && p.jbar >= 2u && p.kbar >= 2u) {\n"
"        a[0u   + 0u   * sJ + 0u   * sK] = 2.0f * a[1u        + 1u        * sJ + 1u        * sK] - a[2u        + 2u        * sJ + 2u        * sK];\n"
"        a[ibp1 + 0u   * sJ + 0u   * sK] = 2.0f * a[(ibp1-1u) + 1u        * sJ + 1u        * sK] - a[(ibp1-2u) + 2u        * sJ + 2u        * sK];\n"
"        a[0u   + jbp1 * sJ + 0u   * sK] = 2.0f * a[1u        + (jbp1-1u) * sJ + 1u        * sK] - a[2u        + (jbp1-2u) * sJ + 2u        * sK];\n"
"        a[0u   + 0u   * sJ + kbp1 * sK] = 2.0f * a[1u        + 1u        * sJ + (kbp1-1u) * sK] - a[2u        + 2u        * sJ + (kbp1-2u) * sK];\n"
"        a[ibp1 + jbp1 * sJ + 0u   * sK] = 2.0f * a[(ibp1-1u) + (jbp1-1u) * sJ + 1u        * sK] - a[(ibp1-2u) + (jbp1-2u) * sJ + 2u        * sK];\n"
"        a[ibp1 + 0u   * sJ + kbp1 * sK] = 2.0f * a[(ibp1-1u) + 1u        * sJ + (kbp1-1u) * sK] - a[(ibp1-2u) + 2u        * sJ + (kbp1-2u) * sK];\n"
"        a[0u   + jbp1 * sJ + kbp1 * sK] = 2.0f * a[1u        + (jbp1-1u) * sJ + (kbp1-1u) * sK] - a[2u        + (jbp1-2u) * sJ + (kbp1-2u) * sK];\n"
"        a[ibp1 + jbp1 * sJ + kbp1 * sK] = 2.0f * a[(ibp1-1u) + (jbp1-1u) * sJ + (kbp1-1u) * sK] - a[(ibp1-2u) + (jbp1-2u) * sJ + (kbp1-2u) * sK];\n"
"    }\n"
"}\n"
"\n"
"kernel void velo_tf_x(\n"
"    device const float4 *src [[buffer(0)]],\n"
"    device float4 *dst       [[buffer(1)]],\n"
"    constant TransParams &p  [[buffer(2)]],\n"
"    uint3 gid                [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    dst[gi] = fma(p.tf_w0, src[gi - 1u] + src[gi + 1u], p.tf_w1 * src[gi]);\n"
"}\n"
"\n"
"kernel void velo_tf_y(\n"
"    device const float4 *src [[buffer(0)]],\n"
"    device float4 *dst       [[buffer(1)]],\n"
"    constant TransParams &p  [[buffer(2)]],\n"
"    uint3 gid                [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K >= p.nz_g) return;\n"
"    uint sJ = p.nx_g;\n"
"    uint gi = I + J * sJ + K * (sJ * p.ny_g);\n"
"    dst[gi] = fma(p.tf_w0, src[gi - sJ] + src[gi + sJ], p.tf_w1 * src[gi]);\n"
"}\n"
"\n"
"kernel void velo_tf_z_deardorff(\n"
"    device const float4 *uc0       [[buffer(0)]],\n"
"    device const float4 *uc2       [[buffer(1)]],\n"
"    device const float *rho        [[buffer(2)]],\n"
"    device const float *mu_dns     [[buffer(3)]],\n"
"    device const float *les_delta  [[buffer(4)]],\n"
"    device float *mu_out           [[buffer(5)]],\n"
"    constant TransParams &p        [[buffer(6)]],\n"
"    uint3 gid                      [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sK = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * p.nx_g + K * sK;\n"
"    float4 uhat = fma(p.tf_w0, uc2[gi - sK] + uc2[gi + sK], p.tf_w1 * uc2[gi]);\n"
"    float3 diff = uc0[gi].xyz - uhat.xyz;\n"
"    float ksgs  = 0.5f * dot(diff, diff);\n"
"    uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"    mu_out[gi] = mu_dns[gi] + rho[pi] * p.c_deardorff * les_delta[gi] * sqrt(ksgs);\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 5. Fused 3D VELO Vorticity, Stress Tensor & Momentum Flux (FVX, FVY, FVZ)\n"
"// =========================================================================\n"
"kernel void velo_vort_stress(\n"
"    device const float *u_vel [[buffer(0)]],\n"
"    device const float *v_vel [[buffer(1)]],\n"
"    device const float *w_vel [[buffer(2)]],\n"
"    device const float *mu    [[buffer(3)]],\n"
"    device const float *rdxn  [[buffer(4)]],\n"
"    device const float *rdyn  [[buffer(5)]],\n"
"    device const float *rdzn  [[buffer(6)]],\n"
"    device float *omx         [[buffer(7)]],\n"
"    device float *omy         [[buffer(8)]],\n"
"    device float *omz         [[buffer(9)]],\n"
"    device float *txy         [[buffer(10)]],\n"
"    device float *txz         [[buffer(11)]],\n"
"    device float *tyz         [[buffer(12)]],\n"
"    constant TransParams &p   [[buffer(13)]],\n"
"    uint3 gid                 [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    uint ui = (I + 1u) + J * p.nx_u + K * (p.nx_u * p.ny_g);\n"
"    uint vi = I + (J + 1u) * p.nx_g + K * (p.nx_g * p.ny_v);\n"
"    uint wi = I + J * p.nx_g + (K + 1u) * sK_g;\n"
"\n"
"    float rxn = rdxn[I], ryn = rdyn[J], rzn = rdzn[K];\n"
"    float u0 = u_vel[ui], v0 = v_vel[vi], w0 = w_vel[wi];\n"
"    float dudy = ryn * (u_vel[ui + p.nx_u] - u0);\n"
"    float dvdx = rxn * (v_vel[vi + 1u]     - v0);\n"
"    float dudz = rzn * (u_vel[ui + p.nx_u * p.ny_g] - u0);\n"
"    float dwdx = rxn * (w_vel[wi + 1u]     - w0);\n"
"    float dvdz = rzn * (v_vel[vi + p.nx_g * p.ny_v] - v0);\n"
"    float dwdy = ryn * (w_vel[wi + p.nx_g] - w0);\n"
"\n"
"    omx[gi] = dwdy - dvdz;\n"
"    omy[gi] = dudz - dwdx;\n"
"    omz[gi] = dvdx - dudy;\n"
"\n"
"    float m000 = mu[gi];\n"
"    float m100 = mu[gi + 1u];\n"
"    float m010 = mu[gi + sJ_g];\n"
"    float m001 = mu[gi + sK_g];\n"
"    float m110 = mu[gi + 1u + sJ_g];\n"
"    float m101 = mu[gi + 1u + sK_g];\n"
"    float m011 = mu[gi + sJ_g + sK_g];\n"
"    float mux = 0.25f * (m010 + m000 + m001 + m011);\n"
"    float muy = 0.25f * (m100 + m000 + m001 + m101);\n"
"    float muz = 0.25f * (m100 + m000 + m010 + m110);\n"
"\n"
"    txy[gi] = muz * (dvdx + dudy);\n"
"    txz[gi] = muy * (dudz + dwdx);\n"
"    tyz[gi] = mux * (dvdz + dwdy);\n"
"}\n"
"\n"
"kernel void velo_flux_xyz(\n"
"    device const float *u_vel        [[buffer(0)]],\n"
"    device const float *v_vel        [[buffer(1)]],\n"
"    device const float *w_vel        [[buffer(2)]],\n"
"    device const float *rho          [[buffer(3)]],\n"
"    device const float *mu           [[buffer(4)]],\n"
"    device const float *dp           [[buffer(5)]],\n"
"    device const float *omx          [[buffer(6)]],\n"
"    device const float *omy          [[buffer(7)]],\n"
"    device const float *omz          [[buffer(8)]],\n"
"    device const float *txy          [[buffer(9)]],\n"
"    device const float *txz          [[buffer(10)]],\n"
"    device const float *tyz          [[buffer(11)]],\n"
"    device const int *cell_index     [[buffer(12)]],\n"
"    device const int *cell_edge_idx  [[buffer(13)]], // 12 ints per cell_ic\n"
"    device const float4 *edge_omega  [[buffer(14)]], // (-2, -1, +1, +2) -> (x, y, z, w)\n"
"    device const float4 *edge_tau    [[buffer(15)]],\n"
"    device const float *geom_1d      [[buffer(16)]], // packed: rdx,rdy,rdz,rdxn,rdyn,rdzn,rho0,gx,gy,gz\n"
"    device float *fvx                [[buffer(17)]],\n"
"    device float *fvy                [[buffer(18)]],\n"
"    device float *fvz                [[buffer(19)]],\n"
"    constant TransParams &p          [[buffer(20)]],\n"
"    uint3 gid                        [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"\n"
"    uint off_rdy  = p.nx_g;\n"
"    uint off_rdz  = off_rdy  + p.ny_g;\n"
"    uint off_rdxn = off_rdz  + p.nz_g;\n"
"    uint off_rdyn = off_rdxn + (p.ibar + 1u);\n"
"    uint off_rdzn = off_rdyn + (p.jbar + 1u);\n"
"    uint off_rho0 = off_rdzn + (p.kbar + 1u);\n"
"    uint off_gx   = off_rho0 + p.nz_g;\n"
"    uint off_gy   = off_gx   + (p.ibar + 1u);\n"
"    uint off_gz   = off_gy   + (p.ibar + 1u);\n"
"\n"
"    float rdx_i  = geom_1d[I];\n"
"    float rdy_j  = geom_1d[off_rdy  + J];\n"
"    float rdz_k  = geom_1d[off_rdz  + K];\n"
"    float rdxn_i = geom_1d[off_rdxn + I];\n"
"    float rdyn_j = geom_1d[off_rdyn + J];\n"
"    float rdzn_k = geom_1d[off_rdzn + K];\n"
"    float rho0_k = geom_1d[off_rho0 + K];\n"
"    float gx_i   = geom_1d[off_gx   + I];\n"
"    float gy_i   = geom_1d[off_gy   + I];\n"
"    float gz_i   = geom_1d[off_gz   + I];\n"
"\n"
"    uint sJ_u = p.nx_u, sK_u = p.nx_u * p.ny_g;\n"
"    uint sJ_v = p.nx_g, sK_v = p.nx_g * p.ny_v;\n"
"    uint ui = (I + 1u) + J * sJ_u + K * sK_u;\n"
"    uint vi = I + (J + 1u) * sJ_v + K * sK_v;\n"
"    uint wi = I + J * sJ_g + (K + 1u) * sK_g;\n"
"\n"
"    int ic = cell_index[gi];\n"
"    uint ic_off = (ic > 0) ? ((uint)ic * 12u) : 0u;\n"
"    float r000 = rho[pi];\n"
"    float m000 = mu[gi];\n"
"    float d000 = dp[gi];\n"
"\n"
"    // 1. FVX (I=0..IBAR, J=1..JBAR, K=1..KBAR)\n"
"    if (J >= 1u && K >= 1u) {\n"
"        float wp = w_vel[wi]        + w_vel[wi + 1u];\n"
"        float wm = w_vel[wi - sK_g] + w_vel[wi - sK_g + 1u];\n"
"        float vp = v_vel[vi]        + v_vel[vi + 1u];\n"
"        float vm = v_vel[vi - sJ_v] + v_vel[vi - sJ_v + 1u];\n"
"        float omyp = omy[gi],        omym = omy[gi - sK_g];\n"
"        float omzp = omz[gi],        omzm = omz[gi - sJ_g];\n"
"        float txzp = txz[gi],        txzm = txz[gi - sK_g];\n"
"        float txyp = txy[gi],        txym = txy[gi - sJ_g];\n"
"        if (ic > 0) {\n"
"            int ieyp = cell_edge_idx[ic_off + 7u];\n"
"            int ieym = cell_edge_idx[ic_off + 5u];\n"
"            int iezp = cell_edge_idx[ic_off + 11u];\n"
"            int iezm = cell_edge_idx[ic_off + 9u];\n"
"            if (ieyp > 0 && edge_omega[ieyp].y > -1.0e5f) { omyp = edge_omega[ieyp].y; txzp = edge_tau[ieyp].y; }\n"
"            if (ieym > 0 && edge_omega[ieym].z > -1.0e5f) { omym = edge_omega[ieym].z; txzm = edge_tau[ieym].z; }\n"
"            if (iezp > 0 && edge_omega[iezp].x > -1.0e5f) { omzp = edge_omega[iezp].x; txyp = edge_tau[iezp].x; }\n"
"            if (iezm > 0 && edge_omega[iezm].w > -1.0e5f) { omzm = edge_omega[iezm].w; txym = edge_tau[iezm].w; }\n"
"        }\n"
"        float womy = fma(wp, omyp, wm * omym);\n"
"        float vomz = fma(vp, omzp, vm * omzm);\n"
"        float rrho = 2.0f / (r000 + rho[pi + 1u]);\n"
"        float dvdy_p = (v_vel[vi + 1u] - v_vel[vi + 1u - sJ_v]) * rdy_j;\n"
"        float dwdz_p = (w_vel[wi + 1u] - w_vel[wi + 1u - sK_g]) * rdz_k;\n"
"        float txxp = mu[gi + 1u] * (p.foth * dp[gi + 1u] - 2.0f * (dvdy_p + dwdz_p));\n"
"        float dvdy_m = (v_vel[vi] - v_vel[vi - sJ_v]) * rdy_j;\n"
"        float dwdz_m = (w_vel[wi] - w_vel[wi - sK_g]) * rdz_k;\n"
"        float txxm = m000 * (p.foth * d000 - 2.0f * (dvdy_m + dwdz_m));\n"
"        float vtrm = rdxn_i * (txxp - txxm) + rdy_j * (txyp - txym) + rdz_k * (txzp - txzm);\n"
"        fvx[gi] = 0.25f * (womy - vomz) - gx_i + rrho * (gx_i * rho0_k - vtrm);\n"
"    }\n"
"\n"
"    // 2. FVY (I=1..IBAR, J=0..JBAR, K=1..KBAR)\n"
"    if (I >= 1u && K >= 1u) {\n"
"        float up = u_vel[ui]        + u_vel[ui + sJ_u];\n"
"        float um = u_vel[ui - 1u]   + u_vel[ui - 1u + sJ_u];\n"
"        float wp = w_vel[wi]        + w_vel[wi + sJ_g];\n"
"        float wm = w_vel[wi - sK_g] + w_vel[wi - sK_g + sJ_g];\n"
"        float omxp = omx[gi],        omxm = omx[gi - sK_g];\n"
"        float omzp = omz[gi],        omzm = omz[gi - 1u];\n"
"        float tyzp = tyz[gi],        tyzm = tyz[gi - sK_g];\n"
"        float txyp = txy[gi],        txym = txy[gi - 1u];\n"
"        if (ic > 0) {\n"
"            int iexp = cell_edge_idx[ic_off + 3u];\n"
"            int iexm = cell_edge_idx[ic_off + 1u];\n"
"            int iezp = cell_edge_idx[ic_off + 11u];\n"
"            int iezm = cell_edge_idx[ic_off + 10u];\n"
"            if (iexp > 0 && edge_omega[iexp].x > -1.0e5f) { omxp = edge_omega[iexp].x; tyzp = edge_tau[iexp].x; }\n"
"            if (iexm > 0 && edge_omega[iexm].w > -1.0e5f) { omxm = edge_omega[iexm].w; tyzm = edge_tau[iexm].w; }\n"
"            if (iezp > 0 && edge_omega[iezp].y > -1.0e5f) { omzp = edge_omega[iezp].y; txyp = edge_tau[iezp].y; }\n"
"            if (iezm > 0 && edge_omega[iezm].z > -1.0e5f) { omzm = edge_omega[iezm].z; txym = edge_tau[iezm].z; }\n"
"        }\n"
"        float womx = fma(wp, omxp, wm * omxm);\n"
"        float uomz = fma(up, omzp, um * omzm);\n"
"        float rrho = 2.0f / (r000 + rho[pi + sJ_p]);\n"
"        float dudx_p = (u_vel[ui + sJ_u] - u_vel[ui + sJ_u - 1u]) * rdx_i;\n"
"        float dwdz_p = (w_vel[wi + sJ_g] - w_vel[wi + sJ_g - sK_g]) * rdz_k;\n"
"        float tyyp = mu[gi + sJ_g] * (p.foth * dp[gi + sJ_g] - 2.0f * (dudx_p + dwdz_p));\n"
"        float dudx_m = (u_vel[ui] - u_vel[ui - 1u]) * rdx_i;\n"
"        float dwdz_m = (w_vel[wi] - w_vel[wi - sK_g]) * rdz_k;\n"
"        float tyym = m000 * (p.foth * d000 - 2.0f * (dudx_m + dwdz_m));\n"
"        float vtrm = rdx_i * (txyp - txym) + rdyn_j * (tyyp - tyym) + rdz_k * (tyzp - tyzm);\n"
"        fvy[gi] = 0.25f * (uomz - womx) - gy_i + rrho * (gy_i * rho0_k - vtrm);\n"
"    }\n"
"\n"
"    // 3. FVZ (I=1..IBAR, J=1..JBAR, K=0..KBAR)\n"
"    if (I >= 1u && J >= 1u) {\n"
"        float up = u_vel[ui]        + u_vel[ui + sK_u];\n"
"        float um = u_vel[ui - 1u]   + u_vel[ui - 1u + sK_u];\n"
"        float vp = v_vel[vi]        + v_vel[vi + sK_v];\n"
"        float vm = v_vel[vi - sJ_v] + v_vel[vi - sJ_v + sK_v];\n"
"        float omyp = omy[gi],        omym = omy[gi - 1u];\n"
"        float omxp = omx[gi],        omxm = omx[gi - sJ_g];\n"
"        float txzp = txz[gi],        txzm = txz[gi - 1u];\n"
"        float tyzp = tyz[gi],        tyzm = tyz[gi - sJ_g];\n"
"        if (ic > 0) {\n"
"            int iexp = cell_edge_idx[ic_off + 3u];\n"
"            int iexm = cell_edge_idx[ic_off + 2u];\n"
"            int ieyp = cell_edge_idx[ic_off + 7u];\n"
"            int ieym = cell_edge_idx[ic_off + 6u];\n"
"            if (iexp > 0 && edge_omega[iexp].y > -1.0e5f) { omxp = edge_omega[iexp].y; tyzp = edge_tau[iexp].y; }\n"
"            if (iexm > 0 && edge_omega[iexm].z > -1.0e5f) { omxm = edge_omega[iexm].z; tyzm = edge_tau[iexm].z; }\n"
"            if (ieyp > 0 && edge_omega[ieyp].x > -1.0e5f) { omyp = edge_omega[ieyp].x; txzp = edge_tau[ieyp].x; }\n"
"            if (ieym > 0 && edge_omega[ieym].w > -1.0e5f) { omym = edge_omega[ieym].w; txzm = edge_tau[ieym].w; }\n"
"        }\n"
"        float uomy = fma(up, omyp, um * omym);\n"
"        float vomx = fma(vp, omxp, vm * omxm);\n"
"        float rrho = 2.0f / (r000 + rho[pi + sK_p]);\n"
"        float dudx_p = (u_vel[ui + sK_u] - u_vel[ui + sK_u - 1u]) * rdx_i;\n"
"        float dvdy_p = (v_vel[vi + sK_v] - v_vel[vi + sK_v - sJ_v]) * rdy_j;\n"
"        float tzzp = mu[gi + sK_g] * (p.foth * dp[gi + sK_g] - 2.0f * (dudx_p + dvdy_p));\n"
"        float dudx_m = (u_vel[ui] - u_vel[ui - 1u]) * rdx_i;\n"
"        float dvdy_m = (v_vel[vi] - v_vel[vi - sJ_v]) * rdy_j;\n"
"        float tzzm = m000 * (p.foth * d000 - 2.0f * (dudx_m + dvdy_m));\n"
"        float vtrm = rdx_i * (txzp - txzm) + rdy_j * (tyzp - tyzm) + rdzn_k * (tzzp - tzzm);\n"
"        float rho0_avg = 0.5f * (rho0_k + geom_1d[off_rho0 + K + 1u]);\n"
"        fvz[gi] = 0.25f * (vomx - uomy) - gz_i + rrho * (gz_i * rho0_avg - vtrm);\n"
"    }\n"
"}\n";

static void *aligned_shared_alloc(size_t nbytes, size_t *out_aligned_bytes) {
    size_t sz = (nbytes < APPLE_PAGE_ALIGN) ? APPLE_PAGE_ALIGN
              : ((nbytes + APPLE_PAGE_ALIGN - 1UL) & ~(APPLE_PAGE_ALIGN - 1UL));
    void *ptr = NULL;
    if (posix_memalign(&ptr, APPLE_PAGE_ALIGN, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    if (out_aligned_bytes) *out_aligned_bytes = sz;
    return ptr;
}

static void fast_f64_to_f32(const double *src, float *dst, size_t n) {
    if (n == 0) return;
    fenv_t saved;
    feholdexcept(&saved);
    vDSP_vdpsp(src, 1, dst, 1, (vDSP_Length)n);
    fesetenv(&saved);
}

static void fast_f32_to_f64(const float *src, double *dst, size_t n) {
    if (n == 0) return;
    fenv_t saved;
    feholdexcept(&saved);
    vDSP_vspdp(src, 1, dst, 1, (vDSP_Length)n);
    fesetenv(&saved);
}

static int ensure_metal_initialized(void) {
    pthread_mutex_lock(&g_init_lock);
    if (g_metal_checked) {
        int ok = g_metal_ok;
        pthread_mutex_unlock(&g_init_lock);
        return ok;
    }
    g_metal_checked = 1;
    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        g_queue = [g_device newCommandQueue];
        if (!g_queue) {
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [g_device newLibraryWithSource:kFdsMetalShaderSource options:opts error:&err];
        if (!lib) {
            fprintf(stderr, " [Apple Metal] Phase 1 shader compilation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        id<MTLLibrary> lib2 = [g_device newLibraryWithSource:kFdsPhase2ShaderSource options:opts error:&err];
        if (!lib2) {
            fprintf(stderr, " [Apple Metal] Phase 2 shader compilation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        #define MAKE_PSO(library, var, fn_name) do { \
            id<MTLFunction> fn = [library newFunctionWithName:@fn_name]; \
            if (!fn) { fprintf(stderr, " [Apple Metal] Missing kernel %s\n", fn_name); fesetenv(&saved_fenv); pthread_mutex_unlock(&g_init_lock); return 0; } \
            var = [g_device newComputePipelineStateWithFunction:fn error:&err]; \
            if (!var) { fprintf(stderr, " [Apple Metal] Pipeline error %s\n", fn_name); fesetenv(&saved_fenv); pthread_mutex_unlock(&g_init_lock); return 0; } \
        } while (0)

        MAKE_PSO(lib,  g_pso_pois_z_fwd,           "pois_z_fwd");
        MAKE_PSO(lib,  g_pso_pois_y_fwd_T,         "pois_y_fwd_T");
        MAKE_PSO(lib,  g_pso_pois_x_trid,          "pois_x_trid");
        MAKE_PSO(lib,  g_pso_pois_x_trid_per,      "pois_x_trid_per");
        MAKE_PSO(lib,  g_pso_pois_y_inv_T,         "pois_y_inv_T");
        MAKE_PSO(lib,  g_pso_pois_z_inv,           "pois_z_inv");

        MAKE_PSO(lib,  g_pso_radi_init_oct,        "radi_init_oct");
        MAKE_PSO(lib,  g_pso_radi_wall_out,        "radi_wall_out");
        MAKE_PSO(lib,  g_pso_radi_slice,           "radi_wavefront_slice");
        MAKE_PSO(lib,  g_pso_radi_accum_uiid,      "radi_accum_uiid");
        MAKE_PSO(lib,  g_pso_radi_wall_in,         "radi_wall_in");

        MAKE_PSO(lib2, g_pso_ht1d_cn,              "ht1d_crank_nicolson");
        MAKE_PSO(lib2, g_pso_trans_build_rhoz,     "trans_build_rhoz");
        MAKE_PSO(lib2, g_pso_trans_flux_lim,       "trans_flux_limiter_3d");
        MAKE_PSO(lib2, g_pso_trans_mw_corr,        "trans_mw_corr_3d");
        MAKE_PSO(lib2, g_pso_divg_diff_props,      "divg_diff_and_props");
        MAKE_PSO(lib2, g_pso_divg_kp_bc,           "divg_kp_ext_bc");
        MAKE_PSO(lib2, g_pso_divg_fluxes,          "divg_diff_and_kdtd_flux");
        MAKE_PSO(lib2, g_pso_divg_enthalpy_div,    "divg_enthalpy_div");
        MAKE_PSO(lib2, g_pso_divg_species_adv_dp,  "divg_species_adv_dp");
        MAKE_PSO(lib2, g_pso_velo_mudns_uc,        "velo_mudns_and_uc");
        MAKE_PSO(lib2, g_pso_velo_uc_bc,           "velo_uc_ext_bc");
        MAKE_PSO(lib2, g_pso_velo_uc_edges,        "velo_uc_fill_edges");
        MAKE_PSO(lib2, g_pso_velo_tf_x,            "velo_tf_x");
        MAKE_PSO(lib2, g_pso_velo_tf_y,            "velo_tf_y");
        MAKE_PSO(lib2, g_pso_velo_tf_z_deardorff,  "velo_tf_z_deardorff");
        MAKE_PSO(lib2, g_pso_velo_vort_stress,     "velo_vort_stress");
        MAKE_PSO(lib2, g_pso_velo_flux_xyz,        "velo_flux_xyz");
        #undef MAKE_PSO

        g_metal_ok = 1;
    }
    fesetenv(&saved_fenv);
    pthread_mutex_unlock(&g_init_lock);
    return g_metal_ok;
}

static void resolve_env_backend_once(void) {
    if (g_backend_env_checked || g_backend_explicit) return;
    g_backend_env_checked = 1;
    const char *env = getenv("FDS_BACKEND");
    if (!env || env[0] == '\0') return;
    if (strcasecmp(env, "cpu") == 0 || strcmp(env, "0") == 0) {
        g_backend_mode = FDS_BACKEND_CPU;
        g_backend_source = "env";
    } else if (strcasecmp(env, "accel") == 0 || strcasecmp(env, "amx") == 0 || strcmp(env, "1") == 0) {
        g_backend_mode = FDS_BACKEND_ACCEL;
        g_backend_source = "env";
    } else if (strcasecmp(env, "gpu") == 0 || strcasecmp(env, "metal") == 0 || strcmp(env, "2") == 0) {
        g_backend_mode = FDS_BACKEND_METAL;
        g_backend_source = "env";
    }
}

void fds_apple_set_mode(int mode) {
    g_backend_mode = mode;
    g_backend_explicit = 1;
    g_backend_source = "CLI";
}

int fds_apple_get_mode(void) {
    resolve_env_backend_once();
    return g_backend_mode;
}

void fds_apple_init_summary(int my_rank) {
    resolve_env_backend_once();
    if (g_backend_mode == FDS_BACKEND_METAL) {
        if (!ensure_metal_initialized()) {
            if (my_rank == 0) {
                fprintf(stderr, " WARNING: Metal GPU unavailable; falling back to Apple Accelerate AMX backend.\n");
            }
            g_backend_mode = FDS_BACKEND_ACCEL;
        }
    }
    if (my_rank == 0 && g_backend_mode != FDS_BACKEND_CPU) {
        @autoreleasepool {
            if (g_backend_mode == FDS_BACKEND_METAL && g_device) {
                double ws_gb = (double)[g_device recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0);
                fprintf(stderr, " Apple Silicon GPU : %s (Unified Memory=%s, MaxWorkingSet=%.1f GB, Mode=Metal4+AMX [%s])\n",
                        [[g_device name] UTF8String],
                        [g_device hasUnifiedMemory] ? "YES" : "NO",
                        ws_gb, g_backend_source);
            } else {
                fprintf(stderr, " Apple Silicon CPU : Accelerate AMX + NEON FP64 Backend Active [%s]\n",
                        g_backend_source);
            }
        }
    }
}

// ============================================================================
// 3D Fishpak Separable Eigenbasis + Batched Tridiagonal Solver (H3CZSS)
// ============================================================================

typedef struct {
    int ready;
    int L, M, N;
    int lbc, mbc, nbc;
    double dx, dy, dz, elmbda;
    double ax_bc1, cx_bcl;

    // FP64 operator & basis arrays (Accelerate AMX + Iterative Refinement residual)
    double *a_op;     // [L]
    double *b_op;     // [L]
    double *c_op;     // [L]
    double *hx;       // [L]
    double *ax_trid;  // [L] from FSH01S
    double *cx_trid;  // [L] from FSH01S
    double *fctrd_T;  // [M*N * L] transposed for unit-stride line sweep
    double *uy;       // [M * M]
    double *uz;       // [N * N]
    double *rhs64;    // [L * M * N]
    double *w1_64;    // [L * M * N]
    double *ft_64;    // [M*N * L]
    double *res64;    // [L * M * N]

    // Zero-copy Unified Memory FP32 buffers for Metal 4 GPU
    int metal_ready;
    float *uy_f32;       id<MTLBuffer> buf_uy;
    float *uz_f32;       id<MTLBuffer> buf_uz;
    float *ax_f32;       id<MTLBuffer> buf_ax;
    float *cx_f32;       id<MTLBuffer> buf_cx;
    float *fctrdT_f32;   id<MTLBuffer> buf_fctrdT;
    float *rhs_f32;      id<MTLBuffer> buf_rhs;
    float *w1_f32;       id<MTLBuffer> buf_w1;
    float *ft_f32;       id<MTLBuffer> buf_ft;
} PoisMeshCache;

static PoisMeshCache **g_pois_cache = NULL;
static int g_pois_cap = 0;
static pthread_mutex_t g_pois_lock = PTHREAD_MUTEX_INITIALIZER;

static void build_1d_fishpak_basis(int n, double d, int bc, double *U, double *lam) {
    const double pi = acos(-1.0);
    const double norm0 = 1.0 / sqrt((double)n);
    const double norm1 = sqrt(2.0 / (double)n);
    const double d2i = 4.0 / (d * d);
    memset(U, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int m = 1; m <= n; ++m) {
        double theta = 0.0;
        double *col = U + (size_t)(m - 1) * (size_t)n;
        switch (bc) {
            case 0: // Periodic
                if (m == 1) {
                    theta = 0.0;
                    for (int i = 0; i < n; ++i) col[i] = norm0;
                } else if ((n % 2 == 0) && m == n) {
                    theta = pi;
                    for (int i = 0; i < n; ++i) col[i] = norm0 * cos(theta * (double)i);
                } else if (m % 2 == 0) {
                    theta = 2.0 * pi * (double)(m / 2) / (double)n;
                    for (int i = 0; i < n; ++i) col[i] = norm1 * sin(theta * (double)i);
                } else {
                    theta = 2.0 * pi * (double)((m - 1) / 2) / (double)n;
                    for (int i = 0; i < n; ++i) col[i] = norm1 * cos(theta * (double)i);
                }
                break;
            case 3: // Neumann-Neumann (BC_NN)
                theta = pi * (double)(m - 1) / (double)n;
                if (m == 1) {
                    for (int i = 0; i < n; ++i) col[i] = norm0;
                } else {
                    for (int i = 0; i < n; ++i) col[i] = norm1 * cos(theta * ((double)i + 0.5));
                }
                break;
            case 1: // Dirichlet-Dirichlet (BC_DD)
                theta = pi * (double)m / (double)n;
                for (int i = 0; i < n; ++i) {
                    double s = sin(theta * ((double)i + 0.5));
                    col[i] = (m == n) ? (norm0 * s) : (norm1 * s);
                }
                break;
            case 2: // Dirichlet-Neumann (BC_DN)
                theta = pi * ((double)m - 0.5) / (double)n;
                for (int i = 0; i < n; ++i) col[i] = norm1 * sin(theta * ((double)i + 0.5));
                break;
            case 4: // Neumann-Dirichlet (BC_ND)
                theta = pi * ((double)m - 0.5) / (double)n;
                for (int i = 0; i < n; ++i) col[i] = norm1 * cos(theta * ((double)i + 0.5));
                break;
        }
        double sh = sin(0.5 * theta);
        lam[m - 1] = -d2i * sh * sh;
    }
}

static PoisMeshCache *get_pois_cache(
    int nm, int L, int M, int N, int ldimf,
    const double *save_f, const double *hx_f)
{
    (void)ldimf;
    pthread_mutex_lock(&g_pois_lock);
    if (nm >= g_pois_cap) {
        int new_cap = (nm + 16);
        PoisMeshCache **nc = (PoisMeshCache **)calloc((size_t)new_cap, sizeof(PoisMeshCache *));
        if (g_pois_cache) {
            memcpy(nc, g_pois_cache, (size_t)g_pois_cap * sizeof(PoisMeshCache *));
            free(g_pois_cache);
        }
        g_pois_cache = nc;
        g_pois_cap = new_cap;
    }
    if (!g_pois_cache[nm]) {
        g_pois_cache[nm] = (PoisMeshCache *)calloc(1UL, sizeof(PoisMeshCache));
    }
    PoisMeshCache *c = g_pois_cache[nm];

    // save_f points to SAVE1(-3), so SAVE1(idx) == save_f[idx + 3]
    double dx     = save_f[2 + 3];
    int lp        = (int)llround(save_f[4 + 3]);
    double dy     = save_f[5 + 3];
    int mp        = (int)llround(save_f[7 + 3]);
    double dz     = save_f[8 + 3];
    int np        = (int)llround(save_f[10 + 3]);
    double elmbda = save_f[11 + 3];
    int lbc = lp - 1, mbc = mp - 1, nbc = np - 1;

    if (c->ready && c->L == L && c->M == M && c->N == N &&
        c->lbc == lbc && c->mbc == mbc && c->nbc == nbc &&
        c->dx == dx && c->dy == dy && c->dz == dz) {
        if (g_backend_mode == FDS_BACKEND_METAL && !c->metal_ready && ensure_metal_initialized()) {
            // Fall through below only if Metal buffers still need binding
        } else {
            pthread_mutex_unlock(&g_pois_lock);
            return c;
        }
    }

    size_t LMN = (size_t)L * (size_t)M * (size_t)N;
    size_t MN  = (size_t)M * (size_t)N;

    if (!c->ready) {
        c->L = L; c->M = M; c->N = N;
        c->lbc = lbc; c->mbc = mbc; c->nbc = nbc;
        c->dx = dx; c->dy = dy; c->dz = dz; c->elmbda = elmbda;

        c->a_op    = (double *)calloc((size_t)L, sizeof(double));
        c->b_op    = (double *)calloc((size_t)L, sizeof(double));
        c->c_op    = (double *)calloc((size_t)L, sizeof(double));
        c->hx      = (double *)calloc((size_t)L, sizeof(double));
        c->ax_trid = (double *)calloc((size_t)L, sizeof(double));
        c->cx_trid = (double *)calloc((size_t)L, sizeof(double));
        c->fctrd_T = (double *)calloc(MN * (size_t)L, sizeof(double));
        c->uy      = (double *)calloc((size_t)M * (size_t)M, sizeof(double));
        c->uz      = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        c->rhs64   = (double *)calloc(LMN, sizeof(double));
        c->w1_64   = (double *)calloc(LMN, sizeof(double));
        c->ft_64   = (double *)calloc(MN * (size_t)L, sizeof(double));
        c->res64   = (double *)calloc(LMN, sizeof(double));

        // Exact H3CZIS operator construction from HX(0..L+1) (supports uniform & stretched grids)
        double dlxsqr = 1.0 / (dx * dx);
        for (int i = 0; i < L; ++i) {
            double hm = 0.5 * (hx_f[i] + hx_f[i + 1]);
            double hp = 0.5 * (hx_f[i + 1] + hx_f[i + 2]);
            c->a_op[i] = dlxsqr / (hx_f[i + 1] * hm);
            c->c_op[i] = dlxsqr / (hx_f[i + 1] * hp);
            c->b_op[i] = -(c->a_op[i] + c->c_op[i]) + elmbda;
            c->hx[i]   = hx_f[i + 1];
        }
        c->ax_bc1 = c->a_op[0];
        c->cx_bcl = c->c_op[L - 1];

        switch (lp) {
            case 2: // BC_DD
                c->b_op[0]     -= c->a_op[0];
                c->b_op[L - 1] -= c->c_op[L - 1];
                break;
            case 3: // BC_DN
                c->b_op[0]     -= c->a_op[0];
                c->b_op[L - 1] += c->c_op[L - 1];
                break;
            case 4: // BC_NN
                c->b_op[0]     += c->a_op[0];
                c->b_op[L - 1] += c->c_op[L - 1];
                break;
            case 5: // BC_ND
                c->b_op[0]     += c->a_op[0];
                c->b_op[L - 1] -= c->c_op[L - 1];
                break;
        }

        // Copy tridiagonal arrays and apply FSH01S periodic folding if lbc == 0
        double *b_trid = (double *)calloc((size_t)L, sizeof(double));
        for (int i = 0; i < L; ++i) {
            c->ax_trid[i] = c->a_op[i];
            b_trid[i]     = c->b_op[i];
            c->cx_trid[i] = c->c_op[i];
        }
        if (L > 1 && lbc == 0) {
            int lh = (L + 1) / 2;
            int lodd = (2 * lh == L) ? 2 : 1;
            c->cx_trid[lh - 2] = 0.0;
            c->ax_trid[lh - 1] = 0.0;
            c->cx_trid[lh - 1] = 2.0 * c->cx_trid[lh - 1];
            if (lodd == 1) {
                b_trid[lh - 2] -= c->ax_trid[lh - 2];
                b_trid[L - 1]  += c->ax_trid[L - 1];
            } else {
                c->ax_trid[L - 1] = c->cx_trid[lh - 1];
            }
        }

        double *lamy = (double *)calloc((size_t)M, sizeof(double));
        double *lamz = (double *)calloc((size_t)N, sizeof(double));
        build_1d_fishpak_basis(M, dy, mbc, c->uy, lamy);
        build_1d_fishpak_basis(N, dz, nbc, c->uz, lamz);

        // Self-consistent exact FSH01S Thomas prefactorization for every (j, k) mode
        double bmax = fabs(b_trid[0]);
        for (int i = 1; i < L; ++i) {
            if (fabs(b_trid[i]) > bmax) bmax = fabs(b_trid[i]);
        }
        const double eps = 2.2204460492503131e-16;

        for (int k = 0; k < N; ++k) {
            for (int j = 0; j < M; ++j) {
                size_t line = (size_t)j + (size_t)k * (size_t)M;
                double shift = lamy[j] + lamz[k];
                double prev_fc = 1.0 / (b_trid[0] + shift);
                c->fctrd_T[line + 0UL * MN] = prev_fc;
                for (int i = 1; i < L - 1; ++i) {
                    double den = (b_trid[i] + shift) - c->ax_trid[i] * c->cx_trid[i - 1] * prev_fc;
                    prev_fc = 1.0 / den;
                    c->fctrd_T[line + (size_t)i * MN] = prev_fc;
                }
                double denL = (b_trid[L - 1] + shift) - c->ax_trid[L - 1] * c->cx_trid[L - 2] * prev_fc;
                if (j == 0 && k == 0 && fabs(denL / bmax) <= 10.0 * eps) {
                    denL = bmax;
                }
                c->fctrd_T[line + (size_t)(L - 1) * MN] = 1.0 / denL;
            }
        }

        free(b_trid);
        free(lamy);
        free(lamz);
        c->ready = 1;
    }

    if (g_backend_mode == FDS_BACKEND_METAL && !c->metal_ready && ensure_metal_initialized()) {
        fenv_t saved_fenv;
        feholdexcept(&saved_fenv);
        @autoreleasepool {
            size_t sz = 0;
            #define ALLOC_SHARED_BUF(ptr_field, buf_field, count) do { \
                ptr_field = (float *)aligned_shared_alloc((size_t)(count) * sizeof(float), &sz); \
                buf_field = [g_device newBufferWithBytesNoCopy:ptr_field length:sz options:MTLResourceStorageModeShared deallocator:nil]; \
            } while (0)

            ALLOC_SHARED_BUF(c->uy_f32,     c->buf_uy,     (size_t)M * (size_t)M);
            ALLOC_SHARED_BUF(c->uz_f32,     c->buf_uz,     (size_t)N * (size_t)N);
            ALLOC_SHARED_BUF(c->ax_f32,     c->buf_ax,     (size_t)L);
            ALLOC_SHARED_BUF(c->cx_f32,     c->buf_cx,     (size_t)L);
            ALLOC_SHARED_BUF(c->fctrdT_f32, c->buf_fctrdT, MN * (size_t)L);
            ALLOC_SHARED_BUF(c->rhs_f32,    c->buf_rhs,    LMN);
            ALLOC_SHARED_BUF(c->w1_f32,     c->buf_w1,     LMN);
            ALLOC_SHARED_BUF(c->ft_f32,     c->buf_ft,     MN * (size_t)L);
            #undef ALLOC_SHARED_BUF

            for (size_t idx = 0; idx < (size_t)M * (size_t)M; ++idx) c->uy_f32[idx] = (float)c->uy[idx];
            for (size_t idx = 0; idx < (size_t)N * (size_t)N; ++idx) c->uz_f32[idx] = (float)c->uz[idx];
            for (int i = 0; i < L; ++i) {
                c->ax_f32[i] = (float)c->ax_trid[i];
                c->cx_f32[i] = (float)c->cx_trid[i];
            }
            for (size_t idx = 0; idx < MN * (size_t)L; ++idx) c->fctrdT_f32[idx] = (float)c->fctrd_T[idx];
            c->metal_ready = 1;
        }
        fesetenv(&saved_fenv);
    }

    pthread_mutex_unlock(&g_pois_lock);
    return c;
}

// Compute exact 7-point discrete operator residual r = rhs_bc - L(u) in FP64
static double compute_pois_residual_fp64(const PoisMeshCache *c, const double *rhs_bc, const double *u, double *r) {
    const int L = c->L, M = c->M, N = c->N;
    const int lbc = c->lbc, mbc = c->mbc, nbc = c->nbc;
    const double d2y = 1.0 / (c->dy * c->dy);
    const double d2z = 1.0 / (c->dz * c->dz);

    const double ym0 = (mbc == 1 || mbc == 2) ? -3.0 : -1.0;
    const double ymN = (mbc == 1 || mbc == 4) ? -3.0 : -1.0;
    const double zm0 = (nbc == 1 || nbc == 2) ? -3.0 : -1.0;
    const double zmN = (nbc == 1 || nbc == 4) ? -3.0 : -1.0;

    const size_t sJ = (size_t)L;
    const size_t sK = (size_t)L * (size_t)M;
    double max_r = 0.0;

    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            size_t base = (size_t)j * sJ + (size_t)k * sK;
            for (int i = 0; i < L; ++i) {
                size_t idx = base + (size_t)i;
                double uc = u[idx];

                // X operator (supports stretched HX and periodic wraparound)
                double lx = c->b_op[i] * uc;
                if (i > 0) {
                    lx += c->a_op[i] * u[idx - 1];
                } else if (lbc == 0) {
                    lx += c->a_op[0] * u[base + (size_t)(L - 1)];
                }
                if (i < L - 1) {
                    lx += c->c_op[i] * u[idx + 1];
                } else if (lbc == 0) {
                    lx += c->c_op[L - 1] * u[base];
                }

                // Y operator
                double ly = 0.0;
                if (M > 1) {
                    if (j > 0 && j < M - 1) {
                        ly = d2y * (u[idx - sJ] - 2.0 * uc + u[idx + sJ]);
                    } else if (j == 0) {
                        if (mbc == 0) ly = d2y * (u[idx + (size_t)(M - 1) * sJ] - 2.0 * uc + u[idx + sJ]);
                        else          ly = d2y * (ym0 * uc + u[idx + sJ]);
                    } else {
                        if (mbc == 0) ly = d2y * (u[idx - sJ] - 2.0 * uc + u[idx - (size_t)(M - 1) * sJ]);
                        else          ly = d2y * (u[idx - sJ] + ymN * uc);
                    }
                }

                // Z operator
                double lz = 0.0;
                if (N > 1) {
                    if (k > 0 && k < N - 1) {
                        lz = d2z * (u[idx - sK] - 2.0 * uc + u[idx + sK]);
                    } else if (k == 0) {
                        if (nbc == 0) lz = d2z * (u[idx + (size_t)(N - 1) * sK] - 2.0 * uc + u[idx + sK]);
                        else          lz = d2z * (zm0 * uc + u[idx + sK]);
                    } else {
                        if (nbc == 0) lz = d2z * (u[idx - sK] - 2.0 * uc + u[idx - (size_t)(N - 1) * sK]);
                        else          lz = d2z * (u[idx - sK] + zmN * uc);
                    }
                }

                double rv = rhs_bc[idx] - (lx + ly + lz);
                r[idx] = rv;
                double arv = fabs(rv);
                if (arv > max_r) max_r = arv;
            }
        }
    }
    return max_r;
}

static double subtract_hx_weighted_mean(const PoisMeshCache *c, double *f) {
    const int L = c->L, M = c->M, N = c->N;
    double s1 = 0.0, s3 = 0.0;
    for (int i = 0; i < L; ++i) s3 += c->hx[i];
    s3 *= (double)M * (double)N;

    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            const double *col = f + (size_t)j * (size_t)L + (size_t)k * (size_t)L * (size_t)M;
            for (int i = 0; i < L; ++i) {
                s1 += c->hx[i] * col[i];
            }
        }
    }
    double pert = s1 / s3;
    size_t total = (size_t)L * (size_t)M * (size_t)N;
    for (size_t idx = 0; idx < total; ++idx) f[idx] -= pert;
    return pert;
}

static void run_metal_pois_pass(PoisMeshCache *c) {
    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        struct { uint32_t L, M, N, MN; } p = {
            (uint32_t)c->L, (uint32_t)c->M, (uint32_t)c->N, (uint32_t)(c->M * c->N)
        };
        uint32_t LM = p.L * p.M;

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Forward Z
        [enc setComputePipelineState:g_pso_pois_z_fwd];
        [enc setBuffer:c->buf_rhs offset:0 atIndex:0];
        [enc setBuffer:c->buf_w1  offset:0 atIndex:1];
        [enc setBuffer:c->buf_uz  offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p)  atIndex:3];
        [enc dispatchThreads:MTLSizeMake(LM, p.N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. Forward Y + Transpose
        [enc setComputePipelineState:g_pso_pois_y_fwd_T];
        [enc setBuffer:c->buf_w1 offset:0 atIndex:0];
        [enc setBuffer:c->buf_ft offset:0 atIndex:1];
        [enc setBuffer:c->buf_uy offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(p.M, p.N, p.L) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 3. Coalesced Batched X Tridiagonal Solve
        id<MTLComputePipelineState> pso_x = (c->lbc == 0) ? g_pso_pois_x_trid_per : g_pso_pois_x_trid;
        [enc setComputePipelineState:pso_x];
        [enc setBuffer:c->buf_ft     offset:0 atIndex:0];
        [enc setBuffer:c->buf_ax     offset:0 atIndex:1];
        [enc setBuffer:c->buf_cx     offset:0 atIndex:2];
        [enc setBuffer:c->buf_fctrdT offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p)     atIndex:4];
        [enc dispatchThreads:MTLSizeMake(p.MN, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 4. Inverse Y from Transposed FT
        [enc setComputePipelineState:g_pso_pois_y_inv_T];
        [enc setBuffer:c->buf_ft offset:0 atIndex:0];
        [enc setBuffer:c->buf_w1 offset:0 atIndex:1];
        [enc setBuffer:c->buf_uy offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(p.L, p.M, p.N) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 5. Inverse Z
        [enc setComputePipelineState:g_pso_pois_z_inv];
        [enc setBuffer:c->buf_w1  offset:0 atIndex:0];
        [enc setBuffer:c->buf_rhs offset:0 atIndex:1];
        [enc setBuffer:c->buf_uz  offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p)  atIndex:3];
        [enc dispatchThreads:MTLSizeMake(LM, p.N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved_fenv);
}

static void run_accel_pois_fp64(PoisMeshCache *c, double *f_inout) {
    const int L = c->L, M = c->M, N = c->N;
    const int LM = L * M;
    const size_t MN = (size_t)M * (size_t)N;

    // 1. Forward Z via single AMX DGEMM: w1(LM x N) = f(LM x N) * uz(N x N)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                LM, N, N, 1.0, f_inout, LM, c->uz, N, 0.0, c->w1_64, LM);

    // 2. Forward Y via batched DGEMM + transpose into ft_64(MN x L)
    dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t pz) {
        double *w1_slice = c->w1_64 + pz * (size_t)LM;
        double *tmp_slice = f_inout + pz * (size_t)LM;
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    L, M, M, 1.0, w1_slice, L, c->uy, M, 0.0, tmp_slice, L);
        for (int i = 0; i < L; ++i) {
            double *dst = c->ft_64 + pz * (size_t)M + (size_t)i * MN;
            for (int py = 0; py < M; ++py) {
                dst[py] = tmp_slice[i + py * L];
            }
        }
    });

    // 3. Vectorized unit-stride Batched Thomas across all M*N lines
    const double *ax = c->ax_trid;
    const double *cx = c->cx_trid;
    const double *fctrdT = c->fctrd_T;
    double *ft = c->ft_64;

    if (c->lbc != 0) {
        size_t chunk = (MN + 7UL) / 8UL;
        if (chunk < 64UL) chunk = MN;
        size_t nchunks = (MN + chunk - 1UL) / chunk;
        dispatch_apply(nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t cid) {
            size_t l0 = cid * chunk;
            size_t l1 = l0 + chunk;
            if (l1 > MN) l1 = MN;
            for (size_t l = l0; l < l1; ++l) ft[l] *= fctrdT[l];
            for (int i = 1; i < L; ++i) {
                const double axi = ax[i];
                double *cur = ft + (size_t)i * MN;
                const double *prv = ft + (size_t)(i - 1) * MN;
                const double *fc  = fctrdT + (size_t)i * MN;
                for (size_t l = l0; l < l1; ++l) {
                    cur[l] = (cur[l] - axi * prv[l]) * fc[l];
                }
            }
            for (int i = L - 2; i >= 0; --i) {
                const double cxi = cx[i];
                double *cur = ft + (size_t)i * MN;
                const double *nxt = ft + (size_t)(i + 1) * MN;
                const double *fc  = fctrdT + (size_t)i * MN;
                for (size_t l = l0; l < l1; ++l) {
                    cur[l] -= cxi * fc[l] * nxt[l];
                }
            }
        });
    } else {
        int lh = (L + 1) / 2;
        int lq = (lh - 1) / 2;
        for (int i = 1; i <= lq; ++i) {
            double *p_i    = ft + (size_t)(i - 1) * MN;
            double *p_2lhi = ft + (size_t)(2 * lh - i - 1) * MN;
            double *p_lhi  = ft + (size_t)(lh - i - 1) * MN;
            double *p_lhpi = ft + (size_t)(lh + i - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double wi    = p_i[l]   - p_2lhi[l];
                double wlhi  = p_lhi[l] - p_lhpi[l];
                double wlhpi = wlhi + 2.0 * p_lhpi[l];
                double w2lhi = wi   + 2.0 * p_2lhi[l];
                p_i[l] = wlhi; p_lhi[l] = wi; p_lhpi[l] = wlhpi; p_2lhi[l] = w2lhi;
            }
        }
        for (size_t l = 0; l < MN; ++l) ft[(size_t)(lh - 1) * MN + l] *= 2.0;
        if ((L % 2) == 0) {
            for (size_t l = 0; l < MN; ++l) ft[(size_t)(L - 1) * MN + l] *= 2.0;
        }
        if ((lh % 2) == 0) {
            double *p1 = ft + (size_t)(lh / 2 - 1) * MN;
            double *p2 = ft + (size_t)((3 * lh) / 2 - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double t1 = p1[l], t2 = p2[l];
                p1[l] = t1 - t2;
                p2[l] = t1 + 2.0 * t2;
            }
        }
        for (size_t l = 0; l < MN; ++l) ft[l] = 0.5 * ft[l] * fctrdT[l];
        for (int i = 1; i < L; ++i) {
            const double axi = ax[i];
            double *cur = ft + (size_t)i * MN;
            const double *prv = ft + (size_t)(i - 1) * MN;
            const double *fc  = fctrdT + (size_t)i * MN;
            for (size_t l = 0; l < MN; ++l) cur[l] = (0.5 * cur[l] - axi * prv[l]) * fc[l];
        }
        for (int i = L - 2; i >= 0; --i) {
            const double cxi = cx[i];
            double *cur = ft + (size_t)i * MN;
            const double *nxt = ft + (size_t)(i + 1) * MN;
            const double *fc  = fctrdT + (size_t)i * MN;
            for (size_t l = 0; l < MN; ++l) cur[l] -= cxi * fc[l] * nxt[l];
        }
        for (int i = 1; i <= lq; ++i) {
            double *p_i    = ft + (size_t)(i - 1) * MN;
            double *p_2lhi = ft + (size_t)(2 * lh - i - 1) * MN;
            double *p_lhi  = ft + (size_t)(lh - i - 1) * MN;
            double *p_lhpi = ft + (size_t)(lh + i - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double fi    = p_lhpi[l] + p_i[l];
                double flhi  = p_2lhi[l] + p_lhi[l];
                double f2lhi = 2.0 * p_2lhi[l] - flhi;
                double flhpi = 2.0 * p_lhpi[l] - fi;
                p_i[l] = flhi; p_lhi[l] = fi; p_lhpi[l] = flhpi; p_2lhi[l] = f2lhi;
            }
        }
        if ((lh % 2) == 0) {
            double *p1 = ft + (size_t)(lh / 2 - 1) * MN;
            double *p2 = ft + (size_t)((3 * lh) / 2 - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double t1 = p1[l], t2 = p2[l];
                double v1 = t2 + t1;
                p1[l] = v1;
                p2[l] = 2.0 * t2 - v1;
            }
        }
    }

    // 4. Untranspose + Inverse Y via batched DGEMM: w1_slice(L x M) = tmp(L x M) * uy^T(M x M)
    dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t pz) {
        double *tmp_slice = f_inout + pz * (size_t)LM;
        double *w1_slice  = c->w1_64 + pz * (size_t)LM;
        for (int i = 0; i < L; ++i) {
            const double *src = c->ft_64 + pz * (size_t)M + (size_t)i * MN;
            for (int py = 0; py < M; ++py) {
                tmp_slice[i + py * L] = src[py];
            }
        }
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                    L, M, M, 1.0, tmp_slice, L, c->uy, M, 0.0, w1_slice, L);
    });

    // 5. Inverse Z via single AMX DGEMM: f_inout(LM x N) = w1(LM x N) * uz^T(N x N)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                LM, N, N, 1.0, c->w1_64, LM, c->uz, N, 0.0, f_inout, LM);
}

int fds_apple_pois3d_solve(
    int nm,
    const double *bdxs, const double *bdxf,
    const double *bdys, const double *bdyf,
    const double *bdzs, const double *bdzf,
    int ldimf, int mdimf,
    double *f_arr, double *pertrb,
    const double *save_f, const double *hx_f)
{
    if (g_backend_mode == FDS_BACKEND_CPU) return 0;

    // Check SAVE1(1) == 0
    if (fabs(save_f[1 + 3]) >= 1.0e-12) return 0;

    int L = (int)llround(save_f[3 + 3]);
    int M = (int)llround(save_f[6 + 3]);
    int N = (int)llround(save_f[9 + 3]);
    if (L < 3 || M < 3 || N < 3) return 0;

    PoisMeshCache *c = get_pois_cache(nm, L, M, N, ldimf, save_f, hx_f);
    if (!c) return 0;

    const int lp = c->lbc + 1, mp = c->mbc + 1, np = c->nbc + 1;
    const double dlyrcp = 1.0 / c->dy, twdysq = 2.0 / (c->dy * c->dy);
    const double dlzrcp = 1.0 / c->dz, twdzsq = 2.0 / (c->dz * c->dz);
    const size_t LMN = (size_t)L * (size_t)M * (size_t)N;

    // Pack interior F(1:L, 1:M, 1:N) from padded F(ldimf, mdimf, *) and apply BCs
    double *rhs = c->rhs64;
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            const double *src = f_arr + (size_t)j * (size_t)ldimf + (size_t)k * (size_t)ldimf * (size_t)mdimf;
            double *dst = rhs + (size_t)j * (size_t)L + (size_t)k * (size_t)L * (size_t)M;
            memcpy(dst, src, (size_t)L * sizeof(double));
        }
    }

    // X boundaries (bdxs/bdxf have leading dimension mdimf)
    if (lp == 2 || lp == 3) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[0 + j * L + k * L * M] -= 2.0 * bdxs[j + k * mdimf] * c->ax_bc1;
    }
    if (lp == 4 || lp == 5) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[0 + j * L + k * L * M] += c->ax_bc1 * c->dx * bdxs[j + k * mdimf];
    }
    if (lp == 2 || lp == 5) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[(L - 1) + j * L + k * L * M] -= 2.0 * bdxf[j + k * mdimf] * c->cx_bcl;
    }
    if (lp == 3 || lp == 4) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[(L - 1) + j * L + k * L * M] -= c->cx_bcl * c->dx * bdxf[j + k * mdimf];
    }

    // Y boundaries (bdys/bdyf have leading dimension ldimf)
    if (mp == 2 || mp == 3) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + 0 * L + k * L * M] -= bdys[i + k * ldimf] * twdysq;
    }
    if (mp == 4 || mp == 5) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + 0 * L + k * L * M] += bdys[i + k * ldimf] * dlyrcp;
    }
    if (mp == 2 || mp == 5) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + (M - 1) * L + k * L * M] -= bdyf[i + k * ldimf] * twdysq;
    }
    if (mp == 3 || mp == 4) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + (M - 1) * L + k * L * M] -= bdyf[i + k * ldimf] * dlyrcp;
    }

    // Z boundaries (bdzs/bdzf have leading dimension ldimf)
    if (np == 2 || np == 3) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + 0 * L * M] -= bdzs[i + j * ldimf] * twdzsq;
    }
    if (np == 4 || np == 5) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + 0 * L * M] += bdzs[i + j * ldimf] * dlzrcp;
    }
    if (np == 2 || np == 5) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + (N - 1) * L * M] -= bdzf[i + j * ldimf] * twdzsq;
    }
    if (np == 3 || np == 4) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + (N - 1) * L * M] -= bdzf[i + j * ldimf] * dlzrcp;
    }

    int singular = ((lp == 1 || lp == 4) && (mp == 1 || mp == 4) &&
                    (np == 1 || np == 4) && fabs(c->elmbda) < 1.0e-12);
    *pertrb = 0.0;
    if (singular) {
        *pertrb = subtract_hx_weighted_mean(c, rhs);
    }

    int force_metal_pois = 0;
    const char *fmp = getenv("FDS_METAL_POIS_FORCE");
    if (fmp && atoi(fmp) != 0) force_metal_pois = 1;

    if (g_backend_mode == FDS_BACKEND_METAL && c->metal_ready && (LMN >= 1000000UL || force_metal_pois)) {
        // Save rhs_bc in res64 for FP64 defect-correction pass
        double max_b = 0.0;
        for (size_t idx = 0; idx < LMN; ++idx) {
            double v = rhs[idx];
            c->res64[idx] = v;
            double av = fabs(v);
            if (av > max_b) max_b = av;
        }
        if (max_b > 0.0) {
            double inv_b = 1.0 / max_b;
            for (size_t idx = 0; idx < LMN; ++idx) c->rhs_f32[idx] = (float)(c->res64[idx] * inv_b);
            run_metal_pois_pass(c);
            for (size_t idx = 0; idx < LMN; ++idx) rhs[idx] = (double)c->rhs_f32[idx] * max_b;
            if (singular) subtract_hx_weighted_mean(c, rhs);

            // Pass 2: FP64 residual iterative refinement -> ~1e-13 accuracy
            double max_r = compute_pois_residual_fp64(c, c->res64, rhs, c->w1_64);
            if (singular && max_r > 0.0) {
                subtract_hx_weighted_mean(c, c->w1_64);
                max_r = 0.0;
                for (size_t idx = 0; idx < LMN; ++idx) {
                    double av = fabs(c->w1_64[idx]);
                    if (av > max_r) max_r = av;
                }
            }
            if (max_r > 1.0e-14 * max_b && max_r > 0.0) {
                double inv_r = 1.0 / max_r;
                for (size_t idx = 0; idx < LMN; ++idx) c->rhs_f32[idx] = (float)(c->w1_64[idx] * inv_r);
                run_metal_pois_pass(c);
                for (size_t idx = 0; idx < LMN; ++idx) rhs[idx] += (double)c->rhs_f32[idx] * max_r;
            }
        } else {
            memset(rhs, 0, LMN * sizeof(double));
        }
    } else {
        run_accel_pois_fp64(c, rhs);
    }

    if (singular) {
        subtract_hx_weighted_mean(c, rhs);
    }

    // Scatter back into F(1:L, 1:M, 1:N)
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            double *dst = f_arr + (size_t)j * (size_t)ldimf + (size_t)k * (size_t)ldimf * (size_t)mdimf;
            const double *src = rhs + (size_t)j * (size_t)L + (size_t)k * (size_t)L * (size_t)M;
            memcpy(dst, src, (size_t)L * sizeof(double));
        }
    }
    return 1;
}

// ============================================================================
// Metal 4 Zero-Copy Unified Memory Octant-Fused Wavefront DOM Radiation Solver
// ============================================================================

typedef struct {
    int ready;
    int ibar, jbar, kbar;
    int nx_g, ny_g, nz_g;
    int n_walls;
    int n_cells_ic;
    int n_slices;

    int *slice_ptr;         // [n_slices + 1] host offsets
    int *slice_ijk;         id<MTLBuffer> buf_slice_ijk;
    int *cell_index;        id<MTLBuffer> buf_cell_index;
    uint8_t *cell_solid;    id<MTLBuffer> buf_cell_solid;
    float *dx;              id<MTLBuffer> buf_dx;
    float *dy;              id<MTLBuffer> buf_dy;
    float *dz;              id<MTLBuffer> buf_dz;
    float *extcoe;          id<MTLBuffer> buf_extcoe;
    float *rte_src;         id<MTLBuffer> buf_rte_src;
    float *uiid;            id<MTLBuffer> buf_uiid;
    float *il_oct;          id<MTLBuffer> buf_il_oct;
    float *cell_ilw_oct;    id<MTLBuffer> buf_cell_ilw_oct;
    int *wall_info;         id<MTLBuffer> buf_wall_info;
    float *wall_rad_out;    id<MTLBuffer> buf_wall_rad_out;
    float *wall_il_gas;     id<MTLBuffer> buf_wall_il_gas;
    float *ang_params;      id<MTLBuffer> buf_ang_params;
} RadiMeshCache;

static RadiMeshCache **g_radi_cache = NULL;
static int g_radi_cap = 0;
static pthread_mutex_t g_radi_lock = PTHREAD_MUTEX_INITIALIZER;

static RadiMeshCache *get_radi_cache(
    int nm, int ibar, int jbar, int kbar,
    int n_walls, int n_cells_ic,
    const double *dx64, const double *dy64, const double *dz64)
{
    pthread_mutex_lock(&g_radi_lock);
    if (nm >= g_radi_cap) {
        int new_cap = nm + 16;
        RadiMeshCache **nc = (RadiMeshCache **)calloc((size_t)new_cap, sizeof(RadiMeshCache *));
        if (g_radi_cache) {
            memcpy(nc, g_radi_cache, (size_t)g_radi_cap * sizeof(RadiMeshCache *));
            free(g_radi_cache);
        }
        g_radi_cache = nc;
        g_radi_cap = new_cap;
    }
    if (!g_radi_cache[nm]) {
        g_radi_cache[nm] = (RadiMeshCache *)calloc(1UL, sizeof(RadiMeshCache));
    }
    RadiMeshCache *c = g_radi_cache[nm];
    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    int wc_alloc = (n_walls > 0) ? n_walls : 1;
    int ic_alloc = (n_cells_ic > 0) ? n_cells_ic : 1;

    if (c->ready && c->ibar == ibar && c->jbar == jbar && c->kbar == kbar &&
        c->n_walls >= wc_alloc && c->n_cells_ic >= ic_alloc) {
        pthread_mutex_unlock(&g_radi_lock);
        return c;
    }

    if (!ensure_metal_initialized()) {
        pthread_mutex_unlock(&g_radi_lock);
        return NULL;
    }

    c->ibar = ibar; c->jbar = jbar; c->kbar = kbar;
    c->nx_g = nx_g; c->ny_g = ny_g; c->nz_g = nz_g;
    c->n_walls = wc_alloc;
    c->n_cells_ic = ic_alloc;
    c->n_slices = ibar + jbar + kbar - 2;

    size_t n_int = (size_t)ibar * (size_t)jbar * (size_t)kbar;
    size_t n_tot = (size_t)nx_g * (size_t)ny_g * (size_t)nz_g;

    c->slice_ptr = (int *)calloc((size_t)(c->n_slices + 1), sizeof(int));

    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        size_t sz = 0;
        #define ALLOC_RBUF(ptr_field, type_t, buf_field, count) do { \
            ptr_field = (type_t *)aligned_shared_alloc((size_t)(count) * sizeof(type_t), &sz); \
            buf_field = [g_device newBufferWithBytesNoCopy:ptr_field length:sz options:MTLResourceStorageModeShared deallocator:nil]; \
        } while (0)

        ALLOC_RBUF(c->slice_ijk,     int,     c->buf_slice_ijk,     n_int * 3UL);
        ALLOC_RBUF(c->cell_index,    int,     c->buf_cell_index,    n_tot);
        ALLOC_RBUF(c->cell_solid,    uint8_t, c->buf_cell_solid,    (size_t)(ic_alloc + 1));
        ALLOC_RBUF(c->dx,            float,   c->buf_dx,            (size_t)nx_g);
        ALLOC_RBUF(c->dy,            float,   c->buf_dy,            (size_t)ny_g);
        ALLOC_RBUF(c->dz,            float,   c->buf_dz,            (size_t)nz_g);
        ALLOC_RBUF(c->extcoe,        float,   c->buf_extcoe,        n_tot);
        ALLOC_RBUF(c->rte_src,       float,   c->buf_rte_src,       n_tot);
        ALLOC_RBUF(c->uiid,          float,   c->buf_uiid,          n_tot);
        ALLOC_RBUF(c->il_oct,        float,   c->buf_il_oct,        n_tot * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->cell_ilw_oct,  float,   c->buf_cell_ilw_oct,  (size_t)ic_alloc * 3UL * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->wall_info,     int,     c->buf_wall_info,     (size_t)wc_alloc * 9UL);
        ALLOC_RBUF(c->wall_rad_out,  float,   c->buf_wall_rad_out,  (size_t)wc_alloc * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->wall_il_gas,   float,   c->buf_wall_il_gas,   (size_t)wc_alloc * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->ang_params,    float,   c->buf_ang_params,    MAX_OCT_ANGLES * 4UL);
        #undef ALLOC_RBUF
    }
    fesetenv(&saved_fenv);

    // Build canonical forward diagonal wavefront slices s = i + j + k (3 .. ibar+jbar+kbar)
    int cursor = 0;
    for (int s = 3; s <= ibar + jbar + kbar; ++s) {
        c->slice_ptr[s - 3] = cursor;
        int kmin = 1, kmax = kbar;
        if (s - ibar - jbar > kmin) kmin = s - ibar - jbar;
        if (s - 2 < kmax) kmax = s - 2;
        for (int k = kmin; k <= kmax; ++k) {
            int rem = s - k;
            int jmin = 1, jmax = jbar;
            if (rem - ibar > jmin) jmin = rem - ibar;
            if (rem - 1 < jmax) jmax = rem - 1;
            for (int j = jmin; j <= jmax; ++j) {
                int i = rem - j;
                c->slice_ijk[cursor * 3 + 0] = i;
                c->slice_ijk[cursor * 3 + 1] = j;
                c->slice_ijk[cursor * 3 + 2] = k;
                cursor++;
            }
        }
    }
    c->slice_ptr[c->n_slices] = cursor;

    for (int i = 0; i < nx_g; ++i) c->dx[i] = (float)dx64[i];
    for (int j = 0; j < ny_g; ++j) c->dy[j] = (float)dy64[j];
    for (int k = 0; k < nz_g; ++k) c->dz[k] = (float)dz64[k];

    c->ready = 1;
    pthread_mutex_unlock(&g_radi_lock);
    return c;
}

int fds_apple_radi3d_prepare_mesh(
    int nm, int ibar, int jbar, int kbar,
    int n_walls, int n_cells_ic,
    const double *dx64, const double *dy64, const double *dz64,
    const int *cell_index_f, const int *cell_solid_f,
    const int *wall_info_f,
    const double *extcoe64, const double *rte_src64)
{
    if (g_backend_mode != FDS_BACKEND_METAL) return 0;
    RadiMeshCache *c = get_radi_cache(nm, ibar, jbar, kbar, n_walls, n_cells_ic, dx64, dy64, dz64);
    if (!c) return 0;

    size_t n_tot = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    memcpy(c->cell_index, cell_index_f, n_tot * sizeof(int));
    c->cell_solid[0] = 0;
    for (int ic = 1; ic <= n_cells_ic; ++ic) {
        c->cell_solid[ic] = (uint8_t)(cell_solid_f[ic] != 0 ? 1 : 0);
    }
    if (n_walls > 0) {
        memcpy(c->wall_info, wall_info_f, (size_t)n_walls * 9UL * sizeof(int));
    }
    for (size_t idx = 0; idx < n_tot; ++idx) {
        c->extcoe[idx]  = (float)extcoe64[idx];
        c->rte_src[idx] = (float)rte_src64[idx];
    }
    return 1;
}

void fds_apple_radi3d_zero_uiid(int nm, int ibar, int jbar, int kbar) {
    if (!g_radi_cache || nm >= g_radi_cap || !g_radi_cache[nm] || !g_radi_cache[nm]->ready) return;
    RadiMeshCache *c = g_radi_cache[nm];
    size_t n_tot = (size_t)(ibar + 2) * (size_t)(jbar + 2) * (size_t)(kbar + 2);
    memset(c->uiid, 0, n_tot * sizeof(float));
}

void fds_apple_radi3d_get_uiid(int nm, double *uiid_out64) {
    if (!g_radi_cache || nm >= g_radi_cap || !g_radi_cache[nm] || !g_radi_cache[nm]->ready) return;
    RadiMeshCache *c = g_radi_cache[nm];
    size_t n_tot = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    for (size_t idx = 0; idx < n_tot; ++idx) {
        uiid_out64[idx] = (double)c->uiid[idx];
    }
}

int fds_apple_radi3d_sweep_octant(
    int nm, int n_walls, int n_cells_ic,
    int k_o, int istep, int jstep, int kstep,
    double amb_il, double rfpi, double rpi, double weigh_cyl,
    const double *ang_dlx, const double *ang_dly, const double *ang_dlz, const double *ang_rsa,
    const float *wall_rad_out_in, float *wall_il_gas_out,
    int n_donor_pts, const int *donor_iio, const int *donor_jjo, const int *donor_kko,
    float *donor_il_out)
{
    if (!g_radi_cache || nm >= g_radi_cap || !g_radi_cache[nm] || !g_radi_cache[nm]->ready) return 0;
    if (k_o <= 0 || k_o > MAX_OCT_ANGLES) return 0;
    RadiMeshCache *c = g_radi_cache[nm];

    for (int a = 0; a < k_o; ++a) {
        c->ang_params[a * 4 + 0] = (float)fabs(ang_dlx[a]);
        c->ang_params[a * 4 + 1] = (float)fabs(ang_dly[a]);
        c->ang_params[a * 4 + 2] = (float)fabs(ang_dlz[a]);
        c->ang_params[a * 4 + 3] = (float)ang_rsa[a];
    }
    if (n_walls > 0) {
        memcpy(c->wall_rad_out, wall_rad_out_in, (size_t)n_walls * (size_t)k_o * sizeof(float));
    }

    struct {
        uint32_t ibar, jbar, kbar;
        uint32_t nx_g, ny_g, nz_g;
        uint32_t k_o, n_walls, n_cells_ic;
        int32_t  istep, jstep, kstep;
        float    amb_il, rfpi, rpi, weigh_cyl;
    } rp = {
        (uint32_t)c->ibar, (uint32_t)c->jbar, (uint32_t)c->kbar,
        (uint32_t)c->nx_g, (uint32_t)c->ny_g, (uint32_t)c->nz_g,
        (uint32_t)k_o, (uint32_t)(n_walls > 0 ? n_walls : 0),
        (uint32_t)(n_cells_ic > 0 ? n_cells_ic : 1),
        (int32_t)istep, (int32_t)jstep, (int32_t)kstep,
        (float)amb_il, (float)rfpi, (float)rpi, (float)weigh_cyl
    };

    size_t n_tot = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t init_max = n_tot * (size_t)k_o;
    size_t cw_tot = (size_t)rp.n_cells_ic * 3UL * (size_t)k_o;
    if (cw_tot > init_max) init_max = cw_tot;

    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Initialize IL & CELL_ILW for octant
        [enc setComputePipelineState:g_pso_radi_init_oct];
        [enc setBuffer:c->buf_il_oct       offset:0 atIndex:0];
        [enc setBuffer:c->buf_cell_ilw_oct offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp)         atIndex:2];
        [enc dispatchThreads:MTLSizeMake(init_max, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. Inject outgoing wall intensities
        if (n_walls > 0) {
            [enc setComputePipelineState:g_pso_radi_wall_out];
            [enc setBuffer:c->buf_il_oct       offset:0 atIndex:0];
            [enc setBuffer:c->buf_cell_ilw_oct offset:0 atIndex:1];
            [enc setBuffer:c->buf_wall_info    offset:0 atIndex:2];
            [enc setBuffer:c->buf_wall_rad_out offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp)         atIndex:4];
            uint32_t tg_x = (uint32_t)((k_o < 16) ? k_o : 16);
            uint32_t tg_y = 256u / tg_x;
            [enc dispatchThreads:MTLSizeMake((NSUInteger)k_o, (NSUInteger)n_walls, 1)
           threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // 3. Wavefront sweep across all diagonal planes inside the single encoder!
        [enc setComputePipelineState:g_pso_radi_slice];
        [enc setBuffer:c->buf_il_oct       offset:0 atIndex:0];
        [enc setBuffer:c->buf_cell_ilw_oct offset:0 atIndex:1];
        [enc setBuffer:c->buf_slice_ijk    offset:0 atIndex:2];
        [enc setBuffer:c->buf_cell_index   offset:0 atIndex:3];
        [enc setBuffer:c->buf_cell_solid   offset:0 atIndex:4];
        [enc setBuffer:c->buf_dx           offset:0 atIndex:5];
        [enc setBuffer:c->buf_dy           offset:0 atIndex:6];
        [enc setBuffer:c->buf_dz           offset:0 atIndex:7];
        [enc setBuffer:c->buf_extcoe       offset:0 atIndex:8];
        [enc setBuffer:c->buf_rte_src      offset:0 atIndex:9];
        [enc setBuffer:c->buf_ang_params   offset:0 atIndex:10];
        [enc setBytes:&rp length:sizeof(rp)         atIndex:11];

        for (int s = 0; s < c->n_slices; ++s) {
            uint32_t off = (uint32_t)c->slice_ptr[s];
            uint32_t len = (uint32_t)(c->slice_ptr[s + 1] - c->slice_ptr[s]);
            if (len == 0) continue;
            struct { uint32_t off, len; } sp = { off, len };
            [enc setBytes:&sp length:sizeof(sp) atIndex:12];
            NSUInteger nthreads = (NSUInteger)len * (NSUInteger)k_o;
            NSUInteger tgs = (nthreads < 256UL) ? ((nthreads + 31UL) & ~31UL) : 256UL;
            if (tgs == 0) tgs = 32UL;
            [enc dispatchThreads:MTLSizeMake(nthreads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // 4. Accumulate UIID + gather incoming wall intensities
        [enc setComputePipelineState:g_pso_radi_accum_uiid];
        [enc setBuffer:c->buf_il_oct     offset:0 atIndex:0];
        [enc setBuffer:c->buf_uiid       offset:0 atIndex:1];
        [enc setBuffer:c->buf_ang_params offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp)       atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (n_walls > 0) {
            [enc setComputePipelineState:g_pso_radi_wall_in];
            [enc setBuffer:c->buf_il_oct      offset:0 atIndex:0];
            [enc setBuffer:c->buf_wall_info   offset:0 atIndex:1];
            [enc setBuffer:c->buf_wall_il_gas offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp)        atIndex:3];
            uint32_t tg_x = (uint32_t)((k_o < 16) ? k_o : 16);
            uint32_t tg_y = 256u / tg_x;
            [enc dispatchThreads:MTLSizeMake((NSUInteger)k_o, (NSUInteger)n_walls, 1)
           threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved_fenv);

    if (n_walls > 0) {
        memcpy(wall_il_gas_out, c->wall_il_gas, (size_t)n_walls * (size_t)k_o * sizeof(float));
    }
    if (n_donor_pts > 0) {
        size_t sJ = (size_t)c->nx_g;
        size_t sK = (size_t)c->nx_g * (size_t)c->ny_g;
        for (int d = 0; d < n_donor_pts; ++d) {
            size_t c_idx = (size_t)donor_iio[d] + (size_t)donor_jjo[d] * sJ + (size_t)donor_kko[d] * sK;
            memcpy(donor_il_out + (size_t)d * (size_t)k_o,
                   c->il_oct + c_idx * (size_t)k_o,
                   (size_t)k_o * sizeof(float));
        }
    }
    return 1;
}

// ============================================================================
// Phase 2A: Zero-Copy Unified Memory Batched 1D Solid Conduction (HT1D)
// ============================================================================

typedef struct {
    int ready;
    int n_matl;
    int i_max_temp;
    float *mat_k_s;      id<MTLBuffer> buf_mat_k_s;
    float *mat_c_s;      id<MTLBuffer> buf_mat_c_s;
} Ht1dMatlCache;

static Ht1dMatlCache g_ht1d_matl = {0};
static pthread_mutex_t g_ht1d_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int ready;
    int n_lines;
    int total_tmp_len;
    int n_surfs;
    int total_rdx;
    int total_rdxn;
    int total_nodes;
    int total_nmats;

    uint32_t *line_meta;     id<MTLBuffer> buf_line_meta;
    uint32_t *surf_uint;     id<MTLBuffer> buf_surf_uint;
    float    *surf_flt;      id<MTLBuffer> buf_surf_flt;
    float    *surf_rdx;      id<MTLBuffer> buf_surf_rdx;
    float    *surf_rdxn;     id<MTLBuffer> buf_surf_rdxn;
    float    *surf_dxwgt;    id<MTLBuffer> buf_surf_dxwgt;
    uint32_t *node_mat_ptr;  id<MTLBuffer> buf_node_mat_ptr;
    uint32_t *mat_idx_arr;   id<MTLBuffer> buf_mat_idx_arr;
    float    *mat_rho_arr;   id<MTLBuffer> buf_mat_rho_arr;
    float    *mat_vfrac_arr; id<MTLBuffer> buf_mat_vfrac_arr;

    float    *tmp_all;       id<MTLBuffer> buf_tmp_all;
    float    *dtmp_all;      id<MTLBuffer> buf_dtmp_all;
    float    *line_dyn;      id<MTLBuffer> buf_line_dyn;
} Ht1dMeshCache;

static Ht1dMeshCache **g_ht1d_cache = NULL;
static int g_ht1d_cap = 0;

static void free_ht1d_mesh_cache(Ht1dMeshCache *c) {
    if (!c) return;
    c->buf_line_meta = nil; c->buf_surf_uint = nil; c->buf_surf_flt = nil;
    c->buf_surf_rdx = nil; c->buf_surf_rdxn = nil; c->buf_surf_dxwgt = nil;
    c->buf_node_mat_ptr = nil; c->buf_mat_idx_arr = nil;
    c->buf_mat_rho_arr = nil; c->buf_mat_vfrac_arr = nil;
    c->buf_tmp_all = nil; c->buf_dtmp_all = nil; c->buf_line_dyn = nil;
    free(c->line_meta); c->line_meta = NULL;
    free(c->surf_uint); c->surf_uint = NULL;
    free(c->surf_flt);  c->surf_flt  = NULL;
    free(c->surf_rdx);  c->surf_rdx  = NULL;
    free(c->surf_rdxn); c->surf_rdxn = NULL;
    free(c->surf_dxwgt); c->surf_dxwgt = NULL;
    free(c->node_mat_ptr); c->node_mat_ptr = NULL;
    free(c->mat_idx_arr);  c->mat_idx_arr  = NULL;
    free(c->mat_rho_arr);  c->mat_rho_arr  = NULL;
    free(c->mat_vfrac_arr); c->mat_vfrac_arr = NULL;
    free(c->tmp_all);  c->tmp_all  = NULL;
    free(c->dtmp_all); c->dtmp_all = NULL;
    free(c->line_dyn); c->line_dyn = NULL;
    c->ready = 0; c->n_lines = 0; c->total_tmp_len = 0; c->n_surfs = 0;
    c->total_rdx = 0; c->total_rdxn = 0; c->total_nodes = 0; c->total_nmats = 0;
}

static id<MTLBuffer> wrap_shared_buf(void *ptr, size_t aligned_sz) {
    return [g_device newBufferWithBytesNoCopy:ptr
                                       length:aligned_sz
                                      options:MTLResourceStorageModeShared
                                  deallocator:nil];
}

int fds_apple_ht1d_upload_materials(int n_matl, int i_max_temp,
                                    const double *mat_k_s64, const double *mat_c_s64) {
    if (!ensure_metal_initialized()) return 0;
    if (n_matl <= 0 || i_max_temp <= 0) return 0;
    pthread_mutex_lock(&g_ht1d_lock);
    if (g_ht1d_matl.ready && g_ht1d_matl.n_matl == n_matl && g_ht1d_matl.i_max_temp == i_max_temp) {
        pthread_mutex_unlock(&g_ht1d_lock);
        return 1;
    }
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        g_ht1d_matl.buf_mat_k_s = nil;
        g_ht1d_matl.buf_mat_c_s = nil;
        free(g_ht1d_matl.mat_k_s);
        free(g_ht1d_matl.mat_c_s);
        size_t total = (size_t)n_matl * (size_t)(i_max_temp + 1);
        size_t sz = 0;
        g_ht1d_matl.mat_k_s = (float *)aligned_shared_alloc(total * sizeof(float), &sz);
        g_ht1d_matl.buf_mat_k_s = wrap_shared_buf(g_ht1d_matl.mat_k_s, sz);
        g_ht1d_matl.mat_c_s = (float *)aligned_shared_alloc(total * sizeof(float), &sz);
        g_ht1d_matl.buf_mat_c_s = wrap_shared_buf(g_ht1d_matl.mat_c_s, sz);
        fast_f64_to_f32(mat_k_s64, g_ht1d_matl.mat_k_s, total);
        fast_f64_to_f32(mat_c_s64, g_ht1d_matl.mat_c_s, total);
        g_ht1d_matl.n_matl = n_matl;
        g_ht1d_matl.i_max_temp = i_max_temp;
        g_ht1d_matl.ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_ht1d_lock);
    return 1;
}

int fds_apple_ht1d_prepare_mesh(
    int nm, int n_lines, int total_tmp_len, int n_surfs,
    int total_rdx, int total_rdxn, int total_nodes, int total_nmats,
    const uint32_t *line_meta_in, const uint32_t *surf_uint_in, const float *surf_flt_in,
    const float *surf_rdx_in, const float *surf_rdxn_in, const float *surf_dxwgt_in,
    const uint32_t *node_mat_ptr_in, const uint32_t *mat_idx_in,
    const float *mat_rho_in, const float *mat_vfrac_in)
{
    if (!ensure_metal_initialized()) return 0;
    if (nm < 0 || n_lines <= 0 || total_tmp_len <= 0 || n_surfs <= 0) return 0;

    pthread_mutex_lock(&g_ht1d_lock);
    if (nm >= g_ht1d_cap) {
        int new_cap = (nm + 8 > g_ht1d_cap * 2) ? (nm + 8) : (g_ht1d_cap * 2);
        Ht1dMeshCache **nc = (Ht1dMeshCache **)calloc((size_t)new_cap, sizeof(Ht1dMeshCache *));
        if (g_ht1d_cache) {
            memcpy(nc, g_ht1d_cache, (size_t)g_ht1d_cap * sizeof(Ht1dMeshCache *));
            free(g_ht1d_cache);
        }
        g_ht1d_cache = nc;
        g_ht1d_cap = new_cap;
    }
    if (!g_ht1d_cache[nm]) {
        g_ht1d_cache[nm] = (Ht1dMeshCache *)calloc(1, sizeof(Ht1dMeshCache));
    }
    Ht1dMeshCache *c = g_ht1d_cache[nm];

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        free_ht1d_mesh_cache(c);
        size_t sz = 0;
        #define ALLOC_COPY_BUF(ptr, buf, type, count, src) do { \
            size_t cnt_ = ((size_t)(count) > 0) ? (size_t)(count) : 1UL; \
            c->ptr = (type *)aligned_shared_alloc(cnt_ * sizeof(type), &sz); \
            c->buf = wrap_shared_buf(c->ptr, sz); \
            if ((count) > 0 && (src) != NULL) memcpy(c->ptr, (src), (size_t)(count) * sizeof(type)); \
        } while (0)

        ALLOC_COPY_BUF(line_meta,     buf_line_meta,     uint32_t, n_lines * 3,    line_meta_in);
        ALLOC_COPY_BUF(surf_uint,     buf_surf_uint,     uint32_t, n_surfs * 4,    surf_uint_in);
        ALLOC_COPY_BUF(surf_flt,      buf_surf_flt,      float,    n_surfs * 4,    surf_flt_in);
        ALLOC_COPY_BUF(surf_rdx,      buf_surf_rdx,      float,    total_rdx,      surf_rdx_in);
        ALLOC_COPY_BUF(surf_rdxn,     buf_surf_rdxn,     float,    total_rdxn,     surf_rdxn_in);
        ALLOC_COPY_BUF(surf_dxwgt,    buf_surf_dxwgt,    float,    total_rdxn,     surf_dxwgt_in);
        ALLOC_COPY_BUF(node_mat_ptr,  buf_node_mat_ptr,  uint32_t, total_nodes + 1, node_mat_ptr_in);
        ALLOC_COPY_BUF(mat_idx_arr,   buf_mat_idx_arr,   uint32_t, total_nmats,    mat_idx_in);
        ALLOC_COPY_BUF(mat_rho_arr,   buf_mat_rho_arr,   float,    total_nmats,    mat_rho_in);
        ALLOC_COPY_BUF(mat_vfrac_arr, buf_mat_vfrac_arr, float,    total_nmats,    mat_vfrac_in);

        c->tmp_all  = (float *)aligned_shared_alloc((size_t)total_tmp_len * sizeof(float), &sz);
        c->buf_tmp_all  = wrap_shared_buf(c->tmp_all, sz);
        c->dtmp_all = (float *)aligned_shared_alloc((size_t)total_tmp_len * sizeof(float), &sz);
        c->buf_dtmp_all = wrap_shared_buf(c->dtmp_all, sz);
        c->line_dyn = (float *)aligned_shared_alloc((size_t)n_lines * 16UL * sizeof(float), &sz);
        c->buf_line_dyn = wrap_shared_buf(c->line_dyn, sz);
        #undef ALLOC_COPY_BUF

        c->n_lines = n_lines;
        c->total_tmp_len = total_tmp_len;
        c->n_surfs = n_surfs;
        c->total_rdx = total_rdx;
        c->total_rdxn = total_rdxn;
        c->total_nodes = total_nodes;
        c->total_nmats = total_nmats;
        c->ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_ht1d_lock);
    return 1;
}

int fds_apple_ht1d_solve_batch(
    int nm, int n_lines, int total_tmp_len,
    int radiation, int check_substep, int wall_inc,
    double dt_bc, double sigma, double tmp_min, double tmp_max,
    float *tmp_all_io, float *dtmp_all_out, float *line_dyn_io)
{
    if (!g_ht1d_matl.ready || !g_ht1d_cache || nm >= g_ht1d_cap || !g_ht1d_cache[nm] || !g_ht1d_cache[nm]->ready)
        return 0;
    Ht1dMeshCache *c = g_ht1d_cache[nm];
    if (c->n_lines != n_lines || c->total_tmp_len != total_tmp_len) return 0;

    memcpy(c->tmp_all,  tmp_all_io,  (size_t)total_tmp_len * sizeof(float));
    memcpy(c->line_dyn, line_dyn_io, (size_t)n_lines * 16UL * sizeof(float));

    struct {
        uint32_t n_lines, mat_stride, i_max_temp, radiation, check_substep, wall_inc;
        float    dt_bc, sigma, tmp_min, tmp_max;
    } hp = {
        (uint32_t)n_lines, (uint32_t)(g_ht1d_matl.i_max_temp + 1), (uint32_t)g_ht1d_matl.i_max_temp,
        (uint32_t)(radiation != 0 ? 1 : 0), (uint32_t)(check_substep != 0 ? 1 : 0), (uint32_t)wall_inc,
        (float)dt_bc, (float)sigma, (float)tmp_min, (float)tmp_max
    };

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_ht1d_cn];
        [enc setBuffer:c->buf_tmp_all            offset:0 atIndex:0];
        [enc setBuffer:c->buf_dtmp_all           offset:0 atIndex:1];
        [enc setBuffer:c->buf_line_dyn           offset:0 atIndex:2];
        [enc setBuffer:c->buf_line_meta          offset:0 atIndex:3];
        [enc setBuffer:c->buf_surf_uint          offset:0 atIndex:4];
        [enc setBuffer:c->buf_surf_flt           offset:0 atIndex:5];
        [enc setBuffer:c->buf_surf_rdx           offset:0 atIndex:6];
        [enc setBuffer:c->buf_surf_rdxn          offset:0 atIndex:7];
        [enc setBuffer:c->buf_surf_dxwgt         offset:0 atIndex:8];
        [enc setBuffer:c->buf_node_mat_ptr       offset:0 atIndex:9];
        [enc setBuffer:c->buf_mat_idx_arr        offset:0 atIndex:10];
        [enc setBuffer:c->buf_mat_rho_arr        offset:0 atIndex:11];
        [enc setBuffer:c->buf_mat_vfrac_arr      offset:0 atIndex:12];
        [enc setBuffer:g_ht1d_matl.buf_mat_k_s   offset:0 atIndex:13];
        [enc setBuffer:g_ht1d_matl.buf_mat_c_s   offset:0 atIndex:14];
        [enc setBytes:&hp length:sizeof(hp)               atIndex:15];
        NSUInteger tgs = (n_lines < 128) ? 64UL : 128UL;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_lines, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    memcpy(tmp_all_io,   c->tmp_all,  (size_t)total_tmp_len * sizeof(float));
    memcpy(dtmp_all_out, c->dtmp_all, (size_t)total_tmp_len * sizeof(float));
    memcpy(line_dyn_io,  c->line_dyn, (size_t)n_lines * 16UL * sizeof(float));
    return 1;
}

// ============================================================================
// Phase 2B: Zero-Copy Unified Memory Explicit 3D Transport (MASS, DIVG, VELO)
// ============================================================================

typedef struct {
    int ready;
    int i_max_temp;
    int n_total_scalars;
    int n_tracked_species;
    float *dz_tab;      id<MTLBuffer> buf_dz_tab;
    float *hsens_tab;   id<MTLBuffer> buf_hsens_tab;
    float *cpz_tab;     id<MTLBuffer> buf_cpz_tab;
    float *krsqmw_tab;  id<MTLBuffer> buf_krsqmw_tab;
    float *mursqmw_tab; id<MTLBuffer> buf_mursqmw_tab;
    float *rsq_mw;      id<MTLBuffer> buf_rsq_mw;
    float *mwr_z;       id<MTLBuffer> buf_mwr_z;
    float *sct_fac;     id<MTLBuffer> buf_sct_fac;
} ThermoTableCache;

static ThermoTableCache g_thermo = {0};
static pthread_mutex_t g_trans_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int ready;
    int ibar, jbar, kbar;
    int nx_g, ny_g, nz_g;
    int nx_p, ny_p, nz_p;
    int nx_u, ny_v, nz_w;
    int n_total_scalars;
    int n_tracked_species;
    int divg_state_resident;

    // Velocity & state buffers (shared across MASS, DIVG, VELO!)
    float *u_f32;          id<MTLBuffer> buf_u;
    float *v_f32;          id<MTLBuffer> buf_v;
    float *w_f32;          id<MTLBuffer> buf_w;
    float *rho_f32;        id<MTLBuffer> buf_rho;
    float *tmp_f32;        id<MTLBuffer> buf_tmp;
    float *zz_f32;         id<MTLBuffer> buf_zz;
    float *mu_f32;         id<MTLBuffer> buf_mu;
    float *mu_dns_f32;     id<MTLBuffer> buf_mu_dns;
    float *dp_f32;         id<MTLBuffer> buf_dp;

    // Transport work & output buffers
    float *scalar_pad;     id<MTLBuffer> buf_scalar_pad; // (n_total_scalars + 1) * n_pad
    float *rho_hs_pad;     id<MTLBuffer> buf_rho_hs_pad; // n_pad
    float *rho_d;          id<MTLBuffer> buf_rho_d;      // n_total_scalars * n_reg
    float *rd_dzdx;        id<MTLBuffer> buf_rd_dzdx;    // n_total_scalars * n_reg (dedicated so fx/fy/fz free!)
    float *rd_dzdy;        id<MTLBuffer> buf_rd_dzdy;
    float *rd_dzdz;        id<MTLBuffer> buf_rd_dzdz;
    float *fx;             id<MTLBuffer> buf_fx;         // (n_total_scalars + 1) * n_reg
    float *fy;             id<MTLBuffer> buf_fy;
    float *fz;             id<MTLBuffer> buf_fz;
    float *cp;             id<MTLBuffer> buf_cp;
    float *rhg;            id<MTLBuffer> buf_rhg;
    float *kp;             id<MTLBuffer> buf_kp;
    float *dzmax;          id<MTLBuffer> buf_dzmax;
    float *kdtdx;          id<MTLBuffer> buf_kdtdx;
    float *kdtdy;          id<MTLBuffer> buf_kdtdy;
    float *kdtdz;          id<MTLBuffer> buf_kdtdz;
    float *u_dot_del_hs;   id<MTLBuffer> buf_u_dot_del_hs; // Fused enthalpy advection divergence
    float *dp_spec_adv;    id<MTLBuffer> buf_dp_spec_adv;  // Fused species advection DP contribution

    // VELO Deardorff & Momentum Flux buffers (omx/omy/omz/txy/txz/tyz & uc0/1/2 stay GPU-resident!)
    float *les_delta;      id<MTLBuffer> buf_les_delta;
    float *uc0;            id<MTLBuffer> buf_uc0; // float4 * n_reg
    float *uc1;            id<MTLBuffer> buf_uc1;
    float *uc2;            id<MTLBuffer> buf_uc2;
    float *omx;            id<MTLBuffer> buf_omx;
    float *omy;            id<MTLBuffer> buf_omy;
    float *omz;            id<MTLBuffer> buf_omz;
    float *txy;            id<MTLBuffer> buf_txy;
    float *txz;            id<MTLBuffer> buf_txz;
    float *tyz;            id<MTLBuffer> buf_tyz;
    float *fvx;            id<MTLBuffer> buf_fvx;
    float *fvy;            id<MTLBuffer> buf_fvy;
    float *fvz;            id<MTLBuffer> buf_fvz;

    // 1D geometry (packed: rdx, rdy, rdz, rdxn, rdyn, rdzn, rho0, gx, gy, gz)
    int    geom_1d_len;
    float *geom_1d;        id<MTLBuffer> buf_geom_1d;
    float *rdxn_f32;       id<MTLBuffer> buf_rdxn;
    float *rdyn_f32;       id<MTLBuffer> buf_rdyn;
    float *rdzn_f32;       id<MTLBuffer> buf_rdzn;

    // Cached static mesh topology (uploaded once per topo_ver!)
    int      topo_ver;
    int      n_cells_ic_cur;
    int      n_ext_walls_cur;
    int      n_edges_cur;
    int      n_cells_ic_cap;
    int      n_ext_walls_cap;
    int      n_edges_cap;
    int32_t *cell_index;   id<MTLBuffer> buf_cell_index;
    uint8_t *cell_solid;   id<MTLBuffer> buf_cell_solid;
    int32_t *cell_edge;    id<MTLBuffer> buf_cell_edge;
    uint8_t *cell_wall_mask;    id<MTLBuffer> buf_cell_wall_mask;
    uint8_t *cell_offwall_mask; id<MTLBuffer> buf_cell_offwall_mask;
    uint32_t *ext_pairs;   id<MTLBuffer> buf_ext_pairs;
    uint32_t *ext_bc;      id<MTLBuffer> buf_ext_bc;
    float   *ext_uvw;      id<MTLBuffer> buf_ext_uvw;
    float   *edge_omega;   id<MTLBuffer> buf_edge_omega;
    float   *edge_tau;     id<MTLBuffer> buf_edge_tau;

    // Cross-routine Unified Memory residency tags (COMPUTE_VISCOSITY -> MASS -> VELOCITY_FLUX)
    const double *res_u;
    const double *res_v;
    const double *res_w;
    const double *res_rho;
    const double *res_zz;
    int res_uvw_valid;
    int res_rhozz_valid;
    int divg_enth_ready;
    int divg_spec_ready;
} TransportMeshCache;

static TransportMeshCache **g_trans_cache = NULL;
static int g_trans_cap = 0;

typedef struct {
    uint32_t ibar, jbar, kbar;
    uint32_t nx_g, ny_g, nz_g;
    uint32_t nx_p, ny_p, nz_p;
    uint32_t nx_u, ny_v, nz_w;
    uint32_t n_total_scalars;
    uint32_t n_tracked_species;
    uint32_t n_fields;
    uint32_t mw_corr;
    uint32_t limiter;
    uint32_t i_max_temp;
    uint32_t tab_stride;
    uint32_t sim_mode;
    uint32_t const_gamma;
    uint32_t check_vn;
    uint32_t compute_enthalpy;
    uint32_t do_diff_zerosum;
    uint32_t n_ext_walls;
    uint32_t n_cells_ic;
    uint32_t n_edges;
    float rsc_t;
    float rpr_t;
    float cpopr;
    float c_deardorff;
    float tf_w0;
    float tf_w1;
    float foth;
} TransParamsC;

static TransportMeshCache *get_or_init_transport_cache(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species)
{
    if (!ensure_metal_initialized()) return NULL;
    if (nm < 0 || ibar <= 0 || jbar <= 0 || kbar <= 0 || n_total_scalars <= 0) return NULL;

    pthread_mutex_lock(&g_trans_lock);
    if (nm >= g_trans_cap) {
        int new_cap = (nm + 8 > g_trans_cap * 2) ? (nm + 8) : (g_trans_cap * 2);
        TransportMeshCache **nc = (TransportMeshCache **)calloc((size_t)new_cap, sizeof(TransportMeshCache *));
        if (g_trans_cache) {
            memcpy(nc, g_trans_cache, (size_t)g_trans_cap * sizeof(TransportMeshCache *));
            free(g_trans_cache);
        }
        g_trans_cache = nc;
        g_trans_cap = new_cap;
    }
    if (!g_trans_cache[nm]) {
        g_trans_cache[nm] = (TransportMeshCache *)calloc(1, sizeof(TransportMeshCache));
    }
    TransportMeshCache *c = g_trans_cache[nm];
    if (c->ready && c->ibar == ibar && c->jbar == jbar && c->kbar == kbar &&
        c->n_total_scalars == n_total_scalars && c->n_tracked_species == n_tracked_species) {
        pthread_mutex_unlock(&g_trans_lock);
        return c;
    }

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        // Free previous allocations if dimensions changed
        #define FREE_TBUF(p, b) do { c->b = nil; free(c->p); c->p = NULL; } while (0)
        FREE_TBUF(u_f32, buf_u); FREE_TBUF(v_f32, buf_v); FREE_TBUF(w_f32, buf_w);
        FREE_TBUF(rho_f32, buf_rho); FREE_TBUF(tmp_f32, buf_tmp); FREE_TBUF(zz_f32, buf_zz);
        FREE_TBUF(mu_f32, buf_mu); FREE_TBUF(mu_dns_f32, buf_mu_dns); FREE_TBUF(dp_f32, buf_dp);
        FREE_TBUF(scalar_pad, buf_scalar_pad); FREE_TBUF(rho_hs_pad, buf_rho_hs_pad);
        FREE_TBUF(rho_d, buf_rho_d);
        FREE_TBUF(rd_dzdx, buf_rd_dzdx); FREE_TBUF(rd_dzdy, buf_rd_dzdy); FREE_TBUF(rd_dzdz, buf_rd_dzdz);
        FREE_TBUF(fx, buf_fx); FREE_TBUF(fy, buf_fy); FREE_TBUF(fz, buf_fz);
        FREE_TBUF(cp, buf_cp); FREE_TBUF(rhg, buf_rhg); FREE_TBUF(kp, buf_kp); FREE_TBUF(dzmax, buf_dzmax);
        FREE_TBUF(kdtdx, buf_kdtdx); FREE_TBUF(kdtdy, buf_kdtdy); FREE_TBUF(kdtdz, buf_kdtdz);
        FREE_TBUF(u_dot_del_hs, buf_u_dot_del_hs); FREE_TBUF(dp_spec_adv, buf_dp_spec_adv);
        FREE_TBUF(les_delta, buf_les_delta);
        FREE_TBUF(uc0, buf_uc0); FREE_TBUF(uc1, buf_uc1); FREE_TBUF(uc2, buf_uc2);
        FREE_TBUF(omx, buf_omx); FREE_TBUF(omy, buf_omy); FREE_TBUF(omz, buf_omz);
        FREE_TBUF(txy, buf_txy); FREE_TBUF(txz, buf_txz); FREE_TBUF(tyz, buf_tyz);
        FREE_TBUF(fvx, buf_fvx); FREE_TBUF(fvy, buf_fvy); FREE_TBUF(fvz, buf_fvz);
        FREE_TBUF(geom_1d, buf_geom_1d); FREE_TBUF(rdxn_f32, buf_rdxn);
        FREE_TBUF(rdyn_f32, buf_rdyn); FREE_TBUF(rdzn_f32, buf_rdzn);
        FREE_TBUF(cell_index, buf_cell_index); FREE_TBUF(cell_solid, buf_cell_solid);
        FREE_TBUF(cell_edge, buf_cell_edge);
        FREE_TBUF(cell_wall_mask, buf_cell_wall_mask); FREE_TBUF(cell_offwall_mask, buf_cell_offwall_mask);
        FREE_TBUF(ext_pairs, buf_ext_pairs);
        FREE_TBUF(ext_bc, buf_ext_bc); FREE_TBUF(ext_uvw, buf_ext_uvw);
        FREE_TBUF(edge_omega, buf_edge_omega); FREE_TBUF(edge_tau, buf_edge_tau);
        #undef FREE_TBUF

        c->ibar = ibar; c->jbar = jbar; c->kbar = kbar;
        c->nx_g = ibar + 2; c->ny_g = jbar + 2; c->nz_g = kbar + 2;
        c->nx_p = ibar + 4; c->ny_p = jbar + 4; c->nz_p = kbar + 4;
        c->nx_u = ibar + 3; c->ny_v = jbar + 3; c->nz_w = kbar + 3;
        c->n_total_scalars = n_total_scalars;
        c->n_tracked_species = n_tracked_species;

        size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
        size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
        size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
        size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
        size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
        size_t n_sc  = (size_t)n_total_scalars;
        size_t sz = 0;

        #define ALLOC_TBUF(p, b, type, cnt) do { \
            c->p = (type *)aligned_shared_alloc((cnt) * sizeof(type), &sz); \
            c->b = wrap_shared_buf(c->p, sz); \
        } while (0)

        ALLOC_TBUF(u_f32, buf_u, float, n_u);
        ALLOC_TBUF(v_f32, buf_v, float, n_v);
        ALLOC_TBUF(w_f32, buf_w, float, n_w);
        ALLOC_TBUF(rho_f32, buf_rho, float, n_pad);
        ALLOC_TBUF(tmp_f32, buf_tmp, float, n_pad);
        ALLOC_TBUF(zz_f32, buf_zz, float, n_pad * n_sc);
        ALLOC_TBUF(mu_f32, buf_mu, float, n_reg);
        ALLOC_TBUF(mu_dns_f32, buf_mu_dns, float, n_reg);
        ALLOC_TBUF(dp_f32, buf_dp, float, n_reg);

        ALLOC_TBUF(scalar_pad, buf_scalar_pad, float, n_pad * (n_sc + 1UL));
        ALLOC_TBUF(rho_hs_pad, buf_rho_hs_pad, float, n_pad);
        ALLOC_TBUF(rho_d, buf_rho_d, float, n_reg * n_sc);
        ALLOC_TBUF(rd_dzdx, buf_rd_dzdx, float, n_reg * n_sc);
        ALLOC_TBUF(rd_dzdy, buf_rd_dzdy, float, n_reg * n_sc);
        ALLOC_TBUF(rd_dzdz, buf_rd_dzdz, float, n_reg * n_sc);
        ALLOC_TBUF(fx, buf_fx, float, n_reg * (n_sc + 1UL));
        ALLOC_TBUF(fy, buf_fy, float, n_reg * (n_sc + 1UL));
        ALLOC_TBUF(fz, buf_fz, float, n_reg * (n_sc + 1UL));
        ALLOC_TBUF(cp, buf_cp, float, n_reg);
        ALLOC_TBUF(rhg, buf_rhg, float, n_reg);
        ALLOC_TBUF(kp, buf_kp, float, n_reg);
        ALLOC_TBUF(dzmax, buf_dzmax, float, n_reg);
        ALLOC_TBUF(kdtdx, buf_kdtdx, float, n_reg);
        ALLOC_TBUF(kdtdy, buf_kdtdy, float, n_reg);
        ALLOC_TBUF(kdtdz, buf_kdtdz, float, n_reg);
        ALLOC_TBUF(u_dot_del_hs, buf_u_dot_del_hs, float, n_reg);
        ALLOC_TBUF(dp_spec_adv, buf_dp_spec_adv, float, n_reg);

        ALLOC_TBUF(les_delta, buf_les_delta, float, n_reg);
        ALLOC_TBUF(uc0, buf_uc0, float, n_reg * 4UL);
        ALLOC_TBUF(uc1, buf_uc1, float, n_reg * 4UL);
        ALLOC_TBUF(uc2, buf_uc2, float, n_reg * 4UL);
        ALLOC_TBUF(omx, buf_omx, float, n_reg);
        ALLOC_TBUF(omy, buf_omy, float, n_reg);
        ALLOC_TBUF(omz, buf_omz, float, n_reg);
        ALLOC_TBUF(txy, buf_txy, float, n_reg);
        ALLOC_TBUF(txz, buf_txz, float, n_reg);
        ALLOC_TBUF(tyz, buf_tyz, float, n_reg);
        ALLOC_TBUF(fvx, buf_fvx, float, n_reg);
        ALLOC_TBUF(fvy, buf_fvy, float, n_reg);
        ALLOC_TBUF(fvz, buf_fvz, float, n_reg);

        c->geom_1d_len = c->nx_g + c->ny_g + c->nz_g + (ibar + 1) + (jbar + 1) + (kbar + 1) + c->nz_g + 3 * (ibar + 1);
        ALLOC_TBUF(geom_1d, buf_geom_1d, float, (size_t)c->geom_1d_len);
        ALLOC_TBUF(rdxn_f32, buf_rdxn, float, (size_t)(ibar + 1));
        ALLOC_TBUF(rdyn_f32, buf_rdyn, float, (size_t)(jbar + 1));
        ALLOC_TBUF(rdzn_f32, buf_rdzn, float, (size_t)(kbar + 1));
        ALLOC_TBUF(cell_index, buf_cell_index, int32_t, n_reg);
        ALLOC_TBUF(cell_wall_mask, buf_cell_wall_mask, uint8_t, n_reg);
        ALLOC_TBUF(cell_offwall_mask, buf_cell_offwall_mask, uint8_t, n_reg);
        #undef ALLOC_TBUF

        c->topo_ver = -1;
        c->n_cells_ic_cur = 0; c->n_ext_walls_cur = 0; c->n_edges_cur = 0;
        c->n_cells_ic_cap = 0;
        c->n_ext_walls_cap = 0;
        c->n_edges_cap = 0;
        c->res_uvw_valid = 0;
        c->res_rhozz_valid = 0;
        c->divg_enth_ready = 0;
        c->divg_spec_ready = 0;
        c->divg_state_resident = 0;
        c->ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_trans_lock);
    return c;
}

static void ensure_trans_topo_caps(TransportMeshCache *c, int n_cells_ic, int n_ext_walls, int n_edges) {
    size_t sz = 0;
    if (n_cells_ic + 1 > c->n_cells_ic_cap) {
        int cap = (n_cells_ic + 64 > c->n_cells_ic_cap * 2) ? (n_cells_ic + 64) : (c->n_cells_ic_cap * 2);
        c->buf_cell_solid = nil; free(c->cell_solid);
        c->buf_cell_edge  = nil; free(c->cell_edge);
        c->cell_solid = (uint8_t *)aligned_shared_alloc((size_t)cap * sizeof(uint8_t), &sz);
        c->buf_cell_solid = wrap_shared_buf(c->cell_solid, sz);
        c->cell_edge  = (int32_t *)aligned_shared_alloc((size_t)cap * 12UL * sizeof(int32_t), &sz);
        c->buf_cell_edge  = wrap_shared_buf(c->cell_edge, sz);
        c->n_cells_ic_cap = cap;
    }
    if (n_ext_walls > c->n_ext_walls_cap) {
        int cap = (n_ext_walls + 64 > c->n_ext_walls_cap * 2) ? (n_ext_walls + 64) : (c->n_ext_walls_cap * 2);
        c->buf_ext_pairs = nil; free(c->ext_pairs);
        c->buf_ext_bc    = nil; free(c->ext_bc);
        c->buf_ext_uvw   = nil; free(c->ext_uvw);
        c->ext_pairs = (uint32_t *)aligned_shared_alloc((size_t)cap * 2UL * sizeof(uint32_t), &sz);
        c->buf_ext_pairs = wrap_shared_buf(c->ext_pairs, sz);
        c->ext_bc    = (uint32_t *)aligned_shared_alloc((size_t)cap * 3UL * sizeof(uint32_t), &sz);
        c->buf_ext_bc    = wrap_shared_buf(c->ext_bc, sz);
        c->ext_uvw   = (float *)aligned_shared_alloc((size_t)cap * 4UL * sizeof(float), &sz);
        c->buf_ext_uvw   = wrap_shared_buf(c->ext_uvw, sz);
        c->n_ext_walls_cap = cap;
    }
    if (n_edges + 1 > c->n_edges_cap) {
        int cap = (n_edges + 64 > c->n_edges_cap * 2) ? (n_edges + 64) : (c->n_edges_cap * 2);
        c->buf_edge_omega = nil; free(c->edge_omega);
        c->buf_edge_tau   = nil; free(c->edge_tau);
        c->edge_omega = (float *)aligned_shared_alloc((size_t)cap * 4UL * sizeof(float), &sz);
        c->buf_edge_omega = wrap_shared_buf(c->edge_omega, sz);
        c->edge_tau   = (float *)aligned_shared_alloc((size_t)cap * 4UL * sizeof(float), &sz);
        c->buf_edge_tau   = wrap_shared_buf(c->edge_tau, sz);
        c->n_edges_cap = cap;
    }
}

static TransParamsC make_trans_params(const TransportMeshCache *c) {
    TransParamsC p;
    memset(&p, 0, sizeof(p));
    p.ibar = (uint32_t)c->ibar; p.jbar = (uint32_t)c->jbar; p.kbar = (uint32_t)c->kbar;
    p.nx_g = (uint32_t)c->nx_g; p.ny_g = (uint32_t)c->ny_g; p.nz_g = (uint32_t)c->nz_g;
    p.nx_p = (uint32_t)c->nx_p; p.ny_p = (uint32_t)c->ny_p; p.nz_p = (uint32_t)c->nz_p;
    p.nx_u = (uint32_t)c->nx_u; p.ny_v = (uint32_t)c->ny_v; p.nz_w = (uint32_t)c->nz_w;
    p.n_total_scalars   = (uint32_t)c->n_total_scalars;
    p.n_tracked_species = (uint32_t)c->n_tracked_species;
    p.i_max_temp        = (uint32_t)g_thermo.i_max_temp;
    p.tab_stride        = (uint32_t)(g_thermo.i_max_temp + 1);
    return p;
}

int fds_apple_set_thermo_tables(
    int i_max_temp, int n_total_scalars, int n_tracked_species,
    const double *dz_tab64, const double *hsens_tab64, const double *cpz_tab64,
    const double *krsqmw_tab64, const double *mursqmw_tab64,
    const double *rsq_mw64, const double *mwr_z64, const double *sct_fac64)
{
    if (!ensure_metal_initialized()) return 0;
    pthread_mutex_lock(&g_trans_lock);
    if (g_thermo.ready && g_thermo.i_max_temp == i_max_temp &&
        g_thermo.n_total_scalars == n_total_scalars && g_thermo.n_tracked_species == n_tracked_species) {
        pthread_mutex_unlock(&g_trans_lock);
        return 1;
    }
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        size_t stride = (size_t)(i_max_temp + 1);
        size_t n_tab  = stride * (size_t)n_total_scalars;
        size_t sz = 0;
        #define UPLOAD_TAB(p, b, cnt, src64) do { \
            g_thermo.b = nil; free(g_thermo.p); \
            size_t c_ = ((cnt) > 0) ? (cnt) : 1UL; \
            g_thermo.p = (float *)aligned_shared_alloc(c_ * sizeof(float), &sz); \
            g_thermo.b = wrap_shared_buf(g_thermo.p, sz); \
            if ((cnt) > 0 && (src64)) fast_f64_to_f32((src64), g_thermo.p, (cnt)); \
        } while (0)

        UPLOAD_TAB(dz_tab,      buf_dz_tab,      n_tab,                      dz_tab64);
        UPLOAD_TAB(hsens_tab,   buf_hsens_tab,   n_tab,                      hsens_tab64);
        UPLOAD_TAB(cpz_tab,     buf_cpz_tab,     n_tab,                      cpz_tab64);
        UPLOAD_TAB(krsqmw_tab,  buf_krsqmw_tab,  n_tab,                      krsqmw_tab64);
        UPLOAD_TAB(mursqmw_tab, buf_mursqmw_tab, n_tab,                      mursqmw_tab64);
        UPLOAD_TAB(rsq_mw,      buf_rsq_mw,      (size_t)n_tracked_species,  rsq_mw64);
        UPLOAD_TAB(mwr_z,       buf_mwr_z,       (size_t)n_tracked_species,  mwr_z64);
        UPLOAD_TAB(sct_fac,     buf_sct_fac,     (size_t)n_total_scalars,    sct_fac64);
        #undef UPLOAD_TAB

        g_thermo.i_max_temp        = i_max_temp;
        g_thermo.n_total_scalars   = n_total_scalars;
        g_thermo.n_tracked_species = n_tracked_species;
        g_thermo.ready             = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_trans_lock);
    return 1;
}

// 0. Static Topology & 1D Geometry Upload (called ONCE per mesh, or only when OBST_CREATED_OR_REMOVED!)
int fds_apple_upload_trans_topo(
    int nm, int topo_ver,
    int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int n_cells_ic, int n_ext_walls, int n_edges,
    const int32_t *cell_index_in, const int32_t *cell_solid_in, const int32_t *cell_edge_in,
    const int32_t *wall_mask_in, const int32_t *offwall_mask_in,
    const uint32_t *ext_pairs_in, const uint32_t *ext_bc_in,
    const double *rdx64, const double *rdy64, const double *rdz64,
    const double *rdxn64, const double *rdyn64, const double *rdzn64,
    const double *rho0_64, const double *les_delta64)
{
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c) return 0;
    if (c->topo_ver == topo_ver) return 1;

    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        ensure_trans_topo_caps(c, n_cells_ic, n_ext_walls > 0 ? n_ext_walls : 1, n_edges > 0 ? n_edges : 1);
    }

    memcpy(c->cell_index, cell_index_in, n_reg * sizeof(int32_t));
    for (int ic = 0; ic <= n_cells_ic; ++ic) c->cell_solid[ic] = (cell_solid_in[ic] != 0) ? 1u : 0u;
    memcpy(c->cell_edge, cell_edge_in, (size_t)(n_cells_ic + 1) * 12UL * sizeof(int32_t));
    for (size_t gi = 0; gi < n_reg; ++gi) {
        c->cell_wall_mask[gi]    = (uint8_t)(wall_mask_in[gi] & 0xFF);
        c->cell_offwall_mask[gi] = (uint8_t)(offwall_mask_in[gi] & 0xFF);
    }
    if (n_ext_walls > 0) {
        memcpy(c->ext_pairs, ext_pairs_in, (size_t)n_ext_walls * 2UL * sizeof(uint32_t));
        memcpy(c->ext_bc,    ext_bc_in,    (size_t)n_ext_walls * 3UL * sizeof(uint32_t));
    }

    // Pack static 1D geometry into geom_1d (gx, gy, gz are updated per VELO_FLUX call)
    float *g = c->geom_1d;
    fast_f64_to_f32(rdx64,   g, (size_t)c->nx_g); g += c->nx_g;
    fast_f64_to_f32(rdy64,   g, (size_t)c->ny_g); g += c->ny_g;
    fast_f64_to_f32(rdz64,   g, (size_t)c->nz_g); g += c->nz_g;
    fast_f64_to_f32(rdxn64,  g, (size_t)(ibar + 1)); memcpy(c->rdxn_f32, g, (size_t)(ibar + 1) * sizeof(float)); g += (ibar + 1);
    fast_f64_to_f32(rdyn64,  g, (size_t)(jbar + 1)); memcpy(c->rdyn_f32, g, (size_t)(jbar + 1) * sizeof(float)); g += (jbar + 1);
    fast_f64_to_f32(rdzn64,  g, (size_t)(kbar + 1)); memcpy(c->rdzn_f32, g, (size_t)(kbar + 1) * sizeof(float)); g += (kbar + 1);
    fast_f64_to_f32(rho0_64, g, (size_t)c->nz_g);
    fast_f64_to_f32(les_delta64, c->les_delta, n_reg);

    c->n_cells_ic_cur  = n_cells_ic;
    c->n_ext_walls_cur = n_ext_walls;
    c->n_edges_cur     = n_edges;
    c->topo_ver        = topo_ver;
    fesetenv(&saved);
    return 1;
}

// 1. MASS_FINITE_DIFFERENCES: Zero-Upload Resident RHO*ZZ + 3-Axis Flux Limiter (with off-wall clamp!) + GPU MW Correction
int fds_apple_mass_flux_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int mw_corr, int limiter, int allow_reuse,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *zz64,
    double *fx_spec64, double *fy_spec64, double *fz_spec64)
{
    if (!g_thermo.ready) return 0;
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_sc  = (size_t)n_total_scalars;
    uint32_t n_fields = (uint32_t)(n_total_scalars + (mw_corr ? 1 : 0));

    // Reuse U/V/W and RHO/ZZ directly from COMPUTE_VISCOSITY when pointers match!
    int reuse_uvw   = allow_reuse && c->res_uvw_valid && c->res_u == u64 && c->res_v == v64 && c->res_w == w64;
    int reuse_rhozz = allow_reuse && c->res_rhozz_valid && c->res_rho == rho64 && c->res_zz == zz64;
    if (!reuse_uvw) {
        fast_f64_to_f32(u64, c->u_f32, n_u);
        fast_f64_to_f32(v64, c->v_f32, n_v);
        fast_f64_to_f32(w64, c->w_f32, n_w);
        c->res_u = u64; c->res_v = v64; c->res_w = w64;
        c->res_uvw_valid = allow_reuse ? 1 : 0;
    }
    if (!reuse_rhozz) {
        fast_f64_to_f32(rho64, c->rho_f32, n_pad);
        fast_f64_to_f32(zz64,  c->zz_f32,  n_pad * n_sc);
    }
    // DENSITY updates RHO/ZZ immediately after MASS_FINITE_DIFFERENCES
    c->res_rhozz_valid = 0;

    TransParamsC tp = make_trans_params(c);
    tp.n_fields = n_fields;
    tp.mw_corr  = (uint32_t)(mw_corr ? 1 : 0);
    tp.limiter  = (uint32_t)limiter;

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:g_pso_trans_build_rhoz];
        [enc setBuffer:c->buf_rho          offset:0 atIndex:0];
        [enc setBuffer:c->buf_zz           offset:0 atIndex:1];
        [enc setBuffer:g_thermo.buf_mwr_z  offset:0 atIndex:2];
        [enc setBuffer:c->buf_scalar_pad   offset:0 atIndex:3];
        [enc setBytes:&tp length:sizeof(tp)         atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:g_pso_trans_flux_lim];
        [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
        [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
        [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
        [enc setBuffer:c->buf_scalar_pad        offset:0 atIndex:3];
        [enc setBuffer:c->buf_fx                offset:0 atIndex:4];
        [enc setBuffer:c->buf_fy                offset:0 atIndex:5];
        [enc setBuffer:c->buf_fz                offset:0 atIndex:6];
        [enc setBuffer:c->buf_cell_offwall_mask offset:0 atIndex:7];
        [enc setBytes:&tp length:sizeof(tp)              atIndex:8];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)((kbar + 1) * (int)n_fields))
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        if (mw_corr) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:g_pso_trans_mw_corr];
            [enc setBuffer:c->buf_fx          offset:0 atIndex:0];
            [enc setBuffer:c->buf_fy          offset:0 atIndex:1];
            [enc setBuffer:c->buf_fz          offset:0 atIndex:2];
            [enc setBuffer:g_thermo.buf_mwr_z offset:0 atIndex:3];
            [enc setBytes:&tp length:sizeof(tp)        atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
           threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    // Note: slot 0 (RHO/MW) stays GPU-only -- eliminates 3 full 3D FP32->FP64 readbacks!
    fast_f32_to_f64(c->fx, fx_spec64, n_reg * n_sc);
    fast_f32_to_f64(c->fy, fy_spec64, n_reg * n_sc);
    fast_f32_to_f64(c->fz, fz_spec64, n_reg * n_sc);
    return 1;
}

// 2. DIVERGENCE_PART_1: Single-Command-Buffer Fused Diffusion + Zero-Sum + Thermal + Enthalpy Div + Species Adv DP!
int fds_apple_divg_diff_thermal_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int sim_mode, int const_gamma, int check_vn, int compute_enthalpy,
    int do_diff_zerosum, int mw_corr, int limiter,
    double rsc_t, double rpr_t, double cpopr,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *tmp64, const double *zz64,
    const double *mu64, const double *mu_dns64,
    double *rd_dzdx64, double *rd_dzdy64, double *rd_dzdz64,
    double *rhg64, double *kp64,
    double *kdtdx64, double *kdtdy64, double *kdtdz64,
    double *dzmax64)
{
    if (!g_thermo.ready) return 0;
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_sc  = (size_t)n_total_scalars;

    // Invalidate VELO->MASS residency tags (DIVG runs at end of half-step)
    c->res_uvw_valid   = 0;
    c->res_rhozz_valid = 0;
    c->divg_enth_ready = 0;
    c->divg_spec_ready = 0;

    // Upload dynamic 3D fields ONCE for the ENTIRE DIVERGENCE_PART_1 call! (Zero static topo copy!)
    fast_f64_to_f32(u64,      c->u_f32,      n_u);
    fast_f64_to_f32(v64,      c->v_f32,      n_v);
    fast_f64_to_f32(w64,      c->w_f32,      n_w);
    fast_f64_to_f32(rho64,    c->rho_f32,    n_pad);
    fast_f64_to_f32(tmp64,    c->tmp_f32,    n_pad);
    fast_f64_to_f32(zz64,     c->zz_f32,     n_pad * n_sc);
    fast_f64_to_f32(mu64,     c->mu_f32,     n_reg);
    fast_f64_to_f32(mu_dns64, c->mu_dns_f32, n_reg);

    int n_ext_walls = c->n_ext_walls_cur;
    TransParamsC tp = make_trans_params(c);
    tp.sim_mode         = (uint32_t)sim_mode;
    tp.const_gamma      = (uint32_t)(const_gamma ? 1 : 0);
    tp.check_vn         = (uint32_t)(check_vn ? 1 : 0);
    tp.compute_enthalpy = (uint32_t)(compute_enthalpy ? 1 : 0);
    tp.do_diff_zerosum  = (uint32_t)(do_diff_zerosum ? 1 : 0);
    tp.n_ext_walls      = (uint32_t)(n_ext_walls > 0 ? n_ext_walls : 0);
    tp.rsc_t            = (float)rsc_t;
    tp.rpr_t            = (float)rpr_t;
    tp.cpopr            = (float)cpopr;

    int do_gpu_enth = (compute_enthalpy && limiter >= 0) ? 1 : 0;
    int do_gpu_spec = (!const_gamma && limiter >= 0) ? 1 : 0;

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Pass 1: RHO_D, CP, R_H_G, KP, D_Z_MAX, and RHO_H_S_P
        [enc setComputePipelineState:g_pso_divg_diff_props];
        [enc setBuffer:c->buf_rho              offset:0 atIndex:0];
        [enc setBuffer:c->buf_tmp              offset:0 atIndex:1];
        [enc setBuffer:c->buf_zz               offset:0 atIndex:2];
        [enc setBuffer:c->buf_mu               offset:0 atIndex:3];
        [enc setBuffer:c->buf_mu_dns           offset:0 atIndex:4];
        [enc setBuffer:c->buf_cell_index       offset:0 atIndex:5];
        [enc setBuffer:c->buf_cell_solid       offset:0 atIndex:6];
        [enc setBuffer:g_thermo.buf_dz_tab     offset:0 atIndex:7];
        [enc setBuffer:g_thermo.buf_hsens_tab  offset:0 atIndex:8];
        [enc setBuffer:g_thermo.buf_cpz_tab    offset:0 atIndex:9];
        [enc setBuffer:g_thermo.buf_krsqmw_tab offset:0 atIndex:10];
        [enc setBuffer:g_thermo.buf_rsq_mw     offset:0 atIndex:11];
        [enc setBuffer:g_thermo.buf_sct_fac    offset:0 atIndex:12];
        [enc setBuffer:c->buf_rho_d            offset:0 atIndex:13];
        [enc setBuffer:c->buf_cp               offset:0 atIndex:14];
        [enc setBuffer:c->buf_rhg              offset:0 atIndex:15];
        [enc setBuffer:c->buf_kp               offset:0 atIndex:16];
        [enc setBuffer:c->buf_dzmax            offset:0 atIndex:17];
        [enc setBuffer:c->buf_rho_hs_pad       offset:0 atIndex:18];
        [enc setBytes:&tp length:sizeof(tp)             atIndex:19];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)c->nx_p, (NSUInteger)c->ny_p, (NSUInteger)c->nz_p)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Pass 2: External boundary KP ghost copy (DNS/LES)
        if ((sim_mode == 0 || sim_mode == 1) && n_ext_walls > 0) {
            [enc setComputePipelineState:g_pso_divg_kp_bc];
            [enc setBuffer:c->buf_kp        offset:0 atIndex:0];
            [enc setBuffer:c->buf_ext_pairs offset:0 atIndex:1];
            [enc setBytes:&tp length:sizeof(tp)      atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_ext_walls, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Pass 3: RHO_D_DZDX/Y/Z (+ in-register MAXLOC zero-sum!) and KDTDX/Y/Z
        [enc setComputePipelineState:g_pso_divg_fluxes];
        [enc setBuffer:c->buf_tmp      offset:0 atIndex:0];
        [enc setBuffer:c->buf_zz       offset:0 atIndex:1];
        [enc setBuffer:c->buf_rho_d    offset:0 atIndex:2];
        [enc setBuffer:c->buf_kp       offset:0 atIndex:3];
        [enc setBuffer:c->buf_rdxn     offset:0 atIndex:4];
        [enc setBuffer:c->buf_rdyn     offset:0 atIndex:5];
        [enc setBuffer:c->buf_rdzn     offset:0 atIndex:6];
        [enc setBuffer:c->buf_rd_dzdx  offset:0 atIndex:7];
        [enc setBuffer:c->buf_rd_dzdy  offset:0 atIndex:8];
        [enc setBuffer:c->buf_rd_dzdz  offset:0 atIndex:9];
        [enc setBuffer:c->buf_kdtdx    offset:0 atIndex:10];
        [enc setBuffer:c->buf_kdtdy    offset:0 atIndex:11];
        [enc setBuffer:c->buf_kdtdz    offset:0 atIndex:12];
        [enc setBytes:&tp length:sizeof(tp)     atIndex:13];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        // Pass 4: Fused Enthalpy Advection Flux Limiter + Interior Divergence (ZERO FX/FY/FZ readback!)
        if (do_gpu_enth) {
            TransParamsC tp_e = tp;
            tp_e.n_fields = 1u;
            tp_e.limiter  = (uint32_t)limiter;
            [enc setComputePipelineState:g_pso_trans_flux_lim];
            [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
            [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
            [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
            [enc setBuffer:c->buf_rho_hs_pad        offset:0 atIndex:3];
            [enc setBuffer:c->buf_fx                offset:0 atIndex:4];
            [enc setBuffer:c->buf_fy                offset:0 atIndex:5];
            [enc setBuffer:c->buf_fz                offset:0 atIndex:6];
            [enc setBuffer:c->buf_cell_offwall_mask offset:0 atIndex:7];
            [enc setBytes:&tp_e length:sizeof(tp_e)          atIndex:8];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
           threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:g_pso_divg_enthalpy_div];
            [enc setBuffer:c->buf_u              offset:0 atIndex:0];
            [enc setBuffer:c->buf_v              offset:0 atIndex:1];
            [enc setBuffer:c->buf_w              offset:0 atIndex:2];
            [enc setBuffer:c->buf_rho_hs_pad     offset:0 atIndex:3];
            [enc setBuffer:c->buf_fx             offset:0 atIndex:4];
            [enc setBuffer:c->buf_fy             offset:0 atIndex:5];
            [enc setBuffer:c->buf_fz             offset:0 atIndex:6];
            [enc setBuffer:c->buf_cell_wall_mask offset:0 atIndex:7];
            [enc setBuffer:c->buf_geom_1d        offset:0 atIndex:8];
            [enc setBuffer:c->buf_u_dot_del_hs   offset:0 atIndex:9];
            [enc setBytes:&tp_e length:sizeof(tp_e)       atIndex:10];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        }

        // Pass 5: Fused Species Advection + MW Correction + Interior DP Contribution (1 readback instead of 12!)
        if (do_gpu_spec) {
            if (do_gpu_enth) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            uint32_t n_fields = (uint32_t)(n_total_scalars + (mw_corr ? 1 : 0));
            TransParamsC tp_s = tp;
            tp_s.n_fields = n_fields;
            tp_s.mw_corr  = (uint32_t)(mw_corr ? 1 : 0);
            tp_s.limiter  = (uint32_t)limiter;

            [enc setComputePipelineState:g_pso_trans_build_rhoz];
            [enc setBuffer:c->buf_rho          offset:0 atIndex:0];
            [enc setBuffer:c->buf_zz           offset:0 atIndex:1];
            [enc setBuffer:g_thermo.buf_mwr_z  offset:0 atIndex:2];
            [enc setBuffer:c->buf_scalar_pad   offset:0 atIndex:3];
            [enc setBytes:&tp_s length:sizeof(tp_s)     atIndex:4];
            [enc dispatchThreads:MTLSizeMake(n_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:g_pso_trans_flux_lim];
            [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
            [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
            [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
            [enc setBuffer:c->buf_scalar_pad        offset:0 atIndex:3];
            [enc setBuffer:c->buf_fx                offset:0 atIndex:4];
            [enc setBuffer:c->buf_fy                offset:0 atIndex:5];
            [enc setBuffer:c->buf_fz                offset:0 atIndex:6];
            [enc setBuffer:c->buf_cell_offwall_mask offset:0 atIndex:7];
            [enc setBytes:&tp_s length:sizeof(tp_s)          atIndex:8];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)((kbar + 1) * (int)n_fields))
           threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (mw_corr) {
                [enc setComputePipelineState:g_pso_trans_mw_corr];
                [enc setBuffer:c->buf_fx          offset:0 atIndex:0];
                [enc setBuffer:c->buf_fy          offset:0 atIndex:1];
                [enc setBuffer:c->buf_fz          offset:0 atIndex:2];
                [enc setBuffer:g_thermo.buf_mwr_z offset:0 atIndex:3];
                [enc setBytes:&tp_s length:sizeof(tp_s)    atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
               threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            [enc setComputePipelineState:g_pso_divg_species_adv_dp];
            [enc setBuffer:c->buf_u              offset:0 atIndex:0];
            [enc setBuffer:c->buf_v              offset:0 atIndex:1];
            [enc setBuffer:c->buf_w              offset:0 atIndex:2];
            [enc setBuffer:c->buf_rho            offset:0 atIndex:3];
            [enc setBuffer:c->buf_tmp            offset:0 atIndex:4];
            [enc setBuffer:c->buf_zz             offset:0 atIndex:5];
            [enc setBuffer:c->buf_rhg            offset:0 atIndex:6];
            [enc setBuffer:c->buf_fx             offset:0 atIndex:7];
            [enc setBuffer:c->buf_fy             offset:0 atIndex:8];
            [enc setBuffer:c->buf_fz             offset:0 atIndex:9];
            [enc setBuffer:c->buf_cell_wall_mask offset:0 atIndex:10];
            [enc setBuffer:c->buf_geom_1d        offset:0 atIndex:11];
            [enc setBuffer:g_thermo.buf_hsens_tab offset:0 atIndex:12];
            [enc setBuffer:g_thermo.buf_mwr_z    offset:0 atIndex:13];
            [enc setBuffer:c->buf_dp_spec_adv    offset:0 atIndex:14];
            [enc setBytes:&tp_s length:sizeof(tp_s)       atIndex:15];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    if (n_total_scalars > 1) {
        fast_f32_to_f64(c->rd_dzdx, rd_dzdx64, n_reg * n_sc);
        fast_f32_to_f64(c->rd_dzdy, rd_dzdy64, n_reg * n_sc);
        fast_f32_to_f64(c->rd_dzdz, rd_dzdz64, n_reg * n_sc);
    }
    if (!const_gamma) {
        fast_f32_to_f64(c->rhg, rhg64, n_reg);
    }
    fast_f32_to_f64(c->kp,    kp64,    n_reg);
    fast_f32_to_f64(c->kdtdx, kdtdx64, n_reg);
    fast_f32_to_f64(c->kdtdy, kdtdy64, n_reg);
    fast_f32_to_f64(c->kdtdz, kdtdz64, n_reg);
    if (check_vn) {
        fast_f32_to_f64(c->dzmax, dzmax64, n_reg);
    }
    c->divg_enth_ready = do_gpu_enth;
    c->divg_spec_ready = do_gpu_spec;
    c->divg_state_resident = 1;
    return 1;
}

// 3. Zero-Dispatch Fetch of Precomputed Fused Enthalpy Advection Divergence
int fds_apple_divg_fetch_enthalpy_div(int nm, double *u_dot_del_hs64) {
    if (!g_trans_cache || nm >= g_trans_cap || !g_trans_cache[nm] || !g_trans_cache[nm]->divg_enth_ready)
        return 0;
    TransportMeshCache *c = g_trans_cache[nm];
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fast_f32_to_f64(c->u_dot_del_hs, u_dot_del_hs64, n_reg);
    c->divg_enth_ready = 0;
    return 1;
}

// 4. Zero-Dispatch Fetch of Precomputed Fused Species Advection DP Contribution
int fds_apple_divg_fetch_species_adv_dp(int nm, double *dp_spec_adv64) {
    if (!g_trans_cache || nm >= g_trans_cap || !g_trans_cache[nm] || !g_trans_cache[nm]->divg_spec_ready)
        return 0;
    TransportMeshCache *c = g_trans_cache[nm];
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fast_f32_to_f64(c->dp_spec_adv, dp_spec_adv64, n_reg);
    c->divg_spec_ready = 0;
    c->divg_state_resident = 0;
    return 1;
}

// 5. COMPUTE_VISCOSITY (Deardorff): Fused MU_DNS + U_C + FILL_EDGES + Separable float4 TEST_FILTER + MU
// Keeps (U, V, W, RHO, ZZ) resident in Unified Memory for zero-upload MASS_FINITE_DIFFERENCES & VELOCITY_FLUX!
int fds_apple_velo_deardorff_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int has_interp_ext, int allow_reuse,
    double c_deardorff, double tf_w0, double tf_w1,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *tmp64, const double *zz64,
    const float *ext_uvw_in,
    double *mu_dns64, double *mu64)
{
    if (!g_thermo.ready) return 0;
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_sc  = (size_t)n_total_scalars;

    fast_f64_to_f32(u64,       c->u_f32,      n_u);
    fast_f64_to_f32(v64,       c->v_f32,      n_v);
    fast_f64_to_f32(w64,       c->w_f32,      n_w);
    fast_f64_to_f32(rho64,     c->rho_f32,    n_pad);
    fast_f64_to_f32(tmp64,     c->tmp_f32,    n_pad);
    fast_f64_to_f32(zz64,      c->zz_f32,     n_pad * n_sc);
    fast_f64_to_f32(mu_dns64,  c->mu_dns_f32, n_reg);
    fast_f64_to_f32(mu64,      c->mu_f32,     n_reg);

    // Publish Unified Memory residency tags for zero-upload MASS & VELOCITY_FLUX!
    c->res_u = u64; c->res_v = v64; c->res_w = w64;
    c->res_rho = rho64; c->res_zz = zz64;
    c->res_uvw_valid   = allow_reuse ? 1 : 0;
    c->res_rhozz_valid = allow_reuse ? 1 : 0;

    int n_ext_walls = c->n_ext_walls_cur;
    if (has_interp_ext && n_ext_walls > 0) {
        memcpy(c->ext_uvw, ext_uvw_in, (size_t)n_ext_walls * 4UL * sizeof(float));
    }

    TransParamsC tp = make_trans_params(c);
    tp.n_ext_walls = (uint32_t)(n_ext_walls > 0 ? n_ext_walls : 0);
    tp.c_deardorff = (float)c_deardorff;
    tp.tf_w0       = (float)tf_w0;
    tp.tf_w1       = (float)tf_w1;

    int max_dim = ibar;
    if (jbar > max_dim) max_dim = jbar;
    if (kbar > max_dim) max_dim = kbar;

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. MU_DNS + UC0 interior
        [enc setComputePipelineState:g_pso_velo_mudns_uc];
        [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
        [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
        [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
        [enc setBuffer:c->buf_tmp               offset:0 atIndex:3];
        [enc setBuffer:c->buf_zz                offset:0 atIndex:4];
        [enc setBuffer:c->buf_cell_index        offset:0 atIndex:5];
        [enc setBuffer:c->buf_cell_solid        offset:0 atIndex:6];
        [enc setBuffer:g_thermo.buf_mursqmw_tab offset:0 atIndex:7];
        [enc setBuffer:g_thermo.buf_rsq_mw      offset:0 atIndex:8];
        [enc setBuffer:c->buf_mu_dns            offset:0 atIndex:9];
        [enc setBuffer:c->buf_uc0               offset:0 atIndex:10];
        [enc setBytes:&tp length:sizeof(tp)              atIndex:11];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)c->nx_g, (NSUInteger)c->ny_g, (NSUInteger)c->nz_g)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. External mesh boundary ghost fill
        if (n_ext_walls > 0) {
            [enc setComputePipelineState:g_pso_velo_uc_bc];
            [enc setBuffer:c->buf_uc0     offset:0 atIndex:0];
            [enc setBuffer:c->buf_ext_bc  offset:0 atIndex:1];
            [enc setBuffer:c->buf_ext_uvw offset:0 atIndex:2];
            [enc setBytes:&tp length:sizeof(tp)    atIndex:3];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_ext_walls, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // 3. FILL_EDGES (12 edges + 8 corners)
        [enc setComputePipelineState:g_pso_velo_uc_edges];
        [enc setBuffer:c->buf_uc0 offset:0 atIndex:0];
        [enc setBytes:&tp length:sizeof(tp) atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)max_dim, 1, 1)
       threadsPerThreadgroup:MTLSizeMake((max_dim < 64) ? 32UL : 64UL, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 4. Separable 1D X test filter (float4)
        [enc setComputePipelineState:g_pso_velo_tf_x];
        [enc setBuffer:c->buf_uc0 offset:0 atIndex:0];
        [enc setBuffer:c->buf_uc1 offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)c->ny_g, (NSUInteger)c->nz_g)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 5. Separable 1D Y test filter (float4)
        [enc setComputePipelineState:g_pso_velo_tf_y];
        [enc setBuffer:c->buf_uc1 offset:0 atIndex:0];
        [enc setBuffer:c->buf_uc2 offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)c->nz_g)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 6. Separable 1D Z test filter + Deardorff KSGS & MU
        [enc setComputePipelineState:g_pso_velo_tf_z_deardorff];
        [enc setBuffer:c->buf_uc0       offset:0 atIndex:0];
        [enc setBuffer:c->buf_uc2       offset:0 atIndex:1];
        [enc setBuffer:c->buf_rho       offset:0 atIndex:2];
        [enc setBuffer:c->buf_mu_dns    offset:0 atIndex:3];
        [enc setBuffer:c->buf_les_delta offset:0 atIndex:4];
        [enc setBuffer:c->buf_mu        offset:0 atIndex:5];
        [enc setBytes:&tp length:sizeof(tp)      atIndex:6];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fast_f32_to_f64(c->mu_dns_f32, mu_dns64, n_reg);
    fast_f32_to_f64(c->mu_f32,     mu64,     n_reg);
    return 1;
}

// 6. VELOCITY_FLUX: Zero-Topology-Copy + Resident U/V/W Vorticity/Stress + Momentum Flux (FVX, FVY, FVZ)
int fds_apple_velo_flux_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int allow_reuse, double foth,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *mu64, const double *dp64,
    const double *gx64, const double *gy64, const double *gz64,
    const float *edge_omega_in, const float *edge_tau_in,
    double *fvx64, double *fvy64, double *fvz64)
{
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;

    // Reuse U/V/W resident from COMPUTE_VISCOSITY / MASS_FINITE_DIFFERENCES!
    int reuse_uvw = allow_reuse && c->res_uvw_valid && c->res_u == u64 && c->res_v == v64 && c->res_w == w64;
    if (!reuse_uvw) {
        fast_f64_to_f32(u64, c->u_f32, n_u);
        fast_f64_to_f32(v64, c->v_f32, n_v);
        fast_f64_to_f32(w64, c->w_f32, n_w);
    }
    c->res_uvw_valid = 0;

    fast_f64_to_f32(rho64, c->rho_f32, n_pad);
    fast_f64_to_f32(mu64,  c->mu_f32,  n_reg);
    fast_f64_to_f32(dp64,  c->dp_f32,  n_reg);

    // Update ONLY time-varying gravity tail (gx, gy, gz) in geom_1d (~1 KB)
    int off_gx = c->nx_g + c->ny_g + c->nz_g + (ibar + 1) + (jbar + 1) + (kbar + 1) + c->nz_g;
    float *g = c->geom_1d + off_gx;
    fast_f64_to_f32(gx64, g, (size_t)(ibar + 1)); g += (ibar + 1);
    fast_f64_to_f32(gy64, g, (size_t)(ibar + 1)); g += (ibar + 1);
    fast_f64_to_f32(gz64, g, (size_t)(ibar + 1));

    int n_edges = c->n_edges_cur;
    memcpy(c->edge_omega, edge_omega_in, (size_t)(n_edges + 1) * 4UL * sizeof(float));
    memcpy(c->edge_tau,   edge_tau_in,   (size_t)(n_edges + 1) * 4UL * sizeof(float));

    memset(c->fvx, 0, n_reg * sizeof(float));
    memset(c->fvy, 0, n_reg * sizeof(float));
    memset(c->fvz, 0, n_reg * sizeof(float));

    TransParamsC tp = make_trans_params(c);
    tp.n_cells_ic = (uint32_t)c->n_cells_ic_cur;
    tp.n_edges    = (uint32_t)n_edges;
    tp.foth       = (float)foth;

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Pass 1: Vorticity & Stress Tensor (GPU-resident only!)
        [enc setComputePipelineState:g_pso_velo_vort_stress];
        [enc setBuffer:c->buf_u    offset:0 atIndex:0];
        [enc setBuffer:c->buf_v    offset:0 atIndex:1];
        [enc setBuffer:c->buf_w    offset:0 atIndex:2];
        [enc setBuffer:c->buf_mu   offset:0 atIndex:3];
        [enc setBuffer:c->buf_rdxn offset:0 atIndex:4];
        [enc setBuffer:c->buf_rdyn offset:0 atIndex:5];
        [enc setBuffer:c->buf_rdzn offset:0 atIndex:6];
        [enc setBuffer:c->buf_omx  offset:0 atIndex:7];
        [enc setBuffer:c->buf_omy  offset:0 atIndex:8];
        [enc setBuffer:c->buf_omz  offset:0 atIndex:9];
        [enc setBuffer:c->buf_txy  offset:0 atIndex:10];
        [enc setBuffer:c->buf_txz  offset:0 atIndex:11];
        [enc setBuffer:c->buf_tyz  offset:0 atIndex:12];
        [enc setBytes:&tp length:sizeof(tp) atIndex:13];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Pass 2: FVX, FVY, FVZ
        [enc setComputePipelineState:g_pso_velo_flux_xyz];
        [enc setBuffer:c->buf_u          offset:0 atIndex:0];
        [enc setBuffer:c->buf_v          offset:0 atIndex:1];
        [enc setBuffer:c->buf_w          offset:0 atIndex:2];
        [enc setBuffer:c->buf_rho        offset:0 atIndex:3];
        [enc setBuffer:c->buf_mu         offset:0 atIndex:4];
        [enc setBuffer:c->buf_dp         offset:0 atIndex:5];
        [enc setBuffer:c->buf_omx        offset:0 atIndex:6];
        [enc setBuffer:c->buf_omy        offset:0 atIndex:7];
        [enc setBuffer:c->buf_omz        offset:0 atIndex:8];
        [enc setBuffer:c->buf_txy        offset:0 atIndex:9];
        [enc setBuffer:c->buf_txz        offset:0 atIndex:10];
        [enc setBuffer:c->buf_tyz        offset:0 atIndex:11];
        [enc setBuffer:c->buf_cell_index offset:0 atIndex:12];
        [enc setBuffer:c->buf_cell_edge  offset:0 atIndex:13];
        [enc setBuffer:c->buf_edge_omega offset:0 atIndex:14];
        [enc setBuffer:c->buf_edge_tau   offset:0 atIndex:15];
        [enc setBuffer:c->buf_geom_1d    offset:0 atIndex:16];
        [enc setBuffer:c->buf_fvx        offset:0 atIndex:17];
        [enc setBuffer:c->buf_fvy        offset:0 atIndex:18];
        [enc setBuffer:c->buf_fvz        offset:0 atIndex:19];
        [enc setBytes:&tp length:sizeof(tp)       atIndex:20];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
       threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    fesetenv(&saved);

    fast_f32_to_f64(c->fvx, fvx64, n_reg);
    fast_f32_to_f64(c->fvy, fvy64, n_reg);
    fast_f32_to_f64(c->fvz, fvz64, n_reg);
    return 1;
}

#endif // WITH_APPLE_SILICON
