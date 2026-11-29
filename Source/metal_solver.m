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

static int g_backend_mode = FDS_BACKEND_CPU;
static int g_metal_checked = 0;
static int g_metal_ok = 0;
static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;

// Metal compute pipelines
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

static void *aligned_shared_alloc(size_t nbytes, size_t *out_aligned_bytes) {
    size_t sz = (nbytes < APPLE_PAGE_ALIGN) ? APPLE_PAGE_ALIGN
              : ((nbytes + APPLE_PAGE_ALIGN - 1UL) & ~(APPLE_PAGE_ALIGN - 1UL));
    void *ptr = NULL;
    if (posix_memalign(&ptr, APPLE_PAGE_ALIGN, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    if (out_aligned_bytes) *out_aligned_bytes = sz;
    return ptr;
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
            fprintf(stderr, " [Apple Metal] Shader compilation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        #define MAKE_PSO(var, fn_name) do { \
            id<MTLFunction> fn = [lib newFunctionWithName:@fn_name]; \
            if (!fn) { fprintf(stderr, " [Apple Metal] Missing kernel %s\n", fn_name); fesetenv(&saved_fenv); pthread_mutex_unlock(&g_init_lock); return 0; } \
            var = [g_device newComputePipelineStateWithFunction:fn error:&err]; \
            if (!var) { fprintf(stderr, " [Apple Metal] Pipeline error %s\n", fn_name); fesetenv(&saved_fenv); pthread_mutex_unlock(&g_init_lock); return 0; } \
        } while (0)

        MAKE_PSO(g_pso_pois_z_fwd,      "pois_z_fwd");
        MAKE_PSO(g_pso_pois_y_fwd_T,    "pois_y_fwd_T");
        MAKE_PSO(g_pso_pois_x_trid,     "pois_x_trid");
        MAKE_PSO(g_pso_pois_x_trid_per, "pois_x_trid_per");
        MAKE_PSO(g_pso_pois_y_inv_T,    "pois_y_inv_T");
        MAKE_PSO(g_pso_pois_z_inv,      "pois_z_inv");

        MAKE_PSO(g_pso_radi_init_oct,   "radi_init_oct");
        MAKE_PSO(g_pso_radi_wall_out,   "radi_wall_out");
        MAKE_PSO(g_pso_radi_slice,      "radi_wavefront_slice");
        MAKE_PSO(g_pso_radi_accum_uiid, "radi_accum_uiid");
        MAKE_PSO(g_pso_radi_wall_in,    "radi_wall_in");
        #undef MAKE_PSO

        g_metal_ok = 1;
    }
    fesetenv(&saved_fenv);
    pthread_mutex_unlock(&g_init_lock);
    return g_metal_ok;
}

void fds_apple_set_mode(int mode) {
    g_backend_mode = mode;
}

int fds_apple_get_mode(void) {
    return g_backend_mode;
}

void fds_apple_init_summary(int my_rank) {
    if (g_backend_mode == FDS_BACKEND_CPU) {
        const char *env = getenv("FDS_BACKEND");
        if (env) {
            if (strcasecmp(env, "gpu") == 0 || strcasecmp(env, "metal") == 0) {
                g_backend_mode = FDS_BACKEND_METAL;
            } else if (strcasecmp(env, "accel") == 0 || strcasecmp(env, "amx") == 0) {
                g_backend_mode = FDS_BACKEND_ACCEL;
            }
        }
    }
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
                fprintf(stderr, " Apple Silicon GPU : %s (Unified Memory=%s, MaxWorkingSet=%.1f GB, Mode=Metal4+AMX)\n",
                        [[g_device name] UTF8String],
                        [g_device hasUnifiedMemory] ? "YES" : "NO",
                        ws_gb);
            } else {
                fprintf(stderr, " Apple Silicon CPU : Accelerate AMX + NEON FP64 Backend Active\n");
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

#endif // WITH_APPLE_SILICON
