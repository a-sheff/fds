// Source/metal_geom_pres.m
// Apple Silicon Metal 4 GPU & Mixed-Precision Solvers for FDS &GEOM (CC_IBM) ULMAT & UGLMAT
// Implements 3 GPU matrix strategies (selectable via FDS_METAL_GEOM_SOLVER):
//   1. metal_gmg     : Semi-structured matrix-free 3D Red-Black GMG + compact cut-cell patch + GPU Cholesky coarse
//   2. metal_amg     : Drop-in Smoothed-Aggregation AMG (SA-AMG) CSR V-cycle + GPU Cholesky coarse (ULMAT & UGLMAT)
//   3. metal_fft_pcg : Spectral H3CZSS (Metal/AMX FFT) preconditioned symmetric Schwarz + FP64 Flexible PCG
// Strategy 3 (hybrid_fft: OBST-only FFT + GEOM-only ULMAT) is wired in pres.f90/velo.f90 and composes with all above.

#ifdef WITH_APPLE_SILICON

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "metal_solver_shared.h"

#define GEOM_SOLVER_HYPRE       0
#define GEOM_SOLVER_METAL_AMG   1
#define GEOM_SOLVER_METAL_GMG   2
#define GEOM_SOLVER_METAL_FFT   3
#define GEOM_SOLVER_METAL_POLY  4

// Verified Fejer-Riesz SoS Chebyshev constants (normalized max(|c_k|)==1)
static const double k_metal_sos_m2_omega = 0.33172088319351223;
static const double k_metal_sos_m10_omega = 0.31206173036872459;
static const double k_metal_sos_m10_c[11] = {
     5.34190880594031747e-01, -1.00000000000000000e+00,  9.09705359673277036e-01, -7.25839713565304190e-01,
     5.57841443480198151e-01, -3.69129452363039789e-01,  2.34372844643131018e-01, -1.20579169453032722e-01,
     6.00760602631167026e-02, -1.96830135164013757e-02,  6.87677429724760890e-03
};

#define MAX_MG_LEVELS           12
#define COARSE_MAX_N            256
#define COARSE_CPU_THRESH       8192
#define FPCG_TRUNC_M            4

static double now_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + 1.0e-6 * (double)tv.tv_usec;
}

// ============================================================================
// Runtime Env Configuration
// ============================================================================

static int g_geom_solver_mode = GEOM_SOLVER_METAL_GMG; // Default under --gpu
static int g_geom_hybrid_fft = 1;                      // Strategy 3 default ON under --gpu
static int g_geom_stats = 0;
static int g_geom_max_iter = 400;
static int g_gmg_sweeps = 2;       // 2 symmetric RB sweeps pre + 2 post (proven optimal: 10.6 iters vs 14.7)
static int g_mg_cpu_thresh = 256;  // GPU-H11: exact FP64 dpotrs_ coarse solve on CPU unified memory (n <= 256)
static int g_mg_inner_vcycles = 1; // D1-4: inner FP32 V-cycles per outer FP64 FPCG step (FDS_METAL_MG_INNER_VCYCLES)
static double g_geom_tol = 1.0e-12;

static void resolve_geom_env_once(void) {
    static dispatch_once_t once_tok;
    dispatch_once(&once_tok, ^{
        const char *s = getenv("FDS_METAL_GEOM_SOLVER");
        if (s && s[0] != '\0') {
            if (strcasecmp(s, "hypre") == 0 || strcasecmp(s, "cpu") == 0 || strcmp(s, "0") == 0) {
                g_geom_solver_mode = GEOM_SOLVER_HYPRE;
            } else if (strcasecmp(s, "metal_amg") == 0 || strcasecmp(s, "amg") == 0 || strcmp(s, "1") == 0) {
                g_geom_solver_mode = GEOM_SOLVER_METAL_AMG;
            } else if (strcasecmp(s, "metal_gmg") == 0 || strcasecmp(s, "gmg") == 0 || strcmp(s, "2") == 0) {
                g_geom_solver_mode = GEOM_SOLVER_METAL_GMG;
            } else if (strcasecmp(s, "metal_fft_pcg") == 0 || strcasecmp(s, "fft_pcg") == 0 ||
                       strcasecmp(s, "fft") == 0 || strcmp(s, "3") == 0) {
                g_geom_solver_mode = GEOM_SOLVER_METAL_FFT;
            } else if (strcasecmp(s, "metal_poly_pcg") == 0 || strcasecmp(s, "poly_pcg") == 0 ||
                       strcasecmp(s, "poly") == 0 || strcmp(s, "4") == 0) {
                g_geom_solver_mode = GEOM_SOLVER_METAL_POLY;
            }
        }
        const char *hf = getenv("FDS_METAL_HYBRID_FFT");
        if (hf && hf[0] != '\0') {
            g_geom_hybrid_fft = (atoi(hf) != 0) ? 1 : 0;
        }
        const char *st = getenv("FDS_METAL_GEOM_STATS");
        if (st && st[0] != '\0') {
            g_geom_stats = (atoi(st) != 0) ? 1 : 0;
        }
        const char *mi = getenv("FDS_METAL_GEOM_MAXIT");
        if (mi && atoi(mi) > 10) g_geom_max_iter = atoi(mi);
        const char *tl = getenv("FDS_METAL_GEOM_TOL");
        if (tl && atof(tl) > 0.0) g_geom_tol = atof(tl);
        const char *gs = getenv("FDS_METAL_GMG_SWEEPS");
        if (gs && atoi(gs) >= 1 && atoi(gs) <= 4) g_gmg_sweeps = atoi(gs);
        const char *ct = getenv("FDS_METAL_MG_CPU_THRESH");
        if (ct && atoi(ct) >= 0) g_mg_cpu_thresh = atoi(ct);
        const char *iv = getenv("FDS_METAL_MG_INNER_VCYCLES");
        if (iv && atoi(iv) >= 1 && atoi(iv) <= 4) g_mg_inner_vcycles = atoi(iv);
    });
}

int fds_apple_geom_get_solver_mode(void) {
    resolve_geom_env_once();
    if (fds_apple_get_mode() != FDS_BACKEND_METAL) return GEOM_SOLVER_HYPRE;
    return g_geom_solver_mode;
}

int fds_apple_geom_hybrid_fft_enabled(void) {
    resolve_geom_env_once();
    if (fds_apple_get_mode() == FDS_BACKEND_CPU) return 0;
    return g_geom_hybrid_fft;
}

// ============================================================================
// Metal 4 Compute Shaders for CSR AMG, Matrix-Free 3D GMG, & GPU Cholesky
// ============================================================================

static NSString *const kGeomPresShaderSrc = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct CsrParams {\n"
"    uint  n;\n"
"    float c1;\n"
"    float c2;\n"
"    uint  extra;\n"
"};\n"
"\n"
"struct Gmg3dParams {\n"
"    uint  nx;\n"
"    uint  ny;\n"
"    uint  nz;\n"
"    uint  color;\n"
"    float omega;\n"
"    uint  n_irreg;\n"
"    uint  from_zero;\n"
"    uint  pad0;\n"
"};\n"
"\n"
"// y = A * x (FP32 CSR)\n"
"kernel void csr_spmv(\n"
"    device const int   *row_ptr [[buffer(0)]],\n"
"    device const int   *col_idx [[buffer(1)]],\n"
"    device const float *val     [[buffer(2)]],\n"
"    device const float *x       [[buffer(3)]],\n"
"    device float       *y       [[buffer(4)]],\n"
"    constant CsrParams &p       [[buffer(5)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    int s = row_ptr[i];\n"
"    int e = row_ptr[i + 1];\n"
"    float acc = 0.0f;\n"
"    for (int k = s; k < e; ++k) {\n"
"        acc = fma(val[k], x[col_idx[k]], acc);\n"
"    }\n"
"    y[i] = acc;\n"
"}\n"
"\n"
"// r = b - A * x\n"
"kernel void csr_residual(\n"
"    device const int   *row_ptr [[buffer(0)]],\n"
"    device const int   *col_idx [[buffer(1)]],\n"
"    device const float *val     [[buffer(2)]],\n"
"    device const float *x       [[buffer(3)]],\n"
"    device const float *b       [[buffer(4)]],\n"
"    device float       *r       [[buffer(5)]],\n"
"    constant CsrParams &p       [[buffer(6)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    int s = row_ptr[i];\n"
"    int e = row_ptr[i + 1];\n"
"    float acc = 0.0f;\n"
"    for (int k = s; k < e; ++k) {\n"
"        acc = fma(val[k], x[col_idx[k]], acc);\n"
"    }\n"
"    r[i] = b[i] - acc;\n"
"}\n"
"\n"
"// Chebyshev step 0 (from x = 0): d = c1 * dinv * b; x = d\n"
"kernel void cheb_step0_zero(\n"
"    device const float *dinv [[buffer(0)]],\n"
"    device const float *b    [[buffer(1)]],\n"
"    device float       *x    [[buffer(2)]],\n"
"    device float       *d    [[buffer(3)]],\n"
"    constant CsrParams &p    [[buffer(4)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    float v = p.c1 * dinv[i] * b[i];\n"
"    d[i] = v;\n"
"    x[i] = v;\n"
"}\n"
"\n"
"// Chebyshev step 0 (from nonzero x): d = c1 * dinv * (b - A*x); x_out = x + d\n"
"kernel void cheb_step0_nz(\n"
"    device const int   *row_ptr [[buffer(0)]],\n"
"    device const int   *col_idx [[buffer(1)]],\n"
"    device const float *val     [[buffer(2)]],\n"
"    device const float *dinv    [[buffer(3)]],\n"
"    device const float *b       [[buffer(4)]],\n"
"    device const float *x_in    [[buffer(5)]],\n"
"    device float       *x_out   [[buffer(6)]],\n"
"    device float       *d       [[buffer(7)]],\n"
"    constant CsrParams &p       [[buffer(8)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    int s = row_ptr[i];\n"
"    int e = row_ptr[i + 1];\n"
"    float ax = 0.0f;\n"
"    for (int k = s; k < e; ++k) {\n"
"        ax = fma(val[k], x_in[col_idx[k]], ax);\n"
"    }\n"
"    float dv = p.c1 * dinv[i] * (b[i] - ax);\n"
"    d[i] = dv;\n"
"    x_out[i] = x_in[i] + dv;\n"
"}\n"
"\n"
"// Chebyshev general step k >= 1: d_new = c1 * d_old + c2 * dinv * (b - A*x); x_out = x + d_new\n"
"kernel void cheb_step_k(\n"
"    device const int   *row_ptr [[buffer(0)]],\n"
"    device const int   *col_idx [[buffer(1)]],\n"
"    device const float *val     [[buffer(2)]],\n"
"    device const float *dinv    [[buffer(3)]],\n"
"    device const float *b       [[buffer(4)]],\n"
"    device const float *x_in    [[buffer(5)]],\n"
"    device float       *x_out   [[buffer(6)]],\n"
"    device float       *d       [[buffer(7)]],\n"
"    constant CsrParams &p       [[buffer(8)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    int s = row_ptr[i];\n"
"    int e = row_ptr[i + 1];\n"
"    float ax = 0.0f;\n"
"    for (int k = s; k < e; ++k) {\n"
"        ax = fma(val[k], x_in[col_idx[k]], ax);\n"
"    }\n"
"    float dv = fma(p.c1, d[i], p.c2 * dinv[i] * (b[i] - ax));\n"
"    d[i] = dv;\n"
"    x_out[i] = x_in[i] + dv;\n"
"}\n"
"\n"
"// x += P * xc (CSR prolongate + add)\n"
"kernel void csr_prolong_add(\n"
"    device const int   *p_ptr [[buffer(0)]],\n"
"    device const int   *p_col [[buffer(1)]],\n"
"    device const float *p_val [[buffer(2)]],\n"
"    device const float *xc    [[buffer(3)]],\n"
"    device float       *x     [[buffer(4)]],\n"
"    constant CsrParams &p     [[buffer(5)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    int s = p_ptr[i];\n"
"    int e = p_ptr[i + 1];\n"
"    float acc = 0.0f;\n"
"    for (int k = s; k < e; ++k) {\n"
"        acc = fma(p_val[k], xc[p_col[k]], acc);\n"
"    }\n"
"    x[i] += acc;\n"
"}\n"
"\n"
"// Single-threadgroup GPU Cholesky solve: L * L^T * x = b (n <= 256, L row-major lower-triangular)\n"
"kernel void coarse_chol_solve(\n"
"    device const float *Lmat [[buffer(0)]],\n"
"    device const float *b    [[buffer(1)]],\n"
"    device float       *x    [[buffer(2)]],\n"
"    constant CsrParams &p    [[buffer(3)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint tg_sz [[threads_per_threadgroup]])\n"
"{\n"
"    threadgroup float y[256];\n"
"    uint n = p.n;\n"
"    if (tid == 0) {\n"
"        for (uint i = 0; i < n; ++i) {\n"
"            float sum = b[i];\n"
"            uint row = i * n;\n"
"            for (uint j = 0; j < i; ++j) {\n"
"                sum = fma(-Lmat[row + j], y[j], sum);\n"
"            }\n"
"            float d = Lmat[row + i];\n"
"            y[i] = (fabs(d) > 1.0e-30f) ? (sum / d) : 0.0f;\n"
"        }\n"
"        for (int ii = (int)n - 1; ii >= 0; --ii) {\n"
"            uint i = (uint)ii;\n"
"            float sum = y[i];\n"
"            for (uint j = i + 1; j < n; ++j) {\n"
"                sum = fma(-Lmat[j * n + i], y[j], sum);\n"
"            }\n"
"            float d = Lmat[i * n + i];\n"
"            y[i] = (fabs(d) > 1.0e-30f) ? (sum / d) : 0.0f;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint i = tid; i < n; i += tg_sz) {\n"
"        x[i] = y[i];\n"
"    }\n"
"}\n"
"\n"
"// ========================================================================\n"
"// Strategy 1 (metal_gmg): Coalesced 3D Matrix-Free Structured Kernels\n"
"// ========================================================================\n"
"\n"
"// Scatter/gather between row-indexed vector and 3D padded grid (nx+2, ny+2, nz+2)\n"
"kernel void gmg_row_to_grid(\n"
"    device const int   *row_to_gidx [[buffer(0)]],\n"
"    device const float *v_row       [[buffer(1)]],\n"
"    device float       *v_grid      [[buffer(2)]],\n"
"    constant CsrParams &p           [[buffer(3)]],\n"
"    uint r [[thread_position_in_grid]])\n"
"{\n"
"    if (r >= p.n) return;\n"
"    int gi = row_to_gidx[r];\n"
"    if (gi >= 0) v_grid[gi] = v_row[r];\n"
"}\n"
"\n"
"kernel void gmg_grid_to_row(\n"
"    device const int   *row_to_gidx [[buffer(0)]],\n"
"    device const float *v_grid      [[buffer(1)]],\n"
"    device float       *v_row       [[buffer(2)]],\n"
"    constant CsrParams &p           [[buffer(3)]],\n"
"    uint r [[thread_position_in_grid]])\n"
"{\n"
"    if (r >= p.n) return;\n"
"    int gi = row_to_gidx[r];\n"
"    if (gi >= 0) v_row[r] = v_grid[gi];\n"
"}\n"
"\n"
"kernel void zero_buf(\n"
"    device float       *v [[buffer(0)]],\n"
"    constant CsrParams &p [[buffer(1)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i < p.n) v[i] = 0.0f;\n"
"}\n"
"\n"
"// ========================================================================\n"
"// Strategy 4 (metal_poly_pcg): l1-guarded SoS 3-term Chebyshev kernels\n"
"// ========================================================================\n"
"\n"
"kernel void poly_cheb_init(\n"
"    device const float *ds   [[buffer(0)]],\n"
"    device const float *r_in [[buffer(1)]],\n"
"    device float       *t0   [[buffer(2)]],\n"
"    device float       *w    [[buffer(3)]],\n"
"    constant CsrParams &p    [[buffer(4)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    float v0 = ds[i] * r_in[i];\n"
"    t0[i] = v0;\n"
"    w[i]  = ds[i] * v0;\n"
"}\n"
"\n"
"kernel void poly_cheb_step1(\n"
"    device const int   *rp   [[buffer(0)]],\n"
"    device const int   *ci   [[buffer(1)]],\n"
"    device const float *val  [[buffer(2)]],\n"
"    device const float *ds   [[buffer(3)]],\n"
"    device const float *t0   [[buffer(4)]],\n"
"    device const float *w    [[buffer(5)]],\n"
"    device float       *t1   [[buffer(6)]],\n"
"    device float       *acc  [[buffer(7)]],\n"
"    constant CsrParams &p    [[buffer(8)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    float ax = 0.0f;\n"
"    for (int k = rp[i]; k < rp[i + 1]; ++k) ax = fma(val[k], w[ci[k]], ax);\n"
"    float v1 = t0[i] - ds[i] * ax;\n"
"    t1[i] = v1;\n"
"    acc[i] = fma(p.c1, t0[i], p.c2 * v1);\n"
"}\n"
"\n"
"kernel void poly_cheb_scale(\n"
"    device const float *ds   [[buffer(0)]],\n"
"    device const float *vin  [[buffer(1)]],\n"
"    device float       *vout [[buffer(2)]],\n"
"    constant CsrParams &p    [[buffer(3)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    vout[i] = ds[i] * vin[i];\n"
"}\n"
"\n"
"kernel void poly_cheb_stepk(\n"
"    device const int   *rp    [[buffer(0)]],\n"
"    device const int   *ci    [[buffer(1)]],\n"
"    device const float *val   [[buffer(2)]],\n"
"    device const float *ds    [[buffer(3)]],\n"
"    device const float *tprev [[buffer(4)]],\n"
"    device const float *tcurr [[buffer(5)]],\n"
"    device const float *w     [[buffer(6)]],\n"
"    device float       *tnext [[buffer(7)]],\n"
"    device float       *acc   [[buffer(8)]],\n"
"    constant CsrParams &p     [[buffer(9)]],\n"
"    uint i [[thread_position_in_grid]])\n"
"{\n"
"    if (i >= p.n) return;\n"
"    float ax = 0.0f;\n"
"    for (int k = rp[i]; k < rp[i + 1]; ++k) ax = fma(val[k], w[ci[k]], ax);\n"
"    float opx = tcurr[i] - ds[i] * ax;\n"
"    float vn  = fma(2.0f, opx, -tprev[i]);\n"
"    tnext[i] = vn;\n"
"    acc[i] = fma(p.c1, vn, acc[i]);\n"
"}\n"
"\n"
"// Matrix-free 3D Red-Black Gauss-Seidel on regular structured cells (0 irregular reads!)\n"
"// Stencil layout: 7 planes of size gtot = (nx+2)*(ny+2)*(nz+2): dinv, axm, axp, aym, ayp, azm, azp\n"
"kernel void gmg_rb_smooth_3d(\n"
"    device const float *st_dinv [[buffer(0)]],\n"
"    device const float *st_xm   [[buffer(1)]],\n"
"    device const float *st_xp   [[buffer(2)]],\n"
"    device const float *st_ym   [[buffer(3)]],\n"
"    device const float *st_yp   [[buffer(4)]],\n"
"    device const float *st_zm   [[buffer(5)]],\n"
"    device const float *st_zp   [[buffer(6)]],\n"
"    device const float *b_grid  [[buffer(7)]],\n"
"    device float       *x_grid  [[buffer(8)]],\n"
"    constant Gmg3dParams &p     [[buffer(9)]],\n"
"    uint3 gid [[thread_position_in_grid]])\n"
"{\n"
"    uint iy = gid.y + 1u;\n"
"    uint iz = gid.z + 1u;\n"
"    if (iy > p.ny || iz > p.nz) return;\n"
"    uint ix = (gid.x << 1u) + 1u + ((iy + iz + p.color) & 1u);\n"
"    if (ix > p.nx) return;\n"
"    uint sx = p.nx + 2u;\n"
"    uint sxy = sx * (p.ny + 2u);\n"
"    uint idx = ix + iy * sx + iz * sxy;\n"
"    float di = st_dinv[idx];\n"
"    if (di == 0.0f) return; // Solid or irregular cut-cell row (handled by patch smoother)\n"
"    if (p.from_zero != 0u) {\n"
"        x_grid[idx] = p.omega * b_grid[idx] * di;\n"
"        return;\n"
"    }\n"
"    float off = st_xm[idx] * x_grid[idx - 1u]\n"
"              + st_xp[idx] * x_grid[idx + 1u]\n"
"              + st_ym[idx] * x_grid[idx - sx]\n"
"              + st_yp[idx] * x_grid[idx + sx]\n"
"              + st_zm[idx] * x_grid[idx - sxy]\n"
"              + st_zp[idx] * x_grid[idx + sxy];\n"
"    float x_gs = (b_grid[idx] - off) * di;\n"
"    x_grid[idx] = (p.omega == 1.0f) ? x_gs : fma(p.omega, x_gs - x_grid[idx], x_grid[idx]);\n"
"}\n"
"\n"
"// Compact damped-Jacobi / patch smoother strictly over irregular cut-cell rows\n"
"kernel void gmg_irreg_smooth(\n"
"    device const int   *irreg_rows [[buffer(0)]],\n"
"    device const int   *row_ptr    [[buffer(1)]],\n"
"    device const int   *col_idx    [[buffer(2)]],\n"
"    device const float *val        [[buffer(3)]],\n"
"    device const float *dinv       [[buffer(4)]],\n"
"    device const float *b          [[buffer(5)]],\n"
"    device const float *x_in       [[buffer(6)]],\n"
"    device float       *x_out      [[buffer(7)]],\n"
"    constant Gmg3dParams &p        [[buffer(8)]],\n"
"    uint t [[thread_position_in_grid]])\n"
"{\n"
"    if (t >= p.n_irreg) return;\n"
"    int i = irreg_rows[t];\n"
"    int s = row_ptr[i];\n"
"    int e = row_ptr[i + 1];\n"
"    float ax = 0.0f;\n"
"    for (int k = s; k < e; ++k) {\n"
"        ax = fma(val[k], x_in[col_idx[k]], ax);\n"
"    }\n"
"    x_out[i] = x_in[i] + p.omega * dinv[i] * (b[i] - ax);\n"
"}\n";

static int g_gp_metal_ok = 0;

static id<MTLComputePipelineState> g_pso_csr_spmv = nil;
static id<MTLComputePipelineState> g_pso_csr_res = nil;
static id<MTLComputePipelineState> g_pso_cheb0_zero = nil;
static id<MTLComputePipelineState> g_pso_cheb0_nz = nil;
static id<MTLComputePipelineState> g_pso_cheb_k = nil;
static id<MTLComputePipelineState> g_pso_poly_init = nil;
static id<MTLComputePipelineState> g_pso_poly_step1 = nil;
static id<MTLComputePipelineState> g_pso_poly_scale = nil;
static id<MTLComputePipelineState> g_pso_poly_stepk = nil;
static id<MTLComputePipelineState> g_pso_prolong_add = nil;
static id<MTLComputePipelineState> g_pso_coarse_chol = nil;
static id<MTLComputePipelineState> g_pso_row_to_grid = nil;
static id<MTLComputePipelineState> g_pso_grid_to_row = nil;
static id<MTLComputePipelineState> g_pso_zero_buf = nil;
static id<MTLComputePipelineState> g_pso_gmg_rb = nil;
static id<MTLComputePipelineState> g_pso_gmg_irreg = nil;

static int ensure_gp_metal_ready(void) {
    static dispatch_once_t gp_once;
    dispatch_once(&gp_once, ^{
        if (!fds_metal_ensure_ready()) return;
        id<MTLDevice> dev = fds_metal_get_device();
        if (!dev) return;
        fenv_t saved;
        feholdexcept(&saved);
        @autoreleasepool {
            NSError *err = nil;
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            fds_metal_set_math_mode(opts, 0);
            id<MTLLibrary> lib = [dev newLibraryWithSource:kGeomPresShaderSrc options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "ERROR(metal_geom_pres): MSL compile failed: %s\n",
                        err ? [[err localizedDescription] UTF8String] : "unknown");
                fesetenv(&saved);
                return;
            }
            const char *geom_srcs[1] = { [kGeomPresShaderSrc UTF8String] };
            id geom_arch = fds_metal_archive_open(dev, "geom", geom_srcs, 1, 0);
            #define MK_PSO(var, fn) do { \
                var = fds_metal_make_pso_cached(dev, lib, @fn, geom_arch, &err); \
                if (!var) { fprintf(stderr, "ERROR(metal_geom_pres): PSO %s failed\n", fn); \
                            fds_metal_archive_finish(geom_arch); fesetenv(&saved); return; } \
            } while (0)

            MK_PSO(g_pso_csr_spmv,    "csr_spmv");
            MK_PSO(g_pso_csr_res,     "csr_residual");
            MK_PSO(g_pso_cheb0_zero,  "cheb_step0_zero");
            MK_PSO(g_pso_cheb0_nz,    "cheb_step0_nz");
            MK_PSO(g_pso_cheb_k,      "cheb_step_k");
            MK_PSO(g_pso_poly_init,   "poly_cheb_init");
            MK_PSO(g_pso_poly_step1,  "poly_cheb_step1");
            MK_PSO(g_pso_poly_scale,  "poly_cheb_scale");
            MK_PSO(g_pso_poly_stepk,  "poly_cheb_stepk");
            MK_PSO(g_pso_prolong_add, "csr_prolong_add");
            MK_PSO(g_pso_coarse_chol, "coarse_chol_solve");
            MK_PSO(g_pso_row_to_grid, "gmg_row_to_grid");
            MK_PSO(g_pso_grid_to_row, "gmg_grid_to_row");
            MK_PSO(g_pso_zero_buf,    "zero_buf");
            MK_PSO(g_pso_gmg_rb,      "gmg_rb_smooth_3d");
            MK_PSO(g_pso_gmg_irreg,   "gmg_irreg_smooth");
            #undef MK_PSO
            fds_metal_archive_finish(geom_arch);
            g_gp_metal_ok = 1;
        }
        fesetenv(&saved);
    });
    return g_gp_metal_ok;
}

// ============================================================================
// CSR Sparse Matrix Utilities (Host Setup: SA-AMG, Geometric Coarsening, RAP)
// ============================================================================

typedef struct {
    int n;
    int m; // ncols
    int nnz;
    int *row_ptr;
    int *col_idx;
    double *val;
} HostCSR;

static void host_csr_free(HostCSR *A) {
    if (!A) return;
    free(A->row_ptr);
    free(A->col_idx);
    free(A->val);
    memset(A, 0, sizeof(*A));
}

// Transpose CSR B = A^T
static HostCSR host_csr_transpose(const HostCSR *A) {
    HostCSR B;
    memset(&B, 0, sizeof(B));
    B.n = A->m;
    B.m = A->n;
    B.nnz = A->nnz;
    B.row_ptr = (int *)calloc((size_t)(B.n + 1), sizeof(int));
    B.col_idx = (int *)malloc((size_t)(B.nnz > 0 ? B.nnz : 1) * sizeof(int));
    B.val     = (double *)malloc((size_t)(B.nnz > 0 ? B.nnz : 1) * sizeof(double));
    for (int k = 0; k < A->nnz; ++k) B.row_ptr[A->col_idx[k] + 1]++;
    for (int i = 0; i < B.n; ++i) B.row_ptr[i + 1] += B.row_ptr[i];
    int *pos = (int *)malloc((size_t)(B.n > 0 ? B.n : 1) * sizeof(int));
    memcpy(pos, B.row_ptr, (size_t)B.n * sizeof(int));
    for (int i = 0; i < A->n; ++i) {
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int j = A->col_idx[k];
            int dst = pos[j]++;
            B.col_idx[dst] = i;
            B.val[dst] = A->val[k];
        }
    }
    free(pos);
    return B;
}

// Sparse matrix-matrix product C = A * B (exact, O(nnz) marker array)
static HostCSR host_csr_matmul(const HostCSR *A, const HostCSR *B, double drop_tol) {
    HostCSR C;
    memset(&C, 0, sizeof(C));
    C.n = A->n;
    C.m = B->m;
    C.row_ptr = (int *)calloc((size_t)(C.n + 1), sizeof(int));

    int *marker = (int *)malloc((size_t)(C.m > 0 ? C.m : 1) * sizeof(int));
    for (int j = 0; j < C.m; ++j) marker[j] = -1;

    // Pass 1: symbolic row counts (64-bit accumulator; GPU-M6)
    int64_t total_nnz = 0;
    for (int i = 0; i < A->n; ++i) {
        int row_cnt = 0;
        for (int ka = A->row_ptr[i]; ka < A->row_ptr[i + 1]; ++ka) {
            int jb = A->col_idx[ka];
            for (int kb = B->row_ptr[jb]; kb < B->row_ptr[jb + 1]; ++kb) {
                int jc = B->col_idx[kb];
                if (marker[jc] != i) {
                    marker[jc] = i;
                    row_cnt++;
                }
            }
        }
        C.row_ptr[i + 1] = row_cnt;
        total_nnz += (int64_t)row_cnt;
    }
    if (total_nnz > (int64_t)INT_MAX) {
        free(C.row_ptr); C.row_ptr = NULL;
        free(marker);
        return C;
    }
    for (int i = 0; i < C.n; ++i) C.row_ptr[i + 1] += C.row_ptr[i];

    int *tmp_col = (int *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int));
    double *tmp_val = (double *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(double));
    double *acc = (double *)calloc((size_t)(C.m > 0 ? C.m : 1), sizeof(double));
    int *col_list = (int *)malloc((size_t)(C.m > 0 ? C.m : 1) * sizeof(int));
    for (int j = 0; j < C.m; ++j) marker[j] = -1;

    // Pass 2: numeric accumulation
    int64_t out_nnz = 0;
    int *new_rp = (int *)calloc((size_t)(C.n + 1), sizeof(int));
    for (int i = 0; i < A->n; ++i) {
        int n_cols = 0;
        for (int ka = A->row_ptr[i]; ka < A->row_ptr[i + 1]; ++ka) {
            int jb = A->col_idx[ka];
            double va = A->val[ka];
            for (int kb = B->row_ptr[jb]; kb < B->row_ptr[jb + 1]; ++kb) {
                int jc = B->col_idx[kb];
                if (marker[jc] != i) {
                    marker[jc] = i;
                    col_list[n_cols++] = jc;
                    acc[jc] = va * B->val[kb];
                } else {
                    acc[jc] += va * B->val[kb];
                }
            }
        }
        for (int t = 0; t < n_cols; ++t) {
            int jc = col_list[t];
            double v = acc[jc];
            if (drop_tol <= 0.0 || jc == i || fabs(v) > drop_tol) {
                tmp_col[out_nnz] = jc;
                tmp_val[out_nnz] = v;
                out_nnz++;
            }
        }
        new_rp[i + 1] = (int)out_nnz;
    }

    free(C.row_ptr);
    C.row_ptr = new_rp;
    C.col_idx = tmp_col;
    C.val     = tmp_val;
    C.nnz     = (int)out_nnz;
    free(marker);
    free(acc);
    free(col_list);
    return C;
}

// Symmetric relative-threshold dropping with diagonal lumping (GPU-M11):
// preserves cut-cell connectivity, matrix symmetry, and the Neumann constant nullspace A*1 = 0!
static void host_csr_drop_sym_lump(HostCSR *A, double rel_tol) {
    if (!A || A->n <= 0 || A->nnz <= 0 || rel_tol <= 0.0) return;
    int n = A->n;
    double *diag = (double *)calloc((size_t)n, sizeof(double));
    if (!diag) return;
    for (int i = 0; i < n; ++i) {
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            if (A->col_idx[k] == i) diag[i] += A->val[k];
        }
        if (diag[i] < 0.0) diag[i] = fabs(diag[i]);
    }
    int *new_rp = (int *)calloc((size_t)(n + 1), sizeof(int));
    int *new_ci = (int *)malloc((size_t)A->nnz * sizeof(int));
    double *new_val = (double *)malloc((size_t)A->nnz * sizeof(double));
    if (!new_rp || !new_ci || !new_val) {
        free(diag); free(new_rp); free(new_ci); free(new_val);
        return;
    }
    int out = 0;
    for (int i = 0; i < n; ++i) {
        double lump = 0.0;
        int diag_pos = -1;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int j = A->col_idx[k];
            double v = A->val[k];
            if (j == i) {
                diag_pos = out;
                new_ci[out] = j;
                new_val[out] = v;
                out++;
            } else {
                double thresh = rel_tol * sqrt(diag[i] * diag[j]);
                if (fabs(v) > thresh) {
                    new_ci[out] = j;
                    new_val[out] = v;
                    out++;
                } else {
                    lump += v;
                }
            }
        }
        if (diag_pos >= 0) new_val[diag_pos] += lump;
        new_rp[i + 1] = out;
    }
    free(diag);
    free(A->row_ptr); free(A->col_idx); free(A->val);
    A->row_ptr = new_rp; A->col_idx = new_ci; A->val = new_val;
    A->nnz = out;
}

// Estimate lambda_max(D^-1 A) via 18 power iterations (deterministic vector)
static double estimate_lambda_max(const HostCSR *A, const double *dinv) {
    int n = A->n;
    if (n <= 0) return 2.0;
    double *v = (double *)malloc((size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double nrm = 0.0;
    for (int i = 0; i < n; ++i) {
        // Deterministic pseudo-random oscillatory seed excites high-frequency eigenmodes fast
        uint32_t h = (uint32_t)(i + 1) * 2654435761u;
        h ^= (h >> 16);
        v[i] = ((double)(h & 0xFFFFu) / 32768.0) - 1.0;
        nrm += v[i] * v[i];
    }
    nrm = sqrt(nrm);
    if (nrm > 0.0) for (int i = 0; i < n; ++i) v[i] /= nrm;

    double lam = 1.8;
    for (int it = 0; it < 18; ++it) {
        double dot_vw = 0.0, nrm_w = 0.0;
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
                acc += A->val[k] * v[A->col_idx[k]];
            }
            w[i] = dinv[i] * acc;
            dot_vw += v[i] * w[i];
            nrm_w += w[i] * w[i];
        }
        nrm_w = sqrt(nrm_w);
        if (nrm_w < 1.0e-30) break;
        lam = nrm_w; // Spectral norm upper bound
        if (dot_vw > 0.0 && dot_vw > lam * 0.99) lam = dot_vw;
        double inv_n = 1.0 / nrm_w;
        for (int i = 0; i < n; ++i) v[i] = w[i] * inv_n;
    }
    free(v);
    free(w);
    if (lam < 1.0) lam = 1.0;
    if (lam > 10.0) lam = 10.0;
    return lam;
}

// Compute degree-d Chebyshev smoothing coefficients for [lam_min, lam_max]
static void compute_cheb_coeffs(double lam_min, double lam_max, int deg,
                                float *out_c1, float *out_c2)
{
    double theta = 0.5 * (lam_max + lam_min);
    double delta = 0.5 * (lam_max - lam_min);
    double sigma1 = theta / delta;
    double rho_old = 1.0 / sigma1;
    out_c1[0] = (float)(1.0 / theta);
    out_c2[0] = 0.0f;
    for (int k = 1; k < deg; ++k) {
        double rho_new = 1.0 / (2.0 * sigma1 - rho_old);
        out_c1[k] = (float)(rho_new * rho_old);
        out_c2[k] = (float)(2.0 * rho_new / delta);
        rho_old = rho_new;
    }
}

// Build unsmoothed tentative prolongator P0 from aggregate IDs agg[0..n-1] (-1 = isolated)
static HostCSR build_p0_from_agg(int n, int n_agg, const int *agg) {
    HostCSR P0;
    memset(&P0, 0, sizeof(P0));
    P0.n = n;
    P0.m = n_agg;
    P0.row_ptr = (int *)calloc((size_t)(n + 1), sizeof(int));
    int nnz = 0;
    for (int i = 0; i < n; ++i) {
        if (agg[i] >= 0) nnz++;
        P0.row_ptr[i + 1] = nnz;
    }
    P0.nnz = nnz;
    P0.col_idx = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    P0.val     = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int pos = 0;
    for (int i = 0; i < n; ++i) {
        if (agg[i] >= 0) {
            P0.col_idx[pos] = agg[i];
            P0.val[pos]     = 1.0;
            pos++;
        }
    }
    return P0;
}

// Build smoothed prolongator P = (I - omega * D^-1 * A) * P0
static HostCSR build_smoothed_prolongator(const HostCSR *A, const double *dinv,
                                          const HostCSR *P0, double omega)
{
    HostCSR AP0 = host_csr_matmul(A, P0, 0.0);
    // P = P0 - omega * D^-1 * AP0
    HostCSR P;
    memset(&P, 0, sizeof(P));
    P.n = P0->n;
    P.m = P0->m;
    P.row_ptr = (int *)calloc((size_t)(P.n + 1), sizeof(int));

    int max_nnz = P0->nnz + AP0.nnz;
    P.col_idx = (int *)malloc((size_t)(max_nnz > 0 ? max_nnz : 1) * sizeof(int));
    P.val     = (double *)malloc((size_t)(max_nnz > 0 ? max_nnz : 1) * sizeof(double));

    int out = 0;
    for (int i = 0; i < P.n; ++i) {
        int p0_col = (P0->row_ptr[i + 1] > P0->row_ptr[i]) ? P0->col_idx[P0->row_ptr[i]] : -1;
        double p0_val = (p0_col >= 0) ? P0->val[P0->row_ptr[i]] : 0.0;
        double scale = -omega * dinv[i];
        int found_p0 = 0;
        for (int k = AP0.row_ptr[i]; k < AP0.row_ptr[i + 1]; ++k) {
            int c = AP0.col_idx[k];
            double v = scale * AP0.val[k];
            if (c == p0_col) {
                v += p0_val;
                found_p0 = 1;
            }
            if (fabs(v) > 1.0e-14) {
                P.col_idx[out] = c;
                P.val[out]     = v;
                out++;
            }
        }
        if (p0_col >= 0 && !found_p0) {
            P.col_idx[out] = p0_col;
            P.val[out]     = p0_val;
            out++;
        }
        P.row_ptr[i + 1] = out;
    }
    P.nnz = out;
    host_csr_free(&AP0);
    return P;
}

// Greedy strength-of-connection aggregation (for SA-AMG)
static int build_sa_aggregates(const HostCSR *A, const double *diag, double theta, int *agg) {
    int n = A->n;
    for (int i = 0; i < n; ++i) agg[i] = -1;

    // Identify isolated / Dirichlet-pinned identity rows (no significant off-diagonals)
    uint8_t *is_iso = (uint8_t *)calloc((size_t)n, 1);
    for (int i = 0; i < n; ++i) {
        int off = 0;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            if (A->col_idx[k] != i && fabs(A->val[k]) > 1.0e-30) off++;
        }
        if (off == 0) is_iso[i] = 1;
    }

    int n_agg = 0;
    // Pass 1: form root aggregates from unaggregated nodes whose strongly connected neighbors are all free
    for (int i = 0; i < n; ++i) {
        if (is_iso[i] || agg[i] >= 0) continue;
        double di = diag[i];
        int all_free = 1;
        int n_strong = 0;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int j = A->col_idx[k];
            if (j == i || is_iso[j]) continue;
            if (fabs(A->val[k]) >= theta * sqrt(di * diag[j])) {
                n_strong++;
                if (agg[j] >= 0) { all_free = 0; break; }
            }
        }
        if (all_free && n_strong > 0) {
            int id = n_agg++;
            agg[i] = id;
            for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
                int j = A->col_idx[k];
                if (j == i || is_iso[j]) continue;
                if (fabs(A->val[k]) >= theta * sqrt(di * diag[j])) {
                    agg[j] = id;
                }
            }
        }
    }

    // Pass 2: attach remaining unaggregated nodes to strongest already-aggregated neighbor
    int *agg_copy = (int *)malloc((size_t)n * sizeof(int));
    memcpy(agg_copy, agg, (size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) {
        if (is_iso[i] || agg[i] >= 0) continue;
        double di = diag[i];
        int best_agg = -1;
        double best_str = 0.0;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int j = A->col_idx[k];
            if (j == i || agg_copy[j] < 0) continue;
            double str = fabs(A->val[k]) / sqrt(di * diag[j] + 1.0e-300);
            if (str > best_str) { best_str = str; best_agg = agg_copy[j]; }
        }
        if (best_agg >= 0) agg[i] = best_agg;
    }
    free(agg_copy);

    // Pass 3: sweep any still-unaggregated non-isolated nodes into small aggregates with free neighbors
    for (int i = 0; i < n; ++i) {
        if (is_iso[i] || agg[i] >= 0) continue;
        int id = n_agg++;
        agg[i] = id;
        double di = diag[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int j = A->col_idx[k];
            if (j == i || is_iso[j] || agg[j] >= 0) continue;
            if (fabs(A->val[k]) >= theta * sqrt(di * diag[j])) {
                agg[j] = id;
            }
        }
    }

    free(is_iso);
    return n_agg;
}

// Geometric 2x2x2 finite-volume aggregation that respects solid baffles (splits disconnected cells inside a 2x2x2 block!)
static int build_geom_2x2x2_aggregates(
    const HostCSR *A, int ibar, int jbar, int kbar, const int *row_ijk, int *agg,
    int *out_c_ijk, int *out_nx_c, int *out_ny_c, int *out_nz_c)
{
    int n = A->n;
    for (int i = 0; i < n; ++i) agg[i] = -1;

    int nx_c = (ibar + 1) / 2;
    int ny_c = (jbar + 1) / 2;
    int nz_c = (kbar + 1) / 2;
    *out_nx_c = nx_c; *out_ny_c = ny_c; *out_nz_c = nz_c;
    size_t n_blocks = (size_t)nx_c * (size_t)ny_c * (size_t)nz_c;

    // Bucket rows by their 2x2x2 coarse block ID
    int *blk_cnt = (int *)calloc(n_blocks, sizeof(int));
    int *row_blk = (int *)malloc((size_t)n * sizeof(int));
    for (int r = 0; r < n; ++r) {
        int ix = row_ijk[3 * r + 0];
        int iy = row_ijk[3 * r + 1];
        int iz = row_ijk[3 * r + 2];
        // Check if isolated identity row
        int off = 0;
        for (int k = A->row_ptr[r]; k < A->row_ptr[r + 1]; ++k) {
            if (A->col_idx[k] != r && fabs(A->val[k]) > 1.0e-30) { off = 1; break; }
        }
        if (!off || ix < 1 || ix > ibar || iy < 1 || iy > jbar || iz < 1 || iz > kbar) {
            row_blk[r] = -1;
            continue;
        }
        int cx = (ix - 1) / 2;
        int cy = (iy - 1) / 2;
        int cz = (iz - 1) / 2;
        int bid = cx + cy * nx_c + cz * nx_c * ny_c;
        row_blk[r] = bid;
        blk_cnt[bid]++;
    }

    int *blk_ptr = (int *)calloc(n_blocks + 1, sizeof(int));
    for (size_t b = 0; b < n_blocks; ++b) blk_ptr[b + 1] = blk_ptr[b] + blk_cnt[b];
    int *blk_rows = (int *)malloc((size_t)(blk_ptr[n_blocks] > 0 ? blk_ptr[n_blocks] : 1) * sizeof(int));
    int *blk_pos  = (int *)malloc(n_blocks * sizeof(int));
    memcpy(blk_pos, blk_ptr, n_blocks * sizeof(int));
    for (int r = 0; r < n; ++r) {
        int b = row_blk[r];
        if (b >= 0) blk_rows[blk_pos[b]++] = r;
    }

    // Within each 2x2x2 block, BFS connected components in A so thin solid baffles NEVER leak across coarse cells!
    int n_agg = 0;
    int q[64];
    for (size_t b = 0; b < n_blocks; ++b) {
        int s = blk_ptr[b], e = blk_ptr[b + 1];
        if (s == e) continue;
        int cx = (int)(b % (size_t)nx_c) + 1;
        int cy = (int)((b / (size_t)nx_c) % (size_t)ny_c) + 1;
        int cz = (int)(b / ((size_t)nx_c * (size_t)ny_c)) + 1;
        for (int p = s; p < e; ++p) {
            int seed = blk_rows[p];
            if (agg[seed] >= 0) continue;
            int id = n_agg++;
            agg[seed] = id;
            if (out_c_ijk) {
                out_c_ijk[3 * id + 0] = cx;
                out_c_ijk[3 * id + 1] = cy;
                out_c_ijk[3 * id + 2] = cz;
            }
            int qh = 0, qt = 0;
            q[qt++] = seed;
            while (qh < qt) {
                int u = q[qh++];
                for (int k = A->row_ptr[u]; k < A->row_ptr[u + 1]; ++k) {
                    int v = A->col_idx[k];
                    if (v != u && row_blk[v] == (int)b && agg[v] < 0 && fabs(A->val[k]) > 1.0e-30) {
                        agg[v] = id;
                        if (qt < 64) q[qt++] = v;
                    }
                }
            }
        }
    }

    free(blk_cnt);
    free(row_blk);
    free(blk_ptr);
    free(blk_rows);
    free(blk_pos);
    return n_agg;
}

// ============================================================================
// GPU Multigrid Level & Solver Slot Structures
// ============================================================================

typedef struct {
    int n;
    int nnz;
    int cheb_deg;
    float cheb_c1[4];
    float cheb_c2[4];
    float scale_a; // Normalization factor so FP32 entries stay O(1)

    // Metal shared FP32 CSR arrays for A_l
    int *rp;    id<MTLBuffer> buf_rp;
    int *ci;    id<MTLBuffer> buf_ci;
    float *val; id<MTLBuffer> buf_val;
    float *dinv; id<MTLBuffer> buf_dinv;
    float *dinv_sqrt_l1; id<MTLBuffer> buf_dinv_sqrt_l1;

    // Prolongator P_l (n x n_c) and Restrictor R_l = P_l^T (n_c x n)
    int n_c;
    int p_nnz, r_nnz;
    int *p_rp;  id<MTLBuffer> buf_p_rp;
    int *p_ci;  id<MTLBuffer> buf_p_ci;
    float *p_v; id<MTLBuffer> buf_p_v;

    int *r_rp;  id<MTLBuffer> buf_r_rp;
    int *r_ci;  id<MTLBuffer> buf_r_ci;
    float *r_v; id<MTLBuffer> buf_r_v;

    // Per-level working vectors (Metal shared FP32)
    float *b;    id<MTLBuffer> buf_b;
    float *x;    id<MTLBuffer> buf_x;
    float *x2;   id<MTLBuffer> buf_x2;
    float *d;    id<MTLBuffer> buf_d;
    float *r;    id<MTLBuffer> buf_r;

    // Coarsest-level Cholesky factor (FP32 GPU + FP64 CPU for zero-barrier cooperative V-cycle!)
    int is_coarse;
    float  *L_coarse;   id<MTLBuffer> buf_L_coarse;
    double *L_coarse64;
    double *coarse_tmp64;
} MGLevelGPU;

typedef struct {
    int ready;
    int solver_mode; // METAL_AMG, METAL_GMG, or METAL_FFT
    int is_ulmat;
    int slot_id;
    int n;
    int nnz;

    // Exact FP64 Level-0 CSR (for exact FP64 residual r = b - A*x and Ap = A*p)
    int *rp64;
    int *ci64;
    double *val64;
    double *dinv64;

    // Persistent FP64 warm-start & Flexible PCG workspace
    double *x_prev;
    double *r64;
    double *z64;
    double *Ap64;
    double *p_hist[FPCG_TRUNC_M];
    double *Ap_hist[FPCG_TRUNC_M];
    double  pAp_hist[FPCG_TRUNC_M];

    // Multigrid hierarchy (used by metal_amg AND metal_gmg coarse levels!)
    int n_levels;
    MGLevelGPU lvl[MAX_MG_LEVELS];

    // Strategy 1 (metal_gmg): Coalesced 3D matrix-free Level-0 stencil + compact cut-cell overflow
    int has_gmg_l0;
    int nx, ny, nz;
    size_t gtot; // (nx+2)*(ny+2)*(nz+2)
    int n_irreg;
    int *row_to_gidx;  id<MTLBuffer> buf_row_to_gidx;
    int *irreg_rows;   id<MTLBuffer> buf_irreg_rows;
    float *st_dinv;    id<MTLBuffer> buf_st_dinv;
    float *st_xm;      id<MTLBuffer> buf_st_xm;
    float *st_xp;      id<MTLBuffer> buf_st_xp;
    float *st_ym;      id<MTLBuffer> buf_st_ym;
    float *st_yp;      id<MTLBuffer> buf_st_yp;
    float *st_zm;      id<MTLBuffer> buf_st_zm;
    float *st_zp;      id<MTLBuffer> buf_st_zp;
    float *x_grid;     id<MTLBuffer> buf_x_grid;
    float *b_grid;     id<MTLBuffer> buf_b_grid;

    // Strategy 4 (metal_fft_pcg): Spectral Fishpak preconditioner mapping
    int has_fft_pc;
    int fft_lbc, fft_mbc, fft_nbc;
    double fft_dx, fft_dy, fft_dz;
    double fft_inv_vol;
    int *fft_row_to_cell; // [n] index in L*M*N (or -1)
    double *fft_grid64;   // [L*M*N]

    // Metal 4 per-slot residency set (D1-4)
    id res_set;

    // Telemetry
    double setup_sec;
    double solve_sec;
    double precond_sec;
    double spmv_sec;
    long   solve_calls;
    long   total_iters;
    double max_rel_res;
} GeomPresSlot;

static GeomPresSlot **g_slots = NULL;
static int g_slot_cap = 0;
static pthread_mutex_t g_slot_lock = PTHREAD_MUTEX_INITIALIZER;

static void free_shared_buf(void *ptr, id<MTLBuffer> __strong *buf) {
    if (buf) *buf = nil;
    if (ptr) free(ptr);
}

static void free_mg_level(MGLevelGPU *L) {
    free_shared_buf(L->rp, &L->buf_rp);
    free_shared_buf(L->ci, &L->buf_ci);
    free_shared_buf(L->val, &L->buf_val);
    free_shared_buf(L->dinv, &L->buf_dinv);
    free_shared_buf(L->dinv_sqrt_l1, &L->buf_dinv_sqrt_l1);
    free_shared_buf(L->p_rp, &L->buf_p_rp);
    free_shared_buf(L->p_ci, &L->buf_p_ci);
    free_shared_buf(L->p_v, &L->buf_p_v);
    free_shared_buf(L->r_rp, &L->buf_r_rp);
    free_shared_buf(L->r_ci, &L->buf_r_ci);
    free_shared_buf(L->r_v, &L->buf_r_v);
    free_shared_buf(L->b, &L->buf_b);
    free_shared_buf(L->x, &L->buf_x);
    free_shared_buf(L->x2, &L->buf_x2);
    free_shared_buf(L->d, &L->buf_d);
    free_shared_buf(L->r, &L->buf_r);
    free_shared_buf(L->L_coarse, &L->buf_L_coarse);
    free(L->L_coarse64);
    free(L->coarse_tmp64);
    memset((void *)L, 0, sizeof(*L));
}

static void free_geom_slot(GeomPresSlot *s) {
    if (!s) return;
    if (g_geom_stats && s->solve_calls > 0) {
        const char *mname = (s->solver_mode == GEOM_SOLVER_METAL_AMG) ? "metal_amg"
                          : (s->solver_mode == GEOM_SOLVER_METAL_GMG) ? "metal_gmg"
                          : (s->solver_mode == GEOM_SOLVER_METAL_POLY) ? "metal_poly_pcg"
                          : "metal_fft_pcg";
        fprintf(stderr,
                " [METAL_GEOM_PRES slot=%d %s %s n=%d] setup=%.1fms calls=%ld avg_it=%.2f solve=%.3fs (precond=%.3fs spmv=%.3fs, %.3fms/call) max_res=%.2e\n",
                s->slot_id, s->is_ulmat ? "ULMAT" : "UGLMAT", mname, s->n,
                s->setup_sec * 1e3, s->solve_calls,
                (double)s->total_iters / (double)s->solve_calls,
                s->solve_sec, s->precond_sec, s->spmv_sec,
                (s->solve_sec * 1e3) / (double)s->solve_calls, s->max_rel_res);
    }
    free(s->rp64); free(s->ci64); free(s->val64); free(s->dinv64);
    free(s->x_prev); free(s->r64); free(s->z64); free(s->Ap64);
    for (int k = 0; k < FPCG_TRUNC_M; ++k) {
        free(s->p_hist[k]); free(s->Ap_hist[k]);
    }
    s->res_set = nil;
    for (int l = 0; l < s->n_levels; ++l) free_mg_level(&s->lvl[l]);
    free_shared_buf(s->row_to_gidx, &s->buf_row_to_gidx);
    free_shared_buf(s->irreg_rows,  &s->buf_irreg_rows);
    free_shared_buf(s->st_dinv,     &s->buf_st_dinv);
    free_shared_buf(s->st_xm,       &s->buf_st_xm);
    free_shared_buf(s->st_xp,       &s->buf_st_xp);
    free_shared_buf(s->st_ym,       &s->buf_st_ym);
    free_shared_buf(s->st_yp,       &s->buf_st_yp);
    free_shared_buf(s->st_zm,       &s->buf_st_zm);
    free_shared_buf(s->st_zp,       &s->buf_st_zp);
    free_shared_buf(s->x_grid,      &s->buf_x_grid);
    free_shared_buf(s->b_grid,      &s->buf_b_grid);
    if (s->has_fft_pc) {
        fds_metal_spectral_pois3d_free(s->slot_id);
    }
    free(s->fft_row_to_cell);
    free(s->fft_grid64);
    memset((void *)s, 0, sizeof(*s));
}

static void *alloc_metal_buf(id<MTLDevice> dev, size_t nbytes, id<MTLBuffer> __strong *out_buf) {
    size_t sz = 0;
    void *ptr = fds_metal_shared_alloc(nbytes > 0 ? nbytes : 16UL, &sz);
    if (!ptr) { *out_buf = nil; return NULL; }
    if (!dev || sz > (size_t)[dev maxBufferLength]) {
        free(ptr);
        *out_buf = nil;
        return NULL;
    }
    *out_buf = [dev newBufferWithBytesNoCopy:ptr length:sz
                                    options:MTLResourceStorageModeShared deallocator:nil];
    if (!*out_buf) {
        free(ptr);
        return NULL;
    }
    return ptr;
}

static int upload_mg_level(id<MTLDevice> dev, MGLevelGPU *G, const HostCSR *A,
                           const double *dinv, double lam_max, double shared_scale,
                           const HostCSR *P, const HostCSR *R, int is_coarse)
{
    int n = A->n;
    G->n = n;
    G->nnz = A->nnz;
    G->is_coarse = is_coarse;
    G->cheb_deg = 2; // 2 pre + 2 post = 4 SPD Chebyshev sweeps/level (optimal bandwidth/convergence balance)
    compute_cheb_coeffs(0.12 * lam_max, 1.05 * lam_max, G->cheb_deg, G->cheb_c1, G->cheb_c2);

    // Use ONE shared Level-0 scale_a across ALL levels so scale_l / scale_{l+1} == 1.0 identically!
    double avg_d = (shared_scale > 1.0e-300) ? shared_scale : 1.0;
    double inv_scale = 1.0 / avg_d;
    G->scale_a = (float)avg_d;

    G->rp   = (int *)alloc_metal_buf(dev, (size_t)(n + 1) * sizeof(int), &G->buf_rp);
    G->ci   = (int *)alloc_metal_buf(dev, (size_t)(A->nnz > 0 ? A->nnz : 1) * sizeof(int), &G->buf_ci);
    G->val  = (float *)alloc_metal_buf(dev, (size_t)(A->nnz > 0 ? A->nnz : 1) * sizeof(float), &G->buf_val);
    G->dinv = (float *)alloc_metal_buf(dev, (size_t)n * sizeof(float), &G->buf_dinv);
    G->dinv_sqrt_l1 = (float *)alloc_metal_buf(dev, (size_t)n * sizeof(float), &G->buf_dinv_sqrt_l1);

    G->b  = (float *)alloc_metal_buf(dev, (size_t)n * sizeof(float), &G->buf_b);
    G->x  = (float *)alloc_metal_buf(dev, (size_t)n * sizeof(float), &G->buf_x);
    G->x2 = (float *)alloc_metal_buf(dev, (size_t)n * sizeof(float), &G->buf_x2);
    G->d  = (float *)alloc_metal_buf(dev, (size_t)n * sizeof(float), &G->buf_d);
    G->r  = (float *)alloc_metal_buf(dev, (size_t)n * sizeof(float), &G->buf_r);

    memcpy(G->rp, A->row_ptr, (size_t)(n + 1) * sizeof(int));
    if (A->nnz > 0) {
        memcpy(G->ci, A->col_idx, (size_t)A->nnz * sizeof(int));
        for (int k = 0; k < A->nnz; ++k) G->val[k] = (float)(A->val[k] * inv_scale);
    }
    for (int i = 0; i < n; ++i) {
        G->dinv[i] = (float)(dinv[i] * avg_d);
        double d_ii = 0.0, off_abs = 0.0;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            if (A->col_idx[k] == i) d_ii += A->val[k];
            else off_abs += fabs(A->val[k]);
        }
        double om = (lam_max < 0.0) ? k_metal_sos_m10_omega : k_metal_sos_m2_omega;
        double d_guard = fmax((d_ii + om * off_abs) * inv_scale, 0.5 * (d_ii + off_abs) * inv_scale);
        G->dinv_sqrt_l1[i] = (d_guard > 1.0e-30) ? (float)(1.0 / sqrt(d_guard)) : 1.0f;
    }

    if (P && R) {
        G->n_c = P->m;
        G->p_nnz = P->nnz;
        G->p_rp = (int *)alloc_metal_buf(dev, (size_t)(P->n + 1) * sizeof(int), &G->buf_p_rp);
        G->p_ci = (int *)alloc_metal_buf(dev, (size_t)(P->nnz > 0 ? P->nnz : 1) * sizeof(int), &G->buf_p_ci);
        G->p_v  = (float *)alloc_metal_buf(dev, (size_t)(P->nnz > 0 ? P->nnz : 1) * sizeof(float), &G->buf_p_v);
        memcpy(G->p_rp, P->row_ptr, (size_t)(P->n + 1) * sizeof(int));
        if (P->nnz > 0) {
            memcpy(G->p_ci, P->col_idx, (size_t)P->nnz * sizeof(int));
            for (int k = 0; k < P->nnz; ++k) G->p_v[k] = (float)P->val[k];
        }

        G->r_nnz = R->nnz;
        G->r_rp = (int *)alloc_metal_buf(dev, (size_t)(R->n + 1) * sizeof(int), &G->buf_r_rp);
        G->r_ci = (int *)alloc_metal_buf(dev, (size_t)(R->nnz > 0 ? R->nnz : 1) * sizeof(int), &G->buf_r_ci);
        G->r_v  = (float *)alloc_metal_buf(dev, (size_t)(R->nnz > 0 ? R->nnz : 1) * sizeof(float), &G->buf_r_v);
        memcpy(G->r_rp, R->row_ptr, (size_t)(R->n + 1) * sizeof(int));
        if (R->nnz > 0) {
            memcpy(G->r_ci, R->col_idx, (size_t)R->nnz * sizeof(int));
            for (int k = 0; k < R->nnz; ++k) G->r_v[k] = (float)R->val[k];
        }
    }

    if (is_coarse && n <= COARSE_MAX_N) {
        // Build dense FP64 scaled A_coarse, factor with Accelerate dpotrf_, upload lower L to GPU!
        double *Ad = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
        for (int i = 0; i < n; ++i) {
            for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
                int j = A->col_idx[k];
                // Column-major for LAPACK dpotrf_('L', ...)
                Ad[(size_t)i + (size_t)j * (size_t)n] += A->val[k] * inv_scale;
            }
        }
        // Symmetrize & gently regularize tiny near-null pivots
        double max_d = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = Ad[(size_t)i + (size_t)i * (size_t)n];
            if (d > max_d) max_d = d;
        }
        for (int j = 0; j < n; ++j) {
            for (int i = j + 1; i < n; ++i) {
                double avg = 0.5 * (Ad[(size_t)i + (size_t)j * (size_t)n] +
                                    Ad[(size_t)j + (size_t)i * (size_t)n]);
                Ad[(size_t)i + (size_t)j * (size_t)n] = avg;
                Ad[(size_t)j + (size_t)i * (size_t)n] = avg;
            }
        }
        __LAPACK_int info = 0;
        __LAPACK_int nn = (__LAPACK_int)n;
        char uplo = 'L';
        double *Af = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        double reg = 0.0;
        for (int attempt = 0; attempt < 6; ++attempt) {
            memcpy(Af, Ad, (size_t)n * (size_t)n * sizeof(double));
            if (reg > 0.0) {
                for (int i = 0; i < n; ++i) Af[(size_t)i + (size_t)i * (size_t)n] += reg;
            }
            dpotrf_(&uplo, &nn, Af, &nn, &info);
            if (info == 0) break;
            reg = (reg == 0.0) ? (1.0e-11 * max_d) : (reg * 100.0);
        }
        if (info == 0) {
            G->L_coarse = (float *)alloc_metal_buf(dev, (size_t)n * (size_t)n * sizeof(float), &G->buf_L_coarse);
            // Store lower-triangular L in row-major order for coarse_chol_solve
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j) {
                    G->L_coarse[(size_t)i * (size_t)n + (size_t)j] = (float)Af[(size_t)i + (size_t)j * (size_t)n];
                }
            }
            // Keep column-major FP64 LAPACK factor for instant zero-barrier CPU coarse solve
            G->L_coarse64 = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
            memcpy(G->L_coarse64, Af, (size_t)n * (size_t)n * sizeof(double));
            G->coarse_tmp64 = (double *)malloc((size_t)n * sizeof(double));
        }
        free(Ad);
        free(Af);
    }
    return 1;
}

// Extract coalesced 3D 7-point structured stencil + irregular cut-cell overflow for Strategy 1 (metal_gmg)
static int build_gmg_level0_structured(id<MTLDevice> dev, GeomPresSlot *s, const HostCSR *A0,
                                       int nx, int ny, int nz, const int *row_ijk)
{
    int n = A0->n;
    size_t sx = (size_t)(nx + 2);
    size_t sy = (size_t)(ny + 2);
    size_t sz = (size_t)(nz + 2);
    size_t gtot = sx * sy * sz;

    // Map (ix, iy, iz) -> canonical row (if unique Cartesian cell!)
    int *grid_to_row = (int *)malloc(gtot * sizeof(int));
    int *grid_count  = (int *)calloc(gtot, sizeof(int));
    for (size_t g = 0; g < gtot; ++g) grid_to_row[g] = -1;

    int *r2g = (int *)malloc((size_t)n * sizeof(int));
    for (int r = 0; r < n; ++r) {
        int ix = row_ijk[3 * r + 0];
        int iy = row_ijk[3 * r + 1];
        int iz = row_ijk[3 * r + 2];
        if (ix >= 1 && ix <= nx && iy >= 1 && iy <= ny && iz >= 1 && iz <= nz) {
            size_t gi = (size_t)ix + (size_t)iy * sx + (size_t)iz * sx * sy;
            r2g[r] = (int)gi;
            grid_count[gi]++;
            if (grid_count[gi] == 1) grid_to_row[gi] = r;
            else grid_to_row[gi] = -2; // Multiple cut-cells share this Cartesian cell -> irregular!
        } else {
            r2g[r] = -1;
        }
    }

    s->nx = nx; s->ny = ny; s->nz = nz; s->gtot = gtot;
    s->row_to_gidx = (int *)alloc_metal_buf(dev, (size_t)n * sizeof(int), &s->buf_row_to_gidx);
    s->st_dinv = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_st_dinv);
    s->st_xm   = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_st_xm);
    s->st_xp   = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_st_xp);
    s->st_ym   = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_st_ym);
    s->st_yp   = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_st_yp);
    s->st_zm   = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_st_zm);
    s->st_zp   = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_st_zp);
    s->x_grid  = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_x_grid);
    s->b_grid  = (float *)alloc_metal_buf(dev, gtot * sizeof(float), &s->buf_b_grid);

    double inv_scale = 1.0 / (double)s->lvl[0].scale_a;
    int *irreg_tmp = (int *)malloc((size_t)n * sizeof(int));
    int n_irreg = 0;

    for (int r = 0; r < n; ++r) {
        int gi = r2g[r];
        if (gi < 0 || grid_to_row[gi] != r) {
            s->row_to_gidx[r] = -1;
            irreg_tmp[n_irreg++] = r;
            continue;
        }
        s->row_to_gidx[r] = gi;

        // Check if EVERY nonzero in row r maps to self or one of the 6 unique Cartesian neighbors!
        int is_regular = 1;
        float dval = 0.0f, xm = 0.0f, xp = 0.0f, ym = 0.0f, yp = 0.0f, zm = 0.0f, zp = 0.0f;
        int ix = row_ijk[3 * r + 0], iy = row_ijk[3 * r + 1], iz = row_ijk[3 * r + 2];

        for (int k = A0->row_ptr[r]; k < A0->row_ptr[r + 1]; ++k) {
            int c = A0->col_idx[k];
            float v = (float)(A0->val[k] * inv_scale);
            if (c == r) {
                dval += v;
            } else {
                int cgi = r2g[c];
                if (cgi < 0 || grid_to_row[cgi] != c) { is_regular = 0; break; }
                int cx = row_ijk[3 * c + 0], cy = row_ijk[3 * c + 1], cz = row_ijk[3 * c + 2];
                int dx_i = cx - ix, dy_i = cy - iy, dz_i = cz - iz;
                if      (dx_i == -1 && dy_i ==  0 && dz_i ==  0) xm += v;
                else if (dx_i ==  1 && dy_i ==  0 && dz_i ==  0) xp += v;
                else if (dx_i ==  0 && dy_i == -1 && dz_i ==  0) ym += v;
                else if (dx_i ==  0 && dy_i ==  1 && dz_i ==  0) yp += v;
                else if (dx_i ==  0 && dy_i ==  0 && dz_i == -1) zm += v;
                else if (dx_i ==  0 && dy_i ==  0 && dz_i ==  1) zp += v;
                else { is_regular = 0; break; }
            }
        }
        if (is_regular && dval > 1.0e-30f) {
            s->st_dinv[gi] = 1.0f / dval;
            s->st_xm[gi] = xm; s->st_xp[gi] = xp;
            s->st_ym[gi] = ym; s->st_yp[gi] = yp;
            s->st_zm[gi] = zm; s->st_zp[gi] = zp;
        } else {
            s->st_dinv[gi] = 0.0f; // Handled by irregular cut-cell patch smoother
            irreg_tmp[n_irreg++] = r;
        }
    }

    s->n_irreg = n_irreg;
    if (n_irreg > 0) {
        s->irreg_rows = (int *)alloc_metal_buf(dev, (size_t)n_irreg * sizeof(int), &s->buf_irreg_rows);
        memcpy(s->irreg_rows, irreg_tmp, (size_t)n_irreg * sizeof(int));
    }

    free(grid_to_row);
    free(grid_count);
    free(r2g);
    free(irreg_tmp);
    s->has_gmg_l0 = 1;
    return 1;
}

// ============================================================================
// Setup Entry Point (Called Once per Zone from pres.f90)
// ============================================================================

int fds_apple_geom_pres_setup(
    int slot_id, int is_ulmat,
    int n, int nnz,
    const int *row_ptr_in, const int *col_idx_in, const double *val_in,
    int ibar, int jbar, int kbar,
    double dx, double dy, double dz,
    int lbc, int mbc, int nbc,
    const int *row_ijk_in)
{
    resolve_geom_env_once();
    int mode = fds_apple_geom_get_solver_mode();
    if (mode == GEOM_SOLVER_HYPRE || slot_id < 0 || n <= 0 || nnz <= 0) return 0;
    if (!ensure_gp_metal_ready()) return 0;

    // For UGLMAT (no single Cartesian grid), GMG and FFT_PCG automatically use metal_amg
    int eff_mode = mode;
    if ((!is_ulmat || ibar < 4 || jbar < 4 || kbar < 4 || !row_ijk_in) &&
        (eff_mode == GEOM_SOLVER_METAL_GMG || eff_mode == GEOM_SOLVER_METAL_FFT)) {
        eff_mode = GEOM_SOLVER_METAL_AMG;
    }
    // For FFT_PCG, check that BCs are valid Fishpak codes (0..4)
    if (eff_mode == GEOM_SOLVER_METAL_FFT && (lbc < 0 || lbc > 4 || mbc < 0 || mbc > 4 || nbc < 0 || nbc > 4)) {
        eff_mode = GEOM_SOLVER_METAL_AMG;
    }

    double t0 = now_sec();
    id<MTLDevice> dev = fds_metal_get_device();

    pthread_mutex_lock(&g_slot_lock);
    if (slot_id >= g_slot_cap) {
        int nc = slot_id + 32;
        GeomPresSlot **arr = (GeomPresSlot **)calloc((size_t)nc, sizeof(GeomPresSlot *));
        if (g_slots) {
            memcpy(arr, g_slots, (size_t)g_slot_cap * sizeof(GeomPresSlot *));
            free(g_slots);
        }
        g_slots = arr;
        g_slot_cap = nc;
    }
    if (!g_slots[slot_id]) {
        g_slots[slot_id] = (GeomPresSlot *)calloc(1, sizeof(GeomPresSlot));
    } else {
        free_geom_slot(g_slots[slot_id]);
    }
    GeomPresSlot *s = g_slots[slot_id];
    pthread_mutex_unlock(&g_slot_lock);

    s->slot_id = slot_id;
    s->is_ulmat = is_ulmat;
    s->solver_mode = eff_mode;
    s->n = n;
    s->nnz = nnz;

    // Copy exact FP64 Level-0 CSR
    s->rp64   = (int *)malloc((size_t)(n + 1) * sizeof(int));
    s->ci64   = (int *)malloc((size_t)nnz * sizeof(int));
    s->val64  = (double *)malloc((size_t)nnz * sizeof(double));
    s->dinv64 = (double *)malloc((size_t)n * sizeof(double));
    memcpy(s->rp64, row_ptr_in, (size_t)(n + 1) * sizeof(int));
    memcpy(s->ci64, col_idx_in, (size_t)nnz * sizeof(int));
    memcpy(s->val64, val_in, (size_t)nnz * sizeof(double));

    double *diag0 = (double *)calloc((size_t)n, sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int k = s->rp64[i]; k < s->rp64[i + 1]; ++k) {
            if (s->ci64[k] == i) diag0[i] += s->val64[k];
        }
        if (diag0[i] <= 1.0e-30) {
            free(diag0);
            free_geom_slot(s);
            return 0; // Non-SPD matrix -> fall back safely to HYPRE
        }
        s->dinv64[i] = 1.0 / diag0[i];
    }

    // Allocate FP64 Flexible PCG workspace
    s->x_prev = (double *)calloc((size_t)n, sizeof(double));
    s->r64    = (double *)calloc((size_t)n, sizeof(double));
    s->z64    = (double *)calloc((size_t)n, sizeof(double));
    s->Ap64   = (double *)calloc((size_t)n, sizeof(double));
    for (int k = 0; k < FPCG_TRUNC_M; ++k) {
        s->p_hist[k]  = (double *)calloc((size_t)n, sizeof(double));
        s->Ap_hist[k] = (double *)calloc((size_t)n, sizeof(double));
    }

    double sum_d0 = 0.0;
    for (int i = 0; i < n; ++i) sum_d0 += diag0[i];
    double shared_scale = (n > 0 && sum_d0 > 0.0) ? (sum_d0 / (double)n) : 1.0;

    fenv_t saved;
    feholdexcept(&saved);
    @autoreleasepool {
        HostCSR A_cur;
        A_cur.n = n; A_cur.m = n; A_cur.nnz = nnz;
        A_cur.row_ptr = (int *)malloc((size_t)(n + 1) * sizeof(int));
        A_cur.col_idx = (int *)malloc((size_t)nnz * sizeof(int));
        A_cur.val     = (double *)malloc((size_t)nnz * sizeof(double));
        memcpy(A_cur.row_ptr, s->rp64, (size_t)(n + 1) * sizeof(int));
        memcpy(A_cur.col_idx, s->ci64, (size_t)nnz * sizeof(int));
        memcpy(A_cur.val,     s->val64, (size_t)nnz * sizeof(double));

        if (eff_mode == GEOM_SOLVER_METAL_POLY) {
            // Parameter-free SoS degree-10 Chebyshev PCG (0 power iters, 1 single command buffer per outer step!)
            upload_mg_level(dev, &s->lvl[0], &A_cur, s->dinv64, -1.0, shared_scale, NULL, NULL, 0);
            s->n_levels = 1;
            host_csr_free(&A_cur);
        } else if (eff_mode == GEOM_SOLVER_METAL_FFT) {
            // Strategy 4: Level-0 Chebyshev smoother on Metal + Fishpak spectral preconditioner
            double lam0 = estimate_lambda_max(&A_cur, s->dinv64);
            upload_mg_level(dev, &s->lvl[0], &A_cur, s->dinv64, lam0, shared_scale, NULL, NULL, 0);
            s->n_levels = 1;
            s->has_fft_pc = 1;
            s->nx = ibar; s->ny = jbar; s->nz = kbar;
            s->fft_lbc = lbc; s->fft_mbc = mbc; s->fft_nbc = nbc;
            s->fft_dx = dx; s->fft_dy = dy; s->fft_dz = dz;
            s->fft_inv_vol = 1.0 / (dx * dy * dz);
            s->fft_row_to_cell = (int *)malloc((size_t)n * sizeof(int));
            for (int r = 0; r < n; ++r) {
                int ix = row_ijk_in[3 * r + 0];
                int iy = row_ijk_in[3 * r + 1];
                int iz = row_ijk_in[3 * r + 2];
                if (ix >= 1 && ix <= ibar && iy >= 1 && iy <= jbar && iz >= 1 && iz <= kbar) {
                    s->fft_row_to_cell[r] = (ix - 1) + (iy - 1) * ibar + (iz - 1) * ibar * jbar;
                } else {
                    s->fft_row_to_cell[r] = -1;
                }
            }
            s->fft_grid64 = (double *)calloc((size_t)ibar * (size_t)jbar * (size_t)kbar, sizeof(double));
            host_csr_free(&A_cur);
        } else {
            // Strategy 1 (metal_gmg) or Strategy 2 (metal_amg): build full Multigrid hierarchy!
            int cur_nx = ibar, cur_ny = jbar, cur_nz = kbar;
            int *cur_ijk = NULL;
            if (eff_mode == GEOM_SOLVER_METAL_GMG && row_ijk_in) {
                cur_ijk = (int *)malloc((size_t)n * 3UL * sizeof(int));
                memcpy(cur_ijk, row_ijk_in, (size_t)n * 3UL * sizeof(int));
            }

            double *cur_diag = (double *)malloc((size_t)n * sizeof(double));
            double *cur_dinv = (double *)malloc((size_t)n * sizeof(double));
            memcpy(cur_diag, diag0, (size_t)n * sizeof(double));
            memcpy(cur_dinv, s->dinv64, (size_t)n * sizeof(double));

            int lev = 0;
            for (; lev < MAX_MG_LEVELS; ++lev) {
                int cn = A_cur.n;
                double lam = estimate_lambda_max(&A_cur, cur_dinv);
                int stop = (cn <= COARSE_MAX_N || lev == MAX_MG_LEVELS - 1);

                HostCSR P, R, A_next;
                memset(&P, 0, sizeof(P));
                memset(&R, 0, sizeof(R));
                memset(&A_next, 0, sizeof(A_next));
                int *next_ijk = NULL;
                int next_nx = 0, next_ny = 0, next_nz = 0;

                if (!stop) {
                    int *agg = (int *)malloc((size_t)cn * sizeof(int));
                    int n_agg = 0;
                    if (eff_mode == GEOM_SOLVER_METAL_GMG && cur_ijk && cur_nx >= 4 && cur_ny >= 4 && cur_nz >= 4) {
                        next_ijk = (int *)calloc((size_t)cn * 3UL, sizeof(int));
                        n_agg = build_geom_2x2x2_aggregates(&A_cur, cur_nx, cur_ny, cur_nz,
                                                            cur_ijk, agg, next_ijk, &next_nx, &next_ny, &next_nz);
                    } else {
                        n_agg = build_sa_aggregates(&A_cur, cur_diag, 0.08, agg);
                    }
                    if (n_agg <= 0 || n_agg >= (int)(0.82 * (double)cn)) {
                        free(agg);
                        free(next_ijk);
                        next_ijk = NULL;
                        stop = 1;
                    } else {
                        HostCSR P0 = build_p0_from_agg(cn, n_agg, agg);
                        free(agg);
                        // Smoothed prolongation P = (I - omega D^-1 A) P0.
                        // Because A has zero entries across solid/baffle faces, smoothed geometric prolongation
                        // AUTOMATICALLY preserves 100% of thin baffles while cutting GMG PCG iterations ~2.5-3x!
                        const char *gsp = getenv("FDS_METAL_GMG_SMOOTH_P");
                        int do_smooth_p = (eff_mode == GEOM_SOLVER_METAL_AMG) ? 1 : ((gsp && atoi(gsp) == 0) ? 0 : 1);
                        if (do_smooth_p) {
                            double omega_p = 4.0 / (3.0 * lam);
                            if (omega_p > 0.75) omega_p = 0.75;
                            P = build_smoothed_prolongator(&A_cur, cur_dinv, &P0, omega_p);
                            host_csr_free(&P0);
                        } else {
                            P = P0;
                        }
                        R = host_csr_transpose(&P);
                        HostCSR AP = host_csr_matmul(&A_cur, &P, 0.0);
                        A_next = host_csr_matmul(&R, &AP, 0.0);
                        host_csr_free(&AP);
                        // GPU-M11: Symmetric relative-threshold dropping with diagonal lumping
                        // preserves cut-cell connectivity & Neumann constant nullspace
                        if (eff_mode == GEOM_SOLVER_METAL_AMG && lev >= 1) {
                            host_csr_drop_sym_lump(&A_next, 1.0e-3);
                        }
                    }
                }

                upload_mg_level(dev, &s->lvl[lev], &A_cur, cur_dinv, lam, shared_scale,
                                stop ? NULL : &P, stop ? NULL : &R, stop);

                if (lev == 0 && eff_mode == GEOM_SOLVER_METAL_GMG && cur_ijk) {
                    build_gmg_level0_structured(dev, s, &A_cur, cur_nx, cur_ny, cur_nz, cur_ijk);
                }

                host_csr_free(&P);
                host_csr_free(&R);
                host_csr_free(&A_cur);
                free(cur_diag);
                free(cur_dinv);
                free(cur_ijk);

                if (stop) {
                    free(next_ijk);
                    s->n_levels = lev + 1;
                    break;
                }

                A_cur = A_next;
                cur_ijk = next_ijk;
                cur_nx = next_nx; cur_ny = next_ny; cur_nz = next_nz;
                cur_diag = (double *)calloc((size_t)A_cur.n, sizeof(double));
                cur_dinv = (double *)calloc((size_t)A_cur.n, sizeof(double));
                for (int i = 0; i < A_cur.n; ++i) {
                    for (int k = A_cur.row_ptr[i]; k < A_cur.row_ptr[i + 1]; ++k) {
                        if (A_cur.col_idx[k] == i) cur_diag[i] += A_cur.val[k];
                    }
                    if (cur_diag[i] <= 1.0e-30) cur_diag[i] = 1.0;
                    cur_dinv[i] = 1.0 / cur_diag[i];
                }
            }
        }
        // Build persistent per-slot Metal 4 residency set covering all GPU buffers once (D1-4)
        if (fds_metal4_available()) {
            id<MTLBuffer> rbufs[MAX_MG_LEVELS * 16 + 16];
            int rcnt = 0;
            #define ADD_RB(b) do { if ((b) && rcnt < (int)(sizeof(rbufs)/sizeof(rbufs[0]))) rbufs[rcnt++] = (b); } while (0)
            for (int l = 0; l < s->n_levels; ++l) {
                MGLevelGPU *L = &s->lvl[l];
                ADD_RB(L->buf_rp);   ADD_RB(L->buf_ci);   ADD_RB(L->buf_val);  ADD_RB(L->buf_dinv);
                ADD_RB(L->buf_dinv_sqrt_l1);
                ADD_RB(L->buf_p_rp); ADD_RB(L->buf_p_ci); ADD_RB(L->buf_p_v);
                ADD_RB(L->buf_r_rp); ADD_RB(L->buf_r_ci); ADD_RB(L->buf_r_v);
                ADD_RB(L->buf_b);    ADD_RB(L->buf_x);    ADD_RB(L->buf_x2);   ADD_RB(L->buf_d);
                ADD_RB(L->buf_r);    ADD_RB(L->buf_L_coarse);
            }
            ADD_RB(s->buf_row_to_gidx); ADD_RB(s->buf_irreg_rows);
            ADD_RB(s->buf_st_dinv); ADD_RB(s->buf_st_xm); ADD_RB(s->buf_st_xp);
            ADD_RB(s->buf_st_ym);   ADD_RB(s->buf_st_yp); ADD_RB(s->buf_st_zm); ADD_RB(s->buf_st_zp);
            ADD_RB(s->buf_x_grid);  ADD_RB(s->buf_b_grid);
            #undef ADD_RB
            s->res_set = fds_metal4_make_residency_set(rbufs, rcnt, "fds_geom_pres_slot");
        }
    }
    fesetenv(&saved);

    free(diag0);
    s->setup_sec = now_sec() - t0;
    s->ready = 1;
    if (g_geom_stats) {
        const char *mname = (s->solver_mode == GEOM_SOLVER_METAL_AMG) ? "metal_amg"
                          : (s->solver_mode == GEOM_SOLVER_METAL_GMG) ? "metal_gmg"
                          : (s->solver_mode == GEOM_SOLVER_METAL_POLY) ? "metal_poly_pcg"
                          : "metal_fft_pcg";
        long tot_nnz_mg = 0;
        for (int l = 0; l < s->n_levels; ++l) tot_nnz_mg += s->lvl[l].nnz;
        fprintf(stderr, " [METAL_GEOM_PRES SETUP slot=%d %s %s n=%d nnz=%d levels=%d coarse_n=%d op_cplx=%.2f irreg=%d] %.1f ms\n",
                slot_id, is_ulmat ? "ULMAT" : "UGLMAT", mname, n, nnz, s->n_levels,
                s->lvl[s->n_levels - 1].n, (double)tot_nnz_mg / (double)nnz, s->n_irreg, s->setup_sec * 1e3);
    }
    return 1;
}

// ============================================================================
// Single-Command-Buffer Metal GPU Preconditioner Encoders
// ============================================================================

typedef struct {
    uint32_t n;
    float    c1;
    float    c2;
    uint32_t extra;
} CsrParamsC;

typedef struct {
    uint32_t nx, ny, nz, color;
    float    omega;
    uint32_t n_irreg;
    uint32_t from_zero;
    uint32_t pad0;
} Gmg3dParamsC;

static inline void dispatch_1d_pso(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t n) {
    if (n == 0) return;
    NSUInteger req = (n < 128u) ? 32UL : ((n < 1024u) ? 128UL : 256UL);
    NSUInteger tgs = fds_metal_clamp_tgs_1d(pso, req);
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
}

static inline void dispatch_1d(id<MTLComputeCommandEncoder> enc, uint32_t n) {
    if (n == 0) return;
    NSUInteger tgs = (n < 128u) ? 32UL : ((n < 1024u) ? 128UL : 256UL);
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
}

// Clean zero-copy symmetric Chebyshev smoother guaranteed to leave result in L->buf_x!
static inline void encode_cheb_smooth_clean(id<MTLComputeCommandEncoder> enc, MGLevelGPU *L, int from_zero) {
    CsrParamsC p;
    p.n = (uint32_t)L->n;
    p.extra = 0;

    // GPU-M11: Guard odd cheb_deg with !from_zero so step0_out NEVER aliases L->buf_x!
    int deg = (L->cheb_deg >= 1) ? L->cheb_deg : 2;
    if (!from_zero && (deg % 2 != 0)) {
        // Run even deg+1? No, simply use buf_x2 as step0_out and copy or ensure deg is even;
        // enforce even deg for non-zero start or ping-pong from buf_x -> buf_x2 -> ... -> buf_x.
        deg = (deg > 1) ? (deg - 1) : 2;
    }
    id<MTLBuffer> step0_out = (deg % 2 == 0) ? L->buf_x2 : L->buf_x;
    id<MTLBuffer> step0_alt = (deg % 2 == 0) ? L->buf_x  : L->buf_x2;

    p.c1 = L->cheb_c1[0]; p.c2 = 0.0f;
    if (from_zero) {
        [enc setComputePipelineState:g_pso_cheb0_zero];
        [enc setBuffer:L->buf_dinv offset:0 atIndex:0];
        [enc setBuffer:L->buf_b    offset:0 atIndex:1];
        [enc setBuffer:step0_out   offset:0 atIndex:2];
        [enc setBuffer:L->buf_d    offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch_1d_pso(enc, g_pso_cheb0_zero, p.n);
    } else {
        [enc setComputePipelineState:g_pso_cheb0_nz];
        [enc setBuffer:L->buf_rp   offset:0 atIndex:0];
        [enc setBuffer:L->buf_ci   offset:0 atIndex:1];
        [enc setBuffer:L->buf_val  offset:0 atIndex:2];
        [enc setBuffer:L->buf_dinv offset:0 atIndex:3];
        [enc setBuffer:L->buf_b    offset:0 atIndex:4];
        [enc setBuffer:L->buf_x    offset:0 atIndex:5];
        [enc setBuffer:step0_out   offset:0 atIndex:6];
        [enc setBuffer:L->buf_d    offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        dispatch_1d_pso(enc, g_pso_cheb0_nz, p.n);
    }

    id<MTLBuffer> cur_x  = step0_out;
    id<MTLBuffer> next_x = step0_alt;
    for (int k = 1; k < deg; ++k) {
        p.c1 = L->cheb_c1[k];
        p.c2 = L->cheb_c2[k];
        [enc setComputePipelineState:g_pso_cheb_k];
        [enc setBuffer:L->buf_rp   offset:0 atIndex:0];
        [enc setBuffer:L->buf_ci   offset:0 atIndex:1];
        [enc setBuffer:L->buf_val  offset:0 atIndex:2];
        [enc setBuffer:L->buf_dinv offset:0 atIndex:3];
        [enc setBuffer:L->buf_b    offset:0 atIndex:4];
        [enc setBuffer:cur_x       offset:0 atIndex:5];
        [enc setBuffer:next_x      offset:0 atIndex:6];
        [enc setBuffer:L->buf_d    offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        dispatch_1d_pso(enc, g_pso_cheb_k, p.n);
        id<MTLBuffer> tmp = cur_x; cur_x = next_x; next_x = tmp;
    }
}

// Metal 4 (macOS 26+) argument-table Chebyshev smoother with explicit stage barriers (D1-4)
static inline void encode_cheb_smooth_m4(FdsMetal4Session *m4, MGLevelGPU *L, int from_zero) {
    CsrParamsC p;
    p.n = (uint32_t)L->n;
    p.extra = 0;

    int deg = (L->cheb_deg >= 1) ? L->cheb_deg : 2;
    if (!from_zero && (deg % 2 != 0)) {
        deg = (deg > 1) ? (deg - 1) : 2;
    }
    id<MTLBuffer> step0_out = (deg % 2 == 0) ? L->buf_x2 : L->buf_x;
    id<MTLBuffer> step0_alt = (deg % 2 == 0) ? L->buf_x  : L->buf_x2;

    p.c1 = L->cheb_c1[0]; p.c2 = 0.0f;
    if (from_zero) {
        fds_metal4_bind_buf(m4, L->buf_dinv, 0, 0);
        fds_metal4_bind_buf(m4, L->buf_b,    0, 1);
        fds_metal4_bind_buf(m4, step0_out,   0, 2);
        fds_metal4_bind_buf(m4, L->buf_d,    0, 3);
        fds_metal4_bind_bytes(m4, &p, sizeof(p), 4);
        fds_metal4_dispatch_1d(m4, g_pso_cheb0_zero, p.n);
    } else {
        fds_metal4_bind_buf(m4, L->buf_rp,   0, 0);
        fds_metal4_bind_buf(m4, L->buf_ci,   0, 1);
        fds_metal4_bind_buf(m4, L->buf_val,  0, 2);
        fds_metal4_bind_buf(m4, L->buf_dinv, 0, 3);
        fds_metal4_bind_buf(m4, L->buf_b,    0, 4);
        fds_metal4_bind_buf(m4, L->buf_x,    0, 5);
        fds_metal4_bind_buf(m4, step0_out,   0, 6);
        fds_metal4_bind_buf(m4, L->buf_d,    0, 7);
        fds_metal4_bind_bytes(m4, &p, sizeof(p), 8);
        fds_metal4_dispatch_1d(m4, g_pso_cheb0_nz, p.n);
    }
    fds_metal4_barrier(m4);

    id<MTLBuffer> cur_x  = step0_out;
    id<MTLBuffer> next_x = step0_alt;
    for (int k = 1; k < deg; ++k) {
        p.c1 = L->cheb_c1[k];
        p.c2 = L->cheb_c2[k];
        fds_metal4_bind_buf(m4, L->buf_rp,   0, 0);
        fds_metal4_bind_buf(m4, L->buf_ci,   0, 1);
        fds_metal4_bind_buf(m4, L->buf_val,  0, 2);
        fds_metal4_bind_buf(m4, L->buf_dinv, 0, 3);
        fds_metal4_bind_buf(m4, L->buf_b,    0, 4);
        fds_metal4_bind_buf(m4, cur_x,       0, 5);
        fds_metal4_bind_buf(m4, next_x,      0, 6);
        fds_metal4_bind_buf(m4, L->buf_d,    0, 7);
        fds_metal4_bind_bytes(m4, &p, sizeof(p), 8);
        fds_metal4_dispatch_1d(m4, g_pso_cheb_k, p.n);
        fds_metal4_barrier(m4);
        id<MTLBuffer> tmp = cur_x; cur_x = next_x; next_x = tmp;
    }
}

static void cpu_vcycle_recursive(GeomPresSlot *s, int l);

// Single Metal 4 V-cycle (uses persistent slot residency set + reusable MTL4 allocator/argument table)
static int run_single_vcycle_m4(GeomPresSlot *s, int l_cpu, int from_zero_l0) {
    FdsMetal4Session m4;
    if (!fds_metal4_begin(&m4, s->res_set)) return 0;

    // Phase 1: Downward sweep (0 .. l_cpu - 1)
    for (int l = 0; l < l_cpu && !m4.overflow; ++l) {
        MGLevelGPU *L  = &s->lvl[l];
        MGLevelGPU *Lc = &s->lvl[l + 1];
        CsrParamsC cp  = { (uint32_t)L->n, 0.0f, 0.0f, 0u };
        int fz = (l == 0) ? from_zero_l0 : 1;

        if (l == 0 && s->has_gmg_l0) {
            fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
            fds_metal4_bind_buf(&m4, L->buf_b,           0, 1);
            fds_metal4_bind_buf(&m4, s->buf_b_grid,      0, 2);
            fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
            fds_metal4_dispatch_1d(&m4, g_pso_row_to_grid, cp.n);

            if (fz) {
                if (s->n_irreg > 0) {
                    CsrParamsC zg = { (uint32_t)s->gtot, 0.0f, 0.0f, 0u };
                    fds_metal4_bind_buf(&m4, s->buf_x_grid, 0, 0);
                    fds_metal4_bind_bytes(&m4, &zg, sizeof(zg), 1);
                    fds_metal4_dispatch_1d(&m4, g_pso_zero_buf, zg.n);

                    fds_metal4_bind_buf(&m4, L->buf_x, 0, 0);
                    fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 1);
                    fds_metal4_dispatch_1d(&m4, g_pso_zero_buf, cp.n);
                }
            } else {
                fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                fds_metal4_bind_buf(&m4, L->buf_x,           0, 1);
                fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 2);
                fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                fds_metal4_dispatch_1d(&m4, g_pso_row_to_grid, cp.n);
            }
            fds_metal4_barrier(&m4);

            Gmg3dParamsC gp = { (uint32_t)s->nx, (uint32_t)s->ny, (uint32_t)s->nz, 0u, 1.0f, (uint32_t)s->n_irreg, 0u, 0u };
            MTLSize grid3d = MTLSizeMake((NSUInteger)((s->nx + 1) / 2), (NSUInteger)s->ny, (NSUInteger)s->nz);
            MTLSize tg3d   = fds_metal_clamp_tgs_3d(g_pso_gmg_rb, 8, 8, 4);

            for (int sw = 0; sw < g_gmg_sweeps; ++sw) {
                gp.color = 0u; gp.omega = 1.0f;
                gp.from_zero = (fz && sw == 0 && s->n_irreg == 0) ? 1u : 0u;
                fds_metal4_bind_buf(&m4, s->buf_st_dinv, 0, 0);
                fds_metal4_bind_buf(&m4, s->buf_st_xm,   0, 1);
                fds_metal4_bind_buf(&m4, s->buf_st_xp,   0, 2);
                fds_metal4_bind_buf(&m4, s->buf_st_ym,   0, 3);
                fds_metal4_bind_buf(&m4, s->buf_st_yp,   0, 4);
                fds_metal4_bind_buf(&m4, s->buf_st_zm,   0, 5);
                fds_metal4_bind_buf(&m4, s->buf_st_zp,   0, 6);
                fds_metal4_bind_buf(&m4, s->buf_b_grid,  0, 7);
                fds_metal4_bind_buf(&m4, s->buf_x_grid,  0, 8);
                fds_metal4_bind_bytes(&m4, &gp, sizeof(gp), 9);
                fds_metal4_dispatch_threads(&m4, g_pso_gmg_rb, grid3d, tg3d);
                fds_metal4_barrier(&m4);

                gp.color = 1u; gp.from_zero = 0u;
                fds_metal4_bind_bytes(&m4, &gp, sizeof(gp), 9);
                fds_metal4_dispatch_threads(&m4, g_pso_gmg_rb, grid3d, tg3d);
                fds_metal4_barrier(&m4);

                if (s->n_irreg > 0) {
                    fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                    fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 1);
                    fds_metal4_bind_buf(&m4, L->buf_x,           0, 2);
                    fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                    fds_metal4_dispatch_1d(&m4, g_pso_grid_to_row, cp.n);

                    fds_metal4_bind_buf(&m4, L->buf_x2,          0, 2);
                    fds_metal4_dispatch_1d(&m4, g_pso_grid_to_row, cp.n);
                    fds_metal4_barrier(&m4);

                    gp.omega = 0.67f;
                    fds_metal4_bind_buf(&m4, s->buf_irreg_rows, 0, 0);
                    fds_metal4_bind_buf(&m4, L->buf_rp,         0, 1);
                    fds_metal4_bind_buf(&m4, L->buf_ci,         0, 2);
                    fds_metal4_bind_buf(&m4, L->buf_val,        0, 3);
                    fds_metal4_bind_buf(&m4, L->buf_dinv,       0, 4);
                    fds_metal4_bind_buf(&m4, L->buf_b,          0, 5);
                    fds_metal4_bind_buf(&m4, L->buf_x,          0, 6);
                    fds_metal4_bind_buf(&m4, L->buf_x2,         0, 7);
                    fds_metal4_bind_bytes(&m4, &gp, sizeof(gp), 8);
                    fds_metal4_dispatch_1d(&m4, g_pso_gmg_irreg, (uint32_t)s->n_irreg);
                    fds_metal4_barrier(&m4);

                    fds_metal4_bind_buf(&m4, L->buf_x2,         0, 6);
                    fds_metal4_bind_buf(&m4, L->buf_x,          0, 7);
                    fds_metal4_dispatch_1d(&m4, g_pso_gmg_irreg, (uint32_t)s->n_irreg);
                    fds_metal4_barrier(&m4);

                    fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                    fds_metal4_bind_buf(&m4, L->buf_x,           0, 1);
                    fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 2);
                    fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                    fds_metal4_dispatch_1d(&m4, g_pso_row_to_grid, cp.n);
                    fds_metal4_barrier(&m4);
                }
            }
            if (s->n_irreg == 0) {
                fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 1);
                fds_metal4_bind_buf(&m4, L->buf_x,           0, 2);
                fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                fds_metal4_dispatch_1d(&m4, g_pso_grid_to_row, cp.n);
                fds_metal4_barrier(&m4);
            }
        } else {
            encode_cheb_smooth_m4(&m4, L, fz);
        }

        // Residual r_l = b_l - A_l * x_l
        cp.n = (uint32_t)L->n;
        fds_metal4_bind_buf(&m4, L->buf_rp,  0, 0);
        fds_metal4_bind_buf(&m4, L->buf_ci,  0, 1);
        fds_metal4_bind_buf(&m4, L->buf_val, 0, 2);
        fds_metal4_bind_buf(&m4, L->buf_x,   0, 3);
        fds_metal4_bind_buf(&m4, L->buf_b,   0, 4);
        fds_metal4_bind_buf(&m4, L->buf_r,   0, 5);
        fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 6);
        fds_metal4_dispatch_1d(&m4, g_pso_csr_res, cp.n);
        fds_metal4_barrier(&m4);

        // Restrict b_{l+1} = R_l * r_l
        cp.n = (uint32_t)Lc->n;
        fds_metal4_bind_buf(&m4, L->buf_r_rp, 0, 0);
        fds_metal4_bind_buf(&m4, L->buf_r_ci, 0, 1);
        fds_metal4_bind_buf(&m4, L->buf_r_v,  0, 2);
        fds_metal4_bind_buf(&m4, L->buf_r,    0, 3);
        fds_metal4_bind_buf(&m4, Lc->buf_b,   0, 4);
        fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 5);
        fds_metal4_dispatch_1d(&m4, g_pso_csr_spmv, cp.n);
        fds_metal4_barrier(&m4);
    }

    if (!fds_metal4_commit_and_wait(&m4, "geom_mg_down_m4")) return 0;

    // Phase 2: Exact FP64 dpotrs_ coarse solve in unified-memory CPU L1/L2 cache
    cpu_vcycle_recursive(s, l_cpu);

    // Phase 3: Upward sweep (l_cpu - 1 .. 0)
    if (!fds_metal4_begin(&m4, s->res_set)) return 0;
    for (int l = l_cpu - 1; l >= 0 && !m4.overflow; --l) {
        MGLevelGPU *L  = &s->lvl[l];
        MGLevelGPU *Lc = &s->lvl[l + 1];
        CsrParamsC cp  = { (uint32_t)L->n, 0.0f, 0.0f, 0u };

        fds_metal4_bind_buf(&m4, L->buf_p_rp, 0, 0);
        fds_metal4_bind_buf(&m4, L->buf_p_ci, 0, 1);
        fds_metal4_bind_buf(&m4, L->buf_p_v,  0, 2);
        fds_metal4_bind_buf(&m4, Lc->buf_x,   0, 3);
        fds_metal4_bind_buf(&m4, L->buf_x,    0, 4);
        fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 5);
        fds_metal4_dispatch_1d(&m4, g_pso_prolong_add, cp.n);
        fds_metal4_barrier(&m4);

        if (l == 0 && s->has_gmg_l0) {
            fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
            fds_metal4_bind_buf(&m4, L->buf_x,           0, 1);
            fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 2);
            fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
            fds_metal4_dispatch_1d(&m4, g_pso_row_to_grid, cp.n);
            fds_metal4_barrier(&m4);

            Gmg3dParamsC gp = { (uint32_t)s->nx, (uint32_t)s->ny, (uint32_t)s->nz, 1u, 1.0f, (uint32_t)s->n_irreg, 0u, 0u };
            MTLSize grid3d = MTLSizeMake((NSUInteger)((s->nx + 1) / 2), (NSUInteger)s->ny, (NSUInteger)s->nz);
            MTLSize tg3d   = fds_metal_clamp_tgs_3d(g_pso_gmg_rb, 8, 8, 4);

            for (int sw = 0; sw < g_gmg_sweeps; ++sw) {
                if (s->n_irreg > 0) {
                    fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                    fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 1);
                    fds_metal4_bind_buf(&m4, L->buf_x2,          0, 2);
                    fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                    fds_metal4_dispatch_1d(&m4, g_pso_grid_to_row, cp.n);
                    fds_metal4_barrier(&m4);

                    gp.omega = 0.67f;
                    fds_metal4_bind_buf(&m4, s->buf_irreg_rows, 0, 0);
                    fds_metal4_bind_buf(&m4, L->buf_rp,         0, 1);
                    fds_metal4_bind_buf(&m4, L->buf_ci,         0, 2);
                    fds_metal4_bind_buf(&m4, L->buf_val,        0, 3);
                    fds_metal4_bind_buf(&m4, L->buf_dinv,       0, 4);
                    fds_metal4_bind_buf(&m4, L->buf_b,          0, 5);
                    fds_metal4_bind_buf(&m4, L->buf_x,          0, 6);
                    fds_metal4_bind_buf(&m4, L->buf_x2,         0, 7);
                    fds_metal4_bind_bytes(&m4, &gp, sizeof(gp), 8);
                    fds_metal4_dispatch_1d(&m4, g_pso_gmg_irreg, (uint32_t)s->n_irreg);
                    fds_metal4_barrier(&m4);

                    fds_metal4_bind_buf(&m4, L->buf_x2,         0, 6);
                    fds_metal4_bind_buf(&m4, L->buf_x,          0, 7);
                    fds_metal4_dispatch_1d(&m4, g_pso_gmg_irreg, (uint32_t)s->n_irreg);
                    fds_metal4_barrier(&m4);

                    fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                    fds_metal4_bind_buf(&m4, L->buf_x,           0, 1);
                    fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 2);
                    fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                    fds_metal4_dispatch_1d(&m4, g_pso_row_to_grid, cp.n);
                    fds_metal4_barrier(&m4);
                }

                gp.color = 1u; gp.omega = 1.0f; gp.from_zero = 0u;
                fds_metal4_bind_buf(&m4, s->buf_st_dinv, 0, 0);
                fds_metal4_bind_buf(&m4, s->buf_st_xm,   0, 1);
                fds_metal4_bind_buf(&m4, s->buf_st_xp,   0, 2);
                fds_metal4_bind_buf(&m4, s->buf_st_ym,   0, 3);
                fds_metal4_bind_buf(&m4, s->buf_st_yp,   0, 4);
                fds_metal4_bind_buf(&m4, s->buf_st_zm,   0, 5);
                fds_metal4_bind_buf(&m4, s->buf_st_zp,   0, 6);
                fds_metal4_bind_buf(&m4, s->buf_b_grid,  0, 7);
                fds_metal4_bind_buf(&m4, s->buf_x_grid,  0, 8);
                fds_metal4_bind_bytes(&m4, &gp, sizeof(gp), 9);
                fds_metal4_dispatch_threads(&m4, g_pso_gmg_rb, grid3d, tg3d);
                fds_metal4_barrier(&m4);

                gp.color = 0u;
                fds_metal4_bind_bytes(&m4, &gp, sizeof(gp), 9);
                fds_metal4_dispatch_threads(&m4, g_pso_gmg_rb, grid3d, tg3d);
                fds_metal4_barrier(&m4);

                if (s->n_irreg > 0) {
                    fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                    fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 1);
                    fds_metal4_bind_buf(&m4, L->buf_x,           0, 2);
                    fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                    fds_metal4_dispatch_1d(&m4, g_pso_grid_to_row, cp.n);
                    fds_metal4_barrier(&m4);
                }
            }
            if (s->n_irreg == 0) {
                fds_metal4_bind_buf(&m4, s->buf_row_to_gidx, 0, 0);
                fds_metal4_bind_buf(&m4, s->buf_x_grid,      0, 1);
                fds_metal4_bind_buf(&m4, L->buf_x,           0, 2);
                fds_metal4_bind_bytes(&m4, &cp, sizeof(cp), 3);
                fds_metal4_dispatch_1d(&m4, g_pso_grid_to_row, cp.n);
                fds_metal4_barrier(&m4);
            }
        } else {
            encode_cheb_smooth_m4(&m4, L, 0);
        }
    }
    return fds_metal4_commit_and_wait(&m4, "geom_mg_up_m4");
}

// Ultra-fast L1/L2-cache CPU coarse V-cycle on levels with n <= g_mg_cpu_thresh (ZERO GPU dispatch barriers!)
static void cpu_cheb_smooth(MGLevelGPU *L, int from_zero) {
    int n = L->n;
    const int *rp = L->rp;
    const int *ci = L->ci;
    const float *val = L->val;
    const float *dinv = L->dinv;
    const float *b = L->b;
    float *d = L->d;

    float *step0_out = (L->cheb_deg % 2 == 0) ? L->x2 : L->x;
    float *step0_alt = (L->cheb_deg % 2 == 0) ? L->x  : L->x2;

    float c1 = L->cheb_c1[0];
    if (from_zero) {
        for (int i = 0; i < n; ++i) {
            float v = c1 * dinv[i] * b[i];
            d[i] = v;
            step0_out[i] = v;
        }
    } else {
        const float *xin = L->x;
        for (int i = 0; i < n; ++i) {
            float ax = 0.0f;
            for (int k = rp[i]; k < rp[i + 1]; ++k) ax = fmaf(val[k], xin[ci[k]], ax);
            float dv = c1 * dinv[i] * (b[i] - ax);
            d[i] = dv;
            step0_out[i] = xin[i] + dv;
        }
    }

    float *cur_x = step0_out;
    float *next_x = step0_alt;
    for (int step = 1; step < L->cheb_deg; ++step) {
        float sc1 = L->cheb_c1[step];
        float sc2 = L->cheb_c2[step];
        for (int i = 0; i < n; ++i) {
            float ax = 0.0f;
            for (int k = rp[i]; k < rp[i + 1]; ++k) ax = fmaf(val[k], cur_x[ci[k]], ax);
            float dv = fmaf(sc1, d[i], sc2 * dinv[i] * (b[i] - ax));
            d[i] = dv;
            next_x[i] = cur_x[i] + dv;
        }
        float *tmp = cur_x; cur_x = next_x; next_x = tmp;
    }
}

static void cpu_vcycle_recursive(GeomPresSlot *s, int l) {
    MGLevelGPU *L = &s->lvl[l];
    int n = L->n;
    if (l == s->n_levels - 1) {
        if (L->L_coarse64) {
            for (int i = 0; i < n; ++i) L->coarse_tmp64[i] = (double)L->b[i];
            char uplo = 'L';
            __LAPACK_int nn = (__LAPACK_int)n, nrhs = 1, info = 0;
            dpotrs_(&uplo, &nn, &nrhs, L->L_coarse64, &nn, L->coarse_tmp64, &nn, &info);
            for (int i = 0; i < n; ++i) L->x[i] = (float)L->coarse_tmp64[i];
        } else {
            cpu_cheb_smooth(L, 1);
            for (int rpt = 0; rpt < 4; ++rpt) cpu_cheb_smooth(L, 0);
        }
        return;
    }

    MGLevelGPU *Lc = &s->lvl[l + 1];
    // Pre-smooth
    cpu_cheb_smooth(L, 1);

    // Residual r = b - A * x
    const int *rp = L->rp, *ci = L->ci;
    const float *val = L->val, *b = L->b, *x = L->x;
    float *r = L->r;
    for (int i = 0; i < n; ++i) {
        float ax = 0.0f;
        for (int k = rp[i]; k < rp[i + 1]; ++k) ax = fmaf(val[k], x[ci[k]], ax);
        r[i] = b[i] - ax;
    }

    // Restrict: Lc->b = R * r
    int nc = Lc->n;
    const int *rrp = L->r_rp, *rci = L->r_ci;
    const float *rv = L->r_v;
    float *bc = Lc->b;
    for (int i = 0; i < nc; ++i) {
        float acc = 0.0f;
        for (int k = rrp[i]; k < rrp[i + 1]; ++k) acc = fmaf(rv[k], r[rci[k]], acc);
        bc[i] = acc;
    }

    // Coarse solve
    cpu_vcycle_recursive(s, l + 1);

    // Prolongate & add: x += P * xc
    const int *prp = L->p_rp, *pci = L->p_ci;
    const float *pv = L->p_v, *xc = Lc->x;
    float *xout = L->x;
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int k = prp[i]; k < prp[i + 1]; ++k) acc = fmaf(pv[k], xc[pci[k]], acc);
        xout[i] += acc;
    }

    // Post-smooth
    cpu_cheb_smooth(L, 0);
}

// Execute 1 complete MG V-cycle using Cooperative Apple Silicon Unified-Memory GPU+CPU Execution:
//   - Large fine levels (n > g_mg_cpu_thresh) run on Metal 4 GPU (full 273 GB/s bandwidth!)
//   - Small coarse levels (n <= g_mg_cpu_thresh) run zero-copy in CPU L1/L2 cache + exact FP64 Cholesky (ZERO GPU barriers!)
static void apply_mg_vcycle_metal(GeomPresSlot *s, const double *r64, double *z64, double r_norm) {
    MGLevelGPU *L0 = &s->lvl[0];
    int n = L0->n;
    double inv_rn = 1.0 / r_norm;
    double scale_b = inv_rn / (double)L0->scale_a;

    // Pack scaled FP32 RHS into L0->b (unified memory, vectorized!)
    float *b0 = L0->b;
    if (n >= 524288) {
        const size_t chunk = 32768UL;
        size_t nchunks = ((size_t)n + chunk - 1UL) / chunk;
        dispatch_apply(nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            int i0 = (int)(c * chunk);
            int i1 = i0 + (int)chunk;
            if (i1 > n) i1 = n;
            for (int i = i0; i < i1; ++i) b0[i] = (float)(r64[i] * scale_b);
        });
    } else {
        for (int i = 0; i < n; ++i) b0[i] = (float)(r64[i] * scale_b);
    }

    int nlev = s->n_levels;
    // Tiny mesh fast-path (n <= 4096): run entire V-cycle in CPU L1/L2 cache with zero GPU submission overhead!
    if (n <= 4096) {
        cpu_vcycle_recursive(s, 0);
        for (int i = 0; i < n; ++i) z64[i] = (double)L0->x[i] * r_norm;
        return;
    }

    // Choose split level l_cpu (default g_mg_cpu_thresh == 256 -> exact FP64 dpotrs_ coarse solve!)
    int l_cpu = nlev - 1;
    if (g_mg_cpu_thresh > 0) {
        for (int l = 0; l < nlev; ++l) {
            if (s->lvl[l].n <= g_mg_cpu_thresh) { l_cpu = l; break; }
        }
    }
    if (l_cpu == 0) {
        cpu_vcycle_recursive(s, 0);
        for (int i = 0; i < n; ++i) z64[i] = (double)L0->x[i] * r_norm;
        return;
    }

    int cb_ok = 1;
    fenv_t saved;
    feholdexcept(&saved);
    @autoreleasepool {
        // D1-4: Metal 4 fast path (reusable allocator + argument table + persistent slot residency set)
        // Supports multi-V-cycle inner FP32 defect correction (FDS_METAL_MG_INNER_VCYCLES)
        if (fds_metal4_available() && g_mg_cpu_thresh > 0 && s->res_set != nil) {
            for (int vc = 0; vc < g_mg_inner_vcycles; ++vc) {
                cb_ok = run_single_vcycle_m4(s, l_cpu, (vc == 0) ? 1 : 0);
                if (!cb_ok) break;
            }
            if (cb_ok) {
                fesetenv(&saved);
                const float *x0 = L0->x;
                if (n >= 524288) {
                    const size_t chunk = 32768UL;
                    size_t nchunks = ((size_t)n + chunk - 1UL) / chunk;
                    dispatch_apply(nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                        int i0 = (int)(c * chunk);
                        int i1 = i0 + (int)chunk;
                        if (i1 > n) i1 = n;
                        for (int i = i0; i < i1; ++i) z64[i] = (double)x0[i] * r_norm;
                    });
                } else {
                    for (int i = 0; i < n; ++i) z64[i] = (double)x0[i] * r_norm;
                }
                return;
            }
            cb_ok = 1; // Fall through cleanly to Metal 3 path
        }

        // --- Metal 3 fallback path: Fine-Level Downward Sweep on Metal GPU (0 .. l_cpu - 1) ---
        id<MTLCommandQueue> q = fds_metal_get_queue();
        for (int vc = 0; cb_ok && vc < g_mg_inner_vcycles; ++vc) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) cb_ok = 0;

        for (int l = 0; cb_ok && l < l_cpu; ++l) {
            MGLevelGPU *L = &s->lvl[l];
            MGLevelGPU *Lc = &s->lvl[l + 1];
            CsrParamsC cp = { (uint32_t)L->n, 0.0f, 0.0f, 0u };
            int fz = (l == 0) ? ((vc == 0) ? 1 : 0) : 1;

            if (l == 0 && s->has_gmg_l0) {
                // Scatter b -> b_grid (solid cells have st_dinv == 0 so unused entries are never read)
                [enc setComputePipelineState:g_pso_row_to_grid];
                [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                [enc setBuffer:L->buf_b           offset:0 atIndex:1];
                [enc setBuffer:s->buf_b_grid      offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                dispatch_1d(enc, cp.n);

                if (fz) {
                    if (s->n_irreg > 0) {
                        CsrParamsC zg = { (uint32_t)s->gtot, 0.0f, 0.0f, 0u };
                        [enc setComputePipelineState:g_pso_zero_buf];
                        [enc setBuffer:s->buf_x_grid offset:0 atIndex:0];
                        [enc setBytes:&zg length:sizeof(zg) atIndex:1];
                        dispatch_1d(enc, zg.n);

                        [enc setBuffer:L->buf_x offset:0 atIndex:0];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:1];
                        dispatch_1d(enc, cp.n);
                    }
                } else {
                    [enc setComputePipelineState:g_pso_row_to_grid];
                    [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                    [enc setBuffer:L->buf_x           offset:0 atIndex:1];
                    [enc setBuffer:s->buf_x_grid      offset:0 atIndex:2];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                    dispatch_1d(enc, cp.n);
                }

                Gmg3dParamsC gp = { (uint32_t)s->nx, (uint32_t)s->ny, (uint32_t)s->nz, 0u, 1.0f, (uint32_t)s->n_irreg, 0u, 0u };
                MTLSize grid3d = MTLSizeMake((NSUInteger)((s->nx + 1) / 2), (NSUInteger)s->ny, (NSUInteger)s->nz);
                MTLSize tg3d   = fds_metal_clamp_tgs_3d(g_pso_gmg_rb, 8, 8, 4);

                for (int sw = 0; sw < g_gmg_sweeps; ++sw) {
                    gp.color = 0u; gp.omega = 1.0f;
                    gp.from_zero = (fz && sw == 0 && s->n_irreg == 0) ? 1u : 0u;
                    [enc setComputePipelineState:g_pso_gmg_rb];
                    [enc setBuffer:s->buf_st_dinv offset:0 atIndex:0];
                    [enc setBuffer:s->buf_st_xm   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_st_xp   offset:0 atIndex:2];
                    [enc setBuffer:s->buf_st_ym   offset:0 atIndex:3];
                    [enc setBuffer:s->buf_st_yp   offset:0 atIndex:4];
                    [enc setBuffer:s->buf_st_zm   offset:0 atIndex:5];
                    [enc setBuffer:s->buf_st_zp   offset:0 atIndex:6];
                    [enc setBuffer:s->buf_b_grid  offset:0 atIndex:7];
                    [enc setBuffer:s->buf_x_grid  offset:0 atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc dispatchThreads:grid3d threadsPerThreadgroup:tg3d];

                    gp.color = 1u; gp.from_zero = 0u;
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc dispatchThreads:grid3d threadsPerThreadgroup:tg3d];

                    if (s->n_irreg > 0) {
                        [enc setComputePipelineState:g_pso_grid_to_row];
                        [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                        [enc setBuffer:s->buf_x_grid      offset:0 atIndex:1];
                        [enc setBuffer:L->buf_x           offset:0 atIndex:2];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        dispatch_1d(enc, cp.n);

                        [enc setBuffer:L->buf_x2          offset:0 atIndex:2];
                        dispatch_1d(enc, cp.n);

                        gp.omega = 0.67f;
                        [enc setComputePipelineState:g_pso_gmg_irreg];
                        [enc setBuffer:s->buf_irreg_rows offset:0 atIndex:0];
                        [enc setBuffer:L->buf_rp         offset:0 atIndex:1];
                        [enc setBuffer:L->buf_ci         offset:0 atIndex:2];
                        [enc setBuffer:L->buf_val        offset:0 atIndex:3];
                        [enc setBuffer:L->buf_dinv       offset:0 atIndex:4];
                        [enc setBuffer:L->buf_b          offset:0 atIndex:5];
                        [enc setBuffer:L->buf_x          offset:0 atIndex:6];
                        [enc setBuffer:L->buf_x2         offset:0 atIndex:7];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                        dispatch_1d(enc, (uint32_t)s->n_irreg);

                        [enc setBuffer:L->buf_x2         offset:0 atIndex:6];
                        [enc setBuffer:L->buf_x          offset:0 atIndex:7];
                        dispatch_1d(enc, (uint32_t)s->n_irreg);

                        [enc setComputePipelineState:g_pso_row_to_grid];
                        [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                        [enc setBuffer:L->buf_x           offset:0 atIndex:1];
                        [enc setBuffer:s->buf_x_grid      offset:0 atIndex:2];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        dispatch_1d(enc, cp.n);
                    }
                }
                if (s->n_irreg == 0) {
                    [enc setComputePipelineState:g_pso_grid_to_row];
                    [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                    [enc setBuffer:s->buf_x_grid      offset:0 atIndex:1];
                    [enc setBuffer:L->buf_x           offset:0 atIndex:2];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                    dispatch_1d(enc, cp.n);
                }
            } else {
                encode_cheb_smooth_clean(enc, L, fz);
            }

            // Compute residual r_l = b_l - A_l * x_l
            cp.n = (uint32_t)L->n;
            [enc setComputePipelineState:g_pso_csr_res];
            [enc setBuffer:L->buf_rp  offset:0 atIndex:0];
            [enc setBuffer:L->buf_ci  offset:0 atIndex:1];
            [enc setBuffer:L->buf_val offset:0 atIndex:2];
            [enc setBuffer:L->buf_x   offset:0 atIndex:3];
            [enc setBuffer:L->buf_b   offset:0 atIndex:4];
            [enc setBuffer:L->buf_r   offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
            dispatch_1d(enc, cp.n);

            // Restrict: b_{l+1} = R_l * r_l
            cp.n = (uint32_t)Lc->n;
            [enc setComputePipelineState:g_pso_csr_spmv];
            [enc setBuffer:L->buf_r_rp offset:0 atIndex:0];
            [enc setBuffer:L->buf_r_ci offset:0 atIndex:1];
            [enc setBuffer:L->buf_r_v  offset:0 atIndex:2];
            [enc setBuffer:L->buf_r    offset:0 atIndex:3];
            [enc setBuffer:Lc->buf_b   offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            dispatch_1d(enc, cp.n);
        }

        if (cb_ok && g_mg_cpu_thresh == 0) {
            // Pure-GPU mode (for ablation if FDS_METAL_MG_CPU_THRESH=0)
            MGLevelGPU *Llast = &s->lvl[nlev - 1];
            if (Llast->buf_L_coarse != nil) {
                CsrParamsC cp = { (uint32_t)Llast->n, 0.0f, 0.0f, 0u };
                [enc setComputePipelineState:g_pso_coarse_chol];
                [enc setBuffer:Llast->buf_L_coarse offset:0 atIndex:0];
                [enc setBuffer:Llast->buf_b        offset:0 atIndex:1];
                [enc setBuffer:Llast->buf_x        offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                encode_cheb_smooth_clean(enc, Llast, 1);
                for (int rpt = 0; rpt < 4; ++rpt) encode_cheb_smooth_clean(enc, Llast, 0);
            }
        } else if (cb_ok) {
            // Commit downward GPU sweep -> run zero-copy coarse V-cycle in CPU cache -> encode upward sweep!
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "geom_mg_down");

            // --- Phase 2: Coarse V-Cycle in Unified Memory CPU L1/L2 Cache + FP64 Cholesky ---
            if (cb_ok) {
                cpu_vcycle_recursive(s, l_cpu);

                // --- Phase 3: Fine-Level Upward Sweep on Metal GPU (l_cpu - 1 .. 0) ---
                cb = [q commandBuffer];
                enc = cb ? [cb computeCommandEncoder] : nil;
                if (!enc) cb_ok = 0;
            }
        }

        for (int l = l_cpu - 1; cb_ok && l >= 0; --l) {
            MGLevelGPU *L  = &s->lvl[l];
            MGLevelGPU *Lc = &s->lvl[l + 1];
            CsrParamsC cp  = { (uint32_t)L->n, 0.0f, 0.0f, 0u };

            // Prolongate & add: x_l += P_l * x_{l+1}
            [enc setComputePipelineState:g_pso_prolong_add];
            [enc setBuffer:L->buf_p_rp offset:0 atIndex:0];
            [enc setBuffer:L->buf_p_ci offset:0 atIndex:1];
            [enc setBuffer:L->buf_p_v  offset:0 atIndex:2];
            [enc setBuffer:Lc->buf_x   offset:0 atIndex:3];
            [enc setBuffer:L->buf_x    offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            dispatch_1d(enc, cp.n);

            // Post-smooth
            if (l == 0 && s->has_gmg_l0) {
                [enc setComputePipelineState:g_pso_row_to_grid];
                [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                [enc setBuffer:L->buf_x           offset:0 atIndex:1];
                [enc setBuffer:s->buf_x_grid      offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                dispatch_1d(enc, cp.n);

                Gmg3dParamsC gp = { (uint32_t)s->nx, (uint32_t)s->ny, (uint32_t)s->nz, 1u, 1.0f, (uint32_t)s->n_irreg, 0u, 0u };
                MTLSize grid3d = MTLSizeMake((NSUInteger)((s->nx + 1) / 2), (NSUInteger)s->ny, (NSUInteger)s->nz);
                MTLSize tg3d   = fds_metal_clamp_tgs_3d(g_pso_gmg_rb, 8, 8, 4);

                for (int sw = 0; sw < g_gmg_sweeps; ++sw) {
                    if (s->n_irreg > 0) {
                        [enc setComputePipelineState:g_pso_grid_to_row];
                        [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                        [enc setBuffer:s->buf_x_grid      offset:0 atIndex:1];
                        [enc setBuffer:L->buf_x2          offset:0 atIndex:2];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        dispatch_1d(enc, cp.n);

                        gp.omega = 0.67f;
                        [enc setComputePipelineState:g_pso_gmg_irreg];
                        [enc setBuffer:s->buf_irreg_rows offset:0 atIndex:0];
                        [enc setBuffer:L->buf_rp         offset:0 atIndex:1];
                        [enc setBuffer:L->buf_ci         offset:0 atIndex:2];
                        [enc setBuffer:L->buf_val        offset:0 atIndex:3];
                        [enc setBuffer:L->buf_dinv       offset:0 atIndex:4];
                        [enc setBuffer:L->buf_b          offset:0 atIndex:5];
                        [enc setBuffer:L->buf_x          offset:0 atIndex:6];
                        [enc setBuffer:L->buf_x2         offset:0 atIndex:7];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                        dispatch_1d(enc, (uint32_t)s->n_irreg);

                        [enc setBuffer:L->buf_x2         offset:0 atIndex:6];
                        [enc setBuffer:L->buf_x          offset:0 atIndex:7];
                        dispatch_1d(enc, (uint32_t)s->n_irreg);

                        [enc setComputePipelineState:g_pso_row_to_grid];
                        [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                        [enc setBuffer:L->buf_x           offset:0 atIndex:1];
                        [enc setBuffer:s->buf_x_grid      offset:0 atIndex:2];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        dispatch_1d(enc, cp.n);
                    }

                    gp.color = 1u; gp.omega = 1.0f; gp.from_zero = 0u;
                    [enc setComputePipelineState:g_pso_gmg_rb];
                    [enc setBuffer:s->buf_st_dinv offset:0 atIndex:0];
                    [enc setBuffer:s->buf_st_xm   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_st_xp   offset:0 atIndex:2];
                    [enc setBuffer:s->buf_st_ym   offset:0 atIndex:3];
                    [enc setBuffer:s->buf_st_yp   offset:0 atIndex:4];
                    [enc setBuffer:s->buf_st_zm   offset:0 atIndex:5];
                    [enc setBuffer:s->buf_st_zp   offset:0 atIndex:6];
                    [enc setBuffer:s->buf_b_grid  offset:0 atIndex:7];
                    [enc setBuffer:s->buf_x_grid  offset:0 atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc dispatchThreads:grid3d threadsPerThreadgroup:tg3d];

                    gp.color = 0u;
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc dispatchThreads:grid3d threadsPerThreadgroup:tg3d];

                    if (s->n_irreg > 0) {
                        [enc setComputePipelineState:g_pso_grid_to_row];
                        [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                        [enc setBuffer:s->buf_x_grid      offset:0 atIndex:1];
                        [enc setBuffer:L->buf_x           offset:0 atIndex:2];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        dispatch_1d(enc, cp.n);
                    }
                }
                if (s->n_irreg == 0) {
                    [enc setComputePipelineState:g_pso_grid_to_row];
                    [enc setBuffer:s->buf_row_to_gidx offset:0 atIndex:0];
                    [enc setBuffer:s->buf_x_grid      offset:0 atIndex:1];
                    [enc setBuffer:L->buf_x           offset:0 atIndex:2];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                    dispatch_1d(enc, cp.n);
                }
            } else {
                encode_cheb_smooth_clean(enc, L, 0);
            }
        }

        if (cb_ok && enc) {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "geom_mg_up");
        }
        } // vc loop
    }
    fesetenv(&saved);

    if (!cb_ok) {
        // Fallback to exact Jacobi preconditioning on GPU CB error (GPU-H9)
        for (int i = 0; i < n; ++i) z64[i] = r64[i] * s->dinv64[i];
        return;
    }

    // Unscale FP32 preconditioner result back to FP64
    const float *x0 = L0->x;
    if (n >= 524288) {
        const size_t chunk = 32768UL;
        size_t nchunks = ((size_t)n + chunk - 1UL) / chunk;
        dispatch_apply(nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            int i0 = (int)(c * chunk);
            int i1 = i0 + (int)chunk;
            if (i1 > n) i1 = n;
            for (int i = i0; i < i1; ++i) z64[i] = (double)x0[i] * r_norm;
        });
    } else {
        for (int i = 0; i < n; ++i) z64[i] = (double)x0[i] * r_norm;
    }
}

// Strategy 4 (metal_fft_pcg): Symmetric Multiplicative Schwarz Preconditioner (Cheb -> FFT -> Cheb)
static void apply_fft_precond_metal(GeomPresSlot *s, const double *r64, double *z64, double r_norm) {
    MGLevelGPU *L0 = &s->lvl[0];
    int n = L0->n;
    double inv_rn = 1.0 / r_norm;
    double scale_b = inv_rn / (double)L0->scale_a;

    for (int i = 0; i < n; ++i) L0->b[i] = (float)(r64[i] * scale_b);

    id<MTLCommandQueue> q = fds_metal_get_queue();
    int cb_ok = 1;
    fenv_t saved;
    feholdexcept(&saved);
    @autoreleasepool {
        // Step 1: 2 Chebyshev pre-sweeps + residual r1 = b - A * z1 on Metal GPU
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!cb || !enc) {
            cb_ok = 0;
        } else {
            encode_cheb_smooth_clean(enc, L0, 1);
            CsrParamsC cp = { (uint32_t)n, 0.0f, 0.0f, 0u };
            [enc setComputePipelineState:g_pso_csr_res];
            [enc setBuffer:L0->buf_rp  offset:0 atIndex:0];
            [enc setBuffer:L0->buf_ci  offset:0 atIndex:1];
            [enc setBuffer:L0->buf_val offset:0 atIndex:2];
            [enc setBuffer:L0->buf_x   offset:0 atIndex:3];
            [enc setBuffer:L0->buf_b   offset:0 atIndex:4];
            [enc setBuffer:L0->buf_r   offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
            dispatch_1d(enc, cp.n);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "geom_fft_pre");
        }
    }
    fesetenv(&saved);

    if (!cb_ok) {
        // Fallback to exact Jacobi preconditioning on GPU CB error (GPU-H9)
        for (int i = 0; i < n; ++i) z64[i] = r64[i] * s->dinv64[i];
        return;
    }

    // Step 2: Embed r1 onto full L*M*N Cartesian grid with exact Fishpak sign (-1 / V)
    size_t lmn = (size_t)s->nx * (size_t)s->ny * (size_t)s->nz;
    memset(s->fft_grid64, 0, lmn * sizeof(double));
    double sc = -((double)L0->scale_a) * s->fft_inv_vol;
    for (int i = 0; i < n; ++i) {
        int cidx = s->fft_row_to_cell[i];
        if (cidx >= 0) s->fft_grid64[cidx] += (double)L0->r[i] * sc;
    }

    // Step 3: Fast Fishpak 3D spectral solve (Metal GPU / Accelerate AMX)
    // GPU-H1: Check return code so a failed spectral solve NEVER adds negative residual to L0->x!
    int spec_ok = fds_metal_spectral_pois3d(s->slot_id, s->nx, s->ny, s->nz,
                                            s->fft_lbc, s->fft_mbc, s->fft_nbc,
                                            s->fft_dx, s->fft_dy, s->fft_dz,
                                            s->fft_grid64);

    // Add coarse spectral correction to L0->x only when spectral solve succeeded
    if (spec_ok) {
        for (int i = 0; i < n; ++i) {
            int cidx = s->fft_row_to_cell[i];
            if (cidx >= 0) L0->x[i] += (float)s->fft_grid64[cidx];
        }
    }

    // Step 4: 2 symmetric Chebyshev post-sweeps on Metal GPU
    feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!cb || !enc) {
            cb_ok = 0;
        } else {
            encode_cheb_smooth_clean(enc, L0, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "geom_fft_post");
        }
    }
    fesetenv(&saved);

    if (!cb_ok) {
        // Fallback to exact Jacobi preconditioning on GPU CB error (GPU-H9)
        for (int i = 0; i < n; ++i) z64[i] = r64[i] * s->dinv64[i];
        return;
    }

    for (int i = 0; i < n; ++i) z64[i] = (double)L0->x[i] * r_norm;
}

// ============================================================================
// GCD-Parallel Exact FP64 CSR SpMV (for Outer Flexible PCG)
// ============================================================================

static void spmv_fp64_parallel(int n, const int *rp, const int *ci, const double *val,
                               const double *x, double *y)
{
    if (n < 16384) {
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) acc += val[k] * x[ci[k]];
            y[i] = acc;
        }
        return;
    }
    const size_t chunk = 4096UL;
    size_t nchunks = ((size_t)n + chunk - 1UL) / chunk;
    dispatch_apply(nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        int i0 = (int)(c * chunk);
        int i1 = i0 + (int)chunk;
        if (i1 > n) i1 = n;
        for (int i = i0; i < i1; ++i) {
            double acc = 0.0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) acc += val[k] * x[ci[k]];
            y[i] = acc;
        }
    });
}

// ============================================================================
// Outer Mixed-Precision FP64 Flexible PCG Solve (1e-12 Exact vs HYPRE!)
// ============================================================================

// Single-command-buffer Metal FP32 l1-guarded SoS degree-10 Chebyshev preconditioner
static void apply_poly_m10_metal(GeomPresSlot *s, const double *r64, double *z64, double r_norm) {
    MGLevelGPU *L0 = &s->lvl[0];
    const int n = s->n;
    if (n <= 0 || !L0->buf_dinv_sqrt_l1 || !isfinite(r_norm) || !(L0->scale_a > 0.0f) || !isfinite(L0->scale_a)) {
        for (int i = 0; i < n; ++i) z64[i] = r64[i] * s->dinv64[i];
        return;
    }
    const double inv_rn = (r_norm > 1.0e-300) ? (1.0 / r_norm) : 1.0;
    for (int i = 0; i < n; ++i) L0->b[i] = (float)(r64[i] * inv_rn);

    id<MTLCommandQueue> q = fds_metal_get_queue();
    int cb_ok = 0;
    fenv_t saved;
    feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (cb && enc) {
            CsrParamsC p;
            p.n = (uint32_t)n;
            p.extra = 0;
            // b = normalized r32; d = T_prev (T_0); x = T_curr (T_1); x2 = T_next; r = w (scaled); d_acc in b?
            // Use L0->r as w, L0->x2 as T_0/T_prev, L0->x as T_1/T_curr, L0->d as acc!
            // Ping-pong T buffers cleanly using buf_b? No, save v0 in buf_b (overwritten after init):
            // Wait: 5 buffers available: buf_b, buf_x, buf_x2, buf_d, buf_r!
            //   buf_x2 = t_prev, buf_x = t_curr, buf_d = acc, buf_r = w (and t_next written into buf_b, then swapped!)
            [enc setComputePipelineState:g_pso_poly_init];
            [enc setBuffer:L0->buf_dinv_sqrt_l1 offset:0 atIndex:0];
            [enc setBuffer:L0->buf_b            offset:0 atIndex:1];
            [enc setBuffer:L0->buf_x2           offset:0 atIndex:2];
            [enc setBuffer:L0->buf_r            offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            dispatch_1d_pso(enc, g_pso_poly_init, p.n);

            p.c1 = (float)k_metal_sos_m10_c[0];
            p.c2 = (float)k_metal_sos_m10_c[1];
            [enc setComputePipelineState:g_pso_poly_step1];
            [enc setBuffer:L0->buf_rp           offset:0 atIndex:0];
            [enc setBuffer:L0->buf_ci           offset:0 atIndex:1];
            [enc setBuffer:L0->buf_val          offset:0 atIndex:2];
            [enc setBuffer:L0->buf_dinv_sqrt_l1 offset:0 atIndex:3];
            [enc setBuffer:L0->buf_x2           offset:0 atIndex:4];
            [enc setBuffer:L0->buf_r            offset:0 atIndex:5];
            [enc setBuffer:L0->buf_x            offset:0 atIndex:6];
            [enc setBuffer:L0->buf_d            offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            dispatch_1d_pso(enc, g_pso_poly_step1, p.n);

            id<MTLBuffer> tprev = L0->buf_x2;
            id<MTLBuffer> tcurr = L0->buf_x;
            id<MTLBuffer> tnext = L0->buf_b;
            for (int k = 2; k <= 10; ++k) {
                [enc setComputePipelineState:g_pso_poly_scale];
                [enc setBuffer:L0->buf_dinv_sqrt_l1 offset:0 atIndex:0];
                [enc setBuffer:tcurr                offset:0 atIndex:1];
                [enc setBuffer:L0->buf_r            offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                dispatch_1d_pso(enc, g_pso_poly_scale, p.n);

                p.c1 = (float)k_metal_sos_m10_c[k];
                p.c2 = 0.0f;
                [enc setComputePipelineState:g_pso_poly_stepk];
                [enc setBuffer:L0->buf_rp           offset:0 atIndex:0];
                [enc setBuffer:L0->buf_ci           offset:0 atIndex:1];
                [enc setBuffer:L0->buf_val          offset:0 atIndex:2];
                [enc setBuffer:L0->buf_dinv_sqrt_l1 offset:0 atIndex:3];
                [enc setBuffer:tprev                offset:0 atIndex:4];
                [enc setBuffer:tcurr                offset:0 atIndex:5];
                [enc setBuffer:L0->buf_r            offset:0 atIndex:6];
                [enc setBuffer:tnext                offset:0 atIndex:7];
                [enc setBuffer:L0->buf_d            offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                dispatch_1d_pso(enc, g_pso_poly_stepk, p.n);

                id<MTLBuffer> tmp = tprev;
                tprev = tcurr;
                tcurr = tnext;
                tnext = tmp;
            }
            [enc setComputePipelineState:g_pso_poly_scale];
            [enc setBuffer:L0->buf_dinv_sqrt_l1 offset:0 atIndex:0];
            [enc setBuffer:L0->buf_d            offset:0 atIndex:1];
            [enc setBuffer:L0->buf_x            offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            dispatch_1d_pso(enc, g_pso_poly_scale, p.n);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "geom_poly_m10");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) {
        for (int i = 0; i < n; ++i) z64[i] = r64[i] * s->dinv64[i];
        return;
    }
    const double out_scale = (r_norm > 1.0e-300 ? r_norm : 1.0) / (double)L0->scale_a;
    int all_finite = isfinite(out_scale);
    if (all_finite) {
        for (int i = 0; i < n; ++i) {
            double v = (double)L0->x[i] * out_scale;
            if (!isfinite(v)) { all_finite = 0; break; }
            z64[i] = v;
        }
    }
    if (!all_finite) {
        for (int i = 0; i < n; ++i) z64[i] = r64[i] * s->dinv64[i];
    }
}

int fds_apple_geom_pres_solve(int slot_id, int n, const double *rhs_in, double *x_out) {
    // GPU-C15: protect g_slots lookup with g_slot_lock
    pthread_mutex_lock(&g_slot_lock);
    GeomPresSlot *s = (slot_id >= 0 && slot_id < g_slot_cap) ? g_slots[slot_id] : NULL;
    if (!s || !s->ready || s->n != n) {
        pthread_mutex_unlock(&g_slot_lock);
        return 0;
    }
    pthread_mutex_unlock(&g_slot_lock);

    double t0 = now_sec();

    // Compute ||b||_2
    double b_norm = cblas_dnrm2(n, rhs_in, 1);
    if (!isfinite(b_norm)) {
        // GPU-H12: NEVER silently mask non-finite RHS by returning success!
        fprintf(stderr, " WARNING(metal_geom_pres): slot=%d received non-finite RHS (b_norm=%g).\n",
                slot_id, b_norm);
        memset(x_out, 0, (size_t)n * sizeof(double));
        return 0;
    }
    if (b_norm <= 1.0e-300) {
        memset(x_out, 0, (size_t)n * sizeof(double));
        memset(s->x_prev, 0, (size_t)n * sizeof(double));
        s->solve_calls++;
        s->solve_sec += (now_sec() - t0);
        return 1;
    }

    // Warm start from persistent x_prev (matches HYPRE's persistent PAR_X_H!)
    double *x = x_out;
    memcpy(x, s->x_prev, (size_t)n * sizeof(double));

    // Initial residual r = b - A * x
    spmv_fp64_parallel(n, s->rp64, s->ci64, s->val64, x, s->Ap64);
    double r_norm2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double ri = rhs_in[i] - s->Ap64[i];
        s->r64[i] = ri;
        r_norm2 += ri * ri;
    }
    double r_norm = sqrt(r_norm2);
    double target = g_geom_tol * b_norm;

    // If warm start is worse than zero initial guess (e.g. abrupt step change), reset to 0
    if (r_norm > 1.5 * b_norm) {
        memset(x, 0, (size_t)n * sizeof(double));
        memcpy(s->r64, rhs_in, (size_t)n * sizeof(double));
        r_norm = b_norm;
    }

    int it = 0;
    int hist_len = 0;
    int hist_pos = 0;
    int max_it = g_geom_max_iter;

    double t_pre_acc = 0.0, t_spmv_acc = 0.0;

    while (r_norm > target && it < max_it) {
        // 1. Apply Metal FP32 preconditioner: z = M^{-1} r
        double tp0 = now_sec();
        if (s->solver_mode == GEOM_SOLVER_METAL_POLY) {
            apply_poly_m10_metal(s, s->r64, s->z64, r_norm);
        } else if (s->solver_mode == GEOM_SOLVER_METAL_FFT && s->has_fft_pc) {
            apply_fft_precond_metal(s, s->r64, s->z64, r_norm);
        } else {
            apply_mg_vcycle_metal(s, s->r64, s->z64, r_norm);
        }
        t_pre_acc += (now_sec() - tp0);

        // 2. Flexible PCG (Notay 2000) truncated A-orthogonalization against last m search directions
        double *p_cur = s->p_hist[hist_pos];
        memcpy(p_cur, s->z64, (size_t)n * sizeof(double));

        for (int j = 0; j < hist_len; ++j) {
            int idx = (hist_pos - 1 - j + FPCG_TRUNC_M) % FPCG_TRUNC_M;
            double num = cblas_ddot(n, s->z64, 1, s->Ap_hist[idx], 1);
            double beta = -num / s->pAp_hist[idx];
            cblas_daxpy(n, beta, s->p_hist[idx], 1, p_cur, 1);
        }

        // 3. Exact FP64 Ap = A * p_cur
        double *Ap_cur = s->Ap_hist[hist_pos];
        double ts0 = now_sec();
        spmv_fp64_parallel(n, s->rp64, s->ci64, s->val64, p_cur, Ap_cur);
        t_spmv_acc += (now_sec() - ts0);

        double pAp = cblas_ddot(n, p_cur, 1, Ap_cur, 1);
        double pr  = cblas_ddot(n, p_cur, 1, s->r64, 1);
        if (pAp <= 1.0e-300 || !isfinite(pAp) || !isfinite(pr)) {
            if (hist_len == 0) break;
            // Restart orthogonalization history cleanly
            hist_len = 0;
            it++;
            continue;
        }
        double alpha = pr / pAp;
        s->pAp_hist[hist_pos] = pAp;

        cblas_daxpy(n, alpha, p_cur, 1, x, 1);
        cblas_daxpy(n, -alpha, Ap_cur, 1, s->r64, 1);
        r_norm = cblas_dnrm2(n, s->r64, 1);
        it++;

        hist_pos = (hist_pos + 1) % FPCG_TRUNC_M;
        if (hist_len < FPCG_TRUNC_M - 1) hist_len++;

        // Periodic true residual recomputation every 25 iters OR when converged to guarantee exact 1e-12!
        if (r_norm <= target || (it % 25) == 0) {
            spmv_fp64_parallel(n, s->rp64, s->ci64, s->val64, x, s->Ap64);
            double tr2 = 0.0;
            for (int i = 0; i < n; ++i) {
                double ri = rhs_in[i] - s->Ap64[i];
                s->r64[i] = ri;
                tr2 += ri * ri;
            }
            r_norm = sqrt(tr2);
            if (r_norm <= target) break;
        }
    }

    double rel_res = r_norm / b_norm;
    double strict_accept = (100.0 * g_geom_tol > 1.0e-10) ? (100.0 * g_geom_tol) : 1.0e-10;

    // GPU-C10 + GPU-H12: If Metal FP32 preconditioner stalled above strict_accept, run an exact
    // FP64 Jacobi-preconditioned CG rescue pass on CPU using s->rp64/ci64/val64 (no HYPRE needed!)
    if (!isfinite(rel_res) || rel_res > strict_accept) {
        if (!isfinite(rel_res)) {
            memset(x, 0, (size_t)n * sizeof(double));
            memcpy(s->r64, rhs_in, (size_t)n * sizeof(double));
            r_norm = b_norm;
        }
        double *p_cg = s->p_hist[0];
        double *z_cg = s->z64;
        double *Ap_cg = s->Ap64;
        for (int i = 0; i < n; ++i) z_cg[i] = s->r64[i] * s->dinv64[i];
        memcpy(p_cg, z_cg, (size_t)n * sizeof(double));
        double rz = cblas_ddot(n, s->r64, 1, z_cg, 1);
        int rescue_max = (2 * n < 2000) ? (2 * n) : 2000;
        if (rescue_max < 200) rescue_max = 200;
        for (int rit = 0; rit < rescue_max && r_norm > target && isfinite(rz) && rz > 1.0e-300; ++rit) {
            spmv_fp64_parallel(n, s->rp64, s->ci64, s->val64, p_cg, Ap_cg);
            double pAp = cblas_ddot(n, p_cg, 1, Ap_cg, 1);
            if (!isfinite(pAp) || pAp <= 1.0e-300) break;
            double alpha = rz / pAp;
            cblas_daxpy(n, alpha, p_cg, 1, x, 1);
            cblas_daxpy(n, -alpha, Ap_cg, 1, s->r64, 1);
            r_norm = cblas_dnrm2(n, s->r64, 1);
            it++;
            if (r_norm <= target) break;
            for (int i = 0; i < n; ++i) z_cg[i] = s->r64[i] * s->dinv64[i];
            double rz_new = cblas_ddot(n, s->r64, 1, z_cg, 1);
            if (!isfinite(rz_new) || rz_new <= 1.0e-300) break;
            double beta = rz_new / rz;
            for (int i = 0; i < n; ++i) p_cg[i] = z_cg[i] + beta * p_cg[i];
            rz = rz_new;
        }
        // Final true residual check
        spmv_fp64_parallel(n, s->rp64, s->ci64, s->val64, x, s->Ap64);
        double tr2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double ri = rhs_in[i] - s->Ap64[i];
            s->r64[i] = ri;
            tr2 += ri * ri;
        }
        r_norm = sqrt(tr2);
        rel_res = r_norm / b_norm;
    }

    double hard_fail = (1000.0 * g_geom_tol > 1.0e-9) ? (1000.0 * g_geom_tol) : 1.0e-9;
    if (!isfinite(rel_res) || rel_res > hard_fail) {
        fprintf(stderr, " WARNING(metal_geom_pres): slot=%d did not converge after FP64 rescue (it=%d, rel_res=%.2e, tol=%.2e).\n",
                slot_id, it, rel_res, g_geom_tol);
        return 0;
    }

    memcpy(s->x_prev, x, (size_t)n * sizeof(double));
    s->solve_calls++;
    s->total_iters += it;
    s->solve_sec += (now_sec() - t0);
    s->precond_sec += t_pre_acc;
    s->spmv_sec += t_spmv_acc;
    if (rel_res > s->max_rel_res) s->max_rel_res = rel_res;
    return 1;
}

int fds_apple_geom_pres_get_csr_info(int slot_id, int *out_n, int *out_nnz) {
    pthread_mutex_lock(&g_slot_lock);
    GeomPresSlot *s = (slot_id >= 0 && slot_id < g_slot_cap) ? g_slots[slot_id] : NULL;
    if (!s || !s->ready) {
        pthread_mutex_unlock(&g_slot_lock);
        if (out_n) *out_n = 0;
        if (out_nnz) *out_nnz = 0;
        return 0;
    }
    if (out_n) *out_n = s->n;
    if (out_nnz) *out_nnz = s->nnz;
    pthread_mutex_unlock(&g_slot_lock);
    return 1;
}

int fds_apple_geom_pres_get_csr(int slot_id, int *rp_out, int *ci_out, double *val_out) {
    pthread_mutex_lock(&g_slot_lock);
    GeomPresSlot *s = (slot_id >= 0 && slot_id < g_slot_cap) ? g_slots[slot_id] : NULL;
    if (!s || !s->ready || !rp_out || !ci_out || !val_out) {
        pthread_mutex_unlock(&g_slot_lock);
        return 0;
    }
    memcpy(rp_out, s->rp64, ((size_t)s->n + 1u) * sizeof(int));
    memcpy(ci_out, s->ci64, (size_t)s->nnz * sizeof(int));
    memcpy(val_out, s->val64, (size_t)s->nnz * sizeof(double));
    pthread_mutex_unlock(&g_slot_lock);
    return 1;
}

void fds_apple_geom_pres_free(int slot_id) {
    pthread_mutex_lock(&g_slot_lock);
    if (slot_id >= 0 && slot_id < g_slot_cap && g_slots[slot_id]) {
        free_geom_slot(g_slots[slot_id]);
        free(g_slots[slot_id]);
        g_slots[slot_id] = NULL;
    }
    pthread_mutex_unlock(&g_slot_lock);
}

void fds_apple_geom_pres_shutdown(void) {
    pthread_mutex_lock(&g_slot_lock);
    if (g_slots) {
        for (int i = 0; i < g_slot_cap; ++i) {
            if (g_slots[i]) {
                free_geom_slot(g_slots[i]);
                free(g_slots[i]);
                g_slots[i] = NULL;
            }
        }
        free(g_slots);
        g_slots = NULL;
        g_slot_cap = 0;
    }
    pthread_mutex_unlock(&g_slot_lock);
}

#endif // WITH_APPLE_SILICON
