/*
 * Source/fds_fft_backend.c
 *
 * Cross-Platform O(N log N) FP64 Poisson Backend for FDS H3CZSS
 *
 * Replaces 1989 Crayfishpak transforms with cache-resident 2D/1D real-to-real
 * transforms via FFTW3 (macOS/Linux/Windows) or Intel oneMKL's built-in FFTW3
 * C interface (Windows/Linux WITH_MKL), paired with a coalesced L1-tiled SIMD
 * pre-factored Thomas solver along the (possibly stretched) X axis.
 *
 * Exact FP64 equivalence to Fishpak H3CZIS/H3CZSS (IGRID = 2, staggered
 * cell-centered grid) for ALL 5 boundary conditions (0..4) on all 3 axes:
 *   BC=0 (Periodic)          : R2HC / HC2R (or MKL 1D r2c/c2r -> R2HC layout)
 *   BC=1 (Dirichlet-Dirichlet): RODFT10 (DST-II) / RODFT01 (DST-III)
 *   BC=2 (Dirichlet-Neumann) : RODFT11 (DST-IV, self-inverse)
 *   BC=3 (Neumann-Neumann)   : REDFT10 (DCT-II) / REDFT01 (DCT-III)
 *   BC=4 (Neumann-Dirichlet) : REDFT11 (DCT-IV, self-inverse)
 *
 * Runtime controls (environment variables):
 *   FDS_FFT_BACKEND=auto|fftw|fishpak   (default: auto -> use FFTW3/MKL if built)
 *   FDS_FFTW_MEASURE=0|1                (default: 0 -> FFTW_ESTIMATE)
 *   FDS_FFTW_WISDOM_FILE=<path>         (optional wisdom cache path for native FFTW3)
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

#if defined(WITH_FFTW3)
#include <fftw3.h>
#define FDS_HAS_FFTW_API 1
#define FDS_FFTW_IS_MKL  0
#elif defined(WITH_MKL)
#include <fftw/fftw3.h>
#define FDS_HAS_FFTW_API 1
#define FDS_FFTW_IS_MKL  1
#else
#define FDS_HAS_FFTW_API 0
#define FDS_FFTW_IS_MKL  0
#endif

#ifndef M_PI
#define M_PI 3.141592653589793238462643383279502884
#endif

#define FDS_FFT_MIN_DIM  3
#define FDS_THOMAS_TILE  64
#define FDS_TRANS_TILE   16

#if FDS_HAS_FFTW_API

/* Cross-platform mutex for FFTW plan cache & planner serialization */
#ifdef _WIN32
static INIT_ONCE g_lock_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_fft_lock;
static BOOL CALLBACK init_fft_lock_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_fft_lock);
    return TRUE;
}
static void fft_lock(void) {
    InitOnceExecuteOnce(&g_lock_once, init_fft_lock_cb, NULL, NULL);
    EnterCriticalSection(&g_fft_lock);
}
static void fft_unlock(void) {
    LeaveCriticalSection(&g_fft_lock);
}
#else
static pthread_mutex_t g_fft_lock = PTHREAD_MUTEX_INITIALIZER;
static void fft_lock(void)   { pthread_mutex_lock(&g_fft_lock); }
static void fft_unlock(void) { pthread_mutex_unlock(&g_fft_lock); }
#endif

typedef struct FdsFftMeshPlan {
    int ready;
    int L, M, N;
    int lbc, mbc, nbc; /* 0..4 (lp-1, mp-1, np-1) */
    int is_singular;
    double dx, dy, dz, elmbda;
    uint64_t h_hash;

    /* Boundary coefficients matching H3CZIS SAVE(IA) and SAVE(ID-1) */
    double a_bc0;
    double c_bcL;
    double sum_h;

    /* Tridiagonal coefficients along X (after optional LP==1 folding) */
    double *a_trid;
    double *c_trid;
    double *inv_piv; /* [L * MN_pad], unit-stride in line = j + k*M */
    double *c_prime; /* [L * MN_pad], unit-stride in line = j + k*M */

    size_t MN;
    size_t MN_pad;
    double scale_yz;

    /* Aligned 3D spectral work buffer: L slices of MN_pad doubles */
    double *ft;
    /* Scratch buffer for 1D-separable / MKL / flat-slab path */
    double *tmp_1d;
    size_t  tmp_1d_cap;

    /* FFTW plans */
    int use_2d_plan;
    fftw_plan fwd_2d;
    fftw_plan inv_2d;

    /* 1D separable plans (used when MKL wrapper or flat-slab L < 2*nthreads) */
    int y_is_r2c;
    int z_is_r2c;
    fftw_plan fwd_y_1d;
    fftw_plan inv_y_1d;
    fftw_plan fwd_z_1d;
    fftw_plan inv_z_1d;
} FdsFftMeshPlan;

static FdsFftMeshPlan **g_plans = NULL;
static int g_plans_cap = 0;
static int g_env_checked = 0;
static int g_backend_enabled = 1;
static int g_use_measure = 0;
static char g_wisdom_path[1024] = {0};

static void check_fft_env_locked(void) {
    if (g_env_checked) return;
    g_env_checked = 1;

    const char *env = getenv("FDS_FFT_BACKEND");
    if (env && env[0] != '\0') {
        if (strcmp(env, "fishpak") == 0 || strcmp(env, "off") == 0 ||
            strcmp(env, "0") == 0 || strcmp(env, "none") == 0) {
            g_backend_enabled = 0;
        } else {
            g_backend_enabled = 1;
        }
    }

    const char *meas = getenv("FDS_FFTW_MEASURE");
    if (meas && (strcmp(meas, "1") == 0 || strcmp(meas, "true") == 0)) {
        g_use_measure = 1;
    }

#if !FDS_FFTW_IS_MKL
    const char *wpath = getenv("FDS_FFTW_WISDOM_FILE");
    if (wpath && wpath[0] != '\0') {
        snprintf(g_wisdom_path, sizeof(g_wisdom_path), "%s", wpath);
        (void)fftw_import_wisdom_from_filename(g_wisdom_path);
    }
#endif
}

static uint64_t hash_doubles(const double *arr, int count) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char *p = (const unsigned char *)arr;
    size_t nbytes = (size_t)count * sizeof(double);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void destroy_plan_contents(FdsFftMeshPlan *p) {
    if (!p) return;
    if (p->fwd_2d)   { fftw_destroy_plan(p->fwd_2d);   p->fwd_2d = NULL; }
    if (p->inv_2d)   { fftw_destroy_plan(p->inv_2d);   p->inv_2d = NULL; }
    if (p->fwd_y_1d) { fftw_destroy_plan(p->fwd_y_1d); p->fwd_y_1d = NULL; }
    if (p->inv_y_1d) { fftw_destroy_plan(p->inv_y_1d); p->inv_y_1d = NULL; }
    if (p->fwd_z_1d) { fftw_destroy_plan(p->fwd_z_1d); p->fwd_z_1d = NULL; }
    if (p->inv_z_1d) { fftw_destroy_plan(p->inv_z_1d); p->inv_z_1d = NULL; }
    free(p->a_trid);  p->a_trid = NULL;
    free(p->c_trid);  p->c_trid = NULL;
    free(p->inv_piv); p->inv_piv = NULL;
    free(p->c_prime); p->c_prime = NULL;
    if (p->ft)     { fftw_free(p->ft);     p->ft = NULL; }
    if (p->tmp_1d) { fftw_free(p->tmp_1d); p->tmp_1d = NULL; }
    p->tmp_1d_cap = 0;
    p->ready = 0;
}

static int bc_to_fftw_kinds(int bc, fftw_r2r_kind *fwd, fftw_r2r_kind *inv, double *scale_out, int *need_r2c) {
    *need_r2c = 0;
    switch (bc) {
        case 0: /* Periodic */
            *fwd = FFTW_R2HC;
            *inv = FFTW_HC2R;
            *scale_out = 1.0;
#if FDS_FFTW_IS_MKL
            *need_r2c = 1; /* oneMKL FFTW3 wrapper does not support R2HC/HC2R; use 1D r2c/c2r */
#endif
            return 1;
        case 1: /* Dirichlet - Dirichlet (staggered) */
            *fwd = FFTW_RODFT10;
            *inv = FFTW_RODFT01;
            *scale_out = 0.5;
            return 1;
        case 2: /* Dirichlet - Neumann (staggered) */
            *fwd = FFTW_RODFT11;
            *inv = FFTW_RODFT11;
            *scale_out = 0.5;
            return 1;
        case 3: /* Neumann - Neumann (staggered) */
            *fwd = FFTW_REDFT10;
            *inv = FFTW_REDFT01;
            *scale_out = 0.5;
            return 1;
        case 4: /* Neumann - Dirichlet (staggered) */
            *fwd = FFTW_REDFT11;
            *inv = FFTW_REDFT11;
            *scale_out = 0.5;
            return 1;
        default:
            return 0;
    }
}

/* Exact eigenvalues of staggered 1D Laplacian for Fishpak IGRID=2 in FFTW r2r/R2HC ordering */
static void fill_eigenvalues(int n, int bc, double inv_d2, double *eig) {
    if (bc == 0) {
        /* R2HC ordering: mode 0, then pairs (k, n-k) for 1 <= k <= (n-1)/2, then n/2 if even */
        eig[0] = 0.0;
        int half = (n - 1) / 2;
        for (int k = 1; k <= half; ++k) {
            double s = sin((M_PI * (double)k) / (double)n);
            double lam = -4.0 * inv_d2 * s * s;
            eig[k] = lam;
            eig[n - k] = lam;
        }
        if ((n & 1) == 0) {
            eig[n / 2] = -4.0 * inv_d2;
        }
    } else if (bc == 1) {
        /* RODFT10 (DD): k = 0..n-1 -> sin(pi*(k+1)/(2*n)) */
        double del = M_PI / (2.0 * (double)n);
        for (int k = 0; k < n; ++k) {
            double s = sin((double)(k + 1) * del);
            eig[k] = -4.0 * inv_d2 * s * s;
        }
    } else if (bc == 2 || bc == 4) {
        /* RODFT11 (DN) / REDFT11 (ND): k = 0..n-1 -> sin(pi*(k+0.5)/(2*n)) */
        double del = M_PI / (2.0 * (double)n);
        for (int k = 0; k < n; ++k) {
            double s = sin(((double)k + 0.5) * del);
            eig[k] = -4.0 * inv_d2 * s * s;
        }
    } else {
        /* REDFT10 (NN, bc == 3): k = 0..n-1 -> sin(pi*k/(2*n)) */
        double del = M_PI / (2.0 * (double)n);
        for (int k = 0; k < n; ++k) {
            double s = sin((double)k * del);
            eig[k] = -4.0 * inv_d2 * s * s;
        }
    }
}

static FdsFftMeshPlan *get_or_create_plan(
    int slot, int L, int M, int N,
    int lbc, int mbc, int nbc,
    double dx, double dy, double dz, double elmbda,
    const double *h_f)
{
    uint64_t hh = hash_doubles(h_f, L + 2);

    fft_lock();
    check_fft_env_locked();
    if (!g_backend_enabled) {
        fft_unlock();
        return NULL;
    }

    if (slot < 0) slot = 0;
    if (slot >= g_plans_cap) {
        int new_cap = (slot + 16);
        FdsFftMeshPlan **np = (FdsFftMeshPlan **)calloc((size_t)new_cap, sizeof(FdsFftMeshPlan *));
        if (!np) { fft_unlock(); return NULL; }
        if (g_plans) {
            memcpy(np, g_plans, (size_t)g_plans_cap * sizeof(FdsFftMeshPlan *));
            free(g_plans);
        }
        g_plans = np;
        g_plans_cap = new_cap;
    }

    FdsFftMeshPlan *p = g_plans[slot];
    if (p && p->ready &&
        p->L == L && p->M == M && p->N == N &&
        p->lbc == lbc && p->mbc == mbc && p->nbc == nbc &&
        p->dx == dx && p->dy == dy && p->dz == dz &&
        p->elmbda == elmbda && p->h_hash == hh) {
        fft_unlock();
        return p;
    }

    if (!p) {
        p = (FdsFftMeshPlan *)calloc(1, sizeof(FdsFftMeshPlan));
        if (!p) { fft_unlock(); return NULL; }
        g_plans[slot] = p;
    } else {
        destroy_plan_contents(p);
    }

    fftw_r2r_kind ky_fwd, ky_inv, kz_fwd, kz_inv;
    double sy_half = 0.0, sz_half = 0.0;
    int y_r2c = 0, z_r2c = 0;
    if (!bc_to_fftw_kinds(mbc, &ky_fwd, &ky_inv, &sy_half, &y_r2c) ||
        !bc_to_fftw_kinds(nbc, &kz_fwd, &kz_inv, &sz_half, &z_r2c)) {
        fft_unlock();
        return NULL;
    }

    p->L = L; p->M = M; p->N = N;
    p->lbc = lbc; p->mbc = mbc; p->nbc = nbc;
    p->dx = dx; p->dy = dy; p->dz = dz; p->elmbda = elmbda;
    p->h_hash = hh;
    p->y_is_r2c = y_r2c;
    p->z_is_r2c = z_r2c;

    p->is_singular = ((lbc == 0 || lbc == 3) && (mbc == 0 || mbc == 3) &&
                      (nbc == 0 || nbc == 3) && fabs(elmbda) < 20.0 * DBL_EPSILON) ? 1 : 0;

    p->MN = (size_t)M * (size_t)N;
    /* Pad each 2D slice to 8-double (64-byte) boundary so every slice is AVX-512/NEON aligned */
    p->MN_pad = (p->MN + 7UL) & ~7UL;
    p->scale_yz = (sy_half / (double)M) * (sz_half / (double)N);

    double *b_trid = (double *)calloc((size_t)L, sizeof(double));
    double *lamy   = (double *)calloc((size_t)M, sizeof(double));
    double *lamz   = (double *)calloc((size_t)N, sizeof(double));
    p->a_trid  = (double *)calloc((size_t)L, sizeof(double));
    p->c_trid  = (double *)calloc((size_t)L, sizeof(double));
    p->inv_piv = (double *)malloc((size_t)L * p->MN_pad * sizeof(double));
    p->c_prime = (double *)malloc((size_t)L * p->MN_pad * sizeof(double));
    p->ft      = (double *)fftw_malloc((size_t)L * p->MN_pad * sizeof(double));

    if (!b_trid || !lamy || !lamz || !p->a_trid || !p->c_trid ||
        !p->inv_piv || !p->c_prime || !p->ft) {
        free(b_trid); free(lamy); free(lamz);
        destroy_plan_contents(p);
        fft_unlock();
        return NULL;
    }

    /* Exact H3CZIS tridiagonal X operator from H(0:L+1) */
    const double dlxsqr = 1.0 / (dx * dx);
    double sum_h = 0.0;
    for (int i = 0; i < L; ++i) {
        double hm = 0.5 * (h_f[i] + h_f[i + 1]);
        double hp = 0.5 * (h_f[i + 1] + h_f[i + 2]);
        p->a_trid[i] = dlxsqr / (h_f[i + 1] * hm);
        p->c_trid[i] = dlxsqr / (h_f[i + 1] * hp);
        b_trid[i]    = -(p->a_trid[i] + p->c_trid[i]) + elmbda;
        sum_h       += h_f[i + 1];
    }
    p->a_bc0 = p->a_trid[0];
    p->c_bcL = p->c_trid[L - 1];
    p->sum_h = sum_h;

    const int lp = lbc + 1;
    switch (lp) {
        case 2: /* DD */
            b_trid[0]     -= p->a_trid[0];
            b_trid[L - 1] -= p->c_trid[L - 1];
            break;
        case 3: /* DN */
            b_trid[0]     -= p->a_trid[0];
            b_trid[L - 1] += p->c_trid[L - 1];
            break;
        case 4: /* NN */
            b_trid[0]     += p->a_trid[0];
            b_trid[L - 1] += p->c_trid[L - 1];
            break;
        case 5: /* ND */
            b_trid[0]     += p->a_trid[0];
            b_trid[L - 1] -= p->c_trid[L - 1];
            break;
        default: /* Periodic (lp == 1) */
            break;
    }

    /* Exact FSH01S periodic X folding (pois.f90:608-623) */
    if (lp == 1) {
        int lh = (L + 1) / 2;
        int lodd = (2 * lh == L) ? 2 : 1;
        p->c_trid[lh - 2] = 0.0;
        p->a_trid[lh - 1] = 0.0;
        p->c_trid[lh - 1] *= 2.0;
        if (lodd == 1) {
            b_trid[lh - 2] -= p->a_trid[lh - 2];
            b_trid[L - 1]  += p->a_trid[L - 1];
        } else {
            p->a_trid[L - 1] = p->c_trid[lh - 1];
        }
    }

    fill_eigenvalues(M, mbc, 1.0 / (dy * dy), lamy);
    fill_eigenvalues(N, nbc, 1.0 / (dz * dz), lamz);

    double bmax = fabs(b_trid[0]);
    for (int i = 1; i < L; ++i) {
        double ab = fabs(b_trid[i]);
        if (ab > bmax) bmax = ab;
    }
    const double eps = DBL_EPSILON;

    /* Prefactorize all M*N tridiagonal systems with unit stride in line = j + k*M */
    for (int k = 0; k < N; ++k) {
        const double lz = lamz[k];
        for (int j = 0; j < M; ++j) {
            const size_t line = (size_t)j + (size_t)k * (size_t)M;
            const double shift = lamy[j] + lz;
            double ip = 1.0 / (b_trid[0] + shift);
            p->inv_piv[line] = ip;
            p->c_prime[line] = p->c_trid[0] * ip;

            for (int i = 1; i < L - 1; ++i) {
                double den = (b_trid[i] + shift) - p->a_trid[i] * p->c_prime[(size_t)(i - 1) * p->MN_pad + line];
                ip = 1.0 / den;
                p->inv_piv[(size_t)i * p->MN_pad + line] = ip;
                p->c_prime[(size_t)i * p->MN_pad + line] = p->c_trid[i] * ip;
            }
            double denL = (b_trid[L - 1] + shift) - p->a_trid[L - 1] * p->c_prime[(size_t)(L - 2) * p->MN_pad + line];
            if (j == 0 && k == 0 && fabs(denL / bmax) <= 10.0 * eps) {
                denL = bmax;
            }
            p->inv_piv[(size_t)(L - 1) * p->MN_pad + line] = 1.0 / denL;
            p->c_prime[(size_t)(L - 1) * p->MN_pad + line] = 0.0;
        }
    }

    free(b_trid);
    free(lamy);
    free(lamz);

    /* Create FFTW plans (serialized under g_fft_lock) */
    unsigned flags = (g_use_measure ? FFTW_MEASURE : FFTW_ESTIMATE);
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif

    /*
     * Native FFTW3: prefer in-place 2D plan per X-slice when L provides ample
     * OpenMP parallelism (L >= 2*nthreads or single-threaded) — zero thread
     * syncs and each slice stays in L2 cache!
     * Intel oneMKL wrapper (or very flat slab L < 2*nthreads): use 1D separable
     * plans (100% supported by oneMKL's FFTW3 wrapper including periodic r2c!).
     */
    p->use_2d_plan = (!FDS_FFTW_IS_MKL && (nthreads <= 1 || L >= 2 * nthreads)) ? 1 : 0;

    if (p->use_2d_plan) {
        /* C row-major (N, M): slow axis = Z (N, kind kz), fast axis = Y (M, kind ky) */
        p->fwd_2d = fftw_plan_r2r_2d(N, M, p->ft, p->ft, kz_fwd, ky_fwd, flags);
        p->inv_2d = fftw_plan_r2r_2d(N, M, p->ft, p->ft, kz_inv, ky_inv, flags);
        if (!p->fwd_2d || !p->inv_2d) {
            if (p->fwd_2d) { fftw_destroy_plan(p->fwd_2d); p->fwd_2d = NULL; }
            if (p->inv_2d) { fftw_destroy_plan(p->inv_2d); p->inv_2d = NULL; }
            p->use_2d_plan = 0;
        }
    }

    if (!p->use_2d_plan) {
        /* 1D separable plans over contiguous lines (with transposed scratch for Z) */
        int max_dim = (M > N) ? M : N;
        /* Per-thread scratch for MKL r2c complex buffer + Z transpose */
        size_t need_tmp = (size_t)L * p->MN_pad;
        size_t min_cpx  = (size_t)(nthreads > 0 ? nthreads : 1) * (size_t)(max_dim + 4) * 2UL;
        if (need_tmp < min_cpx) need_tmp = min_cpx;
        p->tmp_1d = (double *)fftw_malloc(need_tmp * sizeof(double));
        if (!p->tmp_1d) {
            destroy_plan_contents(p);
            fft_unlock();
            return NULL;
        }
        p->tmp_1d_cap = need_tmp;

        double *scratch_in  = (double *)fftw_malloc((size_t)(max_dim + 4) * sizeof(double));
        fftw_complex *scratch_cpx = (fftw_complex *)fftw_malloc((size_t)(max_dim / 2 + 2) * sizeof(fftw_complex));
        if (!scratch_in || !scratch_cpx) {
            if (scratch_in)  fftw_free(scratch_in);
            if (scratch_cpx) fftw_free(scratch_cpx);
            destroy_plan_contents(p);
            fft_unlock();
            return NULL;
        }

        if (y_r2c) {
            p->fwd_y_1d = fftw_plan_dft_r2c_1d(M, scratch_in, scratch_cpx, flags);
            p->inv_y_1d = fftw_plan_dft_c2r_1d(M, scratch_cpx, scratch_in, flags);
        } else {
            p->fwd_y_1d = fftw_plan_r2r_1d(M, scratch_in, scratch_in, ky_fwd, flags);
            p->inv_y_1d = fftw_plan_r2r_1d(M, scratch_in, scratch_in, ky_inv, flags);
        }

        if (z_r2c) {
            p->fwd_z_1d = fftw_plan_dft_r2c_1d(N, scratch_in, scratch_cpx, flags);
            p->inv_z_1d = fftw_plan_dft_c2r_1d(N, scratch_cpx, scratch_in, flags);
        } else {
            p->fwd_z_1d = fftw_plan_r2r_1d(N, scratch_in, scratch_in, kz_fwd, flags);
            p->inv_z_1d = fftw_plan_r2r_1d(N, scratch_in, scratch_in, kz_inv, flags);
        }

        fftw_free(scratch_in);
        fftw_free(scratch_cpx);

        if (!p->fwd_y_1d || !p->inv_y_1d || !p->fwd_z_1d || !p->inv_z_1d) {
            destroy_plan_contents(p);
            fft_unlock();
            return NULL;
        }
    }

    p->ready = 1;
    fft_unlock();
    return p;
}

static void exec_1d_r2c_to_r2hc(fftw_plan plan, int n, double *line, fftw_complex *cpx) {
    fftw_execute_dft_r2c(plan, line, cpx);
    line[0] = cpx[0][0];
    int half = (n - 1) / 2;
    for (int k = 1; k <= half; ++k) {
        line[k]     = cpx[k][0];
        line[n - k] = cpx[k][1];
    }
    if ((n & 1) == 0) {
        line[n / 2] = cpx[n / 2][0];
    }
}

static void exec_1d_hc2r_from_r2hc(fftw_plan plan, int n, double *line, fftw_complex *cpx) {
    cpx[0][0] = line[0];
    cpx[0][1] = 0.0;
    int half = (n - 1) / 2;
    for (int k = 1; k <= half; ++k) {
        cpx[k][0] = line[k];
        cpx[k][1] = line[n - k];
    }
    if ((n & 1) == 0) {
        cpx[n / 2][0] = line[n / 2];
        cpx[n / 2][1] = 0.0;
    }
    fftw_execute_dft_c2r(plan, cpx, line);
}

/* Separable 2D transform across all L slices using 1D FFTW/MKL plans */
static void run_separable_yz(const FdsFftMeshPlan *p, int forward) {
    const int L = p->L, M = p->M, N = p->N;
    const size_t MN_pad = p->MN_pad;
    double *ft  = p->ft;
    double *tmp = p->tmp_1d;
    const fftw_plan py = forward ? p->fwd_y_1d : p->inv_y_1d;
    const fftw_plan pz = forward ? p->fwd_z_1d : p->inv_z_1d;
    const int y_r2c = p->y_is_r2c;
    const int z_r2c = p->z_is_r2c;

    /* 1. Transform along Y (contiguous lines of length M) */
    const int total_y = L * N;
#ifdef _OPENMP
    const size_t lmn_sep = (size_t)L * (size_t)M * (size_t)N;
#pragma omp parallel if (lmn_sep >= 16384UL)
#endif
    {
        fftw_complex *cpx_local = NULL;
        if (y_r2c) {
            cpx_local = (fftw_complex *)fftw_malloc((size_t)(M / 2 + 2) * sizeof(fftw_complex));
        }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int ik = 0; ik < total_y; ++ik) {
            int i = ik / N;
            int k = ik - i * N;
            double *row = ft + (size_t)i * MN_pad + (size_t)k * (size_t)M;
            if (y_r2c) {
                if (forward) exec_1d_r2c_to_r2hc(py, M, row, cpx_local);
                else         exec_1d_hc2r_from_r2hc(py, M, row, cpx_local);
            } else {
                fftw_execute_r2r(py, row, row);
            }
        }
        if (cpx_local) fftw_free(cpx_local);
    }

    /* 2. Transpose each (M x N) slice -> tmp (N x M) so Z is unit-stride */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (lmn_sep >= 16384UL)
#endif
    for (int i = 0; i < L; ++i) {
        const double *src = ft  + (size_t)i * MN_pad;
        double       *dst = tmp + (size_t)i * MN_pad;
        for (int k0 = 0; k0 < N; k0 += FDS_TRANS_TILE) {
            int kend = (k0 + FDS_TRANS_TILE < N) ? (k0 + FDS_TRANS_TILE) : N;
            for (int j0 = 0; j0 < M; j0 += FDS_TRANS_TILE) {
                int jend = (j0 + FDS_TRANS_TILE < M) ? (j0 + FDS_TRANS_TILE) : M;
                for (int k = k0; k < kend; ++k) {
                    for (int j = j0; j < jend; ++j) {
                        dst[(size_t)j * (size_t)N + (size_t)k] = src[(size_t)k * (size_t)M + (size_t)j];
                    }
                }
            }
        }
    }

    /* 3. Transform along Z (now contiguous lines of length N) */
    const int total_z = L * M;
#ifdef _OPENMP
#pragma omp parallel if (lmn_sep >= 16384UL)
#endif
    {
        fftw_complex *cpx_local = NULL;
        if (z_r2c) {
            cpx_local = (fftw_complex *)fftw_malloc((size_t)(N / 2 + 2) * sizeof(fftw_complex));
        }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int ij = 0; ij < total_z; ++ij) {
            int i = ij / M;
            int j = ij - i * M;
            double *col = tmp + (size_t)i * MN_pad + (size_t)j * (size_t)N;
            if (z_r2c) {
                if (forward) exec_1d_r2c_to_r2hc(pz, N, col, cpx_local);
                else         exec_1d_hc2r_from_r2hc(pz, N, col, cpx_local);
            } else {
                fftw_execute_r2r(pz, col, col);
            }
        }
        if (cpx_local) fftw_free(cpx_local);
    }

    /* 4. Transpose back tmp (N x M) -> ft (M x N) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (lmn_sep >= 16384UL)
#endif
    for (int i = 0; i < L; ++i) {
        const double *src = tmp + (size_t)i * MN_pad;
        double       *dst = ft  + (size_t)i * MN_pad;
        for (int j0 = 0; j0 < M; j0 += FDS_TRANS_TILE) {
            int jend = (j0 + FDS_TRANS_TILE < M) ? (j0 + FDS_TRANS_TILE) : M;
            for (int k0 = 0; k0 < N; k0 += FDS_TRANS_TILE) {
                int kend = (k0 + FDS_TRANS_TILE < N) ? (k0 + FDS_TRANS_TILE) : N;
                for (int j = j0; j < jend; ++j) {
                    for (int k = k0; k < kend; ++k) {
                        dst[(size_t)k * (size_t)M + (size_t)j] = src[(size_t)j * (size_t)N + (size_t)k];
                    }
                }
            }
        }
    }
}

/*
 * Main entry point called from Fortran m_fds_accel.f90 (replaces H3CZSS).
 * Returns 1 if solved via FFTW3/oneMKL, 0 to fall back to Crayfishpak H3CZSS.
 */
int fds_fft_h3czss(
    int slot,
    const double *bdxs, const double *bdxf,
    const double *bdys, const double *bdyf,
    const double *bdzs, const double *bdzf,
    int ldimf, int mdimf,
    double *f,
    double *pertrb,
    const double *save_f,
    const double *h_f)
{
    if (!save_f || !f || !h_f || !pertrb) return 0;

    /* save_f points to SAVE(-3), so SAVE(k) == save_f[k + 3] */
    if (fabs(save_f[1 + 3]) >= 20.0 * DBL_EPSILON) return 0;

    const double dx     = save_f[2 + 3];
    const int    L      = (int)llround(save_f[3 + 3]);
    const int    lp     = (int)llround(save_f[4 + 3]);
    const double dy     = save_f[5 + 3];
    const int    M      = (int)llround(save_f[6 + 3]);
    const int    mp     = (int)llround(save_f[7 + 3]);
    const double dz     = save_f[8 + 3];
    const int    N      = (int)llround(save_f[9 + 3]);
    const int    np     = (int)llround(save_f[10 + 3]);
    const double elmbda = save_f[11 + 3];

    if (L < FDS_FFT_MIN_DIM || M < FDS_FFT_MIN_DIM || N < FDS_FFT_MIN_DIM) return 0;
    if (ldimf < L || mdimf < M) return 0;
    if (lp < 1 || lp > 5 || mp < 1 || mp > 5 || np < 1 || np > 5) return 0;

    FdsFftMeshPlan *p = get_or_create_plan(
        slot, L, M, N, lp - 1, mp - 1, np - 1, dx, dy, dz, elmbda, h_f);
    if (!p) return 0;

    const size_t stride_j = (size_t)ldimf;
    const size_t stride_k = (size_t)ldimf * (size_t)mdimf;
    const double dlyrcp = 1.0 / dy;
    const double twdysq = 2.0 / (dy * dy);
    const double dlzrcp = 1.0 / dz;
    const double twdzsq = 2.0 / (dz * dz);

    /* Step 1: Enter boundary data into F (identical to pois.f90:240-338).
     * NULL boundary pointers denote homogeneous zero BCs (used by FFT preconditioners). */
    if (bdxs) {
        if (lp == 2 || lp == 3) {
            const double fac = 2.0 * p->a_bc0;
            for (int k = 0; k < N; ++k) {
                for (int j = 0; j < M; ++j) {
                    f[(size_t)j * stride_j + (size_t)k * stride_k] -= fac * bdxs[j + k * mdimf];
                }
            }
        } else if (lp == 4 || lp == 5) {
            const double fac = p->a_bc0 * dx;
            for (int k = 0; k < N; ++k) {
                for (int j = 0; j < M; ++j) {
                    f[(size_t)j * stride_j + (size_t)k * stride_k] += fac * bdxs[j + k * mdimf];
                }
            }
        }
    }

    if (bdxf) {
        if (lp == 2 || lp == 5) {
            const double fac = 2.0 * p->c_bcL;
            for (int k = 0; k < N; ++k) {
                for (int j = 0; j < M; ++j) {
                    f[(size_t)(L - 1) + (size_t)j * stride_j + (size_t)k * stride_k] -= fac * bdxf[j + k * mdimf];
                }
            }
        } else if (lp == 3 || lp == 4) {
            const double fac = p->c_bcL * dx;
            for (int k = 0; k < N; ++k) {
                for (int j = 0; j < M; ++j) {
                    f[(size_t)(L - 1) + (size_t)j * stride_j + (size_t)k * stride_k] -= fac * bdxf[j + k * mdimf];
                }
            }
        }
    }

    if (bdys) {
        if (mp == 2 || mp == 3) {
            for (int k = 0; k < N; ++k) {
                double *fk = f + (size_t)k * stride_k;
                const double *bs = bdys + (size_t)k * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fk[i] -= bs[i] * twdysq;
            }
        } else if (mp == 4 || mp == 5) {
            for (int k = 0; k < N; ++k) {
                double *fk = f + (size_t)k * stride_k;
                const double *bs = bdys + (size_t)k * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fk[i] += bs[i] * dlyrcp;
            }
        }
    }

    if (bdyf) {
        if (mp == 2 || mp == 5) {
            const size_t y_hi = (size_t)(M - 1) * stride_j;
            for (int k = 0; k < N; ++k) {
                double *fk = f + y_hi + (size_t)k * stride_k;
                const double *bf = bdyf + (size_t)k * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fk[i] -= bf[i] * twdysq;
            }
        } else if (mp == 3 || mp == 4) {
            const size_t y_hi = (size_t)(M - 1) * stride_j;
            for (int k = 0; k < N; ++k) {
                double *fk = f + y_hi + (size_t)k * stride_k;
                const double *bf = bdyf + (size_t)k * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fk[i] -= bf[i] * dlyrcp;
            }
        }
    }

    if (bdzs) {
        if (np == 2 || np == 3) {
            for (int j = 0; j < M; ++j) {
                double *fj = f + (size_t)j * stride_j;
                const double *bs = bdzs + (size_t)j * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fj[i] -= bs[i] * twdzsq;
            }
        } else if (np == 4 || np == 5) {
            for (int j = 0; j < M; ++j) {
                double *fj = f + (size_t)j * stride_j;
                const double *bs = bdzs + (size_t)j * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fj[i] += bs[i] * dlzrcp;
            }
        }
    }

    if (bdzf) {
        if (np == 2 || np == 5) {
            const size_t z_hi = (size_t)(N - 1) * stride_k;
            for (int j = 0; j < M; ++j) {
                double *fj = f + (size_t)j * stride_j + z_hi;
                const double *bf = bdzf + (size_t)j * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fj[i] -= bf[i] * twdzsq;
            }
        } else if (np == 3 || np == 4) {
            const size_t z_hi = (size_t)(N - 1) * stride_k;
            for (int j = 0; j < M; ++j) {
                double *fj = f + (size_t)j * stride_j + z_hi;
                const double *bf = bdzf + (size_t)j * (size_t)ldimf;
                for (int i = 0; i < L; ++i) fj[i] -= bf[i] * dlzrcp;
            }
        }
    }

    /* Step 2: Singular compatibility shift PERTRB (pois.f90:350-384) */
    double pert = 0.0;
    *pertrb = 0.0;
    if (p->is_singular) {
        double s1 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:s1) schedule(static)
#endif
        for (int k = 0; k < N; ++k) {
            double lk = 0.0;
            for (int j = 0; j < M; ++j) {
                const double *fjk = f + (size_t)j * stride_j + (size_t)k * stride_k;
                for (int i = 0; i < L; ++i) {
                    lk += h_f[i + 1] * fjk[i];
                }
            }
            s1 += lk;
        }
        pert = s1 / (p->sum_h * (double)M * (double)N);
        *pertrb = pert;
    }

    /* Step 3: Cache-tiled transpose F(L, M, N) -> FT(MN_pad, L) with fused -pert */
    double * __restrict__ ft = p->ft;
    const size_t MN     = p->MN;
    const size_t MN_pad = p->MN_pad;

#ifdef _OPENMP
    const size_t lmn    = (size_t)L * MN;
#pragma omp parallel for schedule(static) if (lmn >= 16384UL)
#endif
    for (int k = 0; k < N; ++k) {
        const size_t k_off_f  = (size_t)k * stride_k;
        const size_t k_off_ft = (size_t)k * (size_t)M;
        for (int j0 = 0; j0 < M; j0 += FDS_TRANS_TILE) {
            const int jend = (j0 + FDS_TRANS_TILE < M) ? (j0 + FDS_TRANS_TILE) : M;
            for (int i0 = 0; i0 < L; i0 += FDS_TRANS_TILE) {
                const int iend = (i0 + FDS_TRANS_TILE < L) ? (i0 + FDS_TRANS_TILE) : L;
                for (int j = j0; j < jend; ++j) {
                    const double *src = f + (size_t)j * stride_j + k_off_f;
                    const size_t line = (size_t)j + k_off_ft;
                    for (int i = i0; i < iend; ++i) {
                        ft[(size_t)i * MN_pad + line] = src[i] - pert;
                    }
                }
            }
        }
    }

    /* Step 4: Forward 2D transform in (Y, Z) */
    if (p->use_2d_plan) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (lmn >= 16384UL)
#endif
        for (int i = 0; i < L; ++i) {
            double *slice = ft + (size_t)i * MN_pad;
            fftw_execute_r2r(p->fwd_2d, slice, slice);
        }
    } else {
        run_separable_yz(p, 1);
    }

    /* Step 5: Coalesced L1-tiled SIMD pre-factored Thomas solve along X */
    const double * __restrict__ a_trid  = p->a_trid;
    const double * __restrict__ inv_piv = p->inv_piv;
    const double * __restrict__ c_prime = p->c_prime;
    const double sc = (lp == 1) ? (0.5 * p->scale_yz) : p->scale_yz;
    const int lh = (L + 1) / 2;
    const int lq = (lh - 1) / 2;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (MN >= 256)
#endif
    for (size_t base = 0; base < MN; base += FDS_THOMAS_TILE) {
        const size_t end = (base + FDS_THOMAS_TILE < MN) ? (base + FDS_THOMAS_TILE) : MN;

        /* Exact FSH06S periodic-X pre-fold (pois.f90:1171-1196) */
        if (lp == 1) {
            for (int ii = 1; ii <= lq; ++ii) {
                double * __restrict__ p_i1 = ft + (size_t)(ii - 1) * MN_pad;
                double * __restrict__ p_i2 = ft + (size_t)(2 * lh - ii - 1) * MN_pad;
                double * __restrict__ p_i3 = ft + (size_t)(lh - ii - 1) * MN_pad;
                double * __restrict__ p_i4 = ft + (size_t)(lh + ii - 1) * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t idx = base; idx < end; ++idx) {
                    const double a = p_i1[idx];
                    const double b = p_i2[idx];
                    const double c = p_i3[idx];
                    const double d = p_i4[idx];
                    p_i1[idx] = c - d;
                    p_i3[idx] = a - b;
                    p_i4[idx] = c + d;
                    p_i2[idx] = a + b;
                }
            }
            {
                double * __restrict__ p_lh = ft + (size_t)(lh - 1) * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t idx = base; idx < end; ++idx) {
                    p_lh[idx] *= 2.0;
                }
            }
            if ((L & 1) == 0) {
                double * __restrict__ p_L = ft + (size_t)(L - 1) * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t idx = base; idx < end; ++idx) {
                    p_L[idx] *= 2.0;
                }
            }
            if ((lh & 1) == 0) {
                double * __restrict__ p_h1 = ft + (size_t)(lh / 2 - 1) * MN_pad;
                double * __restrict__ p_h2 = ft + (size_t)((3 * lh) / 2 - 1) * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t idx = base; idx < end; ++idx) {
                    const double t1 = p_h1[idx];
                    const double t2 = p_h2[idx];
                    p_h1[idx] = t1 - t2;
                    p_h2[idx] = t1 + t2;
                }
            }
        }

        /* Forward elimination */
        {
            double * __restrict__       p0  = ft;
            const double * __restrict__ ip0 = inv_piv;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t idx = base; idx < end; ++idx) {
                p0[idx] = (sc * p0[idx]) * ip0[idx];
            }
        }
        for (int i = 1; i < L; ++i) {
            const double ai = a_trid[i];
            double * __restrict__       pi   = ft + (size_t)i * MN_pad;
            const double * __restrict__ pim1 = ft + (size_t)(i - 1) * MN_pad;
            const double * __restrict__ ipi  = inv_piv + (size_t)i * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t idx = base; idx < end; ++idx) {
                pi[idx] = (sc * pi[idx] - ai * pim1[idx]) * ipi[idx];
            }
        }

        /* Backward substitution */
        for (int i = L - 2; i >= 0; --i) {
            double * __restrict__       pi   = ft + (size_t)i * MN_pad;
            const double * __restrict__ pip1 = ft + (size_t)(i + 1) * MN_pad;
            const double * __restrict__ cpi  = c_prime + (size_t)i * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t idx = base; idx < end; ++idx) {
                pi[idx] -= cpi[idx] * pip1[idx];
            }
        }

        /* Exact FSH06S periodic-X post-unfold (pois.f90:1215-1232) */
        if (lp == 1) {
            for (int ii = 1; ii <= lq; ++ii) {
                double * __restrict__ p_i1 = ft + (size_t)(ii - 1) * MN_pad;
                double * __restrict__ p_i2 = ft + (size_t)(2 * lh - ii - 1) * MN_pad;
                double * __restrict__ p_i3 = ft + (size_t)(lh - ii - 1) * MN_pad;
                double * __restrict__ p_i4 = ft + (size_t)(lh + ii - 1) * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t idx = base; idx < end; ++idx) {
                    const double pv = p_i1[idx];
                    const double qv = p_i3[idx];
                    const double rv = p_i4[idx];
                    const double sv = p_i2[idx];
                    p_i1[idx] = sv + qv;
                    p_i3[idx] = rv + pv;
                    p_i4[idx] = rv - pv;
                    p_i2[idx] = sv - qv;
                }
            }
            if ((lh & 1) == 0) {
                double * __restrict__ p_h1 = ft + (size_t)(lh / 2 - 1) * MN_pad;
                double * __restrict__ p_h2 = ft + (size_t)((3 * lh) / 2 - 1) * MN_pad;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t idx = base; idx < end; ++idx) {
                    const double t1 = p_h1[idx];
                    const double t2 = p_h2[idx];
                    p_h1[idx] = t2 + t1;
                    p_h2[idx] = t2 - t1;
                }
            }
        }
    }

    /* Step 6: Inverse 2D transform in (Y, Z) */
    if (p->use_2d_plan) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (lmn >= 16384UL)
#endif
        for (int i = 0; i < L; ++i) {
            double *slice = ft + (size_t)i * MN_pad;
            fftw_execute_r2r(p->inv_2d, slice, slice);
        }
    } else {
        run_separable_yz(p, 0);
    }

    /* Step 7: Singular zero-mean normalization (pois.f90:350-388, ISING==2) */
    double sol_mean = 0.0;
    if (p->is_singular) {
        double s1 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:s1) schedule(static)
#endif
        for (int i = 0; i < L; ++i) {
            const double *slice = ft + (size_t)i * MN_pad;
            double li = 0.0;
            for (size_t idx = 0; idx < MN; ++idx) {
                li += slice[idx];
            }
            s1 += h_f[i + 1] * li;
        }
        sol_mean = s1 / (p->sum_h * (double)M * (double)N);
    }

    /* Step 8: Cache-tiled unpack FT(MN_pad, L) -> F(L, M, N) with fused -sol_mean */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (lmn >= 16384UL)
#endif
    for (int k = 0; k < N; ++k) {
        const size_t k_off_f  = (size_t)k * stride_k;
        const size_t k_off_ft = (size_t)k * (size_t)M;
        for (int j0 = 0; j0 < M; j0 += FDS_TRANS_TILE) {
            const int jend = (j0 + FDS_TRANS_TILE < M) ? (j0 + FDS_TRANS_TILE) : M;
            for (int i0 = 0; i0 < L; i0 += FDS_TRANS_TILE) {
                const int iend = (i0 + FDS_TRANS_TILE < L) ? (i0 + FDS_TRANS_TILE) : L;
                for (int j = j0; j < jend; ++j) {
                    double *dst = f + (size_t)j * stride_j + k_off_f;
                    const size_t line = (size_t)j + k_off_ft;
                    for (int i = i0; i < iend; ++i) {
                        dst[i] = ft[(size_t)i * MN_pad + line] - sol_mean;
                    }
                }
            }
        }
    }

    return 1;
}

int fds_fft_backend_kind(void) {
    fft_lock();
    check_fft_env_locked();
    int enabled = g_backend_enabled;
    fft_unlock();
    if (!enabled) return 0;
#if FDS_FFTW_IS_MKL
    return 2; /* oneMKL FFTW3 C interface */
#else
    return 1; /* Native FFTW3 */
#endif
}

void fds_fft_finalize(int my_rank) {
    fft_lock();
#if !FDS_FFTW_IS_MKL
    if (my_rank == 0 && g_use_measure && g_wisdom_path[0] != '\0') {
        char tmp_path[1088];
        snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", g_wisdom_path);
        if (fftw_export_wisdom_to_filename(tmp_path) != 0) {
            (void)rename(tmp_path, g_wisdom_path);
        }
    }
#else
    (void)my_rank;
#endif
    for (int s = 0; s < g_plans_cap; ++s) {
        if (g_plans[s]) {
            destroy_plan_contents(g_plans[s]);
            free(g_plans[s]);
            g_plans[s] = NULL;
        }
    }
    free(g_plans);
    g_plans = NULL;
    g_plans_cap = 0;
    fft_unlock();
}

#else /* !FDS_HAS_FFTW_API */

int fds_fft_h3czss(
    int slot,
    const double *bdxs, const double *bdxf,
    const double *bdys, const double *bdyf,
    const double *bdzs, const double *bdzf,
    int ldimf, int mdimf,
    double *f,
    double *pertrb,
    const double *save_f,
    const double *h_f)
{
    (void)slot; (void)bdxs; (void)bdxf; (void)bdys; (void)bdyf;
    (void)bdzs; (void)bdzf; (void)ldimf; (void)mdimf;
    (void)f; (void)pertrb; (void)save_f; (void)h_f;
    return 0;
}

int fds_fft_backend_kind(void) {
    return 0;
}

void fds_fft_finalize(int my_rank) {
    (void)my_rank;
}

#endif /* FDS_HAS_FFTW_API */
