/*
 * Source/fds_cpu_geom_pres.c
 *
 * Portable Cross-Platform (Windows / Linux / macOS) CPU GEOM (CC_IBM)
 * Pressure Solvers for FDS ULMAT & UGLMAT in pure C99 + OpenMP.
 *
 * Zero Apple / Metal / Accelerate / external LAPACK dependencies.
 *
 * Two selectable preconditioners inside exact FP64 Flexible PCG (FPCG, m=4):
 *   1. fp32_amg : Multi-level FP32 Smoothed-Aggregation AMG (SA-AMG) with
 *                 symmetric L1-block Gauss-Seidel smoothers + exact FP64 dense
 *                 pivoted LDLT coarsest-grid solve (handles SPD and singular
 *                 zero-mean Neumann modes automatically).
 *   2. fft_pcg  : Symmetric Multiplicative Schwarz combining FP64 symmetric
 *                 Gauss-Seidel on cut-cell / perturbed rows & neighbors with
 *                 exact FP64 Cartesian bulk solve via fds_fft_backend.c
 *                 (fds_fft_h3czss, reusing cached FFTW3/oneMKL plans), with
 *                 automatic clean fallback to fp32_amg if a zone is ineligible.
 *
 * Runtime environment variables:
 *   FDS_CPU_GEOM_SOLVER     = off | fp32_amg | fft_pcg   (default: off)
 *   FDS_CPU_GEOM_STATS      = 0 | 1                      (default: 0)
 *   FDS_CPU_GEOM_TOL        = <double>                   (default: 1e-12)
 *   FDS_CPU_GEOM_MAXIT      = <int>                      (default: 400)
 *   FDS_CPU_GEOM_VCYCLES    = 1 | 2                      (default: 1)
 *   FDS_CPU_GEOM_SWEEPS     = 1 | 2                      (default: 1)
 *   FDS_CPU_GEOM_FFT_RINGS  = 1 | 2                      (default: 1)
 *   FDS_CPU_GEOM_FFT_SWEEPS = 1 | 2                      (default: 1)
 */

#include <ctype.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

/* Exported from Source/fds_fft_backend.c */
extern int fds_fft_h3czss(
    int slot,
    const double *bdxs, const double *bdxf,
    const double *bdys, const double *bdyf,
    const double *bdzs, const double *bdzf,
    int ldimf, int mdimf,
    double *f,
    double *pertrb,
    const double *save_f,
    const double *h_f);
extern int fds_fft_backend_kind(void);

#define CPU_GEOM_SOLVER_OFF      0
#define CPU_GEOM_SOLVER_FP32_AMG 1
#define CPU_GEOM_SOLVER_FFT_PCG  2

#define CSR_FLAG_UPPER_TRI       1
#define CSR_FLAG_ONE_BASED       2
#define CSR_FLAG_SINGULAR        4

#define MAX_AMG_LEVELS           12
#define AMG_COARSE_STOP_N        128
#define AMG_COARSE_DIRECT_MAX_N  256
#define FPCG_TRUNC_M             4
#define OMP_MIN_N_SPMV           16384
#define OMP_MIN_N_VEC            16384
#define OMP_MIN_N_SMOOTH         24576

/* ============================================================================
 * Cross-Platform Mutex, Timer, and String Helpers
 * ============================================================================ */

#ifdef _WIN32
static INIT_ONCE g_lock_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_cpu_geom_lock;
static BOOL CALLBACK init_geom_lock_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_cpu_geom_lock);
    return TRUE;
}
static void geom_lock(void) {
    InitOnceExecuteOnce(&g_lock_once, init_geom_lock_cb, NULL, NULL);
    EnterCriticalSection(&g_cpu_geom_lock);
}
static void geom_unlock(void) {
    LeaveCriticalSection(&g_cpu_geom_lock);
}
#else
static pthread_mutex_t g_cpu_geom_lock = PTHREAD_MUTEX_INITIALIZER;
static void geom_lock(void)   { pthread_mutex_lock(&g_cpu_geom_lock); }
static void geom_unlock(void) { pthread_mutex_unlock(&g_cpu_geom_lock); }
#endif

static double now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#elif defined(_WIN32)
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (freq.QuadPart > 0) ? ((double)cnt.QuadPart / (double)freq.QuadPart) : 0.0;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static int ascii_strcasecmp(const char *a, const char *b) {
    while (*a && *b) {
        int ca = tolower((unsigned char)*a);
        int cb = tolower((unsigned char)*b);
        if (ca != cb) return ca - cb;
        ++a;
        ++b;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

/* ============================================================================
 * Runtime Configuration (Environment Variables)
 * ============================================================================ */

static int    g_env_ready       = 0;
static int    g_solver_mode     = CPU_GEOM_SOLVER_FFT_PCG;
static int    g_stats           = 0;
static double g_tol             = 1.0e-12;
static int    g_max_iter        = 400;
static int    g_vcycles         = 1;
static int    g_amg_sweeps      = 1;
static int    g_fft_rings       = 1;
static int    g_fft_sweeps      = 1;

static void resolve_env_locked(void) {
    if (g_env_ready) return;
    g_env_ready = 1;

    const char *s = getenv("FDS_CPU_GEOM_SOLVER");
    if (s && s[0] != '\0') {
        if (ascii_strcasecmp(s, "off") == 0 || ascii_strcasecmp(s, "none") == 0 ||
            ascii_strcasecmp(s, "hypre") == 0 || strcmp(s, "0") == 0) {
            g_solver_mode = CPU_GEOM_SOLVER_OFF;
        } else if (ascii_strcasecmp(s, "fp32_amg") == 0 || ascii_strcasecmp(s, "amg") == 0 ||
                   strcmp(s, "1") == 0) {
            g_solver_mode = CPU_GEOM_SOLVER_FP32_AMG;
        } else if (ascii_strcasecmp(s, "fft_pcg") == 0 || ascii_strcasecmp(s, "fft") == 0 ||
                   ascii_strcasecmp(s, "fft_schwarz") == 0 || ascii_strcasecmp(s, "auto") == 0 ||
                   strcmp(s, "2") == 0) {
            g_solver_mode = CPU_GEOM_SOLVER_FFT_PCG;
        }
    } else {
        g_solver_mode = CPU_GEOM_SOLVER_FFT_PCG;
    }

    const char *st = getenv("FDS_CPU_GEOM_STATS");
    if (st && st[0] != '\0') {
        g_stats = (atoi(st) != 0) ? 1 : 0;
    }

    const char *tl = getenv("FDS_CPU_GEOM_TOL");
    if (tl && atof(tl) > 0.0) {
        g_tol = atof(tl);
    }

    const char *mi = getenv("FDS_CPU_GEOM_MAXIT");
    if (mi && atoi(mi) >= 10) {
        g_max_iter = atoi(mi);
    }

    const char *vc = getenv("FDS_CPU_GEOM_VCYCLES");
    if (vc && atoi(vc) >= 1 && atoi(vc) <= 2) {
        g_vcycles = atoi(vc);
    }

    const char *sw = getenv("FDS_CPU_GEOM_SWEEPS");
    if (sw && atoi(sw) >= 1 && atoi(sw) <= 3) {
        g_amg_sweeps = atoi(sw);
    }

    const char *fr = getenv("FDS_CPU_GEOM_FFT_RINGS");
    if (fr && atoi(fr) >= 1 && atoi(fr) <= 3) {
        g_fft_rings = atoi(fr);
    }

    const char *fs = getenv("FDS_CPU_GEOM_FFT_SWEEPS");
    if (fs && atoi(fs) >= 1 && atoi(fs) <= 3) {
        g_fft_sweeps = atoi(fs);
    }
}

int fds_cpu_geom_get_solver_mode(void) {
    if (!g_env_ready) {
        geom_lock();
        resolve_env_locked();
        geom_unlock();
    }
    return g_solver_mode;
}

/* ============================================================================
 * Host FP64 CSR Utilities (Canonical Expansion, Sort, Transpose, MatMul, Drop)
 * ============================================================================ */

typedef struct {
    int n;
    int m;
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

/* Insertion sort for a single CSR row (typical row length 7..27) */
static void sort_csr_row(int *cols, double *vals, int len) {
    for (int i = 1; i < len; ++i) {
        int c = cols[i];
        double v = vals[i];
        int j = i - 1;
        while (j >= 0 && cols[j] > c) {
            cols[j + 1] = cols[j];
            vals[j + 1] = vals[j];
            --j;
        }
        cols[j + 1] = c;
        vals[j + 1] = v;
    }
}

/* Sort all rows by column index, merge duplicates, ensure explicit diagonal slot */
static int host_csr_canonicalize_square(HostCSR *A, int **out_diag_pos) {
    int n = A->n;
    if (n <= 0 || !A->row_ptr) return 0;

    int *new_rp = (int *)calloc((size_t)(n + 1), sizeof(int));
    int *new_ci = (int *)malloc((size_t)(A->nnz + n > 0 ? A->nnz + n : 1) * sizeof(int));
    double *new_v = (double *)malloc((size_t)(A->nnz + n > 0 ? A->nnz + n : 1) * sizeof(double));
    int *dpos = (int *)malloc((size_t)n * sizeof(int));
    if (!new_rp || !new_ci || !new_v || !dpos) {
        free(new_rp); free(new_ci); free(new_v); free(dpos);
        return 0;
    }

    int out = 0;
    for (int i = 0; i < n; ++i) {
        int s = A->row_ptr[i];
        int e = A->row_ptr[i + 1];
        int len = e - s;
        if (len > 1) {
            sort_csr_row(A->col_idx + s, A->val + s, len);
        }
        int has_diag = 0;
        int row_start = out;
        for (int k = s; k < e; ) {
            int c = A->col_idx[k];
            double v = A->val[k];
            ++k;
            while (k < e && A->col_idx[k] == c) {
                v += A->val[k];
                ++k;
            }
            if (c == i) {
                has_diag = 1;
                dpos[i] = out;
                new_ci[out] = c;
                new_v[out] = v;
                ++out;
            } else if (v != 0.0) {
                new_ci[out] = c;
                new_v[out] = v;
                ++out;
            }
        }
        if (!has_diag) {
            /* Insert explicit 0 diagonal in sorted position */
            int ins = out;
            while (ins > row_start && new_ci[ins - 1] > i) {
                new_ci[ins] = new_ci[ins - 1];
                new_v[ins] = new_v[ins - 1];
                --ins;
            }
            new_ci[ins] = i;
            new_v[ins] = 0.0;
            dpos[i] = ins;
            ++out;
        }
        new_rp[i + 1] = out;
    }

    free(A->row_ptr);
    free(A->col_idx);
    free(A->val);
    A->row_ptr = new_rp;
    A->col_idx = new_ci;
    A->val = new_v;
    A->nnz = out;
    if (out_diag_pos) *out_diag_pos = dpos;
    else free(dpos);
    return 1;
}

/* Expand upper-triangular or full CSR (0- or 1-based) into canonical full 0-based symmetric CSR */
static int host_csr_expand_input(
    int n, int csr_flags,
    const int *rp_in, const int *ci_in, const double *val_in,
    HostCSR *out_A, int **out_diag_pos)
{
    memset(out_A, 0, sizeof(*out_A));
    if (n <= 0 || !rp_in || !ci_in || !val_in) return 0;

    const int is_upper = (csr_flags & CSR_FLAG_UPPER_TRI) ? 1 : 0;
    const int base     = (csr_flags & CSR_FLAG_ONE_BASED) ? 1 : 0;

    int *cnt = (int *)calloc((size_t)n, sizeof(int));
    if (!cnt) return 0;

    int64_t total_nnz = 0;
    for (int i = 0; i < n; ++i) {
        int s = rp_in[i] - base;
        int e = rp_in[i + 1] - base;
        if (s < 0 || e < s) { free(cnt); return 0; }
        for (int k = s; k < e; ++k) {
            int j = ci_in[k] - base;
            double v = val_in[k];
            if (j < 0 || j >= n || !isfinite(v)) { free(cnt); return 0; }
            if (is_upper) {
                if (j < i) continue;
                cnt[i]++;
                total_nnz++;
                if (j > i) {
                    cnt[j]++;
                    total_nnz++;
                }
            } else {
                cnt[i]++;
                total_nnz++;
            }
        }
    }

    if (total_nnz <= 0 || total_nnz > (int64_t)INT_MAX - (int64_t)n) {
        free(cnt);
        return 0;
    }

    int *rp = (int *)calloc((size_t)(n + 1), sizeof(int));
    int *pos = (int *)malloc((size_t)n * sizeof(int));
    int *ci = (int *)malloc((size_t)total_nnz * sizeof(int));
    double *val = (double *)malloc((size_t)total_nnz * sizeof(double));
    if (!rp || !pos || !ci || !val) {
        free(cnt); free(rp); free(pos); free(ci); free(val);
        return 0;
    }

    for (int i = 0; i < n; ++i) rp[i + 1] = rp[i] + cnt[i];
    memcpy(pos, rp, (size_t)n * sizeof(int));
    free(cnt);

    for (int i = 0; i < n; ++i) {
        int s = rp_in[i] - base;
        int e = rp_in[i + 1] - base;
        for (int k = s; k < e; ++k) {
            int j = ci_in[k] - base;
            double v = val_in[k];
            if (is_upper) {
                if (j < i) continue;
                int p1 = pos[i]++;
                ci[p1] = j;
                val[p1] = v;
                if (j > i) {
                    int p2 = pos[j]++;
                    ci[p2] = i;
                    val[p2] = v;
                }
            } else {
                int p1 = pos[i]++;
                ci[p1] = j;
                val[p1] = v;
            }
        }
    }
    free(pos);

    out_A->n = n;
    out_A->m = n;
    out_A->nnz = (int)total_nnz;
    out_A->row_ptr = rp;
    out_A->col_idx = ci;
    out_A->val = val;

    if (!host_csr_canonicalize_square(out_A, out_diag_pos)) {
        host_csr_free(out_A);
        return 0;
    }
    return 1;
}

static HostCSR host_csr_transpose(const HostCSR *A) {
    HostCSR B;
    memset(&B, 0, sizeof(B));
    B.n = A->m;
    B.m = A->n;
    B.nnz = A->nnz;
    B.row_ptr = (int *)calloc((size_t)(B.n + 1), sizeof(int));
    B.col_idx = (int *)malloc((size_t)(B.nnz > 0 ? B.nnz : 1) * sizeof(int));
    B.val     = (double *)malloc((size_t)(B.nnz > 0 ? B.nnz : 1) * sizeof(double));
    int *pos  = (int *)malloc((size_t)(B.n > 0 ? B.n : 1) * sizeof(int));
    if (!B.row_ptr || !B.col_idx || !B.val || !pos) {
        free(pos);
        host_csr_free(&B);
        return B;
    }
    for (int k = 0; k < A->nnz; ++k) B.row_ptr[A->col_idx[k] + 1]++;
    for (int i = 0; i < B.n; ++i) B.row_ptr[i + 1] += B.row_ptr[i];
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

static HostCSR host_csr_matmul(const HostCSR *A, const HostCSR *B, double drop_tol) {
    HostCSR C;
    memset(&C, 0, sizeof(C));
    C.n = A->n;
    C.m = B->m;

    int *marker   = (int *)malloc((size_t)(C.m > 0 ? C.m : 1) * sizeof(int));
    int *row_cnts = (int *)calloc((size_t)(C.n + 1), sizeof(int));
    if (!marker || !row_cnts) {
        free(marker); free(row_cnts);
        return C;
    }
    for (int j = 0; j < C.m; ++j) marker[j] = -1;

    int64_t total_nnz = 0;
    for (int i = 0; i < A->n; ++i) {
        int rc = 0;
        for (int ka = A->row_ptr[i]; ka < A->row_ptr[i + 1]; ++ka) {
            int jb = A->col_idx[ka];
            for (int kb = B->row_ptr[jb]; kb < B->row_ptr[jb + 1]; ++kb) {
                int jc = B->col_idx[kb];
                if (marker[jc] != i) {
                    marker[jc] = i;
                    rc++;
                }
            }
        }
        row_cnts[i + 1] = rc;
        total_nnz += (int64_t)rc;
    }
    free(row_cnts);
    if (total_nnz > (int64_t)INT_MAX) {
        free(marker);
        return C;
    }

    int *new_rp    = (int *)calloc((size_t)(C.n + 1), sizeof(int));
    int *tmp_col   = (int *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int));
    double *tmp_v  = (double *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(double));
    double *acc    = (double *)calloc((size_t)(C.m > 0 ? C.m : 1), sizeof(double));
    int *col_list  = (int *)malloc((size_t)(C.m > 0 ? C.m : 1) * sizeof(int));
    if (!new_rp || !tmp_col || !tmp_v || !acc || !col_list) {
        free(marker); free(new_rp); free(tmp_col); free(tmp_v); free(acc); free(col_list);
        return C;
    }
    for (int j = 0; j < C.m; ++j) marker[j] = -1;

    int64_t out_nnz = 0;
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
                tmp_v[out_nnz] = v;
                out_nnz++;
            }
        }
        new_rp[i + 1] = (int)out_nnz;
    }

    C.row_ptr = new_rp;
    C.col_idx = tmp_col;
    C.val     = tmp_v;
    C.nnz     = (int)out_nnz;
    free(marker);
    free(acc);
    free(col_list);
    return C;
}

/* Symmetric relative-threshold dropping with diagonal lumping (preserves symmetry & A*1 = 0) */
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
    A->row_ptr = new_rp;
    A->col_idx = new_ci;
    A->val     = new_val;
    A->nnz     = out;
}

static double estimate_lambda_max(const HostCSR *A, const double *dinv) {
    int n = A->n;
    if (n <= 0) return 2.0;
    double *v = (double *)malloc((size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    if (!v || !w) { free(v); free(w); return 2.0; }

    double nrm = 0.0;
    for (int i = 0; i < n; ++i) {
        uint32_t h = (uint32_t)(i + 1) * 2654435761u;
        h ^= (h >> 16);
        v[i] = ((double)(h & 0xFFFFu) / 32768.0) - 1.0;
        nrm += v[i] * v[i];
    }
    nrm = sqrt(nrm);
    if (nrm > 0.0) {
        double inv = 1.0 / nrm;
        for (int i = 0; i < n; ++i) v[i] *= inv;
    }

    double lam = 1.8;
    for (int it = 0; it < 16; ++it) {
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
        lam = nrm_w;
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

static HostCSR build_p0_from_agg(int n, int n_agg, const int *agg) {
    HostCSR P0;
    memset(&P0, 0, sizeof(P0));
    P0.n = n;
    P0.m = n_agg;
    P0.row_ptr = (int *)calloc((size_t)(n + 1), sizeof(int));
    if (!P0.row_ptr) return P0;
    int nnz = 0;
    for (int i = 0; i < n; ++i) {
        if (agg[i] >= 0) nnz++;
        P0.row_ptr[i + 1] = nnz;
    }
    P0.nnz = nnz;
    P0.col_idx = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    P0.val     = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    if (!P0.col_idx || !P0.val) { host_csr_free(&P0); return P0; }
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

static HostCSR build_smoothed_prolongator(const HostCSR *A, const double *dinv,
                                          const HostCSR *P0, double omega)
{
    HostCSR AP0 = host_csr_matmul(A, P0, 0.0);
    HostCSR P;
    memset(&P, 0, sizeof(P));
    if (!AP0.row_ptr) return P;

    P.n = P0->n;
    P.m = P0->m;
    P.row_ptr = (int *)calloc((size_t)(P.n + 1), sizeof(int));
    int max_nnz = P0->nnz + AP0.nnz;
    P.col_idx = (int *)malloc((size_t)(max_nnz > 0 ? max_nnz : 1) * sizeof(int));
    P.val     = (double *)malloc((size_t)(max_nnz > 0 ? max_nnz : 1) * sizeof(double));
    if (!P.row_ptr || !P.col_idx || !P.val) {
        host_csr_free(&AP0);
        host_csr_free(&P);
        return P;
    }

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

static int build_sa_aggregates(const HostCSR *A, const double *diag, double theta, int *agg) {
    int n = A->n;
    for (int i = 0; i < n; ++i) agg[i] = -1;

    uint8_t *is_iso = (uint8_t *)calloc((size_t)n, 1);
    int *agg_copy = (int *)malloc((size_t)n * sizeof(int));
    if (!is_iso || !agg_copy) {
        free(is_iso); free(agg_copy);
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int off = 0;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            if (A->col_idx[k] != i && fabs(A->val[k]) > 1.0e-30) { off = 1; break; }
        }
        if (!off) is_iso[i] = 1;
    }

    int n_agg = 0;
    /* Pass 1: root aggregates from nodes with all strongly connected neighbors free */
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

    /* Pass 2: attach remaining nodes to strongest aggregated neighbor */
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

    /* Pass 3: sweep leftover unaggregated non-isolated nodes */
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
    free(agg_copy);
    return n_agg;
}

/* ============================================================================
 * Pure C99 FP64 Dense Complete-Pivoting LDLT Coarse Solver (SPD & SPSD safe!)
 * ============================================================================ */

typedef struct {
    int ready;
    int n;
    int rank;
    int zero_mean;
    int *perm;      /* [n] */
    double *L;      /* [n * n] row-major unit lower triangular */
    double *inv_d;  /* [n] */
    double *tmp;    /* [n] */
} CoarseLDLT;

static void coarse_ldlt_free(CoarseLDLT *C) {
    if (!C) return;
    free(C->perm);
    free(C->L);
    free(C->inv_d);
    free(C->tmp);
    memset(C, 0, sizeof(*C));
}

static int coarse_ldlt_factor(CoarseLDLT *C, const HostCSR *A, double inv_scale) {
    memset(C, 0, sizeof(*C));
    int n = A->n;
    if (n <= 0 || n > AMG_COARSE_DIRECT_MAX_N) return 0;

    size_t nn = (size_t)n * (size_t)n;
    double *M = (double *)calloc(nn, sizeof(double));
    C->L      = (double *)calloc(nn, sizeof(double));
    C->perm   = (int *)malloc((size_t)n * sizeof(int));
    C->inv_d  = (double *)calloc((size_t)n, sizeof(double));
    C->tmp    = (double *)calloc((size_t)n, sizeof(double));
    if (!M || !C->L || !C->perm || !C->inv_d || !C->tmp) {
        free(M);
        coarse_ldlt_free(C);
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        C->perm[i] = i;
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int j = A->col_idx[k];
            M[(size_t)i * (size_t)n + (size_t)j] += A->val[k] * inv_scale;
        }
    }

    /* Exact symmetrization and check for constant nullspace A*1 == 0 */
    double max_diag = 0.0;
    double max_row_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = M[(size_t)i * (size_t)n + (size_t)i];
        if (d > max_diag) max_diag = d;
        for (int j = i + 1; j < n; ++j) {
            double avg = 0.5 * (M[(size_t)i * (size_t)n + (size_t)j] +
                                M[(size_t)j * (size_t)n + (size_t)i]);
            M[(size_t)i * (size_t)n + (size_t)j] = avg;
            M[(size_t)j * (size_t)n + (size_t)i] = avg;
        }
    }
    if (max_diag <= 1.0e-300) {
        free(M);
        coarse_ldlt_free(C);
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        double rs = 0.0;
        for (int j = 0; j < n; ++j) rs += M[(size_t)i * (size_t)n + (size_t)j];
        if (fabs(rs) > max_row_sum) max_row_sum = fabs(rs);
    }

    const double piv_tol = 1.0e-12 * max_diag;
    int rank = 0;

    /* Complete diagonal pivoting: P * A * P^T = L * D * L^T */
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double best = M[(size_t)k * (size_t)n + (size_t)k];
        for (int i = k + 1; i < n; ++i) {
            double di = M[(size_t)i * (size_t)n + (size_t)i];
            if (di > best) {
                best = di;
                piv = i;
            }
        }
        if (best <= piv_tol) {
            break; /* Remaining Schur complement is in the numerical nullspace */
        }

        if (piv != k) {
            int tp = C->perm[k]; C->perm[k] = C->perm[piv]; C->perm[piv] = tp;
            /* Swap rows k and piv of M (cols k..n-1) */
            for (int j = k; j < n; ++j) {
                double t = M[(size_t)k * (size_t)n + (size_t)j];
                M[(size_t)k * (size_t)n + (size_t)j] = M[(size_t)piv * (size_t)n + (size_t)j];
                M[(size_t)piv * (size_t)n + (size_t)j] = t;
            }
            /* Swap cols k and piv of M (rows k..n-1) */
            for (int i = k; i < n; ++i) {
                double t = M[(size_t)i * (size_t)n + (size_t)k];
                M[(size_t)i * (size_t)n + (size_t)k] = M[(size_t)i * (size_t)n + (size_t)piv];
                M[(size_t)i * (size_t)n + (size_t)piv] = t;
            }
            /* Swap already-computed rows k and piv of L (cols 0..k-1) */
            for (int j = 0; j < k; ++j) {
                double t = C->L[(size_t)k * (size_t)n + (size_t)j];
                C->L[(size_t)k * (size_t)n + (size_t)j] = C->L[(size_t)piv * (size_t)n + (size_t)j];
                C->L[(size_t)piv * (size_t)n + (size_t)j] = t;
            }
        }

        double dk = M[(size_t)k * (size_t)n + (size_t)k];
        double inv_dk = 1.0 / dk;
        C->inv_d[k] = inv_dk;
        C->L[(size_t)k * (size_t)n + (size_t)k] = 1.0;

        for (int i = k + 1; i < n; ++i) {
            double lik = M[(size_t)i * (size_t)n + (size_t)k] * inv_dk;
            C->L[(size_t)i * (size_t)n + (size_t)k] = lik;
        }
        for (int i = k + 1; i < n; ++i) {
            double mik = M[(size_t)i * (size_t)n + (size_t)k];
            double *Mi = M + (size_t)i * (size_t)n;
            for (int j = k + 1; j <= i; ++j) {
                Mi[j] -= mik * C->L[(size_t)j * (size_t)n + (size_t)k];
            }
        }
        for (int i = k + 1; i < n; ++i) {
            for (int j = k + 1; j < i; ++j) {
                M[(size_t)j * (size_t)n + (size_t)i] = M[(size_t)i * (size_t)n + (size_t)j];
            }
        }
        rank++;
    }

    free(M);
    C->n = n;
    C->rank = rank;
    C->zero_mean = (rank < n && max_row_sum < 1.0e-8 * max_diag) ? 1 : 0;
    C->ready = (rank > 0) ? 1 : 0;
    return C->ready;
}

static void coarse_ldlt_solve(const CoarseLDLT *C, const float *b, float *x) {
    const int n = C->n;
    const int r = C->rank;
    double *y = C->tmp;

    double b_mean = 0.0;
    if (C->zero_mean) {
        for (int i = 0; i < n; ++i) b_mean += (double)b[i];
        b_mean /= (double)n;
    }

    for (int k = 0; k < r; ++k) {
        y[k] = (double)b[C->perm[k]] - b_mean;
    }

    /* Forward solve L_{11} * z = y */
    for (int k = 0; k < r; ++k) {
        double sum = y[k];
        const double *Lk = C->L + (size_t)k * (size_t)n;
        for (int j = 0; j < k; ++j) {
            sum -= Lk[j] * y[j];
        }
        y[k] = sum;
    }

    /* Diagonal solve D_r^{-1} */
    for (int k = 0; k < r; ++k) {
        y[k] *= C->inv_d[k];
    }

    /* Backward solve L_{11}^T * u = y */
    for (int k = r - 1; k >= 0; --k) {
        double uk = y[k];
        for (int i = k + 1; i < r; ++i) {
            uk -= C->L[(size_t)i * (size_t)n + (size_t)k] * y[i];
        }
        y[k] = uk;
    }

    for (int k = 0; k < r; ++k) x[C->perm[k]] = (float)y[k];
    for (int k = r; k < n; ++k) x[C->perm[k]] = 0.0f;

    if (C->zero_mean) {
        double x_mean = 0.0;
        for (int i = 0; i < n; ++i) x_mean += (double)x[i];
        x_mean /= (double)n;
        for (int i = 0; i < n; ++i) x[i] = (float)((double)x[i] - x_mean);
    }
}

/* ============================================================================
 * Solver Data Structures (AMG Levels & Per-(NM, IPZ) Slot Cache)
 * ============================================================================ */

typedef struct {
    int n;
    int nnz;
    float scale_a;

    /* FP32 CSR matrix A_l */
    int   *rp;
    int   *ci;
    float *val;
    int   *diag_pos;
    float *dinv;
    float *dinv_l1;
    int    n_blocks;
    int   *blk_bounds;

    /* Prolongator P_l (n x n_c) and Restrictor R_l = P_l^T (n_c x n) */
    int    n_c;
    int    p_nnz;
    int    r_nnz;
    int   *p_rp;
    int   *p_ci;
    float *p_v;
    int   *r_rp;
    int   *r_ci;
    float *r_v;

    /* Working vectors */
    float *b;
    float *x;
    float *r;
    float *dx;

    int is_coarse;
    CoarseLDLT coarse_ldlt;
} MGLevelCPU;

typedef struct {
    int ready;
    int requested_mode;
    int active_mode;   /* CPU_GEOM_SOLVER_FP32_AMG or CPU_GEOM_SOLVER_FFT_PCG */
    int fft_fell_back;
    int is_ulmat;
    int slot_id;
    int n;
    int nnz;
    int negated;
    int is_singular;
    int gauge_row;

    /* Exact FP64 Level-0 CSR (canonical symmetric, positive diagonal) */
    int    *rp64;
    int    *ci64;
    double *val64;
    int    *diag_pos64;
    double *dinv64;

    /* Active rows for singular zero-mean projection */
    int    *active_rows;
    int     n_active;

    /* Persistent FP64 warm-start & Flexible PCG workspace */
    double *x_prev;
    double *rhs64;
    double *r64;
    double *z64;
    double *Ap64;
    double *p_hist[FPCG_TRUNC_M];
    double *Ap_hist[FPCG_TRUNC_M];
    double  pAp_hist[FPCG_TRUNC_M];

    /* Solver A: FP32 SA-AMG hierarchy */
    int n_levels;
    MGLevelCPU lvl[MAX_AMG_LEVELS];

    /* Solver B: FFT-Preconditioned Symmetric Schwarz (FP64) */
    int has_fft_pc;
    int fft_slot;
    int fft_L, fft_M, fft_N;
    int fft_lbc, fft_mbc, fft_nbc;
    int fft_pinned_neumann;
    int fft_has_split_cells;
    double fft_save[15];
    double *fft_h;            /* [L + 2] stretching along axis 0 */
    int    *fft_row_to_cell;  /* [n] cell index in L*M*N or -1 */
    double *fft_inv_vol;      /* [n] 1.0 / (dx_i * dy_j * dz_k) */
    double *fft_grid64;       /* [L * M * N] */
    double *fft_r1_64;        /* [n] post-presmooth residual */

    /* Cut-cell & neighbor Schwarz patch */
    int  n_patch;
    int *patch_rows;          /* [n_patch] sorted row indices */
    int  n_touch;
    int *touch_rows;          /* [n_touch] rows touched by A * z_patch */
    int  n_pblocks;
    int *pblk_bounds;         /* [n_pblocks + 1] indices into patch_rows */
    int *row_to_pblk;         /* [n] block ID (0..n_pblocks-1) or -1 */
    double *patch_dinv_l1;    /* [n_patch] */
    double *patch_res;        /* [n_patch] */
    double *patch_dz;         /* [n] */

    /* Telemetry */
    double setup_sec;
    double solve_sec;
    double precond_sec;
    double spmv_sec;
    long   solve_calls;
    long   total_iters;
    double max_rel_res;
} CpuGeomSlot;

static CpuGeomSlot **g_slots = NULL;
static int g_slot_cap = 0;

static void free_mg_level(MGLevelCPU *L) {
    if (!L) return;
    free(L->rp); free(L->ci); free(L->val); free(L->diag_pos);
    free(L->dinv); free(L->dinv_l1); free(L->blk_bounds);
    free(L->p_rp); free(L->p_ci); free(L->p_v);
    free(L->r_rp); free(L->r_ci); free(L->r_v);
    free(L->b); free(L->x); free(L->r); free(L->dx);
    coarse_ldlt_free(&L->coarse_ldlt);
    memset(L, 0, sizeof(*L));
}

static void print_slot_stats(const CpuGeomSlot *s) {
    if (!g_stats || !s || s->solve_calls <= 0) return;
    const char *mname = (s->active_mode == CPU_GEOM_SOLVER_FFT_PCG)
                        ? "fft_pcg"
                        : (s->fft_fell_back ? "fp32_amg(fft_fallback)" : "fp32_amg");
    fprintf(stderr,
            " [CPU_GEOM_PRES slot=%d %s %s n=%d] setup=%.1fms calls=%ld avg_it=%.2f solve=%.3fs (precond=%.3fs spmv=%.3fs, %.3fms/call) max_res=%.2e\n",
            s->slot_id, s->is_ulmat ? "ULMAT" : "UGLMAT", mname, s->n,
            s->setup_sec * 1e3, s->solve_calls,
            (double)s->total_iters / (double)s->solve_calls,
            s->solve_sec, s->precond_sec, s->spmv_sec,
            (s->solve_sec * 1e3) / (double)s->solve_calls, s->max_rel_res);
}

static void free_cpu_geom_slot(CpuGeomSlot *s) {
    if (!s) return;
    print_slot_stats(s);
    free(s->rp64); free(s->ci64); free(s->val64); free(s->diag_pos64); free(s->dinv64);
    free(s->active_rows);
    free(s->x_prev); free(s->rhs64); free(s->r64); free(s->z64); free(s->Ap64);
    for (int k = 0; k < FPCG_TRUNC_M; ++k) {
        free(s->p_hist[k]);
        free(s->Ap_hist[k]);
    }
    for (int l = 0; l < s->n_levels; ++l) {
        free_mg_level(&s->lvl[l]);
    }
    free(s->fft_h);
    free(s->fft_row_to_cell);
    free(s->fft_inv_vol);
    free(s->fft_grid64);
    free(s->fft_r1_64);
    free(s->patch_rows);
    free(s->touch_rows);
    free(s->pblk_bounds);
    free(s->row_to_pblk);
    free(s->patch_dinv_l1);
    free(s->patch_res);
    free(s->patch_dz);
    memset(s, 0, sizeof(*s));
}

/* ============================================================================
 * Solver A: FP32 SA-AMG Level Upload & Multi-Level Setup
 * ============================================================================ */

static int populate_mg_level(
    MGLevelCPU *G, const HostCSR *A, const int *diag_pos,
    double shared_scale, const HostCSR *P, const HostCSR *R, int is_coarse)
{
    memset(G, 0, sizeof(*G));
    int n = A->n;
    G->n = n;
    G->nnz = A->nnz;
    G->is_coarse = is_coarse;

    double avg_d = (shared_scale > 1.0e-300) ? shared_scale : 1.0;
    double inv_scale = 1.0 / avg_d;
    G->scale_a = (float)avg_d;

    int max_t = 1;
#ifdef _OPENMP
    max_t = omp_get_max_threads();
#endif
    int nb = 1;
    if (!is_coarse && n >= OMP_MIN_N_SMOOTH && max_t > 1) {
        nb = max_t;
        if (n / nb < 2048) nb = n / 2048;
        if (nb < 1) nb = 1;
    }
    G->n_blocks = nb;

    G->rp         = (int *)malloc((size_t)(n + 1) * sizeof(int));
    G->ci         = (int *)malloc((size_t)(A->nnz > 0 ? A->nnz : 1) * sizeof(int));
    G->val        = (float *)malloc((size_t)(A->nnz > 0 ? A->nnz : 1) * sizeof(float));
    G->diag_pos   = (int *)malloc((size_t)n * sizeof(int));
    G->dinv       = (float *)malloc((size_t)n * sizeof(float));
    G->dinv_l1    = (float *)malloc((size_t)n * sizeof(float));
    G->blk_bounds = (int *)malloc((size_t)(nb + 1) * sizeof(int));
    G->b          = (float *)calloc((size_t)n, sizeof(float));
    G->x          = (float *)calloc((size_t)n, sizeof(float));
    G->r          = (float *)calloc((size_t)n, sizeof(float));
    G->dx         = (float *)calloc((size_t)n, sizeof(float));
    if (!G->rp || !G->ci || !G->val || !G->diag_pos || !G->dinv ||
        !G->dinv_l1 || !G->blk_bounds || !G->b || !G->x || !G->r || !G->dx) {
        free_mg_level(G);
        return 0;
    }

    for (int t = 0; t <= nb; ++t) {
        G->blk_bounds[t] = (int)(((int64_t)t * (int64_t)n) / (int64_t)nb);
    }

    memcpy(G->rp, A->row_ptr, (size_t)(n + 1) * sizeof(int));
    memcpy(G->diag_pos, diag_pos, (size_t)n * sizeof(int));
    if (A->nnz > 0) {
        memcpy(G->ci, A->col_idx, (size_t)A->nnz * sizeof(int));
        for (int k = 0; k < A->nnz; ++k) {
            G->val[k] = (float)(A->val[k] * inv_scale);
        }
    }

    for (int t = 0; t < nb; ++t) {
        int b0 = G->blk_bounds[t];
        int b1 = G->blk_bounds[t + 1];
        for (int i = b0; i < b1; ++i) {
            double d_ii = A->val[diag_pos[i]] * inv_scale;
            if (d_ii <= 1.0e-30) d_ii = 1.0;
            double l1_off = 0.0;
            if (nb > 1) {
                for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
                    int j = A->col_idx[k];
                    if (j < b0 || j >= b1) {
                        l1_off += fabs(A->val[k] * inv_scale);
                    }
                }
            }
            G->dinv[i]    = (float)(1.0 / d_ii);
            G->dinv_l1[i] = (float)(1.0 / (d_ii + l1_off));
        }
    }

    if (P && R) {
        G->n_c   = P->m;
        G->p_nnz = P->nnz;
        G->p_rp  = (int *)malloc((size_t)(P->n + 1) * sizeof(int));
        G->p_ci  = (int *)malloc((size_t)(P->nnz > 0 ? P->nnz : 1) * sizeof(int));
        G->p_v   = (float *)malloc((size_t)(P->nnz > 0 ? P->nnz : 1) * sizeof(float));
        G->r_nnz = R->nnz;
        G->r_rp  = (int *)malloc((size_t)(R->n + 1) * sizeof(int));
        G->r_ci  = (int *)malloc((size_t)(R->nnz > 0 ? R->nnz : 1) * sizeof(int));
        G->r_v   = (float *)malloc((size_t)(R->nnz > 0 ? R->nnz : 1) * sizeof(float));
        if (!G->p_rp || !G->p_ci || !G->p_v || !G->r_rp || !G->r_ci || !G->r_v) {
            free_mg_level(G);
            return 0;
        }
        memcpy(G->p_rp, P->row_ptr, (size_t)(P->n + 1) * sizeof(int));
        if (P->nnz > 0) {
            memcpy(G->p_ci, P->col_idx, (size_t)P->nnz * sizeof(int));
            for (int k = 0; k < P->nnz; ++k) G->p_v[k] = (float)P->val[k];
        }
        memcpy(G->r_rp, R->row_ptr, (size_t)(R->n + 1) * sizeof(int));
        if (R->nnz > 0) {
            memcpy(G->r_ci, R->col_idx, (size_t)R->nnz * sizeof(int));
            for (int k = 0; k < R->nnz; ++k) G->r_v[k] = (float)R->val[k];
        }
    }

    if (is_coarse && n <= AMG_COARSE_DIRECT_MAX_N) {
        (void)coarse_ldlt_factor(&G->coarse_ldlt, A, inv_scale);
    }
    return 1;
}

static int build_amg_hierarchy(CpuGeomSlot *s, const HostCSR *A0, const int *diag_pos0, double shared_scale) {
    HostCSR A_cur;
    A_cur.n = A0->n;
    A_cur.m = A0->m;
    A_cur.nnz = A0->nnz;
    A_cur.row_ptr = (int *)malloc((size_t)(A0->n + 1) * sizeof(int));
    A_cur.col_idx = (int *)malloc((size_t)(A0->nnz > 0 ? A0->nnz : 1) * sizeof(int));
    A_cur.val     = (double *)malloc((size_t)(A0->nnz > 0 ? A0->nnz : 1) * sizeof(double));
    int *cur_dpos = (int *)malloc((size_t)A0->n * sizeof(int));
    if (!A_cur.row_ptr || !A_cur.col_idx || !A_cur.val || !cur_dpos) {
        host_csr_free(&A_cur);
        free(cur_dpos);
        return 0;
    }
    memcpy(A_cur.row_ptr, A0->row_ptr, (size_t)(A0->n + 1) * sizeof(int));
    if (A0->nnz > 0) {
        memcpy(A_cur.col_idx, A0->col_idx, (size_t)A0->nnz * sizeof(int));
        memcpy(A_cur.val, A0->val, (size_t)A0->nnz * sizeof(double));
    }
    memcpy(cur_dpos, diag_pos0, (size_t)A0->n * sizeof(int));

    for (int lev = 0; lev < MAX_AMG_LEVELS; ++lev) {
        int cn = A_cur.n;
        double *cur_diag = (double *)malloc((size_t)cn * sizeof(double));
        double *cur_dinv = (double *)malloc((size_t)cn * sizeof(double));
        if (!cur_diag || !cur_dinv) {
            free(cur_diag); free(cur_dinv);
            host_csr_free(&A_cur); free(cur_dpos);
            return 0;
        }
        for (int i = 0; i < cn; ++i) {
            double d = A_cur.val[cur_dpos[i]];
            if (d <= 1.0e-30) d = 1.0;
            cur_diag[i] = d;
            cur_dinv[i] = 1.0 / d;
        }

        int stop = (cn <= AMG_COARSE_STOP_N || lev == MAX_AMG_LEVELS - 1);
        HostCSR P, R, A_next;
        memset(&P, 0, sizeof(P));
        memset(&R, 0, sizeof(R));
        memset(&A_next, 0, sizeof(A_next));
        int *next_dpos = NULL;

        if (!stop) {
            int *agg = (int *)malloc((size_t)cn * sizeof(int));
            if (!agg) {
                free(cur_diag); free(cur_dinv);
                host_csr_free(&A_cur); free(cur_dpos);
                return 0;
            }
            int n_agg = build_sa_aggregates(&A_cur, cur_diag, 0.08, agg);
            if (n_agg <= 0 || n_agg >= (int)(0.82 * (double)cn)) {
                free(agg);
                stop = 1;
            } else {
                HostCSR P0 = build_p0_from_agg(cn, n_agg, agg);
                free(agg);
                double lam = estimate_lambda_max(&A_cur, cur_dinv);
                double omega_p = 4.0 / (3.0 * lam);
                if (omega_p > 0.75) omega_p = 0.75;
                P = build_smoothed_prolongator(&A_cur, cur_dinv, &P0, omega_p);
                host_csr_free(&P0);
                R = host_csr_transpose(&P);
                HostCSR AP = host_csr_matmul(&A_cur, &P, 0.0);
                A_next = host_csr_matmul(&R, &AP, 0.0);
                host_csr_free(&AP);
                if (!P.row_ptr || !R.row_ptr || !A_next.row_ptr) {
                    host_csr_free(&P); host_csr_free(&R); host_csr_free(&A_next);
                    stop = 1;
                } else {
                    if (lev >= 1) {
                        host_csr_drop_sym_lump(&A_next, 1.0e-3);
                    }
                    if (!host_csr_canonicalize_square(&A_next, &next_dpos)) {
                        host_csr_free(&P); host_csr_free(&R); host_csr_free(&A_next);
                        stop = 1;
                    }
                }
            }
        }

        int ok = populate_mg_level(&s->lvl[lev], &A_cur, cur_dpos, shared_scale,
                                   stop ? NULL : &P, stop ? NULL : &R, stop);
        host_csr_free(&P);
        host_csr_free(&R);
        host_csr_free(&A_cur);
        free(cur_dpos);
        free(cur_diag);
        free(cur_dinv);

        if (!ok) {
            host_csr_free(&A_next);
            free(next_dpos);
            s->n_levels = lev;
            return 0;
        }
        if (stop) {
            host_csr_free(&A_next);
            free(next_dpos);
            s->n_levels = lev + 1;
            break;
        }
        A_cur = A_next;
        cur_dpos = next_dpos;
    }
    return (s->n_levels > 0) ? 1 : 0;
}

/* ============================================================================
 * Solver B: FFT-Preconditioned Symmetric Schwarz Setup
 * ============================================================================ */

static int bc_low_is_dirichlet(int bc)  { return (bc == 1 || bc == 2); }
static int bc_high_is_dirichlet(int bc) { return (bc == 1 || bc == 4); }
static int bc_is_periodic(int bc)       { return (bc == 0); }

static int setup_fft_schwarz(
    CpuGeomSlot *s, const HostCSR *A0,
    int fft_slot, int ibar, int jbar, int kbar,
    double dxi, double dyi, double dzi,
    int lbc, int mbc, int nbc,
    const double *hx_in, const double *hy_in, const double *hz_in,
    const int *row_ijk_in)
{
    if (fds_fft_backend_kind() == 0) return 0;
    if (fft_slot < 0 || !row_ijk_in) return 0;
    if (ibar < 3 || jbar < 3 || kbar < 3) return 0;
    if (lbc < 0 || lbc > 4 || mbc < 0 || mbc > 4 || nbc < 0 || nbc > 4) return 0;
    if (dxi <= 0.0 || dyi <= 0.0 || dzi <= 0.0) return 0;

    /* Determine axis stretching (H3CZSS supports stretching along at most 1 axis) */
    int sx = 0, sy = 0, sz = 0;
    if (hx_in) {
        for (int i = 1; i <= ibar; ++i) {
            if (fabs(hx_in[i] - 1.0) > 1.0e-6) { sx = 1; break; }
        }
    }
    if (hy_in) {
        for (int j = 1; j <= jbar; ++j) {
            if (fabs(hy_in[j] - 1.0) > 1.0e-6) { sy = 1; break; }
        }
    }
    if (hz_in) {
        for (int k = 1; k <= kbar; ++k) {
            if (fabs(hz_in[k] - 1.0) > 1.0e-6) { sz = 1; break; }
        }
    }
    if (sx + sy + sz > 1) return 0; /* 2- or 3-axis stretching -> fallback to fp32_amg */

    /* Permute stretched axis to axis 0 (L) of fds_fft_h3czss */
    int perm = 0; /* 0:(X,Y,Z), 1:(Y,X,Z), 2:(Z,Y,X) */
    if (sy) perm = 1;
    else if (sz) perm = 2;

    int L, M, N, flbc, fmbc, fnbc;
    double fdx, fdy, fdz;
    const double *h_src = NULL;
    if (perm == 0) {
        L = ibar; M = jbar; N = kbar;
        fdx = dxi; fdy = dyi; fdz = dzi;
        flbc = lbc; fmbc = mbc; fnbc = nbc;
        h_src = hx_in;
    } else if (perm == 1) {
        L = jbar; M = ibar; N = kbar;
        fdx = dyi; fdy = dxi; fdz = dzi;
        flbc = mbc; fmbc = lbc; fnbc = nbc;
        h_src = hy_in;
    } else {
        L = kbar; M = jbar; N = ibar;
        fdx = dzi; fdy = dyi; fdz = dxi;
        flbc = nbc; fmbc = mbc; fnbc = lbc;
        h_src = hz_in;
    }

    size_t lmn = (size_t)L * (size_t)M * (size_t)N;
    if (lmn == 0 || lmn > (size_t)INT_MAX) return 0;

    int n = s->n;
    int *row_to_cell = (int *)malloc((size_t)n * sizeof(int));
    double *inv_vol  = (double *)malloc((size_t)n * sizeof(double));
    int *cell_owner  = (int *)malloc(lmn * sizeof(int));
    if (!row_to_cell || !inv_vol || !cell_owner) {
        free(row_to_cell); free(inv_vol); free(cell_owner);
        return 0;
    }
    for (size_t c = 0; c < lmn; ++c) cell_owner[c] = -1;

    int valid_rows = 0;
    int has_split = 0;
    for (int r = 0; r < n; ++r) {
        int ix = row_ijk_in[3 * r + 0];
        int iy = row_ijk_in[3 * r + 1];
        int iz = row_ijk_in[3 * r + 2];
        if (ix >= 1 && ix <= ibar && iy >= 1 && iy <= jbar && iz >= 1 && iz <= kbar) {
            int cidx;
            if (perm == 0)      cidx = (ix - 1) + (iy - 1) * L + (iz - 1) * L * M;
            else if (perm == 1) cidx = (iy - 1) + (ix - 1) * L + (iz - 1) * L * M;
            else                cidx = (iz - 1) + (iy - 1) * L + (ix - 1) * L * M;
            row_to_cell[r] = cidx;
            double dx_r = dxi * (hx_in ? hx_in[ix] : 1.0);
            double dy_r = dyi * (hy_in ? hy_in[iy] : 1.0);
            double dz_r = dzi * (hz_in ? hz_in[iz] : 1.0);
            inv_vol[r] = 1.0 / (dx_r * dy_r * dz_r);
            if (cell_owner[cidx] == -1) cell_owner[cidx] = r;
            else { cell_owner[cidx] = -2; has_split = 1; }
            valid_rows++;
        } else {
            row_to_cell[r] = -1;
            inv_vol[r] = 0.0;
        }
    }

    /* If zone covers too little of the Cartesian box, AMG is faster than full-box FFT */
    if ((double)valid_rows < 0.15 * (double)lmn) {
        free(row_to_cell); free(inv_vol); free(cell_owner);
        return 0;
    }

    /* Build SAVE1(-3:11) metadata and H(0:L+1) for fds_fft_h3czss */
    double save_f[15];
    memset(save_f, 0, sizeof(save_f));
    save_f[1 + 3]  = 0.0;
    save_f[2 + 3]  = fdx;
    save_f[3 + 3]  = (double)L;
    save_f[4 + 3]  = (double)(flbc + 1);
    save_f[5 + 3]  = fdy;
    save_f[6 + 3]  = (double)M;
    save_f[7 + 3]  = (double)(fmbc + 1);
    save_f[8 + 3]  = fdz;
    save_f[9 + 3]  = (double)N;
    save_f[10 + 3] = (double)(fnbc + 1);
    save_f[11 + 3] = 0.0;

    double *fft_h    = (double *)malloc((size_t)(L + 2) * sizeof(double));
    double *fft_grid = (double *)calloc(lmn, sizeof(double));
    double *fft_r1   = (double *)calloc((size_t)n, sizeof(double));
    if (!fft_h || !fft_grid || !fft_r1) {
        free(row_to_cell); free(inv_vol); free(cell_owner);
        free(fft_h); free(fft_grid); free(fft_r1);
        return 0;
    }
    if (h_src) {
        memcpy(fft_h, h_src, (size_t)(L + 2) * sizeof(double));
    } else {
        for (int i = 0; i < L + 2; ++i) fft_h[i] = 1.0;
    }

    /* Warm up & validate cached FFTW3/oneMKL plan once during setup */
    double dummy_pertrb = 0.0;
    int plan_ok = fds_fft_h3czss(fft_slot, NULL, NULL, NULL, NULL, NULL, NULL,
                                 L, M, fft_grid, &dummy_pertrb, save_f, fft_h);
    if (!plan_ok) {
        free(row_to_cell); free(inv_vol); free(cell_owner);
        free(fft_h); free(fft_grid); free(fft_r1);
        return 0;
    }

    /* Identify every row whose stencil deviates from the exact Cartesian bulk FFT stencil */
    uint8_t *is_pert = (uint8_t *)calloc((size_t)n, 1);
    uint8_t *in_patch = (uint8_t *)calloc((size_t)n, 1);
    uint8_t *next_patch = (uint8_t *)calloc((size_t)n, 1);
    if (!is_pert || !in_patch || !next_patch) {
        free(row_to_cell); free(inv_vol); free(cell_owner);
        free(fft_h); free(fft_grid); free(fft_r1);
        free(is_pert); free(in_patch); free(next_patch);
        return 0;
    }

    for (int r = 0; r < n; ++r) {
        int cidx = row_to_cell[r];
        if (r == s->gauge_row || cidx < 0 || cell_owner[cidx] != r) {
            is_pert[r] = 1;
            continue;
        }
        int ix = row_ijk_in[3 * r + 0];
        int iy = row_ijk_in[3 * r + 1];
        int iz = row_ijk_in[3 * r + 2];

        double dx_i  = dxi * (hx_in ? hx_in[ix]     : 1.0);
        double dx_im = dxi * (hx_in ? hx_in[ix - 1] : 1.0);
        double dx_ip = dxi * (hx_in ? hx_in[ix + 1] : 1.0);
        double dy_j  = dyi * (hy_in ? hy_in[iy]     : 1.0);
        double dy_jm = dyi * (hy_in ? hy_in[iy - 1] : 1.0);
        double dy_jp = dyi * (hy_in ? hy_in[iy + 1] : 1.0);
        double dz_k  = dzi * (hz_in ? hz_in[iz]     : 1.0);
        double dz_km = dzi * (hz_in ? hz_in[iz - 1] : 1.0);
        double dz_kp = dzi * (hz_in ? hz_in[iz + 1] : 1.0);

        int exp_nbr[6];
        double exp_val[6];
        int n_exp = 0;
        double exp_diag = 0.0;
        int match = 1;

        /* Helper macro for each of the 6 Cartesian faces */
        const int face_dx[6] = {-1, 1, 0, 0, 0, 0};
        const int face_dy[6] = {0, 0, -1, 1, 0, 0};
        const int face_dz[6] = {0, 0, 0, 0, -1, 1};
        const double face_B[6] = {
            (dy_j * dz_k) / (0.5 * (dx_i + dx_im)),
            (dy_j * dz_k) / (0.5 * (dx_i + dx_ip)),
            (dx_i * dz_k) / (0.5 * (dy_j + dy_jm)),
            (dx_i * dz_k) / (0.5 * (dy_j + dy_jp)),
            (dx_i * dy_j) / (0.5 * (dz_k + dz_km)),
            (dx_i * dy_j) / (0.5 * (dz_k + dz_kp))
        };

        for (int f = 0; f < 6; ++f) {
            int nx_i = ix + face_dx[f];
            int ny_i = iy + face_dy[f];
            int nz_i = iz + face_dz[f];
            int on_lo = (f == 0 && ix == 1) || (f == 2 && iy == 1) || (f == 4 && iz == 1);
            int on_hi = (f == 1 && ix == ibar) || (f == 3 && iy == jbar) || (f == 5 && iz == kbar);
            int axis_bc = (f < 2) ? lbc : ((f < 4) ? mbc : nbc);

            if (on_lo || on_hi) {
                if (bc_is_periodic(axis_bc)) {
                    if (nx_i < 1) nx_i = ibar;
                    else if (nx_i > ibar) nx_i = 1;
                    if (ny_i < 1) ny_i = jbar;
                    else if (ny_i > jbar) ny_i = 1;
                    if (nz_i < 1) nz_i = kbar;
                    else if (nz_i > kbar) nz_i = 1;
                } else {
                    if ((on_lo && bc_low_is_dirichlet(axis_bc)) ||
                        (on_hi && bc_high_is_dirichlet(axis_bc))) {
                        exp_diag += 2.0 * face_B[f];
                    }
                    continue;
                }
            }

            int ncidx;
            if (perm == 0)      ncidx = (nx_i - 1) + (ny_i - 1) * L + (nz_i - 1) * L * M;
            else if (perm == 1) ncidx = (ny_i - 1) + (nx_i - 1) * L + (nz_i - 1) * L * M;
            else                ncidx = (nz_i - 1) + (ny_i - 1) * L + (nx_i - 1) * L * M;

            int nr = cell_owner[ncidx];
            if (nr < 0) {
                match = 0;
                break;
            }
            exp_diag += face_B[f];
            /* Merge if periodic wraps to same neighbor (rare for N>=3) */
            int merged = 0;
            for (int e = 0; e < n_exp; ++e) {
                if (exp_nbr[e] == nr) { exp_val[e] -= face_B[f]; merged = 1; break; }
            }
            if (!merged) {
                exp_nbr[n_exp] = nr;
                exp_val[n_exp] = -face_B[f];
                n_exp++;
            }
        }

        if (match) {
            int row_nnz = A0->row_ptr[r + 1] - A0->row_ptr[r];
            if (row_nnz != n_exp + 1) {
                match = 0;
            } else {
                double d_tol = 1.0e-4 * (fabs(exp_diag) + 1.0e-30);
                for (int k = A0->row_ptr[r]; k < A0->row_ptr[r + 1]; ++k) {
                    int c = A0->col_idx[k];
                    double v = A0->val[k];
                    if (c == r) {
                        if (fabs(v - exp_diag) > d_tol) { match = 0; break; }
                    } else {
                        int found = 0;
                        for (int e = 0; e < n_exp; ++e) {
                            if (exp_nbr[e] == c) {
                                if (fabs(v - exp_val[e]) <= 1.0e-4 * (fabs(exp_val[e]) + 1.0e-30)) {
                                    found = 1;
                                }
                                break;
                            }
                        }
                        if (!found) { match = 0; break; }
                    }
                }
            }
        }

        if (!match) is_pert[r] = 1;
    }

    /* Expand perturbed cut-cell/boundary set by g_fft_rings rings in CSR graph */
    memcpy(in_patch, is_pert, (size_t)n);
    for (int ring = 0; ring < g_fft_rings; ++ring) {
        memcpy(next_patch, in_patch, (size_t)n);
        for (int i = 0; i < n; ++i) {
            if (!in_patch[i]) continue;
            for (int k = A0->row_ptr[i]; k < A0->row_ptr[i + 1]; ++k) {
                next_patch[A0->col_idx[k]] = 1;
            }
        }
        memcpy(in_patch, next_patch, (size_t)n);
    }

    int n_patch = 0;
    for (int i = 0; i < n; ++i) if (in_patch[i]) n_patch++;

    /* Touch set = patch U 1-ring neighbors (exact support of A * z_patch) */
    memcpy(next_patch, in_patch, (size_t)n);
    for (int i = 0; i < n; ++i) {
        if (!in_patch[i]) continue;
        for (int k = A0->row_ptr[i]; k < A0->row_ptr[i + 1]; ++k) {
            next_patch[A0->col_idx[k]] = 1;
        }
    }
    int n_touch = 0;
    for (int i = 0; i < n; ++i) if (next_patch[i]) n_touch++;

    int *patch_rows = (int *)malloc((size_t)(n_patch > 0 ? n_patch : 1) * sizeof(int));
    int *touch_rows = (int *)malloc((size_t)(n_touch > 0 ? n_touch : 1) * sizeof(int));
    int *row_to_pblk = (int *)malloc((size_t)n * sizeof(int));
    if (!patch_rows || !touch_rows || !row_to_pblk) {
        free(row_to_cell); free(inv_vol); free(cell_owner);
        free(fft_h); free(fft_grid); free(fft_r1);
        free(is_pert); free(in_patch); free(next_patch);
        free(patch_rows); free(touch_rows); free(row_to_pblk);
        return 0;
    }

    int pp = 0, tp = 0;
    for (int i = 0; i < n; ++i) {
        row_to_pblk[i] = -1;
        if (in_patch[i]) patch_rows[pp++] = i;
        if (next_patch[i]) touch_rows[tp++] = i;
    }

    int max_t = 1;
#ifdef _OPENMP
    max_t = omp_get_max_threads();
#endif
    int npb = 1;
    if (n_patch >= OMP_MIN_N_SMOOTH && max_t > 1) {
        npb = max_t;
        if (n_patch / npb < 2048) npb = n_patch / 2048;
        if (npb < 1) npb = 1;
    }

    int *pblk_bounds = (int *)malloc((size_t)(npb + 1) * sizeof(int));
    double *patch_dinv_l1 = (double *)malloc((size_t)(n_patch > 0 ? n_patch : 1) * sizeof(double));
    double *patch_res = (double *)calloc((size_t)(n_patch > 0 ? n_patch : 1), sizeof(double));
    double *patch_dz  = (double *)calloc((size_t)n, sizeof(double));
    if (!pblk_bounds || !patch_dinv_l1 || !patch_res || !patch_dz) {
        free(row_to_cell); free(inv_vol); free(cell_owner);
        free(fft_h); free(fft_grid); free(fft_r1);
        free(is_pert); free(in_patch); free(next_patch);
        free(patch_rows); free(touch_rows); free(row_to_pblk);
        free(pblk_bounds); free(patch_dinv_l1); free(patch_res); free(patch_dz);
        return 0;
    }

    for (int t = 0; t <= npb; ++t) {
        pblk_bounds[t] = (int)(((int64_t)t * (int64_t)n_patch) / (int64_t)npb);
    }
    for (int t = 0; t < npb; ++t) {
        for (int p = pblk_bounds[t]; p < pblk_bounds[t + 1]; ++p) {
            row_to_pblk[patch_rows[p]] = t;
        }
    }
    for (int t = 0; t < npb; ++t) {
        for (int p = pblk_bounds[t]; p < pblk_bounds[t + 1]; ++p) {
            int i = patch_rows[p];
            double d_ii = s->val64[s->diag_pos64[i]];
            double l1_off = 0.0;
            if (npb > 1) {
                for (int k = s->rp64[i]; k < s->rp64[i + 1]; ++k) {
                    int j = s->ci64[k];
                    if (j != i && row_to_pblk[j] >= 0 && row_to_pblk[j] != t) {
                        l1_off += fabs(s->val64[k]);
                    }
                }
            }
            patch_dinv_l1[p] = 1.0 / (d_ii + l1_off);
        }
    }

    free(cell_owner);
    free(is_pert);
    free(in_patch);
    free(next_patch);

    s->has_fft_pc = 1;
    s->fft_slot = fft_slot;
    s->fft_L = L; s->fft_M = M; s->fft_N = N;
    s->fft_lbc = flbc; s->fft_mbc = fmbc; s->fft_nbc = fnbc;
    s->fft_pinned_neumann = (s->gauge_row >= 0 && s->gauge_row < n &&
                             row_to_cell[s->gauge_row] >= 0 &&
                             (flbc == 0 || flbc == 3) &&
                             (fmbc == 0 || fmbc == 3) &&
                             (fnbc == 0 || fnbc == 3)) ? 1 : 0;
    s->fft_has_split_cells = has_split;
    memcpy(s->fft_save, save_f, sizeof(save_f));
    s->fft_h = fft_h;
    s->fft_row_to_cell = row_to_cell;
    s->fft_inv_vol = inv_vol;
    s->fft_grid64 = fft_grid;
    s->fft_r1_64 = fft_r1;
    s->n_patch = n_patch;
    s->patch_rows = patch_rows;
    s->n_touch = n_touch;
    s->touch_rows = touch_rows;
    s->n_pblocks = npb;
    s->pblk_bounds = pblk_bounds;
    s->row_to_pblk = row_to_pblk;
    s->patch_dinv_l1 = patch_dinv_l1;
    s->patch_res = patch_res;
    s->patch_dz = patch_dz;
    return 1;
}

/* ============================================================================
 * Public Setup Entry Point
 * ============================================================================ */

int fds_cpu_geom_pres_setup(
    int slot_id,
    int is_ulmat,
    int csr_flags,
    int gauge_row,
    int n,
    int nnz_in,
    const int *row_ptr_in,
    const int *col_idx_in,
    const double *val_in,
    int fft_slot,
    int ibar, int jbar, int kbar,
    double dxi, double dyi, double dzi,
    int lbc, int mbc, int nbc,
    const double *hx_in,
    const double *hy_in,
    const double *hz_in,
    const int *row_ijk_in)
{
    (void)nnz_in;
    int req_mode = fds_cpu_geom_get_solver_mode();
    if (req_mode == CPU_GEOM_SOLVER_OFF || slot_id < 0 || n <= 1) return 0;

    double t0 = now_sec();

    /* Expand and canonicalize CSR (handles upper-triangular or full, 0- or 1-based) */
    HostCSR A0;
    int *diag_pos0 = NULL;
    if (!host_csr_expand_input(n, csr_flags, row_ptr_in, col_idx_in, val_in, &A0, &diag_pos0)) {
        return 0;
    }

    /* Check sign convention (flip sign if negative-definite) and verify positive diagonal */
    int n_pos_diag = 0, n_neg_diag = 0;
    for (int i = 0; i < n; ++i) {
        double d = A0.val[diag_pos0[i]];
        if (d > 1.0e-30) n_pos_diag++;
        else if (d < -1.0e-30) n_neg_diag++;
    }
    int negated = 0;
    if (n_neg_diag == n && n_pos_diag == 0) {
        negated = 1;
        for (int k = 0; k < A0.nnz; ++k) A0.val[k] = -A0.val[k];
    } else if (n_pos_diag != n) {
        host_csr_free(&A0);
        free(diag_pos0);
        return 0; /* Zero or indefinite diagonal -> safe fallback to HYPRE/PARDISO */
    }

    /* Active rows (non-isolated) and singular Neumann check */
    double sum_d0 = 0.0;
    int *act_tmp = (int *)malloc((size_t)n * sizeof(int));
    if (!act_tmp) {
        host_csr_free(&A0); free(diag_pos0);
        return 0;
    }
    int n_act = 0;
    for (int i = 0; i < n; ++i) {
        sum_d0 += A0.val[diag_pos0[i]];
        if (A0.row_ptr[i + 1] - A0.row_ptr[i] > 1) {
            act_tmp[n_act++] = i;
        }
    }
    double avg_diag = (n > 0) ? (sum_d0 / (double)n) : 1.0;

    int is_singular = (csr_flags & CSR_FLAG_SINGULAR) ? 1 : 0;
    if (gauge_row >= 0 && gauge_row < n) {
        is_singular = 0; /* Already gauge-pinned by caller */
    } else if (!is_singular && n_act > 0) {
        double max_rs = 0.0;
        for (int a = 0; a < n_act; ++a) {
            int i = act_tmp[a];
            double rs = 0.0;
            for (int k = A0.row_ptr[i]; k < A0.row_ptr[i + 1]; ++k) rs += A0.val[k];
            if (fabs(rs) > max_rs) max_rs = fabs(rs);
        }
        if (max_rs <= 1.0e-10 * avg_diag) is_singular = 1;
    }

    /* Acquire/reset slot */
    geom_lock();
    if (slot_id >= g_slot_cap) {
        int nc = slot_id + 32;
        CpuGeomSlot **arr = (CpuGeomSlot **)calloc((size_t)nc, sizeof(CpuGeomSlot *));
        if (!arr) {
            geom_unlock();
            host_csr_free(&A0); free(diag_pos0); free(act_tmp);
            return 0;
        }
        if (g_slots) {
            memcpy(arr, g_slots, (size_t)g_slot_cap * sizeof(CpuGeomSlot *));
            free(g_slots);
        }
        g_slots = arr;
        g_slot_cap = nc;
    }
    if (!g_slots[slot_id]) {
        g_slots[slot_id] = (CpuGeomSlot *)calloc(1, sizeof(CpuGeomSlot));
    } else {
        free_cpu_geom_slot(g_slots[slot_id]);
    }
    CpuGeomSlot *s = g_slots[slot_id];
    geom_unlock();

    if (!s) {
        host_csr_free(&A0); free(diag_pos0); free(act_tmp);
        return 0;
    }

    s->slot_id = slot_id;
    s->is_ulmat = is_ulmat;
    s->requested_mode = req_mode;
    s->n = n;
    s->nnz = A0.nnz;
    s->negated = negated;
    s->is_singular = is_singular;
    s->gauge_row = (gauge_row >= 0 && gauge_row < n) ? gauge_row : -1;

    /* Move canonical FP64 CSR into slot */
    s->rp64 = A0.row_ptr;
    s->ci64 = A0.col_idx;
    s->val64 = A0.val;
    s->diag_pos64 = diag_pos0;
    s->dinv64 = (double *)malloc((size_t)n * sizeof(double));
    s->active_rows = act_tmp;
    s->n_active = n_act;

    /* Allocate FP64 FPCG workspace */
    s->x_prev = (double *)calloc((size_t)n, sizeof(double));
    s->rhs64  = (double *)calloc((size_t)n, sizeof(double));
    s->r64    = (double *)calloc((size_t)n, sizeof(double));
    s->z64    = (double *)calloc((size_t)n, sizeof(double));
    s->Ap64   = (double *)calloc((size_t)n, sizeof(double));
    int alloc_ok = (s->dinv64 && s->x_prev && s->rhs64 && s->r64 && s->z64 && s->Ap64);
    for (int k = 0; k < FPCG_TRUNC_M; ++k) {
        s->p_hist[k]  = (double *)calloc((size_t)n, sizeof(double));
        s->Ap_hist[k] = (double *)calloc((size_t)n, sizeof(double));
        if (!s->p_hist[k] || !s->Ap_hist[k]) alloc_ok = 0;
    }
    if (!alloc_ok) {
        free_cpu_geom_slot(s);
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        s->dinv64[i] = 1.0 / s->val64[s->diag_pos64[i]];
    }

    /* Non-owning view of level-0 CSR for builders */
    HostCSR A0_view;
    A0_view.n = n; A0_view.m = n; A0_view.nnz = s->nnz;
    A0_view.row_ptr = s->rp64; A0_view.col_idx = s->ci64; A0_view.val = s->val64;

    int built = 0;
    if (req_mode == CPU_GEOM_SOLVER_FFT_PCG) {
        if (setup_fft_schwarz(s, &A0_view, fft_slot, ibar, jbar, kbar,
                              dxi, dyi, dzi, lbc, mbc, nbc,
                              hx_in, hy_in, hz_in, row_ijk_in)) {
            s->active_mode = CPU_GEOM_SOLVER_FFT_PCG;
            built = 1;
        } else {
            s->fft_fell_back = 1;
        }
    }

    if (!built) {
        if (!build_amg_hierarchy(s, &A0_view, s->diag_pos64, avg_diag)) {
            free_cpu_geom_slot(s);
            return 0;
        }
        s->active_mode = CPU_GEOM_SOLVER_FP32_AMG;
    }

    s->setup_sec = now_sec() - t0;
    s->ready = 1;

    if (g_stats) {
        if (s->active_mode == CPU_GEOM_SOLVER_FFT_PCG) {
            fprintf(stderr,
                    " [CPU_GEOM_PRES SETUP slot=%d %s fft_pcg n=%d nnz=%d grid=%dx%dx%d bc=%d,%d,%d patch=%d (%.1f%%) pinned_N=%d] %.1f ms\n",
                    slot_id, is_ulmat ? "ULMAT" : "UGLMAT", n, s->nnz,
                    s->fft_L, s->fft_M, s->fft_N, s->fft_lbc, s->fft_mbc, s->fft_nbc,
                    s->n_patch, 100.0 * (double)s->n_patch / (double)n,
                    s->fft_pinned_neumann, s->setup_sec * 1e3);
        } else {
            long tot_nnz_mg = 0;
            for (int l = 0; l < s->n_levels; ++l) tot_nnz_mg += s->lvl[l].nnz;
            fprintf(stderr,
                    " [CPU_GEOM_PRES SETUP slot=%d %s %s n=%d nnz=%d levels=%d coarse_n=%d op_cplx=%.2f] %.1f ms\n",
                    slot_id, is_ulmat ? "ULMAT" : "UGLMAT",
                    s->fft_fell_back ? "fp32_amg(fft_fallback)" : "fp32_amg",
                    n, s->nnz, s->n_levels, s->lvl[s->n_levels - 1].n,
                    (double)tot_nnz_mg / (double)(s->nnz > 0 ? s->nnz : 1),
                    s->setup_sec * 1e3);
        }
    }
    return 1;
}

/* ============================================================================
 * Solver A Execution: FP32 SA-AMG V-Cycle with Symmetric L1-Block GS Smoothers
 * ============================================================================ */

static void amg_smooth_fwd(MGLevelCPU *L, int from_zero) {
    const int n = L->n;
    const int nb = L->n_blocks;
    const int * __restrict__ rp = L->rp;
    const int * __restrict__ ci = L->ci;
    const float * __restrict__ val = L->val;
    const int * __restrict__ dpos = L->diag_pos;
    const float * __restrict__ b = L->b;
    float * __restrict__ x = L->x;

    if (nb <= 1) {
        const float * __restrict__ dinv = L->dinv;
        if (from_zero) {
            for (int i = 0; i < n; ++i) {
                int s = rp[i], dp = dpos[i];
                float sum = b[i];
                for (int k = s; k < dp; ++k) sum -= val[k] * x[ci[k]];
                x[i] = sum * dinv[i];
            }
        } else {
            for (int i = 0; i < n; ++i) {
                int s = rp[i], e = rp[i + 1], dp = dpos[i];
                float sum = b[i];
                for (int k = s; k < dp; ++k) sum -= val[k] * x[ci[k]];
                for (int k = dp + 1; k < e; ++k) sum -= val[k] * x[ci[k]];
                x[i] = sum * dinv[i];
            }
        }
        return;
    }

    const float * __restrict__ dinv_l1 = L->dinv_l1;
    const int *blk = L->blk_bounds;
    if (from_zero) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int t = 0; t < nb; ++t) {
            int b0 = blk[t], b1 = blk[t + 1];
            for (int i = b0; i < b1; ++i) {
                int s = rp[i], dp = dpos[i];
                float sum = b[i];
                for (int k = s; k < dp; ++k) {
                    int j = ci[k];
                    if (j >= b0) sum -= val[k] * x[j];
                }
                x[i] = sum * dinv_l1[i];
            }
        }
    } else {
        float * __restrict__ r = L->r;
        float * __restrict__ dx = L->dx;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int i = 0; i < n; ++i) {
            float ax = 0.0f;
            for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * x[ci[k]];
            r[i] = b[i] - ax;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int t = 0; t < nb; ++t) {
            int b0 = blk[t], b1 = blk[t + 1];
            for (int i = b0; i < b1; ++i) {
                int s = rp[i], dp = dpos[i];
                float sum = r[i];
                for (int k = s; k < dp; ++k) {
                    int j = ci[k];
                    if (j >= b0) sum -= val[k] * dx[j];
                }
                float dxi = sum * dinv_l1[i];
                dx[i] = dxi;
                x[i] += dxi;
            }
        }
    }
}

static void amg_smooth_bwd(MGLevelCPU *L) {
    const int n = L->n;
    const int nb = L->n_blocks;
    const int * __restrict__ rp = L->rp;
    const int * __restrict__ ci = L->ci;
    const float * __restrict__ val = L->val;
    const int * __restrict__ dpos = L->diag_pos;
    const float * __restrict__ b = L->b;
    float * __restrict__ x = L->x;

    if (nb <= 1) {
        const float * __restrict__ dinv = L->dinv;
        for (int i = n - 1; i >= 0; --i) {
            int s = rp[i], e = rp[i + 1], dp = dpos[i];
            float sum = b[i];
            for (int k = s; k < dp; ++k) sum -= val[k] * x[ci[k]];
            for (int k = dp + 1; k < e; ++k) sum -= val[k] * x[ci[k]];
            x[i] = sum * dinv[i];
        }
        return;
    }

    const float * __restrict__ dinv_l1 = L->dinv_l1;
    const int *blk = L->blk_bounds;
    float * __restrict__ r = L->r;
    float * __restrict__ dx = L->dx;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
    for (int i = 0; i < n; ++i) {
        float ax = 0.0f;
        for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * x[ci[k]];
        r[i] = b[i] - ax;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
    for (int t = 0; t < nb; ++t) {
        int b0 = blk[t], b1 = blk[t + 1];
        for (int i = b1 - 1; i >= b0; --i) {
            int dp = dpos[i], e = rp[i + 1];
            float sum = r[i];
            for (int k = dp + 1; k < e; ++k) {
                int j = ci[k];
                if (j < b1) sum -= val[k] * dx[j];
            }
            float dxi = sum * dinv_l1[i];
            dx[i] = dxi;
            x[i] += dxi;
        }
    }
}

static void amg_vcycle_rec(CpuGeomSlot *s, int l, int from_zero) {
    MGLevelCPU *L = &s->lvl[l];
    const int n = L->n;

    if (l == s->n_levels - 1) {
        if (L->coarse_ldlt.ready) {
            coarse_ldlt_solve(&L->coarse_ldlt, L->b, L->x);
        } else {
            amg_smooth_fwd(L, 1);
            amg_smooth_bwd(L);
            for (int sw = 0; sw < 5; ++sw) {
                amg_smooth_fwd(L, 0);
                amg_smooth_bwd(L);
            }
        }
        return;
    }

    MGLevelCPU *Lc = &s->lvl[l + 1];
    const int * __restrict__ rp = L->rp;
    const int * __restrict__ ci = L->ci;
    const float * __restrict__ val = L->val;
    const float * __restrict__ b = L->b;
    float * __restrict__ x = L->x;
    float * __restrict__ r = L->r;
    const int nc = Lc->n;
    const int * __restrict__ rrp = L->r_rp;
    const int * __restrict__ rci = L->r_ci;
    const float * __restrict__ rv = L->r_v;
    float * __restrict__ bc = Lc->b;
    const int * __restrict__ prp = L->p_rp;
    const int * __restrict__ pci = L->p_ci;
    const float * __restrict__ pv = L->p_v;
    const float * __restrict__ xc = Lc->x;

#ifdef _OPENMP
    if (L->n_blocks > 1 && g_amg_sweeps == 1) {
        /* Fused single parallel region for downward pass (fwd L1-block GS + residual + restrict) */
        const int nb = L->n_blocks;
        const int *blk = L->blk_bounds;
        const int * __restrict__ dpos = L->diag_pos;
        const float * __restrict__ dinv_l1 = L->dinv_l1;
        float * __restrict__ dx = L->dx;

#pragma omp parallel num_threads(nb)
        {
            int tid = omp_get_thread_num();
            int b0 = blk[tid], b1 = blk[tid + 1];
            if (from_zero) {
                for (int i = b0; i < b1; ++i) {
                    int st = rp[i], dp = dpos[i];
                    float sum = b[i];
                    for (int k = st; k < dp; ++k) {
                        int j = ci[k];
                        if (j >= b0) sum -= val[k] * x[j];
                    }
                    x[i] = sum * dinv_l1[i];
                }
            } else {
                for (int i = b0; i < b1; ++i) {
                    float ax = 0.0f;
                    for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * x[ci[k]];
                    r[i] = b[i] - ax;
                }
#pragma omp barrier
                for (int i = b0; i < b1; ++i) {
                    int st = rp[i], dp = dpos[i];
                    float sum = r[i];
                    for (int k = st; k < dp; ++k) {
                        int j = ci[k];
                        if (j >= b0) sum -= val[k] * dx[j];
                    }
                    float dxi = sum * dinv_l1[i];
                    dx[i] = dxi;
                    x[i] += dxi;
                }
            }
#pragma omp barrier
            for (int i = b0; i < b1; ++i) {
                float ax = 0.0f;
                for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * x[ci[k]];
                r[i] = b[i] - ax;
            }
#pragma omp barrier
#pragma omp for schedule(static)
            for (int i = 0; i < nc; ++i) {
                float acc = 0.0f;
                for (int k = rrp[i]; k < rrp[i + 1]; ++k) acc += rv[k] * r[rci[k]];
                bc[i] = acc;
            }
        }

        /* Coarse grid correction */
        amg_vcycle_rec(s, l + 1, 1);

        /* Fused single parallel region for upward pass (prolong_add + residual + bwd L1-block GS) */
#pragma omp parallel num_threads(nb)
        {
            int tid = omp_get_thread_num();
            int b0 = blk[tid], b1 = blk[tid + 1];
            for (int i = b0; i < b1; ++i) {
                float acc = 0.0f;
                for (int k = prp[i]; k < prp[i + 1]; ++k) acc += pv[k] * xc[pci[k]];
                x[i] += acc;
            }
#pragma omp barrier
            for (int i = b0; i < b1; ++i) {
                float ax = 0.0f;
                for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * x[ci[k]];
                r[i] = b[i] - ax;
            }
#pragma omp barrier
            for (int i = b1 - 1; i >= b0; --i) {
                int dp = dpos[i], en = rp[i + 1];
                float sum = r[i];
                for (int k = dp + 1; k < en; ++k) {
                    int j = ci[k];
                    if (j < b1) sum -= val[k] * dx[j];
                }
                float dxi = sum * dinv_l1[i];
                dx[i] = dxi;
                x[i] += dxi;
            }
        }
        return;
    }
#endif

    /* Pre-smooth (exact adjoint pairing with post-smooth for strict SPD V-cycle) */
    for (int sw = 0; sw < g_amg_sweeps; ++sw) {
        amg_smooth_fwd(L, (from_zero && sw == 0) ? 1 : 0);
        if (g_amg_sweeps > 1) amg_smooth_bwd(L);
    }

    /* Residual r_l = b_l - A_l * x_l */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_SPMV)
#endif
    for (int i = 0; i < n; ++i) {
        float ax = 0.0f;
        for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * x[ci[k]];
        r[i] = b[i] - ax;
    }

    /* Restrict b_{l+1} = R_l * r_l */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN_N_SPMV)
#endif
    for (int i = 0; i < nc; ++i) {
        float acc = 0.0f;
        for (int k = rrp[i]; k < rrp[i + 1]; ++k) acc += rv[k] * r[rci[k]];
        bc[i] = acc;
    }

    /* Coarse grid correction */
    amg_vcycle_rec(s, l + 1, 1);

    /* Prolongate & add: x_l += P_l * x_{l+1} */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_SPMV)
#endif
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int k = prp[i]; k < prp[i + 1]; ++k) acc += pv[k] * xc[pci[k]];
        x[i] += acc;
    }

    /* Post-smooth (exact transpose of pre-smooth) */
    for (int sw = 0; sw < g_amg_sweeps; ++sw) {
        amg_smooth_bwd(L);
        if (g_amg_sweeps > 1) amg_smooth_fwd(L, 0);
    }
}

static void apply_amg_precond_cpu(CpuGeomSlot *s, const double *r64, double *z64, double r_norm) {
    MGLevelCPU *L0 = &s->lvl[0];
    const int n = L0->n;
    const double scale_b = (1.0 / r_norm) / (double)L0->scale_a;
    float * __restrict__ b0 = L0->b;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
    for (int i = 0; i < n; ++i) {
        b0[i] = (float)(r64[i] * scale_b);
    }

    for (int vc = 0; vc < g_vcycles; ++vc) {
        amg_vcycle_rec(s, 0, (vc == 0) ? 1 : 0);
    }

    const float * __restrict__ x0 = L0->x;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
    for (int i = 0; i < n; ++i) {
        z64[i] = (double)x0[i] * r_norm;
    }
}

/* ============================================================================
 * Solver B Execution: FFT-Preconditioned Symmetric Schwarz (FP64)
 * ============================================================================ */

static void fft_patch_sgs_pre(CpuGeomSlot *s, const double *r64, double *z64) {
    const int np = s->n_patch;
    if (np <= 0) return;

    const int * __restrict__ rp   = s->rp64;
    const int * __restrict__ ci   = s->ci64;
    const double * __restrict__ val = s->val64;
    const int * __restrict__ dpos = s->diag_pos64;
    const int * __restrict__ prows = s->patch_rows;

    if (s->n_pblocks <= 1) {
        const double * __restrict__ dinv = s->dinv64;
        for (int sw = 0; sw < g_fft_sweeps; ++sw) {
            /* Forward GS on patch (z == 0 outside patch!) */
            for (int p = 0; p < np; ++p) {
                int i = prows[p];
                int st = rp[i], en = rp[i + 1], dp = dpos[i];
                double sum = r64[i];
                for (int k = st; k < dp; ++k) sum -= val[k] * z64[ci[k]];
                if (sw > 0) {
                    for (int k = dp + 1; k < en; ++k) sum -= val[k] * z64[ci[k]];
                }
                z64[i] = sum * dinv[i];
            }
            /* Backward GS on patch (exact symmetric SGS sweep) */
            for (int p = np - 1; p >= 0; --p) {
                int i = prows[p];
                int st = rp[i], en = rp[i + 1], dp = dpos[i];
                double sum = r64[i];
                for (int k = st; k < dp; ++k) sum -= val[k] * z64[ci[k]];
                for (int k = dp + 1; k < en; ++k) sum -= val[k] * z64[ci[k]];
                z64[i] = sum * dinv[i];
            }
        }
        return;
    }

    /* OpenMP parallel race-free L1-block SGS on patch */
    const int nb = s->n_pblocks;
    const int *pblk = s->pblk_bounds;
    const int *r2b = s->row_to_pblk;
    const double *dinv_l1 = s->patch_dinv_l1;
    double *pres = s->patch_res;
    double *pdz  = s->patch_dz;

    for (int sw = 0; sw < g_fft_sweeps; ++sw) {
        /* Forward block sweep */
        if (sw == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
            for (int t = 0; t < nb; ++t) {
                int p0 = pblk[t], p1 = pblk[t + 1];
                for (int p = p0; p < p1; ++p) {
                    int i = prows[p];
                    int st = rp[i], dp = dpos[i];
                    double sum = r64[i];
                    for (int k = st; k < dp; ++k) {
                        int j = ci[k];
                        if (r2b[j] == t) sum -= val[k] * z64[j];
                    }
                    z64[i] = sum * dinv_l1[p];
                }
            }
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
            for (int p = 0; p < np; ++p) {
                int i = prows[p];
                double ax = 0.0;
                for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * z64[ci[k]];
                pres[p] = r64[i] - ax;
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
            for (int t = 0; t < nb; ++t) {
                int p0 = pblk[t], p1 = pblk[t + 1];
                for (int p = p0; p < p1; ++p) {
                    int i = prows[p];
                    int st = rp[i], dp = dpos[i];
                    double sum = pres[p];
                    for (int k = st; k < dp; ++k) {
                        int j = ci[k];
                        if (r2b[j] == t) sum -= val[k] * pdz[j];
                    }
                    double dzi = sum * dinv_l1[p];
                    pdz[i] = dzi;
                    z64[i] += dzi;
                }
            }
        }

        /* Backward block sweep */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int p = 0; p < np; ++p) {
            int i = prows[p];
            double ax = 0.0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * z64[ci[k]];
            pres[p] = r64[i] - ax;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int t = 0; t < nb; ++t) {
            int p0 = pblk[t], p1 = pblk[t + 1];
            for (int p = p1 - 1; p >= p0; --p) {
                int i = prows[p];
                int dp = dpos[i], en = rp[i + 1];
                double sum = pres[p];
                for (int k = dp + 1; k < en; ++k) {
                    int j = ci[k];
                    if (r2b[j] == t) sum -= val[k] * pdz[j];
                }
                double dzi = sum * dinv_l1[p];
                pdz[i] = dzi;
                z64[i] += dzi;
            }
        }
    }
}

static void fft_patch_sgs_post(CpuGeomSlot *s, const double *r64, double *z64) {
    const int np = s->n_patch;
    if (np <= 0) return;

    const int * __restrict__ rp   = s->rp64;
    const int * __restrict__ ci   = s->ci64;
    const double * __restrict__ val = s->val64;
    const int * __restrict__ dpos = s->diag_pos64;
    const int * __restrict__ prows = s->patch_rows;

    if (s->n_pblocks <= 1) {
        const double * __restrict__ dinv = s->dinv64;
        for (int sw = 0; sw < g_fft_sweeps; ++sw) {
            /* Backward GS on patch (exact adjoint of pre-smooth!) */
            for (int p = np - 1; p >= 0; --p) {
                int i = prows[p];
                int st = rp[i], en = rp[i + 1], dp = dpos[i];
                double sum = r64[i];
                for (int k = st; k < dp; ++k) sum -= val[k] * z64[ci[k]];
                for (int k = dp + 1; k < en; ++k) sum -= val[k] * z64[ci[k]];
                z64[i] = sum * dinv[i];
            }
            /* Forward GS on patch */
            for (int p = 0; p < np; ++p) {
                int i = prows[p];
                int st = rp[i], en = rp[i + 1], dp = dpos[i];
                double sum = r64[i];
                for (int k = st; k < dp; ++k) sum -= val[k] * z64[ci[k]];
                for (int k = dp + 1; k < en; ++k) sum -= val[k] * z64[ci[k]];
                z64[i] = sum * dinv[i];
            }
        }
        return;
    }

    const int nb = s->n_pblocks;
    const int *pblk = s->pblk_bounds;
    const int *r2b = s->row_to_pblk;
    const double *dinv_l1 = s->patch_dinv_l1;
    double *pres = s->patch_res;
    double *pdz  = s->patch_dz;

    for (int sw = 0; sw < g_fft_sweeps; ++sw) {
        /* Backward block sweep */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int p = 0; p < np; ++p) {
            int i = prows[p];
            double ax = 0.0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * z64[ci[k]];
            pres[p] = r64[i] - ax;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int t = 0; t < nb; ++t) {
            int p0 = pblk[t], p1 = pblk[t + 1];
            for (int p = p1 - 1; p >= p0; --p) {
                int i = prows[p];
                int dp = dpos[i], en = rp[i + 1];
                double sum = pres[p];
                for (int k = dp + 1; k < en; ++k) {
                    int j = ci[k];
                    if (r2b[j] == t) sum -= val[k] * pdz[j];
                }
                double dzi = sum * dinv_l1[p];
                pdz[i] = dzi;
                z64[i] += dzi;
            }
        }

        /* Forward block sweep */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int p = 0; p < np; ++p) {
            int i = prows[p];
            double ax = 0.0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * z64[ci[k]];
            pres[p] = r64[i] - ax;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb)
#endif
        for (int t = 0; t < nb; ++t) {
            int p0 = pblk[t], p1 = pblk[t + 1];
            for (int p = p0; p < p1; ++p) {
                int i = prows[p];
                int st = rp[i], dp = dpos[i];
                double sum = pres[p];
                for (int k = st; k < dp; ++k) {
                    int j = ci[k];
                    if (r2b[j] == t) sum -= val[k] * pdz[j];
                }
                double dzi = sum * dinv_l1[p];
                pdz[i] = dzi;
                z64[i] += dzi;
            }
        }
    }
}

static void apply_fft_schwarz_cpu(CpuGeomSlot *s, const double *r64, double *z64) {
    const int n = s->n;
    const size_t lmn = (size_t)s->fft_L * (size_t)s->fft_M * (size_t)s->fft_N;

    /* Step 1: Pre-smooth on cut-cell & 1-ring neighbor patch (from z = 0) */
    if (n >= OMP_MIN_N_VEC) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) z64[i] = 0.0;
    } else {
        memset(z64, 0, (size_t)n * sizeof(double));
    }
    fft_patch_sgs_pre(s, r64, z64);

    /* Compute residual r1 = r - A * z (only touch_rows can differ from r!) */
    double *r1 = s->fft_r1_64;
    if (n >= OMP_MIN_N_VEC) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) r1[i] = r64[i];
    } else {
        memcpy(r1, r64, (size_t)n * sizeof(double));
    }
    if (s->n_touch > 0) {
        const int nt = s->n_touch;
        const int * __restrict__ trows = s->touch_rows;
        const int * __restrict__ rp    = s->rp64;
        const int * __restrict__ ci    = s->ci64;
        const double * __restrict__ val = s->val64;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nt >= OMP_MIN_N_SPMV)
#endif
        for (int q = 0; q < nt; ++q) {
            int i = trows[q];
            double ax = 0.0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * z64[ci[k]];
            r1[i] = r64[i] - ax;
        }
    }

    /* Step 2: Exact FP64 Cartesian bulk solve via fds_fft_backend.c (fds_fft_h3czss) */
    double *grid = s->fft_grid64;
    if (lmn >= (size_t)OMP_MIN_N_VEC) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (size_t c = 0; c < lmn; ++c) grid[c] = 0.0;
    } else {
        memset(grid, 0, lmn * sizeof(double));
    }
    const int *r2c = s->fft_row_to_cell;
    const double *ivol = s->fft_inv_vol;

    if (s->fft_pinned_neumann) {
        /* Exact symmetric pinned-Neumann operator: (I - 1*e_g^T) A_N^+ (I - e_g*1^T) + d_g^-1 e_g e_g^T */
        const int g = s->gauge_row;
        double sum_other = 0.0;
        if (!s->fft_has_split_cells && n >= OMP_MIN_N_VEC) {
#ifdef _OPENMP
#pragma omp parallel for reduction(+:sum_other) schedule(static)
#endif
            for (int i = 0; i < n; ++i) {
                if (i == g) continue;
                int cidx = r2c[i];
                if (cidx >= 0) {
                    grid[cidx] = -r1[i] * ivol[i];
                    sum_other += r1[i];
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                if (i == g) continue;
                int cidx = r2c[i];
                if (cidx >= 0) {
                    grid[cidx] -= r1[i] * ivol[i];
                    sum_other += r1[i];
                }
            }
        }
        int gc = r2c[g];
        if (gc >= 0) {
            grid[gc] -= (-sum_other) * ivol[g];
        }
        double pertrb = 0.0;
        int ok = fds_fft_h3czss(s->fft_slot, NULL, NULL, NULL, NULL, NULL, NULL,
                                s->fft_L, s->fft_M, grid, &pertrb, s->fft_save, s->fft_h);
        if (ok) {
            double ug = (gc >= 0) ? grid[gc] : 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) {
                if (i == g) {
                    z64[i] += r1[i] * s->dinv64[i];
                } else {
                    int cidx = r2c[i];
                    if (cidx >= 0) z64[i] += (grid[cidx] - ug);
                }
            }
        }
    } else {
        if (!s->fft_has_split_cells && n >= OMP_MIN_N_VEC) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int i = 0; i < n; ++i) {
                int cidx = r2c[i];
                if (cidx >= 0) grid[cidx] = -r1[i] * ivol[i];
            }
        } else {
            for (int i = 0; i < n; ++i) {
                int cidx = r2c[i];
                if (cidx >= 0) grid[cidx] -= r1[i] * ivol[i];
            }
        }
        double pertrb = 0.0;
        int ok = fds_fft_h3czss(s->fft_slot, NULL, NULL, NULL, NULL, NULL, NULL,
                                s->fft_L, s->fft_M, grid, &pertrb, s->fft_save, s->fft_h);
        if (ok) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) {
                int cidx = r2c[i];
                if (cidx >= 0) z64[i] += grid[cidx];
            }
        }
    }

    /* Step 3: Post-smooth on cut-cell & 1-ring neighbor patch (adjoint SGS) */
    fft_patch_sgs_post(s, r64, z64);
}

/* ============================================================================
 * FP64 OpenMP Vector & SpMV Helpers for Outer Flexible PCG
 * ============================================================================ */

static void spmv_fp64(int n, const int * __restrict__ rp, const int * __restrict__ ci,
                      const double * __restrict__ val, const double * __restrict__ x,
                      double * __restrict__ y)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_SPMV)
#endif
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = rp[i]; k < rp[i + 1]; ++k) {
            acc += val[k] * x[ci[k]];
        }
        y[i] = acc;
    }
}

static double dot_fp64(int n, const double * __restrict__ a, const double * __restrict__ b) {
    double s = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:s) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
    for (int i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static double nrm2_fp64(int n, const double * __restrict__ a) {
    return sqrt(dot_fp64(n, a, a));
}

static void axpy_fp64(int n, double alpha, const double * __restrict__ x, double * __restrict__ y) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
    for (int i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

static void project_zero_mean(const CpuGeomSlot *s, double *v) {
    if (!s->is_singular || s->n_active <= 0) return;
    const int na = s->n_active;
    const int *act = s->active_rows;
    double sum = 0.0;
    for (int a = 0; a < na; ++a) sum += v[act[a]];
    double mean = sum / (double)na;
    for (int a = 0; a < na; ++a) v[act[a]] -= mean;
}

/* ============================================================================
 * Public Exact FP64 Flexible PCG Solve Entry Point
 * ============================================================================ */

int fds_cpu_geom_pres_solve(int slot_id, int n, const double *rhs_in, double *x_out) {
    if (fds_cpu_geom_get_solver_mode() == CPU_GEOM_SOLVER_OFF) return 0;

    geom_lock();
    CpuGeomSlot *s = (slot_id >= 0 && slot_id < g_slot_cap) ? g_slots[slot_id] : NULL;
    if (!s || !s->ready || s->n != n) {
        geom_unlock();
        return 0;
    }
    geom_unlock();

    double t0 = now_sec();

    /* Copy/flip RHS and project zero-mean if singular Neumann */
    double *rhs = s->rhs64;
    if (s->negated) {
        for (int i = 0; i < n; ++i) rhs[i] = -rhs_in[i];
    } else {
        memcpy(rhs, rhs_in, (size_t)n * sizeof(double));
    }
    if (s->is_singular) project_zero_mean(s, rhs);

    double b_norm = nrm2_fp64(n, rhs);
    if (!isfinite(b_norm)) {
        fprintf(stderr, " WARNING(cpu_geom_pres): slot=%d received non-finite RHS (b_norm=%g).\n",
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

    /* Warm start from persistent x_prev */
    double *x = x_out;
    memcpy(x, s->x_prev, (size_t)n * sizeof(double));
    if (s->is_singular) project_zero_mean(s, x);

    spmv_fp64(n, s->rp64, s->ci64, s->val64, x, s->Ap64);
    double r_norm2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:r_norm2) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
    for (int i = 0; i < n; ++i) {
        double ri = rhs[i] - s->Ap64[i];
        s->r64[i] = ri;
        r_norm2 += ri * ri;
    }
    double r_norm = sqrt(r_norm2);
    const double target = g_tol * b_norm;

    /* Reset warm start if worse than zero initial guess */
    if (!isfinite(r_norm) || r_norm > 1.5 * b_norm) {
        memset(x, 0, (size_t)n * sizeof(double));
        memcpy(s->r64, rhs, (size_t)n * sizeof(double));
        r_norm = b_norm;
    }

    int it = 0;
    int hist_len = 0;
    int hist_pos = 0;
    const int max_it = g_max_iter;
    double t_pre_acc = 0.0, t_spmv_acc = 0.0;

    while (r_norm > target && it < max_it) {
        /* 1. Preconditioner: z = M^{-1} r */
        double tp0 = now_sec();
        if (s->active_mode == CPU_GEOM_SOLVER_FFT_PCG && s->has_fft_pc) {
            apply_fft_schwarz_cpu(s, s->r64, s->z64);
        } else {
            apply_amg_precond_cpu(s, s->r64, s->z64, r_norm);
        }
        if (s->is_singular) project_zero_mean(s, s->z64);
        t_pre_acc += (now_sec() - tp0);

        /* 2. Fused Flexible PCG (Notay 2000) truncated A-orthogonalization (m = FPCG_TRUNC_M) */
        double * __restrict__ p_cur = s->p_hist[hist_pos];
        const double * __restrict__ z = s->z64;
        if (hist_len == 0) {
            memcpy(p_cur, z, (size_t)n * sizeof(double));
        } else if (hist_len == 1) {
            int i0 = (hist_pos - 1 + FPCG_TRUNC_M) % FPCG_TRUNC_M;
            const double * __restrict__ Ap0 = s->Ap_hist[i0];
            const double * __restrict__ p0  = s->p_hist[i0];
            double d0 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:d0) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) d0 += z[i] * Ap0[i];
            double b0 = -d0 / s->pAp_hist[i0];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) p_cur[i] = z[i] + b0 * p0[i];
        } else if (hist_len == 2) {
            int i0 = (hist_pos - 1 + FPCG_TRUNC_M) % FPCG_TRUNC_M;
            int i1 = (hist_pos - 2 + FPCG_TRUNC_M) % FPCG_TRUNC_M;
            const double * __restrict__ Ap0 = s->Ap_hist[i0];
            const double * __restrict__ Ap1 = s->Ap_hist[i1];
            const double * __restrict__ p0  = s->p_hist[i0];
            const double * __restrict__ p1  = s->p_hist[i1];
            double d0 = 0.0, d1 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:d0,d1) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) {
                double zi = z[i];
                d0 += zi * Ap0[i];
                d1 += zi * Ap1[i];
            }
            double b0 = -d0 / s->pAp_hist[i0];
            double b1 = -d1 / s->pAp_hist[i1];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) p_cur[i] = z[i] + b0 * p0[i] + b1 * p1[i];
        } else {
            int i0 = (hist_pos - 1 + FPCG_TRUNC_M) % FPCG_TRUNC_M;
            int i1 = (hist_pos - 2 + FPCG_TRUNC_M) % FPCG_TRUNC_M;
            int i2 = (hist_pos - 3 + FPCG_TRUNC_M) % FPCG_TRUNC_M;
            const double * __restrict__ Ap0 = s->Ap_hist[i0];
            const double * __restrict__ Ap1 = s->Ap_hist[i1];
            const double * __restrict__ Ap2 = s->Ap_hist[i2];
            const double * __restrict__ p0  = s->p_hist[i0];
            const double * __restrict__ p1  = s->p_hist[i1];
            const double * __restrict__ p2  = s->p_hist[i2];
            double d0 = 0.0, d1 = 0.0, d2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:d0,d1,d2) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) {
                double zi = z[i];
                d0 += zi * Ap0[i];
                d1 += zi * Ap1[i];
                d2 += zi * Ap2[i];
            }
            double b0 = -d0 / s->pAp_hist[i0];
            double b1 = -d1 / s->pAp_hist[i1];
            double b2 = -d2 / s->pAp_hist[i2];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) p_cur[i] = z[i] + b0 * p0[i] + b1 * p1[i] + b2 * p2[i];
        }

        /* 3. Exact FP64 Ap = A * p_cur */
        double * __restrict__ Ap_cur = s->Ap_hist[hist_pos];
        double ts0 = now_sec();
        spmv_fp64(n, s->rp64, s->ci64, s->val64, p_cur, Ap_cur);
        t_spmv_acc += (now_sec() - ts0);

        /* Fused dot(p_cur, Ap_cur) + dot(p_cur, r64) */
        double pAp = 0.0, pr = 0.0;
        double * __restrict__ r64 = s->r64;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:pAp,pr) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
        for (int i = 0; i < n; ++i) {
            double pi = p_cur[i];
            pAp += pi * Ap_cur[i];
            pr  += pi * r64[i];
        }
        if (pAp <= 1.0e-300 || !isfinite(pAp) || !isfinite(pr)) {
            if (hist_len == 0) break;
            hist_len = 0;
            it++;
            continue;
        }

        double alpha = pr / pAp;
        s->pAp_hist[hist_pos] = pAp;

        /* Fused update: x += alpha * p_cur, r -= alpha * Ap_cur, r_norm2 = ||r||^2 */
        double rn2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:rn2) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p_cur[i];
            double ri = r64[i] - alpha * Ap_cur[i];
            r64[i] = ri;
            rn2 += ri * ri;
        }
        r_norm = sqrt(rn2);
        it++;

        hist_pos = (hist_pos + 1) % FPCG_TRUNC_M;
        if (hist_len < FPCG_TRUNC_M - 1) hist_len++;

        /* Periodic true residual check every 25 iters OR at convergence */
        if (r_norm <= target || (it % 25) == 0) {
            if (s->is_singular) project_zero_mean(s, x);
            spmv_fp64(n, s->rp64, s->ci64, s->val64, x, s->Ap64);
            double tr2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:tr2) schedule(static) if (n >= OMP_MIN_N_VEC)
#endif
            for (int i = 0; i < n; ++i) {
                double ri = rhs[i] - s->Ap64[i];
                s->r64[i] = ri;
                tr2 += ri * ri;
            }
            r_norm = sqrt(tr2);
            if (r_norm <= target) break;
        }
    }

    if (s->is_singular) project_zero_mean(s, x);
    double rel_res = r_norm / b_norm;
    const double strict_accept = (10.0 * g_tol > 1.0e-11) ? (10.0 * g_tol) : 1.0e-11;

    /* Exact FP64 Jacobi-CG rescue pass if preconditioner stalled above strict_accept */
    if (!isfinite(rel_res) || rel_res > strict_accept) {
        if (!isfinite(rel_res)) {
            memset(x, 0, (size_t)n * sizeof(double));
            memcpy(s->r64, rhs, (size_t)n * sizeof(double));
            r_norm = b_norm;
        }
        double *p_cg = s->p_hist[0];
        double *z_cg = s->z64;
        double *Ap_cg = s->Ap64;
        for (int i = 0; i < n; ++i) z_cg[i] = s->r64[i] * s->dinv64[i];
        if (s->is_singular) project_zero_mean(s, z_cg);
        memcpy(p_cg, z_cg, (size_t)n * sizeof(double));
        double rz = dot_fp64(n, s->r64, z_cg);
        int rescue_max = (2 * n < 2000) ? (2 * n) : 2000;
        if (rescue_max < 200) rescue_max = 200;

        for (int rit = 0; rit < rescue_max && r_norm > target && isfinite(rz) && rz > 1.0e-300; ++rit) {
            spmv_fp64(n, s->rp64, s->ci64, s->val64, p_cg, Ap_cg);
            double pAp = dot_fp64(n, p_cg, Ap_cg);
            if (!isfinite(pAp) || pAp <= 1.0e-300) break;
            double alpha = rz / pAp;
            axpy_fp64(n, alpha, p_cg, x);
            axpy_fp64(n, -alpha, Ap_cg, s->r64);
            r_norm = nrm2_fp64(n, s->r64);
            it++;
            if (r_norm <= target) break;
            for (int i = 0; i < n; ++i) z_cg[i] = s->r64[i] * s->dinv64[i];
            if (s->is_singular) project_zero_mean(s, z_cg);
            double rz_new = dot_fp64(n, s->r64, z_cg);
            if (!isfinite(rz_new) || rz_new <= 1.0e-300) break;
            double beta = rz_new / rz;
            for (int i = 0; i < n; ++i) p_cg[i] = z_cg[i] + beta * p_cg[i];
            rz = rz_new;
        }
        if (s->is_singular) project_zero_mean(s, x);
        spmv_fp64(n, s->rp64, s->ci64, s->val64, x, s->Ap64);
        double tr2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double ri = rhs[i] - s->Ap64[i];
            s->r64[i] = ri;
            tr2 += ri * ri;
        }
        r_norm = sqrt(tr2);
        rel_res = r_norm / b_norm;
    }

    const double hard_fail = (100.0 * g_tol > 1.0e-10) ? (100.0 * g_tol) : 1.0e-10;
    if (!isfinite(rel_res) || rel_res > hard_fail) {
        fprintf(stderr, " WARNING(cpu_geom_pres): slot=%d did not converge (it=%d, rel_res=%.2e, tol=%.2e); falling back.\n",
                slot_id, it, rel_res, g_tol);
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

/* ============================================================================
 * Fallback CSR Export & Lifecycle Cleanup
 * ============================================================================ */

int fds_cpu_geom_pres_get_csr_info(int slot_id, int *out_n, int *out_nnz) {
    geom_lock();
    CpuGeomSlot *s = (slot_id >= 0 && slot_id < g_slot_cap) ? g_slots[slot_id] : NULL;
    if (!s || !s->ready) {
        geom_unlock();
        if (out_n) *out_n = 0;
        if (out_nnz) *out_nnz = 0;
        return 0;
    }
    if (out_n) *out_n = s->n;
    if (out_nnz) *out_nnz = s->nnz;
    geom_unlock();
    return 1;
}

int fds_cpu_geom_pres_get_csr_data(int slot_id, int *out_rp, int *out_ci, double *out_val) {
    geom_lock();
    CpuGeomSlot *s = (slot_id >= 0 && slot_id < g_slot_cap) ? g_slots[slot_id] : NULL;
    if (!s || !s->ready || !out_rp || !out_ci || !out_val) {
        geom_unlock();
        return 0;
    }
    memcpy(out_rp, s->rp64, (size_t)(s->n + 1) * sizeof(int));
    memcpy(out_ci, s->ci64, (size_t)s->nnz * sizeof(int));
    if (s->negated) {
        for (int k = 0; k < s->nnz; ++k) out_val[k] = -s->val64[k];
    } else {
        memcpy(out_val, s->val64, (size_t)s->nnz * sizeof(double));
    }
    geom_unlock();
    return 1;
}

void fds_cpu_geom_pres_free(int slot_id) {
    geom_lock();
    if (slot_id >= 0 && slot_id < g_slot_cap && g_slots[slot_id]) {
        free_cpu_geom_slot(g_slots[slot_id]);
        free(g_slots[slot_id]);
        g_slots[slot_id] = NULL;
    }
    geom_unlock();
}

void fds_cpu_geom_pres_shutdown(void) {
    geom_lock();
    if (g_slots) {
        for (int i = 0; i < g_slot_cap; ++i) {
            if (g_slots[i]) {
                free_cpu_geom_slot(g_slots[i]);
                free(g_slots[i]);
                g_slots[i] = NULL;
            }
        }
        free(g_slots);
        g_slots = NULL;
        g_slot_cap = 0;
    }
    geom_unlock();
}
