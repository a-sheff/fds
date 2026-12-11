// Source/metal_solver_shared.h
// Shared Apple Silicon Metal / Accelerate state and helpers across modular .m files.
#ifndef FDS_METAL_SOLVER_SHARED_H
#define FDS_METAL_SOLVER_SHARED_H

#ifdef WITH_APPLE_SILICON

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#define FDS_BACKEND_CPU   0
#define FDS_BACKEND_ACCEL 1
#define FDS_BACKEND_METAL 2

#define FDS_APPLE_PAGE_ALIGN 16384UL

int fds_apple_get_mode(void);
int fds_metal_ensure_ready(void);
id<MTLDevice> fds_metal_get_device(void);
id<MTLCommandQueue> fds_metal_get_queue(void);
void *fds_metal_shared_alloc(size_t nbytes, size_t *out_aligned_bytes);
id<MTLBuffer> fds_metal_wrap_shared_buf(void *ptr, size_t aligned_bytes);
id<MTLBuffer> fds_metal_wrap_shared_buf_owned(void *ptr, size_t aligned_bytes);
void fds_metal_fast_f64_to_f32(const double *src, float *dst, size_t n);
void fds_metal_fast_f32_to_f64(const float *src, double *dst, size_t n);

// Dispatch/pipeline safety & portability helpers (GPU-H9, GPU-M5)
NSUInteger fds_metal_clamp_tgs_1d(id<MTLComputePipelineState> pso, NSUInteger requested);
MTLSize fds_metal_clamp_tgs_3d(id<MTLComputePipelineState> pso, NSUInteger tx, NSUInteger ty, NSUInteger tz);
int fds_metal_check_cb(id<MTLCommandBuffer> cb, const char *label);
void fds_metal_set_math_mode(MTLCompileOptions *opts, int use_fast);

// Persistent MTLBinaryArchive disk shader pipeline cache (D1-4)
id fds_metal_archive_open(id<MTLDevice> dev, const char *tag,
                          const char *const *srcs, int n_srcs, int math_mode);
id<MTLComputePipelineState> fds_metal_make_pso_cached(id<MTLDevice> dev,
                                                      id<MTLLibrary> lib,
                                                      NSString *fn_name,
                                                      id archive_ctx,
                                                      NSError *__autoreleasing *err_out);
void fds_metal_archive_finish(id archive_ctx);

// Guarded Metal 4 (macOS 26+) reusable command queue / allocator / argument-table engine (D1-4)
typedef struct {
    int active;
    int has_slot_res;
    int overflow;
} FdsMetal4Session;

int fds_metal4_available(void);
id fds_metal4_make_residency_set(id<MTLBuffer> const *bufs, int count, const char *label);
int fds_metal4_begin(FdsMetal4Session *sess, id extra_res_set);
void fds_metal4_bind_buf(FdsMetal4Session *sess, id<MTLBuffer> buf, NSUInteger offset, NSUInteger idx);
void fds_metal4_bind_bytes(FdsMetal4Session *sess, const void *data, size_t len, NSUInteger idx);
void fds_metal4_set_tg_mem(FdsMetal4Session *sess, NSUInteger len, NSUInteger idx);
void fds_metal4_dispatch_1d(FdsMetal4Session *sess, id<MTLComputePipelineState> pso, uint32_t n);
void fds_metal4_dispatch_threads(FdsMetal4Session *sess, id<MTLComputePipelineState> pso,
                                 MTLSize grid, MTLSize tg);
void fds_metal4_barrier(FdsMetal4Session *sess);
int fds_metal4_commit_and_wait(FdsMetal4Session *sess, const char *label);
void fds_metal4_abort(FdsMetal4Session *sess);

// Explicit command-buffer step batching hooks (D1-4)
void fds_apple_begin_step_batch(int nm);
void fds_apple_flush_step_batch(int nm);

// Accessors to already-uploaded Metal global lookup tables (ARC-safe __strong out params; GPU-H9, GPU-M4)
int fds_metal_get_thermo_mu_bufs(
    id<MTLBuffer> __strong *out_mursqmw, id<MTLBuffer> __strong *out_rsq_mw,
    int *out_i_max_temp, int *out_n_tracked);
int fds_metal_get_ht1d_matl_bufs(
    id<MTLBuffer> __strong *out_mat_k_s, id<MTLBuffer> __strong *out_mat_c_s,
    int *out_i_max_temp, int *out_n_matl);

// Standalone 3D Fishpak spectral solve on uniform grid (L x M x N) with standard Fishpak BCs
// (0=periodic, 1=Dir-Dir, 2=Dir-Neu, 3=Neu-Neu, 4=Neu-Dir) for FFT-preconditioned GEOM PCG.
// Uses dedicated spectral cache table (no NM collision) + Metal / Accelerate AMX basis engine.
// Returns 1 on success, 0 on failure.
int fds_metal_spectral_pois3d(
    int slot_id,
    int L, int M, int N,
    int lbc, int mbc, int nbc,
    double dx, double dy, double dz,
    double *rhs_inout);

// Free a spectral slot when solver is torn down
void fds_metal_spectral_pois3d_free(int slot_id);

// Clean teardown of all Metal/Accelerate caches across modules (GPU-M14)
void fds_apple_shutdown(void);
void fds_apple_ext_shutdown(void);
void fds_apple_geom_pres_shutdown(void);

#endif // WITH_APPLE_SILICON
#endif // FDS_METAL_SOLVER_SHARED_H
