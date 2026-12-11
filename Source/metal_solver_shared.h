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
