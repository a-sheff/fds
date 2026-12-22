// =============================================================================
// Prototype 7: Apple Metal GPU Compute Library for FDS Radiation & Wall Solver
// File: Source/metal_rad_wall.mm
//
// Implements hardware-executed Apple Silicon Metal compute shaders with unified
// zero-copy MTLResourceStorageModeShared buffers:
//   1. metal_swg10_wavefront_sweep      : Batched Multi-Band (SWG-10) x
//      Multi-Angle 3D Tile-Wavefront FVM RTE Sweep
//   2. metal_target_reverse_pmc         : Massively Parallel Backward Reverse
//      Photon Monte Carlo (rPMC) with 2D R2 QMC + 3D Amanatides-Woo DDA
//   3. metal_wall_pyrolysis_thomas_soa  : Batched Structure-of-Arrays (SoA) 1D
//      Multi-Layer Arrhenius Solid Pyrolysis + Crank-Nicolson Thomas Solver
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <unistd.h>

namespace {

// -----------------------------------------------------------------------------
// Parameter structs shared with Metal Shading Language (MSL)
// -----------------------------------------------------------------------------
struct alignas(16) SwgSweepParams {
    int32_t  nx;
    int32_t  ny;
    int32_t  nz;
    int32_t  ntx;
    int32_t  nty;
    int32_t  ntz;
    int32_t  n_bands;
    int32_t  max_streams;
    uint32_t plane_offset;
    uint32_t face_x_oct_stride;
    uint32_t face_y_oct_stride;
    uint32_t face_z_oct_stride;
};

struct alignas(16) SwgOctantInfo {
    int32_t istep;
    int32_t jstep;
    int32_t kstep;
    int32_t x_bnd_face;
    int32_t y_bnd_face;
    int32_t z_bnd_face;
    int32_t n_oct_angles;
    int32_t n_streams;
    int32_t angle_offset;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};

struct alignas(16) SwgAngleParam {
    float adlx;
    float adly;
    float adlz;
    float rsa;
};

struct alignas(8) TileCoord {
    uint16_t tu;
    uint16_t tv;
    uint16_t tw;
    uint16_t pad;
};

struct alignas(16) RpmcParams {
    int32_t  nx;
    int32_t  ny;
    int32_t  nz;
    int32_t  n_targets;
    int32_t  n_rays;
    int32_t  n_bands;
    uint32_t seed;
    int32_t  use_hash_shift;
};

struct alignas(16) PyroThomasParams {
    int32_t n_walls;
    int32_t nwp;
    int32_t n_matl;
    int32_t n_substeps;
    float   dt_sub;
    float   dxf;
    float   dxb;
    float   sigma;
    float   r0_gas;
    float   tmp_min;
    float   tmp_max;
    float   pad0;
};

struct alignas(16) MatlPropGPU {
    float   rho_ref;
    float   k_s0;
    float   k_s_slope;
    float   c_s0;
    float   c_s_slope;
    float   log_a_pyro;    // ln(A_PYRO) computed in FP64 (<= -1e20 if inactive)
    float   e_pyro;
    float   n_s_pyro;
    float   nu_char;
    float   nu_gas;
    float   h_r_pyro;
    int32_t char_matl_idx; // 0-based index of residue material, or -1 if none
};

// -----------------------------------------------------------------------------
// Embedded Metal Shading Language (MSL) Compute Kernels
// -----------------------------------------------------------------------------
static const char* kMetalShaderSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constant float PI_F   = 3.14159265358979323846f;
constant float TWOPI_F = 6.28318530717958647692f;
constant float RFPI_F = 0.07957747154594766788f; // 1 / (4 * pi)

struct SwgSweepParams {
    int  nx;
    int  ny;
    int  nz;
    int  ntx;
    int  nty;
    int  ntz;
    int  n_bands;
    int  max_streams;
    uint plane_offset;
    uint face_x_oct_stride;
    uint face_y_oct_stride;
    uint face_z_oct_stride;
};

struct SwgOctantInfo {
    int istep;
    int jstep;
    int kstep;
    int x_bnd_face;
    int y_bnd_face;
    int z_bnd_face;
    int n_oct_angles;
    int n_streams;
    int angle_offset;
    int pad0;
    int pad1;
    int pad2;
};

struct SwgAngleParam {
    float adlx;
    float adly;
    float adlz;
    float rsa;
};

struct TileCoord {
    ushort tu;
    ushort tv;
    ushort tw;
    ushort pad;
};

kernel void metal_zero_float_buffer(
    device float* buf [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        buf[gid] = 0.0f;
    }
}

// =============================================================================
// KERNEL 1: 8-Octant Fused Multi-Band (SWG-10) x Multi-Angle 3D Tile-Wavefront
// Launches ALL 8 octants concurrently (tgp.z = 0..7) on each 4x4x16 macro-tile
// wavefront plane (tu + tv + tw = plane), keeping z_carry in registers across
// 4x4x4 sub-slabs and reusing dynamic tg_src SRAM in-place for high occupancy.
// =============================================================================
kernel void metal_swg10_wavefront_sweep(
    device const float*          extcoe        [[buffer(0)]],
    device const float*          rte_source    [[buffer(1)]],
    device const int*            solid_mask    [[buffer(2)]],
    device const float*          dx_arr        [[buffer(3)]],
    device const float*          dy_arr        [[buffer(4)]],
    device const float*          dz_arr        [[buffer(5)]],
    device const float*          bnd_intensity [[buffer(6)]],
    constant SwgAngleParam*      all_angles    [[buffer(7)]],
    device const TileCoord*      tile_list     [[buffer(8)]],
    device float*                face_x_all    [[buffer(9)]],
    device float*                face_y_all    [[buffer(10)]],
    device float*                face_z_all    [[buffer(11)]],
    device atomic_float*         uiid_atomic   [[buffer(12)]],
    constant SwgSweepParams&     P             [[buffer(13)]],
    constant SwgOctantInfo*      oct_infos     [[buffer(14)]],
    threadgroup float*           tg_mem        [[threadgroup(0)]],
    uint3                        tgp           [[threadgroup_position_in_grid]],
    uint3                        tid3          [[thread_position_in_threadgroup]],
    uint3                        tgs3          [[threads_per_threadgroup]])
{
    const uint oct = tgp.z;
    const SwgOctantInfo O = oct_infos[oct];
    if (O.n_oct_angles <= 0) return;

    const uint tid = tid3.x;
    const uint tg_size = tgs3.x;
    const uint n_streams = uint(O.n_streams);
    const uint n_bands = uint(P.n_bands);
    const uint n_oct_angles = uint(O.n_oct_angles);
    const uint n_cells = uint(P.nx) * uint(P.ny) * uint(P.nz);

    device float* face_x = face_x_all + oct * P.face_x_oct_stride;
    device float* face_y = face_y_all + oct * P.face_y_oct_stride;
    device float* face_z = face_z_all + oct * P.face_z_oct_stride;

    const TileCoord tc = tile_list[P.plane_offset + tgp.y];
    const int tu = int(tc.tu);
    const int tv = int(tc.tv);
    const int tw = int(tc.tw);

    const int wz_rem = P.nz - tw * 16;
    if (wz_rem <= 0) return;
    const int n_sub_tw = (min(16, wz_rem) + 3) / 4;

    const int lu_max = min(4, P.nx - tu * 4);
    const int lv_max = min(4, P.ny - tv * 4);

    // Dynamic on-chip SRAM sized to actual n_bands (5.4 KB for SWG-10 -> 3x occupancy).
    // Layout of c_lin = (lw * 4 + lv) * 4 + lu makes lu (physical X, stride-1 in Fortran!)
    // the contiguous inner index for coalesced DRAM cache-line loads and stores.
    threadgroup float* tg_ext   = tg_mem;
    threadgroup float* tg_src   = tg_mem + n_bands * 64u;
    threadgroup float* tg_slice = tg_mem + 2u * n_bands * 64u;
    threadgroup int   tg_solid[64];
    threadgroup float tg_dx[4];
    threadgroup float tg_dy[4];
    threadgroup float tg_dz[4];

    if (tid < 4u) {
        int u = tu * 4 + int(tid);
        int v = tv * 4 + int(tid);
        int ip = (O.istep == 1) ? u : (P.nx - 1 - u);
        int jp = (O.jstep == 1) ? v : (P.ny - 1 - v);
        tg_dx[tid] = (int(tid) < lu_max) ? dx_arr[ip] : 0.0f;
        tg_dy[tid] = (int(tid) < lv_max) ? dy_arr[jp] : 0.0f;
    }

    const bool active = (tid < n_streams);
    uint band_idx = 0u;
    uint ang_idx  = 1u;
    float adlx = 0.0f, adly = 0.0f, adlz = 0.0f, rsa = 0.0f;
    float bnd_x = 0.0f, bnd_y = 0.0f, bnd_z = 0.0f;
    float x_up[4][4];
    float z_carry[4][4];

    if (active) {
        band_idx = tid / n_oct_angles;
        ang_idx  = tid % n_oct_angles;
        SwgAngleParam ap = all_angles[uint(O.angle_offset) + ang_idx];
        adlx = ap.adlx;
        adly = ap.adly;
        adlz = ap.adlz;
        rsa  = ap.rsa;

        bnd_x = bnd_intensity[band_idx * 6u + uint(O.x_bnd_face)];
        bnd_y = bnd_intensity[band_idx * 6u + uint(O.y_bnd_face)];
        bnd_z = bnd_intensity[band_idx * 6u + uint(O.z_bnd_face)];

        for (int lu = 0; lu < lu_max; ++lu) {
            int u = tu * 4 + lu;
            for (int lv = 0; lv < lv_max; ++lv) {
                int v = tv * 4 + lv;
                z_carry[lu][lv] = (tw == 0)
                    ? bnd_z
                    : face_z[((uint(u) * uint(P.ny) + uint(v)) * n_streams) + tid];
            }
        }
    }

    const bool use_simd_shuffle = (n_oct_angles <= 32u) && ((32u % n_oct_angles) == 0u);
    const uint total_tile_band = n_bands * 64u;

    for (int sub_tw = 0; sub_tw < n_sub_tw; ++sub_tw) {
        const int w_base = tw * 16 + sub_tw * 4;
        const int lw_max = min(4, P.nz - w_base);

        if (sub_tw > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < 4u) {
            int w = w_base + int(tid);
            int kp = (O.kstep == 1) ? w : (P.nz - 1 - w);
            tg_dz[tid] = (int(tid) < lw_max) ? dz_arr[kp] : 0.0f;
        }

        for (uint c_lin = tid; c_lin < 64u; c_lin += tg_size) {
            int lu = int(c_lin & 3u);
            int lv = int((c_lin >> 2) & 3u);
            int lw = int(c_lin >> 4);
            if (lu < lu_max && lv < lv_max && lw < lw_max) {
                int u = tu * 4 + lu;
                int v = tv * 4 + lv;
                int w = w_base + lw;
                int ip = (O.istep == 1) ? u : (P.nx - 1 - u);
                int jp = (O.jstep == 1) ? v : (P.ny - 1 - v);
                int kp = (O.kstep == 1) ? w : (P.nz - 1 - w);
                uint g_cell = (uint(kp) * uint(P.ny) + uint(jp)) * uint(P.nx) + uint(ip);
                tg_solid[c_lin] = solid_mask[g_cell];
            } else {
                tg_solid[c_lin] = 1;
            }
        }

        // Coalesced load: adjacent threads (c_lin & 3 == lu) read adjacent physical X cells!
        for (uint idx = tid; idx < total_tile_band; idx += tg_size) {
            uint b     = idx >> 6;
            uint c_lin = idx & 63u;
            int lu = int(c_lin & 3u);
            int lv = int((c_lin >> 2) & 3u);
            int lw = int(c_lin >> 4);
            if (lu < lu_max && lv < lv_max && lw < lw_max) {
                int u = tu * 4 + lu;
                int v = tv * 4 + lv;
                int w = w_base + lw;
                int ip = (O.istep == 1) ? u : (P.nx - 1 - u);
                int jp = (O.jstep == 1) ? v : (P.ny - 1 - v);
                int kp = (O.kstep == 1) ? w : (P.nz - 1 - w);
                uint g_idx = b * n_cells + (uint(kp) * uint(P.ny) + uint(jp)) * uint(P.nx) + uint(ip);
                tg_ext[idx] = extcoe[g_idx];
                tg_src[idx] = rte_source[g_idx];
            } else {
                tg_ext[idx] = 0.0f;
                tg_src[idx] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (int lv = 0; lv < lv_max; ++lv) {
                int v = tv * 4 + lv;
                for (int lw = 0; lw < lw_max; ++lw) {
                    int w = w_base + lw;
                    x_up[lv][lw] = (tu == 0)
                        ? bnd_x
                        : face_x[((uint(v) * uint(P.nz) + uint(w)) * n_streams) + tid];
                }
            }
        }

        if (use_simd_shuffle) {
            for (int lu = 0; lu < lu_max; ++lu) {
                const int u  = tu * 4 + lu;
                const float dx_val = tg_dx[lu];

                float y_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (active) {
                    for (int lw = 0; lw < lw_max; ++lw) {
                        int w = w_base + lw;
                        y_up[lw] = (tv == 0)
                            ? bnd_y
                            : face_y[((uint(u) * uint(P.nz) + uint(w)) * n_streams) + tid];
                    }
                }

                for (int lv = 0; lv < lv_max; ++lv) {
                    const float dy_val = tg_dy[lv];
                    float z_up = active ? z_carry[lu][lv] : 0.0f;

                    for (int lw = 0; lw < lw_max; ++lw) {
                        const float dz_val = tg_dz[lw];
                        const uint c_lin = uint((lw * 4 + lv) * 4 + lu);
                        const int is_solid = tg_solid[c_lin];
                        float contrib = 0.0f;

                        if (active) {
                            uint sb_idx = band_idx * 64u + c_lin;
                            float il_new;
                            if (is_solid != 0) {
                                il_new = tg_src[sb_idx];
                            } else {
                                float vc = dx_val * dy_val * dz_val;
                                float ax = dy_val * dz_val * adlx;
                                float ay = dx_val * dz_val * adly;
                                float az = dx_val * dy_val * adlz;
                                float a_sum = ax + ay + az;
                                float aiu_sum = ax * x_up[lv][lw] + ay * y_up[lw] + az * z_up;
                                float ext = tg_ext[sb_idx];
                                float src = tg_src[sb_idx];
                                float rap = 1.0f / (a_sum + ext * vc * rsa);
                                il_new = max(0.0f, rap * (aiu_sum + vc * rsa * RFPI_F * src));
                                contrib = rsa * il_new;
                            }
                            x_up[lv][lw] = il_new;
                            y_up[lw]     = il_new;
                            z_up         = il_new;
                        }

                        for (uint offset = n_oct_angles >> 1; offset > 0u; offset >>= 1) {
                            contrib += simd_shuffle_down(contrib, ushort(offset));
                        }

                        // All lanes of band_idx lie within one SIMD group and have finished
                        // reading tg_src[sb_idx]; overwrite tg_src in-place for coalesced flush.
                        if (active && ang_idx == 0u && is_solid == 0) {
                            tg_src[band_idx * 64u + c_lin] = contrib;
                        }
                    }

                    if (active) {
                        z_carry[lu][lv] = z_up;
                    }
                }

                if (active && (tv + 1 < P.nty)) {
                    for (int lw = 0; lw < lw_max; ++lw) {
                        int w = w_base + lw;
                        face_y[((uint(u) * uint(P.nz) + uint(w)) * n_streams) + tid] = y_up[lw];
                    }
                }
            }

            // Single barrier then coalesced flush of tg_src (adjacent threads -> adjacent ip!)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < total_tile_band; idx += tg_size) {
                uint b     = idx >> 6;
                uint c_lin = idx & 63u;
                int lu = int(c_lin & 3u);
                int lv = int((c_lin >> 2) & 3u);
                int lw = int(c_lin >> 4);
                if (lu < lu_max && lv < lv_max && lw < lw_max && tg_solid[c_lin] == 0) {
                    float val = tg_src[idx];
                    int u = tu * 4 + lu;
                    int v = tv * 4 + lv;
                    int w = w_base + lw;
                    int ip = (O.istep == 1) ? u : (P.nx - 1 - u);
                    int jp = (O.jstep == 1) ? v : (P.ny - 1 - v);
                    int kp = (O.kstep == 1) ? w : (P.nz - 1 - w);
                    uint g_cell = (uint(kp) * uint(P.ny) + uint(jp)) * uint(P.nx) + uint(ip);
                    atomic_fetch_add_explicit(&uiid_atomic[b * n_cells + g_cell],
                                              val, memory_order_relaxed);
                }
            }
        } else {
            for (int lu = 0; lu < lu_max; ++lu) {
                const int u  = tu * 4 + lu;
                const int ip = (O.istep == 1) ? u : (P.nx - 1 - u);
                if (active) {
                    float dx_val = tg_dx[lu];
                    float y_up[4];
                    for (int lw = 0; lw < lw_max; ++lw) {
                        int w = w_base + lw;
                        y_up[lw] = (tv == 0)
                            ? bnd_y
                            : face_y[((uint(u) * uint(P.nz) + uint(w)) * n_streams) + tid];
                    }
                    for (int lv = 0; lv < lv_max; ++lv) {
                        float dy_val = tg_dy[lv];
                        float z_up = z_carry[lu][lv];
                        for (int lw = 0; lw < lw_max; ++lw) {
                            float dz_val = tg_dz[lw];
                            uint c_lin = uint((lw * 4 + lv) * 4 + lu);
                            uint c16 = uint(lv * 4 + lw);
                            uint sb_idx = band_idx * 64u + c_lin;
                            float il_new;
                            if (tg_solid[c_lin] != 0) {
                                il_new = tg_src[sb_idx];
                                tg_slice[c16 * n_streams + tid] = 0.0f;
                            } else {
                                float vc = dx_val * dy_val * dz_val;
                                float ax = dy_val * dz_val * adlx;
                                float ay = dx_val * dz_val * adly;
                                float az = dx_val * dy_val * adlz;
                                float a_sum = ax + ay + az;
                                float aiu_sum = ax * x_up[lv][lw] + ay * y_up[lw] + az * z_up;
                                float ext = tg_ext[sb_idx];
                                float src = tg_src[sb_idx];
                                float rap = 1.0f / (a_sum + ext * vc * rsa);
                                il_new = max(0.0f, rap * (aiu_sum + vc * rsa * RFPI_F * src));
                                tg_slice[c16 * n_streams + tid] = rsa * il_new;
                            }
                            x_up[lv][lw] = il_new;
                            y_up[lw]     = il_new;
                            z_up         = il_new;
                        }
                        z_carry[lu][lv] = z_up;
                    }
                    if (tv + 1 < P.nty) {
                        for (int lw = 0; lw < lw_max; ++lw) {
                            int w = w_base + lw;
                            face_y[((uint(u) * uint(P.nz) + uint(w)) * n_streams) + tid] = y_up[lw];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint slice_items = uint(lv_max * lw_max) * n_bands;
                for (uint item = tid; item < slice_items; item += tg_size) {
                    uint b = item % n_bands;
                    uint c_idx = item / n_bands;
                    int lv = int(c_idx) / lw_max;
                    int lw = int(c_idx) % lw_max;
                    uint c16 = uint(lv * 4 + lw);
                    float sum_u = 0.0f;
                    uint base = c16 * n_streams + b * n_oct_angles;
                    for (uint a = 0; a < n_oct_angles; ++a) {
                        sum_u += tg_slice[base + a];
                    }
                    int v = tv * 4 + lv;
                    int w = w_base + lw;
                    int jp = (O.jstep == 1) ? v : (P.ny - 1 - v);
                    int kp = (O.kstep == 1) ? w : (P.nz - 1 - w);
                    uint g_cell = (uint(kp) * uint(P.ny) + uint(jp)) * uint(P.nx) + uint(ip);
                    atomic_fetch_add_explicit(&uiid_atomic[b * n_cells + g_cell],
                                              sum_u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (active && (tu + 1 < P.ntx)) {
            for (int lv = 0; lv < lv_max; ++lv) {
                int v = tv * 4 + lv;
                for (int lw = 0; lw < lw_max; ++lw) {
                    int w = w_base + lw;
                    face_x[((uint(v) * uint(P.nz) + uint(w)) * n_streams) + tid] = x_up[lv][lw];
                }
            }
        }
    }

    if (active && (tw + 1 < P.ntz)) {
        for (int lu = 0; lu < lu_max; ++lu) {
            int u = tu * 4 + lu;
            for (int lv = 0; lv < lv_max; ++lv) {
                int v = tv * 4 + lv;
                face_z[((uint(u) * uint(P.ny) + uint(v)) * n_streams) + tid] = z_carry[lu][lv];
            }
        }
    }
}

// =============================================================================
// KERNEL 2: Backward Target-Patch Reverse Photon Monte Carlo (rPMC)
// 2D R2 Low-Discrepancy Quasi-Monte Carlo cosine-weighted hemisphere sampling
// (Malley's method) + 3D Amanatides-Woo fast voxel traversal across all
// spectral bands simultaneously.
// =============================================================================
struct RpmcParams {
    int  nx;
    int  ny;
    int  nz;
    int  n_targets;
    int  n_rays;
    int  n_bands;
    uint seed;
    int  use_hash_shift;
};

inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

kernel void metal_target_reverse_pmc(
    device const float*      x_grid        [[buffer(0)]],
    device const float*      y_grid        [[buffer(1)]],
    device const float*      z_grid        [[buffer(2)]],
    device const float*      extcoe        [[buffer(3)]],
    device const float*      rte_source    [[buffer(4)]],
    device const int*        solid_mask    [[buffer(5)]],
    device const float*      bnd_intensity [[buffer(6)]],
    device const float*      target_pos    [[buffer(7)]], // (3, n_targets)
    device const float*      target_norm   [[buffer(8)]], // (3, n_targets)
    device const int*        target_ijk    [[buffer(9)]], // (3, n_targets), 0-based gas voxel
    device float*            inrad_band    [[buffer(10)]],// (n_targets, n_bands) Fortran SoA
    device float*            q_rad_in      [[buffer(11)]],// (n_targets)
    constant RpmcParams&     P             [[buffer(12)]],
    uint                     tgp_id        [[threadgroup_position_in_grid]],
    uint                     tid           [[thread_position_in_threadgroup]],
    uint                     tg_size       [[threads_per_threadgroup]],
    uint                     simd_lane     [[thread_index_in_simdgroup]],
    uint                     simd_id       [[simdgroup_index_in_threadgroup]])
{
    const int iw = int(tgp_id);
    if (iw >= P.n_targets) return;

    const uint n_bands = uint(P.n_bands);
    const uint n_cells = uint(P.nx) * uint(P.ny) * uint(P.nz);

    // Target patch origin, inward gas normal, and starting gas cell
    const float px = target_pos[iw * 3 + 0];
    const float py = target_pos[iw * 3 + 1];
    const float pz = target_pos[iw * 3 + 2];

    const float nx_w = target_norm[iw * 3 + 0];
    const float ny_w = target_norm[iw * 3 + 1];
    const float nz_w = target_norm[iw * 3 + 2];

    // Build deterministic orthonormal tangent basis (t1, t2, n)
    float3 n_vec = normalize(float3(nx_w, ny_w, nz_w));
    float3 up_ref = (abs(n_vec.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 t1 = normalize(cross(up_ref, n_vec));
    float3 t2 = cross(n_vec, t1);

    const int ix0 = target_ijk[iw * 3 + 0];
    const int iy0 = target_ijk[iw * 3 + 1];
    const int iz0 = target_ijk[iw * 3 + 2];

    // 32-bit fixed-point 2D R2 low-discrepancy constants:
    // round(2^32 / phi_2) and round(2^32 / phi_2^2), phi_2 = 1.324717957244746
    const uint ALPHA1_U32 = 3242174889u;
    const uint ALPHA2_U32 = 2447445414u;
    const float INV_2P32  = 2.3283064365386963e-10f;

    uint shift1 = 0u;
    uint shift2 = 0u;
    if (P.use_hash_shift != 0) {
        shift1 = pcg_hash(uint(iw) * 1664525u + P.seed * 1013904223u + 17u);
        shift2 = pcg_hash(uint(iw) * 22695477u + P.seed * 69069u + 97u);
    }

    float accum_band[16];
    for (uint b = 0; b < n_bands; ++b) {
        accum_band[b] = 0.0f;
    }

    for (int iray = int(tid); iray < P.n_rays; iray += int(tg_size)) {
        uint r_idx = uint(iray + 1);
        float u1 = float(shift1 + r_idx * ALPHA1_U32) * INV_2P32;
        float u2 = float(shift2 + r_idx * ALPHA2_U32) * INV_2P32;
        u1 = clamp(u1, 1.0e-7f, 1.0f - 1.0e-7f);

        // Malley's cosine-weighted hemisphere sampling
        float cos_theta = sqrt(max(0.0f, 1.0f - u1));
        float sin_theta = sqrt(max(0.0f, u1));
        float phi = TWOPI_F * u2;

        float3 d = (sin_theta * cos(phi)) * t1
                 + (sin_theta * sin(phi)) * t2
                 + cos_theta * n_vec;

        int ix = ix0;
        int iy = iy0;
        int iz = iz0;

        int step_x = (d.x >= 0.0f) ? 1 : -1;
        int step_y = (d.y >= 0.0f) ? 1 : -1;
        int step_z = (d.z >= 0.0f) ? 1 : -1;

        float inv_dx = (abs(d.x) > 1.0e-12f) ? (1.0f / d.x) : 0.0f;
        float inv_dy = (abs(d.y) > 1.0e-12f) ? (1.0f / d.y) : 0.0f;
        float inv_dz = (abs(d.z) > 1.0e-12f) ? (1.0f / d.z) : 0.0f;

        int gx = (step_x > 0) ? (ix + 1) : ix;
        int gy = (step_y > 0) ? (iy + 1) : iy;
        int gz = (step_z > 0) ? (iz + 1) : iz;

        float t_max_x = (abs(d.x) > 1.0e-12f) ? max(0.0f, (x_grid[gx] - px) * inv_dx) : 1.0e30f;
        float t_max_y = (abs(d.y) > 1.0e-12f) ? max(0.0f, (y_grid[gy] - py) * inv_dy) : 1.0e30f;
        float t_max_z = (abs(d.z) > 1.0e-12f) ? max(0.0f, (z_grid[gz] - pz) * inv_dz) : 1.0e30f;

        float I_ray[16];
        float T_ray[16];
        for (uint b = 0; b < n_bands; ++b) {
            I_ray[b] = 0.0f;
            T_ray[b] = 1.0f;
        }

        float t_curr = 0.0f;
        int hit_face = -1;
        int max_steps = P.nx + P.ny + P.nz + 4;

        for (int step = 0; step < max_steps; ++step) {
            uint cell_idx = (uint(iz) * uint(P.ny) + uint(iy)) * uint(P.nx) + uint(ix);
            if (solid_mask[cell_idx] != 0) {
                // Opaque solid obstacle: RTE_SOURCE holds leaving intensity I_w(b)
                for (uint b = 0; b < n_bands; ++b) {
                    I_ray[b] += T_ray[b] * rte_source[b * n_cells + cell_idx];
                    T_ray[b] = 0.0f;
                }
                hit_face = -2;
                break;
            }

            float t_next = min(t_max_x, min(t_max_y, t_max_z));
            float ds = max(0.0f, t_next - t_curr);

            float max_trans = 0.0f;
            for (uint b = 0; b < n_bands; ++b) {
                uint idx4 = b * n_cells + cell_idx;
                float kappa = extcoe[idx4];
                float src_rfpi = rte_source[idx4] * RFPI_F;
                float tau = kappa * ds;
                if (tau < 1.0e-4f) {
                    I_ray[b] += T_ray[b] * src_rfpi * ds * (1.0f - 0.5f * tau);
                    T_ray[b] *= (1.0f - tau + 0.5f * tau * tau);
                } else {
                    float exp_tau = precise::exp(-tau);
                    I_ray[b] += T_ray[b] * (src_rfpi / kappa) * (1.0f - exp_tau);
                    T_ray[b] *= exp_tau;
                }
                max_trans = max(max_trans, T_ray[b]);
            }

            if (max_trans < 1.0e-4f) {
                hit_face = -2;
                break;
            }

            t_curr = t_next;
            if (t_max_x <= t_max_y && t_max_x <= t_max_z) {
                ix += step_x;
                hit_face = (step_x < 0) ? 0 : 1;
                if (ix < 0 || ix >= P.nx) break;
                gx = (step_x > 0) ? (ix + 1) : ix;
                t_max_x = (x_grid[gx] - px) * inv_dx;
            } else if (t_max_y <= t_max_z) {
                iy += step_y;
                hit_face = (step_y < 0) ? 2 : 3;
                if (iy < 0 || iy >= P.ny) break;
                gy = (step_y > 0) ? (iy + 1) : iy;
                t_max_y = (y_grid[gy] - py) * inv_dy;
            } else {
                iz += step_z;
                hit_face = (step_z < 0) ? 4 : 5;
                if (iz < 0 || iz >= P.nz) break;
                gz = (step_z > 0) ? (iz + 1) : iz;
                t_max_z = (z_grid[gz] - pz) * inv_dz;
            }
        }

        if (hit_face >= 0) {
            for (uint b = 0; b < n_bands; ++b) {
                I_ray[b] += T_ray[b] * bnd_intensity[b * 6u + uint(hit_face)];
            }
        }

        for (uint b = 0; b < n_bands; ++b) {
            accum_band[b] += I_ray[b];
        }
    }

    // Hardware SIMD32 reduction + warp reduction in shared SRAM
    threadgroup float warp_sums[8 * 16]; // up to 256 threads (8 SIMD32 groups) x 16 bands
    for (uint b = 0; b < n_bands; ++b) {
        float sg_sum = simd_sum(accum_band[b]);
        if (simd_lane == 0u) {
            warp_sums[simd_id * 16u + b] = sg_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_warps = (tg_size + 31u) / 32u;
        float weight = PI_F / float(P.n_rays);
        float q_tot = 0.0f;
        for (uint b = 0; b < n_bands; ++b) {
            float band_sum = 0.0f;
            for (uint w = 0; w < n_warps; ++w) {
                band_sum += warp_sums[w * 16u + b];
            }
            float q_band = weight * band_sum;
            inrad_band[b * uint(P.n_targets) + uint(iw)] = q_band;
            q_tot += q_band;
        }
        q_rad_in[iw] = q_tot;
    }
}

// =============================================================================
// KERNEL 3: Batched Structure-of-Arrays (SoA) 1D Multi-Layer Solid Pyrolysis
// + Crank-Nicolson Tridiagonal Thomas Conduction Solver
// All arrays are SoA with wall index `iw in [0..n_walls-1]` stride-1 for
// 100% coalesced 128-byte SIMD32 memory transactions on Apple Silicon.
// =============================================================================
struct PyroThomasParams {
    int   n_walls;
    int   nwp;
    int   n_matl;
    int   n_substeps;
    float dt_sub;
    float dxf;
    float dxb;
    float sigma;
    float r0_gas;
    float tmp_min;
    float tmp_max;
    float pad0;
};

struct MatlPropGPU {
    float rho_ref;
    float k_s0;
    float k_s_slope;
    float c_s0;
    float c_s_slope;
    float log_a_pyro;
    float e_pyro;
    float n_s_pyro;
    float nu_char;
    float nu_gas;
    float h_r_pyro;
    int   char_matl_idx;
};

kernel void metal_wall_pyrolysis_thomas_soa(
    device float*              tmp_soa       [[buffer(0)]], // (n_walls, 0:nwp+1)
    device float*              rho_soa       [[buffer(1)]], // (n_walls, 1:nwp, 1:n_matl)
    device const float*        q_rad_in      [[buffer(2)]], // (n_walls)
    device const float*        tmp_gas_front [[buffer(3)]], // (n_walls)
    device const float*        htc_front     [[buffer(4)]], // (n_walls)
    device const float*        emissivity    [[buffer(5)]], // (n_walls)
    device const float*        tmp_gas_back  [[buffer(6)]], // (n_walls)
    device const float*        htc_back      [[buffer(7)]], // (n_walls)
    device const int*          backing_type  [[buffer(8)]], // (n_walls) 1=INSULATED, 0=EXPOSED
    constant float*            dx_s          [[buffer(9)]], // (1:nwp)
    constant float*            rdx_s         [[buffer(10)]],// (1:nwp)
    constant float*            rdxn_s        [[buffer(11)]],// (0:nwp)
    constant float*            dx_wgt_s      [[buffer(12)]],// (1:nwp-1)
    constant MatlPropGPU*      matl          [[buffer(13)]],// (1:n_matl)
    device float*              tmp_f_out     [[buffer(14)]],// (n_walls)
    device float*              tmp_b_out     [[buffer(15)]],// (n_walls)
    device float*              q_rad_out     [[buffer(16)]],// (n_walls)
    device float*              q_con_f_out   [[buffer(17)]],// (n_walls)
    device float*              mdot_pyro_out [[buffer(18)]],// (n_walls)
    constant PyroThomasParams& P             [[buffer(19)]],
    uint                       gid           [[thread_position_in_grid]])
{
    const uint iw = gid;
    const uint nw = uint(P.n_walls);
    if (iw >= nw) return;

    const int nwp = P.nwp;       // max 32 supported in registers
    const int n_matl = P.n_matl; // max 4 supported in registers

    // Coalesced SoA loads into registers
    float T[34]; // 0 .. nwp+1 (up to nwp=32)
    for (int i = 0; i <= nwp + 1; ++i) {
        T[i] = tmp_soa[uint(i) * nw + iw];
    }

    float rho[32][4]; // [0..nwp-1][0..n_matl-1]
    for (int m = 0; m < n_matl; ++m) {
        for (int i = 0; i < nwp; ++i) {
            rho[i][m] = rho_soa[uint(m * nwp + i) * nw + iw];
        }
    }

    const float qrad_in = q_rad_in[iw];
    const float tg_f    = tmp_gas_front[iw];
    const float htcf    = htc_front[iw];
    const float eps     = emissivity[iw];
    const float tg_b    = tmp_gas_back[iw];
    const float htcb    = htc_back[iw];
    const int   insulated = (backing_type[iw] == 1) ? 1 : 0;
    const float dt      = P.dt_sub;

    float mdot_accum = 0.0f;
    float qcon_accum = 0.0f;
    float qrout_t4_accum = 0.0f;
    float tmp_f = clamp(0.5f * (T[0] + T[1]), P.tmp_min, P.tmp_max);
    float tmp_b = clamp(0.5f * (T[nwp] + T[nwp + 1]), P.tmp_min, P.tmp_max);

    for (int step = 0; step < P.n_substeps; ++step) {
        float q_s[32];
        float k_node[32];
        float rhoc[32];
        float mdot_step = 0.0f;

        // 1. Solid-phase Arrhenius pyrolysis + mixture thermal properties
        for (int i = 0; i < nwp; ++i) {
            float Ti = T[i + 1];
            float rho_dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q_pyro = 0.0f;
            float mdot_node = 0.0f;

            for (int m = 0; m < n_matl; ++m) {
                float rm = rho[i][m];
                float log_ap = matl[m].log_a_pyro;
                if (rm > 1.0e-9f && log_ap > -1.0e20f) {
                    float rho_ref = matl[m].rho_ref;
                    float ratio = max(0.0f, rm / rho_ref);
                    float ns = matl[m].n_s_pyro;
                    float pow_term = (abs(ns - 1.0f) < 1.0e-6f) ? ratio : precise::pow(ratio, ns);
                    float exp_arg = clamp(log_ap - matl[m].e_pyro / (P.r0_gas * Ti), -80.0f, 80.0f);
                    float rate = rho_ref * pow_term * precise::exp(exp_arg);
                    rate = min(rate, rm / dt);

                    rho_dot[m] -= rate;
                    int c_idx = matl[m].char_matl_idx;
                    if (c_idx >= 0 && c_idx < n_matl) {
                        rho_dot[c_idx] += matl[m].nu_char * rate;
                    }
                    q_pyro -= rate * matl[m].h_r_pyro;
                    mdot_node += matl[m].nu_gas * rate * dx_s[i];
                }
            }

            float volsum = 0.0f;
            float ki = 0.0f;
            float rci = 0.0f;
            for (int m = 0; m < n_matl; ++m) {
                float rm_new = max(0.0f, rho[i][m] + dt * rho_dot[m]);
                rho[i][m] = rm_new;
                if (rm_new > 1.0e-9f) {
                    float vol_m = rm_new / matl[m].rho_ref;
                    float km = matl[m].k_s0 + matl[m].k_s_slope * Ti;
                    float cm = matl[m].c_s0 + matl[m].c_s_slope * Ti;
                    volsum += vol_m;
                    ki += vol_m * km;
                    rci += rm_new * cm;
                }
            }
            k_node[i] = (volsum > 1.0e-9f) ? (ki / volsum) : 1.0f;
            rhoc[i]   = max(rci, 1.0f);
            q_s[i]    = q_pyro;
            mdot_step += mdot_node;
        }
        mdot_accum += mdot_step;

        // 2. Harmonic-mean cell interface conductivities
        float k_face[33]; // 0 .. nwp
        k_face[0]   = k_node[0];
        k_face[nwp] = k_node[nwp - 1];
        for (int i = 1; i < nwp; ++i) {
            float w = dx_wgt_s[i - 1];
            k_face[i] = 1.0f / (w / k_node[i - 1] + (1.0f - w) / k_node[i]);
        }

        // 3. Crank-Nicolson tridiagonal matrix assembly
        float aas[32], bbs[32], ddt[32], ccs[32];
        for (int i = 0; i < nwp; ++i) {
            float inv_rc = 1.0f / rhoc[i];
            float bb = -0.5f * dt * k_face[i]     * rdxn_s[i]     * rdx_s[i] * inv_rc;
            float aa = -0.5f * dt * k_face[i + 1] * rdxn_s[i + 1] * rdx_s[i] * inv_rc;
            bbs[i] = bb;
            aas[i] = aa;
            ddt[i] = 1.0f - aa - bb;
            ccs[i] = T[i + 1]
                   - aa * (T[i + 2] - T[i + 1])
                   + bb * (T[i + 1] - T[i])
                   + dt * q_s[i] * inv_rc;
        }

        float tf_old = clamp(0.5f * (T[0] + T[1]), P.tmp_min, P.tmp_max);
        float tb_old = clamp(0.5f * (T[nwp] + T[nwp + 1]), P.tmp_min, P.tmp_max);

        float kodxf = k_face[0] / P.dxf;
        float tf3   = tf_old * tf_old * tf_old;
        float rfacf = 0.5f * htcf + 2.0f * eps * P.sigma * tf3;
        float rfacf2 = (kodxf - rfacf) / (kodxf + rfacf);
        float qdxkf  = (htcf * tg_f + eps * qrad_in + 3.0f * eps * P.sigma * tf3 * tf_old) / (kodxf + rfacf);

        float rfacb2, qdxkb;
        if (insulated != 0) {
            rfacb2 = 1.0f;
            qdxkb  = 0.0f;
        } else {
            float kodxb = k_face[nwp] / P.dxb;
            float tb3   = tb_old * tb_old * tb_old;
            float tgb2  = tg_b * tg_b;
            float qrad_b = eps * P.sigma * tgb2 * tgb2;
            float rfacb = 0.5f * htcb + 2.0f * eps * P.sigma * tb3;
            rfacb2 = (kodxb - rfacb) / (kodxb + rfacb);
            qdxkb  = (htcb * tg_b + qrad_b + 3.0f * eps * P.sigma * tb3 * tb_old) / (kodxb + rfacb);
        }

        ccs[0]       -= bbs[0]       * qdxkf;
        ccs[nwp - 1] -= aas[nwp - 1] * qdxkb;
        ddt[0]       += bbs[0]       * rfacf2;
        ddt[nwp - 1] += aas[nwp - 1] * rfacb2;

        // 4. In-register Thomas tridiagonal forward & backward substitution
        for (int i = 1; i < nwp; ++i) {
            float rr = bbs[i] / ddt[i - 1];
            ddt[i] -= rr * aas[i - 1];
            ccs[i] -= rr * ccs[i - 1];
        }
        ccs[nwp - 1] /= ddt[nwp - 1];
        for (int i = nwp - 2; i >= 0; --i) {
            ccs[i] = (ccs[i] - aas[i] * ccs[i + 1]) / ddt[i];
        }

        for (int i = 0; i < nwp; ++i) {
            T[i + 1] = clamp(ccs[i], P.tmp_min, P.tmp_max);
        }
        T[0]       = max(P.tmp_min, T[1]   * rfacf2 + qdxkf);
        T[nwp + 1] = max(P.tmp_min, T[nwp] * rfacb2 + qdxkb);

        tmp_f = clamp(0.5f * (T[0] + T[1]), P.tmp_min, P.tmp_max);
        tmp_b = clamp(0.5f * (T[nwp] + T[nwp + 1]), P.tmp_min, P.tmp_max);

        if (tmp_f <= P.tmp_min || tmp_f >= P.tmp_max) T[0] = 2.0f * tmp_f - T[1];
        if (tmp_b <= P.tmp_min || tmp_b >= P.tmp_max) T[nwp + 1] = 2.0f * tmp_b - T[nwp];

        qcon_accum += htcf * (tg_f - 0.5f * (tf_old + tmp_f));
        float tf_new2 = tmp_f * tmp_f;
        qrout_t4_accum += 0.5f * (tf3 * tf_old + tf_new2 * tf_new2);
    }

    // Coalesced SoA writeback to unified memory
    for (int i = 0; i <= nwp + 1; ++i) {
        tmp_soa[uint(i) * nw + iw] = T[i];
    }
    for (int m = 0; m < n_matl; ++m) {
        for (int i = 0; i < nwp; ++i) {
            rho_soa[uint(m * nwp + i) * nw + iw] = rho[i][m];
        }
    }

    float inv_nsub = 1.0f / float(max(1, P.n_substeps));
    tmp_f_out[iw]     = tmp_f;
    tmp_b_out[iw]     = tmp_b;
    q_rad_out[iw]     = eps * P.sigma * qrout_t4_accum * inv_nsub;
    q_con_f_out[iw]   = qcon_accum * inv_nsub;
    mdot_pyro_out[iw] = mdot_accum * inv_nsub;
}
)MSL";

// -----------------------------------------------------------------------------
// Persistent Metal Context & Unified Memory Pool
// -----------------------------------------------------------------------------
struct SharedBufEntry {
    id<MTLBuffer> buffer;
    size_t        byte_len;
};

struct MetalRadWallContext {
    std::mutex                                     mtx;
    bool                                           initialized = false;
    bool                                           available = false;
    id<MTLDevice>                                  device = nil;
    id<MTLCommandQueue>                            queue = nil;
    id<MTLLibrary>                                 library = nil;
    id<MTLComputePipelineState>                    pso_zero = nil;
    id<MTLComputePipelineState>                    pso_swg10 = nil;
    id<MTLComputePipelineState>                    pso_rpmc = nil;
    id<MTLComputePipelineState>                    pso_pyro = nil;
    std::string                                    device_name = "Unavailable";
    int                                            unified_memory = 0;
    size_t                                         page_size = 16384;

    // Zero-copy shared memory registry (only metal_shared_alloc pointers -> MTLBuffer)
    std::unordered_map<const void*, SharedBufEntry> zero_copy_map;
    // Host-heap fallback pointers when Metal is unavailable so metal_shared_free never leaks
    std::unordered_set<void*>                      host_fallback_ptrs;
    // Reusable staging shared buffers (when non-page-aligned host arrays are passed)
    std::vector<id<MTLBuffer>>                     slot_buffers;
    // Cached wavefront tile schedule
    int                                            cached_ntx = 0;
    int                                            cached_nty = 0;
    int                                            cached_ntz = 0;
    std::vector<uint32_t>                          plane_offsets;
    std::vector<uint32_t>                          plane_counts;
    id<MTLBuffer>                                  tile_list_buf = nil;
    // Cached wavefront inter-tile face buffers
    id<MTLBuffer>                                  face_x_buf = nil;
    id<MTLBuffer>                                  face_y_buf = nil;
    id<MTLBuffer>                                  face_z_buf = nil;

    // Telemetry counters
    uint64_t                                       zero_copy_hits = 0;
    uint64_t                                       staging_copies = 0;
    double                                         last_gpu_hw_ms = 0.0;
};

static MetalRadWallContext& get_ctx() {
    static MetalRadWallContext ctx;
    return ctx;
}

static bool ensure_initialized(MetalRadWallContext& ctx) {
    if (ctx.initialized) return ctx.available;
    ctx.initialized = true;
    ctx.page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    if (ctx.page_size == 0) ctx.page_size = 16384;

    @autoreleasepool {
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) {
            ctx.available = false;
            return false;
        }
        ctx.device_name = std::string([[ctx.device name] UTF8String]);
        ctx.unified_memory = [ctx.device hasUnifiedMemory] ? 1 : 0;

        ctx.queue = [ctx.device newCommandQueue];
        if (!ctx.queue) {
            ctx.available = false;
            return false;
        }

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalShaderSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        ctx.library = [ctx.device newLibraryWithSource:src options:opts error:&err];
        if (!ctx.library) {
            fprintf(stderr, "[metal_rad_wall] Shader compile failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            ctx.available = false;
            return false;
        }

        auto make_pso = [&](NSString* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [ctx.library newFunctionWithName:fn_name];
            if (!fn) {
                fprintf(stderr, "[metal_rad_wall] Missing kernel function %s\n", [fn_name UTF8String]);
                return nil;
            }
            NSError* pso_err = nil;
            id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithFunction:fn error:&pso_err];
            if (!pso) {
                fprintf(stderr, "[metal_rad_wall] Pipeline creation failed for %s: %s\n",
                        [fn_name UTF8String],
                        pso_err ? [[pso_err localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        ctx.pso_zero  = make_pso(@"metal_zero_float_buffer");
        ctx.pso_swg10 = make_pso(@"metal_swg10_wavefront_sweep");
        ctx.pso_rpmc  = make_pso(@"metal_target_reverse_pmc");
        ctx.pso_pyro  = make_pso(@"metal_wall_pyrolysis_thomas_soa");

        ctx.available = (ctx.pso_zero != nil && ctx.pso_swg10 != nil &&
                         ctx.pso_rpmc != nil && ctx.pso_pyro != nil);
        return ctx.available;
    }
}

static id<MTLBuffer> ensure_slot_buffer(MetalRadWallContext& ctx, size_t slot, size_t min_bytes) {
    if (ctx.slot_buffers.size() <= slot) {
        ctx.slot_buffers.resize(slot + 1, nil);
    }
    size_t req = std::max<size_t>(min_bytes, 64);
    if (!ctx.slot_buffers[slot] || [ctx.slot_buffers[slot] length] < req) {
        size_t alloc_bytes = ((req + ctx.page_size - 1) / ctx.page_size) * ctx.page_size;
        ctx.slot_buffers[slot] = [ctx.device newBufferWithLength:alloc_bytes
                                                         options:MTLResourceStorageModeShared];
    }
    return ctx.slot_buffers[slot];
}

// Resolve a host pointer to an MTLResourceStorageModeShared buffer:
//   - Zero-copy if allocated via metal_shared_alloc() or page-aligned
//   - Otherwise falls back to persistent shared unified-memory slot buffer
static id<MTLBuffer> bind_shared_buffer(MetalRadWallContext& ctx,
                                        size_t slot,
                                        const void* host_ptr,
                                        size_t nbytes,
                                        bool copy_in,
                                        bool* out_is_zero_copy) {
    auto it = ctx.zero_copy_map.find(host_ptr);
    if (it != ctx.zero_copy_map.end() && it->second.byte_len >= nbytes) {
        ctx.zero_copy_hits++;
        *out_is_zero_copy = true;
        return it->second.buffer;
    }

    uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    if ((addr % ctx.page_size) == 0 && (nbytes % ctx.page_size) == 0 && nbytes > 0) {
        // Wrap page-aligned caller buffer transiently without caching in zero_copy_map
        // (avoids dangling MTLBuffer entries if caller later frees/reallocates host_ptr)
        id<MTLBuffer> zbuf = [ctx.device newBufferWithBytesNoCopy:const_cast<void*>(host_ptr)
                                                           length:nbytes
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
        if (zbuf != nil) {
            ctx.zero_copy_hits++;
            *out_is_zero_copy = true;
            return zbuf;
        }
    }

    id<MTLBuffer> sbuf = ensure_slot_buffer(ctx, slot, nbytes);
    if (copy_in && nbytes > 0 && host_ptr != nullptr) {
        std::memcpy([sbuf contents], host_ptr, nbytes);
        ctx.staging_copies++;
    }
    *out_is_zero_copy = false;
    return sbuf;
}

static void ensure_tile_schedule(MetalRadWallContext& ctx, int ntx, int nty, int ntz) {
    if (ctx.cached_ntx == ntx && ctx.cached_nty == nty && ctx.cached_ntz == ntz && ctx.tile_list_buf != nil) {
        return;
    }
    ctx.cached_ntx = ntx;
    ctx.cached_nty = nty;
    ctx.cached_ntz = ntz;

    int n_planes = ntx + nty + ntz - 2;
    ctx.plane_offsets.assign(n_planes, 0);
    ctx.plane_counts.assign(n_planes, 0);

    std::vector<TileCoord> tiles;
    tiles.reserve(static_cast<size_t>(ntx) * nty * ntz);

    for (int tp = 0; tp < n_planes; ++tp) {
        ctx.plane_offsets[tp] = static_cast<uint32_t>(tiles.size());
        int tu_min = std::max(0, tp - (nty - 1) - (ntz - 1));
        int tu_max = std::min(ntx - 1, tp);
        for (int tu = tu_min; tu <= tu_max; ++tu) {
            int rem = tp - tu;
            int tv_min = std::max(0, rem - (ntz - 1));
            int tv_max = std::min(nty - 1, rem);
            for (int tv = tv_min; tv <= tv_max; ++tv) {
                int tw = rem - tv;
                tiles.push_back({static_cast<uint16_t>(tu),
                                 static_cast<uint16_t>(tv),
                                 static_cast<uint16_t>(tw),
                                 0});
            }
        }
        ctx.plane_counts[tp] = static_cast<uint32_t>(tiles.size()) - ctx.plane_offsets[tp];
    }

    size_t bytes = tiles.size() * sizeof(TileCoord);
    ctx.tile_list_buf = [ctx.device newBufferWithBytes:tiles.data()
                                                length:std::max<size_t>(bytes, 16)
                                               options:MTLResourceStorageModeShared];
}

} // namespace

// =============================================================================
// C ABI Exported Functions for Fortran 2018 ISO_C_BINDING
// =============================================================================
extern "C" {

int metal_gpu_init(int* has_unified_mem, char* device_name_out, int max_name_len) {
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    bool ok = ensure_initialized(ctx);
    if (has_unified_mem) *has_unified_mem = ctx.unified_memory;
    if (device_name_out && max_name_len > 0) {
        std::memset(device_name_out, ' ', static_cast<size_t>(max_name_len));
        size_t copy_len = std::min<size_t>(ctx.device_name.size(), static_cast<size_t>(max_name_len));
        std::memcpy(device_name_out, ctx.device_name.data(), copy_len);
    }
    return ok ? 1 : 0;
}

int metal_gpu_is_available(void) {
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    return ensure_initialized(ctx) ? 1 : 0;
}

double metal_gpu_last_kernel_ms(void) {
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    return ctx.last_gpu_hw_ms;
}

void metal_gpu_get_telemetry(int64_t* zero_copy_hits, int64_t* staging_copies, double* last_hw_ms) {
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    if (zero_copy_hits) *zero_copy_hits = static_cast<int64_t>(ctx.zero_copy_hits);
    if (staging_copies) *staging_copies = static_cast<int64_t>(ctx.staging_copies);
    if (last_hw_ms)     *last_hw_ms     = ctx.last_gpu_hw_ms;
}

// Allocate true zero-copy unified memory backed directly by MTLResourceStorageModeShared
// (falls back to page-aligned host allocation when Metal is unavailable so metal_shared_free never leaks)
void* metal_shared_alloc(size_t nbytes) {
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    size_t req = std::max<size_t>(nbytes, 64);
    if (!ensure_initialized(ctx)) {
        void* ptr = nullptr;
        size_t align = std::max<size_t>(ctx.page_size, 64);
        if (posix_memalign(&ptr, align, req) != 0) return nullptr;
        std::memset(ptr, 0, req);
        ctx.host_fallback_ptrs.insert(ptr);
        return ptr;
    }
    @autoreleasepool {
        size_t aligned = std::max<size_t>(((req + ctx.page_size - 1) / ctx.page_size) * ctx.page_size,
                                          ctx.page_size);
        id<MTLBuffer> buf = [ctx.device newBufferWithLength:aligned
                                                    options:MTLResourceStorageModeShared];
        if (!buf) return nullptr;
        void* ptr = [buf contents];
        ctx.zero_copy_map[ptr] = {buf, aligned};
        return ptr;
    }
}

void metal_shared_free(void* ptr) {
    if (!ptr) return;
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    auto fb_it = ctx.host_fallback_ptrs.find(ptr);
    if (fb_it != ctx.host_fallback_ptrs.end()) {
        ctx.host_fallback_ptrs.erase(fb_it);
        std::free(ptr);
        return;
    }
    ctx.zero_copy_map.erase(ptr);
}

void metal_gpu_cleanup(void) {
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    ctx.zero_copy_map.clear();
    for (void* p : ctx.host_fallback_ptrs) {
        std::free(p);
    }
    ctx.host_fallback_ptrs.clear();
    ctx.slot_buffers.clear();
    ctx.tile_list_buf = nil;
    ctx.face_x_buf = nil;
    ctx.face_y_buf = nil;
    ctx.face_z_buf = nil;
}

// -----------------------------------------------------------------------------
// 1. Batched Multi-Band SWG-10 x Multi-Angle 3D Wavefront RTE Sweep on Metal GPU
// -----------------------------------------------------------------------------
int metal_swg10_wavefront_sweep_c(
    int nx, int ny, int nz, int n_bands, int n_angles,
    const float* extcoe,
    const float* rte_source,
    const int*   solid_mask,
    const float* dx_arr,
    const float* dy_arr,
    const float* dz_arr,
    const float* dlx,
    const float* dly,
    const float* dlz,
    const float* rsa,
    const float* bnd_intensity,
    float*       uiid_out)
{
    if (nx <= 0 || ny <= 0 || nz <= 0 || n_bands <= 0 || n_bands > 16 || n_angles <= 0) {
        return -1;
    }
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    if (!ensure_initialized(ctx)) return -2;

    @autoreleasepool {
        // Bucket control angles into 8 octants and pack flat angle & octant descriptors
        std::vector<SwgAngleParam> oct_buckets[8];
        int max_oct_angles = 0;
        for (int a = 0; a < n_angles; ++a) {
            int oct = ((dlx[a] < 0.0f) ? 1 : 0)
                    | ((dly[a] < 0.0f) ? 2 : 0)
                    | ((dlz[a] < 0.0f) ? 4 : 0);
            oct_buckets[oct].push_back({std::fabs(dlx[a]), std::fabs(dly[a]), std::fabs(dlz[a]), rsa[a]});
            max_oct_angles = std::max(max_oct_angles, static_cast<int>(oct_buckets[oct].size()));
        }

        std::vector<SwgAngleParam> flat_angles;
        flat_angles.reserve(static_cast<size_t>(n_angles));
        SwgOctantInfo oct_infos[8] = {};
        bool all_simd_shuffle = true;
        for (int oct = 0; oct < 8; ++oct) {
            int n_oct_ang = static_cast<int>(oct_buckets[oct].size());
            oct_infos[oct].istep        = (oct & 1) ? -1 : 1;
            oct_infos[oct].jstep        = (oct & 2) ? -1 : 1;
            oct_infos[oct].kstep        = (oct & 4) ? -1 : 1;
            oct_infos[oct].x_bnd_face   = (oct_infos[oct].istep == 1) ? 0 : 1;
            oct_infos[oct].y_bnd_face   = (oct_infos[oct].jstep == 1) ? 2 : 3;
            oct_infos[oct].z_bnd_face   = (oct_infos[oct].kstep == 1) ? 4 : 5;
            oct_infos[oct].n_oct_angles = n_oct_ang;
            oct_infos[oct].n_streams    = n_bands * n_oct_ang;
            oct_infos[oct].angle_offset = static_cast<int>(flat_angles.size());
            if (n_oct_ang > 0 && (n_oct_ang > 32 || (32 % n_oct_ang) != 0)) {
                all_simd_shuffle = false;
            }
            for (const auto& ap : oct_buckets[oct]) {
                flat_angles.push_back(ap);
            }
        }

        const size_t n_cells = static_cast<size_t>(nx) * ny * nz;
        const size_t field4_bytes = n_cells * static_cast<size_t>(n_bands) * sizeof(float);
        const size_t mask_bytes   = n_cells * sizeof(int32_t);

        bool zc_ext = false, zc_src = false, zc_msk = false, zc_dx = false, zc_dy = false, zc_dz = false;
        bool zc_bnd = false, zc_uiid = false;

        id<MTLBuffer> buf_ext  = bind_shared_buffer(ctx, 0, extcoe,        field4_bytes,            true,  &zc_ext);
        id<MTLBuffer> buf_src  = bind_shared_buffer(ctx, 1, rte_source,    field4_bytes,            true,  &zc_src);
        id<MTLBuffer> buf_msk  = bind_shared_buffer(ctx, 2, solid_mask,    mask_bytes,              true,  &zc_msk);
        id<MTLBuffer> buf_dx   = bind_shared_buffer(ctx, 3, dx_arr,        nx * sizeof(float),      true,  &zc_dx);
        id<MTLBuffer> buf_dy   = bind_shared_buffer(ctx, 4, dy_arr,        ny * sizeof(float),      true,  &zc_dy);
        id<MTLBuffer> buf_dz   = bind_shared_buffer(ctx, 5, dz_arr,        nz * sizeof(float),      true,  &zc_dz);
        id<MTLBuffer> buf_bnd  = bind_shared_buffer(ctx, 6, bnd_intensity, 6 * n_bands * sizeof(float), true, &zc_bnd);
        id<MTLBuffer> buf_uiid = bind_shared_buffer(ctx, 7, uiid_out,      field4_bytes,            false, &zc_uiid);

        const int ntx = (nx + 3) / 4;
        const int nty = (ny + 3) / 4;
        const int ntz = (nz + 15) / 16;
        ensure_tile_schedule(ctx, ntx, nty, ntz);

        const size_t max_streams = static_cast<size_t>(n_bands) * static_cast<size_t>(max_oct_angles);
        const NSUInteger max_swg_tg = std::min<NSUInteger>(1024, [ctx.pso_swg10 maxTotalThreadsPerThreadgroup]);
        const NSUInteger tg_threads = std::min<NSUInteger>(
            max_swg_tg, std::max<NSUInteger>(32, ((static_cast<NSUInteger>(max_streams) + 31) / 32) * 32));
        if (max_streams > tg_threads) {
            return -3;
        }

        const size_t fx_oct_elems = static_cast<size_t>(ny) * nz * max_streams;
        const size_t fy_oct_elems = static_cast<size_t>(nx) * nz * max_streams;
        const size_t fz_oct_elems = static_cast<size_t>(nx) * ny * max_streams;
        const size_t fx_bytes = 8 * fx_oct_elems * sizeof(float);
        const size_t fy_bytes = 8 * fy_oct_elems * sizeof(float);
        const size_t fz_bytes = 8 * fz_oct_elems * sizeof(float);

        if (!ctx.face_x_buf || [ctx.face_x_buf length] < fx_bytes) {
            ctx.face_x_buf = [ctx.device newBufferWithLength:std::max<size_t>(fx_bytes, 64)
                                                     options:MTLResourceStorageModePrivate];
        }
        if (!ctx.face_y_buf || [ctx.face_y_buf length] < fy_bytes) {
            ctx.face_y_buf = [ctx.device newBufferWithLength:std::max<size_t>(fy_bytes, 64)
                                                     options:MTLResourceStorageModePrivate];
        }
        if (!ctx.face_z_buf || [ctx.face_z_buf length] < fz_bytes) {
            ctx.face_z_buf = [ctx.device newBufferWithLength:std::max<size_t>(fz_bytes, 64)
                                                     options:MTLResourceStorageModePrivate];
        }

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        // Zero UIID buffer directly on GPU
        uint32_t total_floats = static_cast<uint32_t>(n_cells * static_cast<size_t>(n_bands));
        [enc setComputePipelineState:ctx.pso_zero];
        [enc setBuffer:buf_uiid offset:0 atIndex:0];
        [enc setBytes:&total_floats length:sizeof(uint32_t) atIndex:1];
        const NSUInteger zero_tg_n = std::min<NSUInteger>(256, [ctx.pso_zero maxTotalThreadsPerThreadgroup]);
        MTLSize zero_tg = MTLSizeMake(zero_tg_n, 1, 1);
        MTLSize zero_grid = MTLSizeMake(((total_floats + zero_tg_n - 1) / zero_tg_n) * zero_tg_n, 1, 1);
        [enc dispatchThreads:zero_grid threadsPerThreadgroup:zero_tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Bind static buffers once for the single 8-octant fused wavefront sweep
        [enc setComputePipelineState:ctx.pso_swg10];
        [enc setBuffer:buf_ext           offset:0 atIndex:0];
        [enc setBuffer:buf_src           offset:0 atIndex:1];
        [enc setBuffer:buf_msk           offset:0 atIndex:2];
        [enc setBuffer:buf_dx            offset:0 atIndex:3];
        [enc setBuffer:buf_dy            offset:0 atIndex:4];
        [enc setBuffer:buf_dz            offset:0 atIndex:5];
        [enc setBuffer:buf_bnd           offset:0 atIndex:6];
        [enc setBytes:flat_angles.data()
               length:std::max<size_t>(flat_angles.size() * sizeof(SwgAngleParam), 16)
              atIndex:7];
        [enc setBuffer:ctx.tile_list_buf offset:0 atIndex:8];
        [enc setBuffer:ctx.face_x_buf    offset:0 atIndex:9];
        [enc setBuffer:ctx.face_y_buf    offset:0 atIndex:10];
        [enc setBuffer:ctx.face_z_buf    offset:0 atIndex:11];
        [enc setBuffer:buf_uiid          offset:0 atIndex:12];
        [enc setBytes:oct_infos          length:sizeof(oct_infos) atIndex:14];

        const NSUInteger base_sram_floats = 2 * static_cast<NSUInteger>(n_bands) * 64;
        const NSUInteger slice_floats = all_simd_shuffle
            ? 0
            : (16 * static_cast<NSUInteger>(max_streams));
        const NSUInteger tg_mem_bytes = std::max<NSUInteger>(
            16, (base_sram_floats + slice_floats) * sizeof(float));
        if (tg_mem_bytes + 304 > 32768) {
            return -3;
        }
        [enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];

        SwgSweepParams P{};
        P.nx                = nx;
        P.ny                = ny;
        P.nz                = nz;
        P.ntx               = ntx;
        P.nty               = nty;
        P.ntz               = ntz;
        P.n_bands           = n_bands;
        P.max_streams       = static_cast<int32_t>(max_streams);
        P.face_x_oct_stride = static_cast<uint32_t>(fx_oct_elems);
        P.face_y_oct_stride = static_cast<uint32_t>(fy_oct_elems);
        P.face_z_oct_stride = static_cast<uint32_t>(fz_oct_elems);

        const int n_planes = ntx + nty + ntz - 2;
        MTLSize threads_per_tg = MTLSizeMake(tg_threads, 1, 1);

        for (int tp = 0; tp < n_planes; ++tp) {
            uint32_t p_count = ctx.plane_counts[tp];
            if (p_count == 0) continue;
            P.plane_offset = ctx.plane_offsets[tp];
            [enc setBytes:&P length:sizeof(SwgSweepParams) atIndex:13];

            // Dispatch all 8 octants concurrently on wavefront plane tp!
            MTLSize tgs_per_grid = MTLSizeMake(1, p_count, 8);
            [enc dispatchThreadgroups:tgs_per_grid threadsPerThreadgroup:threads_per_tg];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] == MTLCommandBufferStatusError) {
            fprintf(stderr, "[metal_rad_wall] SWG-10 command buffer error: %s\n",
                    [[[cmd error] localizedDescription] UTF8String]);
            return -4;
        }

        ctx.last_gpu_hw_ms = ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1000.0;

        if (!zc_uiid) {
            std::memcpy(uiid_out, [buf_uiid contents], field4_bytes);
            ctx.staging_copies++;
        }
        return 0;
    }
}

// -----------------------------------------------------------------------------
// 2. Target-Patch Reverse Photon Monte Carlo (rPMC) on Metal GPU
// -----------------------------------------------------------------------------
int metal_target_reverse_pmc_c(
    int nx, int ny, int nz,
    int n_targets, int n_rays, int n_bands,
    int seed, int use_hash_shift,
    const float* x_grid,
    const float* y_grid,
    const float* z_grid,
    const float* extcoe,
    const float* rte_source,
    const int*   solid_mask,
    const float* bnd_intensity,
    const float* target_pos,
    const float* target_norm,
    const int*   target_ijk,
    float*       inrad_band_out,
    float*       q_rad_in_out)
{
    if (nx <= 0 || ny <= 0 || nz <= 0 || n_targets <= 0 || n_rays <= 0 || n_bands <= 0 || n_bands > 16) {
        return -1;
    }
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    if (!ensure_initialized(ctx)) return -2;

    @autoreleasepool {
        const size_t n_cells = static_cast<size_t>(nx) * ny * nz;
        const size_t field4_bytes = n_cells * static_cast<size_t>(n_bands) * sizeof(float);
        const size_t inrad_bytes  = static_cast<size_t>(n_targets) * n_bands * sizeof(float);
        const size_t qrad_bytes   = static_cast<size_t>(n_targets) * sizeof(float);

        bool zc[12] = {false};
        id<MTLBuffer> buf_xg    = bind_shared_buffer(ctx, 8,  x_grid,         (nx + 1) * sizeof(float),       true,  &zc[0]);
        id<MTLBuffer> buf_yg    = bind_shared_buffer(ctx, 9,  y_grid,         (ny + 1) * sizeof(float),       true,  &zc[1]);
        id<MTLBuffer> buf_zg    = bind_shared_buffer(ctx, 10, z_grid,         (nz + 1) * sizeof(float),       true,  &zc[2]);
        id<MTLBuffer> buf_ext   = bind_shared_buffer(ctx, 0,  extcoe,         field4_bytes,                   true,  &zc[3]);
        id<MTLBuffer> buf_src   = bind_shared_buffer(ctx, 1,  rte_source,     field4_bytes,                   true,  &zc[4]);
        id<MTLBuffer> buf_msk   = bind_shared_buffer(ctx, 2,  solid_mask,     n_cells * sizeof(int32_t),      true,  &zc[5]);
        id<MTLBuffer> buf_bnd   = bind_shared_buffer(ctx, 6,  bnd_intensity,  6 * n_bands * sizeof(float),    true,  &zc[6]);
        id<MTLBuffer> buf_tpos  = bind_shared_buffer(ctx, 11, target_pos,     3 * n_targets * sizeof(float),  true,  &zc[7]);
        id<MTLBuffer> buf_tnrm  = bind_shared_buffer(ctx, 12, target_norm,    3 * n_targets * sizeof(float),  true,  &zc[8]);
        id<MTLBuffer> buf_tijk  = bind_shared_buffer(ctx, 13, target_ijk,     3 * n_targets * sizeof(int32_t),true,  &zc[9]);
        id<MTLBuffer> buf_inrad = bind_shared_buffer(ctx, 14, inrad_band_out, inrad_bytes,                    false, &zc[10]);
        id<MTLBuffer> buf_qrad  = bind_shared_buffer(ctx, 15, q_rad_in_out,   qrad_bytes,                     false, &zc[11]);

        RpmcParams P{};
        P.nx             = nx;
        P.ny             = ny;
        P.nz             = nz;
        P.n_targets      = n_targets;
        P.n_rays         = n_rays;
        P.n_bands        = n_bands;
        P.seed           = static_cast<uint32_t>(seed);
        P.use_hash_shift = use_hash_shift;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:ctx.pso_rpmc];
        [enc setBuffer:buf_xg    offset:0 atIndex:0];
        [enc setBuffer:buf_yg    offset:0 atIndex:1];
        [enc setBuffer:buf_zg    offset:0 atIndex:2];
        [enc setBuffer:buf_ext   offset:0 atIndex:3];
        [enc setBuffer:buf_src   offset:0 atIndex:4];
        [enc setBuffer:buf_msk   offset:0 atIndex:5];
        [enc setBuffer:buf_bnd   offset:0 atIndex:6];
        [enc setBuffer:buf_tpos  offset:0 atIndex:7];
        [enc setBuffer:buf_tnrm  offset:0 atIndex:8];
        [enc setBuffer:buf_tijk  offset:0 atIndex:9];
        [enc setBuffer:buf_inrad offset:0 atIndex:10];
        [enc setBuffer:buf_qrad  offset:0 atIndex:11];
        [enc setBytes:&P length:sizeof(RpmcParams) atIndex:12];

        const NSUInteger max_rpmc_tg = std::min<NSUInteger>(256, [ctx.pso_rpmc maxTotalThreadsPerThreadgroup]);
        NSUInteger tg_threads = max_rpmc_tg;
        if (static_cast<NSUInteger>(n_rays) < max_rpmc_tg) {
            tg_threads = std::min<NSUInteger>(
                max_rpmc_tg,
                std::max<NSUInteger>(32, ((static_cast<NSUInteger>(n_rays) + 31) / 32) * 32));
        }
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_targets), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] == MTLCommandBufferStatusError) {
            fprintf(stderr, "[metal_rad_wall] rPMC command buffer error: %s\n",
                    [[[cmd error] localizedDescription] UTF8String]);
            return -4;
        }

        ctx.last_gpu_hw_ms = ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1000.0;

        if (!zc[10]) {
            std::memcpy(inrad_band_out, [buf_inrad contents], inrad_bytes);
            ctx.staging_copies++;
        }
        if (!zc[11]) {
            std::memcpy(q_rad_in_out, [buf_qrad contents], qrad_bytes);
            ctx.staging_copies++;
        }
        return 0;
    }
}

// -----------------------------------------------------------------------------
// 3. Batched SoA 1D Solid Pyrolysis + Crank-Nicolson Thomas Solver on Metal GPU
// -----------------------------------------------------------------------------
int metal_wall_pyrolysis_thomas_soa_c(
    int n_walls, int nwp, int n_matl, int n_substeps,
    float dt_sub, float dxf, float dxb,
    float sigma, float r0_gas, float tmp_min, float tmp_max,
    float*       tmp_soa,
    float*       rho_soa,
    const float* q_rad_in,
    const float* tmp_gas_front,
    const float* htc_front,
    const float* emissivity,
    const float* tmp_gas_back,
    const float* htc_back,
    const int*   backing_type,
    const float* dx_s,
    const float* rdx_s,
    const float* rdxn_s,
    const float* dx_wgt_s,
    const float* matl_packed,   // 11 floats per material (stride 11)
    const int*   char_matl_idx, // 0-based residue material index (-1 if none)
    float*       tmp_f_out,
    float*       tmp_b_out,
    float*       q_rad_out,
    float*       q_con_f_out,
    float*       mdot_pyro_out)
{
    if (n_walls <= 0 || nwp <= 0 || nwp > 32 || n_matl <= 0 || n_matl > 4 || n_substeps <= 0) {
        return -1;
    }
    auto& ctx = get_ctx();
    std::lock_guard<std::mutex> lk(ctx.mtx);
    if (!ensure_initialized(ctx)) return -2;

    @autoreleasepool {
        const size_t nw = static_cast<size_t>(n_walls);
        const size_t tmp_bytes = nw * static_cast<size_t>(nwp + 2) * sizeof(float);
        const size_t rho_bytes = nw * static_cast<size_t>(nwp * n_matl) * sizeof(float);
        const size_t w_bytes   = nw * sizeof(float);
        const size_t wi_bytes  = nw * sizeof(int32_t);

        MatlPropGPU matls[4] = {};
        for (int m = 0; m < n_matl; ++m) {
            const float* mp = matl_packed + m * 11;
            matls[m].rho_ref       = mp[0];
            matls[m].k_s0          = mp[1];
            matls[m].k_s_slope     = mp[2];
            matls[m].c_s0          = mp[3];
            matls[m].c_s_slope     = mp[4];
            matls[m].log_a_pyro    = mp[5];
            matls[m].e_pyro        = mp[6];
            matls[m].n_s_pyro      = mp[7];
            matls[m].nu_char       = mp[8];
            matls[m].nu_gas        = mp[9];
            matls[m].h_r_pyro      = mp[10];
            matls[m].char_matl_idx = char_matl_idx[m];
        }

        bool zc[14] = {false};
        id<MTLBuffer> b_tmp   = bind_shared_buffer(ctx, 16, tmp_soa,       tmp_bytes, true,  &zc[0]);
        id<MTLBuffer> b_rho   = bind_shared_buffer(ctx, 17, rho_soa,       rho_bytes, true,  &zc[1]);
        id<MTLBuffer> b_qrin  = bind_shared_buffer(ctx, 18, q_rad_in,      w_bytes,   true,  &zc[2]);
        id<MTLBuffer> b_tgf   = bind_shared_buffer(ctx, 19, tmp_gas_front, w_bytes,   true,  &zc[3]);
        id<MTLBuffer> b_htcf  = bind_shared_buffer(ctx, 20, htc_front,     w_bytes,   true,  &zc[4]);
        id<MTLBuffer> b_eps   = bind_shared_buffer(ctx, 21, emissivity,    w_bytes,   true,  &zc[5]);
        id<MTLBuffer> b_tgb   = bind_shared_buffer(ctx, 22, tmp_gas_back,  w_bytes,   true,  &zc[6]);
        id<MTLBuffer> b_htcb  = bind_shared_buffer(ctx, 23, htc_back,      w_bytes,   true,  &zc[7]);
        id<MTLBuffer> b_back  = bind_shared_buffer(ctx, 24, backing_type,  wi_bytes,  true,  &zc[8]);
        id<MTLBuffer> b_tf    = bind_shared_buffer(ctx, 25, tmp_f_out,     w_bytes,   false, &zc[9]);
        id<MTLBuffer> b_tb    = bind_shared_buffer(ctx, 26, tmp_b_out,     w_bytes,   false, &zc[10]);
        id<MTLBuffer> b_qrout = bind_shared_buffer(ctx, 27, q_rad_out,     w_bytes,   false, &zc[11]);
        id<MTLBuffer> b_qcon  = bind_shared_buffer(ctx, 28, q_con_f_out,   w_bytes,   false, &zc[12]);
        id<MTLBuffer> b_mdot  = bind_shared_buffer(ctx, 29, mdot_pyro_out, w_bytes,   false, &zc[13]);

        PyroThomasParams P{};
        P.n_walls    = n_walls;
        P.nwp        = nwp;
        P.n_matl     = n_matl;
        P.n_substeps = n_substeps;
        P.dt_sub     = dt_sub;
        P.dxf        = dxf;
        P.dxb        = dxb;
        P.sigma      = sigma;
        P.r0_gas     = r0_gas;
        P.tmp_min    = tmp_min;
        P.tmp_max    = tmp_max;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:ctx.pso_pyro];
        [enc setBuffer:b_tmp   offset:0 atIndex:0];
        [enc setBuffer:b_rho   offset:0 atIndex:1];
        [enc setBuffer:b_qrin  offset:0 atIndex:2];
        [enc setBuffer:b_tgf   offset:0 atIndex:3];
        [enc setBuffer:b_htcf  offset:0 atIndex:4];
        [enc setBuffer:b_eps   offset:0 atIndex:5];
        [enc setBuffer:b_tgb   offset:0 atIndex:6];
        [enc setBuffer:b_htcb  offset:0 atIndex:7];
        [enc setBuffer:b_back  offset:0 atIndex:8];
        [enc setBytes:dx_s     length:nwp * sizeof(float)                       atIndex:9];
        [enc setBytes:rdx_s    length:nwp * sizeof(float)                       atIndex:10];
        [enc setBytes:rdxn_s   length:(nwp + 1) * sizeof(float)                 atIndex:11];
        [enc setBytes:dx_wgt_s length:std::max(1, nwp - 1) * sizeof(float)      atIndex:12];
        [enc setBytes:matls    length:n_matl * sizeof(MatlPropGPU)              atIndex:13];
        [enc setBuffer:b_tf    offset:0 atIndex:14];
        [enc setBuffer:b_tb    offset:0 atIndex:15];
        [enc setBuffer:b_qrout offset:0 atIndex:16];
        [enc setBuffer:b_qcon  offset:0 atIndex:17];
        [enc setBuffer:b_mdot  offset:0 atIndex:18];
        [enc setBytes:&P       length:sizeof(PyroThomasParams)                  atIndex:19];

        NSUInteger tg_size = std::min<NSUInteger>(256, [ctx.pso_pyro maxTotalThreadsPerThreadgroup]);
        NSUInteger n_groups = (nw + tg_size - 1) / tg_size;
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] == MTLCommandBufferStatusError) {
            fprintf(stderr, "[metal_rad_wall] Pyrolysis+Thomas command buffer error: %s\n",
                    [[[cmd error] localizedDescription] UTF8String]);
            return -4;
        }

        ctx.last_gpu_hw_ms = ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1000.0;

        if (!zc[0])  { std::memcpy(tmp_soa,       [b_tmp contents],   tmp_bytes); ctx.staging_copies++; }
        if (!zc[1])  { std::memcpy(rho_soa,       [b_rho contents],   rho_bytes); ctx.staging_copies++; }
        if (!zc[9])  { std::memcpy(tmp_f_out,     [b_tf contents],    w_bytes);   ctx.staging_copies++; }
        if (!zc[10]) { std::memcpy(tmp_b_out,     [b_tb contents],    w_bytes);   ctx.staging_copies++; }
        if (!zc[11]) { std::memcpy(q_rad_out,     [b_qrout contents], w_bytes);   ctx.staging_copies++; }
        if (!zc[12]) { std::memcpy(q_con_f_out,   [b_qcon contents],  w_bytes);   ctx.staging_copies++; }
        if (!zc[13]) { std::memcpy(mdot_pyro_out, [b_mdot contents],  w_bytes);   ctx.staging_copies++; }
        return 0;
    }
}

} // extern "C"
