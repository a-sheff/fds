// Apple Metal 3+ Compute Kernels for FDS FVDOM Radiation Transport
// Supports both exact-grade double-float (df64 = float2 hi+lo) and native FP32 modes.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

// Double-float (df64) arithmetic: x = hi, y = lo (~48-bit mantissa precision)
inline float2 df_from_f(float a) {
    return float2(a, 0.0f);
}

inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

inline float2 df_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 df_two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    float2 t = df_two_sum(a.y, b.y);
    s.y += t.x;
    s = df_quick_two_sum(s.x, s.y);
    s.y += t.y;
    return df_quick_two_sum(s.x, s.y);
}

inline float2 df_sub(float2 a, float2 b) {
    return df_add(a, float2(-b.x, -b.y));
}

inline float2 df_mul(float2 a, float2 b) {
    float2 p = df_two_prod(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return df_quick_two_sum(p.x, p.y);
}

inline float2 df_mul_f(float2 a, float b) {
    float2 p = df_two_prod(a.x, b);
    p.y += a.y * b;
    return df_quick_two_sum(p.x, p.y);
}

inline float2 df_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = df_sub(a, df_mul_f(b, q1));
    float q2 = r.x / b.x;
    r = df_sub(r, df_mul_f(b, q2));
    float q3 = r.x / b.x;
    float2 out = df_two_sum(q1, q2);
    return df_add(out, df_from_f(q3));
}

inline float2 df_max0(float2 a) {
    return (a.x > 0.0f || (a.x == 0.0f && a.y > 0.0f)) ? a : float2(0.0f, 0.0f);
}

inline bool df_is_neg(float2 a) {
    return (a.x < 0.0f) || (a.x == 0.0f && a.y < 0.0f);
}

inline float2 df_simd_sum(float2 v) {
    for (ushort mask = 16; mask > 0; mask >>= 1) {
        float2 other = simd_shuffle_xor(v, mask);
        v = df_add(v, other);
    }
    return v;
}

struct FVDOMSweepParams {
    uint ibar;
    uint jbar;
    uint kbar;
    uint nti;
    uint ntj;
    uint ntk;
    uint na_total;
    uint na_oct;
    uint n_chunks;
    uint a_stride;
    int istep;
    int jstep;
    int kstep;
    uint rad_diff_scheme;
    uint n_exp_weight;
    uint diag_offset;
    uint ang_base;
    uint n_cells;
    float f_exp_weight_max;
    float rdtau_exp_weight;
    float il_ambient_f;
    float two_eps_f;
    float2 f_exp_weight_max_df;
    float2 rdtau_exp_weight_df;
    float2 il_ambient_df;
    float2 two_eps_df;
    uint uiid_base_chunk;
    uint pad0;
};

struct AngleData {
    float2 axl_df;
    float2 ayl_df;
    float2 azl_df;
    float2 rx_df;
    float2 ry_df;
    float2 rz_df;
    float2 rsa_df;
    float2 src_fac_df;
    float2 weight_df;
    float axl_f;
    float ayl_f;
    float azl_f;
    float rx_f;
    float ry_f;
    float rz_f;
    float rsa_f;
    float src_fac_f;
    float weight_f;
    uint orig_ia;
    uint pad0;
};

// Fill upwind entry planes (plane 0) for the current octant
kernel void fvdom_fill_entry_planes_fp32(
    constant FVDOMSweepParams& P [[buffer(0)]],
    device const AngleData* angles [[buffer(1)]],
    device const float* xf_bval [[buffer(2)]],
    device const float* yf_bval [[buffer(3)]],
    device const float* zf_bval [[buffer(4)]],
    device const int* xf_interp_slot [[buffer(5)]],
    device const int* yf_interp_slot [[buffer(6)]],
    device const int* zf_interp_slot [[buffer(7)]],
    device const float* interp_bval [[buffer(8)]],
    device float* xf_planes [[buffer(9)]],
    device float* yf_planes [[buffer(10)]],
    device float* zf_planes [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint idx2 = gid.x;
    uint a_loc = gid.y;
    if (a_loc >= P.a_stride) return;
    uint orig_ia = (a_loc < P.na_oct) ? angles[P.ang_base + a_loc].orig_ia : 0u;

    uint jk_max = P.jbar * P.kbar;
    if (idx2 < jk_max) {
        float val = P.il_ambient_f;
        if (a_loc < P.na_oct) {
            int islot = xf_interp_slot[idx2];
            val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : xf_bval[idx2];
        }
        xf_planes[idx2 * P.a_stride + a_loc] = val;
    }

    uint ik_max = P.ibar * P.kbar;
    if (idx2 < ik_max) {
        float val = P.il_ambient_f;
        if (a_loc < P.na_oct) {
            int islot = yf_interp_slot[idx2];
            val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : yf_bval[idx2];
        }
        yf_planes[idx2 * P.a_stride + a_loc] = val;
    }

    uint ij_max = P.ibar * P.jbar;
    if (idx2 < ij_max) {
        float val = P.il_ambient_f;
        if (a_loc < P.na_oct) {
            int islot = zf_interp_slot[idx2];
            val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : zf_bval[idx2];
        }
        zf_planes[idx2 * P.a_stride + a_loc] = val;
    }
}

kernel void fvdom_fill_entry_planes_df64(
    constant FVDOMSweepParams& P [[buffer(0)]],
    device const AngleData* angles [[buffer(1)]],
    device const float2* xf_bval [[buffer(2)]],
    device const float2* yf_bval [[buffer(3)]],
    device const float2* zf_bval [[buffer(4)]],
    device const int* xf_interp_slot [[buffer(5)]],
    device const int* yf_interp_slot [[buffer(6)]],
    device const int* zf_interp_slot [[buffer(7)]],
    device const float2* interp_bval [[buffer(8)]],
    device float2* xf_planes [[buffer(9)]],
    device float2* yf_planes [[buffer(10)]],
    device float2* zf_planes [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint idx2 = gid.x;
    uint a_loc = gid.y;
    if (a_loc >= P.a_stride) return;
    uint orig_ia = (a_loc < P.na_oct) ? angles[P.ang_base + a_loc].orig_ia : 0u;

    uint jk_max = P.jbar * P.kbar;
    if (idx2 < jk_max) {
        float2 val = P.il_ambient_df;
        if (a_loc < P.na_oct) {
            int islot = xf_interp_slot[idx2];
            val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : xf_bval[idx2];
        }
        xf_planes[idx2 * P.a_stride + a_loc] = val;
    }

    uint ik_max = P.ibar * P.kbar;
    if (idx2 < ik_max) {
        float2 val = P.il_ambient_df;
        if (a_loc < P.na_oct) {
            int islot = yf_interp_slot[idx2];
            val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : yf_bval[idx2];
        }
        yf_planes[idx2 * P.a_stride + a_loc] = val;
    }

    uint ij_max = P.ibar * P.jbar;
    if (idx2 < ij_max) {
        float2 val = P.il_ambient_df;
        if (a_loc < P.na_oct) {
            int islot = zf_interp_slot[idx2];
            val = (islot >= 0) ? interp_bval[(uint)islot * P.na_total + orig_ia] : zf_bval[idx2];
        }
        zf_planes[idx2 * P.a_stride + a_loc] = val;
    }
}

// Blocked 8x8x8 wavefront tile sweep (FP32)
// Threadgroup = 32 threads (1 SIMD-group), lane l handles 1 angle in chunk.
kernel void fvdom_sweep_tile_fp32(
    constant FVDOMSweepParams& P [[buffer(0)]],
    device const uint* tile_coords [[buffer(1)]],
    device const AngleData* angles [[buffer(2)]],
    device const float* dx [[buffer(3)]],
    device const float* dy [[buffer(4)]],
    device const float* dz [[buffer(5)]],
    device const float* rdx [[buffer(6)]],
    device const float* rdy [[buffer(7)]],
    device const float* rdz [[buffer(8)]],
    device const float* exp_a [[buffer(9)]],
    device const float* exp_b [[buffer(10)]],
    device const float* extcoe [[buffer(11)]],
    device const float* rte_src [[buffer(12)]],
    device const int* cell_spec [[buffer(13)]],
    device const int* spec_walls [[buffer(14)]],
    device const float* wall_bval [[buffer(15)]],
    device const uint* cell_cap [[buffer(16)]],
    device const uint* cap_slot [[buffer(17)]],
    device const uchar* cap_kind [[buffer(18)]],
    device float* xf_planes [[buffer(19)]],
    device float* yf_planes [[buffer(20)]],
    device float* zf_planes [[buffer(21)]],
    device float* uiid_chunks [[buffer(22)]],
    device float* cap_out [[buffer(23)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_zf[64][32];
    threadgroup float tg_ext[512];
    threadgroup float tg_src[512];
    threadgroup int   tg_spec[512];

    uint packed = tile_coords[P.diag_offset + tgid.x];
    uint ti_s = packed & 0x3FFu;
    uint tj_s = (packed >> 10) & 0x3FFu;
    uint tk_s = (packed >> 20) & 0x3FFu;

    uint chunk = tgid.y;
    uint a_loc = chunk * 32u + tid;
    bool active = (a_loc < P.na_oct);

    uint ibar = P.ibar;
    uint jbar = P.jbar;
    uint kbar = P.kbar;

    // Cooperatively load tile-local EXTCOE, RTE_SOURCE, CELL_SPEC
    for (uint m = tid; m < 512u; m += 32u) {
        uint il = m & 7u;
        uint jl = (m >> 3) & 7u;
        uint kl = (m >> 6) & 7u;
        uint isw = ti_s * 8u + il;
        uint jsw = tj_s * 8u + jl;
        uint ksw = tk_s * 8u + kl;
        if (isw < ibar && jsw < jbar && ksw < kbar) {
            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
            uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);
            uint gidx = ig + ibar * (jg + jbar * kg);
            tg_ext[m] = extcoe[gidx];
            tg_src[m] = rte_src[gidx];
            tg_spec[m] = cell_spec[gidx];
        } else {
            tg_ext[m] = 0.0f;
            tg_src[m] = 0.0f;
            tg_spec[m] = -1;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    AngleData ang = angles[P.ang_base + (active ? a_loc : 0u)];
    float axl = ang.axl_f;
    float ayl = ang.ayl_f;
    float azl = ang.azl_f;
    float rx = ang.rx_f;
    float ry = ang.ry_f;
    float rz = ang.rz_f;
    float rsa = ang.rsa_f;
    float src_fac = ang.src_fac_f;
    float weight = active ? ang.weight_f : 0.0f;
    uint orig_ia = ang.orig_ia;

    uint face_x_idx = (P.istep > 0) ? 0u : 1u;
    uint face_y_idx = (P.jstep > 0) ? 2u : 3u;
    uint face_z_idx = (P.kstep > 0) ? 4u : 5u;

    uint ni_lim = min(8u, ibar - ti_s * 8u);
    uint nj_lim = min(8u, jbar - tj_s * 8u);
    uint nk_lim = min(8u, kbar - tk_s * 8u);

    // Load Z-upwind plane for this tile
    for (uint jl = 0; jl < nj_lim; ++jl) {
        uint jsw = tj_s * 8u + jl;
        uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
        for (uint il = 0; il < ni_lim; ++il) {
            uint isw = ti_s * 8u + il;
            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
            uint z_off = ((tk_s * jbar + jg) * ibar + ig) * P.a_stride + a_loc;
            tg_zf[(jl << 3) | il][tid] = active ? zf_planes[z_off] : 0.0f;
        }
    }

    for (uint kl = 0; kl < nk_lim; ++kl) {
        uint ksw = tk_s * 8u + kl;
        uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);
        float dzk = dz[kg];
        float rdzk = rdz[kg];
        float az = azl * rdzk;
        float cz = dzk * rz;

        // Load Y-upwind line for this k_loc
        float yf_k[8];
        for (uint il = 0; il < ni_lim; ++il) {
            uint isw = ti_s * 8u + il;
            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
            uint y_off = ((tj_s * kbar + kg) * ibar + ig) * P.a_stride + a_loc;
            yf_k[il] = active ? yf_planes[y_off] : 0.0f;
        }

        for (uint jl = 0; jl < nj_lim; ++jl) {
            uint jsw = tj_s * 8u + jl;
            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
            float dyj = dy[jg];
            float rdyj = rdy[jg];
            float ay = ayl * rdyj;
            float cy = dyj * ry;

            uint x_off = ((ti_s * kbar + kg) * jbar + jg) * P.a_stride + a_loc;
            float xu = active ? xf_planes[x_off] : 0.0f;

            for (uint il = 0; il < ni_lim; ++il) {
                uint isw = ti_s * 8u + il;
                uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
                uint m = (kl << 6) | (jl << 3) | il;
                uint gidx = ig + ibar * (jg + jbar * kg);

                float kap = tg_ext[m];
                float src = tg_src[m];
                int sp = tg_spec[m];

                float ilc = 0.0f;
                float xd = 0.0f;
                float yd = 0.0f;
                float zd = 0.0f;

                if (sp < 0) {
                    ilc = P.il_ambient_f;
                    xd = ilc;
                    yd = ilc;
                    zd = ilc;
                } else {
                    float dxi = dx[ig];
                    float rdxi = rdx[ig];
                    float ax = axl * rdxi;
                    float cx = dxi * rx;

                    float fx = 2.0f, fy = 2.0f, fz = 2.0f;
                    if (P.rad_diff_scheme == 1u) {
                        fx = 1.0f; fy = 1.0f; fz = 1.0f;
                    } else if (kap > P.two_eps_f) {
                        float fx_raw = kap * cx;
                        if (fx_raw >= P.f_exp_weight_max) {
                            float tau = fx_raw / P.rdtau_exp_weight;
                            fx = tau / (tau - 1.0f);
                        } else {
                            int it = clamp((int)fx_raw, 0, (int)P.n_exp_weight - 1);
                            fx = exp_a[it] + fx_raw * exp_b[it];
                        }
                        float fy_raw = kap * cy;
                        if (fy_raw >= P.f_exp_weight_max) {
                            float tau = fy_raw / P.rdtau_exp_weight;
                            fy = tau / (tau - 1.0f);
                        } else {
                            int it = clamp((int)fy_raw, 0, (int)P.n_exp_weight - 1);
                            fy = exp_a[it] + fy_raw * exp_b[it];
                        }
                        float fz_raw = kap * cz;
                        if (fz_raw >= P.f_exp_weight_max) {
                            float tau = fz_raw / P.rdtau_exp_weight;
                            fz = tau / (tau - 1.0f);
                        } else {
                            int it = clamp((int)fz_raw, 0, (int)P.n_exp_weight - 1);
                            fz = exp_a[it] + fz_raw * exp_b[it];
                        }
                    }

                    float xul = xu;
                    float yul = yf_k[il];
                    float zul = tg_zf[(jl << 3) | il][tid];
                    if (sp > 0) {
                        uint base_w = (uint)(sp - 1) * 6u;
                        int iwx = spec_walls[base_w + face_x_idx];
                        int iwy = spec_walls[base_w + face_y_idx];
                        int iwz = spec_walls[base_w + face_z_idx];
                        if (iwx > 0) xul = wall_bval[iwx - 1];
                        if (iwy > 0) yul = wall_bval[iwy - 1];
                        if (iwz > 0) zul = wall_bval[iwz - 1];
                    }

                    float bx = ax * fx;
                    float by = ay * fy;
                    float bz = az * fz;
                    float rap = 1.0f / (bx + by + bz + kap * rsa);
                    ilc = rap * (bx * xul + by * yul + bz * zul + src_fac * src);
                    if (sp > 0) ilc = max(0.0f, ilc);
                    xd = fx * ilc - (fx - 1.0f) * xul;
                    yd = fy * ilc - (fy - 1.0f) * yul;
                    zd = fz * ilc - (fz - 1.0f) * zul;

                    float dneg = min(min(ilc, xd), min(yd, zd));
                    if (dneg < 0.0f) {
                        ilc = max(0.0f, ilc);
                        if (P.rad_diff_scheme != 1u) {
                            bool m0 = false, m1 = false, m2 = false;
                            float fwx = fx, fwy = fy, fwz = fz;
                            float fwxd = fx, fwyd = fy, fwzd = fz;
                            for (int nit = 0; nit < 3; ++nit) {
                                bool added = false;
                                if (!m0 && xd < 0.0f) { m0 = true; added = true; }
                                if (!m1 && yd < 0.0f) { m1 = true; added = true; }
                                if (!m2 && zd < 0.0f) { m2 = true; added = true; }
                                if (!added) break;
                                if (m0) { xd = 0.0f; fwx = 1.0f; fwxd = 0.0f; }
                                if (m1) { yd = 0.0f; fwy = 1.0f; fwyd = 0.0f; }
                                if (m2) { zd = 0.0f; fwz = 1.0f; fwzd = 0.0f; }
                                float asum = ax * fwxd + ay * fwyd + az * fwzd;
                                float aiusum = ax * fwx * xul + ay * fwy * yul + az * fwz * zul;
                                ilc = max(0.0f, (aiusum + src_fac * src) / (asum + kap * rsa));
                                if (!m0) xd = fwx * ilc - (fwx - 1.0f) * xul;
                                if (!m1) yd = fwy * ilc - (fwy - 1.0f) * yul;
                                if (!m2) zd = fwz * ilc - (fwz - 1.0f) * zul;
                            }
                        }
                    }
                }

                xu = xd;
                yf_k[il] = yd;
                tg_zf[(jl << 3) | il][tid] = zd;

                uint cap_meta = cell_cap[gidx];
                if (cap_meta != 0u && active) {
                    uint cnt = cap_meta >> 24;
                    uint start = cap_meta & 0xFFFFFFu;
                    for (uint c = 0u; c < cnt; ++c) {
                        uint sl = cap_slot[start + c];
                        uchar kd = cap_kind[start + c];
                        float cval = ilc;
                        if (kd == 1u) cval = xd;
                        else if (kd == 2u) cval = yd;
                        else if (kd == 3u) cval = zd;
                        cap_out[sl * P.na_total + orig_ia] = cval;
                    }
                }

                float gsum = simd_sum(weight * ilc);
                if (tid == 0u) {
                    uiid_chunks[(P.uiid_base_chunk + chunk) * P.n_cells + gidx] += gsum;
                }
            }

            if (ti_s + 1u < P.nti && active) {
                uint x_out = (((ti_s + 1u) * kbar + kg) * jbar + jg) * P.a_stride + a_loc;
                xf_planes[x_out] = xu;
            }
        }

        if (tj_s + 1u < P.ntj && active) {
            for (uint il = 0; il < ni_lim; ++il) {
                uint isw = ti_s * 8u + il;
                uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
                uint y_out = (((tj_s + 1u) * kbar + kg) * ibar + ig) * P.a_stride + a_loc;
                yf_planes[y_out] = yf_k[il];
            }
        }
    }

    if (tk_s + 1u < P.ntk && active) {
        for (uint jl = 0; jl < nj_lim; ++jl) {
            uint jsw = tj_s * 8u + jl;
            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
            for (uint il = 0; il < ni_lim; ++il) {
                uint isw = ti_s * 8u + il;
                uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
                uint z_out = (((tk_s + 1u) * jbar + jg) * ibar + ig) * P.a_stride + a_loc;
                zf_planes[z_out] = tg_zf[(jl << 3) | il][tid];
            }
        }
    }
}

// Blocked 8x8x8 wavefront tile sweep (df64 = float2 hi+lo, ~48-bit precision)
kernel void fvdom_sweep_tile_df64(
    constant FVDOMSweepParams& P [[buffer(0)]],
    device const uint* tile_coords [[buffer(1)]],
    device const AngleData* angles [[buffer(2)]],
    device const float2* dx [[buffer(3)]],
    device const float2* dy [[buffer(4)]],
    device const float2* dz [[buffer(5)]],
    device const float2* rdx [[buffer(6)]],
    device const float2* rdy [[buffer(7)]],
    device const float2* rdz [[buffer(8)]],
    device const float2* exp_a [[buffer(9)]],
    device const float2* exp_b [[buffer(10)]],
    device const float2* extcoe [[buffer(11)]],
    device const float2* rte_src [[buffer(12)]],
    device const int* cell_spec [[buffer(13)]],
    device const int* spec_walls [[buffer(14)]],
    device const float2* wall_bval [[buffer(15)]],
    device const uint* cell_cap [[buffer(16)]],
    device const uint* cap_slot [[buffer(17)]],
    device const uchar* cap_kind [[buffer(18)]],
    device float2* xf_planes [[buffer(19)]],
    device float2* yf_planes [[buffer(20)]],
    device float2* zf_planes [[buffer(21)]],
    device float2* uiid_chunks [[buffer(22)]],
    device float2* cap_out [[buffer(23)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float2 tg_zf[64][32];
    threadgroup float2 tg_ext[512];
    threadgroup float2 tg_src[512];
    threadgroup int    tg_spec[512];

    uint packed = tile_coords[P.diag_offset + tgid.x];
    uint ti_s = packed & 0x3FFu;
    uint tj_s = (packed >> 10) & 0x3FFu;
    uint tk_s = (packed >> 20) & 0x3FFu;

    uint chunk = tgid.y;
    uint a_loc = chunk * 32u + tid;
    bool active = (a_loc < P.na_oct);

    uint ibar = P.ibar;
    uint jbar = P.jbar;
    uint kbar = P.kbar;

    for (uint m = tid; m < 512u; m += 32u) {
        uint il = m & 7u;
        uint jl = (m >> 3) & 7u;
        uint kl = (m >> 6) & 7u;
        uint isw = ti_s * 8u + il;
        uint jsw = tj_s * 8u + jl;
        uint ksw = tk_s * 8u + kl;
        if (isw < ibar && jsw < jbar && ksw < kbar) {
            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
            uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);
            uint gidx = ig + ibar * (jg + jbar * kg);
            tg_ext[m] = extcoe[gidx];
            tg_src[m] = rte_src[gidx];
            tg_spec[m] = cell_spec[gidx];
        } else {
            tg_ext[m] = float2(0.0f);
            tg_src[m] = float2(0.0f);
            tg_spec[m] = -1;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    AngleData ang = angles[P.ang_base + (active ? a_loc : 0u)];
    float2 axl = ang.axl_df;
    float2 ayl = ang.ayl_df;
    float2 azl = ang.azl_df;
    float2 rx = ang.rx_df;
    float2 ry = ang.ry_df;
    float2 rz = ang.rz_df;
    float2 rsa = ang.rsa_df;
    float2 src_fac = ang.src_fac_df;
    float2 weight = active ? ang.weight_df : float2(0.0f);
    uint orig_ia = ang.orig_ia;

    uint face_x_idx = (P.istep > 0) ? 0u : 1u;
    uint face_y_idx = (P.jstep > 0) ? 2u : 3u;
    uint face_z_idx = (P.kstep > 0) ? 4u : 5u;

    uint ni_lim = min(8u, ibar - ti_s * 8u);
    uint nj_lim = min(8u, jbar - tj_s * 8u);
    uint nk_lim = min(8u, kbar - tk_s * 8u);

    for (uint jl = 0; jl < nj_lim; ++jl) {
        uint jsw = tj_s * 8u + jl;
        uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
        for (uint il = 0; il < ni_lim; ++il) {
            uint isw = ti_s * 8u + il;
            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
            uint z_off = ((tk_s * jbar + jg) * ibar + ig) * P.a_stride + a_loc;
            tg_zf[(jl << 3) | il][tid] = active ? zf_planes[z_off] : float2(0.0f);
        }
    }

    float2 one_df = float2(1.0f, 0.0f);
    float2 two_df = float2(2.0f, 0.0f);

    for (uint kl = 0; kl < nk_lim; ++kl) {
        uint ksw = tk_s * 8u + kl;
        uint kg = (P.kstep > 0) ? ksw : (kbar - 1u - ksw);
        float2 dzk = dz[kg];
        float2 rdzk = rdz[kg];
        float2 az = df_mul(azl, rdzk);
        float2 cz = df_mul(dzk, rz);

        float2 yf_k[8];
        for (uint il = 0; il < ni_lim; ++il) {
            uint isw = ti_s * 8u + il;
            uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
            uint y_off = ((tj_s * kbar + kg) * ibar + ig) * P.a_stride + a_loc;
            yf_k[il] = active ? yf_planes[y_off] : float2(0.0f);
        }

        for (uint jl = 0; jl < nj_lim; ++jl) {
            uint jsw = tj_s * 8u + jl;
            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
            float2 dyj = dy[jg];
            float2 rdyj = rdy[jg];
            float2 ay = df_mul(ayl, rdyj);
            float2 cy = df_mul(dyj, ry);

            uint x_off = ((ti_s * kbar + kg) * jbar + jg) * P.a_stride + a_loc;
            float2 xu = active ? xf_planes[x_off] : float2(0.0f);

            for (uint il = 0; il < ni_lim; ++il) {
                uint isw = ti_s * 8u + il;
                uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
                uint m = (kl << 6) | (jl << 3) | il;
                uint gidx = ig + ibar * (jg + jbar * kg);

                float2 kap = tg_ext[m];
                float2 src = tg_src[m];
                int sp = tg_spec[m];

                float2 ilc = float2(0.0f);
                float2 xd = float2(0.0f);
                float2 yd = float2(0.0f);
                float2 zd = float2(0.0f);

                if (sp < 0) {
                    ilc = P.il_ambient_df;
                    xd = ilc;
                    yd = ilc;
                    zd = ilc;
                } else {
                    float2 dxi = dx[ig];
                    float2 rdxi = rdx[ig];
                    float2 ax = df_mul(axl, rdxi);
                    float2 cx = df_mul(dxi, rx);

                    float2 fx = two_df, fy = two_df, fz = two_df;
                    if (P.rad_diff_scheme == 1u) {
                        fx = one_df; fy = one_df; fz = one_df;
                    } else if (df_is_neg(df_sub(P.two_eps_df, kap))) {
                        float2 fx_raw = df_mul(kap, cx);
                        if (!df_is_neg(df_sub(fx_raw, P.f_exp_weight_max_df))) {
                            float2 tau = df_div(fx_raw, P.rdtau_exp_weight_df);
                            fx = df_div(tau, df_sub(tau, one_df));
                        } else {
                            int it = clamp((int)fx_raw.x, 0, (int)P.n_exp_weight - 1);
                            fx = df_add(exp_a[it], df_mul(fx_raw, exp_b[it]));
                        }
                        float2 fy_raw = df_mul(kap, cy);
                        if (!df_is_neg(df_sub(fy_raw, P.f_exp_weight_max_df))) {
                            float2 tau = df_div(fy_raw, P.rdtau_exp_weight_df);
                            fy = df_div(tau, df_sub(tau, one_df));
                        } else {
                            int it = clamp((int)fy_raw.x, 0, (int)P.n_exp_weight - 1);
                            fy = df_add(exp_a[it], df_mul(fy_raw, exp_b[it]));
                        }
                        float2 fz_raw = df_mul(kap, cz);
                        if (!df_is_neg(df_sub(fz_raw, P.f_exp_weight_max_df))) {
                            float2 tau = df_div(fz_raw, P.rdtau_exp_weight_df);
                            fz = df_div(tau, df_sub(tau, one_df));
                        } else {
                            int it = clamp((int)fz_raw.x, 0, (int)P.n_exp_weight - 1);
                            fz = df_add(exp_a[it], df_mul(fz_raw, exp_b[it]));
                        }
                    }

                    float2 xul = xu;
                    float2 yul = yf_k[il];
                    float2 zul = tg_zf[(jl << 3) | il][tid];
                    if (sp > 0) {
                        uint base_w = (uint)(sp - 1) * 6u;
                        int iwx = spec_walls[base_w + face_x_idx];
                        int iwy = spec_walls[base_w + face_y_idx];
                        int iwz = spec_walls[base_w + face_z_idx];
                        if (iwx > 0) xul = wall_bval[iwx - 1];
                        if (iwy > 0) yul = wall_bval[iwy - 1];
                        if (iwz > 0) zul = wall_bval[iwz - 1];
                    }

                    float2 bx = df_mul(ax, fx);
                    float2 by = df_mul(ay, fy);
                    float2 bz = df_mul(az, fz);
                    float2 denom = df_add(df_add(bx, by), df_add(bz, df_mul(kap, rsa)));
                    float2 numer = df_add(df_add(df_mul(bx, xul), df_mul(by, yul)),
                                          df_add(df_mul(bz, zul), df_mul(src_fac, src)));
                    ilc = df_div(numer, denom);
                    if (sp > 0) ilc = df_max0(ilc);
                    xd = df_sub(df_mul(fx, ilc), df_mul(df_sub(fx, one_df), xul));
                    yd = df_sub(df_mul(fy, ilc), df_mul(df_sub(fy, one_df), yul));
                    zd = df_sub(df_mul(fz, ilc), df_mul(df_sub(fz, one_df), zul));

                    if (df_is_neg(ilc) || df_is_neg(xd) || df_is_neg(yd) || df_is_neg(zd)) {
                        ilc = df_max0(ilc);
                        if (P.rad_diff_scheme != 1u) {
                            bool m0 = false, m1 = false, m2 = false;
                            float2 fwx = fx, fwy = fy, fwz = fz;
                            float2 fwxd = fx, fwyd = fy, fwzd = fz;
                            for (int nit = 0; nit < 3; ++nit) {
                                bool added = false;
                                if (!m0 && df_is_neg(xd)) { m0 = true; added = true; }
                                if (!m1 && df_is_neg(yd)) { m1 = true; added = true; }
                                if (!m2 && df_is_neg(zd)) { m2 = true; added = true; }
                                if (!added) break;
                                if (m0) { xd = float2(0.0f); fwx = one_df; fwxd = float2(0.0f); }
                                if (m1) { yd = float2(0.0f); fwy = one_df; fwyd = float2(0.0f); }
                                if (m2) { zd = float2(0.0f); fwz = one_df; fwzd = float2(0.0f); }
                                float2 asum = df_add(df_mul(ax, fwxd), df_add(df_mul(ay, fwyd), df_mul(az, fwzd)));
                                float2 aiusum = df_add(df_mul(df_mul(ax, fwx), xul),
                                                       df_add(df_mul(df_mul(ay, fwy), yul), df_mul(df_mul(az, fwz), zul)));
                                ilc = df_max0(df_div(df_add(aiusum, df_mul(src_fac, src)),
                                                     df_add(asum, df_mul(kap, rsa))));
                                if (!m0) xd = df_sub(df_mul(fwx, ilc), df_mul(df_sub(fwx, one_df), xul));
                                if (!m1) yd = df_sub(df_mul(fwy, ilc), df_mul(df_sub(fwy, one_df), yul));
                                if (!m2) zd = df_sub(df_mul(fwz, ilc), df_mul(df_sub(fwz, one_df), zul));
                            }
                        }
                    }
                }

                xu = xd;
                yf_k[il] = yd;
                tg_zf[(jl << 3) | il][tid] = zd;

                uint cap_meta = cell_cap[gidx];
                if (cap_meta != 0u && active) {
                    uint cnt = cap_meta >> 24;
                    uint start = cap_meta & 0xFFFFFFu;
                    for (uint c = 0u; c < cnt; ++c) {
                        uint sl = cap_slot[start + c];
                        uchar kd = cap_kind[start + c];
                        float2 cval = ilc;
                        if (kd == 1u) cval = xd;
                        else if (kd == 2u) cval = yd;
                        else if (kd == 3u) cval = zd;
                        cap_out[sl * P.na_total + orig_ia] = cval;
                    }
                }

                float2 gsum = df_simd_sum(df_mul(weight, ilc));
                if (tid == 0u) {
                    uint u_idx = (P.uiid_base_chunk + chunk) * P.n_cells + gidx;
                    uiid_chunks[u_idx] = df_add(uiid_chunks[u_idx], gsum);
                }
            }

            if (ti_s + 1u < P.nti && active) {
                uint x_out = (((ti_s + 1u) * kbar + kg) * jbar + jg) * P.a_stride + a_loc;
                xf_planes[x_out] = xu;
            }
        }

        if (tj_s + 1u < P.ntj && active) {
            for (uint il = 0; il < ni_lim; ++il) {
                uint isw = ti_s * 8u + il;
                uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
                uint y_out = (((tj_s + 1u) * kbar + kg) * ibar + ig) * P.a_stride + a_loc;
                yf_planes[y_out] = yf_k[il];
            }
        }
    }

    if (tk_s + 1u < P.ntk && active) {
        for (uint jl = 0; jl < nj_lim; ++jl) {
            uint jsw = tj_s * 8u + jl;
            uint jg = (P.jstep > 0) ? jsw : (jbar - 1u - jsw);
            for (uint il = 0; il < ni_lim; ++il) {
                uint isw = ti_s * 8u + il;
                uint ig = (P.istep > 0) ? isw : (ibar - 1u - isw);
                uint z_out = (((tk_s + 1u) * jbar + jg) * ibar + ig) * P.a_stride + a_loc;
                zf_planes[z_out] = tg_zf[(jl << 3) | il][tid];
            }
        }
    }
}

// Final chunk reduction kernels (sum chunk 0..n_chunks-1 into chunk 0)
kernel void fvdom_reduce_uiid_fp32(
    constant uint& n_cells [[buffer(0)]],
    constant uint& n_chunks [[buffer(1)]],
    device float* uiid_chunks [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= n_cells) return;
    float s = uiid_chunks[id];
    for (uint c = 1u; c < n_chunks; ++c) {
        s += uiid_chunks[c * n_cells + id];
    }
    uiid_chunks[id] = s;
}

kernel void fvdom_reduce_uiid_df64(
    constant uint& n_cells [[buffer(0)]],
    constant uint& n_chunks [[buffer(1)]],
    device float2* uiid_chunks [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= n_cells) return;
    float2 s = uiid_chunks[id];
    for (uint c = 1u; c < n_chunks; ++c) {
        s = df_add(s, uiid_chunks[c * n_cells + id]);
    }
    uiid_chunks[id] = s;
}
