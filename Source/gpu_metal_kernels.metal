// Apple Metal 3+ Compute Kernels for FDS FVDOM Radiation Transport
// High-occupancy 4x4x4 register-resident 8-octant concurrent 2D-front wavefront kernels.
// Supports both exact-grade double-float (df64 = float2 hi+lo) and native FP32 modes.

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

#include <metal_stdlib>
using namespace metal;

typedef float2 df64;

inline df64 df_from_f(float a)
{
    return df64(a, 0.0f);
}

inline df64 df_two_sum(float a, float b)
{
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return df64(s, e);
}

inline df64 df_quick_two_sum(float a, float b)
{
    float s = a + b;
    float e = b - (s - a);
    return df64(s, e);
}

inline df64 df_two_prod(float a, float b)
{
    float p = a * b;
    float e = fma(a, b, -p);
    return df64(p, e);
}

inline df64 df_add(df64 a, df64 b)
{
    df64 s = df_two_sum(a.x, b.x);
    df64 t = df_two_sum(a.y, b.y);
    s.y += t.x;
    s = df_quick_two_sum(s.x, s.y);
    s.y += t.y;
    return df_quick_two_sum(s.x, s.y);
}

inline df64 df_sub(df64 a, df64 b)
{
    return df_add(a, df64(-b.x, -b.y));
}

inline df64 df_mul(df64 a, df64 b)
{
    df64 p = df_two_prod(a.x, b.x);
    p.y += fma(a.x, b.y, a.y * b.x);
    return df_quick_two_sum(p.x, p.y);
}

inline df64 df_mul_f(df64 a, float b)
{
    df64 p = df_two_prod(a.x, b);
    p.y += a.y * b;
    return df_quick_two_sum(p.x, p.y);
}

inline df64 df_div(df64 a, df64 b)
{
    float q1 = a.x / b.x;
    df64 r = df_sub(a, df_mul_f(b, q1));
    float q2 = r.x / b.x;
    r = df_sub(r, df_mul_f(b, q2));
    float q3 = r.x / b.x;
    df64 out = df_two_sum(q1, q2);
    return df_add(out, df_from_f(q3));
}

inline df64 df_max0(df64 a)
{
    return (a.x > 0.0f || (a.x == 0.0f && a.y > 0.0f)) ? a : df64(0.0f, 0.0f);
}

inline bool df_is_neg(df64 a)
{
    return (a.x < 0.0f) || (a.x == 0.0f && a.y < 0.0f);
}

struct FvdomParams
{
    uint ibar;
    uint jbar;
    uint kbar;
    uint na_total;
    uint rad_diff_scheme;
    uint n_ew;
    uint n_simd_max;
    uint n_cells;
    uint has_special;
    uint has_interp;
    float il_ambient_f;
    float f_exp_weight_max_f;
    float rdtau_exp_weight_f;
    float two_eps_f;
    uint has_interior_cap;
    uint pad1;
    df64 il_ambient_df;
    df64 f_exp_weight_max_df;
    df64 rdtau_exp_weight_df;
    df64 two_eps_df;
    uint oct_off[8];
    uint oct_cnt[8];
    ulong xf_off[8];
    ulong yf_off[8];
    ulong zf_off[8];
};

struct AngleDataFP32
{
    float axl;
    float ayl;
    float azl;
    float rx;
    float ry;
    float rz;
    float rsa;
    float src_fac;
    float w;
    uint orig_ia;
    uint pad0;
    uint pad1;
};

struct AngleDataDF64
{
    df64 axl;
    df64 ayl;
    df64 azl;
    df64 rx;
    df64 ry;
    df64 rz;
    df64 rsa;
    df64 src_fac;
    df64 w;
    uint orig_ia;
    uint pad0;
};

// Initialize 2D upwind exterior boundary fronts for all 8 octants (FP32)
kernel void fvdom_init_faces_fp32(
    constant FvdomParams& p [[buffer(0)]],
    device const AngleDataFP32* angles [[buffer(1)]],
    device const float* xf_bval [[buffer(2)]],
    device const float* yf_bval [[buffer(3)]],
    device const float* zf_bval [[buffer(4)]],
    device const int* xf_interp_slot [[buffer(5)]],
    device const int* yf_interp_slot [[buffer(6)]],
    device const int* zf_interp_slot [[buffer(7)]],
    device const float* interp_bval [[buffer(8)]],
    device float* il_xf [[buffer(9)]],
    device float* il_yf [[buffer(10)]],
    device float* il_zf [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint a_loc = gid.x;
    const uint idx = gid.y;
    const uint oct = gid.z;
    if (oct >= 8u) return;
    const uint m_oct = p.oct_cnt[oct];
    if (a_loc >= m_oct) return;

    const uint orig_ia = angles[p.oct_off[oct] + a_loc].orig_ia;
    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint xf_side = (sx > 0) ? 0u : 1u;
    const uint yf_side = (sy > 0) ? 0u : 1u;
    const uint zf_side = (sz > 0) ? 0u : 1u;

    const uint jk = p.jbar * p.kbar;
    const uint ik = p.ibar * p.kbar;
    const uint ij = p.ibar * p.jbar;

    if (idx < jk) {
        const uint uy = idx % p.jbar;
        const uint uz = idx / p.jbar;
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const ulong fidx = (ulong)xf_side * (ulong)jk + (ulong)(iy + p.jbar * iz);
        float val = xf_bval[fidx];
        if (p.has_interp != 0u) {
            const int islot = xf_interp_slot[fidx];
            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];
        }
        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;
    }

    if (idx < ik) {
        const uint ux = idx % p.ibar;
        const uint uz = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const ulong fidx = (ulong)yf_side * (ulong)ik + (ulong)(ix + p.ibar * iz);
        float val = yf_bval[fidx];
        if (p.has_interp != 0u) {
            const int islot = yf_interp_slot[fidx];
            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];
        }
        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;
    }

    if (idx < ij) {
        const uint ux = idx % p.ibar;
        const uint uy = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const ulong fidx = (ulong)zf_side * (ulong)ij + (ulong)(ix + p.ibar * iy);
        float val = zf_bval[fidx];
        if (p.has_interp != 0u) {
            const int islot = zf_interp_slot[fidx];
            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];
        }
        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;
    }
}

// Initialize 2D upwind exterior boundary fronts for all 8 octants (DF64)
kernel void fvdom_init_faces_df64(
    constant FvdomParams& p [[buffer(0)]],
    device const AngleDataDF64* angles [[buffer(1)]],
    device const df64* xf_bval [[buffer(2)]],
    device const df64* yf_bval [[buffer(3)]],
    device const df64* zf_bval [[buffer(4)]],
    device const int* xf_interp_slot [[buffer(5)]],
    device const int* yf_interp_slot [[buffer(6)]],
    device const int* zf_interp_slot [[buffer(7)]],
    device const df64* interp_bval [[buffer(8)]],
    device df64* il_xf [[buffer(9)]],
    device df64* il_yf [[buffer(10)]],
    device df64* il_zf [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint a_loc = gid.x;
    const uint idx = gid.y;
    const uint oct = gid.z;
    if (oct >= 8u) return;
    const uint m_oct = p.oct_cnt[oct];
    if (a_loc >= m_oct) return;

    const uint orig_ia = angles[p.oct_off[oct] + a_loc].orig_ia;
    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint xf_side = (sx > 0) ? 0u : 1u;
    const uint yf_side = (sy > 0) ? 0u : 1u;
    const uint zf_side = (sz > 0) ? 0u : 1u;

    const uint jk = p.jbar * p.kbar;
    const uint ik = p.ibar * p.kbar;
    const uint ij = p.ibar * p.jbar;

    if (idx < jk) {
        const uint uy = idx % p.jbar;
        const uint uz = idx / p.jbar;
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const ulong fidx = (ulong)xf_side * (ulong)jk + (ulong)(iy + p.jbar * iz);
        df64 val = xf_bval[fidx];
        if (p.has_interp != 0u) {
            const int islot = xf_interp_slot[fidx];
            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];
        }
        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;
    }

    if (idx < ik) {
        const uint ux = idx % p.ibar;
        const uint uz = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const ulong fidx = (ulong)yf_side * (ulong)ik + (ulong)(ix + p.ibar * iz);
        df64 val = yf_bval[fidx];
        if (p.has_interp != 0u) {
            const int islot = yf_interp_slot[fidx];
            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];
        }
        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;
    }

    if (idx < ij) {
        const uint ux = idx % p.ibar;
        const uint uy = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const ulong fidx = (ulong)zf_side * (ulong)ij + (ulong)(ix + p.ibar * iy);
        df64 val = zf_bval[fidx];
        if (p.has_interp != 0u) {
            const int islot = zf_interp_slot[fidx];
            if (islot >= 0) val = interp_bval[(ulong)(uint)islot * (ulong)p.na_total + (ulong)orig_ia];
        }
        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;
    }
}

// Blocked 4x4x4 register-resident wavefront FVDOM sweep kernel (FP32)
// Grid: (n_tiles_diag, n_simd_max, 8), Threadgroup: (32, 1, 1), Zero threadgroup memory.
kernel void fvdom_sweep_fp32(
    constant FvdomParams& p [[buffer(0)]],
    device const uint4* all_tiles [[buffer(1)]],
    device const AngleDataFP32* angles [[buffer(2)]],
    device const float* grid_m [[buffer(3)]],
    device const float* ew_ab [[buffer(4)]],
    device const float* extcoe [[buffer(5)]],
    device const float* rte_src [[buffer(6)]],
    device const int* cell_spec [[buffer(7)]],
    device const int* spec_walls [[buffer(8)]],
    device const float* wall_bval [[buffer(9)]],
    device const uint* cell_cap [[buffer(10)]],
    device const uint* cap_slot [[buffer(11)]],
    device const uchar* cap_kind [[buffer(12)]],
    device float* il_xf [[buffer(13)]],
    device float* il_yf [[buffer(14)]],
    device float* il_zf [[buffer(15)]],
    device float* uiid_sg [[buffer(16)]],
    device float* cap_out [[buffer(17)]],
    constant uint2& diag_info [[buffer(18)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_idx = tgid.x;
    const uint sg_idx = tgid.y;
    const uint oct = tgid.z;
    if (tile_idx >= diag_info.y || oct >= 8u) return;

    const uint m_oct = p.oct_cnt[oct];
    const uint a_loc = sg_idx * 32u + tid;
    if (sg_idx * 32u >= m_oct) return;

    const uint4 tile = all_tiles[diag_info.x + tile_idx];
    const uint ux0 = tile.x * 4u;
    const uint uy0 = tile.y * 4u;
    const uint uz0 = tile.z * 4u;
    const uint lx_end = min(4u, p.ibar - ux0);
    const uint ly_end = min(4u, p.jbar - uy0);
    const uint lz_end = min(4u, p.kbar - uz0);

    const bool active = (a_loc < m_oct);
    AngleDataFP32 ang;
    if (active) {
        ang = angles[p.oct_off[oct] + a_loc];
    } else {
        ang.axl = 0.0f; ang.ayl = 0.0f; ang.azl = 0.0f;
        ang.rx = 0.0f; ang.ry = 0.0f; ang.rz = 0.0f;
        ang.rsa = 1.0f; ang.src_fac = 0.0f; ang.w = 0.0f; ang.orig_ia = 0u;
    }

    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint f_x_up = (sx > 0) ? 0u : 1u;
    const uint f_y_up = (sy > 0) ? 2u : 3u;
    const uint f_z_up = (sz > 0) ? 4u : 5u;

    const uint rdx_off = p.ibar;
    const uint dy_off  = 2u * p.ibar;
    const uint rdy_off = dy_off + p.jbar;
    const uint dz_off  = rdy_off + p.jbar;
    const uint rdz_off = dz_off + p.kbar;

    const uint ew_b_off = p.n_ew + 1u;
    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)p.n_cells;
    const ulong xf_base = p.xf_off[oct];
    const ulong yf_base = p.yf_off[oct];
    const ulong zf_base = p.zf_off[oct];

    float xu_reg[4][4];
    float yf_reg[4][4];
    float zf_reg[4][4];

    if (active) {
        for (uint lz = 0u; lz < lz_end; ++lz) {
            const uint uz = uz0 + lz;
            for (uint ly = 0u; ly < ly_end; ++ly) {
                const uint uy = uy0 + ly;
                xu_reg[lz][ly] = il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)];
            }
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                yf_reg[lz][lx] = il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)];
            }
        }
        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                zf_reg[ly][lx] = il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)];
            }
        }
    }

    for (uint lz = 0u; lz < lz_end; ++lz) {
        const uint uz = uz0 + lz;
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const float dz_k  = grid_m[dz_off + iz];
        const float rdz_k = grid_m[rdz_off + iz];
        const float az = ang.azl * rdz_k;
        const float cz = dz_k * ang.rz;

        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
            const float dy_j  = grid_m[dy_off + iy];
            const float rdy_j = grid_m[rdy_off + iy];
            const float ay = ang.ayl * rdy_j;
            const float cy = dy_j * ang.ry;
            float xu = active ? xu_reg[lz][ly] : 0.0f;

            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
                const uint c = ix + p.ibar * (iy + p.jbar * iz);

                const int sp = (p.has_special != 0u) ? cell_spec[c] : 0;
                float ilc = p.il_ambient_f;
                float xd = ilc;
                float yd = ilc;
                float zd = ilc;

                if (sp >= 0 && active) {
                    const float dx_i  = grid_m[ix];
                    const float rdx_i = grid_m[rdx_off + ix];
                    const float kap = extcoe[c];
                    const float src = rte_src[c];
                    float xul = xu;
                    float yul = yf_reg[lz][lx];
                    float zul = zf_reg[ly][lx];

                    if (sp > 0) {
                        const ulong bw = (ulong)(uint)(sp - 1) * 6ul;
                        const int iwx = spec_walls[bw + f_x_up];
                        const int iwy = spec_walls[bw + f_y_up];
                        const int iwz = spec_walls[bw + f_z_up];
                        if (iwx > 0) xul = wall_bval[iwx - 1];
                        if (iwy > 0) yul = wall_bval[iwy - 1];
                        if (iwz > 0) zul = wall_bval[iwz - 1];
                    }

                    const float ax = ang.axl * rdx_i;
                    if (p.rad_diff_scheme == 1u) {
                        const float rap = 1.0f / (ax + ay + az + kap * ang.rsa);
                        ilc = max(0.0f, rap * (ax * xul + ay * yul + az * zul + ang.src_fac * src));
                        xd = ilc;
                        yd = ilc;
                        zd = ilc;
                    } else {
                        float fx = 2.0f;
                        float fy = 2.0f;
                        float fz = 2.0f;
                        float fm1x = 1.0f;
                        float fm1y = 1.0f;
                        float fm1z = 1.0f;
                        if (p.rad_diff_scheme == 3u && kap > p.two_eps_f) {
                            const float kx = kap * (dx_i * ang.rx);
                            if (!isfinite(kx) || kx >= p.f_exp_weight_max_f) {
                                const float tau = kx / p.rdtau_exp_weight_f;
                                fm1x = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));
                                fx = 1.0f + fm1x;
                            } else {
                                const uint itx = min(uint(kx), p.n_ew);
                                fx = ew_ab[itx] + kx * ew_ab[ew_b_off + itx];
                                fm1x = fx - 1.0f;
                            }

                            const float ky = kap * cy;
                            if (!isfinite(ky) || ky >= p.f_exp_weight_max_f) {
                                const float tau = ky / p.rdtau_exp_weight_f;
                                fm1y = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));
                                fy = 1.0f + fm1y;
                            } else {
                                const uint ity = min(uint(ky), p.n_ew);
                                fy = ew_ab[ity] + ky * ew_ab[ew_b_off + ity];
                                fm1y = fy - 1.0f;
                            }

                            const float kz = kap * cz;
                            if (!isfinite(kz) || kz >= p.f_exp_weight_max_f) {
                                const float tau = kz / p.rdtau_exp_weight_f;
                                fm1z = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));
                                fz = 1.0f + fm1z;
                            } else {
                                const uint itz = min(uint(kz), p.n_ew);
                                fz = ew_ab[itz] + kz * ew_ab[ew_b_off + itz];
                                fm1z = fz - 1.0f;
                            }
                        }

                        const float bx = ax * fx;
                        const float by = ay * fy;
                        const float bz = az * fz;
                        const float rap = 1.0f / (bx + by + bz + kap * ang.rsa);
                        ilc = rap * (bx * xul + by * yul + bz * zul + ang.src_fac * src);
                        if (sp > 0) ilc = max(0.0f, ilc);
                        xd = fx * ilc - fm1x * xul;
                        yd = fy * ilc - fm1y * yul;
                        zd = fz * ilc - fm1z * zul;

                        if (min(min(ilc, xd), min(yd, zd)) < 0.0f) {
                            float ilv = max(0.0f, ilc);
                            xd = fx * ilv - fm1x * xul;
                            yd = fy * ilv - fm1y * yul;
                            zd = fz * ilv - fm1z * zul;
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
                                const float asum = ax * fwxd + ay * fwyd + az * fwzd;
                                const float aiusum = ax * fwx * xul + ay * fwy * yul + az * fwz * zul;
                                const float denom_n = asum + kap * ang.rsa;
                                ilv = (denom_n > p.two_eps_f)
                                    ? max(0.0f, (aiusum + ang.src_fac * src) / denom_n)
                                    : 0.0f;
                                if (!m0) xd = fwx * ilv - fm1x * xul;
                                if (!m1) yd = fwy * ilv - fm1y * yul;
                                if (!m2) zd = fwz * ilv - fm1z * zul;
                            }
                            ilc = ilv;
                        }
                    }
                }

                if (active && (p.has_interior_cap != 0u || ux == p.ibar - 1u || uy == p.jbar - 1u || uz == p.kbar - 1u)) {
                    const uint cap_meta = cell_cap[c];
                    if (cap_meta != 0u) {
                        const uint cnt = cap_meta >> 24;
                        const uint start = cap_meta & 0xFFFFFFu;
                        for (uint k = 0u; k < cnt; ++k) {
                            const uchar kd_raw = cap_kind[start + k];
                            if ((kd_raw & 4u) != 0u) {
                                const uint axis = (uint)((kd_raw >> 3) & 3u);
                                const uint want = (uint)((kd_raw >> 5) & 1u);
                                if (((oct >> axis) & 1u) != want) continue;
                            }
                            const uint sl = cap_slot[start + k];
                            const uchar kd = kd_raw & 3u;
                            float cval = ilc;
                            if (kd == 1u) cval = xd;
                            else if (kd == 2u) cval = yd;
                            else if (kd == 3u) cval = zd;
                            cap_out[(ulong)sl * (ulong)p.na_total + (ulong)ang.orig_ia] = cval;
                        }
                    }
                }

                const float g_simd = simd_sum(active ? (ang.w * ilc) : 0.0f);
                if (lane == 0u) {
                    uiid_sg[uiid_base + (ulong)c] = g_simd;
                }

                if (active) {
                    xu = xd;
                    yf_reg[lz][lx] = yd;
                    zf_reg[ly][lx] = zd;
                }
            }
            if (active) {
                xu_reg[lz][ly] = xu;
            }
        }
    }

    if (active) {
        for (uint lz = 0u; lz < lz_end; ++lz) {
            const uint uz = uz0 + lz;
            for (uint ly = 0u; ly < ly_end; ++ly) {
                const uint uy = uy0 + ly;
                il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = xu_reg[lz][ly];
            }
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = yf_reg[lz][lx];
            }
        }
        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = zf_reg[ly][lx];
            }
        }
    }
}

// Blocked 4x4x4 register-resident wavefront FVDOM sweep kernel (DF64 double-float)
kernel void fvdom_sweep_df64(
    constant FvdomParams& p [[buffer(0)]],
    device const uint4* all_tiles [[buffer(1)]],
    device const AngleDataDF64* angles [[buffer(2)]],
    device const df64* grid_m [[buffer(3)]],
    device const df64* ew_ab [[buffer(4)]],
    device const df64* extcoe [[buffer(5)]],
    device const df64* rte_src [[buffer(6)]],
    device const int* cell_spec [[buffer(7)]],
    device const int* spec_walls [[buffer(8)]],
    device const df64* wall_bval [[buffer(9)]],
    device const uint* cell_cap [[buffer(10)]],
    device const uint* cap_slot [[buffer(11)]],
    device const uchar* cap_kind [[buffer(12)]],
    device df64* il_xf [[buffer(13)]],
    device df64* il_yf [[buffer(14)]],
    device df64* il_zf [[buffer(15)]],
    device df64* uiid_sg [[buffer(16)]],
    device df64* cap_out [[buffer(17)]],
    constant uint2& diag_info [[buffer(18)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_idx = tgid.x;
    const uint sg_idx = tgid.y;
    const uint oct = tgid.z;
    if (tile_idx >= diag_info.y || oct >= 8u) return;

    const uint m_oct = p.oct_cnt[oct];
    const uint a_loc = sg_idx * 32u + tid;
    if (sg_idx * 32u >= m_oct) return;

    const uint4 tile = all_tiles[diag_info.x + tile_idx];
    const uint ux0 = tile.x * 4u;
    const uint uy0 = tile.y * 4u;
    const uint uz0 = tile.z * 4u;
    const uint lx_end = min(4u, p.ibar - ux0);
    const uint ly_end = min(4u, p.jbar - uy0);
    const uint lz_end = min(4u, p.kbar - uz0);

    const bool active = (a_loc < m_oct);
    AngleDataDF64 ang;
    if (active) {
        ang = angles[p.oct_off[oct] + a_loc];
    } else {
        const df64 z = df64(0.0f, 0.0f);
        ang.axl = z; ang.ayl = z; ang.azl = z;
        ang.rx = z; ang.ry = z; ang.rz = z;
        ang.rsa = df64(1.0f, 0.0f); ang.src_fac = z; ang.w = z; ang.orig_ia = 0u;
    }

    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint f_x_up = (sx > 0) ? 0u : 1u;
    const uint f_y_up = (sy > 0) ? 2u : 3u;
    const uint f_z_up = (sz > 0) ? 4u : 5u;

    const uint rdx_off = p.ibar;
    const uint dy_off  = 2u * p.ibar;
    const uint rdy_off = dy_off + p.jbar;
    const uint dz_off  = rdy_off + p.jbar;
    const uint rdz_off = dz_off + p.kbar;

    const uint ew_b_off = p.n_ew + 1u;
    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)p.n_cells;
    const ulong xf_base = p.xf_off[oct];
    const ulong yf_base = p.yf_off[oct];
    const ulong zf_base = p.zf_off[oct];
    const df64 one_df = df64(1.0f, 0.0f);
    const df64 two_df = df64(2.0f, 0.0f);

    df64 xu_reg[4][4];
    df64 yf_reg[4][4];
    df64 zf_reg[4][4];

    if (active) {
        for (uint lz = 0u; lz < lz_end; ++lz) {
            const uint uz = uz0 + lz;
            for (uint ly = 0u; ly < ly_end; ++ly) {
                const uint uy = uy0 + ly;
                xu_reg[lz][ly] = il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)];
            }
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                yf_reg[lz][lx] = il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)];
            }
        }
        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                zf_reg[ly][lx] = il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)];
            }
        }
    }

    for (uint lz = 0u; lz < lz_end; ++lz) {
        const uint uz = uz0 + lz;
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const df64 dz_k  = grid_m[dz_off + iz];
        const df64 rdz_k = grid_m[rdz_off + iz];
        const df64 az = df_mul(ang.azl, rdz_k);
        const df64 cz = df_mul(dz_k, ang.rz);

        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
            const df64 dy_j  = grid_m[dy_off + iy];
            const df64 rdy_j = grid_m[rdy_off + iy];
            const df64 ay = df_mul(ang.ayl, rdy_j);
            const df64 cy = df_mul(dy_j, ang.ry);
            df64 xu = active ? xu_reg[lz][ly] : df64(0.0f, 0.0f);

            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
                const uint c = ix + p.ibar * (iy + p.jbar * iz);

                const int sp = (p.has_special != 0u) ? cell_spec[c] : 0;
                df64 ilc = p.il_ambient_df;
                df64 xd = ilc;
                df64 yd = ilc;
                df64 zd = ilc;

                if (sp >= 0 && active) {
                    const df64 dx_i  = grid_m[ix];
                    const df64 rdx_i = grid_m[rdx_off + ix];
                    const df64 kap = extcoe[c];
                    const df64 src = rte_src[c];
                    df64 xul = xu;
                    df64 yul = yf_reg[lz][lx];
                    df64 zul = zf_reg[ly][lx];

                    if (sp > 0) {
                        const ulong bw = (ulong)(uint)(sp - 1) * 6ul;
                        const int iwx = spec_walls[bw + f_x_up];
                        const int iwy = spec_walls[bw + f_y_up];
                        const int iwz = spec_walls[bw + f_z_up];
                        if (iwx > 0) xul = wall_bval[iwx - 1];
                        if (iwy > 0) yul = wall_bval[iwy - 1];
                        if (iwz > 0) zul = wall_bval[iwz - 1];
                    }

                    const df64 ax = df_mul(ang.axl, rdx_i);
                    if (p.rad_diff_scheme == 1u) {
                        const df64 denom = df_add(df_add(ax, ay), df_add(az, df_mul(kap, ang.rsa)));
                        const df64 numer = df_add(df_add(df_mul(ax, xul), df_mul(ay, yul)),
                                                  df_add(df_mul(az, zul), df_mul(ang.src_fac, src)));
                        ilc = df_max0(df_div(numer, denom));
                        xd = ilc;
                        yd = ilc;
                        zd = ilc;
                    } else {
                        df64 fx = two_df;
                        df64 fy = two_df;
                        df64 fz = two_df;
                        df64 fm1x = one_df;
                        df64 fm1y = one_df;
                        df64 fm1z = one_df;
                        if (p.rad_diff_scheme == 3u && df_is_neg(df_sub(p.two_eps_df, kap))) {
                            const df64 kx = df_mul(kap, df_mul(dx_i, ang.rx));
                            if (!isfinite(kx.x) || !df_is_neg(df_sub(kx, p.f_exp_weight_max_df))) {
                                const df64 tau = df_div(kx, p.rdtau_exp_weight_df);
                                fm1x = (!isfinite(tau.x) || tau.x >= 1.0e20f)
                                     ? df64(0.0f, 0.0f)
                                     : df_div(one_df, df_sub(tau, one_df));
                                fx = df_add(one_df, fm1x);
                            } else {
                                const uint itx = min(uint(kx.x), p.n_ew);
                                fx = df_add(ew_ab[itx], df_mul(kx, ew_ab[ew_b_off + itx]));
                                fm1x = df_sub(fx, one_df);
                            }

                            const df64 ky = df_mul(kap, cy);
                            if (!isfinite(ky.x) || !df_is_neg(df_sub(ky, p.f_exp_weight_max_df))) {
                                const df64 tau = df_div(ky, p.rdtau_exp_weight_df);
                                fm1y = (!isfinite(tau.x) || tau.x >= 1.0e20f)
                                     ? df64(0.0f, 0.0f)
                                     : df_div(one_df, df_sub(tau, one_df));
                                fy = df_add(one_df, fm1y);
                            } else {
                                const uint ity = min(uint(ky.x), p.n_ew);
                                fy = df_add(ew_ab[ity], df_mul(ky, ew_ab[ew_b_off + ity]));
                                fm1y = df_sub(fy, one_df);
                            }

                            const df64 kz = df_mul(kap, cz);
                            if (!isfinite(kz.x) || !df_is_neg(df_sub(kz, p.f_exp_weight_max_df))) {
                                const df64 tau = df_div(kz, p.rdtau_exp_weight_df);
                                fm1z = (!isfinite(tau.x) || tau.x >= 1.0e20f)
                                     ? df64(0.0f, 0.0f)
                                     : df_div(one_df, df_sub(tau, one_df));
                                fz = df_add(one_df, fm1z);
                            } else {
                                const uint itz = min(uint(kz.x), p.n_ew);
                                fz = df_add(ew_ab[itz], df_mul(kz, ew_ab[ew_b_off + itz]));
                                fm1z = df_sub(fz, one_df);
                            }
                        }

                        const df64 bx = df_mul(ax, fx);
                        const df64 by = df_mul(ay, fy);
                        const df64 bz = df_mul(az, fz);
                        const df64 denom = df_add(df_add(bx, by), df_add(bz, df_mul(kap, ang.rsa)));
                        const df64 numer = df_add(df_add(df_mul(bx, xul), df_mul(by, yul)),
                                                  df_add(df_mul(bz, zul), df_mul(ang.src_fac, src)));
                        ilc = df_div(numer, denom);
                        if (sp > 0) ilc = df_max0(ilc);
                        xd = df_sub(df_mul(fx, ilc), df_mul(fm1x, xul));
                        yd = df_sub(df_mul(fy, ilc), df_mul(fm1y, yul));
                        zd = df_sub(df_mul(fz, ilc), df_mul(fm1z, zul));

                        if (df_is_neg(ilc) || df_is_neg(xd) || df_is_neg(yd) || df_is_neg(zd)) {
                            df64 ilv = df_max0(ilc);
                            xd = df_sub(df_mul(fx, ilv), df_mul(fm1x, xul));
                            yd = df_sub(df_mul(fy, ilv), df_mul(fm1y, yul));
                            zd = df_sub(df_mul(fz, ilv), df_mul(fm1z, zul));
                            bool m0 = false, m1 = false, m2 = false;
                            df64 fwx = fx, fwy = fy, fwz = fz;
                            df64 fwxd = fx, fwyd = fy, fwzd = fz;
                            for (int nit = 0; nit < 3; ++nit) {
                                bool added = false;
                                if (!m0 && df_is_neg(xd)) { m0 = true; added = true; }
                                if (!m1 && df_is_neg(yd)) { m1 = true; added = true; }
                                if (!m2 && df_is_neg(zd)) { m2 = true; added = true; }
                                if (!added) break;
                                if (m0) { xd = df64(0.0f, 0.0f); fwx = one_df; fwxd = df64(0.0f, 0.0f); }
                                if (m1) { yd = df64(0.0f, 0.0f); fwy = one_df; fwyd = df64(0.0f, 0.0f); }
                                if (m2) { zd = df64(0.0f, 0.0f); fwz = one_df; fwzd = df64(0.0f, 0.0f); }
                                const df64 asum = df_add(df_mul(ax, fwxd), df_add(df_mul(ay, fwyd), df_mul(az, fwzd)));
                                const df64 aiusum = df_add(df_mul(df_mul(ax, fwx), xul),
                                                           df_add(df_mul(df_mul(ay, fwy), yul), df_mul(df_mul(az, fwz), zul)));
                                const df64 denom_n = df_add(asum, df_mul(kap, ang.rsa));
                                ilv = df_is_neg(df_sub(p.two_eps_df, denom_n))
                                    ? df_max0(df_div(df_add(aiusum, df_mul(ang.src_fac, src)), denom_n))
                                    : df64(0.0f, 0.0f);
                                if (!m0) xd = df_sub(df_mul(fwx, ilv), df_mul(fm1x, xul));
                                if (!m1) yd = df_sub(df_mul(fwy, ilv), df_mul(fm1y, yul));
                                if (!m2) zd = df_sub(df_mul(fwz, ilv), df_mul(fm1z, zul));
                            }
                            ilc = ilv;
                        }
                    }
                }

                if (active && (p.has_interior_cap != 0u || ux == p.ibar - 1u || uy == p.jbar - 1u || uz == p.kbar - 1u)) {
                    const uint cap_meta = cell_cap[c];
                    if (cap_meta != 0u) {
                        const uint cnt = cap_meta >> 24;
                        const uint start = cap_meta & 0xFFFFFFu;
                        for (uint k = 0u; k < cnt; ++k) {
                            const uchar kd_raw = cap_kind[start + k];
                            if ((kd_raw & 4u) != 0u) {
                                const uint axis = (uint)((kd_raw >> 3) & 3u);
                                const uint want = (uint)((kd_raw >> 5) & 1u);
                                if (((oct >> axis) & 1u) != want) continue;
                            }
                            const uint sl = cap_slot[start + k];
                            const uchar kd = kd_raw & 3u;
                            df64 cval = ilc;
                            if (kd == 1u) cval = xd;
                            else if (kd == 2u) cval = yd;
                            else if (kd == 3u) cval = zd;
                            cap_out[(ulong)sl * (ulong)p.na_total + (ulong)ang.orig_ia] = cval;
                        }
                    }
                }

                df64 acc = active ? df_mul(ang.w, ilc) : df64(0.0f, 0.0f);
                for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
                    const float ox = simd_shuffle_down(acc.x, offset);
                    const float oy = simd_shuffle_down(acc.y, offset);
                    acc = df_add(acc, df64(ox, oy));
                }
                if (lane == 0u) {
                    uiid_sg[uiid_base + (ulong)c] = acc;
                }

                if (active) {
                    xu = xd;
                    yf_reg[lz][lx] = yd;
                    zf_reg[ly][lx] = zd;
                }
            }
            if (active) {
                xu_reg[lz][ly] = xu;
            }
        }
    }

    if (active) {
        for (uint lz = 0u; lz < lz_end; ++lz) {
            const uint uz = uz0 + lz;
            for (uint ly = 0u; ly < ly_end; ++ly) {
                const uint uy = uy0 + ly;
                il_xf[xf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = xu_reg[lz][ly];
            }
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                il_yf[yf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = yf_reg[lz][lx];
            }
        }
        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                il_zf[zf_base + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = zf_reg[ly][lx];
            }
        }
    }
}

// Reduce uiid_sg slices across all active octants and SIMD groups into uiid_out (FP32)
kernel void fvdom_reduce_uiid_fp32(
    constant FvdomParams& p [[buffer(0)]],
    device const float* uiid_sg [[buffer(1)]],
    device float* uiid_out [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.n_cells) return;
    float s = 0.0f;
    for (uint oct = 0u; oct < 8u; ++oct) {
        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;
        const uint ob = oct * p.n_simd_max;
        for (uint sg = 0u; sg < n_sg; ++sg) {
            s += uiid_sg[(ulong)(ob + sg) * (ulong)p.n_cells + (ulong)c];
        }
    }
    uiid_out[c] = s;
}

// Reduce uiid_sg slices across all active octants and SIMD groups into uiid_out (DF64)
kernel void fvdom_reduce_uiid_df64(
    constant FvdomParams& p [[buffer(0)]],
    device const df64* uiid_sg [[buffer(1)]],
    device df64* uiid_out [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.n_cells) return;
    df64 s = df64(0.0f, 0.0f);
    for (uint oct = 0u; oct < 8u; ++oct) {
        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;
        const uint ob = oct * p.n_simd_max;
        for (uint sg = 0u; sg < n_sg; ++sg) {
            s = df_add(s, uiid_sg[(ulong)(ob + sg) * (ulong)p.n_cells + (ulong)c]);
        }
    }
    uiid_out[c] = s;
}

// =========================================================================
// Communication-Avoiding SoS Chebyshev Polynomial PCG Preconditioner (FP32)
// Applies z = D^{-1/2} p_m(D^{-1/2} A D^{-1/2}) D^{-1/2} r via 3-term recurrence
// =========================================================================
struct PolyChebParams {
    uint n;
    uint _pad;
    float c0;
    float c1;
};

kernel void fds_poly_cheb_scale(
    constant PolyChebParams& p [[buffer(0)]],
    device const float* dsqrt [[buffer(1)]],
    device const float* r_in  [[buffer(2)]],
    device float* t0          [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    t0[i] = dsqrt[i] * r_in[i];
}

kernel void fds_poly_cheb_step1(
    constant PolyChebParams& p [[buffer(0)]],
    device const int* rp       [[buffer(1)]],
    device const int* ci       [[buffer(2)]],
    device const float* val    [[buffer(3)]],
    device const float* dsqrt  [[buffer(4)]],
    device const float* t0     [[buffer(5)]],
    device float* t1           [[buffer(6)]],
    device float* z_acc        [[buffer(7)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    const int s = rp[i];
    const int e = rp[i + 1];
    float ax = 0.0f;
    for (int k = s; k < e; ++k) {
        const int j = ci[k];
        ax += val[k] * (dsqrt[j] * t0[j]);
    }
    const float v0 = t0[i];
    const float v1 = v0 - dsqrt[i] * ax;
    t1[i] = v1;
    z_acc[i] = p.c0 * v0 + p.c1 * v1;
}

kernel void fds_poly_cheb_stepk(
    constant PolyChebParams& p [[buffer(0)]],
    device const int* rp       [[buffer(1)]],
    device const int* ci       [[buffer(2)]],
    device const float* val    [[buffer(3)]],
    device const float* dsqrt  [[buffer(4)]],
    device const float* t_prev [[buffer(5)]],
    device const float* t_curr [[buffer(6)]],
    device float* t_next       [[buffer(7)]],
    device float* z_acc        [[buffer(8)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    const int s = rp[i];
    const int e = rp[i + 1];
    float ax = 0.0f;
    for (int k = s; k < e; ++k) {
        const int j = ci[k];
        ax += val[k] * (dsqrt[j] * t_curr[j]);
    }
    const float x_tc = t_curr[i] - dsqrt[i] * ax;
    const float tn = 2.0f * x_tc - t_prev[i];
    t_next[i] = tn;
    z_acc[i] += p.c0 * tn;
}

kernel void fds_poly_cheb_finish(
    constant PolyChebParams& p [[buffer(0)]],
    device const float* dsqrt  [[buffer(1)]],
    device float* z_acc        [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    z_acc[i] *= dsqrt[i];
}
