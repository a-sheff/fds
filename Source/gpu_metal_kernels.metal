#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

#include <metal_stdlib>
using namespace metal;

// Double-float (df64) representation: (hi, lo) ~ 48 bits mantissa precision
typedef float2 df64;

inline df64 quick_two_sum(float a, float b)
{
    float s = a + b;
    float e = b - (s - a);
    return df64(s, e);
}

inline df64 two_sum(float a, float b)
{
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return df64(s, e);
}

inline df64 two_prod(float a, float b)
{
    float p = a * b;
    float e = fma(a, b, -p);
    return df64(p, e);
}

inline df64 df_add(df64 a, df64 b)
{
    df64 s = two_sum(a.x, b.x);
    df64 t = two_sum(a.y, b.y);
    s.y += t.x;
    s = quick_two_sum(s.x, s.y);
    s.y += t.y;
    return quick_two_sum(s.x, s.y);
}

inline df64 df_sub(df64 a, df64 b)
{
    return df_add(a, df64(-b.x, -b.y));
}

inline df64 df_mul(df64 a, df64 b)
{
    df64 p = two_prod(a.x, b.x);
    p.y += fma(a.x, b.y, a.y * b.x);
    return quick_two_sum(p.x, p.y);
}

inline df64 df_div(df64 a, df64 b)
{
    float q1 = a.x / b.x;
    df64 r = df_sub(a, df_mul(b, df64(q1, 0.0f)));
    float q2 = r.x / b.x;
    r = df_sub(r, df_mul(b, df64(q2, 0.0f)));
    float q3 = r.x / b.x;
    df64 res = two_sum(q1, q2);
    return df_add(res, df64(q3, 0.0f));
}

inline df64 df_max0(df64 a)
{
    return (a.x < 0.0f || (a.x == 0.0f && a.y < 0.0f)) ? df64(0.0f, 0.0f) : a;
}

inline bool df_lt0(df64 a)
{
    return (a.x < 0.0f) || (a.x == 0.0f && a.y < 0.0f);
}

struct FvdomParams
{
    uint ibar;
    uint jbar;
    uint kbar;
    uint na;
    uint n_ext_wall;
    uint n_wall_tot;
    uint rad_diff_scheme;
    uint n_ew;
    uint n_simd_max;
    uint has_internal_walls;
    uint tile_diag;
    uint ntx;
    uint nty;
    uint ntz;
    float il_ghost_hi;
    float il_ghost_lo;
    float f_exp_weight_max;
    float rdtau_exp_weight;
    float two_eps;
    uint n_uiid_sg;
    uint oct_off[8];
    uint oct_cnt[8];
    ulong xf_off[8];
    ulong yf_off[8];
    ulong zf_off[8];
};

struct AngleDataFP32
{
    float adlx;
    float adly;
    float adlz;
    float rdlx;
    float rdly;
    float rdlz;
    float rsa;
    float src_fac;
    float w;
    uint orig_a;
    uint pad0;
    uint pad1;
};

struct AngleDataDF64
{
    df64 adlx;
    df64 adly;
    df64 adlz;
    df64 rdlx;
    df64 rdly;
    df64 rdlz;
    df64 rsa;
    df64 src_fac;
    df64 w;
    uint orig_a;
    uint pad0;
};

// Initialize upwind exterior faces (IL_XF, IL_YF, IL_ZF) for all 8 octants (FP32)
kernel void fvdom_init_faces_fp32(
    constant FvdomParams& p [[buffer(0)]],
    device const int* cell_wall [[buffer(1)]],
    device const float* wall_emit [[buffer(2)]],
    device float* il_xf [[buffer(3)]],
    device float* il_yf [[buffer(4)]],
    device float* il_zf [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint a_loc = gid.x;
    const uint idx = gid.y;
    const uint oct = gid.z;
    if (oct >= 8u) return;
    const uint m_oct = p.oct_cnt[oct];
    if (a_loc >= m_oct) return;

    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint f_x_up = (sx > 0) ? 0u : 1u;
    const uint f_y_up = (sy > 0) ? 2u : 3u;
    const uint f_z_up = (sz > 0) ? 4u : 5u;

    const uint jk = p.jbar * p.kbar;
    const uint ik = p.ibar * p.kbar;
    const uint ij = p.ibar * p.jbar;

    if (idx < jk) {
        const uint uy = idx % p.jbar;
        const uint uz = idx / p.jbar;
        const uint ix = (sx > 0) ? 0u : (p.ibar - 1u);
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const uint c = ix + p.ibar * (iy + p.jbar * iz);
        const int iw = cell_wall[6ul * (ulong)c + f_x_up];
        float val = p.il_ghost_hi;
        if (iw != 0) {
            const uint u_iw = uint(abs(iw));
            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];
        }
        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;
    }

    if (idx < ik) {
        const uint ux = idx % p.ibar;
        const uint uz = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iy = (sy > 0) ? 0u : (p.jbar - 1u);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const uint c = ix + p.ibar * (iy + p.jbar * iz);
        const int iw = cell_wall[6ul * (ulong)c + f_y_up];
        float val = p.il_ghost_hi;
        if (iw != 0) {
            const uint u_iw = uint(abs(iw));
            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];
        }
        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;
    }

    if (idx < ij) {
        const uint ux = idx % p.ibar;
        const uint uy = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const uint iz = (sz > 0) ? 0u : (p.kbar - 1u);
        const uint c = ix + p.ibar * (iy + p.jbar * iz);
        const int iw = cell_wall[6ul * (ulong)c + f_z_up];
        float val = p.il_ghost_hi;
        if (iw != 0) {
            const uint u_iw = uint(abs(iw));
            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];
        }
        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;
    }
}

// Initialize upwind exterior faces for all 8 octants (DF64)
kernel void fvdom_init_faces_df64(
    constant FvdomParams& p [[buffer(0)]],
    device const int* cell_wall [[buffer(1)]],
    device const df64* wall_emit [[buffer(2)]],
    device df64* il_xf [[buffer(3)]],
    device df64* il_yf [[buffer(4)]],
    device df64* il_zf [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint a_loc = gid.x;
    const uint idx = gid.y;
    const uint oct = gid.z;
    if (oct >= 8u) return;
    const uint m_oct = p.oct_cnt[oct];
    if (a_loc >= m_oct) return;

    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint f_x_up = (sx > 0) ? 0u : 1u;
    const uint f_y_up = (sy > 0) ? 2u : 3u;
    const uint f_z_up = (sz > 0) ? 4u : 5u;

    const uint jk = p.jbar * p.kbar;
    const uint ik = p.ibar * p.kbar;
    const uint ij = p.ibar * p.jbar;
    const df64 il_ghost = df64(p.il_ghost_hi, p.il_ghost_lo);

    if (idx < jk) {
        const uint uy = idx % p.jbar;
        const uint uz = idx / p.jbar;
        const uint ix = (sx > 0) ? 0u : (p.ibar - 1u);
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const uint c = ix + p.ibar * (iy + p.jbar * iz);
        const int iw = cell_wall[6ul * (ulong)c + f_x_up];
        df64 val = il_ghost;
        if (iw != 0) {
            const uint u_iw = uint(abs(iw));
            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];
        }
        il_xf[p.xf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(uy + p.jbar * uz)] = val;
    }

    if (idx < ik) {
        const uint ux = idx % p.ibar;
        const uint uz = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iy = (sy > 0) ? 0u : (p.jbar - 1u);
        const uint iz = (sz > 0) ? uz : (p.kbar - 1u - uz);
        const uint c = ix + p.ibar * (iy + p.jbar * iz);
        const int iw = cell_wall[6ul * (ulong)c + f_y_up];
        df64 val = il_ghost;
        if (iw != 0) {
            const uint u_iw = uint(abs(iw));
            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];
        }
        il_yf[p.yf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uz)] = val;
    }

    if (idx < ij) {
        const uint ux = idx % p.ibar;
        const uint uy = idx / p.ibar;
        const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
        const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
        const uint iz = (sz > 0) ? 0u : (p.kbar - 1u);
        const uint c = ix + p.ibar * (iy + p.jbar * iz);
        const int iw = cell_wall[6ul * (ulong)c + f_z_up];
        df64 val = il_ghost;
        if (iw != 0) {
            const uint u_iw = uint(abs(iw));
            if (u_iw <= p.n_ext_wall) val = wall_emit[u_iw - 1u];
        }
        il_zf[p.zf_off[oct] + (ulong)a_loc + (ulong)m_oct * (ulong)(ux + p.ibar * uy)] = val;
    }
}

// Blocked 4x4x4 tile wavefront FVDOM sweep kernel (FP32)
// Grid: (n_tiles_diag, n_simd_max, 8), Threadgroup: (32, 1, 1)
kernel void fvdom_sweep_fp32(
    constant FvdomParams& p [[buffer(0)]],
    device const uint4* all_tiles [[buffer(1)]],
    device const AngleDataFP32* angles [[buffer(2)]],
    device const float* extcoe [[buffer(3)]],
    device const float* rte_source [[buffer(4)]],
    device const float* grid_m [[buffer(5)]],       // DX, RDX, DY, RDY, DZ, RDZ
    device const uchar* cell_solid [[buffer(6)]],
    device const int* cell_wall [[buffer(7)]],
    device const float* wall_emit [[buffer(8)]],
    device const float* ew_ab [[buffer(9)]],        // EXP_WEIGHT_A(0:n_ew), EXP_WEIGHT_B(0:n_ew)
    device float* il_xf [[buffer(10)]],
    device float* il_yf [[buffer(11)]],
    device float* il_zf [[buffer(12)]],
    device float* uiid_sg [[buffer(13)]],           // (n_uiid_sg, ibar*jbar*kbar)
    device float* wall_il_cap [[buffer(14)]],       // (na, n_wall_tot)
    constant uint2& diag_info [[buffer(15)]],       // (offset, count)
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
        ang.adlx = 0.0f; ang.adly = 0.0f; ang.adlz = 0.0f;
        ang.rdlx = 0.0f; ang.rdly = 0.0f; ang.rdlz = 0.0f;
        ang.rsa = 1.0f; ang.src_fac = 0.0f; ang.w = 0.0f; ang.orig_a = 0u;
    }

    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint f_x_up = (sx > 0) ? 0u : 1u;
    const uint f_x_dn = (sx > 0) ? 1u : 0u;
    const uint f_y_up = (sy > 0) ? 2u : 3u;
    const uint f_y_dn = (sy > 0) ? 3u : 2u;
    const uint f_z_up = (sz > 0) ? 4u : 5u;
    const uint f_z_dn = (sz > 0) ? 5u : 4u;

    const uint rdx_off = p.ibar;
    const uint dy_off  = 2u * p.ibar;
    const uint rdy_off = dy_off + p.jbar;
    const uint dz_off  = rdy_off + p.jbar;
    const uint rdz_off = dz_off + p.kbar;

    const uint ew_b_off = p.n_ew + 1u;
    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)(p.ibar * p.jbar * p.kbar);

    float yf_reg[4][4];
    float zf_reg[4][4];
    float xu_reg[4][4];

    if (active) {
        const ulong xf_base = p.xf_off[oct];
        const ulong yf_base = p.yf_off[oct];
        const ulong zf_base = p.zf_off[oct];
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
        const float ayz_z = ang.adlz * rdz_k;
        const float cz_k  = dz_k * ang.rdlz;

        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
            const float dy_j  = grid_m[dy_off + iy];
            const float rdy_j = grid_m[rdy_off + iy];
            const float ayz_y = ang.adly * rdy_j;
            const float cy_j  = dy_j * ang.rdly;
            float xu = active ? xu_reg[lz][ly] : 0.0f;

            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
                const uint c = ix + p.ibar * (iy + p.jbar * iz);

                const bool is_solid = (cell_solid[c] != 0u);
                float ilc = p.il_ghost_hi;
                float xd = ilc;
                float yd = ilc;
                float zd = ilc;

                float yu = active ? yf_reg[lz][lx] : 0.0f;
                float zu = active ? zf_reg[ly][lx] : 0.0f;

                if (!is_solid && active) {
                    const float dx_i  = grid_m[ix];
                    const float rdx_i = grid_m[rdx_off + ix];
                    const float kap = extcoe[c];
                    const float src = rte_source[c];

                    if (p.has_internal_walls != 0u) {
                        const int iwx = cell_wall[6ul * (ulong)c + f_x_up];
                        const int iwy = cell_wall[6ul * (ulong)c + f_y_up];
                        const int iwz = cell_wall[6ul * (ulong)c + f_z_up];
                        if (iwx != 0 && uint(abs(iwx)) > p.n_ext_wall) xu = wall_emit[uint(abs(iwx)) - 1u];
                        if (iwy != 0 && uint(abs(iwy)) > p.n_ext_wall) yu = wall_emit[uint(abs(iwy)) - 1u];
                        if (iwz != 0 && uint(abs(iwz)) > p.n_ext_wall) zu = wall_emit[uint(abs(iwz)) - 1u];
                    }

                    const float ax_i = ang.adlx * rdx_i;
                    if (p.rad_diff_scheme == 1u) {
                        const float rap = 1.0f / (ax_i + ayz_y + ayz_z + kap * ang.rsa);
                        ilc = max(0.0f, rap * (ayz_y * yu + ayz_z * zu + ang.src_fac * src + ax_i * xu));
                        xd = ilc; yd = ilc; zd = ilc;
                    } else {
                        float fx = 2.0f;
                        float fy = 2.0f;
                        float fz = 2.0f;
                        float fm1x = 1.0f;
                        float fm1y = 1.0f;
                        float fm1z = 1.0f;
                        if (p.rad_diff_scheme == 3u && kap > p.two_eps) {
                            const float kx = kap * (dx_i * ang.rdlx);
                            if (!isfinite(kx) || kx >= p.f_exp_weight_max) {
                                const float tau = kx / p.rdtau_exp_weight;
                                fm1x = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));
                                fx = 1.0f + fm1x;
                            } else {
                                const uint itx = min(uint(kx), p.n_ew);
                                fx = ew_ab[itx] + kx * ew_ab[ew_b_off + itx];
                                fm1x = fx - 1.0f;
                            }

                            const float ky = kap * cy_j;
                            if (!isfinite(ky) || ky >= p.f_exp_weight_max) {
                                const float tau = ky / p.rdtau_exp_weight;
                                fm1y = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));
                                fy = 1.0f + fm1y;
                            } else {
                                const uint ity = min(uint(ky), p.n_ew);
                                fy = ew_ab[ity] + ky * ew_ab[ew_b_off + ity];
                                fm1y = fy - 1.0f;
                            }

                            const float kz = kap * cz_k;
                            if (!isfinite(kz) || kz >= p.f_exp_weight_max) {
                                const float tau = kz / p.rdtau_exp_weight;
                                fm1z = (!isfinite(tau) || tau >= 1.0e20f) ? 0.0f : (1.0f / (tau - 1.0f));
                                fz = 1.0f + fm1z;
                            } else {
                                const uint itz = min(uint(kz), p.n_ew);
                                fz = ew_ab[itz] + kz * ew_ab[ew_b_off + itz];
                                fm1z = fz - 1.0f;
                            }
                        }

                        const float bx = ax_i * fx;
                        const float by = ayz_y * fy;
                        const float bz = ayz_z * fz;
                        const float rap = 1.0f / (bx + by + bz + kap * ang.rsa);
                        ilc = rap * (by * yu + bz * zu + ang.src_fac * src + bx * xu);
                        xd = fx * ilc - fm1x * xu;
                        yd = fy * ilc - fm1y * yu;
                        zd = fz * ilc - fm1z * zu;

                        if (min(min(ilc, xd), min(yd, zd)) < 0.0f) {
                            float ilv = max(0.0f, ilc);
                            xd = fx * ilv - fm1x * xu;
                            yd = fy * ilv - fm1y * yu;
                            zd = fz * ilv - fm1z * zu;
                            bool mask_x = false, mask_y = false, mask_z = false;
                            float fxd = fx, fyd = fy, fzd = fz;
                            const float vc = dx_i * dy_j * dz_k;
                            const float ax = dy_j * dz_k * ang.adlx;
                            const float ay = dx_i * dz_k * ang.adly;
                            const float az = dx_i * dy_j * ang.adlz;
                            for (int iter = 0; iter < 3; ++iter) {
                                bool new_neg = false;
                                if (!mask_x && xd < 0.0f) { mask_x = true; new_neg = true; }
                                if (!mask_y && yd < 0.0f) { mask_y = true; new_neg = true; }
                                if (!mask_z && zd < 0.0f) { mask_z = true; new_neg = true; }
                                if (!new_neg) break;
                                if (mask_x) { xd = 0.0f; fx = 1.0f; fxd = 0.0f; }
                                if (mask_y) { yd = 0.0f; fy = 1.0f; fyd = 0.0f; }
                                if (mask_z) { zd = 0.0f; fz = 1.0f; fzd = 0.0f; }
                                const float a_sum = ax * fxd + ay * fyd + az * fzd;
                                const float aiu_sum = ax * fx * xu + ay * fy * yu + az * fz * zu;
                                const float denom_n = a_sum + kap * vc * ang.rsa;
                                ilv = (denom_n > p.two_eps)
                                    ? max(0.0f, (aiu_sum + vc * ang.src_fac * src) / denom_n)
                                    : 0.0f;
                                if (!mask_x) xd = fx * ilv - fm1x * xu;
                                if (!mask_y) yd = fy * ilv - fm1y * yu;
                                if (!mask_z) zd = fz * ilv - fm1z * zu;
                            }
                            ilc = ilv;
                        }
                    }

                    // Capture downwind wall intensities (solid face or open-boundary cell intensity)
                    if (p.has_internal_walls != 0u || ux == p.ibar - 1u) {
                        const int iwx_dn = cell_wall[6ul * (ulong)c + f_x_dn];
                        if (iwx_dn != 0) {
                            const uint u_iw = uint(abs(iwx_dn));
                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =
                                (iwx_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : xd;
                        }
                    }
                    if (p.has_internal_walls != 0u || uy == p.jbar - 1u) {
                        const int iwy_dn = cell_wall[6ul * (ulong)c + f_y_dn];
                        if (iwy_dn != 0) {
                            const uint u_iw = uint(abs(iwy_dn));
                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =
                                (iwy_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : yd;
                        }
                    }
                    if (p.has_internal_walls != 0u || uz == p.kbar - 1u) {
                        const int iwz_dn = cell_wall[6ul * (ulong)c + f_z_dn];
                        if (iwz_dn != 0) {
                            const uint u_iw = uint(abs(iwz_dn));
                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =
                                (iwz_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : zd;
                        }
                    }
                }

                const float contrib = active ? (ang.w * ilc) : 0.0f;
                const float g_simd = simd_sum(contrib);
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
        const ulong xf_base = p.xf_off[oct];
        const ulong yf_base = p.yf_off[oct];
        const ulong zf_base = p.zf_off[oct];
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

// Blocked 4x4x4 tile wavefront FVDOM sweep kernel (DF64 double-float)
kernel void fvdom_sweep_df64(
    constant FvdomParams& p [[buffer(0)]],
    device const uint4* all_tiles [[buffer(1)]],
    device const AngleDataDF64* angles [[buffer(2)]],
    device const df64* extcoe [[buffer(3)]],
    device const df64* rte_source [[buffer(4)]],
    device const df64* grid_m [[buffer(5)]],
    device const uchar* cell_solid [[buffer(6)]],
    device const int* cell_wall [[buffer(7)]],
    device const df64* wall_emit [[buffer(8)]],
    device const df64* ew_ab [[buffer(9)]],
    device df64* il_xf [[buffer(10)]],
    device df64* il_yf [[buffer(11)]],
    device df64* il_zf [[buffer(12)]],
    device df64* uiid_sg [[buffer(13)]],
    device df64* wall_il_cap [[buffer(14)]],
    constant uint2& diag_info [[buffer(15)]],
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
        ang.adlx = z; ang.adly = z; ang.adlz = z;
        ang.rdlx = z; ang.rdly = z; ang.rdlz = z;
        ang.rsa = df64(1.0f, 0.0f); ang.src_fac = z; ang.w = z; ang.orig_a = 0u;
    }

    const int sx = (oct & 1u) ? -1 : 1;
    const int sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const uint f_x_up = (sx > 0) ? 0u : 1u;
    const uint f_x_dn = (sx > 0) ? 1u : 0u;
    const uint f_y_up = (sy > 0) ? 2u : 3u;
    const uint f_y_dn = (sy > 0) ? 3u : 2u;
    const uint f_z_up = (sz > 0) ? 4u : 5u;
    const uint f_z_dn = (sz > 0) ? 5u : 4u;

    const uint rdx_off = p.ibar;
    const uint dy_off  = 2u * p.ibar;
    const uint rdy_off = dy_off + p.jbar;
    const uint dz_off  = rdy_off + p.jbar;
    const uint rdz_off = dz_off + p.kbar;

    const uint ew_b_off = p.n_ew + 1u;
    const ulong uiid_base = (ulong)(oct * p.n_simd_max + sg_idx) * (ulong)(p.ibar * p.jbar * p.kbar);
    const df64 il_ghost = df64(p.il_ghost_hi, p.il_ghost_lo);
    const df64 one_df = df64(1.0f, 0.0f);
    const df64 two_df = df64(2.0f, 0.0f);

    df64 yf_reg[4][4];
    df64 zf_reg[4][4];
    df64 xu_reg[4][4];

    if (active) {
        const ulong xf_base = p.xf_off[oct];
        const ulong yf_base = p.yf_off[oct];
        const ulong zf_base = p.zf_off[oct];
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
        const df64 ayz_z = df_mul(ang.adlz, rdz_k);
        const df64 cz_k  = df_mul(dz_k, ang.rdlz);

        for (uint ly = 0u; ly < ly_end; ++ly) {
            const uint uy = uy0 + ly;
            const uint iy = (sy > 0) ? uy : (p.jbar - 1u - uy);
            const df64 dy_j  = grid_m[dy_off + iy];
            const df64 rdy_j = grid_m[rdy_off + iy];
            const df64 ayz_y = df_mul(ang.adly, rdy_j);
            const df64 cy_j  = df_mul(dy_j, ang.rdly);
            df64 xu = active ? xu_reg[lz][ly] : df64(0.0f, 0.0f);

            for (uint lx = 0u; lx < lx_end; ++lx) {
                const uint ux = ux0 + lx;
                const uint ix = (sx > 0) ? ux : (p.ibar - 1u - ux);
                const uint c = ix + p.ibar * (iy + p.jbar * iz);

                const bool is_solid = (cell_solid[c] != 0u);
                df64 ilc = il_ghost;
                df64 xd = ilc;
                df64 yd = ilc;
                df64 zd = ilc;

                df64 yu = active ? yf_reg[lz][lx] : df64(0.0f, 0.0f);
                df64 zu = active ? zf_reg[ly][lx] : df64(0.0f, 0.0f);

                if (!is_solid && active) {
                    const df64 dx_i  = grid_m[ix];
                    const df64 rdx_i = grid_m[rdx_off + ix];
                    const df64 kap = extcoe[c];
                    const df64 src = rte_source[c];

                    if (p.has_internal_walls != 0u) {
                        const int iwx = cell_wall[6ul * (ulong)c + f_x_up];
                        const int iwy = cell_wall[6ul * (ulong)c + f_y_up];
                        const int iwz = cell_wall[6ul * (ulong)c + f_z_up];
                        if (iwx != 0 && uint(abs(iwx)) > p.n_ext_wall) xu = wall_emit[uint(abs(iwx)) - 1u];
                        if (iwy != 0 && uint(abs(iwy)) > p.n_ext_wall) yu = wall_emit[uint(abs(iwy)) - 1u];
                        if (iwz != 0 && uint(abs(iwz)) > p.n_ext_wall) zu = wall_emit[uint(abs(iwz)) - 1u];
                    }

                    const df64 ax_i = df_mul(ang.adlx, rdx_i);
                    if (p.rad_diff_scheme == 1u) {
                        const df64 denom = df_add(df_add(ax_i, ayz_y), df_add(ayz_z, df_mul(kap, ang.rsa)));
                        const df64 num = df_add(df_add(df_mul(ayz_y, yu), df_mul(ayz_z, zu)),
                                                df_add(df_mul(ang.src_fac, src), df_mul(ax_i, xu)));
                        ilc = df_max0(df_div(num, denom));
                        xd = ilc; yd = ilc; zd = ilc;
                    } else {
                        df64 fx = two_df;
                        df64 fy = two_df;
                        df64 fz = two_df;
                        df64 fm1x = one_df;
                        df64 fm1y = one_df;
                        df64 fm1z = one_df;
                        if (p.rad_diff_scheme == 3u && kap.x > p.two_eps) {
                            const df64 cx_i = df_mul(dx_i, ang.rdlx);
                            const df64 kx = df_mul(kap, cx_i);
                            if (!isfinite(kx.x) || kx.x >= p.f_exp_weight_max) {
                                const df64 tau = df_div(kx, df64(p.rdtau_exp_weight, 0.0f));
                                fm1x = (!isfinite(tau.x) || tau.x >= 1.0e20f)
                                     ? df64(0.0f, 0.0f)
                                     : df_div(one_df, df_sub(tau, one_df));
                                fx = df_add(one_df, fm1x);
                            } else {
                                const uint itx = min(uint(kx.x), p.n_ew);
                                fx = df_add(ew_ab[itx], df_mul(kx, ew_ab[ew_b_off + itx]));
                                fm1x = df_sub(fx, one_df);
                            }

                            const df64 ky = df_mul(kap, cy_j);
                            if (!isfinite(ky.x) || ky.x >= p.f_exp_weight_max) {
                                const df64 tau = df_div(ky, df64(p.rdtau_exp_weight, 0.0f));
                                fm1y = (!isfinite(tau.x) || tau.x >= 1.0e20f)
                                     ? df64(0.0f, 0.0f)
                                     : df_div(one_df, df_sub(tau, one_df));
                                fy = df_add(one_df, fm1y);
                            } else {
                                const uint ity = min(uint(ky.x), p.n_ew);
                                fy = df_add(ew_ab[ity], df_mul(ky, ew_ab[ew_b_off + ity]));
                                fm1y = df_sub(fy, one_df);
                            }

                            const df64 kz = df_mul(kap, cz_k);
                            if (!isfinite(kz.x) || kz.x >= p.f_exp_weight_max) {
                                const df64 tau = df_div(kz, df64(p.rdtau_exp_weight, 0.0f));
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

                        const df64 bx = df_mul(ax_i, fx);
                        const df64 by = df_mul(ayz_y, fy);
                        const df64 bz = df_mul(ayz_z, fz);
                        const df64 denom = df_add(df_add(bx, by), df_add(bz, df_mul(kap, ang.rsa)));
                        const df64 num = df_add(df_add(df_mul(by, yu), df_mul(bz, zu)),
                                                df_add(df_mul(ang.src_fac, src), df_mul(bx, xu)));
                        ilc = df_div(num, denom);
                        xd = df_sub(df_mul(fx, ilc), df_mul(fm1x, xu));
                        yd = df_sub(df_mul(fy, ilc), df_mul(fm1y, yu));
                        zd = df_sub(df_mul(fz, ilc), df_mul(fm1z, zu));

                        if (df_lt0(ilc) || df_lt0(xd) || df_lt0(yd) || df_lt0(zd)) {
                            df64 ilv = df_max0(ilc);
                            xd = df_sub(df_mul(fx, ilv), df_mul(fm1x, xu));
                            yd = df_sub(df_mul(fy, ilv), df_mul(fm1y, yu));
                            zd = df_sub(df_mul(fz, ilv), df_mul(fm1z, zu));
                            bool mask_x = false, mask_y = false, mask_z = false;
                            df64 fxd = fx, fyd = fy, fzd = fz;
                            const df64 vc = df_mul(df_mul(dx_i, dy_j), dz_k);
                            const df64 ax = df_mul(df_mul(dy_j, dz_k), ang.adlx);
                            const df64 ay = df_mul(df_mul(dx_i, dz_k), ang.adly);
                            const df64 az = df_mul(df_mul(dx_i, dy_j), ang.adlz);
                            for (int iter = 0; iter < 3; ++iter) {
                                bool new_neg = false;
                                if (!mask_x && df_lt0(xd)) { mask_x = true; new_neg = true; }
                                if (!mask_y && df_lt0(yd)) { mask_y = true; new_neg = true; }
                                if (!mask_z && df_lt0(zd)) { mask_z = true; new_neg = true; }
                                if (!new_neg) break;
                                if (mask_x) { xd = df64(0.0f, 0.0f); fx = one_df; fxd = df64(0.0f, 0.0f); }
                                if (mask_y) { yd = df64(0.0f, 0.0f); fy = one_df; fyd = df64(0.0f, 0.0f); }
                                if (mask_z) { zd = df64(0.0f, 0.0f); fz = one_df; fzd = df64(0.0f, 0.0f); }
                                const df64 a_sum = df_add(df_add(df_mul(ax, fxd), df_mul(ay, fyd)), df_mul(az, fzd));
                                const df64 aiu_sum = df_add(df_add(df_mul(df_mul(ax, fx), xu), df_mul(df_mul(ay, fy), yu)),
                                                            df_mul(df_mul(az, fz), zu));
                                const df64 denom_n = df_add(a_sum, df_mul(df_mul(kap, vc), ang.rsa));
                                const df64 num_n = df_add(aiu_sum, df_mul(df_mul(vc, ang.src_fac), src));
                                ilv = (denom_n.x > p.two_eps) ? df_max0(df_div(num_n, denom_n)) : df64(0.0f, 0.0f);
                                if (!mask_x) xd = df_sub(df_mul(fx, ilv), df_mul(fm1x, xu));
                                if (!mask_y) yd = df_sub(df_mul(fy, ilv), df_mul(fm1y, yu));
                                if (!mask_z) zd = df_sub(df_mul(fz, ilv), df_mul(fm1z, zu));
                            }
                            ilc = ilv;
                        }
                    }

                    if (p.has_internal_walls != 0u || ux == p.ibar - 1u) {
                        const int iwx_dn = cell_wall[6ul * (ulong)c + f_x_dn];
                        if (iwx_dn != 0) {
                            const uint u_iw = uint(abs(iwx_dn));
                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =
                                (iwx_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : xd;
                        }
                    }
                    if (p.has_internal_walls != 0u || uy == p.jbar - 1u) {
                        const int iwy_dn = cell_wall[6ul * (ulong)c + f_y_dn];
                        if (iwy_dn != 0) {
                            const uint u_iw = uint(abs(iwy_dn));
                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =
                                (iwy_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : yd;
                        }
                    }
                    if (p.has_internal_walls != 0u || uz == p.kbar - 1u) {
                        const int iwz_dn = cell_wall[6ul * (ulong)c + f_z_dn];
                        if (iwz_dn != 0) {
                            const uint u_iw = uint(abs(iwz_dn));
                            wall_il_cap[(ulong)ang.orig_a + (ulong)p.na * (ulong)(u_iw - 1u)] =
                                (iwz_dn < 0 || p.rad_diff_scheme == 1u) ? ilc : zd;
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
        const ulong xf_base = p.xf_off[oct];
        const ulong yf_base = p.yf_off[oct];
        const ulong zf_base = p.zf_off[oct];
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

// Reduce uiid_sg slices across all octants and SIMD groups into uiid_out (FP32)
kernel void fvdom_reduce_uiid_fp32(
    constant FvdomParams& p [[buffer(0)]],
    device const float* uiid_sg [[buffer(1)]],
    device float* uiid_out [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    const uint ncells = p.ibar * p.jbar * p.kbar;
    if (c >= ncells) return;
    float sum = 0.0f;
    for (uint oct = 0u; oct < 8u; ++oct) {
        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;
        const uint oct_base = oct * p.n_simd_max;
        for (uint sg = 0u; sg < n_sg; ++sg) {
            sum += uiid_sg[(ulong)(oct_base + sg) * (ulong)ncells + (ulong)c];
        }
    }
    uiid_out[c] = sum;
}

// Reduce uiid_sg slices across all octants and SIMD groups into uiid_out (DF64)
kernel void fvdom_reduce_uiid_df64(
    constant FvdomParams& p [[buffer(0)]],
    device const df64* uiid_sg [[buffer(1)]],
    device df64* uiid_out [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    const uint ncells = p.ibar * p.jbar * p.kbar;
    if (c >= ncells) return;
    df64 sum = df64(0.0f, 0.0f);
    for (uint oct = 0u; oct < 8u; ++oct) {
        const uint n_sg = (p.oct_cnt[oct] + 31u) / 32u;
        const uint oct_base = oct * p.n_simd_max;
        for (uint sg = 0u; sg < n_sg; ++sg) {
            sum = df_add(sum, uiid_sg[(ulong)(oct_base + sg) * (ulong)ncells + (ulong)c]);
        }
    }
    uiid_out[c] = sum;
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
