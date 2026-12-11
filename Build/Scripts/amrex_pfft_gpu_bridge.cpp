/*
 * Build/Scripts/amrex_pfft_gpu_bridge.cpp
 *
 * Portable CPU + GPU (CUDA / HIP / SYCL) Cached-Thomas Specialization Template
 * for AMReX Distributed FFT (amrex::FFT::PoissonHybrid<amrex::MultiFab>).
 *
 * When AMReX is built with AMReX_GPU_BACKEND=CUDA|HIP|SYCL (see build_amrex_fft.sh),
 * AMReX natively dispatches the distributed 2D FFT to cuFFT / rocFFT / oneMKL-FFT.
 * This specialization keeps the 1D stretched-Z tridiagonal Thomas solve 100%
 * device-resident via amrex::ParallelFor (zero PCIe/XLink host bounce), while
 * preserving the L1-tiled OpenMP SIMD CPU path when AMREX_USE_GPU is undefined.
 *
 * Compile-ready reference bridge for Linux/Windows GPU builds with -DWITH_AMREX_PFFT.
 */

#ifdef WITH_AMREX_PFFT

#include <AMReX.H>
#include <AMReX_FFT_Poisson.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>

#include <algorithm>
#include <cstddef>
#include <vector>

struct FdsGpuBoxFactors {
    int nxy = 0;
    amrex::Gpu::DeviceVector<double> inv_piv; /* [nz * nxy], unit-stride in (i,j) */
    amrex::Gpu::DeviceVector<double> c_prime; /* [nz * nxy], unit-stride in (i,j) */
};

struct FdsGpuHybridPlan {
    int nz = 0;
    amrex::Gpu::DeviceVector<double> tri_a;
    std::vector<FdsGpuBoxFactors> box_factors;
};

struct FdsGpuCachedThomasOp {
    FdsGpuHybridPlan const* plan = nullptr;
};

namespace amrex::FFT {

template <>
template <>
void PoissonHybrid<MultiFab>::solve_z<MultiFab, FdsGpuCachedThomasOp, FdsGpuCachedThomasOp>(
    MultiFab& spmf, FdsGpuCachedThomasOp const& op, FdsGpuCachedThomasOp const&)
{
    FdsGpuHybridPlan const& plan = *op.plan;
    const double sc = (m_r2x) ? m_r2x->scalingFactor() : m_r2c->scalingFactor();
    const double* AMREX_RESTRICT ak_ptr = plan.tri_a.dataPtr();
    const int nz_loc = plan.nz;

    int bidx = 0;
    for (MFIter mfi(spmf); mfi.isValid(); ++mfi, ++bidx) {
        double* AMREX_RESTRICT p = spmf[mfi].dataPtr();
        auto const& bf = plan.box_factors[bidx];
        const int nxy = bf.nxy;
        const double* AMREX_RESTRICT inv_piv = bf.inv_piv.dataPtr();
        const double* AMREX_RESTRICT c_prime = bf.c_prime.dataPtr();

#ifdef AMREX_USE_GPU
        /* Coalesced 1-thread-per-(i,j)-pencil Thomas solve directly in GPU VRAM
         * (CUDA / HIP / SYCL — zero host round-trip!) */
        amrex::ParallelFor(nxy, [=] AMREX_GPU_DEVICE (int idx) noexcept {
            double prev = (p[idx] * sc) * inv_piv[idx];
            p[idx] = prev;
            for (int k = 1; k < nz_loc; ++k) {
                const std::size_t off = static_cast<std::size_t>(k) * nxy + idx;
                prev = (p[off] * sc - ak_ptr[k] * prev) * inv_piv[off];
                p[off] = prev;
            }
            for (int k = nz_loc - 2; k >= 0; --k) {
                const std::size_t off = static_cast<std::size_t>(k) * nxy + idx;
                prev = p[off] - c_prime[off] * prev;
                p[off] = prev;
            }
        });
#else
        constexpr int TILE = 64;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nxy >= 256)
#endif
        for (int base = 0; base < nxy; base += TILE) {
            const int end = std::min(base + TILE, nxy);
            for (int idx = base; idx < end; ++idx) {
                p[idx] = (p[idx] * sc) * inv_piv[idx];
            }
            for (int k = 1; k < nz_loc; ++k) {
                const double ak = ak_ptr[k];
                double* AMREX_RESTRICT       pk   = p + static_cast<std::size_t>(k) * nxy;
                const double* AMREX_RESTRICT pkm1 = p + static_cast<std::size_t>(k - 1) * nxy;
                const double* AMREX_RESTRICT ipk  = inv_piv + static_cast<std::size_t>(k) * nxy;
                for (int idx = base; idx < end; ++idx) {
                    pk[idx] = (pk[idx] * sc - ak * pkm1[idx]) * ipk[idx];
                }
            }
            for (int k = nz_loc - 2; k >= 0; --k) {
                double* AMREX_RESTRICT       pk   = p + static_cast<std::size_t>(k) * nxy;
                const double* AMREX_RESTRICT pkp1 = p + static_cast<std::size_t>(k + 1) * nxy;
                const double* AMREX_RESTRICT cpk  = c_prime + static_cast<std::size_t>(k) * nxy;
                for (int idx = base; idx < end; ++idx) {
                    pk[idx] -= cpk[idx] * pkp1[idx];
                }
            }
        }
#endif
    }
#ifdef AMREX_USE_GPU
    amrex::Gpu::streamSynchronize();
#endif
}

} // namespace amrex::FFT

#endif /* WITH_AMREX_PFFT */
