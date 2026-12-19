// AMReX Distributed FFT (PFFT) C/Fortran Bridge for FDS
//
// Provides:
//   - Persistent per-group AMReX Geometry / BoxArray / DistributionMapping / MultiFab
//     aligned directly with FDS PROCESS(NM) (zero extra inter-rank copy).
//   - Uniform 3D path via amrex::FFT::Poisson<amrex::MultiFab>.
//   - 1-axis stretched path via amrex::FFT::PoissonHybrid<amrex::MultiFab>:
//       (a) Default: Cached-Thomas L1-tiled SIMD solve_z specialization
//           (pre-factorized inv_piv / c_prime, zero divisions, zero per-solve
//           allocations, unit-stride SIMD over (i,j), fused normalization).
//       (b) Optional A/B toggle (env FDS_PFFT_VANILLA_HYBRID=1): vanilla
//           amrex::FFT::PoissonHybrid<amrex::MultiFab>::solve(soln, rhs, dz).

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FFT_Poisson.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParmParse.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

struct FdsCachedBoxFactors {
    int nxy = 0;
    std::vector<double> inv_piv;  // [nz * nxy], unit-stride in i
    std::vector<double> c_prime;  // [nz * nxy], unit-stride in i
};

struct FdsCachedHybridPlan {
    int nz = 0;
    std::vector<double> tri_a;
    std::vector<FdsCachedBoxFactors> box_factors;
};

struct FdsCachedThomasOp {
    FdsCachedHybridPlan const* plan = nullptr;
};

namespace amrex::FFT {

template <>
template <>
void PoissonHybrid<MultiFab>::solve_z<MultiFab, FdsCachedThomasOp, FdsCachedThomasOp>(
    MultiFab& spmf, FdsCachedThomasOp const& op, FdsCachedThomasOp const&)
{
    constexpr int TILE = 64;
    FdsCachedHybridPlan const& plan = *op.plan;
    const double sc = (m_r2x) ? m_r2x->scalingFactor() : m_r2c->scalingFactor();
    const double* __restrict__ ak_ptr = plan.tri_a.data();
    const int nz_loc = plan.nz;

    int bidx = 0;
    for (MFIter mfi(spmf); mfi.isValid(); ++mfi, ++bidx) {
        double* __restrict__ p = spmf[mfi].dataPtr();
        auto const& bf = plan.box_factors[bidx];
        const int nxy = bf.nxy;
        const double* __restrict__ inv_piv = bf.inv_piv.data();
        const double* __restrict__ c_prime = bf.c_prime.data();

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nxy >= 256)
#endif
        for (int base = 0; base < nxy; base += TILE) {
            const int end = std::min(base + TILE, nxy);
            #pragma omp simd
            for (int idx = base; idx < end; ++idx) {
                p[idx] = (p[idx] * sc) * inv_piv[idx];
            }
            for (int k = 1; k < nz_loc; ++k) {
                const double ak = ak_ptr[k];
                double* __restrict__       pk   = p + static_cast<size_t>(k) * nxy;
                const double* __restrict__ pkm1 = p + static_cast<size_t>(k - 1) * nxy;
                const double* __restrict__ ipk  = inv_piv + static_cast<size_t>(k) * nxy;
                #pragma omp simd
                for (int idx = base; idx < end; ++idx) {
                    pk[idx] = (pk[idx] * sc - ak * pkm1[idx]) * ipk[idx];
                }
            }
            for (int k = nz_loc - 2; k >= 0; --k) {
                double* __restrict__       pk   = p + static_cast<size_t>(k) * nxy;
                const double* __restrict__ pkp1 = p + static_cast<size_t>(k + 1) * nxy;
                const double* __restrict__ cpk  = c_prime + static_cast<size_t>(k) * nxy;
                #pragma omp simd
                for (int idx = base; idx < end; ++idx) {
                    pk[idx] -= cpk[idx] * pkp1[idx];
                }
            }
        }
    }
}

template <>
template <>
void PoissonHybrid<MultiFab>::solve_z<
    FabArray<BaseFab<GpuComplex<double>>>, FdsCachedThomasOp, FdsCachedThomasOp>(
    FabArray<BaseFab<GpuComplex<double>>>& spmf,
    FdsCachedThomasOp const& op, FdsCachedThomasOp const&)
{
    constexpr int TILE = 64;
    FdsCachedHybridPlan const& plan = *op.plan;
    const double sc = (m_r2x) ? m_r2x->scalingFactor() : m_r2c->scalingFactor();
    const double* __restrict__ ak_ptr = plan.tri_a.data();
    const int nz_loc = plan.nz;

    int bidx = 0;
    for (MFIter mfi(spmf); mfi.isValid(); ++mfi, ++bidx) {
        auto* __restrict__ p = spmf[mfi].dataPtr();
        auto const& bf = plan.box_factors[bidx];
        const int nxy = bf.nxy;
        const double* __restrict__ inv_piv = bf.inv_piv.data();
        const double* __restrict__ c_prime = bf.c_prime.data();

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nxy >= 256)
#endif
        for (int base = 0; base < nxy; base += TILE) {
            const int end = std::min(base + TILE, nxy);
            for (int idx = base; idx < end; ++idx) {
                const double f0 = sc * inv_piv[idx];
                p[idx] = GpuComplex<double>(p[idx].real() * f0, p[idx].imag() * f0);
            }
            for (int k = 1; k < nz_loc; ++k) {
                const double ak = ak_ptr[k];
                auto* __restrict__         pk   = p + static_cast<size_t>(k) * nxy;
                const auto* __restrict__   pkm1 = p + static_cast<size_t>(k - 1) * nxy;
                const double* __restrict__ ipk  = inv_piv + static_cast<size_t>(k) * nxy;
                for (int idx = base; idx < end; ++idx) {
                    const double ip = ipk[idx];
                    const double re = (pk[idx].real() * sc - ak * pkm1[idx].real()) * ip;
                    const double im = (pk[idx].imag() * sc - ak * pkm1[idx].imag()) * ip;
                    pk[idx] = GpuComplex<double>(re, im);
                }
            }
            for (int k = nz_loc - 2; k >= 0; --k) {
                auto* __restrict__         pk   = p + static_cast<size_t>(k) * nxy;
                const auto* __restrict__   pkp1 = p + static_cast<size_t>(k + 1) * nxy;
                const double* __restrict__ cpk  = c_prime + static_cast<size_t>(k) * nxy;
                for (int idx = base; idx < end; ++idx) {
                    const double cp = cpk[idx];
                    pk[idx] = GpuComplex<double>(
                        pk[idx].real() - cp * pkp1[idx].real(),
                        pk[idx].imag() - cp * pkp1[idx].imag());
                }
            }
        }
    }
}

} // namespace amrex::FFT

namespace {

constexpr int BC_PERIODIC  = 0;
constexpr int BC_DIRICHLET = 1;
constexpr int BC_NEUMANN   = 2;

amrex::FFT::Boundary to_amrex_bc(int code) {
    if (code == BC_PERIODIC)  return amrex::FFT::Boundary::periodic;
    if (code == BC_DIRICHLET) return amrex::FFT::Boundary::odd;
    return amrex::FFT::Boundary::even;
}

void build_cached_hybrid_plan(
    FdsCachedHybridPlan& plan,
    amrex::Geometry const& geom,
    amrex::Array<std::pair<amrex::FFT::Boundary, amrex::FFT::Boundary>, 3> const& bc,
    std::pair<amrex::BoxArray, amrex::DistributionMapping> const& sp_layout,
    const double* dz)
{
    const auto dom = geom.Domain();
    const int nx = dom.length(0);
    const int ny = dom.length(1);
    const int nz = dom.length(2);
    plan.nz = nz;

    plan.tri_a.resize(nz);
    std::vector<double> tri_c(nz);
    for (int k = 0; k < nz; ++k) {
        plan.tri_a[k] = (k > 0) ? (2.0 / (dz[k] * (dz[k] + dz[k - 1])))
                                : (1.0 / (dz[0] * dz[0]));
        tri_c[k] = (k < nz - 1) ? (2.0 / (dz[k] * (dz[k] + dz[k + 1])))
                                : (1.0 / (dz[nz - 1] * dz[nz - 1]));
    }

    double facx = M_PI / static_cast<double>(nx);
    double facy = M_PI / static_cast<double>(ny);
    if (bc[0].first == amrex::FFT::Boundary::periodic) facx *= 2.0;
    if (bc[1].first == amrex::FFT::Boundary::periodic) facy *= 2.0;

    const double dxfac = (nx > 1) ? (2.0 / (geom.CellSize(0) * geom.CellSize(0))) : 0.0;
    const double dyfac = (ny > 1) ? (2.0 / (geom.CellSize(1) * geom.CellSize(1))) : 0.0;

    double offset[2] = {0.0, 0.0};
    for (int idim = 0; idim < 2; ++idim) {
        if (dom.length(idim) > 1) {
            if (bc[idim].first == amrex::FFT::Boundary::odd &&
                bc[idim].second == amrex::FFT::Boundary::odd) {
                offset[idim] = 1.0;
            } else if ((bc[idim].first == amrex::FFT::Boundary::odd &&
                        bc[idim].second == amrex::FFT::Boundary::even) ||
                       (bc[idim].first == amrex::FFT::Boundary::even &&
                        bc[idim].second == amrex::FFT::Boundary::odd)) {
                offset[idim] = 0.5;
            }
        }
    }

    const bool zlo_neumann = (bc[2].first  == amrex::FFT::Boundary::even);
    const bool zhi_neumann = (bc[2].second == amrex::FFT::Boundary::even);
    const bool is_singular = (offset[0] == 0.0) && (offset[1] == 0.0) &&
                             zlo_neumann && zhi_neumann;

    // Iterate boxes in the EXACT MFIter order used by PoissonHybrid::m_spmf_{r,c}
    amrex::MultiFab dummy_mf(sp_layout.first, sp_layout.second, 1, 0,
                             amrex::MFInfo().SetAlloc(false));
    plan.box_factors.clear();
    for (amrex::MFIter mfi(dummy_mf); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.validbox();
        const auto lo = amrex::lbound(bx);
        const auto hi = amrex::ubound(bx);
        const int nxi = hi.x - lo.x + 1;
        const int nyj = hi.y - lo.y + 1;
        const int nxy = nxi * nyj;

        FdsCachedBoxFactors bf;
        bf.nxy = nxy;
        bf.inv_piv.resize(static_cast<size_t>(nz) * nxy);
        bf.c_prime.resize(static_cast<size_t>(nz) * nxy);

        for (int j = lo.y; j <= hi.y; ++j) {
            const double b_ang = facy * (static_cast<double>(j) + offset[1]);
            const double ky2 = dyfac * (std::cos(b_ang) - 1.0);
            for (int i = lo.x; i <= hi.x; ++i) {
                const double a_ang = facx * (static_cast<double>(i) + offset[0]);
                const double k2 = dxfac * (std::cos(a_ang) - 1.0) + ky2;
                const int idx = (j - lo.y) * nxi + (i - lo.x);

                const double b0 = zlo_neumann ? (k2 - tri_c[0])
                                              : (k2 - tri_c[0] - 2.0 * plan.tri_a[0]);
                const double invp0 = 1.0 / b0;
                bf.inv_piv[idx] = invp0;
                bf.c_prime[idx] = tri_c[0] * invp0;

                for (int k = 1; k < nz; ++k) {
                    double bk;
                    if (k < nz - 1) {
                        bk = k2 - plan.tri_a[k] - tri_c[k];
                    } else if (zhi_neumann) {
                        bk = k2 - plan.tri_a[k];
                        if (i == 0 && j == 0 && is_singular) {
                            bk *= 2.0;
                        }
                    } else {
                        bk = k2 - plan.tri_a[k] - 2.0 * tri_c[k];
                    }
                    const double cp_prev = bf.c_prime[static_cast<size_t>(k - 1) * nxy + idx];
                    const double invpk = 1.0 / (bk - plan.tri_a[k] * cp_prev);
                    bf.inv_piv[static_cast<size_t>(k) * nxy + idx] = invpk;
                    bf.c_prime[static_cast<size_t>(k) * nxy + idx] =
                        (k < nz - 1) ? (tri_c[k] * invpk) : 0.0;
                }
            }
        }
        plan.box_factors.push_back(std::move(bf));
    }
}

struct PfftGroupState {
    MPI_Comm group_comm = MPI_COMM_NULL;
    amrex::Geometry geom;
    amrex::BoxArray ba;
    amrex::DistributionMapping dm;
    amrex::MultiFab rhs_mf;
    amrex::MultiFab soln_mf;

    int mode = 0; // 0 = uniform Poisson, 1 = cached SIMD hybrid, 2 = vanilla PoissonHybrid
    std::unique_ptr<amrex::FFT::Poisson<amrex::MultiFab>> uniform_solver;
    std::unique_ptr<amrex::FFT::PoissonHybrid<amrex::MultiFab>> hybrid_solver;
    FdsCachedHybridPlan cached_plan;
    amrex::Vector<double> dz_amrex;

    std::vector<int> box_to_local_fab;
};

bool g_amrex_initialized = false;
std::vector<std::unique_ptr<PfftGroupState>> g_groups;

} // namespace

extern "C" {

void fds_pfft_init_runtime(int f_comm) {
    if (g_amrex_initialized) return;
    MPI_Comm comm = MPI_Comm_f2c(static_cast<MPI_Fint>(f_comm));
    int argc = 0;
    char** argv = nullptr;
    amrex::Initialize(argc, argv, false, comm, []() {
        amrex::ParmParse pp("amrex");
        pp.add("signal_handling", 0);
        pp.add("handle_sigsegv", 0);
        pp.add("handle_sigabrt", 0);
        pp.add("handle_sigfpe", 0);
        pp.add("throw_exception", 0);
        pp.add("verbose", 0);
        pp.add("fpe_trap_invalid", 0);
        pp.add("fpe_trap_zero", 0);
        pp.add("fpe_trap_overflow", 0);
    });
    g_amrex_initialized = true;
}

void fds_pfft_finalize_runtime() {
    g_groups.clear();
    if (g_amrex_initialized) {
        amrex::Finalize();
        g_amrex_initialized = false;
    }
}

int fds_pfft_create_group(
    int f_group_comm,
    const int n_cells_g[3],
    const double phys_lo[3],
    const double phys_hi[3],
    const int bc_lo[3],
    const int bc_hi[3],
    int n_boxes,
    const int* box_lo,
    const int* box_hi,
    const int* box_rank,
    int is_stretched,
    const double* dz_global)
{
    if (!g_amrex_initialized) return -1;

    MPI_Comm gcomm = MPI_Comm_f2c(static_cast<MPI_Fint>(f_group_comm));
    amrex::ParallelContext::push(gcomm);

    auto grp = std::make_unique<PfftGroupState>();
    grp->group_comm = gcomm;

    amrex::Box domain(amrex::IntVect(0, 0, 0),
                      amrex::IntVect(n_cells_g[0] - 1, n_cells_g[1] - 1, n_cells_g[2] - 1));
    amrex::RealBox real_box(phys_lo, phys_hi);
    amrex::Array<int, 3> is_per{
        (bc_lo[0] == BC_PERIODIC && bc_hi[0] == BC_PERIODIC) ? 1 : 0,
        (bc_lo[1] == BC_PERIODIC && bc_hi[1] == BC_PERIODIC) ? 1 : 0,
        (bc_lo[2] == BC_PERIODIC && bc_hi[2] == BC_PERIODIC) ? 1 : 0
    };
    grp->geom.define(domain, real_box, amrex::CoordSys::cartesian, is_per);

    amrex::BoxList bl;
    amrex::Vector<int> pmap(n_boxes);
    for (int b = 0; b < n_boxes; ++b) {
        amrex::IntVect lo(box_lo[3 * b + 0], box_lo[3 * b + 1], box_lo[3 * b + 2]);
        amrex::IntVect hi(box_hi[3 * b + 0], box_hi[3 * b + 1], box_hi[3 * b + 2]);
        bl.push_back(amrex::Box(lo, hi));
        pmap[b] = amrex::ParallelContext::local_to_global_rank(box_rank[b]);
    }
    grp->ba.define(bl);
    grp->dm.define(std::move(pmap));

    grp->rhs_mf.define(grp->ba, grp->dm, 1, 0);
    grp->soln_mf.define(grp->ba, grp->dm, 1, 1);

    grp->box_to_local_fab.assign(n_boxes, -1);
    for (amrex::MFIter mfi(grp->rhs_mf); mfi.isValid(); ++mfi) {
        grp->box_to_local_fab[mfi.index()] = mfi.LocalIndex();
    }

    amrex::Array<std::pair<amrex::FFT::Boundary, amrex::FFT::Boundary>, 3> amrex_bc{
        std::make_pair(to_amrex_bc(bc_lo[0]), to_amrex_bc(bc_hi[0])),
        std::make_pair(to_amrex_bc(bc_lo[1]), to_amrex_bc(bc_hi[1])),
        std::make_pair(to_amrex_bc(bc_lo[2]), to_amrex_bc(bc_hi[2]))
    };

    const char* env_vanilla = std::getenv("FDS_PFFT_VANILLA_HYBRID");
    const bool use_vanilla_hybrid = (env_vanilla != nullptr && std::atoi(env_vanilla) != 0);

    if (is_stretched == 0) {
        grp->mode = 0;
        grp->uniform_solver = std::make_unique<amrex::FFT::Poisson<amrex::MultiFab>>(grp->geom, amrex_bc);
    } else {
        grp->hybrid_solver = std::make_unique<amrex::FFT::PoissonHybrid<amrex::MultiFab>>(grp->geom, amrex_bc);
        if (use_vanilla_hybrid) {
            grp->mode = 2;
            grp->dz_amrex.resize(n_cells_g[2]);
            for (int k = 0; k < n_cells_g[2]; ++k) grp->dz_amrex[k] = dz_global[k];
        } else {
            grp->mode = 1;
            build_cached_hybrid_plan(
                grp->cached_plan, grp->geom, amrex_bc,
                grp->hybrid_solver->getSpectralDataLayout(), dz_global);
        }
    }

    amrex::ParallelContext::pop();

    int handle = static_cast<int>(g_groups.size());
    g_groups.push_back(std::move(grp));
    return handle;
}

void fds_pfft_solve_group(
    int group_id,
    int n_local,
    const int* local_box_ids,
    const int* local_dims,       // [3 * n_local]: (nx, ny, nz) per local box
    const double* rhs_packed,    // concatenated (1:nx, 1:ny, 1:nz) per local box
    double* soln_packed)         // concatenated (0:nx+1, 0:ny+1, 0:nz+1) per local box
{
    if (group_id < 0 || group_id >= static_cast<int>(g_groups.size())) return;
    PfftGroupState& grp = *g_groups[group_id];

    amrex::ParallelContext::push(grp.group_comm);

    size_t rhs_off = 0;
    for (int m = 0; m < n_local; ++m) {
        const int bid = local_box_ids[m];
        const int lidx = grp.box_to_local_fab[bid];
        const int nx = local_dims[3 * m + 0];
        const int ny = local_dims[3 * m + 1];
        const int nz = local_dims[3 * m + 2];
        const size_t npts = static_cast<size_t>(nx) * ny * nz;
        if (lidx >= 0) {
            double* dst = grp.rhs_mf.fabPtr(bid)->dataPtr();
            std::memcpy(dst, rhs_packed + rhs_off, npts * sizeof(double));
        }
        rhs_off += npts;
    }

    if (grp.mode == 0) {
        grp.uniform_solver->solve(grp.soln_mf, grp.rhs_mf);
    } else if (grp.mode == 1) {
        FdsCachedThomasOp op{&grp.cached_plan};
        grp.hybrid_solver->solve(grp.soln_mf, grp.rhs_mf, op, op);
    } else {
        grp.hybrid_solver->solve(grp.soln_mf, grp.rhs_mf, grp.dz_amrex);
    }

    size_t sol_off = 0;
    for (int m = 0; m < n_local; ++m) {
        const int bid = local_box_ids[m];
        const int lidx = grp.box_to_local_fab[bid];
        const int nx = local_dims[3 * m + 0];
        const int ny = local_dims[3 * m + 1];
        const int nz = local_dims[3 * m + 2];
        const size_t npts_g = static_cast<size_t>(nx + 2) * (ny + 2) * (nz + 2);
        if (lidx >= 0) {
            const double* src = grp.soln_mf.fabPtr(bid)->dataPtr();
            std::memcpy(soln_packed + sol_off, src, npts_g * sizeof(double));
        }
        sol_off += npts_g;
    }

    amrex::ParallelContext::pop();
}

int fds_pfft_get_group_mode(int group_id) {
    if (group_id < 0 || group_id >= static_cast<int>(g_groups.size())) return -1;
    return g_groups[group_id]->mode;
}

} // extern "C"
