#!/bin/bash
# Build/Scripts/build_amrex_fft.sh
#
# Cross-Platform AMReX Distributed FFT (PFFT) Build Script for FDS
# Supports CPU (OpenMP + libfftw3_omp), NVIDIA CUDA (cuFFT), AMD ROCm/HIP (rocFFT),
# and Intel SYCL (oneMKL-FFT).
#
# Usage:
#   AMREX_SRC=/path/to/amrex AMREX_PREFIX=/path/to/install \
#   AMREX_GPU=NONE|CUDA|HIP|SYCL build_amrex_fft.sh

set -euo pipefail

AMREX_SRC="${AMREX_SRC:-../../../amrex}"
AMREX_BUILD="${AMREX_BUILD:-../../../libs/amrex_fft_build}"
AMREX_PREFIX="${AMREX_PREFIX:-../../../libs/amrex_fft}"
AMREX_GPU="${AMREX_GPU:-NONE}"
JOBS="${AMREX_MAKE_JOBS:-4}"

if [ ! -d "$AMREX_SRC" ]; then
   echo "Error: AMReX source directory not found at $AMREX_SRC" >&2
   exit 1
fi

CMAKE_ARGS=(
   -S "$AMREX_SRC"
   -B "$AMREX_BUILD"
   -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_INSTALL_PREFIX="$AMREX_PREFIX"
   -DAMReX_SPACEDIM=3
   -DAMReX_MPI=ON
   -DAMReX_FFT=ON
   -DAMReX_TINY_PROFILE=OFF
   -DAMReX_FORTRAN=OFF
)

case "$AMREX_GPU" in
   NONE|none|CPU|cpu)
      CMAKE_ARGS+=(
         -DAMReX_GPU_BACKEND=NONE
         -DAMReX_OMP=ON
         -DAMReX_FFTW_OMP_SUFFIX=omp
      )
      if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
         CMAKE_ARGS+=(-DCMAKE_CXX_FLAGS="-O3 -mcpu=native")
      fi
      ;;
   CUDA|cuda)
      CMAKE_ARGS+=(
         -DAMReX_GPU_BACKEND=CUDA
         -DAMReX_CUDA_ARCH="${AMREX_CUDA_ARCH:-Auto}"
         -DAMReX_OMP=OFF
      )
      ;;
   HIP|hip|ROCM|rocm)
      CMAKE_ARGS+=(
         -DAMReX_GPU_BACKEND=HIP
         -DAMReX_AMD_ARCH="${AMREX_AMD_ARCH:-gfx942}"
         -DAMReX_OMP=OFF
      )
      ;;
   SYCL|sycl)
      CMAKE_ARGS+=(
         -DAMReX_GPU_BACKEND=SYCL
         -DAMReX_OMP=OFF
      )
      ;;
   *)
      echo "Unsupported AMREX_GPU=$AMREX_GPU (expected NONE|CUDA|HIP|SYCL)" >&2
      exit 1
      ;;
esac

cmake "${CMAKE_ARGS[@]}"
cmake --build "$AMREX_BUILD" -j"$JOBS"
cmake --install "$AMREX_BUILD"
echo "Installed AMReX FFT ($AMREX_GPU) to $AMREX_PREFIX"
