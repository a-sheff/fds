#!/bin/bash
# HYPRE v3.0.0 CMake configure & build script for FDS
# Supports:
#   - OpenMP threading (HYPRE_USE_OPENMP=ON|OFF; default ON when OpenMP runtime matches FDS)
#   - Native CPU tuning (-mcpu=native on macOS ARM64, optional HYPRE_NATIVE=1 on Linux)
#   - GPU backends via HYPRE_GPU_BACKEND=NONE|CUDA|HIP|SYCL (with Umpire + GPU-aware MPI)
#   - Custom install prefix via HYPRE_INSTALL_PREFIX (keeps stock cache intact when overridden)

set -e

export HYPRE_INSTALL_PREFIX="${HYPRE_INSTALL_PREFIX:-$FIREMODELS/libs/hypre/$HYPRE_VERSION}"
HYPRE_GPU_BACKEND="${HYPRE_GPU_BACKEND:-NONE}"
HYPRE_USE_OPENMP="${HYPRE_USE_OPENMP:-ON}"
HYPRE_MAKE_JOBS="${HYPRE_MAKE_JOBS:-4}"

ARCH_FLAGS=""
if [[ "$FDS_BUILD_TARGET" == *"osx"* ]]; then
   if [ "$(uname -m)" == "arm64" ]; then
      ARCH_FLAGS="-mcpu=native"
   fi
   # Preserve FPE trapping behavior if compiled with Apple Clang; GNU gcc honors -ftrapping-math by default
   C_FLAGS="-O3 ${ARCH_FLAGS} -ftrapping-math"
elif [[ "$FDS_BUILD_TARGET" == *"intel"* ]]; then
   C_FLAGS="-O3 -march=core-avx2 -fno-unsafe-math-optimizations -fp-model=precise"
else
   if [ "${HYPRE_NATIVE:-0}" = "1" ]; then
      ARCH_FLAGS="-march=native"
   fi
   C_FLAGS="-O3 ${ARCH_FLAGS}"
fi

cmake_args=(
  -DCMAKE_INSTALL_PREFIX="$HYPRE_INSTALL_PREFIX"
  -DCMAKE_C_COMPILER="$COMP_CC"
  -DCMAKE_CXX_COMPILER="$COMP_CXX"
  -DCMAKE_C_FLAGS="$C_FLAGS"
  -DCMAKE_CXX_FLAGS="$C_FLAGS"
  -DCMAKE_INSTALL_LIBDIR="lib"
)

if [ "$HYPRE_USE_OPENMP" = "ON" ] || [ "$HYPRE_USE_OPENMP" = "1" ]; then
   cmake_args+=(-DHYPRE_ENABLE_OPENMP=ON)
fi

case "$HYPRE_GPU_BACKEND" in
   CUDA|cuda)
      cmake_args+=(
        -DHYPRE_ENABLE_CUDA=ON
        -DHYPRE_BUILD_UMPIRE=ON
        -DHYPRE_ENABLE_GPU_AWARE_MPI=ON
      )
      ;;
   HIP|hip)
      cmake_args+=(
        -DHYPRE_ENABLE_HIP=ON
        -DHYPRE_BUILD_UMPIRE=ON
        -DHYPRE_ENABLE_GPU_AWARE_MPI=ON
      )
      ;;
   SYCL|sycl)
      cmake_args+=(-DHYPRE_ENABLE_SYCL=ON)
      ;;
esac

# Add OSX deployment target if building for macOS
if [[ "$FDS_BUILD_TARGET" == *"osx"* ]]; then
   if [ "$(uname -m)" == "x86_64" ]; then
      cmake_args+=(-DCMAKE_OSX_DEPLOYMENT_TARGET="10.6")
   else
      cmake_args+=(-DCMAKE_OSX_DEPLOYMENT_TARGET="13.0")
   fi
fi

# Run cmake with the arguments
cmake ../src "${cmake_args[@]}"

make -j"$HYPRE_MAKE_JOBS" install
