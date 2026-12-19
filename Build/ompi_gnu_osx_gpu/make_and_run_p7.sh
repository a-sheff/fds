#!/usr/bin/env bash
set -euo pipefail

unset OPAL_PREFIX
export PATH="/opt/homebrew/bin:$PATH"
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 18)"
export OMP_NUM_THREADS="${P7_OMP_THREADS:-${NCPU}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_PY="${REPO_ROOT}/.venv/bin/python"

cd "${SCRIPT_DIR}"

echo "[P7] Compiling Apple Metal compute library (Source/metal_rad_wall.mm)..."
clang++ -std=c++17 -O3 -Wall -Wextra -fobjc-arc -mmacosx-version-min=26.0 \
  -c "${REPO_ROOT}/Source/metal_rad_wall.mm" -o metal_rad_wall.o

echo "[P7] Compiling FDS precision, constants, and ISO_C_BINDING GPU bridge (Source/gpu_bridge.f90)..."
mpifort -O3 -std=f2018 -fopenmp -frecursive -ffpe-summary=none -fall-intrinsics \
  -c "${REPO_ROOT}/Source/prec.f90" -o prec.o
mpifort -O3 -std=f2018 -fopenmp -frecursive -ffpe-summary=none -fall-intrinsics \
  -c "${REPO_ROOT}/Source/cons.f90" -o cons.o
mpifort -O3 -std=f2018 -fopenmp -frecursive -ffpe-summary=none -fall-intrinsics -Wall -Wextra \
  -c "${REPO_ROOT}/Source/gpu_bridge.f90" -o gpu_bridge.o

echo "[P7] Compiling and linking hardware verification benchmark (bench_gpu_kernels.f90)..."
mpifort -O3 -std=f2018 -fopenmp -frecursive -ffpe-summary=none -fall-intrinsics -Wall -Wextra \
  -c "${SCRIPT_DIR}/bench_gpu_kernels.f90" -o bench_gpu_kernels.o

mpifort -O3 -std=f2018 -fopenmp -o bench_gpu_kernels \
  prec.o cons.o gpu_bridge.o metal_rad_wall.o bench_gpu_kernels.o \
  -Wl,-framework,Metal -Wl,-framework,Foundation -lc++

echo "[P7] Running live Apple M5 Pro Metal GPU vs ${OMP_NUM_THREADS}-thread OpenMP CPU benchmark..."
./bench_gpu_kernels

echo "[P7] Generating speedup & parity plot..."
"${VENV_PY}" "${SCRIPT_DIR}/plot_p7_benchmarks.py"
