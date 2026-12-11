#!/bin/bash
# Build/Scripts/run_fds_linux_hpc.sh
#
# High-Performance Linux HPC Launcher for FDS (OpenMPI 5 + UCX + NUMA/hwloc + THP):
#   - Configures OpenMPI 5 + UCX with intra-node zero-copy CMA / XPMEM and optional
#     GPUDirect RDMA (CUDA/ROCm).
#   - Binds MPI ranks per NUMA domain (--map-by ppr:R:numa:pe=T --bind-to core) so
#     NUMA first-touch allocations in init.f90 stay 100% socket/CCD-local.
#   - Enables 1 MiB GNU Fortran unformatted I/O buffering (and Intel FORT_BUFFERED).
#
# Usage:
#   run_fds_linux_hpc.sh -np <ranks> [-t <omp_threads>] [--ranks-per-numa <r>] \
#                        [--transport ucx|sm] [--xpmem] [--gpu cuda|rocm] \
#                        <fds_exe> <case.fds>

set -euo pipefail

NP=4
OMP_THREADS="${OMP_NUM_THREADS:-2}"
RANKS_PER_NUMA=""
TRANSPORT="ucx"
USE_XPMEM=0
GPU_MODE="none"
MPIRUN_BIN="${FDS_MPIRUN:-mpirun}"

while [ $# -gt 0 ]; do
   case "$1" in
      -np|-n)            NP="$2"; shift 2 ;;
      -t|--threads)      OMP_THREADS="$2"; shift 2 ;;
      --ranks-per-numa)  RANKS_PER_NUMA="$2"; shift 2 ;;
      --transport)       TRANSPORT="$2"; shift 2 ;;
      --xpmem)           USE_XPMEM=1; shift ;;
      --gpu)             GPU_MODE="$2"; shift 2 ;;
      -h|--help)
         echo "Usage: $0 -np <ranks> [-t <threads>] [--ranks-per-numa <r>] [--transport ucx|sm] [--xpmem] [--gpu cuda|rocm] <fds_exe> <case.fds>"
         exit 0 ;;
      --) shift; break ;;
      -*) echo "Unknown option: $1" >&2; exit 1 ;;
      *)  break ;;
   esac
done

if [ $# -lt 2 ]; then
   echo "Error: specify <fds_exe> <case.fds>" >&2
   exit 1
fi

export OMP_NUM_THREADS="$OMP_THREADS"
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_STACKSIZE="${OMP_STACKSIZE:-128M}"
export GFORTRAN_UNFORMATTED_BUFFER_SIZE="${GFORTRAN_UNFORMATTED_BUFFER_SIZE:-1048576}"
export FORT_BUFFERED=true

MPI_ARGS=()
if [ "$TRANSPORT" = "ucx" ]; then
   TLS="rc,ud,sm,self"
   if [ "$USE_XPMEM" = "1" ] && [ -e /dev/xpmem ]; then
      TLS="${TLS},xpmem"
   else
      TLS="${TLS},cma"
   fi
   case "$GPU_MODE" in
      cuda|CUDA) TLS="${TLS},cuda_copy,cuda_ipc,gdr_copy" ;;
      rocm|hip|HIP) TLS="${TLS},rocm_copy,rocm_ipc,rocm_gdr" ;;
   esac
   export UCX_TLS="${UCX_TLS:-$TLS}"
   export UCX_RNDV_THRESH="${UCX_RNDV_THRESH:-65536}"
   MPI_ARGS+=(--mca pml ucx)
else
   SINGLE_COPY="cma"
   if [ "$USE_XPMEM" = "1" ] && [ -e /dev/xpmem ]; then
      SINGLE_COPY="xpmem"
   fi
   MPI_ARGS+=(
      --mca pml ob1
      --mca btl self,sm
      --mca btl_sm_single_copy_mechanism "$SINGLE_COPY"
      --mca btl_sm_eager_limit 65536
   )
fi

if [ -n "$RANKS_PER_NUMA" ]; then
   MPI_ARGS+=(--map-by "ppr:${RANKS_PER_NUMA}:numa:pe=${OMP_THREADS}" --bind-to core)
else
   MPI_ARGS+=(--map-by "slot:PE=${OMP_THREADS}" --bind-to core)
fi

exec "$MPIRUN_BIN" -np "$NP" "${MPI_ARGS[@]}" "$@"
