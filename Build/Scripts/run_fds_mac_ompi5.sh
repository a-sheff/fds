#!/bin/bash
# Build/Scripts/run_fds_mac_ompi5.sh
#
# Tuned macOS Apple Silicon OpenMPI 5 launcher for FDS:
#   - Unsets legacy /Applications/FDS/FDS6 OpenMPI environment variables (OPAL_PREFIX)
#     and pins Homebrew /opt/homebrew/bin/mpirun (avoids 5.0.10/5.0.11 ABI/PMIx mismatch).
#   - Tunes OpenMPI 5 shared-memory BTL (`sm`, formerly `vader`) eager limit for
#     FDS 3D mesh halo exchanges + HAN hierarchical collectives.
#   - Configures 1 MiB GNU Fortran unformatted I/O buffer for .sf/.bf/.s3d/.q dumps.
#
# Usage:
#   run_fds_mac_ompi5.sh -np <ranks> [-t <omp_threads>] [--eager <bytes>] <fds_exe> <case.fds> [args...]

set -euo pipefail

unset OPAL_PREFIX MPIBINDIR MPILIBDIR MPIDIST LD_LIBRARY_PATH
if [ -d /opt/homebrew/bin ]; then
   export PATH="/opt/homebrew/bin:$PATH"
fi

NP=1
OMP_THREADS="${OMP_NUM_THREADS:-1}"
EAGER_LIMIT="${FDS_OMPI_EAGER_LIMIT:-65536}"
MPIRUN_BIN="${FDS_MPIRUN:-/opt/homebrew/bin/mpirun}"

if [ ! -x "$MPIRUN_BIN" ]; then
   MPIRUN_BIN="$(command -v mpirun)"
fi

while [ $# -gt 0 ]; do
   case "$1" in
      -np|-n)       NP="$2"; shift 2 ;;
      -t|--threads) OMP_THREADS="$2"; shift 2 ;;
      --eager)      EAGER_LIMIT="$2"; shift 2 ;;
      -h|--help)
         echo "Usage: $0 -np <ranks> [-t <omp_threads>] [--eager <bytes>] <fds_exe> <case.fds>"
         exit 0 ;;
      --) shift; break ;;
      -*) echo "Unknown option: $1" >&2; exit 1 ;;
      *)  break ;;
   esac
done

if [ $# -lt 2 ]; then
   echo "Usage: $0 -np <ranks> [-t <omp_threads>] [--eager <bytes>] <fds_exe> <case.fds>" >&2
   exit 1
fi

export OMP_NUM_THREADS="$OMP_THREADS"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_STACKSIZE="${OMP_STACKSIZE:-64M}"
export GFORTRAN_UNFORMATTED_BUFFER_SIZE="${GFORTRAN_UNFORMATTED_BUFFER_SIZE:-1048576}"

exec "$MPIRUN_BIN" \
   --mca pml ob1 \
   --mca btl self,sm \
   --mca btl_sm_eager_limit "$EAGER_LIMIT" \
   --mca btl_sm_rndv_eager_limit "$EAGER_LIMIT" \
   --mca coll_han_priority 50 \
   -np "$NP" \
   "$@"
