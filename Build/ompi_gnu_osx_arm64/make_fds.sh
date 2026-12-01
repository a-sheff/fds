#!/bin/bash

# Clear legacy Intel FDS6 OpenMPI environment variables that redirect Homebrew mpifort
unset OPAL_PREFIX MPIBINDIR MPILIBDIR MPIDIST LD_LIBRARY_PATH
if [ -d /opt/homebrew/bin ]; then
   export PATH="/opt/homebrew/bin:$PATH"
fi

dir=`pwd`
target=${dir##*/}

# Default to OpenMPI Fortran wrapper if COMP_FC is not set
export COMP_FC=${COMP_FC:-mpifort}

# Compile third-party libraries if requested
export FDS_BUILD_TARGET=$target
if [ -f ../Scripts/build_thirdparty_libs.sh ] && [ "$1" = "--with-libs" ]; then
   source ../Scripts/build_thirdparty_libs.sh "$@"
fi

# Build native Apple Silicon FDS (Accelerate AMX + Metal 4 Unified Memory)
echo Building $target
make -j$(sysctl -n hw.ncpu 2>/dev/null || echo 8) VPATH="../../Source" -f ../makefile $target
