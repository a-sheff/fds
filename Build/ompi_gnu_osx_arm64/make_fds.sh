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

# Compile third-party libraries if requested or auto-detect local prebuilt HYPRE
export FDS_BUILD_TARGET=$target
if [ "$1" = "--with-libs" ] && [ -f ../Scripts/build_thirdparty_libs.sh ]; then
   source ../Scripts/build_thirdparty_libs.sh "$@"
elif [ "$1" != "--no-libs" ] && [ -z "$HYPRE_HOME" ]; then
   if [ -d "../../../libs/hypre/v3.0.0/lib" ]; then
      export HYPRE_HOME="$(cd ../../../libs/hypre/v3.0.0 && pwd)"
   elif [ -d "../../../../libs/hypre/v3.0.0/lib" ]; then
      export HYPRE_HOME="$(cd ../../../../libs/hypre/v3.0.0 && pwd)"
   elif [ -d "$HOME/Documents/FireStudio_BetaCache/hypre_v3/lib" ]; then
      export HYPRE_HOME="$HOME/Documents/FireStudio_BetaCache/hypre_v3"
   fi
fi
if [ "$1" != "--no-libs" ] && [ -z "$SUNDIALS_HOME" ]; then
   if [ -d "../../../libs/sundials/v7.5.0/lib" ]; then
      export SUNDIALS_HOME="$(cd ../../../libs/sundials/v7.5.0 && pwd)"
   elif [ -d "../../../../libs/sundials/v7.5.0/lib" ]; then
      export SUNDIALS_HOME="$(cd ../../../../libs/sundials/v7.5.0 && pwd)"
   fi
fi

JOBS=${FDS_MAKE_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}
echo "Building $target (JOBS=$JOBS, COMP_FC=$COMP_FC, HYPRE_HOME=${HYPRE_HOME:-none}, SUNDIALS_HOME=${SUNDIALS_HOME:-none})"
make -j"$JOBS" VPATH="../../Source" -f ../makefile "$target"
