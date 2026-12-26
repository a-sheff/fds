#!/bin/bash

dir="$(pwd)"
target="${dir##*/}"

# Clear stale legacy FDS6 MPI environment overrides unless FIREMODELS_* compilers are explicitly specified
if [[ -z "$FIREMODELS_FC" && -z "$FIREMODELS_CC" && -z "$FIREMODELS_CXX" ]]; then
    if [[ "$OPAL_PREFIX" == *"/FDS/FDS6"* || "$MPIBINDIR" == *"/FDS/FDS6"* || "$MPILIBDIR" == *"/FDS/FDS6"* || "$MPIDIST" == *"/FDS/FDS6"* ]]; then
        unset OPAL_PREFIX MPIBINDIR MPILIBDIR MPIDIST
    fi
fi

# Compile third-party libraries
export FDS_BUILD_TARGET="$target"
source ../Scripts/build_thirdparty_libs.sh "$@"

# Build fds
echo "Building $target"
make -j4 VPATH="../../Source" -f ../makefile "$target"
