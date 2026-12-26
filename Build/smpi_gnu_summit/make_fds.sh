#!/bin/bash
dir="$(pwd)"
target="${dir##*/}"

export FDS_BUILD_TARGET="$target"
source ../Scripts/set_compilers.sh

echo "Building $target"
make -j4 VPATH="../../Source" -f ../makefile "$target"
