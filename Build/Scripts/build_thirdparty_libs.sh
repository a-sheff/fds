#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Set FIREMODELS environment variable if it does not already exist.
if [ -z "${FIREMODELS}" ]; then
    export FIREMODELS="$(cd "$REPO_ROOT/.." && pwd)"
fi

echo "FIREMODELS=$FIREMODELS"

# Decide compilers (must run after or with FDS_BUILD_TARGET set)
source "$SCRIPT_DIR/set_compilers.sh"

clean_fds=false
clean_hypre=false
clean_sundials=false
no_libs=false
ARG=""

# Loop through the options
while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean-all)
            clean_fds=true
            clean_hypre=true
            clean_sundials=true
            shift
            ;;
        --clean-fds)
            clean_fds=true
            shift
            ;;
        --clean-hypre)
            clean_fds=true
            clean_hypre=true  # Set the flag to true when --clean-hypre is used
            shift
            ;;
        --clean-sundials)
            clean_fds=true
            clean_sundials=true
            shift
            ;;
        --no-libs)
            no_libs=true
            clean_fds=true
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
        ARG="${ARG} $1"  # Append unrecognized arguments to ARG
            shift
            ;;
    esac
done

# Trim leading spaces from ARG, if necessary
ARG="${ARG#"${ARG%%[![:space:]]*}"}"

if [ "$clean_fds" = true ]; then
    echo "Option --clean-fds is set."
    rm -f *.o *.mod *.obj *.air *.metallib 2>/dev/null
fi

if [ "$clean_hypre" = true ]; then
    echo "Option --clean-hypre is set."
fi

if [ "$clean_sundials" = true ]; then
    echo "Option --clean-sundials is set."
fi

# FINISHED WITH CLEANING OPTIONS ###########################################


if [ "$no_libs" = false ]; then
   # build hypre
   source "$SCRIPT_DIR/HYPRE/build_hypre.sh" confmake.sh $clean_hypre

   # build sundials
   source "$SCRIPT_DIR/SUNDIALS/build_sundials.sh" confmake.sh $clean_sundials
else
   unset SUNDIALS_HOME
   unset HYPRE_HOME
   echo "Building FDS without third-party libraries."
fi

