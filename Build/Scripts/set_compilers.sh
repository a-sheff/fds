#!/bin/bash

echo "FDS build target = $FDS_BUILD_TARGET"

sanitize_stale_mpi_env() {
    if [[ -n "$FIREMODELS_FC" || -n "$FIREMODELS_CC" || -n "$FIREMODELS_CXX" ]]; then
        return 0
    fi

    local stale_mpi=0
    local fc_path=""
    local fc_prefix=""
    fc_path="$(command -v mpifort 2>/dev/null || true)"
    if [[ -n "$fc_path" ]]; then
        fc_prefix="$(cd "$(dirname "$fc_path")/.." 2>/dev/null && pwd -P)"
    fi

    if [[ -n "$OPAL_PREFIX" ]]; then
        if [[ ! -d "$OPAL_PREFIX" ]] || [[ "$OPAL_PREFIX" == *"/FDS/FDS6"* ]]; then
            stale_mpi=1
        elif [[ -n "$fc_prefix" ]]; then
            local opal_real=""
            opal_real="$(cd "$OPAL_PREFIX" 2>/dev/null && pwd -P)"
            if [[ "$opal_real" != "$fc_prefix" ]]; then
                stale_mpi=1
            fi
        fi
    fi

    for var in MPIBINDIR MPILIBDIR MPIDIST; do
        local val="${!var}"
        if [[ -n "$val" ]] && { [[ ! -d "$val" ]] || [[ "$val" == *"/FDS/FDS6"* ]]; }; then
            stale_mpi=1
        fi
    done

    if [[ "$stale_mpi" -eq 1 ]]; then
        echo "Unsetting stale legacy FDS6/mismatched OpenMPI environment variables (OPAL_PREFIX/MPIBINDIR/MPILIBDIR/MPIDIST)."
        unset OPAL_PREFIX MPIBINDIR MPILIBDIR MPIDIST
    fi

    if [[ -n "$LD_LIBRARY_PATH" ]] && [[ "$LD_LIBRARY_PATH" == *"/FDS/FDS6"* ]]; then
        local cleaned_ld=""
        local IFS=':'
        local part
        for part in $LD_LIBRARY_PATH; do
            if [[ -n "$part" && "$part" != *"/FDS/FDS6"* ]]; then
                cleaned_ld="${cleaned_ld:+${cleaned_ld}:}${part}"
            fi
        done
        if [[ -n "$cleaned_ld" ]]; then
            export LD_LIBRARY_PATH="$cleaned_ld"
        else
            unset LD_LIBRARY_PATH
        fi
    fi
}

if [[ "$FDS_BUILD_TARGET" == "ompi_"* ]]; then
    sanitize_stale_mpi_env
fi

# Initialize variables and check environment variables
set_compiler_from_env_var() {
    local var_name=$1    # Variable name to set (e.g., COMP_CC, COMP_CXX, COMP_FC)
    local env_var=$2     # Environment variable to check (e.g., FIREMODELS_CC)
    local set_flag_var=$3 # Flag variable name (e.g., set_COMP_CC, set_COMP_CXX, set_COMP_FC)

    if [ -n "${!env_var}" ]; then
        printf -v "$var_name" '%s' "${!env_var}"
        if command -v "${!var_name}" &> /dev/null; then
            printf -v "$set_flag_var" '%s' "1"
        else
            echo "Warning: ${!var_name} specified by $env_var is not available. Searching for an alternative."
        fi
    fi
}


# Set compilers based on the build target
select_compiler_from_system() {
    local var_name=$1       # Variable to set (COMP_CC, COMP_CXX, COMP_FC)
    shift
    local compilers=("$@")  # List of compilers to check in order
    local set_flag_var="set_$var_name"

    # Only proceed if the compiler flag is not set
    if [ "${!set_flag_var}" -eq 0 ]; then
        for compiler in "${compilers[@]}"; do
            if command -v "$compiler" &> /dev/null; then
                # Set the compiler variable
                printf -v "$var_name" '%s' "$compiler"
                # Set the flag variable to 1 (indicating the compiler was found)
                printf -v "$set_flag_var" '%s' "1"
                return
            fi
        done
        echo "Error: None of the specified compilers (${compilers[*]}) are available for $var_name on this system."
        exit 1
    fi
}


# Following variables indicate if compilers are set using environment variables FIREMODELS_XXX.
set_COMP_CC=0
set_COMP_CXX=0
set_COMP_FC=0

# Check environment variables for compilers
set_compiler_from_env_var COMP_CC FIREMODELS_CC set_COMP_CC
set_compiler_from_env_var COMP_CXX FIREMODELS_CXX set_COMP_CXX
set_compiler_from_env_var COMP_FC FIREMODELS_FC set_COMP_FC

# Determine compiler list based on build target
if [[ "$FDS_BUILD_TARGET" == "ompi_intel"* ]]; then
    select_compiler_from_system COMP_CC mpicc icx
    select_compiler_from_system COMP_CXX mpicxx icpx
    select_compiler_from_system COMP_FC mpifort
elif [[ "$FDS_BUILD_TARGET" == *"osx"* ]]; then
    select_compiler_from_system COMP_CC mpicc clang gcc
    select_compiler_from_system COMP_CXX mpicxx clang++ g++
    select_compiler_from_system COMP_FC mpifort
elif [[ "$FDS_BUILD_TARGET" == *"intel"* ]]; then
    select_compiler_from_system COMP_CC mpiicx icx mpiicc icc
    select_compiler_from_system COMP_CXX mpiicpx icpx mpiicpc icpc
    select_compiler_from_system COMP_FC mpiifx mpiifort
elif [[ "$FDS_BUILD_TARGET" == "mpich_gnu_"* ]]; then
    select_compiler_from_system COMP_CC cc mpicc gcc
    select_compiler_from_system COMP_CXX CC mpicxx g++
    select_compiler_from_system COMP_FC ftn mpifort
else  # Default to GNU compilers
    select_compiler_from_system COMP_CC mpicc gcc
    select_compiler_from_system COMP_CXX mpicxx g++
    select_compiler_from_system COMP_FC mpifort
fi

echo "Third party libs C Compiler COMP_CC=$COMP_CC"
echo "Third party libs C++ compiler COMP_CXX=$COMP_CXX"
echo "Firemodels and third party libs Fortran compiler COMP_FC=$COMP_FC"

export COMP_CC="$COMP_CC"
export COMP_CXX="$COMP_CXX"
export COMP_FC="$COMP_FC"
