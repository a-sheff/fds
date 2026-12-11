@echo off
:: Build/Scripts/build_win_fast.bat
::
:: High-Performance Windows Build Script for FDS using Intel oneAPI ifx / icx + oneMKL
:: Safe on BOTH Intel (Core/Xeon) and AMD (Ryzen/Threadripper/EPYC) CPUs:
::   - Uses /arch:AVX2 (default) or /arch:CORE-AVX512 (never /Qx* Intel-only CPUID lockout!)
::   - Enables /O3 /Qipo /assume:buffered_io /fp:precise and oneMKL FFTW3 C interface
::
:: Usage:
::   build_win_fast.bat [avx2|avx512|pgo-gen|pgo-use|cmake-ninja|cmake-avx512]

setlocal enabledelayedexpansion
set MODE=%1
if "%MODE%"=="" set MODE=avx2

set SCRIPT_DIR=%~dp0
set FDS_ROOT=%SCRIPT_DIR%..\..

call "%SCRIPT_DIR%setup_intel_compilers.bat"
call "%SCRIPT_DIR%set_compilers.bat"
if errorlevel 1 exit /b 1

if /I "%MODE%"=="cmake-ninja" (
   echo Configuring CMake Ninja Release (AMD+Intel safe AVX2)...
   cmake -S "%FDS_ROOT%" --preset impi_intel_win_ninja_rel -DUSE_SYSTEM_HYPRE=ON -DUSE_SYSTEM_SUNDIALS=ON
   if errorlevel 1 exit /b 1
   cmake --build --preset impi_intel_win_ninja_rel
   exit /b !errorlevel!
)

if /I "%MODE%"=="cmake-avx512" (
   echo Configuring CMake Ninja Release (AVX-512 Zen 4/5 + Xeon)...
   cmake -S "%FDS_ROOT%" --preset impi_intel_win_avx512_rel -DUSE_SYSTEM_HYPRE=ON -DUSE_SYSTEM_SUNDIALS=ON
   if errorlevel 1 exit /b 1
   cmake --build --preset impi_intel_win_avx512_rel
   exit /b !errorlevel!
)

set TARGET=impi_intel_win_openmp
if /I "%MODE%"=="avx512"  set TARGET=impi_intel_win_openmp_avx512
if /I "%MODE%"=="pgo-gen" set TARGET=impi_intel_win_pgo_gen
if /I "%MODE%"=="pgo-use" set TARGET=impi_intel_win_pgo_use

pushd "%FDS_ROOT%\Build\impi_intel_win_openmp"
echo Building target %TARGET% using %COMP_FC% / %COMP_CC% ...
make SHELL="%ComSpec%" VPATH="../../Source" -f ..\makefile %TARGET%
set RC=%errorlevel%
popd
exit /b %RC%
