@echo off
:: Build/Scripts/build_win_fast.bat
::
:: High-Performance Windows Build Script for FDS using Intel oneAPI ifx / icx + oneMKL
:: Safe on BOTH Intel (Core/Xeon) and AMD (Ryzen/Threadripper/EPYC) CPUs:
::   - Uses /arch:AVX2 (default) or /arch:CORE-AVX512 (never /Qx* Intel-only CPUID lockout!)
::   - Enables /O3 /assume:buffered_io /fp:precise and oneMKL FFTW3 C interface
::   - /Qipo is OFF by default on Windows ifx to avoid lld-link.exe 0xC0000005 / error #10401
::     crashes (FDS #13132). Pass /ipo (or --ipo) to opt in explicitly.
::
:: Usage:
::   build_win_fast.bat [avx2|avx512|pgo-gen|pgo-use|cmake-ninja|cmake-avx512] [/ipo]

setlocal enabledelayedexpansion
set MODE=
set ENABLE_IPO=0

:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="/ipo" (
   set ENABLE_IPO=1
) else if /I "%~1"=="--ipo" (
   set ENABLE_IPO=1
) else if "%MODE%"=="" (
   set MODE=%~1
) else (
   echo Warning: ignoring unrecognized argument "%~1"
)
shift
goto parse_args

:done_args
if "%MODE%"=="" set MODE=avx2

set WIN_IPO_MAKE=
set WIN_IPO_CMAKE=-DUSE_WIN_IPO=OFF
if "%ENABLE_IPO%"=="1" (
   set WIN_IPO_MAKE=WIN_IPO=/Qipo
   set WIN_IPO_CMAKE=-DUSE_WIN_IPO=ON
   echo Note: /Qipo enabled via /ipo [opt-in on Windows ifx; omit /ipo if lld-link crashes].
)

set SCRIPT_DIR=%~dp0
set FDS_ROOT=%SCRIPT_DIR%..\..

call "%SCRIPT_DIR%setup_intel_compilers.bat"
call "%SCRIPT_DIR%set_compilers.bat"
if errorlevel 1 exit /b 1

if /I "%MODE%"=="cmake-ninja" (
   echo Configuring CMake Ninja Release [AMD+Intel safe AVX2]...
   cmake -S "%FDS_ROOT%" --preset impi_intel_win_ninja_rel -DUSE_SYSTEM_HYPRE=ON -DUSE_SYSTEM_SUNDIALS=ON %WIN_IPO_CMAKE%
   if errorlevel 1 exit /b 1
   cmake --build --preset impi_intel_win_ninja_rel
   exit /b !errorlevel!
)

if /I "%MODE%"=="cmake-avx512" (
   echo Configuring CMake Ninja Release [AVX-512 Zen 4/5 + Xeon]...
   cmake -S "%FDS_ROOT%" --preset impi_intel_win_avx512_rel -DUSE_SYSTEM_HYPRE=ON -DUSE_SYSTEM_SUNDIALS=ON %WIN_IPO_CMAKE%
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
make SHELL="%ComSpec%" VPATH="../../Source" -f ..\makefile %WIN_IPO_MAKE% %TARGET%
set RC=%errorlevel%
popd
exit /b %RC%
