cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(
    fds
    VERSION 6.11.2
    LANGUAGES Fortran C
)
enable_language(Fortran)
enable_language(C)

option(USE_HYPRE           "Use the hypre library"                          ON)
option(USE_SYSTEM_HYPRE    "Use the hypre library from the system"          OFF)
set(USE_HYPRE_GPU "NONE" CACHE STRING "HYPRE GPU backend (NONE, CUDA, HIP, SYCL)")
set_property(CACHE USE_HYPRE_GPU PROPERTY STRINGS NONE CUDA HIP SYCL)

option(USE_SUNDIALS        "Use the sundials library"                       ON)
option(USE_SYSTEM_SUNDIALS "Use the sundials library from the system"       OFF)

option(USE_OPENMP          "Use OpenMP"                                     ON)
option(USE_OMP_TARGET      "Enable portable Fortran OpenMP 5.x Target GPU offload" OFF)
set(OMP_TARGET_VENDOR "INTEL" CACHE STRING "OpenMP Target GPU vendor (INTEL, NVIDIA, AMD, HOST_TEST)")
set_property(CACHE OMP_TARGET_VENDOR PROPERTY STRINGS INTEL NVIDIA AMD HOST_TEST)
option(USE_APPLE_SILICON   "Enable Apple Silicon Accelerate AMX and Metal GPU solvers" ON)
option(USE_AMREX_PFFT      "Enable AMReX distributed FFT (PFFT) pressure solver"       OFF)
option(USE_ASYNC_IO        "Enable native background-thread async DUMP I/O" ON)
option(USE_IO_URING        "Enable Linux io_uring async I/O (Linux >=5.10)" OFF)
option(USE_FFTW3           "Use FFTW3 O(N log N) FP64 Poisson backend"      ON)
option(USE_SAFE_OPT_FLAGS  "Enable safe Release flags (no -ffinite-math-only)" ON)
option(USE_NATIVE_ARCH     "Enable -mcpu=native / -march=native in Release" OFF)
if (WIN32)
    set(_default_use_lto OFF)
else()
    set(_default_use_lto ON)
endif()
option(USE_LTO             "Enable LTO / IPO in Release builds"             ${_default_use_lto})
set(LTO_FLAGS "-flto=auto" CACHE STRING "LTO flags for GNU Release builds when USE_LTO=ON")
option(USE_WIN_IPO         "Enable /Qipo IPO on Windows Intel ifx/icx (opt-in; avoids lld-link crash #13132)" OFF)
set(GNU_LINUX_ARCH "-march=x86-64-v3" CACHE STRING "Portable architecture flag for x86_64 Linux GNU Release builds when USE_NATIVE_ARCH=OFF")
option(USE_AVX512          "Enable AMD+Intel safe AVX-512 in Intel Release" OFF)
option(USE_PGO_GENERATE    "Build instrumented binary for PGO training"     OFF)
option(USE_PGO_USE         "Build optimized binary from PGO profile data"   OFF)

# The existing FDS makefile links MKL statically, but this is optional and can
# be changed to dynamic
set(MKL_LINK static CACHE STRING "Linking method for MKL (static or dynamic)")
set_property(CACHE MKL_LINK PROPERTY STRINGS static dynamic)
set(FDS_WIN_STACK_BYTES "67108864" CACHE STRING "Windows stack reserve in bytes (default 64 MB)")

add_executable(fds
    Source/vers.f90
    Source/main.f90
    Source/prec.f90
    Source/cons.f90
    Source/aio_mod.f90
    Source/aio.c
    Source/pres_poly_pcg.f90
    Source/fds_io_uring.c
    Source/chem.f90
    Source/prop.f90
    Source/devc.f90
    Source/type.f90
    Source/data.f90
    Source/mesh.f90
    Source/diag.f90
    Source/func.f90
    Source/m_apple_gpu.f90
    Source/m_omp_target_gpu.f90
    Source/m_fds_accel.f90
    Source/m_mpi_shm.f90
    Source/fds_fft_backend.c
    Source/fds_cpu_geom_pres.c
    Source/fds_platform_sys.c
    Source/gsmv.f90
    Source/smvv.f90
    Source/rcal.f90
    Source/turb.f90
    Source/soot.f90
    Source/pois.f90
    Source/geom.f90
    Source/ccib.f90
    Source/imkl.f90
    Source/geom_fea.f90
    Source/radi_fsk_quad.f90
    Source/part_spray_quad.f90
    Source/radi.f90
    Source/part.f90
    Source/vege.f90
    Source/ctrl.f90
    Source/hvac.f90
    Source/mass.f90
    Source/wall_foster_impedance.f90
    Source/wall.f90
    Source/fire.f90
    Source/velo.f90
    Source/pres.f90
    Source/pfft_amrex.f90
    Source/init.f90
    Source/dump_fast.f90
    Source/dump.f90
    Source/read.f90
    Source/divg.f90
)
target_include_directories(fds PRIVATE .)

# Get various properties about the time and git revision. These can be
# overridden which is important for building in situations where we don't have
# the git repo.
if (NOT(WIN32) AND NOT(BUILD_DATE_XLF))
    string(TIMESTAMP BUILD_DATE_XLF "%b %d\\, %Y  %H:%M:%S")
endif()
if (NOT(BUILD_DATE))
    if (WIN32)
        # Space-free, letter-prefixed format safe for Windows ifx -fpp (FDS #13132 / #14085)
        string(TIMESTAMP BUILD_DATE "%a-%m/%d/%Y-%H:%M:%S")
    else()
        string(TIMESTAMP BUILD_DATE "%b %d, %Y  %H:%M:%S")
    endif()
endif()
set(_fds_build_date "${BUILD_DATE}")
string(STRIP "${_fds_build_date}" _fds_build_date_stripped)
if (_fds_build_date_stripped STREQUAL "")
    set(_fds_build_date "unknown")
elseif (WIN32)
    # Guard Windows ifx -fpp against overrides containing spaces or starting with a non-letter (e.g. digit)
    string(REGEX REPLACE "[ \t]+" "-" _fds_build_date "${_fds_build_date_stripped}")
    if (NOT _fds_build_date MATCHES "^[A-Za-z]")
        set(_fds_build_date "Built-${_fds_build_date}")
    endif()
endif()
if (NOT(GIT_DATE))
    execute_process(COMMAND git log -1 --format=%cd          WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE GIT_DATE       OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if (NOT(GIT_BRANCH))
    execute_process(COMMAND git rev-parse --abbrev-ref HEAD  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE GIT_BRANCH     OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if (NOT(GIT_HASH))
    execute_process(COMMAND git describe --long --abbrev=7   WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE GIT_HASH       OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if (NOT(GIT_DIRTY))
    execute_process(COMMAND git diff --shortstat Source/*.f90 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE GIT_DIRTY ERROR_QUIET)
endif()
if (GIT_DIRTY STREQUAL "")
    set(GIT_STAT "")
else()
    set(GIT_STAT "-dirty")
endif()

target_compile_definitions(fds PRIVATE BUILDDATE_PP="${_fds_build_date}")
target_compile_definitions(fds PRIVATE GITHASH_PP="${GIT_HASH}${GIT_STAT}-${GIT_BRANCH}")
target_compile_definitions(fds PRIVATE GITDATE_PP="${GIT_DATE}")

# Use MPI (mandatory)
find_package(MPI REQUIRED)
target_link_libraries(fds PRIVATE MPI::MPI_Fortran)

# FDS uses lp64 (4-byte integer), MKL often defaults to ilp64 (8-byte integer)
set(MKL_INTERFACE lp64)
set(ENABLE_BLACS ON)
set(ENABLE_SCALAPACK OFF)
find_package(MKL CONFIG)
if (MKL_FOUND)
    message(STATUS "${MKL_IMPORTED_TARGETS}")
    target_compile_definitions(fds PRIVATE WITH_MKL)
    target_link_libraries(fds PRIVATE MKL::MKL)
endif()

if (USE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS Fortran)
    target_link_libraries(fds PUBLIC OpenMP::OpenMP_Fortran)
    # Link OpenMP for C only when C and Fortran share the same compiler/runtime
    # (prevents mixing Apple Clang libomp with GNU gfortran libgomp on macOS)
    if (CMAKE_C_COMPILER_ID STREQUAL CMAKE_Fortran_COMPILER_ID)
        find_package(OpenMP QUIET COMPONENTS C)
        if (OpenMP_C_FOUND)
            target_link_libraries(fds PRIVATE OpenMP::OpenMP_C)
        endif()
    endif()
endif()

if (USE_OMP_TARGET)
    if (OMP_TARGET_VENDOR STREQUAL "HOST_TEST")
        message(STATUS "FDS OpenMP Target GPU: Host-Test CPU OpenMP verification mode enabled")
        target_compile_definitions(fds PRIVATE WITH_OMP_TARGET_HOST_TEST)
    else()
        message(STATUS "FDS OpenMP Target GPU offload enabled for vendor: ${OMP_TARGET_VENDOR}")
        target_compile_definitions(fds PRIVATE WITH_OMP_TARGET)
        if (OMP_TARGET_VENDOR STREQUAL "INTEL")
            if (WIN32)
                target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:/Qiopenmp /Qopenmp-targets:spir64>)
                target_link_options(fds PRIVATE /Qiopenmp /Qopenmp-targets:spir64)
            else()
                target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-fiopenmp -fopenmp-targets=spir64>)
                target_link_options(fds PRIVATE -fiopenmp -fopenmp-targets=spir64)
            endif()
        elseif (OMP_TARGET_VENDOR STREQUAL "NVIDIA")
            target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-mp=gpu>)
            target_link_options(fds PRIVATE -mp=gpu)
        elseif (OMP_TARGET_VENDOR STREQUAL "AMD")
            target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-fopenmp --offload-arch=native>)
            target_link_options(fds PRIVATE -fopenmp --offload-arch=native)
        else()
            message(FATAL_ERROR "Unsupported OMP_TARGET_VENDOR='${OMP_TARGET_VENDOR}'. Use INTEL, NVIDIA, AMD, or HOST_TEST.")
        endif()
    endif()
endif()

if (APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64" AND USE_APPLE_SILICON)
    enable_language(OBJC)
    set(FDS_METAL_SOURCES
        Source/metal_solver.m
        Source/metal_geom_pres.m
        Source/metal_ext_kernels.m
    )
    set(_fds_objc_compile_opts "-fobjc-arc;-mcpu=native;-Wall;-Wextra;$<$<CONFIG:Debug>:-O0;-g>;$<$<NOT:$<CONFIG:Debug>>:-O3>")
    if (NOT CMAKE_OSX_DEPLOYMENT_TARGET)
        execute_process(
            COMMAND sw_vers -productVersion
            OUTPUT_VARIABLE _fds_macos_ver
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if (_fds_macos_ver MATCHES "^([0-9]+)")
            list(APPEND _fds_objc_compile_opts "-mmacosx-version-min=${CMAKE_MATCH_1}.0")
        endif()
    endif()
    target_sources(fds PRIVATE ${FDS_METAL_SOURCES})
    set_source_files_properties(${FDS_METAL_SOURCES} PROPERTIES
        LANGUAGE OBJC
        COMPILE_OPTIONS "${_fds_objc_compile_opts}"
    )
    target_compile_definitions(fds PRIVATE WITH_APPLE_SILICON)
    if (CMAKE_Fortran_COMPILER_ID STREQUAL "GNU" AND NOT USE_NATIVE_ARCH)
        target_compile_options(fds PRIVATE $<$<AND:$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>,$<COMPILE_LANGUAGE:Fortran>>:-mcpu=native>)
    endif()
    target_link_libraries(fds PRIVATE "-framework Accelerate" "-framework Metal" "-framework Foundation")
endif()

if (USE_ASYNC_IO)
    target_compile_definitions(fds PRIVATE WITH_POSIX_AIO)
    if (NOT WIN32)
        find_package(Threads REQUIRED)
        target_link_libraries(fds PRIVATE Threads::Threads)
    endif()
    if (USE_IO_URING AND LINUX)
        find_library(URING_LIBRARY NAMES uring)
        if (URING_LIBRARY)
            target_compile_definitions(fds PRIVATE WITH_IO_URING)
            target_link_libraries(fds PRIVATE ${URING_LIBRARY})
        endif()
    endif()
endif()

# Optional FFTW3 O(N log N) FP64 Poisson backend
if (USE_FFTW3)
    find_path(FFTW3_INCLUDE_DIR NAMES fftw3.h
        HINTS ENV FFTW_ROOT /opt/homebrew/opt/fftw /usr/local/opt/fftw /usr
        PATH_SUFFIXES include)
    find_library(FFTW3_LIBRARY NAMES fftw3 libfftw3-3
        HINTS ENV FFTW_ROOT /opt/homebrew/opt/fftw /usr/local/opt/fftw /usr
        PATH_SUFFIXES lib lib64)
    if (FFTW3_INCLUDE_DIR AND FFTW3_LIBRARY)
        message(STATUS "FDS FFTW3 backend enabled: ${FFTW3_LIBRARY}")
        target_compile_definitions(fds PRIVATE WITH_FFTW3)
        target_include_directories(fds PRIVATE ${FFTW3_INCLUDE_DIR})
        target_link_libraries(fds PRIVATE ${FFTW3_LIBRARY})
    else()
        message(STATUS "FFTW3 not found; falling back to oneMKL FFTW3 (if WITH_MKL) or Crayfishpak")
    endif()
endif()

# Optional AMReX Distributed FFT (PFFT) support (CPU/CUDA/HIP/SYCL)
if (USE_AMREX_PFFT)
    enable_language(CXX)
    find_package(AMReX REQUIRED CONFIG)
    target_compile_definitions(fds PRIVATE WITH_AMREX_PFFT)
    target_link_libraries(fds PRIVATE AMReX::amrex)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Source/pfft_amrex.f90" AND
        EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Source/pfft_amrex_bridge.cpp")
        target_sources(fds PRIVATE Source/pfft_amrex.f90 Source/pfft_amrex_bridge.cpp)
    else()
        message(STATUS "USE_AMREX_PFFT=ON: AMReX linked; see Build/Scripts/amrex_pfft_gpu_bridge.cpp for GPU PFFT bridge")
    endif()
endif()

# Language-scoped compiler flags (NEVER pass Fortran-only flags to C/C++ sources!)
set(_is_release "$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>")
set(_is_debug   "$<CONFIG:Debug>")
set(_same_c_fc  FALSE)
if (CMAKE_C_COMPILER_ID STREQUAL CMAKE_Fortran_COMPILER_ID)
    set(_same_c_fc TRUE)
endif()

if (CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    target_compile_options(fds PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-cpp -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics>
    )
    if (USE_SAFE_OPT_FLAGS)
        target_compile_options(fds PRIVATE
            $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-O3 -fno-math-errno -fno-trapping-math -funroll-loops>
            $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:-O3 -fno-math-errno -fno-trapping-math>
        )
    endif()
    if (USE_NATIVE_ARCH)
        if (CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-mcpu=native>)
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:-mcpu=native>)
        else()
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-march=native>)
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:-march=native>)
        endif()
    elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT GNU_LINUX_ARCH STREQUAL "")
        # Portable AVX2+FMA+BMI2 baseline for x86_64 Linux GNU Release builds (override with -DGNU_LINUX_ARCH="")
        separate_arguments(_fds_gnu_linux_arch_list NATIVE_COMMAND "${GNU_LINUX_ARCH}")
        foreach(_arch_flag IN LISTS _fds_gnu_linux_arch_list)
            target_compile_options(fds PRIVATE
                $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:${_arch_flag}>
                $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:${_arch_flag}>
            )
        endforeach()
    endif()
    if (USE_LTO)
        set(_lto_flag "-flto=auto")
        if (DEFINED FDS_LTO_JOBS)
            set(_lto_flag "-flto=${FDS_LTO_JOBS}")
        endif()
        target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:${_lto_flag}>)
        if (_same_c_fc)
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:${_lto_flag}>)
        endif()
        target_link_options(fds PRIVATE $<$<CONFIG:Release>:${_lto_flag}>)
    endif()
    if (USE_PGO_GENERATE)
        target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-fprofile-generate=pgo_data>)
        target_link_options(fds PRIVATE -fprofile-generate=pgo_data)
    elseif (USE_PGO_USE)
        target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-fprofile-use=pgo_data -fprofile-correction>)
        target_link_options(fds PRIVATE -fprofile-use=pgo_data -fprofile-correction)
    endif()
    target_compile_options(fds PRIVATE
        $<$<AND:${_is_debug},$<COMPILE_LANGUAGE:Fortran>>:-O0 -ggdb -finit-real=snan -finit-integer=-999999 -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow -fbounds-check>
    )
elseif(CMAKE_Fortran_COMPILER_ID STREQUAL "Intel" OR CMAKE_Fortran_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-fpp>)
    if (LINUX)
        target_compile_definitions(fds PRIVATE USE_IFPORT)
    endif()
    if (WIN32)
        if (USE_SAFE_OPT_FLAGS)
            if (USE_AVX512)
                target_compile_options(fds PRIVATE
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:/O3 /arch:CORE-AVX512 /Qopt-zmm-usage:high /assume:buffered_io /fp:precise /wrap-margin->
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:/O3 /arch:CORE-AVX512 /Qopt-zmm-usage:high /fp:precise>
                )
            else()
                # AMD-safe /arch:AVX2 (never /Qx* Intel-only lockout)
                target_compile_options(fds PRIVATE
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:/O3 /arch:AVX2 /assume:buffered_io /fp:precise /wrap-margin->
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:/O3 /arch:AVX2 /fp:precise>
                )
            endif()
        endif()
        # /Qipo is opt-in on Windows Intel ifx/icx (USE_WIN_IPO=ON or explicit USE_LTO=ON)
        # because lld-link.exe can crash with 0xC0000005 / error #10401 (FDS #13132).
        if (USE_WIN_IPO OR USE_LTO)
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:/Qipo>)
            if (_same_c_fc)
                target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:/Qipo>)
            endif()
            target_link_options(fds PRIVATE $<${_is_release}:/Qipo>)
        endif()
        if (USE_PGO_GENERATE)
            target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:/Qprof-gen>)
        elseif (USE_PGO_USE)
            target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:/Qprof-use>)
        endif()
    else()
        target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-no-wrap-margin>)
        if (USE_SAFE_OPT_FLAGS)
            if (USE_AVX512)
                target_compile_options(fds PRIVATE
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-O3 -march=core-avx512 -qopt-zmm-usage=high -assume buffered_io -fp-model=precise>
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:-O3 -march=core-avx512 -qopt-zmm-usage=high -fp-model=precise>
                )
            else()
                target_compile_options(fds PRIVATE
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-O3 -march=core-avx2 -assume buffered_io -fp-model=precise>
                    $<$<AND:${_is_release},$<COMPILE_LANGUAGE:C>>:-O3 -march=core-avx2 -fp-model=precise>
                )
            endif()
        endif()
        if (USE_LTO)
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-ipo>)
            target_link_options(fds PRIVATE $<$<CONFIG:Release>:-ipo>)
        endif()
    endif()
elseif(CMAKE_Fortran_COMPILER_ID STREQUAL "LLVMFlang")
    target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-cpp>)
    if (USE_SAFE_OPT_FLAGS)
        target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-O3>)
    endif()
    if (USE_NATIVE_ARCH)
        if (CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-mcpu=native>)
        else()
            target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-march=native>)
        endif()
    endif()
elseif(CMAKE_Fortran_COMPILER_ID STREQUAL "NVHPC")
    target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-Mpreprocess -Mrecursive>)
    # nvfortran does not support the F2018 IMPLICIT NONE (TYPE,EXTERNAL); the preprocessor turns it into IMPLICIT NONE.
    target_compile_options(fds PRIVATE "$<$<COMPILE_LANGUAGE:Fortran>:-DNONE(T,E)=NONE>")
    if (USE_SAFE_OPT_FLAGS)
        target_compile_options(fds PRIVATE $<$<AND:${_is_release},$<COMPILE_LANGUAGE:Fortran>>:-O3 -fast>)
    endif()
endif()

# Suppress Intel ifort deprecation remark
if(CMAKE_Fortran_COMPILER_ID STREQUAL "Intel" )
    if(WIN32)
        target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:/Qdiag-disable:10448>)
    else()
        target_compile_options(fds PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-diag-disable=10448>)
    endif()
endif()

if(WIN32)
    set(BUILD_SHARED_LIBS OFF)
    # Parameterized Windows stack reserve (default 64 MB, matching Build/makefile WIN_STACK_BYTES)
    if (CMAKE_Fortran_COMPILER_ID STREQUAL "Intel" OR CMAKE_Fortran_COMPILER_ID STREQUAL "IntelLLVM")
        target_link_options(fds PRIVATE "/F${FDS_WIN_STACK_BYTES}")
    elseif (MINGW)
        target_link_options(fds PRIVATE "-Wl,--stack,${FDS_WIN_STACK_BYTES}")
    else()
        target_link_options(fds PRIVATE "LINKER:/STACK:${FDS_WIN_STACK_BYTES}")
    endif()
endif()

# Find or build hypre if the option is set to use it
if(USE_HYPRE)
    if(NOT(USE_SYSTEM_HYPRE))
        include(FetchContent)
        set(HYPRE_GIT_VERSION "3.0.0")
        FetchContent_Declare(
            HYPRE
            GIT_REPOSITORY https://github.com/hypre-space/hypre.git
            GIT_TAG        6d01417697aa84d118eb1e1eb91315df42575be5 # v${HYPRE_GIT_VERSION}
            SOURCE_SUBDIR  src
            OVERRIDE_FIND_PACKAGE
        )
        if (WIN32)
            set(HYPRE_ENABLE_FMANGLE CAPS)
        endif()
        if (USE_OPENMP AND _same_c_fc)
            set(HYPRE_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
        endif()
        if (USE_HYPRE_GPU STREQUAL "CUDA")
            set(HYPRE_ENABLE_CUDA ON CACHE BOOL "" FORCE)
            set(HYPRE_BUILD_UMPIRE ON CACHE BOOL "" FORCE)
            set(HYPRE_ENABLE_GPU_AWARE_MPI ON CACHE BOOL "" FORCE)
        elseif (USE_HYPRE_GPU STREQUAL "HIP")
            set(HYPRE_ENABLE_HIP ON CACHE BOOL "" FORCE)
            set(HYPRE_BUILD_UMPIRE ON CACHE BOOL "" FORCE)
            set(HYPRE_ENABLE_GPU_AWARE_MPI ON CACHE BOOL "" FORCE)
        elseif (USE_HYPRE_GPU STREQUAL "SYCL")
            set(HYPRE_ENABLE_SYCL ON CACHE BOOL "" FORCE)
        endif()
        FetchContent_MakeAvailable(HYPRE)
    endif()

    find_package(HYPRE HINTS ENV HYPRE_HOME)
    if(HYPRE_FOUND)
        if(NOT(HYPRE_VERSION))
            set(HYPRE_VERSION "${HYPRE_GIT_VERSION}")
        endif()
        if (TARGET HYPRE::HYPRE)
            target_link_libraries(fds PRIVATE HYPRE::HYPRE)
        else()
            target_link_libraries(fds PRIVATE HYPRE)
        endif()
        target_compile_definitions(fds PRIVATE WITH_HYPRE)
        target_compile_definitions(fds PRIVATE HYPRE_PP="${HYPRE_VERSION}")
        if (NOT USE_HYPRE_GPU STREQUAL "NONE")
            target_compile_definitions(fds PRIVATE WITH_HYPRE_GPU)
        endif()
    elseif(DEFINED HYPRE_ROOT AND EXISTS "${HYPRE_ROOT}/lib/libHYPRE.a")
        message(STATUS "Using static HYPRE library from HYPRE_ROOT: ${HYPRE_ROOT}/lib/libHYPRE.a")
        target_include_directories(fds PRIVATE "${HYPRE_ROOT}/include")
        target_link_libraries(fds PRIVATE "${HYPRE_ROOT}/lib/libHYPRE.a" m)
        target_compile_definitions(fds PRIVATE WITH_HYPRE HYPRE_PP="v3.0.0")
    elseif(DEFINED ENV{HYPRE_HOME} AND EXISTS "$ENV{HYPRE_HOME}/lib/libHYPRE.a")
        target_include_directories(fds PRIVATE "$ENV{HYPRE_HOME}/include")
        target_link_libraries(fds PRIVATE "$ENV{HYPRE_HOME}/lib/libHYPRE.a" m)
        target_compile_definitions(fds PRIVATE WITH_HYPRE HYPRE_PP="v3.0.0")
    endif()
endif()

# Find or build sundials if the option is set to use it
if(USE_SUNDIALS)
    if(NOT(USE_SYSTEM_SUNDIALS))
        include(FetchContent)
        set(SUNDIALS_GIT_VERSION "7.5.0")
        FetchContent_Declare(
            SUNDIALS
            GIT_REPOSITORY https://github.com/LLNL/sundials.git
            GIT_TAG        v${SUNDIALS_GIT_VERSION}
            OVERRIDE_FIND_PACKAGE
        )
        set(ENABLE_MPI ON CACHE BOOL "" FORCE)
        set(BUILD_FORTRAN_MODULE_INTERFACE ON CACHE BOOL "" FORCE)
        set(EXAMPLES_ENABLE_C OFF CACHE BOOL "" FORCE)
        set(EXAMPLES_ENABLE_CXX OFF CACHE BOOL "" FORCE)
        set(EXAMPLES_ENABLE_F2003 OFF CACHE BOOL "" FORCE)
        set(EXAMPLES_INSTALL OFF CACHE BOOL "" FORCE)
        set(ENABLE_OPENMP ON CACHE BOOL "" FORCE)
        if(NOT WIN32)
            set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
        endif()
        FetchContent_MakeAvailable(SUNDIALS)
    endif()

    find_package(SUNDIALS HINTS ENV SUNDIALS_HOME)
    if(SUNDIALS_FOUND)
        if(NOT(SUNDIALS_VERSION))
            set(SUNDIALS_VERSION "${SUNDIALS_GIT_VERSION}")
        endif()
        target_link_libraries(fds PRIVATE SUNDIALS::fcvode_mod)
        target_link_libraries(fds PRIVATE SUNDIALS::fnvecserial_mod)
        target_compile_definitions(fds PRIVATE WITH_SUNDIALS)
        target_compile_definitions(fds PRIVATE SUNDIALS_PP="${SUNDIALS_VERSION}")
    endif()
endif()

if (NOT WIN32)
    target_link_libraries(fds PRIVATE m)
endif()

install(TARGETS fds)

include(CTest)
enable_testing()
add_test(NAME "FDS Executes"
    COMMAND fds)
