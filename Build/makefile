# Makefile for Fire Dynamics Simulator (FDS)

# To use this makefile, select the appropriate compiler and OS from the list below. For example, to
# compile the parallel version (MPI) of FDS under Linux using the Intel compilers type:
#
# make impi_intel_linux

# A make utility for windows may be downloaded from http://gnuwin32.sourceforge.net/packages/make.htm

# The variable VPATH defines where the source code is relative to the current directory

VPATH = ../Source

HYPRE_VERSION=v3.0.0
SUNDIALS_VERSION=v7.5.0

ifeq ($(shell echo "check_quotes"),"check_quotes")
# windows
  IS_WINDOWS ?= 1
  GIT_HASH := $(shell ..\Scripts\githash)
  GIT_STAT := $(shell ..\Scripts\gitstat)
  GIT_DATE := $(shell ..\Scripts\gitlog)
  GIT_BRANCH := $(shell ..\Scripts\gitbranch)
  ifndef BUILD_DATE
    BUILD_DATE := $(shell powershell -NoProfile -Command "(Get-Date).ToString('ddd-MM/dd/yyyy-hh:mm-tt', [Globalization.CultureInfo]::InvariantCulture)")
  endif
else
# linux/osx
  IS_WINDOWS ?= 0
  SHELL:=/bin/bash
  ifndef HOST_ARCH
    HOST_ARCH := $(shell uname -m)
  endif
  GIT_HASH := $(shell git describe --long --abbrev=7)
  ifeq ("$(shell git diff --shortstat $(VPATH)/*.f90)","")
    GIT_STAT :=
  else
    GIT_STAT := -dirty
  endif
  GIT_DATE := $(shell git log -1 --format=%cd)
  GIT_BRANCH := $(shell git rev-parse --abbrev-ref HEAD)
  ifndef BUILD_DATE
    BUILD_DATE := $(shell date "+%b %d, %Y  %T")
  endif
# The preprocessor used by xlf uses comma as separation between preprocessing commands.
# Commas needs to be escaped if they are to be used as part of a value in a preprocessing variable.
  BUILD_DATE_XLF := $(shell date "+%b %d\, %Y  %T")
# For OSX get CLT version and check static libquadmath availability:
  CLT_VERSION := $(shell ../Scripts/osx_clt.sh)
  QUADMATH_OSX = $(if $(filter-out libquadmath.a,$(shell $(or $(COMP_FC),gfortran) -print-file-name=libquadmath.a 2>/dev/null)),-static-libquadmath,)
# Match Homebrew/system gcc-<major> to gfortran for unified libgomp + LTO on macOS/Linux
  GNU_MAJOR := $(shell $(or $(COMP_FC),gfortran) -dumpversion 2>/dev/null | cut -d. -f1)
  GNU_CC_MATCH := $(shell command -v gcc-$(GNU_MAJOR) 2>/dev/null || command -v gcc 2>/dev/null || command -v cc)
  GNU_CXX_MATCH := $(shell command -v g++-$(GNU_MAJOR) 2>/dev/null || command -v g++ 2>/dev/null || command -v c++)
  GNU_CC_IS_GCC := $(shell $(GNU_CC_MATCH) --version 2>/dev/null | grep -qiE "Free Software Foundation|gcc" && echo 1 || echo 0)
endif

# Rewritten only when the hash differs from the stored value

GIT_VERSION := $(GIT_HASH)$(GIT_STAT)-$(GIT_BRANCH)

.git_hash_stamp: FORCE
ifeq ($(IS_WINDOWS),1)
	@powershell -NoProfile -Command "$$version = '$(GIT_VERSION)' + [Environment]::NewLine; if (-not [IO.File]::Exists('$@') -or [IO.File]::ReadAllText('$@') -cne $$version) { [IO.File]::WriteAllText('$@', $$version) }"
else
	@printf '%s\n' '$(GIT_VERSION)' | cmp -s - $@ || printf '%s\n' '$(GIT_VERSION)' > $@
endif

.PHONY: FORCE
FORCE:

HYPRE_INFO=-DHYPRE_PP=\"$(HYPRE_VERSION)\"
SUNDIALS_INFO=-DSUNDIALS_PP=\"$(SUNDIALS_VERSION)\"

# Guard BUILDDATE_PP against empty values, spaces, or leading non-letter characters on Windows ifx -fpp (FDS #13132 / #14085)
_EMPTY :=
_SPACE := $(_EMPTY) $(_EMPTY)
BUILD_DATE_SAFE := $(BUILD_DATE)
ifeq ($(strip $(BUILD_DATE_SAFE)),)
  BUILD_DATE_SAFE := unknown
endif
ifeq ($(IS_WINDOWS),1)
  BUILD_DATE_SAFE := $(subst $(_SPACE),-,$(strip $(BUILD_DATE_SAFE)))
  ifeq ($(filter A% B% C% D% E% F% G% H% I% J% K% L% M% N% O% P% Q% R% S% T% U% V% W% X% Y% Z% a% b% c% d% e% f% g% h% i% j% k% l% m% n% o% p% q% r% s% t% u% v% w% x% y% z%,$(BUILD_DATE_SAFE)),)
    BUILD_DATE_SAFE := Built-$(BUILD_DATE_SAFE)
  endif
endif

GITINFO_BASE=-DGITHASH_PP=\"$(GIT_HASH)$(GIT_STAT)-$(GIT_BRANCH)\" -DGITDATE_PP=\""$(GIT_DATE)\""
GITINFO=-fpp $(GITINFO_BASE) -DBUILDDATE_PP=\""$(BUILD_DATE_SAFE)\""
GITINFOGNU=-cpp $(GITINFO_BASE) -DBUILDDATE_PP=\""$(BUILD_DATE_SAFE)\""
GITINFOXLF=-qsuffix=cpp=f90 '-WF,-DGITHASH_PP=\"$(GIT_HASH)\",-DGITDATE_PP=\"$(GIT_DATE)\",-DBUILDDATE_PP=\"$(BUILD_DATE_XLF)\"'
GITINFOPGI=-Mpreprocess $(GITINFO_BASE) -DBUILDDATE_PP=\""$(BUILD_DATE_SAFE)\""
GFORTRAN_OPTIONS=
LTO_FLAGS ?= -flto=auto
SAFE_GNU_OPT_FLAGS = -fno-math-errno -fno-trapping-math

FFLAGSMKL =
CFLAGSMKL =
LFLAGSMKL_INTEL =
LFLAGSMKL_INTEL_OPENMP =
LFLAGSMKL_GNU_OPENMP =
LFLAGSMKL_OMPI_INTEL_LINUX =
LFLAGSMKL_CUSTOM =
LFLAGSMKL_CUSTOM_OPENMP =

FFLAGS_SUNDIALS =
LFLAGS_SUNDIALS =
FFLAGS_HYPRE =
LFLAGS_HYPRE =

# Optional native C background-thread async I/O backend (POSIX/Win32) & Linux io_uring
ifeq ($(IS_WINDOWS),1)
  AIO_POSIX ?= 0
  AIO_WIN   ?= 1
else
  AIO_POSIX ?= 1
  AIO_WIN   ?= 0
endif
WITH_IO_URING ?= 0

ifeq ($(AIO_POSIX),1)
  FFLAGS_AIO = -DWITH_POSIX_AIO
  OBJ_AIO_C  = aio.o fds_io_uring.o
  CFLAGS_AIO_EXTRA = -pthread
  LFLAGS_AIO = -lpthread
  ifeq ($(WITH_IO_URING),1)
    CFLAGS_AIO_EXTRA += -DWITH_IO_URING
    LFLAGS_AIO += -luring
  endif
else
  FFLAGS_AIO =
  OBJ_AIO_C  =
  CFLAGS_AIO_EXTRA =
  LFLAGS_AIO =
endif

ifeq ($(AIO_WIN),1)
  FFLAGS_AIO_WIN = -DWITH_POSIX_AIO
  OBJ_AIO_WIN_C  = aio.obj fds_io_uring.obj
else
  FFLAGS_AIO_WIN =
  OBJ_AIO_WIN_C  =
endif

# Optional FFTW3 O(N log N) FP64 Poisson backend (auto-detected on Unix unless DISABLE_FFTW3=1)
CFLAGS_FFTW =
LFLAGS_FFTW =
FFTW_INC_DIR ?=
FFTW_LIB_DIR ?=
ifeq ($(IS_WINDOWS),0)
  ifneq ($(DISABLE_FFTW3),1)
    ifeq ($(FFTW_INC_DIR),)
      ifneq (,$(wildcard $(FFTW_ROOT)/include/fftw3.h))
        FFTW_INC_DIR := $(FFTW_ROOT)/include
        FFTW_LIB_DIR := $(FFTW_ROOT)/lib
      else ifneq (,$(wildcard /opt/homebrew/opt/fftw/include/fftw3.h))
        FFTW_INC_DIR := /opt/homebrew/opt/fftw/include
        FFTW_LIB_DIR := /opt/homebrew/opt/fftw/lib
      else ifneq (,$(wildcard /usr/local/opt/fftw/include/fftw3.h))
        FFTW_INC_DIR := /usr/local/opt/fftw/include
        FFTW_LIB_DIR := /usr/local/opt/fftw/lib
      else ifneq (,$(wildcard /usr/include/fftw3.h))
        FFTW_INC_DIR := /usr/include
        FFTW_LIB_DIR := /usr/lib
      endif
    endif
    ifneq ($(FFTW_INC_DIR),)
      CFLAGS_FFTW = -DWITH_FFTW3 -I$(FFTW_INC_DIR)
      LFLAGS_FFTW = -L$(FFTW_LIB_DIR) -lfftw3
    endif
  endif
else
  ifdef FFTW_ROOT
    CFLAGS_FFTW = /DWITH_FFTW3 /I"$(FFTW_ROOT)\include"
    LFLAGS_FFTW = "$(FFTW_ROOT)\lib\libfftw3-3.lib"
  endif
endif

# Optional parameterized AMReX distributed FFT (PFFT) support (uses libfftw3_omp, zero hardcoded paths)
AMREX_FFT_DIR ?=
FFTW_OMP_LIBS ?= -lfftw3_omp -lfftw3 -lfftw3f_omp -lfftw3f
ifneq (,$(wildcard $(AMREX_FFT_DIR)/lib/libamrex_3d.a))
  FFLAGS_AMREX_PFFT = -DWITH_AMREX_PFFT
  LFLAGS_AMREX_PFFT = $(AMREX_FFT_DIR)/lib/libamrex_3d.a $(if $(FFTW_LIB_DIR),-L$(FFTW_LIB_DIR),) $(FFTW_OMP_LIBS) -lstdc++
else
  FFLAGS_AMREX_PFFT =
  LFLAGS_AMREX_PFFT =
endif

ifdef MKLROOT # This assumes the MKL library is available.
#Set MKLLIBDIR
MKL_DIR_UNIX  := $(subst \,/,$(MKLROOT))
MKL_DIR_INTEL := $(MKL_DIR_UNIX)/lib/intel64
MKL_DIR_BASE  := $(MKL_DIR_UNIX)/lib
MKL_BLA_LIB   := mkl_blacs_intelmpi_lp64
MKL_BLA_PATH_A := "$(MKL_DIR_INTEL)/lib$(MKL_BLA_LIB).a"
MKL_BLA_PATH_LIB := "$(MKL_DIR_INTEL)/$(MKL_BLA_LIB).lib"
ifneq (,$(wildcard $(MKL_BLA_PATH_A) $(MKL_BLA_PATH_LIB)))
    MKLLIBDIR := $(MKL_DIR_INTEL)
else
    MKLLIBDIR := $(MKL_DIR_BASE)
endif
$(info MKLLIBDIR = $(MKLLIBDIR))

ifeq ($(IS_WINDOWS),1)
  # windows
  FFLAGSMKL = -DWITH_MKL /I"$(MKLROOT)\include"
  CFLAGSMKL = /DWITH_MKL /I"$(MKLROOT)\include"
  COMMON_MKL_LIBS = "$(MKLLIBDIR)\mkl_intel_lp64.lib" "$(MKLLIBDIR)\mkl_core.lib" "$(MKLLIBDIR)\mkl_blacs_intelmpi_lp64.lib"
  LFLAGSMKL_INTEL = $(COMMON_MKL_LIBS) "$(MKLLIBDIR)\mkl_sequential.lib"
  LFLAGSMKL_INTEL_OPENMP = $(COMMON_MKL_LIBS) "$(MKLLIBDIR)\mkl_intel_thread.lib"
else
# linux / osx
  FFLAGSMKL = -DWITH_MKL -I$(MKLROOT)/include
  CFLAGSMKL = -DWITH_MKL -I$(MKLROOT)/include
  COMMON_MKL_LIBS = ${MKLLIBDIR}/libmkl_intel_lp64.a ${MKLLIBDIR}/libmkl_core.a -lpthread -lm -ldl

  # impi_intel_linux targets
  COMMON_MKL_INTEL_LIBS = ${COMMON_MKL_LIBS} ${MKLLIBDIR}/libmkl_blacs_intelmpi_lp64.a
  LFLAGSMKL_INTEL = -Wl,--start-group ${COMMON_MKL_INTEL_LIBS} ${MKLLIBDIR}/libmkl_sequential.a -Wl,--end-group
  LFLAGSMKL_INTEL_OPENMP = -Wl,--start-group ${COMMON_MKL_INTEL_LIBS} ${MKLLIBDIR}/libmkl_intel_thread.a -liomp5 -Wl,--end-group

  # ompi_gnu_linux targets
  COMMON_MKL_GNU_LIBS = ${MKLLIBDIR}/libmkl_gf_lp64.a ${MKLLIBDIR}/libmkl_core.a ${MKLLIBDIR}/libmkl_blacs_openmpi_lp64.a -lpthread -lm -ldl
  LFLAGSMKL_GNU_OPENMP = -Wl,--start-group ${COMMON_MKL_GNU_LIBS} ${MKLLIBDIR}/libmkl_gnu_thread.a -lgomp -Wl,--end-group

  # ompi_intel_linux target
  LFLAGSMKL_OMPI_INTEL_LINUX = -Wl,--start-group ${COMMON_MKL_LIBS} ${MKLLIBDIR}/libmkl_sequential.a ${MKLLIBDIR}/libmkl_blacs_openmpi_lp64.a  -Wl,--end-group

  # ompi_gnu_osx and ompi_intel_osx targets
  COMMON_MKL_CUSTOM_LIBS = ${COMMON_MKL_LIBS} ${MKLLIBDIR}/libmkl_blacs_custom_lp64.a
  LFLAGSMKL_CUSTOM = ${COMMON_MKL_CUSTOM_LIBS} ${MKLLIBDIR}/libmkl_sequential.a
  LFLAGSMKL_CUSTOM_OPENMP = ${COMMON_MKL_CUSTOM_LIBS} ${MKLLIBDIR}/libmkl_intel_thread.a
 endif # OS test
endif # MKLROOT test


ifdef SUNDIALS_HOME # This assumes the SUNDIALS library is available.
   FFLAGS_SUNDIALS = -DWITH_SUNDIALS ${SUNDIALS_INFO} -I"${SUNDIALS_HOME}/fortran"
   FFLAGS_SUNDIALS_WIN = -DWITH_SUNDIALS ${SUNDIALS_INFO} /I"${SUNDIALS_HOME}\fortran"
   LFLAGS_SUNDIALS = "${SUNDIALS_HOME}/lib/libsundials_fcvode_mod.a" "${SUNDIALS_HOME}/lib/libsundials_fnvecserial_mod.a" "${SUNDIALS_HOME}/lib/libsundials_cvode.a" "${SUNDIALS_HOME}/lib/libsundials_fcore_mod.a" "${SUNDIALS_HOME}/lib/libsundials_core.a"
   LFLAGS_SUNDIALS_WIN = ${SUNDIALS_HOME}\lib\sundials_fcvode_mod_static.lib ${SUNDIALS_HOME}\lib\sundials_fnvecserial_mod_static.lib ${SUNDIALS_HOME}\lib\sundials_cvode_static.lib ${SUNDIALS_HOME}\lib\sundials_fcore_mod.lib ${SUNDIALS_HOME}\lib\sundials_core_static.lib /link  /NODEFAULTLIB:MSVCRTD /NODEFAULTLIB:libcmtd.lib
endif

ifdef HYPRE_HOME # This assumes the HYPRE library is available.
   FFLAGS_HYPRE = -DWITH_HYPRE ${HYPRE_INFO} -I"$(HYPRE_HOME)/include"
   FFLAGS_HYPRE_WIN = -DWITH_HYPRE ${HYPRE_INFO} /I"$(HYPRE_HOME)\include"
   LFLAGS_HYPRE = -L"$(HYPRE_HOME)/lib" -lHYPRE -lm
   LFLAGS_HYPRE_WIN = "$(HYPRE_HOME)\lib\HYPRE.lib"
endif

# Optional AMReX distributed FFT (PFFT) solver
AMREX_FFT_DIR ?= ../../../libs/amrex_fft
ifneq (,$(wildcard $(AMREX_FFT_DIR)/lib/libamrex_3d.a))
   FFLAGS_AMREX_PFFT = -DWITH_AMREX_PFFT
   OBJ_AMREX_PFFT    = pfft_amrex_bridge.o
   LFLAGS_AMREX_PFFT = "$(AMREX_FFT_DIR)/lib/libamrex_3d.a" -L/opt/homebrew/opt/fftw/lib -lfftw3_threads -lfftw3 -lfftw3f_threads -lfftw3f -lstdc++
   CXX_AMREX_PFFT   ?= g++-16
else
   FFLAGS_AMREX_PFFT =
   OBJ_AMREX_PFFT    =
   LFLAGS_AMREX_PFFT =
endif

obj_c = fds_fft_backend.o fds_cpu_geom_pres.o fds_platform_sys.o $(OBJ_AIO_C)
obj_metal = metal_solver.o metal_geom_pres.o metal_ext_kernels.o
objwin_c = fds_fft_backend.obj fds_cpu_geom_pres.obj fds_platform_sys.obj $(OBJ_AIO_WIN_C)

obj_mpi = vers.o prec.o pres_poly_pcg.o cons.o wall_foster_impedance.o aio_mod.o chem.o prop.o devc.o type.o data.o mesh.o diag.o func.o m_apple_gpu.o m_omp_target_gpu.o m_fds_accel.o m_mpi_shm.o gsmv.o smvv.o rcal.o turb.o soot.o \
          pois.o geom.o ccib.o imkl.o geom_fea.o radi_fsk_quad.o radi.o part_spray_quad.o part.o vege.o ctrl.o hvac.o mass.o \
          wall.o fire.o velo.o pres.o pfft_amrex.o init.o dump_fast.o dump.o read.o divg.o main.o

objwin_mpi = $(obj_mpi:.o=.obj)

# General Purpose Rules

no_target:
	@echo \******** You did not specify a make target \********
	@echo Please read the comments at the top of the makefile

setup:
%.o : %.mod

setup_win:
%.obj : %.mod

.SUFFIXES: .f90 .c .m .o .obj

OBJCFLAGS ?= -O3 -mcpu=native -fobjc-arc -Wall -Wextra

.f90.o:
	$(FCOMPL) -c $(FFLAGS) $<
.f90.obj:
	$(FCOMPL) -c $(FFLAGS) $<
.c.o:
	$(CCOMPL) -c $(CFLAGS) $(CFLAGS_AIO_EXTRA) $< -o $@
.c.obj:
	$(CCOMPL) /c $(CFLAGS) $< /Fo$@
.m.o:
	clang $(OBJCFLAGS) -mmacosx-version-min=$(shell sw_vers -productVersion | cut -d. -f1).0 -DWITH_APPLE_SILICON -c $< -o $@

aio_mod.o: FFLAGS += $(FFLAGS_AIO)
aio_mod.obj: FFLAGS += $(FFLAGS_AIO_WIN)

# Files which have OpenMP compiler directives are compiled using the FOPENMPFLAG and can be enabled/disabled on a per-file basis.

ccib.o: FFLAGS += $(FOPENMPFLAGS)
chem.o: FFLAGS += $(FOPENMPFLAGS)
diag.o: FFLAGS += $(FOPENMPFLAGS)
geom_fea.o: FFLAGS += $(FOPENMPFLAGS)
divg.o: FFLAGS += $(FOPENMPFLAGS)
dump_fast.o: FFLAGS += $(FOPENMPFLAGS)
dump.o: FFLAGS += $(FOPENMPFLAGS)
fire.o: FFLAGS += $(FOPENMPFLAGS)
func.o: FFLAGS += $(FOPENMPFLAGS)
init.o: FFLAGS += $(FOPENMPFLAGS)
m_apple_gpu.o: FFLAGS += $(FOPENMPFLAGS)
m_omp_target_gpu.o: FFLAGS += $(FOPENMPFLAGS)
m_fds_accel.o: FFLAGS += $(FOPENMPFLAGS)
main.o: FFLAGS += $(FOPENMPFLAGS)
mass.o: FFLAGS += $(FOPENMPFLAGS)
part.o: FFLAGS += $(FOPENMPFLAGS)
pois.o: FFLAGS += $(FOPENMPFLAGS)
pres_poly_pcg.o: FFLAGS += $(FOPENMPFLAGS)
pres.o: FFLAGS += $(FOPENMPFLAGS)
pfft_amrex.o: FFLAGS += $(FOPENMPFLAGS)
radi_fsk_quad.o: FFLAGS += $(FOPENMPFLAGS)
radi.o: FFLAGS += $(FOPENMPFLAGS)
rcal.o: FFLAGS += $(FOPENMPFLAGS)
smvv.o: FFLAGS += $(FOPENMPFLAGS)
soot.o: FFLAGS += $(FOPENMPFLAGS)
turb.o: FFLAGS += $(FOPENMPFLAGS)
velo.o: FFLAGS += $(FOPENMPFLAGS)
wall.o: FFLAGS += $(FOPENMPFLAGS)

ccib.obj: FFLAGS += $(FOPENMPFLAGS)
chem.obj: FFLAGS += $(FOPENMPFLAGS)
diag.obj: FFLAGS += $(FOPENMPFLAGS)
geom_fea.obj: FFLAGS += $(FOPENMPFLAGS)
divg.obj: FFLAGS += $(FOPENMPFLAGS)
dump_fast.obj: FFLAGS += $(FOPENMPFLAGS)
dump.obj: FFLAGS += $(FOPENMPFLAGS)
fire.obj: FFLAGS += $(FOPENMPFLAGS)
func.obj: FFLAGS += $(FOPENMPFLAGS)
init.obj: FFLAGS += $(FOPENMPFLAGS)
m_apple_gpu.obj: FFLAGS += $(FOPENMPFLAGS)
m_omp_target_gpu.obj: FFLAGS += $(FOPENMPFLAGS)
m_fds_accel.obj: FFLAGS += $(FOPENMPFLAGS)
main.obj: FFLAGS += $(FOPENMPFLAGS)
mass.obj: FFLAGS += $(FOPENMPFLAGS)
part.obj: FFLAGS += $(FOPENMPFLAGS)
pois.obj: FFLAGS += $(FOPENMPFLAGS)
pres_poly_pcg.obj: FFLAGS += $(FOPENMPFLAGS)
pres.obj: FFLAGS += $(FOPENMPFLAGS)
pfft_amrex.obj: FFLAGS += $(FOPENMPFLAGS)
radi_fsk_quad.obj: FFLAGS += $(FOPENMPFLAGS)
radi.obj: FFLAGS += $(FOPENMPFLAGS)
rcal.obj: FFLAGS += $(FOPENMPFLAGS)
smvv.obj: FFLAGS += $(FOPENMPFLAGS)
soot.obj: FFLAGS += $(FOPENMPFLAGS)
turb.obj: FFLAGS += $(FOPENMPFLAGS)
velo.obj: FFLAGS += $(FOPENMPFLAGS)
wall.obj: FFLAGS += $(FOPENMPFLAGS)

# Windows Intel Fortran Compiler (ifx) and Intel MPI
#*** Note: the script, Build\Scripts\setup_intel_compilers.bat, must be run before running make with this target
#*** Uses AMD-safe /arch:AVX2 (never /Qx* Intel-only CPUID lockout) + /assume:buffered_io + /fp:precise
#*** /Qipo is opt-in (WIN_IPO=/Qipo) because Windows ifx + lld-link.exe can crash (0xC0000005 / error #10401, FDS #13132)
WIN_IPO ?=

WIN_OPT_AVX2     = $(strip /O3 /arch:AVX2 $(WIN_IPO) /assume:buffered_io /fp:precise)
WIN_OPT_AVX512   = $(strip /O3 /arch:CORE-AVX512 /Qopt-zmm-usage:high $(WIN_IPO) /assume:buffered_io /fp:precise)
WIN_C_OPT_AVX2   = $(strip /O3 /arch:AVX2 $(WIN_IPO) /fp:precise)
WIN_C_OPT_AVX512 = $(strip /O3 /arch:CORE-AVX512 /Qopt-zmm-usage:high $(WIN_IPO) /fp:precise)
WIN_STACK_BYTES ?= 67108864

impi_intel_win : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win : FFLAGS = -D_WIN32 $(WIN_OPT_AVX2) /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX2) $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win : FCOMPL = $(COMP_FC)
impi_intel_win : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win : obj = fds_impi_intel_win
impi_intel_win : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_avx512 : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_avx512 : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_avx512 : FFLAGS = -D_WIN32 $(WIN_OPT_AVX512) /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_avx512 : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX512) $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_avx512 : FCOMPL = $(COMP_FC)
impi_intel_win_avx512 : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_avx512 : obj = fds_impi_intel_win_avx512
impi_intel_win_avx512 : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_vt : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_vt : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_vt : FFLAGS = -D_WIN32 $(WIN_OPT_AVX2) /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN) /Zi /D "TBB_USE_THREADING_TOOLS"
impi_intel_win_vt : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX2) /Zi $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_vt : FCOMPL = $(COMP_FC)
impi_intel_win_vt : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_vt : obj = fds_impi_intel_win_vt
impi_intel_win_vt : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_openmp : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_openmp : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_openmp : FFLAGS = -D_WIN32 $(WIN_OPT_AVX2) /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_openmp : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX2) /Qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_openmp : FOPENMPFLAGS = /Qopenmp
impi_intel_win_openmp : FCOMPL = $(COMP_FC)
impi_intel_win_openmp : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_openmp : obj = fds_impi_intel_win_openmp
impi_intel_win_openmp : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) $(FOPENMPFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_openmp_avx512 : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_openmp_avx512 : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_openmp_avx512 : FFLAGS = -D_WIN32 $(WIN_OPT_AVX512) /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_openmp_avx512 : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX512) /Qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_openmp_avx512 : FOPENMPFLAGS = /Qopenmp
impi_intel_win_openmp_avx512 : FCOMPL = $(COMP_FC)
impi_intel_win_openmp_avx512 : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_openmp_avx512 : obj = fds_impi_intel_win_openmp_avx512
impi_intel_win_openmp_avx512 : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) $(FOPENMPFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_pgo_gen : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_pgo_gen : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_pgo_gen : FFLAGS = -D_WIN32 $(WIN_OPT_AVX2) /Qprof-gen /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_pgo_gen : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX2) /Qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_pgo_gen : FOPENMPFLAGS = /Qopenmp
impi_intel_win_pgo_gen : FCOMPL = $(COMP_FC)
impi_intel_win_pgo_gen : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_pgo_gen : obj = fds_impi_intel_win_pgo_gen
impi_intel_win_pgo_gen : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) $(FOPENMPFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_pgo_use : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_pgo_use : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_pgo_use : FFLAGS = -D_WIN32 $(WIN_OPT_AVX2) /Qprof-use /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_pgo_use : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX2) /Qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_pgo_use : FOPENMPFLAGS = /Qopenmp
impi_intel_win_pgo_use : FCOMPL = $(COMP_FC)
impi_intel_win_pgo_use : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_pgo_use : obj = fds_impi_intel_win_pgo
impi_intel_win_pgo_use : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) $(FOPENMPFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_dv : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_dv : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_dv : FFLAGS = -D_WIN32 /O1 /I$(MPIINCLUDE) /Z7 /traceback /debug:full /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_dv : CFLAGS = /D_WIN32 /O1 /Z7 $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_dv : FCOMPL = $(COMP_FC)
impi_intel_win_dv : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_dv : obj = fds_impi_intel_win_dv
impi_intel_win_dv : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_openmp_dv : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_openmp_dv : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_openmp_dv : FFLAGS = -D_WIN32 /O1 /I$(MPIINCLUDE) /Z7 /traceback /debug:full /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_openmp_dv : CFLAGS = /D_WIN32 /O1 /Z7 /Qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_openmp_dv : FOPENMPFLAGS = /Qopenmp
impi_intel_win_openmp_dv : FCOMPL = $(COMP_FC)
impi_intel_win_openmp_dv : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_openmp_dv : obj = fds_impi_intel_win_openmp_dv
impi_intel_win_openmp_dv : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) $(FOPENMPFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_db : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_db : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_db : FFLAGS = -D_WIN32 /Od /nologo /debug:all /I$(MPIINCLUDE) /Z7 /extend-source:132 /warn:unused /warn:nointerfaces /Qtrapuv /fp:strict /fp:except /traceback /check:all /stand:f23 /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_db : CFLAGS = /D_WIN32 /Od /Z7 $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_db : FCOMPL = $(COMP_FC)
impi_intel_win_db : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_db : obj = fds_impi_intel_win_db
impi_intel_win_db : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_intel_win_openmp_db : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_intel_win_openmp_db : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_intel_win_openmp_db : FFLAGS = -D_WIN32 /Od /nologo /debug:all /I$(MPIINCLUDE) /Z7 /extend-source:132 /warn:unused /warn:nointerfaces /Qtrapuv /fp:strict /fp:except /traceback /check:all /stand:f23 /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_intel_win_openmp_db : CFLAGS = /D_WIN32 /Od /Z7 /Qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_win_openmp_db : FOPENMPFLAGS = /Qopenmp
impi_intel_win_openmp_db : FCOMPL = $(COMP_FC)
impi_intel_win_openmp_db : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_win_openmp_db : obj = fds_impi_intel_win_openmp_db
impi_intel_win_openmp_db : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) $(FOPENMPFLAGS) /F$(WIN_STACK_BYTES) $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

impi_ifx_win_omp_gpu : MPILIB = "$(I_MPI_ROOT)\lib\impi.lib"
impi_ifx_win_omp_gpu : MPIINCLUDE = "$(I_MPI_ROOT)\include\mpi"
impi_ifx_win_omp_gpu : FFLAGS = -D_WIN32 $(WIN_OPT_AVX2) -DWITH_OMP_TARGET /I$(MPIINCLUDE) /wrap-margin- $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE_WIN) $(FFLAGS_SUNDIALS_WIN)
impi_ifx_win_omp_gpu : CFLAGS = /D_WIN32 $(WIN_C_OPT_AVX2) /Qiopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_ifx_win_omp_gpu : FOPENMPFLAGS = /Qiopenmp /Qopenmp-targets:spir64
impi_ifx_win_omp_gpu : FCOMPL = $(or $(COMP_FC),ifx)
impi_ifx_win_omp_gpu : CCOMPL = $(or $(COMP_CC),icx)
impi_ifx_win_omp_gpu : obj = fds_impi_ifx_win_omp_gpu
impi_ifx_win_omp_gpu : setup_win $(objwin_c) $(objwin_mpi)
	$(FCOMPL) -o $(obj) $(FFLAGS) $(FOPENMPFLAGS) /F1000000000 $(objwin_mpi) $(objwin_c) $(MPILIB) $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE_WIN) $(LFLAGS_SUNDIALS_WIN)

# Linux Intel Fortran Compiler and Intel MPI

LIN_INTEL_AVX2   = -O3 -ipo -march=core-avx2 -assume buffered_io -fp-model=precise
LIN_INTEL_AVX512 = -O3 -ipo -march=core-avx512 -qopt-zmm-usage=high -assume buffered_io -fp-model=precise

impi_intel_linux : FFLAGS = $(LIN_INTEL_AVX2) -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT) -DUSE_IFPORT
impi_intel_linux : CFLAGS = -O3 -ipo -march=core-avx2 -fp-model=precise $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_linux : LFLAGSMKL = $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
impi_intel_linux : FCOMPL = $(COMP_FC)
impi_intel_linux : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_linux : obj = fds_impi_intel_linux
impi_intel_linux : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

impi_intel_linux_openmp : FFLAGS = $(LIN_INTEL_AVX2) -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT) -DUSE_IFPORT
impi_intel_linux_openmp : CFLAGS = -O3 -ipo -march=core-avx2 -fp-model=precise -qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_linux_openmp : LFLAGSMKL = $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
impi_intel_linux_openmp : FCOMPL = $(COMP_FC)
impi_intel_linux_openmp : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_linux_openmp : FOPENMPFLAGS = -qopenmp
impi_intel_linux_openmp : obj = fds_impi_intel_linux_openmp
impi_intel_linux_openmp : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

impi_intel_linux_avx512 : FFLAGS = $(LIN_INTEL_AVX512) -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT) -DUSE_IFPORT
impi_intel_linux_avx512 : CFLAGS = -O3 -ipo -march=core-avx512 -qopt-zmm-usage=high -fp-model=precise -qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_linux_avx512 : LFLAGSMKL = $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
impi_intel_linux_avx512 : FCOMPL = $(COMP_FC)
impi_intel_linux_avx512 : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_linux_avx512 : FOPENMPFLAGS = -qopenmp
impi_intel_linux_avx512 : obj = fds_impi_intel_linux_avx512
impi_intel_linux_avx512 : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

impi_ifx_linux_omp_gpu : FFLAGS = $(LIN_INTEL_AVX2) -no-wrap-margin -DWITH_OMP_TARGET $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT) -DUSE_IFPORT
impi_ifx_linux_omp_gpu : CFLAGS = -O3 -ipo -march=core-avx2 -fp-model=precise -fiopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_ifx_linux_omp_gpu : LFLAGSMKL = $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
impi_ifx_linux_omp_gpu : FCOMPL = $(or $(COMP_FC),mpiifx)
impi_ifx_linux_omp_gpu : CCOMPL = $(or $(COMP_CC),mpiicx)
impi_ifx_linux_omp_gpu : FOPENMPFLAGS = -fiopenmp -fopenmp-targets=spir64
impi_ifx_linux_omp_gpu : obj = fds_impi_ifx_linux_omp_gpu
impi_ifx_linux_omp_gpu : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

impi_intel_linux_db : FFLAGS = -check all -warn all -diag-error=remark,warn,error -O0 -g -traceback -fpe0 -nofltconsistency -stand f2023 -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) -DUSE_IFPORT
impi_intel_linux_db : CFLAGS = -O0 -g $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_linux_db : LFLAGSMKL = $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
impi_intel_linux_db : FCOMPL = $(COMP_FC)
impi_intel_linux_db : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_linux_db : obj = fds_impi_intel_linux_db
impi_intel_linux_db : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

impi_intel_linux_openmp_db : FFLAGS = -check all -warn all -diag-error=remark,warn,error -O0 -g -traceback -fpe0 -nofltconsistency -stand f2023 -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) -DUSE_IFPORT
impi_intel_linux_openmp_db : CFLAGS = -O0 -g -qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_linux_openmp_db : LFLAGSMKL = $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
impi_intel_linux_openmp_db : FCOMPL = $(COMP_FC)
impi_intel_linux_openmp_db : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_linux_openmp_db : FOPENMPFLAGS = -qopenmp
impi_intel_linux_openmp_db : obj = fds_impi_intel_linux_openmp_db
impi_intel_linux_openmp_db : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

impi_intel_linux_dv : FFLAGS = -warn unused -O1 -g -traceback -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) -DUSE_IFPORT
impi_intel_linux_dv : CFLAGS = -O1 -g $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_linux_dv : LFLAGSMKL = $(LFLAGSMKL_INTEL) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
impi_intel_linux_dv : FCOMPL = $(COMP_FC)
impi_intel_linux_dv : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_linux_dv : obj = fds_impi_intel_linux_dv
impi_intel_linux_dv : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

impi_intel_linux_openmp_dv : FFLAGS = -warn unused -O1 -g -traceback -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) -DUSE_IFPORT
impi_intel_linux_openmp_dv : CFLAGS = -O1 -g -qopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
impi_intel_linux_openmp_dv : LFLAGSMKL = $(LFLAGSMKL_INTEL_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
impi_intel_linux_openmp_dv : FCOMPL = $(COMP_FC)
impi_intel_linux_openmp_dv : CCOMPL = $(or $(COMP_CC),icx)
impi_intel_linux_openmp_dv : FOPENMPFLAGS = -qopenmp
impi_intel_linux_openmp_dv : obj = fds_impi_intel_linux_openmp_dv
impi_intel_linux_openmp_dv : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

# OSX Intel Fortran and Open MPI

ompi_intel_osx : FFLAGS = -O2 -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_intel_osx : CFLAGS = -O2 $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_intel_osx : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_intel_osx : LFLAGS = -static-intel
ompi_intel_osx : FCOMPL = $(COMP_FC)
ompi_intel_osx : CCOMPL = $(or $(COMP_CC),clang)
ompi_intel_osx : obj = fds_ompi_intel_osx
ompi_intel_osx : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(LFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_intel_osx_openmp : FFLAGS = -O2 -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_intel_osx_openmp : CFLAGS = -O2 $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_intel_osx_openmp : LFLAGSMKL = $(LFLAGSMKL_CUSTOM_OPENMP) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_intel_osx_openmp : LFLAGS = -static-intel
ompi_intel_osx_openmp : FOPENMPFLAGS = -qopenmp -qopenmp-link static
ompi_intel_osx_openmp : FCOMPL = $(COMP_FC)
ompi_intel_osx_openmp : CCOMPL = $(or $(COMP_CC),clang)
ompi_intel_osx_openmp : obj = fds_ompi_intel_osx_openmp
ompi_intel_osx_openmp : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(LFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_intel_osx_db : FFLAGS = -check all -fp-stack-check -warn unused -O0 -auto -WB -g -traceback -fpe0 -nofltconsistency -stand:f23 -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_intel_osx_db : CFLAGS = -O0 -g $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_intel_osx_db : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_intel_osx_db : LFLAGS = -static-intel
ompi_intel_osx_db : FCOMPL = $(COMP_FC)
ompi_intel_osx_db : CCOMPL = $(or $(COMP_CC),clang)
ompi_intel_osx_db : obj = fds_ompi_intel_osx_db
ompi_intel_osx_db : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(LFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_intel_osx_openmp_db : FFLAGS = -check all -fp-stack-check -warn unused -O0 -auto -WB -g -traceback -fpe0 -nofltconsistency -stand:f23 -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_intel_osx_openmp_db : CFLAGS = -O0 -g $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_intel_osx_openmp_db : LFLAGSMKL = $(LFLAGSMKL_CUSTOM_OPENMP) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_intel_osx_openmp_db : LFLAGS = -static-intel
ompi_intel_osx_openmp_db : FOPENMPFLAGS = -qopenmp -qopenmp-link static
ompi_intel_osx_openmp_db : FCOMPL = $(COMP_FC)
ompi_intel_osx_openmp_db : CCOMPL = $(or $(COMP_CC),clang)
ompi_intel_osx_openmp_db : obj = fds_ompi_intel_osx_openmp_db
ompi_intel_osx_openmp_db : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(LFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_intel_osx_dv : FFLAGS = -warn unused -O1 -g -traceback -no-wrap-margin  $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_intel_osx_dv : CFLAGS = -O1 -g $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_intel_osx_dv : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_intel_osx_dv : LFLAGS = -static-intel
ompi_intel_osx_dv : FCOMPL = $(COMP_FC)
ompi_intel_osx_dv : CCOMPL = $(or $(COMP_CC),clang)
ompi_intel_osx_dv : obj = fds_ompi_intel_osx_dv
ompi_intel_osx_dv : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(LFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_intel_osx_openmp_dv : FFLAGS = -warn unused -O1 -g -traceback -no-wrap-margin  $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_intel_osx_openmp_dv : CFLAGS = -O1 -g $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_intel_osx_openmp_dv : LFLAGSMKL = $(LFLAGSMKL_CUSTOM_OPENMP) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_intel_osx_openmp_dv : LFLAGS = -static-intel
ompi_intel_osx_openmp_dv : FOPENMPFLAGS = -qopenmp -qopenmp-link static
ompi_intel_osx_openmp_dv : FCOMPL = $(COMP_FC)
ompi_intel_osx_openmp_dv : CCOMPL = $(or $(COMP_CC),clang)
ompi_intel_osx_openmp_dv : obj = fds_ompi_intel_osx_openmp_dv
ompi_intel_osx_openmp_dv : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(LFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

#*** Intel compiler and OpenMPI in Linux ****

ompi_intel_linux : FFLAGS = $(LIN_INTEL_AVX2) -no-wrap-margin $(GITINFO) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT) -DUSE_IFPORT
ompi_intel_linux : CFLAGS = -O3 -ipo -march=core-avx2 -fp-model=precise $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_intel_linux : LFLAGSMKL = $(LFLAGSMKL_OMPI_INTEL_LINUX) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_intel_linux : FCOMPL = $(COMP_FC)
ompi_intel_linux : CCOMPL = $(or $(COMP_CC),icx)
ompi_intel_linux : obj = fds_ompi_intel_linux
ompi_intel_linux : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

#*** GNU Compilers (Safe Fast-Math: NO -Ofast / NO -ffinite-math-only!) ***

ifeq ($(GNU_CC_IS_GCC),1)
  GNU_C_LTO_OMP_REL = $(LTO_FLAGS) -fopenmp
  GNU_C_OMP_DBG     = -fopenmp
else
  GNU_C_LTO_OMP_REL =
  GNU_C_OMP_DBG     =
endif

# Portable AVX2+FMA+BMI2 baseline for x86_64 Linux GNU Release builds (gated by HOST_ARCH so ARM64 never breaks)
ifneq ($(filter x86_64 amd64 AMD64,$(HOST_ARCH)),)
  GNU_LINUX_ARCH ?= -march=x86-64-v3
else
  GNU_LINUX_ARCH ?=
endif

ompi_gnu_linux : FFLAGS = $(strip -O3 $(GNU_LINUX_ARCH) $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics) $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_linux : CFLAGS = $(strip -O3 $(GNU_LINUX_ARCH) $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL)) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_linux : LFLAGSMKL = $(LFLAGSMKL_GNU_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_linux : FCOMPL = $(COMP_FC)
ompi_gnu_linux : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_linux : FOPENMPFLAGS = -fopenmp
ompi_gnu_linux : obj = fds_ompi_gnu_linux
ompi_gnu_linux : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_gnu_linux_native : FFLAGS = -O3 -march=native $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_linux_native : CFLAGS = -O3 -march=native $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_linux_native : LFLAGSMKL = $(LFLAGSMKL_GNU_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_linux_native : FCOMPL = $(COMP_FC)
ompi_gnu_linux_native : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_linux_native : FOPENMPFLAGS = -fopenmp
ompi_gnu_linux_native : obj = fds_ompi_gnu_linux_native
ompi_gnu_linux_native : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_gnu_linux_pgo_gen : FFLAGS = -O3 -march=native $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -fprofile-generate=pgo_data -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_linux_pgo_gen : CFLAGS = -O3 -march=native $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL) -fprofile-generate=pgo_data $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_linux_pgo_gen : LFLAGSMKL = $(LFLAGSMKL_GNU_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_linux_pgo_gen : FCOMPL = $(COMP_FC)
ompi_gnu_linux_pgo_gen : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_linux_pgo_gen : FOPENMPFLAGS = -fopenmp
ompi_gnu_linux_pgo_gen : obj = fds_ompi_gnu_linux_pgo_gen
ompi_gnu_linux_pgo_gen : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_gnu_linux_pgo_use : FFLAGS = -O3 -march=native $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -fprofile-use=pgo_data -fprofile-correction -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_linux_pgo_use : CFLAGS = -O3 -march=native $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL) -fprofile-use=pgo_data -fprofile-correction $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_linux_pgo_use : LFLAGSMKL = $(LFLAGSMKL_GNU_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_linux_pgo_use : FCOMPL = $(COMP_FC)
ompi_gnu_linux_pgo_use : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_linux_pgo_use : FOPENMPFLAGS = -fopenmp
ompi_gnu_linux_pgo_use : obj = fds_ompi_gnu_linux_pgo
ompi_gnu_linux_pgo_use : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_gnu_linux_db : FFLAGS = -O0 -std=f2018 -ggdb -finit-real=snan -finit-integer=-999999 -Wall -Werror -Wunused-parameter -Wcharacter-truncation -Wno-target-lifetime -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow -frecursive -ffpe-summary=none -fall-intrinsics -fbounds-check $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_gnu_linux_db : CFLAGS = -O0 -g -Wall -Wextra $(GNU_C_OMP_DBG) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_linux_db : LFLAGSMKL = $(LFLAGSMKL_GNU_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_gnu_linux_db : FCOMPL = $(COMP_FC)
ompi_gnu_linux_db : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_linux_db : FOPENMPFLAGS = -fopenmp
ompi_gnu_linux_db : obj = fds_ompi_gnu_linux_db
ompi_gnu_linux_db : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_gnu_linux_dv : FFLAGS = -O1 -fbacktrace -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_gnu_linux_dv : CFLAGS = -O1 -g $(GNU_C_OMP_DBG) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_linux_dv : LFLAGSMKL = $(LFLAGSMKL_GNU_OPENMP) $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_gnu_linux_dv : FCOMPL = $(COMP_FC)
ompi_gnu_linux_dv : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_linux_dv : FOPENMPFLAGS = -fopenmp
ompi_gnu_linux_dv : obj = fds_ompi_gnu_linux_dv
ompi_gnu_linux_dv : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

#*** Linux LLVM Flang & NVIDIA HPC SDK (nvfortran) Targets ***

ompi_flang_linux : FFLAGS = -O3 -march=native -cpp $(GITINFO_BASE) -DBUILDDATE_PP=\""$(BUILD_DATE_SAFE)\"" $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_flang_linux : CFLAGS = -O3 -march=native -fopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_flang_linux : LFLAGSMKL = $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_flang_linux : FCOMPL = $(or $(COMP_FC),mpifort)
ompi_flang_linux : CCOMPL = $(or $(COMP_CC),clang)
ompi_flang_linux : FOPENMPFLAGS = -fopenmp
ompi_flang_linux : obj = fds_ompi_flang_linux
ompi_flang_linux : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_nvhpc_linux : FFLAGS = -O3 -fast -Mrecursive -DNONE\(T,E\)=NONE $(GITINFOPGI) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_nvhpc_linux : CFLAGS = -O3 -mp $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_nvhpc_linux : LFLAGSMKL = $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_nvhpc_linux : FCOMPL = $(or $(COMP_FC),mpifort)
ompi_nvhpc_linux : CCOMPL = $(or $(COMP_CC),nvc)
ompi_nvhpc_linux : FOPENMPFLAGS = -mp
ompi_nvhpc_linux : obj = fds_ompi_nvhpc_linux
ompi_nvhpc_linux : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_nvhpc_linux_omp_gpu : FFLAGS = -O3 -fast -Mrecursive -DNONE\(T,E\)=NONE -DWITH_OMP_TARGET $(GITINFOPGI) $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_nvhpc_linux_omp_gpu : CFLAGS = -O3 -mp $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_nvhpc_linux_omp_gpu : LFLAGSMKL = $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_nvhpc_linux_omp_gpu : FCOMPL = $(or $(COMP_FC),mpifort)
ompi_nvhpc_linux_omp_gpu : CCOMPL = $(or $(COMP_CC),nvc)
ompi_nvhpc_linux_omp_gpu : FOPENMPFLAGS = -mp=gpu
ompi_nvhpc_linux_omp_gpu : obj = fds_ompi_nvhpc_linux_omp_gpu
ompi_nvhpc_linux_omp_gpu : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

ompi_amdflang_linux_omp_gpu : FFLAGS = -O3 -march=native -cpp -DWITH_OMP_TARGET $(GITINFO_BASE) -DBUILDDATE_PP=\""$(BUILD_DATE)\"" $(FFLAGSMKL) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_amdflang_linux_omp_gpu : CFLAGS = -O3 -march=native -fopenmp $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_amdflang_linux_omp_gpu : LFLAGSMKL = $(LFLAGS_FFTW) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_amdflang_linux_omp_gpu : FCOMPL = $(or $(COMP_FC),mpifort)
ompi_amdflang_linux_omp_gpu : CCOMPL = $(or $(COMP_CC),amdclang)
ompi_amdflang_linux_omp_gpu : FOPENMPFLAGS = -fopenmp --offload-arch=native
ompi_amdflang_linux_omp_gpu : obj = fds_ompi_amdflang_linux_omp_gpu
ompi_amdflang_linux_omp_gpu : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL)

#*** macOS GNU Compilers (Intel & Apple Silicon ARM64) ***

ompi_gnu_osx : FFLAGS = -O3 $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_osx : CFLAGS = -O3 $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_osx : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_osx : LFLAGS = -static-libgfortran $(QUADMATH_OSX)
ompi_gnu_osx : FCOMPL = $(COMP_FC)
ompi_gnu_osx : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_osx : FOPENMPFLAGS = -fopenmp
ompi_gnu_osx : obj = fds_ompi_gnu_osx
ompi_gnu_osx : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL) $(LFLAGS)

ompi_gnu_osx_db : FFLAGS = -O0 -std=f2018 -ggdb -Wall -Wcharacter-truncation -Wno-target-lifetime -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow -frecursive -ffpe-summary=none -fall-intrinsics $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_gnu_osx_db : CFLAGS = -O0 -g -Wall -Wextra $(GNU_C_OMP_DBG) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_osx_db : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_gnu_osx_db : LFLAGS = -static-libgfortran $(QUADMATH_OSX)
ompi_gnu_osx_db : FCOMPL = $(COMP_FC)
ompi_gnu_osx_db : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_osx_db : FOPENMPFLAGS = -fopenmp
ompi_gnu_osx_db : obj = fds_ompi_gnu_osx_db
ompi_gnu_osx_db : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL) $(LFLAGS)

ompi_gnu_osx_dv : FFLAGS = -O1 -fbacktrace -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_gnu_osx_dv : CFLAGS = -O1 -g $(GNU_C_OMP_DBG) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_osx_dv : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_gnu_osx_dv : LFLAGS = -static-libgfortran $(QUADMATH_OSX)
ompi_gnu_osx_dv : FCOMPL = $(COMP_FC)
ompi_gnu_osx_dv : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_osx_dv : FOPENMPFLAGS = -fopenmp
ompi_gnu_osx_dv : obj = fds_ompi_gnu_osx_dv
ompi_gnu_osx_dv : setup $(obj_c) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(LFLAGSMKL) $(LFLAGS)

ompi_gnu_osx_arm64 : FFLAGS = -O3 -mcpu=native $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics -DWITH_APPLE_SILICON $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_osx_arm64 : CFLAGS = -O3 -mcpu=native $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_osx_arm64 : OBJCFLAGS = -O3 -mcpu=native -fobjc-arc -Wall -Wextra
ompi_gnu_osx_arm64 : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_osx_arm64 : LFLAGS = -static-libgfortran $(QUADMATH_OSX) -framework Accelerate -framework Metal -framework Foundation
ompi_gnu_osx_arm64 : FCOMPL = $(COMP_FC)
ompi_gnu_osx_arm64 : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_osx_arm64 : FOPENMPFLAGS = -fopenmp
ompi_gnu_osx_arm64 : obj = fds_ompi_gnu_osx_arm64
ompi_gnu_osx_arm64 : setup $(obj_c) $(obj_metal) $(OBJ_AMREX_PFFT) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(obj_metal) $(OBJ_AMREX_PFFT) $(LFLAGSMKL) $(LFLAGS)

ompi_gnu_osx_arm64_db : FFLAGS = -O0 -std=f2018 -ggdb -finit-real=snan -finit-integer=-999999 -Wall -Werror -Wunused-parameter -Wcharacter-truncation -Wno-target-lifetime -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow -frecursive -ffpe-summary=none -fall-intrinsics -fbounds-check -DWITH_APPLE_SILICON $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS)
ompi_gnu_osx_arm64_db : CFLAGS = -O0 -g -Wall -Wextra $(GNU_C_OMP_DBG) $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_osx_arm64_db : OBJCFLAGS = -O0 -g -fobjc-arc -Wall -Wextra
ompi_gnu_osx_arm64_db : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AIO)
ompi_gnu_osx_arm64_db : LFLAGS = -static-libgfortran $(QUADMATH_OSX) -framework Accelerate -framework Metal -framework Foundation
ompi_gnu_osx_arm64_db : FCOMPL = $(COMP_FC)
ompi_gnu_osx_arm64_db : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_osx_arm64_db : FOPENMPFLAGS = -fopenmp
ompi_gnu_osx_arm64_db : obj = fds_ompi_gnu_osx_arm64_db
ompi_gnu_osx_arm64_db : setup $(obj_c) $(obj_metal) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(obj_metal) $(LFLAGSMKL) $(LFLAGS)

ompi_gnu_osx_arm64_pgo_gen : FFLAGS = -O3 -mcpu=native $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -fprofile-generate=pgo_data -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics -DWITH_APPLE_SILICON $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_osx_arm64_pgo_gen : CFLAGS = -O3 -mcpu=native $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL) -fprofile-generate=pgo_data $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_osx_arm64_pgo_gen : OBJCFLAGS = -O3 -mcpu=native -fobjc-arc -Wall -Wextra
ompi_gnu_osx_arm64_pgo_gen : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_osx_arm64_pgo_gen : LFLAGS = -static-libgfortran $(QUADMATH_OSX) -framework Accelerate -framework Metal -framework Foundation
ompi_gnu_osx_arm64_pgo_gen : FCOMPL = $(COMP_FC)
ompi_gnu_osx_arm64_pgo_gen : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_osx_arm64_pgo_gen : FOPENMPFLAGS = -fopenmp
ompi_gnu_osx_arm64_pgo_gen : obj = fds_ompi_gnu_osx_arm64_pgo_gen
ompi_gnu_osx_arm64_pgo_gen : setup $(obj_c) $(obj_metal) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(obj_metal) $(LFLAGSMKL) $(LFLAGS)

ompi_gnu_osx_arm64_pgo_use : FFLAGS = -O3 -mcpu=native $(LTO_FLAGS) $(SAFE_GNU_OPT_FLAGS) -funroll-loops -fprofile-use=pgo_data -fprofile-correction -std=f2018 -frecursive -ffpe-summary=none -fall-intrinsics -DWITH_APPLE_SILICON $(GITINFOGNU) $(FFLAGSMKL) $(GFORTRAN_OPTIONS) $(FFLAGS_HYPRE) $(FFLAGS_SUNDIALS) $(FFLAGS_AMREX_PFFT)
ompi_gnu_osx_arm64_pgo_use : CFLAGS = -O3 -mcpu=native $(SAFE_GNU_OPT_FLAGS) $(GNU_C_LTO_OMP_REL) -fprofile-use=pgo_data -fprofile-correction $(CFLAGS_FFTW) $(CFLAGSMKL)
ompi_gnu_osx_arm64_pgo_use : OBJCFLAGS = -O3 -mcpu=native -fobjc-arc -Wall -Wextra
ompi_gnu_osx_arm64_pgo_use : LFLAGSMKL = $(LFLAGSMKL_CUSTOM) $(LFLAGS_FFTW) $(CLT_VERSION) $(LFLAGS_HYPRE) $(LFLAGS_SUNDIALS) $(LFLAGS_AMREX_PFFT) $(LFLAGS_AIO)
ompi_gnu_osx_arm64_pgo_use : LFLAGS = -static-libgfortran $(QUADMATH_OSX) -framework Accelerate -framework Metal -framework Foundation
ompi_gnu_osx_arm64_pgo_use : FCOMPL = $(COMP_FC)
ompi_gnu_osx_arm64_pgo_use : CCOMPL = $(GNU_CC_MATCH)
ompi_gnu_osx_arm64_pgo_use : FOPENMPFLAGS = -fopenmp
ompi_gnu_osx_arm64_pgo_use : obj = fds_ompi_gnu_osx_arm64_pgo
ompi_gnu_osx_arm64_pgo_use : setup $(obj_c) $(obj_metal) $(obj_mpi)
	$(FCOMPL) $(FFLAGS) $(FOPENMPFLAGS) -o $(obj) $(obj_mpi) $(obj_c) $(obj_metal) $(LFLAGSMKL) $(LFLAGS)


# *** Object Dependencies ***

aio.o :
fds_io_uring.o :
fds_fft_backend.o :
fds_cpu_geom_pres.o :
fds_platform_sys.o :
vers.o : .git_hash_stamp
prec.o :
pres_poly_pcg.o : prec.o
imkl.o :
cons.o : prec.o
aio_mod.o : prec.o cons.o
chem.o : cons.o func.o
prop.o : prec.o
devc.o : prec.o
type.o : prec.o cons.o imkl.o pres_poly_pcg.o
data.o : prec.o func.o cons.o prop.o
rcal.o : func.o prec.o cons.o
mesh.o : prec.o type.o
diag.o : prec.o cons.o type.o mesh.o
func.o : prec.o prop.o cons.o type.o mesh.o devc.o
m_apple_gpu.o : prec.o cons.o type.o mesh.o func.o devc.o
m_omp_target_gpu.o : prec.o cons.o type.o mesh.o func.o devc.o m_apple_gpu.o
metal_solver.o metal_geom_pres.o metal_ext_kernels.o : metal_solver_shared.h
m_fds_accel.o : prec.o cons.o type.o mesh.o m_apple_gpu.o
m_mpi_shm.o : prec.o cons.o mesh.o
gsmv.o : prec.o func.o cons.o mesh.o
smvv.o : geom.o prec.o func.o cons.o data.o aio_mod.o
turb.o : prec.o func.o cons.o mesh.o m_apple_gpu.o
soot.o : prec.o mesh.o cons.o func.o turb.o
pois.o : prec.o cons.o
geom.o : gsmv.o func.o prec.o cons.o type.o mesh.o turb.o imkl.o data.o
ccib.o : gsmv.o func.o prec.o cons.o type.o mesh.o turb.o geom.o
radi_fsk_quad.o : prec.o cons.o
radi.o : func.o prec.o cons.o type.o mesh.o rcal.o radi_fsk_quad.o geom.o ccib.o m_apple_gpu.o m_omp_target_gpu.o
part_spray_quad.o : prec.o
part.o : func.o prec.o cons.o type.o mesh.o devc.o data.o geom.o soot.o ccib.o geom_fea.o m_apple_gpu.o part_spray_quad.o
vege.o : func.o prec.o cons.o type.o mesh.o geom.o
ctrl.o : prec.o cons.o type.o mesh.o func.o
hvac.o : func.o prec.o cons.o type.o mesh.o diag.o ctrl.o data.o geom.o
mass.o : func.o prec.o cons.o type.o mesh.o turb.o soot.o geom.o ccib.o m_apple_gpu.o m_omp_target_gpu.o
geom_fea.o : prec.o cons.o prop.o devc.o type.o data.o mesh.o func.o gsmv.o geom.o ccib.o imkl.o pres_poly_pcg.o
wall_foster_impedance.o : prec.o cons.o
wall.o : func.o prec.o cons.o wall_foster_impedance.o type.o mesh.o hvac.o mass.o soot.o geom.o ccib.o geom_fea.o m_apple_gpu.o m_omp_target_gpu.o
fire.o : func.o prec.o cons.o type.o mesh.o diag.o mass.o soot.o radi.o chem.o geom_fea.o m_apple_gpu.o
velo.o : func.o prec.o cons.o type.o mesh.o diag.o turb.o geom.o ccib.o m_apple_gpu.o m_fds_accel.o m_omp_target_gpu.o
pfft_amrex_bridge.o : pfft_amrex_bridge.cpp
	$(CXX_AMREX_PFFT) -O3 -mcpu=native -std=c++20 -fopenmp -Wno-psabi -Wno-deprecated-openmp -I"$(AMREX_FFT_DIR)/include" -I/opt/homebrew/include -I/opt/homebrew/opt/fftw/include -c $< -o $@
pres.o : func.o prec.o cons.o type.o mesh.o diag.o pois.o velo.o geom.o ccib.o imkl.o m_fds_accel.o m_apple_gpu.o pres_poly_pcg.o
pfft_amrex.o : prec.o cons.o type.o mesh.o pois.o pres.o m_fds_accel.o
init.o : func.o prec.o cons.o wall_foster_impedance.o type.o mesh.o diag.o devc.o radi.o pois.o data.o pres.o geom.o geom_fea.o m_fds_accel.o
dump_fast.o : prec.o cons.o type.o mesh.o geom.o
dump.o : vers.o func.o prec.o cons.o type.o mesh.o devc.o smvv.o turb.o data.o radi.o soot.o geom.o ccib.o fire.o vege.o hvac.o geom_fea.o aio_mod.o dump_fast.o
read.o : func.o prec.o cons.o type.o mesh.o devc.o ctrl.o radi.o hvac.o data.o geom.o mass.o soot.o prop.o turb.o
divg.o : func.o prec.o cons.o type.o mesh.o mass.o ccib.o m_apple_gpu.o m_omp_target_gpu.o
main.o : vers.o func.o prec.o cons.o type.o mesh.o diag.o devc.o smvv.o mass.o divg.o velo.o wall.o fire.o radi.o part.o vege.o dump.o read.o init.o pres.o pfft_amrex.o pois.o ctrl.o turb.o hvac.o data.o geom.o ccib.o soot.o prop.o chem.o geom_fea.o m_fds_accel.o m_mpi_shm.o aio_mod.o m_apple_gpu.o m_omp_target_gpu.o

aio.obj :
fds_io_uring.obj :
fds_fft_backend.obj :
fds_cpu_geom_pres.obj :
fds_platform_sys.obj :
vers.obj : .git_hash_stamp
prec.obj :
pres_poly_pcg.obj : prec.obj
imkl.obj :
cons.obj : prec.obj
aio_mod.obj : prec.obj cons.obj
chem.obj : cons.obj func.obj
prop.obj : prec.obj
devc.obj : prec.obj
type.obj : prec.obj cons.obj imkl.obj pres_poly_pcg.obj
data.obj : prec.obj func.obj cons.obj prop.obj
rcal.obj : func.obj prec.obj cons.obj
mesh.obj : prec.obj type.obj
diag.obj : prec.obj cons.obj type.obj mesh.obj
func.obj : prec.obj prop.obj cons.obj type.obj mesh.obj devc.obj
m_apple_gpu.obj : prec.obj cons.obj type.obj mesh.obj func.obj devc.obj
m_omp_target_gpu.obj : prec.obj cons.obj type.obj mesh.obj func.obj devc.obj m_apple_gpu.obj
m_fds_accel.obj : prec.obj cons.obj type.obj mesh.obj m_apple_gpu.obj
m_mpi_shm.obj : prec.obj cons.obj mesh.obj
gsmv.obj : prec.obj func.obj cons.obj mesh.obj
smvv.obj : geom.obj prec.obj func.obj cons.obj data.obj aio_mod.obj
turb.obj : prec.obj func.obj cons.obj mesh.obj m_apple_gpu.obj
soot.obj : prec.obj mesh.obj cons.obj func.obj turb.obj
pois.obj : prec.obj cons.obj
geom.obj : gsmv.obj func.obj prec.obj cons.obj type.obj mesh.obj turb.obj imkl.obj data.obj
ccib.obj : gsmv.obj func.obj prec.obj cons.obj type.obj mesh.obj turb.obj geom.obj
radi_fsk_quad.obj : prec.obj cons.obj
radi.obj : func.obj prec.obj cons.obj type.obj mesh.obj rcal.obj radi_fsk_quad.obj geom.obj ccib.obj m_apple_gpu.obj m_omp_target_gpu.obj
part_spray_quad.obj : prec.obj
part.obj : func.obj prec.obj cons.obj type.obj mesh.obj devc.obj data.obj geom.obj soot.obj ccib.obj geom_fea.obj m_apple_gpu.obj part_spray_quad.obj
vege.obj : func.obj prec.obj cons.obj type.obj mesh.obj geom.obj
ctrl.obj : prec.obj cons.obj type.obj mesh.obj func.obj
hvac.obj : func.obj prec.obj cons.obj type.obj mesh.obj diag.obj ctrl.obj data.obj geom.obj
mass.obj : func.obj prec.obj cons.obj type.obj mesh.obj turb.obj soot.obj geom.obj ccib.obj m_apple_gpu.obj m_omp_target_gpu.obj
geom_fea.obj : prec.obj cons.obj prop.obj devc.obj type.obj data.obj mesh.obj func.obj gsmv.obj geom.obj ccib.obj imkl.obj pres_poly_pcg.obj
wall_foster_impedance.obj : prec.obj cons.obj
wall.obj : func.obj prec.obj cons.obj wall_foster_impedance.obj type.obj mesh.obj hvac.obj mass.obj soot.obj geom.obj ccib.obj geom_fea.obj m_apple_gpu.obj m_omp_target_gpu.obj
fire.obj : func.obj prec.obj cons.obj type.obj mesh.obj diag.obj mass.obj soot.obj radi.obj chem.obj geom_fea.obj m_apple_gpu.obj
velo.obj : func.obj prec.obj cons.obj type.obj mesh.obj diag.obj turb.obj geom.obj ccib.obj m_apple_gpu.obj m_fds_accel.obj m_omp_target_gpu.obj
pres.obj : func.obj prec.obj cons.obj type.obj mesh.obj diag.obj pois.obj velo.obj geom.obj ccib.obj imkl.obj m_fds_accel.obj m_apple_gpu.obj pres_poly_pcg.obj
pfft_amrex.obj : prec.obj cons.obj type.obj mesh.obj pois.obj pres.obj m_fds_accel.obj
init.obj : func.obj prec.obj cons.obj wall_foster_impedance.obj type.obj mesh.obj diag.obj devc.obj radi.obj pois.obj data.obj pres.obj geom.obj geom_fea.obj m_fds_accel.obj
dump_fast.obj : prec.obj cons.obj type.obj mesh.obj geom.obj
dump.obj : vers.obj func.obj prec.obj cons.obj type.obj mesh.obj devc.obj smvv.obj turb.obj data.obj radi.obj soot.obj geom.obj ccib.obj fire.obj vege.obj hvac.obj geom_fea.obj aio_mod.obj dump_fast.obj
read.obj : func.obj prec.obj cons.obj type.obj mesh.obj devc.obj ctrl.obj radi.obj hvac.obj data.obj geom.obj mass.obj soot.obj prop.obj turb.obj
divg.obj : func.obj prec.obj cons.obj type.obj mesh.obj mass.obj ccib.obj m_apple_gpu.obj m_omp_target_gpu.obj
main.obj : vers.obj func.obj prec.obj cons.obj type.obj mesh.obj diag.obj devc.obj smvv.obj mass.obj divg.obj velo.obj wall.obj fire.obj radi.obj part.obj vege.obj dump.obj read.obj init.obj pres.obj pfft_amrex.obj pois.obj ctrl.obj turb.obj hvac.obj data.obj geom.obj ccib.obj soot.obj prop.obj chem.obj geom_fea.obj m_fds_accel.obj m_mpi_shm.obj aio_mod.obj m_apple_gpu.obj m_omp_target_gpu.obj

#*** Clean Target to remove Object and Module files ***

.PHONY : clean
clean:
	-rm -f *.o *.mod *.obj

.PHONY : winclean
winclean:
	-erase *.mod *.obj
