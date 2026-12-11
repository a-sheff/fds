!> \brief Unified Cross-Platform Accelerator, FFT & OS Runtime Dispatch Module
!>
!> Provides a single clean Fortran abstraction layer over:
!>   - O(N log N) FP64 Poisson transforms (FFTW3 / Intel oneMKL FFTW3 C wrapper)
!>     with transparent fallback to Crayfishpak (pois.f90).
!>   - Portable OS runtime helpers (fds_platform_sys.c):
!>       * macOS Apple Silicon OpenMP QoS elevation (pthread_set_qos_class_self_np)
!>       * Linux Transparent Huge Pages madvise(MADV_HUGEPAGE)
!>       * Windows large-page / sequential-scan helpers
!>   - Clean dispatch extension points for future Metal / CUDA / HIP / SYCL backends
!>     without scattering #ifdef guards across FDS solver source files.

MODULE FDS_ACCEL

USE ISO_C_BINDING, ONLY: C_INT, C_DOUBLE, C_SIZE_T, C_PTR, C_LOC
USE ISO_FORTRAN_ENV, ONLY: INT64
USE PRECISION_PARAMETERS, ONLY: EB
IMPLICIT NONE (TYPE,EXTERNAL)

PRIVATE

PUBLIC :: FDS_ACCEL_INIT_RUNTIME, &
          FDS_ACCEL_FINALIZE,     &
          FDS_ACCEL_PIN_OMP_QOS,  &
          FDS_ACCEL_ADVISE_HP,    &
          FDS_ACCEL_H3CZSS,       &
          FDS_ACCEL_FFT_KIND

INTERFACE

   FUNCTION C_FDS_FFT_H3CZSS(SLOT, BDXS, BDXF, BDYS, BDYF, BDZS, BDZF, &
                             LDIMF, MDIMF, F, PERTRB, SAVE_F, H_F)     &
                             BIND(C, NAME='fds_fft_h3czss') RESULT(SOLVED)
      IMPORT :: C_INT, C_DOUBLE
      INTEGER(C_INT), VALUE, INTENT(IN)    :: SLOT, LDIMF, MDIMF
      REAL(C_DOUBLE),        INTENT(IN)    :: BDXS(*), BDXF(*), BDYS(*), BDYF(*), BDZS(*), BDZF(*)
      REAL(C_DOUBLE),        INTENT(INOUT) :: F(*)
      REAL(C_DOUBLE),        INTENT(OUT)   :: PERTRB
      REAL(C_DOUBLE),        INTENT(IN)    :: SAVE_F(*), H_F(*)
      INTEGER(C_INT)                       :: SOLVED
   END FUNCTION C_FDS_FFT_H3CZSS

   FUNCTION C_FDS_FFT_BACKEND_KIND() BIND(C, NAME='fds_fft_backend_kind') RESULT(KIND_ID)
      IMPORT :: C_INT
      INTEGER(C_INT) :: KIND_ID
   END FUNCTION C_FDS_FFT_BACKEND_KIND

   SUBROUTINE C_FDS_FFT_FINALIZE(MY_RANK) BIND(C, NAME='fds_fft_finalize')
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE, INTENT(IN) :: MY_RANK
   END SUBROUTINE C_FDS_FFT_FINALIZE

   SUBROUTINE C_FDS_SYS_PIN_THREAD_QOS() BIND(C, NAME='fds_sys_pin_thread_qos')
   END SUBROUTINE C_FDS_SYS_PIN_THREAD_QOS

   SUBROUTINE C_FDS_SYS_ADVISE_HUGEPAGES(PTR, NBYTES) BIND(C, NAME='fds_sys_advise_hugepages')
      IMPORT :: C_PTR, C_SIZE_T
      TYPE(C_PTR),      VALUE, INTENT(IN) :: PTR
      INTEGER(C_SIZE_T), VALUE, INTENT(IN) :: NBYTES
   END SUBROUTINE C_FDS_SYS_ADVISE_HUGEPAGES

   SUBROUTINE C_FDS_SYS_LOG_TOPOLOGY(MY_RANK, FFT_KIND) BIND(C, NAME='fds_sys_log_topology')
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE, INTENT(IN) :: MY_RANK, FFT_KIND
   END SUBROUTINE C_FDS_SYS_LOG_TOPOLOGY

END INTERFACE

CONTAINS

!> \brief Elevate OpenMP worker thread QoS on macOS (safe no-op on Linux/Windows)
SUBROUTINE FDS_ACCEL_PIN_OMP_QOS()
!$OMP PARALLEL
CALL C_FDS_SYS_PIN_THREAD_QOS()
!$OMP END PARALLEL
END SUBROUTINE FDS_ACCEL_PIN_OMP_QOS

!> \brief Initialize platform runtime hints (QoS + topology log)
SUBROUTINE FDS_ACCEL_INIT_RUNTIME(MY_RANK)
INTEGER, INTENT(IN) :: MY_RANK
INTEGER(C_INT) :: FFT_KIND

CALL FDS_ACCEL_PIN_OMP_QOS()
FFT_KIND = C_FDS_FFT_BACKEND_KIND()
CALL C_FDS_SYS_LOG_TOPOLOGY(INT(MY_RANK, C_INT), FFT_KIND)
END SUBROUTINE FDS_ACCEL_INIT_RUNTIME

!> \brief Query active FFT Poisson backend (0=Crayfishpak, 1=FFTW3, 2=oneMKL-FFTW3)
FUNCTION FDS_ACCEL_FFT_KIND() RESULT(KIND_ID)
INTEGER :: KIND_ID
KIND_ID = INT(C_FDS_FFT_BACKEND_KIND())
END FUNCTION FDS_ACCEL_FFT_KIND

!> \brief Request Linux Transparent Huge Pages for a contiguous REAL(EB) 3D array
SUBROUTINE FDS_ACCEL_ADVISE_HP(ARR)
REAL(EB), TARGET, CONTIGUOUS, INTENT(IN) :: ARR(:,:,:)
INTEGER(C_SIZE_T) :: NBYTES
IF (SIZE(ARR) <= 0) RETURN
NBYTES = INT(SIZE(ARR, KIND=INT64), C_SIZE_T) * INT(STORAGE_SIZE(ARR) / 8, C_SIZE_T)
CALL C_FDS_SYS_ADVISE_HUGEPAGES(C_LOC(ARR(LBOUND(ARR,1), LBOUND(ARR,2), LBOUND(ARR,3))), NBYTES)
END SUBROUTINE FDS_ACCEL_ADVISE_HP

!> \brief Dispatch H3CZSS Poisson solve to O(N log N) FP64 FFTW3/oneMKL backend.
!> Returns .TRUE. if solved; .FALSE. indicates caller should run Crayfishpak H3CZSS.
LOGICAL FUNCTION FDS_ACCEL_H3CZSS(NM, BDXS, BDXF, BDYS, BDYF, BDZS, BDZF, &
                                  LDIMF, MDIMF, F, PERTRB, SAVE1, H) RESULT(SOLVED)
INTEGER,  INTENT(IN)    :: NM, LDIMF, MDIMF
REAL(EB), INTENT(IN)    :: BDXS(MDIMF,*), BDXF(MDIMF,*), BDYS(LDIMF,*), BDYF(LDIMF,*), BDZS(LDIMF,*), BDZF(LDIMF,*)
REAL(EB), INTENT(INOUT) :: F(LDIMF,MDIMF,*)
REAL(EB), INTENT(OUT)   :: PERTRB
REAL(EB), INTENT(IN)    :: SAVE1(-3:*), H(0:*)
INTEGER(C_INT) :: RC

SOLVED = .FALSE.
IF (C_DOUBLE == EB) THEN
   RC = C_FDS_FFT_H3CZSS(INT(NM, C_INT), BDXS, BDXF, BDYS, BDYF, BDZS, BDZF, &
                         INT(LDIMF, C_INT), INT(MDIMF, C_INT), F, PERTRB, SAVE1, H)
   SOLVED = (RC /= 0_C_INT)
ENDIF
END FUNCTION FDS_ACCEL_H3CZSS

!> \brief Release cached FFTW plans and optionally export wisdom on rank 0
SUBROUTINE FDS_ACCEL_FINALIZE(MY_RANK)
INTEGER, INTENT(IN) :: MY_RANK
CALL C_FDS_FFT_FINALIZE(INT(MY_RANK, C_INT))
END SUBROUTINE FDS_ACCEL_FINALIZE

END MODULE FDS_ACCEL
