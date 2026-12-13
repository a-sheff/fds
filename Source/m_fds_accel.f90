!> \brief O(N log N) FP64 FFTW3 / oneMKL Poisson Solver Dispatch Module
!>
!> Provides a Fortran ISO_C_BINDING interface to Source/fds_fft_backend.c for
!> exact FP64 Fishpak H3CZSS (IGRID=2) replacement via native FFTW3 (-DWITH_FFTW3)
!> or Intel oneMKL's FFTW3 C interface (-DWITH_MKL), with transparent fallback
!> to Crayfishpak (Source/pois.f90) when neither backend is enabled.

MODULE FDS_ACCEL

USE ISO_C_BINDING, ONLY: C_INT, C_DOUBLE
USE PRECISION_PARAMETERS, ONLY: EB
IMPLICIT NONE (TYPE,EXTERNAL)

PRIVATE

PUBLIC :: FDS_ACCEL_H3CZSS,   &
          FDS_ACCEL_FFT_KIND, &
          FDS_ACCEL_FINALIZE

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

END INTERFACE

CONTAINS

!> \brief Query active FFT Poisson backend (0=Crayfishpak, 1=FFTW3, 2=oneMKL-FFTW3)
FUNCTION FDS_ACCEL_FFT_KIND() RESULT(KIND_ID)
INTEGER :: KIND_ID
KIND_ID = INT(C_FDS_FFT_BACKEND_KIND())
END FUNCTION FDS_ACCEL_FFT_KIND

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
