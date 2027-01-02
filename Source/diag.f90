!> \brief Numerical stability, mesh quality, and actionable practitioner diagnostics

MODULE FDS_DIAGNOSTICS

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE TYPES
USE MESH_VARIABLES
USE MPI_F08
USE, INTRINSIC :: ISO_FORTRAN_ENV, ONLY: INT64

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

! Named diagnostic thresholds with physical/numerical rationale

REAL(EB), PARAMETER :: AR_NOTE_THRESHOLD = 2.0_EB            !< Cell aspect ratio threshold for pre-run note
REAL(EB), PARAMETER :: AR_WARN_THRESHOLD = 4.0_EB            !< Cell aspect ratio threshold matching CFL_VELOCITY_NORM=1 switch
REAL(EB), PARAMETER :: SEAM_RATIO_THRESHOLD = 2.05_EB        !< Adjacent mesh cell-size jump ratio above standard 2:1 refinement
REAL(EB), PARAMETER :: FINE_DX_VN_THRESHOLD = 0.01_EB        !< Cell size (m) below which disabling CHECK_VN is hazardous
REAL(EB), PARAMETER :: OPEN_BACKFLOW_VEL_LIMIT = 25._EB      !< OPEN face normal inflow speed (m/s) indicating backflow runaway
REAL(EB), PARAMETER :: OPEN_BACKFLOW_CFL_FAC = 0.9_EB        !< Fraction of CFL_MAX at reversing OPEN face indicating oscillation
REAL(EB), PARAMETER :: HVAC_OVERPRESSURE_LIMIT = 5.E4_EB     !< HVAC node pressure magnitude (Pa) indicating unbounded buildup
REAL(EB), PARAMETER :: REALIZ_TOL = 1.E-12_EB                !< Tolerance for identifying out-of-bounds species mass fractions
REAL(EB), PARAMETER :: DIAG_SAFE_BIG = 1.E100_EB             !< Safe magnitude clamp preventing FP64 overflow under FPE traps
REAL(EB), PARAMETER :: DIAG_SCORE_CAP = 1.E9_EB              !< Finite instability score cap strictly below NON_FINITE tier
REAL(EB), PARAMETER :: DIAG_SCORE_CLIP = 1.E10_EB            !< Density-clipping score tier strictly below NON_FINITE tier
REAL(EB), PARAMETER :: DIAG_SCORE_NONFINITE = 1.E12_EB       !< Highest-priority score tier for NaN/Inf detection
INTEGER,  PARAMETER :: OPEN_BACKFLOW_CONSEC_LIMIT = 3        !< Consecutive reversing high-CFL steps before OPEN backflow warning
INTEGER,  PARAMETER :: PRES_NONCONV_WARN_1 = 5               !< First consecutive non-converged step milestone for pressure warning
INTEGER,  PARAMETER :: PRES_NONCONV_WARN_2 = 50              !< Second consecutive non-converged step milestone for pressure warning
INTEGER,  PARAMETER :: PRES_NONCONV_WARN_3 = 500             !< Third consecutive non-converged step milestone for pressure warning
INTEGER,  PARAMETER :: FFT_MAX_PRIME = 5                     !< Max prime factor for fast radix-2/3/5 FFT Poisson solves
INTEGER,  PARAMETER :: MAX_PRERUN_MESH_REPORTS = 8           !< Cap per-mesh pre-run lines to keep large multi-mesh logs concise
INTEGER,  PARAMETER :: DIAG_LINE_LEN = 256                   !< Fixed character width for MPI-safe formatted diagnostic lines
INTEGER,  PARAMETER :: DIAG_MAX_LINES = 8                    !< Maximum formatted lines in a structured diagnostic report block
INTEGER,  PARAMETER :: DIAG_MPI_TAG = 9301                   !< Dedicated MPI tag for diagnostic report gathering
INTEGER,  PARAMETER :: DIAG_MAX_HVAC_NETS = 128              !< Maximum HVAC networks tracked for throttled warnings

! Non-finite (NaN/Inf) trap state (used by abort scan and Wave 2 CHECK_STABILITY hook)

LOGICAL :: DIAG_NAN_FOUND = .FALSE.
INTEGER :: DIAG_NAN_MESH = 0, DIAG_NAN_I = 0, DIAG_NAN_J = 0, DIAG_NAN_K = 0
CHARACTER(16) :: DIAG_NAN_VAR = 'null'

! Deduplication guards and O(1) runtime diagnostic accumulators

LOGICAL :: DIAG_INSTABILITY_REPORTED = .FALSE.
LOGICAL :: DIAG_REALIZ_REPORTED = .FALSE.
INTEGER :: DIAG_PRES_NONCONV_CONSEC = 0, DIAG_PRES_NONCONV_TOTAL = 0, DIAG_PRES_PEAK_ITER = 0

! Per-mesh OPEN-boundary backflow tracker (lazy-allocated on first Wave 2 pres.f90 call)

INTEGER, ALLOCATABLE, DIMENSION(:) :: DIAG_OPEN_CONSEC, DIAG_OPEN_LAST_CYC
LOGICAL, ALLOCATABLE, DIMENSION(:) :: DIAG_OPEN_WARNED

! Per-network HVAC diagnostic throttle flags (Wave 2 hvac.f90 hooks)

LOGICAL :: DIAG_HVAC_NONCONV_WARNED(DIAG_MAX_HVAC_NETS) = .FALSE.
LOGICAL :: DIAG_HVAC_OVERPRES_WARNED(DIAG_MAX_HVAC_NETS) = .FALSE.

PUBLIC :: DIAG_LARGEST_PRIME_FACTOR,       &
          DIAG_NEAREST_SMOOTH_235,         &
          DIAG_CHECK_PRE_RUN,              &
          DIAG_RESET_NONFINITE,            &
          DIAG_RECORD_NONFINITE,           &
          DIAG_HAS_NONFINITE,              &
          DIAG_REPORT_INSTABILITY,         &
          DIAG_TRACK_PRESSURE_CONVERGENCE, &
          DIAG_REPORT_REALIZABILITY,       &
          DIAG_TRACK_OPEN_BACKFLOW,        &
          DIAG_REPORT_HVAC_SINGULAR,       &
          DIAG_REPORT_HVAC_NONCONV,        &
          DIAG_REPORT_HVAC_OVERPRESSURE,   &
          DIAG_GET_PRES_STATS,             &
          DIAG_RESET_REPORT_GUARDS

CONTAINS


!> \brief Return the largest prime factor of a positive integer N
!> \param N Integer dimension to factor

PURE INTEGER FUNCTION DIAG_LARGEST_PRIME_FACTOR(N) RESULT(P_MAX)

INTEGER, INTENT(IN) :: N
INTEGER :: REM, F

P_MAX = 1
IF (N <= 1) RETURN

REM = N
DO WHILE (MOD(REM,2) == 0)
   P_MAX = 2
   REM = REM / 2
ENDDO

F = 3
FACTOR_LOOP: DO WHILE (F <= REM / F)
   DO WHILE (MOD(REM,F) == 0)
      P_MAX = F
      REM = REM / F
   ENDDO
   F = F + 2
ENDDO FACTOR_LOOP

IF (REM > 1) P_MAX = MAX(P_MAX, REM)

END FUNCTION DIAG_LARGEST_PRIME_FACTOR


!> \brief Return the nearest 2-3-5-smooth integer (>= 2) to N
!> \param N Target mesh axis cell count

PURE INTEGER FUNCTION DIAG_NEAREST_SMOOTH_235(N) RESULT(N_BEST)

INTEGER, INTENT(IN) :: N
INTEGER(INT64) :: N64, LIM, P2, P23, CAND, BEST_VAL, BEST_DIST, DIST

IF (N <= 2) THEN
   N_BEST = 2
   RETURN
ENDIF

IF (DIAG_LARGEST_PRIME_FACTOR(N) <= FFT_MAX_PRIME) THEN
   N_BEST = N
   RETURN
ENDIF

N64 = INT(N, INT64)
LIM = MIN(2_INT64 * N64, INT(HUGE(1), INT64))
BEST_VAL = 2_INT64
BEST_DIST = ABS(N64 - BEST_VAL)

P2 = 1_INT64
POW2_LOOP: DO WHILE (P2 <= LIM)
   P23 = P2
   POW3_LOOP: DO WHILE (P23 <= LIM)
      CAND = P23
      POW5_LOOP: DO WHILE (CAND <= LIM)
         IF (CAND >= 2_INT64) THEN
            DIST = ABS(CAND - N64)
            IF (DIST < BEST_DIST) THEN
               BEST_DIST = DIST
               BEST_VAL = CAND
            ELSEIF (DIST == BEST_DIST) THEN
               ! Prefer even, slightly larger resolution on exact distance ties
               IF (MOD(CAND,2_INT64) == 0_INT64 .AND. MOD(BEST_VAL,2_INT64) /= 0_INT64) THEN
                  BEST_VAL = CAND
               ELSEIF (MOD(CAND,2_INT64) == MOD(BEST_VAL,2_INT64) .AND. CAND > BEST_VAL) THEN
                  BEST_VAL = CAND
               ENDIF
            ENDIF
         ENDIF
         IF (CAND > LIM / 5_INT64) EXIT POW5_LOOP
         CAND = CAND * 5_INT64
      ENDDO POW5_LOOP
      IF (P23 > LIM / 3_INT64) EXIT POW3_LOOP
      P23 = P23 * 3_INT64
   ENDDO POW3_LOOP
   IF (P2 > LIM / 2_INT64) EXIT POW2_LOOP
   P2 = P2 * 2_INT64
ENDDO POW2_LOOP

N_BEST = INT(BEST_VAL)

END FUNCTION DIAG_NEAREST_SMOOTH_235


!> \brief Clamp a finite real to [-LIM, LIM], returning 0 for NaN or Inf without trapping
!> \param X Input value
!> \param LIM Positive magnitude bound

PURE REAL(EB) FUNCTION SAFE_CLAMP_FINITE(X,LIM) RESULT(Y)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: X,LIM

IF (IEEE_IS_FINITE(X)) THEN
   Y = MAX(-LIM, MIN(LIM, X))
ELSE
   Y = 0._EB
ENDIF

END FUNCTION SAFE_CLAMP_FINITE


!> \brief Overflow-safe 2-point average that preserves any non-finite input without trapping
!> \param A First value
!> \param B Second value

PURE REAL(EB) FUNCTION SAFE_AVG2(A,B) RESULT(AVG)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: A,B

IF (.NOT.IEEE_IS_FINITE(A)) THEN
   AVG = A
ELSEIF (.NOT.IEEE_IS_FINITE(B)) THEN
   AVG = B
ELSE
   AVG = 0.5_EB*A + 0.5_EB*B
ENDIF

END FUNCTION SAFE_AVG2


!> \brief Scale-safe 3-component Euclidean norm that cannot overflow or trap on huge/NaN inputs
!> \param A First component
!> \param B Second component
!> \param C Third component

PURE REAL(EB) FUNCTION SAFE_NORM3(A,B,C) RESULT(NORM_OUT)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: A,B,C
REAL(EB) :: AA,BB,CC,SMAX,RA,RB,RC

IF (.NOT.IEEE_IS_FINITE(A) .OR. .NOT.IEEE_IS_FINITE(B) .OR. .NOT.IEEE_IS_FINITE(C)) THEN
   NORM_OUT = 0._EB
   RETURN
ENDIF

AA = ABS(A)
BB = ABS(B)
CC = ABS(C)
SMAX = MAX(AA,BB,CC)

IF (SMAX <= TWO_EPSILON_EB) THEN
   NORM_OUT = 0._EB
ELSEIF (SMAX > 0.5_EB*HUGE(1._EB)) THEN
   NORM_OUT = SMAX
ELSE
   RA = AA / SMAX
   RB = BB / SMAX
   RC = CC / SMAX
   NORM_OUT = SMAX * SQRT(RA*RA + RB*RB + RC*RC)
ENDIF

END FUNCTION SAFE_NORM3


!> \brief Format a real number in fixed-point notation without trapping on NaN or Inf
!> \param VAL Value to format
!> \param STR Output string

SUBROUTINE FMT_FIXED_SAFE(VAL,STR)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: VAL
CHARACTER(*), INTENT(OUT) :: STR

STR = ' '
IF (.NOT.IEEE_IS_FINITE(VAL)) THEN
   STR = 'NaN/Inf'
ELSEIF (ABS(VAL) >= 1.E6_EB) THEN
   WRITE(STR,'(ES11.3)') VAL
ELSE
   WRITE(STR,'(F9.3)') VAL
ENDIF

END SUBROUTINE FMT_FIXED_SAFE


!> \brief Format a real number in scientific notation without trapping on NaN or Inf
!> \param VAL Value to format
!> \param STR Output string

SUBROUTINE FMT_EXP_SAFE(VAL,STR)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: VAL
CHARACTER(*), INTENT(OUT) :: STR

STR = ' '
IF (.NOT.IEEE_IS_FINITE(VAL)) THEN
   STR = 'NaN/Inf'
ELSE
   WRITE(STR,'(ES10.2)') VAL
ENDIF

END SUBROUTINE FMT_EXP_SAFE


!> \brief Emit formatted diagnostic lines to LU_ERR and, if open on rank 0, LU_OUTPUT
!> \param LINES Array of formatted diagnostic lines
!> \param N_LINES Number of valid lines in LINES

SUBROUTINE WRITE_DIAG_BLOCK(LINES,N_LINES)

CHARACTER(DIAG_LINE_LEN), INTENT(IN) :: LINES(:)
INTEGER, INTENT(IN) :: N_LINES
INTEGER :: L

IF (N_LINES <= 0) RETURN

WRITE(LU_ERR,'(A)') ''
DO L=1,N_LINES
   WRITE(LU_ERR,'(A)') TRIM(LINES(L))
ENDDO

IF (MY_RANK == 0 .AND. OUT_FILE_OPENED) THEN
   WRITE(LU_OUTPUT,'(A)') ''
   DO L=1,N_LINES
      WRITE(LU_OUTPUT,'(A)') TRIM(LINES(L))
   ENDDO
ENDIF

END SUBROUTINE WRITE_DIAG_BLOCK


!> \brief Copy a string into a fixed-length destination without truncation warnings
!> \param SRC Source string
!> \param DST Destination string

SUBROUTINE COPY_STR_SAFE(SRC,DST)

CHARACTER(*), INTENT(IN) :: SRC
CHARACTER(*), INTENT(OUT) :: DST
INTEGER :: NCOPY

DST = ' '
NCOPY = MIN(LEN_TRIM(SRC), LEN(DST))
IF (NCOPY > 0) DST(1:NCOPY) = SRC(1:NCOPY)

END SUBROUTINE COPY_STR_SAFE


!> \brief Compute active-dimension cell aspect ratio at (I,J,K), ignoring degenerate 1-cell axes
!> \param M Pointer to mesh
!> \param I Cell x-index
!> \param J Cell y-index
!> \param K Cell z-index
!> \param AR_OUT Active cell aspect ratio

SUBROUTINE COMPUTE_CELL_ACTIVE_AR(M,I,J,K,AR_OUT)

TYPE(MESH_TYPE), POINTER, INTENT(IN) :: M
INTEGER, INTENT(IN) :: I,J,K
REAL(EB), INTENT(OUT) :: AR_OUT
REAL(EB) :: HMIN,HMAX,DXL,DYL,DZL
INTEGER :: NACT

HMIN = HUGE(1._EB)
HMAX = 0._EB
NACT = 0

IF (M%IBAR > 1) THEN
   DXL = M%DX(I)
   HMIN = MIN(HMIN, DXL)
   HMAX = MAX(HMAX, DXL)
   NACT = NACT + 1
ENDIF

IF (.NOT.TWO_D .AND. M%JBAR > 1) THEN
   DYL = M%DY(J)
   HMIN = MIN(HMIN, DYL)
   HMAX = MAX(HMAX, DYL)
   NACT = NACT + 1
ENDIF

IF (M%KBAR > 1) THEN
   DZL = M%DZ(K)
   HMIN = MIN(HMIN, DZL)
   HMAX = MAX(HMAX, DZL)
   NACT = NACT + 1
ENDIF

IF (NACT >= 2 .AND. HMIN > TWO_EPSILON_EB) THEN
   AR_OUT = HMAX / HMIN
ELSE
   AR_OUT = 1._EB
ENDIF

END SUBROUTINE COMPUTE_CELL_ACTIVE_AR


!> \brief Pre-run advisor for mesh aspect ratio, 2-3-5 FFT factorability, seams, and CFL/VN setup

SUBROUTINE DIAG_CHECK_PRE_RUN()

TYPE(MESH_TYPE), POINTER :: M,M_NBR
INTEGER :: NM,I,J,K,N,NOM,IERR,P_I,P_J,P_K,P_MAX,I_OPT,J_OPT,K_OPT
INTEGER :: N_AR_WARN,N_AR_NOTE,N_FFT_NOTE,N_SEAM_NOTE
INTEGER(INT64) :: CELLS_OLD,CELLS_NEW
REAL(EB) :: AR_LOC,AR_BEST,DX_BEST,DY_BEST,DZ_BEST,MIN_DX_LOC,GLOBAL_MIN_DX
REAL(EB) :: CS1,CS2,SEAM_RATIO,PCT_DELTA
REAL(EB), ALLOCATABLE, DIMENSION(:,:) :: MESH_METRICS_LOC,MESH_METRICS_GLB
CHARACTER(DIAG_LINE_LEN) :: LINES(2)
CHARACTER(LABEL_LENGTH) :: MNAME,MNAME2

IF (NMESHES <= 0 .OR. TGA_SURF_INDEX > 0) RETURN

ALLOCATE(MESH_METRICS_LOC(5,NMESHES))
ALLOCATE(MESH_METRICS_GLB(5,NMESHES))
MESH_METRICS_LOC = 0._EB
MESH_METRICS_GLB = 0._EB

! Each rank computes exact active-dimension aspect ratio and min cell spacing on its owned meshes

LOCAL_MESH_LOOP: DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   IF (NM < 1 .OR. NM > NMESHES) CYCLE LOCAL_MESH_LOOP
   M => MESHES(NM)
   AR_BEST = 1._EB
   DX_BEST = M%DXI
   DY_BEST = M%DETA
   DZ_BEST = M%DZETA
   MIN_DX_LOC = HUGE(1._EB)

   IF (ALLOCATED(M%DX) .AND. ALLOCATED(M%DY) .AND. ALLOCATED(M%DZ)) THEN
      DO K=1,M%KBAR
         DO J=1,M%JBAR
            DO I=1,M%IBAR
               CALL COMPUTE_CELL_ACTIVE_AR(M,I,J,K,AR_LOC)
               IF (AR_LOC > AR_BEST) THEN
                  AR_BEST = AR_LOC
                  DX_BEST = M%DX(I)
                  DY_BEST = M%DY(J)
                  DZ_BEST = M%DZ(K)
               ENDIF
            ENDDO
         ENDDO
      ENDDO
      IF (M%IBAR > 1) MIN_DX_LOC = MIN(MIN_DX_LOC, M%DXMIN)
      IF (.NOT.TWO_D .AND. M%JBAR > 1) MIN_DX_LOC = MIN(MIN_DX_LOC, M%DYMIN)
      IF (M%KBAR > 1) MIN_DX_LOC = MIN(MIN_DX_LOC, M%DZMIN)
   ELSE
      IF (M%IBAR > 1) MIN_DX_LOC = MIN(MIN_DX_LOC, M%DXI)
      IF (.NOT.TWO_D .AND. M%JBAR > 1) MIN_DX_LOC = MIN(MIN_DX_LOC, M%DETA)
      IF (M%KBAR > 1) MIN_DX_LOC = MIN(MIN_DX_LOC, M%DZETA)
   ENDIF

   IF (MIN_DX_LOC > 1.E20_EB) MIN_DX_LOC = M%CELL_SIZE

   MESH_METRICS_LOC(1,NM) = AR_BEST
   MESH_METRICS_LOC(2,NM) = DX_BEST
   MESH_METRICS_LOC(3,NM) = DY_BEST
   MESH_METRICS_LOC(4,NM) = DZ_BEST
   MESH_METRICS_LOC(5,NM) = MIN_DX_LOC
ENDDO LOCAL_MESH_LOOP

IF (N_MPI_PROCESSES > 1) THEN
   CALL MPI_REDUCE(MESH_METRICS_LOC,MESH_METRICS_GLB,5*NMESHES,MPI_DOUBLE_PRECISION,MPI_SUM,0,MPI_COMM_WORLD,IERR)
ELSE
   MESH_METRICS_GLB = MESH_METRICS_LOC
ENDIF

IF (MY_RANK == 0) THEN

   N_AR_WARN   = 0
   N_AR_NOTE   = 0
   N_FFT_NOTE  = 0
   N_SEAM_NOTE = 0
   GLOBAL_MIN_DX = HUGE(1._EB)

   ! 1. Mesh aspect ratio checks (WARNING only if > 4.0, NOTE if 2.0 < AR <= 4.0)

   AR_CHECK_LOOP: DO NM=1,NMESHES
      AR_BEST = MESH_METRICS_GLB(1,NM)
      DX_BEST = MESH_METRICS_GLB(2,NM)
      DY_BEST = MESH_METRICS_GLB(3,NM)
      DZ_BEST = MESH_METRICS_GLB(4,NM)
      IF (MESH_METRICS_GLB(5,NM) > TWO_EPSILON_EB) GLOBAL_MIN_DX = MIN(GLOBAL_MIN_DX, MESH_METRICS_GLB(5,NM))

      CALL COPY_STR_SAFE(MESH_NAME(NM), MNAME)

      IF (AR_BEST > AR_WARN_THRESHOLD) THEN
         N_AR_WARN = N_AR_WARN + 1
         IF (N_AR_WARN <= MAX_PRERUN_MESH_REPORTS) THEN
            WRITE(LINES(1),'(A,I0,A,A,A,F6.2,A,F7.4,A,F7.4,A,F7.4,A)') &
               'WARNING: [FDS-DIAG:MESH_AR] Mesh ',NM,' (',TRIM(MNAME),') high cell aspect ratio AR=', &
               AR_BEST,' (DX=',DX_BEST,', DY=',DY_BEST,', DZ=',DZ_BEST,' m).'
            IF (CFL_VELOCITY_NORM_USER_SPECIFIED) THEN
               WRITE(LINES(2),'(A,I0,A)') &
                  '         [FDS-DIAG:HINT] Reduce cell stretching (target AR <= 2.0); user set CFL_VELOCITY_NORM=', &
                  CFL_VELOCITY_NORM,' (CFL_VELOCITY_NORM=1 recommended for high AR).'
            ELSE
               WRITE(LINES(2),'(A)') &
                  '         [FDS-DIAG:HINT] Reduce cell stretching (target AR <= 2.0); '// &
                  'FDS auto-enabled CFL_VELOCITY_NORM=1 above AR=4.0.'
            ENDIF
            CALL WRITE_DIAG_BLOCK(LINES,2)
         ENDIF
      ELSEIF (AR_BEST > AR_NOTE_THRESHOLD) THEN
         N_AR_NOTE = N_AR_NOTE + 1
         IF (N_AR_NOTE <= MAX_PRERUN_MESH_REPORTS) THEN
            WRITE(LINES(1),'(A,I0,A,A,A,F6.2,A,F7.4,A,F7.4,A,F7.4,A)') &
               'NOTE: [FDS-DIAG:MESH_AR] Mesh ',NM,' (',TRIM(MNAME),') elevated cell aspect ratio AR=', &
               AR_BEST,' (DX=',DX_BEST,', DY=',DY_BEST,', DZ=',DZ_BEST,' m).'
            WRITE(LINES(2),'(A)') &
               '      [FDS-DIAG:HINT] Keep cell aspect ratio <= 2.0 near plumes/jets to reduce numerical diffusion '// &
               'and CFL time-step penalties.'
            CALL WRITE_DIAG_BLOCK(LINES,2)
         ENDIF
      ENDIF
   ENDDO AR_CHECK_LOOP

   IF (N_AR_WARN > MAX_PRERUN_MESH_REPORTS) THEN
      WRITE(LINES(1),'(A,I0,A)') 'WARNING: [FDS-DIAG:MESH_AR] ',N_AR_WARN - MAX_PRERUN_MESH_REPORTS, &
         ' additional mesh(es) also exceed cell aspect ratio AR > 4.0.'
      CALL WRITE_DIAG_BLOCK(LINES,1)
   ENDIF
   IF (N_AR_NOTE > MAX_PRERUN_MESH_REPORTS) THEN
      WRITE(LINES(1),'(A,I0,A)') 'NOTE: [FDS-DIAG:MESH_AR] ',N_AR_NOTE - MAX_PRERUN_MESH_REPORTS, &
         ' additional mesh(es) also have cell aspect ratio 2.0 < AR <= 4.0.'
      CALL WRITE_DIAG_BLOCK(LINES,1)
   ENDIF

   ! 2. Non-2-3-5 FFT factorability advisor (strictly NOTE:, never WARNING:)

   IF ((PRES_FLAG == FFT_FLAG .OR. PRES_FLAG == PFFT_FLAG) .AND. .NOT.FREEZE_VELOCITY .AND. .NOT.SOLID_PHASE_ONLY) THEN
      FFT_CHECK_LOOP: DO NM=1,NMESHES
         M => MESHES(NM)
         P_I = 1
         P_J = 1
         P_K = 1
         I_OPT = M%IBAR
         J_OPT = M%JBAR
         K_OPT = M%KBAR

         IF (M%IBAR > 1) THEN
            P_I = DIAG_LARGEST_PRIME_FACTOR(M%IBAR)
            IF (P_I > FFT_MAX_PRIME) I_OPT = DIAG_NEAREST_SMOOTH_235(M%IBAR)
         ENDIF
         IF (.NOT.TWO_D .AND. M%JBAR > 1) THEN
            P_J = DIAG_LARGEST_PRIME_FACTOR(M%JBAR)
            IF (P_J > FFT_MAX_PRIME) J_OPT = DIAG_NEAREST_SMOOTH_235(M%JBAR)
         ENDIF
         IF (M%KBAR > 1) THEN
            P_K = DIAG_LARGEST_PRIME_FACTOR(M%KBAR)
            IF (P_K > FFT_MAX_PRIME) K_OPT = DIAG_NEAREST_SMOOTH_235(M%KBAR)
         ENDIF

         P_MAX = MAX(P_I, P_J, P_K)
         IF (P_MAX > FFT_MAX_PRIME) THEN
            N_FFT_NOTE = N_FFT_NOTE + 1
            IF (N_FFT_NOTE <= MAX_PRERUN_MESH_REPORTS) THEN
               CALL COPY_STR_SAFE(MESH_NAME(NM), MNAME)
               CELLS_OLD = INT(M%IBAR,INT64) * INT(M%JBAR,INT64) * INT(M%KBAR,INT64)
               CELLS_NEW = INT(I_OPT,INT64)  * INT(J_OPT,INT64)  * INT(K_OPT,INT64)
               PCT_DELTA = 100._EB * REAL(CELLS_NEW - CELLS_OLD, EB) / REAL(MAX(CELLS_OLD,1_INT64), EB)
               WRITE(LINES(1),'(A,I0,A,A,A,I0,A,I0,A,I0,A,I0,A)') &
                  'NOTE: [FDS-DIAG:FFT_GRID] Mesh ',NM,' (',TRIM(MNAME),') IJK=(',M%IBAR,',',M%JBAR,',',M%KBAR, &
                  ') has prime factor ',P_MAX,' > 5 for FFT Poisson solver.'
               WRITE(LINES(2),'(A,I0,A,I0,A,I0,A,SP,F6.1,SS,A)') &
                  '      [FDS-DIAG:HINT] Nearest 2-3-5-smooth IJK=(',I_OPT,',',J_OPT,',',K_OPT,') (', &
                  PCT_DELTA,'% cells) improves FFT Poisson speed and SIMD radix efficiency.'
               CALL WRITE_DIAG_BLOCK(LINES,2)
            ENDIF
         ENDIF
      ENDDO FFT_CHECK_LOOP

      IF (N_FFT_NOTE > MAX_PRERUN_MESH_REPORTS) THEN
         WRITE(LINES(1),'(A,I0,A)') 'NOTE: [FDS-DIAG:FFT_GRID] ',N_FFT_NOTE - MAX_PRERUN_MESH_REPORTS, &
            ' additional mesh(es) also have non-2-3-5 FFT IJK dimensions.'
         CALL WRITE_DIAG_BLOCK(LINES,1)
      ENDIF
   ENDIF

   ! 3. Multi-mesh seam resolution jump check (strictly NOTE:)

   IF (NMESHES > 1) THEN
      SEAM_MESH_LOOP: DO NM=1,NMESHES
         M => MESHES(NM)
         IF (.NOT.ALLOCATED(M%NEIGHBORING_MESH)) CYCLE SEAM_MESH_LOOP
         CS1 = M%CELL_SIZE
         IF (CS1 <= TWO_EPSILON_EB) CYCLE SEAM_MESH_LOOP
         DO N=1,M%N_NEIGHBORING_MESHES
            NOM = M%NEIGHBORING_MESH(N)
            IF (NOM <= NM .OR. NOM > NMESHES) CYCLE
            M_NBR => MESHES(NOM)
            CS2 = M_NBR%CELL_SIZE
            IF (CS2 <= TWO_EPSILON_EB) CYCLE
            SEAM_RATIO = MAX(CS1,CS2) / MIN(CS1,CS2)
            IF (SEAM_RATIO > SEAM_RATIO_THRESHOLD) THEN
               N_SEAM_NOTE = N_SEAM_NOTE + 1
               IF (N_SEAM_NOTE <= MAX_PRERUN_MESH_REPORTS) THEN
                  CALL COPY_STR_SAFE(MESH_NAME(NM),  MNAME)
                  CALL COPY_STR_SAFE(MESH_NAME(NOM), MNAME2)
                  WRITE(LINES(1),'(A,I0,A,A,A,I0,A,A,A,F5.2,A)') &
                     'NOTE: [FDS-DIAG:MESH_SEAM] Mesh ',NM,' (',TRIM(MNAME),') <-> Mesh ',NOM,' (',TRIM(MNAME2), &
                     ') interface cell-size ratio=',SEAM_RATIO,' (> 2.0).'
                  WRITE(LINES(2),'(A)') &
                     '      [FDS-DIAG:HINT] Prefer 1:1 or 2:1 integer cell alignment across mesh seams, or raise '// &
                     'MAX_PRESSURE_ITERATIONS / tighten VELOCITY_TOLERANCE.'
                  CALL WRITE_DIAG_BLOCK(LINES,2)
               ENDIF
            ENDIF
         ENDDO
      ENDDO SEAM_MESH_LOOP
   ENDIF

   ! 4. CFL / VN setup hints (strictly NOTE:, emitted only for non-default risky combinations)

   IF (CFL_MAX > 1.0_EB + 1.E-6_EB) THEN
      WRITE(LINES(1),'(A,F6.2,A)') &
         'NOTE: [FDS-DIAG:CFL_SETUP] User-specified CFL_MAX=',CFL_MAX,' exceeds 1.00 explicit RK2 stability bound.'
      WRITE(LINES(2),'(A)') &
         '      [FDS-DIAG:HINT] Keep CFL_MAX <= 1.0 (default 1.0; use 0.5-0.8 for stiff jets or strong buoyancy).'
      CALL WRITE_DIAG_BLOCK(LINES,2)
   ENDIF

   IF (.NOT.CHECK_VN .AND. GLOBAL_MIN_DX < FINE_DX_VN_THRESHOLD .AND. .NOT.SOLID_PHASE_ONLY .AND. .NOT.FREEZE_VELOCITY) THEN
      WRITE(LINES(1),'(A,F7.4,A)') &
         'NOTE: [FDS-DIAG:VN_SETUP] CHECK_VN=.FALSE. on a fine grid (min cell spacing=',GLOBAL_MIN_DX,' m < 0.01 m).'
      WRITE(LINES(2),'(A)') &
         '      [FDS-DIAG:HINT] Enable CHECK_VN=.TRUE. on sub-centimeter meshes to prevent diffusive Von Neumann instability.'
      CALL WRITE_DIAG_BLOCK(LINES,2)
   ENDIF

ENDIF

DEALLOCATE(MESH_METRICS_LOC,MESH_METRICS_GLB)

END SUBROUTINE DIAG_CHECK_PRE_RUN


!> \brief Reset per-step non-finite tracker state before velocity stability checks

SUBROUTINE DIAG_RESET_NONFINITE()

!$OMP CRITICAL (FDS_DIAG_NAN)
DIAG_NAN_FOUND = .FALSE.
DIAG_NAN_MESH  = 0
DIAG_NAN_I     = 0
DIAG_NAN_J     = 0
DIAG_NAN_K     = 0
DIAG_NAN_VAR   = 'null'
!$OMP END CRITICAL (FDS_DIAG_NAN)

END SUBROUTINE DIAG_RESET_NONFINITE


!> \brief Thread-safe hook to record first NaN/Inf cell and trigger INSTABILITY_STOP
!> \param NM Mesh number
!> \param I Cell x-index
!> \param J Cell y-index
!> \param K Cell z-index
!> \param VAR_NAME Offending field name (e.g. 'US', 'DS', 'RHOS', 'TMP')

SUBROUTINE DIAG_RECORD_NONFINITE(NM,I,J,K,VAR_NAME)

INTEGER, INTENT(IN) :: NM,I,J,K
CHARACTER(*), INTENT(IN) :: VAR_NAME

!$OMP CRITICAL (FDS_DIAG_NAN)
IF (.NOT.DIAG_NAN_FOUND) THEN
   DIAG_NAN_FOUND = .TRUE.
   DIAG_NAN_MESH  = NM
   DIAG_NAN_I     = I
   DIAG_NAN_J     = J
   DIAG_NAN_K     = K
   CALL COPY_STR_SAFE(VAR_NAME, DIAG_NAN_VAR)
ENDIF
STOP_STATUS = INSTABILITY_STOP
!$OMP END CRITICAL (FDS_DIAG_NAN)

END SUBROUTINE DIAG_RECORD_NONFINITE


!> \brief Return .TRUE. if a non-finite value has been recorded on this MPI rank

LOGICAL FUNCTION DIAG_HAS_NONFINITE()

DIAG_HAS_NONFINITE = DIAG_NAN_FOUND

END FUNCTION DIAG_HAS_NONFINITE


!> \brief Cold-path scan of owned mesh fields for first non-finite (NaN/Inf) value on abort
!> \param NM Mesh number
!> \param I_BAD First non-finite cell x-index
!> \param J_BAD First non-finite cell y-index
!> \param K_BAD First non-finite cell z-index
!> \param VAR_BAD Name of offending variable
!> \param FOUND_BAD .TRUE. if a non-finite entry was detected

SUBROUTINE SCAN_MESH_NONFINITE(NM,I_BAD,J_BAD,K_BAD,VAR_BAD,FOUND_BAD)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
INTEGER, INTENT(IN) :: NM
INTEGER, INTENT(OUT) :: I_BAD,J_BAD,K_BAD
CHARACTER(16), INTENT(OUT) :: VAR_BAD
LOGICAL, INTENT(OUT) :: FOUND_BAD
TYPE(MESH_TYPE), POINTER :: M
INTEGER :: I,J,K

I_BAD = 0
J_BAD = 0
K_BAD = 0
VAR_BAD = 'null'
FOUND_BAD = .FALSE.

IF (NM < 1 .OR. NM > NMESHES) RETURN
M => MESHES(NM)
IF (.NOT.ALLOCATED(M%CELL_INDEX) .OR. .NOT.ALLOCATED(M%CELL)) RETURN

SCAN_K_LOOP: DO K=1,M%KBAR
   DO J=1,M%JBAR
      DO I=1,M%IBAR
         IF (M%CELL(M%CELL_INDEX(I,J,K))%SOLID) CYCLE
         IF (ALLOCATED(M%US)) THEN
            IF (.NOT.IEEE_IS_FINITE(M%US(I,J,K)) .OR. .NOT.IEEE_IS_FINITE(M%US(I-1,J,K))) THEN
               I_BAD = I ; J_BAD = J ; K_BAD = K ; VAR_BAD = 'US' ; FOUND_BAD = .TRUE.
               EXIT SCAN_K_LOOP
            ENDIF
         ENDIF
         IF (ALLOCATED(M%VS)) THEN
            IF (.NOT.IEEE_IS_FINITE(M%VS(I,J,K)) .OR. .NOT.IEEE_IS_FINITE(M%VS(I,J-1,K))) THEN
               I_BAD = I ; J_BAD = J ; K_BAD = K ; VAR_BAD = 'VS' ; FOUND_BAD = .TRUE.
               EXIT SCAN_K_LOOP
            ENDIF
         ENDIF
         IF (ALLOCATED(M%WS)) THEN
            IF (.NOT.IEEE_IS_FINITE(M%WS(I,J,K)) .OR. .NOT.IEEE_IS_FINITE(M%WS(I,J,K-1))) THEN
               I_BAD = I ; J_BAD = J ; K_BAD = K ; VAR_BAD = 'WS' ; FOUND_BAD = .TRUE.
               EXIT SCAN_K_LOOP
            ENDIF
         ENDIF
         IF (ALLOCATED(M%DS)) THEN
            IF (.NOT.IEEE_IS_FINITE(M%DS(I,J,K))) THEN
               I_BAD = I ; J_BAD = J ; K_BAD = K ; VAR_BAD = 'DS' ; FOUND_BAD = .TRUE.
               EXIT SCAN_K_LOOP
            ENDIF
         ENDIF
         IF (ALLOCATED(M%RHOS)) THEN
            IF (.NOT.IEEE_IS_FINITE(M%RHOS(I,J,K))) THEN
               I_BAD = I ; J_BAD = J ; K_BAD = K ; VAR_BAD = 'RHOS' ; FOUND_BAD = .TRUE.
               EXIT SCAN_K_LOOP
            ENDIF
         ENDIF
         IF (ALLOCATED(M%TMP)) THEN
            IF (.NOT.IEEE_IS_FINITE(M%TMP(I,J,K))) THEN
               I_BAD = I ; J_BAD = J ; K_BAD = K ; VAR_BAD = 'TMP' ; FOUND_BAD = .TRUE.
               EXIT SCAN_K_LOOP
            ENDIF
         ENDIF
         IF (ALLOCATED(M%H)) THEN
            IF (.NOT.IEEE_IS_FINITE(M%H(I,J,K))) THEN
               I_BAD = I ; J_BAD = J ; K_BAD = K ; VAR_BAD = 'H' ; FOUND_BAD = .TRUE.
               EXIT SCAN_K_LOOP
            ENDIF
         ENDIF
      ENDDO
   ENDDO
ENDDO SCAN_K_LOOP

END SUBROUTINE SCAN_MESH_NONFINITE


!> \brief Classify physical and boundary context at cell (I_IN,J_IN,K_IN) on mesh NM
!> \param NM Mesh number
!> \param I_IN Cell x-index
!> \param J_IN Cell y-index
!> \param K_IN Cell z-index
!> \param CTX_CODE Short context classifier token
!> \param CTX_DETAIL Human-readable boundary/zone/AR detail string
!> \param AR_LOC Active cell aspect ratio at (I_IN,J_IN,K_IN)
!> \param NOM_OUT Adjacent mesh number if MESH_SEAM, else 0

SUBROUTINE CLASSIFY_CELL_CONTEXT(NM,I_IN,J_IN,K_IN,CTX_CODE,CTX_DETAIL,AR_LOC,NOM_OUT)

INTEGER, INTENT(IN) :: NM,I_IN,J_IN,K_IN
CHARACTER(32), INTENT(OUT) :: CTX_CODE
CHARACTER(128), INTENT(OUT) :: CTX_DETAIL
REAL(EB), INTENT(OUT) :: AR_LOC
INTEGER, INTENT(OUT) :: NOM_OUT

TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(SURFACE_TYPE), POINTER :: SF
INTEGER :: IC,IW,IOR,N_WALL_TOT,IV,IZ,PASS,II,JJ,KK,DI,DJ,DK,NB_DIR,BEST_PRIO,NOM_CAND
CHARACTER(LABEL_LENGTH) :: ENT_ID

CTX_CODE   = 'INTERIOR'
CTX_DETAIL = 'Interior gas cell'
AR_LOC     = 1._EB
NOM_OUT    = 0
BEST_PRIO  = 0

IF (NM < 1 .OR. NM > NMESHES) RETURN
M => MESHES(NM)
IF (I_IN < 1 .OR. I_IN > M%IBAR .OR. J_IN < 1 .OR. J_IN > M%JBAR .OR. K_IN < 1 .OR. K_IN > M%KBAR) RETURN

IF (ALLOCATED(M%DX) .AND. ALLOCATED(M%DY) .AND. ALLOCATED(M%DZ)) THEN
   CALL COMPUTE_CELL_ACTIVE_AR(M,I_IN,J_IN,K_IN,AR_LOC)
ENDIF

N_WALL_TOT = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS

! Pass 1 inspects all 6 faces of (I_IN,J_IN,K_IN) by priority (OPEN > MESH_SEAM > HVAC > ACTIVE_SURF).
! Pass 2 inspects immediate neighbor gas cells for OPEN/MESH_SEAM when Pass 1 found no boundary face.

IF (ALLOCATED(M%CELL_INDEX) .AND. ALLOCATED(M%CELL) .AND. ALLOCATED(M%WALL)) THEN
   PASS_LOOP: DO PASS=1,2
      NEIGHBOR_LOOP: DO NB_DIR=0,6
         IF (PASS == 1 .AND. NB_DIR > 0) EXIT NEIGHBOR_LOOP
         IF (PASS == 2 .AND. NB_DIR == 0) CYCLE NEIGHBOR_LOOP
         DI = 0 ; DJ = 0 ; DK = 0
         SELECT CASE(NB_DIR)
            CASE(1) ; DI = -1
            CASE(2) ; DI =  1
            CASE(3) ; DJ = -1
            CASE(4) ; DJ =  1
            CASE(5) ; DK = -1
            CASE(6) ; DK =  1
         END SELECT
         II = I_IN + DI
         JJ = J_IN + DJ
         KK = K_IN + DK
         IF (II < 1 .OR. II > M%IBAR .OR. JJ < 1 .OR. JJ > M%JBAR .OR. KK < 1 .OR. KK > M%KBAR) CYCLE NEIGHBOR_LOOP
         IC = M%CELL_INDEX(II,JJ,KK)
         IF (M%CELL(IC)%SOLID) CYCLE NEIGHBOR_LOOP

         IOR_LOOP: DO IOR=-3,3
            IF (IOR == 0) CYCLE IOR_LOOP
            IW = M%CELL(IC)%WALL_INDEX(IOR)
            IF (IW <= 0 .OR. IW > N_WALL_TOT) CYCLE IOR_LOOP
            WC => M%WALL(IW)

            IF (WC%BOUNDARY_TYPE == OPEN_BOUNDARY .AND. BEST_PRIO < 4) THEN
               BEST_PRIO = 4
               CTX_CODE = 'OPEN_BOUNDARY'
               NOM_OUT  = 0
               ENT_ID   = 'OPEN'
               IV = WC%VENT_INDEX
               IF (IV > 0 .AND. IV <= M%N_VENT .AND. ALLOCATED(M%VENTS)) THEN
                  IF (TRIM(M%VENTS(IV)%ID) /= 'null') CALL COPY_STR_SAFE(M%VENTS(IV)%ID, ENT_ID)
               ENDIF
               WRITE(CTX_DETAIL,'(A,A,A,F5.2,A)') "OPEN_BOUNDARY (VENT='",TRIM(ENT_ID),"', local cell AR=",AR_LOC,')'
            ELSEIF (WC%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY .AND. BEST_PRIO < 3) THEN
               BEST_PRIO = 3
               CTX_CODE  = 'MESH_SEAM'
               NOM_CAND  = 0
               IF (IW <= M%N_EXTERNAL_WALL_CELLS .AND. ALLOCATED(M%EXTERNAL_WALL)) THEN
                  NOM_CAND = M%EXTERNAL_WALL(IW)%NOM
               ENDIF
               NOM_OUT = NOM_CAND
               IF (NOM_OUT > 0) THEN
                  WRITE(CTX_DETAIL,'(A,I0,A,I0,A,F5.2,A)') &
                     'MESH_SEAM (Mesh ',NM,' <-> Mesh ',NOM_OUT,', local cell AR=',AR_LOC,')'
               ELSE
                  WRITE(CTX_DETAIL,'(A,F5.2,A)') 'MESH_SEAM (interpolated boundary, local cell AR=',AR_LOC,')'
               ENDIF
            ELSEIF (PASS == 1 .AND. WC%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
               IV = WC%VENT_INDEX
               IF (IV > 0 .AND. IV <= M%N_VENT .AND. ALLOCATED(M%VENTS)) THEN
                  IF (M%VENTS(IV)%NODE_INDEX > 0 .AND. BEST_PRIO < 2) THEN
                     BEST_PRIO = 2
                     CTX_CODE  = 'HVAC_VENT'
                     NOM_OUT   = 0
                     CALL COPY_STR_SAFE(M%VENTS(IV)%ID, ENT_ID)
                     WRITE(CTX_DETAIL,'(A,A,A,F5.2,A)') "HVAC_VENT (VENT='",TRIM(ENT_ID),"', local cell AR=",AR_LOC,')'
                  ENDIF
               ENDIF
               IF (BEST_PRIO < 1 .AND. WC%SURF_INDEX > 0 .AND. WC%SURF_INDEX <= N_SURF .AND. ALLOCATED(SURFACE)) THEN
                  SF => SURFACE(WC%SURF_INDEX)
                  IF (SF%HRRPUA > TWO_EPSILON_EB .OR. SF%MLRPUA > TWO_EPSILON_EB .OR. &
                      ABS(SF%VEL) > 1.E-6_EB .OR. ABS(SF%VOLUME_FLOW) > 1.E-6_EB .OR. &
                      ABS(SF%MASS_FLUX_TOTAL) > 1.E-6_EB) THEN
                     BEST_PRIO = 1
                     CTX_CODE  = 'BURNING_OR_FLOW_SURF'
                     NOM_OUT   = 0
                     CALL COPY_STR_SAFE(SF%ID, ENT_ID)
                     WRITE(CTX_DETAIL,'(A,A,A,F5.2,A)') &
                        "ACTIVE_SOLID_SURF (SURF='",TRIM(ENT_ID),"', local cell AR=",AR_LOC,')'
                  ENDIF
               ENDIF
            ENDIF
         ENDDO IOR_LOOP
      ENDDO NEIGHBOR_LOOP
      IF (BEST_PRIO > 0) RETURN
   ENDDO PASS_LOOP
ENDIF

IF (AR_LOC > AR_NOTE_THRESHOLD) THEN
   CTX_CODE = 'HIGH_ASPECT_RATIO'
   WRITE(CTX_DETAIL,'(A,F6.2,A)') 'HIGH_ASPECT_RATIO (local cell AR=',AR_LOC,')'
   RETURN
ENDIF

IF (ALLOCATED(M%PRESSURE_ZONE)) THEN
   IZ = M%PRESSURE_ZONE(I_IN,J_IN,K_IN)
   IF (IZ > 0 .AND. IZ <= N_ZONE .AND. ALLOCATED(P_ZONE)) THEN
      CTX_CODE = 'PRESSURE_ZONE'
      CALL COPY_STR_SAFE(P_ZONE(IZ)%ID, ENT_ID)
      WRITE(CTX_DETAIL,'(A,A,A,F5.2,A)') "PRESSURE_ZONE (ZONE='",TRIM(ENT_ID),"', local cell AR=",AR_LOC,')'
      RETURN
   ENDIF
ENDIF

WRITE(CTX_DETAIL,'(A,F5.2,A)') 'INTERIOR (local cell AR=',AR_LOC,')'

END SUBROUTINE CLASSIFY_CELL_CONTEXT


!> \brief Gather and emit localized, actionable diagnostic report on INSTABILITY_STOP
!> \param T_CUR Current simulation time (s)
!> \param DT_CUR Current time step (s)
!> \param DT_NEW_ARR Array of per-mesh proposed new time steps (s)

SUBROUTINE DIAG_REPORT_INSTABILITY(T_CUR,DT_CUR,DT_NEW_ARR)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: T_CUR,DT_CUR
REAL(EB), INTENT(IN) :: DT_NEW_ARR(:)

TYPE(MESH_TYPE), POINTER :: M
INTEGER :: NM,NM_BEST,I_LOC,J_LOC,K_LOC,I_BAD,J_BAD,K_BAD,NOM_ADJ,IERR,CAND_RANK,WINNER_RANK,N_LINES
INTEGER :: II,JJ,KK,BEST_TRIG
LOGICAL :: FOUND_BAD,DIV_DOMINATED,USE_PRED,DT_COLLAPSED,DT_NEW_FINITE,IS_CLIP
REAL(EB) :: LOCAL_SCORE,GLOBAL_MAX_SCORE,SCORE_NM,DT_NEW_LOC,CFL_LOC,VN_LOC,PART_CFL_LOC,DT_SAFE,DT_LIM
REAL(EB) :: U_LOC,V_LOC,W_LOC,TMP_C,RHO_LOC,DIV_LOC,Q_KW,VEL_ERR_LOC,AR_LOC,X_LOC,Y_LOC,Z_LOC
REAL(EB) :: UODX,VODY,WODZ,ADV_TERM,DIV_TERM,UMAG,UVW_BEST,UVW_CELL
REAL(EB) :: DT_CFL,DT_VN,DT_PART,R_CFL,R_VN,R_PART,CFL_MAX_SAFE,VN_MAX_SAFE,PART_MAX_SAFE
CHARACTER(16) :: VAR_BAD,S_U,S_V,S_W,S_T,S_RHO,S_DIV,S_Q,S_DT,S_DTN,S_DTI,S_CFL,S_VN,S_VERR,S_UMAG
CHARACTER(32) :: TRIG_NAME,CTX_CODE
CHARACTER(128) :: CTX_DETAIL
CHARACTER(DIAG_LINE_LEN) :: LINES(DIAG_MAX_LINES),HINT_STR
CHARACTER(LABEL_LENGTH) :: MNAME
TYPE(MPI_STATUS) :: MPSTAT

! Trigger codes in priority order: 5=NON_FINITE, 4=DENSITY_CLIP, 3=VN, 2=PARTICLE_CFL, 1=CFL

IF (DIAG_INSTABILITY_REPORTED) RETURN
DIAG_INSTABILITY_REPORTED = .TRUE.

LOCAL_SCORE = -1._EB
NM_BEST     = 0
BEST_TRIG   = 1
I_LOC       = 1
J_LOC       = 1
K_LOC       = 1
VAR_BAD     = 'null'
FOUND_BAD   = .FALSE.
DT_SAFE     = MAX(0._EB, SAFE_CLAMP_FINITE(DT_CUR, DIAG_SAFE_BIG))
DT_LIM      = MAX(0._EB, SAFE_CLAMP_FINITE(DT_INITIAL, DIAG_SAFE_BIG)) * &
              MAX(0._EB, SAFE_CLAMP_FINITE(LIMITING_DT_RATIO, DIAG_SAFE_BIG))
CFL_MAX_SAFE  = MAX(SAFE_CLAMP_FINITE(CFL_MAX, DIAG_SAFE_BIG), 1.E-12_EB)
VN_MAX_SAFE   = MAX(SAFE_CLAMP_FINITE(VN_MAX, DIAG_SAFE_BIG), 1.E-12_EB)
PART_MAX_SAFE = MAX(SAFE_CLAMP_FINITE(PARTICLE_CFL_MAX, DIAG_SAFE_BIG), 1.E-12_EB)

! Step 1: Identify worst offending owned mesh and trigger cause on this MPI rank

OWNED_MESH_LOOP: DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   IF (NM < 1 .OR. NM > NMESHES) CYCLE OWNED_MESH_LOOP
   M => MESHES(NM)

   DT_NEW_LOC = DT_CUR
   IF (NM <= SIZE(DT_NEW_ARR)) DT_NEW_LOC = DT_NEW_ARR(NM)
   DT_NEW_FINITE = IEEE_IS_FINITE(DT_NEW_LOC)
   DT_COLLAPSED  = .FALSE.
   IF (DT_NEW_FINITE) THEN
      IF (DT_NEW_LOC < DT_LIM) DT_COLLAPSED = .TRUE.
   ENDIF

   ! Check explicit Wave 2 NaN trap first, then run cold-path non-finite scan on aborting mesh
   IF (DIAG_NAN_FOUND .AND. DIAG_NAN_MESH == NM) THEN
      SCORE_NM = DIAG_SCORE_NONFINITE
      IF (SCORE_NM > LOCAL_SCORE) THEN
         LOCAL_SCORE = SCORE_NM
         NM_BEST     = NM
         BEST_TRIG   = 5
         I_LOC       = DIAG_NAN_I
         J_LOC       = DIAG_NAN_J
         K_LOC       = DIAG_NAN_K
         VAR_BAD     = DIAG_NAN_VAR
      ENDIF
      CYCLE OWNED_MESH_LOOP
   ENDIF

   IF (DT_COLLAPSED .OR. .NOT.DT_NEW_FINITE .OR. .NOT.IEEE_IS_FINITE(M%CFL) .OR. .NOT.IEEE_IS_FINITE(M%VN)) THEN
      CALL SCAN_MESH_NONFINITE(NM,I_BAD,J_BAD,K_BAD,VAR_BAD,FOUND_BAD)
      IF (FOUND_BAD) THEN
         SCORE_NM = DIAG_SCORE_NONFINITE
         IF (SCORE_NM > LOCAL_SCORE) THEN
            LOCAL_SCORE = SCORE_NM
            NM_BEST     = NM
            BEST_TRIG   = 5
            I_LOC       = I_BAD
            J_LOC       = J_BAD
            K_LOC       = K_BAD
         ENDIF
         CYCLE OWNED_MESH_LOOP
      ENDIF
   ENDIF

   CFL_LOC = MAX(0._EB, SAFE_CLAMP_FINITE(M%CFL, DIAG_SAFE_BIG))
   VN_LOC  = MAX(0._EB, SAFE_CLAMP_FINITE(M%VN,  DIAG_SAFE_BIG))
   PART_CFL_LOC = MIN(DIAG_SAFE_BIG, DT_SAFE * MAX(0._EB, SAFE_CLAMP_FINITE(M%PART_UVWMAX, DIAG_SAFE_BIG)))

   R_CFL  = MIN(DIAG_SCORE_CAP, CFL_LOC / CFL_MAX_SAFE)
   R_VN   = MIN(DIAG_SCORE_CAP, VN_LOC  / VN_MAX_SAFE)
   R_PART = MIN(DIAG_SCORE_CAP, PART_CFL_LOC / PART_MAX_SAFE)

   IS_CLIP = ((M%CLIP_RHOMIN .OR. M%CLIP_RHOMAX) .AND. M%DT_RESTRICT_COUNT > 0)
   IF (IS_CLIP) THEN
      SCORE_NM = DIAG_SCORE_CLIP + MIN(1.E8_EB, MAX(R_CFL, R_VN, R_PART))
   ELSE
      SCORE_NM = MAX(R_CFL, R_VN, R_PART)
      IF (DT_COLLAPSED) SCORE_NM = MIN(DIAG_SCORE_CAP, SCORE_NM + 1.E6_EB)
   ENDIF

   IF (SCORE_NM > LOCAL_SCORE) THEN
      LOCAL_SCORE = SCORE_NM
      NM_BEST     = NM

      ! Classify trigger by comparing limiting DT components
      IF (IS_CLIP) THEN
         BEST_TRIG = 4
         I_LOC = M%ICFL ; J_LOC = M%JCFL ; K_LOC = M%KCFL
      ELSE
         DT_CFL  = DT_SAFE * CFL_MAX_SAFE / MAX(CFL_LOC, 1.E-15_EB)
         DT_VN   = DIAG_SAFE_BIG
         IF (CHECK_VN .AND. VN_LOC > 1.E-15_EB) DT_VN = DT_SAFE * VN_MAX_SAFE / VN_LOC
         DT_PART = DIAG_SAFE_BIG
         IF (PART_CFL_LOC > 1.E-15_EB) DT_PART = DT_SAFE * PART_MAX_SAFE / PART_CFL_LOC

         IF (CHECK_VN .AND. DT_VN <= DT_CFL .AND. DT_VN <= DT_PART .AND. M%I_VN > 0) THEN
            BEST_TRIG = 3
            I_LOC = M%I_VN ; J_LOC = M%J_VN ; K_LOC = M%K_VN
         ELSEIF (DT_PART < DT_CFL .AND. DT_PART < DT_VN) THEN
            BEST_TRIG = 2
            I_LOC = M%ICFL ; J_LOC = M%JCFL ; K_LOC = M%KCFL
         ELSE
            BEST_TRIG = 1
            I_LOC = M%ICFL ; J_LOC = M%JCFL ; K_LOC = M%KCFL
         ENDIF
      ENDIF
   ENDIF
ENDDO OWNED_MESH_LOOP

! Step 2: Select single global winner rank across MPI without deadlock

IF (N_MPI_PROCESSES > 1) THEN
   CALL MPI_ALLREDUCE(LOCAL_SCORE,GLOBAL_MAX_SCORE,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,IERR)
   IF (LOCAL_SCORE >= GLOBAL_MAX_SCORE - 1.E-12_EB*MAX(1._EB,ABS(GLOBAL_MAX_SCORE)) .AND. NM_BEST > 0) THEN
      CAND_RANK = MY_RANK
   ELSE
      CAND_RANK = N_MPI_PROCESSES
   ENDIF
   CALL MPI_ALLREDUCE(CAND_RANK,WINNER_RANK,1,MPI_INTEGER,MPI_MIN,MPI_COMM_WORLD,IERR)
   IF (WINNER_RANK >= N_MPI_PROCESSES) WINNER_RANK = 0
ELSE
   WINNER_RANK = 0
ENDIF

! Step 3: Winner rank extracts safe state snapshot, classifies context, and formats report

LINES   = ' '
N_LINES = 0

WINNER_IF: IF (MY_RANK == WINNER_RANK) THEN
   IF (NM_BEST < 1 .OR. NM_BEST > NMESHES) NM_BEST = MAX(1, LOWER_MESH_INDEX)
   M => MESHES(NM_BEST)

   ! Fallback localization if ICFL/I_VN was unset (e.g., density clipping set CFL=HUGE)
   IF (I_LOC < 1 .OR. I_LOC > M%IBAR .OR. J_LOC < 1 .OR. J_LOC > M%JBAR .OR. K_LOC < 1 .OR. K_LOC > M%KBAR) THEN
      I_LOC = MAX(1, MIN(M%IBAR, 1))
      J_LOC = MAX(1, MIN(M%JBAR, 1))
      K_LOC = MAX(1, MIN(M%KBAR, 1))
      UVW_BEST = -1._EB
      IF (ALLOCATED(M%US) .AND. ALLOCATED(M%VS) .AND. ALLOCATED(M%WS) .AND. ALLOCATED(M%CELL_INDEX)) THEN
         DO KK=1,M%KBAR
            DO JJ=1,M%JBAR
               DO II=1,M%IBAR
                  IF (M%CELL(M%CELL_INDEX(II,JJ,KK))%SOLID) CYCLE
                  IF (IEEE_IS_FINITE(M%US(II,JJ,KK)) .AND. IEEE_IS_FINITE(M%VS(II,JJ,KK)) .AND. &
                      IEEE_IS_FINITE(M%WS(II,JJ,KK))) THEN
                     UVW_CELL = ABS(SAFE_CLAMP_FINITE(M%US(II,JJ,KK),DIAG_SAFE_BIG)) * &
                                ABS(SAFE_CLAMP_FINITE(M%RDX(II),DIAG_SAFE_BIG)) + &
                                ABS(SAFE_CLAMP_FINITE(M%VS(II,JJ,KK),DIAG_SAFE_BIG)) * &
                                ABS(SAFE_CLAMP_FINITE(M%RDY(JJ),DIAG_SAFE_BIG)) + &
                                ABS(SAFE_CLAMP_FINITE(M%WS(II,JJ,KK),DIAG_SAFE_BIG)) * &
                                ABS(SAFE_CLAMP_FINITE(M%RDZ(KK),DIAG_SAFE_BIG))
                     IF (UVW_CELL > UVW_BEST) THEN
                        UVW_BEST = UVW_CELL
                        I_LOC = II ; J_LOC = JJ ; K_LOC = KK
                     ENDIF
                  ENDIF
               ENDDO
            ENDDO
         ENDDO
      ENDIF
   ENDIF

   X_LOC = M%XC(I_LOC)
   Y_LOC = M%YC(J_LOC)
   Z_LOC = M%ZC(K_LOC)

   USE_PRED = PREDICTOR .AND. ALLOCATED(M%US) .AND. ALLOCATED(M%VS) .AND. ALLOCATED(M%WS)
   U_LOC = 0._EB ; V_LOC = 0._EB ; W_LOC = 0._EB
   DIV_LOC = 0._EB ; RHO_LOC = 0._EB ; TMP_C = 0._EB ; Q_KW = 0._EB
   DIV_DOMINATED = .FALSE.

   IF (USE_PRED) THEN
      U_LOC = SAFE_AVG2(M%US(I_LOC-1,J_LOC,K_LOC), M%US(I_LOC,J_LOC,K_LOC))
      V_LOC = SAFE_AVG2(M%VS(I_LOC,J_LOC-1,K_LOC), M%VS(I_LOC,J_LOC,K_LOC))
      W_LOC = SAFE_AVG2(M%WS(I_LOC,J_LOC,K_LOC-1), M%WS(I_LOC,J_LOC,K_LOC))
      IF (ALLOCATED(M%DS)) DIV_LOC = M%DS(I_LOC,J_LOC,K_LOC)
      IF (ALLOCATED(M%RHOS)) RHO_LOC = M%RHOS(I_LOC,J_LOC,K_LOC)
   ELSE
      IF (ALLOCATED(M%U)) U_LOC = SAFE_AVG2(M%U(I_LOC-1,J_LOC,K_LOC), M%U(I_LOC,J_LOC,K_LOC))
      IF (ALLOCATED(M%V)) V_LOC = SAFE_AVG2(M%V(I_LOC,J_LOC-1,K_LOC), M%V(I_LOC,J_LOC,K_LOC))
      IF (ALLOCATED(M%W)) W_LOC = SAFE_AVG2(M%W(I_LOC,J_LOC,K_LOC-1), M%W(I_LOC,J_LOC,K_LOC))
      IF (ALLOCATED(M%D)) DIV_LOC = M%D(I_LOC,J_LOC,K_LOC)
      IF (ALLOCATED(M%RHO)) RHO_LOC = M%RHO(I_LOC,J_LOC,K_LOC)
   ENDIF

   IF (ALLOCATED(M%TMP)) THEN
      IF (IEEE_IS_FINITE(M%TMP(I_LOC,J_LOC,K_LOC))) THEN
         TMP_C = M%TMP(I_LOC,J_LOC,K_LOC) - TMPM
      ELSE
         TMP_C = M%TMP(I_LOC,J_LOC,K_LOC)
      ENDIF
   ENDIF
   IF (ALLOCATED(M%Q)) THEN
      IF (IEEE_IS_FINITE(M%Q(I_LOC,J_LOC,K_LOC))) THEN
         Q_KW = M%Q(I_LOC,J_LOC,K_LOC) * 1.E-3_EB
      ELSE
         Q_KW = M%Q(I_LOC,J_LOC,K_LOC)
      ENDIF
   ENDIF

   ! Determine whether convective velocity or divergence dominated CFL collapse (overflow-safe)
   IF (IEEE_IS_FINITE(U_LOC) .AND. IEEE_IS_FINITE(V_LOC) .AND. IEEE_IS_FINITE(W_LOC) .AND. IEEE_IS_FINITE(DIV_LOC)) THEN
      UODX = ABS(SAFE_CLAMP_FINITE(U_LOC, DIAG_SAFE_BIG)) * ABS(SAFE_CLAMP_FINITE(M%RDX(I_LOC), DIAG_SAFE_BIG))
      VODY = ABS(SAFE_CLAMP_FINITE(V_LOC, DIAG_SAFE_BIG)) * ABS(SAFE_CLAMP_FINITE(M%RDY(J_LOC), DIAG_SAFE_BIG))
      WODZ = ABS(SAFE_CLAMP_FINITE(W_LOC, DIAG_SAFE_BIG)) * ABS(SAFE_CLAMP_FINITE(M%RDZ(K_LOC), DIAG_SAFE_BIG))
      ADV_TERM = UODX + VODY + WODZ
      DIV_TERM = ABS(SAFE_CLAMP_FINITE(DIV_LOC, DIAG_SAFE_BIG))
      DIV_DOMINATED = (DIV_TERM > ADV_TERM)
      UMAG = SAFE_NORM3(U_LOC, V_LOC, W_LOC)
   ELSE
      UMAG = 0._EB
   ENDIF

   DT_NEW_LOC = DT_CUR
   IF (NM_BEST <= SIZE(DT_NEW_ARR)) DT_NEW_LOC = DT_NEW_ARR(NM_BEST)

   VEL_ERR_LOC = 0._EB
   IF (ALLOCATED(VELOCITY_ERROR_MAX)) THEN
      IF (NM_BEST <= SIZE(VELOCITY_ERROR_MAX)) VEL_ERR_LOC = VELOCITY_ERROR_MAX(NM_BEST)
   ENDIF

   CALL CLASSIFY_CELL_CONTEXT(NM_BEST,I_LOC,J_LOC,K_LOC,CTX_CODE,CTX_DETAIL,AR_LOC,NOM_ADJ)

   SELECT CASE(BEST_TRIG)
      CASE(5)
         WRITE(TRIG_NAME,'(A,A,A)') 'NON_FINITE (NaN/Inf in ',TRIM(VAR_BAD),')'
      CASE(4)
         TRIG_NAME = 'DENSITY_CLIP (RHOMIN/RHOMAX)'
      CASE(3)
         TRIG_NAME = 'VN (diffusive Von Neumann)'
      CASE(2)
         TRIG_NAME = 'PARTICLE_CFL (droplet/drag)'
      CASE DEFAULT
         IF (DIV_DOMINATED) THEN
            TRIG_NAME = 'CFL (divergence-dominated)'
         ELSE
            TRIG_NAME = 'CFL (velocity-dominated)'
         ENDIF
   END SELECT

   ! Build physics-grounded remediation hint tailored to (trigger, boundary context)
   HINT_STR = ' '
   SELECT CASE(BEST_TRIG)
      CASE(5)
         WRITE(HINT_STR,'(A,A,A,A,A)') &
            'Non-finite value in ',TRIM(VAR_BAD),' near ',TRIM(CTX_CODE), &
            '; reduce CFL_MAX (e.g. 0.5), verify SURF/MATL/REAC inputs, and ensure CHECK_VN=.TRUE..'
      CASE(4)
         WRITE(HINT_STR,'(A)') &
            'Repeated density clipping collapsed DT; check extreme HRRPUA/MLRPUA, sealed ZONE pressure buildup, '// &
            'or reduce CFL_MAX.'
      CASE(3)
         WRITE(HINT_STR,'(A)') &
            'Diffusive Von Neumann limit (VN) collapsed DT; inspect fine local dx/dy/dz, high viscosity/diffusivity, '// &
            'or coarsen stretched cells.'
      CASE(2)
         WRITE(HINT_STR,'(A)') &
            'Particle/drag CFL collapsed DT; check high nozzle/injection speed, fine cells near injector, or adjust '// &
            'PARTICLE_CFL_MAX.'
      CASE DEFAULT
         SELECT CASE(TRIM(CTX_CODE))
            CASE('OPEN_BOUNDARY')
               WRITE(HINT_STR,'(A)') &
                  'Instability adjacent to OPEN boundary; extend domain or move OPEN vent farther from plume/jet '// &
                  'to prevent Bernoulli backflow runaway, or check PRESSURE_BC.'
            CASE('MESH_SEAM')
               IF (NOM_ADJ > 0) THEN
                  WRITE(HINT_STR,'(A,I0,A,I0,A)') &
                     'Instability at mesh seam (Mesh ',NM_BEST,' <-> Mesh ',NOM_ADJ, &
                     '); align grids (1:1 or 2:1), raise MAX_PRESSURE_ITERATIONS, tighten VELOCITY_TOLERANCE, '// &
                     'or try TUNNEL_PRECONDITIONER=.TRUE..'
               ELSE
                  WRITE(HINT_STR,'(A)') &
                     'Instability at mesh seam; align grids (1:1 or 2:1), raise MAX_PRESSURE_ITERATIONS, '// &
                     'or tighten VELOCITY_TOLERANCE.'
               ENDIF
            CASE('HVAC_VENT')
               WRITE(HINT_STR,'(A)') &
                  'Instability at HVAC vent; verify fan/duct flow vs vent area, reduce HVAC_PRES_RELAX (e.g. 0.5), '// &
                  'or add pressure relief for sealed ZONE.'
            CASE('HIGH_ASPECT_RATIO')
               WRITE(HINT_STR,'(A,F5.2,A)') &
                  'High local cell aspect ratio (AR=',AR_LOC, &
                  '); reduce grid stretching (target AR <= 2.0) or set CFL_VELOCITY_NORM=1.'
            CASE('PRESSURE_ZONE')
               WRITE(HINT_STR,'(A)') &
                  'Instability inside sealed pressure ZONE; verify heat/mass balance vs leakage/HVAC relief area, '// &
                  'or try SOLVER=''GLMAT''/''ULMAT''.'
            CASE('BURNING_OR_FLOW_SURF')
               IF (DIV_DOMINATED) THEN
                  WRITE(HINT_STR,'(A)') &
                     'Strong divergence adjacent to active burning/flow SURF; check HRRPUA/MLRPUA ramp rate, '// &
                     'vent velocity, or reduce CFL_MAX.'
               ELSE
                  WRITE(HINT_STR,'(A)') &
                     'High velocity adjacent to active SURF; check prescribed VEL/VOLUME_FLOW, local grid spacing, '// &
                     'or set CFL_VELOCITY_NORM=1.'
               ENDIF
            CASE DEFAULT
               IF (DIV_DOMINATED) THEN
                  WRITE(HINT_STR,'(A)') &
                     'Strong local divergence collapsed DT; check intense HRRPUV/combustion spikes, rapid ramp steps, '// &
                     'or reduce CFL_MAX.'
               ELSE
                  CALL FMT_FIXED_SAFE(UMAG, S_UMAG)
                  WRITE(HINT_STR,'(A,A,A)') &
                     'Excessive local velocity (|U|=',TRIM(ADJUSTL(S_UMAG)), &
                     ' m/s) collapsed DT; check inflow jets, pinch points, or reduce CFL_MAX / set CFL_VELOCITY_NORM=1.'
               ENDIF
         END SELECT
   END SELECT

   CALL COPY_STR_SAFE(MESH_NAME(NM_BEST), MNAME)
   CALL FMT_EXP_SAFE(DT_CUR,      S_DT)
   CALL FMT_EXP_SAFE(DT_NEW_LOC,  S_DTN)
   CALL FMT_EXP_SAFE(DT_INITIAL,  S_DTI)
   CALL FMT_EXP_SAFE(M%CFL,       S_CFL)
   CALL FMT_EXP_SAFE(M%VN,        S_VN)
   CALL FMT_EXP_SAFE(VEL_ERR_LOC, S_VERR)
   CALL FMT_FIXED_SAFE(U_LOC,     S_U)
   CALL FMT_FIXED_SAFE(V_LOC,     S_V)
   CALL FMT_FIXED_SAFE(W_LOC,     S_W)
   CALL FMT_FIXED_SAFE(TMP_C,     S_T)
   CALL FMT_FIXED_SAFE(RHO_LOC,   S_RHO)
   CALL FMT_EXP_SAFE(DIV_LOC,     S_DIV)
   CALL FMT_EXP_SAFE(Q_KW,        S_Q)

   N_LINES = 7
   WRITE(LINES(1),'(A,F10.4,A,I0,A)') &
      '[FDS-DIAG:INSTABILITY] Numerical instability detected at T=',T_CUR,' s (Step ',ICYC,')'
   WRITE(LINES(2),'(A,A)') &
      '  Trigger  : ',TRIM(TRIG_NAME)
   WRITE(LINES(3),'(A,I0,A,A,A,I0,A,I0,A,I0,A,F8.3,A,F8.3,A,F8.3,A)') &
      '  Location : Mesh ',NM_BEST,' (',TRIM(MNAME),'), Cell (I=',I_LOC,', J=',J_LOC,', K=',K_LOC, &
      '), XYZ=(',X_LOC,',',Y_LOC,',',Z_LOC,') m'
   WRITE(LINES(4),'(A,A,A,A,A,A,A,A,A,A,A,I0,A,A,A)') &
      '  Metrics  : DT=',TRIM(ADJUSTL(S_DT)),' s (DT_NEW=',TRIM(ADJUSTL(S_DTN)),' s, DT_INIT=',TRIM(ADJUSTL(S_DTI)), &
      ' s), CFL=',TRIM(ADJUSTL(S_CFL)),', VN=',TRIM(ADJUSTL(S_VN)),', P_ITER=',PRESSURE_ITERATIONS, &
      ', VEL_ERR=',TRIM(ADJUSTL(S_VERR)),' m/s'
   WRITE(LINES(5),'(A,A,A,A,A,A,A,A,A,A,A,A,A,A,A)') &
      '  State    : U=',TRIM(ADJUSTL(S_U)),', V=',TRIM(ADJUSTL(S_V)),', W=',TRIM(ADJUSTL(S_W)), &
      ' m/s, TMP=',TRIM(ADJUSTL(S_T)),' C, RHO=',TRIM(ADJUSTL(S_RHO)),' kg/m3, D=',TRIM(ADJUSTL(S_DIV)), &
      ' 1/s, Q=',TRIM(ADJUSTL(S_Q)),' kW/m3'
   WRITE(LINES(6),'(A,A)') &
      '  Context  : ',TRIM(CTX_DETAIL)
   WRITE(LINES(7),'(A,A)') &
      '  Hint     : ',TRIM(HINT_STR)
ENDIF WINNER_IF

! Step 4: Transfer formatted lines to rank 0 (if winner /= 0) and emit cleanly once

IF (N_MPI_PROCESSES > 1 .AND. WINNER_RANK /= 0) THEN
   IF (MY_RANK == WINNER_RANK) THEN
      CALL MPI_SEND(N_LINES,1,MPI_INTEGER,0,DIAG_MPI_TAG,MPI_COMM_WORLD,IERR)
      CALL MPI_SEND(LINES(1:N_LINES),N_LINES*DIAG_LINE_LEN,MPI_CHARACTER,0,DIAG_MPI_TAG+1,MPI_COMM_WORLD,IERR)
   ELSEIF (MY_RANK == 0) THEN
      CALL MPI_RECV(N_LINES,1,MPI_INTEGER,WINNER_RANK,DIAG_MPI_TAG,MPI_COMM_WORLD,MPSTAT,IERR)
      CALL MPI_RECV(LINES(1:N_LINES),N_LINES*DIAG_LINE_LEN,MPI_CHARACTER,WINNER_RANK,DIAG_MPI_TAG+1, &
                    MPI_COMM_WORLD,MPSTAT,IERR)
   ENDIF
ENDIF

IF (MY_RANK == 0) CALL WRITE_DIAG_BLOCK(LINES,N_LINES)

END SUBROUTINE DIAG_REPORT_INSTABILITY


!> \brief Track pressure iteration convergence with O(1) cost and emit throttled warnings on persistent non-convergence
!> \param T_CUR Current simulation time (s)
!> \param ERR_VEL Global maximum velocity error (m/s)
!> \param ERR_PRES Global maximum pressure error (Pa)
!> \param MAX_ITER_LIMIT Active iteration cap for current substep
!> \param WAS_SUSPENDED .TRUE. if SUSPEND_PRESSURE_ITERATIONS terminated the loop early

SUBROUTINE DIAG_TRACK_PRESSURE_CONVERGENCE(T_CUR,ERR_VEL,ERR_PRES,MAX_ITER_LIMIT,WAS_SUSPENDED)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: T_CUR,ERR_VEL,ERR_PRES
INTEGER, INTENT(IN) :: MAX_ITER_LIMIT
LOGICAL, INTENT(IN) :: WAS_SUSPENDED

TYPE(MESH_TYPE), POINTER :: M
INTEGER :: NM,NM_BEST,I_LOC,J_LOC,K_LOC,NOM_ADJ,IERR,CAND_RANK,WINNER_RANK,N_LINES
LOGICAL :: VEL_UNCONV,PRES_UNCONV,SHOULD_WARN
REAL(EB) :: LOCAL_SCORE,GLOBAL_MAX_SCORE,SCORE_NM,X_LOC,Y_LOC,Z_LOC,AR_LOC,ERR_LOC_V,ERR_LOC_P
CHARACTER(16) :: S_VE,S_VT,S_PE,S_PT
CHARACTER(32) :: CTX_CODE,REASON_TAG
CHARACTER(128) :: CTX_DETAIL
CHARACTER(DIAG_LINE_LEN) :: LINES(DIAG_MAX_LINES),HINT_STR
CHARACTER(LABEL_LENGTH) :: MNAME
TYPE(MPI_STATUS) :: MPSTAT

! O(1) fast path executed on every pressure solve (zero MPI overhead on converged steps)

IF (PRESSURE_ITERATIONS > DIAG_PRES_PEAK_ITER) DIAG_PRES_PEAK_ITER = PRESSURE_ITERATIONS

IF (.NOT.CORRECTOR) RETURN
IF (MAX_ITER_LIMIT < 2) RETURN

VEL_UNCONV = .TRUE.
IF (IEEE_IS_FINITE(ERR_VEL)) VEL_UNCONV = (ERR_VEL > VELOCITY_TOLERANCE)
PRES_UNCONV = .TRUE.
IF (IEEE_IS_FINITE(ERR_PRES)) PRES_UNCONV = (ERR_PRES > PRESSURE_TOLERANCE)

IF (.NOT.VEL_UNCONV .AND. .NOT.PRES_UNCONV) THEN
   DIAG_PRES_NONCONV_CONSEC = 0
   RETURN
ENDIF

IF (PRESSURE_ITERATIONS < MAX_ITER_LIMIT .AND. .NOT.WAS_SUSPENDED) RETURN

DIAG_PRES_NONCONV_CONSEC = DIAG_PRES_NONCONV_CONSEC + 1
DIAG_PRES_NONCONV_TOTAL  = DIAG_PRES_NONCONV_TOTAL + 1

SHOULD_WARN = (DIAG_PRES_NONCONV_CONSEC == PRES_NONCONV_WARN_1 .OR. &
               DIAG_PRES_NONCONV_CONSEC == PRES_NONCONV_WARN_2 .OR. &
               DIAG_PRES_NONCONV_CONSEC == PRES_NONCONV_WARN_3)
IF (.NOT.SHOULD_WARN) RETURN

! Cold path (runs at most 3 times during a persistent stall): locate worst offending cell across MPI

LOCAL_SCORE = -1._EB
NM_BEST     = 0
I_LOC       = 1
J_LOC       = 1
K_LOC       = 1

DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   IF (NM < 1 .OR. NM > NMESHES) CYCLE
   ERR_LOC_V = 0._EB
   ERR_LOC_P = 0._EB
   IF (ALLOCATED(VELOCITY_ERROR_MAX)) ERR_LOC_V = VELOCITY_ERROR_MAX(NM)
   IF (ALLOCATED(PRESSURE_ERROR_MAX)) ERR_LOC_P = PRESSURE_ERROR_MAX(NM)
   IF (.NOT.IEEE_IS_FINITE(ERR_LOC_V) .OR. .NOT.IEEE_IS_FINITE(ERR_LOC_P)) THEN
      SCORE_NM = DIAG_SCORE_NONFINITE
   ELSE
      SCORE_NM = MIN(DIAG_SCORE_CAP, &
                     MAX(ABS(SAFE_CLAMP_FINITE(ERR_LOC_V, DIAG_SAFE_BIG)) / MAX(VELOCITY_TOLERANCE, 1.E-12_EB), &
                         ABS(SAFE_CLAMP_FINITE(ERR_LOC_P, DIAG_SAFE_BIG)) / MAX(PRESSURE_TOLERANCE, 1.E-12_EB)))
   ENDIF
   IF (SCORE_NM > LOCAL_SCORE) THEN
      LOCAL_SCORE = SCORE_NM
      NM_BEST     = NM
      IF (VEL_UNCONV .AND. ALLOCATED(VELOCITY_ERROR_MAX_LOC)) THEN
         I_LOC = VELOCITY_ERROR_MAX_LOC(1,NM)
         J_LOC = VELOCITY_ERROR_MAX_LOC(2,NM)
         K_LOC = VELOCITY_ERROR_MAX_LOC(3,NM)
      ELSEIF (ALLOCATED(PRESSURE_ERROR_MAX_LOC)) THEN
         I_LOC = PRESSURE_ERROR_MAX_LOC(1,NM)
         J_LOC = PRESSURE_ERROR_MAX_LOC(2,NM)
         K_LOC = PRESSURE_ERROR_MAX_LOC(3,NM)
      ENDIF
   ENDIF
ENDDO

IF (N_MPI_PROCESSES > 1) THEN
   CALL MPI_ALLREDUCE(LOCAL_SCORE,GLOBAL_MAX_SCORE,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,IERR)
   IF (LOCAL_SCORE >= GLOBAL_MAX_SCORE - 1.E-12_EB*MAX(1._EB,ABS(GLOBAL_MAX_SCORE)) .AND. NM_BEST > 0) THEN
      CAND_RANK = MY_RANK
   ELSE
      CAND_RANK = N_MPI_PROCESSES
   ENDIF
   CALL MPI_ALLREDUCE(CAND_RANK,WINNER_RANK,1,MPI_INTEGER,MPI_MIN,MPI_COMM_WORLD,IERR)
   IF (WINNER_RANK >= N_MPI_PROCESSES) WINNER_RANK = 0
ELSE
   WINNER_RANK = 0
ENDIF

LINES   = ' '
N_LINES = 0

IF (MY_RANK == WINNER_RANK) THEN
   IF (NM_BEST < 1 .OR. NM_BEST > NMESHES) NM_BEST = MAX(1, LOWER_MESH_INDEX)
   M => MESHES(NM_BEST)
   I_LOC = MAX(1, MIN(M%IBAR, I_LOC))
   J_LOC = MAX(1, MIN(M%JBAR, J_LOC))
   K_LOC = MAX(1, MIN(M%KBAR, K_LOC))
   X_LOC = M%XC(I_LOC)
   Y_LOC = M%YC(J_LOC)
   Z_LOC = M%ZC(K_LOC)

   CALL CLASSIFY_CELL_CONTEXT(NM_BEST,I_LOC,J_LOC,K_LOC,CTX_CODE,CTX_DETAIL,AR_LOC,NOM_ADJ)

   IF (WAS_SUSPENDED) THEN
      REASON_TAG = 'suspended'
   ELSE
      REASON_TAG = 'hit MAX_PRESSURE_ITERATIONS'
   ENDIF

   SELECT CASE(TRIM(CTX_CODE))
      CASE('MESH_SEAM')
         WRITE(HINT_STR,'(A)') &
            'Raise MAX_PRESSURE_ITERATIONS (e.g. 20-30), enable TUNNEL_PRECONDITIONER=.TRUE. for tunnels, '// &
            'or use SOLVER=''GLMAT''/''ULMAT''.'
      CASE('PRESSURE_ZONE','HVAC_VENT')
         WRITE(HINT_STR,'(A)') &
            'Check conflicting fixed-flow HVAC vents or leakage in sealed ZONE, reduce HVAC_PRES_RELAX, '// &
            'raise MAX_PRESSURE_ITERATIONS, or use SOLVER=''GLMAT''.'
      CASE('OPEN_BOUNDARY')
         WRITE(HINT_STR,'(A)') &
            'Strong flow crossing OPEN boundary; move OPEN vent farther from fire/jet, raise MAX_PRESSURE_ITERATIONS, '// &
            'or check PRESSURE_BC.'
      CASE DEFAULT
         WRITE(HINT_STR,'(A)') &
            'Raise MAX_PRESSURE_ITERATIONS (e.g. 20-30), check VELOCITY_TOLERANCE / mesh seam alignment, '// &
            'or try TUNNEL_PRECONDITIONER=.TRUE. / SOLVER=''GLMAT''.'
   END SELECT

   CALL COPY_STR_SAFE(MESH_NAME(NM_BEST), MNAME)
   CALL FMT_EXP_SAFE(ERR_VEL,            S_VE)
   CALL FMT_EXP_SAFE(VELOCITY_TOLERANCE, S_VT)
   CALL FMT_EXP_SAFE(ERR_PRES,           S_PE)
   CALL FMT_EXP_SAFE(PRESSURE_TOLERANCE, S_PT)

   N_LINES = 4
   WRITE(LINES(1),'(A,A,A,I0,A,F10.4,A,I0,A,I0,A,I0,A)') &
      'WARNING: [FDS-DIAG:PRES_NONCONV] Pressure solver ',TRIM(REASON_TAG),' for ',DIAG_PRES_NONCONV_CONSEC, &
      ' consecutive steps (T=',T_CUR,' s, Step ',ICYC,', P_ITER=',PRESSURE_ITERATIONS,'/',MAX_ITER_LIMIT,')'
   WRITE(LINES(2),'(A,I0,A,A,A,I0,A,I0,A,I0,A,F8.3,A,F8.3,A,F8.3,A)') &
      '  Location : Mesh ',NM_BEST,' (',TRIM(MNAME),'), Cell (I=',I_LOC,', J=',J_LOC,', K=',K_LOC, &
      '), XYZ=(',X_LOC,',',Y_LOC,',',Z_LOC,') m'
   WRITE(LINES(3),'(A,A,A,A,A,A,A,A,A,A)') &
      '  Metrics  : VEL_ERR=',TRIM(ADJUSTL(S_VE)),' m/s (tol=',TRIM(ADJUSTL(S_VT)),'), PRES_ERR=', &
      TRIM(ADJUSTL(S_PE)),' Pa (tol=',TRIM(ADJUSTL(S_PT)),'), Context=',TRIM(CTX_DETAIL)
   WRITE(LINES(4),'(A,A)') &
      '  Hint     : ',TRIM(HINT_STR)
ENDIF

IF (N_MPI_PROCESSES > 1 .AND. WINNER_RANK /= 0) THEN
   IF (MY_RANK == WINNER_RANK) THEN
      CALL MPI_SEND(N_LINES,1,MPI_INTEGER,0,DIAG_MPI_TAG+2,MPI_COMM_WORLD,IERR)
      CALL MPI_SEND(LINES(1:N_LINES),N_LINES*DIAG_LINE_LEN,MPI_CHARACTER,0,DIAG_MPI_TAG+3,MPI_COMM_WORLD,IERR)
   ELSEIF (MY_RANK == 0) THEN
      CALL MPI_RECV(N_LINES,1,MPI_INTEGER,WINNER_RANK,DIAG_MPI_TAG+2,MPI_COMM_WORLD,MPSTAT,IERR)
      CALL MPI_RECV(LINES(1:N_LINES),N_LINES*DIAG_LINE_LEN,MPI_CHARACTER,WINNER_RANK,DIAG_MPI_TAG+3, &
                    MPI_COMM_WORLD,MPSTAT,IERR)
   ENDIF
ENDIF

IF (MY_RANK == 0) CALL WRITE_DIAG_BLOCK(LINES,N_LINES)

END SUBROUTINE DIAG_TRACK_PRESSURE_CONVERGENCE


!> \brief Emit localized, actionable diagnostic report on species realizability violation
!> \param NM Mesh number
!> \param T_CUR Current simulation time (s)
!> \param I Cell x-index
!> \param J Cell y-index
!> \param K Cell z-index
!> \param ZZ_VAL Mass fraction vector for tracked species
!> \param TMP_K Local gas temperature (K)
!> \param RHO_VAL Local gas density (kg/m3)
!> \param STAGE_TAG Location tag ('input to COMBUSTION_MODEL' or 'after COMBUSTION_MODEL')
!> \param ICC Optional cut-cell index
!> \param JCC Optional cut-cell piece index

SUBROUTINE DIAG_REPORT_REALIZABILITY(NM,T_CUR,I,J,K,ZZ_VAL,TMP_K,RHO_VAL,STAGE_TAG,ICC,JCC)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
INTEGER, INTENT(IN) :: NM,I,J,K
REAL(EB), INTENT(IN) :: T_CUR,TMP_K,RHO_VAL
REAL(EB), INTENT(IN) :: ZZ_VAL(:)
CHARACTER(*), INTENT(IN) :: STAGE_TAG
INTEGER, INTENT(IN), OPTIONAL :: ICC,JCC

TYPE(MESH_TYPE), POINTER :: M
INTEGER :: N,N_SPEC,N_BAD,I_CL,J_CL,K_CL
REAL(EB) :: ZZ_SUM,SUM_ERR,WORST_EXCEED,VAL_N,BAD_VAL,X_LOC,Y_LOC,Z_LOC,TMP_C
LOGICAL :: BAD_NONFINITE,SUM_FINITE
CHARACTER(16) :: S_T,S_RHO,S_SUM,S_BAD,S_SERR
CHARACTER(LABEL_LENGTH) :: MNAME,SPEC_ID
CHARACTER(DIAG_LINE_LEN) :: LINES(5)

!$OMP CRITICAL (FDS_DIAG_REALIZ)

STOP_STATUS = REALIZABILITY_STOP

IF (.NOT.DIAG_REALIZ_REPORTED) THEN
   DIAG_REALIZ_REPORTED = .TRUE.

   N_SPEC = SIZE(ZZ_VAL)
   N_BAD  = 1
   BAD_VAL = 0._EB
   BAD_NONFINITE = .FALSE.
   SUM_FINITE = .TRUE.
   ZZ_SUM = 0._EB
   WORST_EXCEED = -1._EB

   DO N=1,N_SPEC
      VAL_N = ZZ_VAL(N)
      IF (.NOT.IEEE_IS_FINITE(VAL_N)) THEN
         SUM_FINITE = .FALSE.
         IF (.NOT.BAD_NONFINITE) THEN
            BAD_NONFINITE = .TRUE.
            N_BAD   = N
            BAD_VAL = VAL_N
         ENDIF
      ELSE
         ZZ_SUM = ZZ_SUM + VAL_N
         IF (.NOT.BAD_NONFINITE) THEN
            IF (VAL_N < -REALIZ_TOL) THEN
               IF (ABS(VAL_N) > WORST_EXCEED) THEN
                  WORST_EXCEED = ABS(VAL_N)
                  N_BAD   = N
                  BAD_VAL = VAL_N
               ENDIF
            ELSEIF (VAL_N > 1._EB + REALIZ_TOL) THEN
               IF (VAL_N - 1._EB > WORST_EXCEED) THEN
                  WORST_EXCEED = VAL_N - 1._EB
                  N_BAD   = N
                  BAD_VAL = VAL_N
               ENDIF
            ENDIF
         ENDIF
      ENDIF
   ENDDO

   IF (.NOT.BAD_NONFINITE .AND. WORST_EXCEED < 0._EB .AND. N_SPEC > 0) THEN
      N_BAD = MAXLOC(ABS(ZZ_VAL), DIM=1)
      BAD_VAL = ZZ_VAL(N_BAD)
   ENDIF

   IF (SUM_FINITE) THEN
      SUM_ERR = ZZ_SUM - 1._EB
   ELSE
      ZZ_SUM  = BAD_VAL
      SUM_ERR = BAD_VAL
   ENDIF

   MNAME = 'UNKNOWN'
   X_LOC = 0._EB ; Y_LOC = 0._EB ; Z_LOC = 0._EB
   IF (NM >= 1 .AND. NM <= NMESHES) THEN
      CALL COPY_STR_SAFE(MESH_NAME(NM), MNAME)
      M => MESHES(NM)
      I_CL = MAX(1, MIN(M%IBAR, I))
      J_CL = MAX(1, MIN(M%JBAR, J))
      K_CL = MAX(1, MIN(M%KBAR, K))
      IF (ALLOCATED(M%XC)) X_LOC = M%XC(I_CL)
      IF (ALLOCATED(M%YC)) Y_LOC = M%YC(J_CL)
      IF (ALLOCATED(M%ZC)) Z_LOC = M%ZC(K_CL)
   ENDIF

   SPEC_ID = 'UNKNOWN'
   IF (ALLOCATED(SPECIES_MIXTURE)) THEN
      IF (N_BAD >= 1 .AND. N_BAD <= SIZE(SPECIES_MIXTURE)) THEN
         CALL COPY_STR_SAFE(SPECIES_MIXTURE(N_BAD)%ID, SPEC_ID)
      ENDIF
   ENDIF

   IF (IEEE_IS_FINITE(TMP_K)) THEN
      TMP_C = TMP_K - TMPM
   ELSE
      TMP_C = TMP_K
   ENDIF

   CALL FMT_FIXED_SAFE(TMP_C,   S_T)
   CALL FMT_FIXED_SAFE(RHO_VAL, S_RHO)
   CALL FMT_EXP_SAFE(ZZ_SUM,    S_SUM)
   CALL FMT_EXP_SAFE(BAD_VAL,   S_BAD)
   CALL FMT_EXP_SAFE(SUM_ERR,   S_SERR)

   WRITE(LINES(1),'(A,A,A,F10.4,A,I0,A)') &
      'ERROR: [FDS-DIAG:REALIZABILITY] Unrealizable mass fractions ',TRIM(STAGE_TAG), &
      ' (T=',T_CUR,' s, Step ',ICYC,')'

   IF (PRESENT(ICC) .AND. PRESENT(JCC)) THEN
      WRITE(LINES(2),'(A,I0,A,A,A,I0,A,I0,A,I0,A,I0,A,I0,A,F8.3,A,F8.3,A,F8.3,A)') &
         '  Location : Mesh ',NM,' (',TRIM(MNAME),'), Cell (I=',I,', J=',J,', K=',K, &
         '), CutCell (ICC=',ICC,', JCC=',JCC,'), XYZ=(',X_LOC,',',Y_LOC,',',Z_LOC,') m'
   ELSE
      WRITE(LINES(2),'(A,I0,A,A,A,I0,A,I0,A,I0,A,F8.3,A,F8.3,A,F8.3,A)') &
         '  Location : Mesh ',NM,' (',TRIM(MNAME),'), Cell (I=',I,', J=',J,', K=',K, &
         '), XYZ=(',X_LOC,',',Y_LOC,',',Z_LOC,') m'
   ENDIF

   WRITE(LINES(3),'(A,A,A,A,A,A)') &
      '  State    : TMP=',TRIM(ADJUSTL(S_T)),' C, RHO=',TRIM(ADJUSTL(S_RHO)), &
      ' kg/m3, SUM(ZZ)=',TRIM(ADJUSTL(S_SUM))
   WRITE(LINES(4),'(A,I0,A,A,A,A,A,A,A)') &
      "  Species  : Offending species #",N_BAD," ('",TRIM(SPEC_ID),"') ZZ=",TRIM(ADJUSTL(S_BAD)), &
      ' (SUM(ZZ)-1=',TRIM(ADJUSTL(S_SERR)),')'
   WRITE(LINES(5),'(A)') &
      '  Hint     : Check reaction stoichiometry, large DT/CFL_MAX, stiff chemistry substeps '// &
      '(N_FIXED_CHEMISTRY_SUBSTEPS), or extreme M_DOT_PPP wall injection.'

   CALL WRITE_DIAG_BLOCK(LINES,5)
ENDIF

!$OMP END CRITICAL (FDS_DIAG_REALIZ)

END SUBROUTINE DIAG_REPORT_REALIZABILITY


!> \brief Wave 2 hook for pres.f90: detect and warn once per mesh on OPEN-boundary backflow runaway
!> \param NM Mesh number
!> \param T_CUR Current simulation time (s)
!> \param DT_CUR Current time step (s)
!> \param IW_WORST Wall index of worst OPEN boundary face
!> \param UN_WORST Normal inflow velocity magnitude at IW_WORST (m/s)
!> \param CFL_OPEN_WORST Local OPEN face CFL number
!> \param SIGN_FLIP .TRUE. if normal velocity reversed sign relative to prior step

SUBROUTINE DIAG_TRACK_OPEN_BACKFLOW(NM,T_CUR,DT_CUR,IW_WORST,UN_WORST,CFL_OPEN_WORST,SIGN_FLIP)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
INTEGER, INTENT(IN) :: NM,IW_WORST
REAL(EB), INTENT(IN) :: T_CUR,DT_CUR,UN_WORST,CFL_OPEN_WORST
LOGICAL, INTENT(IN) :: SIGN_FLIP

TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
INTEGER :: IIG,JJG,KKG,IV
REAL(EB) :: X_LOC,Y_LOC,Z_LOC
LOGICAL :: HIGH_SPEED,OSC_TRIGGER
CHARACTER(16) :: S_UN,S_CFL,S_DT
CHARACTER(LABEL_LENGTH) :: MNAME,VENT_ID
CHARACTER(DIAG_LINE_LEN) :: LINES(4)

IF (NM < 1 .OR. NM > NMESHES) RETURN

!$OMP CRITICAL (FDS_DIAG_OPEN)
IF (.NOT.ALLOCATED(DIAG_OPEN_CONSEC)) THEN
   ALLOCATE(DIAG_OPEN_CONSEC(NMESHES))
   ALLOCATE(DIAG_OPEN_LAST_CYC(NMESHES))
   ALLOCATE(DIAG_OPEN_WARNED(NMESHES))
   DIAG_OPEN_CONSEC   = 0
   DIAG_OPEN_LAST_CYC = -2
   DIAG_OPEN_WARNED   = .FALSE.
ENDIF

IF (.NOT.DIAG_OPEN_WARNED(NM)) THEN
   HIGH_SPEED = .TRUE.
   IF (IEEE_IS_FINITE(UN_WORST)) HIGH_SPEED = (ABS(UN_WORST) > OPEN_BACKFLOW_VEL_LIMIT)
   IF (.NOT.IEEE_IS_FINITE(CFL_OPEN_WORST)) THEN
      HIGH_SPEED = .TRUE.
   ELSEIF (SIGN_FLIP) THEN
      IF (CFL_OPEN_WORST > OPEN_BACKFLOW_CFL_FAC*CFL_MAX) THEN
         IF (DIAG_OPEN_LAST_CYC(NM) == ICYC - 1) THEN
            DIAG_OPEN_CONSEC(NM) = DIAG_OPEN_CONSEC(NM) + 1
         ELSEIF (DIAG_OPEN_LAST_CYC(NM) /= ICYC) THEN
            DIAG_OPEN_CONSEC(NM) = 1
         ENDIF
         DIAG_OPEN_LAST_CYC(NM) = ICYC
      ELSE
         DIAG_OPEN_CONSEC(NM)   = 0
         DIAG_OPEN_LAST_CYC(NM) = -2
      ENDIF
   ELSE
      DIAG_OPEN_CONSEC(NM)   = 0
      DIAG_OPEN_LAST_CYC(NM) = -2
   ENDIF
   OSC_TRIGGER = (DIAG_OPEN_CONSEC(NM) >= OPEN_BACKFLOW_CONSEC_LIMIT)

   IF (HIGH_SPEED .OR. OSC_TRIGGER) THEN
      DIAG_OPEN_WARNED(NM) = .TRUE.
      M => MESHES(NM)
      CALL COPY_STR_SAFE(MESH_NAME(NM), MNAME)
      VENT_ID = 'OPEN'
      IIG = 1 ; JJG = 1 ; KKG = 1
      X_LOC = 0._EB ; Y_LOC = 0._EB ; Z_LOC = 0._EB

      IF (IW_WORST > 0 .AND. IW_WORST <= M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS .AND. ALLOCATED(M%WALL)) THEN
         WC => M%WALL(IW_WORST)
         IF (WC%BC_INDEX > 0 .AND. ALLOCATED(M%BOUNDARY_COORD)) THEN
            BC => M%BOUNDARY_COORD(WC%BC_INDEX)
            IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
            X_LOC = BC%X ; Y_LOC = BC%Y ; Z_LOC = BC%Z
         ENDIF
         IV = WC%VENT_INDEX
         IF (IV > 0 .AND. IV <= M%N_VENT .AND. ALLOCATED(M%VENTS)) THEN
            IF (TRIM(M%VENTS(IV)%ID) /= 'null') CALL COPY_STR_SAFE(M%VENTS(IV)%ID, VENT_ID)
         ENDIF
      ENDIF

      CALL FMT_FIXED_SAFE(UN_WORST,       S_UN)
      CALL FMT_EXP_SAFE(CFL_OPEN_WORST,   S_CFL)
      CALL FMT_EXP_SAFE(DT_CUR,           S_DT)

      WRITE(LINES(1),'(A,A,A,F10.4,A,I0,A)') &
         "WARNING: [FDS-DIAG:OPEN_BACKFLOW] Strong inflow/recirculation at OPEN VENT '",TRIM(VENT_ID), &
         "' (T=",T_CUR,' s, Step ',ICYC,')'
      WRITE(LINES(2),'(A,I0,A,A,A,I0,A,I0,A,I0,A,F8.3,A,F8.3,A,F8.3,A)') &
         '  Location : Mesh ',NM,' (',TRIM(MNAME),'), Cell (I=',IIG,', J=',JJG,', K=',KKG, &
         '), XYZ=(',X_LOC,',',Y_LOC,',',Z_LOC,') m'
      WRITE(LINES(3),'(A,A,A,A,A,A,A)') &
         '  Metrics  : U_n=',TRIM(ADJUSTL(S_UN)),' m/s, CFL_open=',TRIM(ADJUSTL(S_CFL)), &
         ', DT=',TRIM(ADJUSTL(S_DT)),' s'
      WRITE(LINES(4),'(A)') &
         '  Hint     : Strong inflow/recirculation at OPEN boundary; move OPEN vent farther from plume/jet fan '// &
         'or add an exterior buffer mesh.'

      CALL WRITE_DIAG_BLOCK(LINES,4)
   ENDIF
ENDIF
!$OMP END CRITICAL (FDS_DIAG_OPEN)

END SUBROUTINE DIAG_TRACK_OPEN_BACKFLOW


!> \brief Wave 2 hook for hvac.f90: emit localized singular-matrix diagnostic naming offending DUCT or DUCTNODE
!> \param T_CUR Current simulation time (s)
!> \param NETWORK_ID HVAC network identifier
!> \param IERR_PIVOT Zero-pivot matrix index from solver
!> \param ENTITY_KIND Entity kind ('DUCT' or 'DUCTNODE')
!> \param ENTITY_ID Identifier of the offending duct or node

SUBROUTINE DIAG_REPORT_HVAC_SINGULAR(T_CUR,NETWORK_ID,IERR_PIVOT,ENTITY_KIND,ENTITY_ID)

REAL(EB), INTENT(IN) :: T_CUR
INTEGER, INTENT(IN) :: IERR_PIVOT
CHARACTER(*), INTENT(IN) :: NETWORK_ID,ENTITY_KIND,ENTITY_ID
CHARACTER(DIAG_LINE_LEN) :: LINES(3)

IF (MY_RANK /= 0) RETURN

WRITE(LINES(1),'(A,A,A,I0,A,F10.4,A)') &
   "WARNING: [FDS-DIAG:HVAC_SINGULAR] Singular HVAC matrix in network '",TRIM(NETWORK_ID), &
   "' at pivot ",IERR_PIVOT,' (T=',T_CUR,' s)'
WRITE(LINES(2),'(A,A,A,A,A)') &
   '  Entity   : ',TRIM(ENTITY_KIND)," ID='",TRIM(ENTITY_ID),"'"
WRITE(LINES(3),'(A)') &
   '  Hint     : Check for an isolated DUCTNODE with all dampers closed, parallel zero-loss ducts, '// &
   'or missing AMBIENT/VENT pressure reference.'

CALL WRITE_DIAG_BLOCK(LINES,3)

END SUBROUTINE DIAG_REPORT_HVAC_SINGULAR


!> \brief Wave 2 hook for hvac.f90: throttled diagnostic for HVAC iteration non-convergence
!> \param T_CUR Current simulation time (s)
!> \param NET_INDEX 1-based HVAC network index
!> \param NETWORK_ID HVAC network identifier
!> \param ITER_MAX Iteration limit reached
!> \param DUCT_ID Worst duct identifier
!> \param REL_DV Relative duct velocity change at ITER_MAX
!> \param NODE_ID Worst ductnode identifier
!> \param MASS_RES Maximum node mass balance residual (kg/s)

SUBROUTINE DIAG_REPORT_HVAC_NONCONV(T_CUR,NET_INDEX,NETWORK_ID,ITER_MAX,DUCT_ID,REL_DV,NODE_ID,MASS_RES)

REAL(EB), INTENT(IN) :: T_CUR,REL_DV,MASS_RES
INTEGER, INTENT(IN) :: NET_INDEX,ITER_MAX
CHARACTER(*), INTENT(IN) :: NETWORK_ID,DUCT_ID,NODE_ID
CHARACTER(16) :: S_DV,S_RES
CHARACTER(DIAG_LINE_LEN) :: LINES(3)

IF (MY_RANK /= 0) RETURN
IF (NET_INDEX >= 1 .AND. NET_INDEX <= DIAG_MAX_HVAC_NETS) THEN
   IF (DIAG_HVAC_NONCONV_WARNED(NET_INDEX)) RETURN
   DIAG_HVAC_NONCONV_WARNED(NET_INDEX) = .TRUE.
ENDIF

CALL FMT_EXP_SAFE(REL_DV,   S_DV)
CALL FMT_EXP_SAFE(MASS_RES, S_RES)

WRITE(LINES(1),'(A,A,A,I0,A,F10.4,A)') &
   "WARNING: [FDS-DIAG:HVAC_NONCONV] HVAC network '",TRIM(NETWORK_ID), &
   "' did not converge within ",ITER_MAX,' iterations (T=',T_CUR,' s)'
WRITE(LINES(2),'(A,A,A,A,A,A,A,A,A)') &
   "  Residual : Worst DUCT='",TRIM(DUCT_ID),"' (rel dV=",TRIM(ADJUSTL(S_DV)), &
   "), worst DUCTNODE='",TRIM(NODE_ID),"' (mass res=",TRIM(ADJUSTL(S_RES)),' kg/s)'
WRITE(LINES(3),'(A)') &
   '  Hint     : Check fan curve stall/reversal, abrupt damper closure, or reduce HVAC_PRES_RELAX.'

CALL WRITE_DIAG_BLOCK(LINES,3)

END SUBROUTINE DIAG_REPORT_HVAC_NONCONV


!> \brief Wave 2 hook for hvac.f90: throttled diagnostic for unbounded HVAC node pressure (> 50 kPa)
!> \param T_CUR Current simulation time (s)
!> \param NET_INDEX 1-based HVAC network index
!> \param NETWORK_ID HVAC network identifier
!> \param NODE_ID Offending ductnode identifier
!> \param NODE_PRES Node gauge pressure (Pa)

SUBROUTINE DIAG_REPORT_HVAC_OVERPRESSURE(T_CUR,NET_INDEX,NETWORK_ID,NODE_ID,NODE_PRES)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
REAL(EB), INTENT(IN) :: T_CUR,NODE_PRES
INTEGER, INTENT(IN) :: NET_INDEX
CHARACTER(*), INTENT(IN) :: NETWORK_ID,NODE_ID
CHARACTER(16) :: S_P
CHARACTER(DIAG_LINE_LEN) :: LINES(3)

IF (MY_RANK /= 0) RETURN
IF (IEEE_IS_FINITE(NODE_PRES)) THEN
   IF (ABS(NODE_PRES) <= HVAC_OVERPRESSURE_LIMIT) RETURN
ENDIF
IF (NET_INDEX >= 1 .AND. NET_INDEX <= DIAG_MAX_HVAC_NETS) THEN
   IF (DIAG_HVAC_OVERPRES_WARNED(NET_INDEX)) RETURN
   DIAG_HVAC_OVERPRES_WARNED(NET_INDEX) = .TRUE.
ENDIF

CALL FMT_EXP_SAFE(NODE_PRES, S_P)

WRITE(LINES(1),'(A,A,A,A,A,A,A,F10.4,A)') &
   "WARNING: [FDS-DIAG:HVAC_OVERPRESSURE] Excessive pressure in HVAC network '",TRIM(NETWORK_ID), &
   "' at DUCTNODE '",TRIM(NODE_ID),"' (P=",TRIM(ADJUSTL(S_P)),' Pa at T=',T_CUR,' s)'
WRITE(LINES(2),'(A,A,A)') &
   "  Entity   : DUCTNODE ID='",TRIM(NODE_ID),"'"
WRITE(LINES(3),'(A)') &
   '  Hint     : Fixed-flow fan or fire pressurizing a sealed ZONE/duct; add a relief damper, '// &
   'leakage path, or quadratic fan curve.'

CALL WRITE_DIAG_BLOCK(LINES,3)

END SUBROUTINE DIAG_REPORT_HVAC_OVERPRESSURE


!> \brief Return accumulated pressure-iteration non-convergence count and peak iterations
!> \param N_NONCONV_TOTAL Total corrector steps that failed to converge within MAX_PRESSURE_ITERATIONS
!> \param PEAK_ITER Peak pressure iterations observed during the run

SUBROUTINE DIAG_GET_PRES_STATS(N_NONCONV_TOTAL,PEAK_ITER)

INTEGER, INTENT(OUT) :: N_NONCONV_TOTAL,PEAK_ITER

N_NONCONV_TOTAL = DIAG_PRES_NONCONV_TOTAL
PEAK_ITER       = DIAG_PRES_PEAK_ITER

END SUBROUTINE DIAG_GET_PRES_STATS


!> \brief Reset one-shot report deduplication guards (for restarts or unit-test harnesses)

SUBROUTINE DIAG_RESET_REPORT_GUARDS()

DIAG_INSTABILITY_REPORTED = .FALSE.
DIAG_REALIZ_REPORTED      = .FALSE.
DIAG_PRES_NONCONV_CONSEC  = 0
DIAG_PRES_NONCONV_TOTAL   = 0
DIAG_PRES_PEAK_ITER       = 0
DIAG_HVAC_NONCONV_WARNED  = .FALSE.
DIAG_HVAC_OVERPRES_WARNED = .FALSE.
IF (ALLOCATED(DIAG_OPEN_CONSEC))   DIAG_OPEN_CONSEC   = 0
IF (ALLOCATED(DIAG_OPEN_LAST_CYC)) DIAG_OPEN_LAST_CYC = -2
IF (ALLOCATED(DIAG_OPEN_WARNED))   DIAG_OPEN_WARNED   = .FALSE.
CALL DIAG_RESET_NONFINITE()

END SUBROUTINE DIAG_RESET_REPORT_GUARDS

END MODULE FDS_DIAGNOSTICS
