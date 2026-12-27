!> \brief Vectorized OpenMP fast-path kernels for Smoke3D output and HRR volume integrals

MODULE DUMP_FAST

USE PRECISION_PARAMETERS, ONLY: EB, FB
USE GLOBAL_CONSTANTS, ONLY: N_TRACKED_SPECIES, SOOT_INDEX, TMPM, QR_CLIP, RTE_SOURCE_CORRECTION_FACTOR, &
                            VISIBILITY_FACTOR, EC_LL, CC_IBM, TWO_D, CYLINDRICAL, PI, STRATIFICATION, &
                            GVEC, I_MAX_TEMP, Z2Y, H_SENS_Z, LOCAL_RTE_SOURCE_CORRECTION
USE TYPES, ONLY: SPECIES, SPECIES_MIXTURE
USE MESH_VARIABLES, ONLY: MESHES, MESH_TYPE
USE COMPLEX_GEOMETRY, ONLY: CC_VGSC, CC_SOLID, CC_CGSC, CC_GASPHASE
!$ USE OMP_LIB

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

PUBLIC :: DUMP_SMOKE3D_FAST, DUMP_SMOKE3D_FILL_CELLS_FAST, DUMP_SMOKE3D_AVG_NODES_FAST, UPDATE_HRR_VOL_FAST

CONTAINS


!> \brief Prepare sparse Z2Y lookup metadata and extinction coefficient for Smoke3D fast kernels

SUBROUTINE PREPARE_SMOKE3D_SPEC(IND,Y_INDEX,Z_INDEX,SP_MODE,N_NZ,IDX1,C1,NZ_IDX,NZ_COEF,MASS_EXT_COEF)

INTEGER,  INTENT(IN)  :: IND,Y_INDEX,Z_INDEX
INTEGER,  INTENT(OUT) :: SP_MODE,N_NZ,IDX1
REAL(EB), INTENT(OUT) :: C1,MASS_EXT_COEF
INTEGER,  INTENT(OUT) :: NZ_IDX(:)
REAL(EB), INTENT(OUT) :: NZ_COEF(:)
INTEGER :: NS

SP_MODE = 0
N_NZ    = 0
IDX1    = 1
C1      = 0._EB

IF (IND==1 .OR. IND==90 .OR. IND==151 .OR. IND==152) THEN
   IF (Y_INDEX > 0) THEN
      SP_MODE = 2
      DO NS=1,N_TRACKED_SPECIES
         IF (ABS(Z2Y(Y_INDEX,NS)) > TINY(0._EB)) THEN
            N_NZ = N_NZ + 1
            NZ_IDX(N_NZ)  = NS
            NZ_COEF(N_NZ) = Z2Y(Y_INDEX,NS)
         ENDIF
      ENDDO
      IF (N_NZ == 1) THEN
         IDX1 = NZ_IDX(1)
         C1   = NZ_COEF(1)
      ENDIF
   ELSEIF (Z_INDEX > 0) THEN
      SP_MODE = 1
   ENDIF
ENDIF

MASS_EXT_COEF = 0._EB
IF (IND==151 .OR. IND==152) THEN
   IF (Y_INDEX > 0) THEN
      MASS_EXT_COEF = SPECIES(Y_INDEX)%MASS_EXTINCTION_COEFFICIENT
   ELSEIF (Z_INDEX > 0) THEN
      MASS_EXT_COEF = SPECIES_MIXTURE(Z_INDEX)%MASS_EXTINCTION_COEFFICIENT
   ELSEIF (SOOT_INDEX > 0) THEN
      MASS_EXT_COEF = SPECIES(SOOT_INDEX)%MASS_EXTINCTION_COEFFICIENT
   ENDIF
ENDIF

END SUBROUTINE PREPARE_SMOKE3D_SPEC


!> \brief Fill one Z-plane (0:IBP1, 0:JBP1) of cell-centered Smoke3D values

SUBROUTINE FILL_SMOKE3D_PLANE(M,IBAR,JBAR,KBAR,IBP1,JBP1,IND,Z_INDEX,SP_MODE,N_NZ,IDX1,C1, &
                              NZ_IDX,NZ_COEF,RTE_FAC,MASS_EXT_COEF,K_PL,Y_ROW,PLANE)

TYPE(MESH_TYPE), INTENT(IN)  :: M
INTEGER,  INTENT(IN)    :: IBAR,JBAR,KBAR,IBP1,JBP1,IND,Z_INDEX,SP_MODE,N_NZ,IDX1,K_PL
REAL(EB), INTENT(IN)    :: C1,RTE_FAC,MASS_EXT_COEF
INTEGER,  INTENT(IN)    :: NZ_IDX(:)
REAL(EB), INTENT(IN)    :: NZ_COEF(:)
REAL(EB), INTENT(INOUT) :: Y_ROW(0:IBP1)
REAL(EB), INTENT(OUT)   :: PLANE(0:IBP1,0:JBP1)

INTEGER  :: II,JJ,III,JJJ,KKK,LL,IX_L
REAL(EB) :: COEF_L,Y_SP,EXT_C

SELECT CASE(IND)

   CASE(1)  ! DENSITY (RHO * Y_SPECIES)
      IF (SP_MODE == 0) THEN
         DO JJ=0,JBP1
            DO II=0,IBP1
               PLANE(II,JJ) = M%RHO(II,JJ,K_PL)
            ENDDO
         ENDDO
      ELSEIF (SP_MODE == 1) THEN
         DO JJ=0,JBP1
            DO II=0,IBP1
               PLANE(II,JJ) = M%RHO(II,JJ,K_PL)*M%ZZ(II,JJ,K_PL,Z_INDEX)
            ENDDO
         ENDDO
      ELSEIF (N_NZ == 0) THEN
         PLANE = 0._EB
      ELSEIF (N_NZ == 1) THEN
         DO JJ=0,JBP1
            DO II=0,IBP1
               Y_SP = MIN(1._EB, MAX(0._EB, C1*M%ZZ(II,JJ,K_PL,IDX1)))
               PLANE(II,JJ) = M%RHO(II,JJ,K_PL)*Y_SP
            ENDDO
         ENDDO
      ELSE
         DO JJ=0,JBP1
            Y_ROW(0:IBP1) = 0._EB
            DO LL=1,N_NZ
               IX_L   = NZ_IDX(LL)
               COEF_L = NZ_COEF(LL)
               DO II=0,IBP1
                  Y_ROW(II) = Y_ROW(II) + COEF_L*M%ZZ(II,JJ,K_PL,IX_L)
               ENDDO
            ENDDO
            DO II=0,IBP1
               PLANE(II,JJ) = M%RHO(II,JJ,K_PL)*MIN(1._EB, MAX(0._EB, Y_ROW(II)))
            ENDDO
         ENDDO
      ENDIF

   CASE(5)  ! TEMPERATURE
      DO JJ=0,JBP1
         DO II=0,IBP1
            PLANE(II,JJ) = M%TMP(II,JJ,K_PL) - TMPM
         ENDDO
      ENDDO

   CASE(11) ! HRRPUV
      DO JJ=0,JBP1
         DO II=0,IBP1
            PLANE(II,JJ) = M%Q(II,JJ,K_PL)*0.001_EB
         ENDDO
      ENDDO

   CASE(64) ! EFFECTIVE FLAME TEMPERATURE
      KKK = MAX(1, MIN(K_PL, KBAR))
      DO JJ=0,JBP1
         JJJ = MAX(1, MIN(JJ, JBAR))
         DO II=0,IBP1
            III = MAX(1, MIN(II, IBAR))
            IF (M%CHI_R(III,JJJ,KKK)*M%Q(II,JJ,K_PL) > QR_CLIP) THEN
               PLANE(II,JJ) = M%TMP(II,JJ,K_PL)*RTE_FAC - TMPM
            ELSE
               PLANE(II,JJ) = M%TMP(II,JJ,K_PL) - TMPM
            ENDIF
         ENDDO
      ENDDO

   CASE(90) ! MASS FRACTION (DRY = .FALSE. in DUMP_SMOKE3D)
      IF (SP_MODE == 0) THEN
         PLANE = 1._EB
      ELSEIF (SP_MODE == 1) THEN
         DO JJ=0,JBP1
            DO II=0,IBP1
               PLANE(II,JJ) = M%ZZ(II,JJ,K_PL,Z_INDEX)
            ENDDO
         ENDDO
      ELSEIF (N_NZ == 0) THEN
         PLANE = 0._EB
      ELSEIF (N_NZ == 1) THEN
         DO JJ=0,JBP1
            DO II=0,IBP1
               PLANE(II,JJ) = MIN(1._EB, MAX(0._EB, C1*M%ZZ(II,JJ,K_PL,IDX1)))
            ENDDO
         ENDDO
      ELSE
         DO JJ=0,JBP1
            Y_ROW(0:IBP1) = 0._EB
            DO LL=1,N_NZ
               IX_L   = NZ_IDX(LL)
               COEF_L = NZ_COEF(LL)
               DO II=0,IBP1
                  Y_ROW(II) = Y_ROW(II) + COEF_L*M%ZZ(II,JJ,K_PL,IX_L)
               ENDDO
            ENDDO
            DO II=0,IBP1
               PLANE(II,JJ) = MIN(1._EB, MAX(0._EB, Y_ROW(II)))
            ENDDO
         ENDDO
      ENDIF

   CASE(151,152) ! VISIBILITY & EXTINCTION COEFFICIENT
      DO JJ=0,JBP1
         IF (SP_MODE == 2 .AND. N_NZ > 1) THEN
            Y_ROW(0:IBP1) = 0._EB
            DO LL=1,N_NZ
               IX_L   = NZ_IDX(LL)
               COEF_L = NZ_COEF(LL)
               DO II=0,IBP1
                  Y_ROW(II) = Y_ROW(II) + COEF_L*M%ZZ(II,JJ,K_PL,IX_L)
               ENDDO
            ENDDO
         ENDIF
         DO II=0,IBP1
            IF (SP_MODE == 0) THEN
               Y_SP = 1._EB
            ELSEIF (SP_MODE == 1) THEN
               Y_SP = M%ZZ(II,JJ,K_PL,Z_INDEX)
            ELSEIF (N_NZ == 0) THEN
               Y_SP = 0._EB
            ELSEIF (N_NZ == 1) THEN
               Y_SP = MIN(1._EB, MAX(0._EB, C1*M%ZZ(II,JJ,K_PL,IDX1)))
            ELSE
               Y_SP = MIN(1._EB, MAX(0._EB, Y_ROW(II)))
            ENDIF
            EXT_C = Y_SP*M%RHO(II,JJ,K_PL)*MASS_EXT_COEF
            IF (IND == 151) THEN
               PLANE(II,JJ) = VISIBILITY_FACTOR/MAX(EC_LL, EXT_C)
            ELSE
               PLANE(II,JJ) = EXT_C
            ENDIF
         ENDDO
      ENDDO

END SELECT

END SUBROUTINE FILL_SMOKE3D_PLANE


!> \brief Fused rolling 2-plane OpenMP/SIMD Smoke3D cell evaluation + 8-corner node averaging
!> \param NM Mesh number
!> \param IBAR Number of X cells
!> \param JBAR Number of Y cells
!> \param KBAR Number of Z cells
!> \param IND Output quantity index (matches GAS_PHASE_OUTPUT)
!> \param Y_INDEX Primitive species index (0 if unused)
!> \param Z_INDEX Lumped species index (0 if unused)
!> \param QQ_OUT Output node-averaged 3-D array QQ(0:IBAR+1,0:JBAR+1,0:KBAR+1)
!> \param HANDLED .TRUE. if quantity was handled by fast path, .FALSE. for GAS_PHASE_OUTPUT fallback

SUBROUTINE DUMP_SMOKE3D_FAST(NM,IBAR,JBAR,KBAR,IND,Y_INDEX,Z_INDEX,QQ_OUT,HANDLED)

INTEGER,  INTENT(IN)    :: NM,IBAR,JBAR,KBAR,IND,Y_INDEX,Z_INDEX
REAL(FB), INTENT(INOUT) :: QQ_OUT(0:IBAR+1,0:JBAR+1,0:KBAR+1)
LOGICAL,  INTENT(OUT)   :: HANDLED

TYPE(MESH_TYPE), POINTER :: M
INTEGER :: IBP1,JBP1,N_NZ,IDX1,NK_NODES,TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI
INTEGER :: I,J,K,S0,S1,S_TMP,SP_MODE
INTEGER :: NZ_IDX(1:MAX(1,N_TRACKED_SPECIES))
REAL(EB) :: NZ_COEF(1:MAX(1,N_TRACKED_SPECIES))
REAL(EB) :: C1,RTE_FAC,MASS_EXT_COEF
REAL(EB), ALLOCATABLE :: P_BUF(:,:,:),Y_ROW(:)

HANDLED = .FALSE.

SELECT CASE(IND)
   CASE(1,5,11,64,90,151,152)
   CASE DEFAULT
      RETURN
END SELECT

M    => MESHES(NM)
IBP1 =  IBAR + 1
JBP1 =  JBAR + 1

IF ((IND==11 .OR. IND==64) .AND. .NOT.ALLOCATED(M%Q)) RETURN
IF (IND==64 .AND. (.NOT.ALLOCATED(M%CHI_R) .OR. LOCAL_RTE_SOURCE_CORRECTION)) RETURN

CALL PREPARE_SMOKE3D_SPEC(IND,Y_INDEX,Z_INDEX,SP_MODE,N_NZ,IDX1,C1,NZ_IDX,NZ_COEF,MASS_EXT_COEF)

RTE_FAC  = RTE_SOURCE_CORRECTION_FACTOR**0.25_EB
NK_NODES = KBAR + 1

!$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,I,J,K,S0,S1,S_TMP,P_BUF,Y_ROW) &
!$OMP&         IF(NK_NODES*(JBAR+1)*(IBAR+1)>=16384)
TID      = 0
NTHREADS = 1
!$ TID      = OMP_GET_THREAD_NUM()
!$ NTHREADS = OMP_GET_NUM_THREADS()
K_BASE = NK_NODES / NTHREADS
K_REM  = MOD(NK_NODES, NTHREADS)
IF (TID < K_REM) THEN
   K_LO = TID*(K_BASE + 1)
   K_HI = K_LO + K_BASE
ELSE
   K_LO = K_REM*(K_BASE + 1) + (TID - K_REM)*K_BASE
   K_HI = K_LO + K_BASE - 1
ENDIF

IF (K_LO <= K_HI) THEN
   ALLOCATE(P_BUF(0:IBP1,0:JBP1,2), Y_ROW(0:IBP1))
   S0 = 1
   S1 = 2
   CALL FILL_SMOKE3D_PLANE(M,IBAR,JBAR,KBAR,IBP1,JBP1,IND,Z_INDEX,SP_MODE,N_NZ,IDX1,C1, &
                           NZ_IDX,NZ_COEF,RTE_FAC,MASS_EXT_COEF,K_LO,Y_ROW,P_BUF(:,:,S0))

   DO K=K_LO,K_HI
      CALL FILL_SMOKE3D_PLANE(M,IBAR,JBAR,KBAR,IBP1,JBP1,IND,Z_INDEX,SP_MODE,N_NZ,IDX1,C1, &
                              NZ_IDX,NZ_COEF,RTE_FAC,MASS_EXT_COEF,K + 1,Y_ROW,P_BUF(:,:,S1))
      DO J=0,JBAR
         DO I=0,IBAR
            QQ_OUT(I,J,K) = REAL((P_BUF(I,J,S0)   + P_BUF(I+1,J,S0)   + P_BUF(I,J,S1)   + P_BUF(I+1,J,S1)   + &
                                  P_BUF(I,J+1,S0) + P_BUF(I+1,J+1,S0) + P_BUF(I,J+1,S1) + P_BUF(I+1,J+1,S1))*0.125_EB, FB)
         ENDDO
         IF (CC_IBM) THEN
            DO I=0,IBAR
               IF (M%VERTVAR(I,J,K,CC_VGSC) == CC_SOLID) QQ_OUT(I,J,K) = 0._FB
            ENDDO
         ENDIF
      ENDDO
      S_TMP = S0 ; S0 = S1 ; S1 = S_TMP
   ENDDO

   DEALLOCATE(P_BUF, Y_ROW)
ENDIF
!$OMP END PARALLEL

HANDLED = .TRUE.

END SUBROUTINE DUMP_SMOKE3D_FAST


!> \brief Vectorized OpenMP fill of 3-D cell-centered Smoke3D buffer FF(0:IBP1,0:JBP1,0:KBP1)
!>        for CC_IBM meshes prior to sparse cut-cell GAS_PHASE_OUTPUT patching

SUBROUTINE DUMP_SMOKE3D_FILL_CELLS_FAST(NM,IBAR,JBAR,KBAR,IND,Y_INDEX,Z_INDEX,FF_OUT,HANDLED)

INTEGER,  INTENT(IN)  :: NM,IBAR,JBAR,KBAR,IND,Y_INDEX,Z_INDEX
REAL(EB), INTENT(OUT) :: FF_OUT(0:IBAR+1,0:JBAR+1,0:KBAR+1)
LOGICAL,  INTENT(OUT) :: HANDLED

TYPE(MESH_TYPE), POINTER :: M
INTEGER :: IBP1,JBP1,KBP1,N_NZ,IDX1,SP_MODE,K
INTEGER :: NZ_IDX(1:MAX(1,N_TRACKED_SPECIES))
REAL(EB) :: NZ_COEF(1:MAX(1,N_TRACKED_SPECIES))
REAL(EB) :: C1,RTE_FAC,MASS_EXT_COEF
REAL(EB), ALLOCATABLE :: Y_ROW(:)

HANDLED = .FALSE.

SELECT CASE(IND)
   CASE(1,5,11,64,90,151,152)
   CASE DEFAULT
      RETURN
END SELECT

M    => MESHES(NM)
IBP1 =  IBAR + 1
JBP1 =  JBAR + 1
KBP1 =  KBAR + 1

IF ((IND==11 .OR. IND==64) .AND. .NOT.ALLOCATED(M%Q)) RETURN
IF (IND==64 .AND. (.NOT.ALLOCATED(M%CHI_R) .OR. LOCAL_RTE_SOURCE_CORRECTION)) RETURN

CALL PREPARE_SMOKE3D_SPEC(IND,Y_INDEX,Z_INDEX,SP_MODE,N_NZ,IDX1,C1,NZ_IDX,NZ_COEF,MASS_EXT_COEF)

RTE_FAC = RTE_SOURCE_CORRECTION_FACTOR**0.25_EB

!$OMP PARALLEL PRIVATE(K,Y_ROW) IF((IBP1+1)*(JBP1+1)*(KBP1+1)>=16384)
ALLOCATE(Y_ROW(0:IBP1))
!$OMP DO SCHEDULE(STATIC)
DO K=0,KBP1
   CALL FILL_SMOKE3D_PLANE(M,IBAR,JBAR,KBAR,IBP1,JBP1,IND,Z_INDEX,SP_MODE,N_NZ,IDX1,C1, &
                           NZ_IDX,NZ_COEF,RTE_FAC,MASS_EXT_COEF,K,Y_ROW,FF_OUT(:,:,K))
ENDDO
!$OMP END DO
DEALLOCATE(Y_ROW)
!$OMP END PARALLEL

HANDLED = .TRUE.

END SUBROUTINE DUMP_SMOKE3D_FILL_CELLS_FAST


!> \brief Vectorized OpenMP 8-corner node averaging + CC_IBM solid vertex zeroing from FF_IN into QQ_OUT

SUBROUTINE DUMP_SMOKE3D_AVG_NODES_FAST(NM,IBAR,JBAR,KBAR,FF_IN,QQ_OUT)

INTEGER,  INTENT(IN)    :: NM,IBAR,JBAR,KBAR
REAL(EB), INTENT(IN)    :: FF_IN(0:IBAR+1,0:JBAR+1,0:KBAR+1)
REAL(FB), INTENT(INOUT) :: QQ_OUT(0:IBAR+1,0:JBAR+1,0:KBAR+1)

TYPE(MESH_TYPE), POINTER :: M
INTEGER :: I,J,K

M => MESHES(NM)

!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K) IF((IBAR+1)*(JBAR+1)*(KBAR+1)>=16384)
DO K=0,KBAR
   DO J=0,JBAR
      DO I=0,IBAR
         QQ_OUT(I,J,K) = REAL((FF_IN(I,J,K)   + FF_IN(I+1,J,K)   + FF_IN(I,J,K+1)   + FF_IN(I+1,J,K+1)   + &
                               FF_IN(I,J+1,K) + FF_IN(I+1,J+1,K) + FF_IN(I,J+1,K+1) + FF_IN(I+1,J+1,K+1))*0.125_EB, FB)
      ENDDO
      IF (CC_IBM) THEN
         DO I=0,IBAR
            IF (M%VERTVAR(I,J,K,CC_VGSC) == CC_SOLID) QQ_OUT(I,J,K) = 0._FB
         ENDDO
      ENDIF
   ENDDO
ENDDO
!$OMP END PARALLEL DO

END SUBROUTINE DUMP_SMOKE3D_AVG_NODES_FAST


!> \brief OpenMP-parallelized 3-D volume integrals for UPDATE_HRR with telescoping enthalpy skip
!> \param NM Mesh number
!> \param NEED_ENTHALPY .TRUE. on T_BEGIN, HRR_CLOCK, RSRT_CLOCK, or stop; .FALSE. skips enthalpy sum
!> \param Q1_OUT Integrated heat release rate Q(I,J,K)*VC
!> \param Q3_OUT Integrated thermal radiation loss QR(I,J,K)*VC
!> \param Q7_OUT Integrated background pressure work term
!> \param ENTH_OUT Integrated sensible enthalpy rho*h_s*VC (0 when NEED_ENTHALPY is .FALSE.)

SUBROUTINE UPDATE_HRR_VOL_FAST(NM,NEED_ENTHALPY,Q1_OUT,Q3_OUT,Q7_OUT,ENTH_OUT)

INTEGER,  INTENT(IN)  :: NM
LOGICAL,  INTENT(IN)  :: NEED_ENTHALPY
REAL(EB), INTENT(OUT) :: Q1_OUT,Q3_OUT,Q7_OUT,ENTH_OUT

TYPE(MESH_TYPE), POINTER :: M
INTEGER :: IBAR,JBAR,KBAR,N_TR,I,J,K,N,IPZ,IC
REAL(EB) :: Q1_SUM,Q3_SUM,Q7_SUM,ENTH_SUM
REAL(EB) :: FAC_CYL,DY_DZ,VC,RHO_G3,TMP_V
INTEGER,  ALLOCATABLE :: ITMP_R(:)
REAL(EB), ALLOCATABLE :: VC_R(:),DTMP_R(:),H0_R(:),H1_R(:)
LOGICAL,  ALLOCATABLE :: ACT_R(:)

M    => MESHES(NM)
IBAR =  M%IBAR
JBAR =  M%JBAR
KBAR =  M%KBAR
N_TR =  N_TRACKED_SPECIES

FAC_CYL  = MERGE(2._EB*PI, 1._EB, CYLINDRICAL)
Q1_SUM   = 0._EB
Q3_SUM   = 0._EB
Q7_SUM   = 0._EB
ENTH_SUM = 0._EB

IF (.NOT.NEED_ENTHALPY) THEN

   !$OMP PARALLEL DO SCHEDULE(STATIC) REDUCTION(+:Q1_SUM,Q3_SUM,Q7_SUM) &
   !$OMP& PRIVATE(I,J,K,IC,IPZ,DY_DZ,VC,RHO_G3) IF(IBAR*JBAR*KBAR>=16384)
   DO K=1,KBAR
      RHO_G3 = M%RHO_0(K)*GVEC(3)
      DO J=1,JBAR
         DY_DZ = MERGE(M%DZ(K), M%DY(J)*M%DZ(K), TWO_D)*FAC_CYL
         DO I=1,IBAR
            IC = M%CELL_INDEX(I,J,K)
            IF (M%CELL(IC)%SOLID) CYCLE
            IF (CC_IBM) THEN
               IF (M%CCVAR(I,J,K,CC_CGSC) /= CC_GASPHASE) CYCLE
            ENDIF
            IF (NM > 1) THEN
               IF (M%INTERPOLATED_MESH(I,J,K) > 0) CYCLE
            ENDIF
            VC     = M%DX(I)*M%RC(I)*DY_DZ
            IPZ    = M%PRESSURE_ZONE(I,J,K)
            Q1_SUM = Q1_SUM + M%Q(I,J,K)*VC
            Q3_SUM = Q3_SUM + M%QR(I,J,K)*VC
            Q7_SUM = Q7_SUM + 0.5_EB*(M%D_PBAR_DT_S(IPZ) + M%D_PBAR_DT(IPZ))*VC
            IF (STRATIFICATION) Q7_SUM = Q7_SUM + 0.5_EB*(M%W(I,J,K) + M%W(I,J,K-1))*RHO_G3*VC
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

ELSE

   !$OMP PARALLEL DEFAULT(SHARED) REDUCTION(+:Q1_SUM,Q3_SUM,Q7_SUM,ENTH_SUM) &
   !$OMP& PRIVATE(I,J,K,N,IC,IPZ,DY_DZ,VC,RHO_G3,TMP_V,ITMP_R,VC_R,DTMP_R,H0_R,H1_R,ACT_R) &
   !$OMP& IF(IBAR*JBAR*KBAR>=16384)
   ALLOCATE(ITMP_R(1:IBAR),VC_R(1:IBAR),DTMP_R(1:IBAR),H0_R(1:IBAR),H1_R(1:IBAR),ACT_R(1:IBAR))

   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      RHO_G3 = M%RHO_0(K)*GVEC(3)
      DO J=1,JBAR
         DY_DZ = MERGE(M%DZ(K), M%DY(J)*M%DZ(K), TWO_D)*FAC_CYL
         DO I=1,IBAR
            IC = M%CELL_INDEX(I,J,K)
            IF (M%CELL(IC)%SOLID) THEN
               ACT_R(I)  = .FALSE.
               ITMP_R(I) = 0
               CYCLE
            ENDIF
            IF (CC_IBM) THEN
               IF (M%CCVAR(I,J,K,CC_CGSC) /= CC_GASPHASE) THEN
                  ACT_R(I)  = .FALSE.
                  ITMP_R(I) = 0
                  CYCLE
               ENDIF
            ENDIF
            IF (NM > 1) THEN
               IF (M%INTERPOLATED_MESH(I,J,K) > 0) THEN
                  ACT_R(I)  = .FALSE.
                  ITMP_R(I) = 0
                  CYCLE
               ENDIF
            ENDIF
            ACT_R(I)  = .TRUE.
            VC        = M%DX(I)*M%RC(I)*DY_DZ
            VC_R(I)   = VC
            IPZ       = M%PRESSURE_ZONE(I,J,K)
            Q1_SUM    = Q1_SUM + M%Q(I,J,K)*VC
            Q3_SUM    = Q3_SUM + M%QR(I,J,K)*VC
            Q7_SUM    = Q7_SUM + 0.5_EB*(M%D_PBAR_DT_S(IPZ) + M%D_PBAR_DT(IPZ))*VC
            IF (STRATIFICATION) Q7_SUM = Q7_SUM + 0.5_EB*(M%W(I,J,K) + M%W(I,J,K-1))*RHO_G3*VC
            TMP_V     = M%TMP(I,J,K)
            ITMP_R(I) = MIN(I_MAX_TEMP - 1, MAX(0, INT(TMP_V)))
            DTMP_R(I) = TMP_V - REAL(ITMP_R(I), EB)
            H0_R(I)   = 0._EB
            H1_R(I)   = 0._EB
         ENDDO
         ! N-outer, I-inner stride-1 lookup in M%ZZ(:,J,K,N) matching GET_SENSIBLE_ENTHALPY
         DO N=1,N_TR
            DO I=1,IBAR
               IF (ACT_R(I)) THEN
                  H0_R(I) = H0_R(I) + H_SENS_Z(ITMP_R(I)  ,N)*M%ZZ(I,J,K,N)
                  H1_R(I) = H1_R(I) + H_SENS_Z(ITMP_R(I)+1,N)*M%ZZ(I,J,K,N)
               ENDIF
            ENDDO
         ENDDO
         DO I=1,IBAR
            IF (ACT_R(I)) THEN
               ENTH_SUM = ENTH_SUM + M%RHO(I,J,K)*(H0_R(I) + DTMP_R(I)*(H1_R(I) - H0_R(I)))*VC_R(I)
            ENDIF
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO

   DEALLOCATE(ITMP_R,VC_R,DTMP_R,H0_R,H1_R,ACT_R)
   !$OMP END PARALLEL

ENDIF

Q1_OUT   = Q1_SUM
Q3_OUT   = Q3_SUM
Q7_OUT   = Q7_SUM
ENTH_OUT = ENTH_SUM

END SUBROUTINE UPDATE_HRR_VOL_FAST

END MODULE DUMP_FAST
