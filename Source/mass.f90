!> \brief Mass transport equations

MODULE MASS

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE
PUBLIC MASS_FINITE_DIFFERENCES,DENSITY

CONTAINS


!> \brief Compute spatial differences for mass transport equations
!> \param NM Mesh index

SUBROUTINE MASS_FINITE_DIFFERENCES(NM)

USE MATH_FUNCTIONS, ONLY: GET_SCALAR_FACE_VALUE
USE PHYSICAL_FUNCTIONS, ONLY: GET_MOLECULAR_WEIGHT
USE APPLE_GPU, ONLY: APPLE_MASS_FLUX_3D, APPLE_MASS_GET_F32_FLUX
USE ISO_C_BINDING, ONLY: C_FLOAT

INTEGER, INTENT(IN) :: NM
INTEGER, PARAMETER :: N_STK = 512
REAL(EB) :: TNOW,MW_F,ZZ_GET(1:N_TRACKED_SPECIES),VAL,MWR_M
REAL(EB) :: ROW_SUM_STK(0:N_STK),ROW_MAX_STK(0:N_STK)
INTEGER :: IDX_MAX_STK(0:N_STK)
REAL(EB), ALLOCATABLE :: ROW_SUM_HEAP(:),ROW_MAX_HEAP(:)
INTEGER, ALLOCATABLE :: IDX_MAX_HEAP(:)
LOGICAL :: USE_HEAP,GPU_FLUX_DONE,USE_ZERO_COPY,F32_ACTIVE
REAL(EB), TARGET, DIMENSION(0:3,0:3,0:3) :: F_WORK
REAL(EB), TARGET, DIMENSION(-1:3,-1:3,-1:3) :: U_WORK,Z_WORK
REAL(EB), POINTER, DIMENSION(:,:,:) :: F_TEMP,U_TEMP,Z_TEMP,FX_P,FY_P,FZ_P
REAL(C_FLOAT), POINTER, DIMENSION(:,:,:,:) :: FX_F32,FY_F32,FZ_F32
INTEGER  :: I,J,K,N,M,IOR,IW,IW_OPP,IIG,JJG,KKG,II,JJ,KK,IC
REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW,RHOP
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: ZZP
REAL(EB), POINTER, DIMENSION(:,:,:) :: RHO_Z_P,RHO_RMW
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

IF (SOLID_PHASE_ONLY) RETURN

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   UU => U
   VV => V
   WW => W
   RHOP => RHO
   ZZP => ZZ
ELSE
   UU => US
   VV => VS
   WW => WS
   RHOP => RHOS
   ZZP => ZZS
ENDIF

! Reset counter for CLIP_RHOMIN, CLIP_RHOMAX
! Done here so DT_RESTRICT_COUNT will persist until WRITE_DIAGNOSTICS is called

IF (PREDICTOR) DT_RESTRICT_COUNT = 0

! Species face values

USE_ZERO_COPY = (.NOT. PREDICTOR .AND. .NOT. STORE_SPECIES_FLUX .AND. .NOT. CC_IBM .AND. NMESHES == 1 .AND. &
                 .NOT. (ANY(SPECIES_MIXTURE%DEPOSITING) .AND. (GRAVITATIONAL_SETTLING .OR. THERMOPHORETIC_SETTLING)))
GPU_FLUX_DONE = APPLE_MASS_FLUX_3D(NM, PREDICTOR, USE_ZERO_COPY)

IF (GPU_FLUX_DONE) THEN

   F32_ACTIVE = .FALSE.
   IF (USE_ZERO_COPY) F32_ACTIVE = APPLE_MASS_GET_F32_FLUX(NM, FX_F32, FY_F32, FZ_F32)

   ! GPU already computed 3-axis flux-limited faces with off-wall clamp & MW correction.
   ! Apply boundary face values directly in one parallel wall pass.
   IF (F32_ACTIVE) THEN
      !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(IW,IW_OPP,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,IC,N)
      WALL_LOOP_GPU_F32: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC=>WALL(IW)
         IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_GPU_F32
         BC=>BOUNDARY_COORD(WC%BC_INDEX)
         B1=>BOUNDARY_PROP1(WC%B1_INDEX)
         II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IOR = BC%IOR
         IC  = CELL_INDEX(II,JJ,KK)

         IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. .NOT.CELL(IC)%SOLID .AND. .NOT.CELL(IC)%EXTERIOR) THEN
            ! Avoid duplicate concurrent writes to the shared face of a thin obstruction
            IF (IOR < 0) THEN
               IW_OPP = CELL(IC)%WALL_INDEX(IOR)
               IF (IW_OPP > 0) THEN
                  IF (WALL(IW_OPP)%BOUNDARY_TYPE == SOLID_BOUNDARY) CYCLE WALL_LOOP_GPU_F32
               ENDIF
            ENDIF
            SELECT CASE(IOR)
               CASE( 1); FX_F32(IIG-1,JJG,KKG,1:N_TOTAL_SCALARS) = 0._C_FLOAT
               CASE(-1); FX_F32(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = 0._C_FLOAT
               CASE( 2); FY_F32(IIG,JJG-1,KKG,1:N_TOTAL_SCALARS) = 0._C_FLOAT
               CASE(-2); FY_F32(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = 0._C_FLOAT
               CASE( 3); FZ_F32(IIG,JJG,KKG-1,1:N_TOTAL_SCALARS) = 0._C_FLOAT
               CASE(-3); FZ_F32(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = 0._C_FLOAT
            END SELECT
         ELSEIF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) THEN
            ! WALL_BC reads FX/FY/FZ at interpolated boundaries
            SELECT CASE(IOR)
               CASE( 1); FX(IIG-1,JJG,KKG,1:N_TOTAL_SCALARS) = REAL(FX_F32(IIG-1,JJG,KKG,1:N_TOTAL_SCALARS), EB)
               CASE(-1); FX(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = REAL(FX_F32(IIG,JJG,KKG,1:N_TOTAL_SCALARS),   EB)
               CASE( 2); FY(IIG,JJG-1,KKG,1:N_TOTAL_SCALARS) = REAL(FY_F32(IIG,JJG-1,KKG,1:N_TOTAL_SCALARS), EB)
               CASE(-2); FY(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = REAL(FY_F32(IIG,JJG,KKG,1:N_TOTAL_SCALARS),   EB)
               CASE( 3); FZ(IIG,JJG,KKG-1,1:N_TOTAL_SCALARS) = REAL(FZ_F32(IIG,JJG,KKG-1,1:N_TOTAL_SCALARS), EB)
               CASE(-3); FZ(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = REAL(FZ_F32(IIG,JJG,KKG,1:N_TOTAL_SCALARS),   EB)
            END SELECT
         ELSE
            SELECT CASE(IOR)
               CASE( 1)
                  DO N=1,N_TOTAL_SCALARS; FX_F32(IIG-1,JJG,KKG,N) = REAL(B1%RHO_F*B1%ZZ_F(N), C_FLOAT); ENDDO
               CASE(-1)
                  DO N=1,N_TOTAL_SCALARS; FX_F32(IIG,JJG,KKG,N)   = REAL(B1%RHO_F*B1%ZZ_F(N), C_FLOAT); ENDDO
               CASE( 2)
                  DO N=1,N_TOTAL_SCALARS; FY_F32(IIG,JJG-1,KKG,N) = REAL(B1%RHO_F*B1%ZZ_F(N), C_FLOAT); ENDDO
               CASE(-2)
                  DO N=1,N_TOTAL_SCALARS; FY_F32(IIG,JJG,KKG,N)   = REAL(B1%RHO_F*B1%ZZ_F(N), C_FLOAT); ENDDO
               CASE( 3)
                  DO N=1,N_TOTAL_SCALARS; FZ_F32(IIG,JJG,KKG-1,N) = REAL(B1%RHO_F*B1%ZZ_F(N), C_FLOAT); ENDDO
               CASE(-3)
                  DO N=1,N_TOTAL_SCALARS; FZ_F32(IIG,JJG,KKG,N)   = REAL(B1%RHO_F*B1%ZZ_F(N), C_FLOAT); ENDDO
            END SELECT
         ENDIF
      ENDDO WALL_LOOP_GPU_F32
      !$OMP END PARALLEL DO
   ELSE
      !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(IW,IW_OPP,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,IC,N)
      WALL_LOOP_GPU: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC=>WALL(IW)
         IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_GPU
         BC=>BOUNDARY_COORD(WC%BC_INDEX)
         B1=>BOUNDARY_PROP1(WC%B1_INDEX)
         II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IOR = BC%IOR
         IC  = CELL_INDEX(II,JJ,KK)

         IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. .NOT.CELL(IC)%SOLID .AND. .NOT.CELL(IC)%EXTERIOR) THEN
            ! Avoid duplicate concurrent writes to the shared face of a thin obstruction
            IF (IOR < 0) THEN
               IW_OPP = CELL(IC)%WALL_INDEX(IOR)
               IF (IW_OPP > 0) THEN
                  IF (WALL(IW_OPP)%BOUNDARY_TYPE == SOLID_BOUNDARY) CYCLE WALL_LOOP_GPU
               ENDIF
            ENDIF
            SELECT CASE(IOR)
               CASE( 1); FX(IIG-1,JJG,KKG,1:N_TOTAL_SCALARS) = 0._EB
               CASE(-1); FX(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = 0._EB
               CASE( 2); FY(IIG,JJG-1,KKG,1:N_TOTAL_SCALARS) = 0._EB
               CASE(-2); FY(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = 0._EB
               CASE( 3); FZ(IIG,JJG,KKG-1,1:N_TOTAL_SCALARS) = 0._EB
               CASE(-3); FZ(IIG,JJG,KKG,1:N_TOTAL_SCALARS)   = 0._EB
            END SELECT
         ELSEIF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
            SELECT CASE(IOR)
               CASE( 1)
                  DO N=1,N_TOTAL_SCALARS; FX(IIG-1,JJG,KKG,N) = B1%RHO_F*B1%ZZ_F(N); ENDDO
               CASE(-1)
                  DO N=1,N_TOTAL_SCALARS; FX(IIG,JJG,KKG,N)   = B1%RHO_F*B1%ZZ_F(N); ENDDO
               CASE( 2)
                  DO N=1,N_TOTAL_SCALARS; FY(IIG,JJG-1,KKG,N) = B1%RHO_F*B1%ZZ_F(N); ENDDO
               CASE(-2)
                  DO N=1,N_TOTAL_SCALARS; FY(IIG,JJG,KKG,N)   = B1%RHO_F*B1%ZZ_F(N); ENDDO
               CASE( 3)
                  DO N=1,N_TOTAL_SCALARS; FZ(IIG,JJG,KKG-1,N) = B1%RHO_F*B1%ZZ_F(N); ENDDO
               CASE(-3)
                  DO N=1,N_TOTAL_SCALARS; FZ(IIG,JJG,KKG,N)   = B1%RHO_F*B1%ZZ_F(N); ENDDO
            END SELECT
         ENDIF
      ENDDO WALL_LOOP_GPU
      !$OMP END PARALLEL DO
   ENDIF

   T_USED(3)=T_USED(3)+CURRENT_TIME()-TNOW
   RETURN

ENDIF

SPECIES_LOOP: DO N=1,N_TOTAL_SCALARS

   RHO_Z_P=>WORK_PAD

   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
   DO K=-1,KBP1+1
      DO J=-1,JBP1+1
         DO I=-1,IBP1+1
            RHO_Z_P(I,J,K) = RHOP(I,J,K)*ZZP(I,J,K,N)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   ! Compute scalar face values

   FX_P(LBOUND(FX,1):,LBOUND(FX,2):,LBOUND(FX,3):) => FX(:,:,:,N)
   FY_P(LBOUND(FY,1):,LBOUND(FY,2):,LBOUND(FY,3):) => FY(:,:,:,N)
   FZ_P(LBOUND(FZ,1):,LBOUND(FZ,2):,LBOUND(FZ,3):) => FZ(:,:,:,N)
   CALL GET_SCALAR_FACE_VALUE(UU,RHO_Z_P,FX_P,0,IBAR,1,JBAR,1,KBAR,1,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(VV,RHO_Z_P,FY_P,1,IBAR,0,JBAR,1,KBAR,2,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(WW,RHO_Z_P,FZ_P,1,IBAR,1,JBAR,0,KBAR,3,I_FLUX_LIMITER)

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,IC,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK)
   U_TEMP => U_WORK
   F_TEMP => F_WORK
   Z_TEMP => Z_WORK
   !$OMP DO
   WALL_LOOP_2: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC=>WALL(IW)
      IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_2
      BC=>BOUNDARY_COORD(WC%BC_INDEX)
      B1=>BOUNDARY_PROP1(WC%B1_INDEX)

      II  = BC%II
      JJ  = BC%JJ
      KK  = BC%KK
      IIG = BC%IIG
      JJG = BC%JJG
      KKG = BC%KKG
      IOR = BC%IOR
      IC  = CELL_INDEX(II,JJ,KK)

      IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. .NOT.CELL(IC)%SOLID .AND. .NOT.CELL(IC)%EXTERIOR) THEN
         ! thin obstruction
         SELECT CASE(IOR)
            CASE( 1); FX(IIG-1,JJG,KKG,N) = 0._EB
            CASE(-1); FX(IIG,JJG,KKG,N)   = 0._EB
            CASE( 2); FY(IIG,JJG-1,KKG,N) = 0._EB
            CASE(-2); FY(IIG,JJG,KKG,N)   = 0._EB
            CASE( 3); FZ(IIG,JJG,KKG-1,N) = 0._EB
            CASE(-3); FZ(IIG,JJG,KKG,N)   = 0._EB
         END SELECT
      ELSE
         IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
            SELECT CASE(IOR)
               CASE( 1); FX(IIG-1,JJG,KKG,N) = B1%RHO_F*B1%ZZ_F(N)
               CASE(-1); FX(IIG,JJG,KKG,N)   = B1%RHO_F*B1%ZZ_F(N)
               CASE( 2); FY(IIG,JJG-1,KKG,N) = B1%RHO_F*B1%ZZ_F(N)
               CASE(-2); FY(IIG,JJG,KKG,N)   = B1%RHO_F*B1%ZZ_F(N)
               CASE( 3); FZ(IIG,JJG,KKG-1,N) = B1%RHO_F*B1%ZZ_F(N)
               CASE(-3); FZ(IIG,JJG,KKG,N)   = B1%RHO_F*B1%ZZ_F(N)
            END SELECT
         ENDIF
      ENDIF

      ! Overwrite first off-wall advective flux if flow is away from the wall and if the face is not also a wall cell

      OFF_WALL_IF_2: IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY .AND. WC%BOUNDARY_TYPE/=OPEN_BOUNDARY) THEN

         OFF_WALL_SELECT_2: SELECT CASE(IOR)
            CASE( 1) OFF_WALL_SELECT_2
               !      ghost          FX/UU(II+1)
               ! ///   II   ///  II+1  |  II+2  | ...
               !                       ^ WALL_INDEX(II+1,+1)
               IF ((UU(II+1,JJ,KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(II+1,JJ,KK))%WALL_INDEX(+1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_Z_P(II+1,JJ,KK),RHO_Z_P(II+1:II+3,JJ,KK)/)
                  U_TEMP(1,1,1) = UU(II+1,JJ,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX(II+1,JJ,KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE(-1) OFF_WALL_SELECT_2
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF ((UU(II-2,JJ,KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(II-1,JJ,KK))%WALL_INDEX(-1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_Z_P(II-3:II-1,JJ,KK),RHO_Z_P(II-1,JJ,KK)/)
                  U_TEMP(1,1,1) = UU(II-2,JJ,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX(II-2,JJ,KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE( 2) OFF_WALL_SELECT_2
               IF ((VV(II,JJ+1,KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ+1,KK))%WALL_INDEX(+2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_Z_P(II,JJ+1,KK),RHO_Z_P(II,JJ+1:JJ+3,KK)/)
                  U_TEMP(1,1,1) = VV(II,JJ+1,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY(II,JJ+1,KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE(-2) OFF_WALL_SELECT_2
               IF ((VV(II,JJ-2,KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ-1,KK))%WALL_INDEX(-2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_Z_P(II,JJ-3:JJ-1,KK),RHO_Z_P(II,JJ-1,KK)/)
                  U_TEMP(1,1,1) = VV(II,JJ-2,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY(II,JJ-2,KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE( 3) OFF_WALL_SELECT_2
               IF ((WW(II,JJ,KK+1)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK+1))%WALL_INDEX(+3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_Z_P(II,JJ,KK+1),RHO_Z_P(II,JJ,KK+1:KK+3)/)
                  U_TEMP(1,1,1) = WW(II,JJ,KK+1)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ(II,JJ,KK+1,N) = F_TEMP(1,1,1)
               ENDIF
            CASE(-3) OFF_WALL_SELECT_2
               IF ((WW(II,JJ,KK-2)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK-1))%WALL_INDEX(-3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_Z_P(II,JJ,KK-3:KK-1),RHO_Z_P(II,JJ,KK-1)/)
                  U_TEMP(1,1,1) = WW(II,JJ,KK-2)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ(II,JJ,KK-2,N) = F_TEMP(1,1,1)
               ENDIF
         END SELECT OFF_WALL_SELECT_2

      ENDIF OFF_WALL_IF_2

   ENDDO WALL_LOOP_2
   !$OMP END DO
   !$OMP END PARALLEL

ENDDO SPECIES_LOOP

FACE_CORRECTION_IF: IF (FLUX_LIMITER_MW_CORRECTION) THEN

   ! Repeat the above for DENSITY

   RHO_RMW=>WORK_PAD

   !$OMP PARALLEL DO PRIVATE(I,J,K,N) SCHEDULE(STATIC) IF(IBAR*JBAR*KBAR>=16384)
   DO K=-1,KBP1+1
      DO J=-1,JBP1+1
         DO I=-1,IBP1+1
            RHO_RMW(I,J,K) = MWR_Z(1)*ZZP(I,J,K,1)
         ENDDO
      ENDDO
      DO N=2,N_TRACKED_SPECIES
         DO J=-1,JBP1+1
            DO I=-1,IBP1+1
               RHO_RMW(I,J,K) = RHO_RMW(I,J,K) + MWR_Z(N)*ZZP(I,J,K,N)
            ENDDO
         ENDDO
      ENDDO
      DO J=-1,JBP1+1
         DO I=-1,IBP1+1
            RHO_RMW(I,J,K) = RHOP(I,J,K)*RHO_RMW(I,J,K)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   FX_P(LBOUND(FX,1):,LBOUND(FX,2):,LBOUND(FX,3):) => FX(:,:,:,0)
   FY_P(LBOUND(FY,1):,LBOUND(FY,2):,LBOUND(FY,3):) => FY(:,:,:,0)
   FZ_P(LBOUND(FZ,1):,LBOUND(FZ,2):,LBOUND(FZ,3):) => FZ(:,:,:,0)
   CALL GET_SCALAR_FACE_VALUE(UU,RHO_RMW,FX_P,0,IBAR,1,JBAR,1,KBAR,1,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(VV,RHO_RMW,FY_P,1,IBAR,0,JBAR,1,KBAR,2,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(WW,RHO_RMW,FZ_P,1,IBAR,1,JBAR,0,KBAR,3,I_FLUX_LIMITER)

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,IC,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK,ZZ_GET,MW_F)
   U_TEMP => U_WORK
   F_TEMP => F_WORK
   Z_TEMP => Z_WORK
   !$OMP DO
   WALL_LOOP_3: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC=>WALL(IW)
      IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_3
      BC=>BOUNDARY_COORD(WC%BC_INDEX)
      B1=>BOUNDARY_PROP1(WC%B1_INDEX)

      II  = BC%II
      JJ  = BC%JJ
      KK  = BC%KK
      IIG = BC%IIG
      JJG = BC%JJG
      KKG = BC%KKG
      IOR = BC%IOR
      IC  = CELL_INDEX(II,JJ,KK)

      IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. .NOT.CELL(IC)%SOLID .AND. .NOT.CELL(IC)%EXTERIOR) THEN
         SELECT CASE(IOR)
            CASE( 1); FX(IIG-1,JJG,KKG,0) = 0._EB
            CASE(-1); FX(IIG,JJG,KKG,0)   = 0._EB
            CASE( 2); FY(IIG,JJG-1,KKG,0) = 0._EB
            CASE(-2); FY(IIG,JJG,KKG,0)   = 0._EB
            CASE( 3); FZ(IIG,JJG,KKG-1,0) = 0._EB
            CASE(-3); FZ(IIG,JJG,KKG,0)   = 0._EB
         END SELECT
      ELSE
         IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
            ZZ_GET(1:N_TRACKED_SPECIES) = B1%ZZ_F(1:N_TRACKED_SPECIES)
            CALL GET_MOLECULAR_WEIGHT(ZZ_GET,MW_F)
            SELECT CASE(IOR)
               CASE( 1); FX(IIG-1,JJG,KKG,0) = B1%RHO_F/MW_F
               CASE(-1); FX(IIG,JJG,KKG,0)   = B1%RHO_F/MW_F
               CASE( 2); FY(IIG,JJG-1,KKG,0) = B1%RHO_F/MW_F
               CASE(-2); FY(IIG,JJG,KKG,0)   = B1%RHO_F/MW_F
               CASE( 3); FZ(IIG,JJG,KKG-1,0) = B1%RHO_F/MW_F
               CASE(-3); FZ(IIG,JJG,KKG,0)   = B1%RHO_F/MW_F
            END SELECT
         ENDIF
      ENDIF

      ! Overwrite first off-wall advective flux if flow is away from the wall and if the face is not also a wall cell

      OFF_WALL_IF_3: IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY .AND. WC%BOUNDARY_TYPE/=OPEN_BOUNDARY) THEN

         OFF_WALL_SELECT_3: SELECT CASE(IOR)
            CASE( 1) OFF_WALL_SELECT_3
               !      ghost          FX/UU(II+1)
               ! ///   II   ///  II+1  |  II+2  | ...
               !                       ^ WALL_INDEX(II+1,+1)
               IF ((UU(II+1,JJ,KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(II+1,JJ,KK))%WALL_INDEX(+1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_RMW(II+1,JJ,KK),RHO_RMW(II+1:II+3,JJ,KK)/)
                  U_TEMP(1,1,1) = UU(II+1,JJ,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX(II+1,JJ,KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE(-1) OFF_WALL_SELECT_3
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF ((UU(II-2,JJ,KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(II-1,JJ,KK))%WALL_INDEX(-1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_RMW(II-3:II-1,JJ,KK),RHO_RMW(II-1,JJ,KK)/)
                  U_TEMP(1,1,1) = UU(II-2,JJ,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX(II-2,JJ,KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE( 2) OFF_WALL_SELECT_3
               IF ((VV(II,JJ+1,KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ+1,KK))%WALL_INDEX(+2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_RMW(II,JJ+1,KK),RHO_RMW(II,JJ+1:JJ+3,KK)/)
                  U_TEMP(1,1,1) = VV(II,JJ+1,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY(II,JJ+1,KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE(-2) OFF_WALL_SELECT_3
               IF ((VV(II,JJ-2,KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ-1,KK))%WALL_INDEX(-2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_RMW(II,JJ-3:JJ-1,KK),RHO_RMW(II,JJ-1,KK)/)
                  U_TEMP(1,1,1) = VV(II,JJ-2,KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY(II,JJ-2,KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE( 3) OFF_WALL_SELECT_3
               IF ((WW(II,JJ,KK+1)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK+1))%WALL_INDEX(+3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_RMW(II,JJ,KK+1),RHO_RMW(II,JJ,KK+1:KK+3)/)
                  U_TEMP(1,1,1) = WW(II,JJ,KK+1)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ(II,JJ,KK+1,0) = F_TEMP(1,1,1)
               ENDIF
            CASE(-3) OFF_WALL_SELECT_3
               IF ((WW(II,JJ,KK-2)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK-1))%WALL_INDEX(-3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_RMW(II,JJ,KK-3:KK-1),RHO_RMW(II,JJ,KK-1)/)
                  U_TEMP(1,1,1) = WW(II,JJ,KK-2)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ(II,JJ,KK-2,0) = F_TEMP(1,1,1)
               ENDIF
         END SELECT OFF_WALL_SELECT_3

      ENDIF OFF_WALL_IF_3

   ENDDO WALL_LOOP_3
   !$OMP END DO
   !$OMP END PARALLEL

   ! Now correct the max face value of (RHO*ZZ) such that SUM(RHO*ZZ/MW)_FACE = RHO_FACE/MW_FACE
   ! (necessary condition to preserve isothermal flow). Row-strip blocked with M outer, I inner
   ! for contiguous stride-1 memory access and zero heap allocations for IBAR<=N_STK.

   USE_HEAP = (IBAR > N_STK)

   !$OMP PARALLEL PRIVATE(I,J,K,M,N,VAL,MWR_M,ROW_SUM_STK,ROW_MAX_STK,IDX_MAX_STK, &
   !$OMP& ROW_SUM_HEAP,ROW_MAX_HEAP,IDX_MAX_HEAP) IF(IBAR*JBAR*KBAR>=16384)
   IF (USE_HEAP) ALLOCATE(ROW_SUM_HEAP(0:IBAR),ROW_MAX_HEAP(0:IBAR),IDX_MAX_HEAP(0:IBAR))

   IF (.NOT.USE_HEAP) THEN
      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FX(I,J,K,1)
               ROW_MAX_STK(I) = VAL
               IDX_MAX_STK(I) = 1
               ROW_SUM_STK(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FX(I,J,K,M)
                  ROW_SUM_STK(I) = ROW_SUM_STK(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_STK(I)) THEN
                     ROW_MAX_STK(I) = VAL
                     IDX_MAX_STK(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_STK(I)
               FX(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FX(I,J,K,0) - ROW_SUM_STK(I)) + ROW_MAX_STK(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FY(I,J,K,1)
               ROW_MAX_STK(I) = VAL
               IDX_MAX_STK(I) = 1
               ROW_SUM_STK(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FY(I,J,K,M)
                  ROW_SUM_STK(I) = ROW_SUM_STK(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_STK(I)) THEN
                     ROW_MAX_STK(I) = VAL
                     IDX_MAX_STK(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_STK(I)
               FY(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FY(I,J,K,0) - ROW_SUM_STK(I)) + ROW_MAX_STK(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FZ(I,J,K,1)
               ROW_MAX_STK(I) = VAL
               IDX_MAX_STK(I) = 1
               ROW_SUM_STK(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FZ(I,J,K,M)
                  ROW_SUM_STK(I) = ROW_SUM_STK(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_STK(I)) THEN
                     ROW_MAX_STK(I) = VAL
                     IDX_MAX_STK(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_STK(I)
               FZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FZ(I,J,K,0) - ROW_SUM_STK(I)) + ROW_MAX_STK(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
   ELSE
      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FX(I,J,K,1)
               ROW_MAX_HEAP(I) = VAL
               IDX_MAX_HEAP(I) = 1
               ROW_SUM_HEAP(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FX(I,J,K,M)
                  ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_HEAP(I)) THEN
                     ROW_MAX_HEAP(I) = VAL
                     IDX_MAX_HEAP(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_HEAP(I)
               FX(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FX(I,J,K,0) - ROW_SUM_HEAP(I)) + ROW_MAX_HEAP(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FY(I,J,K,1)
               ROW_MAX_HEAP(I) = VAL
               IDX_MAX_HEAP(I) = 1
               ROW_SUM_HEAP(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FY(I,J,K,M)
                  ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_HEAP(I)) THEN
                     ROW_MAX_HEAP(I) = VAL
                     IDX_MAX_HEAP(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_HEAP(I)
               FY(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FY(I,J,K,0) - ROW_SUM_HEAP(I)) + ROW_MAX_HEAP(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FZ(I,J,K,1)
               ROW_MAX_HEAP(I) = VAL
               IDX_MAX_HEAP(I) = 1
               ROW_SUM_HEAP(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FZ(I,J,K,M)
                  ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_HEAP(I)) THEN
                     ROW_MAX_HEAP(I) = VAL
                     IDX_MAX_HEAP(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_HEAP(I)
               FZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FZ(I,J,K,0) - ROW_SUM_HEAP(I)) + ROW_MAX_HEAP(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
      DEALLOCATE(ROW_SUM_HEAP,ROW_MAX_HEAP,IDX_MAX_HEAP)
   ENDIF
   !$OMP END PARALLEL

ENDIF FACE_CORRECTION_IF

T_USED(3)=T_USED(3)+CURRENT_TIME()-TNOW

END SUBROUTINE MASS_FINITE_DIFFERENCES


!> \brief Update the species mass fractions and density
!> \param T Simulation time (s)
!> \param DT Time step (s)
!> \param NM Mesh index

SUBROUTINE DENSITY(T,DT,NM,COMPUTE_REGION)

USE MANUFACTURED_SOLUTIONS, ONLY: VD2D_MMS_Z_OF_RHO,VD2D_MMS_Z_SRC,UF_MMS,WF_MMS,VD2D_MMS_RHO_OF_Z,VD2D_MMS_Z_SRC
USE SOOT_ROUTINES, ONLY: SETTLING_VELOCITY
USE CC_SCALARS, ONLY : ROTATED_CUBE_RHS_ZZ
USE APPLE_GPU, ONLY: APPLE_MASS_GET_F32_FLUX
USE ISO_C_BINDING, ONLY: C_FLOAT

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
INTEGER, INTENT(IN), OPTIONAL :: COMPUTE_REGION
REAL(EB) :: TNOW,RHS,Q_Z,XHAT,ZHAT,RSUM_LOC,RRHO,RHOP_LOC,ZZ_VAL
LOGICAL :: NEED_CLIP,USE_F32_FLUX
INTEGER :: I,J,K,N,IW,REGION
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: DEL_RHO_D_DEL_Z__0
REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW
REAL(C_FLOAT), POINTER, DIMENSION(:,:,:,:) :: FX_F32,FY_F32,FZ_F32
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

IF (SOLID_PHASE_ONLY) RETURN
REGION = 0
IF (PRESENT(COMPUTE_REGION)) REGION = COMPUTE_REGION

! If the RHS of the continuity equation does not yet satisfy the divergence constraint, return.
! This is typical of the case where an initial velocity field is specified by the user.

SELECT CASE (PERIODIC_TEST)
   CASE DEFAULT
      IF (ICYC<=1) RETURN
   CASE (5,8)
      RETURN
   CASE (4,7,11,21,22)
END SELECT

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (REGION==2) THEN
   CALL DENSITY_EOS_BOX(3, IBAR-2, 3, JBAR-2, 3, KBAR-2, PREDICTOR)
   T_USED(3)=T_USED(3)+CURRENT_TIME()-TNOW
   RETURN
ENDIF

UU=>WORK_U
VV=>WORK_V
WW=>WORK_W
DEL_RHO_D_DEL_Z__0=>SWORK4
USE_F32_FLUX = (.NOT. PREDICTOR .AND. .NOT. STORE_SPECIES_FLUX .AND. .NOT. CC_IBM .AND. NMESHES == 1 .AND. &
                .NOT. (ANY(SPECIES_MIXTURE%DEPOSITING) .AND. (GRAVITATIONAL_SETTLING .OR. THERMOPHORETIC_SETTLING)))
IF (USE_F32_FLUX) USE_F32_FLUX = APPLE_MASS_GET_F32_FLUX(NM, FX_F32, FY_F32, FZ_F32)

PREDICTOR_STEP: SELECT CASE (PREDICTOR)

CASE(.TRUE.) PREDICTOR_STEP

   IF (FIRST_PASS) THEN
      ! This IF is required because DEL_RHO_D_DEL_Z is updated to the next time level in divg within
      ! the CHANGE_TIME_STEP loop in main while we are determining the appropriate stable DT.
      IF (ANY(SPECIES_MIXTURE%DEPOSITING) .AND. (GRAVITATIONAL_SETTLING .OR. THERMOPHORETIC_SETTLING)) CALL SETTLING_VELOCITY(NM)
      DEL_RHO_D_DEL_Z__0 = DEL_RHO_D_DEL_Z
   ENDIF

   ! Correct boundary velocity at wall cells

   UU=U
   VV=V
   WW=W

   !$OMP PARALLEL IF(IBAR*JBAR*KBAR>=16384)

   !$OMP DO PRIVATE(IW,WC,BC)
   WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS
      WC=>WALL(IW)
      IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE WALL_LOOP
      BC=>BOUNDARY_COORD(WC%BC_INDEX)
      SELECT CASE(BC%IOR)
         CASE( 1); UU(BC%IIG-1,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
         CASE(-1); UU(BC%IIG  ,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
         CASE( 2); VV(BC%IIG  ,BC%JJG-1,BC%KKG  ) = UVW_SAVE(IW)
         CASE(-2); VV(BC%IIG  ,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
         CASE( 3); WW(BC%IIG  ,BC%JJG  ,BC%KKG-1) = UVW_SAVE(IW)
         CASE(-3); WW(BC%IIG  ,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
      END SELECT
   ENDDO WALL_LOOP
   !$OMP END DO

   ! Predictor step for mass density

   IF (USE_F32_FLUX) THEN
      !$OMP DO COLLAPSE(2) SCHEDULE(STATIC) PRIVATE(N,I,J,K,RHS)
      DO N=1,N_TOTAL_SCALARS
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
                  RHS = - DEL_RHO_D_DEL_Z__0(I,J,K,N) &
                      + (REAL(FX_F32(I,J,K,N),EB)*UU(I,J,K)*R(I) - REAL(FX_F32(I-1,J,K,N),EB)*UU(I-1,J,K)*R(I-1))*RDX(I)*RRN(I) &
                      + (REAL(FY_F32(I,J,K,N),EB)*VV(I,J,K)      - REAL(FY_F32(I,J-1,K,N),EB)*VV(I,J-1,K)       )*RDY(J)        &
                      + (REAL(FZ_F32(I,J,K,N),EB)*WW(I,J,K)      - REAL(FZ_F32(I,J,K-1,N),EB)*WW(I,J,K-1)       )*RDZ(K)
                  ZZS(I,J,K,N) = RHO(I,J,K)*ZZ(I,J,K,N) - DT*RHS
               ENDDO
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   ELSE
      !$OMP DO COLLAPSE(2) SCHEDULE(STATIC) PRIVATE(N,I,J,K,RHS)
      DO N=1,N_TOTAL_SCALARS
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
                  RHS = - DEL_RHO_D_DEL_Z__0(I,J,K,N) &
                      + (FX(I,J,K,N)*UU(I,J,K)*R(I) - FX(I-1,J,K,N)*UU(I-1,J,K)*R(I-1))*RDX(I)*RRN(I) &
                      + (FY(I,J,K,N)*VV(I,J,K)      - FY(I,J-1,K,N)*VV(I,J-1,K)       )*RDY(J)        &
                      + (FZ(I,J,K,N)*WW(I,J,K)      - FZ(I,J,K-1,N)*WW(I,J,K-1)       )*RDZ(K)
                  ZZS(I,J,K,N) = RHO(I,J,K)*ZZ(I,J,K,N) - DT*RHS
               ENDDO
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   ENDIF

   !$OMP END PARALLEL

   IF (STORE_SPECIES_FLUX) THEN
      DO N=1,N_TOTAL_SCALARS
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ADV_FX(I,J,K,N) = FX(I,J,K,N)*UU(I,J,K)
                  ADV_FY(I,J,K,N) = FY(I,J,K,N)*VV(I,J,K)
                  ADV_FZ(I,J,K,N) = FZ(I,J,K,N)*WW(I,J,K)
               ENDDO
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   ! Add gas production source term

   IF (ALLOCATED(MESHES(NM)%M_DOT_PPP)) ZZS(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES) = &
                                        ZZS(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES) + &
                                        DT*M_DOT_PPP(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES)

   ! Manufactured solution

   IF (PERIODIC_TEST==7) THEN
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               ! divergence from EOS
               XHAT = XC(I) - UF_MMS*T
               ZHAT = ZC(K) - WF_MMS*T
               Q_Z = VD2D_MMS_Z_SRC(XHAT,ZHAT,T)
               ZZS(I,J,K,1) = ZZS(I,J,K,1) - DT*Q_Z
               ZZS(I,J,K,2) = ZZS(I,J,K,2) + DT*Q_Z
            ENDDO
         ENDDO
      ENDDO
   ELSEIF(PERIODIC_TEST==21 .OR. PERIODIC_TEST==22 .OR. PERIODIC_TEST==23) THEN
      CALL ROTATED_CUBE_RHS_ZZ(T,DT,NM)
   ENDIF

   NEED_CLIP = .FALSE.

   !$OMP PARALLEL IF(IBAR*JBAR*KBAR>=16384)

   ! Get rho = sum(rho*Y_alpha) and track whether any non-solid cell requires mass/species clipping

   !$OMP DO SCHEDULE(STATIC) PRIVATE(I,J,K,N,RHOP_LOC,ZZ_VAL) REDUCTION(.OR.:NEED_CLIP)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            RHOP_LOC = 0._EB
            DO N=1,N_TRACKED_SPECIES
               RHOP_LOC = RHOP_LOC + ZZS(I,J,K,N)
            ENDDO
            RHOS(I,J,K) = RHOP_LOC
            IF (.NOT.(RHOP_LOC>=RHOMIN .AND. RHOP_LOC<=RHOMAX)) THEN
               NEED_CLIP = .TRUE.
            ELSEIF (N_TRACKED_SPECIES>1) THEN
               DO N=1,N_TRACKED_SPECIES
                  ZZ_VAL = ZZS(I,J,K,N)
                  IF (.NOT.(ZZ_VAL>=0._EB .AND. ZZ_VAL<=RHOP_LOC)) NEED_CLIP = .TRUE.
               ENDDO
            ENDIF
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO

   ! Check mass density for positivity (skipped in O(1) when all cells are in bounds) and predict PBAR_S

   !$OMP SINGLE
   IF (NEED_CLIP) THEN
      CALL CHECK_MASS_DENSITY
   ELSE
      CLIP_RHOMIN = .FALSE.
      CLIP_RHOMAX = .FALSE.
   ENDIF
   DO I=1,N_ZONE
      PBAR_S(:,I) = PBAR(:,I) + D_PBAR_DT(I)*DT
   ENDDO
   !$OMP END SINGLE

   ! Fused pass: extract Y_n = (rho*Y_n)/rho (with hoisted 1/rho), clip passive scalars,
   ! compute molecular weight term RSUM=R0*SUM(Y_i/W_i), and predicted temperature from EOS.

   IF (REGION==0) THEN
      !$OMP DO SCHEDULE(STATIC) PRIVATE(I,J,K,N,RRHO,ZZ_VAL,RSUM_LOC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
               RRHO = 1._EB/RHOS(I,J,K)
               RSUM_LOC = 0._EB
               DO N=1,N_TRACKED_SPECIES
                  ZZ_VAL = ZZS(I,J,K,N)*RRHO
                  ZZS(I,J,K,N) = ZZ_VAL
                  RSUM_LOC = RSUM_LOC + MWR_Z(N)*ZZ_VAL
               ENDDO
               DO N=N_TRACKED_SPECIES+1,N_TOTAL_SCALARS
                  ZZS(I,J,K,N) = ZZS(I,J,K,N)*RRHO
               ENDDO
               IF (N_PASSIVE_SCALARS>0) ZZS(I,J,K,ZETA_INDEX) = MAX(0._EB,MIN(1._EB,ZZS(I,J,K,ZETA_INDEX)))
               RSUM(I,J,K) = R0*RSUM_LOC
               TMP(I,J,K)  = PBAR_S(K,PRESSURE_ZONE(I,J,K))*RRHO/RSUM(I,J,K)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   ENDIF

   !$OMP END PARALLEL

   IF (REGION==1) THEN
      CALL DENSITY_EOS_BOX(1, IBAR,   1, JBAR,   1,      2,      .TRUE.)
      CALL DENSITY_EOS_BOX(1, IBAR,   1, JBAR,   KBAR-1, KBAR,   .TRUE.)
      CALL DENSITY_EOS_BOX(1, IBAR,   1, 2,      3,      KBAR-2, .TRUE.)
      CALL DENSITY_EOS_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2, .TRUE.)
      CALL DENSITY_EOS_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2, .TRUE.)
      CALL DENSITY_EOS_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2, .TRUE.)
   ENDIF

CASE(.FALSE.) PREDICTOR_STEP  ! CORRECTOR step

   ! Correct boundary velocity at wall cells

   UU=US
   VV=VS
   WW=WS

   !$OMP PARALLEL IF(IBAR*JBAR*KBAR>=16384)

   !$OMP DO PRIVATE(IW,WC,EWC,BC)
   WALL_LOOP_2: DO IW=1,N_EXTERNAL_WALL_CELLS
      WC => WALL(IW)
      EWC => EXTERNAL_WALL(IW)
      IF (EWC%BOUNDARY_TYPE_PREVIOUS/=INTERPOLATED_BOUNDARY) CYCLE WALL_LOOP_2
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      SELECT CASE(BC%IOR)
         CASE( 1); UU(BC%IIG-1,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
         CASE(-1); UU(BC%IIG  ,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
         CASE( 2); VV(BC%IIG  ,BC%JJG-1,BC%KKG  ) = UVW_SAVE(IW)
         CASE(-2); VV(BC%IIG  ,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
         CASE( 3); WW(BC%IIG  ,BC%JJG  ,BC%KKG-1) = UVW_SAVE(IW)
         CASE(-3); WW(BC%IIG  ,BC%JJG  ,BC%KKG  ) = UVW_SAVE(IW)
      END SELECT
   ENDDO WALL_LOOP_2
   !$OMP END DO

   !$OMP SINGLE
   IF (ANY(SPECIES_MIXTURE%DEPOSITING) .AND. (GRAVITATIONAL_SETTLING .OR. THERMOPHORETIC_SETTLING)) CALL SETTLING_VELOCITY(NM)
   !$OMP END SINGLE

   ! Compute species mass density at the next time step

   IF (USE_F32_FLUX) THEN
      !$OMP DO COLLAPSE(2) SCHEDULE(STATIC) PRIVATE(N,I,J,K,RHS)
      DO N=1,N_TOTAL_SCALARS
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
                  RHS = - DEL_RHO_D_DEL_Z(I,J,K,N) &
                      + (REAL(FX_F32(I,J,K,N),EB)*UU(I,J,K)*R(I) - REAL(FX_F32(I-1,J,K,N),EB)*UU(I-1,J,K)*R(I-1))*RDX(I)*RRN(I) &
                      + (REAL(FY_F32(I,J,K,N),EB)*VV(I,J,K)      - REAL(FY_F32(I,J-1,K,N),EB)*VV(I,J-1,K)       )*RDY(J)        &
                      + (REAL(FZ_F32(I,J,K,N),EB)*WW(I,J,K)      - REAL(FZ_F32(I,J,K-1,N),EB)*WW(I,J,K-1)       )*RDZ(K)
                  ZZ(I,J,K,N) = .5_EB*( RHO(I,J,K)*ZZ(I,J,K,N) + RHOS(I,J,K)*ZZS(I,J,K,N) - DT*RHS )
               ENDDO
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   ELSE
      !$OMP DO COLLAPSE(2) SCHEDULE(STATIC) PRIVATE(N,I,J,K,RHS)
      DO N=1,N_TOTAL_SCALARS
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
                  RHS = - DEL_RHO_D_DEL_Z(I,J,K,N) &
                      + (FX(I,J,K,N)*UU(I,J,K)*R(I) - FX(I-1,J,K,N)*UU(I-1,J,K)*R(I-1))*RDX(I)*RRN(I) &
                      + (FY(I,J,K,N)*VV(I,J,K)      - FY(I,J-1,K,N)*VV(I,J-1,K)       )*RDY(J)        &
                      + (FZ(I,J,K,N)*WW(I,J,K)      - FZ(I,J,K-1,N)*WW(I,J,K-1)       )*RDZ(K)
                  ZZ(I,J,K,N) = .5_EB*( RHO(I,J,K)*ZZ(I,J,K,N) + RHOS(I,J,K)*ZZS(I,J,K,N) - DT*RHS )
               ENDDO
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   ENDIF

   !$OMP END PARALLEL

   ! Add gas production source term

   IF (ALLOCATED(MESHES(NM)%M_DOT_PPP)) THEN
      ZZ(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES) = ZZ(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES) + &
                                                     0.5_EB*DT*M_DOT_PPP(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES)
      IF (.NOT. CC_IBM) THEN ! We will use these for Regular cells in cut-cell region in CC_DENSITY.
         M_DOT_PPP = 0._EB
         D_SOURCE  = 0._EB
      ENDIF
   ENDIF

   IF (STORE_SPECIES_FLUX) THEN
      DO N=1,N_TOTAL_SCALARS
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ADV_FX(I,J,K,N) = 0.5_EB*( ADV_FX(I,J,K,N) + FX(I,J,K,N)*UU(I,J,K) )
                  ADV_FY(I,J,K,N) = 0.5_EB*( ADV_FY(I,J,K,N) + FY(I,J,K,N)*VV(I,J,K) )
                  ADV_FZ(I,J,K,N) = 0.5_EB*( ADV_FZ(I,J,K,N) + FZ(I,J,K,N)*WW(I,J,K) )
               ENDDO
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   ! Manufactured solution

   IF (PERIODIC_TEST==7) THEN
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               ! divergence from EOS
               XHAT = XC(I) - UF_MMS*T
               ZHAT = ZC(K) - WF_MMS*T
               Q_Z = VD2D_MMS_Z_SRC(XHAT,ZHAT,T)
               ZZ(I,J,K,1) = ZZ(I,J,K,1) - .5_EB*DT*Q_Z
               ZZ(I,J,K,2) = ZZ(I,J,K,2) + .5_EB*DT*Q_Z
            ENDDO
         ENDDO
      ENDDO
   ELSEIF(PERIODIC_TEST==21 .OR. PERIODIC_TEST==22 .OR. PERIODIC_TEST==23) THEN
      CALL ROTATED_CUBE_RHS_ZZ(T,DT,NM)
   ENDIF

   ! Get rho = sum(rho*Y_alpha) and track whether any non-solid cell requires mass/species clipping

   NEED_CLIP = .FALSE.

   !$OMP PARALLEL IF(IBAR*JBAR*KBAR>=16384)

   !$OMP DO SCHEDULE(STATIC) PRIVATE(I,J,K,N,RHOP_LOC,ZZ_VAL) REDUCTION(.OR.:NEED_CLIP)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            RHOP_LOC = 0._EB
            DO N=1,N_TRACKED_SPECIES
               RHOP_LOC = RHOP_LOC + ZZ(I,J,K,N)
            ENDDO
            RHO(I,J,K) = RHOP_LOC
            IF (.NOT.(RHOP_LOC>=RHOMIN .AND. RHOP_LOC<=RHOMAX)) THEN
               NEED_CLIP = .TRUE.
            ELSEIF (N_TRACKED_SPECIES>1) THEN
               DO N=1,N_TRACKED_SPECIES
                  ZZ_VAL = ZZ(I,J,K,N)
                  IF (.NOT.(ZZ_VAL>=0._EB .AND. ZZ_VAL<=RHOP_LOC)) NEED_CLIP = .TRUE.
               ENDDO
            ENDIF
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO

   ! Check mass density for positivity (skipped in O(1) when all cells are in bounds) and correct PBAR

   !$OMP SINGLE
   IF (NEED_CLIP) THEN
      CALL CHECK_MASS_DENSITY
   ELSE
      CLIP_RHOMIN = .FALSE.
      CLIP_RHOMAX = .FALSE.
   ENDIF
   DO I=1,N_ZONE
      PBAR(:,I) = 0.5_EB*(PBAR(:,I) + PBAR_S(:,I) + D_PBAR_DT_S(I)*DT)
   ENDDO
   !$OMP END SINGLE

   ! Fused pass: extract Y_n = (rho*Y_n)/rho (with hoisted 1/rho), clip passive scalars,
   ! compute molecular weight term RSUM=R0*SUM(Y_i/W_i), and temperature from EOS.

   IF (REGION==0) THEN
      !$OMP DO SCHEDULE(STATIC) PRIVATE(I,J,K,N,RRHO,ZZ_VAL,RSUM_LOC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
               RRHO = 1._EB/RHO(I,J,K)
               RSUM_LOC = 0._EB
               DO N=1,N_TRACKED_SPECIES
                  ZZ_VAL = ZZ(I,J,K,N)*RRHO
                  ZZ(I,J,K,N) = ZZ_VAL
                  RSUM_LOC = RSUM_LOC + MWR_Z(N)*ZZ_VAL
               ENDDO
               DO N=N_TRACKED_SPECIES+1,N_TOTAL_SCALARS
                  ZZ(I,J,K,N) = ZZ(I,J,K,N)*RRHO
               ENDDO
               IF (N_PASSIVE_SCALARS>0) ZZ(I,J,K,ZETA_INDEX) = MAX(0._EB,MIN(1._EB,ZZ(I,J,K,ZETA_INDEX)))
               RSUM(I,J,K) = R0*RSUM_LOC
               TMP(I,J,K)  = PBAR(K,PRESSURE_ZONE(I,J,K))*RRHO/RSUM(I,J,K)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   ENDIF

   !$OMP END PARALLEL

   IF (REGION==1) THEN
      CALL DENSITY_EOS_BOX(1, IBAR,   1, JBAR,   1,      2,      .FALSE.)
      CALL DENSITY_EOS_BOX(1, IBAR,   1, JBAR,   KBAR-1, KBAR,   .FALSE.)
      CALL DENSITY_EOS_BOX(1, IBAR,   1, 2,      3,      KBAR-2, .FALSE.)
      CALL DENSITY_EOS_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2, .FALSE.)
      CALL DENSITY_EOS_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2, .FALSE.)
      CALL DENSITY_EOS_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2, .FALSE.)
   ENDIF

END SELECT PREDICTOR_STEP

T_USED(3)=T_USED(3)+CURRENT_TIME()-TNOW

CONTAINS

!> \brief Redistribute mass from cells below or above the density cut-off limits
!> \details Do not apply OpenMP to this routine

SUBROUTINE CHECK_MASS_DENSITY

USE CC_SCALARS, ONLY: CC_REGION_OR_SOLID,CC_CLOSE_FACES
REAL(EB) :: MASS_N(-3:3),CONST,MASS_C,RHO_ZZ_CUT,RHO_CUT,VC(-3:3),SIGN_FACTOR,SUM_MASS_N,VC1(-3:3),&
            RHO_ZZ_MIN,RHO_ZZ_MAX,SUM_RHO_ZZ,RHO_ZZ_TEST
INTEGER :: IC
LOGICAL :: CLIP_RHO_ZZ(N_TRACKED_SPECIES),FACE_OPEN(-3:3),CC_SKIP
REAL(EB), POINTER, DIMENSION(:,:,:) :: DELTA_RHO,DELTA_RHO_ZZ,RHOP
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: RHO_ZZ

DELTA_RHO => WORK4
DELTA_RHO =  0._EB
CLIP_RHOMIN = .FALSE.
CLIP_RHOMAX = .FALSE.

CC_SKIP = CC_IBM .AND. ALLOCATED(MESHES(NM)%CCVAR)
IF (PREDICTOR) THEN
   RHO_ZZ => ZZS  ! At this stage of the time step, ZZS is actually RHOS*ZZS
   RHOP   => RHOS
ELSE
   RHO_ZZ => ZZ   ! At this stage of the time step, ZZ is actually RHO*ZZ
   RHOP   => RHO
ENDIF

! Correct density

DO K=1,KBAR
   DO J=1,JBAR
      VC1( 0)  = DY(J)  *DZ(K)
      VC1(-1)  = VC1( 0)
      VC1( 1)  = VC1( 0)
      VC1(-2)  = DY(J-1)*DZ(K)
      VC1( 2)  = DY(J+1)*DZ(K)
      VC1(-3)  = DY(J)  *DZ(K-1)
      VC1( 3)  = DY(J)  *DZ(K+1)
      DO I=1,IBAR
         IF (RHOP(I,J,K)>=RHOMIN .AND. RHOP(I,J,K)<=RHOMAX) CYCLE
         IC = CELL_INDEX(I,J,K)
         IF (CELL(IC)%SOLID) CYCLE
         IF (CC_SKIP) THEN
            IF (CC_REGION_OR_SOLID(I,J,K)) CYCLE
         ENDIF
         IF (RHOP(I,J,K)<RHOMIN) THEN
            RHO_CUT = RHOMIN
            SIGN_FACTOR = 1._EB
            CLIP_RHOMIN = .TRUE.
         ELSE
            RHO_CUT = RHOMAX
            SIGN_FACTOR = -1._EB
            CLIP_RHOMAX = .TRUE.
         ENDIF
         MASS_N = 0._EB
         VC( 0)  = DX(I)  * VC1( 0)
         VC(-1)  = DX(I-1)* VC1(-1)
         VC( 1)  = DX(I+1)* VC1( 1)
         VC(-2)  = DX(I)  * VC1(-2)
         VC( 2)  = DX(I)  * VC1( 2)
         VC(-3)  = DX(I)  * VC1(-3)
         VC( 3)  = DX(I)  * VC1( 3)

         FACE_OPEN = CELL(IC)%WALL_INDEX(-3:3)==0
         IF (CC_SKIP) CALL CC_CLOSE_FACES(I,J,K,FACE_OPEN)
         IF (FACE_OPEN(-1)) MASS_N(-1) = ABS(MIN(RHOMAX,MAX(RHOMIN,RHOP(I-1,J,K)))-RHO_CUT)*VC(-1)
         IF (FACE_OPEN( 1)) MASS_N( 1) = ABS(MIN(RHOMAX,MAX(RHOMIN,RHOP(I+1,J,K)))-RHO_CUT)*VC( 1)
         IF (FACE_OPEN(-2)) MASS_N(-2) = ABS(MIN(RHOMAX,MAX(RHOMIN,RHOP(I,J-1,K)))-RHO_CUT)*VC(-2)
         IF (FACE_OPEN( 2)) MASS_N( 2) = ABS(MIN(RHOMAX,MAX(RHOMIN,RHOP(I,J+1,K)))-RHO_CUT)*VC( 2)
         IF (FACE_OPEN(-3)) MASS_N(-3) = ABS(MIN(RHOMAX,MAX(RHOMIN,RHOP(I,J,K-1)))-RHO_CUT)*VC(-3)
         IF (FACE_OPEN( 3)) MASS_N( 3) = ABS(MIN(RHOMAX,MAX(RHOMIN,RHOP(I,J,K+1)))-RHO_CUT)*VC( 3)
         SUM_MASS_N = SUM(MASS_N); IF (SUM_MASS_N<=TWO_EPSILON_EB) CYCLE

         MASS_C = ABS(RHO_CUT-RHOP(I,J,K))*VC(0)
         CONST = SIGN_FACTOR*MIN(1._EB,MASS_C/SUM_MASS_N)
         DELTA_RHO(I,J,K)   = DELTA_RHO(I,J,K)   + CONST*SUM_MASS_N/VC( 0)
         DELTA_RHO(I-1,J,K) = DELTA_RHO(I-1,J,K) - CONST*MASS_N(-1)/VC(-1)
         DELTA_RHO(I+1,J,K) = DELTA_RHO(I+1,J,K) - CONST*MASS_N( 1)/VC( 1)
         DELTA_RHO(I,J-1,K) = DELTA_RHO(I,J-1,K) - CONST*MASS_N(-2)/VC(-2)
         DELTA_RHO(I,J+1,K) = DELTA_RHO(I,J+1,K) - CONST*MASS_N( 2)/VC( 2)
         DELTA_RHO(I,J,K-1) = DELTA_RHO(I,J,K-1) - CONST*MASS_N(-3)/VC(-3)
         DELTA_RHO(I,J,K+1) = DELTA_RHO(I,J,K+1) - CONST*MASS_N( 3)/VC( 3)
      ENDDO
   ENDDO
ENDDO

! Assign excess/deficit mass to neighboring cells if clipping has been done.

IF (CLIP_RHOMIN .OR. CLIP_RHOMAX) THEN
   IF (CC_SKIP) THEN
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               IF (CC_REGION_OR_SOLID(I,J,K)) CYCLE
               RHOP(I,J,K) = MIN(RHOMAX,MAX(RHOMIN,RHOP(I,J,K)+DELTA_RHO(I,J,K)))
            ENDDO
         ENDDO
      ENDDO
   ELSE
      RHOP(1:IBAR,1:JBAR,1:KBAR) = MIN(RHOMAX,MAX(RHOMIN,RHOP(1:IBAR,1:JBAR,1:KBAR)+DELTA_RHO(1:IBAR,1:JBAR,1:KBAR)))
   ENDIF
ENDIF

! If there is only one gas species, set rho*Z=rho and return.

IF (N_TRACKED_SPECIES==1) THEN
   IF (CLIP_RHOMIN .OR. CLIP_RHOMAX) THEN
      IF (CC_SKIP) THEN
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF (CC_REGION_OR_SOLID(I,J,K)) CYCLE
                  RHO_ZZ(I,J,K,1) = RHOP(I,J,K)
               ENDDO
            ENDDO
         ENDDO
      ELSE
         RHO_ZZ(1:IBAR,1:JBAR,1:KBAR,1) = RHOP(1:IBAR,1:JBAR,1:KBAR)
      ENDIF
   ENDIF
   RETURN
ENDIF

! Correct species mass density

RHO_ZZ_MIN = 0._EB
CLIP_RHO_ZZ = .FALSE.

SPECIES_LOOP: DO N=1,N_TRACKED_SPECIES

   DELTA_RHO_ZZ => WORK5
   DELTA_RHO_ZZ = 0._EB

   DO K=1,KBAR
      DO J=1,JBAR
         VC1( 0)  = DY(J)  *DZ(K)
         VC1(-1)  = VC1( 0)
         VC1( 1)  = VC1( 0)
         VC1(-2)  = DY(J-1)*DZ(K)
         VC1( 2)  = DY(J+1)*DZ(K)
         VC1(-3)  = DY(J)  *DZ(K-1)
         VC1( 3)  = DY(J)  *DZ(K+1)
         DO I=1,IBAR

            IC = CELL_INDEX(I,J,K)
            IF (CELL(IC)%SOLID) CYCLE

            RHO_ZZ_MAX = RHOP(I,J,K)
            IF (RHO_ZZ(I,J,K,N)>=RHO_ZZ_MIN .AND. RHO_ZZ(I,J,K,N)<=RHO_ZZ_MAX) CYCLE
            IF (CC_SKIP) THEN
               IF (CC_REGION_OR_SOLID(I,J,K)) CYCLE
            ENDIF
            CLIP_RHO_ZZ(N) = .TRUE.
            IF (RHO_ZZ(I,J,K,N)<RHO_ZZ_MIN) THEN
               RHO_ZZ_CUT = RHO_ZZ_MIN
               SIGN_FACTOR = 1._EB
            ELSE
               RHO_ZZ_CUT = RHO_ZZ_MAX
               SIGN_FACTOR = -1._EB
            ENDIF
            MASS_N = 0._EB
            VC( 0)  = DX(I)  * VC1( 0)
            VC(-1)  = DX(I-1)* VC1(-1)
            VC( 1)  = DX(I+1)* VC1( 1)
            VC(-2)  = DX(I)  * VC1(-2)
            VC( 2)  = DX(I)  * VC1( 2)
            VC(-3)  = DX(I)  * VC1(-3)
            VC( 3)  = DX(I)  * VC1( 3)

            FACE_OPEN = CELL(IC)%WALL_INDEX(-3:3)==0
            IF (CC_SKIP) CALL CC_CLOSE_FACES(I,J,K,FACE_OPEN)
            IF (FACE_OPEN(-1)) MASS_N(-1) = ABS(MIN(RHO_ZZ_MAX,MAX(RHO_ZZ_MIN,RHO_ZZ(I-1,J,K,N)))-RHO_ZZ_CUT)*VC(-1)
            IF (FACE_OPEN( 1)) MASS_N( 1) = ABS(MIN(RHO_ZZ_MAX,MAX(RHO_ZZ_MIN,RHO_ZZ(I+1,J,K,N)))-RHO_ZZ_CUT)*VC( 1)
            IF (FACE_OPEN(-2)) MASS_N(-2) = ABS(MIN(RHO_ZZ_MAX,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J-1,K,N)))-RHO_ZZ_CUT)*VC(-2)
            IF (FACE_OPEN( 2)) MASS_N( 2) = ABS(MIN(RHO_ZZ_MAX,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J+1,K,N)))-RHO_ZZ_CUT)*VC( 2)
            IF (FACE_OPEN(-3)) MASS_N(-3) = ABS(MIN(RHO_ZZ_MAX,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J,K-1,N)))-RHO_ZZ_CUT)*VC(-3)
            IF (FACE_OPEN( 3)) MASS_N( 3) = ABS(MIN(RHO_ZZ_MAX,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J,K+1,N)))-RHO_ZZ_CUT)*VC( 3)
            SUM_MASS_N = SUM(MASS_N); IF (SUM_MASS_N<=TWO_EPSILON_EB) CYCLE

            MASS_C = ABS(RHO_ZZ_CUT-RHO_ZZ(I,J,K,N))*VC(0)
            CONST = SIGN_FACTOR*MIN(1._EB,MASS_C/SUM_MASS_N)
            DELTA_RHO_ZZ(I,J,K)   = DELTA_RHO_ZZ(I,J,K)   + CONST*SUM_MASS_N/VC( 0)
            DELTA_RHO_ZZ(I-1,J,K) = DELTA_RHO_ZZ(I-1,J,K) - CONST*MASS_N(-1)/VC(-1)
            DELTA_RHO_ZZ(I+1,J,K) = DELTA_RHO_ZZ(I+1,J,K) - CONST*MASS_N( 1)/VC( 1)
            DELTA_RHO_ZZ(I,J-1,K) = DELTA_RHO_ZZ(I,J-1,K) - CONST*MASS_N(-2)/VC(-2)
            DELTA_RHO_ZZ(I,J+1,K) = DELTA_RHO_ZZ(I,J+1,K) - CONST*MASS_N( 2)/VC( 2)
            DELTA_RHO_ZZ(I,J,K-1) = DELTA_RHO_ZZ(I,J,K-1) - CONST*MASS_N(-3)/VC(-3)
            DELTA_RHO_ZZ(I,J,K+1) = DELTA_RHO_ZZ(I,J,K+1) - CONST*MASS_N( 3)/VC( 3)
         ENDDO
      ENDDO
   ENDDO

   IF (.NOT.CLIP_RHO_ZZ(N)) CYCLE

   ! Assign excess/deficit RHO_ZZ neighboring cells

   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CC_SKIP) THEN
               IF (CC_REGION_OR_SOLID(I,J,K)) CYCLE
            ENDIF
            RHO_ZZ(I,J,K,N) = MIN(RHOP(I,J,K),MAX(RHO_ZZ_MIN,RHO_ZZ(I,J,K,N)+DELTA_RHO_ZZ(I,J,K)))
         ENDDO
      ENDDO
   ENDDO

ENDDO SPECIES_LOOP

! If nothing has been clipped, return

IF (.NOT.CLIP_RHOMIN .AND. .NOT.CLIP_RHOMAX .AND. .NOT. ANY(CLIP_RHO_ZZ)) RETURN

! Final check of RHO_ZZ to ensure that ZZ(:,:,:,1:N_TRACKED_SPECIES) sums to 1

DO K=1,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
         IF (CC_SKIP) THEN
            IF (CC_REGION_OR_SOLID(I,J,K)) CYCLE
         ENDIF
         SUM_RHO_ZZ = SUM(RHO_ZZ(I,J,K,1:N_TRACKED_SPECIES))
         N = MAXLOC(RHO_ZZ(I,J,K,1:N_TRACKED_SPECIES),1)
         RHO_ZZ_TEST = RHO_ZZ(I,J,K,N) + RHOP(I,J,K) - SUM_RHO_ZZ
         IF (RHO_ZZ_TEST<0._EB .OR. RHO_ZZ_TEST>RHOP(I,J,K)) THEN  ! Renormalize the original set of RHO_ZZ
            RHO_ZZ(I,J,K,1:N_TRACKED_SPECIES) = RHOP(I,J,K) * RHO_ZZ(I,J,K,1:N_TRACKED_SPECIES)/SUM_RHO_ZZ
         ELSE  ! Absorb mass deficit/excess into largest RHO_ZZ
            RHO_ZZ(I,J,K,N) = RHO_ZZ_TEST
         ENDIF
      ENDDO
   ENDDO
ENDDO

END SUBROUTINE CHECK_MASS_DENSITY

SUBROUTINE DENSITY_EOS_BOX(I1,I2,J1,J2,K1,K2,IS_PRED)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
LOGICAL, INTENT(IN) :: IS_PRED
INTEGER :: II,JJ,KK,NN
REAL(EB) :: L_RRHO,L_ZZ,L_RSUM
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
IF (IS_PRED) THEN
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK,NN,L_RRHO,L_ZZ,L_RSUM) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
   DO KK=K1,K2
      DO JJ=J1,J2
         DO II=I1,I2
            IF (CELL(CELL_INDEX(II,JJ,KK))%SOLID) CYCLE
            L_RRHO = 1._EB/RHOS(II,JJ,KK)
            L_RSUM = 0._EB
            DO NN=1,N_TRACKED_SPECIES
               L_ZZ = ZZS(II,JJ,KK,NN)*L_RRHO
               ZZS(II,JJ,KK,NN) = L_ZZ
               L_RSUM = L_RSUM + MWR_Z(NN)*L_ZZ
            ENDDO
            DO NN=N_TRACKED_SPECIES+1,N_TOTAL_SCALARS
               ZZS(II,JJ,KK,NN) = ZZS(II,JJ,KK,NN)*L_RRHO
            ENDDO
            IF (N_PASSIVE_SCALARS>0) ZZS(II,JJ,KK,ZETA_INDEX) = MAX(0._EB,MIN(1._EB,ZZS(II,JJ,KK,ZETA_INDEX)))
            RSUM(II,JJ,KK) = R0*L_RSUM
            TMP(II,JJ,KK)  = PBAR_S(KK,PRESSURE_ZONE(II,JJ,KK))*L_RRHO/RSUM(II,JJ,KK)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ELSE
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK,NN,L_RRHO,L_ZZ,L_RSUM) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
   DO KK=K1,K2
      DO JJ=J1,J2
         DO II=I1,I2
            IF (CELL(CELL_INDEX(II,JJ,KK))%SOLID) CYCLE
            L_RRHO = 1._EB/RHO(II,JJ,KK)
            L_RSUM = 0._EB
            DO NN=1,N_TRACKED_SPECIES
               L_ZZ = ZZ(II,JJ,KK,NN)*L_RRHO
               ZZ(II,JJ,KK,NN) = L_ZZ
               L_RSUM = L_RSUM + MWR_Z(NN)*L_ZZ
            ENDDO
            DO NN=N_TRACKED_SPECIES+1,N_TOTAL_SCALARS
               ZZ(II,JJ,KK,NN) = ZZ(II,JJ,KK,NN)*L_RRHO
            ENDDO
            IF (N_PASSIVE_SCALARS>0) ZZ(II,JJ,KK,ZETA_INDEX) = MAX(0._EB,MIN(1._EB,ZZ(II,JJ,KK,ZETA_INDEX)))
            RSUM(II,JJ,KK) = R0*L_RSUM
            TMP(II,JJ,KK)  = PBAR(KK,PRESSURE_ZONE(II,JJ,KK))*L_RRHO/RSUM(II,JJ,KK)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF
END SUBROUTINE DENSITY_EOS_BOX

END SUBROUTINE DENSITY

END MODULE MASS
