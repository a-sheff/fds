!> \brief Mass transport equations

MODULE MASS

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
!$ USE OMP_LIB

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

TYPE MASS_ZSLAB_BUF_TYPE
   REAL(EB), ALLOCATABLE :: BUF(:)
END TYPE MASS_ZSLAB_BUF_TYPE

TYPE MASS_WALL_SNAP_TYPE
   REAL(EB), ALLOCATABLE :: RHO_F(:)
   REAL(EB), ALLOCATABLE :: ZZ_F(:,:)
   REAL(EB), ALLOCATABLE :: DFU_W(:,:)
   REAL(EB), ALLOCATABLE :: DFU_O(:,:)
   INTEGER, ALLOCATABLE  :: W_FLAG(:),W_K(:),W_K2(:),O_I(:),O_J(:),O_K(:),O_AX(:)
   REAL(EB), ALLOCATABLE :: BND_FX0(:,:,:),BND_FX1(:,:,:)
   REAL(EB), ALLOCATABLE :: BND_FY0(:,:,:),BND_FY1(:,:,:)
   REAL(EB), ALLOCATABLE :: BND_FZ0(:,:,:),BND_FZ1(:,:,:)
END TYPE MASS_WALL_SNAP_TYPE

LOGICAL, SAVE :: MASS_ZSLAB_ENV_CHECKED = .FALSE.
LOGICAL, SAVE :: MASS_ZSLAB_ENABLED     = .TRUE.
LOGICAL, ALLOCATABLE, SAVE :: MASS_ZSLAB_DEFERRED(:)
TYPE(MASS_ZSLAB_BUF_TYPE), ALLOCATABLE, SAVE :: MASS_ZSLAB_POOL(:)
TYPE(MASS_WALL_SNAP_TYPE), ALLOCATABLE, SAVE :: MASS_WALL_SNAP(:)

PUBLIC MASS_FINITE_DIFFERENCES,DENSITY

CONTAINS


!> \brief Compute spatial differences for mass transport equations
!> \param NM Mesh index

SUBROUTINE MASS_FINITE_DIFFERENCES(NM)

USE MATH_FUNCTIONS, ONLY: GET_SCALAR_FACE_VALUE,SCALAR_FACE_VALUE
USE PHYSICAL_FUNCTIONS, ONLY: GET_MOLECULAR_WEIGHT
USE APPLE_GPU, ONLY: APPLE_MASS_FLUX_3D, APPLE_MASS_GET_F32_FLUX
USE OMP_TARGET_GPU, ONLY: OMP_GPU_IS_ACTIVE, OMP_GPU_MESH_IS_UNIFORM, OMP_GPU_SCALAR_FACE_FLUX
USE ISO_C_BINDING, ONLY: C_FLOAT

INTEGER, INTENT(IN) :: NM
INTEGER, PARAMETER :: N_STK = 512
REAL(EB) :: TNOW,MW_F,ZZ_GET(1:N_TRACKED_SPECIES),VAL,MWR_M,Q_FAR
REAL(EB) :: ROW_SUM_STK(0:N_STK),ROW_MAX_STK(0:N_STK)
INTEGER :: IDX_MAX_STK(0:N_STK)
REAL(EB), ALLOCATABLE :: ROW_SUM_HEAP(:),ROW_MAX_HEAP(:)
INTEGER, ALLOCATABLE :: IDX_MAX_HEAP(:)
LOGICAL :: USE_HEAP,GPU_FLUX_DONE,OMP_FLUX_DONE,OMP_UNIF_MESH,USE_ZERO_COPY,F32_ACTIVE,DEFER_ZSLAB
REAL(EB), TARGET, DIMENSION(0:3,0:3,0:3) :: F_WORK
REAL(EB), TARGET, DIMENSION(-1:3,-1:3,-1:3) :: U_WORK,Z_WORK
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: F_TEMP,U_TEMP,Z_TEMP,FX_P,FY_P,FZ_P
REAL(C_FLOAT), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: FX_F32,FY_F32,FZ_F32
INTEGER  :: I,J,K,N,M,IOR,IW,IW_OPP,IIG,JJG,KKG,II,JJ,KK,IC
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: UU,VV,WW,RHOP
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: ZZP
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: RHO_Z_P,RHO_RMW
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
   IF (ALLOCATED(MASS_ZSLAB_DEFERRED)) THEN
      IF (NM <= UBOUND(MASS_ZSLAB_DEFERRED,1)) MASS_ZSLAB_DEFERRED(NM) = .FALSE.
   ENDIF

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

OMP_UNIF_MESH = .FALSE.
IF (OMP_GPU_IS_ACTIVE()) OMP_UNIF_MESH = OMP_GPU_MESH_IS_UNIFORM(NM)

DEFER_ZSLAB = MASS_CAN_USE_ZSLAB() .AND. (.NOT. OMP_UNIF_MESH)
IF (.NOT.ALLOCATED(MASS_ZSLAB_DEFERRED)) THEN
   ALLOCATE(MASS_ZSLAB_DEFERRED(1:NMESHES))
   MASS_ZSLAB_DEFERRED = .FALSE.
ENDIF
MASS_ZSLAB_DEFERRED(NM) = DEFER_ZSLAB
IF (DEFER_ZSLAB) THEN
   T_USED(3) = T_USED(3) + CURRENT_TIME() - TNOW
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
   OMP_FLUX_DONE = .FALSE.
   IF (OMP_UNIF_MESH) CALL OMP_GPU_SCALAR_FACE_FLUX(UU,VV,WW,RHO_Z_P,FX_P,FY_P,FZ_P,IBAR,JBAR,KBAR,I_FLUX_LIMITER,OMP_FLUX_DONE)
   IF (.NOT. OMP_FLUX_DONE) THEN
      CALL GET_SCALAR_FACE_VALUE(UU,RHO_Z_P,FX_P,0,IBAR,1,JBAR,1,KBAR,1,I_FLUX_LIMITER)
      CALL GET_SCALAR_FACE_VALUE(VV,RHO_Z_P,FY_P,1,IBAR,0,JBAR,1,KBAR,2,I_FLUX_LIMITER)
      CALL GET_SCALAR_FACE_VALUE(WW,RHO_Z_P,FZ_P,1,IBAR,1,JBAR,0,KBAR,3,I_FLUX_LIMITER)
   ENDIF

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,IC,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK,Q_FAR)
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
               IF (.NOT.(CELL(CELL_INDEX(II+1,JJ,KK))%WALL_INDEX(+1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (II+2>IBAR .OR. IS_CLOSED_WALL_FACE(II+2,JJ,KK,+1)) THEN
                        Q_FAR = RHO_Z_P(II+2,JJ,KK)
                     ELSE
                        Q_FAR = RHO_Z_P(II+3,JJ,KK)
                     ENDIF
                     IF (UU(II+1,JJ,KK)>0._EB) THEN
                        FX(II+1,JJ,KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(II+1,JJ,KK),RHO_Z_P(II+1,JJ,KK), &
                           RHO_Z_P(II+2,JJ,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(II+1,JJ,KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II+2,JJ,KK,+1)) THEN
                        FX(II+1,JJ,KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(II+2,JJ,KK), &
                           RHO_Z_P(II+1,JJ,KK),RHO_Z_P(II+1,JJ,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(II+1,JJ,KK)>0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_Z_P(II+1,JJ,KK),RHO_Z_P(II+1:II+3,JJ,KK)/)
                     U_TEMP(1,1,1) = UU(II+1,JJ,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX(II+1,JJ,KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-1) OFF_WALL_SELECT_2
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF (.NOT.(CELL(CELL_INDEX(II-1,JJ,KK))%WALL_INDEX(-1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (II-2<1 .OR. IS_CLOSED_WALL_FACE(II-2,JJ,KK,-1)) THEN
                        Q_FAR = RHO_Z_P(II-2,JJ,KK)
                     ELSE
                        Q_FAR = RHO_Z_P(II-3,JJ,KK)
                     ENDIF
                     IF (UU(II-2,JJ,KK)<0._EB) THEN
                        FX(II-2,JJ,KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(II-1,JJ,KK),RHO_Z_P(II-1,JJ,KK), &
                           RHO_Z_P(II-2,JJ,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(II-2,JJ,KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II-2,JJ,KK,-1)) THEN
                        FX(II-2,JJ,KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(II-2,JJ,KK), &
                           RHO_Z_P(II-1,JJ,KK),RHO_Z_P(II-1,JJ,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(II-2,JJ,KK)<0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_Z_P(II-3:II-1,JJ,KK),RHO_Z_P(II-1,JJ,KK)/)
                     U_TEMP(1,1,1) = UU(II-2,JJ,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX(II-2,JJ,KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 2) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(II,JJ+1,KK))%WALL_INDEX(+2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (JJ+2>JBAR .OR. IS_CLOSED_WALL_FACE(II,JJ+2,KK,+2)) THEN
                        Q_FAR = RHO_Z_P(II,JJ+2,KK)
                     ELSE
                        Q_FAR = RHO_Z_P(II,JJ+3,KK)
                     ENDIF
                     IF (VV(II,JJ+1,KK)>0._EB) THEN
                        FY(II,JJ+1,KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(II,JJ+1,KK),RHO_Z_P(II,JJ+1,KK), &
                           RHO_Z_P(II,JJ+2,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(II,JJ+1,KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ+2,KK,+2)) THEN
                        FY(II,JJ+1,KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(II,JJ+2,KK), &
                           RHO_Z_P(II,JJ+1,KK),RHO_Z_P(II,JJ+1,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(II,JJ+1,KK)>0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_Z_P(II,JJ+1,KK),RHO_Z_P(II,JJ+1:JJ+3,KK)/)
                     U_TEMP(1,1,1) = VV(II,JJ+1,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY(II,JJ+1,KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-2) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(II,JJ-1,KK))%WALL_INDEX(-2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (JJ-2<1 .OR. IS_CLOSED_WALL_FACE(II,JJ-2,KK,-2)) THEN
                        Q_FAR = RHO_Z_P(II,JJ-2,KK)
                     ELSE
                        Q_FAR = RHO_Z_P(II,JJ-3,KK)
                     ENDIF
                     IF (VV(II,JJ-2,KK)<0._EB) THEN
                        FY(II,JJ-2,KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(II,JJ-1,KK),RHO_Z_P(II,JJ-1,KK), &
                           RHO_Z_P(II,JJ-2,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(II,JJ-2,KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ-2,KK,-2)) THEN
                        FY(II,JJ-2,KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(II,JJ-2,KK), &
                           RHO_Z_P(II,JJ-1,KK),RHO_Z_P(II,JJ-1,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(II,JJ-2,KK)<0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_Z_P(II,JJ-3:JJ-1,KK),RHO_Z_P(II,JJ-1,KK)/)
                     U_TEMP(1,1,1) = VV(II,JJ-2,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY(II,JJ-2,KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 3) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(II,JJ,KK+1))%WALL_INDEX(+3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (KK+2>KBAR .OR. IS_CLOSED_WALL_FACE(II,JJ,KK+2,+3)) THEN
                        Q_FAR = RHO_Z_P(II,JJ,KK+2)
                     ELSE
                        Q_FAR = RHO_Z_P(II,JJ,KK+3)
                     ENDIF
                     IF (WW(II,JJ,KK+1)>0._EB) THEN
                        FZ(II,JJ,KK+1,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(II,JJ,KK+1),RHO_Z_P(II,JJ,KK+1), &
                           RHO_Z_P(II,JJ,KK+2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(II,JJ,KK+1)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ,KK+2,+3)) THEN
                        FZ(II,JJ,KK+1,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(II,JJ,KK+2), &
                           RHO_Z_P(II,JJ,KK+1),RHO_Z_P(II,JJ,KK+1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(II,JJ,KK+1)>0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_Z_P(II,JJ,KK+1),RHO_Z_P(II,JJ,KK+1:KK+3)/)
                     U_TEMP(1,1,1) = WW(II,JJ,KK+1)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ(II,JJ,KK+1,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-3) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(II,JJ,KK-1))%WALL_INDEX(-3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (KK-2<1 .OR. IS_CLOSED_WALL_FACE(II,JJ,KK-2,-3)) THEN
                        Q_FAR = RHO_Z_P(II,JJ,KK-2)
                     ELSE
                        Q_FAR = RHO_Z_P(II,JJ,KK-3)
                     ENDIF
                     IF (WW(II,JJ,KK-2)<0._EB) THEN
                        FZ(II,JJ,KK-2,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(II,JJ,KK-1),RHO_Z_P(II,JJ,KK-1), &
                           RHO_Z_P(II,JJ,KK-2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(II,JJ,KK-2)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ,KK-2,-3)) THEN
                        FZ(II,JJ,KK-2,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(II,JJ,KK-2), &
                           RHO_Z_P(II,JJ,KK-1),RHO_Z_P(II,JJ,KK-1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(II,JJ,KK-2)<0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_Z_P(II,JJ,KK-3:KK-1),RHO_Z_P(II,JJ,KK-1)/)
                     U_TEMP(1,1,1) = WW(II,JJ,KK-2)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ(II,JJ,KK-2,N) = F_TEMP(1,1,1)
                  ENDIF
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

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,IC,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK,ZZ_GET,MW_F,Q_FAR)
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
               IF (.NOT.(CELL(CELL_INDEX(II+1,JJ,KK))%WALL_INDEX(+1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (II+2>IBAR .OR. IS_CLOSED_WALL_FACE(II+2,JJ,KK,+1)) THEN
                        Q_FAR = RHO_RMW(II+2,JJ,KK)
                     ELSE
                        Q_FAR = RHO_RMW(II+3,JJ,KK)
                     ENDIF
                     IF (UU(II+1,JJ,KK)>0._EB) THEN
                        FX(II+1,JJ,KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(II+1,JJ,KK),RHO_RMW(II+1,JJ,KK), &
                           RHO_RMW(II+2,JJ,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(II+1,JJ,KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II+2,JJ,KK,+1)) THEN
                        FX(II+1,JJ,KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(II+2,JJ,KK), &
                           RHO_RMW(II+1,JJ,KK),RHO_RMW(II+1,JJ,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(II+1,JJ,KK)>0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_RMW(II+1,JJ,KK),RHO_RMW(II+1:II+3,JJ,KK)/)
                     U_TEMP(1,1,1) = UU(II+1,JJ,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX(II+1,JJ,KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-1) OFF_WALL_SELECT_3
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF (.NOT.(CELL(CELL_INDEX(II-1,JJ,KK))%WALL_INDEX(-1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (II-2<1 .OR. IS_CLOSED_WALL_FACE(II-2,JJ,KK,-1)) THEN
                        Q_FAR = RHO_RMW(II-2,JJ,KK)
                     ELSE
                        Q_FAR = RHO_RMW(II-3,JJ,KK)
                     ENDIF
                     IF (UU(II-2,JJ,KK)<0._EB) THEN
                        FX(II-2,JJ,KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(II-1,JJ,KK),RHO_RMW(II-1,JJ,KK), &
                           RHO_RMW(II-2,JJ,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(II-2,JJ,KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II-2,JJ,KK,-1)) THEN
                        FX(II-2,JJ,KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(II-2,JJ,KK), &
                           RHO_RMW(II-1,JJ,KK),RHO_RMW(II-1,JJ,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(II-2,JJ,KK)<0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_RMW(II-3:II-1,JJ,KK),RHO_RMW(II-1,JJ,KK)/)
                     U_TEMP(1,1,1) = UU(II-2,JJ,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX(II-2,JJ,KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 2) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(II,JJ+1,KK))%WALL_INDEX(+2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (JJ+2>JBAR .OR. IS_CLOSED_WALL_FACE(II,JJ+2,KK,+2)) THEN
                        Q_FAR = RHO_RMW(II,JJ+2,KK)
                     ELSE
                        Q_FAR = RHO_RMW(II,JJ+3,KK)
                     ENDIF
                     IF (VV(II,JJ+1,KK)>0._EB) THEN
                        FY(II,JJ+1,KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(II,JJ+1,KK),RHO_RMW(II,JJ+1,KK), &
                           RHO_RMW(II,JJ+2,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(II,JJ+1,KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ+2,KK,+2)) THEN
                        FY(II,JJ+1,KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(II,JJ+2,KK), &
                           RHO_RMW(II,JJ+1,KK),RHO_RMW(II,JJ+1,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(II,JJ+1,KK)>0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_RMW(II,JJ+1,KK),RHO_RMW(II,JJ+1:JJ+3,KK)/)
                     U_TEMP(1,1,1) = VV(II,JJ+1,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY(II,JJ+1,KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-2) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(II,JJ-1,KK))%WALL_INDEX(-2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (JJ-2<1 .OR. IS_CLOSED_WALL_FACE(II,JJ-2,KK,-2)) THEN
                        Q_FAR = RHO_RMW(II,JJ-2,KK)
                     ELSE
                        Q_FAR = RHO_RMW(II,JJ-3,KK)
                     ENDIF
                     IF (VV(II,JJ-2,KK)<0._EB) THEN
                        FY(II,JJ-2,KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(II,JJ-1,KK),RHO_RMW(II,JJ-1,KK), &
                           RHO_RMW(II,JJ-2,KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(II,JJ-2,KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ-2,KK,-2)) THEN
                        FY(II,JJ-2,KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(II,JJ-2,KK), &
                           RHO_RMW(II,JJ-1,KK),RHO_RMW(II,JJ-1,KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(II,JJ-2,KK)<0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_RMW(II,JJ-3:JJ-1,KK),RHO_RMW(II,JJ-1,KK)/)
                     U_TEMP(1,1,1) = VV(II,JJ-2,KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY(II,JJ-2,KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 3) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(II,JJ,KK+1))%WALL_INDEX(+3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (KK+2>KBAR .OR. IS_CLOSED_WALL_FACE(II,JJ,KK+2,+3)) THEN
                        Q_FAR = RHO_RMW(II,JJ,KK+2)
                     ELSE
                        Q_FAR = RHO_RMW(II,JJ,KK+3)
                     ENDIF
                     IF (WW(II,JJ,KK+1)>0._EB) THEN
                        FZ(II,JJ,KK+1,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(II,JJ,KK+1),RHO_RMW(II,JJ,KK+1), &
                           RHO_RMW(II,JJ,KK+2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(II,JJ,KK+1)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ,KK+2,+3)) THEN
                        FZ(II,JJ,KK+1,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(II,JJ,KK+2), &
                           RHO_RMW(II,JJ,KK+1),RHO_RMW(II,JJ,KK+1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(II,JJ,KK+1)>0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_RMW(II,JJ,KK+1),RHO_RMW(II,JJ,KK+1:KK+3)/)
                     U_TEMP(1,1,1) = WW(II,JJ,KK+1)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ(II,JJ,KK+1,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-3) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(II,JJ,KK-1))%WALL_INDEX(-3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (KK-2<1 .OR. IS_CLOSED_WALL_FACE(II,JJ,KK-2,-3)) THEN
                        Q_FAR = RHO_RMW(II,JJ,KK-2)
                     ELSE
                        Q_FAR = RHO_RMW(II,JJ,KK-3)
                     ENDIF
                     IF (WW(II,JJ,KK-2)<0._EB) THEN
                        FZ(II,JJ,KK-2,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(II,JJ,KK-1),RHO_RMW(II,JJ,KK-1), &
                           RHO_RMW(II,JJ,KK-2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(II,JJ,KK-2)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(II,JJ,KK-2,-3)) THEN
                        FZ(II,JJ,KK-2,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(II,JJ,KK-2), &
                           RHO_RMW(II,JJ,KK-1),RHO_RMW(II,JJ,KK-1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(II,JJ,KK-2)<0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_RMW(II,JJ,KK-3:KK-1),RHO_RMW(II,JJ,KK-1)/)
                     U_TEMP(1,1,1) = WW(II,JJ,KK-2)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ(II,JJ,KK-2,0) = F_TEMP(1,1,1)
                  ENDIF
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
LOGICAL :: NEED_CLIP,USE_F32_FLUX,USE_ZSLAB_MASS,DO_FUSED_POST,POST_DONE
INTEGER :: I,J,K,N,IW,REGION
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: DEL_RHO_D_DEL_Z__0
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: UU,VV,WW
REAL(C_FLOAT), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: FX_F32,FY_F32,FZ_F32
TYPE(MESH_TYPE), POINTER :: M_CUR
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
M_CUR => MESHES(NM)

IF (REGION==2) THEN
   IF (ALLOCATED(MASS_ZSLAB_DEFERRED)) THEN
      IF (NM <= UBOUND(MASS_ZSLAB_DEFERRED,1)) THEN
         IF (MASS_ZSLAB_DEFERRED(NM) .AND. &
             PERIODIC_TEST/=7 .AND. PERIODIC_TEST/=21 .AND. PERIODIC_TEST/=22 .AND. PERIODIC_TEST/=23) THEN
            T_USED(3)=T_USED(3)+CURRENT_TIME()-TNOW
            RETURN
         ENDIF
      ENDIF
   ENDIF
   CALL DENSITY_EOS_BOX(3, IBAR-2, 3, JBAR-2, 3, KBAR-2, PREDICTOR)
   T_USED(3)=T_USED(3)+CURRENT_TIME()-TNOW
   RETURN
ENDIF

UU=>WORK_U
VV=>WORK_V
WW=>WORK_W
DEL_RHO_D_DEL_Z__0=>SWORK4
USE_ZSLAB_MASS = .FALSE.
IF (ALLOCATED(MASS_ZSLAB_DEFERRED)) THEN
   IF (NM <= UBOUND(MASS_ZSLAB_DEFERRED,1)) USE_ZSLAB_MASS = MASS_ZSLAB_DEFERRED(NM)
ENDIF
USE_F32_FLUX = (.NOT. USE_ZSLAB_MASS .AND. .NOT. PREDICTOR .AND. .NOT. STORE_SPECIES_FLUX .AND. .NOT. CC_IBM .AND. &
                NMESHES == 1 .AND. &
                .NOT. (ANY(SPECIES_MIXTURE%DEPOSITING) .AND. (GRAVITATIONAL_SETTLING .OR. THERMOPHORETIC_SETTLING)))
IF (USE_F32_FLUX) USE_F32_FLUX = APPLE_MASS_GET_F32_FLUX(NM, FX_F32, FY_F32, FZ_F32)
DO_FUSED_POST = USE_ZSLAB_MASS .AND. &
                PERIODIC_TEST/=7 .AND. PERIODIC_TEST/=21 .AND. PERIODIC_TEST/=22 .AND. PERIODIC_TEST/=23

PREDICTOR_STEP: SELECT CASE (PREDICTOR)

CASE(.TRUE.) PREDICTOR_STEP

   IF (FIRST_PASS) THEN
      ! This IF is required because DEL_RHO_D_DEL_Z is updated to the next time level in divg within
      ! the CHANGE_TIME_STEP loop in main while we are determining the appropriate stable DT.
      IF (ANY(SPECIES_MIXTURE%DEPOSITING) .AND. (GRAVITATIONAL_SETTLING .OR. THERMOPHORETIC_SETTLING)) CALL SETTLING_VELOCITY(NM)
      IF (.NOT. USE_ZSLAB_MASS) DEL_RHO_D_DEL_Z__0 = DEL_RHO_D_DEL_Z
   ENDIF

   IF (USE_ZSLAB_MASS) THEN

      CALL MASS_DENSITY_ZSLAB_DRIVER(NM,M_CUR,DT,.TRUE.,DO_FUSED_POST,NEED_CLIP,POST_DONE)
      IF (POST_DONE) THEN
         IF (NEED_CLIP) THEN
            CALL CHECK_MASS_DENSITY
            CALL MASS_POST_EOS_DRIVER(M_CUR,.TRUE.)
         ELSE
            CLIP_RHOMIN = .FALSE.
            CLIP_RHOMAX = .FALSE.
         ENDIF
         T_USED(3) = T_USED(3) + CURRENT_TIME() - TNOW
         RETURN
      ENDIF

   ELSE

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

   ENDIF ! USE_ZSLAB_MASS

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

   IF (USE_ZSLAB_MASS) THEN

      CALL MASS_DENSITY_ZSLAB_DRIVER(NM,M_CUR,DT,.FALSE.,DO_FUSED_POST,NEED_CLIP,POST_DONE)
      IF (POST_DONE) THEN
         IF (NEED_CLIP) THEN
            CALL CHECK_MASS_DENSITY
            CALL MASS_POST_EOS_DRIVER(M_CUR,.FALSE.)
         ELSE
            CLIP_RHOMIN = .FALSE.
            CLIP_RHOMAX = .FALSE.
         ENDIF
         T_USED(3) = T_USED(3) + CURRENT_TIME() - TNOW
         RETURN
      ENDIF

   ELSE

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

   ENDIF ! USE_ZSLAB_MASS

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
            RHO_ZZ_MIN,RHO_ZZ_MAX,RHO_ZZ_MAX_N,Z_CUT,SUM_RHO_ZZ,RHO_ZZ_TEST
INTEGER :: IC
LOGICAL :: CLIP_RHO_ZZ(N_TRACKED_SPECIES),FACE_OPEN(-3:3),CC_SKIP
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: DELTA_RHO,DELTA_RHO_ZZ,RHOP
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: RHO_ZZ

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

! Preserve molar density when repairing negative species densities in regular gas cells.

IF (FLUX_LIMITER_MW_CORRECTION .AND. N_TRACKED_SPECIES>1) CALL REDISTRIBUTE_SPECIES_MOLES(RHO_ZZ,RHOP)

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
               Z_CUT = 0._EB
               SIGN_FACTOR = 1._EB
            ELSE
               RHO_ZZ_CUT = RHO_ZZ_MAX
               Z_CUT = 1._EB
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
            IF (FACE_OPEN(-1)) THEN
               RHO_ZZ_MAX_N = RHOP(I-1,J,K)
               MASS_N(-1) = ABS(MIN(RHO_ZZ_MAX_N,MAX(RHO_ZZ_MIN,RHO_ZZ(I-1,J,K,N)))-Z_CUT*RHO_ZZ_MAX_N)*VC(-1)
            ENDIF
            IF (FACE_OPEN( 1)) THEN
               RHO_ZZ_MAX_N = RHOP(I+1,J,K)
               MASS_N( 1) = ABS(MIN(RHO_ZZ_MAX_N,MAX(RHO_ZZ_MIN,RHO_ZZ(I+1,J,K,N)))-Z_CUT*RHO_ZZ_MAX_N)*VC( 1)
            ENDIF
            IF (FACE_OPEN(-2)) THEN
               RHO_ZZ_MAX_N = RHOP(I,J-1,K)
               MASS_N(-2) = ABS(MIN(RHO_ZZ_MAX_N,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J-1,K,N)))-Z_CUT*RHO_ZZ_MAX_N)*VC(-2)
            ENDIF
            IF (FACE_OPEN( 2)) THEN
               RHO_ZZ_MAX_N = RHOP(I,J+1,K)
               MASS_N( 2) = ABS(MIN(RHO_ZZ_MAX_N,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J+1,K,N)))-Z_CUT*RHO_ZZ_MAX_N)*VC( 2)
            ENDIF
            IF (FACE_OPEN(-3)) THEN
               RHO_ZZ_MAX_N = RHOP(I,J,K-1)
               MASS_N(-3) = ABS(MIN(RHO_ZZ_MAX_N,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J,K-1,N)))-Z_CUT*RHO_ZZ_MAX_N)*VC(-3)
            ENDIF
            IF (FACE_OPEN( 3)) THEN
               RHO_ZZ_MAX_N = RHOP(I,J,K+1)
               MASS_N( 3) = ABS(MIN(RHO_ZZ_MAX_N,MAX(RHO_ZZ_MIN,RHO_ZZ(I,J,K+1,N)))-Z_CUT*RHO_ZZ_MAX_N)*VC( 3)
            ENDIF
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


!> \brief Repair negative species densities by exchanging equal moles of two species between adjacent cells.
!> \details Each exchange conserves both species masses and preserves each cell's molar density.
!> Run on one thread because each exchange updates neighboring cells.

SUBROUTINE REDISTRIBUTE_SPECIES_MOLES(RHO_ZZ,RHOP)

USE CC_SCALARS, ONLY: CC_REGION_OR_SOLID,CC_CLOSE_FACES
REAL(EB), POINTER, CONTIGUOUS, INTENT(INOUT) :: RHO_ZZ(:,:,:,:),RHOP(:,:,:)
INTEGER, PARAMETER :: DI(-3:3)=(/0,0,-1,0,1,0,0/),DJ(-3:3)=(/0,-1,0,0,0,1,0/),DK(-3:3)=(/-1,0,0,0,0,0,1/)
INTEGER :: IC,II,JJ,KK,INB,JNB,KNB,NA,NB,FACE
REAL(EB) :: MOLE_CAPACITY(-3:3),MOLE_DEFICIT,MOLE_EXCHANGE,AVAILABLE_MOLES,VOL_C,VOL_N,MW_A,MW_B,DELTA_MW,MOLE_FACTOR
LOGICAL :: FACE_OPEN(-3:3),CC_SKIP

IF (MINVAL(RHO_ZZ(1:IBAR,1:JBAR,1:KBAR,1:N_TRACKED_SPECIES))>=0._EB) RETURN
CC_SKIP = CC_IBM .AND. ALLOCATED(MESHES(NM)%CCVAR)

MOLE_SPECIES_LOOP: DO NA=1,N_TRACKED_SPECIES
   MW_A = SPECIES_MIXTURE(NA)%MW
   K_MOLE_LOOP: DO KK=1,KBAR
      J_MOLE_LOOP: DO JJ=1,JBAR
         I_MOLE_LOOP: DO II=1,IBAR
            IF (RHO_ZZ(II,JJ,KK,NA)>=0._EB) CYCLE I_MOLE_LOOP
            IC = CELL_INDEX(II,JJ,KK)
            IF (CELL(IC)%SOLID) CYCLE I_MOLE_LOOP
            IF (CC_SKIP) THEN
               IF (CC_REGION_OR_SOLID(II,JJ,KK)) CYCLE I_MOLE_LOOP
            ENDIF
            IF (RHOP(II,JJ,KK)<RHOMIN .OR. RHOP(II,JJ,KK)>RHOMAX) CYCLE I_MOLE_LOOP
            VOL_C = DX(II)*RC(II)*DY(JJ)*DZ(KK)
            FACE_OPEN = CELL(IC)%WALL_INDEX(-3:3)==0
            IF (CC_SKIP) CALL CC_CLOSE_FACES(II,JJ,KK,FACE_OPEN)

            ! A deficient species is exchanged for a species with positive density in this cell.

            COUNTER_SPECIES_LOOP: DO NB=1,N_TRACKED_SPECIES
               IF (RHO_ZZ(II,JJ,KK,NA)>=0._EB) EXIT COUNTER_SPECIES_LOOP
               IF (NB==NA .OR. RHO_ZZ(II,JJ,KK,NB)<=0._EB) CYCLE COUNTER_SPECIES_LOOP
               MW_B = SPECIES_MIXTURE(NB)%MW
               DELTA_MW = MW_A-MW_B
               MOLE_DEFICIT = MIN(-RHO_ZZ(II,JJ,KK,NA)/MW_A,RHO_ZZ(II,JJ,KK,NB)/MW_B)*VOL_C
               IF (DELTA_MW>TWO_EPSILON_EB) &
                  MOLE_DEFICIT = MIN(MOLE_DEFICIT,(RHOMAX-RHOP(II,JJ,KK))*VOL_C/DELTA_MW)
               IF (DELTA_MW<-TWO_EPSILON_EB) &
                  MOLE_DEFICIT = MIN(MOLE_DEFICIT,(RHOP(II,JJ,KK)-RHOMIN)*VOL_C/(-DELTA_MW))

               ! Limit the exchange by the available species mass and density bounds of each neighbor.

               MOLE_CAPACITY = 0._EB
               DO FACE=-3,3
                  IF (FACE==0) CYCLE
                  IF (.NOT.FACE_OPEN(FACE)) CYCLE
                  INB = II+DI(FACE); JNB = JJ+DJ(FACE); KNB = KK+DK(FACE)
                  IF (CC_SKIP) THEN
                     IF (CC_REGION_OR_SOLID(INB,JNB,KNB)) CYCLE
                  ENDIF
                  IF (RHOP(INB,JNB,KNB)<RHOMIN .OR. RHOP(INB,JNB,KNB)>RHOMAX) CYCLE
                  VOL_N = DX(INB)*RC(INB)*DY(JNB)*DZ(KNB)
                  MOLE_CAPACITY(FACE) = MAX(0._EB,RHO_ZZ(INB,JNB,KNB,NA))*VOL_N/MW_A
                  IF (DELTA_MW>TWO_EPSILON_EB) &
                     MOLE_CAPACITY(FACE) = MIN(MOLE_CAPACITY(FACE),(RHOP(INB,JNB,KNB)-RHOMIN)*VOL_N/DELTA_MW)
                  IF (DELTA_MW<-TWO_EPSILON_EB) &
                     MOLE_CAPACITY(FACE) = MIN(MOLE_CAPACITY(FACE),(RHOMAX-RHOP(INB,JNB,KNB))*VOL_N/(-DELTA_MW))
               ENDDO
               AVAILABLE_MOLES = SUM(MOLE_CAPACITY)
               IF (AVAILABLE_MOLES<=0._EB .OR. MOLE_DEFICIT<=0._EB) CYCLE COUNTER_SPECIES_LOOP
               MOLE_FACTOR = MIN(1._EB,MOLE_DEFICIT/AVAILABLE_MOLES)

               DO FACE=-3,3
                  IF (MOLE_CAPACITY(FACE)<=0._EB) CYCLE
                  INB = II+DI(FACE); JNB = JJ+DJ(FACE); KNB = KK+DK(FACE)
                  VOL_N = DX(INB)*RC(INB)*DY(JNB)*DZ(KNB)
                  MOLE_EXCHANGE = MOLE_FACTOR*MOLE_CAPACITY(FACE)
                  RHO_ZZ(II,JJ,KK,NA) = RHO_ZZ(II,JJ,KK,NA)+MW_A*MOLE_EXCHANGE/VOL_C
                  RHO_ZZ(II,JJ,KK,NB) = RHO_ZZ(II,JJ,KK,NB)-MW_B*MOLE_EXCHANGE/VOL_C
                  RHO_ZZ(INB,JNB,KNB,NA) = RHO_ZZ(INB,JNB,KNB,NA)-MW_A*MOLE_EXCHANGE/VOL_N
                  RHO_ZZ(INB,JNB,KNB,NB) = RHO_ZZ(INB,JNB,KNB,NB)+MW_B*MOLE_EXCHANGE/VOL_N
                  RHOP(INB,JNB,KNB) = SUM(RHO_ZZ(INB,JNB,KNB,1:N_TRACKED_SPECIES))
               ENDDO
               RHOP(II,JJ,KK) = SUM(RHO_ZZ(II,JJ,KK,1:N_TRACKED_SPECIES))
            ENDDO COUNTER_SPECIES_LOOP
         ENDDO I_MOLE_LOOP
      ENDDO J_MOLE_LOOP
   ENDDO K_MOLE_LOOP
ENDDO MOLE_SPECIES_LOOP

END SUBROUTINE REDISTRIBUTE_SPECIES_MOLES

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


LOGICAL FUNCTION MASS_USE_ZSLAB_FUSION()

CHARACTER(LEN=16) :: ENV_VAL
INTEGER :: ENV_LEN,ENV_STAT

IF (.NOT.MASS_ZSLAB_ENV_CHECKED) THEN
   MASS_ZSLAB_ENV_CHECKED = .TRUE.
   MASS_ZSLAB_ENABLED     = .TRUE.
   CALL GET_ENVIRONMENT_VARIABLE('FDS_ZSLAB_FUSION',ENV_VAL,LENGTH=ENV_LEN,STATUS=ENV_STAT)
   IF (ENV_STAT==0 .AND. ENV_LEN>0) THEN
      SELECT CASE(TRIM(ADJUSTL(ENV_VAL)))
         CASE('0','false','FALSE','off','OFF','no','NO')
            MASS_ZSLAB_ENABLED = .FALSE.
         CASE('1','true','TRUE','on','ON','yes','YES')
            MASS_ZSLAB_ENABLED = .TRUE.
      END SELECT
   ENDIF
ENDIF

MASS_USE_ZSLAB_FUSION = MASS_ZSLAB_ENABLED

END FUNCTION MASS_USE_ZSLAB_FUSION


LOGICAL FUNCTION MASS_CAN_USE_ZSLAB()

INTEGER :: N

MASS_CAN_USE_ZSLAB = .FALSE.
IF (.NOT.MASS_USE_ZSLAB_FUSION()) RETURN
IF (SOLID_PHASE_ONLY) RETURN

! Match DENSITY early-return guard so WALL_BC still gets FX/FY/FZ when DENSITY is skipped
SELECT CASE (PERIODIC_TEST)
   CASE DEFAULT
      IF (ICYC <= 1) RETURN
   CASE (5,8)
      RETURN
   CASE (4,7,11,21,22)
END SELECT

IF (STORE_SPECIES_FLUX .OR. CC_IBM) RETURN
IF (ANY(SPECIES_MIXTURE%DEPOSITING) .AND. (GRAVITATIONAL_SETTLING .OR. THERMOPHORETIC_SETTLING)) RETURN
IF (IBAR < 1 .OR. JBAR < 1 .OR. KBAR < 1) RETURN

SELECT CASE (I_FLUX_LIMITER)
   CASE (CENTRAL_LIMITER,GODUNOV_LIMITER,SUPERBEE_LIMITER,MINMOD_LIMITER,CHARM_LIMITER)
   CASE DEFAULT
      RETURN
END SELECT

! Require uniform grid along X, Y, Z (matching GET_SCALAR_FACE_VALUE stretched-grid threshold)
DO N=1,IBAR-1
   IF (ABS(DX(N+1)-DX(N)) > 1.E-12_EB*MAX(DX(N),DX(N+1))) RETURN
ENDDO
DO N=1,JBAR-1
   IF (ABS(DY(N+1)-DY(N)) > 1.E-12_EB*MAX(DY(N),DY(N+1))) RETURN
ENDDO
DO N=1,KBAR-1
   IF (ABS(DZ(N+1)-DZ(N)) > 1.E-12_EB*MAX(DZ(N),DZ(N+1))) RETURN
ENDDO

MASS_CAN_USE_ZSLAB = .TRUE.

END FUNCTION MASS_CAN_USE_ZSLAB


SUBROUTINE MASS_DENSITY_ZSLAB_DRIVER(NM,M_CUR,DT,IS_PREDICTOR,DO_FUSED_POST,NEED_CLIP_OUT,POST_DONE)

INTEGER, INTENT(IN) :: NM
TYPE(MESH_TYPE), INTENT(INOUT), TARGET :: M_CUR
REAL(EB), INTENT(IN) :: DT
LOGICAL, INTENT(IN) :: IS_PREDICTOR,DO_FUSED_POST
LOGICAL, INTENT(OUT) :: NEED_CLIP_OUT,POST_DONE

INTEGER :: N_TOT,N_TR,N_CELLS,NW,MAX_THREADS,T_IDX,TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,K_Z0,K_Z1
INTEGER :: NI_PAD,NJ_PAD,O1,O2,O3,O4,O5,O6,O7,O8,NEED_BUF,I_Z,KP_O,I,J,K
INTEGER :: IW,IW_OPP,II,JJ,KK,IIG,JJG,KKG,IOR,IAX,IC,FI,FJ,FK,FOI,FOJ,FOK,N,M_IDX,IDX_MAX,WF,OAX
LOGICAL :: DO_MW,CLAMP_S1,SKIP_WALL_FACE,NEED_BND_ALLOC,NEED_CLIP_LOC,HAS_MDOT_INLINE
REAL(EB) :: DT_FAC,VEL_BULK,VEL_TRUE,OVEL,RHO_F_USE,MW_F,F0_TRUE,R_SUM,R_MAX
REAL(EB) :: MW_Z_ARR(1:N_TRACKED_SPECIES)
REAL(EB) :: F_BULK(1:N_TOTAL_SCALARS),F_TRUE(1:N_TOTAL_SCALARS)
REAL(EB) :: ZZ_F_USE(1:N_TOTAL_SCALARS)
LOGICAL, ALLOCATABLE :: THREAD_CLIP(:)
REAL(EB), POINTER, CONTIGUOUS :: UU_P(:,:,:),VV_P(:,:,:),WW_P(:,:,:),RHOP_P(:,:,:)
REAL(EB), POINTER, CONTIGUOUS :: ZZP_P(:,:,:,:),ZZ_OUT_P(:,:,:,:),RHO_OUT_P(:,:,:),DEL_RDZ_P(:,:,:,:)
REAL(EB), POINTER, CONTIGUOUS :: PBAR_USE_P(:,:)
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

N_TOT         = N_TOTAL_SCALARS
N_TR          = N_TRACKED_SPECIES
N_CELLS       = UBOUND(M_CUR%CELL,1)
NW            = N_EXTERNAL_WALL_CELLS + N_INTERNAL_WALL_CELLS
DO_MW         = FLUX_LIMITER_MW_CORRECTION .AND. (N_TR > 1)
CLAMP_S1      = FLUX_LIMITER_MW_CORRECTION .AND. (N_TR == 1)
NEED_CLIP_OUT   = .FALSE.
POST_DONE       = DO_FUSED_POST
HAS_MDOT_INLINE = DO_FUSED_POST .AND. ALLOCATED(M_CUR%M_DOT_PPP)

DO N=1,N_TR
   MW_Z_ARR(N) = SPECIES_MIXTURE(N)%MW
ENDDO

IF (IS_PREDICTOR) THEN
   UU_P       => M_CUR%U
   VV_P       => M_CUR%V
   WW_P       => M_CUR%W
   RHOP_P     => M_CUR%RHO
   ZZP_P      => M_CUR%ZZ
   ZZ_OUT_P   => M_CUR%ZZS
   RHO_OUT_P  => M_CUR%RHOS
   DEL_RDZ_P  => M_CUR%SWORK4
   PBAR_USE_P => M_CUR%PBAR_S
   DT_FAC     = DT
ELSE
   UU_P       => M_CUR%US
   VV_P       => M_CUR%VS
   WW_P       => M_CUR%WS
   RHOP_P     => M_CUR%RHOS
   ZZP_P      => M_CUR%ZZS
   ZZ_OUT_P   => M_CUR%ZZ
   RHO_OUT_P  => M_CUR%RHO
   DEL_RDZ_P  => M_CUR%DEL_RHO_D_DEL_Z
   PBAR_USE_P => M_CUR%PBAR
   DT_FAC     = 0.5_EB*DT
ENDIF

! Ensure per-thread persistent rolling Z-slab buffers (zero per-step mmap/munmap overhead)

MAX_THREADS = 1
!$ MAX_THREADS = MAX(1, OMP_GET_MAX_THREADS())
ALLOCATE(THREAD_CLIP(0:MAX_THREADS-1))
THREAD_CLIP = .FALSE.
NI_PAD = IBP1 + 3
NJ_PAD = JBP1 + 3
O1 = 1
O2 = O1 + IBAR*JBAR*N_TOT                                       ! FZ_PRV(1:IBAR,1:JBAR,1:N_TOT)
O3 = O2 + 4*NI_PAD*NJ_PAD*(N_TOT + 1)                           ! Q_SLAB(-1:IBP1+1,-1:JBP1+1,0:N_TOT,4)
O4 = O3 + (IBAR + 1)*(N_TOT + 1)                                ! FX_R(0:IBAR,0:N_TOT)
O5 = O4 + IBAR*(N_TOT + 1)                                      ! FY_PRV(1:IBAR,0:N_TOT)
O6 = O5 + IBAR*(N_TOT + 1)                                      ! FY_CUR(1:IBAR,0:N_TOT)
O7 = O6 + IBAR*(N_TOT + 1)                                      ! FZ_CUR(1:IBAR,0:N_TOT)
O8 = O7 + (IBAR + 1)                                            ! MW_RSUM(0:IBAR)
NEED_BUF = O8 + IBAR                                            ! MW_RMAX(0:IBAR)

IF (.NOT.ALLOCATED(MASS_ZSLAB_POOL)) THEN
   ALLOCATE(MASS_ZSLAB_POOL(0:MAX_THREADS-1))
ELSEIF (UBOUND(MASS_ZSLAB_POOL,1) < MAX_THREADS-1) THEN
   DEALLOCATE(MASS_ZSLAB_POOL)
   ALLOCATE(MASS_ZSLAB_POOL(0:MAX_THREADS-1))
ENDIF
DO T_IDX=0,MAX_THREADS-1
   IF (.NOT.ALLOCATED(MASS_ZSLAB_POOL(T_IDX)%BUF)) THEN
      ALLOCATE(MASS_ZSLAB_POOL(T_IDX)%BUF(NEED_BUF))
   ELSEIF (SIZE(MASS_ZSLAB_POOL(T_IDX)%BUF) < NEED_BUF) THEN
      DEALLOCATE(MASS_ZSLAB_POOL(T_IDX)%BUF)
      ALLOCATE(MASS_ZSLAB_POOL(T_IDX)%BUF(NEED_BUF))
   ENDIF
ENDDO

! Ensure per-mesh wall snapshot + parallel wall-delta + 6 outer boundary plane caches

IF (.NOT.ALLOCATED(MASS_WALL_SNAP)) ALLOCATE(MASS_WALL_SNAP(1:NMESHES))
IF (.NOT.ALLOCATED(MASS_WALL_SNAP(NM)%RHO_F)) THEN
   ALLOCATE(MASS_WALL_SNAP(NM)%RHO_F(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%ZZ_F(1:N_TOT,1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%W_FLAG(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%W_K(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%W_K2(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_I(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_J(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_K(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_AX(1:MAX(1,NW)))
ELSEIF (SIZE(MASS_WALL_SNAP(NM)%RHO_F) < NW) THEN
   DEALLOCATE(MASS_WALL_SNAP(NM)%RHO_F,MASS_WALL_SNAP(NM)%ZZ_F, &
              MASS_WALL_SNAP(NM)%DFU_W,MASS_WALL_SNAP(NM)%DFU_O, &
              MASS_WALL_SNAP(NM)%W_FLAG,MASS_WALL_SNAP(NM)%W_K,MASS_WALL_SNAP(NM)%W_K2, &
              MASS_WALL_SNAP(NM)%O_I,MASS_WALL_SNAP(NM)%O_J,MASS_WALL_SNAP(NM)%O_K, &
              MASS_WALL_SNAP(NM)%O_AX)
   ALLOCATE(MASS_WALL_SNAP(NM)%RHO_F(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%ZZ_F(1:N_TOT,1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%W_FLAG(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%W_K(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%W_K2(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_I(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_J(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_K(1:MAX(1,NW)))
   ALLOCATE(MASS_WALL_SNAP(NM)%O_AX(1:MAX(1,NW)))
ENDIF

NEED_BND_ALLOC = .NOT.ALLOCATED(MASS_WALL_SNAP(NM)%BND_FX0)
IF (.NOT.NEED_BND_ALLOC) THEN
   IF (SIZE(MASS_WALL_SNAP(NM)%BND_FX0,1) /= JBAR .OR. SIZE(MASS_WALL_SNAP(NM)%BND_FX0,2) /= KBAR .OR. &
       SIZE(MASS_WALL_SNAP(NM)%BND_FX0,3) /= N_TOT .OR. SIZE(MASS_WALL_SNAP(NM)%BND_FY0,1) /= IBAR) THEN
      DEALLOCATE(MASS_WALL_SNAP(NM)%BND_FX0,MASS_WALL_SNAP(NM)%BND_FX1, &
                 MASS_WALL_SNAP(NM)%BND_FY0,MASS_WALL_SNAP(NM)%BND_FY1, &
                 MASS_WALL_SNAP(NM)%BND_FZ0,MASS_WALL_SNAP(NM)%BND_FZ1)
      NEED_BND_ALLOC = .TRUE.
   ENDIF
ENDIF
IF (NEED_BND_ALLOC) THEN
   ALLOCATE(MASS_WALL_SNAP(NM)%BND_FX0(1:JBAR,1:KBAR,1:N_TOT))
   ALLOCATE(MASS_WALL_SNAP(NM)%BND_FX1(1:JBAR,1:KBAR,1:N_TOT))
   ALLOCATE(MASS_WALL_SNAP(NM)%BND_FY0(1:IBAR,1:KBAR,1:N_TOT))
   ALLOCATE(MASS_WALL_SNAP(NM)%BND_FY1(1:IBAR,1:KBAR,1:N_TOT))
   ALLOCATE(MASS_WALL_SNAP(NM)%BND_FZ0(1:IBAR,1:JBAR,1:N_TOT))
   ALLOCATE(MASS_WALL_SNAP(NM)%BND_FZ1(1:IBAR,1:JBAR,1:N_TOT))
ENDIF

! Single parallel region:
!   (0) Parallel SWORK4 snapshot on predictor FIRST_PASS
!   (1) Fused rolling Z-slab interior flux-limiter + MW correction + advection divergence + ZZ update + 6 boundary planes
!   (2) Parallel wall/interpolated/off-wall delta computation using cached boundary planes (zero random gather on external walls!)
!   (3) Parallel K-partitioned deterministic wall scatter
!   (4) Fused SIMD RHOS/RHO sum + NEED_CLIP check + PBAR update + ZZ/RHO/RSUM/TMP EOS (when DO_FUSED_POST)

!$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,K_Z0,K_Z1,I,J,K,N,I_Z,KP_O,NEED_CLIP_LOC, &
!$OMP& IW,IW_OPP,WC,EWC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,IAX,IC,FI,FJ,FK,FOI,FOJ,FOK, &
!$OMP& M_IDX,IDX_MAX,SKIP_WALL_FACE,VEL_BULK,VEL_TRUE,OVEL,RHO_F_USE,MW_F,F0_TRUE,R_SUM,R_MAX, &
!$OMP& WF,OAX,F_BULK,F_TRUE,ZZ_F_USE) IF(IBAR*JBAR*KBAR>=16384)

TID = 0
NTHREADS = 1
!$ TID = OMP_GET_THREAD_NUM()
!$ NTHREADS = OMP_GET_NUM_THREADS()
K_BASE = KBAR / NTHREADS
K_REM  = MOD(KBAR, NTHREADS)
IF (TID < K_REM) THEN
   K_LO = TID*(K_BASE + 1) + 1
   K_HI = K_LO + K_BASE
ELSE
   K_LO = K_REM*(K_BASE + 1) + (TID - K_REM)*K_BASE + 1
   K_HI = K_LO + K_BASE - 1
ENDIF

IF (K_LO <= K_HI) THEN
   IF (IS_PREDICTOR .AND. FIRST_PASS) THEN
      DO N=1,N_TOT
         DO K=K_LO,K_HI
            DO J=1,JBAR
               DO I=1,IBAR
                  DEL_RDZ_P(I,J,K,N) = M_CUR%DEL_RHO_D_DEL_Z(I,J,K,N)
               ENDDO
            ENDDO
         ENDDO
      ENDDO
   ENDIF
   IF (HAS_MDOT_INLINE) THEN
      CALL MASS_DENSITY_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
         N_TOT,N_TR,N_CELLS,I_FLUX_LIMITER,IS_PREDICTOR,DO_MW,CLAMP_S1,DT, &
         UU_P,VV_P,WW_P,RHOP_P,ZZP_P,M_CUR%RHO,ZZ_OUT_P,DEL_RDZ_P, &
         M_CUR%RDX,M_CUR%RDY,M_CUR%RDZ,M_CUR%R,M_CUR%RRN,MWR_Z(1:N_TR),MW_Z_ARR, &
         M_CUR%CELL_INDEX,M_CUR%CELL, &
         MASS_WALL_SNAP(NM)%BND_FX0,MASS_WALL_SNAP(NM)%BND_FX1, &
         MASS_WALL_SNAP(NM)%BND_FY0,MASS_WALL_SNAP(NM)%BND_FY1, &
         MASS_WALL_SNAP(NM)%BND_FZ0,MASS_WALL_SNAP(NM)%BND_FZ1, &
         MASS_ZSLAB_POOL(TID)%BUF(O1:O2-1),MASS_ZSLAB_POOL(TID)%BUF(O2:O3-1), &
         MASS_ZSLAB_POOL(TID)%BUF(O3:O4-1),MASS_ZSLAB_POOL(TID)%BUF(O4:O5-1), &
         MASS_ZSLAB_POOL(TID)%BUF(O5:O6-1),MASS_ZSLAB_POOL(TID)%BUF(O6:O7-1), &
         MASS_ZSLAB_POOL(TID)%BUF(O7:O8-1),MASS_ZSLAB_POOL(TID)%BUF(O8:NEED_BUF), &
         MDOT=M_CUR%M_DOT_PPP)
      IF (.NOT.IS_PREDICTOR) THEN
         K_Z0 = MERGE(0, K_LO, K_LO == 1)
         K_Z1 = MERGE(KBP1, K_HI, K_HI == KBAR)
         M_CUR%M_DOT_PPP(0:IBP1,0:JBP1,K_Z0:K_Z1,1:N_TR) = 0._EB
         M_CUR%D_SOURCE(0:IBP1,0:JBP1,K_Z0:K_Z1)         = 0._EB
      ENDIF
   ELSE
      CALL MASS_DENSITY_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
         N_TOT,N_TR,N_CELLS,I_FLUX_LIMITER,IS_PREDICTOR,DO_MW,CLAMP_S1,DT, &
         UU_P,VV_P,WW_P,RHOP_P,ZZP_P,M_CUR%RHO,ZZ_OUT_P,DEL_RDZ_P, &
         M_CUR%RDX,M_CUR%RDY,M_CUR%RDZ,M_CUR%R,M_CUR%RRN,MWR_Z(1:N_TR),MW_Z_ARR, &
         M_CUR%CELL_INDEX,M_CUR%CELL, &
         MASS_WALL_SNAP(NM)%BND_FX0,MASS_WALL_SNAP(NM)%BND_FX1, &
         MASS_WALL_SNAP(NM)%BND_FY0,MASS_WALL_SNAP(NM)%BND_FY1, &
         MASS_WALL_SNAP(NM)%BND_FZ0,MASS_WALL_SNAP(NM)%BND_FZ1, &
         MASS_ZSLAB_POOL(TID)%BUF(O1:O2-1),MASS_ZSLAB_POOL(TID)%BUF(O2:O3-1), &
         MASS_ZSLAB_POOL(TID)%BUF(O3:O4-1),MASS_ZSLAB_POOL(TID)%BUF(O4:O5-1), &
         MASS_ZSLAB_POOL(TID)%BUF(O5:O6-1),MASS_ZSLAB_POOL(TID)%BUF(O6:O7-1), &
         MASS_ZSLAB_POOL(TID)%BUF(O7:O8-1),MASS_ZSLAB_POOL(TID)%BUF(O8:NEED_BUF))
   ENDIF
ENDIF

!$OMP BARRIER

!$OMP DO SCHEDULE(STATIC)
WALL_COMPUTE_LOOP: DO IW=1,NW
   MASS_WALL_SNAP(NM)%W_FLAG(IW) = 0
   MASS_WALL_SNAP(NM)%O_AX(IW)   = 0

   WC => WALL(IW)
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)

   II  = BC%II  ; JJ  = BC%JJ  ; KK  = BC%KK
   IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
   IOR = BC%IOR
   IAX = ABS(IOR)
   IC  = CELL_INDEX(II,JJ,KK)

   SELECT CASE(IOR)
      CASE( 1); FI = IIG-1 ; FJ = JJG   ; FK = KKG   ; VEL_BULK = UU_P(FI,FJ,FK)
      CASE(-1); FI = IIG   ; FJ = JJG   ; FK = KKG   ; VEL_BULK = UU_P(FI,FJ,FK)
      CASE( 2); FI = IIG   ; FJ = JJG-1 ; FK = KKG   ; VEL_BULK = VV_P(FI,FJ,FK)
      CASE(-2); FI = IIG   ; FJ = JJG   ; FK = KKG   ; VEL_BULK = VV_P(FI,FJ,FK)
      CASE( 3); FI = IIG   ; FJ = JJG   ; FK = KKG-1 ; VEL_BULK = WW_P(FI,FJ,FK)
      CASE(-3); FI = IIG   ; FJ = JJG   ; FK = KKG   ; VEL_BULK = WW_P(FI,FJ,FK)
   END SELECT

   VEL_TRUE = VEL_BULK
   IF (IW <= N_EXTERNAL_WALL_CELLS) THEN
      IF (IS_PREDICTOR) THEN
         IF (WC%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) VEL_TRUE = UVW_SAVE(IW)
      ELSE
         EWC => EXTERNAL_WALL(IW)
         IF (EWC%BOUNDARY_TYPE_PREVIOUS == INTERPOLATED_BOUNDARY) VEL_TRUE = UVW_SAVE(IW)
      ENDIF
   ENDIF

   IF (WC%BOUNDARY_TYPE == NULL_BOUNDARY) THEN
      IF (VEL_TRUE /= VEL_BULK .AND. .NOT.CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
         IF (IW <= N_EXTERNAL_WALL_CELLS) THEN
            SELECT CASE(IOR)
               CASE( 1); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FX0(FJ,FK,1:N_TOT)
               CASE(-1); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FX1(FJ,FK,1:N_TOT)
               CASE( 2); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FY0(FI,FK,1:N_TOT)
               CASE(-2); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FY1(FI,FK,1:N_TOT)
               CASE( 3); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FZ0(FI,FJ,1:N_TOT)
               CASE(-3); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FZ1(FI,FJ,1:N_TOT)
            END SELECT
         ELSE
            CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
               DO_MW,CLAMP_S1,FI,FJ,FK,IAX,VEL_BULK,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
         ENDIF
         MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,IW) = F_BULK(1:N_TOT)*(VEL_TRUE - VEL_BULK)
         MASS_WALL_SNAP(NM)%W_K(IW)    = KKG
         MASS_WALL_SNAP(NM)%W_K2(IW)   = 0
         MASS_WALL_SNAP(NM)%W_FLAG(IW) = 1
      ENDIF
      CYCLE WALL_COMPUTE_LOOP
   ENDIF

   ! Snapshot or restore predictor boundary RHO_F / ZZ_F for exact CFL retries
   IF (WC%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY) THEN
      IF (IS_PREDICTOR) THEN
         IF (FIRST_PASS) THEN
            RHO_F_USE = B1%RHO_F
            ZZ_F_USE(1:N_TOT) = B1%ZZ_F(1:N_TOT)
            MASS_WALL_SNAP(NM)%RHO_F(IW) = RHO_F_USE
            MASS_WALL_SNAP(NM)%ZZ_F(1:N_TOT,IW) = ZZ_F_USE(1:N_TOT)
         ELSE
            RHO_F_USE = MASS_WALL_SNAP(NM)%RHO_F(IW)
            ZZ_F_USE(1:N_TOT) = MASS_WALL_SNAP(NM)%ZZ_F(1:N_TOT,IW)
         ENDIF
      ELSE
         RHO_F_USE = B1%RHO_F
         ZZ_F_USE(1:N_TOT) = B1%ZZ_F(1:N_TOT)
      ENDIF
   ENDIF

   ! (A) Wall-face flux replacement
   IF (WC%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. .NOT.CELL(IC)%SOLID .AND. .NOT.CELL(IC)%EXTERIOR) THEN
      SKIP_WALL_FACE = .FALSE.
      IF (IOR < 0) THEN
         IW_OPP = CELL(IC)%WALL_INDEX(IOR)
         IF (IW_OPP > 0) THEN
            IF (WALL(IW_OPP)%BOUNDARY_TYPE == SOLID_BOUNDARY) SKIP_WALL_FACE = .TRUE.
         ENDIF
      ENDIF
      IF (.NOT.SKIP_WALL_FACE .AND. VEL_BULK /= 0._EB) THEN
         CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
            DO_MW,CLAMP_S1,FI,FJ,FK,IAX,VEL_BULK,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
         MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,IW) = -F_BULK(1:N_TOT)*VEL_BULK
         MASS_WALL_SNAP(NM)%W_K(IW)    = KKG
         MASS_WALL_SNAP(NM)%W_K2(IW)   = KK
         MASS_WALL_SNAP(NM)%W_FLAG(IW) = 2
      ENDIF
   ELSEIF (WC%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) THEN
      IF (IW <= N_EXTERNAL_WALL_CELLS) THEN
         SELECT CASE(IOR)
            CASE( 1); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FX0(FJ,FK,1:N_TOT)
            CASE(-1); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FX1(FJ,FK,1:N_TOT)
            CASE( 2); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FY0(FI,FK,1:N_TOT)
            CASE(-2); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FY1(FI,FK,1:N_TOT)
            CASE( 3); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FZ0(FI,FJ,1:N_TOT)
            CASE(-3); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FZ1(FI,FJ,1:N_TOT)
         END SELECT
      ELSE
         CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
            DO_MW,CLAMP_S1,FI,FJ,FK,IAX,VEL_BULK,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
      ENDIF
      SELECT CASE(IAX)
         CASE(1); FX(FI,FJ,FK,1:N_TOT) = F_BULK(1:N_TOT)
         CASE(2); FY(FI,FJ,FK,1:N_TOT) = F_BULK(1:N_TOT)
         CASE(3); FZ(FI,FJ,FK,1:N_TOT) = F_BULK(1:N_TOT)
      END SELECT
      IF (VEL_TRUE /= VEL_BULK .AND. .NOT.CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
         MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,IW) = F_BULK(1:N_TOT)*(VEL_TRUE - VEL_BULK)
         MASS_WALL_SNAP(NM)%W_K(IW)    = KKG
         MASS_WALL_SNAP(NM)%W_K2(IW)   = 0
         MASS_WALL_SNAP(NM)%W_FLAG(IW) = 1
      ENDIF
   ELSE
      IF ((VEL_BULK /= 0._EB .OR. VEL_TRUE /= 0._EB) .AND. .NOT.CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
         IF (IW <= N_EXTERNAL_WALL_CELLS) THEN
            SELECT CASE(IOR)
               CASE( 1); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FX0(FJ,FK,1:N_TOT)
               CASE(-1); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FX1(FJ,FK,1:N_TOT)
               CASE( 2); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FY0(FI,FK,1:N_TOT)
               CASE(-2); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FY1(FI,FK,1:N_TOT)
               CASE( 3); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FZ0(FI,FJ,1:N_TOT)
               CASE(-3); F_BULK(1:N_TOT) = MASS_WALL_SNAP(NM)%BND_FZ1(FI,FJ,1:N_TOT)
            END SELECT
         ELSE
            CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
               DO_MW,CLAMP_S1,FI,FJ,FK,IAX,VEL_BULK,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
         ENDIF
         F_TRUE(1:N_TOT) = RHO_F_USE*ZZ_F_USE(1:N_TOT)
         IF (DO_MW) THEN
            MW_F    = 1._EB/DOT_PRODUCT(MWR_Z(1:N_TR),ZZ_F_USE(1:N_TR))
            F0_TRUE = RHO_F_USE/MW_F
            R_MAX   = F_TRUE(1)
            IDX_MAX = 1
            R_SUM   = F_TRUE(1)*MWR_Z(1)
            DO M_IDX=2,N_TR
               R_SUM = R_SUM + F_TRUE(M_IDX)*MWR_Z(M_IDX)
               IF (F_TRUE(M_IDX) > R_MAX) THEN
                  R_MAX   = F_TRUE(M_IDX)
                  IDX_MAX = M_IDX
               ENDIF
            ENDDO
            F_TRUE(IDX_MAX) = MW_Z_ARR(IDX_MAX)*MAX(0._EB, (F0_TRUE - R_SUM) + R_MAX*MWR_Z(IDX_MAX))
         ELSEIF (CLAMP_S1) THEN
            F_TRUE(1) = MAX(0._EB, F_TRUE(1))
         ENDIF
         MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,IW) = F_TRUE(1:N_TOT)*VEL_TRUE - F_BULK(1:N_TOT)*VEL_BULK
         MASS_WALL_SNAP(NM)%W_K(IW)    = KKG
         MASS_WALL_SNAP(NM)%W_K2(IW)   = 0
         MASS_WALL_SNAP(NM)%W_FLAG(IW) = 1
      ENDIF
   ENDIF

   ! (B) First off-wall clamped advective flux delta
   IF (WC%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY .AND. WC%BOUNDARY_TYPE /= OPEN_BOUNDARY .AND. &
       I_FLUX_LIMITER /= CENTRAL_LIMITER) THEN
      SELECT CASE(IOR)
         CASE( 1)
            IF (UU_P(II+1,JJ,KK) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II+1,JJ,KK))%WALL_INDEX(+1) > 0)) THEN
               FOI = II+1 ; FOJ = JJ ; FOK = KK ; OVEL = UU_P(FOI,FOJ,FOK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,1,OVEL,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,1,OVEL,1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_TRUE)
               MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,IW) = (F_TRUE(1:N_TOT) - F_BULK(1:N_TOT))*OVEL
               MASS_WALL_SNAP(NM)%O_I(IW) = FOI ; MASS_WALL_SNAP(NM)%O_J(IW) = FOJ
               MASS_WALL_SNAP(NM)%O_K(IW) = FOK ; MASS_WALL_SNAP(NM)%O_AX(IW) = 1
            ENDIF
         CASE(-1)
            IF (UU_P(II-2,JJ,KK) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II-1,JJ,KK))%WALL_INDEX(-1) > 0)) THEN
               FOI = II-2 ; FOJ = JJ ; FOK = KK ; OVEL = UU_P(FOI,FOJ,FOK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,1,OVEL, 0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,1,OVEL,-1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_TRUE)
               MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,IW) = (F_TRUE(1:N_TOT) - F_BULK(1:N_TOT))*OVEL
               MASS_WALL_SNAP(NM)%O_I(IW) = FOI ; MASS_WALL_SNAP(NM)%O_J(IW) = FOJ
               MASS_WALL_SNAP(NM)%O_K(IW) = FOK ; MASS_WALL_SNAP(NM)%O_AX(IW) = 1
            ENDIF
         CASE( 2)
            IF (VV_P(II,JJ+1,KK) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ+1,KK))%WALL_INDEX(+2) > 0)) THEN
               FOI = II ; FOJ = JJ+1 ; FOK = KK ; OVEL = VV_P(FOI,FOJ,FOK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,2,OVEL,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,2,OVEL,1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_TRUE)
               MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,IW) = (F_TRUE(1:N_TOT) - F_BULK(1:N_TOT))*OVEL
               MASS_WALL_SNAP(NM)%O_I(IW) = FOI ; MASS_WALL_SNAP(NM)%O_J(IW) = FOJ
               MASS_WALL_SNAP(NM)%O_K(IW) = FOK ; MASS_WALL_SNAP(NM)%O_AX(IW) = 2
            ENDIF
         CASE(-2)
            IF (VV_P(II,JJ-2,KK) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ-1,KK))%WALL_INDEX(-2) > 0)) THEN
               FOI = II ; FOJ = JJ-2 ; FOK = KK ; OVEL = VV_P(FOI,FOJ,FOK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,2,OVEL, 0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,2,OVEL,-1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_TRUE)
               MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,IW) = (F_TRUE(1:N_TOT) - F_BULK(1:N_TOT))*OVEL
               MASS_WALL_SNAP(NM)%O_I(IW) = FOI ; MASS_WALL_SNAP(NM)%O_J(IW) = FOJ
               MASS_WALL_SNAP(NM)%O_K(IW) = FOK ; MASS_WALL_SNAP(NM)%O_AX(IW) = 2
            ENDIF
         CASE( 3)
            IF (WW_P(II,JJ,KK+1) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK+1))%WALL_INDEX(+3) > 0)) THEN
               FOI = II ; FOJ = JJ ; FOK = KK+1 ; OVEL = WW_P(FOI,FOJ,FOK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,3,OVEL,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,3,OVEL,1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_TRUE)
               MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,IW) = (F_TRUE(1:N_TOT) - F_BULK(1:N_TOT))*OVEL
               MASS_WALL_SNAP(NM)%O_I(IW) = FOI ; MASS_WALL_SNAP(NM)%O_J(IW) = FOJ
               MASS_WALL_SNAP(NM)%O_K(IW) = FOK ; MASS_WALL_SNAP(NM)%O_AX(IW) = 3
            ENDIF
         CASE(-3)
            IF (WW_P(II,JJ,KK-2) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK-1))%WALL_INDEX(-3) > 0)) THEN
               FOI = II ; FOJ = JJ ; FOK = KK-2 ; OVEL = WW_P(FOI,FOJ,FOK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,3,OVEL, 0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
               CALL MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER, &
                  DO_MW,CLAMP_S1,FOI,FOJ,FOK,3,OVEL,-1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_TRUE)
               MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,IW) = (F_TRUE(1:N_TOT) - F_BULK(1:N_TOT))*OVEL
               MASS_WALL_SNAP(NM)%O_I(IW) = FOI ; MASS_WALL_SNAP(NM)%O_J(IW) = FOJ
               MASS_WALL_SNAP(NM)%O_K(IW) = FOK ; MASS_WALL_SNAP(NM)%O_AX(IW) = 3
            ENDIF
      END SELECT
   ENDIF

ENDDO WALL_COMPUTE_LOOP
!$OMP END DO

! (3) Parallel K-partitioned deterministic scatter (zero races, bit-exact ascending IW order)

IF (K_LO <= K_HI) THEN
   WALL_SCATTER_LOOP: DO IW=1,NW
      WF  = MASS_WALL_SNAP(NM)%W_FLAG(IW)
      OAX = MASS_WALL_SNAP(NM)%O_AX(IW)
      IF (WF == 0 .AND. OAX == 0) CYCLE WALL_SCATTER_LOOP

      IF (WF /= 0) THEN
         KKG = MASS_WALL_SNAP(NM)%W_K(IW)
         KK  = MASS_WALL_SNAP(NM)%W_K2(IW)
         IF ((KKG >= K_LO .AND. KKG <= K_HI) .OR. &
             (WF == 2 .AND. KK >= K_LO .AND. KK <= K_HI)) THEN
            WC  => WALL(IW)
            BC  => BOUNDARY_COORD(WC%BC_INDEX)
            IIG = BC%IIG ; JJG = BC%JJG ; IOR = BC%IOR
            IF (IOR == 1) THEN
               FI = IIG - 1
            ELSE
               FI = IIG
            ENDIF
            IF (KKG >= K_LO .AND. KKG <= K_HI) THEN
               IF (.NOT.CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
                  CALL APPLY_FACE_DELTA_ONE(IIG,JJG,KKG,IOR,FI,DT_FAC,MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,IW))
               ENDIF
            ENDIF
            IF (WF == 2 .AND. KK >= K_LO .AND. KK <= K_HI) THEN
               II = BC%II ; JJ = BC%JJ
               IF (II>=1 .AND. II<=IBAR .AND. JJ>=1 .AND. JJ<=JBAR) THEN
                  IF (.NOT.CELL(CELL_INDEX(II,JJ,KK))%SOLID) THEN
                     CALL APPLY_FACE_DELTA_ONE(II,JJ,KK,-IOR,FI,DT_FAC,MASS_WALL_SNAP(NM)%DFU_W(1:N_TOT,IW))
                  ENDIF
               ENDIF
            ENDIF
         ENDIF
      ENDIF

      IF (OAX /= 0) THEN
         FOK  = MASS_WALL_SNAP(NM)%O_K(IW)
         KP_O = FOK + MERGE(1, 0, OAX == 3)
         IF ((FOK >= K_LO .AND. FOK <= K_HI) .OR. (KP_O >= K_LO .AND. KP_O <= K_HI)) THEN
            CALL APPLY_OFFWALL_DELTA_K(MASS_WALL_SNAP(NM)%O_I(IW),MASS_WALL_SNAP(NM)%O_J(IW), &
               FOK,OAX,K_LO,K_HI,DT_FAC,MASS_WALL_SNAP(NM)%DFU_O(1:N_TOT,IW))
         ENDIF
      ENDIF
   ENDDO WALL_SCATTER_LOOP

   ! (4a) Fused SIMD RHOS/RHO sum + NEED_CLIP check on thread-local [K_LO, K_HI] (zero barrier needed!)
   IF (DO_FUSED_POST) THEN
      CALL MASS_POST_SUM_CLIP_CHUNK(IBAR,JBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS, &
         RHOMIN,RHOMAX,ZZ_OUT_P,RHO_OUT_P,M_CUR%CELL_INDEX,M_CUR%CELL,NEED_CLIP_LOC)
      THREAD_CLIP(TID) = NEED_CLIP_LOC
   ENDIF
ENDIF

IF (DO_FUSED_POST) THEN
   !$OMP BARRIER
   !$OMP SINGLE
   NEED_CLIP_OUT = ANY(THREAD_CLIP(0:NTHREADS-1))
   IF (IS_PREDICTOR) THEN
      DO I_Z=1,N_ZONE
         M_CUR%PBAR_S(:,I_Z) = M_CUR%PBAR(:,I_Z) + M_CUR%D_PBAR_DT(I_Z)*DT
      ENDDO
   ELSE
      DO I_Z=1,N_ZONE
         M_CUR%PBAR(:,I_Z) = 0.5_EB*(M_CUR%PBAR(:,I_Z) + M_CUR%PBAR_S(:,I_Z) + M_CUR%D_PBAR_DT_S(I_Z)*DT)
      ENDDO
   ENDIF
   !$OMP END SINGLE
   IF (.NOT.NEED_CLIP_OUT .AND. K_LO <= K_HI) THEN
      CALL MASS_POST_EOS_CHUNK(IBAR,JBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS, &
         N_ZONE,N_PASSIVE_SCALARS,ZETA_INDEX,R0,MWR_Z(1:N_TR),PBAR_USE_P,M_CUR%PRESSURE_ZONE, &
         RHO_OUT_P,ZZ_OUT_P,M_CUR%RSUM,M_CUR%TMP,M_CUR%CELL_INDEX,M_CUR%CELL)
   ENDIF
ENDIF

!$OMP END PARALLEL

DEALLOCATE(THREAD_CLIP)

CONTAINS

SUBROUTINE APPLY_FACE_DELTA_ONE(CI,CJ,CK,IOR_LOC,FI_LOC,DTF,DFU_LOC)
INTEGER, INTENT(IN) :: CI,CJ,CK,IOR_LOC,FI_LOC
REAL(EB), INTENT(IN) :: DTF,DFU_LOC(1:N_TOT)
REAL(EB) :: COEF
INTEGER :: NN

SELECT CASE(IOR_LOC)
   CASE( 1); COEF =  DTF*R(FI_LOC)*RDX(CI)*RRN(CI)
   CASE(-1); COEF = -DTF*R(FI_LOC)*RDX(CI)*RRN(CI)
   CASE( 2); COEF =  DTF*RDY(CJ)
   CASE(-2); COEF = -DTF*RDY(CJ)
   CASE( 3); COEF =  DTF*RDZ(CK)
   CASE(-3); COEF = -DTF*RDZ(CK)
END SELECT
DO NN=1,N_TOT
   ZZ_OUT_P(CI,CJ,CK,NN) = ZZ_OUT_P(CI,CJ,CK,NN) + COEF*DFU_LOC(NN)
ENDDO
END SUBROUTINE APPLY_FACE_DELTA_ONE

SUBROUTINE APPLY_OFFWALL_DELTA_K(FI_LOC,FJ_LOC,FK_LOC,IAX_LOC,KLO,KHI,DTF,DFU_LOC)
INTEGER, INTENT(IN) :: FI_LOC,FJ_LOC,FK_LOC,IAX_LOC,KLO,KHI
REAL(EB), INTENT(IN) :: DTF,DFU_LOC(1:N_TOT)
REAL(EB) :: FM,FP
INTEGER :: NN,IP,JP,KP

SELECT CASE(IAX_LOC)
   CASE(1)
      IF (FK_LOC < KLO .OR. FK_LOC > KHI) RETURN
      IP = FI_LOC + 1
      IF (FI_LOC>=1 .AND. FI_LOC<=IBAR .AND. FJ_LOC>=1 .AND. FJ_LOC<=JBAR) THEN
         IF (.NOT.CELL(CELL_INDEX(FI_LOC,FJ_LOC,FK_LOC))%SOLID) THEN
            FM = -DTF*R(FI_LOC)*RDX(FI_LOC)*RRN(FI_LOC)
            DO NN=1,N_TOT
               ZZ_OUT_P(FI_LOC,FJ_LOC,FK_LOC,NN) = ZZ_OUT_P(FI_LOC,FJ_LOC,FK_LOC,NN) + FM*DFU_LOC(NN)
            ENDDO
         ENDIF
      ENDIF
      IF (IP>=1 .AND. IP<=IBAR .AND. FJ_LOC>=1 .AND. FJ_LOC<=JBAR) THEN
         IF (.NOT.CELL(CELL_INDEX(IP,FJ_LOC,FK_LOC))%SOLID) THEN
            FP = DTF*R(FI_LOC)*RDX(IP)*RRN(IP)
            DO NN=1,N_TOT
               ZZ_OUT_P(IP,FJ_LOC,FK_LOC,NN) = ZZ_OUT_P(IP,FJ_LOC,FK_LOC,NN) + FP*DFU_LOC(NN)
            ENDDO
         ENDIF
      ENDIF
   CASE(2)
      IF (FK_LOC < KLO .OR. FK_LOC > KHI) RETURN
      JP = FJ_LOC + 1
      IF (FI_LOC>=1 .AND. FI_LOC<=IBAR .AND. FJ_LOC>=1 .AND. FJ_LOC<=JBAR) THEN
         IF (.NOT.CELL(CELL_INDEX(FI_LOC,FJ_LOC,FK_LOC))%SOLID) THEN
            FM = -DTF*RDY(FJ_LOC)
            DO NN=1,N_TOT
               ZZ_OUT_P(FI_LOC,FJ_LOC,FK_LOC,NN) = ZZ_OUT_P(FI_LOC,FJ_LOC,FK_LOC,NN) + FM*DFU_LOC(NN)
            ENDDO
         ENDIF
      ENDIF
      IF (FI_LOC>=1 .AND. FI_LOC<=IBAR .AND. JP>=1 .AND. JP<=JBAR) THEN
         IF (.NOT.CELL(CELL_INDEX(FI_LOC,JP,FK_LOC))%SOLID) THEN
            FP = DTF*RDY(JP)
            DO NN=1,N_TOT
               ZZ_OUT_P(FI_LOC,JP,FK_LOC,NN) = ZZ_OUT_P(FI_LOC,JP,FK_LOC,NN) + FP*DFU_LOC(NN)
            ENDDO
         ENDIF
      ENDIF
   CASE(3)
      KP = FK_LOC + 1
      IF (FK_LOC>=KLO .AND. FK_LOC<=KHI .AND. FI_LOC>=1 .AND. FI_LOC<=IBAR .AND. FJ_LOC>=1 .AND. FJ_LOC<=JBAR) THEN
         IF (.NOT.CELL(CELL_INDEX(FI_LOC,FJ_LOC,FK_LOC))%SOLID) THEN
            FM = -DTF*RDZ(FK_LOC)
            DO NN=1,N_TOT
               ZZ_OUT_P(FI_LOC,FJ_LOC,FK_LOC,NN) = ZZ_OUT_P(FI_LOC,FJ_LOC,FK_LOC,NN) + FM*DFU_LOC(NN)
            ENDDO
         ENDIF
      ENDIF
      IF (KP>=KLO .AND. KP<=KHI .AND. FI_LOC>=1 .AND. FI_LOC<=IBAR .AND. FJ_LOC>=1 .AND. FJ_LOC<=JBAR) THEN
         IF (.NOT.CELL(CELL_INDEX(FI_LOC,FJ_LOC,KP))%SOLID) THEN
            FP = DTF*RDZ(KP)
            DO NN=1,N_TOT
               ZZ_OUT_P(FI_LOC,FJ_LOC,KP,NN) = ZZ_OUT_P(FI_LOC,FJ_LOC,KP,NN) + FP*DFU_LOC(NN)
            ENDDO
         ENDIF
      ENDIF
END SELECT
END SUBROUTINE APPLY_OFFWALL_DELTA_K

END SUBROUTINE MASS_DENSITY_ZSLAB_DRIVER


SUBROUTINE MASS_POST_EOS_DRIVER(M_CUR,IS_PREDICTOR)

TYPE(MESH_TYPE), INTENT(INOUT), TARGET :: M_CUR
LOGICAL, INTENT(IN) :: IS_PREDICTOR
INTEGER :: N_TOT,N_TR,N_CELLS,TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI
REAL(EB), POINTER, CONTIGUOUS :: ZZ_OUT_P(:,:,:,:),RHO_OUT_P(:,:,:),PBAR_USE_P(:,:)

N_TOT   = N_TOTAL_SCALARS
N_TR    = N_TRACKED_SPECIES
N_CELLS = UBOUND(M_CUR%CELL,1)
IF (IS_PREDICTOR) THEN
   ZZ_OUT_P   => M_CUR%ZZS
   RHO_OUT_P  => M_CUR%RHOS
   PBAR_USE_P => M_CUR%PBAR_S
ELSE
   ZZ_OUT_P   => M_CUR%ZZ
   RHO_OUT_P  => M_CUR%RHO
   PBAR_USE_P => M_CUR%PBAR
ENDIF

!$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI) IF(IBAR*JBAR*KBAR>=16384)
TID = 0
NTHREADS = 1
!$ TID = OMP_GET_THREAD_NUM()
!$ NTHREADS = OMP_GET_NUM_THREADS()
K_BASE = KBAR / NTHREADS
K_REM  = MOD(KBAR, NTHREADS)
IF (TID < K_REM) THEN
   K_LO = TID*(K_BASE + 1) + 1
   K_HI = K_LO + K_BASE
ELSE
   K_LO = K_REM*(K_BASE + 1) + (TID - K_REM)*K_BASE + 1
   K_HI = K_LO + K_BASE - 1
ENDIF
IF (K_LO <= K_HI) THEN
   CALL MASS_POST_EOS_CHUNK(IBAR,JBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS, &
      N_ZONE,N_PASSIVE_SCALARS,ZETA_INDEX,R0,MWR_Z(1:N_TR),PBAR_USE_P,M_CUR%PRESSURE_ZONE, &
      RHO_OUT_P,ZZ_OUT_P,M_CUR%RSUM,M_CUR%TMP,M_CUR%CELL_INDEX,M_CUR%CELL)
ENDIF
!$OMP END PARALLEL

END SUBROUTINE MASS_POST_EOS_DRIVER


PURE SUBROUTINE MASS_POST_SUM_CLIP_CHUNK(IBAR,JBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS, &
   RHOMIN_V,RHOMAX_V,ZZ_OUT,RHO_OUT,CELL_INDEX,CELL_ARR,NEED_CLIP)

INTEGER, INTENT(IN) :: IBAR,JBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS
REAL(EB), INTENT(IN) :: RHOMIN_V,RHOMAX_V
REAL(EB), INTENT(IN) :: ZZ_OUT(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(INOUT) :: RHO_OUT(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
INTEGER, INTENT(IN) :: CELL_INDEX(0:IBP1,0:JBP1,0:KBP1)
TYPE(CELL_TYPE), INTENT(IN) :: CELL_ARR(0:N_CELLS)
LOGICAL, INTENT(OUT) :: NEED_CLIP

INTEGER :: I,J,K,N,IC
LOGICAL :: IS_GAS(1:IBAR),ALL_GAS
REAL(EB) :: RHO_R(1:IBAR),ZV

NEED_CLIP = .FALSE.

DO K=K_LO,K_HI
   DO J=1,JBAR
      ALL_GAS = .TRUE.
      DO I=1,IBAR
         IC = CELL_INDEX(I,J,K)
         IF (IC == 0) THEN
            IS_GAS(I) = .TRUE.
         ELSEIF (CELL_ARR(IC)%SOLID) THEN
            IS_GAS(I) = .FALSE.
            ALL_GAS   = .FALSE.
         ELSE
            IS_GAS(I) = .TRUE.
         ENDIF
      ENDDO

      IF (ALL_GAS) THEN
         DO I=1,IBAR
            RHO_R(I) = ZZ_OUT(I,J,K,1)
         ENDDO
         DO N=2,N_TR
            DO I=1,IBAR
               RHO_R(I) = RHO_R(I) + ZZ_OUT(I,J,K,N)
            ENDDO
         ENDDO
         DO I=1,IBAR
            RHO_OUT(I,J,K) = RHO_R(I)
            IF (.NOT.(RHO_R(I) >= RHOMIN_V .AND. RHO_R(I) <= RHOMAX_V)) NEED_CLIP = .TRUE.
         ENDDO
         IF (N_TR > 1) THEN
            DO N=1,N_TR
               DO I=1,IBAR
                  ZV = ZZ_OUT(I,J,K,N)
                  IF (.NOT.(ZV >= 0._EB .AND. ZV <= RHO_R(I))) NEED_CLIP = .TRUE.
               ENDDO
            ENDDO
         ENDIF
      ELSE
         DO I=1,IBAR
            IF (IS_GAS(I)) RHO_R(I) = ZZ_OUT(I,J,K,1)
         ENDDO
         DO N=2,N_TR
            DO I=1,IBAR
               IF (IS_GAS(I)) RHO_R(I) = RHO_R(I) + ZZ_OUT(I,J,K,N)
            ENDDO
         ENDDO
         DO I=1,IBAR
            IF (IS_GAS(I)) THEN
               RHO_OUT(I,J,K) = RHO_R(I)
               IF (.NOT.(RHO_R(I) >= RHOMIN_V .AND. RHO_R(I) <= RHOMAX_V)) NEED_CLIP = .TRUE.
            ENDIF
         ENDDO
         IF (N_TR > 1) THEN
            DO N=1,N_TR
               DO I=1,IBAR
                  IF (IS_GAS(I)) THEN
                     ZV = ZZ_OUT(I,J,K,N)
                     IF (.NOT.(ZV >= 0._EB .AND. ZV <= RHO_R(I))) NEED_CLIP = .TRUE.
                  ENDIF
               ENDDO
            ENDDO
         ENDIF
      ENDIF
   ENDDO
ENDDO

END SUBROUTINE MASS_POST_SUM_CLIP_CHUNK


PURE SUBROUTINE MASS_POST_EOS_CHUNK(IBAR,JBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS, &
   NZONE,N_PASSIVE,ZETA_IDX,R0_V,MWR_Z,PBAR_USE,PZ,RHO_OUT,ZZ_OUT,RSUM_ARR,TMP_ARR, &
   CELL_INDEX,CELL_ARR)

INTEGER, INTENT(IN) :: IBAR,JBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,NZONE,N_PASSIVE,ZETA_IDX
REAL(EB), INTENT(IN) :: R0_V,MWR_Z(1:N_TR),PBAR_USE(0:KBP1,0:NZONE)
INTEGER, INTENT(IN) :: PZ(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: RHO_OUT(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(INOUT) :: ZZ_OUT(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(INOUT) :: RSUM_ARR(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
INTEGER, INTENT(IN) :: CELL_INDEX(0:IBP1,0:JBP1,0:KBP1)
TYPE(CELL_TYPE), INTENT(IN) :: CELL_ARR(0:N_CELLS)

INTEGER :: I,J,K,N,IC
LOGICAL :: IS_GAS(1:IBAR),ALL_GAS
REAL(EB) :: RRHO_R(1:IBAR),RSUM_R(1:IBAR),MWR_N,ZV,RSUM_V

DO K=K_LO,K_HI
   DO J=1,JBAR
      ALL_GAS = .TRUE.
      DO I=1,IBAR
         IC = CELL_INDEX(I,J,K)
         IF (IC == 0) THEN
            IS_GAS(I) = .TRUE.
         ELSEIF (CELL_ARR(IC)%SOLID) THEN
            IS_GAS(I) = .FALSE.
            ALL_GAS   = .FALSE.
         ELSE
            IS_GAS(I) = .TRUE.
         ENDIF
      ENDDO

      IF (ALL_GAS) THEN
         DO I=1,IBAR
            RRHO_R(I) = 1._EB/RHO_OUT(I,J,K)
            RSUM_R(I) = 0._EB
         ENDDO
         DO N=1,N_TR
            MWR_N = MWR_Z(N)
            DO I=1,IBAR
               ZV = ZZ_OUT(I,J,K,N)*RRHO_R(I)
               ZZ_OUT(I,J,K,N) = ZV
               RSUM_R(I) = RSUM_R(I) + MWR_N*ZV
            ENDDO
         ENDDO
         DO N=N_TR+1,N_TOT
            DO I=1,IBAR
               ZZ_OUT(I,J,K,N) = ZZ_OUT(I,J,K,N)*RRHO_R(I)
            ENDDO
         ENDDO
         IF (N_PASSIVE > 0) THEN
            DO I=1,IBAR
               ZZ_OUT(I,J,K,ZETA_IDX) = MAX(0._EB,MIN(1._EB,ZZ_OUT(I,J,K,ZETA_IDX)))
            ENDDO
         ENDIF
         DO I=1,IBAR
            RSUM_V          = R0_V*RSUM_R(I)
            RSUM_ARR(I,J,K) = RSUM_V
            TMP_ARR(I,J,K)  = PBAR_USE(K,PZ(I,J,K))*RRHO_R(I)/RSUM_V
         ENDDO
      ELSE
         DO I=1,IBAR
            IF (IS_GAS(I)) THEN
               RRHO_R(I) = 1._EB/RHO_OUT(I,J,K)
               RSUM_R(I) = 0._EB
            ENDIF
         ENDDO
         DO N=1,N_TR
            MWR_N = MWR_Z(N)
            DO I=1,IBAR
               IF (IS_GAS(I)) THEN
                  ZV = ZZ_OUT(I,J,K,N)*RRHO_R(I)
                  ZZ_OUT(I,J,K,N) = ZV
                  RSUM_R(I) = RSUM_R(I) + MWR_N*ZV
               ENDIF
            ENDDO
         ENDDO
         DO N=N_TR+1,N_TOT
            DO I=1,IBAR
               IF (IS_GAS(I)) ZZ_OUT(I,J,K,N) = ZZ_OUT(I,J,K,N)*RRHO_R(I)
            ENDDO
         ENDDO
         IF (N_PASSIVE > 0) THEN
            DO I=1,IBAR
               IF (IS_GAS(I)) ZZ_OUT(I,J,K,ZETA_IDX) = MAX(0._EB,MIN(1._EB,ZZ_OUT(I,J,K,ZETA_IDX)))
            ENDDO
         ENDIF
         DO I=1,IBAR
            IF (IS_GAS(I)) THEN
               RSUM_V          = R0_V*RSUM_R(I)
               RSUM_ARR(I,J,K) = RSUM_V
               TMP_ARR(I,J,K)  = PBAR_USE(K,PZ(I,J,K))*RRHO_R(I)/RSUM_V
            ENDIF
         ENDDO
      ENDIF
   ENDDO
ENDDO

END SUBROUTINE MASS_POST_EOS_CHUNK


PURE SUBROUTINE FLUX_LIMIT_SUPERBEE_1D(I1,I2,VEL,QM1,Q0,QP1,QP2,F_OUT)

INTEGER, INTENT(IN) :: I1,I2
REAL(EB), INTENT(IN) :: VEL(I1:I2),QM1(I1:I2),Q0(I1:I2),QP1(I1:I2),QP2(I1:I2)
REAL(EB), INTENT(OUT) :: F_OUT(I1:I2)
INTEGER :: I
LOGICAL :: POS
REAL(EB) :: DU_LOC,ADU_LOC,DU_UP,SDU_UP

DO I=I1,I2
   POS     = (VEL(I) > 0._EB)
   DU_LOC  = QP1(I) - Q0(I)
   ADU_LOC = ABS(DU_LOC)
   DU_UP   = MERGE(Q0(I) - QM1(I), QP2(I) - QP1(I), POS)
   SDU_UP  = SIGN(1._EB,DU_LOC)*DU_UP
   F_OUT(I) = MERGE(Q0(I), QP1(I), POS) + MERGE(0.5_EB, -0.5_EB, POS) * &
              SIGN(MAX(0._EB, MIN(2._EB*SDU_UP, ADU_LOC), MIN(SDU_UP, 2._EB*ADU_LOC)), DU_LOC)
ENDDO

END SUBROUTINE FLUX_LIMIT_SUPERBEE_1D


PURE SUBROUTINE FLUX_LIMIT_CHARM_1D(I1,I2,VEL,QM1,Q0,QP1,QP2,F_OUT)

INTEGER, INTENT(IN) :: I1,I2
REAL(EB), INTENT(IN) :: VEL(I1:I2),QM1(I1:I2),Q0(I1:I2),QP1(I1:I2),QP2(I1:I2)
REAL(EB), INTENT(OUT) :: F_OUT(I1:I2)
INTEGER :: I
LOGICAL :: POS
REAL(EB) :: DU_LOC,DU_UP,M_ACT,S_SUM,CORR

DO I=I1,I2
   POS    = (VEL(I) > 0._EB)
   DU_LOC = QP1(I) - Q0(I)
   DU_UP  = MERGE(Q0(I) - QM1(I), QP2(I) - QP1(I), POS)
   M_ACT  = MERGE(1._EB, 0._EB, ABS(DU_UP) > TWENTY_EPSILON_EB) * MERGE(1._EB, 0._EB, DU_LOC*DU_UP > 0._EB)
   S_SUM  = MERGE(DU_LOC + DU_UP, 1._EB, M_ACT > 0.5_EB)
   CORR   = M_ACT * (0.5_EB*(DU_LOC*DU_UP*(3._EB*DU_LOC + DU_UP))/(S_SUM*S_SUM))
   F_OUT(I) = MERGE(Q0(I) + CORR, QP1(I) - CORR, POS)
ENDDO

END SUBROUTINE FLUX_LIMIT_CHARM_1D


PURE SUBROUTINE FLUX_LIMIT_ROW_1D(I1,I2,LIMITER,VEL,QM1,Q0,QP1,QP2,F_OUT)

INTEGER, INTENT(IN) :: I1,I2,LIMITER
REAL(EB), INTENT(IN) :: VEL(I1:I2),QM1(I1:I2),Q0(I1:I2),QP1(I1:I2),QP2(I1:I2)
REAL(EB), INTENT(OUT) :: F_OUT(I1:I2)
INTEGER :: I
LOGICAL :: POS
REAL(EB) :: DU_LOC,ADU_LOC,DU_UP,SDU_UP,S_SUM

SELECT CASE(LIMITER)
   CASE(CENTRAL_LIMITER)
      DO I=I1,I2
         F_OUT(I) = 0.5_EB*(Q0(I) + QP1(I))
      ENDDO
   CASE(GODUNOV_LIMITER)
      DO I=I1,I2
         F_OUT(I) = MERGE(Q0(I), QP1(I), VEL(I) > 0._EB)
      ENDDO
   CASE(SUPERBEE_LIMITER)
      DO I=I1,I2
         POS     = (VEL(I) > 0._EB)
         DU_LOC  = QP1(I) - Q0(I)
         ADU_LOC = ABS(DU_LOC)
         DU_UP   = MERGE(Q0(I) - QM1(I), QP2(I) - QP1(I), POS)
         SDU_UP  = SIGN(1._EB,DU_LOC)*DU_UP
         F_OUT(I) = MERGE(Q0(I), QP1(I), POS) + MERGE(0.5_EB, -0.5_EB, POS) * &
                    SIGN(MAX(0._EB, MIN(2._EB*SDU_UP, ADU_LOC), MIN(SDU_UP, 2._EB*ADU_LOC)), DU_LOC)
      ENDDO
   CASE(MINMOD_LIMITER)
      DO I=I1,I2
         POS     = (VEL(I) > 0._EB)
         DU_LOC  = QP1(I) - Q0(I)
         ADU_LOC = ABS(DU_LOC)
         DU_UP   = MERGE(Q0(I) - QM1(I), QP2(I) - QP1(I), POS)
         SDU_UP  = SIGN(1._EB,DU_LOC)*DU_UP
         F_OUT(I) = MERGE(Q0(I), QP1(I), POS) + MERGE(0.5_EB, -0.5_EB, POS) * &
                    SIGN(MAX(0._EB, MIN(SDU_UP, ADU_LOC)), DU_LOC)
      ENDDO
   CASE(CHARM_LIMITER)
      DO I=I1,I2
         DU_LOC = QP1(I) - Q0(I)
         IF (VEL(I) > 0._EB) THEN
            IF (DU_LOC == 0._EB) THEN
               F_OUT(I) = Q0(I)
            ELSE
               DU_UP = Q0(I) - QM1(I)
               IF (ABS(DU_UP) > TWENTY_EPSILON_EB .AND. DU_LOC*DU_UP > 0._EB) THEN
                  S_SUM = DU_LOC + DU_UP
                  F_OUT(I) = Q0(I) + 0.5_EB*(DU_LOC*DU_UP*(3._EB*DU_LOC + DU_UP))/(S_SUM*S_SUM)
               ELSE
                  F_OUT(I) = Q0(I)
               ENDIF
            ENDIF
         ELSE
            IF (DU_LOC == 0._EB) THEN
               F_OUT(I) = QP1(I)
            ELSE
               DU_UP = QP2(I) - QP1(I)
               IF (ABS(DU_UP) > TWENTY_EPSILON_EB .AND. DU_LOC*DU_UP > 0._EB) THEN
                  S_SUM = DU_LOC + DU_UP
                  F_OUT(I) = QP1(I) - 0.5_EB*(DU_LOC*DU_UP*(3._EB*DU_LOC + DU_UP))/(S_SUM*S_SUM)
               ELSE
                  F_OUT(I) = QP1(I)
               ENDIF
            ENDIF
         ENDIF
      ENDDO
END SELECT

END SUBROUTINE FLUX_LIMIT_ROW_1D


PURE SUBROUTINE APPLY_MW_CORR_ROW(I1,I2,N_TR,N_TOT,MWR_Z,MW_Z,F_ROW,RSUM_R,RMAX_R,IMAX_R)

INTEGER, INTENT(IN) :: I1,I2,N_TR,N_TOT
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR),MW_Z(1:N_TR)
REAL(EB), INTENT(INOUT) :: F_ROW(I1:I2,0:N_TOT),RSUM_R(I1:I2),RMAX_R(I1:I2)
INTEGER, INTENT(OUT) :: IMAX_R(I1:I2)
INTEGER :: I,M,N_MAX
REAL(EB) :: VAL,MWR_M

MWR_M = MWR_Z(1)
DO I=I1,I2
   VAL       = F_ROW(I,1)
   RMAX_R(I) = VAL
   IMAX_R(I) = 1
   RSUM_R(I) = VAL*MWR_M
ENDDO
DO M=2,N_TR
   MWR_M = MWR_Z(M)
   DO I=I1,I2
      VAL = F_ROW(I,M)
      RSUM_R(I) = RSUM_R(I) + VAL*MWR_M
      IF (VAL > RMAX_R(I)) THEN
         RMAX_R(I) = VAL
         IMAX_R(I) = M
      ENDIF
   ENDDO
ENDDO
DO I=I1,I2
   N_MAX = IMAX_R(I)
   F_ROW(I,N_MAX) = MW_Z(N_MAX)*MAX(0._EB, (F_ROW(I,0) - RSUM_R(I)) + RMAX_R(I)*MWR_Z(N_MAX))
ENDDO

END SUBROUTINE APPLY_MW_CORR_ROW


PURE SUBROUTINE COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_PL,RHOP,ZZP,MWR_Z,Q_PL)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,K_PL
LOGICAL, INTENT(IN) :: DO_MW
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR)
REAL(EB), INTENT(OUT) :: Q_PL(-1:IBP1+1,-1:JBP1+1,0:N_TOT)
INTEGER :: I,J,N
REAL(EB) :: MWR_N

DO N=1,N_TOT
   DO J=-1,JBP1+1
      DO I=-1,IBP1+1
         Q_PL(I,J,N) = RHOP(I,J,K_PL)*ZZP(I,J,K_PL,N)
      ENDDO
   ENDDO
ENDDO
IF (DO_MW) THEN
   MWR_N = MWR_Z(1)
   DO J=-1,JBP1+1
      DO I=-1,IBP1+1
         Q_PL(I,J,0) = MWR_N*Q_PL(I,J,1)
      ENDDO
   ENDDO
   DO N=2,N_TR
      MWR_N = MWR_Z(N)
      DO J=-1,JBP1+1
         DO I=-1,IBP1+1
            Q_PL(I,J,0) = Q_PL(I,J,0) + MWR_N*Q_PL(I,J,N)
         ENDDO
      ENDDO
   ENDDO
ENDIF

END SUBROUTINE COMPUTE_Q_PLANE


PURE SUBROUTINE MASS_DENSITY_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
   N_TOT,N_TR,N_CELLS,LIMITER,IS_PREDICTOR,DO_MW,CLAMP_S1,DT, &
   UU,VV,WW,RHOP,ZZP,RHO_OLD,ZZ_OUT,DEL_RDZ, &
   RDX,RDY,RDZ,R_RAD,RRN,MWR_Z,MW_Z,CELL_INDEX,CELL_ARR, &
   BND_FX0,BND_FX1,BND_FY0,BND_FY1,BND_FZ0,BND_FZ1, &
   FZ_PRV,Q_SLAB,FX_R,FY_PRV,FY_CUR,FZ_CUR,MW_RSUM,MW_RMAX,MDOT)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,LIMITER
LOGICAL, INTENT(IN) :: IS_PREDICTOR,DO_MW,CLAMP_S1
REAL(EB), INTENT(IN) :: DT
REAL(EB), INTENT(IN) :: UU(-1:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: VV( 0:IBP1,-1:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: WW( 0:IBP1,0:JBP1,-1:KBP1)
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: RHO_OLD(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(INOUT) :: ZZ_OUT(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: DEL_RDZ(0:IBP1,0:JBP1,0:KBP1,1:N_TOT)
REAL(EB), INTENT(IN) :: RDX(0:IBP1),RDY(0:JBP1),RDZ(0:KBP1),R_RAD(0:IBAR),RRN(0:IBP1)
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR),MW_Z(1:N_TR)
INTEGER, INTENT(IN) :: CELL_INDEX(0:IBP1,0:JBP1,0:KBP1)
TYPE(CELL_TYPE), INTENT(IN) :: CELL_ARR(0:N_CELLS)
REAL(EB), INTENT(INOUT) :: BND_FX0(1:JBAR,1:KBAR,1:N_TOT),BND_FX1(1:JBAR,1:KBAR,1:N_TOT)
REAL(EB), INTENT(INOUT) :: BND_FY0(1:IBAR,1:KBAR,1:N_TOT),BND_FY1(1:IBAR,1:KBAR,1:N_TOT)
REAL(EB), INTENT(INOUT) :: BND_FZ0(1:IBAR,1:JBAR,1:N_TOT),BND_FZ1(1:IBAR,1:JBAR,1:N_TOT)
REAL(EB), INTENT(INOUT) :: FZ_PRV(1:IBAR,1:JBAR,1:N_TOT)
REAL(EB), INTENT(INOUT) :: Q_SLAB(-1:IBP1+1,-1:JBP1+1,0:N_TOT,4)
REAL(EB), INTENT(INOUT) :: FX_R(0:IBAR,0:N_TOT)
REAL(EB), INTENT(INOUT) :: FY_PRV(1:IBAR,0:N_TOT),FY_CUR(1:IBAR,0:N_TOT),FZ_CUR(1:IBAR,0:N_TOT)
REAL(EB), INTENT(INOUT) :: MW_RSUM(0:IBAR),MW_RMAX(0:IBAR)
REAL(EB), INTENT(IN), OPTIONAL :: MDOT(0:IBP1,0:JBP1,0:KBP1,1:N_TR)

INTEGER :: I,J,K,N,K0,IC,S_KM1,S_K0,S_KP1,S_KP2,S_TMP,N_START
INTEGER :: IMAX_R(0:IBAR)
LOGICAL :: IS_GAS(1:IBAR),ALL_GAS,USE_CHARM,USE_SUPERBEE,USE_MDOT,IS_CART
REAL(EB) :: RHS,RDY_J,RDZ_K,HALF_DT,RRX(1:IBAR)

USE_CHARM    = (LIMITER == CHARM_LIMITER)
USE_SUPERBEE = (LIMITER == SUPERBEE_LIMITER)
USE_MDOT     = PRESENT(MDOT)
IS_CART      = (.NOT.CYLINDRICAL)
HALF_DT      = 0.5_EB*DT
S_KM1 = 1 ; S_K0 = 2 ; S_KP1 = 3 ; S_KP2 = 4
N_START = MERGE(0, 1, DO_MW)
DO I=1,IBAR
   RRX(I) = RDX(I)*RRN(I)
ENDDO

! Prime 4-plane rolling Q_SLAB for K_face = K_LO - 1 (planes K_LO-2 .. K_LO+1)
CALL COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO-2,RHOP,ZZP,MWR_Z,Q_SLAB(:,:,:,1))
CALL COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO-1,RHOP,ZZP,MWR_Z,Q_SLAB(:,:,:,2))
CALL COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO  ,RHOP,ZZP,MWR_Z,Q_SLAB(:,:,:,3))
CALL COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO+1,RHOP,ZZP,MWR_Z,Q_SLAB(:,:,:,4))

! Prime bottom Z-face plane FZ_PRV at K0 = K_LO - 1
K0 = K_LO - 1
DO J=1,JBAR
   IF (USE_SUPERBEE) THEN
      DO N=N_START,N_TOT
         CALL FLUX_LIMIT_SUPERBEE_1D(1,IBAR,WW(1:IBAR,J,K0), &
            Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
            Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
      ENDDO
   ELSEIF (USE_CHARM) THEN
      DO N=N_START,N_TOT
         CALL FLUX_LIMIT_CHARM_1D(1,IBAR,WW(1:IBAR,J,K0), &
            Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
            Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
      ENDDO
   ELSE
      DO N=N_START,N_TOT
         CALL FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,WW(1:IBAR,J,K0), &
            Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
            Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
      ENDDO
   ENDIF
   IF (DO_MW) THEN
      CALL APPLY_MW_CORR_ROW(1,IBAR,N_TR,N_TOT,MWR_Z,MW_Z,FZ_CUR,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
   ELSEIF (CLAMP_S1) THEN
      DO I=1,IBAR
         FZ_CUR(I,1) = MAX(0._EB, FZ_CUR(I,1))
      ENDDO
   ENDIF
   DO N=1,N_TOT
      DO I=1,IBAR
         FZ_PRV(I,J,N) = FZ_CUR(I,N)
      ENDDO
   ENDDO
   IF (K_LO == 1) THEN
      DO N=1,N_TOT
         DO I=1,IBAR
            BND_FZ0(I,J,N) = FZ_CUR(I,N)
         ENDDO
      ENDDO
   ENDIF
ENDDO

! March K = K_LO..K_HI computing FX/FY/FZ in L1/L2 cache and immediately updating ZZ_OUT

DO K=K_LO,K_HI
   RDZ_K = RDZ(K)

   S_TMP = S_KM1 ; S_KM1 = S_K0 ; S_K0 = S_KP1 ; S_KP1 = S_KP2 ; S_KP2 = S_TMP
   CALL COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K+2,RHOP,ZZP,MWR_Z,Q_SLAB(:,:,:,S_KP2))

   ! Prime Y-face row J = 0 at plane K into FY_PRV
   IF (USE_SUPERBEE) THEN
      DO N=N_START,N_TOT
         CALL FLUX_LIMIT_SUPERBEE_1D(1,IBAR,VV(1:IBAR,0,K), &
            Q_SLAB(1:IBAR,-1,N,S_K0),Q_SLAB(1:IBAR,0,N,S_K0), &
            Q_SLAB(1:IBAR, 1,N,S_K0),Q_SLAB(1:IBAR,2,N,S_K0),FY_PRV(1:IBAR,N))
      ENDDO
   ELSEIF (USE_CHARM) THEN
      DO N=N_START,N_TOT
         CALL FLUX_LIMIT_CHARM_1D(1,IBAR,VV(1:IBAR,0,K), &
            Q_SLAB(1:IBAR,-1,N,S_K0),Q_SLAB(1:IBAR,0,N,S_K0), &
            Q_SLAB(1:IBAR, 1,N,S_K0),Q_SLAB(1:IBAR,2,N,S_K0),FY_PRV(1:IBAR,N))
      ENDDO
   ELSE
      DO N=N_START,N_TOT
         CALL FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,VV(1:IBAR,0,K), &
            Q_SLAB(1:IBAR,-1,N,S_K0),Q_SLAB(1:IBAR,0,N,S_K0), &
            Q_SLAB(1:IBAR, 1,N,S_K0),Q_SLAB(1:IBAR,2,N,S_K0),FY_PRV(1:IBAR,N))
      ENDDO
   ENDIF
   IF (DO_MW) THEN
      CALL APPLY_MW_CORR_ROW(1,IBAR,N_TR,N_TOT,MWR_Z,MW_Z,FY_PRV,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
   ELSEIF (CLAMP_S1) THEN
      DO I=1,IBAR
         FY_PRV(I,1) = MAX(0._EB, FY_PRV(I,1))
      ENDDO
   ENDIF
   DO N=1,N_TOT
      DO I=1,IBAR
         BND_FY0(I,K,N) = FY_PRV(I,N)
      ENDDO
   ENDDO

   DO J=1,JBAR
      RDY_J = RDY(J)

      ! (1) X-faces FX_R(0:IBAR, 0:N_TOT) at (J, K)
      IF (USE_SUPERBEE) THEN
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_SUPERBEE_1D(0,IBAR,UU(0:IBAR,J,K), &
               Q_SLAB(-1:IBAR-1,J,N,S_K0),Q_SLAB(0:IBAR  ,J,N,S_K0), &
               Q_SLAB( 1:IBAR+1,J,N,S_K0),Q_SLAB(2:IBAR+2,J,N,S_K0),FX_R(0:IBAR,N))
         ENDDO
      ELSEIF (USE_CHARM) THEN
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_CHARM_1D(0,IBAR,UU(0:IBAR,J,K), &
               Q_SLAB(-1:IBAR-1,J,N,S_K0),Q_SLAB(0:IBAR  ,J,N,S_K0), &
               Q_SLAB( 1:IBAR+1,J,N,S_K0),Q_SLAB(2:IBAR+2,J,N,S_K0),FX_R(0:IBAR,N))
         ENDDO
      ELSE
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_ROW_1D(0,IBAR,LIMITER,UU(0:IBAR,J,K), &
               Q_SLAB(-1:IBAR-1,J,N,S_K0),Q_SLAB(0:IBAR  ,J,N,S_K0), &
               Q_SLAB( 1:IBAR+1,J,N,S_K0),Q_SLAB(2:IBAR+2,J,N,S_K0),FX_R(0:IBAR,N))
         ENDDO
      ENDIF
      IF (DO_MW) THEN
         CALL APPLY_MW_CORR_ROW(0,IBAR,N_TR,N_TOT,MWR_Z,MW_Z,FX_R,MW_RSUM(0:IBAR),MW_RMAX(0:IBAR),IMAX_R(0:IBAR))
      ELSEIF (CLAMP_S1) THEN
         DO I=0,IBAR
            FX_R(I,1) = MAX(0._EB, FX_R(I,1))
         ENDDO
      ENDIF
      DO N=1,N_TOT
         BND_FX0(J,K,N) = FX_R(0,N)
         BND_FX1(J,K,N) = FX_R(IBAR,N)
      ENDDO

      ! (2) Y-faces FY_CUR(1:IBAR, 0:N_TOT) at (J, K)
      IF (USE_SUPERBEE) THEN
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_SUPERBEE_1D(1,IBAR,VV(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J-1,N,S_K0),Q_SLAB(1:IBAR,J  ,N,S_K0), &
               Q_SLAB(1:IBAR,J+1,N,S_K0),Q_SLAB(1:IBAR,J+2,N,S_K0),FY_CUR(1:IBAR,N))
         ENDDO
      ELSEIF (USE_CHARM) THEN
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_CHARM_1D(1,IBAR,VV(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J-1,N,S_K0),Q_SLAB(1:IBAR,J  ,N,S_K0), &
               Q_SLAB(1:IBAR,J+1,N,S_K0),Q_SLAB(1:IBAR,J+2,N,S_K0),FY_CUR(1:IBAR,N))
         ENDDO
      ELSE
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,VV(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J-1,N,S_K0),Q_SLAB(1:IBAR,J  ,N,S_K0), &
               Q_SLAB(1:IBAR,J+1,N,S_K0),Q_SLAB(1:IBAR,J+2,N,S_K0),FY_CUR(1:IBAR,N))
         ENDDO
      ENDIF
      IF (DO_MW) THEN
         CALL APPLY_MW_CORR_ROW(1,IBAR,N_TR,N_TOT,MWR_Z,MW_Z,FY_CUR,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
      ELSEIF (CLAMP_S1) THEN
         DO I=1,IBAR
            FY_CUR(I,1) = MAX(0._EB, FY_CUR(I,1))
         ENDDO
      ENDIF
      IF (J == JBAR) THEN
         DO N=1,N_TOT
            DO I=1,IBAR
               BND_FY1(I,K,N) = FY_CUR(I,N)
            ENDDO
         ENDDO
      ENDIF

      ! (3) Z-faces FZ_CUR(1:IBAR, 0:N_TOT) at (J, K)
      IF (USE_SUPERBEE) THEN
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_SUPERBEE_1D(1,IBAR,WW(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
               Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
         ENDDO
      ELSEIF (USE_CHARM) THEN
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_CHARM_1D(1,IBAR,WW(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
               Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
         ENDDO
      ELSE
         DO N=N_START,N_TOT
            CALL FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,WW(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
               Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
         ENDDO
      ENDIF
      IF (DO_MW) THEN
         CALL APPLY_MW_CORR_ROW(1,IBAR,N_TR,N_TOT,MWR_Z,MW_Z,FZ_CUR,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
      ELSEIF (CLAMP_S1) THEN
         DO I=1,IBAR
            FZ_CUR(I,1) = MAX(0._EB, FZ_CUR(I,1))
         ENDDO
      ENDIF
      IF (K == KBAR) THEN
         DO N=1,N_TOT
            DO I=1,IBAR
               BND_FZ1(I,J,N) = FZ_CUR(I,N)
            ENDDO
         ENDDO
      ENDIF

      ! (4) Scan gas-cell mask once for row (1:IBAR, J, K)
      ALL_GAS = .TRUE.
      DO I=1,IBAR
         IC = CELL_INDEX(I,J,K)
         IF (IC == 0) THEN
            IS_GAS(I) = .TRUE.
         ELSEIF (CELL_ARR(IC)%SOLID) THEN
            IS_GAS(I) = .FALSE.
            ALL_GAS   = .FALSE.
         ELSE
            IS_GAS(I) = .TRUE.
         ENDIF
      ENDDO

      ! (5) Fused divergence update into ZZ_OUT (reusing Q_SLAB(I,J,N,S_K0) = RHOP*ZZP!) + advance rolling FY_PRV and FZ_PRV
      IF (IS_PREDICTOR) THEN
         IF (ALL_GAS .AND. IS_CART) THEN
            DO N=1,N_TOT
               IF (USE_MDOT .AND. N <= N_TR) THEN
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)   - FX_R(I-1,N)*UU(I-1,J,K))*RDX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K) - FY_PRV(I,N)*VV(I,J-1,K))*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K) - FZ_PRV(I,J,N)*WW(I,J,K-1))*RDZ_K
                     ZZ_OUT(I,J,K,N) = Q_SLAB(I,J,N,S_K0) - DT*RHS + DT*MDOT(I,J,K,N)
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ELSE
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)   - FX_R(I-1,N)*UU(I-1,J,K))*RDX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K) - FY_PRV(I,N)*VV(I,J-1,K))*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K) - FZ_PRV(I,J,N)*WW(I,J,K-1))*RDZ_K
                     ZZ_OUT(I,J,K,N) = Q_SLAB(I,J,N,S_K0) - DT*RHS
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ENDIF
            ENDDO
         ELSEIF (ALL_GAS) THEN
            DO N=1,N_TOT
               IF (USE_MDOT .AND. N <= N_TR) THEN
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                     ZZ_OUT(I,J,K,N) = Q_SLAB(I,J,N,S_K0) - DT*RHS + DT*MDOT(I,J,K,N)
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ELSE
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                     ZZ_OUT(I,J,K,N) = Q_SLAB(I,J,N,S_K0) - DT*RHS
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ENDIF
            ENDDO
         ELSE
            DO N=1,N_TOT
               IF (USE_MDOT .AND. N <= N_TR) THEN
                  DO I=1,IBAR
                     IF (IS_GAS(I)) THEN
                        RHS = - DEL_RDZ(I,J,K,N) &
                            + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                            + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                            + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                        ZZ_OUT(I,J,K,N) = Q_SLAB(I,J,N,S_K0) - DT*RHS + DT*MDOT(I,J,K,N)
                     ENDIF
                     FY_PRV(I,N)   = FY_CUR(I,N)
                     FZ_PRV(I,J,N) = FZ_CUR(I,N)
                  ENDDO
               ELSE
                  DO I=1,IBAR
                     IF (IS_GAS(I)) THEN
                        RHS = - DEL_RDZ(I,J,K,N) &
                            + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                            + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                            + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                        ZZ_OUT(I,J,K,N) = Q_SLAB(I,J,N,S_K0) - DT*RHS
                     ENDIF
                     FY_PRV(I,N)   = FY_CUR(I,N)
                     FZ_PRV(I,J,N) = FZ_CUR(I,N)
                  ENDDO
               ENDIF
            ENDDO
         ENDIF
      ELSE
         IF (ALL_GAS .AND. IS_CART) THEN
            DO N=1,N_TOT
               IF (USE_MDOT .AND. N <= N_TR) THEN
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)   - FX_R(I-1,N)*UU(I-1,J,K))*RDX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K) - FY_PRV(I,N)*VV(I,J-1,K))*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K) - FZ_PRV(I,J,N)*WW(I,J,K-1))*RDZ_K
                     ZZ_OUT(I,J,K,N) = 0.5_EB*( RHO_OLD(I,J,K)*ZZ_OUT(I,J,K,N) + Q_SLAB(I,J,N,S_K0) - DT*RHS ) + &
                                       HALF_DT*MDOT(I,J,K,N)
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ELSE
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)   - FX_R(I-1,N)*UU(I-1,J,K))*RDX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K) - FY_PRV(I,N)*VV(I,J-1,K))*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K) - FZ_PRV(I,J,N)*WW(I,J,K-1))*RDZ_K
                     ZZ_OUT(I,J,K,N) = 0.5_EB*( RHO_OLD(I,J,K)*ZZ_OUT(I,J,K,N) + Q_SLAB(I,J,N,S_K0) - DT*RHS )
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ENDIF
            ENDDO
         ELSEIF (ALL_GAS) THEN
            DO N=1,N_TOT
               IF (USE_MDOT .AND. N <= N_TR) THEN
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                     ZZ_OUT(I,J,K,N) = 0.5_EB*( RHO_OLD(I,J,K)*ZZ_OUT(I,J,K,N) + Q_SLAB(I,J,N,S_K0) - DT*RHS ) + &
                                       HALF_DT*MDOT(I,J,K,N)
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ELSE
                  DO I=1,IBAR
                     RHS = - DEL_RDZ(I,J,K,N) &
                         + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                         + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                         + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                     ZZ_OUT(I,J,K,N) = 0.5_EB*( RHO_OLD(I,J,K)*ZZ_OUT(I,J,K,N) + Q_SLAB(I,J,N,S_K0) - DT*RHS )
                     FY_PRV(I,N)     = FY_CUR(I,N)
                     FZ_PRV(I,J,N)   = FZ_CUR(I,N)
                  ENDDO
               ENDIF
            ENDDO
         ELSE
            DO N=1,N_TOT
               IF (USE_MDOT .AND. N <= N_TR) THEN
                  DO I=1,IBAR
                     IF (IS_GAS(I)) THEN
                        RHS = - DEL_RDZ(I,J,K,N) &
                            + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                            + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                            + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                        ZZ_OUT(I,J,K,N) = 0.5_EB*( RHO_OLD(I,J,K)*ZZ_OUT(I,J,K,N) + Q_SLAB(I,J,N,S_K0) - DT*RHS ) + &
                                          HALF_DT*MDOT(I,J,K,N)
                     ENDIF
                     FY_PRV(I,N)   = FY_CUR(I,N)
                     FZ_PRV(I,J,N) = FZ_CUR(I,N)
                  ENDDO
               ELSE
                  DO I=1,IBAR
                     IF (IS_GAS(I)) THEN
                        RHS = - DEL_RDZ(I,J,K,N) &
                            + (FX_R(I,N)*UU(I,J,K)*R_RAD(I) - FX_R(I-1,N)*UU(I-1,J,K)*R_RAD(I-1))*RRX(I) &
                            + (FY_CUR(I,N)*VV(I,J,K)        - FY_PRV(I,N)*VV(I,J-1,K)           )*RDY_J  &
                            + (FZ_CUR(I,N)*WW(I,J,K)        - FZ_PRV(I,J,N)*WW(I,J,K-1)         )*RDZ_K
                        ZZ_OUT(I,J,K,N) = 0.5_EB*( RHO_OLD(I,J,K)*ZZ_OUT(I,J,K,N) + Q_SLAB(I,J,N,S_K0) - DT*RHS )
                     ENDIF
                     FY_PRV(I,N)   = FY_CUR(I,N)
                     FZ_PRV(I,J,N) = FZ_CUR(I,N)
                  ENDDO
               ENDIF
            ENDDO
         ENDIF
      ENDIF
   ENDDO
ENDDO

END SUBROUTINE MASS_DENSITY_ZSLAB_CHUNK


PURE SUBROUTINE MASS_EVAL_SINGLE_FACE(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,LIMITER, &
   DO_MW,CLAMP_S1,FI,FJ,FK,IAX,VEL,CLAMP_DIR,RHOP,ZZP,MWR_Z,MW_Z,F_OUT)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,N_TOT,N_TR,LIMITER,FI,FJ,FK,IAX,CLAMP_DIR
LOGICAL, INTENT(IN) :: DO_MW,CLAMP_S1
REAL(EB), INTENT(IN) :: VEL
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR),MW_Z(1:N_TR)
REAL(EB), INTENT(OUT) :: F_OUT(1:N_TOT)

INTEGER :: DI,DJ,DK,N,M,IDX_MAX
REAL(EB) :: RM1,R0,RP1,RP2,QM1,Q0,QP1,QP2,Q0_M1,Q0_0,Q0_P1,Q0_P2,F0_VAL,RSUM,RMAX

! Silence unused dimension dummy warnings cleanly
IF (IBAR < 0 .OR. JBAR < 0 .OR. KBAR < 0) RETURN

DI = 0 ; DJ = 0 ; DK = 0
SELECT CASE(IAX)
   CASE(1); DI = 1
   CASE(2); DJ = 1
   CASE(3); DK = 1
END SELECT

IF (CLAMP_DIR == 1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   ! Off-wall clamp for IOR > 0 (VEL > 0, DU_UP = 0 => first-order upwind Q(FI,FJ,FK))
   R0 = RHOP(FI,FJ,FK)
   DO N=1,N_TOT
      F_OUT(N) = R0*ZZP(FI,FJ,FK,N)
   ENDDO
   IF (DO_MW) THEN
      Q0_0 = 0._EB
      DO M=1,N_TR
         Q0_0 = Q0_0 + MWR_Z(M)*ZZP(FI,FJ,FK,M)
      ENDDO
      F0_VAL = R0*Q0_0
      RMAX = F_OUT(1) ; IDX_MAX = 1 ; RSUM = F_OUT(1)*MWR_Z(1)
      DO M=2,N_TR
         RSUM = RSUM + F_OUT(M)*MWR_Z(M)
         IF (F_OUT(M) > RMAX) THEN
            RMAX = F_OUT(M) ; IDX_MAX = M
         ENDIF
      ENDDO
      F_OUT(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM) + RMAX*MWR_Z(IDX_MAX))
   ELSEIF (CLAMP_S1) THEN
      F_OUT(1) = MAX(0._EB, F_OUT(1))
   ENDIF
   RETURN
ELSEIF (CLAMP_DIR == -1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   ! Off-wall clamp for IOR < 0 (VEL < 0, DU_UP = 0 => first-order upwind Q(FI+DI,FJ+DJ,FK+DK))
   RP1 = RHOP(FI+DI,FJ+DJ,FK+DK)
   DO N=1,N_TOT
      F_OUT(N) = RP1*ZZP(FI+DI,FJ+DJ,FK+DK,N)
   ENDDO
   IF (DO_MW) THEN
      Q0_P1 = 0._EB
      DO M=1,N_TR
         Q0_P1 = Q0_P1 + MWR_Z(M)*ZZP(FI+DI,FJ+DJ,FK+DK,M)
      ENDDO
      F0_VAL = RP1*Q0_P1
      RMAX = F_OUT(1) ; IDX_MAX = 1 ; RSUM = F_OUT(1)*MWR_Z(1)
      DO M=2,N_TR
         RSUM = RSUM + F_OUT(M)*MWR_Z(M)
         IF (F_OUT(M) > RMAX) THEN
            RMAX = F_OUT(M) ; IDX_MAX = M
         ENDIF
      ENDDO
      F_OUT(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM) + RMAX*MWR_Z(IDX_MAX))
   ELSEIF (CLAMP_S1) THEN
      F_OUT(1) = MAX(0._EB, F_OUT(1))
   ENDIF
   RETURN
ENDIF

RM1 = RHOP(FI-DI  ,FJ-DJ  ,FK-DK  )
R0  = RHOP(FI     ,FJ     ,FK     )
RP1 = RHOP(FI+DI  ,FJ+DJ  ,FK+DK  )
RP2 = RHOP(FI+2*DI,FJ+2*DJ,FK+2*DK)

DO N=1,N_TOT
   QM1 = RM1*ZZP(FI-DI  ,FJ-DJ  ,FK-DK  ,N)
   Q0  = R0 *ZZP(FI     ,FJ     ,FK     ,N)
   QP1 = RP1*ZZP(FI+DI  ,FJ+DJ  ,FK+DK  ,N)
   QP2 = RP2*ZZP(FI+2*DI,FJ+2*DJ,FK+2*DK,N)
   F_OUT(N) = FLUX_LIMIT_SCALAR(LIMITER,VEL,QM1,Q0,QP1,QP2)
ENDDO

IF (DO_MW) THEN
   Q0_M1 = 0._EB ; Q0_0 = 0._EB ; Q0_P1 = 0._EB ; Q0_P2 = 0._EB
   DO M=1,N_TR
      Q0_M1 = Q0_M1 + MWR_Z(M)*ZZP(FI-DI  ,FJ-DJ  ,FK-DK  ,M)
      Q0_0  = Q0_0  + MWR_Z(M)*ZZP(FI     ,FJ     ,FK     ,M)
      Q0_P1 = Q0_P1 + MWR_Z(M)*ZZP(FI+DI  ,FJ+DJ  ,FK+DK  ,M)
      Q0_P2 = Q0_P2 + MWR_Z(M)*ZZP(FI+2*DI,FJ+2*DJ,FK+2*DK,M)
   ENDDO
   F0_VAL = FLUX_LIMIT_SCALAR(LIMITER,VEL,RM1*Q0_M1,R0*Q0_0,RP1*Q0_P1,RP2*Q0_P2)
   RMAX = F_OUT(1) ; IDX_MAX = 1 ; RSUM = F_OUT(1)*MWR_Z(1)
   DO M=2,N_TR
      RSUM = RSUM + F_OUT(M)*MWR_Z(M)
      IF (F_OUT(M) > RMAX) THEN
         RMAX = F_OUT(M) ; IDX_MAX = M
      ENDIF
   ENDDO
   F_OUT(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM) + RMAX*MWR_Z(IDX_MAX))
ELSEIF (CLAMP_S1) THEN
   F_OUT(1) = MAX(0._EB, F_OUT(1))
ENDIF

END SUBROUTINE MASS_EVAL_SINGLE_FACE


PURE REAL(EB) FUNCTION FLUX_LIMIT_SCALAR(LIMITER,VEL,QM1,Q0,QP1,QP2)

INTEGER, INTENT(IN) :: LIMITER
REAL(EB), INTENT(IN) :: VEL,QM1,Q0,QP1,QP2
LOGICAL :: POS
REAL(EB) :: DU_LOC,ADU_LOC,DU_UP,SDU_UP,S_SUM

SELECT CASE(LIMITER)
   CASE(CENTRAL_LIMITER)
      FLUX_LIMIT_SCALAR = 0.5_EB*(Q0 + QP1)
   CASE(GODUNOV_LIMITER)
      FLUX_LIMIT_SCALAR = MERGE(Q0, QP1, VEL > 0._EB)
   CASE(SUPERBEE_LIMITER)
      POS     = (VEL > 0._EB)
      DU_LOC  = QP1 - Q0
      ADU_LOC = ABS(DU_LOC)
      DU_UP   = MERGE(Q0 - QM1, QP2 - QP1, POS)
      SDU_UP  = SIGN(1._EB,DU_LOC)*DU_UP
      FLUX_LIMIT_SCALAR = MERGE(Q0, QP1, POS) + MERGE(0.5_EB, -0.5_EB, POS) * &
                          SIGN(MAX(0._EB, MIN(2._EB*SDU_UP, ADU_LOC), MIN(SDU_UP, 2._EB*ADU_LOC)), DU_LOC)
   CASE(MINMOD_LIMITER)
      POS     = (VEL > 0._EB)
      DU_LOC  = QP1 - Q0
      ADU_LOC = ABS(DU_LOC)
      DU_UP   = MERGE(Q0 - QM1, QP2 - QP1, POS)
      SDU_UP  = SIGN(1._EB,DU_LOC)*DU_UP
      FLUX_LIMIT_SCALAR = MERGE(Q0, QP1, POS) + MERGE(0.5_EB, -0.5_EB, POS) * &
                          SIGN(MAX(0._EB, MIN(SDU_UP, ADU_LOC)), DU_LOC)
   CASE(CHARM_LIMITER)
      DU_LOC = QP1 - Q0
      IF (VEL > 0._EB) THEN
         IF (DU_LOC == 0._EB) THEN
            FLUX_LIMIT_SCALAR = Q0
         ELSE
            DU_UP = Q0 - QM1
            IF (ABS(DU_UP) > TWENTY_EPSILON_EB .AND. DU_LOC*DU_UP > 0._EB) THEN
               S_SUM = DU_LOC + DU_UP
               FLUX_LIMIT_SCALAR = Q0 + 0.5_EB*(DU_LOC*DU_UP*(3._EB*DU_LOC + DU_UP))/(S_SUM*S_SUM)
            ELSE
               FLUX_LIMIT_SCALAR = Q0
            ENDIF
         ENDIF
      ELSE
         IF (DU_LOC == 0._EB) THEN
            FLUX_LIMIT_SCALAR = QP1
         ELSE
            DU_UP = QP2 - QP1
            IF (ABS(DU_UP) > TWENTY_EPSILON_EB .AND. DU_LOC*DU_UP > 0._EB) THEN
               S_SUM = DU_LOC + DU_UP
               FLUX_LIMIT_SCALAR = QP1 - 0.5_EB*(DU_LOC*DU_UP*(3._EB*DU_LOC + DU_UP))/(S_SUM*S_SUM)
            ELSE
               FLUX_LIMIT_SCALAR = QP1
            ENDIF
         ENDIF
      ENDIF
   CASE DEFAULT
      FLUX_LIMIT_SCALAR = Q0
END SELECT

END FUNCTION FLUX_LIMIT_SCALAR


!> \brief Return .TRUE. if gas cell (I_C,J_C,K_C) has a closed wall on face IOR_C

LOGICAL FUNCTION IS_CLOSED_WALL_FACE(I_C,J_C,K_C,IOR_C)
INTEGER, INTENT(IN) :: I_C,J_C,K_C,IOR_C
INTEGER :: IC_C,IW_C

IS_CLOSED_WALL_FACE = .FALSE.
IF (I_C<1 .OR. I_C>IBAR .OR. J_C<1 .OR. J_C>JBAR .OR. K_C<1 .OR. K_C>KBAR) RETURN
IC_C = CELL_INDEX(I_C,J_C,K_C)
IF (IC_C<=0) RETURN
IW_C = CELL(IC_C)%WALL_INDEX(IOR_C)
IF (IW_C>0) THEN
   IF (WALL(IW_C)%BOUNDARY_TYPE/=NULL_BOUNDARY .AND. &
       WALL(IW_C)%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY .AND. &
       WALL(IW_C)%BOUNDARY_TYPE/=OPEN_BOUNDARY) IS_CLOSED_WALL_FACE = .TRUE.
ENDIF

END FUNCTION IS_CLOSED_WALL_FACE

END MODULE MASS
