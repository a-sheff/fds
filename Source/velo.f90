!> \brief Collection of velocity routines.
!> Computes the velocity flux terms, baroclinic torque correction terms, and performs the CFL check.

MODULE VELO

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
!$ USE OMP_LIB

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

TYPE VELO_ZSLAB_BUF_TYPE
   REAL(EB), ALLOCATABLE :: BUF(:)
END TYPE VELO_ZSLAB_BUF_TYPE

TYPE VELO_EDGE_CACHE_TYPE
   INTEGER :: N_ACT         = 0
   INTEGER :: N_CELL_CACHED = -1
   INTEGER :: N_EDGE_CACHED = -1
   INTEGER, ALLOCATABLE :: EC(:,:)
END TYPE VELO_EDGE_CACHE_TYPE

LOGICAL, SAVE :: VELO_ZSLAB_ENV_CHECKED = .FALSE.
LOGICAL, SAVE :: VELO_ZSLAB_ENABLED     = .TRUE.
TYPE(VELO_ZSLAB_BUF_TYPE), ALLOCATABLE, SAVE :: VELO_ZSLAB_POOL(:)
TYPE(VELO_EDGE_CACHE_TYPE), ALLOCATABLE, SAVE :: VELO_EDGE_CACHE(:)

PUBLIC VELOCITY_PREDICTOR,VELOCITY_CORRECTOR,NO_FLUX,BAROCLINIC_CORRECTION,MATCH_VELOCITY,MATCH_VELOCITY_FLUX,&
       VELOCITY_BC,COMPUTE_VISCOSITY,VISCOSITY_BC,VELOCITY_FLUX,VELOCITY_FLUX_CYLINDRICAL,&
       CHECK_STABILITY


CONTAINS


!> \brief Compute the viscosity of the gas.
!> \callergraph
!> \callgraph
!> \param NM Mesh number.
!> \param APPLY_TO_ESTIMATED_VARIABLES Flag indicating \f$\mu(T,\mathbf{u})\f$ or \f$\mu(T^*,\mathbf{u}^*)\f$

SUBROUTINE COMPUTE_VISCOSITY(NM,APPLY_TO_ESTIMATED_VARIABLES)

USE PHYSICAL_FUNCTIONS, ONLY: GET_VISCOSITY,GET_POTENTIAL_TEMPERATURE,GET_CONDUCTIVITY,GET_SPECIFIC_HEAT
USE TURBULENCE, ONLY: VARDEN_DYNSMAG,TEST_FILTER,FILL_EDGES,WALE_VISCOSITY,WALL_MODEL,CEILING_JET_EDDY_VISCOSITY
USE MATH_FUNCTIONS, ONLY:EVALUATE_RAMP
USE CC_SCALARS, ONLY : CC_COMPUTE_KRES,CC_COMPUTE_VISCOSITY,CUTFACE_VELOCITIES
USE APPLE_GPU, ONLY : APPLE_VELO_DEARDORFF_3D, APPLE_VELO_WALE_VREMAN_3D, &
                      APPLE_USE_METAL_CC_IBM, APPLE_VELO_KRES_3D
INTEGER, INTENT(IN) :: NM
LOGICAL, INTENT(IN) :: APPLY_TO_ESTIMATED_VARIABLES
LOGICAL :: GPU_DEARDORFF_DONE, GPU_KRES_DONE, FUSE_DEARDORFF_MU
INTEGER, PARAMETER :: N_SPEC_STK = 64
REAL(EB) :: ZZ_STK(N_SPEC_STK)
REAL(EB), ALLOCATABLE, DIMENSION(:) :: ZZ_GET
LOGICAL :: USE_ZZ_HEAP
REAL(EB) :: NU_EDDY,DELTA,KSGS,U2,V2,W2,AA,A_IJ(3,3),BB,B_IJ(3,3),&
            DUDX,DUDY,DUDZ,DVDX,DVDY,DVDZ,DWDX,DWDY,DWDZ,VDF,WGT,T_NOW,&
            U_TANG_CJ,ROUGH_CJ,SLIP_CJ,U_TAU_CJ,Y_PLUS_CJ,WC_CJ,DWDZ_CJ,W_HOT_CJ,DT_HOT_CJ,&
            DZ_CJ,DRHODZ_CJ,N2_CJ,S_V_CJ,NU_CJ,UP_M,UP_P,VP_M,VP_P
REAL(EB), PARAMETER :: RAPLUS=1._EB/26._EB
INTEGER :: I,J,K,IIG,JJG,KKG,II,JJ,IW,IC,KM_CJ,KP_CJ
TYPE(MESH_TYPE), POINTER :: M
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: RHOP,UP,VP,WP, &
                                                   UP_HAT,VP_HAT,WP_HAT, &
                                                   UU,VV,WW
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: ZZP
INTEGER, POINTER, DIMENSION(:,:,:) :: CELL_COUNTER
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2
TYPE(SURFACE_TYPE), POINTER :: SF

T_NOW = CURRENT_TIME()

CALL POINT_TO_MESH(NM)
M => MESHES(NM)

IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
   RHOP => M%RHOS
   UU   => M%US
   VV   => M%VS
   WW   => M%WS
   ZZP  => M%ZZS
ELSE
   RHOP => M%RHO
   UU   => M%U
   VV   => M%V
   WW   => M%W
   ZZP  => M%ZZ
ENDIF

! Define cut-face velocities before GPU or CPU viscosity evaluation
IF (CC_IBM) THEN
   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   T_NOW = CURRENT_TIME()
   CALL CUTFACE_VELOCITIES(NM,UU,VV,WW,CUTFACES=.TRUE.)
   T_USED(14) = T_USED(14) + CURRENT_TIME() - T_NOW
   T_NOW = CURRENT_TIME()
ENDIF

! Fused Apple Silicon Metal GPU paths for MU_DNS + Deardorff / WALE / VREMAN + MU (+ KRES)

GPU_DEARDORFF_DONE = .FALSE.
GPU_KRES_DONE      = .FALSE.
IF (.NOT.TEST_NEW_KSGS_MODEL .AND. .NOT.ANY(SURFACE(:)%NEAR_WALL_TURB_MODEL==CONSMAG)) THEN
   IF (SIM_MODE/=SVLES_MODE .AND. TURB_MODEL==DEARDORFF .AND. (.NOT.CC_IBM .OR. APPLE_USE_METAL_CC_IBM())) THEN
      GPU_DEARDORFF_DONE = APPLE_VELO_DEARDORFF_3D(NM, APPLY_TO_ESTIMATED_VARIABLES)
   ELSEIF (TURB_MODEL==WALE .AND. (.NOT.CC_IBM .OR. APPLE_USE_METAL_CC_IBM())) THEN
      GPU_DEARDORFF_DONE = APPLE_VELO_WALE_VREMAN_3D(NM, APPLY_TO_ESTIMATED_VARIABLES, 1, .TRUE.)
      GPU_KRES_DONE      = GPU_DEARDORFF_DONE
   ELSEIF (TURB_MODEL==VREMAN .AND. (.NOT.CC_IBM .OR. APPLE_USE_METAL_CC_IBM())) THEN
      GPU_DEARDORFF_DONE = APPLE_VELO_WALE_VREMAN_3D(NM, APPLY_TO_ESTIMATED_VARIABLES, 2, .TRUE.)
      GPU_KRES_DONE      = GPU_DEARDORFF_DONE
   ENDIF
ENDIF

IF (.NOT. GPU_DEARDORFF_DONE) THEN

FUSE_DEARDORFF_MU = (VELO_USE_ZSLAB_FUSION() .AND. TURB_MODEL==DEARDORFF .AND. SIM_MODE/=SVLES_MODE)

! Compute viscosity for DNS using primitive species

IF (SIM_MODE==SVLES_MODE) THEN

   MU_DNS = MU_AIR_0

ELSE

   USE_ZZ_HEAP = (N_TRACKED_SPECIES > N_SPEC_STK)

   IF (.NOT.FUSE_DEARDORFF_MU) THEN
      !$OMP PARALLEL PRIVATE(I,J,K,ZZ_STK,ZZ_GET) IF(IBAR*JBAR*KBAR>=16384)
      IF (USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))
      IF (.NOT.USE_ZZ_HEAP) THEN
         !$OMP DO SCHEDULE(STATIC)
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
                  ZZ_STK(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
                  CALL GET_VISCOSITY(ZZ_STK(1:N_TRACKED_SPECIES),MU_DNS(I,J,K),TMP(I,J,K))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO
      ELSE
         !$OMP DO SCHEDULE(STATIC)
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
                  ZZ_GET(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
                  CALL GET_VISCOSITY(ZZ_GET,MU_DNS(I,J,K),TMP(I,J,K))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO
         DEALLOCATE(ZZ_GET)
      ENDIF
      !$OMP END PARALLEL
   ENDIF

   ! Viscosity of the gas of the neighboring mesh in the ghost cells at mesh interfaces

   IF (USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))
   DO IW=1,N_EXTERNAL_WALL_CELLS
      WC => WALL(IW)
      IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      IF (.NOT.USE_ZZ_HEAP) THEN
         ZZ_STK(1:N_TRACKED_SPECIES) = ZZP(BC%II,BC%JJ,BC%KK,1:N_TRACKED_SPECIES)
         CALL GET_VISCOSITY(ZZ_STK(1:N_TRACKED_SPECIES),MU_DNS(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
      ELSE
         ZZ_GET(1:N_TRACKED_SPECIES) = ZZP(BC%II,BC%JJ,BC%KK,1:N_TRACKED_SPECIES)
         CALL GET_VISCOSITY(ZZ_GET,MU_DNS(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
      ENDIF
   ENDDO
   IF (USE_ZZ_HEAP) DEALLOCATE(ZZ_GET)

ENDIF

IF (TURB_MODEL==CONSMAG .OR. TURB_MODEL==DYNSMAG .OR. TEST_NEW_KSGS_MODEL .OR. &
    ANY(SURFACE(:)%NEAR_WALL_TURB_MODEL==CONSMAG)) CALL COMPUTE_STRAIN_RATE

SELECT_TURB: SELECT CASE (TURB_MODEL)

   CASE (NO_TURB_MODEL)

      MU = MU_DNS

   CASE (CONSMAG,DYNSMAG) SELECT_TURB ! Smagorinsky (1963) eddy viscosity

      IF (PREDICTOR .AND. TURB_MODEL==DYNSMAG) CALL VARDEN_DYNSMAG(NM) ! dynamic procedure, Moin et al. (1991)

      !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               MU(I,J,K) = MU_DNS(I,J,K) + RHOP(I,J,K)*CSD2(I,J,K)*STRAIN_RATE(I,J,K)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO

   CASE (DEARDORFF) SELECT_TURB ! Deardorff (1980) eddy viscosity model (current default)

      ! Velocities relative to the p-cell center

      UP => M%WORK1
      VP => M%WORK2
      WP => M%WORK3
      IF (IBAR==1 .AND. JBAR==1 .AND. KBAR==1) THEN
         UP = 0._EB
         VP = 0._EB
         WP = 0._EB
      ENDIF

      !$OMP PARALLEL IF(IBAR*JBAR*KBAR>=16384)

      !$OMP DO SCHEDULE(STATIC) PRIVATE(I,J,K)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               UP(I,J,K) = 0.5_EB*(UU(I,J,K) + UU(I-1,J,K))
               VP(I,J,K) = 0.5_EB*(VV(I,J,K) + VV(I,J-1,K))
               WP(I,J,K) = 0.5_EB*(WW(I,J,K) + WW(I,J,K-1))
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO

      ! fill mesh boundary ghost cells

      !$OMP DO SCHEDULE(STATIC) PRIVATE(IW,WC,BC)
      DO IW=1,N_EXTERNAL_WALL_CELLS
         WC=>WALL(IW)
         BC=>BOUNDARY_COORD(WC%BC_INDEX)
         SELECT CASE(WC%BOUNDARY_TYPE)
            CASE(INTERPOLATED_BOUNDARY)
               UP(BC%II,BC%JJ,BC%KK) = U_GHOST(IW)
               VP(BC%II,BC%JJ,BC%KK) = V_GHOST(IW)
               WP(BC%II,BC%JJ,BC%KK) = W_GHOST(IW)
            CASE(OPEN_BOUNDARY,MIRROR_BOUNDARY)
               UP(BC%II,BC%JJ,BC%KK) = UP(BC%IIG,BC%JJG,BC%KKG)
               VP(BC%II,BC%JJ,BC%KK) = VP(BC%IIG,BC%JJG,BC%KKG)
               WP(BC%II,BC%JJ,BC%KK) = WP(BC%IIG,BC%JJG,BC%KKG)
            CASE DEFAULT
               UP(BC%II,BC%JJ,BC%KK) = 0._EB
               VP(BC%II,BC%JJ,BC%KK) = 0._EB
               WP(BC%II,BC%JJ,BC%KK) = 0._EB
         END SELECT
      ENDDO
      !$OMP END DO

      !$OMP END PARALLEL

      ! fill edge and corner ghost cells

      CALL FILL_EDGES(UP)
      CALL FILL_EDGES(VP)
      CALL FILL_EDGES(WP)

      IF (VELO_USE_ZSLAB_FUSION()) THEN
         CALL DEARDORFF_FUSED_DRIVER(M,UP,VP,WP,UU,VV,WW,RHOP,ZZP,FUSE_DEARDORFF_MU)
      ELSE
         UP_HAT => M%WORK4
         VP_HAT => M%WORK5
         WP_HAT => M%WORK6

         CALL TEST_FILTER(UP_HAT,UP,EXTRAPOLATE_GHOSTS=.FALSE.)
         CALL TEST_FILTER(VP_HAT,VP,EXTRAPOLATE_GHOSTS=.FALSE.)
         CALL TEST_FILTER(WP_HAT,WP,EXTRAPOLATE_GHOSTS=.FALSE.)

         !$OMP PARALLEL DO PRIVATE(I,J,K,DELTA,KSGS,NU_EDDY) SCHEDULE(STATIC) IF(IBAR*JBAR*KBAR>=16384)
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  DELTA = LES_FILTER_WIDTH(I,J,K)
                  KSGS = 0.5_EB*( (UP(I,J,K)-UP_HAT(I,J,K))**2 + (VP(I,J,K)-VP_HAT(I,J,K))**2 + (WP(I,J,K)-WP_HAT(I,J,K))**2 )
                  NU_EDDY = C_DEARDORFF*DELTA*SQRT(KSGS)
                  MU(I,J,K) = MU_DNS(I,J,K) + RHOP(I,J,K)*NU_EDDY
                  KRES(I,J,K) = 0.25_EB*(UU(I-1,J,K)**2+UU(I,J,K)**2 + VV(I,J-1,K)**2+VV(I,J,K)**2 + WW(I,J,K-1)**2+WW(I,J,K)**2)
               ENDDO
            ENDDO
         ENDDO
         !$OMP END PARALLEL DO
      ENDIF
      GPU_KRES_DONE = .TRUE.

   CASE (VREMAN) SELECT_TURB ! Vreman (2004) eddy viscosity model (experimental)

      ! A. W. Vreman. An eddy-viscosity subgrid-scale model for turbulent shear flow: Algebraic theory and applications.
      ! Phys. Fluids, 16(10):3670-3681, 2004.

      !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,II,JJ,DUDX,DVDY,DWDZ,DUDY,DUDZ,DVDX,DVDZ,DWDX,DWDY, &
      !$OMP& A_IJ,AA,B_IJ,BB,NU_EDDY) IF(IBAR*JBAR*KBAR>=16384)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               DUDX = RDX(I)*(UU(I,J,K)-UU(I-1,J,K))
               DVDY = RDY(J)*(VV(I,J,K)-VV(I,J-1,K))
               DWDZ = RDZ(K)*(WW(I,J,K)-WW(I,J,K-1))
               DUDY = 0.25_EB*RDY(J)*(UU(I,J+1,K)-UU(I,J-1,K)+UU(I-1,J+1,K)-UU(I-1,J-1,K))
               DUDZ = 0.25_EB*RDZ(K)*(UU(I,J,K+1)-UU(I,J,K-1)+UU(I-1,J,K+1)-UU(I-1,J,K-1))
               DVDX = 0.25_EB*RDX(I)*(VV(I+1,J,K)-VV(I-1,J,K)+VV(I+1,J-1,K)-VV(I-1,J-1,K))
               DVDZ = 0.25_EB*RDZ(K)*(VV(I,J,K+1)-VV(I,J,K-1)+VV(I,J-1,K+1)-VV(I,J-1,K-1))
               DWDX = 0.25_EB*RDX(I)*(WW(I+1,J,K)-WW(I-1,J,K)+WW(I+1,J,K-1)-WW(I-1,J,K-1))
               DWDY = 0.25_EB*RDY(J)*(WW(I,J+1,K)-WW(I,J-1,K)+WW(I,J+1,K-1)-WW(I,J-1,K-1))

               ! Vreman, Eq. (6)
               A_IJ(1,1)=DUDX; A_IJ(2,1)=DUDY; A_IJ(3,1)=DUDZ
               A_IJ(1,2)=DVDX; A_IJ(2,2)=DVDY; A_IJ(3,2)=DVDZ
               A_IJ(1,3)=DWDX; A_IJ(2,3)=DWDY; A_IJ(3,3)=DWDZ

               AA=0._EB
               DO JJ=1,3
                  DO II=1,3
                     AA = AA + A_IJ(II,JJ)*A_IJ(II,JJ)
                  ENDDO
               ENDDO

               ! Vreman, Eq. (7)
               B_IJ(1,1)=(DX(I)*A_IJ(1,1))**2 + (DY(J)*A_IJ(2,1))**2 + (DZ(K)*A_IJ(3,1))**2
               B_IJ(2,2)=(DX(I)*A_IJ(1,2))**2 + (DY(J)*A_IJ(2,2))**2 + (DZ(K)*A_IJ(3,2))**2
               B_IJ(3,3)=(DX(I)*A_IJ(1,3))**2 + (DY(J)*A_IJ(2,3))**2 + (DZ(K)*A_IJ(3,3))**2

               B_IJ(1,2)=DX(I)**2*A_IJ(1,1)*A_IJ(1,2) + DY(J)**2*A_IJ(2,1)*A_IJ(2,2) + DZ(K)**2*A_IJ(3,1)*A_IJ(3,2)
               B_IJ(1,3)=DX(I)**2*A_IJ(1,1)*A_IJ(1,3) + DY(J)**2*A_IJ(2,1)*A_IJ(2,3) + DZ(K)**2*A_IJ(3,1)*A_IJ(3,3)
               B_IJ(2,3)=DX(I)**2*A_IJ(1,2)*A_IJ(1,3) + DY(J)**2*A_IJ(2,2)*A_IJ(2,3) + DZ(K)**2*A_IJ(3,2)*A_IJ(3,3)

               BB = B_IJ(1,1)*B_IJ(2,2) - B_IJ(1,2)**2 &
                  + B_IJ(1,1)*B_IJ(3,3) - B_IJ(1,3)**2 &
                  + B_IJ(2,2)*B_IJ(3,3) - B_IJ(2,3)**2    ! Vreman, Eq. (8)

               IF (ABS(AA)>TWENTY_EPSILON_EB .AND. BB>TWENTY_EPSILON_EB) THEN
                  NU_EDDY = C_VREMAN*SQRT(BB/AA)  ! Vreman, Eq. (5)
               ELSE
                  NU_EDDY=0._EB
               ENDIF

               MU(I,J,K) = MU_DNS(I,J,K) + RHOP(I,J,K)*NU_EDDY

            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO

   CASE (WALE) SELECT_TURB

      !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,DELTA,DUDX,DVDY,DWDZ,DUDY,DUDZ,DVDX,DVDZ,DWDX,DWDY, &
      !$OMP& A_IJ,NU_EDDY) IF(IBAR*JBAR*KBAR>=16384)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               DELTA = LES_FILTER_WIDTH(I,J,K)
               ! compute velocity gradient tensor
               DUDX = RDX(I)*(UU(I,J,K)-UU(I-1,J,K))
               DVDY = RDY(J)*(VV(I,J,K)-VV(I,J-1,K))
               DWDZ = RDZ(K)*(WW(I,J,K)-WW(I,J,K-1))
               DUDY = 0.25_EB*RDY(J)*(UU(I,J+1,K)-UU(I,J-1,K)+UU(I-1,J+1,K)-UU(I-1,J-1,K))
               DUDZ = 0.25_EB*RDZ(K)*(UU(I,J,K+1)-UU(I,J,K-1)+UU(I-1,J,K+1)-UU(I-1,J,K-1))
               DVDX = 0.25_EB*RDX(I)*(VV(I+1,J,K)-VV(I-1,J,K)+VV(I+1,J-1,K)-VV(I-1,J-1,K))
               DVDZ = 0.25_EB*RDZ(K)*(VV(I,J,K+1)-VV(I,J,K-1)+VV(I,J-1,K+1)-VV(I,J-1,K-1))
               DWDX = 0.25_EB*RDX(I)*(WW(I+1,J,K)-WW(I-1,J,K)+WW(I+1,J,K-1)-WW(I-1,J,K-1))
               DWDY = 0.25_EB*RDY(J)*(WW(I,J+1,K)-WW(I,J-1,K)+WW(I,J+1,K-1)-WW(I,J-1,K-1))
               A_IJ(1,1)=DUDX; A_IJ(1,2)=DUDY; A_IJ(1,3)=DUDZ
               A_IJ(2,1)=DVDX; A_IJ(2,2)=DVDY; A_IJ(2,3)=DVDZ
               A_IJ(3,1)=DWDX; A_IJ(3,2)=DWDY; A_IJ(3,3)=DWDZ

               CALL WALE_VISCOSITY(NU_EDDY,A_IJ,DELTA)

               MU(I,J,K) = MU_DNS(I,J,K) + RHOP(I,J,K)*NU_EDDY
            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO

END SELECT SELECT_TURB

ELSE ! GPU_DEARDORFF_DONE

! Populate MU_DNS in interpolated-boundary ghost cells for mesh-interface consistency (aff3649fad)

IF (SIM_MODE/=SVLES_MODE) THEN
   USE_ZZ_HEAP = (N_TRACKED_SPECIES > N_SPEC_STK)
   IF (USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))
   DO IW=1,N_EXTERNAL_WALL_CELLS
      WC => WALL(IW)
      IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      IF (.NOT.USE_ZZ_HEAP) THEN
         ZZ_STK(1:N_TRACKED_SPECIES) = ZZP(BC%II,BC%JJ,BC%KK,1:N_TRACKED_SPECIES)
         CALL GET_VISCOSITY(ZZ_STK(1:N_TRACKED_SPECIES),MU_DNS(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
      ELSE
         ZZ_GET(1:N_TRACKED_SPECIES) = ZZP(BC%II,BC%JJ,BC%KK,1:N_TRACKED_SPECIES)
         CALL GET_VISCOSITY(ZZ_GET,MU_DNS(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
      ENDIF
   ENDDO
   IF (USE_ZZ_HEAP) DEALLOCATE(ZZ_GET)
ENDIF

ENDIF ! .NOT. GPU_DEARDORFF_DONE

! Compute resolved kinetic energy per unit mass (average squared face velocities per rotational advection stencil)

IF (.NOT. GPU_KRES_DONE) THEN
   GPU_KRES_DONE = APPLE_VELO_KRES_3D(NM, APPLY_TO_ESTIMATED_VARIABLES)
ENDIF
IF (.NOT. GPU_KRES_DONE) THEN
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,U2,V2,W2) IF(IBAR*JBAR*KBAR>=16384)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            U2 = 0.5_EB*(UU(I-1,J,K)**2+UU(I,J,K)**2)
            V2 = 0.5_EB*(VV(I,J-1,K)**2+VV(I,J,K)**2)
            W2 = 0.5_EB*(WW(I,J,K-1)**2+WW(I,J,K)**2)
            KRES(I,J,K) = 0.5_EB*(U2+V2+W2)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

IF (CC_IBM) THEN
   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   CALL CC_COMPUTE_KRES(APPLY_TO_ESTIMATED_VARIABLES,NM)
   T_NOW = CURRENT_TIME()
ENDIF

! Compute viscosity in near-wall gas cells (IIG,JJG,KKG). Corner cells use the average of surrounding solid cells.

CELL_COUNTER => IWORK1 ; CELL_COUNTER = 0

WALL_LOOP_1: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS

   WC=>WALL(IW)
   IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE WALL_LOOP_1
   BC=>BOUNDARY_COORD(WC%BC_INDEX)
   IIG = BC%IIG
   JJG = BC%JJG
   KKG = BC%KKG

   IF (SIM_MODE/=DNS_MODE) THEN
      DELTA = LES_FILTER_WIDTH(IIG,JJG,KKG)
      SF=>SURFACE(WC%SURF_INDEX)
      SELECT CASE(SF%NEAR_WALL_TURB_MODEL)
         CASE DEFAULT
            NU_EDDY = 0._EB
         CASE(CONSTANT_EDDY_VISCOSITY)
            NU_EDDY = SF%NEAR_WALL_EDDY_VISCOSITY
         CASE(CONSMAG) ! Constant Smagorinsky with Van Driest damping
            B2=>BOUNDARY_PROP2(WC%B2_INDEX)
            VDF = 1._EB-EXP(-B2%Y_PLUS*RAPLUS)
            NU_EDDY = (VDF*C_SMAGORINSKY*DELTA)**2*STRAIN_RATE(IIG,JJG,KKG)
         CASE(WALE)
            ! compute velocity gradient tensor
            DUDX = RDX(IIG)*(UU(IIG,JJG,KKG)-UU(IIG-1,JJG,KKG))
            DVDY = RDY(JJG)*(VV(IIG,JJG,KKG)-VV(IIG,JJG-1,KKG))
            DWDZ = RDZ(KKG)*(WW(IIG,JJG,KKG)-WW(IIG,JJG,KKG-1))
            DUDY = 0.25_EB*RDY(JJG)*(UU(IIG,JJG+1,KKG)-UU(IIG,JJG-1,KKG)+UU(IIG-1,JJG+1,KKG)-UU(IIG-1,JJG-1,KKG))
            DUDZ = 0.25_EB*RDZ(KKG)*(UU(IIG,JJG,KKG+1)-UU(IIG,JJG,KKG-1)+UU(IIG-1,JJG,KKG+1)-UU(IIG-1,JJG,KKG-1))
            DVDX = 0.25_EB*RDX(IIG)*(VV(IIG+1,JJG,KKG)-VV(IIG-1,JJG,KKG)+VV(IIG+1,JJG-1,KKG)-VV(IIG-1,JJG-1,KKG))
            DVDZ = 0.25_EB*RDZ(KKG)*(VV(IIG,JJG,KKG+1)-VV(IIG,JJG,KKG-1)+VV(IIG,JJG-1,KKG+1)-VV(IIG,JJG-1,KKG-1))
            DWDX = 0.25_EB*RDX(IIG)*(WW(IIG+1,JJG,KKG)-WW(IIG-1,JJG,KKG)+WW(IIG+1,JJG,KKG-1)-WW(IIG-1,JJG,KKG-1))
            DWDY = 0.25_EB*RDY(JJG)*(WW(IIG,JJG+1,KKG)-WW(IIG,JJG-1,KKG)+WW(IIG,JJG+1,KKG-1)-WW(IIG,JJG-1,KKG-1))
            A_IJ(1,1)=DUDX; A_IJ(1,2)=DUDY; A_IJ(1,3)=DUDZ
            A_IJ(2,1)=DVDX; A_IJ(2,2)=DVDY; A_IJ(2,3)=DVDZ
            A_IJ(3,1)=DWDX; A_IJ(3,2)=DWDY; A_IJ(3,3)=DWDZ
            CALL WALE_VISCOSITY(NU_EDDY,A_IJ,DELTA)
      END SELECT
      IF (CEILING_JET_TURB_MODEL .AND. BC%IOR==-3) THEN
         ! Prevent near-ceiling WALE zero-shear collapse at horizontal ceiling faces (IOR=-3)
         ! in the hot buoyant ceiling jet by enforcing constant-stress log-law eddy viscosity
         DT_HOT_CJ = MAX(0._EB, TMP(IIG,JJG,KKG) - TMP_0(KKG))
         W_HOT_CJ  = DT_HOT_CJ / (DT_HOT_CJ + 25._EB)
         IF (W_HOT_CJ > 1.E-3_EB) THEN
            U_TANG_CJ = SQRT( (0.5_EB*(UU(IIG-1,JJG,KKG)+UU(IIG,JJG,KKG)))**2 + &
                              (0.5_EB*(VV(IIG,JJG-1,KKG)+VV(IIG,JJG,KKG)))**2 )
            ROUGH_CJ  = MIN(0.25_EB*DZ(KKG), MAX(SF%ROUGHNESS, W_HOT_CJ*CEILING_JET_ROUGHNESS))
            CALL WALL_MODEL(SLIP_CJ,U_TAU_CJ,Y_PLUS_CJ,MU_DNS(IIG,JJG,KKG)/MAX(TWENTY_EPSILON_EB,RHOP(IIG,JJG,KKG)),&
                            ROUGH_CJ,0.5_EB*DZ(KKG),U_TANG_CJ)
            NU_EDDY = MAX(NU_EDDY, W_HOT_CJ*VON_KARMAN_CONSTANT*MIN(0.5_EB*DZ(KKG),0.10_EB)*U_TAU_CJ)
         ENDIF
      ENDIF
      IF (CELL_COUNTER(IIG,JJG,KKG)==0) MU(IIG,JJG,KKG) = 0._EB
      CELL_COUNTER(IIG,JJG,KKG) = CELL_COUNTER(IIG,JJG,KKG) + 1
      WGT = 1._EB/REAL(CELL_COUNTER(IIG,JJG,KKG),EB)
      MU(IIG,JJG,KKG) = (1._EB-WGT)*MU(IIG,JJG,KKG) + WGT*(MU_DNS(IIG,JJG,KKG) + RHOP(IIG,JJG,KKG)*NU_EDDY)
   ELSE
      MU(IIG,JJG,KKG) = MU_DNS(IIG,JJG,KKG)
   ENDIF

ENDDO WALL_LOOP_1

! P6: Apply grid-convergent Richardson-number buoyancy-stratification ceiling-jet eddy viscosity

IF (CEILING_JET_TURB_MODEL .AND. SIM_MODE/=DNS_MODE) THEN
   !$OMP PARALLEL DO SCHEDULE(STATIC) &
   !$OMP& PRIVATE(I,J,K,KM_CJ,KP_CJ,DZ_CJ,DRHODZ_CJ,N2_CJ,WC_CJ,DWDZ_CJ,UP_M,UP_P,VP_M,VP_P,S_V_CJ,NU_CJ)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            KM_CJ = K
            IF (K>1) THEN
               IF (.NOT.CELL(CELL_INDEX(I,J,K-1))%SOLID) KM_CJ = K - 1
            ENDIF
            KP_CJ = K
            IF (K<KBAR) THEN
               IF (.NOT.CELL(CELL_INDEX(I,J,K+1))%SOLID) KP_CJ = K + 1
            ENDIF
            IF (KP_CJ <= KM_CJ) CYCLE
            DZ_CJ = ZC(KP_CJ) - ZC(KM_CJ)
            IF (DZ_CJ <= TWENTY_EPSILON_EB) CYCLE
            DRHODZ_CJ = (RHOP(I,J,KP_CJ) - RHOP(I,J,KM_CJ)) / DZ_CJ
            N2_CJ = MAX(0._EB, (-GVEC(3)) * (-DRHODZ_CJ) / MAX(TWENTY_EPSILON_EB, RHOP(I,J,K)))
            IF (N2_CJ <= TWENTY_EPSILON_EB) CYCLE
            WC_CJ   = 0.5_EB*(WW(I,J,K-1) + WW(I,J,K))
            DWDZ_CJ = RDZ(K)*(WW(I,J,K) - WW(I,J,K-1))
            UP_M    = 0.5_EB*(UU(I-1,J,KM_CJ) + UU(I,J,KM_CJ))
            UP_P    = 0.5_EB*(UU(I-1,J,KP_CJ) + UU(I,J,KP_CJ))
            VP_M    = 0.5_EB*(VV(I,J-1,KM_CJ) + VV(I,J,KM_CJ))
            VP_P    = 0.5_EB*(VV(I,J-1,KP_CJ) + VV(I,J,KP_CJ))
            S_V_CJ  = SQRT(((UP_P - UP_M)/DZ_CJ)**2 + ((VP_P - VP_M)/DZ_CJ)**2)
            CALL CEILING_JET_EDDY_VISCOSITY(NU_CJ,WC_CJ,DWDZ_CJ,S_V_CJ,N2_CJ,LES_FILTER_WIDTH(I,J,K),CEILING_JET_RI_CRIT)
            MU(I,J,K) = MAX(MU(I,J,K), MU_DNS(I,J,K) + RHOP(I,J,K)*NU_CJ)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

! Mirror gas phase viscosity into ghost cells (II,JJ,KK) at solid or external boundaries.

WALL_LOOP_2: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC=>WALL(IW)
   BC=>BOUNDARY_COORD(WC%BC_INDEX)
   IC = CELL_INDEX(BC%II,BC%JJ,BC%KK)
   IF (CELL(IC)%SOLID .OR. CELL(IC)%EXTERIOR) THEN
      KRES(BC%II,BC%JJ,BC%KK) = KRES(BC%IIG,BC%JJG,BC%KKG)
      MU(BC%II,BC%JJ,BC%KK) = MU(BC%IIG,BC%JJG,BC%KKG)
   ENDIF
ENDDO WALL_LOOP_2

IF (CC_IBM) THEN
   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   CALL CC_COMPUTE_VISCOSITY(0._EB,NM)
   T_NOW = CURRENT_TIME()
   CALL CUTFACE_VELOCITIES(NM,UU,VV,WW,CUTFACES=.FALSE.)
   T_USED(14) = T_USED(14) + CURRENT_TIME() - T_NOW
   T_NOW = CURRENT_TIME()
ENDIF

! Copy MU and KRES into edge cells of domain

MU(   0,0:JBP1,   0) = MU(   1,0:JBP1,1)
MU(IBP1,0:JBP1,   0) = MU(IBAR,0:JBP1,1)
MU(IBP1,0:JBP1,KBP1) = MU(IBAR,0:JBP1,KBAR)
MU(   0,0:JBP1,KBP1) = MU(   1,0:JBP1,KBAR)
MU(0:IBP1,   0,   0) = MU(0:IBP1,   1,1)
MU(0:IBP1,JBP1,0)    = MU(0:IBP1,JBAR,1)
MU(0:IBP1,JBP1,KBP1) = MU(0:IBP1,JBAR,KBAR)
MU(0:IBP1,0,KBP1)    = MU(0:IBP1,   1,KBAR)
MU(0,   0,0:KBP1)    = MU(   1,   1,0:KBP1)
MU(IBP1,0,0:KBP1)    = MU(IBAR,   1,0:KBP1)
MU(IBP1,JBP1,0:KBP1) = MU(IBAR,JBAR,0:KBP1)
MU(0,JBP1,0:KBP1)    = MU(   1,JBAR,0:KBP1)

KRES(   0,0:JBP1,   0) = KRES(   1,0:JBP1,1)
KRES(IBP1,0:JBP1,   0) = KRES(IBAR,0:JBP1,1)
KRES(IBP1,0:JBP1,KBP1) = KRES(IBAR,0:JBP1,KBAR)
KRES(   0,0:JBP1,KBP1) = KRES(   1,0:JBP1,KBAR)
KRES(0:IBP1,   0,   0) = KRES(0:IBP1,   1,1)
KRES(0:IBP1,JBP1,0)    = KRES(0:IBP1,JBAR,1)
KRES(0:IBP1,JBP1,KBP1) = KRES(0:IBP1,JBAR,KBAR)
KRES(0:IBP1,0,KBP1)    = KRES(0:IBP1,   1,KBAR)
KRES(0,   0,0:KBP1)    = KRES(   1,   1,0:KBP1)
KRES(IBP1,0,0:KBP1)    = KRES(IBAR,   1,0:KBP1)
KRES(IBP1,JBP1,0:KBP1) = KRES(IBAR,JBAR,0:KBP1)
KRES(0,JBP1,0:KBP1)    = KRES(   1,JBAR,0:KBP1)

T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW

CONTAINS

SUBROUTINE COMPUTE_STRAIN_RATE

REAL(EB) :: S11,S22,S33,S12,S13,S23,ONTHDIV

!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,DUDX,DVDY,DWDZ,DUDY,DUDZ,DVDX,DVDZ,DWDX,DWDY, &
!$OMP& ONTHDIV,S11,S22,S33,S12,S13,S23) IF(IBAR*JBAR*KBAR>=16384)
DO K=1,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         DUDX = RDX(I)*(UU(I,J,K)-UU(I-1,J,K))
         DVDY = RDY(J)*(VV(I,J,K)-VV(I,J-1,K))
         DWDZ = RDZ(K)*(WW(I,J,K)-WW(I,J,K-1))
         DUDY = 0.25_EB*RDY(J)*(UU(I,J+1,K)-UU(I,J-1,K)+UU(I-1,J+1,K)-UU(I-1,J-1,K))
         DUDZ = 0.25_EB*RDZ(K)*(UU(I,J,K+1)-UU(I,J,K-1)+UU(I-1,J,K+1)-UU(I-1,J,K-1))
         DVDX = 0.25_EB*RDX(I)*(VV(I+1,J,K)-VV(I-1,J,K)+VV(I+1,J-1,K)-VV(I-1,J-1,K))
         DVDZ = 0.25_EB*RDZ(K)*(VV(I,J,K+1)-VV(I,J,K-1)+VV(I,J-1,K+1)-VV(I,J-1,K-1))
         DWDX = 0.25_EB*RDX(I)*(WW(I+1,J,K)-WW(I-1,J,K)+WW(I+1,J,K-1)-WW(I-1,J,K-1))
         DWDY = 0.25_EB*RDY(J)*(WW(I,J+1,K)-WW(I,J-1,K)+WW(I,J+1,K-1)-WW(I,J-1,K-1))
         ONTHDIV = ONTH*(DUDX+DVDY+DWDZ)
         S11 = DUDX - ONTHDIV
         S22 = DVDY - ONTHDIV
         S33 = DWDZ - ONTHDIV
         S12 = 0.5_EB*(DUDY+DVDX)
         S13 = 0.5_EB*(DUDZ+DWDX)
         S23 = 0.5_EB*(DVDZ+DWDY)
         STRAIN_RATE(I,J,K) = SQRT(2._EB*(S11**2 + S22**2 + S33**2 + 2._EB*(S12**2 + S13**2 + S23**2)))
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

END SUBROUTINE COMPUTE_STRAIN_RATE

END SUBROUTINE COMPUTE_VISCOSITY


!> \brief Compute boundary values of the viscosity, MU.
!> \param NM Mesh number.
!> \param APPLY_TO_ESTIMATED_VARIABLES Flag indicating \f$\mu(T,\mathbf{u})\f$ or \f$\mu(T^*,\mathbf{u}^*)\f$
!> \callergraph
!> \callgraph

SUBROUTINE VISCOSITY_BC(NM,APPLY_TO_ESTIMATED_VARIABLES)

! Specify ghost cell values of the viscosity array MU

INTEGER, INTENT(IN) :: NM
LOGICAL, INTENT(IN) :: APPLY_TO_ESTIMATED_VARIABLES
REAL(EB) :: MU_OTHER,DP_OTHER,KRES_OTHER,T_NOW
INTEGER :: II,JJ,KK,IW,IIO,JJO,KKO,NOM,N_INT_CELLS
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

T_NOW = CURRENT_TIME()

CALL POINT_TO_MESH(NM)

! Mirror viscosity into solids and exterior boundary cells

WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS
   WC =>WALL(IW)
   EWC=>EXTERNAL_WALL(IW)
   IF (EWC%NOM==0) CYCLE WALL_LOOP
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   II  = BC%II
   JJ  = BC%JJ
   KK  = BC%KK
   NOM = EWC%NOM
   MU_OTHER   = 0._EB
   DP_OTHER   = 0._EB
   KRES_OTHER = 0._EB
   DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
      DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
         DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
            MU_OTHER = MU_OTHER + OMESH(NOM)%MU(IIO,JJO,KKO)
            KRES_OTHER = KRES_OTHER + OMESH(NOM)%KRES(IIO,JJO,KKO)
            IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
               DP_OTHER = DP_OTHER + OMESH(NOM)%DS(IIO,JJO,KKO)
            ELSE
               DP_OTHER = DP_OTHER + OMESH(NOM)%D(IIO,JJO,KKO)
            ENDIF
         ENDDO
      ENDDO
   ENDDO
   N_INT_CELLS = (EWC%IIO_MAX-EWC%IIO_MIN+1) * (EWC%JJO_MAX-EWC%JJO_MIN+1) * (EWC%KKO_MAX-EWC%KKO_MIN+1)
   MU_OTHER = MU_OTHER/REAL(N_INT_CELLS,EB)
   KRES_OTHER = KRES_OTHER/REAL(N_INT_CELLS,EB)
   DP_OTHER = DP_OTHER/REAL(N_INT_CELLS,EB)
   MU(II,JJ,KK) = MU_OTHER
   KRES(II,JJ,KK) = KRES_OTHER
   IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
      DS(II,JJ,KK) = DP_OTHER
   ELSE
      D(II,JJ,KK) = DP_OTHER
   ENDIF
ENDDO WALL_LOOP

T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW

END SUBROUTINE VISCOSITY_BC


!> \brief Compute convective and diffusive terms of the momentum equations
!> \param T Current time (s)
!> \param DT Current time step (s)
!> \param NM Mesh number
!> \param APPLY_TO_ESTIMATED_VARIABLES Flag indicating whether to use estimated values of variables

SUBROUTINE VELOCITY_FLUX(T,DT,NM,APPLY_TO_ESTIMATED_VARIABLES,COMPUTE_REGION)

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP,GRAVITY_VECTOR
USE PHYSICAL_FUNCTIONS, ONLY: COMPUTE_WIND_COMPONENTS
USE CC_SCALARS, ONLY : CC_VELOCITY_FLUX,ROTATED_CUBE_VELOCITY_FLUX,CUTFACE_VELOCITIES,&
                       CC_VELOCITY_BC
USE APPLE_GPU, ONLY : APPLE_VELO_FLUX_3D, APPLE_USE_METAL_CC_IBM
USE OMP_TARGET_GPU, ONLY : OMP_GPU_IS_ACTIVE, OMP_GPU_VELOCITY_FLUX
INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
LOGICAL, INTENT(IN) :: APPLY_TO_ESTIMATED_VARIABLES
INTEGER, INTENT(IN), OPTIONAL :: COMPUTE_REGION
LOGICAL :: GPU_VFLUX_DONE,OMP_VFLUX_DONE
INTEGER, PARAMETER :: N_STK = 512
REAL(EB) :: MUX,MUY,MUZ,UP,UM,VP,VM,WP,WM,VTRM,OMXP,OMXM,OMYP,OMYM,OMZP,OMZM,TXYP,TXYM,TXZP,TXZM,TYZP,TYZM, &
            DTXYDY,DTXZDZ,DTYZDZ,DTXYDX,DTXZDX,DTYZDY, &
            DUDX,DVDY,DWDZ,DUDY,DUDZ,DVDX,DVDZ,DWDX,DWDY, &
            VOMZ,WOMY,UOMY,VOMX,UOMZ,WOMX,D_VOMZ,D_WOMY,D_UOMY,D_VOMX,D_UOMZ,D_WOMX,D_VTRM, &
            RRHO,GX(0:IBAR_MAX),GY(0:IBAR_MAX),GZ(0:IBAR_MAX),TZZP,TZZM,DTXXDX,DTYYDY,DTZZDZ,T_NOW,G_VEC(3)
REAL(EB) :: TXX_STK(0:N_STK),TYY_M_STK(1:N_STK),TYY_P_STK(1:N_STK)
REAL(EB), ALLOCATABLE :: TXX_HEAP(:),TYY_M_HEAP(:),TYY_P_HEAP(:)
REAL(EB) :: D_OMXP,D_OMXM,D_OMYP,D_OMYM,D_OMZP,D_OMZM,D_TXYP,D_TXYM,D_TXZP,D_TXZM,D_TYZP,D_TYZM
LOGICAL :: USE_HEAP,HAS_X,HAS_Y,HAS_Z,STATIC_GEOM,NEED_REBUILD
INTEGER :: I,J,K,IEXP,IEXM,IEYP,IEYM,IEZP,IEZM,IC,IC1,IC2,IA,N_ACT,N_EDGE_CUR,REGION
INTEGER :: E2,E3,E4,E6,E7,E8,E10,E11,E12
INTEGER :: TID,NTHREADS,MAX_THREADS,T_IDX,K_LO,K_HI,K_BASE,K_REM,NP,NC,NI1,NI2,NEED_BUF,O1,O2,O3,O4,O5,O6,O7,O8,O9
TYPE(MESH_TYPE), POINTER :: M
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: TXY,TXZ,TYZ,OMX,OMY,OMZ,UU,VV,WW,RHOP,DP

T_NOW=CURRENT_TIME()
REGION = 0
IF (PRESENT(COMPUTE_REGION)) REGION = COMPUTE_REGION

CALL POINT_TO_MESH(NM)
M => MESHES(NM)

IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
   UU => M%US
   VV => M%VS
   WW => M%WS
   DP => M%DS
   RHOP => M%RHOS
ELSE
   UU => M%U
   VV => M%V
   WW => M%W
   DP => M%D
   RHOP => M%RHO
ENDIF

TXY => M%WORK1
TXZ => M%WORK2
TYZ => M%WORK3
OMX => M%WORK4
OMY => M%WORK5
OMZ => M%WORK6

! Define velocities on gas cut-faces underlaying Cartesian faces.

IF (CC_IBM) THEN
   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   CALL CC_VELOCITY_BC(T,NM,APPLY_TO_ESTIMATED_VARIABLES,DO_IBEDGES=.FALSE.)
   T_NOW=CURRENT_TIME()
   CALL CUTFACE_VELOCITIES(NM,UU,VV,WW,CUTFACES=.TRUE.)
   T_USED(14) = T_USED(14) + CURRENT_TIME() - T_NOW
   T_NOW=CURRENT_TIME()
ENDIF

! Compute gravity components; they vary along x only with SPATIAL_GRAVITY_VARIATION

IF (SPATIAL_GRAVITY_VARIATION) THEN
   DO I=0,IBAR
      G_VEC = GRAVITY_VECTOR(T,X(I))
      GX(I) = G_VEC(IAXIS)
      GY(I) = G_VEC(JAXIS)
      GZ(I) = G_VEC(KAXIS)
   ENDDO
ELSE
   G_VEC = GRAVITY_VECTOR(T,X(0))
   GX(0:IBAR) = G_VEC(IAXIS)
   GY(0:IBAR) = G_VEC(JAXIS)
   GZ(0:IBAR) = G_VEC(KAXIS)
ENDIF

! Split boundary-shell (REGION=1) / interior-bulk (REGION=2) exact stencil path for MPI compute-comm overlap

IF (REGION == 1) THEN
   ! 1a. Vorticity & stress tensor on outer shell: [0:IBAR,0:JBAR,0:KBAR] \ [3:IBAR-3,3:JBAR-3,3:KBAR-3]
   CALL COMPUTE_VORT_STRESS_BOX(0, IBAR,   0, JBAR,   0,      2)
   CALL COMPUTE_VORT_STRESS_BOX(0, IBAR,   0, JBAR,   KBAR-2, KBAR)
   CALL COMPUTE_VORT_STRESS_BOX(0, IBAR,   0, 2,      3,      KBAR-3)
   CALL COMPUTE_VORT_STRESS_BOX(0, IBAR,   JBAR-2, JBAR, 3,   KBAR-3)
   CALL COMPUTE_VORT_STRESS_BOX(0, 2,      3, JBAR-3, 3,      KBAR-3)
   CALL COMPUTE_VORT_STRESS_BOX(IBAR-2, IBAR, 3, JBAR-3, 3,   KBAR-3)

   ! 1b. FVX on 2-cell outer shell: [0:IBAR,1:JBAR,1:KBAR] \ [3:IBAR-2,3:JBAR-2,3:KBAR-2]
   CALL COMPUTE_FVX_BOX(0, IBAR,   1, JBAR,   1,      2)
   CALL COMPUTE_FVX_BOX(0, IBAR,   1, JBAR,   KBAR-1, KBAR)
   CALL COMPUTE_FVX_BOX(0, IBAR,   1, 2,      3,      KBAR-2)
   CALL COMPUTE_FVX_BOX(0, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL COMPUTE_FVX_BOX(0, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL COMPUTE_FVX_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   ! 1c. FVY on 2-cell outer shell: [1:IBAR,0:JBAR,1:KBAR] \ [3:IBAR-2,3:JBAR-2,3:KBAR-2]
   CALL COMPUTE_FVY_BOX(1, IBAR,   0, JBAR,   1,      2)
   CALL COMPUTE_FVY_BOX(1, IBAR,   0, JBAR,   KBAR-1, KBAR)
   CALL COMPUTE_FVY_BOX(1, IBAR,   0, 2,      3,      KBAR-2)
   CALL COMPUTE_FVY_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL COMPUTE_FVY_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL COMPUTE_FVY_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   ! 1d. FVZ on 2-cell outer shell: [1:IBAR,1:JBAR,0:KBAR] \ [3:IBAR-2,3:JBAR-2,3:KBAR-2]
   CALL COMPUTE_FVZ_BOX(1, IBAR,   1, 2,      0,      KBAR)
   CALL COMPUTE_FVZ_BOX(1, IBAR,   JBAR-1, JBAR, 0,   KBAR)
   CALL COMPUTE_FVZ_BOX(1, IBAR,   3, JBAR-2, 0,      2)
   CALL COMPUTE_FVZ_BOX(1, IBAR,   3, JBAR-2, KBAR-1, KBAR)
   CALL COMPUTE_FVZ_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL COMPUTE_FVZ_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   ! 1e. Sparse EDGE overrides on boundary-shell active cells
   CALL APPLY_EDGE_OVERRIDES_REGION(1)

   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   RETURN
ELSEIF (REGION == 2) THEN
   ! 2a. Interior vorticity & stress tensor: [3:IBAR-3,3:JBAR-3,3:KBAR-3] (inlined for full SIMD vectorization)
   !$OMP PARALLEL DO PRIVATE(I,J,K,DUDY,DVDX,DUDZ,DWDX,DVDZ,DWDY,MUX,MUY,MUZ) SCHEDULE(STATIC) IF(IBAR*JBAR*KBAR>=16384)
   DO K=3,KBAR-3
      DO J=3,JBAR-3
         DO I=3,IBAR-3
            DUDY = RDYN(J)*(UU(I,J+1,K)-UU(I,J,K))
            DVDX = RDXN(I)*(VV(I+1,J,K)-VV(I,J,K))
            DUDZ = RDZN(K)*(UU(I,J,K+1)-UU(I,J,K))
            DWDX = RDXN(I)*(WW(I+1,J,K)-WW(I,J,K))
            DVDZ = RDZN(K)*(VV(I,J,K+1)-VV(I,J,K))
            DWDY = RDYN(J)*(WW(I,J+1,K)-WW(I,J,K))
            OMX(I,J,K) = DWDY - DVDZ
            OMY(I,J,K) = DUDZ - DWDX
            OMZ(I,J,K) = DVDX - DUDY
            MUX = 0.25_EB*(MU(I,J+1,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I,J+1,K+1))
            MUY = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I+1,J,K+1))
            MUZ = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J+1,K)+MU(I+1,J+1,K))
            TXY(I,J,K) = MUZ*(DVDX + DUDY)
            TXZ(I,J,K) = MUY*(DUDZ + DWDX)
            TYZ(I,J,K) = MUX*(DVDZ + DWDY)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   ! 2b. Interior FVX, FVY, FVZ bulk + interior EDGE overrides in one fused OpenMP region
   USE_HEAP = (IBP1 > N_STK)
   !$OMP PARALLEL PRIVATE(I,J,K,WP,WM,VP,VM,UP,UM,OMXP,OMXM,OMYP,OMYM,OMZP,OMZM,TXZP,TXZM,TXYP,TXYM,TYZP,TYZM, &
   !$OMP& IC,IEXP,IEXM,IEYP,IEYM,IEZP,IEZM,RRHO,DUDX,DVDY,DWDZ,VTRM, &
   !$OMP& WOMY,VOMZ,WOMX,UOMZ,UOMY,VOMX,DTXXDX,DTXYDY,DTXZDZ,DTXYDX,DTYYDY,DTYZDZ,DTXZDX,DTYZDY,DTZZDZ, &
   !$OMP& D_WOMY,D_VOMZ,D_UOMZ,D_WOMX,D_VOMX,D_UOMY,D_VTRM,HAS_X,HAS_Y,HAS_Z, &
   !$OMP& TXX_STK,TYY_M_STK,TYY_P_STK,TXX_HEAP,TYY_M_HEAP,TYY_P_HEAP) IF(IBAR*JBAR*KBAR>=16384)
   IF (USE_HEAP) THEN
      ALLOCATE(TXX_HEAP(3:IBAR-1),TYY_M_HEAP(3:IBAR-2),TYY_P_HEAP(3:IBAR-2))
      !$OMP DO SCHEDULE(STATIC)
      DO K=3,KBAR-2
         DO J=3,JBAR-2
            DO I=3,IBAR-1
               DVDY = (VV(I,J,K)-VV(I,J-1,K))*RDY(J)
               DWDZ = (WW(I,J,K)-WW(I,J,K-1))*RDZ(K)
               TXX_HEAP(I) = MU(I,J,K)*( FOTH*DP(I,J,K) - 2._EB*(DVDY+DWDZ) )
            ENDDO
            DO I=3,IBAR-2
               WP     = WW(I,J,K)   + WW(I+1,J,K)
               WM     = WW(I,J,K-1) + WW(I+1,J,K-1)
               VP     = VV(I,J,K)   + VV(I+1,J,K)
               VM     = VV(I,J-1,K) + VV(I+1,J-1,K)
               WOMY   = WP*OMY(I,J,K) + WM*OMY(I,J,K-1)
               VOMZ   = VP*OMZ(I,J,K) + VM*OMZ(I,J-1,K)
               RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
               DTXXDX = RDXN(I)*(TXX_HEAP(I+1)-TXX_HEAP(I))
               DTXYDY = RDY(J) *(TXY(I,J,K)-TXY(I,J-1,K))
               DTXZDZ = RDZ(K) *(TXZ(I,J,K)-TXZ(I,J,K-1))
               VTRM   = DTXXDX + DTXYDY + DTXZDZ
               FVX(I,J,K) = 0.25_EB*(WOMY - VOMZ) - GX(I) + RRHO*(GX(I)*RHO_0(K) - VTRM)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
      !$OMP DO SCHEDULE(STATIC)
      DO K=3,KBAR-2
         DO I=3,IBAR-2
            DUDX = (UU(I,3,K)-UU(I-1,3,K))*RDX(I)
            DWDZ = (WW(I,3,K)-WW(I,3,K-1))*RDZ(K)
            TYY_M_HEAP(I) = MU(I,3,K)*( FOTH*DP(I,3,K) - 2._EB*(DUDX+DWDZ) )
         ENDDO
         DO J=3,JBAR-2
            DO I=3,IBAR-2
               DUDX = (UU(I,J+1,K)-UU(I-1,J+1,K))*RDX(I)
               DWDZ = (WW(I,J+1,K)-WW(I,J+1,K-1))*RDZ(K)
               TYY_P_HEAP(I) = MU(I,J+1,K)*( FOTH*DP(I,J+1,K) - 2._EB*(DUDX+DWDZ) )
            ENDDO
            DO I=3,IBAR-2
               UP     = UU(I,J,K)   + UU(I,J+1,K)
               UM     = UU(I-1,J,K) + UU(I-1,J+1,K)
               WP     = WW(I,J,K)   + WW(I,J+1,K)
               WM     = WW(I,J,K-1) + WW(I,J+1,K-1)
               WOMX   = WP*OMX(I,J,K) + WM*OMX(I,J,K-1)
               UOMZ   = UP*OMZ(I,J,K) + UM*OMZ(I-1,J,K)
               RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
               DTXYDX = RDX(I) *(TXY(I,J,K)-TXY(I-1,J,K))
               DTYYDY = RDYN(J)*(TYY_P_HEAP(I)-TYY_M_HEAP(I))
               DTYZDZ = RDZ(K) *(TYZ(I,J,K)-TYZ(I,J,K-1))
               VTRM   = DTXYDX + DTYYDY + DTYZDZ
               FVY(I,J,K) = 0.25_EB*(UOMZ - WOMX) - GY(I) + RRHO*(GY(I)*RHO_0(K) - VTRM)
               TYY_M_HEAP(I) = TYY_P_HEAP(I)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
      !$OMP DO SCHEDULE(STATIC)
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            DUDX = (UU(I,J,3)-UU(I-1,J,3))*RDX(I)
            DVDY = (VV(I,J,3)-VV(I,J-1,3))*RDY(J)
            TYY_M_HEAP(I) = MU(I,J,3)*( FOTH*DP(I,J,3) - 2._EB*(DUDX+DVDY) )
         ENDDO
         DO K=3,KBAR-2
            DO I=3,IBAR-2
               DUDX = (UU(I,J,K+1)-UU(I-1,J,K+1))*RDX(I)
               DVDY = (VV(I,J,K+1)-VV(I,J-1,K+1))*RDY(J)
               TYY_P_HEAP(I) = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*(DUDX+DVDY) )
            ENDDO
            DO I=3,IBAR-2
               UP     = UU(I,J,K)   + UU(I,J,K+1)
               UM     = UU(I-1,J,K) + UU(I-1,J,K+1)
               VP     = VV(I,J,K)   + VV(I,J,K+1)
               VM     = VV(I,J-1,K) + VV(I,J-1,K+1)
               UOMY   = UP*OMY(I,J,K) + UM*OMY(I-1,J,K)
               VOMX   = VP*OMX(I,J,K) + VM*OMX(I,J-1,K)
               RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
               DTXZDX = RDX(I) *(TXZ(I,J,K)-TXZ(I-1,J,K))
               DTYZDY = RDY(J) *(TYZ(I,J,K)-TYZ(I,J-1,K))
               DTZZDZ = RDZN(K)*(TYY_P_HEAP(I)-TYY_M_HEAP(I))
               VTRM   = DTXZDX + DTYZDY + DTZZDZ
               FVZ(I,J,K) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*0.5_EB*(RHO_0(K)+RHO_0(K+1)) - VTRM)
               TYY_M_HEAP(I) = TYY_P_HEAP(I)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
      DEALLOCATE(TXX_HEAP,TYY_M_HEAP,TYY_P_HEAP)
   ELSE
      !$OMP DO SCHEDULE(STATIC)
      DO K=3,KBAR-2
         DO J=3,JBAR-2
            DO I=3,IBAR-1
               DVDY = (VV(I,J,K)-VV(I,J-1,K))*RDY(J)
               DWDZ = (WW(I,J,K)-WW(I,J,K-1))*RDZ(K)
               TXX_STK(I) = MU(I,J,K)*( FOTH*DP(I,J,K) - 2._EB*(DVDY+DWDZ) )
            ENDDO
            DO I=3,IBAR-2
               WP     = WW(I,J,K)   + WW(I+1,J,K)
               WM     = WW(I,J,K-1) + WW(I+1,J,K-1)
               VP     = VV(I,J,K)   + VV(I+1,J,K)
               VM     = VV(I,J-1,K) + VV(I+1,J-1,K)
               WOMY   = WP*OMY(I,J,K) + WM*OMY(I,J,K-1)
               VOMZ   = VP*OMZ(I,J,K) + VM*OMZ(I,J-1,K)
               RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
               DTXXDX = RDXN(I)*(TXX_STK(I+1)-TXX_STK(I))
               DTXYDY = RDY(J) *(TXY(I,J,K)-TXY(I,J-1,K))
               DTXZDZ = RDZ(K) *(TXZ(I,J,K)-TXZ(I,J,K-1))
               VTRM   = DTXXDX + DTXYDY + DTXZDZ
               FVX(I,J,K) = 0.25_EB*(WOMY - VOMZ) - GX(I) + RRHO*(GX(I)*RHO_0(K) - VTRM)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
      !$OMP DO SCHEDULE(STATIC)
      DO K=3,KBAR-2
         DO I=3,IBAR-2
            DUDX = (UU(I,3,K)-UU(I-1,3,K))*RDX(I)
            DWDZ = (WW(I,3,K)-WW(I,3,K-1))*RDZ(K)
            TYY_M_STK(I) = MU(I,3,K)*( FOTH*DP(I,3,K) - 2._EB*(DUDX+DWDZ) )
         ENDDO
         DO J=3,JBAR-2
            DO I=3,IBAR-2
               DUDX = (UU(I,J+1,K)-UU(I-1,J+1,K))*RDX(I)
               DWDZ = (WW(I,J+1,K)-WW(I,J+1,K-1))*RDZ(K)
               TYY_P_STK(I) = MU(I,J+1,K)*( FOTH*DP(I,J+1,K) - 2._EB*(DUDX+DWDZ) )
            ENDDO
            DO I=3,IBAR-2
               UP     = UU(I,J,K)   + UU(I,J+1,K)
               UM     = UU(I-1,J,K) + UU(I-1,J+1,K)
               WP     = WW(I,J,K)   + WW(I,J+1,K)
               WM     = WW(I,J,K-1) + WW(I,J+1,K-1)
               WOMX   = WP*OMX(I,J,K) + WM*OMX(I,J,K-1)
               UOMZ   = UP*OMZ(I,J,K) + UM*OMZ(I-1,J,K)
               RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
               DTXYDX = RDX(I) *(TXY(I,J,K)-TXY(I-1,J,K))
               DTYYDY = RDYN(J)*(TYY_P_STK(I)-TYY_M_STK(I))
               DTYZDZ = RDZ(K) *(TYZ(I,J,K)-TYZ(I,J,K-1))
               VTRM   = DTXYDX + DTYYDY + DTYZDZ
               FVY(I,J,K) = 0.25_EB*(UOMZ - WOMX) - GY(I) + RRHO*(GY(I)*RHO_0(K) - VTRM)
               TYY_M_STK(I) = TYY_P_STK(I)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
      !$OMP DO SCHEDULE(STATIC)
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            DUDX = (UU(I,J,3)-UU(I-1,J,3))*RDX(I)
            DVDY = (VV(I,J,3)-VV(I,J-1,3))*RDY(J)
            TYY_M_STK(I) = MU(I,J,3)*( FOTH*DP(I,J,3) - 2._EB*(DUDX+DVDY) )
         ENDDO
         DO K=3,KBAR-2
            DO I=3,IBAR-2
               DUDX = (UU(I,J,K+1)-UU(I-1,J,K+1))*RDX(I)
               DVDY = (VV(I,J,K+1)-VV(I,J-1,K+1))*RDY(J)
               TYY_P_STK(I) = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*(DUDX+DVDY) )
            ENDDO
            DO I=3,IBAR-2
               UP     = UU(I,J,K)   + UU(I,J,K+1)
               UM     = UU(I-1,J,K) + UU(I-1,J,K+1)
               VP     = VV(I,J,K)   + VV(I,J,K+1)
               VM     = VV(I,J-1,K) + VV(I,J-1,K+1)
               UOMY   = UP*OMY(I,J,K) + UM*OMY(I-1,J,K)
               VOMX   = VP*OMX(I,J,K) + VM*OMX(I,J-1,K)
               RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
               DTXZDX = RDX(I) *(TXZ(I,J,K)-TXZ(I-1,J,K))
               DTYZDY = RDY(J) *(TYZ(I,J,K)-TYZ(I,J-1,K))
               DTZZDZ = RDZN(K)*(TYY_P_STK(I)-TYY_M_STK(I))
               VTRM   = DTXZDX + DTYZDY + DTZZDZ
               FVZ(I,J,K) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*0.5_EB*(RHO_0(K)+RHO_0(K+1)) - VTRM)
               TYY_M_STK(I) = TYY_P_STK(I)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
   ENDIF
   !$OMP BARRIER
   !$OMP DO SCHEDULE(STATIC)
   DO IC=1,CELL_COUNT(NM)
      I = CELL(IC)%I ; J = CELL(IC)%J ; K = CELL(IC)%K
      IF (I<3 .OR. I>IBAR-2 .OR. J<3 .OR. J>JBAR-2 .OR. K<3 .OR. K>KBAR-2) CYCLE
      IF (CELL_INDEX(I,J,K)/=IC) CYCLE
      IEYP = CELL(IC)%EDGE_INDEX(8);  IEYM = CELL(IC)%EDGE_INDEX(6)
      IEZP = CELL(IC)%EDGE_INDEX(12); IEZM = CELL(IC)%EDGE_INDEX(10)
      HAS_X = .FALSE.
      OMYP = OMY(I,J,K);   TXZP = TXZ(I,J,K)
      OMYM = OMY(I,J,K-1); TXZM = TXZ(I,J,K-1)
      OMZP = OMZ(I,J,K);   TXYP = TXY(I,J,K)
      OMZM = OMZ(I,J-1,K); TXYM = TXY(I,J-1,K)
      IF (IEYP/=0) THEN
         IF (EDGE(IEYP)%OMEGA(-1)>-1.E5_EB) THEN
            OMYP = EDGE(IEYP)%OMEGA(-1); TXZP = EDGE(IEYP)%TAU(-1); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (IEYM/=0) THEN
         IF (EDGE(IEYM)%OMEGA( 1)>-1.E5_EB) THEN
            OMYM = EDGE(IEYM)%OMEGA( 1); TXZM = EDGE(IEYM)%TAU( 1); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (IEZP/=0) THEN
         IF (EDGE(IEZP)%OMEGA(-2)>-1.E5_EB) THEN
            OMZP = EDGE(IEZP)%OMEGA(-2); TXYP = EDGE(IEZP)%TAU(-2); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (IEZM/=0) THEN
         IF (EDGE(IEZM)%OMEGA( 2)>-1.E5_EB) THEN
            OMZM = EDGE(IEZM)%OMEGA( 2); TXYM = EDGE(IEZM)%TAU( 2); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (HAS_X) THEN
         WP = WW(I,J,K)+WW(I+1,J,K); WM = WW(I,J,K-1)+WW(I+1,J,K-1)
         VP = VV(I,J,K)+VV(I+1,J,K); VM = VV(I,J-1,K)+VV(I+1,J-1,K)
         D_WOMY = WP*(OMYP-OMY(I,J,K)) + WM*(OMYM-OMY(I,J,K-1))
         D_VOMZ = VP*(OMZP-OMZ(I,J,K)) + VM*(OMZM-OMZ(I,J-1,K))
         D_VTRM = RDY(J)*((TXYP-TXY(I,J,K))-(TXYM-TXY(I,J-1,K))) + &
                  RDZ(K)*((TXZP-TXZ(I,J,K))-(TXZM-TXZ(I,J,K-1)))
         RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
         FVX(I,J,K) = FVX(I,J,K) + 0.25_EB*(D_WOMY - D_VOMZ) - RRHO*D_VTRM
      ENDIF
      IEXP = CELL(IC)%EDGE_INDEX(4);  IEXM = CELL(IC)%EDGE_INDEX(2)
      IEZP = CELL(IC)%EDGE_INDEX(12); IEZM = CELL(IC)%EDGE_INDEX(11)
      HAS_Y = .FALSE.
      OMXP = OMX(I,J,K);   TYZP = TYZ(I,J,K)
      OMXM = OMX(I,J,K-1); TYZM = TYZ(I,J,K-1)
      OMZP = OMZ(I,J,K);   TXYP = TXY(I,J,K)
      OMZM = OMZ(I-1,J,K); TXYM = TXY(I-1,J,K)
      IF (IEXP/=0) THEN
         IF (EDGE(IEXP)%OMEGA(-2)>-1.E5_EB) THEN
            OMXP = EDGE(IEXP)%OMEGA(-2); TYZP = EDGE(IEXP)%TAU(-2); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (IEXM/=0) THEN
         IF (EDGE(IEXM)%OMEGA( 2)>-1.E5_EB) THEN
            OMXM = EDGE(IEXM)%OMEGA( 2); TYZM = EDGE(IEXM)%TAU( 2); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (IEZP/=0) THEN
         IF (EDGE(IEZP)%OMEGA(-1)>-1.E5_EB) THEN
            OMZP = EDGE(IEZP)%OMEGA(-1); TXYP = EDGE(IEZP)%TAU(-1); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (IEZM/=0) THEN
         IF (EDGE(IEZM)%OMEGA( 1)>-1.E5_EB) THEN
            OMZM = EDGE(IEZM)%OMEGA( 1); TXYM = EDGE(IEZM)%TAU( 1); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (HAS_Y) THEN
         UP = UU(I,J,K)+UU(I,J+1,K); UM = UU(I-1,J,K)+UU(I-1,J+1,K)
         WP = WW(I,J,K)+WW(I,J+1,K); WM = WW(I,J,K-1)+WW(I,J+1,K-1)
         D_WOMX = WP*(OMXP-OMX(I,J,K)) + WM*(OMXM-OMX(I,J,K-1))
         D_UOMZ = UP*(OMZP-OMZ(I,J,K)) + UM*(OMZM-OMZ(I-1,J,K))
         D_VTRM = RDX(I)*((TXYP-TXY(I,J,K))-(TXYM-TXY(I-1,J,K))) + &
                  RDZ(K)*((TYZP-TYZ(I,J,K))-(TYZM-TYZ(I,J,K-1)))
         RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
         FVY(I,J,K) = FVY(I,J,K) + 0.25_EB*(D_UOMZ - D_WOMX) - RRHO*D_VTRM
      ENDIF
      IEXP = CELL(IC)%EDGE_INDEX(4); IEXM = CELL(IC)%EDGE_INDEX(3)
      IEYP = CELL(IC)%EDGE_INDEX(8); IEYM = CELL(IC)%EDGE_INDEX(7)
      HAS_Z = .FALSE.
      OMXP = OMX(I,J,K);   TYZP = TYZ(I,J,K)
      OMXM = OMX(I,J-1,K); TYZM = TYZ(I,J-1,K)
      OMYP = OMY(I,J,K);   TXZP = TXZ(I,J,K)
      OMYM = OMY(I-1,J,K); TXZM = TXZ(I-1,J,K)
      IF (IEXP/=0) THEN
         IF (EDGE(IEXP)%OMEGA(-1)>-1.E5_EB) THEN
            OMXP = EDGE(IEXP)%OMEGA(-1); TYZP = EDGE(IEXP)%TAU(-1); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (IEXM/=0) THEN
         IF (EDGE(IEXM)%OMEGA( 1)>-1.E5_EB) THEN
            OMXM = EDGE(IEXM)%OMEGA( 1); TYZM = EDGE(IEXM)%TAU( 1); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (IEYP/=0) THEN
         IF (EDGE(IEYP)%OMEGA(-2)>-1.E5_EB) THEN
            OMYP = EDGE(IEYP)%OMEGA(-2); TXZP = EDGE(IEYP)%TAU(-2); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (IEYM/=0) THEN
         IF (EDGE(IEYM)%OMEGA( 2)>-1.E5_EB) THEN
            OMYM = EDGE(IEYM)%OMEGA( 2); TXZM = EDGE(IEYM)%TAU( 2); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (HAS_Z) THEN
         UP = UU(I,J,K)+UU(I,J,K+1); UM = UU(I-1,J,K)+UU(I-1,J,K+1)
         VP = VV(I,J,K)+VV(I,J,K+1); VM = VV(I,J-1,K)+VV(I,J-1,K+1)
         D_UOMY = UP*(OMYP-OMY(I,J,K)) + UM*(OMYM-OMY(I-1,J,K))
         D_VOMX = VP*(OMXP-OMX(I,J,K)) + VM*(OMXM-OMX(I,J-1,K))
         D_VTRM = RDX(I)*((TXZP-TXZ(I,J,K))-(TXZM-TXZ(I-1,J,K))) + &
                  RDY(J)*((TYZP-TYZ(I,J,K))-(TYZM-TYZ(I,J-1,K)))
         RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
         FVZ(I,J,K) = FVZ(I,J,K) + 0.25_EB*(D_VOMX - D_UOMY) - RRHO*D_VTRM
      ENDIF
   ENDDO
   !$OMP END DO
   !$OMP END PARALLEL

   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   RETURN
ENDIF

! Fused Apple Silicon Metal GPU path for Vorticity/Stress Tensor + Momentum Fluxes (FVX, FVY, FVZ)

GPU_VFLUX_DONE = .FALSE.
IF (.NOT.CC_IBM .OR. APPLE_USE_METAL_CC_IBM()) GPU_VFLUX_DONE = APPLE_VELO_FLUX_3D(NM, APPLY_TO_ESTIMATED_VARIABLES, GX, GY, GZ)

IF (.NOT. GPU_VFLUX_DONE) THEN

OMP_VFLUX_DONE = .FALSE.
IF (OMP_GPU_IS_ACTIVE()) CALL OMP_GPU_VELOCITY_FLUX(NM, .NOT. APPLY_TO_ESTIMATED_VARIABLES, OMP_VFLUX_DONE, GX, GY, GZ)

IF (.NOT. OMP_VFLUX_DONE) THEN

IF (VELO_USE_ZSLAB_FUSION()) THEN

   ! 2.5D rolling Z-slab fused vorticity/stress + momentum flux kernel (zero M%WORK1..M%WORK6 DRAM traffic)

   MAX_THREADS = 1
   !$ MAX_THREADS = MAX(1, OMP_GET_MAX_THREADS())
   NP  = (IBAR + 1)*(JBAR + 1)
   NC  = IBAR*JBAR
   NI1 = IBAR + 1
   NI2 = IBP1 + 1
   O1  = 1
   O2  = O1 + 2*NP
   O3  = O2 + 2*NP
   O4  = O3 + 2*NP
   O5  = O4 + 2*NP
   O6  = O5 + NC
   O7  = O6 + 2*NI1
   O8  = O7 + 2*NI1
   O9  = O8 + NI2
   NEED_BUF = O9 + IBAR - 1

   IF (.NOT.ALLOCATED(VELO_ZSLAB_POOL)) THEN
      ALLOCATE(VELO_ZSLAB_POOL(0:MAX_THREADS-1))
   ELSEIF (UBOUND(VELO_ZSLAB_POOL,1) < MAX_THREADS-1) THEN
      DEALLOCATE(VELO_ZSLAB_POOL)
      ALLOCATE(VELO_ZSLAB_POOL(0:MAX_THREADS-1))
   ENDIF
   DO T_IDX=0,MAX_THREADS-1
      IF (.NOT.ALLOCATED(VELO_ZSLAB_POOL(T_IDX)%BUF)) THEN
         ALLOCATE(VELO_ZSLAB_POOL(T_IDX)%BUF(NEED_BUF))
      ELSEIF (SIZE(VELO_ZSLAB_POOL(T_IDX)%BUF) < NEED_BUF) THEN
         DEALLOCATE(VELO_ZSLAB_POOL(T_IDX)%BUF)
         ALLOCATE(VELO_ZSLAB_POOL(T_IDX)%BUF(NEED_BUF))
      ENDIF
   ENDDO

   ! Maintain compact cache of cells with active EDGE_INDEX entries (48B/entry vs 384B CELL_TYPE)
   N_EDGE_CUR  = UBOUND(M%EDGE,1)
   STATIC_GEOM = (M%N_OBST == 0)
   IF (.NOT.STATIC_GEOM) STATIC_GEOM = .NOT.ANY(M%OBSTRUCTION(1:M%N_OBST)%REMOVABLE)
   IF (.NOT.ALLOCATED(VELO_EDGE_CACHE)) ALLOCATE(VELO_EDGE_CACHE(1:NMESHES))
   NEED_REBUILD = (.NOT.STATIC_GEOM) .OR. (ICYC <= 1) .OR. &
                  (VELO_EDGE_CACHE(NM)%N_CELL_CACHED /= CELL_COUNT(NM)) .OR. &
                  (VELO_EDGE_CACHE(NM)%N_EDGE_CACHED /= N_EDGE_CUR) .OR. &
                  (.NOT.ALLOCATED(VELO_EDGE_CACHE(NM)%EC))
   IF (NEED_REBUILD) THEN
      N_ACT = 0
      DO IC=1,CELL_COUNT(NM)
         I = CELL(IC)%I ; J = CELL(IC)%J ; K = CELL(IC)%K
         IF (I<0 .OR. I>IBAR .OR. J<0 .OR. J>JBAR .OR. K<0 .OR. K>KBAR) CYCLE
         IF (CELL_INDEX(I,J,K)/=IC) CYCLE
         IF (CELL(IC)%EDGE_INDEX(2)/=0 .OR. CELL(IC)%EDGE_INDEX(3)/=0 .OR. CELL(IC)%EDGE_INDEX(4)/=0 .OR. &
             CELL(IC)%EDGE_INDEX(6)/=0 .OR. CELL(IC)%EDGE_INDEX(7)/=0 .OR. CELL(IC)%EDGE_INDEX(8)/=0 .OR. &
             CELL(IC)%EDGE_INDEX(10)/=0 .OR. CELL(IC)%EDGE_INDEX(11)/=0 .OR. CELL(IC)%EDGE_INDEX(12)/=0) THEN
            N_ACT = N_ACT + 1
         ENDIF
      ENDDO
      IF (ALLOCATED(VELO_EDGE_CACHE(NM)%EC)) THEN
         IF (SIZE(VELO_EDGE_CACHE(NM)%EC,2) < MAX(1,N_ACT)) THEN
            DEALLOCATE(VELO_EDGE_CACHE(NM)%EC)
            ALLOCATE(VELO_EDGE_CACHE(NM)%EC(12,MAX(1,N_ACT)))
         ENDIF
      ELSE
         ALLOCATE(VELO_EDGE_CACHE(NM)%EC(12,MAX(1,N_ACT)))
      ENDIF
      IA = 0
      DO IC=1,CELL_COUNT(NM)
         I = CELL(IC)%I ; J = CELL(IC)%J ; K = CELL(IC)%K
         IF (I<0 .OR. I>IBAR .OR. J<0 .OR. J>JBAR .OR. K<0 .OR. K>KBAR) CYCLE
         IF (CELL_INDEX(I,J,K)/=IC) CYCLE
         E2  = CELL(IC)%EDGE_INDEX(2)  ; E3  = CELL(IC)%EDGE_INDEX(3)  ; E4  = CELL(IC)%EDGE_INDEX(4)
         E6  = CELL(IC)%EDGE_INDEX(6)  ; E7  = CELL(IC)%EDGE_INDEX(7)  ; E8  = CELL(IC)%EDGE_INDEX(8)
         E10 = CELL(IC)%EDGE_INDEX(10) ; E11 = CELL(IC)%EDGE_INDEX(11) ; E12 = CELL(IC)%EDGE_INDEX(12)
         IF (E2/=0 .OR. E3/=0 .OR. E4/=0 .OR. E6/=0 .OR. E7/=0 .OR. E8/=0 .OR. &
             E10/=0 .OR. E11/=0 .OR. E12/=0) THEN
            IA = IA + 1
            VELO_EDGE_CACHE(NM)%EC( 1,IA) = I   ; VELO_EDGE_CACHE(NM)%EC( 2,IA) = J   ; VELO_EDGE_CACHE(NM)%EC( 3,IA) = K
            VELO_EDGE_CACHE(NM)%EC( 4,IA) = E2  ; VELO_EDGE_CACHE(NM)%EC( 5,IA) = E3  ; VELO_EDGE_CACHE(NM)%EC( 6,IA) = E4
            VELO_EDGE_CACHE(NM)%EC( 7,IA) = E6  ; VELO_EDGE_CACHE(NM)%EC( 8,IA) = E7  ; VELO_EDGE_CACHE(NM)%EC( 9,IA) = E8
            VELO_EDGE_CACHE(NM)%EC(10,IA) = E10 ; VELO_EDGE_CACHE(NM)%EC(11,IA) = E11 ; VELO_EDGE_CACHE(NM)%EC(12,IA) = E12
         ENDIF
      ENDDO
      VELO_EDGE_CACHE(NM)%N_ACT         = IA
      VELO_EDGE_CACHE(NM)%N_CELL_CACHED = CELL_COUNT(NM)
      VELO_EDGE_CACHE(NM)%N_EDGE_CACHED = N_EDGE_CUR
   ENDIF
   N_ACT = VELO_EDGE_CACHE(NM)%N_ACT

   !$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI, &
   !$OMP& I,J,K,IA,E2,E3,E4,E6,E7,E8,E10,E11,E12,HAS_X,HAS_Y,HAS_Z, &
   !$OMP& WP,WM,VP,VM,UP,UM,RRHO,DUDY,DVDX,DUDZ,DWDX,DVDZ,DWDY,MUX,MUY,MUZ, &
   !$OMP& D_OMXP,D_OMXM,D_OMYP,D_OMYM,D_OMZP,D_OMZM,D_TXYP,D_TXYM,D_TXZP,D_TXZM,D_TYZP,D_TYZM, &
   !$OMP& D_WOMY,D_VOMZ,D_UOMZ,D_WOMX,D_VOMX,D_UOMY,D_VTRM) IF(IBAR*JBAR*KBAR>=16384)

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
      CALL VELOCITY_FLUX_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
         UU,VV,WW,M%MU,DP,RHOP,M%RDX,M%RDY,M%RDZ,M%RDXN,M%RDYN,M%RDZN,M%RHO_0, &
         GX(0:IBAR),GY(0:IBAR),GZ(0:IBAR),M%FVX,M%FVY,M%FVZ, &
         VELO_ZSLAB_POOL(TID)%BUF(O1:O2-1),VELO_ZSLAB_POOL(TID)%BUF(O2:O3-1), &
         VELO_ZSLAB_POOL(TID)%BUF(O3:O4-1),VELO_ZSLAB_POOL(TID)%BUF(O4:O5-1), &
         VELO_ZSLAB_POOL(TID)%BUF(O5:O6-1),VELO_ZSLAB_POOL(TID)%BUF(O6:O7-1), &
         VELO_ZSLAB_POOL(TID)%BUF(O7:O8-1),VELO_ZSLAB_POOL(TID)%BUF(O8:O9-1), &
         VELO_ZSLAB_POOL(TID)%BUF(O9:NEED_BUF))
   ENDIF

   !$OMP BARRIER

   ! Sparse race-free EDGE overrides using compact active-edge cache (zero M%WORK1..6 & zero CELL_TYPE streaming!)

   !$OMP DO SCHEDULE(STATIC)
   DO IA=1,N_ACT
      I   = VELO_EDGE_CACHE(NM)%EC( 1,IA) ; J   = VELO_EDGE_CACHE(NM)%EC( 2,IA) ; K   = VELO_EDGE_CACHE(NM)%EC( 3,IA)
      E2  = VELO_EDGE_CACHE(NM)%EC( 4,IA) ; E3  = VELO_EDGE_CACHE(NM)%EC( 5,IA) ; E4  = VELO_EDGE_CACHE(NM)%EC( 6,IA)
      E6  = VELO_EDGE_CACHE(NM)%EC( 7,IA) ; E7  = VELO_EDGE_CACHE(NM)%EC( 8,IA) ; E8  = VELO_EDGE_CACHE(NM)%EC( 9,IA)
      E10 = VELO_EDGE_CACHE(NM)%EC(10,IA) ; E11 = VELO_EDGE_CACHE(NM)%EC(11,IA) ; E12 = VELO_EDGE_CACHE(NM)%EC(12,IA)

      ! FVX edge overrides (I=0..IBAR, J=1..JBAR, K=1..KBAR)
      IF (J>=1 .AND. K>=1 .AND. (E8/=0 .OR. E6/=0 .OR. E12/=0 .OR. E10/=0)) THEN
         HAS_X  = .FALSE.
         D_OMYP = 0._EB ; D_TXZP = 0._EB
         D_OMYM = 0._EB ; D_TXZM = 0._EB
         D_OMZP = 0._EB ; D_TXYP = 0._EB
         D_OMZM = 0._EB ; D_TXYM = 0._EB
         IF (E8/=0) THEN
            IF (EDGE(E8)%OMEGA(-1)>-1.E5_EB) THEN
               DUDZ = RDZN(K)*(UU(I,J,K+1)-UU(I,J,K))
               DWDX = RDXN(I)*(WW(I+1,J,K)-WW(I,J,K))
               MUY  = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I+1,J,K+1))
               D_OMYP = EDGE(E8)%OMEGA(-1) - (DUDZ - DWDX)
               D_TXZP = EDGE(E8)%TAU(-1)   - MUY*(DUDZ + DWDX)
               HAS_X  = .TRUE.
            ENDIF
         ENDIF
         IF (E6/=0) THEN
            IF (EDGE(E6)%OMEGA( 1)>-1.E5_EB) THEN
               DUDZ = RDZN(K-1)*(UU(I,J,K)-UU(I,J,K-1))
               DWDX = RDXN(I)*(WW(I+1,J,K-1)-WW(I,J,K-1))
               MUY  = 0.25_EB*(MU(I+1,J,K-1)+MU(I,J,K-1)+MU(I,J,K)+MU(I+1,J,K))
               D_OMYM = EDGE(E6)%OMEGA( 1) - (DUDZ - DWDX)
               D_TXZM = EDGE(E6)%TAU( 1)   - MUY*(DUDZ + DWDX)
               HAS_X  = .TRUE.
            ENDIF
         ENDIF
         IF (E12/=0) THEN
            IF (EDGE(E12)%OMEGA(-2)>-1.E5_EB) THEN
               DUDY = RDYN(J)*(UU(I,J+1,K)-UU(I,J,K))
               DVDX = RDXN(I)*(VV(I+1,J,K)-VV(I,J,K))
               MUZ  = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J+1,K)+MU(I+1,J+1,K))
               D_OMZP = EDGE(E12)%OMEGA(-2) - (DVDX - DUDY)
               D_TXYP = EDGE(E12)%TAU(-2)   - MUZ*(DVDX + DUDY)
               HAS_X  = .TRUE.
            ENDIF
         ENDIF
         IF (E10/=0) THEN
            IF (EDGE(E10)%OMEGA( 2)>-1.E5_EB) THEN
               DUDY = RDYN(J-1)*(UU(I,J,K)-UU(I,J-1,K))
               DVDX = RDXN(I)*(VV(I+1,J-1,K)-VV(I,J-1,K))
               MUZ  = 0.25_EB*(MU(I+1,J-1,K)+MU(I,J-1,K)+MU(I,J,K)+MU(I+1,J,K))
               D_OMZM = EDGE(E10)%OMEGA( 2) - (DVDX - DUDY)
               D_TXYM = EDGE(E10)%TAU( 2)   - MUZ*(DVDX + DUDY)
               HAS_X  = .TRUE.
            ENDIF
         ENDIF
         IF (HAS_X) THEN
            WP = WW(I,J,K)   + WW(I+1,J,K)
            WM = WW(I,J,K-1) + WW(I+1,J,K-1)
            VP = VV(I,J,K)   + VV(I+1,J,K)
            VM = VV(I,J-1,K) + VV(I+1,J-1,K)
            D_WOMY = WP*D_OMYP + WM*D_OMYM
            D_VOMZ = VP*D_OMZP + VM*D_OMZM
            D_VTRM = RDY(J)*(D_TXYP - D_TXYM) + RDZ(K)*(D_TXZP - D_TXZM)
            RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
            FVX(I,J,K) = FVX(I,J,K) + 0.25_EB*(D_WOMY - D_VOMZ) - RRHO*D_VTRM
         ENDIF
      ENDIF

      ! FVY edge overrides (I=1..IBAR, J=0..JBAR, K=1..KBAR)
      IF (I>=1 .AND. K>=1 .AND. (E4/=0 .OR. E2/=0 .OR. E12/=0 .OR. E11/=0)) THEN
         HAS_Y  = .FALSE.
         D_OMXP = 0._EB ; D_TYZP = 0._EB
         D_OMXM = 0._EB ; D_TYZM = 0._EB
         D_OMZP = 0._EB ; D_TXYP = 0._EB
         D_OMZM = 0._EB ; D_TXYM = 0._EB
         IF (E4/=0) THEN
            IF (EDGE(E4)%OMEGA(-2)>-1.E5_EB) THEN
               DVDZ = RDZN(K)*(VV(I,J,K+1)-VV(I,J,K))
               DWDY = RDYN(J)*(WW(I,J+1,K)-WW(I,J,K))
               MUX  = 0.25_EB*(MU(I,J+1,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I,J+1,K+1))
               D_OMXP = EDGE(E4)%OMEGA(-2) - (DWDY - DVDZ)
               D_TYZP = EDGE(E4)%TAU(-2)   - MUX*(DVDZ + DWDY)
               HAS_Y  = .TRUE.
            ENDIF
         ENDIF
         IF (E2/=0) THEN
            IF (EDGE(E2)%OMEGA( 2)>-1.E5_EB) THEN
               DVDZ = RDZN(K-1)*(VV(I,J,K)-VV(I,J,K-1))
               DWDY = RDYN(J)*(WW(I,J+1,K-1)-WW(I,J,K-1))
               MUX  = 0.25_EB*(MU(I,J+1,K-1)+MU(I,J,K-1)+MU(I,J,K)+MU(I,J+1,K))
               D_OMXM = EDGE(E2)%OMEGA( 2) - (DWDY - DVDZ)
               D_TYZM = EDGE(E2)%TAU( 2)   - MUX*(DVDZ + DWDY)
               HAS_Y  = .TRUE.
            ENDIF
         ENDIF
         IF (E12/=0) THEN
            IF (EDGE(E12)%OMEGA(-1)>-1.E5_EB) THEN
               DUDY = RDYN(J)*(UU(I,J+1,K)-UU(I,J,K))
               DVDX = RDXN(I)*(VV(I+1,J,K)-VV(I,J,K))
               MUZ  = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J+1,K)+MU(I+1,J+1,K))
               D_OMZP = EDGE(E12)%OMEGA(-1) - (DVDX - DUDY)
               D_TXYP = EDGE(E12)%TAU(-1)   - MUZ*(DVDX + DUDY)
               HAS_Y  = .TRUE.
            ENDIF
         ENDIF
         IF (E11/=0) THEN
            IF (EDGE(E11)%OMEGA( 1)>-1.E5_EB) THEN
               DUDY = RDYN(J)*(UU(I-1,J+1,K)-UU(I-1,J,K))
               DVDX = RDXN(I-1)*(VV(I,J,K)-VV(I-1,J,K))
               MUZ  = 0.25_EB*(MU(I,J,K)+MU(I-1,J,K)+MU(I-1,J+1,K)+MU(I,J+1,K))
               D_OMZM = EDGE(E11)%OMEGA( 1) - (DVDX - DUDY)
               D_TXYM = EDGE(E11)%TAU( 1)   - MUZ*(DVDX + DUDY)
               HAS_Y  = .TRUE.
            ENDIF
         ENDIF
         IF (HAS_Y) THEN
            UP = UU(I,J,K)   + UU(I,J+1,K)
            UM = UU(I-1,J,K) + UU(I-1,J+1,K)
            WP = WW(I,J,K)   + WW(I,J+1,K)
            WM = WW(I,J,K-1) + WW(I,J+1,K-1)
            D_WOMX = WP*D_OMXP + WM*D_OMXM
            D_UOMZ = UP*D_OMZP + UM*D_OMZM
            D_VTRM = RDX(I)*(D_TXYP - D_TXYM) + RDZ(K)*(D_TYZP - D_TYZM)
            RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
            FVY(I,J,K) = FVY(I,J,K) + 0.25_EB*(D_UOMZ - D_WOMX) - RRHO*D_VTRM
         ENDIF
      ENDIF

      ! FVZ edge overrides (I=1..IBAR, J=1..JBAR, K=0..KBAR)
      IF (I>=1 .AND. J>=1 .AND. (E4/=0 .OR. E3/=0 .OR. E8/=0 .OR. E7/=0)) THEN
         HAS_Z  = .FALSE.
         D_OMXP = 0._EB ; D_TYZP = 0._EB
         D_OMXM = 0._EB ; D_TYZM = 0._EB
         D_OMYP = 0._EB ; D_TXZP = 0._EB
         D_OMYM = 0._EB ; D_TXZM = 0._EB
         IF (E4/=0) THEN
            IF (EDGE(E4)%OMEGA(-1)>-1.E5_EB) THEN
               DVDZ = RDZN(K)*(VV(I,J,K+1)-VV(I,J,K))
               DWDY = RDYN(J)*(WW(I,J+1,K)-WW(I,J,K))
               MUX  = 0.25_EB*(MU(I,J+1,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I,J+1,K+1))
               D_OMXP = EDGE(E4)%OMEGA(-1) - (DWDY - DVDZ)
               D_TYZP = EDGE(E4)%TAU(-1)   - MUX*(DVDZ + DWDY)
               HAS_Z  = .TRUE.
            ENDIF
         ENDIF
         IF (E3/=0) THEN
            IF (EDGE(E3)%OMEGA( 1)>-1.E5_EB) THEN
               DVDZ = RDZN(K)*(VV(I,J-1,K+1)-VV(I,J-1,K))
               DWDY = RDYN(J-1)*(WW(I,J,K)-WW(I,J-1,K))
               MUX  = 0.25_EB*(MU(I,J,K)+MU(I,J-1,K)+MU(I,J-1,K+1)+MU(I,J,K+1))
               D_OMXM = EDGE(E3)%OMEGA( 1) - (DWDY - DVDZ)
               D_TYZM = EDGE(E3)%TAU( 1)   - MUX*(DVDZ + DWDY)
               HAS_Z  = .TRUE.
            ENDIF
         ENDIF
         IF (E8/=0) THEN
            IF (EDGE(E8)%OMEGA(-2)>-1.E5_EB) THEN
               DUDZ = RDZN(K)*(UU(I,J,K+1)-UU(I,J,K))
               DWDX = RDXN(I)*(WW(I+1,J,K)-WW(I,J,K))
               MUY  = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I+1,J,K+1))
               D_OMYP = EDGE(E8)%OMEGA(-2) - (DUDZ - DWDX)
               D_TXZP = EDGE(E8)%TAU(-2)   - MUY*(DUDZ + DWDX)
               HAS_Z  = .TRUE.
            ENDIF
         ENDIF
         IF (E7/=0) THEN
            IF (EDGE(E7)%OMEGA( 2)>-1.E5_EB) THEN
               DUDZ = RDZN(K)*(UU(I-1,J,K+1)-UU(I-1,J,K))
               DWDX = RDXN(I-1)*(WW(I,J,K)-WW(I-1,J,K))
               MUY  = 0.25_EB*(MU(I,J,K)+MU(I-1,J,K)+MU(I-1,J,K+1)+MU(I,J,K+1))
               D_OMYM = EDGE(E7)%OMEGA( 2) - (DUDZ - DWDX)
               D_TXZM = EDGE(E7)%TAU( 2)   - MUY*(DUDZ + DWDX)
               HAS_Z  = .TRUE.
            ENDIF
         ENDIF
         IF (HAS_Z) THEN
            UP = UU(I,J,K)   + UU(I,J,K+1)
            UM = UU(I-1,J,K) + UU(I-1,J,K+1)
            VP = VV(I,J,K)   + VV(I,J,K+1)
            VM = VV(I,J-1,K) + VV(I,J-1,K+1)
            D_UOMY = UP*D_OMYP + UM*D_OMYM
            D_VOMX = VP*D_OMXP + VM*D_OMXM
            D_VTRM = RDX(I)*(D_TXZP - D_TXZM) + RDY(J)*(D_TYZP - D_TYZM)
            RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
            FVZ(I,J,K) = FVZ(I,J,K) + 0.25_EB*(D_VOMX - D_UOMY) - RRHO*D_VTRM
         ENDIF
      ENDIF
   ENDDO
   !$OMP END DO

   !$OMP END PARALLEL


ELSE

! Compute vorticity and stress tensor components

!$OMP PARALLEL DO PRIVATE(I,J,K,DUDY,DVDX,DUDZ,DWDX,DVDZ,DWDY,MUX,MUY,MUZ) SCHEDULE(STATIC) IF(IBAR*JBAR*KBAR>=16384)
DO K=0,KBAR
   DO J=0,JBAR
      DO I=0,IBAR
         DUDY = RDYN(J)*(UU(I,J+1,K)-UU(I,J,K))
         DVDX = RDXN(I)*(VV(I+1,J,K)-VV(I,J,K))
         DUDZ = RDZN(K)*(UU(I,J,K+1)-UU(I,J,K))
         DWDX = RDXN(I)*(WW(I+1,J,K)-WW(I,J,K))
         DVDZ = RDZN(K)*(VV(I,J,K+1)-VV(I,J,K))
         DWDY = RDYN(J)*(WW(I,J+1,K)-WW(I,J,K))
         OMX(I,J,K) = DWDY - DVDZ
         OMY(I,J,K) = DUDZ - DWDX
         OMZ(I,J,K) = DVDX - DUDY
         MUX = 0.25_EB*(MU(I,J+1,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I,J+1,K+1))
         MUY = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I+1,J,K+1))
         MUZ = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J+1,K)+MU(I+1,J+1,K))
         TXY(I,J,K) = MUZ*(DVDX + DUDY)
         TXZ(I,J,K) = MUY*(DUDZ + DWDX)
         TYZ(I,J,K) = MUX*(DVDZ + DWDY)
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

! Compute FVX, FVY, FVZ via branchless SIMD bulk passes (stack-allocated 1D normal-stress
! row buffers for IBP1<=N_STK, heap fallback only for very wide meshes), followed by a
! race-free sparse pass over CELL(1:CELL_COUNT(NM)) applying solid/interface EDGE overrides.

USE_HEAP = (IBP1 > N_STK)

!$OMP PARALLEL PRIVATE(I,J,K,WP,WM,VP,VM,UP,UM,OMXP,OMXM,OMYP,OMYM,OMZP,OMZM,TXZP,TXZM,TXYP,TXYM,TYZP,TYZM, &
!$OMP& IC,IEXP,IEXM,IEYP,IEYM,IEZP,IEZM,RRHO,DUDX,DVDY,DWDZ,VTRM, &
!$OMP& WOMY,VOMZ,WOMX,UOMZ,UOMY,VOMX,DTXXDX,DTXYDY,DTXZDZ,DTXYDX,DTYYDY,DTYZDZ,DTXZDX,DTYZDY,DTZZDZ, &
!$OMP& TZZP,TZZM,D_WOMY,D_VOMZ,D_UOMZ,D_WOMX,D_VOMX,D_UOMY,D_VTRM,HAS_X,HAS_Y,HAS_Z, &
!$OMP& TXX_STK,TYY_M_STK,TYY_P_STK,TXX_HEAP,TYY_M_HEAP,TYY_P_HEAP) IF(IBAR*JBAR*KBAR>=16384)

IF (USE_HEAP) ALLOCATE(TXX_HEAP(0:IBP1),TYY_M_HEAP(1:IBAR),TYY_P_HEAP(1:IBAR))

! Compute x-direction flux term FVX (bulk branchless)

IF (.NOT.USE_HEAP) THEN
   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=0,IBP1
            DVDY = (VV(I,J,K)-VV(I,J-1,K))*RDY(J)
            DWDZ = (WW(I,J,K)-WW(I,J,K-1))*RDZ(K)
            TXX_STK(I) = MU(I,J,K)*( FOTH*DP(I,J,K) - 2._EB*(DVDY+DWDZ) )
         ENDDO
         DO I=0,IBAR
            WP    = WW(I,J,K)   + WW(I+1,J,K)
            WM    = WW(I,J,K-1) + WW(I+1,J,K-1)
            VP    = VV(I,J,K)   + VV(I+1,J,K)
            VM    = VV(I,J-1,K) + VV(I+1,J-1,K)
            WOMY  = WP*OMY(I,J,K) + WM*OMY(I,J,K-1)
            VOMZ  = VP*OMZ(I,J,K) + VM*OMZ(I,J-1,K)
            RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
            DTXXDX= RDXN(I)*(TXX_STK(I+1)-TXX_STK(I))
            DTXYDY= RDY(J) *(TXY(I,J,K)-TXY(I,J-1,K))
            DTXZDZ= RDZ(K) *(TXZ(I,J,K)-TXZ(I,J,K-1))
            VTRM  = DTXXDX + DTXYDY + DTXZDZ
            FVX(I,J,K) = 0.25_EB*(WOMY - VOMZ) - GX(I) + RRHO*(GX(I)*RHO_0(K) - VTRM)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   ! Compute y-direction flux term FVY (bulk branchless)

   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO I=1,IBAR
         DUDX = (UU(I,0,K)-UU(I-1,0,K))*RDX(I)
         DWDZ = (WW(I,0,K)-WW(I,0,K-1))*RDZ(K)
         TYY_M_STK(I) = MU(I,0,K)*( FOTH*DP(I,0,K) - 2._EB*(DUDX+DWDZ) )
      ENDDO
      DO J=0,JBAR
         DO I=1,IBAR
            DUDX = (UU(I,J+1,K)-UU(I-1,J+1,K))*RDX(I)
            DWDZ = (WW(I,J+1,K)-WW(I,J+1,K-1))*RDZ(K)
            TYY_P_STK(I) = MU(I,J+1,K)*( FOTH*DP(I,J+1,K) - 2._EB*(DUDX+DWDZ) )
         ENDDO
         DO I=1,IBAR
            UP    = UU(I,J,K)   + UU(I,J+1,K)
            UM    = UU(I-1,J,K) + UU(I-1,J+1,K)
            WP    = WW(I,J,K)   + WW(I,J+1,K)
            WM    = WW(I,J,K-1) + WW(I,J+1,K-1)
            WOMX  = WP*OMX(I,J,K) + WM*OMX(I,J,K-1)
            UOMZ  = UP*OMZ(I,J,K) + UM*OMZ(I-1,J,K)
            RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
            DTXYDX= RDX(I) *(TXY(I,J,K)-TXY(I-1,J,K))
            DTYYDY= RDYN(J)*(TYY_P_STK(I)-TYY_M_STK(I))
            DTYZDZ= RDZ(K) *(TYZ(I,J,K)-TYZ(I,J,K-1))
            VTRM  = DTXYDX + DTYYDY + DTYZDZ
            FVY(I,J,K) = 0.25_EB*(UOMZ - WOMX) - GY(I) + RRHO*(GY(I)*RHO_0(K) - VTRM)
            TYY_M_STK(I) = TYY_P_STK(I)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   ! Compute z-direction flux term FVZ (bulk branchless; J-outer reuses 1D TYY_M/P_STK for 3D meshes)

   IF (JBAR >= 8) THEN
      !$OMP DO SCHEDULE(STATIC)
      DO J=1,JBAR
         DO I=1,IBAR
            DUDX = (UU(I,J,0)-UU(I-1,J,0))*RDX(I)
            DVDY = (VV(I,J,0)-VV(I,J-1,0))*RDY(J)
            TYY_M_STK(I) = MU(I,J,0)*( FOTH*DP(I,J,0) - 2._EB*(DUDX+DVDY) )
         ENDDO
         DO K=0,KBAR
            DO I=1,IBAR
               DUDX = (UU(I,J,K+1)-UU(I-1,J,K+1))*RDX(I)
               DVDY = (VV(I,J,K+1)-VV(I,J-1,K+1))*RDY(J)
               TYY_P_STK(I) = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*(DUDX+DVDY) )
            ENDDO
            DO I=1,IBAR
               UP    = UU(I,J,K)   + UU(I,J,K+1)
               UM    = UU(I-1,J,K) + UU(I-1,J,K+1)
               VP    = VV(I,J,K)   + VV(I,J,K+1)
               VM    = VV(I,J-1,K) + VV(I,J-1,K+1)
               UOMY  = UP*OMY(I,J,K) + UM*OMY(I-1,J,K)
               VOMX  = VP*OMX(I,J,K) + VM*OMX(I,J-1,K)
               RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
               DTXZDX= RDX(I) *(TXZ(I,J,K)-TXZ(I-1,J,K))
               DTYZDY= RDY(J) *(TYZ(I,J,K)-TYZ(I,J-1,K))
               DTZZDZ= RDZN(K)*(TYY_P_STK(I)-TYY_M_STK(I))
               VTRM  = DTXZDX + DTYZDY + DTZZDZ
               FVZ(I,J,K) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*0.5_EB*(RHO_0(K)+RHO_0(K+1)) - VTRM)
               TYY_M_STK(I) = TYY_P_STK(I)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
   ELSE
      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               UP    = UU(I,J,K)   + UU(I,J,K+1)
               UM    = UU(I-1,J,K) + UU(I-1,J,K+1)
               VP    = VV(I,J,K)   + VV(I,J,K+1)
               VM    = VV(I,J-1,K) + VV(I,J-1,K+1)
               UOMY  = UP*OMY(I,J,K) + UM*OMY(I-1,J,K)
               VOMX  = VP*OMX(I,J,K) + VM*OMX(I,J-1,K)
               RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
               DUDX  = (UU(I,J,K+1)-UU(I-1,J,K+1))*RDX(I)
               DVDY  = (VV(I,J,K+1)-VV(I,J-1,K+1))*RDY(J)
               TZZP  = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*(DUDX+DVDY) )
               DUDX  = (UU(I,J,K)-UU(I-1,J,K))*RDX(I)
               DVDY  = (VV(I,J,K)-VV(I,J-1,K))*RDY(J)
               TZZM  = MU(I,J,K)  *( FOTH*DP(I,J,K)   - 2._EB*(DUDX+DVDY) )
               DTXZDX= RDX(I) *(TXZ(I,J,K)-TXZ(I-1,J,K))
               DTYZDY= RDY(J) *(TYZ(I,J,K)-TYZ(I,J-1,K))
               DTZZDZ= RDZN(K)*(TZZP-TZZM)
               VTRM  = DTXZDX + DTYZDY + DTZZDZ
               FVZ(I,J,K) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*0.5_EB*(RHO_0(K)+RHO_0(K+1)) - VTRM)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
   ENDIF
ELSE
   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=0,IBP1
            DVDY = (VV(I,J,K)-VV(I,J-1,K))*RDY(J)
            DWDZ = (WW(I,J,K)-WW(I,J,K-1))*RDZ(K)
            TXX_HEAP(I) = MU(I,J,K)*( FOTH*DP(I,J,K) - 2._EB*(DVDY+DWDZ) )
         ENDDO
         DO I=0,IBAR
            WP    = WW(I,J,K)   + WW(I+1,J,K)
            WM    = WW(I,J,K-1) + WW(I+1,J,K-1)
            VP    = VV(I,J,K)   + VV(I+1,J,K)
            VM    = VV(I,J-1,K) + VV(I+1,J-1,K)
            WOMY  = WP*OMY(I,J,K) + WM*OMY(I,J,K-1)
            VOMZ  = VP*OMZ(I,J,K) + VM*OMZ(I,J-1,K)
            RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
            DTXXDX= RDXN(I)*(TXX_HEAP(I+1)-TXX_HEAP(I))
            DTXYDY= RDY(J) *(TXY(I,J,K)-TXY(I,J-1,K))
            DTXZDZ= RDZ(K) *(TXZ(I,J,K)-TXZ(I,J,K-1))
            VTRM  = DTXXDX + DTXYDY + DTXZDZ
            FVX(I,J,K) = 0.25_EB*(WOMY - VOMZ) - GX(I) + RRHO*(GX(I)*RHO_0(K) - VTRM)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO I=1,IBAR
         DUDX = (UU(I,0,K)-UU(I-1,0,K))*RDX(I)
         DWDZ = (WW(I,0,K)-WW(I,0,K-1))*RDZ(K)
         TYY_M_HEAP(I) = MU(I,0,K)*( FOTH*DP(I,0,K) - 2._EB*(DUDX+DWDZ) )
      ENDDO
      DO J=0,JBAR
         DO I=1,IBAR
            DUDX = (UU(I,J+1,K)-UU(I-1,J+1,K))*RDX(I)
            DWDZ = (WW(I,J+1,K)-WW(I,J+1,K-1))*RDZ(K)
            TYY_P_HEAP(I) = MU(I,J+1,K)*( FOTH*DP(I,J+1,K) - 2._EB*(DUDX+DWDZ) )
         ENDDO
         DO I=1,IBAR
            UP    = UU(I,J,K)   + UU(I,J+1,K)
            UM    = UU(I-1,J,K) + UU(I-1,J+1,K)
            WP    = WW(I,J,K)   + WW(I,J+1,K)
            WM    = WW(I,J,K-1) + WW(I,J+1,K-1)
            WOMX  = WP*OMX(I,J,K) + WM*OMX(I,J,K-1)
            UOMZ  = UP*OMZ(I,J,K) + UM*OMZ(I-1,J,K)
            RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
            DTXYDX= RDX(I) *(TXY(I,J,K)-TXY(I-1,J,K))
            DTYYDY= RDYN(J)*(TYY_P_HEAP(I)-TYY_M_HEAP(I))
            DTYZDZ= RDZ(K) *(TYZ(I,J,K)-TYZ(I,J,K-1))
            VTRM  = DTXYDX + DTYYDY + DTYZDZ
            FVY(I,J,K) = 0.25_EB*(UOMZ - WOMX) - GY(I) + RRHO*(GY(I)*RHO_0(K) - VTRM)
            TYY_M_HEAP(I) = TYY_P_HEAP(I)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   IF (JBAR >= 8) THEN
      !$OMP DO SCHEDULE(STATIC)
      DO J=1,JBAR
         DO I=1,IBAR
            DUDX = (UU(I,J,0)-UU(I-1,J,0))*RDX(I)
            DVDY = (VV(I,J,0)-VV(I,J-1,0))*RDY(J)
            TYY_M_HEAP(I) = MU(I,J,0)*( FOTH*DP(I,J,0) - 2._EB*(DUDX+DVDY) )
         ENDDO
         DO K=0,KBAR
            DO I=1,IBAR
               DUDX = (UU(I,J,K+1)-UU(I-1,J,K+1))*RDX(I)
               DVDY = (VV(I,J,K+1)-VV(I,J-1,K+1))*RDY(J)
               TYY_P_HEAP(I) = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*(DUDX+DVDY) )
            ENDDO
            DO I=1,IBAR
               UP    = UU(I,J,K)   + UU(I,J,K+1)
               UM    = UU(I-1,J,K) + UU(I-1,J,K+1)
               VP    = VV(I,J,K)   + VV(I,J,K+1)
               VM    = VV(I,J-1,K) + VV(I,J-1,K+1)
               UOMY  = UP*OMY(I,J,K) + UM*OMY(I-1,J,K)
               VOMX  = VP*OMX(I,J,K) + VM*OMX(I,J-1,K)
               RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
               DTXZDX= RDX(I) *(TXZ(I,J,K)-TXZ(I-1,J,K))
               DTYZDY= RDY(J) *(TYZ(I,J,K)-TYZ(I,J-1,K))
               DTZZDZ= RDZN(K)*(TYY_P_HEAP(I)-TYY_M_HEAP(I))
               VTRM  = DTXZDX + DTYZDY + DTZZDZ
               FVZ(I,J,K) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*0.5_EB*(RHO_0(K)+RHO_0(K+1)) - VTRM)
               TYY_M_HEAP(I) = TYY_P_HEAP(I)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
   ELSE
      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               UP    = UU(I,J,K)   + UU(I,J,K+1)
               UM    = UU(I-1,J,K) + UU(I-1,J,K+1)
               VP    = VV(I,J,K)   + VV(I,J,K+1)
               VM    = VV(I,J-1,K) + VV(I,J-1,K+1)
               UOMY  = UP*OMY(I,J,K) + UM*OMY(I-1,J,K)
               VOMX  = VP*OMX(I,J,K) + VM*OMX(I,J-1,K)
               RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
               DUDX  = (UU(I,J,K+1)-UU(I-1,J,K+1))*RDX(I)
               DVDY  = (VV(I,J,K+1)-VV(I,J-1,K+1))*RDY(J)
               TZZP  = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*(DUDX+DVDY) )
               DUDX  = (UU(I,J,K)-UU(I-1,J,K))*RDX(I)
               DVDY  = (VV(I,J,K)-VV(I,J-1,K))*RDY(J)
               TZZM  = MU(I,J,K)  *( FOTH*DP(I,J,K)   - 2._EB*(DUDX+DVDY) )
               DTXZDX= RDX(I) *(TXZ(I,J,K)-TXZ(I-1,J,K))
               DTYZDY= RDY(J) *(TYZ(I,J,K)-TYZ(I,J-1,K))
               DTZZDZ= RDZN(K)*(TZZP-TZZM)
               VTRM  = DTXZDX + DTYZDY + DTZZDZ
               FVZ(I,J,K) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*0.5_EB*(RHO_0(K)+RHO_0(K+1)) - VTRM)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
   ENDIF
   DEALLOCATE(TXX_HEAP,TYY_M_HEAP,TYY_P_HEAP)
ENDIF

! Wait for all three bulk passes before applying sparse EDGE overrides per active cell

!$OMP BARRIER
!$OMP END PARALLEL


!$OMP PARALLEL DO SCHEDULE(STATIC) &
!$OMP& PRIVATE(I,J,K,WP,WM,VP,VM,UP,UM,OMXP,OMXM,OMYP,OMYM,OMZP,OMZM,TXZP,TXZM,TXYP,TXYM,TYZP,TYZM, &
!$OMP& IC,IEXP,IEXM,IEYP,IEYM,IEZP,IEZM,RRHO, &
!$OMP& D_WOMY,D_VOMZ,D_UOMZ,D_WOMX,D_VOMX,D_UOMY,D_VTRM,HAS_X,HAS_Y,HAS_Z) IF(CELL_COUNT(NM)>=4096)
DO IC=1,CELL_COUNT(NM)
   I = CELL(IC)%I
   J = CELL(IC)%J
   K = CELL(IC)%K
   IF (I<0 .OR. I>IBAR .OR. J<0 .OR. J>JBAR .OR. K<0 .OR. K>KBAR) CYCLE
   IF (CELL_INDEX(I,J,K)/=IC) CYCLE

   ! FVX edge overrides (I=0..IBAR, J=1..JBAR, K=1..KBAR)
   IF (J>=1 .AND. K>=1) THEN
      IEYP = CELL(IC)%EDGE_INDEX(8)
      IEYM = CELL(IC)%EDGE_INDEX(6)
      IEZP = CELL(IC)%EDGE_INDEX(12)
      IEZM = CELL(IC)%EDGE_INDEX(10)
      HAS_X = .FALSE.
      OMYP = OMY(I,J,K);   TXZP = TXZ(I,J,K)
      OMYM = OMY(I,J,K-1); TXZM = TXZ(I,J,K-1)
      OMZP = OMZ(I,J,K);   TXYP = TXY(I,J,K)
      OMZM = OMZ(I,J-1,K); TXYM = TXY(I,J-1,K)
      IF (IEYP/=0) THEN
         IF (EDGE(IEYP)%OMEGA(-1)>-1.E5_EB) THEN
            OMYP = EDGE(IEYP)%OMEGA(-1); TXZP = EDGE(IEYP)%TAU(-1); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (IEYM/=0) THEN
         IF (EDGE(IEYM)%OMEGA( 1)>-1.E5_EB) THEN
            OMYM = EDGE(IEYM)%OMEGA( 1); TXZM = EDGE(IEYM)%TAU( 1); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (IEZP/=0) THEN
         IF (EDGE(IEZP)%OMEGA(-2)>-1.E5_EB) THEN
            OMZP = EDGE(IEZP)%OMEGA(-2); TXYP = EDGE(IEZP)%TAU(-2); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (IEZM/=0) THEN
         IF (EDGE(IEZM)%OMEGA( 2)>-1.E5_EB) THEN
            OMZM = EDGE(IEZM)%OMEGA( 2); TXYM = EDGE(IEZM)%TAU( 2); HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (HAS_X) THEN
         WP = WW(I,J,K)   + WW(I+1,J,K)
         WM = WW(I,J,K-1) + WW(I+1,J,K-1)
         VP = VV(I,J,K)   + VV(I+1,J,K)
         VM = VV(I,J-1,K) + VV(I+1,J-1,K)
         D_WOMY = WP*(OMYP - OMY(I,J,K)) + WM*(OMYM - OMY(I,J,K-1))
         D_VOMZ = VP*(OMZP - OMZ(I,J,K)) + VM*(OMZM - OMZ(I,J-1,K))
         D_VTRM = RDY(J)*((TXYP - TXY(I,J,K)) - (TXYM - TXY(I,J-1,K))) + &
                  RDZ(K)*((TXZP - TXZ(I,J,K)) - (TXZM - TXZ(I,J,K-1)))
         RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
         FVX(I,J,K) = FVX(I,J,K) + 0.25_EB*(D_WOMY - D_VOMZ) - RRHO*D_VTRM
      ENDIF
   ENDIF

   ! FVY edge overrides (I=1..IBAR, J=0..JBAR, K=1..KBAR)
   IF (I>=1 .AND. K>=1) THEN
      IEXP = CELL(IC)%EDGE_INDEX(4)
      IEXM = CELL(IC)%EDGE_INDEX(2)
      IEZP = CELL(IC)%EDGE_INDEX(12)
      IEZM = CELL(IC)%EDGE_INDEX(11)
      HAS_Y = .FALSE.
      OMXP = OMX(I,J,K);   TYZP = TYZ(I,J,K)
      OMXM = OMX(I,J,K-1); TYZM = TYZ(I,J,K-1)
      OMZP = OMZ(I,J,K);   TXYP = TXY(I,J,K)
      OMZM = OMZ(I-1,J,K); TXYM = TXY(I-1,J,K)
      IF (IEXP/=0) THEN
         IF (EDGE(IEXP)%OMEGA(-2)>-1.E5_EB) THEN
            OMXP = EDGE(IEXP)%OMEGA(-2); TYZP = EDGE(IEXP)%TAU(-2); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (IEXM/=0) THEN
         IF (EDGE(IEXM)%OMEGA( 2)>-1.E5_EB) THEN
            OMXM = EDGE(IEXM)%OMEGA( 2); TYZM = EDGE(IEXM)%TAU( 2); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (IEZP/=0) THEN
         IF (EDGE(IEZP)%OMEGA(-1)>-1.E5_EB) THEN
            OMZP = EDGE(IEZP)%OMEGA(-1); TXYP = EDGE(IEZP)%TAU(-1); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (IEZM/=0) THEN
         IF (EDGE(IEZM)%OMEGA( 1)>-1.E5_EB) THEN
            OMZM = EDGE(IEZM)%OMEGA( 1); TXYM = EDGE(IEZM)%TAU( 1); HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (HAS_Y) THEN
         UP = UU(I,J,K)   + UU(I,J+1,K)
         UM = UU(I-1,J,K) + UU(I-1,J+1,K)
         WP = WW(I,J,K)   + WW(I,J+1,K)
         WM = WW(I,J,K-1) + WW(I,J+1,K-1)
         D_WOMX = WP*(OMXP - OMX(I,J,K)) + WM*(OMXM - OMX(I,J,K-1))
         D_UOMZ = UP*(OMZP - OMZ(I,J,K)) + UM*(OMZM - OMZ(I-1,J,K))
         D_VTRM = RDX(I)*((TXYP - TXY(I,J,K)) - (TXYM - TXY(I-1,J,K))) + &
                  RDZ(K)*((TYZP - TYZ(I,J,K)) - (TYZM - TYZ(I,J,K-1)))
         RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
         FVY(I,J,K) = FVY(I,J,K) + 0.25_EB*(D_UOMZ - D_WOMX) - RRHO*D_VTRM
      ENDIF
   ENDIF

   ! FVZ edge overrides (I=1..IBAR, J=1..JBAR, K=0..KBAR)
   IF (I>=1 .AND. J>=1) THEN
      IEXP = CELL(IC)%EDGE_INDEX(4)
      IEXM = CELL(IC)%EDGE_INDEX(3)
      IEYP = CELL(IC)%EDGE_INDEX(8)
      IEYM = CELL(IC)%EDGE_INDEX(7)
      HAS_Z = .FALSE.
      OMXP = OMX(I,J,K);   TYZP = TYZ(I,J,K)
      OMXM = OMX(I,J-1,K); TYZM = TYZ(I,J-1,K)
      OMYP = OMY(I,J,K);   TXZP = TXZ(I,J,K)
      OMYM = OMY(I-1,J,K); TXZM = TXZ(I-1,J,K)
      IF (IEXP/=0) THEN
         IF (EDGE(IEXP)%OMEGA(-1)>-1.E5_EB) THEN
            OMXP = EDGE(IEXP)%OMEGA(-1); TYZP = EDGE(IEXP)%TAU(-1); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (IEXM/=0) THEN
         IF (EDGE(IEXM)%OMEGA( 1)>-1.E5_EB) THEN
            OMXM = EDGE(IEXM)%OMEGA( 1); TYZM = EDGE(IEXM)%TAU( 1); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (IEYP/=0) THEN
         IF (EDGE(IEYP)%OMEGA(-2)>-1.E5_EB) THEN
            OMYP = EDGE(IEYP)%OMEGA(-2); TXZP = EDGE(IEYP)%TAU(-2); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (IEYM/=0) THEN
         IF (EDGE(IEYM)%OMEGA( 2)>-1.E5_EB) THEN
            OMYM = EDGE(IEYM)%OMEGA( 2); TXZM = EDGE(IEYM)%TAU( 2); HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (HAS_Z) THEN
         UP = UU(I,J,K)   + UU(I,J,K+1)
         UM = UU(I-1,J,K) + UU(I-1,J,K+1)
         VP = VV(I,J,K)   + VV(I,J,K+1)
         VM = VV(I,J-1,K) + VV(I,J-1,K+1)
         D_UOMY = UP*(OMYP - OMY(I,J,K)) + UM*(OMYM - OMY(I-1,J,K))
         D_VOMX = VP*(OMXP - OMX(I,J,K)) + VM*(OMXM - OMX(I,J-1,K))
         D_VTRM = RDX(I)*((TXZP - TXZ(I,J,K)) - (TXZM - TXZ(I-1,J,K))) + &
                  RDY(J)*((TYZP - TYZ(I,J,K)) - (TYZM - TYZ(I,J-1,K)))
         RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
         FVZ(I,J,K) = FVZ(I,J,K) + 0.25_EB*(D_VOMX - D_UOMY) - RRHO*D_VTRM
      ENDIF
   ENDIF
ENDDO
!$OMP END PARALLEL DO

ENDIF ! VELO_USE_ZSLAB_FUSION()

ENDIF ! .NOT. OMP_VFLUX_DONE

ENDIF ! .NOT. GPU_VFLUX_DONE

! Additional force terms

IF (OPEN_WIND_BOUNDARY) CALL COMPUTE_WIND_COMPONENTS(T,NM)

IF (ANY(ABS(FVEC)>TWENTY_EPSILON_EB) .OR. CTRL_DIRECT_FORCE) CALL DIRECT_FORCE        ! Direct force
IF (ANY(ABS(OVEC)>TWENTY_EPSILON_EB))                        CALL CORIOLIS_FORCE      ! Coriolis force
IF (PATCH_VELOCITY)                                       CALL PATCH_VELOCITY_FLUX ! Specified patch velocity
IF (ANY(SURFACE(0:N_SURF)%NOTIONAL_NOZZLE))               CALL NOTIONAL_NOZZLE_MOMENTUM_FLUX
IF (PERIODIC_TEST==7)                                     CALL MMS_VELOCITY_FLUX   ! Source term in manufactured solution
IF (PERIODIC_TEST==21 .OR. PERIODIC_TEST==22 .OR. PERIODIC_TEST==23) CALL ROTATED_CUBE_VELOCITY_FLUX(NM,T)

! Restore previous substep velocities to gas cut-faces underlaying Cartesian faces.

IF (CC_IBM) THEN
   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   T_NOW=CURRENT_TIME()
   CALL CUTFACE_VELOCITIES(NM,UU,VV,WW,CUTFACES=.FALSE.)
   T_USED(14) = T_USED(14) + CURRENT_TIME() - T_NOW
   CALL CC_VELOCITY_FLUX(NM,DT,APPLY_TO_ESTIMATED_VARIABLES,RHOP,CORRECT_GRAV=.TRUE.,GX=GX,GY=GY,GZ=GZ)
   T_NOW=CURRENT_TIME()
ENDIF

T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW

CONTAINS

SUBROUTINE DIRECT_FORCE()

USE CONTROL_VARIABLES, ONLY: CONTROL,N_CTRL

REAL(EB) :: TIME_RAMP_FACTOR,SIN_THETA,COS_THETA,THETA
INTEGER :: N

! Control functions with CONTROL_FORCE change the force once per stage, on the first mesh of each MPI process

IF (CTRL_DIRECT_FORCE .AND. NM==LOWER_MESH_INDEX) THEN
   DO N=1,N_CTRL
      IF (CONTROL(N)%CONTROL_FORCE(1)) FVEC(1) = FVEC(1) - CONTROL(N)%INSTANT_VALUE
      IF (CONTROL(N)%CONTROL_FORCE(2)) FVEC(2) = FVEC(2) - CONTROL(N)%INSTANT_VALUE
      IF (CONTROL(N)%CONTROL_FORCE(3)) FVEC(3) = FVEC(3) - CONTROL(N)%INSTANT_VALUE
   ENDDO
ENDIF

IF (I_RAMP_DIRECTION_T/=0) THEN
   THETA = EVALUATE_RAMP(T,I_RAMP_DIRECTION_T)*DEG2RAD
   SIN_THETA = -SIN(THETA)
   COS_THETA = -COS(THETA)
ELSE
   SIN_THETA = 1._EB
   COS_THETA = 1._EB
ENDIF

IF (ABS(FVEC(1))>TWENTY_EPSILON_EB) THEN
   IF (I_RAMP_FVX_T>0) THEN
      TIME_RAMP_FACTOR = EVALUATE_RAMP(T,I_RAMP_FVX_T)
   ELSEIF (I_RAMP_PGF_T>0) THEN
      TIME_RAMP_FACTOR = EVALUATE_RAMP(T,I_RAMP_PGF_T)
   ELSE
      TIME_RAMP_FACTOR = 1._EB
   ENDIF

   !$OMP PARALLEL DO PRIVATE(RRHO) SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=0,IBAR
            RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
            FVX(I,J,K) = FVX(I,J,K) - RRHO*FVEC(1)*TIME_RAMP_FACTOR*SIN_THETA
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

IF (ABS(FVEC(2))>TWENTY_EPSILON_EB) THEN
   IF (I_RAMP_FVY_T>0) THEN
      TIME_RAMP_FACTOR = EVALUATE_RAMP(T,I_RAMP_FVY_T)
   ELSEIF (I_RAMP_PGF_T>0) THEN
      TIME_RAMP_FACTOR = EVALUATE_RAMP(T,I_RAMP_PGF_T)
   ELSE
      TIME_RAMP_FACTOR = 1._EB
   ENDIF

   !$OMP PARALLEL DO PRIVATE(RRHO) SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=0,JBAR
         DO I=1,IBAR
            RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
            FVY(I,J,K) = FVY(I,J,K) - RRHO*FVEC(2)*TIME_RAMP_FACTOR*COS_THETA
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

IF (ABS(FVEC(3))>TWENTY_EPSILON_EB) THEN
   IF (I_RAMP_FVZ_T>0) THEN
      TIME_RAMP_FACTOR = EVALUATE_RAMP(T,I_RAMP_FVZ_T)
   ELSEIF (I_RAMP_PGF_T>0) THEN
      TIME_RAMP_FACTOR = EVALUATE_RAMP(T,I_RAMP_PGF_T)
   ELSE
      TIME_RAMP_FACTOR = 1._EB
   ENDIF

   !$OMP PARALLEL DO PRIVATE(RRHO) SCHEDULE(STATIC)
   DO K=0,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            RRHO = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
            FVZ(I,J,K) = FVZ(I,J,K) - RRHO*FVEC(3)*TIME_RAMP_FACTOR
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

END SUBROUTINE DIRECT_FORCE


SUBROUTINE CORIOLIS_FORCE()

REAL(EB), POINTER, DIMENSION(:,:,:) :: UP,VP,WP
REAL(EB) :: UBAR,VBAR,WBAR
INTEGER :: IW
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

! Velocities relative to the p-cell center (same work done in Deardorff eddy viscosity)

UP => WORK7
VP => WORK8
WP => WORK9
UP=0._EB
VP=0._EB
WP=0._EB

!$OMP PARALLEL DO SCHEDULE(STATIC)
DO K=1,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         UP(I,J,K) = 0.5_EB*(UU(I,J,K) + UU(I-1,J,K))
         VP(I,J,K) = 0.5_EB*(VV(I,J,K) + VV(I,J-1,K))
         WP(I,J,K) = 0.5_EB*(WW(I,J,K) + WW(I,J,K-1))
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

DO IW=1,N_EXTERNAL_WALL_CELLS
   WC=>WALL(IW)
   BC=>BOUNDARY_COORD(WC%BC_INDEX)
   UP(BC%II,BC%JJ,BC%KK) = U_GHOST(IW)
   VP(BC%II,BC%JJ,BC%KK) = V_GHOST(IW)
   WP(BC%II,BC%JJ,BC%KK) = W_GHOST(IW)
ENDDO

! x momentum

!$OMP PARALLEL DO PRIVATE(VBAR,WBAR) SCHEDULE(STATIC)
DO K=1,KBAR
   DO J=1,JBAR
      DO I=0,IBAR
         VBAR = 0.5_EB*(VP(I,J,K)+VP(I+1,J,K))
         WBAR = 0.5_EB*(WP(I,J,K)+WP(I+1,J,K))
         FVX(I,J,K) = FVX(I,J,K) + 2._EB*(OVEC(2)*WBAR-OVEC(3)*VBAR)
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

! y momentum

!$OMP PARALLEL DO PRIVATE(UBAR,WBAR) SCHEDULE(STATIC)
DO K=1,KBAR
   DO J=0,JBAR
      DO I=1,IBAR
         UBAR = 0.5_EB*(UP(I,J,K)+UP(I,J+1,K))
         WBAR = 0.5_EB*(WP(I,J,K)+WP(I,J+1,K))
         FVY(I,J,K) = FVY(I,J,K) + 2._EB*(OVEC(3)*UBAR - OVEC(1)*WBAR)
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

! z momentum

!$OMP PARALLEL DO PRIVATE(UBAR,VBAR) SCHEDULE(STATIC)
DO K=0,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         UBAR = 0.5_EB*(UP(I,J,K)+UP(I,J,K+1))
         VBAR = 0.5_EB*(VP(I,J,K)+VP(I,J,K+1))
         FVZ(I,J,K) = FVZ(I,J,K) + 2._EB*(OVEC(1)*VBAR - OVEC(2)*UBAR)
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

END SUBROUTINE CORIOLIS_FORCE


SUBROUTINE MMS_VELOCITY_FLUX

! Shunn et al., JCP (2012) prob 3

USE MANUFACTURED_SOLUTIONS, ONLY: VD2D_MMS_U_SRC_3,VD2D_MMS_V_SRC_3

DO K=1,KBAR
   DO J=1,JBAR
      DO I=0,IBAR
         FVX(I,J,K) = FVX(I,J,K) - VD2D_MMS_U_SRC_3(X(I),ZC(K),T)
      ENDDO
   ENDDO
ENDDO

DO K=0,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         FVZ(I,J,K) = FVZ(I,J,K) - VD2D_MMS_V_SRC_3(XC(I),Z(K),T)
      ENDDO
   ENDDO
ENDDO

END SUBROUTINE MMS_VELOCITY_FLUX


!> \brief Compute the velocity flux at a user-specified patch
!> \details The user may specify a polynomial profile using the PROP and DEVC lines. This routine
!> specifies the source term in the momentum equation to drive the local velocity toward
!> this user-specified value, in much the same way as the immersed boundary method
!> (see CC_VELOCITY_FLUX).

SUBROUTINE PATCH_VELOCITY_FLUX

USE DEVICE_VARIABLES, ONLY: DEVICE_TYPE,PROPERTY_TYPE,N_DEVC,DEVICE,PROPERTY
USE TRAN, ONLY: GINV
TYPE(DEVICE_TYPE), POINTER :: DV
TYPE(PROPERTY_TYPE), POINTER :: PY
INTEGER :: N,I1,I2,J1,J2,K1,K2
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP
REAL(EB) :: VELP,DX0,DY0,DZ0

IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
   HP => HS
ELSE
   HP => H
ENDIF

DEVC_LOOP: DO N=1,N_DEVC

   DV=>DEVICE(N)
   IF (DV%QUANTITY(1)/='VELOCITY PATCH') CYCLE DEVC_LOOP
   IF (DV%PROP_INDEX<1)               CYCLE DEVC_LOOP
   IF (.NOT.DEVICE(DV%DEVC_INDEX(1))%CURRENT_STATE) CYCLE DEVC_LOOP

   IF (DV%X1 > XF .OR. DV%X2 < XS .OR. &
       DV%Y1 > YF .OR. DV%Y2 < YS .OR. &
       DV%Z1 > ZF .OR. DV%Z2 < ZS) CYCLE DEVC_LOOP

   PY=>PROPERTY(DV%PROP_INDEX)

   I_VEL_SELECT: SELECT CASE(PY%I_VEL)

      CASE(1) I_VEL_SELECT

         I1 = MAX(0,   NINT( GINV(DV%X1-XS,1,NM)*RDXI   )-1)
         I2 = MIN(IBAR,NINT( GINV(DV%X2-XS,1,NM)*RDXI   )+1)
         J1 = MAX(0,   NINT( GINV(DV%Y1-YS,2,NM)*RDETA  )-1)
         J2 = MIN(JBAR,NINT( GINV(DV%Y2-YS,2,NM)*RDETA  )+1)
         K1 = MAX(0,   NINT( GINV(DV%Z1-ZS,3,NM)*RDZETA )-1)
         K2 = MIN(KBAR,NINT( GINV(DV%Z2-ZS,3,NM)*RDZETA )+1)

         DO K=K1,K2
            DO J=J1,J2
               DO I=I1,I2

                  IC1 = CELL_INDEX(I,J,K)
                  IC2 = CELL_INDEX(I+1,J,K)
                  IF (CELL(IC1)%SOLID .OR. CELL(IC2)%SOLID) CYCLE

                  IF ( X(I)<DV%X1 .OR.  X(I)>DV%X2) CYCLE ! Inefficient but simple
                  IF (YC(J)<DV%Y1 .OR. YC(J)>DV%Y2) CYCLE
                  IF (ZC(K)<DV%Z1 .OR. ZC(K)>DV%Z2) CYCLE

                  DX0 =  X(I)-DV%X
                  DY0 = YC(J)-DV%Y
                  DZ0 = ZC(K)-DV%Z
                  VELP = PY%P0 + DX0*PY%PX(1) + 0.5_EB*(DX0*DX0*PY%PXX(1,1)+DX0*DY0*PY%PXX(1,2)+DX0*DZ0*PY%PXX(1,3)) &
                               + DY0*PY%PX(2) + 0.5_EB*(DY0*DX0*PY%PXX(2,1)+DY0*DY0*PY%PXX(2,2)+DY0*DZ0*PY%PXX(2,3)) &
                               + DZ0*PY%PX(3) + 0.5_EB*(DZ0*DX0*PY%PXX(3,1)+DZ0*DY0*PY%PXX(3,2)+DZ0*DZ0*PY%PXX(3,3))

                  FVX(I,J,K) = -RDXN(I)*(HP(I+1,J,K)-HP(I,J,K)) - (VELP-UU(I,J,K))/DT
               ENDDO
            ENDDO
         ENDDO

      CASE(2) I_VEL_SELECT

         I1 = MAX(0,   NINT( GINV(DV%X1-XS,1,NM)*RDXI   )-1)
         I2 = MIN(IBAR,NINT( GINV(DV%X2-XS,1,NM)*RDXI   )+1)
         J1 = MAX(0,   NINT( GINV(DV%Y1-YS,2,NM)*RDETA  )-1)
         J2 = MIN(JBAR,NINT( GINV(DV%Y2-YS,2,NM)*RDETA  )+1)
         K1 = MAX(0,   NINT( GINV(DV%Z1-ZS,3,NM)*RDZETA )-1)
         K2 = MIN(KBAR,NINT( GINV(DV%Z2-ZS,3,NM)*RDZETA )+1)

         DO K=K1,K2
            DO J=J1,J2
               DO I=I1,I2

                  IC1 = CELL_INDEX(I,J,K)
                  IC2 = CELL_INDEX(I,J+1,K)

                  IF (CELL(IC1)%SOLID .OR. CELL(IC2)%SOLID) CYCLE

                  IF (XC(I)<DV%X1 .OR. XC(I)>DV%X2) CYCLE
                  IF ( Y(J)<DV%Y1 .OR.  Y(J)>DV%Y2) CYCLE
                  IF (ZC(K)<DV%Z1 .OR. ZC(K)>DV%Z2) CYCLE

                  DX0 = XC(I)-DV%X
                  DY0 =  Y(J)-DV%Y
                  DZ0 = ZC(K)-DV%Z
                  VELP = PY%P0 + DX0*PY%PX(1) + 0.5_EB*(DX0*DX0*PY%PXX(1,1)+DX0*DY0*PY%PXX(1,2)+DX0*DZ0*PY%PXX(1,3)) &
                               + DY0*PY%PX(2) + 0.5_EB*(DY0*DX0*PY%PXX(2,1)+DY0*DY0*PY%PXX(2,2)+DY0*DZ0*PY%PXX(2,3)) &
                               + DZ0*PY%PX(3) + 0.5_EB*(DZ0*DX0*PY%PXX(3,1)+DZ0*DY0*PY%PXX(3,2)+DZ0*DZ0*PY%PXX(3,3))

                  FVY(I,J,K) = -RDYN(J)*(HP(I,J+1,K)-HP(I,J,K)) - (VELP-VV(I,J,K))/DT
               ENDDO
            ENDDO
         ENDDO

      CASE(3) I_VEL_SELECT

         I1 = MAX(0,   NINT( GINV(DV%X1-XS,1,NM)*RDXI   )-1)
         I2 = MIN(IBAR,NINT( GINV(DV%X2-XS,1,NM)*RDXI   )+1)
         J1 = MAX(0,   NINT( GINV(DV%Y1-YS,2,NM)*RDETA  )-1)
         J2 = MIN(JBAR,NINT( GINV(DV%Y2-YS,2,NM)*RDETA  )+1)
         K1 = MAX(0,   NINT( GINV(DV%Z1-ZS,3,NM)*RDZETA )-1)
         K2 = MIN(KBAR,NINT( GINV(DV%Z2-ZS,3,NM)*RDZETA )+1)

         DO K=K1,K2
            DO J=J1,J2
               DO I=I1,I2

                  IC1 = CELL_INDEX(I,J,K)
                  IC2 = CELL_INDEX(I,J,K+1)
                  IF (CELL(IC1)%SOLID .OR. CELL(IC2)%SOLID) CYCLE

                  IF (XC(I)<DV%X1 .OR. XC(I)>DV%X2) CYCLE
                  IF (YC(J)<DV%Y1 .OR. YC(J)>DV%Y2) CYCLE
                  IF ( Z(K)<DV%Z1 .OR.  Z(K)>DV%Z2) CYCLE

                  DX0 = XC(I)-DV%X
                  DY0 = YC(J)-DV%Y
                  DZ0 =  Z(K)-DV%Z
                  VELP = PY%P0 + DX0*PY%PX(1) + 0.5_EB*(DX0*DX0*PY%PXX(1,1)+DX0*DY0*PY%PXX(1,2)+DX0*DZ0*PY%PXX(1,3)) &
                               + DY0*PY%PX(2) + 0.5_EB*(DY0*DX0*PY%PXX(2,1)+DY0*DY0*PY%PXX(2,2)+DY0*DZ0*PY%PXX(2,3)) &
                               + DZ0*PY%PX(3) + 0.5_EB*(DZ0*DX0*PY%PXX(3,1)+DZ0*DY0*PY%PXX(3,2)+DZ0*DZ0*PY%PXX(3,3))

                  FVZ(I,J,K) = -RDZN(K)*(HP(I,J,K+1)-HP(I,J,K)) - (VELP-WW(I,J,K))/DT
               ENDDO
            ENDDO
         ENDDO

   END SELECT I_VEL_SELECT

ENDDO DEVC_LOOP

END SUBROUTINE PATCH_VELOCITY_FLUX

SUBROUTINE COMPUTE_VORT_STRESS_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
REAL(EB) :: L_DUDY,L_DVDX,L_DUDZ,L_DWDX,L_DVDZ,L_DWDY,L_MUX,L_MUY,L_MUZ
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO PRIVATE(II,JJ,KK,L_DUDY,L_DVDX,L_DUDZ,L_DWDX,L_DVDZ,L_DWDY,L_MUX,L_MUY,L_MUZ) &
!$OMP& SCHEDULE(STATIC) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         L_DUDY = RDYN(JJ)*(UU(II,JJ+1,KK)-UU(II,JJ,KK))
         L_DVDX = RDXN(II)*(VV(II+1,JJ,KK)-VV(II,JJ,KK))
         L_DUDZ = RDZN(KK)*(UU(II,JJ,KK+1)-UU(II,JJ,KK))
         L_DWDX = RDXN(II)*(WW(II+1,JJ,KK)-WW(II,JJ,KK))
         L_DVDZ = RDZN(KK)*(VV(II,JJ,KK+1)-VV(II,JJ,KK))
         L_DWDY = RDYN(JJ)*(WW(II,JJ+1,KK)-WW(II,JJ,KK))
         OMX(II,JJ,KK) = L_DWDY - L_DVDZ
         OMY(II,JJ,KK) = L_DUDZ - L_DWDX
         OMZ(II,JJ,KK) = L_DVDX - L_DUDY
         L_MUX = 0.25_EB*(MU(II,JJ+1,KK)+MU(II,JJ,KK)+MU(II,JJ,KK+1)+MU(II,JJ+1,KK+1))
         L_MUY = 0.25_EB*(MU(II+1,JJ,KK)+MU(II,JJ,KK)+MU(II,JJ,KK+1)+MU(II+1,JJ,KK+1))
         L_MUZ = 0.25_EB*(MU(II+1,JJ,KK)+MU(II,JJ,KK)+MU(II,JJ+1,KK)+MU(II+1,JJ+1,KK))
         TXY(II,JJ,KK) = L_MUZ*(L_DVDX + L_DUDY)
         TXZ(II,JJ,KK) = L_MUY*(L_DUDZ + L_DWDX)
         TYZ(II,JJ,KK) = L_MUX*(L_DVDZ + L_DWDY)
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE COMPUTE_VORT_STRESS_BOX

SUBROUTINE COMPUTE_FVX_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
REAL(EB) :: L_DVDY,L_DWDZ,L_WP,L_WM,L_VP,L_VM,L_WOMY,L_VOMZ,L_RRHO,L_DTXXDX,L_DTXYDY,L_DTXZDZ,L_VTRM
REAL(EB) :: L_TXX_STK(0:N_STK)
REAL(EB), ALLOCATABLE :: L_TXX_HEAP(:)
LOGICAL :: L_USE_HEAP
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
L_USE_HEAP = (I2 + 1 > N_STK)
!$OMP PARALLEL PRIVATE(II,JJ,KK,L_DVDY,L_DWDZ,L_WP,L_WM,L_VP,L_VM,L_WOMY,L_VOMZ,L_RRHO, &
!$OMP& L_DTXXDX,L_DTXYDY,L_DTXZDZ,L_VTRM,L_TXX_STK,L_TXX_HEAP) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
IF (L_USE_HEAP) THEN
   ALLOCATE(L_TXX_HEAP(I1:I2+1))
   !$OMP DO SCHEDULE(STATIC)
   DO KK=K1,K2
      DO JJ=J1,J2
         DO II=I1,I2+1
            L_DVDY = (VV(II,JJ,KK)-VV(II,JJ-1,KK))*RDY(JJ)
            L_DWDZ = (WW(II,JJ,KK)-WW(II,JJ,KK-1))*RDZ(KK)
            L_TXX_HEAP(II) = MU(II,JJ,KK)*( FOTH*DP(II,JJ,KK) - 2._EB*(L_DVDY+L_DWDZ) )
         ENDDO
         DO II=I1,I2
            L_WP     = WW(II,JJ,KK)   + WW(II+1,JJ,KK)
            L_WM     = WW(II,JJ,KK-1) + WW(II+1,JJ,KK-1)
            L_VP     = VV(II,JJ,KK)   + VV(II+1,JJ,KK)
            L_VM     = VV(II,JJ-1,KK) + VV(II+1,JJ-1,KK)
            L_WOMY   = L_WP*OMY(II,JJ,KK) + L_WM*OMY(II,JJ,KK-1)
            L_VOMZ   = L_VP*OMZ(II,JJ,KK) + L_VM*OMZ(II,JJ-1,KK)
            L_RRHO   = 2._EB/(RHOP(II,JJ,KK)+RHOP(II+1,JJ,KK))
            L_DTXXDX = RDXN(II)*(L_TXX_HEAP(II+1)-L_TXX_HEAP(II))
            L_DTXYDY = RDY(JJ) *(TXY(II,JJ,KK)-TXY(II,JJ-1,KK))
            L_DTXZDZ = RDZ(KK) *(TXZ(II,JJ,KK)-TXZ(II,JJ,KK-1))
            L_VTRM   = L_DTXXDX + L_DTXYDY + L_DTXZDZ
            FVX(II,JJ,KK) = 0.25_EB*(L_WOMY - L_VOMZ) - GX(II) + L_RRHO*(GX(II)*RHO_0(KK) - L_VTRM)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
   DEALLOCATE(L_TXX_HEAP)
ELSE
   !$OMP DO SCHEDULE(STATIC)
   DO KK=K1,K2
      DO JJ=J1,J2
         DO II=I1,I2+1
            L_DVDY = (VV(II,JJ,KK)-VV(II,JJ-1,KK))*RDY(JJ)
            L_DWDZ = (WW(II,JJ,KK)-WW(II,JJ,KK-1))*RDZ(KK)
            L_TXX_STK(II) = MU(II,JJ,KK)*( FOTH*DP(II,JJ,KK) - 2._EB*(L_DVDY+L_DWDZ) )
         ENDDO
         DO II=I1,I2
            L_WP     = WW(II,JJ,KK)   + WW(II+1,JJ,KK)
            L_WM     = WW(II,JJ,KK-1) + WW(II+1,JJ,KK-1)
            L_VP     = VV(II,JJ,KK)   + VV(II+1,JJ,KK)
            L_VM     = VV(II,JJ-1,KK) + VV(II+1,JJ-1,KK)
            L_WOMY   = L_WP*OMY(II,JJ,KK) + L_WM*OMY(II,JJ,KK-1)
            L_VOMZ   = L_VP*OMZ(II,JJ,KK) + L_VM*OMZ(II,JJ-1,KK)
            L_RRHO   = 2._EB/(RHOP(II,JJ,KK)+RHOP(II+1,JJ,KK))
            L_DTXXDX = RDXN(II)*(L_TXX_STK(II+1)-L_TXX_STK(II))
            L_DTXYDY = RDY(JJ) *(TXY(II,JJ,KK)-TXY(II,JJ-1,KK))
            L_DTXZDZ = RDZ(KK) *(TXZ(II,JJ,KK)-TXZ(II,JJ,KK-1))
            L_VTRM   = L_DTXXDX + L_DTXYDY + L_DTXZDZ
            FVX(II,JJ,KK) = 0.25_EB*(L_WOMY - L_VOMZ) - GX(II) + L_RRHO*(GX(II)*RHO_0(KK) - L_VTRM)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
ENDIF
!$OMP END PARALLEL
END SUBROUTINE COMPUTE_FVX_BOX

SUBROUTINE COMPUTE_FVY_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
REAL(EB) :: L_DUDX,L_DWDZ,L_UP,L_UM,L_WP,L_WM,L_WOMX,L_UOMZ,L_RRHO,L_DTXYDX,L_DTYYDY,L_DTYZDZ,L_VTRM
REAL(EB) :: L_TYY_M_STK(1:N_STK),L_TYY_P_STK(1:N_STK)
REAL(EB), ALLOCATABLE :: L_TYY_M_HEAP(:),L_TYY_P_HEAP(:)
LOGICAL :: L_USE_HEAP
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
L_USE_HEAP = (I2 > N_STK)
!$OMP PARALLEL PRIVATE(II,JJ,KK,L_DUDX,L_DWDZ,L_UP,L_UM,L_WP,L_WM,L_WOMX,L_UOMZ,L_RRHO, &
!$OMP& L_DTXYDX,L_DTYYDY,L_DTYZDZ,L_VTRM,L_TYY_M_STK,L_TYY_P_STK,L_TYY_M_HEAP,L_TYY_P_HEAP) &
!$OMP& IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
IF (L_USE_HEAP) THEN
   ALLOCATE(L_TYY_M_HEAP(I1:I2),L_TYY_P_HEAP(I1:I2))
   !$OMP DO SCHEDULE(STATIC)
   DO KK=K1,K2
      DO II=I1,I2
         L_DUDX = (UU(II,J1,KK)-UU(II-1,J1,KK))*RDX(II)
         L_DWDZ = (WW(II,J1,KK)-WW(II,J1,KK-1))*RDZ(KK)
         L_TYY_M_HEAP(II) = MU(II,J1,KK)*( FOTH*DP(II,J1,KK) - 2._EB*(L_DUDX+L_DWDZ) )
      ENDDO
      DO JJ=J1,J2
         DO II=I1,I2
            L_DUDX = (UU(II,JJ+1,KK)-UU(II-1,JJ+1,KK))*RDX(II)
            L_DWDZ = (WW(II,JJ+1,KK)-WW(II,JJ+1,KK-1))*RDZ(KK)
            L_TYY_P_HEAP(II) = MU(II,JJ+1,KK)*( FOTH*DP(II,JJ+1,KK) - 2._EB*(L_DUDX+L_DWDZ) )
         ENDDO
         DO II=I1,I2
            L_UP     = UU(II,JJ,KK)   + UU(II,JJ+1,KK)
            L_UM     = UU(II-1,JJ,KK) + UU(II-1,JJ+1,KK)
            L_WP     = WW(II,JJ,KK)   + WW(II,JJ+1,KK)
            L_WM     = WW(II,JJ,KK-1) + WW(II,JJ+1,KK-1)
            L_WOMX   = L_WP*OMX(II,JJ,KK) + L_WM*OMX(II,JJ,KK-1)
            L_UOMZ   = L_UP*OMZ(II,JJ,KK) + L_UM*OMZ(II-1,JJ,KK)
            L_RRHO   = 2._EB/(RHOP(II,JJ,KK)+RHOP(II,JJ+1,KK))
            L_DTXYDX = RDX(II) *(TXY(II,JJ,KK)-TXY(II-1,JJ,KK))
            L_DTYYDY = RDYN(JJ)*(L_TYY_P_HEAP(II)-L_TYY_M_HEAP(II))
            L_DTYZDZ = RDZ(KK) *(TYZ(II,JJ,KK)-TYZ(II,JJ,KK-1))
            L_VTRM   = L_DTXYDX + L_DTYYDY + L_DTYZDZ
            FVY(II,JJ,KK) = 0.25_EB*(L_UOMZ - L_WOMX) - GY(II) + L_RRHO*(GY(II)*RHO_0(KK) - L_VTRM)
            L_TYY_M_HEAP(II) = L_TYY_P_HEAP(II)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
   DEALLOCATE(L_TYY_M_HEAP,L_TYY_P_HEAP)
ELSE
   !$OMP DO SCHEDULE(STATIC)
   DO KK=K1,K2
      DO II=I1,I2
         L_DUDX = (UU(II,J1,KK)-UU(II-1,J1,KK))*RDX(II)
         L_DWDZ = (WW(II,J1,KK)-WW(II,J1,KK-1))*RDZ(KK)
         L_TYY_M_STK(II) = MU(II,J1,KK)*( FOTH*DP(II,J1,KK) - 2._EB*(L_DUDX+L_DWDZ) )
      ENDDO
      DO JJ=J1,J2
         DO II=I1,I2
            L_DUDX = (UU(II,JJ+1,KK)-UU(II-1,JJ+1,KK))*RDX(II)
            L_DWDZ = (WW(II,JJ+1,KK)-WW(II,JJ+1,KK-1))*RDZ(KK)
            L_TYY_P_STK(II) = MU(II,JJ+1,KK)*( FOTH*DP(II,JJ+1,KK) - 2._EB*(L_DUDX+L_DWDZ) )
         ENDDO
         DO II=I1,I2
            L_UP     = UU(II,JJ,KK)   + UU(II,JJ+1,KK)
            L_UM     = UU(II-1,JJ,KK) + UU(II-1,JJ+1,KK)
            L_WP     = WW(II,JJ,KK)   + WW(II,JJ+1,KK)
            L_WM     = WW(II,JJ,KK-1) + WW(II,JJ+1,KK-1)
            L_WOMX   = L_WP*OMX(II,JJ,KK) + L_WM*OMX(II,JJ,KK-1)
            L_UOMZ   = L_UP*OMZ(II,JJ,KK) + L_UM*OMZ(II-1,JJ,KK)
            L_RRHO   = 2._EB/(RHOP(II,JJ,KK)+RHOP(II,JJ+1,KK))
            L_DTXYDX = RDX(II) *(TXY(II,JJ,KK)-TXY(II-1,JJ,KK))
            L_DTYYDY = RDYN(JJ)*(L_TYY_P_STK(II)-L_TYY_M_STK(II))
            L_DTYZDZ = RDZ(KK) *(TYZ(II,JJ,KK)-TYZ(II,JJ,KK-1))
            L_VTRM   = L_DTXYDX + L_DTYYDY + L_DTYZDZ
            FVY(II,JJ,KK) = 0.25_EB*(L_UOMZ - L_WOMX) - GY(II) + L_RRHO*(GY(II)*RHO_0(KK) - L_VTRM)
            L_TYY_M_STK(II) = L_TYY_P_STK(II)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
ENDIF
!$OMP END PARALLEL
END SUBROUTINE COMPUTE_FVY_BOX

SUBROUTINE COMPUTE_FVZ_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
REAL(EB) :: L_DUDX,L_DVDY,L_UP,L_UM,L_VP,L_VM,L_UOMY,L_VOMX,L_RRHO,L_DTXZDX,L_DTYZDY,L_DTZZDZ,L_VTRM
REAL(EB) :: L_TZZ_M_STK(1:N_STK),L_TZZ_P_STK(1:N_STK)
REAL(EB), ALLOCATABLE :: L_TZZ_M_HEAP(:),L_TZZ_P_HEAP(:)
LOGICAL :: L_USE_HEAP
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
L_USE_HEAP = (I2 > N_STK)
!$OMP PARALLEL PRIVATE(II,JJ,KK,L_DUDX,L_DVDY,L_UP,L_UM,L_VP,L_VM,L_UOMY,L_VOMX,L_RRHO, &
!$OMP& L_DTXZDX,L_DTYZDY,L_DTZZDZ,L_VTRM,L_TZZ_M_STK,L_TZZ_P_STK,L_TZZ_M_HEAP,L_TZZ_P_HEAP) &
!$OMP& IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
IF (L_USE_HEAP) THEN
   ALLOCATE(L_TZZ_M_HEAP(I1:I2),L_TZZ_P_HEAP(I1:I2))
   !$OMP DO SCHEDULE(STATIC)
   DO JJ=J1,J2
      DO II=I1,I2
         L_DUDX = (UU(II,JJ,K1)-UU(II-1,JJ,K1))*RDX(II)
         L_DVDY = (VV(II,JJ,K1)-VV(II,JJ-1,K1))*RDY(JJ)
         L_TZZ_M_HEAP(II) = MU(II,JJ,K1)*( FOTH*DP(II,JJ,K1) - 2._EB*(L_DUDX+L_DVDY) )
      ENDDO
      DO KK=K1,K2
         DO II=I1,I2
            L_DUDX = (UU(II,JJ,KK+1)-UU(II-1,JJ,KK+1))*RDX(II)
            L_DVDY = (VV(II,JJ,KK+1)-VV(II,JJ-1,KK+1))*RDY(JJ)
            L_TZZ_P_HEAP(II) = MU(II,JJ,KK+1)*( FOTH*DP(II,JJ,KK+1) - 2._EB*(L_DUDX+L_DVDY) )
         ENDDO
         DO II=I1,I2
            L_UP     = UU(II,JJ,KK)   + UU(II,JJ,KK+1)
            L_UM     = UU(II-1,JJ,KK) + UU(II-1,JJ,KK+1)
            L_VP     = VV(II,JJ,KK)   + VV(II,JJ,KK+1)
            L_VM     = VV(II,JJ-1,KK) + VV(II,JJ-1,KK+1)
            L_UOMY   = L_UP*OMY(II,JJ,KK) + L_UM*OMY(II-1,JJ,KK)
            L_VOMX   = L_VP*OMX(II,JJ,KK) + L_VM*OMX(II,JJ-1,KK)
            L_RRHO   = 2._EB/(RHOP(II,JJ,KK)+RHOP(II,JJ,KK+1))
            L_DTXZDX = RDX(II) *(TXZ(II,JJ,KK)-TXZ(II-1,JJ,KK))
            L_DTYZDY = RDY(JJ) *(TYZ(II,JJ,KK)-TYZ(II,JJ-1,KK))
            L_DTZZDZ = RDZN(KK)*(L_TZZ_P_HEAP(II)-L_TZZ_M_HEAP(II))
            L_VTRM   = L_DTXZDX + L_DTYZDY + L_DTZZDZ
            FVZ(II,JJ,KK) = 0.25_EB*(L_VOMX - L_UOMY) - GZ(II) + L_RRHO*(GZ(II)*0.5_EB*(RHO_0(KK)+RHO_0(KK+1)) - L_VTRM)
            L_TZZ_M_HEAP(II) = L_TZZ_P_HEAP(II)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
   DEALLOCATE(L_TZZ_M_HEAP,L_TZZ_P_HEAP)
ELSE
   !$OMP DO SCHEDULE(STATIC)
   DO JJ=J1,J2
      DO II=I1,I2
         L_DUDX = (UU(II,JJ,K1)-UU(II-1,JJ,K1))*RDX(II)
         L_DVDY = (VV(II,JJ,K1)-VV(II,JJ-1,K1))*RDY(JJ)
         L_TZZ_M_STK(II) = MU(II,JJ,K1)*( FOTH*DP(II,JJ,K1) - 2._EB*(L_DUDX+L_DVDY) )
      ENDDO
      DO KK=K1,K2
         DO II=I1,I2
            L_DUDX = (UU(II,JJ,KK+1)-UU(II-1,JJ,KK+1))*RDX(II)
            L_DVDY = (VV(II,JJ,KK+1)-VV(II,JJ-1,KK+1))*RDY(JJ)
            L_TZZ_P_STK(II) = MU(II,JJ,KK+1)*( FOTH*DP(II,JJ,KK+1) - 2._EB*(L_DUDX+L_DVDY) )
         ENDDO
         DO II=I1,I2
            L_UP     = UU(II,JJ,KK)   + UU(II,JJ,KK+1)
            L_UM     = UU(II-1,JJ,KK) + UU(II-1,JJ,KK+1)
            L_VP     = VV(II,JJ,KK)   + VV(II,JJ,KK+1)
            L_VM     = VV(II,JJ-1,KK) + VV(II,JJ-1,KK+1)
            L_UOMY   = L_UP*OMY(II,JJ,KK) + L_UM*OMY(II-1,JJ,KK)
            L_VOMX   = L_VP*OMX(II,JJ,KK) + L_VM*OMX(II,JJ-1,KK)
            L_RRHO   = 2._EB/(RHOP(II,JJ,KK)+RHOP(II,JJ,KK+1))
            L_DTXZDX = RDX(II) *(TXZ(II,JJ,KK)-TXZ(II-1,JJ,KK))
            L_DTYZDY = RDY(JJ) *(TYZ(II,JJ,KK)-TYZ(II,JJ-1,KK))
            L_DTZZDZ = RDZN(KK)*(L_TZZ_P_STK(II)-L_TZZ_M_STK(II))
            L_VTRM   = L_DTXZDX + L_DTYZDY + L_DTZZDZ
            FVZ(II,JJ,KK) = 0.25_EB*(L_VOMX - L_UOMY) - GZ(II) + L_RRHO*(GZ(II)*0.5_EB*(RHO_0(KK)+RHO_0(KK+1)) - L_VTRM)
            L_TZZ_M_STK(II) = L_TZZ_P_STK(II)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
ENDIF
!$OMP END PARALLEL
END SUBROUTINE COMPUTE_FVZ_BOX

SUBROUTINE APPLY_EDGE_OVERRIDES_REGION(REG)
INTEGER, INTENT(IN) :: REG
INTEGER :: L_IC,II,JJ,KK,L_IEXP,L_IEXM,L_IEYP,L_IEYM,L_IEZP,L_IEZM
LOGICAL :: IN_INT,L_HAS_X,L_HAS_Y,L_HAS_Z
REAL(EB) :: L_UP,L_UM,L_VP,L_VM,L_WP,L_WM,L_RRHO
REAL(EB) :: L_OMXP,L_OMXM,L_OMYP,L_OMYM,L_OMZP,L_OMZM
REAL(EB) :: L_TXYP,L_TXYM,L_TXZP,L_TXZM,L_TYZP,L_TYZM
REAL(EB) :: L_D_WOMY,L_D_VOMZ,L_D_WOMX,L_D_UOMZ,L_D_UOMY,L_D_VOMX,L_D_VTRM
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(L_IC,II,JJ,KK,IN_INT,L_IEXP,L_IEXM,L_IEYP,L_IEYM,L_IEZP,L_IEZM, &
!$OMP& L_HAS_X,L_HAS_Y,L_HAS_Z,L_UP,L_UM,L_VP,L_VM,L_WP,L_WM,L_RRHO,L_OMXP,L_OMXM,L_OMYP,L_OMYM,L_OMZP,L_OMZM, &
!$OMP& L_TXYP,L_TXYM,L_TXZP,L_TXZM,L_TYZP,L_TYZM,L_D_WOMY,L_D_VOMZ,L_D_WOMX,L_D_UOMZ,L_D_UOMY,L_D_VOMX,L_D_VTRM) &
!$OMP& IF(CELL_COUNT(NM)>=16384)
DO L_IC=1,CELL_COUNT(NM)
   II = CELL(L_IC)%I
   JJ = CELL(L_IC)%J
   KK = CELL(L_IC)%K
   IF (II<0 .OR. II>IBAR .OR. JJ<0 .OR. JJ>JBAR .OR. KK<0 .OR. KK>KBAR) CYCLE
   IF (CELL_INDEX(II,JJ,KK)/=L_IC) CYCLE
   IN_INT = (II>=3 .AND. II<=IBAR-2 .AND. JJ>=3 .AND. JJ<=JBAR-2 .AND. KK>=3 .AND. KK<=KBAR-2)
   IF ((REG==1 .AND. IN_INT) .OR. (REG==2 .AND. .NOT.IN_INT)) CYCLE

   IF (JJ>=1 .AND. KK>=1) THEN
      L_IEYP = CELL(L_IC)%EDGE_INDEX(8)
      L_IEYM = CELL(L_IC)%EDGE_INDEX(6)
      L_IEZP = CELL(L_IC)%EDGE_INDEX(12)
      L_IEZM = CELL(L_IC)%EDGE_INDEX(10)
      L_HAS_X = .FALSE.
      L_OMYP = OMY(II,JJ,KK);   L_TXZP = TXZ(II,JJ,KK)
      L_OMYM = OMY(II,JJ,KK-1); L_TXZM = TXZ(II,JJ,KK-1)
      L_OMZP = OMZ(II,JJ,KK);   L_TXYP = TXY(II,JJ,KK)
      L_OMZM = OMZ(II,JJ-1,KK); L_TXYM = TXY(II,JJ-1,KK)
      IF (L_IEYP/=0) THEN
         IF (EDGE(L_IEYP)%OMEGA(-1)>-1.E5_EB) THEN
            L_OMYP = EDGE(L_IEYP)%OMEGA(-1); L_TXZP = EDGE(L_IEYP)%TAU(-1); L_HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEYM/=0) THEN
         IF (EDGE(L_IEYM)%OMEGA( 1)>-1.E5_EB) THEN
            L_OMYM = EDGE(L_IEYM)%OMEGA( 1); L_TXZM = EDGE(L_IEYM)%TAU( 1); L_HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEZP/=0) THEN
         IF (EDGE(L_IEZP)%OMEGA(-2)>-1.E5_EB) THEN
            L_OMZP = EDGE(L_IEZP)%OMEGA(-2); L_TXYP = EDGE(L_IEZP)%TAU(-2); L_HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEZM/=0) THEN
         IF (EDGE(L_IEZM)%OMEGA( 2)>-1.E5_EB) THEN
            L_OMZM = EDGE(L_IEZM)%OMEGA( 2); L_TXYM = EDGE(L_IEZM)%TAU( 2); L_HAS_X = .TRUE.
         ENDIF
      ENDIF
      IF (L_HAS_X) THEN
         L_WP = WW(II,JJ,KK)   + WW(II+1,JJ,KK)
         L_WM = WW(II,JJ,KK-1) + WW(II+1,JJ,KK-1)
         L_VP = VV(II,JJ,KK)   + VV(II+1,JJ,KK)
         L_VM = VV(II,JJ-1,KK) + VV(II+1,JJ-1,KK)
         L_D_WOMY = L_WP*(L_OMYP - OMY(II,JJ,KK)) + L_WM*(L_OMYM - OMY(II,JJ,KK-1))
         L_D_VOMZ = L_VP*(L_OMZP - OMZ(II,JJ,KK)) + L_VM*(L_OMZM - OMZ(II,JJ-1,KK))
         L_D_VTRM = RDY(JJ)*((L_TXYP - TXY(II,JJ,KK)) - (L_TXYM - TXY(II,JJ-1,KK))) + &
                    RDZ(KK)*((L_TXZP - TXZ(II,JJ,KK)) - (L_TXZM - TXZ(II,JJ,KK-1)))
         L_RRHO = 2._EB/(RHOP(II,JJ,KK)+RHOP(II+1,JJ,KK))
         FVX(II,JJ,KK) = FVX(II,JJ,KK) + 0.25_EB*(L_D_WOMY - L_D_VOMZ) - L_RRHO*L_D_VTRM
      ENDIF
   ENDIF

   IF (II>=1 .AND. KK>=1) THEN
      L_IEXP = CELL(L_IC)%EDGE_INDEX(4)
      L_IEXM = CELL(L_IC)%EDGE_INDEX(2)
      L_IEZP = CELL(L_IC)%EDGE_INDEX(12)
      L_IEZM = CELL(L_IC)%EDGE_INDEX(11)
      L_HAS_Y = .FALSE.
      L_OMXP = OMX(II,JJ,KK);   L_TYZP = TYZ(II,JJ,KK)
      L_OMXM = OMX(II,JJ,KK-1); L_TYZM = TYZ(II,JJ,KK-1)
      L_OMZP = OMZ(II,JJ,KK);   L_TXYP = TXY(II,JJ,KK)
      L_OMZM = OMZ(II-1,JJ,KK); L_TXYM = TXY(II-1,JJ,KK)
      IF (L_IEXP/=0) THEN
         IF (EDGE(L_IEXP)%OMEGA(-2)>-1.E5_EB) THEN
            L_OMXP = EDGE(L_IEXP)%OMEGA(-2); L_TYZP = EDGE(L_IEXP)%TAU(-2); L_HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEXM/=0) THEN
         IF (EDGE(L_IEXM)%OMEGA( 2)>-1.E5_EB) THEN
            L_OMXM = EDGE(L_IEXM)%OMEGA( 2); L_TYZM = EDGE(L_IEXM)%TAU( 2); L_HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEZP/=0) THEN
         IF (EDGE(L_IEZP)%OMEGA(-1)>-1.E5_EB) THEN
            L_OMZP = EDGE(L_IEZP)%OMEGA(-1); L_TXYP = EDGE(L_IEZP)%TAU(-1); L_HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEZM/=0) THEN
         IF (EDGE(L_IEZM)%OMEGA( 1)>-1.E5_EB) THEN
            L_OMZM = EDGE(L_IEZM)%OMEGA( 1); L_TXYM = EDGE(L_IEZM)%TAU( 1); L_HAS_Y = .TRUE.
         ENDIF
      ENDIF
      IF (L_HAS_Y) THEN
         L_UP = UU(II,JJ,KK)   + UU(II,JJ+1,KK)
         L_UM = UU(II-1,JJ,KK) + UU(II-1,JJ+1,KK)
         L_WP = WW(II,JJ,KK)   + WW(II,JJ+1,KK)
         L_WM = WW(II,JJ,KK-1) + WW(II,JJ+1,KK-1)
         L_D_WOMX = L_WP*(L_OMXP - OMX(II,JJ,KK)) + L_WM*(L_OMXM - OMX(II,JJ,KK-1))
         L_D_UOMZ = L_UP*(L_OMZP - OMZ(II,JJ,KK)) + L_UM*(L_OMZM - OMZ(II-1,JJ,KK))
         L_D_VTRM = RDX(II)*((L_TXYP - TXY(II,JJ,KK)) - (L_TXYM - TXY(II-1,JJ,KK))) + &
                    RDZ(KK)*((L_TYZP - TYZ(II,JJ,KK)) - (L_TYZM - TYZ(II,JJ,KK-1)))
         L_RRHO = 2._EB/(RHOP(II,JJ,KK)+RHOP(II,JJ+1,KK))
         FVY(II,JJ,KK) = FVY(II,JJ,KK) + 0.25_EB*(L_D_UOMZ - L_D_WOMX) - L_RRHO*L_D_VTRM
      ENDIF
   ENDIF

   IF (II>=1 .AND. JJ>=1) THEN
      L_IEXP = CELL(L_IC)%EDGE_INDEX(4)
      L_IEXM = CELL(L_IC)%EDGE_INDEX(3)
      L_IEYP = CELL(L_IC)%EDGE_INDEX(8)
      L_IEYM = CELL(L_IC)%EDGE_INDEX(7)
      L_HAS_Z = .FALSE.
      L_OMXP = OMX(II,JJ,KK);   L_TYZP = TYZ(II,JJ,KK)
      L_OMXM = OMX(II,JJ-1,KK); L_TYZM = TYZ(II,JJ-1,KK)
      L_OMYP = OMY(II,JJ,KK);   L_TXZP = TXZ(II,JJ,KK)
      L_OMYM = OMY(II-1,JJ,KK); L_TXZM = TXZ(II-1,JJ,KK)
      IF (L_IEXP/=0) THEN
         IF (EDGE(L_IEXP)%OMEGA(-1)>-1.E5_EB) THEN
            L_OMXP = EDGE(L_IEXP)%OMEGA(-1); L_TYZP = EDGE(L_IEXP)%TAU(-1); L_HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEXM/=0) THEN
         IF (EDGE(L_IEXM)%OMEGA( 1)>-1.E5_EB) THEN
            L_OMXM = EDGE(L_IEXM)%OMEGA( 1); L_TYZM = EDGE(L_IEXM)%TAU( 1); L_HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEYP/=0) THEN
         IF (EDGE(L_IEYP)%OMEGA(-2)>-1.E5_EB) THEN
            L_OMYP = EDGE(L_IEYP)%OMEGA(-2); L_TXZP = EDGE(L_IEYP)%TAU(-2); L_HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (L_IEYM/=0) THEN
         IF (EDGE(L_IEYM)%OMEGA( 2)>-1.E5_EB) THEN
            L_OMYM = EDGE(L_IEYM)%OMEGA( 2); L_TXZM = EDGE(L_IEYM)%TAU( 2); L_HAS_Z = .TRUE.
         ENDIF
      ENDIF
      IF (L_HAS_Z) THEN
         L_UP = UU(II,JJ,KK)   + UU(II,JJ,KK+1)
         L_UM = UU(II-1,JJ,KK) + UU(II-1,JJ,KK+1)
         L_VP = VV(II,JJ,KK)   + VV(II,JJ,KK+1)
         L_VM = VV(II,JJ-1,KK) + VV(II,JJ-1,KK+1)
         L_D_UOMY = L_UP*(L_OMYP - OMY(II,JJ,KK)) + L_UM*(L_OMYM - OMY(II-1,JJ,KK))
         L_D_VOMX = L_VP*(L_OMXP - OMX(II,JJ,KK)) + L_VM*(L_OMXM - OMX(II,JJ-1,KK))
         L_D_VTRM = RDX(II)*((L_TXZP - TXZ(II,JJ,KK)) - (L_TXZM - TXZ(II-1,JJ,KK))) + &
                    RDY(JJ)*((L_TYZP - TYZ(II,JJ,KK)) - (L_TYZM - TYZ(II,JJ-1,KK)))
         L_RRHO = 2._EB/(RHOP(II,JJ,KK)+RHOP(II,JJ,KK+1))
         FVZ(II,JJ,KK) = FVZ(II,JJ,KK) + 0.25_EB*(L_D_VOMX - L_D_UOMY) - L_RRHO*L_D_VTRM
      ENDIF
   ENDIF
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_EDGE_OVERRIDES_REGION

!> \brief P2 v2: Inject sub-grid momentum-conserving jet thrust for coarse-grid notional nozzles

SUBROUTINE NOTIONAL_NOZZLE_MOMENTUM_FLUX

INTEGER :: IW_N,IIG_N,JJG_N,KKG_N,IOR_N
REAL(EB) :: RHO_N,VOL_N,A_THRUST,U_LOC_N,U_EQ_N,A_CAP_N
TYPE(WALL_TYPE), POINTER :: WC_N
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC_N
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1_N
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2_N

DO IW_N=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC_N => WALL(IW_N)
   IF (WC_N%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE
   IF (.NOT.SURFACE(WC_N%SURF_INDEX)%NOTIONAL_NOZZLE) CYCLE
   B2_N => BOUNDARY_PROP2(WC_N%B2_INDEX)
   IF (B2_N%NOTIONAL_THRUST <= TWENTY_EPSILON_EB) CYCLE
   BC_N  => BOUNDARY_COORD(WC_N%BC_INDEX)
   B1_N  => BOUNDARY_PROP1(WC_N%B1_INDEX)
   IIG_N = BC_N%IIG ; JJG_N = BC_N%JJG ; KKG_N = BC_N%KKG ; IOR_N = BC_N%IOR
   VOL_N = DX(IIG_N)*DY(JJG_N)*DZ(KKG_N)
   ! Momentum-equivalent entrained-jet velocity across coarse vent cell: rho_a * U_eq^2 * A_cell = J_cell
   U_EQ_N = SQRT(B2_N%NOTIONAL_THRUST / MAX(TWENTY_EPSILON_EB, RHOA*MAX(B1_N%AREA,TWENTY_EPSILON_EB)))
   SELECT CASE(IOR_N)
      CASE( 1)
         IF (IIG_N < IBAR) THEN
            IF (.NOT.CELL(CELL_INDEX(IIG_N+1,JJG_N,KKG_N))%SOLID) THEN
               RHO_N    = MAX(RHOA, 0.5_EB*(RHOP(IIG_N,JJG_N,KKG_N)+RHOP(IIG_N+1,JJG_N,KKG_N)))
               U_LOC_N  = UU(IIG_N,JJG_N,KKG_N)
               A_THRUST = B2_N%NOTIONAL_THRUST / MAX(TWENTY_EPSILON_EB, RHO_N*VOL_N)
               A_CAP_N  = 0.25_EB*MAX(0._EB, U_EQ_N - U_LOC_N)/MAX(DT,1.E-6_EB)
               FVX(IIG_N,JJG_N,KKG_N) = FVX(IIG_N,JJG_N,KKG_N) - MIN(A_THRUST, A_CAP_N)
            ENDIF
         ENDIF
      CASE(-1)
         IF (IIG_N > 1) THEN
            IF (.NOT.CELL(CELL_INDEX(IIG_N-1,JJG_N,KKG_N))%SOLID) THEN
               RHO_N    = MAX(RHOA, 0.5_EB*(RHOP(IIG_N,JJG_N,KKG_N)+RHOP(IIG_N-1,JJG_N,KKG_N)))
               U_LOC_N  = -UU(IIG_N-1,JJG_N,KKG_N)
               A_THRUST = B2_N%NOTIONAL_THRUST / MAX(TWENTY_EPSILON_EB, RHO_N*VOL_N)
               A_CAP_N  = 0.25_EB*MAX(0._EB, U_EQ_N - U_LOC_N)/MAX(DT,1.E-6_EB)
               FVX(IIG_N-1,JJG_N,KKG_N) = FVX(IIG_N-1,JJG_N,KKG_N) + MIN(A_THRUST, A_CAP_N)
            ENDIF
         ENDIF
      CASE( 2)
         IF (JJG_N < JBAR .AND. .NOT.TWO_D) THEN
            IF (.NOT.CELL(CELL_INDEX(IIG_N,JJG_N+1,KKG_N))%SOLID) THEN
               RHO_N    = MAX(RHOA, 0.5_EB*(RHOP(IIG_N,JJG_N,KKG_N)+RHOP(IIG_N,JJG_N+1,KKG_N)))
               U_LOC_N  = VV(IIG_N,JJG_N,KKG_N)
               A_THRUST = B2_N%NOTIONAL_THRUST / MAX(TWENTY_EPSILON_EB, RHO_N*VOL_N)
               A_CAP_N  = 0.25_EB*MAX(0._EB, U_EQ_N - U_LOC_N)/MAX(DT,1.E-6_EB)
               FVY(IIG_N,JJG_N,KKG_N) = FVY(IIG_N,JJG_N,KKG_N) - MIN(A_THRUST, A_CAP_N)
            ENDIF
         ENDIF
      CASE(-2)
         IF (JJG_N > 1 .AND. .NOT.TWO_D) THEN
            IF (.NOT.CELL(CELL_INDEX(IIG_N,JJG_N-1,KKG_N))%SOLID) THEN
               RHO_N    = MAX(RHOA, 0.5_EB*(RHOP(IIG_N,JJG_N,KKG_N)+RHOP(IIG_N,JJG_N-1,KKG_N)))
               U_LOC_N  = -VV(IIG_N,JJG_N-1,KKG_N)
               A_THRUST = B2_N%NOTIONAL_THRUST / MAX(TWENTY_EPSILON_EB, RHO_N*VOL_N)
               A_CAP_N  = 0.25_EB*MAX(0._EB, U_EQ_N - U_LOC_N)/MAX(DT,1.E-6_EB)
               FVY(IIG_N,JJG_N-1,KKG_N) = FVY(IIG_N,JJG_N-1,KKG_N) + MIN(A_THRUST, A_CAP_N)
            ENDIF
         ENDIF
      CASE( 3)
         IF (KKG_N < KBAR) THEN
            IF (.NOT.CELL(CELL_INDEX(IIG_N,JJG_N,KKG_N+1))%SOLID) THEN
               RHO_N    = MAX(RHOA, 0.5_EB*(RHOP(IIG_N,JJG_N,KKG_N)+RHOP(IIG_N,JJG_N,KKG_N+1)))
               U_LOC_N  = WW(IIG_N,JJG_N,KKG_N)
               A_THRUST = B2_N%NOTIONAL_THRUST / MAX(TWENTY_EPSILON_EB, RHO_N*VOL_N)
               A_CAP_N  = 0.25_EB*MAX(0._EB, U_EQ_N - U_LOC_N)/MAX(DT,1.E-6_EB)
               FVZ(IIG_N,JJG_N,KKG_N) = FVZ(IIG_N,JJG_N,KKG_N) - MIN(A_THRUST, A_CAP_N)
            ENDIF
         ENDIF
      CASE(-3)
         IF (KKG_N > 1) THEN
            IF (.NOT.CELL(CELL_INDEX(IIG_N,JJG_N,KKG_N-1))%SOLID) THEN
               RHO_N    = MAX(RHOA, 0.5_EB*(RHOP(IIG_N,JJG_N,KKG_N)+RHOP(IIG_N,JJG_N,KKG_N-1)))
               U_LOC_N  = -WW(IIG_N,JJG_N,KKG_N-1)
               A_THRUST = B2_N%NOTIONAL_THRUST / MAX(TWENTY_EPSILON_EB, RHO_N*VOL_N)
               A_CAP_N  = 0.25_EB*MAX(0._EB, U_EQ_N - U_LOC_N)/MAX(DT,1.E-6_EB)
               FVZ(IIG_N,JJG_N,KKG_N-1) = FVZ(IIG_N,JJG_N,KKG_N-1) + MIN(A_THRUST, A_CAP_N)
            ENDIF
         ENDIF
   END SELECT
ENDDO

END SUBROUTINE NOTIONAL_NOZZLE_MOMENTUM_FLUX

END SUBROUTINE VELOCITY_FLUX


!> \brief Compute convective and diffusive terms of the momentum equations in 2-D cylindrical coordinates
!> \param T Current time (s)
!> \param NM Mesh number
!> \param APPLY_TO_ESTIMATED_VARIABLES Flag indicating whether to use estimated values of variables

SUBROUTINE VELOCITY_FLUX_CYLINDRICAL(T,NM,APPLY_TO_ESTIMATED_VARIABLES)

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP
REAL(EB) :: T,DMUDX
LOGICAL, INTENT(IN) :: APPLY_TO_ESTIMATED_VARIABLES
INTEGER :: I0
INTEGER, INTENT(IN) :: NM
REAL(EB) :: MUY,UP,UM,WP,WM,VTRM,DTXZDZ,DTXZDX,DUDX,DWDZ,DUDZ,DWDX,WOMY,UOMY,OMYP,OMYM,TXZP,TXZM, &
            AH,RRHO,GX,GZ,TXXP,TXXM,TZZP,TZZM,DTXXDX,DTZZDZ,T_NOW
INTEGER :: I,J,K,IEYP,IEYM,IC
REAL(EB), POINTER, DIMENSION(:,:,:) :: TXZ,OMY,UU,WW,RHOP,DP

T_NOW = CURRENT_TIME()

CALL POINT_TO_MESH(NM)

IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
   UU => US
   WW => WS
   DP => DS
   RHOP => RHOS
ELSE
   UU => U
   WW => W
   DP => D
   RHOP => RHO
ENDIF

TXZ => WORK2
OMY => WORK5

! Compute vorticity and stress tensor components

DO K=0,KBAR
   DO J=0,JBAR
      DO I=0,IBAR
         DUDZ = RDZN(K)*(UU(I,J,K+1)-UU(I,J,K))
         DWDX = RDXN(I)*(WW(I+1,J,K)-WW(I,J,K))
         OMY(I,J,K) = DUDZ - DWDX
         MUY = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I+1,J,K+1))
         TXZ(I,J,K) = MUY*(DUDZ + DWDX)
      ENDDO
   ENDDO
ENDDO

! Compute gravity components

GX  = 0._EB
GZ  = EVALUATE_RAMP(T,I_RAMP_GZ)*GVEC(3)

! Compute r-direction flux term FVX

IF (ABS(XS)<=TWENTY_EPSILON_EB) THEN
   I0 = 1
ELSE
   I0 = 0
ENDIF

J = 1

DO K= 1,KBAR
   DO I=I0,IBAR
      WP    = WW(I,J,K)   + WW(I+1,J,K)
      WM    = WW(I,J,K-1) + WW(I+1,J,K-1)
      OMYP  = OMY(I,J,K)
      OMYM  = OMY(I,J,K-1)
      TXZP  = TXZ(I,J,K)
      TXZM  = TXZ(I,J,K-1)
      IC    = CELL_INDEX(I,J,K)
      IEYP  = CELL(IC)%EDGE_INDEX(8)
      IEYM  = CELL(IC)%EDGE_INDEX(6)
      IF (EDGE(IEYP)%OMEGA(-1)>-1.E5_EB) THEN
         OMYP = EDGE(IEYP)%OMEGA(-1)
         TXZP = EDGE(IEYP)%TAU(-1)
      ENDIF
      IF (EDGE(IEYM)%OMEGA( 1)>-1.E5_EB) THEN
         OMYM = EDGE(IEYM)%OMEGA( 1)
         TXZM = EDGE(IEYM)%TAU( 1)
      ENDIF
      WOMY  = WP*OMYP + WM*OMYM
      RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
      AH    = RHO_0(K)*RRHO - 1._EB
      DWDZ  = (WW(I+1,J,K)-WW(I+1,J,K-1))*RDZ(K)
      TXXP  = MU(I+1,J,K)*( FOTH*DP(I+1,J,K) - 2._EB*DWDZ )
      DWDZ  = (WW(I,J,K)-WW(I,J,K-1))*RDZ(K)
      TXXM  = MU(I,J,K)  *( FOTH*DP(I,J,K) -2._EB*DWDZ )
      DTXXDX= RDXN(I)*(TXXP-TXXM)
      DTXZDZ= RDZ(K) *(TXZP-TXZM)
      DMUDX = (MU(I+1,J,K)-MU(I,J,K))*RDXN(I)
      VTRM  = RRHO*( DTXXDX + DTXZDZ - 2._EB*UU(I,J,K)*DMUDX/R(I) )
      FVX(I,J,K) = 0.25_EB*WOMY + GX*AH - VTRM
   ENDDO
ENDDO

! Compute z-direction flux term FVZ

DO K=0,KBAR
   DO I=1,IBAR
      UP    = UU(I,J,K)   + UU(I,J,K+1)
      UM    = UU(I-1,J,K) + UU(I-1,J,K+1)
      OMYP  = OMY(I,J,K)
      OMYM  = OMY(I-1,J,K)
      TXZP  = TXZ(I,J,K)
      TXZM  = TXZ(I-1,J,K)
      IC    = CELL_INDEX(I,J,K)
      IEYP  = CELL(IC)%EDGE_INDEX(8)
      IEYM  = CELL(IC)%EDGE_INDEX(7)
      IF (EDGE(IEYP)%OMEGA(-2)>-1.E5_EB) THEN
         OMYP = EDGE(IEYP)%OMEGA(-2)
         TXZP = EDGE(IEYP)%TAU(-2)
      ENDIF
      IF (EDGE(IEYM)%OMEGA( 2)>-1.E5_EB) THEN
         OMYM = EDGE(IEYM)%OMEGA( 2)
         TXZM = EDGE(IEYM)%TAU( 2)
      ENDIF
      UOMY  = UP*OMYP + UM*OMYM
      RRHO  = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
      AH    = 0.5_EB*(RHO_0(K)+RHO_0(K+1))*RRHO - 1._EB
      DUDX  = (R(I)*UU(I,J,K+1)-R(I-1)*UU(I-1,J,K+1))*RDX(I)*RRN(I)
      TZZP  = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*DUDX )
      DUDX  = (R(I)*UU(I,J,K)-R(I-1)*UU(I-1,J,K))*RDX(I)*RRN(I)
      TZZM  = MU(I,J,K)  *( FOTH*DP(I,J,K)   - 2._EB*DUDX )
      DTXZDX= RDX(I) *(R(I)*TXZP-R(I-1)*TXZM)*RRN(I)
      DTZZDZ= RDZN(K)*(     TZZP       -TZZM)
      VTRM  = RRHO*(DTXZDX + DTZZDZ)
      FVZ(I,J,K) = -0.25_EB*UOMY + GZ*AH - VTRM
   ENDDO
ENDDO

T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW

END SUBROUTINE VELOCITY_FLUX_CYLINDRICAL


!> \brief Set momentum fluxes inside and on the surface of solid obstructions to maintain user-specified flux
!> \param DT Time step (s)
!> \param NM Mesh number

SUBROUTINE NO_FLUX(DT,NM)

USE FDS_ACCEL, ONLY: FDS_ACCEL_MESH_USES_ULMAT_FFT

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: DT
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP,OM_HP
REAL(EB) :: RFODT,H_OTHER,DUUDT,DVVDT,DWWDT,UN,T_NOW,DHFCT,DHFCT_BASE
INTEGER  :: IC2,IC1,N,I,J,K,IW,II,JJ,KK,IOR,N_INT_CELLS,IIO,JJO,KKO,NOM
LOGICAL  :: USE_GLMAT_DHFCT
TYPE(OBSTRUCTION_TYPE), POINTER :: OB
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

IF (SOLID_PHASE_ONLY .OR. FREEZE_VELOCITY) RETURN

T_NOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

RFODT = RELAXATION_FACTOR/DT

IF (PREDICTOR) THEN
   HP => H
ELSE
   HP => HS
ENDIF

! Fill in exterior cells of mesh NM with values of HP from mesh NOM

DO IW=1,N_EXTERNAL_WALL_CELLS
   EWC=>EXTERNAL_WALL(IW)
   NOM =EWC%NOM
   IF (NOM==0) CYCLE
   WC=>WALL(IW)
   IF (PREDICTOR) THEN
      OM_HP=>OMESH(NOM)%H
   ELSE
      OM_HP=>OMESH(NOM)%HS
   ENDIF
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   II = BC%II
   JJ = BC%JJ
   KK = BC%KK
   IF (EWC%IIO_MIN==EWC%IIO_MAX .AND. EWC%JJO_MIN==EWC%JJO_MAX .AND. EWC%KKO_MIN==EWC%KKO_MAX) THEN
      HP(II,JJ,KK) = OM_HP(EWC%IIO_MIN,EWC%JJO_MIN,EWC%KKO_MIN)
   ELSE
      H_OTHER = 0._EB
      DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
         DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
            DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
               H_OTHER = H_OTHER + OM_HP(IIO,JJO,KKO)
            ENDDO
         ENDDO
      ENDDO
      N_INT_CELLS = (EWC%IIO_MAX-EWC%IIO_MIN+1) * (EWC%JJO_MAX-EWC%JJO_MIN+1) * (EWC%KKO_MAX-EWC%KKO_MIN+1)
      HP(II,JJ,KK) = H_OTHER/REAL(N_INT_CELLS,EB)
   ENDIF
ENDDO

! Set FVX, FVY and FVZ to drive velocity components at solid boundaries within obstructions towards zero

IF (PREDICTOR) THEN
   OBST_LOOP_P: DO N=1,N_OBST
      OB=>OBSTRUCTION(N)
      DO K=OB%K1+1,OB%K2
         DO J=OB%J1+1,OB%J2
            DO I=OB%I1  ,OB%I2
               IC1 = CELL_INDEX(I,J,K)
               IC2 = CELL_INDEX(I+1,J,K)
               IF (CELL(IC1)%SOLID .AND. CELL(IC2)%SOLID) THEN
                  DUUDT = -RFODT*U(I,J,K)
                  FVX(I,J,K) = -RDXN(I)*(HP(I+1,J,K)-HP(I,J,K)) - DUUDT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
      DO K=OB%K1+1,OB%K2
         DO J=OB%J1  ,OB%J2
            DO I=OB%I1+1,OB%I2
               IC1 = CELL_INDEX(I,J,K)
               IC2 = CELL_INDEX(I,J+1,K)
               IF (CELL(IC1)%SOLID .AND. CELL(IC2)%SOLID) THEN
                  DVVDT = -RFODT*V(I,J,K)
                  FVY(I,J,K) = -RDYN(J)*(HP(I,J+1,K)-HP(I,J,K)) - DVVDT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
      DO K=OB%K1  ,OB%K2
         DO J=OB%J1+1,OB%J2
            DO I=OB%I1+1,OB%I2
               IC1 = CELL_INDEX(I,J,K)
               IC2 = CELL_INDEX(I,J,K+1)
               IF (CELL(IC1)%SOLID .AND. CELL(IC2)%SOLID) THEN
                  DWWDT = -RFODT*W(I,J,K)
                  FVZ(I,J,K) = -RDZN(K)*(HP(I,J,K+1)-HP(I,J,K)) - DWWDT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
   ENDDO OBST_LOOP_P
ELSE
   OBST_LOOP_C: DO N=1,N_OBST
      OB=>OBSTRUCTION(N)
      DO K=OB%K1+1,OB%K2
         DO J=OB%J1+1,OB%J2
            DO I=OB%I1  ,OB%I2
               IC1 = CELL_INDEX(I,J,K)
               IC2 = CELL_INDEX(I+1,J,K)
               IF (CELL(IC1)%SOLID .AND. CELL(IC2)%SOLID) THEN
                  DUUDT = -RFODT*(U(I,J,K)+US(I,J,K))
                  FVX(I,J,K) = -RDXN(I)*(HP(I+1,J,K)-HP(I,J,K)) - DUUDT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
      DO K=OB%K1+1,OB%K2
         DO J=OB%J1  ,OB%J2
            DO I=OB%I1+1,OB%I2
               IC1 = CELL_INDEX(I,J,K)
               IC2 = CELL_INDEX(I,J+1,K)
               IF (CELL(IC1)%SOLID .AND. CELL(IC2)%SOLID) THEN
                  DVVDT = -RFODT*(V(I,J,K)+VS(I,J,K))
                  FVY(I,J,K) = -RDYN(J)*(HP(I,J+1,K)-HP(I,J,K)) - DVVDT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
      DO K=OB%K1  ,OB%K2
         DO J=OB%J1+1,OB%J2
            DO I=OB%I1+1,OB%I2
               IC1 = CELL_INDEX(I,J,K)
               IC2 = CELL_INDEX(I,J,K+1)
               IF (CELL(IC1)%SOLID .AND. CELL(IC2)%SOLID) THEN
                  DWWDT = -RFODT*(W(I,J,K)+WS(I,J,K))
                  FVZ(I,J,K) = -RDZN(K)*(HP(I,J,K+1)-HP(I,J,K)) - DWWDT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
   ENDDO OBST_LOOP_C
ENDIF

! Hoist mesh-constant DHFCT outside WALL_LOOP
DHFCT_BASE = 1._EB
USE_GLMAT_DHFCT = .FALSE.
SELECT CASE(PRES_FLAG)
   CASE(UGLMAT_FLAG); DHFCT_BASE = 0._EB
   CASE(ULMAT_FLAG);  IF (.NOT.FDS_ACCEL_MESH_USES_ULMAT_FFT(NM)) DHFCT_BASE = 0._EB
   CASE(GLMAT_FLAG);  USE_GLMAT_DHFCT = .TRUE.
END SELECT

! Set FVX, FVY and FVZ to drive the normal velocity at solid boundaries towards the specified value (U_NORMAL or U_NORMAL_S)

WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS

   WC => WALL(IW)

   IF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY .OR. WC%BOUNDARY_TYPE==OPEN_BOUNDARY) CYCLE WALL_LOOP

   IF (IW<=N_EXTERNAL_WALL_CELLS) THEN
      NOM = EXTERNAL_WALL(IW)%NOM
   ELSE
      NOM = 0
   ENDIF

   IF (IW>N_EXTERNAL_WALL_CELLS .AND. WC%BOUNDARY_TYPE==NULL_BOUNDARY .AND. NOM==0) CYCLE WALL_LOOP

   BC => BOUNDARY_COORD(WC%BC_INDEX)
   II  = BC%II
   JJ  = BC%JJ
   KK  = BC%KK
   IOR = BC%IOR

   IF (USE_GLMAT_DHFCT .AND. IW<=N_EXTERNAL_WALL_CELLS) THEN
      DHFCT = 0._EB
   ELSE
      DHFCT = DHFCT_BASE
   ENDIF

   IF (NOM/=0 .OR. WC%BOUNDARY_TYPE==SOLID_BOUNDARY .OR. WC%BOUNDARY_TYPE==NULL_BOUNDARY) THEN
      B1 => BOUNDARY_PROP1(WC%B1_INDEX)
      IF (PREDICTOR) THEN
         UN = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL_S
      ELSE
         UN = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL
      ENDIF
      SELECT CASE(IOR)
         CASE( 1)
            IF (PREDICTOR) THEN
               DUUDT = RFODT*(UN-U(II,JJ,KK))
            ELSE
               DUUDT = 2._EB*RFODT*(UN-0.5_EB*(U(II,JJ,KK)+US(II,JJ,KK)) )
            ENDIF
            FVX(II,JJ,KK) = -RDXN(II)*(HP(II+1,JJ,KK)-HP(II,JJ,KK))*DHFCT - DUUDT
         CASE(-1)
            IF (PREDICTOR) THEN
               DUUDT = RFODT*(UN-U(II-1,JJ,KK))
            ELSE
               DUUDT = 2._EB*RFODT*(UN-0.5_EB*(U(II-1,JJ,KK)+US(II-1,JJ,KK)) )
            ENDIF
            FVX(II-1,JJ,KK) = -RDXN(II-1)*(HP(II,JJ,KK)-HP(II-1,JJ,KK))*DHFCT - DUUDT
         CASE( 2)
            IF (PREDICTOR) THEN
               DVVDT = RFODT*(UN-V(II,JJ,KK))
            ELSE
               DVVDT = 2._EB*RFODT*(UN-0.5_EB*(V(II,JJ,KK)+VS(II,JJ,KK)) )
            ENDIF
            FVY(II,JJ,KK) = -RDYN(JJ)*(HP(II,JJ+1,KK)-HP(II,JJ,KK))*DHFCT - DVVDT
         CASE(-2)
            IF (PREDICTOR) THEN
               DVVDT = RFODT*(UN-V(II,JJ-1,KK))
            ELSE
               DVVDT = 2._EB*RFODT*(UN-0.5_EB*(V(II,JJ-1,KK)+VS(II,JJ-1,KK)) )
            ENDIF
            FVY(II,JJ-1,KK) = -RDYN(JJ-1)*(HP(II,JJ,KK)-HP(II,JJ-1,KK))*DHFCT - DVVDT
         CASE( 3)
            IF (PREDICTOR) THEN
               DWWDT = RFODT*(UN-W(II,JJ,KK))
            ELSE
               DWWDT = 2._EB*RFODT*(UN-0.5_EB*(W(II,JJ,KK)+WS(II,JJ,KK)) )
            ENDIF
            FVZ(II,JJ,KK) = -RDZN(KK)*(HP(II,JJ,KK+1)-HP(II,JJ,KK))*DHFCT - DWWDT
         CASE(-3)
            IF (PREDICTOR) THEN
               DWWDT = RFODT*(UN-W(II,JJ,KK-1))
            ELSE
               DWWDT = 2._EB*RFODT*(UN-0.5_EB*(W(II,JJ,KK-1)+WS(II,JJ,KK-1)) )
            ENDIF
            FVZ(II,JJ,KK-1) = -RDZN(KK-1)*(HP(II,JJ,KK)-HP(II,JJ,KK-1))*DHFCT - DWWDT
      END SELECT
   ENDIF

   IF (WC%BOUNDARY_TYPE==MIRROR_BOUNDARY) THEN
      SELECT CASE(IOR)
         CASE( 1)
            FVX(II  ,JJ,KK) = 0._EB
         CASE(-1)
            FVX(II-1,JJ,KK) = 0._EB
         CASE( 2)
            FVY(II  ,JJ,KK) = 0._EB
         CASE(-2)
            FVY(II,JJ-1,KK) = 0._EB
         CASE( 3)
            FVZ(II  ,JJ,KK) = 0._EB
         CASE(-3)
            FVZ(II,JJ,KK-1) = 0._EB
      END SELECT
   ENDIF

ENDDO WALL_LOOP

T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW

END SUBROUTINE NO_FLUX


!> \brief Estimate the velocity components at the next time step
!> \param T Current time (s)
!> \param DT Time step (s)
!> \param DT_NEW New time step (if necessary)
!> \param NM Mesh number

SUBROUTINE VELOCITY_PREDICTOR(T,DT,DT_NEW,NM,COMPUTE_REGION)

USE TURBULENCE, ONLY: COMPRESSION_WAVE
USE MANUFACTURED_SOLUTIONS, ONLY: UF_MMS,WF_MMS,VD2D_MMS_U,VD2D_MMS_V
USE CC_SCALARS, ONLY : CC_PROJECT_VELOCITY
USE FDS_ACCEL, ONLY : FDS_ACCEL_MESH_USES_ULMAT_FFT
USE APPLE_GPU, ONLY : APPLE_VELO_PREDICTOR_3D

REAL(EB) :: T_NOW,XHAT,ZHAT
INTEGER  :: I,J,K,REGION
INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
REAL(EB) :: DT_NEW(NMESHES)
INTEGER, INTENT(IN), OPTIONAL :: COMPUTE_REGION
LOGICAL :: GPU_PRED_DONE

IF (SOLID_PHASE_ONLY) RETURN
REGION = 0
IF (PRESENT(COMPUTE_REGION)) REGION = COMPUTE_REGION

IF (PERIODIC_TEST==4) THEN
   IF (REGION==2) RETURN
   CALL COMPRESSION_WAVE(NM,T,4)
   CALL CHECK_STABILITY(DT,DT_NEW,T,NM)
   RETURN
ENDIF

T_NOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (REGION==1 .AND. .NOT.FREEZE_VELOCITY) THEN
   CALL APPLY_PRED_U_BOX(0, IBAR,   1, JBAR,   1,      2)
   CALL APPLY_PRED_U_BOX(0, IBAR,   1, JBAR,   KBAR-1, KBAR)
   CALL APPLY_PRED_U_BOX(0, IBAR,   1, 2,      3,      KBAR-2)
   CALL APPLY_PRED_U_BOX(0, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_PRED_U_BOX(0, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_PRED_U_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   CALL APPLY_PRED_V_BOX(1, IBAR,   0, JBAR,   1,      2)
   CALL APPLY_PRED_V_BOX(1, IBAR,   0, JBAR,   KBAR-1, KBAR)
   CALL APPLY_PRED_V_BOX(1, IBAR,   0, 2,      3,      KBAR-2)
   CALL APPLY_PRED_V_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_PRED_V_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_PRED_V_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   CALL APPLY_PRED_W_BOX(1, IBAR,   1, JBAR,   0,      2)
   CALL APPLY_PRED_W_BOX(1, IBAR,   1, JBAR,   KBAR-1, KBAR)
   CALL APPLY_PRED_W_BOX(1, IBAR,   1, 2,      3,      KBAR-2)
   CALL APPLY_PRED_W_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_PRED_W_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_PRED_W_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
   RETURN
ELSEIF (REGION==2 .AND. .NOT.FREEZE_VELOCITY) THEN
   !$OMP PARALLEL PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            US(I,J,K) = U(I,J,K) - DT*( FVX(I,J,K) + RDXN(I)*(H(I+1,J,K)-H(I,J,K)) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            VS(I,J,K) = V(I,J,K) - DT*( FVY(I,J,K) + RDYN(J)*(H(I,J+1,K)-H(I,J,K)) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            WS(I,J,K) = W(I,J,K) - DT*( FVZ(I,J,K) + RDZN(K)*(H(I,J,K+1)-H(I,J,K)) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   !$OMP END PARALLEL

   T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
   CALL CHECK_STABILITY(DT,DT_NEW,T,NM)
   IF (DT_NEW(NM)<DT_INITIAL*LIMITING_DT_RATIO .AND. (T+DT_NEW(NM)<(T_END-TWENTY_EPSILON_EB))) STOP_STATUS = INSTABILITY_STOP
   RETURN
ENDIF

FREEZE_VELOCITY_IF: IF (FREEZE_VELOCITY) THEN
   US = U
   VS = V
   WS = W
ELSE FREEZE_VELOCITY_IF

   GPU_PRED_DONE = APPLE_VELO_PREDICTOR_3D(NM, DT)
   IF (.NOT. GPU_PRED_DONE) THEN
   !$OMP PARALLEL PRIVATE(I,J,K)

   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=0,IBAR
            US(I,J,K) = U(I,J,K) - DT*( FVX(I,J,K) + RDXN(I)*(H(I+1,J,K)-H(I,J,K)) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=0,JBAR
         DO I=1,IBAR
            VS(I,J,K) = V(I,J,K) - DT*( FVY(I,J,K) + RDYN(J)*(H(I,J+1,K)-H(I,J,K)) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   !$OMP DO SCHEDULE(STATIC)
   DO K=0,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            WS(I,J,K) = W(I,J,K) - DT*( FVZ(I,J,K) + RDZN(K)*(H(I,J,K+1)-H(I,J,K)) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   !$OMP END PARALLEL
   ENDIF

   IF (CC_IBM) THEN
      T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
      CALL CC_PROJECT_VELOCITY(NM,DT,STORE_FLG=.FALSE.)
      T_NOW=CURRENT_TIME()
   ENDIF
   SELECT CASE(PRES_FLAG)
      CASE(GLMAT_FLAG,UGLMAT_FLAG); CALL WALL_VELOCITY_NO_GRADH(DT,.FALSE.)
      CASE(ULMAT_FLAG); IF (.NOT.FDS_ACCEL_MESH_USES_ULMAT_FFT(NM)) CALL WALL_VELOCITY_NO_GRADH(DT,.FALSE.)
   END SELECT

ENDIF FREEZE_VELOCITY_IF

! Manufactured solution (debug)

IF (PERIODIC_TEST==7 .AND. .FALSE.) THEN
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=0,IBAR
            XHAT =  X(I) - UF_MMS*(T)
            ZHAT = ZC(K) - WF_MMS*(T)
            US(I,J,K) = VD2D_MMS_U(XHAT,ZHAT,T)
         ENDDO
      ENDDO
   ENDDO
   DO K=0,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            XHAT = XC(I) - UF_MMS*(T)
            ZHAT =  Z(K) - WF_MMS*(T)
            WS(I,J,K) = VD2D_MMS_V(XHAT,ZHAT,T)
         ENDDO
      ENDDO
   ENDDO
ENDIF

T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW

! Check the stability criteria, and if the time step is too small, send back a signal to kill the job

CALL CHECK_STABILITY(DT,DT_NEW,T,NM)

IF (DT_NEW(NM)<DT_INITIAL*LIMITING_DT_RATIO .AND. (T+DT_NEW(NM)<(T_END-TWENTY_EPSILON_EB))) STOP_STATUS = INSTABILITY_STOP

CONTAINS

SUBROUTINE APPLY_PRED_U_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         US(II,JJ,KK) = U(II,JJ,KK) - DT*( FVX(II,JJ,KK) + RDXN(II)*(H(II+1,JJ,KK)-H(II,JJ,KK)) )
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_PRED_U_BOX

SUBROUTINE APPLY_PRED_V_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         VS(II,JJ,KK) = V(II,JJ,KK) - DT*( FVY(II,JJ,KK) + RDYN(JJ)*(H(II,JJ+1,KK)-H(II,JJ,KK)) )
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_PRED_V_BOX

SUBROUTINE APPLY_PRED_W_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         WS(II,JJ,KK) = W(II,JJ,KK) - DT*( FVZ(II,JJ,KK) + RDZN(KK)*(H(II,JJ,KK+1)-H(II,JJ,KK)) )
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_PRED_W_BOX

END SUBROUTINE VELOCITY_PREDICTOR


!> \brief Correct the velocity components at the next time step
!> \param T Current time (s)
!> \param DT Time step (s)
!> \param NM Mesh number

SUBROUTINE VELOCITY_CORRECTOR(T,DT,NM,COMPUTE_REGION)

USE TURBULENCE, ONLY: COMPRESSION_WAVE
USE MANUFACTURED_SOLUTIONS, ONLY: UF_MMS,WF_MMS,VD2D_MMS_U,VD2D_MMS_V
USE CC_SCALARS, ONLY : CC_PROJECT_VELOCITY
USE FDS_ACCEL, ONLY : FDS_ACCEL_MESH_USES_ULMAT_FFT
USE APPLE_GPU, ONLY : APPLE_VELO_CORRECTOR_3D

REAL(EB) :: T_NOW,XHAT,ZHAT
INTEGER  :: I,J,K,REGION
INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
INTEGER, INTENT(IN), OPTIONAL :: COMPUTE_REGION
LOGICAL :: GPU_CORR_DONE

IF (SOLID_PHASE_ONLY) RETURN
REGION = 0
IF (PRESENT(COMPUTE_REGION)) REGION = COMPUTE_REGION

IF (PERIODIC_TEST==4) THEN
   IF (REGION==2) RETURN
   CALL COMPRESSION_WAVE(NM,T,4)
   RETURN
ENDIF

T_NOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (REGION==1 .AND. .NOT.FREEZE_VELOCITY) THEN
   CALL APPLY_CORR_U_BOX(0, IBAR,   1, JBAR,   1,      2)
   CALL APPLY_CORR_U_BOX(0, IBAR,   1, JBAR,   KBAR-1, KBAR)
   CALL APPLY_CORR_U_BOX(0, IBAR,   1, 2,      3,      KBAR-2)
   CALL APPLY_CORR_U_BOX(0, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_CORR_U_BOX(0, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_CORR_U_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   CALL APPLY_CORR_V_BOX(1, IBAR,   0, JBAR,   1,      2)
   CALL APPLY_CORR_V_BOX(1, IBAR,   0, JBAR,   KBAR-1, KBAR)
   CALL APPLY_CORR_V_BOX(1, IBAR,   0, 2,      3,      KBAR-2)
   CALL APPLY_CORR_V_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_CORR_V_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_CORR_V_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   CALL APPLY_CORR_W_BOX(1, IBAR,   1, JBAR,   0,      2)
   CALL APPLY_CORR_W_BOX(1, IBAR,   1, JBAR,   KBAR-1, KBAR)
   CALL APPLY_CORR_W_BOX(1, IBAR,   1, 2,      3,      KBAR-2)
   CALL APPLY_CORR_W_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_CORR_W_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_CORR_W_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
   RETURN
ELSEIF (REGION==2 .AND. .NOT.FREEZE_VELOCITY) THEN
   !$OMP PARALLEL PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            U(I,J,K) = 0.5_EB*( U(I,J,K) + US(I,J,K) - DT*(FVX(I,J,K) + RDXN(I)*(HS(I+1,J,K)-HS(I,J,K))) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            V(I,J,K) = 0.5_EB*( V(I,J,K) + VS(I,J,K) - DT*(FVY(I,J,K) + RDYN(J)*(HS(I,J+1,K)-HS(I,J,K))) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            W(I,J,K) = 0.5_EB*( W(I,J,K) + WS(I,J,K) - DT*(FVZ(I,J,K) + RDZN(K)*(HS(I,J,K+1)-HS(I,J,K))) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   !$OMP END PARALLEL

   T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
   RETURN
ENDIF

FREEZE_VELOCITY_IF: IF (FREEZE_VELOCITY) THEN
   U = US
   V = VS
   W = WS
ELSE FREEZE_VELOCITY_IF

   IF (CC_IBM) THEN
      T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
      CALL CC_PROJECT_VELOCITY(NM,DT,.TRUE.)
      T_NOW=CURRENT_TIME()
   ENDIF
   SELECT CASE(PRES_FLAG)
      CASE(GLMAT_FLAG,UGLMAT_FLAG)
         CALL WALL_VELOCITY_NO_GRADH(DT,.TRUE.)                    ! Store U velocities on OBST surfaces.
      CASE(ULMAT_FLAG)
         IF (.NOT.FDS_ACCEL_MESH_USES_ULMAT_FFT(NM)) CALL WALL_VELOCITY_NO_GRADH(DT,.TRUE.)
   END SELECT

   GPU_CORR_DONE = APPLE_VELO_CORRECTOR_3D(NM, DT)
   IF (.NOT. GPU_CORR_DONE) THEN
   !$OMP PARALLEL PRIVATE(I,J,K)

   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=0,IBAR
            U(I,J,K) = 0.5_EB*( U(I,J,K) + US(I,J,K) - DT*(FVX(I,J,K) + RDXN(I)*(HS(I+1,J,K)-HS(I,J,K))) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=0,JBAR
         DO I=1,IBAR
            V(I,J,K) = 0.5_EB*( V(I,J,K) + VS(I,J,K) - DT*(FVY(I,J,K) + RDYN(J)*(HS(I,J+1,K)-HS(I,J,K))) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   !$OMP DO SCHEDULE(STATIC)
   DO K=0,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            W(I,J,K) = 0.5_EB*( W(I,J,K) + WS(I,J,K) - DT*(FVZ(I,J,K) + RDZN(K)*(HS(I,J,K+1)-HS(I,J,K))) )
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT

   !$OMP END PARALLEL
   ENDIF

   IF (CC_IBM) THEN
      T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
      CALL CC_PROJECT_VELOCITY(NM,DT,.FALSE.)
      T_NOW=CURRENT_TIME()
   ENDIF
   SELECT CASE(PRES_FLAG)
      CASE(GLMAT_FLAG,UGLMAT_FLAG)
         CALL WALL_VELOCITY_NO_GRADH(DT,.FALSE.)
      CASE(ULMAT_FLAG)
         IF (.NOT.FDS_ACCEL_MESH_USES_ULMAT_FFT(NM)) CALL WALL_VELOCITY_NO_GRADH(DT,.FALSE.)
   END SELECT

ENDIF FREEZE_VELOCITY_IF

! Manufactured solution (debug)

IF (PERIODIC_TEST==7 .AND. .FALSE.) THEN
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=0,IBAR
            XHAT =  X(I) - UF_MMS*T
            ZHAT = ZC(K) - WF_MMS*T
            U(I,J,K) = VD2D_MMS_U(XHAT,ZHAT,T)
         ENDDO
      ENDDO
   ENDDO
   DO K=0,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            XHAT = XC(I) - UF_MMS*T
            ZHAT =  Z(K) - WF_MMS*T
            W(I,J,K) = VD2D_MMS_V(XHAT,ZHAT,T)
         ENDDO
      ENDDO
   ENDDO
ENDIF

T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW

CONTAINS

SUBROUTINE APPLY_CORR_U_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         U(II,JJ,KK) = 0.5_EB*( U(II,JJ,KK) + US(II,JJ,KK) - DT*(FVX(II,JJ,KK) + RDXN(II)*(HS(II+1,JJ,KK)-HS(II,JJ,KK))) )
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_CORR_U_BOX

SUBROUTINE APPLY_CORR_V_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         V(II,JJ,KK) = 0.5_EB*( V(II,JJ,KK) + VS(II,JJ,KK) - DT*(FVY(II,JJ,KK) + RDYN(JJ)*(HS(II,JJ+1,KK)-HS(II,JJ,KK))) )
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_CORR_V_BOX

SUBROUTINE APPLY_CORR_W_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         W(II,JJ,KK) = 0.5_EB*( W(II,JJ,KK) + WS(II,JJ,KK) - DT*(FVZ(II,JJ,KK) + RDZN(KK)*(HS(II,JJ,KK+1)-HS(II,JJ,KK))) )
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_CORR_W_BOX

END SUBROUTINE VELOCITY_CORRECTOR


!> \brief Assert tangential velocity boundary conditions
!> \param T Current time (s)
!> \param NM Mesh number
!> \param APPLY_TO_ESTIMATED_VARIABLES Flag indicating that estimated (starred) variables are to be used

SUBROUTINE VELOCITY_BC(T,NM,APPLY_TO_ESTIMATED_VARIABLES)

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP
USE TURBULENCE, ONLY: WALL_MODEL
USE PHYSICAL_FUNCTIONS, ONLY: GET_CONDUCTIVITY,GET_SPECIFIC_HEAT
USE CC_SCALARS, ONLY : CC_VELOCITY_BC,CC_RESCALE_OMESH_STAGGERED_TO_CUTFACE,GET_OPENBC_TANGENTIAL_CUTFACE_VEL

REAL(EB), INTENT(IN) :: T
INTEGER, INTENT(IN) :: NM
LOGICAL, INTENT(IN) :: APPLY_TO_ESTIMATED_VARIABLES
REAL(EB) :: MUA,TSI,WGT,T_NOW,RAMP_T,OMW,MU_WALL,RHO_WALL,SLIP_COEF,VEL_T, &
            UUP(2),UUM(2),DXX(2),RDXX(2),MU_DUIDXJ(-2:2),DUIDXJ(-2:2),PROFILE_FACTOR,VEL_GAS,VEL_GHOST, &
            MU_DUIDXJ_USE(2),DUIDXJ_USE(2),VEL_EDDY,U_TAU,Y_PLUS,U_NORM, &
            DRAG_FACTOR,HT_SCALE_FACTOR,VEG_HT,VEL_N,UN_OTHER,ROUGHNESS_EFF,DT_HOT_CJ,W_HOT_CJ,INV_RSQ_MW1
INTEGER :: NOM(2),IIO(2),JJO(2),KKO(2),IE,IIOO,JJOO,KKOO,II,JJ,KK,IEC,IOR,IW,IWM,IWP,ICMM,ICMP,ICPM,ICPP,ICD,ICDO,IVL,I_SGN, &
           VELOCITY_BC_INDEX,IIGM,JJGM,KKGM,IIGP,JJGP,KKGP,SURF_INDEXM,SURF_INDEXP,ITMP,ICD_SGN,ICDO_SGN, &
           BOUNDARY_TYPE_M,BOUNDARY_TYPE_P,IS,IS2,IWPI,IWMI,VENT_INDEX,N_INT_CELLS,IV_CHK
LOGICAL :: ALTERED_GRADIENT(-2:2),SYNTHETIC_EDDY_METHOD,HVAC_TANGENTIAL,INTERPOLATED_EDGE,&
           UPWIND_BOUNDARY,INFLOW_BOUNDARY,SOLID_SEPARATED,ANY_EDDY_VENT,ANY_HVAC_VENT
REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW,RHOP,VEL_OTHER
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: ZZP
TYPE (OMESH_TYPE), POINTER :: OM
TYPE (VENTS_TYPE), POINTER :: VT
TYPE (WALL_TYPE), POINTER :: WC,WCM,WCP,WCX
TYPE (EXTERNAL_WALL_TYPE), POINTER :: EWC
REAL(EB), POINTER, DIMENSION(:,:,:) :: OM_UU,OM_VV,OM_WW
TYPE (BOUNDARY_PROP1_TYPE), POINTER :: WCM_B1,WCP_B1,WCX_B1
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE (EDGE_TYPE), POINTER :: ED
TYPE(SURFACE_TYPE), POINTER :: SF

IF (SOLID_PHASE_ONLY) RETURN
IF (PERIODIC_TEST==12) RETURN
IF (PERIODIC_TEST==13) RETURN

T_NOW = CURRENT_TIME()

! Assign local names to variables

CALL POINT_TO_MESH(NM)

! Point to the appropriate velocity field

IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
   UU => US
   VV => VS
   WW => WS
   RHOP => RHOS
   ZZP => ZZS
ELSE
   UU => U
   VV => V
   WW => W
   RHOP => RHO
   ZZP => ZZ
ENDIF

! Transfer from neighboring mesh the normal component of velocity that is one grid cell beyond external boundary

WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS
   WC =>WALL(IW)
   EWC=>EXTERNAL_WALL(IW)
   IF (EWC%NOM==0) CYCLE WALL_LOOP
   IF (APPLY_TO_ESTIMATED_VARIABLES) THEN
      OM_UU => OMESH(EWC%NOM)%US
      OM_VV => OMESH(EWC%NOM)%VS
      OM_WW => OMESH(EWC%NOM)%WS
   ELSE
      OM_UU => OMESH(EWC%NOM)%U
      OM_VV => OMESH(EWC%NOM)%V
      OM_WW => OMESH(EWC%NOM)%W
   ENDIF
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   IF (EWC%IIO_MIN==EWC%IIO_MAX .AND. EWC%JJO_MIN==EWC%JJO_MAX .AND. EWC%KKO_MIN==EWC%KKO_MAX) THEN
      IIOO = EWC%IIO_MIN ; JJOO = EWC%JJO_MIN ; KKOO = EWC%KKO_MIN
      SELECT CASE(BC%IOR)
         CASE(-1) ; UN_OTHER = OM_UU(IIOO  ,JJOO  ,KKOO  )
         CASE( 1) ; UN_OTHER = OM_UU(IIOO-1,JJOO  ,KKOO  )
         CASE(-2) ; UN_OTHER = OM_VV(IIOO  ,JJOO  ,KKOO  )
         CASE( 2) ; UN_OTHER = OM_VV(IIOO  ,JJOO-1,KKOO  )
         CASE(-3) ; UN_OTHER = OM_WW(IIOO  ,JJOO  ,KKOO  )
         CASE( 3) ; UN_OTHER = OM_WW(IIOO  ,JJOO  ,KKOO-1)
      END SELECT
   ELSE
      UN_OTHER = 0._EB
      DO KKOO=EWC%KKO_MIN,EWC%KKO_MAX
         DO JJOO=EWC%JJO_MIN,EWC%JJO_MAX
            DO IIOO=EWC%IIO_MIN,EWC%IIO_MAX
               SELECT CASE(BC%IOR)
                  CASE(-1) ; UN_OTHER = UN_OTHER + OM_UU(IIOO  ,JJOO  ,KKOO  )
                  CASE( 1) ; UN_OTHER = UN_OTHER + OM_UU(IIOO-1,JJOO  ,KKOO  )
                  CASE(-2) ; UN_OTHER = UN_OTHER + OM_VV(IIOO  ,JJOO  ,KKOO  )
                  CASE( 2) ; UN_OTHER = UN_OTHER + OM_VV(IIOO  ,JJOO-1,KKOO  )
                  CASE(-3) ; UN_OTHER = UN_OTHER + OM_WW(IIOO  ,JJOO  ,KKOO  )
                  CASE( 3) ; UN_OTHER = UN_OTHER + OM_WW(IIOO  ,JJOO  ,KKOO-1)
               END SELECT
            ENDDO
         ENDDO
      ENDDO
      N_INT_CELLS = (EWC%IIO_MAX-EWC%IIO_MIN+1) * (EWC%JJO_MAX-EWC%JJO_MIN+1) * (EWC%KKO_MAX-EWC%KKO_MIN+1)
      UN_OTHER = UN_OTHER/REAL(N_INT_CELLS,EB)
   ENDIF
   SELECT CASE(BC%IOR)
      CASE(-1) ; UU(BC%II  ,BC%JJ,BC%KK) = UN_OTHER
      CASE( 1) ; UU(BC%II-1,BC%JJ,BC%KK) = UN_OTHER
      CASE(-2) ; VV(BC%II,BC%JJ  ,BC%KK) = UN_OTHER
      CASE( 2) ; VV(BC%II,BC%JJ-1,BC%KK) = UN_OTHER
      CASE(-3) ; WW(BC%II,BC%JJ,BC%KK  ) = UN_OTHER
      CASE( 3) ; WW(BC%II,BC%JJ,BC%KK-1) = UN_OTHER
   END SELECT
ENDDO WALL_LOOP

IF (CC_IBM) CALL CC_RESCALE_OMESH_STAGGERED_TO_CUTFACE(NM,APPLY_TO_ESTIMATED_VARIABLES)

DRAG_UVWMAX = 0._EB
INV_RSQ_MW1 = 1._EB/RSQ_MW_Z(1)
ANY_EDDY_VENT = .FALSE.
ANY_HVAC_VENT = .FALSE.
DO IV_CHK=1,N_VENT
   IF (VENTS(IV_CHK)%N_EDDY > 0)     ANY_EDDY_VENT = .TRUE.
   IF (VENTS(IV_CHK)%NODE_INDEX > 0) ANY_HVAC_VENT = .TRUE.
ENDDO

! Loop over all cell edges and determine the appropriate velocity BCs

EDGE_LOOP: DO IE=1,EDGE_COUNT(NM)

   ED => EDGE(IE)

   ED%OMEGA    = -1.E6_EB
   ED%TAU      = -1.E6_EB
   ED%U_AVG    = -1.E6_EB
   ED%V_AVG    = -1.E6_EB
   ED%W_AVG    = -1.E6_EB
   INTERPOLATED_EDGE = .FALSE.

   ! Throw out edges that are completely surrounded by blockages or the exterior of the domain

   ICMM = ED%CELL_INDEX_MM
   ICPM = ED%CELL_INDEX_PM
   ICMP = ED%CELL_INDEX_MP
   ICPP = ED%CELL_INDEX_PP

   IF ((CELL(ICMM)%EXTERIOR .OR. CELL(ICMM)%SOLID) .AND. &
       (CELL(ICPM)%EXTERIOR .OR. CELL(ICPM)%SOLID) .AND. &
       (CELL(ICMP)%EXTERIOR .OR. CELL(ICMP)%SOLID) .AND. &
       (CELL(ICPP)%EXTERIOR .OR. CELL(ICPP)%SOLID)) CYCLE EDGE_LOOP

   ! Unpack indices for the edge

   II     = ED%I
   JJ     = ED%J
   KK     = ED%K
   IEC    = ED%AXIS
   NOM(1) = ED%NOM_1
   IIO(1) = ED%IIO_1
   JJO(1) = ED%JJO_1
   KKO(1) = ED%KKO_1
   NOM(2) = ED%NOM_2
   IIO(2) = ED%IIO_2
   JJO(2) = ED%JJO_2
   KKO(2) = ED%KKO_2

   ! Get the velocity components at the appropriate cell faces

   COMPONENT: SELECT CASE(IEC)
      CASE(1) COMPONENT
         UUP(1)  = VV(II,JJ,KK+1)
         UUM(1)  = VV(II,JJ,KK)
         UUP(2)  = WW(II,JJ+1,KK)
         UUM(2)  = WW(II,JJ,KK)
         DXX(1)  = DY(JJ)
         DXX(2)  = DZ(KK)
         RDXX(1) = RDY(JJ)
         RDXX(2) = RDZ(KK)
      CASE(2) COMPONENT
         UUP(1)  = WW(II+1,JJ,KK)
         UUM(1)  = WW(II,JJ,KK)
         UUP(2)  = UU(II,JJ,KK+1)
         UUM(2)  = UU(II,JJ,KK)
         DXX(1)  = DZ(KK)
         DXX(2)  = DX(II)
         RDXX(1) = RDZ(KK)
         RDXX(2) = RDX(II)
      CASE(3) COMPONENT
         UUP(1)  = UU(II,JJ+1,KK)
         UUM(1)  = UU(II,JJ,KK)
         UUP(2)  = VV(II+1,JJ,KK)
         UUM(2)  = VV(II,JJ,KK)
         DXX(1)  = DX(II)
         DXX(2)  = DY(JJ)
         RDXX(1) = RDX(II)
         RDXX(2) = RDY(JJ)
   END SELECT COMPONENT

   ! Indicate that the velocity gradients in the two orthogonal directions have not been changed yet

   ALTERED_GRADIENT = .FALSE.

   ! Loop over all possible orientations of edge and reassign velocity gradients if appropriate

   SIGN_LOOP: DO I_SGN=-1,1,2
      ORIENTATION_LOOP: DO IS=1,3

         IF (IS==IEC) CYCLE ORIENTATION_LOOP

         ! IOR is the orientation of the wall cells adjacent to the edge

         IOR = I_SGN*IS

         ! IS2 is the other coordinate direction besides IOR.

         SELECT CASE(IEC)
            CASE(1)
               IF (IS==2) IS2 = 3
               IF (IS==3) IS2 = 2
            CASE(2)
               IF (IS==1) IS2 = 3
               IF (IS==3) IS2 = 1
            CASE(3)
               IF (IS==1) IS2 = 2
               IF (IS==2) IS2 = 1
            END SELECT

         ! Determine Index_Coordinate_Direction
         ! IEC=1, ICD=1 refers to DWDY; ICD=2 refers to DVDZ
         ! IEC=2, ICD=1 refers to DUDZ; ICD=2 refers to DWDX
         ! IEC=3, ICD=1 refers to DVDX; ICD=2 refers to DUDY

         IF (IS>IEC) ICD = IS-IEC
         IF (IS<IEC) ICD = IS-IEC+3
         ICD_SGN = I_SGN * ICD

         ! IWM and IWP are the wall cell indices of the boundary on either side of the edge.

         IF (IOR<0) THEN
            IWM  = CELL(ICMM)%WALL_INDEX(-IOR)
            IWMI = CELL(ICMM)%WALL_INDEX( IS2)
            IF (ICD==1) THEN
               IWP  = CELL(ICMP)%WALL_INDEX(-IOR)
               IWPI = CELL(ICMP)%WALL_INDEX(-IS2)
            ELSE ! ICD==2
               IWP  = CELL(ICPM)%WALL_INDEX(-IOR)
               IWPI = CELL(ICPM)%WALL_INDEX(-IS2)
            ENDIF
         ELSE
            IF (ICD==1) THEN
               IWM  = CELL(ICPM)%WALL_INDEX(-IOR)
               IWMI = CELL(ICPM)%WALL_INDEX( IS2)
            ELSE ! ICD==2
               IWM  = CELL(ICMP)%WALL_INDEX(-IOR)
               IWMI = CELL(ICMP)%WALL_INDEX( IS2)
            ENDIF
            IWP  = CELL(ICPP)%WALL_INDEX(-IOR)
            IWPI = CELL(ICPP)%WALL_INDEX(-IS2)
         ENDIF

         ! If both adjacent wall cells are undefined, cycle out of the loop.

         IF (IWM==0 .AND. IWP==0) CYCLE ORIENTATION_LOOP

         ! If only one adjacent wall cell is defined, use its properties.

         IF (IWM>0) THEN
            WCM => WALL(IWM)
         ELSE
            WCM => WALL(IWP)
         ENDIF

         IF (IWP>0) THEN
            WCP => WALL(IWP)
         ELSE
            WCP => WALL(IWM)
         ENDIF

         WCM_B1 => BOUNDARY_PROP1(WCM%B1_INDEX)
         WCP_B1 => BOUNDARY_PROP1(WCP%B1_INDEX)

         ! If both adjacent wall cells are NULL, cycle out.

         BOUNDARY_TYPE_M = WCM%BOUNDARY_TYPE
         BOUNDARY_TYPE_P = WCP%BOUNDARY_TYPE

         IF (BOUNDARY_TYPE_M==NULL_BOUNDARY .AND. BOUNDARY_TYPE_P==NULL_BOUNDARY) CYCLE ORIENTATION_LOOP

         ! If there is a solid wall separating the two adjacent wall cells, cycle out of the loop. On an interpolated boundary,
         ! the ghost value still comes from the neighboring mesh, but the gradients are not altered.

         SOLID_SEPARATED = &
            (WALL(IWMI)%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. SURFACE(WALL(IWM)%SURF_INDEX)%VELOCITY_BC_INDEX/=FREE_SLIP_BC) .OR. &
            (WALL(IWPI)%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. SURFACE(WALL(IWP)%SURF_INDEX)%VELOCITY_BC_INDEX/=FREE_SLIP_BC)
         IF (SOLID_SEPARATED .AND. .NOT.(NOM(ICD)/=0 .AND. &
             (BOUNDARY_TYPE_M==INTERPOLATED_BOUNDARY .OR. BOUNDARY_TYPE_P==INTERPOLATED_BOUNDARY) .AND. &
             BOUNDARY_TYPE_M/=SOLID_BOUNDARY .AND. BOUNDARY_TYPE_P/=SOLID_BOUNDARY)) CYCLE ORIENTATION_LOOP

         ! Set up synthetic eddy method

         SYNTHETIC_EDDY_METHOD = .FALSE.
         IF (ANY_EDDY_VENT .AND. ((IWM>0 .AND. IWP>0) .OR. NOM(3-ICD)/=0)) THEN  ! One wall cell may lie in a neighboring mesh
            IF (WCM%VENT_INDEX==WCP%VENT_INDEX) THEN
               IF (WCM%VENT_INDEX>0) THEN
                  VT=>VENTS(WCM%VENT_INDEX)
                  IF (VT%N_EDDY>0) SYNTHETIC_EDDY_METHOD=.TRUE.
                  IF (IWM==0 .OR. IWP==0) THEN  ! The cell in the neighboring mesh must also lie within the vent
                     SELECT CASE(IS2)
                        CASE(1) ; IF (XC(II)<VT%X1_ORIG .OR. XC(II+1)>VT%X2_ORIG) SYNTHETIC_EDDY_METHOD=.FALSE.
                        CASE(2) ; IF (YC(JJ)<VT%Y1_ORIG .OR. YC(JJ+1)>VT%Y2_ORIG) SYNTHETIC_EDDY_METHOD=.FALSE.
                        CASE(3) ; IF (ZC(KK)<VT%Z1_ORIG .OR. ZC(KK+1)>VT%Z2_ORIG) SYNTHETIC_EDDY_METHOD=.FALSE.
                     END SELECT
                  ENDIF
               ENDIF
            ENDIF
         ENDIF

         VEL_EDDY = 0._EB
         SYNTHETIC_EDDY_IF_1: IF (SYNTHETIC_EDDY_METHOD) THEN
            IS_SELECT_1: SELECT CASE(IS) ! unsigned vent orientation
               CASE(1) ! yz plane
                  SELECT CASE(IEC) ! edge orientation
                     CASE(2)
                        IF (ICD==1) VEL_EDDY = 0.5_EB*(VT%U_EDDY(JJ,KK)+VT%U_EDDY(JJ,KK+1))
                        IF (ICD==2) VEL_EDDY = 0.5_EB*(VT%W_EDDY(JJ,KK)+VT%W_EDDY(JJ,KK+1))
                     CASE(3)
                        IF (ICD==1) VEL_EDDY = 0.5_EB*(VT%V_EDDY(JJ,KK)+VT%V_EDDY(JJ+1,KK))
                        IF (ICD==2) VEL_EDDY = 0.5_EB*(VT%U_EDDY(JJ,KK)+VT%U_EDDY(JJ+1,KK))
                  END SELECT
               CASE(2) ! zx plane
                  SELECT CASE(IEC)
                     CASE(3)
                        IF (ICD==1) VEL_EDDY = 0.5_EB*(VT%V_EDDY(II,KK)+VT%V_EDDY(II+1,KK))
                        IF (ICD==2) VEL_EDDY = 0.5_EB*(VT%U_EDDY(II,KK)+VT%U_EDDY(II+1,KK))
                     CASE(1)
                        IF (ICD==1) VEL_EDDY = 0.5_EB*(VT%W_EDDY(II,KK)+VT%W_EDDY(II,KK+1))
                        IF (ICD==2) VEL_EDDY = 0.5_EB*(VT%V_EDDY(II,KK)+VT%V_EDDY(II,KK+1))
                  END SELECT
               CASE(3) ! xy plane
                  SELECT CASE(IEC)
                     CASE(1)
                        IF (ICD==1) VEL_EDDY = 0.5_EB*(VT%W_EDDY(II,JJ)+VT%W_EDDY(II,JJ+1))
                        IF (ICD==2) VEL_EDDY = 0.5_EB*(VT%V_EDDY(II,JJ)+VT%V_EDDY(II,JJ+1))
                     CASE(2)
                        IF (ICD==1) VEL_EDDY = 0.5_EB*(VT%U_EDDY(II,JJ)+VT%U_EDDY(II+1,JJ))
                        IF (ICD==2) VEL_EDDY = 0.5_EB*(VT%W_EDDY(II,JJ)+VT%W_EDDY(II+1,JJ))
                  END SELECT
            END SELECT IS_SELECT_1
         ENDIF SYNTHETIC_EDDY_IF_1

         ! OPEN boundary conditions, both varieties, with and without a wind

         OPEN_AND_WIND_BC: IF ((IWM==0 .OR. WALL(IWM)%BOUNDARY_TYPE==OPEN_BOUNDARY) .AND. &
                               (IWP==0 .OR. WALL(IWP)%BOUNDARY_TYPE==OPEN_BOUNDARY)       ) THEN

            VENT_INDEX = MAX(WCM%VENT_INDEX,WCP%VENT_INDEX)
            VT => VENTS(VENT_INDEX)

            UPWIND_BOUNDARY = .FALSE.
            INFLOW_BOUNDARY = .FALSE.
            U_NORM          = 0._EB

            IF (OPEN_WIND_BOUNDARY) THEN
               SELECT CASE(IEC)
                  CASE(1)
                     IF (JJ==0    .AND. IOR== 2) U_NORM = 0.5_EB*(VV(II,   0,KK) + VV(II,   0,KK+1))
                     IF (JJ==JBAR .AND. IOR==-2) U_NORM = 0.5_EB*(VV(II,JBAR,KK) + VV(II,JBAR,KK+1))
                     IF (KK==0    .AND. IOR== 3) U_NORM = 0.5_EB*(WW(II,JJ,0)    + WW(II,JJ+1,   0))
                     IF (KK==KBAR .AND. IOR==-3) U_NORM = 0.5_EB*(WW(II,JJ,KBAR) + WW(II,JJ+1,KBAR))
                  CASE(2)
                     IF (II==0    .AND. IOR== 1) U_NORM = 0.5_EB*(UU(   0,JJ,KK) + UU(   0,JJ,KK+1))
                     IF (II==IBAR .AND. IOR==-1) U_NORM = 0.5_EB*(UU(IBAR,JJ,KK) + UU(IBAR,JJ,KK+1))
                     IF (KK==0    .AND. IOR== 3) U_NORM = 0.5_EB*(WW(II,JJ,   0) + WW(II+1,JJ,   0))
                     IF (KK==KBAR .AND. IOR==-3) U_NORM = 0.5_EB*(WW(II,JJ,KBAR) + WW(II+1,JJ,KBAR))
                  CASE(3)
                     IF (II==0    .AND. IOR== 1) U_NORM = 0.5_EB*(UU(   0,JJ,KK) + UU(   0,JJ+1,KK))
                     IF (II==IBAR .AND. IOR==-1) U_NORM = 0.5_EB*(UU(IBAR,JJ,KK) + UU(IBAR,JJ+1,KK))
                     IF (JJ==0    .AND. IOR== 2) U_NORM = 0.5_EB*(VV(II,   0,KK) + VV(II+1,   0,KK))
                     IF (JJ==JBAR .AND. IOR==-2) U_NORM = 0.5_EB*(VV(II,JBAR,KK) + VV(II+1,JBAR,KK))
               END SELECT
               IF ((IOR==1.AND.U_WIND(KK)>=0._EB) .OR. (IOR==-1.AND.U_WIND(KK)<=0._EB)) UPWIND_BOUNDARY = .TRUE.
               IF ((IOR==2.AND.V_WIND(KK)>=0._EB) .OR. (IOR==-2.AND.V_WIND(KK)<=0._EB)) UPWIND_BOUNDARY = .TRUE.
               IF ((IOR==3.AND.W_WIND(KK)>=0._EB) .OR. (IOR==-3.AND.W_WIND(KK)<=0._EB)) UPWIND_BOUNDARY = .TRUE.
               IF ((IOR==1.AND.U_NORM>=0._EB) .OR. (IOR==-1.AND.U_NORM<=0._EB)) INFLOW_BOUNDARY = .TRUE.
               IF ((IOR==2.AND.U_NORM>=0._EB) .OR. (IOR==-2.AND.U_NORM<=0._EB)) INFLOW_BOUNDARY = .TRUE.
               IF ((IOR==3.AND.U_NORM>=0._EB) .OR. (IOR==-3.AND.U_NORM<=0._EB)) INFLOW_BOUNDARY = .TRUE.
            ENDIF

            WIND_NO_WIND_IF: IF (.NOT.UPWIND_BOUNDARY .OR. .NOT.INFLOW_BOUNDARY) THEN  ! For regular OPEN boundary, (free-slip) BCs

               SELECT CASE(IEC)
                  CASE(1)
                     IF (JJ==0    .AND. IOR== 2) WW(II,0,KK)    = WW(II,1,KK)
                     IF (JJ==JBAR .AND. IOR==-2) WW(II,JBP1,KK) = WW(II,JBAR,KK)
                     IF (KK==0    .AND. IOR== 3) VV(II,JJ,0)    = VV(II,JJ,1)
                     IF (KK==KBAR .AND. IOR==-3) VV(II,JJ,KBP1) = VV(II,JJ,KBAR)
                  CASE(2)
                     IF (II==0    .AND. IOR== 1) WW(0,JJ,KK)    = WW(1,JJ,KK)
                     IF (II==IBAR .AND. IOR==-1) WW(IBP1,JJ,KK) = WW(IBAR,JJ,KK)
                     IF (KK==0    .AND. IOR== 3) UU(II,JJ,0)    = UU(II,JJ,1)
                     IF (KK==KBAR .AND. IOR==-3) UU(II,JJ,KBP1) = UU(II,JJ,KBAR)
                  CASE(3)
                     IF (II==0    .AND. IOR== 1) VV(0,JJ,KK)    = VV(1,JJ,KK)
                     IF (II==IBAR .AND. IOR==-1) VV(IBP1,JJ,KK) = VV(IBAR,JJ,KK)
                     IF (JJ==0    .AND. IOR== 2) UU(II,0,KK)    = UU(II,1,KK)
                     IF (JJ==JBAR .AND. IOR==-2) UU(II,JBP1,KK) = UU(II,JBAR,KK)
               END SELECT

            ELSE WIND_NO_WIND_IF  ! For upwind, inflow boundaries, use the specified wind field for tangential velocity components

               SELECT CASE(IEC)
                  CASE(1)
                     IF (JJ==0    .AND. IOR== 2) WW(II,0,KK)    = W_WIND(KK) + VEL_EDDY
                     IF (JJ==JBAR .AND. IOR==-2) WW(II,JBP1,KK) = W_WIND(KK) + VEL_EDDY
                     IF (KK==0    .AND. IOR== 3) VV(II,JJ,0)    = V_WIND(KK) + VEL_EDDY
                     IF (KK==KBAR .AND. IOR==-3) VV(II,JJ,KBP1) = V_WIND(KK) + VEL_EDDY
                  CASE(2)
                     IF (II==0    .AND. IOR== 1) WW(0,JJ,KK)    = W_WIND(KK) + VEL_EDDY
                     IF (II==IBAR .AND. IOR==-1) WW(IBP1,JJ,KK) = W_WIND(KK) + VEL_EDDY
                     IF (KK==0    .AND. IOR== 3) UU(II,JJ,0)    = U_WIND(KK) + VEL_EDDY
                     IF (KK==KBAR .AND. IOR==-3) UU(II,JJ,KBP1) = U_WIND(KK) + VEL_EDDY
                  CASE(3)
                     IF (II==0    .AND. IOR== 1) VV(0,JJ,KK)    = V_WIND(KK) + VEL_EDDY
                     IF (II==IBAR .AND. IOR==-1) VV(IBP1,JJ,KK) = V_WIND(KK) + VEL_EDDY
                     IF (JJ==0    .AND. IOR== 2) UU(II,0,KK)    = U_WIND(KK) + VEL_EDDY
                     IF (JJ==JBAR .AND. IOR==-2) UU(II,JBP1,KK) = U_WIND(KK) + VEL_EDDY
               END SELECT

            ENDIF WIND_NO_WIND_IF

            IF (CC_IBM) CALL GET_OPENBC_TANGENTIAL_CUTFACE_VEL(APPLY_TO_ESTIMATED_VARIABLES,UPWIND_BOUNDARY,&
                                                               INFLOW_BOUNDARY,IEC,II,JJ,KK,IOR,UU,VV,WW,NM)

            IF (IWM/=0 .AND. IWP/=0) THEN
               CYCLE EDGE_LOOP  ! Do no further processing of this edge if both cell faces are OPEN
            ELSE
               CYCLE ORIENTATION_LOOP
            ENDIF

         ENDIF OPEN_AND_WIND_BC

         ! Define the appropriate gas and ghost velocity

         IF (ICD==1) THEN ! Used to pick the appropriate velocity component
            IVL=2
         ELSE !ICD==2
            IVL=1
         ENDIF

         IF (IOR<0) THEN
            VEL_GAS   = UUM(IVL)
            VEL_GHOST = UUP(IVL)
            IIGM = CELL(ICMM)%I
            JJGM = CELL(ICMM)%J
            KKGM = CELL(ICMM)%K
            IF (ICD==1) THEN
               IIGP = CELL(ICMP)%I
               JJGP = CELL(ICMP)%J
               KKGP = CELL(ICMP)%K
            ELSE ! ICD==2
               IIGP = CELL(ICPM)%I
               JJGP = CELL(ICPM)%J
               KKGP = CELL(ICPM)%K
            ENDIF
         ELSE
            VEL_GAS   = UUP(IVL)
            VEL_GHOST = UUM(IVL)
            IF (ICD==1) THEN
               IIGM = CELL(ICPM)%I
               JJGM = CELL(ICPM)%J
               KKGM = CELL(ICPM)%K
            ELSE ! ICD==2
               IIGM = CELL(ICMP)%I
               JJGM = CELL(ICMP)%J
               KKGM = CELL(ICMP)%K
            ENDIF
            IIGP = CELL(ICPP)%I
            JJGP = CELL(ICPP)%J
            KKGP = CELL(ICPP)%K
         ENDIF

         ! Decide whether or not to process edge using data interpolated from another mesh

         INTERPOLATION_IF: IF (NOM(ICD)==0 .OR. &
                   (BOUNDARY_TYPE_M==SOLID_BOUNDARY .OR. BOUNDARY_TYPE_P==SOLID_BOUNDARY) .OR. &
                   (BOUNDARY_TYPE_M/=INTERPOLATED_BOUNDARY .AND. BOUNDARY_TYPE_P/=INTERPOLATED_BOUNDARY) .OR. &
                   (SYNTHETIC_EDDY_METHOD .AND. (BOUNDARY_TYPE_M==OPEN_BOUNDARY .OR. BOUNDARY_TYPE_P==OPEN_BOUNDARY)) ) THEN

            ! Determine appropriate velocity BC by assessing each adjacent wall cell. If the BCs are different on each
            ! side of the edge, choose the one with the specified velocity or velocity gradient, if there is one.
            ! If not, choose the max value of boundary condition index, simply for consistency.

            SURF_INDEXM = WCM%SURF_INDEX
            SURF_INDEXP = WCP%SURF_INDEX
            IF (SURFACE(SURF_INDEXM)%SPECIFIED_NORMAL_VELOCITY .OR. SURFACE(SURF_INDEXM)%SPECIFIED_NORMAL_GRADIENT) THEN
               SF=>SURFACE(SURF_INDEXM)
            ELSEIF (SURFACE(SURF_INDEXP)%SPECIFIED_NORMAL_VELOCITY .OR. SURFACE(SURF_INDEXP)%SPECIFIED_NORMAL_GRADIENT) THEN
               SF=>SURFACE(SURF_INDEXP)
            ELSE
               SF=>SURFACE(MAX(SURF_INDEXM,SURF_INDEXP))
            ENDIF
            VELOCITY_BC_INDEX = SF%VELOCITY_BC_INDEX
            IF (ANY_HVAC_VENT) THEN
               IF (WCM%VENT_INDEX==WCP%VENT_INDEX .AND. WCP%VENT_INDEX > 0) THEN
                  IF(VENTS(WCM%VENT_INDEX)%NODE_INDEX>0 .AND. WCM_B1%U_NORMAL_S >= 0._EB) VELOCITY_BC_INDEX=FREE_SLIP_BC
               ENDIF
            ENDIF
            IF (SYNTHETIC_EDDY_METHOD)         VELOCITY_BC_INDEX=NO_SLIP_BC

            ! Compute the viscosity by averaging the two adjacent gas cells

            MUA = 0.5_EB*(MU(IIGM,JJGM,KKGM) + MU(IIGP,JJGP,KKGP))

            ! Check for HVAC tangential velocity

            HVAC_TANGENTIAL = .FALSE.
            IF (ANY_HVAC_VENT .AND. (WCM%VENT_INDEX>0 .OR. WCP%VENT_INDEX>0)) THEN
               IF (WCM%VENT_INDEX>0) THEN
                  WCX => WCM
               ELSE
                  WCX => WCP
               ENDIF
               VT => VENTS(WCX%VENT_INDEX)
               WCX_B1 => BOUNDARY_PROP1(WCX%B1_INDEX)
               IF (VT%NODE_INDEX>0 .AND. WCX_B1%U_NORMAL_S<0._EB) THEN
                  VELOCITY_BC_INDEX = NO_SLIP_BC
                  IF (ALL(VT%UVW>-1.E12_EB)) HVAC_TANGENTIAL = .TRUE.  ! User-specified tangential components of velocity
               ENDIF
            ENDIF

            ! Determine if there is a tangential velocity component

            IF (.NOT.SF%SPECIFIED_TANGENTIAL_VELOCITY .AND. .NOT.SYNTHETIC_EDDY_METHOD .AND. .NOT.HVAC_TANGENTIAL) THEN

               VEL_T = 0._EB

            ELSEIF (HVAC_TANGENTIAL) THEN

               VEL_T = 0._EB
               SELECT CASE(IEC) ! edge orientation
                  CASE (1)
                     IF (ICD==1) VEL_T = ABS(WCX_B1%U_NORMAL_S/VT%UVW(ABS(VT%IOR)))*VT%UVW(3)
                     IF (ICD==2) VEL_T = ABS(WCX_B1%U_NORMAL_S/VT%UVW(ABS(VT%IOR)))*VT%UVW(2)
                  CASE (2)
                     IF (ICD==1) VEL_T = ABS(WCX_B1%U_NORMAL_S/VT%UVW(ABS(VT%IOR)))*VT%UVW(1)
                     IF (ICD==2) VEL_T = ABS(WCX_B1%U_NORMAL_S/VT%UVW(ABS(VT%IOR)))*VT%UVW(3)
                  CASE (3)
                     IF (ICD==1) VEL_T = ABS(WCX_B1%U_NORMAL_S/VT%UVW(ABS(VT%IOR)))*VT%UVW(2)
                     IF (ICD==2) VEL_T = ABS(WCX_B1%U_NORMAL_S/VT%UVW(ABS(VT%IOR)))*VT%UVW(1)
               END SELECT

            ELSE

               VEL_N = 0.5_EB*(WCM_B1%U_NORMAL_S+WCP_B1%U_NORMAL_S)

               IF (ABS(SF%VEL)>0._EB .OR. VEL_N==0._EB) THEN  ! User-specified normal velocity or no normal velocity at all
                  IF (ABS(SF%T_IGN-T_BEGIN)<=SPACING(SF%T_IGN) .AND. SF%RAMP(TIME_VELO)%INDEX>=1) THEN
                     TSI = T
                  ELSE
                     TSI=T-SF%T_IGN
                  ENDIF
                  PROFILE_FACTOR = 1._EB
                  RAMP_T = EVALUATE_RAMP(TSI,SF%RAMP(TIME_VELO)%INDEX,TAU=SF%RAMP(TIME_VELO)%TAU)
                  IF (SF%VEL < 0._EB) THEN
                     IF (SF%RAMP(VELO_PROF_Z)%INDEX>0) PROFILE_FACTOR = EVALUATE_RAMP(ZC(KK),SF%RAMP(VELO_PROF_Z)%INDEX)
                     IF (SF%PROFILE/=0 .AND. ABS(SF%VEL)>TWENTY_EPSILON_EB) &
                        PROFILE_FACTOR = ABS(0.5_EB*(WCM_B1%U_NORMAL_0+WCP_B1%U_NORMAL_0)/SF%VEL)
                     IF (IEC==1 .OR. (IEC==2 .AND. ICD==2)) VEL_T = RAMP_T*(PROFILE_FACTOR*SF%VEL_T(2) + VEL_EDDY)
                     IF (IEC==3 .OR. (IEC==2 .AND. ICD==1)) VEL_T = RAMP_T*(PROFILE_FACTOR*SF%VEL_T(1) + VEL_EDDY)
                  ELSEIF (SF%VEL > 0._EB) THEN
                     IF (SF%PROFILE/=0) PROFILE_FACTOR = ABS(0.5_EB*(WCM_B1%U_NORMAL_0+WCP_B1%U_NORMAL_0)/SF%VEL)
                     IF (SF%RAMP(VELO_PROF_Z)%INDEX>0) PROFILE_FACTOR = EVALUATE_RAMP(ZC(KK),SF%RAMP(VELO_PROF_Z)%INDEX)
                     IF (IEC==1 .OR. (IEC==2 .AND. ICD==2)) VEL_T = RAMP_T*VEL_EDDY
                     IF (IEC==3 .OR. (IEC==2 .AND. ICD==1)) VEL_T = RAMP_T*VEL_EDDY
                  ELSE  ! User-specified VEL_T but with VEL=0
                     IF (IEC==1 .OR. (IEC==2 .AND. ICD==2)) VEL_T = RAMP_T*SF%VEL_T(2)
                     IF (IEC==3 .OR. (IEC==2 .AND. ICD==1)) VEL_T = RAMP_T*SF%VEL_T(1)
                  ENDIF
               ELSE ! VEL_N is due to something else besides a user-specified VEL, like a MASS_FLUX BC
                  IF (VEL_N < 0._EB) THEN
                     IF (IEC==1 .OR. (IEC==2 .AND. ICD==2)) VEL_T = -SF%VEL_T(2)*VEL_N
                     IF (IEC==3 .OR. (IEC==2 .AND. ICD==1)) VEL_T = -SF%VEL_T(1)*VEL_N
                  ENDIF
               ENDIF

            ENDIF

            ! Choose the appropriate boundary condition to apply

            BOUNDARY_CONDITION: SELECT CASE(VELOCITY_BC_INDEX)

               CASE (FREE_SLIP_BC) BOUNDARY_CONDITION

                  VEL_GHOST = VEL_GAS
                  DUIDXJ(ICD_SGN) = 0._EB
                  MU_DUIDXJ(ICD_SGN) = 0._EB
                  ALTERED_GRADIENT(ICD_SGN) = .TRUE.

               CASE (NO_SLIP_BC) BOUNDARY_CONDITION

                  VEL_GHOST = 2._EB*VEL_T - VEL_GAS
                  DUIDXJ(ICD_SGN) = I_SGN*(VEL_GAS-VEL_GHOST)*RDXX(ICD)
                  MU_DUIDXJ(ICD_SGN) = MUA*DUIDXJ(ICD_SGN)
                  ALTERED_GRADIENT(ICD_SGN) = .TRUE.

               CASE (WALL_MODEL_BC) BOUNDARY_CONDITION

                  ! SLIP_COEF = -1, no slip,   VEL_GHOST = 2*VEL_T - VEL_GAS
                  ! SLIP_COEF =  0, half slip, VEL_GHOST = VEL_T
                  ! SLIP_COEF =  1, free slip, VEL_GHOST = VEL_GAS

                  IF ((IWM==0.OR.IWP==0) .AND. .NOT.ED%EXTERNAL) THEN  ! Special case for a corner
                     VEL_GHOST = 2._EB*VEL_T - VEL_GAS
                     DUIDXJ(ICD_SGN) = I_SGN*(VEL_GAS-VEL_GHOST)*RDXX(ICD)
                     MU_DUIDXJ(ICD_SGN) = MUA*DUIDXJ(ICD_SGN)
                  ELSE
                     ITMP = MAX(0,MIN(I_MAX_TEMP,NINT(0.5_EB*(TMP(IIGM,JJGM,KKGM)+TMP(IIGP,JJGP,KKGP)))))
                     MU_WALL = MU_RSQMW_Z(ITMP,1)*INV_RSQ_MW1
                     RHO_WALL = 0.5_EB*( RHOP(IIGM,JJGM,KKGM) + RHOP(IIGP,JJGP,KKGP) )
                     ROUGHNESS_EFF = SF%ROUGHNESS
                     IF (CEILING_JET_TURB_MODEL .AND. IOR==-3) THEN
                        DT_HOT_CJ = MAX(0._EB, 0.5_EB*(TMP(IIGM,JJGM,KKGM)+TMP(IIGP,JJGP,KKGP)) - &
                                               0.5_EB*(TMP_0(KKGM)+TMP_0(KKGP)))
                        W_HOT_CJ  = DT_HOT_CJ / (DT_HOT_CJ + 25._EB)
                        ROUGHNESS_EFF = MIN(0.25_EB*DXX(ICD), MAX(SF%ROUGHNESS, W_HOT_CJ*CEILING_JET_ROUGHNESS))
                     ENDIF
                     CALL WALL_MODEL(SLIP_COEF,U_TAU,Y_PLUS,MU_WALL/RHO_WALL,ROUGHNESS_EFF,0.5_EB*DXX(ICD),VEL_GAS-VEL_T)
                     VEL_GHOST = VEL_T + SLIP_COEF*(VEL_GAS-VEL_T)
                     DUIDXJ(ICD_SGN) = I_SGN*(VEL_GAS-VEL_GHOST)*RDXX(ICD)
                     MU_DUIDXJ(ICD_SGN) = RHO_WALL*U_TAU**2 * SIGN(1._EB,DUIDXJ(ICD_SGN))
                  ENDIF
                  ALTERED_GRADIENT(ICD_SGN) = .TRUE.

               CASE (BOUNDARY_FUEL_MODEL_BC) BOUNDARY_CONDITION

                  RHO_WALL = 0.5_EB*( RHOP(IIGM,JJGM,KKGM) + RHOP(IIGP,JJGP,KKGP) )
                  VEL_T = SQRT(UU(IIGM,JJGM,KKGM)**2 + VV(IIGM,JJGM,KKGM)**2)
                  VEL_GHOST = 2._EB*VEL_T - VEL_GAS
                  DUIDXJ(ICD_SGN) = 0._EB
                  IF (SF%VEG_LSET_SPREAD) THEN
                     VEG_HT = SF%VEG_LSET_HT
                     DRAG_FACTOR = 0.5_EB*SF%DRAG_COEFFICIENT*SF%SHAPE_FACTOR*SF%VEG_LSET_BETA*(SF%VEG_LSET_SIGMA*100._EB)
                  ELSE
                     VEG_HT = SF%LAYER_THICKNESS(1)
                     DRAG_FACTOR = 0.5_EB*SF%DRAG_COEFFICIENT*SF%SHAPE_FACTOR*SF%PACKING_RATIO(1)*SF%SURFACE_VOLUME_RATIO(1)
                  ENDIF
                  HT_SCALE_FACTOR = MIN(1._EB,0.5_EB*(WCM_B1%RDN+WCP_B1%RDN)*VEG_HT)
                  MU_DUIDXJ(ICD_SGN) = I_SGN*RHO_WALL*DRAG_FACTOR*VEG_HT*HT_SCALE_FACTOR**2*VEL_GAS*VEL_T
                  DRAG_UVWMAX = MAX(DRAG_UVWMAX,DRAG_FACTOR*HT_SCALE_FACTOR**2*VEL_T)
                  ALTERED_GRADIENT(ICD_SGN) = .TRUE.

            END SELECT BOUNDARY_CONDITION

         ELSE INTERPOLATION_IF  ! Use data from another mesh

            IF (.NOT.SOLID_SEPARATED) INTERPOLATED_EDGE = .TRUE.
            OM => OMESH(ABS(NOM(ICD)))

            IF (PREDICTOR) THEN
               SELECT CASE(IEC)
                  CASE(1)
                     IF (ICD==1) THEN
                        VEL_OTHER => OM%WS
                     ELSE ! ICD=2
                        VEL_OTHER => OM%VS
                     ENDIF
                  CASE(2)
                     IF (ICD==1) THEN
                        VEL_OTHER => OM%US
                     ELSE ! ICD=2
                        VEL_OTHER => OM%WS
                     ENDIF
                  CASE(3)
                     IF (ICD==1) THEN
                        VEL_OTHER => OM%VS
                     ELSE ! ICD=2
                        VEL_OTHER => OM%US
                     ENDIF
               END SELECT
            ELSE
               SELECT CASE(IEC)
                  CASE(1)
                     IF (ICD==1) THEN
                        VEL_OTHER => OM%W
                     ELSE ! ICD=2
                        VEL_OTHER => OM%V
                     ENDIF
                  CASE(2)
                     IF (ICD==1) THEN
                        VEL_OTHER => OM%U
                     ELSE ! ICD=2
                        VEL_OTHER => OM%W
                     ENDIF
                  CASE(3)
                     IF (ICD==1) THEN
                        VEL_OTHER => OM%V
                     ELSE ! ICD=2
                        VEL_OTHER => OM%U
                     ENDIF
               END SELECT
            ENDIF

            WGT = ED%EDGE_INTERPOLATION_FACTOR(ICD)
            OMW = 1._EB-WGT

            SELECT CASE(IEC)
               CASE(1)
                  IF (ICD==1) THEN
                     VEL_GHOST = WGT*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)) + OMW*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)-1)
                  ELSE ! ICD=2
                     VEL_GHOST = WGT*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)) + OMW*VEL_OTHER(IIO(ICD),JJO(ICD)-1,KKO(ICD))
                  ENDIF
               CASE(2)
                  IF (ICD==1) THEN
                     VEL_GHOST = WGT*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)) + OMW*VEL_OTHER(IIO(ICD)-1,JJO(ICD),KKO(ICD))
                  ELSE ! ICD=2
                     VEL_GHOST = WGT*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)) + OMW*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)-1)
                  ENDIF
               CASE(3)
                  IF (ICD==1) THEN
                     VEL_GHOST = WGT*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)) + OMW*VEL_OTHER(IIO(ICD),JJO(ICD)-1,KKO(ICD))
                  ELSE ! ICD==2
                     VEL_GHOST = WGT*VEL_OTHER(IIO(ICD),JJO(ICD),KKO(ICD)) + OMW*VEL_OTHER(IIO(ICD)-1,JJO(ICD),KKO(ICD))
                  ENDIF
            END SELECT

            ! At the exterior edge of Mesh NM, which abuts Mesh NOM, assign the appropriate velocity component to the
            ! ghost cell. For example, MESHES(NM)%VV(IBP1,JJ,KBP1) is stored in MESHES(NM)%OMESH(NOM)%V(IIO+1,JJO,KKO) if Mesh
            ! NOM is above Mesh NM (IOR=-3), or it is stored in MESHES(NM)%OMESH(NOM)%V(IIO,JJO,KKO+1) if Mesh NOM is to
            ! the right of NM (IOR=-1). The value of each is the same and it is transfered to Mesh NM with a one-step time lag.

            IF (CORRECTOR) THEN
               SELECT CASE(IEC)
                  CASE(1)
                     IF (JJ==0    .AND. KK==0    .AND. ABS(IOR)==2) UU(II,JJ  ,KK  ) = OM%U(IIO(ICD),JJO(ICD)  ,KKO(ICD)-1)
                     IF (JJ==0    .AND. KK==0    .AND. ABS(IOR)==3) UU(II,JJ  ,KK  ) = OM%U(IIO(ICD),JJO(ICD)-1,KKO(ICD)  )
                     IF (JJ==0    .AND. KK==KBAR .AND. ABS(IOR)==2) UU(II,JJ  ,KK+1) = OM%U(IIO(ICD),JJO(ICD)  ,KKO(ICD)+1)
                     IF (JJ==0    .AND. KK==KBAR .AND. ABS(IOR)==3) UU(II,JJ  ,KK+1) = OM%U(IIO(ICD),JJO(ICD)-1,KKO(ICD)  )
                     IF (JJ==JBAR .AND. KK==0    .AND. ABS(IOR)==2) UU(II,JJ+1,KK  ) = OM%U(IIO(ICD),JJO(ICD)  ,KKO(ICD)-1)
                     IF (JJ==JBAR .AND. KK==0    .AND. ABS(IOR)==3) UU(II,JJ+1,KK  ) = OM%U(IIO(ICD),JJO(ICD)+1,KKO(ICD)  )
                     IF (JJ==JBAR .AND. KK==KBAR .AND. ABS(IOR)==2) UU(II,JJ+1,KK+1) = OM%U(IIO(ICD),JJO(ICD)  ,KKO(ICD)+1)
                     IF (JJ==JBAR .AND. KK==KBAR .AND. ABS(IOR)==3) UU(II,JJ+1,KK+1) = OM%U(IIO(ICD),JJO(ICD)+1,KKO(ICD)  )
                  CASE(2)
                     IF (II==0    .AND. KK==0    .AND. ABS(IOR)==1) VV(II  ,JJ,KK  ) = OM%V(IIO(ICD)  ,JJO(ICD),KKO(ICD)-1)
                     IF (II==0    .AND. KK==0    .AND. ABS(IOR)==3) VV(II  ,JJ,KK  ) = OM%V(IIO(ICD)-1,JJO(ICD),KKO(ICD)  )
                     IF (II==0    .AND. KK==KBAR .AND. ABS(IOR)==1) VV(II  ,JJ,KK+1) = OM%V(IIO(ICD)  ,JJO(ICD),KKO(ICD)+1)
                     IF (II==0    .AND. KK==KBAR .AND. ABS(IOR)==3) VV(II  ,JJ,KK+1) = OM%V(IIO(ICD)-1,JJO(ICD),KKO(ICD)  )
                     IF (II==IBAR .AND. KK==0    .AND. ABS(IOR)==1) VV(II+1,JJ,KK  ) = OM%V(IIO(ICD)  ,JJO(ICD),KKO(ICD)-1)
                     IF (II==IBAR .AND. KK==0    .AND. ABS(IOR)==3) VV(II+1,JJ,KK  ) = OM%V(IIO(ICD)+1,JJO(ICD),KKO(ICD)  )
                     IF (II==IBAR .AND. KK==KBAR .AND. ABS(IOR)==1) VV(II+1,JJ,KK+1) = OM%V(IIO(ICD)  ,JJO(ICD),KKO(ICD)+1)
                     IF (II==IBAR .AND. KK==KBAR .AND. ABS(IOR)==3) VV(II+1,JJ,KK+1) = OM%V(IIO(ICD)+1,JJO(ICD),KKO(ICD)  )
                  CASE(3)
                     IF (II==0    .AND. JJ==0    .AND. ABS(IOR)==1) WW(II  ,JJ  ,KK) = OM%W(IIO(ICD)  ,JJO(ICD)-1,KKO(ICD))
                     IF (II==0    .AND. JJ==0    .AND. ABS(IOR)==2) WW(II  ,JJ  ,KK) = OM%W(IIO(ICD)-1,JJO(ICD)  ,KKO(ICD))
                     IF (II==0    .AND. JJ==JBAR .AND. ABS(IOR)==1) WW(II  ,JJ+1,KK) = OM%W(IIO(ICD)  ,JJO(ICD)+1,KKO(ICD))
                     IF (II==0    .AND. JJ==JBAR .AND. ABS(IOR)==2) WW(II  ,JJ+1,KK) = OM%W(IIO(ICD)-1,JJO(ICD)  ,KKO(ICD))
                     IF (II==IBAR .AND. JJ==0    .AND. ABS(IOR)==1) WW(II+1,JJ  ,KK) = OM%W(IIO(ICD)  ,JJO(ICD)-1,KKO(ICD))
                     IF (II==IBAR .AND. JJ==0    .AND. ABS(IOR)==2) WW(II+1,JJ  ,KK) = OM%W(IIO(ICD)+1,JJO(ICD)  ,KKO(ICD))
                     IF (II==IBAR .AND. JJ==JBAR .AND. ABS(IOR)==1) WW(II+1,JJ+1,KK) = OM%W(IIO(ICD)  ,JJO(ICD)+1,KKO(ICD))
                     IF (II==IBAR .AND. JJ==JBAR .AND. ABS(IOR)==2) WW(II+1,JJ+1,KK) = OM%W(IIO(ICD)+1,JJO(ICD)  ,KKO(ICD))
               END SELECT
            ENDIF

         ENDIF INTERPOLATION_IF

         ! Set ghost cell values at edge of computational domain

         SELECT CASE(IEC)
            CASE(1)
               IF (JJ==0    .AND. IOR== 2) WW(II,JJ,KK)   = VEL_GHOST
               IF (JJ==JBAR .AND. IOR==-2) WW(II,JJ+1,KK) = VEL_GHOST
               IF (KK==0    .AND. IOR== 3) VV(II,JJ,KK)   = VEL_GHOST
               IF (KK==KBAR .AND. IOR==-3) VV(II,JJ,KK+1) = VEL_GHOST
               IF (CORRECTOR .AND. .NOT.INTERPOLATED_EDGE) THEN
                 IF (ICD==1) THEN
                    ED%W_AVG = 0.5_EB*(VEL_GHOST+VEL_GAS)
                 ELSE ! ICD=2
                    ED%V_AVG = 0.5_EB*(VEL_GHOST+VEL_GAS)
                 ENDIF
               ENDIF
            CASE(2)
               IF (II==0    .AND. IOR== 1) WW(II,JJ,KK)   = VEL_GHOST
               IF (II==IBAR .AND. IOR==-1) WW(II+1,JJ,KK) = VEL_GHOST
               IF (KK==0    .AND. IOR== 3) UU(II,JJ,KK)   = VEL_GHOST
               IF (KK==KBAR .AND. IOR==-3) UU(II,JJ,KK+1) = VEL_GHOST
               IF (CORRECTOR .AND. .NOT.INTERPOLATED_EDGE) THEN
                 IF (ICD==1) THEN
                    ED%U_AVG = 0.5_EB*(VEL_GHOST+VEL_GAS)
                 ELSE ! ICD=2
                    ED%W_AVG = 0.5_EB*(VEL_GHOST+VEL_GAS)
                 ENDIF
               ENDIF
            CASE(3)
               IF (II==0    .AND. IOR== 1) VV(II,JJ,KK)   = VEL_GHOST
               IF (II==IBAR .AND. IOR==-1) VV(II+1,JJ,KK) = VEL_GHOST
               IF (JJ==0    .AND. IOR== 2) UU(II,JJ,KK)   = VEL_GHOST
               IF (JJ==JBAR .AND. IOR==-2) UU(II,JJ+1,KK) = VEL_GHOST
               IF (CORRECTOR .AND. .NOT.INTERPOLATED_EDGE) THEN
                 IF (ICD==1) THEN
                    ED%V_AVG = 0.5_EB*(VEL_GHOST+VEL_GAS)
                 ELSE ! ICD=2
                    ED%U_AVG = 0.5_EB*(VEL_GHOST+VEL_GAS)
                 ENDIF
               ENDIF
         END SELECT

      ENDDO ORIENTATION_LOOP
   ENDDO SIGN_LOOP

   ! Cycle out of the EDGE_LOOP if no tangential gradients have been altered.

   IF (.NOT.(ALTERED_GRADIENT(-2) .OR. ALTERED_GRADIENT(-1) .OR. ALTERED_GRADIENT(1) .OR. ALTERED_GRADIENT(2))) CYCLE EDGE_LOOP

   ! If the edge is on an interpolated boundary, and all cells around it are not solid, cycle

   IF (INTERPOLATED_EDGE) THEN
      IF (.NOT.CELL(ICMM)%SOLID .AND. .NOT.CELL(ICPM)%SOLID .AND. &
          .NOT.CELL(ICMP)%SOLID .AND. .NOT.CELL(ICPP)%SOLID) CYCLE EDGE_LOOP
   ENDIF

   ! Loop over all 4 normal directions and compute vorticity and stress tensor components for each

   SIGN_LOOP_2: DO I_SGN=-1,1,2
      ORIENTATION_LOOP_2: DO ICD=1,2
         IF (ICD==1) THEN
            ICDO=2
         ELSE ! ICD=2
            ICDO=1
         ENDIF
         ICD_SGN = I_SGN*ICD
         IF (ALTERED_GRADIENT(ICD_SGN)) THEN
               DUIDXJ_USE(ICD) =    DUIDXJ(ICD_SGN)
            MU_DUIDXJ_USE(ICD) = MU_DUIDXJ(ICD_SGN)
         ELSEIF (ALTERED_GRADIENT(-ICD_SGN)) THEN
               DUIDXJ_USE(ICD) =    DUIDXJ(-ICD_SGN)
            MU_DUIDXJ_USE(ICD) = MU_DUIDXJ(-ICD_SGN)
         ELSE
            CYCLE ORIENTATION_LOOP_2
         ENDIF
         ICDO_SGN = I_SGN*ICDO
         IF (ALTERED_GRADIENT(ICDO_SGN)) THEN
               DUIDXJ_USE(ICDO) =    DUIDXJ(ICDO_SGN)
            MU_DUIDXJ_USE(ICDO) = MU_DUIDXJ(ICDO_SGN)
         ELSEIF (ALTERED_GRADIENT(-ICDO_SGN)) THEN
               DUIDXJ_USE(ICDO) =    DUIDXJ(-ICDO_SGN)
            MU_DUIDXJ_USE(ICDO) = MU_DUIDXJ(-ICDO_SGN)
         ELSE
               DUIDXJ_USE(ICDO) = 0._EB
            MU_DUIDXJ_USE(ICDO) = 0._EB
         ENDIF
         ED%OMEGA(ICD_SGN) =    DUIDXJ_USE(1) -    DUIDXJ_USE(2)
         ED%TAU(ICD_SGN)   = MU_DUIDXJ_USE(1) + MU_DUIDXJ_USE(2)
      ENDDO ORIENTATION_LOOP_2
   ENDDO SIGN_LOOP_2

ENDDO EDGE_LOOP

T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW

IF(CC_IBM) CALL CC_VELOCITY_BC(T,NM,APPLY_TO_ESTIMATED_VARIABLES,DO_IBEDGES=.TRUE.,USE_OM_VEL_CF=.TRUE.)

END SUBROUTINE VELOCITY_BC


!> \brief Force normal component of velocity to match at interpolated boundaries
!> \param NM Mesh number

SUBROUTINE MATCH_VELOCITY(NM)

USE COMPLEX_GEOMETRY, ONLY : CC_IDCF
USE CC_SCALARS, ONLY : CC_MATCH_VELOCITY
INTEGER  :: NOM,II,JJ,KK,IOR,IW,IIO,JJO,KKO
INTEGER, INTENT(IN) :: NM
REAL(EB) :: T_NOW,DA_OTHER,UU_OTHER,VV_OTHER,WW_OTHER,NOM_CELLS
REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW,OM_UU,OM_VV,OM_WW
TYPE (OMESH_TYPE), POINTER :: OM
TYPE (MESH_TYPE), POINTER :: M2
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

INTEGER  :: ICF
REAL(EB) :: AU,AU1,AV,AV1,AW,AW1

IF (SOLID_PHASE_ONLY) RETURN

IF(CC_IBM) THEN
   CALL CC_MATCH_VELOCITY(NM,PREDICTOR,.TRUE.)
   RETURN
ENDIF

T_NOW = CURRENT_TIME()

! Assign local variable names

CALL POINT_TO_MESH(NM)

! Point to the appropriate velocity field

IF (PREDICTOR) THEN
   UU => US
   VV => VS
   WW => WS
ELSE
   UU => U
   VV => V
   WW => W
ENDIF

! Loop over all external wall cells and force adjacent normal components of velocty at interpolated boundaries to match.
! BOUNDARY_TYPE_PREVIOUS will be used at the next phase of the time step to indicate if the velocity component has been changed.

EXTERNAL_WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS

   WC=>WALL(IW)
   EWC=>EXTERNAL_WALL(IW)
   EWC%BOUNDARY_TYPE_PREVIOUS = WC%BOUNDARY_TYPE

   IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE EXTERNAL_WALL_LOOP

   BC =>BOUNDARY_COORD(WC%BC_INDEX)
   II  = BC%II
   JJ  = BC%JJ
   KK  = BC%KK
   IOR = BC%IOR
   NOM = EWC%NOM
   OM => OMESH(NOM)
   M2 => MESHES(NOM)

   ! Determine the area of the interpolated cell face

   DA_OTHER = 0._EB

   SELECT CASE(ABS(IOR))
      CASE(1)
         IF (PREDICTOR) OM_UU => OM%US
         IF (CORRECTOR) OM_UU => OM%U
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  DA_OTHER = DA_OTHER + M2%DY(JJO)*M2%DZ(KKO)
               ENDDO
            ENDDO
         ENDDO
      CASE(2)
         IF (PREDICTOR) OM_VV => OM%VS
         IF (CORRECTOR) OM_VV => OM%V
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  DA_OTHER = DA_OTHER + M2%DX(IIO)*M2%DZ(KKO)
               ENDDO
            ENDDO
         ENDDO
      CASE(3)
         IF (PREDICTOR) OM_WW => OM%WS
         IF (CORRECTOR) OM_WW => OM%W
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  DA_OTHER = DA_OTHER + M2%DX(IIO)*M2%DY(JJO)
               ENDDO
            ENDDO
         ENDDO
   END SELECT

   ! Determine the normal component of velocity from the other mesh and use it for average

   SELECT CASE(IOR)

      CASE( 1)

         UU_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  UU_OTHER = UU_OTHER + OM_UU(IIO,JJO,KKO)*M2%DY(JJO)*M2%DZ(KKO)/DA_OTHER
                  IF (EWC%AREA_RATIO>0.9_EB) OM_UU(IIO,JJO,KKO) = 0.5_EB*(OM_UU(IIO,JJO,KKO)+UU(0,JJ,KK))
               ENDDO
            ENDDO
         ENDDO
         UVW_SAVE(IW) = UU(0,JJ,KK)
         UU(0,JJ,KK)  = 0.5_EB*(UU(0,JJ,KK) + UU_OTHER)

      CASE(-1)

         UU_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  UU_OTHER = UU_OTHER + OM_UU(IIO-1,JJO,KKO)*M2%DY(JJO)*M2%DZ(KKO)/DA_OTHER
                  IF (EWC%AREA_RATIO>0.9_EB) OM_UU(IIO-1,JJO,KKO) = 0.5_EB*(OM_UU(IIO-1,JJO,KKO)+UU(IBAR,JJ,KK))
               ENDDO
            ENDDO
         ENDDO
         UVW_SAVE(IW) = UU(IBAR,JJ,KK)
         UU(IBAR,JJ,KK) = 0.5_EB*(UU(IBAR,JJ,KK) + UU_OTHER)

      CASE( 2)

         VV_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  VV_OTHER = VV_OTHER + OM_VV(IIO,JJO,KKO)*M2%DX(IIO)*M2%DZ(KKO)/DA_OTHER
                  IF (EWC%AREA_RATIO>0.9_EB) OM_VV(IIO,JJO,KKO) = 0.5_EB*(OM_VV(IIO,JJO,KKO)+VV(II,0,KK))
               ENDDO
            ENDDO
         ENDDO
         UVW_SAVE(IW) = VV(II,0,KK)
         VV(II,0,KK)  = 0.5_EB*(VV(II,0,KK) + VV_OTHER)

      CASE(-2)

         VV_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  VV_OTHER = VV_OTHER + OM_VV(IIO,JJO-1,KKO)*M2%DX(IIO)*M2%DZ(KKO)/DA_OTHER
                  IF (EWC%AREA_RATIO>0.9_EB) OM_VV(IIO,JJO-1,KKO) = 0.5_EB*(OM_VV(IIO,JJO-1,KKO)+VV(II,JBAR,KK))
               ENDDO
            ENDDO
         ENDDO
         UVW_SAVE(IW)   = VV(II,JBAR,KK)
         VV(II,JBAR,KK) = 0.5_EB*(VV(II,JBAR,KK) + VV_OTHER)

      CASE( 3)

         WW_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  WW_OTHER = WW_OTHER + OM_WW(IIO,JJO,KKO)*M2%DX(IIO)*M2%DY(JJO)/DA_OTHER
                  IF (EWC%AREA_RATIO>0.9_EB) OM_WW(IIO,JJO,KKO) = 0.5_EB*(OM_WW(IIO,JJO,KKO)+WW(II,JJ,0))
               ENDDO
            ENDDO
         ENDDO
         UVW_SAVE(IW) = WW(II,JJ,0)
         WW(II,JJ,0)  = 0.5_EB*(WW(II,JJ,0) + WW_OTHER)

      CASE(-3)

         WW_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  WW_OTHER = WW_OTHER + OM_WW(IIO,JJO,KKO-1)*M2%DX(IIO)*M2%DY(JJO)/DA_OTHER
                  IF (EWC%AREA_RATIO>0.9_EB) OM_WW(IIO,JJO,KKO-1) = 0.5_EB*(OM_WW(IIO,JJO,KKO-1)+WW(II,JJ,KBAR))
               ENDDO
            ENDDO
         ENDDO
         UVW_SAVE(IW)   = WW(II,JJ,KBAR)
         WW(II,JJ,KBAR) = 0.5_EB*(WW(II,JJ,KBAR) + WW_OTHER)

   END SELECT

   ! Save velocity components at the ghost cell midpoint

   U_GHOST(IW) = 0._EB
   V_GHOST(IW) = 0._EB
   W_GHOST(IW) = 0._EB

   IF (PREDICTOR) OM_UU => OM%US
   IF (CORRECTOR) OM_UU => OM%U
   IF (PREDICTOR) OM_VV => OM%VS
   IF (CORRECTOR) OM_VV => OM%V
   IF (PREDICTOR) OM_WW => OM%WS
   IF (CORRECTOR) OM_WW => OM%W

   IF (CC_IBM) THEN
      DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
         DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
            DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
               AU =1._EB; ICF=M2%FCVAR(IIO  ,JJO,KKO,CC_IDCF,IAXIS); IF(ICF>0) AU =M2%CUT_FACE(ICF)%ALPHA_CF
               AU1=1._EB; ICF=M2%FCVAR(IIO-1,JJO,KKO,CC_IDCF,IAXIS); IF(ICF>0) AU1=M2%CUT_FACE(ICF)%ALPHA_CF
               AV =1._EB; ICF=M2%FCVAR(IIO,JJO  ,KKO,CC_IDCF,JAXIS); IF(ICF>0) AV =M2%CUT_FACE(ICF)%ALPHA_CF
               AV1=1._EB; ICF=M2%FCVAR(IIO,JJO-1,KKO,CC_IDCF,JAXIS); IF(ICF>0) AV1=M2%CUT_FACE(ICF)%ALPHA_CF
               AW =1._EB; ICF=M2%FCVAR(IIO,JJO,KKO  ,CC_IDCF,KAXIS); IF(ICF>0) AW =M2%CUT_FACE(ICF)%ALPHA_CF
               AW1=1._EB; ICF=M2%FCVAR(IIO,JJO,KKO-1,CC_IDCF,KAXIS); IF(ICF>0) AW1=M2%CUT_FACE(ICF)%ALPHA_CF
               U_GHOST(IW) = U_GHOST(IW) + (OM_UU(IIO,JJO,KKO)+OM_UU(IIO-1,JJO,KKO))/(AU+AU1)
               V_GHOST(IW) = V_GHOST(IW) + (OM_VV(IIO,JJO,KKO)+OM_VV(IIO,JJO-1,KKO))/(AV+AV1)
               W_GHOST(IW) = W_GHOST(IW) + (OM_WW(IIO,JJO,KKO)+OM_WW(IIO,JJO,KKO-1))/(AW+AW1)
            ENDDO
         ENDDO
      ENDDO
   ELSE
      DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
         DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
            DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
               U_GHOST(IW) = U_GHOST(IW) + 0.5_EB*(OM_UU(IIO,JJO,KKO)+OM_UU(IIO-1,JJO,KKO))
               V_GHOST(IW) = V_GHOST(IW) + 0.5_EB*(OM_VV(IIO,JJO,KKO)+OM_VV(IIO,JJO-1,KKO))
               W_GHOST(IW) = W_GHOST(IW) + 0.5_EB*(OM_WW(IIO,JJO,KKO)+OM_WW(IIO,JJO,KKO-1))
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   NOM_CELLS = REAL((EWC%IIO_MAX-EWC%IIO_MIN+1)*(EWC%JJO_MAX-EWC%JJO_MIN+1)*(EWC%KKO_MAX-EWC%KKO_MIN+1),EB)
   U_GHOST(IW) = U_GHOST(IW)/NOM_CELLS
   V_GHOST(IW) = V_GHOST(IW)/NOM_CELLS
   W_GHOST(IW) = W_GHOST(IW)/NOM_CELLS

ENDDO EXTERNAL_WALL_LOOP

T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW

END SUBROUTINE MATCH_VELOCITY


!> \brief Force normal component of velocity flux to match at interpolated boundaries
!> \param NM Mesh number

SUBROUTINE MATCH_VELOCITY_FLUX(NM)

USE CC_SCALARS, ONLY : CC_MATCH_VELOCITY_FLUX
INTEGER  :: NOM,II,JJ,KK,IOR,IW,IIO,JJO,KKO
INTEGER, INTENT(IN) :: NM
REAL(EB) :: T_NOW,DA_OTHER,FVX_OTHER,FVY_OTHER,FVZ_OTHER
TYPE (OMESH_TYPE), POINTER :: OM
TYPE (MESH_TYPE), POINTER :: M2
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

IF (NMESHES==1) RETURN
IF (SOLID_PHASE_ONLY) RETURN

IF(CC_IBM) THEN
   CALL CC_MATCH_VELOCITY_FLUX(NM)
   RETURN
ENDIF

T_NOW = CURRENT_TIME()

! Assign local variable names

CALL POINT_TO_MESH(NM)

! Loop over all cell edges and determine the appropriate velocity BCs

EXTERNAL_WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS

   WC=>WALL(IW)
   EWC=>EXTERNAL_WALL(IW)
   IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE EXTERNAL_WALL_LOOP

   BC => BOUNDARY_COORD(WC%BC_INDEX)
   II  = BC%II
   JJ  = BC%JJ
   KK  = BC%KK
   IOR = BC%IOR
   NOM = EWC%NOM
   OM => OMESH(NOM)
   M2 => MESHES(NOM)

   ! Determine the area of the interpolated cell face

   DA_OTHER = 0._EB

   SELECT CASE(ABS(IOR))
      CASE(1)
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  DA_OTHER = DA_OTHER + M2%DY(JJO)*M2%DZ(KKO)
               ENDDO
            ENDDO
         ENDDO
      CASE(2)
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  DA_OTHER = DA_OTHER + M2%DX(IIO)*M2%DZ(KKO)
               ENDDO
            ENDDO
         ENDDO
      CASE(3)
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  DA_OTHER = DA_OTHER + M2%DX(IIO)*M2%DY(JJO)
               ENDDO
            ENDDO
         ENDDO
   END SELECT

   ! Determine the normal component of velocity from the other mesh and use it for average

   SELECT CASE(IOR)

      CASE( 1)

         FVX_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  FVX_OTHER = FVX_OTHER + OM%FVX(IIO,JJO,KKO)*M2%DY(JJO)*M2%DZ(KKO)/DA_OTHER
               ENDDO
            ENDDO
         ENDDO
         FVX(0,JJ,KK) = 0.5_EB*(FVX(0,JJ,KK) + FVX_OTHER)

      CASE(-1)

         FVX_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  FVX_OTHER = FVX_OTHER + OM%FVX(IIO-1,JJO,KKO)*M2%DY(JJO)*M2%DZ(KKO)/DA_OTHER
               ENDDO
            ENDDO
         ENDDO
         FVX(IBAR,JJ,KK) = 0.5_EB*(FVX(IBAR,JJ,KK) + FVX_OTHER)

      CASE( 2)

         FVY_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  FVY_OTHER = FVY_OTHER + OM%FVY(IIO,JJO,KKO)*M2%DX(IIO)*M2%DZ(KKO)/DA_OTHER
               ENDDO
            ENDDO
         ENDDO
         FVY(II,0,KK) = 0.5_EB*(FVY(II,0,KK) + FVY_OTHER)

      CASE(-2)

         FVY_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  FVY_OTHER = FVY_OTHER + OM%FVY(IIO,JJO-1,KKO)*M2%DX(IIO)*M2%DZ(KKO)/DA_OTHER
               ENDDO
            ENDDO
         ENDDO
         FVY(II,JBAR,KK) = 0.5_EB*(FVY(II,JBAR,KK) + FVY_OTHER)

      CASE( 3)

         FVZ_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  FVZ_OTHER = FVZ_OTHER + OM%FVZ(IIO,JJO,KKO)*M2%DX(IIO)*M2%DY(JJO)/DA_OTHER
               ENDDO
            ENDDO
         ENDDO
         FVZ(II,JJ,0) = 0.5_EB*(FVZ(II,JJ,0) + FVZ_OTHER)

      CASE(-3)

         FVZ_OTHER = 0._EB
         DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
            DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
               DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                  FVZ_OTHER = FVZ_OTHER + OM%FVZ(IIO,JJO,KKO-1)*M2%DX(IIO)*M2%DY(JJO)/DA_OTHER
               ENDDO
            ENDDO
         ENDDO
         FVZ(II,JJ,KBAR) = 0.5_EB*(FVZ(II,JJ,KBAR) + FVZ_OTHER)

   END SELECT

ENDDO EXTERNAL_WALL_LOOP

T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW

END SUBROUTINE MATCH_VELOCITY_FLUX


!> \brief Check the Courant and Von Neumann stability criteria, and if necessary, reduce or increase the time step
!> \param DT Time step (s)
!> \param DT_NEW New time step (s)
!> \param T Current time (s)
!> \param NM Mesh number

SUBROUTINE CHECK_STABILITY(DT,DT_NEW,T,NM)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
USE FDS_DIAGNOSTICS, ONLY: DIAG_RECORD_NONFINITE
USE CC_SCALARS, ONLY : CHECK_CFLVN_LINKED_CELLS
USE OUTPUT_CLOCKS, ONLY: RAMP_TIME_INDEX,RAMP_DT_INDEX
USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: DT,T
REAL(EB) :: UODX,VODY,WODZ,UVW,UVWMAX,R_DX2,R_DX2_TMP,RDZ2,RDYZ2,VN_TMP,VN_MAX_TMP, &
            VN_MAX_LOC,R_DX2_LOC,MUTRM_LOC, &
            MUTRM,PART_CFL,MU_TMP,UVWMAX_TMP,DT_CLIP,T_NOW
REAL(EB) :: DT_NEW(NMESHES)
INTEGER  :: I,J,K,IW,IIG,JJG,KKG, ICFL_TMP, JCFL_TMP, KCFL_TMP, I_VN_LOC, J_VN_LOC, K_VN_LOC
REAL(EB), PARAMETER :: DT_EPS = 1.E-10_EB
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(RAMPS_TYPE), POINTER :: RP

T_NOW = CURRENT_TIME()

UVWMAX = 0._EB
VN     = 0._EB
MUTRM  = 1.E-9_EB
R_DX2  = 1.E-9_EB
ICFL   = 0; JCFL   = 0; KCFL   = 0
I_VN   = 0; J_VN   = 0; K_VN   = 0

! Determine max CFL number from all grid cells

!$OMP PARALLEL PRIVATE(I,J,K,ICFL_TMP,JCFL_TMP,KCFL_TMP,UODX,VODY,WODZ,UVW,UVWMAX_TMP) &
!$OMP& SHARED(UVWMAX,ICFL,JCFL,KCFL) IF(IBAR*JBAR*KBAR>=16384)
UVWMAX_TMP = 0._EB
!$OMP DO SCHEDULE(STATIC)
DO K=1,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
         UODX = MAXVAL(ABS(US(I-1:I,J,K)))*RDX(I)
         VODY = MAXVAL(ABS(VS(I,J-1:J,K)))*RDY(J)
         WODZ = MAXVAL(ABS(WS(I,J,K-1:K)))*RDZ(K)
         SELECT CASE (CFL_VELOCITY_NORM)
            CASE(0) ; UVW = MAX(UODX,VODY,WODZ) + ABS(DS(I,J,K))
            CASE(1) ; UVW = UODX + VODY + WODZ  + ABS(DS(I,J,K))
            CASE(2) ; UVW = SQRT(UODX**2+VODY**2+WODZ**2) + ABS(DS(I,J,K))
         END SELECT
         IF (.NOT.IEEE_IS_FINITE(UVW)) THEN
            IF (.NOT.IEEE_IS_FINITE(US(I,J,K)) .OR. .NOT.IEEE_IS_FINITE(US(I-1,J,K))) THEN
               CALL DIAG_RECORD_NONFINITE(NM,I,J,K,'US')
            ELSEIF (.NOT.IEEE_IS_FINITE(VS(I,J,K)) .OR. .NOT.IEEE_IS_FINITE(VS(I,J-1,K))) THEN
               CALL DIAG_RECORD_NONFINITE(NM,I,J,K,'VS')
            ELSEIF (.NOT.IEEE_IS_FINITE(WS(I,J,K)) .OR. .NOT.IEEE_IS_FINITE(WS(I,J,K-1))) THEN
               CALL DIAG_RECORD_NONFINITE(NM,I,J,K,'WS')
            ELSE
               CALL DIAG_RECORD_NONFINITE(NM,I,J,K,'DS')
            ENDIF
            CYCLE
         ENDIF
         IF (UVW>=UVWMAX_TMP) THEN
            UVWMAX_TMP = UVW
            ICFL_TMP = I
            JCFL_TMP = J
            KCFL_TMP = K
         ENDIF
      ENDDO
   ENDDO
ENDDO
!$OMP END DO
!$OMP CRITICAL
IF(UVWMAX_TMP>UVWMAX) THEN
   UVWMAX = UVWMAX_TMP
   ICFL = ICFL_TMP
   JCFL = JCFL_TMP
   KCFL = KCFL_TMP
ENDIF
!$OMP END CRITICAL
!$OMP END PARALLEL

HEAT_TRANSFER_IF: IF (CHECK_HT) THEN
   WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC=>WALL(IW)
      IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE WALL_LOOP
      BC=>BOUNDARY_COORD(WC%BC_INDEX)
      B1=>BOUNDARY_PROP1(WC%B1_INDEX)
      IIG = BC%IIG
      JJG = BC%JJG
      KKG = BC%KKG
      UVW = (ABS(B1%Q_CON_F)/B1%RHO_F)**ONTH * 2._EB*B1%RDN
      IF (UVW>=UVWMAX) THEN
         UVWMAX = UVW
         ICFL=IIG
         JCFL=JJG
         KCFL=KKG
      ENDIF
   ENDDO WALL_LOOP
ENDIF HEAT_TRANSFER_IF

CFL = DT*UVWMAX
! Include surface vegetation drag if necessary
IF (DRAG_UVWMAX>0._EB) PART_UVWMAX = MAX(PART_UVWMAX,DRAG_UVWMAX)
PART_CFL = DT*PART_UVWMAX

! Determine max Von Neumann Number for fine grid calcs

PARABOLIC_IF: IF (CHECK_VN) THEN

   VN_MAX_TMP = 0._EB
   !$OMP PARALLEL PRIVATE(I,J,K,RDZ2,RDYZ2,MU_TMP,R_DX2_TMP,VN_TMP,VN_MAX_LOC,R_DX2_LOC,MUTRM_LOC, &
   !$OMP& I_VN_LOC,J_VN_LOC,K_VN_LOC) SHARED(VN_MAX_TMP,R_DX2,MUTRM,I_VN,J_VN,K_VN) IF(IBAR*JBAR*KBAR>=16384)
   VN_MAX_LOC = 0._EB
   R_DX2_LOC  = 1.E-9_EB
   MUTRM_LOC  = 1.E-9_EB
   I_VN_LOC   = 0; J_VN_LOC = 0; K_VN_LOC = 0
   !$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      RDZ2 = RDZ(K)**2
      DO J=1,JBAR
         IF (TWO_D) THEN
            RDYZ2 = RDZ2
         ELSE
            RDYZ2 = RDY(J)**2 + RDZ2
         ENDIF
         I_LOOP: DO I=1,IBAR
            IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE I_LOOP
            MU_TMP = MAX(D_Z_MAX(I,J,K),MU(I,J,K)/RHOS(I,J,K))
            R_DX2_TMP = RDX(I)**2 + RDYZ2
            VN_TMP = R_DX2_TMP*MU_TMP
            IF (.NOT.IEEE_IS_FINITE(VN_TMP)) THEN
               CALL DIAG_RECORD_NONFINITE(NM,I,J,K,'RHOS')
               CYCLE I_LOOP
            ENDIF
            IF (VN_TMP>=VN_MAX_LOC) THEN
               VN_MAX_LOC = VN_TMP
               R_DX2_LOC  = R_DX2_TMP
               MUTRM_LOC  = MU_TMP
               I_VN_LOC = I
               J_VN_LOC = J
               K_VN_LOC = K
            ENDIF
         ENDDO I_LOOP
      ENDDO
   ENDDO
   !$OMP END DO
   !$OMP CRITICAL
   IF (VN_MAX_LOC>VN_MAX_TMP) THEN
      VN_MAX_TMP = VN_MAX_LOC
      R_DX2      = R_DX2_LOC
      MUTRM      = MUTRM_LOC
      I_VN       = I_VN_LOC
      J_VN       = J_VN_LOC
      K_VN       = K_VN_LOC
   ENDIF
   !$OMP END CRITICAL
   !$OMP END PARALLEL

   VN = DT*2._EB*VN_MAX_TMP

ENDIF PARABOLIC_IF

IF (CC_IBM) THEN
   T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW
   CALL CHECK_CFLVN_LINKED_CELLS(NM,DT,UVWMAX,R_DX2,MUTRM)
   T_NOW = CURRENT_TIME()
ENDIF

! Attempt DT restriction to avoid clippings

DT_CLIP = HUGE(1._EB)
IF (CLIP_RHOMIN .OR. CLIP_RHOMAX) THEN
   IF (DT_RESTRICT_COUNT>=CLIP_DT_RESTRICTIONS_MAX) THEN
      IF (CLIP_RHOMIN) WRITE(LU_ERR,'(A,F8.3,A,I0)') 'WARNING: Minimum density, ',RHOMIN,' kg/m3, clipped in Mesh ',NM
      IF (CLIP_RHOMAX) WRITE(LU_ERR,'(A,F8.3,A,I0)') 'WARNING: Maximum density, ',RHOMAX,' kg/m3, clipped in Mesh ',NM
   ELSE
      CFL = HUGE(1._EB)
      DT_CLIP = DT
      DT_RESTRICT_COUNT = DT_RESTRICT_COUNT + 1
      DT_RESTRICT_STORE = MAX(DT_RESTRICT_STORE,DT_RESTRICT_COUNT)
   ENDIF
ENDIF

RAMP_TIME_IF: IF (RAMP_TIME_INDEX>0) THEN

   ! User-specified time increments

   RP=>RAMPS(RAMP_TIME_INDEX)
   IF (ICYC==RP%NUMBER_DATA_POINTS) THEN
      DT_NEW(NM) = T_END - RP%INDEPENDENT_DATA(ICYC)
   ELSEIF (ICYC<=RP%NUMBER_DATA_POINTS-1) THEN
      DT_NEW(NM) = RP%INDEPENDENT_DATA(ICYC+1) - RP%INDEPENDENT_DATA(ICYC)
   ELSE
      DT_NEW(NM) = MAX(0._EB,T_END - T)
   ENDIF
   CHANGE_TIME_STEP_INDEX(NM) = 1

ELSE RAMP_TIME_IF

   ! Adjust time step size if necessary

   IF ((CFL<CFL_MAX .AND. VN<VN_MAX .AND. PART_CFL<PARTICLE_CFL_MAX) .OR. LOCK_TIME_STEP) THEN
      DT_NEW(NM) = DT
      IF (CFL<=CFL_MIN .AND. VN<VN_MIN .AND. PART_CFL<PARTICLE_CFL_MIN .AND. .NOT.LOCK_TIME_STEP) THEN
         SELECT CASE (RESTRICT_TIME_STEP)
            CASE (.TRUE.);  DT_NEW(NM) = MIN(1.1_EB*DT,DT_INITIAL)
            CASE (.FALSE.); DT_NEW(NM) =     1.1_EB*DT
         END SELECT
         CHANGE_TIME_STEP_INDEX(NM) = 1
      ENDIF
   ELSE
      DT_NEW(NM) = 0.9_EB*MIN( CFL_MAX/MAX(UVWMAX,DT_EPS)               , &
                               VN_MAX/(2._EB*R_DX2*MAX(MUTRM,DT_EPS))   , &
                               PARTICLE_CFL_MAX/MAX(PART_UVWMAX,DT_EPS) , &
                               DT_CLIP)
      CHANGE_TIME_STEP_INDEX(NM) = -1
   ENDIF

   IF (RAMP_DT_INDEX > 0) DT_NEW(NM) = MIN(DT_NEW(NM),EVALUATE_RAMP(T,RAMP_DT_INDEX))

ENDIF RAMP_TIME_IF

T_USED(4)=T_USED(4)+CURRENT_TIME()-T_NOW

END SUBROUTINE CHECK_STABILITY


!> \brief Add baroclinic term to the momentum equation
!> \param T Current time (s)
!> \param NM Mesh number

SUBROUTINE BAROCLINIC_CORRECTION(T,NM,COMPUTE_REGION)

USE CC_SCALARS, ONLY: CC_BAROCLINIC_CORRECTION
REAL(EB), INTENT(IN) :: T
INTEGER, INTENT(IN) :: NM
INTEGER, INTENT(IN), OPTIONAL :: COMPUTE_REGION
REAL(EB), POINTER, DIMENSION(:,:,:) :: RHOP,HP,P
INTEGER  :: I,J,K,REGION
REAL(EB) :: T_NOW,F_NEW,R0,R1

IF (SOLID_PHASE_ONLY .OR. FREEZE_VELOCITY) RETURN

T_NOW = CURRENT_TIME()
REGION = 0
IF (PRESENT(COMPUTE_REGION)) REGION = COMPUTE_REGION

CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   RHOP=>RHO
   HP => H
ELSE
   RHOP=>RHOS
   HP => HS
ENDIF

! Split boundary-shell (REGION=1) / interior-bulk (REGION=2) path: computes P=HP-KRES inline
! without touching WORK1 so VELOCITY_FLUX(REGION=2) retains TXY intact in WORK1.
IF (REGION==1) THEN
   CALL APPLY_BARO_X_BOX(0, IBAR,   1, JBAR,   1,      2)
   CALL APPLY_BARO_X_BOX(0, IBAR,   1, JBAR,   KBAR-1, KBAR)
   CALL APPLY_BARO_X_BOX(0, IBAR,   1, 2,      3,      KBAR-2)
   CALL APPLY_BARO_X_BOX(0, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_BARO_X_BOX(0, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_BARO_X_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   IF (.NOT.TWO_D) THEN
      CALL APPLY_BARO_Y_BOX(1, IBAR,   0, JBAR,   1,      2)
      CALL APPLY_BARO_Y_BOX(1, IBAR,   0, JBAR,   KBAR-1, KBAR)
      CALL APPLY_BARO_Y_BOX(1, IBAR,   0, 2,      3,      KBAR-2)
      CALL APPLY_BARO_Y_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
      CALL APPLY_BARO_Y_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
      CALL APPLY_BARO_Y_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)
   ENDIF

   CALL APPLY_BARO_Z_BOX(1, IBAR,   1, JBAR,   0,      2)
   CALL APPLY_BARO_Z_BOX(1, IBAR,   1, JBAR,   KBAR-1, KBAR)
   CALL APPLY_BARO_Z_BOX(1, IBAR,   1, 2,      3,      KBAR-2)
   CALL APPLY_BARO_Z_BOX(1, IBAR,   JBAR-1, JBAR, 3,   KBAR-2)
   CALL APPLY_BARO_Z_BOX(1, 2,      3, JBAR-2, 3,      KBAR-2)
   CALL APPLY_BARO_Z_BOX(IBAR-1, IBAR, 3, JBAR-2, 3,   KBAR-2)

   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   RETURN
ELSEIF (REGION==2) THEN
   P => WORK1
   !$OMP PARALLEL PRIVATE(I,J,K,F_NEW,R0,R1) IF(IBAR*JBAR*KBAR>=16384)
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-1
      DO J=3,JBAR-1
         DO I=3,IBAR-1
            P(I,J,K) = HP(I,J,K) - KRES(I,J,K)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            R0 = RHOP(I,J,K); R1 = RHOP(I+1,J,K)
            F_NEW = (P(I,J,K)+P(I+1,J,K))*(R1-R0)*RDXN(I)/(R1+R0)
            FVX_B(I,J,K) = F_NEW
            FVX(I,J,K)   = FVX(I,J,K) + F_NEW
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   IF (.NOT.TWO_D) THEN
      !$OMP DO SCHEDULE(STATIC)
      DO K=3,KBAR-2
         DO J=3,JBAR-2
            DO I=3,IBAR-2
               R0 = RHOP(I,J,K); R1 = RHOP(I,J+1,K)
               F_NEW = (P(I,J,K)+P(I,J+1,K))*(R1-R0)*RDYN(J)/(R1+R0)
               FVY_B(I,J,K) = F_NEW
               FVY(I,J,K)   = FVY(I,J,K) + F_NEW
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
   ENDIF
   !$OMP DO SCHEDULE(STATIC)
   DO K=3,KBAR-2
      DO J=3,JBAR-2
         DO I=3,IBAR-2
            R0 = RHOP(I,J,K); R1 = RHOP(I,J,K+1)
            F_NEW = (P(I,J,K)+P(I,J,K+1))*(R1-R0)*RDZN(K)/(R1+R0)
            FVZ_B(I,J,K) = F_NEW
            FVZ(I,J,K)   = FVZ(I,J,K) + F_NEW
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   !$OMP END PARALLEL
   BAROCLINIC_TERMS_ATTACHED = .TRUE.
   T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW
   RETURN
ENDIF

! If the baroclinic torque term has been added to the momentum equation RHS, subtract it off.

! Exact algebraic cancellation of (p_0*rho_1 + p_1*rho_0)*(1/rho_1 - 1/rho_0)/(rho_0 + rho_1)
! with p = rho*(H - K) yields ((H_0 - K_0) + (H_1 - K_1))*(rho_1 - rho_0)/(rho_0 + rho_1):
! avoids 1/rho division pass and eliminates floating-point cancellation in d(1/rho).

P => WORK1 ! holds H - KRES

IF (BAROCLINIC_TERMS_ATTACHED .AND. CC_IBM) THEN
   FVX = FVX - FVX_B
   FVY = FVY - FVY_B
   FVZ = FVZ - FVZ_B
ENDIF

! Compute H - KRES in each grid cell

!$OMP PARALLEL PRIVATE(I,J,K,F_NEW,R0,R1)
!$OMP DO SCHEDULE(STATIC)
DO K=0,KBP1
   DO J=0,JBP1
      DO I=0,IBP1
         P(I,J,K) = HP(I,J,K) - KRES(I,J,K)
      ENDDO
   ENDDO
ENDDO
!$OMP END DO

! Compute baroclinic term in the x momentum equation, p*d/dx(1/rho)

!$OMP DO SCHEDULE(STATIC)
DO K=1,KBAR
   DO J=1,JBAR
      IF (BAROCLINIC_TERMS_ATTACHED .AND. .NOT.CC_IBM) THEN
         DO I=0,IBAR
            R0 = RHOP(I,J,K); R1 = RHOP(I+1,J,K)
            F_NEW = (P(I,J,K)+P(I+1,J,K))*(R1-R0)*RDXN(I)/(R1+R0)
            FVX(I,J,K) = FVX(I,J,K) - FVX_B(I,J,K) + F_NEW
            FVX_B(I,J,K) = F_NEW
         ENDDO
      ELSE
         DO I=0,IBAR
            R0 = RHOP(I,J,K); R1 = RHOP(I+1,J,K)
            F_NEW = (P(I,J,K)+P(I+1,J,K))*(R1-R0)*RDXN(I)/(R1+R0)
            FVX_B(I,J,K) = F_NEW
            FVX(I,J,K) = FVX(I,J,K) + F_NEW
         ENDDO
      ENDIF
   ENDDO
ENDDO
!$OMP END DO NOWAIT

! Compute baroclinic term in the y momentum equation, p*d/dy(1/rho)

IF (.NOT.TWO_D) THEN
!$OMP DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=0,JBAR
         IF (BAROCLINIC_TERMS_ATTACHED .AND. .NOT.CC_IBM) THEN
            DO I=1,IBAR
               R0 = RHOP(I,J,K); R1 = RHOP(I,J+1,K)
               F_NEW = (P(I,J,K)+P(I,J+1,K))*(R1-R0)*RDYN(J)/(R1+R0)
               FVY(I,J,K) = FVY(I,J,K) - FVY_B(I,J,K) + F_NEW
               FVY_B(I,J,K) = F_NEW
            ENDDO
         ELSE
            DO I=1,IBAR
               R0 = RHOP(I,J,K); R1 = RHOP(I,J+1,K)
               F_NEW = (P(I,J,K)+P(I,J+1,K))*(R1-R0)*RDYN(J)/(R1+R0)
               FVY_B(I,J,K) = F_NEW
               FVY(I,J,K) = FVY(I,J,K) + F_NEW
            ENDDO
         ENDIF
      ENDDO
   ENDDO
!$OMP END DO NOWAIT
ENDIF

! Compute baroclinic term in the z momentum equation, p*d/dz(1/rho)

!$OMP DO SCHEDULE(STATIC)
DO K=0,KBAR
   DO J=1,JBAR
      IF (BAROCLINIC_TERMS_ATTACHED .AND. .NOT.CC_IBM) THEN
         DO I=1,IBAR
            R0 = RHOP(I,J,K); R1 = RHOP(I,J,K+1)
            F_NEW = (P(I,J,K)+P(I,J,K+1))*(R1-R0)*RDZN(K)/(R1+R0)
            FVZ(I,J,K) = FVZ(I,J,K) - FVZ_B(I,J,K) + F_NEW
            FVZ_B(I,J,K) = F_NEW
         ENDDO
      ELSE
         DO I=1,IBAR
            R0 = RHOP(I,J,K); R1 = RHOP(I,J,K+1)
            F_NEW = (P(I,J,K)+P(I,J,K+1))*(R1-R0)*RDZN(K)/(R1+R0)
            FVZ_B(I,J,K) = F_NEW
            FVZ(I,J,K) = FVZ(I,J,K) + F_NEW
         ENDDO
      ENDIF
   ENDDO
ENDDO
!$OMP END DO NOWAIT
!$OMP END PARALLEL

T_USED(4) = T_USED(4) + CURRENT_TIME() - T_NOW

IF(CC_IBM) CALL CC_BAROCLINIC_CORRECTION(T,NM)

BAROCLINIC_TERMS_ATTACHED = .TRUE.

CONTAINS

SUBROUTINE APPLY_BARO_X_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
REAL(EB) :: L_R0,L_R1,L_P0,L_P1,L_FNEW
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK,L_R0,L_R1,L_P0,L_P1,L_FNEW) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         L_R0 = RHOP(II,JJ,KK); L_R1 = RHOP(II+1,JJ,KK)
         L_P0 = HP(II,JJ,KK)   - KRES(II,JJ,KK)
         L_P1 = HP(II+1,JJ,KK) - KRES(II+1,JJ,KK)
         L_FNEW = (L_P0+L_P1)*(L_R1-L_R0)*RDXN(II)/(L_R1+L_R0)
         FVX_B(II,JJ,KK) = L_FNEW
         FVX(II,JJ,KK)   = FVX(II,JJ,KK) + L_FNEW
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_BARO_X_BOX

SUBROUTINE APPLY_BARO_Y_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
REAL(EB) :: L_R0,L_R1,L_P0,L_P1,L_FNEW
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK,L_R0,L_R1,L_P0,L_P1,L_FNEW) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         L_R0 = RHOP(II,JJ,KK); L_R1 = RHOP(II,JJ+1,KK)
         L_P0 = HP(II,JJ,KK)   - KRES(II,JJ,KK)
         L_P1 = HP(II,JJ+1,KK) - KRES(II,JJ+1,KK)
         L_FNEW = (L_P0+L_P1)*(L_R1-L_R0)*RDYN(JJ)/(L_R1+L_R0)
         FVY_B(II,JJ,KK) = L_FNEW
         FVY(II,JJ,KK)   = FVY(II,JJ,KK) + L_FNEW
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_BARO_Y_BOX

SUBROUTINE APPLY_BARO_Z_BOX(I1,I2,J1,J2,K1,K2)
INTEGER, INTENT(IN) :: I1,I2,J1,J2,K1,K2
INTEGER :: II,JJ,KK
REAL(EB) :: L_R0,L_R1,L_P0,L_P1,L_FNEW
IF (I1>I2 .OR. J1>J2 .OR. K1>K2) RETURN
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(II,JJ,KK,L_R0,L_R1,L_P0,L_P1,L_FNEW) IF((I2-I1+1)*(J2-J1+1)*(K2-K1+1)>=16384)
DO KK=K1,K2
   DO JJ=J1,J2
      DO II=I1,I2
         L_R0 = RHOP(II,JJ,KK); L_R1 = RHOP(II,JJ,KK+1)
         L_P0 = HP(II,JJ,KK)   - KRES(II,JJ,KK)
         L_P1 = HP(II,JJ,KK+1) - KRES(II,JJ,KK+1)
         L_FNEW = (L_P0+L_P1)*(L_R1-L_R0)*RDZN(KK)/(L_R1+L_R0)
         FVZ_B(II,JJ,KK) = L_FNEW
         FVZ(II,JJ,KK)   = FVZ(II,JJ,KK) + L_FNEW
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO
END SUBROUTINE APPLY_BARO_Z_BOX

END SUBROUTINE BAROCLINIC_CORRECTION


!> \brief Recompute velocities on wall cells
!> \param DT Time step (s)
!> \param STORE_UN Flag indicating whether normal velocity component is to be saved
!> \details Ensure that the correct normal derivative of H is used on the projection. It is only used when the Poisson equation
!> for the pressure is solved .NOT. PRES_ON_WHOLE_DOMAIN (i.e. using the GLMAT solver).

SUBROUTINE WALL_VELOCITY_NO_GRADH(DT,STORE_UN)

REAL(EB), INTENT(IN) :: DT
LOGICAL, INTENT(IN) :: STORE_UN
INTEGER :: II,JJ,KK,IIG,JJG,KKG,IOR,IW,N_INTERNAL_WALL_CELLS_AUX,IC,ICG
REAL(EB) :: VEL_N
TYPE (WALL_TYPE), POINTER :: WC
REAL(EB), SAVE, ALLOCATABLE, DIMENSION(:) :: UN_WALLS
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

N_INTERNAL_WALL_CELLS_AUX=0
IF (.NOT.PRES_ON_WHOLE_DOMAIN) N_INTERNAL_WALL_CELLS_AUX=N_INTERNAL_WALL_CELLS

STORE_UN_COND : IF ( STORE_UN .AND. CORRECTOR) THEN

   ! These velocities from the beginning of step are needed for the velocity fix on wall cells at the corrector
   ! phase (i.e. the loops in VELOCITY_CORRECTOR will change U,V,W to wrong reults using (HP1-HP)/DX gradients,
   ! when the pressure solver in the GLMAT solver.

   IF (.NOT.ALLOCATED(UN_WALLS)) THEN
      ALLOCATE(UN_WALLS(1:N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX))
   ELSEIF (SIZE(UN_WALLS) < N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX) THEN
      DEALLOCATE(UN_WALLS)
      ALLOCATE(UN_WALLS(1:N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX))
   ENDIF
   UN_WALLS(1:N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX) = 0._EB

   STORE_LOOP : DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX

      WC => WALL(IW)
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      IIG= BC%IIG; JJG= BC%JJG; KKG= BC%KKG; IOR= BC%IOR

      SELECT CASE(IOR)
      CASE( IAXIS)
         UN_WALLS(IW) = U(IIG-1,JJG  ,KKG  )
      CASE(-IAXIS)
         UN_WALLS(IW) = U(IIG  ,JJG  ,KKG  )
      CASE( JAXIS)
         UN_WALLS(IW) = V(IIG  ,JJG-1,KKG  )
      CASE(-JAXIS)
         UN_WALLS(IW) = V(IIG  ,JJG  ,KKG  )
      CASE( KAXIS)
         UN_WALLS(IW) = W(IIG  ,JJG  ,KKG-1)
      CASE(-KAXIS)
         UN_WALLS(IW) = W(IIG  ,JJG  ,KKG  )
      END SELECT

   ENDDO STORE_LOOP

   RETURN

ENDIF STORE_UN_COND

! Case of not storing, recompute INTERNAL_WALL_CELL velocities, taking into acct that DHDN=0._EB:

PREDICTOR_COND : IF (PREDICTOR) THEN

   WALL_CELL_LOOP_1: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX

      WC => WALL(IW)
      IF ( .NOT. (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .OR. WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR.  &
                  WC%BOUNDARY_TYPE==MIRROR_BOUNDARY) ) CYCLE

      BC => BOUNDARY_COORD(WC%BC_INDEX)
      II  = BC%II; JJ  = BC%JJ; KK  = BC%KK; IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
      IC  = CELL_INDEX(II,JJ,KK)
      ICG = CELL_INDEX(IIG,JJG,KKG)

      IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .AND. .NOT.CELL(ICG)%SOLID .AND. .NOT.CELL(IC)%SOLID) CYCLE

      IOR = BC%IOR

      SELECT CASE(IOR)
      CASE( IAXIS)
         US(IIG-1,JJG  ,KKG  ) = (U(IIG-1,JJG  ,KKG  ) - DT*( FVX(IIG-1,JJG  ,KKG  ) ))
      CASE(-IAXIS)
         US(IIG  ,JJG  ,KKG  ) = (U(IIG  ,JJG  ,KKG  ) - DT*( FVX(IIG  ,JJG  ,KKG  ) ))
      CASE( JAXIS)
         VS(IIG  ,JJG-1,KKG  ) = (V(IIG  ,JJG-1,KKG  ) - DT*( FVY(IIG  ,JJG-1,KKG  ) ))
      CASE(-JAXIS)
         VS(IIG  ,JJG  ,KKG  ) = (V(IIG  ,JJG  ,KKG  ) - DT*( FVY(IIG  ,JJG  ,KKG  ) ))
      CASE( KAXIS)
         WS(IIG  ,JJG  ,KKG-1) = (W(IIG  ,JJG  ,KKG-1) - DT*( FVZ(IIG  ,JJG  ,KKG-1) ))
      CASE(-KAXIS)
         WS(IIG  ,JJG  ,KKG  ) = (W(IIG  ,JJG  ,KKG  ) - DT*( FVZ(IIG  ,JJG  ,KKG  ) ))
      END SELECT

   ENDDO WALL_CELL_LOOP_1

ELSE ! Corrector

  ! Loop internal wall cells -> on OBST surfaces:

  WALL_CELL_LOOP_2: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX

     WC => WALL(IW)
     IF ( .NOT. (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .OR. WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR.  &
                 WC%BOUNDARY_TYPE==MIRROR_BOUNDARY) ) CYCLE

     BC => BOUNDARY_COORD(WC%BC_INDEX)
     II  = BC%II
     JJ  = BC%JJ
     KK  = BC%KK
     IIG = BC%IIG
     JJG = BC%JJG
     KKG = BC%KKG
     IC  = CELL_INDEX(II,JJ,KK)
     ICG = CELL_INDEX(IIG,JJG,KKG)

     IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .AND. .NOT.CELL(ICG)%SOLID .AND. .NOT.CELL(IC)%SOLID) CYCLE

     IOR = BC%IOR
     VEL_N = UN_WALLS(IW)

     SELECT CASE(IOR)
     CASE( IAXIS)
         U(IIG-1,JJG  ,KKG  ) = 0.5_EB*(VEL_N + US(IIG-1,JJG  ,KKG  ) - DT*( FVX(IIG-1,JJG  ,KKG  )  ))
     CASE(-IAXIS)
         U(IIG  ,JJG  ,KKG  ) = 0.5_EB*(VEL_N + US(IIG  ,JJG  ,KKG  ) - DT*( FVX(IIG  ,JJG  ,KKG  )  ))
     CASE( JAXIS)
         V(IIG  ,JJG-1,KKG  ) = 0.5_EB*(VEL_N + VS(IIG  ,JJG-1,KKG  ) - DT*( FVY(IIG  ,JJG-1,KKG  )  ))
     CASE(-JAXIS)
         V(IIG  ,JJG  ,KKG  ) = 0.5_EB*(VEL_N + VS(IIG  ,JJG  ,KKG  ) - DT*( FVY(IIG  ,JJG  ,KKG  )  ))
     CASE( KAXIS)
         W(IIG  ,JJG  ,KKG-1) = 0.5_EB*(VEL_N + WS(IIG  ,JJG  ,KKG-1) - DT*( FVZ(IIG  ,JJG  ,KKG-1)  ))
     CASE(-KAXIS)
         W(IIG  ,JJG  ,KKG  ) = 0.5_EB*(VEL_N + WS(IIG  ,JJG  ,KKG  ) - DT*( FVZ(IIG  ,JJG  ,KKG  )  ))
     END SELECT

  ENDDO WALL_CELL_LOOP_2

ENDIF PREDICTOR_COND

END SUBROUTINE WALL_VELOCITY_NO_GRADH


LOGICAL FUNCTION VELO_USE_ZSLAB_FUSION()

CHARACTER(LEN=16) :: ENV_VAL
INTEGER :: ENV_LEN,ENV_STAT

IF (.NOT.VELO_ZSLAB_ENV_CHECKED) THEN
   VELO_ZSLAB_ENV_CHECKED = .TRUE.
   VELO_ZSLAB_ENABLED     = .TRUE.
   CALL GET_ENVIRONMENT_VARIABLE('FDS_ZSLAB_FUSION',ENV_VAL,LENGTH=ENV_LEN,STATUS=ENV_STAT)
   IF (ENV_STAT==0 .AND. ENV_LEN>0) THEN
      SELECT CASE(TRIM(ADJUSTL(ENV_VAL)))
         CASE('0','false','FALSE','off','OFF','no','NO')
            VELO_ZSLAB_ENABLED = .FALSE.
         CASE('1','true','TRUE','on','ON','yes','YES')
            VELO_ZSLAB_ENABLED = .TRUE.
      END SELECT
   ENDIF
ENDIF

VELO_USE_ZSLAB_FUSION = VELO_ZSLAB_ENABLED

END FUNCTION VELO_USE_ZSLAB_FUSION


PURE SUBROUTINE VELOCITY_FLUX_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
   UU,VV,WW,MU,DP,RHOP,RDX,RDY,RDZ,RDXN,RDYN,RDZN,RHO_0,GX,GY,GZ,FVX,FVY,FVZ, &
   OMX_B,OMY_B,TXZ_B,TYZ_B,TZZ_B,OMZ_R,TXY_R,TXX_R,TYY_M)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI
REAL(EB), INTENT(IN) :: UU(-1:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: VV( 0:IBP1,-1:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: WW( 0:IBP1,0:JBP1,-1:KBP1)
REAL(EB), INTENT(IN) :: MU( 0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: DP( 0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: RDX(0:IBP1),RDY(0:JBP1),RDZ(0:KBP1)
REAL(EB), INTENT(IN) :: RDXN(0:IBAR),RDYN(0:JBAR),RDZN(0:KBAR)
REAL(EB), INTENT(IN) :: RHO_0(0:KBP1),GX(0:IBAR),GY(0:IBAR),GZ(0:IBAR)
REAL(EB), INTENT(INOUT) :: FVX(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: FVY(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: FVZ(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: OMX_B(0:IBAR,0:JBAR,2),OMY_B(0:IBAR,0:JBAR,2)
REAL(EB), INTENT(INOUT) :: TXZ_B(0:IBAR,0:JBAR,2),TYZ_B(0:IBAR,0:JBAR,2)
REAL(EB), INTENT(INOUT) :: TZZ_B(1:IBAR,1:JBAR)
REAL(EB), INTENT(INOUT) :: OMZ_R(0:IBAR,2),TXY_R(0:IBAR,2)
REAL(EB), INTENT(INOUT) :: TXX_R(0:IBP1),TYY_M(1:IBAR)

INTEGER :: I,J,K,K0,P_PREV,P_CUR,P_TMP,J_PRV,J_CUR,J_TMP
REAL(EB) :: DUDX,DVDY,DWDZ,DUDY,DVDX,DUDZ,DWDX,DVDZ,DWDY,MUX,MUY,MUZ, &
            UP,UM,VP,VM,WP,WM,WOMY,VOMZ,WOMX,UOMZ,UOMY,VOMX,RRHO, &
            DTXXDX,DTXYDY,DTXZDZ,DTXYDX,DTYYDY,DTYZDZ,DTXZDX,DTYZDY,DTZZDZ,VTRM, &
            TZZ_M,TZZ_P,TYY_P_VAL,RHO_0_MID,RDZN_K,RDYN_J,RDZ_K,RDY_J,RHO0_K

! Prime bottom face plane K0 = K_LO - 1 into slab slot 1

K0 = K_LO - 1
RDZN_K = RDZN(K0)
DO J=0,JBAR
   RDYN_J = RDYN(J)
   DO I=0,IBAR
      DUDZ = RDZN_K *(UU(I,J,K0+1)-UU(I,J,K0))
      DWDX = RDXN(I)*(WW(I+1,J,K0)-WW(I,J,K0))
      DVDZ = RDZN_K *(VV(I,J,K0+1)-VV(I,J,K0))
      DWDY = RDYN_J *(WW(I,J+1,K0)-WW(I,J,K0))
      OMX_B(I,J,1) = DWDY - DVDZ
      OMY_B(I,J,1) = DUDZ - DWDX
      MUX = 0.25_EB*(MU(I,J+1,K0)+MU(I,J,K0)+MU(I,J,K0+1)+MU(I,J+1,K0+1))
      MUY = 0.25_EB*(MU(I+1,J,K0)+MU(I,J,K0)+MU(I,J,K0+1)+MU(I+1,J,K0+1))
      TXZ_B(I,J,1) = MUY*(DUDZ + DWDX)
      TYZ_B(I,J,1) = MUX*(DVDZ + DWDY)
   ENDDO
ENDDO

! Thread owning K_LO == 1 also emits FVZ(:,:,0) and primes TZZ_B at K = 1;
! other threads prime TZZ_B at K = K_LO.

IF (K_LO == 1) THEN
   RHO_0_MID = 0.5_EB*(RHO_0(0)+RHO_0(1))
   DO J=1,JBAR
      RDY_J = RDY(J)
      DO I=1,IBAR
         DUDX  = (UU(I,J,0)-UU(I-1,J,0))*RDX(I)
         DVDY  = (VV(I,J,0)-VV(I,J-1,0))*RDY_J
         TZZ_M = MU(I,J,0)*( FOTH*DP(I,J,0) - 2._EB*(DUDX+DVDY) )
         DUDX  = (UU(I,J,1)-UU(I-1,J,1))*RDX(I)
         DVDY  = (VV(I,J,1)-VV(I,J-1,1))*RDY_J
         TZZ_P = MU(I,J,1)*( FOTH*DP(I,J,1) - 2._EB*(DUDX+DVDY) )
         TZZ_B(I,J) = TZZ_P
         UP     = UU(I,J,0)   + UU(I,J,1)
         UM     = UU(I-1,J,0) + UU(I-1,J,1)
         VP     = VV(I,J,0)   + VV(I,J,1)
         VM     = VV(I,J-1,0) + VV(I,J-1,1)
         UOMY   = UP*OMY_B(I,J,1) + UM*OMY_B(I-1,J,1)
         VOMX   = VP*OMX_B(I,J,1) + VM*OMX_B(I,J-1,1)
         RRHO   = 2._EB/(RHOP(I,J,0)+RHOP(I,J,1))
         DTXZDX = RDX(I) *(TXZ_B(I,J,1)-TXZ_B(I-1,J,1))
         DTYZDY = RDY_J  *(TYZ_B(I,J,1)-TYZ_B(I,J-1,1))
         DTZZDZ = RDZN_K *(TZZ_P-TZZ_M)
         VTRM   = DTXZDX + DTYZDY + DTZZDZ
         FVZ(I,J,0) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*RHO_0_MID - VTRM)
      ENDDO
   ENDDO
ELSE
   DO J=1,JBAR
      RDY_J = RDY(J)
      DO I=1,IBAR
         DUDX = (UU(I,J,K_LO)-UU(I-1,J,K_LO))*RDX(I)
         DVDY = (VV(I,J,K_LO)-VV(I,J-1,K_LO))*RDY_J
         TZZ_B(I,J) = MU(I,J,K_LO)*( FOTH*DP(I,J,K_LO) - 2._EB*(DUDX+DVDY) )
      ENDDO
   ENDDO
ENDIF

P_PREV = 1
P_CUR  = 2

! March K = K_LO..K_HI with rolling L1/L2 Z-slab buffers and fused J-row FVX/FVY/FVZ evaluation

DO K=K_LO,K_HI
   RDZ_K     = RDZ(K)
   RDZN_K    = RDZN(K)
   RHO0_K    = RHO_0(K)
   RHO_0_MID = 0.5_EB*(RHO_0(K)+RHO_0(K+1))

   DO I=1,IBAR
      DUDX = (UU(I,0,K)-UU(I-1,0,K))*RDX(I)
      DWDZ = (WW(I,0,K)-WW(I,0,K-1))*RDZ_K
      TYY_M(I) = MU(I,0,K)*( FOTH*DP(I,0,K) - 2._EB*(DUDX+DWDZ) )
   ENDDO

   J_PRV = 1
   J_CUR = 2

   DO J=0,JBAR
      RDYN_J = RDYN(J)

      ! Row J vorticity & shear stress components at plane K
      DO I=0,IBAR
         DUDY = RDYN_J *(UU(I,J+1,K)-UU(I,J,K))
         DVDX = RDXN(I)*(VV(I+1,J,K)-VV(I,J,K))
         DUDZ = RDZN_K *(UU(I,J,K+1)-UU(I,J,K))
         DWDX = RDXN(I)*(WW(I+1,J,K)-WW(I,J,K))
         DVDZ = RDZN_K *(VV(I,J,K+1)-VV(I,J,K))
         DWDY = RDYN_J *(WW(I,J+1,K)-WW(I,J,K))
         OMX_B(I,J,P_CUR) = DWDY - DVDZ
         OMY_B(I,J,P_CUR) = DUDZ - DWDX
         OMZ_R(I,J_CUR)   = DVDX - DUDY
         MUX = 0.25_EB*(MU(I,J+1,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I,J+1,K+1))
         MUY = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J,K+1)+MU(I+1,J,K+1))
         MUZ = 0.25_EB*(MU(I+1,J,K)+MU(I,J,K)+MU(I,J+1,K)+MU(I+1,J+1,K))
         TXY_R(I,J_CUR)   = MUZ*(DVDX + DUDY)
         TXZ_B(I,J,P_CUR) = MUY*(DUDZ + DWDX)
         TYZ_B(I,J,P_CUR) = MUX*(DVDZ + DWDY)
      ENDDO

      IF (J >= 1) THEN
         RDY_J = RDY(J)

         ! FVX(0:IBAR, J, K)
         DO I=0,IBP1
            DVDY = (VV(I,J,K)-VV(I,J-1,K))*RDY_J
            DWDZ = (WW(I,J,K)-WW(I,J,K-1))*RDZ_K
            TXX_R(I) = MU(I,J,K)*( FOTH*DP(I,J,K) - 2._EB*(DVDY+DWDZ) )
         ENDDO
         DO I=0,IBAR
            WP     = WW(I,J,K)   + WW(I+1,J,K)
            WM     = WW(I,J,K-1) + WW(I+1,J,K-1)
            VP     = VV(I,J,K)   + VV(I+1,J,K)
            VM     = VV(I,J-1,K) + VV(I+1,J-1,K)
            WOMY   = WP*OMY_B(I,J,P_CUR) + WM*OMY_B(I,J,P_PREV)
            VOMZ   = VP*OMZ_R(I,J_CUR)   + VM*OMZ_R(I,J_PRV)
            RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I+1,J,K))
            DTXXDX = RDXN(I)*(TXX_R(I+1)-TXX_R(I))
            DTXYDY = RDY_J  *(TXY_R(I,J_CUR)-TXY_R(I,J_PRV))
            DTXZDZ = RDZ_K  *(TXZ_B(I,J,P_CUR)-TXZ_B(I,J,P_PREV))
            VTRM   = DTXXDX + DTXYDY + DTXZDZ
            FVX(I,J,K) = 0.25_EB*(WOMY - VOMZ) - GX(I) + RRHO*(GX(I)*RHO0_K - VTRM)
         ENDDO

         ! FVZ(1:IBAR, J, K) + advance TZZ_B(1:IBAR, J) to plane K+1
         DO I=1,IBAR
            DUDX  = (UU(I,J,K+1)-UU(I-1,J,K+1))*RDX(I)
            DVDY  = (VV(I,J,K+1)-VV(I,J-1,K+1))*RDY_J
            TZZ_P = MU(I,J,K+1)*( FOTH*DP(I,J,K+1) - 2._EB*(DUDX+DVDY) )
            UP     = UU(I,J,K)   + UU(I,J,K+1)
            UM     = UU(I-1,J,K) + UU(I-1,J,K+1)
            VP     = VV(I,J,K)   + VV(I,J,K+1)
            VM     = VV(I,J-1,K) + VV(I,J-1,K+1)
            UOMY   = UP*OMY_B(I,J,P_CUR) + UM*OMY_B(I-1,J,P_CUR)
            VOMX   = VP*OMX_B(I,J,P_CUR) + VM*OMX_B(I,J-1,P_CUR)
            RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I,J,K+1))
            DTXZDX = RDX(I) *(TXZ_B(I,J,P_CUR)-TXZ_B(I-1,J,P_CUR))
            DTYZDY = RDY_J  *(TYZ_B(I,J,P_CUR)-TYZ_B(I,J-1,P_CUR))
            DTZZDZ = RDZN_K *(TZZ_P-TZZ_B(I,J))
            VTRM   = DTXZDX + DTYZDY + DTZZDZ
            FVZ(I,J,K) = 0.25_EB*(VOMX - UOMY) - GZ(I) + RRHO*(GZ(I)*RHO_0_MID - VTRM)
            TZZ_B(I,J) = TZZ_P
         ENDDO
      ENDIF

      ! FVY(1:IBAR, J, K) + advance TYY_M(1:IBAR) to row J+1
      DO I=1,IBAR
         DUDX      = (UU(I,J+1,K)-UU(I-1,J+1,K))*RDX(I)
         DWDZ      = (WW(I,J+1,K)-WW(I,J+1,K-1))*RDZ_K
         TYY_P_VAL = MU(I,J+1,K)*( FOTH*DP(I,J+1,K) - 2._EB*(DUDX+DWDZ) )
         UP     = UU(I,J,K)   + UU(I,J+1,K)
         UM     = UU(I-1,J,K) + UU(I-1,J+1,K)
         WP     = WW(I,J,K)   + WW(I,J+1,K)
         WM     = WW(I,J,K-1) + WW(I,J+1,K-1)
         WOMX   = WP*OMX_B(I,J,P_CUR) + WM*OMX_B(I,J,P_PREV)
         UOMZ   = UP*OMZ_R(I,J_CUR)   + UM*OMZ_R(I-1,J_CUR)
         RRHO   = 2._EB/(RHOP(I,J,K)+RHOP(I,J+1,K))
         DTXYDX = RDX(I) *(TXY_R(I,J_CUR)-TXY_R(I-1,J_CUR))
         DTYYDY = RDYN_J *(TYY_P_VAL-TYY_M(I))
         DTYZDZ = RDZ_K  *(TYZ_B(I,J,P_CUR)-TYZ_B(I,J,P_PREV))
         VTRM   = DTXYDX + DTYYDY + DTYZDZ
         FVY(I,J,K) = 0.25_EB*(UOMZ - WOMX) - GY(I) + RRHO*(GY(I)*RHO0_K - VTRM)
         TYY_M(I) = TYY_P_VAL
      ENDDO

      J_TMP = J_PRV ; J_PRV = J_CUR ; J_CUR = J_TMP
   ENDDO

   P_TMP = P_PREV ; P_PREV = P_CUR ; P_CUR = P_TMP
ENDDO

END SUBROUTINE VELOCITY_FLUX_ZSLAB_CHUNK


SUBROUTINE DEARDORFF_FUSED_DRIVER(M_CUR,UP,VP,WP,UU,VV,WW,RHOP,ZZP,DO_MU_DNS)

TYPE(MESH_TYPE), INTENT(INOUT), TARGET :: M_CUR
REAL(EB), INTENT(IN) :: UP(0:IBP1,0:JBP1,0:KBP1),VP(0:IBP1,0:JBP1,0:KBP1),WP(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: UU(-1:IBP1,0:JBP1,0:KBP1),VV(0:IBP1,-1:JBP1,0:KBP1),WW(0:IBP1,0:JBP1,-1:KBP1)
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOTAL_SCALARS)
LOGICAL, INTENT(IN) :: DO_MU_DNS

INTEGER :: I,J,K,TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,N_TOT,N_TR,N_CELLS
REAL(EB) :: W0,WSIDE,HM,HP
REAL(EB) :: WX_M(1:IBAR),WX_P(1:IBAR),WY_M(1:JBAR),WY_P(1:JBAR),WZ_M(1:KBAR),WZ_P(1:KBAR)

N_TOT   = N_TOTAL_SCALARS
N_TR    = N_TRACKED_SPECIES
N_CELLS = UBOUND(M_CUR%CELL,1)

SELECT CASE(TEST_FILTER_QUADRATURE)
   CASE(TRAPEZOID_QUADRATURE)
      W0 = 0.5_EB
   CASE(SIMPSON_QUADRATURE)
      W0 = 4._EB/6._EB
   CASE(MIDPOINT_QUADRATURE)
      W0 = 1._EB/3._EB
   CASE DEFAULT
      W0 = 0.5_EB
END SELECT
WSIDE = 1._EB - W0

DO I=1,IBAR
   HM = M_CUR%DXN(I-1) ; HP = M_CUR%DXN(I)
   WX_M(I) = WSIDE*HP/(HM + HP)
   WX_P(I) = WSIDE*HM/(HM + HP)
ENDDO
DO J=1,JBAR
   HM = M_CUR%DYN(J-1) ; HP = M_CUR%DYN(J)
   WY_M(J) = WSIDE*HP/(HM + HP)
   WY_P(J) = WSIDE*HM/(HM + HP)
ENDDO
DO K=1,KBAR
   HM = M_CUR%DZN(K-1) ; HP = M_CUR%DZN(K)
   WZ_M(K) = WSIDE*HP/(HM + HP)
   WZ_P(K) = WSIDE*HM/(HM + HP)
ENDDO

!$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI) IF(IBAR*JBAR*KBAR>=16384)
TID = 0 ; NTHREADS = 1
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
   CALL DEARDORFF_FUSED_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,I_MAX_TEMP, &
      DO_MU_DNS,W0,C_DEARDORFF,WX_M,WX_P,WY_M,WY_P,WZ_M,WZ_P,UP,VP,WP,UU,VV,WW,RHOP,M_CUR%TMP,ZZP, &
      MU_RSQMW_Z,RSQ_MW_Z,M_CUR%CELL_INDEX,M_CUR%CELL,M_CUR%MU_DNS,M_CUR%LES_FILTER_WIDTH,M_CUR%MU,M_CUR%KRES)
ENDIF
!$OMP END PARALLEL

END SUBROUTINE DEARDORFF_FUSED_DRIVER


PURE SUBROUTINE DEARDORFF_FUSED_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,IMAX_T, &
   DO_MU_DNS,W0,C_D,WX_M,WX_P,WY_M,WY_P,WZ_M,WZ_P,UP,VP,WP,UU,VV,WW,RHOP,TMP_ARR,ZZP, &
   MU_RSQMW_A,RSQ_MW_A,CELL_INDEX,CELL_ARR,MU_DNS,LFW,MU_OUT,KRES_OUT)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,IMAX_T
LOGICAL, INTENT(IN) :: DO_MU_DNS
REAL(EB), INTENT(IN) :: W0,C_D
REAL(EB), INTENT(IN) :: WX_M(1:IBAR),WX_P(1:IBAR),WY_M(1:JBAR),WY_P(1:JBAR),WZ_M(1:KBAR),WZ_P(1:KBAR)
REAL(EB), INTENT(IN) :: UP(0:IBP1,0:JBP1,0:KBP1),VP(0:IBP1,0:JBP1,0:KBP1),WP(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: UU(-1:IBP1,0:JBP1,0:KBP1),VV(0:IBP1,-1:JBP1,0:KBP1),WW(0:IBP1,0:JBP1,-1:KBP1)
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1),TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: MU_RSQMW_A(0:IMAX_T,1:N_TR),RSQ_MW_A(1:N_TR)
INTEGER, INTENT(IN) :: CELL_INDEX(0:IBP1,0:JBP1,0:KBP1)
TYPE(CELL_TYPE), INTENT(IN) :: CELL_ARR(0:N_CELLS)
REAL(EB), INTENT(INOUT) :: MU_DNS(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: LFW(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: MU_OUT(0:IBP1,0:JBP1,0:KBP1),KRES_OUT(0:IBP1,0:JBP1,0:KBP1)

INTEGER :: I,J,K,N,IM,IC,IP,ITMP,ICI
INTEGER :: ITMP_R(1:IBAR)
LOGICAL :: IS_GAS(1:IBAR),ALL_GAS
REAL(EB) :: WZM,WZP,WYM,WYP,UH,VH,WH,U_LOC,V_LOC,W_LOC,KSGS,RSQ_N,ZV,MU_D
REAL(EB) :: FZU(0:IBP1),FZV(0:IBP1),FZW(0:IBP1),MU_NUM(1:IBAR),MU_DEN(1:IBAR)
REAL(EB) :: RXU(1:IBAR,0:2),RXV(1:IBAR,0:2),RXW(1:IBAR,0:2)

DO K=K_LO,K_HI
   WZM = WZ_M(K) ; WZP = WZ_P(K)
   IM = 0 ; IC = 1 ; IP = 2

   ! Prime Z->X filtered rows J = 0 and J = 1 for UP, VP, WP simultaneously in L1 cache
   DO I=0,IBP1
      FZU(I) = WZM*UP(I,0,K-1) + W0*UP(I,0,K) + WZP*UP(I,0,K+1)
      FZV(I) = WZM*VP(I,0,K-1) + W0*VP(I,0,K) + WZP*VP(I,0,K+1)
      FZW(I) = WZM*WP(I,0,K-1) + W0*WP(I,0,K) + WZP*WP(I,0,K+1)
   ENDDO
   DO I=1,IBAR
      RXU(I,IM) = WX_M(I)*FZU(I-1) + W0*FZU(I) + WX_P(I)*FZU(I+1)
      RXV(I,IM) = WX_M(I)*FZV(I-1) + W0*FZV(I) + WX_P(I)*FZV(I+1)
      RXW(I,IM) = WX_M(I)*FZW(I-1) + W0*FZW(I) + WX_P(I)*FZW(I+1)
   ENDDO
   DO I=0,IBP1
      FZU(I) = WZM*UP(I,1,K-1) + W0*UP(I,1,K) + WZP*UP(I,1,K+1)
      FZV(I) = WZM*VP(I,1,K-1) + W0*VP(I,1,K) + WZP*VP(I,1,K+1)
      FZW(I) = WZM*WP(I,1,K-1) + W0*WP(I,1,K) + WZP*WP(I,1,K+1)
   ENDDO
   DO I=1,IBAR
      RXU(I,IC) = WX_M(I)*FZU(I-1) + W0*FZU(I) + WX_P(I)*FZU(I+1)
      RXV(I,IC) = WX_M(I)*FZV(I-1) + W0*FZV(I) + WX_P(I)*FZV(I+1)
      RXW(I,IC) = WX_M(I)*FZW(I-1) + W0*FZW(I) + WX_P(I)*FZW(I+1)
   ENDDO

   DO J=1,JBAR
      DO I=0,IBP1
         FZU(I) = WZM*UP(I,J+1,K-1) + W0*UP(I,J+1,K) + WZP*UP(I,J+1,K+1)
         FZV(I) = WZM*VP(I,J+1,K-1) + W0*VP(I,J+1,K) + WZP*VP(I,J+1,K+1)
         FZW(I) = WZM*WP(I,J+1,K-1) + W0*WP(I,J+1,K) + WZP*WP(I,J+1,K+1)
      ENDDO
      DO I=1,IBAR
         RXU(I,IP) = WX_M(I)*FZU(I-1) + W0*FZU(I) + WX_P(I)*FZU(I+1)
         RXV(I,IP) = WX_M(I)*FZV(I-1) + W0*FZV(I) + WX_P(I)*FZV(I+1)
         RXW(I,IP) = WX_M(I)*FZW(I-1) + W0*FZW(I) + WX_P(I)*FZW(I+1)
      ENDDO

      WYM = WY_M(J) ; WYP = WY_P(J)

      IF (DO_MU_DNS) THEN
         ALL_GAS = .TRUE.
         DO I=1,IBAR
            ITMP_R(I) = MIN(IMAX_T,MAX(0,NINT(TMP_ARR(I,J,K))))
            MU_NUM(I) = 0._EB
            MU_DEN(I) = 0._EB
            ICI = CELL_INDEX(I,J,K)
            IF (ICI == 0) THEN
               IS_GAS(I) = .TRUE.
            ELSEIF (CELL_ARR(ICI)%SOLID) THEN
               IS_GAS(I) = .FALSE.
               ALL_GAS   = .FALSE.
            ELSE
               IS_GAS(I) = .TRUE.
            ENDIF
         ENDDO
         DO N=1,N_TR
            RSQ_N = RSQ_MW_A(N)
            DO I=1,IBAR
               ZV = ZZP(I,J,K,N)
               MU_NUM(I) = MU_NUM(I) + MU_RSQMW_A(ITMP_R(I),N)*ZV
               MU_DEN(I) = MU_DEN(I) + RSQ_N*ZV
            ENDDO
         ENDDO
         IF (ALL_GAS) THEN
            DO I=1,IBAR
               MU_D            = MU_NUM(I)/MU_DEN(I)
               MU_DNS(I,J,K)   = MU_D
               UH = WYM*RXU(I,IM) + W0*RXU(I,IC) + WYP*RXU(I,IP)
               VH = WYM*RXV(I,IM) + W0*RXV(I,IC) + WYP*RXV(I,IP)
               WH = WYM*RXW(I,IM) + W0*RXW(I,IC) + WYP*RXW(I,IP)
               U_LOC = UP(I,J,K) ; V_LOC = VP(I,J,K) ; W_LOC = WP(I,J,K)
               KSGS = 0.5_EB*((U_LOC - UH)**2 + (V_LOC - VH)**2 + (W_LOC - WH)**2)
               MU_OUT(I,J,K)   = MU_D + RHOP(I,J,K)*(C_D*LFW(I,J,K)*SQRT(KSGS))
               KRES_OUT(I,J,K) = 0.25_EB*(UU(I-1,J,K)**2+UU(I,J,K)**2 + VV(I,J-1,K)**2+VV(I,J,K)**2 + &
                                          WW(I,J,K-1)**2+WW(I,J,K)**2)
            ENDDO
         ELSE
            DO I=1,IBAR
               IF (IS_GAS(I)) THEN
                  MU_D          = MU_NUM(I)/MU_DEN(I)
                  MU_DNS(I,J,K) = MU_D
               ELSE
                  MU_D          = MU_DNS(I,J,K)
               ENDIF
               UH = WYM*RXU(I,IM) + W0*RXU(I,IC) + WYP*RXU(I,IP)
               VH = WYM*RXV(I,IM) + W0*RXV(I,IC) + WYP*RXV(I,IP)
               WH = WYM*RXW(I,IM) + W0*RXW(I,IC) + WYP*RXW(I,IP)
               U_LOC = UP(I,J,K) ; V_LOC = VP(I,J,K) ; W_LOC = WP(I,J,K)
               KSGS = 0.5_EB*((U_LOC - UH)**2 + (V_LOC - VH)**2 + (W_LOC - WH)**2)
               MU_OUT(I,J,K)   = MU_D + RHOP(I,J,K)*(C_D*LFW(I,J,K)*SQRT(KSGS))
               KRES_OUT(I,J,K) = 0.25_EB*(UU(I-1,J,K)**2+UU(I,J,K)**2 + VV(I,J-1,K)**2+VV(I,J,K)**2 + &
                                          WW(I,J,K-1)**2+WW(I,J,K)**2)
            ENDDO
         ENDIF
      ELSE
         DO I=1,IBAR
            UH = WYM*RXU(I,IM) + W0*RXU(I,IC) + WYP*RXU(I,IP)
            VH = WYM*RXV(I,IM) + W0*RXV(I,IC) + WYP*RXV(I,IP)
            WH = WYM*RXW(I,IM) + W0*RXW(I,IC) + WYP*RXW(I,IP)
            U_LOC = UP(I,J,K) ; V_LOC = VP(I,J,K) ; W_LOC = WP(I,J,K)
            KSGS = 0.5_EB*((U_LOC - UH)**2 + (V_LOC - VH)**2 + (W_LOC - WH)**2)
            MU_OUT(I,J,K)   = MU_DNS(I,J,K) + RHOP(I,J,K)*(C_D*LFW(I,J,K)*SQRT(KSGS))
            KRES_OUT(I,J,K) = 0.25_EB*(UU(I-1,J,K)**2+UU(I,J,K)**2 + VV(I,J-1,K)**2+VV(I,J,K)**2 + &
                                       WW(I,J,K-1)**2+WW(I,J,K)**2)
         ENDDO
      ENDIF
      ITMP = IM ; IM = IC ; IC = IP ; IP = ITMP
   ENDDO
ENDDO

END SUBROUTINE DEARDORFF_FUSED_CHUNK

END MODULE VELO
