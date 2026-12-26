!> \brief Level set model of fire spread across terrain

MODULE VEGE

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
USE MEMORY_FUNCTIONS, ONLY: CHKMEMERR
IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE
PUBLIC INITIALIZE_LEVEL_SET_FIRESPREAD_1,INITIALIZE_LEVEL_SET_FIRESPREAD_2,LEVEL_SET_FIRESPREAD,UPDATE_FIRE_SPREAD_OUTPUTS
INTEGER  :: LIMITER_LS
REAL(EB) :: BETA_OP_ROTH,E_ROTH
REAL(EB), PARAMETER :: PHI_LS_MIN=-1._EB, PHI_LS_MAX=1._EB

CONTAINS


!> \brief Set up the major level set arrays
!>
!> \param NM Mesh number
!> \details Set up the array for level set value PHI_LS, and determine terrain height on each 2D mesh, Z_LS(I,J).
!> After this routine, go back to main, exchange Z_LS, and return for more initialization.

SUBROUTINE INITIALIZE_LEVEL_SET_FIRESPREAD_1(NM)

USE COMPLEX_GEOMETRY, ONLY : CC_IDCF
INTEGER, INTENT(IN) :: NM
INTEGER :: ICF,IW,I,J,SURF_INDEX,IZERO
REAL(EB) :: T_NOW
REAL(EB), ALLOCATABLE, DIMENSION(:,:) :: MAX_AREA,SUM_AREA
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(CFACE_TYPE), POINTER :: CFA
TYPE(CC_CUTFACE_TYPE), POINTER :: CF
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

T_NOW = CURRENT_TIME()

CALL POINT_TO_MESH(NM)

M => MESHES(NM)

! Loop through all SURFace types and find level set cases that need a calculated RoS.
! VEG_LSET_FUEL_INDEX: -1=undefined (user ROS_00), 0=custom Rothermel, 1-13=Albini models.

DO SURF_INDEX=0,N_SURF
   SF => SURFACE(SURF_INDEX)
   IF (.NOT.SF%VEG_LSET_SPREAD) CYCLE
   IF (SF%VEG_LSET_FUEL_INDEX>=0) THEN
      SF%VEG_LSET_ROS_00 = ROS_NO_WIND_NO_SLOPE(SF%VEG_LSET_FUEL_INDEX,SURF_INDEX)
   ELSE
      SF%BURN_DURATION = SF%VEG_LSET_FIREBASE_TIME
   ENDIF
   ! Mass flux of fuel vapor: (1-x_char)*SURF_LOAD/FIREBASE_TIME
   IF (LEVEL_SET_COUPLED_FIRE) SF%MASS_FLUX(REACTION(1)%FUEL_SMIX_INDEX) = &
      (1._EB-SF%VEG_LSET_CHAR_FRACTION)*SF%VEG_LSET_SURF_LOAD/MAX(SF%VEG_LSET_FIREBASE_TIME,TWENTY_EPSILON_EB)
ENDDO

! Level set values (Phi). PHI1_LS is the first-order accurate estimate at the next time step.

ALLOCATE(M%PHI_LS(-1:IBAR+2,-1:JBAR+2),STAT=IZERO)  ; CALL ChkMemErr('VEGE:LEVEL SET','PHI_LS',IZERO)  ; PHI_LS => M%PHI_LS
PHI_LS = PHI_LS_MIN
ALLOCATE(M%PHI1_LS(-1:IBAR+2,-1:JBAR+2),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','PHI1_LS',IZERO) ; PHI1_LS => M%PHI1_LS
PHI1_LS = PHI_LS_MIN

! Wind speed components in the center of the first gas phsae cell above the ground.

ALLOCATE(M%U_LS(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','U_LS',IZERO) ; U_LS => M%U_LS ; U_LS = 0._EB
ALLOCATE(M%V_LS(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','V_LS',IZERO) ; V_LS => M%V_LS ; V_LS = 0._EB

! Terrain height, Z_LS, and z index of the first gas cell above terrain, K_LS

ALLOCATE(M%Z_LS(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('READ','Z_LS',IZERO) ; Z_LS => M%Z_LS ; Z_LS = 0._EB
ALLOCATE(M%K_LS(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('READ','K_LS',IZERO) ; K_LS => M%K_LS ; K_LS = 0
ALLOCATE(M%LS_SURF_INDEX(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('READ','LS_SURF_INDEX',IZERO)
LS_SURF_INDEX => M%LS_SURF_INDEX ; LS_SURF_INDEX = 0

IF (CC_IBM) THEN

   ALLOCATE(MAX_AREA(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','MAX_AREA',IZERO) ; MAX_AREA = 0._EB
   ALLOCATE(SUM_AREA(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','SUM_AREA',IZERO) ; SUM_AREA = 0._EB
   ALLOCATE(M%LS_KLO_TERRAIN(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('READ','LS_KLO_TERRAIN',IZERO)
   LS_KLO_TERRAIN => M%LS_KLO_TERRAIN ; LS_KLO_TERRAIN = 2*KBP1+1 ! Number larger that KBP1.
   ALLOCATE(M%LS_KHI_TERRAIN(0:IBP1,0:JBP1),STAT=IZERO) ; CALL ChkMemErr('READ','LS_KHI_TERRAIN',IZERO)
   LS_KHI_TERRAIN => M%LS_KHI_TERRAIN ; LS_KHI_TERRAIN = -1 ! Number smaller than 0.
   DO ICF=1,M%N_CUTFACE_MESH
      CF  => CUT_FACE(ICF)
      IF (CF%STATUS/=2 .OR. CF%NFACE<1) CYCLE ! CC_INBOUNDARY == 2
      ! Location of CFACE with largest AREA, to define SURF_INDEX:
      IW  = MAXLOC(CF%AREA(1:CF%NFACE),DIM=1)
      CFA => CFACE(CF%CFACE_INDEX(IW) )
      BC  => BOUNDARY_COORD(CFA%BC_INDEX)
      IF (BC%NVEC(KAXIS)>-TWENTY_EPSILON_EB .AND. CFA%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
         IF (BC%KKG < LS_KLO_TERRAIN(BC%IIG,BC%JJG)) LS_KLO_TERRAIN(BC%IIG,BC%JJG) = BC%KKG
         IF (BC%KKG > LS_KHI_TERRAIN(BC%IIG,BC%JJG)) LS_KHI_TERRAIN(BC%IIG,BC%JJG) = BC%KKG
         SUM_AREA(BC%IIG,BC%JJG) = SUM_AREA(BC%IIG,BC%JJG) + SUM(CF%AREA(1:CF%NFACE))
         Z_LS(BC%IIG,BC%JJG) = Z_LS(BC%IIG,BC%JJG) + DOT_PRODUCT(CF%XYZCEN(KAXIS,1:CF%NFACE),CF%AREA(1:CF%NFACE))
         IF (SUM(CF%AREA(1:CF%NFACE))<MAX_AREA(BC%IIG,BC%JJG)) THEN
            CYCLE  ! This CUT_FACE does not contain the majority of the area corresponding to the FDS cell area, DX*DY
         ELSE
            MAX_AREA(BC%IIG,BC%JJG) = SUM(CF%AREA(1:CF%NFACE))
         ENDIF
         IF (BC%KKG > K_LS(BC%IIG,BC%JJG)) K_LS(BC%IIG,BC%JJG) = BC%KKG
         LS_SURF_INDEX(BC%IIG,BC%JJG) = CFA%SURF_INDEX
      ENDIF
   ENDDO
   WHERE (SUM_AREA>TWENTY_EPSILON_EB)  Z_LS = Z_LS/SUM_AREA
   DEALLOCATE(MAX_AREA)
   DEALLOCATE(SUM_AREA)

   DO J=1,JBAR
      DO I=1,IBAR
         IF (K_LS(I,J)==KBAR .AND. FCVAR(I,J,K_LS(I,J),CC_IDCF,KAXIS)>0) LS_SURF_INDEX(I,J) = 0
      ENDDO
   ENDDO
   
ENDIF

! Set up level set on cartesian faces only where they are not under a GEOM
DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   IF (BC%IOR==3 .AND. WC%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
      IF (WC%OBST_INDEX>0) THEN
         IF (OBSTRUCTION(WC%OBST_INDEX)%Z2<Z_LS(BC%IIG,BC%JJG)) CYCLE
         Z_LS(BC%IIG,BC%JJG) = OBSTRUCTION(WC%OBST_INDEX)%Z2
      ELSE
         IF (Z(BC%KKG-1)<Z_LS(BC%IIG,BC%JJG)) CYCLE
         Z_LS(BC%IIG,BC%JJG) = Z(BC%KKG-1)
      ENDIF
      K_LS(BC%IIG,BC%JJG) = BC%KKG
      IF (CC_IBM) THEN
         LS_KLO_TERRAIN(BC%IIG,BC%JJG) = BC%KKG; LS_KHI_TERRAIN(BC%IIG,BC%JJG) = BC%KKG
      ENDIF
      LS_SURF_INDEX(BC%IIG,BC%JJG)= WC%SURF_INDEX
   ENDIF
ENDDO

! Linearly extrapolate the terrain height to the ghost cells. In a direction with only one cell, the second interior
! index is limited to that cell and the ghost cell takes its terrain height.

Z_LS(1:IBAR,   0) = 2._EB*Z_LS(1:IBAR,   1) - Z_LS(1:IBAR,MIN(2,JBAR))
Z_LS(1:IBAR,JBP1) = 2._EB*Z_LS(1:IBAR,JBAR) - Z_LS(1:IBAR,MAX(1,JBM1))
Z_LS(   0,1:JBAR) = 2._EB*Z_LS(   1,1:JBAR) - Z_LS(MIN(2,IBAR),1:JBAR)
Z_LS(IBP1,1:JBAR) = 2._EB*Z_LS(IBAR,1:JBAR) - Z_LS(MAX(1,IBM1),1:JBAR)

Z_LS(   0,   0) = Z_LS(   1,   1)
Z_LS(IBP1,   0) = Z_LS(IBAR,   1)
Z_LS(   0,JBP1) = Z_LS(   1,JBAR)
Z_LS(IBP1,JBP1) = Z_LS(IBAR,JBAR)

T_USED(15) = T_USED(15) + CURRENT_TIME() - T_NOW
END SUBROUTINE INITIALIZE_LEVEL_SET_FIRESPREAD_1


!> \brief Continue initialization of level set routines
!>
!> \param NM Mesh number
!> \param MODE Integer flag indicating (1) full initialization, or (2) partial initialization
!> \details First, retrieve terrain height, Z_LS, from other meshes. Then do various other set up chores.

SUBROUTINE INITIALIZE_LEVEL_SET_FIRESPREAD_2(NM,MODE)

INTEGER, INTENT(IN) :: NM,MODE
INTEGER :: I,IM1,IIG,IP1,J,JJG,JM1,JP1,IZERO
REAL(EB) :: DZT_DUM,DZTDX_DUM,DZTDY_DUM,G_EAST,G_WEST,G_SOUTH,G_NORTH,T_NOW
TYPE(MESH_TYPE), POINTER :: M
TYPE(SURFACE_TYPE), POINTER :: SF

T_NOW = CURRENT_TIME()

CALL POINT_TO_MESH(NM)

M => MESHES(NM)

! Retrieve terrain height, Z_LS, from other meshes above and below current mesh.

CALL GET_BOUNDARY_VALUES

Z_LS(   0,   0) = Z_LS(   1,   1)
Z_LS(IBP1,   0) = Z_LS(IBAR,   1)
Z_LS(   0,JBP1) = Z_LS(   1,JBAR)
Z_LS(IBP1,JBP1) = Z_LS(IBAR,JBAR)

IF (MODE==2) RETURN

! Allocate some work arrays

ALLOCATE(M%LS_WORK1(0:IBAR,0:JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','LS_WORK1',IZERO)
ALLOCATE(M%LS_WORK2(0:IBAR,0:JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','LS_WORK2',IZERO)

! Flux limiters
! LIMITER_LS=1 First order upwinding
! LIMITER_LS=2 SUPERBEE
! LIMITER_LS=3 MINMOD

LIMITER_LS = I_FLUX_LIMITER
IF (LIMITER_LS > 3) LIMITER_LS = 1

! Flux terms

ALLOCATE(M%FLUX0_LS(IBAR,JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','FLUX0_LS',IZERO)
FLUX0_LS => M%FLUX0_LS ; FLUX0_LS = 0._EB
ALLOCATE(M%FLUX1_LS(IBAR,JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','FLUX1_LS',IZERO)
FLUX1_LS => M%FLUX1_LS ; FLUX1_LS = 0._EB

! Slopes (gradients)

ALLOCATE(M%DZTDX(IBAR,JBAR),STAT=IZERO)  ; CALL ChkMemErr('VEGE:LEVEL SET','DZTDX',IZERO)  ; DZTDX => M%DZTDX
ALLOCATE(M%DZTDY(IBAR,JBAR),STAT=IZERO)  ; CALL ChkMemErr('VEGE:LEVEL SET','DZTDY',IZERO)  ; DZTDY => M%DZTDY
ALLOCATE(M%MAG_ZT(IBAR,JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','MAG_ZT',IZERO) ; MAG_ZT => M%MAG_ZT

! Rothermel 'Phi' factors for effects of Wind and Slope on ROS

ALLOCATE(M%PHI_S_X(IBAR,JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','PHI_S_X',IZERO) ; PHI_S_X => M%PHI_S_X
ALLOCATE(M%PHI_S_Y(IBAR,JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','PHI_S_Y',IZERO) ; PHI_S_Y => M%PHI_S_Y

! ROS in X and Y directions

ALLOCATE(M%SR_X_LS(IBAR,JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','SR_X_LS',IZERO) ; SR_X_LS => M%SR_X_LS
ALLOCATE(M%SR_Y_LS(IBAR,JBAR),STAT=IZERO) ; CALL ChkMemErr('VEGE:LEVEL SET','SR_Y_LS',IZERO) ; SR_Y_LS => M%SR_Y_LS

! Compute components of terrain slope gradient and magnitude of gradient

!$OMP PARALLEL DO PRIVATE(I,J,IM1,IP1,JM1,JP1,G_EAST,G_WEST,G_NORTH,G_SOUTH) IF(IBAR*JBAR>=256)
GRADIENT_ILOOP: DO J = 1,JBAR

   JM1=J-1
   JP1=J+1

   DO I = 1,IBAR

      IM1=I-1
      IP1=I+1

      G_EAST  = 0.5_EB*( Z_LS(I,J) + Z_LS(IP1,J) )
      G_WEST  = 0.5_EB*( Z_LS(I,J) + Z_LS(IM1,J) )
      G_NORTH = 0.5_EB*( Z_LS(I,J) + Z_LS(I,JP1) )
      G_SOUTH = 0.5_EB*( Z_LS(I,J) + Z_LS(I,JM1) )

      DZTDX(I,J) = (G_EAST-G_WEST)   * RDX(I)
      DZTDY(I,J) = (G_NORTH-G_SOUTH) * RDY(J)
      MAG_ZT(I,J) = SQRT(DZTDX(I,J)**2 + DZTDY(I,J)**2)

   ENDDO

ENDDO GRADIENT_ILOOP
!$OMP END PARALLEL DO

! Initialize arrays for the FARSITE head fire spread rate.

DO JJG=1,JBAR
   DO IIG=1,IBAR

      SF => SURFACE(LS_SURF_INDEX(IIG,JJG))

      IF (.NOT. SF%VEG_LSET_SPREAD) CYCLE

      ! Use assumed ellipse shape of fireline as in Farsite

      SF%VEG_LSET_HT = MAX(0.001_EB,SF%VEG_LSET_HT)

      ! Variables used in Phi_W slope factor formulas below (Rothermel model)

      SF%B_ROTH = 0.15988_EB * (SF%VEG_LSET_SIGMA**0.54_EB)
      SF%C_ROTH = 7.47_EB * EXP(-0.8711_EB * (SF%VEG_LSET_SIGMA**0.55_EB))
      E_ROTH = 0.715_EB * EXP(-0.01094_EB * SF%VEG_LSET_SIGMA)
      BETA_OP_ROTH = 0.20395_EB * (SF%VEG_LSET_SIGMA**(-0.8189_EB))! Optimum packing ratio
      ! Beta contribution to Rothermel wind factor
      SF%BETA_ROTH = (SF%VEG_LSET_BETA/BETA_OP_ROTH)**(-E_ROTH)

      ! Slope vector
      DZTDX_DUM = DZTDX(IIG,JJG)
      DZTDY_DUM = DZTDY(IIG,JJG)
      DZT_DUM = SQRT(DZTDX_DUM**2+DZTDY_DUM**2)
      ! Limit effect to slope lte 80 degrees
      IF (DZT_DUM>5.67_EB) THEN
         DZTDX_DUM = DZTDX_DUM * 5.67_EB/DZT_DUM
         DZTDY_DUM = DZTDY_DUM * 5.67_EB/DZT_DUM
         DZT_DUM = 5.67_EB
      ENDIF

      PHI_S_X(IIG,JJG) = 5.275_EB * ((SF%VEG_LSET_BETA)**(-0.3_EB)) * DZTDX_DUM * DZT_DUM
      PHI_S_Y(IIG,JJG) = 5.275_EB * ((SF%VEG_LSET_BETA)**(-0.3_EB)) * DZTDY_DUM * DZT_DUM

   ENDDO
ENDDO


T_USED(15) = T_USED(15) + CURRENT_TIME() - T_NOW
END SUBROUTINE INITIALIZE_LEVEL_SET_FIRESPREAD_2


!> \brief Advance the level set array one time step
!>
!> \param T Current time (s)
!> \param DT Time step (s)
!> \param NM Mesh number
!> \details Predictor: Estimate PHI_LS at next time step. Estimated value is called PHI1_LS.
!> Corrector: Correct PHI_LS at next time step.

SUBROUTINE LEVEL_SET_FIRESPREAD(T,DT,NM)

USE PHYSICAL_FUNCTIONS, ONLY: GET_WIND_AT_HEIGHT
INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
INTEGER :: IIG,IW,JJG,IC,OUTPUT_INDEX
INTEGER :: KDUM,KWIND,ICF,IKT
REAL(EB) :: UMF_TMP,ROS_MAG,ZWIND(2),U_Z(2),V_Z(2),REF_WIND_HEIGHT,WW,T_NOW
LOGICAL :: SET_MODE2
TYPE(WALL_TYPE), POINTER :: WC
TYPE(CFACE_TYPE), POINTER :: CFA
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2

T_NOW = CURRENT_TIME()

CALL POINT_TO_MESH(NM)

CALL GET_BOUNDARY_VALUES

! Loop over terrain surface cells and update level set field

SET_MODE2 = .FALSE.

!$OMP PARALLEL DO PRIVATE(IIG,JJG,SF,REF_WIND_HEIGHT,KWIND,KDUM,ZWIND,U_Z,V_Z,WW,UMF_TMP) &
!$OMP& REDUCTION(.OR.:SET_MODE2) IF(IBAR*JBAR>=256)
DO JJG=1,JBAR
   DO IIG=1,IBAR

      SF => SURFACE(LS_SURF_INDEX(IIG,JJG))

      IF (.NOT. SF%VEG_LSET_SPREAD) CYCLE

      ! Ignite landscape at user specified location and time

      IF (PHI_LS(IIG,JJG)<0._EB .AND. T>SF%VEG_LSET_IGNITE_T) THEN
         PHI_LS(IIG,JJG) = PHI_LS_MAX
         IF (LEVEL_SET_MODE==2) SET_MODE2 = .TRUE.
      ENDIF

      ! Establish the wind field

      REF_WIND_HEIGHT = SF%VEG_LSET_WIND_HEIGHT
      ! If not set, use Behave/Andrews approach
      IF (SF%VEG_LSET_WIND_HEIGHT<0._EB) REF_WIND_HEIGHT = 6.1_EB

      IF_CFD_COUPLED: IF (LEVEL_SET_COUPLED_WIND) THEN  ! The wind is sampled from the CFD at the reference height

         ! Check if the sample height above the local terrain is in the mesh
         IF (ZC(KBAR)-Z_LS(IIG,JJG)<REF_WIND_HEIGHT) THEN
            U_LS(IIG,JJG) = 0.5_EB*(U(IIG-1,JJG,KBAR)+U(IIG,JJG,KBAR))
            V_LS(IIG,JJG) = 0.5_EB*(V(IIG,JJG-1,KBAR)+V(IIG,JJG,KBAR))
         ELSE

            KWIND = 0
            DO KDUM = MAX(1,K_LS(IIG,JJG)),KBAR
               IF ((ZC(KDUM)-Z_LS(IIG,JJG))>=REF_WIND_HEIGHT) THEN
                  KWIND = KDUM
                  EXIT
               ENDIF
            ENDDO
            IF (KWIND <= 0) KWIND = KBAR

            U_Z(2) = 0.5_EB*(U(IIG-1,JJG,KWIND)+U(IIG,JJG,KWIND))
            V_Z(2) = 0.5_EB*(V(IIG,JJG-1,KWIND)+V(IIG,JJG,KWIND))

            IF (KWIND <= 1) THEN
               U_LS(IIG,JJG) = U_Z(2)
               V_LS(IIG,JJG) = V_Z(2)
            ELSE
               ! Heights above the terrain of the two cell centers that bracket the sample height
               ZWIND(1) = ZC(KWIND-1)-Z_LS(IIG,JJG)
               ZWIND(2) = ZC(KWIND)-Z_LS(IIG,JJG)

               IF (ZWIND(1)<=TWENTY_EPSILON_EB) THEN
                  ! The lower cell center is not above the terrain. Assume plug flow near ground level.
                  U_LS(IIG,JJG) = U_Z(2)
                  V_LS(IIG,JJG) = V_Z(2)
               ELSE
                  U_Z(1) = 0.5_EB*(U(IIG-1,JJG,KWIND-1)+U(IIG,JJG,KWIND-1))
                  V_Z(1) = 0.5_EB*(V(IIG,JJG-1,KWIND-1)+V(IIG,JJG,KWIND-1))
                  U_LS(IIG,JJG) = U_Z(1) + (REF_WIND_HEIGHT-ZWIND(1))/(ZWIND(2)-ZWIND(1))*(U_Z(2)-U_Z(1))
                  V_LS(IIG,JJG) = V_Z(1) + (REF_WIND_HEIGHT-ZWIND(1))/(ZWIND(2)-ZWIND(1))*(V_Z(2)-V_Z(1))
               ENDIF
            ENDIF

         ENDIF

      ELSE IF_CFD_COUPLED  ! The wind is specified by the user

         CALL GET_WIND_AT_HEIGHT(T,REF_WIND_HEIGHT,U_LS(IIG,JJG),V_LS(IIG,JJG),WW)

      ENDIF IF_CFD_COUPLED

      UMF_TMP = 1._EB

      ! Wind at midflame height (UMF). From Andrews 2012, USDA FS Gen Tech Rep. RMRS-GTR-266 (with added SI conversion)
      IF (SF%VEG_LSET_WIND_HEIGHT<0._EB) &
         UMF_TMP = 1.83_EB / LOG((20.0_EB + 1.18_EB * SF%VEG_LSET_HT) /(0.43_EB * SF%VEG_LSET_HT))  ! Bova et al., Eq. A2

      ! Wind at midflame height (m/s), used for the spread rate and for output

      U_LS(IIG,JJG) = UMF_TMP * U_LS(IIG,JJG)
      V_LS(IIG,JJG) = UMF_TMP * V_LS(IIG,JJG)

   ENDDO
ENDDO
!$OMP END PARALLEL DO

IF (SET_MODE2) THEN
   FREEZE_VELOCITY = .TRUE.
   SOLID_PHASE_ONLY = .TRUE.
ENDIF

! Runge-Kutta Scheme

CALL LEVEL_SET_SPREAD_RATE
CALL LEVEL_SET_ADVECT_FLUX

IF (PREDICTOR) THEN
   !$OMP PARALLEL DO PRIVATE(IIG,JJG) IF(IBAR*JBAR>=256)
   DO JJG=1,JBAR
      DO IIG=1,IBAR
         PHI1_LS(IIG,JJG) = MAX(PHI_LS_MIN,MIN(PHI_LS_MAX,PHI_LS(IIG,JJG) - DT*FLUX0_LS(IIG,JJG)))
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ELSE
   !$OMP PARALLEL DO PRIVATE(IIG,JJG) IF(IBAR*JBAR>=256)
   DO JJG=1,JBAR
      DO IIG=1,IBAR
         PHI_LS(IIG,JJG) = MAX(PHI_LS_MIN,MIN(PHI_LS_MAX,PHI_LS(IIG,JJG) - 0.5_EB*DT*(FLUX0_LS(IIG,JJG) + FLUX1_LS(IIG,JJG))))
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

! Loop over all cells and assign the value of PHI_LS to the appropriate WALL or
! CFACE cells. Also, if PHI_LS increases above 0, set the ignition time T_IGN.

IF (.NOT.PREDICTOR) THEN
   IF (CC_IBM) THEN
      DO JJG=1,JBAR
         DO IIG=1,IBAR
            SF => SURFACE(LS_SURF_INDEX(IIG,JJG))
            IF (.NOT. SF%VEG_LSET_SPREAD) CYCLE
            DO IKT=LS_KLO_TERRAIN(IIG,JJG),LS_KHI_TERRAIN(IIG,JJG)
               ! Loop over all CFACEs corresponding to IIG,JJG and set B1%T_IGN and B2%PHI_LS as below
               ICF = CCVAR(IIG,JJG,IKT,3) ! CC_IDCF = 3 CUT_FACE container for this cell.
               IF (ICF<1) THEN
                  IF (K_LS(IIG,JJG)<1) CYCLE
                  IC = CELL_INDEX(IIG,JJG,K_LS(IIG,JJG))
                  IW = CELL(IC)%WALL_INDEX(-3)
                  IF (IW < 1) CYCLE
                  WC => WALL(IW)
                  B1 => BOUNDARY_PROP1(WC%B1_INDEX)
                  OUTPUT_INDEX = IW
                  B2 => BOUNDARY_PROP2(WC%B2_INDEX)
                  B2%PHI_LS = PHI_LS(IIG,JJG)
                  IF (PHI_LS(IIG,JJG)>=0._EB .AND. B1%T_IGN>9.E5_EB) CALL IGNITE_GRID_CELL                  
               ELSE  
                  DO IW=1,CUT_FACE(ICF)%NFACE ! All CC_INBOUNDARY CFACES on this cell.
                     CFA => CFACE(CUT_FACE(ICF)%CFACE_INDEX(IW))
                     B1  => BOUNDARY_PROP1(CFA%B1_INDEX)
                     OUTPUT_INDEX = CUT_FACE(ICF)%CFACE_INDEX(IW) - &
                        INTERNAL_CFACE_CELLS_LB+N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
                     B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
                     B2%PHI_LS = PHI_LS(IIG,JJG)
                     IF (PHI_LS(IIG,JJG)>=0._EB .AND. B1%T_IGN>9.E5_EB) CALL IGNITE_GRID_CELL                     
                  ENDDO
               ENDIF
            ENDDO
         ENDDO
      ENDDO
   ELSE
      DO JJG=1,JBAR
         DO IIG=1,IBAR
            SF => SURFACE(LS_SURF_INDEX(IIG,JJG))
            IF (.NOT. SF%VEG_LSET_SPREAD) CYCLE
            IF (K_LS(IIG,JJG)<1) CYCLE
            IC = CELL_INDEX(IIG,JJG,K_LS(IIG,JJG))
            IW = CELL(IC)%WALL_INDEX(-3)
            IF (IW < 1) CYCLE
            WC => WALL(IW)
            B1 => BOUNDARY_PROP1(WC%B1_INDEX)
            OUTPUT_INDEX = IW
            B2 => BOUNDARY_PROP2(WC%B2_INDEX)
            B2%PHI_LS = PHI_LS(IIG,JJG)
            IF (PHI_LS(IIG,JJG)>=0._EB .AND. B1%T_IGN>9.E5_EB) CALL IGNITE_GRID_CELL            
         ENDDO
      ENDDO
   ENDIF
ENDIF

T_USED(15) = T_USED(15) + CURRENT_TIME() - T_NOW

CONTAINS


!> \brief Set the time, burning duration, and burning rate of a newly ignited grid cell

SUBROUTINE IGNITE_GRID_CELL

REAL(EB) :: CROSSING_DISTANCE,FIRE_DEPTH,TAU_2

B1%T_IGN = T
ROS_MAG = MAX(0.0001_EB,SQRT(SR_X_LS(IIG,JJG)**2 + SR_Y_LS(IIG,JJG)**2))  ! Rate Of Spread magnitude
IF (ABS(SR_X_LS(IIG,JJG))<TWENTY_EPSILON_EB) THEN
   CROSSING_DISTANCE = DY(JJG)
ELSEIF (ABS(SR_Y_LS(IIG,JJG))<TWENTY_EPSILON_EB) THEN
   CROSSING_DISTANCE = DX(IIG)
ELSE
   CROSSING_DISTANCE = SQRT( (MIN(DX(IIG),ABS(SR_X_LS(IIG,JJG)/SR_Y_LS(IIG,JJG))*DY(JJG)))**2 + &
                             (MIN(DY(JJG),ABS(SR_Y_LS(IIG,JJG)/SR_X_LS(IIG,JJG))*DX(IIG)))**2 )
ENDIF
FIRE_DEPTH = SF%BURN_DURATION*ROS_MAG
IF (FIRE_DEPTH >= CROSSING_DISTANCE) THEN
   ! tau_1
   B2%TAU_LS = CROSSING_DISTANCE/ROS_MAG
   ! tau_2
   TAU_2 = (FIRE_DEPTH - CROSSING_DISTANCE)/ROS_MAG
ELSE
   ! tau_1
   B2%TAU_LS = FIRE_DEPTH/ROS_MAG
   ! tau_2
   TAU_2 = (CROSSING_DISTANCE - FIRE_DEPTH)/ROS_MAG
ENDIF

B1%BURN_DURATION = 2._EB*B2%TAU_LS + TAU_2
! Adjust mass flux to conserve total energy output
IF (LEVEL_SET_COUPLED_FIRE .AND. (B2%TAU_LS+TAU_2)>TWENTY_EPSILON_EB) B1%AREA_ADJUST =  B1%AREA_ADJUST * &
      SF%BURN_DURATION/(B2%TAU_LS+TAU_2)

IF (STORE_LS_SPREAD_RATE) LS_SPREAD_RATE(OUTPUT_INDEX) = SQRT(SR_X_LS(IIG,JJG)**2 + SR_Y_LS(IIG,JJG)**2)

END SUBROUTINE IGNITE_GRID_CELL

END SUBROUTINE LEVEL_SET_FIRESPREAD


!> \brief Retrieve various quantities from neighboring meshes after MPI exchange

SUBROUTINE GET_BOUNDARY_VALUES

INTEGER :: IIG,JJG,II,JJ,IOR
REAL(EB), POINTER, DIMENSION(:,:) :: PHI_LS_P

IF (PREDICTOR) THEN
   PHI_LS_P => PHI_LS
ELSE
   PHI_LS_P => PHI1_LS
ENDIF

! Fetch values of various quantities at six faces of current mesh.

DO II=1,IBAR
   IIG=II ; JJ=0 ; JJG=1 ; IOR=-2
   CALL FILL_BOUNDARY_VALUES
   IIG=II ; JJ=JBP1 ; JJG=JBAR ; IOR=2
   CALL FILL_BOUNDARY_VALUES
ENDDO
DO JJ=1,JBAR
   JJG=JJ ; II=0 ; IIG=1 ; IOR=-1
   CALL FILL_BOUNDARY_VALUES
   JJG=JJ ; II=IBP1 ; IIG=IBAR ; IOR=1
   CALL FILL_BOUNDARY_VALUES
ENDDO
DO JJ=1,JBAR
   JJG=JJ
   DO II=1,IBAR
      IIG=II
      IOR = -3
      CALL FILL_BOUNDARY_VALUES
      IOR =  3
      CALL FILL_BOUNDARY_VALUES
   ENDDO
ENDDO

CONTAINS

! \brief Grab boundary values of PHI_LS from MPI storage arrays

SUBROUTINE FILL_BOUNDARY_VALUES

USE COMPLEX_GEOMETRY, ONLY : CC_CGSC,CC_SOLID,CC_CUTCFE
INTEGER :: IW,IIO,JJO,IIO_2,JJO_2,N_INT_CELLS,NOM,IC
REAL(EB) :: PHI_LS_OTHER,PHI_LS_OTHER_2,U_LS_OTHER,V_LS_OTHER,Z_LS_OTHER
TYPE (EXTERNAL_WALL_TYPE), POINTER :: EWC
LOGICAL :: SOLID_CELL

IF (IOR==3) THEN  ! get the CELL_INDEX of the grid cell adjacent to the exterior boundary of the current mesh
   IC = CELL_INDEX(IIG,JJG,KBAR)
ELSEIF (IOR==-3) THEN
   IC = CELL_INDEX(IIG,JJG,1)
ELSE
   IC = CELL_INDEX(IIG,JJG,1)
ENDIF
IW = CELL(IC)%WALL_INDEX(IOR)
EWC=>EXTERNAL_WALL(IW)
NOM = EWC%NOM
IF (NOM==0) THEN  ! there is no other mesh adjacent to the boundary
   SELECT CASE(IOR)
      CASE(-1) ; Z_LS(II,JJ) = 2._EB*Z_LS(II+1,JJ) - Z_LS(MIN(II+2,IBAR),JJ)
      CASE( 1) ; Z_LS(II,JJ) = 2._EB*Z_LS(II-1,JJ) - Z_LS(MAX(II-2,1),JJ)
      CASE(-2) ; Z_LS(II,JJ) = 2._EB*Z_LS(II,JJ+1) - Z_LS(II,MIN(JJ+2,JBAR))
      CASE( 2) ; Z_LS(II,JJ) = 2._EB*Z_LS(II,JJ-1) - Z_LS(II,MAX(JJ-2,1))
   END SELECT
   RETURN
ENDIF

PHI_LS_OTHER   = 0._EB
PHI_LS_OTHER_2 = 0._EB
U_LS_OTHER = 0._EB
V_LS_OTHER = 0._EB
Z_LS_OTHER = 0._EB
DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
   DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
      IIO_2 = IIO
      JJO_2 = JJO
      SELECT CASE(IOR)
         CASE(-1) ; IIO_2 = IIO - 1
         CASE( 1) ; IIO_2 = IIO + 1
         CASE(-2) ; JJO_2 = JJO - 1
         CASE( 2) ; JJO_2 = JJO + 1
      END SELECT
      IF (PREDICTOR) THEN
         PHI_LS_OTHER   = PHI_LS_OTHER   + OMESH(NOM)%PHI_LS(IIO  ,JJO  )
         PHI_LS_OTHER_2 = PHI_LS_OTHER_2 + OMESH(NOM)%PHI_LS(IIO_2,JJO_2)
      ELSE
         PHI_LS_OTHER   = PHI_LS_OTHER   + OMESH(NOM)%PHI1_LS(IIO  ,JJO  )
         PHI_LS_OTHER_2 = PHI_LS_OTHER_2 + OMESH(NOM)%PHI1_LS(IIO_2,JJO_2)
      ENDIF
      U_LS_OTHER = U_LS_OTHER + OMESH(NOM)%U_LS(IIO,JJO)
      V_LS_OTHER = V_LS_OTHER + OMESH(NOM)%V_LS(IIO,JJO)
      Z_LS_OTHER = Z_LS_OTHER + OMESH(NOM)%Z_LS(IIO,JJO)
   ENDDO
ENDDO
N_INT_CELLS = (EWC%IIO_MAX-EWC%IIO_MIN+1) * (EWC%JJO_MAX-EWC%JJO_MIN+1)

SELECT CASE(IOR)
   CASE(-2:2)
      PHI_LS_P(II,JJ) = PHI_LS_OTHER/REAL(N_INT_CELLS,EB)
      IF (IOR==-2) PHI_LS_P(II,JJ-1) = PHI_LS_OTHER_2/REAL(N_INT_CELLS,EB)
      IF (IOR== 2) PHI_LS_P(II,JJ+1) = PHI_LS_OTHER_2/REAL(N_INT_CELLS,EB)
      IF (IOR==-1) PHI_LS_P(II-1,JJ) = PHI_LS_OTHER_2/REAL(N_INT_CELLS,EB)
      IF (IOR== 1) PHI_LS_P(II+1,JJ) = PHI_LS_OTHER_2/REAL(N_INT_CELLS,EB)
      U_LS(II,JJ)     = U_LS_OTHER/REAL(N_INT_CELLS,EB)
      V_LS(II,JJ)     = V_LS_OTHER/REAL(N_INT_CELLS,EB)
      Z_LS(II,JJ)     = Z_LS_OTHER/REAL(N_INT_CELLS,EB)
   CASE(3)  ! only grab a PHI_LS value from the other mesh if the (II,JJ) cell of the current mesh has no terrain surface
      SOLID_CELL = .FALSE.
      IF (CC_IBM) THEN
         IF (CCVAR(II,JJ,KBAR,CC_CGSC)==CC_SOLID .OR. CCVAR(II,JJ,KBAR,CC_CGSC)==CC_CUTCFE) SOLID_CELL = .TRUE.
      ELSE
         IF (CELL(CELL_INDEX(II,JJ,KBAR))%SOLID) SOLID_CELL = .TRUE.
      ENDIF
      IF (.NOT.SURFACE(LS_SURF_INDEX(II,JJ))%VEG_LSET_SPREAD .AND. SOLID_CELL) THEN
         PHI_LS_P(II,JJ) = PHI_LS_OTHER/REAL(N_INT_CELLS,EB)
         U_LS(II,JJ) = U_LS_OTHER/REAL(N_INT_CELLS,EB)
         V_LS(II,JJ) = V_LS_OTHER/REAL(N_INT_CELLS,EB)
         Z_LS(II,JJ) = Z_LS_OTHER/REAL(N_INT_CELLS,EB)
      ENDIF
   CASE(-3)  ! only grab a PHI_LS value from the other mesh if the (II,JJ) cell of the current mesh has no terrain surface
      SOLID_CELL = .FALSE.
      IF (CC_IBM) THEN
         IF (CCVAR(II,JJ,1,CC_CGSC)==CC_SOLID .OR. CCVAR(II,JJ,1,CC_CGSC)==CC_CUTCFE) SOLID_CELL = .TRUE.
      ELSE
         IF (CELL(CELL_INDEX(II,JJ,1))%SOLID) SOLID_CELL = .TRUE.
      ENDIF
      IF (.NOT.SURFACE(LS_SURF_INDEX(II,JJ))%VEG_LSET_SPREAD .AND. .NOT.SOLID_CELL) THEN
         PHI_LS_P(II,JJ) = PHI_LS_OTHER/REAL(N_INT_CELLS,EB)
         U_LS(II,JJ) = U_LS_OTHER/REAL(N_INT_CELLS,EB)
         V_LS(II,JJ) = V_LS_OTHER/REAL(N_INT_CELLS,EB)
         Z_LS(II,JJ) = Z_LS_OTHER/REAL(N_INT_CELLS,EB)
      ENDIF
END SELECT

END SUBROUTINE FILL_BOUNDARY_VALUES

END SUBROUTINE GET_BOUNDARY_VALUES


!> \brief Compute components of spread rate vector

SUBROUTINE LEVEL_SET_SPREAD_RATE

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP
INTEGER :: I,J,IM1,IP1,JM1,JP1
REAL(EB) :: DPHIDX,DPHIDY,F_EAST,F_WEST,F_NORTH,F_SOUTH,MAG_F,ROS_MAG,SLOPE_DIR
REAL(EB) :: COS_THETA,SIN_THETA,XSF,YSF,UMF_DUM
REAL(EB) :: AROS,A_ELPS,A_ELPS2,BROS,B_ELPS2,B_ELPS,C_ELPS,DENOM,ROS_TMP,LB,LBD,HB
REAL(EB) :: UMF_X,UMF_Y,UMF_MAG,UMF_TMP,WIND_FACTOR,PHI_W_X,PHI_W_Y,PHI_S,PHX,PHY,MAG_PHI,THETA_ELPS
REAL(EB) :: NORMAL_FIRELINE(2)
REAL(EB), POINTER, DIMENSION(:,:) :: PHI_LS_P
TYPE(SURFACE_TYPE), POINTER :: SF

IF (PREDICTOR) THEN
   PHI_LS_P => PHI_LS
ELSE
   PHI_LS_P => PHI1_LS
ENDIF

SR_X_LS = 0.0_EB ; SR_Y_LS = 0.0_EB

!$OMP PARALLEL DO PRIVATE(I,J,IM1,IP1,JM1,JP1,F_EAST,F_WEST,F_NORTH,F_SOUTH,DPHIDX,DPHIDY,MAG_F,ROS_MAG,SLOPE_DIR, &
!$OMP& COS_THETA,SIN_THETA,XSF,YSF,UMF_DUM,AROS,A_ELPS,A_ELPS2,BROS,B_ELPS2,B_ELPS,C_ELPS,DENOM,ROS_TMP,LB,LBD,HB, &
!$OMP& UMF_X,UMF_Y,UMF_MAG,UMF_TMP,WIND_FACTOR,PHI_W_X,PHI_W_Y,PHI_S,PHX,PHY,MAG_PHI,THETA_ELPS,NORMAL_FIRELINE,SF) &
!$OMP& IF(IBAR*JBAR>=256)
FLUX_ILOOP: DO J=1,JBAR

   JM1 = J-1
   JP1 = J+1

   DO I=1,IBAR

      IM1 = I-1
      IP1 = I+1

      F_EAST  = 0.5_EB*( PHI_LS_P(I,J) + PHI_LS_P(IP1,J) )
      F_WEST  = 0.5_EB*( PHI_LS_P(I,J) + PHI_LS_P(IM1,J) )
      F_NORTH = 0.5_EB*( PHI_LS_P(I,J) + PHI_LS_P(I,JP1) )
      F_SOUTH = 0.5_EB*( PHI_LS_P(I,J) + PHI_LS_P(I,JM1) )

      DPHIDX = (F_EAST-F_WEST)   * RDX(I)
      DPHIDY = (F_NORTH-F_SOUTH) * RDY(J)

      MAG_F = SQRT(DPHIDX**2 + DPHIDY**2)

      IF (MAG_F > 0._EB) THEN   !components of unit vector normal to PHI contours
         NORMAL_FIRELINE(1) = -DPHIDX/MAG_F
         NORMAL_FIRELINE(2) = -DPHIDY/MAG_F
         XSF =  DPHIDY
         YSF = -DPHIDX
      ELSE
        NORMAL_FIRELINE = 0._EB
        XSF=0._EB
        YSF=0._EB
      ENDIF

      SF => SURFACE(LS_SURF_INDEX(I,J))

      ! Surfaces without level set spread have zero spread rate (SR_X_LS and SR_Y_LS are zeroed above)
      IF (.NOT. SF%VEG_LSET_SPREAD) CYCLE
      
      ! ROS does not change with wind or slope
      IF (SF%VEG_LSET_ROS_FIXED) THEN
         SR_X_LS(I,J) = SF%VEG_LSET_ROS_00*NORMAL_FIRELINE(1) !spread rate components
         SR_Y_LS(I,J) = SF%VEG_LSET_ROS_00*NORMAL_FIRELINE(2)
      ELSE

         ! Midflame wind for the Rothermel wind factor. Factor 60 converts U from m/s to m/min. The ellipse model uses the wind
         ! speed, and the vector model uses the wind component normal to the fireline.

         UMF_X = 60._EB*U_LS(I,J)
         UMF_Y = 60._EB*V_LS(I,J)
         IF (LEVEL_SET_PROJECTION_INDEX==2) THEN
            UMF_MAG = MAX(0._EB,UMF_X*NORMAL_FIRELINE(1) + UMF_Y*NORMAL_FIRELINE(2))
         ELSE
            UMF_MAG = SQRT(UMF_X**2 + UMF_Y**2)
         ENDIF

         ! Compute wind factor affecting spread rate R(U) = R_0*(1+WIND_FACTOR)

         IF (SF%I_RAMP_LS_WIND>0) THEN
            WIND_FACTOR = EVALUATE_RAMP(UMF_MAG/60._EB,SF%I_RAMP_LS_WIND)
         ELSE
            WIND_FACTOR = SF%C_ROTH * ((3.281_EB * UMF_MAG)**SF%B_ROTH) * SF%BETA_ROTH ! Bova et al., Eq. A1
         ENDIF

         SELECT CASE (LEVEL_SET_PROJECTION_INDEX)

            CASE (1)

               ! Richards/FARSITE ellipse model: build the effective wind+slope direction and magnitude, then project the
               ! ellipse spread rates onto x-y components.

               IF (UMF_MAG>TWENTY_EPSILON_EB) THEN
                  PHI_W_X = WIND_FACTOR*UMF_X/UMF_MAG
                  PHI_W_Y = WIND_FACTOR*UMF_Y/UMF_MAG
               ELSE
                  PHI_W_X = 0.0_EB
                  PHI_W_Y = 0.0_EB
               ENDIF

               ! Include Rothermel slope factor

               PHI_S = SQRT(PHI_S_X(I,J)**2+PHI_S_Y(I,J)**2)

               IF (PHI_S > 0.0_EB) THEN

                  ! Total phi (phi_w + phi_s) for the head fire spread rate

                  PHX = PHI_W_X + PHI_S_X(I,J)
                  PHY = PHI_W_Y + PHI_S_Y(I,J)
                  MAG_PHI = SQRT(PHX**2 + PHY**2)

                  ! THETA_ELPS is the direction of highest spread rate

                  THETA_ELPS = ATAN2(PHY,PHX)

                  ! "Effective midflame windspeed" used in length-to-breadth ratio calculation
                  ! is the wind + slope effect obtained by solving Phi_w eqs. above for UMF
                  ! 8/8/13 - Changed phi_ws to Phi_s below to match Farsite, i.e., instead of adding phi_w and phi_s
                  ! and then calculating effective wind speed, phi_s is converted to an effected wind speed and added
                  ! to UMF calculated from the wind. Effective U has units of m/min in Wilson formula.
                  ! 0.3048 ~= 1/3.281

                  UMF_TMP = 0.3048_EB/PHI_S*(PHI_S/(SF%C_ROTH*SF%BETA_ROTH))**(1._EB/SF%B_ROTH)

                  UMF_X = UMF_X + UMF_TMP*PHI_S_X(I,J)
                  UMF_Y = UMF_Y + UMF_TMP*PHI_S_Y(I,J)

               ELSE

                  MAG_PHI = SQRT(PHI_W_X**2 + PHI_W_Y**2)
                  THETA_ELPS = ATAN2(PHI_W_Y,PHI_W_X)

               ENDIF

               ! Convert ATAN2 output to compass system (0 to 2 pi CW from +Y-axis, Richards 1990)

               THETA_ELPS = PIO2 - THETA_ELPS
               IF (THETA_ELPS < 0.0_EB) THETA_ELPS = 2.0_EB*PI + THETA_ELPS

               COS_THETA = COS(THETA_ELPS)
               SIN_THETA = SIN(THETA_ELPS)

               ROS_TMP = SF%VEG_LSET_ROS_00*(1._EB + MAG_PHI)  ! Bova et al., Eq. A3

               ! Magnitude of effective wind speed at midflame height must be in units of m/s here (U in Eq. A6, Bova et al.)

               UMF_DUM = SQRT(UMF_X**2 + UMF_Y**2)/60.0_EB

               ! Length to breadth ratio of ellipse based on effective UMF (Bova et al., Eq. A6)

               LB = 0.936_EB * EXP(0.2566_EB * UMF_DUM) + 0.461_EB * EXP(-0.1548_EB * UMF_DUM) - 0.397_EB

               ! Constraint LB max = 8 from Finney 2004

               LB = MAX(1.0_EB,MIN(LB,8.0_EB))  ! (Bova et al., Eq. A7)

               ! Head to back ratio based on LB

               LBD = SQRT(LB**2 - 1.0_EB)
               HB = (LB + LBD) / (LB - LBD)

               ! A_ELPS and B_ELPS notation is consistent with Farsite and Richards

               B_ELPS =  0.5_EB * (ROS_TMP + ROS_TMP/HB)
               B_ELPS2 = B_ELPS**2
               A_ELPS =  B_ELPS / LB
               A_ELPS2=  A_ELPS**2
               C_ELPS =  B_ELPS - (ROS_TMP/HB)

               ! Denominator used in spread rate equation from Richards, Intnl. J. Num. Methods Eng. 1990
               ! and in LS vs Farsite paper, Bova et al., Intnl. J. Wildland Fire, 25(2):229-241, 2015

               AROS  = XSF*COS_THETA - YSF*SIN_THETA
               BROS  = XSF*SIN_THETA + YSF*COS_THETA
               DENOM = A_ELPS2*BROS**2 + B_ELPS2*AROS**2

               IF (DENOM > 0._EB) THEN
                  DENOM = 1._EB / SQRT(DENOM)
               ELSE
                  DENOM = 0._EB
               ENDIF

               ! This is with A_ELPS2 and B_ELPS2 notation consistent with Finney and Richards and in Bova et al. 2015 IJWF 2015

               SR_X_LS(I,J) = DENOM * ( A_ELPS2*COS_THETA*BROS - B_ELPS2*SIN_THETA*AROS) + C_ELPS*SIN_THETA  ! Bova et al., Eq. A8
               SR_Y_LS(I,J) = DENOM * (-A_ELPS2*SIN_THETA*BROS - B_ELPS2*COS_THETA*AROS) + C_ELPS*COS_THETA  ! Bova et al., Eq. A9

            CASE (2)

               ! Vector model: the fireline advances along its normal at R_0*(1+WIND_FACTOR+PHI_S_N), where
               ! PHI_S_N=(PHI_S.n)**2/|PHI_S| is the Rothermel slope factor of the terrain slope component normal to
               ! the fireline.

               MAG_PHI = WIND_FACTOR
               PHI_S = SQRT(PHI_S_X(I,J)**2+PHI_S_Y(I,J)**2)
               IF (PHI_S>0._EB) &
                  MAG_PHI = MAG_PHI + MAX(0._EB,PHI_S_X(I,J)*NORMAL_FIRELINE(1)+PHI_S_Y(I,J)*NORMAL_FIRELINE(2))**2/PHI_S
               ROS_TMP = SF%VEG_LSET_ROS_00*(1._EB + MAG_PHI)
               SR_X_LS(I,J) = ROS_TMP*NORMAL_FIRELINE(1)
               SR_Y_LS(I,J) = ROS_TMP*NORMAL_FIRELINE(2)

         END SELECT

         ! Project spread rates from slope to horizontal plane
         ROS_MAG = SQRT(SR_X_LS(I,J)**2 + SR_Y_LS(I,J)**2)
         IF (ROS_MAG > TWENTY_EPSILON_EB) THEN
            SLOPE_DIR = (DZTDX(I,J)*SR_X_LS(I,J) + DZTDY(I,J)*SR_Y_LS(I,J))/ROS_MAG
            SR_X_LS(I,J) = SR_X_LS(I,J)/SQRT(1._EB+SLOPE_DIR**2)
            SR_Y_LS(I,J) = SR_Y_LS(I,J)/SQRT(1._EB+SLOPE_DIR**2)
         ENDIF

      ENDIF

   ENDDO

ENDDO FLUX_ILOOP
!$OMP END PARALLEL DO

END SUBROUTINE LEVEL_SET_SPREAD_RATE


!> \brief Compute the flux terms of the level set equation
!>
!> \details Use the spread rate [SR_X_LS,SR_Y_LS] to compute the limited scalar gradient and take dot product with
!> spread rate vector to get advective flux

SUBROUTINE LEVEL_SET_ADVECT_FLUX

INTEGER :: I,J
REAL(EB) :: Z(4)
REAL(EB), POINTER, DIMENSION(:,:) :: PHI_LS_P,FLUX_LS_P,F_X,F_Y
REAL(EB) :: DPHIDX,DPHIDY,SR_X_AVG,SR_Y_AVG

F_X => LS_WORK1
F_Y => LS_WORK2

IF (PREDICTOR) THEN
   PHI_LS_P => PHI_LS
   FLUX_LS_P => FLUX0_LS
ELSE
   PHI_LS_P => PHI1_LS
   FLUX_LS_P => FLUX1_LS
ENDIF

!$OMP PARALLEL PRIVATE(I,J,Z,SR_X_AVG,SR_Y_AVG,DPHIDX,DPHIDY) IF(IBAR*JBAR>=256)
!$OMP DO
DO J=1,JBAR
   DO I=0,IBAR
      Z(1) = PHI_LS_P(I-1,J)
      Z(2) = PHI_LS_P(I  ,J)
      Z(3) = PHI_LS_P(I+1,J)
      Z(4) = PHI_LS_P(I+2,J)
      SR_X_AVG = 0.5_EB*(SR_X_LS(MIN(I+1,IBAR),J)+SR_X_LS(MAX(1,I),J))
      F_X(I,J) = SCALAR_FACE_VALUE_LS(SR_X_AVG,Z,LIMITER_LS)
   ENDDO
ENDDO
!$OMP END DO NOWAIT

!$OMP DO
DO J=0,JBAR
   DO I=1,IBAR
      Z(1) = PHI_LS_P(I,J-1)
      Z(2) = PHI_LS_P(I,J  )
      Z(3) = PHI_LS_P(I,J+1)
      Z(4) = PHI_LS_P(I,J+2)
      SR_Y_AVG = 0.5_EB*(SR_Y_LS(I,MIN(J+1,JBAR))+SR_Y_LS(I,MAX(1,J)))
      F_Y(I,J) = SCALAR_FACE_VALUE_LS(SR_Y_AVG,Z,LIMITER_LS)
   ENDDO
ENDDO
!$OMP END DO

!$OMP DO
DO J=1,JBAR
   DO I=1,IBAR
      IF (.NOT. SURFACE(LS_SURF_INDEX(I,J))%VEG_LSET_SPREAD) CYCLE
      DPHIDX = (F_X(I,J)-F_X(I-1,J))*RDX(I)
      DPHIDY = (F_Y(I,J)-F_Y(I,J-1))*RDY(J)
      FLUX_LS_P(I,J) = SR_X_LS(I,J)*DPHIDX + SR_Y_LS(I,J)*DPHIDY
   ENDDO
ENDDO
!$OMP END DO
!$OMP END PARALLEL

END SUBROUTINE LEVEL_SET_ADVECT_FLUX


!> \brief Compute the scalar value on the flux at a cell face
!>
!> \param SR_XY If positive, indicates that flow is from left to right
!> \param Z Scalar quantity
!> \param LIMITER Flux limiter (1) first-order upwinding (monotone), (2) SUPERBEE, (3) MINMOD
!> \details
!                           face
!    |     o     |     o     |     o     |     o     |
!         Z(1)        Z(2)        Z(3)        Z(4)
!
PURE REAL(EB) FUNCTION SCALAR_FACE_VALUE_LS(SR_XY,Z,LIMITER)

INTEGER, INTENT(IN) :: LIMITER
REAL(EB), INTENT(IN) :: SR_XY
REAL(EB), INTENT(IN), DIMENSION(4) :: Z
REAL(EB) :: B,DZLOC,DZUP,R,ZUP,ZDWN

IF (SR_XY > 0._EB) THEN  ! flow is left to right

   DZLOC = Z(3)-Z(2)
   DZUP  = Z(2)-Z(1)
   IF (ABS(DZLOC) > 0._EB) THEN
      R = DZUP/DZLOC
   ELSE
      R = 0._EB
   ENDIF
   ZUP  = Z(2)
   ZDWN = Z(3)

ELSE  ! flow is right to left

   DZLOC = Z(3)-Z(2)
   DZUP  = Z(4)-Z(3)
   IF (ABS(DZLOC) > 0._EB) THEN
      R = DZUP/DZLOC
   ELSE
      R = 0._EB
   ENDIF
   ZUP  = Z(3)
   ZDWN = Z(2)
ENDIF

IF (LIMITER==1) THEN
   B = 0._EB
ELSEIF (LIMITER==2) THEN
   B = MAX(0._EB,MIN(2._EB*R,1._EB),MIN(R,2._EB))
ELSEIF (LIMITER==3) THEN
   B = MAX(0._EB,MIN(1._EB,R))
ELSE
   B = 0._EB
ENDIF

SCALAR_FACE_VALUE_LS = ZUP + 0.5_EB * B * ( ZDWN - ZUP )

END FUNCTION SCALAR_FACE_VALUE_LS


!> \brief Calculate the Rothermel no-wind, no-slope rate of spread.
!>
!>
!> \details The Rothermel model as described in Bachmann's thesis.

REAL(EB) FUNCTION ROS_NO_WIND_NO_SLOPE(ROTHERMEL_FUEL_INDEX,SURF_INDEX)

INTEGER, INTENT(IN) :: ROTHERMEL_FUEL_INDEX,SURF_INDEX
REAL(EB) :: W0,W0D1,W0D2,W0D3,W0LH,W0LW,MD1,MD2,MD3,MLH,MLW,SVD1,SVD2,SVD3,SVLH,SVLW,DEPTH,RHOP,HEAT,ST,SE,MX
REAL(EB) :: SWD1,SWD2,SWD3,SWLH,SWLW,SWD,SWL,SWT,S2WT,SW2D,SW2L,SWMD,SWML,SIGMA,RHOB,BETA, &
            BETAOPT,WND,WNL,HND1,HND2,HND3,HNLH,HNLW,HND,HNL,BIGW,HNMD,MFDEAD,MXLIVE,RML,RMD,ETAMD,ETAML,ETAM, &
            ETAS,GAMMAMAX,BIGA,GAMMA,BIGIR,XI,EPSD1,EPSD2,EPSD3,EPSLH,EPSLW,BIGQD1,BIGQD2, &
            BIGQD3,BIGQLH,BIGQLW,HSKZ,HSK
TYPE(SURFACE_TYPE), POINTER :: SF

SF => SURFACE(SURF_INDEX)

MD1 = SF%VEG_LSET_M1
MD2 = SF%VEG_LSET_M10
MD3 = SF%VEG_LSET_M100
MLW = SF%VEG_LSET_MLW
MLH = SF%VEG_LSET_MLH

! These size-class SAVs (1/m) are the same for all fuel models: 10-h, 100-h, live herbaceous, live woody
SVD2=358._EB ; SVD3=98._EB ; SVLH=4921._EB ; SVLW=4921._EB
! These thermophysical properties are the same for all fuel models
ST=0.0555_EB ; SE=0.01_EB ; HEAT=18607._EB ; RHOP=512._EB

SELECT CASE(ROTHERMEL_FUEL_INDEX)
   CASE(0)  ! Custom homogeneous fuel from SURF layer properties (assumes single dead fuel class)
      W0D1=SF%VEG_LSET_SURF_LOAD ; W0D2=0._EB ; W0D3=0._EB ; W0LH=0._EB ; W0LW=0._EB
      SVD1=SF%VEG_LSET_SIGMA*100._EB; MX=0.3_EB ; DEPTH=SF%VEG_LSET_HT
      MD2=0._EB ; MD3=0._EB ; MLH=0._EB ; MLW=0._EB
   CASE(1)  ! 'Short Grass'
      W0D1=0.1659_EB  ; W0D2=0._EB      ; W0D3=0._EB      ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=11483._EB  ; MX=0.12_EB      ; DEPTH=0.3048_EB
   CASE(2)  ! 'Timbergrass'
      W0D1=0.448_EB   ; W0D2=0.224_EB   ; W0D3=0.112_EB   ; W0LH=0.112_EB   ; W0LW=0._EB
      SVD1=9842._EB   ; MX=0.15_EB      ; DEPTH=0.3048_EB
   CASE(3)  ! 'Tall Grass'
      W0D1=0.675_EB   ; W0D2=0._EB      ; W0D3=0._EB      ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=4921._EB   ; MX=0.25_EB      ; DEPTH=0.762_EB
   CASE(4)  ! 'Chaparral'
      W0D1=1.123_EB   ; W0D2=0.899_EB   ; W0D3=0.448_EB   ; W0LH=1.123_EB   ; W0LW=0._EB
      SVD1=6562._EB   ; MX=0.20_EB      ; DEPTH=1.829_EB
   CASE(5)  ! 'Brush'
      W0D1=0.224_EB   ; W0D2=0.112_EB   ; W0D3=0._EB      ; W0LH=0._EB      ; W0LW=0.448_EB
      SVD1=6562._EB   ; MX=0.20_EB      ; DEPTH=0.6096_EB
   CASE(6)  ! 'Dormant Brush'
      W0D1=0.336_EB   ; W0D2=0.56_EB    ; W0D3=0.448_EB   ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=5741._EB   ; MX=0.25_EB      ; DEPTH=0.762_EB
   CASE(7)  ! 'Southern Rough'
      W0D1=0.255_EB   ; W0D2=0.419_EB   ; W0D3=0.336_EB   ; W0LH=0._EB      ; W0LW=0.083_EB
      SVD1=5741._EB   ; MX=0.40_EB      ; DEPTH=0.762_EB
   CASE(8)  ! 'Closed Timber Litter'
      W0D1=0.336_EB   ; W0D2=0.224_EB   ; W0D3=0.56_EB    ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=6562._EB   ; MX=0.30_EB      ; DEPTH=0.06096_EB
   CASE(9)  ! ID='Hardwood Litter'
      W0D1=0.655_EB   ; W0D2=0.092_EB   ; W0D3=0.034_EB   ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=8202._EB   ; MX=0.25_EB      ; DEPTH=0.06096_EB
   CASE(10)  ! 'Timber'
      W0D1=0.675_EB   ; W0D2=0.448_EB   ; W0D3=1.123_EB   ; W0LH=0._EB      ; W0LW=0.448_EB
      SVD1=6562._EB   ; MX=0.25_EB      ; DEPTH=0.3048_EB
   CASE(11)  ! 'Light Slash'
      W0D1=0.336_EB   ; W0D2=1.011_EB   ; W0D3=1.235_EB   ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=4921._EB   ; MX=0.15_EB      ; DEPTH=0.3048_EB
   CASE(12)  ! ID='Medium Slash'
      W0D1=0.899_EB   ; W0D2=3.145_EB   ; W0D3=3.706_EB   ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=4921._EB   ; MX=0.20_EB      ; DEPTH=0.70104_EB
   CASE(13)  ! 'Heavy Slash'
      W0D1=1.571_EB   ; W0D2=5.165_EB   ; W0D3=6.288_EB   ; W0LH=0._EB      ; W0LW=0._EB
      SVD1=4921._EB   ; MX=0.25_EB      ; DEPTH=0.9144_EB
   CASE DEFAULT
      ROS_NO_WIND_NO_SLOPE = 0._EB
      RETURN
END SELECT

IF (SF%VEG_LSET_HT>0._EB) DEPTH = SF%VEG_LSET_HT
SF%VEG_LSET_HT = DEPTH

W0 = (W0D1 + W0D2 + W0D3 + W0LH + W0LW)
! Rescale loading if user-specified
IF (SF%VEG_LSET_SURF_LOAD>0._EB .AND. W0>TWENTY_EPSILON_EB) THEN
   W0D1 = SF%VEG_LSET_SURF_LOAD/W0*W0D1
   W0D2 = SF%VEG_LSET_SURF_LOAD/W0*W0D2
   W0D3 = SF%VEG_LSET_SURF_LOAD/W0*W0D3
   W0LH = SF%VEG_LSET_SURF_LOAD/W0*W0LH
   W0LW = SF%VEG_LSET_SURF_LOAD/W0*W0LW
   W0 = (W0D1 + W0D2 + W0D3 + W0LH + W0LW)
ELSE
   SF%VEG_LSET_SURF_LOAD = W0
ENDIF

! Auxiliary functions

SWD1 = SVD1*W0D1
SWD2 = SVD2*W0D2
SWD3 = SVD3*W0D3
SWLH = SVLH*W0LH
SWLW = SVLW*W0LW
SWD  = SWD1 + SWD2 + SWD3
SWL  = SWLH + SWLW
SWT  = SWD + SWL
S2WT = SVD1**2*W0D1 + SVD2**2*W0D2 + SVD3**2*W0D3 + SVLH**2*W0LH + SVLW**2*W0LW
SW2D = SVD1*W0D1**2 + SVD2*W0D2**2 + SVD3*W0D3**2
SW2L = SVLH*W0LH**2 + SVLW*W0LW**2
SWMD = SWD1*MD1 + SWD2*MD2 + SWD3*MD3
SWML = SWLH*MLH + SWLW*MLW

IF (SWT <= TWENTY_EPSILON_EB) THEN
   ROS_NO_WIND_NO_SLOPE = 0._EB
   RETURN
ENDIF

! Characteristic surface-to-volume ratio [R(71,72)]

SIGMA = S2WT/SWT
SF%VEG_LSET_SIGMA = SIGMA*0.01_EB  ! Convert from 1/m to 1/cm

! Mean bulk density [R(74)]

RHOB = W0/MAX(DEPTH,TWENTY_EPSILON_EB)

! Mean packing ratio [R(31,73)]

BETA = RHOB/RHOP
! Specification of load, depth AND beta implies different material density
IF (SF%VEG_LSET_BETA>0._EB) BETA = SF%VEG_LSET_BETA
SF%VEG_LSET_BETA = BETA

! Optimal packing ratio [R(37)]

BETAOPT = 8.8578_EB*SIGMA**(-0.8189_EB)

! Net fuel loading [R(60), adjusted by A.(p.88) and R(59)]

IF (ABS(SWD)<=TWENTY_EPSILON_EB) THEN
   WND = 0._EB
ELSE
   WND = (SW2D/SWD)*(1._EB - ST)
ENDIF

IF (ABS(SWL)<=TWENTY_EPSILON_EB) THEN
   WNL = 0._EB
ELSE
   WNL = (SW2L/SWL)*(1._EB - ST)
ENDIF

! Mineral damping coefficient [R(62)]

ETAS = 0.174_EB*SE**(-0.19_EB)

! Ratio of "fine" fuel loadings,dead/living [Albini,p.89]

HND1 = 0.20482_EB*W0D1*EXP(-452.76_EB/SVD1)
HND2 = 0.20482_EB*W0D2*EXP(-452.76_EB/SVD2)
HND3 = 0.20482_EB*W0D3*EXP(-452.76_EB/SVD3)
HNLH = 0.20482_EB*W0LH*EXP(-1640.42_EB/SVLH)
HNLW = 0.20482_EB*W0LW*EXP(-1640.42_EB/SVLW)
HND = HND1 + HND2 + HND3
HNL = HNLH + HNLW
IF (ABS(SWL)<=TWENTY_EPSILON_EB .OR. HNL<=TWENTY_EPSILON_EB) THEN
   BIGW = 0._EB
ELSE
   BIGW = HND/HNL
ENDIF

! Moisture content of "fine" dead fuel [Albini,p.89]

HNMD = HND1*MD1 + HND2*MD2 + HND3*MD3
IF (HND > TWENTY_EPSILON_EB) THEN
   MFDEAD = HNMD/HND
ELSE
   MFDEAD = 0._EB
ENDIF

! Moisture of extinction of living fuel [R(88),Albini,p.89]

MXLIVE = 2.9_EB*BIGW*(1._EB - (MFDEAD/MX)) - 0.226_EB
MXLIVE = MAX(MXLIVE,MX) ! Ensure mxlive is at least mx

! Moisture ratios [R(65,66)]

IF (ABS(SWL)<=TWENTY_EPSILON_EB) THEN
   RML = 0._EB
ELSE
   RML = SWML/(SWL*MXLIVE)
ENDIF

IF (ABS(SWD)<=TWENTY_EPSILON_EB) THEN
   RMD = 0._EB
ELSE
   RMD = SWMD/(SWD*MX)
ENDIF

! Limit moisture ratios to 1.0
RMD = MIN(RMD,1._EB)
RML = MIN(RML,1._EB)

! Moisture damping coefficients [R(64)]

ETAMD = 1._EB - (2.59_EB*RMD) + (5.11_EB*RMD**2) - (3.52_EB*RMD**3)
ETAML = 1._EB - (2.59_EB*RML) + (5.11_EB*RML**2) - (3.52_EB*RML**3)
ETAM  = WND*ETAMD + WNL*ETAML

! Maximum reaction velocity [R(36,68)]

GAMMAMAX = (0.16828_EB*SIGMA**(1.5_EB))/(29700._EB + 0.5997_EB*SIGMA**(1.5_EB))

! A [R(70),Albini p.88]

BIGA = 340.53_EB*SIGMA**(-0.7913_EB)

! Potential reaction velocity [R(38)]

GAMMA = GAMMAMAX*(BETA/BETAOPT)**(BIGA)*EXP(BIGA*(1._EB - (BETA/BETAOPT)))

! Propagating flux ratio [R(42)]

XI = EXP((0.792_EB + 0.37597_EB*SQRT(SIGMA))*(BETA + 0.1_EB))/(192._EB + 0.0791_EB*SIGMA)

! Effective heating number [R(14,77)]

EPSD1 = EXP(-452.76_EB/SVD1)
EPSD2 = EXP(-452.76_EB/SVD2)
EPSD3 = EXP(-452.76_EB/SVD3)
EPSLH = EXP(-452.76_EB/SVLH)
EPSLW = EXP(-452.76_EB/SVLW)

! Heat of pre-ignition [R(12,78)]

BIGQD1 = 581.5_EB + 2595.7_EB*MD1
BIGQD2 = 581.5_EB + 2595.7_EB*MD2
BIGQD3 = 581.5_EB + 2595.7_EB*MD3
BIGQLH = 581.5_EB + 2595.7_EB*MLH
BIGQLW = 581.5_EB + 2595.7_EB*MLW

! Heat sink [R(77)]

HSKZ = SVD1*W0D1*EPSD1*BIGQD1 + SVD2*W0D2*EPSD2*BIGQD2 + SVD3*W0D3*EPSD3*BIGQD3 + SVLH*W0LH*EPSLH*BIGQLH + &
       SVLW*W0LW*EPSLW*BIGQLW
HSK  = RHOB*HSKZ/SWT

! Reaction intensity [R(27,58),Albini,p.89]

BIGIR = GAMMA*HEAT*ETAS*ETAM

IF (SF%VEG_LSET_FIREBASE_TIME<0._EB) SF%VEG_LSET_FIREBASE_TIME = 756._EB/SF%VEG_LSET_SIGMA   ! Albini (Eq. 14)
SF%BURN_DURATION = SF%VEG_LSET_FIREBASE_TIME

! Rate of spread [R(52)] and the rate of spread in the absence of wind and with no slope.

IF (HSK > TWENTY_EPSILON_EB) THEN
   ROS_NO_WIND_NO_SLOPE = (BIGIR*XI)/HSK
ELSE
   ROS_NO_WIND_NO_SLOPE = 0._EB
ENDIF

END FUNCTION ROS_NO_WIND_NO_SLOPE

!> \brief Update quantities which are used to output metrics for quantifying fire spread 
!>
!> \param T Current time (s)
!> \param DT Time step (s)
!> \param NM Mesh number
!> \details: Cycles through each solid wall cell and CFACE and populates output arrays as needed

SUBROUTINE UPDATE_FIRE_SPREAD_OUTPUTS(T,DT,NM)

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
INTEGER :: ICF,IW,OUTPUT_INDEX
TYPE(WALL_TYPE),    POINTER :: WC
TYPE(CFACE_TYPE),   POINTER :: CFA
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

CALL POINT_TO_MESH(NM)

!$OMP PARALLEL PRIVATE(IW,ICF,WC,CFA,BC,B1,SF,OUTPUT_INDEX) &
!$OMP& IF(N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS+N_INTERNAL_CFACE_CELLS>=256)
!$OMP DO SCHEDULE(STATIC)
DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   SF => SURFACE(WC%SURF_INDEX)
   OUTPUT_INDEX = IW
   CALL COMPUTE_FIRE_SPREAD_OUTPUTS(BC,B1,SF,OUTPUT_INDEX)
ENDDO
!$OMP END DO NOWAIT

!$OMP DO SCHEDULE(STATIC)
DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
   CFA => CFACE(ICF)
   IF (CFA%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE
   BC => BOUNDARY_COORD(CFA%BC_INDEX)
   B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
   SF => SURFACE(CFA%SURF_INDEX)
   OUTPUT_INDEX = ICF-INTERNAL_CFACE_CELLS_LB+N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   CALL COMPUTE_FIRE_SPREAD_OUTPUTS(BC,B1,SF,OUTPUT_INDEX)
ENDDO
!$OMP END DO
!$OMP END PARALLEL

CONTAINS

!> \brief Compute output metrics for quantifying fire spread 
!> 
!> For level set, fire arrival and residence time is already stored in B1%T_IGN and B1%BURN_DURATION.
!> In other cases, fire presence is detected in the cell adjacent to the solid face by evaluating
!> HRRPUV against the default smokeview threshold.

SUBROUTINE COMPUTE_FIRE_SPREAD_OUTPUTS(BC_LOC,B1_LOC,SF_LOC,OUT_IDX)

TYPE(BOUNDARY_COORD_TYPE), INTENT(IN) :: BC_LOC
TYPE(BOUNDARY_PROP1_TYPE), INTENT(IN) :: B1_LOC
TYPE(SURFACE_TYPE), INTENT(IN) :: SF_LOC
INTEGER, INTENT(IN) :: OUT_IDX
REAL(EB) :: HRRPUVCUT
LOGICAL :: FIRE_PRESENT

FIRE_PRESENT = .FALSE.
HRRPUVCUT = 1.E3_EB*MIN(200._EB,20._EB/CHARACTERISTIC_CELL_SIZE)
IF (Q(BC_LOC%IIG,BC_LOC%JJG,BC_LOC%KKG)>HRRPUVCUT) FIRE_PRESENT = .TRUE.

IF (STORE_FIRE_ARRIVAL) THEN
   IF (SF_LOC%VEG_LSET_SPREAD) THEN
      IF (FIRE_ARRIVAL_TIME(OUT_IDX)>9.E5_EB .AND. B1_LOC%T_IGN<9.E5_EB) FIRE_ARRIVAL_TIME(OUT_IDX) = B1_LOC%T_IGN
   ELSE
      IF (FIRE_PRESENT .AND. FIRE_ARRIVAL_TIME(OUT_IDX)>9.E5_EB) FIRE_ARRIVAL_TIME(OUT_IDX) = T
      ! reset if threshold is not met for 1/100th of a second
      IF (.NOT. FIRE_PRESENT .AND. ABS(T-FIRE_ARRIVAL_TIME(OUT_IDX)) < 0.01_EB) FIRE_ARRIVAL_TIME(OUT_IDX) = 1.E6_EB
   ENDIF
ENDIF

IF (STORE_FIRE_RESIDENCE) THEN
   IF (SF_LOC%VEG_LSET_SPREAD) THEN
      IF (FIRE_RESIDENCE_TIME(OUT_IDX)<TWENTY_EPSILON_EB .AND. B1_LOC%T_IGN<9.E5_EB) &
         FIRE_RESIDENCE_TIME(OUT_IDX) = B1_LOC%BURN_DURATION
   ELSE
      IF (FIRE_PRESENT) FIRE_RESIDENCE_TIME(OUT_IDX) = FIRE_RESIDENCE_TIME(OUT_IDX) + DT
      ! reset if threshold is not met for 1/100th of a second
      IF (.NOT. FIRE_PRESENT .AND. FIRE_RESIDENCE_TIME(OUT_IDX)<0.01_EB) FIRE_RESIDENCE_TIME(OUT_IDX) = 0._EB
   ENDIF
ENDIF

END SUBROUTINE COMPUTE_FIRE_SPREAD_OUTPUTS

END SUBROUTINE UPDATE_FIRE_SPREAD_OUTPUTS

END MODULE VEGE
