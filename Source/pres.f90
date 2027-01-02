!> \brief Find the perturbation pressure by solving Poisson's equation using Crayfishpak FFT-based solver

MODULE PRES

USE PRECISION_PARAMETERS
USE MESH_POINTERS

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

PUBLIC PRESSURE_SOLVER_COMPUTE_RHS,PRESSURE_SOLVER_FFT,TUNNEL_POISSON_SOLVER,PRESSURE_SOLVER_CHECK_RESIDUALS, &
       COMPUTE_VELOCITY_ERROR,APPLY_AITKEN_PRESSURE_RELAX,APPLY_ANDERSON_PRESSURE_RELAX,INVALIDATE_ANDERSON_PRESSURE_CACHE

! [HOOK:audit/fluid-pres] Opt-in Aitken Delta^2 dynamic relaxation state for multi-mesh pressure iterations
TYPE AITKEN_MESH_BUF_TYPE
   REAL(EB), ALLOCATABLE, DIMENSION(:) :: R_PREV
END TYPE AITKEN_MESH_BUF_TYPE
TYPE(AITKEN_MESH_BUF_TYPE), ALLOCATABLE, SAVE :: AITKEN_BUF(:)
LOGICAL, SAVE :: AITKEN_ENV_CHECKED = .FALSE., AITKEN_ENABLED = .FALSE.
REAL(EB), SAVE :: AITKEN_OMEGA = 1._EB, AITKEN_VERR_PREV = 0._EB

! [HOOK:proto/pres-anderson-accel] Opt-in Depth-m Anderson Acceleration state for multi-mesh pressure iterations
INTEGER, PARAMETER :: ANDERSON_MAX_DEPTH = 6
REAL(EB), PARAMETER :: ANDERSON_TIK = 5.E-2_EB
TYPE ANDERSON_MESH_BUF_TYPE
   INTEGER :: TOPO_EPOCH = -1
   INTEGER :: N_EXT_SAVED = -1
   INTEGER :: N_WALL_SAVED = -1
   INTEGER :: N_ACT = 0
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACTIVE_IW
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_II
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_JJ
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_KK
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_IOR
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_NOM
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_IIO
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_JJO
   INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ACT_KKO
   LOGICAL,  ALLOCATABLE, DIMENSION(:)   :: ACT_IS_1TO1
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: ACT_W_SELF
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: ACT_W_OTHER
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: X_PREV
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: G_PREV
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: F_PREV
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: X_CUR
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: G_CUR
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: F_CUR
   REAL(EB), ALLOCATABLE, DIMENSION(:)   :: H_BASE
   REAL(EB), ALLOCATABLE, DIMENSION(:,:) :: DF_HIST
   REAL(EB), ALLOCATABLE, DIMENSION(:,:) :: DG_HIST
   REAL(EB), ALLOCATABLE, DIMENSION(:,:) :: DX_HIST
END TYPE ANDERSON_MESH_BUF_TYPE
TYPE(ANDERSON_MESH_BUF_TYPE), ALLOCATABLE, TARGET, SAVE :: ANDERSON_BUF(:)
LOGICAL,  SAVE :: ANDERSON_ENV_CHECKED = .FALSE., ANDERSON_ENABLED = .FALSE.
INTEGER,  SAVE :: ANDERSON_M_MAX = 3, ANDERSON_M_HIST = 0, ANDERSON_HEAD = 0, ANDERSON_TOPO_EPOCH = 0
REAL(EB), SAVE :: ANDERSON_BETA = 1._EB, ANDERSON_VERR_PREV = 0._EB

CONTAINS

SUBROUTINE PRESSURE_SOLVER_COMPUTE_RHS(T,DT,NM)

USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_IS_FINITE
USE FDS_DIAGNOSTICS, ONLY: DIAG_TRACK_OPEN_BACKFLOW
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP
USE GLOBAL_CONSTANTS, ONLY: SOLID_PHASE_ONLY,FREEZE_VELOCITY,PREDICTOR,NEUMANN,DIRICHLET,OPEN_BOUNDARY,INTERPOLATED_BOUNDARY,&
                            T_BEGIN,U0,V0,W0,OPEN_WIND_BOUNDARY,CYLINDRICAL,T_USED,PRESSURE_ITERATIONS,CFL_MAX
INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
REAL(EB), PARAMETER :: OPEN_DIAG_SAFE_BIG = 1.E100_EB !< Clamp preventing FP64 overflow under FPE traps in OPEN diagnostic
REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW,HP,RHOP
INTEGER :: I,J,K,IW,IOR,NOM,IW_OPEN_MAX,IW_OPEN_MAX_T
REAL(EB) :: TRM1,TRM2,TRM3,TRM4,TNOW, &
            TSI,TIME_RAMP_FACTOR,DX_OTHER,DY_OTHER,DZ_OTHER,P_EXTERNAL,VEL_EDDY,H0, &
            UN_OPEN_MAX,UN_OPEN_MAX_T,CFL_OPEN_MAX,CFL_OPEN_MAX_T,UN_LOC,UN_PREV,RDN_LOC
LOGICAL :: TRACK_OPEN_DIAG,OPEN_FLIP,OPEN_FLIP_T
TYPE (VENTS_TYPE), POINTER :: VT
TYPE (WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE (BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE (EXTERNAL_WALL_TYPE), POINTER :: EWC

IF (SOLID_PHASE_ONLY) RETURN
IF (FREEZE_VELOCITY)  RETURN

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   UU => U
   VV => V
   WW => W
   HP => H
   RHOP => RHO
ELSE
   UU => US
   VV => VS
   WW => WS
   HP => HS
   RHOP => RHOS
ENDIF

TRACK_OPEN_DIAG = (PREDICTOR .AND. PRESSURE_ITERATIONS==1)
IW_OPEN_MAX     = 0
UN_OPEN_MAX     = 0._EB
CFL_OPEN_MAX    = 0._EB
OPEN_FLIP       = .FALSE.

!$OMP PARALLEL PRIVATE(IW_OPEN_MAX_T,UN_OPEN_MAX_T,CFL_OPEN_MAX_T,OPEN_FLIP_T)
IW_OPEN_MAX_T   = 0
UN_OPEN_MAX_T   = 0._EB
CFL_OPEN_MAX_T  = 0._EB
OPEN_FLIP_T     = .FALSE.

! Apply pressure boundary conditions at external cells.
! If Neumann, BXS, BXF, etc., contain dH/dx(x=XS), dH/dx(x=XF), etc.
! If Dirichlet, BXS, BXF, etc., contain H(x=XS), H(x=XF), etc.
! LBC, MBC and NBC are codes used be Poisson solver to denote type
! of boundary condition at x, y and z boundaries. See Crayfishpak
! manual for details.

!$OMP DO PRIVATE(IW,WC,EWC,BC,B1,I,J,K,IOR,NOM,DX_OTHER,DY_OTHER,DZ_OTHER,VT,TSI) &
!$OMP&   PRIVATE(TIME_RAMP_FACTOR,P_EXTERNAL,VEL_EDDY,H0,UN_LOC,UN_PREV,RDN_LOC)
WALL_CELL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS

   WC => WALL(IW)
   EWC => EXTERNAL_WALL(IW)
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   I   = BC%II
   J   = BC%JJ
   K   = BC%KK
   IOR = BC%IOR

   ! Apply pressure gradients at NEUMANN boundaries: dH/dn = -F_n - d(u_n)/dt

   IF_NEUMANN: IF (EWC%PRESSURE_BC_TYPE==NEUMANN) THEN

      SELECT CASE(IOR)
         CASE( 1)
            BXS(J,K) = HX(0)   *(-FVX(0,J,K)    + EWC%DUNDT)
         CASE(-1)
            BXF(J,K) = HX(IBP1)*(-FVX(IBAR,J,K) - EWC%DUNDT)
         CASE( 2)
            BYS(I,K) = HY(0)   *(-FVY(I,0,K)    + EWC%DUNDT)
         CASE(-2)
            BYF(I,K) = HY(JBP1)*(-FVY(I,JBAR,K) - EWC%DUNDT)
         CASE( 3)
            BZS(I,J) = HZ(0)   *(-FVZ(I,J,0)    + EWC%DUNDT)
         CASE(-3)
            BZF(I,J) = HZ(KBP1)*(-FVZ(I,J,KBAR) - EWC%DUNDT)
      END SELECT
   ENDIF IF_NEUMANN

   ! Apply pressures at DIRICHLET boundaries, depending on the specific type

   IF_DIRICHLET: IF (EWC%PRESSURE_BC_TYPE==DIRICHLET) THEN

      NOT_OPEN: IF (WC%BOUNDARY_TYPE/=OPEN_BOUNDARY .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN

         ! Solid boundary that uses a Dirichlet BC. Assume that the pressure at the boundary (BXS, etc) is the average of the
         ! last computed pressures in the ghost and adjacent gas cells.

         SELECT CASE(IOR)
            CASE( 1) ; BXS(J,K) = 0.5_EB*(HP(0,J,K)   +HP(1,J,K))    + WALL_WORK1(IW)
            CASE(-1) ; BXF(J,K) = 0.5_EB*(HP(IBAR,J,K)+HP(IBP1,J,K)) + WALL_WORK1(IW)
            CASE( 2) ; BYS(I,K) = 0.5_EB*(HP(I,0,K)   +HP(I,1,K))    + WALL_WORK1(IW)
            CASE(-2) ; BYF(I,K) = 0.5_EB*(HP(I,JBAR,K)+HP(I,JBP1,K)) + WALL_WORK1(IW)
            CASE( 3) ; BZS(I,J) = 0.5_EB*(HP(I,J,0)   +HP(I,J,1))    + WALL_WORK1(IW)
            CASE(-3) ; BZF(I,J) = 0.5_EB*(HP(I,J,KBAR)+HP(I,J,KBP1)) + WALL_WORK1(IW)
         END SELECT

      ENDIF NOT_OPEN

      ! Interpolated boundary -- set boundary value of H to be average of neighboring cells from previous time step
      ! HP from the neighboring mesh NOM has already been copied to the external cells of mesh NM in NO_FLUX.

      INTERPOLATED_ONLY: IF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) THEN

         NOM = EWC%NOM

         SELECT CASE(IOR)
            CASE( 1)
               DX_OTHER = MESHES(NOM)%DX(EWC%IIO_MIN)
               BXS(J,K) = (DX_OTHER*HP(1,J,K) + DX(1)*HP(0,J,K))/(DX(1)+DX_OTHER) + WALL_WORK1(IW)
            CASE(-1)
               DX_OTHER = MESHES(NOM)%DX(EWC%IIO_MIN)
               BXF(J,K) = (DX_OTHER*HP(IBAR,J,K) + DX(IBAR)*HP(IBP1,J,K))/(DX(IBAR)+DX_OTHER) + WALL_WORK1(IW)
            CASE( 2)
               DY_OTHER = MESHES(NOM)%DY(EWC%JJO_MIN)
               BYS(I,K) = (DY_OTHER*HP(I,1,K) + DY(1)*HP(I,0,K))/(DY(1)+DY_OTHER) + WALL_WORK1(IW)
            CASE(-2)
               DY_OTHER = MESHES(NOM)%DY(EWC%JJO_MIN)
               BYF(I,K) = (DY_OTHER*HP(I,JBAR,K) + DY(JBAR)*HP(I,JBP1,K))/(DY(JBAR)+DY_OTHER) + WALL_WORK1(IW)
            CASE( 3)
               DZ_OTHER = MESHES(NOM)%DZ(EWC%KKO_MIN)
               BZS(I,J) = (DZ_OTHER*HP(I,J,1) + DZ(1)*HP(I,J,0))/(DZ(1)+DZ_OTHER) + WALL_WORK1(IW)
            CASE(-3)
               DZ_OTHER = MESHES(NOM)%DZ(EWC%KKO_MIN)
               BZF(I,J) = (DZ_OTHER*HP(I,J,KBAR) + DZ(KBAR)*HP(I,J,KBP1))/(DZ(KBAR)+DZ_OTHER) + WALL_WORK1(IW)
         END SELECT

      ENDIF INTERPOLATED_ONLY

      ! OPEN (passive opening to exterior of domain) boundary. Apply inflow/outflow BC.

      OPEN_IF: IF (WC%BOUNDARY_TYPE==OPEN_BOUNDARY) THEN

         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         VT => VENTS(WC%VENT_INDEX)
         IF (ABS(VT%DYNAMIC_PRESSURE) > 0._EB) THEN
            IF (ABS(B1%T_IGN-T_BEGIN)<=TWENTY_EPSILON_EB .AND. VT%PRESSURE_RAMP_INDEX >=1) THEN
               TSI = T
            ELSE
               TSI = T - T_BEGIN
            ENDIF
            TIME_RAMP_FACTOR = EVALUATE_RAMP(TSI,VT%PRESSURE_RAMP_INDEX)
            P_EXTERNAL = TIME_RAMP_FACTOR*VT%DYNAMIC_PRESSURE/B1%RHO_F
         ELSE
            P_EXTERNAL = 0._EB
         ENDIF

         ! Synthetic eddy method for OPEN inflow boundaries

         VEL_EDDY = 0._EB
         IF (VT%N_EDDY>0) THEN
            SELECT CASE(ABS(VT%IOR))
               CASE(1); VEL_EDDY = VT%U_EDDY(J,K)
               CASE(2); VEL_EDDY = VT%V_EDDY(I,K)
               CASE(3); VEL_EDDY = VT%W_EDDY(I,J)
            END SELECT
         ENDIF

         ! Wind inflow boundary conditions

         H0 = 0.5_EB*(U0**2+V0**2+W0**2)

         IF (OPEN_WIND_BOUNDARY) THEN
            SELECT CASE(IOR)
               CASE( 1); H0 = HP(1,J,K)    + 0.5_EB/(DT*RDXN(0)   )*(U_WIND(K) + VEL_EDDY - UU(0,   J,K))
               CASE(-1); H0 = HP(IBAR,J,K) - 0.5_EB/(DT*RDXN(IBAR))*(U_WIND(K) + VEL_EDDY - UU(IBAR,J,K))
               CASE( 2); H0 = HP(I,1,K)    + 0.5_EB/(DT*RDYN(0)   )*(V_WIND(K) + VEL_EDDY - VV(I,0,   K))
               CASE(-2); H0 = HP(I,JBAR,K) - 0.5_EB/(DT*RDYN(JBAR))*(V_WIND(K) + VEL_EDDY - VV(I,JBAR,K))
               CASE( 3); H0 = HP(I,J,1)    + 0.5_EB/(DT*RDZN(0)   )*(W_WIND(K) + VEL_EDDY - WW(I,J,0   ))
               CASE(-3); H0 = HP(I,J,KBAR) - 0.5_EB/(DT*RDZN(KBAR))*(W_WIND(K) + VEL_EDDY - WW(I,J,KBAR))
            END SELECT
         ENDIF

         SELECT CASE(IOR)
            CASE( 1)
               IF (UU(0,J,K)<0._EB) THEN
                  BXS(J,K) = P_EXTERNAL + KRES(1,J,K)
               ELSE
                  BXS(J,K) = P_EXTERNAL + H0
               ENDIF
            CASE(-1)
               IF (UU(IBAR,J,K)>0._EB) THEN
                  BXF(J,K) = P_EXTERNAL + KRES(IBAR,J,K)
               ELSE
                  BXF(J,K) = P_EXTERNAL + H0
               ENDIF
            CASE( 2)
               IF (VV(I,0,K)<0._EB) THEN
                  BYS(I,K) = P_EXTERNAL + KRES(I,1,K)
               ELSE
                  BYS(I,K) = P_EXTERNAL + H0
               ENDIF
            CASE(-2)
               IF (VV(I,JBAR,K)>0._EB) THEN
                  BYF(I,K) = P_EXTERNAL + KRES(I,JBAR,K)
               ELSE
                  BYF(I,K) = P_EXTERNAL + H0
               ENDIF
            CASE( 3)
               IF (WW(I,J,0)<0._EB) THEN
                  BZS(I,J) = P_EXTERNAL + KRES(I,J,1)
               ELSE
                  BZS(I,J) = P_EXTERNAL + H0
               ENDIF
            CASE(-3)
               IF (WW(I,J,KBAR)>0._EB) THEN
                  BZF(I,J) = P_EXTERNAL + KRES(I,J,KBAR)
               ELSE
                  BZF(I,J) = P_EXTERNAL + H0
               ENDIF
         END SELECT

         IF (TRACK_OPEN_DIAG) THEN
            SELECT CASE(IOR)
               CASE( 1) ; UN_LOC =  UU(0,J,K)    ; UN_PREV =  US(0,J,K)    ; RDN_LOC = RDXN(0)
               CASE(-1) ; UN_LOC = -UU(IBAR,J,K) ; UN_PREV = -US(IBAR,J,K) ; RDN_LOC = RDXN(IBAR)
               CASE( 2) ; UN_LOC =  VV(I,0,K)    ; UN_PREV =  VS(I,0,K)    ; RDN_LOC = RDYN(0)
               CASE(-2) ; UN_LOC = -VV(I,JBAR,K) ; UN_PREV = -VS(I,JBAR,K) ; RDN_LOC = RDYN(JBAR)
               CASE( 3) ; UN_LOC =  WW(I,J,0)    ; UN_PREV =  WS(I,J,0)    ; RDN_LOC = RDZN(0)
               CASE(-3) ; UN_LOC = -WW(I,J,KBAR) ; UN_PREV = -WS(I,J,KBAR) ; RDN_LOC = RDZN(KBAR)
               CASE DEFAULT ; UN_LOC = 0._EB ; UN_PREV = 0._EB ; RDN_LOC = 0._EB
            END SELECT
            IF (.NOT.IEEE_IS_FINITE(UN_LOC)) THEN
               IW_OPEN_MAX_T  = IW
               UN_OPEN_MAX_T  = UN_LOC
               CFL_OPEN_MAX_T = UN_LOC
               OPEN_FLIP_T    = .TRUE.
            ELSEIF (IW_OPEN_MAX_T == 0) THEN
               IW_OPEN_MAX_T  = IW
               UN_OPEN_MAX_T  = UN_LOC
               CFL_OPEN_MAX_T = MIN(DT,OPEN_DIAG_SAFE_BIG)*MIN(ABS(UN_LOC),OPEN_DIAG_SAFE_BIG)* &
                                MIN(RDN_LOC,OPEN_DIAG_SAFE_BIG)
               OPEN_FLIP_T    = .FALSE.
               IF (IEEE_IS_FINITE(UN_PREV)) OPEN_FLIP_T = &
                  (UN_LOC > 0._EB .AND. UN_PREV < 0._EB) .OR. (UN_LOC < 0._EB .AND. UN_PREV > 0._EB)
            ELSEIF (IEEE_IS_FINITE(UN_OPEN_MAX_T)) THEN
               IF (ABS(UN_LOC) > ABS(UN_OPEN_MAX_T)) THEN
                  IW_OPEN_MAX_T  = IW
                  UN_OPEN_MAX_T  = UN_LOC
                  CFL_OPEN_MAX_T = MIN(DT,OPEN_DIAG_SAFE_BIG)*MIN(ABS(UN_LOC),OPEN_DIAG_SAFE_BIG)* &
                                   MIN(RDN_LOC,OPEN_DIAG_SAFE_BIG)
                  OPEN_FLIP_T    = .FALSE.
                  IF (IEEE_IS_FINITE(UN_PREV)) OPEN_FLIP_T = &
                     (UN_LOC > 0._EB .AND. UN_PREV < 0._EB) .OR. (UN_LOC < 0._EB .AND. UN_PREV > 0._EB)
               ENDIF
            ENDIF
         ENDIF

      ENDIF OPEN_IF

   ENDIF IF_DIRICHLET

ENDDO WALL_CELL_LOOP
!$OMP END DO

IF (TRACK_OPEN_DIAG .AND. IW_OPEN_MAX_T > 0) THEN
   !$OMP CRITICAL (PRES_OPEN_DIAG)
   IF (IW_OPEN_MAX == 0 .OR. .NOT.IEEE_IS_FINITE(UN_OPEN_MAX_T)) THEN
      IW_OPEN_MAX  = IW_OPEN_MAX_T
      UN_OPEN_MAX  = UN_OPEN_MAX_T
      CFL_OPEN_MAX = CFL_OPEN_MAX_T
      OPEN_FLIP    = OPEN_FLIP_T
   ELSEIF (IEEE_IS_FINITE(UN_OPEN_MAX)) THEN
      IF (ABS(UN_OPEN_MAX_T) > ABS(UN_OPEN_MAX)) THEN
         IW_OPEN_MAX  = IW_OPEN_MAX_T
         UN_OPEN_MAX  = UN_OPEN_MAX_T
         CFL_OPEN_MAX = CFL_OPEN_MAX_T
         OPEN_FLIP    = OPEN_FLIP_T
      ENDIF
   ENDIF
   !$OMP END CRITICAL (PRES_OPEN_DIAG)
ENDIF

! Compute the RHS of the Poisson equation

SELECT CASE(IPS)

   CASE(:1,4,7)
      IF (CYLINDRICAL) THEN
         !$OMP DO PRIVATE(TRM1,TRM3,TRM4)
         DO K=1,KBAR
            DO I=1,IBAR
               TRM1 = (R(I-1)*FVX(I-1,1,K)-R(I)*FVX(I,1,K))*RDX(I)*RRN(I)
               TRM3 = (FVZ(I,1,K-1)-FVZ(I,1,K))*RDZ(K)
               TRM4 = -DDDT(I,1,K)
               PRHS(I,1,K) = TRM1 + TRM3 + TRM4
            ENDDO
         ENDDO
         !$OMP END DO
      ENDIF
      IF (.NOT.CYLINDRICAL) THEN
         !$OMP DO PRIVATE(TRM1,TRM2,TRM3,TRM4)
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  TRM1 = (FVX(I-1,J,K)-FVX(I,J,K))*RDX(I)
                  TRM2 = (FVY(I,J-1,K)-FVY(I,J,K))*RDY(J)
                  TRM3 = (FVZ(I,J,K-1)-FVZ(I,J,K))*RDZ(K)
                  TRM4 = -DDDT(I,J,K)
                  PRHS(I,J,K) = TRM1 + TRM2 + TRM3 + TRM4
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO

      ENDIF

   CASE(2)  ! Switch x and y
      !$OMP DO PRIVATE(TRM1,TRM2,TRM3,TRM4)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               TRM1 = (FVX(I-1,J,K)-FVX(I,J,K))*RDX(I)
               TRM2 = (FVY(I,J-1,K)-FVY(I,J,K))*RDY(J)
               TRM3 = (FVZ(I,J,K-1)-FVZ(I,J,K))*RDZ(K)
               TRM4 = -DDDT(I,J,K)
               PRHS(J,I,K) = TRM1 + TRM2 + TRM3 + TRM4
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO

   CASE(3,6)  ! Switch x and z
      !$OMP DO PRIVATE(TRM1,TRM2,TRM3,TRM4)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               TRM1 = (FVX(I-1,J,K)-FVX(I,J,K))*RDX(I)
               TRM2 = (FVY(I,J-1,K)-FVY(I,J,K))*RDY(J)
               TRM3 = (FVZ(I,J,K-1)-FVZ(I,J,K))*RDZ(K)
               TRM4 = -DDDT(I,J,K)
               PRHS(K,J,I) = TRM1 + TRM2 + TRM3 + TRM4
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO

   CASE(5)  ! Switch y and z
      !$OMP DO PRIVATE(TRM1,TRM2,TRM3,TRM4)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               TRM1 = (FVX(I-1,J,K)-FVX(I,J,K))*RDX(I)
               TRM2 = (FVY(I,J-1,K)-FVY(I,J,K))*RDY(J)
               TRM3 = (FVZ(I,J,K-1)-FVZ(I,J,K))*RDZ(K)
               TRM4 = -DDDT(I,J,K)
               PRHS(I,K,J) = TRM1 + TRM2 + TRM3 + TRM4
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO

END SELECT

!$OMP END PARALLEL

IF (TRACK_OPEN_DIAG .AND. IW_OPEN_MAX > 0) THEN
   IF (.NOT.IEEE_IS_FINITE(UN_OPEN_MAX) .OR. .NOT.IEEE_IS_FINITE(CFL_OPEN_MAX)) THEN
      CALL DIAG_TRACK_OPEN_BACKFLOW(NM,T,DT,IW_OPEN_MAX,UN_OPEN_MAX,CFL_OPEN_MAX,OPEN_FLIP)
   ELSEIF (ABS(UN_OPEN_MAX) > 25._EB .OR. (CFL_OPEN_MAX > 0.9_EB*CFL_MAX .AND. OPEN_FLIP)) THEN
      CALL DIAG_TRACK_OPEN_BACKFLOW(NM,T,DT,IW_OPEN_MAX,UN_OPEN_MAX,CFL_OPEN_MAX,OPEN_FLIP)
   ENDIF
ENDIF

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW
END SUBROUTINE PRESSURE_SOLVER_COMPUTE_RHS


SUBROUTINE PRESSURE_SOLVER_FFT(NM)

!$ USE OMP_LIB, ONLY: OMP_GET_THREAD_NUM
USE POIS, ONLY: H3CZSS,H2CZSS,H2CYSS,H3CSSS
USE FDS_ACCEL, ONLY: FDS_ACCEL_H3CZSS ! [HOOK:platform-accel]
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE GLOBAL_CONSTANTS, ONLY: SOLID_PHASE_ONLY,FREEZE_VELOCITY,PREDICTOR,TWO_D,CYLINDRICAL,TUNNEL_PRECONDITIONER,H_BAR,I_OFFSET,&
                            T_USED
INTEGER, INTENT(IN) :: NM
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP
INTEGER :: I,J,K
REAL(EB) :: TNOW
LOGICAL :: ACCEL_SOLVED ! [HOOK:platform-accel]

IF (SOLID_PHASE_ONLY) RETURN
IF (FREEZE_VELOCITY)  RETURN

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   HP => H
ELSE
   HP => HS
ENDIF

! Call the Poisson solver

SELECT CASE(IPS)
   CASE(:1)
      IF (.NOT.TWO_D) THEN
         ! [HOOK:platform-accel]
         ACCEL_SOLVED = FDS_ACCEL_H3CZSS(NM,BXS,BXF,BYS,BYF,BZS,BZF,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,HX)
         IF (.NOT.ACCEL_SOLVED) CALL H3CZSS(BXS,BXF,BYS,BYF,BZS,BZF,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,WORK,HX)
      ELSE
         IF (.NOT.CYLINDRICAL) CALL H2CZSS(BXS,BXF,BZS,BZF,ITRN,PRHS,POIS_PTB,SAVE1,WORK,HX)
         IF (     CYLINDRICAL) CALL H2CYSS(BXS,BXF,BZS,BZF,ITRN,PRHS,POIS_PTB,SAVE1,WORK)
      ENDIF
   CASE(2)
      BZST = TRANSPOSE(BZS)
      BZFT = TRANSPOSE(BZF)
      ! [HOOK:platform-accel]
      ACCEL_SOLVED = FDS_ACCEL_H3CZSS(NM,BYS,BYF,BXS,BXF,BZST,BZFT,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,HY)
      IF (.NOT.ACCEL_SOLVED) CALL H3CZSS(BYS,BYF,BXS,BXF,BZST,BZFT,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,WORK,HY)
   CASE(3)
      IF (.NOT.TWO_D) THEN
         BXST = TRANSPOSE(BXS)
         BXFT = TRANSPOSE(BXF)
         BYST = TRANSPOSE(BYS)
         BYFT = TRANSPOSE(BYF)
         BZST = TRANSPOSE(BZS)
         BZFT = TRANSPOSE(BZF)
         ! [HOOK:platform-accel]
         ACCEL_SOLVED = FDS_ACCEL_H3CZSS(NM,BZST,BZFT,BYST,BYFT,BXST,BXFT,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,HZ)
         IF (.NOT.ACCEL_SOLVED) CALL H3CZSS(BZST,BZFT,BYST,BYFT,BXST,BXFT,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,WORK,HZ)
      ELSE
         CALL H2CZSS(BZS,BZF,BXS,BXF,ITRN,PRHS,POIS_PTB,SAVE1,WORK,HZ)
      ENDIF
   CASE(4)
      CALL H3CSSS(BXS,BXF,BYS,BYF,BZS,BZF,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,WORK,HX,HY)
   CASE(5)
      IF (.NOT.TWO_D) THEN
         BXST = TRANSPOSE(BXS)
         BXFT = TRANSPOSE(BXF)
         CALL H3CSSS(BXST,BXFT,BZS,BZF,BYS,BYF,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,WORK,HX,HZ)
      ELSE
         CALL H2CZSS(BZS,BZF,BXS,BXF,ITRN,PRHS,POIS_PTB,SAVE1,WORK,HZ)
      ENDIF
   CASE(6)
      BXST = TRANSPOSE(BXS)
      BXFT = TRANSPOSE(BXF)
      BYST = TRANSPOSE(BYS)
      BYFT = TRANSPOSE(BYF)
      BZST = TRANSPOSE(BZS)
      BZFT = TRANSPOSE(BZF)
      CALL H3CSSS(BZST,BZFT,BYST,BYFT,BXST,BXFT,ITRN,JTRN,PRHS,POIS_PTB,SAVE1,WORK,HZ,HY)
   CASE(7)
      CALL H2CZSS(BXS,BXF,BYS,BYF,ITRN,PRHS,POIS_PTB,SAVE1,WORK,HX)
END SELECT

!$OMP PARALLEL

SELECT CASE(IPS)
   CASE(:1,4,7)
      !$OMP DO
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               HP(I,J,K) = PRHS(I,J,K)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   CASE(2)
      !$OMP DO
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               HP(I,J,K) = PRHS(J,I,K)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   CASE(3,6)
      !$OMP DO
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               HP(I,J,K) = PRHS(K,J,I)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   CASE(5)
      !$OMP DO
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               HP(I,J,K) = PRHS(I,K,J)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
END SELECT

! For the special case of tunnels, add back 1-D global pressure solution to 3-D local pressure solution

IF (TUNNEL_PRECONDITIONER) THEN
   !$ IF (OMP_GET_THREAD_NUM()==0) THEN
   DO I=1,IBAR
      HP(I,1:JBAR,1:KBAR) = HP(I,1:JBAR,1:KBAR) + H_BAR(I_OFFSET(NM)+I)  ! H = H' + H_bar
   ENDDO
   BXS = BXS + BXS_BAR  ! b = b' + b_bar
   BXF = BXF + BXF_BAR  ! b = b' + b_bar
   !$ ENDIF
   !$OMP BARRIER
ENDIF

! Apply boundary conditions to H

!$OMP DO
DO K=1,KBAR
   DO J=1,JBAR
      IF (LBC==3 .OR. LBC==4)             HP(0,J,K)    = HP(1,J,K)    - DXI*BXS(J,K)
      IF (LBC==3 .OR. LBC==2 .OR. LBC==6) HP(IBP1,J,K) = HP(IBAR,J,K) + DXI*BXF(J,K)
      IF (LBC==1 .OR. LBC==2)             HP(0,J,K)    =-HP(1,J,K)    + 2._EB*BXS(J,K)
      IF (LBC==1 .OR. LBC==4 .OR. LBC==5) HP(IBP1,J,K) =-HP(IBAR,J,K) + 2._EB*BXF(J,K)
      IF (LBC==5 .OR. LBC==6)             HP(0,J,K)    = HP(1,J,K)
      IF (LBC==0) THEN
         HP(0,J,K) = HP(IBAR,J,K)
         HP(IBP1,J,K) = HP(1,J,K)
      ENDIF
   ENDDO
ENDDO
!$OMP END DO

!$OMP DO
DO K=1,KBAR
   DO I=1,IBAR
      IF (MBC==3 .OR. MBC==4) HP(I,0,K)    = HP(I,1,K)    - DETA*BYS(I,K)
      IF (MBC==3 .OR. MBC==2) HP(I,JBP1,K) = HP(I,JBAR,K) + DETA*BYF(I,K)
      IF (MBC==1 .OR. MBC==2) HP(I,0,K)    =-HP(I,1,K)    + 2._EB*BYS(I,K)
      IF (MBC==1 .OR. MBC==4) HP(I,JBP1,K) =-HP(I,JBAR,K) + 2._EB*BYF(I,K)
      IF (MBC==0) THEN
         HP(I,0,K) = HP(I,JBAR,K)
         HP(I,JBP1,K) = HP(I,1,K)
      ENDIF
   ENDDO
ENDDO
!$OMP END DO

!$OMP DO
DO J=1,JBAR
   DO I=1,IBAR
      IF (NBC==3 .OR. NBC==4)  HP(I,J,0)    = HP(I,J,1)    - DZETA*BZS(I,J)
      IF (NBC==3 .OR. NBC==2)  HP(I,J,KBP1) = HP(I,J,KBAR) + DZETA*BZF(I,J)
      IF (NBC==1 .OR. NBC==2)  HP(I,J,0)    =-HP(I,J,1)    + 2._EB*BZS(I,J)
      IF (NBC==1 .OR. NBC==4)  HP(I,J,KBP1) =-HP(I,J,KBAR) + 2._EB*BZF(I,J)
      IF (NBC==0) THEN
         HP(I,J,0) = HP(I,J,KBAR)
         HP(I,J,KBP1) = HP(I,J,1)
      ENDIF
   ENDDO
ENDDO
!$OMP END DO

!$OMP END PARALLEL

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW
END SUBROUTINE PRESSURE_SOLVER_FFT


!> \brief Solve a special 1-D Poisson equation for a tunnel to be used as a preconditioner for the 3-D Poisson solver
!> \details For details, refer to the Appendix in the FDS Technical Reference Guide entitled "A Special Preconditioning
!> Scheme for Solving the Poisson Equation in Tunnels."

SUBROUTINE TUNNEL_POISSON_SOLVER

USE MPI_F08
USE GLOBAL_CONSTANTS, ONLY: LOWER_MESH_INDEX,UPPER_MESH_INDEX,PRES_FLAG,ULMAT_FLAG,TP_RDXN,I_OFFSET,NMESHES,&
                            TP_AA,TP_BB,TP_CC,TP_DD,FISHPAK_BC_DIRICHLET_NEUMANN,FISHPAK_BC_NEUMANN_NEUMANN,&
                            FISHPAK_BC_NEUMANN_DIRICHLET,TUNNEL_NXP,MY_RANK,DISPLS_TP,COUNTS_TP,H_BAR,T_USED
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
REAL(EB) :: RR,DXO,SECTION_AREA_XS,SECTION_AREA_XF
INTEGER :: IERR,II,NM,I,J,K
REAL(EB) :: TNOW
TYPE (MESH_TYPE), POINTER :: M
LOGICAL :: SINGULAR_CASE

TNOW=CURRENT_TIME()

! For each mesh, compute the diagonal, off-diagonal, and right hand side terms of the tri-diagonal linear system of equations

MESH_LOOP_1: DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX

   M => MESHES(NM)

   IF(PRES_FLAG==ULMAT_FLAG) THEN
      DO K=1,M%KBAR
         DO J=1,M%JBAR
            DO I=1,M%IBAR
               IF(M%CELL(M%CELL_INDEX(I,J,K))%SOLID) M%PRHS(I,J,K) = 0._EB
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   TP_RDXN(I_OFFSET(NM):I_OFFSET(NM)+M%IBAR) = M%RDXN(0:M%IBAR)
   IF (NM>1)       TP_RDXN(I_OFFSET(NM))        = 2._EB/(MESHES(NM-1)%DX(MESHES(NM-1)%IBAR)+M%DX(1))
   IF (NM<NMESHES) TP_RDXN(I_OFFSET(NM)+M%IBAR) = 2._EB/(MESHES(NM+1)%DX(1)                +M%DX(M%IBAR))

   DO I=1,M%IBAR
      II = I_OFFSET(NM) + I  ! Spatial index of the entire tunnel, not just this mesh
      TP_CC(II) = 0._EB
      DO K=1,M%KBAR
         DO J=1,M%JBAR
            SELECT CASE(M%IPS)
               CASE DEFAULT ; TP_CC(II) = TP_CC(II) + M%PRHS(I,J,K)*M%DY(J)*M%DZ(K)
               CASE(2)      ; TP_CC(II) = TP_CC(II) + M%PRHS(J,I,K)*M%DY(J)*M%DZ(K)
               CASE(3,6)    ; TP_CC(II) = TP_CC(II) + M%PRHS(K,J,I)*M%DY(J)*M%DZ(K)
               CASE(5)      ; TP_CC(II) = TP_CC(II) + M%PRHS(I,K,J)*M%DY(J)*M%DZ(K)
            END SELECT
         ENDDO
      ENDDO
      TP_CC(II) = TP_CC(II)/((M%YF-M%YS)*(M%ZF-M%ZS))  ! RHS linear system of equations
      TP_DD(II) = -M%RDX(I)*(TP_RDXN(II)+TP_RDXN(II-1))  ! Diagonal of tri-diagonal matrix
      TP_AA(II) =  M%RDX(I)*TP_RDXN(II)    ! Upper band of matrix
      TP_BB(II) =  M%RDX(I)*TP_RDXN(II-1)  ! Lower band of matrix
      SELECT CASE(M%IPS)
         CASE DEFAULT ; M%PRHS(I,1:M%JBAR,1:M%KBAR) = M%PRHS(I,1:M%JBAR,1:M%KBAR) - TP_CC(II)  ! New RHS of the 3-D Poisson eq
         CASE(2)      ; M%PRHS(1:M%JBAR,I,1:M%KBAR) = M%PRHS(1:M%JBAR,I,1:M%KBAR) - TP_CC(II)  ! New RHS of the 3-D Poisson eq
         CASE(3,6)    ; M%PRHS(1:M%KBAR,1:M%JBAR,I) = M%PRHS(1:M%KBAR,1:M%JBAR,I) - TP_CC(II)  ! New RHS of the 3-D Poisson eq
         CASE(5)      ; M%PRHS(I,1:M%KBAR,1:M%JBAR) = M%PRHS(I,1:M%KBAR,1:M%JBAR) - TP_CC(II)  ! New RHS of the 3-D Poisson eq
      END SELECT
   ENDDO

   ! Subtract average BCs (BXS_BAR, BXF_BAR) from the 3-D BCs (BXS and BXF) for all meshes, including tunnel ends.

   M%BXS_BAR = 0._EB
   M%BXF_BAR = 0._EB
   IF(PRES_FLAG==ULMAT_FLAG) THEN
      SECTION_AREA_XS = TWO_EPSILON_EB
      SECTION_AREA_XF = TWO_EPSILON_EB
      DO K=1,M%KBAR
         DO J=1,M%JBAR
            IF(M%CELL(M%CELL_INDEX(0,J,K))%SOLID .OR. M%CELL(M%CELL_INDEX(1,J,K))%SOLID) CYCLE
            M%BXS_BAR = M%BXS_BAR + M%BXS(J,K)*M%DY(J)*M%DZ(K)
            SECTION_AREA_XS = SECTION_AREA_XS + M%DY(J)*M%DZ(K)
         ENDDO
      ENDDO
      DO K=1,M%KBAR
         DO J=1,M%JBAR
            IF(M%CELL(M%CELL_INDEX(M%IBAR,J,K))%SOLID .OR. M%CELL(M%CELL_INDEX(M%IBP1,J,K))%SOLID) CYCLE
            M%BXF_BAR = M%BXF_BAR + M%BXF(J,K)*M%DY(J)*M%DZ(K)
            SECTION_AREA_XF = SECTION_AREA_XF + M%DY(J)*M%DZ(K)
         ENDDO
      ENDDO
   ELSE
      DO K=1,M%KBAR
         DO J=1,M%JBAR
            M%BXS_BAR = M%BXS_BAR + M%BXS(J,K)*M%DY(J)*M%DZ(K)
            M%BXF_BAR = M%BXF_BAR + M%BXF(J,K)*M%DY(J)*M%DZ(K)
         ENDDO
      ENDDO
      SECTION_AREA_XS=((M%YF-M%YS)*(M%ZF-M%ZS))
      SECTION_AREA_XF=((M%YF-M%YS)*(M%ZF-M%ZS))
   ENDIF

   M%BXS_BAR = M%BXS_BAR/SECTION_AREA_XS  ! Left boundary condition, bar(b)_x,1
   M%BXF_BAR = M%BXF_BAR/SECTION_AREA_XF  ! Right boundary condition, bar(b)_x,2

   M%BXS = M%BXS - M%BXS_BAR  ! This new BXS (b_x,1(j,k)) will be used for the 3-D pressure solve
   M%BXF = M%BXF - M%BXF_BAR  ! This new BXF (b_x,2(j,k)) will be used for the 3-D pressure solve

   ! Apply boundary conditions at end of tunnel to the matrix components

   IF (NM==1) THEN
      IF (M%LBC==FISHPAK_BC_NEUMANN_NEUMANN .OR. M%LBC==FISHPAK_BC_NEUMANN_DIRICHLET) THEN  ! Neumann BC
         TP_CC(1) = TP_CC(1) + M%DXI*M%BXS_BAR*TP_BB(1)
         TP_DD(1) = TP_DD(1) + TP_BB(1)
      ELSE  ! Dirichlet BC
         TP_CC(1) = TP_CC(1) - 2._EB*M%BXS_BAR*TP_BB(1)
         TP_DD(1) = TP_DD(1) - TP_BB(1)
      ENDIF
   ENDIF

   IF (NM==NMESHES) THEN
      IF (M%LBC==FISHPAK_BC_NEUMANN_NEUMANN .OR. M%LBC==FISHPAK_BC_DIRICHLET_NEUMANN) THEN  ! Neumann BC
         TP_CC(TUNNEL_NXP) = TP_CC(TUNNEL_NXP) - M%DXI*M%BXF_BAR*TP_AA(TUNNEL_NXP)
         TP_DD(TUNNEL_NXP) = TP_DD(TUNNEL_NXP) + TP_AA(TUNNEL_NXP)
      ELSE  ! Dirichet BC
         TP_CC(TUNNEL_NXP) = TP_CC(TUNNEL_NXP) - 2._EB*M%BXF_BAR*TP_AA(TUNNEL_NXP)
         TP_DD(TUNNEL_NXP) = TP_DD(TUNNEL_NXP) - TP_AA(TUNNEL_NXP)
      ENDIF
   ENDIF

ENDDO MESH_LOOP_1

IF (MY_RANK>0) THEN  ! MPI processes greater than 0 send their matrix components to MPI process 0

   CALL MPI_GATHERV(TP_AA(DISPLS_TP(MY_RANK)+1),COUNTS_TP(MY_RANK),MPI_DOUBLE_PRECISION,TP_AA,COUNTS_TP,DISPLS_TP,&
                    MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)
   CALL MPI_GATHERV(TP_BB(DISPLS_TP(MY_RANK)+1),COUNTS_TP(MY_RANK),MPI_DOUBLE_PRECISION,TP_BB,COUNTS_TP,DISPLS_TP,&
                    MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)
   CALL MPI_GATHERV(TP_CC(DISPLS_TP(MY_RANK)+1),COUNTS_TP(MY_RANK),MPI_DOUBLE_PRECISION,TP_CC,COUNTS_TP,DISPLS_TP,&
                    MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)
   CALL MPI_GATHERV(TP_DD(DISPLS_TP(MY_RANK)+1),COUNTS_TP(MY_RANK),MPI_DOUBLE_PRECISION,TP_DD,COUNTS_TP,DISPLS_TP,&
                    MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)

ELSE  ! MPI process 0 receives matrix components and solves tri-diagonal linear system of equations.

   CALL MPI_GATHERV(MPI_IN_PLACE,0,MPI_DATATYPE_NULL,TP_AA,COUNTS_TP,DISPLS_TP,MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)
   CALL MPI_GATHERV(MPI_IN_PLACE,0,MPI_DATATYPE_NULL,TP_BB,COUNTS_TP,DISPLS_TP,MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)
   CALL MPI_GATHERV(MPI_IN_PLACE,0,MPI_DATATYPE_NULL,TP_CC,COUNTS_TP,DISPLS_TP,MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)
   CALL MPI_GATHERV(MPI_IN_PLACE,0,MPI_DATATYPE_NULL,TP_DD,COUNTS_TP,DISPLS_TP,MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)

   TRIDIAGONAL_SOLVER_1: DO I=2,TUNNEL_NXP
      RR    = TP_BB(I)/TP_DD(I-1)
      TP_DD(I) = TP_DD(I) - RR*TP_AA(I-1)
      TP_CC(I) = TP_CC(I) - RR*TP_CC(I-1)
   ENDDO TRIDIAGONAL_SOLVER_1
   IF (ABS(TP_DD(TUNNEL_NXP))>TWENTY_EPSILON_EB) THEN
      TP_CC(TUNNEL_NXP) = TP_CC(TUNNEL_NXP)/TP_DD(TUNNEL_NXP)
      SINGULAR_CASE = .FALSE.
   ELSE  ! Singular matrix when both sides of tunnel have Neumann BC
      TP_CC(TUNNEL_NXP) = 1._EB
      SINGULAR_CASE = .TRUE.
   ENDIF
   TRIDIAGONAL_SOLVER_2: DO I=TUNNEL_NXP-1,1,-1
      TP_CC(I) = (TP_CC(I) - TP_AA(I)*TP_CC(I+1))/TP_DD(I)
   ENDDO TRIDIAGONAL_SOLVER_2

   ! In the SINGULAR_CASE, the solution is unique up to a constant. Set the constant so that the average value is zero.

   IF (SINGULAR_CASE) TP_CC(1:TUNNEL_NXP) = TP_CC(1:TUNNEL_NXP) - SUM(TP_CC(1:TUNNEL_NXP))/REAL(TUNNEL_NXP,EB)

ENDIF

! The solution to the tri-diagonal linear system is TP_CC. Broadcast this to all the MPI processes.

CALL MPI_BCAST(TP_CC(1),TUNNEL_NXP,MPI_DOUBLE_PRECISION,0,MPI_COMM_WORLD,IERR)

! Contruct the 1-D solution H_BAR and add boundary conditions at the ends of the tunnel.

H_BAR(1:TUNNEL_NXP) = TP_CC(1:TUNNEL_NXP)

! Apply boundary conditions at the ends of the tunnel.

MESH_LOOP_2: DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX

   M => MESHES(NM)

   IF (NM/=1) THEN
      DXO = MESHES(NM-1)%DX(MESHES(NM-1)%IBAR)  ! Width of rightmost cell in the mesh to the left of current mesh
      M%BXS_BAR = (H_BAR(I_OFFSET(NM))*M%DX(1) + H_BAR(I_OFFSET(NM)+1)*DXO)/(M%DX(1)+DXO)
   ENDIF
   IF (NM/=NMESHES) THEN
      DXO = MESHES(NM+1)%DX(1)  ! Width of leftmost cell in the mesh to the right of current mesh
      M%BXF_BAR = (H_BAR(I_OFFSET(NM)+M%IBP1)*M%DX(M%IBAR) + H_BAR(I_OFFSET(NM)+M%IBAR)*DXO)/(M%DX(M%IBAR)+DXO)
   ENDIF

ENDDO MESH_LOOP_2

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW
END SUBROUTINE TUNNEL_POISSON_SOLVER


SUBROUTINE PRESSURE_SOLVER_CHECK_RESIDUALS(NM)

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE GLOBAL_CONSTANTS, ONLY: SOLID_PHASE_ONLY,FREEZE_VELOCITY,PREDICTOR,CHECK_POISSON,ITERATE_BAROCLINIC_TERM,PRESSURE_ERROR_MAX,&
                            PRESSURE_ERROR_MAX_LOC,STORE_PRESSURE_POISSON_RESIDUAL,T_USED
!$ USE OMP_LIB, ONLY: OMP_GET_THREAD_NUM, OMP_GET_NUM_THREADS
INTEGER, INTENT(IN) :: NM
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP,RHOP,P,RESIDUAL
INTEGER :: I,J,K,K_LO,K_HI,TID,NTHREADS,K_BASE,K_REM,MAX_I_T,MAX_J_T,MAX_K_T,BEST_I,BEST_J,BEST_K
REAL(EB) :: LHSS,RHSS,TNOW,RES_VAL,MAX_ERR_T,BEST_ERR
REAL(EB) :: RDY_J,RDZ_K,RDYN_J,RDZN_K,RRX_I,PX_M,PX_P,PY_P,PZ_P,KX_M,KX_P,KY_P,KZ_P
REAL(EB), ALLOCATABLE :: PY_M(:),KY_M(:),PZ_M(:,:),KZ_M(:,:)

IF (SOLID_PHASE_ONLY) RETURN
IF (FREEZE_VELOCITY)  RETURN

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   HP => H
   RHOP => RHO
ELSE
   HP => HS
   RHOP => RHOS
ENDIF

! Optional check of the accuracy of the separable pressure solution, del^2 H = -del dot F - dD/dt

IF (CHECK_POISSON) THEN
   RESIDUAL => WORK8(1:IBAR,1:JBAR,1:KBAR)
   !$OMP PARALLEL DO PRIVATE(I,J,K,RHSS,LHSS) SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            RHSS = ( R(I-1)*FVX(I-1,J,K) - R(I)*FVX(I,J,K) )*RDX(I)*RRN(I) &
                 + (        FVY(I,J-1,K) -      FVY(I,J,K) )*RDY(J)        &
                 + (        FVZ(I,J,K-1) -      FVZ(I,J,K) )*RDZ(K)        &
                 - DDDT(I,J,K)
            LHSS = ((HP(I+1,J,K)-HP(I,J,K))*RDXN(I)*R(I) - (HP(I,J,K)-HP(I-1,J,K))*RDXN(I-1)*R(I-1) )*RDX(I)*RRN(I) &
                 + ((HP(I,J+1,K)-HP(I,J,K))*RDYN(J)      - (HP(I,J,K)-HP(I,J-1,K))*RDYN(J-1)        )*RDY(J)        &
                 + ((HP(I,J,K+1)-HP(I,J,K))*RDZN(K)      - (HP(I,J,K)-HP(I,J,K-1))*RDZN(K-1)        )*RDZ(K)
            RESIDUAL(I,J,K) = ABS(RHSS-LHSS)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
   POIS_ERR = MAXVAL(RESIDUAL)
ENDIF

! Mandatory check of how well the computed pressure satisfies the inseparable Poisson equation:
! LHSS = del dot ((1/rho) del p + del K) = -del dot F - dD/dt = RHSS

IF (ITERATE_BAROCLINIC_TERM) THEN

   P => WORK7
   BEST_ERR = -1._EB
   BEST_I = 1 ; BEST_J = 1 ; BEST_K = 1

   !$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,I,J,K,RHSS,LHSS,RES_VAL, &
   !$OMP& MAX_ERR_T,MAX_I_T,MAX_J_T,MAX_K_T,RDY_J,RDZ_K,RDYN_J,RDZN_K,RRX_I, &
   !$OMP& PX_M,PX_P,PY_P,PZ_P,KX_M,KX_P,KY_P,KZ_P,PY_M,KY_M,PZ_M,KZ_M) &
   !$OMP& IF(IBAR*JBAR*KBAR>=16384)

   !$OMP DO SCHEDULE(STATIC)
   DO K=0,KBP1
      DO J=0,JBP1
         DO I=0,IBP1
            P(I,J,K) = RHOP(I,J,K)*(HP(I,J,K)-KRES(I,J,K))
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO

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

   MAX_ERR_T = -1._EB
   MAX_I_T = 1 ; MAX_J_T = 1 ; MAX_K_T = 1

   IF (K_LO <= K_HI) THEN
      ALLOCATE(PY_M(1:IBAR),KY_M(1:IBAR),PZ_M(1:IBAR,1:JBAR),KZ_M(1:IBAR,1:JBAR))
      ! Prime bottom Z-face plane K = K_LO - 1 (reuses each interior face flux twice -> halves FP64 divisions!)
      RDZN_K = RDZN(K_LO - 1)
      DO J=1,JBAR
         DO I=1,IBAR
            PZ_M(I,J) = (P(I,J,K_LO)-P(I,J,K_LO-1))*RDZN_K*2._EB/(RHOP(I,J,K_LO)+RHOP(I,J,K_LO-1))
            KZ_M(I,J) = (KRES(I,J,K_LO)-KRES(I,J,K_LO-1))*RDZN_K
         ENDDO
      ENDDO

      DO K=K_LO,K_HI
         RDZ_K  = RDZ(K)
         RDZN_K = RDZN(K)
         ! Prime Y-face row J = 0
         RDYN_J = RDYN(0)
         DO I=1,IBAR
            PY_M(I) = (P(I,1,K)-P(I,0,K))*RDYN_J*2._EB/(RHOP(I,1,K)+RHOP(I,0,K))
            KY_M(I) = (KRES(I,1,K)-KRES(I,0,K))*RDYN_J
         ENDDO

         DO J=1,JBAR
            RDY_J  = RDY(J)
            RDYN_J = RDYN(J)
            PX_M = (P(1,J,K)-P(0,J,K))*RDXN(0)*R(0)*2._EB/(RHOP(1,J,K)+RHOP(0,J,K))
            KX_M = (KRES(1,J,K)-KRES(0,J,K))*RDXN(0)*R(0)
            DO I=1,IBAR
               RRX_I = RDX(I)*RRN(I)
               PX_P  = (P(I+1,J,K)-P(I,J,K))*RDXN(I)*R(I)*2._EB/(RHOP(I+1,J,K)+RHOP(I,J,K))
               PY_P  = (P(I,J+1,K)-P(I,J,K))*RDYN_J*2._EB/(RHOP(I,J+1,K)+RHOP(I,J,K))
               PZ_P  = (P(I,J,K+1)-P(I,J,K))*RDZN_K*2._EB/(RHOP(I,J,K+1)+RHOP(I,J,K))
               KX_P  = (KRES(I+1,J,K)-KRES(I,J,K))*RDXN(I)*R(I)
               KY_P  = (KRES(I,J+1,K)-KRES(I,J,K))*RDYN_J
               KZ_P  = (KRES(I,J,K+1)-KRES(I,J,K))*RDZN_K
               RHSS = ( R(I-1)*(FVX(I-1,J,K)-FVX_B(I-1,J,K)) - R(I)*(FVX(I,J,K)-FVX_B(I,J,K)) )*RRX_I &
                    + (        (FVY(I,J-1,K)-FVY_B(I,J-1,K)) -      (FVY(I,J,K)-FVY_B(I,J,K)) )*RDY_J &
                    + (        (FVZ(I,J,K-1)-FVZ_B(I,J,K-1)) -      (FVZ(I,J,K)-FVZ_B(I,J,K)) )*RDZ_K &
                    - DDDT(I,J,K)
               LHSS = (PX_P - PX_M)*RRX_I + (PY_P - PY_M(I))*RDY_J + (PZ_P - PZ_M(I,J))*RDZ_K &
                    + (KX_P - KX_M)*RRX_I + (KY_P - KY_M(I))*RDY_J + (KZ_P - KZ_M(I,J))*RDZ_K
               RES_VAL = ABS(RHSS-LHSS)
               IF (STORE_PRESSURE_POISSON_RESIDUAL) PP_RESIDUAL(I,J,K) = RES_VAL
               IF (RES_VAL > MAX_ERR_T) THEN
                  MAX_ERR_T = RES_VAL
                  MAX_I_T = I ; MAX_J_T = J ; MAX_K_T = K
               ENDIF
               PX_M      = PX_P
               PY_M(I)   = PY_P
               PZ_M(I,J) = PZ_P
               KX_M      = KX_P
               KY_M(I)   = KY_P
               KZ_M(I,J) = KZ_P
            ENDDO
         ENDDO
      ENDDO
      DEALLOCATE(PY_M,KY_M,PZ_M,KZ_M)
   ENDIF

   !$OMP CRITICAL (PRES_RES_MAX)
   IF (MAX_ERR_T > BEST_ERR .OR. &
       (ABS(MAX_ERR_T - BEST_ERR) <= 0._EB .AND. &
        (MAX_K_T < BEST_K .OR. (MAX_K_T == BEST_K .AND. (MAX_J_T < BEST_J .OR. (MAX_J_T == BEST_J .AND. MAX_I_T < BEST_I)))))) THEN
      BEST_ERR = MAX_ERR_T
      BEST_I = MAX_I_T ; BEST_J = MAX_J_T ; BEST_K = MAX_K_T
   ENDIF
   !$OMP END CRITICAL (PRES_RES_MAX)

   !$OMP END PARALLEL

   PRESSURE_ERROR_MAX(NM) = MAX(0._EB, BEST_ERR)
   PRESSURE_ERROR_MAX_LOC(1,NM) = BEST_I
   PRESSURE_ERROR_MAX_LOC(2,NM) = BEST_J
   PRESSURE_ERROR_MAX_LOC(3,NM) = BEST_K

ENDIF

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW
END SUBROUTINE PRESSURE_SOLVER_CHECK_RESIDUALS


SUBROUTINE COMPUTE_VELOCITY_ERROR(DT,NM)

! Check the maximum velocity error at a solid boundary

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE GLOBAL_CONSTANTS, ONLY: PREDICTOR,VELOCITY_ERROR_MAX,SOLID_BOUNDARY,INTERPOLATED_BOUNDARY,VELOCITY_ERROR_MAX_LOC,T_USED,&
                            PRES_FLAG,FREEZE_VELOCITY,SOLID_PHASE_ONLY,GLMAT_FLAG,UGLMAT_FLAG,ULMAT_FLAG,CC_IBM
USE COMPLEX_GEOMETRY, ONLY: CC_CGSC,CC_GASPHASE
USE FDS_ACCEL, ONLY: FDS_ACCEL_MESH_USES_ULMAT_FFT

REAL(EB), INTENT(IN) :: DT
INTEGER, INTENT(IN) :: NM
INTEGER :: IW,IOR,II,JJ,KK,IIO,JJO,KKO,N_INT_CELLS,IIO1,IIO2,JJO1,JJO2,KKO1,KKO2,BT
REAL(EB) :: TNOW,UN_NEW,UN_NEW_OTHER,VELOCITY_ERROR,DUDT,DVDT,DWDT,ITERATIVE_FACTOR,DHFCT,DHFCT_SOLID,VEL_ERR_MAX, &
            ABS_ERR,FAC_DT
INTEGER :: ERR_LOC_I,ERR_LOC_J,ERR_LOC_K
LOGICAL :: USE_GLMAT_DHFCT,IS_SOLID
TYPE(OMESH_TYPE), POINTER :: OM
TYPE(MESH_TYPE), POINTER :: M2
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC

IF (SOLID_PHASE_ONLY) RETURN
IF (FREEZE_VELOCITY)  RETURN

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   ITERATIVE_FACTOR = 0.25_EB
ELSE
   ITERATIVE_FACTOR = 0.50_EB
ENDIF
FAC_DT = ITERATIVE_FACTOR / DT

VEL_ERR_MAX = 0._EB
ERR_LOC_I   = VELOCITY_ERROR_MAX_LOC(1,NM)
ERR_LOC_J   = VELOCITY_ERROR_MAX_LOC(2,NM)
ERR_LOC_K   = VELOCITY_ERROR_MAX_LOC(3,NM)
WALL_WORK1  = 0._EB

DHFCT_SOLID = 1._EB
USE_GLMAT_DHFCT = .FALSE.
SELECT CASE(PRES_FLAG)
   CASE(UGLMAT_FLAG); DHFCT_SOLID = 0._EB
   CASE(ULMAT_FLAG);  IF (.NOT.FDS_ACCEL_MESH_USES_ULMAT_FFT(NM)) DHFCT_SOLID = 0._EB
   CASE(GLMAT_FLAG);  USE_GLMAT_DHFCT = .TRUE.
END SELECT

! Loop over wall cells and check velocity error.

CHECK_WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS

   WC => WALL(IW)
   BT =  WC%BOUNDARY_TYPE

   IF (BT == SOLID_BOUNDARY) THEN
      IS_SOLID = .TRUE.
   ELSEIF (BT == INTERPOLATED_BOUNDARY) THEN
      EWC => EXTERNAL_WALL(IW)
      IF (EWC%AREA_RATIO < 0.9_EB) CYCLE CHECK_WALL_LOOP
      OM => OMESH(EWC%NOM)
      M2 => MESHES(EWC%NOM)
      IS_SOLID = .FALSE.
   ELSE
      CYCLE CHECK_WALL_LOOP
   ENDIF

   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   BC => BOUNDARY_COORD(WC%BC_INDEX)

   II  = BC%II
   JJ  = BC%JJ
   KK  = BC%KK
   IOR = BC%IOR

   IF (CC_IBM) THEN
      IF (CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_CGSC)/=CC_GASPHASE .OR. CCVAR(II,JJ,KK,CC_CGSC)/=CC_GASPHASE) CYCLE CHECK_WALL_LOOP
   ENDIF

   IF (IS_SOLID) THEN
      IF (USE_GLMAT_DHFCT .AND. IW<=N_EXTERNAL_WALL_CELLS) THEN
         DHFCT = 0._EB
      ELSE
         DHFCT = DHFCT_SOLID
      ENDIF
   ELSE
      DHFCT = 1._EB
   ENDIF

   ! Update normal component of velocity at the mesh boundary

   IF (PREDICTOR) THEN
      SELECT CASE(IOR)
         CASE( 1)
            UN_NEW = U(II,JJ,KK)   - DT*(FVX(II,JJ,KK)   + RDXN(II)  *(H(II+1,JJ,KK)-H(II,JJ,KK))*DHFCT)
         CASE(-1)
            UN_NEW = U(II-1,JJ,KK) - DT*(FVX(II-1,JJ,KK) + RDXN(II-1)*(H(II,JJ,KK)-H(II-1,JJ,KK))*DHFCT)
         CASE( 2)
            UN_NEW = V(II,JJ,KK)   - DT*(FVY(II,JJ,KK)   + RDYN(JJ)  *(H(II,JJ+1,KK)-H(II,JJ,KK))*DHFCT)
         CASE(-2)
            UN_NEW = V(II,JJ-1,KK) - DT*(FVY(II,JJ-1,KK) + RDYN(JJ-1)*(H(II,JJ,KK)-H(II,JJ-1,KK))*DHFCT)
         CASE( 3)
            UN_NEW = W(II,JJ,KK)   - DT*(FVZ(II,JJ,KK)   + RDZN(KK)  *(H(II,JJ,KK+1)-H(II,JJ,KK))*DHFCT)
         CASE(-3)
            UN_NEW = W(II,JJ,KK-1) - DT*(FVZ(II,JJ,KK-1) + RDZN(KK-1)*(H(II,JJ,KK)-H(II,JJ,KK-1))*DHFCT)
      END SELECT
   ELSE
      SELECT CASE(IOR)
         CASE( 1)
            UN_NEW =0.5_EB*(U(II,JJ,KK)+US(II,JJ,KK)    -DT*(FVX(II,JJ,KK)  +RDXN(II)  *(HS(II+1,JJ,KK)-HS(II,JJ,KK))*DHFCT))
         CASE(-1)
            UN_NEW =0.5_EB*(U(II-1,JJ,KK)+US(II-1,JJ,KK)-DT*(FVX(II-1,JJ,KK)+RDXN(II-1)*(HS(II,JJ,KK)-HS(II-1,JJ,KK))*DHFCT))
         CASE( 2)
            UN_NEW =0.5_EB*(V(II,JJ,KK)+VS(II,JJ,KK)    -DT*(FVY(II,JJ,KK)  +RDYN(JJ)  *(HS(II,JJ+1,KK)-HS(II,JJ,KK))*DHFCT))
         CASE(-2)
            UN_NEW =0.5_EB*(V(II,JJ-1,KK)+VS(II,JJ-1,KK)-DT*(FVY(II,JJ-1,KK)+RDYN(JJ-1)*(HS(II,JJ,KK)-HS(II,JJ-1,KK))*DHFCT))
         CASE( 3)
            UN_NEW =0.5_EB*(W(II,JJ,KK)+WS(II,JJ,KK)    -DT*(FVZ(II,JJ,KK)  +RDZN(KK)  *(HS(II,JJ,KK+1)-HS(II,JJ,KK))*DHFCT))
         CASE(-3)
            UN_NEW =0.5_EB*(W(II,JJ,KK-1)+WS(II,JJ,KK-1)-DT*(FVZ(II,JJ,KK-1)+RDZN(KK-1)*(HS(II,JJ,KK)-HS(II,JJ,KK-1))*DHFCT))
      END SELECT
   ENDIF

   ! Compare updated normal component of velocity with target (solid BC or neighboring mesh)

   IF (IS_SOLID) THEN
      IF (PREDICTOR) THEN
         UN_NEW_OTHER = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL_S
      ELSE
         UN_NEW_OTHER = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL
      ENDIF
   ELSE

      UN_NEW_OTHER = 0._EB
      IIO1 = EWC%IIO_MIN
      JJO1 = EWC%JJO_MIN
      KKO1 = EWC%KKO_MIN
      IIO2 = EWC%IIO_MAX
      JJO2 = EWC%JJO_MAX
      KKO2 = EWC%KKO_MAX

      IF (IIO1 == IIO2 .AND. JJO1 == JJO2 .AND. KKO1 == KKO2) THEN
         IF (PREDICTOR) THEN
            SELECT CASE(IOR)
               CASE( 1)
                  DUDT = -OM%FVX(IIO1,JJO1,KKO1)   - M2%RDXN(IIO1)  *(OM%H(IIO1+1,JJO1,KKO1)-OM%H(IIO1,JJO1,KKO1))
                  UN_NEW_OTHER = OM%U(IIO1,JJO1,KKO1)   + DT*DUDT
               CASE(-1)
                  DUDT = -OM%FVX(IIO1-1,JJO1,KKO1) - M2%RDXN(IIO1-1)*(OM%H(IIO1,JJO1,KKO1)-OM%H(IIO1-1,JJO1,KKO1))
                  UN_NEW_OTHER = OM%U(IIO1-1,JJO1,KKO1) + DT*DUDT
               CASE( 2)
                  DVDT = -OM%FVY(IIO1,JJO1,KKO1)   - M2%RDYN(JJO1)  *(OM%H(IIO1,JJO1+1,KKO1)-OM%H(IIO1,JJO1,KKO1))
                  UN_NEW_OTHER = OM%V(IIO1,JJO1,KKO1)   + DT*DVDT
               CASE(-2)
                  DVDT = -OM%FVY(IIO1,JJO1-1,KKO1) - M2%RDYN(JJO1-1)*(OM%H(IIO1,JJO1,KKO1)-OM%H(IIO1,JJO1-1,KKO1))
                  UN_NEW_OTHER = OM%V(IIO1,JJO1-1,KKO1) + DT*DVDT
               CASE( 3)
                  DWDT = -OM%FVZ(IIO1,JJO1,KKO1)   - M2%RDZN(KKO1)  *(OM%H(IIO1,JJO1,KKO1+1)-OM%H(IIO1,JJO1,KKO1))
                  UN_NEW_OTHER = OM%W(IIO1,JJO1,KKO1)   + DT*DWDT
               CASE(-3)
                  DWDT = -OM%FVZ(IIO1,JJO1,KKO1-1) - M2%RDZN(KKO1-1)*(OM%H(IIO1,JJO1,KKO1)-OM%H(IIO1,JJO1,KKO1-1))
                  UN_NEW_OTHER = OM%W(IIO1,JJO1,KKO1-1) + DT*DWDT
            END SELECT
         ELSE
            SELECT CASE(IOR)
               CASE( 1)
                  DUDT = -OM%FVX(IIO1,JJO1,KKO1)   - M2%RDXN(IIO1)  *(OM%HS(IIO1+1,JJO1,KKO1)-OM%HS(IIO1,JJO1,KKO1))
                  UN_NEW_OTHER = 0.5_EB*(OM%U(IIO1,JJO1,KKO1)+OM%US(IIO1,JJO1,KKO1)     + DT*DUDT)
               CASE(-1)
                  DUDT = -OM%FVX(IIO1-1,JJO1,KKO1) - M2%RDXN(IIO1-1)*(OM%HS(IIO1,JJO1,KKO1)-OM%HS(IIO1-1,JJO1,KKO1))
                  UN_NEW_OTHER = 0.5_EB*(OM%U(IIO1-1,JJO1,KKO1)+OM%US(IIO1-1,JJO1,KKO1) + DT*DUDT)
               CASE( 2)
                  DVDT = -OM%FVY(IIO1,JJO1,KKO1)   - M2%RDYN(JJO1)  *(OM%HS(IIO1,JJO1+1,KKO1)-OM%HS(IIO1,JJO1,KKO1))
                  UN_NEW_OTHER = 0.5_EB*(OM%V(IIO1,JJO1,KKO1)+OM%VS(IIO1,JJO1,KKO1)     + DT*DVDT)
               CASE(-2)
                  DVDT = -OM%FVY(IIO1,JJO1-1,KKO1) - M2%RDYN(JJO1-1)*(OM%HS(IIO1,JJO1,KKO1)-OM%HS(IIO1,JJO1-1,KKO1))
                  UN_NEW_OTHER = 0.5_EB*(OM%V(IIO1,JJO1-1,KKO1)+OM%VS(IIO1,JJO1-1,KKO1) + DT*DVDT)
               CASE( 3)
                  DWDT = -OM%FVZ(IIO1,JJO1,KKO1)   - M2%RDZN(KKO1)  *(OM%HS(IIO1,JJO1,KKO1+1)-OM%HS(IIO1,JJO1,KKO1))
                  UN_NEW_OTHER = 0.5_EB*(OM%W(IIO1,JJO1,KKO1)+OM%WS(IIO1,JJO1,KKO1)     + DT*DWDT)
               CASE(-3)
                  DWDT = -OM%FVZ(IIO1,JJO1,KKO1-1) - M2%RDZN(KKO1-1)*(OM%HS(IIO1,JJO1,KKO1)-OM%HS(IIO1,JJO1,KKO1-1))
                  UN_NEW_OTHER = 0.5_EB*(OM%W(IIO1,JJO1,KKO1-1)+OM%WS(IIO1,JJO1,KKO1-1) + DT*DWDT)
            END SELECT
         ENDIF
      ELSE
      PREDICTOR_IF: IF (PREDICTOR) THEN
         IOR_SELECT_1: SELECT CASE(IOR)
            CASE( 1)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DUDT = -OM%FVX(IIO,JJO,KKO)   - M2%RDXN(IIO)  *(OM%H(IIO+1,JJO,KKO)-OM%H(IIO,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + OM%U(IIO,JJO,KKO)   + DT*DUDT
                     ENDDO
                  ENDDO
               ENDDO
            CASE(-1)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DUDT = -OM%FVX(IIO-1,JJO,KKO) - M2%RDXN(IIO-1)*(OM%H(IIO,JJO,KKO)-OM%H(IIO-1,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + OM%U(IIO-1,JJO,KKO) + DT*DUDT
                     ENDDO
                  ENDDO
               ENDDO
            CASE( 2)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DVDT = -OM%FVY(IIO,JJO,KKO)   - M2%RDYN(JJO)  *(OM%H(IIO,JJO+1,KKO)-OM%H(IIO,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + OM%V(IIO,JJO,KKO)   + DT*DVDT
                     ENDDO
                  ENDDO
               ENDDO
            CASE(-2)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DVDT = -OM%FVY(IIO,JJO-1,KKO) - M2%RDYN(JJO-1)*(OM%H(IIO,JJO,KKO)-OM%H(IIO,JJO-1,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + OM%V(IIO,JJO-1,KKO) + DT*DVDT
                     ENDDO
                  ENDDO
               ENDDO
            CASE( 3)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DWDT = -OM%FVZ(IIO,JJO,KKO)   - M2%RDZN(KKO)  *(OM%H(IIO,JJO,KKO+1)-OM%H(IIO,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + OM%W(IIO,JJO,KKO)   + DT*DWDT
                     ENDDO
                  ENDDO
               ENDDO
            CASE(-3)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DWDT = -OM%FVZ(IIO,JJO,KKO-1) - M2%RDZN(KKO-1)*(OM%H(IIO,JJO,KKO)-OM%H(IIO,JJO,KKO-1))
                        UN_NEW_OTHER = UN_NEW_OTHER + OM%W(IIO,JJO,KKO-1) + DT*DWDT
                     ENDDO
                  ENDDO
               ENDDO
         END SELECT IOR_SELECT_1
      ELSE PREDICTOR_IF
         IOR_SELECT_2: SELECT CASE(IOR)
            CASE( 1)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DUDT = -OM%FVX(IIO,JJO,KKO)   - M2%RDXN(IIO)  *(OM%HS(IIO+1,JJO,KKO)-OM%HS(IIO,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + 0.5_EB*(OM%U(IIO,JJO,KKO)+OM%US(IIO,JJO,KKO)     + DT*DUDT)
                     ENDDO
                  ENDDO
               ENDDO
            CASE(-1)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DUDT = -OM%FVX(IIO-1,JJO,KKO) - M2%RDXN(IIO-1)*(OM%HS(IIO,JJO,KKO)-OM%HS(IIO-1,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + 0.5_EB*(OM%U(IIO-1,JJO,KKO)+OM%US(IIO-1,JJO,KKO) + DT*DUDT)
                     ENDDO
                  ENDDO
               ENDDO
            CASE( 2)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DVDT = -OM%FVY(IIO,JJO,KKO)   - M2%RDYN(JJO)  *(OM%HS(IIO,JJO+1,KKO)-OM%HS(IIO,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + 0.5_EB*(OM%V(IIO,JJO,KKO)+OM%VS(IIO,JJO,KKO)     + DT*DVDT)
                     ENDDO
                  ENDDO
               ENDDO
            CASE(-2)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DVDT = -OM%FVY(IIO,JJO-1,KKO) - M2%RDYN(JJO-1)*(OM%HS(IIO,JJO,KKO)-OM%HS(IIO,JJO-1,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + 0.5_EB*(OM%V(IIO,JJO-1,KKO)+OM%VS(IIO,JJO-1,KKO) + DT*DVDT)
                     ENDDO
                  ENDDO
               ENDDO
            CASE( 3)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DWDT = -OM%FVZ(IIO,JJO,KKO)   - M2%RDZN(KKO)  *(OM%HS(IIO,JJO,KKO+1)-OM%HS(IIO,JJO,KKO))
                        UN_NEW_OTHER = UN_NEW_OTHER + 0.5_EB*(OM%W(IIO,JJO,KKO)+OM%WS(IIO,JJO,KKO)     + DT*DWDT)
                     ENDDO
                  ENDDO
               ENDDO
            CASE(-3)
               DO KKO=KKO1,KKO2
                  DO JJO=JJO1,JJO2
                     DO IIO=IIO1,IIO2
                        DWDT = -OM%FVZ(IIO,JJO,KKO-1) - M2%RDZN(KKO-1)*(OM%HS(IIO,JJO,KKO)-OM%HS(IIO,JJO,KKO-1))
                        UN_NEW_OTHER = UN_NEW_OTHER + 0.5_EB*(OM%W(IIO,JJO,KKO-1)+OM%WS(IIO,JJO,KKO-1) + DT*DWDT)
                     ENDDO
                  ENDDO
               ENDDO
         END SELECT IOR_SELECT_2
      ENDIF PREDICTOR_IF

      N_INT_CELLS  = (IIO2-IIO1+1) * (JJO2-JJO1+1) * (KKO2-KKO1+1)
      UN_NEW_OTHER = UN_NEW_OTHER/REAL(N_INT_CELLS,EB)
      ENDIF

   ENDIF

   ! Compute velocity difference

   VELOCITY_ERROR = UN_NEW - UN_NEW_OTHER
   B1%VEL_ERR_NEW = VELOCITY_ERROR
   WALL_WORK1(IW) = -SIGN(1._EB,REAL(IOR,EB))*FAC_DT*VELOCITY_ERROR/B1%RDN

   ! Save maximum velocity error

   ABS_ERR = ABS(VELOCITY_ERROR)
   IF (ABS_ERR > VEL_ERR_MAX) THEN
      ERR_LOC_I = II
      ERR_LOC_J = JJ
      ERR_LOC_K = KK
      SELECT CASE(IOR)
         CASE(-1) ; ERR_LOC_I = II-1
         CASE(-2) ; ERR_LOC_J = JJ-1
         CASE(-3) ; ERR_LOC_K = KK-1
      END SELECT
      VEL_ERR_MAX = ABS_ERR
   ENDIF

ENDDO CHECK_WALL_LOOP

VELOCITY_ERROR_MAX(NM)       = VEL_ERR_MAX
VELOCITY_ERROR_MAX_LOC(1,NM) = ERR_LOC_I
VELOCITY_ERROR_MAX_LOC(2,NM) = ERR_LOC_J
VELOCITY_ERROR_MAX_LOC(3,NM) = ERR_LOC_K

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW

END SUBROUTINE COMPUTE_VELOCITY_ERROR


!> \brief Opt-in Aitken Delta^2 dynamic relaxation for multi-mesh pressure interface iterations (C-07)
!> \details Enabled via environment variable FDS_AITKEN_PRESSURE=1 (default OFF for bit-compatibility).
!> Scales the interface Dirichlet correction WALL_WORK1 by a globally consistent clamped factor
!> omega_k in [0.5, 1.75] minimizing ||r_{k-1} + (omega_k/omega_{k-1})*(r_k - r_{k-1})||_2^2.
!> Preserves the exact same fixed point (VELOCITY_ERROR == 0) and discrete per-mesh divergence.

SUBROUTINE APPLY_AITKEN_PRESSURE_RELAX(ITER,VERR_MAX)

USE MPI_F08
USE GLOBAL_CONSTANTS, ONLY: LOWER_MESH_INDEX,UPPER_MESH_INDEX,N_MPI_PROCESSES,SOLID_PHASE_ONLY,FREEZE_VELOCITY, &
                            PRES_FLAG,GLMAT_FLAG,UGLMAT_FLAG,PFFT_FLAG
INTEGER, INTENT(IN) :: ITER
REAL(EB), INTENT(IN) :: VERR_MAX
INTEGER :: NM,N_EXT,IW,IERR,ENV_LEN,ENV_STAT
REAL(EB) :: DOT_LOC(2),DR,RP,RC
CHARACTER(LEN=16) :: ENV_VAL
TYPE(MESH_TYPE), POINTER :: M

IF (SOLID_PHASE_ONLY .OR. FREEZE_VELOCITY) RETURN
IF (PRES_FLAG==GLMAT_FLAG .OR. PRES_FLAG==UGLMAT_FLAG .OR. PRES_FLAG==PFFT_FLAG) RETURN

IF (.NOT.ANDERSON_ENV_CHECKED) CALL CHECK_ANDERSON_ENV()
IF (ANDERSON_ENABLED) RETURN

IF (.NOT.AITKEN_ENV_CHECKED) THEN
   AITKEN_ENV_CHECKED = .TRUE.
   CALL GET_ENVIRONMENT_VARIABLE('FDS_AITKEN_PRESSURE',ENV_VAL,LENGTH=ENV_LEN,STATUS=ENV_STAT)
   IF (ENV_STAT==0 .AND. ENV_LEN>0) THEN
      IF (TRIM(ADJUSTL(ENV_VAL))=='1' .OR. TRIM(ADJUSTL(ENV_VAL))=='true' .OR. TRIM(ADJUSTL(ENV_VAL))=='TRUE') THEN
         AITKEN_ENABLED = .TRUE.
      ENDIF
   ENDIF
ENDIF

IF (.NOT.AITKEN_ENABLED) RETURN

IF (.NOT.ALLOCATED(AITKEN_BUF)) ALLOCATE(AITKEN_BUF(LOWER_MESH_INDEX:UPPER_MESH_INDEX))

IF (ITER <= 2) THEN
   AITKEN_OMEGA = 1._EB
   AITKEN_VERR_PREV = VERR_MAX
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      M => MESHES(NM)
      N_EXT = M%N_EXTERNAL_WALL_CELLS
      IF (.NOT.ALLOCATED(AITKEN_BUF(NM)%R_PREV)) THEN
         ALLOCATE(AITKEN_BUF(NM)%R_PREV(1:N_EXT))
      ELSEIF (SIZE(AITKEN_BUF(NM)%R_PREV) /= N_EXT) THEN
         DEALLOCATE(AITKEN_BUF(NM)%R_PREV)
         ALLOCATE(AITKEN_BUF(NM)%R_PREV(1:N_EXT))
      ENDIF
      AITKEN_BUF(NM)%R_PREV(1:N_EXT) = M%WALL_WORK1(1:N_EXT)
   ENDDO
   RETURN
ENDIF

! Stall gate: stay hands-off while Picard is already converging rapidly (>=2x residual drop)
IF (VERR_MAX <= 0.5_EB*AITKEN_VERR_PREV) THEN
   AITKEN_OMEGA = 1._EB
   AITKEN_VERR_PREV = VERR_MAX
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      M => MESHES(NM)
      N_EXT = M%N_EXTERNAL_WALL_CELLS
      IF (.NOT.ALLOCATED(AITKEN_BUF(NM)%R_PREV)) THEN
         ALLOCATE(AITKEN_BUF(NM)%R_PREV(1:N_EXT))
      ELSEIF (SIZE(AITKEN_BUF(NM)%R_PREV) /= N_EXT) THEN
         DEALLOCATE(AITKEN_BUF(NM)%R_PREV)
         ALLOCATE(AITKEN_BUF(NM)%R_PREV(1:N_EXT))
      ENDIF
      AITKEN_BUF(NM)%R_PREV(1:N_EXT) = M%WALL_WORK1(1:N_EXT)
   ENDDO
   RETURN
ENDIF

DOT_LOC = 0._EB
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   M => MESHES(NM)
   N_EXT = M%N_EXTERNAL_WALL_CELLS
   IF (.NOT.ALLOCATED(AITKEN_BUF(NM)%R_PREV)) THEN
      ALLOCATE(AITKEN_BUF(NM)%R_PREV(1:N_EXT))
      AITKEN_BUF(NM)%R_PREV(1:N_EXT) = M%WALL_WORK1(1:N_EXT)
      CYCLE
   ELSEIF (SIZE(AITKEN_BUF(NM)%R_PREV) /= N_EXT) THEN
      DEALLOCATE(AITKEN_BUF(NM)%R_PREV)
      ALLOCATE(AITKEN_BUF(NM)%R_PREV(1:N_EXT))
      AITKEN_BUF(NM)%R_PREV(1:N_EXT) = M%WALL_WORK1(1:N_EXT)
      CYCLE
   ENDIF
   DO IW=1,N_EXT
      IF (M%EXTERNAL_WALL(IW)%NOM <= 0) CYCLE
      RP = AITKEN_BUF(NM)%R_PREV(IW)
      RC = M%WALL_WORK1(IW)
      DR = RC - RP
      DOT_LOC(1) = DOT_LOC(1) + RP*DR
      DOT_LOC(2) = DOT_LOC(2) + DR*DR
      AITKEN_BUF(NM)%R_PREV(IW) = RC
   ENDDO
ENDDO

IF (N_MPI_PROCESSES > 1) THEN
   CALL MPI_ALLREDUCE(MPI_IN_PLACE,DOT_LOC,2,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,IERR)
ENDIF

IF (VERR_MAX > 1.05_EB*AITKEN_VERR_PREV .OR. DOT_LOC(2) <= 1.E-30_EB) THEN
   AITKEN_OMEGA = 1._EB
ELSE
   AITKEN_OMEGA = -AITKEN_OMEGA*(DOT_LOC(1)/DOT_LOC(2))
   AITKEN_OMEGA = MAX(0.5_EB, MIN(1.75_EB, AITKEN_OMEGA))
ENDIF
AITKEN_VERR_PREV = VERR_MAX

IF (ABS(AITKEN_OMEGA - 1._EB) > 1.E-12_EB) THEN
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      M => MESHES(NM)
      N_EXT = M%N_EXTERNAL_WALL_CELLS
      DO IW=1,N_EXT
         IF (M%EXTERNAL_WALL(IW)%NOM > 0) M%WALL_WORK1(IW) = AITKEN_OMEGA * M%WALL_WORK1(IW)
      ENDDO
   ENDDO
ENDIF

END SUBROUTINE APPLY_AITKEN_PRESSURE_RELAX


!> \brief Notify Anderson Acceleration buffers that wall/obstruction topology changed

SUBROUTINE INVALIDATE_ANDERSON_PRESSURE_CACHE()

ANDERSON_TOPO_EPOCH = ANDERSON_TOPO_EPOCH + 1
ANDERSON_M_HIST = 0
ANDERSON_HEAD = 0

END SUBROUTINE INVALIDATE_ANDERSON_PRESSURE_CACHE


!> \brief Parse and cache opt-in Anderson Acceleration environment variables once

SUBROUTINE CHECK_ANDERSON_ENV()

INTEGER :: ENV_LEN,ENV_STAT,IOS,DEPTH_VAL
REAL(EB) :: BETA_VAL
CHARACTER(LEN=32) :: ENV_VAL

ANDERSON_ENV_CHECKED = .TRUE.
ANDERSON_ENABLED = .FALSE.
ANDERSON_M_MAX = 3
ANDERSON_BETA = 1._EB

CALL GET_ENVIRONMENT_VARIABLE('FDS_ANDERSON_PRESSURE',ENV_VAL,LENGTH=ENV_LEN,STATUS=ENV_STAT)
IF (ENV_STAT==0 .AND. ENV_LEN>0) THEN
   IF (TRIM(ADJUSTL(ENV_VAL))=='1' .OR. TRIM(ADJUSTL(ENV_VAL))=='true' .OR. TRIM(ADJUSTL(ENV_VAL))=='TRUE') THEN
      ANDERSON_ENABLED = .TRUE.
   ENDIF
ENDIF

IF (.NOT.ANDERSON_ENABLED) RETURN

CALL GET_ENVIRONMENT_VARIABLE('FDS_ANDERSON_DEPTH',ENV_VAL,LENGTH=ENV_LEN,STATUS=ENV_STAT)
IF (ENV_STAT==0 .AND. ENV_LEN>0) THEN
   READ(ENV_VAL,*,IOSTAT=IOS) DEPTH_VAL
   IF (IOS==0) ANDERSON_M_MAX = MAX(1, MIN(ANDERSON_MAX_DEPTH, DEPTH_VAL))
ENDIF

CALL GET_ENVIRONMENT_VARIABLE('FDS_ANDERSON_BETA',ENV_VAL,LENGTH=ENV_LEN,STATUS=ENV_STAT)
IF (ENV_STAT==0 .AND. ENV_LEN>0) THEN
   READ(ENV_VAL,*,IOSTAT=IOS) BETA_VAL
   IF (IOS==0) THEN
      IF (BETA_VAL <= 0.1_EB) THEN
         ANDERSON_BETA = 0.1_EB + 1.E-6_EB
      ELSEIF (BETA_VAL > 1.5_EB) THEN
         ANDERSON_BETA = 1.5_EB
      ELSE
         ANDERSON_BETA = BETA_VAL
      ENDIF
   ENDIF
ENDIF

END SUBROUTINE CHECK_ANDERSON_ENV


!> \brief Build or refresh compact active INTERPOLATED_BOUNDARY list and allocate Anderson buffers for mesh NM

SUBROUTINE ANDERSON_REFRESH_ACTIVE(NM,BUF,M_MAX)

USE GLOBAL_CONSTANTS, ONLY: DIRICHLET,INTERPOLATED_BOUNDARY,CC_IBM
USE COMPLEX_GEOMETRY, ONLY: CC_CGSC,CC_GASPHASE
INTEGER, INTENT(IN) :: NM,M_MAX
TYPE(ANDERSON_MESH_BUF_TYPE), INTENT(INOUT) :: BUF
INTEGER :: IW,N_EXT,NW_CUR,N_ACT,IA,NOM,IOR,N_INT_CELLS
REAL(EB) :: D_SELF,D_OTHER,INV_SUM
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

M => MESHES(NM)
N_EXT = M%N_EXTERNAL_WALL_CELLS
NW_CUR = N_EXT + M%N_INTERNAL_WALL_CELLS

IF (ALLOCATED(BUF%X_PREV)) THEN
   IF (BUF%TOPO_EPOCH == ANDERSON_TOPO_EPOCH .AND. BUF%N_EXT_SAVED == N_EXT .AND. &
       BUF%N_WALL_SAVED == NW_CUR .AND. SIZE(BUF%DF_HIST,2) == M_MAX) RETURN
ENDIF

N_ACT = 0
DO IW=1,N_EXT
   EWC => M%EXTERNAL_WALL(IW)
   IF (EWC%PRESSURE_BC_TYPE /= DIRICHLET) CYCLE
   WC => M%WALL(IW)
   IF (WC%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY .OR. EWC%AREA_RATIO < 0.9_EB) CYCLE
   IF (CC_IBM) THEN
      BC => M%BOUNDARY_COORD(WC%BC_INDEX)
      IF (M%CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_CGSC)/=CC_GASPHASE .OR. &
          M%CCVAR(BC%II, BC%JJ, BC%KK, CC_CGSC)/=CC_GASPHASE) CYCLE
   ENDIF
   N_ACT = N_ACT + 1
ENDDO

IF (.NOT.ALLOCATED(BUF%X_PREV)) THEN
   ALLOCATE(BUF%ACTIVE_IW(1:N_ACT), BUF%ACT_II(1:N_ACT), BUF%ACT_JJ(1:N_ACT), BUF%ACT_KK(1:N_ACT))
   ALLOCATE(BUF%ACT_IOR(1:N_ACT), BUF%ACT_NOM(1:N_ACT), BUF%ACT_IIO(1:N_ACT), BUF%ACT_JJO(1:N_ACT), BUF%ACT_KKO(1:N_ACT))
   ALLOCATE(BUF%ACT_IS_1TO1(1:N_ACT), BUF%ACT_W_SELF(1:N_ACT), BUF%ACT_W_OTHER(1:N_ACT))
   ALLOCATE(BUF%X_PREV(1:N_ACT), BUF%G_PREV(1:N_ACT), BUF%F_PREV(1:N_ACT))
   ALLOCATE(BUF%X_CUR(1:N_ACT),  BUF%G_CUR(1:N_ACT),  BUF%F_CUR(1:N_ACT), BUF%H_BASE(1:N_ACT))
   ALLOCATE(BUF%DF_HIST(1:N_ACT,1:M_MAX), BUF%DG_HIST(1:N_ACT,1:M_MAX), BUF%DX_HIST(1:N_ACT,1:M_MAX))
ELSEIF (SIZE(BUF%X_PREV) /= N_ACT .OR. SIZE(BUF%DF_HIST,2) /= M_MAX) THEN
   DEALLOCATE(BUF%ACTIVE_IW, BUF%ACT_II, BUF%ACT_JJ, BUF%ACT_KK, BUF%ACT_IOR, BUF%ACT_NOM, &
              BUF%ACT_IIO, BUF%ACT_JJO, BUF%ACT_KKO, BUF%ACT_IS_1TO1, BUF%ACT_W_SELF, BUF%ACT_W_OTHER, &
              BUF%X_PREV, BUF%G_PREV, BUF%F_PREV, BUF%X_CUR, BUF%G_CUR, BUF%F_CUR, BUF%H_BASE, &
              BUF%DF_HIST, BUF%DG_HIST, BUF%DX_HIST)
   ALLOCATE(BUF%ACTIVE_IW(1:N_ACT), BUF%ACT_II(1:N_ACT), BUF%ACT_JJ(1:N_ACT), BUF%ACT_KK(1:N_ACT))
   ALLOCATE(BUF%ACT_IOR(1:N_ACT), BUF%ACT_NOM(1:N_ACT), BUF%ACT_IIO(1:N_ACT), BUF%ACT_JJO(1:N_ACT), BUF%ACT_KKO(1:N_ACT))
   ALLOCATE(BUF%ACT_IS_1TO1(1:N_ACT), BUF%ACT_W_SELF(1:N_ACT), BUF%ACT_W_OTHER(1:N_ACT))
   ALLOCATE(BUF%X_PREV(1:N_ACT), BUF%G_PREV(1:N_ACT), BUF%F_PREV(1:N_ACT))
   ALLOCATE(BUF%X_CUR(1:N_ACT),  BUF%G_CUR(1:N_ACT),  BUF%F_CUR(1:N_ACT), BUF%H_BASE(1:N_ACT))
   ALLOCATE(BUF%DF_HIST(1:N_ACT,1:M_MAX), BUF%DG_HIST(1:N_ACT,1:M_MAX), BUF%DX_HIST(1:N_ACT,1:M_MAX))
ENDIF

IA = 0
DO IW=1,N_EXT
   EWC => M%EXTERNAL_WALL(IW)
   IF (EWC%PRESSURE_BC_TYPE /= DIRICHLET) CYCLE
   WC => M%WALL(IW)
   IF (WC%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY .OR. EWC%AREA_RATIO < 0.9_EB) CYCLE
   BC => M%BOUNDARY_COORD(WC%BC_INDEX)
   IF (CC_IBM) THEN
      IF (M%CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_CGSC)/=CC_GASPHASE .OR. &
          M%CCVAR(BC%II, BC%JJ, BC%KK, CC_CGSC)/=CC_GASPHASE) CYCLE
   ENDIF
   IA = IA + 1
   NOM = EWC%NOM
   IOR = BC%IOR
   BUF%ACTIVE_IW(IA) = IW
   BUF%ACT_II(IA)    = BC%II
   BUF%ACT_JJ(IA)    = BC%JJ
   BUF%ACT_KK(IA)    = BC%KK
   BUF%ACT_IOR(IA)   = IOR
   BUF%ACT_NOM(IA)   = NOM
   BUF%ACT_IIO(IA)   = EWC%IIO_MIN
   BUF%ACT_JJO(IA)   = EWC%JJO_MIN
   BUF%ACT_KKO(IA)   = EWC%KKO_MIN
   N_INT_CELLS = (EWC%IIO_MAX-EWC%IIO_MIN+1) * (EWC%JJO_MAX-EWC%JJO_MIN+1) * (EWC%KKO_MAX-EWC%KKO_MIN+1)
   BUF%ACT_IS_1TO1(IA) = (N_INT_CELLS == 1)
   SELECT CASE(IOR)
      CASE( 1) ; D_SELF = M%DX(1)      ; D_OTHER = MESHES(NOM)%DX(EWC%IIO_MIN)
      CASE(-1) ; D_SELF = M%DX(M%IBAR) ; D_OTHER = MESHES(NOM)%DX(EWC%IIO_MIN)
      CASE( 2) ; D_SELF = M%DY(1)      ; D_OTHER = MESHES(NOM)%DY(EWC%JJO_MIN)
      CASE(-2) ; D_SELF = M%DY(M%JBAR) ; D_OTHER = MESHES(NOM)%DY(EWC%JJO_MIN)
      CASE( 3) ; D_SELF = M%DZ(1)      ; D_OTHER = MESHES(NOM)%DZ(EWC%KKO_MIN)
      CASE(-3) ; D_SELF = M%DZ(M%KBAR) ; D_OTHER = MESHES(NOM)%DZ(EWC%KKO_MIN)
      CASE DEFAULT ; D_SELF = 1._EB ; D_OTHER = 1._EB
   END SELECT
   INV_SUM = 1._EB / (D_SELF + D_OTHER)
   BUF%ACT_W_SELF(IA)  = D_OTHER * INV_SUM
   BUF%ACT_W_OTHER(IA) = (D_SELF * INV_SUM) / REAL(N_INT_CELLS,EB)
ENDDO

BUF%TOPO_EPOCH   = ANDERSON_TOPO_EPOCH
BUF%N_ACT        = N_ACT
BUF%N_EXT_SAVED  = N_EXT
BUF%N_WALL_SAVED = NW_CUR

END SUBROUTINE ANDERSON_REFRESH_ACTIVE


!> \brief Evaluate current Dirichlet BC state X_CUR, next-iteration base H_BASE, Picard output G_CUR, and residual F_CUR

SUBROUTINE ANDERSON_EVAL_STATE(NM,BUF)

USE GLOBAL_CONSTANTS, ONLY: PREDICTOR
INTEGER, INTENT(IN) :: NM
TYPE(ANDERSON_MESH_BUF_TYPE), INTENT(INOUT) :: BUF
INTEGER :: IA,IW,II,JJ,KK,IOR,NOM,IIO,JJO,KKO
REAL(EB) :: B_APPLIED,H_IN,H_OTHER,H_BASE_VAL,G_VAL
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP,OM_HP
TYPE(MESH_TYPE), POINTER :: M
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC

IF (BUF%N_ACT <= 0) RETURN

M => MESHES(NM)
IF (PREDICTOR) THEN
   HP => M%H
ELSE
   HP => M%HS
ENDIF

DO IA=1,BUF%N_ACT
   IW  = BUF%ACTIVE_IW(IA)
   II  = BUF%ACT_II(IA)
   JJ  = BUF%ACT_JJ(IA)
   KK  = BUF%ACT_KK(IA)
   IOR = BUF%ACT_IOR(IA)
   NOM = BUF%ACT_NOM(IA)

   SELECT CASE(IOR)
      CASE( 1) ; B_APPLIED = M%BXS(JJ,KK) ; H_IN = HP(1,JJ,KK)
      CASE(-1) ; B_APPLIED = M%BXF(JJ,KK) ; H_IN = HP(M%IBAR,JJ,KK)
      CASE( 2) ; B_APPLIED = M%BYS(II,KK) ; H_IN = HP(II,1,KK)
      CASE(-2) ; B_APPLIED = M%BYF(II,KK) ; H_IN = HP(II,M%JBAR,KK)
      CASE( 3) ; B_APPLIED = M%BZS(II,JJ) ; H_IN = HP(II,JJ,1)
      CASE(-3) ; B_APPLIED = M%BZF(II,JJ) ; H_IN = HP(II,JJ,M%KBAR)
      CASE DEFAULT ; B_APPLIED = 0._EB ; H_IN = 0._EB
   END SELECT

   IF (PREDICTOR) THEN
      OM_HP => M%OMESH(NOM)%H
   ELSE
      OM_HP => M%OMESH(NOM)%HS
   ENDIF

   IF (BUF%ACT_IS_1TO1(IA)) THEN
      H_OTHER = OM_HP(BUF%ACT_IIO(IA), BUF%ACT_JJO(IA), BUF%ACT_KKO(IA))
   ELSE
      EWC => M%EXTERNAL_WALL(IW)
      H_OTHER = 0._EB
      DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
         DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
            DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
               H_OTHER = H_OTHER + OM_HP(IIO,JJO,KKO)
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   H_BASE_VAL = BUF%ACT_W_SELF(IA)*H_IN + BUF%ACT_W_OTHER(IA)*H_OTHER
   G_VAL = H_BASE_VAL + M%WALL_WORK1(IW)
   BUF%X_CUR(IA)  = B_APPLIED
   BUF%H_BASE(IA) = H_BASE_VAL
   BUF%G_CUR(IA)  = G_VAL
   BUF%F_CUR(IA)  = G_VAL - B_APPLIED
ENDDO

END SUBROUTINE ANDERSON_EVAL_STATE


!> \brief Opt-in Depth-m Anderson Acceleration for multi-mesh pressure interface iterations
!> \details Enabled via FDS_ANDERSON_PRESSURE=1 (default OFF for bit-exact upstream compatibility;
!> takes precedence over FDS_AITKEN_PRESSURE if both are set). Depth controlled by FDS_ANDERSON_DEPTH
!> in [1,6] (default 3) and mixing/damping by FDS_ANDERSON_BETA in (0.1,1.5] (default 1.0).
!> Accelerates the exact Dirichlet interface fixed-point map x_{k+1} = g(x_k) = H_base(x_k) + WALL_WORK1
!> and injects the accelerated iterate via WALL_WORK1 = x_{k+1} - H_base, preserving exact fixed points
!> and discrete per-mesh divergence.

SUBROUTINE APPLY_ANDERSON_PRESSURE_RELAX(ITER,VERR_MAX)

USE MPI_F08
USE GLOBAL_CONSTANTS, ONLY: LOWER_MESH_INDEX,UPPER_MESH_INDEX,N_MPI_PROCESSES,SOLID_PHASE_ONLY,FREEZE_VELOCITY, &
                            PRES_FLAG,GLMAT_FLAG,UGLMAT_FLAG,PFFT_FLAG
INTEGER, INTENT(IN) :: ITER
REAL(EB), INTENT(IN) :: VERR_MAX
REAL(EB), PARAMETER :: ANDERSON_REG = 1.E-10_EB
INTEGER, PARAMETER :: MAX_RED = ANDERSON_MAX_DEPTH*(ANDERSON_MAX_DEPTH+1)/2 + ANDERSON_MAX_DEPTH + 2
INTEGER :: NM,IA,IW,I,J,K,MC,SLOT,N_ACT,NW_CUR,N_UPPER,N_RED,IDX,IERR,PIV_ROW
REAL(EB) :: G_LOC(ANDERSON_MAX_DEPTH,ANDERSON_MAX_DEPTH), R_LOC(ANDERSON_MAX_DEPTH)
REAL(EB) :: G_MAT(ANDERSON_MAX_DEPTH,ANDERSON_MAX_DEPTH), R_VEC(ANDERSON_MAX_DEPTH)
REAL(EB) :: A_MAT(ANDERSON_MAX_DEPTH,ANDERSON_MAX_DEPTH), B_VEC(ANDERSON_MAX_DEPTH)
REAL(EB) :: DIAG_SCALE(ANDERSON_MAX_DEPTH), GAMMA(ANDERSON_MAX_DEPTH), TMP_ROW(ANDERSON_MAX_DEPTH)
REAL(EB) :: RED_BUF(MAX_RED)
REAL(EB) :: RESIZE_FLAG,F_NORM2_LOC,F_NORM2_GLB,TIK_SHIFT,MAX_DIAG,MAX_PIV,TMP_VAL,FAC,SUM_DX,SUM_DG,X_NEXT
LOGICAL :: FALLBACK,SINGULAR
TYPE(MESH_TYPE), POINTER :: M
TYPE(ANDERSON_MESH_BUF_TYPE), POINTER :: BUF

IF (SOLID_PHASE_ONLY .OR. FREEZE_VELOCITY) RETURN

IF (.NOT.ANDERSON_ENV_CHECKED) CALL CHECK_ANDERSON_ENV()
IF (.NOT.ANDERSON_ENABLED) RETURN
IF (PRES_FLAG==GLMAT_FLAG .OR. PRES_FLAG==UGLMAT_FLAG .OR. PRES_FLAG==PFFT_FLAG) RETURN

IF (.NOT.ALLOCATED(ANDERSON_BUF)) ALLOCATE(ANDERSON_BUF(LOWER_MESH_INDEX:UPPER_MESH_INDEX))

IF (ITER <= 1) THEN
   ANDERSON_M_HIST = 0
   ANDERSON_HEAD = 0
   ANDERSON_VERR_PREV = VERR_MAX
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      BUF => ANDERSON_BUF(NM)
      CALL ANDERSON_REFRESH_ACTIVE(NM,BUF,ANDERSON_M_MAX)
      CALL ANDERSON_EVAL_STATE(NM,BUF)
      N_ACT = BUF%N_ACT
      IF (N_ACT > 0) THEN
         BUF%X_PREV(1:N_ACT) = BUF%X_CUR(1:N_ACT)
         BUF%G_PREV(1:N_ACT) = BUF%G_CUR(1:N_ACT)
         BUF%F_PREV(1:N_ACT) = BUF%F_CUR(1:N_ACT)
      ENDIF
   ENDDO
   RETURN
ENDIF

! Non-monotone velocity error spike safeguard (VERR_MAX is globally reduced across all MPI ranks)
IF (VERR_MAX > 2._EB * ANDERSON_VERR_PREV) THEN
   ANDERSON_M_HIST = 0
   ANDERSON_HEAD = 0
   ANDERSON_VERR_PREV = VERR_MAX
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      M => MESHES(NM)
      BUF => ANDERSON_BUF(NM)
      NW_CUR = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
      IF (BUF%TOPO_EPOCH /= ANDERSON_TOPO_EPOCH .OR. BUF%N_EXT_SAVED /= M%N_EXTERNAL_WALL_CELLS .OR. &
          BUF%N_WALL_SAVED /= NW_CUR .OR. .NOT.ALLOCATED(BUF%X_PREV)) THEN
         CALL ANDERSON_REFRESH_ACTIVE(NM,BUF,ANDERSON_M_MAX)
      ENDIF
      CALL ANDERSON_EVAL_STATE(NM,BUF)
      N_ACT = BUF%N_ACT
      IF (N_ACT > 0) THEN
         BUF%X_PREV(1:N_ACT) = BUF%X_CUR(1:N_ACT)
         BUF%G_PREV(1:N_ACT) = BUF%G_CUR(1:N_ACT)
         BUF%F_PREV(1:N_ACT) = BUF%F_CUR(1:N_ACT)
      ENDIF
   ENDDO
   RETURN
ENDIF

! Advance FIFO ring buffer
ANDERSON_HEAD = MOD(ANDERSON_HEAD, ANDERSON_M_MAX) + 1
ANDERSON_M_HIST = MIN(ANDERSON_M_HIST + 1, ANDERSON_M_MAX)
MC = ANDERSON_M_HIST
SLOT = ANDERSON_HEAD

G_LOC(1:MC,1:MC) = 0._EB
R_LOC(1:MC)      = 0._EB
F_NORM2_LOC      = 0._EB
RESIZE_FLAG      = 0._EB

DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   M => MESHES(NM)
   BUF => ANDERSON_BUF(NM)
   NW_CUR = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
   IF (BUF%TOPO_EPOCH /= ANDERSON_TOPO_EPOCH .OR. BUF%N_EXT_SAVED /= M%N_EXTERNAL_WALL_CELLS .OR. &
       BUF%N_WALL_SAVED /= NW_CUR .OR. .NOT.ALLOCATED(BUF%X_PREV)) THEN
      CALL ANDERSON_REFRESH_ACTIVE(NM,BUF,ANDERSON_M_MAX)
      CALL ANDERSON_EVAL_STATE(NM,BUF)
      RESIZE_FLAG = 1._EB
      CYCLE
   ENDIF
   CALL ANDERSON_EVAL_STATE(NM,BUF)
   N_ACT = BUF%N_ACT
   IF (N_ACT <= 0) CYCLE
   DO IA=1,N_ACT
      BUF%DF_HIST(IA,SLOT) = BUF%F_CUR(IA) - BUF%F_PREV(IA)
      BUF%DG_HIST(IA,SLOT) = BUF%G_CUR(IA) - BUF%G_PREV(IA)
      BUF%DX_HIST(IA,SLOT) = BUF%X_CUR(IA) - BUF%X_PREV(IA)
   ENDDO
   IF (ITER < 3 .OR. VERR_MAX <= 0.5_EB*ANDERSON_VERR_PREV) CYCLE
   F_NORM2_LOC = F_NORM2_LOC + DOT_PRODUCT(BUF%F_CUR(1:N_ACT), BUF%F_CUR(1:N_ACT))
   DO I=1,MC
      R_LOC(I) = R_LOC(I) + DOT_PRODUCT(BUF%DF_HIST(1:N_ACT,I), BUF%F_CUR(1:N_ACT))
      DO J=I,MC
         G_LOC(I,J) = G_LOC(I,J) + DOT_PRODUCT(BUF%DF_HIST(1:N_ACT,I), BUF%DF_HIST(1:N_ACT,J))
      ENDDO
   ENDDO
ENDDO

! Stall gate: record history on ITER==2 or rapidly converging iterations without perturbing Picard
IF (ITER < 3 .OR. VERR_MAX <= 0.5_EB*ANDERSON_VERR_PREV) THEN
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      BUF => ANDERSON_BUF(NM)
      N_ACT = BUF%N_ACT
      IF (N_ACT > 0) THEN
         BUF%X_PREV(1:N_ACT) = BUF%X_CUR(1:N_ACT)
         BUF%G_PREV(1:N_ACT) = BUF%G_CUR(1:N_ACT)
         BUF%F_PREV(1:N_ACT) = BUF%F_CUR(1:N_ACT)
      ENDIF
   ENDDO
   ANDERSON_VERR_PREV = VERR_MAX
   RETURN
ENDIF

N_UPPER = MC*(MC+1)/2
N_RED = N_UPPER + MC + 2
IDX = 0
DO I=1,MC
   DO J=I,MC
      IDX = IDX + 1
      RED_BUF(IDX) = G_LOC(I,J)
   ENDDO
ENDDO
RED_BUF(N_UPPER+1:N_UPPER+MC) = R_LOC(1:MC)
RED_BUF(N_UPPER+MC+1) = F_NORM2_LOC
RED_BUF(N_RED) = RESIZE_FLAG

IF (N_MPI_PROCESSES > 1) THEN
   CALL MPI_ALLREDUCE(MPI_IN_PLACE,RED_BUF,N_RED,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,IERR)
ENDIF

IDX = 0
DO I=1,MC
   DO J=I,MC
      IDX = IDX + 1
      G_MAT(I,J) = RED_BUF(IDX)
      G_MAT(J,I) = RED_BUF(IDX)
   ENDDO
ENDDO
R_VEC(1:MC) = RED_BUF(N_UPPER+1:N_UPPER+MC)
F_NORM2_GLB = RED_BUF(N_UPPER+MC+1)

FALLBACK = (RED_BUF(N_RED) > 0.5_EB)
TIK_SHIFT = ANDERSON_TIK * F_NORM2_GLB
MAX_DIAG = 0._EB
IF (.NOT.FALLBACK) THEN
   DO I=1,MC
      G_MAT(I,I) = G_MAT(I,I) + TIK_SHIFT + ANDERSON_REG * MAX(G_MAT(I,I), 1.E-30_EB)
      IF (G_MAT(I,I) > MAX_DIAG) MAX_DIAG = G_MAT(I,I)
   ENDDO
   IF (MAX_DIAG <= 1.E-30_EB) FALLBACK = .TRUE.
ENDIF

GAMMA(1:MC) = 0._EB
IF (.NOT.FALLBACK) THEN
   DO I=1,MC
      IF (G_MAT(I,I) <= 1.E-30_EB .OR. G_MAT(I,I) <= 1.E-24_EB*MAX_DIAG) THEN
         FALLBACK = .TRUE.
         EXIT
      ENDIF
      DIAG_SCALE(I) = SQRT(G_MAT(I,I))
   ENDDO
ENDIF

IF (.NOT.FALLBACK) THEN
   ! Solve diagonally-equilibrated regularized normal equations:
   ! (G_MAT + TIK_SHIFT*I + ANDERSON_REG * DIAG) * GAMMA = R_VEC via partial-pivoting Gaussian elimination
   DO I=1,MC
      DO J=1,MC
         A_MAT(I,J) = G_MAT(I,J) / (DIAG_SCALE(I)*DIAG_SCALE(J))
      ENDDO
      B_VEC(I)   = R_VEC(I) / DIAG_SCALE(I)
   ENDDO

   SINGULAR = .FALSE.
   DO I=1,MC
      PIV_ROW = I
      MAX_PIV = ABS(A_MAT(I,I))
      DO K=I+1,MC
         IF (ABS(A_MAT(K,I)) > MAX_PIV) THEN
            MAX_PIV = ABS(A_MAT(K,I))
            PIV_ROW = K
         ENDIF
      ENDDO
      IF (MAX_PIV <= 1.E-14_EB) THEN
         SINGULAR = .TRUE.
         EXIT
      ENDIF
      IF (PIV_ROW /= I) THEN
         TMP_ROW(I:MC)       = A_MAT(I,I:MC)
         A_MAT(I,I:MC)       = A_MAT(PIV_ROW,I:MC)
         A_MAT(PIV_ROW,I:MC) = TMP_ROW(I:MC)
         TMP_VAL             = B_VEC(I)
         B_VEC(I)            = B_VEC(PIV_ROW)
         B_VEC(PIV_ROW)      = TMP_VAL
      ENDIF
      DO K=I+1,MC
         FAC = A_MAT(K,I) / A_MAT(I,I)
         A_MAT(K,I+1:MC) = A_MAT(K,I+1:MC) - FAC * A_MAT(I,I+1:MC)
         B_VEC(K)        = B_VEC(K)        - FAC * B_VEC(I)
      ENDDO
   ENDDO

   IF (SINGULAR) THEN
      FALLBACK = .TRUE.
   ELSE
      DO I=MC,1,-1
         TMP_VAL = B_VEC(I)
         DO J=I+1,MC
            TMP_VAL = TMP_VAL - A_MAT(I,J) * GAMMA(J)
         ENDDO
         GAMMA(I) = TMP_VAL / A_MAT(I,I)
      ENDDO
      DO I=1,MC
         GAMMA(I) = GAMMA(I) / DIAG_SCALE(I)
      ENDDO
      IF (.NOT.(SUM(ABS(GAMMA(1:MC))) <= 10._EB)) FALLBACK = .TRUE.
   ENDIF
ENDIF

IF (FALLBACK) THEN
   ! Reset history and fall back to raw Picard (WALL_WORK1 unchanged => X_NEXT = G_CUR)
   ANDERSON_M_HIST = 0
   ANDERSON_HEAD = 0
ELSE
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      M => MESHES(NM)
      BUF => ANDERSON_BUF(NM)
      N_ACT = BUF%N_ACT
      DO IA=1,N_ACT
         IW = BUF%ACTIVE_IW(IA)
         SUM_DX = 0._EB
         SUM_DG = 0._EB
         DO J=1,MC
            SUM_DX = SUM_DX + GAMMA(J) * BUF%DX_HIST(IA,J)
            SUM_DG = SUM_DG + GAMMA(J) * BUF%DG_HIST(IA,J)
         ENDDO
         X_NEXT = (1._EB - ANDERSON_BETA)*(BUF%X_CUR(IA) - SUM_DX) + &
                  ANDERSON_BETA*(BUF%G_CUR(IA) - SUM_DG)
         M%WALL_WORK1(IW) = X_NEXT - BUF%H_BASE(IA)
      ENDDO
   ENDDO
ENDIF

DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   BUF => ANDERSON_BUF(NM)
   N_ACT = BUF%N_ACT
   IF (N_ACT > 0) THEN
      BUF%X_PREV(1:N_ACT) = BUF%X_CUR(1:N_ACT)
      BUF%G_PREV(1:N_ACT) = BUF%G_CUR(1:N_ACT)
      BUF%F_PREV(1:N_ACT) = BUF%F_CUR(1:N_ACT)
   ENDIF
ENDDO
ANDERSON_VERR_PREV = VERR_MAX

END SUBROUTINE APPLY_ANDERSON_PRESSURE_RELAX


END MODULE PRES


! ---------------------------------- LOCAL MATRIX SOLVER --------------------------------------------

MODULE LOCMAT_SOLVER

! Unstructured Poisson solver with Pardiso by MESH
! Using this solver eliminates penetration errors on solid boundaries,
! but still requires iteration to reduce mesh-to-mesh velocity errors.
! This solver allows for coarse-fine mesh interfaces (GLMAT does not).

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
#ifdef WITH_MKL
USE MKL_PARDISO
#endif
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME,SHUTDOWN
USE PRES_POLY_PCG, ONLY: MAX_POLY_DEG,POLY_PRESET_M2,POLY_PRESET_M3,POLY_PRESET_M4,POLY_PRESET_M5, &
                         POLY_PRESET_M6,POLY_PRESET_M7,POLY_PRESET_M8,POLY_PRESET_M9,POLY_PRESET_M10, &
                         POLY_PCG_SELECT_PRESET,POLY_DIST_CSR_SETUP,POLY_DIST_CSR_SOLVE,POLY_DIST_CSR_FREE
USE APPLE_GPU, ONLY: APPLE_GEOM_HYBRID_FFT_ENABLED, APPLE_GEOM_ULMAT_SETUP, &
                     APPLE_GEOM_ULMAT_SOLVE, APPLE_GEOM_ULMAT_FREE, APPLE_GEOM_ULMAT_GET_CSR
USE FDS_ACCEL, ONLY: FDS_ACCEL_GEOM_HYBRID_FFT_ENABLED, &
                     FDS_ACCEL_CPU_GEOM_MODE, FDS_ACCEL_CPU_GEOM_ULMAT_SETUP, &
                     FDS_ACCEL_CPU_GEOM_ULMAT_SETUP_CSR, FDS_ACCEL_CPU_GEOM_ULMAT_SOLVE, &
                     FDS_ACCEL_CPU_GEOM_ULMAT_FREE, FDS_ACCEL_CPU_GEOM_ULMAT_GET_CSR

IMPLICIT NONE (TYPE,EXTERNAL)

INTEGER, PARAMETER :: IS_UNDEFINED  =-11
INTEGER, PARAMETER :: NNZ_STENCIL_H = 15 ! 7 Point stencil + linked cells.
INTEGER, ALLOCATABLE, DIMENSION(:)   :: NNZ_H_MAT
INTEGER, ALLOCATABLE, DIMENSION(:,:) ::  JD_H_MAT
REAL(EB),ALLOCATABLE, DIMENSION(:,:) ::   D_H_MAT

! PARDISO solver control parameters:
INTEGER, PARAMETER :: SYMM_INDEFINITE       =-2
INTEGER, PARAMETER :: SYMM_POSITIVE_DEFINITE= 2
INTEGER, ALLOCATABLE :: IPARM( : )

! Message level:
INTEGER, SAVE ::  MSGLVL = 0

! Factor to drop DY in cylindrical axisymmetric coordinates.
REAL(EB), SAVE :: CYL_FCT

! Timing variable:
REAL(EB):: TNOW

! Cached active-row masks and gauge rows for indefinite zones (rebuilt only on ULMAT_SOLVER_SETUP)
TYPE ULMAT_ACTIVE_CACHE_TYPE
   LOGICAL :: VALID = .FALSE.
   INTEGER :: GAUGE_ROW = 0
   INTEGER :: N_ACTIVE  = 0
   LOGICAL, ALLOCATABLE :: ACTIVE_ROW(:)
END TYPE ULMAT_ACTIVE_CACHE_TYPE
TYPE(ULMAT_ACTIVE_CACHE_TYPE), ALLOCATABLE, TARGET :: ULMAT_ACTIVE_CACHE(:,:)

PRIVATE

PUBLIC ULMAT_SOLVER, ULMAT_SOLVER_SETUP, FINISH_ULMAT_SOLVER

CONTAINS

SUBROUTINE ULMAT_SOLVER_SETUP(NM)

USE COMPLEX_GEOMETRY, ONLY : CC_GASPHASE,CC_CGSC
USE MEMORY_FUNCTIONS, ONLY : CHKMEMERR
#ifdef WITH_HYPRE
USE HYPRE_INTERFACE
#endif
INTEGER, INTENT(IN) :: NM

! Local Variables:
INTEGER :: I,J,K,IPZ,ICC,IW,IOR,ZBTYPE_LAST(-3:3),WALL_BTYPE,NZIM,IZERO,JDIM,IERR,&
           IZ_GAS,IZ_GAS_MIN,IZ_GAS_MAX,IPZ_GAS_ROOT
INTEGER, POINTER :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,&
                    ITRN,JTRN,KTRN
TYPE(ZONE_MESH_TYPE), POINTER :: ZM
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
INTEGER, PARAMETER :: NULL_BTYPE=0,DIRICHLET_BTYPE=1,NEUMANN_BTYPE=2,PERIODIC_BTYPE=3
LOGICAL :: HYBRID_FFT_OK,MESH_USE_FFT,HAS_GAS_CELLS,SINGLE_GAS_ZONE

IF (FREEZE_VELOCITY)  RETURN ! Fixed velocity soln. i.e. PERIODIC_TEST=102 => FREEZE_VELOCITY=.TRUE.
IF (SOLID_PHASE_ONLY) RETURN
TNOW=CURRENT_TIME()

! If either MKL, HYPRE, Apple Silicon Metal library, or native POLY_PCG not present stop.
#ifndef WITH_MKL
#if !defined(WITH_HYPRE) && !defined(WITH_APPLE_SILICON)
IF (ULMAT_SOLVER_LIBRARY/=POLY_PCG_FLAG) THEN
   IF (MY_RANK==0) WRITE(LU_ERR,'(A)') &
   'Error: MKL or HYPRE Library compile flag not defined for ULMAT pressure solver.'
   ! Some error - stop flag for CALL STOP_CHECK(1).
   STOP_STATUS = SETUP_STOP
   RETURN
ENDIF
#endif
#endif

IERR=0
#ifdef WITH_HYPRE
IF (.NOT.HYPRE_IS_INITIALIZED) THEN
   CALL HYPRE_INITIALIZE(IERR)
   IF (IERR==1) THEN
      WRITE(LU_ERR,'(A)') 'Error: HYPRE pressure solver initialization error.'
      STOP_STATUS = SETUP_STOP
      RETURN
   ENDIF
   HYPRE_IS_INITIALIZED = .TRUE.
#ifdef WITH_HYPRE_GPU
   CALL HYPRE_SETMEMORYLOCATION(HYPRE_MEMORY_DEVICE, HYPRE_IERR)
   CALL HYPRE_SETEXECUTIONPOLICY(HYPRE_EXEC_DEVICE, HYPRE_IERR)
#endif
ENDIF
#endif

IF (.NOT.ALLOCATED(ULMAT_ACTIVE_CACHE)) ALLOCATE(ULMAT_ACTIVE_CACHE(0:N_ZONE,1:NMESHES))
DO IPZ=0,N_ZONE
   ULMAT_ACTIVE_CACHE(IPZ,NM)%VALID = .FALSE.
   ULMAT_ACTIVE_CACHE(IPZ,NM)%GAUGE_ROW = 0
   ULMAT_ACTIVE_CACHE(IPZ,NM)%N_ACTIVE  = 0
   IF (ALLOCATED(ULMAT_ACTIVE_CACHE(IPZ,NM)%ACTIVE_ROW)) DEALLOCATE(ULMAT_ACTIVE_CACHE(IPZ,NM)%ACTIVE_ROW)
ENDDO

! Factor to drop DY(J) in cylindrical coordinates. Soln assumes DTheta=1.
CYL_FCT = 0._EB; IF (CYLINDRICAL) CYL_FCT = 1._EB

M    =>MESHES(NM)
IBAR =>M%IBAR
JBAR =>M%JBAR
KBAR =>M%KBAR
IBP1 =>M%IBP1
JBP1 =>M%JBP1
KBP1 =>M%KBP1
ITRN =>M%ITRN
JTRN =>M%JTRN
KTRN =>M%KTRN

IF (.NOT.ALLOCATED(M%ZONE_MESH)) THEN
   ALLOCATE(M%ZONE_MESH(0:N_ZONE),STAT=IZERO)
   CALL ChkMemErr('INIT','ZONE_MESH',IZERO)
ENDIF

! Select the parent zone as the canonical (minimum) root of the connected component

DO IPZ=0,N_ZONE
   ZM=>MESHES(NM)%ZONE_MESH(IPZ)
   ZM%CONNECTED_ZONE_PARENT = FIND_CONNECTED_ZONE_ROOT(IPZ)
   ZM%USE_FFT = .FALSE.
   ZM%NCVLH   = 0
   ZM%NUNKH   = 0
   ZM%ICVL    = 0
   ZM%IROW    = 0
ENDDO

! Scan non-solid interior cells to determine whether gas cells belong to a single pressure zone

HAS_GAS_CELLS = .FALSE.
IZ_GAS_MIN = HUGE(1)
IZ_GAS_MAX = -HUGE(1)
DO K=1,M%KBAR
   DO J=1,M%JBAR
      DO I=1,M%IBAR
         IF (M%CELL(M%CELL_INDEX(I,J,K))%SOLID) CYCLE
         IZ_GAS = M%PRESSURE_ZONE(I,J,K)
         IF (IZ_GAS<IZ_GAS_MIN) IZ_GAS_MIN = IZ_GAS
         IF (IZ_GAS>IZ_GAS_MAX) IZ_GAS_MAX = IZ_GAS
         HAS_GAS_CELLS = .TRUE.
      ENDDO
   ENDDO
ENDDO
SINGLE_GAS_ZONE = HAS_GAS_CELLS .AND. (IZ_GAS_MIN==IZ_GAS_MAX)

! Test if FFT solver can be used for this MESH

NZIM = 0
IPZ_GAS_ROOT = 0
MESH_USE_FFT = SINGLE_GAS_ZONE .AND. (.NOT.ALLOCATED(M%MUNKH))
IF (MESH_USE_FFT) THEN
   IPZ_GAS_ROOT = M%ZONE_MESH(IZ_GAS_MIN)%CONNECTED_ZONE_PARENT
   NZIM = CONNECTED_ZONE_COUNT(IPZ_GAS_ROOT)
   IF (NZIM>1) MESH_USE_FFT = .FALSE.
ENDIF

! Test for internal/external CFACES and interior cut cells (GEOM meshes must use ULMAT).
! Guard cut cells at distance 2..CCGUARD (N_GCCUTCELL_MESH>0) do not disqualify FFT when 0:IBP1 are all gasphase.
IF (M%N_INTERNAL_CFACE_CELLS>0 .OR. M%N_EXTERNAL_CFACE_CELLS>0 .OR. M%N_INTWALL_CFACE_CELLS>0 .OR. &
    M%N_CUTCELL_MESH>0) MESH_USE_FFT = .FALSE.
IF (CC_IBM .AND. MESH_USE_FFT .AND. ALLOCATED(M%CCVAR)) THEN
   IF (ANY(M%CCVAR(0:M%IBP1,0:M%JBP1,0:M%KBP1,CC_CGSC)/=CC_GASPHASE)) MESH_USE_FFT = .FALSE.
ENDIF

! Hybrid FFT + ULMAT: under CC_IBM, pure-OBST meshes with 0 GEOM cut cells and a single
! gas-phase pressure zone can use the fast FFT solver while GEOM meshes use ULMAT
HYBRID_FFT_OK = CC_IBM .AND. FDS_ACCEL_GEOM_HYBRID_FFT_ENABLED() .AND. (.NOT.TUNNEL_PRECONDITIONER) .AND. MESH_USE_FFT

! Test for internal wall cells
IF (M%N_INTERNAL_WALL_CELLS>0 .AND. .NOT.HYBRID_FFT_OK) MESH_USE_FFT = .FALSE.

! Test external wall loop for inhomogeneous boundary types
IF (MESH_USE_FFT .AND. .NOT.HYBRID_FFT_OK) THEN
   ZBTYPE_LAST=NULL_BTYPE
   WALL_LOOP: DO IW=1,M%N_EXTERNAL_WALL_CELLS
      WC=>M%WALL(IW)
      EWC=>M%EXTERNAL_WALL(IW)
      BC=>M%BOUNDARY_COORD(WC%BC_INDEX)
      IOR = BC%IOR
      WALL_BTYPE=NULL_BTYPE
      SELECT CASE(WC%BOUNDARY_TYPE)
         CASE(SOLID_BOUNDARY,MIRROR_BOUNDARY)      ; WALL_BTYPE=NEUMANN_BTYPE
         CASE(OPEN_BOUNDARY,INTERPOLATED_BOUNDARY) ; WALL_BTYPE=DIRICHLET_BTYPE
         CASE(PERIODIC_BOUNDARY)                   ; WALL_BTYPE=PERIODIC_BTYPE
      END SELECT
      IF (ZBTYPE_LAST(IOR)==NULL_BTYPE) THEN
         ZBTYPE_LAST(IOR)=WALL_BTYPE
      ELSEIF (WALL_BTYPE/=ZBTYPE_LAST(IOR)) THEN
         MESH_USE_FFT=.FALSE.
         EXIT WALL_LOOP
      ENDIF

      ! Test for obstructions on an open boundary or mirror set to dirichlet
      IF ( (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .OR. WC%BOUNDARY_TYPE==MIRROR_BOUNDARY) &
         .AND. EWC%PRESSURE_BC_TYPE==DIRICHLET) THEN
         MESH_USE_FFT=.FALSE.
         EXIT WALL_LOOP
      ENDIF

   ENDDO WALL_LOOP
ENDIF

! FFT solver will be used for this mesh, no further setup required
IF (MESH_USE_FFT) THEN
   M%ZONE_MESH(IPZ_GAS_ROOT)%USE_FFT = .TRUE.
   T_USED(5) = T_USED(5) + CURRENT_TIME() - TNOW
   RETURN
ENDIF

M%IPS=0 ! which implies... (see INITIALIZE_POISSON_SOLVER, here we must reallocate PRHS correctly for ULMAT)
ITRN = IBP1
IF (JBAR>1) JTRN = JBP1
IF (JBAR==1) JTRN = 1
KTRN = KBP1

! pressure periodic boundary conditions
IF (FISHPAK_BC(1)==FISHPAK_BC_PERIODIC) ITRN=IBAR
IF (FISHPAK_BC(2)==FISHPAK_BC_PERIODIC) JTRN=JBAR
IF (FISHPAK_BC(3)==FISHPAK_BC_PERIODIC) KTRN=KBAR

IF (ALLOCATED(M%PRHS)) DEALLOCATE(M%PRHS)
IF (ALLOCATED(M%BXS)) DEALLOCATE(M%BXS)
IF (ALLOCATED(M%BXF)) DEALLOCATE(M%BXF)
IF (ALLOCATED(M%BYS)) DEALLOCATE(M%BYS)
IF (ALLOCATED(M%BYF)) DEALLOCATE(M%BYF)
IF (ALLOCATED(M%BZS)) DEALLOCATE(M%BZS)
IF (ALLOCATED(M%BZF)) DEALLOCATE(M%BZF)

ALLOCATE(M%PRHS(ITRN,JTRN,KTRN),STAT=IZERO) ; CALL ChkMemErr('INIT ULMAT','PRHS',IZERO)
IF (JBAR>1 ) JDIM = JBP1
IF (JBAR==1) JDIM = 1
ALLOCATE(M%BXS(JDIM,KBP1),STAT=IZERO) ; CALL ChkMemErr('INIT ULMAT','BXS',IZERO)
ALLOCATE(M%BXF(JDIM,KBP1),STAT=IZERO) ; CALL ChkMemErr('INIT ULMAT','BXF',IZERO)
ALLOCATE(M%BYS(IBP1,KBP1),STAT=IZERO) ; CALL ChkMemErr('INIT ULMAT','BYS',IZERO)
ALLOCATE(M%BYF(IBP1,KBP1),STAT=IZERO) ; CALL ChkMemErr('INIT ULMAT','BYF',IZERO)
ALLOCATE(M%BZS(IBP1,JDIM),STAT=IZERO) ; CALL ChkMemErr('INIT ULMAT','BZS',IZERO)
ALLOCATE(M%BZF(IBP1,JDIM),STAT=IZERO) ; CALL ChkMemErr('INIT ULMAT','BZF',IZERO)

M%PRHS = 0._EB
M%BXS  = 0._EB
M%BXF  = 0._EB
M%BYS  = 0._EB
M%BYF  = 0._EB
M%BZS  = 0._EB
M%BZF  = 0._EB

! If mesh solver is ULMAT, initialize:
! 3. Initialize:
! 3.a Add index per zone in MUNKH array, the test goes by PRESSURE_ZONE(I,J,K), and MUNKH(I,J,K).
!     Similar to GET_MATRIX_INDEXES_H in GLOBMAT_SOLVER. Count number of unknowns ZM%NUNKH.
IF (.NOT.ALLOCATED(M%MUNKH)) ALLOCATE(M%MUNKH(0:IBAR+1,0:JBAR+1,0:KBAR+1))
M%MUNKH=IS_UNDEFINED
CALL POINT_TO_MESH(NM)
ZONE_MESH_LOOP_2: DO IPZ=0,N_ZONE
   ZM=>ZONE_MESH(IPZ)
   IF (ZM%CONNECTED_ZONE_PARENT/=IPZ) CYCLE ZONE_MESH_LOOP_2
   ! Count NCVLH, NUNKH:
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF(ZONE_MESH(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
            IF(CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            IF (CC_IBM) THEN; IF(CCVAR(I,J,K,CC_CGSC)/=CC_GASPHASE) CYCLE; ENDIF
            ZM%NCVLH = ZM%NCVLH + 1
            ZM%NUNKH = ZM%NUNKH + 1
         ENDDO
      ENDDO
   ENDDO
   ZM%NCVLH_CART=ZM%NCVLH
   ZM%NUNKH_CART=ZM%NUNKH
   DO ICC=1,M%N_CUTCELL_MESH
      I = CUT_CELL(ICC)%IJK(IAXIS); J = CUT_CELL(ICC)%IJK(JAXIS); K = CUT_CELL(ICC)%IJK(KAXIS)
      IF(ZONE_MESH(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
      IF(CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
      ZM%NCVLH = ZM%NCVLH + 1
      ZM%NUNKH = ZM%NUNKH + 1
   ENDDO
   IF (ALLOCATED(ZM%MESH_IJK)) DEALLOCATE(ZM%MESH_IJK)
   ALLOCATE(ZM%MESH_IJK(1:3,1:ZM%NCVLH))
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF(ZONE_MESH(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
            IF(CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            IF (CC_IBM) THEN; IF(CCVAR(I,J,K,CC_CGSC)/=CC_GASPHASE) CYCLE; ENDIF
            ZM%ICVL                   = ZM%ICVL + 1
            ZM%MESH_IJK(1:3,ZM%ICVL)  = (/ I, J, K/)
            ZM%IROW                   = ZM%IROW + 1
            MUNKH(I,J,K)              = ZM%IROW
         ENDDO
      ENDDO
   ENDDO
   DO ICC=1,M%N_CUTCELL_MESH
      I = CUT_CELL(ICC)%IJK(IAXIS); J = CUT_CELL(ICC)%IJK(JAXIS); K = CUT_CELL(ICC)%IJK(KAXIS)
      IF(ZONE_MESH(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
      IF(CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
      ZM%ICVL                  = ZM%ICVL + 1
      ZM%MESH_IJK(1:3,ZM%ICVL) = (/ I, J, K/)
      ZM%IROW                                   = ZM%IROW + 1
      CUT_CELL(ICC)%UNKH(1:CUT_CELL(ICC)%NCELL) = ZM%IROW
   ENDDO
ENDDO ZONE_MESH_LOOP_2

! 3.b Build REGFACE_H, RCF_H arrays. These face arrays are defined per mesh and axis and have
!     an integer field PRES_ZONE that provides the pressure zone the face is immersed in.
CALL ULMAT_GET_H_REGFACES(NM)

! Define Pardiso solver control parameters:
CALL ULMAT_DEFINE_IPARM

! Build zone matrix, apply BCs to it and factorize with PARDISO:
CALL POINT_TO_MESH(NM)
ZONE_MESH_LOOP_4: DO IPZ=0,N_ZONE
   ZM=>ZONE_MESH(IPZ)
   IF (ZM%CONNECTED_ZONE_PARENT/=IPZ .OR. ZM%NUNKH<1)  CYCLE ZONE_MESH_LOOP_4

   ! 3.c Per pressure zone (parent) add PRES_ZONE value to REG, RC and cut-faces, etc.
   !     Get nonzeros graph of the Poisson matrix, defined as:
   !    - NNZ_H_MAT(1:NUNKH) Number of nonzeros on per matrix row.
   !    - JD_H_MAT(1:NNZ_STENCIL_H,1:NUNKH) Column location of nonzeros.
   CALL ULMAT_MATRIXGRAPH_H(NM,IPZ) ! Define the Graph of the Matrix for Gasphase cells

   ! 3.d Build discrete Laplace operator matrix H_MAT:
   CALL ULMAT_H_MATRIX(NM,IPZ)

   ! 3.e Make changes to H_MAT due to boundary conditions (i.e. WALL faces with DIRICHLET boundary condition):
   CALL ULMAT_BCS_H_MATRIX(NM,IPZ)

   ! 3.f Pass H_MAT, NNZ_H_MAT, JD_H_MAT to CSR format and set up solver:
   CALL ULMAT_H_MATRIX_SOLVER_SETUP(NM,IPZ)

ENDDO ZONE_MESH_LOOP_4

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW

RETURN
END SUBROUTINE ULMAT_SOLVER_SETUP

! ------------------------------- ULMAT_SOLVER -----------------------------------

SUBROUTINE ULMAT_SOLVER(NM,T,DT)

USE PRES, ONLY : PRESSURE_SOLVER_FFT
USE CC_SCALARS, ONLY : GET_PRES_CFACE_BCS

INTEGER, INTENT(IN) :: NM
REAL(EB),INTENT(IN) :: T,DT

! Local variables
INTEGER :: IPZ
TYPE(ZONE_MESH_TYPE), POINTER :: ZM


IF (FREEZE_VELOCITY .OR. SOLID_PHASE_ONLY) RETURN
CALL POINT_TO_MESH(NM)

! Pressure Boundary conditions due to CFACES change BXS, BXF, BYS, BYF.. in external CFACES, and
IF(CC_IBM) CALL GET_PRES_CFACE_BCS(NM,T,DT)

! Loop over zones within MESH NM and solve the unstructured Poisson problem directly.

ZONE_MESH_LOOP: DO IPZ=0,N_ZONE

   ZM=>ZONE_MESH(IPZ)
   IF (ZM%CONNECTED_ZONE_PARENT/=IPZ) CYCLE ZONE_MESH_LOOP
   IF (ZM%USE_FFT) THEN
      CALL PRESSURE_SOLVER_FFT(NM)
      RETURN
   ELSE
      IF(ZM%NUNKH<1) CYCLE ZONE_MESH_LOOP
      CALL ULMAT_SOLVE_ZONE(NM,IPZ)
   ENDIF

ENDDO ZONE_MESH_LOOP

! STOP_STATUS=USER_STOP ! on testing
END SUBROUTINE ULMAT_SOLVER

SUBROUTINE GET_ULMAT_ACTIVE_ROWS(NM,IPZ,ACTIVE_ROW,GAUGE_ROW)

INTEGER, INTENT(IN) :: NM,IPZ
LOGICAL, ALLOCATABLE, INTENT(OUT) :: ACTIVE_ROW(:)
INTEGER, INTENT(OUT) :: GAUGE_ROW
INTEGER :: I,J,K,ICC,JCC,IROW,NUNKH
TYPE(MESH_TYPE), POINTER :: M

M=>MESHES(NM)
NUNKH=M%ZONE_MESH(IPZ)%NUNKH
ALLOCATE(ACTIVE_ROW(MAX(1,NUNKH))); ACTIVE_ROW=.FALSE.
GAUGE_ROW=0
IF (NUNKH<1) RETURN

! FV agglomeration aliases every member to its canonical pressure row but leaves the legacy
! numbering slots in the local matrix as homogeneous identity rows. Build the unique set of
! rows that is still referenced by physical gas cells so nullspace operations and gauge fixing
! cannot select or repeatedly update a redundant row.
DO K=1,M%KBAR
   DO J=1,M%JBAR
      DO I=1,M%IBAR
         IF (M%ZONE_MESH(M%PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
         IROW=M%MUNKH(I,J,K)
         IF (IROW>=1 .AND. IROW<=NUNKH) ACTIVE_ROW(IROW)=.TRUE.
      ENDDO
   ENDDO
ENDDO
DO ICC=1,M%N_CUTCELL_MESH
   I=M%CUT_CELL(ICC)%IJK(IAXIS); J=M%CUT_CELL(ICC)%IJK(JAXIS); K=M%CUT_CELL(ICC)%IJK(KAXIS)
   IF (M%ZONE_MESH(M%PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
   DO JCC=1,M%CUT_CELL(ICC)%NCELL
      IROW=M%CUT_CELL(ICC)%UNKH(JCC)
      IF (IROW>=1 .AND. IROW<=NUNKH) ACTIVE_ROW(IROW)=.TRUE.
   ENDDO
ENDDO
DO IROW=1,NUNKH
   IF (ACTIVE_ROW(IROW)) GAUGE_ROW=IROW
ENDDO

END SUBROUTINE GET_ULMAT_ACTIVE_ROWS

! -------------------------- ULMAT_SOLVE_ZONE -----------------------------------

SUBROUTINE ULMAT_SOLVE_ZONE(NM,IPZ)

USE COMPLEX_GEOMETRY, ONLY : CC_IDCC,CC_IDRC
USE CC_SCALARS, ONLY : GET_FN_DIVERGENCE_CUTCELL,GET_H_GUARD_CUTCELL,GET_FV_CV_DDDTVOL,GET_CUTCELL_RHOP
USE TYPES, ONLY: CC_FV_TYPE
#ifdef WITH_HYPRE
USE HYPRE_INTERFACE
#endif

INTEGER, INTENT(IN) :: NM, IPZ

! Local Variables:
INTEGER :: NRHS,MAXFCT,MNUM,ERROR,I,J,K,ICC,JCC,IG,IIG,JJG,KKG,IOR,IW,IROW,NCELL,ICFACE,IFACE,JFACE,ICVL,ICV, &
           ILH,JLH,KLH,IRC,GAUGE_ROW,N_ACTIVE,POLY_PRESET_ID,POLY_ITERS,POLY_SPMVS,POLY_ERR
#if defined(WITH_MKL) || defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
LOGICAL :: ACCEL_ULMAT_SOLVED
#endif
#ifdef WITH_HYPRE
INTEGER :: FB_N, FB_NNZ, FB_R, FB_S, FB_E, FB_NC, FB_NC_ARR(1), FB_ROW_ARR(1)
INTEGER, ALLOCATABLE :: FB_RP(:), FB_CI(:)
REAL(EB), ALLOCATABLE :: FB_VAL(:)
LOGICAL :: FB_GOT_CSR
#endif
REAL(EB):: SUM_FH(1:2),MEAN_FH,SUM_XH(1:2),MEAN_XH,SUM_GAUGE(2),SHIFT_H,DIV_FN_VOL,DIV_FN,IDX,AF,VAL,BCV,DHDN, &
           VOL,RHO_CC,KRES_CC,DDDT_INT,POLY_REL
TYPE(ULMAT_ACTIVE_CACHE_TYPE), POINTER :: AC
TYPE(ZONE_MESH_TYPE), POINTER :: ZM
TYPE(CC_FV_TYPE), POINTER :: FV
TYPE (WALL_TYPE),  POINTER :: WC
TYPE (EXTERNAL_WALL_TYPE),  POINTER :: EWC
TYPE (CFACE_TYPE), POINTER :: CFA
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP,RHOP
#ifdef WITH_MKL
INTEGER :: PHASE, PERM(1)
#endif

TNOW=CURRENT_TIME()

! Solve:
NRHS   =  1
MAXFCT =  1
MNUM   =  1
ERROR  =  0 ! initialize error flag

ZM=>ZONE_MESH(IPZ)
FV=>MESHES(NM)%FV

! Build FH(:):
ZM%F_H(:) = 0._EB
! First Source on Cartesian cells:
DO ICVL=1,ZM%NCVLH_CART ! Regular Cartesian cells.
   I=ZM%MESH_IJK(IAXIS,ICVL); J=ZM%MESH_IJK(JAXIS,ICVL); K=ZM%MESH_IJK(KAXIS,ICVL)
   IROW = MUNKH(I,J,K)
   ZM%F_H(IROW) = ZM%F_H(IROW) + PRHS(I,J,K) * ((1._EB-CYL_FCT)*DY(J) + CYL_FCT*RC(I))*DX(I)*DZ(K)
ENDDO
! Then source from cut-cells:
DO ICVL=ZM%NCVLH_CART+1,ZM%NCVLH ! Cut-cells.
   I=ZM%MESH_IJK(IAXIS,ICVL); J=ZM%MESH_IJK(JAXIS,ICVL); K=ZM%MESH_IJK(KAXIS,ICVL)
   ICC=CCVAR(I,J,K,CC_IDCC);  NCELL=CUT_CELL(ICC)%NCELL
   ! Here we add div(F) in the cut-cell and DDDT:
   DIV_FN_VOL = 0._EB
   DO JCC=1,NCELL
      CALL GET_FN_DIVERGENCE_CUTCELL(NM,ICC,JCC,DIV_FN,SUBSTRACT_BAROCLINIC=.FALSE.)
      DIV_FN_VOL = DIV_FN_VOL + DIV_FN*CUT_CELL(ICC)%VOLUME(JCC)
   ENDDO
   ! Add to F_H:
   IROW = CUT_CELL(ICC)%UNKH(1)
   CALL GET_FV_CV_DDDTVOL(NM,ICC,1,DDDT_INT)
   ZM%F_H(IROW) = ZM%F_H(IROW) - (DDDT_INT*SUM(CUT_CELL(ICC)%VOLUME(1:NCELL)) + DIV_FN_VOL)
ENDDO

! Finally Boundary condition corrections to RHS:
! Compute FV in boundary and external CFACEs with DIRICHLET external BCs:
CFACE_LOOP : DO ICFACE=1,N_EXTERNAL_CFACE_CELLS
   CFA => CFACE(ICFACE)
   ! Here case where SOLID and OPEN or interpolated are mixed on a boundary:
   IF( CFA%BOUNDARY_TYPE==NULL_BOUNDARY .OR. CFA%BOUNDARY_TYPE==SOLID_BOUNDARY) CYCLE CFACE_LOOP
   IFACE= CFA%CUT_FACE_IND1
   JFACE= CFA%CUT_FACE_IND2
   WC  => WALL(CUT_FACE(IFACE)%IWC)
   EWC  => EXTERNAL_WALL(CUT_FACE(IFACE)%IWC)
   BC  => BOUNDARY_COORD(WC%BC_INDEX)
   ! DIRICHLET boundaries:
   IF_CFACE_DIRICHLET: IF (EWC%PRESSURE_BC_TYPE==DIRICHLET) THEN
      ! Gasphase cell indexes:
      IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
      IF(ZONE_MESH(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE CFACE_LOOP
      IROW = MUNKH(IIG,JJG,KKG)
      IF (IROW <= 0) THEN
         ICC = CCVAR(IIG,JJG,KKG,CC_IDCC); IF(ICC<1) CYCLE CFACE_LOOP
         ! Note: this only works with single pressure unknown per cartesian cell.
         IROW = CUT_CELL(ICC)%UNKH(1)
      ENDIF
      IOR   = BC%IOR
      ! Define centroid to centroid distance, normal to WC:
      IDX=1._EB/(CUT_FACE(IFACE)%XCENHIGH(ABS(IOR),JFACE)-CUT_FACE(IFACE)%XCENLOW(ABS(IOR),JFACE))
      ! Add to F_H:
      ZM%F_H(IROW) = ZM%F_H(IROW) + (-2._EB*IDX * CFA%AREA * CFA%PRES_BXN)
   ENDIF IF_CFACE_DIRICHLET
ENDDO CFACE_LOOP

! Tunnel Preconditioner, internal wall cells normal to x take Neumann BC = - dH_BAR/dx
IF (TUNNEL_PRECONDITIONER) THEN
   WALL_CELL_LOOP_0 : DO IW=N_EXTERNAL_WALL_CELLS+1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC => WALL(IW)
      IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY .OR. WC%CUT_FACE_INDEX>0) CYCLE WALL_CELL_LOOP_0
      BC  => BOUNDARY_COORD(WC%BC_INDEX);
      IOR = BC%IOR; IF(ABS(IOR)/=1) CYCLE WALL_CELL_LOOP_0 ! Only in x.
      ! Gasphase cell indexes:
      IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
      IF(ZONE_MESH(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE WALL_CELL_LOOP_0
      IROW = MUNKH(IIG,JJG,KKG)
      IF(CC_IBM) THEN
         IF (IROW <= 0) THEN
            ICC = CCVAR(IIG,JJG,KKG,CC_IDCC); IF(ICC<1) CYCLE WALL_CELL_LOOP_0
            ! Note: this only works with single pressure unknown per cartesian cell.
            IROW = CUT_CELL(ICC)%UNKH(1)
         ENDIF
      ENDIF
      SELECT CASE (IOR)
      CASE(-1) ! -IAXIS oriented, high face of IIG cell.
         DHDN = (H_BAR(I_OFFSET(NM)+IIG+1)-H_BAR(I_OFFSET(NM)+IIG))*TP_RDXN(I_OFFSET(NM)+IIG)
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG  )) * DZ(KKG)
         VAL = -DHDN*AF
      CASE( 1) ! +IAXIS oriented, low face of IIG cell.
         DHDN = (H_BAR(I_OFFSET(NM)+IIG)-H_BAR(I_OFFSET(NM)+IIG-1))*TP_RDXN(I_OFFSET(NM)+IIG-1)
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG-1)) * DZ(KKG)
         VAL =  DHDN*AF
      END SELECT
      ! Add to F_H:
      ZM%F_H(IROW) = ZM%F_H(IROW) - VAL
   ENDDO WALL_CELL_LOOP_0
ENDIF

! Finally add External Wall cell BCs:
WALL_CELL_LOOP_1 : DO IW=1,N_EXTERNAL_WALL_CELLS
   WC => WALL(IW)
   EWC => EXTERNAL_WALL(IW)
   ! Drop if NULL or this is a cut-face. Dealt with external CFACE.
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. WC%CUT_FACE_INDEX>0) CYCLE WALL_CELL_LOOP_1
   BC  => BOUNDARY_COORD(WC%BC_INDEX)
   ! Gasphase cell indexes:
   IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG; IOR = BC%IOR
   IF(ZONE_MESH(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE WALL_CELL_LOOP_1
   ! NEUMANN boundaries:
   IF_NEUMANN_1: IF (EWC%PRESSURE_BC_TYPE==NEUMANN) THEN

      IROW = MUNKH(IIG,JJG,KKG)
      IF(CC_IBM) THEN
         IF (IROW <= 0) THEN
            ICC = CCVAR(IIG,JJG,KKG,CC_IDCC); IF(ICC<1) CYCLE WALL_CELL_LOOP_1
            ! Note: this only works with single pressure unknown per cartesian cell.
            IROW = CUT_CELL(ICC)%UNKH(1)
         ENDIF
      ENDIF
      ! Define cell size, normal to WC (undo computational-grid stretching factor HX/HY/HZ on Neumann BCs):
      SELECT CASE (IOR)
      CASE(-1) ! -IAXIS oriented, high face of IIG cell.
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG  )) * DZ(KKG)
         VAL = -(BXF(JJG,KKG)/HX(IBP1))*AF
      CASE( 1) ! +IAXIS oriented, low face of IIG cell.
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG-1)) * DZ(KKG)
         VAL =  (BXS(JJG,KKG)/HX(0))*AF
      CASE(-2) ! -JAXIS oriented, high face of JJG cell.
         AF  =  DX(IIG)*DZ(KKG)
         VAL = -(BYF(IIG,KKG)/HY(JBP1))*AF
      CASE( 2) ! +JAXIS oriented, low face of JJG cell.
         AF  =  DX(IIG)*DZ(KKG)
         VAL =  (BYS(IIG,KKG)/HY(0))*AF
      CASE(-3) ! -KAXIS oriented, high face of KKG cell.
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG)
         VAL = -(BZF(IIG,JJG)/HZ(KBP1))*AF
      CASE( 3) ! +KAXIS oriented, low face of KKG cell.
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG)
         VAL =  (BZS(IIG,JJG)/HZ(0))*AF
      END SELECT
      ! Add to F_H:
      ZM%F_H(IROW) = ZM%F_H(IROW) + VAL
   ENDIF IF_NEUMANN_1

   ! DIRICHLET boundaries:
   IF_DIRICHLET_1: IF (EWC%PRESSURE_BC_TYPE==DIRICHLET) THEN
      ! Here case where SOLID and OPEN or interpolated are mixed on a boundary:
      IF( WC%BOUNDARY_TYPE==SOLID_BOUNDARY .OR. WC%BOUNDARY_TYPE==MIRROR_BOUNDARY) CYCLE WALL_CELL_LOOP_1
      IROW = MUNKH(IIG,JJG,KKG)
      IF(CC_IBM) THEN
         IF (IROW <= 0) THEN
            ICC = CCVAR(IIG,JJG,KKG,CC_IDCC); IF(ICC<1) CYCLE WALL_CELL_LOOP_1
            ! Note: this only works with single pressure unknown per cartesian cell.
            IROW = CUT_CELL(ICC)%UNKH(1)
         ENDIF
      ENDIF
      ! Define cell size, normal to WC:
      ILH    = 0; JLH = 0; KLH = 0
      SELECT CASE (IOR)
      CASE(-1) ! -IAXIS oriented, high face of IIG cell.
         IDX = RDXN(IIG+ILH); BCV = BXF(JJG,KKG)
         AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG  )) * DZ(KKG)
      CASE( 1) ! +IAXIS oriented, low face of IIG cell.
         ILH = -1; IDX = RDXN(IIG+ILH); BCV = BXS(JJG,KKG)
         AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG-1)) * DZ(KKG)
      CASE(-2) ! -JAXIS oriented, high face of JJG cell.
         IDX = RDYN(JJG+JLH); BCV = BYF(IIG,KKG)
         AF  = DX(IIG)*DZ(KKG)
      CASE( 2) ! +JAXIS oriented, low face of JJG cell.
         JLH = -1; IDX = RDYN(JJG+JLH); BCV = BYS(IIG,KKG)
         AF  = DX(IIG)*DZ(KKG)
      CASE(-3) ! -KAXIS oriented, high face of KKG cell.
         IDX = RDZN(KKG+KLH); BCV = BZF(IIG,JJG)
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG)
      CASE( 3) ! +KAXIS oriented, low face of KKG cell.
         KLH = -1; IDX = RDZN(KKG+KLH); BCV = BZS(IIG,JJG)
         AF  =  ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG)
      END SELECT
      ! Address case of RC face in the boundary:
      IF (CC_IBM) THEN
         IRC = FCVAR(IIG+ILH,JJG+JLH,KKG+KLH,CC_IDRC,ABS(BC%IOR))
         IF(IRC > 0) IDX = 1._EB / ( RC_FACE(IRC)%XCEN(ABS(BC%IOR),HIGH_IND) - RC_FACE(IRC)%XCEN(ABS(BC%IOR),LOW_IND) )
      ENDIF
      ! Add to F_H:
      ZM%F_H(IROW) = ZM%F_H(IROW) + (-2._EB*IDX*AF*BCV)
   ENDIF IF_DIRICHLET_1
ENDDO WALL_CELL_LOOP_1

! For indefinite matrices substract mean of source F_H (using cached active-row mask and gauge row):
GAUGE_ROW = 0
N_ACTIVE  = 0
AC => NULL()
H_INDEFINITE_IF_1 : IF (ZM%MTYPE==SYMM_INDEFINITE ) THEN
   AC => ULMAT_ACTIVE_CACHE(IPZ,NM)
   IF (.NOT.AC%VALID) THEN
      CALL GET_ULMAT_ACTIVE_ROWS(NM,IPZ,AC%ACTIVE_ROW,AC%GAUGE_ROW)
      AC%N_ACTIVE = COUNT(AC%ACTIVE_ROW)
      AC%VALID    = .TRUE.
   ENDIF
   GAUGE_ROW = AC%GAUGE_ROW
   N_ACTIVE  = AC%N_ACTIVE
   SUM_FH(1)=SUM(ZM%F_H,MASK=AC%ACTIVE_ROW)
   SUM_FH(2)=REAL(N_ACTIVE,EB)
   MEAN_FH=SUM_FH(1)/(SUM_FH(2)+TWENTY_EPSILON_EB)
   ! IF (MY_RANK==0) WRITE(LU_ERR,*) PREDICTOR,'INDEFINITE POISSON MATRIX, IPZ, MEAN(RHS), SUM(RHS)=',&
   !                                 IPZ,MEAN_FH,SUM_FH(1:2)
   WHERE(AC%ACTIVE_ROW) ZM%F_H=ZM%F_H-MEAN_FH
ENDIF H_INDEFINITE_IF_1

! Solve the system...

LIBRARY_SELECT: SELECT CASE(ULMAT_SOLVER_LIBRARY)
CASE(MKL_PARDISO_FLAG) LIBRARY_SELECT
#ifdef WITH_MKL
   ACCEL_ULMAT_SOLVED = FDS_ACCEL_CPU_GEOM_ULMAT_SOLVE(NM, IPZ, ZM%NUNKH, ZM%F_H, ZM%X_H)
   IF (.NOT.ACCEL_ULMAT_SOLVED) THEN
      IF (ZM%MTYPE==SYMM_POSITIVE_DEFINITE) THEN
         IPARM(11) = 0
         IPARM(13) = 0
         IPARM(24) = 1
      ELSE
         IPARM(11) = 1
         IPARM(13) = 1
         IPARM(24) = 0
      ENDIF
      IF (.NOT.ALLOCATED(ZM%PT_H)) THEN
         CALL FDS_ACCEL_CPU_GEOM_ULMAT_FREE(NM, IPZ)
         ALLOCATE(ZM%PT_H(64))
         DO I=1,64
            ZM%PT_H(I)%DUMMY = 0
         ENDDO
         PHASE = 11
         CALL PARDISO(ZM%PT_H, MAXFCT, MNUM, ZM%MTYPE, PHASE, ZM%NUNKH, &
                      ZM%A_H, ZM%IA_H, ZM%JA_H, PERM, NRHS, IPARM, MSGLVL, ZM%F_H, ZM%X_H, ERROR)
         PHASE = 22
         CALL PARDISO(ZM%PT_H, MAXFCT, MNUM, ZM%MTYPE, PHASE, ZM%NUNKH, &
                      ZM%A_H, ZM%IA_H, ZM%JA_H, PERM, NRHS, IPARM, MSGLVL, ZM%F_H, ZM%X_H, ERROR)
      ENDIF
      !.. Back substitution and iterative refinement
      PHASE    = 33 ! only solving
      CALL PARDISO(ZM%PT_H, MAXFCT, MNUM, ZM%MTYPE, PHASE, ZM%NUNKH, &
                   ZM%A_H, ZM%IA_H, ZM%JA_H, PERM, NRHS, IPARM, MSGLVL, ZM%F_H, ZM%X_H, ERROR)
      IF (ERROR /= 0) WRITE(0,*) 'ULMAT_SOLVER: The following ERROR was detected: ', ERROR
   ENDIF
#endif
CASE(HYPRE_FLAG) LIBRARY_SELECT
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
   IF (ZM%MTYPE==SYMM_INDEFINITE .AND. GAUGE_ROW>0) ZM%F_H(GAUGE_ROW)=0._EB
   ACCEL_ULMAT_SOLVED = APPLE_GEOM_ULMAT_SOLVE(NM, IPZ, ZM%NUNKH, ZM%F_H, ZM%X_H)
   IF (.NOT.ACCEL_ULMAT_SOLVED) THEN
      ACCEL_ULMAT_SOLVED = FDS_ACCEL_CPU_GEOM_ULMAT_SOLVE(NM, IPZ, ZM%NUNKH, ZM%F_H, ZM%X_H)
   ENDIF
   IF (.NOT.ACCEL_ULMAT_SOLVED) THEN
#ifdef WITH_HYPRE
      IF (.NOT.ALLOCATED(ZM%HYPRE_ZM%INDICES)) THEN
         FB_GOT_CSR = FDS_ACCEL_CPU_GEOM_ULMAT_GET_CSR(NM, IPZ, FB_N, FB_NNZ, FB_RP, FB_CI, FB_VAL)
         IF (FB_GOT_CSR) THEN
            CALL FDS_ACCEL_CPU_GEOM_ULMAT_FREE(NM, IPZ)
         ELSE
            FB_GOT_CSR = APPLE_GEOM_ULMAT_GET_CSR(NM, IPZ, FB_N, FB_NNZ, FB_RP, FB_CI, FB_VAL)
            IF (FB_GOT_CSR) CALL APPLE_GEOM_ULMAT_FREE(NM, IPZ)
         ENDIF
         IF (FB_GOT_CSR) THEN
            ALLOCATE( ZM%HYPRE_ZM%INDICES(ZM%NUNKH) )
            CALL HYPRE_IJMATRIXCREATE(MPI_COMM_SELF,0,ZM%NUNKH-1,0,ZM%NUNKH-1,ZM%HYPRE_ZM%A_H,HYPRE_IERR)
            CALL HYPRE_IJMATRIXSETOBJECTTYPE(ZM%HYPRE_ZM%A_H,HYPRE_PARCSR,HYPRE_IERR)
            CALL HYPRE_IJMATRIXINITIALIZE(ZM%HYPRE_ZM%A_H,HYPRE_IERR)
            DO FB_R=1,ZM%NUNKH
               ZM%HYPRE_ZM%INDICES(FB_R)=FB_R-1
               FB_S = FB_RP(FB_R) + 1
               FB_E = FB_RP(FB_R + 1)
               FB_NC = FB_E - FB_S + 1
               IF (FB_NC > 0) THEN
                  FB_NC_ARR(1)  = FB_NC
                  FB_ROW_ARR(1) = ZM%HYPRE_ZM%INDICES(FB_R)
                  CALL HYPRE_IJMATRIXSETVALUES(ZM%HYPRE_ZM%A_H, 1, FB_NC_ARR, FB_ROW_ARR, &
                                               FB_CI(FB_S:FB_E), FB_VAL(FB_S:FB_E), HYPRE_IERR)
               ENDIF
            ENDDO
            DEALLOCATE(FB_RP, FB_CI, FB_VAL)
            CALL HYPRE_IJMATRIXASSEMBLE(ZM%HYPRE_ZM%A_H, HYPRE_IERR)
            CALL HYPRE_IJMATRIXGETOBJECT(ZM%HYPRE_ZM%A_H, ZM%HYPRE_ZM%PARCSR_A_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORCREATE(MPI_COMM_SELF, 0, ZM%NUNKH-1, ZM%HYPRE_ZM%F_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORSETOBJECTTYPE(ZM%HYPRE_ZM%F_H, HYPRE_PARCSR, HYPRE_IERR)
            CALL HYPRE_IJVECTORINITIALIZE(ZM%HYPRE_ZM%F_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORCREATE(MPI_COMM_SELF, 0, ZM%NUNKH-1, ZM%HYPRE_ZM%X_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORSETOBJECTTYPE(ZM%HYPRE_ZM%X_H, HYPRE_PARCSR, HYPRE_IERR)
            CALL HYPRE_IJVECTORINITIALIZE(ZM%HYPRE_ZM%X_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORSETVALUES(ZM%HYPRE_ZM%F_H, ZM%NUNKH, ZM%HYPRE_ZM%INDICES, ZM%F_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORSETVALUES(ZM%HYPRE_ZM%X_H, ZM%NUNKH, ZM%HYPRE_ZM%INDICES, ZM%X_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORASSEMBLE(ZM%HYPRE_ZM%F_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORASSEMBLE(ZM%HYPRE_ZM%X_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORGETOBJECT(ZM%HYPRE_ZM%F_H, ZM%HYPRE_ZM%PAR_F_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORGETOBJECT(ZM%HYPRE_ZM%X_H, ZM%HYPRE_ZM%PAR_X_H, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGCREATE(MPI_COMM_SELF, ZM%HYPRE_ZM%SOLVER, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSETMAXITER(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_MAXIT, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSETTOL(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_TOL, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSETTWONORM(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_SETTWONORM, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSETPRINTLEVEL(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_SETPRINTLEVEL, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSETLOGGING(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_SETLOGGING, HYPRE_IERR)
            CALL HYPRE_BOOMERAMGCREATE(ZM%HYPRE_ZM%PRECOND, HYPRE_IERR)
            CALL HYPRE_BOOMERAMGSETPRINTLEVEL(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_SETPRINTLEVEL, HYPRE_IERR)
            CALL HYPRE_BOOMERAMGSETCOARSENTYPE(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_COARSENINGTYPE_ACTIVE, HYPRE_IERR)
            CALL HYPRE_BOOMERAMGSETRELAXTYPE(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_SETRELAXTYPE_ACTIVE, HYPRE_IERR)
            CALL HYPRE_BOOMERAMGSETNUMSWEEPS(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_NUMSWEEPS, HYPRE_IERR)
            CALL HYPRE_BOOMERAMGSETTOL(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_TOL, HYPRE_IERR)
            CALL HYPRE_BOOMERAMGSETMAXITER(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_MAXITER, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSETPRECOND(ZM%HYPRE_ZM%SOLVER, HYPRE_PRECOND_ID, ZM%HYPRE_ZM%PRECOND, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSETUP(ZM%HYPRE_ZM%SOLVER, ZM%HYPRE_ZM%PARCSR_A_H, &
                                      ZM%HYPRE_ZM%PAR_F_H, ZM%HYPRE_ZM%PAR_X_H, HYPRE_IERR)
         ENDIF
      ENDIF
      IF (.NOT.ALLOCATED(ZM%HYPRE_ZM%INDICES)) THEN
         WRITE(LU_ERR,'(A,2I6)') 'ERROR(ULMAT): Accelerated pressure solver failed to converge for mesh/zone ',NM,IPZ
         ZM%X_H = 0._EB
         STOP_STATUS = USER_STOP
      ELSE
         CALL HYPRE_IJVECTORSETVALUES(ZM%HYPRE_ZM%F_H, ZM%NUNKH, ZM%HYPRE_ZM%INDICES, ZM%F_H, HYPRE_IERR)
         CALL HYPRE_IJVECTORASSEMBLE(ZM%HYPRE_ZM%F_H, HYPRE_IERR)
         CALL HYPRE_PARCSRPCGSOLVE(ZM%HYPRE_ZM%SOLVER, ZM%HYPRE_ZM%PARCSR_A_H, ZM%HYPRE_ZM%PAR_F_H, ZM%HYPRE_ZM%PAR_X_H, HYPRE_IERR)
         IF (CHECK_POISSON .AND. HYPRE_SOLVER_SETPRINTLEVEL>0) THEN
            CALL HYPRE_PARCSRPCGGETNUMITERATIONS(ZM%HYPRE_ZM%SOLVER, ZM%HYPRE_ZM%NUM_ITERATIONS, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGGETFINALRELATIVE(ZM%HYPRE_ZM%SOLVER, ZM%HYPRE_ZM%FINAL_RES_NORM, HYPRE_IERR)
         ENDIF
         CALL HYPRE_IJVECTORGETVALUES(ZM%HYPRE_ZM%X_H, ZM%NUNKH, ZM%HYPRE_ZM%INDICES, ZM%X_H, HYPRE_IERR)
      ENDIF
#else
      WRITE(LU_ERR,'(A,2I6)') 'ERROR(ULMAT): Accelerated pressure solver failed to converge for mesh/zone ',NM,IPZ
      ZM%X_H = 0._EB
      STOP_STATUS = USER_STOP
#endif
   ENDIF
#endif
CASE(POLY_PCG_FLAG) LIBRARY_SELECT
   POLY_PRESET_ID = POLY_PRESET_FROM_DEG_LOC(POLY_DEGREE)
   IF (ZM%MTYPE==SYMM_INDEFINITE .AND. ALLOCATED(ZM%POLY_ACTIVE_ROW)) THEN
      CALL POLY_DIST_CSR_SOLVE(ZM%POLY_CSR,POLY_PRESET_ID,ZM%F_H(1:ZM%NUNKH),ZM%X_H(1:ZM%NUNKH), &
                               POLY_TOL,POLY_MAXIT,.TRUE.,.FALSE.,POLY_ITERS,POLY_SPMVS,POLY_REL,POLY_ERR, &
                               ACTIVE_MASK=ZM%POLY_ACTIVE_ROW(1:ZM%NUNKH),N_ACTIVE_GLOBAL=ZM%POLY_N_ACTIVE)
   ELSE
      CALL POLY_DIST_CSR_SOLVE(ZM%POLY_CSR,POLY_PRESET_ID,ZM%F_H(1:ZM%NUNKH),ZM%X_H(1:ZM%NUNKH), &
                               POLY_TOL,POLY_MAXIT,(ZM%MTYPE==SYMM_INDEFINITE),.FALSE., &
                               POLY_ITERS,POLY_SPMVS,POLY_REL,POLY_ERR)
   ENDIF
   IF (POLY_ERR<0 .AND. MY_RANK==0) WRITE(LU_ERR,'(A,3I6)') 'ULMAT_SOLVE_ZONE POLY_PCG error: ',NM,IPZ,POLY_ERR
END SELECT LIBRARY_SELECT

! For indefinite matrices, substract mean of solution X_H:
H_INDEFINITE_IF_2 : IF (ZM%MTYPE==SYMM_INDEFINITE ) THEN
   SUM_XH(1)=SUM(ZM%X_H,MASK=AC%ACTIVE_ROW)
   SUM_XH(2)=REAL(N_ACTIVE,EB)
   MEAN_XH=SUM_XH(1)/(SUM_XH(2)+TWENTY_EPSILON_EB)
   ! IF (MY_RANK==0) WRITE(LU_ERR,*) PREDICTOR,'INDEFINITE POISSON MATRIX, IPZ, MEAN(H),SUM(H)=',&
   !                                 IPZ,MEAN_XH,SUM_XH(1:2)
   WHERE(AC%ACTIVE_ROW) ZM%X_H=ZM%X_H-MEAN_XH
ENDIF H_INDEFINITE_IF_2

IF (ZM%MTYPE==SYMM_INDEFINITE) THEN
   SUM_GAUGE = 0._EB
   IF (PREDICTOR) THEN
      RHOP => RHO
   ELSE
      RHOP => RHOS
   ENDIF
   DO ICVL=1,ZM%NCVLH_CART
      I=ZM%MESH_IJK(IAXIS,ICVL); J=ZM%MESH_IJK(JAXIS,ICVL); K=ZM%MESH_IJK(KAXIS,ICVL)
      VOL = ((1._EB-CYL_FCT)*DY(J) + CYL_FCT*RC(I))*DX(I)*DZ(K)
      SUM_GAUGE(1) = SUM_GAUGE(1) + VOL*RHOP(I,J,K)*(KRES(I,J,K)+ZM%X_H(MUNKH(I,J,K)))
      SUM_GAUGE(2) = SUM_GAUGE(2) + VOL*RHOP(I,J,K)
   ENDDO
   DO ICVL=ZM%NCVLH_CART+1,ZM%NCVLH
      I=ZM%MESH_IJK(IAXIS,ICVL); J=ZM%MESH_IJK(JAXIS,ICVL); K=ZM%MESH_IJK(KAXIS,ICVL)
      ICC=CCVAR(I,J,K,CC_IDCC)
      DO JCC=1,CUT_CELL(ICC)%NCELL
         RHO_CC = GET_CUTCELL_RHOP(NM,ICC,JCC,MERGE(1._EB,0._EB,PREDICTOR))
         VOL = CUT_CELL(ICC)%VOLUME(JCC)
         ICV = CUT_CELL(ICC)%IG(JCC); KRES_CC = 0._EB
         IF (ICV>=1) KRES_CC = FV%CV%KRES(ICV)
         SUM_GAUGE(1) = SUM_GAUGE(1) + VOL*RHO_CC*(KRES_CC+ZM%X_H(CUT_CELL(ICC)%UNKH(1)))
         SUM_GAUGE(2) = SUM_GAUGE(2) + VOL*RHO_CC
      ENDDO
   ENDDO
   SHIFT_H = SUM_GAUGE(1)/(SUM_GAUGE(2)+TWENTY_EPSILON_EB)
   WHERE(AC%ACTIVE_ROW) ZM%X_H=ZM%X_H-SHIFT_H
ENDIF

! WRITE(LU_ERR,*) 'SUM_XH=',SUM(ZM%X_H),SUM(ZM%A_H(1:ZM%IA_H(ZM%NUNKH+1)))

! Dump result back to mesh containers:
IF (PREDICTOR) THEN
   HP => H
ELSE
   HP => HS
ENDIF

! First Source on Cartesian cells with CC_UNKH > 0:
DO IROW=1,ZM%NUNKH_CART ! Regular Cartesian cells.
   I=ZM%MESH_IJK(IAXIS,IROW); J=ZM%MESH_IJK(JAXIS,IROW); K=ZM%MESH_IJK(KAXIS,IROW)
   HP(I,J,K) = -ZM%X_H(MUNKH(I,J,K))
ENDDO
DO ICVL=ZM%NCVLH_CART+1,ZM%NCVLH
   I=ZM%MESH_IJK(IAXIS,ICVL); J=ZM%MESH_IJK(JAXIS,ICVL); K=ZM%MESH_IJK(KAXIS,ICVL)
   ICC=CCVAR(I,J,K,CC_IDCC)
   DO JCC=1,CUT_CELL(ICC)%NCELL
      IG=CUT_CELL(ICC)%IG(JCC)
      IF (IG<1) CYCLE
      IF (PREDICTOR) THEN; FV%CV%H(IG)=-ZM%X_H(CUT_CELL(ICC)%UNKH(1))
      ELSE; FV%CV%HS(IG)=-ZM%X_H(CUT_CELL(ICC)%UNKH(1)); ENDIF
   ENDDO
   HP(I,J,K)=-ZM%X_H(CUT_CELL(ICC)%UNKH(1))
ENDDO

IF (TUNNEL_PRECONDITIONER) THEN
   DO I=1,IBAR
      HP(I,1:JBAR,1:KBAR) = HP(I,1:JBAR,1:KBAR) + H_BAR(I_OFFSET(NM)+I)  ! H = H' + H_bar
   ENDDO
   BXS = BXS + BXS_BAR  ! b = b' + b_bar
   BXF = BXF + BXF_BAR  ! b = b' + b_bar
ENDIF

! Fill external boundary conditions for Mesh, if necessary:
WALL_CELL_LOOP_2 : DO IW=1,N_EXTERNAL_WALL_CELLS
   WC => WALL(IW)
   EWC => EXTERNAL_WALL(IW)
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   ! Gasphase cell indexes:
   IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG; IOR = BC%IOR
   IF (ZONE_MESH(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE WALL_CELL_LOOP_2
   ! NEUMANN boundaries:
   IF_NEUMANN_2 : IF (EWC%PRESSURE_BC_TYPE==NEUMANN) THEN
      I   = BC%II;  J   = BC%JJ;  K   = BC%KK
      ! Define cell size, normal to WC (BXS..BZF are scaled by HX/HY/HZ = DXN/DXI):
      SELECT CASE (IOR)
         CASE(-1) ! -IAXIS oriented, high face of IIG cell.
            HP(I,J,K) = HP(IIG,JJG,KKG) + DXI*BXF(J,K)
         CASE( 1) ! +IAXIS oriented, low face of IIG cell.
            HP(I,J,K) = HP(IIG,JJG,KKG) - DXI*BXS(J,K)
         CASE(-2) ! -JAXIS oriented, high face of JJG cell.
            HP(I,J,K) = HP(IIG,JJG,KKG) + DETA*BYF(I,K)
         CASE( 2) ! +JAXIS oriented, low face of JJG cell.
            HP(I,J,K) = HP(IIG,JJG,KKG) - DETA*BYS(I,K)
         CASE(-3) ! -KAXIS oriented, high face of KKG cell.
            HP(I,J,K) = HP(IIG,JJG,KKG) + DZETA*BZF(I,J)
         CASE( 3) ! +KAXIS oriented, low face of KKG cell.
            HP(I,J,K) = HP(IIG,JJG,KKG) - DZETA*BZS(I,J)
      END SELECT
   ENDIF IF_NEUMANN_2

   ! DIRICHLET boundaries:
   IF_DIRICHLET_2 : IF (EWC%PRESSURE_BC_TYPE==DIRICHLET) THEN
      I   = BC%II;  J   = BC%JJ;  K   = BC%KK
      ! Define cell size, normal to WC:
      IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .OR. WC%BOUNDARY_TYPE==MIRROR_BOUNDARY) THEN
         SELECT CASE (IOR) ! Set Homogeneous Neumann in external SOLID_BOUNDARY.
            CASE(-1) ! -IAXIS oriented, high face of IIG cell.
               HP(I,J,K) =HP(IIG,JJG,KKG)
            CASE( 1) ! +IAXIS oriented, low face of IIG cell.
               HP(I,J,K) =HP(IIG,JJG,KKG)
            CASE(-2) ! -JAXIS oriented, high face of JJG cell.
               HP(I,J,K) =HP(IIG,JJG,KKG)
            CASE( 2) ! +JAXIS oriented, low face of JJG cell.
               HP(I,J,K) =HP(IIG,JJG,KKG)
            CASE(-3) ! -KAXIS oriented, high face of KKG cell.
               HP(I,J,K) =HP(IIG,JJG,KKG)
            CASE( 3) ! +KAXIS oriented, low face of KKG cell.
               HP(I,J,K) =HP(IIG,JJG,KKG)
         END SELECT
      ELSE
         SELECT CASE (IOR)
            CASE(-1) ! -IAXIS oriented, high face of IIG cell.
               HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BXF(J,K)
            CASE( 1) ! +IAXIS oriented, low face of IIG cell.
               HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BXS(J,K)
            CASE(-2) ! -JAXIS oriented, high face of JJG cell.
               HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BYF(I,K)
            CASE( 2) ! +JAXIS oriented, low face of JJG cell.
               HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BYS(I,K)
            CASE(-3) ! -KAXIS oriented, high face of KKG cell.
               HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BZF(I,J)
            CASE( 3) ! +KAXIS oriented, low face of KKG cell.
               HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BZS(I,J)
         END SELECT
      ENDIF
   ENDIF IF_DIRICHLET_2
ENDDO WALL_CELL_LOOP_2

IF(CC_IBM) CALL GET_H_GUARD_CUTCELL(NM,HP)

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW

RETURN
END SUBROUTINE ULMAT_SOLVE_ZONE

! -------------------------ULMAT_GET_H_REGFACES ---------------------------------

SUBROUTINE ULMAT_GET_H_REGFACES(NM)

USE CC_SCALARS, ONLY : GET_RCFACES_H

INTEGER, INTENT(IN) :: NM

! Local Variables:
INTEGER :: ILO,IHI,JLO,JHI,KLO,KHI
INTEGER :: I,J,K,II,IREG,X1AXIS
INTEGER, ALLOCATABLE, DIMENSION(:,:) :: IJKBUFFER
INTEGER :: IW, IIG, JJG, KKG, IOR
LOGICAL, ALLOCATABLE, DIMENSION(:,:,:,:) :: LOG_INTWC
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(MESH_TYPE), POINTER :: M
TYPE(ZONE_MESH_TYPE), POINTER :: ZM1,ZM2

M=>MESHES(NM)

! 1. Regular GASPHASE faces connected to Gasphase cells:
IF (ALLOCATED(IJKBUFFER)) DEALLOCATE(IJKBUFFER)
ALLOCATE(IJKBUFFER(IAXIS:KAXIS,1:(IBAR+1)*(JBAR+1)*(KBAR+1)))

! Check internal SOLID_BOUNDARY faces:
IF (ALLOCATED(LOG_INTWC)) DEALLOCATE(LOG_INTWC)
ALLOCATE(LOG_INTWC(0:IBAR,0:JBAR,0:KBAR,IAXIS:KAXIS)); LOG_INTWC(:,:,:,:) = .FALSE.
WALL_LOOP_1 : DO IW=N_EXTERNAL_WALL_CELLS+1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   IIG = BC%IIG
   JJG = BC%JJG
   KKG = BC%KKG
   IOR = BC%IOR
   SELECT CASE(IOR)
   CASE( 1); LOG_INTWC(IIG-1,JJG  ,KKG  ,IAXIS) = .TRUE.
   CASE(-1); LOG_INTWC(IIG  ,JJG  ,KKG  ,IAXIS) = .TRUE.
   CASE( 2); LOG_INTWC(IIG  ,JJG-1,KKG  ,JAXIS) = .TRUE.
   CASE(-2); LOG_INTWC(IIG  ,JJG  ,KKG  ,JAXIS) = .TRUE.
   CASE( 3); LOG_INTWC(IIG  ,JJG  ,KKG-1,KAXIS) = .TRUE.
   CASE(-3); LOG_INTWC(IIG  ,JJG  ,KKG  ,KAXIS) = .TRUE.
   END SELECT
ENDDO WALL_LOOP_1

! Regular faces in axis = IAXIS : External boundary faces not counted.
X1AXIS = IAXIS
ILO = 1; IHI = IBAR-1
JLO = 1; JHI = JBAR
KLO = 1; KHI = KBAR
! First count for allocation:
IREG = 0
DO K=KLO,KHI
   DO J=JLO,JHI
      DO I=ILO,IHI
         IF (LOG_INTWC(I,J,K,X1AXIS))   CYCLE ! Wall cell in X face.
         ZM1=>M%ZONE_MESH(PRESSURE_ZONE(I,J,K))
         ZM2=>M%ZONE_MESH(PRESSURE_ZONE(I+1,J,K))
         IF ( ZM1%CONNECTED_ZONE_PARENT /= ZM2%CONNECTED_ZONE_PARENT ) CYCLE ! Solid face in X face.
         IF (MUNKH(I  ,J,K) <= 0) CYCLE ! No UNKH defined at low cell.
         IF (MUNKH(I+1,J,K) <= 0) CYCLE ! No UNKH defined at high cell.
         IREG = IREG + 1
         IJKBUFFER(IAXIS:KAXIS,IREG) = (/ I, J, K /)
      ENDDO
   ENDDO
ENDDO
M%NREGFACE_H(X1AXIS) = IREG
NULLIFY(REGFACE_IAXIS_H) ! Nullify pointer to mesh variable M%REGFACE_IAXIS_H, we are about to allocate it.
IF(ALLOCATED(M%REGFACE_IAXIS_H)) DEALLOCATE(M%REGFACE_IAXIS_H)
ALLOCATE(M%REGFACE_IAXIS_H(IREG))
DO II=1,IREG
   M%REGFACE_IAXIS_H(II)%IJK(IAXIS:KAXIS) = IJKBUFFER(IAXIS:KAXIS,II)
ENDDO

! Regular faces in axis = JAXIS : External boundary faces not counted.
X1AXIS = JAXIS
ILO = 1; IHI = IBAR
JLO = 1; JHI = JBAR-1
KLO = 1; KHI = KBAR
! First count for allocation:
IREG = 0
DO K=KLO,KHI
   DO J=JLO,JHI
      DO I=ILO,IHI
         IF (LOG_INTWC(I,J,K,X1AXIS)) CYCLE
         ZM1=>M%ZONE_MESH(PRESSURE_ZONE(I,J,K))
         ZM2=>M%ZONE_MESH(PRESSURE_ZONE(I,J+1,K))
         IF ( ZM1%CONNECTED_ZONE_PARENT /= ZM2%CONNECTED_ZONE_PARENT ) CYCLE ! Solid face in Y face.
         IF (MUNKH(I,J  ,K) <= 0) CYCLE
         IF (MUNKH(I,J+1,K) <= 0) CYCLE
         IREG = IREG + 1
         IJKBUFFER(IAXIS:KAXIS,IREG) = (/ I, J, K /)
      ENDDO
   ENDDO
ENDDO
M%NREGFACE_H(X1AXIS) = IREG
NULLIFY(REGFACE_JAXIS_H) ! Nullify pointer to mesh variable M%REGFACE_JAXIS_H, we are about to allocate it.
IF(ALLOCATED(M%REGFACE_JAXIS_H)) DEALLOCATE(M%REGFACE_JAXIS_H)
ALLOCATE(M%REGFACE_JAXIS_H(IREG))
DO II=1,IREG
   M%REGFACE_JAXIS_H(II)%IJK(IAXIS:KAXIS) = IJKBUFFER(IAXIS:KAXIS,II)
ENDDO

! Regular faces in axis = KAXIS : External boundary faces not counted.
X1AXIS = KAXIS
ILO = 1; IHI = IBAR
JLO = 1; JHI = JBAR
KLO = 1; KHI = KBAR-1
! Loop on Cartesian cells, define cut cells and solid cells CGSC:
! First count for allocation:
IREG = 0
DO K=KLO,KHI
   DO J=JLO,JHI
      DO I=ILO,IHI
         IF (LOG_INTWC(I,J,K,X1AXIS))        CYCLE
         ZM1=>M%ZONE_MESH(PRESSURE_ZONE(I,J,K))
         ZM2=>M%ZONE_MESH(PRESSURE_ZONE(I,J,K+1))
         IF ( ZM1%CONNECTED_ZONE_PARENT /= ZM2%CONNECTED_ZONE_PARENT ) CYCLE ! Solid face in Z face.
         IF (MUNKH(I,J,K  ) <= 0) CYCLE
         IF (MUNKH(I,J,K+1) <= 0) CYCLE
         IREG = IREG + 1
         IJKBUFFER(IAXIS:KAXIS,IREG) = (/ I, J, K /)
      ENDDO
   ENDDO
ENDDO
M%NREGFACE_H(X1AXIS) = IREG
NULLIFY(REGFACE_KAXIS_H) ! Nullify pointer to mesh variable M%REGFACE_KAXIS_H, we are about to allocate it.
IF(ALLOCATED(M%REGFACE_KAXIS_H)) DEALLOCATE(M%REGFACE_KAXIS_H)
ALLOCATE(M%REGFACE_KAXIS_H(IREG))
DO II=1,IREG
   M%REGFACE_KAXIS_H(II)%IJK(IAXIS:KAXIS) = IJKBUFFER(IAXIS:KAXIS,II)
ENDDO

! 2. Lists of Regular Gasphase faces, connected to one regular gasphase and one cut-cell:
IF (CC_IBM) CALL GET_RCFACES_H(NM)

DEALLOCATE(IJKBUFFER,LOG_INTWC)

END SUBROUTINE ULMAT_GET_H_REGFACES

! ------------------------- ULMAT_MATRIXGRAPH_H ---------------------------------

SUBROUTINE ULMAT_MATRIXGRAPH_H(NM,IPZ)
USE CC_SCALARS, ONLY : FACE_SIDE_UNKH

USE COMPLEX_GEOMETRY, ONLY : CC_GASPHASE,CC_IDCC
USE CC_SCALARS, ONLY : GET_CC_MATRIXGRAPH_H

INTEGER, INTENT(IN) :: NM,IPZ

! Local Variables:
INTEGER :: X1AXIS,IFACE,I,J,K,ICF,IND(LOW_IND:HIGH_IND)
INTEGER :: LOCROW,LOCROW_1,LOCROW_2,IIND,NII,ILOC,NUNKH,IROW,ICC
INTEGER :: NREG,IIM,JJM,KKM,IIP,JJP,KKP,LOW_FACE,HIGH_FACE,IW,II,JJ,KK,IIG,JJG,KKG
TYPE(CC_REGFACE_TYPE), POINTER, DIMENSION(:) :: REGFACE_H
TYPE(CC_RCFACE_TYPE), POINTER :: RCF
TYPE(WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
INTEGER :: WC_JD(1:2,1:2)
TYPE(ZONE_MESH_TYPE), POINTER :: ZM

ZM    =>ZONE_MESH(IPZ)
NUNKH = ZM%NUNKH

! Allocate NNZ_H_MAT, JD_H_MAT:
IF (ALLOCATED(NNZ_H_MAT)) DEALLOCATE(NNZ_H_MAT)
ALLOCATE( NNZ_H_MAT(1:NUNKH) ); NNZ_H_MAT(:) = 0

IF (ALLOCATED(JD_H_MAT)) DEALLOCATE(JD_H_MAT)
ALLOCATE( JD_H_MAT(1:NNZ_STENCIL_H,1:NUNKH) ); JD_H_MAT(:,:) = HUGE(I) ! Contains on first index nonzeros per local row.

! 1. First define PRES_ZONE=IPZ for all faces:
! Regular faces:
DO X1AXIS=IAXIS,KAXIS
   SELECT CASE(X1AXIS)
   CASE(IAXIS); REGFACE_H=>MESHES(NM)%REGFACE_IAXIS_H
   CASE(JAXIS); REGFACE_H=>MESHES(NM)%REGFACE_JAXIS_H
   CASE(KAXIS); REGFACE_H=>MESHES(NM)%REGFACE_KAXIS_H
   END SELECT
   DO IFACE=1,MESHES(NM)%NREGFACE_H(X1AXIS)
      I =REGFACE_H(IFACE)%IJK(IAXIS) ! Low Side cell
      J =REGFACE_H(IFACE)%IJK(JAXIS)
      K =REGFACE_H(IFACE)%IJK(KAXIS)
      IF(ZONE_MESH(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT==IPZ) REGFACE_H(IFACE)%PRES_ZONE=IPZ
   ENDDO
ENDDO

! RC faces:
DO IFACE=1,MESHES(NM)%CC_NRCFACE_H
   RCF => RC_FACE(MESHES(NM)%RCF_H(IFACE));
   I   = RCF%IJK(IAXIS); J = RCF%IJK(JAXIS); K = RCF%IJK(KAXIS); X1AXIS = RCF%IJK(KAXIS+1)
   IF(ZONE_MESH(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT==IPZ) RCF%PRES_ZONE=IPZ
ENDDO

! Cut faces:
DO ICF=1,MESHES(NM)%N_CUTFACE_MESH
   I = CUT_FACE(ICF)%IJK(IAXIS)
   J = CUT_FACE(ICF)%IJK(JAXIS)
   K = CUT_FACE(ICF)%IJK(KAXIS)
   IF(ZONE_MESH(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT==IPZ) CUT_FACE(ICF)%PRES_ZONE=IPZ
ENDDO


! 2. Then proceed to build NNZ_H_MAT, JD_H_MAT arrays:
! Regular Faces
AXIS_LOOP_1 : DO X1AXIS=IAXIS,KAXIS
   NREG = MESHES(NM)%NREGFACE_H(X1AXIS)
   SELECT CASE(X1AXIS)
   CASE(IAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_IAXIS_H
      IIM =   0; JJM = 0; KKM = 0
      IIP =   1; JJP = 0; KKP = 0
      LOW_FACE=0; HIGH_FACE=IBAR
   CASE(JAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_JAXIS_H
      IIM = 0; JJM =   0; KKM = 0
      IIP = 0; JJP =   1; KKP = 0
      LOW_FACE=0; HIGH_FACE=JBAR
   CASE(KAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_KAXIS_H
      IIM = 0; JJM = 0; KKM =   0
      IIP = 0; JJP = 0; KKP =   1
      LOW_FACE=0; HIGH_FACE=KBAR
   END SELECT

   IFACE_LOOP_1 : DO IFACE=1,NREG
      IF(REGFACE_H(IFACE)%PRES_ZONE/=IPZ) CYCLE IFACE_LOOP_1
      I  = REGFACE_H(IFACE)%IJK(IAXIS)
      J  = REGFACE_H(IFACE)%IJK(JAXIS)
      K  = REGFACE_H(IFACE)%IJK(KAXIS)
      ! Unknowns on related cells:
      IND(LOW_IND)  = MUNKH(I+IIM,J+JJM,K+KKM)
      IND(HIGH_IND) = MUNKH(I+IIP,J+JJP,K+KKP)
      CALL ADD_INPLACE_NNZ_H(LOW_IND,HIGH_IND,IND)
   ENDDO IFACE_LOOP_1
   NULLIFY(REGFACE_H)
ENDDO AXIS_LOOP_1

! Here check wall cells/external CFACEs of Type INTERPOLATED or OPEN_BOUNDARY and add in place-one sided where
! no nonzeros have been counted.
WALL_LOOP_1 : DO IW=1,N_EXTERNAL_WALL_CELLS
   WC => WALL(IW)
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY .AND. WC%BOUNDARY_TYPE/=OPEN_BOUNDARY) CYCLE WALL_LOOP_1
   IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
   IF(ZONE_MESH(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE WALL_LOOP_1 ! Cycle if pressure zone not IPZ.
   II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
   IROW = MUNKH(IIG,JJG,KKG)
   IF(CC_IBM) THEN
      IF (IROW <= 0) THEN
         ICC = CCVAR(IIG,JJG,KKG,CC_IDCC); IF(ICC<1) CYCLE WALL_LOOP_1
         ! Note: this only works with single pressure unknown per cartesian cell.
         IROW = CUT_CELL(ICC)%UNKH(1)
      ENDIF
   ENDIF
   ! Unknowns on related cells:
   IND(LOW_IND)   = IROW  ! internal.
   IF(NNZ_H_MAT(IROW)>0) CYCLE WALL_LOOP_1
   NNZ_H_MAT(IROW) = 1
   JD_H_MAT(1,IROW)= IROW
ENDDO WALL_LOOP_1

! Finally Add nonzeros corresponding to RC_FACE, CUT_FACE
CC_IF_1 : IF (CC_IBM) THEN
! Regular faces connecting gasphase-gasphase or gasphase- cut-cells:
RCFACE_LOOP_1 : DO IFACE=1,MESHES(NM)%CC_NRCFACE_H
   RCF => RC_FACE(MESHES(NM)%RCF_H(IFACE)); IF(RCF%PRES_ZONE/=IPZ) CYCLE RCFACE_LOOP_1
   I   = RCF%IJK(IAXIS); J = RCF%IJK(JAXIS); K = RCF%IJK(KAXIS); X1AXIS = RCF%IJK(KAXIS+1)
   ! Unknowns on related cells:
   IND(LOW_IND)  = FACE_SIDE_UNKH(NM,RCF%CELL_LIST(:,LOW_IND))
   IND(HIGH_IND) = FACE_SIDE_UNKH(NM,RCF%CELL_LIST(:,HIGH_IND))
   ! Row ind(1),ind(2):
   LOCROW_1 = LOW_IND
   LOCROW_2 = HIGH_IND
   SELECT CASE(X1AXIS)
      CASE(IAXIS)
         IF ( I == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( I == IBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(JAXIS)
         IF ( J == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( J == JBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(KAXIS)
         IF ( K == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( K == KBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
   ENDSELECT
   CALL ADD_INPLACE_NNZ_H(LOCROW_1,LOCROW_2,IND) ! Add to matrix arrays.
ENDDO RCFACE_LOOP_1

CF_LOOP_1 : DO ICF = 1,MESHES(NM)%N_CUTFACE_MESH
   IF ( CUT_FACE(ICF)%STATUS/=CC_GASPHASE .OR. CUT_FACE(ICF)%IWC>0) CYCLE CF_LOOP_1
   IF ( CUT_FACE(ICF)%PRES_ZONE/=IPZ) CYCLE CF_LOOP_1
   I = CUT_FACE(ICF)%IJK(IAXIS)
   J = CUT_FACE(ICF)%IJK(JAXIS)
   K = CUT_FACE(ICF)%IJK(KAXIS)
   X1AXIS = CUT_FACE(ICF)%IJK(KAXIS+1)
   ! Row ind(1),ind(2):
   LOCROW_1 = LOW_IND; LOCROW_2 = HIGH_IND
   SELECT CASE(X1AXIS)
      CASE(IAXIS)
         IF ( I == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( I == IBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(JAXIS)
         IF ( J == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( J == JBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(KAXIS)
         IF ( K == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( K == KBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
   ENDSELECT
   DO IFACE=1,CUT_FACE(ICF)%NFACE
      IND(LOW_IND)  = FACE_SIDE_UNKH(NM,CUT_FACE(ICF)%CELL_LIST(:,LOW_IND,IFACE))
      IND(HIGH_IND) = FACE_SIDE_UNKH(NM,CUT_FACE(ICF)%CELL_LIST(:,HIGH_IND,IFACE))
      CALL ADD_INPLACE_NNZ_H(LOCROW_1,LOCROW_2,IND)
   ENDDO
ENDDO CF_LOOP_1
ENDIF CC_IF_1

! A cell with no open face, such as the only cell of a pocket sealed by solids, has no coupling. Store its diagonal
! so the row is part of the matrix; the gauge row of an indefinite zone is then set to one.
DO IROW=1,NUNKH
   IF (NNZ_H_MAT(IROW)>0) CYCLE
   NNZ_H_MAT(IROW) = 1
   JD_H_MAT(1,IROW)= IROW
ENDDO

! 3. Finally bring back indexes associated with faces to their JD(:,:) matrix.
! Regular Faces, loop is similar to before:
AXIS_LOOP_2 : DO X1AXIS=IAXIS,KAXIS
   NREG = MESHES(NM)%NREGFACE_H(X1AXIS)
   SELECT CASE(X1AXIS)
   CASE(IAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_IAXIS_H
      IIM =   0; JJM = 0; KKM = 0
      IIP =   1; JJP = 0; KKP = 0
      LOW_FACE=0; HIGH_FACE=IBAR
   CASE(JAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_JAXIS_H
      IIM = 0; JJM =   0; KKM = 0
      IIP = 0; JJP =   1; KKP = 0
      LOW_FACE=0; HIGH_FACE=JBAR
   CASE(KAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_KAXIS_H
      IIM = 0; JJM = 0; KKM =   0
      IIP = 0; JJP = 0; KKP =   1
      LOW_FACE=0; HIGH_FACE=KBAR
   END SELECT
   IFACE_LOOP_2 : DO IFACE=1,NREG
      IF(REGFACE_H(IFACE)%PRES_ZONE/=IPZ) CYCLE IFACE_LOOP_2
      I  = REGFACE_H(IFACE)%IJK(IAXIS)
      J  = REGFACE_H(IFACE)%IJK(JAXIS)
      K  = REGFACE_H(IFACE)%IJK(KAXIS)
      ! Unknowns on related cells:
      IND(LOW_IND)  = MUNKH(I+IIM,J+JJM,K+KKM)
      IND(HIGH_IND) = MUNKH(I+IIP,J+JJP,K+KKP)
      REGFACE_H(IFACE)%JD(1:2,1:2) = IS_UNDEFINED
      DO LOCROW = LOW_IND,HIGH_IND
         DO IIND=LOW_IND,HIGH_IND
            NII = NNZ_H_MAT(IND(LOCROW))
            DO ILOC=1,NII
               IF ( IND(IIND) == JD_H_MAT(ILOC,IND(LOCROW)) ) THEN
                  REGFACE_H(IFACE)%JD(LOCROW,IIND) = ILOC;
                  EXIT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
   ENDDO IFACE_LOOP_2
   NULLIFY(REGFACE_H)
ENDDO AXIS_LOOP_2

! Now Wall faces column locations:
LOCROW = LOW_IND
WALL_LOOP_2 : DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_2
   IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
   IF(ZONE_MESH(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE WALL_LOOP_2 ! Cycle if pressure zone not IPZ.
   II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
   IROW = MUNKH(IIG,JJG,KKG)
   IF(CC_IBM) THEN
      IF (IROW <= 0) THEN
         ICC = CCVAR(IIG,JJG,KKG,CC_IDCC); IF(ICC<1) CYCLE WALL_LOOP_2
         ! Note: this only works with single pressure unknown per cartesian cell.
         IROW = CUT_CELL(ICC)%UNKH(1)
      ENDIF
   ENDIF
   ! Unknowns on related cells:
   IND(LOW_IND)   = IROW  ! internal.

   WC_JD(1:2,1:2) = IS_UNDEFINED
   DO IIND=LOW_IND,HIGH_IND
      NII = NNZ_H_MAT(IND(LOCROW))
      DO ILOC=1,NII
         IF ( IND(IIND) == JD_H_MAT(ILOC,IND(LOCROW)) ) THEN
            WC_JD(LOCROW,IIND) = ILOC
            EXIT
         ENDIF
      ENDDO
   ENDDO
   WC%JD11_INDEX = WC_JD(1,1)
   WC%JD12_INDEX = WC_JD(1,2)
   WC%JD21_INDEX = WC_JD(2,1)
   WC%JD22_INDEX = WC_JD(2,2)
ENDDO WALL_LOOP_2


CC_IF_2 : IF (CC_IBM) THEN
! Regular faces connecting gasphase-gasphase or gasphase- cut-cells:
RCFACE_LOOP_2 : DO IFACE=1,MESHES(NM)%CC_NRCFACE_H
   RCF => RC_FACE(MESHES(NM)%RCF_H(IFACE)); IF(RCF%PRES_ZONE/=IPZ) CYCLE RCFACE_LOOP_2
   I   = RCF%IJK(IAXIS); J = RCF%IJK(JAXIS); K = RCF%IJK(KAXIS); X1AXIS = RCF%IJK(KAXIS+1)
   ! Unknowns on related cells:
   IND(LOW_IND)  = FACE_SIDE_UNKH(NM,RCF%CELL_LIST(:,LOW_IND))
   IND(HIGH_IND) = FACE_SIDE_UNKH(NM,RCF%CELL_LIST(:,HIGH_IND))
   ! Row ind(1),ind(2):
   LOCROW_1 = LOW_IND
   LOCROW_2 = HIGH_IND
   SELECT CASE(X1AXIS)
      CASE(IAXIS)
         IF ( I == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( I == IBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(JAXIS)
         IF ( J == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( J == JBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(KAXIS)
         IF ( K == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( K == KBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
   ENDSELECT
   RCF%JDH(1:2,1:2) = 0
   ! Add to global matrix arrays:
   DO LOCROW=LOCROW_1,LOCROW_2
      DO IIND=LOW_IND,HIGH_IND
         NII = NNZ_H_MAT(IND(LOCROW))
         DO ILOC=1,NII
            IF ( IND(IIND) == JD_H_MAT(ILOC,IND(LOCROW)) ) THEN
                RCF%JDH(LOCROW,IIND) = ILOC
                EXIT
            ENDIF
         ENDDO
      ENDDO
   ENDDO
ENDDO RCFACE_LOOP_2

CF_LOOP_3 : DO ICF = 1,MESHES(NM)%N_CUTFACE_MESH
   IF ( CUT_FACE(ICF)%STATUS/=CC_GASPHASE .OR. CUT_FACE(ICF)%IWC>0) CYCLE CF_LOOP_3
   IF ( CUT_FACE(ICF)%PRES_ZONE/=IPZ) CYCLE CF_LOOP_3
   I = CUT_FACE(ICF)%IJK(IAXIS)
   J = CUT_FACE(ICF)%IJK(JAXIS)
   K = CUT_FACE(ICF)%IJK(KAXIS)
   X1AXIS = CUT_FACE(ICF)%IJK(KAXIS+1)
   ! Row ind(1),ind(2):
   LOCROW_1 = LOW_IND; LOCROW_2 = HIGH_IND
   SELECT CASE(X1AXIS)
      CASE(IAXIS)
         IF ( I == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( I == IBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(JAXIS)
         IF ( J == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( J == JBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(KAXIS)
         IF ( K == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( K == KBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
   ENDSELECT
   CUT_FACE(ICF)%JDH(:,:,:) = 0
   DO IFACE=1,CUT_FACE(ICF)%NFACE
      IND(LOW_IND)  = FACE_SIDE_UNKH(NM,CUT_FACE(ICF)%CELL_LIST(:,LOW_IND,IFACE))
      IND(HIGH_IND) = FACE_SIDE_UNKH(NM,CUT_FACE(ICF)%CELL_LIST(:,HIGH_IND,IFACE))
      ! Add to global matrix arrays:
      DO LOCROW=LOCROW_1,LOCROW_2
         DO IIND=LOW_IND,HIGH_IND
            NII = NNZ_H_MAT(IND(LOCROW))
            DO ILOC=1,NII
               IF ( IND(IIND) == JD_H_MAT(ILOC,IND(LOCROW)) ) THEN
                     CUT_FACE(ICF)%JDH(LOCROW,IIND,IFACE) = ILOC
                     EXIT
               ENDIF
            ENDDO
         ENDDO
      ENDDO
   ENDDO
ENDDO CF_LOOP_3
ENDIF CC_IF_2

RETURN
END SUBROUTINE ULMAT_MATRIXGRAPH_H


! ------------------------ ADD_INPLACE_NNZ_H ----------------------------

SUBROUTINE ADD_INPLACE_NNZ_H(LOCROW_1,LOCROW_2,IND)

INTEGER, INTENT(IN) :: LOCROW_1,LOCROW_2,IND(LOW_IND:HIGH_IND)

! Local Variables:
INTEGER LOCROW, IIND, NII, ILOC, JLOC
LOGICAL INLIST

LOCROW_LOOP : DO LOCROW=LOCROW_1,LOCROW_2
   DO IIND=LOW_IND,HIGH_IND
      NII = NNZ_H_MAT(IND(LOCROW))
      ! Check that column index hasn't been already counted:
      INLIST = .FALSE.
      DO ILOC=1,NII
         IF ( IND(IIND) == JD_H_MAT(ILOC,IND(LOCROW)) ) THEN
            INLIST = .TRUE.
            EXIT
         ENDIF
      ENDDO
      IF ( INLIST ) CYCLE

      ! Now add in place:
      NII = NII + 1
      DO ILOC=1,NII
          IF ( JD_H_MAT(ILOC,IND(LOCROW)) > IND(IIND) ) EXIT
      ENDDO
      DO JLOC=NII,ILOC+1,-1
          JD_H_MAT(JLOC,IND(LOCROW)) = JD_H_MAT(JLOC-1,IND(LOCROW))
      ENDDO
      NNZ_H_MAT(IND(LOCROW))   = NII
      JD_H_MAT(ILOC,IND(LOCROW)) = IND(IIND)
   ENDDO
ENDDO LOCROW_LOOP

RETURN
END SUBROUTINE ADD_INPLACE_NNZ_H

! ---------------------------------- ULMAT_H_MATRIX ----------------------------------

SUBROUTINE ULMAT_H_MATRIX(NM,IPZ)
USE CC_SCALARS, ONLY : FACE_SIDE_UNKH

USE COMPLEX_GEOMETRY, ONLY : CC_GASPHASE
INTEGER, INTENT(IN) :: NM,IPZ

! Local Variables:
INTEGER :: X1AXIS,X2AXIS,X3AXIS,IFACE,I,J,K,I1,I2,I3,ICF,IND(LOW_IND:HIGH_IND),IROW,JLOC,JCOL
INTEGER :: LOCROW_1,LOCROW_2,ILOC,NUNKH
INTEGER :: NREG,IIM,JJM,KKM,IIP,JJP,KKP,LOW_FACE,HIGH_FACE
REAL(EB):: AF,IDX,BIJ,KFACE(2,2)
TYPE(CC_REGFACE_TYPE), POINTER, DIMENSION(:) :: REGFACE_H
TYPE(CC_RCFACE_TYPE), POINTER :: RCF
TYPE(ZONE_MESH_TYPE), POINTER :: ZM
REAL(EB), POINTER, DIMENSION(:)   :: DX1,DX2,DX3

ZM=>ZONE_MESH(IPZ)
NUNKH=ZM%NUNKH

! Allocate D_H_MAT:
IF (ALLOCATED(D_H_MAT)) DEALLOCATE(D_H_MAT)
ALLOCATE( D_H_MAT(1:NNZ_STENCIL_H,1:NUNKH) ); D_H_MAT(:,:)  = 0._EB

! Regular Faces
AXIS_LOOP_1 : DO X1AXIS=IAXIS,KAXIS
   NREG = MESHES(NM)%NREGFACE_H(X1AXIS)
   SELECT CASE(X1AXIS)
   CASE(IAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_IAXIS_H
      IIM = 0; JJM = 0; KKM = 0
      IIP = 1; JJP = 0; KKP = 0
      LOW_FACE=0; HIGH_FACE=IBAR
      X2AXIS=JAXIS; X3AXIS=KAXIS
      DX1 => DXN
      DX2 => DY
      DX3 => DZ
   CASE(JAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_JAXIS_H
      IIM = 0; JJM =   0; KKM = 0
      IIP = 0; JJP =   1; KKP = 0
      LOW_FACE=0; HIGH_FACE=JBAR
      X2AXIS=KAXIS; X3AXIS=IAXIS
      DX1 => DYN
      DX2 => DZ
      DX3 => DX
   CASE(KAXIS)
      REGFACE_H => MESHES(NM)%REGFACE_KAXIS_H
      IIM = 0; JJM = 0; KKM =   0
      IIP = 0; JJP = 0; KKP =   1
      LOW_FACE=0; HIGH_FACE=KBAR
      X2AXIS=IAXIS; X3AXIS=JAXIS
      DX1 => DZN
      DX2 => DX
      DX3 => DY
   END SELECT
   IFACE_LOOP_1 : DO IFACE=1,NREG
      IF(REGFACE_H(IFACE)%PRES_ZONE/=IPZ) CYCLE IFACE_LOOP_1
      I  = REGFACE_H(IFACE)%IJK(IAXIS)
      J  = REGFACE_H(IFACE)%IJK(JAXIS)
      K  = REGFACE_H(IFACE)%IJK(KAXIS)
      I1 = REGFACE_H(IFACE)%IJK(X1AXIS)
      I2 = REGFACE_H(IFACE)%IJK(X2AXIS)
      I3 = REGFACE_H(IFACE)%IJK(X3AXIS)
      ! Unknowns on related cells:
      IND(LOW_IND)  = MUNKH(I+IIM,J+JJM,K+KKM)
      IND(HIGH_IND) = MUNKH(I+IIP,J+JJP,K+KKP)
      ! Face Area and inv DX1:
      IF (CYLINDRICAL) THEN
         SELECT CASE(X1AXIS)
         CASE(IAXIS); AF  = R(I) *DX3(I3)
         CASE(KAXIS); AF  = RC(I)*DX2(I2)
         END SELECT
      ELSE
         AF  = DX2(I2)*DX3(I3)
      ENDIF
      IDX =    1._EB/DX1(I1)
      ! Now add to Adiff corresponding coeff:
      BIJ = IDX*AF
      ! Cols    ind(1)          ind(2)
      KFACE(1,1)= BIJ; KFACE(1,2)=-BIJ ! Row ind(1)
      KFACE(2,1)=-BIJ; KFACE(2,2)= BIJ ! Row ind(2)
      DO ILOC = LOW_IND,HIGH_IND                   ! Local row number in Kface
         DO JLOC = LOW_IND,HIGH_IND                ! Local col number in Kface, JD
            IROW = IND(ILOC)                   ! Unknown number.
            JCOL = REGFACE_H(IFACE)%JD(ILOC,JLOC); ! Local position of coef in D_MAT_H
            ! Add coefficient:
            D_H_MAT(JCOL,IROW) = D_H_MAT(JCOL,IROW) + KFACE(ILOC,JLOC)
         ENDDO
      ENDDO
   ENDDO IFACE_LOOP_1
   NULLIFY(REGFACE_H)
ENDDO AXIS_LOOP_1

! Contribution to Laplacian matrix from Cut-cells:
CC_IF : IF ( CC_IBM ) THEN
! Regular faces connecting gasphase-gasphase or gasphase- cut-cells:
RCFACE_LOOP : DO IFACE=1,MESHES(NM)%CC_NRCFACE_H
   RCF => RC_FACE(MESHES(NM)%RCF_H(IFACE)); IF(RCF%PRES_ZONE/=IPZ) CYCLE RCFACE_LOOP
   I   = RCF%IJK(IAXIS); J = RCF%IJK(JAXIS); K = RCF%IJK(KAXIS); X1AXIS = RCF%IJK(KAXIS+1)
   ! Unknowns on related cells:
   IND(LOW_IND)  = FACE_SIDE_UNKH(NM,RCF%CELL_LIST(:,LOW_IND))
   IND(HIGH_IND) = FACE_SIDE_UNKH(NM,RCF%CELL_LIST(:,HIGH_IND))
   ! Row ind(1),ind(2):
   LOCROW_1 = LOW_IND; LOCROW_2 = HIGH_IND
   SELECT CASE(X1AXIS)
      CASE(IAXIS)
         AF  = DY(J)*DZ(K)
         IF ( I == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( I == IBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(JAXIS)
         AF  = DX(I)*DZ(K)
         IF ( J == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( J == JBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(KAXIS)
         AF  = DX(I)*DY(J)
         IF ( K == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( K == KBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
   ENDSELECT
   IDX = 1._EB / ( RCF%XCEN(X1AXIS,HIGH_IND) - RCF%XCEN(X1AXIS,LOW_IND) )
   ! Now add to Adiff corresponding coeff:
   BIJ   = IDX*AF
   !    Cols 1,2: ind(LOW_IND) ind(HIGH_IND), Rows 1,2: ind_loc(LOW_IND) ind_loc(HIGH_IND)
   KFACE(1,1) = BIJ; KFACE(2,1) =-BIJ; KFACE(1,2) =-BIJ; KFACE(2,2) = BIJ
   DO ILOC=LOCROW_1,LOCROW_2      ! Local row number in Kface
      DO JLOC=LOW_IND,HIGH_IND    ! Local col number in Kface, JD
          IROW=IND(ILOC)          ! Process Local Unknown number.
          JCOL=RCF%JDH(ILOC,JLOC) ! Local position of coef in D_MAT_H
          ! Add coefficient:
          D_H_MAT(JCOL,IROW) = D_H_MAT(JCOL,IROW) + KFACE(ILOC,JLOC)
      ENDDO
   ENDDO
ENDDO RCFACE_LOOP

! Now Gasphase CUT_FACES:
CF_LOOP_1 : DO ICF = 1,MESHES(NM)%N_CUTFACE_MESH
   IF ( CUT_FACE(ICF)%STATUS/=CC_GASPHASE .OR. CUT_FACE(ICF)%IWC>0) CYCLE CF_LOOP_1
   IF ( CUT_FACE(ICF)%PRES_ZONE/=IPZ) CYCLE CF_LOOP_1
   I = CUT_FACE(ICF)%IJK(IAXIS)
   J = CUT_FACE(ICF)%IJK(JAXIS)
   K = CUT_FACE(ICF)%IJK(KAXIS)
   X1AXIS = CUT_FACE(ICF)%IJK(KAXIS+1)
   ! Row ind(1),ind(2):
   LOCROW_1 = LOW_IND; LOCROW_2 = HIGH_IND
   SELECT CASE(X1AXIS)
      CASE(IAXIS)
         IF ( I == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( I == IBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(JAXIS)
         IF ( J == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( J == JBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
      CASE(KAXIS)
         IF ( K == 0    ) LOCROW_1 = HIGH_IND ! Only high side unknown row.
         IF ( K == KBAR ) LOCROW_2 =  LOW_IND ! Only low side unknown row.
   ENDSELECT
   DO IFACE=1,MESHES(NM)%CUT_FACE(ICF)%NFACE
      IND(LOW_IND)  = FACE_SIDE_UNKH(NM,CUT_FACE(ICF)%CELL_LIST(:,LOW_IND,IFACE))
      IND(HIGH_IND) = FACE_SIDE_UNKH(NM,CUT_FACE(ICF)%CELL_LIST(:,HIGH_IND,IFACE))
      AF = CUT_FACE(ICF)%AREA(IFACE)
      IDX= 1._EB/ ( CUT_FACE(ICF)%XCENHIGH(X1AXIS,IFACE) - CUT_FACE(ICF)%XCENLOW(X1AXIS, IFACE) )
      ! Now add to Adiff corresponding coeff:
      BIJ   = IDX*AF
      !    Cols 1,2: ind(LOW_IND) ind(HIGH_IND), Rows 1,2: ind_loc(LOW_IND) ind_loc(HIGH_IND)
      KFACE(1,1) = BIJ; KFACE(2,1) =-BIJ; KFACE(1,2) =-BIJ; KFACE(2,2) = BIJ
      DO ILOC=LOCROW_1,LOCROW_2 ! Local row number in Kface
         DO JLOC=LOW_IND,HIGH_IND ! Local col number in Kface, JD
               IROW=IND(ILOC)
               JCOL=CUT_FACE(ICF)%JDH(ILOC,JLOC,IFACE)
               ! Add coefficient:
               D_H_MAT(JCOL,IROW) = D_H_MAT(JCOL,IROW) + KFACE(ILOC,JLOC)
         ENDDO
      ENDDO
   ENDDO
ENDDO CF_LOOP_1

ENDIF CC_IF


RETURN
END SUBROUTINE ULMAT_H_MATRIX

! -------------------------------- ULMAT_BCS_H_MATRIX ----------------------------------

SUBROUTINE ULMAT_BCS_H_MATRIX(NM,IPZ)

USE COMPLEX_GEOMETRY, ONLY : CC_IDCC, CC_IDRC
USE CC_SCALARS, ONLY : GET_CFACE_OPEN_BC_COEF
INTEGER, INTENT(IN) :: NM,IPZ

! Local Variables:
INTEGER :: DUM,H_MAT_IVEC
INTEGER :: JLOC,JCOL,IND(LOW_IND:HIGH_IND),ILH,JLH,KLH,IRC
REAL(EB):: AF,IDX,BIJ
TYPE(WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(ZONE_MESH_TYPE), POINTER :: ZM
INTEGER :: IIG,JJG,KKG,II,JJ,KK,IW,IROW,ICC

DUM=NM
ZM=>ZONE_MESH(IPZ)

! Dirichlet condition counter, to define if matrix is positive definite or indefinite.
H_MAT_IVEC = 0

WALL_LOOP_1 : DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   ! Only OPEN_BOUNDARY or INTERPOLATED_BOUNDARY leads to a Dirichlet BC for H.
   ! Everything else leads to Neuman BCs on H, no need to modify D_MAT_HP.
   IF ( .NOT.(WC%BOUNDARY_TYPE==OPEN_BOUNDARY .OR. WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) ) CYCLE WALL_LOOP_1
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
   IF (ZONE_MESH(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE WALL_LOOP_1
   II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
   ! Unknowns on related cells:
   IROW = MUNKH(IIG,JJG,KKG)
   IF(CC_IBM) THEN
      IF (IROW <= 0) THEN
         ICC = CCVAR(IIG,JJG,KKG,CC_IDCC); IF(ICC<1) CYCLE WALL_LOOP_1
         ! Note: this only works with single pressure unknown per cartesian cell.
         IROW = CUT_CELL(ICC)%UNKH(1)
      ENDIF
   ENDIF
   IND(LOW_IND)  = IROW
   ILH           = 0; JLH = 0; KLH = 0
   SELECT CASE(BC%IOR)
   CASE( IAXIS)
      AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG-1)) * DZ(KKG); ILH = -1; IDX= RDXN(IIG+ILH)
   CASE(-IAXIS)
      AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG  )) * DZ(KKG);           IDX= RDXN(IIG+ILH)
   CASE( JAXIS)
      AF  = DX(IIG)*DZ(KKG); JLH= -1; IDX= RDYN(JJG+JLH)
   CASE(-JAXIS)
      AF  = DX(IIG)*DZ(KKG);          IDX= RDYN(JJG+JLH)
   CASE( KAXIS)
      AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG); KLH = -1; IDX= RDZN(KKG+KLH)
   CASE(-KAXIS)
      AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG);           IDX= RDZN(KKG+KLH)
   END SELECT
   IF (CC_IBM) THEN
      IRC = FCVAR(IIG+ILH,JJG+JLH,KKG+KLH,CC_IDRC,ABS(BC%IOR))
      IF(IRC > 0) IDX = 1._EB / ( RC_FACE(IRC)%XCEN(ABS(BC%IOR),HIGH_IND) - RC_FACE(IRC)%XCEN(ABS(BC%IOR),LOW_IND) )
   ENDIF

   ! Now add to Adiff corresponding coeff:
   BIJ = IDX*AF
   ! Case of unstructured projection:
   IF(WC%CUT_FACE_INDEX>0) CALL GET_CFACE_OPEN_BC_COEF(NM,WC%CUT_FACE_INDEX,BC%IOR,IDX,BIJ)

   ! Find diagonal column number:
   JCOL = -1
   DO JLOC = 1,NNZ_H_MAT(IND(LOW_IND))
      IF (IND(LOW_IND) == JD_H_MAT(JLOC,IND(LOW_IND))) THEN
         JCOL = JLOC
         EXIT
      ENDIF
   ENDDO
   ! Add diagonal coefficient due to DIRICHLET BC:
   D_H_MAT(JCOL,IND(LOW_IND)) = D_H_MAT(JCOL,IND(LOW_IND)) + 2._EB*BIJ

   ! Add to mesh dirichlet bc counter
   H_MAT_IVEC = H_MAT_IVEC + 1

ENDDO WALL_LOOP_1

! Now change PARDISO Matrix type of matrix either positive definite of indefinite:
ZM%MTYPE   = SYMM_INDEFINITE ! Initialize to real symmetric indefinite.
IF (H_MAT_IVEC>0) ZM%MTYPE   = SYMM_POSITIVE_DEFINITE ! Real symmetric positive definite.

RETURN
END SUBROUTINE ULMAT_BCS_H_MATRIX

! -------------------------------- ULMAT_DEFINE_IPARM ------------------------------------

SUBROUTINE ULMAT_DEFINE_IPARM

!..
!.. SET UP PARDISO CONTROL PARAMETER
!..
IF(ALLOCATED(IPARM)) RETURN
ALLOCATE(IPARM(64)); IPARM(:) = 0

IPARM(1)  = 1  ! no solver default
IPARM(2)  = 3  ! OpenMP parallel METIS nested dissection reordering
IPARM(4)  = 0  ! no iterative-direct algorithm
IPARM(5)  = 0  ! no user fill-in reducing permutation
IPARM(6)  = 0  ! =0 solution on the first n components of x
IPARM(8)  = 0  ! automatic iterative refinement steps
IPARM(10) =13  ! perturb the pivot elements with 1E-13
IPARM(11) = 1  ! overridden per-zone before each PARDISO call according to ZM%MTYPE
IPARM(13) = 1  ! overridden per-zone before each PARDISO call according to ZM%MTYPE
IPARM(14) = 0  ! Output: number of perturbed pivots
IPARM(18) = 0  ! -1 Output: number of nonzeros in the factor LU
IPARM(19) = 0  ! -1 Output: Mflops for LU factorization
IPARM(20) = 0  ! Output: Numbers of CG Iterations
IPARM(21) = 1  ! 1x1 diagonal pivoting for symmetric indefinite matrices.
IPARM(24) = 0  ! overridden per-zone before each PARDISO call (1 for SPD, 0 for indefinite)
IPARM(27) = 0  ! Skip O(nnz) matrix checker in production; enable only when CHECK_POISSON
IF (CHECK_POISSON) IPARM(27) = 1

RETURN
END SUBROUTINE ULMAT_DEFINE_IPARM

! ------------------------------- ULMAT_H_MATRIX_SOLVER_SETUP ----------------------------------

SUBROUTINE ULMAT_H_MATRIX_SOLVER_SETUP(NM,IPZ)
USE COMPLEX_GEOMETRY, ONLY : CC_IDCC
#ifdef WITH_HYPRE
USE HYPRE_INTERFACE
#endif
INTEGER, INTENT(IN) :: NM,IPZ

! Local Variables:
INTEGER :: INNZ,IROW,JCOL,POLY_GAUGE_ROW,POLY_PRESET_ID,POLY_M_DEG,POLY_IERR
INTEGER, ALLOCATABLE :: CSR_IA(:),CSR_GCOLS(:)
REAL(EB), ALLOCATABLE :: CSR_VALS(:)
REAL(EB) :: POLY_OMEGA,POLY_COEFFS(0:MAX_POLY_DEG)
#if defined(WITH_MKL) || defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
INTEGER :: ICVL_R, IR_X, IR_Y, IR_Z, ICC_R, JCC_R, IROW_R
INTEGER, ALLOCATABLE :: ROW_IJK(:,:)
LOGICAL :: CPU_ULMAT_OK
#endif
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
INTEGER :: GAUGE_ROW
LOGICAL :: METAL_ULMAT_OK
#endif
TYPE(ULMAT_ACTIVE_CACHE_TYPE), POINTER :: AC
#ifdef WITH_MKL
INTEGER :: PHASE, PERM(1)
INTEGER :: I
#endif
!.. All other variables
INTEGER MAXFCT, MNUM, NRHS, ERROR, TOT_NNZ_H
TYPE(ZONE_MESH_TYPE), POINTER :: ZM

INNZ=NM
IROW=0 ! prevent unused warning
JCOL=0 ! prevent unused warning
ZM=>ZONE_MESH(IPZ)
! Define parameters:
NRHS   = 1
MAXFCT = 1
MNUM   = 1

! Set level MSG to 1 for factorization:
IF (CHECK_POISSON) MSGLVL = 1
ERROR = 0 ! initialize error flag

! Each MPI process builds its local set of rows.
! Matrix blocks defined on CRS distributed format.
! Total number of nonzeros:
TOT_NNZ_H = SUM( NNZ_H_MAT(1:ZM%NUNKH) )

! Allocate Solution and RHS vectors:
IF (ALLOCATED(ZM%X_H)) DEALLOCATE(ZM%X_H)
IF (ALLOCATED(ZM%F_H)) DEALLOCATE(ZM%F_H)
ALLOCATE( ZM%X_H(ZM%NUNKH) , ZM%F_H(ZM%NUNKH) ); ZM%F_H(:) = 0._EB; ZM%X_H(:) = 0._EB

! Populate active-row mask and gauge row cache once per setup for indefinite zones
AC => ULMAT_ACTIVE_CACHE(IPZ,NM)
IF (ZM%MTYPE==SYMM_INDEFINITE) THEN
   IF (ALLOCATED(AC%ACTIVE_ROW)) DEALLOCATE(AC%ACTIVE_ROW)
   CALL GET_ULMAT_ACTIVE_ROWS(NM,IPZ,AC%ACTIVE_ROW,AC%GAUGE_ROW)
   AC%N_ACTIVE = COUNT(AC%ACTIVE_ROW)
   AC%VALID    = .TRUE.
ENDIF

LIBRARY_SELECT: SELECT CASE(ULMAT_SOLVER_LIBRARY)

CASE(MKL_PARDISO_FLAG) LIBRARY_SELECT
#ifdef WITH_MKL

   ! Allocate A_H IA_H and JA_H matrices, considering all matrix coefficients:
   IF (ALLOCATED(ZM%A_H))  DEALLOCATE(ZM%A_H)
   IF (ALLOCATED(ZM%IA_H)) DEALLOCATE(ZM%IA_H)
   IF (ALLOCATED(ZM%JA_H)) DEALLOCATE(ZM%JA_H)
   ALLOCATE ( ZM%A_H(TOT_NNZ_H) , ZM%IA_H(ZM%NUNKH+1) , ZM%JA_H(TOT_NNZ_H) )

   ! Store upper triangular part of symmetric matrix in CSR format for the ZONE_MESH (ZM%IA_H,ZM%JA_H,ZM%A_H):
   INNZ = 0
   DO IROW=1,ZM%NUNKH
      ZM%IA_H(IROW) = INNZ + 1
      DO JCOL=1,NNZ_H_MAT(IROW)
         IF ( JD_H_MAT(JCOL,IROW) < IROW ) CYCLE ! Only upper Triangular part.
         INNZ = INNZ + 1
         ZM%A_H(INNZ)  =  D_H_MAT(JCOL,IROW)
         ZM%JA_H(INNZ) = JD_H_MAT(JCOL,IROW)
      ENDDO
   ENDDO
   ZM%IA_H(ZM%NUNKH+1) = INNZ + 1

   ! OPEN(unit=20,file="IJKUNKH_H_ULMAT.txt",action="write",status="replace")
   ! DO IROW=1,ZM%NUNKH
   !    WRITE(20,'(4I6)') ZM%MESH_IJK(IAXIS:KAXIS,IROW),IROW
   ! ENDDO
   ! CLOSE(20)
   ! WRITE(0,*) 'IJKUNKH file written...'
   ! STOP

   ! OPEN(unit=20,file="Matrix_H_ULMAT.txt",action="write",status="replace")
   ! DO IROW=1,ZM%NUNKH
   !    DO JCOL=1,NNZ_H_MAT(IROW)
   !       WRITE(20,'(2I6,F18.12)') IROW,JD_H_MAT(JCOL,IROW),D_H_MAT(JCOL,IROW)
   !    ENDDO
   ! ENDDO
   ! ! WRITE(20,'(A)') 'EOF'
   ! CLOSE(20)
   ! WRITE(0,*) 'H Matrix file written...'
   ! STOP

   ! Deallocate NNZ_H_MAT, D_H_MAT, JD_H_MAT:
   IF (ALLOCATED(NNZ_H_MAT)) DEALLOCATE(NNZ_H_MAT)
   IF (ALLOCATED(D_H_MAT))   DEALLOCATE(D_H_MAT)
   IF (ALLOCATED(JD_H_MAT))  DEALLOCATE(JD_H_MAT)

   ! Portable CPU GEOM solver setup (FP32 SA-AMG / FFT-Schwarz) on upper-triangular CSR
   CPU_ULMAT_OK = .FALSE.
   IF (FDS_ACCEL_CPU_GEOM_MODE() /= 0) THEN
      ALLOCATE(ROW_IJK(3, ZM%NUNKH)); ROW_IJK = 0
      DO ICVL_R = 1, ZM%NCVLH_CART
         IR_X = ZM%MESH_IJK(IAXIS, ICVL_R); IR_Y = ZM%MESH_IJK(JAXIS, ICVL_R); IR_Z = ZM%MESH_IJK(KAXIS, ICVL_R)
         IROW_R = MUNKH(IR_X, IR_Y, IR_Z)
         IF (IROW_R >= 1 .AND. IROW_R <= ZM%NUNKH) ROW_IJK(:, IROW_R) = (/IR_X, IR_Y, IR_Z/)
      ENDDO
      IF (CC_IBM) THEN
         DO ICVL_R = ZM%NCVLH_CART + 1, ZM%NCVLH
            IR_X = ZM%MESH_IJK(IAXIS, ICVL_R); IR_Y = ZM%MESH_IJK(JAXIS, ICVL_R); IR_Z = ZM%MESH_IJK(KAXIS, ICVL_R)
            ICC_R = CCVAR(IR_X, IR_Y, IR_Z, CC_IDCC)
            IF (ICC_R > 0) THEN
               DO JCC_R = 1, CUT_CELL(ICC_R)%NCELL
                  IROW_R = CUT_CELL(ICC_R)%UNKH(JCC_R)
                  IF (IROW_R >= 1 .AND. IROW_R <= ZM%NUNKH) ROW_IJK(:, IROW_R) = (/IR_X, IR_Y, IR_Z/)
               ENDDO
            ENDIF
         ENDDO
      ENDIF
      CPU_ULMAT_OK = FDS_ACCEL_CPU_GEOM_ULMAT_SETUP_CSR(NM, IPZ, ZM%NUNKH, ZM%IA_H, ZM%JA_H, ZM%A_H, &
                                                        ROW_IJK, (ZM%MTYPE==SYMM_INDEFINITE), .TRUE., .TRUE.)
      DEALLOCATE(ROW_IJK)
   ENDIF

   IF (.NOT.CPU_ULMAT_OK) THEN
   ! PARDISO:
   ! Initialize solver pointer for H matrix solves:

   IF (.NOT.ALLOCATED(ZM%PT_H)) ALLOCATE(ZM%PT_H(64))

   DO I=1,64
      ZM%PT_H(I)%DUMMY = 0
   ENDDO

   IF (ZM%MTYPE==SYMM_POSITIVE_DEFINITE) THEN
      IPARM(11) = 0
      IPARM(13) = 0
      IPARM(24) = 1
   ELSE
      IPARM(11) = 1
      IPARM(13) = 1
      IPARM(24) = 0
   ENDIF

   ! Reorder and Symbolic factorization:
   PHASE = 11
   CALL PARDISO(ZM%PT_H, MAXFCT, MNUM, ZM%MTYPE, PHASE, ZM%NUNKH, &
                ZM%A_H, ZM%IA_H, ZM%JA_H, PERM, NRHS, IPARM, MSGLVL, ZM%F_H, ZM%X_H, ERROR)

   IF (ERROR /= 0) THEN
      IF (MY_RANK==0) THEN
      WRITE(LU_ERR,'(A,I5)') 'ULMAT_H_MATRIX_SOLVER_SETUP PARDISO Sym Factor: The following ERROR was detected: ', ERROR
      ! Some error - stop flag for CALL STOP_CHECK(1).
      IF(ERROR==-2) WRITE(LU_ERR,'(A)') 'Insufficient Memory for Poisson Matrix Factorization.'
      ENDIF
      STOP_STATUS = SETUP_STOP
      RETURN
   END IF

   ! This test assumes all MPI processes have meshes with relatively similar number of cells.
   IF(MY_RANK==0) THEN
      I=SUM(IPARM((/15,17/)))/1000000
      IF(I>5) THEN
         WRITE(LU_ERR,*) 'WARNING: Mesh',NM,', ULMAT PARDISO Numerical Factorization Memory: ',I,' GB'
         WRITE(LU_ERR,*) 'It is recommended to use more meshes and reduce the number of cells per mesh.'
      ENDIF
   ENDIF

   ! Numerical Factorization.
   PHASE = 22 ! only factorization
   CALL PARDISO (ZM%PT_H, MAXFCT, MNUM, ZM%MTYPE, PHASE, ZM%NUNKH, &
                 ZM%A_H, ZM%IA_H, ZM%JA_H, PERM, NRHS, IPARM, MSGLVL, ZM%F_H, ZM%X_H, ERROR)

   IF (ERROR /= 0) THEN
      IF (MY_RANK==0) THEN
      WRITE(LU_ERR,'(A,I5)') 'ULMAT_H_MATRIX_SOLVER_SETUP PARDISO Num Factor: The following ERROR was detected: ', ERROR
      ! Some error - stop flag for CALL STOP_CHECK(1).
      IF(ERROR==-2) WRITE(LU_ERR,'(A)') 'Insufficient Memory for Poisson Matrix Factorization.'
      ENDIF
      STOP_STATUS = SETUP_STOP
      RETURN
   ENDIF
   ENDIF ! .NOT.CPU_ULMAT_OK
#endif /* WITH_MKL */

CASE(HYPRE_FLAG) LIBRARY_SELECT
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)

   GAUGE_ROW=0
   IF (ZM%MTYPE==SYMM_INDEFINITE) THEN
      GAUGE_ROW = AC%GAUGE_ROW
      IF (GAUGE_ROW<1) THEN
         WRITE(LU_ERR,'(A,2I8)') 'ERROR: ULMAT could not select an active pressure gauge row for mesh/zone ',NM,IPZ
         STOP_STATUS=SETUP_STOP
         RETURN
      ENDIF
   ENDIF

#ifdef WITH_HYPRE
   IF (ALLOCATED(ZM%HYPRE_ZM%INDICES)) DEALLOCATE(ZM%HYPRE_ZM%INDICES)
#endif

   IF (ZM%MTYPE==SYMM_INDEFINITE) THEN
      ! Pin a row that is still referenced after FV condensation. The legacy final row can be a
      ! redundant identity slot when a cut-cell member has been absorbed into another CV.
      DO IROW=1,ZM%NUNKH
         IF (IROW==GAUGE_ROW) CYCLE
         DO JCOL=1,NNZ_H_MAT(IROW)
            IF (JD_H_MAT(JCOL,IROW)==GAUGE_ROW) D_H_MAT(JCOL,IROW)=0._EB
         ENDDO
      ENDDO
      DO JCOL=1,NNZ_H_MAT(GAUGE_ROW)
         IF (JD_H_MAT(JCOL,GAUGE_ROW)==GAUGE_ROW) THEN
            IF (ABS(D_H_MAT(JCOL,GAUGE_ROW))<=TWO_EPSILON_EB) D_H_MAT(JCOL,GAUGE_ROW)=1._EB
         ELSE
            D_H_MAT(JCOL,GAUGE_ROW)=0._EB
         ENDIF
      ENDDO
   ENDIF
   JD_H_MAT = JD_H_MAT - 1

   ! Attempt Metal GPU GEOM solver setup (metal_gmg / metal_amg / metal_fft_pcg)
   ALLOCATE(ROW_IJK(3, ZM%NUNKH)); ROW_IJK = 0
   DO ICVL_R = 1, ZM%NCVLH_CART
      IR_X = ZM%MESH_IJK(IAXIS, ICVL_R); IR_Y = ZM%MESH_IJK(JAXIS, ICVL_R); IR_Z = ZM%MESH_IJK(KAXIS, ICVL_R)
      IROW_R = MUNKH(IR_X, IR_Y, IR_Z)
      IF (IROW_R >= 1 .AND. IROW_R <= ZM%NUNKH) ROW_IJK(:, IROW_R) = (/IR_X, IR_Y, IR_Z/)
   ENDDO
   IF (CC_IBM) THEN
      DO ICVL_R = ZM%NCVLH_CART + 1, ZM%NCVLH
         IR_X = ZM%MESH_IJK(IAXIS, ICVL_R); IR_Y = ZM%MESH_IJK(JAXIS, ICVL_R); IR_Z = ZM%MESH_IJK(KAXIS, ICVL_R)
         ICC_R = CCVAR(IR_X, IR_Y, IR_Z, CC_IDCC)
         IF (ICC_R > 0) THEN
            DO JCC_R = 1, CUT_CELL(ICC_R)%NCELL
               IROW_R = CUT_CELL(ICC_R)%UNKH(JCC_R)
               IF (IROW_R >= 1 .AND. IROW_R <= ZM%NUNKH) ROW_IJK(:, IROW_R) = (/IR_X, IR_Y, IR_Z/)
            ENDDO
         ENDIF
      ENDDO
   ENDIF
   METAL_ULMAT_OK = APPLE_GEOM_ULMAT_SETUP(NM, IPZ, ZM%NUNKH, NNZ_H_MAT, JD_H_MAT, D_H_MAT, ROW_IJK)
   CPU_ULMAT_OK   = .FALSE.
   IF (.NOT.METAL_ULMAT_OK) THEN
      CPU_ULMAT_OK = FDS_ACCEL_CPU_GEOM_ULMAT_SETUP(NM, IPZ, ZM%NUNKH, NNZ_H_MAT, JD_H_MAT, D_H_MAT, &
                                                    ROW_IJK, (ZM%MTYPE==SYMM_INDEFINITE), GAUGE_ROW, .FALSE.)
   ENDIF
   DEALLOCATE(ROW_IJK)

   IF (.NOT.(METAL_ULMAT_OK .OR. CPU_ULMAT_OK)) THEN
#ifdef WITH_HYPRE
      ALLOCATE( ZM%HYPRE_ZM%INDICES(ZM%NUNKH) )

      ! Follows example in https://github.com/hypre-space/hypre/blob/master/src/examples/ex5f.f

      ! Create matrix
      CALL HYPRE_IJMATRIXCREATE(MPI_COMM_SELF,0,ZM%NUNKH-1,0,ZM%NUNKH-1,ZM%HYPRE_ZM%A_H,HYPRE_IERR)
      CALL HYPRE_IJMATRIXSETOBJECTTYPE(ZM%HYPRE_ZM%A_H,HYPRE_PARCSR,HYPRE_IERR)
      CALL HYPRE_IJMATRIXINITIALIZE(ZM%HYPRE_ZM%A_H,HYPRE_IERR)
      DO IROW=1,ZM%NUNKH
         ZM%HYPRE_ZM%INDICES(IROW)=IROW-1
         CALL HYPRE_IJMATRIXSETVALUES(ZM%HYPRE_ZM%A_H, 1, NNZ_H_MAT(IROW), ZM%HYPRE_ZM%INDICES(IROW), &
                                      JD_H_MAT(1:NNZ_H_MAT(IROW),IROW), D_H_MAT(1:NNZ_H_MAT(IROW),IROW), HYPRE_IERR)
      ENDDO
      CALL HYPRE_IJMATRIXASSEMBLE(ZM%HYPRE_ZM%A_H, HYPRE_IERR)
      CALL HYPRE_IJMATRIXGETOBJECT(ZM%HYPRE_ZM%A_H, ZM%HYPRE_ZM%PARCSR_A_H, HYPRE_IERR)
      ! Create right hand side vector
      CALL HYPRE_IJVECTORCREATE(MPI_COMM_SELF, 0, ZM%NUNKH-1, ZM%HYPRE_ZM%F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORSETOBJECTTYPE(ZM%HYPRE_ZM%F_H, HYPRE_PARCSR, HYPRE_IERR)
      CALL HYPRE_IJVECTORINITIALIZE(ZM%HYPRE_ZM%F_H, HYPRE_IERR)
      ! Create solution vector
      CALL HYPRE_IJVECTORCREATE(MPI_COMM_SELF, 0, ZM%NUNKH-1, ZM%HYPRE_ZM%X_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORSETOBJECTTYPE(ZM%HYPRE_ZM%X_H, HYPRE_PARCSR, HYPRE_IERR)
      CALL HYPRE_IJVECTORINITIALIZE(ZM%HYPRE_ZM%X_H, HYPRE_IERR)
      ! Set values
      CALL HYPRE_IJVECTORSETVALUES(ZM%HYPRE_ZM%F_H, ZM%NUNKH, ZM%HYPRE_ZM%INDICES, ZM%F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORSETVALUES(ZM%HYPRE_ZM%X_H, ZM%NUNKH, ZM%HYPRE_ZM%INDICES, ZM%X_H, HYPRE_IERR)
      ! Assemble vectors
      CALL HYPRE_IJVECTORASSEMBLE(ZM%HYPRE_ZM%F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORASSEMBLE(ZM%HYPRE_ZM%X_H, HYPRE_IERR)
      ! Get rhs and soln objects
      CALL HYPRE_IJVECTORGETOBJECT(ZM%HYPRE_ZM%F_H, ZM%HYPRE_ZM%PAR_F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORGETOBJECT(ZM%HYPRE_ZM%X_H, ZM%HYPRE_ZM%PAR_X_H, HYPRE_IERR)

      ! Create solver (Parallel Compressed Sparse Row Preconditioned Conjugate Gradient)
      CALL HYPRE_PARCSRPCGCREATE(MPI_COMM_SELF, ZM%HYPRE_ZM%SOLVER, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETMAXITER(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_MAXIT, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETTOL(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_TOL, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETTWONORM(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_SETTWONORM, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETPRINTLEVEL(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_SETPRINTLEVEL, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETLOGGING(ZM%HYPRE_ZM%SOLVER, HYPRE_SOLVER_SETLOGGING, HYPRE_IERR)

      ! Set up the Algebraic Multi-Grid (AMG) preconditioner tuned for 3D/2D Poisson systems
      CALL HYPRE_BOOMERAMGCREATE(ZM%HYPRE_ZM%PRECOND, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETPRINTLEVEL(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_SETPRINTLEVEL, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETCOARSENTYPE(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_COARSENINGTYPE_ACTIVE, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETRELAXTYPE(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_SETRELAXTYPE_ACTIVE, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETNUMSWEEPS(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_NUMSWEEPS, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETTOL(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_TOL, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETMAXITER(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_MAXITER, HYPRE_IERR)
#ifdef WITH_HYPRE_GPU
      CALL HYPRE_BOOMERAMGSETSTRONGTHRSHLD(ZM%HYPRE_ZM%PRECOND, &
           MERGE(HYPRE_PRECOND_STRONG_THRES_2D, HYPRE_PRECOND_STRONG_THRES_3D, TWO_D), HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETINTERPTYPE(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_INTERPTYPE, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETPMAXELMTS(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_PMAXELMTS, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETTRUNCFACTOR(ZM%HYPRE_ZM%PRECOND, HYPRE_PRECOND_TRUNC_FACTOR, HYPRE_IERR)
#endif
      IF (.NOT.TWO_D .AND. .NOT.CC_IBM .AND. ZM%NUNKH>=HYPRE_PRECOND_AGG_MIN_UNKH) &
         CALL HYPRE_BOOMERAMGSETAGGNUMLEVELS(ZM%HYPRE_ZM%PRECOND, 1, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETPRECOND(ZM%HYPRE_ZM%SOLVER, HYPRE_PRECOND_ID, ZM%HYPRE_ZM%PRECOND, HYPRE_IERR)
      ! Solver setup
      CALL HYPRE_PARCSRPCGSETUP(ZM%HYPRE_ZM%SOLVER, ZM%HYPRE_ZM%PARCSR_A_H, ZM%HYPRE_ZM%PAR_F_H, ZM%HYPRE_ZM%PAR_X_H, HYPRE_IERR)
#else
      WRITE(LU_ERR,'(A,2I6)') 'ERROR(ULMAT): Metal pressure solver setup failed (HYPRE not enabled) for mesh/zone ',NM,IPZ
      STOP_STATUS = SETUP_STOP
#endif
   ENDIF

   ! Deallocate NNZ_H_MAT, D_H_MAT, JD_H_MAT:
   IF (ALLOCATED(NNZ_H_MAT)) DEALLOCATE(NNZ_H_MAT)
   IF (ALLOCATED(D_H_MAT))   DEALLOCATE(D_H_MAT)
   IF (ALLOCATED(JD_H_MAT))  DEALLOCATE(JD_H_MAT)
#endif /* WITH_HYPRE || WITH_APPLE_SILICON */

CASE(POLY_PCG_FLAG) LIBRARY_SELECT
   TOT_NNZ_H = 0
   DO IROW=1,ZM%NUNKH
      TOT_NNZ_H = TOT_NNZ_H + NNZ_H_MAT(IROW)
   ENDDO
   ALLOCATE(CSR_IA(ZM%NUNKH+1),CSR_GCOLS(MAX(TOT_NNZ_H,1)),CSR_VALS(MAX(TOT_NNZ_H,1)))
   INNZ = 0
   DO IROW=1,ZM%NUNKH
      CSR_IA(IROW) = INNZ + 1
      DO JCOL=1,NNZ_H_MAT(IROW)
         INNZ = INNZ + 1
         CSR_GCOLS(INNZ) = JD_H_MAT(JCOL,IROW)
         CSR_VALS(INNZ)  = D_H_MAT(JCOL,IROW)
      ENDDO
   ENDDO
   CSR_IA(ZM%NUNKH+1) = INNZ + 1
   IF (ZM%MTYPE==SYMM_INDEFINITE) THEN
      IF (ALLOCATED(ZM%POLY_ACTIVE_ROW)) DEALLOCATE(ZM%POLY_ACTIVE_ROW)
      CALL GET_ULMAT_ACTIVE_ROWS(NM,IPZ,ZM%POLY_ACTIVE_ROW,POLY_GAUGE_ROW)
      ZM%POLY_N_ACTIVE = COUNT(ZM%POLY_ACTIVE_ROW)
   ELSE
      IF (ALLOCATED(ZM%POLY_ACTIVE_ROW)) DEALLOCATE(ZM%POLY_ACTIVE_ROW)
      ZM%POLY_N_ACTIVE = ZM%NUNKH
   ENDIF
   POLY_PRESET_ID = POLY_PRESET_FROM_DEG_LOC(POLY_DEGREE)
   CALL POLY_PCG_SELECT_PRESET(POLY_PRESET_ID,POLY_M_DEG,POLY_OMEGA,POLY_COEFFS)
   CALL POLY_DIST_CSR_SETUP(ZM%POLY_CSR,MPI_COMM_SELF,1,ZM%NUNKH,ZM%NUNKH,INNZ,CSR_IA,CSR_GCOLS,CSR_VALS, &
                            POLY_OMEGA,IERR_OUT=POLY_IERR)
   DEALLOCATE(CSR_IA,CSR_GCOLS,CSR_VALS)
   IF (ALLOCATED(NNZ_H_MAT)) DEALLOCATE(NNZ_H_MAT)
   IF (ALLOCATED(D_H_MAT))   DEALLOCATE(D_H_MAT)
   IF (ALLOCATED(JD_H_MAT))  DEALLOCATE(JD_H_MAT)
   IF (POLY_IERR/=0) THEN
      CALL SHUTDOWN('ERROR: POLY_DIST_CSR_SETUP failed in ULMAT_H_MATRIX_SOLVER_SETUP',PROCESS_0_ONLY=.FALSE.)
      RETURN
   ENDIF

END SELECT LIBRARY_SELECT

! Set level MSG to 0 for solution:
IF(CHECK_POISSON) MSGLVL = 0

RETURN
END SUBROUTINE ULMAT_H_MATRIX_SOLVER_SETUP


SUBROUTINE FINISH_ULMAT_SOLVER(NM,FINALIZE_HYPRE)
#ifdef WITH_HYPRE
USE HYPRE_INTERFACE, ONLY: HYPRE_FINALIZE, HYPRE_IERR, HYPRE_IS_INITIALIZED, &
                           HYPRE_PARCSRPCGDESTROY, HYPRE_BOOMERAMGDESTROY, &
                           HYPRE_IJMATRIXDESTROY, HYPRE_IJVECTORDESTROY
#endif

INTEGER, INTENT(IN) :: NM
LOGICAL, INTENT(IN), OPTIONAL :: FINALIZE_HYPRE

! Local variables:
INTEGER :: IPZ,MAXFCT,MNUM,NRHS,ERROR,MSGLVL
LOGICAL :: DO_FINALIZE_HYPRE
TYPE(ZONE_MESH_TYPE), POINTER :: ZM
#ifdef WITH_MKL
INTEGER :: PHASE,PERM(1)
#endif

IF (FREEZE_VELOCITY .OR. SOLID_PHASE_ONLY) RETURN

DO_FINALIZE_HYPRE = .FALSE.
IF (PRESENT(FINALIZE_HYPRE)) DO_FINALIZE_HYPRE = FINALIZE_HYPRE

! Solve:
NRHS   =  1
MAXFCT =  1
MNUM   =  1
ERROR  =  0 ! initialize error flag
MSGLVL =  0 ! print statistical information

CALL POINT_TO_MESH(NM)

! Loop over zones within MESH NM and deallocate ZONE_MESH Pardiso/HYPRE internal arrays.
ZONE_MESH_LOOP: DO IPZ=0,N_ZONE
   ZM=>ZONE_MESH(IPZ)
   CALL APPLE_GEOM_ULMAT_FREE(NM, IPZ)
   CALL FDS_ACCEL_CPU_GEOM_ULMAT_FREE(NM, IPZ)
   IF(ZM%USE_FFT) CYCLE ZONE_MESH_LOOP
   ! Finalize Pardiso:
   IF (ULMAT_SOLVER_LIBRARY==MKL_PARDISO_FLAG) THEN
#ifdef WITH_MKL
      IF (ALLOCATED(ZM%PT_H)) THEN
         PHASE = -1 ! Free memory.
         CALL PARDISO(ZM%PT_H, MAXFCT, MNUM, ZM%MTYPE, PHASE, ZM%NUNKH, &
                      ZM%A_H, ZM%IA_H, ZM%JA_H, PERM, NRHS, IPARM, MSGLVL, ZM%F_H, ZM%X_H, ERROR)
      ENDIF
#endif
   ELSEIF (ULMAT_SOLVER_LIBRARY==HYPRE_FLAG) THEN
#ifdef WITH_HYPRE
      IF (ZM%HYPRE_ZM%SOLVER /= 0) THEN
         CALL HYPRE_PARCSRPCGDESTROY(ZM%HYPRE_ZM%SOLVER,HYPRE_IERR); ZM%HYPRE_ZM%SOLVER = 0
      ENDIF
      IF (ZM%HYPRE_ZM%PRECOND /= 0) THEN
         CALL HYPRE_BOOMERAMGDESTROY(ZM%HYPRE_ZM%PRECOND,HYPRE_IERR); ZM%HYPRE_ZM%PRECOND = 0
      ENDIF
      IF (ZM%HYPRE_ZM%A_H /= 0) THEN
         CALL HYPRE_IJMATRIXDESTROY(ZM%HYPRE_ZM%A_H,HYPRE_IERR); ZM%HYPRE_ZM%A_H = 0
      ENDIF
      IF (ZM%HYPRE_ZM%F_H /= 0) THEN
         CALL HYPRE_IJVECTORDESTROY(ZM%HYPRE_ZM%F_H,HYPRE_IERR); ZM%HYPRE_ZM%F_H = 0
      ENDIF
      IF (ZM%HYPRE_ZM%X_H /= 0) THEN
         CALL HYPRE_IJVECTORDESTROY(ZM%HYPRE_ZM%X_H,HYPRE_IERR); ZM%HYPRE_ZM%X_H = 0
      ENDIF
      ZM%HYPRE_ZM%PARCSR_A_H = 0; ZM%HYPRE_ZM%PAR_F_H = 0; ZM%HYPRE_ZM%PAR_X_H = 0
      IF (ALLOCATED(ZM%HYPRE_ZM%INDICES)) DEALLOCATE(ZM%HYPRE_ZM%INDICES)
#endif
   ELSEIF (ULMAT_SOLVER_LIBRARY==POLY_PCG_FLAG) THEN
      CALL POLY_DIST_CSR_FREE(ZM%POLY_CSR)
      IF (ALLOCATED(ZM%POLY_ACTIVE_ROW)) DEALLOCATE(ZM%POLY_ACTIVE_ROW)
      ZM%POLY_N_ACTIVE = 0
   ENDIF
   IF (ALLOCATED(ZM%A_H))  DEALLOCATE(ZM%A_H)
   IF (ALLOCATED(ZM%IA_H)) DEALLOCATE(ZM%IA_H)
   IF (ALLOCATED(ZM%JA_H)) DEALLOCATE(ZM%JA_H)
   IF (ALLOCATED(ZM%X_H))  DEALLOCATE(ZM%X_H)
   IF (ALLOCATED(ZM%F_H))  DEALLOCATE(ZM%F_H)
   IF (ALLOCATED(ULMAT_ACTIVE_CACHE)) THEN
      ULMAT_ACTIVE_CACHE(IPZ,NM)%VALID = .FALSE.
      ULMAT_ACTIVE_CACHE(IPZ,NM)%GAUGE_ROW = 0
      ULMAT_ACTIVE_CACHE(IPZ,NM)%N_ACTIVE  = 0
      IF (ALLOCATED(ULMAT_ACTIVE_CACHE(IPZ,NM)%ACTIVE_ROW)) DEALLOCATE(ULMAT_ACTIVE_CACHE(IPZ,NM)%ACTIVE_ROW)
   ENDIF
ENDDO ZONE_MESH_LOOP

IF (ULMAT_SOLVER_LIBRARY==HYPRE_FLAG .AND. DO_FINALIZE_HYPRE) THEN
#ifdef WITH_HYPRE
   IF (HYPRE_IS_INITIALIZED) THEN
      CALL HYPRE_FINALIZE(HYPRE_IERR)
      HYPRE_IS_INITIALIZED = .FALSE.
   ENDIF
#endif
ENDIF

RETURN
END SUBROUTINE FINISH_ULMAT_SOLVER

PURE INTEGER FUNCTION POLY_PRESET_FROM_DEG_LOC(DEG) RESULT(PID)
INTEGER, INTENT(IN) :: DEG
SELECT CASE(DEG)
CASE(2);  PID = POLY_PRESET_M2
CASE(3);  PID = POLY_PRESET_M3
CASE(4);  PID = POLY_PRESET_M4
CASE(5);  PID = POLY_PRESET_M5
CASE(6);  PID = POLY_PRESET_M6
CASE(7);  PID = POLY_PRESET_M7
CASE(8);  PID = POLY_PRESET_M8
CASE(9);  PID = POLY_PRESET_M9
CASE(10); PID = POLY_PRESET_M10
CASE DEFAULT; PID = 0
END SELECT
END FUNCTION POLY_PRESET_FROM_DEG_LOC

END MODULE LOCMAT_SOLVER


! ---------------------------------- GLOBAL MATRIX SOLVER --------------------------------------------

MODULE GLOBMAT_SOLVER

! Module that contains global matrix vector builds for Poisson equation on gas-cells only when PRES_ON_WHOLE_DOMAIN=.FALSE.
! Builds Matrices and RHS entries per MPI process in parallel.
! Calls MKL sparse cluster solver or Pardiso for the time being.

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
USE COMP_FUNCTIONS, ONLY: SHUTDOWN
USE COMPLEX_GEOMETRY, ONLY : CALL_FOR_GLMAT, CC_CGSC,CC_FGSC, CC_UNKH, CC_NCVARS, CC_IDCC, &
                             NM_START,CALL_FROM_GLMAT_SETUP
USE CC_SCALARS, ONLY :   GET_BOUNDFACE_GEOM_INFO_H, ADD_INPLACE_NNZ_H_WHLDOM, &
                         COPY_CC_MUNKH_TO_UNKH, COPY_CC_UNKH_TO_HS
USE PRES_POLY_PCG, ONLY: MAX_POLY_DEG,POLY_PRESET_M2,POLY_PRESET_M3,POLY_PRESET_M4,POLY_PRESET_M5, &
                         POLY_PRESET_M6,POLY_PRESET_M7,POLY_PRESET_M8,POLY_PRESET_M9,POLY_PRESET_M10, &
                         POLY_PCG_SELECT_PRESET,POLY_DIST_CSR_SETUP,POLY_DIST_CSR_SOLVE,POLY_DIST_CSR_FREE
USE APPLE_GPU, ONLY :    APPLE_GEOM_UGLMAT_SETUP, APPLE_GEOM_UGLMAT_SOLVE, APPLE_GEOM_UGLMAT_FREE, &
                         APPLE_GEOM_UGLMAT_GET_CSR
USE FDS_ACCEL, ONLY :    FDS_ACCEL_CPU_GEOM_MODE, FDS_ACCEL_CPU_GEOM_UGLMAT_SETUP, &
                         FDS_ACCEL_CPU_GEOM_UGLMAT_SOLVE, FDS_ACCEL_CPU_GEOM_UGLMAT_FREE, &
                         FDS_ACCEL_CPU_GEOM_UGLMAT_GET_CSR

#ifdef WITH_MKL
USE MKL_CLUSTER_SPARSE_SOLVER
#endif /* WITH_MKL */

IMPLICIT NONE (TYPE,EXTERNAL)

! These definitions are the same as geom.f90:
INTEGER,  PARAMETER :: NGUARD= 2 ! Two layers of guard-cells.

! Media definition parameters, same numerical values as in geom.f90:
INTEGER,  PARAMETER :: IS_GASPHASE  = -1
INTEGER,  PARAMETER :: IS_CUTCFE    =  0
INTEGER,  PARAMETER :: IS_SOLID     =  1
INTEGER,  PARAMETER :: IS_UNDEFINED =-11

! Cartesian Cell centered variables, case CC_IBM=.FALSE.:
INTEGER,  PARAMETER :: IS_CGSC   = 1 ! Face media type: IS_GASPHASE, IS_SOLID or IS_CUTCFE.
INTEGER,  PARAMETER :: IS_UNKH   = 2 ! H unknown number.
INTEGER,  PARAMETER :: IS_NCVARS = 2 ! Number of face variables in MESHES(NM)%CCVAR.
INTEGER,  PARAMETER :: IS_WALLT  = 100 ! Wall cell type.

INTEGER, SAVE :: ILO_CELL,IHI_CELL,JLO_CELL,JHI_CELL,KLO_CELL,KHI_CELL
INTEGER, SAVE :: ILO_FACE,IHI_FACE,JLO_FACE,JHI_FACE,KLO_FACE,KHI_FACE

! Cartesian Cell centered variables, actual case initialized as CC_IBM=.FALSE.:
INTEGER :: CGSC=IS_CGSC, UNKH=IS_UNKH, NCVARS=IS_NCVARS

! Define CC pointers:
TYPE(CC_CUTCELL_TYPE), POINTER :: CC


! Pardiso or Sparse cluster solver IPARM and message level:
#ifdef WITH_MKL
INTEGER, ALLOCATABLE :: IPARM( : )
#endif
INTEGER, SAVE :: MSGLVL = 0  ! 0 no messages, 1 print statistical information

! Factor to drop DY in cylindrical axisymmetric coordinates.
REAL(EB), SAVE :: CYL_FCT

! Pressure zone loops index:
INTEGER :: IPZ, N_ZONE_GLOBMAT

! Handle for ZONE_SOLVER array entries:
TYPE(ZONE_SOLVE_TYPE), POINTER :: ZSL

! Communicator for each zone:
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON) || defined(WITH_MKL)
TYPE ZSL_COMM_TYPE
   TYPE(MPI_COMM) :: COMM
END TYPE ZSL_COMM_TYPE
TYPE(ZSL_COMM_TYPE), ALLOCATABLE, DIMENSION(:) :: ZSL_COMM
#endif

TYPE H_RESTORE_TYPE
   REAL(EB), ALLOCATABLE, DIMENSION(:,:,:) :: H_RESTORE
END TYPE H_RESTORE_TYPE
TYPE(H_RESTORE_TYPE), ALLOCATABLE, DIMENSION(:), SAVE :: H_RESTORE_MESHES

! Matrix types:
INTEGER, PARAMETER :: SYMM_INDEFINITE       =-2
INTEGER, PARAMETER :: SYMM_POSITIVE_DEFINITE= 2

!#define SINGLE_PRECISION_PSN_SOLVE

! Timing variable:
REAL(EB):: TNOW

PRIVATE

PUBLIC GLMAT_SOLVER_SETUP,GLMAT_SOLVER,COPY_H_OMESH_TO_MESH,FINISH_GLMAT_SOLVER,PRESSURE_SOLVER_CHECK_RESIDUALS_U

CONTAINS

! --------------------------- COMPUTE_GUARD_CELL_INDEXES -----------------------

PURE SUBROUTINE COMPUTE_GUARD_CELL_INDEXES(IOR_IN, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)
! Compute the guard cell location in the neighboring mesh based on orientation
INTEGER, INTENT(IN) :: IOR_IN, IIO, JJO, KKO
INTEGER, INTENT(OUT) :: II_NOM, JJ_NOM, KK_NOM

SELECT CASE(IOR_IN)
CASE( IAXIS); II_NOM = IIO + 1; JJ_NOM = JJO; KK_NOM = KKO
CASE(-IAXIS); II_NOM = IIO - 1; JJ_NOM = JJO; KK_NOM = KKO
CASE( JAXIS); II_NOM = IIO; JJ_NOM = JJO + 1; KK_NOM = KKO
CASE(-JAXIS); II_NOM = IIO; JJ_NOM = JJO - 1; KK_NOM = KKO
CASE( KAXIS); II_NOM = IIO; JJ_NOM = JJO; KK_NOM = KKO + 1
CASE(-KAXIS); II_NOM = IIO; JJ_NOM = JJO; KK_NOM = KKO - 1
END SELECT

END SUBROUTINE COMPUTE_GUARD_CELL_INDEXES

! --------------------------- REG_INTERP_WALL_DISTANCES -----------------------

SUBROUTINE REG_INTERP_WALL_DISTANCES(IOR,IIG,JJG,KKG,NOM,IIO,JJO,KKO,D_INT,D_EXT)

INTEGER, INTENT(IN) :: IOR,IIG,JJG,KKG,NOM,IIO,JJO,KKO
REAL(EB), INTENT(OUT) :: D_INT,D_EXT
INTEGER :: X1AXIS,ICC_EXT,IO,IO2
REAL(EB) :: XF,XFN,XCN
TYPE(MESH_TYPE), POINTER :: M2

! Distances are computed in each mesh's OWN frame so the result is correct for both physically
! adjacent (refinement) seams and periodic wrap-around seams (single- or multi-mesh).
M2 => MESHES(NOM); X1AXIS = ABS(IOR)
IO  = MERGE(1,0,IOR>0)   ! Local seam-face index shift: low boundary (IOR>0) uses the cell's low face.
IO2 = 1 - IO             ! Neighbor seam-face is on the opposite side of the neighbor cell.
SELECT CASE(X1AXIS)
CASE(IAXIS); XF=X(IIG-IO); D_INT=ABS(XC(IIG)-XF); XFN=M2%X(IIO-IO2); XCN=M2%XC(IIO)
CASE(JAXIS); XF=Y(JJG-IO); D_INT=ABS(YC(JJG)-XF); XFN=M2%Y(JJO-IO2); XCN=M2%YC(JJO)
CASE(KAXIS); XF=Z(KKG-IO); D_INT=ABS(ZC(KKG)-XF); XFN=M2%Z(KKO-IO2); XCN=M2%ZC(KKO)
END SELECT
IF (CC_IBM) THEN
   ICC_EXT = M2%CCVAR(IIO,JJO,KKO,CC_IDCC)
   IF (ICC_EXT>0) XCN = M2%CUT_CELL(ICC_EXT)%XYZCEN(X1AXIS,1)
ENDIF
D_EXT = ABS(XCN-XFN)

END SUBROUTINE REG_INTERP_WALL_DISTANCES

! --------------------------- SAVE_HS_FOR_SETUP ----------------------------------

SUBROUTINE SAVE_HS_FOR_SETUP
INTEGER :: NM
CALL DEALLOCATE_H_RESTORE_STORAGE; ALLOCATE(H_RESTORE_MESHES(LOWER_MESH_INDEX:UPPER_MESH_INDEX))
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   ALLOCATE(H_RESTORE_MESHES(NM)%H_RESTORE(LBOUND(MESHES(NM)%HS,1):UBOUND(MESHES(NM)%HS,1), &
                                           LBOUND(MESHES(NM)%HS,2):UBOUND(MESHES(NM)%HS,2), &
                                           LBOUND(MESHES(NM)%HS,3):UBOUND(MESHES(NM)%HS,3)))
   H_RESTORE_MESHES(NM)%H_RESTORE = MESHES(NM)%HS
ENDDO
END SUBROUTINE SAVE_HS_FOR_SETUP

! --------------------------- RESTORE_HS_AFTER_SETUP -----------------------------

SUBROUTINE RESTORE_HS_AFTER_SETUP
INTEGER :: NM
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   MESHES(NM)%HS = H_RESTORE_MESHES(NM)%H_RESTORE
ENDDO
CALL DEALLOCATE_H_RESTORE_STORAGE
END SUBROUTINE RESTORE_HS_AFTER_SETUP

! --------------------------- DEALLOCATE_H_RESTORE_STORAGE -----------------------

SUBROUTINE DEALLOCATE_H_RESTORE_STORAGE
INTEGER :: NM
IF (.NOT.ALLOCATED(H_RESTORE_MESHES)) RETURN
DO NM=LBOUND(H_RESTORE_MESHES,1),UBOUND(H_RESTORE_MESHES,1)
   IF (ALLOCATED(H_RESTORE_MESHES(NM)%H_RESTORE)) DEALLOCATE(H_RESTORE_MESHES(NM)%H_RESTORE)
ENDDO
DEALLOCATE(H_RESTORE_MESHES)
END SUBROUTINE DEALLOCATE_H_RESTORE_STORAGE

! --------------------------- GLMAT_SOLVER -------------------------------------

SUBROUTINE GLMAT_SOLVER(T,DT)

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE CC_SCALARS, ONLY : GET_CUTCELL_HP,GET_PRES_CFACE_BCS,GET_FH_FROM_PRHS_AND_BCS, &
                       BEGIN_FV_L2_PRESSURE_RHS,END_FV_L2_PRESSURE_RHS, &
                       GATHER_FV_L2_PRESSURE_SOLUTION,GET_FV_L2_PRESSURE_VALUE,GET_CUTCELL_RHOP
USE TYPES, ONLY: CC_FV_TYPE
USE MPI_F08
#ifdef WITH_HYPRE
USE HYPRE_INTERFACE
#endif

REAL(EB), INTENT(IN) :: T,DT

! Local Variables:
INTEGER :: MAXFCT, MNUM, NRHS, ERROR
#if defined(WITH_MKL) || defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
LOGICAL :: ACCEL_UGLMAT_SOLVED
#endif
#ifdef WITH_HYPRE
INTEGER :: FB_N, FB_NNZ, FB_R, FB_S, FB_E, FB_NC, FB_NC_ARR(1), FB_ROW_ARR(1)
INTEGER, ALLOCATABLE :: FB_RP(:), FB_CI(:)
REAL(EB), ALLOCATABLE :: FB_VAL(:)
LOGICAL :: FB_GOT_CSR
#endif
#ifdef WITH_MKL
INTEGER :: PERM(1), PHASE
#endif
INTEGER :: NM, IW, IIG, JJG, KKG, IOR, IROW, I, J, K, ICC, JCC, ICV, L
TYPE (WALL_TYPE), POINTER :: WC
TYPE (EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(CC_FV_TYPE), POINTER :: FV
REAL(EB), POINTER, DIMENSION(:,:,:)   :: HP,RHOP
REAL(EB) :: SUM_FH(2), SUM_XH(2), SUM_GAUGE(2), MEAN_FH, MEAN_XH, SHIFT_H, VOL, RHO_CC, KRES_CC,HVAL,POLY_REL
INTEGER :: IERR,POLY_PRESET_ID,POLY_ITERS,POLY_SPMVS,POLY_ERR

! INTEGER  :: JCOL
! REAL(EB) :: LHS
! CHARACTER(30) :: FILE_NAME
! INTEGER :: ICC, IERR

IF (CC_IBM) CALL_FOR_GLMAT = .TRUE.
! Fixed velocity soln. i.e. PERIODIC_TEST=102 => FREEZE_VELOCITY=.TRUE.
IF (FREEZE_VELOCITY .OR. SOLID_PHASE_ONLY) RETURN
TNOW=CURRENT_TIME()

! Solve:
NRHS   =  1
MAXFCT =  1
MNUM   =  1
ERROR  =  0 ! initialize error flag

! Pressure BCs:
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)
   ! Pressure Boundary conditions due to CFACES change BXS, BXF, BYS, BYF.. in external CFACES, and
   CALL GET_PRES_CFACE_BCS(NM,T,DT)
ENDDO

IPZ_LOOP : DO IPZ=0,N_ZONE_GLOBMAT

   ZSL => ZONE_SOLVE(IPZ)

   IF (ZSL%NUNKH_TOTAL==0) CYCLE

   ! Define rhs F_H, here we use Source and BCs populated on PRESSURE_SOLVER:
   ZSL%F_H = 0._EB
   IF (UGLMAT_SOLVER_LIBRARY/=POLY_PCG_FLAG) ZSL%X_H = 0._EB
   CALL BEGIN_FV_L2_PRESSURE_RHS(ZSL%NUNKH_TOTAL,IPZ)

   ! Main Mesh Loop:
   MESH_LOOP_1 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      ! A zero-row rank can still own a mesh whose cells deposit into FV_L2_FH_REMOTE
      ! via ADD_FV_L2_PRESSURE_RHS. L2 must enter GET_FH so those deposits happen.
      ! Non-L2 has no remote buffer, so the skip stays.
      IF (ZSL%NUNKH_LOCAL==0 .AND. .NOT.CC_IBM) CYCLE
      CALL POINT_TO_MESH(NM)
      ! Build FH(:):
      CALL GET_FH_FROM_PRHS_AND_BCS(NM,DT,CYL_FCT,UNKH,ZSL%NUNKH_LOCAL,IPZ,ZSL%F_H)
   ENDDO MESH_LOOP_1
   CALL END_FV_L2_PRESSURE_RHS(IPZ,ZSL%F_H)

   IF (ZSL%MTYPE==SYMM_INDEFINITE) THEN
      SUM_FH = 0._EB; MEAN_FH = 0._EB
      WHOLE_DOM_IF1 : IF(.NOT.PRES_ON_WHOLE_DOMAIN .AND. &
                         (.NOT.CC_IBM)) THEN
         ! Sum source F_H by Pressure Zone:
         DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
            CALL POINT_TO_MESH(NM)
            DO L=MESHES(NM)%H_RPTR(IPZ),MESHES(NM)%H_RPTR(IPZ+1)-1
               I=MESHES(NM)%H_REG(IAXIS,L); J=MESHES(NM)%H_REG(JAXIS,L); K=MESHES(NM)%H_REG(KAXIS,L)
               IROW = CCVAR(I,J,K,UNKH) - ZSL%UNKH_IND(NM_START)
               SUM_FH(1) = SUM_FH(1) + ZSL%F_H(IROW)
               SUM_FH(2) = SUM_FH(2) + 1._EB
            ENDDO
            DO L=MESHES(NM)%H_CPTR(IPZ),MESHES(NM)%H_CPTR(IPZ+1)-1
               CC => CUT_CELL(MESHES(NM)%H_CUT(L))
               IROW = CC%UNKH(1) - ZSL%UNKH_IND(NM_START)
               SUM_FH(1) = SUM_FH(1) + ZSL%F_H(IROW)
               SUM_FH(2) = SUM_FH(2) + 1._EB
            ENDDO
         ENDDO
         IF (N_MPI_PROCESSES>1) CALL MPI_ALLREDUCE(MPI_IN_PLACE,SUM_FH(1),2,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,IERR)
         ! Compute arithmetic mean by pressure zone:
         MEAN_FH = SUM_FH(1)/(SUM_FH(2)+TWENTY_EPSILON_EB)
         ! Substract Mean:
         ZSL%F_H = ZSL%F_H - MEAN_FH
      ELSE WHOLE_DOM_IF1
         SUM_FH(1) = SUM(ZSL%F_H(1:ZSL%NUNKH_LOCAL))
         SUM_FH(2) = SUM_FH(1)
         IF (N_MPI_PROCESSES>1) CALL MPI_ALLREDUCE(SUM_FH(1),SUM_FH(2),1,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,IERR)
         MEAN_FH = SUM_FH(2)/REAL(ZSL%NUNKH_TOTAL,EB)
         ! Substract Mean:
         ZSL%F_H = ZSL%F_H - MEAN_FH
      ENDIF WHOLE_DOM_IF1
   ENDIF
   ! WRITE(LU_ERR,*) 'SUM_FH=',SUM(F_H),H_MATRIX_INDEFINITE

   LIBRARY_SELECT: SELECT CASE(UGLMAT_SOLVER_LIBRARY)
   CASE(MKL_CPARDISO_FLAG) LIBRARY_SELECT
#ifdef WITH_MKL
   ACCEL_UGLMAT_SOLVED = .FALSE.
   IF (FDS_ACCEL_CPU_GEOM_MODE() /= 0) THEN
      IF (ZSL%NUNKH_LOCAL > 0) THEN
         ACCEL_UGLMAT_SOLVED = FDS_ACCEL_CPU_GEOM_UGLMAT_SOLVE(IPZ, ZSL%NUNKH_LOCAL, ZSL%F_H, ZSL%X_H)
      ELSE
         ACCEL_UGLMAT_SOLVED = .TRUE.
      ENDIF
      IF (N_MPI_PROCESSES > 1) THEN
         CALL MPI_ALLREDUCE(MPI_IN_PLACE, ACCEL_UGLMAT_SOLVED, 1, MPI_LOGICAL, MPI_LAND, MPI_COMM_WORLD, IERR)
      ENDIF
   ENDIF
   IF (.NOT.ACCEL_UGLMAT_SOLVED) THEN
   ! Dump local low an high rows assembled by this process in IPARM:
   IPARM(41) = ZSL%LOWER_ROW
   IPARM(42) = ZSL%UPPER_ROW
   IF (ZSL%MTYPE==SYMM_POSITIVE_DEFINITE) THEN
      IPARM(11) = 0
      IPARM(13) = 0
   ELSE
      IPARM(11) = 1
      IPARM(13) = 1
   ENDIF
   IF (.NOT.ALLOCATED(ZSL%PT_H)) THEN
      CALL FDS_ACCEL_CPU_GEOM_UGLMAT_FREE(IPZ)
      ALLOCATE(ZSL%PT_H(64))
      DO I=1,64
         ZSL%PT_H(I)%DUMMY = 0
      ENDDO
      PHASE = 11
#ifdef SINGLE_PRECISION_PSN_SOLVE
      CALL CLUSTER_SPARSE_SOLVER(ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
      ZSL%A_H_FB, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H_FB, ZSL%X_H_FB, MPI_COMM_WORLD, ERROR)
      PHASE = 22
      CALL CLUSTER_SPARSE_SOLVER(ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
      ZSL%A_H_FB, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H_FB, ZSL%X_H_FB, MPI_COMM_WORLD, ERROR)
#else
      CALL CLUSTER_SPARSE_SOLVER(ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
      ZSL%A_H, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H, ZSL%X_H, MPI_COMM_WORLD, ERROR)
      PHASE = 22
      CALL CLUSTER_SPARSE_SOLVER(ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
      ZSL%A_H, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H, ZSL%X_H, MPI_COMM_WORLD, ERROR)
#endif
   ENDIF
   !.. Back substitution and iterative refinement
   PHASE    = 33 ! only solving
#ifdef SINGLE_PRECISION_PSN_SOLVE
   ZSL%F_H_FB(1:ZSL%NUNKH_LOCAL) = REAL(ZSL%F_H(1:ZSL%NUNKH_LOCAL),FB)
   ZSL%X_H_FB(1:ZSL%NUNKH_LOCAL) = 0._FB
   CALL CLUSTER_SPARSE_SOLVER(ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
   ZSL%A_H_FB, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H_FB, ZSL%X_H_FB, MPI_COMM_WORLD, ERROR)
   ZSL%X_H(1:ZSL%NUNKH_LOCAL) = REAL(ZSL%X_H_FB(1:ZSL%NUNKH_LOCAL),EB)
#else
   CALL CLUSTER_SPARSE_SOLVER(ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
   ZSL%A_H, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H, ZSL%X_H, MPI_COMM_WORLD, ERROR)
#endif
IF (ERROR /= 0 .AND. MY_RANK==0) WRITE(LU_ERR,*) 'GLMAT_SOLVER: The following ERROR was detected: ', ERROR
   ENDIF
#endif

   CASE(HYPRE_FLAG) LIBRARY_SELECT
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
   IF (ZSL%MTYPE==SYMM_INDEFINITE .AND. ZSL%UPPER_ROW==ZSL%NUNKH_TOTAL) ZSL%F_H(MAX(ZSL%NUNKH_LOCAL,1)) = 0._EB
   ! Solve the system using Metal GPU, portable CPU GEOM solver (single-rank), or HYPRE:
   IF(ZSL%NUNKH_LOCAL > 0) THEN
      ACCEL_UGLMAT_SOLVED = APPLE_GEOM_UGLMAT_SOLVE(IPZ, ZSL%NUNKH_LOCAL, ZSL%F_H, ZSL%X_H)
      IF (.NOT.ACCEL_UGLMAT_SOLVED) THEN
         ACCEL_UGLMAT_SOLVED = FDS_ACCEL_CPU_GEOM_UGLMAT_SOLVE(IPZ, ZSL%NUNKH_LOCAL, ZSL%F_H, ZSL%X_H)
      ENDIF
      IF (.NOT.ACCEL_UGLMAT_SOLVED) THEN
#ifdef WITH_HYPRE
         IF (.NOT.ALLOCATED(ZSL%HYPRE_ZSL%INDICES)) THEN
            FB_GOT_CSR = FDS_ACCEL_CPU_GEOM_UGLMAT_GET_CSR(IPZ, FB_N, FB_NNZ, FB_RP, FB_CI, FB_VAL)
            IF (FB_GOT_CSR) THEN
               CALL FDS_ACCEL_CPU_GEOM_UGLMAT_FREE(IPZ)
            ELSE
               FB_GOT_CSR = APPLE_GEOM_UGLMAT_GET_CSR(IPZ, FB_N, FB_NNZ, FB_RP, FB_CI, FB_VAL)
               IF (FB_GOT_CSR) CALL APPLE_GEOM_UGLMAT_FREE(IPZ)
            ENDIF
            IF (FB_GOT_CSR) THEN
               ALLOCATE( ZSL%HYPRE_ZSL%INDICES(MAX(1,ZSL%NUNKH_LOCAL)) )
               CALL HYPRE_IJMATRIXCREATE(ZSL_COMM(IPZ)%COMM,ZSL%LOWER_ROW-1,ZSL%UPPER_ROW-1,&
                                         ZSL%LOWER_ROW-1,ZSL%UPPER_ROW-1,ZSL%HYPRE_ZSL%A_H,HYPRE_IERR)
               CALL HYPRE_IJMATRIXSETOBJECTTYPE(ZSL%HYPRE_ZSL%A_H,HYPRE_PARCSR,HYPRE_IERR)
               CALL HYPRE_IJMATRIXINITIALIZE(ZSL%HYPRE_ZSL%A_H,HYPRE_IERR)
               DO FB_R=1,ZSL%NUNKH_LOCAL
                  ZSL%HYPRE_ZSL%INDICES(FB_R)=ZSL%LOWER_ROW+FB_R-2
                  FB_S = FB_RP(FB_R) + 1
                  FB_E = FB_RP(FB_R + 1)
                  FB_NC = FB_E - FB_S + 1
                  IF (FB_NC > 0) THEN
                     FB_NC_ARR(1)  = FB_NC
                     FB_ROW_ARR(1) = ZSL%HYPRE_ZSL%INDICES(FB_R)
                     CALL HYPRE_IJMATRIXSETVALUES(ZSL%HYPRE_ZSL%A_H, 1, FB_NC_ARR, FB_ROW_ARR, &
                                                  FB_CI(FB_S:FB_E), FB_VAL(FB_S:FB_E), HYPRE_IERR)
                  ENDIF
               ENDDO
               DEALLOCATE(FB_RP, FB_CI, FB_VAL)
               CALL HYPRE_IJMATRIXASSEMBLE(ZSL%HYPRE_ZSL%A_H, HYPRE_IERR)
               CALL HYPRE_IJMATRIXGETOBJECT(ZSL%HYPRE_ZSL%A_H, ZSL%HYPRE_ZSL%PARCSR_A_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORCREATE(ZSL_COMM(IPZ)%COMM, ZSL%LOWER_ROW-1, ZSL%UPPER_ROW-1, ZSL%HYPRE_ZSL%F_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORSETOBJECTTYPE(ZSL%HYPRE_ZSL%F_H, HYPRE_PARCSR, HYPRE_IERR)
               CALL HYPRE_IJVECTORINITIALIZE(ZSL%HYPRE_ZSL%F_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORCREATE(ZSL_COMM(IPZ)%COMM, ZSL%LOWER_ROW-1, ZSL%UPPER_ROW-1, ZSL%HYPRE_ZSL%X_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORSETOBJECTTYPE(ZSL%HYPRE_ZSL%X_H, HYPRE_PARCSR, HYPRE_IERR)
               CALL HYPRE_IJVECTORINITIALIZE(ZSL%HYPRE_ZSL%X_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORSETVALUES(ZSL%HYPRE_ZSL%F_H, ZSL%NUNKH_LOCAL, ZSL%HYPRE_ZSL%INDICES, ZSL%F_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORSETVALUES(ZSL%HYPRE_ZSL%X_H, ZSL%NUNKH_LOCAL, ZSL%HYPRE_ZSL%INDICES, ZSL%X_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORASSEMBLE(ZSL%HYPRE_ZSL%F_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORASSEMBLE(ZSL%HYPRE_ZSL%X_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORGETOBJECT(ZSL%HYPRE_ZSL%F_H, ZSL%HYPRE_ZSL%PAR_F_H, HYPRE_IERR)
               CALL HYPRE_IJVECTORGETOBJECT(ZSL%HYPRE_ZSL%X_H, ZSL%HYPRE_ZSL%PAR_X_H, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGCREATE(ZSL_COMM(IPZ)%COMM, ZSL%HYPRE_ZSL%SOLVER, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGSETMAXITER(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_MAXIT, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGSETTOL(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_TOL, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGSETTWONORM(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_SETTWONORM, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGSETPRINTLEVEL(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_SETPRINTLEVEL, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGSETLOGGING(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_SETLOGGING, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGCREATE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETPRINTLEVEL(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_SETPRINTLEVEL, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETCOARSENTYPE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_COARSENINGTYPE_ACTIVE, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETRELAXTYPE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_SETRELAXTYPE_ACTIVE, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETNUMSWEEPS(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_NUMSWEEPS, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETTOL(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_TOL, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETMAXITER(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_MAXITER, HYPRE_IERR)
#ifdef WITH_HYPRE_GPU
               CALL HYPRE_BOOMERAMGSETSTRONGTHRSHLD(ZSL%HYPRE_ZSL%PRECOND, &
                    MERGE(HYPRE_PRECOND_STRONG_THRES_2D, HYPRE_PRECOND_STRONG_THRES_3D, TWO_D), HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETINTERPTYPE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_INTERPTYPE, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETPMAXELMTS(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_PMAXELMTS, HYPRE_IERR)
               CALL HYPRE_BOOMERAMGSETTRUNCFACTOR(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_TRUNC_FACTOR, HYPRE_IERR)
#endif
               IF (.NOT.TWO_D .AND. .NOT.CC_IBM .AND. ZSL%NUNKH_TOTAL>=HYPRE_PRECOND_AGG_MIN_UNKH) &
                  CALL HYPRE_BOOMERAMGSETAGGNUMLEVELS(ZSL%HYPRE_ZSL%PRECOND, 1, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGSETPRECOND(ZSL%HYPRE_ZSL%SOLVER, HYPRE_PRECOND_ID, ZSL%HYPRE_ZSL%PRECOND, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGSETUP(ZSL%HYPRE_ZSL%SOLVER, ZSL%HYPRE_ZSL%PARCSR_A_H,&
                                       ZSL%HYPRE_ZSL%PAR_F_H, ZSL%HYPRE_ZSL%PAR_X_H, HYPRE_IERR)
            ENDIF
         ENDIF
         IF (.NOT.ALLOCATED(ZSL%HYPRE_ZSL%INDICES)) THEN
            WRITE(LU_ERR,'(A,I6)') 'ERROR(UGLMAT): Accelerated pressure solver failed to converge for zone ',IPZ
            ZSL%X_H = 0._EB
            STOP_STATUS = USER_STOP
         ELSE
            CALL HYPRE_IJVECTORSETVALUES(ZSL%HYPRE_ZSL%F_H, ZSL%NUNKH_LOCAL, ZSL%HYPRE_ZSL%INDICES, ZSL%F_H, HYPRE_IERR)
            CALL HYPRE_IJVECTORASSEMBLE(ZSL%HYPRE_ZSL%F_H, HYPRE_IERR)
            CALL HYPRE_PARCSRPCGSOLVE(ZSL%HYPRE_ZSL%SOLVER, ZSL%HYPRE_ZSL%PARCSR_A_H, ZSL%HYPRE_ZSL%PAR_F_H, &
                                      ZSL%HYPRE_ZSL%PAR_X_H, HYPRE_IERR)
            IF (CHECK_POISSON .AND. HYPRE_SOLVER_SETPRINTLEVEL>0) THEN
               CALL HYPRE_PARCSRPCGGETNUMITERATIONS(ZSL%HYPRE_ZSL%SOLVER, ZSL%HYPRE_ZSL%NUM_ITERATIONS, HYPRE_IERR)
               CALL HYPRE_PARCSRPCGGETFINALRELATIVE(ZSL%HYPRE_ZSL%SOLVER, ZSL%HYPRE_ZSL%FINAL_RES_NORM, HYPRE_IERR)
            ENDIF
            CALL HYPRE_IJVECTORGETVALUES(ZSL%HYPRE_ZSL%X_H, ZSL%NUNKH_LOCAL, ZSL%HYPRE_ZSL%INDICES, ZSL%X_H, HYPRE_IERR)
         ENDIF
#else
         WRITE(LU_ERR,'(A,I6)') 'ERROR(UGLMAT): Accelerated pressure solver failed to converge for zone ',IPZ
         ZSL%X_H = 0._EB
         STOP_STATUS = USER_STOP
#endif
      ENDIF
   ENDIF
#endif

   CASE(POLY_PCG_FLAG) LIBRARY_SELECT
   POLY_PRESET_ID = POLY_PRESET_FROM_DEG_GLOB(POLY_DEGREE)
   CALL POLY_DIST_CSR_SOLVE(ZSL%POLY_CSR,POLY_PRESET_ID,ZSL%F_H(1:ZSL%NUNKH_LOCAL),ZSL%X_H(1:ZSL%NUNKH_LOCAL), &
                            POLY_TOL,POLY_MAXIT,(ZSL%MTYPE==SYMM_INDEFINITE),.FALSE., &
                            POLY_ITERS,POLY_SPMVS,POLY_REL,POLY_ERR)
   IF (POLY_ERR<0 .AND. MY_RANK==0) WRITE(LU_ERR,'(A,2I6)') 'GLMAT_SOLVER POLY_PCG error: ',IPZ,POLY_ERR
   IF (GLMAT_VERBOSE .AND. MY_RANK==0) THEN
      WRITE(LU_ERR,'(A,I4,A,I5,A,I6,A,ES10.3)') 'GLMAT POLY_PCG IPZ=',IPZ,' iters=',POLY_ITERS, &
         ' spmvs=',POLY_SPMVS,' rel_res=',POLY_REL
   ENDIF

   END SELECT LIBRARY_SELECT

   IF (ZSL%MTYPE==SYMM_INDEFINITE) THEN
      IF ((.NOT.PRES_ON_WHOLE_DOMAIN .OR. N_ZONE<=1) .AND. PERIODIC_TEST/=7 .AND. &
          (.NOT.CC_IBM .OR. CC_CV_H_PER_MEMBER)) THEN
         ! In the case of periodic test 7, we don't want to apply the gauge shift assuming P_mean=0, here H_mean=0.
         ! Apply the physical-pressure gauge directly when it is well-defined.
         SUM_GAUGE = 0._EB
         DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
            CALL POINT_TO_MESH(NM)
            IF (PREDICTOR) THEN; RHOP => RHO; ELSE; RHOP => RHOS; ENDIF
            DO L=MESHES(NM)%H_RPTR(IPZ),MESHES(NM)%H_RPTR(IPZ+1)-1
               I=MESHES(NM)%H_REG(IAXIS,L); J=MESHES(NM)%H_REG(JAXIS,L); K=MESHES(NM)%H_REG(KAXIS,L)
               IROW = CCVAR(I,J,K,UNKH) - ZSL%UNKH_IND(NM_START)
               VOL = ((1._EB-CYL_FCT)*DY(J) + CYL_FCT*RC(I))*DX(I)*DZ(K)
               SUM_GAUGE(1) = SUM_GAUGE(1) + VOL*RHOP(I,J,K)*(KRES(I,J,K)+ZSL%X_H(IROW))
               SUM_GAUGE(2) = SUM_GAUGE(2) + VOL*RHOP(I,J,K)
            ENDDO
            FV => MESHES(NM)%FV
            DO L=MESHES(NM)%H_CPTR(IPZ),MESHES(NM)%H_CPTR(IPZ+1)-1
               ICC=MESHES(NM)%H_CUT(L)
               IROW = CUT_CELL(ICC)%UNKH(1) - ZSL%UNKH_IND(NM_START)
               DO JCC=1,CUT_CELL(ICC)%NCELL
                  RHO_CC = GET_CUTCELL_RHOP(NM,ICC,JCC,MERGE(1._EB,0._EB,PREDICTOR))
                  VOL = CUT_CELL(ICC)%VOLUME(JCC)
                  ICV = CUT_CELL(ICC)%IG(JCC); KRES_CC = 0._EB
                  IF (ICV>=1) KRES_CC = FV%CV%KRES(ICV)
                  SUM_GAUGE(1) = SUM_GAUGE(1) + VOL*RHO_CC*(KRES_CC+ZSL%X_H(IROW))
                  SUM_GAUGE(2) = SUM_GAUGE(2) + VOL*RHO_CC
               ENDDO
            ENDDO
         ENDDO
         IF (N_MPI_PROCESSES>1) CALL MPI_ALLREDUCE(MPI_IN_PLACE,SUM_GAUGE(1),2,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,IERR)
         SHIFT_H = SUM_GAUGE(1)/(SUM_GAUGE(2)+TWENTY_EPSILON_EB)
         ZSL%X_H = ZSL%X_H - SHIFT_H
      ELSE
         ! Fall back to an algebraic zero-mean representative when no physical gauge is applied.
         ! Applies to periodic test 7.
         SUM_XH = 0._EB; MEAN_XH = 0._EB
         SUM_XH(1) = SUM(ZSL%X_H(1:ZSL%NUNKH_LOCAL))
         SUM_XH(2) = SUM_XH(1)
         IF (N_MPI_PROCESSES>1) CALL MPI_ALLREDUCE(SUM_XH(1),SUM_XH(2),1,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,IERR)
         MEAN_XH = SUM_XH(2)/REAL(ZSL%NUNKH_TOTAL,EB)
         ! Substract Mean:
         ZSL%X_H = ZSL%X_H - MEAN_XH
      ENDIF
   ENDIF
   CALL GATHER_FV_L2_PRESSURE_SOLUTION(IPZ,ZSL%X_H)
   ! WRITE(LU_ERR,*) 'SUM_XH=',SUM(X_H),SUM(A_H(1:IA_H(NUNKH_LOCAL+1)))

   ! Dump result back to mesh containers:
   MESH_LOOP_2 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      IF (PREDICTOR) THEN
         HP => H
      ELSE
         HP => HS
      ENDIF
      ! First Cartesian cells with CC_UNKH > 0:
      IF (CC_IBM .AND. .NOT.CC_CV_H_PER_MEMBER) THEN
         DO L=MESHES(NM)%H_RPTR(IPZ),MESHES(NM)%H_RPTR(IPZ+1)-1
            I=MESHES(NM)%H_REG(IAXIS,L); J=MESHES(NM)%H_REG(JAXIS,L); K=MESHES(NM)%H_REG(KAXIS,L)
            CALL GET_FV_L2_PRESSURE_VALUE(CCVAR(I,J,K,UNKH),HVAL)
            HP(I,J,K)=-HVAL
         ENDDO
      ELSE
         DO L=MESHES(NM)%H_RPTR(IPZ),MESHES(NM)%H_RPTR(IPZ+1)-1
            I=MESHES(NM)%H_REG(IAXIS,L); J=MESHES(NM)%H_REG(JAXIS,L); K=MESHES(NM)%H_REG(KAXIS,L)
            IROW=CCVAR(I,J,K,UNKH)-ZSL%UNKH_IND(NM_START)
            HP(I,J,K)=-ZSL%X_H(IROW)
         ENDDO
      ENDIF
      IF (CC_IBM) CALL GET_CUTCELL_HP(NM,IPZ,HP)

      ! Fill external boundary conditions for Mesh, if necesary:
      WALL_CELL_LOOP_2: DO IW=1,N_EXTERNAL_WALL_CELLS
         WC => WALL(IW)
         EWC => EXTERNAL_WALL(IW)
         BC => BOUNDARY_COORD(WC%BC_INDEX)

         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IF (ZONE_SOLVE(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
         I = BC%II; J = BC%JJ; K = BC%KK; IOR = BC%IOR

         ! NEUMANN boundaries (BXS..BZF are scaled by HX/HY/HZ = DXN/DXI):
         IF_NEUMANN2: IF (EWC%PRESSURE_BC_TYPE==NEUMANN) THEN
            ! Define cell size, normal to WC:
            SELECT CASE (IOR)
               CASE(-1) ! -IAXIS oriented, high face of IIG cell.
                  HP(I,J,K) = HP(IIG,JJG,KKG) + DXI*BXF(J,K)
               CASE( 1) ! +IAXIS oriented, low face of IIG cell.
                  HP(I,J,K) = HP(IIG,JJG,KKG) - DXI*BXS(J,K)
               CASE(-2) ! -JAXIS oriented, high face of JJG cell.
                  HP(I,J,K) = HP(IIG,JJG,KKG) + DETA*BYF(I,K)
               CASE( 2) ! +JAXIS oriented, low face of JJG cell.
                  HP(I,J,K) = HP(IIG,JJG,KKG) - DETA*BYS(I,K)
               CASE(-3) ! -KAXIS oriented, high face of KKG cell.
                  HP(I,J,K) = HP(IIG,JJG,KKG) + DZETA*BZF(I,J)
               CASE( 3) ! +KAXIS oriented, low face of KKG cell.
                  HP(I,J,K) = HP(IIG,JJG,KKG) - DZETA*BZS(I,J)
            END SELECT
         ENDIF IF_NEUMANN2

         ! DIRICHLET boundaries:
         IF_DIRICHLET2: IF (EWC%PRESSURE_BC_TYPE==DIRICHLET) THEN
            IF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY .OR. &
                WC%BOUNDARY_TYPE==        NULL_BOUNDARY ) CYCLE ! No need for these, that's the whole point of a
                                                                ! global solve.
            ! Define cell size, normal to WC:
            IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .OR. WC%BOUNDARY_TYPE==MIRROR_BOUNDARY) THEN
               SELECT CASE (IOR) ! Set Homogeneous Neumann in external SOLID_BOUNDARY.
                  CASE(-1) ! -IAXIS oriented, high face of IIG cell.
                     HP(I,J,K) =HP(IIG,JJG,KKG)
                  CASE( 1) ! +IAXIS oriented, low face of IIG cell.
                     HP(I,J,K) =HP(IIG,JJG,KKG)
                  CASE(-2) ! -JAXIS oriented, high face of JJG cell.
                     HP(I,J,K) =HP(IIG,JJG,KKG)
                  CASE( 2) ! +JAXIS oriented, low face of JJG cell.
                     HP(I,J,K) =HP(IIG,JJG,KKG)
                  CASE(-3) ! -KAXIS oriented, high face of KKG cell.
                     HP(I,J,K) =HP(IIG,JJG,KKG)
                  CASE( 3) ! +KAXIS oriented, low face of KKG cell.
                     HP(I,J,K) =HP(IIG,JJG,KKG)
               END SELECT
            ELSE
               SELECT CASE (IOR)
                  CASE(-1) ! -IAXIS oriented, high face of IIG cell.
                     HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BXF(J,K)
                  CASE( 1) ! +IAXIS oriented, low face of IIG cell.
                     HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BXS(J,K)
                  CASE(-2) ! -JAXIS oriented, high face of JJG cell.
                     HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BYF(I,K)
                  CASE( 2) ! +JAXIS oriented, low face of JJG cell.
                     HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BYS(I,K)
                  CASE(-3) ! -KAXIS oriented, high face of KKG cell.
                     HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BZF(I,J)
                  CASE( 3) ! +KAXIS oriented, low face of KKG cell.
                     HP(I,J,K) =-HP(IIG,JJG,KKG) + 2._EB*BZS(I,J)
               END SELECT
            ENDIF
         ENDIF IF_DIRICHLET2

      ENDDO WALL_CELL_LOOP_2
   ENDDO MESH_LOOP_2
ENDDO IPZ_LOOP

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW

RETURN
END SUBROUTINE GLMAT_SOLVER

! ------------------------- GLMAT_SOLVER_SETUP ----------------------------------

SUBROUTINE GLMAT_SOLVER_SETUP(STAGE_FLAG)

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE COMPLEX_GEOMETRY, ONLY: CC_FGSC,CC_CUTCFE

INTEGER, INTENT(IN) :: STAGE_FLAG

! Local Variables:
LOGICAL :: SUPPORTED_MESH=.TRUE.
LOGICAL :: FINE_INTERPOLATED_FLG, FINE_SOLID_FLG, GAS_CUTFACE_FLG
INTEGER :: NM,IW,IIO,JJO,KKO,II_NOM,JJ_NOM,KK_NOM,IIF,JJF,KKF,X1AXIS
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC

IF (FREEZE_VELOCITY)  RETURN ! Fixed velocity soln. i.e. PERIODIC_TEST=102 => FREEZE_VELOCITY=.TRUE.
IF (SOLID_PHASE_ONLY) RETURN
TNOW=CURRENT_TIME()

! If either MKL, HYPRE, Apple Silicon Metal library, or native POLY_PCG not present stop.
#ifndef WITH_MKL
#if !defined(WITH_HYPRE) && !defined(WITH_APPLE_SILICON)
IF (UGLMAT_SOLVER_LIBRARY/=POLY_PCG_FLAG) THEN
   IF (MY_RANK==0) WRITE(LU_ERR,'(A)') &
   'Error: MKL or HYPRE Library compile flag not defined for UGLMAT pressure solver.'
   ! Some error - stop flag for CALL STOP_CHECK(1).
   STOP_STATUS = SETUP_STOP
   RETURN
ENDIF
#endif
#endif

N_ZONE_GLOBMAT = N_ZONE
IF(PRES_ON_WHOLE_DOMAIN) N_ZONE_GLOBMAT = 0

SELECT CASE(STAGE_FLAG)
CASE(-1) ! Initialization of EWC_TYPE array:

   CALL_FROM_GLMAT_SETUP = .TRUE.

   ! Factor to drop DY(J) in cylindrical coordinates. Soln assumes DTheta=1.
   CYL_FCT = 0._EB; IF (CYLINDRICAL) CYL_FCT = 1._EB

  ! Check for unsupported mesh configurations:
  CALL CHECK_UNSUPPORTED_MESH(SUPPORTED_MESH)
  IF (.NOT.SUPPORTED_MESH) RETURN

  ITERATE_PRESSURE = .TRUE.  ! Although there is no need to do pressure iterations to drive down velocity error
                             ! on wall cells (i.e. the solution should give the right unique dH/dxn), leave it
                             ! .TRUE. to write out velocity error diagnostics.

  ! Preserve the physical HS field before using it as setup scratch storage.
  CALL SAVE_HS_FOR_SETUP

  ! Copy external wall cells types to HS:
  CALL COPY_CCVAR_IN_HS(IS_WALLT)

CASE(0)
   ! Copy external wall cells types from HS to OMESH%EWC_TYPE:
   CALL COPY_HS_IN_CCVAR(IS_WALLT)

   ! Here the INTERPOLATED coarse side faces note if at least one fine face is INTERPOLATED and one SOLID, set to SOLID.
   MESH_LOOP_1: DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)
   DO IW=1,N_EXTERNAL_WALL_CELLS
      WC => WALL(IW)
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      EWC => EXTERNAL_WALL(IW)
      IF(WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY .AND. EWC%NOM > 0 .AND. EWC%AREA_RATIO>0.9_EB) THEN
         IF(ALLOCATED(OMESH(EWC%NOM)%EWC_TYPE)) THEN
            ! Only coarse mesh side checked for one INTERPOLATED fine side face and one SOLID fine side face
            FINE_INTERPOLATED_FLG = .FALSE.
            FINE_SOLID_FLG = .FALSE.
            DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
               DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
                  DO IIO = EWC%IIO_MIN, EWC%IIO_MAX
                     ! Compute guard cell location in neighboring mesh
                     CALL COMPUTE_GUARD_CELL_INDEXES(BC%IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)
                     IF(OMESH(EWC%NOM)%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) == INTERPOLATED_BOUNDARY) THEN
                        FINE_INTERPOLATED_FLG = .TRUE.
                     ELSE
                        FINE_SOLID_FLG = .TRUE.
                     ENDIF
                  ENDDO
               ENDDO
            ENDDO
            IF(FINE_INTERPOLATED_FLG .AND. FINE_SOLID_FLG) THEN
               GAS_CUTFACE_FLG = .FALSE.
               IF (CC_IBM) THEN
                  X1AXIS = ABS(BC%IOR)
                  IIF = BC%II; JJF = BC%JJ; KKF = BC%KK
                  IF (BC%IOR<0) THEN
                     SELECT CASE(X1AXIS)
                     CASE(IAXIS); IIF = IIF-1
                     CASE(JAXIS); JJF = JJF-1
                     CASE(KAXIS); KKF = KKF-1
                     END SELECT
                  ENDIF
                  GAS_CUTFACE_FLG = (FCVAR(IIF,JJF,KKF,CC_FGSC,X1AXIS) == CC_CUTCFE)
               ENDIF
               IF (.NOT.GAS_CUTFACE_FLG) WC%BOUNDARY_TYPE = SOLID_BOUNDARY
            ENDIF
         ENDIF
      ENDIF
   ENDDO
   ENDDO MESH_LOOP_1

   ! Copy external wall cells types to HS:
   CALL COPY_CCVAR_IN_HS(IS_WALLT)

CASE(1)

   ! Copy external wall cells types from HS to OMESH%EWC_TYPE:
   CALL COPY_HS_IN_CCVAR(IS_WALLT)

   ! Here for INTERPOLATED fine side faces note if coarse side face is SOLID, if so set their type to SOLID
   MESH_LOOP_2: DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      DO IW=1,N_EXTERNAL_WALL_CELLS
         WC => WALL(IW)
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         EWC => EXTERNAL_WALL(IW)
         IF(WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. EWC%NOM > 0) THEN
            IF(ALLOCATED(OMESH(EWC%NOM)%EWC_TYPE) .AND. EWC%AREA_RATIO>0.9_EB) THEN
               ! SOLID coarse face looks for INTERPOLATED fine side faces, if found sets EWC_TYPE to SOLID.
               DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
                  DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
                     DO IIO = EWC%IIO_MIN, EWC%IIO_MAX
                        ! Compute guard cell location in neighboring mesh
                        CALL COMPUTE_GUARD_CELL_INDEXES(BC%IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)
                        IF(OMESH(EWC%NOM)%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) == INTERPOLATED_BOUNDARY) &
                           OMESH(EWC%NOM)%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) = SOLID_BOUNDARY
                     ENDDO
                  ENDDO
               ENDDO
            ENDIF
         ELSEIF(WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) THEN
            IF(ALLOCATED(OMESH(EWC%NOM)%EWC_TYPE) .AND. EWC%AREA_RATIO<0.9_EB) THEN
               GAS_CUTFACE_FLG = .FALSE.
               IF (CC_IBM) THEN
                  X1AXIS = ABS(BC%IOR)
                  IIF = BC%II; JJF = BC%JJ; KKF = BC%KK
                  IF (BC%IOR<0) THEN
                     SELECT CASE(X1AXIS)
                     CASE(IAXIS); IIF = IIF-1
                     CASE(JAXIS); JJF = JJF-1
                     CASE(KAXIS); KKF = KKF-1
                     END SELECT
                  ENDIF
                  GAS_CUTFACE_FLG = (FCVAR(IIF,JJF,KKF,CC_FGSC,X1AXIS) == CC_CUTCFE)
               ENDIF
               IF (.NOT.GAS_CUTFACE_FLG) THEN
                  ! Only fine mesh side checked for SOLID_BOUNDARY coarse side faces.
                  DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
                     DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
                        DO IIO = EWC%IIO_MIN, EWC%IIO_MAX
                           ! Compute guard cell location in neighboring mesh
                           CALL COMPUTE_GUARD_CELL_INDEXES(BC%IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)
                           IF(OMESH(EWC%NOM)%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) == SOLID_BOUNDARY) &
                              WC%BOUNDARY_TYPE = SOLID_BOUNDARY
                        ENDDO
                     ENDDO
                  ENDDO
               ENDIF
            ENDIF
         ENDIF
      ENDDO
   ENDDO MESH_LOOP_2

   ! Test for CC_IBM, define CGSC and UNKH locations in CCVAR:
   IF (CC_IBM) THEN
      CGSC   = CC_CGSC
      UNKH   = CC_UNKH
      NCVARS = CC_NCVARS
   ENDIF

   ! 1. Define unknown numbers for Pressure:
   CALL SET_CCVAR_CGSC_H ! This checks if CC_IBM has been defined, and defines SOLID and GASPHASE cells accordingly,
                         ! in entry CGSC of CCVAR.

   ! Copy CCVAR CGSC to HS:
   CALL COPY_CCVAR_IN_HS(CGSC)
   ! Now go back to main.f90 and Fill Guard-cells for HS.

CASE(2)

   ! Dump back to CCVAR CGSC values from HS.
   CALL COPY_HS_IN_CCVAR(CGSC)

   CALL GET_MATRIX_INDEXES_H ! Fills Guard-cells for UNKH

   ! Copy CCVAR UNKH to HS:
   CALL COPY_CCVAR_IN_HS(UNKH)

   ! Now go back to main.f90 and Fill Guard-cells for HS.

CASE(3)

   ! Dump back to CCVAR UNKH values from HS.
   CALL COPY_HS_IN_CCVAR(UNKH)

   ! Restore the physical HS field after the UNKH exchange has consumed the HS scratch data.
   CALL RESTORE_HS_AFTER_SETUP

   ! 2. For each GASPHASE (cut or regular) face, find global numeration of the volumes
   ! that share it, store a list of areas and centroids for diffussion operator in FV form.
   CALL GET_H_REGFACES

   ! 3. WALL faces have already been populated.

   ! 5. Exchange information at block boundaries for RC_FACE, CUT_FACE
   ! fields on each mesh:
   CALL GET_BOUNDFACE_GEOM_INFO_H

   ! 6. Get nonzeros graph of the Poisson matrix:
   CALL GET_MATRIXGRAPH_H_WHLDOM ! Define the Graph of the Matrix for Gasphase cells on whole domain.

   ! 7. Build discrete Laplace operator matrix:
   CALL GET_H_MATRIX

   ! 8. Make changes to H_MATRIX due to boundary conditions (i.e. WALL faces or CC_INBOUNDARY faces
   ! with DIRICHLET boundary condition):
   CALL GET_BCS_H_MATRIX

   ! 9. Pass D_MAT_H, NNZ_D_MAT_H, JD_MAT_H to CSR format and invoque LU solver:
   CALL GET_H_MATRIX_LUDCMP

   CALL_FROM_GLMAT_SETUP = .FALSE.

END SELECT

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW

RETURN
END SUBROUTINE GLMAT_SOLVER_SETUP


! ---------------------------- CHECK_UNSUPPORTED_MESH -------------------------------

SUBROUTINE CHECK_UNSUPPORTED_MESH(SUPPORTED_MESH)

USE MPI_F08

LOGICAL, INTENT(OUT) :: SUPPORTED_MESH

INTEGER :: NM,IERR
INTEGER :: COUNT
INTEGER, ALLOCATABLE, DIMENSION(:,:) :: MESH_GRAPH,DSETS
LOGICAL, ALLOCATABLE, DIMENSION(:)   :: COUNTED
INTEGER, ALLOCATABLE, DIMENSION(:)   :: DIRI_SET,MESH_LIST
TYPE (WALL_TYPE), POINTER :: WC
TYPE (EXTERNAL_WALL_TYPE), POINTER :: EWC

INTEGER :: NOM,IW,NMLOC,NSETS,ISET,PIVOT,PIVOT_LOC,MESHES_LEFT,CTMSH_LO,CTMSH_HI

SUPPORTED_MESH = .TRUE.

IF (NMESHES == 1) RETURN

! Two (or more) disjoint domains, where at least one has all Neumann BCs and one has some Dirichlet bcs.
! This is a topological problem that would require different Matrix types (i.e. one positive definite and one
! indefinite), which would require separate solutions.
! A possible approach to look at is to solve the whole system as indefinite, and then substract a constant in
! zones with Dirichlet condition, s.t. the value of H is zero in open boundaries.
GLMAT_IF_2 : IF(PRES_FLAG==GLMAT_FLAG) THEN
! 1. Build global lists of other connected meshes:
ALLOCATE(MESH_GRAPH(1:6,NMESHES)); MESH_GRAPH(:,:) = 0
MESH_LOOP_GRAPH : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   COUNT=0
   DO NOM=1,NMESHES
      IF(MESHES(NM)%CONNECTED_MESH(NOM))THEN
         COUNT=COUNT+1
         MESH_GRAPH(COUNT,NM) = NOM
      ENDIF
   ENDDO
ENDDO MESH_LOOP_GRAPH
IF (N_MPI_PROCESSES > 1) CALL MPI_ALLREDUCE(MPI_IN_PLACE,MESH_GRAPH(1,1),6*NMESHES,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD,IERR)

! 2. Build sets of disjoint meshes:
! Number of sets:
ALLOCATE(COUNTED(NMESHES));  COUNTED(1:NMESHES)  =.FALSE.
ALLOCATE(DSETS(2,NMESHES));  DSETS(1:2,1:NMESHES)= 0
ALLOCATE(MESH_LIST(NMESHES));MESH_LIST(1:NMESHES)= 0
NSETS    = 1
CTMSH_LO = 1
CTMSH_HI = CTMSH_LO
PIVOT    = 1
COUNTED(PIVOT)       = .TRUE.
DSETS(LOW_IND,NSETS) =  CTMSH_LO
MESH_LIST(CTMSH_LO)  =  PIVOT
MESHES_LEFT          = NMESHES-1
DISJ_LOOP : DO

   DO NMLOC=1,6
      PIVOT_LOC = MESH_GRAPH(NMLOC,PIVOT)
      IF(PIVOT_LOC==0) CYCLE ! Cycle is other mesh not present.
      IF(COUNTED(PIVOT_LOC)) CYCLE ! Cycle if mesh has been already added to mesh list.
      ! Add mesh to list:
      CTMSH_HI = CTMSH_HI + 1
      COUNTED(PIVOT_LOC)   = .TRUE.
      MESH_LIST(CTMSH_HI)  =  PIVOT_LOC
      MESHES_LEFT          = MESHES_LEFT-1
   ENDDO

   ! No more new meshes on the set, increase NSETS by one and start again:
   IF (CTMSH_LO == CTMSH_HI) THEN
      DSETS(HIGH_IND,NSETS) = CTMSH_HI
      IF (MESHES_LEFT==0) EXIT DISJ_LOOP ! Done with all meshes, finish and exit.
      DO NM=1,NMESHES
         IF(.NOT.COUNTED(NM))THEN
            NSETS=NSETS+1
            CTMSH_LO = CTMSH_LO + 1
            CTMSH_HI = CTMSH_LO
            PIVOT    = NM
            COUNTED(PIVOT)       = .TRUE.
            DSETS(LOW_IND,NSETS) = CTMSH_LO
            MESH_LIST(CTMSH_LO)  = PIVOT
            MESHES_LEFT          = MESHES_LEFT-1
            CYCLE DISJ_LOOP ! This is such that we don't increase CTMSH_LO when starting a new set.
         ENDIF
      ENDDO
   ENDIF

   ! Increase CTMSH_LO by one:
   CTMSH_LO = CTMSH_LO + 1
   PIVOT    = MESH_LIST(CTMSH_LO)

ENDDO DISJ_LOOP

! If only one set, topology supported, return:
IF (NSETS==1) THEN
   DEALLOCATE(MESH_GRAPH,DSETS,MESH_LIST,COUNTED)
   RETURN
ENDIF

! 3. Check for each set of disjoint meshes that all of them have at least one Pressure Dirichlet boundary condition
! (open boundary). If not, return SETUP stop:
ALLOCATE(DIRI_SET(NSETS)); DIRI_SET(:)=0
SETS_LOOP : DO ISET=1,NSETS
   DO NMLOC=DSETS(LOW_IND,ISET),DSETS(HIGH_IND,ISET)
      NM=MESH_LIST(NMLOC)
      IF (MY_RANK/=PROCESS(NM)) CYCLE
      CALL POINT_TO_MESH(NM)

      ! Now for Mesh NM test for Dirichlet Pressure external BCs. Assume External Dirichlet is only related to
      ! OPEN_BOUNDARY condition.
      DO IW=1,N_EXTERNAL_WALL_CELLS
         WC => WALL(IW)
         EWC => EXTERNAL_WALL(IW)
         IF (EWC%PRESSURE_BC_TYPE==DIRICHLET .AND. WC%BOUNDARY_TYPE==OPEN_BOUNDARY) DIRI_SET(ISET) = 1
      ENDDO
   ENDDO
ENDDO SETS_LOOP

IF(N_MPI_PROCESSES>1) CALL MPI_ALLREDUCE(MPI_IN_PLACE,DIRI_SET(1),NSETS,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD,IERR)

! IF (MY_RANK==0) THEN
!    WRITE(LU_ERR,*) ' '
!    WRITE(LU_ERR,*) 'NSETS=',NSETS
!    DO ISET=1,NSETS
!       WRITE(LU_ERR,*) 'ISET=',ISET,DSETS(HIGH_IND,ISET)-DSETS(LOW_IND,ISET)+1,DIRI_SET(ISET)
!    ENDDO
! ENDIF

! Finally do test:
IF (ANY(DIRI_SET(1:NSETS) == 0)) THEN
   IF (MY_RANK==0) WRITE(LU_ERR,*) 'GLMAT Setup Error : Unsupported disjoint domains present on the model. Consider using ULMAT.'
   DEALLOCATE(MESH_GRAPH,DSETS,MESH_LIST,COUNTED,DIRI_SET)
   SUPPORTED_MESH = .FALSE.
   STOP_STATUS = SETUP_STOP
   RETURN
ENDIF
DEALLOCATE(MESH_GRAPH,DSETS,MESH_LIST,COUNTED,DIRI_SET)
ENDIF GLMAT_IF_2

RETURN
END SUBROUTINE CHECK_UNSUPPORTED_MESH

! ----------------------------- COPY_H_OMESH_TO_MESH --------------------------------

SUBROUTINE COPY_H_OMESH_TO_MESH

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE CC_SCALARS, ONLY: GET_H_GUARD_CUTCELL
! Local Variables:
INTEGER  :: NM,NOM,II,JJ,KK,IOR,IW,IIO,JJO,KKO,IIG,JJG,KKG,II_NOM,JJ_NOM,KK_NOM
TYPE (OMESH_TYPE), POINTER :: OM
TYPE (WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE (EXTERNAL_WALL_TYPE), POINTER :: EWC
LOGICAL :: FLG
REAL(EB) :: H_EXTERNAL_MEAN, DX_INT, DX_EXT, WEIGHT_INT, WEIGHT_EXT, NCELLS_EXT, H_FACE, SUM_D_EXT

IF (CC_IBM) CALL_FOR_GLMAT = .FALSE.

IF (SOLID_PHASE_ONLY) RETURN
IF (FREEZE_VELOCITY)  RETURN
TNOW=CURRENT_TIME()
! Loop:
PREDCORR_LOOP : IF (PREDICTOR) THEN

   MESH_LOOP_1 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX

      CALL POINT_TO_MESH(NM)

      EXTERNAL_WALL_LOOP_1 : DO IW=1,N_EXTERNAL_WALL_CELLS

         WC=>WALL(IW)
         BC=>BOUNDARY_COORD(WC%BC_INDEX)
         EWC=>EXTERNAL_WALL(IW)
         IF (PRES_ON_WHOLE_DOMAIN) THEN
            ! Matrix connectivities kept in cases of BOUNDARY_TYPE=INTERPOLATED_BOUNDARY, NULL_BOUNDARY, or
            ! SOLID_BOUNDARY where there is an OMESH, case of OBSTS right in the boundary of meshes.
            FLG = WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY .OR. WC%BOUNDARY_TYPE==NULL_BOUNDARY
            FLG = FLG .OR. (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. EWC%NOM > 0)
            IF (.NOT.FLG) CYCLE EXTERNAL_WALL_LOOP_1
         ELSE
            ! Case of solving for H only on the gas phase, connectivity kept only for INTERPOLATED_BOUNDARY.
            IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE EXTERNAL_WALL_LOOP_1
         ENDIF

         II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IOR = BC%IOR; NOM = EWC%NOM; IF(NOM < 1) CYCLE

         ! Here if NOM==0 means it is an OBST laying on an external boundary -> CYCLE
         OM => OMESH(NOM)

         ! Skip faces connected to cut-cells or solid - handled by GET_H_GUARD_CUTCELL
         IF (CC_IBM) THEN
            IF (ANY( (/CCVAR(IIG,JJG,KKG,CC_CGSC),CCVAR(II,JJ,KK,CC_CGSC)/) /= IS_GASPHASE )) CYCLE EXTERNAL_WALL_LOOP_1
         ENDIF

         ! GRID REFINEMENT: Compute mean H and averaged coarse D_EXT
         H_EXTERNAL_MEAN = 0._EB; SUM_D_EXT = 0._EB; NCELLS_EXT = 0._EB
         DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
            DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
               DO IIO = EWC%IIO_MIN, EWC%IIO_MAX
                  IF(.NOT.PRES_ON_WHOLE_DOMAIN .AND. OM%MUNKH(IIO,JJO,KKO) <= 0) CYCLE
                  CALL REG_INTERP_WALL_DISTANCES(IOR,IIG,JJG,KKG,NOM,IIO,JJO,KKO,DX_INT,DX_EXT)
                  SUM_D_EXT = SUM_D_EXT + DX_EXT
                  CALL COMPUTE_GUARD_CELL_INDEXES(IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)
                  IF (OM%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) == INTERPOLATED_BOUNDARY) THEN
                     H_EXTERNAL_MEAN = H_EXTERNAL_MEAN + OM%H(IIO,JJO,KKO)
                  ELSE
                     H_EXTERNAL_MEAN = H_EXTERNAL_MEAN + H(IIG,JJG,KKG)
                  ENDIF
                  NCELLS_EXT = NCELLS_EXT + 1._EB
               ENDDO
            ENDDO
         ENDDO
         H_EXTERNAL_MEAN = H_EXTERNAL_MEAN / NCELLS_EXT
         DX_EXT = SUM_D_EXT / NCELLS_EXT
         WEIGHT_EXT = DX_INT / (DX_INT + DX_EXT)
         WEIGHT_INT = DX_EXT / (DX_INT + DX_EXT)
         H_FACE = WEIGHT_INT * H(IIG,JJG,KKG) + WEIGHT_EXT * H_EXTERNAL_MEAN
         H(II,JJ,KK) = H(IIG,JJG,KKG) + 2.0_EB * (H_FACE - H(IIG,JJG,KKG))

      ENDDO EXTERNAL_WALL_LOOP_1

      IF(CC_IBM) CALL GET_H_GUARD_CUTCELL(NM,H)

   ENDDO MESH_LOOP_1

ELSE ! PREDCORR_LOOP

   MESH_LOOP_2 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX

      CALL POINT_TO_MESH(NM)

      ! Loop over all cell edges

      EXTERNAL_WALL_LOOP_2 : DO IW=1,N_EXTERNAL_WALL_CELLS

         WC=>WALL(IW)
         BC=>BOUNDARY_COORD(WC%BC_INDEX)
         EWC=>EXTERNAL_WALL(IW)
         IF (PRES_ON_WHOLE_DOMAIN) THEN
            ! Matrix connectivities kept in cases of BOUNDARY_TYPE=INTERPOLATED_BOUNDARY, NULL_BOUNDARY, or
            ! SOLID_BOUNDARY where there is an OMESH, case of OBSTS right in the boundary of meshes.
            FLG = WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY .OR. WC%BOUNDARY_TYPE==NULL_BOUNDARY
            FLG = FLG .OR. (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. EWC%NOM > 0)
            IF (.NOT.FLG) CYCLE EXTERNAL_WALL_LOOP_2
         ELSE
            ! Case of solving for H only on the gas phase, connectivity kept only for INTERPOLATED_BOUNDARY.
            IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE EXTERNAL_WALL_LOOP_2
         ENDIF

         II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IOR = BC%IOR; NOM = EWC%NOM; IF(NOM < 1) CYCLE
         ! Here if NOM==0 means it is an OBST laying on an external boundary -> CYCLE
         OM => OMESH(NOM)

         ! Skip faces connected to cut-cells or solid - handled by GET_H_GUARD_CUTCELL
         IF (CC_IBM) THEN
            IF (ANY( (/CCVAR(IIG,JJG,KKG,CC_CGSC),CCVAR(II,JJ,KK,CC_CGSC)/) /= IS_GASPHASE )) CYCLE EXTERNAL_WALL_LOOP_2
         ENDIF

         ! GRID REFINEMENT: Compute mean HS and averaged coarse D_EXT
         H_EXTERNAL_MEAN = 0._EB; SUM_D_EXT = 0._EB; NCELLS_EXT = 0._EB
         DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
            DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
               DO IIO = EWC%IIO_MIN, EWC%IIO_MAX
                  IF(.NOT.PRES_ON_WHOLE_DOMAIN .AND. OM%MUNKH(IIO,JJO,KKO) <= 0) CYCLE
                  CALL REG_INTERP_WALL_DISTANCES(IOR,IIG,JJG,KKG,NOM,IIO,JJO,KKO,DX_INT,DX_EXT)
                  SUM_D_EXT = SUM_D_EXT + DX_EXT
                  CALL COMPUTE_GUARD_CELL_INDEXES(IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)
                  IF (OM%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) == INTERPOLATED_BOUNDARY) THEN
                     H_EXTERNAL_MEAN = H_EXTERNAL_MEAN + OM%HS(IIO,JJO,KKO)
                  ELSE
                     H_EXTERNAL_MEAN = H_EXTERNAL_MEAN + HS(IIG,JJG,KKG)
                  ENDIF
                  NCELLS_EXT = NCELLS_EXT + 1._EB
               ENDDO
            ENDDO
         ENDDO
         H_EXTERNAL_MEAN = H_EXTERNAL_MEAN / NCELLS_EXT
         DX_EXT = SUM_D_EXT / NCELLS_EXT
         WEIGHT_EXT = DX_INT / (DX_INT + DX_EXT)
         WEIGHT_INT = DX_EXT / (DX_INT + DX_EXT)
         H_FACE = WEIGHT_INT * HS(IIG,JJG,KKG) + WEIGHT_EXT * H_EXTERNAL_MEAN
         HS(II,JJ,KK) = HS(IIG,JJG,KKG) + 2.0_EB * (H_FACE - HS(IIG,JJG,KKG))

      ENDDO EXTERNAL_WALL_LOOP_2

      IF(CC_IBM) CALL GET_H_GUARD_CUTCELL(NM,HS)
   ENDDO MESH_LOOP_2

ENDIF PREDCORR_LOOP

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW

RETURN
END SUBROUTINE COPY_H_OMESH_TO_MESH

! ------------------------------- COPY_HS_IN_CCVAR ----------------------------------

SUBROUTINE COPY_HS_IN_CCVAR(VAR_CC)

INTEGER, INTENT(IN) :: VAR_CC
INTEGER  :: NM,NOM
LOGICAL, PARAMETER :: WRITE_EWC_TYPE = .FALSE.

! GRID REFINEMENT: Allocate OMESH arrays for GSCH, MUNKH, and EWC_TYPE if needed
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)
   DO NOM=1,NMESHES
      IF (.NOT.ALLOCATED(OMESH(NOM)%HS)) CYCLE

      ! Allocate GSCH if not already allocated (same bounds as HS):
      IF (VAR_CC==CGSC .AND. .NOT.ALLOCATED(OMESH(NOM)%GSCH)) THEN
         ALLOCATE(OMESH(NOM)%GSCH(LBOUND(OMESH(NOM)%HS,1):UBOUND(OMESH(NOM)%HS,1), &
                                  LBOUND(OMESH(NOM)%HS,2):UBOUND(OMESH(NOM)%HS,2), &
                                  LBOUND(OMESH(NOM)%HS,3):UBOUND(OMESH(NOM)%HS,3)))
      ENDIF

      ! Allocate MUNKH if not already allocated (same bounds as HS):
      IF (VAR_CC==UNKH .AND. .NOT.ALLOCATED(OMESH(NOM)%MUNKH)) THEN
         ALLOCATE(OMESH(NOM)%MUNKH(LBOUND(OMESH(NOM)%HS,1):UBOUND(OMESH(NOM)%HS,1), &
                                   LBOUND(OMESH(NOM)%HS,2):UBOUND(OMESH(NOM)%HS,2), &
                                   LBOUND(OMESH(NOM)%HS,3):UBOUND(OMESH(NOM)%HS,3)))
      ENDIF

      ! Allocate EWC_TYPE if not already allocated (same bounds as HS):
      IF (VAR_CC==IS_WALLT .AND. .NOT.ALLOCATED(OMESH(NOM)%EWC_TYPE)) THEN
         ALLOCATE(OMESH(NOM)%EWC_TYPE(LBOUND(OMESH(NOM)%HS,1):UBOUND(OMESH(NOM)%HS,1), &
                                      LBOUND(OMESH(NOM)%HS,2):UBOUND(OMESH(NOM)%HS,2), &
                                      LBOUND(OMESH(NOM)%HS,3):UBOUND(OMESH(NOM)%HS,3)))
      ENDIF

      ! Copy HS data to appropriate OMESH array:
      IF (VAR_CC==CGSC .AND. ALLOCATED(OMESH(NOM)%GSCH)) THEN
         OMESH(NOM)%GSCH(:,:,:) = INT(OMESH(NOM)%HS(:,:,:))
      ELSEIF (VAR_CC==UNKH .AND. ALLOCATED(OMESH(NOM)%MUNKH)) THEN
         OMESH(NOM)%MUNKH(:,:,:) = INT(OMESH(NOM)%HS(:,:,:))
      ELSEIF (VAR_CC==IS_WALLT .AND. ALLOCATED(OMESH(NOM)%EWC_TYPE)) THEN
         OMESH(NOM)%EWC_TYPE(:,:,:) = INT(OMESH(NOM)%HS(:,:,:))
      ENDIF
   ENDDO
ENDDO

! GRID REFINEMENT: Handle CC_IBM case if needed
IF (CC_IBM .AND. VAR_CC==UNKH) THEN
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      CALL COPY_CC_MUNKH_TO_UNKH
   ENDDO
ENDIF

! Zero out HS after using it
IF (VAR_CC == UNKH) THEN
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      HS(:,:,:) = 0._EB
   ENDDO
ENDIF

! DIAGNOSTIC: Write out OMESH%EWC_TYPE for external wall cells
IF (WRITE_EWC_TYPE .AND. VAR_CC == IS_WALLT) CALL WRITE_EWC_TYPE_DIAGNOSTIC

RETURN
END SUBROUTINE COPY_HS_IN_CCVAR

! --------------------------- WRITE_EWC_TYPE_DIAGNOSTIC -----------------------------

SUBROUTINE WRITE_EWC_TYPE_DIAGNOSTIC

INTEGER  :: NM,NOM,IW,IIG,JJG,KKG,IOR,IIO,JJO,KKO,BNDRY_TYPE,II_NOM,JJ_NOM,KK_NOM
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC

DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)

   EXTERNAL_WALL_LOOP_DIAG: DO IW=1,N_EXTERNAL_WALL_CELLS
      WC => WALL(IW)
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      EWC => EXTERNAL_WALL(IW)

      ! Skip if no neighboring mesh
      NOM = EWC%NOM; IF (NOM < 1) CYCLE

      ! Get internal cell indices
      IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
      IOR = BC%IOR

      ! Check if OMESH%EWC_TYPE is allocated
      IF (.NOT.ALLOCATED(OMESH(NOM)%EWC_TYPE)) THEN
         WRITE(0,*) 'WARNING: MESH',NM,'IW=',IW,'OMESH(',NOM,')%EWC_TYPE NOT ALLOCATED'
         CYCLE
      ENDIF

      ! Loop over all external cells in neighboring mesh
      DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
         DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
            DO IIO = EWC%IIO_MIN, EWC%IIO_MAX

               ! Compute guard cell location in neighboring mesh based on IOR
               CALL COMPUTE_GUARD_CELL_INDEXES(IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)

               BNDRY_TYPE = OMESH(NOM)%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM)

               ! Only print if boundary type is defined (not IS_UNDEFINED)
               IF (BNDRY_TYPE /= IS_UNDEFINED) THEN
                  WRITE(0,'(A,I3,A,I5,A,3I4,A,I2,A,I3,A,3I4,A,3I4,A,I3)') &
                     'MESH',NM,' IW=',IW,' INT(',IIG,JJG,KKG,') IOR=',IOR, &
                     ' -> MESH',NOM,' EXT(',IIO,JJO,KKO,') GUARD(',II_NOM,JJ_NOM,KK_NOM,') TYPE=',BNDRY_TYPE
               ENDIF

            ENDDO
         ENDDO
      ENDDO

   ENDDO EXTERNAL_WALL_LOOP_DIAG

ENDDO

RETURN
END SUBROUTINE WRITE_EWC_TYPE_DIAGNOSTIC

! ------------------------------- COPY_CCVAR_IN_HS ----------------------------------

SUBROUTINE COPY_CCVAR_IN_HS(VAR_CC)

INTEGER, INTENT(IN) :: VAR_CC
INTEGER :: NM,IW,II,JJ,KK
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)

   ! Special case for IS_WALLT: populate HS from WALL array instead of CCVAR
   IF (VAR_CC == IS_WALLT) THEN
      HS(:,:,:) = REAL(IS_UNDEFINED,EB)  ! Initialize
      DO IW=1,N_EXTERNAL_WALL_CELLS
         WC => WALL(IW)
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         II = BC%II; JJ = BC%JJ; KK = BC%KK
         HS(II,JJ,KK) = REAL(WC%BOUNDARY_TYPE,EB)
      ENDDO
   ELSE
      ! Standard case: copy from CCVAR to HS
      HS(0:IBP1,0:JBP1,0:KBP1) = REAL(CCVAR(0:IBP1,0:JBP1,0:KBP1,VAR_CC),EB)

      ! Now cut-cells add their single Cartesian UNKH value in HS:
      IF(CC_IBM .AND. VAR_CC==UNKH) CALL COPY_CC_UNKH_TO_HS(NM)
   ENDIF

ENDDO

RETURN
END SUBROUTINE COPY_CCVAR_IN_HS

! ------------------------------- GET_H_MATRIX_LUDCMP -------------------------------

SUBROUTINE GET_H_MATRIX_LUDCMP

#if defined(WITH_MKL) || defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
USE MPI_F08
#endif
#ifdef WITH_HYPRE
USE HYPRE_INTERFACE
#endif

! Local Variables:
#ifdef WITH_MKL
INTEGER :: PHASE, PERM(1)
INTEGER :: I, IPROC
INTEGER, ALLOCATABLE, DIMENSION(:,:) :: MB_FACTOR
#endif
#if defined(WITH_MKL) || defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
INTEGER :: COLOR
#endif
#ifdef WITH_HYPRE
INTEGER :: END_ROW
CHARACTER(FN_LENGTH) :: FN_PARCSRPCG_MATRIX
INTEGER :: NII2, K
INTEGER, ALLOCATABLE :: COLS0(:)
REAL(EB), ALLOCATABLE :: VALS(:)
INTEGER :: ROWARR(1), NCOLSARR(1)
#endif
#if defined(WITH_MKL) || defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
INTEGER :: G_I, G_J, G_K, G_L, G_ICC, G_JCC, G_IROW, G_NM
INTEGER, ALLOCATABLE :: G_ROW_IJK(:,:)
LOGICAL :: CPU_UGLMAT_OK, G_SINGLE_MESH
#endif
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
LOGICAL :: METAL_UGLMAT_OK
#endif
!.. All other variables
INTEGER :: INNZ, IROW, JCOL, IERR, POLY_NNZ_LOC, POLY_K, POLY_PRESET_ID, POLY_M_DEG, POLY_IERR
INTEGER, ALLOCATABLE :: POLY_IA(:), POLY_GCOLS(:)
REAL(EB), ALLOCATABLE :: POLY_VALS(:)
REAL(EB) :: POLY_OMEGA, POLY_COEFFS(0:MAX_POLY_DEG)
INTEGER MAXFCT, MNUM, NRHS, ERROR

! Define parameters:
INNZ = 0; IROW = 0; JCOL = 0; IERR = 0
NRHS   = 1
MAXFCT = 1
MNUM   = 1

! Set level MSG to 1 for factorization:
IF(GLMAT_VERBOSE) MSGLVL = 1

ERROR     = 0 ! initialize error flag

SELECT CASE(UGLMAT_SOLVER_LIBRARY)
CASE(MKL_CPARDISO_FLAG)
#ifdef WITH_MKL
   CALL SET_CLUSTER_SOLVER_IPARM
   IF (ALLOCATED(ZSL_COMM)) DEALLOCATE(ZSL_COMM)
   ALLOCATE(ZSL_COMM(0:N_ZONE_GLOBMAT))
   DO IPZ=0,N_ZONE_GLOBMAT
      ZSL_COMM(IPZ)%COMM = MPI_COMM_NULL
   ENDDO
#endif
CASE(HYPRE_FLAG)
#ifdef WITH_HYPRE
   IF (.NOT.HYPRE_IS_INITIALIZED) THEN
      CALL HYPRE_INITIALIZE(IERR)
      IF (IERR==1) THEN
         IF(MY_RANK==0) WRITE(LU_ERR,'(A)') 'Error: HYPRE pressure solver initialization error.'
         STOP_STATUS = SETUP_STOP
         RETURN
      ENDIF
      HYPRE_IS_INITIALIZED = .TRUE.
#ifdef WITH_HYPRE_GPU
      CALL HYPRE_SETMEMORYLOCATION(HYPRE_MEMORY_DEVICE, HYPRE_IERR)
      CALL HYPRE_SETEXECUTIONPOLICY(HYPRE_EXEC_DEVICE, HYPRE_IERR)
#endif
   ENDIF
#endif
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
   IF (ALLOCATED(ZSL_COMM)) DEALLOCATE(ZSL_COMM)
   ALLOCATE(ZSL_COMM(0:N_ZONE_GLOBMAT))
   DO IPZ=0,N_ZONE_GLOBMAT
      ZSL_COMM(IPZ)%COMM = MPI_COMM_NULL
   ENDDO
#endif
END SELECT

IPZ_LOOP : DO IPZ=0,N_ZONE_GLOBMAT

   ZSL => ZONE_SOLVE(IPZ); IF(ZSL%NUNKH_TOTAL==0) CYCLE

   ! Each MPI process builds its local set of rows.
   ! Matrix blocks defined on CRS distributed format.
   ! Total number of nonzeros:
   ZSL%TOT_NNZ_H = 1
   IF (ZSL%NUNKH_LOCAL>0) THEN
      IF (ALLOCATED(ZSL%ROW_H)) THEN
         ZSL%TOT_NNZ_H = 0
         DO IROW=1,ZSL%NUNKH_LOCAL
            ZSL%TOT_NNZ_H = ZSL%TOT_NNZ_H + ZSL%ROW_H(IROW)%NNZ
         ENDDO
         IF (ZSL%TOT_NNZ_H<1) ZSL%TOT_NNZ_H = 1
      ENDIF
   ENDIF

   ! Allocate F_H ans H_H for this Process and IPZ:
   ALLOCATE( ZSL%X_H(MAX(ZSL%NUNKH_LOCAL,1)) , ZSL%F_H(MAX(ZSL%NUNKH_LOCAL,1)) ); ZSL%F_H=0._EB; ZSL%X_H=0._EB

   ! Here each process defines de beginning and end rows in global numeration, for the equations
   ! it has assembled:
   IF(ZSL%NUNKH_LOCAL>0) THEN
      ZSL%LOWER_ROW = ZSL%UNKH_IND(NM_START) + 1
      ZSL%UPPER_ROW = ZSL%UNKH_IND(NM_START) + ZSL%NUNKH_LOCAL
   ELSE
      ZSL%LOWER_ROW = MAX(1,ZSL%UNKH_IND(NM_START))
      ZSL%UPPER_ROW = MAX(1,ZSL%UNKH_IND(NM_START))
   ENDIF

!   OPEN(unit=20,file="Matrix_H_UGLMAT.txt",action="write",status="replace")
!   DO IROW=1,ZSL%NUNKH_LOCAL
!      DO JCOL=1,ZSL%ROW_H(IROW)%NNZ
!         WRITE(20,'(I6,",",I6,",",F18.12)') IROW, ZSL%ROW_H(IROW)%JD(JCOL), ZSL%ROW_H(IROW)%D(JCOL)
!      ENDDO
!   ENDDO
!   CLOSE(20)
!   WRITE(0,*) 'H Matrix file written...'
!   STOP

   LIBRARY_SELECT: SELECT CASE(UGLMAT_SOLVER_LIBRARY)

   CASE(MKL_CPARDISO_FLAG) LIBRARY_SELECT
#ifdef WITH_MKL
   !--- This matrix definitoin used with MKL cluster solver -----
   ! Allocate A_H IA_H and JA_H matrices, considering all matrix coefficients:
   ALLOCATE ( ZSL%A_H(ZSL%TOT_NNZ_H) , ZSL%IA_H(MAX(ZSL%NUNKH_LOCAL,1)+1) , ZSL%JA_H(ZSL%TOT_NNZ_H) )
   ! Store upper triangular part of symmetric matrix in CSR format:
   IF(ZSL%NUNKH_LOCAL>0) THEN
      INNZ = 0
      ZSL%A_H = 0._EB
      DO IROW=1,ZSL%NUNKH_LOCAL
         ZSL%IA_H(IROW) = INNZ + 1
         I = ZSL%ROW_H(IROW)%NNZ
         DO JCOL=1,I
            IF ( ZSL%ROW_H(IROW)%JD(JCOL) < ZSL%UNKH_IND(NM_START)+IROW ) CYCLE ! Only upper triangular part
            INNZ = INNZ + 1
            ZSL%A_H(INNZ)  =  ZSL%ROW_H(IROW)%D(JCOL)
            ZSL%JA_H(INNZ) =  ZSL%ROW_H(IROW)%JD(JCOL)
         ENDDO
      ENDDO
      ZSL%IA_H(ZSL%NUNKH_LOCAL+1) = INNZ + 1
   ELSE
      ZSL%A_H       = 0._EB     ! Add a zero coefficient in A(ZSL%UNKH_IND(NM_START),ZSL%UNKH_IND(NM_START)).
      ZSL%IA_H(1:2) = (/1,2/)
      ZSL%JA_H(1)   = MAX(1,ZSL%UNKH_IND(NM_START))
   ENDIF

   ! Define 4 byte A_H, F_H and X_H:
#ifdef SINGLE_PRECISION_PSN_SOLVE
   IPARM(28) = 1 ! Single Precision solve.
   ALLOCATE(ZSL%F_H_FB(1:MAX(ZSL%NUNKH_LOCAL,1))); ZSL%F_H_FB = 0._FB
   ALLOCATE(ZSL%X_H_FB(1:MAX(ZSL%NUNKH_LOCAL,1))); ZSL%X_H_FB = 0._FB
   ALLOCATE( ZSL%A_H_FB(ZSL%TOT_NNZ_H) );   ZSL%A_H_FB(1:ZSL%TOT_NNZ_H)   = REAL(ZSL%A_H(1:ZSL%TOT_NNZ_H),FB)
#endif

   ! Portable CPU GEOM solver setup (single-rank or multi-rank global zone)
   CPU_UGLMAT_OK = .FALSE.
   IF (FDS_ACCEL_CPU_GEOM_MODE() /= 0) THEN
      COLOR = MPI_UNDEFINED; IF (ZSL%NUNKH_LOCAL > 0) COLOR = 1
      CALL MPI_COMM_SPLIT(MPI_COMM_WORLD, COLOR, 0, ZSL_COMM(IPZ)%COMM, IERR)
   ENDIF
   IF (FDS_ACCEL_CPU_GEOM_MODE() /= 0 .AND. ZSL%NUNKH_LOCAL > 0 .AND. ZSL%NUNKH_TOTAL > 1) THEN
      G_SINGLE_MESH = (LOWER_MESH_INDEX == UPPER_MESH_INDEX)
      G_NM = LOWER_MESH_INDEX
      ALLOCATE(G_ROW_IJK(4, MAX(1, ZSL%NUNKH_LOCAL))); G_ROW_IJK = 0
      DO G_NM = LOWER_MESH_INDEX, UPPER_MESH_INDEX
         CALL POINT_TO_MESH(G_NM)
         DO G_L = MESHES(G_NM)%H_RPTR(IPZ), MESHES(G_NM)%H_RPTR(IPZ+1) - 1
            G_I = MESHES(G_NM)%H_REG(IAXIS, G_L)
            G_J = MESHES(G_NM)%H_REG(JAXIS, G_L)
            G_K = MESHES(G_NM)%H_REG(KAXIS, G_L)
            G_IROW = CCVAR(G_I, G_J, G_K, UNKH) - ZSL%UNKH_IND(NM_START)
            IF (G_IROW >= 1 .AND. G_IROW <= ZSL%NUNKH_LOCAL) G_ROW_IJK(:, G_IROW) = (/G_I, G_J, G_K, G_NM/)
         ENDDO
         IF (CC_IBM) THEN
            DO G_L = MESHES(G_NM)%H_CPTR(IPZ), MESHES(G_NM)%H_CPTR(IPZ+1) - 1
               G_ICC = MESHES(G_NM)%H_CUT(G_L)
               DO G_JCC = 1, CUT_CELL(G_ICC)%NCELL
                  G_IROW = CUT_CELL(G_ICC)%UNKH(G_JCC) - ZSL%UNKH_IND(NM_START)
                  IF (G_IROW >= 1 .AND. G_IROW <= ZSL%NUNKH_LOCAL) G_ROW_IJK(:, G_IROW) = (/CUT_CELL(G_ICC)%IJK(1:3), G_NM/)
               ENDDO
            ENDDO
         ENDIF
      ENDDO
      G_NM = LOWER_MESH_INDEX
      CPU_UGLMAT_OK = FDS_ACCEL_CPU_GEOM_UGLMAT_SETUP(IPZ, ZSL, (ZSL%MTYPE==SYMM_INDEFINITE), &
                                                      G_SINGLE_MESH, G_NM, G_ROW_IJK, .FALSE., &
                                                      OPT_COMM=ZSL_COMM(IPZ)%COMM)
      DEALLOCATE(G_ROW_IJK)
   ELSEIF (FDS_ACCEL_CPU_GEOM_MODE() /= 0 .AND. ZSL%NUNKH_LOCAL == 0 .AND. ZSL%NUNKH_TOTAL > 1) THEN
      CPU_UGLMAT_OK = .TRUE.
   ENDIF
   IF (FDS_ACCEL_CPU_GEOM_MODE() /= 0 .AND. N_MPI_PROCESSES > 1) THEN
      CALL MPI_ALLREDUCE(MPI_IN_PLACE, CPU_UGLMAT_OK, 1, MPI_LOGICAL, MPI_LAND, MPI_COMM_WORLD, IERR)
   ENDIF

   IF (.NOT.CPU_UGLMAT_OK) THEN
   ! Lower and uppper rows handled by this process:
   IPARM(41) = ZSL%LOWER_ROW
   IPARM(42) = ZSL%UPPER_ROW
   IF (ZSL%MTYPE==SYMM_POSITIVE_DEFINITE) THEN
      IPARM(11) = 0
      IPARM(13) = 0
   ELSE
      IPARM(11) = 1
      IPARM(13) = 1
   ENDIF

   ! Initialize solver pointer for H matrix solves:
   ALLOCATE(ZSL%PT_H(64))
   DO I=1,64
      ZSL%PT_H(I)%DUMMY = 0
   ENDDO

   ! Reorder and Symbolic factorization:
   PHASE = 11
#ifdef SINGLE_PRECISION_PSN_SOLVE
   CALL CLUSTER_SPARSE_SOLVER (ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
   ZSL%A_H_FB, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H_FB, ZSL%X_H_FB, MPI_COMM_WORLD, ERROR)
#else
   CALL CLUSTER_SPARSE_SOLVER (ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
   ZSL%A_H, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H, ZSL%X_H, MPI_COMM_WORLD, ERROR)
#endif

   IF (ERROR /= 0) THEN
      IF (MY_RANK==0) THEN
      WRITE(LU_ERR,'(A,2I5)') 'GET_H_MATRIX_LUDCMP CLUSTER_SOLVER Sym Factor: The following ERROR was detected: ', ERROR,IPZ
      IF(ERROR == -4) THEN
         WRITE(LU_ERR,'(A,A)') 'This error is probably due to having one or more sealed compartments ',&
         'besides a pressure zone with open boundary. Currently this situation is not supported.'
      ELSEIF(ERROR == -2) THEN
         WRITE(LU_ERR,'(A)') 'Not enough physical memory in your system for factoring the Poisson Matrix.'
      ENDIF
      ENDIF
      ! Some error - stop flag for CALL STOP_CHECK(1).
      STOP_STATUS = SETUP_STOP
      RETURN
   END IF

   ! Define array of MB required by process, gather data to Master:
   ALLOCATE(MB_FACTOR(2,0:N_MPI_PROCESSES-1)); MB_FACTOR(:,:)=0
   MB_FACTOR(1,MY_RANK) = MAX(IPARM(15),IPARM(16)+IPARM(17))/1000
   MB_FACTOR(2,MY_RANK) = ZSL%NUNKH_LOCAL
   IF(N_MPI_PROCESSES > 1) &
   CALL MPI_ALLREDUCE(MPI_IN_PLACE, MB_FACTOR(1,0), 2*N_MPI_PROCESSES, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, IERR)
   ! Write to output file:
   IF(MY_RANK==0 .AND. GLMAT_VERBOSE) THEN
      IPROC=MAXLOC(MB_FACTOR(1,0:N_MPI_PROCESSES-1),DIM=1) - 1 ! MaxLoc defines which element in the array, not index.
      WRITE(LU_OUTPUT,*) '   MPI Process, H unknowns =',IPROC,MB_FACTOR(2,IPROC), &
         ', Peak Factorization Memory Required (MB)=',MB_FACTOR(1,IPROC)
   ENDIF
   ! Here do Memory test trying to allocate an array?
   ! Difficult to do, nodes have varying numbers of MPI_PROCESSES and RAM.
   DEALLOCATE(MB_FACTOR)

   ! Numerical Factorization.
   PHASE = 22 ! only factorization
#ifdef SINGLE_PRECISION_PSN_SOLVE
   CALL CLUSTER_SPARSE_SOLVER (ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
   ZSL%A_H_FB, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H_FB, ZSL%X_H_FB, MPI_COMM_WORLD, ERROR)
#else
   CALL CLUSTER_SPARSE_SOLVER (ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
   ZSL%A_H, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H, ZSL%X_H, MPI_COMM_WORLD, ERROR)
#endif

   IF (ERROR /= 0) THEN
      IF (MY_RANK==0) THEN
      WRITE(LU_ERR,'(A,2I5)') 'GET_H_MATRIX_LUDCMP CLUSTER_SOLVER Num Factor: The following ERROR was detected: ', ERROR,IPZ
      IF(ERROR == -4) THEN
         WRITE(LU_ERR,'(A,A)') 'This error is probably due to having one or more sealed compartments ',&
         ' besides a compartment with/without open boundary. Currently only one pressure zone is supported.'
      ELSEIF(ERROR == -2) THEN
         WRITE(LU_ERR,'(A)') 'Not enough physical memory in your system for factoring the Poisson Matrix.'
      ENDIF
      ENDIF
      ! Some error - stop flag for CALL STOP_CHECK(1).
      STOP_STATUS = SETUP_STOP
      RETURN
   ENDIF
   ENDIF ! .NOT.CPU_UGLMAT_OK
#endif

   CASE(HYPRE_FLAG) LIBRARY_SELECT
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON)
#ifdef WITH_HYPRE
   IF (ALLOCATED(ZSL%HYPRE_ZSL%INDICES)) DEALLOCATE(ZSL%HYPRE_ZSL%INDICES)
#endif

   COLOR = MPI_UNDEFINED; IF(ZSL%NUNKH_LOCAL > 0) COLOR = 1
   CALL MPI_COMM_SPLIT(MPI_COMM_WORLD,COLOR,0,ZSL_COMM(IPZ)%COMM,IERR)

   IF(ZSL%NUNKH_LOCAL > 0) THEN
      METAL_UGLMAT_OK = .FALSE.
      CPU_UGLMAT_OK   = .FALSE.
      IF (ZSL%NUNKH_TOTAL > 1) THEN
         G_SINGLE_MESH = (LOWER_MESH_INDEX == UPPER_MESH_INDEX)
         G_NM = LOWER_MESH_INDEX
         ALLOCATE(G_ROW_IJK(4, MAX(1, ZSL%NUNKH_LOCAL))); G_ROW_IJK = 0
         DO G_NM = LOWER_MESH_INDEX, UPPER_MESH_INDEX
            CALL POINT_TO_MESH(G_NM)
            DO G_L = MESHES(G_NM)%H_RPTR(IPZ), MESHES(G_NM)%H_RPTR(IPZ+1) - 1
               G_I = MESHES(G_NM)%H_REG(IAXIS, G_L)
               G_J = MESHES(G_NM)%H_REG(JAXIS, G_L)
               G_K = MESHES(G_NM)%H_REG(KAXIS, G_L)
               G_IROW = CCVAR(G_I, G_J, G_K, UNKH) - ZSL%UNKH_IND(NM_START)
               IF (G_IROW >= 1 .AND. G_IROW <= ZSL%NUNKH_LOCAL) G_ROW_IJK(:, G_IROW) = (/G_I, G_J, G_K, G_NM/)
            ENDDO
            IF (CC_IBM) THEN
               DO G_L = MESHES(G_NM)%H_CPTR(IPZ), MESHES(G_NM)%H_CPTR(IPZ+1) - 1
                  G_ICC = MESHES(G_NM)%H_CUT(G_L)
                  DO G_JCC = 1, CUT_CELL(G_ICC)%NCELL
                     G_IROW = CUT_CELL(G_ICC)%UNKH(G_JCC) - ZSL%UNKH_IND(NM_START)
                     IF (G_IROW >= 1 .AND. G_IROW <= ZSL%NUNKH_LOCAL) G_ROW_IJK(:, G_IROW) = (/CUT_CELL(G_ICC)%IJK(1:3), G_NM/)
                  ENDDO
               ENDDO
            ENDIF
         ENDDO
         G_NM = LOWER_MESH_INDEX
         IF (ZSL%NUNKH_LOCAL == ZSL%NUNKH_TOTAL) THEN
            METAL_UGLMAT_OK = APPLE_GEOM_UGLMAT_SETUP(IPZ, ZSL, (ZSL%MTYPE==SYMM_INDEFINITE), &
                                                      (NMESHES == 1 .AND. G_SINGLE_MESH), G_NM, G_ROW_IJK)
         ENDIF
         IF (.NOT.METAL_UGLMAT_OK) THEN
            CPU_UGLMAT_OK = FDS_ACCEL_CPU_GEOM_UGLMAT_SETUP(IPZ, ZSL, (ZSL%MTYPE==SYMM_INDEFINITE), &
                                                            G_SINGLE_MESH, G_NM, G_ROW_IJK, .TRUE., &
                                                            OPT_COMM=ZSL_COMM(IPZ)%COMM)
         ENDIF
         DEALLOCATE(G_ROW_IJK)
      ENDIF

      IF (.NOT.(METAL_UGLMAT_OK .OR. CPU_UGLMAT_OK)) THEN
#ifdef WITH_HYPRE
      ALLOCATE( ZSL%HYPRE_ZSL%INDICES(MAX(1,ZSL%NUNKH_LOCAL)) )
      CALL HYPRE_IJMATRIXCREATE(ZSL_COMM(IPZ)%COMM,ZSL%LOWER_ROW-1,ZSL%UPPER_ROW-1,&
                                ZSL%LOWER_ROW-1,ZSL%UPPER_ROW-1,ZSL%HYPRE_ZSL%A_H,HYPRE_IERR)

      CALL HYPRE_IJMATRIXSETOBJECTTYPE(ZSL%HYPRE_ZSL%A_H,HYPRE_PARCSR,HYPRE_IERR)
      CALL HYPRE_IJMATRIXINITIALIZE(ZSL%HYPRE_ZSL%A_H,HYPRE_IERR)

      ! Assemble from per-row storage
      DO IROW=1,ZSL%NUNKH_LOCAL
         ZSL%HYPRE_ZSL%INDICES(IROW)=ZSL%LOWER_ROW+IROW-2
         ! Determine row entries and apply indefinite adjustments if needed
         ! The only cell of a sealed zone has no coefficients: its row is set below.
         NII2 = ZSL%ROW_H(IROW)%NNZ; IF (NII2 < 1 .AND. ZSL%NUNKH_TOTAL>1) CYCLE
         ALLOCATE(COLS0(NII2),VALS(NII2))
         K = 0
         IF (ZSL%MTYPE==SYMM_INDEFINITE) THEN
            IF (ZSL%NUNKH_TOTAL==1 .AND. ZSL%NUNKH_LOCAL==1) THEN
               DEALLOCATE(COLS0); DEALLOCATE(VALS)
               ALLOCATE(COLS0(1)); ALLOCATE(VALS(1))
               COLS0(1) = ZSL%NUNKH_TOTAL-1
               VALS(1)  = 1._EB
               ROWARR(1)   = ZSL%HYPRE_ZSL%INDICES(IROW)
               NCOLSARR(1) = 1
               CALL HYPRE_IJMATRIXSETVALUES(ZSL%HYPRE_ZSL%A_H, 1, NCOLSARR, ROWARR, COLS0, VALS, HYPRE_IERR)
               DEALLOCATE(COLS0); DEALLOCATE(VALS)
               CYCLE
            ELSE
               IF(ZSL%UPPER_ROW==ZSL%NUNKH_TOTAL) THEN
                  END_ROW = ZSL%NUNKH_LOCAL-1
               ELSE
                  END_ROW = ZSL%NUNKH_LOCAL
               ENDIF
               IF (IROW <= END_ROW) THEN
                  DO JCOL=1,NII2
                     IF (ZSL%ROW_H(IROW)%JD(JCOL) == ZSL%NUNKH_TOTAL) CYCLE
                     K = K + 1
                     COLS0(K) = ZSL%ROW_H(IROW)%JD(JCOL) - 1
                     VALS(K)  = ZSL%ROW_H(IROW)%D(JCOL)
                  ENDDO
               ELSEIF (ZSL%UPPER_ROW==ZSL%NUNKH_TOTAL .AND. IROW==ZSL%NUNKH_LOCAL) THEN
                  DO JCOL=1,NII2
                     IF (ZSL%ROW_H(IROW)%JD(JCOL) /= ZSL%NUNKH_TOTAL) CYCLE
                     K = K + 1
                     COLS0(K) = ZSL%ROW_H(IROW)%JD(JCOL) - 1
                     VALS(K)  = ZSL%ROW_H(IROW)%D(JCOL)
                  ENDDO
               ENDIF
            ENDIF
         ELSE
            DO JCOL=1,NII2
               K = K + 1
               COLS0(K) = ZSL%ROW_H(IROW)%JD(JCOL) - 1
               VALS(K)  = ZSL%ROW_H(IROW)%D(JCOL)
            ENDDO
         ENDIF
         IF (K > 0) THEN
            ROWARR(1)   = ZSL%HYPRE_ZSL%INDICES(IROW)
            NCOLSARR(1) = K
            CALL HYPRE_IJMATRIXSETVALUES(ZSL%HYPRE_ZSL%A_H, 1, NCOLSARR, ROWARR, COLS0(1:K), VALS(1:K), HYPRE_IERR)
         ENDIF
         DEALLOCATE(COLS0); DEALLOCATE(VALS)
      ENDDO

      CALL HYPRE_IJMATRIXASSEMBLE(ZSL%HYPRE_ZSL%A_H, HYPRE_IERR)
      CALL HYPRE_IJMATRIXGETOBJECT(ZSL%HYPRE_ZSL%A_H, ZSL%HYPRE_ZSL%PARCSR_A_H, HYPRE_IERR)

      ! Create right hand side vector
      CALL HYPRE_IJVECTORCREATE(ZSL_COMM(IPZ)%COMM, ZSL%LOWER_ROW-1, ZSL%UPPER_ROW-1, ZSL%HYPRE_ZSL%F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORSETOBJECTTYPE(ZSL%HYPRE_ZSL%F_H, HYPRE_PARCSR, HYPRE_IERR)
      CALL HYPRE_IJVECTORINITIALIZE(ZSL%HYPRE_ZSL%F_H, HYPRE_IERR)
      ! Create solution vector
      CALL HYPRE_IJVECTORCREATE(ZSL_COMM(IPZ)%COMM, ZSL%LOWER_ROW-1, ZSL%UPPER_ROW-1, ZSL%HYPRE_ZSL%X_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORSETOBJECTTYPE(ZSL%HYPRE_ZSL%X_H, HYPRE_PARCSR, HYPRE_IERR)
      CALL HYPRE_IJVECTORINITIALIZE(ZSL%HYPRE_ZSL%X_H, HYPRE_IERR)
      ! Set values
      CALL HYPRE_IJVECTORSETVALUES(ZSL%HYPRE_ZSL%F_H, ZSL%NUNKH_LOCAL, ZSL%HYPRE_ZSL%INDICES, ZSL%F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORSETVALUES(ZSL%HYPRE_ZSL%X_H, ZSL%NUNKH_LOCAL, ZSL%HYPRE_ZSL%INDICES, ZSL%X_H, HYPRE_IERR)
      ! Assemble vectors
      CALL HYPRE_IJVECTORASSEMBLE(ZSL%HYPRE_ZSL%F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORASSEMBLE(ZSL%HYPRE_ZSL%X_H, HYPRE_IERR)
      ! Get rhs and soln objects
      CALL HYPRE_IJVECTORGETOBJECT(ZSL%HYPRE_ZSL%F_H, ZSL%HYPRE_ZSL%PAR_F_H, HYPRE_IERR)
      CALL HYPRE_IJVECTORGETOBJECT(ZSL%HYPRE_ZSL%X_H, ZSL%HYPRE_ZSL%PAR_X_H, HYPRE_IERR)

      ! Create solver (Parallel Compressed Sparse Row Preconditioned Conjugate Gradient)
      CALL HYPRE_PARCSRPCGCREATE(ZSL_COMM(IPZ)%COMM, ZSL%HYPRE_ZSL%SOLVER, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETMAXITER(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_MAXIT, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETTOL(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_TOL, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETTWONORM(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_SETTWONORM, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETPRINTLEVEL(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_SETPRINTLEVEL, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETLOGGING(ZSL%HYPRE_ZSL%SOLVER, HYPRE_SOLVER_SETLOGGING, HYPRE_IERR)

      ! Set up the Algebraic Multi-Grid (AMG) preconditioner tuned for 3D/2D Poisson systems
      CALL HYPRE_BOOMERAMGCREATE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETPRINTLEVEL(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_SETPRINTLEVEL, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETCOARSENTYPE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_COARSENINGTYPE_ACTIVE, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETRELAXTYPE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_SETRELAXTYPE_ACTIVE, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETNUMSWEEPS(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_NUMSWEEPS, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETTOL(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_TOL, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETMAXITER(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_MAXITER, HYPRE_IERR)
#ifdef WITH_HYPRE_GPU
      CALL HYPRE_BOOMERAMGSETSTRONGTHRSHLD(ZSL%HYPRE_ZSL%PRECOND, &
           MERGE(HYPRE_PRECOND_STRONG_THRES_2D, HYPRE_PRECOND_STRONG_THRES_3D, TWO_D), HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETINTERPTYPE(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_INTERPTYPE, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETPMAXELMTS(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_PMAXELMTS, HYPRE_IERR)
      CALL HYPRE_BOOMERAMGSETTRUNCFACTOR(ZSL%HYPRE_ZSL%PRECOND, HYPRE_PRECOND_TRUNC_FACTOR, HYPRE_IERR)
#endif
      IF (.NOT.TWO_D .AND. .NOT.CC_IBM .AND. ZSL%NUNKH_TOTAL>=HYPRE_PRECOND_AGG_MIN_UNKH) &
         CALL HYPRE_BOOMERAMGSETAGGNUMLEVELS(ZSL%HYPRE_ZSL%PRECOND, 1, HYPRE_IERR)
      CALL HYPRE_PARCSRPCGSETPRECOND(ZSL%HYPRE_ZSL%SOLVER, HYPRE_PRECOND_ID, ZSL%HYPRE_ZSL%PRECOND, HYPRE_IERR)
      ! Solver setup
      IF(WRITE_PARCSRPCG_MATRIX) THEN
         WRITE(FN_PARCSRPCG_MATRIX,'(A,A)') TRIM(CHID),'_hypre_matrix.txt'
         CALL HYPRE_PARCSRMATRIXPRINT(ZSL%HYPRE_ZSL%PARCSR_A_H, TRIM(FN_PARCSRPCG_MATRIX), &
                                      LEN(TRIM(FN_PARCSRPCG_MATRIX)), HYPRE_IERR)
      ENDIF
      CALL HYPRE_PARCSRPCGSETUP(ZSL%HYPRE_ZSL%SOLVER, ZSL%HYPRE_ZSL%PARCSR_A_H,&
                              ZSL%HYPRE_ZSL%PAR_F_H, ZSL%HYPRE_ZSL%PAR_X_H, HYPRE_IERR)
#else
      WRITE(LU_ERR,'(A,I6)') 'ERROR(UGLMAT): Metal pressure solver setup failed (HYPRE not enabled) for zone ',IPZ
      STOP_STATUS = SETUP_STOP
#endif
      ENDIF
   ENDIF
#endif /* WITH_HYPRE || WITH_APPLE_SILICON */

   CASE(POLY_PCG_FLAG) LIBRARY_SELECT
   POLY_NNZ_LOC = 0
   IF (ZSL%NUNKH_LOCAL>0 .AND. ALLOCATED(ZSL%ROW_H)) THEN
      DO IROW=1,ZSL%NUNKH_LOCAL
         POLY_NNZ_LOC = POLY_NNZ_LOC + ZSL%ROW_H(IROW)%NNZ
      ENDDO
   ENDIF
   ALLOCATE(POLY_IA(ZSL%NUNKH_LOCAL+1),POLY_GCOLS(MAX(POLY_NNZ_LOC,1)),POLY_VALS(MAX(POLY_NNZ_LOC,1)))
   POLY_K = 0
   IF (ZSL%NUNKH_LOCAL>0 .AND. ALLOCATED(ZSL%ROW_H)) THEN
      DO IROW=1,ZSL%NUNKH_LOCAL
         POLY_IA(IROW) = POLY_K + 1
         DO JCOL=1,ZSL%ROW_H(IROW)%NNZ
            POLY_K = POLY_K + 1
            POLY_GCOLS(POLY_K) = ZSL%ROW_H(IROW)%JD(JCOL)
            POLY_VALS(POLY_K)  = ZSL%ROW_H(IROW)%D(JCOL)
         ENDDO
      ENDDO
   ENDIF
   POLY_IA(ZSL%NUNKH_LOCAL+1) = POLY_K + 1
   POLY_PRESET_ID = POLY_PRESET_FROM_DEG_GLOB(POLY_DEGREE)
   CALL POLY_PCG_SELECT_PRESET(POLY_PRESET_ID,POLY_M_DEG,POLY_OMEGA,POLY_COEFFS)
   CALL POLY_DIST_CSR_SETUP(ZSL%POLY_CSR,MPI_COMM_WORLD,ZSL%LOWER_ROW,ZSL%NUNKH_LOCAL, &
                            ZSL%NUNKH_TOTAL,POLY_K,POLY_IA,POLY_GCOLS,POLY_VALS,POLY_OMEGA,IERR_OUT=POLY_IERR)
   DEALLOCATE(POLY_IA,POLY_GCOLS,POLY_VALS)
   IF (POLY_IERR/=0) THEN
      IF (ALLOCATED(ZSL%ROW_H)) DEALLOCATE(ZSL%ROW_H)
      CALL SHUTDOWN('ERROR: POLY_DIST_CSR_SETUP failed in GET_H_MATRIX_LUDCMP',PROCESS_0_ONLY=.TRUE.)
      RETURN
   ENDIF

   END SELECT LIBRARY_SELECT

   ! Deallocate ROW_H:
   IF(ALLOCATED(ZSL%ROW_H)) DEALLOCATE(ZSL%ROW_H)

ENDDO IPZ_LOOP

! Set level MSG to 0 for solution:
IF(GLMAT_VERBOSE) MSGLVL = 0

END SUBROUTINE GET_H_MATRIX_LUDCMP

! -------------------------------- SET_CLUSTER_SOLVER_IPARM ---------------------------------
#ifdef WITH_MKL
SUBROUTINE SET_CLUSTER_SOLVER_IPARM

! Define control parameter vector iparm:
IF(ALLOCATED(IPARM)) DEALLOCATE(IPARM)
ALLOCATE(IPARM(64)); IPARM(:) = 0

IPARM(1) = 1   ! no solver default
! Pardiso: IPARM(2) = 2   ! fill-in reordering from METIS
IF (N_MPI_PROCESSES > 4) THEN ! Typical number of computing cores inside one chip.
   IPARM(2) =10   ! 10 = MPI Parallel fill-in reordering from METIS. If 3 = OpenMP parallel reordering in Master Node.
ELSE              ! Note IPARM(2)=10 has a bug which has been fixed from Intel MKL 2018 update 2 onwards.
   IPARM(2) = 3
ENDIF
IPARM(4) = 0   ! no iterative-direct algorithm
IPARM(5) = 0   ! no user fill-in reducing permutation
IPARM(6) = 0   ! =0 solution on the first n components of x
IPARM(8) = 0   ! automatic iterative refinement steps
IPARM(10) = 13 ! perturb the pivot elements with 1E-13
IPARM(11) = 1  ! overridden per-zone before each CLUSTER_SPARSE_SOLVER call according to ZSL%MTYPE
IPARM(13) = 1  ! overridden per-zone before each CLUSTER_SPARSE_SOLVER call according to ZSL%MTYPE
IPARM(14) = 0  ! Output: number of perturbed pivots
IPARM(18) = 0  !-1 ! Output: number of nonzeros in the factor LU
IPARM(19) = 0  !-1 ! Output: Mflops for LU factorization
IPARM(20) = 0  ! Output: Numbers of CG Iterations

IPARM(21) = 1  ! 1x1 diagonal pivoting for symmetric indefinite matrices.

IPARM(24) = 0

IPARM(27) = 0  ! Skip O(nnz) matrix checker in production; enable only when CHECK_POISSON
IF (CHECK_POISSON) IPARM(27) = 1

IPARM(40) = 2  ! Matrix, solution and rhs provided in distributed assembled matrix input format.

END SUBROUTINE SET_CLUSTER_SOLVER_IPARM
#endif

! -------------------------------- GET_BCS_H_MATRIX ---------------------------------

SUBROUTINE GET_BCS_H_MATRIX

USE MPI_F08
USE COMPLEX_GEOMETRY, ONLY : CC_IDRC
USE CC_SCALARS, ONLY : GET_CC_UNKH, GET_CFACE_OPEN_BC_COEF
INTEGER :: NM,NM1,JLOC,JCOL,IND(LOW_IND:HIGH_IND),IND_LOC(LOW_IND:HIGH_IND),IERR,IIG,JJG,KKG,IW,ILH,JLH,KLH,IRC
REAL(EB):: AF,IDX,BIJ
TYPE(WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
INTEGER :: H_MAT_IVEC

IPZ_LOOP : DO IPZ=0,N_ZONE_GLOBMAT
   ZSL => ZONE_SOLVE(IPZ)

   NM1 = NM_START

   H_MAT_IVEC = 0
   ! Main Mesh Loop:
   MESH_LOOP_1 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      WALL_LOOP_1 : DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         ! Only OPEN_BOUNDARY leads to a Dirichlet BC for H when we solve the problem on the whole
         ! unstructured domain. Everything else leads to Neuman BCs on H, no need to modify D_MAT_HP.
         IF ( WC%BOUNDARY_TYPE/=OPEN_BOUNDARY ) CYCLE
         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IF((.NOT.CC_IBM .AND. CCVAR(IIG,JJG,KKG,UNKH)<1) &
             .OR. ZONE_SOLVE(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
         ! Unknowns on related cells:
         IF(CCVAR(IIG,JJG,KKG,CGSC)==IS_GASPHASE .OR. PRES_ON_WHOLE_DOMAIN) THEN
            IND(LOW_IND)  = CCVAR(IIG,JJG,KKG,UNKH)  ! internal cell.
         ELSEIF(CCVAR(IIG,JJG,KKG,CGSC)==IS_CUTCFE) THEN
            CALL GET_CC_UNKH(IIG,JJG,KKG,IND(LOW_IND))
         ELSE
            CYCLE ! Solid cell and .NOT.PRES_ON_WHOLE_DOMAIN
         ENDIF

         IND_LOC(LOW_IND) = IND(LOW_IND) - ZSL%UNKH_IND(NM1) ! All row indexes must refer to ind_loc.
         ILH           = 0; JLH = 0; KLH = 0
         SELECT CASE(BC%IOR)
         CASE( IAXIS)
            AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG-1)) * DZ(KKG); ILH = -1; IDX= RDXN(IIG+ILH)
         CASE(-IAXIS)
            AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG  )) * DZ(KKG);           IDX= RDXN(IIG+ILH)
         CASE( JAXIS)
            AF  = DX(IIG)*DZ(KKG); JLH= -1; IDX= RDYN(JJG+JLH)
         CASE(-JAXIS)
            AF  = DX(IIG)*DZ(KKG);          IDX= RDYN(JJG+JLH)
         CASE( KAXIS)
            AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG); KLH = -1; IDX= RDZN(KKG+KLH)
         CASE(-KAXIS)
            AF  = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG  ))* DX(IIG);           IDX= RDZN(KKG+KLH)
         END SELECT
         IF (CC_IBM) THEN
            IRC = FCVAR(IIG+ILH,JJG+JLH,KKG+KLH,CC_IDRC,ABS(BC%IOR))
            IF(IRC > 0) IDX = 1._EB / ( RC_FACE(IRC)%XCEN(ABS(BC%IOR),HIGH_IND) - RC_FACE(IRC)%XCEN(ABS(BC%IOR),LOW_IND) )
         ENDIF
         ! Now add to Adiff corresponding coeff:
         BIJ = IDX*AF
         ! Case of unstructured projection:
         IF(WC%CUT_FACE_INDEX>0) CALL GET_CFACE_OPEN_BC_COEF(NM,WC%CUT_FACE_INDEX,BOUNDARY_COORD(WC%BC_INDEX)%IOR,IDX,BIJ)

         ! Find diagonal column number in per-row JD
         JCOL = -1
         DO JLOC = 1,ZSL%ROW_H(IND_LOC(LOW_IND))%NNZ
            IF (IND(LOW_IND) == ZSL%ROW_H(IND_LOC(LOW_IND))%JD(JLOC)) THEN
               JCOL = JLOC
               EXIT
            ENDIF
         ENDDO
         ! Add diagonal coefficient due to DIRICHLET BC:
         ZSL%ROW_H(IND_LOC(LOW_IND))%D(JCOL) = ZSL%ROW_H(IND_LOC(LOW_IND))%D(JCOL) + 2._EB*BIJ
         ! Add to mesh dirichlet bc counter
         H_MAT_IVEC = H_MAT_IVEC + 1
      ENDDO WALL_LOOP_1
   ENDDO MESH_LOOP_1

   ! Is the resulting Matrix Indefinite?
   ! Here all reduce with sum among MPI processes:
   IF (N_MPI_PROCESSES > 1) CALL MPI_ALLREDUCE(MPI_IN_PLACE,H_MAT_IVEC,1,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD,IERR)
   IF ( H_MAT_IVEC > 0 ) THEN
      ZSL%MTYPE = SYMM_POSITIVE_DEFINITE ! At least one Dirichlet BC, matrix positive definite.
   ELSE
      ZSL%MTYPE = SYMM_INDEFINITE ! Indefinite.
   ENDIF
ENDDO IPZ_LOOP

RETURN
END SUBROUTINE GET_BCS_H_MATRIX

! --------------------------------- GET_H_MATRIX ------------------------------------

SUBROUTINE GET_H_MATRIX

USE CC_SCALARS, ONLY : GET_H_MATRIX_CC
INTEGER :: NM,NM1,NREG
INTEGER :: LOW_FACE,HIGH_FACE,X1AXIS,X2AXIS,X3AXIS,IFACE
REAL(EB), POINTER, DIMENSION(:)   :: DX1,DX2,DX3
INTEGER :: I,J,K,I1,I2,I3,IIP,JJP,KKP,IIM,JJM,KKM
INTEGER :: ILOC,JLOC,IROW,JCOL,IND(LOW_IND:HIGH_IND),IND_LOC(LOW_IND:HIGH_IND)
REAL(EB):: AF,IDX,BIJ,KFACE(1:2,1:2)  ! KFACE still used for regular internal faces
TYPE(CC_REGFACE_TYPE), POINTER, DIMENSION(:) :: RGF
TYPE(WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE (EXTERNAL_WALL_TYPE), POINTER :: EWC
INTEGER :: IIG,JJG,KKG,II,JJ,KK,IOR,LOCROW,IW
INTEGER :: IIO,JJO,KKO,NOM  ! Grid refinement: loop indices and neighboring mesh number
INTEGER :: II_NOM,JJ_NOM,KK_NOM  ! Grid refinement: guard cell indices in neighboring mesh
INTEGER :: IUNK_INT,IUNK_EXT,IROW_INT  ! Grid refinement: unknown numbers for internal and external cells
REAL(EB):: AF_INT,AF_EXT,DX_INT,DX_EXT  ! Grid refinement: areas and distances for both cells
TYPE(MESH_TYPE), POINTER :: M2  ! Grid refinement: pointer to neighboring mesh
TYPE(OMESH_TYPE), POINTER :: OM  ! Grid refinement: pointer to OMESH data
LOGICAL :: FLG

IPZ_LOOP : DO IPZ=0,N_ZONE_GLOBMAT

   ZSL => ZONE_SOLVE(IPZ)

   NM1 = NM_START

   ! Main Mesh Loop:
   MESH_LOOP_1 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      ! X direction bounds:
      ILO_FACE = 0             ! Low mesh boundary face index.
      IHI_FACE = IBAR          ! High mesh boundary face index.
      ILO_CELL = ILO_FACE + 1  ! First internal cell index. See notes.
      IHI_CELL = IHI_FACE      ! Last internal cell index.
      ! Y direction bounds:
      JLO_FACE = 0             ! Low mesh boundary face index.
      JHI_FACE = JBAR          ! High mesh boundary face index.
      JLO_CELL = JLO_FACE + 1  ! First internal cell index. See notes.
      JHI_CELL = JHI_FACE      ! Last internal cell index.
      ! Z direction bounds:
      KLO_FACE = 0             ! Low mesh boundary face index.
      KHI_FACE = KBAR          ! High mesh boundary face index.
      KLO_CELL = KLO_FACE + 1  ! First internal cell index. See notes.
      KHI_CELL = KHI_FACE      ! Last internal cell index.

      ! Regular Faces
      AXIS_LOOP_1 : DO X1AXIS=IAXIS,KAXIS
         NREG = MESHES(NM)%NREGFACE_H(X1AXIS)
         IIM = 0; JJM = 0; KKM = 0
         IIP = 0; JJP = 0; KKP = 0
         SELECT CASE(X1AXIS)
         CASE(IAXIS)
            RGF => REGFACE_IAXIS_H
            IIP = 1; LOW_FACE=ILO_FACE; HIGH_FACE=IHI_FACE
            X2AXIS=JAXIS; X3AXIS=KAXIS
            DX1 => DXN
            DX2 => DY
            DX3 => DZ
         CASE(JAXIS)
            RGF => REGFACE_JAXIS_H
            JJP = 1; LOW_FACE=JLO_FACE; HIGH_FACE=JHI_FACE
            X2AXIS=KAXIS; X3AXIS=IAXIS
            DX1 => DYN
            DX2 => DZ
            DX3 => DX
         CASE(KAXIS)
            RGF => REGFACE_KAXIS_H
            KKP =  1; LOW_FACE=KLO_FACE; HIGH_FACE=KHI_FACE
            X2AXIS=IAXIS; X3AXIS=JAXIS
            DX1 => DZN
            DX2 => DX
            DX3 => DY
         END SELECT

         IFACE_LOOP_1 : DO IFACE=1,NREG
            I  = RGF(IFACE)%IJK(IAXIS);  J  = RGF(IFACE)%IJK(JAXIS);  K  = RGF(IFACE)%IJK(KAXIS)
            IF(ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
            I1 = RGF(IFACE)%IJK(X1AXIS); I2 = RGF(IFACE)%IJK(X2AXIS); I3 = RGF(IFACE)%IJK(X3AXIS)
            ! Unknowns on related cells:
            IND(LOW_IND)     = CCVAR(I+IIM,J+JJM,K+KKM,UNKH)
            IND(HIGH_IND)    = CCVAR(I+IIP,J+JJP,K+KKP,UNKH)
            IND_LOC(LOW_IND) = IND(LOW_IND) - ZSL%UNKH_IND(NM1) ! All row indexes must refer to ind_loc.
            IND_LOC(HIGH_IND)= IND(HIGH_IND)- ZSL%UNKH_IND(NM1)
            ! Face Area and inv DX1:
            IF (CYLINDRICAL) THEN
               SELECT CASE(X1AXIS)
               CASE(IAXIS); AF  = R(I) *DX3(I3)
               CASE(KAXIS); AF  = RC(I)*DX2(I2)
               END SELECT
            ELSE
               AF  = DX2(I2)*DX3(I3)
            ENDIF
            IDX =    1._EB/DX1(I1)
            ! Now add to Adiff corresponding coeff:
            BIJ = IDX*AF
            ! Cols    ind(1)          ind(2)
            KFACE(1,1)= BIJ; KFACE(1,2)=-BIJ ! Row ind(1)
            KFACE(2,1)=-BIJ; KFACE(2,2)= BIJ ! Row ind(2)

            DO ILOC = LOW_IND,HIGH_IND                   ! Local row number in Kface
               DO JLOC = LOW_IND,HIGH_IND                ! Local col number in Kface, JD
                  IROW = IND_LOC(ILOC)                   ! Unknown number.
                  JCOL = RGF(IFACE)%JD(ILOC,JLOC)
                  ZSL%ROW_H(IROW)%D(JCOL) = ZSL%ROW_H(IROW)%D(JCOL) + KFACE(ILOC,JLOC)
               ENDDO
            ENDDO
         ENDDO IFACE_LOOP_1
         NULLIFY(RGF)
      ENDDO AXIS_LOOP_1

      ! Next, Wall faces of type INTERPOLATED_BOUNDARY or PERIODIC_BOUNDARY:
      ! Here We have to do something about WALL cells that are also cut-faces, who wins? Make cut-faces take precedence.
      !
      ! MODIFICATION FOR GRID REFINEMENT:
      ! Loop over ALL cells in neighboring mesh and compute flux coupling coefficients for each.
      ! Column indices are searched on-the-fly (no pre-storage needed).
      !
      LOCROW = LOW_IND
      WALL_LOOP_1 : DO IW=1,N_EXTERNAL_WALL_CELLS

         WC => WALL(IW)
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         EWC=>EXTERNAL_WALL(IW)

         FLG = WC%BOUNDARY_TYPE==PERIODIC_BOUNDARY .OR. WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY
         IF(PRES_ON_WHOLE_DOMAIN) &
         FLG = FLG .OR. WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. EWC%NOM > 0)
         IF ( .NOT.FLG .OR. EWC%NOM<1) CYCLE ! Here if NOM==0 means it is an OBST laying on an external boundary -> CYCLE

         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG; II = BC%II; JJ = BC%JJ; KK = BC%KK;
         IF(ZONE_SOLVE(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE

         IOR = BC%IOR

         ! Skip faces connected to cut-cells or solid - handled by GET_H_GUARD_CUTCELL
         IF (CC_IBM) THEN
            IF (CCVAR(IIG,JJG,KKG,CC_CGSC)/=IS_GASPHASE .OR. CCVAR(II,JJ,KK,CC_CGSC)/=IS_GASPHASE) CYCLE
         ENDIF

         ! IUNK_INT and IROW_INT:
         IUNK_INT = CCVAR(IIG,JJG,KKG,UNKH)  ! internal.
         IROW_INT = IUNK_INT - ZSL%UNKH_IND(NM1)

         ! Get neighboring mesh information:
         NOM = EWC%NOM
         M2 => MESHES(NOM)
         OM => OMESH(NOM)

         ! Loop over ALL cells in the neighboring mesh that share this boundary face:
         DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
            DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
               DO IIO = EWC%IIO_MIN, EWC%IIO_MAX

                  ! Get unknown number for external cell in neighboring mesh:
                  IUNK_EXT = OM%MUNKH(IIO,JJO,KKO)

                  ! For UGLMAT, skip if external cell is solid:
                  IF ( .NOT.PRES_ON_WHOLE_DOMAIN .AND.IUNK_EXT <= 0) CYCLE

                  ! GRID REFINEMENT: Compute guard cell location in neighboring mesh based on IOR
                  CALL COMPUTE_GUARD_CELL_INDEXES(IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)

                  ! Check if external cell has INTERPOLATED_BOUNDARY type
                  ! If not INTERPOLATED_BOUNDARY, skip (zero coefficient, no flux coupling)
                  IF (ALLOCATED(OM%EWC_TYPE)) THEN
                     IF (OM%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) /= INTERPOLATED_BOUNDARY) CYCLE
                  ENDIF

                  ! Area of INTERNAL cell face (current mesh):
                  SELECT CASE(IOR)
                  CASE( IAXIS, -IAXIS)
                     IF (CYLINDRICAL) THEN
                        AF_INT = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*R(IIG)) * DZ(KKG)
                     ELSE
                        AF_INT = DY(JJG) * DZ(KKG)
                     ENDIF
                  CASE( JAXIS, -JAXIS)
                     AF_INT = DX(IIG) * DZ(KKG)
                  CASE( KAXIS, -KAXIS)
                     IF (CYLINDRICAL) THEN
                        AF_INT = ((1._EB-CYL_FCT)*DY(JJG) + CYL_FCT*RC(IIG)) * DX(IIG)
                     ELSE
                        AF_INT = DX(IIG) * DY(JJG)
                     ENDIF
                  END SELECT

                  ! Area of EXTERNAL cell face (other mesh):
                  SELECT CASE(IOR)
                  CASE( IAXIS, -IAXIS)
                     IF (CYLINDRICAL) THEN
                        AF_EXT = ((1._EB-CYL_FCT)*M2%DY(JJO) + CYL_FCT*M2%R(IIO)) * M2%DZ(KKO)
                     ELSE
                        AF_EXT = M2%DY(JJO) * M2%DZ(KKO)
                     ENDIF
                  CASE( JAXIS, -JAXIS)
                     AF_EXT = M2%DX(IIO) * M2%DZ(KKO)
                  CASE( KAXIS, -KAXIS)
                     IF (CYLINDRICAL) THEN
                        AF_EXT = ((1._EB-CYL_FCT)*M2%DY(JJO) + CYL_FCT*M2%RC(IIO)) * M2%DX(IIO)
                     ELSE
                        AF_EXT = M2%DX(IIO) * M2%DY(JJO)
                     ENDIF
                  END SELECT

                  ! Use the MINIMUM area (actual contact/intersection area):
                  AF = MIN(AF_INT, AF_EXT)

                  ! Centroid-to-seam-face distances, each computed in its own mesh frame.
                  CALL REG_INTERP_WALL_DISTANCES(IOR,IIG,JJG,KKG,NOM,IIO,JJO,KKO,DX_INT,DX_EXT)

                  ! Inverse of total distance between cell centers:
                  IDX = 1._EB / (DX_INT + DX_EXT)

                  ! Flux coupling coefficient:
                  BIJ = IDX * AF

                  ! (1) Add to DIAGONAL of internal cell row:
                  DO JLOC = 1, ZSL%ROW_H(IROW_INT)%NNZ
                     IF (IUNK_INT == ZSL%ROW_H(IROW_INT)%JD(JLOC)) THEN
                        ZSL%ROW_H(IROW_INT)%D(JLOC) = ZSL%ROW_H(IROW_INT)%D(JLOC) + BIJ
                        EXIT
                     ENDIF
                  ENDDO

                  ! (2) Add to OFF-DIAGONAL coupling to external cell:
                  DO JLOC = 1, ZSL%ROW_H(IROW_INT)%NNZ
                     IF (IUNK_EXT == ZSL%ROW_H(IROW_INT)%JD(JLOC)) THEN
                        ZSL%ROW_H(IROW_INT)%D(JLOC) = ZSL%ROW_H(IROW_INT)%D(JLOC) - BIJ
                        EXIT
                     ENDIF
                  ENDDO

               ENDDO ! IIO loop
            ENDDO ! JJO loop
         ENDDO ! KKO loop

      ENDDO WALL_LOOP_1

      ! Contribution to Laplacian matrix from RC and cut-faces:
      IF ( CC_IBM ) CALL GET_H_MATRIX_CC(NM,NM1,IPZ)

   ENDDO MESH_LOOP_1
ENDDO IPZ_LOOP
RETURN
END SUBROUTINE GET_H_MATRIX


! --------------------------- GET_MATRIXGRAPH_H_WHLDOM ------------------------------

SUBROUTINE GET_MATRIXGRAPH_H_WHLDOM

USE CC_SCALARS, ONLY : GET_CC_MATRIXGRAPH_H, ADD_INPLACE_NNZ_H_WHLDOM
USE MPI_F08

! Local Variables:
INTEGER :: NM
INTEGER :: X1AXIS,IFACE,I,I1,J,K,IND(LOW_IND:HIGH_IND),IND_LOC(LOW_IND:HIGH_IND)
INTEGER :: LOCROW,IIND,NII,ILOC
INTEGER :: NREG,IIM,JJM,KKM,IIP,JJP,KKP,LOW_FACE,HIGH_FACE,IW,IIG,JJG,KKG,II,JJ,KK,ICF
TYPE(CC_REGFACE_TYPE), POINTER, DIMENSION(:) :: RGF
TYPE(CC_RCFACE_TYPE), POINTER :: RCF
TYPE(WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
INTEGER :: IIO,JJO,KKO,NOM  ! Grid refinement: loop indices and neighboring mesh number
INTEGER :: II_NOM,JJ_NOM,KK_NOM  ! Grid refinement: guard cell indices in neighboring mesh
LOGICAL :: FLG

! Write number of pressure unknowns to output:
IF (MY_RANK==0 .AND. GLMAT_VERBOSE) THEN
   WRITE(LU_OUTPUT,'(A)') '   Using GLMAT as pressure solver. List of H unknown numbers per proc:'
ENDIF

! Dump PRES_ZONE on each REG, RC and Cut-face of my MESHES:
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)
   ! Regular faces:
   DO X1AXIS=IAXIS,KAXIS
      SELECT CASE(X1AXIS)
      CASE(IAXIS); RGF=>MESHES(NM)%REGFACE_IAXIS_H
      CASE(JAXIS); RGF=>MESHES(NM)%REGFACE_JAXIS_H
      CASE(KAXIS); RGF=>MESHES(NM)%REGFACE_KAXIS_H
      END SELECT
      DO IFACE=1,MESHES(NM)%NREGFACE_H(X1AXIS)
         I = RGF(IFACE)%IJK(IAXIS); J = RGF(IFACE)%IJK(JAXIS); K = RGF(IFACE)%IJK(KAXIS)
         RGF(IFACE)%PRES_ZONE=ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT
      ENDDO
   ENDDO
   ! RC faces:
   DO IFACE=1,MESHES(NM)%CC_NRCFACE_H
      RCF => RC_FACE(MESHES(NM)%RCF_H(IFACE));
      I   = RCF%IJK(IAXIS); J = RCF%IJK(JAXIS); K = RCF%IJK(KAXIS); X1AXIS = RCF%IJK(KAXIS+1)
      RCF%PRES_ZONE=ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT
   ENDDO
   ! Cut faces:
   DO ICF=1,MESHES(NM)%N_CUTFACE_MESH
      I = CUT_FACE(ICF)%IJK(IAXIS)
      J = CUT_FACE(ICF)%IJK(JAXIS)
      K = CUT_FACE(ICF)%IJK(KAXIS)
      CUT_FACE(ICF)%PRES_ZONE=ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT
   ENDDO
ENDDO

! Now Loop by Pressure Zone:
IPZ_LOOP : DO IPZ=0,N_ZONE_GLOBMAT

   ZSL => ZONE_SOLVE(IPZ)
   ZSL%NUNKH_LOCAL = SUM(ZSL%NUNKH_LOC(LOWER_MESH_INDEX:UPPER_MESH_INDEX))
   ! Allocate per-row variable storage for graph build (ROW_H):
   IF (ALLOCATED(ZSL%ROW_H)) DEALLOCATE(ZSL%ROW_H)
   IF (ZSL%NUNKH_LOCAL > 0) THEN
      ALLOCATE(ZSL%ROW_H(1:ZSL%NUNKH_LOCAL))
   ELSE
      ALLOCATE(ZSL%ROW_H(1:1))
   ENDIF

   ! Define NM_START: first mesh that belongs to the processor.
   NM_START = LOWER_MESH_INDEX

   ! First run over all regular and gasphase cut faces and insert-add lists of related unknows per unknown:
   MESH_LOOP_1 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      ! X direction bounds:
      ILO_FACE = 0            ! Low mesh boundary face index.
      IHI_FACE = IBAR         ! High mesh boundary face index.
      ILO_CELL = ILO_FACE + 1 ! First internal cell index. See notes.
      IHI_CELL = IHI_FACE     ! Last internal cell index.
      ! Y direction bounds:
      JLO_FACE = 0            ! Low mesh boundary face index.
      JHI_FACE = JBAR         ! High mesh boundary face index.
      JLO_CELL = JLO_FACE + 1 ! First internal cell index. See notes.
      JHI_CELL = JHI_FACE     ! Last internal cell index.
      ! Z direction bounds:
      KLO_FACE = 0            ! Low mesh boundary face index.
      KHI_FACE = KBAR         ! High mesh boundary face index.
      KLO_CELL = KLO_FACE + 1 ! First internal cell index. See notes.
      KHI_CELL = KHI_FACE     ! Last internal cell index.

      ! Regular Faces
      AXIS_LOOP_1 : DO X1AXIS=IAXIS,KAXIS
         NREG = MESHES(NM)%NREGFACE_H(X1AXIS)
         IIM = 0; JJM = 0; KKM = 0
         IIP = 0; JJP = 0; KKP = 0
         SELECT CASE(X1AXIS)
         CASE(IAXIS)
            RGF => REGFACE_IAXIS_H
            IIP = 1; LOW_FACE=ILO_FACE; HIGH_FACE=IHI_FACE
         CASE(JAXIS)
            RGF => REGFACE_JAXIS_H
            JJP = 1; LOW_FACE=JLO_FACE; HIGH_FACE=JHI_FACE
         CASE(KAXIS)
            RGF => REGFACE_KAXIS_H
            KKP = 1; LOW_FACE=KLO_FACE; HIGH_FACE=KHI_FACE
         END SELECT

         IFACE_LOOP_1 : DO IFACE=1,NREG
            I = RGF(IFACE)%IJK(IAXIS); J = RGF(IFACE)%IJK(JAXIS); K = RGF(IFACE)%IJK(KAXIS); I1 = RGF(IFACE)%IJK(X1AXIS)
            IF(ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
            ! Unknowns on related cells:
            IND(LOW_IND)     = CCVAR(I+IIM,J+JJM,K+KKM,UNKH)
            IND(HIGH_IND)    = CCVAR(I+IIP,J+JJP,K+KKP,UNKH)
            IND_LOC(LOW_IND) = IND(LOW_IND) - ZSL%UNKH_IND(NM_START) ! All row indexes must refer to ind_loc.
            IND_LOC(HIGH_IND)= IND(HIGH_IND)- ZSL%UNKH_IND(NM_START)

            CALL ADD_INPLACE_NNZ_H_WHLDOM(LOW_IND,HIGH_IND,IND,IND_LOC,IPZ)
         ENDDO IFACE_LOOP_1
         NULLIFY(RGF)
      ENDDO AXIS_LOOP_1

      ! Next, Wall faces of type INTERPOLATED_BOUNDARY or PERIODIC_BOUNDARY:
      ! Here We have to do something about WALL cells that are also cut-faces, who wins? Make cut-faces take precedence.
      !
      ! MODIFICATION FOR GRID REFINEMENT:
      ! Loop over ALL cells in the neighboring mesh (EWC%IIO_MIN:IIO_MAX, etc.) to handle cases where
      ! one coarse cell in this mesh connects to multiple fine cells in the neighboring mesh.
      !
      LOCROW = LOW_IND
      WALL_LOOP_1 : DO IW=1,N_EXTERNAL_WALL_CELLS
         WC => WALL(IW)
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         EWC=>EXTERNAL_WALL(IW)
         FLG = WC%BOUNDARY_TYPE==PERIODIC_BOUNDARY .OR. WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY
         IF(PRES_ON_WHOLE_DOMAIN) &
         FLG = FLG .OR. WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. EWC%NOM > 0)
         IF ( .NOT.FLG .OR. EWC%NOM<1) CYCLE ! Here if NOM==0 means it is an OBST laying on an external boundary -> CYCLE

         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG; II = BC%II; JJ = BC%JJ; KK = BC%KK;
         IF(ZONE_SOLVE(PRESSURE_ZONE(IIG,JJG,KKG))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE

         ! Skip faces connected to cut-cells or solid - handled by GET_CC_MATRIXGRAPH_H
         IF (CC_IBM) THEN
            IF (CCVAR(IIG,JJG,KKG,CC_CGSC)/=IS_GASPHASE .OR. CCVAR(II,JJ,KK,CC_CGSC)/=IS_GASPHASE) CYCLE
         ENDIF

         ! Get the neighboring mesh number:
         NOM = EWC%NOM

         ! Loop over ALL cells in the neighboring mesh that share this boundary face.
         ! For same refinement: IIO_MIN==IIO_MAX (single cell)
         ! For 2:1 refinement: IIO_MIN to IIO_MAX spans 2 cells in one direction (4 cells for face, 8 for edge)
         ! For 4:1 refinement: spans 4 cells in one direction (16 cells for face)
         !
         DO KKO = EWC%KKO_MIN, EWC%KKO_MAX
            DO JJO = EWC%JJO_MIN, EWC%JJO_MAX
               DO IIO = EWC%IIO_MIN, EWC%IIO_MAX

                  ! For UGLMAT, check if the external cell is gas phase:
                  IF(.NOT.PRES_ON_WHOLE_DOMAIN .AND. OMESH(NOM)%MUNKH(IIO,JJO,KKO) <= 0) CYCLE

                  ! GRID REFINEMENT: Compute guard cell location in neighboring mesh based on IOR
                  CALL COMPUTE_GUARD_CELL_INDEXES(BC%IOR, IIO, JJO, KKO, II_NOM, JJ_NOM, KK_NOM)

                  ! Check if external cell has INTERPOLATED_BOUNDARY type
                  ! If not INTERPOLATED_BOUNDARY, skip (no connectivity, zero gradient)
                  IF (ALLOCATED(OMESH(NOM)%EWC_TYPE)) THEN
                     IF (OMESH(NOM)%EWC_TYPE(II_NOM,JJ_NOM,KK_NOM) /= INTERPOLATED_BOUNDARY) CYCLE
                  ENDIF

                  ! Unknown numbers on related cells:
                  IND(LOW_IND)  = CCVAR(IIG,JJG,KKG,UNKH)        ! internal cell in this mesh
                  IND(HIGH_IND) = OMESH(NOM)%MUNKH(IIO,JJO,KKO)  ! cell in neighboring mesh

                  ! Convert to local row numbering:
                  IND_LOC(LOW_IND)  = IND(LOW_IND)  - ZSL%UNKH_IND(NM_START)
                  IND_LOC(HIGH_IND) = IND(HIGH_IND) - ZSL%UNKH_IND(NM_START)

                  ! Add this connectivity to the matrix graph.
                  ! This function adds IND(HIGH_IND) to the column list (JD array) of row IND(LOW_IND),
                  ! and vice versa for symmetric matrices.
                  CALL ADD_INPLACE_NNZ_H_WHLDOM(LOCROW,LOCROW,IND,IND_LOC,IPZ)

               ENDDO ! IIO loop
            ENDDO ! JJO loop
         ENDDO ! KKO loop

      ENDDO WALL_LOOP_1

      ! Finally Add nonzeros corresponding to RC_FACE, CUT_FACE
      IF (CC_IBM) CALL GET_CC_MATRIXGRAPH_H(NM,NM_START,IPZ,.TRUE.)

   ENDDO MESH_LOOP_1

   ! Now add local column location to Faces data structures:
   MESH_LOOP_2 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      ! X direction bounds:
      ILO_FACE = 0            ! Low mesh boundary face index.
      IHI_FACE = IBAR         ! High mesh boundary face index.
      ILO_CELL = ILO_FACE + 1 ! First internal cell index. See notes.
      IHI_CELL = IHI_FACE     ! Last internal cell index.
      ! Y direction bounds:
      JLO_FACE = 0            ! Low mesh boundary face index.
      JHI_FACE = JBAR         ! High mesh boundary face index.
      JLO_CELL = JLO_FACE + 1 ! First internal cell index. See notes.
      JHI_CELL = JHI_FACE     ! Last internal cell index.
      ! Z direction bounds:
      KLO_FACE = 0            ! Low mesh boundary face index.
      KHI_FACE = KBAR         ! High mesh boundary face index.
      KLO_CELL = KLO_FACE + 1 ! First internal cell index. See notes.
      KHI_CELL = KHI_FACE     ! Last internal cell index.
      ! Regular Faces, loop is similar to before:
      AXIS_LOOP_2 : DO X1AXIS=IAXIS,KAXIS
         NREG = MESHES(NM)%NREGFACE_H(X1AXIS)
         IIM = 0; JJM = 0; KKM = 0
         IIP = 0; JJP = 0; KKP = 0
         SELECT CASE(X1AXIS)
         CASE(IAXIS)
            RGF => REGFACE_IAXIS_H
            IIP = 1; LOW_FACE=ILO_FACE; HIGH_FACE=IHI_FACE
         CASE(JAXIS)
            RGF => REGFACE_JAXIS_H
            JJP = 1; LOW_FACE=JLO_FACE; HIGH_FACE=JHI_FACE
         CASE(KAXIS)
            RGF => REGFACE_KAXIS_H
            KKP = 1; LOW_FACE=KLO_FACE; HIGH_FACE=KHI_FACE
         END SELECT

         IFACE_LOOP_2 : DO IFACE=1,NREG
            I = RGF(IFACE)%IJK(IAXIS); J = RGF(IFACE)%IJK(JAXIS); K = RGF(IFACE)%IJK(KAXIS); I1 = RGF(IFACE)%IJK(X1AXIS)
            IF(ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT/=IPZ) CYCLE
            ! Unknowns on related cells:
            IND(LOW_IND)     = CCVAR(I+IIM,J+JJM,K+KKM,UNKH)
            IND(HIGH_IND)    = CCVAR(I+IIP,J+JJP,K+KKP,UNKH)
            IND_LOC(LOW_IND) = IND(LOW_IND) - ZSL%UNKH_IND(NM_START) ! All row indexes must refer to ind_loc.
            IND_LOC(HIGH_IND)= IND(HIGH_IND)- ZSL%UNKH_IND(NM_START)

            RGF(IFACE)%JD(1:2,1:2) = IS_UNDEFINED
            DO LOCROW = LOW_IND,HIGH_IND
               DO IIND=LOW_IND,HIGH_IND
                  NII = ZSL%ROW_H(IND_LOC(LOCROW))%NNZ
                  DO ILOC=1,NII
                     IF ( IND(IIND) == ZSL%ROW_H(IND_LOC(LOCROW))%JD(ILOC) ) THEN
                        RGF(IFACE)%JD(LOCROW,IIND) = ILOC
                        EXIT
                     ENDIF
                  ENDDO
               ENDDO
            ENDDO
         ENDDO IFACE_LOOP_2
         NULLIFY(RGF)
      ENDDO AXIS_LOOP_2

      ! Finally cut-face:
      IF (CC_IBM) CALL GET_CC_MATRIXGRAPH_H(NM,NM_START,IPZ,.FALSE.)
   ENDDO MESH_LOOP_2

ENDDO IPZ_LOOP

RETURN
END SUBROUTINE GET_MATRIXGRAPH_H_WHLDOM

! ---------------------------- GET_H_REGFACES -----------------------------------

SUBROUTINE GET_H_REGFACES

USE CC_SCALARS, ONLY : GET_RCFACES_H
INTEGER :: NM
INTEGER :: ILO,IHI,JLO,JHI,KLO,KHI
INTEGER :: I,J,K,II,IREG,X1AXIS
INTEGER, ALLOCATABLE, DIMENSION(:,:) :: IJKBUFFER
INTEGER :: IW, IIG, JJG, KKG, IOR, N_INTERNAL_WALL_CELLS_AUX
LOGICAL, ALLOCATABLE, DIMENSION(:,:,:,:) :: LOG_INTWC
TYPE(WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC

! Mesh loop:
MAIN_MESH_LOOP : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX

   CALL POINT_TO_MESH(NM)

   ! X direction bounds:
   ILO_FACE = 0            ! Low mesh boundary face index.
   IHI_FACE = IBAR         ! High mesh boundary face index.
   ILO_CELL = ILO_FACE + 1 ! First internal cell index. See notes.
   IHI_CELL = IHI_FACE     ! Last internal cell index.

   ! Y direction bounds:
   JLO_FACE = 0            ! Low mesh boundary face index.
   JHI_FACE = JBAR         ! High mesh boundary face index.
   JLO_CELL = JLO_FACE + 1 ! First internal cell index. See notes.
   JHI_CELL = JHI_FACE     ! Last internal cell index.

   ! Z direction bounds:
   KLO_FACE = 0            ! Low mesh boundary face index.
   KHI_FACE = KBAR         ! High mesh boundary face index.
   KLO_CELL = KLO_FACE + 1 ! First internal cell index. See notes.
   KHI_CELL = KHI_FACE     ! Last internal cell index.

   ! Set starting number of regular faces for NM to zero:
   MESHES(NM)%NREGFACE_H(IAXIS:KAXIS) = 0

   ! 1. Regular GASPHASE faces connected to Gasphase cells:
   ALLOCATE(IJKBUFFER(IAXIS:KAXIS,1:(IBAR+1)*(JBAR+1)*(KBAR+1)))
   ! Check internal SOLID_BOUNDARY faces:
   ALLOCATE(LOG_INTWC(ILO_FACE:IHI_FACE,JLO_FACE:JHI_FACE,KLO_FACE:KHI_FACE,IAXIS:KAXIS)); LOG_INTWC(:,:,:,:) = .FALSE.

   N_INTERNAL_WALL_CELLS_AUX = 0
   IF(.NOT. PRES_ON_WHOLE_DOMAIN) N_INTERNAL_WALL_CELLS_AUX = N_INTERNAL_WALL_CELLS
   WALL_LOOP_1 : DO IW=N_EXTERNAL_WALL_CELLS+1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS_AUX
      WC => WALL(IW)
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE
      IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG

      IOR = BC%IOR
      SELECT CASE(IOR)
      CASE( IAXIS)
         LOG_INTWC(IIG-1,JJG  ,KKG  ,IAXIS) = .TRUE.
      CASE(-IAXIS)
         LOG_INTWC(IIG  ,JJG  ,KKG  ,IAXIS) = .TRUE.
      CASE( JAXIS)
         LOG_INTWC(IIG  ,JJG-1,KKG  ,JAXIS) = .TRUE.
      CASE(-JAXIS)
         LOG_INTWC(IIG  ,JJG  ,KKG  ,JAXIS) = .TRUE.
      CASE( KAXIS)
         LOG_INTWC(IIG  ,JJG  ,KKG-1,KAXIS) = .TRUE.
      CASE(-KAXIS)
         LOG_INTWC(IIG  ,JJG  ,KKG  ,KAXIS) = .TRUE.
      END SELECT
   ENDDO WALL_LOOP_1

   ! axis = IAXIS:
   X1AXIS = IAXIS
   ILO = ILO_FACE+1; IHI = IHI_FACE-1 ! ILO_FACE and IHI_FACE faces are defined in WALL
   JLO = JLO_CELL;   JHI = JHI_CELL
   KLO = KLO_CELL;   KHI = KHI_CELL
   ! Loop on Cartesian cells, define cut cells and solid cells CGSC:
   ! First count for allocation:
   IREG = 0
   DO K=KLO,KHI
      DO J=JLO,JHI
         DO I=ILO,IHI
            IF (LOG_INTWC(I,J,K,X1AXIS))  CYCLE
            IF (CCVAR(I  ,J,K,UNKH) <= 0) CYCLE
            IF (CCVAR(I+1,J,K,UNKH) <= 0) CYCLE
            IREG = IREG + 1
            IJKBUFFER(IAXIS:KAXIS,IREG) = (/ I, J, K /)
         ENDDO
      ENDDO
   ENDDO
   MESHES(NM)%NREGFACE_H(X1AXIS) = IREG
   NULLIFY(REGFACE_IAXIS_H) ! Nullify pointer to mesh variable M%REGFACE_IAXIS_H, we are about to allocate it.
   IF(ALLOCATED(MESHES(NM)%REGFACE_IAXIS_H)) DEALLOCATE(MESHES(NM)%REGFACE_IAXIS_H)
   ALLOCATE(MESHES(NM)%REGFACE_IAXIS_H(IREG))
   DO II=1,IREG
      MESHES(NM)%REGFACE_IAXIS_H(II)%IJK(IAXIS:KAXIS) = IJKBUFFER(IAXIS:KAXIS,II)
   ENDDO

   ! axis = JAXIS:
   X1AXIS = JAXIS
   ILO = ILO_CELL;   IHI = IHI_CELL
   JLO = JLO_FACE+1; JHI = JHI_FACE-1 ! JLO_FACE and JHI_FACE faces are defined in WALL
   KLO = KLO_CELL;   KHI = KHI_CELL
   ! Loop on Cartesian cells, define cut cells and solid cells CGSC:
   ! First count for allocation:
   IREG = 0
   DO K=KLO,KHI
      DO J=JLO,JHI
         DO I=ILO,IHI
            IF (LOG_INTWC(I,J,K,X1AXIS))  CYCLE
            IF (CCVAR(I,J  ,K,UNKH) <= 0) CYCLE
            IF (CCVAR(I,J+1,K,UNKH) <= 0) CYCLE
            IREG = IREG + 1
            IJKBUFFER(IAXIS:KAXIS,IREG) = (/ I, J, K /)
         ENDDO
      ENDDO
   ENDDO
   MESHES(NM)%NREGFACE_H(X1AXIS) = IREG
   NULLIFY(REGFACE_JAXIS_H) ! Nullify pointer to mesh variable M%REGFACE_JAXIS_H, we are about to allocate it.
   IF(ALLOCATED(MESHES(NM)%REGFACE_JAXIS_H)) DEALLOCATE(MESHES(NM)%REGFACE_JAXIS_H)
   ALLOCATE(MESHES(NM)%REGFACE_JAXIS_H(IREG))
   DO II=1,IREG
      MESHES(NM)%REGFACE_JAXIS_H(II)%IJK(IAXIS:KAXIS) = IJKBUFFER(IAXIS:KAXIS,II)
   ENDDO

   ! axis = KAXIS:
   X1AXIS = KAXIS
   ILO = ILO_CELL;   IHI = IHI_CELL
   JLO = JLO_CELL;   JHI = JHI_CELL
   KLO = KLO_FACE+1; KHI = KHI_FACE-1 ! KLO_FACE and KHI_FACE faces are defined in WALL
   ! Loop on Cartesian cells, define cut cells and solid cells CGSC:
   ! First count for allocation:
   IREG = 0
   DO K=KLO,KHI
      DO J=JLO,JHI
         DO I=ILO,IHI
            IF (LOG_INTWC(I,J,K,X1AXIS))  CYCLE
            IF (CCVAR(I,J,K  ,UNKH) <= 0) CYCLE
            IF (CCVAR(I,J,K+1,UNKH) <= 0) CYCLE
            IREG = IREG + 1
            IJKBUFFER(IAXIS:KAXIS,IREG) = (/ I, J, K /)
         ENDDO
      ENDDO
   ENDDO
   MESHES(NM)%NREGFACE_H(X1AXIS) = IREG
   NULLIFY(REGFACE_KAXIS_H) ! Nullify pointer to mesh variable M%REGFACE_KAXIS_H, we are about to allocate it.
   IF(ALLOCATED(MESHES(NM)%REGFACE_KAXIS_H)) DEALLOCATE(MESHES(NM)%REGFACE_KAXIS_H)
   ALLOCATE(MESHES(NM)%REGFACE_KAXIS_H(IREG))
   DO II=1,IREG
      MESHES(NM)%REGFACE_KAXIS_H(II)%IJK(IAXIS:KAXIS) = IJKBUFFER(IAXIS:KAXIS,II)
   ENDDO

   ! 2. Lists of Regular Gasphase faces, connected to one regular gasphase and one cut-cell:
   IF (CC_IBM) CALL GET_RCFACES_H(NM)

   DEALLOCATE(IJKBUFFER,LOG_INTWC)

ENDDO MAIN_MESH_LOOP


RETURN
END SUBROUTINE GET_H_REGFACES

! ------------------------- GET_MATRIX_INDEXES_H --------------------------------

SUBROUTINE GET_MATRIX_INDEXES_H

USE CC_SCALARS, ONLY : NUMBER_UNKH_CUTCELLS,ASSIGN_FV_PRESSURE_UNKNOWNS, &
                       SYNC_FV_PRESSURE_UNKNOWNS_GLOBAL,BUILD_FV_L2_PRESSURE_EDGES
USE COMPLEX_GEOMETRY_GRID, ONLY : CC_CV_CELL_IS_CV_MASTER
USE MPI_F08
INTEGER :: NM
INTEGER :: I,J,K,IERR
INTEGER, ALLOCATABLE, DIMENSION(:) :: NUNKH_TOT

IF(ALLOCATED(ZONE_SOLVE)) DEALLOCATE(ZONE_SOLVE)
ALLOCATE(ZONE_SOLVE(0:N_ZONE))

DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   ! Initialize unknown numbers for H:
   MESHES(NM)%CCVAR(:,:,:,UNKH) = IS_UNDEFINED
   ! Select the parent zone as the canonical (minimum) root of the connected component
   DO IPZ=0,N_ZONE_GLOBMAT
      ZSL => ZONE_SOLVE(IPZ)
      IF(.NOT.PRES_ON_WHOLE_DOMAIN) &
      ZSL%CONNECTED_ZONE_PARENT = FIND_CONNECTED_ZONE_ROOT(IPZ)
   ENDDO
ENDDO

PRES_ZONE_LOOP : DO IPZ=0,N_ZONE_GLOBMAT

   ZSL => ZONE_SOLVE(IPZ)

   ! Define local number of H unknowns for this pressure zone:
   IF (ALLOCATED(ZSL%NUNKH_LOC)) DEALLOCATE(ZSL%NUNKH_LOC)
   ALLOCATE(ZSL%NUNKH_LOC(LOWER_MESH_INDEX:UPPER_MESH_INDEX)); ZSL%NUNKH_LOC = 0

   IF (ALLOCATED(ZSL%UNKH_IND)) DEALLOCATE(ZSL%UNKH_IND)
   ALLOCATE(ZSL%UNKH_IND(LOWER_MESH_INDEX:UPPER_MESH_INDEX)); ZSL%UNKH_IND = 0

   ! Unknown numbers for Poisson equation:
   MAIN_MESH_LOOP : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      IF_PRES_ON_WHOLE_DOMAIN : IF(PRES_ON_WHOLE_DOMAIN) THEN ! Classic IBM.
         ! GLMAT : Loop on Cartesian cells, define cut cells and solid cells CGSC:
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  ZSL%NUNKH_LOC(NM) = ZSL%NUNKH_LOC(NM) + 1
                  CCVAR(I,J,K,UNKH) = ZSL%NUNKH_LOC(NM)
               ENDDO
            ENDDO
         ENDDO
      ELSE
         ! UGLMAT : Loop on Cartesian cells, define cut cells and solid cells CGSC:
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF ( CCVAR(I,J,K,CGSC) /= IS_GASPHASE ) CYCLE
                  IF ( ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT /= IPZ ) CYCLE
                  IF (.NOT.CC_CV_H_PER_MEMBER .AND. CC_IBM) THEN
                     IF (.NOT.CC_CV_CELL_IS_CV_MASTER(NM,I,J,K,0,0)) CYCLE
                  ENDIF
                  ZSL%NUNKH_LOC(NM) = ZSL%NUNKH_LOC(NM) + 1
                  CCVAR(I,J,K,UNKH) = ZSL%NUNKH_LOC(NM)
               ENDDO
            ENDDO
         ENDDO
         ! Number MESH local unknowns on cut-cells:
         IF(CC_IBM) CALL NUMBER_UNKH_CUTCELLS(.TRUE.,NM,IPZ,ZSL%NUNKH_LOC)
         CALL ASSIGN_FV_PRESSURE_UNKNOWNS(NM)
      ENDIF IF_PRES_ON_WHOLE_DOMAIN
   ENDDO MAIN_MESH_LOOP

   ! Define total number of unknowns and global unknow index start per MESH:
   ALLOCATE(NUNKH_TOT(1:NMESHES)); NUNKH_TOT = 0
   NUNKH_TOT(LOWER_MESH_INDEX:UPPER_MESH_INDEX) = ZSL%NUNKH_LOC(LOWER_MESH_INDEX:UPPER_MESH_INDEX)
   IF(N_MPI_PROCESSES>1) CALL MPI_ALLREDUCE(MPI_IN_PLACE, NUNKH_TOT(1), NMESHES, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, IERR)
   ! Define global start indexes for each mesh:
   I = 0
   DO NM=2,NMESHES
      I = I + NUNKH_TOT(NM-1); IF(NM<LOWER_MESH_INDEX .OR. NM>UPPER_MESH_INDEX) CYCLE
      ZSL%UNKH_IND(NM) = I
   ENDDO
   ZSL%NUNKH_TOTAL=SUM(NUNKH_TOT(1:NMESHES)); DEALLOCATE(NUNKH_TOT)

   ! Add initial index UNKX_ind to mesh blocks (regular + cut-cells):
   MAIN_MESH_LOOP2 : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL POINT_TO_MESH(NM)
      IF_PRES_ON_WHOLE_DOMAIN2 : IF(PRES_ON_WHOLE_DOMAIN) THEN ! Classic IBM.
         ! Loop on all Cartesian cells:
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  CCVAR(I,J,K,UNKH) = CCVAR(I,J,K,UNKH) + ZSL%UNKH_IND(NM)
               ENDDO
            ENDDO
         ENDDO
      ELSE
         ! Loop on Cartesian cells, GASPHASE:
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  IF ( CCVAR(I,J,K,CGSC) /= IS_GASPHASE ) CYCLE
                  IF ( ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT /= IPZ ) CYCLE
                  CCVAR(I,J,K,UNKH) = CCVAR(I,J,K,UNKH) + ZSL%UNKH_IND(NM)
               ENDDO
            ENDDO
         ENDDO
         ! Number MESH global unknowns on cut-cells (fully unstructured) or their under underlaying Cartesian cells
         ! (Cartesian unstructured):
         IF(CC_IBM) CALL NUMBER_UNKH_CUTCELLS(.FALSE.,NM,IPZ,ZSL%NUNKH_LOC)
         CALL ASSIGN_FV_PRESSURE_UNKNOWNS(NM)
      ENDIF IF_PRES_ON_WHOLE_DOMAIN2
   ENDDO MAIN_MESH_LOOP2

   IF (CC_IBM) THEN
      CALL SYNC_FV_PRESSURE_UNKNOWNS_GLOBAL
   ENDIF

ENDDO PRES_ZONE_LOOP
IF (CC_IBM .AND. &
    .NOT.CC_CV_H_PER_MEMBER) CALL BUILD_FV_L2_PRESSURE_EDGES
CALL BUILD_H_ZONE_LISTS

RETURN
END SUBROUTINE GET_MATRIX_INDEXES_H

SUBROUTINE BUILD_H_ZONE_LISTS
! Regular pressure unknowns and cut cells, grouped by zone. The step loops walk one group and do not retest it.
! A cut cell inside an OBST has no unknown and is in no group.
INTEGER :: NM,I,J,K,ICC,IPZ,NREG,NCUT,L
INTEGER, ALLOCATABLE :: RCNT(:),CCNT(:),RCUR(:),CCUR(:)
TYPE(MESH_TYPE), POINTER :: M
ALLOCATE(RCNT(0:N_ZONE_GLOBMAT),CCNT(0:N_ZONE_GLOBMAT))
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)
   M=>MESHES(NM)
   RCNT=0; CCNT=0
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CCVAR(I,J,K,UNKH)<=0) CYCLE
            IPZ=ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT
            IF (IPZ>=0 .AND. IPZ<=N_ZONE_GLOBMAT) RCNT(IPZ)=RCNT(IPZ)+1
         ENDDO
      ENDDO
   ENDDO
   DO ICC=1,M%N_CUTCELL_MESH
      I=CUT_CELL(ICC)%IJK(IAXIS); J=CUT_CELL(ICC)%IJK(JAXIS); K=CUT_CELL(ICC)%IJK(KAXIS)
      IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
      IPZ=ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT
      IF (IPZ>=0 .AND. IPZ<=N_ZONE_GLOBMAT) CCNT(IPZ)=CCNT(IPZ)+1
   ENDDO
   IF (ALLOCATED(M%H_RPTR)) DEALLOCATE(M%H_RPTR,M%H_REG,M%H_CPTR,M%H_CUT)
   ALLOCATE(M%H_RPTR(0:N_ZONE_GLOBMAT+1),M%H_CPTR(0:N_ZONE_GLOBMAT+1))
   M%H_RPTR(0)=1; M%H_CPTR(0)=1
   DO IPZ=0,N_ZONE_GLOBMAT
      M%H_RPTR(IPZ+1)=M%H_RPTR(IPZ)+RCNT(IPZ)
      M%H_CPTR(IPZ+1)=M%H_CPTR(IPZ)+CCNT(IPZ)
   ENDDO
   NREG=M%H_RPTR(N_ZONE_GLOBMAT+1)-1; NCUT=M%H_CPTR(N_ZONE_GLOBMAT+1)-1
   ALLOCATE(M%H_REG(KAXIS,MAX(1,NREG)),M%H_CUT(MAX(1,NCUT)))
   ALLOCATE(RCUR(0:N_ZONE_GLOBMAT),CCUR(0:N_ZONE_GLOBMAT))
   DO IPZ=0,N_ZONE_GLOBMAT
      RCUR(IPZ)=M%H_RPTR(IPZ); CCUR(IPZ)=M%H_CPTR(IPZ)
   ENDDO
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CCVAR(I,J,K,UNKH)<=0) CYCLE
            IPZ=ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT
            IF (IPZ<0 .OR. IPZ>N_ZONE_GLOBMAT) CYCLE
            L=RCUR(IPZ); RCUR(IPZ)=L+1; M%H_REG(IAXIS:KAXIS,L)=(/I,J,K/)
         ENDDO
      ENDDO
   ENDDO
   DO ICC=1,M%N_CUTCELL_MESH
      I=CUT_CELL(ICC)%IJK(IAXIS); J=CUT_CELL(ICC)%IJK(JAXIS); K=CUT_CELL(ICC)%IJK(KAXIS)
      IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
      IPZ=ZONE_SOLVE(PRESSURE_ZONE(I,J,K))%CONNECTED_ZONE_PARENT
      IF (IPZ<0 .OR. IPZ>N_ZONE_GLOBMAT) CYCLE
      L=CCUR(IPZ); CCUR(IPZ)=L+1; M%H_CUT(L)=ICC
   ENDDO
   DEALLOCATE(RCUR,CCUR)
ENDDO
END SUBROUTINE BUILD_H_ZONE_LISTS


! ------------------------- SET_CCVAR_CGSC_H ---------------------------------

SUBROUTINE SET_CCVAR_CGSC_H


! Local Variables
INTEGER :: NM
INTEGER :: ISTR, IEND, JSTR, JEND, KSTR, KEND
INTEGER :: I,J,K

! First Loop, in case CC_IBM hasn't been defined +> the CCVAR ARRAY hasn't been allocated:
IF (.NOT.CC_IBM) THEN
   FIRST_MESH_LOOP : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX

      ! X direction bounds:
      ILO_FACE = 0                 ! Low mesh boundary face index.
      IHI_FACE = MESHES(NM)%IBAR   ! High mesh boundary face index.
      ILO_CELL = ILO_FACE + 1      ! First internal cell index. See notes.
      IHI_CELL = IHI_FACE          ! Last internal cell index.
      ISTR     = ILO_FACE - NGUARD ! Allocation start x arrays.
      IEND     = IHI_FACE + NGUARD ! Allocation end x arrays.

      ! Y direction bounds:
      JLO_FACE = 0                 ! Low mesh boundary face index.
      JHI_FACE = MESHES(NM)%JBAR   ! High mesh boundary face index.
      JLO_CELL = JLO_FACE + 1      ! First internal cell index. See notes.
      JHI_CELL = JHI_FACE          ! Last internal cell index.
      JSTR     = JLO_FACE - NGUARD ! Allocation start y arrays.
      JEND     = JHI_FACE + NGUARD ! Allocation end y arrays.

      ! Z direction bounds:
      KLO_FACE = 0                 ! Low mesh boundary face index.
      KHI_FACE = MESHES(NM)%KBAR   ! High mesh boundary face index.
      KLO_CELL = KLO_FACE + 1      ! First internal cell index. See notes.
      KHI_CELL = KHI_FACE          ! Last internal cell index.
      KSTR     = KLO_FACE - NGUARD ! Allocation start z arrays.
      KEND     = KHI_FACE + NGUARD ! Allocation end z arrays.

      ! Cartesian cells:
      IF (.NOT. ALLOCATED(MESHES(NM)%CCVAR)) ALLOCATE(MESHES(NM)%CCVAR(ISTR:IEND,JSTR:JEND,KSTR:KEND,NCVARS))
      MESHES(NM)%CCVAR = 0; MESHES(NM)%CCVAR(:,:,:,CGSC) = IS_UNDEFINED
      MESHES(NM)%CCVAR(ILO_CELL:IHI_CELL,JLO_CELL:JHI_CELL,KLO_CELL:KHI_CELL,CGSC) = IS_GASPHASE ! Set all internal
                                                                                     ! Block cells to GASPHASE.
   ENDDO FIRST_MESH_LOOP
ENDIF

! At this point, if CC_IBM is being used we have SOLID and CUTCELLS from GEOM objects.
! Now add OBST SOLID cells to CCVAR CGSC array. A regular cell that is SOLID in CCVAR, lies in no OBST and has a face that
! is not SOLID was covered by an OBST that has been removed: it is a gas cell again.
SECND_MESH_LOOP : DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CELL(CELL_INDEX(I,J,K))%SOLID) THEN
               CCVAR(I,J,K,CGSC) = IS_SOLID
            ELSEIF (CC_IBM) THEN
               IF (CCVAR(I,J,K,CGSC)==IS_SOLID .AND. CCVAR(I,J,K,CC_IDCC)==0) THEN
                  IF (ANY(FCVAR(I-1:I,J,K,CC_FGSC,IAXIS)/=IS_SOLID) .OR. ANY(FCVAR(I,J-1:J,K,CC_FGSC,JAXIS)/=IS_SOLID) .OR. &
                      ANY(FCVAR(I,J,K-1:K,CC_FGSC,KAXIS)/=IS_SOLID)) CCVAR(I,J,K,CGSC) = IS_GASPHASE
               ENDIF
            ENDIF
         ENDDO
      ENDDO
   ENDDO
ENDDO SECND_MESH_LOOP

RETURN
END SUBROUTINE SET_CCVAR_CGSC_H


! --------------------- PRESSURE_SOLVER_CHECK_RESIDUALS_U ----------------------

SUBROUTINE PRESSURE_SOLVER_CHECK_RESIDUALS_U(NM)

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE FDS_ACCEL, ONLY : FDS_ACCEL_MESH_USES_ULMAT_FFT
USE PRES, ONLY : PRESSURE_SOLVER_CHECK_RESIDUALS
USE CC_SCALARS, ONLY : UNSTRUCTURED_POISSON_RESIDUAL, UNSTRUCTURED_POISSON_RESIDUAL_RC, &
                       COMPUTE_LINKED_CUTFACE_BAROCLINIC


INTEGER, INTENT(IN) :: NM
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP,RHOP,P,RESIDUAL
INTEGER :: I,J,K,IC
REAL(EB) :: LHSS,RHSS,IMFCT,JMFCT,KMFCT,IPFCT,JPFCT,KPFCT

IF (SOLID_PHASE_ONLY) RETURN
IF (FREEZE_VELOCITY)  RETURN

TNOW=CURRENT_TIME()
IF (FDS_ACCEL_MESH_USES_ULMAT_FFT(NM)) THEN
   CALL PRESSURE_SOLVER_CHECK_RESIDUALS(NM)
   T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW
   RETURN
ENDIF

CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   HP => H
   RHOP => RHO
ELSE
   HP => HS
   RHOP => RHOS
ENDIF

! Optional check of the accuracy of the separable pressure solution, del^2 H = -del dot F - dD/dt

IF (CHECK_POISSON) THEN
   RESIDUAL => WORK8(1:IBAR,1:JBAR,1:KBAR); RESIDUAL = 0._EB
   !$OMP PARALLEL DO PRIVATE(I,J,K,IC,RHSS,LHSS,IMFCT,JMFCT,KMFCT,IPFCT,JPFCT,KPFCT) SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF(CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            IMFCT = 1._EB; JMFCT = 1._EB; KMFCT = 1._EB; IPFCT = 1._EB; JPFCT = 1._EB; KPFCT = 1._EB
            IF (CC_IBM) THEN
               IF(CCVAR(I,J,K,CC_CGSC)==IS_SOLID) CYCLE

               IF(CCVAR(I,J,K,CC_CGSC)==IS_CUTCFE) THEN
                  CALL UNSTRUCTURED_POISSON_RESIDUAL(NM,I,J,K,HP,RHOP,P,RESIDUAL(I,J,K),DO_SEPARABLE=.TRUE.);    CYCLE
               ELSEIF(ANY(CCVAR((/I-1,I+1/),J,K,CC_CGSC)==IS_CUTCFE) .OR. &
                      ANY(CCVAR(I,(/J-1,J+1/),K,CC_CGSC)==IS_CUTCFE) .OR. &
                      ANY(CCVAR(I,J,(/K-1,K+1/),CC_CGSC)==IS_CUTCFE)) THEN
                  CALL UNSTRUCTURED_POISSON_RESIDUAL_RC(NM,I,J,K,HP,RHOP,P,RESIDUAL(I,J,K),DO_SEPARABLE=.TRUE.); CYCLE
               ENDIF

               IF(FCVAR(I-1,J  ,K  ,CC_FGSC,IAXIS)==IS_SOLID) IMFCT = 0._EB
               IF(FCVAR(I  ,J  ,K  ,CC_FGSC,IAXIS)==IS_SOLID) IPFCT = 0._EB
               IF(FCVAR(I  ,J-1,K  ,CC_FGSC,JAXIS)==IS_SOLID) JMFCT = 0._EB
               IF(FCVAR(I  ,J  ,K  ,CC_FGSC,JAXIS)==IS_SOLID) JPFCT = 0._EB
               IF(FCVAR(I  ,J  ,K-1,CC_FGSC,KAXIS)==IS_SOLID) KMFCT = 0._EB
               IF(FCVAR(I  ,J  ,K  ,CC_FGSC,KAXIS)==IS_SOLID) KPFCT = 0._EB
            ENDIF
            ! If surrounding wall_cell is type SOLID_BOUNDARY set FCT gradient factor to zero:
            IC = CELL_INDEX(I,J,K)
            IF (WALL(CELL(IC)%WALL_INDEX(-1))%BOUNDARY_TYPE==SOLID_BOUNDARY) IMFCT = 0._EB
            IF (WALL(CELL(IC)%WALL_INDEX( 1))%BOUNDARY_TYPE==SOLID_BOUNDARY) IPFCT = 0._EB
            IF (WALL(CELL(IC)%WALL_INDEX(-2))%BOUNDARY_TYPE==SOLID_BOUNDARY) JMFCT = 0._EB
            IF (WALL(CELL(IC)%WALL_INDEX( 2))%BOUNDARY_TYPE==SOLID_BOUNDARY) JPFCT = 0._EB
            IF (WALL(CELL(IC)%WALL_INDEX(-3))%BOUNDARY_TYPE==SOLID_BOUNDARY) KMFCT = 0._EB
            IF (WALL(CELL(IC)%WALL_INDEX( 3))%BOUNDARY_TYPE==SOLID_BOUNDARY) KPFCT = 0._EB
            RHSS = ( R(I-1)*FVX(I-1,J,K) - R(I)*FVX(I,J,K) )*RDX(I)*RRN(I) &
                 + (        FVY(I,J-1,K) -      FVY(I,J,K) )*RDY(J)        &
                 + (        FVZ(I,J,K-1) -      FVZ(I,J,K) )*RDZ(K)        &
                 - DDDT(I,J,K)
            LHSS = ((HP(I+1,J,K)-HP(I,J,K))*RDXN(I)  *R(I)  *IPFCT -                                                &
                    (HP(I,J,K)-HP(I-1,J,K))*RDXN(I-1)*R(I-1)*IMFCT                                  )*RDX(I)*RRN(I) &
                 + ((HP(I,J+1,K)-HP(I,J,K))*RDYN(J)*JPFCT-(HP(I,J,K)-HP(I,J-1,K))*RDYN(J-1)*JMFCT   )*RDY(J)        &
                 + ((HP(I,J,K+1)-HP(I,J,K))*RDZN(K)*KPFCT-(HP(I,J,K)-HP(I,J,K-1))*RDZN(K-1)*KMFCT   )*RDZ(K)
            RESIDUAL(I,J,K) = ABS(RHSS-LHSS)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
   POIS_ERR = MAXVAL(RESIDUAL)
ENDIF

! Mandatory check of how well the computed pressure satisfies the inseparable Poisson equation:
! LHSS = del dot (1/rho) del p + del K = -del dot F - dD/dt = RHSS

IF (ITERATE_BAROCLINIC_TERM) THEN
   P => WORK7
   P(0:IBP1,0:JBP1,0:KBP1) = RHOP(0:IBP1,0:JBP1,0:KBP1)*(HP(0:IBP1,0:JBP1,0:KBP1)-KRES(0:IBP1,0:JBP1,0:KBP1))
   RESIDUAL => WORK8(1:IBAR,1:JBAR,1:KBAR); RESIDUAL = 0._EB
   IF(CC_IBM) CALL COMPUTE_LINKED_CUTFACE_BAROCLINIC(NM)
   !$OMP PARALLEL PRIVATE(I,J,K,IC,RHSS,LHSS,IMFCT,JMFCT,KMFCT,IPFCT,JPFCT,KPFCT)
   !$OMP DO COLLAPSE(3) SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IC = CELL_INDEX(I,J,K)
            IF(CELL(IC)%SOLID) CYCLE
            IF (CC_IBM) THEN
               IF(CCVAR(I,J,K,CC_CGSC)==IS_SOLID) CYCLE

               IF(CCVAR(I,J,K,CC_CGSC)==IS_CUTCFE) THEN
                  CALL UNSTRUCTURED_POISSON_RESIDUAL(NM,I,J,K,HP,RHOP,P,RESIDUAL(I,J,K),DO_SEPARABLE=.FALSE.);    CYCLE
               ELSEIF (CCVAR(I-1,J,K,CC_CGSC)==IS_CUTCFE .OR. CCVAR(I+1,J,K,CC_CGSC)==IS_CUTCFE .OR. &
                       CCVAR(I,J-1,K,CC_CGSC)==IS_CUTCFE .OR. CCVAR(I,J+1,K,CC_CGSC)==IS_CUTCFE .OR. &
                       CCVAR(I,J,K-1,CC_CGSC)==IS_CUTCFE .OR. CCVAR(I,J,K+1,CC_CGSC)==IS_CUTCFE) THEN
                  CALL UNSTRUCTURED_POISSON_RESIDUAL_RC(NM,I,J,K,HP,RHOP,P,RESIDUAL(I,J,K),DO_SEPARABLE=.FALSE.); CYCLE
               ENDIF
            ENDIF
            ! If surrounding wall_cell is type SOLID_BOUNDARY set FCT gradient factor to zero:
            IF (IC == 0) THEN
               IMFCT = 1._EB; IPFCT = 1._EB; JMFCT = 1._EB; JPFCT = 1._EB; KMFCT = 1._EB; KPFCT = 1._EB
            ELSE
               IMFCT = GRADIENT_WEIGHT(NM, I, J, K, -1)
               IPFCT = GRADIENT_WEIGHT(NM, I, J, K,  1)
               JMFCT = GRADIENT_WEIGHT(NM, I, J, K, -2)
               JPFCT = GRADIENT_WEIGHT(NM, I, J, K,  2)
               KMFCT = GRADIENT_WEIGHT(NM, I, J, K, -3)
               KPFCT = GRADIENT_WEIGHT(NM, I, J, K,  3)
            ENDIF
            RHSS =(R(I-1)*(FVX(I-1,J,K)-FVX_B(I-1,J,K)*IMFCT) - R(I)*(FVX(I,J,K)-FVX_B(I,J,K)*IPFCT) )*RDX(I)*RRN(I)&
                 +(       (FVY(I,J-1,K)-FVY_B(I,J-1,K)*JMFCT) -      (FVY(I,J,K)-FVY_B(I,J,K)*JPFCT) )*RDY(J)       &
                 +(       (FVZ(I,J,K-1)-FVZ_B(I,J,K-1)*KMFCT) -      (FVZ(I,J,K)-FVZ_B(I,J,K)*KPFCT) )*RDZ(K)       &
                 -DDDT(I,J,K)
            LHSS = ((P(I+1,J,K)-P(I,J,K))*RDXN(I)*R(I)    *2._EB/(RHOP(I+1,J,K)+RHOP(I,J,K))*IPFCT -                &
                    (P(I,J,K)-P(I-1,J,K))*RDXN(I-1)*R(I-1)*2._EB/(RHOP(I-1,J,K)+RHOP(I,J,K))*IMFCT)*RDX(I)*RRN(I)   &
                 + ((P(I,J+1,K)-P(I,J,K))*RDYN(J)         *2._EB/(RHOP(I,J+1,K)+RHOP(I,J,K))*JPFCT -                &
                    (P(I,J,K)-P(I,J-1,K))*RDYN(J-1)       *2._EB/(RHOP(I,J-1,K)+RHOP(I,J,K))*JMFCT)*RDY(J)          &
                 + ((P(I,J,K+1)-P(I,J,K))*RDZN(K)         *2._EB/(RHOP(I,J,K+1)+RHOP(I,J,K))*KPFCT -                &
                    (P(I,J,K)-P(I,J,K-1))*RDZN(K-1)       *2._EB/(RHOP(I,J,K-1)+RHOP(I,J,K))*KMFCT)*RDZ(K)          &
            + ((KRES(I+1,J,K)-KRES(I,J,K))*RDXN(I)  *R(I)  *IPFCT -                                                 &
               (KRES(I,J,K)-KRES(I-1,J,K))*RDXN(I-1)*R(I-1)*IMFCT )*RDX(I)*RRN(I)                                   &
            + ((KRES(I,J+1,K)-KRES(I,J,K))*RDYN(J)*JPFCT      -(KRES(I,J,K)-KRES(I,J-1,K))*RDYN(J-1)*JMFCT)*RDY(J)  &
            + ((KRES(I,J,K+1)-KRES(I,J,K))*RDZN(K)*KPFCT      -(KRES(I,J,K)-KRES(I,J,K-1))*RDZN(K-1)*KMFCT)*RDZ(K)
            RESIDUAL(I,J,K) = ABS(RHSS-LHSS)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
   !$OMP END PARALLEL
   PRESSURE_ERROR_MAX(NM) = MAXVAL(RESIDUAL)
   PRESSURE_ERROR_MAX_LOC(:,NM) = MAXLOC(RESIDUAL)
   IF (STORE_PRESSURE_POISSON_RESIDUAL) PP_RESIDUAL(1:IBAR,1:JBAR,1:KBAR)=RESIDUAL(1:IBAR,1:JBAR,1:KBAR)
ENDIF

T_USED(5)=T_USED(5)+CURRENT_TIME()-TNOW
END SUBROUTINE PRESSURE_SOLVER_CHECK_RESIDUALS_U

! Determine if the gradient towards a solid cell must be considered or not
! This is only the case if the solid cell is an internal cell or adjacent to a mesh interface

REAL(EB) FUNCTION GRADIENT_WEIGHT(NM, I,J,K, IOR0)
INTEGER, INTENT(IN) :: NM, I, J, K, IOR0
INTEGER::  IW, NOM
LOGICAL:: INTERNAL_WALL_CELL

GRADIENT_WEIGHT = 1.0_EB
IW = CELL(CELL_INDEX(I,J,K))%WALL_INDEX(IOR0) ;  IF (IW == 0) RETURN

INTERNAL_WALL_CELL = (IW > N_EXTERNAL_WALL_CELLS)
NOM = 0 ;  IF (.NOT.INTERNAL_WALL_CELL) NOM = MESHES(NM)%EXTERNAL_WALL(IW)%NOM
IF (WALL(IW)%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. (INTERNAL_WALL_CELL .OR. NOM/=0)) GRADIENT_WEIGHT = 0.0_EB

END FUNCTION GRADIENT_WEIGHT

! --------------------------- FINISH_GLMAT_SOLVER --------------------------------

SUBROUTINE FINISH_GLMAT_SOLVER(FINALIZE_HYPRE)

USE MPI_F08
USE CC_SCALARS, ONLY: RELEASE_FV_L2_PRESSURE_ROWS
#ifdef WITH_HYPRE
USE HYPRE_INTERFACE
#endif

LOGICAL, INTENT(IN), OPTIONAL :: FINALIZE_HYPRE

! Local variables:
INTEGER :: MAXFCT, MNUM, PHASE, NRHS, ERROR, MSGLVL, NOM, NM
#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON) || defined(WITH_MKL)
INTEGER :: IERR
#endif
LOGICAL :: DO_FINALIZE_HYPRE
#ifdef WITH_MKL
INTEGER :: PERM(1)
#endif

IF (SOLID_PHASE_ONLY .OR. FREEZE_VELOCITY) RETURN

DO_FINALIZE_HYPRE = .FALSE.
IF (PRESENT(FINALIZE_HYPRE)) DO_FINALIZE_HYPRE = FINALIZE_HYPRE

! Solve:
NRHS   =  1
MAXFCT =  1
MNUM   =  1
ERROR  =  0 ! initialize error flag
MSGLVL =  0 ! print statistical information

! Finalize Pardiso / HYPRE objects:
PHASE = -1

DO IPZ=0,N_ZONE_GLOBMAT
   CALL APPLE_GEOM_UGLMAT_FREE(IPZ)
   CALL FDS_ACCEL_CPU_GEOM_UGLMAT_FREE(IPZ)
   ZSL => ZONE_SOLVE(IPZ); IF(ZSL%NUNKH_TOTAL==0) CYCLE
   ! Finalize Cluster Sparse Solver:
   IF (UGLMAT_SOLVER_LIBRARY==MKL_CPARDISO_FLAG) THEN
#ifdef WITH_MKL
      IF (ALLOCATED(ZSL%PT_H)) THEN
         CALL CLUSTER_SPARSE_SOLVER(ZSL%PT_H, MAXFCT, MNUM, ZSL%MTYPE, PHASE, ZSL%NUNKH_TOTAL, &
         ZSL%A_H, ZSL%IA_H, ZSL%JA_H, PERM, NRHS, IPARM, MSGLVL, ZSL%F_H, ZSL%X_H, MPI_COMM_WORLD, ERROR)
      ENDIF
#endif /* WITH_MKL */
   ELSEIF (UGLMAT_SOLVER_LIBRARY==HYPRE_FLAG) THEN
#ifdef WITH_HYPRE
      IF (ZSL%NUNKH_LOCAL>0) THEN
         IF (ZSL%HYPRE_ZSL%SOLVER /= 0) THEN
            CALL HYPRE_PARCSRPCGDESTROY(ZSL%HYPRE_ZSL%SOLVER,HYPRE_IERR); ZSL%HYPRE_ZSL%SOLVER = 0
         ENDIF
         IF (ZSL%HYPRE_ZSL%PRECOND /= 0) THEN
            CALL HYPRE_BOOMERAMGDESTROY(ZSL%HYPRE_ZSL%PRECOND,HYPRE_IERR); ZSL%HYPRE_ZSL%PRECOND = 0
         ENDIF
         IF (ZSL%HYPRE_ZSL%A_H /= 0) THEN
            CALL HYPRE_IJMATRIXDESTROY(ZSL%HYPRE_ZSL%A_H,HYPRE_IERR); ZSL%HYPRE_ZSL%A_H = 0
         ENDIF
         IF (ZSL%HYPRE_ZSL%F_H /= 0) THEN
            CALL HYPRE_IJVECTORDESTROY(ZSL%HYPRE_ZSL%F_H,HYPRE_IERR); ZSL%HYPRE_ZSL%F_H = 0
         ENDIF
         IF (ZSL%HYPRE_ZSL%X_H /= 0) THEN
            CALL HYPRE_IJVECTORDESTROY(ZSL%HYPRE_ZSL%X_H,HYPRE_IERR); ZSL%HYPRE_ZSL%X_H = 0
         ENDIF
         ZSL%HYPRE_ZSL%PARCSR_A_H = 0; ZSL%HYPRE_ZSL%PAR_F_H = 0; ZSL%HYPRE_ZSL%PAR_X_H = 0
         IF (ALLOCATED(ZSL%HYPRE_ZSL%INDICES)) DEALLOCATE(ZSL%HYPRE_ZSL%INDICES)
      ENDIF
#endif
   ELSEIF (UGLMAT_SOLVER_LIBRARY==POLY_PCG_FLAG) THEN
      CALL POLY_DIST_CSR_FREE(ZSL%POLY_CSR)
   ENDIF
ENDDO

#if defined(WITH_HYPRE) || defined(WITH_APPLE_SILICON) || defined(WITH_MKL)
IF (ALLOCATED(ZSL_COMM)) THEN
   DO IPZ=0,N_ZONE_GLOBMAT
      IF (ZSL_COMM(IPZ)%COMM /= MPI_COMM_NULL) THEN
         CALL MPI_COMM_FREE(ZSL_COMM(IPZ)%COMM, IERR)
         ZSL_COMM(IPZ)%COMM = MPI_COMM_NULL
      ENDIF
   ENDDO
   DEALLOCATE(ZSL_COMM)
ENDIF
#endif

IF (UGLMAT_SOLVER_LIBRARY==HYPRE_FLAG) THEN
#ifdef WITH_HYPRE
   IF (DO_FINALIZE_HYPRE .AND. HYPRE_IS_INITIALIZED) THEN
      CALL HYPRE_FINALIZE(HYPRE_IERR)
      HYPRE_IS_INITIALIZED = .FALSE.
   ENDIF
#endif
ENDIF

! Deallocate OMESH arrays used for grid refinement across all local meshes:
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL POINT_TO_MESH(NM)
   DO NOM=1,NMESHES
      IF (ALLOCATED(OMESH(NOM)%GSCH)) DEALLOCATE(OMESH(NOM)%GSCH)
      IF (ALLOCATED(OMESH(NOM)%MUNKH)) DEALLOCATE(OMESH(NOM)%MUNKH)
      IF (ALLOCATED(OMESH(NOM)%EWC_TYPE)) DEALLOCATE(OMESH(NOM)%EWC_TYPE)
   ENDDO
ENDDO

CALL RELEASE_FV_L2_PRESSURE_ROWS
DEALLOCATE(ZONE_SOLVE)

RETURN
END SUBROUTINE FINISH_GLMAT_SOLVER

PURE INTEGER FUNCTION POLY_PRESET_FROM_DEG_GLOB(DEG) RESULT(PID)
INTEGER, INTENT(IN) :: DEG
SELECT CASE(DEG)
CASE(2);  PID = POLY_PRESET_M2
CASE(3);  PID = POLY_PRESET_M3
CASE(4);  PID = POLY_PRESET_M4
CASE(5);  PID = POLY_PRESET_M5
CASE(6);  PID = POLY_PRESET_M6
CASE(7);  PID = POLY_PRESET_M7
CASE(8);  PID = POLY_PRESET_M8
CASE(9);  PID = POLY_PRESET_M9
CASE(10); PID = POLY_PRESET_M10
CASE DEFAULT; PID = 0
END SELECT
END FUNCTION POLY_PRESET_FROM_DEG_GLOB

END MODULE GLOBMAT_SOLVER
