MODULE DIVG

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
!$ USE OMP_LIB

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

TYPE DIVG_ZSLAB_BUF_TYPE
   REAL(EB), ALLOCATABLE :: BUF(:)
END TYPE DIVG_ZSLAB_BUF_TYPE

TYPE DIVG_WALL_BUF_TYPE
   REAL(EB), ALLOCATABLE :: D_WALL(:)
   REAL(EB), ALLOCATABLE :: D_OFF_M(:)
   REAL(EB), ALLOCATABLE :: D_OFF_P(:)
   INTEGER, ALLOCATABLE  :: W_ACT(:),W_K(:),O_I(:),O_J(:),O_K(:),O_AX(:)
END TYPE DIVG_WALL_BUF_TYPE

LOGICAL, SAVE :: DIVG_ZSLAB_ENV_CHECKED = .FALSE.
LOGICAL, SAVE :: DIVG_ZSLAB_ENABLED     = .TRUE.
TYPE(DIVG_ZSLAB_BUF_TYPE), ALLOCATABLE, SAVE :: DIVG_ZSLAB_POOL(:)
TYPE(DIVG_WALL_BUF_TYPE),  ALLOCATABLE, SAVE :: DIVG_WALL_POOL(:)

PUBLIC DIVERGENCE_PART_1,DIVERGENCE_PART_2,CHECK_DIVERGENCE,MERGE_PRESSURE_ZONES

REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: UU,VV,WW,RHOP
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: ZZP

CONTAINS

!> \brief Compute contributions to the divergence term
!> \param T Time (s)
!> \param DT Time step (s)
!> \param NM Mesh number

SUBROUTINE DIVERGENCE_PART_1(T,DT,NM)

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE MATH_FUNCTIONS, ONLY: INTERPOLATE1D_UNIFORM
USE PHYSICAL_FUNCTIONS, ONLY: GET_CONDUCTIVITY,GET_SPECIFIC_HEAT,GET_SENSIBLE_ENTHALPY_Z,GET_SENSIBLE_ENTHALPY,&
                              GET_VISCOSITY,GET_MOLECULAR_WEIGHT
USE TURBULENCE, ONLY: TENSOR_DIFFUSIVITY_MODEL
USE MANUFACTURED_SOLUTIONS, ONLY: DIFF_MMS,UF_MMS,WF_MMS,VD2D_MMS_Z_SRC
USE COMPLEX_GEOMETRY, ONLY : CC_CGSC, CC_UNKZ, CC_SOLID, CC_CUTCFE
USE CC_SCALARS, ONLY : ADD_CUTCELL_PSUM,ADD_LINKEDCELL_PSUM,SET_EXIMDIFFLX_3D,&
                       CC_DIVERGENCE_PART_1,CC_VELOCITY_FLUX,CFACE_PREDICT_NORMAL_VELOCITY
USE APPLE_GPU, ONLY : APPLE_DIVG_DIFF_THERMAL_3D,APPLE_DIVG_FETCH_SPECIES_ADV_DP, &
                      APPLE_DIVG_GET_F32_PTRS
USE OMP_TARGET_GPU, ONLY : OMP_GPU_IS_ACTIVE,OMP_GPU_DIVERGENCE_DIFF,OMP_GPU_DIVERGENCE_HEAT_ACCUM
USE ISO_C_BINDING, ONLY: C_FLOAT

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T,DT
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: KDTDX,KDTDY,KDTDZ,DP,KP,CP, &
          RHO_D,H_RHO_D_DZDX,H_RHO_D_DZDY,H_RHO_D_DZDZ,RTRM, &
          U_DOT_DEL_RHO_Z,RHO_D_TURB,R_H_G
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: RHO_D_DZDX,RHO_D_DZDY,RHO_D_DZDZ
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:) :: PBAR_P
REAL(C_FLOAT), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: DP_HEAT_F32,DP_SPEC_F32,RHG_F32,KP_F32
REAL(C_FLOAT), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: DEL_RDZ_F32,RD_DX_F32,RD_DY_F32,RD_DZ_F32
REAL(EB) :: DELKDELT,VC,VC1,DTDX,DTDY,DTDZ,TNOW,DZDX,DZDY,DZDZ,TMP_G,DIV_DIFF_HEAT_FLUX,H_S,H_S_G,XHAT,ZHAT,TT,Q_Z,&
            D_Z_TEMP,D_Z_N(0:I_MAX_TEMP),RHO_D_DZDN_GET(1:N_TRACKED_SPECIES),UN_P,TMP_F_GAS,R_PFCT,RHO_D_DZDN, &
            SCALE_TURB,RHO_D_LOC,VAL,DP_LOC,UN,DU,FRAC_T,FRAC_W,RHO_G,RSUM_G,RHG_G,RDN_G,RDN_O
INTEGER, PARAMETER :: N_STK = 512, N_SPEC_STK = 64
REAL(EB) :: ROW_SUM_STK(0:N_STK),ROW_MAX_STK(0:N_STK),ZZ_STK(N_SPEC_STK)
INTEGER :: IDX_MAX_STK(0:N_STK)
REAL(EB), ALLOCATABLE :: ROW_SUM_HEAP(:),ROW_MAX_HEAP(:)
INTEGER, ALLOCATABLE :: IDX_MAX_HEAP(:)
LOGICAL :: USE_HEAP,USE_ZZ_HEAP,GPU_DIVG_DONE,GPU_ZEROSUM_DONE,GPU_SPEC_ADV_DONE,GPU_DIVG_FUSED, &
           OMP_DIVG_DONE,OMP_HEAT_DONE,COMPUTE_ENTH,HAS_DSRC
INTEGER :: IW,N,M,I,J,K,II,JJ,KK,IPZ,N_ZZ_MAX,ICF,ITMP,ITG,ITW,IIG,JJG,KKG
REAL(EB), ALLOCATABLE, DIMENSION(:) :: ZZ_GET,RHO_D_DZDN_ARR
TYPE(SPECIES_MIXTURE_TYPE), POINTER :: SM
TYPE(MESH_TYPE), POINTER :: M_CUR
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(CFACE_TYPE), POINTER :: CFA

IF (SOLID_PHASE_ONLY) RETURN

! Start the clock and set the pointers

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)
M_CUR => MESHES(NM)

SELECT CASE(PREDICTOR)
   CASE(.TRUE.)
      DP => DS
      PBAR_P => PBAR_S
      RHOP => RHOS
      UU=>U
      VV=>V
      WW=>W
      ZZP=>ZZS
   CASE(.FALSE.)
      DP => D
      PBAR_P => PBAR
      RHOP => RHO
      UU=>US
      VV=>VS
      WW=>WS
      ZZP=>ZZ
END SELECT

R_PBAR = 1._EB/PBAR_P

RTRM => WORK1

! Zero out divergence to start

DP = 0._EB

! Determine if pressure ZONEs have merged

IF (N_ZONE>0 .AND. OBST_CREATED_OR_REMOVED) CALL MERGE_PRESSURE_ZONES

! Compute normal component of velocity at boundaries, U_NORMAL_S in the PREDICTOR step, U_NORMAL in the CORRECTOR.

!$OMP PARALLEL DO SCHEDULE(GUIDED) PRIVATE(IW)
WALL_LOOP3: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   CALL PREDICT_NORMAL_VELOCITY(IW,T,DT)
ENDDO WALL_LOOP3
!$OMP END PARALLEL DO

IF (CC_IBM) THEN
   CALL CC_VELOCITY_FLUX(NM,DT,PREDICTOR,RHOP,CORRECT_GRAV=.FALSE.) ! Link F.
   CALL CFACE_PREDICT_NORMAL_VELOCITY(T,DT)
ENDIF

! Compute species-related finite difference terms

RHO_D_DZDX => SWORK1
RHO_D_DZDY => SWORK2
RHO_D_DZDZ => SWORK3

! Save the largest value of the material and thermal diffusion coefficients for use in Von Neumann stability constraint

IF (CHECK_VN) D_Z_MAX = 0._EB

! Single-command-buffer Apple Silicon Metal GPU pipeline: diffusion, thermal, enthalpy div, species adv DP & fused interior div
GPU_DIVG_FUSED = .FALSE.
GPU_DIVG_DONE = APPLE_DIVG_DIFF_THERMAL_3D(NM, PREDICTOR, GPU_ZEROSUM_DONE, FUSED_DONE=GPU_DIVG_FUSED)
OMP_DIVG_DONE = .FALSE.
IF (.NOT. GPU_DIVG_DONE .AND. OMP_GPU_IS_ACTIVE()) CALL OMP_GPU_DIVERGENCE_DIFF(NM, PREDICTOR, OMP_DIVG_DONE)
IF (GPU_DIVG_FUSED) THEN
   GPU_DIVG_FUSED = APPLE_DIVG_GET_F32_PTRS(NM, DP_HEAT_F32, DEL_RDZ_F32, DP_SPEC_F32, &
                                            RHG_F32, KP_F32, RD_DX_F32, RD_DY_F32, RD_DZ_F32)
ENDIF

FAST_FUSED_DIVG_IF: IF (GPU_DIVG_FUSED) THEN

   COMPUTE_ENTH = (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO .OR. STRATIFICATION)
   HAS_DSRC     = (N_REACTIONS > 0 .OR. N_LP_ARRAY_INDICES > 0 .OR. ANY(SPECIES_MIXTURE%DEPOSITING) .OR. &
                   ANY(SPECIES_MIXTURE%CONDENSATION_SMIX_INDEX > 0))
   IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) R_H_G => WORK9
   IF (N_TOTAL_SCALARS > 1) ALLOCATE(RHO_D_DZDN_ARR(1:N_TOTAL_SCALARS))

   ! Pass 1: Scatter GPU fused interior DP_HEAT + Q + QR and DEL_RHO_D_DEL_Z in one OpenMP pass
   !$OMP PARALLEL DO COLLAPSE(2) SCHEDULE(STATIC) PRIVATE(I,J,K)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            DP(I,J,K) = REAL(DP_HEAT_F32(I,J,K), EB) + Q(I,J,K) + QR(I,J,K)
            IF (N_TOTAL_SCALARS > 1) THEN
               DEL_RHO_D_DEL_Z(I,J,K,1:N_TOTAL_SCALARS) = REAL(DEL_RDZ_F32(I,J,K,1:N_TOTAL_SCALARS), EB)
            ENDIF
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   ! Pass 2: Combined wall-face boundary corrections (KP, Q_CON_F, Q_LEAK, RHO_D_DZDN, H*RHO_D_DZDN, U*d(rho*h_s)/dn)
   WALL_LOOP_FUSED: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC => WALL(IW)
      IF (WC%BOUNDARY_TYPE == NULL_BOUNDARY) CYCLE WALL_LOOP_FUSED
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      B1 => BOUNDARY_PROP1(WC%B1_INDEX)
      II  = BC%II;  JJ  = BC%JJ;  KK  = BC%KK
      IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG

      IF (WC%BOUNDARY_TYPE == OPEN_BOUNDARY) THEN
         B1%K_G = 0.5_EB*(REAL(KP_F32(IIG,JJG,KKG),EB) + REAL(KP_F32(II,JJ,KK),EB))
      ELSEIF (WC%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY) THEN
         B1%K_G = REAL(KP_F32(IIG,JJG,KKG), EB)
         DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) - ( B1%AREA_ADJUST*B1%Q_CON_F*B1%RDN - B1%Q_LEAK )
         IF (ANY_SUBGRID_STORAGE_SURF .AND. WC%B2_INDEX>0) THEN
            IF (BOUNDARY_PROP2(WC%B2_INDEX)%Q_SGS_FLAME > TWENTY_EPSILON_EB) &
               DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) - &
                                 B1%AREA_ADJUST*BOUNDARY_PROP2(WC%B2_INDEX)%Q_SGS_FLAME*B1%RDN
         ENDIF
      ENDIF

      IF (N_TOTAL_SCALARS > 1) THEN
         IF (WC%BOUNDARY_TYPE == OPEN_BOUNDARY .OR. WC%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) THEN
            SELECT CASE(BC%IOR)
               CASE( 1); B1%RHO_D_DZDN_F(1:N_TOTAL_SCALARS) =  REAL(RD_DX_F32(IIG-1,JJG  ,KKG  ,1:N_TOTAL_SCALARS), EB)
               CASE(-1); B1%RHO_D_DZDN_F(1:N_TOTAL_SCALARS) = -REAL(RD_DX_F32(IIG  ,JJG  ,KKG  ,1:N_TOTAL_SCALARS), EB)
               CASE( 2); B1%RHO_D_DZDN_F(1:N_TOTAL_SCALARS) =  REAL(RD_DY_F32(IIG  ,JJG-1,KKG  ,1:N_TOTAL_SCALARS), EB)
               CASE(-2); B1%RHO_D_DZDN_F(1:N_TOTAL_SCALARS) = -REAL(RD_DY_F32(IIG  ,JJG  ,KKG  ,1:N_TOTAL_SCALARS), EB)
               CASE( 3); B1%RHO_D_DZDN_F(1:N_TOTAL_SCALARS) =  REAL(RD_DZ_F32(IIG  ,JJG  ,KKG-1,1:N_TOTAL_SCALARS), EB)
               CASE(-3); B1%RHO_D_DZDN_F(1:N_TOTAL_SCALARS) = -REAL(RD_DZ_F32(IIG  ,JJG  ,KKG  ,1:N_TOTAL_SCALARS), EB)
            END SELECT
         ELSE
            N_ZZ_MAX = MAXLOC(B1%ZZ_F(1:N_TRACKED_SPECIES), 1)
            DO N=1,N_TOTAL_SCALARS
               RHO_D_DZDN_ARR(N) = 2._EB*B1%RHO_D_F(N)*(ZZP(IIG,JJG,KKG,N)-B1%ZZ_F(N))*B1%RDN
            ENDDO
            RHO_D_DZDN_ARR(N_ZZ_MAX) = -(SUM(RHO_D_DZDN_ARR(1:N_TRACKED_SPECIES)) - RHO_D_DZDN_ARR(N_ZZ_MAX))
            B1%RHO_D_DZDN_F(1:N_TOTAL_SCALARS) = RHO_D_DZDN_ARR(1:N_TOTAL_SCALARS)

            IF (PREDICTOR) THEN
               UN_P = B1%U_NORMAL_S
            ELSE
               UN_P = B1%U_NORMAL
            ENDIF
            IF (WC%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. UN_P > 0._EB) THEN
               TMP_F_GAS = TMP(IIG,JJG,KKG)
            ELSE
               TMP_F_GAS = B1%TMP_F
            ENDIF
            ITMP   = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP_F_GAS)))
            FRAC_T = TMP_F_GAS - REAL(ITMP, EB)
            SELECT CASE(ABS(BC%IOR))
               CASE(1); RDN_G = RDX(IIG); RDN_O = RDX(II)
               CASE(2); RDN_G = RDY(JJG); RDN_O = RDY(JJ)
               CASE(3); RDN_G = RDZ(KKG); RDN_O = RDZ(KK)
            END SELECT
            DO N=1,N_TOTAL_SCALARS
               RHO_D_DZDN = RHO_D_DZDN_ARR(N)
               H_S = H_SENS_Z(ITMP,N) + FRAC_T*(H_SENS_Z(ITMP+1,N) - H_SENS_Z(ITMP,N))
               DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) = DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) - RHO_D_DZDN*RDN_G
               DP(IIG,JJG,KKG)                = DP(IIG,JJG,KKG)                - RHO_D_DZDN*H_S*RDN_G
               IF (.NOT.WC%THIN .AND. II>=1 .AND. II<=IBAR .AND. JJ>=1 .AND. JJ<=JBAR .AND. KK>=1 .AND. KK<=KBAR) THEN
                  DEL_RHO_D_DEL_Z(II,JJ,KK,N) = DEL_RHO_D_DEL_Z(II,JJ,KK,N) + RHO_D_DZDN*RDN_O
                  DP(II,JJ,KK)                = DP(II,JJ,KK)                + RHO_D_DZDN*H_S*RDN_O
               ENDIF
            ENDDO
         ENDIF
      ENDIF

      IF (COMPUTE_ENTH) THEN
         SELECT CASE(WC%BOUNDARY_TYPE)
            CASE DEFAULT
               SELECT CASE(BC%IOR)
                  CASE( 1); UN = UU(II  ,JJ  ,KK  )
                  CASE(-1); UN = UU(II-1,JJ  ,KK  )
                  CASE( 2); UN = VV(II  ,JJ  ,KK  )
                  CASE(-2); UN = VV(II  ,JJ-1,KK  )
                  CASE( 3); UN = WW(II  ,JJ  ,KK  )
                  CASE(-3); UN = WW(II  ,JJ  ,KK-1)
               END SELECT
            CASE(SOLID_BOUNDARY)
               IF (PREDICTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL_S
               IF (CORRECTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL
            CASE(INTERPOLATED_BOUNDARY)
               UN = UVW_SAVE(IW)
         END SELECT
         IF (UN /= 0._EB) THEN
            IF (PREDICTOR) THEN
               UN_P = B1%U_NORMAL_S
            ELSE
               UN_P = B1%U_NORMAL
            ENDIF
            TMP_G = TMP(IIG,JJG,KKG)
            IF (WC%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. UN_P > 0._EB) THEN
               TMP_F_GAS = TMP_G
            ELSE
               TMP_F_GAS = B1%TMP_F
            ENDIF
            ITW    = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP_F_GAS)))
            ITG    = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP_G)))
            FRAC_W = TMP_F_GAS - REAL(ITW, EB)
            FRAC_T = TMP_G     - REAL(ITG, EB)
            H_S    = 0._EB
            H_S_G  = 0._EB
            DO N=1,N_TRACKED_SPECIES
               H_S   = H_S   + B1%ZZ_F(N)         *(H_SENS_Z(ITW,N) + FRAC_W*(H_SENS_Z(ITW+1,N)-H_SENS_Z(ITW,N)))
               H_S_G = H_S_G + ZZP(IIG,JJG,KKG,N) *(H_SENS_Z(ITG,N) + FRAC_T*(H_SENS_Z(ITG+1,N)-H_SENS_Z(ITG,N)))
            ENDDO
            DU = (B1%RHO_F*H_S - RHOP(IIG,JJG,KKG)*H_S_G)*UN
            DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) + SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN
         ENDIF
      ENDIF
   ENDDO WALL_LOOP_FUSED

   ! Pass 3: Single Fused OpenMP 3D Pass for RTRM, Species Adv+Diff DP, D_SOURCE & Stratification
   !$OMP PARALLEL DO COLLAPSE(2) SCHEDULE(STATIC) &
   !$OMP& PRIVATE(I,J,K,IPZ,N,SM,ITMP,FRAC_T,H_S,RHO_G,RSUM_G,RHG_G,DP_LOC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CONSTANT_SPECIFIC_HEAT_RATIO) THEN
               IPZ = PRESSURE_ZONE(I,J,K)
               RTRM(I,J,K) = GM1OG*R_PBAR(K,IPZ)
               DP_LOC      = RTRM(I,J,K)*DP(I,J,K)
            ELSE
               RHO_G        = RHOP(I,J,K)
               RHG_G        = REAL(RHG_F32(I,J,K), EB)
               R_H_G(I,J,K) = RHG_G
               RTRM(I,J,K)  = RHG_G / RHO_G
               DP_LOC       = RTRM(I,J,K)*DP(I,J,K)
               IF (.NOT.CELL(CELL_INDEX(I,J,K))%SOLID) THEN
                  ITMP   = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP(I,J,K))))
                  FRAC_T = TMP(I,J,K) - REAL(ITMP, EB)
                  RSUM_G = RSUM(I,J,K)
                  DP_LOC = DP_LOC + REAL(DP_SPEC_F32(I,J,K), EB)
                  DO N=1,N_TRACKED_SPECIES
                     SM => SPECIES_MIXTURE(N)
                     H_S = H_SENS_Z(ITMP,N) + FRAC_T*(H_SENS_Z(ITMP+1,N) - H_SENS_Z(ITMP,N))
                     DP_LOC = DP_LOC + (SM%RCON/RSUM_G - H_S*RHG_G)*DEL_RHO_D_DEL_Z(I,J,K,N)/RHO_G
                  ENDDO
               ENDIF
            ENDIF
            IF (HAS_DSRC) DP_LOC = DP_LOC + D_SOURCE(I,J,K)
            IF (STRATIFICATION) DP_LOC = DP_LOC + RTRM(I,J,K)*0.5_EB*(WW(I,J,K)+WW(I,J,K-1))*RHO_0(K)*GVEC(3)
            DP(I,J,K) = DP_LOC
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   ! Boundary wall-face species advection contribution to DP
   IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
      WALL_LOOP_SA_F: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         IF (WC%BOUNDARY_TYPE == NULL_BOUNDARY) CYCLE WALL_LOOP_SA_F
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IF (CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) CYCLE WALL_LOOP_SA_F
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         SELECT CASE(WC%BOUNDARY_TYPE)
            CASE DEFAULT
               SELECT CASE(BC%IOR)
                  CASE( 1); UN = UU(BC%II  ,BC%JJ  ,BC%KK  )
                  CASE(-1); UN = UU(BC%II-1,BC%JJ  ,BC%KK  )
                  CASE( 2); UN = VV(BC%II  ,BC%JJ  ,BC%KK  )
                  CASE(-2); UN = VV(BC%II  ,BC%JJ-1,BC%KK  )
                  CASE( 3); UN = WW(BC%II  ,BC%JJ  ,BC%KK  )
                  CASE(-3); UN = WW(BC%II  ,BC%JJ  ,BC%KK-1)
               END SELECT
            CASE(SOLID_BOUNDARY)
               IF (PREDICTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL_S
               IF (CORRECTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL
            CASE(INTERPOLATED_BOUNDARY)
               UN = UVW_SAVE(IW)
         END SELECT
         IF (UN == 0._EB) CYCLE WALL_LOOP_SA_F
         ITMP   = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP(IIG,JJG,KKG))))
         FRAC_T = TMP(IIG,JJG,KKG) - REAL(ITMP, EB)
         RHO_G  = RHOP(IIG,JJG,KKG)
         RSUM_G = RSUM(IIG,JJG,KKG)
         RHG_G  = R_H_G(IIG,JJG,KKG)
         DP_LOC = 0._EB
         DO N=1,N_TRACKED_SPECIES
            SM => SPECIES_MIXTURE(N)
            H_S = H_SENS_Z(ITMP,N) + FRAC_T*(H_SENS_Z(ITMP+1,N) - H_SENS_Z(ITMP,N))
            DU  = (B1%RHO_F*B1%ZZ_F(N) - RHO_G*ZZP(IIG,JJG,KKG,N))*UN
            DP_LOC = DP_LOC + (SM%RCON/RSUM_G - H_S*RHG_G)*DU
         ENDDO
         DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) + SIGN(1._EB,REAL(BC%IOR,EB))*B1%RDN*DP_LOC/RHO_G
      ENDDO WALL_LOOP_SA_F
   ENDIF

   IF (ALLOCATED(RHO_D_DZDN_ARR)) DEALLOCATE(RHO_D_DZDN_ARR)

ELSE FAST_FUSED_DIVG_IF

! Add species diffusion terms to divergence expression and compute diffusion term for species equations

SPECIES_GT_1_IF: IF (N_TOTAL_SCALARS>1) THEN

   DEL_RHO_D_DEL_Z = 0._EB
   IF (.NOT. GPU_DIVG_DONE .AND. .NOT. OMP_DIVG_DONE) THEN
      RHO_D => WORK4
      IF (SIM_MODE/=DNS_MODE) THEN
         IF (SIM_MODE==LES_MODE) THEN
            RHO_D_TURB => WORK9
            RHO_D_TURB = MAX(0._EB,MU-MU_DNS)*RSC_T
         ELSE
            RHO_D = MAX(0._EB,MU)*RSC_T
            IF (PERIODIC_TEST==7) RHO_D = DIFF_MMS
            IF (CHECK_VN) THEN
               !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
               DO K=0,KBP1
                  DO J=0,JBP1
                     DO I=0,IBP1
                        D_Z_MAX(I,J,K) = MAX(D_Z_MAX(I,J,K),RHO_D(I,J,K)/(RHOP(I,J,K)+TWENTY_EPSILON_EB))
                     ENDDO
                  ENDDO
               ENDDO
               !$OMP END PARALLEL DO
            ENDIF
         ENDIF
      ENDIF
   ENDIF

   DIFFUSIVE_FLUX_LOOP: DO N=1,N_TOTAL_SCALARS

      IF (.NOT. GPU_DIVG_DONE .AND. .NOT. OMP_DIVG_DONE) THEN
      IF (SIM_MODE==DNS_MODE .OR. SIM_MODE==LES_MODE) THEN
         D_Z_N = D_Z(:,N)
         SCALE_TURB = 0._EB
         IF (SIM_MODE==LES_MODE .AND. .NOT.TENSOR_DIFFUSIVITY) THEN
            SM=>SPECIES_MIXTURE(N)
            IF (SM%SC_T_USER>TWENTY_EPSILON_EB) THEN
               SCALE_TURB = SC_T/SM%SC_T_USER
            ELSE
               SCALE_TURB = 1._EB
            ENDIF
         ENDIF
         !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,D_Z_TEMP,RHO_D_LOC) IF(IBAR*JBAR*KBAR>=16384)
         DO K=0,KBP1
            DO J=0,JBP1
               DO I=0,IBP1
                  IF (PERIODIC_TEST==7) THEN
                     RHO_D_LOC = DIFF_MMS
                  ELSE
                     CALL INTERPOLATE1D_UNIFORM(LBOUND(D_Z_N,1),D_Z_N,TMP(I,J,K),D_Z_TEMP)
                     RHO_D_LOC = RHOP(I,J,K)*D_Z_TEMP
                     IF (SCALE_TURB>0._EB) RHO_D_LOC = RHO_D_LOC + RHO_D_TURB(I,J,K)*SCALE_TURB
                  ENDIF
                  RHO_D(I,J,K) = RHO_D_LOC
                  IF (CHECK_VN) D_Z_MAX(I,J,K) = MAX(D_Z_MAX(I,J,K),RHO_D_LOC/(RHOP(I,J,K)+TWENTY_EPSILON_EB))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END PARALLEL DO
      ENDIF

      ! Compute rho*D del Z

      !$OMP PARALLEL DO PRIVATE(DZDX, DZDY, DZDZ) SCHEDULE (STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            DO I=0,IBAR
               DZDX = (ZZP(I+1,J,K,N)-ZZP(I,J,K,N))*RDXN(I)
               RHO_D_DZDX(I,J,K,N) = .5_EB*(RHO_D(I+1,J,K)+RHO_D(I,J,K))*DZDX
               DZDY = (ZZP(I,J+1,K,N)-ZZP(I,J,K,N))*RDYN(J)
               RHO_D_DZDY(I,J,K,N) = .5_EB*(RHO_D(I,J+1,K)+RHO_D(I,J,K))*DZDY
               DZDZ = (ZZP(I,J,K+1,N)-ZZP(I,J,K,N))*RDZN(K)
               RHO_D_DZDZ(I,J,K,N) = .5_EB*(RHO_D(I,J,K+1)+RHO_D(I,J,K))*DZDZ
            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO

      ! If tensor diffusivity, add turbulent scalar flux to rho*D del Z

      IF (TENSOR_DIFFUSIVITY) CALL TENSOR_DIFFUSIVITY_MODEL(NM,N)
      ENDIF

      ! Store rho*D_n grad Z_n at OPEN boundaries, flux match at INTERPOLATED boundaries, zero out otherwise

      !$OMP PARALLEL DO PRIVATE(IW,WC,BC,B1,EWC) SCHEDULE(GUIDED)
      WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         IF (WC%THIN .AND. BC%IOR<0) CYCLE WALL_LOOP  ! Avoid OpenMP race condition by processing on one side of thin OBST
         BOUNDARY_TYPE_SELECT: SELECT CASE(WC%BOUNDARY_TYPE)
            CASE DEFAULT
               SELECT CASE(BC%IOR)
                  CASE( 1); RHO_D_DZDX(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) = 0._EB
                  CASE(-1); RHO_D_DZDX(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = 0._EB
                  CASE( 2); RHO_D_DZDY(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) = 0._EB
                  CASE(-2); RHO_D_DZDY(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = 0._EB
                  CASE( 3); RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) = 0._EB
                  CASE(-3); RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = 0._EB
               END SELECT
            CASE(OPEN_BOUNDARY,INTERPOLATED_BOUNDARY)
               B1 => BOUNDARY_PROP1(WC%B1_INDEX)
               EWC => EXTERNAL_WALL(IW)
               IF (EWC%NIC>1) THEN
                  ! overwrite coarse mesh diffusive flux with fine mesh average (flux matched) computed in wall_bc
                  SELECT CASE(BC%IOR)
                     CASE( 1); RHO_D_DZDX(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) =  B1%RHO_D_DZDN_F(N)
                     CASE(-1); RHO_D_DZDX(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = -B1%RHO_D_DZDN_F(N)
                     CASE( 2); RHO_D_DZDY(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) =  B1%RHO_D_DZDN_F(N)
                     CASE(-2); RHO_D_DZDY(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = -B1%RHO_D_DZDN_F(N)
                     CASE( 3); RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) =  B1%RHO_D_DZDN_F(N)
                     CASE(-3); RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = -B1%RHO_D_DZDN_F(N)
                  END SELECT
               ELSE
                  ! store computed flux for output
                  SELECT CASE(BC%IOR)
                     CASE( 1); B1%RHO_D_DZDN_F(N) =  RHO_D_DZDX(BC%IIG-1,BC%JJG  ,BC%KKG  ,N)
                     CASE(-1); B1%RHO_D_DZDN_F(N) = -RHO_D_DZDX(BC%IIG  ,BC%JJG  ,BC%KKG  ,N)
                     CASE( 2); B1%RHO_D_DZDN_F(N) =  RHO_D_DZDY(BC%IIG  ,BC%JJG-1,BC%KKG  ,N)
                     CASE(-2); B1%RHO_D_DZDN_F(N) = -RHO_D_DZDY(BC%IIG  ,BC%JJG  ,BC%KKG  ,N)
                     CASE( 3); B1%RHO_D_DZDN_F(N) =  RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG-1,N)
                     CASE(-3); B1%RHO_D_DZDN_F(N) = -RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG  ,N)
                  END SELECT
               ENDIF
         END SELECT BOUNDARY_TYPE_SELECT
      ENDDO WALL_LOOP
      !$OMP END PARALLEL DO

   ENDDO DIFFUSIVE_FLUX_LOOP

   ! Ensure RHO_D terms sum to zero over all species.  Gather error into largest mass fraction present.

   IF ((SIM_MODE==DNS_MODE .OR. SIM_MODE==LES_MODE .OR. TENSOR_DIFFUSIVITY) .AND. .NOT. GPU_ZEROSUM_DONE) THEN
      ! for VLES and SVLES modes, the diffusivity is the same for all species
      ! so, as long as ZZP is realizable, the sum of diffusive fluxes will be zero
      ! and the flux corrections below are not required.
      ! Row-strip blocked with M outer, I inner for contiguous stride-1 memory access.

      USE_HEAP = (IBAR > N_STK)

      !$OMP PARALLEL PRIVATE(I,J,K,M,N,VAL,ROW_SUM_STK,ROW_MAX_STK,IDX_MAX_STK, &
      !$OMP& ROW_SUM_HEAP,ROW_MAX_HEAP,IDX_MAX_HEAP) IF(IBAR*JBAR*KBAR>=16384)
      IF (USE_HEAP) ALLOCATE(ROW_SUM_HEAP(0:IBAR),ROW_MAX_HEAP(0:IBAR),IDX_MAX_HEAP(0:IBAR))

      IF (.NOT.USE_HEAP) THEN
         !$OMP DO SCHEDULE(STATIC)
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ROW_MAX_STK(I) = ZZP(I,J,K,1) + ZZP(I+1,J,K,1)
                  IDX_MAX_STK(I) = 1
                  ROW_SUM_STK(I) = RHO_D_DZDX(I,J,K,1)
               ENDDO
               DO M=2,N_TRACKED_SPECIES
                  DO I=0,IBAR
                     VAL = ZZP(I,J,K,M) + ZZP(I+1,J,K,M)
                     ROW_SUM_STK(I) = ROW_SUM_STK(I) + RHO_D_DZDX(I,J,K,M)
                     IF (VAL>ROW_MAX_STK(I)) THEN
                        ROW_MAX_STK(I) = VAL
                        IDX_MAX_STK(I) = M
                     ENDIF
                  ENDDO
               ENDDO
               DO I=0,IBAR
                  N = IDX_MAX_STK(I)
                  RHO_D_DZDX(I,J,K,N) = -(ROW_SUM_STK(I) - RHO_D_DZDX(I,J,K,N))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO NOWAIT

         !$OMP DO SCHEDULE(STATIC)
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ROW_MAX_STK(I) = ZZP(I,J,K,1) + ZZP(I,J+1,K,1)
                  IDX_MAX_STK(I) = 1
                  ROW_SUM_STK(I) = RHO_D_DZDY(I,J,K,1)
               ENDDO
               DO M=2,N_TRACKED_SPECIES
                  DO I=0,IBAR
                     VAL = ZZP(I,J,K,M) + ZZP(I,J+1,K,M)
                     ROW_SUM_STK(I) = ROW_SUM_STK(I) + RHO_D_DZDY(I,J,K,M)
                     IF (VAL>ROW_MAX_STK(I)) THEN
                        ROW_MAX_STK(I) = VAL
                        IDX_MAX_STK(I) = M
                     ENDIF
                  ENDDO
               ENDDO
               DO I=0,IBAR
                  N = IDX_MAX_STK(I)
                  RHO_D_DZDY(I,J,K,N) = -(ROW_SUM_STK(I) - RHO_D_DZDY(I,J,K,N))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO NOWAIT

         !$OMP DO SCHEDULE(STATIC)
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ROW_MAX_STK(I) = ZZP(I,J,K,1) + ZZP(I,J,K+1,1)
                  IDX_MAX_STK(I) = 1
                  ROW_SUM_STK(I) = RHO_D_DZDZ(I,J,K,1)
               ENDDO
               DO M=2,N_TRACKED_SPECIES
                  DO I=0,IBAR
                     VAL = ZZP(I,J,K,M) + ZZP(I,J,K+1,M)
                     ROW_SUM_STK(I) = ROW_SUM_STK(I) + RHO_D_DZDZ(I,J,K,M)
                     IF (VAL>ROW_MAX_STK(I)) THEN
                        ROW_MAX_STK(I) = VAL
                        IDX_MAX_STK(I) = M
                     ENDIF
                  ENDDO
               ENDDO
               DO I=0,IBAR
                  N = IDX_MAX_STK(I)
                  RHO_D_DZDZ(I,J,K,N) = -(ROW_SUM_STK(I) - RHO_D_DZDZ(I,J,K,N))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO NOWAIT
      ELSE
         !$OMP DO SCHEDULE(STATIC)
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ROW_MAX_HEAP(I) = ZZP(I,J,K,1) + ZZP(I+1,J,K,1)
                  IDX_MAX_HEAP(I) = 1
                  ROW_SUM_HEAP(I) = RHO_D_DZDX(I,J,K,1)
               ENDDO
               DO M=2,N_TRACKED_SPECIES
                  DO I=0,IBAR
                     VAL = ZZP(I,J,K,M) + ZZP(I+1,J,K,M)
                     ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + RHO_D_DZDX(I,J,K,M)
                     IF (VAL>ROW_MAX_HEAP(I)) THEN
                        ROW_MAX_HEAP(I) = VAL
                        IDX_MAX_HEAP(I) = M
                     ENDIF
                  ENDDO
               ENDDO
               DO I=0,IBAR
                  N = IDX_MAX_HEAP(I)
                  RHO_D_DZDX(I,J,K,N) = -(ROW_SUM_HEAP(I) - RHO_D_DZDX(I,J,K,N))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO NOWAIT

         !$OMP DO SCHEDULE(STATIC)
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ROW_MAX_HEAP(I) = ZZP(I,J,K,1) + ZZP(I,J+1,K,1)
                  IDX_MAX_HEAP(I) = 1
                  ROW_SUM_HEAP(I) = RHO_D_DZDY(I,J,K,1)
               ENDDO
               DO M=2,N_TRACKED_SPECIES
                  DO I=0,IBAR
                     VAL = ZZP(I,J,K,M) + ZZP(I,J+1,K,M)
                     ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + RHO_D_DZDY(I,J,K,M)
                     IF (VAL>ROW_MAX_HEAP(I)) THEN
                        ROW_MAX_HEAP(I) = VAL
                        IDX_MAX_HEAP(I) = M
                     ENDIF
                  ENDDO
               ENDDO
               DO I=0,IBAR
                  N = IDX_MAX_HEAP(I)
                  RHO_D_DZDY(I,J,K,N) = -(ROW_SUM_HEAP(I) - RHO_D_DZDY(I,J,K,N))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO NOWAIT

         !$OMP DO SCHEDULE(STATIC)
         DO K=0,KBAR
            DO J=0,JBAR
               DO I=0,IBAR
                  ROW_MAX_HEAP(I) = ZZP(I,J,K,1) + ZZP(I,J,K+1,1)
                  IDX_MAX_HEAP(I) = 1
                  ROW_SUM_HEAP(I) = RHO_D_DZDZ(I,J,K,1)
               ENDDO
               DO M=2,N_TRACKED_SPECIES
                  DO I=0,IBAR
                     VAL = ZZP(I,J,K,M) + ZZP(I,J,K+1,M)
                     ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + RHO_D_DZDZ(I,J,K,M)
                     IF (VAL>ROW_MAX_HEAP(I)) THEN
                        ROW_MAX_HEAP(I) = VAL
                        IDX_MAX_HEAP(I) = M
                     ENDIF
                  ENDDO
               ENDDO
               DO I=0,IBAR
                  N = IDX_MAX_HEAP(I)
                  RHO_D_DZDZ(I,J,K,N) = -(ROW_SUM_HEAP(I) - RHO_D_DZDZ(I,J,K,N))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO NOWAIT
         DEALLOCATE(ROW_SUM_HEAP,ROW_MAX_HEAP,IDX_MAX_HEAP)
      ENDIF
      !$OMP END PARALLEL

   ENDIF

   ! Store diffusive species flux on EXIM boundary faces if present

   IF (CC_IBM) CALL SET_EXIMDIFFLX_3D(NM,RHO_D_DZDX,RHO_D_DZDY,RHO_D_DZDZ)

   ! Store diffusive flux for output

   IF (STORE_SPECIES_FLUX) THEN
      IF (PREDICTOR) THEN
         DO N=1,N_TOTAL_SCALARS
            DIF_FX(:,:,:,N) = 0.5_EB*( DIF_FXS(:,:,:,N) - RHO_D_DZDX(:,:,:,N) )
            DIF_FY(:,:,:,N) = 0.5_EB*( DIF_FYS(:,:,:,N) - RHO_D_DZDY(:,:,:,N) )
            DIF_FZ(:,:,:,N) = 0.5_EB*( DIF_FZS(:,:,:,N) - RHO_D_DZDZ(:,:,:,N) )
         ENDDO
      ELSE
         DO N=1,N_TOTAL_SCALARS
            DIF_FXS(:,:,:,N) = -RHO_D_DZDX(:,:,:,N)
            DIF_FYS(:,:,:,N) = -RHO_D_DZDY(:,:,:,N)
            DIF_FZS(:,:,:,N) = -RHO_D_DZDZ(:,:,:,N)
         ENDDO
      ENDIF
   ENDIF

   ! Diffusive heat flux

   IF (.NOT.STORE_SPECIES_FLUX .AND. .NOT.CC_IBM .AND. DIVG_USE_ZSLAB_FUSION()) THEN

      CALL DIVG_SPECIES_DIFF_ZSLAB(NM,M_CUR)

   ELSE

   SPECIES_LOOP: DO N=1,N_TOTAL_SCALARS

      ! Compute div h_n*rho*D del Z_n (part of div qdot")

      H_RHO_D_DZDX => WORK5
      H_RHO_D_DZDY => WORK6
      H_RHO_D_DZDZ => WORK7

      !$OMP PARALLEL

      !$OMP DO PRIVATE(TMP_G,H_S) SCHEDULE(GUIDED)
      DO K=0,KBAR
         DO J=0,JBAR
            DO I=0,IBAR
               TMP_G = 0.5_EB*(TMP(I+1,J,K)+TMP(I,J,K))
               CALL GET_SENSIBLE_ENTHALPY_Z(N,TMP_G,H_S)
               H_RHO_D_DZDX(I,J,K) = H_S*RHO_D_DZDX(I,J,K,N)
               TMP_G = 0.5_EB*(TMP(I,J+1,K)+TMP(I,J,K))
               CALL GET_SENSIBLE_ENTHALPY_Z(N,TMP_G,H_S)
               H_RHO_D_DZDY(I,J,K) = H_S*RHO_D_DZDY(I,J,K,N)
               TMP_G = 0.5_EB*(TMP(I,J,K+1)+TMP(I,J,K))
               CALL GET_SENSIBLE_ENTHALPY_Z(N,TMP_G,H_S)
               H_RHO_D_DZDZ(I,J,K) = H_S*RHO_D_DZDZ(I,J,K,N)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO

      ! Correct rho*D_n grad Z_n and h_n*rho*D_n grad Z_n at boundaries

      !$OMP DO PRIVATE(IW,WC,BC,B1,N_ZZ_MAX,RHO_D_DZDN,RHO_D_DZDN_GET,UN_P,TMP_F_GAS,H_S) SCHEDULE(GUIDED)
      WALL_LOOP_2: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. &
             WC%BOUNDARY_TYPE==OPEN_BOUNDARY .OR. &
             WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE WALL_LOOP_2
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)

         N_ZZ_MAX = MAXLOC(B1%ZZ_F(1:N_TRACKED_SPECIES),1)
         RHO_D_DZDN = 2._EB*B1%RHO_D_F(N)*(ZZP(BC%IIG,BC%JJG,BC%KKG,N)-B1%ZZ_F(N))*B1%RDN
         IF (N==N_ZZ_MAX) THEN
            RHO_D_DZDN_GET = 2._EB*B1%RHO_D_F(:)*(ZZP(BC%IIG,BC%JJG,BC%KKG,:)-B1%ZZ_F(:))*B1%RDN
            RHO_D_DZDN = -(SUM(RHO_D_DZDN_GET(:))-RHO_D_DZDN)
         ENDIF
         B1%RHO_D_DZDN_F(N) = RHO_D_DZDN

         IF (WC%THIN) THEN
            IF (BC%IOR>0) THEN
               IF (STORE_SPECIES_FLUX) THEN
                  IF (CORRECTOR) THEN
                     SELECT CASE(BC%IOR)
                        CASE( 1) ; DIF_FXS(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) = -RHO_D_DZDN
                        CASE( 2) ; DIF_FYS(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) = -RHO_D_DZDN
                        CASE( 3) ; DIF_FZS(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) = -RHO_D_DZDN
                     END SELECT
                  ELSE
                     SELECT CASE(BC%IOR)
                        CASE( 1) ; DIF_FX(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) = 0.5_EB*(DIF_FXS(BC%IIG-1,BC%JJG  ,BC%KKG  ,N)-RHO_D_DZDN)
                        CASE( 2) ; DIF_FY(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) = 0.5_EB*(DIF_FYS(BC%IIG  ,BC%JJG-1,BC%KKG  ,N)-RHO_D_DZDN)
                        CASE( 3) ; DIF_FZ(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) = 0.5_EB*(DIF_FZS(BC%IIG  ,BC%JJG  ,BC%KKG-1,N)-RHO_D_DZDN)
                     END SELECT
                  ENDIF
               ENDIF
               SELECT CASE(BC%IOR)
                  CASE( 1) ; RHO_D_DZDX(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) = 0._EB
                           H_RHO_D_DZDX(BC%IIG-1,BC%JJG  ,BC%KKG    ) = 0._EB
                  CASE( 2) ; RHO_D_DZDY(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) = 0._EB
                           H_RHO_D_DZDY(BC%IIG  ,BC%JJG-1,BC%KKG    ) = 0._EB
                  CASE( 3) ; RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) = 0._EB
                           H_RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG-1  ) = 0._EB
               END SELECT
            ENDIF
            CYCLE WALL_LOOP_2
         ENDIF

         IF (STORE_SPECIES_FLUX) THEN
            IF (CORRECTOR) THEN
               SELECT CASE(BC%IOR)
                  CASE(-1) ; DIF_FXS(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) =  RHO_D_DZDN
                  CASE( 1) ; DIF_FXS(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) = -RHO_D_DZDN
                  CASE(-2) ; DIF_FYS(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) =  RHO_D_DZDN
                  CASE( 2) ; DIF_FYS(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) = -RHO_D_DZDN
                  CASE(-3) ; DIF_FZS(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) =  RHO_D_DZDN
                  CASE( 3) ; DIF_FZS(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) = -RHO_D_DZDN
               END SELECT
            ELSE
               SELECT CASE(BC%IOR)
                  CASE(-1) ; DIF_FX(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = 0.5_EB*(DIF_FXS(BC%IIG  ,BC%JJG  ,BC%KKG  ,N)+RHO_D_DZDN)
                  CASE( 1) ; DIF_FX(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) = 0.5_EB*(DIF_FXS(BC%IIG-1,BC%JJG  ,BC%KKG  ,N)-RHO_D_DZDN)
                  CASE(-2) ; DIF_FY(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = 0.5_EB*(DIF_FYS(BC%IIG  ,BC%JJG  ,BC%KKG  ,N)+RHO_D_DZDN)
                  CASE( 2) ; DIF_FY(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) = 0.5_EB*(DIF_FYS(BC%IIG  ,BC%JJG-1,BC%KKG  ,N)-RHO_D_DZDN)
                  CASE(-3) ; DIF_FZ(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = 0.5_EB*(DIF_FZS(BC%IIG  ,BC%JJG  ,BC%KKG  ,N)+RHO_D_DZDN)
                  CASE( 3) ; DIF_FZ(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) = 0.5_EB*(DIF_FZS(BC%IIG  ,BC%JJG  ,BC%KKG-1,N)-RHO_D_DZDN)
               END SELECT
            ENDIF
         ENDIF

         IF (PREDICTOR) THEN
            UN_P = B1%U_NORMAL_S
         ELSE
            UN_P = B1%U_NORMAL
         ENDIF
         IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. UN_P>0._EB) THEN
            TMP_F_GAS = TMP(BC%IIG,BC%JJG,BC%KKG)
         ELSE
            TMP_F_GAS = B1%TMP_F
         ENDIF

         CALL GET_SENSIBLE_ENTHALPY_Z(N,TMP_F_GAS,H_S)

         SELECT CASE(BC%IOR)
            CASE( 1) ; RHO_D_DZDX(BC%IIG-1,BC%JJG  ,BC%KKG  ,N) =  RHO_D_DZDN
                     H_RHO_D_DZDX(BC%IIG-1,BC%JJG  ,BC%KKG    ) =  RHO_D_DZDN*H_S
            CASE(-1) ; RHO_D_DZDX(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = -RHO_D_DZDN
                     H_RHO_D_DZDX(BC%IIG  ,BC%JJG  ,BC%KKG    ) = -RHO_D_DZDN*H_S
            CASE( 2) ; RHO_D_DZDY(BC%IIG  ,BC%JJG-1,BC%KKG  ,N) =  RHO_D_DZDN
                     H_RHO_D_DZDY(BC%IIG  ,BC%JJG-1,BC%KKG    ) =  RHO_D_DZDN*H_S
            CASE(-2) ; RHO_D_DZDY(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = -RHO_D_DZDN
                     H_RHO_D_DZDY(BC%IIG  ,BC%JJG  ,BC%KKG    ) = -RHO_D_DZDN*H_S
            CASE( 3) ; RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG-1,N) =  RHO_D_DZDN
                     H_RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG-1  ) =  RHO_D_DZDN*H_S
            CASE(-3) ; RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG  ,N) = -RHO_D_DZDN
                     H_RHO_D_DZDZ(BC%IIG  ,BC%JJG  ,BC%KKG    ) = -RHO_D_DZDN*H_S
         END SELECT

      ENDDO WALL_LOOP_2
      !$OMP END DO

      !$OMP DO PRIVATE(DIV_DIFF_HEAT_FLUX) SCHEDULE(STATIC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR

               DIV_DIFF_HEAT_FLUX = (R(I)*H_RHO_D_DZDX(I,J,K)-R(I-1)*H_RHO_D_DZDX(I-1,J,K))*RDX(I)*RRN(I) + &
                                    (     H_RHO_D_DZDY(I,J,K)-       H_RHO_D_DZDY(I,J-1,K))*RDY(J)        + &
                                    (     H_RHO_D_DZDZ(I,J,K)-       H_RHO_D_DZDZ(I,J,K-1))*RDZ(K)

               DP(I,J,K) = DP(I,J,K) + DIV_DIFF_HEAT_FLUX

            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO

      ! Compute div rho*D grad Z_n

      !$OMP DO SCHEDULE(STATIC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               DEL_RHO_D_DEL_Z(I,J,K,N) = (R(I)*RHO_D_DZDX(I,J,K,N)-R(I-1)*RHO_D_DZDX(I-1,J,K,N))*RDX(I)*RRN(I) + &
                                          (     RHO_D_DZDY(I,J,K,N)-       RHO_D_DZDY(I,J-1,K,N))*RDY(J)        + &
                                          (     RHO_D_DZDZ(I,J,K,N)-       RHO_D_DZDZ(I,J,K-1,N))*RDZ(K)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO

      ! Apply each side of thin obstructions independently to its own gas cell (prevents cross-wall species/enthalpy leakage)

      !$OMP SINGLE
      WALL_LOOP_THIN: DO IW=N_EXTERNAL_WALL_CELLS+1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         IF (.NOT.WC%THIN) CYCLE WALL_LOOP_THIN
         IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. &
             WC%BOUNDARY_TYPE==OPEN_BOUNDARY .OR. &
             WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE WALL_LOOP_THIN
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         RHO_D_DZDN = B1%RHO_D_DZDN_F(N)
         IF (PREDICTOR) THEN
            UN_P = B1%U_NORMAL_S
         ELSE
            UN_P = B1%U_NORMAL
         ENDIF
         IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. UN_P>0._EB) THEN
            TMP_F_GAS = TMP(BC%IIG,BC%JJG,BC%KKG)
         ELSE
            TMP_F_GAS = B1%TMP_F
         ENDIF
         CALL GET_SENSIBLE_ENTHALPY_Z(N,TMP_F_GAS,H_S)
         SELECT CASE(BC%IOR)
            CASE( 1)
               DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) = DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) - &
                                                         R(BC%IIG-1)*RHO_D_DZDN*RDX(BC%IIG)*RRN(BC%IIG)
               DP(BC%IIG,BC%JJG,BC%KKG) = DP(BC%IIG,BC%JJG,BC%KKG) - &
                                          R(BC%IIG-1)*RHO_D_DZDN*H_S*RDX(BC%IIG)*RRN(BC%IIG)
            CASE(-1)
               DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) = DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) - &
                                                         R(BC%IIG)*RHO_D_DZDN*RDX(BC%IIG)*RRN(BC%IIG)
               DP(BC%IIG,BC%JJG,BC%KKG) = DP(BC%IIG,BC%JJG,BC%KKG) - &
                                          R(BC%IIG)*RHO_D_DZDN*H_S*RDX(BC%IIG)*RRN(BC%IIG)
            CASE( 2,-2)
               DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) = DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) - RHO_D_DZDN*RDY(BC%JJG)
               DP(BC%IIG,BC%JJG,BC%KKG)                = DP(BC%IIG,BC%JJG,BC%KKG)                - RHO_D_DZDN*H_S*RDY(BC%JJG)
            CASE( 3,-3)
               DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) = DEL_RHO_D_DEL_Z(BC%IIG,BC%JJG,BC%KKG,N) - RHO_D_DZDN*RDZ(BC%KKG)
               DP(BC%IIG,BC%JJG,BC%KKG)                = DP(BC%IIG,BC%JJG,BC%KKG)                - RHO_D_DZDN*H_S*RDZ(BC%KKG)
         END SELECT
      ENDDO WALL_LOOP_THIN
      !$OMP END SINGLE

      !$OMP END PARALLEL

   ENDDO SPECIES_LOOP

   ENDIF ! DIVG_USE_ZSLAB_FUSION

ENDIF SPECIES_GT_1_IF

! Compute specific heat CP, R_H_G=1/(CP*T), thermal conductivity KP (including turbulent KP),
! and thermal Von Neumann diffusivity D_Z_MAX in a single fused OpenMP pass with stack fast-path.

KDTDX => WORK1
KDTDY => WORK2
KDTDZ => WORK3
KP    => WORK4
IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
   CP => WORK5
   R_H_G => WORK9
ENDIF
GPU_THERM_IF: IF (.NOT. GPU_DIVG_DONE .AND. .NOT. OMP_DIVG_DONE) THEN
USE_ZZ_HEAP = (N_TRACKED_SPECIES > N_SPEC_STK)

K_DNS_OR_LES: IF (SIM_MODE==DNS_MODE .OR. SIM_MODE==LES_MODE) THEN

   !$OMP PARALLEL PRIVATE(I,J,K,ZZ_STK,ZZ_GET) IF(IBAR*JBAR*KBAR>=16384)
   IF (USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))
   IF (.NOT.USE_ZZ_HEAP) THEN
      !$OMP DO SCHEDULE(STATIC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               ZZ_STK(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
               IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
                  CALL GET_SPECIFIC_HEAT(ZZ_STK(1:N_TRACKED_SPECIES),CP(I,J,K),TMP(I,J,K))
                  R_H_G(I,J,K) = 1._EB/(CP(I,J,K)*TMP(I,J,K))
               ENDIF
               IF (CELL(CELL_INDEX(I,J,K))%SOLID) THEN
                  KP(I,J,K) = 0._EB
               ELSE
                  CALL GET_CONDUCTIVITY(ZZ_STK(1:N_TRACKED_SPECIES),KP(I,J,K),TMP(I,J,K))
               ENDIF
               IF (SIM_MODE==LES_MODE .AND. .NOT.TENSOR_DIFFUSIVITY) THEN
                  IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
                     KP(I,J,K) = KP(I,J,K) + MAX(0._EB,(MU(I,J,K)-MU_DNS(I,J,K)))*CP(I,J,K)*RPR_T
                  ELSE
                     KP(I,J,K) = KP(I,J,K) + MAX(0._EB,(MU(I,J,K)-MU_DNS(I,J,K)))*CPOPR
                  ENDIF
               ENDIF
               IF (CHECK_VN .AND. .NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
                  D_Z_MAX(I,J,K) = MAX(D_Z_MAX(I,J,K),KP(I,J,K)/(CP(I,J,K)*RHOP(I,J,K)))
               ENDIF
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
   ELSE
      !$OMP DO SCHEDULE(STATIC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               ZZ_GET(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
               IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
                  CALL GET_SPECIFIC_HEAT(ZZ_GET,CP(I,J,K),TMP(I,J,K))
                  R_H_G(I,J,K) = 1._EB/(CP(I,J,K)*TMP(I,J,K))
               ENDIF
               IF (CELL(CELL_INDEX(I,J,K))%SOLID) THEN
                  KP(I,J,K) = 0._EB
               ELSE
                  CALL GET_CONDUCTIVITY(ZZ_GET,KP(I,J,K),TMP(I,J,K))
               ENDIF
               IF (SIM_MODE==LES_MODE .AND. .NOT.TENSOR_DIFFUSIVITY) THEN
                  IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
                     KP(I,J,K) = KP(I,J,K) + MAX(0._EB,(MU(I,J,K)-MU_DNS(I,J,K)))*CP(I,J,K)*RPR_T
                  ELSE
                     KP(I,J,K) = KP(I,J,K) + MAX(0._EB,(MU(I,J,K)-MU_DNS(I,J,K)))*CPOPR
                  ENDIF
               ENDIF
               IF (CHECK_VN .AND. .NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
                  D_Z_MAX(I,J,K) = MAX(D_Z_MAX(I,J,K),KP(I,J,K)/(CP(I,J,K)*RHOP(I,J,K)))
               ENDIF
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO
      DEALLOCATE(ZZ_GET)
   ENDIF
   !$OMP END PARALLEL

   ! Conductivity and specific heat in external boundary ghost cells

   IF (USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))
   BOUNDARY_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS
      WC => WALL(IW)
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      IF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) THEN
         IF (.NOT.USE_ZZ_HEAP) THEN
            ZZ_STK(1:N_TRACKED_SPECIES) = ZZP(BC%II,BC%JJ,BC%KK,1:N_TRACKED_SPECIES)
            CALL GET_CONDUCTIVITY(ZZ_STK(1:N_TRACKED_SPECIES),KP(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
            IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) &
               CALL GET_SPECIFIC_HEAT(ZZ_STK(1:N_TRACKED_SPECIES),CP(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
         ELSE
            ZZ_GET(1:N_TRACKED_SPECIES) = ZZP(BC%II,BC%JJ,BC%KK,1:N_TRACKED_SPECIES)
            CALL GET_CONDUCTIVITY(ZZ_GET,KP(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
            IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) CALL GET_SPECIFIC_HEAT(ZZ_GET,CP(BC%II,BC%JJ,BC%KK),TMP(BC%II,BC%JJ,BC%KK))
         ENDIF
         IF (SIM_MODE==LES_MODE .AND. .NOT.TENSOR_DIFFUSIVITY) THEN
            IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
               KP(BC%II,BC%JJ,BC%KK) = KP(BC%II,BC%JJ,BC%KK) + &
                  MAX(0._EB,(MU(BC%II,BC%JJ,BC%KK)-MU_DNS(BC%II,BC%JJ,BC%KK)))*CP(BC%II,BC%JJ,BC%KK)*RPR_T
            ELSE
               KP(BC%II,BC%JJ,BC%KK) = KP(BC%II,BC%JJ,BC%KK) + &
                  MAX(0._EB,(MU(BC%II,BC%JJ,BC%KK)-MU_DNS(BC%II,BC%JJ,BC%KK)))*CPOPR
            ENDIF
         ENDIF
      ELSE
         KP(BC%II,BC%JJ,BC%KK) = KP(BC%IIG,BC%JJG,BC%KKG)
         IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) CP(BC%II,BC%JJ,BC%KK) = CP(BC%IIG,BC%JJG,BC%KKG)
      ENDIF
   ENDDO BOUNDARY_LOOP
   IF (USE_ZZ_HEAP) DEALLOCATE(ZZ_GET)

ELSE K_DNS_OR_LES

   ! normal VLES/SVLES mode
   !$OMP PARALLEL PRIVATE(I,J,K,ZZ_STK,ZZ_GET) IF(IBAR*JBAR*KBAR>=16384)
   IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO .AND. USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))
   !$OMP DO SCHEDULE(STATIC)
   DO K=0,KBP1
      DO J=0,JBP1
         DO I=0,IBP1
            KP(I,J,K) = MU(I,J,K)*CPOPR
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO
   IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN
      IF (.NOT.USE_ZZ_HEAP) THEN
         !$OMP DO SCHEDULE(STATIC)
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  ZZ_STK(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
                  CALL GET_SPECIFIC_HEAT(ZZ_STK(1:N_TRACKED_SPECIES),CP(I,J,K),TMP(I,J,K))
                  R_H_G(I,J,K) = 1._EB/(CP(I,J,K)*TMP(I,J,K))
                  IF (CHECK_VN) D_Z_MAX(I,J,K) = MAX(D_Z_MAX(I,J,K),KP(I,J,K)/(CP(I,J,K)*RHOP(I,J,K)))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO
      ELSE
         !$OMP DO SCHEDULE(STATIC)
         DO K=1,KBAR
            DO J=1,JBAR
               DO I=1,IBAR
                  ZZ_GET(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
                  CALL GET_SPECIFIC_HEAT(ZZ_GET,CP(I,J,K),TMP(I,J,K))
                  R_H_G(I,J,K) = 1._EB/(CP(I,J,K)*TMP(I,J,K))
                  IF (CHECK_VN) D_Z_MAX(I,J,K) = MAX(D_Z_MAX(I,J,K),KP(I,J,K)/(CP(I,J,K)*RHOP(I,J,K)))
               ENDDO
            ENDDO
         ENDDO
         !$OMP END DO
         DEALLOCATE(ZZ_GET)
      ENDIF
   ENDIF
   !$OMP END PARALLEL

ENDIF K_DNS_OR_LES

! Compute k*dT/dx, etc

IF (.NOT.TENSOR_DIFFUSIVITY .AND. .NOT.CYLINDRICAL .AND. .NOT.CC_IBM .AND. DIVG_USE_ZSLAB_FUSION()) THEN

   CALL DIVG_THERM_CONDUCTION_ZSLAB(M_CUR)

ELSE

!$OMP PARALLEL DO PRIVATE(DTDX, DTDY, DTDZ) SCHEDULE(STATIC)
DO K=0,KBAR
   DO J=0,JBAR
      DO I=0,IBAR
         DTDX = (TMP(I+1,J,K)-TMP(I,J,K))*RDXN(I)
         KDTDX(I,J,K) = .5_EB*(KP(I+1,J,K)+KP(I,J,K))*DTDX
         DTDY = (TMP(I,J+1,K)-TMP(I,J,K))*RDYN(J)
         KDTDY(I,J,K) = .5_EB*(KP(I,J+1,K)+KP(I,J,K))*DTDY
         DTDZ = (TMP(I,J,K+1)-TMP(I,J,K))*RDZN(K)
         KDTDZ(I,J,K) = .5_EB*(KP(I,J,K+1)+KP(I,J,K))*DTDZ
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

! If tensor diffusivity, add turbulent thermal scalar flux to k*dT/dx, etc

IF (TENSOR_DIFFUSIVITY) CALL TENSOR_DIFFUSIVITY_MODEL(NM)

ENDIF ! Z-slab thermal conduction

ENDIF GPU_THERM_IF

IF (GPU_DIVG_DONE .OR. TENSOR_DIFFUSIVITY .OR. CYLINDRICAL .OR. CC_IBM .OR. .NOT.DIVG_USE_ZSLAB_FUSION()) THEN

! Correct thermal gradient (k dT/dn) at boundaries

CORRECTION_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE CORRECTION_LOOP
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   IF (WC%BOUNDARY_TYPE==OPEN_BOUNDARY) THEN
      B1%K_G = 0.5_EB*(KP(BC%IIG,BC%JJG,BC%KKG)+KP(BC%II,BC%JJ,BC%KK))
      ! Report the same diffusive heat flux used by the gas-phase energy equation.
      SELECT CASE(BC%IOR)
         CASE( 1); B1%Q_CON_F =  KDTDX(BC%II  ,BC%JJ  ,BC%KK  )
         CASE(-1); B1%Q_CON_F = -KDTDX(BC%II-1,BC%JJ  ,BC%KK  )
         CASE( 2); B1%Q_CON_F =  KDTDY(BC%II  ,BC%JJ  ,BC%KK  )
         CASE(-2); B1%Q_CON_F = -KDTDY(BC%II  ,BC%JJ-1,BC%KK  )
         CASE( 3); B1%Q_CON_F =  KDTDZ(BC%II  ,BC%JJ  ,BC%KK  )
         CASE(-3); B1%Q_CON_F = -KDTDZ(BC%II  ,BC%JJ  ,BC%KK-1)
      END SELECT
      CYCLE CORRECTION_LOOP
   ELSE
      B1%K_G = KP(BC%IIG,BC%JJG,BC%KKG)
   ENDIF
   ! Q_LEAK accounts for enthalpy moving through leakage paths
   DP(BC%IIG,BC%JJG,BC%KKG) = DP(BC%IIG,BC%JJG,BC%KKG) - ( B1%AREA_ADJUST*B1%Q_CON_F*B1%RDN - B1%Q_LEAK )
   IF (ANY_SUBGRID_STORAGE_SURF .AND. WC%B2_INDEX>0) THEN
      IF (BOUNDARY_PROP2(WC%B2_INDEX)%Q_SGS_FLAME > TWENTY_EPSILON_EB) &
         DP(BC%IIG,BC%JJG,BC%KKG) = DP(BC%IIG,BC%JJG,BC%KKG) - &
                                    B1%AREA_ADJUST*BOUNDARY_PROP2(WC%B2_INDEX)%Q_SGS_FLAME*B1%RDN
   ENDIF
   IF (WC%THIN .AND. BC%IOR<0) CYCLE CORRECTION_LOOP  ! Avoid OpenMP race condition by processing on one side of thin OBST
   SELECT CASE(BC%IOR)
      CASE( 1) ; KDTDX(BC%II  ,BC%JJ  ,BC%KK  ) = 0._EB
      CASE(-1) ; KDTDX(BC%II-1,BC%JJ  ,BC%KK  ) = 0._EB
      CASE( 2) ; KDTDY(BC%II  ,BC%JJ  ,BC%KK  ) = 0._EB
      CASE(-2) ; KDTDY(BC%II  ,BC%JJ-1,BC%KK  ) = 0._EB
      CASE( 3) ; KDTDZ(BC%II  ,BC%JJ  ,BC%KK  ) = 0._EB
      CASE(-3) ; KDTDZ(BC%II  ,BC%JJ  ,BC%KK-1) = 0._EB
   END SELECT
ENDDO CORRECTION_LOOP

! Compute (q + del dot k del T) and add to the divergence

CYLINDER3: SELECT CASE(CYLINDRICAL)
CASE(.FALSE.) CYLINDER3   ! 3D or 2D Cartesian
   OMP_HEAT_DONE = .FALSE.
   IF (OMP_DIVG_DONE) CALL OMP_GPU_DIVERGENCE_HEAT_ACCUM(NM, PREDICTOR, OMP_HEAT_DONE)
   IF (.NOT. OMP_HEAT_DONE) THEN
      !$OMP PARALLEL DO PRIVATE(DELKDELT) SCHEDULE(STATIC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               DELKDELT = (KDTDX(I,J,K)-KDTDX(I-1,J,K))*RDX(I) + &
                          (KDTDY(I,J,K)-KDTDY(I,J-1,K))*RDY(J) + &
                          (KDTDZ(I,J,K)-KDTDZ(I,J,K-1))*RDZ(K)
               DP(I,J,K) = DP(I,J,K) + DELKDELT + Q(I,J,K) + QR(I,J,K)
            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO
   ENDIF
CASE(.TRUE.) CYLINDER3   ! 2D Cylindrical
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            DELKDELT = &
                 (R(I)*KDTDX(I,J,K)-R(I-1)*KDTDX(I-1,J,K))*RDX(I)*RRN(I) + &
                 (KDTDZ(I,J,K)-            KDTDZ(I,J,K-1))*RDZ(K)
            DP(I,J,K) = DP(I,J,K) + DELKDELT + Q(I,J,K) + QR(I,J,K)
         ENDDO
      ENDDO
   ENDDO
END SELECT CYLINDER3

ENDIF ! Unfused thermal conduction

! Compute U_DOT_DEL_RHO_H_S and add to other enthalpy equation source terms
! Constant gamma makes rho*h_s uniform only when the background pressure is uniform (no stratification).

CONST_GAMMA_IF_1: IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO .OR. STRATIFICATION) THEN

   CALL ENTHALPY_ADVECTION_NEW(NM,GPU_DIVG_DONE,DP) ! Compute u dot grad rho h_s and subtract directly from DP

ENDIF CONST_GAMMA_IF_1

! Compute RTRM = 1/(rho*c_p*T) and multiply it by divergence terms already summed up

IF (CONSTANT_SPECIFIC_HEAT_RATIO) THEN

   !$OMP PARALLEL DO PRIVATE(IPZ) SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IPZ = PRESSURE_ZONE(I,J,K)
            RTRM(I,J,K) = GM1OG*R_PBAR(K,IPZ)
            DP(I,J,K)   = RTRM(I,J,K)*DP(I,J,K)
        ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

ELSE

   !$OMP PARALLEL DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            RTRM(I,J,K) = R_H_G(I,J,K)/RHOP(I,J,K)
            DP(I,J,K) = RTRM(I,J,K)*DP(I,J,K)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

ENDIF

! Compute (1/rho) * Sum( (Wbar/W_alpha-h_s,alpha/cp*T) (del dot rho*D del Z_n - u dot del rho*Z_n)
! For constant gamma, Wbar/W_alpha-h_s,alpha/(cp*T) is zero even with stratification.

CONST_GAMMA_IF_2: IF (.NOT.CONSTANT_SPECIFIC_HEAT_RATIO) THEN

   GPU_SPEC_ADV_DONE = GPU_DIVG_DONE .AND. APPLE_DIVG_FETCH_SPECIES_ADV_DP(NM, WORK7)

   IF (GPU_SPEC_ADV_DONE) THEN

      ! Fused GPU interior species advection DP (WORK7) + diffusive DEL_RHO_D_DEL_Z term in one 3D pass
      !$OMP PARALLEL DO PRIVATE(I,J,K,N,SM,ITMP,FRAC_T,H_S,DP_LOC,RHO_G,RSUM_G,RHG_G) SCHEDULE(STATIC)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
               ITMP   = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP(I,J,K))))
               FRAC_T = TMP(I,J,K) - REAL(ITMP,EB)
               RHO_G  = RHOP(I,J,K)
               RSUM_G = RSUM(I,J,K)
               RHG_G  = R_H_G(I,J,K)
               DP_LOC = WORK7(I,J,K)
               DO N=1,N_TRACKED_SPECIES
                  SM => SPECIES_MIXTURE(N)
                  H_S = H_SENS_Z(ITMP,N) + FRAC_T*(H_SENS_Z(ITMP+1,N)-H_SENS_Z(ITMP,N))
                  DP_LOC = DP_LOC + (SM%RCON/RSUM_G - H_S*RHG_G)*DEL_RHO_D_DEL_Z(I,J,K,N)/RHO_G
               ENDDO
               DP(I,J,K) = DP(I,J,K) + DP_LOC
            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO

      ! Add boundary wall-face species advection contribution directly to DP(IIG,JJG,KKG)
      WALL_LOOP_SA: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_SA
         BC => BOUNDARY_COORD(WC%BC_INDEX)
         IIG = BC%IIG; JJG = BC%JJG; KKG = BC%KKG
         IF (CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) CYCLE WALL_LOOP_SA
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         SELECT CASE(WC%BOUNDARY_TYPE)
            CASE DEFAULT
               SELECT CASE(BC%IOR)
                  CASE( 1); UN = UU(BC%II  ,BC%JJ  ,BC%KK  )
                  CASE(-1); UN = UU(BC%II-1,BC%JJ  ,BC%KK  )
                  CASE( 2); UN = VV(BC%II  ,BC%JJ  ,BC%KK  )
                  CASE(-2); UN = VV(BC%II  ,BC%JJ-1,BC%KK  )
                  CASE( 3); UN = WW(BC%II  ,BC%JJ  ,BC%KK  )
                  CASE(-3); UN = WW(BC%II  ,BC%JJ  ,BC%KK-1)
               END SELECT
            CASE(SOLID_BOUNDARY)
               IF (PREDICTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL_S
               IF (CORRECTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL
            CASE(INTERPOLATED_BOUNDARY)
               UN = UVW_SAVE(IW)
         END SELECT
         IF (UN == 0._EB) CYCLE WALL_LOOP_SA
         ITMP   = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP(IIG,JJG,KKG))))
         FRAC_T = TMP(IIG,JJG,KKG) - REAL(ITMP,EB)
         RHO_G  = RHOP(IIG,JJG,KKG)
         RSUM_G = RSUM(IIG,JJG,KKG)
         RHG_G  = R_H_G(IIG,JJG,KKG)
         DP_LOC = 0._EB
         DO N=1,N_TRACKED_SPECIES
            SM => SPECIES_MIXTURE(N)
            H_S = H_SENS_Z(ITMP,N) + FRAC_T*(H_SENS_Z(ITMP+1,N)-H_SENS_Z(ITMP,N))
            DU  = (B1%RHO_F*B1%ZZ_F(N) - RHO_G*ZZP(IIG,JJG,KKG,N))*UN
            DP_LOC = DP_LOC + (SM%RCON/RSUM_G - H_S*RHG_G)*DU
         ENDDO
         DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) + SIGN(1._EB,REAL(BC%IOR,EB))*B1%RDN*DP_LOC/RHO_G
      ENDDO WALL_LOOP_SA

   ELSEIF (DIVG_CAN_USE_ADV_ZSLAB()) THEN

      CALL DIVG_SPECIES_ADV_ZSLAB(NM,M_CUR)

   ELSE

      CALL SPECIES_ADVECTION_PART_1_NEW ! Compute and store face values of (rho Z_n)

      U_DOT_DEL_RHO_Z => WORK7
      !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               U_DOT_DEL_RHO_Z(I,J,K) = 0._EB
            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO

      DO N=1,N_TRACKED_SPECIES
         CALL SPECIES_ADVECTION_PART_2(N,DP,R_H_G,U_DOT_DEL_RHO_Z) ! Fused u dot grad rho Z_n + DP update
      ENDDO

   ENDIF

ENDIF CONST_GAMMA_IF_2

! Add contribution of reactions

IF (N_REACTIONS > 0 .OR. N_LP_ARRAY_INDICES>0 .OR. ANY(SPECIES_MIXTURE%DEPOSITING) .OR. &
    ANY(SPECIES_MIXTURE%CONDENSATION_SMIX_INDEX>0)) THEN
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            DP(I,J,K) = DP(I,J,K) + D_SOURCE(I,J,K)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

! Atmospheric stratification term

IF (STRATIFICATION) THEN
   !$OMP PARALLEL DO SCHEDULE(STATIC)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            DP(I,J,K) = DP(I,J,K) + RTRM(I,J,K)*0.5_EB*(WW(I,J,K)+WW(I,J,K-1))*RHO_0(K)*GVEC(3)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

! Manufactured solution

MMS_IF: IF (PERIODIC_TEST==7) THEN
   IF (PREDICTOR) TT=T+DT
   IF (CORRECTOR) TT=T
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            ! this term is similar to D_REACTION from fire
            XHAT = XC(I) - UF_MMS*TT
            ZHAT = ZC(K) - WF_MMS*TT
            DO N=1,N_TRACKED_SPECIES
               SM => SPECIES_MIXTURE(N)
               SELECT CASE(N)
                  CASE(1); Q_Z = -VD2D_MMS_Z_SRC(XHAT,ZHAT,TT)
                  CASE(2); Q_Z =  VD2D_MMS_Z_SRC(XHAT,ZHAT,TT)
               END SELECT
               CALL GET_SENSIBLE_ENTHALPY_Z(N,TMP(I,J,K),H_S)
               DP(I,J,K) = DP(I,J,K) + ( SM%RCON/RSUM(I,J,K) - H_S*R_H_G(I,J,K) )*Q_Z/RHOP(I,J,K)
            ENDDO
            ! debug
            !Q_Z = VD2D_MMS_Z_SRC(XHAT,ZHAT,TT)
            !DP(I,J,K) = (1._EB/RHO_1_MMS - 1._EB/RHO_0_MMS) * ( DEL_RHO_D_DEL_Z(I,J,K,2) + Q_Z )
         ENDDO
      ENDDO
   ENDDO
ENDIF MMS_IF

IF (CC_IBM) THEN
   T_USED(2)=T_USED(2)+CURRENT_TIME()-TNOW
   CALL CC_DIVERGENCE_PART_1(T,DT,NM)
   TNOW=CURRENT_TIME()
ENDIF

ENDIF FAST_FUSED_DIVG_IF

! Calculate pressure rise in each of the pressure zones by summing divergence expression over each zone

IF_PRESSURE_ZONES: IF (N_ZONE>0) THEN

   R_PFCT = 1._EB
   DO K=1,KBAR
      DO J=1,JBAR
         VC1 = DY(J)*DZ(K)
         DO I=1,IBAR
            IF (INTERPOLATED_MESH(I,J,K)>0) CYCLE
            IPZ = PRESSURE_ZONE(I,J,K)
            IF (IPZ<1) CYCLE
            IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            VC = DX(I)*RC(I)*VC1
            DSUM(IPZ) = DSUM(IPZ) + VC*DP(I,J,K)
            IF (CC_IBM) THEN
               R_PFCT = 1._EB
               IF (CCVAR(I,J,K,CC_CGSC) == CC_SOLID) THEN
                  CYCLE
               ELSEIF(CCVAR(I,J,K,CC_CGSC) == CC_CUTCFE) THEN
                  CALL ADD_CUTCELL_PSUM(I,J,K,PBAR_P(K,IPZ),PSUM(IPZ)); CYCLE
               ELSEIF(CCVAR(I,J,K,CC_UNKZ) > 0) THEN
                  CALL ADD_LINKEDCELL_PSUM(I,J,K,VC,PBAR_P(K,IPZ),RTRM(I,J,K),PSUM(IPZ)); CYCLE
               ENDIF
            ENDIF
            PSUM(IPZ) = PSUM(IPZ) + VC*(R_PBAR(K,IPZ)*R_PFCT-RTRM(I,J,K))
         ENDDO
      ENDDO
   ENDDO

   ! Calculate the volume flux to the boundary of the pressure zone (int u dot dA)

   WALL_LOOP4: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC => WALL(IW)
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      IF (INTERPOLATED_MESH(BC%IIG,BC%JJG,BC%KKG)>0) CYCLE
      B1 => BOUNDARY_PROP1(WC%B1_INDEX)
      IPZ = B1%PRESSURE_ZONE
      IF (IPZ<1) CYCLE WALL_LOOP4
      IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE WALL_LOOP4
      IF (PREDICTOR) USUM(IPZ) = USUM(IPZ) + B1%U_NORMAL_S*B1%AREA
      IF (CORRECTOR) USUM(IPZ) = USUM(IPZ) + B1%U_NORMAL  *B1%AREA
   ENDDO WALL_LOOP4


   CFACE_LOOP: DO ICF=INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
      CFA => CFACE(ICF)
      BC => BOUNDARY_COORD(CFA%BC_INDEX)
      B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
      IPZ = B1%PRESSURE_ZONE
      IF (IPZ<1) CYCLE CFACE_LOOP
      IF (PREDICTOR) USUM(IPZ) = USUM(IPZ) + B1%U_NORMAL_S*B1%AREA
      IF (CORRECTOR) USUM(IPZ) = USUM(IPZ) + B1%U_NORMAL  *B1%AREA
   ENDDO CFACE_LOOP


ENDIF IF_PRESSURE_ZONES

T_USED(2)=T_USED(2)+CURRENT_TIME()-TNOW

END SUBROUTINE DIVERGENCE_PART_1


SUBROUTINE ENTHALPY_ADVECTION_NEW(NM,GPU_DIVG_DONE,DP)

USE PHYSICAL_FUNCTIONS, ONLY: GET_SENSIBLE_ENTHALPY
USE MATH_FUNCTIONS, ONLY: GET_SCALAR_FACE_VALUE,SCALAR_FACE_VALUE
USE APPLE_GPU, ONLY: APPLE_DIVG_FETCH_ENTHALPY_DIV
INTEGER, INTENT(IN) :: NM
LOGICAL, INTENT(IN) :: GPU_DIVG_DONE
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: DP,FX_H_S,FY_H_S,FZ_H_S,RHO_H_S_P,U_DOT_DEL_RHO_H_S
INTEGER, PARAMETER :: N_SPEC_STK = 64
REAL(EB) :: UN,UN_P,TMP_F_GAS,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M,DU,H_S,H_S_G,TMP_G,FRAC_W,FRAC_G,RHO_H_S_F,ZZ_STK(N_SPEC_STK),Q_FAR
REAL(EB), ALLOCATABLE, DIMENSION(:) :: ZZ_GET
LOGICAL :: USE_ZZ_HEAP
REAL(EB), TARGET, DIMENSION(0:3,0:3,0:3) :: F_WORK
REAL(EB), TARGET, DIMENSION(-1:3,-1:3,-1:3) :: U_WORK,Z_WORK
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: F_TEMP,U_TEMP,Z_TEMP
INTEGER :: IC,I,J,K,IW,M,ITW,ITG
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

RHO_H_S_P=>WORK_PAD
FX_H_S=>WORK2
FY_H_S=>WORK3
FZ_H_S=>WORK4
U_DOT_DEL_RHO_H_S=>WORK6

! Zero-dispatch fetch of precomputed GPU interior enthalpy advection divergence
IF (GPU_DIVG_DONE .AND. APPLE_DIVG_FETCH_ENTHALPY_DIV(NM, U_DOT_DEL_RHO_H_S)) THEN
   WALL_LOOP_GPU: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC=>WALL(IW)
      IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_GPU
      BC => BOUNDARY_COORD(WC%BC_INDEX)
      B1 => BOUNDARY_PROP1(WC%B1_INDEX)
      SELECT CASE(WC%BOUNDARY_TYPE)
         CASE DEFAULT
            SELECT CASE(BC%IOR)
               CASE( 1); UN = UU(BC%II  ,BC%JJ  ,BC%KK  )
               CASE(-1); UN = UU(BC%II-1,BC%JJ  ,BC%KK  )
               CASE( 2); UN = VV(BC%II  ,BC%JJ  ,BC%KK  )
               CASE(-2); UN = VV(BC%II  ,BC%JJ-1,BC%KK  )
               CASE( 3); UN = WW(BC%II  ,BC%JJ  ,BC%KK  )
               CASE(-3); UN = WW(BC%II  ,BC%JJ  ,BC%KK-1)
            END SELECT
         CASE(SOLID_BOUNDARY)
            IF (PREDICTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL_S
            IF (CORRECTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL
         CASE(INTERPOLATED_BOUNDARY)
            UN = UVW_SAVE(IW)
      END SELECT
      IF (UN == 0._EB) CYCLE WALL_LOOP_GPU
      IF (PREDICTOR) THEN
         UN_P = B1%U_NORMAL_S
      ELSE
         UN_P = B1%U_NORMAL
      ENDIF
      TMP_G = TMP(BC%IIG,BC%JJG,BC%KKG)
      IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. UN_P>0._EB) THEN
         TMP_F_GAS = TMP_G
      ELSE
         TMP_F_GAS = B1%TMP_F
      ENDIF
      ITW = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP_F_GAS)))
      ITG = MAX(0, MIN(I_MAX_TEMP-1, INT(TMP_G)))
      FRAC_W = TMP_F_GAS - REAL(ITW,EB)
      FRAC_G = TMP_G     - REAL(ITG,EB)
      H_S   = 0._EB
      H_S_G = 0._EB
      DO M=1,N_TRACKED_SPECIES
         H_S   = H_S   + B1%ZZ_F(M)*(H_SENS_Z(ITW,M) + FRAC_W*(H_SENS_Z(ITW+1,M)-H_SENS_Z(ITW,M)))
         H_S_G = H_S_G + ZZP(BC%IIG,BC%JJG,BC%KKG,M)*(H_SENS_Z(ITG,M) + FRAC_G*(H_SENS_Z(ITG+1,M)-H_SENS_Z(ITG,M)))
      ENDDO
      DU = (B1%RHO_F*H_S - RHOP(BC%IIG,BC%JJG,BC%KKG)*H_S_G)*UN
      U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) - SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN
   ENDDO WALL_LOOP_GPU
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K) IF(IBAR*JBAR*KBAR>=16384)
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            DP(I,J,K) = DP(I,J,K) - U_DOT_DEL_RHO_H_S(I,J,K)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
   RETURN
ENDIF

IF (.NOT.GPU_DIVG_DONE .AND. DIVG_CAN_USE_ADV_ZSLAB()) THEN
   CALL DIVG_ENTHALPY_ADV_ZSLAB(NM,MESHES(NM))
   RETURN
ENDIF

USE_ZZ_HEAP = (N_TRACKED_SPECIES > N_SPEC_STK)

! Compute and store rho*h_s and zero interior boundary-accumulation buffer in parallel

!$OMP PARALLEL PRIVATE(I,J,K,ZZ_STK,ZZ_GET,H_S) IF(IBAR*JBAR*KBAR>=16384)
IF (USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))
IF (.NOT.USE_ZZ_HEAP) THEN
   !$OMP DO SCHEDULE(STATIC)
   DO K=-1,KBP1+1
      DO J=-1,JBP1+1
         DO I=-1,IBP1+1
            ZZ_STK(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
            CALL GET_SENSIBLE_ENTHALPY(ZZ_STK(1:N_TRACKED_SPECIES),H_S,TMP(I,J,K))
            RHO_H_S_P(I,J,K) = RHOP(I,J,K)*H_S
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
ELSE
   !$OMP DO SCHEDULE(STATIC)
   DO K=-1,KBP1+1
      DO J=-1,JBP1+1
         DO I=-1,IBP1+1
            ZZ_GET(1:N_TRACKED_SPECIES) = ZZP(I,J,K,1:N_TRACKED_SPECIES)
            CALL GET_SENSIBLE_ENTHALPY(ZZ_GET,H_S,TMP(I,J,K))
            RHO_H_S_P(I,J,K) = RHOP(I,J,K)*H_S
         ENDDO
      ENDDO
   ENDDO
   !$OMP END DO NOWAIT
   DEALLOCATE(ZZ_GET)
ENDIF
!$OMP DO SCHEDULE(STATIC)
DO K=1,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         U_DOT_DEL_RHO_H_S(I,J,K) = 0._EB
      ENDDO
   ENDDO
ENDDO
!$OMP END DO NOWAIT
!$OMP END PARALLEL

! Compute scalar face values

CALL GET_SCALAR_FACE_VALUE(UU,RHO_H_S_P,FX_H_S,0,IBAR,1,JBAR,1,KBAR,1,I_FLUX_LIMITER)
CALL GET_SCALAR_FACE_VALUE(VV,RHO_H_S_P,FY_H_S,1,IBAR,0,JBAR,1,KBAR,2,I_FLUX_LIMITER)
CALL GET_SCALAR_FACE_VALUE(WW,RHO_H_S_P,FZ_H_S,1,IBAR,1,JBAR,0,KBAR,3,I_FLUX_LIMITER)

IF (USE_ZZ_HEAP) ALLOCATE(ZZ_GET(1:N_TRACKED_SPECIES))

WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS

   WC=>WALL(IW)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)

   ! A mesh interface takes the face value of an interior face and this mesh's own normal velocity. The boundary
   ! enthalpy and the off-wall flux below do not apply there.

   IF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) THEN
      SELECT CASE(BC%IOR)
         CASE( 1); RHO_H_S_F = FX_H_S(BC%II  ,BC%JJ  ,BC%KK  )
         CASE(-1); RHO_H_S_F = FX_H_S(BC%II-1,BC%JJ  ,BC%KK  )
         CASE( 2); RHO_H_S_F = FY_H_S(BC%II  ,BC%JJ  ,BC%KK  )
         CASE(-2); RHO_H_S_F = FY_H_S(BC%II  ,BC%JJ-1,BC%KK  )
         CASE( 3); RHO_H_S_F = FZ_H_S(BC%II  ,BC%JJ  ,BC%KK  )
         CASE(-3); RHO_H_S_F = FZ_H_S(BC%II  ,BC%JJ  ,BC%KK-1)
      END SELECT
      DU = (RHO_H_S_F - RHO_H_S_P(BC%IIG,BC%JJG,BC%KKG))*UVW_SAVE(IW)
      IF (CYLINDRICAL .AND. ABS(BC%IOR)==1) THEN
         IF (BC%IOR==1) THEN
            U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) - &
                                                      DU*R(BC%IIG-1)*RRN(BC%IIG)*B1%RDN
         ELSE
            U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) + &
                                                      DU*R(BC%IIG)*RRN(BC%IIG)*B1%RDN
         ENDIF
      ELSE
         U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) - &
                                                   SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN
      ENDIF
      CYCLE WALL_LOOP
   ENDIF

   ! Calculate the sensible enthalpy at the boundary. If the boundary is solid
   ! and the gas is flowing out, use the gas temperature for the calculation.

   IF (PREDICTOR) THEN
      UN_P = B1%U_NORMAL_S
   ELSE
      UN_P = B1%U_NORMAL
   ENDIF
   IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. UN_P>0._EB) THEN
      TMP_F_GAS = TMP(BC%IIG,BC%JJG,BC%KKG)
   ELSE
      TMP_F_GAS = B1%TMP_F
   ENDIF

   IF (.NOT.USE_ZZ_HEAP) THEN
      ZZ_STK(1:N_TRACKED_SPECIES) = B1%ZZ_F(1:N_TRACKED_SPECIES)
      CALL GET_SENSIBLE_ENTHALPY(ZZ_STK(1:N_TRACKED_SPECIES),H_S,TMP_F_GAS)
   ELSE
      ZZ_GET(1:N_TRACKED_SPECIES) = B1%ZZ_F(1:N_TRACKED_SPECIES)
      CALL GET_SENSIBLE_ENTHALPY(ZZ_GET,H_S,TMP_F_GAS)
   ENDIF

   ! overwrite first off-wall advective flux if flow is away from the wall and if the face is not also a wall cell

   IF (WC%BOUNDARY_TYPE/=OPEN_BOUNDARY) THEN

      U_TEMP => U_WORK
      F_TEMP => F_WORK
      Z_TEMP => Z_WORK
      OFF_WALL_SELECT_1: SELECT CASE(BC%IOR)
         CASE( 1) OFF_WALL_SELECT_1
            !      ghost          FX/UU(II+1)
            ! ///   II   ///  II+1  |  II+2  | ...
            !                       ^ WALL_INDEX(II+1,+1)
            IF (.NOT.(CELL(CELL_INDEX(BC%II+1,BC%JJ,BC%KK))%WALL_INDEX(+1)>0)) THEN
               IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
                  IF (BC%II+2>IBAR .OR. IS_CLOSED_WALL_FACE(BC%II+2,BC%JJ,BC%KK,+1)) THEN
                     Q_FAR = RHO_H_S_P(BC%II+2,BC%JJ,BC%KK)
                  ELSE
                     Q_FAR = RHO_H_S_P(BC%II+3,BC%JJ,BC%KK)
                  ENDIF
                  IF (UU(BC%II+1,BC%JJ,BC%KK)>0._EB) THEN
                     FX_H_S(BC%II+1,BC%JJ,BC%KK) = SCALAR_FACE_VALUE( &
                        RHO_H_S_P(BC%II+1,BC%JJ,BC%KK),RHO_H_S_P(BC%II+1,BC%JJ,BC%KK), &
                        RHO_H_S_P(BC%II+2,BC%JJ,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                  ELSEIF (UU(BC%II+1,BC%JJ,BC%KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II+2,BC%JJ,BC%KK,+1)) THEN
                     FX_H_S(BC%II+1,BC%JJ,BC%KK) = SCALAR_FACE_VALUE( &
                        Q_FAR,RHO_H_S_P(BC%II+2,BC%JJ,BC%KK), &
                        RHO_H_S_P(BC%II+1,BC%JJ,BC%KK),RHO_H_S_P(BC%II+1,BC%JJ,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                  ENDIF
               ELSEIF (I_FLUX_LIMITER/=FOURTH_ORDER_PLUME_LIMITER .AND. UU(BC%II+1,BC%JJ,BC%KK)>0._EB) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_H_S_P(BC%II+1,BC%JJ,BC%KK),RHO_H_S_P(BC%II+1:BC%II+3,BC%JJ,BC%KK)/)
                  U_TEMP(1,1,1) = UU(BC%II+1,BC%JJ,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX_H_S(BC%II+1,BC%JJ,BC%KK) = F_TEMP(1,1,1)
               ENDIF
            ENDIF
         CASE(-1) OFF_WALL_SELECT_1
            !            FX/UU(II-2)     ghost
            ! ... |  II-2  |  II-1  ///   II   ///
            !              ^ WALL_INDEX(II-1,-1)
            IF (.NOT.(CELL(CELL_INDEX(BC%II-1,BC%JJ,BC%KK))%WALL_INDEX(-1)>0)) THEN
               IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
                  IF (BC%II-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II-2,BC%JJ,BC%KK,-1)) THEN
                     Q_FAR = RHO_H_S_P(BC%II-2,BC%JJ,BC%KK)
                  ELSE
                     Q_FAR = RHO_H_S_P(BC%II-3,BC%JJ,BC%KK)
                  ENDIF
                  IF (UU(BC%II-2,BC%JJ,BC%KK)<0._EB) THEN
                     FX_H_S(BC%II-2,BC%JJ,BC%KK) = SCALAR_FACE_VALUE( &
                        RHO_H_S_P(BC%II-1,BC%JJ,BC%KK),RHO_H_S_P(BC%II-1,BC%JJ,BC%KK), &
                        RHO_H_S_P(BC%II-2,BC%JJ,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                  ELSEIF (UU(BC%II-2,BC%JJ,BC%KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II-2,BC%JJ,BC%KK,-1)) THEN
                     FX_H_S(BC%II-2,BC%JJ,BC%KK) = SCALAR_FACE_VALUE( &
                        Q_FAR,RHO_H_S_P(BC%II-2,BC%JJ,BC%KK), &
                        RHO_H_S_P(BC%II-1,BC%JJ,BC%KK),RHO_H_S_P(BC%II-1,BC%JJ,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                  ENDIF
               ELSEIF (I_FLUX_LIMITER/=FOURTH_ORDER_PLUME_LIMITER .AND. UU(BC%II-2,BC%JJ,BC%KK)<0._EB) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_H_S_P(BC%II-3:BC%II-1,BC%JJ,BC%KK),RHO_H_S_P(BC%II-1,BC%JJ,BC%KK)/)
                  U_TEMP(1,1,1) = UU(BC%II-2,BC%JJ,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX_H_S(BC%II-2,BC%JJ,BC%KK) = F_TEMP(1,1,1)
               ENDIF
            ENDIF
         CASE( 2) OFF_WALL_SELECT_1
            IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ+1,BC%KK))%WALL_INDEX(+2)>0)) THEN
               IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
                  IF (BC%JJ+2>JBAR .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ+2,BC%KK,+2)) THEN
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ+2,BC%KK)
                  ELSE
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ+3,BC%KK)
                  ENDIF
                  IF (VV(BC%II,BC%JJ+1,BC%KK)>0._EB) THEN
                     FY_H_S(BC%II,BC%JJ+1,BC%KK) = SCALAR_FACE_VALUE( &
                        RHO_H_S_P(BC%II,BC%JJ+1,BC%KK),RHO_H_S_P(BC%II,BC%JJ+1,BC%KK), &
                        RHO_H_S_P(BC%II,BC%JJ+2,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                  ELSEIF (VV(BC%II,BC%JJ+1,BC%KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ+2,BC%KK,+2)) THEN
                     FY_H_S(BC%II,BC%JJ+1,BC%KK) = SCALAR_FACE_VALUE( &
                        Q_FAR,RHO_H_S_P(BC%II,BC%JJ+2,BC%KK), &
                        RHO_H_S_P(BC%II,BC%JJ+1,BC%KK),RHO_H_S_P(BC%II,BC%JJ+1,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                  ENDIF
               ELSEIF (I_FLUX_LIMITER/=FOURTH_ORDER_PLUME_LIMITER .AND. VV(BC%II,BC%JJ+1,BC%KK)>0._EB) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_H_S_P(BC%II,BC%JJ+1,BC%KK),RHO_H_S_P(BC%II,BC%JJ+1:BC%JJ+3,BC%KK)/)
                  U_TEMP(1,1,1) = VV(BC%II,BC%JJ+1,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY_H_S(BC%II,BC%JJ+1,BC%KK) = F_TEMP(1,1,1)
               ENDIF
            ENDIF
         CASE(-2) OFF_WALL_SELECT_1
            IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ-1,BC%KK))%WALL_INDEX(-2)>0)) THEN
               IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
                  IF (BC%JJ-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ-2,BC%KK,-2)) THEN
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ-2,BC%KK)
                  ELSE
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ-3,BC%KK)
                  ENDIF
                  IF (VV(BC%II,BC%JJ-2,BC%KK)<0._EB) THEN
                     FY_H_S(BC%II,BC%JJ-2,BC%KK) = SCALAR_FACE_VALUE( &
                        RHO_H_S_P(BC%II,BC%JJ-1,BC%KK),RHO_H_S_P(BC%II,BC%JJ-1,BC%KK), &
                        RHO_H_S_P(BC%II,BC%JJ-2,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                  ELSEIF (VV(BC%II,BC%JJ-2,BC%KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ-2,BC%KK,-2)) THEN
                     FY_H_S(BC%II,BC%JJ-2,BC%KK) = SCALAR_FACE_VALUE( &
                        Q_FAR,RHO_H_S_P(BC%II,BC%JJ-2,BC%KK), &
                        RHO_H_S_P(BC%II,BC%JJ-1,BC%KK),RHO_H_S_P(BC%II,BC%JJ-1,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                  ENDIF
               ELSEIF (I_FLUX_LIMITER/=FOURTH_ORDER_PLUME_LIMITER .AND. VV(BC%II,BC%JJ-2,BC%KK)<0._EB) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_H_S_P(BC%II,BC%JJ-3:BC%JJ-1,BC%KK),RHO_H_S_P(BC%II,BC%JJ-1,BC%KK)/)
                  U_TEMP(1,1,1) = VV(BC%II,BC%JJ-2,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY_H_S(BC%II,BC%JJ-2,BC%KK) = F_TEMP(1,1,1)
               ENDIF
            ENDIF
         CASE( 3) OFF_WALL_SELECT_1
            IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK+1))%WALL_INDEX(+3)>0)) THEN
               IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
                  IF (BC%KK+2>KBAR .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK+2,+3)) THEN
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ,BC%KK+2)
                  ELSE
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ,BC%KK+3)
                  ENDIF
                  IF (WW(BC%II,BC%JJ,BC%KK+1)>0._EB) THEN
                     FZ_H_S(BC%II,BC%JJ,BC%KK+1) = SCALAR_FACE_VALUE( &
                        RHO_H_S_P(BC%II,BC%JJ,BC%KK+1),RHO_H_S_P(BC%II,BC%JJ,BC%KK+1), &
                        RHO_H_S_P(BC%II,BC%JJ,BC%KK+2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                  ELSEIF (WW(BC%II,BC%JJ,BC%KK+1)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK+2,+3)) THEN
                     FZ_H_S(BC%II,BC%JJ,BC%KK+1) = SCALAR_FACE_VALUE( &
                        Q_FAR,RHO_H_S_P(BC%II,BC%JJ,BC%KK+2), &
                        RHO_H_S_P(BC%II,BC%JJ,BC%KK+1),RHO_H_S_P(BC%II,BC%JJ,BC%KK+1),FOURTH_ORDER_PLUME_LIMITER)
                  ENDIF
               ELSEIF (I_FLUX_LIMITER/=FOURTH_ORDER_PLUME_LIMITER .AND. WW(BC%II,BC%JJ,BC%KK+1)>0._EB) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_H_S_P(BC%II,BC%JJ,BC%KK+1),RHO_H_S_P(BC%II,BC%JJ,BC%KK+1:BC%KK+3)/)
                  U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK+1)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ_H_S(BC%II,BC%JJ,BC%KK+1) = F_TEMP(1,1,1)
               ENDIF
            ENDIF
         CASE(-3) OFF_WALL_SELECT_1
            IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK-1))%WALL_INDEX(-3)>0)) THEN
               IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) THEN
                  IF (BC%KK-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK-2,-3)) THEN
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ,BC%KK-2)
                  ELSE
                     Q_FAR = RHO_H_S_P(BC%II,BC%JJ,BC%KK-3)
                  ENDIF
                  IF (WW(BC%II,BC%JJ,BC%KK-2)<0._EB) THEN
                     FZ_H_S(BC%II,BC%JJ,BC%KK-2) = SCALAR_FACE_VALUE( &
                        RHO_H_S_P(BC%II,BC%JJ,BC%KK-1),RHO_H_S_P(BC%II,BC%JJ,BC%KK-1), &
                        RHO_H_S_P(BC%II,BC%JJ,BC%KK-2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                  ELSEIF (WW(BC%II,BC%JJ,BC%KK-2)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK-2,-3)) THEN
                     FZ_H_S(BC%II,BC%JJ,BC%KK-2) = SCALAR_FACE_VALUE( &
                        Q_FAR,RHO_H_S_P(BC%II,BC%JJ,BC%KK-2), &
                        RHO_H_S_P(BC%II,BC%JJ,BC%KK-1),RHO_H_S_P(BC%II,BC%JJ,BC%KK-1),FOURTH_ORDER_PLUME_LIMITER)
                  ENDIF
               ELSEIF (I_FLUX_LIMITER/=FOURTH_ORDER_PLUME_LIMITER .AND. WW(BC%II,BC%JJ,BC%KK-2)<0._EB) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_H_S_P(BC%II,BC%JJ,BC%KK-3:BC%KK-1),RHO_H_S_P(BC%II,BC%JJ,BC%KK-1)/)
                  U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK-2)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ_H_S(BC%II,BC%JJ,BC%KK-2) = F_TEMP(1,1,1)
               ENDIF
            ENDIF
      END SELECT OFF_WALL_SELECT_1

   ENDIF

   SELECT CASE(WC%BOUNDARY_TYPE)
      CASE DEFAULT
         IOR_SELECT: SELECT CASE(BC%IOR)
            CASE( 1); UN = UU(BC%II  ,BC%JJ  ,BC%KK  )
            CASE(-1); UN = UU(BC%II-1,BC%JJ  ,BC%KK  )
            CASE( 2); UN = VV(BC%II  ,BC%JJ  ,BC%KK  )
            CASE(-2); UN = VV(BC%II  ,BC%JJ-1,BC%KK  )
            CASE( 3); UN = WW(BC%II  ,BC%JJ  ,BC%KK  )
            CASE(-3); UN = WW(BC%II  ,BC%JJ  ,BC%KK-1)
         END SELECT IOR_SELECT
      CASE(SOLID_BOUNDARY)
         IF (PREDICTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL_S
         IF (CORRECTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL
   END SELECT

   DU = (B1%RHO_F*H_S - RHO_H_S_P(BC%IIG,BC%JJG,BC%KKG))*UN
   IF (CYLINDRICAL .AND. ABS(BC%IOR)==1) THEN
      IF (BC%IOR==1) THEN
         U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) - &
                                                   DU*R(BC%IIG-1)*RRN(BC%IIG)*B1%RDN
      ELSE
         U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) + &
                                                   DU*R(BC%IIG)*RRN(BC%IIG)*B1%RDN
      ENDIF
   ELSE
      U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) - &
                                                SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN
   ENDIF

ENDDO WALL_LOOP

IF (USE_ZZ_HEAP) DEALLOCATE(ZZ_GET)

! FDS Tech Guide (B.12-B.14) — fused subtraction into DP

!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,IC,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M) IF(IBAR*JBAR*KBAR>=16384)
DO K=1,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         IC = CELL_INDEX(I,J,K)
         IF (CELL(IC)%SOLID) CYCLE
         DU_P = 0._EB
         DU_M = 0._EB
         DV_P = 0._EB
         DV_M = 0._EB
         DW_P = 0._EB
         DW_M = 0._EB
         IF (CELL(IC)%WALL_INDEX( 1)==0) DU_P = (FX_H_S(I,J,K)   - RHO_H_S_P(I,J,K))*UU(I,J,K)*R(I)
         IF (CELL(IC)%WALL_INDEX(-1)==0) DU_M = (FX_H_S(I-1,J,K) - RHO_H_S_P(I,J,K))*UU(I-1,J,K)*R(I-1)
         IF (CELL(IC)%WALL_INDEX( 2)==0) DV_P = (FY_H_S(I,J,K)   - RHO_H_S_P(I,J,K))*VV(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-2)==0) DV_M = (FY_H_S(I,J-1,K) - RHO_H_S_P(I,J,K))*VV(I,J-1,K)
         IF (CELL(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_H_S(I,J,K)   - RHO_H_S_P(I,J,K))*WW(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_H_S(I,J,K-1) - RHO_H_S_P(I,J,K))*WW(I,J,K-1)
         DP(I,J,K) = DP(I,J,K) - (U_DOT_DEL_RHO_H_S(I,J,K) + (DU_P-DU_M)*RDX(I)*RRN(I) + &
                                  (DV_P-DV_M)*RDY(J) + (DW_P-DW_M)*RDZ(K))
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

END SUBROUTINE ENTHALPY_ADVECTION_NEW


SUBROUTINE SPECIES_ADVECTION_PART_1_NEW

USE MATH_FUNCTIONS, ONLY: GET_SCALAR_FACE_VALUE,SCALAR_FACE_VALUE
! INTEGER, INTENT(IN) :: N
INTEGER, PARAMETER :: N_STK = 512
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: RHO_Z_P,RHO_RMW,FX_P,FY_P,FZ_P
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: FX_ZZ,FY_ZZ,FZ_ZZ
REAL(EB) :: VAL,MWR_M,Q_FAR,ROW_SUM_STK(0:N_STK),ROW_MAX_STK(0:N_STK)
INTEGER :: IDX_MAX_STK(0:N_STK)
REAL(EB), ALLOCATABLE :: ROW_SUM_HEAP(:),ROW_MAX_HEAP(:)
INTEGER, ALLOCATABLE :: IDX_MAX_HEAP(:)
LOGICAL :: USE_HEAP
REAL(EB), TARGET, DIMENSION(0:3,0:3,0:3) :: F_WORK
REAL(EB), TARGET, DIMENSION(-1:3,-1:3,-1:3) :: U_WORK,Z_WORK
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: F_TEMP,U_TEMP,Z_TEMP
INTEGER :: I,J,K,IW,N,M !,II,JJ,KK,IOR,IC,IIG,JJG,KKG
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

FX_ZZ=>SWORK1
FY_ZZ=>SWORK2
FZ_ZZ=>SWORK3
RHO_Z_P=>WORK_PAD

! Species face values

SPECIES_LOOP: DO N=1,N_TOTAL_SCALARS

   !$OMP PARALLEL DO
   DO K=-1,KBP1+1
      DO J=-1,JBP1+1
         DO I=-1,IBP1+1
            RHO_Z_P(I,J,K) = RHOP(I,J,K)*ZZP(I,J,K,N)
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   ! Compute scalar face values

   FX_P(LBOUND(FX_ZZ,1):,LBOUND(FX_ZZ,2):,LBOUND(FX_ZZ,3):) => FX_ZZ(:,:,:,N)
   FY_P(LBOUND(FY_ZZ,1):,LBOUND(FY_ZZ,2):,LBOUND(FY_ZZ,3):) => FY_ZZ(:,:,:,N)
   FZ_P(LBOUND(FZ_ZZ,1):,LBOUND(FZ_ZZ,2):,LBOUND(FZ_ZZ,3):) => FZ_ZZ(:,:,:,N)
   CALL GET_SCALAR_FACE_VALUE(UU,RHO_Z_P,FX_P,0,IBAR,1,JBAR,1,KBAR,1,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(VV,RHO_Z_P,FY_P,1,IBAR,0,JBAR,1,KBAR,2,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(WW,RHO_Z_P,FZ_P,1,IBAR,1,JBAR,0,KBAR,3,I_FLUX_LIMITER)

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK,Q_FAR)
   U_TEMP => U_WORK
   F_TEMP => F_WORK
   Z_TEMP => Z_WORK
   !$OMP DO
   WALL_LOOP_2: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC=>WALL(IW)
      IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_2
      BC=>BOUNDARY_COORD(WC%BC_INDEX)
      B1=>BOUNDARY_PROP1(WC%B1_INDEX)

      ! Overwrite first off-wall advective flux if flow is away from the wall and if the face is not also a wall cell

      OFF_WALL_IF_2: IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY .AND. WC%BOUNDARY_TYPE/=OPEN_BOUNDARY) THEN

         OFF_WALL_SELECT_2: SELECT CASE(BC%IOR)
            CASE( 1) OFF_WALL_SELECT_2
               !      ghost          FX/UU(II+1)
               ! ///   II   ///  II+1  |  II+2  | ...
               !                       ^ WALL_INDEX(II+1,+1)
               IF (.NOT.(CELL(CELL_INDEX(BC%II+1,BC%JJ,BC%KK))%WALL_INDEX(+1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%II+2>IBAR .OR. IS_CLOSED_WALL_FACE(BC%II+2,BC%JJ,BC%KK,+1)) THEN
                        Q_FAR = RHO_Z_P(BC%II+2,BC%JJ,BC%KK)
                     ELSE
                        Q_FAR = RHO_Z_P(BC%II+3,BC%JJ,BC%KK)
                     ENDIF
                     IF (UU(BC%II+1,BC%JJ,BC%KK)>0._EB) THEN
                        FX_ZZ(BC%II+1,BC%JJ,BC%KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(BC%II+1,BC%JJ,BC%KK),RHO_Z_P(BC%II+1,BC%JJ,BC%KK), &
                           RHO_Z_P(BC%II+2,BC%JJ,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(BC%II+1,BC%JJ,BC%KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II+2,BC%JJ,BC%KK,+1)) THEN
                        FX_ZZ(BC%II+1,BC%JJ,BC%KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(BC%II+2,BC%JJ,BC%KK), &
                           RHO_Z_P(BC%II+1,BC%JJ,BC%KK),RHO_Z_P(BC%II+1,BC%JJ,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(BC%II+1,BC%JJ,BC%KK)>0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_Z_P(BC%II+1,BC%JJ,BC%KK),RHO_Z_P(BC%II+1:BC%II+3,BC%JJ,BC%KK)/)
                     U_TEMP(1,1,1) = UU(BC%II+1,BC%JJ,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX_ZZ(BC%II+1,BC%JJ,BC%KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-1) OFF_WALL_SELECT_2
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF (.NOT.(CELL(CELL_INDEX(BC%II-1,BC%JJ,BC%KK))%WALL_INDEX(-1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%II-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II-2,BC%JJ,BC%KK,-1)) THEN
                        Q_FAR = RHO_Z_P(BC%II-2,BC%JJ,BC%KK)
                     ELSE
                        Q_FAR = RHO_Z_P(BC%II-3,BC%JJ,BC%KK)
                     ENDIF
                     IF (UU(BC%II-2,BC%JJ,BC%KK)<0._EB) THEN
                        FX_ZZ(BC%II-2,BC%JJ,BC%KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(BC%II-1,BC%JJ,BC%KK),RHO_Z_P(BC%II-1,BC%JJ,BC%KK), &
                           RHO_Z_P(BC%II-2,BC%JJ,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(BC%II-2,BC%JJ,BC%KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II-2,BC%JJ,BC%KK,-1)) THEN
                        FX_ZZ(BC%II-2,BC%JJ,BC%KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(BC%II-2,BC%JJ,BC%KK), &
                           RHO_Z_P(BC%II-1,BC%JJ,BC%KK),RHO_Z_P(BC%II-1,BC%JJ,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(BC%II-2,BC%JJ,BC%KK)<0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_Z_P(BC%II-3:BC%II-1,BC%JJ,BC%KK),RHO_Z_P(BC%II-1,BC%JJ,BC%KK)/)
                     U_TEMP(1,1,1) = UU(BC%II-2,BC%JJ,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX_ZZ(BC%II-2,BC%JJ,BC%KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 2) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ+1,BC%KK))%WALL_INDEX(+2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%JJ+2>JBAR .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ+2,BC%KK,+2)) THEN
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ+2,BC%KK)
                     ELSE
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ+3,BC%KK)
                     ENDIF
                     IF (VV(BC%II,BC%JJ+1,BC%KK)>0._EB) THEN
                        FY_ZZ(BC%II,BC%JJ+1,BC%KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(BC%II,BC%JJ+1,BC%KK),RHO_Z_P(BC%II,BC%JJ+1,BC%KK), &
                           RHO_Z_P(BC%II,BC%JJ+2,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(BC%II,BC%JJ+1,BC%KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ+2,BC%KK,+2)) THEN
                        FY_ZZ(BC%II,BC%JJ+1,BC%KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(BC%II,BC%JJ+2,BC%KK), &
                           RHO_Z_P(BC%II,BC%JJ+1,BC%KK),RHO_Z_P(BC%II,BC%JJ+1,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(BC%II,BC%JJ+1,BC%KK)>0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_Z_P(BC%II,BC%JJ+1,BC%KK),RHO_Z_P(BC%II,BC%JJ+1:BC%JJ+3,BC%KK)/)
                     U_TEMP(1,1,1) = VV(BC%II,BC%JJ+1,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY_ZZ(BC%II,BC%JJ+1,BC%KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-2) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ-1,BC%KK))%WALL_INDEX(-2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%JJ-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ-2,BC%KK,-2)) THEN
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ-2,BC%KK)
                     ELSE
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ-3,BC%KK)
                     ENDIF
                     IF (VV(BC%II,BC%JJ-2,BC%KK)<0._EB) THEN
                        FY_ZZ(BC%II,BC%JJ-2,BC%KK,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(BC%II,BC%JJ-1,BC%KK),RHO_Z_P(BC%II,BC%JJ-1,BC%KK), &
                           RHO_Z_P(BC%II,BC%JJ-2,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(BC%II,BC%JJ-2,BC%KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ-2,BC%KK,-2)) THEN
                        FY_ZZ(BC%II,BC%JJ-2,BC%KK,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(BC%II,BC%JJ-2,BC%KK), &
                           RHO_Z_P(BC%II,BC%JJ-1,BC%KK),RHO_Z_P(BC%II,BC%JJ-1,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(BC%II,BC%JJ-2,BC%KK)<0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_Z_P(BC%II,BC%JJ-3:BC%JJ-1,BC%KK),RHO_Z_P(BC%II,BC%JJ-1,BC%KK)/)
                     U_TEMP(1,1,1) = VV(BC%II,BC%JJ-2,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY_ZZ(BC%II,BC%JJ-2,BC%KK,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 3) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK+1))%WALL_INDEX(+3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%KK+2>KBAR .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK+2,+3)) THEN
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ,BC%KK+2)
                     ELSE
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ,BC%KK+3)
                     ENDIF
                     IF (WW(BC%II,BC%JJ,BC%KK+1)>0._EB) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK+1,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(BC%II,BC%JJ,BC%KK+1),RHO_Z_P(BC%II,BC%JJ,BC%KK+1), &
                           RHO_Z_P(BC%II,BC%JJ,BC%KK+2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(BC%II,BC%JJ,BC%KK+1)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK+2,+3)) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK+1,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(BC%II,BC%JJ,BC%KK+2), &
                           RHO_Z_P(BC%II,BC%JJ,BC%KK+1),RHO_Z_P(BC%II,BC%JJ,BC%KK+1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(BC%II,BC%JJ,BC%KK+1)>0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_Z_P(BC%II,BC%JJ,BC%KK+1),RHO_Z_P(BC%II,BC%JJ,BC%KK+1:BC%KK+3)/)
                     U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK+1)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ_ZZ(BC%II,BC%JJ,BC%KK+1,N) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-3) OFF_WALL_SELECT_2
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK-1))%WALL_INDEX(-3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%KK-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK-2,-3)) THEN
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ,BC%KK-2)
                     ELSE
                        Q_FAR = RHO_Z_P(BC%II,BC%JJ,BC%KK-3)
                     ENDIF
                     IF (WW(BC%II,BC%JJ,BC%KK-2)<0._EB) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK-2,N) = SCALAR_FACE_VALUE( &
                           RHO_Z_P(BC%II,BC%JJ,BC%KK-1),RHO_Z_P(BC%II,BC%JJ,BC%KK-1), &
                           RHO_Z_P(BC%II,BC%JJ,BC%KK-2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(BC%II,BC%JJ,BC%KK-2)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK-2,-3)) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK-2,N) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_Z_P(BC%II,BC%JJ,BC%KK-2), &
                           RHO_Z_P(BC%II,BC%JJ,BC%KK-1),RHO_Z_P(BC%II,BC%JJ,BC%KK-1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(BC%II,BC%JJ,BC%KK-2)<0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_Z_P(BC%II,BC%JJ,BC%KK-3:BC%KK-1),RHO_Z_P(BC%II,BC%JJ,BC%KK-1)/)
                     U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK-2)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ_ZZ(BC%II,BC%JJ,BC%KK-2,N) = F_TEMP(1,1,1)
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

   FX_P(LBOUND(FX_ZZ,1):,LBOUND(FX_ZZ,2):,LBOUND(FX_ZZ,3):) => FX_ZZ(:,:,:,0)
   FY_P(LBOUND(FY_ZZ,1):,LBOUND(FY_ZZ,2):,LBOUND(FY_ZZ,3):) => FY_ZZ(:,:,:,0)
   FZ_P(LBOUND(FZ_ZZ,1):,LBOUND(FZ_ZZ,2):,LBOUND(FZ_ZZ,3):) => FZ_ZZ(:,:,:,0)
   CALL GET_SCALAR_FACE_VALUE(UU,RHO_RMW,FX_P,0,IBAR,1,JBAR,1,KBAR,1,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(VV,RHO_RMW,FY_P,1,IBAR,0,JBAR,1,KBAR,2,I_FLUX_LIMITER)
   CALL GET_SCALAR_FACE_VALUE(WW,RHO_RMW,FZ_P,1,IBAR,1,JBAR,0,KBAR,3,I_FLUX_LIMITER)

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK,Q_FAR)
   U_TEMP => U_WORK
   F_TEMP => F_WORK
   Z_TEMP => Z_WORK
   !$OMP DO
   WALL_LOOP_3: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC=>WALL(IW)
      IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP_3
      BC=>BOUNDARY_COORD(WC%BC_INDEX)
      B1=>BOUNDARY_PROP1(WC%B1_INDEX)

      ! Overwrite first off-wall advective flux if flow is away from the wall and if the face is not also a wall cell

      OFF_WALL_IF_3: IF (WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY .AND. WC%BOUNDARY_TYPE/=OPEN_BOUNDARY) THEN

         OFF_WALL_SELECT_3: SELECT CASE(BC%IOR)
            CASE( 1) OFF_WALL_SELECT_3
               !      ghost          FX/UU(II+1)
               ! ///   II   ///  II+1  |  II+2  | ...
               !                       ^ WALL_INDEX(II+1,+1)
               IF (.NOT.(CELL(CELL_INDEX(BC%II+1,BC%JJ,BC%KK))%WALL_INDEX(+1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%II+2>IBAR .OR. IS_CLOSED_WALL_FACE(BC%II+2,BC%JJ,BC%KK,+1)) THEN
                        Q_FAR = RHO_RMW(BC%II+2,BC%JJ,BC%KK)
                     ELSE
                        Q_FAR = RHO_RMW(BC%II+3,BC%JJ,BC%KK)
                     ENDIF
                     IF (UU(BC%II+1,BC%JJ,BC%KK)>0._EB) THEN
                        FX_ZZ(BC%II+1,BC%JJ,BC%KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(BC%II+1,BC%JJ,BC%KK),RHO_RMW(BC%II+1,BC%JJ,BC%KK), &
                           RHO_RMW(BC%II+2,BC%JJ,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(BC%II+1,BC%JJ,BC%KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II+2,BC%JJ,BC%KK,+1)) THEN
                        FX_ZZ(BC%II+1,BC%JJ,BC%KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(BC%II+2,BC%JJ,BC%KK), &
                           RHO_RMW(BC%II+1,BC%JJ,BC%KK),RHO_RMW(BC%II+1,BC%JJ,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(BC%II+1,BC%JJ,BC%KK)>0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_RMW(BC%II+1,BC%JJ,BC%KK),RHO_RMW(BC%II+1:BC%II+3,BC%JJ,BC%KK)/)
                     U_TEMP(1,1,1) = UU(BC%II+1,BC%JJ,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX_ZZ(BC%II+1,BC%JJ,BC%KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-1) OFF_WALL_SELECT_3
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF (.NOT.(CELL(CELL_INDEX(BC%II-1,BC%JJ,BC%KK))%WALL_INDEX(-1)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%II-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II-2,BC%JJ,BC%KK,-1)) THEN
                        Q_FAR = RHO_RMW(BC%II-2,BC%JJ,BC%KK)
                     ELSE
                        Q_FAR = RHO_RMW(BC%II-3,BC%JJ,BC%KK)
                     ENDIF
                     IF (UU(BC%II-2,BC%JJ,BC%KK)<0._EB) THEN
                        FX_ZZ(BC%II-2,BC%JJ,BC%KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(BC%II-1,BC%JJ,BC%KK),RHO_RMW(BC%II-1,BC%JJ,BC%KK), &
                           RHO_RMW(BC%II-2,BC%JJ,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (UU(BC%II-2,BC%JJ,BC%KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II-2,BC%JJ,BC%KK,-1)) THEN
                        FX_ZZ(BC%II-2,BC%JJ,BC%KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(BC%II-2,BC%JJ,BC%KK), &
                           RHO_RMW(BC%II-1,BC%JJ,BC%KK),RHO_RMW(BC%II-1,BC%JJ,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (UU(BC%II-2,BC%JJ,BC%KK)<0._EB) THEN
                     Z_TEMP(0:3,1,1) = (/RHO_RMW(BC%II-3:BC%II-1,BC%JJ,BC%KK),RHO_RMW(BC%II-1,BC%JJ,BC%KK)/)
                     U_TEMP(1,1,1) = UU(BC%II-2,BC%JJ,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                     FX_ZZ(BC%II-2,BC%JJ,BC%KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 2) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ+1,BC%KK))%WALL_INDEX(+2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%JJ+2>JBAR .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ+2,BC%KK,+2)) THEN
                        Q_FAR = RHO_RMW(BC%II,BC%JJ+2,BC%KK)
                     ELSE
                        Q_FAR = RHO_RMW(BC%II,BC%JJ+3,BC%KK)
                     ENDIF
                     IF (VV(BC%II,BC%JJ+1,BC%KK)>0._EB) THEN
                        FY_ZZ(BC%II,BC%JJ+1,BC%KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(BC%II,BC%JJ+1,BC%KK),RHO_RMW(BC%II,BC%JJ+1,BC%KK), &
                           RHO_RMW(BC%II,BC%JJ+2,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(BC%II,BC%JJ+1,BC%KK)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ+2,BC%KK,+2)) THEN
                        FY_ZZ(BC%II,BC%JJ+1,BC%KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(BC%II,BC%JJ+2,BC%KK), &
                           RHO_RMW(BC%II,BC%JJ+1,BC%KK),RHO_RMW(BC%II,BC%JJ+1,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(BC%II,BC%JJ+1,BC%KK)>0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_RMW(BC%II,BC%JJ+1,BC%KK),RHO_RMW(BC%II,BC%JJ+1:BC%JJ+3,BC%KK)/)
                     U_TEMP(1,1,1) = VV(BC%II,BC%JJ+1,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY_ZZ(BC%II,BC%JJ+1,BC%KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-2) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ-1,BC%KK))%WALL_INDEX(-2)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%JJ-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ-2,BC%KK,-2)) THEN
                        Q_FAR = RHO_RMW(BC%II,BC%JJ-2,BC%KK)
                     ELSE
                        Q_FAR = RHO_RMW(BC%II,BC%JJ-3,BC%KK)
                     ENDIF
                     IF (VV(BC%II,BC%JJ-2,BC%KK)<0._EB) THEN
                        FY_ZZ(BC%II,BC%JJ-2,BC%KK,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(BC%II,BC%JJ-1,BC%KK),RHO_RMW(BC%II,BC%JJ-1,BC%KK), &
                           RHO_RMW(BC%II,BC%JJ-2,BC%KK),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (VV(BC%II,BC%JJ-2,BC%KK)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ-2,BC%KK,-2)) THEN
                        FY_ZZ(BC%II,BC%JJ-2,BC%KK,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(BC%II,BC%JJ-2,BC%KK), &
                           RHO_RMW(BC%II,BC%JJ-1,BC%KK),RHO_RMW(BC%II,BC%JJ-1,BC%KK),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (VV(BC%II,BC%JJ-2,BC%KK)<0._EB) THEN
                     Z_TEMP(1,0:3,1) = (/RHO_RMW(BC%II,BC%JJ-3:BC%JJ-1,BC%KK),RHO_RMW(BC%II,BC%JJ-1,BC%KK)/)
                     U_TEMP(1,1,1) = VV(BC%II,BC%JJ-2,BC%KK)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                     FY_ZZ(BC%II,BC%JJ-2,BC%KK,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE( 3) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK+1))%WALL_INDEX(+3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%KK+2>KBAR .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK+2,+3)) THEN
                        Q_FAR = RHO_RMW(BC%II,BC%JJ,BC%KK+2)
                     ELSE
                        Q_FAR = RHO_RMW(BC%II,BC%JJ,BC%KK+3)
                     ENDIF
                     IF (WW(BC%II,BC%JJ,BC%KK+1)>0._EB) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK+1,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(BC%II,BC%JJ,BC%KK+1),RHO_RMW(BC%II,BC%JJ,BC%KK+1), &
                           RHO_RMW(BC%II,BC%JJ,BC%KK+2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(BC%II,BC%JJ,BC%KK+1)<=0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK+2,+3)) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK+1,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(BC%II,BC%JJ,BC%KK+2), &
                           RHO_RMW(BC%II,BC%JJ,BC%KK+1),RHO_RMW(BC%II,BC%JJ,BC%KK+1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(BC%II,BC%JJ,BC%KK+1)>0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_RMW(BC%II,BC%JJ,BC%KK+1),RHO_RMW(BC%II,BC%JJ,BC%KK+1:BC%KK+3)/)
                     U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK+1)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ_ZZ(BC%II,BC%JJ,BC%KK+1,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
            CASE(-3) OFF_WALL_SELECT_3
               IF (.NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK-1))%WALL_INDEX(-3)>0)) THEN
                  IF (I_FLUX_LIMITER==FOURTH_ORDER_PLUME_LIMITER) THEN
                     IF (BC%KK-2<1 .OR. IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK-2,-3)) THEN
                        Q_FAR = RHO_RMW(BC%II,BC%JJ,BC%KK-2)
                     ELSE
                        Q_FAR = RHO_RMW(BC%II,BC%JJ,BC%KK-3)
                     ENDIF
                     IF (WW(BC%II,BC%JJ,BC%KK-2)<0._EB) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK-2,0) = SCALAR_FACE_VALUE( &
                           RHO_RMW(BC%II,BC%JJ,BC%KK-1),RHO_RMW(BC%II,BC%JJ,BC%KK-1), &
                           RHO_RMW(BC%II,BC%JJ,BC%KK-2),Q_FAR,FOURTH_ORDER_PLUME_LIMITER)
                     ELSEIF (WW(BC%II,BC%JJ,BC%KK-2)>0._EB .AND. .NOT.IS_CLOSED_WALL_FACE(BC%II,BC%JJ,BC%KK-2,-3)) THEN
                        FZ_ZZ(BC%II,BC%JJ,BC%KK-2,0) = SCALAR_FACE_VALUE( &
                           Q_FAR,RHO_RMW(BC%II,BC%JJ,BC%KK-2), &
                           RHO_RMW(BC%II,BC%JJ,BC%KK-1),RHO_RMW(BC%II,BC%JJ,BC%KK-1),FOURTH_ORDER_PLUME_LIMITER)
                     ENDIF
                  ELSEIF (WW(BC%II,BC%JJ,BC%KK-2)<0._EB) THEN
                     Z_TEMP(1,1,0:3) = (/RHO_RMW(BC%II,BC%JJ,BC%KK-3:BC%KK-1),RHO_RMW(BC%II,BC%JJ,BC%KK-1)/)
                     U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK-2)
                     CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                     FZ_ZZ(BC%II,BC%JJ,BC%KK-2,0) = F_TEMP(1,1,1)
                  ENDIF
               ENDIF
         END SELECT OFF_WALL_SELECT_3

      ENDIF OFF_WALL_IF_3

   ENDDO WALL_LOOP_3
   !$OMP END DO
   !$OMP END PARALLEL

   ! Now correct the max face value of (RHO*ZZ) such that SUM(RHO*ZZ/MW)_FACE = RHO_FACE/MW_FACE
   ! (necessary condition to preserve isothermal flow). Row-strip blocked with M outer, I inner.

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
               VAL = FX_ZZ(I,J,K,1)
               ROW_MAX_STK(I) = VAL
               IDX_MAX_STK(I) = 1
               ROW_SUM_STK(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FX_ZZ(I,J,K,M)
                  ROW_SUM_STK(I) = ROW_SUM_STK(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_STK(I)) THEN
                     ROW_MAX_STK(I) = VAL
                     IDX_MAX_STK(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_STK(I)
               FX_ZZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FX_ZZ(I,J,K,0) - ROW_SUM_STK(I)) + ROW_MAX_STK(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FY_ZZ(I,J,K,1)
               ROW_MAX_STK(I) = VAL
               IDX_MAX_STK(I) = 1
               ROW_SUM_STK(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FY_ZZ(I,J,K,M)
                  ROW_SUM_STK(I) = ROW_SUM_STK(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_STK(I)) THEN
                     ROW_MAX_STK(I) = VAL
                     IDX_MAX_STK(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_STK(I)
               FY_ZZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FY_ZZ(I,J,K,0) - ROW_SUM_STK(I)) + ROW_MAX_STK(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FZ_ZZ(I,J,K,1)
               ROW_MAX_STK(I) = VAL
               IDX_MAX_STK(I) = 1
               ROW_SUM_STK(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FZ_ZZ(I,J,K,M)
                  ROW_SUM_STK(I) = ROW_SUM_STK(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_STK(I)) THEN
                     ROW_MAX_STK(I) = VAL
                     IDX_MAX_STK(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_STK(I)
               FZ_ZZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FZ_ZZ(I,J,K,0) - ROW_SUM_STK(I)) + ROW_MAX_STK(I)*MWR_Z(N) )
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
               VAL = FX_ZZ(I,J,K,1)
               ROW_MAX_HEAP(I) = VAL
               IDX_MAX_HEAP(I) = 1
               ROW_SUM_HEAP(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FX_ZZ(I,J,K,M)
                  ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_HEAP(I)) THEN
                     ROW_MAX_HEAP(I) = VAL
                     IDX_MAX_HEAP(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_HEAP(I)
               FX_ZZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FX_ZZ(I,J,K,0) - ROW_SUM_HEAP(I)) + ROW_MAX_HEAP(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FY_ZZ(I,J,K,1)
               ROW_MAX_HEAP(I) = VAL
               IDX_MAX_HEAP(I) = 1
               ROW_SUM_HEAP(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FY_ZZ(I,J,K,M)
                  ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_HEAP(I)) THEN
                     ROW_MAX_HEAP(I) = VAL
                     IDX_MAX_HEAP(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_HEAP(I)
               FY_ZZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FY_ZZ(I,J,K,0) - ROW_SUM_HEAP(I)) + ROW_MAX_HEAP(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT

      !$OMP DO SCHEDULE(STATIC)
      DO K=0,KBAR
         DO J=0,JBAR
            MWR_M = MWR_Z(1)
            DO I=0,IBAR
               VAL = FZ_ZZ(I,J,K,1)
               ROW_MAX_HEAP(I) = VAL
               IDX_MAX_HEAP(I) = 1
               ROW_SUM_HEAP(I) = VAL*MWR_M
            ENDDO
            DO M=2,N_TRACKED_SPECIES
               MWR_M = MWR_Z(M)
               DO I=0,IBAR
                  VAL = FZ_ZZ(I,J,K,M)
                  ROW_SUM_HEAP(I) = ROW_SUM_HEAP(I) + VAL*MWR_M
                  IF (VAL>ROW_MAX_HEAP(I)) THEN
                     ROW_MAX_HEAP(I) = VAL
                     IDX_MAX_HEAP(I) = M
                  ENDIF
               ENDDO
            ENDDO
            DO I=0,IBAR
               N = IDX_MAX_HEAP(I)
               FZ_ZZ(I,J,K,N) = SPECIES_MIXTURE(N)%MW*MAX( 0._EB, (FZ_ZZ(I,J,K,0) - ROW_SUM_HEAP(I)) + ROW_MAX_HEAP(I)*MWR_Z(N) )
            ENDDO
         ENDDO
      ENDDO
      !$OMP END DO NOWAIT
      DEALLOCATE(ROW_SUM_HEAP,ROW_MAX_HEAP,IDX_MAX_HEAP)
   ENDIF
   !$OMP END PARALLEL

ENDIF FACE_CORRECTION_IF

END SUBROUTINE SPECIES_ADVECTION_PART_1_NEW


SUBROUTINE SPECIES_ADVECTION_PART_2(N,DP,R_H_G,U_DOT_DEL_RHO_Z)

INTEGER, INTENT(IN) :: N
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: DP,R_H_G,U_DOT_DEL_RHO_Z
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: FX_ZZ,FY_ZZ,FZ_ZZ
REAL(EB) :: UN,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M,DU,RHO_Z_F,U_DEL_Z,H_S,RHO_Z_C,RCON_N,RDY_J,RDZ_K,TMP_C
INTEGER :: IC,I,J,K,IW,ITG
TYPE(SPECIES_MIXTURE_TYPE), POINTER :: SM
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

FX_ZZ=>SWORK1
FY_ZZ=>SWORK2
FZ_ZZ=>SWORK3
SM   =>SPECIES_MIXTURE(N)

WALL_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS

   WC=>WALL(IW)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE WALL_LOOP
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   BC => BOUNDARY_COORD(WC%BC_INDEX)

   ! Correct flux terms at the boundary

   SELECT CASE(WC%BOUNDARY_TYPE)
      CASE DEFAULT
         IOR_SELECT: SELECT CASE(BC%IOR)
            CASE( 1); UN = UU(BC%II  ,BC%JJ  ,BC%KK  )
            CASE(-1); UN = UU(BC%II-1,BC%JJ  ,BC%KK  )
            CASE( 2); UN = VV(BC%II  ,BC%JJ  ,BC%KK  )
            CASE(-2); UN = VV(BC%II  ,BC%JJ-1,BC%KK  )
            CASE( 3); UN = WW(BC%II  ,BC%JJ  ,BC%KK  )
            CASE(-3); UN = WW(BC%II  ,BC%JJ  ,BC%KK-1)
         END SELECT IOR_SELECT
         RHO_Z_F = B1%RHO_F*B1%ZZ_F(N)
      CASE(SOLID_BOUNDARY)
         IF (PREDICTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL_S
         IF (CORRECTOR) UN = -SIGN(1._EB,REAL(BC%IOR,EB))*B1%U_NORMAL
         RHO_Z_F = B1%RHO_F*B1%ZZ_F(N)
      CASE(INTERPOLATED_BOUNDARY)  ! Mesh interface: the face value of an interior face, this mesh's own normal velocity
         SELECT CASE(BC%IOR)
            CASE( 1); RHO_Z_F = FX_ZZ(BC%II  ,BC%JJ  ,BC%KK  ,N)
            CASE(-1); RHO_Z_F = FX_ZZ(BC%II-1,BC%JJ  ,BC%KK  ,N)
            CASE( 2); RHO_Z_F = FY_ZZ(BC%II  ,BC%JJ  ,BC%KK  ,N)
            CASE(-2); RHO_Z_F = FY_ZZ(BC%II  ,BC%JJ-1,BC%KK  ,N)
            CASE( 3); RHO_Z_F = FZ_ZZ(BC%II  ,BC%JJ  ,BC%KK  ,N)
            CASE(-3); RHO_Z_F = FZ_ZZ(BC%II  ,BC%JJ  ,BC%KK-1,N)
         END SELECT
         UN = UVW_SAVE(IW)
   END SELECT

   DU = (RHO_Z_F - RHOP(BC%IIG,BC%JJG,BC%KKG)*ZZP(BC%IIG,BC%JJG,BC%KKG,N))*UN
   IF (CYLINDRICAL .AND. ABS(BC%IOR)==1) THEN
      IF (BC%IOR==1) THEN
         U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) - &
                                                 DU*R(BC%IIG-1)*RRN(BC%IIG)*B1%RDN
      ELSE
         U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) + &
                                                 DU*R(BC%IIG)*RRN(BC%IIG)*B1%RDN
      ENDIF
   ELSE
      U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) - &
                                              SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN
   ENDIF

ENDDO WALL_LOOP

RCON_N = SM%RCON
!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,IC,ITG,RDY_J,RDZ_K,TMP_C,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M,RHO_Z_C,U_DEL_Z,H_S) &
!$OMP& IF(IBAR*JBAR*KBAR>=16384)
DO K=1,KBAR
   RDZ_K = RDZ(K)
   DO J=1,JBAR
      RDY_J = RDY(J)
      IF (.NOT.CYLINDRICAL) THEN
         DO I=1,IBAR
            IC = CELL_INDEX(I,J,K)
            IF (IC == 0) THEN
               RHO_Z_C = RHOP(I,J,K)*ZZP(I,J,K,N)
               DU_P = (FX_ZZ(I,J,K,N)   - RHO_Z_C)*UU(I,J,K)
               DU_M = (FX_ZZ(I-1,J,K,N) - RHO_Z_C)*UU(I-1,J,K)
               DV_P = (FY_ZZ(I,J,K,N)   - RHO_Z_C)*VV(I,J,K)
               DV_M = (FY_ZZ(I,J-1,K,N) - RHO_Z_C)*VV(I,J-1,K)
               DW_P = (FZ_ZZ(I,J,K,N)   - RHO_Z_C)*WW(I,J,K)
               DW_M = (FZ_ZZ(I,J,K-1,N) - RHO_Z_C)*WW(I,J,K-1)
               U_DEL_Z = (DU_P-DU_M)*RDX(I) + (DV_P-DV_M)*RDY_J + (DW_P-DW_M)*RDZ_K
               TMP_C = TMP(I,J,K)
               ITG   = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_C)))
               H_S   = H_SENS_Z(ITG,N) + (TMP_C-REAL(ITG,EB))*(H_SENS_Z(ITG+1,N)-H_SENS_Z(ITG,N))
               DP(I,J,K) = DP(I,J,K) + (RCON_N/RSUM(I,J,K) - H_S*R_H_G(I,J,K))* &
                           ( DEL_RHO_D_DEL_Z(I,J,K,N) - U_DEL_Z )/RHOP(I,J,K)
            ELSE
               IF (CELL(IC)%SOLID) THEN
                  IF (ABS(U_DOT_DEL_RHO_Z(I,J,K))>0._EB) U_DOT_DEL_RHO_Z(I,J,K) = 0._EB
                  CYCLE
               ENDIF
               RHO_Z_C = RHOP(I,J,K)*ZZP(I,J,K,N)
               DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
               IF (CELL(IC)%WALL_INDEX( 1)==0) DU_P = (FX_ZZ(I,J,K,N)   - RHO_Z_C)*UU(I,J,K)
               IF (CELL(IC)%WALL_INDEX(-1)==0) DU_M = (FX_ZZ(I-1,J,K,N) - RHO_Z_C)*UU(I-1,J,K)
               IF (CELL(IC)%WALL_INDEX( 2)==0) DV_P = (FY_ZZ(I,J,K,N)   - RHO_Z_C)*VV(I,J,K)
               IF (CELL(IC)%WALL_INDEX(-2)==0) DV_M = (FY_ZZ(I,J-1,K,N) - RHO_Z_C)*VV(I,J-1,K)
               IF (CELL(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_ZZ(I,J,K,N)   - RHO_Z_C)*WW(I,J,K)
               IF (CELL(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_ZZ(I,J,K-1,N) - RHO_Z_C)*WW(I,J,K-1)
               U_DEL_Z = U_DOT_DEL_RHO_Z(I,J,K) + (DU_P-DU_M)*RDX(I) + (DV_P-DV_M)*RDY_J + (DW_P-DW_M)*RDZ_K
               IF (ABS(U_DOT_DEL_RHO_Z(I,J,K))>0._EB) U_DOT_DEL_RHO_Z(I,J,K) = 0._EB
               TMP_C = TMP(I,J,K)
               ITG   = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_C)))
               H_S   = H_SENS_Z(ITG,N) + (TMP_C-REAL(ITG,EB))*(H_SENS_Z(ITG+1,N)-H_SENS_Z(ITG,N))
               DP(I,J,K) = DP(I,J,K) + (RCON_N/RSUM(I,J,K) - H_S*R_H_G(I,J,K))* &
                           ( DEL_RHO_D_DEL_Z(I,J,K,N) - U_DEL_Z )/RHOP(I,J,K)
            ENDIF
         ENDDO
      ELSE
         DO I=1,IBAR
            IC = CELL_INDEX(I,J,K)
            IF (CELL(IC)%SOLID) THEN
               IF (ABS(U_DOT_DEL_RHO_Z(I,J,K))>0._EB) U_DOT_DEL_RHO_Z(I,J,K) = 0._EB
               CYCLE
            ENDIF
            RHO_Z_C = RHOP(I,J,K)*ZZP(I,J,K,N)
            DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
            IF (CELL(IC)%WALL_INDEX( 1)==0) DU_P = (FX_ZZ(I,J,K,N)   - RHO_Z_C)*UU(I,J,K)*R(I)
            IF (CELL(IC)%WALL_INDEX(-1)==0) DU_M = (FX_ZZ(I-1,J,K,N) - RHO_Z_C)*UU(I-1,J,K)*R(I-1)
            IF (CELL(IC)%WALL_INDEX( 2)==0) DV_P = (FY_ZZ(I,J,K,N)   - RHO_Z_C)*VV(I,J,K)
            IF (CELL(IC)%WALL_INDEX(-2)==0) DV_M = (FY_ZZ(I,J-1,K,N) - RHO_Z_C)*VV(I,J-1,K)
            IF (CELL(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_ZZ(I,J,K,N)   - RHO_Z_C)*WW(I,J,K)
            IF (CELL(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_ZZ(I,J,K-1,N) - RHO_Z_C)*WW(I,J,K-1)
            U_DEL_Z = U_DOT_DEL_RHO_Z(I,J,K) + (DU_P-DU_M)*RDX(I)*RRN(I) + (DV_P-DV_M)*RDY_J + (DW_P-DW_M)*RDZ_K
            IF (ABS(U_DOT_DEL_RHO_Z(I,J,K))>0._EB) U_DOT_DEL_RHO_Z(I,J,K) = 0._EB
            TMP_C = TMP(I,J,K)
            ITG   = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_C)))
            H_S   = H_SENS_Z(ITG,N) + (TMP_C-REAL(ITG,EB))*(H_SENS_Z(ITG+1,N)-H_SENS_Z(ITG,N))
            DP(I,J,K) = DP(I,J,K) + (RCON_N/RSUM(I,J,K) - H_S*R_H_G(I,J,K))* &
                        ( DEL_RHO_D_DEL_Z(I,J,K,N) - U_DEL_Z )/RHOP(I,J,K)
         ENDDO
      ENDIF
   ENDDO
ENDDO
!$OMP END PARALLEL DO

END SUBROUTINE SPECIES_ADVECTION_PART_2


SUBROUTINE MERGE_PRESSURE_ZONES

INTEGER :: IW,IPZ,IOPZ
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC=>WALL(IW)
   IF (WC%BOUNDARY_TYPE/=NULL_BOUNDARY .AND. WC%BOUNDARY_TYPE/=OPEN_BOUNDARY .AND. WC%BOUNDARY_TYPE/=INTERPOLATED_BOUNDARY) CYCLE
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   IF (CELL(CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%SOLID) CYCLE
   IPZ  = PRESSURE_ZONE(BC%IIG,BC%JJG,BC%KKG)
   IOPZ = PRESSURE_ZONE(BC%II,BC%JJ,BC%KK)
   IF (IW>N_EXTERNAL_WALL_CELLS .AND. IPZ/=IOPZ) THEN
      CALL UNION_CONNECTED_ZONES(IOPZ,IPZ)
   ENDIF
   IF (WC%BOUNDARY_TYPE==OPEN_BOUNDARY) THEN
      CALL UNION_CONNECTED_ZONES(0,IPZ)
   ELSEIF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) THEN
      CALL UNION_CONNECTED_ZONES(IOPZ,IPZ)
   ENDIF
ENDDO

END SUBROUTINE MERGE_PRESSURE_ZONES


SUBROUTINE PREDICT_NORMAL_VELOCITY(IW,T,DT)

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP
INTEGER, INTENT(IN) :: IW
REAL(EB), INTENT(IN) :: T,DT
REAL(EB) :: TSI,TIME_RAMP_FACTOR
TYPE(VENTS_TYPE), POINTER :: VT
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

WC => WALL(IW)
BC => BOUNDARY_COORD(WC%BC_INDEX)
B1 => BOUNDARY_PROP1(WC%B1_INDEX)
SF => SURFACE(WC%SURF_INDEX)

PREDICT_NORMALS: IF (PREDICTOR) THEN

   WALL_CELL_TYPE: SELECT CASE (WC%BOUNDARY_TYPE)

      CASE (NULL_BOUNDARY)

         B1%U_NORMAL_S = 0._EB

      CASE (SOLID_BOUNDARY)

         IF (SF%SPECIES_BC_INDEX==SPECIFIED_MASS_FLUX .OR. SF%SPECIES_BC_INDEX==INTERPOLATED_BC .OR. &
             B1%NODE_INDEX > 0 .OR. ANY(SF%LEAK_PATH>0)) EXIT WALL_CELL_TYPE

         IF (ABS(B1%T_IGN-T_BEGIN) < SPACING(B1%T_IGN) .AND. SF%RAMP(TIME_VELO)%INDEX>=1) THEN
            TSI = T + DT
         ELSE
            TSI = T + DT - B1%T_IGN
            IF (TSI<0._EB) THEN
               B1%U_NORMAL_S = 0._EB
               EXIT WALL_CELL_TYPE
            ENDIF
         ENDIF
         TIME_RAMP_FACTOR = EVALUATE_RAMP(TSI,SF%RAMP(TIME_VELO)%INDEX,TAU=SF%RAMP(TIME_VELO)%TAU)
         B1%U_NORMAL_S = TIME_RAMP_FACTOR*B1%U_NORMAL_0

         ! Special Cases
         NEUMANN_IF: IF (SF%SPECIFIED_NORMAL_GRADIENT) THEN
            SELECT CASE(BC%IOR)
               CASE( 1); B1%U_NORMAL_S =-(U(BC%IIG,BC%JJG,BC%KKG)   + SF%VEL_GRAD/B1%RDN)
               CASE(-1); B1%U_NORMAL_S = (U(BC%IIG-1,BC%JJG,BC%KKG) + SF%VEL_GRAD/B1%RDN)
               CASE( 2); B1%U_NORMAL_S =-(V(BC%IIG,BC%JJG,BC%KKG)   + SF%VEL_GRAD/B1%RDN)
               CASE(-2); B1%U_NORMAL_S = (V(BC%IIG,BC%JJG-1,BC%KKG) + SF%VEL_GRAD/B1%RDN)
               CASE( 3); B1%U_NORMAL_S =-(W(BC%IIG,BC%JJG,BC%KKG)   + SF%VEL_GRAD/B1%RDN)
               CASE(-3); B1%U_NORMAL_S = (W(BC%IIG,BC%JJG,BC%KKG-1) + SF%VEL_GRAD/B1%RDN)
            END SELECT
         ENDIF NEUMANN_IF
         IF (ABS(SURFACE(WC%SURF_INDEX)%MASS_FLUX_TOTAL)>=TWENTY_EPSILON_EB) B1%U_NORMAL_S = &
                                                                          B1%U_NORMAL_S*RHOA/B1%RHO_F
         VENT_IF: IF (WC%VENT_INDEX>0) THEN
            VT=>VENTS(WC%VENT_INDEX)
            IF (VT%N_EDDY>0) THEN ! Synthetic Eddy Method
               SELECT CASE(BC%IOR)
                  CASE( 1); B1%U_NORMAL_S = B1%U_NORMAL_S - TIME_RAMP_FACTOR*VT%U_EDDY(BC%JJ,BC%KK)
                  CASE(-1); B1%U_NORMAL_S = B1%U_NORMAL_S + TIME_RAMP_FACTOR*VT%U_EDDY(BC%JJ,BC%KK)
                  CASE( 2); B1%U_NORMAL_S = B1%U_NORMAL_S - TIME_RAMP_FACTOR*VT%V_EDDY(BC%II,BC%KK)
                  CASE(-2); B1%U_NORMAL_S = B1%U_NORMAL_S + TIME_RAMP_FACTOR*VT%V_EDDY(BC%II,BC%KK)
                  CASE( 3); B1%U_NORMAL_S = B1%U_NORMAL_S - TIME_RAMP_FACTOR*VT%W_EDDY(BC%II,BC%JJ)
                  CASE(-3); B1%U_NORMAL_S = B1%U_NORMAL_S + TIME_RAMP_FACTOR*VT%W_EDDY(BC%II,BC%JJ)
               END SELECT
            ENDIF
         ENDIF VENT_IF

      CASE(OPEN_BOUNDARY,INTERPOLATED_BOUNDARY)

         SELECT CASE(BC%IOR)
            CASE( 1); B1%U_NORMAL_S = -U(BC%II,BC%JJ,BC%KK)
            CASE(-1); B1%U_NORMAL_S =  U(BC%II-1,BC%JJ,BC%KK)
            CASE( 2); B1%U_NORMAL_S = -V(BC%II,BC%JJ,BC%KK)
            CASE(-2); B1%U_NORMAL_S =  V(BC%II,BC%JJ-1,BC%KK)
            CASE( 3); B1%U_NORMAL_S = -W(BC%II,BC%JJ,BC%KK)
            CASE(-3); B1%U_NORMAL_S =  W(BC%II,BC%JJ,BC%KK-1)
         END SELECT

   END SELECT WALL_CELL_TYPE

   ! Calculate du/dt, dv/dt, dw/dt at external boundaries. DUNDT is only used for Neumann BCs.

   IF (IW<=N_EXTERNAL_WALL_CELLS) EXTERNAL_WALL(IW)%DUNDT = (B1%U_NORMAL_S-B1%U_NORMAL)/DT

ELSE PREDICT_NORMALS

   ! In the CORRECTOR step, the normal component of velocity, U_NORMAL, is the same as the predicted value, U_NORMAL_S.
   ! However, for species mass fluxes and HVAC, U_NORMAL is computed elsewhere (wall.f90).

   IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY .OR. (SF%SPECIES_BC_INDEX/=SPECIFIED_MASS_FLUX .AND. &
       SF%SPECIES_BC_INDEX/=INTERPOLATED_BC .AND. B1%NODE_INDEX<=0 .AND. ALL(SF%LEAK_PATH<=0))) B1%U_NORMAL = B1%U_NORMAL_S

   ! Calculate du/dt, dv/dt, dw/dt at external boundaries. DUNDT is only used for Neumann BCs. Note the second-order RK formula.

   IF (IW<=N_EXTERNAL_WALL_CELLS) EXTERNAL_WALL(IW)%DUNDT = EXTERNAL_WALL(IW)%DUNDT + 2._EB*(B1%U_NORMAL-B1%U_NORMAL_S)/DT

ENDIF PREDICT_NORMALS

END SUBROUTINE PREDICT_NORMAL_VELOCITY


!> \brief Finish computing the divergence of the flow, D, and then compute its time derivative, DDDT
!> \param DT Time step (s)
!> \param NM Mesh number

SUBROUTINE DIVERGENCE_PART_2(DT,NM)

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE COMPLEX_GEOMETRY, ONLY : CC_CGSC, CC_UNKZ, CC_SOLID, CC_CUTCFE
USE CC_SCALARS, ONLY : ADD_CUTCELL_D_PBAR_DT, ADD_LINKEDCELL_D_PBAR_DT, GET_CUTCELL_DDDT, GET_LINKED_VELOCITIES

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: DT
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: DP,RTRM
REAL(EB) :: USUM_ADD,UN_P,DIV_LOC
REAL(EB) :: RDT,TNOW,P_EQ
REAL(EB), ALLOCATABLE, DIMENSION(:,:) :: COMP_SUMS
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:) :: D_PBAR_DT_P
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:) :: PBAR_P
INTEGER :: IW,IC,I,J,K,IPZ,ROOT
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

IF (SOLID_PHASE_ONLY) RETURN
IF (PERIODIC_TEST==3) RETURN
IF (PERIODIC_TEST==4) RETURN

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

RDT = 1._EB/DT

SELECT CASE(PREDICTOR)
   CASE(.TRUE.)
      DP => DS
      PBAR_P => PBAR_S
   CASE(.FALSE.)
      DP => D
      PBAR_P => PBAR
END SELECT

R_PBAR = 1._EB/PBAR_P

RTRM => WORK1

! Adjust volume flows (USUM) of pressure ZONEs that are connected to equalize background pressure

IF (N_ZONE>0) THEN
   ALLOCATE(COMP_SUMS(4,N_ZONE))
   COMP_SUMS = 0._EB
   DO IPZ=1,N_ZONE
      ROOT = FIND_CONNECTED_ZONE_ROOT(IPZ)
      IF (ROOT==0) CYCLE
      COMP_SUMS(1,ROOT) = COMP_SUMS(1,ROOT) + PBAR_P(1,IPZ)*PSUM(IPZ)
      COMP_SUMS(2,ROOT) = COMP_SUMS(2,ROOT) + USUM(IPZ)
      COMP_SUMS(3,ROOT) = COMP_SUMS(3,ROOT) + DSUM(IPZ)
      COMP_SUMS(4,ROOT) = COMP_SUMS(4,ROOT) + PSUM(IPZ)
   ENDDO

   DO IPZ=1,N_ZONE
      ROOT = FIND_CONNECTED_ZONE_ROOT(IPZ)
      IF (ROOT==0) THEN
         P_EQ      = P_0(1)
         USUM_ADD  = PSUM(IPZ)*(PBAR_P(1,IPZ)-P_EQ)/PRESSURE_RELAX_TIME + DSUM(IPZ) - USUM(IPZ)
         USUM(IPZ) = USUM(IPZ) + USUM_ADD
      ELSEIF (ABS(COMP_SUMS(4,ROOT))>TWENTY_EPSILON_EB) THEN
         P_EQ      = COMP_SUMS(1,ROOT)/COMP_SUMS(4,ROOT)
         USUM_ADD  = PSUM(IPZ)*(PBAR_P(1,IPZ)-P_EQ)/PRESSURE_RELAX_TIME + DSUM(IPZ) - USUM(IPZ) - &
                     PSUM(IPZ)*(COMP_SUMS(3,ROOT)-COMP_SUMS(2,ROOT))/COMP_SUMS(4,ROOT)
         USUM(IPZ) = USUM(IPZ) + USUM_ADD
      ENDIF
   ENDDO
   DEALLOCATE(COMP_SUMS)
ENDIF

! Compute dP/dt for each pressure ZONE

IF_PRESSURE_ZONES: IF (N_ZONE>0) THEN

   IF (PREDICTOR) D_PBAR_DT_P => D_PBAR_DT_S
   IF (CORRECTOR) D_PBAR_DT_P => D_PBAR_DT

   ! Compute change in background pressure

   DO IPZ=1,N_ZONE
      IF (ABS(PSUM(IPZ)) > TWENTY_EPSILON_EB) D_PBAR_DT_P(IPZ) = (DSUM(IPZ) - USUM(IPZ))/PSUM(IPZ)
      IF (CORRECTOR) P_ZONE(IPZ)%DPSTAR =  D_PBAR_DT_P(IPZ)
   ENDDO

   ! Add pressure derivative to divergence

   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IPZ = PRESSURE_ZONE(I,J,K)
            IF (IPZ<1) CYCLE
            IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE
            IF (CC_IBM) THEN
               IF (CCVAR(I,J,K,CC_CGSC) == CC_SOLID) THEN
                  CYCLE
               ELSEIF(CCVAR(I,J,K,CC_CGSC) == CC_CUTCFE) THEN
                  CALL ADD_CUTCELL_D_PBAR_DT(I,J,K,PBAR_P(K,IPZ),D_PBAR_DT_P(IPZ)); CYCLE
               ELSEIF(CCVAR(I,J,K,CC_UNKZ) > 0) THEN
                  CALL ADD_LINKEDCELL_D_PBAR_DT(I,J,K,PBAR_P(K,IPZ),D_PBAR_DT_P(IPZ),RTRM(I,J,K),DP(I,J,K)); CYCLE
               ENDIF
            ENDIF
            DP(I,J,K) = DP(I,J,K) - (R_PBAR(K,IPZ)-RTRM(I,J,K))*D_PBAR_DT_P(IPZ)
         ENDDO
      ENDDO
   ENDDO

ENDIF IF_PRESSURE_ZONES

! Zero out divergence in solid cells

SOLID_LOOP: DO IC=1,CELL_COUNT(NM)
   IF (.NOT.CELL(IC)%SOLID) CYCLE SOLID_LOOP
   I = CELL(IC)%I
   J = CELL(IC)%J
   K = CELL(IC)%K
   DP(I,J,K) = 0._EB
ENDDO SOLID_LOOP

! Zero out CC_IBM solid cells:
IF (CC_IBM) THEN
   T_USED(2)=T_USED(2)+CURRENT_TIME()-TNOW
   DO K=1,KBAR
      DO J=1,JBAR
         DO I=1,IBAR
            IF (CCVAR(I,J,K,CC_CGSC) /= CC_SOLID) CYCLE
            DP(I,J,K) = 0._EB
         ENDDO
      ENDDO
   ENDDO
   CALL GET_LINKED_VELOCITIES(NM,CORRECTOR,CMP_FLG=.FALSE.)
   TNOW=CURRENT_TIME()
ENDIF

! Specify divergence in boundary cells to account for volume being generated at the walls

BC_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE BC_LOOP
   BC=>BOUNDARY_COORD(WC%BC_INDEX)
   SELECT CASE (WC%BOUNDARY_TYPE)
      CASE (SOLID_BOUNDARY)
         IF (.NOT.CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK))%SOLID) CYCLE BC_LOOP
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         IF (PREDICTOR) THEN
            UN_P = B1%U_NORMAL_S
         ELSE
            UN_P = B1%U_NORMAL
         ENDIF
         SELECT CASE(BC%IOR)
            CASE( 1)
               DP(BC%II,BC%JJ,BC%KK) = DP(BC%II,BC%JJ,BC%KK) - UN_P*RDX(BC%II)*RRN(BC%II)*R(BC%II)
            CASE(-1)
               DP(BC%II,BC%JJ,BC%KK) = DP(BC%II,BC%JJ,BC%KK) - UN_P*RDX(BC%II)*RRN(BC%II)*R(BC%II-1)
            CASE( 2)
               DP(BC%II,BC%JJ,BC%KK) = DP(BC%II,BC%JJ,BC%KK) - UN_P*RDY(BC%JJ)
            CASE(-2)
               DP(BC%II,BC%JJ,BC%KK) = DP(BC%II,BC%JJ,BC%KK) - UN_P*RDY(BC%JJ)
            CASE( 3)
               DP(BC%II,BC%JJ,BC%KK) = DP(BC%II,BC%JJ,BC%KK) - UN_P*RDZ(BC%KK)
            CASE(-3)
               DP(BC%II,BC%JJ,BC%KK) = DP(BC%II,BC%JJ,BC%KK) - UN_P*RDZ(BC%KK)
         END SELECT
      CASE (OPEN_BOUNDARY,MIRROR_BOUNDARY,INTERPOLATED_BOUNDARY)
         DP(BC%II,BC%JJ,BC%KK) = DP(BC%IIG,BC%JJG,BC%KKG)
   END SELECT
ENDDO BC_LOOP

! Compute time derivative of the divergence, dD/dt

IF (PREDICTOR) THEN
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,DIV_LOC) IF(IBAR*JBAR*KBAR>=16384)
   DO K = 1,KBAR
      DO J = 1,JBAR
         DO I = 1,IBAR
            DIV_LOC = (R(I)*U(I,J,K)-R(I-1)*U(I-1,J,K))*RDX(I)*RRN(I) + (V(I,J,K)-V(I,J-1,K))*RDY(J) + &
                      (W(I,J,K)-W(I,J,K-1))*RDZ(K)
            DDDT(I,J,K) = (DP(I,J,K)-DIV_LOC)*RDT
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ELSEIF (CORRECTOR) THEN
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,DIV_LOC) IF(IBAR*JBAR*KBAR>=16384)
   DO K = 1,KBAR
      DO J = 1,JBAR
         DO I = 1,IBAR
            DIV_LOC = (R(I)*U(I,J,K) -R(I-1)*U(I-1,J,K)) *RDX(I)*RRN(I) + (V(I,J,K)- V(I,J-1,K)) *RDY(J) + &
                      (W(I,J,K) -W(I,J,K-1)) *RDZ(K) &
                    + (R(I)*US(I,J,K)-R(I-1)*US(I-1,J,K))*RDX(I)*RRN(I) + (VS(I,J,K)-VS(I,J-1,K))*RDY(J) + &
                      (WS(I,J,K)-WS(I,J,K-1))*RDZ(K)
            DDDT(I,J,K) = (2._EB*DP(I,J,K)-DIV_LOC)*RDT
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO
ENDIF

T_USED(2)=T_USED(2)+CURRENT_TIME()-TNOW

IF(CC_IBM) CALL GET_CUTCELL_DDDT(DT,NM)

END SUBROUTINE DIVERGENCE_PART_2


SUBROUTINE CHECK_DIVERGENCE(NM)

! Computes maximum velocity divergence

USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
INTEGER, INTENT(IN) :: NM
INTEGER  :: I,J,K,IRM_LOC,JRM_LOC,KRM_LOC,IMX_LOC,JMX_LOC,KMX_LOC,IMN_LOC,JMN_LOC,KMN_LOC
REAL(EB) :: DIV,RES,TNOW,RESMAX_LOC,DIVMX_LOC,DIVMN_LOC
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: UU,VV,WW,DP

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

IF (PREDICTOR) THEN
   UU=>US
   VV=>VS
   WW=>WS
   DP=>DS
ELSEIF (CORRECTOR) THEN
   UU=>U
   VV=>V
   WW=>W
   DP=>D
ENDIF

IF(STORE_CARTESIAN_DIVERGENCE) CARTVELDIV = DP

RESMAX = 0._EB
DIVMX  = -10000._EB
DIVMN  =  10000._EB
IMX    = 0
JMX    = 0
KMX    = 0

!$OMP PARALLEL PRIVATE(I,J,K,DIV,RES,RESMAX_LOC,DIVMX_LOC,DIVMN_LOC, &
!$OMP& IRM_LOC,JRM_LOC,KRM_LOC,IMX_LOC,JMX_LOC,KMX_LOC,IMN_LOC,JMN_LOC,KMN_LOC) &
!$OMP& SHARED(RESMAX,DIVMX,DIVMN,IRM,JRM,KRM,IMX,JMX,KMX,IMN,JMN,KMN) IF(IBAR*JBAR*KBAR>=16384)
RESMAX_LOC = -1._EB
DIVMX_LOC  = -10000._EB
DIVMN_LOC  =  10000._EB
IRM_LOC = 0; JRM_LOC = 0; KRM_LOC = 0
IMX_LOC = 0; JMX_LOC = 0; KMX_LOC = 0
IMN_LOC = 0; JMN_LOC = 0; KMN_LOC = 0

!$OMP DO SCHEDULE(STATIC)
DO K=1,KBAR
   DO J=1,JBAR
      LOOP1: DO I=1,IBAR
         IF (CELL(CELL_INDEX(I,J,K))%SOLID) CYCLE LOOP1
         SELECT CASE(CYLINDRICAL)
            CASE(.FALSE.)
               DIV = (UU(I,J,K)-UU(I-1,J,K))*RDX(I) + &
                     (VV(I,J,K)-VV(I,J-1,K))*RDY(J) + &
                     (WW(I,J,K)-WW(I,J,K-1))*RDZ(K)
            CASE(.TRUE.)
               DIV = (R(I)*UU(I,J,K)-R(I-1)*UU(I-1,J,K))*RDX(I)*RRN(I) +  &
                     (WW(I,J,K)-WW(I,J,K-1))*RDZ(K)
         END SELECT
         IF(STORE_CARTESIAN_DIVERGENCE) CARTVELDIV(I,J,K) = DIV
         RES = ABS(DIV-DP(I,J,K))
         IF (RES>=RESMAX_LOC) THEN
            RESMAX_LOC = RES
            IRM_LOC=I
            JRM_LOC=J
            KRM_LOC=K
         ENDIF
         IF (DIV>=DIVMX_LOC) THEN
            DIVMX_LOC = DIV
            IMX_LOC=I
            JMX_LOC=J
            KMX_LOC=K
         ENDIF
         IF (DIV<DIVMN_LOC) THEN
            DIVMN_LOC = DIV
            IMN_LOC=I
            JMN_LOC=J
            KMN_LOC=K
         ENDIF
      ENDDO LOOP1
   ENDDO
ENDDO
!$OMP END DO

!$OMP CRITICAL
IF (RESMAX_LOC>=RESMAX .AND. IRM_LOC>0) THEN
   RESMAX = RESMAX_LOC
   IRM = IRM_LOC; JRM = JRM_LOC; KRM = KRM_LOC
ENDIF
IF (DIVMX_LOC>=DIVMX .AND. IMX_LOC>0) THEN
   DIVMX = DIVMX_LOC
   IMX = IMX_LOC; JMX = JMX_LOC; KMX = KMX_LOC
ENDIF
IF (DIVMN_LOC<DIVMN .AND. IMN_LOC>0) THEN
   DIVMN = DIVMN_LOC
   IMN = IMN_LOC; JMN = JMN_LOC; KMN = KMN_LOC
ENDIF
!$OMP END CRITICAL
!$OMP END PARALLEL

T_USED(2)=T_USED(2)+CURRENT_TIME()-TNOW
END SUBROUTINE CHECK_DIVERGENCE


LOGICAL FUNCTION DIVG_USE_ZSLAB_FUSION()

CHARACTER(LEN=16) :: ENV_VAL
INTEGER :: ENV_LEN,ENV_STAT

IF (.NOT.DIVG_ZSLAB_ENV_CHECKED) THEN
   DIVG_ZSLAB_ENV_CHECKED = .TRUE.
   DIVG_ZSLAB_ENABLED     = .TRUE.
   CALL GET_ENVIRONMENT_VARIABLE('FDS_ZSLAB_FUSION',ENV_VAL,LENGTH=ENV_LEN,STATUS=ENV_STAT)
   IF (ENV_STAT==0 .AND. ENV_LEN>0) THEN
      SELECT CASE(TRIM(ADJUSTL(ENV_VAL)))
         CASE('0','false','FALSE','off','OFF','no','NO')
            DIVG_ZSLAB_ENABLED = .FALSE.
         CASE('1','true','TRUE','on','ON','yes','YES')
            DIVG_ZSLAB_ENABLED = .TRUE.
      END SELECT
   ENDIF
ENDIF

DIVG_USE_ZSLAB_FUSION = DIVG_ZSLAB_ENABLED

END FUNCTION DIVG_USE_ZSLAB_FUSION


LOGICAL FUNCTION DIVG_CAN_USE_ADV_ZSLAB()

INTEGER :: N

DIVG_CAN_USE_ADV_ZSLAB = .FALSE.
IF (.NOT.DIVG_USE_ZSLAB_FUSION()) RETURN
IF (CC_IBM .OR. CYLINDRICAL) RETURN
IF (IBAR < 1 .OR. JBAR < 1 .OR. KBAR < 1) RETURN

SELECT CASE (I_FLUX_LIMITER)
   CASE (CENTRAL_LIMITER,GODUNOV_LIMITER,SUPERBEE_LIMITER,MINMOD_LIMITER,CHARM_LIMITER)
   CASE DEFAULT
      RETURN
END SELECT

DO N=1,IBAR-1
   IF (ABS(DX(N+1)-DX(N)) > 1.E-12_EB*MAX(DX(N),DX(N+1))) RETURN
ENDDO
DO N=1,JBAR-1
   IF (ABS(DY(N+1)-DY(N)) > 1.E-12_EB*MAX(DY(N),DY(N+1))) RETURN
ENDDO
DO N=1,KBAR-1
   IF (ABS(DZ(N+1)-DZ(N)) > 1.E-12_EB*MAX(DZ(N),DZ(N+1))) RETURN
ENDDO

DIVG_CAN_USE_ADV_ZSLAB = .TRUE.

END FUNCTION DIVG_CAN_USE_ADV_ZSLAB


SUBROUTINE DIVG_ENSURE_THREAD_POOL(NEED_BUF)

INTEGER, INTENT(IN) :: NEED_BUF
INTEGER :: MAX_THREADS,T_IDX

MAX_THREADS = 1
!$ MAX_THREADS = MAX(1, OMP_GET_MAX_THREADS())

IF (.NOT.ALLOCATED(DIVG_ZSLAB_POOL)) THEN
   ALLOCATE(DIVG_ZSLAB_POOL(0:MAX_THREADS-1))
ELSEIF (UBOUND(DIVG_ZSLAB_POOL,1) < MAX_THREADS-1) THEN
   DEALLOCATE(DIVG_ZSLAB_POOL)
   ALLOCATE(DIVG_ZSLAB_POOL(0:MAX_THREADS-1))
ENDIF
DO T_IDX=0,MAX_THREADS-1
   IF (.NOT.ALLOCATED(DIVG_ZSLAB_POOL(T_IDX)%BUF)) THEN
      ALLOCATE(DIVG_ZSLAB_POOL(T_IDX)%BUF(NEED_BUF))
   ELSEIF (SIZE(DIVG_ZSLAB_POOL(T_IDX)%BUF) < NEED_BUF) THEN
      DEALLOCATE(DIVG_ZSLAB_POOL(T_IDX)%BUF)
      ALLOCATE(DIVG_ZSLAB_POOL(T_IDX)%BUF(NEED_BUF))
   ENDIF
ENDDO

END SUBROUTINE DIVG_ENSURE_THREAD_POOL


SUBROUTINE DIVG_ENSURE_WALL_POOL(NM,NW)

INTEGER, INTENT(IN) :: NM,NW
INTEGER :: SZ

SZ = MAX(1,NW)
IF (.NOT.ALLOCATED(DIVG_WALL_POOL)) ALLOCATE(DIVG_WALL_POOL(1:NMESHES))
IF (.NOT.ALLOCATED(DIVG_WALL_POOL(NM)%D_WALL)) THEN
   ALLOCATE(DIVG_WALL_POOL(NM)%D_WALL(SZ),DIVG_WALL_POOL(NM)%D_OFF_M(SZ),DIVG_WALL_POOL(NM)%D_OFF_P(SZ), &
            DIVG_WALL_POOL(NM)%W_ACT(SZ),DIVG_WALL_POOL(NM)%W_K(SZ),DIVG_WALL_POOL(NM)%O_I(SZ), &
            DIVG_WALL_POOL(NM)%O_J(SZ),DIVG_WALL_POOL(NM)%O_K(SZ),DIVG_WALL_POOL(NM)%O_AX(SZ))
ELSEIF (SIZE(DIVG_WALL_POOL(NM)%D_WALL) < SZ) THEN
   DEALLOCATE(DIVG_WALL_POOL(NM)%D_WALL,DIVG_WALL_POOL(NM)%D_OFF_M,DIVG_WALL_POOL(NM)%D_OFF_P, &
              DIVG_WALL_POOL(NM)%W_ACT,DIVG_WALL_POOL(NM)%W_K,DIVG_WALL_POOL(NM)%O_I, &
              DIVG_WALL_POOL(NM)%O_J,DIVG_WALL_POOL(NM)%O_K,DIVG_WALL_POOL(NM)%O_AX)
   ALLOCATE(DIVG_WALL_POOL(NM)%D_WALL(SZ),DIVG_WALL_POOL(NM)%D_OFF_M(SZ),DIVG_WALL_POOL(NM)%D_OFF_P(SZ), &
            DIVG_WALL_POOL(NM)%W_ACT(SZ),DIVG_WALL_POOL(NM)%W_K(SZ),DIVG_WALL_POOL(NM)%O_I(SZ), &
            DIVG_WALL_POOL(NM)%O_J(SZ),DIVG_WALL_POOL(NM)%O_K(SZ),DIVG_WALL_POOL(NM)%O_AX(SZ))
ENDIF

END SUBROUTINE DIVG_ENSURE_WALL_POOL


!> \brief Fused rolling Z-slab species diffusive heat & mass divergence (eliminates 3D WORK5..WORK7)

SUBROUTINE DIVG_SPECIES_DIFF_ZSLAB(NM,M_CUR)

INTEGER, INTENT(IN) :: NM
TYPE(MESH_TYPE), INTENT(INOUT), TARGET :: M_CUR

INTEGER :: N_TOT,N_TR,N_LOW,NW,IW,N,N_ZZ_MAX,ITMP,ITG,TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI
INTEGER :: O1,O2,O3,O4,NEED_BUF,FI,FJ,FK,II,JJ,KK,IIG,JJG,KKG,IOR
REAL(EB) :: RHO_D_DZDN,UN_P,TMP_F_GAS,TMP_M,H_WALL,H_MID,DH_FLUX,RF_SIGN,SUM_TR
REAL(EB) :: RHO_D_DZDN_ARR(1:N_TOTAL_SCALARS)
REAL(EB), POINTER, CONTIGUOUS :: DP(:,:,:),ZZP_P(:,:,:,:)
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

N_TOT = N_TOTAL_SCALARS
N_TR  = N_TRACKED_SPECIES
N_LOW = LBOUND(M_CUR%SWORK1,4)
NW    = N_EXTERNAL_WALL_CELLS + N_INTERNAL_WALL_CELLS

IF (PREDICTOR) THEN
   DP    => M_CUR%DS
   ZZP_P => M_CUR%ZZS
ELSE
   DP    => M_CUR%D
   ZZP_P => M_CUR%ZZ
ENDIF

! Step 1: Update B1%RHO_D_DZDN_F and overwrite SWORK1..3 at solid/mirror walls (once across all species)

!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(IW,WC,BC,B1,N_ZZ_MAX,N,RHO_D_DZDN_ARR,SUM_TR,RHO_D_DZDN) IF(NW>=512)
WALL_DIFF_PREP: DO IW=1,NW
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. &
       WC%BOUNDARY_TYPE==OPEN_BOUNDARY .OR. &
       WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE WALL_DIFF_PREP
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)

   N_ZZ_MAX = MAXLOC(B1%ZZ_F(1:N_TR),1)
   SUM_TR   = 0._EB
   DO N=1,N_TOT
      RHO_D_DZDN_ARR(N) = 2._EB*B1%RHO_D_F(N)*(ZZP_P(BC%IIG,BC%JJG,BC%KKG,N)-B1%ZZ_F(N))*B1%RDN
      IF (N <= N_TR .AND. N /= N_ZZ_MAX) SUM_TR = SUM_TR + RHO_D_DZDN_ARR(N)
   ENDDO
   RHO_D_DZDN_ARR(N_ZZ_MAX) = -SUM_TR
   B1%RHO_D_DZDN_F(1:N_TOT) = RHO_D_DZDN_ARR(1:N_TOT)

   IF (WC%THIN) THEN
      IF (BC%IOR > 0) THEN
         SELECT CASE(BC%IOR)
            CASE(1); M_CUR%SWORK1(BC%IIG-1,BC%JJG  ,BC%KKG  ,1:N_TOT) = 0._EB
            CASE(2); M_CUR%SWORK2(BC%IIG  ,BC%JJG-1,BC%KKG  ,1:N_TOT) = 0._EB
            CASE(3); M_CUR%SWORK3(BC%IIG  ,BC%JJG  ,BC%KKG-1,1:N_TOT) = 0._EB
         END SELECT
      ENDIF
      CYCLE WALL_DIFF_PREP
   ENDIF

   SELECT CASE(BC%IOR)
      CASE( 1); M_CUR%SWORK1(BC%IIG-1,BC%JJG  ,BC%KKG  ,1:N_TOT) =  RHO_D_DZDN_ARR(1:N_TOT)
      CASE(-1); M_CUR%SWORK1(BC%IIG  ,BC%JJG  ,BC%KKG  ,1:N_TOT) = -RHO_D_DZDN_ARR(1:N_TOT)
      CASE( 2); M_CUR%SWORK2(BC%IIG  ,BC%JJG-1,BC%KKG  ,1:N_TOT) =  RHO_D_DZDN_ARR(1:N_TOT)
      CASE(-2); M_CUR%SWORK2(BC%IIG  ,BC%JJG  ,BC%KKG  ,1:N_TOT) = -RHO_D_DZDN_ARR(1:N_TOT)
      CASE( 3); M_CUR%SWORK3(BC%IIG  ,BC%JJG  ,BC%KKG-1,1:N_TOT) =  RHO_D_DZDN_ARR(1:N_TOT)
      CASE(-3); M_CUR%SWORK3(BC%IIG  ,BC%JJG  ,BC%KKG  ,1:N_TOT) = -RHO_D_DZDN_ARR(1:N_TOT)
   END SELECT
ENDDO WALL_DIFF_PREP
!$OMP END PARALLEL DO

! Step 2: Single rolling Z-slab pass computing DEL_RHO_D_DEL_Z and DP += div(h_n * rho*D*grad Z_n) (zero WORK5..7)

O1 = 1
O2 = O1 + IBAR*JBAR*N_TOT                       ! HZ_PRV(1:IBAR,1:JBAR,1:N_TOT)
O3 = O2 + (IBAR + 1)*N_TOT                      ! HX_R(0:IBAR,1:N_TOT)
O4 = O3 + IBAR*N_TOT                            ! HY_PRV(1:IBAR,1:N_TOT)
NEED_BUF = O4 + IBAR*N_TOT - 1                  ! HY_CUR(1:IBAR,1:N_TOT)
CALL DIVG_ENSURE_THREAD_POOL(NEED_BUF)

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
   CALL DIVG_SPECIES_DIFF_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_LOW,N_TOT,I_MAX_TEMP, &
      M_CUR%TMP,H_SENS_Z,M_CUR%SWORK1,M_CUR%SWORK2,M_CUR%SWORK3,M_CUR%RDX,M_CUR%RDY,M_CUR%RDZ,M_CUR%R,M_CUR%RRN, &
      M_CUR%DEL_RHO_D_DEL_Z,DP, &
      DIVG_ZSLAB_POOL(TID)%BUF(O1:O2-1),DIVG_ZSLAB_POOL(TID)%BUF(O2:O3-1), &
      DIVG_ZSLAB_POOL(TID)%BUF(O3:O4-1),DIVG_ZSLAB_POOL(TID)%BUF(O4:NEED_BUF))
ENDIF
!$OMP END PARALLEL

! Step 3: Exact boundary enthalpy temperature correction for non-thin walls + thin-wall terms

WALL_DIFF_FIX: DO IW=1,NW
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. &
       WC%BOUNDARY_TYPE==OPEN_BOUNDARY .OR. &
       WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE WALL_DIFF_FIX
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   II = BC%II ; JJ = BC%JJ ; KK = BC%KK
   IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
   IOR = BC%IOR

   IF (PREDICTOR) THEN
      UN_P = B1%U_NORMAL_S
   ELSE
      UN_P = B1%U_NORMAL
   ENDIF
   IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. UN_P>0._EB) THEN
      TMP_F_GAS = M_CUR%TMP(IIG,JJG,KKG)
   ELSE
      TMP_F_GAS = B1%TMP_F
   ENDIF
   ITMP = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_F_GAS)))

   IF (WC%THIN) THEN
      IF (IW > N_EXTERNAL_WALL_CELLS) THEN
         DO N=1,N_TOT
            RHO_D_DZDN = B1%RHO_D_DZDN_F(N)
            H_WALL = H_SENS_Z(ITMP,N) + (TMP_F_GAS - REAL(ITMP,EB))*(H_SENS_Z(ITMP+1,N) - H_SENS_Z(ITMP,N))
            SELECT CASE(IOR)
               CASE( 1)
                  M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) = M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) - &
                                                         R(IIG-1)*RHO_D_DZDN*RDX(IIG)*RRN(IIG)
                  DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) - R(IIG-1)*RHO_D_DZDN*H_WALL*RDX(IIG)*RRN(IIG)
               CASE(-1)
                  M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) = M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) - &
                                                         R(IIG)*RHO_D_DZDN*RDX(IIG)*RRN(IIG)
                  DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) - R(IIG)*RHO_D_DZDN*H_WALL*RDX(IIG)*RRN(IIG)
               CASE( 2,-2)
                  M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) = M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) - RHO_D_DZDN*RDY(JJG)
                  DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) - RHO_D_DZDN*H_WALL*RDY(JJG)
               CASE( 3,-3)
                  M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) = M_CUR%DEL_RHO_D_DEL_Z(IIG,JJG,KKG,N) - RHO_D_DZDN*RDZ(KKG)
                  DP(IIG,JJG,KKG) = DP(IIG,JJG,KKG) - RHO_D_DZDN*H_WALL*RDZ(KKG)
            END SELECT
         ENDDO
      ENDIF
      CYCLE WALL_DIFF_FIX
   ENDIF

   ! Non-thin wall: Z-slab evaluated face enthalpy at 0.5*(TMP(c_-)+TMP(c_+)) instead of TMP_F_GAS
   SELECT CASE(IOR)
      CASE( 1); FI = IIG-1 ; FJ = JJG   ; FK = KKG   ; TMP_M = 0.5_EB*(M_CUR%TMP(FI+1,FJ,FK)+M_CUR%TMP(FI,FJ,FK)) ; RF_SIGN =  1._EB
      CASE(-1); FI = IIG   ; FJ = JJG   ; FK = KKG   ; TMP_M = 0.5_EB*(M_CUR%TMP(FI+1,FJ,FK)+M_CUR%TMP(FI,FJ,FK)) ; RF_SIGN = -1._EB
      CASE( 2); FI = IIG   ; FJ = JJG-1 ; FK = KKG   ; TMP_M = 0.5_EB*(M_CUR%TMP(FI,FJ+1,FK)+M_CUR%TMP(FI,FJ,FK)) ; RF_SIGN =  1._EB
      CASE(-2); FI = IIG   ; FJ = JJG   ; FK = KKG   ; TMP_M = 0.5_EB*(M_CUR%TMP(FI,FJ+1,FK)+M_CUR%TMP(FI,FJ,FK)) ; RF_SIGN = -1._EB
      CASE( 3); FI = IIG   ; FJ = JJG   ; FK = KKG-1 ; TMP_M = 0.5_EB*(M_CUR%TMP(FI,FJ,FK+1)+M_CUR%TMP(FI,FJ,FK)) ; RF_SIGN =  1._EB
      CASE(-3); FI = IIG   ; FJ = JJG   ; FK = KKG   ; TMP_M = 0.5_EB*(M_CUR%TMP(FI,FJ,FK+1)+M_CUR%TMP(FI,FJ,FK)) ; RF_SIGN = -1._EB
   END SELECT
   ITG = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_M)))
   DH_FLUX = 0._EB
   DO N=1,N_TOT
      H_WALL = H_SENS_Z(ITMP,N) + (TMP_F_GAS - REAL(ITMP,EB))*(H_SENS_Z(ITMP+1,N) - H_SENS_Z(ITMP,N))
      H_MID  = H_SENS_Z(ITG ,N) + (TMP_M     - REAL(ITG ,EB))*(H_SENS_Z(ITG +1,N) - H_SENS_Z(ITG ,N))
      DH_FLUX = DH_FLUX + (H_WALL - H_MID)*(RF_SIGN*B1%RHO_D_DZDN_F(N))
   ENDDO

   SELECT CASE(ABS(IOR))
      CASE(1)
         IF (FI>=1 .AND. FI<=IBAR .AND. FJ>=1 .AND. FJ<=JBAR .AND. FK>=1 .AND. FK<=KBAR) &
            DP(FI,FJ,FK) = DP(FI,FJ,FK) + R(FI)*DH_FLUX*RDX(FI)*RRN(FI)
         IF (FI+1>=1 .AND. FI+1<=IBAR .AND. FJ>=1 .AND. FJ<=JBAR .AND. FK>=1 .AND. FK<=KBAR) &
            DP(FI+1,FJ,FK) = DP(FI+1,FJ,FK) - R(FI)*DH_FLUX*RDX(FI+1)*RRN(FI+1)
      CASE(2)
         IF (FI>=1 .AND. FI<=IBAR .AND. FJ>=1 .AND. FJ<=JBAR .AND. FK>=1 .AND. FK<=KBAR) &
            DP(FI,FJ,FK) = DP(FI,FJ,FK) + DH_FLUX*RDY(FJ)
         IF (FI>=1 .AND. FI<=IBAR .AND. FJ+1>=1 .AND. FJ+1<=JBAR .AND. FK>=1 .AND. FK<=KBAR) &
            DP(FI,FJ+1,FK) = DP(FI,FJ+1,FK) - DH_FLUX*RDY(FJ+1)
      CASE(3)
         IF (FI>=1 .AND. FI<=IBAR .AND. FJ>=1 .AND. FJ<=JBAR .AND. FK>=1 .AND. FK<=KBAR) &
            DP(FI,FJ,FK) = DP(FI,FJ,FK) + DH_FLUX*RDZ(FK)
         IF (FI>=1 .AND. FI<=IBAR .AND. FJ>=1 .AND. FJ<=JBAR .AND. FK+1>=1 .AND. FK+1<=KBAR) &
            DP(FI,FJ,FK+1) = DP(FI,FJ,FK+1) - DH_FLUX*RDZ(FK+1)
   END SELECT
ENDDO WALL_DIFF_FIX

! Silence unused NM warning cleanly
IF (NM < 0) RETURN

END SUBROUTINE DIVG_SPECIES_DIFF_ZSLAB


PURE SUBROUTINE DIVG_SPECIES_DIFF_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_LOW,N_TOT,IMAX_T, &
   TMP_ARR,HS_TAB,RD_X,RD_Y,RD_Z,RDX,RDY,RDZ,R_RAD,RRN,DEL_RDZ,DP,HZ_PRV,HX_R,HY_PRV,HY_CUR)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_LOW,N_TOT,IMAX_T
REAL(EB), INTENT(IN) :: TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: HS_TAB(0:IMAX_T,1:N_TOT)
REAL(EB), INTENT(IN) :: RD_X(0:IBP1,0:JBP1,0:KBP1,N_LOW:N_TOT)
REAL(EB), INTENT(IN) :: RD_Y(0:IBP1,0:JBP1,0:KBP1,N_LOW:N_TOT)
REAL(EB), INTENT(IN) :: RD_Z(0:IBP1,0:JBP1,0:KBP1,N_LOW:N_TOT)
REAL(EB), INTENT(IN) :: RDX(0:IBP1),RDY(0:JBP1),RDZ(0:KBP1),R_RAD(0:IBAR),RRN(0:IBP1)
REAL(EB), INTENT(INOUT) :: DEL_RDZ(0:IBP1,0:JBP1,0:KBP1,1:N_TOT)
REAL(EB), INTENT(INOUT) :: DP(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: HZ_PRV(1:IBAR,1:JBAR,1:N_TOT)
REAL(EB), INTENT(INOUT) :: HX_R(0:IBAR,1:N_TOT),HY_PRV(1:IBAR,1:N_TOT),HY_CUR(1:IBAR,1:N_TOT)

INTEGER :: I,J,K,K0,N
INTEGER :: ITX(0:IBAR),ITY(1:IBAR),ITZ(1:IBAR)
REAL(EB) :: FRX(0:IBAR),FRY(1:IBAR),FRZ(1:IBAR),DP_ADD_R(1:IBAR),HX_1D(0:IBAR),RRX(1:IBAR)
REAL(EB) :: TG,HS_V,HY_C,HZ_C,RDY_J,RDZ_K,RRX_I
LOGICAL :: IS_CART

IF (KBAR < 0) RETURN
! Silence unused HX_R/HY_CUR buffer args cleanly
IF (SIZE(HX_R) < 0 .OR. SIZE(HY_CUR) < 0) RETURN
IS_CART = (.NOT.CYLINDRICAL)
DO I=1,IBAR
   RRX(I) = RDX(I)*RRN(I)
ENDDO

! Prime bottom face plane K0 = K_LO - 1 for HZ_PRV (row-strip N-outer, I-inner stride-1)
K0 = K_LO - 1
DO J=1,JBAR
   DO I=1,IBAR
      TG     = 0.5_EB*(TMP_ARR(I,J,K0+1) + TMP_ARR(I,J,K0))
      ITZ(I) = MIN(IMAX_T-1,MAX(0,INT(TG)))
      FRZ(I) = TG - REAL(ITZ(I),EB)
   ENDDO
   DO N=1,N_TOT
      DO I=1,IBAR
         HS_V = HS_TAB(ITZ(I),N) + FRZ(I)*(HS_TAB(ITZ(I)+1,N) - HS_TAB(ITZ(I),N))
         HZ_PRV(I,J,N) = HS_V*RD_Z(I,J,K0,N)
      ENDDO
   ENDDO
ENDDO

DO K=K_LO,K_HI
   RDZ_K = RDZ(K)

   ! Prime Y-face row J = 0 at plane K (N-outer, I-inner)
   DO I=1,IBAR
      TG     = 0.5_EB*(TMP_ARR(I,1,K) + TMP_ARR(I,0,K))
      ITY(I) = MIN(IMAX_T-1,MAX(0,INT(TG)))
      FRY(I) = TG - REAL(ITY(I),EB)
   ENDDO
   DO N=1,N_TOT
      DO I=1,IBAR
         HS_V = HS_TAB(ITY(I),N) + FRY(I)*(HS_TAB(ITY(I)+1,N) - HS_TAB(ITY(I),N))
         HY_PRV(I,N) = HS_V*RD_Y(I,0,K,N)
      ENDDO
   ENDDO

   DO J=1,JBAR
      RDY_J = RDY(J)

      DO I=0,IBAR
         TG     = 0.5_EB*(TMP_ARR(I+1,J,K) + TMP_ARR(I,J,K))
         ITX(I) = MIN(IMAX_T-1,MAX(0,INT(TG)))
         FRX(I) = TG - REAL(ITX(I),EB)
      ENDDO
      DO I=1,IBAR
         TG     = 0.5_EB*(TMP_ARR(I,J+1,K) + TMP_ARR(I,J,K))
         ITY(I) = MIN(IMAX_T-1,MAX(0,INT(TG)))
         FRY(I) = TG - REAL(ITY(I),EB)
         TG     = 0.5_EB*(TMP_ARR(I,J,K+1) + TMP_ARR(I,J,K))
         ITZ(I) = MIN(IMAX_T-1,MAX(0,INT(TG)))
         FRZ(I) = TG - REAL(ITZ(I),EB)
         DP_ADD_R(I) = 0._EB
      ENDDO

      ! Row-strip N-outer, I-inner: 100% contiguous stride-1 RD_X/Y/Z and DEL_RDZ!
      IF (IS_CART) THEN
         DO N=1,N_TOT
            DO I=0,IBAR
               HS_V     = HS_TAB(ITX(I),N) + FRX(I)*(HS_TAB(ITX(I)+1,N) - HS_TAB(ITX(I),N))
               HX_1D(I) = HS_V*RD_X(I,J,K,N)
            ENDDO
            DO I=1,IBAR
               HS_V  = HS_TAB(ITY(I),N) + FRY(I)*(HS_TAB(ITY(I)+1,N) - HS_TAB(ITY(I),N))
               HY_C  = HS_V*RD_Y(I,J,K,N)
               HS_V  = HS_TAB(ITZ(I),N) + FRZ(I)*(HS_TAB(ITZ(I)+1,N) - HS_TAB(ITZ(I),N))
               HZ_C  = HS_V*RD_Z(I,J,K,N)
               RRX_I = RDX(I)
               DP_ADD_R(I) = DP_ADD_R(I) + (HX_1D(I) - HX_1D(I-1))*RRX_I + &
                                           (HY_C     - HY_PRV(I,N))*RDY_J + &
                                           (HZ_C     - HZ_PRV(I,J,N))*RDZ_K
               DEL_RDZ(I,J,K,N) = (RD_X(I,J,K,N) - RD_X(I-1,J,K,N))*RRX_I + &
                                  (RD_Y(I,J,K,N) - RD_Y(I,J-1,K,N))*RDY_J + &
                                  (RD_Z(I,J,K,N) - RD_Z(I,J,K-1,N))*RDZ_K
               HY_PRV(I,N)   = HY_C
               HZ_PRV(I,J,N) = HZ_C
            ENDDO
         ENDDO
      ELSE
         DO N=1,N_TOT
            DO I=0,IBAR
               HS_V     = HS_TAB(ITX(I),N) + FRX(I)*(HS_TAB(ITX(I)+1,N) - HS_TAB(ITX(I),N))
               HX_1D(I) = HS_V*RD_X(I,J,K,N)
            ENDDO
            DO I=1,IBAR
               HS_V  = HS_TAB(ITY(I),N) + FRY(I)*(HS_TAB(ITY(I)+1,N) - HS_TAB(ITY(I),N))
               HY_C  = HS_V*RD_Y(I,J,K,N)
               HS_V  = HS_TAB(ITZ(I),N) + FRZ(I)*(HS_TAB(ITZ(I)+1,N) - HS_TAB(ITZ(I),N))
               HZ_C  = HS_V*RD_Z(I,J,K,N)
               RRX_I = RRX(I)
               DP_ADD_R(I) = DP_ADD_R(I) + (R_RAD(I)*HX_1D(I) - R_RAD(I-1)*HX_1D(I-1))*RRX_I + &
                                           (HY_C              - HY_PRV(I,N)          )*RDY_J + &
                                           (HZ_C              - HZ_PRV(I,J,N)        )*RDZ_K
               DEL_RDZ(I,J,K,N) = (R_RAD(I)*RD_X(I,J,K,N) - R_RAD(I-1)*RD_X(I-1,J,K,N))*RRX_I + &
                                  (RD_Y(I,J,K,N)          - RD_Y(I,J-1,K,N)           )*RDY_J + &
                                  (RD_Z(I,J,K,N)          - RD_Z(I,J,K-1,N)           )*RDZ_K
               HY_PRV(I,N)   = HY_C
               HZ_PRV(I,J,N) = HZ_C
            ENDDO
         ENDDO
      ENDIF

      DO I=1,IBAR
         DP(I,J,K) = DP(I,J,K) + DP_ADD_R(I)
      ENDDO
   ENDDO
ENDDO

END SUBROUTINE DIVG_SPECIES_DIFF_ZSLAB_CHUNK


!> \brief Fused rolling Z-slab thermal conduction (eliminates 3D WORK1..WORK3 KDTDX/Y/Z)

SUBROUTINE DIVG_THERM_CONDUCTION_ZSLAB(M_CUR)

TYPE(MESH_TYPE), INTENT(INOUT), TARGET :: M_CUR

INTEGER :: TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,O1,O2,O3,NEED_BUF,IW,NW,FI,FJ,FK,KKG
REAL(EB) :: KF_VAL
REAL(EB), POINTER, CONTIGUOUS :: DP(:,:,:)
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

IF (PREDICTOR) THEN
   DP => M_CUR%DS
ELSE
   DP => M_CUR%D
ENDIF
NW = N_EXTERNAL_WALL_CELLS + N_INTERNAL_WALL_CELLS

O1 = 1
O2 = O1 + IBAR*JBAR               ! KZ_PRV(1:IBAR,1:JBAR)
O3 = O2 + (IBAR + 1)              ! KX_R(0:IBAR)
NEED_BUF = O3 + IBAR - 1          ! KY_PRV(1:IBAR)
CALL DIVG_ENSURE_THREAD_POOL(NEED_BUF)

!$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,IW,WC,BC,B1,FI,FJ,FK,KKG,KF_VAL) IF(IBAR*JBAR*KBAR>=16384)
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
   CALL DIVG_THERM_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
      M_CUR%TMP,M_CUR%WORK4,M_CUR%Q,M_CUR%QR,M_CUR%RDX,M_CUR%RDY,M_CUR%RDZ,M_CUR%RDXN,M_CUR%RDYN,M_CUR%RDZN,DP, &
      DIVG_ZSLAB_POOL(TID)%BUF(O1:O2-1),DIVG_ZSLAB_POOL(TID)%BUF(O2:O3-1),DIVG_ZSLAB_POOL(TID)%BUF(O3:NEED_BUF))

   ! Parallel K-partitioned deterministic boundary K_G, Q_CON_F/Q_LEAK, and wall-face K*dT/dn removal (zero barrier needed!)
   THERM_CORR_LOOP: DO IW=1,NW
      WC => WALL(IW)
      IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE THERM_CORR_LOOP
      BC  => BOUNDARY_COORD(WC%BC_INDEX)
      KKG = BC%KKG
      IF (WC%BOUNDARY_TYPE==OPEN_BOUNDARY) THEN
         IF (KKG >= K_LO .AND. KKG <= K_HI) THEN
            B1 => BOUNDARY_PROP1(WC%B1_INDEX)
            B1%K_G = 0.5_EB*(M_CUR%WORK4(BC%IIG,BC%JJG,KKG) + M_CUR%WORK4(BC%II,BC%JJ,BC%KK))
            SELECT CASE(BC%IOR)
               CASE( 1)
                  FI = BC%II ; FJ = BC%JJ ; FK = BC%KK
                  B1%Q_CON_F =  0.5_EB*(M_CUR%WORK4(FI+1,FJ,FK) + M_CUR%WORK4(FI,FJ,FK))* &
                                (M_CUR%TMP(FI+1,FJ,FK) - M_CUR%TMP(FI,FJ,FK))*M_CUR%RDXN(FI)
               CASE(-1)
                  FI = BC%II-1 ; FJ = BC%JJ ; FK = BC%KK
                  B1%Q_CON_F = -0.5_EB*(M_CUR%WORK4(FI+1,FJ,FK) + M_CUR%WORK4(FI,FJ,FK))* &
                                (M_CUR%TMP(FI+1,FJ,FK) - M_CUR%TMP(FI,FJ,FK))*M_CUR%RDXN(FI)
               CASE( 2)
                  FI = BC%II ; FJ = BC%JJ ; FK = BC%KK
                  B1%Q_CON_F =  0.5_EB*(M_CUR%WORK4(FI,FJ+1,FK) + M_CUR%WORK4(FI,FJ,FK))* &
                                (M_CUR%TMP(FI,FJ+1,FK) - M_CUR%TMP(FI,FJ,FK))*M_CUR%RDYN(FJ)
               CASE(-2)
                  FI = BC%II ; FJ = BC%JJ-1 ; FK = BC%KK
                  B1%Q_CON_F = -0.5_EB*(M_CUR%WORK4(FI,FJ+1,FK) + M_CUR%WORK4(FI,FJ,FK))* &
                                (M_CUR%TMP(FI,FJ+1,FK) - M_CUR%TMP(FI,FJ,FK))*M_CUR%RDYN(FJ)
               CASE( 3)
                  FI = BC%II ; FJ = BC%JJ ; FK = BC%KK
                  B1%Q_CON_F =  0.5_EB*(M_CUR%WORK4(FI,FJ,FK+1) + M_CUR%WORK4(FI,FJ,FK))* &
                                (M_CUR%TMP(FI,FJ,FK+1) - M_CUR%TMP(FI,FJ,FK))*M_CUR%RDZN(FK)
               CASE(-3)
                  FI = BC%II ; FJ = BC%JJ ; FK = BC%KK-1
                  B1%Q_CON_F = -0.5_EB*(M_CUR%WORK4(FI,FJ,FK+1) + M_CUR%WORK4(FI,FJ,FK))* &
                                (M_CUR%TMP(FI,FJ,FK+1) - M_CUR%TMP(FI,FJ,FK))*M_CUR%RDZN(FK)
            END SELECT
         ENDIF
         CYCLE THERM_CORR_LOOP
      ENDIF
      IF (KKG >= K_LO .AND. KKG <= K_HI) THEN
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         B1%K_G = M_CUR%WORK4(BC%IIG,BC%JJG,KKG)
         DP(BC%IIG,BC%JJG,KKG) = DP(BC%IIG,BC%JJG,KKG) - ( B1%AREA_ADJUST*B1%Q_CON_F*B1%RDN - B1%Q_LEAK )
         IF (ANY_SUBGRID_STORAGE_SURF .AND. WC%B2_INDEX>0) THEN
            IF (BOUNDARY_PROP2(WC%B2_INDEX)%Q_SGS_FLAME > TWENTY_EPSILON_EB) &
               DP(BC%IIG,BC%JJG,KKG) = DP(BC%IIG,BC%JJG,KKG) - &
                                       B1%AREA_ADJUST*BOUNDARY_PROP2(WC%B2_INDEX)%Q_SGS_FLAME*B1%RDN
         ENDIF
      ENDIF
      IF (WC%THIN .AND. BC%IOR < 0) CYCLE THERM_CORR_LOOP
      SELECT CASE(BC%IOR)
         CASE( 1)
            FK = BC%KK
            IF (FK >= K_LO .AND. FK <= K_HI) THEN
               FI = BC%II ; FJ = BC%JJ
               KF_VAL = 0.5_EB*(M_CUR%WORK4(FI+1,FJ,FK)+M_CUR%WORK4(FI,FJ,FK))* &
                        (M_CUR%TMP(FI+1,FJ,FK)-M_CUR%TMP(FI,FJ,FK))*RDXN(FI)
               IF (FI>=1   .AND. FI<=IBAR)   DP(FI  ,FJ,FK) = DP(FI  ,FJ,FK) - KF_VAL*RDX(FI)
               IF (FI+1>=1 .AND. FI+1<=IBAR) DP(FI+1,FJ,FK) = DP(FI+1,FJ,FK) + KF_VAL*RDX(FI+1)
            ENDIF
         CASE(-1)
            FK = BC%KK
            IF (FK >= K_LO .AND. FK <= K_HI) THEN
               FI = BC%II-1 ; FJ = BC%JJ
               KF_VAL = 0.5_EB*(M_CUR%WORK4(FI+1,FJ,FK)+M_CUR%WORK4(FI,FJ,FK))* &
                        (M_CUR%TMP(FI+1,FJ,FK)-M_CUR%TMP(FI,FJ,FK))*RDXN(FI)
               IF (FI>=1   .AND. FI<=IBAR)   DP(FI  ,FJ,FK) = DP(FI  ,FJ,FK) - KF_VAL*RDX(FI)
               IF (FI+1>=1 .AND. FI+1<=IBAR) DP(FI+1,FJ,FK) = DP(FI+1,FJ,FK) + KF_VAL*RDX(FI+1)
            ENDIF
         CASE( 2)
            FK = BC%KK
            IF (FK >= K_LO .AND. FK <= K_HI) THEN
               FI = BC%II ; FJ = BC%JJ
               KF_VAL = 0.5_EB*(M_CUR%WORK4(FI,FJ+1,FK)+M_CUR%WORK4(FI,FJ,FK))* &
                        (M_CUR%TMP(FI,FJ+1,FK)-M_CUR%TMP(FI,FJ,FK))*RDYN(FJ)
               IF (FJ>=1   .AND. FJ<=JBAR)   DP(FI,FJ  ,FK) = DP(FI,FJ  ,FK) - KF_VAL*RDY(FJ)
               IF (FJ+1>=1 .AND. FJ+1<=JBAR) DP(FI,FJ+1,FK) = DP(FI,FJ+1,FK) + KF_VAL*RDY(FJ+1)
            ENDIF
         CASE(-2)
            FK = BC%KK
            IF (FK >= K_LO .AND. FK <= K_HI) THEN
               FI = BC%II ; FJ = BC%JJ-1
               KF_VAL = 0.5_EB*(M_CUR%WORK4(FI,FJ+1,FK)+M_CUR%WORK4(FI,FJ,FK))* &
                        (M_CUR%TMP(FI,FJ+1,FK)-M_CUR%TMP(FI,FJ,FK))*RDYN(FJ)
               IF (FJ>=1   .AND. FJ<=JBAR)   DP(FI,FJ  ,FK) = DP(FI,FJ  ,FK) - KF_VAL*RDY(FJ)
               IF (FJ+1>=1 .AND. FJ+1<=JBAR) DP(FI,FJ+1,FK) = DP(FI,FJ+1,FK) + KF_VAL*RDY(FJ+1)
            ENDIF
         CASE( 3)
            FK = BC%KK
            IF ((FK >= K_LO .AND. FK <= K_HI) .OR. (FK+1 >= K_LO .AND. FK+1 <= K_HI)) THEN
               FI = BC%II ; FJ = BC%JJ
               KF_VAL = 0.5_EB*(M_CUR%WORK4(FI,FJ,FK+1)+M_CUR%WORK4(FI,FJ,FK))* &
                        (M_CUR%TMP(FI,FJ,FK+1)-M_CUR%TMP(FI,FJ,FK))*RDZN(FK)
               IF (FK>=K_LO   .AND. FK<=K_HI)   DP(FI,FJ,FK  ) = DP(FI,FJ,FK  ) - KF_VAL*RDZ(FK)
               IF (FK+1>=K_LO .AND. FK+1<=K_HI) DP(FI,FJ,FK+1) = DP(FI,FJ,FK+1) + KF_VAL*RDZ(FK+1)
            ENDIF
         CASE(-3)
            FK = BC%KK-1
            IF ((FK >= K_LO .AND. FK <= K_HI) .OR. (FK+1 >= K_LO .AND. FK+1 <= K_HI)) THEN
               FI = BC%II ; FJ = BC%JJ
               KF_VAL = 0.5_EB*(M_CUR%WORK4(FI,FJ,FK+1)+M_CUR%WORK4(FI,FJ,FK))* &
                        (M_CUR%TMP(FI,FJ,FK+1)-M_CUR%TMP(FI,FJ,FK))*RDZN(FK)
               IF (FK>=K_LO   .AND. FK<=K_HI)   DP(FI,FJ,FK  ) = DP(FI,FJ,FK  ) - KF_VAL*RDZ(FK)
               IF (FK+1>=K_LO .AND. FK+1<=K_HI) DP(FI,FJ,FK+1) = DP(FI,FJ,FK+1) + KF_VAL*RDZ(FK+1)
            ENDIF
      END SELECT
   ENDDO THERM_CORR_LOOP
ENDIF
!$OMP END PARALLEL

END SUBROUTINE DIVG_THERM_CONDUCTION_ZSLAB


PURE SUBROUTINE DIVG_THERM_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
   TMP_ARR,KP_ARR,Q_ARR,QR_ARR,RDX,RDY,RDZ,RDXN,RDYN,RDZN,DP,KZ_PRV,KX_R,KY_PRV)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI
REAL(EB), INTENT(IN) :: TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: KP_ARR(0:IBP1,0:JBP1,0:KBP1),Q_ARR(0:IBP1,0:JBP1,0:KBP1),QR_ARR(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: RDX(0:IBP1),RDY(0:JBP1),RDZ(0:KBP1),RDXN(0:IBAR),RDYN(0:JBAR),RDZN(0:KBAR)
REAL(EB), INTENT(INOUT) :: DP(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: KZ_PRV(1:IBAR,1:JBAR),KX_R(0:IBAR),KY_PRV(1:IBAR)

INTEGER :: I,J,K,K0
REAL(EB) :: RDZN_K,RDYN_J,RDY_J,RDZ_K,KY_C,KZ_C,DELK

IF (KBAR < 0) RETURN

K0 = K_LO - 1
RDZN_K = RDZN(K0)
DO J=1,JBAR
   DO I=1,IBAR
      KZ_PRV(I,J) = 0.5_EB*(KP_ARR(I,J,K0+1)+KP_ARR(I,J,K0))*(TMP_ARR(I,J,K0+1)-TMP_ARR(I,J,K0))*RDZN_K
   ENDDO
ENDDO

DO K=K_LO,K_HI
   RDZ_K  = RDZ(K)
   RDZN_K = RDZN(K)
   RDYN_J = RDYN(0)
   DO I=1,IBAR
      KY_PRV(I) = 0.5_EB*(KP_ARR(I,1,K)+KP_ARR(I,0,K))*(TMP_ARR(I,1,K)-TMP_ARR(I,0,K))*RDYN_J
   ENDDO

   DO J=1,JBAR
      RDY_J  = RDY(J)
      RDYN_J = RDYN(J)
      DO I=0,IBAR
         KX_R(I) = 0.5_EB*(KP_ARR(I+1,J,K)+KP_ARR(I,J,K))*(TMP_ARR(I+1,J,K)-TMP_ARR(I,J,K))*RDXN(I)
      ENDDO
      DO I=1,IBAR
         KY_C = 0.5_EB*(KP_ARR(I,J+1,K)+KP_ARR(I,J,K))*(TMP_ARR(I,J+1,K)-TMP_ARR(I,J,K))*RDYN_J
         KZ_C = 0.5_EB*(KP_ARR(I,J,K+1)+KP_ARR(I,J,K))*(TMP_ARR(I,J,K+1)-TMP_ARR(I,J,K))*RDZN_K
         DELK = (KX_R(I) - KX_R(I-1))*RDX(I) + (KY_C - KY_PRV(I))*RDY_J + (KZ_C - KZ_PRV(I,J))*RDZ_K
         DP(I,J,K)   = DP(I,J,K) + DELK + Q_ARR(I,J,K) + QR_ARR(I,J,K)
         KY_PRV(I)   = KY_C
         KZ_PRV(I,J) = KZ_C
      ENDDO
   ENDDO
ENDDO

END SUBROUTINE DIVG_THERM_ZSLAB_CHUNK


!> \brief Fused rolling Z-slab enthalpy advection (eliminates WORK_PAD, WORK2..4, WORK6)

SUBROUTINE DIVG_ENTHALPY_ADV_ZSLAB(NM,M_CUR)

INTEGER, INTENT(IN) :: NM
TYPE(MESH_TYPE), INTENT(INOUT), TARGET :: M_CUR

INTEGER :: N_TOT,N_TR,N_CELLS,NW,NI_PAD,NJ_PAD,O1,O2,O3,O4,O5,NEED_BUF
INTEGER :: TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,IW,II,JJ,KK,IIG,JJG,KKG,IOR,FI,FJ,FK,FOI,FOJ,FOK
INTEGER :: ITW,ITG,M_IDX,OAX,IC_M,IC_P
REAL(EB) :: UN,UN_P,TMP_F_GAS,TMP_G,FRAC_W,FRAC_G,H_S,H_S_G,RHO_HS_F,OVEL,F_BULK,F_CLAMP,DFU
REAL(EB), POINTER, CONTIGUOUS :: DP(:,:,:),UU_P(:,:,:),VV_P(:,:,:),WW_P(:,:,:),RHOP_P(:,:,:),ZZP_P(:,:,:,:)
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

N_TOT   = N_TOTAL_SCALARS
N_TR    = N_TRACKED_SPECIES
N_CELLS = UBOUND(M_CUR%CELL,1)
NW      = N_EXTERNAL_WALL_CELLS + N_INTERNAL_WALL_CELLS

IF (PREDICTOR) THEN
   DP => M_CUR%DS
   UU_P => M_CUR%U ; VV_P => M_CUR%V ; WW_P => M_CUR%W
   RHOP_P => M_CUR%RHOS ; ZZP_P => M_CUR%ZZS
ELSE
   DP => M_CUR%D
   UU_P => M_CUR%US ; VV_P => M_CUR%VS ; WW_P => M_CUR%WS
   RHOP_P => M_CUR%RHO ; ZZP_P => M_CUR%ZZ
ENDIF

NI_PAD = IBP1 + 3
NJ_PAD = JBP1 + 3
O1 = 1
O2 = O1 + IBAR*JBAR                      ! FZ_PRV(1:IBAR,1:JBAR)
O3 = O2 + 4*NI_PAD*NJ_PAD                ! RHS_SLAB(-1:IBP1+1,-1:JBP1+1,4)
O4 = O3 + (IBAR + 1)                     ! FX_R(0:IBAR)
O5 = O4 + IBAR                           ! FY_PRV(1:IBAR)
NEED_BUF = O5 + 2*IBAR - 1               ! FY_CUR(1:IBAR) + FZ_CUR(1:IBAR)
CALL DIVG_ENSURE_THREAD_POOL(NEED_BUF)
CALL DIVG_ENSURE_WALL_POOL(NM,NW)

!$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI, &
!$OMP& IW,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,FI,FJ,FK,FOI,FOJ,FOK,OAX,IC_M,IC_P, &
!$OMP& UN,UN_P,TMP_F_GAS,TMP_G,ITW,ITG,FRAC_W,FRAC_G,H_S,H_S_G,M_IDX,RHO_HS_F,OVEL,F_BULK,F_CLAMP,DFU) &
!$OMP& IF(IBAR*JBAR*KBAR>=16384)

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
   CALL DIVG_ENTHALPY_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,I_MAX_TEMP,I_FLUX_LIMITER, &
      UU_P,VV_P,WW_P,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z,M_CUR%RDX,M_CUR%RDY,M_CUR%RDZ,M_CUR%CELL_INDEX,M_CUR%CELL,DP, &
      DIVG_ZSLAB_POOL(TID)%BUF(O1:O2-1),DIVG_ZSLAB_POOL(TID)%BUF(O2:O3-1),DIVG_ZSLAB_POOL(TID)%BUF(O3:O4-1), &
      DIVG_ZSLAB_POOL(TID)%BUF(O4:O5-1),DIVG_ZSLAB_POOL(TID)%BUF(O5:O5+IBAR-1),DIVG_ZSLAB_POOL(TID)%BUF(O5+IBAR:NEED_BUF))
ENDIF

! Embarrassingly parallel wall boundary + off-wall clamp enthalpy delta evaluation (zero barrier after chunk!)
!$OMP DO SCHEDULE(STATIC)
ENTH_WALL_COMP: DO IW=1,NW
   DIVG_WALL_POOL(NM)%W_ACT(IW) = 0
   DIVG_WALL_POOL(NM)%O_AX(IW)  = 0
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE == NULL_BOUNDARY) CYCLE ENTH_WALL_COMP
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   II = BC%II ; JJ = BC%JJ ; KK = BC%KK
   IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
   IOR = BC%IOR

   ! (A) Boundary face enthalpy term
   IF (WC%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) THEN
      UN = UVW_SAVE(IW)
      IF (UN /= 0._EB .AND. .NOT.CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
         SELECT CASE(IOR)
            CASE( 1); FI = II   ; FJ = JJ   ; FK = KK   ; OVEL = UU_P(FI,FJ,FK)
            CASE(-1); FI = II-1 ; FJ = JJ   ; FK = KK   ; OVEL = UU_P(FI,FJ,FK)
            CASE( 2); FI = II   ; FJ = JJ   ; FK = KK   ; OVEL = VV_P(FI,FJ,FK)
            CASE(-2); FI = II   ; FJ = JJ-1 ; FK = KK   ; OVEL = VV_P(FI,FJ,FK)
            CASE( 3); FI = II   ; FJ = JJ   ; FK = KK   ; OVEL = WW_P(FI,FJ,FK)
            CASE(-3); FI = II   ; FJ = JJ   ; FK = KK-1 ; OVEL = WW_P(FI,FJ,FK)
         END SELECT
         RHO_HS_F = DIVG_EVAL_ENTH_FACE(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,I_FLUX_LIMITER, &
            FI,FJ,FK,ABS(IOR),OVEL,0,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z)
         H_S_G = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,IIG,JJG,KKG,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z)
         DIVG_WALL_POOL(NM)%D_WALL(IW) = SIGN(1._EB,REAL(IOR,EB))*(RHO_HS_F - H_S_G)*UN*B1%RDN
         DIVG_WALL_POOL(NM)%W_K(IW)    = KKG
         DIVG_WALL_POOL(NM)%W_ACT(IW)  = 1
      ENDIF
      CYCLE ENTH_WALL_COMP
   ENDIF

   SELECT CASE(WC%BOUNDARY_TYPE)
      CASE DEFAULT
         SELECT CASE(IOR)
            CASE( 1); UN = UU_P(II  ,JJ  ,KK  )
            CASE(-1); UN = UU_P(II-1,JJ  ,KK  )
            CASE( 2); UN = VV_P(II  ,JJ  ,KK  )
            CASE(-2); UN = VV_P(II  ,JJ-1,KK  )
            CASE( 3); UN = WW_P(II  ,JJ  ,KK  )
            CASE(-3); UN = WW_P(II  ,JJ  ,KK-1)
         END SELECT
      CASE(SOLID_BOUNDARY)
         IF (PREDICTOR) UN = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL_S
         IF (CORRECTOR) UN = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL
   END SELECT

   IF (UN /= 0._EB .AND. .NOT.CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
      IF (PREDICTOR) THEN
         UN_P = B1%U_NORMAL_S
      ELSE
         UN_P = B1%U_NORMAL
      ENDIF
      TMP_G = M_CUR%TMP(IIG,JJG,KKG)
      IF (WC%BOUNDARY_TYPE==SOLID_BOUNDARY .AND. UN_P>0._EB) THEN
         TMP_F_GAS = TMP_G
      ELSE
         TMP_F_GAS = B1%TMP_F
      ENDIF
      ITW = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_F_GAS)))
      ITG = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_G)))
      FRAC_W = TMP_F_GAS - REAL(ITW,EB)
      FRAC_G = TMP_G     - REAL(ITG,EB)
      H_S   = 0._EB ; H_S_G = 0._EB
      DO M_IDX=1,N_TR
         H_S   = H_S   + B1%ZZ_F(M_IDX)*(H_SENS_Z(ITW,M_IDX) + FRAC_W*(H_SENS_Z(ITW+1,M_IDX) - H_SENS_Z(ITW,M_IDX)))
         H_S_G = H_S_G + ZZP_P(IIG,JJG,KKG,M_IDX)*(H_SENS_Z(ITG,M_IDX) + FRAC_G*(H_SENS_Z(ITG+1,M_IDX) - H_SENS_Z(ITG,M_IDX)))
      ENDDO
      DIVG_WALL_POOL(NM)%D_WALL(IW) = SIGN(1._EB,REAL(IOR,EB))*(B1%RHO_F*H_S - RHOP_P(IIG,JJG,KKG)*H_S_G)*UN*B1%RDN
      DIVG_WALL_POOL(NM)%W_K(IW)    = KKG
      DIVG_WALL_POOL(NM)%W_ACT(IW)  = 1
   ENDIF

   ! (B) First off-wall clamped enthalpy flux delta (fused single-pass pair evaluation)
   IF (WC%BOUNDARY_TYPE /= OPEN_BOUNDARY .AND. I_FLUX_LIMITER /= CENTRAL_LIMITER) THEN
      SELECT CASE(IOR)
         CASE( 1)
            IF (UU_P(II+1,JJ,KK) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II+1,JJ,KK))%WALL_INDEX(+1) > 0)) THEN
               FOI = II+1 ; FOJ = JJ ; FOK = KK ; OVEL = UU_P(FOI,FOJ,FOK)
               CALL DIVG_EVAL_ENTH_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,I_FLUX_LIMITER, &
                  FOI,FOJ,FOK,1,OVEL,1,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z,F_BULK,F_CLAMP)
               DFU = (F_CLAMP - F_BULK)*OVEL
               DIVG_WALL_POOL(NM)%D_OFF_M(IW) = -DFU*RDX(FOI) ; DIVG_WALL_POOL(NM)%D_OFF_P(IW) = DFU*RDX(FOI+1)
               DIVG_WALL_POOL(NM)%O_I(IW) = FOI ; DIVG_WALL_POOL(NM)%O_J(IW) = FOJ
               DIVG_WALL_POOL(NM)%O_K(IW) = FOK ; DIVG_WALL_POOL(NM)%O_AX(IW) = 1
            ENDIF
         CASE(-1)
            IF (UU_P(II-2,JJ,KK) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II-1,JJ,KK))%WALL_INDEX(-1) > 0)) THEN
               FOI = II-2 ; FOJ = JJ ; FOK = KK ; OVEL = UU_P(FOI,FOJ,FOK)
               CALL DIVG_EVAL_ENTH_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,I_FLUX_LIMITER, &
                  FOI,FOJ,FOK,1,OVEL,-1,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z,F_BULK,F_CLAMP)
               DFU = (F_CLAMP - F_BULK)*OVEL
               DIVG_WALL_POOL(NM)%D_OFF_M(IW) = -DFU*RDX(FOI) ; DIVG_WALL_POOL(NM)%D_OFF_P(IW) = DFU*RDX(FOI+1)
               DIVG_WALL_POOL(NM)%O_I(IW) = FOI ; DIVG_WALL_POOL(NM)%O_J(IW) = FOJ
               DIVG_WALL_POOL(NM)%O_K(IW) = FOK ; DIVG_WALL_POOL(NM)%O_AX(IW) = 1
            ENDIF
         CASE( 2)
            IF (VV_P(II,JJ+1,KK) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ+1,KK))%WALL_INDEX(+2) > 0)) THEN
               FOI = II ; FOJ = JJ+1 ; FOK = KK ; OVEL = VV_P(FOI,FOJ,FOK)
               CALL DIVG_EVAL_ENTH_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,I_FLUX_LIMITER, &
                  FOI,FOJ,FOK,2,OVEL,1,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z,F_BULK,F_CLAMP)
               DFU = (F_CLAMP - F_BULK)*OVEL
               DIVG_WALL_POOL(NM)%D_OFF_M(IW) = -DFU*RDY(FOJ) ; DIVG_WALL_POOL(NM)%D_OFF_P(IW) = DFU*RDY(FOJ+1)
               DIVG_WALL_POOL(NM)%O_I(IW) = FOI ; DIVG_WALL_POOL(NM)%O_J(IW) = FOJ
               DIVG_WALL_POOL(NM)%O_K(IW) = FOK ; DIVG_WALL_POOL(NM)%O_AX(IW) = 2
            ENDIF
         CASE(-2)
            IF (VV_P(II,JJ-2,KK) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ-1,KK))%WALL_INDEX(-2) > 0)) THEN
               FOI = II ; FOJ = JJ-2 ; FOK = KK ; OVEL = VV_P(FOI,FOJ,FOK)
               CALL DIVG_EVAL_ENTH_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,I_FLUX_LIMITER, &
                  FOI,FOJ,FOK,2,OVEL,-1,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z,F_BULK,F_CLAMP)
               DFU = (F_CLAMP - F_BULK)*OVEL
               DIVG_WALL_POOL(NM)%D_OFF_M(IW) = -DFU*RDY(FOJ) ; DIVG_WALL_POOL(NM)%D_OFF_P(IW) = DFU*RDY(FOJ+1)
               DIVG_WALL_POOL(NM)%O_I(IW) = FOI ; DIVG_WALL_POOL(NM)%O_J(IW) = FOJ
               DIVG_WALL_POOL(NM)%O_K(IW) = FOK ; DIVG_WALL_POOL(NM)%O_AX(IW) = 2
            ENDIF
         CASE( 3)
            IF (WW_P(II,JJ,KK+1) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK+1))%WALL_INDEX(+3) > 0)) THEN
               FOI = II ; FOJ = JJ ; FOK = KK+1 ; OVEL = WW_P(FOI,FOJ,FOK)
               CALL DIVG_EVAL_ENTH_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,I_FLUX_LIMITER, &
                  FOI,FOJ,FOK,3,OVEL,1,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z,F_BULK,F_CLAMP)
               DFU = (F_CLAMP - F_BULK)*OVEL
               DIVG_WALL_POOL(NM)%D_OFF_M(IW) = -DFU*RDZ(FOK) ; DIVG_WALL_POOL(NM)%D_OFF_P(IW) = DFU*RDZ(FOK+1)
               DIVG_WALL_POOL(NM)%O_I(IW) = FOI ; DIVG_WALL_POOL(NM)%O_J(IW) = FOJ
               DIVG_WALL_POOL(NM)%O_K(IW) = FOK ; DIVG_WALL_POOL(NM)%O_AX(IW) = 3
            ENDIF
         CASE(-3)
            IF (WW_P(II,JJ,KK-2) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK-1))%WALL_INDEX(-3) > 0)) THEN
               FOI = II ; FOJ = JJ ; FOK = KK-2 ; OVEL = WW_P(FOI,FOJ,FOK)
               CALL DIVG_EVAL_ENTH_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_MAX_TEMP,I_FLUX_LIMITER, &
                  FOI,FOJ,FOK,3,OVEL,-1,RHOP_P,M_CUR%TMP,ZZP_P,H_SENS_Z,F_BULK,F_CLAMP)
               DFU = (F_CLAMP - F_BULK)*OVEL
               DIVG_WALL_POOL(NM)%D_OFF_M(IW) = -DFU*RDZ(FOK) ; DIVG_WALL_POOL(NM)%D_OFF_P(IW) = DFU*RDZ(FOK+1)
               DIVG_WALL_POOL(NM)%O_I(IW) = FOI ; DIVG_WALL_POOL(NM)%O_J(IW) = FOJ
               DIVG_WALL_POOL(NM)%O_K(IW) = FOK ; DIVG_WALL_POOL(NM)%O_AX(IW) = 3
            ENDIF
      END SELECT
   ENDIF
ENDDO ENTH_WALL_COMP
!$OMP END DO

! Parallel K-partitioned deterministic scatter of active enthalpy deltas into DP

IF (K_LO <= K_HI) THEN
   DO IW=1,NW
      IF (DIVG_WALL_POOL(NM)%W_ACT(IW) /= 0) THEN
         KKG = DIVG_WALL_POOL(NM)%W_K(IW)
         IF (KKG >= K_LO .AND. KKG <= K_HI) THEN
            BC => BOUNDARY_COORD(WALL(IW)%BC_INDEX)
            DP(BC%IIG,BC%JJG,KKG) = DP(BC%IIG,BC%JJG,KKG) + DIVG_WALL_POOL(NM)%D_WALL(IW)
         ENDIF
      ENDIF
      OAX = DIVG_WALL_POOL(NM)%O_AX(IW)
      IF (OAX /= 0) THEN
         FOK = DIVG_WALL_POOL(NM)%O_K(IW)
         IF ((FOK >= K_LO .AND. FOK <= K_HI) .OR. (OAX == 3 .AND. FOK+1 >= K_LO .AND. FOK+1 <= K_HI)) THEN
            FOI = DIVG_WALL_POOL(NM)%O_I(IW) ; FOJ = DIVG_WALL_POOL(NM)%O_J(IW)
            IF (FOI>=1 .AND. FOI<=IBAR .AND. FOJ>=1 .AND. FOJ<=JBAR .AND. FOK>=K_LO .AND. FOK<=K_HI) THEN
               IC_M = CELL_INDEX(FOI,FOJ,FOK)
               IF (.NOT.CELL(IC_M)%SOLID .AND. CELL(IC_M)%WALL_INDEX(OAX) == 0) &
                  DP(FOI,FOJ,FOK) = DP(FOI,FOJ,FOK) + DIVG_WALL_POOL(NM)%D_OFF_M(IW)
            ENDIF
            SELECT CASE(OAX)
               CASE(1); FOI = FOI + 1
               CASE(2); FOJ = FOJ + 1
               CASE(3); FOK = FOK + 1
            END SELECT
            IF (FOI>=1 .AND. FOI<=IBAR .AND. FOJ>=1 .AND. FOJ<=JBAR .AND. FOK>=K_LO .AND. FOK<=K_HI) THEN
               IC_P = CELL_INDEX(FOI,FOJ,FOK)
               IF (.NOT.CELL(IC_P)%SOLID .AND. CELL(IC_P)%WALL_INDEX(-OAX) == 0) &
                  DP(FOI,FOJ,FOK) = DP(FOI,FOJ,FOK) + DIVG_WALL_POOL(NM)%D_OFF_P(IW)
            ENDIF
         ENDIF
      ENDIF
   ENDDO
ENDIF
!$OMP END PARALLEL

END SUBROUTINE DIVG_ENTHALPY_ADV_ZSLAB


PURE SUBROUTINE COMPUTE_RHS_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,K_PL,RHOP,TMP_ARR,ZZP,HS_TAB,RHS_PL)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,K_PL
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: HS_TAB(0:IMAX_T,1:N_TOT)
REAL(EB), INTENT(OUT) :: RHS_PL(-1:IBP1+1,-1:JBP1+1)
INTEGER :: I,J,N,ITMP
REAL(EB) :: TG,DTMP,H0,H1

DO J=-1,JBP1+1
   DO I=-1,IBP1+1
      TG   = TMP_ARR(I,J,K_PL)
      ITMP = MIN(IMAX_T-1,MAX(0,INT(TG)))
      DTMP = TG - REAL(ITMP,EB)
      H0 = HS_TAB(ITMP  ,1)*ZZP(I,J,K_PL,1)
      H1 = HS_TAB(ITMP+1,1)*ZZP(I,J,K_PL,1)
      DO N=2,N_TR
         H0 = H0 + HS_TAB(ITMP  ,N)*ZZP(I,J,K_PL,N)
         H1 = H1 + HS_TAB(ITMP+1,N)*ZZP(I,J,K_PL,N)
      ENDDO
      RHS_PL(I,J) = RHOP(I,J,K_PL)*(H0 + DTMP*(H1 - H0))
   ENDDO
ENDDO

END SUBROUTINE COMPUTE_RHS_PLANE


PURE REAL(EB) FUNCTION DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,I,J,K,RHOP,TMP_ARR,ZZP,HS_TAB)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,I,J,K
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: HS_TAB(0:IMAX_T,1:N_TOT)
INTEGER :: N,ITMP
REAL(EB) :: TG,DTMP,H0,H1

TG   = TMP_ARR(I,J,K)
ITMP = MIN(IMAX_T-1,MAX(0,INT(TG)))
DTMP = TG - REAL(ITMP,EB)
H0 = HS_TAB(ITMP  ,1)*ZZP(I,J,K,1)
H1 = HS_TAB(ITMP+1,1)*ZZP(I,J,K,1)
DO N=2,N_TR
   H0 = H0 + HS_TAB(ITMP  ,N)*ZZP(I,J,K,N)
   H1 = H1 + HS_TAB(ITMP+1,N)*ZZP(I,J,K,N)
ENDDO
DIVG_CELL_RHO_HS = RHOP(I,J,K)*(H0 + DTMP*(H1 - H0))

END FUNCTION DIVG_CELL_RHO_HS


PURE REAL(EB) FUNCTION DIVG_EVAL_ENTH_FACE(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,LIMITER, &
   FI,FJ,FK,IAX,VEL,CLAMP_DIR,RHOP,TMP_ARR,ZZP,HS_TAB)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,LIMITER,FI,FJ,FK,IAX,CLAMP_DIR
REAL(EB), INTENT(IN) :: VEL
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: HS_TAB(0:IMAX_T,1:N_TOT)
INTEGER :: DI,DJ,DK
REAL(EB) :: QM1,Q0,QP1,QP2

DI = 0 ; DJ = 0 ; DK = 0
SELECT CASE(IAX)
   CASE(1); DI = 1
   CASE(2); DJ = 1
   CASE(3); DK = 1
END SELECT

IF (CLAMP_DIR == 1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   DIVG_EVAL_ENTH_FACE = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI,FJ,FK,RHOP,TMP_ARR,ZZP,HS_TAB)
   RETURN
ELSEIF (CLAMP_DIR == -1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   DIVG_EVAL_ENTH_FACE = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI+DI,FJ+DJ,FK+DK,RHOP,TMP_ARR,ZZP,HS_TAB)
   RETURN
ENDIF

QM1 = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI-DI  ,FJ-DJ  ,FK-DK  ,RHOP,TMP_ARR,ZZP,HS_TAB)
Q0  = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI     ,FJ     ,FK     ,RHOP,TMP_ARR,ZZP,HS_TAB)
QP1 = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI+DI  ,FJ+DJ  ,FK+DK  ,RHOP,TMP_ARR,ZZP,HS_TAB)
QP2 = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI+2*DI,FJ+2*DJ,FK+2*DK,RHOP,TMP_ARR,ZZP,HS_TAB)
DIVG_EVAL_ENTH_FACE = DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,QM1,Q0,QP1,QP2)

END FUNCTION DIVG_EVAL_ENTH_FACE


PURE SUBROUTINE DIVG_EVAL_ENTH_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,LIMITER,FI,FJ,FK,IAX,VEL,CLAMP_DIR, &
   RHOP,TMP_ARR,ZZP,HS_TAB,F_BULK,F_CLAMP)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,LIMITER,FI,FJ,FK,IAX,CLAMP_DIR
REAL(EB), INTENT(IN) :: VEL
REAL(EB), INTENT(IN) :: RHOP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1),TMP_ARR(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT),HS_TAB(0:IMAX_T,1:N_TOT)
REAL(EB), INTENT(OUT) :: F_BULK,F_CLAMP
INTEGER :: DI,DJ,DK
REAL(EB) :: QM1,Q0,QP1,QP2

DI = 0 ; DJ = 0 ; DK = 0
SELECT CASE(IAX)
   CASE(1); DI = 1
   CASE(2); DJ = 1
   CASE(3); DK = 1
END SELECT

QM1 = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI-DI  ,FJ-DJ  ,FK-DK  ,RHOP,TMP_ARR,ZZP,HS_TAB)
Q0  = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI     ,FJ     ,FK     ,RHOP,TMP_ARR,ZZP,HS_TAB)
QP1 = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI+DI  ,FJ+DJ  ,FK+DK  ,RHOP,TMP_ARR,ZZP,HS_TAB)
QP2 = DIVG_CELL_RHO_HS(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,FI+2*DI,FJ+2*DJ,FK+2*DK,RHOP,TMP_ARR,ZZP,HS_TAB)
F_BULK = DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,QM1,Q0,QP1,QP2)
IF (CLAMP_DIR == 1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   F_CLAMP = Q0
ELSEIF (CLAMP_DIR == -1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   F_CLAMP = QP1
ELSE
   F_CLAMP = F_BULK
ENDIF

END SUBROUTINE DIVG_EVAL_ENTH_FACE_PAIR


PURE SUBROUTINE DIVG_ENTHALPY_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,IMAX_T,LIMITER, &
   UU_A,VV_A,WW_A,RHOP_A,TMP_A,ZZP_A,HS_TAB,RDX,RDY,RDZ,CELL_INDEX,CELL_ARR,DP, &
   FZ_PRV,RHS_SLAB,FX_R,FY_PRV,FY_CUR,FZ_CUR)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,IMAX_T,LIMITER
REAL(EB), INTENT(IN) :: UU_A(-1:IBP1,0:JBP1,0:KBP1),VV_A(0:IBP1,-1:JBP1,0:KBP1),WW_A(0:IBP1,0:JBP1,-1:KBP1)
REAL(EB), INTENT(IN) :: RHOP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1),TMP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: HS_TAB(0:IMAX_T,1:N_TOT)
REAL(EB), INTENT(IN) :: RDX(0:IBP1),RDY(0:JBP1),RDZ(0:KBP1)
INTEGER, INTENT(IN) :: CELL_INDEX(0:IBP1,0:JBP1,0:KBP1)
TYPE(CELL_TYPE), INTENT(IN) :: CELL_ARR(0:N_CELLS)
REAL(EB), INTENT(INOUT) :: DP(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: FZ_PRV(1:IBAR,1:JBAR),RHS_SLAB(-1:IBP1+1,-1:JBP1+1,4)
REAL(EB), INTENT(INOUT) :: FX_R(0:IBAR),FY_PRV(1:IBAR),FY_CUR(1:IBAR),FZ_CUR(1:IBAR)

INTEGER :: I,J,K,K0,IC,S_KM1,S_K0,S_KP1,S_KP2,S_TMP
LOGICAL :: ALL_INT,USE_CHARM,USE_SUPERBEE
REAL(EB) :: RDY_J,RDZ_K,HS0,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M

IF (KBAR < 0) RETURN
USE_CHARM    = (LIMITER == CHARM_LIMITER)
USE_SUPERBEE = (LIMITER == SUPERBEE_LIMITER)
S_KM1 = 1 ; S_K0 = 2 ; S_KP1 = 3 ; S_KP2 = 4

CALL COMPUTE_RHS_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,K_LO-2,RHOP_A,TMP_A,ZZP_A,HS_TAB,RHS_SLAB(:,:,1))
CALL COMPUTE_RHS_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,K_LO-1,RHOP_A,TMP_A,ZZP_A,HS_TAB,RHS_SLAB(:,:,2))
CALL COMPUTE_RHS_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,K_LO  ,RHOP_A,TMP_A,ZZP_A,HS_TAB,RHS_SLAB(:,:,3))
CALL COMPUTE_RHS_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,K_LO+1,RHOP_A,TMP_A,ZZP_A,HS_TAB,RHS_SLAB(:,:,4))

K0 = K_LO - 1
DO J=1,JBAR
   IF (USE_SUPERBEE) THEN
      CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,WW_A(1:IBAR,J,K0), &
         RHS_SLAB(1:IBAR,J,S_KM1),RHS_SLAB(1:IBAR,J,S_K0), &
         RHS_SLAB(1:IBAR,J,S_KP1),RHS_SLAB(1:IBAR,J,S_KP2),FZ_PRV(1:IBAR,J))
   ELSEIF (USE_CHARM) THEN
      CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,WW_A(1:IBAR,J,K0), &
         RHS_SLAB(1:IBAR,J,S_KM1),RHS_SLAB(1:IBAR,J,S_K0), &
         RHS_SLAB(1:IBAR,J,S_KP1),RHS_SLAB(1:IBAR,J,S_KP2),FZ_PRV(1:IBAR,J))
   ELSE
      CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,WW_A(1:IBAR,J,K0), &
         RHS_SLAB(1:IBAR,J,S_KM1),RHS_SLAB(1:IBAR,J,S_K0), &
         RHS_SLAB(1:IBAR,J,S_KP1),RHS_SLAB(1:IBAR,J,S_KP2),FZ_PRV(1:IBAR,J))
   ENDIF
ENDDO

DO K=K_LO,K_HI
   RDZ_K = RDZ(K)
   S_TMP = S_KM1 ; S_KM1 = S_K0 ; S_K0 = S_KP1 ; S_KP1 = S_KP2 ; S_KP2 = S_TMP
   CALL COMPUTE_RHS_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,IMAX_T,K+2,RHOP_A,TMP_A,ZZP_A,HS_TAB,RHS_SLAB(:,:,S_KP2))

   IF (USE_SUPERBEE) THEN
      CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,VV_A(1:IBAR,0,K), &
         RHS_SLAB(1:IBAR,-1,S_K0),RHS_SLAB(1:IBAR,0,S_K0), &
         RHS_SLAB(1:IBAR, 1,S_K0),RHS_SLAB(1:IBAR,2,S_K0),FY_PRV(1:IBAR))
   ELSEIF (USE_CHARM) THEN
      CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,VV_A(1:IBAR,0,K), &
         RHS_SLAB(1:IBAR,-1,S_K0),RHS_SLAB(1:IBAR,0,S_K0), &
         RHS_SLAB(1:IBAR, 1,S_K0),RHS_SLAB(1:IBAR,2,S_K0),FY_PRV(1:IBAR))
   ELSE
      CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,VV_A(1:IBAR,0,K), &
         RHS_SLAB(1:IBAR,-1,S_K0),RHS_SLAB(1:IBAR,0,S_K0), &
         RHS_SLAB(1:IBAR, 1,S_K0),RHS_SLAB(1:IBAR,2,S_K0),FY_PRV(1:IBAR))
   ENDIF

   DO J=1,JBAR
      RDY_J = RDY(J)
      IF (USE_SUPERBEE) THEN
         CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(0,IBAR,UU_A(0:IBAR,J,K), &
            RHS_SLAB(-1:IBAR-1,J,S_K0),RHS_SLAB(0:IBAR  ,J,S_K0), &
            RHS_SLAB( 1:IBAR+1,J,S_K0),RHS_SLAB(2:IBAR+2,J,S_K0),FX_R(0:IBAR))
         CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,VV_A(1:IBAR,J,K), &
            RHS_SLAB(1:IBAR,J-1,S_K0),RHS_SLAB(1:IBAR,J  ,S_K0), &
            RHS_SLAB(1:IBAR,J+1,S_K0),RHS_SLAB(1:IBAR,J+2,S_K0),FY_CUR(1:IBAR))
         CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,WW_A(1:IBAR,J,K), &
            RHS_SLAB(1:IBAR,J,S_KM1),RHS_SLAB(1:IBAR,J,S_K0), &
            RHS_SLAB(1:IBAR,J,S_KP1),RHS_SLAB(1:IBAR,J,S_KP2),FZ_CUR(1:IBAR))
      ELSEIF (USE_CHARM) THEN
         CALL DIVG_FLUX_LIMIT_CHARM_1D(0,IBAR,UU_A(0:IBAR,J,K), &
            RHS_SLAB(-1:IBAR-1,J,S_K0),RHS_SLAB(0:IBAR  ,J,S_K0), &
            RHS_SLAB( 1:IBAR+1,J,S_K0),RHS_SLAB(2:IBAR+2,J,S_K0),FX_R(0:IBAR))
         CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,VV_A(1:IBAR,J,K), &
            RHS_SLAB(1:IBAR,J-1,S_K0),RHS_SLAB(1:IBAR,J  ,S_K0), &
            RHS_SLAB(1:IBAR,J+1,S_K0),RHS_SLAB(1:IBAR,J+2,S_K0),FY_CUR(1:IBAR))
         CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,WW_A(1:IBAR,J,K), &
            RHS_SLAB(1:IBAR,J,S_KM1),RHS_SLAB(1:IBAR,J,S_K0), &
            RHS_SLAB(1:IBAR,J,S_KP1),RHS_SLAB(1:IBAR,J,S_KP2),FZ_CUR(1:IBAR))
      ELSE
         CALL DIVG_FLUX_LIMIT_ROW_1D(0,IBAR,LIMITER,UU_A(0:IBAR,J,K), &
            RHS_SLAB(-1:IBAR-1,J,S_K0),RHS_SLAB(0:IBAR  ,J,S_K0), &
            RHS_SLAB( 1:IBAR+1,J,S_K0),RHS_SLAB(2:IBAR+2,J,S_K0),FX_R(0:IBAR))
         CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,VV_A(1:IBAR,J,K), &
            RHS_SLAB(1:IBAR,J-1,S_K0),RHS_SLAB(1:IBAR,J  ,S_K0), &
            RHS_SLAB(1:IBAR,J+1,S_K0),RHS_SLAB(1:IBAR,J+2,S_K0),FY_CUR(1:IBAR))
         CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,WW_A(1:IBAR,J,K), &
            RHS_SLAB(1:IBAR,J,S_KM1),RHS_SLAB(1:IBAR,J,S_K0), &
            RHS_SLAB(1:IBAR,J,S_KP1),RHS_SLAB(1:IBAR,J,S_KP2),FZ_CUR(1:IBAR))
      ENDIF

      ! Scan interior I=2..IBAR-1 (I=1 and I=IBAR always have external domain walls so CELL_INDEX/=0)
      ALL_INT = (IBAR >= 3 .AND. J > 1 .AND. J < JBAR .AND. K > 1 .AND. K < KBAR)
      IF (ALL_INT) THEN
         DO I=2,IBAR-1
            IF (CELL_INDEX(I,J,K) /= 0) THEN
               ALL_INT = .FALSE. ; EXIT
            ENDIF
         ENDDO
      ENDIF

      IF (ALL_INT) THEN
         ! Boundary cell I=1
         IC = CELL_INDEX(1,J,K)
         IF (.NOT.CELL_ARR(IC)%SOLID) THEN
            HS0  = RHS_SLAB(1,J,S_K0)
            DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
            IF (CELL_ARR(IC)%WALL_INDEX( 1)==0) DU_P = (FX_R(1)     - HS0)*UU_A(1,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX(-1)==0) DU_M = (FX_R(0)     - HS0)*UU_A(0,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX( 2)==0) DV_P = (FY_CUR(1)   - HS0)*VV_A(1,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX(-2)==0) DV_M = (FY_PRV(1)   - HS0)*VV_A(1,J-1,K)
            IF (CELL_ARR(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_CUR(1)   - HS0)*WW_A(1,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_PRV(1,J) - HS0)*WW_A(1,J,K-1)
            DP(1,J,K) = DP(1,J,K) - ((DU_P - DU_M)*RDX(1) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K)
         ENDIF
         FY_PRV(1)   = FY_CUR(1)
         FZ_PRV(1,J) = FZ_CUR(1)
         ! Branchless SIMD interior cells I=2..IBAR-1
         DO I=2,IBAR-1
            HS0  = RHS_SLAB(I,J,S_K0)
            DU_P = (FX_R(I)     - HS0)*UU_A(I  ,J,K)
            DU_M = (FX_R(I-1)   - HS0)*UU_A(I-1,J,K)
            DV_P = (FY_CUR(I)   - HS0)*VV_A(I,J  ,K)
            DV_M = (FY_PRV(I)   - HS0)*VV_A(I,J-1,K)
            DW_P = (FZ_CUR(I)   - HS0)*WW_A(I,J,K  )
            DW_M = (FZ_PRV(I,J) - HS0)*WW_A(I,J,K-1)
            DP(I,J,K)   = DP(I,J,K) - ((DU_P - DU_M)*RDX(I) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K)
            FY_PRV(I)   = FY_CUR(I)
            FZ_PRV(I,J) = FZ_CUR(I)
         ENDDO
         ! Boundary cell I=IBAR
         IC = CELL_INDEX(IBAR,J,K)
         IF (.NOT.CELL_ARR(IC)%SOLID) THEN
            HS0  = RHS_SLAB(IBAR,J,S_K0)
            DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
            IF (CELL_ARR(IC)%WALL_INDEX( 1)==0) DU_P = (FX_R(IBAR)     - HS0)*UU_A(IBAR  ,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX(-1)==0) DU_M = (FX_R(IBAR-1)   - HS0)*UU_A(IBAR-1,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX( 2)==0) DV_P = (FY_CUR(IBAR)   - HS0)*VV_A(IBAR,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX(-2)==0) DV_M = (FY_PRV(IBAR)   - HS0)*VV_A(IBAR,J-1,K)
            IF (CELL_ARR(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_CUR(IBAR)   - HS0)*WW_A(IBAR,J,K)
            IF (CELL_ARR(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_PRV(IBAR,J) - HS0)*WW_A(IBAR,J,K-1)
            DP(IBAR,J,K) = DP(IBAR,J,K) - ((DU_P - DU_M)*RDX(IBAR) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K)
         ENDIF
         FY_PRV(IBAR)   = FY_CUR(IBAR)
         FZ_PRV(IBAR,J) = FZ_CUR(IBAR)
      ELSE
         DO I=1,IBAR
            IC = CELL_INDEX(I,J,K)
            IF (.NOT.CELL_ARR(IC)%SOLID) THEN
               HS0  = RHS_SLAB(I,J,S_K0)
               DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
               IF (CELL_ARR(IC)%WALL_INDEX( 1)==0) DU_P = (FX_R(I)     - HS0)*UU_A(I  ,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-1)==0) DU_M = (FX_R(I-1)   - HS0)*UU_A(I-1,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX( 2)==0) DV_P = (FY_CUR(I)   - HS0)*VV_A(I,J  ,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-2)==0) DV_M = (FY_PRV(I)   - HS0)*VV_A(I,J-1,K)
               IF (CELL_ARR(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_CUR(I)   - HS0)*WW_A(I,J,K  )
               IF (CELL_ARR(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_PRV(I,J) - HS0)*WW_A(I,J,K-1)
               DP(I,J,K) = DP(I,J,K) - ((DU_P - DU_M)*RDX(I) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K)
            ENDIF
            FY_PRV(I)   = FY_CUR(I)
            FZ_PRV(I,J) = FZ_CUR(I)
         ENDDO
      ENDIF
   ENDDO
ENDDO

END SUBROUTINE DIVG_ENTHALPY_ZSLAB_CHUNK


!> \brief Fused rolling Z-slab species advection divergence DP update (eliminates WORK_PAD, SWORK1..3, WORK7)

SUBROUTINE DIVG_SPECIES_ADV_ZSLAB(NM,M_CUR)

INTEGER, INTENT(IN) :: NM
TYPE(MESH_TYPE), INTENT(INOUT), TARGET :: M_CUR

INTEGER :: N_TOT,N_TR,N_CELLS,NW,NI_PAD,NJ_PAD,O1,O2,O3,O4,O5,O6,O7,O8,NEED_BUF
INTEGER :: TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI,IW,II,JJ,KK,IIG,JJG,KKG,IOR,FI,FJ,FK,FOI,FOJ,FOK
INTEGER :: N,ITG,OAX,IC_M,IC_P,CI_P,CJ_P,CK_P
LOGICAL :: DO_MW,CLAMP_S1
REAL(EB) :: UN,OVEL,RHO_G,RSUM_G,RHG_G,FRAC_G,H_S,DP_LOC,ACC_M,ACC_P
REAL(EB) :: MW_Z_ARR(1:N_TRACKED_SPECIES),RCON_Z(1:N_TRACKED_SPECIES)
REAL(EB) :: F_BULK(1:N_TRACKED_SPECIES),F_CLAMP(1:N_TRACKED_SPECIES),DFU(1:N_TRACKED_SPECIES)
REAL(EB), POINTER, CONTIGUOUS :: DP(:,:,:),UU_P(:,:,:),VV_P(:,:,:),WW_P(:,:,:),RHOP_P(:,:,:),ZZP_P(:,:,:,:)
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1

N_TOT    = N_TOTAL_SCALARS
N_TR     = N_TRACKED_SPECIES
N_CELLS  = UBOUND(M_CUR%CELL,1)
NW       = N_EXTERNAL_WALL_CELLS + N_INTERNAL_WALL_CELLS
DO_MW    = FLUX_LIMITER_MW_CORRECTION .AND. (N_TR > 1)
CLAMP_S1 = FLUX_LIMITER_MW_CORRECTION .AND. (N_TR == 1)

DO N=1,N_TR
   MW_Z_ARR(N) = SPECIES_MIXTURE(N)%MW
   RCON_Z(N)   = SPECIES_MIXTURE(N)%RCON
ENDDO

IF (PREDICTOR) THEN
   DP => M_CUR%DS
   UU_P => M_CUR%U ; VV_P => M_CUR%V ; WW_P => M_CUR%W
   RHOP_P => M_CUR%RHOS ; ZZP_P => M_CUR%ZZS
ELSE
   DP => M_CUR%D
   UU_P => M_CUR%US ; VV_P => M_CUR%VS ; WW_P => M_CUR%WS
   RHOP_P => M_CUR%RHO ; ZZP_P => M_CUR%ZZ
ENDIF

NI_PAD = IBP1 + 3
NJ_PAD = JBP1 + 3
O1 = 1
O2 = O1 + IBAR*JBAR*N_TR                     ! FZ_PRV(1:IBAR,1:JBAR,1:N_TR)
O3 = O2 + 4*NI_PAD*NJ_PAD*(N_TR + 1)         ! Q_SLAB(-1:IBP1+1,-1:JBP1+1,0:N_TR,4)
O4 = O3 + (IBAR + 1)*(N_TR + 1)              ! FX_R(0:IBAR,0:N_TR)
O5 = O4 + IBAR*(N_TR + 1)                    ! FY_PRV(1:IBAR,0:N_TR)
O6 = O5 + IBAR*(N_TR + 1)                    ! FY_CUR(1:IBAR,0:N_TR)
O7 = O6 + IBAR*(N_TR + 1)                    ! FZ_CUR(1:IBAR,0:N_TR)
O8 = O7 + (IBAR + 1)                         ! MW_RSUM(0:IBAR)
NEED_BUF = O8 + IBAR                         ! MW_RMAX(0:IBAR)
CALL DIVG_ENSURE_THREAD_POOL(NEED_BUF)
CALL DIVG_ENSURE_WALL_POOL(NM,NW)

!$OMP PARALLEL PRIVATE(TID,NTHREADS,K_BASE,K_REM,K_LO,K_HI, &
!$OMP& IW,WC,BC,B1,II,JJ,KK,IIG,JJG,KKG,IOR,FI,FJ,FK,FOI,FOJ,FOK,CI_P,CJ_P,CK_P,OAX,IC_M,IC_P, &
!$OMP& UN,OVEL,N,ITG,FRAC_G,RHO_G,RSUM_G,RHG_G,H_S,DP_LOC,ACC_M,ACC_P,F_BULK,F_CLAMP,DFU) &
!$OMP& IF(IBAR*JBAR*KBAR>=16384)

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
   CALL DIVG_SPECIES_ADV_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,I_MAX_TEMP,I_FLUX_LIMITER, &
      DO_MW,CLAMP_S1,UU_P,VV_P,WW_P,RHOP_P,M_CUR%TMP,ZZP_P,M_CUR%RSUM,M_CUR%WORK9,M_CUR%DEL_RHO_D_DEL_Z,H_SENS_Z, &
      M_CUR%RDX,M_CUR%RDY,M_CUR%RDZ,MWR_Z(1:N_TR),MW_Z_ARR,RCON_Z,M_CUR%CELL_INDEX,M_CUR%CELL,DP, &
      DIVG_ZSLAB_POOL(TID)%BUF(O1:O2-1),DIVG_ZSLAB_POOL(TID)%BUF(O2:O3-1), &
      DIVG_ZSLAB_POOL(TID)%BUF(O3:O4-1),DIVG_ZSLAB_POOL(TID)%BUF(O4:O5-1), &
      DIVG_ZSLAB_POOL(TID)%BUF(O5:O6-1),DIVG_ZSLAB_POOL(TID)%BUF(O6:O7-1), &
      DIVG_ZSLAB_POOL(TID)%BUF(O7:O8-1),DIVG_ZSLAB_POOL(TID)%BUF(O8:NEED_BUF))
ENDIF

! Embarrassingly parallel wall boundary + off-wall clamp species advection DP delta computation
!$OMP DO SCHEDULE(STATIC)
SPEC_WALL_COMP: DO IW=1,NW
   DIVG_WALL_POOL(NM)%W_ACT(IW) = 0
   DIVG_WALL_POOL(NM)%O_AX(IW)  = 0
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE == NULL_BOUNDARY) CYCLE SPEC_WALL_COMP
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   II = BC%II ; JJ = BC%JJ ; KK = BC%KK
   IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
   IOR = BC%IOR

   ! (A) Boundary face species advection contribution to DP(IIG,JJG,KKG)
   SELECT CASE(WC%BOUNDARY_TYPE)
      CASE DEFAULT
         SELECT CASE(IOR)
            CASE( 1); UN = UU_P(II  ,JJ  ,KK  )
            CASE(-1); UN = UU_P(II-1,JJ  ,KK  )
            CASE( 2); UN = VV_P(II  ,JJ  ,KK  )
            CASE(-2); UN = VV_P(II  ,JJ-1,KK  )
            CASE( 3); UN = WW_P(II  ,JJ  ,KK  )
            CASE(-3); UN = WW_P(II  ,JJ  ,KK-1)
         END SELECT
      CASE(SOLID_BOUNDARY)
         IF (PREDICTOR) UN = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL_S
         IF (CORRECTOR) UN = -SIGN(1._EB,REAL(IOR,EB))*B1%U_NORMAL
      CASE(INTERPOLATED_BOUNDARY)
         UN = UVW_SAVE(IW)
   END SELECT

   IF (UN /= 0._EB .AND. .NOT.CELL(CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
      IF (WC%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) THEN
         SELECT CASE(IOR)
            CASE( 1); FI = II   ; FJ = JJ   ; FK = KK   ; OVEL = UU_P(FI,FJ,FK)
            CASE(-1); FI = II-1 ; FJ = JJ   ; FK = KK   ; OVEL = UU_P(FI,FJ,FK)
            CASE( 2); FI = II   ; FJ = JJ   ; FK = KK   ; OVEL = VV_P(FI,FJ,FK)
            CASE(-2); FI = II   ; FJ = JJ-1 ; FK = KK   ; OVEL = VV_P(FI,FJ,FK)
            CASE( 3); FI = II   ; FJ = JJ   ; FK = KK   ; OVEL = WW_P(FI,FJ,FK)
            CASE(-3); FI = II   ; FJ = JJ   ; FK = KK-1 ; OVEL = WW_P(FI,FJ,FK)
         END SELECT
         CALL DIVG_EVAL_SPEC_FACE(IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER,DO_MW,CLAMP_S1, &
            FI,FJ,FK,ABS(IOR),OVEL,0,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK)
      ELSE
         F_BULK(1:N_TR) = B1%RHO_F*B1%ZZ_F(1:N_TR)
      ENDIF
      RHO_G  = RHOP_P(IIG,JJG,KKG)
      RSUM_G = M_CUR%RSUM(IIG,JJG,KKG)
      RHG_G  = M_CUR%WORK9(IIG,JJG,KKG)
      ITG    = MIN(I_MAX_TEMP-1,MAX(0,INT(M_CUR%TMP(IIG,JJG,KKG))))
      FRAC_G = M_CUR%TMP(IIG,JJG,KKG) - REAL(ITG,EB)
      DP_LOC = 0._EB
      DO N=1,N_TR
         H_S = H_SENS_Z(ITG,N) + FRAC_G*(H_SENS_Z(ITG+1,N) - H_SENS_Z(ITG,N))
         DP_LOC = DP_LOC + (RCON_Z(N)/RSUM_G - H_S*RHG_G)*(F_BULK(N) - RHO_G*ZZP_P(IIG,JJG,KKG,N))*UN
      ENDDO
      DIVG_WALL_POOL(NM)%D_WALL(IW) = SIGN(1._EB,REAL(IOR,EB))*B1%RDN*DP_LOC/RHO_G
      DIVG_WALL_POOL(NM)%W_K(IW)    = KKG
      DIVG_WALL_POOL(NM)%W_ACT(IW)  = 1
   ENDIF

   ! (B) First off-wall clamped species advection flux delta (fused single-pass pair evaluation)
   IF (WC%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY .AND. WC%BOUNDARY_TYPE /= OPEN_BOUNDARY .AND. &
       I_FLUX_LIMITER /= CENTRAL_LIMITER) THEN
      OAX = 0
      SELECT CASE(IOR)
         CASE( 1)
            IF (UU_P(II+1,JJ,KK) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II+1,JJ,KK))%WALL_INDEX(+1) > 0)) THEN
               FOI = II+1 ; FOJ = JJ ; FOK = KK ; OVEL = UU_P(FOI,FOJ,FOK) ; OAX = 1
               CALL DIVG_EVAL_SPEC_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER,DO_MW,CLAMP_S1, &
                  FOI,FOJ,FOK,1,OVEL,1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK,F_CLAMP)
            ENDIF
         CASE(-1)
            IF (UU_P(II-2,JJ,KK) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II-1,JJ,KK))%WALL_INDEX(-1) > 0)) THEN
               FOI = II-2 ; FOJ = JJ ; FOK = KK ; OVEL = UU_P(FOI,FOJ,FOK) ; OAX = 1
               CALL DIVG_EVAL_SPEC_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER,DO_MW,CLAMP_S1, &
                  FOI,FOJ,FOK,1,OVEL,-1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK,F_CLAMP)
            ENDIF
         CASE( 2)
            IF (VV_P(II,JJ+1,KK) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ+1,KK))%WALL_INDEX(+2) > 0)) THEN
               FOI = II ; FOJ = JJ+1 ; FOK = KK ; OVEL = VV_P(FOI,FOJ,FOK) ; OAX = 2
               CALL DIVG_EVAL_SPEC_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER,DO_MW,CLAMP_S1, &
                  FOI,FOJ,FOK,2,OVEL,1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK,F_CLAMP)
            ENDIF
         CASE(-2)
            IF (VV_P(II,JJ-2,KK) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ-1,KK))%WALL_INDEX(-2) > 0)) THEN
               FOI = II ; FOJ = JJ-2 ; FOK = KK ; OVEL = VV_P(FOI,FOJ,FOK) ; OAX = 2
               CALL DIVG_EVAL_SPEC_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER,DO_MW,CLAMP_S1, &
                  FOI,FOJ,FOK,2,OVEL,-1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK,F_CLAMP)
            ENDIF
         CASE( 3)
            IF (WW_P(II,JJ,KK+1) > 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK+1))%WALL_INDEX(+3) > 0)) THEN
               FOI = II ; FOJ = JJ ; FOK = KK+1 ; OVEL = WW_P(FOI,FOJ,FOK) ; OAX = 3
               CALL DIVG_EVAL_SPEC_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER,DO_MW,CLAMP_S1, &
                  FOI,FOJ,FOK,3,OVEL,1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK,F_CLAMP)
            ENDIF
         CASE(-3)
            IF (WW_P(II,JJ,KK-2) < 0._EB .AND. .NOT.(CELL(CELL_INDEX(II,JJ,KK-1))%WALL_INDEX(-3) > 0)) THEN
               FOI = II ; FOJ = JJ ; FOK = KK-2 ; OVEL = WW_P(FOI,FOJ,FOK) ; OAX = 3
               CALL DIVG_EVAL_SPEC_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,I_FLUX_LIMITER,DO_MW,CLAMP_S1, &
                  FOI,FOJ,FOK,3,OVEL,-1,RHOP_P,ZZP_P,MWR_Z(1:N_TR),MW_Z_ARR,F_BULK,F_CLAMP)
            ENDIF
      END SELECT

      IF (OAX /= 0) THEN
         DFU(1:N_TR) = (F_CLAMP(1:N_TR) - F_BULK(1:N_TR))*OVEL
         ACC_M = 0._EB
         IF (FOI>=1 .AND. FOI<=IBAR .AND. FOJ>=1 .AND. FOJ<=JBAR .AND. FOK>=1 .AND. FOK<=KBAR) THEN
            RHO_G  = RHOP_P(FOI,FOJ,FOK)
            RSUM_G = M_CUR%RSUM(FOI,FOJ,FOK)
            RHG_G  = M_CUR%WORK9(FOI,FOJ,FOK)
            ITG    = MIN(I_MAX_TEMP-1,MAX(0,INT(M_CUR%TMP(FOI,FOJ,FOK))))
            FRAC_G = M_CUR%TMP(FOI,FOJ,FOK) - REAL(ITG,EB)
            DO N=1,N_TR
               H_S   = H_SENS_Z(ITG,N) + FRAC_G*(H_SENS_Z(ITG+1,N) - H_SENS_Z(ITG,N))
               ACC_M = ACC_M + (RCON_Z(N)/RSUM_G - H_S*RHG_G)*DFU(N)
            ENDDO
            SELECT CASE(OAX)
               CASE(1); ACC_M = -ACC_M*RDX(FOI)/RHO_G
               CASE(2); ACC_M = -ACC_M*RDY(FOJ)/RHO_G
               CASE(3); ACC_M = -ACC_M*RDZ(FOK)/RHO_G
            END SELECT
         ENDIF
         CI_P = FOI ; CJ_P = FOJ ; CK_P = FOK
         SELECT CASE(OAX)
            CASE(1); CI_P = FOI + 1
            CASE(2); CJ_P = FOJ + 1
            CASE(3); CK_P = FOK + 1
         END SELECT
         ACC_P = 0._EB
         IF (CI_P>=1 .AND. CI_P<=IBAR .AND. CJ_P>=1 .AND. CJ_P<=JBAR .AND. CK_P>=1 .AND. CK_P<=KBAR) THEN
            RHO_G  = RHOP_P(CI_P,CJ_P,CK_P)
            RSUM_G = M_CUR%RSUM(CI_P,CJ_P,CK_P)
            RHG_G  = M_CUR%WORK9(CI_P,CJ_P,CK_P)
            ITG    = MIN(I_MAX_TEMP-1,MAX(0,INT(M_CUR%TMP(CI_P,CJ_P,CK_P))))
            FRAC_G = M_CUR%TMP(CI_P,CJ_P,CK_P) - REAL(ITG,EB)
            DO N=1,N_TR
               H_S   = H_SENS_Z(ITG,N) + FRAC_G*(H_SENS_Z(ITG+1,N) - H_SENS_Z(ITG,N))
               ACC_P = ACC_P + (RCON_Z(N)/RSUM_G - H_S*RHG_G)*DFU(N)
            ENDDO
            SELECT CASE(OAX)
               CASE(1); ACC_P = ACC_P*RDX(CI_P)/RHO_G
               CASE(2); ACC_P = ACC_P*RDY(CJ_P)/RHO_G
               CASE(3); ACC_P = ACC_P*RDZ(CK_P)/RHO_G
            END SELECT
         ENDIF
         DIVG_WALL_POOL(NM)%D_OFF_M(IW) = ACC_M
         DIVG_WALL_POOL(NM)%D_OFF_P(IW) = ACC_P
         DIVG_WALL_POOL(NM)%O_I(IW) = FOI ; DIVG_WALL_POOL(NM)%O_J(IW) = FOJ
         DIVG_WALL_POOL(NM)%O_K(IW) = FOK ; DIVG_WALL_POOL(NM)%O_AX(IW) = OAX
      ENDIF
   ENDIF
ENDDO SPEC_WALL_COMP
!$OMP END DO

! Parallel K-partitioned deterministic scatter of active species advection DP deltas

IF (K_LO <= K_HI) THEN
   DO IW=1,NW
      IF (DIVG_WALL_POOL(NM)%W_ACT(IW) /= 0) THEN
         KKG = DIVG_WALL_POOL(NM)%W_K(IW)
         IF (KKG >= K_LO .AND. KKG <= K_HI) THEN
            BC => BOUNDARY_COORD(WALL(IW)%BC_INDEX)
            DP(BC%IIG,BC%JJG,KKG) = DP(BC%IIG,BC%JJG,KKG) + DIVG_WALL_POOL(NM)%D_WALL(IW)
         ENDIF
      ENDIF
      OAX = DIVG_WALL_POOL(NM)%O_AX(IW)
      IF (OAX /= 0) THEN
         FOK = DIVG_WALL_POOL(NM)%O_K(IW)
         IF ((FOK >= K_LO .AND. FOK <= K_HI) .OR. (OAX == 3 .AND. FOK+1 >= K_LO .AND. FOK+1 <= K_HI)) THEN
            FOI = DIVG_WALL_POOL(NM)%O_I(IW) ; FOJ = DIVG_WALL_POOL(NM)%O_J(IW)
            IF (FOI>=1 .AND. FOI<=IBAR .AND. FOJ>=1 .AND. FOJ<=JBAR .AND. FOK>=K_LO .AND. FOK<=K_HI) THEN
               IC_M = CELL_INDEX(FOI,FOJ,FOK)
               IF (.NOT.CELL(IC_M)%SOLID .AND. CELL(IC_M)%WALL_INDEX(OAX) == 0) &
                  DP(FOI,FOJ,FOK) = DP(FOI,FOJ,FOK) + DIVG_WALL_POOL(NM)%D_OFF_M(IW)
            ENDIF
            SELECT CASE(OAX)
               CASE(1); FOI = FOI + 1
               CASE(2); FOJ = FOJ + 1
               CASE(3); FOK = FOK + 1
            END SELECT
            IF (FOI>=1 .AND. FOI<=IBAR .AND. FOJ>=1 .AND. FOJ<=JBAR .AND. FOK>=K_LO .AND. FOK<=K_HI) THEN
               IC_P = CELL_INDEX(FOI,FOJ,FOK)
               IF (.NOT.CELL(IC_P)%SOLID .AND. CELL(IC_P)%WALL_INDEX(-OAX) == 0) &
                  DP(FOI,FOJ,FOK) = DP(FOI,FOJ,FOK) + DIVG_WALL_POOL(NM)%D_OFF_P(IW)
            ENDIF
         ENDIF
      ENDIF
   ENDDO
ENDIF
!$OMP END PARALLEL

END SUBROUTINE DIVG_SPECIES_ADV_ZSLAB


PURE SUBROUTINE DIVG_COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_PL,RHOP_A,ZZP_A,MWR_Z,Q_PL)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,K_PL
LOGICAL, INTENT(IN) :: DO_MW
REAL(EB), INTENT(IN) :: RHOP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR)
REAL(EB), INTENT(OUT) :: Q_PL(-1:IBP1+1,-1:JBP1+1,0:N_TR)
INTEGER :: I,J,N
REAL(EB) :: MWR_N

DO N=1,N_TR
   DO J=-1,JBP1+1
      DO I=-1,IBP1+1
         Q_PL(I,J,N) = RHOP_A(I,J,K_PL)*ZZP_A(I,J,K_PL,N)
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

END SUBROUTINE DIVG_COMPUTE_Q_PLANE


PURE SUBROUTINE DIVG_APPLY_MW_CORR_ROW(I1,I2,N_TR,MWR_Z,MW_Z,F_ROW,RSUM_R,RMAX_R,IMAX_R)

INTEGER, INTENT(IN) :: I1,I2,N_TR
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR),MW_Z(1:N_TR)
REAL(EB), INTENT(INOUT) :: F_ROW(I1:I2,0:N_TR),RSUM_R(I1:I2),RMAX_R(I1:I2)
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

END SUBROUTINE DIVG_APPLY_MW_CORR_ROW


PURE SUBROUTINE DIVG_SPECIES_ADV_ZSLAB_CHUNK(IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI, &
   N_TOT,N_TR,N_CELLS,IMAX_T,LIMITER,DO_MW,CLAMP_S1, &
   UU_A,VV_A,WW_A,RHOP_A,TMP_A,ZZP_A,RSUM_A,RHG_A,DEL_RDZ,HS_TAB, &
   RDX,RDY,RDZ,MWR_Z,MW_Z,RCON_Z,CELL_INDEX,CELL_ARR,DP, &
   FZ_PRV,Q_SLAB,FX_R,FY_PRV,FY_CUR,FZ_CUR,MW_RSUM,MW_RMAX)

INTEGER, INTENT(IN) :: IBAR,JBAR,KBAR,IBP1,JBP1,KBP1,K_LO,K_HI,N_TOT,N_TR,N_CELLS,IMAX_T,LIMITER
LOGICAL, INTENT(IN) :: DO_MW,CLAMP_S1
REAL(EB), INTENT(IN) :: UU_A(-1:IBP1,0:JBP1,0:KBP1),VV_A(0:IBP1,-1:JBP1,0:KBP1),WW_A(0:IBP1,0:JBP1,-1:KBP1)
REAL(EB), INTENT(IN) :: RHOP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1),TMP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: RSUM_A(0:IBP1,0:JBP1,0:KBP1),RHG_A(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(IN) :: DEL_RDZ(0:IBP1,0:JBP1,0:KBP1,1:N_TOT),HS_TAB(0:IMAX_T,1:N_TOT)
REAL(EB), INTENT(IN) :: RDX(0:IBP1),RDY(0:JBP1),RDZ(0:KBP1),MWR_Z(1:N_TR),MW_Z(1:N_TR),RCON_Z(1:N_TR)
INTEGER, INTENT(IN) :: CELL_INDEX(0:IBP1,0:JBP1,0:KBP1)
TYPE(CELL_TYPE), INTENT(IN) :: CELL_ARR(0:N_CELLS)
REAL(EB), INTENT(INOUT) :: DP(0:IBP1,0:JBP1,0:KBP1)
REAL(EB), INTENT(INOUT) :: FZ_PRV(1:IBAR,1:JBAR,1:N_TR)
REAL(EB), INTENT(INOUT) :: Q_SLAB(-1:IBP1+1,-1:JBP1+1,0:N_TR,4)
REAL(EB), INTENT(INOUT) :: FX_R(0:IBAR,0:N_TR),FY_PRV(1:IBAR,0:N_TR),FY_CUR(1:IBAR,0:N_TR),FZ_CUR(1:IBAR,0:N_TR)
REAL(EB), INTENT(INOUT) :: MW_RSUM(0:IBAR),MW_RMAX(0:IBAR)

INTEGER :: I,J,K,K0,N,IC,ITG,S_KM1,S_K0,S_KP1,S_KP2,S_TMP,N_START
INTEGER :: IMAX_R(0:IBAR),ITG_R(1:IBAR)
LOGICAL :: ALL_INT,USE_CHARM,USE_SUPERBEE
REAL(EB) :: FRAC_R(1:IBAR),RRSUM_R(1:IBAR),RHG_R(1:IBAR),DP_ACC_R(1:IBAR)
REAL(EB) :: RDY_J,RDZ_K,RZ0,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M,U_DEL_Z,FRAC_G,H_S,DP_ACC,RSUM_G,RHG_G,RCON_N

IF (KBAR < 0) RETURN
USE_CHARM    = (LIMITER == CHARM_LIMITER)
USE_SUPERBEE = (LIMITER == SUPERBEE_LIMITER)
S_KM1 = 1 ; S_K0 = 2 ; S_KP1 = 3 ; S_KP2 = 4
N_START = MERGE(0, 1, DO_MW)

CALL DIVG_COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO-2,RHOP_A,ZZP_A,MWR_Z,Q_SLAB(:,:,:,1))
CALL DIVG_COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO-1,RHOP_A,ZZP_A,MWR_Z,Q_SLAB(:,:,:,2))
CALL DIVG_COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO  ,RHOP_A,ZZP_A,MWR_Z,Q_SLAB(:,:,:,3))
CALL DIVG_COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K_LO+1,RHOP_A,ZZP_A,MWR_Z,Q_SLAB(:,:,:,4))

K0 = K_LO - 1
DO J=1,JBAR
   IF (USE_SUPERBEE) THEN
      DO N=N_START,N_TR
         CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,WW_A(1:IBAR,J,K0), &
            Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
            Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
      ENDDO
   ELSEIF (USE_CHARM) THEN
      DO N=N_START,N_TR
         CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,WW_A(1:IBAR,J,K0), &
            Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
            Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
      ENDDO
   ELSE
      DO N=N_START,N_TR
         CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,WW_A(1:IBAR,J,K0), &
            Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
            Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
      ENDDO
   ENDIF
   IF (DO_MW) THEN
      CALL DIVG_APPLY_MW_CORR_ROW(1,IBAR,N_TR,MWR_Z,MW_Z,FZ_CUR,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
   ELSEIF (CLAMP_S1) THEN
      DO I=1,IBAR
         FZ_CUR(I,1) = MAX(0._EB, FZ_CUR(I,1))
      ENDDO
   ENDIF
   DO N=1,N_TR
      DO I=1,IBAR
         FZ_PRV(I,J,N) = FZ_CUR(I,N)
      ENDDO
   ENDDO
ENDDO

DO K=K_LO,K_HI
   RDZ_K = RDZ(K)
   S_TMP = S_KM1 ; S_KM1 = S_K0 ; S_K0 = S_KP1 ; S_KP1 = S_KP2 ; S_KP2 = S_TMP
   CALL DIVG_COMPUTE_Q_PLANE(IBP1,JBP1,KBP1,N_TOT,N_TR,DO_MW,K+2,RHOP_A,ZZP_A,MWR_Z,Q_SLAB(:,:,:,S_KP2))

   IF (USE_SUPERBEE) THEN
      DO N=N_START,N_TR
         CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,VV_A(1:IBAR,0,K), &
            Q_SLAB(1:IBAR,-1,N,S_K0),Q_SLAB(1:IBAR,0,N,S_K0), &
            Q_SLAB(1:IBAR, 1,N,S_K0),Q_SLAB(1:IBAR,2,N,S_K0),FY_PRV(1:IBAR,N))
      ENDDO
   ELSEIF (USE_CHARM) THEN
      DO N=N_START,N_TR
         CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,VV_A(1:IBAR,0,K), &
            Q_SLAB(1:IBAR,-1,N,S_K0),Q_SLAB(1:IBAR,0,N,S_K0), &
            Q_SLAB(1:IBAR, 1,N,S_K0),Q_SLAB(1:IBAR,2,N,S_K0),FY_PRV(1:IBAR,N))
      ENDDO
   ELSE
      DO N=N_START,N_TR
         CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,VV_A(1:IBAR,0,K), &
            Q_SLAB(1:IBAR,-1,N,S_K0),Q_SLAB(1:IBAR,0,N,S_K0), &
            Q_SLAB(1:IBAR, 1,N,S_K0),Q_SLAB(1:IBAR,2,N,S_K0),FY_PRV(1:IBAR,N))
      ENDDO
   ENDIF
   IF (DO_MW) THEN
      CALL DIVG_APPLY_MW_CORR_ROW(1,IBAR,N_TR,MWR_Z,MW_Z,FY_PRV,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
   ELSEIF (CLAMP_S1) THEN
      DO I=1,IBAR
         FY_PRV(I,1) = MAX(0._EB, FY_PRV(I,1))
      ENDDO
   ENDIF

   DO J=1,JBAR
      RDY_J = RDY(J)

      IF (USE_SUPERBEE) THEN
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(0,IBAR,UU_A(0:IBAR,J,K), &
               Q_SLAB(-1:IBAR-1,J,N,S_K0),Q_SLAB(0:IBAR  ,J,N,S_K0), &
               Q_SLAB( 1:IBAR+1,J,N,S_K0),Q_SLAB(2:IBAR+2,J,N,S_K0),FX_R(0:IBAR,N))
         ENDDO
      ELSEIF (USE_CHARM) THEN
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_CHARM_1D(0,IBAR,UU_A(0:IBAR,J,K), &
               Q_SLAB(-1:IBAR-1,J,N,S_K0),Q_SLAB(0:IBAR  ,J,N,S_K0), &
               Q_SLAB( 1:IBAR+1,J,N,S_K0),Q_SLAB(2:IBAR+2,J,N,S_K0),FX_R(0:IBAR,N))
         ENDDO
      ELSE
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_ROW_1D(0,IBAR,LIMITER,UU_A(0:IBAR,J,K), &
               Q_SLAB(-1:IBAR-1,J,N,S_K0),Q_SLAB(0:IBAR  ,J,N,S_K0), &
               Q_SLAB( 1:IBAR+1,J,N,S_K0),Q_SLAB(2:IBAR+2,J,N,S_K0),FX_R(0:IBAR,N))
         ENDDO
      ENDIF
      IF (DO_MW) THEN
         CALL DIVG_APPLY_MW_CORR_ROW(0,IBAR,N_TR,MWR_Z,MW_Z,FX_R,MW_RSUM(0:IBAR),MW_RMAX(0:IBAR),IMAX_R(0:IBAR))
      ELSEIF (CLAMP_S1) THEN
         DO I=0,IBAR
            FX_R(I,1) = MAX(0._EB, FX_R(I,1))
         ENDDO
      ENDIF

      IF (USE_SUPERBEE) THEN
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,VV_A(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J-1,N,S_K0),Q_SLAB(1:IBAR,J  ,N,S_K0), &
               Q_SLAB(1:IBAR,J+1,N,S_K0),Q_SLAB(1:IBAR,J+2,N,S_K0),FY_CUR(1:IBAR,N))
         ENDDO
      ELSEIF (USE_CHARM) THEN
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,VV_A(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J-1,N,S_K0),Q_SLAB(1:IBAR,J  ,N,S_K0), &
               Q_SLAB(1:IBAR,J+1,N,S_K0),Q_SLAB(1:IBAR,J+2,N,S_K0),FY_CUR(1:IBAR,N))
         ENDDO
      ELSE
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,VV_A(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J-1,N,S_K0),Q_SLAB(1:IBAR,J  ,N,S_K0), &
               Q_SLAB(1:IBAR,J+1,N,S_K0),Q_SLAB(1:IBAR,J+2,N,S_K0),FY_CUR(1:IBAR,N))
         ENDDO
      ENDIF
      IF (DO_MW) THEN
         CALL DIVG_APPLY_MW_CORR_ROW(1,IBAR,N_TR,MWR_Z,MW_Z,FY_CUR,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
      ELSEIF (CLAMP_S1) THEN
         DO I=1,IBAR
            FY_CUR(I,1) = MAX(0._EB, FY_CUR(I,1))
         ENDDO
      ENDIF

      IF (USE_SUPERBEE) THEN
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_SUPERBEE_1D(1,IBAR,WW_A(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
               Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
         ENDDO
      ELSEIF (USE_CHARM) THEN
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_CHARM_1D(1,IBAR,WW_A(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
               Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
         ENDDO
      ELSE
         DO N=N_START,N_TR
            CALL DIVG_FLUX_LIMIT_ROW_1D(1,IBAR,LIMITER,WW_A(1:IBAR,J,K), &
               Q_SLAB(1:IBAR,J,N,S_KM1),Q_SLAB(1:IBAR,J,N,S_K0), &
               Q_SLAB(1:IBAR,J,N,S_KP1),Q_SLAB(1:IBAR,J,N,S_KP2),FZ_CUR(1:IBAR,N))
         ENDDO
      ENDIF
      IF (DO_MW) THEN
         CALL DIVG_APPLY_MW_CORR_ROW(1,IBAR,N_TR,MWR_Z,MW_Z,FZ_CUR,MW_RSUM(1:IBAR),MW_RMAX(1:IBAR),IMAX_R(1:IBAR))
      ELSEIF (CLAMP_S1) THEN
         DO I=1,IBAR
            FZ_CUR(I,1) = MAX(0._EB, FZ_CUR(I,1))
         ENDDO
      ENDIF

      ! Scan interior I=2..IBAR-1 (I=1 and I=IBAR always have external domain walls so CELL_INDEX/=0)
      ALL_INT = (IBAR >= 3 .AND. J > 1 .AND. J < JBAR .AND. K > 1 .AND. K < KBAR)
      IF (ALL_INT) THEN
         DO I=2,IBAR-1
            IF (CELL_INDEX(I,J,K) /= 0) THEN
               ALL_INT = .FALSE. ; EXIT
            ENDIF
         ENDDO
      ENDIF

      IF (ALL_INT) THEN
         ! Boundary cell I=1
         IC = CELL_INDEX(1,J,K)
         IF (.NOT.CELL_ARR(IC)%SOLID) THEN
            ITG    = MIN(IMAX_T-1,MAX(0,INT(TMP_A(1,J,K))))
            FRAC_G = TMP_A(1,J,K) - REAL(ITG,EB)
            RSUM_G = 1._EB/RSUM_A(1,J,K)
            RHG_G  = RHG_A(1,J,K)
            DP_ACC = 0._EB
            DO N=1,N_TR
               RZ0  = Q_SLAB(1,J,N,S_K0)
               DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
               IF (CELL_ARR(IC)%WALL_INDEX( 1)==0) DU_P = (FX_R(1,N)     - RZ0)*UU_A(1,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-1)==0) DU_M = (FX_R(0,N)     - RZ0)*UU_A(0,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX( 2)==0) DV_P = (FY_CUR(1,N)   - RZ0)*VV_A(1,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-2)==0) DV_M = (FY_PRV(1,N)   - RZ0)*VV_A(1,J-1,K)
               IF (CELL_ARR(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_CUR(1,N)   - RZ0)*WW_A(1,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_PRV(1,J,N) - RZ0)*WW_A(1,J,K-1)
               U_DEL_Z = (DU_P - DU_M)*RDX(1) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K
               H_S     = HS_TAB(ITG,N) + FRAC_G*(HS_TAB(ITG+1,N) - HS_TAB(ITG,N))
               DP_ACC  = DP_ACC + (RCON_Z(N)*RSUM_G - H_S*RHG_G)*(DEL_RDZ(1,J,K,N) - U_DEL_Z)
            ENDDO
            DP(1,J,K) = DP(1,J,K) + DP_ACC/RHOP_A(1,J,K)
         ENDIF
         ! Boundary cell I=IBAR
         IC = CELL_INDEX(IBAR,J,K)
         IF (.NOT.CELL_ARR(IC)%SOLID) THEN
            ITG    = MIN(IMAX_T-1,MAX(0,INT(TMP_A(IBAR,J,K))))
            FRAC_G = TMP_A(IBAR,J,K) - REAL(ITG,EB)
            RSUM_G = 1._EB/RSUM_A(IBAR,J,K)
            RHG_G  = RHG_A(IBAR,J,K)
            DP_ACC = 0._EB
            DO N=1,N_TR
               RZ0  = Q_SLAB(IBAR,J,N,S_K0)
               DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
               IF (CELL_ARR(IC)%WALL_INDEX( 1)==0) DU_P = (FX_R(IBAR,N)     - RZ0)*UU_A(IBAR  ,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-1)==0) DU_M = (FX_R(IBAR-1,N)   - RZ0)*UU_A(IBAR-1,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX( 2)==0) DV_P = (FY_CUR(IBAR,N)   - RZ0)*VV_A(IBAR,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-2)==0) DV_M = (FY_PRV(IBAR,N)   - RZ0)*VV_A(IBAR,J-1,K)
               IF (CELL_ARR(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_CUR(IBAR,N)   - RZ0)*WW_A(IBAR,J,K)
               IF (CELL_ARR(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_PRV(IBAR,J,N) - RZ0)*WW_A(IBAR,J,K-1)
               U_DEL_Z = (DU_P - DU_M)*RDX(IBAR) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K
               H_S     = HS_TAB(ITG,N) + FRAC_G*(HS_TAB(ITG+1,N) - HS_TAB(ITG,N))
               DP_ACC  = DP_ACC + (RCON_Z(N)*RSUM_G - H_S*RHG_G)*(DEL_RDZ(IBAR,J,K,N) - U_DEL_Z)
            ENDDO
            DP(IBAR,J,K) = DP(IBAR,J,K) + DP_ACC/RHOP_A(IBAR,J,K)
         ENDIF
         ! Branchless SIMD interior cells I=2..IBAR-1
         DO I=2,IBAR-1
            ITG_R(I)    = MIN(IMAX_T-1,MAX(0,INT(TMP_A(I,J,K))))
            FRAC_R(I)   = TMP_A(I,J,K) - REAL(ITG_R(I),EB)
            RRSUM_R(I)  = 1._EB/RSUM_A(I,J,K)
            RHG_R(I)    = RHG_A(I,J,K)
            DP_ACC_R(I) = 0._EB
         ENDDO
         DO N=1,N_TR
            RCON_N = RCON_Z(N)
            FY_PRV(1,N)      = FY_CUR(1,N)
            FZ_PRV(1,J,N)    = FZ_CUR(1,N)
            DO I=2,IBAR-1
               RZ0  = Q_SLAB(I,J,N,S_K0)
               DU_P = (FX_R(I,N)     - RZ0)*UU_A(I  ,J,K)
               DU_M = (FX_R(I-1,N)   - RZ0)*UU_A(I-1,J,K)
               DV_P = (FY_CUR(I,N)   - RZ0)*VV_A(I,J  ,K)
               DV_M = (FY_PRV(I,N)   - RZ0)*VV_A(I,J-1,K)
               DW_P = (FZ_CUR(I,N)   - RZ0)*WW_A(I,J,K  )
               DW_M = (FZ_PRV(I,J,N) - RZ0)*WW_A(I,J,K-1)
               U_DEL_Z     = (DU_P - DU_M)*RDX(I) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K
               H_S         = HS_TAB(ITG_R(I),N) + FRAC_R(I)*(HS_TAB(ITG_R(I)+1,N) - HS_TAB(ITG_R(I),N))
               DP_ACC_R(I) = DP_ACC_R(I) + (RCON_N*RRSUM_R(I) - H_S*RHG_R(I))*(DEL_RDZ(I,J,K,N) - U_DEL_Z)
               FY_PRV(I,N)   = FY_CUR(I,N)
               FZ_PRV(I,J,N) = FZ_CUR(I,N)
            ENDDO
            FY_PRV(IBAR,N)   = FY_CUR(IBAR,N)
            FZ_PRV(IBAR,J,N) = FZ_CUR(IBAR,N)
         ENDDO
         DO I=2,IBAR-1
            DP(I,J,K) = DP(I,J,K) + DP_ACC_R(I)/RHOP_A(I,J,K)
         ENDDO
      ELSE
         DO I=1,IBAR
            IC = CELL_INDEX(I,J,K)
            IF (.NOT.CELL_ARR(IC)%SOLID) THEN
               ITG    = MIN(IMAX_T-1,MAX(0,INT(TMP_A(I,J,K))))
               FRAC_G = TMP_A(I,J,K) - REAL(ITG,EB)
               RSUM_G = 1._EB/RSUM_A(I,J,K)
               RHG_G  = RHG_A(I,J,K)
               DP_ACC = 0._EB
               DO N=1,N_TR
                  RZ0  = Q_SLAB(I,J,N,S_K0)
                  DU_P = 0._EB ; DU_M = 0._EB ; DV_P = 0._EB ; DV_M = 0._EB ; DW_P = 0._EB ; DW_M = 0._EB
                  IF (CELL_ARR(IC)%WALL_INDEX( 1)==0) DU_P = (FX_R(I,N)     - RZ0)*UU_A(I  ,J,K)
                  IF (CELL_ARR(IC)%WALL_INDEX(-1)==0) DU_M = (FX_R(I-1,N)   - RZ0)*UU_A(I-1,J,K)
                  IF (CELL_ARR(IC)%WALL_INDEX( 2)==0) DV_P = (FY_CUR(I,N)   - RZ0)*VV_A(I,J  ,K)
                  IF (CELL_ARR(IC)%WALL_INDEX(-2)==0) DV_M = (FY_PRV(I,N)   - RZ0)*VV_A(I,J-1,K)
                  IF (CELL_ARR(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_CUR(I,N)   - RZ0)*WW_A(I,J,K  )
                  IF (CELL_ARR(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_PRV(I,J,N) - RZ0)*WW_A(I,J,K-1)
                  U_DEL_Z = (DU_P - DU_M)*RDX(I) + (DV_P - DV_M)*RDY_J + (DW_P - DW_M)*RDZ_K
                  H_S     = HS_TAB(ITG,N) + FRAC_G*(HS_TAB(ITG+1,N) - HS_TAB(ITG,N))
                  DP_ACC  = DP_ACC + (RCON_Z(N)*RSUM_G - H_S*RHG_G)*(DEL_RDZ(I,J,K,N) - U_DEL_Z)
               ENDDO
               DP(I,J,K) = DP(I,J,K) + DP_ACC/RHOP_A(I,J,K)
            ENDIF
            DO N=1,N_TR
               FY_PRV(I,N)   = FY_CUR(I,N)
               FZ_PRV(I,J,N) = FZ_CUR(I,N)
            ENDDO
         ENDDO
      ENDIF
   ENDDO
ENDDO

END SUBROUTINE DIVG_SPECIES_ADV_ZSLAB_CHUNK


PURE SUBROUTINE DIVG_EVAL_SPEC_FACE(IBP1,JBP1,KBP1,N_TOT,N_TR,LIMITER,DO_MW,CLAMP_S1, &
   FI,FJ,FK,IAX,VEL,CLAMP_DIR,RHOP_A,ZZP_A,MWR_Z,MW_Z,F_OUT)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,LIMITER,FI,FJ,FK,IAX,CLAMP_DIR
LOGICAL, INTENT(IN) :: DO_MW,CLAMP_S1
REAL(EB), INTENT(IN) :: VEL
REAL(EB), INTENT(IN) :: RHOP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR),MW_Z(1:N_TR)
REAL(EB), INTENT(OUT) :: F_OUT(1:N_TR)

INTEGER :: DI,DJ,DK,N,M,IDX_MAX
REAL(EB) :: RM1,R0,RP1,RP2,QM1,Q0,QP1,QP2,Q0_M1,Q0_0,Q0_P1,Q0_P2,F0_VAL,RSUM_V,RMAX_V

DI = 0 ; DJ = 0 ; DK = 0
SELECT CASE(IAX)
   CASE(1); DI = 1
   CASE(2); DJ = 1
   CASE(3); DK = 1
END SELECT

IF (CLAMP_DIR == 1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   R0 = RHOP_A(FI,FJ,FK)
   DO N=1,N_TR
      F_OUT(N) = R0*ZZP_A(FI,FJ,FK,N)
   ENDDO
   IF (DO_MW) THEN
      Q0_0 = 0._EB
      DO M=1,N_TR
         Q0_0 = Q0_0 + MWR_Z(M)*ZZP_A(FI,FJ,FK,M)
      ENDDO
      F0_VAL = R0*Q0_0
      RMAX_V = F_OUT(1) ; IDX_MAX = 1 ; RSUM_V = F_OUT(1)*MWR_Z(1)
      DO M=2,N_TR
         RSUM_V = RSUM_V + F_OUT(M)*MWR_Z(M)
         IF (F_OUT(M) > RMAX_V) THEN
            RMAX_V = F_OUT(M) ; IDX_MAX = M
         ENDIF
      ENDDO
      F_OUT(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM_V) + RMAX_V*MWR_Z(IDX_MAX))
   ELSEIF (CLAMP_S1) THEN
      F_OUT(1) = MAX(0._EB, F_OUT(1))
   ENDIF
   RETURN
ELSEIF (CLAMP_DIR == -1 .AND. LIMITER /= CENTRAL_LIMITER) THEN
   RP1 = RHOP_A(FI+DI,FJ+DJ,FK+DK)
   DO N=1,N_TR
      F_OUT(N) = RP1*ZZP_A(FI+DI,FJ+DJ,FK+DK,N)
   ENDDO
   IF (DO_MW) THEN
      Q0_P1 = 0._EB
      DO M=1,N_TR
         Q0_P1 = Q0_P1 + MWR_Z(M)*ZZP_A(FI+DI,FJ+DJ,FK+DK,M)
      ENDDO
      F0_VAL = RP1*Q0_P1
      RMAX_V = F_OUT(1) ; IDX_MAX = 1 ; RSUM_V = F_OUT(1)*MWR_Z(1)
      DO M=2,N_TR
         RSUM_V = RSUM_V + F_OUT(M)*MWR_Z(M)
         IF (F_OUT(M) > RMAX_V) THEN
            RMAX_V = F_OUT(M) ; IDX_MAX = M
         ENDIF
      ENDDO
      F_OUT(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM_V) + RMAX_V*MWR_Z(IDX_MAX))
   ELSEIF (CLAMP_S1) THEN
      F_OUT(1) = MAX(0._EB, F_OUT(1))
   ENDIF
   RETURN
ENDIF

RM1 = RHOP_A(FI-DI  ,FJ-DJ  ,FK-DK  )
R0  = RHOP_A(FI     ,FJ     ,FK     )
RP1 = RHOP_A(FI+DI  ,FJ+DJ  ,FK+DK  )
RP2 = RHOP_A(FI+2*DI,FJ+2*DJ,FK+2*DK)

Q0_M1 = 0._EB ; Q0_0 = 0._EB ; Q0_P1 = 0._EB ; Q0_P2 = 0._EB
IF (DO_MW) THEN
   DO N=1,N_TR
      QM1 = ZZP_A(FI-DI  ,FJ-DJ  ,FK-DK  ,N)
      Q0  = ZZP_A(FI     ,FJ     ,FK     ,N)
      QP1 = ZZP_A(FI+DI  ,FJ+DJ  ,FK+DK  ,N)
      QP2 = ZZP_A(FI+2*DI,FJ+2*DJ,FK+2*DK,N)
      Q0_M1 = Q0_M1 + MWR_Z(N)*QM1
      Q0_0  = Q0_0  + MWR_Z(N)*Q0
      Q0_P1 = Q0_P1 + MWR_Z(N)*QP1
      Q0_P2 = Q0_P2 + MWR_Z(N)*QP2
      F_OUT(N) = DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,RM1*QM1,R0*Q0,RP1*QP1,RP2*QP2)
   ENDDO
   F0_VAL = DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,RM1*Q0_M1,R0*Q0_0,RP1*Q0_P1,RP2*Q0_P2)
   RMAX_V = F_OUT(1) ; IDX_MAX = 1 ; RSUM_V = F_OUT(1)*MWR_Z(1)
   DO M=2,N_TR
      RSUM_V = RSUM_V + F_OUT(M)*MWR_Z(M)
      IF (F_OUT(M) > RMAX_V) THEN
         RMAX_V = F_OUT(M) ; IDX_MAX = M
      ENDIF
   ENDDO
   F_OUT(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM_V) + RMAX_V*MWR_Z(IDX_MAX))
ELSE
   DO N=1,N_TR
      QM1 = RM1*ZZP_A(FI-DI  ,FJ-DJ  ,FK-DK  ,N)
      Q0  = R0 *ZZP_A(FI     ,FJ     ,FK     ,N)
      QP1 = RP1*ZZP_A(FI+DI  ,FJ+DJ  ,FK+DK  ,N)
      QP2 = RP2*ZZP_A(FI+2*DI,FJ+2*DJ,FK+2*DK,N)
      F_OUT(N) = DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,QM1,Q0,QP1,QP2)
   ENDDO
   IF (CLAMP_S1) F_OUT(1) = MAX(0._EB, F_OUT(1))
ENDIF

END SUBROUTINE DIVG_EVAL_SPEC_FACE


PURE SUBROUTINE DIVG_EVAL_SPEC_FACE_PAIR(IBP1,JBP1,KBP1,N_TOT,N_TR,LIMITER,DO_MW,CLAMP_S1, &
   FI,FJ,FK,IAX,VEL,CLAMP_DIR,RHOP_A,ZZP_A,MWR_Z,MW_Z,F_BULK,F_CLAMP)

INTEGER, INTENT(IN) :: IBP1,JBP1,KBP1,N_TOT,N_TR,LIMITER,FI,FJ,FK,IAX,CLAMP_DIR
LOGICAL, INTENT(IN) :: DO_MW,CLAMP_S1
REAL(EB), INTENT(IN) :: VEL
REAL(EB), INTENT(IN) :: RHOP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1)
REAL(EB), INTENT(IN) :: ZZP_A(-1:IBP1+1,-1:JBP1+1,-1:KBP1+1,1:N_TOT)
REAL(EB), INTENT(IN) :: MWR_Z(1:N_TR),MW_Z(1:N_TR)
REAL(EB), INTENT(OUT) :: F_BULK(1:N_TR),F_CLAMP(1:N_TR)

INTEGER :: DI,DJ,DK,N,M,IDX_MAX
REAL(EB) :: RM1,R0,RP1,RP2,ZM1,Z0,ZP1,ZP2,Q0_M1,Q0_0,Q0_P1,Q0_P2,F0_VAL,RSUM_V,RMAX_V

DI = 0 ; DJ = 0 ; DK = 0
SELECT CASE(IAX)
   CASE(1); DI = 1
   CASE(2); DJ = 1
   CASE(3); DK = 1
END SELECT

RM1 = RHOP_A(FI-DI  ,FJ-DJ  ,FK-DK  )
R0  = RHOP_A(FI     ,FJ     ,FK     )
RP1 = RHOP_A(FI+DI  ,FJ+DJ  ,FK+DK  )
RP2 = RHOP_A(FI+2*DI,FJ+2*DJ,FK+2*DK)

Q0_M1 = 0._EB ; Q0_0 = 0._EB ; Q0_P1 = 0._EB ; Q0_P2 = 0._EB
DO N=1,N_TR
   ZM1 = ZZP_A(FI-DI  ,FJ-DJ  ,FK-DK  ,N)
   Z0  = ZZP_A(FI     ,FJ     ,FK     ,N)
   ZP1 = ZZP_A(FI+DI  ,FJ+DJ  ,FK+DK  ,N)
   ZP2 = ZZP_A(FI+2*DI,FJ+2*DJ,FK+2*DK,N)
   IF (DO_MW) THEN
      Q0_M1 = Q0_M1 + MWR_Z(N)*ZM1
      Q0_0  = Q0_0  + MWR_Z(N)*Z0
      Q0_P1 = Q0_P1 + MWR_Z(N)*ZP1
      Q0_P2 = Q0_P2 + MWR_Z(N)*ZP2
   ENDIF
   F_BULK(N) = DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,RM1*ZM1,R0*Z0,RP1*ZP1,RP2*ZP2)
   IF (CLAMP_DIR == 1) THEN
      F_CLAMP(N) = R0*Z0
   ELSE
      F_CLAMP(N) = RP1*ZP1
   ENDIF
ENDDO

IF (DO_MW) THEN
   F0_VAL = DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,RM1*Q0_M1,R0*Q0_0,RP1*Q0_P1,RP2*Q0_P2)
   RMAX_V = F_BULK(1) ; IDX_MAX = 1 ; RSUM_V = F_BULK(1)*MWR_Z(1)
   DO M=2,N_TR
      RSUM_V = RSUM_V + F_BULK(M)*MWR_Z(M)
      IF (F_BULK(M) > RMAX_V) THEN
         RMAX_V = F_BULK(M) ; IDX_MAX = M
      ENDIF
   ENDDO
   F_BULK(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM_V) + RMAX_V*MWR_Z(IDX_MAX))

   F0_VAL = MERGE(R0*Q0_0, RP1*Q0_P1, CLAMP_DIR == 1)
   RMAX_V = F_CLAMP(1) ; IDX_MAX = 1 ; RSUM_V = F_CLAMP(1)*MWR_Z(1)
   DO M=2,N_TR
      RSUM_V = RSUM_V + F_CLAMP(M)*MWR_Z(M)
      IF (F_CLAMP(M) > RMAX_V) THEN
         RMAX_V = F_CLAMP(M) ; IDX_MAX = M
      ENDIF
   ENDDO
   F_CLAMP(IDX_MAX) = MW_Z(IDX_MAX)*MAX(0._EB, (F0_VAL - RSUM_V) + RMAX_V*MWR_Z(IDX_MAX))
ELSEIF (CLAMP_S1) THEN
   F_BULK(1)  = MAX(0._EB, F_BULK(1))
   F_CLAMP(1) = MAX(0._EB, F_CLAMP(1))
ENDIF

END SUBROUTINE DIVG_EVAL_SPEC_FACE_PAIR


PURE SUBROUTINE DIVG_FLUX_LIMIT_SUPERBEE_1D(I1,I2,VEL,QM1,Q0,QP1,QP2,F_OUT)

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

END SUBROUTINE DIVG_FLUX_LIMIT_SUPERBEE_1D


PURE SUBROUTINE DIVG_FLUX_LIMIT_CHARM_1D(I1,I2,VEL,QM1,Q0,QP1,QP2,F_OUT)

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

END SUBROUTINE DIVG_FLUX_LIMIT_CHARM_1D


PURE SUBROUTINE DIVG_FLUX_LIMIT_ROW_1D(I1,I2,LIMITER,VEL,QM1,Q0,QP1,QP2,F_OUT)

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

END SUBROUTINE DIVG_FLUX_LIMIT_ROW_1D


PURE REAL(EB) FUNCTION DIVG_FLUX_LIMIT_SCALAR(LIMITER,VEL,QM1,Q0,QP1,QP2)

INTEGER, INTENT(IN) :: LIMITER
REAL(EB), INTENT(IN) :: VEL,QM1,Q0,QP1,QP2
LOGICAL :: POS
REAL(EB) :: DU_LOC,ADU_LOC,DU_UP,SDU_UP,S_SUM

SELECT CASE(LIMITER)
   CASE(CENTRAL_LIMITER)
      DIVG_FLUX_LIMIT_SCALAR = 0.5_EB*(Q0 + QP1)
   CASE(GODUNOV_LIMITER)
      DIVG_FLUX_LIMIT_SCALAR = MERGE(Q0, QP1, VEL > 0._EB)
   CASE(SUPERBEE_LIMITER)
      POS     = (VEL > 0._EB)
      DU_LOC  = QP1 - Q0
      ADU_LOC = ABS(DU_LOC)
      DU_UP   = MERGE(Q0 - QM1, QP2 - QP1, POS)
      SDU_UP  = SIGN(1._EB,DU_LOC)*DU_UP
      DIVG_FLUX_LIMIT_SCALAR = MERGE(Q0, QP1, POS) + MERGE(0.5_EB, -0.5_EB, POS) * &
                               SIGN(MAX(0._EB, MIN(2._EB*SDU_UP, ADU_LOC), MIN(SDU_UP, 2._EB*ADU_LOC)), DU_LOC)
   CASE(MINMOD_LIMITER)
      POS     = (VEL > 0._EB)
      DU_LOC  = QP1 - Q0
      ADU_LOC = ABS(DU_LOC)
      DU_UP   = MERGE(Q0 - QM1, QP2 - QP1, POS)
      SDU_UP  = SIGN(1._EB,DU_LOC)*DU_UP
      DIVG_FLUX_LIMIT_SCALAR = MERGE(Q0, QP1, POS) + MERGE(0.5_EB, -0.5_EB, POS) * &
                               SIGN(MAX(0._EB, MIN(SDU_UP, ADU_LOC)), DU_LOC)
   CASE(CHARM_LIMITER)
      DU_LOC = QP1 - Q0
      IF (VEL > 0._EB) THEN
         IF (DU_LOC == 0._EB) THEN
            DIVG_FLUX_LIMIT_SCALAR = Q0
         ELSE
            DU_UP = Q0 - QM1
            IF (ABS(DU_UP) > TWENTY_EPSILON_EB .AND. DU_LOC*DU_UP > 0._EB) THEN
               S_SUM = DU_LOC + DU_UP
               DIVG_FLUX_LIMIT_SCALAR = Q0 + 0.5_EB*(DU_LOC*DU_UP*(3._EB*DU_LOC + DU_UP))/(S_SUM*S_SUM)
            ELSE
               DIVG_FLUX_LIMIT_SCALAR = Q0
            ENDIF
         ENDIF
      ELSE
         IF (DU_LOC == 0._EB) THEN
            DIVG_FLUX_LIMIT_SCALAR = QP1
         ELSE
            DU_UP = QP2 - QP1
            IF (ABS(DU_UP) > TWENTY_EPSILON_EB .AND. DU_LOC*DU_UP > 0._EB) THEN
               S_SUM = DU_LOC + DU_UP
               DIVG_FLUX_LIMIT_SCALAR = QP1 - 0.5_EB*(DU_LOC*DU_UP*(3._EB*DU_LOC + DU_UP))/(S_SUM*S_SUM)
            ELSE
               DIVG_FLUX_LIMIT_SCALAR = QP1
            ENDIF
         ENDIF
      ENDIF
   CASE DEFAULT
      DIVG_FLUX_LIMIT_SCALAR = Q0
END SELECT

END FUNCTION DIVG_FLUX_LIMIT_SCALAR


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

END MODULE DIVG
