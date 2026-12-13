MODULE DIVG

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

PUBLIC DIVERGENCE_PART_1,DIVERGENCE_PART_2,CHECK_DIVERGENCE

REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW,RHOP
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: ZZP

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
REAL(EB), POINTER, DIMENSION(:,:,:) :: KDTDX,KDTDY,KDTDZ,DP,KP,CP, &
          RHO_D,H_RHO_D_DZDX,H_RHO_D_DZDY,H_RHO_D_DZDZ,RTRM, &
          U_DOT_DEL_RHO_Z,RHO_D_TURB,R_H_G
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: RHO_D_DZDX,RHO_D_DZDY,RHO_D_DZDZ
REAL(EB), POINTER, DIMENSION(:,:) :: PBAR_P
REAL(C_FLOAT), POINTER, DIMENSION(:,:,:) :: DP_HEAT_F32,DP_SPEC_F32,RHG_F32,KP_F32
REAL(C_FLOAT), POINTER, DIMENSION(:,:,:,:) :: DEL_RDZ_F32,RD_DX_F32,RD_DY_F32,RD_DZ_F32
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
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(CFACE_TYPE), POINTER :: CFA

IF (SOLID_PHASE_ONLY) RETURN

! Start the clock and set the pointers

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)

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

ENDIF GPU_THERM_IF

! Correct thermal gradient (k dT/dn) at boundaries

CORRECTION_LOOP: DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC => WALL(IW)
   IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE CORRECTION_LOOP
   BC => BOUNDARY_COORD(WC%BC_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   IF (WC%BOUNDARY_TYPE==OPEN_BOUNDARY) THEN
      B1%K_G = 0.5_EB*(KP(BC%IIG,BC%JJG,BC%KKG)+KP(BC%II,BC%JJ,BC%KK))
      CYCLE CORRECTION_LOOP
   ELSE
      B1%K_G = KP(BC%IIG,BC%JJG,BC%KKG)
   ENDIF
   ! Q_LEAK accounts for enthalpy moving through leakage paths
   DP(BC%IIG,BC%JJG,BC%KKG) = DP(BC%IIG,BC%JJG,BC%KKG) - ( B1%AREA_ADJUST*B1%Q_CON_F*B1%RDN - B1%Q_LEAK )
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
USE MATH_FUNCTIONS, ONLY: GET_SCALAR_FACE_VALUE
USE APPLE_GPU, ONLY: APPLE_DIVG_FETCH_ENTHALPY_DIV
INTEGER, INTENT(IN) :: NM
LOGICAL, INTENT(IN) :: GPU_DIVG_DONE
REAL(EB), POINTER, DIMENSION(:,:,:) :: DP,FX_H_S,FY_H_S,FZ_H_S,RHO_H_S_P,U_DOT_DEL_RHO_H_S
INTEGER, PARAMETER :: N_SPEC_STK = 64
REAL(EB) :: UN,UN_P,TMP_F_GAS,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M,DU,H_S,H_S_G,TMP_G,FRAC_W,FRAC_G,RHO_H_S_F,ZZ_STK(N_SPEC_STK)
REAL(EB), ALLOCATABLE, DIMENSION(:) :: ZZ_GET
LOGICAL :: USE_ZZ_HEAP
REAL(EB), TARGET, DIMENSION(0:3,0:3,0:3) :: F_WORK
REAL(EB), TARGET, DIMENSION(-1:3,-1:3,-1:3) :: U_WORK,Z_WORK
REAL(EB), POINTER, DIMENSION(:,:,:) :: F_TEMP,U_TEMP,Z_TEMP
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
      U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) - SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN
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
            IF ((UU(BC%II+1,BC%JJ,BC%KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II+1,BC%JJ,BC%KK))%WALL_INDEX(+1)>0)) THEN
               Z_TEMP(0:3,1,1) = (/RHO_H_S_P(BC%II+1,BC%JJ,BC%KK),RHO_H_S_P(BC%II+1:BC%II+3,BC%JJ,BC%KK)/)
               U_TEMP(1,1,1) = UU(BC%II+1,BC%JJ,BC%KK)
               CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
               FX_H_S(BC%II+1,BC%JJ,BC%KK) = F_TEMP(1,1,1)
            ENDIF
         CASE(-1) OFF_WALL_SELECT_1
            !            FX/UU(II-2)     ghost
            ! ... |  II-2  |  II-1  ///   II   ///
            !              ^ WALL_INDEX(II-1,-1)
            IF ((UU(BC%II-2,BC%JJ,BC%KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II-1,BC%JJ,BC%KK))%WALL_INDEX(-1)>0)) THEN
               Z_TEMP(0:3,1,1) = (/RHO_H_S_P(BC%II-3:BC%II-1,BC%JJ,BC%KK),RHO_H_S_P(BC%II-1,BC%JJ,BC%KK)/)
               U_TEMP(1,1,1) = UU(BC%II-2,BC%JJ,BC%KK)
               CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
               FX_H_S(BC%II-2,BC%JJ,BC%KK) = F_TEMP(1,1,1)
            ENDIF
         CASE( 2) OFF_WALL_SELECT_1
            IF ((VV(BC%II,BC%JJ+1,BC%KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ+1,BC%KK))%WALL_INDEX(+2)>0)) THEN
               Z_TEMP(1,0:3,1) = (/RHO_H_S_P(BC%II,BC%JJ+1,BC%KK),RHO_H_S_P(BC%II,BC%JJ+1:BC%JJ+3,BC%KK)/)
               U_TEMP(1,1,1) = VV(BC%II,BC%JJ+1,BC%KK)
               CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
               FY_H_S(BC%II,BC%JJ+1,BC%KK) = F_TEMP(1,1,1)
            ENDIF
         CASE(-2) OFF_WALL_SELECT_1
            IF ((VV(BC%II,BC%JJ-2,BC%KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ-1,BC%KK))%WALL_INDEX(-2)>0)) THEN
               Z_TEMP(1,0:3,1) = (/RHO_H_S_P(BC%II,BC%JJ-3:BC%JJ-1,BC%KK),RHO_H_S_P(BC%II,BC%JJ-1,BC%KK)/)
               U_TEMP(1,1,1) = VV(BC%II,BC%JJ-2,BC%KK)
               CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
               FY_H_S(BC%II,BC%JJ-2,BC%KK) = F_TEMP(1,1,1)
            ENDIF
         CASE( 3) OFF_WALL_SELECT_1
            IF ((WW(BC%II,BC%JJ,BC%KK+1)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK+1))%WALL_INDEX(+3)>0)) THEN
               Z_TEMP(1,1,0:3) = (/RHO_H_S_P(BC%II,BC%JJ,BC%KK+1),RHO_H_S_P(BC%II,BC%JJ,BC%KK+1:BC%KK+3)/)
               U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK+1)
               CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
               FZ_H_S(BC%II,BC%JJ,BC%KK+1) = F_TEMP(1,1,1)
            ENDIF
         CASE(-3) OFF_WALL_SELECT_1
            IF ((WW(BC%II,BC%JJ,BC%KK-2)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK-1))%WALL_INDEX(-3)>0)) THEN
               Z_TEMP(1,1,0:3) = (/RHO_H_S_P(BC%II,BC%JJ,BC%KK-3:BC%KK-1),RHO_H_S_P(BC%II,BC%JJ,BC%KK-1)/)
               U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK-2)
               CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
               FZ_H_S(BC%II,BC%JJ,BC%KK-2) = F_TEMP(1,1,1)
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
   U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_H_S(BC%IIG,BC%JJG,BC%KKG) - SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN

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
         IF (CELL(IC)%WALL_INDEX( 1)==0) DU_P = (FX_H_S(I,J,K)   - RHO_H_S_P(I,J,K))*UU(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-1)==0) DU_M = (FX_H_S(I-1,J,K) - RHO_H_S_P(I,J,K))*UU(I-1,J,K)
         IF (CELL(IC)%WALL_INDEX( 2)==0) DV_P = (FY_H_S(I,J,K)   - RHO_H_S_P(I,J,K))*VV(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-2)==0) DV_M = (FY_H_S(I,J-1,K) - RHO_H_S_P(I,J,K))*VV(I,J-1,K)
         IF (CELL(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_H_S(I,J,K)   - RHO_H_S_P(I,J,K))*WW(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_H_S(I,J,K-1) - RHO_H_S_P(I,J,K))*WW(I,J,K-1)
         DP(I,J,K) = DP(I,J,K) - (U_DOT_DEL_RHO_H_S(I,J,K) + (DU_P-DU_M)*RDX(I) + (DV_P-DV_M)*RDY(J) + (DW_P-DW_M)*RDZ(K))
      ENDDO
   ENDDO
ENDDO
!$OMP END PARALLEL DO

END SUBROUTINE ENTHALPY_ADVECTION_NEW


SUBROUTINE SPECIES_ADVECTION_PART_1_NEW

USE MATH_FUNCTIONS, ONLY: GET_SCALAR_FACE_VALUE
! INTEGER, INTENT(IN) :: N
INTEGER, PARAMETER :: N_STK = 512
REAL(EB), POINTER, DIMENSION(:,:,:) :: RHO_Z_P,RHO_RMW,FX_P,FY_P,FZ_P
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: FX_ZZ,FY_ZZ,FZ_ZZ
REAL(EB) :: VAL,MWR_M,ROW_SUM_STK(0:N_STK),ROW_MAX_STK(0:N_STK)
INTEGER :: IDX_MAX_STK(0:N_STK)
REAL(EB), ALLOCATABLE :: ROW_SUM_HEAP(:),ROW_MAX_HEAP(:)
INTEGER, ALLOCATABLE :: IDX_MAX_HEAP(:)
LOGICAL :: USE_HEAP
REAL(EB), TARGET, DIMENSION(0:3,0:3,0:3) :: F_WORK
REAL(EB), TARGET, DIMENSION(-1:3,-1:3,-1:3) :: U_WORK,Z_WORK
REAL(EB), POINTER, DIMENSION(:,:,:) :: F_TEMP,U_TEMP,Z_TEMP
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

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK)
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
               IF ((UU(BC%II+1,BC%JJ,BC%KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II+1,BC%JJ,BC%KK))%WALL_INDEX(+1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_Z_P(BC%II+1,BC%JJ,BC%KK),RHO_Z_P(BC%II+1:BC%II+3,BC%JJ,BC%KK)/)
                  U_TEMP(1,1,1) = UU(BC%II+1,BC%JJ,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX_ZZ(BC%II+1,BC%JJ,BC%KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE(-1) OFF_WALL_SELECT_2
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF ((UU(BC%II-2,BC%JJ,BC%KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II-1,BC%JJ,BC%KK))%WALL_INDEX(-1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_Z_P(BC%II-3:BC%II-1,BC%JJ,BC%KK),RHO_Z_P(BC%II-1,BC%JJ,BC%KK)/)
                  U_TEMP(1,1,1) = UU(BC%II-2,BC%JJ,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX_ZZ(BC%II-2,BC%JJ,BC%KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE( 2) OFF_WALL_SELECT_2
               IF ((VV(BC%II,BC%JJ+1,BC%KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ+1,BC%KK))%WALL_INDEX(+2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_Z_P(BC%II,BC%JJ+1,BC%KK),RHO_Z_P(BC%II,BC%JJ+1:BC%JJ+3,BC%KK)/)
                  U_TEMP(1,1,1) = VV(BC%II,BC%JJ+1,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY_ZZ(BC%II,BC%JJ+1,BC%KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE(-2) OFF_WALL_SELECT_2
               IF ((VV(BC%II,BC%JJ-2,BC%KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ-1,BC%KK))%WALL_INDEX(-2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_Z_P(BC%II,BC%JJ-3:BC%JJ-1,BC%KK),RHO_Z_P(BC%II,BC%JJ-1,BC%KK)/)
                  U_TEMP(1,1,1) = VV(BC%II,BC%JJ-2,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY_ZZ(BC%II,BC%JJ-2,BC%KK,N) = F_TEMP(1,1,1)
               ENDIF
            CASE( 3) OFF_WALL_SELECT_2
               IF ((WW(BC%II,BC%JJ,BC%KK+1)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK+1))%WALL_INDEX(+3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_Z_P(BC%II,BC%JJ,BC%KK+1),RHO_Z_P(BC%II,BC%JJ,BC%KK+1:BC%KK+3)/)
                  U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK+1)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ_ZZ(BC%II,BC%JJ,BC%KK+1,N) = F_TEMP(1,1,1)
               ENDIF
            CASE(-3) OFF_WALL_SELECT_2
               IF ((WW(BC%II,BC%JJ,BC%KK-2)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK-1))%WALL_INDEX(-3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_Z_P(BC%II,BC%JJ,BC%KK-3:BC%KK-1),RHO_Z_P(BC%II,BC%JJ,BC%KK-1)/)
                  U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK-2)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ_ZZ(BC%II,BC%JJ,BC%KK-2,N) = F_TEMP(1,1,1)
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

   !$OMP PARALLEL PRIVATE(IW,WC,BC,B1,U_TEMP,Z_TEMP,F_TEMP,U_WORK,Z_WORK,F_WORK)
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
               IF ((UU(BC%II+1,BC%JJ,BC%KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II+1,BC%JJ,BC%KK))%WALL_INDEX(+1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_RMW(BC%II+1,BC%JJ,BC%KK),RHO_RMW(BC%II+1:BC%II+3,BC%JJ,BC%KK)/)
                  U_TEMP(1,1,1) = UU(BC%II+1,BC%JJ,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX_ZZ(BC%II+1,BC%JJ,BC%KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE(-1) OFF_WALL_SELECT_3
               !            FX/UU(II-2)     ghost
               ! ... |  II-2  |  II-1  ///   II   ///
               !              ^ WALL_INDEX(II-1,-1)
               IF ((UU(BC%II-2,BC%JJ,BC%KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II-1,BC%JJ,BC%KK))%WALL_INDEX(-1)>0)) THEN
                  Z_TEMP(0:3,1,1) = (/RHO_RMW(BC%II-3:BC%II-1,BC%JJ,BC%KK),RHO_RMW(BC%II-1,BC%JJ,BC%KK)/)
                  U_TEMP(1,1,1) = UU(BC%II-2,BC%JJ,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,1,I_FLUX_LIMITER)
                  FX_ZZ(BC%II-2,BC%JJ,BC%KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE( 2) OFF_WALL_SELECT_3
               IF ((VV(BC%II,BC%JJ+1,BC%KK)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ+1,BC%KK))%WALL_INDEX(+2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_RMW(BC%II,BC%JJ+1,BC%KK),RHO_RMW(BC%II,BC%JJ+1:BC%JJ+3,BC%KK)/)
                  U_TEMP(1,1,1) = VV(BC%II,BC%JJ+1,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY_ZZ(BC%II,BC%JJ+1,BC%KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE(-2) OFF_WALL_SELECT_3
               IF ((VV(BC%II,BC%JJ-2,BC%KK)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ-1,BC%KK))%WALL_INDEX(-2)>0)) THEN
                  Z_TEMP(1,0:3,1) = (/RHO_RMW(BC%II,BC%JJ-3:BC%JJ-1,BC%KK),RHO_RMW(BC%II,BC%JJ-1,BC%KK)/)
                  U_TEMP(1,1,1) = VV(BC%II,BC%JJ-2,BC%KK)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,2,I_FLUX_LIMITER)
                  FY_ZZ(BC%II,BC%JJ-2,BC%KK,0) = F_TEMP(1,1,1)
               ENDIF
            CASE( 3) OFF_WALL_SELECT_3
               IF ((WW(BC%II,BC%JJ,BC%KK+1)>0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK+1))%WALL_INDEX(+3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_RMW(BC%II,BC%JJ,BC%KK+1),RHO_RMW(BC%II,BC%JJ,BC%KK+1:BC%KK+3)/)
                  U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK+1)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ_ZZ(BC%II,BC%JJ,BC%KK+1,0) = F_TEMP(1,1,1)
               ENDIF
            CASE(-3) OFF_WALL_SELECT_3
               IF ((WW(BC%II,BC%JJ,BC%KK-2)<0._EB) .AND. .NOT.(CELL(CELL_INDEX(BC%II,BC%JJ,BC%KK-1))%WALL_INDEX(-3)>0)) THEN
                  Z_TEMP(1,1,0:3) = (/RHO_RMW(BC%II,BC%JJ,BC%KK-3:BC%KK-1),RHO_RMW(BC%II,BC%JJ,BC%KK-1)/)
                  U_TEMP(1,1,1) = WW(BC%II,BC%JJ,BC%KK-2)
                  CALL GET_SCALAR_FACE_VALUE(U_TEMP,Z_TEMP,F_TEMP,1,1,1,1,1,1,3,I_FLUX_LIMITER)
                  FZ_ZZ(BC%II,BC%JJ,BC%KK-2,0) = F_TEMP(1,1,1)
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

USE PHYSICAL_FUNCTIONS, ONLY: GET_SENSIBLE_ENTHALPY_Z
INTEGER, INTENT(IN) :: N
REAL(EB), POINTER, DIMENSION(:,:,:) :: DP,R_H_G,U_DOT_DEL_RHO_Z
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: FX_ZZ,FY_ZZ,FZ_ZZ
REAL(EB) :: UN,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M,DU,RHO_Z_F,U_DEL_Z,H_S,RHO_Z_C
INTEGER :: IC,I,J,K,IW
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
   U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) = U_DOT_DEL_RHO_Z(BC%IIG,BC%JJG,BC%KKG) - SIGN(1._EB,REAL(BC%IOR,EB))*DU*B1%RDN

ENDDO WALL_LOOP

!$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,IC,DU_P,DU_M,DV_P,DV_M,DW_P,DW_M,RHO_Z_C,U_DEL_Z,H_S) IF(IBAR*JBAR*KBAR>=16384)
DO K=1,KBAR
   DO J=1,JBAR
      DO I=1,IBAR
         IC = CELL_INDEX(I,J,K)
         IF (CELL(IC)%SOLID) THEN
            IF (U_DOT_DEL_RHO_Z(I,J,K)/=0._EB) U_DOT_DEL_RHO_Z(I,J,K) = 0._EB
            CYCLE
         ENDIF
         RHO_Z_C = RHOP(I,J,K)*ZZP(I,J,K,N)
         DU_P = 0._EB
         DU_M = 0._EB
         DV_P = 0._EB
         DV_M = 0._EB
         DW_P = 0._EB
         DW_M = 0._EB
         IF (CELL(IC)%WALL_INDEX( 1)==0) DU_P = (FX_ZZ(I,J,K,N)   - RHO_Z_C)*UU(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-1)==0) DU_M = (FX_ZZ(I-1,J,K,N) - RHO_Z_C)*UU(I-1,J,K)
         IF (CELL(IC)%WALL_INDEX( 2)==0) DV_P = (FY_ZZ(I,J,K,N)   - RHO_Z_C)*VV(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-2)==0) DV_M = (FY_ZZ(I,J-1,K,N) - RHO_Z_C)*VV(I,J-1,K)
         IF (CELL(IC)%WALL_INDEX( 3)==0) DW_P = (FZ_ZZ(I,J,K,N)   - RHO_Z_C)*WW(I,J,K)
         IF (CELL(IC)%WALL_INDEX(-3)==0) DW_M = (FZ_ZZ(I,J,K-1,N) - RHO_Z_C)*WW(I,J,K-1)
         U_DEL_Z = U_DOT_DEL_RHO_Z(I,J,K) + (DU_P-DU_M)*RDX(I) + (DV_P-DV_M)*RDY(J) + (DW_P-DW_M)*RDZ(K)
         IF (U_DOT_DEL_RHO_Z(I,J,K)/=0._EB) U_DOT_DEL_RHO_Z(I,J,K) = 0._EB
         CALL GET_SENSIBLE_ENTHALPY_Z(N,TMP(I,J,K),H_S)
         DP(I,J,K) = DP(I,J,K) + (SM%RCON/RSUM(I,J,K) - H_S*R_H_G(I,J,K))* &
                     ( DEL_RHO_D_DEL_Z(I,J,K,N) - U_DEL_Z )/RHOP(I,J,K)
      ENDDO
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
      CONNECTED_ZONES(IOPZ,IPZ) = 1
      CONNECTED_ZONES(IPZ,IOPZ) = 1
   ENDIF
   IF (WC%BOUNDARY_TYPE==OPEN_BOUNDARY) THEN
      CONNECTED_ZONES(0,IPZ) = 1
      CONNECTED_ZONES(IPZ,0) = 1
   ELSEIF (WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) THEN
      CONNECTED_ZONES(IOPZ,IPZ) = 1
      CONNECTED_ZONES(IPZ,IOPZ) = 1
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
REAL(EB), POINTER, DIMENSION(:,:,:) :: DP,RTRM
REAL(EB) :: USUM_ADD(N_ZONE),UN_P,DIV_LOC
REAL(EB) :: RDT,TNOW,P_EQ,SUM_P_PSUM,SUM_USUM,SUM_DSUM,SUM_PSUM
LOGICAL :: OPEN_ZONE
REAL(EB), POINTER, DIMENSION(:) :: D_PBAR_DT_P
REAL(EB), POINTER, DIMENSION(:,:) :: PBAR_P
INTEGER :: IW,IC,I,J,K,IPZ,IOPZ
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

USUM_ADD = 0._EB

DO IPZ=1,N_ZONE
   SUM_P_PSUM = PBAR_P(1,IPZ)*PSUM(IPZ)
   OPEN_ZONE  = .FALSE.
   SUM_USUM = USUM(IPZ)
   SUM_DSUM = DSUM(IPZ)
   SUM_PSUM = PSUM(IPZ)
   DO IOPZ=N_ZONE,0,-1
      IF (IOPZ==IPZ) CYCLE
      IF (CONNECTED_ZONES(IPZ,IOPZ)>0) THEN
         IF (IOPZ==0) THEN
            OPEN_ZONE = .TRUE.
         ELSE
            SUM_P_PSUM = SUM_P_PSUM + PBAR_P(1,IOPZ)*PSUM(IOPZ)
            SUM_USUM = SUM_USUM + USUM(IOPZ)
            SUM_DSUM = SUM_DSUM + DSUM(IOPZ)
            SUM_PSUM = SUM_PSUM + PSUM(IOPZ)
         ENDIF
      ENDIF
   ENDDO
   IF (OPEN_ZONE) THEN
      P_EQ          = P_0(1)
      USUM_ADD(IPZ) = PSUM(IPZ)*(PBAR_P(1,IPZ)-P_EQ)/PRESSURE_RELAX_TIME + DSUM(IPZ) - USUM(IPZ)
   ELSEIF (ABS(SUM_PSUM)>TWENTY_EPSILON_EB) THEN
      P_EQ          = SUM_P_PSUM/SUM_PSUM
      USUM_ADD(IPZ) = PSUM(IPZ)*(PBAR_P(1,IPZ)-P_EQ)/PRESSURE_RELAX_TIME + DSUM(IPZ) - USUM(IPZ) - &
                      PSUM(IPZ)*(SUM_DSUM-SUM_USUM)/SUM_PSUM
   ENDIF
ENDDO

DO IPZ=1,N_ZONE
   USUM(IPZ) = USUM(IPZ) + USUM_ADD(IPZ)
ENDDO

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
REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW,DP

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


END MODULE DIVG
