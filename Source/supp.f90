!> \brief Physics-based water suppression routines: thermal element activation,
!> conservative 2-D Eulerian wall-film transport with cross-rank MPI seam exchange,
!> pore sorption, sub-grid quench fronts, carton delamination, and char oxidation.

MODULE SUPPRESSION_ROUTINES

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
USE DEVICE_VARIABLES, ONLY: PROPERTY_TYPE

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

TYPE UWW_MESH_SCRATCH_TYPE
   REAL(EB), ALLOCATABLE, DIMENSION(:) :: DM_FILM_BUF,DH_FILM_BUF,DM_IN_TOT,&
                                          DM_NET_TOT,M_ADD_SAVE,DM_PORE_BUF
END TYPE UWW_MESH_SCRATCH_TYPE

TYPE UWW_SEAM_TYPE
   INTEGER :: NM,NOM,IOR_SEAM,NT_B,NK_B
END TYPE UWW_SEAM_TYPE

TYPE UWW_SEAM_BUF_TYPE
   REAL(EB), ALLOCATABLE, DIMENSION(:,:,:) :: BUF
END TYPE UWW_SEAM_BUF_TYPE

TYPE(UWW_MESH_SCRATCH_TYPE), ALLOCATABLE, TARGET, SAVE :: UWW_SCRATCH(:)

PUBLIC :: UPDATE_ALL_MESHES_WALL_WATER,UPDATE_UNIFIED_WALL_WATER,UPDATE_RADIATIVE_LINK

CONTAINS


!> \brief Ensure persistent per-mesh Eulerian wall-water scratch arrays are allocated for NM.

SUBROUTINE UWW_ENSURE_SCRATCH(NM,NW_TOT)

INTEGER, INTENT(IN) :: NM,NW_TOT
TYPE(UWW_MESH_SCRATCH_TYPE), POINTER :: US

IF (.NOT.ALLOCATED(UWW_SCRATCH)) THEN
   ALLOCATE(UWW_SCRATCH(1:NMESHES))
ELSEIF (SIZE(UWW_SCRATCH) < NMESHES) THEN
   DEALLOCATE(UWW_SCRATCH)
   ALLOCATE(UWW_SCRATCH(1:NMESHES))
ENDIF
IF (NW_TOT <= 0) RETURN
US => UWW_SCRATCH(NM)
IF (.NOT.ALLOCATED(US%DM_FILM_BUF)) THEN
   ALLOCATE(US%DM_FILM_BUF(1:NW_TOT), US%DH_FILM_BUF(1:NW_TOT), US%DM_IN_TOT(1:NW_TOT), &
            US%DM_NET_TOT(1:NW_TOT),  US%M_ADD_SAVE(1:NW_TOT),  US%DM_PORE_BUF(1:NW_TOT))
ELSEIF (SIZE(US%DM_FILM_BUF) < NW_TOT) THEN
   DEALLOCATE(US%DM_FILM_BUF, US%DH_FILM_BUF, US%DM_IN_TOT, US%DM_NET_TOT, US%M_ADD_SAVE, US%DM_PORE_BUF)
   ALLOCATE(US%DM_FILM_BUF(1:NW_TOT), US%DH_FILM_BUF(1:NW_TOT), US%DM_IN_TOT(1:NW_TOT), &
            US%DM_NET_TOT(1:NW_TOT),  US%M_ADD_SAVE(1:NW_TOT),  US%DM_PORE_BUF(1:NW_TOT))
ENDIF
US%DM_IN_TOT(1:NW_TOT)  = 0._EB
US%DM_NET_TOT(1:NW_TOT) = 0._EB
US%M_ADD_SAVE(1:NW_TOT) = 0._EB

END SUBROUTINE UWW_ENSURE_SCRATCH


!> \brief Initialize shared liquid-water properties and char-oxidation species indices.

SUBROUTINE UWW_INIT_CONSTANTS(DT_STEP,RHO_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,SIGMA_W,EPS_W, &
                              ALPHA_IMP,ALPHA_IMP_H,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH, &
                              I_SMIX_PROD_CH,Y_O2_AIR_CH,NU_O2_C_CH)

REAL(EB), INTENT(IN)  :: DT_STEP
REAL(EB), INTENT(OUT) :: RHO_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,SIGMA_W,EPS_W,ALPHA_IMP,ALPHA_IMP_H,&
                         Y_O2_AIR_CH,NU_O2_C_CH
INTEGER,  INTENT(OUT) :: I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH,I_SMIX_PROD_CH
INTEGER :: NS_F

RHO_W     = 1000._EB
H_V_W     = 2.257E6_EB
T_BOIL_W  = 373.15_EB
IF (H2O_INDEX > 0) THEN
   IF (SPECIES(H2O_INDEX)%DENSITY_LIQUID > 100._EB) RHO_W = SPECIES(H2O_INDEX)%DENSITY_LIQUID
   IF (SPECIES(H2O_INDEX)%HEAT_OF_VAPORIZATION > 1.E5_EB) H_V_W = SPECIES(H2O_INDEX)%HEAT_OF_VAPORIZATION
   IF (SPECIES(H2O_INDEX)%TMP_V > 273.15_EB) T_BOIL_W = SPECIES(H2O_INDEX)%TMP_V
ENDIF
IF (P_INF > 1000._EB .AND. ABS(P_INF - 101325._EB) > 10._EB) THEN
   T_BOIL_W = 1._EB / MAX(1.E-4_EB, 1._EB/T_BOIL_W - (461.52_EB/H_V_W)*LOG(P_INF/101325._EB))
ENDIF
GRAV_MAG    = MAX(1.E-3_EB, GRAV)
G_DOWN_Z    = MAX(0._EB, -GVEC(3))
SIGMA_W     = 0.0728_EB
EPS_W       = 0.96_EB
ALPHA_IMP   = MIN(1._EB, DT_STEP / 0.5_EB)
ALPHA_IMP_H = MIN(1._EB, DT_STEP / 1.5_EB)

I_SMIX_O2_CH   = 0
I_SMIX_CO2_CH  = 0
I_SMIX_AIR_CH  = 0
I_SMIX_PROD_CH = 0
Y_O2_AIR_CH    = 0._EB
NU_O2_C_CH     = 2.664_EB
IF (O2_INDEX > 0 .AND. CO2_INDEX > 0) THEN
   IF (SPECIES(CO2_INDEX)%MW > SPECIES(O2_INDEX)%MW + 1._EB) THEN
      NU_O2_C_CH = SPECIES(O2_INDEX)%MW / (SPECIES(CO2_INDEX)%MW - SPECIES(O2_INDEX)%MW)
   ENDIF
ENDIF
DO NS_F=1,N_TRACKED_SPECIES
   IF (O2_INDEX > 0 .AND. SPECIES_MIXTURE(NS_F)%SINGLE_SPEC_INDEX == O2_INDEX) I_SMIX_O2_CH = NS_F
   IF (CO2_INDEX > 0 .AND. SPECIES_MIXTURE(NS_F)%SINGLE_SPEC_INDEX == CO2_INDEX) I_SMIX_CO2_CH = NS_F
   IF (O2_INDEX > 0 .AND. I_SMIX_AIR_CH == 0) THEN
      IF (SPECIES_MIXTURE(NS_F)%ID == 'AIR' .AND. Z2Y(O2_INDEX,NS_F) > 0.05_EB) THEN
         I_SMIX_AIR_CH = NS_F
         Y_O2_AIR_CH   = Z2Y(O2_INDEX,NS_F)
      ENDIF
   ENDIF
   IF (I_SMIX_PROD_CH == 0) THEN
      IF (SPECIES_MIXTURE(NS_F)%ID == 'PRODUCTS') I_SMIX_PROD_CH = NS_F
   ENDIF
ENDDO
IF (I_SMIX_AIR_CH == 0 .AND. O2_INDEX > 0) THEN
   DO NS_F=1,N_TRACKED_SPECIES
      IF (SPECIES_MIXTURE(NS_F)%SINGLE_SPEC_INDEX <= 0 .AND. Z2Y(O2_INDEX,NS_F) > 0.05_EB) THEN
         I_SMIX_AIR_CH = NS_F
         Y_O2_AIR_CH   = Z2Y(O2_INDEX,NS_F)
         EXIT
      ENDIF
   ENDDO
ENDIF

END SUBROUTINE UWW_INIT_CONSTANTS


!> \brief Pass 1 & 1b: Ingest deposited droplets, evaluate CCFL slowdown, pore sorption, and carton flute wicking.

SUBROUTINE UWW_PASS1_INGEST_AND_WICK(DT_STEP,NM,RHO_W,T_BOIL_W,G_DOWN_Z)

USE GEOMETRY_FUNCTIONS, ONLY: CHECK_CROSS_MESH_FLUE_WALL
REAL(EB), INTENT(IN) :: DT_STEP,RHO_W,T_BOIL_W,G_DOWN_Z
INTEGER,  INTENT(IN) :: NM
INTEGER :: IW,NW_TOT,IDIR,DI_H(4),DJ_H(4),IOR_S(4),I_N,J_N,IC_S,IW_S,IC_DN,IW_DN
REAL(EB) :: M_OLD,T_OLD,M_ADD,H_ADD,PORE_SPACE,M_WICK,T_MFB_CELL,F_PORE_ACC
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:) :: M_ADD_SAVE,DM_PORE_BUF
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC,WC_N
TYPE(SURFACE_TYPE), POINTER :: SF,SF_N
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2,B2_N

M      => MESHES(NM)
NW_TOT = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
IF (NW_TOT <= 0) RETURN

DI_H  = (/ 1, -1,  0,  0 /)
DJ_H  = (/ 0,  0,  1, -1 /)
IOR_S = (/ 1, -1,  2, -2 /)

M_ADD_SAVE  => UWW_SCRATCH(NM)%M_ADD_SAVE(1:NW_TOT)
DM_PORE_BUF => UWW_SCRATCH(NM)%DM_PORE_BUF(1:NW_TOT)

! Pass 1: Ingest deposited droplets (M_DEP_STEP, H_DEP_STEP) and perform capillary pore wicking
DO IW=1,NW_TOT
   WC => M%WALL(IW)
   IF (WC%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. WC%B1_INDEX <= 0 .OR. WC%B2_INDEX <= 0 .OR. WC%BC_INDEX <= 0) CYCLE
   SF => SURFACE(WC%SURF_INDEX)
   IF (.NOT.SF%WATER_SUPPRESSION_ACTIVE) CYCLE
   BC => M%BOUNDARY_COORD(WC%BC_INDEX)
   B1 => M%BOUNDARY_PROP1(WC%B1_INDEX)
   B2 => M%BOUNDARY_PROP2(WC%B2_INDEX)

   ! A1: Nada (1996) / Wallis counter-current rising-plume flooding slowdown on vertical faces
   B2%PHI_CCFL = 1._EB
   IF ((WATER_SUPPRESSION .OR. ANY_WATER_SUPPRESSION_SURF) .AND. COUNTERCURRENT_QUENCH_SLOWDOWN .AND. &
       .NOT.SOLID_PHASE_ONLY .AND. (ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2)) THEN
      CCFL_PASS1_BLK: BLOCK
         REAL(EB) :: W_GAS_UP,W_CELL_UP,RHO_GAS_LOC,L_CCFL,W_FLUE_ACC,W_SCAN_ACC,JW_FLUE_ACC,DS_SCAN,J_STAR_G,&
                     X_SEAM_C,Y_SEAM_C,W_FLUE_EXT
         INTEGER  :: IDIR_CCFL,ISTEP_F,I_SCAN,J_SCAN,IC_SCAN,IW_OPP,I_NXT,J_NXT,AXIS_CCFL
         LOGICAL  :: FOUND_FLUE_W
         IF (BC%IIG >= 1 .AND. BC%IIG <= M%IBAR .AND. BC%JJG >= 1 .AND. BC%JJG <= M%JBAR .AND. &
             BC%KKG >= 1 .AND. BC%KKG <= M%KBAR) THEN
            IF (.NOT.M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%SOLID .AND. G_DOWN_Z > 1.E-4_EB) THEN
               W_GAS_UP     = MAX(0._EB, 0.5_EB*(M%W(BC%IIG,BC%JJG,BC%KKG) + M%W(BC%IIG,BC%JJG,MAX(0,BC%KKG-1))))
               RHO_GAS_LOC  = MAX(0.1_EB, M%RHO(BC%IIG,BC%JJG,BC%KKG))
               IDIR_CCFL    = SIGN(1, BC%IOR)
               W_FLUE_ACC   = 0._EB
               W_SCAN_ACC   = 0._EB
               JW_FLUE_ACC  = 0._EB
               FOUND_FLUE_W = .FALSE.
               FLUE_SCAN_LP: DO ISTEP_F=0,63
                  IF (ABS(BC%IOR) == 1) THEN
                     I_SCAN = BC%IIG + ISTEP_F*IDIR_CCFL
                     J_SCAN = BC%JJG
                     IF (I_SCAN < 1 .OR. I_SCAN > M%IBAR) EXIT FLUE_SCAN_LP
                     IC_SCAN = M%CELL_INDEX(I_SCAN,J_SCAN,BC%KKG)
                     IF (M%CELL(IC_SCAN)%SOLID) EXIT FLUE_SCAN_LP
                     DS_SCAN = M%DX(I_SCAN)
                  ELSE
                     I_SCAN = BC%IIG
                     J_SCAN = BC%JJG + ISTEP_F*IDIR_CCFL
                     IF (J_SCAN < 1 .OR. J_SCAN > M%JBAR) EXIT FLUE_SCAN_LP
                     IC_SCAN = M%CELL_INDEX(I_SCAN,J_SCAN,BC%KKG)
                     IF (M%CELL(IC_SCAN)%SOLID) EXIT FLUE_SCAN_LP
                     DS_SCAN = M%DY(J_SCAN)
                  ENDIF
                  W_CELL_UP   = MAX(0._EB, 0.5_EB*(M%W(I_SCAN,J_SCAN,BC%KKG) + M%W(I_SCAN,J_SCAN,MAX(0,BC%KKG-1))))
                  W_FLUE_ACC  = W_FLUE_ACC  + DS_SCAN
                  W_SCAN_ACC  = W_SCAN_ACC  + DS_SCAN
                  JW_FLUE_ACC = JW_FLUE_ACC + W_CELL_UP * DS_SCAN
                  IF (W_FLUE_ACC > 0.305_EB) EXIT FLUE_SCAN_LP
                  IW_OPP = M%CELL(IC_SCAN)%WALL_INDEX(BC%IOR)
                  IF (IW_OPP > 0) THEN
                     IF (M%WALL(IW_OPP)%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
                        FOUND_FLUE_W = .TRUE.
                        EXIT FLUE_SCAN_LP
                     ELSEIF (M%WALL(IW_OPP)%BOUNDARY_TYPE == MIRROR_BOUNDARY .AND. &
                             2._EB*W_FLUE_ACC <= 0.305_EB) THEN
                        W_FLUE_ACC   = 2._EB*W_FLUE_ACC
                        FOUND_FLUE_W = .TRUE.
                        EXIT FLUE_SCAN_LP
                     ELSEIF (M%WALL(IW_OPP)%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) THEN
                        AXIS_CCFL = ABS(BC%IOR)
                        X_SEAM_C  = MERGE(MERGE(M%X(I_SCAN), M%X(I_SCAN-1), IDIR_CCFL > 0), M%XC(I_SCAN), AXIS_CCFL == 1)
                        Y_SEAM_C  = MERGE(MERGE(M%Y(J_SCAN), M%Y(J_SCAN-1), IDIR_CCFL > 0), M%YC(J_SCAN), AXIS_CCFL == 2)
                        CALL CHECK_CROSS_MESH_FLUE_WALL(NM, X_SEAM_C, Y_SEAM_C, M%ZC(BC%KKG), AXIS_CCFL, IDIR_CCFL, &
                                                        W_FLUE_ACC, 0.305_EB, FOUND_FLUE_W, W_FLUE_EXT)
                        IF (FOUND_FLUE_W) W_FLUE_ACC = W_FLUE_EXT
                        EXIT FLUE_SCAN_LP
                     ENDIF
                  ENDIF
                  I_NXT = I_SCAN + MERGE(IDIR_CCFL, 0, ABS(BC%IOR) == 1)
                  J_NXT = J_SCAN + MERGE(IDIR_CCFL, 0, ABS(BC%IOR) == 2)
                  IF (I_NXT >= 1 .AND. I_NXT <= M%IBAR .AND. J_NXT >= 1 .AND. J_NXT <= M%JBAR) THEN
                     IF (M%CELL(M%CELL_INDEX(I_NXT,J_NXT,BC%KKG))%SOLID) THEN
                        FOUND_FLUE_W = .TRUE.
                        EXIT FLUE_SCAN_LP
                     ENDIF
                  ENDIF
               ENDDO FLUE_SCAN_LP
               IF (FOUND_FLUE_W) THEN
                  W_GAS_UP = MAX(W_GAS_UP, JW_FLUE_ACC / MAX(TWENTY_EPSILON_EB, W_SCAN_ACC))
                  IF (W_GAS_UP > TWENTY_EPSILON_EB) THEN
                     L_CCFL      = MAX(0.025_EB, W_FLUE_ACC)
                     J_STAR_G    = W_GAS_UP * SQRT(RHO_GAS_LOC / &
                                   MAX(1.E-4_EB, G_DOWN_Z * L_CCFL * MAX(100._EB, RHO_W - RHO_GAS_LOC)))
                     B2%PHI_CCFL = MAX(0.05_EB, MIN(1._EB, (MAX(0._EB, 1._EB - SQRT(J_STAR_G)/0.88_EB))**2))
                  ENDIF
               ENDIF
            ENDIF
         ENDIF
      END BLOCK CCFL_PASS1_BLK
   ENDIF

   IF (B2%TMP_WATER_FILM < 250._EB) B2%TMP_WATER_FILM = TMPA
   IF (B2%TMP_SUB_SUPP   < 200._EB) B2%TMP_SUB_SUPP   = B1%TMP_F
   IF (B2%TMP_DRY_SUPP   < 200._EB .OR. (B2%WET_FRACTION <= 1.E-4_EB .AND. B2%CHAR_MPUA_AVAIL <= 1.E-5_EB)) &
      B2%TMP_DRY_SUPP = B1%TMP_F

   M_ADD          = B2%M_DEP_STEP
   H_ADD          = B2%H_DEP_STEP
   M_ADD_SAVE(IW) = M_ADD
   B2%M_DEP_STEP  = 0._EB
   B2%H_DEP_STEP  = 0._EB

   IF (SF%MATERIAL_CLASS >= MATL_CLASS_LIQ_HYDROCARBON) THEN
      ! Liquid pool: route impinging water to M_POOL_WATER (polar mixing / sinking oil boiling) or floating M_WATER_FILM
      IF (M_ADD > TWENTY_EPSILON_EB) THEN
         IF (SF%MATERIAL_CLASS == MATL_CLASS_LIQ_HEAVY) THEN
            M_OLD = B2%M_WATER_FILM
            T_OLD = B2%TMP_WATER_FILM
            B2%M_WATER_FILM   = M_OLD + M_ADD
            B2%TMP_WATER_FILM = MIN(T_BOIL_W, MAX(273.15_EB, (M_OLD*T_OLD + H_ADD)/B2%M_WATER_FILM))
         ELSE
            M_OLD = B2%M_POOL_WATER
            T_OLD = B2%TMP_WATER_FILM
            B2%M_POOL_WATER   = M_OLD + M_ADD
            B2%TMP_WATER_FILM = MIN(T_BOIL_W, MAX(273.15_EB, (M_OLD*T_OLD + H_ADD)/MAX(TWENTY_EPSILON_EB,B2%M_POOL_WATER)))
         ENDIF
      ENDIF
      ! Slow gravitational settling loss of unboiled sunken water from upper thermal zone in immiscible light hydrocarbons
      IF (SF%MATERIAL_CLASS == MATL_CLASS_LIQ_HYDROCARBON .AND. .NOT.SF%SPILL_SPREADING .AND. &
          B2%M_POOL_WATER > TWENTY_EPSILON_EB .AND. G_DOWN_Z > 1.E-4_EB) THEN
         B2%M_POOL_WATER = B2%M_POOL_WATER * EXP(-MIN(20._EB, DT_STEP / 4.0_EB))
      ENDIF
      CYCLE
   ENDIF

   IF (M_ADD > TWENTY_EPSILON_EB) THEN
      ! Homogenized open-crib / rack vertical shaft throughfall (Noaki, Delichatsios et al. FSJ 2018):
      ! route un-intercepted shaft fraction eps_v^1.6 conservatively into falling drip accumulator M_DRIP_ACCUM
      IF (M%BOUNDARY_COORD(WC%BC_INDEX)%IOR == 3 .AND. SF%ASSEMBLY_VOID_FRACTION > 0.05_EB .AND. &
          B1%AREA > TWENTY_EPSILON_EB) THEN
         CRIB_THRU_BLK: BLOCK
            REAL(EB) :: F_THRU_CRIB,M_THRU_MPUA
            F_THRU_CRIB     = MIN(0.75_EB, SF%ASSEMBLY_VOID_FRACTION**1.6_EB)
            M_THRU_MPUA     = F_THRU_CRIB * M_ADD
            B2%M_DRIP_ACCUM = B2%M_DRIP_ACCUM + M_THRU_MPUA * B1%AREA
            M_ADD           = M_ADD - M_THRU_MPUA
            H_ADD           = H_ADD * (1._EB - F_THRU_CRIB)
            M_ADD_SAVE(IW)  = M_ADD
         END BLOCK CRIB_THRU_BLK
      ENDIF
      M_OLD = B2%M_WATER_FILM
      T_OLD = B2%TMP_WATER_FILM
      B2%M_WATER_FILM   = M_OLD + M_ADD
      B2%TMP_WATER_FILM = MIN(T_BOIL_W, MAX(273.15_EB, (M_OLD*T_OLD + H_ADD)/MAX(TWENTY_EPSILON_EB, B2%M_WATER_FILM)))
   ENDIF

   ! Washburn-type capillary pore sorption into immobilized M_PORE_WATER (gated to rewetted pores & CUP outer carton integrity)
   PORE_WICK_BLK: BLOCK
      REAL(EB) :: PORE_CAP_CELL,M_SHED
      PORE_CAP_CELL = (1._EB - B2%CARTON_BREACH) * SF%PORE_CAPACITY_MPUA
      IF (B2%M_PORE_WATER > PORE_CAP_CELL + TWENTY_EPSILON_EB) THEN
         M_SHED          = B2%M_PORE_WATER - PORE_CAP_CELL
         B2%M_PORE_WATER = PORE_CAP_CELL
         B2%M_WATER_FILM = B2%M_WATER_FILM + M_SHED
      ELSEIF (PORE_CAP_CELL > TWENTY_EPSILON_EB .AND. B2%M_WATER_FILM > TWENTY_EPSILON_EB) THEN
         T_MFB_CELL = MAX(488.15_EB, MIN(558.15_EB, &
                      503.15_EB + 0.16_EB*MAX(0._EB,503.15_EB-B2%TMP_WATER_FILM)* &
                      (1580._EB/MAX(100._EB,SF%EFFUSIVITY_SOLID))**0.35_EB))
         F_PORE_ACC = MERGE(MAX(0.05_EB, B2%QUENCH_FRACTION), 1._EB, B2%TMP_DRY_SUPP > T_MFB_CELL)
         PORE_SPACE = MAX(0._EB, F_PORE_ACC*PORE_CAP_CELL - B2%M_PORE_WATER)
         IF (PORE_SPACE > TWENTY_EPSILON_EB) THEN
            M_WICK          = MIN(B2%M_WATER_FILM, PORE_SPACE * MIN(1._EB, DT_STEP / 2.0_EB))
            B2%M_WATER_FILM = B2%M_WATER_FILM - M_WICK
            B2%M_PORE_WATER = B2%M_PORE_WATER + M_WICK
         ENDIF
      ENDIF
   END BLOCK PORE_WICK_BLK
ENDDO

! Pass 1b: Conservative capillary wicking along continuous corrugated Kraft carton liners (top corner -> vertical flutes)
CARTON_FLUTE_WICK: BLOCK
   REAL(EB) :: CAP_DON,CAP_RCV,S_DON,S_RCV,M_XFER_MAX,M_XFER
   DM_PORE_BUF(1:NW_TOT) = 0._EB
   DO IW=1,NW_TOT
      WC => M%WALL(IW)
      IF (WC%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. WC%B1_INDEX <= 0 .OR. WC%B2_INDEX <= 0) CYCLE
      SF => SURFACE(WC%SURF_INDEX)
      IF (.NOT.SF%WATER_SUPPRESSION_ACTIVE) CYCLE
      IF (SF%MATERIAL_CLASS /= MATL_CLASS_CARTONED_PLASTIC .AND. &
          SF%MATERIAL_CLASS /= MATL_CLASS_CARTONED_EXP_PLASTIC) CYCLE
      BC => M%BOUNDARY_COORD(WC%BC_INDEX)
      B1 => M%BOUNDARY_PROP1(WC%B1_INDEX)
      B2 => M%BOUNDARY_PROP2(WC%B2_INDEX)
      CAP_DON = (1._EB - B2%CARTON_BREACH) * SF%PORE_CAPACITY_MPUA
      IF (B1%AREA <= TWENTY_EPSILON_EB .OR. CAP_DON <= 1.E-4_EB .OR. B2%M_PORE_WATER <= 1.E-3_EB) CYCLE
      S_DON      = MIN(1._EB, B2%M_PORE_WATER / CAP_DON)
      M_XFER_MAX = 0.40_EB * B2%M_PORE_WATER * B1%AREA
      IF (BC%IOR == 3 .AND. BC%KKG > 1) THEN
         DO IDIR=1,4
            I_N = BC%IIG + DI_H(IDIR)
            J_N = BC%JJG + DJ_H(IDIR)
            IF (I_N < 1 .OR. I_N > M%IBAR .OR. J_N < 1 .OR. J_N > M%JBAR) CYCLE
            IF (M%CELL(M%CELL_INDEX(I_N, J_N, BC%KKG))%SOLID) CYCLE
            IC_S = M%CELL_INDEX(I_N, J_N, BC%KKG-1)
            IF (M%CELL(IC_S)%SOLID) CYCLE
            IW_S = M%CELL(IC_S)%WALL_INDEX(-IOR_S(IDIR))
            IF (IW_S <= 0) CYCLE
            WC_N => M%WALL(IW_S)
            IF (WC_N%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. WC_N%B1_INDEX <= 0 .OR. WC_N%B2_INDEX <= 0) CYCLE
            SF_N => SURFACE(WC_N%SURF_INDEX)
            IF (SF_N%MATERIAL_CLASS /= SF%MATERIAL_CLASS .OR. .NOT.SF_N%WATER_SUPPRESSION_ACTIVE) CYCLE
            B2_N    => M%BOUNDARY_PROP2(WC_N%B2_INDEX)
            CAP_RCV = (1._EB - B2_N%CARTON_BREACH) * SF_N%PORE_CAPACITY_MPUA
            IF (CAP_RCV <= 1.E-4_EB .OR. M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA <= TWENTY_EPSILON_EB) CYCLE
            S_RCV = MIN(1._EB, B2_N%M_PORE_WATER / CAP_RCV)
            IF (S_DON > S_RCV + 0.02_EB) THEN
               M_XFER = MIN(0.25_EB*M_XFER_MAX, &
                            (S_DON - S_RCV)*CAP_RCV*M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA*MIN(0.5_EB, DT_STEP/2.0_EB))
               DM_PORE_BUF(IW)   = DM_PORE_BUF(IW)   - M_XFER / B1%AREA
               DM_PORE_BUF(IW_S) = DM_PORE_BUF(IW_S) + M_XFER / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
            ENDIF
         ENDDO
      ELSEIF ((ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) .AND. BC%KKG > 1) THEN
         IC_DN = M%CELL_INDEX(BC%IIG, BC%JJG, BC%KKG-1)
         IF (.NOT.M%CELL(IC_DN)%SOLID) THEN
            IW_DN = M%CELL(IC_DN)%WALL_INDEX(-BC%IOR)
            IF (IW_DN > 0) THEN
               WC_N => M%WALL(IW_DN)
               IF (WC_N%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. WC_N%B1_INDEX > 0 .AND. WC_N%B2_INDEX > 0) THEN
                  SF_N => SURFACE(WC_N%SURF_INDEX)
                  IF (SF_N%MATERIAL_CLASS == SF%MATERIAL_CLASS .AND. SF_N%WATER_SUPPRESSION_ACTIVE) THEN
                     B2_N    => M%BOUNDARY_PROP2(WC_N%B2_INDEX)
                     CAP_RCV = (1._EB - B2_N%CARTON_BREACH) * SF_N%PORE_CAPACITY_MPUA
                     IF (CAP_RCV > 1.E-4_EB .AND. M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA > TWENTY_EPSILON_EB) THEN
                        S_RCV = MIN(1._EB, B2_N%M_PORE_WATER / CAP_RCV)
                        IF (S_DON > S_RCV + 0.01_EB) THEN
                           M_XFER = MIN(M_XFER_MAX, &
                                        (S_DON - S_RCV)*CAP_RCV*M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA* &
                                        MIN(0.6_EB, DT_STEP/1.5_EB))
                           DM_PORE_BUF(IW)    = DM_PORE_BUF(IW)    - M_XFER / B1%AREA
                           DM_PORE_BUF(IW_DN) = DM_PORE_BUF(IW_DN) + M_XFER / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
                        ENDIF
                     ENDIF
                  ENDIF
               ENDIF
            ENDIF
         ENDIF
      ENDIF
   ENDDO
   DO IW=1,NW_TOT
      IF (ABS(DM_PORE_BUF(IW)) <= TWENTY_EPSILON_EB) CYCLE
      WC => M%WALL(IW)
      B2 => M%BOUNDARY_PROP2(WC%B2_INDEX)
      B2%M_PORE_WATER = MAX(0._EB, B2%M_PORE_WATER + DM_PORE_BUF(IW))
   ENDDO
END BLOCK CARTON_FLUTE_WICK

END SUBROUTINE UWW_PASS1_INGEST_AND_WICK


!> \brief Pass 2 single substep flux evaluation on mesh NM, with optional cross-rank MPI vertical seam buffers.

SUBROUTINE UWW_PASS2_SUBSTEP_MESH(T_NOW,DT_FILM,ISUB_F,N_SUB_FILM,NM,RHO_W,SIGMA_W,GRAV_MAG,G_DOWN_Z, &
                                  HAS_SEAMS,N_SEAMS,SEAM_LIST,SEAM_STATE_RECV,SEAM_FLUX_SEND)

REAL(EB), INTENT(IN) :: T_NOW,DT_FILM,RHO_W,SIGMA_W,GRAV_MAG,G_DOWN_Z
INTEGER,  INTENT(IN) :: ISUB_F,N_SUB_FILM,NM,N_SEAMS
LOGICAL,  INTENT(IN) :: HAS_SEAMS
TYPE(UWW_SEAM_TYPE), INTENT(IN) :: SEAM_LIST(:)
TYPE(UWW_SEAM_BUF_TYPE), INTENT(IN) :: SEAM_STATE_RECV(:)
TYPE(UWW_SEAM_BUF_TYPE), INTENT(INOUT) :: SEAM_FLUX_SEND(:)

INTEGER :: IW,NW_TOT,IDIR,DI_H(4),DJ_H(4),IOR_S(4),I_N,J_N,IC_N,IW_N,IC_S,IW_S,IC_DN,IW_DN,IW_FL,IW_BLK,&
           NOM_BLK,IS,IS_MATCH,T_MIN,T_MAX,T_REM,K_REM,N_T_OVLP
REAL(EB) :: G_SLOPE,HEAD_EFF,DS_EFF,THETA_EFF,MU_W,H_RET,H_FILM,H_MOB,GAMMA_OUT,M_OUT_MAX,M_OUT_TOT,&
            M_EDGE,WIDTH_EDGE,WIDTH_SUB,DS_EDGE,H_N,GAMMA_DIR,WE_CORNER,T_MFB_CELL,T_DRY_ZONE,&
            STATE_REM,H_REM,Z_FL_A,Z_FL_REM
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:) :: DM_FILM_BUF,DH_FILM_BUF,DM_IN_TOT
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC,WC_N
TYPE(SURFACE_TYPE), POINTER :: SF,SF_N
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2,B2_N

M      => MESHES(NM)
NW_TOT = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
IF (NW_TOT <= 0) RETURN

DI_H  = (/ 1, -1,  0,  0 /)
DJ_H  = (/ 0,  0,  1, -1 /)
IOR_S = (/ 1, -1,  2, -2 /)

DM_FILM_BUF => UWW_SCRATCH(NM)%DM_FILM_BUF(1:NW_TOT)
DH_FILM_BUF => UWW_SCRATCH(NM)%DH_FILM_BUF(1:NW_TOT)
DM_IN_TOT   => UWW_SCRATCH(NM)%DM_IN_TOT(1:NW_TOT)
DM_FILM_BUF(1:NW_TOT) = 0._EB
DH_FILM_BUF(1:NW_TOT) = 0._EB

DO IW=1,NW_TOT
   WC => M%WALL(IW)
   IF (WC%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. WC%B1_INDEX <= 0 .OR. WC%B2_INDEX <= 0) CYCLE
   SF => SURFACE(WC%SURF_INDEX)
   IF (.NOT.SF%WATER_SUPPRESSION_ACTIVE .OR. SF%WALL_WATER_MODEL /= WALL_WATER_EULERIAN) CYCLE
   IF (SF%MATERIAL_CLASS >= MATL_CLASS_LIQ_HYDROCARBON) CYCLE

   BC => M%BOUNDARY_COORD(WC%BC_INDEX)
   B1 => M%BOUNDARY_PROP1(WC%B1_INDEX)
   B2 => M%BOUNDARY_PROP2(WC%B2_INDEX)
   IF (B1%AREA <= TWENTY_EPSILON_EB .OR. B2%M_WATER_FILM <= 1.E-6_EB) THEN
      IF (ISUB_F == N_SUB_FILM) B2%GAMMA_FILM = 0._EB
      CYCLE
   ENDIF

   THETA_EFF = MERGE(SF%CONTACT_ANGLE_CHAR_RAD, SF%CONTACT_ANGLE_RAD, T_NOW >= B1%T_IGN)
   IF (B2%CARTON_BREACH > 1.E-4_EB) THEN
      THETA_EFF = (1._EB - B2%CARTON_BREACH)*THETA_EFF + B2%CARTON_BREACH * &
                  MERGE(92._EB*DEG2RAD, 85._EB*DEG2RAD, SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC)
   ENDIF
   MU_W   = MAX(2.8E-4_EB, 2.414E-5_EB * 10._EB**(247.8_EB / MAX(40._EB, B2%TMP_WATER_FILM - 140._EB)))
   H_FILM = B2%M_WATER_FILM / RHO_W
   ! Wenzel surface roughness & Furmidge-Dussan contact-angle pinning hysteresis on film retention and drag
   ROUGH_PASS2: BLOCK
      REAL(EB) :: KS_LOC,HYST_LOC,LCAP_LOC,RW_LOC,TH_ADV,TH_REC,DPIN_LOC,FDRAG_R,KS_POST,HYST_POST
      KS_POST   = MERGE(3.5E-5_EB,      2.0E-6_EB,      SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC)
      HYST_POST = MERGE(16._EB*DEG2RAD, 12._EB*DEG2RAD, SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC)
      KS_LOC    = (1._EB - B2%CARTON_BREACH)*SF%SURFACE_ROUGHNESS_WET * &
                  MERGE(2.0_EB, 1.0_EB, T_NOW >= B1%T_IGN .AND. SF%OPEN_POROSITY > 0.05_EB) + &
                  B2%CARTON_BREACH*KS_POST
      HYST_LOC  = (1._EB - B2%CARTON_BREACH)*SF%CONTACT_ANGLE_HYST_RAD + B2%CARTON_BREACH*HYST_POST
      LCAP_LOC  = SQRT(SIGMA_W / (RHO_W * GRAV_MAG))
      RW_LOC    = MIN(2.5_EB, 1._EB + 1.8_EB*(MAX(0._EB, KS_LOC)/MAX(1.E-4_EB, LCAP_LOC))**0.65_EB)
      TH_ADV    = MIN(2.967_EB, THETA_EFF + 0.5_EB*RW_LOC*HYST_LOC)
      TH_REC    = MAX(0._EB,    THETA_EFF - 0.5_EB*RW_LOC*HYST_LOC)
      DPIN_LOC  = MAX(0._EB, COS(TH_REC) - COS(TH_ADV))
      IF (BC%IOR == 3) THEN
         H_RET = MIN(3.0E-3_EB, 0.25_EB * SQRT(2._EB*SIGMA_W* &
                 MAX(0._EB, (1._EB - COS(THETA_EFF)) + 0.40_EB*DPIN_LOC) / (RHO_W*GRAV_MAG)))
      ELSEIF (BC%IOR == -3) THEN
         H_RET = 1.5E-4_EB * MAX(0.25_EB, (1._EB - COS(THETA_EFF)) + 0.55_EB*DPIN_LOC) * SQRT(RW_LOC)
      ELSE
         H_RET = 1.0E-4_EB * MAX(0.15_EB, (1._EB - COS(THETA_EFF)) + 0.65_EB*DPIN_LOC) * SQRT(RW_LOC)
      ENDIF
      FDRAG_R = 1._EB + 0.45_EB*(MAX(0._EB, KS_LOC) / MAX(2.E-5_EB, H_FILM))**0.65_EB
      MU_W    = MU_W * FDRAG_R
   END BLOCK ROUGH_PASS2
   H_MOB = MAX(0._EB, H_FILM - H_RET)
   IF (H_MOB <= 1.E-7_EB) THEN
      IF (ISUB_F == N_SUB_FILM) B2%GAMMA_FILM = 0._EB
      CYCLE
   ENDIF

   T_MFB_CELL = MAX(488.15_EB, MIN(558.15_EB, &
                503.15_EB + 0.16_EB*MAX(0._EB,503.15_EB-B2%TMP_WATER_FILM)* &
                (1580._EB/MAX(100._EB,SF%EFFUSIVITY_SOLID))**0.35_EB))
   T_DRY_ZONE = MAX(B1%TMP_F, B2%TMP_DRY_SUPP)

   IF (BC%IOR == 3) THEN
      ! Horizontal upward-facing surface: hydrostatic spreading to coplanar neighbors + Coanda cascade over OBST edges
      M_OUT_MAX = 0.50_EB * RHO_W * H_MOB * B1%AREA
      M_OUT_TOT = 0._EB
      DO IDIR=1,4
         ! Check vertical boundary on edge IDIR of gas cell (IIG,JJG,KKG): blocks domain walls, thin baffles, mirror/periodic
         IW_BLK = M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%WALL_INDEX(IOR_S(IDIR))
         IF (IW_BLK > 0) THEN
            IF (M%WALL(IW_BLK)%BOUNDARY_TYPE == SOLID_BOUNDARY .OR. &
                M%WALL(IW_BLK)%BOUNDARY_TYPE == MIRROR_BOUNDARY .OR. &
                M%WALL(IW_BLK)%BOUNDARY_TYPE == PERIODIC_BOUNDARY) CYCLE
         ENDIF
         I_N = BC%IIG + DI_H(IDIR)
         J_N = BC%JJG + DJ_H(IDIR)
         IF (IDIR <= 2) THEN
            WIDTH_EDGE = M%DY(BC%JJG)
            DS_EDGE    = M%DX(BC%IIG)
         ELSE
            WIDTH_EDGE = M%DX(BC%IIG)
            DS_EDGE    = M%DY(BC%JJG)
         ENDIF
         G_SLOPE = REAL(DI_H(IDIR),EB)*GVEC(1) + REAL(DJ_H(IDIR),EB)*GVEC(2)
         DS_EFF  = MAX(8.E-3_EB, 0.15_EB*DS_EDGE)

         IF (I_N < 1 .OR. I_N > M%IBAR .OR. J_N < 1 .OR. J_N > M%JBAR) THEN
            ! Cross-mesh / cross-rank vertical seam transfer (coplanar Eulerian film OR verified open cliff drip)
            IF (.NOT.HAS_SEAMS .OR. IW_BLK <= 0 .OR. IW_BLK > M%N_EXTERNAL_WALL_CELLS) CYCLE
            IF (M%WALL(IW_BLK)%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY) CYCLE
            NOM_BLK = M%EXTERNAL_WALL(IW_BLK)%NOM
            IF (NOM_BLK <= 0) CYCLE
            IS_MATCH = 0
            DO IS=1,N_SEAMS
               IF (SEAM_LIST(IS)%NM == NM .AND. SEAM_LIST(IS)%NOM == NOM_BLK .AND. &
                   SEAM_LIST(IS)%IOR_SEAM == IOR_S(IDIR)) THEN
                  IS_MATCH = IS
                  EXIT
               ENDIF
            ENDDO
            IF (IS_MATCH <= 0) CYCLE
            IF (.NOT.ALLOCATED(SEAM_STATE_RECV(IS_MATCH)%BUF)) CYCLE
            IF (ABS(IOR_S(IDIR)) == 1) THEN
               T_MIN = MAX(1, M%EXTERNAL_WALL(IW_BLK)%JJO_MIN)
               T_MAX = MIN(SEAM_LIST(IS_MATCH)%NT_B, M%EXTERNAL_WALL(IW_BLK)%JJO_MAX)
            ELSE
               T_MIN = MAX(1, M%EXTERNAL_WALL(IW_BLK)%IIO_MIN)
               T_MAX = MIN(SEAM_LIST(IS_MATCH)%NT_B, M%EXTERNAL_WALL(IW_BLK)%IIO_MAX)
            ENDIF
            K_REM = M%EXTERNAL_WALL(IW_BLK)%KKO_MIN
            IF (T_MIN > T_MAX .OR. K_REM < 1 .OR. K_REM > SEAM_LIST(IS_MATCH)%NK_B) CYCLE
            N_T_OVLP  = T_MAX - T_MIN + 1
            WIDTH_SUB = WIDTH_EDGE / REAL(N_T_OVLP, EB)
            Z_FL_A    = M%Z(BC%KKG - 1)
            DO T_REM=T_MIN,T_MAX
               STATE_REM = SEAM_STATE_RECV(IS_MATCH)%BUF(1, T_REM, K_REM)
               H_REM     = SEAM_STATE_RECV(IS_MATCH)%BUF(2, T_REM, K_REM)
               Z_FL_REM  = SEAM_STATE_RECV(IS_MATCH)%BUF(3, T_REM, K_REM)
               IF (STATE_REM > 0.5_EB .AND. STATE_REM < 1.5_EB .AND. ABS(Z_FL_A - Z_FL_REM) <= 1.E-4_EB) THEN
                  ! Coplanar horizontal Eulerian neighbor across vertical mesh/MPI seam
                  HEAD_EFF = G_DOWN_Z*(H_FILM - H_REM) + G_SLOPE*DS_EFF
                  IF (HEAD_EFF > G_DOWN_Z*1.E-6_EB + 1.E-8_EB) THEN
                     GAMMA_DIR = MIN(0.5_EB*RHO_W*H_MOB*SQRT(HEAD_EFF), &
                                     (RHO_W**2 * H_MOB**3 / (3._EB*MU_W)) * (HEAD_EFF / DS_EFF))
                     M_EDGE    = MIN(0.25_EB*(M_OUT_MAX - M_OUT_TOT), GAMMA_DIR * WIDTH_SUB * DT_FILM)
                     IF (M_EDGE > TWENTY_EPSILON_EB) THEN
                        DM_FILM_BUF(IW) = DM_FILM_BUF(IW) - M_EDGE / B1%AREA
                        DH_FILM_BUF(IW) = DH_FILM_BUF(IW) - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
                        SEAM_FLUX_SEND(IS_MATCH)%BUF(1, T_REM, K_REM) = &
                           SEAM_FLUX_SEND(IS_MATCH)%BUF(1, T_REM, K_REM) + M_EDGE
                        SEAM_FLUX_SEND(IS_MATCH)%BUF(2, T_REM, K_REM) = &
                           SEAM_FLUX_SEND(IS_MATCH)%BUF(2, T_REM, K_REM) + M_EDGE*B2%TMP_WATER_FILM
                        M_OUT_TOT = M_OUT_TOT + M_EDGE
                     ENDIF
                  ENDIF
               ELSEIF (STATE_REM > 1.5_EB .AND. BC%KKG > 1) THEN
                  ! Verified open cliff drop-off across mesh/MPI seam
                  HEAD_EFF  = MAX(0._EB, G_DOWN_Z*H_MOB + G_SLOPE*MAX(1.E-3_EB, 0.5_EB*DS_EDGE))
                  GAMMA_DIR = (RHO_W**2 * H_MOB**3 / (3._EB*MU_W)) * (HEAD_EFF / MAX(1.E-3_EB, 0.5_EB*DS_EDGE))
                  GAMMA_DIR = MIN(GAMMA_DIR, 0.25_EB*RHO_W*H_MOB*DS_EDGE/DT_FILM)
                  M_EDGE    = MIN(0.25_EB*(M_OUT_MAX - M_OUT_TOT), GAMMA_DIR * WIDTH_SUB * DT_FILM)
                  IF (M_EDGE > TWENTY_EPSILON_EB) THEN
                     DM_FILM_BUF(IW) = DM_FILM_BUF(IW) - M_EDGE / B1%AREA
                     DH_FILM_BUF(IW) = DH_FILM_BUF(IW) - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
                     B2%M_DRIP_ACCUM = B2%M_DRIP_ACCUM + M_EDGE
                     M_OUT_TOT       = M_OUT_TOT + M_EDGE
                  ENDIF
               ENDIF
            ENDDO
            CYCLE
         ENDIF

         IC_N = M%CELL_INDEX(I_N, J_N, BC%KKG)
         IF (M%CELL(IC_N)%SOLID) CYCLE ! Blocked by raised interior wall
         IW_N = M%CELL(IC_N)%WALL_INDEX(-3)
         IF (IW_N > 0) THEN
            IF (M%WALL(IW_N)%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
               WC_N => M%WALL(IW_N)
               SF_N => SURFACE(WC_N%SURF_INDEX)
               IF (WC_N%B1_INDEX > 0 .AND. WC_N%B2_INDEX > 0 .AND. &
                   SF_N%WATER_SUPPRESSION_ACTIVE .AND. SF_N%WALL_WATER_MODEL == WALL_WATER_EULERIAN) THEN
                  ! Coplanar horizontal Eulerian neighbor (hydrostatic thickness gradient + tangential GVEC slope)
                  B2_N => M%BOUNDARY_PROP2(WC_N%B2_INDEX)
                  H_N  = (B2_N%M_WATER_FILM + B2_N%M_POOL_WATER) / RHO_W
                  HEAD_EFF = G_DOWN_Z*(H_FILM - H_N) + G_SLOPE*DS_EFF
                  IF (HEAD_EFF > G_DOWN_Z*1.E-6_EB + 1.E-8_EB) THEN
                     GAMMA_DIR = MIN(0.5_EB*RHO_W*H_MOB*SQRT(HEAD_EFF), &
                                     (RHO_W**2 * H_MOB**3 / (3._EB*MU_W)) * (HEAD_EFF / DS_EFF))
                     M_EDGE    = MIN(0.25_EB*(M_OUT_MAX - M_OUT_TOT), GAMMA_DIR * WIDTH_EDGE * DT_FILM)
                     IF (M_EDGE > TWENTY_EPSILON_EB .AND. M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA > TWENTY_EPSILON_EB) THEN
                        DM_FILM_BUF(IW)   = DM_FILM_BUF(IW)   - M_EDGE / B1%AREA
                        DH_FILM_BUF(IW)   = DH_FILM_BUF(IW)   - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
                        DM_FILM_BUF(IW_N) = DM_FILM_BUF(IW_N) + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
                        DH_FILM_BUF(IW_N) = DH_FILM_BUF(IW_N) + &
                                            (M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA)*B2%TMP_WATER_FILM
                        DM_IN_TOT(IW_N)   = DM_IN_TOT(IW_N)   + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
                        M_OUT_TOT         = M_OUT_TOT + M_EDGE
                     ENDIF
                  ENDIF
               ENDIF
               CYCLE
            ELSEIF (M%WALL(IW_N)%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY .AND. &
                    M%WALL(IW_N)%BOUNDARY_TYPE /= NULL_BOUNDARY) THEN
               CYCLE
            ENDIF
         ENDIF
         ! Perimeter edge of OBST top with verified open drop-off into non-solid gas cell IC_N
         HEAD_EFF  = MAX(0._EB, G_DOWN_Z*H_MOB + G_SLOPE*DS_EFF)
         GAMMA_DIR = MIN(0.5_EB*RHO_W*H_MOB*SQRT(HEAD_EFF), &
                         (RHO_W**2 * H_MOB**3 / (3._EB*MU_W)) * (HEAD_EFF / DS_EFF))
         GAMMA_DIR = MIN(GAMMA_DIR, 0.25_EB*RHO_W*H_MOB*DS_EDGE/DT_FILM)
         M_EDGE    = MIN(0.25_EB*(M_OUT_MAX - M_OUT_TOT), GAMMA_DIR * WIDTH_EDGE * DT_FILM)
         IF (M_EDGE <= TWENTY_EPSILON_EB) CYCLE
         WE_CORNER = GAMMA_DIR**2 / MAX(1.E-10_EB, RHO_W * MAX(H_MOB,1.E-5_EB) * SIGMA_W)
         IW_S = 0
         IF (BC%KKG > 1 .AND. WE_CORNER <= 4.0_EB) THEN
            IC_S = M%CELL_INDEX(I_N, J_N, BC%KKG-1)
            IF (.NOT.M%CELL(IC_S)%SOLID) IW_S = M%CELL(IC_S)%WALL_INDEX(-IOR_S(IDIR))
         ENDIF
         DM_FILM_BUF(IW) = DM_FILM_BUF(IW) - M_EDGE / B1%AREA
         DH_FILM_BUF(IW) = DH_FILM_BUF(IW) - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
         M_OUT_TOT       = M_OUT_TOT + M_EDGE
         IF (IW_S > 0) THEN
            WC_N => M%WALL(IW_S)
            SF_N => SURFACE(WC_N%SURF_INDEX)
            IF (WC_N%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. WC_N%B1_INDEX > 0 .AND. WC_N%B2_INDEX > 0 .AND. &
                SF_N%WATER_SUPPRESSION_ACTIVE .AND. SF_N%WALL_WATER_MODEL == WALL_WATER_EULERIAN) THEN
               IF (M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA > TWENTY_EPSILON_EB) THEN
                  DM_FILM_BUF(IW_S) = DM_FILM_BUF(IW_S) + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
                  DH_FILM_BUF(IW_S) = DH_FILM_BUF(IW_S) + &
                                      (M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA)*B2%TMP_WATER_FILM
                  DM_IN_TOT(IW_S)   = DM_IN_TOT(IW_S)   + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
               ELSE
                  B2%M_DRIP_ACCUM = B2%M_DRIP_ACCUM + M_EDGE
               ENDIF
            ELSE
               B2%M_DRIP_ACCUM = B2%M_DRIP_ACCUM + M_EDGE
            ENDIF
         ELSE
            B2%M_DRIP_ACCUM = B2%M_DRIP_ACCUM + M_EDGE
         ENDIF
      ENDDO
      B2%GAMMA_FILM = M_OUT_TOT / MAX(TWENTY_EPSILON_EB, SQRT(B1%AREA)*DT_FILM)

   ELSEIF (ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) THEN
      ! Vertical wall face: Nusselt gravity-viscous downward film flow gated by sub-grid quench-front & CCFL
      GAMMA_OUT     = B2%PHI_CCFL * RHO_W**2 * G_DOWN_Z * H_MOB**3 / (3._EB * MU_W)
      B2%GAMMA_FILM = GAMMA_OUT
      IF (T_DRY_ZONE > T_MFB_CELL .AND. B2%QUENCH_FRACTION < 0.98_EB) THEN
         ! Descending liquid film arrests & sputters at the sub-grid quench front until cell rewets
         CYCLE
      ENDIF
      IF (ABS(BC%IOR) == 1) THEN
         WIDTH_EDGE = M%DY(BC%JJG)
      ELSE
         WIDTH_EDGE = M%DX(BC%IIG)
      ENDIF
      M_EDGE = MIN(0.75_EB * RHO_W * H_MOB * B1%AREA, GAMMA_OUT * WIDTH_EDGE * DT_FILM)
      IF (M_EDGE <= TWENTY_EPSILON_EB) CYCLE

      ! Check if horizontal floor/ledge blocks bottom of this gas cell first
      IW_FL = M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%WALL_INDEX(-3)
      IF (IW_FL > 0) THEN
         IF (M%WALL(IW_FL)%BOUNDARY_TYPE == MIRROR_BOUNDARY .OR. &
             M%WALL(IW_FL)%BOUNDARY_TYPE == PERIODIC_BOUNDARY) CYCLE
         IF (M%WALL(IW_FL)%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. &
             M%WALL(IW_FL)%B1_INDEX > 0 .AND. M%WALL(IW_FL)%B2_INDEX > 0) THEN
            WC_N => M%WALL(IW_FL)
            SF_N => SURFACE(WC_N%SURF_INDEX)
            IF (SF_N%WATER_SUPPRESSION_ACTIVE .AND. SF_N%WALL_WATER_MODEL == WALL_WATER_EULERIAN .AND. &
                M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA > TWENTY_EPSILON_EB) THEN
               DM_FILM_BUF(IW)    = DM_FILM_BUF(IW)    - M_EDGE / B1%AREA
               DH_FILM_BUF(IW)    = DH_FILM_BUF(IW)    - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
               DM_FILM_BUF(IW_FL) = DM_FILM_BUF(IW_FL) + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
               DH_FILM_BUF(IW_FL) = DH_FILM_BUF(IW_FL) + &
                                    (M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA)*B2%TMP_WATER_FILM
               DM_IN_TOT(IW_FL)   = DM_IN_TOT(IW_FL)   + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
               CYCLE
            ENDIF
         ENDIF
      ENDIF

      ! Otherwise flow onto lower vertical wall cell (KKG-1) or accumulate bottom-edge drip into open gas cell
      IW_DN = 0
      IF (BC%KKG > 1) THEN
         IC_DN = M%CELL_INDEX(BC%IIG, BC%JJG, BC%KKG-1)
         IF (.NOT.M%CELL(IC_DN)%SOLID) IW_DN = M%CELL(IC_DN)%WALL_INDEX(-BC%IOR)
      ENDIF
      IF (IW_DN > 0) THEN
         WC_N => M%WALL(IW_DN)
         SF_N => SURFACE(WC_N%SURF_INDEX)
         IF (WC_N%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. WC_N%B1_INDEX > 0 .AND. WC_N%B2_INDEX > 0 .AND. &
             SF_N%WATER_SUPPRESSION_ACTIVE .AND. SF_N%WALL_WATER_MODEL == WALL_WATER_EULERIAN) THEN
            IF (M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA > TWENTY_EPSILON_EB) THEN
               DM_FILM_BUF(IW)    = DM_FILM_BUF(IW)    - M_EDGE / B1%AREA
               DH_FILM_BUF(IW)    = DH_FILM_BUF(IW)    - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
               DM_FILM_BUF(IW_DN) = DM_FILM_BUF(IW_DN) + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
               DH_FILM_BUF(IW_DN) = DH_FILM_BUF(IW_DN) + &
                                    (M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA)*B2%TMP_WATER_FILM
               DM_IN_TOT(IW_DN)   = DM_IN_TOT(IW_DN)   + M_EDGE / M%BOUNDARY_PROP1(WC_N%B1_INDEX)%AREA
               CYCLE
            ENDIF
         ENDIF
      ENDIF
      IF (BC%IIG>=1 .AND. BC%IIG<=M%IBAR .AND. BC%JJG>=1 .AND. BC%JJG<=M%JBAR .AND. &
          BC%KKG>=1 .AND. BC%KKG<=M%KBAR) THEN
         IF (.NOT.M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%SOLID) THEN
            DM_FILM_BUF(IW) = DM_FILM_BUF(IW) - M_EDGE / B1%AREA
            DH_FILM_BUF(IW) = DH_FILM_BUF(IW) - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
            B2%M_DRIP_ACCUM = B2%M_DRIP_ACCUM + M_EDGE
         ENDIF
      ENDIF
   ELSEIF (BC%IOR == -3) THEN
      ! Downward-facing ceiling/underside: Rayleigh-Taylor pendant drip drainage above capillary retention
      IF (G_DOWN_Z > 1.E-4_EB .AND. BC%IIG>=1 .AND. BC%IIG<=M%IBAR .AND. &
          BC%JJG>=1 .AND. BC%JJG<=M%JBAR .AND. BC%KKG>=1 .AND. BC%KKG<=M%KBAR) THEN
         IF (.NOT.M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%SOLID) THEN
            M_EDGE = 0.50_EB * RHO_W * H_MOB * B1%AREA
            IF (M_EDGE > TWENTY_EPSILON_EB) THEN
               DM_FILM_BUF(IW) = DM_FILM_BUF(IW) - M_EDGE / B1%AREA
               DH_FILM_BUF(IW) = DH_FILM_BUF(IW) - (M_EDGE / B1%AREA)*B2%TMP_WATER_FILM
               B2%M_DRIP_ACCUM = B2%M_DRIP_ACCUM + M_EDGE
            ENDIF
         ENDIF
      ENDIF
      B2%GAMMA_FILM = 0._EB
   ENDIF
ENDDO

END SUBROUTINE UWW_PASS2_SUBSTEP_MESH


!> \brief Apply accumulated substep film mass and enthalpy deltas on mesh NM.

SUBROUTINE UWW_PASS2_APPLY_DELTAS(NM,T_BOIL_W)

INTEGER,  INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: T_BOIL_W
INTEGER :: IW,NW_TOT
REAL(EB) :: M_OLD,H_TOT_NEW
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:) :: DM_FILM_BUF,DH_FILM_BUF,DM_NET_TOT
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2

M      => MESHES(NM)
NW_TOT = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
IF (NW_TOT <= 0) RETURN

DM_FILM_BUF => UWW_SCRATCH(NM)%DM_FILM_BUF(1:NW_TOT)
DH_FILM_BUF => UWW_SCRATCH(NM)%DH_FILM_BUF(1:NW_TOT)
DM_NET_TOT  => UWW_SCRATCH(NM)%DM_NET_TOT(1:NW_TOT)

DO IW=1,NW_TOT
   WC => M%WALL(IW)
   IF (WC%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. WC%B1_INDEX <= 0 .OR. WC%B2_INDEX <= 0) CYCLE
   SF => SURFACE(WC%SURF_INDEX)
   IF (.NOT.SF%WATER_SUPPRESSION_ACTIVE .OR. SF%WALL_WATER_MODEL /= WALL_WATER_EULERIAN) CYCLE
   IF (ABS(DM_FILM_BUF(IW)) <= TWENTY_EPSILON_EB) CYCLE
   DM_NET_TOT(IW) = DM_NET_TOT(IW) + DM_FILM_BUF(IW)
   B2 => M%BOUNDARY_PROP2(WC%B2_INDEX)
   IF (SF%MATERIAL_CLASS >= MATL_CLASS_LIQ_HYDROCARBON .AND. SF%MATERIAL_CLASS /= MATL_CLASS_LIQ_HEAVY) THEN
      M_OLD           = B2%M_POOL_WATER
      H_TOT_NEW       = M_OLD*B2%TMP_WATER_FILM + DH_FILM_BUF(IW)
      B2%M_POOL_WATER = MAX(0._EB, M_OLD + DM_FILM_BUF(IW))
      IF (B2%M_POOL_WATER > TWENTY_EPSILON_EB) THEN
         B2%TMP_WATER_FILM = MIN(T_BOIL_W, MAX(273.15_EB, H_TOT_NEW / B2%M_POOL_WATER))
      ENDIF
   ELSE
      M_OLD           = B2%M_WATER_FILM
      H_TOT_NEW       = M_OLD*B2%TMP_WATER_FILM + DH_FILM_BUF(IW)
      B2%M_WATER_FILM = MAX(0._EB, M_OLD + DM_FILM_BUF(IW))
      IF (B2%M_WATER_FILM > TWENTY_EPSILON_EB) THEN
         B2%TMP_WATER_FILM = MIN(T_BOIL_W, MAX(273.15_EB, H_TOT_NEW / B2%M_WATER_FILM))
      ENDIF
   ENDIF
ENDDO

END SUBROUTINE UWW_PASS2_APPLY_DELTAS


!> \brief Pass 3: Advance carton delamination, rivulets, char oxidation, quench front, fallback substrate, and LWIR temperature.

SUBROUTINE UWW_PASS3_QUENCH_AND_CHAR(T_NOW,DT_STEP,NM,RHO_W,SIGMA_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,EPS_W, &
                                     ALPHA_IMP,ALPHA_IMP_H,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH, &
                                     I_SMIX_PROD_CH,Y_O2_AIR_CH,NU_O2_C_CH)

USE OUTPUT_DATA, ONLY: M_DOT,Q_DOT
USE PHYSICAL_FUNCTIONS, ONLY: CP_Z_T,H_SENS_Z_T,GET_MASS_FRACTION
REAL(EB), INTENT(IN) :: T_NOW,DT_STEP,RHO_W,SIGMA_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,EPS_W,&
                        ALPHA_IMP,ALPHA_IMP_H,Y_O2_AIR_CH,NU_O2_C_CH
INTEGER,  INTENT(IN) :: NM,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH,I_SMIX_PROD_CH
INTEGER :: IW,ICF,NW_TOT,NCF_TOT,N_LPC_L,ITMP_GSUB,ITMP_BSUB,NS_F,IW_UP_Q,IC_UP_Q
REAL(EB) :: G_SLOPE,M_ADD,THETA_EFF,MU_W,H_RET,H_FILM,T_MFB_CELL,BI_Q,THETA_STAR,PE_Q,ALPHA_S,&
            DELTA_EFF,V_QUENCH,CELL_SPAN,DF_Q_MAX,GAMMA_MIN_HM,F_RIV_LOC,EPS_S,T_WET_IR,T_DRY_IR,&
            MPUA_LAGR,GAMMA_LAGR,CPUA_LAGR,Q_NET_SUB,Q_COND_SUB,C_NODE_SUB,H_W_SUB,T_SINK_SUB,&
            M_EVAP_SUB,M_EVAP_ACTUAL,DH_EVAP_SUB,MDOT_SUB_ACT,Q_FL_MIN,Q_INC_RES,M_W_TOT_SUB,&
            DT_W_SENS,RVC_SUB,MW_RAT_SUB,CP_G_SUB,TMP_F_OLD,AREA_F_SUB,HS_BSUB,T_DRY_ZONE,&
            H_SP_FLUID,H_SP_EFF,GAMMA_FRONT_LOC,Q_DRY_NET,C_DRY_SUB,MDOT_FUEL_ACT,DM_IN_EFF,GAMMA_UP_Q
LOGICAL :: HAS_WATER_LOC,IS_HRRPUA_MANAGED,IS_HORIZ_SURF
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:) :: DM_IN_TOT,DM_NET_TOT,M_ADD_SAVE
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(CFACE_TYPE), POINTER :: CFA
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC_L

M       => MESHES(NM)
NW_TOT  = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
NCF_TOT = M%N_INTERNAL_CFACE_CELLS
IF (NW_TOT <= 0 .AND. NCF_TOT <= 0) RETURN

IF (NW_TOT > 0) THEN
   DM_IN_TOT  => UWW_SCRATCH(NM)%DM_IN_TOT(1:NW_TOT)
   DM_NET_TOT => UWW_SCRATCH(NM)%DM_NET_TOT(1:NW_TOT)
   M_ADD_SAVE => UWW_SCRATCH(NM)%M_ADD_SAVE(1:NW_TOT)
ENDIF

! Pass 3: Advance sub-grid quench front, fallback 2-node thermal substrate, and 4th-power IR temperature on WALL + CFACE cells
DO IW=1,NW_TOT + NCF_TOT
   IF (IW <= NW_TOT) THEN
      WC => M%WALL(IW)
      IF (WC%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. WC%B1_INDEX <= 0 .OR. WC%B2_INDEX <= 0) CYCLE
      SF => SURFACE(WC%SURF_INDEX)
      IF (.NOT.SF%WATER_SUPPRESSION_ACTIVE) CYCLE
      BC => M%BOUNDARY_COORD(WC%BC_INDEX)
      B1 => M%BOUNDARY_PROP1(WC%B1_INDEX)
      B2 => M%BOUNDARY_PROP2(WC%B2_INDEX)
      IF (BC%IOR == 3) THEN
         B2%MDOT_W_IMP    = (1._EB - ALPHA_IMP_H)*B2%MDOT_W_IMP + &
                            ALPHA_IMP_H*((M_ADD_SAVE(IW) + MAX(0._EB, DM_NET_TOT(IW)))/DT_STEP)
         B2%MDOT_W_DIRECT = (1._EB - ALPHA_IMP_H)*B2%MDOT_W_DIRECT + ALPHA_IMP_H*(M_ADD_SAVE(IW)/DT_STEP)
      ELSE
         DM_IN_EFF = DM_IN_TOT(IW)
         IF ((ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) .AND. SF%WALL_WATER_MODEL == WALL_WATER_EULERIAN .AND. &
             BC%IIG >= 1 .AND. BC%IIG <= M%IBAR .AND. BC%JJG >= 1 .AND. BC%JJG <= M%JBAR .AND. &
             BC%KKG >= 1 .AND. BC%KKG < M%KBAR) THEN
            IC_UP_Q = M%CELL_INDEX(BC%IIG, BC%JJG, BC%KKG+1)
            IW_UP_Q = 0
            IF (.NOT.M%CELL(IC_UP_Q)%SOLID) IW_UP_Q = M%CELL(IC_UP_Q)%WALL_INDEX(-BC%IOR)
            IF (IW_UP_Q > 0) THEN
               IF (M%WALL(IW_UP_Q)%BOUNDARY_TYPE == SOLID_BOUNDARY .AND. M%WALL(IW_UP_Q)%B2_INDEX > 0 .AND. &
                   SURFACE(M%WALL(IW_UP_Q)%SURF_INDEX)%WATER_SUPPRESSION_ACTIVE .AND. &
                   SURFACE(M%WALL(IW_UP_Q)%SURF_INDEX)%WALL_WATER_MODEL == WALL_WATER_EULERIAN) THEN
                  GAMMA_UP_Q = M%BOUNDARY_PROP2(M%WALL(IW_UP_Q)%B2_INDEX)%MDOT_W_IMP * M%DZ(BC%KKG+1)
                  IF (GAMMA_UP_Q > 1.E-5_EB) THEN
                     DM_IN_EFF = MIN(DM_IN_TOT(IW), (1.05_EB * GAMMA_UP_Q * DT_STEP) / MAX(1.E-3_EB, M%DZ(BC%KKG)))
                  ENDIF
               ENDIF
            ENDIF
         ENDIF
         DM_IN_TOT(IW)    = DM_IN_EFF
         B2%MDOT_W_IMP    = (1._EB - ALPHA_IMP)*B2%MDOT_W_IMP    + ALPHA_IMP*((M_ADD_SAVE(IW) + DM_IN_EFF)/DT_STEP)
         B2%MDOT_W_DIRECT = (1._EB - ALPHA_IMP)*B2%MDOT_W_DIRECT + ALPHA_IMP*(M_ADD_SAVE(IW)/DT_STEP)
      ENDIF
   ELSE
      ICF = M%INTERNAL_CFACE_CELLS_LB + (IW - NW_TOT)
      CFA => M%CFACE(ICF)
      IF (CFA%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. CFA%B1_INDEX <= 0 .OR. CFA%B2_INDEX <= 0) CYCLE
      SF => SURFACE(CFA%SURF_INDEX)
      IF (.NOT.SF%WATER_SUPPRESSION_ACTIVE) CYCLE
      BC => M%BOUNDARY_COORD(CFA%BC_INDEX)
      B1 => M%BOUNDARY_PROP1(CFA%B1_INDEX)
      B2 => M%BOUNDARY_PROP2(CFA%B2_INDEX)
      IF (B2%TMP_WATER_FILM < 250._EB) B2%TMP_WATER_FILM = TMPA
      IF (B2%TMP_SUB_SUPP   < 200._EB) B2%TMP_SUB_SUPP   = B1%TMP_F
      IF (B2%TMP_DRY_SUPP   < 200._EB .OR. (B2%WET_FRACTION <= 1.E-4_EB .AND. B2%CHAR_MPUA_AVAIL <= 1.E-5_EB)) &
         B2%TMP_DRY_SUPP = B1%TMP_F
      B2%MDOT_W_IMP    = (1._EB - ALPHA_IMP)*B2%MDOT_W_IMP
      B2%MDOT_W_DIRECT = (1._EB - ALPHA_IMP)*B2%MDOT_W_DIRECT
      B2%PHI_CCFL      = 1._EB
   ENDIF

   ! Evaluate active surface film mass & flow per unit width for both Eulerian (W1) and Lagrangian (W2) modes
   IS_HORIZ_SURF = (ABS(BC%IOR) == 3) .OR. (BC%IOR == 0 .AND. ABS(BC%NVEC(3)) > 0.70_EB)
   IF (BC%IOR == 0) THEN
      G_SLOPE = G_DOWN_Z * SQRT(MAX(0.05_EB, 1._EB - MIN(1._EB, BC%NVEC(3)**2)))
   ELSE
      G_SLOPE = G_DOWN_Z
   ENDIF
   MPUA_LAGR  = 0._EB
   GAMMA_LAGR = 0._EB
   CPUA_LAGR  = 0._EB
   IF ((SF%WALL_WATER_MODEL /= WALL_WATER_EULERIAN .OR. IW > NW_TOT) .AND. &
       LIQUID_DROPLETS .AND. I_WATER > 0 .AND. N_LP_ARRAY_INDICES > 0) THEN
      DO N_LPC_L=1,N_LAGRANGIAN_CLASSES
         LPC_L => LAGRANGIAN_PARTICLE_CLASS(N_LPC_L)
         IF (LPC_L%LIQUID_DROPLET .AND. LPC_L%Z_INDEX==I_WATER .AND. LPC_L%ARRAY_INDEX>0) THEN
            MPUA_LAGR = MPUA_LAGR + MAX(0._EB, B2%LP_MPUA(LPC_L%ARRAY_INDEX))
            CPUA_LAGR = CPUA_LAGR + MAX(0._EB, B2%LP_CPUA(LPC_L%ARRAY_INDEX))
         ENDIF
      ENDDO
      MU_W      = MAX(2.8E-4_EB, 2.414E-5_EB * 10._EB**(247.8_EB / MAX(40._EB, B2%TMP_WATER_FILM - 140._EB)))
      THETA_EFF = MERGE(SF%CONTACT_ANGLE_CHAR_RAD, SF%CONTACT_ANGLE_RAD, T_NOW >= B1%T_IGN)
      IF (B2%CARTON_BREACH > 1.E-4_EB) THEN
         THETA_EFF = (1._EB - B2%CARTON_BREACH)*THETA_EFF + B2%CARTON_BREACH * &
                     MERGE(92._EB*DEG2RAD, 85._EB*DEG2RAD, SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC)
      ENDIF
      IF (IS_HORIZ_SURF) THEN
         H_RET = MIN(3.0E-3_EB, 0.25_EB * SQRT(2._EB*SIGMA_W*MAX(0._EB, 1._EB - COS(THETA_EFF)) / (RHO_W*GRAV_MAG)))
      ELSE
         H_RET = 1.0E-4_EB * MAX(0.15_EB, 1._EB - COS(THETA_EFF))
      ENDIF
      GAMMA_LAGR    = RHO_W**2 * G_SLOPE * (MAX(0._EB, MPUA_LAGR/RHO_W - H_RET))**3 / (3._EB*MU_W)
      IF (ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) GAMMA_LAGR = B2%PHI_CCFL * GAMMA_LAGR
      B2%GAMMA_FILM = GAMMA_LAGR
      IF (ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) THEN
         CELL_SPAN = MAX(1.E-2_EB, M%DZ(MAX(1,MIN(M%KBAR,BC%KKG))))
      ELSE
         CELL_SPAN = SQRT(MAX(1.E-4_EB, B1%AREA))
      ENDIF
      B2%MDOT_W_IMP = MAX(B2%MDOT_W_IMP, GAMMA_LAGR / CELL_SPAN)
   ENDIF

   IF (SF%MATERIAL_CLASS <= MATL_CLASS_INERT_SOLID) THEN
      ! Step 2: Anisotropic Corrugated Flue Wet Mechanical Delamination/Peeling on Group A CUP/CEP Commodities
      IF (SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_PLASTIC .OR. &
          SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC) THEN
         CARTON_DELAM_BLK: BLOCK
            REAL(EB) :: M_PORE_MAX0,S_PORE_LINER,PHI_ORIENT,T_LINER,D_WET_RATE,F_BURN_DEL,M_L1_INI,M_L1_NOW,DX_L1,&
                        PORE_CAP_NEW,M_SHED_DEL
            INTEGER  :: OD_IDX_DEL,I_L1,N_L1,NM_L1
            M_PORE_MAX0  = MAX(1.E-4_EB, RHO_W * SF%OPEN_POROSITY * SF%PORE_SORPTION_DEPTH)
            S_PORE_LINER = MIN(1._EB, MAX(0._EB, B2%M_PORE_WATER / &
                           MAX(0.05_EB*M_PORE_MAX0, (1._EB - B2%CARTON_BREACH)*M_PORE_MAX0)))
            SELECT CASE(BC%IOR)
               CASE(1,-1,2,-2) ; PHI_ORIENT = 1.00_EB
               CASE(-3)        ; PHI_ORIENT = 1.35_EB
               CASE(3)         ; PHI_ORIENT = 0.30_EB
               CASE DEFAULT
                  IF (BC%NVEC(3) > 0.70_EB) THEN
                     PHI_ORIENT = 0.30_EB
                  ELSEIF (BC%NVEC(3) < -0.70_EB) THEN
                     PHI_ORIENT = 1.35_EB
                  ELSE
                     PHI_ORIENT = 1.00_EB
                  ENDIF
            END SELECT
            T_LINER = MAX(B2%TMP_WATER_FILM, B1%TMP_F)
            IF (S_PORE_LINER > 0.55_EB .AND. T_LINER > 343.15_EB) THEN
               D_WET_RATE = (PHI_ORIENT / MAX(1._EB, SF%CARTON_DELAMINATION_TIME)) * ((S_PORE_LINER - 0.55_EB)/0.45_EB) * &
                            (0.25_EB + 0.75_EB * MIN(1._EB, MAX(0._EB, (T_LINER - 343.15_EB)/55._EB)))
               B2%CARTON_WET_DAMAGE = MIN(1._EB, B2%CARTON_WET_DAMAGE + DT_STEP * D_WET_RATE)
            ENDIF
            F_BURN_DEL = 0._EB
            OD_IDX_DEL = 0
            IF (IW <= NW_TOT) THEN
               OD_IDX_DEL = WC%OD_INDEX
            ELSE
               OD_IDX_DEL = CFA%OD_INDEX
            ENDIF
            IF (OD_IDX_DEL > 0 .AND. SF%THERMAL_BC_INDEX == THERMALLY_THICK) THEN
               IF (M%BOUNDARY_ONE_D(OD_IDX_DEL)%N_LAYERS >= 2) THEN
                  N_L1     = M%BOUNDARY_ONE_D(OD_IDX_DEL)%N_LAYER_CELLS(1)
                  M_L1_INI = SF%LAYER_DENSITY(1) * SF%LAYER_THICKNESS(1)
                  IF (M_L1_INI > 1.E-3_EB) THEN
                     M_L1_NOW = 0._EB
                     DO I_L1 = 1,MAX(0, N_L1)
                        DX_L1 = MAX(0._EB, M%BOUNDARY_ONE_D(OD_IDX_DEL)%X(I_L1) - M%BOUNDARY_ONE_D(OD_IDX_DEL)%X(I_L1-1))
                        DO NM_L1 = 1,M%BOUNDARY_ONE_D(OD_IDX_DEL)%N_MATL
                           M_L1_NOW = M_L1_NOW + M%BOUNDARY_ONE_D(OD_IDX_DEL)%MATL_COMP(NM_L1)%RHO(I_L1) * DX_L1
                        ENDDO
                     ENDDO
                     F_BURN_DEL = MAX(0._EB, 1._EB - M_L1_NOW / M_L1_INI)
                  ENDIF
               ELSEIF (SF%OUTER_CARTON_MPUA > TWENTY_EPSILON_EB) THEN
                  F_BURN_DEL = B2%CARTON_MASS_USED / SF%OUTER_CARTON_MPUA
               ENDIF
            ELSEIF (SF%OUTER_CARTON_MPUA > TWENTY_EPSILON_EB) THEN
               F_BURN_DEL = B2%CARTON_MASS_USED / SF%OUTER_CARTON_MPUA
            ENDIF
            B2%CARTON_BREACH = MAX(B2%CARTON_BREACH, MIN(1._EB, MAX(0._EB, &
                               MAX((F_BURN_DEL - 0.50_EB)/0.35_EB, &
                                   (0.65_EB*F_BURN_DEL + 0.90_EB*B2%CARTON_WET_DAMAGE - 0.35_EB)/0.45_EB))))
            B2%CHI_R_SURF    = (1._EB - B2%CARTON_BREACH)*SF%CHI_R_INITIAL + &
                               B2%CARTON_BREACH*SF%CHI_R_POST_BREACH
            PORE_CAP_NEW = (1._EB - B2%CARTON_BREACH) * SF%PORE_CAPACITY_MPUA
            IF (B2%M_PORE_WATER > PORE_CAP_NEW + TWENTY_EPSILON_EB) THEN
               M_SHED_DEL      = B2%M_PORE_WATER - PORE_CAP_NEW
               B2%M_PORE_WATER = PORE_CAP_NEW
               B2%M_WATER_FILM = B2%M_WATER_FILM + M_SHED_DEL
            ENDIF
         END BLOCK CARTON_DELAM_BLK
      ENDIF

      H_FILM    = (B2%M_WATER_FILM + MPUA_LAGR) / RHO_W
      THETA_EFF = MERGE(SF%CONTACT_ANGLE_CHAR_RAD, SF%CONTACT_ANGLE_RAD, T_NOW >= B1%T_IGN)
      IF (B2%CARTON_BREACH > 1.E-4_EB) THEN
         THETA_EFF = (1._EB - B2%CARTON_BREACH)*THETA_EFF + B2%CARTON_BREACH * &
                     MERGE(92._EB*DEG2RAD, 85._EB*DEG2RAD, SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC)
      ENDIF
      MU_W = MAX(2.8E-4_EB, 2.414E-5_EB * 10._EB**(247.8_EB / MAX(40._EB, B2%TMP_WATER_FILM - 140._EB)))
      ROUGH_PASS3: BLOCK
         ! Hartley & Murgatroyd (1964) laminar force-balance minimum wetting rate constant 15**(3/5)/3 = 1.6925188
         REAL(EB), PARAMETER :: C_HM_MWR = 1.69252_EB
         REAL(EB) :: KS_P3,HYST_P3,LCAP_P3,RW_P3,TH_ADV_P3,TH_REC_P3,DPIN_P3,TH_PIN_EFF,KS_POST_P3,HYST_POST_P3
         KS_POST_P3   = MERGE(3.5E-5_EB,      2.0E-6_EB,      SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC)
         HYST_POST_P3 = MERGE(16._EB*DEG2RAD, 12._EB*DEG2RAD, SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC)
         KS_P3        = (1._EB - B2%CARTON_BREACH)*SF%SURFACE_ROUGHNESS_WET + B2%CARTON_BREACH*KS_POST_P3
         HYST_P3      = (1._EB - B2%CARTON_BREACH)*SF%CONTACT_ANGLE_HYST_RAD + B2%CARTON_BREACH*HYST_POST_P3
         LCAP_P3      = SQRT(SIGMA_W / (RHO_W * GRAV_MAG))
         RW_P3        = MIN(2.5_EB, 1._EB + 1.8_EB*(MAX(0._EB, KS_P3)/MAX(1.E-4_EB, LCAP_P3))**0.65_EB)
         TH_ADV_P3    = MIN(2.967_EB, THETA_EFF + 0.5_EB*RW_P3*HYST_P3)
         TH_REC_P3    = MAX(0._EB,    THETA_EFF - 0.5_EB*RW_P3*HYST_P3)
         DPIN_P3      = MAX(0._EB, COS(TH_REC_P3) - COS(TH_ADV_P3))
         IF (IS_HORIZ_SURF) THEN
            H_RET = MIN(3.0E-3_EB, 0.25_EB * SQRT(2._EB*SIGMA_W* &
                    MAX(0._EB, (1._EB - COS(THETA_EFF)) + 0.40_EB*DPIN_P3) / (RHO_W*GRAV_MAG)))
         ELSE
            H_RET = 1.0E-4_EB * MAX(0.15_EB, (1._EB - COS(THETA_EFF)) + 0.65_EB*DPIN_P3) * SQRT(RW_P3)
         ENDIF
         TH_PIN_EFF = 0.5_EB*(THETA_EFF + TH_ADV_P3)
         ! Hartley & Murgatroyd (1964) / El-Genk & Saber (2001) minimum wetting rate with advancing-angle pinning
         GAMMA_MIN_HM = C_HM_MWR * (MU_W * RHO_W / GRAV_MAG)**0.2_EB * &
                        (SIGMA_W * MAX(1.E-4_EB, 1._EB - COS(TH_PIN_EFF)))**0.6_EB
      END BLOCK ROUGH_PASS3
      IF (H_FILM > TWENTY_EPSILON_EB .OR. B2%M_PORE_WATER > 1.E-4_EB .OR. B2%MDOT_W_IMP > 1.E-4_EB) THEN
         IF (IS_HORIZ_SURF) THEN
            F_RIV_LOC = MAX(H_FILM / MAX(1.5E-4_EB, H_RET), MIN(1._EB, B2%MDOT_W_IMP / 0.020_EB))
         ELSE
            ! Towell & Rothfeld (1966) linear rivulet wetted-area partitioning; hydrophilic limit (theta->0) yields f_riv->1
            M_ADD = 0._EB
            IF (IW <= NW_TOT) M_ADD = M_ADD_SAVE(IW) / DT_STEP
            CELL_SPAN = M%DZ(MAX(1,MIN(M%KBAR,BC%KKG)))
            F_RIV_LOC = MAX(MERGE(0.05_EB, 0.35_EB, IW <= NW_TOT)*MIN(1._EB, H_FILM/MAX(2.E-5_EB, H_RET)), &
                            B2%GAMMA_FILM / MAX(1.E-5_EB, GAMMA_MIN_HM), &
                            MIN(1._EB, (M_ADD * CELL_SPAN) / MAX(1.E-5_EB, GAMMA_MIN_HM)))
         ENDIF
         IF (B2%M_PORE_WATER > 1.E-3_EB .AND. (1._EB - B2%CARTON_BREACH)*SF%PORE_CAPACITY_MPUA > 1.E-3_EB) THEN
            F_RIV_LOC = MAX(F_RIV_LOC, B2%M_PORE_WATER / MAX(0.05_EB, (1._EB - B2%CARTON_BREACH)*SF%PORE_CAPACITY_MPUA))
         ENDIF
         F_RIV_LOC = MAX(0._EB, MIN(1._EB, F_RIV_LOC))
      ELSE
         F_RIV_LOC = 0._EB
      ENDIF

      ! Step 3: Oxygen-diffusive char oxidation & smoldering-to-flaming re-ignition + dry-zone surface evolution
      ALPHA_S = SF%K_SUPP_SUB / MAX(1.E3_EB, SF%RHO_SUPP_SUB * SF%CP_SUPP_SUB)
      CHAR_OX_DRY_BLK: BLOCK
         REAL(EB) :: MDOT_FUEL_CH,M_PORE_MAX_CH,S_PORE_CH,Y_O2_GAS,T_CHAR,H_MASS_CH,PHI_PORE_O2,K_KIN_CH,&
                     MDOT_CHAR_OX,Q_CHAR_BED,Q_FL_DRY,F_CAV_CH,Q_CHAR_COOL,F_DRYOUT_CH,DH_EVAP_CH,&
                     M_DRYOUT_P,Q_DRYOUT_USED,Q_CHAR_SOLID,ZZ_CH(N_TRACKED_SPECIES),RVC_CH,DM_O2_CH,DM_CO2_CH,&
                     RHO_Z_REM_CH,DTMP_GCH,HS_O2_CH,HS_CO2_CH
         INTEGER  :: ITMP_GCH
         LOGICAL  :: DO_CHAR_OX
         MDOT_FUEL_CH = 0._EB
         MDOT_CHAR_OX = 0._EB
         IF (ALLOCATED(B1%M_DOT_G_PP_ACTUAL)) THEN
            DO NS_F=1,N_TRACKED_SPECIES
               IF (NS_F == I_WATER) CYCLE
               MDOT_FUEL_CH = MDOT_FUEL_CH + MAX(0._EB, B1%M_DOT_G_PP_ACTUAL(NS_F))
            ENDDO
         ENDIF
         DO_CHAR_OX = (SF%CHAR_OXIDATION_COUPLING .AND. .NOT.SF%HAS_EXPLICIT_O2_PYRO .AND. &
                       (SF%PYROLYSIS_MODEL /= PYROLYSIS_NONE .OR. SF%HRRPUA > TWENTY_EPSILON_EB .OR. &
                        SF%MLRPUA > TWENTY_EPSILON_EB .OR. SF%N_QDOTPP_REF > 0) .AND. &
                       (SF%MATERIAL_CLASS == MATL_CLASS_CELLULOSIC .OR. &
                        ((SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_PLASTIC .OR. &
                          SF%MATERIAL_CLASS == MATL_CLASS_CARTONED_EXP_PLASTIC) .AND. B2%CARTON_BREACH < 0.90_EB)))
         S_PORE_CH  = 0._EB
         Q_CHAR_BED = 0._EB
         IF (DO_CHAR_OX) THEN
            IF (T_NOW >= B1%T_IGN .AND. .NOT.B2%CHAR_SEEDED .AND. &
                (MDOT_FUEL_CH > 1.E-6_EB .OR. B1%TMP_F >= 573.15_EB) .AND. &
                SF%PYROLYSIS_MODEL /= PYROLYSIS_PREDICTED) THEN
               B2%CHAR_MPUA_AVAIL = B2%CHAR_MPUA_AVAIL + MERGE(0.25_EB, 0.02_EB, SF%TMP_FRONT_INITIAL >= 573.15_EB)
               B2%TMP_DRY_SUPP    = MAX(B2%TMP_DRY_SUPP, B1%TMP_F)
               B2%CHAR_SEEDED     = .TRUE.
            ENDIF
            B2%CHAR_MPUA_AVAIL = B2%CHAR_MPUA_AVAIL + &
                                 0.22_EB * MAX(0._EB, 1._EB - B2%CARTON_BREACH) * MDOT_FUEL_CH * DT_STEP
            M_PORE_MAX_CH = MAX(1.E-4_EB, RHO_W * SF%OPEN_POROSITY * SF%PORE_SORPTION_DEPTH)
            IF (SF%OPEN_POROSITY * SF%PORE_SORPTION_DEPTH > TWENTY_EPSILON_EB) THEN
               S_PORE_CH = MIN(1._EB, MAX(0._EB, B2%M_PORE_WATER / &
                           MAX(1.E-4_EB, (1._EB - B2%CARTON_BREACH)*M_PORE_MAX_CH)))
            ENDIF
            Y_O2_GAS = MERGE(Y_O2_INFTY, 0.232_EB, Y_O2_INFTY > 0._EB)
            IF (.NOT.SOLID_PHASE_ONLY .AND. O2_INDEX > 0) THEN
               IF (BC%IIG>=1 .AND. BC%IIG<=M%IBAR .AND. BC%JJG>=1 .AND. BC%JJG<=M%JBAR .AND. &
                   BC%KKG>=1 .AND. BC%KKG<=M%KBAR) THEN
                  IF (.NOT.M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%SOLID) THEN
                     ZZ_CH(1:N_TRACKED_SPECIES) = M%ZZ(BC%IIG,BC%JJG,BC%KKG,1:N_TRACKED_SPECIES)
                     CALL GET_MASS_FRACTION(ZZ_CH(1:N_TRACKED_SPECIES), O2_INDEX, Y_O2_GAS)
                  ENDIF
               ENDIF
            ENDIF
            T_CHAR       = MAX(B1%TMP_F, B2%TMP_DRY_SUPP)
            H_MASS_CH    = MAX(2.E-3_EB, MAX(B1%HEAT_TRANS_COEF, 2.20_EB*MAX(0._EB, T_CHAR - B1%TMP_G)**ONTH) / 1050._EB)
            PHI_PORE_O2  = (1._EB - B2%WET_FRACTION) * (MAX(0._EB, 1._EB - 0.92_EB * S_PORE_CH)**1.3333_EB)
            K_KIN_CH     = 420._EB * EXP(-8900._EB / MAX(250._EB, T_CHAR))
            MDOT_CHAR_OX = MIN(B2%CHAR_MPUA_AVAIL / MAX(1.E-6_EB, DT_STEP), &
                               PHI_PORE_O2 * (H_MASS_CH * Y_O2_GAS / NU_O2_C_CH) * &
                               (K_KIN_CH / MAX(1.E-9_EB, H_MASS_CH + K_KIN_CH)))
            IF (.NOT.SOLID_PHASE_ONLY .AND. MDOT_CHAR_OX > TWENTY_EPSILON_EB .AND. &
                B1%AREA > TWENTY_EPSILON_EB .AND. ALLOCATED(M%M_DOT_PPP)) THEN
               IF (BC%IIG>=1 .AND. BC%IIG<=M%IBAR .AND. BC%JJG>=1 .AND. BC%JJG<=M%JBAR .AND. &
                   BC%KKG>=1 .AND. BC%KKG<=M%KBAR) THEN
                  IF (.NOT.M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%SOLID) THEN
                     RVC_CH = M%RDX(BC%IIG)*M%RRN(BC%IIG)*M%RDY(BC%JJG)*M%RDZ(BC%KKG)
                     IF (I_SMIX_O2_CH > 0 .AND. I_SMIX_CO2_CH > 0) THEN
                        RHO_Z_REM_CH = MAX(0._EB, B1%RHO_G * MAX(0._EB, M%ZZ(BC%IIG,BC%JJG,BC%KKG,I_SMIX_O2_CH)) + &
                                       MIN(0._EB, M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_O2_CH) * DT_STEP))
                        MDOT_CHAR_OX = MIN(MDOT_CHAR_OX, 0.15_EB * RHO_Z_REM_CH / &
                           MAX(TWENTY_EPSILON_EB, NU_O2_C_CH * B1%AREA * RVC_CH * DT_STEP))
                     ELSEIF (I_SMIX_AIR_CH > 0 .AND. I_SMIX_PROD_CH > 0 .AND. Y_O2_AIR_CH > 0.05_EB) THEN
                        RHO_Z_REM_CH = MAX(0._EB, B1%RHO_G * MAX(0._EB, M%ZZ(BC%IIG,BC%JJG,BC%KKG,I_SMIX_AIR_CH)) + &
                                       MIN(0._EB, M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_AIR_CH) * DT_STEP))
                        MDOT_CHAR_OX = MIN(MDOT_CHAR_OX, 0.15_EB * RHO_Z_REM_CH * Y_O2_AIR_CH / &
                           MAX(TWENTY_EPSILON_EB, NU_O2_C_CH * B1%AREA * RVC_CH * DT_STEP))
                     ENDIF
                  ENDIF
               ENDIF
            ENDIF
            B2%CHAR_MPUA_AVAIL = MAX(0._EB, B2%CHAR_MPUA_AVAIL - MDOT_CHAR_OX * DT_STEP)
            B2%Q_CHAR_OX       = MDOT_CHAR_OX * 28.5E6_EB
            Q_CHAR_BED         = 0.65_EB * B2%Q_CHAR_OX
         ELSE
            B2%Q_CHAR_OX = 0._EB
         ENDIF

         IF (DO_CHAR_OX .AND. B2%CHAR_MPUA_AVAIL > 1.E-5_EB) THEN
            C_DRY_SUB = SF%RHO_SUPP_SUB * SF%CP_SUPP_SUB * &
                        MIN(SF%THICK_SUPP_SUB, MAX(1.5E-3_EB, SQRT(4._EB*ALPHA_S*MAX(1._EB, T_NOW))))
            Q_FL_DRY  = 0._EB
            IF (T_NOW >= B1%T_IGN .AND. B2%SUPP_STATE /= SUPP_STATE_QUENCHED .AND. MDOT_FUEL_CH > 1.E-4_EB) THEN
               Q_FL_DRY = MIN(3.2E4_EB, 0.85_EB * (MDOT_FUEL_CH / MAX(0.15_EB, 1._EB - B2%WET_FRACTION)) * &
                              SF%L_GASIFICATION + 0.5_EB * SF%Q_CRIT_SUPP)
            ENDIF
            F_CAV_CH    = MERGE(0.25_EB, 1.0_EB, Q_FL_DRY <= TWENTY_EPSILON_EB)
            Q_CHAR_COOL = 2200._EB * (S_PORE_CH**2) * MAX(0._EB, B2%TMP_DRY_SUPP - T_BOIL_W)
            Q_DRY_NET   = MAX(B1%Q_RAD_IN, Q_FL_DRY) + Q_CHAR_BED - &
                          F_CAV_CH*B1%EMISSIVITY*SIGMA*(B2%TMP_DRY_SUPP**4 - MERGE(B1%TMP_G**4, 0._EB, F_CAV_CH < 0.99_EB)) + &
                          MERGE(0.35_EB, 1.0_EB, F_CAV_CH < 0.99_EB)*MAX(3._EB, B1%HEAT_TRANS_COEF)*(B1%TMP_G - B2%TMP_DRY_SUPP) - &
                          Q_CHAR_COOL
            B2%TMP_DRY_SUPP = MAX(B1%TMP_F, MIN(1200._EB, B2%TMP_DRY_SUPP + DT_STEP*Q_DRY_NET/MAX(200._EB, C_DRY_SUB)))
         ELSEIF (B2%WET_FRACTION <= 1.E-4_EB) THEN
            B2%TMP_DRY_SUPP = B1%TMP_F
         ELSEIF (B2%QUENCH_FRACTION < 0.999_EB) THEN
            C_DRY_SUB = SF%RHO_SUPP_SUB * SF%CP_SUPP_SUB * &
                        MIN(SF%THICK_SUPP_SUB, MAX(1.5E-3_EB, SQRT(4._EB*ALPHA_S*MAX(1._EB, T_NOW))))
            Q_DRY_NET = B1%Q_RAD_IN - B1%EMISSIVITY*SIGMA*B2%TMP_DRY_SUPP**4 + &
                        MAX(3._EB, B1%HEAT_TRANS_COEF)*(B1%TMP_G - B2%TMP_DRY_SUPP)
            B2%TMP_DRY_SUPP = MAX(B1%TMP_F, MIN(1200._EB, B2%TMP_DRY_SUPP + DT_STEP*Q_DRY_NET/MAX(200._EB, C_DRY_SUB)))
         ELSE
            B2%TMP_DRY_SUPP = B1%TMP_F
         ENDIF
         T_DRY_ZONE = B2%TMP_DRY_SUPP

         ! Yamanouchi (1968) Eq. (11) + series solid-skin conduction sub-grid quench-front progression f_q
         T_MFB_CELL = MAX(488.15_EB, MIN(558.15_EB, &
                      503.15_EB + 0.16_EB*MAX(0._EB,503.15_EB-B2%TMP_WATER_FILM)* &
                      (1580._EB/MAX(100._EB,SF%EFFUSIVITY_SOLID))**0.35_EB))
         IF (T_DRY_ZONE <= T_MFB_CELL) THEN
            IF (H_FILM > 1.E-7_EB .OR. B2%M_PORE_WATER > 1.E-4_EB .OR. B2%MDOT_W_IMP > 1.E-4_EB) THEN
               B2%QUENCH_FRACTION = 1._EB
            ELSE
               B2%QUENCH_FRACTION = 0._EB
            ENDIF
         ELSEIF (H_FILM > 1.E-7_EB .OR. B2%M_PORE_WATER > 1.E-4_EB .OR. B2%MDOT_W_IMP > 1.E-4_EB) THEN
            SELECT CASE(BC%IOR)
               CASE(1,-1,2,-2) ; CELL_SPAN = M%DZ(MAX(1,MIN(M%KBAR,BC%KKG)))
               CASE(3)         ; CELL_SPAN = MERGE(MIN(SQRT(MAX(1.E-4_EB, B1%AREA)), 0.025_EB), &
                                                   SQRT(MAX(1.E-4_EB, B1%AREA)), B2%MDOT_W_DIRECT > 1.E-4_EB)
               CASE DEFAULT    ; CELL_SPAN = SQRT(MAX(1.E-4_EB, B1%AREA))
            END SELECT
            ! Active Fourier rewetting skin thickness: full thickness for thin metals, surface thermal skin for low-k solids
            DELTA_EFF  = MIN(SF%THICK_SUPP_SUB, MAX(3.5E-4_EB, 2._EB*SQRT(0.5_EB*ALPHA_S)))
            THETA_STAR = MAX(0.05_EB, (T_DRY_ZONE - T_MFB_CELL) / MAX(10._EB, T_MFB_CELL - T_BOIL_W))
            IF (SF%WALL_WATER_MODEL == WALL_WATER_EULERIAN .AND. IW <= NW_TOT) THEN
               GAMMA_FRONT_LOC = MAX(B2%MDOT_W_IMP*CELL_SPAN, (M_ADD_SAVE(IW) + DM_IN_TOT(IW))*CELL_SPAN / DT_STEP)
            ELSE
               GAMMA_FRONT_LOC = MAX(B2%GAMMA_FILM, B2%MDOT_W_IMP*CELL_SPAN)
            ENDIF
            H_SP_FLUID = 4.90E5_EB * (MAX(5.E-3_EB, GAMMA_FRONT_LOC) / 0.10_EB)**TWTH
            H_SP_EFF   = 1._EB / (1._EB/H_SP_FLUID + DELTA_EFF / MAX(1.E-2_EB, 340._EB*SF%K_SUPP_SUB))
            BI_Q       = H_SP_EFF * DELTA_EFF / MAX(0.01_EB, SF%K_SUPP_SUB)
            PE_Q       = SQRT(MAX(1.E-6_EB, BI_Q)) / SQRT(THETA_STAR * (1._EB + 1.50_EB*THETA_STAR))
            V_QUENCH   = ALPHA_S * PE_Q / MAX(1.E-4_EB, DELTA_EFF)
            IF (ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) V_QUENCH = B2%PHI_CCFL * V_QUENCH
            DF_Q_MAX   = ((B2%M_WATER_FILM + MPUA_LAGR + B2%M_PORE_WATER + B2%MDOT_W_IMP*DT_STEP)*H_V_W) / &
                         MAX(1.E2_EB, SF%RHO_SUPP_SUB*SF%CP_SUPP_SUB*DELTA_EFF*MAX(10._EB, T_DRY_ZONE - T_BOIL_W))
            B2%QUENCH_FRACTION = MIN(1._EB, B2%QUENCH_FRACTION + MIN(DF_Q_MAX, V_QUENCH*DT_STEP/CELL_SPAN))
         ELSE
            ! Dry superheated recovery if water dries out before full quench
            B2%QUENCH_FRACTION = MAX(0._EB, B2%QUENCH_FRACTION - DT_STEP / 5.0_EB)
         ENDIF

         B2%WET_FRACTION = MAX(0._EB, MIN(1._EB, B2%QUENCH_FRACTION * F_RIV_LOC * SF%ASSEMBLY_PENETRATION))
         IF (SF%WATER_FILM_NIR_TRANSMISSION .AND. H_FILM > 5.E-7_EB .AND. B2%WET_FRACTION > 1.E-3_EB) THEN
            B2%TAU_FILM_NIR = (1._EB - B2%WET_FRACTION) + B2%WET_FRACTION * 0.935_EB * &
                              (0.14_EB*EXP(-420._EB*H_FILM/0.78_EB) + 0.22_EB*EXP(-2400._EB*H_FILM/0.78_EB) + &
                               0.64_EB*EXP(-45000._EB*H_FILM/0.78_EB))
         ELSE
            B2%TAU_FILM_NIR = 1._EB
         ENDIF

         ! Evaluate glowing-char pore-moisture dry-out evaporation when free film is absent
         M_DRYOUT_P    = 0._EB
         Q_DRYOUT_USED = 0._EB
         Q_CHAR_SOLID  = Q_CHAR_BED
         IF (Q_CHAR_BED > TWENTY_EPSILON_EB .AND. B2%M_WATER_FILM < 1.E-4_EB .AND. B2%M_PORE_WATER > 0._EB) THEN
            F_DRYOUT_CH   = MIN(0.75_EB, MAX(0.15_EB, S_PORE_CH / 0.25_EB))
            DH_EVAP_CH    = 4184._EB*MAX(0._EB, T_BOIL_W - B2%TMP_WATER_FILM) + H_V_W
            M_DRYOUT_P    = MIN(B2%M_PORE_WATER, F_DRYOUT_CH * Q_CHAR_BED * DT_STEP / MAX(1.E5_EB, DH_EVAP_CH))
            B2%M_PORE_WATER = MAX(0._EB, B2%M_PORE_WATER - M_DRYOUT_P)
            Q_DRYOUT_USED = M_DRYOUT_P * DH_EVAP_CH / MAX(1.E-6_EB, DT_STEP)
            Q_CHAR_SOLID  = MAX(0._EB, Q_CHAR_BED - Q_DRYOUT_USED)
         ENDIF

         ! Fallback 2-node thermal substrate evolution for MATL-less prescribed-HRRPUA/MLRPUA surfaces
         IF (SF%THERMAL_BC_INDEX /= THERMALLY_THICK .AND. SF%ALLOW_SURFACE_PARTICLES .AND. &
             (SF%HRRPUA>TWENTY_EPSILON_EB .OR. SF%MLRPUA>TWENTY_EPSILON_EB)) THEN
            C_NODE_SUB  = 0.5_EB * SF%RHO_SUPP_SUB * SF%CP_SUPP_SUB * SF%THICK_SUPP_SUB
            TMP_F_OLD   = B1%TMP_F
            H_W_SUB     = 0._EB
            T_SINK_SUB  = B2%TMP_WATER_FILM
            DH_EVAP_SUB = 4184._EB*MAX(0._EB, T_BOIL_W - B2%TMP_WATER_FILM) + H_V_W
            M_W_TOT_SUB = B2%M_WATER_FILM + B2%M_PORE_WATER + B2%M_POOL_WATER
            SUB_NIR_BLK: BLOCK
               REAL(EB) :: Q_SW_SUB,Q_RAD_ABS_SUB,Q_AVAIL_SUB,F_FILM_BOIL,H_PORE_SUB,H_PORE_STEFAN,F_RAD_CH,&
                           K_COND_SUB,HTC_EFF_SUB,HTC_IMP_SUB,H_RAD_SUB,C_DT_SUB,A22_SUB,A11_EFF,&
                           DT1_SUB,DT2_SUB,Q_FL_ADD
               Q_AVAIL_SUB   = M_W_TOT_SUB * DH_EVAP_SUB / MAX(1.E-4_EB, DT_STEP)
               Q_SW_SUB      = MAX(0._EB, B1%Q_RAD_IN - B1%EMISSIVITY*SIGMA*(MAX(TMPA, B1%TMP_G))**4)
               Q_RAD_ABS_SUB = 0._EB
               IF (SF%WATER_FILM_NIR_TRANSMISSION .AND. B2%M_WATER_FILM > 5.E-4_EB .AND. B2%WET_FRACTION > 1.E-3_EB) THEN
                  Q_RAD_ABS_SUB = MIN(Q_AVAIL_SUB, (1._EB - B2%TAU_FILM_NIR) * Q_SW_SUB)
               ENDIF
               IF (M_W_TOT_SUB > 1.E-5_EB) THEN
                  F_FILM_BOIL = MIN(1._EB, (B2%M_WATER_FILM + B2%M_POOL_WATER) / 2.0E-2_EB)
                  H_PORE_SUB  = MIN(350._EB, 2._EB * SF%K_SUPP_SUB / MAX(5.E-4_EB, SF%PORE_SORPTION_DEPTH))
                  IF (TMP_F_OLD > T_BOIL_W) THEN
                     T_SINK_SUB = T_BOIL_W
                     H_W_SUB    = B2%WET_FRACTION * (F_FILM_BOIL*3000._EB + (1._EB - F_FILM_BOIL)*H_PORE_SUB) + &
                                  MAX(0._EB, F_RIV_LOC - B2%WET_FRACTION) * &
                                  (F_FILM_BOIL*180._EB + (1._EB - F_FILM_BOIL)*0.5_EB*H_PORE_SUB)
                     IF (B2%M_WATER_FILM < 1.E-4_EB .AND. B2%MDOT_W_IMP < 1.E-4_EB .AND. &
                         B2%M_PORE_WATER > 1.E-5_EB .AND. TMP_F_OLD > T_BOIL_W + 5._EB) THEN
                        H_PORE_STEFAN = MIN(350._EB, SF%K_SUPP_SUB / &
                                            MAX(5.E-4_EB, SF%PORE_SORPTION_DEPTH*(1._EB - 0.75_EB*S_PORE_CH)))
                        H_W_SUB = MAX(H_W_SUB, H_PORE_STEFAN)
                     ENDIF
                  ELSEIF (TMP_F_OLD > B2%TMP_WATER_FILM + 2._EB) THEN
                     H_W_SUB = F_RIV_LOC * (F_FILM_BOIL*350._EB + (1._EB - F_FILM_BOIL)*H_PORE_SUB)
                  ENDIF
                  IF (TMP_F_OLD <= T_BOIL_W) THEN
                     H_W_SUB = MIN(H_W_SUB, MAX(0._EB, MIN(Q_AVAIL_SUB - Q_RAD_ABS_SUB, &
                               M_W_TOT_SUB * 4184._EB * MAX(0._EB, TMP_F_OLD - T_SINK_SUB) / MAX(1.E-4_EB, DT_STEP))) / &
                               MAX(1._EB, TMP_F_OLD - T_SINK_SUB))
                  ELSE
                     H_W_SUB = MIN(H_W_SUB, MAX(0._EB, Q_AVAIL_SUB - Q_RAD_ABS_SUB) / &
                               MAX(1._EB, TMP_F_OLD - T_SINK_SUB))
                  ENDIF
               ENDIF
               K_COND_SUB  = 2._EB*SF%K_SUPP_SUB / MAX(5.E-4_EB, SF%THICK_SUPP_SUB)
               Q_COND_SUB  = K_COND_SUB * (TMP_F_OLD - B2%TMP_SUB_SUPP)
               F_RAD_CH    = MERGE(0.38_EB, 1.0_EB, Q_CHAR_SOLID > 500._EB .AND. B2%SUPP_STATE == SUPP_STATE_QUENCHED)
               HTC_EFF_SUB = MERGE(0.50_EB, 1.0_EB, F_RAD_CH < 0.99_EB)*MAX(5._EB, B1%HEAT_TRANS_COEF)
               Q_INC_RES   = MAX(0._EB, B1%Q_RAD_IN - Q_RAD_ABS_SUB) + HTC_EFF_SUB*(B1%TMP_G - TMP_F_OLD)
               Q_NET_SUB   = Q_INC_RES + Q_CHAR_SOLID - &
                             F_RAD_CH*B1%EMISSIVITY*SIGMA*(TMP_F_OLD**4 - MERGE(B1%TMP_G**4, 0._EB, F_RAD_CH < 0.99_EB)) - &
                             H_W_SUB*MAX(0._EB, TMP_F_OLD - T_SINK_SUB) - CPUA_LAGR - Q_COND_SUB
               MDOT_SUB_ACT = MDOT_FUEL_CH
               Q_FL_ADD = 0._EB
               IF (T_NOW >= B1%T_IGN .AND. B2%SUPP_STATE /= SUPP_STATE_QUENCHED .AND. MDOT_SUB_ACT > 1.E-5_EB) THEN
                  ! Continuous sub-grid boundary-layer flame feedback deficit (Quintiere/Orloff-de Ris) on active burning fuel
                  Q_FL_MIN  = (1._EB - B2%WET_FRACTION) * MIN(1._EB, MDOT_SUB_ACT / 2.E-3_EB) * &
                              MIN(3.0E4_EB, 0.85_EB * MDOT_SUB_ACT * SF%L_GASIFICATION + 0.5_EB * SF%Q_CRIT_SUPP)
                  Q_FL_ADD  = MAX(0._EB, Q_FL_MIN - MAX(0._EB, Q_INC_RES))
                  Q_NET_SUB = Q_NET_SUB + Q_FL_ADD
               ENDIF
               ! Unconditionally stable 2x2 Schur-complement Backward Euler step for front/substrate thermal nodes
               C_DT_SUB    = MAX(100._EB, C_NODE_SUB) / MAX(1.E-6_EB, DT_STEP)
               HTC_IMP_SUB = MERGE(0._EB, HTC_EFF_SUB, Q_FL_ADD > TWENTY_EPSILON_EB)
               H_RAD_SUB   = 4._EB * F_RAD_CH * B1%EMISSIVITY * SIGMA * TMP_F_OLD**3
               A22_SUB     = C_DT_SUB + K_COND_SUB
               A11_EFF     = C_DT_SUB + H_W_SUB + HTC_IMP_SUB + H_RAD_SUB + K_COND_SUB*C_DT_SUB/A22_SUB
               DT1_SUB     = (Q_NET_SUB + (K_COND_SUB/A22_SUB)*Q_COND_SUB) / MAX(1.E-6_EB, A11_EFF)
               DT2_SUB     = (Q_COND_SUB + K_COND_SUB*DT1_SUB) / A22_SUB
               B1%TMP_F        = MAX(TMPMIN, MIN(1200._EB, TMP_F_OLD + DT1_SUB))
               B2%TMP_SUB_SUPP = MAX(TMPMIN, MIN(1200._EB, B2%TMP_SUB_SUPP + DT2_SUB))
               B2%Q_WATER_FILM = MIN(Q_AVAIL_SUB, Q_RAD_ABS_SUB + H_W_SUB * MAX(0._EB, B1%TMP_F - T_SINK_SUB))
            END BLOCK SUB_NIR_BLK
            IF (B1%T_IGN > T_NOW .AND. SF%TMP_IGN < 50000._EB .AND. B1%TMP_F >= SF%TMP_IGN .AND. B2%WET_FRACTION < 0.90_EB) THEN
               B1%T_IGN = T_NOW
            ENDIF
            M_EVAP_ACTUAL = 0._EB
            IF (B2%Q_WATER_FILM > TWENTY_EPSILON_EB) THEN
               IF (TMP_F_OLD > T_BOIL_W - 0.5_EB) THEN
                  M_EVAP_SUB = B2%Q_WATER_FILM * DT_STEP / DH_EVAP_SUB
               ELSE
                  DT_W_SENS         = MIN(T_BOIL_W - B2%TMP_WATER_FILM, &
                                          B2%Q_WATER_FILM * DT_STEP / &
                                          MAX(TWENTY_EPSILON_EB, 4184._EB*MAX(1.E-6_EB, M_W_TOT_SUB)))
                  B2%TMP_WATER_FILM = MIN(T_BOIL_W, B2%TMP_WATER_FILM + DT_W_SENS)
                  M_EVAP_SUB        = MAX(0._EB, B2%Q_WATER_FILM*DT_STEP - &
                                          4184._EB*MAX(0._EB, M_W_TOT_SUB)*DT_W_SENS) / H_V_W
               ENDIF
               M_EVAP_ACTUAL = MIN(M_EVAP_SUB, B2%M_WATER_FILM + B2%M_PORE_WATER)
               IF (B2%M_WATER_FILM >= M_EVAP_ACTUAL) THEN
                  B2%M_WATER_FILM = B2%M_WATER_FILM - M_EVAP_ACTUAL
               ELSE
                  B2%M_PORE_WATER = MAX(0._EB, B2%M_PORE_WATER - (M_EVAP_ACTUAL - B2%M_WATER_FILM))
                  B2%M_WATER_FILM = 0._EB
               ENDIF
            ENDIF
            M_EVAP_ACTUAL = M_EVAP_ACTUAL + M_DRYOUT_P
         ELSE
            B2%Q_WATER_FILM = MERGE(B2%Q_WFILM_1D, 0._EB, SF%THERMAL_BC_INDEX == THERMALLY_THICK)
            M_EVAP_ACTUAL   = M_DRYOUT_P
         ENDIF

         IF (.NOT.SOLID_PHASE_ONLY .AND. ALLOCATED(M%D_SOURCE) .AND. &
             ((M_EVAP_ACTUAL > TWENTY_EPSILON_EB .AND. I_WATER > 0 .AND. ALLOCATED(M%M_DOT_PPP)) .OR. &
              B2%Q_CHAR_OX > TWENTY_EPSILON_EB)) THEN
            IF (BC%IIG>=1 .AND. BC%IIG<=M%IBAR .AND. BC%JJG>=1 .AND. BC%JJG<=M%JBAR .AND. &
                BC%KKG>=1 .AND. BC%KKG<=M%KBAR) THEN
               IF (.NOT.M%CELL(M%CELL_INDEX(BC%IIG,BC%JJG,BC%KKG))%SOLID) THEN
                  RVC_SUB   = M%RDX(BC%IIG)*M%RRN(BC%IIG)*M%RDY(BC%JJG)*M%RDZ(BC%KKG)
                  ITMP_GSUB = MIN(I_MAX_TEMP, MAX(1, NINT(B1%TMP_G)))
                  CP_G_SUB  = MAX(500._EB, DOT_PRODUCT(CP_Z_T(1:N_TRACKED_SPECIES,ITMP_GSUB), &
                                                       B1%ZZ_G(1:N_TRACKED_SPECIES)))
                  AREA_F_SUB = B1%AREA
                  IF (TWO_D)       AREA_F_SUB = AREA_F_SUB / M%DY(BC%JJG)
                  IF (CYLINDRICAL) AREA_F_SUB = AREA_F_SUB * 2._EB * PI
                  IF (M_EVAP_ACTUAL > TWENTY_EPSILON_EB .AND. I_WATER > 0 .AND. ALLOCATED(M%M_DOT_PPP)) THEN
                     MW_RAT_SUB = SPECIES_MIXTURE(I_WATER)%RCON / MAX(TWENTY_EPSILON_EB, M%RSUM(BC%IIG,BC%JJG,BC%KKG))
                     M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_WATER) = M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_WATER) + &
                                                                 M_EVAP_ACTUAL*B1%AREA*RVC_SUB / DT_STEP
                     M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) = M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) + &
                        (M_EVAP_ACTUAL*B1%AREA*RVC_SUB/DT_STEP) * (MW_RAT_SUB/MAX(0.05_EB,B1%RHO_G) + &
                        1900._EB*(T_BOIL_W - B1%TMP_G)/MAX(1.E3_EB, CP_G_SUB*B1%TMP_G*B1%RHO_G))
                     IF (CORRECTOR .AND. .NOT.INITIALIZATION_PHASE) THEN
                        ITMP_BSUB = MIN(I_MAX_TEMP-1, MAX(0, INT(T_BOIL_W)))
                        HS_BSUB   = H_SENS_Z_T(I_WATER,ITMP_BSUB) + (T_BOIL_W - REAL(ITMP_BSUB,EB)) * &
                                    (H_SENS_Z_T(I_WATER,ITMP_BSUB+1) - H_SENS_Z_T(I_WATER,ITMP_BSUB))
                        M_DOT(I_WATER) = M_DOT(I_WATER) + M_EVAP_ACTUAL * AREA_F_SUB / DT_STEP
                        Q_DOT(4)       = Q_DOT(4)       + (M_EVAP_ACTUAL * AREA_F_SUB / DT_STEP) * HS_BSUB
                     ENDIF
                  ENDIF
                  IF (B2%Q_CHAR_OX > TWENTY_EPSILON_EB) THEN
                     IF (ALLOCATED(M%M_DOT_PPP) .AND. MDOT_CHAR_OX > TWENTY_EPSILON_EB) THEN
                        IF (I_SMIX_O2_CH > 0 .AND. I_SMIX_CO2_CH > 0) THEN
                           ! Exact elemental C & O conservation for C(s) + O2(g) -> CO2(g)
                           DM_O2_CH  = -NU_O2_C_CH * MDOT_CHAR_OX * B1%AREA * RVC_SUB
                           DM_CO2_CH =  (1._EB + NU_O2_C_CH) * MDOT_CHAR_OX * B1%AREA * RVC_SUB
                           M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_O2_CH) = &
                              M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_O2_CH) + DM_O2_CH
                           M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_CO2_CH) = &
                              M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_CO2_CH) + DM_CO2_CH
                           M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) = M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) + &
                              (DM_O2_CH*SPECIES_MIXTURE(I_SMIX_O2_CH)%RCON + &
                               DM_CO2_CH*SPECIES_MIXTURE(I_SMIX_CO2_CH)%RCON) / &
                              (MAX(TWENTY_EPSILON_EB, M%RSUM(BC%IIG,BC%JJG,BC%KKG)) * MAX(0.05_EB, B1%RHO_G))
                           IF (CORRECTOR .AND. .NOT.INITIALIZATION_PHASE) THEN
                              ITMP_GCH  = MIN(I_MAX_TEMP-1, MAX(0, INT(B1%TMP_G)))
                              DTMP_GCH  = MAX(0._EB, MIN(1._EB, B1%TMP_G - REAL(ITMP_GCH,EB)))
                              HS_O2_CH  = H_SENS_Z_T(I_SMIX_O2_CH,ITMP_GCH) + &
                                          DTMP_GCH*(H_SENS_Z_T(I_SMIX_O2_CH,ITMP_GCH+1) - H_SENS_Z_T(I_SMIX_O2_CH,ITMP_GCH))
                              HS_CO2_CH = H_SENS_Z_T(I_SMIX_CO2_CH,ITMP_GCH) + &
                                          DTMP_GCH*(H_SENS_Z_T(I_SMIX_CO2_CH,ITMP_GCH+1) - H_SENS_Z_T(I_SMIX_CO2_CH,ITMP_GCH))
                              M_DOT(I_SMIX_O2_CH)  = M_DOT(I_SMIX_O2_CH)  - NU_O2_C_CH * MDOT_CHAR_OX * AREA_F_SUB
                              M_DOT(I_SMIX_CO2_CH) = M_DOT(I_SMIX_CO2_CH) + (1._EB + NU_O2_C_CH) * MDOT_CHAR_OX * AREA_F_SUB
                              Q_DOT(4) = Q_DOT(4) + (-NU_O2_C_CH*HS_O2_CH + (1._EB + NU_O2_C_CH)*HS_CO2_CH) * &
                                         MDOT_CHAR_OX * AREA_F_SUB
                           ENDIF
                        ELSEIF (I_SMIX_AIR_CH > 0 .AND. I_SMIX_PROD_CH > 0 .AND. Y_O2_AIR_CH > 0.05_EB) THEN
                           ! Simple-chemistry fallback: conserve total mass & O2 depletion via AIR -> PRODUCTS
                           DM_O2_CH  = -(NU_O2_C_CH / Y_O2_AIR_CH) * MDOT_CHAR_OX * B1%AREA * RVC_SUB
                           DM_CO2_CH =  (NU_O2_C_CH / Y_O2_AIR_CH + 1._EB) * MDOT_CHAR_OX * B1%AREA * RVC_SUB
                           M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_AIR_CH) = &
                              M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_AIR_CH) + DM_O2_CH
                           M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_PROD_CH) = &
                              M%M_DOT_PPP(BC%IIG,BC%JJG,BC%KKG,I_SMIX_PROD_CH) + DM_CO2_CH
                           M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) = M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) + &
                              (DM_O2_CH*SPECIES_MIXTURE(I_SMIX_AIR_CH)%RCON + &
                               DM_CO2_CH*SPECIES_MIXTURE(I_SMIX_PROD_CH)%RCON) / &
                              (MAX(TWENTY_EPSILON_EB, M%RSUM(BC%IIG,BC%JJG,BC%KKG)) * MAX(0.05_EB, B1%RHO_G))
                           IF (CORRECTOR .AND. .NOT.INITIALIZATION_PHASE) THEN
                              ITMP_GCH  = MIN(I_MAX_TEMP-1, MAX(0, INT(B1%TMP_G)))
                              DTMP_GCH  = MAX(0._EB, MIN(1._EB, B1%TMP_G - REAL(ITMP_GCH,EB)))
                              HS_O2_CH  = H_SENS_Z_T(I_SMIX_AIR_CH,ITMP_GCH) + &
                                          DTMP_GCH*(H_SENS_Z_T(I_SMIX_AIR_CH,ITMP_GCH+1) - H_SENS_Z_T(I_SMIX_AIR_CH,ITMP_GCH))
                              HS_CO2_CH = H_SENS_Z_T(I_SMIX_PROD_CH,ITMP_GCH) + &
                                          DTMP_GCH*(H_SENS_Z_T(I_SMIX_PROD_CH,ITMP_GCH+1) - H_SENS_Z_T(I_SMIX_PROD_CH,ITMP_GCH))
                              M_DOT(I_SMIX_AIR_CH)  = M_DOT(I_SMIX_AIR_CH) - &
                                 (NU_O2_C_CH / Y_O2_AIR_CH) * MDOT_CHAR_OX * AREA_F_SUB
                              M_DOT(I_SMIX_PROD_CH) = M_DOT(I_SMIX_PROD_CH) + &
                                 (NU_O2_C_CH / Y_O2_AIR_CH + 1._EB) * MDOT_CHAR_OX * AREA_F_SUB
                              Q_DOT(4) = Q_DOT(4) + (-(NU_O2_C_CH / Y_O2_AIR_CH)*HS_O2_CH + &
                                         (NU_O2_C_CH / Y_O2_AIR_CH + 1._EB)*HS_CO2_CH) * &
                                         MDOT_CHAR_OX * AREA_F_SUB
                           ENDIF
                        ENDIF
                     ENDIF
                     M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) = M%D_SOURCE(BC%IIG,BC%JJG,BC%KKG) + &
                        0.35_EB * B2%Q_CHAR_OX * B1%AREA * RVC_SUB / MAX(1.E3_EB, CP_G_SUB * B1%TMP_G * B1%RHO_G)
                     IF (CORRECTOR .AND. .NOT.INITIALIZATION_PHASE) THEN
                        Q_DOT(3) = Q_DOT(3) + 0.35_EB * B2%Q_CHAR_OX * AREA_F_SUB
                     ENDIF
                  ENDIF
               ENDIF
            ENDIF
         ENDIF
      END BLOCK CHAR_OX_DRY_BLK

      ! Compute wet-film effective emissivity and 4th-power radiometric LWIR brightness temperature
      EPS_S = MAX(0.05_EB, SF%EMISSIVITY)
      B1%EMISSIVITY = B2%WET_FRACTION*EPS_W + (1._EB - B2%WET_FRACTION)*SF%EMISSIVITY
      IF (B2%QUENCH_FRACTION > 0.01_EB .AND. (T_DRY_ZONE > T_BOIL_W + 10._EB .OR. B1%TMP_F > T_BOIL_W - 5._EB)) THEN
         T_WET_IR = MIN(T_BOIL_W, MAX(B2%TMP_WATER_FILM, T_BOIL_W - 2._EB))
      ELSE
         T_WET_IR = MIN(T_BOIL_W, MAX(B2%TMP_WATER_FILM, MIN(B1%TMP_F, T_BOIL_W)))
      ENDIF
      T_DRY_IR = T_DRY_ZONE
      B2%TMP_IR_EFF = ((B2%WET_FRACTION*EPS_W*T_WET_IR**4 + (1._EB - B2%WET_FRACTION)*EPS_S*T_DRY_IR**4) / &
                       MAX(0.05_EB, B2%WET_FRACTION*EPS_W + (1._EB - B2%WET_FRACTION)*EPS_S))**0.25_EB
   ELSE
      B1%EMISSIVITY = SF%EMISSIVITY
      B2%TMP_IR_EFF = B1%TMP_F
   ENDIF

   ! Diagnostic SUPPRESSION STATE update for 1D MATL, liquid pools, and S-Pyro surfaces
   IS_HRRPUA_MANAGED = (SF%ALLOW_SURFACE_PARTICLES .AND. &
                        (SF%HRRPUA>TWENTY_EPSILON_EB .OR. SF%MLRPUA>TWENTY_EPSILON_EB) .AND. &
                        SF%N_QDOTPP_REF==0 .AND. (SF%HRRPUA_SUPP_MODEL/=HRRPUA_SUPP_LEGACY .OR. SF%E_COEFFICIENT>0._EB))
   IF (.NOT.IS_HRRPUA_MANAGED) THEN
      MDOT_FUEL_ACT = 0._EB
      IF (ALLOCATED(B1%M_DOT_G_PP_ACTUAL)) THEN
         DO NS_F=1,N_TRACKED_SPECIES
            IF (NS_F == I_WATER) CYCLE
            MDOT_FUEL_ACT = MDOT_FUEL_ACT + MAX(0._EB, B1%M_DOT_G_PP_ACTUAL(NS_F))
         ENDDO
      ENDIF
      HAS_WATER_LOC = (B2%M_WATER_FILM + B2%M_PORE_WATER + B2%M_POOL_WATER + MPUA_LAGR > 1.E-4_EB .OR. &
                       B2%MDOT_W_IMP > 1.E-4_EB .OR. B2%WET_FRACTION > 0.02_EB)
      IF (SF%MATERIAL_CLASS == MATL_CLASS_INERT_SOLID .AND. SF%N_QDOTPP_REF == 0 .AND. MDOT_FUEL_ACT <= 1.E-5_EB) THEN
         IF (B2%SUPP_STATE <= SUPP_STATE_PREWETTED) &
            B2%SUPP_STATE = MERGE(SUPP_STATE_PREWETTED, SUPP_STATE_DRY_UNIGNITED, HAS_WATER_LOC)
      ELSEIF (B2%SUPP_STATE <= SUPP_STATE_PREWETTED .AND. MDOT_FUEL_ACT <= 1.E-5_EB) THEN
         B2%SUPP_STATE = MERGE(SUPP_STATE_PREWETTED, SUPP_STATE_DRY_UNIGNITED, HAS_WATER_LOC)
      ELSEIF (MDOT_FUEL_ACT > 1.E-5_EB) THEN
         IF (HAS_WATER_LOC .AND. (B2%WET_FRACTION >= 0.05_EB .OR. B2%M_POOL_WATER > 1.E-3_EB .OR. &
             B2%Q_WATER_FILM + CPUA_LAGR > 500._EB)) THEN
            B2%SUPP_STATE = SUPP_STATE_PARTIAL_QUENCH
         ELSEIF (B2%SUPP_STATE == SUPP_STATE_QUENCHED .OR. B2%SUPP_STATE == SUPP_STATE_REGROWTH) THEN
            B2%SUPP_STATE = SUPP_STATE_REGROWTH
         ELSE
            B2%SUPP_STATE = SUPP_STATE_BURNING
         ENDIF
      ELSEIF (B2%SUPP_STATE >= SUPP_STATE_BURNING) THEN
         IF (HAS_WATER_LOC .OR. B2%SUPP_STATE == SUPP_STATE_PARTIAL_QUENCH .OR. B2%SUPP_STATE == SUPP_STATE_QUENCHED) THEN
            B2%SUPP_STATE = SUPP_STATE_QUENCHED
         ENDIF
      ENDIF
   ENDIF
ENDDO

END SUBROUTINE UWW_PASS3_QUENCH_AND_CHAR


!> \brief Single-mesh unified water suppression update: 2-D Eulerian wall-film transport,
!> capillary pore sorption, Dua-Tien/Yamanouchi sub-grid quench-front progression, Hartley-Murgatroyd rivulet
!> coverage, fallback 2-node thermal substrate, and 4th-power radiometric LWIR brightness temperature.

SUBROUTINE UPDATE_UNIFIED_WALL_WATER(T_NOW,DT_STEP,NM)

REAL(EB), INTENT(IN) :: T_NOW,DT_STEP
INTEGER,  INTENT(IN) :: NM
INTEGER :: NW_TOT,NCF_TOT,ISUB_F,N_SUB_FILM,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH,I_SMIX_PROD_CH
REAL(EB) :: RHO_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,SIGMA_W,EPS_W,ALPHA_IMP,ALPHA_IMP_H,&
            Y_O2_AIR_CH,NU_O2_C_CH,DS_MIN_MESH,DT_FILM
TYPE(UWW_SEAM_TYPE) :: DUMMY_SEAMS(1)
TYPE(UWW_SEAM_BUF_TYPE) :: DUMMY_RECV(1),DUMMY_SEND(1)
TYPE(MESH_TYPE), POINTER :: M

IF (DT_STEP <= TWENTY_EPSILON_EB) RETURN
M       => MESHES(NM)
NW_TOT  = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
NCF_TOT = M%N_INTERNAL_CFACE_CELLS
IF (NW_TOT <= 0 .AND. NCF_TOT <= 0) RETURN

CALL UWW_INIT_CONSTANTS(DT_STEP,RHO_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,SIGMA_W,EPS_W, &
                        ALPHA_IMP,ALPHA_IMP_H,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH, &
                        I_SMIX_PROD_CH,Y_O2_AIR_CH,NU_O2_C_CH)
CALL UWW_ENSURE_SCRATCH(NM,NW_TOT)

IF (NW_TOT > 0) THEN
   CALL UWW_PASS1_INGEST_AND_WICK(DT_STEP,NM,RHO_W,T_BOIL_W,G_DOWN_Z)
   DS_MIN_MESH = MAX(5.E-3_EB, MIN(MINVAL(M%DX(1:M%IBAR)), MINVAL(M%DY(1:M%JBAR)), MINVAL(M%DZ(1:M%KBAR))))
   N_SUB_FILM  = MAX(1, MIN(16, CEILING(DT_STEP / (0.35_EB * DS_MIN_MESH))))
   DT_FILM     = DT_STEP / REAL(N_SUB_FILM, EB)
   DO ISUB_F=1,N_SUB_FILM
      CALL UWW_PASS2_SUBSTEP_MESH(T_NOW,DT_FILM,ISUB_F,N_SUB_FILM,NM,RHO_W,SIGMA_W,GRAV_MAG,G_DOWN_Z, &
                                  .FALSE.,0,DUMMY_SEAMS,DUMMY_RECV,DUMMY_SEND)
      CALL UWW_PASS2_APPLY_DELTAS(NM,T_BOIL_W)
   ENDDO
ENDIF

CALL UWW_PASS3_QUENCH_AND_CHAR(T_NOW,DT_STEP,NM,RHO_W,SIGMA_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,EPS_W, &
                               ALPHA_IMP,ALPHA_IMP_H,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH, &
                               I_SMIX_PROD_CH,Y_O2_AIR_CH,NU_O2_C_CH)

END SUBROUTINE UPDATE_UNIFIED_WALL_WATER


!> \brief Collective multi-mesh / multi-rank MPI unified water suppression update with exact
!> conservative cross-rank 2-D horizontal EULERIAN_FILM mass and enthalpy exchange across vertical seams.

SUBROUTINE UPDATE_ALL_MESHES_WALL_WATER(T_NOW,DT_STEP)

USE MPI_F08
REAL(EB), INTENT(IN) :: T_NOW,DT_STEP
REAL(EB), PARAMETER :: PLANE_TOL = 1.E-4_EB
REAL(EB), PARAMETER :: OVLP_TOL  = 1.E-5_EB
INTEGER,  PARAMETER :: TAG_BASE_STATE = 10000
INTEGER,  PARAMETER :: TAG_BASE_FLUX  = 20000
INTEGER :: NM,NOM,NW_TOT,ISUB_F,N_SUB_LOC,N_SUB_FILM,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH,I_SMIX_PROD_CH,&
           N_SEAMS,IS,I_SEAM_B,J_SEAM_B,K_B,T_B,IC_B,IW_FL,IERR,N_REQ,TAG_LOC,N_EL,IOR_A,NM_A,NM_B
REAL(EB) :: RHO_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,SIGMA_W,EPS_W,ALPHA_IMP,ALPHA_IMP_H,&
            Y_O2_AIR_CH,NU_O2_C_CH,DS_MIN_MESH,DT_FILM,M_RCV,H_RCV,AREA_R
TYPE(UWW_SEAM_TYPE), ALLOCATABLE :: SEAM_LIST(:)
TYPE(UWW_SEAM_BUF_TYPE), ALLOCATABLE :: STATE_SEND(:),STATE_RECV(:),FLUX_SEND(:),FLUX_RECV(:)
TYPE(MPI_REQUEST), ALLOCATABLE :: REQ_ARR(:)
TYPE(MESH_TYPE), POINTER :: M,M_A,M_B
TYPE(WALL_TYPE), POINTER :: WC_R
TYPE(SURFACE_TYPE), POINTER :: SF_R
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1_R
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2_R

IF (DT_STEP <= TWENTY_EPSILON_EB) RETURN

IF (NMESHES <= 1) THEN
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL UPDATE_UNIFIED_WALL_WATER(T_NOW,DT_STEP,NM)
   ENDDO
   RETURN
ENDIF

CALL UWW_INIT_CONSTANTS(DT_STEP,RHO_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,SIGMA_W,EPS_W, &
                        ALPHA_IMP,ALPHA_IMP_H,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH, &
                        I_SMIX_PROD_CH,Y_O2_AIR_CH,NU_O2_C_CH)

! Stage 1: Local scratch initialization, Pass 1 droplet ingestion + CCFL + pore sorption, and Pass 1b carton wicking
N_SUB_LOC = 1
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   M      => MESHES(NM)
   NW_TOT = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
   CALL UWW_ENSURE_SCRATCH(NM,NW_TOT)
   IF (NW_TOT > 0) THEN
      CALL UWW_PASS1_INGEST_AND_WICK(DT_STEP,NM,RHO_W,T_BOIL_W,G_DOWN_Z)
      DS_MIN_MESH = MAX(5.E-3_EB, MIN(MINVAL(M%DX(1:M%IBAR)), MINVAL(M%DY(1:M%JBAR)), MINVAL(M%DZ(1:M%KBAR))))
      N_SUB_LOC   = MAX(N_SUB_LOC, MAX(1, MIN(16, CEILING(DT_STEP / (0.35_EB * DS_MIN_MESH)))))
   ENDIF
ENDDO

! Synchronize film substep count collectively across all MPI ranks
CALL MPI_ALLREDUCE(N_SUB_LOC, N_SUB_FILM, 1, MPI_INTEGER, MPI_MAX, MPI_COMM_WORLD, IERR)
N_SUB_FILM = MAX(1, N_SUB_FILM)
DT_FILM    = DT_STEP / REAL(N_SUB_FILM, EB)

! Build deterministic ordered list of abutting vertical (+/-X, +/-Y) mesh seams identically on all ranks
N_SEAMS = 0
DO NM=1,NMESHES
   M_A => MESHES(NM)
   DO NOM=1,NMESHES
      IF (NOM == NM) CYCLE
      M_B => MESHES(NOM)
      IF (MIN(M_A%ZF,M_B%ZF) <= MAX(M_A%ZS,M_B%ZS) + OVLP_TOL) CYCLE
      IF (MIN(M_A%YF,M_B%YF) > MAX(M_A%YS,M_B%YS) + OVLP_TOL) THEN
         IF (ABS(M_A%XF - M_B%XS) <= PLANE_TOL) N_SEAMS = N_SEAMS + 1
         IF (ABS(M_A%XS - M_B%XF) <= PLANE_TOL) N_SEAMS = N_SEAMS + 1
      ENDIF
      IF (MIN(M_A%XF,M_B%XF) > MAX(M_A%XS,M_B%XS) + OVLP_TOL) THEN
         IF (ABS(M_A%YF - M_B%YS) <= PLANE_TOL) N_SEAMS = N_SEAMS + 1
         IF (ABS(M_A%YS - M_B%YF) <= PLANE_TOL) N_SEAMS = N_SEAMS + 1
      ENDIF
   ENDDO
ENDDO

ALLOCATE(SEAM_LIST(MAX(1,N_SEAMS)))
ALLOCATE(STATE_SEND(MAX(1,N_SEAMS)), STATE_RECV(MAX(1,N_SEAMS)))
ALLOCATE(FLUX_SEND(MAX(1,N_SEAMS)),  FLUX_RECV(MAX(1,N_SEAMS)))

IF (N_SEAMS > 0) THEN
   IS = 0
   DO NM=1,NMESHES
      M_A => MESHES(NM)
      DO NOM=1,NMESHES
         IF (NOM == NM) CYCLE
         M_B => MESHES(NOM)
         IF (MIN(M_A%ZF,M_B%ZF) <= MAX(M_A%ZS,M_B%ZS) + OVLP_TOL) CYCLE
         IF (MIN(M_A%YF,M_B%YF) > MAX(M_A%YS,M_B%YS) + OVLP_TOL) THEN
            IF (ABS(M_A%XF - M_B%XS) <= PLANE_TOL) THEN
               IS = IS + 1
               SEAM_LIST(IS) = UWW_SEAM_TYPE(NM, NOM,  1, M_B%JBAR, M_B%KBAR)
            ENDIF
            IF (ABS(M_A%XS - M_B%XF) <= PLANE_TOL) THEN
               IS = IS + 1
               SEAM_LIST(IS) = UWW_SEAM_TYPE(NM, NOM, -1, M_B%JBAR, M_B%KBAR)
            ENDIF
         ENDIF
         IF (MIN(M_A%XF,M_B%XF) > MAX(M_A%XS,M_B%XS) + OVLP_TOL) THEN
            IF (ABS(M_A%YF - M_B%YS) <= PLANE_TOL) THEN
               IS = IS + 1
               SEAM_LIST(IS) = UWW_SEAM_TYPE(NM, NOM,  2, M_B%IBAR, M_B%KBAR)
            ENDIF
            IF (ABS(M_A%YS - M_B%YF) <= PLANE_TOL) THEN
               IS = IS + 1
               SEAM_LIST(IS) = UWW_SEAM_TYPE(NM, NOM, -2, M_B%IBAR, M_B%KBAR)
            ENDIF
         ENDIF
      ENDDO
   ENDDO

   DO IS=1,N_SEAMS
      NM_A = SEAM_LIST(IS)%NM
      NM_B = SEAM_LIST(IS)%NOM
      IF (PROCESS(NM_B) == MY_RANK) THEN
         ALLOCATE(STATE_SEND(IS)%BUF(3, SEAM_LIST(IS)%NT_B, SEAM_LIST(IS)%NK_B))
         ALLOCATE(FLUX_RECV(IS)%BUF(2,  SEAM_LIST(IS)%NT_B, SEAM_LIST(IS)%NK_B))
      ENDIF
      IF (PROCESS(NM_A) == MY_RANK) THEN
         ALLOCATE(STATE_RECV(IS)%BUF(3, SEAM_LIST(IS)%NT_B, SEAM_LIST(IS)%NK_B))
         ALLOCATE(FLUX_SEND(IS)%BUF(2,  SEAM_LIST(IS)%NT_B, SEAM_LIST(IS)%NK_B))
      ENDIF
   ENDDO
   ALLOCATE(REQ_ARR(2*N_SEAMS))
ENDIF

! Stage 2: Synchronized CFL substepped 2-D Eulerian film advection across local and cross-rank seams
MPI_FILM_SUBSTEP_LP: DO ISUB_F=1,N_SUB_FILM
   ! 2.1 Pack and exchange remote seam-face floor/cliff states (STATE_FLAG, H_TOT, Z_FLOOR) from NM_B -> NM_A
   IF (N_SEAMS > 0) THEN
      N_REQ = 0
      DO IS=1,N_SEAMS
         NM_A  = SEAM_LIST(IS)%NM
         NM_B  = SEAM_LIST(IS)%NOM
         IOR_A = SEAM_LIST(IS)%IOR_SEAM
         IF (PROCESS(NM_B) == MY_RANK) THEN
            M_B => MESHES(NM_B)
            STATE_SEND(IS)%BUF = 0._EB
            DO K_B=1,M_B%KBAR
               DO T_B=1,SEAM_LIST(IS)%NT_B
                  IF (IOR_A == 1) THEN
                     I_SEAM_B = 1 ; J_SEAM_B = T_B
                  ELSEIF (IOR_A == -1) THEN
                     I_SEAM_B = M_B%IBAR ; J_SEAM_B = T_B
                  ELSEIF (IOR_A == 2) THEN
                     I_SEAM_B = T_B ; J_SEAM_B = 1
                  ELSE
                     I_SEAM_B = T_B ; J_SEAM_B = M_B%JBAR
                  ENDIF
                  STATE_SEND(IS)%BUF(3, T_B, K_B) = M_B%Z(K_B - 1)
                  IC_B = M_B%CELL_INDEX(I_SEAM_B, J_SEAM_B, K_B)
                  IF (M_B%CELL(IC_B)%SOLID) THEN
                     STATE_SEND(IS)%BUF(1, T_B, K_B) = 0._EB
                  ELSE
                     IW_FL = M_B%CELL(IC_B)%WALL_INDEX(-3)
                     IF (IW_FL > 0) THEN
                        IF (M_B%WALL(IW_FL)%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
                           WC_R => M_B%WALL(IW_FL)
                           SF_R => SURFACE(WC_R%SURF_INDEX)
                           IF (WC_R%B1_INDEX > 0 .AND. WC_R%B2_INDEX > 0 .AND. &
                               SF_R%WATER_SUPPRESSION_ACTIVE .AND. SF_R%WALL_WATER_MODEL == WALL_WATER_EULERIAN .AND. &
                               M_B%BOUNDARY_PROP1(WC_R%B1_INDEX)%AREA > TWENTY_EPSILON_EB) THEN
                              B2_R => M_B%BOUNDARY_PROP2(WC_R%B2_INDEX)
                              STATE_SEND(IS)%BUF(1, T_B, K_B) = 1._EB
                              STATE_SEND(IS)%BUF(2, T_B, K_B) = (B2_R%M_WATER_FILM + B2_R%M_POOL_WATER) / RHO_W
                           ELSE
                              STATE_SEND(IS)%BUF(1, T_B, K_B) = -1._EB
                           ENDIF
                        ELSEIF ((M_B%WALL(IW_FL)%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY .OR. &
                                 M_B%WALL(IW_FL)%BOUNDARY_TYPE == NULL_BOUNDARY) .AND. K_B > 1) THEN
                           IF (.NOT.M_B%CELL(M_B%CELL_INDEX(I_SEAM_B, J_SEAM_B, K_B - 1))%SOLID) THEN
                              STATE_SEND(IS)%BUF(1, T_B, K_B) = 2._EB
                           ELSE
                              STATE_SEND(IS)%BUF(1, T_B, K_B) = -1._EB
                           ENDIF
                        ELSE
                           STATE_SEND(IS)%BUF(1, T_B, K_B) = -1._EB
                        ENDIF
                     ELSEIF (K_B > 1) THEN
                        IF (.NOT.M_B%CELL(M_B%CELL_INDEX(I_SEAM_B, J_SEAM_B, K_B - 1))%SOLID) THEN
                           STATE_SEND(IS)%BUF(1, T_B, K_B) = 2._EB
                        ELSE
                           STATE_SEND(IS)%BUF(1, T_B, K_B) = -1._EB
                        ENDIF
                     ELSE
                        STATE_SEND(IS)%BUF(1, T_B, K_B) = -1._EB
                     ENDIF
                  ENDIF
               ENDDO
            ENDDO
         ENDIF
         IF (PROCESS(NM_A) == MY_RANK) FLUX_SEND(IS)%BUF = 0._EB
         IF (PROCESS(NM_A) == MY_RANK .AND. PROCESS(NM_B) == MY_RANK) THEN
            STATE_RECV(IS)%BUF = STATE_SEND(IS)%BUF
         ELSE
            N_EL    = 3 * SEAM_LIST(IS)%NT_B * SEAM_LIST(IS)%NK_B
            TAG_LOC = TAG_BASE_STATE + MOD(IS - 1, 9000)
            IF (PROCESS(NM_A) == MY_RANK) THEN
               N_REQ = N_REQ + 1
               CALL MPI_IRECV(STATE_RECV(IS)%BUF, N_EL, MPI_DOUBLE_PRECISION, PROCESS(NM_B), TAG_LOC, &
                              MPI_COMM_WORLD, REQ_ARR(N_REQ), IERR)
            ENDIF
            IF (PROCESS(NM_B) == MY_RANK) THEN
               N_REQ = N_REQ + 1
               CALL MPI_ISEND(STATE_SEND(IS)%BUF, N_EL, MPI_DOUBLE_PRECISION, PROCESS(NM_A), TAG_LOC, &
                              MPI_COMM_WORLD, REQ_ARR(N_REQ), IERR)
            ENDIF
         ENDIF
      ENDDO
      IF (N_REQ > 0) CALL MPI_WAITALL(N_REQ, REQ_ARR(1:N_REQ), MPI_STATUSES_IGNORE, IERR)
   ENDIF

   ! 2.2 Compute interior and outgoing vertical-seam film fluxes on all local meshes
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL UWW_PASS2_SUBSTEP_MESH(T_NOW,DT_FILM,ISUB_F,N_SUB_FILM,NM,RHO_W,SIGMA_W,GRAV_MAG,G_DOWN_Z, &
                                  (N_SEAMS > 0),N_SEAMS,SEAM_LIST,STATE_RECV,FLUX_SEND)
   ENDDO

   ! 2.3 Exchange outgoing vertical-seam mass & enthalpy fluxes (NM_A -> NM_B) and deposit conservatively on NM_B
   IF (N_SEAMS > 0) THEN
      N_REQ = 0
      DO IS=1,N_SEAMS
         NM_A = SEAM_LIST(IS)%NM
         NM_B = SEAM_LIST(IS)%NOM
         IF (PROCESS(NM_A) == MY_RANK .AND. PROCESS(NM_B) == MY_RANK) THEN
            FLUX_RECV(IS)%BUF = FLUX_SEND(IS)%BUF
         ELSE
            N_EL    = 2 * SEAM_LIST(IS)%NT_B * SEAM_LIST(IS)%NK_B
            TAG_LOC = TAG_BASE_FLUX + MOD(IS - 1, 9000)
            IF (PROCESS(NM_B) == MY_RANK) THEN
               N_REQ = N_REQ + 1
               CALL MPI_IRECV(FLUX_RECV(IS)%BUF, N_EL, MPI_DOUBLE_PRECISION, PROCESS(NM_A), TAG_LOC, &
                              MPI_COMM_WORLD, REQ_ARR(N_REQ), IERR)
            ENDIF
            IF (PROCESS(NM_A) == MY_RANK) THEN
               N_REQ = N_REQ + 1
               CALL MPI_ISEND(FLUX_SEND(IS)%BUF, N_EL, MPI_DOUBLE_PRECISION, PROCESS(NM_B), TAG_LOC, &
                              MPI_COMM_WORLD, REQ_ARR(N_REQ), IERR)
            ENDIF
         ENDIF
      ENDDO
      IF (N_REQ > 0) CALL MPI_WAITALL(N_REQ, REQ_ARR(1:N_REQ), MPI_STATUSES_IGNORE, IERR)

      DO IS=1,N_SEAMS
         NM_B  = SEAM_LIST(IS)%NOM
         IF (PROCESS(NM_B) /= MY_RANK) CYCLE
         M_B   => MESHES(NM_B)
         IOR_A = SEAM_LIST(IS)%IOR_SEAM
         DO K_B=1,M_B%KBAR
            DO T_B=1,SEAM_LIST(IS)%NT_B
               M_RCV = FLUX_RECV(IS)%BUF(1, T_B, K_B)
               IF (M_RCV <= TWENTY_EPSILON_EB) CYCLE
               H_RCV = FLUX_RECV(IS)%BUF(2, T_B, K_B)
               IF (IOR_A == 1) THEN
                  I_SEAM_B = 1 ; J_SEAM_B = T_B
               ELSEIF (IOR_A == -1) THEN
                  I_SEAM_B = M_B%IBAR ; J_SEAM_B = T_B
               ELSEIF (IOR_A == 2) THEN
                  I_SEAM_B = T_B ; J_SEAM_B = 1
               ELSE
                  I_SEAM_B = T_B ; J_SEAM_B = M_B%JBAR
               ENDIF
               IC_B  = M_B%CELL_INDEX(I_SEAM_B, J_SEAM_B, K_B)
               IW_FL = M_B%CELL(IC_B)%WALL_INDEX(-3)
               IF (IW_FL <= 0) CYCLE
               WC_R => M_B%WALL(IW_FL)
               IF (WC_R%B1_INDEX <= 0 .OR. WC_R%B2_INDEX <= 0) CYCLE
               B1_R   => M_B%BOUNDARY_PROP1(WC_R%B1_INDEX)
               AREA_R = B1_R%AREA
               IF (AREA_R <= TWENTY_EPSILON_EB) CYCLE
               UWW_SCRATCH(NM_B)%DM_FILM_BUF(IW_FL) = UWW_SCRATCH(NM_B)%DM_FILM_BUF(IW_FL) + M_RCV / AREA_R
               UWW_SCRATCH(NM_B)%DH_FILM_BUF(IW_FL) = UWW_SCRATCH(NM_B)%DH_FILM_BUF(IW_FL) + H_RCV / AREA_R
               UWW_SCRATCH(NM_B)%DM_IN_TOT(IW_FL)   = UWW_SCRATCH(NM_B)%DM_IN_TOT(IW_FL)   + M_RCV / AREA_R
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   ! 2.4 Apply combined local + cross-seam film deltas on all local meshes
   DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      CALL UWW_PASS2_APPLY_DELTAS(NM,T_BOIL_W)
   ENDDO
ENDDO MPI_FILM_SUBSTEP_LP

! Deallocate temporary MPI seam buffers
IF (N_SEAMS > 0) THEN
   DO IS=1,N_SEAMS
      IF (ALLOCATED(STATE_SEND(IS)%BUF)) DEALLOCATE(STATE_SEND(IS)%BUF)
      IF (ALLOCATED(STATE_RECV(IS)%BUF)) DEALLOCATE(STATE_RECV(IS)%BUF)
      IF (ALLOCATED(FLUX_SEND(IS)%BUF))  DEALLOCATE(FLUX_SEND(IS)%BUF)
      IF (ALLOCATED(FLUX_RECV(IS)%BUF))  DEALLOCATE(FLUX_RECV(IS)%BUF)
   ENDDO
   DEALLOCATE(REQ_ARR)
ENDIF
DEALLOCATE(SEAM_LIST, STATE_SEND, STATE_RECV, FLUX_SEND, FLUX_RECV)

! Stage 3: Advance sub-grid quench front, carton delamination, char oxidation, fallback substrate, and LWIR temperature
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   CALL UWW_PASS3_QUENCH_AND_CHAR(T_NOW,DT_STEP,NM,RHO_W,SIGMA_W,H_V_W,T_BOIL_W,GRAV_MAG,G_DOWN_Z,EPS_W, &
                                  ALPHA_IMP,ALPHA_IMP_H,I_SMIX_O2_CH,I_SMIX_CO2_CH,I_SMIX_AIR_CH, &
                                  I_SMIX_PROD_CH,Y_O2_AIR_CH,NU_O2_C_CH)
ENDDO

END SUBROUTINE UPDATE_ALL_MESHES_WALL_WATER


!> \brief Integrate sprinkler/detector thermal element temperature for either a two-sided metallic fusible link
!> (with Kirchhoff two-sided thermal emission, directional Cauchy beam projection, and eutectic solder-melting latent
!> heat plateau) or a 2-node cylindrical frangible glass bulb (outer borosilicate shell + inner working liquid).
!> \param TMP_L Core thermal element / bulb working-liquid temperature (K)
!> \param TMP_SHELL Outer borosilicate glass shell temperature for glass bulbs (K)
!> \param MELT_FRAC Solder melt fraction in [0,1] (fusible links only)
!> \param DT_IN Time step size (s)
!> \param TMP_G Local gas temperature (K)
!> \param VEL Local gas speed (m/s)
!> \param VELSR Square root of local gas speed (m/s)^0.5
!> \param WATER_VOL_FRAC Local liquid water volume fraction
!> \param WATER_TEMP Local liquid water temperature (K)
!> \param U_II_LOC Local integrated radiative intensity U_II (W/m2)
!> \param PY Pointer to PROP derived type
!> \param INCLUDE_COND_DROP Include C-factor conduction and DiMarzo droplet cooling terms
!> \param T_OUT_C Output link/bulb temperature in degrees Celsius

SUBROUTINE UPDATE_RADIATIVE_LINK(TMP_L,TMP_SHELL,MELT_FRAC,DT_IN,TMP_G,VEL,VELSR,WATER_VOL_FRAC,WATER_TEMP, &
                                 U_II_LOC,PY,INCLUDE_COND_DROP,T_OUT_C)

REAL(EB), INTENT(INOUT) :: TMP_L,TMP_SHELL,MELT_FRAC
REAL(EB), INTENT(IN) :: DT_IN,TMP_G,VEL,VELSR,WATER_VOL_FRAC,WATER_TEMP,U_II_LOC
TYPE(PROPERTY_TYPE), INTENT(IN) :: PY
LOGICAL, INTENT(IN) :: INCLUDE_COND_DROP
REAL(EB), INTENT(OUT) :: T_OUT_C
REAL(EB), PARAMETER :: C_DIMARZO=2.23E5_EB, F_BULB_SHELL=0.42_EB, F_BULB_CORE=0.58_EB, INV_PI=1._EB/PI
REAL(EB) :: RTI_EFF,A_CONV,A_COND,A_DROP,Q_RAD_LINK,T_L_OLD,T_L_TRIAL,T_MELT,RHS_MELT,DT_REM,DT_AFTER,D_MELT,NUM_L,DEN_L,LH_EFF,&
            U_FREE,VEL_EFF,VELSR_EFF,T_S_OLD,TAU_C,G_SC,GAM_C,CAP_SURF,U_AMB,A_RAD_SHELL,A_RAD_CORE,A_RAD_EMIT

! Branch 1: Two-node cylindrical frangible glass bulb (borosilicate shell + working expansion liquid core)
IF (PY%THERMAL_ELEMENT_TYPE == THERM_ELEM_GLASS_BULB) THEN
   T_S_OLD   = TMP_SHELL
   T_L_OLD   = TMP_L
   TAU_C     = MAX(0.05_EB, PY%TAU_BULB_CORE)
   RTI_EFF   = MAX(TWENTY_EPSILON_EB, MERGE(PY%RTI_SURF_BULB, PY%RTI, PY%RTI_SURF_BULB > TWENTY_EPSILON_EB))
   U_FREE    = 0.35_EB * SQRT(MAX(0._EB, GRAV) * ABS(T_S_OLD - TMP_G) / MAX(250._EB, 0.5_EB*(T_S_OLD + TMP_G)) * &
                              MAX(2.0E-3_EB, PY%BULB_DIAMETER))
   VEL_EFF   = SQRT(VEL**2 + U_FREE**2)
   VELSR_EFF = SQRT(VEL_EFF)
   A_CONV    = VELSR_EFF / RTI_EFF
   IF (INCLUDE_COND_DROP) THEN
      A_COND = PY%C_FACTOR / RTI_EFF
      A_DROP = C_DIMARZO * VEL * WATER_VOL_FRAC / RTI_EFF
   ELSE
      A_COND = 0._EB
      A_DROP = 0._EB
   ENDIF
   CAP_SURF    = MAX(TWENTY_EPSILON_EB, PY%LINK_MASS_PER_AREA * PY%LINK_SPECIFIC_HEAT)
   A_RAD_EMIT  = 0._EB
   A_RAD_SHELL = 0._EB
   A_RAD_CORE  = 0._EB
   IF (RADIATION .AND. (PY%LINK_EMISSIVITY > 0._EB .OR. PY%LINK_ABSORPTIVITY > 0._EB)) THEN
      ! Kirchhoff-consistent two-band radiation: local thermal LWIR (>2.7 um) background up to MAX(T_init, TMP_G) is absorbed
      ! 100% on the opaque outer borosilicate shell at LINK_EMISSIVITY (guaranteeing 2nd-law equilibrium in isothermal hot layers),
      ! while directional excess short-wave fire/panel intensity projects on a cylinder as D_b*L/(pi*D_b*L) = 1/pi and splits
      ! 75% outer shell / 25% dyed liquid core.
      A_RAD_EMIT  = PY%LINK_EMISSIVITY / CAP_SURF
      U_AMB       = 4._EB * SIGMA * MAX(PY%INITIAL_TEMPERATURE, TMP_G)**4
      A_RAD_SHELL = (0.25_EB * PY%LINK_EMISSIVITY * MIN(U_II_LOC, U_AMB) + &
                     0.75_EB * INV_PI * PY%FRAME_SHADOW_FACTOR * PY%LINK_ABSORPTIVITY * MAX(0._EB, U_II_LOC - U_AMB)) / CAP_SURF
      A_RAD_CORE  = (0.25_EB * INV_PI * PY%FRAME_SHADOW_FACTOR * PY%LINK_ABSORPTIVITY * MAX(0._EB, U_II_LOC - U_AMB)) / CAP_SURF
   ENDIF
   G_SC  = F_BULB_CORE / TAU_C
   GAM_C = 1._EB / (1._EB + DT_IN / TAU_C)
   NUM_L = F_BULB_SHELL*T_S_OLD + DT_IN*(A_CONV*TMP_G + A_COND*PY%INITIAL_TEMPERATURE + A_DROP*WATER_TEMP + &
           A_RAD_SHELL + 3._EB*A_RAD_EMIT*SIGMA*T_S_OLD**4 + GAM_C*G_SC*T_L_OLD + (1._EB - GAM_C)*A_RAD_CORE)
   DEN_L = F_BULB_SHELL + DT_IN*(A_CONV + A_COND + A_DROP + 4._EB*A_RAD_EMIT*SIGMA*T_S_OLD**3 + GAM_C*G_SC)
   TMP_SHELL = MAX(TMPMIN, MIN(TMPMAX, NUM_L / DEN_L))
   TMP_L     = MAX(TMPMIN, MIN(TMPMAX, GAM_C * (T_L_OLD + (DT_IN/TAU_C)*TMP_SHELL + (DT_IN/F_BULB_CORE)*A_RAD_CORE)))
   MELT_FRAC = 0._EB
   T_OUT_C   = TMP_L - TMPM
   RETURN
ENDIF

! Branch 2: Fusible metallic link (or legacy thermal element)
T_L_OLD = TMP_L
RTI_EFF = MAX(PY%RTI,TWENTY_EPSILON_EB)
IF (PY%THERMAL_ELEMENT_TYPE == THERM_ELEM_FUSIBLE_LINK) THEN
   U_FREE    = 0.35_EB * SQRT(MAX(0._EB, GRAV) * ABS(T_L_OLD - TMP_G) / MAX(250._EB, 0.5_EB*(T_L_OLD + TMP_G)) * 5.0E-3_EB)
   VELSR_EFF = SQRT(SQRT(VEL**2 + U_FREE**2))
ELSE
   VELSR_EFF = VELSR
ENDIF
A_CONV = VELSR_EFF / RTI_EFF
IF (INCLUDE_COND_DROP) THEN
   A_COND = PY%C_FACTOR / RTI_EFF
   A_DROP = C_DIMARZO * VEL * WATER_VOL_FRAC / RTI_EFF
ELSE
   A_COND = 0._EB
   A_DROP = 0._EB
ENDIF
CAP_SURF   = MAX(TWENTY_EPSILON_EB, PY%LINK_MASS_PER_AREA * PY%LINK_SPECIFIC_HEAT)
A_RAD_EMIT = 0._EB
Q_RAD_LINK = 0._EB
IF (RADIATION .AND. PY%LINK_EMISSIVITY > 0._EB) THEN
   IF (PY%THERMAL_ELEMENT_TYPE == THERM_ELEM_FUSIBLE_LINK) THEN
      ! Kirchhoff-consistent two-sided flat-plate link (de Vries 2017 Eq. 3-13; m'' = M / A_plate):
      ! both faces (2*A_plate) emit and exchange ambient LWIR background without frame-shadow damping, while
      ! directional excess fire/panel intensity (U_II - U_amb) projects at Cauchy mean 0.5*A_plate * FRAME_SHADOW_FACTOR.
      U_AMB      = 4._EB * SIGMA * MAX(PY%INITIAL_TEMPERATURE, TMP_G)**4
      A_RAD_EMIT = 2._EB * PY%LINK_EMISSIVITY / CAP_SURF
      Q_RAD_LINK = (0.50_EB * PY%LINK_EMISSIVITY * MIN(U_II_LOC, U_AMB) + &
                    0.50_EB * PY%FRAME_SHADOW_FACTOR * PY%LINK_ABSORPTIVITY * MAX(0._EB, U_II_LOC - U_AMB)) / CAP_SURF
   ELSE
      A_RAD_EMIT = PY%LINK_EMISSIVITY * PY%FRAME_SHADOW_FACTOR / CAP_SURF
      Q_RAD_LINK = 0.25_EB * A_RAD_EMIT * U_II_LOC
   ENDIF
ENDIF

! Linearized implicit (backward-Euler Newton) update:
! dT_L/dt = A_CONV*(T_g - T_L) - A_COND*(T_L - T_m) - A_DROP*(T_L - T_w) + Q_RAD_LINK - A_RAD_EMIT*SIGMA*T_L^4

NUM_L = T_L_OLD + DT_IN*(A_CONV*TMP_G + A_COND*PY%INITIAL_TEMPERATURE + A_DROP*WATER_TEMP + &
                         Q_RAD_LINK + 3._EB*A_RAD_EMIT*SIGMA*T_L_OLD**4)
DEN_L = 1._EB + DT_IN*(A_CONV + A_COND + A_DROP + 4._EB*A_RAD_EMIT*SIGMA*T_L_OLD**3)
T_L_TRIAL = MAX(TMPMIN,MIN(TMPMAX,NUM_L/DEN_L))

IF (PY%SOLDER_MELT_LATENT_HEAT > 0._EB .AND. MELT_FRAC < 1._EB) THEN
   T_MELT = PY%ACTIVATION_TEMPERATURE + TMPM
   IF (T_L_OLD < T_MELT .AND. T_L_TRIAL <= T_MELT .AND. MELT_FRAC <= 0._EB) THEN
      TMP_L   = T_L_TRIAL
      T_OUT_C = MIN(TMP_L - TMPM,PY%ACTIVATION_TEMPERATURE)
   ELSE
      IF (T_L_OLD < T_MELT .AND. T_L_TRIAL > T_MELT) THEN
         DT_REM = DT_IN * (T_L_TRIAL - T_MELT) / MAX(T_L_TRIAL - T_L_OLD,TWENTY_EPSILON_EB)
      ELSE
         DT_REM = DT_IN
      ENDIF
      RHS_MELT = A_CONV*(TMP_G - T_MELT) - A_COND*(T_MELT - PY%INITIAL_TEMPERATURE) - &
                 A_DROP*(T_MELT - WATER_TEMP) + Q_RAD_LINK - A_RAD_EMIT*SIGMA*T_MELT**4
      LH_EFF = MERGE(MAX(TWENTY_EPSILON_EB, PY%SOLDER_MASS_FRACTION)*PY%SOLDER_MELT_LATENT_HEAT, &
                     PY%SOLDER_MELT_LATENT_HEAT, &
                     PY%THERMAL_ELEMENT_TYPE == THERM_ELEM_FUSIBLE_LINK)
      D_MELT = PY%LINK_SPECIFIC_HEAT * RHS_MELT * DT_REM / LH_EFF
      IF (MELT_FRAC + D_MELT <= 0._EB) THEN
         IF (D_MELT < -TWENTY_EPSILON_EB) THEN
            DT_AFTER = DT_REM * (1._EB + MELT_FRAC / D_MELT)
         ELSE
            DT_AFTER = DT_REM
         ENDIF
         MELT_FRAC = 0._EB
         NUM_L = T_MELT + DT_AFTER*(A_CONV*TMP_G + A_COND*PY%INITIAL_TEMPERATURE + A_DROP*WATER_TEMP + &
                                    Q_RAD_LINK + 3._EB*A_RAD_EMIT*SIGMA*T_MELT**4)
         DEN_L = 1._EB + DT_AFTER*(A_CONV + A_COND + A_DROP + 4._EB*A_RAD_EMIT*SIGMA*T_MELT**3)
         TMP_L   = MAX(TMPMIN,MIN(T_MELT,NUM_L/DEN_L))
         T_OUT_C = MIN(TMP_L - TMPM,PY%ACTIVATION_TEMPERATURE)
      ELSEIF (MELT_FRAC + D_MELT < 1._EB) THEN
         MELT_FRAC = MELT_FRAC + D_MELT
         TMP_L     = T_MELT
         T_OUT_C   = PY%ACTIVATION_TEMPERATURE
      ELSE
         IF (D_MELT > TWENTY_EPSILON_EB) THEN
            DT_AFTER = DT_REM * (1._EB - (1._EB - MELT_FRAC) / D_MELT)
         ELSE
            DT_AFTER = 0._EB
         ENDIF
         MELT_FRAC = 1._EB
         NUM_L = T_MELT + DT_AFTER*(A_CONV*TMP_G + A_COND*PY%INITIAL_TEMPERATURE + A_DROP*WATER_TEMP + &
                                    Q_RAD_LINK + 3._EB*A_RAD_EMIT*SIGMA*T_MELT**4)
         DEN_L = 1._EB + DT_AFTER*(A_CONV + A_COND + A_DROP + 4._EB*A_RAD_EMIT*SIGMA*T_MELT**3)
         TMP_L   = MAX(T_MELT + 1.E-4_EB,MIN(TMPMAX,NUM_L/DEN_L))
         T_OUT_C = MAX(TMP_L - TMPM,PY%ACTIVATION_TEMPERATURE + 1.E-4_EB)
      ENDIF
   ENDIF
ELSE
   TMP_L   = T_L_TRIAL
   T_OUT_C = TMP_L - TMPM
ENDIF
TMP_SHELL = TMP_L

END SUBROUTINE UPDATE_RADIATIVE_LINK

END MODULE SUPPRESSION_ROUTINES
