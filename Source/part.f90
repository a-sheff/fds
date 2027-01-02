!> \brief Variables and subroutines pertaining to Lagrangian particles

MODULE PART

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_POINTERS
USE COMP_FUNCTIONS, ONLY : CURRENT_TIME
USE COMPLEX_GEOMETRY, ONLY: CC_IDCC,CC_IDCF,CC_CGSC,CC_SOLID
!$ USE OMP_LIB, ONLY: OMP_GET_MAX_THREADS, OMP_GET_THREAD_NUM

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

PUBLIC INSERT_ALL_PARTICLES,MOVE_PARTICLES,PARTICLE_MASS_ENERGY_TRANSFER,REMOVE_PARTICLES,&
       GENERATE_PARTICLE_DISTRIBUTIONS,PARTICLE_MOMENTUM_TRANSFER,GET_RVC

! Persistent per-cell bucket scratch for lock-free OpenMP PARTICLE_MASS_ENERGY_TRANSFER (B-07)
INTEGER, ALLOCATABLE, SAVE :: PMET_CELL_HEAD(:), PMET_PART_NEXT(:), PMET_ACTIVE_CELLS(:)
! Persistent per-cell bucket scratch for race-free O(NLP) O'Rourke droplet collision coalescence
INTEGER, ALLOCATABLE, SAVE :: COAL_CELL_HEAD(:), COAL_PART_NEXT(:), COAL_ACTIVE_CELLS(:), COAL_CELL_LIST(:)
! Active OpenMP region flag so single-threaded MOVE_PARTICLES pays zero atomic/critical overhead
LOGICAL :: PART_OMP_ACTIVE = .FALSE.

! Opt-in SoA / Morton cell-sort runtime controls (FDS_PART_SOA, FDS_PART_SORT_INTERVAL, FDS_PART_SORT_MODE)
INTEGER, PARAMETER :: PART_SORT_MORTON = 1, PART_SORT_LINEAR = 2
LOGICAL, SAVE :: PART_SOA_CONFIG_INIT   = .FALSE.
LOGICAL, SAVE :: PART_SOA_ENABLED       = .FALSE.
INTEGER, SAVE :: PART_SOA_SORT_INTERVAL = 16
INTEGER, SAVE :: PART_SOA_SORT_MODE     = PART_SORT_MORTON

! Per-thread lock-free overflow buffer for rare cross-cell ITER>=2 drag deposits under OpenMP
TYPE PART_DRAG_OVF_TYPE
   INTEGER :: COUNT = 0
   INTEGER :: CAP   = 0
   INTEGER,  ALLOCATABLE :: AXIS(:), IL(:), JL(:), KL(:)
   REAL(EB), ALLOCATABLE :: DFV(:,:,:,:)
END TYPE PART_DRAG_OVF_TYPE

TYPE(PART_DRAG_OVF_TYPE), ALLOCATABLE, SAVE :: PART_OVF_THREADS(:)

CONTAINS


!> \brief Generate size distribution statistics for all particles classes

SUBROUTINE GENERATE_PARTICLE_DISTRIBUTIONS

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP
USE PHYSICAL_FUNCTIONS, ONLY : PARTICLE_SIZE_DISTRIBUTION

REAL(EB) :: LL,UL,BIN_SIZE,TNOW,DD,DI
INTEGER  :: I,J,IL,IU,ILPC
TYPE (LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE (RAMPS_TYPE), POINTER :: RM

IF (N_LAGRANGIAN_CLASSES==0) RETURN ! Don't waste time if no particles

TNOW=CURRENT_TIME()

PART_CLASS_LOOP: DO ILPC=1,N_LAGRANGIAN_CLASSES

   LPC=>LAGRANGIAN_PARTICLE_CLASS(ILPC)

   IF_SIZE_DISTRIBUTION: IF (.NOT.LPC%MONODISPERSE .AND. (LPC%DIAMETER>0._EB) .OR. LPC%CNF_RAMP_INDEX>=0) THEN
      IF (LPC%CNF_RAMP_INDEX<0) THEN
         CALL PARTICLE_SIZE_DISTRIBUTION(LPC%DIAMETER,LPC%R_CNF(:),LPC%CNF(:),LPC%CVF(:),NDC,LPC%GAMMA,LPC%SIGMA,LPC%DISTRIBUTION)
      ELSE
         RM=>RAMPS(LPC%CNF_RAMP_INDEX)
         LPC%DIAMETER = RM%SPAN*0.5_EB ! Not used for MONODISPERSE
         DD           = RM%SPAN/NDC
         LPC%R_CNF(0) = RM%T_MIN
         LPC%CNF(0)   = 0._EB
         LPC%CVF(0)   = 0._EB
         DO I=1,NDC
            DI           = RM%T_MIN + I*DD
            LPC%R_CNF(I) = DI
            LPC%CNF(I)   = EVALUATE_RAMP(DI,LPC%CNF_RAMP_INDEX)
            LPC%CVF(I)   = LPC%CVF(I-1) + (DI-0.5_EB*DD)**3*(LPC%CNF(I)-LPC%CNF(I-1))
         ENDDO
         LPC%R_CNF = 1.E-6_EB*0.5_EB*LPC%R_CNF ! Convert diameter in microns to radius in meters.
         LPC%CNF   = LPC%CNF/LPC%CNF(NDC)
         LPC%CVF   = LPC%CVF/LPC%CVF(NDC)
      ENDIF
      BIN_SIZE = (LPC%R_CNF(NDC)-LPC%R_CNF(0))/REAL(LPC%N_STRATA,EB)
      STRATIFY: DO I=1,LPC%N_STRATA
         LL = LPC%R_CNF(0) + (I-1)*BIN_SIZE
         UL = LPC%R_CNF(0) +  I   *BIN_SIZE
         IL = 1
         LL_LOOP: DO J=1,NDC
            IF (LPC%R_CNF(J)>LL) THEN
               IL = J-1
               LPC%STRATUM_INDEX_LOWER(I) = J-1
               EXIT LL_LOOP
            ENDIF
         ENDDO LL_LOOP
         IU = NDC
         UL_LOOP: DO J=NDC,1,-1
            IF (LPC%R_CNF(J)<=UL) THEN
               IU = J
               LPC%STRATUM_INDEX_UPPER(I) = J
               EXIT UL_LOOP
            ENDIF
         ENDDO UL_LOOP
         LPC%W_CNF(I) = LPC%CNF(IU) - LPC%CNF(IL)
      ENDDO STRATIFY

      ! Compute mean droplet volume for distribution

      LPC%MEAN_DROPLET_VOLUME = 0._EB
      DO I=1,NDC
         LPC%MEAN_DROPLET_VOLUME = LPC%MEAN_DROPLET_VOLUME + ( LPC%CNF(I) - LPC%CNF(I-1) ) * FOTHPI*LPC%R_CNF(I-1)**3
      ENDDO

   ENDIF IF_SIZE_DISTRIBUTION

   ! If pacticles/PARTICLEs can break up, compute normalized (median = 1) size distribution for child PARTICLEs

   IF (LPC%BREAKUP .AND. .NOT.LPC%MONODISPERSE) THEN
      IF(LPC%BREAKUP_CNF_RAMP_INDEX<0) THEN
         CALL PARTICLE_SIZE_DISTRIBUTION(1._EB,LPC%BREAKUP_R_CNF(:),LPC%BREAKUP_CNF(:),LPC%BREAKUP_CVF(:),NDC, &
                                        LPC%BREAKUP_GAMMA,LPC%BREAKUP_SIGMA,LPC%BREAKUP_DISTRIBUTION)
      ELSE
         RM=>RAMPS(LPC%BREAKUP_CNF_RAMP_INDEX)
         DD=RM%SPAN/NDC
         DO I=1,NDC
               DI=RM%T_MIN+(I-0.5_EB)*DD
               LPC%BREAKUP_R_CNF(I) = 1E-6_EB*0.5_EB*DI
               LPC%BREAKUP_CNF(I)   = EVALUATE_RAMP(DI,LPC%BREAKUP_CNF_RAMP_INDEX)
         ENDDO
         LPC%BREAKUP_CNF=LPC%BREAKUP_CNF/LPC%BREAKUP_CNF(NDC)
      ENDIF
   ENDIF

ENDDO PART_CLASS_LOOP

T_USED(8)=T_USED(8)+CURRENT_TIME()-TNOW
END SUBROUTINE GENERATE_PARTICLE_DISTRIBUTIONS


!> \brief Insert Lagrangian particles into the domain every time step

SUBROUTINE INSERT_ALL_PARTICLES(T,NM,DT)

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP,RANDOM_CHOICE
USE GEOMETRY_FUNCTIONS, ONLY: RANDOM_RECTANGLE,RANDOM_CONE,RANDOM_RING,CONE_MESH_INTERSECTION_VOLUME,UNIFORM_RING,&
                              RING_MESH_INTERSECTION_ARC
USE COMP_FUNCTIONS, ONLY: GET_FILE_NUMBER, SHUTDOWN
USE TRAN, ONLY: GET_IJK
USE DEVICE_VARIABLES
USE CONTROL_VARIABLES
REAL(EB), INTENT(IN) :: T,DT
INTEGER, INTENT(IN) :: NM
REAL     :: RN,RN2,RN3,INIT_CALLS
REAL(EB) :: PHI_RN,FLOW_RATE,THETA_RN,SPHI,CPHI,MASS_SUM,D_PRES_FACTOR, &
            STHETA,CTHETA,PWT0,PARTICLE_SPEED,SHIFT1,SHIFT2,XTMP,YTMP,ZTMP,VLEN, &
            TRIGT1,TRIGT2,TNOW,TSI,PIPE_PRESSURE,X1,X2,Y1,Y2,Z1,Z2, &
            ETA,ETA_MAX,ETA_MIN,XI,YJ,ZK,X_OFFSET,Y_OFFSET,Z_OFFSET, &
            VXMIN,VXMAX,VYMIN,VYMAX,VZMIN,VZMAX,VDX,VDY,VDZ,SF_NET_TIME(N_SURF),CLOCK_TEMP
REAL(EB), PARAMETER :: VENT_OFFSET=0.5
INTEGER :: IP,KS,II,JJ,KK,IC,IL,IU,ILPC,I_LP_ARR,DROP_SUM,IIG,JJG,KKG,IW,IOR,STRATUM,INIT_INDEX,ICF,ITS,ITERATIONS
INTEGER :: N,N_INSERT,ILAT,NEW_LP_INDEX,III,IOS,LU_VEG_IN,NVOX,VXI,K_LU,SF_N_INSERT(0:N_SURF)
INTEGER, ALLOCATABLE, DIMENSION(:) :: LP_INDEX_LOOKUP
LOGICAL :: INSERT_ANOTHER_BATCH
TYPE (MESH_TYPE), POINTER :: M
TYPE (PROPERTY_TYPE), POINTER :: PY
TYPE (TABLES_TYPE), POINTER :: TA
TYPE (DEVICE_TYPE), POINTER :: DV
TYPE (SURFACE_TYPE), POINTER :: SF
TYPE (LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP
TYPE (LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE (INITIALIZATION_TYPE), POINTER :: IN
TYPE (WALL_TYPE), POINTER :: WC
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE (BOUNDARY_ONE_D_TYPE), POINTER :: ONE_D
TYPE (BOUNDARY_PROP1_TYPE), POINTER :: B1
CHARACTER(MESSAGE_LENGTH) :: MESSAGE

IF (N_LAGRANGIAN_CLASSES==0) RETURN ! Don't waste time if no particles

TNOW=CURRENT_TIME()

CALL POINT_TO_MESH(NM)

M => MESHES(NM)

! For surfaces inject particles from pryolysis need to determine how many injections happen to split up the mass and enthalpy

SF_N_INSERT = 0
SF_NET_TIME = 0._EB
DO N=1,N_SURF
   SF => SURFACE(N)
   ILPC =  SF%PART_INDEX
   IF (ILPC < 1 .AND. SF%N_LPC == 0) CYCLE
   CLOCK_TEMP = SF%PARTICLE_INSERT_CLOCK(NM)
   DO
      SF_NET_TIME(N) = SF_NET_TIME(N) + SF%DT_INSERT
      CLOCK_TEMP = CLOCK_TEMP + SF%DT_INSERT
      IF (T<CLOCK_TEMP-TWENTY_EPSILON_EB) EXIT
   ENDDO
ENDDO

! Insert particles at spray nozzles (INSERT_SPRAY_PARTICLES), VENT surfaces (INSERT_VENT_PARTICLES), specified
! volumes (INSERT_VOLUMETRIC_PARTICLES), or HVAC ducts (INSERT_DUCT_PARTICLES). If the insertions are to be made according
! to a user-specified clock, allow the possibility via the OVERALL_INSERT_LOOP of inserting multiple sets of particles.

OVERALL_INSERT_LOOP: DO

   INSERT_ANOTHER_BATCH = .FALSE.

   ! Insert spray particles/droplets

   CALL INSERT_SPRAY_PARTICLES

   ! Insert particles at a solid boundary or vent.

   CALL INSERT_VENT_PARTICLES

   ! Insert particles within a volume specified by an INIT line.

   DO INIT_INDEX=1,N_INIT
      IN => INITIALIZATION(INIT_INDEX)
      IF (IN%INVOKED_BY_SURF) CYCLE
      X_OFFSET = 0._EB
      Y_OFFSET = 0._EB
      Z_OFFSET = 0._EB
      ! Check if INIT line links to a binary file of bulk density data
      IF (IN%BULK_DENSITY_FILE=='null') THEN
         CALL INSERT_VOLUMETRIC_PARTICLES
      ELSE
         IF (.NOT. IN%ALREADY_INSERTED(NM)) THEN
            ! Build out of blocks
            IN%SHAPE = 'BLOCK'
            LU_VEG_IN = GET_FILE_NUMBER()
            OPEN(UNIT=LU_VEG_IN,FILE=TRIM(IN%BULK_DENSITY_FILE),&
               STATUS='OLD',FORM='UNFORMATTED',ACTION='READ',IOSTAT=IOS)
            IF (IOS==0) THEN
               READ(LU_VEG_IN) VXMIN,VXMAX,VYMIN,VYMAX,VZMIN,VZMAX
               ! Skip if volume containing vegetation is entirely outside the current mesh
               IF (VXMIN>XF .OR. VXMAX<XS .OR. VYMIN>YF .OR. VYMAX<YS .OR. VZMIN>ZF .OR. VZMAX<ZS) THEN
                  CLOSE(LU_VEG_IN)
                  IN%ALREADY_INSERTED(NM)=.TRUE.
                  CLOSE(LU_VEG_IN)
                  CYCLE
               ENDIF
               ! Voxel resolution
               READ(LU_VEG_IN) VDX,VDY,VDZ
               ! Number of vegetation containing voxels
               READ(LU_VEG_IN) NVOX
               ! Create a pseudo-INIT block for each voxel
               VEG_INSERT_LOOP: DO VXI=1,NVOX
                  CALL INSERT_VOLUMETRIC_PARTICLES
               ENDDO VEG_INSERT_LOOP
               CLOSE(LU_VEG_IN)
               IN%ALREADY_INSERTED(NM) = .TRUE.
            ELSE
               WRITE(MESSAGE,'(A,I0,A,A,A)') 'ERROR: INIT ',INIT_INDEX,', could not read binary bulk density file ', &
                                         TRIM(IN%BULK_DENSITY_FILE),'. Check file exists.'
               CALL SHUTDOWN(MESSAGE,PROCESS_0_ONLY=.FALSE.); RETURN
            ENDIF
         ENDIF
      ENDIF
   ENDDO

   ! Insert volumetric particles that are invoked by a particular SURF type.

   IF (INIT_INVOKED_BY_SURF) THEN

      DO IW=1,N_INTERNAL_WALL_CELLS+N_EXTERNAL_WALL_CELLS
         WC => M%WALL(IW)
         BC => M%BOUNDARY_COORD(WC%BC_INDEX)
         SF => SURFACE(WC%SURF_INDEX)
         IF (BC%IOR==3 .AND. SF%INIT_INDICES(1)>0) THEN
            CALL RANDOM_NUMBER(RN)
            X_OFFSET = BC%X + (RN-0.5_FB)*DX(BC%IIG)
            CALL RANDOM_NUMBER(RN)
            Y_OFFSET = BC%Y + (RN-0.5_FB)*DY(BC%JJG)
            Z_OFFSET = BC%Z
            B1 => M%BOUNDARY_PROP1(WC%B1_INDEX)
            INIT_CALLS = REAL(SF%INIT_PER_AREA*B1%AREA)
            ITERATIONS = INT(INIT_CALLS)
            CALL RANDOM_NUMBER(RN)
            IF (RN<INIT_CALLS-ITERATIONS) ITERATIONS = ITERATIONS + 1
            DO ITS=1,ITERATIONS
               DO III=1,10
                  IF (SF%INIT_IDS(III)=='null') CYCLE
                  INIT_INDEX = SF%INIT_INDICES(III)
                  CALL INSERT_VOLUMETRIC_PARTICLES
               ENDDO
            ENDDO
         ENDIF
      ENDDO

      DO INIT_INDEX=1,N_INIT
         IF (INITIALIZATION(INIT_INDEX)%INVOKED_BY_SURF) INITIALIZATION(INIT_INDEX)%ALREADY_INSERTED = .TRUE.
      ENDDO

   ENDIF

   ! Insert particles in ducts

   IF (DUCT_HT) CALL INSERT_DUCT_PARTICLES

   ! Reset particle/PARTICLE insertion clocks

   DO N=1,N_INIT
      IN => INITIALIZATION(N)
      IF (IN%SINGLE_INSERTION) CYCLE
      IF (IN%DEVC_INDEX>0) THEN
         IF (.NOT.DEVICE(IN%DEVC_INDEX)%CURRENT_STATE) CYCLE
      ENDIF
      IF (IN%CTRL_INDEX>0) THEN
         IF (.NOT.CONTROL(IN%CTRL_INDEX)%CURRENT_STATE) CYCLE
      ENDIF      
      IF (T>=IN%PARTICLE_INSERT_CLOCK(NM)-TWENTY_EPSILON_EB) & 
         IN%PARTICLE_INSERT_CLOCK(NM) = IN%PARTICLE_INSERT_CLOCK(NM) + IN%DT_INSERT
      IF (T>=IN%PARTICLE_INSERT_CLOCK(NM)-TWENTY_EPSILON_EB) INSERT_ANOTHER_BATCH = .TRUE.
   ENDDO

   DO N=1,N_SURF
      SF => SURFACE(N)
      ILPC =  SF%PART_INDEX
      IF (ILPC < 1 .AND. SF%N_LPC == 0) CYCLE
      IF (T>=SF%PARTICLE_INSERT_CLOCK(NM)-TWENTY_EPSILON_EB) &
         SF%PARTICLE_INSERT_CLOCK(NM) = SF%PARTICLE_INSERT_CLOCK(NM) + SF%DT_INSERT
      IF (T>=SF%PARTICLE_INSERT_CLOCK(NM)-TWENTY_EPSILON_EB) INSERT_ANOTHER_BATCH = .TRUE.
   ENDDO

   IF (.NOT.INSERT_ANOTHER_BATCH) EXIT OVERALL_INSERT_LOOP

ENDDO OVERALL_INSERT_LOOP

! Re-inject falling Rayleigh-Taylor capillary drip droplets from bottom edges of Eulerian water films
IF (.NOT.INITIALIZATION_PHASE .AND. I_WATER>0 .AND. ANY(SURFACE(0:N_SURF)%WATER_SUPPRESSION_ACTIVE)) &
   CALL INSERT_EULERIAN_FILM_DRIPS

! Refresh MESH_POINTERS in case ALLOCATE_STORAGE grew LAGRANGIAN_PARTICLE / BOUNDARY_COORD / BOUNDARY_PROP1
CALL POINT_TO_MESH(NM)

! Compute initial particle CFL

IF (PARTICLE_CFL) THEN
   DO IP=1,NLP
      LP => M%LAGRANGIAN_PARTICLE(IP)
      LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
      IF (LPC%MASSLESS_TRACER .OR. LPC%MASSLESS_TARGET) CYCLE
      BC => M%BOUNDARY_COORD(LP%BC_INDEX)
      CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,II,JJ,KK)
      PART_UVWMAX = MAX(PART_UVWMAX,MAX(ABS(LP%U)*RDX(II),ABS(LP%V)*RDY(JJ),ABS(LP%W)*RDZ(KK)))
   ENDDO
ENDIF

! If any of the newly inserted particles finds itself in a neighboring mesh, set a flag to indicate that an MPI exchange must
! be done to transfer that particle to the MPI process that controls the neighboring mesh.

DO N=1,N_NEIGHBORING_MESHES
   IF (OMESH(NEIGHBORING_MESH(N))%PARTICLE_SEND_BUFFER%N_ITEMS>0) EXCHANGE_INSERTED_PARTICLES = .TRUE.
ENDDO

! Zero out particle mass and enthalpy for all 1D boundaries that have particles inserted into them if next
! timestep will be a new wall increment.

IF (WALL_COUNTER == WALL_INCREMENT - 1) THEN

   DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      IF (SF_N_INSERT(WALL(IW)%SURF_INDEX)>0) THEN
         M%BOUNDARY_ONE_D(WALL(IW)%OD_INDEX)%PART_MASS = 0._EB
         M%BOUNDARY_ONE_D(WALL(IW)%OD_INDEX)%PART_ENTHALPY = 0._EB
      ENDIF
   ENDDO

   DO ICF=INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
      IF (SF_N_INSERT(CFACE(ICF)%SURF_INDEX)>0) THEN
         M%BOUNDARY_ONE_D(CFACE(ICF)%OD_INDEX)%PART_MASS = 0._EB
         M%BOUNDARY_ONE_D(CFACE(ICF)%OD_INDEX)%PART_ENTHALPY = 0._EB
      ENDIF
   ENDDO

ENDIF

T_USED(8)=T_USED(8)+CURRENT_TIME()-TNOW

CONTAINS


!> \brief Insert droplets for sprinklers and nozzles

SUBROUTINE INSERT_SPRAY_PARTICLES

USE MEMORY_FUNCTIONS, ONLY: ALLOCATE_STORAGE
INTEGER :: I,OI,COUNTER

! Loop over all devices, but look for sprinklers or nozzles. Count actuated sprinklers for output purposes.

N_ACTUATED_SPRINKLERS = 0

SPRINKLER_INSERT_LOOP: DO KS=1,N_DEVC

   DV => DEVICE(KS)
   PY => PROPERTY(DV%PROP_INDEX)
   IF (PY%PART_ID == 'null')  CYCLE SPRINKLER_INSERT_LOOP
   IF (.NOT.DV%CURRENT_STATE) CYCLE SPRINKLER_INSERT_LOOP
   IF (PY%QUANTITY=='SPRINKLER LINK TEMPERATURE') N_ACTUATED_SPRINKLERS = N_ACTUATED_SPRINKLERS + 1

   IF (DV%MESH/=NM)           CYCLE SPRINKLER_INSERT_LOOP

   LPC=>LAGRANGIAN_PARTICLE_CLASS(PY%PART_INDEX)

   IF (ABS(DV%T_CHANGE-T)<=TWENTY_EPSILON_EB) THEN
      DV%T = T
      CYCLE SPRINKLER_INSERT_LOOP
   ENDIF

   N_INSERT = NINT(REAL(PY%PARTICLES_PER_SECOND,EB)*(T-DV%T))

   IF (N_INSERT<1) CYCLE SPRINKLER_INSERT_LOOP

   ! Determine sprinkler/nozzle flow rate

   IF (ABS(T_BEGIN-DV%T_CHANGE)<=TWENTY_EPSILON_EB .AND. PY%FLOW_RAMP_INDEX>=1) THEN
      TSI = T
   ELSE
      TSI = T - DV%T_CHANGE
   ENDIF

   IF (PY%MASS_FLOW_RATE > 0._EB) THEN
      FLOW_RATE = PY%MASS_FLOW_RATE ! kg/s
      PIPE_PRESSURE = 1.0_EB
      D_PRES_FACTOR = 1.0_EB
   ELSE
      IF (PY%PRESSURE_RAMP_INDEX>0) THEN
         PIPE_PRESSURE = EVALUATE_RAMP(REAL(DEVC_PIPE_OPERATING(DV%PIPE_INDEX),EB),PY%PRESSURE_RAMP_INDEX)
         D_PRES_FACTOR = (PY%OPERATING_PRESSURE/PIPE_PRESSURE)**ONTH
         FLOW_RATE = PY%K_FACTOR*SQRT(PIPE_PRESSURE)
      ELSE
         PIPE_PRESSURE = PY%OPERATING_PRESSURE
         D_PRES_FACTOR = 1.0_EB
         FLOW_RATE = PY%FLOW_RATE
      ENDIF
      FLOW_RATE = FLOW_RATE*LPC%DENSITY/1000._EB/60._EB ! convert from L/min to kg/s
   ENDIF

   FLOW_RATE = EVALUATE_RAMP(TSI,PY%FLOW_RAMP_INDEX,TAU=PY%FLOW_TAU)*FLOW_RATE ! kg/s

   IF (FLOW_RATE <= TWENTY_EPSILON_EB) THEN
      DV%T = T
      CYCLE SPRINKLER_INSERT_LOOP
   ENDIF

   ! Direction initialization stuff

   OI = DV%ORIENTATION_INDEX
   TRIGT1 = ACOS(MAX(-1._EB,MIN(1._EB,-ORIENTATION_VECTOR(3,OI))))
   IF (ABS(ORIENTATION_VECTOR(2,OI))<=TWENTY_EPSILON_EB) THEN
      TRIGT2 = ACOS(1._EB)
   ELSE
      TRIGT2 = ACOS(MAX(-1._EB,MIN(1._EB, &
         ABS(ORIENTATION_VECTOR(1,OI))/SQRT(ORIENTATION_VECTOR(1,OI)**2+ORIENTATION_VECTOR(2,OI)**2))))
   ENDIF

   ! PARTICLE insertion loop

   MASS_SUM = 0._EB
   DROP_SUM = 0

   ALLOCATE(LP_INDEX_LOOKUP(N_INSERT))
   LP_INDEX_LOOKUP = 0

   PARTICLE_INSERT_LOOP: DO I=1,N_INSERT

      ! Insert a single particle

      IF (NLP+1>MAXIMUM_PARTICLES) THEN
         CALL REMOVE_OLDEST_PARTICLE(NM,PY%PART_INDEX,NLP,NEW_LP_INDEX)
         IF (NEW_LP_INDEX<=0) EXIT PARTICLE_INSERT_LOOP
         DO K_LU=1,I-1
            IF (LP_INDEX_LOOKUP(K_LU)==NEW_LP_INDEX) THEN
               LP_INDEX_LOOKUP(K_LU) = 0
            ELSEIF (LP_INDEX_LOOKUP(K_LU)==NLP) THEN
               LP_INDEX_LOOKUP(K_LU) = NEW_LP_INDEX
            ENDIF
         ENDDO
      ELSE
         NLP = NLP+1
      ENDIF
      LP_INDEX_LOOKUP(I) = NLP

      CALL ALLOCATE_STORAGE(NM,LP_INDEX=NLP,LPC_INDEX=PY%PART_INDEX,SURF_INDEX=LPC%SURF_INDEX)

      LAGRANGIAN_PARTICLE => MESHES(NM)%LAGRANGIAN_PARTICLE
      LP=>LAGRANGIAN_PARTICLE(NLP)
      LP%CLASS_INDEX = PY%PART_INDEX

      BC=>MESHES(NM)%BOUNDARY_COORD(LP%BC_INDEX)

      ! Set PARTICLE properties

      PARTICLE_TAG = PARTICLE_TAG + NMESHES
      LP%TAG = PARTICLE_TAG
      LP%T_INSERT = T

      ! Randomly choose particle direction angles, theta and phi
      
      COUNTER = 0

      CHOOSE_COORDS: DO
         PICK_PATTERN: IF(PY%SPRAY_PATTERN_INDEX>0) THEN ! Use spray pattern table
            TA => TABLES(PY%SPRAY_PATTERN_INDEX)
            CALL RANDOM_NUMBER(RN)
            FIND_ROW: DO II=1,TA%NUMBER_ROWS
               IF (REAL(RN,EB)>PY%TABLE_ROW(II)) CYCLE FIND_ROW
               EXIT FIND_ROW
            ENDDO FIND_ROW
            CALL RANDOM_NUMBER(RN)
            ETA_MAX=0.5_EB*(COS(TA%TABLE_DATA(II,1))+1._EB)
            ETA_MIN=0.5_EB*(COS(TA%TABLE_DATA(II,2))+1._EB)
            ETA=ETA_MIN+(ETA_MAX-ETA_MIN)*REAL(RN,EB)
            THETA_RN=ACOS(MAX(-1._EB,MIN(1._EB,2._EB*ETA-1._EB)))
            CALL RANDOM_NUMBER(RN)
            PHI_RN = TA%TABLE_DATA(II,3) + REAL(RN,EB)*(TA%TABLE_DATA(II,4)-TA%TABLE_DATA(II,3))

            IF (PY%PRESSURE_RAMP_INDEX>0) THEN
               PARTICLE_SPEED = PY%V_FACTOR(II)*SQRT(PIPE_PRESSURE)
            ELSE
               PARTICLE_SPEED = TA%TABLE_DATA(II,5)
            ENDIF
         ELSE PICK_PATTERN ! Use conical spray
            CALL RANDOM_CHOICE(PY%SPRAY_LON_CDF(:),PY%SPRAY_LON,NDC2,PHI_RN)
            ILAT=MINLOC(ABS(PY%SPRAY_LON-PHI_RN),1)-1
            IF (PY%WEBER_SPRAY_ACTIVE .AND. PY%CORE_MASS_FRACTION > TWENTY_EPSILON_EB .AND. &
                .NOT.PY%USER_HAS_SPRAY_SHAPE) THEN
               CALL RANDOM_NUMBER(RN)
               IF (REAL(RN,EB) < PY%CORE_MASS_FRACTION) THEN
                  CALL RANDOM_NUMBER(RN2)
                  ETA_MAX  = COS(MAX(0._EB, PY%SPRAY_ANGLE(1,1)))
                  ETA_MIN  = COS(MAX(PY%SPRAY_ANGLE(1,1) + 0.01_EB, PY%CORE_MAX_ANGLE))
                  THETA_RN = ACOS(MAX(-1._EB, MIN(1._EB, ETA_MIN + REAL(RN2,EB)*(ETA_MAX - ETA_MIN))))
               ELSE
                  CALL RANDOM_NUMBER(RN2)
                  ETA_MAX  = COS(MAX(PY%SPRAY_ANGLE(1,1), PY%CORE_MAX_ANGLE))
                  ETA_MIN  = COS(MAX(MAX(PY%SPRAY_ANGLE(1,1), PY%CORE_MAX_ANGLE) + 0.02_EB, PY%SPRAY_ANGLE(2,1)))
                  THETA_RN = ACOS(MAX(-1._EB, MIN(1._EB, ETA_MIN + REAL(RN2,EB)*(ETA_MAX - ETA_MIN))))
               ENDIF
            ELSE
               CALL RANDOM_CHOICE(PY%SPRAY_LAT_CDF(:,ILAT),PY%SPRAY_LAT,NDC2,THETA_RN)
            ENDIF
            IF (PY%PRESSURE_RAMP_INDEX>0) THEN
               PARTICLE_SPEED = PY%V_FACTOR(1)*SQRT(PIPE_PRESSURE)
            ELSE
               PARTICLE_SPEED = PY%PARTICLE_VELOCITY
            ENDIF
         ENDIF PICK_PATTERN

         PHI_RN = PHI_RN + DV%ROTATION  ! Adjust for rotation of head by rotating about z-axis

         !  Adjust for tilt of sprinkler pipe

         SPHI   = SIN(PHI_RN)
         CPHI   = COS(PHI_RN)
         STHETA = SIN(THETA_RN)
         CTHETA = COS(THETA_RN)
         XTMP   = STHETA*CPHI
         YTMP   = STHETA*SPHI
         ZTMP   = -CTHETA

         ! First rotate about y-axis away from x-axis

         VLEN   = SQRT(XTMP**2+ZTMP**2)
         IF (VLEN > TWENTY_EPSILON_EB) THEN
            SHIFT1 = ACOS(MIN(1._EB,ABS(XTMP)/VLEN))
         ELSE
            SHIFT1 = 0._EB
         ENDIF
            SELECT CASE(INT(SIGN(1._EB,ZTMP)))
            CASE (-1)
               IF (XTMP<0) SHIFT1 = PI-SHIFT1
            CASE ( 1)
            SELECT CASE(INT(SIGN(1._EB,XTMP)))
               CASE (-1)
                  SHIFT1 = SHIFT1+PI
               CASE ( 1)
                  SHIFT1 = TWOPI - SHIFT1
            END SELECT
         END SELECT

         SHIFT1 = SHIFT1 + TRIGT1
         XTMP = VLEN * COS(SHIFT1)
         ZTMP = -VLEN * SIN(SHIFT1)

         ! Second rotate about z-axis away from x-axis

         VLEN   = SQRT(XTMP**2+YTMP**2)
         IF (VLEN > TWENTY_EPSILON_EB) THEN
            SHIFT1 = ACOS(MIN(1._EB,ABS(XTMP)/VLEN))
         ELSE
            SHIFT1 = 0._EB
         ENDIF
         SELECT CASE(INT(SIGN(1._EB,YTMP)))
            CASE ( 1)
               IF (XTMP<0) SHIFT1 = PI-SHIFT1
            CASE (-1)
            SELECT CASE(INT(SIGN(1._EB,XTMP)))
               CASE (-1)
                  SHIFT1 = SHIFT1+PI
               CASE ( 1)
                  SHIFT1 = TWOPI - SHIFT1
            END SELECT
         END SELECT

         SHIFT2 = TRIGT2
         OI = DV%ORIENTATION_INDEX
         SELECT CASE(INT(SIGN(1._EB,ORIENTATION_VECTOR(1,OI))))
            CASE (-1)
               IF (ORIENTATION_VECTOR(2,OI)>0) SHIFT2 = TWOPI - SHIFT2
            CASE ( 1)
            SELECT CASE(INT(SIGN(1._EB,ORIENTATION_VECTOR(2,OI))))
               CASE (-1)
                  SHIFT2 = PI-SHIFT2
               CASE ( 1)
                  SHIFT2 = SHIFT2+ PI
            END SELECT
         END SELECT
         SHIFT1=SHIFT1+SHIFT2
         XTMP = VLEN * COS(SHIFT1)
         YTMP = VLEN * SIN(SHIFT1)

         ! Compute initial position and velocity of PARTICLEs

         LP%U = PARTICLE_SPEED*XTMP
         LP%V = PARTICLE_SPEED*YTMP
         LP%W = PARTICLE_SPEED*ZTMP
         BC%X = DV%X + PY%OFFSET*XTMP
         BC%Y = DV%Y + PY%OFFSET*YTMP
         BC%Z = DV%Z + PY%OFFSET*ZTMP
         IF (TWO_D) THEN
            LP%V = 0._EB
            BC%Y = DV%Y
         ENDIF
         BC%IOR = 0

         ! If the particle position is outside the current mesh, exit the loop and the particle will be sent to another mesh
         ! or eliminated by the call to REMOVE_PARTICLES at the end of the subroutine.

         IF (BC%X<=XS .OR. BC%X>=XF .OR. BC%Y<=YS .OR. BC%Y>=YF .OR. BC%Z<=ZS .OR. BC%Z>=ZF) THEN
            EXIT CHOOSE_COORDS
         ELSE
            CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,II,JJ,KK)
            IC = CELL_INDEX(II,JJ,KK)
            BC%IIG = II; BC%JJG = JJ; BC%KKG = KK
            BC%II  = II; BC%JJ  = JJ; BC%KK  = KK
            COUNTER = COUNTER + 1
            IF (COUNTER > 1000) THEN
               WRITE(MESSAGE,'(A,A,A)') 'ERROR: Check position of DEVC ',TRIM(DV%ID),&
                  '.  Too many particle insertion attempts fail solid cell check,'
               CALL SHUTDOWN(MESSAGE,PROCESS_0_ONLY=.FALSE.)
               RETURN
            ENDIF
            IF (.NOT.CELL(IC)%SOLID) EXIT CHOOSE_COORDS
         ENDIF

      ENDDO CHOOSE_COORDS

      ! Randomly choose PARTICLE size according to Cumulative Distribution Function (CDF)

      CALL INITIALIZE_SINGLE_PARTICLE

      ! Adjust particle size to account for pressure dependence of nozzle

      IF (LPC%LIQUID_DROPLET) THEN
         LP%RADIUS = LP%RADIUS*D_PRES_FACTOR
         LP%MASS   = LP%MASS*D_PRES_FACTOR**3
      ENDIF

      ! Sum up mass of liquid being introduced

      MASS_SUM = MASS_SUM + LP%PWT*LP%MASS
      DROP_SUM = DROP_SUM + 1

   ENDDO PARTICLE_INSERT_LOOP

   ! Compute weighting factor for the PARTICLEs just inserted

   IF (DROP_SUM > 0) THEN
      IF (LPC%LIQUID_DROPLET) THEN
         PWT0 = LPC%N_STRATA*FLOW_RATE/(LPC%DENSITY*LPC%MEAN_DROPLET_VOLUME*REAL(PY%PARTICLES_PER_SECOND,EB))/D_PRES_FACTOR**3
      ELSE
         PWT0 = FLOW_RATE*REAL(DROP_SUM,EB)/(MASS_SUM*REAL(PY%PARTICLES_PER_SECOND,EB))
      ENDIF
      DO I=1,N_INSERT
         N = LP_INDEX_LOOKUP(I)
         IF (N<=0) CYCLE
         LAGRANGIAN_PARTICLE(N)%PWT = LAGRANGIAN_PARTICLE(N)%PWT * PWT0
      ENDDO
   ENDIF

   DEALLOCATE(LP_INDEX_LOOKUP)

   ! Indicate that PARTICLEs from this device have been inserted at this time T

   DV%T = T

ENDDO SPRINKLER_INSERT_LOOP

! There might be particles that were inserted outside the current mesh. Either remove them or transfer them to another mesh.

CALL REMOVE_PARTICLES(T,NM)

END SUBROUTINE INSERT_SPRAY_PARTICLES


!> \brief Loop through all boundary cells and insert particles if appropriate

SUBROUTINE INSERT_VENT_PARTICLES

DO IW=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   CALL PARTICLE_FACE_INSERT(WALL_INDEX=IW)
ENDDO

DO ICF=INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
   CALL PARTICLE_FACE_INSERT(CFACE_INDEX=ICF)
ENDDO

END SUBROUTINE INSERT_VENT_PARTICLES


!> \brief Spawn falling Lagrangian water droplets from bottom-edge runoff accumulated by the Eulerian wall-film solver

SUBROUTINE INSERT_EULERIAN_FILM_DRIPS

USE MEMORY_FUNCTIONS, ONLY: ALLOCATE_STORAGE
INTEGER :: IW_D,ILPC_W,NEW_IDX,IC_D,N_DRIP_INS,IDRIP,IW_BOT,IDIR_D,I_ND,J_ND,IC_ND,IW_ND,OPEN_DIR,N_CLS,IW_BLK_D,&
           NOM_D,IIO_D,JJO_D,KKO_D,IW_O_FL
INTEGER, PARAMETER :: DI_DRIP(4)=(/1,-1,0,0/), DJ_DRIP(4)=(/0,0,1,-1/), IOR_DRIP(4)=(/1,-1,2,-2/)
REAL :: RN_D
REAL(EB) :: R_DRIP,M_PARCEL_MIN,M_SINGLE_DRIP,PWT_DRIP,X_SPAWN,Y_SPAWN,Z_SPAWN,U_SPAWN,V_SPAWN,W_SPAWN,XI_D,YJ_D,ZK_D,&
            TMP_FILM_D
LOGICAL :: INSERTED_ANY,SEAM_BELOW,CAN_SPAWN_DRIP
TYPE(WALL_TYPE), POINTER :: WC_D
TYPE(SURFACE_TYPE), POINTER :: SF_D
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: LP_B1_D
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2_D
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC_D,LP_BC_D
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC_W
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP_D

ILPC_W = 0
IF (I_WATER <= 0) RETURN
DO N_CLS=1,N_LAGRANGIAN_CLASSES
   IF (LAGRANGIAN_PARTICLE_CLASS(N_CLS)%LIQUID_DROPLET .AND. LAGRANGIAN_PARTICLE_CLASS(N_CLS)%Z_INDEX==I_WATER) THEN
      ILPC_W = N_CLS
      EXIT
   ENDIF
ENDDO
IF (ILPC_W <= 0) RETURN
LPC_W => LAGRANGIAN_PARTICLE_CLASS(ILPC_W)

IF (LPC_W%DRIP_DIAMETER > 0._EB) THEN
   R_DRIP = 0.5_EB * LPC_W%DRIP_DIAMETER
ELSE
   R_DRIP = MIN(2.0E-3_EB, MAX(0.5E-3_EB, 0.5_EB*LPC_W%DIAMETER))
ENDIF
M_SINGLE_DRIP = FOTHPI * LPC_W%DENSITY * R_DRIP**3
M_PARCEL_MIN  = MAX(1.E-6_EB, 5._EB * M_SINGLE_DRIP)
INSERTED_ANY  = .FALSE.

DO IW_D=1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
   WC_D => MESHES(NM)%WALL(IW_D)
   IF (WC_D%BOUNDARY_TYPE /= SOLID_BOUNDARY .OR. WC_D%B2_INDEX <= 0) CYCLE
   SF_D => SURFACE(WC_D%SURF_INDEX)
   IF (.NOT.SF_D%WATER_SUPPRESSION_ACTIVE .OR. SF_D%WALL_WATER_MODEL /= WALL_WATER_EULERIAN) CYCLE
   B2_D => MESHES(NM)%BOUNDARY_PROP2(WC_D%B2_INDEX)
   IF (B2_D%M_DRIP_ACCUM < M_PARCEL_MIN) CYCLE
   BC_D => MESHES(NM)%BOUNDARY_COORD(WC_D%BC_INDEX)
   SEAM_BELOW     = .FALSE.
   CAN_SPAWN_DRIP = .FALSE.
   X_SPAWN        = BC_D%X
   Y_SPAWN        = BC_D%Y
   Z_SPAWN        = BC_D%Z
   U_SPAWN        = 0._EB
   V_SPAWN        = 0._EB
   W_SPAWN        = -0.25_EB

   IF (BC_D%IOR == -3) THEN
      ! Downward-facing ceiling/underside pendant drip directly into gas cell (IIG, JJG, KKG) below ceiling
      IF (BC_D%IIG>=1 .AND. BC_D%IIG<=IBAR .AND. BC_D%JJG>=1 .AND. BC_D%JJG<=JBAR .AND. &
          BC_D%KKG>=1 .AND. BC_D%KKG<=KBAR) THEN
         IF (.NOT.CELL(CELL_INDEX(BC_D%IIG,BC_D%JJG,BC_D%KKG))%SOLID) THEN
            X_SPAWN        = XC(BC_D%IIG)
            Y_SPAWN        = YC(BC_D%JJG)
            Z_SPAWN        = Z(BC_D%KKG) - 0.08_EB*DZ(BC_D%KKG)
            CAN_SPAWN_DRIP = .TRUE.
         ENDIF
      ENDIF
   ELSEIF (BC_D%IOR == 3) THEN
      ! Upward-facing OBST top perimeter edge: find an open adjacent gas cell off the edge to drop into
      OPEN_DIR = 0
      DO IDIR_D=1,4
         IW_BLK_D = CELL(CELL_INDEX(BC_D%IIG,BC_D%JJG,BC_D%KKG))%WALL_INDEX(IOR_DRIP(IDIR_D))
         IF (IW_BLK_D > 0) THEN
            IF (MESHES(NM)%WALL(IW_BLK_D)%BOUNDARY_TYPE == SOLID_BOUNDARY .OR. &
                MESHES(NM)%WALL(IW_BLK_D)%BOUNDARY_TYPE == MIRROR_BOUNDARY .OR. &
                MESHES(NM)%WALL(IW_BLK_D)%BOUNDARY_TYPE == PERIODIC_BOUNDARY) CYCLE
         ENDIF
         I_ND = BC_D%IIG + DI_DRIP(IDIR_D)
         J_ND = BC_D%JJG + DJ_DRIP(IDIR_D)
         IF (I_ND>=1 .AND. I_ND<=IBAR .AND. J_ND>=1 .AND. J_ND<=JBAR) THEN
            IC_ND = CELL_INDEX(I_ND, J_ND, BC_D%KKG)
            IF (.NOT.CELL(IC_ND)%SOLID) THEN
               IW_ND = CELL(IC_ND)%WALL_INDEX(-3)
               IF (IW_ND <= 0) THEN
                  OPEN_DIR = IDIR_D ; EXIT
               ELSEIF (MESHES(NM)%WALL(IW_ND)%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY .OR. &
                       MESHES(NM)%WALL(IW_ND)%BOUNDARY_TYPE == NULL_BOUNDARY) THEN
                  OPEN_DIR = IDIR_D ; EXIT
               ENDIF
            ENDIF
         ENDIF
      ENDDO
      IF (OPEN_DIR > 0) THEN
         I_ND = BC_D%IIG + DI_DRIP(OPEN_DIR)
         J_ND = BC_D%JJG + DJ_DRIP(OPEN_DIR)
         X_SPAWN = XC(BC_D%IIG)
         Y_SPAWN = YC(BC_D%JJG)
         SELECT CASE(OPEN_DIR)
            CASE(1) ; X_SPAWN = X(BC_D%IIG)   + 0.08_EB*DX(I_ND)
            CASE(2) ; X_SPAWN = X(BC_D%IIG-1) - 0.08_EB*DX(I_ND)
            CASE(3) ; Y_SPAWN = Y(BC_D%JJG)   + 0.08_EB*DY(J_ND)
            CASE(4) ; Y_SPAWN = Y(BC_D%JJG-1) - 0.08_EB*DY(J_ND)
         END SELECT
         IF (BC_D%KKG > 1) THEN
            IF (.NOT.CELL(CELL_INDEX(I_ND, J_ND, BC_D%KKG-1))%SOLID) THEN
               Z_SPAWN = Z(BC_D%KKG-1) - 0.06_EB*DZ(BC_D%KKG-1)
            ELSE
               Z_SPAWN = Z(BC_D%KKG-1) + 0.06_EB*DZ(BC_D%KKG)
            ENDIF
         ELSE
            Z_SPAWN = Z(0) + 0.06_EB*DZ(1)
         ENDIF
         CAN_SPAWN_DRIP = .TRUE.
      ELSEIF (BC_D%KKG > 1) THEN
         ! Check for OBST cliff edge coinciding with an X/Y INTERPOLATED_BOUNDARY seam
         DO IDIR_D=1,4
            IW_BLK_D = CELL(CELL_INDEX(BC_D%IIG,BC_D%JJG,BC_D%KKG))%WALL_INDEX(IOR_DRIP(IDIR_D))
            IF (IW_BLK_D > 0 .AND. IW_BLK_D <= N_EXTERNAL_WALL_CELLS) THEN
               IF (MESHES(NM)%WALL(IW_BLK_D)%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) THEN
                  NOM_D = EXTERNAL_WALL(IW_BLK_D)%NOM
                  IF (NOM_D > 0) THEN
                     IIO_D = EXTERNAL_WALL(IW_BLK_D)%IIO_MIN
                     JJO_D = EXTERNAL_WALL(IW_BLK_D)%JJO_MIN
                     KKO_D = EXTERNAL_WALL(IW_BLK_D)%KKO_MIN
                     IF (KKO_D > 1) THEN
                        DRIP_CLIFF_CHK: BLOCK
                           LOGICAL :: OPEN_CLIFF_D
                           INTEGER :: IOB_D
                           TYPE(MESH_TYPE), POINTER :: M_ND
                           TYPE(OBSTRUCTION_TYPE), POINTER :: OB_D
                           OPEN_CLIFF_D = .FALSE.
                           M_ND => MESHES(NOM_D)
                           IF (ALLOCATED(M_ND%CELL) .AND. ALLOCATED(M_ND%CELL_INDEX) .AND. &
                               ALLOCATED(M_ND%WALL)) THEN
                              IF (.NOT.M_ND%CELL(M_ND%CELL_INDEX(IIO_D,JJO_D,KKO_D))%SOLID .AND. &
                                  .NOT.M_ND%CELL(M_ND%CELL_INDEX(IIO_D,JJO_D,KKO_D-1))%SOLID) THEN
                                 IW_O_FL = M_ND%CELL(M_ND%CELL_INDEX(IIO_D,JJO_D,KKO_D))%WALL_INDEX(-3)
                                 OPEN_CLIFF_D = .TRUE.
                                 IF (IW_O_FL > 0) THEN
                                    IF (M_ND%WALL(IW_O_FL)%BOUNDARY_TYPE == SOLID_BOUNDARY) OPEN_CLIFF_D = .FALSE.
                                 ENDIF
                              ENDIF
                           ELSEIF (ALLOCATED(M_ND%OBSTRUCTION)) THEN
                              OPEN_CLIFF_D = .TRUE.
                              DO IOB_D=1,M_ND%N_OBST
                                 OB_D => M_ND%OBSTRUCTION(IOB_D)
                                 IF (OB_D%HIDDEN .OR. OB_D%MASS <= 0._EB) CYCLE
                                 IF (IIO_D >= OB_D%I1 + 1 .AND. IIO_D <= OB_D%I2 .AND. &
                                     JJO_D >= OB_D%J1 + 1 .AND. JJO_D <= OB_D%J2) THEN
                                    IF ((KKO_D >= OB_D%K1 + 1 .AND. KKO_D <= OB_D%K2) .OR. &
                                        (KKO_D - 1 >= OB_D%K1 + 1 .AND. KKO_D - 1 <= OB_D%K2) .OR. &
                                        (OB_D%K1 == OB_D%K2 .AND. OB_D%K1 == KKO_D - 1)) THEN
                                       OPEN_CLIFF_D = .FALSE.
                                       EXIT
                                    ENDIF
                                 ENDIF
                              ENDDO
                           ENDIF
                           IF (OPEN_CLIFF_D) THEN
                              X_SPAWN = XC(BC_D%IIG)
                              Y_SPAWN = YC(BC_D%JJG)
                              Z_SPAWN = Z(BC_D%KKG-1) + 0.05_EB*DZ(BC_D%KKG)
                              SELECT CASE(IDIR_D)
                                 CASE(1) ; X_SPAWN = X(BC_D%IIG)   - 0.02_EB*DX(BC_D%IIG) ; U_SPAWN =  0.25_EB
                                 CASE(2) ; X_SPAWN = X(BC_D%IIG-1) + 0.02_EB*DX(BC_D%IIG) ; U_SPAWN = -0.25_EB
                                 CASE(3) ; Y_SPAWN = Y(BC_D%JJG)   - 0.02_EB*DY(BC_D%JJG) ; V_SPAWN =  0.25_EB
                                 CASE(4) ; Y_SPAWN = Y(BC_D%JJG-1) + 0.02_EB*DY(BC_D%JJG) ; V_SPAWN = -0.25_EB
                              END SELECT
                              CAN_SPAWN_DRIP = .TRUE.
                           ENDIF
                        END BLOCK DRIP_CLIFF_CHK
                        IF (CAN_SPAWN_DRIP) EXIT
                     ENDIF
                  ENDIF
               ENDIF
            ENDIF
         ENDDO
         ! Zero-thickness interior baffle plate without solid cell at KKG-1
         IF (.NOT.CAN_SPAWN_DRIP .AND. .NOT.CELL(CELL_INDEX(BC_D%IIG, BC_D%JJG, BC_D%KKG-1))%SOLID) THEN
            X_SPAWN        = XC(BC_D%IIG)
            Y_SPAWN        = YC(BC_D%JJG)
            Z_SPAWN        = Z(BC_D%KKG-1) - 0.08_EB*DZ(BC_D%KKG-1)
            CAN_SPAWN_DRIP = .TRUE.
         ENDIF
      ENDIF
   ELSE
      ! Vertical wall cell (IOR = +-1, +-2)
      SELECT CASE(BC_D%IOR)
         CASE( 1) ; X_SPAWN = X(BC_D%IIG-1) + 0.12_EB*DX(BC_D%IIG)
         CASE(-1) ; X_SPAWN = X(BC_D%IIG)   - 0.12_EB*DX(BC_D%IIG)
         CASE( 2) ; Y_SPAWN = Y(BC_D%JJG-1) + 0.12_EB*DY(BC_D%JJG)
         CASE(-2) ; Y_SPAWN = Y(BC_D%JJG)   - 0.12_EB*DY(BC_D%JJG)
      END SELECT
      IF (BC_D%KKG <= 1) THEN
         IW_BOT = CELL(CELL_INDEX(BC_D%IIG, BC_D%JJG, 1))%WALL_INDEX(-3)
         IF (IW_BOT > 0) THEN
            IF (MESHES(NM)%WALL(IW_BOT)%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) SEAM_BELOW = .TRUE.
         ENDIF
         IF (SEAM_BELOW) THEN
            SELECT CASE(BC_D%IOR)
               CASE( 1) ; U_SPAWN = -0.06_EB
               CASE(-1) ; U_SPAWN =  0.06_EB
               CASE( 2) ; V_SPAWN = -0.06_EB
               CASE(-2) ; V_SPAWN =  0.06_EB
            END SELECT
         ENDIF
         Z_SPAWN        = Z(0) + 0.05_EB*DZ(1)
         W_SPAWN        = -0.35_EB
         CAN_SPAWN_DRIP = .TRUE.
      ELSE
         IC_D = CELL_INDEX(BC_D%IIG, BC_D%JJG, BC_D%KKG-1)
         IF (.NOT.CELL(IC_D)%SOLID) THEN
            Z_SPAWN        = Z(BC_D%KKG-1) - 0.10_EB*DZ(BC_D%KKG-1)
            CAN_SPAWN_DRIP = .TRUE.
         ELSE
            ! Ledge below has non-suppression SURF: deposit parcel onto ledge top at Z(KKG-1)+0.05*DZ(KKG)
            Z_SPAWN        = Z(BC_D%KKG-1) + 0.05_EB*DZ(BC_D%KKG)
            W_SPAWN        = -0.35_EB
            CAN_SPAWN_DRIP = .TRUE.
         ENDIF
      ENDIF
   ENDIF
   IF (.NOT.CAN_SPAWN_DRIP) CYCLE

   N_DRIP_INS = 1
   PWT_DRIP   = B2_D%M_DRIP_ACCUM / MAX(M_SINGLE_DRIP, TWENTY_EPSILON_EB)
   TMP_FILM_D = MIN(373.15_EB, MAX(273.15_EB, B2_D%TMP_WATER_FILM))

   DO IDRIP=1,N_DRIP_INS
      IF (NLP+1 > MAXIMUM_PARTICLES) THEN
         CALL REMOVE_OLDEST_PARTICLE(NM,ILPC_W,NLP,NEW_IDX)
         IF (NEW_IDX <= 0) EXIT
      ELSE
         NLP = NLP + 1
      ENDIF
      B2_D%M_DRIP_ACCUM = 0._EB
      CALL ALLOCATE_STORAGE(NM,LP_INDEX=NLP,LPC_INDEX=ILPC_W,SURF_INDEX=LPC_W%SURF_INDEX)
      LAGRANGIAN_PARTICLE => MESHES(NM)%LAGRANGIAN_PARTICLE
      BOUNDARY_COORD      => MESHES(NM)%BOUNDARY_COORD
      BOUNDARY_PROP1      => MESHES(NM)%BOUNDARY_PROP1
      BOUNDARY_PROP2      => MESHES(NM)%BOUNDARY_PROP2
      LP_D    => LAGRANGIAN_PARTICLE(NLP)
      LP_BC_D => BOUNDARY_COORD(LP_D%BC_INDEX)
      LP_B1_D => BOUNDARY_PROP1(LP_D%B1_INDEX)
      PARTICLE_TAG    = PARTICLE_TAG + NMESHES
      LP_D%TAG        = PARTICLE_TAG
      LP_D%CLASS_INDEX= ILPC_W
      LP_D%T_INSERT   = T
      LP_D%RADIUS     = R_DRIP
      LP_D%MASS       = M_SINGLE_DRIP
      LP_D%PWT        = PWT_DRIP
      LP_D%WALL_INDEX = 0
      LP_D%CFACE_INDEX= 0
      LP_D%SPLAT      = .FALSE.
      LP_D%T_BREAKUP  = 0._EB
      CALL RANDOM_NUMBER(RN_D)
      LP_D%SHOW       = (REAL(RN_D,EB) < 1._EB/REAL(MAX(1,LPC_W%SAMPLING_FACTOR),EB))
      LP_D%U          = U_SPAWN
      LP_D%V          = V_SPAWN
      LP_D%W          = W_SPAWN
      LP_BC_D%IOR     = 0
      LP_BC_D%X       = X_SPAWN
      LP_BC_D%Y       = Y_SPAWN
      LP_BC_D%Z       = Z_SPAWN
      CALL GET_IJK(LP_BC_D%X,LP_BC_D%Y,LP_BC_D%Z,NM,XI_D,YJ_D,ZK_D,LP_BC_D%IIG,LP_BC_D%JJG,LP_BC_D%KKG)
      LP_BC_D%II      = LP_BC_D%IIG ; LP_BC_D%JJ = LP_BC_D%JJG ; LP_BC_D%KK = LP_BC_D%KKG
      CALL GET_RVC(NM,LP_BC_D%IIG,LP_BC_D%JJG,LP_BC_D%KKG,LP_D%RVC)
      LP_B1_D%TMP_F   = TMP_FILM_D
      LP_B1_D%AREA    = 4._EB*PI*R_DRIP**2
      INSERTED_ANY    = .TRUE.
   ENDDO
ENDDO

IF (INSERTED_ANY) THEN
   IF (MESHES(NM)%PART_SOA%INITIALIZED) MESHES(NM)%PART_SOA%DIRTY = .TRUE.
ENDIF

END SUBROUTINE INSERT_EULERIAN_FILM_DRIPS


SUBROUTINE PARTICLE_FACE_INSERT(WALL_INDEX,CFACE_INDEX)

USE COMPLEX_GEOMETRY_GRID, ONLY : RANDOM_CFACE_XYZ
USE PHYSICAL_FUNCTIONS, ONLY: GET_PARTICLE_ENTHALPY
USE MEMORY_FUNCTIONS, ONLY: ALLOCATE_STORAGE
INTEGER, INTENT(IN), OPTIONAL :: WALL_INDEX,CFACE_INDEX
INTEGER :: I,N_LPC,N_LPC_MAX,ITER,LPC_INDEX,INSERT_TYPE,NPPC,SF_INDEX
REAL(EB):: CFA_X,CFA_Y,CFA_Z,RN,VEL_PART,C_S,H_1, H_2,TMP_PART,TMP_GUESS,EMBER_COUNT,NET_TIME
LOGICAL :: RETURN_FLAG
TYPE (BOUNDARY_COORD_TYPE), POINTER :: CFA_BC
TYPE (CFACE_TYPE), POINTER :: CFA
TYPE (BOUNDARY_PROP2_TYPE), POINTER :: B2

WALL_OR_CFACE_IF_1: IF (PRESENT(WALL_INDEX)) THEN
   WC => MESHES(NM)%WALL(WALL_INDEX)
   IF (WC%OD_INDEX>0) ONE_D => MESHES(NM)%BOUNDARY_ONE_D(WC%OD_INDEX)
   B1 => MESHES(NM)%BOUNDARY_PROP1(WC%B1_INDEX)
   B2 => MESHES(NM)%BOUNDARY_PROP2(WC%B2_INDEX)
   BC => MESHES(NM)%BOUNDARY_COORD(WC%BC_INDEX)
   SF_INDEX = WC%SURF_INDEX
   IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) RETURN
   II = BC%II
   JJ = BC%JJ
   KK = BC%KK
   IC = CELL_INDEX(II,JJ,KK)
   IF (.NOT.CELL(IC)%SOLID) RETURN
   IOR = BC%IOR
ELSEIF (PRESENT(CFACE_INDEX)) THEN
   CFA => MESHES(NM)%CFACE(CFACE_INDEX)
   IF (CFA%OD_INDEX>0) ONE_D => MESHES(NM)%BOUNDARY_ONE_D(CFA%OD_INDEX)
   B1 => MESHES(NM)%BOUNDARY_PROP1(CFA%B1_INDEX)
   B2 => MESHES(NM)%BOUNDARY_PROP2(CFA%B2_INDEX)
   BC => MESHES(NM)%BOUNDARY_COORD(CFA%BC_INDEX)
   SF_INDEX = CFA%SURF_INDEX
   IF (CFA%BOUNDARY_TYPE/=SOLID_BOUNDARY) RETURN
ENDIF WALL_OR_CFACE_IF_1
SF=>SURFACE(SF_INDEX)

ILPC = SF%PART_INDEX; IF (ILPC < 1 .AND. SF%N_LPC ==0) RETURN

IIG = BC%IIG
JJG = BC%JJG
KKG = BC%KKG

RETURN_FLAG = .FALSE.

IF (T < SF%PARTICLE_INSERT_CLOCK(NM)-TWENTY_EPSILON_EB) RETURN

NPPC=SF%NPPC

INSERT_TYPE_LOOP: DO INSERT_TYPE = 1,2

   SELECT CASE (INSERT_TYPE)
      CASE (1) ! PART_ID on SURF
         IF (ILPC <=0) CYCLE INSERT_TYPE_LOOP
         IF (ILPC <=0) CYCLE INSERT_TYPE_LOOP
         IF (T < B1%T_IGN) CYCLE INSERT_TYPE_LOOP
         IF (SF%PARTICLE_SURFACE_DENSITY>0._EB .AND. T>T_BEGIN) CYCLE INSERT_TYPE_LOOP

         ! Ember or melt-drip generation
         IF (ANY(SF%EMBER_GENERATION_HEIGHT>=0._EB) .OR. SF%EMBER_YIELD>0._EB .OR. SF%SPYRO_DRIP_FRACTION>0._EB) THEN
            LPC => LAGRANGIAN_PARTICLE_CLASS(ILPC)
            I_LP_ARR = LPC%ARRAY_INDEX
            IF (I_LP_ARR <= 0) CYCLE INSERT_TYPE_LOOP
            ! specify generation only for regions of burning or accumulated embers/drips
            IF (SUM(MAX(0._EB,B1%M_DOT_G_PP_ADJUST(1:N_TRACKED_SPECIES)))<TWENTY_EPSILON_EB .AND. &
               B2%LP_EMPUA(I_LP_ARR)<TWENTY_EPSILON_EB) CYCLE INSERT_TYPE_LOOP
            ! If using an EMBER_YIELD or SPYRO_DRIP_FRACTION, check enough mass has accumulated or fire has gone out
            IF (SF%EMBER_YIELD>0._EB .OR. SF%SPYRO_DRIP_FRACTION>0._EB) THEN
               EMBER_COUNT = B2%LP_EMPUA(I_LP_ARR)*B1%AREA_ADJUST*B1%AREA/MAX(LPC%INITIAL_MASS,TWENTY_EPSILON_EB)
               IF (B2%LP_EMPUA(I_LP_ARR)<TWENTY_EPSILON_EB .OR. (EMBER_COUNT<SF%EMBER_TRACKING_RATIO .AND. &
                   SUM(MAX(0._EB,B1%M_DOT_G_PP_ADJUST(1:N_TRACKED_SPECIES)))>TWENTY_EPSILON_EB)) CYCLE INSERT_TYPE_LOOP
               ! Add multiple particles if necessary to roughly preserve EMBER_TRACKING_RATIO
               NPPC = MAX(1,NINT(EMBER_COUNT/MAX(1._EB,SF%EMBER_TRACKING_RATIO)))
               FLOW_RATE=B2%LP_EMPUA(I_LP_ARR)/SF%DT_INSERT
               B2%LP_EMPUA(I_LP_ARR) = 0._EB
            ENDIF
         ENDIF

         ! If there is a flow ramp and the value is zero, return.
         IF (SF%PARTICLE_MASS_FLUX > 0._EB) THEN
            IF (ABS(B1%T_IGN-T_BEGIN)<=TWENTY_EPSILON_EB .AND. SF%RAMP(TIME_PART)%INDEX>=1) THEN
               TSI = T
            ELSE
               TSI = T - B1%T_IGN
            ENDIF
            FLOW_RATE = EVALUATE_RAMP(TSI,SF%RAMP(TIME_PART)%INDEX,TAU=SF%RAMP(TIME_PART)%TAU)*SF%PARTICLE_MASS_FLUX
            IF (FLOW_RATE < TWENTY_EPSILON_EB) RETURN
         ENDIF
         LPC => LAGRANGIAN_PARTICLE_CLASS(ILPC)

         ! Evalutate if we need to skip ILPC and return if no N_LPC
         IF (LPC%DEVC_INDEX>0) THEN
            IF (.NOT.DEVICE(LPC%DEVC_INDEX)%CURRENT_STATE) RETURN_FLAG = .TRUE.
         ENDIF
         IF (LPC%CTRL_INDEX>0) THEN
            IF (.NOT.CONTROL(LPC%CTRL_INDEX)%CURRENT_STATE) RETURN_FLAG = .TRUE.
         ENDIF
         IF (NM > 1) THEN
            IF (INTERPOLATED_MESH(IIG,JJG,KKG) > 0) RETURN_FLAG = .TRUE.
         ENDIF
         IF (RETURN_FLAG) CYCLE INSERT_TYPE_LOOP
         N_LPC_MAX = 1

      CASE (2) ! PART_ID on MATL
         IF (SF%N_LPC==0) RETURN
         NET_TIME = SF_NET_TIME(SF_INDEX)
         SF_N_INSERT(SF_INDEX) = SF_N_INSERT(SF_INDEX) + 1
         N_LPC_MAX = SF%N_LPC

   END SELECT

   ALLOCATE(LP_INDEX_LOOKUP(NPPC))

   LPC_LOOP: DO N_LPC=1,N_LPC_MAX
      LP_INDEX_LOOKUP = 0
      IF (INSERT_TYPE==1) THEN
         LPC_INDEX = ILPC
      ELSE
         LPC_INDEX = SF%MATL_PART_INDEX(N_LPC)
      ENDIF
      ! Get particle temperature for MATL particle
      IF (INSERT_TYPE==2) THEN

         IF (ONE_D%PART_MASS(N_LPC) < TWENTY_EPSILON_EB) CYCLE
         LPC => LAGRANGIAN_PARTICLE_CLASS(SF%MATL_PART_INDEX(N_LPC))

         TMP_GUESS = ONE_D%TMP(1)
         H_1 = ONE_D%PART_ENTHALPY(N_LPC)/ONE_D%PART_MASS(N_LPC)
         ITER = 0
         T_SEARCH: DO
            ITER = ITER + 1
            H_2 = GET_PARTICLE_ENTHALPY(SF%MATL_PART_INDEX(N_LPC),TMP_GUESS)
            IF (TMP_GUESS > REAL(I_MAX_TEMP-1,EB)) THEN
               C_S = GET_PARTICLE_ENTHALPY(SF%MATL_PART_INDEX(N_LPC),TMP_GUESS) - &
                     GET_PARTICLE_ENTHALPY(SF%MATL_PART_INDEX(N_LPC),TMP_GUESS-1._EB)
            ELSE
               C_S = GET_PARTICLE_ENTHALPY(SF%MATL_PART_INDEX(N_LPC),TMP_GUESS+1._EB) - &
                     GET_PARTICLE_ENTHALPY(SF%MATL_PART_INDEX(N_LPC),TMP_GUESS)
            ENDIF
            TMP_PART = TMP_GUESS - (H_2 - H_1)/C_S
            IF (ABS(TMP_PART - TMP_GUESS) < 0.0001_EB) EXIT T_SEARCH
            IF (ITER > 20) THEN
               TMP_PART = 0.5_EB*(TMP_PART+TMP_GUESS)
               EXIT T_SEARCH
            ENDIF
            TMP_GUESS = TMP_PART
         ENDDO T_SEARCH

      ENDIF

      ! Loop over all particles for the WALL_INDEX-th cell

      MASS_SUM = 0._EB

      PARTICLE_INSERT_LOOP: DO I=1,NPPC

        ! Insert a single droplet at wall cell WALL_INDEX or cut-cell face CFACE_INDEXF

         IF (NLP+1>MAXIMUM_PARTICLES) THEN
            CALL REMOVE_OLDEST_PARTICLE(NM,LPC_INDEX,NLP,NEW_LP_INDEX)
            IF (NEW_LP_INDEX<=0) EXIT PARTICLE_INSERT_LOOP
            DO K_LU=1,I-1
               IF (LP_INDEX_LOOKUP(K_LU)==NEW_LP_INDEX) THEN
                  LP_INDEX_LOOKUP(K_LU) = 0
               ELSEIF (LP_INDEX_LOOKUP(K_LU)==NLP) THEN
                  LP_INDEX_LOOKUP(K_LU) = NEW_LP_INDEX
               ENDIF
            ENDDO
         ELSE
            NLP = NLP+1
         ENDIF
         LP_INDEX_LOOKUP(I) = NLP

         CALL ALLOCATE_STORAGE(NM,LP_INDEX=NLP,LPC_INDEX=LPC_INDEX,SURF_INDEX=LPC%SURF_INDEX)

         LAGRANGIAN_PARTICLE => MESHES(NM)%LAGRANGIAN_PARTICLE
         LP => LAGRANGIAN_PARTICLE(NLP)
         LP%CLASS_INDEX = LPC_INDEX
         PARTICLE_TAG = PARTICLE_TAG + NMESHES
         LP%TAG = PARTICLE_TAG

         ! Reassign pointers after calling ALLOCATE

         BC => MESHES(NM)%BOUNDARY_COORD(LP%BC_INDEX)

         BC%IOR = 0  ! Particle is not stuck to a wall

         IF (PRESENT(WALL_INDEX)) THEN
            WC    => MESHES(NM)%WALL(WALL_INDEX)
            B1    => MESHES(NM)%BOUNDARY_PROP1(WC%B1_INDEX)
            IF (WC%OD_INDEX>0) ONE_D => MESHES(NM)%BOUNDARY_ONE_D(WC%OD_INDEX)
         ELSEIF (PRESENT(CFACE_INDEX)) THEN
            CFA   => MESHES(NM)%CFACE(CFACE_INDEX)
            B1    => MESHES(NM)%BOUNDARY_PROP1(CFA%B1_INDEX)
            CFA_BC => MESHES(NM)%BOUNDARY_COORD(CFA%BC_INDEX)
            IF (CFA%OD_INDEX>0) ONE_D => MESHES(NM)%BOUNDARY_ONE_D(CFA%OD_INDEX)
         ENDIF

         ! Ember flag to be used for outputs

         IF (INSERT_TYPE==1 .AND. (ANY(SF%EMBER_GENERATION_HEIGHT>=0._EB) .OR. SF%EMBER_YIELD>0._EB)) LP%EMBER=.TRUE.

         ! Assign particle position on the cell face

         CALL RANDOM_NUMBER(RN)
         CALL RANDOM_NUMBER(RN2)

         WALL_OR_CFACE_IF_2: IF (PRESENT(WALL_INDEX)) THEN
            SELECT CASE (ABS(IOR))
               CASE(1)
                  IF (IOR== 1) BC%X = X(II)   + VENT_OFFSET*DX(II+1)
                  IF (IOR==-1) BC%X = X(II-1) - VENT_OFFSET*DX(II-1)
                  BC%Y = Y(JJ-1) + DY(JJ)*REAL(RN,EB)
                  BC%Z = Z(KK-1) + DZ(KK)*REAL(RN2,EB)
               CASE(2)
                  IF (IOR== 2) BC%Y = Y(JJ)   + VENT_OFFSET*DY(JJ+1)
                  IF (IOR==-2) BC%Y = Y(JJ-1) - VENT_OFFSET*DY(JJ-1)
                  BC%X = X(II-1) + DX(II)*REAL(RN,EB)
                  BC%Z = Z(KK-1) + DZ(KK)*REAL(RN2,EB)
               CASE(3)
                  IF (IOR== 3) THEN
                     BC%Z = Z(KK)   + VENT_OFFSET*DZ(KK+1)
                     IF (ANY(SF%EMBER_GENERATION_HEIGHT>=0._EB)) THEN
                        CALL RANDOM_NUMBER(RN3)
                        BC%Z = Z(KK) + SF%EMBER_GENERATION_HEIGHT(1) + &
                           (SF%EMBER_GENERATION_HEIGHT(2)-SF%EMBER_GENERATION_HEIGHT(1))*REAL(RN3,EB)
                     ENDIF
                  ENDIF
                  IF (IOR==-3) BC%Z = Z(KK-1) - VENT_OFFSET*DZ(KK-1)
                  BC%X = X(II-1) + DX(II)*REAL(RN,EB)
                  BC%Y = Y(JJ-1) + DY(JJ)*REAL(RN2,EB)
            END SELECT
            ! Give particles an initial velocity
            IF (.NOT.LPC%STATIC) THEN
               IF (SF%VEL_PART >-999999._EB) THEN
                  VEL_PART = SF%VEL_PART
               ELSE
                  VEL_PART = B1%U_NORMAL
               ENDIF
               SELECT CASE(IOR)
                  CASE( 1)
                     LP%U = -VEL_PART
                     LP%V = SF%VEL_T(1)
                     LP%W = SF%VEL_T(2)
                  CASE(-1)
                     LP%U =  VEL_PART
                     LP%V = SF%VEL_T(1)
                     LP%W = SF%VEL_T(2)
                  CASE( 2)
                     LP%U = SF%VEL_T(1)
                     LP%V = -VEL_PART
                     LP%W = SF%VEL_T(2)
                  CASE(-2)
                     LP%U = SF%VEL_T(1)
                     LP%V =  VEL_PART
                     LP%W = SF%VEL_T(2)
                  CASE( 3)
                     LP%U = SF%VEL_T(1)
                     LP%V = SF%VEL_T(2)
                     LP%W = -VEL_PART
                  CASE(-3)
                     LP%U = SF%VEL_T(1)
                     LP%V = SF%VEL_T(2)
                     LP%W =  VEL_PART
               END SELECT
            ENDIF
         ELSEIF (PRESENT(CFACE_INDEX)) THEN
            CALL RANDOM_CFACE_XYZ(NM,CFA,CFA_X,CFA_Y,CFA_Z)
            BC%X = CFA_X + CFA_BC%NVEC(1)*VENT_OFFSET*DX(IIG)
            BC%Y = CFA_Y + CFA_BC%NVEC(2)*VENT_OFFSET*DY(JJG)
            BC%Z = CFA_Z + CFA_BC%NVEC(3)*VENT_OFFSET*DZ(KKG)
            IF (ANY(SF%EMBER_GENERATION_HEIGHT>=0._EB)) THEN
               CALL RANDOM_NUMBER(RN3)
               BC%Z = CFA_Z + SF%EMBER_GENERATION_HEIGHT(1) + &
                      (SF%EMBER_GENERATION_HEIGHT(2)-SF%EMBER_GENERATION_HEIGHT(1))*REAL(RN3,EB)
            ENDIF
            VEL_PART = B1%U_NORMAL
            IF (.NOT.LPC%STATIC .AND. SF%VEL_PART >-999999._EB) VEL_PART = SF%VEL_PART
            LP%U = DOT_PRODUCT(CFA_BC%NVEC,(/-VEL_PART,SF%VEL_T(1),SF%VEL_T(2)/))
            LP%V = DOT_PRODUCT(CFA_BC%NVEC,(/SF%VEL_T(1),-VEL_PART,SF%VEL_T(2)/))
            LP%W = DOT_PRODUCT(CFA_BC%NVEC,(/SF%VEL_T(1),SF%VEL_T(2),-VEL_PART/))

         ENDIF WALL_OR_CFACE_IF_2

         ! Update idicies in case offset puts location in a different cell
         CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,BC%IIG,BC%JJG,BC%KKG)
         BC%II = BC%IIG; BC%JJ = BC%JJG; BC%KK = BC%KKG

         ! Save the insertion time (TP) and scalar property (SP) for the particle

         LP%T_INSERT = T

         CALL INITIALIZE_SINGLE_PARTICLE

         ! For MATL particles, assign the temperature based on the enthalpy and mass of the particle
         IF (INSERT_TYPE==2) THEN
            IF (LPC%SOLID_PARTICLE) THEN
               MESHES(NM)%BOUNDARY_ONE_D(LP%OD_INDEX)%TMP = TMP_PART
               MESHES(NM)%BOUNDARY_PROP1(LP%B1_INDEX)%TMP_F = TMP_PART
               MESHES(NM)%BOUNDARY_PROP1(LP%B1_INDEX)%TMP_B = TMP_PART
            ELSEIF (LPC%LIQUID_DROPLET) THEN
               MESHES(NM)%BOUNDARY_PROP1(LP%B1_INDEX)%TMP_F = &
                  MIN(SPECIES(LPC%Y_INDEX)%TMP_V,MAX(SPECIES(LPC%Y_INDEX)%TMP_MELT,TMP_PART))
               MESHES(NM)%BOUNDARY_PROP1(LP%B1_INDEX)%TMP_B = MESHES(NM)%BOUNDARY_PROP1(LP%B1_INDEX)%TMP_F
            ENDIF
         ENDIF

         IF (.NOT.LPC%MASSLESS_TRACER .AND. .NOT.LPC%MASSLESS_TARGET) MASS_SUM = MASS_SUM + LP%PWT*LP%MASS

      ENDDO PARTICLE_INSERT_LOOP

      ! Adjust the particle weighting factors to get the right mass flux

      MASS_CHECK: IF (MASS_SUM > 0._EB) THEN
         SELECT CASE (INSERT_TYPE)
            CASE (1) ! PART_ID on SURF
               IF (MASS_SUM > 0._EB) THEN
                  IF (SF%PARTICLE_MASS_FLUX > 0._EB .OR. SF%EMBER_YIELD>0._EB .OR. SF%SPYRO_DRIP_FRACTION > 0._EB) THEN
                     DO I=1,NPPC
                        IF (LP_INDEX_LOOKUP(I)<=0) CYCLE
                        LP => LAGRANGIAN_PARTICLE(LP_INDEX_LOOKUP(I))
                        LP%PWT = LP%PWT * FLOW_RATE*B1%AREA_ADJUST*B1%AREA*SF%DT_INSERT/MASS_SUM
                     ENDDO
                  ELSEIF (SF%PARTICLE_SURFACE_DENSITY > 0._EB) THEN
                     DO I=1,NPPC
                        IF (LP_INDEX_LOOKUP(I)<=0) CYCLE
                        LP => LAGRANGIAN_PARTICLE(LP_INDEX_LOOKUP(I))
                        LP%PWT = LP%PWT * SF%PARTICLE_SURFACE_DENSITY*B1%AREA_ADJUST*B1%AREA/MASS_SUM
                     ENDDO
                  ENDIF
               ENDIF

            CASE (2) ! PART_ID on MATL
               IF (MASS_SUM > 0._EB) THEN
                  DO I=1,NPPC
                     IF (LP_INDEX_LOOKUP(I)<=0) CYCLE
                     LP => LAGRANGIAN_PARTICLE(LP_INDEX_LOOKUP(I))
                     LP%PWT = LP%PWT * ONE_D%PART_MASS(N_LPC)*B1%AREA_ADJUST*B1%AREA*DT* &
                              MIN(1._EB,SF%DT_INSERT/(NET_TIME+TINY_EB))/MASS_SUM
                  ENDDO
               ENDIF

         END SELECT

      ENDIF MASS_CHECK

   ENDDO LPC_LOOP

   IF(ALLOCATED(LP_INDEX_LOOKUP)) DEALLOCATE(LP_INDEX_LOOKUP)

ENDDO INSERT_TYPE_LOOP

END SUBROUTINE PARTICLE_FACE_INSERT


!> \brief Loop over all INIT lines and look for particles inserted within a specified volume

SUBROUTINE INSERT_VOLUMETRIC_PARTICLES

USE MEMORY_FUNCTIONS, ONLY: ALLOCATE_STORAGE
INTEGER :: IIP,N_INSERT,I1,J1,K1,I2,J2,K2,N,N_PARTICLES_INSERT,ND,ICC,IFACE,INDCF,I_RAND,N_CELL_PARTICLES
REAL(EB) :: XC1,XC2,YC1,YC2,ZC1,ZC2,X0,Y0,Z0,RR,RRI,HH,INSERT_VOLUME,INPUT_VOLUME,VOLUME_SPLIT_FACTOR,LP_X,LP_Y,LP_Z,RAMP_FACTOR,&
            IN_X1,IN_X2,IN_Y1,IN_Y2,IN_Z1,IN_Z2,IN_X0,IN_Y0,IN_Z0,VCX,VCY,VCZ,MOIST_CONT,FILLED_VOLUME,DIST,DIST_MIN,&
            INIT_CELL_VOLUME,SOLID_INIT_VOLUME,GAS_CELL_VOLUME,CELL_VOLUME,OCCUPIED_FRACTION,&
            P_VECTOR(3),P_VECTOR_MIN(3),NVEC_MIN(3)
LOGICAL :: CELL_VALID,SCALE_BY_OCCUPANCY
TYPE (CC_CUTFACE_TYPE), POINTER :: CF

IN => INITIALIZATION(INIT_INDEX)

! Determine if the INITIALIZATION type involves particles. If not, return.

ILPC = IN%PART_INDEX
IF (ILPC<1) RETURN
IF (IN%SINGLE_INSERTION .AND. IN%ALREADY_INSERTED(NM)) RETURN

! If there is a RAMP for MASS_PER_TIME or MASS_PER_VOLUME, evaluate it now and if zero, return.

IF (IN%RAMP_PART_INDEX>0) THEN
   RAMP_FACTOR = EVALUATE_RAMP(T,IN%RAMP_PART_INDEX)
   IF (RAMP_FACTOR<TWENTY_EPSILON_EB) RETURN
ELSE
   RAMP_FACTOR = 1._EB
ENDIF

! Determine if the particles/PARTICLEs are controlled by devices

LPC => LAGRANGIAN_PARTICLE_CLASS(ILPC)

IF (IN%DEVC_INDEX>0) THEN
   IF (.NOT.DEVICE(IN%DEVC_INDEX)%CURRENT_STATE) THEN
      IN%PARTICLE_INSERT_CLOCK(NM) = T
      RETURN
   ENDIF
ENDIF
IF (IN%CTRL_INDEX>0) THEN
   IF (.NOT.CONTROL(IN%CTRL_INDEX)%CURRENT_STATE) THEN
      IN%PARTICLE_INSERT_CLOCK(NM) = T
      RETURN
   ENDIF
ENDIF

! If it is not time to insert particles for this INITIALIZATION block, cycle.

IF (T < IN%PARTICLE_INSERT_CLOCK(NM)-TWENTY_EPSILON_EB) RETURN

! Start processing the INITIALIZATION info

IF (IN%N_PARTICLES==0 .AND. IN%N_PARTICLES_PER_CELL==0) RETURN

! Adjust INIT values for voxelized bulk density data
IF (IN%BULK_DENSITY_FILE/='null') THEN
   ! Center of voxel
   READ(LU_VEG_IN) VCX,VCY,VCZ
   IN%X1=VCX-VDX/2._EB
   IN%X2=VCX+VDX/2._EB
   IN%Y1=VCY-VDY/2._EB
   IN%Y2=VCY+VDY/2._EB
   IN%Z1=VCZ-VDZ/2._EB
   IN%Z2=VCZ+VDZ/2._EB
   ! Vegetation mass in voxel
   READ(LU_VEG_IN) IN%MASS_PER_VOLUME
   ! Adjust with multiplier
   IN%MASS_PER_VOLUME = MAX(0._EB,IN%BULK_DENSITY_FACTOR)*IN%MASS_PER_VOLUME
   MOIST_CONT=SURFACE(LAGRANGIAN_PARTICLE_CLASS(IN%PART_INDEX)%SURF_INDEX)%MOISTURE_CONTENT(1)
   IF (MOIST_CONT>=0._EB) IN%MASS_PER_VOLUME = IN%MASS_PER_VOLUME*(1._EB+MOIST_CONT)
ENDIF

! Apply coordinate offset if needed

IN_X1 = X_OFFSET + IN%X1
IN_X2 = X_OFFSET + IN%X2
IN_Y1 = Y_OFFSET + IN%Y1
IN_Y2 = Y_OFFSET + IN%Y2
IN_Z1 = Z_OFFSET + IN%Z1
IN_Z2 = Z_OFFSET + IN%Z2
IN_X0 = X_OFFSET + IN%X0
IN_Y0 = X_OFFSET + IN%Y0
IN_Z0 = X_OFFSET + IN%Z0

! If the INIT volume is outside the current mesh, return

IF (IN%SHAPE/='RING' .AND. IN%SHAPE/='LINE') THEN
   IF ((IN_X1-XF)>-50._EB*TWENTY_EPSILON_EB .OR. (IN_X2-XS)<50._EB*TWENTY_EPSILON_EB .OR. &
       (IN_Y1-YF)>-50._EB*TWENTY_EPSILON_EB .OR. (IN_Y2-YS)<50._EB*TWENTY_EPSILON_EB .OR. &
       (IN_Z1-ZF)>-50._EB*TWENTY_EPSILON_EB .OR. (IN_Z2-ZS)<50._EB*TWENTY_EPSILON_EB) RETURN
ELSEIF (IN%SHAPE=='RING') THEN
   IF (RING_MESH_INTERSECTION_ARC(NM,IN%X0,IN%Y0,IN%RADIUS)<TWENTY_EPSILON_EB) RETURN
ELSE
   IF (IN_X1>XF .OR. IN_X2<XS .OR. IN_Y1>YF .OR. IN_Y2<YS .OR. IN_Z1>ZF .OR. IN_Z2<ZS) RETURN
ENDIF

! Skip mesh that is contained completely within a ring

IF (IN%SHAPE=='RING' .AND. IN_X1<XS .AND. IN_X2>XF .AND. IN_Y1<YS .AND. IN_Y2>YF .AND. IN_Z1<ZS .AND. IN_Z2>ZF) RETURN

! Cut off parts of the INIT region that are outside the current mesh

X1 = MAX(IN_X1,XS)
X2 = MIN(IN_X2,XF)
Y1 = MAX(IN_Y1,YS)
Y2 = MIN(IN_Y2,YF)
Z1 = MAX(IN_Z1,ZS)
Z2 = MIN(IN_Z2,ZF)

! Compute the volume of the INIT region

GEOM_SELECT: SELECT CASE(IN%SHAPE)
   CASE('BLOCK')
      IF (ABS(X2-X1)<TWENTY_EPSILON_EB) THEN
         IF (ABS(Y2-Y1)<TWENTY_EPSILON_EB) THEN
            INSERT_VOLUME = Z2 - Z1
            INPUT_VOLUME = IN_Z2 - IN_Z1
         ELSE
            IF(ABS(Z2-Z1)<TWENTY_EPSILON_EB) THEN
               INSERT_VOLUME = Y2 - Y1
               INPUT_VOLUME = IN_Y2 - IN_Y1
            ELSE
               INSERT_VOLUME = (Y2-Y1)*(Z2-Z1)
               INPUT_VOLUME = (IN_Y2-IN_Y1)*(IN_Z2-IN_Z1)
            ENDIF
         ENDIF
         EXIT GEOM_SELECT
      ENDIF
      IF (ABS(Y2-Y1)<TWENTY_EPSILON_EB) THEN
         IF (ABS(X2-X1)<TWENTY_EPSILON_EB) THEN
            INSERT_VOLUME = Z2 - Z1
            INPUT_VOLUME = IN_Z2 - IN_Z1
         ELSE
            IF(ABS(Z2-Z1)<TWENTY_EPSILON_EB) THEN
               INSERT_VOLUME = X2 - X1
               INPUT_VOLUME = IN_X2 - IN_X1
            ELSE
               INSERT_VOLUME = (X2-X1)*(Z2-Z1)
               INPUT_VOLUME = (IN_X2-IN_X1)*(IN_Z2-IN_Z1)
            ENDIF
         ENDIF
         EXIT GEOM_SELECT
      ENDIF
      IF (ABS(Z2-Z1)<TWENTY_EPSILON_EB) THEN
         IF (ABS(Y2-Y1)<TWENTY_EPSILON_EB) THEN
            INSERT_VOLUME = X2 - X1
            INPUT_VOLUME = IN_X2 - IN_X1
         ELSE
            IF(ABS(X2-X1)<TWENTY_EPSILON_EB) THEN
               INSERT_VOLUME = Y2 - Y1
               INPUT_VOLUME = IN_Y2 - IN_Y1
            ELSE
               INSERT_VOLUME = (X2-X1)*(Y2-Y1)
               INPUT_VOLUME = (IN_X2-IN_X1)*(IN_Y2-IN_Y1)
            ENDIF
         ENDIF
         EXIT GEOM_SELECT
      ENDIF
      IF (CYLINDRICAL) THEN
         INSERT_VOLUME = 0.5_EB*(X2**2-X1**2)*(Y2-Y1)*(Z2-Z1)
         INPUT_VOLUME  = 0.5_EB*(IN_X2**2-IN_X1**2)*(IN_Y2-IN_Y1)*(IN_Z2-IN_Z1)
      ELSE
         INSERT_VOLUME = (X2-X1)*(Y2-Y1)*(Z2-Z1)
         INPUT_VOLUME  = (IN_X2-IN_X1)*(IN_Y2-IN_Y1)*(IN_Z2-IN_Z1)
      ENDIF
   CASE('CONE','CYLINDER')
      X0 = 0.5_EB*(IN_X1+IN_X2)
      Y0 = 0.5_EB*(IN_Y1+IN_Y2)
      Z0 = IN_Z1
      RR = 0.5_EB*(IN_X2-IN_X1)
      RRI = IN%INNER_RADIUS
      HH = IN_Z2-IN_Z1
      IF (IN%SHAPE=='CONE') THEN
         INSERT_VOLUME = CONE_MESH_INTERSECTION_VOLUME(NM,X0,Y0,Z0,RR,RRI,HH,1)
         INPUT_VOLUME  = PI*(RR**2-RRI**2)*HH/3._EB
      ELSE
         INSERT_VOLUME = CONE_MESH_INTERSECTION_VOLUME(NM,X0,Y0,Z0,RR,RRI,HH,0)
         INPUT_VOLUME  = PI*(RR**2-RRI**2)*HH
      ENDIF
   CASE('RING')
      IF (IN%UNIFORM) THEN
         INSERT_VOLUME = 0._EB
         INPUT_VOLUME  = 0._EB
      ELSE
         ! proportion of the circle arc length within mesh (length not volume in this case)
         X0 = 0.5_EB*(IN_X1+IN_X2)
         Y0 = 0.5_EB*(IN_Y1+IN_Y2)
         RR = 0.5_EB*(IN_X2-IN_X1)
         INSERT_VOLUME = RING_MESH_INTERSECTION_ARC(NM,X0,Y0,RR)
         INPUT_VOLUME  = TWOPI*RR
      ENDIF
   CASE('LINE')
      ! proportion of the circle bounding box within mesh
      INSERT_VOLUME = 0._EB
      INPUT_VOLUME  = 0._EB
END SELECT GEOM_SELECT

IF (INSERT_VOLUME<=0._EB .AND. IN%MASS_PER_VOLUME>0._EB) RETURN

! Assign properties to the particles

MASS_SUM = 0._EB

TOTAL_OR_PER_CELL: IF (IN%N_PARTICLES > 0) THEN

   ! If the original INIT volume expands over multiple meshes, insert only a fraction of the specified N_PARTICLES.

   IF (INPUT_VOLUME>TWENTY_EPSILON_EB) THEN
      N_PARTICLES_INSERT = MAX(1,NINT(IN%N_PARTICLES*INSERT_VOLUME/INPUT_VOLUME))
   ELSE
      N_PARTICLES_INSERT = IN%N_PARTICLES
   ENDIF

   ! Array for speeding up sort-by-age routine

   ALLOCATE(LP_INDEX_LOOKUP(N_PARTICLES_INSERT))
   LP_INDEX_LOOKUP = 0

   ! Loop through the particles to be inserted, getting their position and then setting up array space.

   N_INSERT = 0

   INSERT_PARTICLE_LOOP: DO IP=1,N_PARTICLES_INSERT

      ! Get particle coordinates by randomly choosing within the designated volume

      N = 0
      CHOOSE_XYZ_LOOP:  DO
         N = N + 1
         SELECT CASE(IN%SHAPE)
            CASE('BLOCK')
               CALL RANDOM_RECTANGLE(LP_X,LP_Y,LP_Z,X1,X2,Y1,Y2,Z1,Z2)
            CASE('CONE','CYLINDER')
               X0 = 0.5_EB*(IN_X1+IN_X2)
               Y0 = 0.5_EB*(IN_Y1+IN_Y2)
               Z0 = IN_Z1
               RR = 0.5_EB*(IN_X2-IN_X1)
               RRI = IN%INNER_RADIUS
               HH = IN_Z2-IN_Z1
               IF (IN%SHAPE=='CONE')     CALL RANDOM_CONE(NM,LP_X,LP_Y,LP_Z,X0,Y0,Z0,RR,RRI,HH,1)
               IF (IN%SHAPE=='CYLINDER') CALL RANDOM_CONE(NM,LP_X,LP_Y,LP_Z,X0,Y0,Z0,RR,RRI,HH,0)
            CASE('RING')
               X0 = 0.5_EB*(IN_X1+IN_X2)
               Y0 = 0.5_EB*(IN_Y1+IN_Y2)
               RR = 0.5_EB*(IN_X2-IN_X1)
               LP_Z = IN_Z1
               IF (IN%UNIFORM) THEN
                  CALL UNIFORM_RING(LP_X,LP_Y,X0,Y0,RR,IP,N_PARTICLES_INSERT)
               ELSE
                  CALL RANDOM_RING(NM,LP_X,LP_Y,X0,Y0,RR)
               ENDIF
            CASE('LINE')
               LP_X = IN_X1 + (IP-1)*IN%DX
               LP_Y = IN_Y1 + (IP-1)*IN%DY
               LP_Z = IN_Z1 + (IP-1)*IN%DZ
               IF (LPC%ID=='RESERVED TARGET PARTICLE') THEN
                  DO ND=1,N_DEVC
                     DV => DEVICE(ND)
                     IF (IN%ID==DV%INIT_ID .AND. IP==DV%POINT) THEN
                        LP_X = DV%X
                        LP_Y = DV%Y
                        LP_Z = DV%Z
                     ENDIF
                  ENDDO
               ENDIF
         END SELECT

         ! Reject particles that are not in the current mesh.

         IF (LP_X<XS .OR. LP_X>XF .OR. LP_Y<YS .OR. LP_Y>YF .OR. LP_Z<ZS .OR. LP_Z>ZF) CYCLE INSERT_PARTICLE_LOOP

         ! Get mesh indices for particle. If the particle is in a solid cell, get another random point. If the particle
         ! is a member of a line of points and this point is SOLID, just skip it.

         CALL GET_IJK(LP_X,LP_Y,LP_Z,NM,XI,YJ,ZK,II,JJ,KK)

         IF (CELL(CELL_INDEX(II,JJ,KK))%SOLID .AND. IN%SHAPE=='LINE') CYCLE INSERT_PARTICLE_LOOP
         ! Check for solid inside GEOM
         CELL_VALID = .TRUE.
         IF (CC_IBM) THEN
            IF (CCVAR(II,JJ,KK,CC_CGSC)==CC_SOLID) THEN
               CELL_VALID = .FALSE.
            ELSE
               INDCF = CCVAR(II,JJ,KK,CC_IDCF)
               ! If closest CFACE has positive dot-product of normal and centroid-particle vector, location is assumed valid
               IF (INDCF>0) THEN
                  DIST_MIN=HUGE_EB
                  CF => CUT_FACE(INDCF)
                  CELL_VALID = .FALSE.
                  CFA_LOOP1: DO IFACE=1,CF%NFACE
                     P_VECTOR = (/LP_X-CF%XYZCEN(IAXIS,IFACE), LP_Y-CF%XYZCEN(JAXIS,IFACE), LP_Z-CF%XYZCEN(KAXIS,IFACE)/)
                     DIST = NORM2(P_VECTOR)
                     IF (DIST<DIST_MIN) THEN
                        DIST_MIN = DIST
                        P_VECTOR_MIN = P_VECTOR
                        NVEC_MIN = MESHES(NM)%BOUNDARY_COORD(CFACE(CF%CFACE_INDEX(IFACE))%BC_INDEX)%NVEC
                     ENDIF
                  ENDDO CFA_LOOP1
                  IF (DOT_PRODUCT(NVEC_MIN,P_VECTOR_MIN) > TWENTY_EPSILON_EB) CELL_VALID=.TRUE.
               ENDIF
            ENDIF
         ENDIF
         IF (.NOT.CELL(CELL_INDEX(II,JJ,KK))%SOLID .AND. CELL_VALID) EXIT CHOOSE_XYZ_LOOP

         ! If cannot find non-solid grid cell, stop searching

         IF (N>N_PARTICLES_INSERT) EXIT INSERT_PARTICLE_LOOP

      ENDDO CHOOSE_XYZ_LOOP

      N_INSERT = N_INSERT + 1

      ! Allocate space for the particle in the appropriate array

      IF (NLP+1>MAXIMUM_PARTICLES) THEN
         CALL REMOVE_OLDEST_PARTICLE(NM,ILPC,NLP,NEW_LP_INDEX)
         IF (NEW_LP_INDEX<=0) THEN
            N_INSERT = N_INSERT - 1
            EXIT INSERT_PARTICLE_LOOP
         ENDIF
         DO K_LU=1,N_INSERT-1
            IF (LP_INDEX_LOOKUP(K_LU)==NEW_LP_INDEX) THEN
               LP_INDEX_LOOKUP(K_LU) = 0
            ELSEIF (LP_INDEX_LOOKUP(K_LU)==NLP) THEN
               LP_INDEX_LOOKUP(K_LU) = NEW_LP_INDEX
            ENDIF
         ENDDO
      ELSE
         NLP = NLP+1
      ENDIF
      LP_INDEX_LOOKUP(N_INSERT) = NLP

      CALL ALLOCATE_STORAGE(NM,LP_INDEX=NLP,LPC_INDEX=ILPC,SURF_INDEX=LPC%SURF_INDEX)

      LAGRANGIAN_PARTICLE => MESHES(NM)%LAGRANGIAN_PARTICLE
      LP => LAGRANGIAN_PARTICLE(NLP)
      LP%CLASS_INDEX = ILPC
      PARTICLE_TAG = PARTICLE_TAG + NMESHES
      LP%TAG = PARTICLE_TAG

      BC => MESHES(NM)%BOUNDARY_COORD(LP%BC_INDEX)

      BC%IOR = 0
      BC%X = LP_X
      BC%Y = LP_Y
      BC%Z = LP_Z
      LP%DX = DX(II)
      LP%DY = DY(JJ)
      LP%DZ = DZ(KK)
      LP%INIT_INDEX = INIT_INDEX

      ! Initialize particle properties

      CALL VOLUME_INIT_PARTICLE

   ENDDO INSERT_PARTICLE_LOOP

ELSEIF (IN%N_PARTICLES_PER_CELL > 0) THEN TOTAL_OR_PER_CELL

   N_INSERT = 0
   FILLED_VOLUME = 0._EB
   SOLID_INIT_VOLUME = 0._EB
   CALL GET_IJK(MIN(X1+MICRON,X2),MIN(Y1+MICRON,Y2),MIN(Z1+MICRON,Z2),NM,XI,YJ,ZK,I1,J1,K1)
   CALL GET_IJK(MAX(X2-MICRON,X1),MAX(Y2-MICRON,Y1),MAX(Z2-MICRON,Z1),NM,XI,YJ,ZK,I2,J2,K2)
   I2 = MIN(I2,IBAR)
   J2 = MIN(J2,JBAR)
   K2 = MIN(K2,KBAR)
   N_INSERT = MIN(MAXIMUM_PARTICLES,(I2-I1+1)*(J2-J1+1)*(K2-K1+1)*IN%N_PARTICLES_PER_CELL)
   ALLOCATE(LP_INDEX_LOOKUP(N_INSERT))
   LP_INDEX_LOOKUP = 0
   N_INSERT = 0

   ! A non-cell-centered BLOCK places particles in the INIT-cell overlap. Reduce the number of particles and weight
   ! those particles by that overlap, so that the count- and mass-per-volume are the same in every cell

   SCALE_BY_OCCUPANCY = IN%MASS_PER_VOLUME>0._EB .AND. .NOT.IN%CELL_CENTERED .AND. .NOT.CYLINDRICAL .AND. &
                        IN%SHAPE=='BLOCK' .AND. LPC%DRAG_LAW/=POROUS_DRAG .AND. (X2-X1)>TWENTY_EPSILON_EB .AND. &
                        (Y2-Y1)>TWENTY_EPSILON_EB .AND. (Z2-Z1)>TWENTY_EPSILON_EB

   DO KK=K1,K2
      DO JJ=J1,J2
         II_LOOP: DO II=I1,I2
            IF (IN%SHAPE=='CONE') THEN
               IF (((XC(II)-X0)**2+(YC(JJ)-Y0)**2<(RRI*(1._EB-(ZC(KK)-Z0)/HH))**2) .OR. &
                  ((XC(II)-X0)**2+(YC(JJ)-Y0)**2>(RR*(1._EB-(ZC(KK)-Z0)/HH))**2)) CYCLE II_LOOP
            ENDIF
            IF (IN%SHAPE=='CYLINDER') THEN
               IF (((XC(II)-X0)**2+(YC(JJ)-Y0)**2<RRI**2) .OR. &
                  ((XC(II)-X0)**2+(YC(JJ)-Y0)**2>RR**2)) CYCLE II_LOOP
            ENDIF
            ! Exclude overlap volume of INIT and solid regions when calculating PWT
            ICC = 0
            CELL_VOLUME = DX(II)*DY(JJ)*DZ(KK)
            CELL_VALID = .NOT.CELL(CELL_INDEX(II,JJ,KK))%SOLID
            IF (CC_IBM) THEN
               IF (CCVAR(II,JJ,KK,CC_CGSC)==CC_SOLID) CELL_VALID = .FALSE.
               ICC = CCVAR(II,JJ,KK,CC_IDCC)
            ENDIF
            IF (.NOT.CELL_VALID .OR. ICC>0) THEN
               VCX = MIN(X(II),IN_X2)-MAX(X(II-1),IN_X1)
               VCY = MIN(Y(JJ),IN_Y2)-MAX(Y(JJ-1),IN_Y1)
               VCZ = MIN(Z(KK),IN_Z2)-MAX(Z(KK-1),IN_Z1)
               INIT_CELL_VOLUME = VCX*VCY*VCZ
            ENDIF
            IF (.NOT.CELL_VALID) THEN
               SOLID_INIT_VOLUME = SOLID_INIT_VOLUME + INIT_CELL_VOLUME
               CYCLE II_LOOP
            ENDIF
            OCCUPIED_FRACTION = 1._EB
            IF (SCALE_BY_OCCUPANCY) THEN
               OCCUPIED_FRACTION = (MIN(X(II),X2)-MAX(X(II-1),X1))*(MIN(Y(JJ),Y2)-MAX(Y(JJ-1),Y1))* &
                                   (MIN(Z(KK),Z2)-MAX(Z(KK-1),Z1))/CELL_VOLUME
               IF (OCCUPIED_FRACTION<=TWENTY_EPSILON_EB) CYCLE II_LOOP
            ENDIF
            IF (ICC>0) THEN
               GAS_CELL_VOLUME = SUM(CUT_CELL(ICC)%VOLUME(:))
               SOLID_INIT_VOLUME = SOLID_INIT_VOLUME + INIT_CELL_VOLUME*MAX(0._EB,1._EB-GAS_CELL_VOLUME/CELL_VOLUME)
               ! Simple estimate of true occupied volume in cut-cells
               FILLED_VOLUME = FILLED_VOLUME + OCCUPIED_FRACTION*GAS_CELL_VOLUME
            ELSE
               FILLED_VOLUME = FILLED_VOLUME + OCCUPIED_FRACTION*CELL_VOLUME
            ENDIF
            N_CELL_PARTICLES = IN%N_PARTICLES_PER_CELL
            IF (SCALE_BY_OCCUPANCY) N_CELL_PARTICLES = MAX(1,NINT(IN%N_PARTICLES_PER_CELL*OCCUPIED_FRACTION))

            INSERT_PARTICLE_LOOP_2: DO IP = 1, N_CELL_PARTICLES
               N_INSERT = N_INSERT + 1
               IF (N_INSERT > MAXIMUM_PARTICLES) THEN
                  N_INSERT = N_INSERT - 1
                  EXIT INSERT_PARTICLE_LOOP_2
               ENDIF

               IF (NLP+1>MAXIMUM_PARTICLES) THEN
                  CALL REMOVE_OLDEST_PARTICLE(NM,ILPC,NLP,NEW_LP_INDEX)
                  IF (NEW_LP_INDEX<=0) THEN
                     N_INSERT = N_INSERT - 1
                     EXIT INSERT_PARTICLE_LOOP_2
                  ENDIF
                  DO K_LU=1,N_INSERT-1
                     IF (LP_INDEX_LOOKUP(K_LU)==NEW_LP_INDEX) THEN
                        LP_INDEX_LOOKUP(K_LU) = 0
                     ELSEIF (LP_INDEX_LOOKUP(K_LU)==NLP) THEN
                        LP_INDEX_LOOKUP(K_LU) = NEW_LP_INDEX
                     ENDIF
                  ENDDO
               ELSE
                  NLP = NLP+1
               ENDIF
               LP_INDEX_LOOKUP(N_INSERT) = NLP

               CALL ALLOCATE_STORAGE(NM,LP_INDEX=NLP,LPC_INDEX=ILPC,SURF_INDEX=LPC%SURF_INDEX)

               LAGRANGIAN_PARTICLE => MESHES(NM)%LAGRANGIAN_PARTICLE
               LP => LAGRANGIAN_PARTICLE(NLP)
               LP%CLASS_INDEX = ILPC

               BC => MESHES(NM)%BOUNDARY_COORD(LP%BC_INDEX)

               BC%IOR = 0  ! Particle is not stuck to a wall

               PARTICLE_TAG = PARTICLE_TAG + NMESHES
               LP%TAG = PARTICLE_TAG

               ! Get particle coordinates by randomly choosing within the designated volume

               XC1 = MAX(X1,X(II-1))
               YC1 = MAX(Y1,Y(JJ-1))
               ZC1 = MAX(Z1,Z(KK-1))
               XC2 = MIN(X2,X(II))
               YC2 = MIN(Y2,Y(JJ))
               ZC2 = MIN(Z2,Z(KK))
               LP%DX = XC2 - XC1
               LP%DY = YC2 - YC1
               LP%DZ = ZC2 - ZC1

               IF (IN%CELL_CENTERED) THEN
                  BC%X = 0.5_EB*(X(II-1)+X(II))
                  BC%Y = 0.5_EB*(Y(JJ-1)+Y(JJ))
                  BC%Z = 0.5_EB*(Z(KK-1)+Z(KK))
                  ! If particle goes in a cut cell, move it to the centroid
                  IF (CC_IBM) THEN
                     ICC=CCVAR(II,JJ,KK,CC_IDCC)
                     IF (ICC>0) THEN
                        BC%X = CUT_CELL(ICC)%XYZCEN(IAXIS,1)
                        BC%Y = CUT_CELL(ICC)%XYZCEN(JAXIS,1)
                        BC%Z = CUT_CELL(ICC)%XYZCEN(KAXIS,1)
                     ENDIF
                  ENDIF
               ELSE
                  CALL RANDOM_RECTANGLE(BC%X,BC%Y,BC%Z,XC1,XC2,YC1,YC2,ZC1,ZC2)
                  ! Check for particle inside solid part of cut cell
                  IF (CC_IBM) THEN
                     INDCF = CCVAR(II,JJ,KK,CC_IDCF)
                     IF (INDCF>0) THEN
                        ICC = CCVAR(II,JJ,KK,CC_IDCC)
                        CF => CUT_FACE(INDCF)
                        ! Check dot-product of normal and centroid-particle vector for closest CFACE
                        ! Limited number of location guesses before choosing the cut cell centroid
                        RAND_LOCATION_LOOP: DO I_RAND=1,50
                           DIST_MIN=HUGE_EB
                           CFA_LOOP2: DO IFACE=1,CF%NFACE
                              P_VECTOR = (/BC%X-CF%XYZCEN(IAXIS,IFACE), &
                                          BC%Y-CF%XYZCEN(JAXIS,IFACE), &
                                          BC%Z-CF%XYZCEN(KAXIS,IFACE)/)
                              DIST = NORM2(P_VECTOR)
                              IF (DIST<DIST_MIN) THEN
                                 DIST_MIN = DIST
                                 P_VECTOR_MIN = P_VECTOR
                                 NVEC_MIN = MESHES(NM)%BOUNDARY_COORD(CFACE(CF%CFACE_INDEX(IFACE))%BC_INDEX)%NVEC
                              ENDIF
                           ENDDO CFA_LOOP2
                           IF (DOT_PRODUCT(NVEC_MIN,P_VECTOR_MIN) > TWENTY_EPSILON_EB) EXIT RAND_LOCATION_LOOP
                           CALL RANDOM_RECTANGLE(BC%X,BC%Y,BC%Z,XC1,XC2,YC1,YC2,ZC1,ZC2)
                        ENDDO RAND_LOCATION_LOOP
                        ! No suitable location was found, move to centroid
                        IF (I_RAND==51) THEN
                           BC%X = CUT_CELL(ICC)%XYZCEN(IAXIS,1)
                           BC%Y = CUT_CELL(ICC)%XYZCEN(JAXIS,1)
                           BC%Z = CUT_CELL(ICC)%XYZCEN(KAXIS,1)
                        ENDIF
                     ENDIF
                  ENDIF

               ENDIF

               CALL VOLUME_INIT_PARTICLE

               LP => LAGRANGIAN_PARTICLE(NLP)
               LP%PWT = LP%PWT*OCCUPIED_FRACTION*REAL(IN%N_PARTICLES_PER_CELL,EB)/REAL(N_CELL_PARTICLES,EB)

            ENDDO INSERT_PARTICLE_LOOP_2
         ENDDO II_LOOP
      ENDDO
   ENDDO
   INSERT_VOLUME = MAX(0._EB,INSERT_VOLUME-SOLID_INIT_VOLUME)

ENDIF TOTAL_OR_PER_CELL

IF (N_INSERT>0) THEN

   ! Adjust particle weighting factor PWT so that desired MASS_PER_VOLUME is achieved

   IF (IN%MASS_PER_TIME>0._EB) THEN
      VOLUME_SPLIT_FACTOR = 1._EB
      IF (INPUT_VOLUME>TWENTY_EPSILON_EB .AND. INSERT_VOLUME>TWENTY_EPSILON_EB) VOLUME_SPLIT_FACTOR = INSERT_VOLUME/INPUT_VOLUME
      PWT0 = VOLUME_SPLIT_FACTOR*RAMP_FACTOR*IN%MASS_PER_TIME*IN%DT_INSERT/MASS_SUM
   ELSEIF (IN%MASS_PER_VOLUME>0._EB) THEN
      PWT0 = RAMP_FACTOR*IN%MASS_PER_VOLUME*INSERT_VOLUME/MASS_SUM
   ELSE
      PWT0 = IN%PARTICLE_WEIGHT_FACTOR
   ENDIF

   DO IIP=1,MIN(MAXIMUM_PARTICLES,N_INSERT)
      IP = LP_INDEX_LOOKUP(IIP)
      IF (IP<=0) CYCLE
      LP => LAGRANGIAN_PARTICLE(IP)
      ! Scale particles according to contribution to total FILLED_VOLUME (e.g. stretched grid or cut cells).
      ! N_INSERT/N_PARTICLES_PER_CELL is the number of cells that a full complement of particles would fill.
      IF (IN%MASS_PER_VOLUME>0._EB .AND. IN%N_PARTICLES_PER_CELL > 0) THEN
         LP%PWT = LP%PWT*PWT0*REAL(N_INSERT,EB)/REAL(IN%N_PARTICLES_PER_CELL,EB)/FILLED_VOLUME/LP%RVC
      ELSE
         LP%PWT = LP%PWT*PWT0
      ENDIF
      IF (ANY(IN%PATH_RAMP_INDEX>0)) LP%PATH_PARTICLE=.TRUE.
   ENDDO

ENDIF

DEALLOCATE(LP_INDEX_LOOKUP)

IF (.NOT.IN%INVOKED_BY_SURF .AND. IN%BULK_DENSITY_FILE=='null') IN%ALREADY_INSERTED(NM) = .TRUE.

END SUBROUTINE INSERT_VOLUMETRIC_PARTICLES


!> \brief Place holder for inserting particles for duct heat transfer

SUBROUTINE INSERT_DUCT_PARTICLES
IF (DUCT_HT_INSERTED) RETURN
DUCT_HT_INSERTED = .TRUE.
END SUBROUTINE INSERT_DUCT_PARTICLES


!> \brief Initialize particle indices and velocity

SUBROUTINE VOLUME_INIT_PARTICLE

USE OUTPUT_DATA, ONLY: N_PROF
INTEGER :: ND
TYPE (PROFILE_TYPE), POINTER :: PF

BC%IIG = II; BC%JJG = JJ; BC%KKG = KK
BC%II  = II; BC%JJ  = JJ; BC%KK  = KK
LP%U = IN%U0
LP%V = IN%V0
LP%W = IN%W0

! If the INITIALIZATION group has an ID, match it with a DEVC (device) and/or PROFile

IF (IN%ID/='null') THEN

   DO ND=1,N_DEVC
      DV => DEVICE(ND)
      IF ((IN%ID==DV%INIT_ID .AND. IP==DV%POINT) .OR. DV%LP_TAG==PARTICLE_TAG) THEN
         IF (DV%LP_TAG>0 .AND. DV%LP_TAG/=PARTICLE_TAG) THEN
            WRITE(MESSAGE,'(A,A,A)') 'ERROR: INIT_ID on DEVC ',TRIM(DV%ID),' cannot have more than one particle'
            CALL SHUTDOWN(MESSAGE,PROCESS_0_ONLY=.FALSE.)
         ENDIF
         DV%LP_TAG = PARTICLE_TAG
         DV%PART_CLASS_INDEX = ILPC
         DV%MESH = NM
         DV%X = BC%X
         DV%Y = BC%Y
         DV%Z = BC%Z
         IF (DV%LINE>0 .AND. DV%LINE_COORD_CODE==123) THEN
            IF (ABS(IN%DX)>TWENTY_EPSILON_EB .AND. ABS(IN%DY)<TWENTY_EPSILON_EB .AND. ABS(IN%DZ)<TWENTY_EPSILON_EB) &
               DV%LINE_COORD_CODE = 1
            IF (ABS(IN%DX)<TWENTY_EPSILON_EB .AND. ABS(IN%DY)>TWENTY_EPSILON_EB .AND. ABS(IN%DZ)<TWENTY_EPSILON_EB) &
               DV%LINE_COORD_CODE = 2
            IF (ABS(IN%DX)<TWENTY_EPSILON_EB .AND. ABS(IN%DY)<TWENTY_EPSILON_EB .AND. ABS(IN%DZ)>TWENTY_EPSILON_EB) &
               DV%LINE_COORD_CODE = 3
         ENDIF
      ENDIF
   ENDDO

   DO ND=1,N_PROF
      PF => PROFILE(ND)
      IF (IN%ID==PF%INIT_ID .OR. PF%LP_TAG==PARTICLE_TAG) THEN
         IF (PF%LP_TAG>0 .AND. PF%LP_TAG/=PARTICLE_TAG) THEN
            WRITE(MESSAGE,'(A,A,A)') 'ERROR: INIT_ID on PROF ',TRIM(PF%ID),' cannot have more than one particle'
            CALL SHUTDOWN(MESSAGE,PROCESS_0_ONLY=.FALSE.)
         ENDIF
         PF%LP_TAG = PARTICLE_TAG
         PF%MESH = NM
         PF%X = BC%X
         PF%Y = BC%Y
         PF%Z = BC%Z
      ENDIF
   ENDDO

ENDIF

! Process particle and set more initial values

CALL INITIALIZE_SINGLE_PARTICLE

! Special over-ride of particle diameter for liquid droplets only

IF (IN%DIAMETER>0._EB) THEN
   LP%RADIUS = 0.5_EB*IN%DIAMETER
   LP%PWT = 1._EB
   LP%MASS = FOTHPI*LPC%DENSITY*LP%RADIUS**3
ENDIF

! Save insert time and other miscellaneous attributes

LP%T_INSERT = T

! Get the particle ORIENTATION from the PART line

IF (LPC%N_ORIENTATION>0) LP%ORIENTATION_INDEX = LPC%ORIENTATION_INDEX

! Add property info for 'ADIABATIC SURFACE TEMPERATURE GAS'

IF (IN%ID/='null') THEN
   DO ND=1,N_DEVC
      DV => DEVICE(ND)
      IF (IN%ID==DV%INIT_ID) THEN ! the INIT line is referred to be the DEVC line
         IF (DV%QUANTITY(1)=='RADIATIVE HEAT FLUX' .OR. &
             DV%QUANTITY(1)=='GAUGE HEAT FLUX' .OR. &
             DV%QUANTITY(1)=='RADIANCE' .OR. &
             DV%QUANTITY(1)=='RADIOMETER' .OR. &
             DV%QUANTITY(1)=='ADIABATIC SURFACE TEMPERATURE') THEN
            IF (LPC%ID=='RESERVED TARGET PARTICLE') THEN  ! use the orientation of the DEVC
               LP%ORIENTATION_INDEX = DV%ORIENTATION_INDEX
               LP%PROP_INDEX = DV%PROP_INDEX
               LP%PWT = 1._EB
            ENDIF
            IF (DV%PROP_INDEX>0) THEN
               B1 => MESHES(NM)%BOUNDARY_PROP1(LP%B1_INDEX)
               B1%EMISSIVITY = PROPERTY(DV%PROP_INDEX)%EMISSIVITY
               IF (RADIATION) THEN
                  B1%Q_RAD_OUT  = PROPERTY(DV%PROP_INDEX)%EMISSIVITY*SIGMA*TMPA4
               ELSE
                  B1%Q_RAD_OUT  = 0._EB
               ENDIF
               IF (PROPERTY(DV%PROP_INDEX)%HEAT_TRANSFER_COEFFICIENT>0._EB) &
                  B1%HEAT_TRANS_COEF = PROPERTY(DV%PROP_INDEX)%HEAT_TRANSFER_COEFFICIENT
            ENDIF
         ENDIF
         EXIT
      ENDIF
   ENDDO
ENDIF

! Sum up the particle masses

MASS_SUM = MASS_SUM + LP%PWT*LP%MASS ! if r=0 the sum will stay 0

END SUBROUTINE VOLUME_INIT_PARTICLE


!> \brief Set up the properties of a single, newly inserted particle

SUBROUTINE INITIALIZE_SINGLE_PARTICLE

USE MATH_FUNCTIONS, ONLY: EVALUATE_RAMP
REAL(EB) :: AREA,SCALE_FACTOR,RADIUS,LP_VOLUME
INTEGER :: N
TYPE(BOUNDARY_ONE_D_TYPE), POINTER :: LP_ONE_D
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE(SURFACE_TYPE), POINTER :: LP_SF

LP%PWT  = 1._EB
LP%RE = 0._EB
LP%C_DRAG = 0._EB
LP%T_BREAKUP = 0._EB

CALL RANDOM_NUMBER(RN)
IF (RN < 1._EB/REAL(LPC%SAMPLING_FACTOR,EB)) THEN
   LP%SHOW = .TRUE.
ELSE
   LP%SHOW = .FALSE.
ENDIF

IF (LPC%MASSLESS_TRACER) RETURN

LP_SF => SURFACE(LPC%SURF_INDEX)
B1 => MESHES(NM)%BOUNDARY_PROP1(LP%B1_INDEX)

IF (LPC%SOLID_PARTICLE) THEN

   IF (LPC%SURF_INDEX==TGA_SURF_INDEX) THEN
      TGA_PARTICLE_INDEX = NLP
      TGA_MESH_INDEX = NM
   ENDIF

   LP%MASS = 0._EB
   SCALE_FACTOR = 1._EB
   SELECT CASE (LP_SF%GEOMETRY)
      CASE(SURF_CARTESIAN)
         LP%RADIUS = LP_SF%THICKNESS
      CASE(SURF_CYLINDRICAL)
         LP%RADIUS = LP_SF%THICKNESS + LP_SF%INNER_RADIUS
      CASE(SURF_SPHERICAL)
         LP%RADIUS = LP_SF%THICKNESS + LP_SF%INNER_RADIUS
   END SELECT

   SELECT CASE (LPC%DRAG_LAW)

      CASE(SCREEN_DRAG)

         ! Compute special cross-sectional area of screen particle

         AREA = (ABS(ORIENTATION_VECTOR(1,LPC%ORIENTATION_INDEX))*DY(BC%JJG)*DZ(BC%KKG) + &
                 ABS(ORIENTATION_VECTOR(2,LPC%ORIENTATION_INDEX))*DX(BC%IIG)*DZ(BC%KKG) + &
                 ABS(ORIENTATION_VECTOR(3,LPC%ORIENTATION_INDEX))*DX(BC%IIG)*DY(BC%JJG)) * &
                 (1._EB-LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)%FREE_AREA_FRACTION)

         SELECT CASE (LP_SF%GEOMETRY)
            CASE (SURF_CARTESIAN)
               B1%AREA = 2._EB*AREA
               LP%LENGTH = SQRT(AREA)
               IF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) LP%MASS = LPC%INITIAL_MASS*B1%AREA
            CASE (SURF_CYLINDRICAL)
               B1%AREA = AREA*PI
               LP%LENGTH = 0.5_EB*AREA/LP%RADIUS
               IF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) LP%MASS = LPC%INITIAL_MASS*PI*LP%LENGTH
            CASE (SURF_SPHERICAL)
               B1%AREA = 4._EB*PI*LP%RADIUS**2
               LP%PWT = 4._EB*AREA/B1%AREA
               IF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) LP%MASS = LPC%INITIAL_MASS
         END SELECT

      CASE (POROUS_DRAG)

         LP_VOLUME = LPC%POROUS_VOLUME_FRACTION*LP%DX*LP%DY*LP%DZ

         SELECT CASE (LP_SF%GEOMETRY)
            CASE (SURF_CARTESIAN)
               B1%AREA = LP_VOLUME/LP%RADIUS
               LP%LENGTH = SQRT(0.5_EB*B1%AREA)
               IF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) LP%MASS = LPC%INITIAL_MASS*B1%AREA
            CASE (SURF_CYLINDRICAL)
               B1%AREA = 2._EB*LP_VOLUME/LP%RADIUS
               LP%LENGTH = LP_VOLUME/(PI*LP%RADIUS**2)
               IF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) LP%MASS = LPC%INITIAL_MASS*PI*LP%LENGTH
            CASE (SURF_SPHERICAL)
               B1%AREA = 4._EB*PI*LP%RADIUS**2
               LP%PWT = 3._EB*LP_VOLUME/(LP%RADIUS*B1%AREA)
               IF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) LP%MASS = LPC%INITIAL_MASS
         END SELECT

      CASE DEFAULT

         IF (.NOT.LPC%MONODISPERSE .AND. LPC%SURF_INDEX/=TGA_SURF_INDEX .AND. LP%OD_INDEX>0) THEN
            LP_ONE_D => MESHES(NM)%BOUNDARY_ONE_D(LP%OD_INDEX)
            CALL PARTICLE_SIZE_WEIGHT(RADIUS,LP%PWT)
            SCALE_FACTOR = RADIUS/LP_SF%THICKNESS
            LP_ONE_D%X(:) = LP_ONE_D%X(:)*SCALE_FACTOR
            LP_ONE_D%LAYER_THICKNESS(:) = LP_ONE_D%LAYER_THICKNESS(:)*SCALE_FACTOR
         ENDIF

         LP%RADIUS = LP%RADIUS*SCALE_FACTOR
         SELECT CASE (LP_SF%GEOMETRY)
            CASE (SURF_CARTESIAN)
               B1%AREA = 2._EB*LP_SF%LENGTH*LP_SF%WIDTH
            CASE (SURF_CYLINDRICAL)
               B1%AREA = 2._EB*PI*LP%RADIUS*LP_SF%LENGTH
               SCALE_FACTOR = SCALE_FACTOR**2
            CASE (SURF_SPHERICAL)
               B1%AREA = 4._EB*PI*LP%RADIUS**2
               SCALE_FACTOR = SCALE_FACTOR**3
         END SELECT

         IF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) LP%MASS = LPC%INITIAL_MASS*SCALE_FACTOR

   END SELECT

ELSEIF (LPC%LIQUID_DROPLET) THEN

   CALL PARTICLE_SIZE_WEIGHT(LP%RADIUS,LP%PWT)
   LP%MASS = FOTHPI*LPC%DENSITY*LP%RADIUS**3

ENDIF

! Set the initial inner temperature for all particles

IF (LP%OD_INDEX>0) THEN
   LP_ONE_D => MESHES(NM)%BOUNDARY_ONE_D(LP%OD_INDEX)
   IF (LPC%TMP_INITIAL>0._EB) THEN
      LP_ONE_D%TMP = LPC%TMP_INITIAL
      B1%TMP_F = LP_ONE_D%TMP(1)
      B1%TMP_B = LP_ONE_D%TMP(1)
   ELSEIF (LP_SF%THERMAL_BC_INDEX==THERMALLY_THICK) THEN
      IF (LP_SF%RAMP_T_I_INDEX > 0) THEN
         B1%TMP_F = EVALUATE_RAMP(0._EB,LP_SF%RAMP_T_I_INDEX)
         DO N=1,LP_SF%N_CELLS_INI
            LP_ONE_D%TMP(N) = EVALUATE_RAMP(LP_ONE_D%X(N),LP_SF%RAMP_T_I_INDEX)
         ENDDO
         B1%TMP_B = EVALUATE_RAMP(SUM(LP_SF%LAYER_THICKNESS),LP_SF%RAMP_T_I_INDEX)
         LP_ONE_D%TMP(0) = 2._EB*B1%TMP_F - LP_ONE_D%TMP(1)
         LP_ONE_D%TMP(LP_SF%N_CELLS_INI+1) = 2._EB*B1%TMP_B - LP_ONE_D%TMP(LP_SF%N_CELLS_INI)
      ELSE
         IF(LP_SF%TMP_INNER>0._EB) THEN
            LP_ONE_D%TMP = LP_SF%TMP_INNER
         ELSE
            LP_ONE_D%TMP = TMPA
         ENDIF
         B1%TMP_F = LP_ONE_D%TMP(1)
         B1%TMP_B = LP_ONE_D%TMP(1)
      ENDIF
   ELSE
      LP_ONE_D%TMP = TMPA
      B1%TMP_F = LP_ONE_D%TMP(1)
      B1%TMP_B = LP_ONE_D%TMP(1)
   ENDIF
ELSE
   IF (LPC%TMP_INITIAL>0._EB) THEN
      B1%TMP_F = LPC%TMP_INITIAL
      B1%TMP_B = LPC%TMP_INITIAL
   ELSE
      B1%TMP_F = TMPA
      B1%TMP_B = TMPA
   ENDIF
ENDIF

! Check if fire spreads radially over this surface type, and if so, set T_IGN appropriately

IF (LP_SF%FIRE_SPREAD_RATE>0._EB) THEN
   B1%T_IGN = T_BEGIN + SQRT((BC%X-LP_SF%XYZ(1))**2 + (BC%Y-LP_SF%XYZ(2))**2 + (BC%Z-LP_SF%XYZ(3))**2)/LP_SF%FIRE_SPREAD_RATE
ELSE  ! Assume that the ignition time is relative to the time of insertion, not the time of the simulation starting.
   B1%T_IGN = T + (LP_SF%T_IGN-T_BEGIN)
ENDIF

! Store volume over which gas-solid exchanges occur

IF (BC%X>XS .AND. BC%X<XF .AND. BC%Y>YS .AND. BC%Y<YF .AND. BC%Z>ZS .AND. BC%Z<ZF) CALL GET_RVC(NM,BC%IIG,BC%JJG,BC%KKG,LP%RVC)

END SUBROUTINE INITIALIZE_SINGLE_PARTICLE


!> \brief Determine a particles's size and weight

SUBROUTINE PARTICLE_SIZE_WEIGHT(R,PWT)
REAL(EB), INTENT(OUT):: R,PWT

IF (LPC%MONODISPERSE) THEN
   R   = 0.5_EB*LPC%DIAMETER
   PWT = 1._EB
ELSE
   CALL RANDOM_NUMBER(RN)
   STRATUM = NINT(REAL(LPC%N_STRATA,EB)*REAL(RN,EB)+0.5_EB)
   IL = LPC%STRATUM_INDEX_LOWER(STRATUM)
   IU = LPC%STRATUM_INDEX_UPPER(STRATUM)
   CALL RANDOM_CHOICE(LPC%CNF(IL:IU),LPC%R_CNF(IL:IU),IU-IL,R)
   PWT = LPC%W_CNF(STRATUM)
   IF (2._EB*R > LPC%MAXIMUM_DIAMETER) THEN
      PWT = PWT*R**3/(0.5_EB*LPC%MAXIMUM_DIAMETER)**3
      R = 0.5_EB*LPC%MAXIMUM_DIAMETER
   ENDIF
   IF (2._EB*R < LPC%MINIMUM_DIAMETER) THEN
      PWT = PWT*R**3/(0.5_EB*LPC%MINIMUM_DIAMETER)**3
      R = 0.5_EB*LPC%MINIMUM_DIAMETER
   ENDIF
ENDIF

END SUBROUTINE PARTICLE_SIZE_WEIGHT


END SUBROUTINE INSERT_ALL_PARTICLES


!> \brief Update particle position over one gas phase time step

SUBROUTINE MOVE_PARTICLES(T,DT,NM)

USE TRAN, ONLY: GET_IJK
USE COMPLEX_GEOMETRY, ONLY: CC_CGSC,CC_IDCF,CC_GASPHASE,CC_SOLID,CC_CUTCFE
USE COMPLEX_GEOMETRY_GRID, ONLY: POINT_IN_CFACE
USE CC_SCALARS, ONLY: CUTFACE_VELOCITIES
USE MATH_FUNCTIONS, ONLY: CROSS_PRODUCT
USE PHYSICAL_FUNCTIONS, ONLY: EMBER_IGNITION_MODEL, ENSURE_THERMO_TABLES_T
USE APPLE_GPU, ONLY: APPLE_PART_MOVE_GAS
INTEGER :: IFACE,ICF_OLD,ICF_NEW,INDCF,ICF_MIN,IND1,IND2
REAL(EB) :: DIST,DIST_MIN,VEL_VECTOR_1(3),VEL_VECTOR_2(3),P_VECTOR(3),TNOW,&
            DOT_NVECNEW_GVEC,DOT_NVECOLD_GVEC,DOT_NVECOLD_NEW
REAL(EB), INTENT(IN) :: T,DT
INTEGER, INTENT(IN) :: NM
REAL     :: RN
REAL(EB) :: XI,YJ,ZK,R_D,R_D_0,X_OLD,Y_OLD,Z_OLD,X_CHK,Y_CHK,Z_CHK,X_TRY,Y_TRY,Z_TRY,THETA,THETA_RN,STEP_FRACTION(-3:3),&
            DT_CFL,DT_P,STEP_FRACTION_PREVIOUS,DELTA,PVEC_L,PART_UVWMAX_LOC,MU_CACHE
LOGICAL :: HIT_SOLID,CC_CC_GASPHASE,EXTRACT_PARTICLE,SKIP_SPLAT,HANDLED_WATER_HIT,ABSORBED_EULER_HIT,WRAPPED_CORNER
INTEGER :: IP,IC_NEW,IIG_OLD,JJG_OLD,KKG_OLD,IIG_MU,JJG_MU,KKG_MU,IIG_TRY,JJG_TRY,KKG_TRY,IW,IC_OLD,IOR_HIT,&
           N_ITER,ITER,I_COORD,J_COORD,IC_TRY,IOR_ORIGINAL,IIG_ORIG,JJG_ORIG,KKG_ORIG,N_THREADS_PART
TYPE (LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP
TYPE (LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE (SURFACE_TYPE), POINTER :: SF
TYPE(CFACE_TYPE), POINTER :: CFA_OLD,CFA_NEW
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC,CFA_OLD_BC,CFA_NEW_BC
LOGICAL :: TEST_POS, BOUNCE_CF, IN_CFACE, SLIDE_CF, EXT_CFACE
LOGICAL, ALLOCATABLE :: GPU_MOVED(:)
INTEGER :: DIND, MADD(3,3), II_CC, JJ_CC, KK_CC
INTEGER, PARAMETER :: EYE3(1:3,1:3)=RESHAPE( (/1,0,0, 0,1,0, 0,0,1 /), (/3,3/) )

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)
CALL ENSURE_THERMO_TABLES_T()

! Zero out max particle velocity if CFL number is to be bound by particle speed.

PART_UVWMAX = 0._EB

IF (PARTICLE_DRAG) THEN
   FVX_D = 0._EB
   FVY_D = 0._EB
   FVZ_D = 0._EB
ENDIF

IF (MESHES(NM)%NLP==0) RETURN

IF (.NOT. PART_SOA_CONFIG_INIT) CALL PART_SOA_INIT_CONFIG()
IF (PART_SOA_ENABLED .AND. .NOT. CC_IBM) THEN
   CALL MOVE_PARTICLES_SOA(T,DT,NM)
   T_USED(8)=T_USED(8)+CURRENT_TIME()-TNOW
   RETURN
ENDIF

CALL ENSURE_THERMO_TABLES_T()
IF (CC_IBM) CALL CUTFACE_VELOCITIES(NM,U,V,W,CUTFACES=.TRUE.)

ALLOCATE(GPU_MOVED(NLP))
CALL APPLE_PART_MOVE_GAS(NM,T,DT,GPU_MOVED,CC_GASPHASE,CC_CGSC)

PART_UVWMAX_LOC = 0._EB

N_THREADS_PART = 1
!$ N_THREADS_PART = OMP_GET_MAX_THREADS()
PART_OMP_ACTIVE = (NLP >= 256 .AND. .NOT. CC_IBM .AND. N_THREADS_PART > 1)

! Loop through all Lagrangian particles and move them one time step

!$OMP PARALLEL DO SCHEDULE(DYNAMIC,64) IF(PART_OMP_ACTIVE) &
!$OMP DEFAULT(SHARED) REDUCTION(MAX:PART_UVWMAX_LOC) &
!$OMP PRIVATE(IP,IFACE,ICF_OLD,ICF_NEW,INDCF,ICF_MIN,IND1,IND2,DIST,DIST_MIN,VEL_VECTOR_1,VEL_VECTOR_2,P_VECTOR, &
!$OMP         DOT_NVECNEW_GVEC,DOT_NVECOLD_GVEC,DOT_NVECOLD_NEW,RN,XI,YJ,ZK,R_D,R_D_0,X_OLD,Y_OLD,Z_OLD, &
!$OMP         X_CHK,Y_CHK,Z_CHK,X_TRY,Y_TRY,Z_TRY,THETA,THETA_RN,STEP_FRACTION,DT_CFL,DT_P, &
!$OMP         STEP_FRACTION_PREVIOUS,DELTA,PVEC_L,MU_CACHE,HIT_SOLID,CC_CC_GASPHASE,EXTRACT_PARTICLE,SKIP_SPLAT, &
!$OMP         HANDLED_WATER_HIT,ABSORBED_EULER_HIT,WRAPPED_CORNER, &
!$OMP         IC_NEW,IIG_OLD,JJG_OLD,KKG_OLD,IIG_MU,JJG_MU,KKG_MU,IIG_TRY,JJG_TRY,KKG_TRY,IW,IC_OLD,IOR_HIT, &
!$OMP         N_ITER,ITER,I_COORD,J_COORD,IC_TRY,IOR_ORIGINAL,IIG_ORIG,JJG_ORIG,KKG_ORIG, &
!$OMP         LP,LPC,SF,CFA_OLD,CFA_NEW,BC,CFA_OLD_BC,CFA_NEW_BC, &
!$OMP         TEST_POS,BOUNCE_CF,IN_CFACE,SLIDE_CF,EXT_CFACE,DIND,MADD,II_CC,JJ_CC,KK_CC)
PARTICLE_LOOP: DO IP=1,NLP

   IF (GPU_MOVED(IP)) CYCLE PARTICLE_LOOP

   ! Assign particle (LP%) and particle class (LPC%) shortcuts

   LP  => LAGRANGIAN_PARTICLE(IP)
   LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
   SF  => SURFACE(LPC%SURF_INDEX)
   BC  => BOUNDARY_COORD(LP%BC_INDEX)

   ! Determine the limiting time step (DT_P) to ensure particle does not traverse more than a single grid cell

   DT_CFL = MIN(DX(BC%IIG)/(ABS(LP%U)+TWENTY_EPSILON_EB),DY(BC%JJG)/&
      (ABS(LP%V)+TWENTY_EPSILON_EB),DZ(BC%KKG)/(ABS(LP%W)+TWENTY_EPSILON_EB))
   N_ITER = CEILING(DT/(0.90_EB*DT_CFL))
   DT_P   = DT/REAL(N_ITER,EB)

   ! Initialize drag terms and per-particle viscosity cell cache

   LP%ACCEL_X = 0._EB
   LP%ACCEL_Y = 0._EB
   LP%ACCEL_Z = 0._EB
   IIG_MU = -1 ; JJG_MU = -1 ; KKG_MU = -1 ; MU_CACHE = 0._EB
   SKIP_SPLAT = .FALSE.

   ! Save value of IOR to determine if the particle hit any surface during the time step

   IOR_ORIGINAL = BC%IOR
   IIG_ORIG     = BC%IIG
   JJG_ORIG     = BC%JJG
   KKG_ORIG     = BC%KKG

   ! Note if Particle was attached to an external CFACE:
   EXT_CFACE = .FALSE.
   IF(LP%CFACE_INDEX==EXTERNAL_CFACE) THEN
      EXT_CFACE = .TRUE.; LP%CFACE_INDEX = 0
   ENDIF

   ! Sub-timesteps

   TIME_STEP_LOOP: DO ITER=1,N_ITER

      ! Determine particle radius

      IF (LPC%MASSLESS_TARGET) THEN
         ! If there is a path ramp, move the target
         IF (LP%PATH_PARTICLE) THEN
            CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,IIG_OLD,JJG_OLD,KKG_OLD)
            IC_OLD = CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD)
            X_OLD = BC%X ; Y_OLD = BC%Y ; Z_OLD = BC%Z
            R_D = 0._EB ; R_D_0 = 0._EB
            CALL MOVE_IN_GAS(T,DT,DT_P,NM,IP,LP,LPC,SF,BC,XI,YJ,ZK,X_OLD,Y_OLD,Z_OLD, &
                             IIG_OLD,JJG_OLD,KKG_OLD,IC_OLD,R_D,R_D_0,IIG_MU,JJG_MU,KKG_MU,MU_CACHE,PART_UVWMAX_LOC)
            CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,BC%IIG,BC%JJG,BC%KKG)
            BC%II = BC%IIG; BC%JJ = BC%JJG; BC%KK = BC%KKG
         ENDIF
         EXIT TIME_STEP_LOOP
      ENDIF
      IF (LPC%LIQUID_DROPLET .OR. LPC%SOLID_PARTICLE) THEN
         R_D = LP%RADIUS
      ELSEIF (LPC%MASSLESS_TRACER) THEN
         R_D = 0._EB
      ENDIF

      ! Throw out particles that have run out of mass.

      IF (.NOT.LPC%MASSLESS_TRACER .AND. R_D<LPC%KILL_RADIUS) EXIT TIME_STEP_LOOP

      ! Save original particle radius.

      R_D_0 = R_D

      ! Determine the current coordinates of the particle (reuse prior iteration's GET_IJK when ITER>1)

      IF (ITER==1) THEN
         CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,IIG_OLD,JJG_OLD,KKG_OLD)
      ELSE
         IIG_OLD = BC%IIG
         JJG_OLD = BC%JJG
         KKG_OLD = BC%KKG
      ENDIF

      IC_OLD = CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD)

      X_OLD = BC%X
      Y_OLD = BC%Y
      Z_OLD = BC%Z

      ! Throw out particles that are inside a solid obstruction unless they are following a path

      IF ((CELL(IC_OLD)%SOLID .OR. CELL(IC_OLD)%EXTERIOR) .AND. .NOT. LP%PATH_PARTICLE ) THEN
         BC%X = 1.E6_EB
         EXIT TIME_STEP_LOOP
      ENDIF

      ! Move the particle one sub-time-step

      SOLID_GAS_MOVE: IF (BC%IOR/=0 .AND. LPC%ADHERE_TO_SOLID) THEN

         BC%X = X_OLD + LP%U*DT_P
         BC%Y = Y_OLD + LP%V*DT_P
         BC%Z = Z_OLD + LP%W*DT_P

      ELSE SOLID_GAS_MOVE

         CALL MOVE_IN_GAS(T,DT,DT_P,NM,IP,LP,LPC,SF,BC,XI,YJ,ZK,X_OLD,Y_OLD,Z_OLD, &
                          IIG_OLD,JJG_OLD,KKG_OLD,IC_OLD,R_D,R_D_0,IIG_MU,JJG_MU,KKG_MU,MU_CACHE,PART_UVWMAX_LOC)

         ! If the particle is massless or does not move, go on to the next particle

         IF (LPC%MASSLESS_TRACER .OR. LP%PWT<=TWENTY_EPSILON_EB .OR. (LPC%STATIC .AND. .NOT.LP%EMBER)) EXIT TIME_STEP_LOOP

      ENDIF SOLID_GAS_MOVE

      ! Determine the cell indices of the new particle location.

      CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,BC%IIG,BC%JJG,BC%KKG)
      BC%II = BC%IIG; BC%JJ = BC%JJG; BC%KK = BC%KKG
      X_CHK = BC%X ; Y_CHK = BC%Y ; Z_CHK = BC%Z

      ! If the particle is not near a boundary cell, cycle.

      CC_CC_GASPHASE = .TRUE.
      IF (CC_IBM) THEN
         IF (CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_CGSC)/=CC_GASPHASE) &
            CC_CC_GASPHASE = .FALSE.
      ENDIF

      IC_NEW = CELL_INDEX(BC%IIG,BC%JJG,BC%KKG)

      IF ((IC_OLD==0 .OR. IC_NEW==0) .AND. CC_CC_GASPHASE) THEN
         BC%IOR = 0
         LP%CFACE_INDEX = 0
         CYCLE TIME_STEP_LOOP
      ENDIF

      ! The next big loops are to determine if the particle or droplet has hit a solid surface.
      ! HIT_SOLID indicates that it has.

      HIT_SOLID = .FALSE.
      IW = 0

      ! Determine if the particle is near a CFACE, and if so, change its trajectory

      CFACE_SEARCH: IF (CC_IBM) THEN

         ICF_OLD   = LP%CFACE_INDEX; ICF_NEW   = 0
         INDCF     = CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_IDCF)
         BOUNCE_CF = .TRUE.

         IF ( INDCF < 1 ) THEN
            PARTICLE_POSITION_IF: IF (CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_CGSC)==CC_SOLID) THEN
               ! Kinematics of a surface particle moving on Horizontal GEOM surface and passing to CC_SOLID cell.
               ! Bounce back on random direction, maintaining CFACE_INDEX:

               IF (ICF_OLD /= 0 .AND. ABS(LP%W)<TWENTY_EPSILON_EB) THEN ! Particle already attached to ICF_OLD.
                  CALL RANDOM_NUMBER(RN)
                  DIST_MIN = (1._EB-SIGN(1._EB,LP%V))*PI/2._EB
                  IF(ABS(LP%U) > TWENTY_EPSILON_EB) DIST_MIN = ATAN2(LP%V,LP%U)
                  THETA_RN = PI*(REAL(RN,EB)+0.5_EB)+DIST_MIN
                  VEL_VECTOR_1(1) = COS(THETA_RN)
                  VEL_VECTOR_1(2) = SIN(THETA_RN)
                  VEL_VECTOR_1(3) = 0._EB
                  BC%X=X_OLD; BC%Y=Y_OLD; BC%Z=Z_OLD
                  LP%U = VEL_VECTOR_1(1)*LPC%HORIZONTAL_VELOCITY
                  LP%V = VEL_VECTOR_1(2)*LPC%HORIZONTAL_VELOCITY
                  LP%W = VEL_VECTOR_1(3)*LPC%VERTICAL_VELOCITY
                  BOUNCE_CF = .FALSE.
               ELSE
                  ! Search for cut-cell in the direction of -GVEC:
                  DIND = MAXLOC(ABS(GVEC(1:3)),DIM=1); MADD(1:3,1:3) = -INT(SIGN(1._EB,GVEC(DIND)))*EYE3
                  II_CC = MAX(0,MIN(IBP1,BC%IIG+MADD(1,DIND)))
                  JJ_CC = MAX(0,MIN(JBP1,BC%JJG+MADD(2,DIND)))
                  KK_CC = MAX(0,MIN(KBP1,BC%KKG+MADD(3,DIND)))
                  INDCF = CCVAR(II_CC,JJ_CC,KK_CC,CC_IDCF) ! One cell up
                  IF(INDCF<1) THEN ! Two cells up
                     MADD(1:3,1:3) = -2*INT(SIGN(1._EB,GVEC(DIND)))*EYE3
                     II_CC = MAX(0,MIN(IBP1,BC%IIG+MADD(1,DIND)))
                     JJ_CC = MAX(0,MIN(JBP1,BC%JJG+MADD(2,DIND)))
                     KK_CC = MAX(0,MIN(KBP1,BC%KKG+MADD(3,DIND)))
                     INDCF = CCVAR(II_CC,JJ_CC,KK_CC,CC_IDCF)
                  ENDIF
               ENDIF
            ELSEIF(CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_CGSC)==CC_CUTCFE .AND. ICF_OLD/=0) THEN PARTICLE_POSITION_IF
               ! Kinematics of Particle moving horizontaly and falling over side walls, or falling of side walls and
               ! moving underneath of object.
               CFA_OLD => CFACE(ICF_OLD)
               CFA_OLD_BC => BOUNDARY_COORD(CFA_OLD%BC_INDEX)
               DOT_NVECOLD_GVEC = DOT_PRODUCT(CFA_OLD_BC%NVEC,GVEC/(NORM2(GVEC)+TWENTY_EPSILON_EB))
               IF(DOT_NVECOLD_GVEC<-0.99_EB) THEN ! ICF_OLD looking up, search for side walls in the max GVEC component direction.
                  ! Assume Particle has fallen of a side. Search for cut-cell in the direction of GVEC:
                  DIND = MAXLOC(ABS(GVEC(1:3)),DIM=1); MADD(1:3,1:3) = INT(SIGN(1._EB,GVEC(DIND)))*EYE3
                  II_CC = MAX(0,MIN(IBP1,BC%IIG+MADD(1,DIND)))
                  JJ_CC = MAX(0,MIN(JBP1,BC%JJG+MADD(2,DIND)))
                  KK_CC = MAX(0,MIN(KBP1,BC%KKG+MADD(3,DIND)))
                  INDCF = CCVAR(II_CC,JJ_CC,KK_CC,CC_IDCF)
                  IF(INDCF<1) THEN
                     MADD(1:3,1:3) = 2*INT(SIGN(1._EB,GVEC(DIND)))*EYE3
                     II_CC = MAX(0,MIN(IBP1,BC%IIG+MADD(1,DIND)))
                     JJ_CC = MAX(0,MIN(JBP1,BC%JJG+MADD(2,DIND)))
                     KK_CC = MAX(0,MIN(KBP1,BC%KKG+MADD(3,DIND)))
                     INDCF = CCVAR(II_CC,JJ_CC,KK_CC,CC_IDCF)
                  ENDIF
               ELSEIF(ABS(DOT_NVECOLD_GVEC)<0.01_EB) THEN ! ICF_OLD lookinf sideways, search in the X-Y directions for plane walls:
                  ! Search for cut-cell in the direction of max X-Y
                  LOOP_X : DO I_COORD=-1,1
                     DO J_COORD=-1,1
                        MADD(3,3)=ABS(I_COORD)+ABS(J_COORD); IF(ANY(MADD(3,3)==(/0,2/))) CYCLE
                        II_CC = MAX(0,MIN(IBP1,BC%IIG+I_COORD))
                        JJ_CC = MAX(0,MIN(JBP1,BC%JJG+J_COORD))
                        INDCF = CCVAR(II_CC,JJ_CC,BC%KKG,CC_IDCF)
                        IF(INDCF>0) THEN
                           DO IFACE=1,CUT_FACE(INDCF)%NFACE  ! Loop through CFACEs and find the one closest to the particle
                              ICF_NEW = CUT_FACE(INDCF)%CFACE_INDEX(IFACE)
                              CFA_NEW => CFACE(ICF_NEW)
                              CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
                              DOT_NVECNEW_GVEC = DOT_PRODUCT(CFA_NEW_BC%NVEC,GVEC/(NORM2(GVEC)+TWENTY_EPSILON_EB))
                              IF(DOT_NVECNEW_GVEC>0.99_EB) THEN ! ICF_NEW looking down, particle movin on side wall.
                                 BOUNCE_CF = .FALSE.
                                 EXIT LOOP_X
                              ENDIF
                           ENDDO
                        ENDIF
                     ENDDO
                  ENDDO LOOP_X
                  IF(BOUNCE_CF) INDCF=-1
                  BOUNCE_CF = .TRUE.
               ENDIF
            ENDIF PARTICLE_POSITION_IF
         ENDIF

         ! Check if there are CFACEs in this cell:
         INDCF_POS : IF ( INDCF > 0 ) THEN  ! Current grid cell has CFACEs
            SLIDE_CF  = .FALSE.
            ! Drop if cell with boundary cut-faces found is outside mesh, no CFACEs defined.
            IF (CELL(CELL_INDEX(CUT_FACE(INDCF)%IJK(1),CUT_FACE(INDCF)%IJK(2),CUT_FACE(INDCF)%IJK(3)))%EXTERIOR) THEN
               IF(ICF_OLD>0) LP%CFACE_INDEX = EXTERNAL_CFACE
               SKIP_SPLAT = .TRUE.
               EXIT TIME_STEP_LOOP
            ENDIF

            ICF_MIN = 0
            ! First test same slope faces:
            IF(ICF_OLD>0) THEN
               CFA_OLD    => CFACE(ICF_OLD); CFA_OLD_BC => BOUNDARY_COORD(CFA_OLD%BC_INDEX)
               DO IFACE=1,CUT_FACE(INDCF)%NFACE
                  ICF_NEW = CUT_FACE(INDCF)%CFACE_INDEX(IFACE)
                  CFA_NEW => CFACE(ICF_NEW); CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
                  IF(DOT_PRODUCT(CFA_OLD_BC%NVEC,CFA_NEW_BC%NVEC)<=0.99_EB) CYCLE
                  CALL POINT_IN_CFACE(NM,BC%X,BC%Y,BC%Z,ICF_NEW,IN_CFACE);
                  IF(IN_CFACE) THEN; ICF_MIN = ICF_NEW; EXIT; ENDIF
               ENDDO
            ENDIF
            ! Other Faces:
            IF(ICF_MIN==0) THEN
               DIST_MIN = 1.E6_EB;
               DO IFACE=1,CUT_FACE(INDCF)%NFACE  ! Loop through CFACEs and find the one closest to the particle
                  ICF_NEW = CUT_FACE(INDCF)%CFACE_INDEX(IFACE)
                  CALL POINT_IN_CFACE(NM,BC%X,BC%Y,BC%Z,ICF_NEW,IN_CFACE);
                  IF(IN_CFACE) THEN
                     ICF_MIN = ICF_NEW; EXIT
                  ENDIF
                  CFA_NEW => CFACE(ICF_NEW); CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
                  DIST = (BC%X-CFA_NEW_BC%X)**2 + (BC%Y-CFA_NEW_BC%Y)**2 + (BC%Z-CFA_NEW_BC%Z)**2
                  IF (DIST<DIST_MIN) THEN
                     DIST_MIN = DIST
                     ICF_MIN = ICF_NEW
                  ENDIF
               ENDDO
            ENDIF
            ICF_NEW = ICF_MIN

            ! Now test case of ICF_NEW same as previous CFACE_INDEX and it's normal opposite to GVEC:
            IF (ICF_OLD>0 .AND. ICF_NEW>0) THEN

               ! Old CFACE:
               CFA_OLD    => CFACE(ICF_OLD)
               CFA_OLD_BC => BOUNDARY_COORD(CFA_OLD%BC_INDEX)
               ! New CFACE:
               CFA_NEW => CFACE(ICF_NEW)
               CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)

               DOT_NVECOLD_GVEC= DOT_PRODUCT(CFA_OLD_BC%NVEC,GVEC/(NORM2(GVEC)+TWENTY_EPSILON_EB))
               DOT_NVECOLD_NEW = DOT_PRODUCT(CFA_OLD_BC%NVEC,CFA_NEW_BC%NVEC)
               IN_CFACE=.TRUE.
               ! Test for case of CFACE_INDEX switching to an ICF_NEW with similar slope, if so don't do anything.
               IF (.NOT.(ICF_OLD/=ICF_NEW .AND. DOT_NVECOLD_NEW>0.99_EB) ) THEN

                  IF (ICF_OLD/=ICF_NEW .AND. DOT_NVECOLD_NEW<=0.99_EB) THEN
                     ! Case of switching to different ICF_NEW with different slope:
                     DOT_NVECNEW_GVEC = DOT_PRODUCT(CFA_NEW_BC%NVEC,GVEC/(NORM2(GVEC)+TWENTY_EPSILON_EB))
                     IF(DOT_NVECOLD_GVEC<-0.99_EB) THEN ! Only for slopes less than 8 degrees. CFACE looking up.
                        ! If ICF_NEW is almost vertical pointing in the direction of velocity, set creep velocity.
                        IF(ABS(DOT_NVECNEW_GVEC)<0.01_EB .AND. (CFA_NEW_BC%Z<CFA_OLD_BC%Z)) IN_CFACE=.FALSE.
                     ELSEIF(ABS(DOT_NVECOLD_GVEC)<0.01_EB) THEN ! Side walls almost 90 deg resp to gravity.
                        ! Switching from side wall to ICF_NEW pointing downwards, depends on underside conditions.
                        IF(ABS(DOT_NVECNEW_GVEC)>0.99_EB .AND. (CFA_NEW_BC%Z<CFA_OLD_BC%Z)) IN_CFACE=.FALSE.
                     ELSE
                        LP%CFACE_INDEX = 0
                        BC%IOR = 0
                        SLIDE_CF  = .TRUE.
                     ENDIF
                  ELSE ! ICF_OLD==ICF_NEW.
                     ! Here we test if LP lays outside of CFACE ICF_OLD polygon, being ICF_OLD a 'top' CFACE.
                     ! If so, attach to the most vertical CFACE in surrounding cells (drop in the sides).
                     CALL POINT_IN_CFACE(NM,BC%X,BC%Y,BC%Z,ICF_OLD,IN_CFACE)
                     IF(.NOT.IN_CFACE)THEN
                        ! Select another CFACE in the cell:
                        DIST_MIN = 0.5_EB*MAX(DX(BC%IIG),DY(BC%JJG),DZ(BC%KKG)); ICF_MIN=0
                        DO IFACE=1,CUT_FACE(INDCF)%NFACE  ! Loop through CFACEs and find the one closest to the particle
                           ICF_NEW = CUT_FACE(INDCF)%CFACE_INDEX(IFACE); IF(ICF_OLD==ICF_NEW) CYCLE
                           CFA_NEW => CFACE(ICF_NEW); CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
                           DIST = SQRT((BC%X-CFA_NEW_BC%X)**2 + (BC%Y-CFA_NEW_BC%Y)**2 + (BC%Z-CFA_NEW_BC%Z)**2)
                           IF (DIST<DIST_MIN) THEN
                              DIST_MIN = DIST
                              ICF_MIN = ICF_NEW
                           ENDIF
                        ENDDO
                        IF (ICF_MIN/=0) THEN ! We found a different CFACE.
                           ICF_NEW = ICF_MIN
                           CFA_NEW => CFACE(ICF_NEW); CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
                           ! Do not fix velocity if found CFACE is not at lower height than CFACE_INDEX one.
                           IF ((CFA_NEW_BC%Z>(CFA_OLD_BC%Z-TWENTY_EPSILON_EB))) IN_CFACE = .TRUE.
                        ELSE ! CFACE not found, continue with CFACE_INDEX face if close, else drop.
                           DIST = SQRT((BC%X-CFA_OLD_BC%X)**2 + (BC%Y-CFA_OLD_BC%Y)**2 + (BC%Z-CFA_OLD_BC%Z)**2)
                           IF (DIST>0.2_EB*MAX(DX(BC%IIG),DY(BC%JJG),DZ(BC%KKG)) .AND. &
                               DOT_PRODUCT(CFA_OLD_BC%NVEC,(/LP%U,LP%V,LP%W/))>-TWENTY_EPSILON_EB) THEN
                              LP%CFACE_INDEX = 0
                              BC%IOR = 0
                              SLIDE_CF  = .TRUE.
                           ELSE
                              ICF_NEW = ICF_OLD
                              IN_CFACE = .TRUE.
                           ENDIF
                        ENDIF
                     ENDIF
                  ENDIF

                  IF(.NOT.IN_CFACE .AND. LP%CFACE_INDEX>0)THEN
                     IF(DOT_NVECOLD_GVEC<-0.99_EB .AND. ABS(DOT_NVECNEW_GVEC)<0.01_EB) THEN !Slope less than 8 deg. CFACE up.
                        ! ICF_NEW found almost vertical pointing in the direction of velocity, set creep velocity.
                        LP%U = 0._EB
                        LP%V = 0._EB
                        LP%W = SIGN(1._EB,GVEC(3))*LPC%VERTICAL_VELOCITY
                        LP%CFACE_INDEX = ICF_NEW
                        BC%IOR = 1
                        HIT_SOLID = .TRUE.
                        SLIDE_CF  = .TRUE.
                     ELSEIF(ABS(DOT_NVECOLD_GVEC)<0.01_EB) THEN ! Side walls almost 90 deg resp to gravity.
                        ! Switching from side wall to ICF_NEW pointing downwards, depends on underside conditions.
                        IF (LPC%SOLID_PARTICLE) THEN
                           LP%CFACE_INDEX = 0
                           BC%IOR = 0
                           SLIDE_CF  = .TRUE.
                        ELSEIF (.NOT.SURFACE(CFACE(ICF_NEW)%SURF_INDEX)%ALLOW_UNDERSIDE_PARTICLES) THEN
                           CFA_NEW => CFACE(ICF_NEW); CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
                           DOT_NVECOLD_NEW = DOT_PRODUCT(CFA_OLD_BC%NVEC,CFA_NEW_BC%NVEC)
                           IF (DOT_NVECOLD_NEW>0.99_EB) THEN ! ICF_NEW also vertical, particle movin on side wall.
                              LP%CFACE_INDEX = ICF_NEW
                              BC%IOR = 1
                              HIT_SOLID = .TRUE.
                              SLIDE_CF  = .TRUE.
                           ELSE ! ICF_NEW is tilted respect to ICF_OLD, particle falls down slope.
                              CALL RANDOM_NUMBER(RN)
                              BC%X = BC%X + REAL(RN,EB)*(CFA_NEW_BC%X-BC%X)
                              BC%Y = BC%Y + REAL(RN,EB)*(CFA_NEW_BC%Y-BC%Y)
                              BC%Z = BC%Z + REAL(RN,EB)*(CFA_NEW_BC%Z-BC%Z)
                              LP%U = 0._EB
                              LP%V = 0._EB
                              LP%W = -LPC%VERTICAL_VELOCITY
                              LP%CFACE_INDEX = 0
                              BC%IOR = 0
                              SLIDE_CF  = .TRUE.
                           ENDIF
                        ELSE
                           DOT_NVECOLD_NEW = DOT_PRODUCT(CFA_OLD_BC%NVEC,CFA_NEW_BC%NVEC)
                           IF (DOT_NVECOLD_NEW>0.99_EB) THEN ! OLD and NEW CFACEs are aligned.
                              LP%CFACE_INDEX = ICF_NEW
                              BC%IOR = 1
                              HIT_SOLID = .TRUE.
                              SLIDE_CF  = .TRUE.
                           ELSE ! OLD and NEW CFACEs are not aligned, ICF_OLD 90 deg resp to gravity.
                              CFA_NEW => CFACE(ICF_NEW); CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
                              CALL RANDOM_NUMBER(RN);
                              BC%X = BC%X + REAL(RN,EB)*(CFA_NEW_BC%X-BC%X)
                              BC%Y = BC%Y + REAL(RN,EB)*(CFA_NEW_BC%Y-BC%Y)
                              BC%Z = BC%Z + REAL(RN,EB)*(CFA_NEW_BC%Z-BC%Z)
                              THETA_RN = TWOPI*REAL(RN,EB)
                              CALL CROSS_PRODUCT(VEL_VECTOR_2,CFA_NEW_BC%NVEC,GVEC)
                              IF(NORM2(VEL_VECTOR_2)<TWENTY_EPSILON_EB) THEN ! Use a random direction in the CFACE plane.
                                 IND1 = CFA_NEW%CUT_FACE_IND1
                                 IND2 = CFA_NEW%CUT_FACE_IND2
                                 VEL_VECTOR_2 = CUT_FACE(IND1)%XYZVERT(1:3,CUT_FACE(IND1)%CFELEM(1,IND2))-&
                                                CUT_FACE(IND1)%XYZVERT(1:3,CUT_FACE(IND1)%CFELEM(2,IND2))
                              ENDIF
                              VEL_VECTOR_2 = VEL_VECTOR_2/NORM2(VEL_VECTOR_2)
                              CALL CROSS_PRODUCT(VEL_VECTOR_1,VEL_VECTOR_2,CFA_NEW_BC%NVEC)
                              ! The surface is tilted; particles go down slope:
                              LP%U = (VEL_VECTOR_1(1)*COS(THETA_RN)+VEL_VECTOR_2(1)*SIN(THETA_RN))*LPC%HORIZONTAL_VELOCITY
                              LP%V = (VEL_VECTOR_1(2)*COS(THETA_RN)+VEL_VECTOR_2(2)*SIN(THETA_RN))*LPC%HORIZONTAL_VELOCITY
                              LP%W = (VEL_VECTOR_1(3)*COS(THETA_RN)+VEL_VECTOR_2(3)*SIN(THETA_RN))*LPC%VERTICAL_VELOCITY
                              LP%CFACE_INDEX = ICF_NEW
                              BC%IOR = 1
                              HIT_SOLID = .TRUE.
                              SLIDE_CF  = .TRUE.
                           ENDIF
                        ENDIF
                     ENDIF
                  ENDIF
               ENDIF

            ENDIF


            SLIDE_CF_IF : IF (.NOT.SLIDE_CF) THEN ! Avoid this block in case droplet falls on an obstacle side (filled before).

               CFA_NEW => CFACE(ICF_NEW)
               CFA_NEW_BC => BOUNDARY_COORD(CFA_NEW%BC_INDEX)
               DOT_NVECNEW_GVEC = DOT_PRODUCT(CFA_NEW_BC%NVEC,GVEC/(NORM2(GVEC)+TWENTY_EPSILON_EB))

               ! If the CFACE normal points up, force the particle to follow the contour. If the normal points down,
               ! put the particle back into the gas phase.

               P_VECTOR = (/BC%X-CFA_NEW_BC%X, BC%Y-CFA_NEW_BC%Y, BC%Z-CFA_NEW_BC%Z/) ! NEW CFACE to particle position vector.
               PVEC_L   = NORM2(P_VECTOR)
               TEST_POS = .FALSE.; IF (ICF_OLD == 0) TEST_POS = DOT_PRODUCT(CFA_NEW_BC%NVEC,P_VECTOR) > TWENTY_EPSILON_EB
               DIST = TWENTY_EPSILON_EB; IF (SURFACE(CFACE(ICF_NEW)%SURF_INDEX)%ALLOW_UNDERSIDE_PARTICLES) DIST = 1._EB
               CFACE_ATTACH : IF (DOT_NVECNEW_GVEC>DIST .OR. TEST_POS) THEN

                  ! Normal points down or particle in gas phase.
                  ! If particle is coming from another mesh, attach to ICF_NEW.
                  IF(EXT_CFACE .AND. BC%IOR>0) THEN
                     LP%CFACE_INDEX = ICF_NEW
                     HIT_SOLID = .TRUE.
                  ENDIF
                  ! If solid particle let particle move freely.
                  IF (LPC%SOLID_PARTICLE) THEN
                     LP%CFACE_INDEX = 0
                     BC%IOR = 0
                     HIT_SOLID = .FALSE.
                  ENDIF

               ELSE  CFACE_ATTACH ! normal points up; determine direction for particle to move

                  IF(LPC%ADHERE_TO_SOLID) THEN
                     CALL CROSS_PRODUCT(VEL_VECTOR_1,CFA_NEW_BC%NVEC,GVEC)
                     CALL CROSS_PRODUCT(VEL_VECTOR_2,VEL_VECTOR_1,CFA_NEW_BC%NVEC)
                     CFACE_SLOPE : IF (NORM2(VEL_VECTOR_2) > TWENTY_EPSILON_EB .AND. ABS(LP%W) > TWENTY_EPSILON_EB) THEN
                        ! The surface is tilted; particles go down slope:
                        THETA_RN = ACOS(MAX(-1._EB,MIN(1._EB,DOT_NVECNEW_GVEC)))
                        DIST_MIN= ABS(LPC%HORIZONTAL_VELOCITY*COS(THETA_RN)**2+LPC%VERTICAL_VELOCITY*SIN(THETA_RN)**2)
                        VEL_VECTOR_1 = VEL_VECTOR_2/NORM2(VEL_VECTOR_2)
                        LP%U = VEL_VECTOR_1(1)*DIST_MIN
                        LP%V = VEL_VECTOR_1(2)*DIST_MIN
                        LP%W = VEL_VECTOR_1(3)*DIST_MIN
                     ELSEIF (BC%IOR==0) THEN  CFACE_SLOPE ! surface is flat and particle has no direction,
                                                          ! particle is given random direction
                        CALL RANDOM_NUMBER(RN)
                        THETA_RN = TWOPI*REAL(RN,EB)
                        VEL_VECTOR_1(IAXIS) = COS(THETA_RN)
                        VEL_VECTOR_1(JAXIS) = SIN(THETA_RN)
                        VEL_VECTOR_1(KAXIS) = 0._EB
                        LP%U = VEL_VECTOR_1(IAXIS)*LPC%HORIZONTAL_VELOCITY
                        LP%V = VEL_VECTOR_1(JAXIS)*LPC%HORIZONTAL_VELOCITY
                        LP%W = VEL_VECTOR_1(KAXIS)*LPC%VERTICAL_VELOCITY
                     ELSEIF (ABS(DOT_NVECNEW_GVEC)<0.99_EB .AND. ICF_OLD/=0 .AND. ABS(LP%W)<TWENTY_EPSILON_EB) THEN CFACE_SLOPE
                        ! Particle moving in horizontal direction and assumed crossing into solid.
                        ! Bounce back on random direction, maintaining CFACE_INDEX:
                        IF (DOT_PRODUCT( (/ LP%U, LP%V /) ,CFA_NEW_BC%NVEC(IAXIS:JAXIS))<-TWENTY_EPSILON_EB)THEN
                           CALL RANDOM_NUMBER(RN)
                           DIST_MIN = (1._EB-SIGN(1._EB,LP%V))*PI/2._EB
                           IF(ABS(LP%U) > TWENTY_EPSILON_EB) DIST_MIN = ATAN2(LP%V,LP%U)
                           THETA_RN = PI*(REAL(RN,EB)+0.5_EB)+DIST_MIN
                           VEL_VECTOR_1(1) = COS(THETA_RN)
                           VEL_VECTOR_1(2) = SIN(THETA_RN)
                           VEL_VECTOR_1(3) = 0._EB
                           BC%X=X_OLD; BC%Y=Y_OLD; BC%Z=Z_OLD
                           LP%U = VEL_VECTOR_1(1)*LPC%HORIZONTAL_VELOCITY
                           LP%V = VEL_VECTOR_1(2)*LPC%HORIZONTAL_VELOCITY
                           LP%W = VEL_VECTOR_1(3)*LPC%VERTICAL_VELOCITY
                           EXIT TIME_STEP_LOOP
                        ENDIF
                     ENDIF CFACE_SLOPE
                  ELSE
                      LP%U = 0._EB
                      LP%V = 0._EB
                      LP%W = 0._EB
                  ENDIF

                  ! If the particle is inside the solid, move it to the surface in the normal direction.

                  PVEC_L = NORM2(P_VECTOR)
                  IF (PVEC_L>TWENTY_EPSILON_EB) THEN
                     THETA = ACOS(MAX(-1._EB,MIN(1._EB,DOT_PRODUCT(CFA_NEW_BC%NVEC,P_VECTOR/PVEC_L))))
                     IF (THETA>PIO2) THEN
                        DELTA = PVEC_L*SIN(THETA-0.5_EB*PI)+TWENTY_EPSILON_EB
                        BC%X = BC%X + DELTA*CFA_NEW_BC%NVEC(1)
                        BC%Y = BC%Y + DELTA*CFA_NEW_BC%NVEC(2)
                        BC%Z = BC%Z + DELTA*CFA_NEW_BC%NVEC(3)
                     ENDIF
                  ENDIF
                  LP%CFACE_INDEX = ICF_NEW
                  BC%IOR = 1
                  HIT_SOLID = .TRUE.

                  CALL VENT_PARTICLE_EXTRACTION(LP,LPC,BC,R_D,HIT_SOLID,EXTRACT_PARTICLE,CFACE_INDEX=ICF_NEW)
                  IF (EXTRACT_PARTICLE) EXIT TIME_STEP_LOOP

               ENDIF CFACE_ATTACH

            ENDIF SLIDE_CF_IF

         ELSEIF (CCVAR(BC%IIG,BC%JJG,BC%KKG,CC_CGSC)/=CC_GASPHASE .AND. BOUNCE_CF) THEN INDCF_POS

            IF(ICF_OLD/=0) THEN
               CFA_OLD => CFACE(ICF_OLD);  CFA_OLD_BC => BOUNDARY_COORD(CFA_OLD%BC_INDEX)
               IF (DOT_PRODUCT(CFA_OLD_BC%NVEC,GVEC/(NORM2(GVEC)+TWENTY_EPSILON_EB))>0.99_EB) THEN
                  ! Leaving an under side CFACE, set particle to move freely and invert X-Y velocities:
                  LP%U = -2._EB*LP%U
                  LP%V = -2._EB*LP%V
               ENDIF
            ENDIF
            BC%IOR = 0
            LP%CFACE_INDEX = 0

         ENDIF INDCF_POS

      ENDIF CFACE_SEARCH

      ! If the particle crosses a cell boundary, determine its new status and check if it has hit a solid.

      WALL_SEARCH: IF (.NOT.HIT_SOLID .AND. LP%CFACE_INDEX==0 .AND. &
                       (IIG_OLD/=BC%IIG .OR. JJG_OLD/=BC%JJG .OR. KKG_OLD/=BC%KKG)) THEN

         ! Calculate the STEP_FRACTION, which indicates the relative distance between the particles's old and new
         ! position where the particle hits a cell boundary.

         STEP_FRACTION = 1.1_EB

         IF (BC%IIG>IIG_OLD) STEP_FRACTION(-1) = (X(IIG_OLD)  -X_OLD)/(BC%X-X_OLD)
         IF (BC%IIG<IIG_OLD) STEP_FRACTION( 1) = (X(IIG_OLD-1)-X_OLD)/(BC%X-X_OLD)
         IF (BC%JJG>JJG_OLD) STEP_FRACTION(-2) = (Y(JJG_OLD)  -Y_OLD)/(BC%Y-Y_OLD)
         IF (BC%JJG<JJG_OLD) STEP_FRACTION( 2) = (Y(JJG_OLD-1)-Y_OLD)/(BC%Y-Y_OLD)
         IF (BC%KKG>KKG_OLD) STEP_FRACTION(-3) = (Z(KKG_OLD)  -Z_OLD)/(BC%Z-Z_OLD)
         IF (BC%KKG<KKG_OLD) STEP_FRACTION( 3) = (Z(KKG_OLD-1)-Z_OLD)/(BC%Z-Z_OLD)

         ! The minimum value of STEP_FRACTION indicates the relative location along the particle path where it first crosses
         ! a cell boundary. Test this location to see if the cell the particle crosses into is solid. If it is, indicate that
         ! that the particle has HIT_SOLID and EXIT. If not, cycle through the other cell boundary crossings. The particle can
         ! cross at most three cell boundaries in one sub-timestep.

         STEP_FRACTION_PREVIOUS = -1000000._EB
         IIG_TRY = IIG_OLD
         JJG_TRY = JJG_OLD
         KKG_TRY = KKG_OLD
         IW = 0

         TRIAL_LOOP: DO I_COORD=1,3
            IOR_HIT = MINLOC(STEP_FRACTION,DIM=1,MASK=STEP_FRACTION>STEP_FRACTION_PREVIOUS) - 4
            IF (STEP_FRACTION(IOR_HIT)>1._EB) EXIT TRIAL_LOOP
            X_TRY = X_OLD + STEP_FRACTION(IOR_HIT)*(BC%X-X_OLD)
            Y_TRY = Y_OLD + STEP_FRACTION(IOR_HIT)*(BC%Y-Y_OLD)
            Z_TRY = Z_OLD + STEP_FRACTION(IOR_HIT)*(BC%Z-Z_OLD)
            IC_TRY = CELL_INDEX(IIG_TRY,JJG_TRY,KKG_TRY)
            IW = CELL(IC_TRY)%WALL_INDEX(-IOR_HIT)
            IF (WALL(IW)%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
               LP%WALL_INDEX = IW
               HIT_SOLID = .TRUE.
               CALL VENT_PARTICLE_EXTRACTION(LP,LPC,BC,R_D,HIT_SOLID,EXTRACT_PARTICLE,WALL_INDEX=IW)
               IF (.NOT. HIT_SOLID) EXIT TRIAL_LOOP
               IF (EXTRACT_PARTICLE) EXIT TIME_STEP_LOOP
               BC%IOR  = IOR_HIT
               BC%X = X_TRY
               BC%Y = Y_TRY
               BC%Z = Z_TRY
               SELECT CASE(IOR_HIT)
                  CASE(-3) ; BC%Z = BC%Z - 0.01*DZ(KKG_TRY)
                  CASE(-2) ; BC%Y = BC%Y - 0.01*DY(JJG_TRY)
                  CASE(-1) ; BC%X = BC%X - 0.01*DX(IIG_TRY)
                  CASE( 1) ; BC%X = BC%X + 0.01*DX(IIG_TRY)
                  CASE( 2) ; BC%Y = BC%Y + 0.01*DY(JJG_TRY)
                  CASE( 3) ; BC%Z = BC%Z + 0.01*DZ(KKG_TRY)
               END SELECT
               BC%IIG = IIG_TRY
               BC%JJG = JJG_TRY
               BC%KKG = KKG_TRY
               IC_NEW = IC_TRY
               EXIT TRIAL_LOOP
            ELSEIF (WATER_SUPPRESSION .AND. LPC%LIQUID_DROPLET .AND. WALL(IW)%BOUNDARY_TYPE==MIRROR_BOUNDARY) THEN
               SELECT CASE(IOR_HIT)
                  CASE(-3)
                     BC%Z = MAX(Z(KKG_TRY-1)+TWO_EPSILON_EB, MIN(Z(KKG_TRY)-TWO_EPSILON_EB, 2._EB*Z_TRY - BC%Z))
                     LP%W = -ABS(LP%W)
                  CASE( 3)
                     BC%Z = MAX(Z(KKG_TRY-1)+TWO_EPSILON_EB, MIN(Z(KKG_TRY)-TWO_EPSILON_EB, 2._EB*Z_TRY - BC%Z))
                     LP%W =  ABS(LP%W)
                  CASE(-2)
                     BC%Y = MAX(Y(JJG_TRY-1)+TWO_EPSILON_EB, MIN(Y(JJG_TRY)-TWO_EPSILON_EB, 2._EB*Y_TRY - BC%Y))
                     LP%V = -ABS(LP%V)
                  CASE( 2)
                     BC%Y = MAX(Y(JJG_TRY-1)+TWO_EPSILON_EB, MIN(Y(JJG_TRY)-TWO_EPSILON_EB, 2._EB*Y_TRY - BC%Y))
                     LP%V =  ABS(LP%V)
                  CASE(-1)
                     BC%X = MAX(X(IIG_TRY-1)+TWO_EPSILON_EB, MIN(X(IIG_TRY)-TWO_EPSILON_EB, 2._EB*X_TRY - BC%X))
                     LP%U = -ABS(LP%U)
                  CASE( 1)
                     BC%X = MAX(X(IIG_TRY-1)+TWO_EPSILON_EB, MIN(X(IIG_TRY)-TWO_EPSILON_EB, 2._EB*X_TRY - BC%X))
                     LP%U =  ABS(LP%U)
               END SELECT
               BC%IIG = IIG_TRY ; BC%JJG = JJG_TRY ; BC%KKG = KKG_TRY
               IC_NEW = IC_TRY
               EXIT TRIAL_LOOP
            ENDIF
            STEP_FRACTION_PREVIOUS = STEP_FRACTION(IOR_HIT)
            SELECT CASE(IOR_HIT)
               CASE(-3) ; KKG_TRY = KKG_TRY+1
               CASE(-2) ; JJG_TRY = JJG_TRY+1
               CASE(-1) ; IIG_TRY = IIG_TRY+1
               CASE( 1) ; IIG_TRY = IIG_TRY-1
               CASE( 2) ; JJG_TRY = JJG_TRY-1
               CASE( 3) ; KKG_TRY = KKG_TRY-1
            END SELECT
         ENDDO TRIAL_LOOP

         ! If the particle has hit a Cartesian solid, choose a new direction

         HANDLED_WATER_HIT  = .FALSE.
         ABSORBED_EULER_HIT = .FALSE.
         IF (HIT_SOLID .AND. IW>0 .AND. I_WATER>0 .AND. LPC%LIQUID_DROPLET .AND. LPC%Z_INDEX==I_WATER) THEN
            IF (SURFACE(WALL(IW)%SURF_INDEX)%WATER_SUPPRESSION_ACTIVE .AND. &
                SURFACE(WALL(IW)%SURF_INDEX)%WALL_WATER_MODEL /= WALL_WATER_LEGACY) THEN
               CALL APPLY_WATER_WALL_IMPACT(NM,IW,LP,LPC,BC,DT_P,PART_OMP_ACTIVE,HANDLED_WATER_HIT,ABSORBED_EULER_HIT, &
                                            IOR_ORIGINAL,IIG_ORIG,JJG_ORIG,KKG_ORIG)
            ENDIF
         ENDIF
         IF (ABSORBED_EULER_HIT) EXIT TIME_STEP_LOOP

         IF_HIT_SOLID: IF (HIT_SOLID .AND. IW>0 .AND. .NOT.HANDLED_WATER_HIT) THEN

            DIRECTION: SELECT CASE(BC%IOR)
               CASE (-2:-1,1:2) DIRECTION
                  LP%U = 0._EB
                  LP%V = 0._EB
                  IF (LPC%ADHERE_TO_SOLID) LP%W = -LPC%VERTICAL_VELOCITY
               CASE (-3) DIRECTION
                  IF (LPC%SOLID_PARTICLE) THEN
                     BC%IOR = 0
                  ELSEIF (.NOT.SURFACE(WALL(IW)%SURF_INDEX)%ALLOW_UNDERSIDE_PARTICLES) THEN
                     LP%U = 0._EB
                     LP%V = 0._EB
                     LP%W = -LPC%VERTICAL_VELOCITY
                     BC%IOR = 0
                  ELSE
                     IF (PART_OMP_ACTIVE) THEN
                        !$OMP CRITICAL(PART_RNG_CRIT)
                        CALL RANDOM_NUMBER(RN)
                        !$OMP END CRITICAL(PART_RNG_CRIT)
                     ELSE
                        CALL RANDOM_NUMBER(RN)
                     ENDIF
                     THETA_RN = TWOPI*REAL(RN,EB)
                     LP%U = LPC%HORIZONTAL_VELOCITY*COS(THETA_RN)
                     LP%V = LPC%HORIZONTAL_VELOCITY*SIN(THETA_RN)
                     LP%W = 0._EB
                  ENDIF
               CASE (3) DIRECTION
                  IF (LPC%ADHERE_TO_SOLID) THEN
                     IF (PART_OMP_ACTIVE) THEN
                        !$OMP CRITICAL(PART_RNG_CRIT)
                        CALL RANDOM_NUMBER(RN)
                        !$OMP END CRITICAL(PART_RNG_CRIT)
                     ELSE
                        CALL RANDOM_NUMBER(RN)
                     ENDIF
                     THETA_RN = TWOPI*REAL(RN,EB)
                     LP%U = LPC%HORIZONTAL_VELOCITY*COS(THETA_RN)
                     LP%V = LPC%HORIZONTAL_VELOCITY*SIN(THETA_RN)
                  ELSE
                     LP%U = 0._EB
                     LP%V = 0._EB
                     IF (LEVEL_SET_MODE>0 .AND. LP%EMBER) THEN
                        IF (PART_OMP_ACTIVE) THEN
                           !$OMP CRITICAL(EMBER_IGN_CRIT)
                           CALL EMBER_IGNITION_MODEL(NM,IP)
                           !$OMP END CRITICAL(EMBER_IGN_CRIT)
                        ELSE
                           CALL EMBER_IGNITION_MODEL(NM,IP)
                        ENDIF
                     ENDIF
                  ENDIF
                  LP%W = 0._EB
            END SELECT DIRECTION

         ELSEIF (HIT_SOLID .AND. ICF_NEW>0) THEN

            IF (LEVEL_SET_MODE>0 .AND. LP%EMBER) THEN
               IF (PART_OMP_ACTIVE) THEN
                  !$OMP CRITICAL(EMBER_IGN_CRIT)
                  CALL EMBER_IGNITION_MODEL(NM,IP)
                  !$OMP END CRITICAL(EMBER_IGN_CRIT)
               ELSE
                  CALL EMBER_IGNITION_MODEL(NM,IP)
               ENDIF
            ENDIF

         ENDIF IF_HIT_SOLID

      ENDIF WALL_SEARCH

      ! If the particle has passed outside of its current mesh and it has not
      ! hit anything, schedule it for removal or adoption by another mesh.

      IF (CELL(IC_NEW)%EXTERIOR .AND. .NOT.HIT_SOLID) THEN
         SKIP_SPLAT = .TRUE.
         EXIT TIME_STEP_LOOP
      ENDIF

      ! Process the particle if it has hit either a WALL or CFACE

      IF (HIT_SOLID) THEN

         ! Remove the particle if it is not allowed on a surface

         IF (IW>0 .AND. .NOT.SURFACE(WALL(IW)%SURF_INDEX)%ALLOW_SURFACE_PARTICLES) THEN
            LP%RADIUS = 0.9_EB*LPC%KILL_RADIUS
            EXIT TIME_STEP_LOOP
         ENDIF

         ! Adjust the size of the PARTICLE and weighting factor

         IF (BC%IOR/=0 .AND. LPC%LIQUID_DROPLET .AND. LPC%SURFACE_DIAMETER>0._EB) THEN
            R_D = MIN(0.5_EB*LPC%SURFACE_DIAMETER,LP%PWT**ONTH*R_D)
            LP%PWT = LP%PWT*(R_D_0/R_D)**3
            LP%RADIUS = R_D
            LP%MASS = FOTHPI*LPC%DENSITY*R_D**3
            IF (LP%B1_INDEX>0) BOUNDARY_PROP1(LP%B1_INDEX)%AREA = 4._EB*PI*R_D**2
         ENDIF

      ENDIF

      ! If the droplet was attached to a solid WALL (BC%IOR/=0), but now it is not, change its course.
      ! If the droplet was
      ! dripping down a vertical surface (IOR=+-1,2), make it go under the solid and then move upward to (possibly) stick
      ! to the underside or drip off. If the droplet moves off an upward or downward facing horizontal surface (IOR=+-3), reverse
      ! its course and drop it down the side of the solid obstruction.

      IF (LP%CFACE_INDEX==0 .AND. BC%IOR/=0) THEN

         LP%WALL_INDEX = CELL(IC_NEW)%WALL_INDEX(-BC%IOR)

         WRAPPED_CORNER = .FALSE.
         IF ((WATER_SUPPRESSION .OR. ANY_WATER_SUPPRESSION_SURF) .AND. &
             I_WATER>0 .AND. LPC%LIQUID_DROPLET .AND. LPC%Z_INDEX==I_WATER) THEN
            CALL APPLY_LAGRANGIAN_EDGE_AND_TRICKLE(NM,IIG_OLD,JJG_OLD,KKG_OLD,DT_P,PART_OMP_ACTIVE, &
                                                   LP,LPC,BC,WRAPPED_CORNER)
         ENDIF

         IF (.NOT.WRAPPED_CORNER) THEN
            IF (WALL(LP%WALL_INDEX)%BOUNDARY_TYPE/=SOLID_BOUNDARY) THEN
               IF (LPC%ADHERE_TO_SOLID) THEN
                  SELECT CASE(BC%IOR)
                     CASE( 1)
                        BC%X = BC%X - 0.2_EB*DX(BC%IIG)
                        LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                     CASE(-1)
                        BC%X = BC%X + 0.2_EB*DX(BC%IIG)
                        LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                     CASE( 2)
                        BC%Y = BC%Y - 0.2_EB*DY(BC%JJG)
                        LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                     CASE(-2)
                        BC%Y = BC%Y + 0.2_EB*DY(BC%JJG)
                        LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                     CASE(-3,3)
                        LP%U = -2._EB*LP%U
                        LP%V = -2._EB*LP%V
                        BC%Z =  BC%Z - 0.2_EB*DZ(BC%KKG)
                  END SELECT
               ENDIF
               IF (LPC%LIQUID_DROPLET .AND. LPC%DRIP_DIAMETER>0._EB) THEN  ! change the droplet radius
                  LP%PWT    = LP%PWT*(LP%RADIUS/(0.5_EB*LPC%DRIP_DIAMETER))**3
                  LP%RADIUS = 0.5_EB*LPC%DRIP_DIAMETER
                  LP%MASS   = FOTHPI*LPC%DENSITY*LP%RADIUS**3
                  IF (LP%B1_INDEX>0) BOUNDARY_PROP1(LP%B1_INDEX)%AREA = 4._EB*PI*LP%RADIUS**2
               ENDIF
               BC%IOR = 0
               LP%WALL_INDEX = 0
            ENDIF
         ENDIF

      ELSEIF (LP%CFACE_INDEX==0) THEN

         LP%WALL_INDEX = 0  ! The droplet is not stuck to a WALL cell

      ENDIF

      ! Store containing volume at new location (only re-run GET_IJK if position was adjusted after move)
      IF (BC%X/=X_CHK .OR. BC%Y/=Y_CHK .OR. BC%Z/=Z_CHK) THEN
         CALL GET_IJK(BC%X,BC%Y,BC%Z,NM,XI,YJ,ZK,BC%IIG,BC%JJG,BC%KKG)
         BC%II = BC%IIG; BC%JJ = BC%JJG; BC%KK = BC%KKG
      ENDIF
      CALL GET_RVC(NM,BC%IIG,BC%JJG,BC%KKG,LP%RVC)

   ENDDO TIME_STEP_LOOP

   ! If the particle is not stuck to a wall, allow it to be counted again.

   IF (.NOT. SKIP_SPLAT .AND. BC%IOR==0 .AND. IOR_ORIGINAL==0) LP%SPLAT = .FALSE.

ENDDO PARTICLE_LOOP
!$OMP END PARALLEL DO
PART_OMP_ACTIVE = .FALSE.

IF (ALLOCATED(GPU_MOVED)) DEALLOCATE(GPU_MOVED)

PART_UVWMAX = MAX(PART_UVWMAX, PART_UVWMAX_LOC)

IF (CC_IBM) CALL CUTFACE_VELOCITIES(NM,U,V,W,CUTFACES=.FALSE.)

IF (PARTICLE_DRAG) CALL CLIP_PARTICLE_DRAG(DT,NM)

! Aerodynamic secondary breakup, collision coalescence, and wet-flue exfoliation spray pinch
IF ((WATER_SUPPRESSION .OR. ANY_WATER_SUPPRESSION_SURF) .AND. I_WATER>0) THEN
   CALL APPLY_SPRAY_AERODYNAMICS(T,DT,NM)
ENDIF

! Remove out-of-bounds particles

CALL REMOVE_PARTICLES(T,NM)
IF ((WATER_SUPPRESSION .OR. ANY_WATER_SUPPRESSION_SURF) .AND. ASSOCIATED(AVG_DROP_DEN)) AVG_DROP_DEN = MAX(0._EB, AVG_DROP_DEN)

T_USED(8)=T_USED(8)+CURRENT_TIME()-TNOW

END SUBROUTINE MOVE_PARTICLES


!> \brief Move particles in the gas phase (module-level for OpenMP thread safety)

SUBROUTINE MOVE_IN_GAS(T,DT,DT_P,NM,IP,LP,LPC,SF,BC,XI,YJ,ZK,X_OLD,Y_OLD,Z_OLD, &
                       IIG_OLD,JJG_OLD,KKG_OLD,IC_OLD,R_D,R_D_0,IIG_MU,JJG_MU,KKG_MU,MU_CACHE,PART_UVWMAX_LOC, &
                       OPT_IR,OPT_JR,OPT_KR,OPT_LOC_FVX,OPT_LOC_FVY,OPT_LOC_FVZ,OPT_HAS_DRAG,OPT_TID)

USE PHYSICAL_FUNCTIONS, ONLY : DRAG, MU_RSQMW_Z_T
USE MATH_FUNCTIONS, ONLY : EVALUATE_RAMP, RANDOM_CHOICE, BOX_MULLER, GRAVITY_VECTOR
USE SOOT_ROUTINES, ONLY: DROPLET_SCRUBBING
REAL(EB), INTENT(IN)    :: T,DT,DT_P,XI,YJ,ZK,X_OLD,Y_OLD,Z_OLD,R_D_0
INTEGER,  INTENT(IN)    :: NM,IP,IIG_OLD,JJG_OLD,KKG_OLD,IC_OLD
TYPE(LAGRANGIAN_PARTICLE_TYPE),       POINTER, INTENT(IN) :: LP
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER, INTENT(IN) :: LPC
TYPE(SURFACE_TYPE),                   POINTER, INTENT(IN) :: SF
TYPE(BOUNDARY_COORD_TYPE),            POINTER, INTENT(IN) :: BC
REAL(EB), INTENT(INOUT) :: R_D,MU_CACHE,PART_UVWMAX_LOC
INTEGER,  INTENT(INOUT) :: IIG_MU,JJG_MU,KKG_MU
INTEGER,  INTENT(IN),    OPTIONAL :: OPT_IR,OPT_JR,OPT_KR,OPT_TID
REAL(EB), INTENT(INOUT), OPTIONAL :: OPT_LOC_FVX(-1:0,-1:1,-1:1),OPT_LOC_FVY(-1:1,-1:0,-1:1),OPT_LOC_FVZ(-1:1,-1:1,-1:0)
LOGICAL,  INTENT(INOUT), OPTIONAL :: OPT_HAS_DRAG
REAL(EB) :: UBAR,VBAR,WBAR,UREL,VREL,WREL,QREL,RHO_G,TMP_G,MU_FILM,MU_NUM,MU_DEN,Z_VAL, &
            U_OLD,V_OLD,W_OLD,WAKE_VEL,DROP_VOL_FRAC,RE_WAKE,DELTA,&
            WE_G,T_BU_BAG,T_BU_STRIP,MPOM,SFAC,BREAKUP_RADIUS(0:NDC),&
            DD,DD_X,DD_Y,DD_Z,DW_X,DW_Y,DW_Z,K_TERM(3),Y_TERM(3),C_DRAG,A_DRAG,&
            G_LOC(3),DRAG_MAX(3),K_SGS,U_P,KN,M_DOT,&
            EMBER_DENSITY,EMBER_VOLUME,ACCEL_X,ACCEL_Y,ACCEL_Z,&
            LP_FORCE,FACE_VOLS(2,2,2),VEL_G_INT(3),VOL_WGT(2,2,2),&
            EMBER_PACKING_RATIO,LOCAL_PACKING_RATIO,LPC_GEOM_FACTOR,DFV
REAL(EB) :: WGT(2,2,2,3),VEL_G(2,2,2)
REAL(EB) :: BETA,X_DRAG,EXP_DRAG,PHI1_DRAG,PHI2_DRAG
REAL     :: RN
REAL(EB), PARAMETER :: ONTHHALF=0.5_EB**ONTH, B_1=1.7321_EB
INTEGER :: IIX,JJY,KKZ,IL,JL,KL,AXIS,N_LPC2,ICC,ITMP_G,NS,I_F,J_F,K_F,DI0,DJ0,DK0
LOGICAL :: STUCK,USE_LOC_DRAG
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC2
TYPE(BOUNDARY_PROP1_TYPE),            POINTER :: B1

! Save current values of particle velocity components

U_OLD = LP%U
V_OLD = LP%V
W_OLD = LP%W
DRAG_MAX = 0._EB
EMBER_VOLUME = 0._EB
STUCK = .FALSE.

! Interpolate the nearest velocity components of the gas

! Lower cell index for nearest 8 interpolation points
IIX = FLOOR(XI+.5_EB)
JJY = FLOOR(YJ+.5_EB)
KKZ = FLOOR(ZK+.5_EB)
! For cut cells base nearest points on cell centroid
ICC = 0
IF (CC_IBM) THEN
   ICC = CCVAR(IIG_OLD,JJG_OLD,KKG_OLD,CC_IDCC)
   IF (ICC>0) THEN
      IF (BC%X<=CUT_CELL(ICC)%XYZCEN(IAXIS,1) .AND. BC%X>XC(IIG_OLD)) IIX = IIX-1
      IF (BC%X>=CUT_CELL(ICC)%XYZCEN(IAXIS,1) .AND. BC%X<XC(IIG_OLD)) IIX = IIX+1
      IF (BC%Y<=CUT_CELL(ICC)%XYZCEN(JAXIS,1) .AND. BC%Y>YC(JJG_OLD)) JJY = JJY-1
      IF (BC%Y>=CUT_CELL(ICC)%XYZCEN(JAXIS,1) .AND. BC%Y<YC(JJG_OLD)) JJY = JJY+1
      IF (BC%Z<=CUT_CELL(ICC)%XYZCEN(KAXIS,1) .AND. BC%Z>ZC(KKG_OLD)) KKZ = KKZ-1
      IF (BC%Z>=CUT_CELL(ICC)%XYZCEN(KAXIS,1) .AND. BC%Z<ZC(KKG_OLD)) KKZ = KKZ+1
   ENDIF
ENDIF

WGT=0._EB
DO AXIS=IAXIS,KAXIS
   IL = IIX; JL = JJY; KL = KKZ
   IF (AXIS==IAXIS) THEN
      IL = FLOOR(XI)
      VEL_G = U(IL:IL+1,JL:JL+1,KL:KL+1)
   ELSEIF (AXIS==JAXIS) THEN
      JL = FLOOR(YJ)
      VEL_G = V(IL:IL+1,JL:JL+1,KL:KL+1)
   ELSEIF (AXIS==KAXIS) THEN
      KL = FLOOR(ZK)
      VEL_G = W(IL:IL+1,JL:JL+1,KL:KL+1)
   ENDIF
   IF (ICC>0) THEN
      CALL GET_FACE_IDW(AXIS,IL,JL,KL,BC%X,BC%Y,BC%Z,IIG_OLD,JJG_OLD,KKG_OLD,WGT(:,:,:,AXIS))
   ELSE
      CALL GET_FACE_TLW(AXIS,IL,JL,KL,BC%X,BC%Y,BC%Z,IC_OLD,IIG_OLD,JJG_OLD,KKG_OLD,WGT(:,:,:,AXIS),VEL_G)
   ENDIF
   VEL_G_INT(AXIS) = SUM(VEL_G*WGT(:,:,:,AXIS))
ENDDO
UBAR = VEL_G_INT(IAXIS)
VBAR = VEL_G_INT(JAXIS)
WBAR = VEL_G_INT(KAXIS)

! If the particle has a path, just follow the path and return

IF (LP%PATH_PARTICLE) THEN
   IF (INITIALIZATION(LP%INIT_INDEX)%PATH_RAMP_INDEX(1) > 0) &
      BC%X = EVALUATE_RAMP(T,INITIALIZATION(LP%INIT_INDEX)%PATH_RAMP_INDEX(1))
   IF (INITIALIZATION(LP%INIT_INDEX)%PATH_RAMP_INDEX(2) > 0) &
      BC%Y = EVALUATE_RAMP(T,INITIALIZATION(LP%INIT_INDEX)%PATH_RAMP_INDEX(2))
   IF (INITIALIZATION(LP%INIT_INDEX)%PATH_RAMP_INDEX(3) > 0) &
      BC%Z = EVALUATE_RAMP(T,INITIALIZATION(LP%INIT_INDEX)%PATH_RAMP_INDEX(3))
   RETURN
ENDIF

! If the particle is massless, just move it and go on to the next particle

TRACER_IF: IF (LPC%MASSLESS_TRACER .OR. LP%PWT<=TWENTY_EPSILON_EB) THEN
   IF (LPC%TURBULENT_DISPERSION) THEN
      DD_X = RSC_T * (MU(IIG_OLD+1,JJG_OLD,KKG_OLD) - MU(IIG_OLD-1,JJG_OLD,KKG_OLD)) * &
             RDXN(IIG_OLD-1)*RDXN(IIG_OLD)/(RDXN(IIG_OLD-1) + RDXN(IIG_OLD))
      DD_Y = RSC_T * (MU(IIG_OLD,JJG_OLD+1,KKG_OLD) - MU(IIG_OLD,JJG_OLD-1,KKG_OLD)) * &
             RDYN(JJG_OLD-1)*RDYN(JJG_OLD)/(RDYN(JJG_OLD-1) + RDYN(JJG_OLD))
      DD_Z = RSC_T * (MU(IIG_OLD,JJG_OLD,KKG_OLD+1) - MU(IIG_OLD,JJG_OLD,KKG_OLD-1)) * &
             RDZN(KKG_OLD-1)*RDZN(KKG_OLD)/(RDZN(KKG_OLD-1) + RDZN(KKG_OLD))
      LP%U = UBAR + DD_X/RHO(IIG_OLD,JJG_OLD,KKG_OLD)
      LP%V = VBAR + DD_Y/RHO(IIG_OLD,JJG_OLD,KKG_OLD)
      LP%W = WBAR + DD_Z/RHO(IIG_OLD,JJG_OLD,KKG_OLD)
      DD   = SQRT(2._EB*MU(IIG_OLD,JJG_OLD,KKG_OLD)/RHO(IIG_OLD,JJG_OLD,KKG_OLD)*RSC_T*DT_P)
      ! generate pairs of standard Gaussian random variables
      CALL BOX_MULLER(DW_X,DW_Y)
      CALL BOX_MULLER(DW_Z,DW_X)
      BC%X = X_OLD + LP%U*DT_P + DD*DW_X
      BC%Y = Y_OLD + LP%V*DT_P + DD*DW_Y
      BC%Z = Z_OLD + LP%W*DT_P + DD*DW_Z
   ELSE
      LP%U = UBAR
      LP%V = VBAR
      LP%W = WBAR
      BC%X = X_OLD + LP%U*DT_P
      BC%Y = Y_OLD + LP%V*DT_P
      BC%Z = Z_OLD + LP%W*DT_P
   ENDIF
   IF (TWO_D) THEN
      BC%Y=Y_OLD
      LP%V=0._EB
   ENDIF
   RETURN
ENDIF TRACER_IF

! Point to surface properties of the particle

B1  => BOUNDARY_PROP1(LP%B1_INDEX)

! Massive particles undergoing turbulent dispersion (EXPERIMENTAL, under construction)

IF (LPC%TURBULENT_DISPERSION) THEN
   ! Built model from ideas in this ref:
   ! M. Breuer and M. Alletto, Efficient simulation of particle-laden turbulent flows with high mass loadings using LES,
   ! Int. J. Heat and Fluid Flow, 35:2-12, 2012.
   ! The basic idea is to add an isotropic turbulent fluctuation to the cell mean velocity components prior to
   ! computing the drag.
   DELTA = LES_FILTER_WIDTH(IIG_OLD,JJG_OLD,KKG_OLD)
   K_SGS = (MU(IIG_OLD,JJG_OLD,KKG_OLD)/RHO(IIG_OLD,JJG_OLD,KKG_OLD)/C_DEARDORFF/DELTA)**2 ! def of Deardorff eddy viscosity
   U_P = SQRT(TWTH*K_SGS)
   CALL BOX_MULLER(DW_X,DW_Y)
   CALL BOX_MULLER(DW_Z,DW_X)
   UBAR = UBAR + U_P*DW_X
   VBAR = VBAR + U_P*DW_Y
   WBAR = WBAR + U_P*DW_Z
ENDIF

IF (LPC%EMBER_PARTICLE) THEN
   SELECT CASE(SF%GEOMETRY)
      CASE(SURF_CARTESIAN)
         EMBER_VOLUME = SF%LENGTH * SF%WIDTH * 2._EB*R_D
      CASE(SURF_CYLINDRICAL)
         EMBER_VOLUME = SF%LENGTH * PI*R_D**2
      CASE(SURF_SPHERICAL)
         EMBER_VOLUME = FOTHPI * R_D**3
   END SELECT

   ! experimental ember snag model
   IF (LP%EMBER .AND. LPC%EMBER_SNAG_FACTOR>0._EB) THEN
      STUCK=.FALSE.
      ! constrain packing ratio between 0 and 1
      EMBER_PACKING_RATIO = MAX(MIN(1._EB, EMBER_VOLUME * LP%PWT * LP%RVC),0._EB)
      LOCAL_PACKING_RATIO = 0._EB
      LPC2_LOOP: DO N_LPC2=1,N_LAGRANGIAN_CLASSES
         LPC2 => LAGRANGIAN_PARTICLE_CLASS(N_LPC2)
         IF (AVG_DROP_RAD(IIG_OLD,JJG_OLD,KKG_OLD,LPC2%ARRAY_INDEX)<TWENTY_EPSILON_EB) CYCLE LPC2_LOOP
         SELECT CASE(SURFACE(LPC2%SURF_INDEX)%GEOMETRY)
            CASE(SURF_CARTESIAN)
               LPC_GEOM_FACTOR = 1._EB
            CASE(SURF_CYLINDRICAL)
               LPC_GEOM_FACTOR = 0.5_EB*PI
            CASE(SURF_SPHERICAL)
               LPC_GEOM_FACTOR = FOTH
         END SELECT
         LOCAL_PACKING_RATIO = LOCAL_PACKING_RATIO + AVG_DROP_AREA(IIG_OLD,JJG_OLD,KKG_OLD,LPC2%ARRAY_INDEX)*&
                  AVG_DROP_RAD(IIG_OLD,JJG_OLD,KKG_OLD,LPC2%ARRAY_INDEX)*LPC_GEOM_FACTOR
      ENDDO LPC2_LOOP
      LOCAL_PACKING_RATIO = LOCAL_PACKING_RATIO - EMBER_PACKING_RATIO
      LOCAL_PACKING_RATIO = MAX(MIN(1._EB, LOCAL_PACKING_RATIO),0._EB)
      IF (PART_OMP_ACTIVE) THEN
         !$OMP CRITICAL(PART_RNG_CRIT)
         CALL RANDOM_NUMBER(RN)
         !$OMP END CRITICAL(PART_RNG_CRIT)
      ELSE
         CALL RANDOM_NUMBER(RN)
      ENDIF
      IF (LOCAL_PACKING_RATIO>TWENTY_EPSILON_EB .AND. &
         RN<(LOCAL_PACKING_RATIO*EMBER_PACKING_RATIO)**LPC%EMBER_SNAG_FACTOR) THEN
         STUCK=.TRUE.
         LP%U = 0._EB
         LP%V = 0._EB
         LP%W = 0._EB
      ENDIF
   ENDIF
ENDIF

! Calculate the particle drag coefficient

RHO_G = RHO(IIG_OLD,JJG_OLD,KKG_OLD)
UREL  = LP%U - UBAR
VREL  = LP%V - VBAR
WREL  = LP%W - WBAR
IF (TWO_D) VREL=0._EB
QREL  = SQRT(UREL*UREL + VREL*VREL + WREL*WREL)
B1%U_TANG = QREL

DRAG_LAW_SELECT: SELECT CASE (LPC%DRAG_LAW)

   CASE (USER_DRAG)

      C_DRAG = LPC%DRAG_COEFFICIENT(1)

   CASE (SCREEN_DRAG, POROUS_DRAG)  ! Calculate this elsewhere

   CASE DEFAULT

      IF (IIG_OLD==IIG_MU .AND. JJG_OLD==JJG_MU .AND. KKG_OLD==KKG_MU) THEN
         MU_FILM = MU_CACHE
      ELSE
         TMP_G  = MAX(TMPMIN,TMP(IIG_OLD,JJG_OLD,KKG_OLD))
         ITMP_G = MIN(I_MAX_TEMP,MAX(0,NINT(TMP_G)))
         MU_NUM = 0._EB
         MU_DEN = 0._EB
         DO NS=1,N_TRACKED_SPECIES
            Z_VAL  = ZZ(IIG_OLD,JJG_OLD,KKG_OLD,NS)
            MU_NUM = MU_NUM + MU_RSQMW_Z_T(NS,ITMP_G)*Z_VAL
            MU_DEN = MU_DEN + RSQ_MW_Z(NS)*Z_VAL
         ENDDO
         MU_FILM  = MU_NUM / MU_DEN
         IIG_MU   = IIG_OLD
         JJG_MU   = JJG_OLD
         KKG_MU   = KKG_OLD
         MU_CACHE = MU_FILM
      ENDIF
      LP%RE  = RHO_G*QREL*2._EB*R_D/MU_FILM
      KN = 0._EB
      IF (LP%RE<1._EB) KN = MU_FILM*SQRT(0.5_EB*PI/(PBAR(KKG_OLD,PRESSURE_ZONE(IIG_OLD,JJG_OLD,KKG_OLD))*RHO_G))/(2._EB*R_D)
      ! Reynolds number based on hydraulic diameter for circular or square disk / tumbling firebrand
      IF (LPC%DRAG_LAW==DISK_DRAG .OR. LPC%DRAG_LAW==FIREBRAND_DRAG) LP%RE = RHO_G*QREL*SQRT(B1%AREA/2._EB)/MU_FILM
      C_DRAG = DRAG(LP%RE,LPC%DRAG_LAW,KN)

      ! Primary break-up model

      PRIMARY_BREAKUP_IF: IF ((T-LP%T_INSERT)<LPC%PRIMARY_BREAKUP_TIME) THEN

         C_DRAG = C_DRAG * LPC%PRIMARY_BREAKUP_DRAG_REDUCTION_FACTOR

      ELSE PRIMARY_BREAKUP_IF

         ! Drag reduction model for liquid droplets

         WAKE_VEL=1.0_EB
         IF (LPC%LIQUID_DROPLET) THEN
            DROP_VOL_FRAC = MIN(1._EB,AVG_DROP_DEN(IIG_OLD,JJG_OLD,KKG_OLD,LPC%ARRAY_INDEX)/LPC%DENSITY)
            IF (DROP_VOL_FRAC > LPC%DENSE_VOLUME_FRACTION) CALL WAKE_REDUCTION(DROP_VOL_FRAC,LP%RE,C_DRAG,WAKE_VEL)
         ENDIF

         ! Secondary break-up model

         SECONDARY_BREAKUP_IF: IF (LPC%BREAKUP) THEN
            ! Use undisturbed wake velocity for breakup calculations
            WAKE_VEL    = WAKE_VEL*QREL
            RE_WAKE     = RHO_G*WAKE_VEL   *2._EB*R_D/MU_FILM
            WE_G        = RHO_G*WAKE_VEL**2*2._EB*R_D/LPC%SURFACE_TENSION
            ! Shape Deformation
            C_DRAG = SHAPE_DEFORMATION(RE_WAKE,WE_G,C_DRAG)
            ! Breakup conditions according to WAVE model by Reitz (1987)
            T_BU_BAG    = T_END-T_BEGIN
            T_BU_STRIP  = T_END-T_BEGIN
            IF (WE_G >= 12.0_EB)               T_BU_BAG   = 1.72_EB*B_1*SQRT(LPC%DENSITY*R_D**3/(2._EB*LPC%SURFACE_TENSION))
            IF (WE_G/SQRT(RE_WAKE) >= 1.0_EB)  T_BU_STRIP = B_1*(R_D/WAKE_VEL)*SQRT(LPC%DENSITY/RHO_G)
            ! PARTICLE age is larger than smallest characteristic breakup time
            AGE_IF: IF ((T-LP%T_INSERT) > MIN(T_BU_BAG,T_BU_STRIP)) THEN
               IF (LPC%MONODISPERSE) THEN
                  R_D = ONTHHALF*R_D
               ELSE
                  BREAKUP_RADIUS = LPC%BREAKUP_RATIO*R_D_0*LPC%BREAKUP_R_CNF(:)
                  IF (PART_OMP_ACTIVE) THEN
                     !$OMP CRITICAL(PART_RNG_CRIT)
                     DO WHILE (R_D >= R_D_0)
                        CALL RANDOM_CHOICE(LPC%BREAKUP_CNF(:),BREAKUP_RADIUS,NDC,R_D)
                     ENDDO
                     !$OMP END CRITICAL(PART_RNG_CRIT)
                  ELSE
                     DO WHILE (R_D >= R_D_0)
                        CALL RANDOM_CHOICE(LPC%BREAKUP_CNF(:),BREAKUP_RADIUS,NDC,R_D)
                     ENDDO
                  ENDIF
                  R_D = MAX(R_D,1.1_EB*LPC%MINIMUM_DIAMETER/2._EB)
               ENDIF
               LP%RE    = RHO_G*QREL*2._EB*R_D/MU_FILM
               C_DRAG   = DRAG(LP%RE,LPC%DRAG_LAW)
               LP%PWT   = LP%PWT*(R_D_0/R_D)**3
               LP%T_INSERT = T
               LP%RADIUS = R_D
               LP%MASS = FOTHPI*LPC%DENSITY*R_D**3
               IF (LPC%LIQUID_DROPLET .AND. LP%B1_INDEX>0) BOUNDARY_PROP1(LP%B1_INDEX)%AREA = 4._EB*PI*R_D**2
               ! Redo wake reduction and shape deformation for the new drop
               ! Drag reduction, except for particles associated with a SURF line
               WAKE_VEL = 1.0_EB
               IF (LPC%LIQUID_DROPLET) THEN
                  DROP_VOL_FRAC = MIN(1._EB,AVG_DROP_DEN(IIG_OLD,JJG_OLD,KKG_OLD,LPC%ARRAY_INDEX)/LPC%DENSITY)
                  IF (DROP_VOL_FRAC > LPC%DENSE_VOLUME_FRACTION) CALL WAKE_REDUCTION(DROP_VOL_FRAC,LP%RE,C_DRAG,WAKE_VEL)
               ENDIF
               ! Change in drag coefficient due to deformation of PARTICLE shape (WE_G > 2)
               WAKE_VEL = WAKE_VEL*QREL
               RE_WAKE  = RHO_G*WAKE_VEL   *2._EB*R_D/MU_FILM
               WE_G     = RHO_G*WAKE_VEL**2*2._EB*R_D/LPC%SURFACE_TENSION
               ! Shape Deformation
               C_DRAG   = SHAPE_DEFORMATION(RE_WAKE,WE_G,C_DRAG)
            ENDIF AGE_IF
         ENDIF SECONDARY_BREAKUP_IF

      ENDIF PRIMARY_BREAKUP_IF

END SELECT DRAG_LAW_SELECT

! Calculate the cross-sectional area of the droplet or particle

IF (LPC%DRAG_LAW/=SCREEN_DRAG .AND. LPC%DRAG_LAW/=POROUS_DRAG) THEN
   IF (LPC%LIQUID_DROPLET) THEN
      A_DRAG = PI*R_D**2
   ELSE
      SELECT CASE(SF%GEOMETRY)
         ! Note: LPC%SHAPE_FACTOR=0.25 by default, which is analytically correct for SURF_SPHERICAL,
         !       and accounts for random orientations of other geometries
         CASE(SURF_CARTESIAN)
            A_DRAG = 2._EB*SF%LENGTH*SF%WIDTH*LPC%SHAPE_FACTOR
            ! For disk drag, use full broadside area; for tumbling firebrand drag, use Cauchy mean projected area
            IF (LPC%DRAG_LAW==DISK_DRAG) THEN
               A_DRAG = B1%AREA/2._EB
            ELSEIF (LPC%DRAG_LAW==FIREBRAND_DRAG) THEN
               A_DRAG = B1%AREA*LPC%SHAPE_FACTOR
            ENDIF
         CASE(SURF_CYLINDRICAL)
            A_DRAG = 2._EB*PI*R_D*SF%LENGTH*LPC%SHAPE_FACTOR
         CASE(SURF_SPHERICAL)
            A_DRAG = 4._EB*PI*R_D**2*LPC%SHAPE_FACTOR
      END SELECT
   ENDIF
ENDIF

! Experimental ember generation model

IF (LPC%EMBER_PARTICLE .AND. .NOT.LP%EMBER) THEN
   EMBER_DENSITY = 0._EB
   IF (EMBER_VOLUME>TWENTY_EPSILON_EB) EMBER_DENSITY = LP%MASS/EMBER_VOLUME
   IF ( EMBER_DENSITY < LPC%EMBER_DENSITY_THRESHOLD .AND. &
        QREL > LPC%EMBER_VELOCITY_THRESHOLD ) THEN
      IF (LPC%TRACK_EMBERS) THEN
         LP%EMBER = .TRUE.
      ELSE
         B1%BURNAWAY = .TRUE.
      ENDIF
   ENDIF
ENDIF

! Move the particles unless they are STATIC

PARTICLE_NON_STATIC_IF: IF (.NOT.LPC%STATIC .OR. (LP%EMBER .AND. .NOT.STUCK)) THEN ! Move airborne, non-stationary particles

   ! Compute gravity components

   G_LOC = GRAVITY_VECTOR(T,X_OLD)

   ! Update particle velocity and position via exact exponential integrator (phi1/phi2)

   BETA = 0.5_EB*RHO_G*C_DRAG*A_DRAG*QREL/LP%MASS
   X_DRAG = BETA*DT_P

   IF (X_DRAG < 1.E-4_EB) THEN
      EXP_DRAG = 1._EB - X_DRAG*(1._EB - X_DRAG*(0.5_EB - X_DRAG*(ONSI - X_DRAG/24._EB)))
      PHI1_DRAG = 1._EB - 0.5_EB*X_DRAG*(1._EB - ONTH*X_DRAG*(1._EB - 0.25_EB*X_DRAG))
      PHI2_DRAG = 0.5_EB - ONSI*X_DRAG*(1._EB - 0.25_EB*X_DRAG*(1._EB - 0.2_EB*X_DRAG))
   ELSE
      EXP_DRAG = EXP(-X_DRAG)
      PHI1_DRAG = (1._EB - EXP_DRAG)/X_DRAG
      PHI2_DRAG = (1._EB - PHI1_DRAG)/X_DRAG
   ENDIF

   LP%U = UBAR + UREL*EXP_DRAG + G_LOC(IAXIS)*DT_P*PHI1_DRAG
   LP%V = VBAR + VREL*EXP_DRAG + G_LOC(JAXIS)*DT_P*PHI1_DRAG
   LP%W = WBAR + WREL*EXP_DRAG + G_LOC(KAXIS)*DT_P*PHI1_DRAG

   ! Fluid momentum source term

   IF (BETA>TWENTY_EPSILON_EB) THEN
      MPOM = LP%PWT*LP%RVC/RHO_G
      M_DOT = SUM(B1%M_DOT_G_PP_ACTUAL(1:N_TRACKED_SPECIES))*B1%AREA
      ACCEL_X = MPOM*(LP%MASS*((U_OLD-LP%U)/DT_P+G_LOC(IAXIS)) + M_DOT*UREL)
      ACCEL_Y = MPOM*(LP%MASS*((V_OLD-LP%V)/DT_P+G_LOC(JAXIS)) + M_DOT*VREL)
      ACCEL_Z = MPOM*(LP%MASS*((W_OLD-LP%W)/DT_P+G_LOC(KAXIS)) + M_DOT*WREL)
   ELSE
      ACCEL_X  = 0._EB
      ACCEL_Y  = 0._EB
      ACCEL_Z  = 0._EB
   ENDIF

   ! Update particle position (exact analytical integral of exponential velocity trajectory)

   BC%X = X_OLD + DT_P*(UBAR + UREL*PHI1_DRAG + G_LOC(IAXIS)*DT_P*PHI2_DRAG)
   BC%Y = Y_OLD + DT_P*(VBAR + VREL*PHI1_DRAG + G_LOC(JAXIS)*DT_P*PHI2_DRAG)
   BC%Z = Z_OLD + DT_P*(WBAR + WREL*PHI1_DRAG + G_LOC(KAXIS)*DT_P*PHI2_DRAG)

   IF (AEROSOL_SCRUBBING) THEN
      IF (PART_OMP_ACTIVE) THEN
         !$OMP CRITICAL(PART_SCRUB_CRIT)
         CALL DROPLET_SCRUBBING(IP,NM,DT,DT_P)
         !$OMP END CRITICAL(PART_SCRUB_CRIT)
      ELSE
         CALL DROPLET_SCRUBBING(IP,NM,DT,DT_P)
      ENDIF
   ENDIF

   IF (TWO_D) THEN
      BC%Y = Y_OLD
      LP%V = 0._EB
      ACCEL_Y  = 0._EB
   ENDIF

   IF (PARTICLE_CFL) PART_UVWMAX_LOC = MAX(PART_UVWMAX_LOC, &
      MAX(ABS(LP%U)*RDX(IIG_OLD),ABS(LP%V)*RDY(JJG_OLD),ABS(LP%W)*RDZ(KKG_OLD)))

ELSE PARTICLE_NON_STATIC_IF ! Drag calculation for stationary, airborne particles

   SELECT CASE (LPC%DRAG_LAW)
      CASE DEFAULT
         M_DOT = SUM(B1%M_DOT_G_PP_ACTUAL(1:N_TRACKED_SPECIES))*B1%AREA
         BETA = LP%PWT*LP%RVC*(0.5_EB*C_DRAG*A_DRAG*QREL + M_DOT/RHO_G)
         ACCEL_X = -UBAR*BETA
         ACCEL_Y = -VBAR*BETA
         ACCEL_Z = -WBAR*BETA
      CASE (SCREEN_DRAG)
         IF (QREL > 0.015_EB .AND. LPC%FREE_AREA_FRACTION < 1.0_EB ) THEN ! Testing shows below this can have instability
            IF (IIG_OLD==IIG_MU .AND. JJG_OLD==JJG_MU .AND. KKG_OLD==KKG_MU) THEN
               MU_FILM = MU_CACHE
            ELSE
               TMP_G  = MAX(TMPMIN,TMP(IIG_OLD,JJG_OLD,KKG_OLD))
               ITMP_G = MIN(I_MAX_TEMP,MAX(0,NINT(TMP_G)))
               MU_NUM = 0._EB ; MU_DEN = 0._EB
               DO NS=1,N_TRACKED_SPECIES
                  Z_VAL  = ZZ(IIG_OLD,JJG_OLD,KKG_OLD,NS)
                  MU_NUM = MU_NUM + MU_RSQMW_Z_T(NS,ITMP_G)*Z_VAL
                  MU_DEN = MU_DEN + RSQ_MW_Z(NS)*Z_VAL
               ENDDO
               MU_FILM = MU_NUM / MU_DEN
               IIG_MU = IIG_OLD ; JJG_MU = JJG_OLD ; KKG_MU = KKG_OLD ; MU_CACHE = MU_FILM
            ENDIF
            Y_TERM = LPC%DRAG_COEFFICIENT * RHO_G /SQRT(LPC%PERMEABILITY)*QREL*ABS(ORIENTATION_VECTOR(1:3,LPC%ORIENTATION_INDEX))
            K_TERM = MU_FILM/LPC%PERMEABILITY*ABS(ORIENTATION_VECTOR(1:3,LPC%ORIENTATION_INDEX))
            SFAC = 2._EB*LP%RADIUS*LP%RVC/RHO_G
            ACCEL_X = -(K_TERM(1)+Y_TERM(1))*UBAR*DY(JJG_OLD)*DZ(KKG_OLD)*SFAC
            ACCEL_Y = -(K_TERM(2)+Y_TERM(2))*VBAR*DX(IIG_OLD)*DZ(KKG_OLD)*SFAC
            ACCEL_Z = -(K_TERM(3)+Y_TERM(3))*WBAR*DX(IIG_OLD)*DY(JJG_OLD)*SFAC
         ELSE
            ACCEL_X = 0._EB
            ACCEL_Y = 0._EB
            ACCEL_Z = 0._EB
         ENDIF
      CASE (POROUS_DRAG)
         IF (IIG_OLD==IIG_MU .AND. JJG_OLD==JJG_MU .AND. KKG_OLD==KKG_MU) THEN
            MU_FILM = MU_CACHE
         ELSE
            TMP_G  = MAX(TMPMIN,TMP(IIG_OLD,JJG_OLD,KKG_OLD))
            ITMP_G = MIN(I_MAX_TEMP,MAX(0,NINT(TMP_G)))
            MU_NUM = 0._EB ; MU_DEN = 0._EB
            DO NS=1,N_TRACKED_SPECIES
               Z_VAL  = ZZ(IIG_OLD,JJG_OLD,KKG_OLD,NS)
               MU_NUM = MU_NUM + MU_RSQMW_Z_T(NS,ITMP_G)*Z_VAL
               MU_DEN = MU_DEN + RSQ_MW_Z(NS)*Z_VAL
            ENDDO
            MU_FILM = MU_NUM / MU_DEN
            IIG_MU = IIG_OLD ; JJG_MU = JJG_OLD ; KKG_MU = KKG_OLD ; MU_CACHE = MU_FILM
         ENDIF
         Y_TERM = LPC%DRAG_COEFFICIENT * RHO_G /SQRT(LPC%PERMEABILITY)*QREL
         K_TERM = MU_FILM/LPC%PERMEABILITY
         SFAC = 1._EB/RHO_G
         ACCEL_X = -(MIN(DX(IIG_OLD),LP%DX)/DX(IIG_OLD))*(K_TERM(1)+Y_TERM(1))*UBAR*SFAC
         ACCEL_Y = -(MIN(DY(JJG_OLD),LP%DY)/DY(JJG_OLD))*(K_TERM(2)+Y_TERM(2))*VBAR*SFAC
         ACCEL_Z = -(MIN(DZ(KKG_OLD),LP%DZ)/DZ(KKG_OLD))*(K_TERM(3)+Y_TERM(3))*WBAR*SFAC
   END SELECT
   DRAG_MAX(1) = ACCEL_X/(-UBAR-SIGN(1._EB,UBAR)*TWENTY_EPSILON_EB)
   DRAG_MAX(2) = ACCEL_Y/(-VBAR-SIGN(1._EB,VBAR)*TWENTY_EPSILON_EB)
   DRAG_MAX(3) = ACCEL_Z/(-WBAR-SIGN(1._EB,WBAR)*TWENTY_EPSILON_EB)
   IF (TWO_D) THEN
      ACCEL_Y  = 0._EB
      DRAG_MAX(2) = 0._EB
   ENDIF
   IF (ANY(ABS(DRAG_MAX)>PART_UVWMAX_LOC)) PART_UVWMAX_LOC = MAX(PART_UVWMAX_LOC,MAXVAL(DRAG_MAX))

ENDIF PARTICLE_NON_STATIC_IF

! Distribute particle drag onto the mesh (atomic updates for OpenMP safety)

LP%ACCEL_X = LP%ACCEL_X + ACCEL_X
LP%ACCEL_Y = LP%ACCEL_Y + ACCEL_Y
LP%ACCEL_Z = LP%ACCEL_Z + ACCEL_Z

DO AXIS=IAXIS,KAXIS
   IL = IIX; JL = JJY; KL = KKZ
   IF (AXIS == IAXIS) THEN
      LP_FORCE = ACCEL_X/LP%RVC
      IL       = FLOOR(XI)
   ELSEIF (AXIS == JAXIS) THEN
      LP_FORCE = ACCEL_Y/LP%RVC
      JL       = FLOOR(YJ)
   ELSE
      LP_FORCE = ACCEL_Z/LP%RVC
      KL       = FLOOR(ZK)
   ENDIF
   IF (LP_FORCE == 0._EB) CYCLE
   CALL GET_FACE_VOLUMES(AXIS,IL,JL,KL,FACE_VOLS)
   VOL_WGT = FACE_VOLS*WGT(:,:,:,AXIS)
   IF (ANY(VOL_WGT>TWENTY_EPSILON_EB)) VOL_WGT=WGT(:,:,:,AXIS)/SUM(VOL_WGT)
   USE_LOC_DRAG = PRESENT(OPT_IR) .AND. PRESENT(OPT_HAS_DRAG)
   IF (USE_LOC_DRAG) THEN
      DI0 = IL - OPT_IR ; DJ0 = JL - OPT_JR ; DK0 = KL - OPT_KR
      SELECT CASE(AXIS)
         CASE(IAXIS)
            IF (DI0 == -1 .AND. DJ0 >= -1 .AND. DJ0 <= 0 .AND. DK0 >= -1 .AND. DK0 <= 0) THEN
               OPT_LOC_FVX(-1:0,DJ0:DJ0+1,DK0:DK0+1) = OPT_LOC_FVX(-1:0,DJ0:DJ0+1,DK0:DK0+1) - LP_FORCE*VOL_WGT
               OPT_HAS_DRAG = .TRUE.
            ELSEIF (PART_OMP_ACTIVE) THEN
               CALL PART_OVF_PUSH(OPT_TID,IAXIS,IL,JL,KL,-LP_FORCE*VOL_WGT)
            ELSE
               FVX_D(IL:IL+1,JL:JL+1,KL:KL+1) = FVX_D(IL:IL+1,JL:JL+1,KL:KL+1) - LP_FORCE*VOL_WGT
            ENDIF
         CASE(JAXIS)
            IF (DI0 >= -1 .AND. DI0 <= 0 .AND. DJ0 == -1 .AND. DK0 >= -1 .AND. DK0 <= 0) THEN
               OPT_LOC_FVY(DI0:DI0+1,-1:0,DK0:DK0+1) = OPT_LOC_FVY(DI0:DI0+1,-1:0,DK0:DK0+1) - LP_FORCE*VOL_WGT
               OPT_HAS_DRAG = .TRUE.
            ELSEIF (PART_OMP_ACTIVE) THEN
               CALL PART_OVF_PUSH(OPT_TID,JAXIS,IL,JL,KL,-LP_FORCE*VOL_WGT)
            ELSE
               FVY_D(IL:IL+1,JL:JL+1,KL:KL+1) = FVY_D(IL:IL+1,JL:JL+1,KL:KL+1) - LP_FORCE*VOL_WGT
            ENDIF
         CASE(KAXIS)
            IF (DI0 >= -1 .AND. DI0 <= 0 .AND. DJ0 >= -1 .AND. DJ0 <= 0 .AND. DK0 == -1) THEN
               OPT_LOC_FVZ(DI0:DI0+1,DJ0:DJ0+1,-1:0) = OPT_LOC_FVZ(DI0:DI0+1,DJ0:DJ0+1,-1:0) - LP_FORCE*VOL_WGT
               OPT_HAS_DRAG = .TRUE.
            ELSEIF (PART_OMP_ACTIVE) THEN
               CALL PART_OVF_PUSH(OPT_TID,KAXIS,IL,JL,KL,-LP_FORCE*VOL_WGT)
            ELSE
               FVZ_D(IL:IL+1,JL:JL+1,KL:KL+1) = FVZ_D(IL:IL+1,JL:JL+1,KL:KL+1) - LP_FORCE*VOL_WGT
            ENDIF
      END SELECT
   ELSEIF (PART_OMP_ACTIVE) THEN
      SELECT CASE(AXIS)
         CASE(IAXIS)
            DO K_F=1,2
               DO J_F=1,2
                  DO I_F=1,2
                     DFV = LP_FORCE*VOL_WGT(I_F,J_F,K_F)
                     !$OMP ATOMIC UPDATE
                     FVX_D(IL+I_F-1,JL+J_F-1,KL+K_F-1) = FVX_D(IL+I_F-1,JL+J_F-1,KL+K_F-1) - DFV
                  ENDDO
               ENDDO
            ENDDO
         CASE(JAXIS)
            DO K_F=1,2
               DO J_F=1,2
                  DO I_F=1,2
                     DFV = LP_FORCE*VOL_WGT(I_F,J_F,K_F)
                     !$OMP ATOMIC UPDATE
                     FVY_D(IL+I_F-1,JL+J_F-1,KL+K_F-1) = FVY_D(IL+I_F-1,JL+J_F-1,KL+K_F-1) - DFV
                  ENDDO
               ENDDO
            ENDDO
         CASE(KAXIS)
            DO K_F=1,2
               DO J_F=1,2
                  DO I_F=1,2
                     DFV = LP_FORCE*VOL_WGT(I_F,J_F,K_F)
                     !$OMP ATOMIC UPDATE
                     FVZ_D(IL+I_F-1,JL+J_F-1,KL+K_F-1) = FVZ_D(IL+I_F-1,JL+J_F-1,KL+K_F-1) - DFV
                  ENDDO
               ENDDO
            ENDDO
      END SELECT
   ELSE
      SELECT CASE(AXIS)
         CASE(IAXIS)
            FVX_D(IL:IL+1,JL:JL+1,KL:KL+1) = FVX_D(IL:IL+1,JL:JL+1,KL:KL+1) - LP_FORCE*VOL_WGT
         CASE(JAXIS)
            FVY_D(IL:IL+1,JL:JL+1,KL:KL+1) = FVY_D(IL:IL+1,JL:JL+1,KL:KL+1) - LP_FORCE*VOL_WGT
         CASE(KAXIS)
            FVZ_D(IL:IL+1,JL:JL+1,KL:KL+1) = FVZ_D(IL:IL+1,JL:JL+1,KL:KL+1) - LP_FORCE*VOL_WGT
      END SELECT
   ENDIF
ENDDO

! store C_DRAG for output

SELECT CASE(LPC%DRAG_LAW)
   CASE DEFAULT
      LP%C_DRAG = C_DRAG
   CASE (SCREEN_DRAG, POROUS_DRAG)
      LP%C_DRAG = MAXVAL(LPC%DRAG_COEFFICIENT)
END SELECT

END SUBROUTINE MOVE_IN_GAS


!> \brief Test to see if particles should be removed from solid WALL or CFACE
!> \details If a particle has hit a solid boundary (LP%WALL_INDEX>0 or LP%CFACE_INDEX>0) do the following:
!> If the user has specified AMPUA (Accumulated Mass Per Unit Area) for
!> a particle type, and the particle has not already been counted (LP%SPLAT=F), add its mass to an array.
!> If the solid surface has an inward normal velocity (U_NORMAL>0) and
!> this velocity is greater than a user-specified minimum (PARTICLE_EXTRACTION_VELOCITY) OR if a droplet has
!> hit the floor (BC%Z<ZS) and the floor is POROUS, remove it.

SUBROUTINE VENT_PARTICLE_EXTRACTION(LP,LPC,BC,R_D,HIT_SOLID,EXTRACT,WALL_INDEX,CFACE_INDEX)

USE GEOMETRY_FUNCTIONS, ONLY: SEARCH_OTHER_MESHES
TYPE(LAGRANGIAN_PARTICLE_TYPE),       POINTER, INTENT(IN) :: LP
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER, INTENT(IN) :: LPC
TYPE(BOUNDARY_COORD_TYPE),            POINTER, INTENT(IN) :: BC
REAL(EB), INTENT(IN) :: R_D
LOGICAL, INTENT(OUT) :: EXTRACT
LOGICAL, INTENT(INOUT) :: HIT_SOLID
LOGICAL :: SET_EXTRACT,SKIP_POROUS_FLOOR_EXTRACT
INTEGER, INTENT(IN), OPTIONAL :: WALL_INDEX,CFACE_INDEX
INTEGER :: SURF_INDEX,NOM,IIO,JJO,KKO
REAL(EB) :: DMPUA
TYPE (BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE (BOUNDARY_PROP2_TYPE), POINTER :: B2
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BCX
TYPE (WALL_TYPE), POINTER :: WC
TYPE (CFACE_TYPE), POINTER :: CFA

EXTRACT = .FALSE.
SET_EXTRACT = .FALSE.
SKIP_POROUS_FLOOR_EXTRACT = .FALSE.

IF (PRESENT(WALL_INDEX)) THEN
   WC => WALL(WALL_INDEX)
   B1 => BOUNDARY_PROP1(WC%B1_INDEX)
   B2 => BOUNDARY_PROP2(WC%B2_INDEX)
   BCX => BOUNDARY_COORD(WC%BC_INDEX)
   SURF_INDEX = WC%SURF_INDEX
ELSEIF (PRESENT(CFACE_INDEX)) THEN
   CFA => CFACE(CFACE_INDEX)
   B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
   B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
   BCX => BOUNDARY_COORD(CFA%BC_INDEX)
   SURF_INDEX = CFA%SURF_INDEX
ENDIF

IF (ACCUMULATE_WATER .AND. .NOT.LP%SPLAT .AND. LPC%ADHERE_TO_SOLID) THEN
   DMPUA = LP%PWT*LPC%FTPR*R_D**3/B1%AREA
   IF (PART_OMP_ACTIVE) THEN
      !$OMP ATOMIC UPDATE
      B2%A_LP_MPUA(LPC%ARRAY_INDEX) = B2%A_LP_MPUA(LPC%ARRAY_INDEX) + DMPUA
   ELSE
      B2%A_LP_MPUA(LPC%ARRAY_INDEX) = B2%A_LP_MPUA(LPC%ARRAY_INDEX) + DMPUA
   ENDIF
   LP%SPLAT = .TRUE.
ENDIF

IF (I_WATER > 0 .AND. LPC%Z_INDEX == I_WATER) THEN
   IF (SURFACE(SURF_INDEX)%WATER_SUPPRESSION_ACTIVE .AND. &
       SURFACE(SURF_INDEX)%WALL_WATER_MODEL /= WALL_WATER_LEGACY .AND. &
       (SURFACE(SURF_INDEX)%MATERIAL_CLASS /= MATL_CLASS_INERT_SOLID .OR. &
        SURFACE(SURF_INDEX)%PYROLYSIS_MODEL /= PYROLYSIS_NONE .OR. &
        SURFACE(SURF_INDEX)%HRRPUA > TWENTY_EPSILON_EB .OR. &
        SURFACE(SURF_INDEX)%MLRPUA > TWENTY_EPSILON_EB .OR. &
        SURFACE(SURF_INDEX)%N_QDOTPP_REF > 0)) THEN
      SKIP_POROUS_FLOOR_EXTRACT = .TRUE.
   ENDIF
ENDIF

IF_EXTRACT: IF ( B1%U_NORMAL>SURFACE(SURF_INDEX)%PARTICLE_EXTRACTION_VELOCITY .OR. &
     (POROUS_FLOOR .AND. .NOT.SKIP_POROUS_FLOOR_EXTRACT .AND. BC%Z<ZS .AND. LPC%LIQUID_DROPLET) ) THEN
   CALL SEARCH_OTHER_MESHES(BC%X,BC%Y,BC%Z,NOM,IIO,JJO,KKO)
   IF (POROUS_FLOOR .AND. BC%Z<ZS .AND. LPC%LIQUID_DROPLET .AND. NOM>0) EXIT IF_EXTRACT  ! Do not remove particle still in domain
   IF (B1%NODE_INDEX > 0) THEN
      IF (DUCTNODE(B1%NODE_INDEX)%TRANSPORT_PARTICLES) THEN
         SELECT CASE (BCX%IOR)
            CASE(1)
               IF(BCX%IIG-2 < 1) THEN
                  SET_EXTRACT = .TRUE.
               ELSE
                  IF(CELL(CELL_INDEX(BCX%IIG-2,BCX%JJG,BCX%KKG))%SOLID) THEN
                     SET_EXTRACT = .TRUE.
                  ELSE
                     BC%X = X(BCX%IIG-2)-0.01_EB*DX(BCX%IIG-2)
                     HIT_SOLID = .FALSE.
                  ENDIF
               ENDIF
            CASE(-1)
               IF(BCX%IIG+2 > IBAR) THEN
                  SET_EXTRACT = .TRUE.
               ELSE
                  IF(CELL(CELL_INDEX(BCX%IIG+2,BCX%JJG,BCX%KKG))%SOLID) THEN
                     SET_EXTRACT = .TRUE.
                  ELSE
                     BC%X = X(BCX%IIG+1)+0.01_EB*DX(BCX%IIG+2)
                     HIT_SOLID = .FALSE.
                  ENDIF
               ENDIF
            CASE(2)
               IF(BCX%JJG-2 < 1) THEN
                  SET_EXTRACT = .TRUE.
               ELSE
                  IF(CELL(CELL_INDEX(BCX%IIG,BCX%JJG-2,BCX%KKG))%SOLID) THEN
                     SET_EXTRACT = .TRUE.
                  ELSE
                     BC%Y = Y(BCX%JJG-2)-0.01_EB*DY(BCX%JJG-2)
                     HIT_SOLID = .FALSE.
                  ENDIF
               ENDIF
            CASE(-2)
               IF(BCX%JJG+2 > JBAR) THEN
                  SET_EXTRACT = .TRUE.
               ELSE
                  IF(CELL(CELL_INDEX(BCX%IIG,BCX%JJG+2,BCX%KKG))%SOLID) THEN
                     SET_EXTRACT = .TRUE.
                  ELSE
                     BC%Y = Y(BCX%JJG+1)+0.01_EB*DY(BCX%JJG+2)
                     HIT_SOLID = .FALSE.
                  ENDIF
               ENDIF
            CASE(3)
               IF(BCX%KKG-2 < 1) THEN
                  SET_EXTRACT = .TRUE.
               ELSE
                  IF(CELL(CELL_INDEX(BCX%IIG,BCX%JJG,BCX%KKG-2))%SOLID) THEN
                     SET_EXTRACT = .TRUE.
                  ELSE
                     BC%Z = Z(BCX%KKG-2)-0.01_EB*DZ(BCX%KKG-2)
                     HIT_SOLID = .FALSE.
                  ENDIF
               ENDIF
            CASE(-3)
               IF(BCX%KKG+2 > KBAR) THEN
                  SET_EXTRACT = .TRUE.
               ELSE
                  IF(CELL(CELL_INDEX(BCX%IIG,BCX%JJG,BCX%KKG+2))%SOLID) THEN
                     SET_EXTRACT = .TRUE.
                  ELSE
                     BC%Z = Z(BCX%KKG+1)+0.01_EB*DZ(BCX%KKG+2)
                     HIT_SOLID = .FALSE.
                  ENDIF
               ENDIF
         END SELECT
      ELSE
         SET_EXTRACT = .TRUE.
      ENDIF
   ELSE
      SET_EXTRACT = .TRUE.
   ENDIF
   IF (SET_EXTRACT) THEN
      BC%X=-1.E6_EB
      EXTRACT = .TRUE.
   ENDIF
ENDIF IF_EXTRACT

END SUBROUTINE VENT_PARTICLE_EXTRACTION


!> \brief Compute C_DRAG reduction due to the wake effect (Ramirez, Munoz et al. 2007)

SUBROUTINE WAKE_REDUCTION(DROP_VOL_FRAC,RE,C_DRAG,WAKE_VEL)

REAL(EB), INTENT(INOUT) :: C_DRAG
REAL(EB), INTENT(IN)  :: DROP_VOL_FRAC,RE
REAL(EB), INTENT(OUT) :: WAKE_VEL
REAL(EB) :: LODM,RELOD

LODM     = MAX(TWENTY_EPSILON_EB,(PI/(6._EB*DROP_VOL_FRAC))**ONTH-0.5_EB)
RELOD    = RE/(16._EB * LODM)
WAKE_VEL = 1._EB - 0.5_EB*C_DRAG*(1._EB - EXP(-RELOD))
WAKE_VEL = MAX(WAKE_VEL,0.15_EB)
C_DRAG   = C_DRAG * WAKE_VEL * (1._EB + (RELOD/LODM)*EXP(-RELOD))

END SUBROUTINE WAKE_REDUCTION


!> \brief Compute shape and drag of deformable droplets
!>
!> \detail E.Loth, Quasi-steady shape and drag of deformable bubbles and drops, International Journal of Multiphase Flow 34 (2008)

REAL(EB) FUNCTION SHAPE_DEFORMATION(RE,WE,C_DRAG)

REAL(EB):: RE,WE,C_DRAG,C_DRAGNEW,E
REAL(EB):: DC_DRAGSTAR,fSN,WERE02

IF (WE>2.0_EB) THEN
    WERE02=WE*RE**0.2_EB
    DC_DRAGSTAR=.38E-2_EB*WERE02+3.E-5_EB*WERE02**2+9.E-7_EB*WERE02**3
    fSN=1.0_EB+0.15_EB*RE**0.687_EB
    C_DRAGNEW=1.0_EB/(3.0_EB*RE)*(DC_DRAGSTAR*(8._EB*RE+72._EB-72._EB*fSN)+72._EB*fSN)
    C_DRAGNEW=MIN(8.0_EB/3.0_EB,C_DRAGNEW) ! Bounded from above by drag of a disintegrating drop
    C_DRAGNEW=MAX(C_DRAG,C_DRAGNEW)
    ! Absorb the effect of the larger projected surface area into C_DRAG.
    ! Particle movement routines use projected area of a sphere,
    ! calculate the ratio of projected surface areas of a sphere and an
    ! ellipsoid of the same volume with aspect ratio E.
    E=1._EB-0.75_EB*TANH(0.07_EB*WE)
    SHAPE_DEFORMATION=C_DRAGNEW*E**(-TWTH)
ELSE
    SHAPE_DEFORMATION=C_DRAG
ENDIF

END FUNCTION SHAPE_DEFORMATION

!> \brief Get Inverse-Distance Weight (IDW) values for nearest gas faces
!> \param AXIS The axis of the face quantity
!> \param I The lower x index
!> \param J The lower y index
!> \param K The lower z index
!> \param P_X Sample point location in x
!> \param P_Y Sample point location in y
!> \param P_Z Sample point location in z
!> \param IWD 2x2x2 matrix of weights for cartesian faces

SUBROUTINE GET_FACE_IDW(AXIS,I,J,K,P_X,P_Y,P_Z,IIG_OLD,JJG_OLD,KKG_OLD,IDW)

USE COMPLEX_GEOMETRY, ONLY: CC_FGSC
REAL(EB), INTENT(IN) :: P_X,P_Y,P_Z
REAL(EB), INTENT(OUT) :: IDW(2,2,2)
INTEGER, INTENT(IN) :: AXIS,I,J,K,IIG_OLD,JJG_OLD,KKG_OLD
INTEGER :: II,JJ,KK,ICF
REAL(EB) :: DIST,D_WGT,XYZ_INT(3)
REAL(EB), POINTER :: X_F(:),Y_F(:),Z_F(:)

IDW=0._EB

X_F=>XC
Y_F=>YC
Z_F=>ZC
SELECT CASE(AXIS)
   CASE(IAXIS); X_F=>X
   CASE(JAXIS); Y_F=>Y
   CASE(KAXIS); Z_F=>Z
END SELECT

! Get weights from distance to surrounding faces
FACE_LOOP: DO KK=K,K+1
   DO JJ=J,J+1
      DO II=I,I+1
         DIST = 0._EB
         ICF = 0
         IF (CC_IBM) ICF = FCVAR(II,JJ,KK,CC_IDCF,AXIS)
         IF (ICF>0) THEN
            XYZ_INT = CUT_FACE(ICF)%XYZCEN(IAXIS:KAXIS,1)
         ELSE
            XYZ_INT = (/X_F(II),Y_F(JJ),Z_F(KK)/)
         ENDIF
         DIST = NORM2((/P_X,P_Y,P_Z/)-XYZ_INT)
         ! Special case where location is directly on face
         IF (DIST<TWENTY_EPSILON_EB) THEN
            IDW = 0._EB
            IDW(II-I+1,JJ-J+1,KK-K+1) = 1._EB
            EXIT FACE_LOOP
         ELSE
            D_WGT = 1._EB/DIST**6._EB
         ENDIF
         ! face is solid
         IF(CELL(CELL_INDEX(II,JJ,KK))%WALL_INDEX(AXIS)>0) D_WGT = 0._EB
         IF (CC_IBM .AND. D_WGT>0._EB) THEN
            IF(FCVAR(II,JJ,KK,CC_FGSC,AXIS)==CC_SOLID) D_WGT = 0._EB
         ENDIF
         IDW(II-I+1,JJ-J+1,KK-K+1) = D_WGT
      ENDDO
   ENDDO
ENDDO FACE_LOOP

! Solid face between particle and vector
IF (I<IIG_OLD .AND. CELL(CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD))%WALL_INDEX(-1)>0) IDW(1,:,:) = 0._EB
IF (I==IIG_OLD .AND. CELL(CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD))%WALL_INDEX(1)>0) IDW(2,:,:) = 0._EB
IF (J<JJG_OLD .AND. CELL(CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD))%WALL_INDEX(-2)>0) IDW(:,1,:) = 0._EB
IF (J==JJG_OLD .AND. CELL(CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD))%WALL_INDEX(2)>0) IDW(:,2,:) = 0._EB
IF (K<KKG_OLD .AND. CELL(CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD))%WALL_INDEX(-3)>0) IDW(:,:,1) = 0._EB
IF (K==KKG_OLD .AND. CELL(CELL_INDEX(IIG_OLD,JJG_OLD,KKG_OLD))%WALL_INDEX(3)>0) IDW(:,:,2) = 0._EB

IF (CC_IBM) THEN
   IF (I<IIG_OLD .AND. FCVAR(IIG_OLD-1,JJG_OLD,KKG_OLD,CC_FGSC,IAXIS)==CC_SOLID) IDW(1,:,:) = 0._EB
   IF (I==IIG_OLD .AND. FCVAR(IIG_OLD,JJG_OLD,KKG_OLD,CC_FGSC,IAXIS)==CC_SOLID)  IDW(2,:,:) = 0._EB
   IF (J<JJG_OLD .AND. FCVAR(IIG_OLD,JJG_OLD-1,KKG_OLD,CC_FGSC,JAXIS)==CC_SOLID) IDW(:,1,:) = 0._EB
   IF (J==JJG_OLD .AND. FCVAR(IIG_OLD,JJG_OLD,KKG_OLD,CC_FGSC,JAXIS)==CC_SOLID)  IDW(:,2,:) = 0._EB
   IF (K<KKG_OLD .AND. FCVAR(IIG_OLD,JJG_OLD,KKG_OLD-1,CC_FGSC,KAXIS)==CC_SOLID) IDW(:,:,1) = 0._EB
   IF (K==KKG_OLD .AND. FCVAR(IIG_OLD,JJG_OLD,KKG_OLD,CC_FGSC,KAXIS)==CC_SOLID)  IDW(:,:,2) = 0._EB
ENDIF

! Normalize
IF (ANY(IDW>TWENTY_EPSILON_EB)) IDW = IDW/SUM(IDW)

END SUBROUTINE GET_FACE_IDW

!> \brief Get Tri-Linear interpolation Weight (TLW) values for nearest gas faces
!> \param AXIS The axis of the face quantity
!> \param I The lower x index
!> \param J The lower y index
!> \param K The lower z index
!> \param P_X Sample point location in x
!> \param P_Y Sample point location in y
!> \param P_Z Sample point location in z
!> \param TLW 2x2x2 matrix of weights for cartesian faces
!> \param V 2x2x2 array of velocity box corner values

SUBROUTINE GET_FACE_TLW(AXIS,I,J,K,P_X,P_Y,P_Z,IC_OLD,IIG_OLD,JJG_OLD,KKG_OLD,TLW,V)

REAL(EB), INTENT(IN) :: P_X,P_Y,P_Z
REAL(EB), INTENT(OUT) :: TLW(0:1,0:1,0:1)
INTEGER, INTENT(IN) :: AXIS,I,J,K,IC_OLD,IIG_OLD,JJG_OLD,KKG_OLD
REAL(EB), INTENT(INOUT) :: V(2,2,2)
REAL(EB) :: P,PP,R,RR,S,SS
INTEGER :: IWC(-3:3)
REAL(EB), POINTER :: X_F(:),Y_F(:),Z_F(:)

TLW=0._EB

X_F=>XC
Y_F=>YC
Z_F=>ZC
SELECT CASE(AXIS)
   CASE(IAXIS); X_F=>X
   CASE(JAXIS); Y_F=>Y
   CASE(KAXIS); Z_F=>Z
END SELECT

P = (P_X-X_F(I))/(X_F(I+1)-X_F(I))
R = (P_Y-Y_F(J))/(Y_F(J+1)-Y_F(J))
S = (P_Z-Z_F(K))/(Z_F(K+1)-Z_F(K))

IWC = CELL(IC_OLD)%WALL_INDEX
IF (NEAR_WALL_PARTICLE_INTERPOLATION) THEN

   IF (AXIS/=IAXIS .AND. IIG_OLD> I .AND. IWC(-1)>0) THEN
      IF (WALL(IWC(-1))%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
         P=(P_X-BOUNDARY_COORD(WALL(IWC(-1))%BC_INDEX)%X)/(X_F(I+1)-BOUNDARY_COORD(WALL(IWC(-1))%BC_INDEX)%X)
         SELECT CASE(AXIS)
            CASE(JAXIS); V(1,:,:)=SURFACE(WALL(IWC(-1))%SURF_INDEX)%VEL_T(1)
            CASE(KAXIS); V(1,:,:)=SURFACE(WALL(IWC(-1))%SURF_INDEX)%VEL_T(2)
         END SELECT
      ENDIF
   ENDIF
   IF (AXIS/=IAXIS .AND. IIG_OLD==I .AND. IWC( 1)>0) THEN
      IF (WALL(IWC( 1))%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
         P=(P_X-X_F(I))/(BOUNDARY_COORD(WALL(IWC( 1))%BC_INDEX)%X-X_F(I))
         SELECT CASE(AXIS)
            CASE(JAXIS); V(2,:,:)=SURFACE(WALL(IWC( 1))%SURF_INDEX)%VEL_T(1)
            CASE(KAXIS); V(2,:,:)=SURFACE(WALL(IWC( 1))%SURF_INDEX)%VEL_T(2)
         END SELECT
      ENDIF
   ENDIF

   IF (AXIS/=JAXIS .AND. JJG_OLD> J .AND. IWC(-2)>0) THEN
      IF (WALL(IWC(-2))%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
         R=(P_Y-BOUNDARY_COORD(WALL(IWC(-2))%BC_INDEX)%Y)/(Y_F(J+1)-BOUNDARY_COORD(WALL(IWC(-2))%BC_INDEX)%Y)
         SELECT CASE(AXIS)
            CASE(IAXIS); V(:,1,:)=SURFACE(WALL(IWC(-2))%SURF_INDEX)%VEL_T(1)
            CASE(KAXIS); V(:,1,:)=SURFACE(WALL(IWC(-2))%SURF_INDEX)%VEL_T(2)
         END SELECT
      ENDIF
   ENDIF
   IF (AXIS/=JAXIS .AND. JJG_OLD==J .AND. IWC( 2)>0) THEN
      IF (WALL(IWC( 2))%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
         R=(P_Y-Y_F(J))/(BOUNDARY_COORD(WALL(IWC( 2))%BC_INDEX)%Y-Y_F(J))
         SELECT CASE(AXIS)
            CASE(IAXIS); V(:,2,:)=SURFACE(WALL(IWC( 2))%SURF_INDEX)%VEL_T(1)
            CASE(KAXIS); V(:,2,:)=SURFACE(WALL(IWC( 2))%SURF_INDEX)%VEL_T(2)
         END SELECT
      ENDIF
   ENDIF

   IF (AXIS/=KAXIS .AND. KKG_OLD> K .AND. IWC(-3)>0) THEN
      IF (WALL(IWC(-3))%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
         S=(P_Z-BOUNDARY_COORD(WALL(IWC(-3))%BC_INDEX)%Z)/(Z_F(K+1)-BOUNDARY_COORD(WALL(IWC(-3))%BC_INDEX)%Z)
         SELECT CASE(AXIS)
            CASE(IAXIS); V(:,:,1)=SURFACE(WALL(IWC(-3))%SURF_INDEX)%VEL_T(1)
            CASE(JAXIS); V(:,:,1)=SURFACE(WALL(IWC(-3))%SURF_INDEX)%VEL_T(2)
         END SELECT
      ENDIF
   ENDIF
   IF (AXIS/=KAXIS .AND. KKG_OLD==K .AND. IWC( 3)>0) THEN
      IF (WALL(IWC( 3))%BOUNDARY_TYPE==SOLID_BOUNDARY) THEN
         S=(P_Z-Z_F(K))/(BOUNDARY_COORD(WALL(IWC( 3))%BC_INDEX)%Z-Z_F(K))
         SELECT CASE(AXIS)
            CASE(IAXIS); V(:,:,2)=SURFACE(WALL(IWC( 3))%SURF_INDEX)%VEL_T(1)
            CASE(JAXIS); V(:,:,2)=SURFACE(WALL(IWC( 3))%SURF_INDEX)%VEL_T(2)
         END SELECT
      ENDIF
   ENDIF

ELSE
   IF (AXIS/=IAXIS .AND. IIG_OLD> I .AND. IWC(-1)>0) P = 1._EB
   IF (AXIS/=IAXIS .AND. IIG_OLD==I .AND. IWC( 1)>0) P = 0._EB
   IF (AXIS/=JAXIS .AND. JJG_OLD> J .AND. IWC(-2)>0) R = 1._EB
   IF (AXIS/=JAXIS .AND. JJG_OLD==J .AND. IWC( 2)>0) R = 0._EB
   IF (AXIS/=KAXIS .AND. KKG_OLD> K .AND. IWC(-3)>0) S = 1._EB
   IF (AXIS/=KAXIS .AND. KKG_OLD==K .AND. IWC( 3)>0) S = 0._EB
ENDIF

PP = 1._EB-P
RR = 1._EB-R
SS = 1._EB-S

TLW(0,0,0) = PP * RR * SS
TLW(1,0,0) = P  * RR * SS
TLW(0,1,0) = PP * R  * SS
TLW(0,0,1) = PP * RR * S
TLW(1,0,1) = P  * RR * S
TLW(0,1,1) = PP * R  * S
TLW(1,1,0) = P  * R  * SS
TLW(1,1,1) = P  * R  * S

END SUBROUTINE GET_FACE_TLW

!> \brief Return face volumes for distribution of quantity onto faces
!> \param AXIS The axis for the face centered quantity
!> \param I The lower x index
!> \param J The lower y index
!> \param K The lower z index
!> \param FACE_VOLS The face volumes

SUBROUTINE GET_FACE_VOLUMES(AXIS,I,J,K,FACE_VOLS)

INTEGER, INTENT(IN) :: AXIS,I,J,K
INTEGER :: II,JJ,KK,ICF
REAL(EB), INTENT(OUT) :: FACE_VOLS(2,2,2)
REAL(EB), POINTER, DIMENSION(:) :: DX1,DX2,DX3

DX1 => DX
DX2 => DY
DX3 => DZ
SELECT CASE (AXIS)
   CASE(IAXIS); DX1 => DXN
   CASE(JAXIS); DX2 => DYN
   CASE(KAXIS); DX3 => DZN
END SELECT

DO KK=K,K+1
   DO JJ=J,J+1
      DO II=I,I+1
         FACE_VOLS(II-I+1,JJ-J+1,KK-K+1) = DX1(II)*DX2(JJ)*DX3(KK)
         ICF = 0
         IF (CC_IBM) ICF = FCVAR(II,JJ,KK,CC_IDCF,AXIS)
         IF(ICF>0) FACE_VOLS(II-I+1,JJ-J+1,KK-K+1) = FACE_VOLS(II-I+1,JJ-J+1,KK-K+1)*CUT_FACE(ICF)%ALPHA_CF
      ENDDO
   ENDDO
ENDDO

END SUBROUTINE GET_FACE_VOLUMES


!> \brief Compute mass and energy transfer between gas and liquid PARTICLEs
!> \param T Current simulation time (s)
!> \param DT Time step size (s)
!> \param NM Current mesh index

SUBROUTINE PARTICLE_MASS_ENERGY_TRANSFER(T,DT,NM)

USE PHYSICAL_FUNCTIONS, ONLY : ENSURE_THERMO_TABLES_T
USE COMP_FUNCTIONS, ONLY: SHUTDOWN
USE OUTPUT_DATA, ONLY: M_DOT,Q_DOT
USE APPLE_GPU, ONLY: APPLE_PART_EVAP_GAS

REAL(EB), INTENT(IN) :: T,DT
INTEGER, INTENT(IN) :: NM

REAL(EB), POINTER, DIMENSION(:,:,:) :: MVAP_TOT
!< Amount of mass evaporated into a grid cell (kg)
REAL(EB), POINTER, DIMENSION(:,:,:) :: RHO_INTERIM
!< Current gas density (kg/m3)
REAL(EB), POINTER, DIMENSION(:,:,:) :: TMP_INTERIM
!< Current gas temperature (K)
REAL(EB), POINTER, DIMENSION(:,:,:,:) :: ZZ_INTERIM
!< Current gas species mass fractions
REAL(EB) :: A_DROP,FTPR,M_DROP,MW_DROP,R_DROP,TMP_MELT
REAL(EB) :: Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC
INTEGER :: IP,II,JJ,KK,IW,ICF,N_LPC,Y_INDEX,Z_INDEX,Z_INDEX_A(1),I_MELT
INTEGER :: NCELLS_MESH,N_ACTIVE,IA,CID,N_THREADS_PART,ICHUNK,N_CHUNKS,IA1,IA2,S_IDX,N_RUNS_PMET
INTEGER, PARAMETER :: PMET_CHUNK_SZ = 32
INTEGER(1), ALLOCATABLE, DIMENSION(:) :: PART_WARNING !< Tracks WARNING messages
CHARACTER(MESSAGE_LENGTH) :: MESSAGE
LOGICAL :: SURFACE_DROPLETS,FATAL_HV_ERR,USE_PMET_BUCKETS,USE_SOA_PMET
LOGICAL, ALLOCATABLE :: GPU_EVAP_DONE(:)
TYPE (PART_SOA_TYPE), POINTER :: SOA => NULL()
TYPE (LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP
TYPE (LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: LP_B1,B1
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE (SURFACE_TYPE), POINTER :: SF
TYPE (SPECIES_TYPE), POINTER :: SS
TYPE (WALL_TYPE), POINTER :: WC
TYPE (CFACE_TYPE), POINTER :: CFA
REAL(EB) :: TNOW

! Set the CPU timer and point to the current mesh variables

TNOW=CURRENT_TIME()
CALL POINT_TO_MESH(NM)
CALL ENSURE_THERMO_TABLES_T()

IF (NLP > 0) PARTICLES_EXISTED = .TRUE.

IF (.NOT. PARTICLES_EXISTED .OR. ((.NOT. LIQUID_DROPLETS) .AND. (.NOT. SOLID_PARTICLES))) THEN
   ! No particles ever existed in the mesh or only MASSLESS defined, then there is nothing to do.
   T_USED(8)=T_USED(8)+CURRENT_TIME()-TNOW
   RETURN
ENDIF

IF (.NOT. PART_SOA_CONFIG_INIT) CALL PART_SOA_INIT_CONFIG()
N_THREADS_PART = 1
!$ N_THREADS_PART = OMP_GET_MAX_THREADS()
USE_SOA_PMET = (PART_SOA_ENABLED .AND. .NOT. CC_IBM .AND. NLP > 0)
SOA => MESHES(NM)%PART_SOA
IF (USE_SOA_PMET) THEN
   CALL PART_SOA_PREPARE(NM, NEED_EXACT_RUNS=(NLP >= 256 .AND. N_THREADS_PART > 1), DO_TICK=.TRUE.)
   SOA%PMET_DID_TICK = .TRUE.
ENDIF

IF (LIQUID_DROPLETS) THEN

   IF (USE_SOA_PMET) THEN
      SOA%PART_WARNING(1:NLP) = 0
      SOA%GPU_FLAG(1:NLP) = .FALSE.
   ELSE
      ALLOCATE(PART_WARNING(NLP), GPU_EVAP_DONE(NLP))
      PART_WARNING=0
      GPU_EVAP_DONE=.FALSE.
   ENDIF

   ! Working arrays

   MVAP_TOT => WORK7
   MVAP_TOT = 0._EB
   IF (NLP == 0 .AND. ALLOCATED(MESHES(NM)%Q_DROP_FLAME)) Q_DROP_FLAME = 0._EB
   DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC => WALL(IW)
      B1 => BOUNDARY_PROP1(WC%B1_INDEX)
      B2 => BOUNDARY_PROP2(WC%B2_INDEX)
      B2%WORK1 = B1%TMP_F
   ENDDO
   DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
      CFA => CFACE(ICF)
      B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
      B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
      B2%WORK1 = B1%TMP_F
   ENDDO

   RHO_INTERIM => WORK1 ; RHO_INTERIM(0:IBP1,0:JBP1,0:KBP1) = RHO(0:IBP1,0:JBP1,0:KBP1)
   TMP_INTERIM => WORK2 ; TMP_INTERIM(0:IBP1,0:JBP1,0:KBP1) = TMP(0:IBP1,0:JBP1,0:KBP1)
   ZZ_INTERIM  => SWORK1 ; ZZ_INTERIM(0:IBP1,0:JBP1,0:KBP1,1:) = ZZ(0:IBP1,0:JBP1,0:KBP1,1:)

ENDIF

! Keep a running average of surface mass and cooling

DO N_LPC=1,N_LAGRANGIAN_CLASSES
   LPC => LAGRANGIAN_PARTICLE_CLASS(N_LPC)
   IF (LPC%ARRAY_INDEX > 0) THEN
      IF (LPC%LIQUID_DROPLET) THEN
         DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
            WC => WALL(IW)
            B2 => BOUNDARY_PROP2(WC%B2_INDEX)
            B2%LP_TEMP(LPC%ARRAY_INDEX) = 0._EB
            B2%LP_CPUA(LPC%ARRAY_INDEX) = LPC%RUNNING_AVERAGE_FACTOR_WALL*B2%LP_CPUA(LPC%ARRAY_INDEX)
         ENDDO
         DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
            CFA => CFACE(ICF)
            B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
            B2%LP_TEMP(LPC%ARRAY_INDEX) = 0._EB
            B2%LP_CPUA(LPC%ARRAY_INDEX) = LPC%RUNNING_AVERAGE_FACTOR_WALL*B2%LP_CPUA(LPC%ARRAY_INDEX)
         ENDDO
      ENDIF
      DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         B2 => BOUNDARY_PROP2(WC%B2_INDEX)
         B2%LP_MPUA(LPC%ARRAY_INDEX) = LPC%RUNNING_AVERAGE_FACTOR_WALL*B2%LP_MPUA(LPC%ARRAY_INDEX)
      ENDDO
      DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
         CFA => CFACE(ICF)
         B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
         B2%LP_MPUA(LPC%ARRAY_INDEX) = LPC%RUNNING_AVERAGE_FACTOR_WALL*B2%LP_MPUA(LPC%ARRAY_INDEX)
      ENDDO
   ENDIF
ENDDO

IF (.NOT. LIQUID_DROPLETS .AND. SOLID_PARTICLES) THEN
   ! If only solid particles, then no evaporation. Just update averages and remove burned away particles.
   CALL PARTICLE_RUNNING_AVERAGES
   CALL REMOVE_PARTICLES(T,NM)
   T_USED(8)=T_USED(8)+CURRENT_TIME()-TNOW
   RETURN
ENDIF

! Loop over all types of evaporative species

SPECIES_LOOP: DO Z_INDEX = 1,N_TRACKED_SPECIES

   Z_INDEX_A(1) = Z_INDEX
   ! Initialize quantities common to the evaporation index

   IF (.NOT.SPECIES_MIXTURE(Z_INDEX)%EVAPORATING) CYCLE SPECIES_LOOP
   IF (WATER_SUPPRESSION .AND. (DROPLET_FLAME_QUENCHING .OR. SPRAY_CO_QUENCH_ENHANCEMENT) .AND. &
       I_WATER>0 .AND. Z_INDEX==I_WATER .AND. ALLOCATED(MESHES(NM)%Q_DROP_FLAME)) THEN
      WORK3(1:IBAR,1:JBAR,1:KBAR) = MVAP_TOT(1:IBAR,1:JBAR,1:KBAR)
   ENDIF
   Y_INDEX = MAXVAL(MAXLOC(SPECIES_MIXTURE(Z_INDEX)%VOLUME_FRACTION))
   SS => SPECIES(Y_INDEX)
   TMP_MELT = SS%TMP_MELT
   MW_DROP  = SS%MW
   I_MELT   = INT(TMP_MELT)

   DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
      WC => WALL(IW)
      B2 => BOUNDARY_PROP2(WC%B2_INDEX)
      B2%WORK2 = 0._EB  ! Depth of liquid layer for a given surface cell
      B2%WORK3 = 0._EB  ! Total droplet/surface contact area per surface cell
   ENDDO
   DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
      CFA => CFACE(ICF)
      B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
      B2%WORK2 = 0._EB  ! Depth of liquid layer for a given surface cell
      B2%WORK3 = 0._EB  ! Total droplet/surface contact area per surface cell
   ENDDO

   ! Loop through all PARTICLEs in the class and determine the depth of the liquid film on each surface cell

   SURFACE_DROPLETS = .FALSE.

   IF (USE_SOA_PMET) THEN
      IF (SOA%N_SURFACE > 0) THEN
         DO S_IDX=1,SOA%N
            IF (SOA%WALL_IDX(S_IDX)<=0 .AND. SOA%CFACE_IDX(S_IDX)<=0) CYCLE
            LPC => LAGRANGIAN_PARTICLE_CLASS(SOA%CLASS_IDX(S_IDX))
            IF (.NOT.LPC%LIQUID_DROPLET) CYCLE
            IF (LPC%Z_INDEX/=Z_INDEX) CYCLE
            IF (SOA%R(S_IDX)<=LPC%KILL_RADIUS) CYCLE
            IF (SOA%WALL_IDX(S_IDX)>0) THEN
               WC => WALL(SOA%WALL_IDX(S_IDX))
               B1 => BOUNDARY_PROP1(WC%B1_INDEX)
               B2 => BOUNDARY_PROP2(WC%B2_INDEX)
            ELSE
               CFA => CFACE(SOA%CFACE_IDX(S_IDX))
               B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
               B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
            ENDIF
            B2%WORK2 = B2%WORK2 + SOA%PWT(S_IDX)*FOTHPI*SOA%R(S_IDX)**3/B1%AREA
            B2%WORK3 = B2%WORK3 + SOA%PWT(S_IDX)*PI*(CR2*SOA%R(S_IDX))**2
            SURFACE_DROPLETS = .TRUE.
         ENDDO
      ENDIF
   ELSE
      FILM_SUMMING_LOOP: DO IP=1,NLP
         LP  => LAGRANGIAN_PARTICLE(IP)
         LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
         IF (.NOT.LPC%LIQUID_DROPLET) CYCLE FILM_SUMMING_LOOP
         IF (LPC%Z_INDEX/=Z_INDEX) CYCLE FILM_SUMMING_LOOP
         IF (LP%RADIUS<=LPC%KILL_RADIUS) CYCLE FILM_SUMMING_LOOP
         IF (LP%WALL_INDEX>0) THEN
            WC => WALL(LP%WALL_INDEX)
            B1 => BOUNDARY_PROP1(WC%B1_INDEX)
            B2 => BOUNDARY_PROP2(WC%B2_INDEX)
         ELSEIF (LP%CFACE_INDEX>0) THEN
            CFA => CFACE(LP%CFACE_INDEX)
            B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
            B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
         ELSE
            CYCLE FILM_SUMMING_LOOP
         ENDIF
         B2%WORK2 = B2%WORK2 + LP%PWT*FOTHPI*LP%RADIUS**3/B1%AREA  ! WORK2 stores the depth of liquid film
         B2%WORK3 = B2%WORK3 + LP%PWT*PI*(CR2*LP%RADIUS)**2        ! WORK3 stores total droplet/surface contact area
         SURFACE_DROPLETS = .TRUE.
      ENDDO FILM_SUMMING_LOOP
   ENDIF

   ! If the total droplet/surface contact area is less than the wall cell area, do not assume a film layer.

   IF (SURFACE_DROPLETS) THEN
      DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         B2 => BOUNDARY_PROP2(WC%B2_INDEX)
         IF (B2%WORK3<B1%AREA) B2%WORK2 = 0._EB
         B2%WORK3 = 0._EB  ! WORK3 now represents the sum of absorbed radiation at the WALL cell
      ENDDO
      DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
         CFA => CFACE(ICF)
         B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
         B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
         IF (B2%WORK3<B1%AREA) B2%WORK2 = 0._EB
         B2%WORK3 = 0._EB  ! WORK3 represents the sum of absorbed radiation at the CFACE
      ENDDO
   ENDIF

   ! Offload airborne liquid droplet evaporation & heat transfer to Metal GPU (cell-bucketed, race-free)
   IF (USE_SOA_PMET) THEN
      CALL APPLE_PART_EVAP_GAS(NM, Z_INDEX, DT, RHO_INTERIM, TMP_INTERIM, &
                               ZZ_INTERIM(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES), MVAP_TOT, &
                               Q_DOT(3), Q_DOT(4), Q_DOT(8), M_DOT(Z_INDEX), SOA%GPU_FLAG(1:NLP))
      IF (ANY(SOA%GPU_FLAG(1:NLP))) SOA%DIRTY = .TRUE.
   ELSE
      CALL APPLE_PART_EVAP_GAS(NM, Z_INDEX, DT, RHO_INTERIM, TMP_INTERIM, &
                               ZZ_INTERIM(0:IBP1,0:JBP1,0:KBP1,1:N_TRACKED_SPECIES), MVAP_TOT, &
                               Q_DOT(3), Q_DOT(4), Q_DOT(8), M_DOT(Z_INDEX), GPU_EVAP_DONE)
   ENDIF

   Q_DOT_3 = 0._EB ; Q_DOT_4 = 0._EB ; Q_DOT_5 = 0._EB ; Q_DOT_8 = 0._EB
   M_DOT_Z = 0._EB ; PART_UVWMAX_LOC = 0._EB
   FATAL_HV_ERR = .FALSE.

   USE_PMET_BUCKETS = (NLP >= 256 .AND. .NOT. CC_IBM .AND. N_THREADS_PART > 1)
   N_ACTIVE = 0

   IF (USE_SOA_PMET) THEN
      ! Reuse pre-sorted Morton/linear SoA cell runs directly (zero bucket allocation or linked-list building)
      IF (USE_PMET_BUCKETS .AND. SOA%RUNS_VALID) THEN
         N_RUNS_PMET = SOA%N_RUNS
         IF (N_RUNS_PMET >= 32) THEN
            N_CHUNKS = (N_RUNS_PMET + PMET_CHUNK_SZ - 1) / PMET_CHUNK_SZ
            !$OMP PARALLEL DO SCHEDULE(DYNAMIC,1) DEFAULT(SHARED) &
            !$OMP REDUCTION(+:Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z) &
            !$OMP REDUCTION(MAX:PART_UVWMAX_LOC) PRIVATE(ICHUNK,IA1,IA2)
            DO ICHUNK=1,N_CHUNKS
               IA1 = (ICHUNK-1)*PMET_CHUNK_SZ + 1
               IA2 = MIN(N_RUNS_PMET, ICHUNK*PMET_CHUNK_SZ)
               CALL PMET_PROCESS_RANGE(NM,IA1,IA2,.FALSE.,.TRUE.,Z_INDEX,Z_INDEX_A,Y_INDEX,DT,I_MELT,MW_DROP,TMP_MELT,SS, &
                                       IBP1,JBP1,KBP1,LBOUND(ZZ_INTERIM,4),UBOUND(ZZ_INTERIM,4), &
                                       RHO_INTERIM,TMP_INTERIM,ZZ_INTERIM,MVAP_TOT, &
                                       SOA%PART_WARNING(1:NLP),SOA%GPU_FLAG(1:NLP),FATAL_HV_ERR,MESSAGE, &
                                       Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC,OPT_SOA_MODE=2)
            ENDDO
            !$OMP END PARALLEL DO
         ELSEIF (N_RUNS_PMET > 0) THEN
            CALL PMET_PROCESS_RANGE(NM,1,N_RUNS_PMET,.FALSE.,.FALSE.,Z_INDEX,Z_INDEX_A,Y_INDEX,DT,I_MELT,MW_DROP,TMP_MELT,SS, &
                                    IBP1,JBP1,KBP1,LBOUND(ZZ_INTERIM,4),UBOUND(ZZ_INTERIM,4), &
                                    RHO_INTERIM,TMP_INTERIM,ZZ_INTERIM,MVAP_TOT, &
                                    SOA%PART_WARNING(1:NLP),SOA%GPU_FLAG(1:NLP),FATAL_HV_ERR,MESSAGE, &
                                    Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC,OPT_SOA_MODE=2)
         ENDIF
      ELSEIF (SOA%N > 0) THEN
         ! Single-threaded Morton-ordered contiguous SoA traversal
         CALL PMET_PROCESS_RANGE(NM,1,SOA%N,.FALSE.,.FALSE.,Z_INDEX,Z_INDEX_A,Y_INDEX,DT,I_MELT,MW_DROP,TMP_MELT,SS, &
                                 IBP1,JBP1,KBP1,LBOUND(ZZ_INTERIM,4),UBOUND(ZZ_INTERIM,4), &
                                 RHO_INTERIM,TMP_INTERIM,ZZ_INTERIM,MVAP_TOT, &
                                 SOA%PART_WARNING(1:NLP),SOA%GPU_FLAG(1:NLP),FATAL_HV_ERR,MESSAGE, &
                                 Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC,OPT_SOA_MODE=1)
      ENDIF
   ELSEIF (USE_PMET_BUCKETS) THEN
      ! Bucket active droplets of this species by gas cell (II,JJ,KK) in ascending IP order for
      ! race-free, per-cell deterministic OpenMP parallelization (B-07).

      NCELLS_MESH = IBAR*JBAR*KBAR
      IF (.NOT. ALLOCATED(PMET_CELL_HEAD)) THEN
         ALLOCATE(PMET_CELL_HEAD(0:NCELLS_MESH))
         PMET_CELL_HEAD = 0
      ELSEIF (UBOUND(PMET_CELL_HEAD,1) < NCELLS_MESH) THEN
         DEALLOCATE(PMET_CELL_HEAD)
         ALLOCATE(PMET_CELL_HEAD(0:NCELLS_MESH))
         PMET_CELL_HEAD = 0
      ENDIF
      IF (.NOT. ALLOCATED(PMET_PART_NEXT)) THEN
         ALLOCATE(PMET_PART_NEXT(MAX(1,NLP)))
      ELSEIF (SIZE(PMET_PART_NEXT) < NLP) THEN
         DEALLOCATE(PMET_PART_NEXT)
         ALLOCATE(PMET_PART_NEXT(NLP))
      ENDIF
      IF (.NOT. ALLOCATED(PMET_ACTIVE_CELLS)) THEN
         ALLOCATE(PMET_ACTIVE_CELLS(MAX(1,MIN(NLP,NCELLS_MESH+1))))
      ELSEIF (SIZE(PMET_ACTIVE_CELLS) < MIN(NLP,NCELLS_MESH+1)) THEN
         DEALLOCATE(PMET_ACTIVE_CELLS)
         ALLOCATE(PMET_ACTIVE_CELLS(MIN(NLP,NCELLS_MESH+1)))
      ENDIF

      DO IP=NLP,1,-1
         IF (GPU_EVAP_DONE(IP)) CYCLE
         LP  => LAGRANGIAN_PARTICLE(IP)
         LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
         IF (LPC%Z_INDEX/=Z_INDEX .OR. .NOT.LPC%LIQUID_DROPLET) CYCLE
         BC => BOUNDARY_COORD(LP%BC_INDEX)
         II = BC%IIG ; JJ = BC%JJG ; KK = BC%KKG
         IF (II>=1 .AND. II<=IBAR .AND. JJ>=1 .AND. JJ<=JBAR .AND. KK>=1 .AND. KK<=KBAR) THEN
            CID = ((KK-1)*JBAR + (JJ-1))*IBAR + II
         ELSE
            CID = 0
         ENDIF
         IF (PMET_CELL_HEAD(CID)==0) THEN
            N_ACTIVE = N_ACTIVE + 1
            PMET_ACTIVE_CELLS(N_ACTIVE) = CID
         ENDIF
         PMET_PART_NEXT(IP) = PMET_CELL_HEAD(CID)
         PMET_CELL_HEAD(CID) = IP
      ENDDO

      IF (N_ACTIVE >= 32) THEN
         N_CHUNKS = (N_ACTIVE + PMET_CHUNK_SZ - 1) / PMET_CHUNK_SZ
         !$OMP PARALLEL DO SCHEDULE(DYNAMIC,1) DEFAULT(SHARED) &
         !$OMP REDUCTION(+:Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z) &
         !$OMP REDUCTION(MAX:PART_UVWMAX_LOC) PRIVATE(ICHUNK,IA1,IA2)
         DO ICHUNK=1,N_CHUNKS
            IA1 = (ICHUNK-1)*PMET_CHUNK_SZ + 1
            IA2 = MIN(N_ACTIVE, ICHUNK*PMET_CHUNK_SZ)
            CALL PMET_PROCESS_RANGE(NM,IA1,IA2,.TRUE.,.TRUE.,Z_INDEX,Z_INDEX_A,Y_INDEX,DT,I_MELT,MW_DROP,TMP_MELT,SS, &
                                    IBP1,JBP1,KBP1,LBOUND(ZZ_INTERIM,4),UBOUND(ZZ_INTERIM,4), &
                                    RHO_INTERIM,TMP_INTERIM,ZZ_INTERIM,MVAP_TOT, &
                                    PART_WARNING,GPU_EVAP_DONE,FATAL_HV_ERR,MESSAGE, &
                                    Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC)
         ENDDO
         !$OMP END PARALLEL DO
      ELSEIF (N_ACTIVE > 0) THEN
         CALL PMET_PROCESS_RANGE(NM,1,N_ACTIVE,.TRUE.,.FALSE.,Z_INDEX,Z_INDEX_A,Y_INDEX,DT,I_MELT,MW_DROP,TMP_MELT,SS, &
                                 IBP1,JBP1,KBP1,LBOUND(ZZ_INTERIM,4),UBOUND(ZZ_INTERIM,4), &
                                 RHO_INTERIM,TMP_INTERIM,ZZ_INTERIM,MVAP_TOT, &
                                 PART_WARNING,GPU_EVAP_DONE,FATAL_HV_ERR,MESSAGE, &
                                 Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC)
      ENDIF

      DO IA=1,N_ACTIVE
         PMET_CELL_HEAD(PMET_ACTIVE_CELLS(IA)) = 0
      ENDDO
   ELSEIF (NLP > 0) THEN
      ! Single-threaded linear traversal: 1 call, zero bucketing, zero pointer chasing, zero OpenMP outlining
      CALL PMET_PROCESS_RANGE(NM,1,NLP,.FALSE.,.FALSE.,Z_INDEX,Z_INDEX_A,Y_INDEX,DT,I_MELT,MW_DROP,TMP_MELT,SS, &
                              IBP1,JBP1,KBP1,LBOUND(ZZ_INTERIM,4),UBOUND(ZZ_INTERIM,4), &
                              RHO_INTERIM,TMP_INTERIM,ZZ_INTERIM,MVAP_TOT, &
                              PART_WARNING,GPU_EVAP_DONE,FATAL_HV_ERR,MESSAGE, &
                              Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC)
   ENDIF

   IF (FATAL_HV_ERR) THEN
      CALL SHUTDOWN(MESSAGE,PROCESS_0_ONLY=.FALSE.)
      IF (.NOT. USE_SOA_PMET) DEALLOCATE(PART_WARNING, GPU_EVAP_DONE)
      RETURN
   ENDIF

   Q_DOT(3) = Q_DOT(3) + Q_DOT_3
   Q_DOT(4) = Q_DOT(4) + Q_DOT_4
   Q_DOT(5) = Q_DOT(5) + Q_DOT_5
   Q_DOT(8) = Q_DOT(8) + Q_DOT_8
   M_DOT(Z_INDEX) = M_DOT(Z_INDEX) + M_DOT_Z
   IF (PARTICLE_CFL) PART_UVWMAX = MAX(PART_UVWMAX, PART_UVWMAX_LOC)

   ! Record step-synchronized volumetric water-droplet latent+sensible cooling rate (W/m3) for sub-grid flame-sheet quenching
   IF (WATER_SUPPRESSION .AND. (DROPLET_FLAME_QUENCHING .OR. SPRAY_CO_QUENCH_ENHANCEMENT) .AND. &
       I_WATER>0 .AND. Z_INDEX==I_WATER .AND. ALLOCATED(MESHES(NM)%Q_DROP_FLAME)) THEN
      DO KK=1,KBAR
         DO JJ=1,JBAR
            DO II=1,IBAR
               Q_DROP_FLAME(II,JJ,KK) = MAX(0._EB, MVAP_TOT(II,JJ,KK) - WORK3(II,JJ,KK)) * &
                                        (2.257E6_EB + 1950._EB*MAX(0._EB, TMP(II,JJ,KK) - 373.15_EB)) / &
                                        MAX(TWENTY_EPSILON_EB, DX(II)*RC(II)*DY(JJ)*DZ(KK)*DT)
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   ! Subtract off the incoming radiation absorbed by all surface droplets of this type on each wall cell (B2%WORK3).

   IF (SURFACE_DROPLETS) THEN
      DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         B2 => BOUNDARY_PROP2(WC%B2_INDEX)
         B1%Q_RAD_IN = MAX(0._EB,(B1%AREA*B1%Q_RAD_IN-B2%WORK3)/(B1%AREA))
      ENDDO
      DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
         CFA => CFACE(ICF)
         B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
         B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
         B1%Q_RAD_IN = MAX(0._EB,(B1%AREA*B1%Q_RAD_IN-B2%WORK3)/(B1%AREA))
      ENDDO
   ENDIF

ENDDO SPECIES_LOOP

IF (.NOT. USE_SOA_PMET) DEALLOCATE(PART_WARNING, GPU_EVAP_DONE)

! Sum up various quantities used in running averages

CALL PARTICLE_RUNNING_AVERAGES

! Remove PARTICLEs that have completely evaporated

CALL REMOVE_PARTICLES(T,NM)

T_USED(8)=T_USED(8)+CURRENT_TIME()-TNOW

CONTAINS


!> \brief Sum up various quantities used in running averages

SUBROUTINE PARTICLE_RUNNING_AVERAGES

INTEGER :: I,J,K,R_RUN,P_LOC,S_LOC,I_LOC,J_LOC,K_LOC,ARR_IDX,GEOM_LOC
REAL(EB) :: DEN_ADD,AREA_ADD,R_LOC,A_LOC,RAF_LOC,OMRAF_LOC,TMP_MIN_LOC,SF_LEN,SF_WID,CELL_DEN,CELL_TMP,CELL_RAD,CELL_AREA
REAL(EB), POINTER, DIMENSION(:,:,:) :: DROP_DEN,DROP_RAD,DROP_TMP,DROP_AREA
LOGICAL :: DO_SOA_AVG,DO_OMP_AVG,IS_LIQ,IS_SOL

DROP_AREA => WORK1
DROP_DEN => WORK4
DROP_RAD => WORK5
DROP_TMP => WORK6

DO_SOA_AVG = .FALSE.
DO_OMP_AVG = .FALSE.
IF (USE_SOA_PMET .AND. ASSOCIATED(SOA)) THEN
   DO_SOA_AVG = (SOA%INITIALIZED .AND. .NOT.SOA%DIRTY)
   IF (DO_SOA_AVG) DO_OMP_AVG = (NLP >= 256 .AND. N_THREADS_PART > 1 .AND. SOA%RUNS_VALID)
ENDIF

PART_CLASS_SUM_LOOP: DO N_LPC = 1,N_LAGRANGIAN_CLASSES

   LPC => LAGRANGIAN_PARTICLE_CLASS(N_LPC)
   IF (LPC%MASSLESS_TRACER .OR. LPC%MASSLESS_TARGET) CYCLE PART_CLASS_SUM_LOOP

   DROP_DEN = 0._EB
   DROP_TMP = 0._EB
   DROP_RAD = 0._EB
   DROP_AREA = 0._EB

   IF (DO_SOA_AVG) THEN
      IS_LIQ = LPC%LIQUID_DROPLET
      IS_SOL = LPC%SOLID_PARTICLE
      GEOM_LOC = 0 ; SF_LEN = 0._EB ; SF_WID = 0._EB
      IF (.NOT. IS_LIQ) THEN
         SF => SURFACE(LPC%SURF_INDEX)
         GEOM_LOC = SF%GEOMETRY
         SF_LEN   = SF%LENGTH
         SF_WID   = SF%WIDTH
      ENDIF
      IF (DO_OMP_AVG) THEN
         !$OMP PARALLEL DO SCHEDULE(DYNAMIC,MAX(1,MIN(32,SOA%N_RUNS/(4*N_THREADS_PART)))) DEFAULT(SHARED) &
         !$OMP PRIVATE(R_RUN,I_LOC,J_LOC,K_LOC,CELL_DEN,CELL_TMP,CELL_RAD,CELL_AREA,P_LOC,S_LOC,R_LOC,A_LOC,DEN_ADD,AREA_ADD)
         DO R_RUN = 1, SOA%N_RUNS
            I_LOC = SOA%RUN_I(R_RUN) ; J_LOC = SOA%RUN_J(R_RUN) ; K_LOC = SOA%RUN_K(R_RUN)
            CELL_DEN = 0._EB ; CELL_TMP = 0._EB ; CELL_RAD = 0._EB ; CELL_AREA = 0._EB
            DO P_LOC = SOA%RUN_START(R_RUN), SOA%RUN_START(R_RUN+1) - 1
               IF (SOA%RUNS_IDENTITY) THEN
                  S_LOC = P_LOC
               ELSE
                  S_LOC = SOA%ORD(P_LOC)
               ENDIF
               IF (SOA%CLASS_IDX(S_LOC) /= N_LPC) CYCLE
               IF (SOA%IOR(S_LOC) /= 0 .AND. .NOT. IS_SOL) CYCLE
               R_LOC = SOA%R(S_LOC)
               IF (IS_LIQ) THEN
                  A_LOC = PI*R_LOC*R_LOC
               ELSE
                  SELECT CASE(GEOM_LOC)
                     CASE(SURF_CARTESIAN)
                        A_LOC = 2._EB*SF_LEN*SF_WID
                     CASE(SURF_CYLINDRICAL)
                        A_LOC = 2._EB*SF_LEN*R_LOC
                     CASE(SURF_SPHERICAL)
                        A_LOC = PI*R_LOC*R_LOC
                  END SELECT
               ENDIF
               DEN_ADD   = SOA%PWT(S_LOC)*SOA%MASS(S_LOC)*SOA%RVC(S_LOC)
               AREA_ADD  = SOA%PWT(S_LOC)*A_LOC*SOA%RVC(S_LOC)
               CELL_DEN  = CELL_DEN  + DEN_ADD
               CELL_TMP  = CELL_TMP  + DEN_ADD*SOA%TMP(S_LOC)
               CELL_RAD  = CELL_RAD  + AREA_ADD*R_LOC
               CELL_AREA = CELL_AREA + AREA_ADD
            ENDDO
            IF (CELL_DEN /= 0._EB .OR. CELL_AREA /= 0._EB) THEN
               DROP_DEN(I_LOC,J_LOC,K_LOC)  = DROP_DEN(I_LOC,J_LOC,K_LOC)  + CELL_DEN
               DROP_TMP(I_LOC,J_LOC,K_LOC)  = DROP_TMP(I_LOC,J_LOC,K_LOC)  + CELL_TMP
               DROP_RAD(I_LOC,J_LOC,K_LOC)  = DROP_RAD(I_LOC,J_LOC,K_LOC)  + CELL_RAD
               DROP_AREA(I_LOC,J_LOC,K_LOC) = DROP_AREA(I_LOC,J_LOC,K_LOC) + CELL_AREA
            ENDIF
         ENDDO
         !$OMP END PARALLEL DO
         IF (SOA%N_SURFACE > 0) THEN
            DO S_LOC = 1, SOA%N
               IF (SOA%CLASS_IDX(S_LOC) /= N_LPC) CYCLE
               IF (SOA%IOR(S_LOC)/=0 .AND. (SOA%WALL_IDX(S_LOC)>0 .OR. SOA%CFACE_IDX(S_LOC)>0)) THEN
                  IF (SOA%WALL_IDX(S_LOC)>0) THEN
                     WC => WALL(SOA%WALL_IDX(S_LOC))
                     B1 => BOUNDARY_PROP1(WC%B1_INDEX)
                     B2 => BOUNDARY_PROP2(WC%B2_INDEX)
                  ELSE
                     CFA => CFACE(SOA%CFACE_IDX(S_LOC))
                     B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
                     B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
                  ENDIF
                  IF (IS_LIQ) THEN
                     R_DROP = SOA%R(S_LOC)
                     FTPR   = FOTHPI * LPC%DENSITY
                     M_DROP = FTPR*R_DROP**3
                  ELSE
                     M_DROP = SOA%MASS(S_LOC)
                  ENDIF
                  B2%LP_MPUA(LPC%ARRAY_INDEX) = B2%LP_MPUA(LPC%ARRAY_INDEX) + &
                                                (1._EB-LPC%RUNNING_AVERAGE_FACTOR_WALL)*SOA%PWT(S_LOC)*M_DROP/B1%AREA
               ENDIF
            ENDDO
         ENDIF
      ELSE
         DO S_LOC = 1, SOA%N
            IF (SOA%CLASS_IDX(S_LOC) /= N_LPC) CYCLE
            R_LOC = SOA%R(S_LOC)
            IF (IS_LIQ) THEN
               A_LOC = PI*R_LOC*R_LOC
            ELSE
               SELECT CASE(GEOM_LOC)
                  CASE(SURF_CARTESIAN)
                     A_LOC = 2._EB*SF_LEN*SF_WID
                  CASE(SURF_CYLINDRICAL)
                     A_LOC = 2._EB*SF_LEN*R_LOC
                  CASE(SURF_SPHERICAL)
                     A_LOC = PI*R_LOC*R_LOC
               END SELECT
            ENDIF
            IF (SOA%IOR(S_LOC)==0 .OR. IS_SOL) THEN
               I_LOC = SOA%I_CELL(S_LOC) ; J_LOC = SOA%J_CELL(S_LOC) ; K_LOC = SOA%K_CELL(S_LOC)
               DEN_ADD  = SOA%PWT(S_LOC)*SOA%MASS(S_LOC)*SOA%RVC(S_LOC)
               AREA_ADD = SOA%PWT(S_LOC)*A_LOC*SOA%RVC(S_LOC)
               DROP_DEN(I_LOC,J_LOC,K_LOC)  = DROP_DEN(I_LOC,J_LOC,K_LOC)  + DEN_ADD
               DROP_TMP(I_LOC,J_LOC,K_LOC)  = DROP_TMP(I_LOC,J_LOC,K_LOC)  + DEN_ADD*SOA%TMP(S_LOC)
               DROP_RAD(I_LOC,J_LOC,K_LOC)  = DROP_RAD(I_LOC,J_LOC,K_LOC)  + AREA_ADD*R_LOC
               DROP_AREA(I_LOC,J_LOC,K_LOC) = DROP_AREA(I_LOC,J_LOC,K_LOC) + AREA_ADD
            ENDIF
            IF (SOA%IOR(S_LOC)/=0 .AND. (SOA%WALL_IDX(S_LOC)>0 .OR. SOA%CFACE_IDX(S_LOC)>0)) THEN
               IF (SOA%WALL_IDX(S_LOC)>0) THEN
                  WC => WALL(SOA%WALL_IDX(S_LOC))
                  B1 => BOUNDARY_PROP1(WC%B1_INDEX)
                  B2 => BOUNDARY_PROP2(WC%B2_INDEX)
               ELSE
                  CFA => CFACE(SOA%CFACE_IDX(S_LOC))
                  B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
                  B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
               ENDIF
               IF (IS_LIQ) THEN
                  FTPR   = FOTHPI * LPC%DENSITY
                  M_DROP = FTPR*R_LOC**3
               ELSE
                  M_DROP = SOA%MASS(S_LOC)
               ENDIF
               B2%LP_MPUA(LPC%ARRAY_INDEX) = B2%LP_MPUA(LPC%ARRAY_INDEX) + &
                                             (1._EB-LPC%RUNNING_AVERAGE_FACTOR_WALL)*SOA%PWT(S_LOC)*M_DROP/B1%AREA
            ENDIF
         ENDDO
      ENDIF
   ELSE
      PARTICLE_LOOP_2: DO IP=1,NLP

         LP => LAGRANGIAN_PARTICLE(IP)
         IF (LP%CLASS_INDEX /= N_LPC) CYCLE PARTICLE_LOOP_2
         BC => BOUNDARY_COORD(LP%BC_INDEX)

         ! Determine the mass of the PARTICLE/particle, depending on whether the particle has a distinct SURFace type.

         IF (LPC%LIQUID_DROPLET) THEN
            R_DROP = LP%RADIUS
            A_DROP = PI*R_DROP**2
         ELSE
            SF => SURFACE(LPC%SURF_INDEX)
            R_DROP = LP%RADIUS
            SELECT CASE(SF%GEOMETRY)
               CASE(SURF_CARTESIAN)
                  A_DROP = 2._EB*SF%LENGTH*SF%WIDTH
               CASE(SURF_CYLINDRICAL)
                  A_DROP = 2._EB*SF%LENGTH*R_DROP
               CASE(SURF_SPHERICAL)
                  A_DROP = PI*R_DROP**2
            END SELECT
         ENDIF

         ! Assign particle or PARTICLE mass to the grid cell if the particle/PARTICLE not on a surface

         IF (BC%IOR==0 .OR. LPC%SOLID_PARTICLE) THEN
            LP_B1 => BOUNDARY_PROP1(LP%B1_INDEX)
            DEN_ADD  =    LP%PWT*LP%MASS*LP%RVC
            AREA_ADD =    LP%PWT*A_DROP*LP%RVC
            DROP_DEN(BC%IIG,BC%JJG,BC%KKG)  = DROP_DEN(BC%IIG,BC%JJG,BC%KKG)  + DEN_ADD
            DROP_TMP(BC%IIG,BC%JJG,BC%KKG)  = DROP_TMP(BC%IIG,BC%JJG,BC%KKG)  + DEN_ADD*LP_B1%TMP_F
            DROP_RAD(BC%IIG,BC%JJG,BC%KKG)  = DROP_RAD(BC%IIG,BC%JJG,BC%KKG)  + AREA_ADD*R_DROP
            DROP_AREA(BC%IIG,BC%JJG,BC%KKG) = DROP_AREA(BC%IIG,BC%JJG,BC%KKG) + AREA_ADD
         ENDIF

         ! Compute Mass Per Unit Area (MPUA) for a liquid droplet stuck to a solid surface

         IF (BC%IOR/=0 .AND. (LP%WALL_INDEX>0 .OR. LP%CFACE_INDEX>0)) THEN
            IF (LP%WALL_INDEX>0) THEN
               WC => WALL(LP%WALL_INDEX)
               B1 => BOUNDARY_PROP1(WC%B1_INDEX)
               B2 => BOUNDARY_PROP2(WC%B2_INDEX)
            ELSE
               CFA => CFACE(LP%CFACE_INDEX)
               B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
               B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
            ENDIF
            IF (LPC%LIQUID_DROPLET) THEN
               R_DROP = LP%RADIUS
               FTPR   = FOTHPI * LPC%DENSITY
               M_DROP = FTPR*R_DROP**3
            ELSE
               M_DROP = LP%MASS
            ENDIF
            B2%LP_MPUA(LPC%ARRAY_INDEX) = B2%LP_MPUA(LPC%ARRAY_INDEX) + &
                                          (1._EB-LPC%RUNNING_AVERAGE_FACTOR_WALL)*LP%PWT*M_DROP/B1%AREA
         ENDIF

      ENDDO PARTICLE_LOOP_2
   ENDIF

  ! Compute cumulative quantities for PARTICLE "clouds"

   IF (DO_OMP_AVG) THEN
      ARR_IDX = LPC%ARRAY_INDEX
      RAF_LOC = LPC%RUNNING_AVERAGE_FACTOR
      OMRAF_LOC = 1._EB - RAF_LOC
      IF (LPC%Y_INDEX > 0) THEN
         TMP_MIN_LOC = SPECIES(LPC%Y_INDEX)%TMP_MELT
      ELSE
         TMP_MIN_LOC = TMPM
      ENDIF
      !$OMP PARALLEL DO SCHEDULE(STATIC) DEFAULT(SHARED) PRIVATE(I,J,K)
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               DROP_RAD(I,J,K) = DROP_RAD(I,J,K)/(DROP_AREA(I,J,K)+TWENTY_EPSILON_EB)
               DROP_TMP(I,J,K) = DROP_TMP(I,J,K)/(DROP_DEN(I,J,K) +TWENTY_EPSILON_EB)
               AVG_DROP_RAD(I,J,K,ARR_IDX) = DROP_RAD(I,J,K)
               AVG_DROP_TMP(I,J,K,ARR_IDX) = MAX(TMP_MIN_LOC, RAF_LOC*AVG_DROP_TMP(I,J,K,ARR_IDX) + OMRAF_LOC*DROP_TMP(I,J,K))
               AVG_DROP_DEN(I,J,K,ARR_IDX) = RAF_LOC*AVG_DROP_DEN(I,J,K,ARR_IDX) + OMRAF_LOC*DROP_DEN(I,J,K)
               AVG_DROP_AREA(I,J,K,ARR_IDX) = RAF_LOC*AVG_DROP_AREA(I,J,K,ARR_IDX) + OMRAF_LOC*DROP_AREA(I,J,K)
               IF (AVG_DROP_DEN(I,J,K,ARR_IDX)<0.0001_EB .AND. ABS(DROP_DEN(I,J,K))<TWENTY_EPSILON_EB) &
                  AVG_DROP_DEN(I,J,K,ARR_IDX) = 0.0_EB
            ENDDO
         ENDDO
      ENDDO
      !$OMP END PARALLEL DO
   ELSE
      DO K=1,KBAR
         DO J=1,JBAR
            DO I=1,IBAR
               DROP_RAD(I,J,K) = DROP_RAD(I,J,K)/(DROP_AREA(I,J,K)+TWENTY_EPSILON_EB)
               DROP_TMP(I,J,K) = DROP_TMP(I,J,K)/(DROP_DEN(I,J,K) +TWENTY_EPSILON_EB)
               AVG_DROP_RAD(I,J,K,LPC%ARRAY_INDEX ) = DROP_RAD(I,J,K)
               AVG_DROP_TMP(I,J,K,LPC%ARRAY_INDEX ) = LPC%RUNNING_AVERAGE_FACTOR*AVG_DROP_TMP(I,J,K,LPC%ARRAY_INDEX ) + &
                  (1._EB-LPC%RUNNING_AVERAGE_FACTOR)*DROP_TMP(I,J,K)
               IF (LPC%Y_INDEX>0) THEN
                  AVG_DROP_TMP(I,J,K,LPC%ARRAY_INDEX ) = MAX(SPECIES(LPC%Y_INDEX)%TMP_MELT,AVG_DROP_TMP(I,J,K,LPC%ARRAY_INDEX ))
               ELSE
                  AVG_DROP_TMP(I,J,K,LPC%ARRAY_INDEX ) = MAX(TMPM,AVG_DROP_TMP(I,J,K,LPC%ARRAY_INDEX ))
               ENDIF
               AVG_DROP_DEN(I,J,K,LPC%ARRAY_INDEX ) = LPC%RUNNING_AVERAGE_FACTOR*AVG_DROP_DEN(I,J,K,LPC%ARRAY_INDEX ) + &
                  (1._EB-LPC%RUNNING_AVERAGE_FACTOR)*DROP_DEN(I,J,K)
               AVG_DROP_AREA(I,J,K,LPC%ARRAY_INDEX) = LPC%RUNNING_AVERAGE_FACTOR*AVG_DROP_AREA(I,J,K,LPC%ARRAY_INDEX) + &
                  (1._EB-LPC%RUNNING_AVERAGE_FACTOR)*DROP_AREA(I,J,K)
               IF (AVG_DROP_DEN(I,J,K,LPC%ARRAY_INDEX )<0.0001_EB .AND. ABS(DROP_DEN(I,J,K))<TWENTY_EPSILON_EB) &
                  AVG_DROP_DEN(I,J,K,LPC%ARRAY_INDEX ) = 0.0_EB
            ENDDO
         ENDDO
      ENDDO
   ENDIF

   ! Compute mean liquid droplet temperature (LP_TEMP) on the walls

   IF (LPC%LIQUID_DROPLET) THEN

      ! Initialize work array for storing droplet total area

      DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         B2 => BOUNDARY_PROP2(WC%B2_INDEX)
         B2%WORK2 = 0._EB  ! drop area
      ENDDO
      DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
         CFA => CFACE(ICF)
         B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
         B2%WORK2 = 0._EB  ! drop area
      ENDDO

      IF (DO_SOA_AVG) THEN
         IF (SOA%N_SURFACE > 0) THEN
            DO S_LOC = 1, SOA%N
               IF (SOA%CLASS_IDX(S_LOC) /= N_LPC) CYCLE
               IF (SOA%IOR(S_LOC)/=0 .AND. (SOA%WALL_IDX(S_LOC)>0 .OR. SOA%CFACE_IDX(S_LOC)>0)) THEN
                  IF (SOA%WALL_IDX(S_LOC)>0) THEN
                     WC => WALL(SOA%WALL_IDX(S_LOC))
                     B2 => BOUNDARY_PROP2(WC%B2_INDEX)
                  ELSE
                     CFA => CFACE(SOA%CFACE_IDX(S_LOC))
                     B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
                  ENDIF
                  R_DROP = SOA%R(S_LOC)
                  A_DROP = SOA%PWT(S_LOC)*PI*R_DROP**2
                  B2%WORK2 = B2%WORK2 + A_DROP
               ENDIF
            ENDDO
         ENDIF
      ELSE
         PARTICLE_LOOP_3: DO IP=1,NLP

            LP => LAGRANGIAN_PARTICLE(IP)
            IF (LP%CLASS_INDEX /= N_LPC) CYCLE PARTICLE_LOOP_3
            BC => BOUNDARY_COORD(LP%BC_INDEX)

            IF (BC%IOR/=0 .AND. (LP%WALL_INDEX>0 .OR. LP%CFACE_INDEX>0)) THEN
               IF (LP%WALL_INDEX>0) THEN
                  WC => WALL(LP%WALL_INDEX)
                  B2 => BOUNDARY_PROP2(WC%B2_INDEX)
               ELSE
                  CFA => CFACE(LP%CFACE_INDEX)
                  B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
               ENDIF
               R_DROP = LP%RADIUS
               A_DROP = LP%PWT*PI*R_DROP**2
               B2%WORK2 = B2%WORK2 + A_DROP
            ENDIF

         ENDDO PARTICLE_LOOP_3
      ENDIF

      DO IW = 1,N_EXTERNAL_WALL_CELLS+N_INTERNAL_WALL_CELLS
         WC => WALL(IW)
         B2 => BOUNDARY_PROP2(WC%B2_INDEX)
         IF (B2%WORK2 > 0._EB) THEN
            B2%LP_TEMP(LPC%ARRAY_INDEX) = B2%LP_TEMP(LPC%ARRAY_INDEX)/B2%WORK2
            B2%LP_TEMP(LPC%ARRAY_INDEX) = MAX(SPECIES(LPC%Y_INDEX)%TMP_MELT,B2%LP_TEMP(LPC%ARRAY_INDEX))
         ELSE
            B2%LP_TEMP(LPC%ARRAY_INDEX) = TMPA
         ENDIF
      ENDDO
      DO ICF = INTERNAL_CFACE_CELLS_LB+1,INTERNAL_CFACE_CELLS_LB+N_INTERNAL_CFACE_CELLS
         CFA => CFACE(ICF)
         B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
         IF (B2%WORK2 > 0._EB) THEN
            B2%LP_TEMP(LPC%ARRAY_INDEX) = B2%LP_TEMP(LPC%ARRAY_INDEX)/B2%WORK2
            B2%LP_TEMP(LPC%ARRAY_INDEX) = MAX(SPECIES(LPC%Y_INDEX)%TMP_MELT,B2%LP_TEMP(LPC%ARRAY_INDEX))
         ELSE
            B2%LP_TEMP(LPC%ARRAY_INDEX) = TMPA
         ENDIF
      ENDDO

   ENDIF

ENDDO PART_CLASS_SUM_LOOP

END SUBROUTINE PARTICLE_RUNNING_AVERAGES

END SUBROUTINE PARTICLE_MASS_ENERGY_TRANSFER


!> \brief Process a chunk of droplets (linear IP range on 1T or bucketed cell range on MT) without OpenMP outlining

SUBROUTINE PMET_PROCESS_RANGE(NM,IA_START,IA_END,USE_BUCKETS,DO_OMP,Z_INDEX,Z_INDEX_A,Y_INDEX,DT,I_MELT,MW_DROP,TMP_MELT,SS, &
                              IBP1_L,JBP1_L,KBP1_L,LB4_L,UB4_L,RHO_INTERIM,TMP_INTERIM,ZZ_INTERIM,MVAP_TOT, &
                              PART_WARNING,GPU_EVAP_DONE,FATAL_HV_ERR,MESSAGE, &
                              Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC,OPT_SOA_MODE)

USE PHYSICAL_FUNCTIONS, ONLY : GET_FILM_PROPERTIES, GET_MASS_FRACTION,GET_AVERAGE_SPECIFIC_HEAT,&
                               GET_MOLECULAR_WEIGHT,GET_SPECIFIC_HEAT,GET_MASS_FRACTION_ALL,&
                               GET_MW_RATIO, GET_EQUIL_DATA,DROPLET_H_MASS_H_HEAT_GAS,GET_ENTHALPY,GET_TEMPERATURE,&
                               FORCED_CONVECTION_MODEL, H_SENS_Z_T
USE MATH_FUNCTIONS, ONLY: INTERPOLATE1D_UNIFORM,F_B

INTEGER, INTENT(IN) :: NM,IA_START,IA_END,Z_INDEX,Z_INDEX_A(1),Y_INDEX,I_MELT,IBP1_L,JBP1_L,KBP1_L,LB4_L,UB4_L
INTEGER, INTENT(IN), OPTIONAL :: OPT_SOA_MODE
LOGICAL, INTENT(IN) :: USE_BUCKETS,DO_OMP
REAL(EB), INTENT(IN) :: DT,MW_DROP,TMP_MELT
TYPE(SPECIES_TYPE), POINTER, INTENT(IN) :: SS
REAL(EB), INTENT(INOUT) :: RHO_INTERIM(0:IBP1_L,0:JBP1_L,0:KBP1_L),TMP_INTERIM(0:IBP1_L,0:JBP1_L,0:KBP1_L), &
                           MVAP_TOT(0:IBP1_L,0:JBP1_L,0:KBP1_L),ZZ_INTERIM(0:IBP1_L,0:JBP1_L,0:KBP1_L,LB4_L:UB4_L)
INTEGER(1), INTENT(INOUT) :: PART_WARNING(:)
LOGICAL, INTENT(IN) :: GPU_EVAP_DONE(:)
LOGICAL, INTENT(INOUT) :: FATAL_HV_ERR
CHARACTER(MESSAGE_LENGTH), INTENT(INOUT) :: MESSAGE
REAL(EB), INTENT(INOUT) :: Q_DOT_3,Q_DOT_4,Q_DOT_5,Q_DOT_8,M_DOT_Z,PART_UVWMAX_LOC
REAL(EB) :: C_DROP2,CP,CP_BAR,CP_FILM,D_FILM,DELTA_H_G,DH_V_A_DT,H1,H2,H_D_OLD,H_G_OLD,H_HEAT,H_L,H_MASS,H_NEW, &
            H_S,H_S_B,H_S_G_OLD,H_V,H_V2,H_V_A,H_WALL,K_FILM,M_GAS,M_GAS_NEW,M_GAS_OLD,MU_FILM,MW_GAS,MW_RATIO, &
            NU_FAC_GAS,NUSSELT,NUSSELT_LIQUID,VEL_LIQUID,RE_LIQUID,PR_FILM,Q_CON_GAS,Q_CON_SUM,Q_CON_WALL, &
            Q_DOT_RAD,Q_FRAC,Q_RAD,Q_TOT,RHO_FILM,RHO_G,LENGTH,RE_L,SC_FILM,SHERWOOD,SH_FAC_GAS,M_VAP, &
            Y_ALL(1:N_SPECIES),X_DROP,Y_DROP,Y_DROP_A(1),Y_COND,Y_GAS,Y_GAS_A(1),Y_GAS_NEW,X_EQUIL,Y_EQUIL, &
            U2,V2,W2,VEL,WGT,A_DROP,C_DROP,DHOR,FTPR,M_DROP,R_DROP,T_BOIL_EFF,TMP_G_OLD,TMP_G,TMP_G_I,TMP_G_NEW, &
            TMP_DROP,TMP_DROP_NEW,TMP_FILM,TMP_WALL,TMP_WALL_NEW,DT_SUBSTEP,DT_SUM,ZZ_GET(1:N_TRACKED_SPECIES), &
            ZZ_GET2(1:N_TRACKED_SPECIES),RHOCBAR,MCBAR,AGHRHO,DTGOG,DTGOP,DTWOW,DTWOP,DTOG,DTOP, &
            DAHVHLDY,DADYHV,DADYDTHVHL,DADYDTHV,DYDT,A_COL(3),B_COL(3),C_COL(3),D_VEC(3),DROP_AREA_SUM, &
            U2_C,V2_C,W2_C,DROP_AREA_C,QR_W_C,PBAR_C
INTEGER :: IA,CID,IP,II,JJ,KK,ITMP,ITMP2,I_BOIL,NMAT,ARRAY_CASE,SOA_MODE,S_IDX,P_IDX,P_END,IOR_LOC, &
           PREV_II,PREV_JJ,PREV_KK
LOGICAL :: SF_FIXED,SKIP_PART
TYPE(PART_SOA_TYPE), POINTER :: SOA
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE(BOUNDARY_ONE_D_TYPE), POINTER :: ONE_D
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: LP_B1,B1
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(WALL_TYPE), POINTER :: WC
TYPE(CFACE_TYPE), POINTER :: CFA

SOA_MODE = 0
IF (PRESENT(OPT_SOA_MODE)) SOA_MODE = OPT_SOA_MODE
SOA => MESHES(NM)%PART_SOA
PREV_II = -1 ; PREV_JJ = -1 ; PREV_KK = -1
U2_C = 0._EB ; V2_C = 0._EB ; W2_C = 0._EB ; DROP_AREA_C = 0._EB ; QR_W_C = 0._EB ; PBAR_C = 0._EB

OUTER_LOOP: DO IA=IA_START,IA_END
   S_IDX = 0 ; P_IDX = 0 ; P_END = -1
   IF (SOA_MODE == 2) THEN
      P_IDX = SOA%RUN_START(IA)
      P_END = SOA%RUN_START(IA+1) - 1
      IF (P_IDX <= P_END) THEN
         IF (SOA%RUNS_IDENTITY) THEN
            S_IDX = P_IDX
         ELSE
            S_IDX = SOA%ORD(P_IDX)
         ENDIF
         IP = SOA%LP_IDX(S_IDX)
      ELSE
         IP = 0
      ENDIF
   ELSEIF (SOA_MODE == 1) THEN
      S_IDX = IA
      IP    = SOA%LP_IDX(S_IDX)
   ELSEIF (USE_BUCKETS) THEN
      CID = PMET_ACTIVE_CELLS(IA)
      IP  = PMET_CELL_HEAD(CID)
   ELSE
      IP  = IA
   ENDIF
   PARTICLE_LOOP: DO WHILE (IP > 0)
      SKIP_PART = .FALSE.
      IF (SOA_MODE > 0) THEN
         IF (GPU_EVAP_DONE(IP)) THEN
            SKIP_PART = .TRUE.
         ELSE
            LPC => LAGRANGIAN_PARTICLE_CLASS(SOA%CLASS_IDX(S_IDX))
            IF (LPC%Z_INDEX/=Z_INDEX .OR. .NOT.LPC%LIQUID_DROPLET) SKIP_PART = .TRUE.
         ENDIF
      ELSEIF (.NOT. USE_BUCKETS) THEN
         IF (GPU_EVAP_DONE(IP)) EXIT PARTICLE_LOOP
         LP  => LAGRANGIAN_PARTICLE(IP)
         LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
         IF (LPC%Z_INDEX/=Z_INDEX .OR. .NOT.LPC%LIQUID_DROPLET) EXIT PARTICLE_LOOP
      ENDIF
      IF (.NOT. SKIP_PART) THEN
      LP  => LAGRANGIAN_PARTICLE(IP)
      IF (SOA_MODE == 0 .AND. USE_BUCKETS) LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
      IF (SOA_MODE > 0) THEN
         LP_B1   => BOUNDARY_PROP1(SOA%B1_IDX(S_IDX))
         II      = SOA%I_CELL(S_IDX)
         JJ      = SOA%J_CELL(S_IDX)
         KK      = SOA%K_CELL(S_IDX)
         IOR_LOC = SOA%IOR(S_IDX)
      ELSE
         BC      => BOUNDARY_COORD(LP%BC_INDEX)
         LP_B1   => BOUNDARY_PROP1(LP%B1_INDEX)
         II      = BC%IIG
         JJ      = BC%JJG
         KK      = BC%KKG
         IOR_LOC = BC%IOR
      ENDIF

      SF_FIXED = .FALSE.

      IF (LP%WALL_INDEX>0) THEN
         WC => WALL(LP%WALL_INDEX)
         B1 => BOUNDARY_PROP1(WC%B1_INDEX)
         B2 => BOUNDARY_PROP2(WC%B2_INDEX)
         SF => SURFACE(WC%SURF_INDEX)
         IF (WC%OD_INDEX>0) ONE_D => BOUNDARY_ONE_D(WC%OD_INDEX)
         IF (SF%THERMAL_BC_INDEX == CONVECTIVE_FLUX_BC .OR. SF%THERMAL_BC_INDEX == NET_FLUX_BC) SF_FIXED=.TRUE.
      ELSEIF (LP%CFACE_INDEX>0) THEN
         CFA => CFACE(LP%CFACE_INDEX)
         B1 => BOUNDARY_PROP1(CFA%B1_INDEX)
         B2 => BOUNDARY_PROP2(CFA%B2_INDEX)
         SF => SURFACE(CFA%SURF_INDEX)
         IF (CFA%OD_INDEX>0) ONE_D => BOUNDARY_ONE_D(CFA%OD_INDEX)
         IF (SF%THERMAL_BC_INDEX == CONVECTIVE_FLUX_BC .OR. SF%THERMAL_BC_INDEX == NET_FLUX_BC) SF_FIXED=.TRUE.
      ENDIF

      IF (SOA_MODE > 0) THEN
         IF (II /= PREV_II .OR. JJ /= PREV_JJ .OR. KK /= PREV_KK) THEN
            U2_C = 0.5_EB*(U(II,JJ,KK)+U(II-1,JJ,KK))
            V2_C = 0.5_EB*(V(II,JJ,KK)+V(II,JJ-1,KK))
            W2_C = 0.5_EB*(W(II,JJ,KK)+W(II,JJ,KK-1))
            DROP_AREA_C = SUM(AVG_DROP_AREA(II,JJ,KK,:))
            QR_W_C = QR_W(II,JJ,KK)
            PBAR_C = PBAR(KK,PRESSURE_ZONE(II,JJ,KK))
            PREV_II = II ; PREV_JJ = JJ ; PREV_KK = KK
         ENDIF
      ENDIF

      ! Determine how many sub-time step iterations are needed and then iterate over the time step.

      DT_SUBSTEP = DT
      DT_SUM = 0._EB
      WGT    = LP%PWT
      LP_B1%M_DOT_G_PP_ACTUAL = 0._EB
      Q_CON_SUM = 0._EB
      TMP_DROP = LP_B1%TMP_F
      TMP_DROP_NEW = LP_B1%TMP_F

      Y_COND = 0._EB

      TIME_ITERATION_LOOP: DO WHILE (DT_SUM < DT)

         KILL_RADIUS_CHECK: IF (LP%RADIUS>LPC%KILL_RADIUS) THEN

            ! Gas conditions

            ZZ_GET(1:N_TRACKED_SPECIES) = ZZ_INTERIM(II,JJ,KK,1:N_TRACKED_SPECIES)
            CALL GET_MASS_FRACTION_ALL(ZZ_GET,Y_ALL)
            Y_GAS = Y_ALL(Y_INDEX)
            IF (SPECIES_MIXTURE(Z_INDEX)%CONDENSATION_SMIX_INDEX > 0) &
               Y_COND = ZZ_GET(SPECIES_MIXTURE(Z_INDEX)%CONDENSATION_SMIX_INDEX)
            Y_GAS = Y_GAS - Y_COND
            TMP_G  = MAX(TMPMIN,TMP_INTERIM(II,JJ,KK))
            RHO_G  = RHO_INTERIM(II,JJ,KK)

            ! Initialize PARTICLE thermophysical data

            R_DROP   = LP%RADIUS
            FTPR     = FOTHPI * LPC%DENSITY
            M_DROP   = FTPR*R_DROP**3
            TMP_DROP = LP_B1%TMP_F
            T_BOIL_EFF = SS%TMP_V
            IF (SOA_MODE > 0) THEN
               CALL GET_EQUIL_DATA(MW_DROP,TMP_DROP,PBAR_C,H_V,H_V_A,T_BOIL_EFF,X_DROP,SS%H_V)
            ELSE
               CALL GET_EQUIL_DATA(MW_DROP,TMP_DROP,PBAR(KK,PRESSURE_ZONE(II,JJ,KK)),H_V,H_V_A,T_BOIL_EFF,X_DROP,SS%H_V)
            ENDIF
            I_BOIL   = INT(T_BOIL_EFF)

            IF (H_V < 0._EB) THEN
               IF (DO_OMP) THEN
                  !$OMP CRITICAL(PART_ERR_CRIT)
                  IF (.NOT. FATAL_HV_ERR) THEN
                     FATAL_HV_ERR = .TRUE.
                     WRITE(MESSAGE,'(A,A,A,I0,A,I0,A,I0)') 'Numerical instability in particle energy transport, H_V for ', &
                        TRIM(SS%ID),'. Mesh: ',NM,' Particle: ',IP,' Tag: ',LP%TAG
                  ENDIF
                  !$OMP END CRITICAL(PART_ERR_CRIT)
               ELSEIF (.NOT. FATAL_HV_ERR) THEN
                  FATAL_HV_ERR = .TRUE.
                  WRITE(MESSAGE,'(A,A,A,I0,A,I0,A,I0)') 'Numerical instability in particle energy transport, H_V for ', &
                     TRIM(SS%ID),'. Mesh: ',NM,' Particle: ',IP,' Tag: ',LP%TAG
               ENDIF
               EXIT TIME_ITERATION_LOOP
            ENDIF

            ITMP = MAX(0,MIN(I_MAX_TEMP-1,INT(TMP_DROP)))
            ITMP2 = MAX(1,MIN(I_MAX_TEMP,INT(T_BOIL_EFF)))
            IF (INT(TMP_DROP) < INT(T_BOIL_EFF)) THEN
               DH_V_A_DT = 0.5_EB*(SS%H_V(ITMP+1) - SS%H_V(ITMP))
            ELSE
               DH_V_A_DT = 0.5_EB*(SS%H_V(ITMP2) - SS%H_V(ITMP2-1))
            ENDIF

            M_GAS  = RHO_G/LP%RVC
            IF (DT_SUM <= TWENTY_EPSILON_EB) THEN
               TMP_G_OLD = TMP_G
               M_GAS_OLD = M_GAS
            ENDIF
            CALL GET_SPECIFIC_HEAT(ZZ_GET,CP,TMP_G)
            CALL GET_ENTHALPY(ZZ_GET,H_G_OLD,TMP_G)
            CP_BAR= H_G_OLD / TMP_G
            H_G_OLD = H_G_OLD * M_GAS
            H_S_G_OLD = CP * TMP_G * M_GAS
            IF (SOA_MODE > 0) THEN
               U2 = U2_C ; V2 = V2_C ; W2 = W2_C
            ELSE
               U2 = 0.5_EB*(U(II,JJ,KK)+U(II-1,JJ,KK))
               V2 = 0.5_EB*(V(II,JJ,KK)+V(II,JJ-1,KK))
               W2 = 0.5_EB*(W(II,JJ,KK)+W(II,JJ,KK-1))
            ENDIF

            SOLID_OR_GAS_PHASE_1: IF (IOR_LOC/=0 .AND. (LP%WALL_INDEX>0 .OR. LP%CFACE_INDEX>0) .AND. .NOT. SF_FIXED) THEN
               SELECT CASE(ABS(IOR_LOC))
                  CASE(1)
                     VEL = SQRT(V2**2+W2**2)
                  CASE(2)
                     VEL = SQRT(U2**2+W2**2)
                  CASE(3)
                     VEL = SQRT(U2**2+V2**2)
               END SELECT
               IF (B2%WORK2>0._EB) THEN
                  A_DROP = M_DROP/(B2%WORK2*LPC%DENSITY)  ! WORK2 is the computed liquid film layer depth
               ELSEIF (SF%WATER_SUPPRESSION_ACTIVE .AND. Z_INDEX==I_WATER) THEN
                  A_DROP = MIN(B1%AREA/MAX(1._EB,WGT), &
                               MAX(PI*(CR2*LP%RADIUS)**2, M_DROP/(MAX(100._EB,LPC%DENSITY)*MAX(8.E-5_EB,0.30_EB*LP%RADIUS))))
               ELSE
                  A_DROP = PI*(CR2*LP%RADIUS)**2          ! If no assumed film layer, use the droplet/surface contact area directly
               ENDIF
               Q_DOT_RAD = MIN(A_DROP,B1%AREA/WGT)*B1%Q_RAD_IN
               B2%WORK3 = B2%WORK3 + Q_DOT_RAD*WGT
               TMP_WALL = MAX(TMPMIN,B2%WORK1)
            ELSE SOLID_OR_GAS_PHASE_1
               IF (SOA_MODE > 0) THEN
                  VEL = SQRT((U2-SOA%U(S_IDX))**2+(V2-SOA%V(S_IDX))**2+(W2-SOA%W(S_IDX))**2)
                  A_DROP = 4._EB*PI*R_DROP**2
                  IF (DROP_AREA_C>0._EB) THEN
                     Q_DOT_RAD = (QR_W_C/DROP_AREA_C)*(A_DROP/4._EB)
                  ELSE
                     Q_DOT_RAD = 0._EB
                  ENDIF
               ELSE
                  VEL = SQRT((U2-LP%U)**2+(V2-LP%V)**2+(W2-LP%W)**2)
                  A_DROP   = 4._EB*PI*R_DROP**2
                  DROP_AREA_SUM = SUM(AVG_DROP_AREA(II,JJ,KK,:))
                  IF (DROP_AREA_SUM>0._EB) THEN
                     Q_DOT_RAD = (QR_W(II,JJ,KK)/DROP_AREA_SUM)*(A_DROP/4._EB)
                  ELSE
                     Q_DOT_RAD = 0._EB
                  ENDIF
               ENDIF
            ENDIF SOLID_OR_GAS_PHASE_1

            ! Determine the ratio of molecular weights between the gas and droplet vapor

            CALL GET_MW_RATIO(Y_INDEX,MW_RATIO,Y_IN=Y_ALL)

            ! Get actual MW of current gas for D_SOURCE

            CALL GET_MOLECULAR_WEIGHT(ZZ_GET,MW_GAS)

            ! Decide whether to evporate the entire droplet or only part of it

            BOIL_ALL: IF (Q_DOT_RAD*DT_SUBSTEP > M_DROP*H_V) THEN  ! boil it all

               M_VAP = M_DROP
               Q_RAD = M_VAP*H_V
               M_VAP = LPC%ADJUST_EVAPORATION*M_VAP

               ! Compute contribution to the divergence

               ITMP  = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_DROP)))
               H_S_B = H_SENS_Z_T(Z_INDEX,ITMP) + (TMP_DROP-REAL(ITMP,EB))*(H_SENS_Z_T(Z_INDEX,ITMP+1)-H_SENS_Z_T(Z_INDEX,ITMP))
               ITMP  = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_G)))
               H_S   = H_SENS_Z_T(Z_INDEX,ITMP) + (TMP_G-REAL(ITMP,EB))*(H_SENS_Z_T(Z_INDEX,ITMP+1)-H_SENS_Z_T(Z_INDEX,ITMP))
               DELTA_H_G = H_S_B - H_S
               D_SOURCE(II,JJ,KK) = D_SOURCE(II,JJ,KK) + (MW_GAS/MW_DROP*M_VAP/M_GAS + (M_VAP*DELTA_H_G)/H_S_G_OLD) * WGT / DT
               M_DOT_PPP(II,JJ,KK,Z_INDEX) = M_DOT_PPP(II,JJ,KK,Z_INDEX) + M_VAP*LP%RVC*WGT/DT
               LP_B1%M_DOT_G_PP_ACTUAL(Z_INDEX) = LP_B1%M_DOT_G_PP_ACTUAL(Z_INDEX) + M_VAP/(A_DROP*DT)

               ! Add energy losses and gains to overall energy budget array

               Q_DOT_8 = Q_DOT_8 - Q_RAD*WGT/DT  ! Q_PART
               Q_DOT_4 = Q_DOT_4 + M_VAP*H_S_B*WGT/DT                       ! Q_CONV
               Q_DOT_3 = Q_DOT_3 + Q_RAD*WGT/DT                             ! Q_RADI

               IF (LPC%Z_INDEX>0) M_DOT_Z = M_DOT_Z + WGT*M_VAP/DT/LPC%ADJUST_EVAPORATION

               ! Keep track of total mass evaporated in cell

               MVAP_TOT(II,JJ,KK) = MVAP_TOT(II,JJ,KK) + WGT*M_VAP

               ! Update interim gas state for subsequent droplets in the same cell

               M_GAS_NEW = M_GAS + WGT*M_VAP
               ZZ_GET2 = (M_GAS/M_GAS_NEW)*ZZ_INTERIM(II,JJ,KK,1:N_TRACKED_SPECIES)
               ZZ_GET2(Z_INDEX) = ZZ_GET2(Z_INDEX) + WGT*M_VAP/M_GAS_NEW
               CALL INTERPOLATE1D_UNIFORM(LBOUND(SS%C_P_L_BAR,1),SS%C_P_L_BAR,TMP_DROP,H_L)
               H_NEW = H_G_OLD + (H_L*TMP_DROP*M_VAP + Q_RAD*LPC%ADJUST_EVAPORATION)*WGT
               TMP_G_NEW = TMP_G
               CALL GET_TEMPERATURE(TMP_G_NEW,H_NEW/M_GAS_NEW,ZZ_GET2)
               RHO_INTERIM(II,JJ,KK) = M_GAS_NEW*LP%RVC
               ZZ_INTERIM(II,JJ,KK,1:N_TRACKED_SPECIES) = ZZ_GET2(1:N_TRACKED_SPECIES)
               TMP_INTERIM(II,JJ,KK) = MAX(TMPMIN,TMP_G_NEW)

               ! Force removal of droplet

               LP%RADIUS = 0._EB

            ELSE BOIL_ALL  ! boil only some of the liquid

               CALL INTERPOLATE1D_UNIFORM(LBOUND(SS%C_P_L,1),SS%C_P_L,TMP_DROP,C_DROP)
               CALL INTERPOLATE1D_UNIFORM(LBOUND(SS%C_P_L_BAR,1),SS%C_P_L_BAR,TMP_DROP,H_L)
               H_L = H_L*TMP_DROP
               H_D_OLD  = H_L*M_DROP
               ZZ_GET(1:N_TRACKED_SPECIES) = ZZ_INTERIM(II,JJ,KK,1:N_TRACKED_SPECIES)

               ! Compute equilibrium PARTICLE vapor mass fraction, Y_DROP, and its derivative w.r.t. PARTICLE temperature

               Y_DROP  = X_DROP/(MW_RATIO + (1._EB-MW_RATIO)*X_DROP)
               IF (Y_DROP > Y_GAS) LP_B1%B_NUMBER = (Y_DROP - Y_GAS) / MAX(DY_MIN_BLOWING,1._EB-Y_DROP)

               ! Compute temperature deriviative of the vapor mass fraction

               DHOR     = H_V_A*MW_DROP/R0
               DYDT = (MW_RATIO/(X_DROP*(1._EB-MW_RATIO)+MW_RATIO)**2) * &
                      (DHOR*X_DROP/TMP_DROP**2+(1._EB/T_BOIL_EFF-1._EB/TMP_DROP)*DH_V_A_DT*MW_DROP/R0)

               ! Set variables for heat transfer on solid

               Y_GAS_A = Y_GAS
               Y_DROP_A = Y_DROP

               SOLID_OR_GAS_PHASE_2: IF (IOR_LOC/=0 .AND. (LP%WALL_INDEX>0 .OR. LP%CFACE_INDEX>0) .AND. .NOT. SF_FIXED) THEN

                  CALL GET_FILM_PROPERTIES(1,PLATE_FILM_FACTOR,Y_DROP_A,Y_GAS_A,Z_INDEX_A,TMP_DROP,TMP_G,ZZ_GET, &
                                           PBAR(KK,PRESSURE_ZONE(II,JJ,KK)),TMP_FILM,MU_FILM,&
                                           K_FILM,CP_FILM,D_FILM,RHO_FILM,PR_FILM,SC_FILM)

                  ! Compute mcbar = rho_w a_w cp_w dx_w for first wall cell for limiting convective heat transfer

                  IF (SF%THERMAL_BC_INDEX==THERMALLY_THICK) THEN
                     RHOCBAR = 0._EB
                     ITMP = MAX(0,MIN(I_MAX_TEMP,NINT(TMP_WALL)))
                     DO NMAT=1,SF%N_MATL
                        IF (ONE_D%MATL_COMP(NMAT)%RHO(1)<=TWENTY_EPSILON_EB) CYCLE
                        RHOCBAR = RHOCBAR + ONE_D%MATL_COMP(NMAT)%RHO(1)*MATERIAL(SF%MATL_INDEX(NMAT))%C_S(ITMP)
                     ENDDO
                     IF (SF%WATER_SUPPRESSION_ACTIVE .AND. Z_INDEX==I_WATER) THEN
                        MCBAR = RHOCBAR*B1%AREA*MIN(SUM(SF%LAYER_THICKNESS(1:SF%N_LAYERS)), &
                                MAX(ONE_D%X(1)-ONE_D%X(0), SQRT(4._EB*MAX(1.E-7_EB,SF%K_SUPP_SUB/MAX(1.E3_EB,RHOCBAR))*DT)))
                     ELSE
                        MCBAR = RHOCBAR*B1%AREA*(ONE_D%X(1)-ONE_D%X(0))
                     ENDIF
                     ARRAY_CASE = 3
                     IF (MCBAR <= TWENTY_EPSILON_EB) THEN
                        MCBAR = -1._EB
                        ARRAY_CASE = 2
                     ENDIF
                  ELSEIF (SF%THERMAL_BC_INDEX==CONVECTIVE_FLUX_BC .OR. SF%THERMAL_BC_INDEX==NET_FLUX_BC) THEN
                     MCBAR = -1._EB
                     ARRAY_CASE = 1
                  ELSE
                     MCBAR = -1._EB
                     ARRAY_CASE = 2
                  ENDIF

                  ! Compute heat transfer coefficient between liquid film and solid wall, H_WALL

                  IF (LPC%HEAT_TRANSFER_COEFFICIENT_SOLID<0._EB .AND. ARRAY_CASE>1) THEN
                     LENGTH = 1._EB
                     SELECT CASE(ABS(IOR_LOC))
                        CASE(0:2) ;  VEL_LIQUID = LPC%VERTICAL_VELOCITY
                        CASE(3)   ;  VEL_LIQUID = LPC%HORIZONTAL_VELOCITY
                     END SELECT
                     RE_LIQUID = SS%DENSITY_LIQUID*VEL_LIQUID*LENGTH/SS%MU_LIQUID
                     CALL FORCED_CONVECTION_MODEL(NUSSELT_LIQUID,RE_LIQUID,SS%PR_LIQUID**ONTH,SURF_CARTESIAN)
                     H_WALL = MAX(100._EB,NUSSELT_LIQUID*SS%K_LIQUID/LENGTH)
                     IF (SF%WATER_SUPPRESSION_ACTIVE .AND. Z_INDEX==I_WATER .AND. TMP_WALL>T_BOIL_EFF) THEN
                        H_WALL = MAX(H_WALL, B2%QUENCH_FRACTION*3000._EB + (1._EB - B2%QUENCH_FRACTION)*180._EB)
                     ENDIF
                  ELSEIF (ARRAY_CASE>1) THEN
                     H_WALL = LPC%HEAT_TRANSFER_COEFFICIENT_SOLID
                  ELSE
                     H_WALL = 0._EB
                  ENDIF

                  ! Convective heat transfer coefficient between droplet/film and gas, H_HEAT
                  ! Incropera and Dewitt, Fundamentals of Heat and Mass Transfer, 7th Edition

                  LENGTH   = 1._EB
                  RE_L     = RHO_G*VEL*LENGTH/MU_FILM
                  CALL FORCED_CONVECTION_MODEL(NUSSELT,RE_L,PR_FILM**ONTH,SURF_CARTESIAN)
                  H_HEAT   = NUSSELT*K_FILM/LENGTH

                  ! Compute mass transfer coefficient

                  IF (Y_DROP<=Y_GAS) THEN
                     H_MASS = 0._EB
                  ELSE
                     CALL FORCED_CONVECTION_MODEL(SHERWOOD,RE_L,SC_FILM**ONTH,SURF_CARTESIAN)
                     !M# expressions taken from Sazhin, Prog in Energy and Comb Sci 32 (2006) 162-214
                     SELECT CASE(LPC%EVAP_MODEL)
                        CASE(RM_NO_B)
                           H_MASS   = SHERWOOD*D_FILM/LENGTH
                        CASE(RM_B,RM_LEWIS_B) !Sazhin M0 - M1
                           H_MASS   = SHERWOOD*D_FILM/LENGTH*LOG(1._EB+LP_B1%B_NUMBER)/LP_B1%B_NUMBER
                        CASE(RM_FL_LEWIS_B) !Sazhin M2
                           H_MASS   = SHERWOOD*D_FILM/LENGTH*LOG(1._EB+LP_B1%B_NUMBER)/ &
                                     (LP_B1%B_NUMBER*F_B(LP_B1%B_NUMBER))
                     END SELECT
                  ENDIF

               ELSE SOLID_OR_GAS_PHASE_2

                  CALL GET_FILM_PROPERTIES(1,SPHERE_FILM_FACTOR,Y_DROP_A,Y_GAS_A,Z_INDEX_A,TMP_DROP,TMP_G,ZZ_GET,&
                                           PBAR(KK,PRESSURE_ZONE(II,JJ,KK)),TMP_FILM,MU_FILM,&
                                           K_FILM,CP_FILM,D_FILM,RHO_FILM,PR_FILM,SC_FILM)

                  SH_FAC_GAS = 0.6_EB*SC_FILM**ONTH
                  NU_FAC_GAS = 0.6_EB*PR_FILM**ONTH
                  LENGTH = 2._EB*R_DROP
                  RE_L = RHO_FILM*VEL*LENGTH/MU_FILM
                  CALL DROPLET_H_MASS_H_HEAT_GAS(H_MASS,H_HEAT,D_FILM,K_FILM,CP_FILM,RHO_FILM,LENGTH,Y_DROP,Y_GAS,&
                                                 LP_B1%B_NUMBER,NU_FAC_GAS,SH_FAC_GAS,RE_L,TMP_FILM,ZZ_GET,Z_INDEX,&
                                                 LPC%EVAP_MODEL)
                  H_WALL   = 0._EB
                  TMP_WALL = TMPA
                  MCBAR    = -1._EB
                  ARRAY_CASE = 1

               ENDIF SOLID_OR_GAS_PHASE_2

               ! User-specified heat and mass transfer coefficients over-ride computed ones

               IF (LPC%HEAT_TRANSFER_COEFFICIENT_GAS>=0._EB) H_HEAT=LPC%HEAT_TRANSFER_COEFFICIENT_GAS
               IF (LPC%MASS_TRANSFER_COEFFICIENT>=0._EB)     H_MASS=LPC%MASS_TRANSFER_COEFFICIENT

               ! Build and solve implicit arrays for updating particle, gas, and wall temperatures

               ITMP = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_DROP)))
               H1 = H_SENS_Z_T(Z_INDEX,ITMP)+(TMP_DROP-REAL(ITMP,EB))*(H_SENS_Z_T(Z_INDEX,ITMP+1)-H_SENS_Z_T(Z_INDEX,ITMP))
               ITMP = MIN(I_MAX_TEMP-1,MAX(0,INT(TMP_G)))
               H2 = H_SENS_Z_T(Z_INDEX,ITMP)+(TMP_G-REAL(ITMP,EB))*(H_SENS_Z_T(Z_INDEX,ITMP+1)-H_SENS_Z_T(Z_INDEX,ITMP))

               AGHRHO = A_DROP*H_MASS*RHO_FILM/(1._EB+0.5_EB*LP%RVC*DT_SUBSTEP*A_DROP*WGT*H_MASS*RHO_FILM*(1._EB-Y_GAS)/RHO_G)

               DTOG = DT_SUBSTEP*WGT/(M_GAS*CP)
               DTGOG = 0.5_EB*DTOG*A_DROP*H_HEAT

               DAHVHLDY = DTOG*AGHRHO*(H1-H2)*(Y_DROP-Y_GAS)
               DADYDTHVHL=0.5_EB*DTOG*AGHRHO*(H1-H2)*DYDT

               DTOP = DT_SUBSTEP/(M_DROP*C_DROP)
               DTGOP = 0.5_EB*DTOP*A_DROP*H_HEAT

               DADYHV = DTOP*AGHRHO*H_V*(Y_DROP-Y_GAS)
               DADYDTHV=0.5_EB*DTOP*AGHRHO*DYDT*H_V

               SELECT CASE (ARRAY_CASE)
                  CASE(1) ! Gas Only
                     A_COL(1) = 1._EB+DTGOG
                     B_COL(1) = -(DTGOG+DADYDTHVHL)
                     A_COL(2) = -DTGOP
                     B_COL(2) = 1._EB+DTGOP+DADYDTHV
                     D_VEC(1) = (1._EB-DTGOG)*TMP_G+(DTGOG-DADYDTHVHL)*TMP_DROP+DAHVHLDY
                     D_VEC(2) = DTGOP*TMP_G+(1-DTGOP+DADYDTHV)*TMP_DROP-DADYHV+DTOP*Q_DOT_RAD
                     TMP_DROP_NEW = -(A_COL(2)*D_VEC(1)-A_COL(1)*D_VEC(2))/(A_COL(1)*B_COL(2)-B_COL(1)*A_COL(2))
                     TMP_G_NEW = (D_VEC(1)-B_COL(1)*TMP_DROP_NEW)/A_COL(1)
                     TMP_WALL_NEW = TMP_WALL
                  CASE(2) ! Const Temp Wall

                     DTWOP = 0.5_EB*DTOP*A_DROP*H_WALL

                     A_COL(1) = 1._EB+DTGOG
                     B_COL(1) = -(DTGOG+DADYDTHVHL)
                     A_COL(2) = -DTGOP
                     B_COL(2) = 1._EB+DTGOP+DTWOP+DADYDTHV
                     D_VEC(1) = (1._EB-DTGOG)*TMP_G+(DTGOG-DADYDTHVHL)*TMP_DROP+DAHVHLDY
                     D_VEC(2) = DTGOP*TMP_G+(1-DTGOP-DTWOP+DADYDTHV)*TMP_DROP+2._EB*DTWOP*TMP_WALL-DADYHV+DTOP*Q_DOT_RAD
                     TMP_DROP_NEW = -(A_COL(2)*D_VEC(1)-A_COL(1)*D_VEC(2))/(A_COL(1)*B_COL(2)-B_COL(1)*A_COL(2))
                     TMP_G_NEW = (D_VEC(1)-B_COL(1)*TMP_DROP_NEW)/A_COL(1)
                     TMP_WALL_NEW = TMP_WALL
                  CASE(3) ! 1D Wall

                     DTWOP = 0.5_EB*DTOP*A_DROP*H_WALL
                     DTWOW = DT_SUBSTEP*A_DROP*WGT*H_WALL/(2._EB*MCBAR)

                     A_COL(1) = 1._EB+DTGOG
                     B_COL(1) = -(DTGOG+DADYDTHVHL)
                     C_COL(1) = 0._EB
                     A_COL(2) = 0._EB
                     B_COL(2) = -DTWOW
                     C_COL(2) = 1._EB+DTWOW
                     A_COL(3) = -DTGOP
                     B_COL(3) = 1._EB+DTGOP+DTWOP+DADYDTHV
                     C_COL(3) = -DTWOP
                     D_VEC(1) = (1._EB-DTGOG)*TMP_G+(DTGOG-DADYDTHVHL)*TMP_DROP+DAHVHLDY
                     D_VEC(2) = DTWOW*TMP_DROP+(1._EB-DTWOW)*TMP_WALL
                     D_VEC(3) = DTGOP*TMP_G+(1-DTGOP-DTWOP+DADYDTHV)*TMP_DROP+DTWOP*TMP_WALL-DADYHV+DTOP*Q_DOT_RAD
                     TMP_DROP_NEW = (A_COL(1)*(D_VEC(2)*C_COL(3)-C_COL(2)*D_VEC(3))+D_VEC(1)*C_COL(2)*A_COL(3))/&
                                    (A_COL(1)*(B_COL(2)*C_COL(3)-C_COL(2)*B_COL(3))+B_COL(1)*C_COL(2)*A_COL(3))
                     TMP_WALL_NEW = (D_VEC(2)-B_COL(2)*TMP_DROP_NEW)/C_COL(2)
                     TMP_G_NEW = (D_VEC(1)-B_COL(1)*TMP_DROP_NEW)/A_COL(1)
               END SELECT
               M_VAP = MAX(0._EB,MIN(M_DROP, DT_SUBSTEP * AGHRHO * (Y_DROP-Y_GAS+0.5_EB*DYDT*(TMP_DROP_NEW-TMP_DROP))))

               ! Compute the total amount of heat extracted from the gas, wall and radiative fields

               Q_RAD      = DT_SUBSTEP*Q_DOT_RAD
               Q_CON_GAS  = DT_SUBSTEP*A_DROP*H_HEAT*0.5_EB*(TMP_G   +TMP_G_NEW   -TMP_DROP-TMP_DROP_NEW)
               Q_CON_WALL = DT_SUBSTEP*A_DROP*H_WALL*0.5_EB*(TMP_WALL+TMP_WALL_NEW-TMP_DROP-TMP_DROP_NEW)
               Q_TOT = Q_RAD+Q_CON_GAS+Q_CON_WALL
               IF (Q_TOT >= M_DROP*H_V) M_VAP = M_DROP

               ! Adjust drop temperature for variable liquid CP

               EVAP_ALL: IF (M_VAP < M_DROP) THEN
                  TMP_DROP_NEW = TMP_DROP + (Q_TOT - M_VAP * H_V)/(C_DROP * (M_DROP - M_VAP))
                  ITMP = MIN(I_MAX_TEMP,MAX(0,NINT(TMP_DROP)))
                  ITMP2 = MIN(I_BOIL,MAX(I_MELT,NINT(TMP_DROP_NEW)))
                  IF (ITMP/=ITMP2) THEN
                     C_DROP2 = SUM(SS%C_P_L(MIN(ITMP,ITMP2):MAX(ITMP,ITMP2)))/REAL(ABS(ITMP2-ITMP)+1,EB)
                     TMP_DROP_NEW = TMP_DROP + (Q_TOT - M_VAP * H_V)/(C_DROP2 * (M_DROP - M_VAP))
                  ENDIF

                  IF (TMP_DROP_NEW < TMP_MELT .AND. TMP_DROP_NEW < TMP_DROP) THEN
                     ! If the PARTICLE temperature drops below its freezing point, just reset it
                     TMP_DROP_NEW = TMP_MELT
                     Q_CON_GAS  = DT_SUBSTEP*A_DROP*H_HEAT*0.5_EB*(TMP_G   +TMP_G_NEW   -TMP_DROP-TMP_DROP_NEW)
                     Q_CON_WALL = DT_SUBSTEP*A_DROP*H_WALL*0.5_EB*(TMP_WALL+TMP_WALL_NEW-TMP_DROP-TMP_DROP_NEW)
                  ELSEIF (TMP_DROP_NEW>T_BOIL_EFF) THEN
                     ! If the PARTICLE temperature reaches boiling, use only enough energy from gas to vaporize liquid
                     ITMP = MIN(I_MAX_TEMP,MAX(0,NINT(TMP_DROP)))
                     C_DROP2 = SUM(SS%C_P_L(MIN(ITMP,I_BOIL):MAX(ITMP,I_BOIL)))/REAL(ABS(I_BOIL-ITMP)+1,EB)
                     M_VAP  = MAX(0._EB,MIN(M_DROP,(Q_TOT-M_DROP*C_DROP2*(T_BOIL_EFF-TMP_DROP))/ &
                              MAX(TWENTY_EPSILON_EB,H_V-C_DROP2*(T_BOIL_EFF-TMP_DROP))))
                     IF (M_VAP == M_DROP .AND. Q_TOT > M_VAP*H_V .AND. Q_TOT > TWENTY_EPSILON_EB) THEN
                        Q_FRAC = M_VAP*H_V/Q_TOT
                        Q_RAD = Q_RAD*Q_FRAC
                        Q_CON_GAS = Q_CON_GAS*Q_FRAC
                        Q_CON_WALL = Q_CON_WALL*Q_FRAC
                     ENDIF
                     TMP_DROP_NEW = T_BOIL_EFF
                  ENDIF
               ELSE EVAP_ALL
                  IF (Q_TOT > M_VAP*H_V .AND. Q_TOT > TWENTY_EPSILON_EB) THEN
                     Q_FRAC = M_VAP*H_V/Q_TOT
                     Q_RAD = Q_RAD*Q_FRAC
                     Q_CON_GAS = Q_CON_GAS*Q_FRAC
                     Q_CON_WALL = Q_CON_WALL*Q_FRAC
                  ENDIF
                  TMP_DROP_NEW = T_BOIL_EFF
               ENDIF EVAP_ALL

               IF (ARRAY_CASE==3) THEN
                  IF (MCBAR > TWENTY_EPSILON_EB) TMP_WALL_NEW=TMP_WALL-WGT*Q_CON_WALL/MCBAR
               ENDIF
               M_DROP = M_DROP - M_VAP

               ! Add fuel evaporation rate to running counter and adjust mass of evaporated fuel to account for different
               ! Heat of Combustion between fuel PARTICLE and gas

               M_VAP = LPC%ADJUST_EVAPORATION*M_VAP

               M_GAS_NEW = M_GAS + WGT*M_VAP
               Y_GAS_NEW = (Y_GAS*M_GAS+WGT*M_VAP)/M_GAS_NEW
               ZZ_GET2 = M_GAS/M_GAS_NEW*ZZ_GET
               ZZ_GET2(Z_INDEX) = ZZ_GET2(Z_INDEX) + WGT*M_VAP/M_GAS_NEW

               T_BOIL_EFF = SS%TMP_V
               CALL GET_EQUIL_DATA(MW_DROP,TMP_DROP_NEW,PBAR(KK,PRESSURE_ZONE(II,JJ,KK)),H_V2,H_V_A,T_BOIL_EFF,X_EQUIL,SS%H_V)
               Y_EQUIL  = X_EQUIL/(MW_RATIO + (1._EB-MW_RATIO)*X_EQUIL)

               ! Limit drop temperature decrease

               IF (TMP_DROP_NEW < 0.9999_EB*TMP_DROP .AND. 1.05_EB*Y_EQUIL < Y_GAS_NEW .AND. M_VAP > 0._EB) THEN
                  IF (Y_GAS_NEW - Y_GAS > 1.E-7_EB) THEN
                     DT_SUBSTEP = DT_SUBSTEP * 0.5_EB
                     IF (DT_SUBSTEP <= 0.00001_EB*DT) THEN
                        DT_SUBSTEP = DT_SUBSTEP * 2.0_EB
                        IF (.NOT. BTEST(PART_WARNING(IP),1)) THEN
                           IF (DO_OMP) THEN
                              !$OMP CRITICAL(PART_WARN_CRIT)
                              WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING Y_EQ < Y_G_N. Mesh: ',NM,' Particle: ',IP,' Tag: ',LP%TAG
                              !$OMP END CRITICAL(PART_WARN_CRIT)
                           ELSE
                              WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING Y_EQ < Y_G_N. Mesh: ',NM,' Particle: ',IP,' Tag: ',LP%TAG
                           ENDIF
                           PART_WARNING(IP) = IBSET(PART_WARNING(IP),1)
                        ENDIF
                     ELSE
                        CYCLE TIME_ITERATION_LOOP
                     ENDIF
                  ENDIF
               ENDIF

               ! Limit supersaturation

               IF (Y_GAS < Y_EQUIL .AND. M_VAP > 0._EB) THEN
                  IF (Y_GAS_NEW/Y_EQUIL > 1.01_EB) THEN
                     DT_SUBSTEP = DT_SUBSTEP * 0.5_EB
                     IF (DT_SUBSTEP <= 0.00001_EB*DT) THEN
                        DT_SUBSTEP = DT_SUBSTEP * 2.0_EB
                        IF (.NOT. BTEST(PART_WARNING(IP),2)) THEN
                           IF (DO_OMP) THEN
                              !$OMP CRITICAL(PART_WARN_CRIT)
                              WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING Y_G_N > Y_EQ. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                              !$OMP END CRITICAL(PART_WARN_CRIT)
                           ELSE
                              WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING Y_G_N > Y_EQ. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                           ENDIF
                           PART_WARNING(IP) = IBSET(PART_WARNING(IP),2)
                        ENDIF
                     ELSE
                     CYCLE TIME_ITERATION_LOOP
                     ENDIF
                  ENDIF
               ENDIF

               ! Update gas temperature

               CALL INTERPOLATE1D_UNIFORM(LBOUND(SS%C_P_L_BAR,1),SS%C_P_L_BAR,TMP_DROP_NEW,H_L)
               H_NEW = H_G_OLD + (H_D_OLD - M_DROP*TMP_DROP_NEW*H_L + Q_CON_WALL + Q_RAD)*WGT
               TMP_G_I = TMP_G
               TMP_G_NEW = TMP_G
               CALL GET_TEMPERATURE(TMP_G_NEW,H_NEW/M_GAS_NEW,ZZ_GET2)
               IF (TMP_G_NEW < 0._EB) THEN
                  DT_SUBSTEP = DT_SUBSTEP * 0.5_EB
                  IF (DT_SUBSTEP <= 0.00001_EB*DT) THEN
                     DT_SUBSTEP = DT_SUBSTEP * 2.0_EB
                     TMP_G_NEW = 1._EB
                     IF (.NOT. BTEST(PART_WARNING(IP),3)) THEN
                        IF (DO_OMP) THEN
                           !$OMP CRITICAL(PART_WARN_CRIT)
                           WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING TMP_G_N < 0. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                           !$OMP END CRITICAL(PART_WARN_CRIT)
                        ELSE
                           WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING TMP_G_N < 0. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                        ENDIF
                        PART_WARNING(IP) = IBSET(PART_WARNING(IP),3)
                     ENDIF
                  ELSE
                     CYCLE TIME_ITERATION_LOOP
                  ENDIF
               ENDIF

               ! Limit gas temperature change

               IF (ABS(TMP_G_NEW/TMP_G - 1._EB) > 0.05_EB) THEN
                  DT_SUBSTEP = DT_SUBSTEP * 0.5_EB
                  IF (DT_SUBSTEP <= 0.00001_EB*DT) THEN
                     DT_SUBSTEP = DT_SUBSTEP * 2.0_EB
                     IF (.NOT. BTEST(PART_WARNING(IP),4)) THEN
                        IF (DO_OMP) THEN
                           !$OMP CRITICAL(PART_WARN_CRIT)
                           WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING Delta TMP_G. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                           !$OMP END CRITICAL(PART_WARN_CRIT)
                        ELSE
                           WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING Delta TMP_G. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                        ENDIF
                        PART_WARNING(IP) = IBSET(PART_WARNING(IP),4)
                     ENDIF
                  ELSE
                     CYCLE TIME_ITERATION_LOOP
                  ENDIF
               ENDIF

               IF (TMP_G_NEW < 0.9999_EB*TMP_G .AND. TMP_G_NEW < TMP_DROP_NEW) THEN
                  DT_SUBSTEP = DT_SUBSTEP * 0.5_EB
                  IF (DT_SUBSTEP <= 0.00001_EB*DT) THEN
                     DT_SUBSTEP = DT_SUBSTEP * 2.0_EB
                     IF (.NOT. BTEST(PART_WARNING(IP),5)) THEN
                        IF (DO_OMP) THEN
                           !$OMP CRITICAL(PART_WARN_CRIT)
                           WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING TMP_G_N < TMP_D_N. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                           !$OMP END CRITICAL(PART_WARN_CRIT)
                        ELSE
                           WRITE(LU_ERR,'(A,I0,A,I0,A,I0)') 'WARNING TMP_G_N < TMP_D_N. Mesh: ',NM,'Particle: ',IP,' Tag: ',LP%TAG
                        ENDIF
                        PART_WARNING(IP) = IBSET(PART_WARNING(IP),5)
                     ENDIF
                  ELSE
                     CYCLE TIME_ITERATION_LOOP
                  ENDIF
               ENDIF

               ! Update gas cell density, temperature, and mass fractions

               RHO_INTERIM(II,JJ,KK) = M_GAS_NEW*LP%RVC
               ZZ_INTERIM(II,JJ,KK,1:N_TRACKED_SPECIES) = ZZ_GET2(1:N_TRACKED_SPECIES)
               TMP_INTERIM(II,JJ,KK) = TMP_G_NEW
               IF (IOR_LOC/=0 .AND. (LP%WALL_INDEX>0 .OR. LP%CFACE_INDEX>0) .AND. .NOT. SF_FIXED) B2%WORK1 = TMP_WALL_NEW

               ! Compute contribution to the divergence (reuse H1/H2 exact sensible enthalpy of Z_INDEX)

               H_S_B = H1
               H_S   = H2
               DELTA_H_G = H_S_B - H_S
               D_SOURCE(II,JJ,KK) = D_SOURCE(II,JJ,KK) + &
                                    (MW_GAS/MW_DROP*M_VAP/M_GAS + (M_VAP*DELTA_H_G - Q_CON_GAS)/H_S_G_OLD) * WGT / DT
               M_DOT_PPP(II,JJ,KK,Z_INDEX) = M_DOT_PPP(II,JJ,KK,Z_INDEX) + M_VAP*LP%RVC*WGT/DT
               LP_B1%M_DOT_G_PP_ACTUAL(Z_INDEX) = LP_B1%M_DOT_G_PP_ACTUAL(Z_INDEX) + M_VAP/(A_DROP*DT)

               ! Add stability checks

               IF (PARTICLE_CFL) PART_UVWMAX_LOC = MAX(PART_UVWMAX_LOC,H_MASS,H_HEAT/(RHO_G*CP))

               ! Add energy losses and gains to overall energy budget array

               Q_DOT_8 = Q_DOT_8 - (Q_CON_GAS + Q_CON_WALL + Q_RAD)*WGT/DT  ! Q_PART
               Q_DOT_4 = Q_DOT_4 + M_VAP*H_S_B*WGT/DT                       ! Q_CONV
               Q_DOT_3 = Q_DOT_3 + Q_RAD*WGT/DT                             ! Q_RADI
               Q_DOT_5 = Q_DOT_5 + Q_CON_WALL*WGT/DT                        ! Q_COND

               IF (LPC%Z_INDEX>0) M_DOT_Z = M_DOT_Z + WGT*M_VAP/DT/LPC%ADJUST_EVAPORATION

               ! Keep track of total mass evaporated in cell

               MVAP_TOT(II,JJ,KK) = MVAP_TOT(II,JJ,KK) + WGT*M_VAP

               ! Update PARTICLE quantities

               LP%RADIUS    = (M_DROP/FTPR)**ONTH
               LP_B1%TMP_F  = TMP_DROP_NEW
               LP_B1%AREA   = 4._EB*PI*LP%RADIUS**2
               LP%MASS      = M_DROP

               ! Sum convection for surfaces
               IF (LP%WALL_INDEX>0 .OR. LP%CFACE_INDEX>0) Q_CON_SUM = Q_CON_SUM + Q_CON_WALL

            ENDIF BOIL_ALL

         ENDIF KILL_RADIUS_CHECK

         ! Get out of the sub-timestep loop if the PARTICLE has evaporated completely (still deposit Q_CON_SUM to surface)

         IF (LP%RADIUS<=LPC%KILL_RADIUS) EXIT TIME_ITERATION_LOOP

         DT_SUM = DT_SUM + DT_SUBSTEP
         DT_SUBSTEP = MIN(DT-DT_SUM,DT_SUBSTEP * 1.5_EB)

      ENDDO TIME_ITERATION_LOOP

      ! Compute surface cooling

      IF (LP%WALL_INDEX>0 .OR. LP%CFACE_INDEX>0) THEN
         IF (LP%RADIUS>LPC%KILL_RADIUS) THEN
            R_DROP = LP%RADIUS
            A_DROP = WGT*PI*R_DROP**2
            B2%LP_TEMP(LPC%ARRAY_INDEX) = B2%LP_TEMP(LPC%ARRAY_INDEX) + A_DROP*0.5_EB*(TMP_DROP+TMP_DROP_NEW)
         ENDIF
         B2%LP_CPUA(LPC%ARRAY_INDEX) = B2%LP_CPUA(LPC%ARRAY_INDEX) + &
                                       (1._EB-LPC%RUNNING_AVERAGE_FACTOR_WALL)*WGT*Q_CON_SUM/(B1%AREA*DT)
      ENDIF

      IF (SOA_MODE > 0) THEN
         SOA%R(S_IDX)    = LP%RADIUS
         SOA%MASS(S_IDX) = LP%MASS
         SOA%TMP(S_IDX)  = LP_B1%TMP_F
         IF (LP_B1%AREA > 0._EB) THEN
            SOA%M_DOT_G(S_IDX) = SUM(LP_B1%M_DOT_G_PP_ACTUAL(1:N_TRACKED_SPECIES))*LP_B1%AREA
         ELSE
            SOA%M_DOT_G(S_IDX) = 0._EB
         ENDIF
      ENDIF
      ENDIF

      IF (SOA_MODE == 2) THEN
         P_IDX = P_IDX + 1
         IF (P_IDX <= P_END) THEN
            IF (SOA%RUNS_IDENTITY) THEN
               S_IDX = P_IDX
            ELSE
               S_IDX = SOA%ORD(P_IDX)
            ENDIF
            IP = SOA%LP_IDX(S_IDX)
         ELSE
            IP = 0
         ENDIF
      ELSEIF (SOA_MODE == 1) THEN
         IP = 0
      ELSEIF (USE_BUCKETS) THEN
         IP = PMET_PART_NEXT(IP)
      ELSE
         IP = 0
      ENDIF
   ENDDO PARTICLE_LOOP
ENDDO OUTER_LOOP

END SUBROUTINE PMET_PROCESS_RANGE


!> \brief Clip particle drag fluxes to plus/minus abs(u)/dt
!> \param DT Time step size (s)
!> \param NM Current mesh number

SUBROUTINE CLIP_PARTICLE_DRAG(DT,NM)

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: DT
REAL(EB), POINTER, DIMENSION(:,:,:) :: UU,VV,WW
REAL(EB) :: RDT,UODT,VODT,WODT
INTEGER :: I,J,K

CALL POINT_TO_MESH(NM)

RDT = 1._EB/DT

IF (PREDICTOR) THEN
   UU => U
   VV => V
   WW => W
ELSE
   UU => US
   VV => VS
   WW => WS
ENDIF

! Limit drag flux to plus/minus abs(u)/dt to prevent a sudden change in gas direction.

DO K=0,KBAR
   DO J=0,JBAR
      DO I=0,IBAR
         UODT = ABS(UU(I,J,K)*RDT)
         VODT = ABS(VV(I,J,K)*RDT)
         WODT = ABS(WW(I,J,K)*RDT)
         FVX_D(I,J,K) = MIN(UODT,MAX(-UODT,FVX_D(I,J,K)))
         FVY_D(I,J,K) = MIN(VODT,MAX(-VODT,FVY_D(I,J,K)))
         FVZ_D(I,J,K) = MIN(WODT,MAX(-WODT,FVZ_D(I,J,K)))
      ENDDO
   ENDDO
ENDDO

END SUBROUTINE CLIP_PARTICLE_DRAG


!> \brief Add PARTICLE momentum as a force term in momentum equation
!> \param DT Current time step (s)
!> \param NM Current mesh number

SUBROUTINE PARTICLE_MOMENTUM_TRANSFER(NM)

INTEGER, INTENT(IN) :: NM
INTEGER :: NOM,II,JJ,KK,IOR,IW,IIO,JJO,KKO
REAL(EB) :: DA_OTHER,FVX_OTHER,FVY_OTHER,FVZ_OTHER
TYPE (OMESH_TYPE), POINTER :: OM
TYPE (MESH_TYPE), POINTER :: M2
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC

CALL POINT_TO_MESH(NM)

! Add area-weighted particle drag from neighboring meshes at interpolated boundaries.

IF (NMESHES>1 .AND. CORRECTOR) THEN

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

      SELECT CASE(IOR)

         CASE( 1)

            FVX_OTHER = 0._EB
            DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
               DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
                  DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                     FVX_OTHER = FVX_OTHER + OM%FVX_D(IIO,JJO,KKO)*M2%DY(JJO)*M2%DZ(KKO)/DA_OTHER
                  ENDDO
               ENDDO
            ENDDO
            FVX_D(0,JJ,KK) = FVX_D(0,JJ,KK) + FVX_OTHER

         CASE(-1)

            FVX_OTHER = 0._EB
            DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
               DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
                  DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                     FVX_OTHER = FVX_OTHER + OM%FVX_D(IIO-1,JJO,KKO)*M2%DY(JJO)*M2%DZ(KKO)/DA_OTHER
                  ENDDO
               ENDDO
            ENDDO
            FVX_D(IBAR,JJ,KK) = FVX_D(IBAR,JJ,KK) + FVX_OTHER

         CASE( 2)

            FVY_OTHER = 0._EB
            DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
               DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
                  DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                     FVY_OTHER = FVY_OTHER + OM%FVY_D(IIO,JJO,KKO)*M2%DX(IIO)*M2%DZ(KKO)/DA_OTHER
                  ENDDO
               ENDDO
            ENDDO
            FVY_D(II,0,KK) = FVY_D(II,0,KK) + FVY_OTHER

         CASE(-2)

            FVY_OTHER = 0._EB
            DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
               DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
                  DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                     FVY_OTHER = FVY_OTHER + OM%FVY_D(IIO,JJO-1,KKO)*M2%DX(IIO)*M2%DZ(KKO)/DA_OTHER
                  ENDDO
               ENDDO
            ENDDO
            FVY_D(II,JBAR,KK) = FVY_D(II,JBAR,KK) + FVY_OTHER

         CASE( 3)

            FVZ_OTHER = 0._EB
            DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
               DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
                  DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                     FVZ_OTHER = FVZ_OTHER + OM%FVZ_D(IIO,JJO,KKO)*M2%DX(IIO)*M2%DY(JJO)/DA_OTHER
                  ENDDO
               ENDDO
            ENDDO
            FVZ_D(II,JJ,0) = FVZ_D(II,JJ,0) + FVZ_OTHER

         CASE(-3)

            FVZ_OTHER = 0._EB
            DO KKO=EWC%KKO_MIN,EWC%KKO_MAX
               DO JJO=EWC%JJO_MIN,EWC%JJO_MAX
                  DO IIO=EWC%IIO_MIN,EWC%IIO_MAX
                     FVZ_OTHER = FVZ_OTHER + OM%FVZ_D(IIO,JJO,KKO-1)*M2%DX(IIO)*M2%DY(JJO)/DA_OTHER
                  ENDDO
               ENDDO
            ENDDO
            FVZ_D(II,JJ,KBAR) = FVZ_D(II,JJ,KBAR) + FVZ_OTHER

      END SELECT

   ENDDO EXTERNAL_WALL_LOOP

ENDIF

FVX = FVX + FVX_D
FVY = FVY + FVY_D
FVZ = FVZ + FVZ_D

END SUBROUTINE PARTICLE_MOMENTUM_TRANSFER


!> \brief Remove PARTICLEs that have left the current mesh (NM) or are no longer to be tracked
!> \param T Current time (s)
!> \param NM Current mesh number

SUBROUTINE REMOVE_PARTICLES(T,NM)

INTEGER, INTENT(IN) :: NM
INTEGER :: IKILL,IP
REAL(EB), INTENT(IN) :: T
TYPE (LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP
TYPE (LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE (SURFACE_TYPE), POINTER :: SF
TYPE (MESH_TYPE), POINTER :: M,M2
TYPE (BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE (BOUNDARY_PROP1_TYPE), POINTER :: B1
TYPE (STORAGE_TYPE), POINTER :: OS
TYPE (PART_SOA_TYPE), POINTER :: SOA => NULL()
LOGICAL :: SYNC_SOA

M => MESHES(NM)
SOA => M%PART_SOA
IKILL = 0
SYNC_SOA = .FALSE.
IF (PART_SOA_ENABLED) THEN
   IF (SOA%INITIALIZED .AND. .NOT. SOA%DIRTY) THEN
      IF (SOA%N < NLP) THEN
         CALL PART_SOA_APPEND_TAIL(M, PART_SOA_SORT_MODE)
      ELSEIF (SOA%N > NLP) THEN
         SOA%DIRTY = .TRUE.
      ENDIF
      SYNC_SOA = (.NOT. SOA%DIRTY .AND. SOA%N == NLP)
   ENDIF
ENDIF

PARTICLE_LOOP: DO IP=1,NLP

   WEED_LOOP: DO

      IF (IP>NLP-IKILL) EXIT PARTICLE_LOOP

      LP  => M%LAGRANGIAN_PARTICLE(IP)
      LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
      BC  => M%BOUNDARY_COORD(LP%BC_INDEX)
      SF  => SURFACE(LPC%SURF_INDEX)

      ! Ignore HVAC particles

      IF (LPC%DUCT_PARTICLE) CYCLE PARTICLE_LOOP

      ! Remove particles explicitly marked dead/extracted (+/-1e6 sentinel) before periodic wrap or MPI transfer

      IF (ABS(BC%X)>0.5E6_EB .OR. ABS(BC%Y)>0.5E6_EB .OR. ABS(BC%Z)>0.5E6_EB) THEN
         CALL ADD_TO_PARTICLE_SEND_BUFFER(.TRUE.)
         CYCLE WEED_LOOP
      ENDIF

      ! Remove particles that are too small

      IF (LPC%SOLID_PARTICLE .AND. SF%THERMAL_BC_INDEX==THERMALLY_THICK) THEN
         B1 => M%BOUNDARY_PROP1(LP%B1_INDEX)
         IF (B1%BURNAWAY) THEN
            CALL ADD_TO_PARTICLE_SEND_BUFFER(.TRUE.)
            CYCLE WEED_LOOP
         ENDIF
      ENDIF

      IF (LPC%LIQUID_DROPLET) THEN
         IF (LP%RADIUS<=LPC%KILL_RADIUS) THEN
            CALL ADD_TO_PARTICLE_SEND_BUFFER(.TRUE.)
            CYCLE WEED_LOOP
         ENDIF
      ENDIF

      ! Remove particles that are too old

      IF (T-LP%T_INSERT > LPC%LIFETIME) THEN
         CALL ADD_TO_PARTICLE_SEND_BUFFER(.TRUE.)
         CYCLE WEED_LOOP
      ENDIF

      ! Remove particles that have left the active mesh

      IF (BC%X>XS .AND. BC%X<XF .AND. &
          BC%Y>YS .AND. BC%Y<YF .AND. &
          BC%Z>ZS .AND. BC%Z<ZF) CYCLE PARTICLE_LOOP

      ! Replace all other particles

      CALL ADD_TO_PARTICLE_SEND_BUFFER(.FALSE.)

   ENDDO WEED_LOOP

ENDDO PARTICLE_LOOP

NLP = NLP - IKILL
IF (SYNC_SOA .AND. IKILL > 0) THEN
   SOA%CELLS_CHANGED = .TRUE.
   SOA%RUNS_VALID    = .FALSE.
   SOA%RUNS_IDENTITY = .FALSE.
ENDIF

CONTAINS


!> \brief Determine if the given particle is now in another mesh, and if so, pack it into the SEND_BUFFER

SUBROUTINE ADD_TO_PARTICLE_SEND_BUFFER(DELETE_ONLY)

USE MEMORY_FUNCTIONS, ONLY: REALLOCATE_STORAGE_ARRAYS,NULLIFY_PARTICLE,PACK_PARTICLE
LOGICAL, INTENT(IN) :: DELETE_ONLY
INTEGER :: MM,NOM,S_WRAP,S_DEL,S_MOV,S_LAST,LAST_IP,II_W,JJ_W,KK_W

! Skip periodic wrapping and MPI transfer for dead/evaporated/expired/extracted particles

IF (.NOT. DELETE_ONLY) THEN

   ! Check to see if the particle has entered another mesh (NOM)

   NOM = 0

   SEARCH_LOOP: DO MM=1,N_NEIGHBORING_MESHES
      M2=>MESHES(NEIGHBORING_MESH(MM))
      IF (BC%X>=M2%XS .AND. BC%X<=M2%XF .AND.  &
          BC%Y>=M2%YS .AND. BC%Y<=M2%YF .AND.  &
          BC%Z>=M2%ZS .AND. BC%Z<=M2%ZF) THEN
         NOM = NEIGHBORING_MESH(MM)
         EXIT SEARCH_LOOP
      ENDIF
   ENDDO SEARCH_LOOP

   ! Don't remove particles that just cycle in a periodic domain

   IF (PERIODIC_DOMAIN_X) THEN
      IF (BC%X>=XF_MAX) THEN
         BC%X = BC%X - (XF_MAX- XS_MIN)
         IF (SYNC_SOA) THEN
            S_WRAP = SOA%SOA_POS(IP)
            IF (S_WRAP > 0) THEN
               SOA%X(S_WRAP) = BC%X
               II_W = SOA%I_CELL(S_WRAP)
               CALL LOCATE_AXIS_INCREMENTAL(BC%X, M%X, M%IBAR, II_W)
               SOA%I_CELL(S_WRAP) = II_W
               SOA%KEY(S_WRAP) = PART_CELL_KEY(II_W, SOA%J_CELL(S_WRAP), SOA%K_CELL(S_WRAP), &
                                               M%IBAR, M%JBAR, M%KBAR, PART_SOA_SORT_MODE)
               SOA%CELLS_CHANGED = .TRUE. ; SOA%RUNS_VALID = .FALSE.
            ENDIF
         ENDIF
         RETURN
      ENDIF
      IF (BC%X<=XS_MIN) THEN
         BC%X = BC%X + (XF_MAX- XS_MIN)
         IF (SYNC_SOA) THEN
            S_WRAP = SOA%SOA_POS(IP)
            IF (S_WRAP > 0) THEN
               SOA%X(S_WRAP) = BC%X
               II_W = SOA%I_CELL(S_WRAP)
               CALL LOCATE_AXIS_INCREMENTAL(BC%X, M%X, M%IBAR, II_W)
               SOA%I_CELL(S_WRAP) = II_W
               SOA%KEY(S_WRAP) = PART_CELL_KEY(II_W, SOA%J_CELL(S_WRAP), SOA%K_CELL(S_WRAP), &
                                               M%IBAR, M%JBAR, M%KBAR, PART_SOA_SORT_MODE)
               SOA%CELLS_CHANGED = .TRUE. ; SOA%RUNS_VALID = .FALSE.
            ENDIF
         ENDIF
         RETURN
      ENDIF
   ENDIF

   IF (PERIODIC_DOMAIN_Y) THEN
      IF (BC%Y>=YF_MAX) THEN
         BC%Y = BC%Y - (YF_MAX- YS_MIN)
         IF (SYNC_SOA) THEN
            S_WRAP = SOA%SOA_POS(IP)
            IF (S_WRAP > 0) THEN
               SOA%Y(S_WRAP) = BC%Y
               JJ_W = SOA%J_CELL(S_WRAP)
               CALL LOCATE_AXIS_INCREMENTAL(BC%Y, M%Y, M%JBAR, JJ_W)
               SOA%J_CELL(S_WRAP) = JJ_W
               SOA%KEY(S_WRAP) = PART_CELL_KEY(SOA%I_CELL(S_WRAP), JJ_W, SOA%K_CELL(S_WRAP), &
                                               M%IBAR, M%JBAR, M%KBAR, PART_SOA_SORT_MODE)
               SOA%CELLS_CHANGED = .TRUE. ; SOA%RUNS_VALID = .FALSE.
            ENDIF
         ENDIF
         RETURN
      ENDIF
      IF (BC%Y<=YS_MIN) THEN
         BC%Y = BC%Y + (YF_MAX- YS_MIN)
         IF (SYNC_SOA) THEN
            S_WRAP = SOA%SOA_POS(IP)
            IF (S_WRAP > 0) THEN
               SOA%Y(S_WRAP) = BC%Y
               JJ_W = SOA%J_CELL(S_WRAP)
               CALL LOCATE_AXIS_INCREMENTAL(BC%Y, M%Y, M%JBAR, JJ_W)
               SOA%J_CELL(S_WRAP) = JJ_W
               SOA%KEY(S_WRAP) = PART_CELL_KEY(SOA%I_CELL(S_WRAP), JJ_W, SOA%K_CELL(S_WRAP), &
                                               M%IBAR, M%JBAR, M%KBAR, PART_SOA_SORT_MODE)
               SOA%CELLS_CHANGED = .TRUE. ; SOA%RUNS_VALID = .FALSE.
            ENDIF
         ENDIF
         RETURN
      ENDIF
   ENDIF

   IF (PERIODIC_DOMAIN_Z) THEN
      IF (BC%Z>=ZF_MAX) THEN
         BC%Z = BC%Z - (ZF_MAX- ZS_MIN)
         IF (SYNC_SOA) THEN
            S_WRAP = SOA%SOA_POS(IP)
            IF (S_WRAP > 0) THEN
               SOA%Z(S_WRAP) = BC%Z
               KK_W = SOA%K_CELL(S_WRAP)
               CALL LOCATE_AXIS_INCREMENTAL(BC%Z, M%Z, M%KBAR, KK_W)
               SOA%K_CELL(S_WRAP) = KK_W
               SOA%KEY(S_WRAP) = PART_CELL_KEY(SOA%I_CELL(S_WRAP), SOA%J_CELL(S_WRAP), KK_W, &
                                               M%IBAR, M%JBAR, M%KBAR, PART_SOA_SORT_MODE)
               SOA%CELLS_CHANGED = .TRUE. ; SOA%RUNS_VALID = .FALSE.
            ENDIF
         ENDIF
         RETURN
      ENDIF
      IF (BC%Z<=ZS_MIN) THEN
         BC%Z = BC%Z + (ZF_MAX- ZS_MIN)
         IF (SYNC_SOA) THEN
            S_WRAP = SOA%SOA_POS(IP)
            IF (S_WRAP > 0) THEN
               SOA%Z(S_WRAP) = BC%Z
               KK_W = SOA%K_CELL(S_WRAP)
               CALL LOCATE_AXIS_INCREMENTAL(BC%Z, M%Z, M%KBAR, KK_W)
               SOA%K_CELL(S_WRAP) = KK_W
               SOA%KEY(S_WRAP) = PART_CELL_KEY(SOA%I_CELL(S_WRAP), SOA%J_CELL(S_WRAP), KK_W, &
                                               M%IBAR, M%JBAR, M%KBAR, PART_SOA_SORT_MODE)
               SOA%CELLS_CHANGED = .TRUE. ; SOA%RUNS_VALID = .FALSE.
            ENDIF
         ENDIF
         RETURN
      ENDIF
   ENDIF

   ! For particles that have entered another mesh (NOM), add them to the "orphanage"

   IF (NOM/=0 .AND. NOM/=NM) THEN

      OS => OMESH(NOM)%PARTICLE_SEND_BUFFER
      IF (OS%N_REALS+LPC%N_REALS>OS%N_REALS_DIM) THEN
         CALL REALLOCATE_STORAGE_ARRAYS(OS,N_REALS=OS%N_REALS_DIM,N_REALS_NEW=OS%N_REALS_DIM+10*LPC%N_REALS)
         OS%N_REALS_DIM = OS%N_REALS_DIM + 10*LPC%N_REALS
      ENDIF
      IF (OS%N_INTEGERS+LPC%N_INTEGERS>OS%N_INTEGERS_DIM) THEN
         CALL REALLOCATE_STORAGE_ARRAYS(OS,N_INTEGERS=OS%N_INTEGERS_DIM,N_INTEGERS_NEW=OS%N_INTEGERS_DIM+10*LPC%N_INTEGERS)
         OS%N_INTEGERS_DIM = OS%N_INTEGERS_DIM + 10*LPC%N_INTEGERS
      ENDIF
      IF (OS%N_LOGICALS+LPC%N_LOGICALS>OS%N_LOGICALS_DIM) THEN
         CALL REALLOCATE_STORAGE_ARRAYS(OS,N_LOGICALS=OS%N_LOGICALS_DIM,N_LOGICALS_NEW=OS%N_LOGICALS_DIM+10*LPC%N_LOGICALS)
         OS%N_LOGICALS_DIM = OS%N_LOGICALS_DIM + 10*LPC%N_LOGICALS
      ENDIF

      OS%N_ITEMS = OS%N_ITEMS + 1
      CALL PACK_PARTICLE(NM,OS,LP,LP%CLASS_INDEX,OS%N_REALS,OS%N_INTEGERS,OS%N_LOGICALS,UNPACK_IT=.FALSE.,COUNT_ONLY=.FALSE.,&
                         CHECK_BOUNDS=.FALSE.)

   ENDIF

ENDIF

! Copy last particle into the slot of the vacated particle. Zero out the last particle.

CALL NULLIFY_PARTICLE(NM,IP)

M%LAGRANGIAN_PARTICLE(IP) = M%LAGRANGIAN_PARTICLE(NLP-IKILL)

M%LAGRANGIAN_PARTICLE(NLP-IKILL)%BC_INDEX = 0
M%LAGRANGIAN_PARTICLE(NLP-IKILL)%OD_INDEX = 0
M%LAGRANGIAN_PARTICLE(NLP-IKILL)%B1_INDEX = 0
M%LAGRANGIAN_PARTICLE(NLP-IKILL)%B2_INDEX = 0
M%LAGRANGIAN_PARTICLE(NLP-IKILL)%BR_INDEX = 0

IF (SYNC_SOA) THEN
   LAST_IP = NLP - IKILL
   S_DEL   = SOA%SOA_POS(IP)
   S_LAST  = SOA%N
   IF (S_DEL > 0 .AND. S_LAST > 0) THEN
      IF (SOA%WALL_IDX(S_DEL) > 0 .OR. SOA%CFACE_IDX(S_DEL) > 0) SOA%N_SURFACE = MAX(0, SOA%N_SURFACE - 1)
      IF (IP == LAST_IP) THEN
         SOA%SOA_POS(IP) = 0
         IF (S_DEL /= S_LAST) THEN
            CALL PART_SOA_COPY_SLOT(SOA, S_DEL, S_LAST)
            SOA%SOA_POS(SOA%LP_IDX(S_DEL)) = S_DEL
         ENDIF
         SOA%N = S_LAST - 1
      ELSE
         S_MOV = SOA%SOA_POS(LAST_IP)
         IF (S_MOV > 0) THEN
            SOA%LP_IDX(S_MOV)    = IP
            SOA%SOA_POS(IP)      = S_MOV
            SOA%SOA_POS(LAST_IP) = 0
            IF (S_DEL /= S_LAST) THEN
               CALL PART_SOA_COPY_SLOT(SOA, S_DEL, S_LAST)
               SOA%SOA_POS(SOA%LP_IDX(S_DEL)) = S_DEL
            ENDIF
            SOA%N = S_LAST - 1
         ELSE
            SOA%DIRTY = .TRUE.
            SYNC_SOA  = .FALSE.
         ENDIF
      ENDIF
   ELSE
      SOA%DIRTY = .TRUE.
      SYNC_SOA  = .FALSE.
   ENDIF
ENDIF

IKILL = IKILL + 1

END SUBROUTINE ADD_TO_PARTICLE_SEND_BUFFER

END SUBROUTINE REMOVE_PARTICLES


!> \brief Remove the oldest particle of class LPC_INDEX and move particle NLP into its place.
!> \param NM Current mesh number
!> \param LPC_INDEX Particle class index
!> \param NLP Index of the newest Lagrangian particle that is to replace the oldest
!> \param LP_INDEX Index of the oldest particle that is replaced by the newest

SUBROUTINE REMOVE_OLDEST_PARTICLE(NM,LPC_INDEX,NLP,LP_INDEX)
USE MEMORY_FUNCTIONS, ONLY: NULLIFY_PARTICLE
INTEGER, INTENT(IN) :: NM,LPC_INDEX,NLP
INTEGER, INTENT(OUT) :: LP_INDEX
INTEGER :: IP,TAG_MIN,EVICT_CLASS
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP

! Look for the oldest particle of this class

LP_INDEX = 0
TAG_MIN = HUGE(NLP)
EVICT_CLASS = LPC_INDEX

DO IP=1,MESHES(NM)%NLP
   LP => MESHES(NM)%LAGRANGIAN_PARTICLE(IP)
   IF (LP%CLASS_INDEX/=LPC_INDEX) CYCLE
   IF (LP%TAG>0 .AND. LP%TAG<TAG_MIN) THEN
       TAG_MIN = LP%TAG
       LP_INDEX = IP
       IF (TAG_MIN<=MESHES(NM)%PARTICLE_LAST(LPC_INDEX)) EXIT
   ENDIF
ENDDO

! Fallback: if no particles of LPC_INDEX exist in this mesh, evict the globally oldest non-duct particle

IF (LP_INDEX==0) THEN
   TAG_MIN = HUGE(NLP)
   DO IP=1,MESHES(NM)%NLP
      LP => MESHES(NM)%LAGRANGIAN_PARTICLE(IP)
      IF (LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)%DUCT_PARTICLE) CYCLE
      IF (LP%TAG>0 .AND. LP%TAG<TAG_MIN) THEN
         TAG_MIN = LP%TAG
         LP_INDEX = IP
         EVICT_CLASS = LP%CLASS_INDEX
      ENDIF
   ENDDO
ENDIF

IF (LP_INDEX==0) RETURN

! Move the last LAGRANGIAN_PARTICLE into the slot left open after removing the oldest LAGRANGIAN_PARTICLE

CALL NULLIFY_PARTICLE(NM,LP_INDEX)

IF (LP_INDEX/=NLP) MESHES(NM)%LAGRANGIAN_PARTICLE(LP_INDEX) = MESHES(NM)%LAGRANGIAN_PARTICLE(NLP)
MESHES(NM)%PARTICLE_LAST(EVICT_CLASS) = TAG_MIN + NMESHES

MESHES(NM)%LAGRANGIAN_PARTICLE(NLP)%BC_INDEX = 0
MESHES(NM)%LAGRANGIAN_PARTICLE(NLP)%OD_INDEX = 0
MESHES(NM)%LAGRANGIAN_PARTICLE(NLP)%B1_INDEX = 0
MESHES(NM)%LAGRANGIAN_PARTICLE(NLP)%B2_INDEX = 0
MESHES(NM)%LAGRANGIAN_PARTICLE(NLP)%BR_INDEX = 0
IF (PART_SOA_ENABLED) MESHES(NM)%PART_SOA%DIRTY = .TRUE.

END SUBROUTINE REMOVE_OLDEST_PARTICLE

!> \brief Return reciprocal of particle-containing cell volume
!> \param NM Current mesh number
!> \param IIG gas phase cell index
!> \param JJG gas phase cell index
!> \param KKG gas phase cell index
!> \param RVC reciprocal of cell volume

SUBROUTINE GET_RVC(NM,IIG,JJG,KKG,RVC)

INTEGER, INTENT(IN) :: IIG,JJG,KKG,NM
INTEGER :: ICC
REAL(EB), INTENT(OUT) :: RVC

RVC = MESHES(NM)%RDX(IIG)*MESHES(NM)%RRN(IIG)*MESHES(NM)%RDY(JJG)*MESHES(NM)%RDZ(KKG)
IF (CC_IBM) THEN
   ICC = MESHES(NM)%CCVAR(IIG,JJG,KKG,CC_IDCC)
   IF (ICC>0) RVC = 1/SUM(MESHES(NM)%CUT_CELL(ICC)%VOLUME(:))
ENDIF

END SUBROUTINE GET_RVC


!> \brief Initialize opt-in SoA / Morton cell-sort controls from runtime environment variables

SUBROUTINE PART_SOA_INIT_CONFIG()

CHARACTER(LEN=64) :: ENV_VAL
INTEGER :: ENV_LEN, ENV_STAT, IVAL, IOS
CHARACTER(LEN=16) :: MODE_STR

IF (PART_SOA_CONFIG_INIT) RETURN

PART_SOA_ENABLED       = .FALSE.
PART_SOA_SORT_INTERVAL = 16
PART_SOA_SORT_MODE     = PART_SORT_MORTON

CALL GET_ENVIRONMENT_VARIABLE('FDS_PART_SOA', ENV_VAL, LENGTH=ENV_LEN, STATUS=ENV_STAT)
IF (ENV_STAT == 0 .AND. ENV_LEN > 0) THEN
   MODE_STR = TRIM(ADJUSTL(ENV_VAL(1:MIN(ENV_LEN,16))))
   IF (MODE_STR == '1' .OR. MODE_STR == 'true' .OR. MODE_STR == 'TRUE' .OR. &
       MODE_STR == 'on' .OR. MODE_STR == 'ON' .OR. MODE_STR == 'yes' .OR. MODE_STR == 'YES') THEN
      PART_SOA_ENABLED = .TRUE.
   ENDIF
ENDIF

CALL GET_ENVIRONMENT_VARIABLE('FDS_PART_SORT_INTERVAL', ENV_VAL, LENGTH=ENV_LEN, STATUS=ENV_STAT)
IF (ENV_STAT == 0 .AND. ENV_LEN > 0) THEN
   READ(ENV_VAL(1:ENV_LEN), *, IOSTAT=IOS) IVAL
   IF (IOS == 0 .AND. IVAL >= 1) PART_SOA_SORT_INTERVAL = IVAL
ENDIF

CALL GET_ENVIRONMENT_VARIABLE('FDS_PART_SORT_MODE', ENV_VAL, LENGTH=ENV_LEN, STATUS=ENV_STAT)
IF (ENV_STAT == 0 .AND. ENV_LEN > 0) THEN
   MODE_STR = TRIM(ADJUSTL(ENV_VAL(1:MIN(ENV_LEN,16))))
   IF (MODE_STR == 'linear' .OR. MODE_STR == 'LINEAR') THEN
      PART_SOA_SORT_MODE = PART_SORT_LINEAR
   ELSE
      PART_SOA_SORT_MODE = PART_SORT_MORTON
   ENDIF
ENDIF

PART_SOA_CONFIG_INIT = .TRUE.

END SUBROUTINE PART_SOA_INIT_CONFIG


!> \brief Spread lowest 10 bits of V into bits 0, 3, 6, ..., 27 for 3D Morton Z-order interleaving

PURE INTEGER FUNCTION PART1BY2_10(V)
INTEGER, INTENT(IN) :: V
INTEGER :: X
X = IAND(V, 1023)
X = IAND(IOR(X, ISHFT(X, 16)), 50331903)   ! 0x030000FF
X = IAND(IOR(X, ISHFT(X,  8)), 50393103)   ! 0x0300F00F
X = IAND(IOR(X, ISHFT(X,  4)), 51130563)   ! 0x030C30C3
X = IAND(IOR(X, ISHFT(X,  2)), 153391689)  ! 0x09249249
PART1BY2_10 = X
END FUNCTION PART1BY2_10


!> \brief Portable 30-bit 3D Morton (Z-order) space-filling curve key (10 bits per axis)

PURE INTEGER FUNCTION MORTON3D_KEY(I, J, K)
INTEGER, INTENT(IN) :: I, J, K
MORTON3D_KEY = IOR(PART1BY2_10(I), IOR(ISHFT(PART1BY2_10(J), 1), ISHFT(PART1BY2_10(K), 2)))
END FUNCTION MORTON3D_KEY


!> \brief Compute 30-bit Morton or linear cell sorting key for cell (II, JJ, KK)

PURE INTEGER FUNCTION PART_CELL_KEY(II, JJ, KK, IBAR_L, JBAR_L, KBAR_L, SORT_MODE)
INTEGER, INTENT(IN) :: II, JJ, KK, IBAR_L, JBAR_L, KBAR_L, SORT_MODE
IF (II < 1 .OR. II > IBAR_L .OR. JJ < 1 .OR. JJ > JBAR_L .OR. KK < 1 .OR. KK > KBAR_L) THEN
   IF (SORT_MODE == PART_SORT_MORTON .AND. IBAR_L <= 1022 .AND. JBAR_L <= 1022 .AND. KBAR_L <= 1022) THEN
      IF (IBAR_L <= 64 .AND. JBAR_L <= 64 .AND. KBAR_L <= 64) THEN
         PART_CELL_KEY = 262144       ! 2^18 (keeps Morton radix sort to 2 passes!)
      ELSE
         PART_CELL_KEY = 1073741823   ! 2^30 - 1 (exterior tail)
      ENDIF
   ELSE
      PART_CELL_KEY = IBAR_L * JBAR_L * KBAR_L
   ENDIF
   RETURN
ENDIF
IF (SORT_MODE == PART_SORT_MORTON .AND. IBAR_L <= 1022 .AND. JBAR_L <= 1022 .AND. KBAR_L <= 1022) THEN
   PART_CELL_KEY = MORTON3D_KEY(II - 1, JJ - 1, KK - 1)
ELSE
   PART_CELL_KEY = ((KK - 1) * JBAR_L + (JJ - 1)) * IBAR_L + (II - 1)
ENDIF
END FUNCTION PART_CELL_KEY


!> \brief O(1) incremental neighbor-plane cell locator with O(log N) binary search fallback on >1-cell jumps

PURE SUBROUTINE LOCATE_AXIS_INCREMENTAL(POS, X_FACE, NBAR, IDX)
REAL(EB), INTENT(IN)    :: POS
INTEGER,  INTENT(IN)    :: NBAR
REAL(EB), INTENT(IN)    :: X_FACE(0:NBAR)
INTEGER,  INTENT(INOUT) :: IDX
INTEGER :: LO, HI, MID

IF (IDX >= 1 .AND. IDX <= NBAR) THEN
   IF (POS >= X_FACE(IDX-1)) THEN
      IF (POS < X_FACE(IDX)) RETURN
      IF (IDX < NBAR) THEN
         IF (POS < X_FACE(IDX+1)) THEN
            IDX = IDX + 1
            RETURN
         ENDIF
      ELSE
         IDX = NBAR + 1
         RETURN
      ENDIF
   ELSE
      IF (IDX > 1) THEN
         IF (POS >= X_FACE(IDX-2)) THEN
            IDX = IDX - 1
            RETURN
         ENDIF
      ELSE
         IDX = 0
         RETURN
      ENDIF
   ENDIF
ENDIF

IF (POS < X_FACE(0)) THEN
   IDX = 0
   RETURN
ENDIF
IF (POS >= X_FACE(NBAR)) THEN
   IDX = NBAR + 1
   RETURN
ENDIF

LO = 1
HI = NBAR
DO WHILE (LO < HI)
   MID = ISHFT(LO + HI, -1)
   IF (POS < X_FACE(MID)) THEN
      HI = MID
   ELSE
      LO = MID + 1
   ENDIF
ENDDO
IDX = LO
END SUBROUTINE LOCATE_AXIS_INCREMENTAL


!> \brief O(1) incremental 3D cell tracking (replaces CELLSI/J/K table lookup with L1-resident face planes)

PURE SUBROUTINE GET_IJK_INCREMENTAL(XP, YP, ZP, X_FACE, Y_FACE, Z_FACE, XC_ARR, YC_ARR, ZC_ARR, &
                                    IBAR_L, JBAR_L, KBAR_L, II, JJ, KK, XI, YJ, ZK)
REAL(EB), INTENT(IN)    :: XP, YP, ZP
INTEGER,  INTENT(IN)    :: IBAR_L, JBAR_L, KBAR_L
REAL(EB), INTENT(IN)    :: X_FACE(0:IBAR_L), Y_FACE(0:JBAR_L), Z_FACE(0:KBAR_L)
REAL(EB), INTENT(IN)    :: XC_ARR(0:IBAR_L+1), YC_ARR(0:JBAR_L+1), ZC_ARR(0:KBAR_L+1)
INTEGER,  INTENT(INOUT) :: II, JJ, KK
REAL(EB), INTENT(OUT)   :: XI, YJ, ZK

CALL LOCATE_AXIS_INCREMENTAL(XP, X_FACE, IBAR_L, II)
CALL LOCATE_AXIS_INCREMENTAL(YP, Y_FACE, JBAR_L, JJ)
CALL LOCATE_AXIS_INCREMENTAL(ZP, Z_FACE, KBAR_L, KK)

IF (II >= 1 .AND. II <= IBAR_L) THEN
   IF (XP >= XC_ARR(II)) THEN
      XI = REAL(II - 1, EB) + 0.75_EB
   ELSE
      XI = REAL(II - 1, EB) + 0.25_EB
   ENDIF
ELSEIF (II == 0) THEN
   XI = -0.9_EB
ELSE
   XI = REAL(IBAR_L, EB) + 0.9_EB
ENDIF

IF (JJ >= 1 .AND. JJ <= JBAR_L) THEN
   IF (YP >= YC_ARR(JJ)) THEN
      YJ = REAL(JJ - 1, EB) + 0.75_EB
   ELSE
      YJ = REAL(JJ - 1, EB) + 0.25_EB
   ENDIF
ELSEIF (JJ == 0) THEN
   YJ = -0.9_EB
ELSE
   YJ = REAL(JBAR_L, EB) + 0.9_EB
ENDIF

IF (KK >= 1 .AND. KK <= KBAR_L) THEN
   IF (ZP >= ZC_ARR(KK)) THEN
      ZK = REAL(KK - 1, EB) + 0.75_EB
   ELSE
      ZK = REAL(KK - 1, EB) + 0.25_EB
   ENDIF
ELSEIF (KK == 0) THEN
   ZK = -0.9_EB
ELSE
   ZK = REAL(KBAR_L, EB) + 0.9_EB
ENDIF
END SUBROUTINE GET_IJK_INCREMENTAL


!> \brief Geometric resize helpers for persistent SoA arrays (preserving 1:KEEP_N)

SUBROUTINE PART_SOA_GROW_REAL(ARR, NEW_CAP, KEEP_N)
REAL(EB), ALLOCATABLE, INTENT(INOUT) :: ARR(:)
INTEGER, INTENT(IN) :: NEW_CAP, KEEP_N
REAL(EB), ALLOCATABLE :: TMP_A(:)
ALLOCATE(TMP_A(NEW_CAP))
IF (KEEP_N > 0 .AND. ALLOCATED(ARR)) TMP_A(1:KEEP_N) = ARR(1:KEEP_N)
CALL MOVE_ALLOC(TMP_A, ARR)
END SUBROUTINE PART_SOA_GROW_REAL

SUBROUTINE PART_SOA_GROW_INT(ARR, NEW_CAP, KEEP_N, ZERO_TAIL)
INTEGER, ALLOCATABLE, INTENT(INOUT) :: ARR(:)
INTEGER, INTENT(IN) :: NEW_CAP, KEEP_N
LOGICAL, INTENT(IN), OPTIONAL :: ZERO_TAIL
INTEGER, ALLOCATABLE :: TMP_A(:)
ALLOCATE(TMP_A(NEW_CAP))
IF (KEEP_N > 0 .AND. ALLOCATED(ARR)) TMP_A(1:KEEP_N) = ARR(1:KEEP_N)
IF (PRESENT(ZERO_TAIL)) THEN
   IF (ZERO_TAIL .AND. NEW_CAP > KEEP_N) TMP_A(KEEP_N+1:NEW_CAP) = 0
ENDIF
CALL MOVE_ALLOC(TMP_A, ARR)
END SUBROUTINE PART_SOA_GROW_INT

SUBROUTINE PART_SOA_GROW_LOG(ARR, NEW_CAP, KEEP_N)
LOGICAL, ALLOCATABLE, INTENT(INOUT) :: ARR(:)
INTEGER, INTENT(IN) :: NEW_CAP, KEEP_N
LOGICAL, ALLOCATABLE :: TMP_A(:)
ALLOCATE(TMP_A(NEW_CAP))
IF (KEEP_N > 0 .AND. ALLOCATED(ARR)) TMP_A(1:KEEP_N) = ARR(1:KEEP_N)
CALL MOVE_ALLOC(TMP_A, ARR)
END SUBROUTINE PART_SOA_GROW_LOG


!> \brief Ensure persistent SoA buffers hold at least REQ_N particles (geometric 2x growth)

SUBROUTINE PART_SOA_ENSURE_CAP(SOA, REQ_N, REQ_POS)
TYPE(PART_SOA_TYPE), INTENT(INOUT) :: SOA
INTEGER, INTENT(IN) :: REQ_N, REQ_POS
INTEGER :: NEW_CAP, KEEP_N

IF (REQ_N > SOA%CAP) THEN
   NEW_CAP = MAX(256, SOA%CAP)
   DO WHILE (NEW_CAP < REQ_N)
      NEW_CAP = NEW_CAP * 2
   ENDDO
   KEEP_N = SOA%N
   CALL PART_SOA_GROW_REAL(SOA%X,        NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%Y,        NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%Z,        NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%U,        NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%V,        NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%W,        NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%R,        NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%MASS,     NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%TMP,      NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%PWT,      NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%RVC,      NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%M_DOT_G,  NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_REAL(SOA%T_INSERT, NEW_CAP, KEEP_N)

   CALL PART_SOA_GROW_INT(SOA%I_CELL,    NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%J_CELL,    NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%K_CELL,    NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%LP_IDX,    NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%KEY,       NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%CLASS_IDX, NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%BC_IDX,    NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%B1_IDX,    NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%IOR,       NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%WALL_IDX,  NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%CFACE_IDX, NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_INT(SOA%TAG,       NEW_CAP, KEEP_N)
   CALL PART_SOA_GROW_LOG(SOA%PATH_PART, NEW_CAP, KEEP_N)

   ! Scratch and run-index buffers (do not need preserving across grow)
   IF (ALLOCATED(SOA%KEY_TMP))      DEALLOCATE(SOA%KEY_TMP)
   IF (ALLOCATED(SOA%ORD))          DEALLOCATE(SOA%ORD)
   IF (ALLOCATED(SOA%ORD_TMP))      DEALLOCATE(SOA%ORD_TMP)
   IF (ALLOCATED(SOA%I_TMP))        DEALLOCATE(SOA%I_TMP)
   IF (ALLOCATED(SOA%R_TMP))        DEALLOCATE(SOA%R_TMP)
   IF (ALLOCATED(SOA%L_TMP))        DEALLOCATE(SOA%L_TMP)
   IF (ALLOCATED(SOA%RUN_START))    DEALLOCATE(SOA%RUN_START)
   IF (ALLOCATED(SOA%RUN_I))        DEALLOCATE(SOA%RUN_I)
   IF (ALLOCATED(SOA%RUN_J))        DEALLOCATE(SOA%RUN_J)
   IF (ALLOCATED(SOA%RUN_K))        DEALLOCATE(SOA%RUN_K)
   IF (ALLOCATED(SOA%RUN_HAS_DRAG)) DEALLOCATE(SOA%RUN_HAS_DRAG)
   IF (ALLOCATED(SOA%K_RUN_ORDER))  DEALLOCATE(SOA%K_RUN_ORDER)
   IF (ALLOCATED(SOA%PART_WARNING)) DEALLOCATE(SOA%PART_WARNING)
   IF (ALLOCATED(SOA%GPU_FLAG))     DEALLOCATE(SOA%GPU_FLAG)

   ALLOCATE(SOA%KEY_TMP(NEW_CAP), SOA%ORD(NEW_CAP), SOA%ORD_TMP(NEW_CAP), &
            SOA%I_TMP(NEW_CAP), SOA%R_TMP(NEW_CAP), SOA%L_TMP(NEW_CAP), &
            SOA%RUN_START(NEW_CAP+1), SOA%RUN_I(NEW_CAP), SOA%RUN_J(NEW_CAP), SOA%RUN_K(NEW_CAP), &
            SOA%RUN_HAS_DRAG(NEW_CAP), SOA%K_RUN_ORDER(NEW_CAP), &
            SOA%PART_WARNING(NEW_CAP), SOA%GPU_FLAG(NEW_CAP))
   SOA%CAP = NEW_CAP
   SOA%RUNS_VALID = .FALSE.
ENDIF

IF (REQ_POS > SOA%SOA_POS_CAP) THEN
   NEW_CAP = MAX(256, SOA%SOA_POS_CAP)
   DO WHILE (NEW_CAP < REQ_POS)
      NEW_CAP = NEW_CAP * 2
   ENDDO
   CALL PART_SOA_GROW_INT(SOA%SOA_POS, NEW_CAP, SOA%SOA_POS_CAP, ZERO_TAIL=.TRUE.)
   SOA%SOA_POS_CAP = NEW_CAP
ENDIF
END SUBROUTINE PART_SOA_ENSURE_CAP


!> \brief Ensure per-run lock-free drag buffers hold at least REQ_RUNS cell runs (MT + PARTICLE_DRAG only)

SUBROUTINE PART_SOA_ENSURE_RUN_DRAG_CAP(SOA, REQ_RUNS)
TYPE(PART_SOA_TYPE), INTENT(INOUT) :: SOA
INTEGER, INTENT(IN) :: REQ_RUNS
INTEGER :: NEW_CAP

IF (REQ_RUNS <= SOA%RUN_CAP) RETURN
NEW_CAP = MAX(256, SOA%RUN_CAP)
DO WHILE (NEW_CAP < REQ_RUNS)
   NEW_CAP = NEW_CAP * 2
ENDDO
IF (ALLOCATED(SOA%RUN_FVX)) DEALLOCATE(SOA%RUN_FVX)
IF (ALLOCATED(SOA%RUN_FVY)) DEALLOCATE(SOA%RUN_FVY)
IF (ALLOCATED(SOA%RUN_FVZ)) DEALLOCATE(SOA%RUN_FVZ)
ALLOCATE(SOA%RUN_FVX(-1:0,-1:1,-1:1,NEW_CAP), &
         SOA%RUN_FVY(-1:1,-1:0,-1:1,NEW_CAP), &
         SOA%RUN_FVZ(-1:1,-1:1,-1:0,NEW_CAP))
SOA%RUN_CAP = NEW_CAP
END SUBROUTINE PART_SOA_ENSURE_RUN_DRAG_CAP


!> \brief Populate one SoA slot S from LAGRANGIAN_PARTICLE(IP)

SUBROUTINE PART_SOA_LOAD_SLOT(M, S, IP, SORT_MODE)
TYPE(MESH_TYPE), TARGET, INTENT(INOUT) :: M
INTEGER, INTENT(IN) :: S, IP, SORT_MODE
TYPE(PART_SOA_TYPE), POINTER :: SOA
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
INTEGER :: II, JJ, KK

SOA => M%PART_SOA
LP  => M%LAGRANGIAN_PARTICLE(IP)
BC  => M%BOUNDARY_COORD(LP%BC_INDEX)

II = BC%IIG ; JJ = BC%JJG ; KK = BC%KKG
CALL LOCATE_AXIS_INCREMENTAL(BC%X, M%X, M%IBAR, II)
CALL LOCATE_AXIS_INCREMENTAL(BC%Y, M%Y, M%JBAR, JJ)
CALL LOCATE_AXIS_INCREMENTAL(BC%Z, M%Z, M%KBAR, KK)

SOA%X(S)         = BC%X
SOA%Y(S)         = BC%Y
SOA%Z(S)         = BC%Z
SOA%U(S)         = LP%U
SOA%V(S)         = LP%V
SOA%W(S)         = LP%W
SOA%R(S)         = LP%RADIUS
SOA%MASS(S)      = LP%MASS
SOA%PWT(S)       = LP%PWT
SOA%RVC(S)       = LP%RVC
SOA%T_INSERT(S)  = LP%T_INSERT
SOA%I_CELL(S)    = II
SOA%J_CELL(S)    = JJ
SOA%K_CELL(S)    = KK
SOA%LP_IDX(S)    = IP
SOA%KEY(S)       = PART_CELL_KEY(II, JJ, KK, M%IBAR, M%JBAR, M%KBAR, SORT_MODE)
SOA%CLASS_IDX(S) = LP%CLASS_INDEX
SOA%BC_IDX(S)    = LP%BC_INDEX
SOA%B1_IDX(S)    = LP%B1_INDEX
SOA%IOR(S)       = BC%IOR
SOA%WALL_IDX(S)  = LP%WALL_INDEX
SOA%CFACE_IDX(S) = LP%CFACE_INDEX
SOA%TAG(S)       = LP%TAG
SOA%PATH_PART(S) = LP%PATH_PARTICLE

IF (LP%B1_INDEX > 0) THEN
   B1 => M%BOUNDARY_PROP1(LP%B1_INDEX)
   SOA%TMP(S) = B1%TMP_F
   IF (ALLOCATED(B1%M_DOT_G_PP_ACTUAL)) THEN
      SOA%M_DOT_G(S) = SUM(B1%M_DOT_G_PP_ACTUAL(1:N_TRACKED_SPECIES))*B1%AREA
   ELSE
      SOA%M_DOT_G(S) = 0._EB
   ENDIF
ELSE
   SOA%TMP(S)     = TMPA
   SOA%M_DOT_G(S) = 0._EB
ENDIF

SOA%SOA_POS(IP) = S
IF (LP%WALL_INDEX > 0 .OR. LP%CFACE_INDEX > 0) SOA%N_SURFACE = SOA%N_SURFACE + 1
END SUBROUTINE PART_SOA_LOAD_SLOT


!> \brief Copy one SoA slot S_SRC into S_DST (for O(1) swap-removal)

SUBROUTINE PART_SOA_COPY_SLOT(SOA, S_DST, S_SRC)
TYPE(PART_SOA_TYPE), INTENT(INOUT) :: SOA
INTEGER, INTENT(IN) :: S_DST, S_SRC
SOA%X(S_DST)         = SOA%X(S_SRC)
SOA%Y(S_DST)         = SOA%Y(S_SRC)
SOA%Z(S_DST)         = SOA%Z(S_SRC)
SOA%U(S_DST)         = SOA%U(S_SRC)
SOA%V(S_DST)         = SOA%V(S_SRC)
SOA%W(S_DST)         = SOA%W(S_SRC)
SOA%R(S_DST)         = SOA%R(S_SRC)
SOA%MASS(S_DST)      = SOA%MASS(S_SRC)
SOA%TMP(S_DST)       = SOA%TMP(S_SRC)
SOA%PWT(S_DST)       = SOA%PWT(S_SRC)
SOA%RVC(S_DST)       = SOA%RVC(S_SRC)
SOA%M_DOT_G(S_DST)   = SOA%M_DOT_G(S_SRC)
SOA%T_INSERT(S_DST)  = SOA%T_INSERT(S_SRC)
SOA%I_CELL(S_DST)    = SOA%I_CELL(S_SRC)
SOA%J_CELL(S_DST)    = SOA%J_CELL(S_SRC)
SOA%K_CELL(S_DST)    = SOA%K_CELL(S_SRC)
SOA%LP_IDX(S_DST)    = SOA%LP_IDX(S_SRC)
SOA%KEY(S_DST)       = SOA%KEY(S_SRC)
SOA%CLASS_IDX(S_DST) = SOA%CLASS_IDX(S_SRC)
SOA%BC_IDX(S_DST)    = SOA%BC_IDX(S_SRC)
SOA%B1_IDX(S_DST)    = SOA%B1_IDX(S_SRC)
SOA%IOR(S_DST)       = SOA%IOR(S_SRC)
SOA%WALL_IDX(S_DST)  = SOA%WALL_IDX(S_SRC)
SOA%CFACE_IDX(S_DST) = SOA%CFACE_IDX(S_SRC)
SOA%TAG(S_DST)       = SOA%TAG(S_SRC)
SOA%PATH_PART(S_DST) = SOA%PATH_PART(S_SRC)
END SUBROUTINE PART_SOA_COPY_SLOT


!> \brief Incrementally append newly inserted or MPI-received particles (SOA%N+1 .. M%NLP)

SUBROUTINE PART_SOA_APPEND_TAIL(M, SORT_MODE)
TYPE(MESH_TYPE), TARGET, INTENT(INOUT) :: M
INTEGER, INTENT(IN) :: SORT_MODE
TYPE(PART_SOA_TYPE), POINTER :: SOA
INTEGER :: OLD_N, IP, S

SOA => M%PART_SOA
OLD_N = SOA%N
IF (M%NLP <= OLD_N) RETURN

CALL PART_SOA_ENSURE_CAP(SOA, M%NLP, MAX(M%NLP, M%NLPDIM))
DO IP = OLD_N + 1, M%NLP
   S = IP
   CALL PART_SOA_LOAD_SLOT(M, S, IP, SORT_MODE)
ENDDO
SOA%N = M%NLP
SOA%CELLS_CHANGED = .TRUE.
SOA%RUNS_VALID    = .FALSE.
SOA%RUNS_IDENTITY = .FALSE.
END SUBROUTINE PART_SOA_APPEND_TAIL


!> \brief Strict O(N) Morton 3-pass 10-bit LSD radix sort (or linear counting/radix sort) producing ORD(1:N)

SUBROUTINE PART_SOA_SORT_INDEX(SOA, N, SORT_MODE, IS_ALREADY_SORTED)
TYPE(PART_SOA_TYPE), INTENT(INOUT) :: SOA
INTEGER, INTENT(IN)  :: N, SORT_MODE
LOGICAL, INTENT(OUT) :: IS_ALREADY_SORTED
INTEGER :: S, D, KVAL, MAX_KEY, N_PASSES, SUM_P, CNT, POS, REQ_H
INTEGER :: HIST(0:1023)

IS_ALREADY_SORTED = .TRUE.
IF (N <= 1) THEN
   IF (N == 1) SOA%ORD(1) = 1
   RETURN
ENDIF

MAX_KEY = SOA%KEY(1)
DO S = 2, N
   KVAL = SOA%KEY(S)
   IF (KVAL > MAX_KEY) MAX_KEY = KVAL
   IF (KVAL < SOA%KEY(S-1)) IS_ALREADY_SORTED = .FALSE.
ENDDO

IF (IS_ALREADY_SORTED) THEN
   DO S = 1, N
      SOA%ORD(S) = S
   ENDDO
   RETURN
ENDIF

! Linear mode direct 1-pass counting sort when cell range fits compactly
IF (SORT_MODE == PART_SORT_LINEAR .AND. MAX_KEY >= 0 .AND. MAX_KEY <= 65536) THEN
   IF (.NOT. ALLOCATED(SOA%LIN_HIST)) THEN
      REQ_H = MAX(1024, MAX_KEY)
      ALLOCATE(SOA%LIN_HIST(0:REQ_H))
   ELSEIF (UBOUND(SOA%LIN_HIST, 1) < MAX_KEY) THEN
      REQ_H = MAX_KEY
      DEALLOCATE(SOA%LIN_HIST)
      ALLOCATE(SOA%LIN_HIST(0:REQ_H))
   ENDIF
   SOA%LIN_HIST(0:MAX_KEY) = 0
   DO S = 1, N
      D = SOA%KEY(S)
      SOA%LIN_HIST(D) = SOA%LIN_HIST(D) + 1
   ENDDO
   SUM_P = 1
   DO D = 0, MAX_KEY
      CNT = SOA%LIN_HIST(D)
      SOA%LIN_HIST(D) = SUM_P
      SUM_P = SUM_P + CNT
   ENDDO
   DO S = 1, N
      D = SOA%KEY(S)
      POS = SOA%LIN_HIST(D)
      SOA%ORD(POS) = S
      SOA%LIN_HIST(D) = POS + 1
   ENDDO
   RETURN
ENDIF

! Morton 3D Z-order (or large-mesh linear) 10-bit LSD radix sort: 1, 2, or 3 passes (strict O(N))
IF (MAX_KEY < 1024) THEN
   N_PASSES = 1
ELSEIF (MAX_KEY < 1048576) THEN
   N_PASSES = 2
ELSE
   N_PASSES = 3
ENDIF

! Pass 1: bits 0..9
HIST = 0
DO S = 1, N
   D = IAND(SOA%KEY(S), 1023)
   HIST(D) = HIST(D) + 1
ENDDO
SUM_P = 1
DO D = 0, 1023
   CNT = HIST(D)
   HIST(D) = SUM_P
   SUM_P = SUM_P + CNT
ENDDO

IF (N_PASSES == 1) THEN
   DO S = 1, N
      D = IAND(SOA%KEY(S), 1023)
      POS = HIST(D)
      SOA%ORD(POS) = S
      HIST(D) = POS + 1
   ENDDO
   RETURN
ENDIF

DO S = 1, N
   KVAL = SOA%KEY(S)
   D = IAND(KVAL, 1023)
   POS = HIST(D)
   SOA%ORD_TMP(POS) = S
   SOA%KEY_TMP(POS) = KVAL
   HIST(D) = POS + 1
ENDDO

! Pass 2: bits 10..19
HIST = 0
DO S = 1, N
   D = IAND(ISHFT(SOA%KEY_TMP(S), -10), 1023)
   HIST(D) = HIST(D) + 1
ENDDO
SUM_P = 1
DO D = 0, 1023
   CNT = HIST(D)
   HIST(D) = SUM_P
   SUM_P = SUM_P + CNT
ENDDO

IF (N_PASSES == 2) THEN
   DO S = 1, N
      D = IAND(ISHFT(SOA%KEY_TMP(S), -10), 1023)
      POS = HIST(D)
      SOA%ORD(POS) = SOA%ORD_TMP(S)
      HIST(D) = POS + 1
   ENDDO
   RETURN
ENDIF

DO S = 1, N
   KVAL = SOA%KEY_TMP(S)
   D = IAND(ISHFT(KVAL, -10), 1023)
   POS = HIST(D)
   SOA%ORD(POS)   = SOA%ORD_TMP(S)
   SOA%I_TMP(POS) = KVAL
   HIST(D) = POS + 1
ENDDO

! Pass 3: bits 20..29 (preserve SOA%KEY intact for index-only sorts)
HIST = 0
DO S = 1, N
   D = IAND(ISHFT(SOA%I_TMP(S), -20), 1023)
   HIST(D) = HIST(D) + 1
ENDDO
SUM_P = 1
DO D = 0, 1023
   CNT = HIST(D)
   HIST(D) = SUM_P
   SUM_P = SUM_P + CNT
ENDDO
DO S = 1, N
   D = IAND(ISHFT(SOA%I_TMP(S), -20), 1023)
   POS = HIST(D)
   SOA%ORD_TMP(POS) = SOA%ORD(S)
   HIST(D) = POS + 1
ENDDO
SOA%ORD(1:N) = SOA%ORD_TMP(1:N)
END SUBROUTINE PART_SOA_SORT_INDEX


!> \brief Permute all contiguous SoA arrays into ORD(1:N) order and update SOA_POS reverse map

SUBROUTINE PART_SOA_PERMUTE_BY_ORD(SOA, N)
TYPE(PART_SOA_TYPE), INTENT(INOUT) :: SOA
INTEGER, INTENT(IN) :: N
INTEGER :: S

DO S = 1, N ; SOA%R_TMP(S) = SOA%X(SOA%ORD(S))        ; ENDDO ; SOA%X(1:N)        = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%Y(SOA%ORD(S))        ; ENDDO ; SOA%Y(1:N)        = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%Z(SOA%ORD(S))        ; ENDDO ; SOA%Z(1:N)        = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%U(SOA%ORD(S))        ; ENDDO ; SOA%U(1:N)        = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%V(SOA%ORD(S))        ; ENDDO ; SOA%V(1:N)        = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%W(SOA%ORD(S))        ; ENDDO ; SOA%W(1:N)        = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%R(SOA%ORD(S))        ; ENDDO ; SOA%R(1:N)        = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%MASS(SOA%ORD(S))     ; ENDDO ; SOA%MASS(1:N)     = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%TMP(SOA%ORD(S))      ; ENDDO ; SOA%TMP(1:N)      = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%PWT(SOA%ORD(S))      ; ENDDO ; SOA%PWT(1:N)      = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%RVC(SOA%ORD(S))      ; ENDDO ; SOA%RVC(1:N)      = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%M_DOT_G(SOA%ORD(S))  ; ENDDO ; SOA%M_DOT_G(1:N)  = SOA%R_TMP(1:N)
DO S = 1, N ; SOA%R_TMP(S) = SOA%T_INSERT(SOA%ORD(S)) ; ENDDO ; SOA%T_INSERT(1:N) = SOA%R_TMP(1:N)

DO S = 1, N ; SOA%I_TMP(S) = SOA%I_CELL(SOA%ORD(S))    ; ENDDO ; SOA%I_CELL(1:N)    = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%J_CELL(SOA%ORD(S))    ; ENDDO ; SOA%J_CELL(1:N)    = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%K_CELL(SOA%ORD(S))    ; ENDDO ; SOA%K_CELL(1:N)    = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%LP_IDX(SOA%ORD(S))    ; ENDDO ; SOA%LP_IDX(1:N)    = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%KEY(SOA%ORD(S))       ; ENDDO ; SOA%KEY(1:N)       = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%CLASS_IDX(SOA%ORD(S)) ; ENDDO ; SOA%CLASS_IDX(1:N) = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%BC_IDX(SOA%ORD(S))    ; ENDDO ; SOA%BC_IDX(1:N)    = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%B1_IDX(SOA%ORD(S))    ; ENDDO ; SOA%B1_IDX(1:N)    = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%IOR(SOA%ORD(S))       ; ENDDO ; SOA%IOR(1:N)       = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%WALL_IDX(SOA%ORD(S))  ; ENDDO ; SOA%WALL_IDX(1:N)  = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%CFACE_IDX(SOA%ORD(S)) ; ENDDO ; SOA%CFACE_IDX(1:N) = SOA%I_TMP(1:N)
DO S = 1, N ; SOA%I_TMP(S) = SOA%TAG(SOA%ORD(S))       ; ENDDO ; SOA%TAG(1:N)       = SOA%I_TMP(1:N)

DO S = 1, N ; SOA%L_TMP(S) = SOA%PATH_PART(SOA%ORD(S)) ; ENDDO ; SOA%PATH_PART(1:N) = SOA%L_TMP(1:N)

DO S = 1, N
   SOA%SOA_POS(SOA%LP_IDX(S)) = S
ENDDO
END SUBROUTINE PART_SOA_PERMUTE_BY_ORD


!> \brief Build exact contiguous same-cell run boundaries RUN_START(1:N_RUNS+1) from sorted order

SUBROUTINE PART_SOA_BUILD_RUNS(SOA, N, IDENTITY)
TYPE(PART_SOA_TYPE), INTENT(INOUT) :: SOA
INTEGER, INTENT(IN) :: N
LOGICAL, INTENT(IN) :: IDENTITY
INTEGER :: P, S, II, JJ, KK, PREV_I, PREV_J, PREV_K, NR

IF (N <= 0) THEN
   SOA%N_RUNS = 0
   SOA%RUN_START(1) = 1
   SOA%RUNS_VALID = .TRUE.
   SOA%RUNS_IDENTITY = IDENTITY
   RETURN
ENDIF

NR = 0
PREV_I = -999999 ; PREV_J = -999999 ; PREV_K = -999999
IF (IDENTITY) THEN
   DO P = 1, N
      II = SOA%I_CELL(P) ; JJ = SOA%J_CELL(P) ; KK = SOA%K_CELL(P)
      IF (II /= PREV_I .OR. JJ /= PREV_J .OR. KK /= PREV_K) THEN
         NR = NR + 1
         SOA%RUN_START(NR) = P
         SOA%RUN_I(NR) = II ; SOA%RUN_J(NR) = JJ ; SOA%RUN_K(NR) = KK
         PREV_I = II ; PREV_J = JJ ; PREV_K = KK
      ENDIF
   ENDDO
ELSE
   DO P = 1, N
      S = SOA%ORD(P)
      II = SOA%I_CELL(S) ; JJ = SOA%J_CELL(S) ; KK = SOA%K_CELL(S)
      IF (II /= PREV_I .OR. JJ /= PREV_J .OR. KK /= PREV_K) THEN
         NR = NR + 1
         SOA%RUN_START(NR) = P
         SOA%RUN_I(NR) = II ; SOA%RUN_J(NR) = JJ ; SOA%RUN_K(NR) = KK
         PREV_I = II ; PREV_J = JJ ; PREV_K = KK
      ENDIF
   ENDDO
ENDIF
SOA%RUN_START(NR + 1) = N + 1
SOA%N_RUNS        = NR
SOA%RUNS_VALID    = .TRUE.
SOA%RUNS_IDENTITY = IDENTITY
END SUBROUTINE PART_SOA_BUILD_RUNS


!> \brief Synchronize persistent SoA workspace with LAGRANGIAN_PARTICLE(1:NLP) and perform periodic O(N) cell sort

SUBROUTINE PART_SOA_PREPARE(NM, NEED_EXACT_RUNS, DO_TICK)
INTEGER, INTENT(IN) :: NM
LOGICAL, INTENT(IN) :: NEED_EXACT_RUNS, DO_TICK
TYPE(MESH_TYPE), POINTER :: M
TYPE(PART_SOA_TYPE), POINTER :: SOA
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1
INTEGER :: IP, S, N_L, SORT_MODE
LOGICAL :: DO_FULL_REBUILD, DO_FULL_SORT, IS_ALREADY_SORTED

M => MESHES(NM)
SOA => M%PART_SOA
N_L = M%NLP
SORT_MODE = PART_SOA_SORT_MODE

IF (N_L <= 0) THEN
   SOA%N = 0 ; SOA%N_RUNS = 0 ; SOA%N_SURFACE = 0
   SOA%RUNS_VALID = .TRUE. ; SOA%RUNS_IDENTITY = .TRUE.
   RETURN
ENDIF

IF (DO_TICK) SOA%STEP_COUNTER = SOA%STEP_COUNTER + 1

! Detect external mutation / first-time / restart / eviction
DO_FULL_REBUILD = (.NOT. SOA%INITIALIZED .OR. SOA%DIRTY .OR. SOA%N > N_L)
IF (.NOT. DO_FULL_REBUILD .AND. SOA%N > 0) THEN
   IF (SOA%LP_IDX(1) < 1 .OR. SOA%LP_IDX(1) > N_L) THEN
      DO_FULL_REBUILD = .TRUE.
   ELSEIF (SOA%TAG(1) /= M%LAGRANGIAN_PARTICLE(SOA%LP_IDX(1))%TAG) THEN
      DO_FULL_REBUILD = .TRUE.
   ENDIF
ENDIF

IF (DO_FULL_REBUILD) THEN
   CALL PART_SOA_ENSURE_CAP(SOA, N_L, MAX(N_L, M%NLPDIM))
   SOA%SOA_POS(1:SOA%SOA_POS_CAP) = 0
   SOA%N_SURFACE = 0
   DO IP = 1, N_L
      CALL PART_SOA_LOAD_SLOT(M, IP, IP, SORT_MODE)
   ENDDO
   SOA%N             = N_L
   SOA%INITIALIZED   = .TRUE.
   SOA%DIRTY         = .FALSE.
   SOA%CELLS_CHANGED = .TRUE.
   SOA%RUNS_VALID    = .FALSE.
   SOA%RUNS_IDENTITY = .FALSE.
ELSE
   IF (N_L > SOA%N) CALL PART_SOA_APPEND_TAIL(M, SORT_MODE)
   ! Refresh solid-particle mass/radius/temperature/pyrolysis flux potentially modified by WALL_BC
   IF (SOLID_PARTICLES) THEN
      DO S = 1, SOA%N
         IF (.NOT. LAGRANGIAN_PARTICLE_CLASS(SOA%CLASS_IDX(S))%SOLID_PARTICLE) CYCLE
         LP => M%LAGRANGIAN_PARTICLE(SOA%LP_IDX(S))
         SOA%R(S)    = LP%RADIUS
         SOA%MASS(S) = LP%MASS
         IF (LP%B1_INDEX > 0) THEN
            B1 => M%BOUNDARY_PROP1(LP%B1_INDEX)
            SOA%TMP(S) = B1%TMP_F
            IF (ALLOCATED(B1%M_DOT_G_PP_ACTUAL)) THEN
               SOA%M_DOT_G(S) = SUM(B1%M_DOT_G_PP_ACTUAL(1:N_TRACKED_SPECIES))*B1%AREA
            ELSE
               SOA%M_DOT_G(S) = 0._EB
            ENDIF
         ENDIF
      ENDDO
   ENDIF
ENDIF

! Trigger full SoA Morton/linear reorder on initial build, periodic interval, or significant NLP growth
DO_FULL_SORT = DO_FULL_REBUILD .OR. &
               (SOA%STEP_COUNTER <= 1) .OR. &
               (MOD(SOA%STEP_COUNTER, PART_SOA_SORT_INTERVAL) == 0 .AND. SOA%CELLS_CHANGED) .OR. &
               (N_L >= SOA%LAST_SORT_NLP + MAX(256, ISHFT(SOA%LAST_SORT_NLP, -3)))

IF (DO_FULL_SORT) THEN
   CALL PART_SOA_SORT_INDEX(SOA, N_L, SORT_MODE, IS_ALREADY_SORTED)
   IF (.NOT. IS_ALREADY_SORTED) CALL PART_SOA_PERMUTE_BY_ORD(SOA, N_L)
   CALL PART_SOA_BUILD_RUNS(SOA, N_L, .TRUE.)
   SOA%CELLS_CHANGED = .FALSE.
   SOA%LAST_SORT_NLP = N_L
ELSEIF (NEED_EXACT_RUNS) THEN
   IF (.NOT. SOA%RUNS_VALID .OR. SOA%CELLS_CHANGED) THEN
      CALL PART_SOA_SORT_INDEX(SOA, N_L, SORT_MODE, IS_ALREADY_SORTED)
      CALL PART_SOA_BUILD_RUNS(SOA, N_L, IS_ALREADY_SORTED)
   ENDIF
ENDIF
END SUBROUTINE PART_SOA_PREPARE


!> \brief Initialize per-thread lock-free overflow buffers for rare cross-cell ITER>=2 drag deposits

SUBROUTINE PART_OVF_INIT(N_THREADS)
INTEGER, INTENT(IN) :: N_THREADS
INTEGER :: T_ID
IF (.NOT. ALLOCATED(PART_OVF_THREADS)) THEN
   ALLOCATE(PART_OVF_THREADS(0:N_THREADS-1))
ELSEIF (SIZE(PART_OVF_THREADS) < N_THREADS) THEN
   DEALLOCATE(PART_OVF_THREADS)
   ALLOCATE(PART_OVF_THREADS(0:N_THREADS-1))
ENDIF
DO T_ID = 0, N_THREADS - 1
   PART_OVF_THREADS(T_ID)%COUNT = 0
ENDDO
END SUBROUTINE PART_OVF_INIT


!> \brief Append one 2x2x2 cross-cell drag deposit to calling thread's private overflow buffer

SUBROUTINE PART_OVF_PUSH(TID, AXIS, IL, JL, KL, DFV_BLK)
INTEGER, INTENT(IN)  :: TID, AXIS, IL, JL, KL
REAL(EB), INTENT(IN) :: DFV_BLK(2,2,2)
INTEGER :: NEW_CAP, K_OLD, IDX
INTEGER,  ALLOCATABLE :: IA_T(:)
REAL(EB), ALLOCATABLE :: DF_T(:,:,:,:)

ASSOCIATE(OV => PART_OVF_THREADS(TID))
   IF (OV%COUNT >= OV%CAP) THEN
      K_OLD = OV%COUNT
      NEW_CAP = MAX(64, OV%CAP * 2)
      ALLOCATE(IA_T(NEW_CAP))
      IF (K_OLD > 0) IA_T(1:K_OLD) = OV%AXIS(1:K_OLD)
      CALL MOVE_ALLOC(IA_T, OV%AXIS)
      ALLOCATE(IA_T(NEW_CAP))
      IF (K_OLD > 0) IA_T(1:K_OLD) = OV%IL(1:K_OLD)
      CALL MOVE_ALLOC(IA_T, OV%IL)
      ALLOCATE(IA_T(NEW_CAP))
      IF (K_OLD > 0) IA_T(1:K_OLD) = OV%JL(1:K_OLD)
      CALL MOVE_ALLOC(IA_T, OV%JL)
      ALLOCATE(IA_T(NEW_CAP))
      IF (K_OLD > 0) IA_T(1:K_OLD) = OV%KL(1:K_OLD)
      CALL MOVE_ALLOC(IA_T, OV%KL)
      ALLOCATE(DF_T(2,2,2,NEW_CAP))
      IF (K_OLD > 0) DF_T(:,:,:,1:K_OLD) = OV%DFV(:,:,:,1:K_OLD)
      CALL MOVE_ALLOC(DF_T, OV%DFV)
      OV%CAP = NEW_CAP
   ENDIF
   IDX = OV%COUNT + 1
   OV%COUNT          = IDX
   OV%AXIS(IDX)      = AXIS
   OV%IL(IDX)        = IL
   OV%JL(IDX)        = JL
   OV%KL(IDX)        = KL
   OV%DFV(:,:,:,IDX) = DFV_BLK
END ASSOCIATE
END SUBROUTINE PART_OVF_PUSH


!> \brief Cell-sorted SoA particle advection, SIMD gas-phase drag, and lock-free OpenMP drag scatter

SUBROUTINE MOVE_PARTICLES_SOA(T, DT, NM)

USE COMPLEX_GEOMETRY, ONLY: CC_CGSC, CC_GASPHASE
USE MATH_FUNCTIONS, ONLY: GRAVITY_VECTOR
USE APPLE_GPU, ONLY: APPLE_PART_MOVE_GAS

REAL(EB), INTENT(IN) :: T, DT
INTEGER,  INTENT(IN) :: NM
TYPE(MESH_TYPE), POINTER :: M
TYPE(PART_SOA_TYPE), POINTER :: SOA
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
INTEGER :: N_THREADS_PART, CI, R, P1, P2, IR, JR, KR, K_TGT, DK, K_SRC, IDX, TID, IO, IL_O, JL_O, KL_O
INTEGER :: SURF_DELTA_ALL, SURF_DELTA_LOC, RUN_CHUNK
INTEGER :: LPC_FAST_MODE(1:MAX(1,N_LAGRANGIAN_CLASSES))
LOGICAL :: LPC_NEED_UTANG(1:MAX(1,N_LAGRANGIAN_CLASSES))
INTEGER :: K_CNT(0:KBAR+1)
REAL(EB) :: PART_UVWMAX_LOC, G_CONST(3)
REAL(EB) :: LOC_FVX(-1:0,-1:1,-1:1), LOC_FVY(-1:1,-1:0,-1:1), LOC_FVZ(-1:1,-1:1,-1:0)
LOGICAL :: CONST_GRAV, HAS_DRAG, CELLS_CHANGED_ALL, CELLS_CHANGED_LOC, HAD_GPU_MOVED

M   => MESHES(NM)
SOA => M%PART_SOA

N_THREADS_PART = 1
!$ N_THREADS_PART = OMP_GET_MAX_THREADS()
PART_OMP_ACTIVE = (NLP >= 256 .AND. N_THREADS_PART > 1)

CALL PART_SOA_PREPARE(NM, NEED_EXACT_RUNS=PART_OMP_ACTIVE, DO_TICK=(.NOT. SOA%PMET_DID_TICK))
SOA%PMET_DID_TICK = .FALSE.

CALL APPLE_PART_MOVE_GAS(NM, T, DT, SOA%GPU_FLAG(1:NLP), CC_GASPHASE, CC_CGSC)
HAD_GPU_MOVED = ANY(SOA%GPU_FLAG(1:NLP))

! Classify each Lagrangian class for inline fast-path vs general fallback
DO CI = 1, N_LAGRANGIAN_CLASSES
   LPC => LAGRANGIAN_PARTICLE_CLASS(CI)
   LPC_FAST_MODE(CI) = 0
   LPC_NEED_UTANG(CI) = (.NOT. LPC%LIQUID_DROPLET) .OR. &
                        ANY(LPC%QUANTITIES_INDEX(1:LPC%N_QUANTITIES) == 101)
   IF (LPC%MASSLESS_TRACER .OR. LPC%MASSLESS_TARGET .OR. LPC%DUCT_PARTICLE) CYCLE
   IF (LPC%TURBULENT_DISPERSION .OR. LPC%BREAKUP .OR. LPC%EMBER_PARTICLE) CYCLE
   IF (LPC%DRAG_LAW /= SPHERE_DRAG .AND. LPC%DRAG_LAW /= USER_DRAG) CYCLE
   IF (LPC%STATIC) THEN
      LPC_FAST_MODE(CI) = 2
   ELSEIF (LPC%LIQUID_DROPLET .AND. .NOT. AEROSOL_SCRUBBING) THEN
      LPC_FAST_MODE(CI) = 1
   ENDIF
ENDDO

IF (SPATIAL_GRAVITY_VARIATION) THEN
   CONST_GRAV = .FALSE.
   G_CONST = GVEC
ELSE
   CONST_GRAV = .TRUE.
   G_CONST = GRAVITY_VECTOR(T, 0._EB)
ENDIF

PART_UVWMAX_LOC   = 0._EB
CELLS_CHANGED_ALL = .FALSE.
SURF_DELTA_ALL    = 0

IF (PART_OMP_ACTIVE) THEN
   ! Ensure per-run lock-free drag buffers & target-K-plane index
   IF (PARTICLE_DRAG) CALL PART_SOA_ENSURE_RUN_DRAG_CAP(SOA, SOA%N_RUNS)
   CALL PART_OVF_INIT(N_THREADS_PART)

   IF (.NOT. ALLOCATED(SOA%K_RUN_START)) THEN
      ALLOCATE(SOA%K_RUN_START(0:KBAR+2))
   ELSEIF (UBOUND(SOA%K_RUN_START, 1) < KBAR + 2) THEN
      DEALLOCATE(SOA%K_RUN_START)
      ALLOCATE(SOA%K_RUN_START(0:KBAR+2))
   ENDIF

   ! Bucket active interior runs by KR for lock-free target-K-plane scatter (O(N_RUNS))
   K_CNT = 0
   DO R = 1, SOA%N_RUNS
      IR = SOA%RUN_I(R) ; JR = SOA%RUN_J(R) ; KR = SOA%RUN_K(R)
      IF (IR >= 1 .AND. IR <= IBAR .AND. JR >= 1 .AND. JR <= JBAR .AND. KR >= 1 .AND. KR <= KBAR) THEN
         K_CNT(KR) = K_CNT(KR) + 1
      ENDIF
   ENDDO
   SOA%K_RUN_START(0) = 1
   SOA%K_RUN_START(1) = 1
   DO KR = 1, KBAR
      SOA%K_RUN_START(KR + 1) = SOA%K_RUN_START(KR) + K_CNT(KR)
      K_CNT(KR) = SOA%K_RUN_START(KR)
   ENDDO
   SOA%K_RUN_START(KBAR + 2) = SOA%K_RUN_START(KBAR + 1)
   DO R = 1, SOA%N_RUNS
      IR = SOA%RUN_I(R) ; JR = SOA%RUN_J(R) ; KR = SOA%RUN_K(R)
      IF (IR >= 1 .AND. IR <= IBAR .AND. JR >= 1 .AND. JR <= JBAR .AND. KR >= 1 .AND. KR <= KBAR) THEN
         SOA%K_RUN_ORDER(K_CNT(KR)) = R
         K_CNT(KR) = K_CNT(KR) + 1
      ENDIF
   ENDDO

   RUN_CHUNK = MAX(1, MIN(16, SOA%N_RUNS / (4 * N_THREADS_PART)))

   !$OMP PARALLEL DEFAULT(SHARED) &
   !$OMP PRIVATE(R,IR,JR,KR,P1,P2,TID,LOC_FVX,LOC_FVY,LOC_FVZ,HAS_DRAG,CELLS_CHANGED_LOC,SURF_DELTA_LOC, &
   !$OMP         K_TGT,DK,K_SRC,IDX,IO,IL_O,JL_O,KL_O) &
   !$OMP REDUCTION(MAX:PART_UVWMAX_LOC) REDUCTION(.OR.:CELLS_CHANGED_ALL) REDUCTION(+:SURF_DELTA_ALL)

   TID = 0
   !$ TID = OMP_GET_THREAD_NUM()

   ! Stage 1: Cell-partitioned particle kinematics & local drag accumulation (ZERO atomics)
   !$OMP DO SCHEDULE(DYNAMIC,RUN_CHUNK)
   DO R = 1, SOA%N_RUNS
      IR = SOA%RUN_I(R) ; JR = SOA%RUN_J(R) ; KR = SOA%RUN_K(R)
      P1 = SOA%RUN_START(R) ; P2 = SOA%RUN_START(R+1) - 1
      HAS_DRAG = .FALSE.
      CELLS_CHANGED_LOC = .FALSE.
      SURF_DELTA_LOC    = 0
      CALL MOVE_CELL_RUN_SOA(T, DT, NM, M, SOA, IR, JR, KR, P1, P2, SOA%RUNS_IDENTITY, .TRUE., TID, &
                             LPC_FAST_MODE, LPC_NEED_UTANG, CONST_GRAV, G_CONST, HAD_GPU_MOVED, &
                             LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA_LOC)
      SOA%RUN_HAS_DRAG(R) = HAS_DRAG
      IF (HAS_DRAG .AND. PARTICLE_DRAG) THEN
         SOA%RUN_FVX(:,:,:,R) = LOC_FVX
         SOA%RUN_FVY(:,:,:,R) = LOC_FVY
         SOA%RUN_FVZ(:,:,:,R) = LOC_FVZ
      ENDIF
      IF (CELLS_CHANGED_LOC) CELLS_CHANGED_ALL = .TRUE.
      SURF_DELTA_ALL = SURF_DELTA_ALL + SURF_DELTA_LOC
   ENDDO
   !$OMP END DO

   ! Stage 2: Lock-free owner-computes target-K-plane drag scatter (ZERO atomics, ZERO false sharing)
   IF (PARTICLE_DRAG) THEN
      !$OMP DO SCHEDULE(DYNAMIC,1)
      DO K_TGT = 0, KBP1
         DO DK = -1, 1
            K_SRC = K_TGT - DK
            IF (K_SRC >= 1 .AND. K_SRC <= KBAR) THEN
               DO IDX = SOA%K_RUN_START(K_SRC), SOA%K_RUN_START(K_SRC+1) - 1
                  R = SOA%K_RUN_ORDER(IDX)
                  IF (.NOT. SOA%RUN_HAS_DRAG(R)) CYCLE
                  IR = SOA%RUN_I(R) ; JR = SOA%RUN_J(R)
                  FVX_D(IR-1:IR,   JR-1:JR+1, K_TGT) = FVX_D(IR-1:IR,   JR-1:JR+1, K_TGT) + SOA%RUN_FVX(-1:0, -1:1, DK, R)
                  FVY_D(IR-1:IR+1, JR-1:JR,   K_TGT) = FVY_D(IR-1:IR+1, JR-1:JR,   K_TGT) + SOA%RUN_FVY(-1:1, -1:0, DK, R)
               ENDDO
            ENDIF
         ENDDO
         DO DK = -1, 0
            K_SRC = K_TGT - DK
            IF (K_SRC >= 1 .AND. K_SRC <= KBAR) THEN
               DO IDX = SOA%K_RUN_START(K_SRC), SOA%K_RUN_START(K_SRC+1) - 1
                  R = SOA%K_RUN_ORDER(IDX)
                  IF (.NOT. SOA%RUN_HAS_DRAG(R)) CYCLE
                  IR = SOA%RUN_I(R) ; JR = SOA%RUN_J(R)
                  FVZ_D(IR-1:IR+1, JR-1:JR+1, K_TGT) = FVZ_D(IR-1:IR+1, JR-1:JR+1, K_TGT) + SOA%RUN_FVZ(-1:1, -1:1, DK, R)
               ENDDO
            ENDIF
         ENDDO
      ENDDO
      !$OMP END DO

      ! Stage 3: Apply rare cross-cell ITER>=2 overflow deposits deterministically (ZERO atomics)
      !$OMP SINGLE
      DO TID = 0, N_THREADS_PART - 1
         DO IO = 1, PART_OVF_THREADS(TID)%COUNT
            IL_O = PART_OVF_THREADS(TID)%IL(IO)
            JL_O = PART_OVF_THREADS(TID)%JL(IO)
            KL_O = PART_OVF_THREADS(TID)%KL(IO)
            SELECT CASE (PART_OVF_THREADS(TID)%AXIS(IO))
               CASE (IAXIS)
                  FVX_D(IL_O:IL_O+1, JL_O:JL_O+1, KL_O:KL_O+1) = FVX_D(IL_O:IL_O+1, JL_O:JL_O+1, KL_O:KL_O+1) + &
                                                                  PART_OVF_THREADS(TID)%DFV(:,:,:,IO)
               CASE (JAXIS)
                  FVY_D(IL_O:IL_O+1, JL_O:JL_O+1, KL_O:KL_O+1) = FVY_D(IL_O:IL_O+1, JL_O:JL_O+1, KL_O:KL_O+1) + &
                                                                  PART_OVF_THREADS(TID)%DFV(:,:,:,IO)
               CASE (KAXIS)
                  FVZ_D(IL_O:IL_O+1, JL_O:JL_O+1, KL_O:KL_O+1) = FVZ_D(IL_O:IL_O+1, JL_O:JL_O+1, KL_O:KL_O+1) + &
                                                                  PART_OVF_THREADS(TID)%DFV(:,:,:,IO)
            END SELECT
         ENDDO
         PART_OVF_THREADS(TID)%COUNT = 0
      ENDDO
      !$OMP END SINGLE
   ENDIF
   !$OMP END PARALLEL

ELSE
   ! Single-threaded: direct local cell-run accumulation -> immediate flush to FVX_D/FVY_D/FVZ_D (ZERO RUN_FV buffer)
   IF (SOA%RUNS_VALID .AND. SOA%RUNS_IDENTITY) THEN
      DO R = 1, SOA%N_RUNS
         IR = SOA%RUN_I(R) ; JR = SOA%RUN_J(R) ; KR = SOA%RUN_K(R)
         P1 = SOA%RUN_START(R) ; P2 = SOA%RUN_START(R+1) - 1
         HAS_DRAG = .FALSE.
         CELLS_CHANGED_LOC = .FALSE.
         SURF_DELTA_LOC    = 0
         CALL MOVE_CELL_RUN_SOA(T, DT, NM, M, SOA, IR, JR, KR, P1, P2, .TRUE., .FALSE., 0, &
                                LPC_FAST_MODE, LPC_NEED_UTANG, CONST_GRAV, G_CONST, HAD_GPU_MOVED, &
                                LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA_LOC)
         IF (HAS_DRAG .AND. PARTICLE_DRAG) THEN
            FVX_D(IR-1:IR,   JR-1:JR+1, KR-1:KR+1) = FVX_D(IR-1:IR,   JR-1:JR+1, KR-1:KR+1) + LOC_FVX
            FVY_D(IR-1:IR+1, JR-1:JR,   KR-1:KR+1) = FVY_D(IR-1:IR+1, JR-1:JR,   KR-1:KR+1) + LOC_FVY
            FVZ_D(IR-1:IR+1, JR-1:JR+1, KR-1:KR)   = FVZ_D(IR-1:IR+1, JR-1:JR+1, KR-1:KR)   + LOC_FVZ
         ENDIF
         IF (CELLS_CHANGED_LOC) CELLS_CHANGED_ALL = .TRUE.
         SURF_DELTA_ALL = SURF_DELTA_ALL + SURF_DELTA_LOC
      ENDDO
   ELSE
      ! Intermediate step on 1T (between periodic Morton sorts): group contiguous same-cell mini-runs on the fly
      P1 = 1
      DO WHILE (P1 <= SOA%N)
         IR = SOA%I_CELL(P1) ; JR = SOA%J_CELL(P1) ; KR = SOA%K_CELL(P1)
         P2 = P1
         DO WHILE (P2 < SOA%N)
            IF (SOA%I_CELL(P2+1) /= IR .OR. SOA%J_CELL(P2+1) /= JR .OR. SOA%K_CELL(P2+1) /= KR) EXIT
            P2 = P2 + 1
         ENDDO
         HAS_DRAG = .FALSE.
         CELLS_CHANGED_LOC = .FALSE.
         SURF_DELTA_LOC    = 0
         CALL MOVE_CELL_RUN_SOA(T, DT, NM, M, SOA, IR, JR, KR, P1, P2, .TRUE., .FALSE., 0, &
                                LPC_FAST_MODE, LPC_NEED_UTANG, CONST_GRAV, G_CONST, HAD_GPU_MOVED, &
                                LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA_LOC)
         IF (HAS_DRAG .AND. PARTICLE_DRAG) THEN
            FVX_D(IR-1:IR,   JR-1:JR+1, KR-1:KR+1) = FVX_D(IR-1:IR,   JR-1:JR+1, KR-1:KR+1) + LOC_FVX
            FVY_D(IR-1:IR+1, JR-1:JR,   KR-1:KR+1) = FVY_D(IR-1:IR+1, JR-1:JR,   KR-1:KR+1) + LOC_FVY
            FVZ_D(IR-1:IR+1, JR-1:JR+1, KR-1:KR)   = FVZ_D(IR-1:IR+1, JR-1:JR+1, KR-1:KR)   + LOC_FVZ
         ENDIF
         IF (CELLS_CHANGED_LOC) CELLS_CHANGED_ALL = .TRUE.
         SURF_DELTA_ALL = SURF_DELTA_ALL + SURF_DELTA_LOC
         P1 = P2 + 1
      ENDDO
   ENDIF
ENDIF

PART_OMP_ACTIVE = .FALSE.

IF (CELLS_CHANGED_ALL) THEN
   SOA%CELLS_CHANGED = .TRUE.
   SOA%RUNS_VALID    = .FALSE.
ENDIF
SOA%N_SURFACE = MAX(0, SOA%N_SURFACE + SURF_DELTA_ALL)
IF (HAD_GPU_MOVED) SOA%DIRTY = .TRUE.

PART_UVWMAX = MAX(PART_UVWMAX, PART_UVWMAX_LOC)

IF (PARTICLE_DRAG) CALL CLIP_PARTICLE_DRAG(DT, NM)

IF ((WATER_SUPPRESSION .OR. ANY_WATER_SUPPRESSION_SURF) .AND. I_WATER > 0) THEN
   CALL APPLY_SPRAY_AERODYNAMICS(T, DT, NM)
ENDIF

CALL REMOVE_PARTICLES(T, NM)
IF ((WATER_SUPPRESSION .OR. ANY_WATER_SUPPRESSION_SURF) .AND. ASSOCIATED(AVG_DROP_DEN)) AVG_DROP_DEN = MAX(0._EB, AVG_DROP_DEN)

END SUBROUTINE MOVE_PARTICLES_SOA


!> \brief Process one contiguous same-cell run (IR, JR, KR) with SIMD gas-phase drag & lock-free local deposit

SUBROUTINE MOVE_CELL_RUN_SOA(T, DT, NM, M, SOA, IR, JR, KR, P_START, P_END, IDENTITY, USE_MT, TID, &
                             LPC_FAST_MODE, LPC_NEED_UTANG, CONST_GRAV, G_CONST, HAD_GPU_MOVED, &
                             LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA)

USE PHYSICAL_FUNCTIONS, ONLY: MU_RSQMW_Z_T
USE MATH_FUNCTIONS, ONLY: GRAVITY_VECTOR

REAL(EB), INTENT(IN)    :: T, DT, G_CONST(3)
INTEGER,  INTENT(IN)    :: NM, IR, JR, KR, P_START, P_END, TID
INTEGER,  INTENT(IN)    :: LPC_FAST_MODE(:)
LOGICAL,  INTENT(IN)    :: LPC_NEED_UTANG(:)
LOGICAL,  INTENT(IN)    :: IDENTITY, USE_MT, CONST_GRAV, HAD_GPU_MOVED
TYPE(MESH_TYPE),     TARGET, INTENT(INOUT) :: M
TYPE(PART_SOA_TYPE), TARGET, INTENT(INOUT) :: SOA
REAL(EB), INTENT(OUT)   :: LOC_FVX(-1:0,-1:1,-1:1), LOC_FVY(-1:1,-1:0,-1:1), LOC_FVZ(-1:1,-1:1,-1:0)
LOGICAL,  INTENT(INOUT) :: HAS_DRAG, CELLS_CHANGED_LOC
REAL(EB), INTENT(INOUT) :: PART_UVWMAX_LOC
INTEGER,  INTENT(INOUT) :: SURF_DELTA

INTEGER, PARAMETER :: V_CHUNK = 64
REAL(EB) :: B_UN(V_CHUNK), B_VN(V_CHUNK), B_WN(V_CHUNK), B_XN(V_CHUNK), B_YN(V_CHUNK), B_ZN(V_CHUNK)
REAL(EB) :: B_AX(V_CHUNK), B_AY(V_CHUNK), B_AZ(V_CHUNK), B_CD(V_CHUNK), B_RE(V_CHUNK), B_QR(V_CHUNK)
REAL(EB) :: B_PF(V_CHUNK), B_RF(V_CHUNK), B_SF(V_CHUNK), B_PC(V_CHUNK), B_RC(V_CHUNK), B_SC(V_CHUNK)
INTEGER  :: B_DI(V_CHUNK), B_DJ(V_CHUNK), B_DK(V_CHUNK)

INTEGER :: IC_OLD, P, S, IP, CI, FM, NS, ITMP_G, DI_X, DJ_Y, DK_Z, IIX, JJY, KKZ
INTEGER :: I_NEW, J_NEW, K_NEW, N_ITER_P, IIG_MU_C, JJG_MU_C, KKG_MU_C, NB, K_V, S_B1, S_B2, S_CUR
REAL(EB) :: RHO_G, TMP_G, MU_NUM, MU_DEN, Z_VAL, MU_CELL, PBAR_CELL
REAL(EB) :: XM, YM, ZM, DX_C, DY_C, DZ_C, RDX_C, RDY_C, RDZ_C
REAL(EB) :: XC_M, XC_C, YC_M, YC_C, ZC_M, ZC_C
REAL(EB) :: INV_DXC_L, INV_DXC_R, INV_DYC_L, INV_DYC_R, INV_DZC_L, INV_DZC_R
REAL(EB) :: DXN_0, DXN_1, DYN_0, DYN_1, DZN_0, DZN_1, DX_M, DX_P, DY_M, DY_P, DZ_M, DZ_P
REAL(EB) :: XP, YP, ZP, UP, VP, WP, RP, MP, PW, RV, M_DOT_P
REAL(EB) :: P_F, PP_F, R_F, RR_F, S_F, SS_F, P_C, PP_C, R_C, RR_C, S_C, SS_C
REAL(EB) :: DX_C0, DX_C1, DY_C0, DY_C1, DZ_C0, DZ_C1
REAL(EB) :: U00, U10, U01, U11, UBAR, VBAR, WBAR, UREL, VREL, WREL, QREL
REAL(EB) :: RE_P, KN, CUNN, C_DRAG, A_DRAG, BETA, X_DRAG, EXP_DRAG, PHI1_DRAG, PHI2_DRAG
REAL(EB) :: U_NEW, V_NEW, W_NEW, X_NEW, Y_NEW, Z_NEW, ACCEL_X, ACCEL_Y, ACCEL_Z, MPOM
REAL(EB) :: LP_F, V_SUM, SC, W00, W10, W01, W11, G_LOC(3), DT_CFL, DRAG_MAX(3)
REAL(EB) :: DROP_VOL_FRAC, WAKE_VEL, K_DRAG_KN, KILL_RAD, DENS_VF, PBU_TIME, PBU_FAC, CD_USER, DT_OVER_09
REAL(EB) :: WGT_TLW(2,2,2,3), VEL_G(2,2,2)
LOGICAL :: IN_INTERIOR, IS_SOLID_EXT, MU_READY, HAS_ADJ_WALL, IS_USER_DRAG, DO_DENSE_WAKE, HAS_PBU, DIRECT_FLUSH, NEED_UT
TYPE(LAGRANGIAN_PARTICLE_TYPE),       POINTER :: LP
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE(SURFACE_TYPE),                   POINTER :: SF
TYPE(BOUNDARY_COORD_TYPE),            POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE),            POINTER :: B1

DIRECT_FLUSH = (.NOT. USE_MT .AND. P_START == P_END)
HAS_DRAG = .FALSE.
IF (.NOT. DIRECT_FLUSH) THEN
   LOC_FVX = 0._EB
   LOC_FVY = 0._EB
   LOC_FVZ = 0._EB
ENDIF

IN_INTERIOR = (IR >= 1 .AND. IR <= IBAR .AND. JR >= 1 .AND. JR <= JBAR .AND. KR >= 1 .AND. KR <= KBAR)

IF (.NOT. IN_INTERIOR) THEN
   ! Exterior / out-of-bounds particles: route cleanly through general handler
   IF (DIRECT_FLUSH) THEN ; LOC_FVX = 0._EB ; LOC_FVY = 0._EB ; LOC_FVZ = 0._EB ; ENDIF
   IIG_MU_C = -1 ; JJG_MU_C = -1 ; KKG_MU_C = -1 ; MU_CELL = 0._EB
   DO P = P_START, P_END
      IF (IDENTITY) THEN
         S = P
      ELSE
         S = SOA%ORD(P)
      ENDIF
      IP = SOA%LP_IDX(S)
      IF (HAD_GPU_MOVED) THEN
         IF (SOA%GPU_FLAG(IP)) CYCLE
      ENDIF
      CALL MOVE_PARTICLE_GENERAL_SOA(T, DT, NM, M, SOA, S, IP, IR, JR, KR, USE_MT, TID, &
                                     IIG_MU_C, JJG_MU_C, KKG_MU_C, MU_CELL, &
                                     LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA)
   ENDDO
   RETURN
ENDIF

IC_OLD = CELL_INDEX(IR, JR, KR)
IS_SOLID_EXT = (CELL(IC_OLD)%SOLID .OR. CELL(IC_OLD)%EXTERIOR)
IF (IS_SOLID_EXT) THEN
   IF (DIRECT_FLUSH) THEN ; LOC_FVX = 0._EB ; LOC_FVY = 0._EB ; LOC_FVZ = 0._EB ; ENDIF
   IIG_MU_C = -1 ; JJG_MU_C = -1 ; KKG_MU_C = -1 ; MU_CELL = 0._EB
   DO P = P_START, P_END
      IF (IDENTITY) THEN
         S = P
      ELSE
         S = SOA%ORD(P)
      ENDIF
      IP = SOA%LP_IDX(S)
      IF (HAD_GPU_MOVED) THEN
         IF (SOA%GPU_FLAG(IP)) CYCLE
      ENDIF
      CALL MOVE_PARTICLE_GENERAL_SOA(T, DT, NM, M, SOA, S, IP, IR, JR, KR, USE_MT, TID, &
                                     IIG_MU_C, JJG_MU_C, KKG_MU_C, MU_CELL, &
                                     LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA)
   ENDDO
   RETURN
ENDIF

! Preload L1-hot cell geometry & gas constants ONCE for all particles in (IR, JR, KR) (ZERO divisions!)
XM    = X(IR-1) ; YM    = Y(JR-1) ; ZM    = Z(KR-1)
DX_C  = DX(IR)  ; DY_C  = DY(JR)  ; DZ_C  = DZ(KR)
RDX_C = RDX(IR) ; RDY_C = RDY(JR) ; RDZ_C = RDZ(KR)
DX_M  = DX(IR-1); DX_P  = DX(IR+1)
DY_M  = DY(JR-1); DY_P  = DY(JR+1)
DZ_M  = DZ(KR-1); DZ_P  = DZ(KR+1)
DXN_0 = DXN(IR-1); DXN_1 = DXN(IR)
DYN_0 = DYN(JR-1); DYN_1 = DYN(JR)
DZN_0 = DZN(KR-1); DZN_1 = DZN(KR)
XC_M  = XC(IR-1); XC_C  = XC(IR)
YC_M  = YC(JR-1); YC_C  = YC(JR)
ZC_M  = ZC(KR-1); ZC_C  = ZC(KR)
INV_DXC_L = RDXN(IR-1) ; INV_DXC_R = RDXN(IR)
INV_DYC_L = RDYN(JR-1) ; INV_DYC_R = RDYN(JR)
INV_DZC_L = RDZN(KR-1) ; INV_DZC_R = RDZN(KR)

RHO_G     = RHO(IR, JR, KR)
PBAR_CELL = PBAR(KR, PRESSURE_ZONE(IR, JR, KR))
MU_READY  = .FALSE.
MU_CELL   = 0._EB
IIG_MU_C  = -1 ; JJG_MU_C = -1 ; KKG_MU_C = -1

HAS_ADJ_WALL = .FALSE.
IF (IC_OLD > 0) HAS_ADJ_WALL = ANY(CELL(IC_OLD)%WALL_INDEX(-3:3) > 0)

DT_OVER_09 = DT / 0.90_EB

P = P_START
RUN_PART_LOOP: DO WHILE (P <= P_END)

   ! Fast SIMD batch path for dense interior runs of identical moving liquid droplets (IDENTITY & IC_OLD==0)
   IF (IDENTITY .AND. IC_OLD == 0 .AND. CONST_GRAV .AND. .NOT. TWO_D .AND. .NOT. HAD_GPU_MOVED .AND. (P_END - P + 1) >= 4) THEN
      CI = SOA%CLASS_IDX(P)
      IF (LPC_FAST_MODE(CI) == 1) THEN
         LPC => LAGRANGIAN_PARTICLE_CLASS(CI)
         KILL_RAD     = LPC%KILL_RADIUS
         IS_USER_DRAG = (LPC%DRAG_LAW == USER_DRAG)
         CD_USER      = LPC%DRAG_COEFFICIENT(1)
         PBU_TIME     = LPC%PRIMARY_BREAKUP_TIME
         PBU_FAC      = LPC%PRIMARY_BREAKUP_DRAG_REDUCTION_FACTOR
         HAS_PBU      = (PBU_TIME > 0._EB)
         DENS_VF      = LPC%DENSE_VOLUME_FRACTION
         DROP_VOL_FRAC = MIN(1._EB, AVG_DROP_DEN(IR, JR, KR, LPC%ARRAY_INDEX) / LPC%DENSITY)
         DO_DENSE_WAKE = (DROP_VOL_FRAC > DENS_VF)

         ! Find largest contiguous batch <= V_CHUNK of eligible N_ITER==1 droplets in class CI
         S_B1 = P
         S_B2 = P - 1
         NB = 0
         DO S_CUR = P, MIN(P_END, P + V_CHUNK - 1)
            IF (SOA%CLASS_IDX(S_CUR) /= CI .OR. SOA%IOR(S_CUR) /= 0 .OR. SOA%PATH_PART(S_CUR)) EXIT
            IF (SOA%R(S_CUR) < KILL_RAD .OR. SOA%PWT(S_CUR) <= TWENTY_EPSILON_EB) EXIT
            DT_CFL = MIN(DX_C/(ABS(SOA%U(S_CUR))+TWENTY_EPSILON_EB), &
                         DY_C/(ABS(SOA%V(S_CUR))+TWENTY_EPSILON_EB), &
                         DZ_C/(ABS(SOA%W(S_CUR))+TWENTY_EPSILON_EB))
            IF (CEILING(DT_OVER_09/DT_CFL) /= 1) EXIT
            S_B2 = S_CUR
            NB = NB + 1
         ENDDO

         IF (NB >= 4) THEN
            IF (.NOT. IS_USER_DRAG .AND. .NOT. MU_READY) THEN
               TMP_G  = MAX(TMPMIN, TMP(IR, JR, KR))
               ITMP_G = MIN(I_MAX_TEMP, MAX(0, NINT(TMP_G)))
               MU_NUM = 0._EB ; MU_DEN = 0._EB
               DO NS = 1, N_TRACKED_SPECIES
                  Z_VAL  = ZZ(IR, JR, KR, NS)
                  MU_NUM = MU_NUM + MU_RSQMW_Z_T(NS, ITMP_G) * Z_VAL
                  MU_DEN = MU_DEN + RSQ_MW_Z(NS) * Z_VAL
               ENDDO
               MU_CELL  = MU_NUM / MU_DEN
               MU_READY = .TRUE.
               IIG_MU_C = IR ; JJG_MU_C = JR ; KKG_MU_C = KR
            ENDIF
            K_DRAG_KN = MU_CELL * SQRT(0.5_EB * PI / (PBAR_CELL * RHO_G))

            ! Pass 1: Pure contiguous SoA kinematics & drag (NO pointer aliasing, NEON SIMD-friendly)
            DO K_V = 1, NB
               S_CUR = S_B1 + K_V - 1
               XP = SOA%X(S_CUR) ; YP = SOA%Y(S_CUR) ; ZP = SOA%Z(S_CUR)
               UP = SOA%U(S_CUR) ; VP = SOA%V(S_CUR) ; WP = SOA%W(S_CUR)
               RP = SOA%R(S_CUR) ; MP = SOA%MASS(S_CUR) ; PW = SOA%PWT(S_CUR) ; RV = SOA%RVC(S_CUR)

               IF (XP >= XC_C) THEN
                  IIX = IR     ; DI_X = 0  ; P_C = (XP - XC_C) * INV_DXC_R
               ELSE
                  IIX = IR - 1 ; DI_X = -1 ; P_C = (XP - XC_M) * INV_DXC_L
               ENDIF
               IF (YP >= YC_C) THEN
                  JJY = JR     ; DJ_Y = 0  ; R_C = (YP - YC_C) * INV_DYC_R
               ELSE
                  JJY = JR - 1 ; DJ_Y = -1 ; R_C = (YP - YC_M) * INV_DYC_L
               ENDIF
               IF (ZP >= ZC_C) THEN
                  KKZ = KR     ; DK_Z = 0  ; S_C = (ZP - ZC_C) * INV_DZC_R
               ELSE
                  KKZ = KR - 1 ; DK_Z = -1 ; S_C = (ZP - ZC_M) * INV_DZC_L
               ENDIF
               P_F = (XP - XM) * RDX_C ; PP_F = 1._EB - P_F ; PP_C = 1._EB - P_C
               R_F = (YP - YM) * RDY_C ; RR_F = 1._EB - R_F ; RR_C = 1._EB - R_C
               S_F = (ZP - ZM) * RDZ_C ; SS_F = 1._EB - S_F ; SS_C = 1._EB - S_C

               ! Trilinear U, V, W interpolation
               U00  = PP_F*U(IR-1,JJY,  KKZ  ) + P_F*U(IR,JJY,  KKZ  )
               U10  = PP_F*U(IR-1,JJY+1,KKZ  ) + P_F*U(IR,JJY+1,KKZ  )
               U01  = PP_F*U(IR-1,JJY,  KKZ+1) + P_F*U(IR,JJY,  KKZ+1)
               U11  = PP_F*U(IR-1,JJY+1,KKZ+1) + P_F*U(IR,JJY+1,KKZ+1)
               UBAR = SS_C*(RR_C*U00 + R_C*U10) + S_C*(RR_C*U01 + R_C*U11)

               U00  = PP_C*V(IIX,JR-1,KKZ  ) + P_C*V(IIX+1,JR-1,KKZ  )
               U10  = PP_C*V(IIX,JR,  KKZ  ) + P_C*V(IIX+1,JR,  KKZ  )
               U01  = PP_C*V(IIX,JR-1,KKZ+1) + P_C*V(IIX+1,JR-1,KKZ+1)
               U11  = PP_C*V(IIX,JR,  KKZ+1) + P_C*V(IIX+1,JR,  KKZ+1)
               VBAR = SS_C*(RR_F*U00 + R_F*U10) + S_C*(RR_F*U01 + R_F*U11)

               U00  = PP_C*W(IIX,JJY,  KR-1) + P_C*W(IIX+1,JJY,  KR-1)
               U10  = PP_C*W(IIX,JJY+1,KR-1) + P_C*W(IIX+1,JJY+1,KR-1)
               U01  = PP_C*W(IIX,JJY,  KR  ) + P_C*W(IIX+1,JJY,  KR  )
               U11  = PP_C*W(IIX,JJY+1,KR  ) + P_C*W(IIX+1,JJY+1,KR  )
               WBAR = SS_F*(RR_C*U00 + R_C*U10) + S_F*(RR_C*U01 + R_C*U11)

               UREL = UP - UBAR ; VREL = VP - VBAR ; WREL = WP - WBAR
               QREL = SQRT(UREL*UREL + VREL*VREL + WREL*WREL)

               IF (IS_USER_DRAG) THEN
                  C_DRAG = CD_USER
                  RE_P   = 0._EB
               ELSE
                  RE_P = RHO_G * QREL * 2._EB * RP / MU_CELL
                  IF (RE_P < TWENTY_EPSILON_EB) THEN
                     C_DRAG = 0._EB
                  ELSEIF (RE_P < 1._EB) THEN
                     KN = K_DRAG_KN / (2._EB * RP)
                     IF (KN <= TINY_EB) THEN
                        CUNN = 1._EB
                     ELSE
                        CUNN = 1._EB + 1.257_EB*KN + 0.4_EB*KN*EXP(-1.1_EB/KN)
                     ENDIF
                     C_DRAG = 24._EB / RE_P / CUNN
                  ELSEIF (RE_P < 1000._EB) THEN
                     C_DRAG = 24._EB * (0.85_EB + 0.15_EB * RE_P**0.687_EB) / RE_P
                  ELSE
                     C_DRAG = 0.44_EB
                  ENDIF
                  IF (HAS_PBU .AND. (T - SOA%T_INSERT(S_CUR)) < PBU_TIME) THEN
                     C_DRAG = C_DRAG * PBU_FAC
                  ELSEIF (DO_DENSE_WAKE) THEN
                     CALL WAKE_REDUCTION(DROP_VOL_FRAC, RE_P, C_DRAG, WAKE_VEL)
                  ENDIF
               ENDIF

               A_DRAG = PI * RP * RP
               BETA   = 0.5_EB * RHO_G * C_DRAG * A_DRAG * QREL / MP
               X_DRAG = BETA * DT
               IF (X_DRAG < 1.E-4_EB) THEN
                  EXP_DRAG  = 1._EB - X_DRAG*(1._EB - X_DRAG*(0.5_EB - X_DRAG*(ONSI - X_DRAG/24._EB)))
                  PHI1_DRAG = 1._EB - 0.5_EB*X_DRAG*(1._EB - ONTH*X_DRAG*(1._EB - 0.25_EB*X_DRAG))
                  PHI2_DRAG = 0.5_EB - ONSI*X_DRAG*(1._EB - 0.25_EB*X_DRAG*(1._EB - 0.2_EB*X_DRAG))
               ELSE
                  EXP_DRAG  = EXP(-X_DRAG)
                  PHI1_DRAG = (1._EB - EXP_DRAG) / X_DRAG
                  PHI2_DRAG = (1._EB - PHI1_DRAG) / X_DRAG
               ENDIF

               U_NEW = UBAR + UREL*EXP_DRAG + G_CONST(1)*DT*PHI1_DRAG
               V_NEW = VBAR + VREL*EXP_DRAG + G_CONST(2)*DT*PHI1_DRAG
               W_NEW = WBAR + WREL*EXP_DRAG + G_CONST(3)*DT*PHI1_DRAG
               X_NEW = XP + DT*(UBAR + UREL*PHI1_DRAG + G_CONST(1)*DT*PHI2_DRAG)
               Y_NEW = YP + DT*(VBAR + VREL*PHI1_DRAG + G_CONST(2)*DT*PHI2_DRAG)
               Z_NEW = ZP + DT*(WBAR + WREL*PHI1_DRAG + G_CONST(3)*DT*PHI2_DRAG)

               IF (BETA > TWENTY_EPSILON_EB) THEN
                  MPOM = PW * RV / RHO_G
                  M_DOT_P = SOA%M_DOT_G(S_CUR)
                  ACCEL_X = MPOM*(MP*((UP - U_NEW)/DT + G_CONST(1)) + M_DOT_P*UREL)
                  ACCEL_Y = MPOM*(MP*((VP - V_NEW)/DT + G_CONST(2)) + M_DOT_P*VREL)
                  ACCEL_Z = MPOM*(MP*((WP - W_NEW)/DT + G_CONST(3)) + M_DOT_P*WREL)
               ELSE
                  ACCEL_X = 0._EB ; ACCEL_Y = 0._EB ; ACCEL_Z = 0._EB
               ENDIF

               B_UN(K_V) = U_NEW   ; B_VN(K_V) = V_NEW   ; B_WN(K_V) = W_NEW
               B_XN(K_V) = X_NEW   ; B_YN(K_V) = Y_NEW   ; B_ZN(K_V) = Z_NEW
               B_AX(K_V) = ACCEL_X ; B_AY(K_V) = ACCEL_Y ; B_AZ(K_V) = ACCEL_Z
               B_CD(K_V) = C_DRAG  ; B_RE(K_V) = RE_P    ; B_QR(K_V) = QREL
               B_PF(K_V) = P_F     ; B_RF(K_V) = R_F     ; B_SF(K_V) = S_F
               B_PC(K_V) = P_C     ; B_RC(K_V) = R_C     ; B_SC(K_V) = S_C
               B_DI(K_V) = DI_X    ; B_DJ(K_V) = DJ_Y    ; B_DK(K_V) = DK_Z
            ENDDO

            ! Pass 2: Local L1 drag accumulation, O(1) incremental cell tracking, and SoA/LP/BC/B1 sync
            DO K_V = 1, NB
               S_CUR = S_B1 + K_V - 1
               IF (PARTICLE_DRAG) THEN
                  RV   = SOA%RVC(S_CUR)
                  DI_X = B_DI(K_V) ; DJ_Y = B_DJ(K_V) ; DK_Z = B_DK(K_V)
                  P_F  = B_PF(K_V) ; PP_F = 1._EB - P_F
                  R_F  = B_RF(K_V) ; RR_F = 1._EB - R_F
                  S_F  = B_SF(K_V) ; SS_F = 1._EB - S_F
                  P_C  = B_PC(K_V) ; PP_C = 1._EB - P_C
                  R_C  = B_RC(K_V) ; RR_C = 1._EB - R_C
                  S_C  = B_SC(K_V) ; SS_C = 1._EB - S_C
                  IF (DI_X == 0) THEN ; DX_C0 = DX_C ; DX_C1 = DX_P ; ELSE ; DX_C0 = DX_M ; DX_C1 = DX_C ; ENDIF
                  IF (DJ_Y == 0) THEN ; DY_C0 = DY_C ; DY_C1 = DY_P ; ELSE ; DY_C0 = DY_M ; DY_C1 = DY_C ; ENDIF
                  IF (DK_Z == 0) THEN ; DZ_C0 = DZ_C ; DZ_C1 = DZ_P ; ELSE ; DZ_C0 = DZ_M ; DZ_C1 = DZ_C ; ENDIF

                  LP_F = B_AX(K_V) / RV
                  IF (LP_F /= 0._EB) THEN
                     V_SUM = (PP_F*DXN_0 + P_F*DXN_1) * (RR_C*DY_C0 + R_C*DY_C1) * (SS_C*DZ_C0 + S_C*DZ_C1)
                     IF (V_SUM > TWENTY_EPSILON_EB) THEN
                        SC = LP_F / V_SUM
                        W00 = SC*RR_C*SS_C ; W10 = SC*R_C*SS_C ; W01 = SC*RR_C*S_C ; W11 = SC*R_C*S_C
                        LOC_FVX(-1, DJ_Y,   DK_Z  ) = LOC_FVX(-1, DJ_Y,   DK_Z  ) - PP_F*W00
                        LOC_FVX( 0, DJ_Y,   DK_Z  ) = LOC_FVX( 0, DJ_Y,   DK_Z  ) -  P_F*W00
                        LOC_FVX(-1, DJ_Y+1, DK_Z  ) = LOC_FVX(-1, DJ_Y+1, DK_Z  ) - PP_F*W10
                        LOC_FVX( 0, DJ_Y+1, DK_Z  ) = LOC_FVX( 0, DJ_Y+1, DK_Z  ) -  P_F*W10
                        LOC_FVX(-1, DJ_Y,   DK_Z+1) = LOC_FVX(-1, DJ_Y,   DK_Z+1) - PP_F*W01
                        LOC_FVX( 0, DJ_Y,   DK_Z+1) = LOC_FVX( 0, DJ_Y,   DK_Z+1) -  P_F*W01
                        LOC_FVX(-1, DJ_Y+1, DK_Z+1) = LOC_FVX(-1, DJ_Y+1, DK_Z+1) - PP_F*W11
                        LOC_FVX( 0, DJ_Y+1, DK_Z+1) = LOC_FVX( 0, DJ_Y+1, DK_Z+1) -  P_F*W11
                        HAS_DRAG = .TRUE.
                     ENDIF
                  ENDIF

                  LP_F = B_AY(K_V) / RV
                  IF (LP_F /= 0._EB) THEN
                     V_SUM = (PP_C*DX_C0 + P_C*DX_C1) * (RR_F*DYN_0 + R_F*DYN_1) * (SS_C*DZ_C0 + S_C*DZ_C1)
                     IF (V_SUM > TWENTY_EPSILON_EB) THEN
                        SC = LP_F / V_SUM
                        W00 = SC*RR_F*SS_C ; W10 = SC*R_F*SS_C ; W01 = SC*RR_F*S_C ; W11 = SC*R_F*S_C
                        LOC_FVY(DI_X,   -1, DK_Z  ) = LOC_FVY(DI_X,   -1, DK_Z  ) - PP_C*W00
                        LOC_FVY(DI_X+1, -1, DK_Z  ) = LOC_FVY(DI_X+1, -1, DK_Z  ) -  P_C*W00
                        LOC_FVY(DI_X,    0, DK_Z  ) = LOC_FVY(DI_X,    0, DK_Z  ) - PP_C*W10
                        LOC_FVY(DI_X+1,  0, DK_Z  ) = LOC_FVY(DI_X+1,  0, DK_Z  ) -  P_C*W10
                        LOC_FVY(DI_X,   -1, DK_Z+1) = LOC_FVY(DI_X,   -1, DK_Z+1) - PP_C*W01
                        LOC_FVY(DI_X+1, -1, DK_Z+1) = LOC_FVY(DI_X+1, -1, DK_Z+1) -  P_C*W01
                        LOC_FVY(DI_X,    0, DK_Z+1) = LOC_FVY(DI_X,    0, DK_Z+1) - PP_C*W11
                        LOC_FVY(DI_X+1,  0, DK_Z+1) = LOC_FVY(DI_X+1,  0, DK_Z+1) -  P_C*W11
                        HAS_DRAG = .TRUE.
                     ENDIF
                  ENDIF

                  LP_F = B_AZ(K_V) / RV
                  IF (LP_F /= 0._EB) THEN
                     V_SUM = (PP_C*DX_C0 + P_C*DX_C1) * (RR_C*DY_C0 + R_C*DY_C1) * (SS_F*DZN_0 + S_F*DZN_1)
                     IF (V_SUM > TWENTY_EPSILON_EB) THEN
                        SC = LP_F / V_SUM
                        W00 = SC*RR_C*SS_F ; W10 = SC*R_C*SS_F ; W01 = SC*RR_C*S_F ; W11 = SC*R_C*S_F
                        LOC_FVZ(DI_X,   DJ_Y,   -1) = LOC_FVZ(DI_X,   DJ_Y,   -1) - PP_C*W00
                        LOC_FVZ(DI_X+1, DJ_Y,   -1) = LOC_FVZ(DI_X+1, DJ_Y,   -1) -  P_C*W00
                        LOC_FVZ(DI_X,   DJ_Y+1, -1) = LOC_FVZ(DI_X,   DJ_Y+1, -1) - PP_C*W10
                        LOC_FVZ(DI_X+1, DJ_Y+1, -1) = LOC_FVZ(DI_X+1, DJ_Y+1, -1) -  P_C*W10
                        LOC_FVZ(DI_X,   DJ_Y,    0) = LOC_FVZ(DI_X,   DJ_Y,    0) - PP_C*W01
                        LOC_FVZ(DI_X+1, DJ_Y,    0) = LOC_FVZ(DI_X+1, DJ_Y,    0) -  P_C*W01
                        LOC_FVZ(DI_X,   DJ_Y+1,  0) = LOC_FVZ(DI_X,   DJ_Y+1,  0) - PP_C*W11
                        LOC_FVZ(DI_X+1, DJ_Y+1,  0) = LOC_FVZ(DI_X+1, DJ_Y+1,  0) -  P_C*W11
                        HAS_DRAG = .TRUE.
                     ENDIF
                  ENDIF
               ENDIF

               X_NEW = B_XN(K_V) ; Y_NEW = B_YN(K_V) ; Z_NEW = B_ZN(K_V)
               U_NEW = B_UN(K_V) ; V_NEW = B_VN(K_V) ; W_NEW = B_WN(K_V)
               I_NEW = IR ; J_NEW = JR ; K_NEW = KR
               CALL LOCATE_AXIS_INCREMENTAL(X_NEW, X, IBAR, I_NEW)
               CALL LOCATE_AXIS_INCREMENTAL(Y_NEW, Y, JBAR, J_NEW)
               CALL LOCATE_AXIS_INCREMENTAL(Z_NEW, Z, KBAR, K_NEW)
               IF (I_NEW /= IR .OR. J_NEW /= JR .OR. K_NEW /= KR) CELLS_CHANGED_LOC = .TRUE.

               SOA%X(S_CUR) = X_NEW ; SOA%Y(S_CUR) = Y_NEW ; SOA%Z(S_CUR) = Z_NEW
               SOA%U(S_CUR) = U_NEW ; SOA%V(S_CUR) = V_NEW ; SOA%W(S_CUR) = W_NEW
               SOA%I_CELL(S_CUR) = I_NEW ; SOA%J_CELL(S_CUR) = J_NEW ; SOA%K_CELL(S_CUR) = K_NEW
               SOA%KEY(S_CUR) = PART_CELL_KEY(I_NEW, J_NEW, K_NEW, IBAR, JBAR, KBAR, PART_SOA_SORT_MODE)

               IF (PARTICLE_CFL) PART_UVWMAX_LOC = MAX(PART_UVWMAX_LOC, &
                  MAX(ABS(U_NEW)*RDX_C, ABS(V_NEW)*RDY_C, ABS(W_NEW)*RDZ_C))

               IP = SOA%LP_IDX(S_CUR)
               LP => LAGRANGIAN_PARTICLE(IP)
               BC => BOUNDARY_COORD(SOA%BC_IDX(S_CUR))
               LP%U = U_NEW ; LP%V = V_NEW ; LP%W = W_NEW
               LP%ACCEL_X = B_AX(K_V) ; LP%ACCEL_Y = B_AY(K_V) ; LP%ACCEL_Z = B_AZ(K_V)
               LP%C_DRAG = B_CD(K_V)
               IF (.NOT. IS_USER_DRAG) LP%RE = B_RE(K_V)
               LP%CFACE_INDEX = 0 ; LP%SPLAT = .FALSE.
               BC%X = X_NEW ; BC%Y = Y_NEW ; BC%Z = Z_NEW
               BC%IIG = I_NEW ; BC%JJG = J_NEW ; BC%KKG = K_NEW
               BC%II  = I_NEW ; BC%JJ  = J_NEW ; BC%KK  = K_NEW
               BC%IOR = 0
               IF (LPC_NEED_UTANG(CI)) THEN
                  B1 => BOUNDARY_PROP1(SOA%B1_IDX(S_CUR))
                  B1%U_TANG = B_QR(K_V)
               ENDIF
            ENDDO

            P = S_B2 + 1
            CYCLE RUN_PART_LOOP
         ENDIF
      ENDIF
   ENDIF

   ! Scalar fast-path or general fallback for single particle at P
   IF (IDENTITY) THEN
      S = P
   ELSE
      S = SOA%ORD(P)
   ENDIF
   IP = SOA%LP_IDX(S)
   IF (HAD_GPU_MOVED) THEN
      IF (SOA%GPU_FLAG(IP)) THEN
         P = P + 1
         CYCLE RUN_PART_LOOP
      ENDIF
   ENDIF

   CI = SOA%CLASS_IDX(S)
   FM = LPC_FAST_MODE(CI)

   ! Inline fast path for moving airborne liquid droplets (FM==1, IC_OLD==0) and static drag particles (FM==2)
   IF (((FM == 1 .AND. IC_OLD == 0) .OR. FM == 2) .AND. SOA%IOR(S) == 0 .AND. .NOT. SOA%PATH_PART(S)) THEN
      LPC => LAGRANGIAN_PARTICLE_CLASS(CI)
      RP  = SOA%R(S)
      PW  = SOA%PWT(S)
      IF (RP >= LPC%KILL_RADIUS .AND. PW > TWENTY_EPSILON_EB) THEN
         XP = SOA%X(S) ; YP = SOA%Y(S) ; ZP = SOA%Z(S)
         UP = SOA%U(S) ; VP = SOA%V(S) ; WP = SOA%W(S)
         IF (FM == 1) THEN
            DT_CFL = MIN(DX_C/(ABS(UP)+TWENTY_EPSILON_EB), DY_C/(ABS(VP)+TWENTY_EPSILON_EB), DZ_C/(ABS(WP)+TWENTY_EPSILON_EB))
            N_ITER_P = CEILING(DT_OVER_09/DT_CFL)
         ELSE
            N_ITER_P = 1
         ENDIF
         IF (N_ITER_P == 1) THEN
            MP = SOA%MASS(S) ; RV = SOA%RVC(S)
            IS_USER_DRAG = (LPC%DRAG_LAW == USER_DRAG)
            IF (.NOT. IS_USER_DRAG .AND. .NOT. MU_READY) THEN
               TMP_G  = MAX(TMPMIN, TMP(IR, JR, KR))
               ITMP_G = MIN(I_MAX_TEMP, MAX(0, NINT(TMP_G)))
               MU_NUM = 0._EB ; MU_DEN = 0._EB
               DO NS = 1, N_TRACKED_SPECIES
                  Z_VAL  = ZZ(IR, JR, KR, NS)
                  MU_NUM = MU_NUM + MU_RSQMW_Z_T(NS, ITMP_G) * Z_VAL
                  MU_DEN = MU_DEN + RSQ_MW_Z(NS) * Z_VAL
               ENDDO
               MU_CELL  = MU_NUM / MU_DEN
               MU_READY = .TRUE.
               IIG_MU_C = IR ; JJG_MU_C = JR ; KKG_MU_C = KR
            ENDIF

            IF (XP >= XC_C) THEN
               IIX = IR     ; DI_X = 0  ; P_C = (XP - XC_C) * INV_DXC_R ; DX_C0 = DX_C ; DX_C1 = DX_P
            ELSE
               IIX = IR - 1 ; DI_X = -1 ; P_C = (XP - XC_M) * INV_DXC_L ; DX_C0 = DX_M ; DX_C1 = DX_C
            ENDIF
            IF (YP >= YC_C) THEN
               JJY = JR     ; DJ_Y = 0  ; R_C = (YP - YC_C) * INV_DYC_R ; DY_C0 = DY_C ; DY_C1 = DY_P
            ELSE
               JJY = JR - 1 ; DJ_Y = -1 ; R_C = (YP - YC_M) * INV_DYC_L ; DY_C0 = DY_M ; DY_C1 = DY_C
            ENDIF
            IF (ZP >= ZC_C) THEN
               KKZ = KR     ; DK_Z = 0  ; S_C = (ZP - ZC_C) * INV_DZC_R ; DZ_C0 = DZ_C ; DZ_C1 = DZ_P
            ELSE
               KKZ = KR - 1 ; DK_Z = -1 ; S_C = (ZP - ZC_M) * INV_DZC_L ; DZ_C0 = DZ_M ; DZ_C1 = DZ_C
            ENDIF
            P_F = (XP - XM) * RDX_C ; PP_F = 1._EB - P_F ; PP_C = 1._EB - P_C
            R_F = (YP - YM) * RDY_C ; RR_F = 1._EB - R_F ; RR_C = 1._EB - R_C
            S_F = (ZP - ZM) * RDZ_C ; SS_F = 1._EB - S_F ; SS_C = 1._EB - S_C

            IF (.NOT. HAS_ADJ_WALL) THEN
               U00  = PP_F*U(IR-1,JJY,  KKZ  ) + P_F*U(IR,JJY,  KKZ  )
               U10  = PP_F*U(IR-1,JJY+1,KKZ  ) + P_F*U(IR,JJY+1,KKZ  )
               U01  = PP_F*U(IR-1,JJY,  KKZ+1) + P_F*U(IR,JJY,  KKZ+1)
               U11  = PP_F*U(IR-1,JJY+1,KKZ+1) + P_F*U(IR,JJY+1,KKZ+1)
               UBAR = SS_C*(RR_C*U00 + R_C*U10) + S_C*(RR_C*U01 + R_C*U11)

               U00  = PP_C*V(IIX,JR-1,KKZ  ) + P_C*V(IIX+1,JR-1,KKZ  )
               U10  = PP_C*V(IIX,JR,  KKZ  ) + P_C*V(IIX+1,JR,  KKZ  )
               U01  = PP_C*V(IIX,JR-1,KKZ+1) + P_C*V(IIX+1,JR-1,KKZ+1)
               U11  = PP_C*V(IIX,JR,  KKZ+1) + P_C*V(IIX+1,JR,  KKZ+1)
               VBAR = SS_C*(RR_F*U00 + R_F*U10) + S_C*(RR_F*U01 + R_F*U11)

               U00  = PP_C*W(IIX,JJY,  KR-1) + P_C*W(IIX+1,JJY,  KR-1)
               U10  = PP_C*W(IIX,JJY+1,KR-1) + P_C*W(IIX+1,JJY+1,KR-1)
               U01  = PP_C*W(IIX,JJY,  KR  ) + P_C*W(IIX+1,JJY,  KR  )
               U11  = PP_C*W(IIX,JJY+1,KR  ) + P_C*W(IIX+1,JJY+1,KR  )
               WBAR = SS_F*(RR_C*U00 + R_C*U10) + S_F*(RR_C*U01 + R_C*U11)
            ELSE
               VEL_G = U(IR-1:IR,   JJY:JJY+1, KKZ:KKZ+1)
               CALL GET_FACE_TLW(IAXIS, IR-1, JJY, KKZ, XP, YP, ZP, IC_OLD, IR, JR, KR, WGT_TLW(:,:,:,1), VEL_G)
               UBAR = SUM(VEL_G * WGT_TLW(:,:,:,1))
               VEL_G = V(IIX:IIX+1, JR-1:JR,   KKZ:KKZ+1)
               CALL GET_FACE_TLW(JAXIS, IIX, JR-1, KKZ, XP, YP, ZP, IC_OLD, IR, JR, KR, WGT_TLW(:,:,:,2), VEL_G)
               VBAR = SUM(VEL_G * WGT_TLW(:,:,:,2))
               VEL_G = W(IIX:IIX+1, JJY:JJY+1, KR-1:KR)
               CALL GET_FACE_TLW(KAXIS, IIX, JJY, KR-1, XP, YP, ZP, IC_OLD, IR, JR, KR, WGT_TLW(:,:,:,3), VEL_G)
               WBAR = SUM(VEL_G * WGT_TLW(:,:,:,3))
            ENDIF

            UREL = UP - UBAR ; VREL = VP - VBAR ; WREL = WP - WBAR
            IF (TWO_D) VREL = 0._EB
            QREL = SQRT(UREL*UREL + VREL*VREL + WREL*WREL)

            IF (IS_USER_DRAG) THEN
               C_DRAG = LPC%DRAG_COEFFICIENT(1)
               RE_P   = 0._EB
            ELSE
               RE_P = RHO_G * QREL * 2._EB * RP / MU_CELL
               IF (RE_P < TWENTY_EPSILON_EB) THEN
                  C_DRAG = 0._EB
               ELSEIF (RE_P < 1._EB) THEN
                  KN = MU_CELL * SQRT(0.5_EB * PI / (PBAR_CELL * RHO_G)) / (2._EB * RP)
                  IF (KN <= TINY_EB) THEN
                     CUNN = 1._EB
                  ELSE
                     CUNN = 1._EB + 1.257_EB*KN + 0.4_EB*KN*EXP(-1.1_EB/KN)
                  ENDIF
                  C_DRAG = 24._EB / RE_P / CUNN
               ELSEIF (RE_P < 1000._EB) THEN
                  C_DRAG = 24._EB * (0.85_EB + 0.15_EB * RE_P**0.687_EB) / RE_P
               ELSE
                  C_DRAG = 0.44_EB
               ENDIF
               IF ((T - SOA%T_INSERT(S)) < LPC%PRIMARY_BREAKUP_TIME) THEN
                  C_DRAG = C_DRAG * LPC%PRIMARY_BREAKUP_DRAG_REDUCTION_FACTOR
               ELSEIF (LPC%LIQUID_DROPLET) THEN
                  DROP_VOL_FRAC = MIN(1._EB, AVG_DROP_DEN(IR, JR, KR, LPC%ARRAY_INDEX) / LPC%DENSITY)
                  IF (DROP_VOL_FRAC > LPC%DENSE_VOLUME_FRACTION) CALL WAKE_REDUCTION(DROP_VOL_FRAC, RE_P, C_DRAG, WAKE_VEL)
               ENDIF
            ENDIF

            IF (LPC%LIQUID_DROPLET) THEN
               A_DRAG = PI * RP * RP
            ELSE
               SF => SURFACE(LPC%SURF_INDEX)
               SELECT CASE(SF%GEOMETRY)
                  CASE(SURF_CARTESIAN)
                     A_DRAG = 2._EB * SF%LENGTH * SF%WIDTH * LPC%SHAPE_FACTOR
                  CASE(SURF_CYLINDRICAL)
                     A_DRAG = 2._EB * PI * RP * SF%LENGTH * LPC%SHAPE_FACTOR
                  CASE(SURF_SPHERICAL)
                     A_DRAG = 4._EB * PI * RP * RP * LPC%SHAPE_FACTOR
               END SELECT
            ENDIF

            IF (FM == 1) THEN
               IF (CONST_GRAV) THEN
                  G_LOC = G_CONST
               ELSE
                  G_LOC = GRAVITY_VECTOR(T, XP)
               ENDIF
               BETA   = 0.5_EB * RHO_G * C_DRAG * A_DRAG * QREL / MP
               X_DRAG = BETA * DT
               IF (X_DRAG < 1.E-4_EB) THEN
                  EXP_DRAG  = 1._EB - X_DRAG*(1._EB - X_DRAG*(0.5_EB - X_DRAG*(ONSI - X_DRAG/24._EB)))
                  PHI1_DRAG = 1._EB - 0.5_EB*X_DRAG*(1._EB - ONTH*X_DRAG*(1._EB - 0.25_EB*X_DRAG))
                  PHI2_DRAG = 0.5_EB - ONSI*X_DRAG*(1._EB - 0.25_EB*X_DRAG*(1._EB - 0.2_EB*X_DRAG))
               ELSE
                  EXP_DRAG  = EXP(-X_DRAG)
                  PHI1_DRAG = (1._EB - EXP_DRAG) / X_DRAG
                  PHI2_DRAG = (1._EB - PHI1_DRAG) / X_DRAG
               ENDIF
               U_NEW = UBAR + UREL*EXP_DRAG + G_LOC(1)*DT*PHI1_DRAG
               V_NEW = VBAR + VREL*EXP_DRAG + G_LOC(2)*DT*PHI1_DRAG
               W_NEW = WBAR + WREL*EXP_DRAG + G_LOC(3)*DT*PHI1_DRAG
               X_NEW = XP + DT*(UBAR + UREL*PHI1_DRAG + G_LOC(1)*DT*PHI2_DRAG)
               Y_NEW = YP + DT*(VBAR + VREL*PHI1_DRAG + G_LOC(2)*DT*PHI2_DRAG)
               Z_NEW = ZP + DT*(WBAR + WREL*PHI1_DRAG + G_LOC(3)*DT*PHI2_DRAG)
               IF (BETA > TWENTY_EPSILON_EB) THEN
                  MPOM = PW * RV / RHO_G
                  M_DOT_P = SOA%M_DOT_G(S)
                  ACCEL_X = MPOM*(MP*((UP - U_NEW)/DT + G_LOC(1)) + M_DOT_P*UREL)
                  ACCEL_Y = MPOM*(MP*((VP - V_NEW)/DT + G_LOC(2)) + M_DOT_P*VREL)
                  ACCEL_Z = MPOM*(MP*((WP - W_NEW)/DT + G_LOC(3)) + M_DOT_P*WREL)
               ELSE
                  ACCEL_X = 0._EB ; ACCEL_Y = 0._EB ; ACCEL_Z = 0._EB
               ENDIF
               IF (TWO_D) THEN
                  Y_NEW = YP ; V_NEW = 0._EB ; ACCEL_Y = 0._EB
               ENDIF
               IF (PARTICLE_CFL) PART_UVWMAX_LOC = MAX(PART_UVWMAX_LOC, &
                  MAX(ABS(U_NEW)*RDX_C, ABS(V_NEW)*RDY_C, ABS(W_NEW)*RDZ_C))
            ELSE
               ! Static airborne drag particle (FM == 2)
               BETA    = PW * RV * (0.5_EB * C_DRAG * A_DRAG * QREL + SOA%M_DOT_G(S) / RHO_G)
               ACCEL_X = -UBAR * BETA
               ACCEL_Y = -VBAR * BETA
               ACCEL_Z = -WBAR * BETA
               DRAG_MAX(1) = ACCEL_X / (-UBAR - SIGN(1._EB, UBAR)*TWENTY_EPSILON_EB)
               DRAG_MAX(2) = ACCEL_Y / (-VBAR - SIGN(1._EB, VBAR)*TWENTY_EPSILON_EB)
               DRAG_MAX(3) = ACCEL_Z / (-WBAR - SIGN(1._EB, WBAR)*TWENTY_EPSILON_EB)
               IF (TWO_D) THEN
                  ACCEL_Y = 0._EB ; DRAG_MAX(2) = 0._EB
               ENDIF
               IF (ANY(ABS(DRAG_MAX) > PART_UVWMAX_LOC)) PART_UVWMAX_LOC = MAX(PART_UVWMAX_LOC, MAXVAL(DRAG_MAX))
            ENDIF

            ! Lock-free local drag accumulation (or direct 8-point deposit for 1-particle 1T runs)
            IF (PARTICLE_DRAG) THEN
               IF (.NOT. HAS_ADJ_WALL) THEN
                  IF (DIRECT_FLUSH) THEN
                     LP_F = ACCEL_X / RV
                     IF (LP_F /= 0._EB) THEN
                        V_SUM = (PP_F*DXN_0 + P_F*DXN_1) * (RR_C*DY_C0 + R_C*DY_C1) * (SS_C*DZ_C0 + S_C*DZ_C1)
                        IF (V_SUM > TWENTY_EPSILON_EB) THEN
                           SC = LP_F / V_SUM
                           W00 = SC*RR_C*SS_C ; W10 = SC*R_C*SS_C ; W01 = SC*RR_C*S_C ; W11 = SC*R_C*S_C
                           FVX_D(IR-1, JJY,   KKZ  ) = FVX_D(IR-1, JJY,   KKZ  ) - PP_F*W00
                           FVX_D(IR,   JJY,   KKZ  ) = FVX_D(IR,   JJY,   KKZ  ) -  P_F*W00
                           FVX_D(IR-1, JJY+1, KKZ  ) = FVX_D(IR-1, JJY+1, KKZ  ) - PP_F*W10
                           FVX_D(IR,   JJY+1, KKZ  ) = FVX_D(IR,   JJY+1, KKZ  ) -  P_F*W10
                           FVX_D(IR-1, JJY,   KKZ+1) = FVX_D(IR-1, JJY,   KKZ+1) - PP_F*W01
                           FVX_D(IR,   JJY,   KKZ+1) = FVX_D(IR,   JJY,   KKZ+1) -  P_F*W01
                           FVX_D(IR-1, JJY+1, KKZ+1) = FVX_D(IR-1, JJY+1, KKZ+1) - PP_F*W11
                           FVX_D(IR,   JJY+1, KKZ+1) = FVX_D(IR,   JJY+1, KKZ+1) -  P_F*W11
                        ENDIF
                     ENDIF
                     LP_F = ACCEL_Y / RV
                     IF (LP_F /= 0._EB) THEN
                        V_SUM = (PP_C*DX_C0 + P_C*DX_C1) * (RR_F*DYN_0 + R_F*DYN_1) * (SS_C*DZ_C0 + S_C*DZ_C1)
                        IF (V_SUM > TWENTY_EPSILON_EB) THEN
                           SC = LP_F / V_SUM
                           W00 = SC*RR_F*SS_C ; W10 = SC*R_F*SS_C ; W01 = SC*RR_F*S_C ; W11 = SC*R_F*S_C
                           FVY_D(IIX,   JR-1, KKZ  ) = FVY_D(IIX,   JR-1, KKZ  ) - PP_C*W00
                           FVY_D(IIX+1, JR-1, KKZ  ) = FVY_D(IIX+1, JR-1, KKZ  ) -  P_C*W00
                           FVY_D(IIX,   JR,   KKZ  ) = FVY_D(IIX,   JR,   KKZ  ) - PP_C*W10
                           FVY_D(IIX+1, JR,   KKZ  ) = FVY_D(IIX+1, JR,   KKZ  ) -  P_C*W10
                           FVY_D(IIX,   JR-1, KKZ+1) = FVY_D(IIX,   JR-1, KKZ+1) - PP_C*W01
                           FVY_D(IIX+1, JR-1, KKZ+1) = FVY_D(IIX+1, JR-1, KKZ+1) -  P_C*W01
                           FVY_D(IIX,   JR,   KKZ+1) = FVY_D(IIX,   JR,   KKZ+1) - PP_C*W11
                           FVY_D(IIX+1, JR,   KKZ+1) = FVY_D(IIX+1, JR,   KKZ+1) -  P_C*W11
                        ENDIF
                     ENDIF
                     LP_F = ACCEL_Z / RV
                     IF (LP_F /= 0._EB) THEN
                        V_SUM = (PP_C*DX_C0 + P_C*DX_C1) * (RR_C*DY_C0 + R_C*DY_C1) * (SS_F*DZN_0 + S_F*DZN_1)
                        IF (V_SUM > TWENTY_EPSILON_EB) THEN
                           SC = LP_F / V_SUM
                           W00 = SC*RR_C*SS_F ; W10 = SC*R_C*SS_F ; W01 = SC*RR_C*S_F ; W11 = SC*R_C*S_F
                           FVZ_D(IIX,   JJY,   KR-1) = FVZ_D(IIX,   JJY,   KR-1) - PP_C*W00
                           FVZ_D(IIX+1, JJY,   KR-1) = FVZ_D(IIX+1, JJY,   KR-1) -  P_C*W00
                           FVZ_D(IIX,   JJY+1, KR-1) = FVZ_D(IIX,   JJY+1, KR-1) - PP_C*W10
                           FVZ_D(IIX+1, JJY+1, KR-1) = FVZ_D(IIX+1, JJY+1, KR-1) -  P_C*W10
                           FVZ_D(IIX,   JJY,   KR  ) = FVZ_D(IIX,   JJY,   KR  ) - PP_C*W01
                           FVZ_D(IIX+1, JJY,   KR  ) = FVZ_D(IIX+1, JJY,   KR  ) -  P_C*W01
                           FVZ_D(IIX,   JJY+1, KR  ) = FVZ_D(IIX,   JJY+1, KR  ) - PP_C*W11
                           FVZ_D(IIX+1, JJY+1, KR  ) = FVZ_D(IIX+1, JJY+1, KR  ) -  P_C*W11
                        ENDIF
                     ENDIF
                  ELSE
                     LP_F = ACCEL_X / RV
                     IF (LP_F /= 0._EB) THEN
                        V_SUM = (PP_F*DXN_0 + P_F*DXN_1) * (RR_C*DY_C0 + R_C*DY_C1) * (SS_C*DZ_C0 + S_C*DZ_C1)
                        IF (V_SUM > TWENTY_EPSILON_EB) THEN
                           SC = LP_F / V_SUM
                           W00 = SC*RR_C*SS_C ; W10 = SC*R_C*SS_C ; W01 = SC*RR_C*S_C ; W11 = SC*R_C*S_C
                           LOC_FVX(-1, DJ_Y,   DK_Z  ) = LOC_FVX(-1, DJ_Y,   DK_Z  ) - PP_F*W00
                           LOC_FVX( 0, DJ_Y,   DK_Z  ) = LOC_FVX( 0, DJ_Y,   DK_Z  ) -  P_F*W00
                           LOC_FVX(-1, DJ_Y+1, DK_Z  ) = LOC_FVX(-1, DJ_Y+1, DK_Z  ) - PP_F*W10
                           LOC_FVX( 0, DJ_Y+1, DK_Z  ) = LOC_FVX( 0, DJ_Y+1, DK_Z  ) -  P_F*W10
                           LOC_FVX(-1, DJ_Y,   DK_Z+1) = LOC_FVX(-1, DJ_Y,   DK_Z+1) - PP_F*W01
                           LOC_FVX( 0, DJ_Y,   DK_Z+1) = LOC_FVX( 0, DJ_Y,   DK_Z+1) -  P_F*W01
                           LOC_FVX(-1, DJ_Y+1, DK_Z+1) = LOC_FVX(-1, DJ_Y+1, DK_Z+1) - PP_F*W11
                           LOC_FVX( 0, DJ_Y+1, DK_Z+1) = LOC_FVX( 0, DJ_Y+1, DK_Z+1) -  P_F*W11
                           HAS_DRAG = .TRUE.
                        ENDIF
                     ENDIF
                     LP_F = ACCEL_Y / RV
                     IF (LP_F /= 0._EB) THEN
                        V_SUM = (PP_C*DX_C0 + P_C*DX_C1) * (RR_F*DYN_0 + R_F*DYN_1) * (SS_C*DZ_C0 + S_C*DZ_C1)
                        IF (V_SUM > TWENTY_EPSILON_EB) THEN
                           SC = LP_F / V_SUM
                           W00 = SC*RR_F*SS_C ; W10 = SC*R_F*SS_C ; W01 = SC*RR_F*S_C ; W11 = SC*R_F*S_C
                           LOC_FVY(DI_X,   -1, DK_Z  ) = LOC_FVY(DI_X,   -1, DK_Z  ) - PP_C*W00
                           LOC_FVY(DI_X+1, -1, DK_Z  ) = LOC_FVY(DI_X+1, -1, DK_Z  ) -  P_C*W00
                           LOC_FVY(DI_X,    0, DK_Z  ) = LOC_FVY(DI_X,    0, DK_Z  ) - PP_C*W10
                           LOC_FVY(DI_X+1,  0, DK_Z  ) = LOC_FVY(DI_X+1,  0, DK_Z  ) -  P_C*W10
                           LOC_FVY(DI_X,   -1, DK_Z+1) = LOC_FVY(DI_X,   -1, DK_Z+1) - PP_C*W01
                           LOC_FVY(DI_X+1, -1, DK_Z+1) = LOC_FVY(DI_X+1, -1, DK_Z+1) -  P_C*W01
                           LOC_FVY(DI_X,    0, DK_Z+1) = LOC_FVY(DI_X,    0, DK_Z+1) - PP_C*W11
                           LOC_FVY(DI_X+1,  0, DK_Z+1) = LOC_FVY(DI_X+1,  0, DK_Z+1) -  P_C*W11
                           HAS_DRAG = .TRUE.
                        ENDIF
                     ENDIF
                     LP_F = ACCEL_Z / RV
                     IF (LP_F /= 0._EB) THEN
                        V_SUM = (PP_C*DX_C0 + P_C*DX_C1) * (RR_C*DY_C0 + R_C*DY_C1) * (SS_F*DZN_0 + S_F*DZN_1)
                        IF (V_SUM > TWENTY_EPSILON_EB) THEN
                           SC = LP_F / V_SUM
                           W00 = SC*RR_C*SS_F ; W10 = SC*R_C*SS_F ; W01 = SC*RR_C*S_F ; W11 = SC*R_C*S_F
                           LOC_FVZ(DI_X,   DJ_Y,   -1) = LOC_FVZ(DI_X,   DJ_Y,   -1) - PP_C*W00
                           LOC_FVZ(DI_X+1, DJ_Y,   -1) = LOC_FVZ(DI_X+1, DJ_Y,   -1) -  P_C*W00
                           LOC_FVZ(DI_X,   DJ_Y+1, -1) = LOC_FVZ(DI_X,   DJ_Y+1, -1) - PP_C*W10
                           LOC_FVZ(DI_X+1, DJ_Y+1, -1) = LOC_FVZ(DI_X+1, DJ_Y+1, -1) -  P_C*W10
                           LOC_FVZ(DI_X,   DJ_Y,    0) = LOC_FVZ(DI_X,   DJ_Y,    0) - PP_C*W01
                           LOC_FVZ(DI_X+1, DJ_Y,    0) = LOC_FVZ(DI_X+1, DJ_Y,    0) -  P_C*W01
                           LOC_FVZ(DI_X,   DJ_Y+1,  0) = LOC_FVZ(DI_X,   DJ_Y+1,  0) - PP_C*W11
                           LOC_FVZ(DI_X+1, DJ_Y+1,  0) = LOC_FVZ(DI_X+1, DJ_Y+1,  0) -  P_C*W11
                           HAS_DRAG = .TRUE.
                        ENDIF
                     ENDIF
                  ENDIF
               ELSE
                  ! Wall-adjacent static particle using exact GET_FACE_TLW weights
                  LP_F = ACCEL_X / RV
                  IF (LP_F /= 0._EB) THEN
                     CALL GET_FACE_VOLUMES(IAXIS, IR-1, JJY, KKZ, VEL_G)
                     VEL_G = VEL_G * WGT_TLW(:,:,:,1)
                     IF (ANY(VEL_G > TWENTY_EPSILON_EB)) VEL_G = WGT_TLW(:,:,:,1) / SUM(VEL_G)
                     IF (DIRECT_FLUSH) THEN
                        FVX_D(IR-1:IR, JJY:JJY+1, KKZ:KKZ+1) = FVX_D(IR-1:IR, JJY:JJY+1, KKZ:KKZ+1) - LP_F*VEL_G
                     ELSE
                        LOC_FVX(-1:0, DJ_Y:DJ_Y+1, DK_Z:DK_Z+1) = LOC_FVX(-1:0, DJ_Y:DJ_Y+1, DK_Z:DK_Z+1) - LP_F*VEL_G
                        HAS_DRAG = .TRUE.
                     ENDIF
                  ENDIF
                  LP_F = ACCEL_Y / RV
                  IF (LP_F /= 0._EB) THEN
                     CALL GET_FACE_VOLUMES(JAXIS, IIX, JR-1, KKZ, VEL_G)
                     VEL_G = VEL_G * WGT_TLW(:,:,:,2)
                     IF (ANY(VEL_G > TWENTY_EPSILON_EB)) VEL_G = WGT_TLW(:,:,:,2) / SUM(VEL_G)
                     IF (DIRECT_FLUSH) THEN
                        FVY_D(IIX:IIX+1, JR-1:JR, KKZ:KKZ+1) = FVY_D(IIX:IIX+1, JR-1:JR, KKZ:KKZ+1) - LP_F*VEL_G
                     ELSE
                        LOC_FVY(DI_X:DI_X+1, -1:0, DK_Z:DK_Z+1) = LOC_FVY(DI_X:DI_X+1, -1:0, DK_Z:DK_Z+1) - LP_F*VEL_G
                        HAS_DRAG = .TRUE.
                     ENDIF
                  ENDIF
                  LP_F = ACCEL_Z / RV
                  IF (LP_F /= 0._EB) THEN
                     CALL GET_FACE_VOLUMES(KAXIS, IIX, JJY, KR-1, VEL_G)
                     VEL_G = VEL_G * WGT_TLW(:,:,:,3)
                     IF (ANY(VEL_G > TWENTY_EPSILON_EB)) VEL_G = WGT_TLW(:,:,:,3) / SUM(VEL_G)
                     IF (DIRECT_FLUSH) THEN
                        FVZ_D(IIX:IIX+1, JJY:JJY+1, KR-1:KR) = FVZ_D(IIX:IIX+1, JJY:JJY+1, KR-1:KR) - LP_F*VEL_G
                     ELSE
                        LOC_FVZ(DI_X:DI_X+1, DJ_Y:DJ_Y+1, -1:0) = LOC_FVZ(DI_X:DI_X+1, DJ_Y:DJ_Y+1, -1:0) - LP_F*VEL_G
                        HAS_DRAG = .TRUE.
                     ENDIF
                  ENDIF
               ENDIF
            ENDIF

            LP => LAGRANGIAN_PARTICLE(IP)
            LP%ACCEL_X = ACCEL_X ; LP%ACCEL_Y = ACCEL_Y ; LP%ACCEL_Z = ACCEL_Z
            LP%C_DRAG  = C_DRAG
            IF (.NOT. IS_USER_DRAG) LP%RE = RE_P
            LP%SPLAT   = .FALSE.
            NEED_UT = LPC_NEED_UTANG(CI)
            IF (NEED_UT) THEN
               B1 => BOUNDARY_PROP1(SOA%B1_IDX(S))
               B1%U_TANG = QREL
            ENDIF

            IF (FM == 1) THEN
               I_NEW = IR ; J_NEW = JR ; K_NEW = KR
               CALL LOCATE_AXIS_INCREMENTAL(X_NEW, X, IBAR, I_NEW)
               CALL LOCATE_AXIS_INCREMENTAL(Y_NEW, Y, JBAR, J_NEW)
               CALL LOCATE_AXIS_INCREMENTAL(Z_NEW, Z, KBAR, K_NEW)
               IF (I_NEW /= IR .OR. J_NEW /= JR .OR. K_NEW /= KR) CELLS_CHANGED_LOC = .TRUE.
               SOA%X(S) = X_NEW ; SOA%Y(S) = Y_NEW ; SOA%Z(S) = Z_NEW
               SOA%U(S) = U_NEW ; SOA%V(S) = V_NEW ; SOA%W(S) = W_NEW
               SOA%I_CELL(S) = I_NEW ; SOA%J_CELL(S) = J_NEW ; SOA%K_CELL(S) = K_NEW
               SOA%KEY(S) = PART_CELL_KEY(I_NEW, J_NEW, K_NEW, IBAR, JBAR, KBAR, PART_SOA_SORT_MODE)
               BC => BOUNDARY_COORD(SOA%BC_IDX(S))
               LP%U = U_NEW ; LP%V = V_NEW ; LP%W = W_NEW
               LP%CFACE_INDEX = 0
               BC%X = X_NEW ; BC%Y = Y_NEW ; BC%Z = Z_NEW
               BC%IIG = I_NEW ; BC%JJG = J_NEW ; BC%KKG = K_NEW
               BC%II  = I_NEW ; BC%JJ  = J_NEW ; BC%KK  = K_NEW
               BC%IOR = 0
            ENDIF

            P = P + 1
            CYCLE RUN_PART_LOOP
         ENDIF
      ENDIF
   ENDIF

   ! General fallback (wall-adjacent moving, N_ITER>1, wall-adhered, tracer, breakup, ember, porous/screen drag, etc.)
   IF (DIRECT_FLUSH .AND. .NOT. HAS_DRAG) THEN ; LOC_FVX = 0._EB ; LOC_FVY = 0._EB ; LOC_FVZ = 0._EB ; ENDIF
   CALL MOVE_PARTICLE_GENERAL_SOA(T, DT, NM, M, SOA, S, IP, IR, JR, KR, USE_MT, TID, &
                                  IIG_MU_C, JJG_MU_C, KKG_MU_C, MU_CELL, &
                                  LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA)
   P = P + 1
ENDDO RUN_PART_LOOP

END SUBROUTINE MOVE_CELL_RUN_SOA


!> \brief General non-CC_IBM particle advection fallback using O(1) GET_IJK_INCREMENTAL and lock-free drag deposit

SUBROUTINE MOVE_PARTICLE_GENERAL_SOA(T, DT, NM, M, SOA, S, IP, IR_RUN, JR_RUN, KR_RUN, USE_MT, TID, &
                                     IIG_MU, JJG_MU, KKG_MU, MU_CACHE, &
                                     LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, CELLS_CHANGED_LOC, PART_UVWMAX_LOC, SURF_DELTA)

USE PHYSICAL_FUNCTIONS, ONLY: EMBER_IGNITION_MODEL

REAL(EB), INTENT(IN)    :: T, DT
INTEGER,  INTENT(IN)    :: NM, S, IP, IR_RUN, JR_RUN, KR_RUN, TID
LOGICAL,  INTENT(IN)    :: USE_MT
TYPE(MESH_TYPE),     TARGET, INTENT(INOUT) :: M
TYPE(PART_SOA_TYPE), TARGET, INTENT(INOUT) :: SOA
INTEGER,  INTENT(INOUT) :: IIG_MU, JJG_MU, KKG_MU, SURF_DELTA
REAL(EB), INTENT(INOUT) :: MU_CACHE, PART_UVWMAX_LOC
REAL(EB), INTENT(INOUT) :: LOC_FVX(-1:0,-1:1,-1:1), LOC_FVY(-1:1,-1:0,-1:1), LOC_FVZ(-1:1,-1:1,-1:0)
LOGICAL,  INTENT(INOUT) :: HAS_DRAG, CELLS_CHANGED_LOC

REAL     :: RN
REAL(EB) :: XI, YJ, ZK, R_D, R_D_0, X_OLD, Y_OLD, Z_OLD, X_CHK, Y_CHK, Z_CHK, X_TRY, Y_TRY, Z_TRY
REAL(EB) :: THETA_RN, STEP_FRACTION(-3:3), DT_CFL, DT_P, STEP_FRACTION_PREVIOUS
INTEGER  :: IC_NEW, IIG_OLD, JJG_OLD, KKG_OLD, IIG_TRY, JJG_TRY, KKG_TRY, IW, IC_OLD, IOR_HIT
INTEGER  :: N_ITER, ITER, I_COORD, IC_TRY, IOR_ORIGINAL, I_CUR, J_CUR, K_CUR
LOGICAL  :: HIT_SOLID, EXTRACT_PARTICLE, SKIP_SPLAT, WAS_SURF, IS_SURF, HANDLED_WATER_HIT, ABSORBED_EULER_HIT, WRAPPED_CORNER
TYPE(LAGRANGIAN_PARTICLE_TYPE),       POINTER :: LP
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE(SURFACE_TYPE),                   POINTER :: SF
TYPE(BOUNDARY_COORD_TYPE),            POINTER :: BC

LP  => M%LAGRANGIAN_PARTICLE(IP)
LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
SF  => SURFACE(LPC%SURF_INDEX)
BC  => M%BOUNDARY_COORD(LP%BC_INDEX)

WAS_SURF = (SOA%WALL_IDX(S) > 0 .OR. SOA%CFACE_IDX(S) > 0)

DT_CFL = MIN(DX(BC%IIG)/(ABS(LP%U)+TWENTY_EPSILON_EB), DY(BC%JJG)/(ABS(LP%V)+TWENTY_EPSILON_EB), &
             DZ(BC%KKG)/(ABS(LP%W)+TWENTY_EPSILON_EB))
N_ITER = CEILING(DT/(0.90_EB*DT_CFL))
DT_P   = DT/REAL(N_ITER, EB)

LP%ACCEL_X = 0._EB
LP%ACCEL_Y = 0._EB
LP%ACCEL_Z = 0._EB
SKIP_SPLAT = .FALSE.
IOR_ORIGINAL = BC%IOR

I_CUR = SOA%I_CELL(S)
J_CUR = SOA%J_CELL(S)
K_CUR = SOA%K_CELL(S)

TIME_STEP_LOOP: DO ITER = 1, N_ITER

   IF (LPC%MASSLESS_TARGET) THEN
      IF (LP%PATH_PARTICLE) THEN
         CALL GET_IJK_INCREMENTAL(BC%X, BC%Y, BC%Z, X, Y, Z, XC, YC, ZC, IBAR, JBAR, KBAR, I_CUR, J_CUR, K_CUR, XI, YJ, ZK)
         IIG_OLD = I_CUR ; JJG_OLD = J_CUR ; KKG_OLD = K_CUR
         IC_OLD = CELL_INDEX(IIG_OLD, JJG_OLD, KKG_OLD)
         X_OLD = BC%X ; Y_OLD = BC%Y ; Z_OLD = BC%Z
         R_D = 0._EB ; R_D_0 = 0._EB
         CALL MOVE_IN_GAS(T, DT, DT_P, NM, IP, LP, LPC, SF, BC, XI, YJ, ZK, X_OLD, Y_OLD, Z_OLD, &
                          IIG_OLD, JJG_OLD, KKG_OLD, IC_OLD, R_D, R_D_0, IIG_MU, JJG_MU, KKG_MU, MU_CACHE, PART_UVWMAX_LOC, &
                          IR_RUN, JR_RUN, KR_RUN, LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, TID)
         CALL GET_IJK_INCREMENTAL(BC%X, BC%Y, BC%Z, X, Y, Z, XC, YC, ZC, IBAR, JBAR, KBAR, I_CUR, J_CUR, K_CUR, XI, YJ, ZK)
         BC%IIG = I_CUR ; BC%JJG = J_CUR ; BC%KKG = K_CUR
         BC%II  = I_CUR ; BC%JJ  = J_CUR ; BC%KK  = K_CUR
      ENDIF
      EXIT TIME_STEP_LOOP
   ENDIF

   IF (LPC%LIQUID_DROPLET .OR. LPC%SOLID_PARTICLE) THEN
      R_D = LP%RADIUS
   ELSEIF (LPC%MASSLESS_TRACER) THEN
      R_D = 0._EB
   ENDIF

   IF (.NOT. LPC%MASSLESS_TRACER .AND. R_D < LPC%KILL_RADIUS) EXIT TIME_STEP_LOOP

   R_D_0 = R_D

   IF (ITER == 1) THEN
      CALL GET_IJK_INCREMENTAL(BC%X, BC%Y, BC%Z, X, Y, Z, XC, YC, ZC, IBAR, JBAR, KBAR, I_CUR, J_CUR, K_CUR, XI, YJ, ZK)
      IIG_OLD = I_CUR ; JJG_OLD = J_CUR ; KKG_OLD = K_CUR
   ELSE
      IIG_OLD = BC%IIG ; JJG_OLD = BC%JJG ; KKG_OLD = BC%KKG
      I_CUR   = IIG_OLD ; J_CUR  = JJG_OLD ; K_CUR  = KKG_OLD
   ENDIF

   IC_OLD = CELL_INDEX(IIG_OLD, JJG_OLD, KKG_OLD)
   X_OLD = BC%X ; Y_OLD = BC%Y ; Z_OLD = BC%Z

   IF ((CELL(IC_OLD)%SOLID .OR. CELL(IC_OLD)%EXTERIOR) .AND. .NOT. LP%PATH_PARTICLE) THEN
      BC%X = 1.E6_EB
      I_CUR = IBP1
      EXIT TIME_STEP_LOOP
   ENDIF

   IF (BC%IOR /= 0 .AND. LPC%ADHERE_TO_SOLID) THEN
      BC%X = X_OLD + LP%U*DT_P
      BC%Y = Y_OLD + LP%V*DT_P
      BC%Z = Z_OLD + LP%W*DT_P
   ELSE
      CALL MOVE_IN_GAS(T, DT, DT_P, NM, IP, LP, LPC, SF, BC, XI, YJ, ZK, X_OLD, Y_OLD, Z_OLD, &
                       IIG_OLD, JJG_OLD, KKG_OLD, IC_OLD, R_D, R_D_0, IIG_MU, JJG_MU, KKG_MU, MU_CACHE, PART_UVWMAX_LOC, &
                       IR_RUN, JR_RUN, KR_RUN, LOC_FVX, LOC_FVY, LOC_FVZ, HAS_DRAG, TID)
      IF (LPC%MASSLESS_TRACER .OR. LP%PWT <= TWENTY_EPSILON_EB .OR. (LPC%STATIC .AND. .NOT. LP%EMBER)) EXIT TIME_STEP_LOOP
   ENDIF

   CALL GET_IJK_INCREMENTAL(BC%X, BC%Y, BC%Z, X, Y, Z, XC, YC, ZC, IBAR, JBAR, KBAR, I_CUR, J_CUR, K_CUR, XI, YJ, ZK)
   BC%IIG = I_CUR ; BC%JJG = J_CUR ; BC%KKG = K_CUR
   BC%II  = I_CUR ; BC%JJ  = J_CUR ; BC%KK  = K_CUR
   X_CHK = BC%X ; Y_CHK = BC%Y ; Z_CHK = BC%Z

   IC_NEW = CELL_INDEX(BC%IIG, BC%JJG, BC%KKG)

   IF (IC_OLD == 0 .OR. IC_NEW == 0) THEN
      BC%IOR = 0
      LP%CFACE_INDEX = 0
      CYCLE TIME_STEP_LOOP
   ENDIF

   HIT_SOLID = .FALSE.
   IW = 0

   WALL_SEARCH: IF (IIG_OLD /= BC%IIG .OR. JJG_OLD /= BC%JJG .OR. KKG_OLD /= BC%KKG) THEN

      STEP_FRACTION = 1.1_EB
      IF (BC%IIG > IIG_OLD) STEP_FRACTION(-1) = (X(IIG_OLD)   - X_OLD)/(BC%X - X_OLD)
      IF (BC%IIG < IIG_OLD) STEP_FRACTION( 1) = (X(IIG_OLD-1) - X_OLD)/(BC%X - X_OLD)
      IF (BC%JJG > JJG_OLD) STEP_FRACTION(-2) = (Y(JJG_OLD)   - Y_OLD)/(BC%Y - Y_OLD)
      IF (BC%JJG < JJG_OLD) STEP_FRACTION( 2) = (Y(JJG_OLD-1) - Y_OLD)/(BC%Y - Y_OLD)
      IF (BC%KKG > KKG_OLD) STEP_FRACTION(-3) = (Z(KKG_OLD)   - Z_OLD)/(BC%Z - Z_OLD)
      IF (BC%KKG < KKG_OLD) STEP_FRACTION( 3) = (Z(KKG_OLD-1) - Z_OLD)/(BC%Z - Z_OLD)

      STEP_FRACTION_PREVIOUS = -1000000._EB
      IIG_TRY = IIG_OLD ; JJG_TRY = JJG_OLD ; KKG_TRY = KKG_OLD
      IW = 0

      TRIAL_LOOP: DO I_COORD = 1, 3
         IOR_HIT = MINLOC(STEP_FRACTION, DIM=1, MASK=STEP_FRACTION > STEP_FRACTION_PREVIOUS) - 4
         IF (STEP_FRACTION(IOR_HIT) > 1._EB) EXIT TRIAL_LOOP
         X_TRY = X_OLD + STEP_FRACTION(IOR_HIT)*(BC%X - X_OLD)
         Y_TRY = Y_OLD + STEP_FRACTION(IOR_HIT)*(BC%Y - Y_OLD)
         Z_TRY = Z_OLD + STEP_FRACTION(IOR_HIT)*(BC%Z - Z_OLD)
         IC_TRY = CELL_INDEX(IIG_TRY, JJG_TRY, KKG_TRY)
         IW = CELL(IC_TRY)%WALL_INDEX(-IOR_HIT)
         IF (WALL(IW)%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
            LP%WALL_INDEX = IW
            HIT_SOLID = .TRUE.
            CALL VENT_PARTICLE_EXTRACTION(LP, LPC, BC, R_D, HIT_SOLID, EXTRACT_PARTICLE, WALL_INDEX=IW)
            IF (.NOT. HIT_SOLID) EXIT TRIAL_LOOP
            IF (EXTRACT_PARTICLE) EXIT TIME_STEP_LOOP
            BC%IOR = IOR_HIT
            BC%X = X_TRY ; BC%Y = Y_TRY ; BC%Z = Z_TRY
            SELECT CASE(IOR_HIT)
               CASE(-3) ; BC%Z = BC%Z - 0.01*DZ(KKG_TRY)
               CASE(-2) ; BC%Y = BC%Y - 0.01*DY(JJG_TRY)
               CASE(-1) ; BC%X = BC%X - 0.01*DX(IIG_TRY)
               CASE( 1) ; BC%X = BC%X + 0.01*DX(IIG_TRY)
               CASE( 2) ; BC%Y = BC%Y + 0.01*DY(JJG_TRY)
               CASE( 3) ; BC%Z = BC%Z + 0.01*DZ(KKG_TRY)
            END SELECT
            BC%IIG = IIG_TRY ; BC%JJG = JJG_TRY ; BC%KKG = KKG_TRY
            I_CUR  = IIG_TRY ; J_CUR  = JJG_TRY ; K_CUR  = KKG_TRY
            IC_NEW = IC_TRY
            EXIT TRIAL_LOOP
         ELSEIF (WATER_SUPPRESSION .AND. LPC%LIQUID_DROPLET .AND. WALL(IW)%BOUNDARY_TYPE == MIRROR_BOUNDARY) THEN
            SELECT CASE(IOR_HIT)
               CASE(-3)
                  BC%Z = MAX(Z(KKG_TRY-1)+TWO_EPSILON_EB, MIN(Z(KKG_TRY)-TWO_EPSILON_EB, 2._EB*Z_TRY - BC%Z))
                  LP%W = -ABS(LP%W)
               CASE( 3)
                  BC%Z = MAX(Z(KKG_TRY-1)+TWO_EPSILON_EB, MIN(Z(KKG_TRY)-TWO_EPSILON_EB, 2._EB*Z_TRY - BC%Z))
                  LP%W =  ABS(LP%W)
               CASE(-2)
                  BC%Y = MAX(Y(JJG_TRY-1)+TWO_EPSILON_EB, MIN(Y(JJG_TRY)-TWO_EPSILON_EB, 2._EB*Y_TRY - BC%Y))
                  LP%V = -ABS(LP%V)
               CASE( 2)
                  BC%Y = MAX(Y(JJG_TRY-1)+TWO_EPSILON_EB, MIN(Y(JJG_TRY)-TWO_EPSILON_EB, 2._EB*Y_TRY - BC%Y))
                  LP%V =  ABS(LP%V)
               CASE(-1)
                  BC%X = MAX(X(IIG_TRY-1)+TWO_EPSILON_EB, MIN(X(IIG_TRY)-TWO_EPSILON_EB, 2._EB*X_TRY - BC%X))
                  LP%U = -ABS(LP%U)
               CASE( 1)
                  BC%X = MAX(X(IIG_TRY-1)+TWO_EPSILON_EB, MIN(X(IIG_TRY)-TWO_EPSILON_EB, 2._EB*X_TRY - BC%X))
                  LP%U =  ABS(LP%U)
            END SELECT
            BC%IIG = IIG_TRY ; BC%JJG = JJG_TRY ; BC%KKG = KKG_TRY
            I_CUR  = IIG_TRY ; J_CUR  = JJG_TRY ; K_CUR  = KKG_TRY
            IC_NEW = IC_TRY
            EXIT TRIAL_LOOP
         ENDIF
         STEP_FRACTION_PREVIOUS = STEP_FRACTION(IOR_HIT)
         SELECT CASE(IOR_HIT)
            CASE(-3) ; KKG_TRY = KKG_TRY + 1
            CASE(-2) ; JJG_TRY = JJG_TRY + 1
            CASE(-1) ; IIG_TRY = IIG_TRY + 1
            CASE( 1) ; IIG_TRY = IIG_TRY - 1
            CASE( 2) ; JJG_TRY = JJG_TRY - 1
            CASE( 3) ; KKG_TRY = KKG_TRY - 1
         END SELECT
      ENDDO TRIAL_LOOP

      HANDLED_WATER_HIT  = .FALSE.
      ABSORBED_EULER_HIT = .FALSE.
      IF (HIT_SOLID .AND. IW > 0 .AND. I_WATER > 0 .AND. LPC%LIQUID_DROPLET .AND. LPC%Z_INDEX == I_WATER) THEN
         IF (SURFACE(WALL(IW)%SURF_INDEX)%WATER_SUPPRESSION_ACTIVE .AND. &
             SURFACE(WALL(IW)%SURF_INDEX)%WALL_WATER_MODEL /= WALL_WATER_LEGACY) THEN
            CALL APPLY_WATER_WALL_IMPACT(NM, IW, LP, LPC, BC, DT_P, USE_MT, HANDLED_WATER_HIT, ABSORBED_EULER_HIT, &
                                         IOR_ORIGINAL, IR_RUN, JR_RUN, KR_RUN)
         ENDIF
      ENDIF
      IF (ABSORBED_EULER_HIT) EXIT TIME_STEP_LOOP

      IF (HIT_SOLID .AND. IW > 0 .AND. .NOT.HANDLED_WATER_HIT) THEN
         SELECT CASE(BC%IOR)
            CASE (-2:-1,1:2)
               LP%U = 0._EB ; LP%V = 0._EB
               IF (LPC%ADHERE_TO_SOLID) LP%W = -LPC%VERTICAL_VELOCITY
            CASE (-3)
               IF (LPC%SOLID_PARTICLE) THEN
                  BC%IOR = 0
               ELSEIF (.NOT.SURFACE(WALL(IW)%SURF_INDEX)%ALLOW_UNDERSIDE_PARTICLES) THEN
                  LP%U = 0._EB ; LP%V = 0._EB ; LP%W = -LPC%VERTICAL_VELOCITY ; BC%IOR = 0
               ELSE
                  IF (USE_MT) THEN
                     !$OMP CRITICAL(PART_RNG_CRIT)
                     CALL RANDOM_NUMBER(RN)
                     !$OMP END CRITICAL(PART_RNG_CRIT)
                  ELSE
                     CALL RANDOM_NUMBER(RN)
                  ENDIF
                  THETA_RN = TWOPI*REAL(RN, EB)
                  LP%U = LPC%HORIZONTAL_VELOCITY*COS(THETA_RN)
                  LP%V = LPC%HORIZONTAL_VELOCITY*SIN(THETA_RN)
                  LP%W = 0._EB
               ENDIF
            CASE (3)
               IF (LPC%ADHERE_TO_SOLID) THEN
                  IF (USE_MT) THEN
                     !$OMP CRITICAL(PART_RNG_CRIT)
                     CALL RANDOM_NUMBER(RN)
                     !$OMP END CRITICAL(PART_RNG_CRIT)
                  ELSE
                     CALL RANDOM_NUMBER(RN)
                  ENDIF
                  THETA_RN = TWOPI*REAL(RN, EB)
                  LP%U = LPC%HORIZONTAL_VELOCITY*COS(THETA_RN)
                  LP%V = LPC%HORIZONTAL_VELOCITY*SIN(THETA_RN)
               ELSE
                  LP%U = 0._EB ; LP%V = 0._EB
                  IF (LEVEL_SET_MODE > 0 .AND. LP%EMBER) THEN
                     IF (USE_MT) THEN
                        !$OMP CRITICAL(EMBER_IGN_CRIT)
                        CALL EMBER_IGNITION_MODEL(NM, IP)
                        !$OMP END CRITICAL(EMBER_IGN_CRIT)
                     ELSE
                        CALL EMBER_IGNITION_MODEL(NM, IP)
                     ENDIF
                  ENDIF
               ENDIF
               LP%W = 0._EB
         END SELECT
      ENDIF

   ENDIF WALL_SEARCH

   IF (CELL(IC_NEW)%EXTERIOR .AND. .NOT.HIT_SOLID) THEN
      SKIP_SPLAT = .TRUE.
      EXIT TIME_STEP_LOOP
   ENDIF

   IF (HIT_SOLID) THEN
      IF (IW > 0 .AND. .NOT.SURFACE(WALL(IW)%SURF_INDEX)%ALLOW_SURFACE_PARTICLES) THEN
         LP%RADIUS = 0.9_EB*LPC%KILL_RADIUS
         EXIT TIME_STEP_LOOP
      ENDIF
      IF (BC%IOR /= 0 .AND. LPC%LIQUID_DROPLET .AND. LPC%SURFACE_DIAMETER > 0._EB) THEN
         R_D = MIN(0.5_EB*LPC%SURFACE_DIAMETER, LP%PWT**ONTH*R_D)
         LP%PWT = LP%PWT*(R_D_0/R_D)**3
         LP%RADIUS = R_D
         LP%MASS = FOTHPI*LPC%DENSITY*R_D**3
         IF (LP%B1_INDEX > 0) BOUNDARY_PROP1(LP%B1_INDEX)%AREA = 4._EB*PI*R_D**2
      ENDIF
   ENDIF

   IF (BC%IOR /= 0) THEN
      LP%WALL_INDEX = CELL(IC_NEW)%WALL_INDEX(-BC%IOR)
      WRAPPED_CORNER = .FALSE.
      IF ((WATER_SUPPRESSION .OR. ANY_WATER_SUPPRESSION_SURF) .AND. &
          I_WATER > 0 .AND. LPC%LIQUID_DROPLET .AND. LPC%Z_INDEX == I_WATER) THEN
         CALL APPLY_LAGRANGIAN_EDGE_AND_TRICKLE(NM, IIG_OLD, JJG_OLD, KKG_OLD, DT_P, USE_MT, &
                                                LP, LPC, BC, WRAPPED_CORNER)
      ENDIF
      IF (.NOT.WRAPPED_CORNER) THEN
         IF (WALL(LP%WALL_INDEX)%BOUNDARY_TYPE /= SOLID_BOUNDARY) THEN
            IF (LPC%ADHERE_TO_SOLID) THEN
               SELECT CASE(BC%IOR)
                  CASE( 1) ; BC%X = BC%X - 0.2_EB*DX(BC%IIG) ; LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                  CASE(-1) ; BC%X = BC%X + 0.2_EB*DX(BC%IIG) ; LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                  CASE( 2) ; BC%Y = BC%Y - 0.2_EB*DY(BC%JJG) ; LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                  CASE(-2) ; BC%Y = BC%Y + 0.2_EB*DY(BC%JJG) ; LP%W = SQRT(2._EB*GRAV*DZ(BC%KKG))
                  CASE(-3,3)
                     LP%U = -2._EB*LP%U ; LP%V = -2._EB*LP%V ; BC%Z = BC%Z - 0.2_EB*DZ(BC%KKG)
               END SELECT
            ENDIF
            IF (LPC%LIQUID_DROPLET .AND. LPC%DRIP_DIAMETER > 0._EB) THEN
               LP%PWT    = LP%PWT*(LP%RADIUS/(0.5_EB*LPC%DRIP_DIAMETER))**3
               LP%RADIUS = 0.5_EB*LPC%DRIP_DIAMETER
               LP%MASS   = FOTHPI*LPC%DENSITY*LP%RADIUS**3
               IF (LP%B1_INDEX > 0) BOUNDARY_PROP1(LP%B1_INDEX)%AREA = 4._EB*PI*LP%RADIUS**2
            ENDIF
            BC%IOR = 0
            LP%WALL_INDEX = 0
         ENDIF
      ENDIF
   ELSE
      LP%WALL_INDEX = 0
   ENDIF

   IF (BC%X /= X_CHK .OR. BC%Y /= Y_CHK .OR. BC%Z /= Z_CHK) THEN
      CALL GET_IJK_INCREMENTAL(BC%X, BC%Y, BC%Z, X, Y, Z, XC, YC, ZC, IBAR, JBAR, KBAR, I_CUR, J_CUR, K_CUR, XI, YJ, ZK)
      BC%IIG = I_CUR ; BC%JJG = J_CUR ; BC%KKG = K_CUR
      BC%II  = I_CUR ; BC%JJ  = J_CUR ; BC%KK  = K_CUR
   ENDIF
   CALL GET_RVC(NM, BC%IIG, BC%JJG, BC%KKG, LP%RVC)

ENDDO TIME_STEP_LOOP

IF (.NOT. SKIP_SPLAT .AND. BC%IOR == 0 .AND. IOR_ORIGINAL == 0) LP%SPLAT = .FALSE.

! Synchronize updated particle state back into contiguous SoA arrays
CALL LOCATE_AXIS_INCREMENTAL(BC%X, X, IBAR, I_CUR)
CALL LOCATE_AXIS_INCREMENTAL(BC%Y, Y, JBAR, J_CUR)
CALL LOCATE_AXIS_INCREMENTAL(BC%Z, Z, KBAR, K_CUR)
IF (I_CUR /= IR_RUN .OR. J_CUR /= JR_RUN .OR. K_CUR /= KR_RUN) CELLS_CHANGED_LOC = .TRUE.

SOA%X(S)         = BC%X
SOA%Y(S)         = BC%Y
SOA%Z(S)         = BC%Z
SOA%U(S)         = LP%U
SOA%V(S)         = LP%V
SOA%W(S)         = LP%W
SOA%R(S)         = LP%RADIUS
SOA%MASS(S)      = LP%MASS
SOA%PWT(S)       = LP%PWT
SOA%RVC(S)       = LP%RVC
SOA%T_INSERT(S)  = LP%T_INSERT
SOA%I_CELL(S)    = I_CUR
SOA%J_CELL(S)    = J_CUR
SOA%K_CELL(S)    = K_CUR
SOA%KEY(S)       = PART_CELL_KEY(I_CUR, J_CUR, K_CUR, IBAR, JBAR, KBAR, PART_SOA_SORT_MODE)
SOA%IOR(S)       = BC%IOR
SOA%WALL_IDX(S)  = LP%WALL_INDEX
SOA%CFACE_IDX(S) = LP%CFACE_INDEX

IS_SURF = (LP%WALL_INDEX > 0 .OR. LP%CFACE_INDEX > 0)
IF (IS_SURF .NEQV. WAS_SURF) THEN
   IF (IS_SURF) THEN
      SURF_DELTA = SURF_DELTA + 1
   ELSE
      SURF_DELTA = SURF_DELTA - 1
   ENDIF
ENDIF

END SUBROUTINE MOVE_PARTICLE_GENERAL_SOA


!> \brief Physics-based water droplet wall impact: effusivity Leidenfrost rebound, Mundo-Sommerfeld splash,
!> Eulerian wall-film deposition (Mode W1), or upgraded Lagrangian Nusselt trickle + pore sorption (Mode W2).

SUBROUTINE APPLY_WATER_WALL_IMPACT(NM,IW,LP,LPC,BC,DT_STEP,USE_OMP_LOCK,HANDLED,ABSORBED_EULER, &
                                   IOR_ORIG,IIG_ORIG,JJG_ORIG,KKG_ORIG)

INTEGER, INTENT(IN) :: NM,IW,IOR_ORIG,IIG_ORIG,JJG_ORIG,KKG_ORIG
REAL(EB), INTENT(IN) :: DT_STEP
LOGICAL, INTENT(IN) :: USE_OMP_LOCK
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER, INTENT(INOUT) :: LP
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER, INTENT(IN) :: LPC
TYPE(BOUNDARY_COORD_TYPE), POINTER, INTENT(INOUT) :: BC
LOGICAL, INTENT(OUT) :: HANDLED,ABSORBED_EULER

REAL :: RN_LOC,RN2_LOC
REAL(EB) :: U_NORM,D_DROP,RHO_W,SIGMA_W,MU_W,WE_N,RE_N,K_MUNDO,TMP_D,EFFUS_W,T_MFB_LOC,E_REST,&
            F_SPLASH,F_REB_DRY,F_DEP,MPUA_TOT,MPUA_DEP,H_DEP_ADD,THETA_R,PORE_AVAIL,MPUA_WICK,&
            H_EFF_LOC,H_RET_LOC,U_NUSS_LOC,F_IMP_COOL,M_PORE_LOC,F_PORE_ACC,RVC_ORIG,DM_DEN_SUB,&
            LCAP_P,RW_P,TH_EFF_P,DPIN_P,H_RET_PEND,M_PEND_CAP,DH_BRT_LOC,MPUA_BRT_LOC
LOGICAL  :: IS_LIQ_POOL_W
TYPE(MESH_TYPE), POINTER :: M_LOC
TYPE(WALL_TYPE), POINTER :: WC_W
TYPE(SURFACE_TYPE), POINTER :: SF_W
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1_W,LP_B1_LOC
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2_W

HANDLED        = .FALSE.
ABSORBED_EULER = .FALSE.
M_LOC => MESHES(NM)
WC_W  => M_LOC%WALL(IW)
IF (WC_W%B1_INDEX <= 0 .OR. WC_W%B2_INDEX <= 0) RETURN
SF_W  => SURFACE(WC_W%SURF_INDEX)
IF (.NOT.SF_W%ALLOW_SURFACE_PARTICLES) RETURN

B1_W      => M_LOC%BOUNDARY_PROP1(WC_W%B1_INDEX)
B2_W      => M_LOC%BOUNDARY_PROP2(WC_W%B2_INDEX)
LP_B1_LOC => M_LOC%BOUNDARY_PROP1(LP%B1_INDEX)

HANDLED = .TRUE.
RHO_W   = MAX(100._EB, LPC%DENSITY)
SIGMA_W = MAX(0.01_EB, LPC%SURFACE_TENSION)
TMP_D   = MIN(373.15_EB, MAX(273.15_EB, LP_B1_LOC%TMP_F))
MU_W    = MAX(2.8E-4_EB, 2.414E-5_EB * 10._EB**(247.8_EB / MAX(40._EB, TMP_D - 140._EB)))
D_DROP  = MAX(1.E-6_EB, 2._EB*LP%RADIUS)

SELECT CASE(BC%IOR)
   CASE( 1,-1) ; U_NORM = ABS(LP%U)
   CASE( 2,-2) ; U_NORM = ABS(LP%V)
   CASE( 3,-3) ; U_NORM = ABS(LP%W)
   CASE DEFAULT; U_NORM = SQRT(LP%U**2 + LP%V**2 + LP%W**2)
END SELECT
U_NORM  = MAX(0.01_EB, U_NORM)
WE_N    = RHO_W * D_DROP * U_NORM**2 / SIGMA_W
RE_N    = RHO_W * D_DROP * U_NORM / MU_W
K_MUNDO = SQRT(WE_N) * SQRT(SQRT(RE_N))

! Henry (1974) / Baumeister effusivity-scaled dynamic Leidenfrost temperature T_L,dyn
EFFUS_W   = 1580._EB ! sqrt(k*rho*cp) of liquid water (J/m2/K/s^0.5)
T_MFB_LOC = 503.15_EB + 0.42_EB*MAX(0._EB, 503.15_EB - TMP_D)*(EFFUS_W / MAX(100._EB, SF_W%EFFUSIVITY_SOLID))**0.60_EB
T_MFB_LOC = MAX(458.15_EB, MIN(623.15_EB, T_MFB_LOC))

MPUA_TOT = LP%PWT * LP%MASS / MAX(TWENTY_EPSILON_EB, B1_W%AREA)

! Partition impact into rebounded/splashed mass vs deposited wall liquid mass
! On upward-facing horizontal surfaces (BC%IOR == 3), gravity retains non-splashing Leidenfrost droplets on the surface.
IS_LIQ_POOL_W = (SF_W%MATERIAL_CLASS >= MATL_CLASS_LIQ_HYDROCARBON .AND. &
                 SF_W%MATERIAL_CLASS <= MATL_CLASS_LIQ_HEAVY)
LCAP_P     = SQRT(SIGMA_W / (RHO_W * MAX(1.E-3_EB, GRAV)))
RW_P       = MIN(2.5_EB, 1._EB + 1.8_EB*(MAX(0._EB, SF_W%SURFACE_ROUGHNESS_WET)/MAX(1.E-4_EB, LCAP_P))**0.65_EB)
TH_EFF_P   = SF_W%CONTACT_ANGLE_RAD
DPIN_P     = MAX(0._EB, COS(MAX(0._EB, TH_EFF_P - 0.5_EB*RW_P*SF_W%CONTACT_ANGLE_HYST_RAD)) - &
                        COS(MIN(2.967_EB, TH_EFF_P + 0.5_EB*RW_P*SF_W%CONTACT_ANGLE_HYST_RAD)))
H_RET_PEND = 1.5E-4_EB * MAX(0.25_EB, (1._EB - COS(TH_EFF_P)) + 0.55_EB*DPIN_P) * SQRT(RW_P)
M_PEND_CAP = RHO_W * H_RET_PEND

F_REB_DRY  = 0._EB
F_IMP_COOL = 0._EB
DH_BRT_LOC = 0._EB
IF (BC%IOR /= 3 .AND. .NOT.IS_LIQ_POOL_W) THEN
   BRT_IMP_BLK: BLOCK
      REAL(EB) :: T_SURF_IMP,EFF_S_LOC,EFF_RATIO,T_CONT_IMP,TAU_RAY,BETA_MAX,A_CONT_EFF,&
                  DT_SAT,KV_FILM,RHO_V,MU_V,HV_EFF,DELTA_V_BRT,E_VAP_BRT,E_SEMI_BRT,&
                  PHI_TRANS_BRT,E_DROP_BRT,M_DROP_BRT,DH_TOT_BRT
      T_SURF_IMP = MERGE(B2_W%TMP_DRY_SUPP, B1_W%TMP_F, B2_W%TMP_DRY_SUPP > 200._EB)
      EFF_S_LOC  = MAX(100._EB, SF_W%EFFUSIVITY_SOLID)
      EFF_RATIO  = EFF_S_LOC / (EFF_S_LOC + EFFUS_W)
      T_CONT_IMP = TMP_D + EFF_RATIO * (T_SURF_IMP - TMP_D)
      IF ((T_SURF_IMP > T_MFB_LOC .OR. (T_SURF_IMP > 433.15_EB .AND. T_CONT_IMP > 413.15_EB)) .AND. &
          B2_W%M_WATER_FILM < 0.05_EB) THEN
         ! Breitenbach, Roisman & Tropea (2017) / Castanet et al. (2015, 2020) Rayleigh-period
         ! vapor-cushion conduction + transition-boiling intermittent contact cooling energy per drop
         TAU_RAY       = 0.25_EB * PI * SQRT(RHO_W * D_DROP**3 / SIGMA_W)
         BETA_MAX      = MAX(1._EB, 0.87_EB * WE_N**0.40_EB)
         A_CONT_EFF    = 0.25_EB * PI * (0.68_EB * BETA_MAX * D_DROP)**2
         DT_SAT        = MAX(10._EB, T_SURF_IMP - 373.15_EB)
         KV_FILM       = 0.038_EB
         RHO_V         = 0.52_EB
         MU_V          = 1.6E-5_EB
         HV_EFF        = 2.257E6_EB + 1000._EB * DT_SAT
         DELTA_V_BRT   = MAX(1.E-6_EB, 0.435_EB * ((KV_FILM * MU_V * DT_SAT * D_DROP**2) / &
                         MAX(1.E-20_EB, RHO_V * HV_EFF * RHO_W * U_NORM**2))**0.25_EB)
         E_VAP_BRT     = EFF_RATIO * (KV_FILM * DT_SAT / DELTA_V_BRT) * A_CONT_EFF * TAU_RAY
         E_SEMI_BRT    = (2._EB / SQRT(PI)) * (EFF_S_LOC * EFFUS_W / (EFF_S_LOC + EFFUS_W)) * &
                         MAX(0._EB, T_SURF_IMP - TMP_D) * A_CONT_EFF * SQRT(TAU_RAY)
         PHI_TRANS_BRT = EXP(-MAX(0._EB, T_SURF_IMP - 433.15_EB) / 45._EB)
         E_DROP_BRT    = E_VAP_BRT + PHI_TRANS_BRT * E_SEMI_BRT
         M_DROP_BRT    = MAX(1.E-15_EB, FOTHPI * RHO_W * (0.5_EB * D_DROP)**3)
         DH_TOT_BRT    = 4184._EB * MAX(0._EB, 373.15_EB - TMP_D) + 2.257E6_EB
         F_IMP_COOL    = MIN(0.35_EB, MAX(0.005_EB, E_DROP_BRT / MAX(1.E-9_EB, M_DROP_BRT * DH_TOT_BRT)))
         IF (F_IMP_COOL > 0._EB) DH_BRT_LOC = DH_TOT_BRT
         IF (B2_W%M_WATER_FILM < 0.005_EB) THEN
            F_REB_DRY  = MAX(0._EB, 1._EB - F_IMP_COOL)
         ELSE
            F_REB_DRY  = MAX(0._EB, (1._EB - B2_W%WET_FRACTION) * (1._EB - F_IMP_COOL))
         ENDIF
      ENDIF
   END BLOCK BRT_IMP_BLK
ENDIF

! Cossali, Coghe, & Marengo (1997) surface-roughness-modified Mundo-Sommerfeld corona splash threshold K_M,crit
F_SPLASH = 0._EB
SPLASH_ROUGH_BLK: BLOCK
   REAL(EB) :: KS_EFF_IMP,KM_CRIT_LOC,F_WET_AVAIL
   KS_EFF_IMP  = SF_W%SURFACE_ROUGHNESS_WET * (1._EB - 0.95_EB*B2_W%CARTON_BREACH)
   KM_CRIT_LOC = 57.7_EB * (0.62_EB + 0.38_EB * EXP(-12._EB * KS_EFF_IMP / MAX(1.E-5_EB, D_DROP)))
   IF (K_MUNDO > KM_CRIT_LOC .AND. F_REB_DRY < 0.99_EB) THEN
      F_WET_AVAIL = MERGE(B2_W%WET_FRACTION, 1._EB - F_REB_DRY, F_IMP_COOL > TWENTY_EPSILON_EB)
      F_SPLASH    = F_WET_AVAIL * MIN(0.55_EB, 0.25_EB*(1._EB - KM_CRIT_LOC/K_MUNDO))
   ENDIF
END BLOCK SPLASH_ROUGH_BLK
IF (BC%IOR == -3 .AND. .NOT.SF_W%ALLOW_UNDERSIDE_PARTICLES .AND. .NOT.IS_LIQ_POOL_W) THEN
   ! Overhanging pallet under-deck / ceiling retains capillary pendant droplets up to M_PEND_CAP + pore capacity, dripping excess
   IF (USE_OMP_LOCK .AND. SF_W%WALL_WATER_MODEL == WALL_WATER_LAGRANGIAN .AND. SF_W%PORE_CAPACITY_MPUA > TWENTY_EPSILON_EB) THEN
      !$OMP CRITICAL(PART_PORE_CRIT)
      M_PORE_LOC = B2_W%M_PORE_WATER
      !$OMP END CRITICAL(PART_PORE_CRIT)
   ELSE
      M_PORE_LOC = B2_W%M_PORE_WATER
   ENDIF
   IF (B2_W%M_WATER_FILM + M_PORE_LOC > M_PEND_CAP + SF_W%PORE_CAPACITY_MPUA) THEN
      F_SPLASH = MAX(F_SPLASH, 0.85_EB*(1._EB - F_REB_DRY))
   ENDIF
ENDIF

F_DEP = MAX(0._EB, MIN(1._EB, 1._EB - F_REB_DRY - F_SPLASH))

IF (SF_W%WALL_WATER_MODEL == WALL_WATER_EULERIAN) THEN
   IF (F_DEP >= 0.999_EB) F_DEP = 1._EB
   MPUA_DEP  = F_DEP * MPUA_TOT
   H_DEP_ADD = MPUA_DEP * TMP_D
   IF (ACCUMULATE_WATER .AND. .NOT.LP%SPLAT .AND. LPC%ADHERE_TO_SOLID .AND. MPUA_DEP > 0._EB) THEN
      !$OMP ATOMIC UPDATE
      B2_W%A_LP_MPUA(LPC%ARRAY_INDEX) = B2_W%A_LP_MPUA(LPC%ARRAY_INDEX) + MPUA_DEP
   ENDIF
   IF (MPUA_DEP > TWENTY_EPSILON_EB) THEN
      !$OMP ATOMIC UPDATE
      B2_W%M_DEP_STEP = B2_W%M_DEP_STEP + MPUA_DEP
      !$OMP ATOMIC UPDATE
      B2_W%H_DEP_STEP = B2_W%H_DEP_STEP + H_DEP_ADD
      IF (F_IMP_COOL > TWENTY_EPSILON_EB .AND. DH_BRT_LOC > TWENTY_EPSILON_EB) THEN
         MPUA_BRT_LOC = MIN(MPUA_DEP, F_IMP_COOL * MPUA_TOT)
         !$OMP ATOMIC UPDATE
         B2_W%E_BRT_ACCUM = B2_W%E_BRT_ACCUM + MPUA_BRT_LOC * DH_BRT_LOC
      ENDIF
      IF (IOR_ORIG == 0 .AND. LPC%ARRAY_INDEX > 0 .AND. ALLOCATED(M_LOC%AVG_DROP_DEN) .AND. &
          IIG_ORIG >= 1 .AND. IIG_ORIG <= M_LOC%IBAR .AND. JJG_ORIG >= 1 .AND. JJG_ORIG <= M_LOC%JBAR .AND. &
          KKG_ORIG >= 1 .AND. KKG_ORIG <= M_LOC%KBAR) THEN
         CALL GET_RVC(NM, IIG_ORIG, JJG_ORIG, KKG_ORIG, RVC_ORIG)
         DM_DEN_SUB = (1._EB - LPC%RUNNING_AVERAGE_FACTOR) * MPUA_DEP * B1_W%AREA * RVC_ORIG
         !$OMP ATOMIC UPDATE
         M_LOC%AVG_DROP_DEN(IIG_ORIG,JJG_ORIG,KKG_ORIG,LPC%ARRAY_INDEX) = &
            M_LOC%AVG_DROP_DEN(IIG_ORIG,JJG_ORIG,KKG_ORIG,LPC%ARRAY_INDEX) - DM_DEN_SUB
      ENDIF
   ENDIF
   IF (F_DEP >= 0.999_EB) THEN
      LP%SPLAT      = .TRUE.
      LP%PWT        = 0._EB
      LP%RADIUS     = 0.5_EB * LPC%KILL_RADIUS
      LP%WALL_INDEX = 0
      BC%IOR        = 0
      ABSORBED_EULER= .TRUE.
      RETURN
   ELSE
      ! Rebound / splash parcel returns to free gas flight with Mundo-Tropea-Sommerfeld (1995) secondary daughter breakup
      ! conserving total ejected mass (PWT_new * MASS_new == PWT_old * MASS_old * (1 - F_DEP)) to machine precision.
      IF (USE_OMP_LOCK) THEN
         !$OMP CRITICAL(PART_RNG_CRIT)
         CALL RANDOM_NUMBER(RN_LOC)
         CALL RANDOM_NUMBER(RN2_LOC)
         !$OMP END CRITICAL(PART_RNG_CRIT)
      ELSE
         CALL RANDOM_NUMBER(RN_LOC)
         CALL RANDOM_NUMBER(RN2_LOC)
      ENDIF
      SEC_BREAKUP_BLK: BLOCK
         REAL(EB) :: M_EJECT_TOT,D_RATIO_MED,RR_FAC,R_SEC_NEW,M_SEC_NEW,E_TAN,SGN_IOR,&
                     ALPHA_COR,E_COR,V_COR,V_RAD_COR,U_IMP_SQ,U_OUT_SQ,V_SCALE
         LOGICAL  :: IS_CORONA
         M_EJECT_TOT = LP%PWT * LP%MASS * MAX(0._EB, 1._EB - F_DEP)
         IS_CORONA   = (F_SPLASH >= F_REB_DRY .AND. F_SPLASH > 1.E-3_EB)
         IF (IS_CORONA) THEN
            ! Mundo-Sommerfeld / Cossali corona-splash daughter spectrum: d_50,sec / d_0 = 8.72 * K_M^(-0.62)
            D_RATIO_MED = MAX(0.14_EB, MIN(0.75_EB, 8.72_EB * MAX(40._EB, K_MUNDO)**(-0.62_EB)))
            RR_FAC      = MAX(0.45_EB, MIN(1.65_EB, &
                          (-LOG(MAX(1.E-4_EB, 1._EB - REAL(RN2_LOC,EB))) / 0.693147_EB)**(1._EB/2.4_EB)))
            R_SEC_NEW   = MAX(2.2_EB*LPC%KILL_RADIUS, 0.5_EB*D_DROP*D_RATIO_MED*RR_FAC)
            E_REST      = MAX(0.15_EB, MIN(0.45_EB, 0.18_EB + 0.22_EB*(1._EB - 40._EB/MAX(40._EB, K_MUNDO))))
            E_TAN       = 0.68_EB
         ELSE
            ! Biance / Chandra pancake-rebound breakup at elevated normal Weber number
            D_RATIO_MED = MAX(0.35_EB, MIN(1.0_EB, (1._EB + 0.08_EB*MAX(0._EB, WE_N - 30._EB))**(-ONTH)))
            R_SEC_NEW   = MAX(2.2_EB*LPC%KILL_RADIUS, 0.5_EB*D_DROP*D_RATIO_MED)
            E_REST      = MIN(0.60_EB, 0.20_EB + 0.003_EB*MIN(WE_N, 150._EB))
            E_TAN       = 0.85_EB
         ENDIF
         U_IMP_SQ     = MAX(U_NORM**2, LP%U**2 + LP%V**2 + LP%W**2)
         M_SEC_NEW    = FOTHPI * RHO_W * R_SEC_NEW**3
         LP%RADIUS    = R_SEC_NEW
         LP%MASS      = M_SEC_NEW
         LP_B1_LOC%AREA = 4._EB * PI * R_SEC_NEW**2
         LP%PWT       = M_EJECT_TOT / MAX(TINY_EB, M_SEC_NEW)
         LP%T_BREAKUP = 0._EB
         THETA_R      = TWOPI * REAL(RN_LOC,EB)
         SGN_IOR      = SIGN(1._EB, REAL(BC%IOR,EB))
         SELECT CASE(BC%IOR)
            CASE( 1,-1)
               LP%U = SGN_IOR*E_REST*U_NORM
               LP%V = E_TAN*LP%V + 0.35_EB*U_NORM*COS(THETA_R)
               LP%W = E_TAN*LP%W + 0.35_EB*U_NORM*SIN(THETA_R)
            CASE( 2,-2)
               LP%V = SGN_IOR*E_REST*U_NORM
               LP%U = E_TAN*LP%U + 0.35_EB*U_NORM*COS(THETA_R)
               LP%W = E_TAN*LP%W + 0.35_EB*U_NORM*SIN(THETA_R)
            CASE( 3)
               IF (IS_CORONA) THEN
                  ! Upward corona sheet launch at 25..55 deg above horizontal deckboard (Mundo et al. 1995)
                  ALPHA_COR = (25._EB + 30._EB*REAL(RN2_LOC,EB)) * (PI / 180._EB)
                  E_COR     = MIN(0.72_EB, MAX(0.45_EB, 0.46_EB + 0.24_EB*(1._EB - 40._EB/MAX(40._EB, K_MUNDO))))
                  V_COR     = E_COR * SQRT(U_IMP_SQ)
                  V_RAD_COR = V_COR * COS(ALPHA_COR)
                  LP%W      = V_COR * SIN(ALPHA_COR)
                  LP%U      = 0.30_EB*E_TAN*LP%U + V_RAD_COR*COS(THETA_R)
                  LP%V      = 0.30_EB*E_TAN*LP%V + V_RAD_COR*SIN(THETA_R)
               ELSE
                  LP%W = E_REST*U_NORM
                  LP%U = E_TAN*LP%U + 0.38_EB*U_NORM*COS(THETA_R)
                  LP%V = E_TAN*LP%V + 0.38_EB*U_NORM*SIN(THETA_R)
               ENDIF
            CASE(-3)
               LP%W = -MAX(0.10_EB, E_REST*U_NORM)
               LP%U = 0.50_EB*E_TAN*LP%U + 0.20_EB*U_NORM*COS(THETA_R)
               LP%V = 0.50_EB*E_TAN*LP%V + 0.20_EB*U_NORM*SIN(THETA_R)
         END SELECT
         U_OUT_SQ = LP%U**2 + LP%V**2 + LP%W**2
         IF (U_OUT_SQ > 0.72_EB*U_IMP_SQ .AND. U_OUT_SQ > TWENTY_EPSILON_EB) THEN
            V_SCALE = SQRT(0.72_EB*U_IMP_SQ / U_OUT_SQ)
            LP%U = LP%U * V_SCALE
            LP%V = LP%V * V_SCALE
            LP%W = LP%W * V_SCALE
         ENDIF
      END BLOCK SEC_BREAKUP_BLK
      BC%IOR        = 0
      LP%WALL_INDEX = 0
      RETURN
   ENDIF
ELSE ! WALL_WATER_LAGRANGIAN (Mode W2): whole-parcel stochastic Russian-roulette impact for 100% mass conservation
   IF (USE_OMP_LOCK) THEN
      !$OMP CRITICAL(PART_RNG_CRIT)
      CALL RANDOM_NUMBER(RN_LOC)
      CALL RANDOM_NUMBER(RN2_LOC)
      !$OMP END CRITICAL(PART_RNG_CRIT)
   ELSE
      CALL RANDOM_NUMBER(RN_LOC)
      CALL RANDOM_NUMBER(RN2_LOC)
   ENDIF
   IF (REAL(RN_LOC,EB) > F_DEP) THEN
      W2_REBOUND_BLK: BLOCK
         REAL(EB) :: SGN_W2,ALPHA_W2,E_COR_W2,V_COR_W2,U_IN_SQ_W2,U_OUT_SQ_W2,V_SC_W2
         U_IN_SQ_W2   = MAX(U_NORM**2, LP%U**2 + LP%V**2 + LP%W**2)
         E_REST       = MIN(0.60_EB, 0.20_EB + 0.003_EB*MIN(WE_N, 150._EB))
         THETA_R      = TWOPI * REAL(RN2_LOC,EB)
         SGN_W2       = SIGN(1._EB, REAL(BC%IOR,EB))
         LP%T_BREAKUP = 0._EB
         SELECT CASE(BC%IOR)
            CASE( 1,-1)
               LP%U = SGN_W2*E_REST*U_NORM
               LP%V = 0.75_EB*LP%V + 0.25_EB*U_NORM*COS(THETA_R)
               LP%W = 0.75_EB*LP%W + 0.25_EB*U_NORM*SIN(THETA_R)
            CASE( 2,-2)
               LP%V = SGN_W2*E_REST*U_NORM
               LP%U = 0.75_EB*LP%U + 0.25_EB*U_NORM*COS(THETA_R)
               LP%W = 0.75_EB*LP%W + 0.25_EB*U_NORM*SIN(THETA_R)
            CASE( 3)
               IF (F_SPLASH >= F_REB_DRY .AND. F_SPLASH > 1.E-3_EB) THEN
                  ALPHA_W2 = (25._EB + 30._EB*REAL(RN2_LOC,EB)) * (PI / 180._EB)
                  E_COR_W2 = MIN(0.72_EB, MAX(0.45_EB, 0.46_EB + 0.24_EB*(1._EB - 40._EB/MAX(40._EB, K_MUNDO))))
                  V_COR_W2 = E_COR_W2 * SQRT(U_IN_SQ_W2)
                  LP%W     = V_COR_W2 * SIN(ALPHA_W2)
                  LP%U     = 0.25_EB*LP%U + V_COR_W2*COS(ALPHA_W2)*COS(THETA_R)
                  LP%V     = 0.25_EB*LP%V + V_COR_W2*COS(ALPHA_W2)*SIN(THETA_R)
               ELSE
                  LP%W = E_REST*U_NORM
                  LP%U = 0.75_EB*LP%U + 0.30_EB*U_NORM*COS(THETA_R)
                  LP%V = 0.75_EB*LP%V + 0.30_EB*U_NORM*SIN(THETA_R)
               ENDIF
            CASE(-3)
               LP%W = -MAX(0.10_EB, E_REST*U_NORM)
               LP%U = 0.50_EB*LP%U + 0.20_EB*U_NORM*COS(THETA_R)
               LP%V = 0.50_EB*LP%V + 0.20_EB*U_NORM*SIN(THETA_R)
         END SELECT
         U_OUT_SQ_W2 = LP%U**2 + LP%V**2 + LP%W**2
         IF (U_OUT_SQ_W2 > 0.72_EB*U_IN_SQ_W2 .AND. U_OUT_SQ_W2 > TWENTY_EPSILON_EB) THEN
            V_SC_W2 = SQRT(0.72_EB*U_IN_SQ_W2 / U_OUT_SQ_W2)
            LP%U = LP%U * V_SC_W2
            LP%V = LP%V * V_SC_W2
            LP%W = LP%W * V_SC_W2
         ENDIF
      END BLOCK W2_REBOUND_BLK
      BC%IOR        = 0
      LP%WALL_INDEX = 0
      RETURN
   ENDIF
   MPUA_DEP = MPUA_TOT
   IF (ACCUMULATE_WATER .AND. .NOT.LP%SPLAT .AND. LPC%ADHERE_TO_SOLID .AND. MPUA_DEP > 0._EB) THEN
      !$OMP ATOMIC UPDATE
      B2_W%A_LP_MPUA(LPC%ARRAY_INDEX) = B2_W%A_LP_MPUA(LPC%ARRAY_INDEX) + MPUA_DEP
   ENDIF
   ! Race-free capillary pore-wicking into immobilized B2%M_PORE_WATER with exact 1:1 LP%PWT conservation
   MPUA_WICK = 0._EB
   IF (SF_W%PORE_CAPACITY_MPUA > TWENTY_EPSILON_EB .AND. MPUA_TOT > TWENTY_EPSILON_EB) THEN
      IF (USE_OMP_LOCK) THEN
         !$OMP CRITICAL(PART_PORE_CRIT)
         F_PORE_ACC = MERGE(MAX(0.05_EB, B2_W%QUENCH_FRACTION), 1._EB, &
                      MERGE(B2_W%TMP_DRY_SUPP, B1_W%TMP_F, B2_W%TMP_DRY_SUPP > 200._EB) > T_MFB_LOC)
         PORE_AVAIL = MAX(0._EB, F_PORE_ACC*SF_W%PORE_CAPACITY_MPUA - B2_W%M_PORE_WATER)
         MPUA_WICK  = MIN(PORE_AVAIL, MPUA_TOT * MIN(0.5_EB, DT_STEP/2.0_EB))
         IF (MPUA_WICK > TWENTY_EPSILON_EB) THEN
            M_PORE_LOC        = B2_W%M_PORE_WATER
            B2_W%M_PORE_WATER = M_PORE_LOC + MPUA_WICK
            IF (B2_W%TMP_WATER_FILM < 250._EB) B2_W%TMP_WATER_FILM = TMP_D
            B2_W%TMP_WATER_FILM = MIN(373.15_EB, MAX(273.15_EB, &
                                  (M_PORE_LOC*B2_W%TMP_WATER_FILM + MPUA_WICK*TMP_D)/B2_W%M_PORE_WATER))
            LP%PWT            = LP%PWT * MAX(0._EB, 1._EB - MPUA_WICK/MPUA_TOT)
         ENDIF
         !$OMP END CRITICAL(PART_PORE_CRIT)
      ELSE
         F_PORE_ACC = MERGE(MAX(0.05_EB, B2_W%QUENCH_FRACTION), 1._EB, &
                      MERGE(B2_W%TMP_DRY_SUPP, B1_W%TMP_F, B2_W%TMP_DRY_SUPP > 200._EB) > T_MFB_LOC)
         PORE_AVAIL = MAX(0._EB, F_PORE_ACC*SF_W%PORE_CAPACITY_MPUA - B2_W%M_PORE_WATER)
         MPUA_WICK  = MIN(PORE_AVAIL, MPUA_TOT * MIN(0.5_EB, DT_STEP/2.0_EB))
         IF (MPUA_WICK > TWENTY_EPSILON_EB) THEN
            M_PORE_LOC        = B2_W%M_PORE_WATER
            B2_W%M_PORE_WATER = M_PORE_LOC + MPUA_WICK
            IF (B2_W%TMP_WATER_FILM < 250._EB) B2_W%TMP_WATER_FILM = TMP_D
            B2_W%TMP_WATER_FILM = MIN(373.15_EB, MAX(273.15_EB, &
                                  (M_PORE_LOC*B2_W%TMP_WATER_FILM + MPUA_WICK*TMP_D)/B2_W%M_PORE_WATER))
            LP%PWT            = LP%PWT * MAX(0._EB, 1._EB - MPUA_WICK/MPUA_TOT)
         ENDIF
      ENDIF
      IF (MPUA_WICK > TWENTY_EPSILON_EB .AND. IOR_ORIG == 0 .AND. LPC%ARRAY_INDEX > 0 .AND. &
          ALLOCATED(M_LOC%AVG_DROP_DEN) .AND. IIG_ORIG >= 1 .AND. IIG_ORIG <= M_LOC%IBAR .AND. &
          JJG_ORIG >= 1 .AND. JJG_ORIG <= M_LOC%JBAR .AND. KKG_ORIG >= 1 .AND. KKG_ORIG <= M_LOC%KBAR) THEN
         CALL GET_RVC(NM, IIG_ORIG, JJG_ORIG, KKG_ORIG, RVC_ORIG)
         DM_DEN_SUB = (1._EB - LPC%RUNNING_AVERAGE_FACTOR) * MPUA_WICK * B1_W%AREA * RVC_ORIG
         !$OMP ATOMIC UPDATE
         M_LOC%AVG_DROP_DEN(IIG_ORIG,JJG_ORIG,KKG_ORIG,LPC%ARRAY_INDEX) = &
            M_LOC%AVG_DROP_DEN(IIG_ORIG,JJG_ORIG,KKG_ORIG,LPC%ARRAY_INDEX) - DM_DEN_SUB
      ENDIF
   ENDIF
   ! Compute Nusselt gravity-viscous trickle velocity with capillary retention & quench-front arrest
   IF (BC%IOR == 3) THEN
      H_RET_LOC = MIN(3.0E-3_EB, 0.25_EB * SQRT(2._EB*SIGMA_W*MAX(0._EB, 1._EB - COS(SF_W%CONTACT_ANGLE_RAD)) / &
                       (RHO_W*MAX(1.E-3_EB, GRAV))))
   ELSEIF (BC%IOR == -3) THEN
      H_RET_LOC = H_RET_PEND
   ELSE
      H_RET_LOC = 1.0E-4_EB * MAX(0.15_EB, 1._EB - COS(SF_W%CONTACT_ANGLE_RAD))
   ENDIF
   H_EFF_LOC = MAX(0._EB, B2_W%LP_MPUA(LPC%ARRAY_INDEX) + LP%PWT*LP%MASS/MAX(TWENTY_EPSILON_EB, B1_W%AREA)) / RHO_W
   IF (H_EFF_LOC > H_RET_LOC) THEN
      U_NUSS_LOC = MIN(0.60_EB, MAX(0.015_EB, RHO_W*MAX(0._EB, -GVEC(3))*(H_EFF_LOC - H_RET_LOC)**2 / (3._EB*MU_W)))
   ELSE
      U_NUSS_LOC = 0._EB
   ENDIF
   IF (MERGE(B2_W%TMP_DRY_SUPP, B1_W%TMP_F, B2_W%TMP_DRY_SUPP > 200._EB) > T_MFB_LOC .AND. &
       B2_W%QUENCH_FRACTION < 0.98_EB) THEN
      U_NUSS_LOC = 0._EB
   ENDIF
   SELECT CASE(BC%IOR)
      CASE(-2:-1,1:2)
         LP%SPLAT = .TRUE.
         LP%U = 0._EB ; LP%V = 0._EB
         LP%W = -U_NUSS_LOC
      CASE(-3)
         IF (.NOT.SF_W%ALLOW_UNDERSIDE_PARTICLES .AND. H_EFF_LOC > H_RET_LOC) THEN
            LP%U = 0._EB ; LP%V = 0._EB
            LP%W = -MAX(0.10_EB, LPC%VERTICAL_VELOCITY)
            BC%IOR = 0 ; LP%WALL_INDEX = 0
         ELSE
            LP%SPLAT = .TRUE.
            LP%U = 0._EB ; LP%V = 0._EB ; LP%W = 0._EB
         ENDIF
      CASE(3)
         LP%SPLAT = .TRUE.
         THETA_R = TWOPI * REAL(RN2_LOC,EB)
         U_NUSS_LOC = MIN(0.25_EB, MAX(0.02_EB, U_NUSS_LOC))
         IF (H_EFF_LOC <= H_RET_LOC) U_NUSS_LOC = 0._EB
         LP%U = U_NUSS_LOC * COS(THETA_R)
         LP%V = U_NUSS_LOC * SIN(THETA_R)
         LP%W = 0._EB
   END SELECT
ENDIF

END SUBROUTINE APPLY_WATER_WALL_IMPACT


!> \brief Mode W2 (LAGRANGIAN_UPGRADED): Update Nusselt gravity-viscous velocity, quench-front arrest, capillary bleed,
!> and attached Coanda top-to-vertical corner wrap around OBST edges without detaching into plume updrafts.

SUBROUTINE APPLY_LAGRANGIAN_EDGE_AND_TRICKLE(NM,IIG_PREV,JJG_PREV,KKG_PREV,DT_STEP,USE_OMP_LOCK, &
                                             LP,LPC,BC,WRAPPED_OUT)

INTEGER, INTENT(IN) :: NM,IIG_PREV,JJG_PREV,KKG_PREV
REAL(EB), INTENT(IN) :: DT_STEP
LOGICAL, INTENT(IN) :: USE_OMP_LOCK
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER, INTENT(INOUT) :: LP
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER, INTENT(IN) :: LPC
TYPE(BOUNDARY_COORD_TYPE), POINTER, INTENT(INOUT) :: BC
LOGICAL, INTENT(OUT) :: WRAPPED_OUT

INTEGER :: IW_CUR,IW_OLD,DI_E,DJ_E,IOR_SIDE,IC_SIDE,IW_SIDE
REAL :: RN_TRK
REAL(EB) :: RHO_W,SIGMA_W,MU_W,TMP_D,H_RET_LOC,H_EFF_LOC,U_NUSS_LOC,T_MFB_LOC,PORE_AVAIL,MPUA_LOC,&
            MPUA_WICK,M_PORE_OLD,F_PORE_ACC,U_HORIZ_CUR,U_SPREAD,THETA_TRK
TYPE(MESH_TYPE), POINTER :: M_LOC
TYPE(WALL_TYPE), POINTER :: WC_LOC
TYPE(SURFACE_TYPE), POINTER :: SF_LOC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1_LOC
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2_LOC

WRAPPED_OUT = .FALSE.
IF (.NOT.USE_OMP_LOCK .AND. DT_STEP <= 0._EB) CONTINUE
M_LOC  => MESHES(NM)
IW_CUR = LP%WALL_INDEX

! Check if particle is still on a solid wall cell
IF (IW_CUR > 0) THEN
   IF (M_LOC%WALL(IW_CUR)%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
      WC_LOC => M_LOC%WALL(IW_CUR)
      SF_LOC => SURFACE(WC_LOC%SURF_INDEX)
      IF (.NOT.SF_LOC%WATER_SUPPRESSION_ACTIVE .OR. SF_LOC%WALL_WATER_MODEL /= WALL_WATER_LAGRANGIAN) RETURN
      IF (WC_LOC%B1_INDEX <= 0 .OR. WC_LOC%B2_INDEX <= 0) RETURN
      B1_LOC => M_LOC%BOUNDARY_PROP1(WC_LOC%B1_INDEX)
      B2_LOC => M_LOC%BOUNDARY_PROP2(WC_LOC%B2_INDEX)
      RHO_W   = MAX(100._EB, LPC%DENSITY)
      SIGMA_W = MAX(0.01_EB, LPC%SURFACE_TENSION)
      TMP_D   = MIN(373.15_EB, MAX(273.15_EB, M_LOC%BOUNDARY_PROP1(LP%B1_INDEX)%TMP_F))
      MU_W    = MAX(2.8E-4_EB, 2.414E-5_EB * 10._EB**(247.8_EB / MAX(40._EB, TMP_D - 140._EB)))
      T_MFB_LOC = MAX(488.15_EB, MIN(558.15_EB, &
                  503.15_EB + 0.16_EB*MAX(0._EB,503.15_EB-TMP_D)*(1580._EB/MAX(100._EB,SF_LOC%EFFUSIVITY_SOLID))**0.35_EB))
      MPUA_LOC  = LP%PWT * LP%MASS / MAX(TWENTY_EPSILON_EB, B1_LOC%AREA)
      IF (SF_LOC%PORE_CAPACITY_MPUA > TWENTY_EPSILON_EB .AND. MPUA_LOC > TWENTY_EPSILON_EB) THEN
         IF (USE_OMP_LOCK) THEN
            !$OMP CRITICAL(PART_PORE_CRIT)
            F_PORE_ACC = MERGE(MAX(0.05_EB, B2_LOC%QUENCH_FRACTION), 1._EB, &
                         MERGE(B2_LOC%TMP_DRY_SUPP, B1_LOC%TMP_F, B2_LOC%TMP_DRY_SUPP > 200._EB) > T_MFB_LOC)
            PORE_AVAIL = MAX(0._EB, F_PORE_ACC*SF_LOC%PORE_CAPACITY_MPUA - B2_LOC%M_PORE_WATER)
            MPUA_WICK  = MIN(PORE_AVAIL, MPUA_LOC * MIN(0.5_EB, DT_STEP/2.0_EB))
            IF (MPUA_WICK > TWENTY_EPSILON_EB) THEN
               M_PORE_OLD          = B2_LOC%M_PORE_WATER
               B2_LOC%M_PORE_WATER = M_PORE_OLD + MPUA_WICK
               IF (B2_LOC%TMP_WATER_FILM < 250._EB) B2_LOC%TMP_WATER_FILM = TMP_D
               B2_LOC%TMP_WATER_FILM = MIN(373.15_EB, MAX(273.15_EB, &
                                       (M_PORE_OLD*B2_LOC%TMP_WATER_FILM + MPUA_WICK*TMP_D)/B2_LOC%M_PORE_WATER))
               LP%PWT              = LP%PWT * MAX(0._EB, 1._EB - MPUA_WICK/MPUA_LOC)
            ENDIF
            !$OMP END CRITICAL(PART_PORE_CRIT)
         ELSE
            F_PORE_ACC = MERGE(MAX(0.05_EB, B2_LOC%QUENCH_FRACTION), 1._EB, &
                         MERGE(B2_LOC%TMP_DRY_SUPP, B1_LOC%TMP_F, B2_LOC%TMP_DRY_SUPP > 200._EB) > T_MFB_LOC)
            PORE_AVAIL = MAX(0._EB, F_PORE_ACC*SF_LOC%PORE_CAPACITY_MPUA - B2_LOC%M_PORE_WATER)
            MPUA_WICK  = MIN(PORE_AVAIL, MPUA_LOC * MIN(0.5_EB, DT_STEP/2.0_EB))
            IF (MPUA_WICK > TWENTY_EPSILON_EB) THEN
               M_PORE_OLD          = B2_LOC%M_PORE_WATER
               B2_LOC%M_PORE_WATER = M_PORE_OLD + MPUA_WICK
               IF (B2_LOC%TMP_WATER_FILM < 250._EB) B2_LOC%TMP_WATER_FILM = TMP_D
               B2_LOC%TMP_WATER_FILM = MIN(373.15_EB, MAX(273.15_EB, &
                                       (M_PORE_OLD*B2_LOC%TMP_WATER_FILM + MPUA_WICK*TMP_D)/B2_LOC%M_PORE_WATER))
               LP%PWT              = LP%PWT * MAX(0._EB, 1._EB - MPUA_WICK/MPUA_LOC)
            ENDIF
         ENDIF
      ENDIF
      IF (BC%IOR == 3) THEN
         H_RET_LOC = MIN(3.0E-3_EB, 0.25_EB * SQRT(2._EB*SIGMA_W*MAX(0._EB, 1._EB - COS(SF_LOC%CONTACT_ANGLE_RAD)) / &
                          (RHO_W*MAX(1.E-3_EB, GRAV))))
      ELSEIF (BC%IOR == -3) THEN
         H_RET_LOC = 1.5E-4_EB * MAX(0.25_EB, 1._EB - COS(SF_LOC%CONTACT_ANGLE_RAD))
      ELSE
         H_RET_LOC = 1.0E-4_EB * MAX(0.15_EB, 1._EB - COS(SF_LOC%CONTACT_ANGLE_RAD))
      ENDIF
      H_EFF_LOC = MAX(B2_LOC%LP_MPUA(LPC%ARRAY_INDEX), MPUA_LOC) / RHO_W
      IF (H_EFF_LOC > H_RET_LOC) THEN
         U_NUSS_LOC = MIN(0.60_EB, MAX(0.015_EB, RHO_W*MAX(0._EB, -GVEC(3))*(H_EFF_LOC - H_RET_LOC)**2 / (3._EB*MU_W)))
      ELSE
         U_NUSS_LOC = 0._EB
      ENDIF
      IF (MERGE(B2_LOC%TMP_DRY_SUPP, B1_LOC%TMP_F, B2_LOC%TMP_DRY_SUPP > 200._EB) > T_MFB_LOC .AND. &
          B2_LOC%QUENCH_FRACTION < 0.98_EB) U_NUSS_LOC = 0._EB
      IF (ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) THEN
         LP%U = 0._EB ; LP%V = 0._EB ; LP%W = -U_NUSS_LOC
      ELSEIF (BC%IOR == -3) THEN
         IF (.NOT.SF_LOC%ALLOW_UNDERSIDE_PARTICLES .AND. H_EFF_LOC > H_RET_LOC) THEN
            BC%Z = Z(BC%KKG) - 0.05_EB*DZ(BC%KKG)
            LP%U = 0._EB ; LP%V = 0._EB ; LP%W = -MAX(0.10_EB, LPC%VERTICAL_VELOCITY)
            BC%IOR = 0 ; LP%WALL_INDEX = 0 ; WRAPPED_OUT = .TRUE.
         ELSE
            LP%U = 0._EB ; LP%V = 0._EB ; LP%W = 0._EB
         ENDIF
      ELSEIF (BC%IOR == 3) THEN
         IF (U_NUSS_LOC <= 0._EB) THEN
            LP%U = 0._EB ; LP%V = 0._EB ; LP%W = 0._EB
         ELSE
            U_SPREAD    = MIN(0.25_EB, MAX(0.02_EB, U_NUSS_LOC))
            U_HORIZ_CUR = SQRT(LP%U**2 + LP%V**2)
            IF (U_HORIZ_CUR > 1.E-4_EB) THEN
               LP%U = LP%U * (U_SPREAD / U_HORIZ_CUR)
               LP%V = LP%V * (U_SPREAD / U_HORIZ_CUR)
            ELSE
               IF (USE_OMP_LOCK) THEN
                  !$OMP CRITICAL(PART_RNG_CRIT)
                  CALL RANDOM_NUMBER(RN_TRK)
                  !$OMP END CRITICAL(PART_RNG_CRIT)
               ELSE
                  CALL RANDOM_NUMBER(RN_TRK)
               ENDIF
               THETA_TRK = TWOPI * REAL(RN_TRK,EB)
               LP%U = U_SPREAD * COS(THETA_TRK)
               LP%V = U_SPREAD * SIN(THETA_TRK)
            ENDIF
            LP%W = 0._EB
         ENDIF
      ENDIF
      RETURN
   ENDIF
ENDIF

! Particle stepped off a wall edge: check if its previous wall uses LAGRANGIAN_UPGRADED corner attachment
IF (IIG_PREV < 1 .OR. IIG_PREV > M_LOC%IBAR .OR. JJG_PREV < 1 .OR. JJG_PREV > M_LOC%JBAR .OR. &
    KKG_PREV < 1 .OR. KKG_PREV > M_LOC%KBAR) RETURN
IW_OLD = M_LOC%CELL(M_LOC%CELL_INDEX(IIG_PREV,JJG_PREV,KKG_PREV))%WALL_INDEX(-BC%IOR)
IF (IW_OLD <= 0) RETURN
IF (M_LOC%WALL(IW_OLD)%BOUNDARY_TYPE /= SOLID_BOUNDARY) RETURN
SF_LOC => SURFACE(M_LOC%WALL(IW_OLD)%SURF_INDEX)
IF (.NOT.SF_LOC%WATER_SUPPRESSION_ACTIVE .OR. SF_LOC%WALL_WATER_MODEL /= WALL_WATER_LAGRANGIAN) RETURN

IF (BC%IOR == 3 .AND. BC%KKG > 1) THEN
   ! Top-to-vertical-side Coanda corner wrap (IOR=3 -> IOR=+-1,+-2 without detaching into BC%IOR=0)
   DI_E = BC%IIG - IIG_PREV
   DJ_E = BC%JJG - JJG_PREV
   IOR_SIDE = 0
   IF (DI_E >= 1) THEN
      IOR_SIDE =  1
   ELSEIF (DI_E <= -1) THEN
      IOR_SIDE = -1
   ELSEIF (DJ_E >= 1) THEN
      IOR_SIDE =  2
   ELSEIF (DJ_E <= -1) THEN
      IOR_SIDE = -2
   ENDIF
   IF (IOR_SIDE /= 0 .AND. BC%IIG>=1 .AND. BC%IIG<=M_LOC%IBAR .AND. BC%JJG>=1 .AND. BC%JJG<=M_LOC%JBAR) THEN
      IC_SIDE = M_LOC%CELL_INDEX(BC%IIG, BC%JJG, BC%KKG-1)
      IF (.NOT.M_LOC%CELL(IC_SIDE)%SOLID) THEN
         IW_SIDE = M_LOC%CELL(IC_SIDE)%WALL_INDEX(-IOR_SIDE)
         IF (IW_SIDE > 0) THEN
            IF (M_LOC%WALL(IW_SIDE)%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
               LP%WALL_INDEX = IW_SIDE
               BC%IOR        = IOR_SIDE
               BC%KKG        = BC%KKG - 1
               BC%KK         = BC%KKG
               BC%Z          = Z(BC%KKG) - 0.05_EB*DZ(BC%KKG)
               SELECT CASE(IOR_SIDE)
                  CASE( 1) ; BC%X = X(BC%IIG-1) + 0.01_EB*DX(BC%IIG)
                  CASE(-1) ; BC%X = X(BC%IIG)   - 0.01_EB*DX(BC%IIG)
                  CASE( 2) ; BC%Y = Y(BC%JJG-1) + 0.01_EB*DY(BC%JJG)
                  CASE(-2) ; BC%Y = Y(BC%JJG)   - 0.01_EB*DY(BC%JJG)
               END SELECT
               LP%U          = 0._EB
               LP%V          = 0._EB
               LP%W          = -0.08_EB
               WRAPPED_OUT   = .TRUE.
               RETURN
            ENDIF
         ENDIF
      ENDIF
   ENDIF
ELSEIF (ABS(BC%IOR) == 1 .OR. ABS(BC%IOR) == 2) THEN
   ! Droplet stepped off bottom of vertical wall into open gas cell: release into free fall without floor teleport
   U_NUSS_LOC = ABS(LP%W)
   SELECT CASE(BC%IOR)
      CASE( 1) ; BC%X = X(BC%IIG-1) + 0.05_EB*DX(BC%IIG)
      CASE(-1) ; BC%X = X(BC%IIG)   - 0.05_EB*DX(BC%IIG)
      CASE( 2) ; BC%Y = Y(BC%JJG-1) + 0.05_EB*DY(BC%JJG)
      CASE(-2) ; BC%Y = Y(BC%JJG)   - 0.05_EB*DY(BC%JJG)
   END SELECT
   IF (LPC%LIQUID_DROPLET .AND. LPC%DRIP_DIAMETER > 0._EB) THEN
      LP%PWT    = LP%PWT * (LP%RADIUS / (0.5_EB*LPC%DRIP_DIAMETER))**3
      LP%RADIUS = 0.5_EB * LPC%DRIP_DIAMETER
      LP%MASS   = FOTHPI * LPC%DENSITY * LP%RADIUS**3
      IF (LP%B1_INDEX > 0) M_LOC%BOUNDARY_PROP1(LP%B1_INDEX)%AREA = 4._EB * PI * LP%RADIUS**2
   ENDIF
   LP%U          = 0._EB
   LP%V          = 0._EB
   LP%W          = -MAX(0.10_EB, U_NUSS_LOC)
   BC%IOR        = 0
   LP%WALL_INDEX = 0
   WRAPPED_OUT   = .TRUE.
   RETURN
ENDIF

END SUBROUTINE APPLY_LAGRANGIAN_EDGE_AND_TRICKLE


!> \brief Dynamic plume-spray Pilch-Erdman (1987) / Hsiang-Faeth (1992) aerodynamic secondary breakup
!> and race-free O(NLP) cell-bucketed O'Rourke (1981) / Brazier-Smith droplet collision coalescence.

SUBROUTINE APPLY_SPRAY_AERODYNAMICS(T,DT,NM)

USE STORAGE_SGS_ROUTINES, ONLY: ENSURE_STORAGE_TOPOLOGY
REAL(EB), INTENT(IN) :: T,DT
INTEGER,  INTENT(IN) :: NM

INTEGER :: IP,IIG,JJG,KKG,IC,CID,NCELLS_MESH,N_ACTIVE,IA,IP_CUR,N_C,K1,K2,K2_MAX,IP_A,IP_B,&
           SEED_C,J_SHUF,IP_SWAP,S_SOA,IP_1,IP_2
REAL(EB) :: FX,FY,FZ,U_BAR,V_BAR,W_BAR,U_REL,RHO_G,RHO_W,TMP_D,SIGMA_W,MU_W,R_OLD,D_P,OH_P,OH_16,&
            WE_G,WE_CRIT,DWE,T_STAR,TAU_BRK,D_STABLE,R_STABLE,ALPHA_BRK,R_NEW,M_PARCEL_OLD,&
            PAIR_SCALE,R1,R2,U12,CELL_VOL,NU_12,WE_COLL,GAM,F_GAM,E_COAL,F_MERGE,F_MERGE_MAX,&
            PWT1_OLD,PWT2_OLD,M1_OLD,M2_OLD,DM,R1_NEW,M1_NEW
LOGICAL :: MODIFIED_ANY,ALL_PAIRS,CAN_SYNC_SOA,SOA_NEED_DIRTY
TYPE(MESH_TYPE), POINTER :: M_LOC
TYPE(LAGRANGIAN_PARTICLE_TYPE), POINTER :: LP,LP1,LP2
TYPE(LAGRANGIAN_PARTICLE_CLASS_TYPE), POINTER :: LPC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: LP_B1,B1_1,B1_2

IF (NLP <= 0 .OR. DT <= 0._EB .OR. I_WATER <= 0) RETURN
M_LOC          => MESHES(NM)
MODIFIED_ANY   = .FALSE.
CAN_SYNC_SOA   = .FALSE.
SOA_NEED_DIRTY = .FALSE.
IF (M_LOC%PART_SOA%INITIALIZED .AND. .NOT.M_LOC%PART_SOA%DIRTY) THEN
   IF (ALLOCATED(M_LOC%PART_SOA%SOA_POS)) CAN_SYNC_SOA = .TRUE.
ENDIF

! 0. Sub-Grid Wet-Flue Exfoliation Spray-Interception Pinch (active whenever WATER_SUPPRESSION .AND. I_WATER > 0)
FLUE_PINCH_BLK: BLOCK
   INTEGER, PARAMETER :: IOR_H_LIST(4) = (/-1, 1, -2, 2/)
   INTEGER :: IOR_IDX,IOR_H,IW_F,IW_SCAN,NW_SCAN
   REAL(EB) :: W_FLUE,F_PINCH,M_DROP_ONE,DM_PINCH,MPUA_PINCH,RVC_PINCH
   LOGICAL :: HAS_EULERIAN_SURF,HAS_WET_PINCH_WALL
   TYPE(WALL_TYPE), POINTER :: WC_F
   TYPE(SURFACE_TYPE), POINTER :: SF_F
   TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1_F
   TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2_F

   HAS_EULERIAN_SURF  = ANY(SURFACE(0:N_SURF)%WATER_SUPPRESSION_ACTIVE .AND. &
                            SURFACE(0:N_SURF)%WALL_WATER_MODEL == WALL_WATER_EULERIAN)
   HAS_WET_PINCH_WALL = .FALSE.
   IF (HAS_EULERIAN_SURF) THEN
      NW_SCAN = N_EXTERNAL_WALL_CELLS + N_INTERNAL_WALL_CELLS
      DO IW_SCAN = 1, NW_SCAN
         WC_F => WALL(IW_SCAN)
         IF (WC_F%BOUNDARY_TYPE /= SOLID_BOUNDARY) CYCLE
         IF (WC_F%B1_INDEX <= 0 .OR. WC_F%B2_INDEX <= 0) CYCLE
         SF_F => SURFACE(WC_F%SURF_INDEX)
         IF (.NOT.SF_F%WATER_SUPPRESSION_ACTIVE .OR. SF_F%WALL_WATER_MODEL /= WALL_WATER_EULERIAN) CYCLE
         IF (BOUNDARY_PROP2(WC_F%B2_INDEX)%CARTON_WET_DAMAGE > 0.05_EB) THEN
            HAS_WET_PINCH_WALL = .TRUE.
            EXIT
         ENDIF
      ENDDO
   ENDIF

   IF (HAS_WET_PINCH_WALL) THEN
      CALL ENSURE_STORAGE_TOPOLOGY(NM)

      PINCH_LOOP: DO IP = 1, NLP
         LP  => LAGRANGIAN_PARTICLE(IP)
         LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
         IF (.NOT.LPC%LIQUID_DROPLET .OR. LPC%Z_INDEX /= I_WATER) CYCLE PINCH_LOOP
         IF (LP%WALL_INDEX /= 0 .OR. LP%CFACE_INDEX /= 0 .OR. LP%SPLAT .OR. LP%PATH_PARTICLE) CYCLE PINCH_LOOP
         IF (LP%W >= -0.10_EB .OR. LP%PWT <= TWENTY_EPSILON_EB .OR. LP%RADIUS <= LPC%KILL_RADIUS) CYCLE PINCH_LOOP
         BC => BOUNDARY_COORD(LP%BC_INDEX)
         IF (BC%IOR /= 0) CYCLE PINCH_LOOP
         IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
         IF (IIG < 1 .OR. IIG > IBAR .OR. JJG < 1 .OR. JJG > JBAR .OR. KKG < 1 .OR. KKG > KBAR) CYCLE PINCH_LOOP
         IC = CELL_INDEX(IIG, JJG, KKG)
         IF (IC <= 0) CYCLE PINCH_LOOP
         IF (CELL(IC)%SOLID .OR. CELL(IC)%EXTERIOR) CYCLE PINCH_LOOP

         DO IOR_IDX = 1, 4
            IOR_H = IOR_H_LIST(IOR_IDX)
            IW_F  = CELL(IC)%WALL_INDEX(IOR_H)
            IF (IW_F <= 0) CYCLE
            WC_F => WALL(IW_F)
            IF (WC_F%BOUNDARY_TYPE /= SOLID_BOUNDARY) CYCLE
            IF (WC_F%B1_INDEX <= 0 .OR. WC_F%B2_INDEX <= 0) CYCLE
            SF_F => SURFACE(WC_F%SURF_INDEX)
            IF (.NOT.SF_F%WATER_SUPPRESSION_ACTIVE .OR. SF_F%WALL_WATER_MODEL /= WALL_WATER_EULERIAN) CYCLE
            B2_F => BOUNDARY_PROP2(WC_F%B2_INDEX)
            IF (B2_F%CARTON_WET_DAMAGE <= 0.05_EB) CYCLE

            W_FLUE = B2_F%W_FLUE_CACHED
            IF (W_FLUE <= 0._EB .OR. W_FLUE > 0.2501_EB) CYCLE

            F_PINCH = MIN(0.55_EB, (0.042_EB * B2_F%CARTON_WET_DAMAGE / MAX(0.05_EB, W_FLUE)) * &
                      MIN(1._EB, ABS(LP%W) * DT / MAX(0.02_EB, DZ(KKG))))
            IF (F_PINCH <= TWENTY_EPSILON_EB) CYCLE

            M_DROP_ONE = FOTHPI * LPC%DENSITY * LP%RADIUS**3
            DM_PINCH   = F_PINCH * LP%PWT * M_DROP_ONE
            IF (DM_PINCH <= TINY_EB) CYCLE
            B1_F       => BOUNDARY_PROP1(WC_F%B1_INDEX)
            MPUA_PINCH = DM_PINCH / MAX(TWENTY_EPSILON_EB, B1_F%AREA)
            IF (LP%B1_INDEX > 0) THEN
               LP_B1 => BOUNDARY_PROP1(LP%B1_INDEX)
               TMP_D = MIN(373.15_EB, MAX(273.15_EB, LP_B1%TMP_F))
            ELSE
               TMP_D = TMPA
            ENDIF
            B2_F%M_DEP_STEP = B2_F%M_DEP_STEP + MPUA_PINCH
            B2_F%H_DEP_STEP = B2_F%H_DEP_STEP + MPUA_PINCH * TMP_D
            IF (ACCUMULATE_WATER .AND. LPC%ADHERE_TO_SOLID .AND. LPC%ARRAY_INDEX > 0) THEN
               B2_F%A_LP_MPUA(LPC%ARRAY_INDEX) = B2_F%A_LP_MPUA(LPC%ARRAY_INDEX) + MPUA_PINCH
            ENDIF
            IF (LPC%ARRAY_INDEX > 0 .AND. ALLOCATED(M_LOC%AVG_DROP_DEN)) THEN
               CALL GET_RVC(NM, IIG, JJG, KKG, RVC_PINCH)
               M_LOC%AVG_DROP_DEN(IIG,JJG,KKG,LPC%ARRAY_INDEX) = &
                  M_LOC%AVG_DROP_DEN(IIG,JJG,KKG,LPC%ARRAY_INDEX) - &
                  (1._EB - LPC%RUNNING_AVERAGE_FACTOR) * DM_PINCH * RVC_PINCH
            ENDIF
            LP%MASS      = M_DROP_ONE
            LP%PWT       = LP%PWT * (1._EB - F_PINCH)
            MODIFIED_ANY = .TRUE.
            IF (CAN_SYNC_SOA) THEN
               IF (IP <= M_LOC%PART_SOA%SOA_POS_CAP) THEN
                  S_SOA = M_LOC%PART_SOA%SOA_POS(IP)
                  IF (S_SOA >= 1 .AND. S_SOA <= M_LOC%PART_SOA%N) THEN
                     M_LOC%PART_SOA%R(S_SOA)    = LP%RADIUS
                     M_LOC%PART_SOA%MASS(S_SOA) = LP%MASS
                     M_LOC%PART_SOA%PWT(S_SOA)  = LP%PWT
                     M_LOC%PART_SOA%U(S_SOA)    = LP%U
                     M_LOC%PART_SOA%V(S_SOA)    = LP%V
                     M_LOC%PART_SOA%W(S_SOA)    = LP%W
                     IF (LP%B1_INDEX > 0) M_LOC%PART_SOA%TMP(S_SOA) = BOUNDARY_PROP1(LP%B1_INDEX)%TMP_F
                  ELSE
                     SOA_NEED_DIRTY = .TRUE.
                  ENDIF
               ELSE
                  SOA_NEED_DIRTY = .TRUE.
               ENDIF
            ENDIF
            IF (LP%PWT <= TWENTY_EPSILON_EB) EXIT
         ENDDO
      ENDDO PINCH_LOOP
   ENDIF
END BLOCK FLUE_PINCH_BLK

! 1. O'Rourke (1981) / Brazier-Smith Cell-Local Droplet Collision Coalescence (outside OpenMP -> 100% race-free)
! Executed before secondary breakup so any coalesced drop formed in a supercritical jet is bounded by aerodynamic stability.
IF (WATER_SUPPRESSION .AND. SPRAY_COALESCENCE .AND. NLP >= 2) THEN
   NCELLS_MESH = MAX(1, IBAR * JBAR * KBAR)
   IF (.NOT.ALLOCATED(COAL_CELL_HEAD)) THEN
      ALLOCATE(COAL_CELL_HEAD(NCELLS_MESH))
      COAL_CELL_HEAD = 0
   ELSEIF (SIZE(COAL_CELL_HEAD) < NCELLS_MESH) THEN
      DEALLOCATE(COAL_CELL_HEAD)
      ALLOCATE(COAL_CELL_HEAD(NCELLS_MESH))
      COAL_CELL_HEAD = 0
   ENDIF
   IF (.NOT.ALLOCATED(COAL_PART_NEXT)) THEN
      ALLOCATE(COAL_PART_NEXT(NLP))
   ELSEIF (SIZE(COAL_PART_NEXT) < NLP) THEN
      DEALLOCATE(COAL_PART_NEXT)
      ALLOCATE(COAL_PART_NEXT(NLP))
   ENDIF
   IF (.NOT.ALLOCATED(COAL_ACTIVE_CELLS)) THEN
      ALLOCATE(COAL_ACTIVE_CELLS(MIN(NLP,NCELLS_MESH)))
   ELSEIF (SIZE(COAL_ACTIVE_CELLS) < MIN(NLP,NCELLS_MESH)) THEN
      DEALLOCATE(COAL_ACTIVE_CELLS)
      ALLOCATE(COAL_ACTIVE_CELLS(MIN(NLP,NCELLS_MESH)))
   ENDIF
   IF (.NOT.ALLOCATED(COAL_CELL_LIST)) THEN
      ALLOCATE(COAL_CELL_LIST(NLP))
   ELSEIF (SIZE(COAL_CELL_LIST) < NLP) THEN
      DEALLOCATE(COAL_CELL_LIST)
      ALLOCATE(COAL_CELL_LIST(NLP))
   ENDIF

   N_ACTIVE = 0
   BUCKET_LOOP: DO IP = 1, NLP
      LP  => LAGRANGIAN_PARTICLE(IP)
      LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
      IF (.NOT.LPC%LIQUID_DROPLET .OR. LPC%Z_INDEX /= I_WATER) CYCLE BUCKET_LOOP
      IF (LP%SPLAT .OR. LP%WALL_INDEX /= 0 .OR. LP%CFACE_INDEX /= 0 .OR. LP%PATH_PARTICLE) CYCLE BUCKET_LOOP
      IF (LP%PWT <= 1.E-9_EB .OR. LP%RADIUS <= MAX(10.E-6_EB, LPC%KILL_RADIUS)) CYCLE BUCKET_LOOP
      BC => BOUNDARY_COORD(LP%BC_INDEX)
      IF (BC%IOR /= 0) CYCLE BUCKET_LOOP
      IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
      IF (IIG < 1 .OR. IIG > IBAR .OR. JJG < 1 .OR. JJG > JBAR .OR. KKG < 1 .OR. KKG > KBAR) CYCLE BUCKET_LOOP
      IC = CELL_INDEX(IIG, JJG, KKG)
      IF (CELL(IC)%SOLID .OR. CELL(IC)%EXTERIOR) CYCLE BUCKET_LOOP
      CID = ((KKG - 1)*JBAR + (JJG - 1))*IBAR + IIG
      IF (COAL_CELL_HEAD(CID) == 0) THEN
         N_ACTIVE = N_ACTIVE + 1
         COAL_ACTIVE_CELLS(N_ACTIVE) = CID
      ENDIF
      COAL_PART_NEXT(IP)  = COAL_CELL_HEAD(CID)
      COAL_CELL_HEAD(CID) = IP
   ENDDO BUCKET_LOOP

   ACTIVE_CELL_LOOP: DO IA = 1, N_ACTIVE
      CID    = COAL_ACTIVE_CELLS(IA)
      IP_CUR = COAL_CELL_HEAD(CID)
      COAL_CELL_HEAD(CID) = 0
      N_C = 0
      DO WHILE (IP_CUR > 0)
         N_C = N_C + 1
         COAL_CELL_LIST(N_C) = IP_CUR
         IP_CUR = COAL_PART_NEXT(IP_CUR)
      ENDDO
      IF (N_C < 2) CYCLE ACTIVE_CELL_LOOP

      IF (N_C <= 8) THEN
         ALL_PAIRS  = .TRUE.
         PAIR_SCALE = 1._EB
      ELSE
         ! O(N_C) No-Time-Counter deterministic shuffle + adjacent pair sampling to prevent O(N_C^2) & nozzle-order bias
         ALL_PAIRS  = .FALSE.
         PAIR_SCALE = 0.5_EB * REAL(N_C, EB)
         SEED_C     = MOD(MOD(ABS(CID), 32000)*37 + MOD(NINT(MIN(1.E6_EB, MAX(0._EB, T))*100._EB), 32000)*17 + 13, 65521)
         DO K1 = N_C, 2, -1
            SEED_C = MOD(SEED_C * 25173 + 13849, 65521)
            J_SHUF = 1 + MOD(SEED_C, K1)
            IP_SWAP                = COAL_CELL_LIST(K1)
            COAL_CELL_LIST(K1)     = COAL_CELL_LIST(J_SHUF)
            COAL_CELL_LIST(J_SHUF) = IP_SWAP
         ENDDO
      ENDIF

      DO K1 = 1, N_C - 1
         IP_A = COAL_CELL_LIST(K1)
         IF (LAGRANGIAN_PARTICLE(IP_A)%PWT <= 1.E-9_EB) CYCLE
         IF (ALL_PAIRS) THEN
            K2_MAX = N_C
         ELSE
            K2_MAX = K1 + 1
         ENDIF
         DO K2 = K1 + 1, K2_MAX
            IP_B = COAL_CELL_LIST(K2)
            IF (LAGRANGIAN_PARTICLE(IP_B)%PWT <= 1.E-9_EB) CYCLE
            IF (LAGRANGIAN_PARTICLE(IP_A)%CLASS_INDEX /= LAGRANGIAN_PARTICLE(IP_B)%CLASS_INDEX) CYCLE
            IF (LAGRANGIAN_PARTICLE(IP_A)%RADIUS >= LAGRANGIAN_PARTICLE(IP_B)%RADIUS) THEN
               IP_1 = IP_A ; IP_2 = IP_B
               LP1 => LAGRANGIAN_PARTICLE(IP_A)
               LP2 => LAGRANGIAN_PARTICLE(IP_B)
            ELSE
               IP_1 = IP_B ; IP_2 = IP_A
               LP1 => LAGRANGIAN_PARTICLE(IP_B)
               LP2 => LAGRANGIAN_PARTICLE(IP_A)
            ENDIF
            R1 = LP1%RADIUS
            R2 = LP2%RADIUS
            IF (2._EB * R1 >= 3.5E-3_EB .OR. R2 <= 10.E-6_EB) CYCLE
            U12 = SQRT((LP1%U - LP2%U)**2 + (LP1%V - LP2%V)**2 + (LP1%W - LP2%W)**2)
            IF (U12 < 0.05_EB) CYCLE

            LPC   => LAGRANGIAN_PARTICLE_CLASS(LP1%CLASS_INDEX)
            RHO_W = MAX(100._EB, LPC%DENSITY)
            B1_1  => BOUNDARY_PROP1(LP1%B1_INDEX)
            B1_2  => BOUNDARY_PROP1(LP2%B1_INDEX)
            TMP_D = 0.5_EB * (MIN(373.15_EB, MAX(273.15_EB, B1_1%TMP_F)) + &
                              MIN(373.15_EB, MAX(273.15_EB, B1_2%TMP_F)))
            IF (ABS(LPC%SURFACE_TENSION - 72.8E-3_EB) > 1.E-5_EB) THEN
               SIGMA_W = MAX(0.010_EB, LPC%SURFACE_TENSION)
            ELSE
               SIGMA_W = MAX(0.040_EB, 0.0756_EB - 1.45E-4_EB*(TMP_D - 273.15_EB))
            ENDIF
            CELL_VOL    = 1._EB / MAX(1.E-9_EB, LP1%RVC)
            NU_12       = PAIR_SCALE * PI * (R1 + R2)**2 * U12 * LP1%PWT / MAX(1.E-9_EB, CELL_VOL)
            WE_COLL     = RHO_W * U12**2 * (2._EB * R2) / MAX(1.E-12_EB, SIGMA_W)
            GAM         = MIN(10._EB, R1 / MAX(1.E-7_EB, R2))
            F_GAM       = GAM**3 - 2.4_EB*GAM**2 + 2.7_EB*GAM
            E_COAL      = MIN(1._EB, 2.4_EB * F_GAM / MAX(0.1_EB, WE_COLL))
            F_MERGE     = MIN(0.50_EB, 1._EB - EXP(-MIN(50._EB, NU_12 * E_COAL * DT)))
            F_MERGE_MAX = MAX(0._EB, ((1.75E-3_EB)**3 - R1**3) * LP1%PWT / MAX(TINY_EB, LP2%PWT * R2**3))
            F_MERGE     = MIN(F_MERGE, F_MERGE_MAX)

            IF (F_MERGE > 0.01_EB) THEN
               PWT1_OLD = LP1%PWT
               PWT2_OLD = LP2%PWT
               M1_OLD   = PWT1_OLD * LP1%MASS
               M2_OLD   = PWT2_OLD * LP2%MASS
               DM       = F_MERGE * M2_OLD
               IF (DM > TINY_EB .AND. M1_OLD > TINY_EB) THEN
                  LP2%PWT    = (1._EB - F_MERGE) * PWT2_OLD
                  R1_NEW     = MIN(1.75E-3_EB, (R1**3 + F_MERGE * &
                               (PWT2_OLD / MAX(1.E-12_EB, PWT1_OLD)) * R2**3)**ONTH)
                  R1_NEW     = MAX(R1, R1_NEW)
                  LP1%RADIUS = R1_NEW
                  LP1%MASS   = FOTHPI * RHO_W * R1_NEW**3
                  B1_1%AREA  = 4._EB * PI * R1_NEW**2
                  M1_NEW     = M1_OLD + DM
                  LP1%PWT    = M1_NEW / MAX(TINY_EB, LP1%MASS)
                  LP1%U      = (M1_OLD * LP1%U + DM * LP2%U) / M1_NEW
                  LP1%V      = (M1_OLD * LP1%V + DM * LP2%V) / M1_NEW
                  LP1%W      = (M1_OLD * LP1%W + DM * LP2%W) / M1_NEW
                  B1_1%TMP_F = (M1_OLD * B1_1%TMP_F + DM * B1_2%TMP_F) / M1_NEW
                  B1_1%TMP_B = B1_1%TMP_F
                  MODIFIED_ANY = .TRUE.
                  IF (CAN_SYNC_SOA) THEN
                     IF (IP_1 <= M_LOC%PART_SOA%SOA_POS_CAP) THEN
                        S_SOA = M_LOC%PART_SOA%SOA_POS(IP_1)
                        IF (S_SOA >= 1 .AND. S_SOA <= M_LOC%PART_SOA%N) THEN
                           M_LOC%PART_SOA%R(S_SOA)    = LP1%RADIUS
                           M_LOC%PART_SOA%MASS(S_SOA) = LP1%MASS
                           M_LOC%PART_SOA%PWT(S_SOA)  = LP1%PWT
                           M_LOC%PART_SOA%U(S_SOA)    = LP1%U
                           M_LOC%PART_SOA%V(S_SOA)    = LP1%V
                           M_LOC%PART_SOA%W(S_SOA)    = LP1%W
                           IF (LP1%B1_INDEX > 0) M_LOC%PART_SOA%TMP(S_SOA) = B1_1%TMP_F
                        ELSE
                           SOA_NEED_DIRTY = .TRUE.
                        ENDIF
                     ELSE
                        SOA_NEED_DIRTY = .TRUE.
                     ENDIF
                     IF (IP_2 <= M_LOC%PART_SOA%SOA_POS_CAP) THEN
                        S_SOA = M_LOC%PART_SOA%SOA_POS(IP_2)
                        IF (S_SOA >= 1 .AND. S_SOA <= M_LOC%PART_SOA%N) THEN
                           M_LOC%PART_SOA%R(S_SOA)    = LP2%RADIUS
                           M_LOC%PART_SOA%MASS(S_SOA) = LP2%MASS
                           M_LOC%PART_SOA%PWT(S_SOA)  = LP2%PWT
                           M_LOC%PART_SOA%U(S_SOA)    = LP2%U
                           M_LOC%PART_SOA%V(S_SOA)    = LP2%V
                           M_LOC%PART_SOA%W(S_SOA)    = LP2%W
                           IF (LP2%B1_INDEX > 0) M_LOC%PART_SOA%TMP(S_SOA) = B1_2%TMP_F
                        ELSE
                           SOA_NEED_DIRTY = .TRUE.
                        ENDIF
                     ELSE
                        SOA_NEED_DIRTY = .TRUE.
                     ENDIF
                  ENDIF
                  IF (LAGRANGIAN_PARTICLE(IP_A)%PWT <= 1.E-9_EB) EXIT
               ENDIF
            ENDIF
         ENDDO
      ENDDO
   ENDDO ACTIVE_CELL_LOOP
ENDIF

! 2. Pilch-Erdman (1987) / Hsiang-Faeth (1992) Aerodynamic Secondary Breakup
IF (WATER_SUPPRESSION .AND. SPRAY_SECONDARY_BREAKUP) THEN
   BREAKUP_LOOP: DO IP = 1, NLP
      LP  => LAGRANGIAN_PARTICLE(IP)
      LPC => LAGRANGIAN_PARTICLE_CLASS(LP%CLASS_INDEX)
      IF (.NOT.LPC%LIQUID_DROPLET .OR. LPC%Z_INDEX /= I_WATER .OR. LPC%BREAKUP) CYCLE BREAKUP_LOOP
      IF (LP%SPLAT .OR. LP%WALL_INDEX /= 0 .OR. LP%CFACE_INDEX /= 0 .OR. LP%PATH_PARTICLE) CYCLE BREAKUP_LOOP
      IF (LP%PWT <= 0._EB .OR. LP%RADIUS <= LPC%KILL_RADIUS) CYCLE BREAKUP_LOOP
      IF ((T - LP%T_INSERT) < LPC%PRIMARY_BREAKUP_TIME) CYCLE BREAKUP_LOOP
      BC => BOUNDARY_COORD(LP%BC_INDEX)
      IF (BC%IOR /= 0) CYCLE BREAKUP_LOOP
      IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
      IF (IIG < 1 .OR. IIG > IBAR .OR. JJG < 1 .OR. JJG > JBAR .OR. KKG < 1 .OR. KKG > KBAR) CYCLE BREAKUP_LOOP
      IC = CELL_INDEX(IIG, JJG, KKG)
      IF (CELL(IC)%SOLID .OR. CELL(IC)%EXTERIOR) CYCLE BREAKUP_LOOP

      FX    = MAX(0._EB, MIN(1._EB, (BC%X - X(IIG-1))*RDX(IIG)))
      FY    = MAX(0._EB, MIN(1._EB, (BC%Y - Y(JJG-1))*RDY(JJG)))
      FZ    = MAX(0._EB, MIN(1._EB, (BC%Z - Z(KKG-1))*RDZ(KKG)))
      U_BAR = (1._EB - FX)*U(IIG-1,JJG,KKG) + FX*U(IIG,JJG,KKG)
      V_BAR = (1._EB - FY)*V(IIG,JJG-1,KKG) + FY*V(IIG,JJG,KKG)
      W_BAR = (1._EB - FZ)*W(IIG,JJG,KKG-1) + FZ*W(IIG,JJG,KKG)
      IF (TWO_D) THEN
         U_REL = SQRT((U_BAR - LP%U)**2 + (W_BAR - LP%W)**2)
      ELSE
         U_REL = SQRT((U_BAR - LP%U)**2 + (V_BAR - LP%V)**2 + (W_BAR - LP%W)**2)
      ENDIF
      RHO_G = RHO(IIG,JJG,KKG)
      RHO_W = MAX(100._EB, LPC%DENSITY)
      LP_B1 => BOUNDARY_PROP1(LP%B1_INDEX)
      TMP_D = MIN(373.15_EB, MAX(273.15_EB, LP_B1%TMP_F))
      IF (ABS(LPC%SURFACE_TENSION - 72.8E-3_EB) > 1.E-5_EB) THEN
         SIGMA_W = MAX(0.010_EB, LPC%SURFACE_TENSION)
      ELSE
         SIGMA_W = MAX(0.040_EB, 0.0756_EB - 1.45E-4_EB*(TMP_D - 273.15_EB))
      ENDIF
      MU_W    = MAX(2.8E-4_EB, 2.414E-5_EB * 10._EB**(247.8_EB / MAX(40._EB, TMP_D - 140._EB)))
      R_OLD   = LP%RADIUS
      D_P     = 2._EB * R_OLD
      OH_P    = MU_W / SQRT(MAX(1.E-20_EB, RHO_W * SIGMA_W * D_P))
      OH_16   = MAX(1.E-12_EB, OH_P)**1.6_EB
      WE_G    = RHO_G * U_REL**2 * D_P / MAX(1.E-12_EB, SIGMA_W)
      WE_CRIT = 12._EB * (1._EB + 1.077_EB * OH_16)

      IF (WE_G > WE_CRIT .AND. D_P > 40.E-6_EB) THEN
         DWE = MAX(0.25_EB, WE_G - WE_CRIT)
         IF (DWE <= 6._EB) THEN
            T_STAR = 6.0_EB * DWE**(-0.25_EB)
         ELSEIF (DWE <= 33._EB) THEN
            T_STAR = 2.45_EB * DWE**0.25_EB
         ELSEIF (DWE <= 338._EB) THEN
            T_STAR = 14.1_EB * DWE**(-0.25_EB)
         ELSE
            T_STAR = 0.766_EB * DWE**0.25_EB
         ENDIF
         TAU_BRK = MAX(DT, T_STAR * (D_P / MAX(0.1_EB, U_REL)) * &
                       SQRT(RHO_W / MAX(0.05_EB, RHO_G)) * (1._EB + 2.2_EB * OH_16))
         LP%T_BREAKUP = LP%T_BREAKUP + DT
         D_STABLE = MAX(35.E-6_EB, 0.55_EB * WE_CRIT * SIGMA_W / &
                        MAX(1.E-6_EB, RHO_G * U_REL**2))
         R_STABLE = MAX(1.1_EB*LPC%KILL_RADIUS, 0.5_EB*D_STABLE)
         IF (LP%T_BREAKUP >= 0.15_EB * TAU_BRK .AND. R_STABLE < R_OLD) THEN
            ALPHA_BRK = 1._EB - EXP(-DT / MAX(1.E-9_EB, TAU_BRK))
            R_NEW     = MAX(R_STABLE, R_OLD - ALPHA_BRK * (R_OLD - R_STABLE))
            IF (R_NEW < R_OLD) THEN
               M_PARCEL_OLD = LP%PWT * LP%MASS
               LP%RADIUS    = R_NEW
               LP%MASS      = FOTHPI * RHO_W * R_NEW**3
               LP_B1%AREA   = 4._EB * PI * R_NEW**2
               LP%PWT       = M_PARCEL_OLD / MAX(TINY_EB, LP%MASS)
               MODIFIED_ANY = .TRUE.
               IF (CAN_SYNC_SOA) THEN
                  IF (IP <= M_LOC%PART_SOA%SOA_POS_CAP) THEN
                     S_SOA = M_LOC%PART_SOA%SOA_POS(IP)
                     IF (S_SOA >= 1 .AND. S_SOA <= M_LOC%PART_SOA%N) THEN
                        M_LOC%PART_SOA%R(S_SOA)    = LP%RADIUS
                        M_LOC%PART_SOA%MASS(S_SOA) = LP%MASS
                        M_LOC%PART_SOA%PWT(S_SOA)  = LP%PWT
                        M_LOC%PART_SOA%U(S_SOA)    = LP%U
                        M_LOC%PART_SOA%V(S_SOA)    = LP%V
                        M_LOC%PART_SOA%W(S_SOA)    = LP%W
                        IF (LP%B1_INDEX > 0) M_LOC%PART_SOA%TMP(S_SOA) = LP_B1%TMP_F
                     ELSE
                        SOA_NEED_DIRTY = .TRUE.
                     ENDIF
                  ELSE
                     SOA_NEED_DIRTY = .TRUE.
                  ENDIF
               ENDIF
            ENDIF
         ENDIF
      ELSE
         LP%T_BREAKUP = MAX(0._EB, LP%T_BREAKUP - DT)
      ENDIF
   ENDDO BREAKUP_LOOP
ENDIF

IF (MODIFIED_ANY .AND. M_LOC%PART_SOA%INITIALIZED .AND. (.NOT.CAN_SYNC_SOA .OR. SOA_NEED_DIRTY)) THEN
   M_LOC%PART_SOA%DIRTY = .TRUE.
ENDIF

END SUBROUTINE APPLY_SPRAY_AERODYNAMICS

END MODULE PART
