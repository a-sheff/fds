!> \brief Subgrid-scale storage fire physics: cached vertical flue/corner topology,
!> cross-mesh seam plume exchange, Carslaw-Jaeger corner ignition boost, wall/flue
!> flame-sheet heat feedback, and SPyro EXPOSED two-phase sync.

MODULE STORAGE_SGS_ROUTINES

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE MESH_VARIABLES
USE GEOMETRY_FUNCTIONS, ONLY: CHECK_CROSS_MESH_FLUE_WALL
USE PHYSICAL_FUNCTIONS, ONLY: GET_MASS_FRACTION
USE MPI_F08
!$ USE OMP_LIB

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

REAL(EB), PARAMETER :: W_FLUE_MAX_SGS = 0.35_EB !< Maximum confined vertical rack flue width (m)

INTEGER, ALLOCATABLE, SAVE, DIMENSION(:) :: N_WALL_CORNER_CACHED
LOGICAL, ALLOCATABLE, SAVE, DIMENSION(:) :: CORNER_TOPOLOGY_DIRTY

PUBLIC INVALIDATE_STORAGE_TOPOLOGY,ENSURE_STORAGE_TOPOLOGY,IS_CROSS_MESH_SOLID_POINT,&
       EXCHANGE_SGS_VERTICAL_PLUME,BUILD_STORAGE_CORNER_TOPOLOGY,COMPUTE_CORNER_IGNITION_BOOST,&
       UPDATE_SUBGRID_STORAGE_PHYSICS,FINALIZE_SPYRO_EXPOSED_STEP

CONTAINS


!> \brief Mark cached corner and vertical flue topology dirty across all meshes after dynamic OBST updates

SUBROUTINE INVALIDATE_STORAGE_TOPOLOGY()

IF (ALLOCATED(CORNER_TOPOLOGY_DIRTY)) CORNER_TOPOLOGY_DIRTY = .TRUE.

END SUBROUTINE INVALIDATE_STORAGE_TOPOLOGY


!> \brief Ensure cached corner and vertical flue topology is current on mesh NM without altering POINT_TO_MESH
!> \param NM Mesh index

SUBROUTINE ENSURE_STORAGE_TOPOLOGY(NM)

INTEGER, INTENT(IN) :: NM
INTEGER :: NW_TOT
TYPE(MESH_TYPE), POINTER :: M

IF (NM < 1 .OR. NM > NMESHES) RETURN
M => MESHES(NM)
IF (.NOT.ALLOCATED(M%WALL) .OR. .NOT.ALLOCATED(M%BOUNDARY_PROP2)) RETURN
NW_TOT = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS
IF (.NOT.ALLOCATED(N_WALL_CORNER_CACHED)) THEN
   ALLOCATE(N_WALL_CORNER_CACHED(NMESHES), CORNER_TOPOLOGY_DIRTY(NMESHES))
   N_WALL_CORNER_CACHED  = -1
   CORNER_TOPOLOGY_DIRTY = .TRUE.
ENDIF
IF (OBST_CREATED_OR_REMOVED .OR. N_WALL_CORNER_CACHED(NM) /= NW_TOT) CORNER_TOPOLOGY_DIRTY(NM) = .TRUE.
IF (CORNER_TOPOLOGY_DIRTY(NM)) THEN
   CALL BUILD_STORAGE_CORNER_TOPOLOGY(NM)
   N_WALL_CORNER_CACHED(NM)  = NW_TOT
   CORNER_TOPOLOGY_DIRTY(NM) = .FALSE.
ENDIF

END SUBROUTINE ENSURE_STORAGE_TOPOLOGY


!> \brief Test whether physical point (X_PT,Y_PT,Z_PT) lies inside a solid obstruction in a neighboring mesh of NM
!> \param NM Local mesh index
!> \param X_PT Physical x-coordinate (m)
!> \param Y_PT Physical y-coordinate (m)
!> \param Z_PT Physical z-coordinate (m)
!> \param HAS_NBR_MESH Returns .TRUE. if (X_PT,Y_PT,Z_PT) falls within an abutting neighboring mesh

LOGICAL FUNCTION IS_CROSS_MESH_SOLID_POINT(NM,X_PT,Y_PT,Z_PT,HAS_NBR_MESH)

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: X_PT,Y_PT,Z_PT
LOGICAL, INTENT(OUT) :: HAS_NBR_MESH
INTEGER :: K_NB,NOM,IOB,I2,J2,K2
REAL(EB), PARAMETER :: PT_TOL = 1.E-5_EB
TYPE(MESH_TYPE), POINTER :: M2
TYPE(OBSTRUCTION_TYPE), POINTER :: OB

IS_CROSS_MESH_SOLID_POINT = .FALSE.
HAS_NBR_MESH = .FALSE.

NBR_MESH_LOOP: DO K_NB=1,MESHES(NM)%N_NEIGHBORING_MESHES
   NOM = MESHES(NM)%NEIGHBORING_MESH(K_NB)
   M2 => MESHES(NOM)
   IF (X_PT < M2%XS - PT_TOL .OR. X_PT > M2%XF + PT_TOL .OR. &
       Y_PT < M2%YS - PT_TOL .OR. Y_PT > M2%YF + PT_TOL .OR. &
       Z_PT < M2%ZS - PT_TOL .OR. Z_PT > M2%ZF + PT_TOL) CYCLE NBR_MESH_LOOP
   HAS_NBR_MESH = .TRUE.
   IF (ALLOCATED(M2%CELL) .AND. ALLOCATED(M2%CELL_INDEX)) THEN
      I2 = MAX(1, MIN(M2%IBAR, FLOOR(M2%CELLSI(MIN(M2%CELLSI_HI, MAX(M2%CELLSI_LO, FLOOR((X_PT - M2%XS)*M2%RDXINT))))) + 1))
      J2 = MAX(1, MIN(M2%JBAR, FLOOR(M2%CELLSJ(MIN(M2%CELLSJ_HI, MAX(M2%CELLSJ_LO, FLOOR((Y_PT - M2%YS)*M2%RDYINT))))) + 1))
      K2 = MAX(1, MIN(M2%KBAR, FLOOR(M2%CELLSK(MIN(M2%CELLSK_HI, MAX(M2%CELLSK_LO, FLOOR((Z_PT - M2%ZS)*M2%RDZINT))))) + 1))
      IF (M2%CELL(M2%CELL_INDEX(I2,J2,K2))%SOLID) THEN
         IS_CROSS_MESH_SOLID_POINT = .TRUE.
         RETURN
      ENDIF
   ELSEIF (ALLOCATED(M2%OBSTRUCTION)) THEN
      DO IOB=1,M2%N_OBST
         OB => M2%OBSTRUCTION(IOB)
         IF (OB%HIDDEN .OR. OB%MASS <= 0._EB) CYCLE
         IF (X_PT >= OB%X1 + PT_TOL .AND. X_PT <= OB%X2 - PT_TOL .AND. &
             Y_PT >= OB%Y1 + PT_TOL .AND. Y_PT <= OB%Y2 - PT_TOL .AND. &
             Z_PT >= OB%Z1 + PT_TOL .AND. Z_PT <= OB%Z2 - PT_TOL) THEN
            IS_CROSS_MESH_SOLID_POINT = .TRUE.
            RETURN
         ENDIF
      ENDDO
   ENDIF
   RETURN
ENDDO NBR_MESH_LOOP

END FUNCTION IS_CROSS_MESH_SOLID_POINT


!> \brief Exchange vertically integrated column HRR and flame-base elevation across Z-stacked meshes for SGS storage spread

SUBROUTINE EXCHANGE_SGS_VERTICAL_PLUME

REAL(EB), PARAMETER :: PLUME_SPAN_Z = 2.5_EB   !< Max downward vertical plume integration height (m)
REAL(EB), PARAMETER :: Z_MATCH_TOL  = 1.E-4_EB !< Tolerance for matching ZMAX/ZMIN mesh interface planes (m)
REAL(EB), PARAMETER :: XY_OVLP_TOL  = 1.E-5_EB !< Minimum horizontal X/Y overlap width for Z-stacked meshes (m)
REAL(EB), PARAMETER :: Q_COL_THRESH = 2500._EB !< Column HRRPUV threshold (W/m3) marking active flame base
INTEGER,  PARAMETER :: TAG_BASE_SGS = 29000    !< MPI tag base for SGS vertical plume exchange
INTEGER :: NM,NOM,I,J,K,N_SEND,N_RECV,N_REQ,IS,IR,I_DN,J_DN,IB_S,JB_S,N_EL,TAG_LOC,IERR
REAL(EB) :: Q_INT_COL,Z_BASE_COL,X_C,Y_C
INTEGER, ALLOCATABLE, DIMENSION(:) :: SEND_NM,SEND_NOM,RECV_NM,RECV_NOM
TYPE(MPI_REQUEST), ALLOCATABLE, DIMENSION(:) :: REQ_ARR
TYPE(MESH_TYPE), POINTER :: M_DN,M_UP
TYPE SGS_BUF_TYPE
   REAL(EB), ALLOCATABLE, DIMENSION(:) :: BUF
END TYPE SGS_BUF_TYPE
TYPE(SGS_BUF_TYPE), ALLOCATABLE, DIMENSION(:) :: SEND_BUFS,RECV_BUFS

! Count cross-rank Z-stacked pairs and initialize local ZMIN/ZMAX buffers
N_SEND = 0
N_RECV = 0
DO NM=1,NMESHES
   M_DN => MESHES(NM)
   IF (PROCESS(NM)==MY_RANK) THEN
      IF (.NOT.ALLOCATED(M_DN%SGS_QPRIME_ZMIN)) THEN
         ALLOCATE(M_DN%SGS_QPRIME_ZMIN(M_DN%IBAR,M_DN%JBAR), M_DN%SGS_ZBASE_ZMIN(M_DN%IBAR,M_DN%JBAR))
      ENDIF
      M_DN%SGS_QPRIME_ZMIN = 0._EB
      M_DN%SGS_ZBASE_ZMIN  = 1.E6_EB
   ENDIF
   DO NOM=1,NMESHES
      IF (NOM==NM) CYCLE
      M_UP => MESHES(NOM)
      IF (ABS(M_DN%ZF - M_UP%ZS) > Z_MATCH_TOL) CYCLE
      IF (MIN(M_DN%XF,M_UP%XF) <= MAX(M_DN%XS,M_UP%XS) + XY_OVLP_TOL) CYCLE
      IF (MIN(M_DN%YF,M_UP%YF) <= MAX(M_DN%YS,M_UP%YS) + XY_OVLP_TOL) CYCLE
      IF (PROCESS(NM)==MY_RANK .AND. PROCESS(NOM)/=MY_RANK) N_SEND = N_SEND + 1
      IF (PROCESS(NOM)==MY_RANK .AND. PROCESS(NM)/=MY_RANK) N_RECV = N_RECV + 1
   ENDDO
ENDDO

! Compute column-integrated HRR and flame base at ZMAX on every local lower mesh that feeds an upper mesh
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   M_DN => MESHES(NM)
   IF (.NOT.ALLOCATED(M_DN%SGS_QPRIME_ZMAX)) THEN
      ALLOCATE(M_DN%SGS_QPRIME_ZMAX(M_DN%IBAR,M_DN%JBAR), M_DN%SGS_ZBASE_ZMAX(M_DN%IBAR,M_DN%JBAR))
   ENDIF
   M_DN%SGS_QPRIME_ZMAX = 0._EB
   M_DN%SGS_ZBASE_ZMAX  = 1.E6_EB
   DO NOM=1,NMESHES
      IF (NOM==NM) CYCLE
      M_UP => MESHES(NOM)
      IF (ABS(M_DN%ZF - M_UP%ZS) > Z_MATCH_TOL) CYCLE
      IF (MIN(M_DN%XF,M_UP%XF) <= MAX(M_DN%XS,M_UP%XS) + XY_OVLP_TOL) CYCLE
      IF (MIN(M_DN%YF,M_UP%YF) <= MAX(M_DN%YS,M_UP%YS) + XY_OVLP_TOL) CYCLE
      DO J=1,M_DN%JBAR
         DO I=1,M_DN%IBAR
            Q_INT_COL  = 0._EB
            Z_BASE_COL = 1.E6_EB
            COL_DOWN_LOOP: DO K=M_DN%KBAR,1,-1
               IF (M_DN%ZF - M_DN%ZC(K) > PLUME_SPAN_Z) EXIT COL_DOWN_LOOP
               IF (M_DN%CELL(M_DN%CELL_INDEX(I,J,K))%SOLID) EXIT COL_DOWN_LOOP
               IF (M_DN%Q(I,J,K) > Q_COL_THRESH) Z_BASE_COL = M_DN%ZC(K)
               Q_INT_COL = Q_INT_COL + MAX(0._EB, M_DN%Q(I,J,K)) * M_DN%DZ(K)
            ENDDO COL_DOWN_LOOP
            M_DN%SGS_QPRIME_ZMAX(I,J) = Q_INT_COL
            M_DN%SGS_ZBASE_ZMAX(I,J)  = Z_BASE_COL
         ENDDO
      ENDDO
      EXIT
   ENDDO
ENDDO

! Post non-blocking receives and sends for cross-rank Z-stacked mesh pairs
N_REQ = N_SEND + N_RECV
IF (N_REQ > 0) THEN
   ALLOCATE(REQ_ARR(N_REQ))
   IF (N_RECV > 0) ALLOCATE(RECV_NM(N_RECV), RECV_NOM(N_RECV), RECV_BUFS(N_RECV))
   IF (N_SEND > 0) ALLOCATE(SEND_NM(N_SEND), SEND_NOM(N_SEND), SEND_BUFS(N_SEND))
   IS = 0 ; IR = 0
   DO NM=1,NMESHES
      M_DN => MESHES(NM)
      DO NOM=1,NMESHES
         IF (NOM==NM) CYCLE
         M_UP => MESHES(NOM)
         IF (ABS(M_DN%ZF - M_UP%ZS) > Z_MATCH_TOL) CYCLE
         IF (MIN(M_DN%XF,M_UP%XF) <= MAX(M_DN%XS,M_UP%XS) + XY_OVLP_TOL) CYCLE
         IF (MIN(M_DN%YF,M_UP%YF) <= MAX(M_DN%YS,M_UP%YS) + XY_OVLP_TOL) CYCLE
         IF (PROCESS(NOM)==MY_RANK .AND. PROCESS(NM)/=MY_RANK) THEN
            IR = IR + 1
            RECV_NM(IR)  = NM
            RECV_NOM(IR) = NOM
            N_EL = 2 * M_DN%IBAR * M_DN%JBAR
            ALLOCATE(RECV_BUFS(IR)%BUF(N_EL))
            TAG_LOC = TAG_BASE_SGS + MOD((NM - 1)*NMESHES + NOM, 3000)
            CALL MPI_IRECV(RECV_BUFS(IR)%BUF, N_EL, MPI_DOUBLE_PRECISION, PROCESS(NM), TAG_LOC, &
                           MPI_COMM_WORLD, REQ_ARR(IR), IERR)
         ENDIF
      ENDDO
   ENDDO
   DO NM=1,NMESHES
      M_DN => MESHES(NM)
      DO NOM=1,NMESHES
         IF (NOM==NM) CYCLE
         M_UP => MESHES(NOM)
         IF (ABS(M_DN%ZF - M_UP%ZS) > Z_MATCH_TOL) CYCLE
         IF (MIN(M_DN%XF,M_UP%XF) <= MAX(M_DN%XS,M_UP%XS) + XY_OVLP_TOL) CYCLE
         IF (MIN(M_DN%YF,M_UP%YF) <= MAX(M_DN%YS,M_UP%YS) + XY_OVLP_TOL) CYCLE
         IF (PROCESS(NM)==MY_RANK .AND. PROCESS(NOM)/=MY_RANK) THEN
            IS = IS + 1
            SEND_NM(IS)  = NM
            SEND_NOM(IS) = NOM
            IB_S = M_DN%IBAR ; JB_S = M_DN%JBAR ; N_EL = 2 * IB_S * JB_S
            ALLOCATE(SEND_BUFS(IS)%BUF(N_EL))
            SEND_BUFS(IS)%BUF(1:IB_S*JB_S)      = RESHAPE(M_DN%SGS_QPRIME_ZMAX, (/IB_S*JB_S/))
            SEND_BUFS(IS)%BUF(IB_S*JB_S+1:N_EL) = RESHAPE(M_DN%SGS_ZBASE_ZMAX,  (/IB_S*JB_S/))
            TAG_LOC = TAG_BASE_SGS + MOD((NM - 1)*NMESHES + NOM, 3000)
            CALL MPI_ISEND(SEND_BUFS(IS)%BUF, N_EL, MPI_DOUBLE_PRECISION, PROCESS(NOM), TAG_LOC, &
                           MPI_COMM_WORLD, REQ_ARR(N_RECV+IS), IERR)
         ENDIF
      ENDDO
   ENDDO
ENDIF

! Same-rank Z-stacked direct copy
DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   M_DN => MESHES(NM)
   DO NOM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
      IF (NOM==NM) CYCLE
      M_UP => MESHES(NOM)
      IF (ABS(M_DN%ZF - M_UP%ZS) > Z_MATCH_TOL) CYCLE
      IF (MIN(M_DN%XF,M_UP%XF) <= MAX(M_DN%XS,M_UP%XS) + XY_OVLP_TOL) CYCLE
      IF (MIN(M_DN%YF,M_UP%YF) <= MAX(M_DN%YS,M_UP%YS) + XY_OVLP_TOL) CYCLE
      DO J=1,M_UP%JBAR
         Y_C = M_UP%YC(J)
         IF (Y_C < M_DN%YS .OR. Y_C > M_DN%YF) CYCLE
         J_DN = MAX(1, MIN(M_DN%JBAR, FLOOR(M_DN%CELLSJ(MIN(M_DN%CELLSJ_HI, &
                    MAX(M_DN%CELLSJ_LO, FLOOR((Y_C - M_DN%YS)*M_DN%RDYINT))))) + 1))
         DO I=1,M_UP%IBAR
            X_C = M_UP%XC(I)
            IF (X_C < M_DN%XS .OR. X_C > M_DN%XF) CYCLE
            I_DN = MAX(1, MIN(M_DN%IBAR, FLOOR(M_DN%CELLSI(MIN(M_DN%CELLSI_HI, &
                       MAX(M_DN%CELLSI_LO, FLOOR((X_C - M_DN%XS)*M_DN%RDXINT))))) + 1))
            M_UP%SGS_QPRIME_ZMIN(I,J) = M_DN%SGS_QPRIME_ZMAX(I_DN,J_DN)
            M_UP%SGS_ZBASE_ZMIN(I,J)  = M_DN%SGS_ZBASE_ZMAX(I_DN,J_DN)
         ENDDO
      ENDDO
   ENDDO
ENDDO

! Complete cross-rank transfers and unpack into M_UP%SGS_QPRIME_ZMIN / SGS_ZBASE_ZMIN
IF (N_REQ > 0) THEN
   CALL MPI_WAITALL(N_REQ, REQ_ARR, MPI_STATUSES_IGNORE, IERR)
   DO IR=1,N_RECV
      M_DN => MESHES(RECV_NM(IR))
      M_UP => MESHES(RECV_NOM(IR))
      IB_S = M_DN%IBAR ; JB_S = M_DN%JBAR
      DO J=1,M_UP%JBAR
         Y_C = M_UP%YC(J)
         IF (Y_C < M_DN%YS .OR. Y_C > M_DN%YF) CYCLE
         J_DN = MAX(1, MIN(JB_S, FLOOR(M_DN%CELLSJ(MIN(M_DN%CELLSJ_HI, &
                    MAX(M_DN%CELLSJ_LO, FLOOR((Y_C - M_DN%YS)*M_DN%RDYINT))))) + 1))
         DO I=1,M_UP%IBAR
            X_C = M_UP%XC(I)
            IF (X_C < M_DN%XS .OR. X_C > M_DN%XF) CYCLE
            I_DN = MAX(1, MIN(IB_S, FLOOR(M_DN%CELLSI(MIN(M_DN%CELLSI_HI, &
                       MAX(M_DN%CELLSI_LO, FLOOR((X_C - M_DN%XS)*M_DN%RDXINT))))) + 1))
            M_UP%SGS_QPRIME_ZMIN(I,J) = RECV_BUFS(IR)%BUF((J_DN - 1)*IB_S + I_DN)
            M_UP%SGS_ZBASE_ZMIN(I,J)  = RECV_BUFS(IR)%BUF(IB_S*JB_S + (J_DN - 1)*IB_S + I_DN)
         ENDDO
      ENDDO
   ENDDO
   IF (ALLOCATED(SEND_BUFS)) THEN
      DO IS=1,N_SEND
         IF (ALLOCATED(SEND_BUFS(IS)%BUF)) DEALLOCATE(SEND_BUFS(IS)%BUF)
      ENDDO
      DEALLOCATE(SEND_BUFS, SEND_NM, SEND_NOM)
   ENDIF
   IF (ALLOCATED(RECV_BUFS)) THEN
      DO IR=1,N_RECV
         IF (ALLOCATED(RECV_BUFS(IR)%BUF)) DEALLOCATE(RECV_BUFS(IR)%BUF)
      ENDDO
      DEALLOCATE(RECV_BUFS, RECV_NM, RECV_NOM)
   ENDIF
   DEALLOCATE(REQ_ARR)
ENDIF

END SUBROUTINE EXCHANGE_SGS_VERTICAL_PLUME


!> \brief Build cached solid-corner orthogonal wall neighbors and unified vertical flue width topology on mesh NM
!> \param NM Mesh index

SUBROUTINE BUILD_STORAGE_CORNER_TOPOLOGY(NM)

INTEGER, INTENT(IN) :: NM
INTEGER :: IW,II,JJ,KK,IIG,JJG,KKG,IOR,IDIR,IDIR_A,IDIR_B,ISGN,IOR_ORT,IIG_O,JJG_O,KKG_O,&
           IC_O,IW_O,SLOT,N_AX,AXIS_F,IDIR_F,IS_STEP,I_SCAN,J_SCAN,IC_S,IW_OPP,N_FLUE_STEPS
REAL(EB) :: X_O,Y_O,Z_O,W_SCAN,DN_S,DN_STEP,X_SEAM,Y_SEAM,W_EXT,X_RAY,Y_RAY
LOGICAL :: AX_A_HIT,AX_B_HIT,HAS_NBR_O,FOUND_EXT,HAS_NBR_RAY
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC,WC_O
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC,BC_O
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2
TYPE(SURFACE_TYPE), POINTER :: SF

M => MESHES(NM)

WALL_TOPO_LOOP: DO IW=1,M%N_EXTERNAL_WALL_CELLS+M%N_INTERNAL_WALL_CELLS
   WC => M%WALL(IW)
   IF (WC%B2_INDEX<=0) CYCLE WALL_TOPO_LOOP
   B2 => M%BOUNDARY_PROP2(WC%B2_INDEX)
   B2%N_CORNER_EXPOSED    = 1
   B2%IW_CORNER_ADJ       = 0
   B2%W_FLUE_CACHED       = -1._EB
   B2%N_FLUE_STEPS_CACHED = 1
   B2%FLUE_CROSSED_SEAM   = .FALSE.
   IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE WALL_TOPO_LOOP
   SF => SURFACE(WC%SURF_INDEX)
   BC => M%BOUNDARY_COORD(WC%BC_INDEX)
   II  = BC%II
   JJ  = BC%JJ
   KK  = BC%KK
   IIG = BC%IIG
   JJG = BC%JJG
   KKG = BC%KKG
   IOR = BC%IOR

   ! Solid-corner orthogonal neighbor lookup for subgrid corner ignition
   IF (SF%SUBGRID_CORNER_IGNITION .AND. &
       II>=1 .AND. II<=M%IBAR .AND. JJ>=1 .AND. JJ<=M%JBAR .AND. KK>=1 .AND. KK<=M%KBAR) THEN
      IF (M%CELL(M%CELL_INDEX(II,JJ,KK))%SOLID) THEN
         IDIR_A = 0 ; IDIR_B = 0
         SELECT CASE(ABS(IOR))
            CASE(1) ; IDIR_A = 2 ; IDIR_B = 3
            CASE(2) ; IDIR_A = 1 ; IDIR_B = 3
            CASE(3) ; IDIR_A = 1 ; IDIR_B = 2
         END SELECT
         IF (IDIR_A > 0) THEN
            AX_A_HIT = .FALSE.
            AX_B_HIT = .FALSE.
            DO N_AX=1,2
               IDIR = MERGE(IDIR_A, IDIR_B, N_AX==1)
               DO ISGN=-1,1,2
                  IOR_ORT = ISGN * IDIR
                  IIG_O = II ; JJG_O = JJ ; KKG_O = KK
                  SELECT CASE(IOR_ORT)
                     CASE( 1) ; IIG_O = II + 1
                     CASE(-1) ; IIG_O = II - 1
                     CASE( 2) ; JJG_O = JJ + 1
                     CASE(-2) ; JJG_O = JJ - 1
                     CASE( 3) ; KKG_O = KK + 1
                     CASE(-3) ; KKG_O = KK - 1
                  END SELECT
                  IF (IIG_O<1 .OR. IIG_O>M%IBAR .OR. JJG_O<1 .OR. JJG_O>M%JBAR .OR. KKG_O<1 .OR. KKG_O>M%KBAR) THEN
                     X_O = M%XC(II) + MERGE(REAL(ISGN,EB)*M%DX(II), 0._EB, IDIR==1)
                     Y_O = M%YC(JJ) + MERGE(REAL(ISGN,EB)*M%DY(JJ), 0._EB, IDIR==2)
                     Z_O = M%ZC(KK) + MERGE(REAL(ISGN,EB)*M%DZ(KK), 0._EB, IDIR==3)
                     IF (.NOT.IS_CROSS_MESH_SOLID_POINT(NM,X_O,Y_O,Z_O,HAS_NBR_O)) THEN
                        IF (N_AX==1) AX_A_HIT = .TRUE.
                        IF (N_AX==2) AX_B_HIT = .TRUE.
                     ENDIF
                     CYCLE
                  ENDIF
                  IC_O = M%CELL_INDEX(IIG_O,JJG_O,KKG_O)
                  IF (M%CELL(IC_O)%SOLID) CYCLE
                  IW_O = M%CELL(IC_O)%WALL_INDEX(-IOR_ORT)
                  IF (IW_O<=0 .OR. IW_O==IW) CYCLE
                  WC_O => M%WALL(IW_O)
                  IF (WC_O%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE
                  BC_O => M%BOUNDARY_COORD(WC_O%BC_INDEX)
                  IF (BC_O%II==II .AND. BC_O%JJ==JJ .AND. BC_O%KK==KK) THEN
                     SLOT = (N_AX - 1)*2 + MERGE(1, 2, ISGN<0)
                     B2%IW_CORNER_ADJ(SLOT) = IW_O
                     IF (N_AX==1) AX_A_HIT = .TRUE.
                     IF (N_AX==2) AX_B_HIT = .TRUE.
                  ENDIF
               ENDDO
            ENDDO
            B2%N_CORNER_EXPOSED = 1 + MERGE(1, 0, AX_A_HIT) + MERGE(1, 0, AX_B_HIT)
         ENDIF
      ENDIF
   ENDIF

   ! Unified opposing-wall/mirror vertical flue width cache for SGS flame feedback, CUP cavity, and water suppression
   IF ((SF%SUBGRID_FLAME_FEEDBACK .OR. SF%WATER_SUPPRESSION_ACTIVE) .AND. (ABS(IOR)==1 .OR. ABS(IOR)==2) .AND. &
       IIG>=1 .AND. IIG<=M%IBAR .AND. JJG>=1 .AND. JJG<=M%JBAR .AND. KKG>=1 .AND. KKG<=M%KBAR) THEN
      IF (.NOT.M%CELL(M%CELL_INDEX(IIG,JJG,KKG))%SOLID) THEN
         AXIS_F       = ABS(IOR)
         IDIR_F       = SIGN(1, IOR)
         W_SCAN       = 0._EB
         N_FLUE_STEPS = 0
         DN_STEP      = MERGE(M%DX(IIG), M%DY(JJG), AXIS_F==1)
         FLUE_CACHE_LOOP: DO IS_STEP=0,63
            I_SCAN = IIG + MERGE(IS_STEP*IDIR_F, 0, AXIS_F==1)
            J_SCAN = JJG + MERGE(IS_STEP*IDIR_F, 0, AXIS_F==2)
            IF (I_SCAN>=1 .AND. I_SCAN<=M%IBAR .AND. J_SCAN>=1 .AND. J_SCAN<=M%JBAR) THEN
               IC_S = M%CELL_INDEX(I_SCAN,J_SCAN,KKG)
               IF (IS_STEP>=1 .AND. M%CELL(IC_S)%SOLID) THEN
                  B2%W_FLUE_CACHED       = W_SCAN
                  B2%N_FLUE_STEPS_CACHED = MAX(1, IS_STEP)
                  B2%FLUE_CROSSED_SEAM   = .FALSE.
                  EXIT FLUE_CACHE_LOOP
               ENDIF
               DN_S         = MERGE(M%DX(I_SCAN), M%DY(J_SCAN), AXIS_F==1)
               DN_STEP      = DN_S
               W_SCAN       = W_SCAN + DN_S
               N_FLUE_STEPS = IS_STEP + 1
               IF (W_SCAN > W_FLUE_MAX_SGS + 1.E-6_EB) EXIT FLUE_CACHE_LOOP
               IW_OPP = M%CELL(IC_S)%WALL_INDEX(IOR)
               IF (IW_OPP > 0) THEN
                  IF (M%WALL(IW_OPP)%BOUNDARY_TYPE == SOLID_BOUNDARY) THEN
                     B2%W_FLUE_CACHED       = W_SCAN
                     B2%N_FLUE_STEPS_CACHED = N_FLUE_STEPS
                     B2%FLUE_CROSSED_SEAM   = .FALSE.
                     EXIT FLUE_CACHE_LOOP
                  ELSEIF (M%WALL(IW_OPP)%BOUNDARY_TYPE == MIRROR_BOUNDARY .AND. &
                          2._EB*W_SCAN <= W_FLUE_MAX_SGS + 1.E-6_EB) THEN
                     B2%W_FLUE_CACHED       = 2._EB*W_SCAN
                     B2%N_FLUE_STEPS_CACHED = N_FLUE_STEPS
                     B2%FLUE_CROSSED_SEAM   = .FALSE.
                     EXIT FLUE_CACHE_LOOP
                  ELSEIF (M%WALL(IW_OPP)%BOUNDARY_TYPE == INTERPOLATED_BOUNDARY) THEN
                     X_SEAM = MERGE(MERGE(M%X(I_SCAN), M%X(I_SCAN-1), IDIR_F > 0), M%XC(I_SCAN), AXIS_F==1)
                     Y_SEAM = MERGE(MERGE(M%Y(J_SCAN), M%Y(J_SCAN-1), IDIR_F > 0), M%YC(J_SCAN), AXIS_F==2)
                     CALL CHECK_CROSS_MESH_FLUE_WALL(NM, X_SEAM, Y_SEAM, M%ZC(KKG), AXIS_F, IDIR_F, &
                                                     W_SCAN, W_FLUE_MAX_SGS, FOUND_EXT, W_EXT)
                     IF (FOUND_EXT) THEN
                        B2%W_FLUE_CACHED       = W_EXT
                        B2%N_FLUE_STEPS_CACHED = N_FLUE_STEPS
                        B2%FLUE_CROSSED_SEAM   = .TRUE.
                        EXIT FLUE_CACHE_LOOP
                     ENDIF
                  ENDIF
               ENDIF
            ELSE
               X_RAY = M%XC(IIG) + MERGE(REAL(IDIR_F,EB)*(W_SCAN - 0.5_EB*M%DX(IIG) + 0.5_EB*DN_STEP), 0._EB, AXIS_F==1)
               Y_RAY = M%YC(JJG) + MERGE(REAL(IDIR_F,EB)*(W_SCAN - 0.5_EB*M%DY(JJG) + 0.5_EB*DN_STEP), 0._EB, AXIS_F==2)
               IF (IS_CROSS_MESH_SOLID_POINT(NM, X_RAY, Y_RAY, M%ZC(KKG), HAS_NBR_RAY)) THEN
                  IF (IS_STEP>=1) THEN
                     B2%W_FLUE_CACHED       = W_SCAN
                     B2%N_FLUE_STEPS_CACHED = MAX(1, N_FLUE_STEPS)
                     B2%FLUE_CROSSED_SEAM   = .TRUE.
                  ENDIF
                  EXIT FLUE_CACHE_LOOP
               ENDIF
               IF (.NOT.HAS_NBR_RAY) EXIT FLUE_CACHE_LOOP
               W_SCAN = W_SCAN + DN_STEP
            ENDIF
            IF (W_SCAN >= W_FLUE_MAX_SGS) EXIT FLUE_CACHE_LOOP
         ENDDO FLUE_CACHE_LOOP
      ENDIF
   ENDIF
ENDDO WALL_TOPO_LOOP

END SUBROUTINE BUILD_STORAGE_CORNER_TOPOLOGY


!> \brief Compute Carslaw-Jaeger 2D/3D multidimensional corner ignition boost for a wall cell
!> \param NM Mesh index
!> \param IW Wall cell index
!> \param SF Surface type pointer
!> \param B1 Boundary prop1 pointer
!> \param B2 Boundary prop2 pointer
!> \param TMP_CORNER_EFF Effective corner temperature (K) for ignition threshold test
!> \param F_CORNER_EFF Effective incident-flux multiplier in [1, sqrt(3)] for FTP ignition

SUBROUTINE COMPUTE_CORNER_IGNITION_BOOST(NM,IW,SF,B1,B2,TMP_CORNER_EFF,F_CORNER_EFF)

INTEGER, INTENT(IN) :: NM,IW
TYPE(SURFACE_TYPE), POINTER, INTENT(IN) :: SF
TYPE(BOUNDARY_PROP1_TYPE), POINTER, INTENT(IN) :: B1
TYPE(BOUNDARY_PROP2_TYPE), POINTER, INTENT(IN) :: B2
REAL(EB), INTENT(OUT) :: TMP_CORNER_EFF,F_CORNER_EFF
REAL(EB), PARAMETER :: HT3D_CORNER_DNS_DX  = 0.008_EB !< HT3D cell-size threshold where 3D corner conduction resolves (m)
REAL(EB), PARAMETER :: HT3D_CORNER_DECAY   = 0.025_EB !< HT3D blending decay length for subgrid corner boost (m)
REAL(EB), PARAMETER :: DT_SELF_PREHEAT_MIN = 5._EB    !< Minimum local solid preheat rise (K) required before corner boost
REAL(EB), PARAMETER :: MDOT_FLAME_ADJ_MIN  = 1.E-4_EB !< Adjacent-face pyrolysis mass flux (kg/(m2*s)) marking flaming edge
REAL(EB), PARAMETER :: DT_FLAME_ADJ_MIN    = 150._EB  !< Adjacent-face temperature rise (K) marking active flaming edge
REAL(EB), PARAMETER :: WET_WRAP_CUTOFF     = 0.25_EB  !< Max surface wet fraction permitting corner flame-wrap boost
REAL(EB), PARAMETER :: WRAP_SELF_CAP_FAC   = 1.15_EB  !< Max Fourier-bounded corner excess relative to local DT_SELF
REAL(EB), PARAMETER :: WRAP_GEOM_MEAN_FAC  = 0.65_EB  !< Carslaw-Jaeger geometric-mean corner conduction factor
REAL(EB) :: DX_LOC,WET_LOC,PHI_CORNER,DT_SELF,DT_AX_A,DT_AX_B,DT_M1,DT_M2,DT_ADD,DT_O,&
            MDOT_O,DT_FLAME_ADJ,DT_WRAP
INTEGER :: K,IW_O
TYPE(MESH_TYPE), POINTER :: M
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1_O

TMP_CORNER_EFF = B1%TMP_F
F_CORNER_EFF   = 1._EB
IF (IW<=0 .OR. B2%N_CORNER_EXPOSED<2) RETURN

WET_LOC = MAX(0._EB, MIN(1._EB, B2%WET_FRACTION))
IF (SF%HT_DIM > 1) THEN
   DX_LOC     = 1._EB / MAX(TWENTY_EPSILON_EB, B1%RDN)
   PHI_CORNER = (1._EB - EXP(-MAX(0._EB, DX_LOC - HT3D_CORNER_DNS_DX)/HT3D_CORNER_DECAY)) * (1._EB - WET_LOC)
ELSE
   PHI_CORNER = 1._EB - WET_LOC
ENDIF
IF (PHI_CORNER <= 1.E-4_EB) RETURN

DT_SELF = MAX(0._EB, B1%TMP_F - TMPA)
IF (DT_SELF <= DT_SELF_PREHEAT_MIN) RETURN

M => MESHES(NM)
DT_AX_A      = 0._EB
DT_AX_B      = 0._EB
DT_FLAME_ADJ = 0._EB

DO K=1,4
   IW_O = B2%IW_CORNER_ADJ(K)
   IF (IW_O>0) THEN
      B1_O => M%BOUNDARY_PROP1(M%WALL(IW_O)%B1_INDEX)
      DT_O = MAX(0._EB, B1_O%TMP_F - TMPA)
      IF (K<=2) THEN
         DT_AX_A = MAX(DT_AX_A, DT_O)
      ELSE
         DT_AX_B = MAX(DT_AX_B, DT_O)
      ENDIF
      MDOT_O = 0._EB
      IF (ALLOCATED(B1_O%M_DOT_G_PP_ADJUST)) &
         MDOT_O = SUM(MAX(0._EB, B1_O%M_DOT_G_PP_ADJUST(1:N_TRACKED_SPECIES)))
      IF (MDOT_O > MDOT_FLAME_ADJ_MIN .AND. DT_O > DT_FLAME_ADJ_MIN) DT_FLAME_ADJ = MAX(DT_FLAME_ADJ, DT_O)
   ENDIF
ENDDO

DT_M1  = MAX(MIN(DT_SELF, DT_AX_A), MIN(DT_SELF, DT_AX_B))
DT_M2  = MIN(MIN(DT_SELF, DT_AX_A), MIN(DT_SELF, DT_AX_B))
DT_ADD = PHI_CORNER * ((SQRT(2._EB) - 1._EB)*DT_M1 + (SQRT(3._EB) - SQRT(2._EB))*DT_M2)
IF (DT_FLAME_ADJ > 0._EB .AND. WET_LOC < WET_WRAP_CUTOFF) THEN
   DT_WRAP = PHI_CORNER * MIN(WRAP_SELF_CAP_FAC * DT_SELF, WRAP_GEOM_MEAN_FAC * SQRT(DT_SELF * DT_FLAME_ADJ))
   DT_ADD  = MAX(DT_ADD, DT_WRAP)
ENDIF

TMP_CORNER_EFF = B1%TMP_F + DT_ADD
F_CORNER_EFF   = MIN(SQRT(3._EB), 1._EB + DT_ADD / MAX(10._EB, DT_SELF))

END SUBROUTINE COMPUTE_CORNER_IGNITION_BOOST


!> \brief Update subgrid-scale wall/flue flame-sheet heat feedback on mesh NM synchronized with CALL_HT_1D
!> \param NM Mesh index
!> \param DT_BC_IN Solid heat-transfer time interval (s) matching SOLID_HEAT_TRANSFER

SUBROUTINE UPDATE_SUBGRID_STORAGE_PHYSICS(NM,DT_BC_IN)

INTEGER, INTENT(IN) :: NM
REAL(EB), INTENT(IN) :: DT_BC_IN
! Physical boundary-layer and wall-flame parameters (Quintiere/Orloff/Delichatsios; MaCFP wall flames)
REAL(EB), PARAMETER :: DELTA_BL_FLAME    = 0.008_EB  !< Wall-flame thermal boundary-layer standoff thickness (m)
REAL(EB), PARAMETER :: DN_DNS_CUTOFF     = 0.0025_EB !< Wall-to-cell-center DNS cutoff (2.5 mm => dx = 5 mm)
REAL(EB), PARAMETER :: Q_FLAME_CONV_BASE = 22000._EB !< Attached wall-flame convective heat-flux base (W/m2)
REAL(EB), PARAMETER :: Q_FLAME_RAD_SCALE = 24000._EB !< Attached thin-sheet radiative heat-flux scale (W/m2)
REAL(EB), PARAMETER :: Q_WRAP_CONV_BASE  = 16000._EB !< Corner flame-tip wrap-around convective preheat base (W/m2)
REAL(EB), PARAMETER :: Q_WRAP_RAD_SCALE  = 16000._EB !< Corner flame-tip wrap-around radiative preheat scale (W/m2)
REAL(EB), PARAMETER :: L_WRAP_REF        = 0.09_EB   !< Characteristic corner flame-tip wrap length scale (m)
REAL(EB), PARAMETER :: H_TIER_GAP_MAX    = 0.25_EB   !< Maximum overhanging solid-shelf / tier gap height (m)
REAL(EB), PARAMETER :: D_TOP_SCAN_MAX    = 0.40_EB   !< Horizontal flame spillover scan radius on top faces (m)
REAL(EB), PARAMETER :: H_PLUME_SCAN_MAX  = 2.50_EB   !< Maximum downward flue plume integration height (m)
REAL(EB), PARAMETER :: Q_PRIME_MIN       = 500._EB   !< Minimum line-HRR threshold (W/m) for wall-flame attachment
REAL(EB), PARAMETER :: Q_PRIME_RAMP      = 2500._EB  !< Line-HRR ramp span (W/m) to full attached flame flux
REAL(EB), PARAMETER :: C_FLAME_HT_WALL   = 0.0465_EB !< Delichatsios wall-flame height coefficient (m / (kW/m)^(2/3))
REAL(EB), PARAMETER :: DECAY_PLUME_Z     = 2.5_EB    !< Exponential flame-tip decay rate above Z_FLAME
REAL(EB), PARAMETER :: F_FLUE_OPEN       = 0.68_EB   !< Open-wall (unconfined) flame-sheet heat-flux factor
REAL(EB), PARAMETER :: F_FLUE_CONFINED   = 0.35_EB   !< Narrow-flue opposing-wall radiative view-factor boost
REAL(EB), PARAMETER :: F_FLUE_CEILING    = 1.15_EB   !< Downward-facing shelf/ceiling impingement factor (IOR=-3)
REAL(EB), PARAMETER :: F_FLUE_TOP_SLOT   = 1.20_EB   !< Overhung horizontal tier-slot top-face factor (IOR=+3)
REAL(EB), PARAMETER :: F_FLUE_TOP_OPEN   = 0.80_EB   !< Unobstructed top-face flame spillover factor (IOR=+3)
REAL(EB), PARAMETER :: TAN_EDGE_WEIGHT   = 0.55_EB   !< Non-additive tangential flame-edge preheating weight
REAL(EB), PARAMETER :: DS_TAN_MAX        = 0.22_EB   !< Maximum tangential cell width (m) for lateral edge preheat
REAL(EB), PARAMETER :: K_STEAM_ATTEN     = 45._EB    !< Excess water-vapor steam attenuation rate (1/(kg/kg))
REAL(EB), PARAMETER :: K_EVAP_ATTEN      = 120._EB   !< Local droplet evaporation sink attenuation rate (m3*s/kg)
REAL(EB), PARAMETER :: CP_GAS_SGS        = 1150._EB  !< Representative hot near-wall gas specific heat (J/(kg*K))
REAL(EB), PARAMETER :: SGS_MAX_GAS_FRAC  = 0.15_EB   !< Max gas-cell sensible enthalpy extraction fraction per step
REAL(EB), PARAMETER :: Y_O2_AMBIENT      = 0.2324_EB !< Ambient air oxygen mass fraction (kg/kg)
INTEGER :: IW,IIG,JJG,KKG,IOR,K,KK_BOT,II_S,JJ_S,NS,IS_STEP,N_FLUE_STEPS,N_STEPS_Q,IC_S,&
           IT_S,II_T,JJ_T,IDIR_H,K_UP,IW_O,K_O
REAL(EB) :: DX_CELL,DN_LOC,TAU_BL,ALPHA_SGS,WET_LOC,DRY_LOC,TMP_G_LOC,Y_O2_LOC,PHI_O2,W_FLUE,W_SCAN,DN_S,&
            Q_PRIME,Q_ROW,Z_BASE,DZ_FL,Z_FLAME,Z_RATIO,PHI_Z,F_FLUE,CHI_EFF,EMISS_EFF,Q_FLAME_PHYS,&
            Q_RES_ABS,Q_SGS_TARGET,Q_GAS_CAP,RAMP_Q,ZZ_LOC(MAX_SPECIES),PHI_SPRAY,DZ_W_MAX,&
            DZ_W_LOC,MDOT_W_MAX,Q_TAN,DS_T,Q_DIR,D_SCAN,D_MIN_FL,Q_CELL_EFF,DS_H,Q_THRESH,&
            X_RAY,Y_RAY,Z_RAY,DN_STEP,W_SCAN_Q,Q_WRAP_PHYS,MDOT_O,TMP_O,Q_ZMIN_ROW,Z_ZMIN_LOC
LOGICAL :: FOUND_OPP_WALL,HAS_ACTIVE_BASE,ANY_FLAME_FB,HAS_NBR_RAY,CROSSED_SEAM,HAS_CORNER_FLAME
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:) :: RHOP_LOC
REAL(EB), POINTER, CONTIGUOUS, DIMENSION(:,:,:,:) :: ZZP_LOC
TYPE(WALL_TYPE), POINTER :: WC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
TYPE(BOUNDARY_PROP1_TYPE), POINTER :: B1,B1_O
TYPE(BOUNDARY_PROP2_TYPE), POINTER :: B2
TYPE(SURFACE_TYPE), POINTER :: SF
TYPE(MESH_TYPE), POINTER :: M_LOC

M_LOC => MESHES(NM)
ANY_FLAME_FB = ANY(SURFACE(0:N_SURF)%SUBGRID_FLAME_FEEDBACK)
IF (.NOT.ANY_FLAME_FB .OR. SOLID_PHASE_ONLY) RETURN

IF (PREDICTOR) THEN
   RHOP_LOC => M_LOC%RHOS
   ZZP_LOC  => M_LOC%ZZS
ELSE
   RHOP_LOC => M_LOC%RHO
   ZZP_LOC  => M_LOC%ZZ
ENDIF

!$OMP PARALLEL DO SCHEDULE(DYNAMIC,32) &
!$OMP& PRIVATE(IW,WC,SF,BC,B1,B1_O,B2,IIG,JJG,KKG,IOR,DX_CELL,DN_LOC,TAU_BL,ALPHA_SGS,WET_LOC,DRY_LOC,&
!$OMP&         TMP_G_LOC,Y_O2_LOC,PHI_O2,W_FLUE,W_SCAN,DN_S,FOUND_OPP_WALL,N_FLUE_STEPS,N_STEPS_Q,IS_STEP,II_S,JJ_S,&
!$OMP&         IC_S,Q_PRIME,Q_ROW,Z_BASE,HAS_ACTIVE_BASE,K,KK_BOT,DZ_FL,Z_FLAME,Z_RATIO,PHI_Z,&
!$OMP&         F_FLUE,CHI_EFF,EMISS_EFF,Q_FLAME_PHYS,Q_RES_ABS,Q_SGS_TARGET,Q_GAS_CAP,RAMP_Q,ZZ_LOC,NS,&
!$OMP&         IT_S,II_T,JJ_T,IDIR_H,K_UP,PHI_SPRAY,DZ_W_MAX,DZ_W_LOC,MDOT_W_MAX,Q_TAN,DS_T,&
!$OMP&         Q_DIR,D_SCAN,D_MIN_FL,Q_CELL_EFF,DS_H,Q_THRESH,X_RAY,Y_RAY,Z_RAY,DN_STEP,W_SCAN_Q,&
!$OMP&         HAS_NBR_RAY,CROSSED_SEAM,HAS_CORNER_FLAME,Q_WRAP_PHYS,IW_O,K_O,MDOT_O,TMP_O,&
!$OMP&         Q_ZMIN_ROW,Z_ZMIN_LOC)
SGS_WALL_LOOP: DO IW=1,M_LOC%N_EXTERNAL_WALL_CELLS+M_LOC%N_INTERNAL_WALL_CELLS
   WC => M_LOC%WALL(IW)
   IF (WC%B2_INDEX<=0) CYCLE SGS_WALL_LOOP
   B2 => M_LOC%BOUNDARY_PROP2(WC%B2_INDEX)
   B2%Q_SGS_FLAME = 0._EB
   IF (WC%BOUNDARY_TYPE/=SOLID_BOUNDARY) CYCLE SGS_WALL_LOOP
   SF => SURFACE(WC%SURF_INDEX)
   IF (.NOT.SF%SUBGRID_FLAME_FEEDBACK) CYCLE SGS_WALL_LOOP
   BC  => M_LOC%BOUNDARY_COORD(WC%BC_INDEX)
   IOR = BC%IOR
   IF (ABS(IOR)<1 .OR. ABS(IOR)>3) CYCLE SGS_WALL_LOOP

   B1  => M_LOC%BOUNDARY_PROP1(WC%B1_INDEX)
   IIG = BC%IIG ; JJG = BC%JJG ; KKG = BC%KKG
   IF (IIG<1 .OR. IIG>M_LOC%IBAR .OR. JJG<1 .OR. JJG>M_LOC%JBAR .OR. KKG<1 .OR. KKG>M_LOC%KBAR) CYCLE SGS_WALL_LOOP

   ! Exact 1D finite-volume cell-averaging deficit of an exponential wall-flame boundary layer over [0, dx/2]
   DX_CELL = 1._EB / MAX(TWENTY_EPSILON_EB, B1%RDN)
   DN_LOC  = 0.5_EB * DX_CELL
   IF (DN_LOC <= DN_DNS_CUTOFF) CYCLE SGS_WALL_LOOP
   TAU_BL    = DN_LOC / DELTA_BL_FLAME
   ALPHA_SGS = MAX(0._EB, 1._EB - (1._EB - EXP(-TAU_BL)) / MAX(TAU_BL, TWENTY_EPSILON_EB))
   IF (ALPHA_SGS <= 1.E-4_EB) CYCLE SGS_WALL_LOOP

   WET_LOC = MAX(0._EB, MIN(1._EB, MAX(B2%WET_FRACTION, B2%QUENCH_FRACTION)))
   DRY_LOC = 1._EB - WET_LOC
   IF (DRY_LOC <= 1.E-3_EB) CYCLE SGS_WALL_LOOP
   IF (B2%SUPP_STATE == SUPP_STATE_QUENCHED) CYCLE SGS_WALL_LOOP

   TMP_G_LOC = M_LOC%TMP(IIG,JJG,KKG)
   IF (TMP_G_LOC <= TMPA + 5._EB) CYCLE SGS_WALL_LOOP

   ! Oxygen starvation gate (permits active combustion in-cell while shutting off in vitiated cold smoke)
   Y_O2_LOC = Y_O2_AMBIENT
   PHI_O2   = 1._EB
   IF (O2_INDEX > 0 .AND. N_TRACKED_SPECIES > 1) THEN
      DO NS=1,N_TRACKED_SPECIES
         ZZ_LOC(NS) = ZZP_LOC(IIG,JJG,KKG,NS)
      ENDDO
      CALL GET_MASS_FRACTION(ZZ_LOC(1:N_TRACKED_SPECIES), O2_INDEX, Y_O2_LOC)
      IF (M_LOC%Q(IIG,JJG,KKG) > 5000._EB) THEN
         PHI_O2 = MAX(0.5_EB, MIN(1._EB, (Y_O2_LOC - 0.04_EB)/0.10_EB))
      ELSE
         PHI_O2 = MAX(0._EB, MIN(1._EB, (Y_O2_LOC - 0.10_EB)/0.08_EB))
      ENDIF
   ENDIF
   IF (PHI_O2 <= 1.E-3_EB) CYCLE SGS_WALL_LOOP

   ! Active spray / wall-film evaporation steam attenuation (identically 1.0 in dry fires)
   PHI_SPRAY = 1._EB
   IF (LIQUID_DROPLETS .AND. I_WATER > 0) THEN
      DZ_W_MAX   = 0._EB
      MDOT_W_MAX = 0._EB
      K_UP       = MERGE(MIN(M_LOC%KBAR, KKG+6), KKG, ABS(IOR)==1 .OR. ABS(IOR)==2)
      SPRAY_SCAN_LOOP: DO K=KKG,K_UP
         IF (M_LOC%CELL(M_LOC%CELL_INDEX(IIG,JJG,K))%SOLID) EXIT SPRAY_SCAN_LOOP
         DZ_W_LOC = MAX(0._EB, ZZP_LOC(IIG,JJG,K,I_WATER) - SPECIES_MIXTURE(I_WATER)%ZZ0 - &
                        0.50_EB * MAX(0._EB, Y_O2_AMBIENT - Y_O2_LOC))
         DZ_W_MAX = MAX(DZ_W_MAX, DZ_W_LOC)
         IF (ALLOCATED(M_LOC%M_DOT_PPP)) MDOT_W_MAX = MAX(MDOT_W_MAX, MAX(0._EB, M_LOC%M_DOT_PPP(IIG,JJG,K,I_WATER)))
      ENDDO SPRAY_SCAN_LOOP
      PHI_SPRAY = EXP(-K_STEAM_ATTEN * MAX(0._EB, DZ_W_MAX - 0.002_EB) - K_EVAP_ATTEN * MDOT_W_MAX)
      IF (PHI_SPRAY <= 1.E-3_EB) CYCLE SGS_WALL_LOOP
   ENDIF

   ! Detect parallel-wall flue / horizontal tier-slot confinement (seam-invariant across neighboring meshes)
   FOUND_OPP_WALL  = .FALSE.
   CROSSED_SEAM    = .FALSE.
   W_FLUE          = W_FLUE_MAX_SGS
   N_FLUE_STEPS    = 1
   Q_PRIME         = 0._EB
   Z_BASE          = M_LOC%ZC(KKG)
   DZ_FL           = 0._EB
   HAS_ACTIVE_BASE = .FALSE.

   ORIENT_SGS_IF: IF (IOR == 3) THEN
      ! Upward-facing carton top or horizontal tier-slot lower face: check overhanging tier within H_TIER_GAP_MAX
      W_SCAN  = 0._EB
      DN_STEP = M_LOC%DZ(M_LOC%KBAR)
      TOP_GAP_LOOP: DO IS_STEP=0,12
         K = KKG + IS_STEP
         IF (K <= M_LOC%KBAR) THEN
            IF (IS_STEP > 0 .AND. M_LOC%CELL(M_LOC%CELL_INDEX(IIG,JJG,K))%SOLID) THEN
               FOUND_OPP_WALL = .TRUE.
               W_FLUE         = W_SCAN
               EXIT TOP_GAP_LOOP
            ENDIF
            W_SCAN = W_SCAN + M_LOC%DZ(K)
         ELSE
            Z_RAY = M_LOC%ZC(KKG) + W_SCAN - 0.5_EB*M_LOC%DZ(KKG) + 0.5_EB*DN_STEP
            IF (IS_CROSS_MESH_SOLID_POINT(NM, M_LOC%XC(IIG), M_LOC%YC(JJG), Z_RAY, HAS_NBR_RAY)) THEN
               FOUND_OPP_WALL = .TRUE.
               W_FLUE         = W_SCAN
               EXIT TOP_GAP_LOOP
            ENDIF
            IF (.NOT.HAS_NBR_RAY) EXIT TOP_GAP_LOOP
            W_SCAN = W_SCAN + DN_STEP
         ENDIF
         IF (W_SCAN >= H_TIER_GAP_MAX) EXIT TOP_GAP_LOOP
      ENDDO TOP_GAP_LOOP

      ! Scan 4 cardinal directions up to D_TOP_SCAN_MAX for top flame spillover & perimeter vertical flames
      D_MIN_FL = 1.E6_EB
      TOP_DIR_LOOP: DO IDIR_H=1,4
         Q_DIR  = 0._EB
         D_SCAN = 0._EB
         DO IS_STEP=0,8
            II_S = IIG
            JJ_S = JJG
            IF (IDIR_H==1) II_S = IIG + IS_STEP
            IF (IDIR_H==2) II_S = IIG - IS_STEP
            IF (IDIR_H==3) JJ_S = JJG + IS_STEP
            IF (IDIR_H==4) JJ_S = JJG - IS_STEP
            IF (II_S<0 .OR. II_S>M_LOC%IBP1 .OR. JJ_S<0 .OR. JJ_S>M_LOC%JBP1) EXIT
            IF (II_S==0 .OR. II_S==M_LOC%IBP1 .OR. JJ_S==0 .OR. JJ_S==M_LOC%JBP1) THEN
               X_RAY = M_LOC%XC(IIG) + MERGE(REAL(II_S-IIG,EB)*M_LOC%DX(IIG), 0._EB, IDIR_H<=2)
               Y_RAY = M_LOC%YC(JJG) + MERGE(REAL(JJ_S-JJG,EB)*M_LOC%DY(JJG), 0._EB, IDIR_H>=3)
               IF (IS_CROSS_MESH_SOLID_POINT(NM, X_RAY, Y_RAY, M_LOC%ZC(KKG), HAS_NBR_RAY)) EXIT
               IF (.NOT.HAS_NBR_RAY) EXIT
            ELSEIF (M_LOC%CELL(M_LOC%CELL_INDEX(II_S,JJ_S,KKG))%SOLID) THEN
               EXIT
            ENDIF
            DS_H       = MERGE(M_LOC%DX(MAX(1,MIN(M_LOC%IBAR,II_S))), M_LOC%DY(MAX(1,MIN(M_LOC%JBAR,JJ_S))), IDIR_H<=2)
            Q_CELL_EFF = MAX(0._EB, M_LOC%Q(II_S,JJ_S,KKG)) * M_LOC%DZ(KKG)
            IF (KKG > 1 .AND. II_S>=1 .AND. II_S<=M_LOC%IBAR .AND. JJ_S>=1 .AND. JJ_S<=M_LOC%JBAR) THEN
               IF (.NOT.M_LOC%CELL(M_LOC%CELL_INDEX(II_S,JJ_S,KKG-1))%SOLID) &
                  Q_CELL_EFF = MAX(Q_CELL_EFF, 0.75_EB * MAX(0._EB, M_LOC%Q(II_S,JJ_S,KKG-1)) * M_LOC%DZ(KKG-1))
            ENDIF
            Q_DIR = Q_DIR + Q_CELL_EFF * DS_H
            IF (Q_CELL_EFF > 300._EB) THEN
               HAS_ACTIVE_BASE = .TRUE.
               D_MIN_FL = MIN(D_MIN_FL, D_SCAN)
            ENDIF
            D_SCAN = D_SCAN + DS_H
            IF (D_SCAN >= D_TOP_SCAN_MAX) EXIT
         ENDDO
         Q_PRIME = MAX(Q_PRIME, Q_DIR)
      ENDDO TOP_DIR_LOOP
      DZ_FL = MERGE(D_MIN_FL, 0._EB, HAS_ACTIVE_BASE)
   ELSE ORIENT_SGS_IF
      IF (ABS(IOR)==1 .OR. ABS(IOR)==2) THEN
         FOUND_OPP_WALL = (B2%W_FLUE_CACHED > 0._EB .AND. B2%W_FLUE_CACHED < W_FLUE_MAX_SGS)
         IF (FOUND_OPP_WALL) THEN
            W_FLUE       = B2%W_FLUE_CACHED
            N_FLUE_STEPS = MAX(1, B2%N_FLUE_STEPS_CACHED)
            CROSSED_SEAM = B2%FLUE_CROSSED_SEAM
         ENDIF
      ENDIF

      ! Integrate HRR per unit width Q_PRIME (W/m) downward from KKG (halting at any intervening solid shelf/floor)
      KK_BOT = KKG
      DOWN_SCAN_LOOP: DO K=KKG,1,-1
         IF (M_LOC%ZC(KKG) - M_LOC%ZC(K) > H_PLUME_SCAN_MAX) EXIT DOWN_SCAN_LOOP
         IF (M_LOC%CELL(M_LOC%CELL_INDEX(IIG,JJG,K))%SOLID) EXIT DOWN_SCAN_LOOP
         KK_BOT = K
         Q_ROW  = 0._EB
         IF (ABS(IOR)==1 .OR. ABS(IOR)==2) THEN
            IF (FOUND_OPP_WALL) THEN
               W_SCAN_Q  = 0._EB
               N_STEPS_Q = N_FLUE_STEPS + MERGE(1, 0, CROSSED_SEAM) - 1
               DO IS_STEP=0,N_STEPS_Q
                  II_S = IIG + MERGE(SIGN(IS_STEP, IOR), 0, ABS(IOR)==1)
                  JJ_S = JJG + MERGE(SIGN(IS_STEP, IOR), 0, ABS(IOR)==2)
                  IF (II_S<0 .OR. II_S>M_LOC%IBP1 .OR. JJ_S<0 .OR. JJ_S>M_LOC%JBP1) EXIT
                  IF (II_S>=1 .AND. II_S<=M_LOC%IBAR .AND. JJ_S>=1 .AND. JJ_S<=M_LOC%JBAR) THEN
                     IF (M_LOC%CELL(M_LOC%CELL_INDEX(II_S,JJ_S,K))%SOLID) EXIT
                     DN_S = MERGE(M_LOC%DX(II_S), M_LOC%DY(JJ_S), ABS(IOR)==1)
                  ELSE
                     IF (.NOT.CROSSED_SEAM) EXIT
                     DN_S = MERGE(M_LOC%DX(MAX(1,MIN(M_LOC%IBAR,II_S))), M_LOC%DY(MAX(1,MIN(M_LOC%JBAR,JJ_S))), ABS(IOR)==1)
                  ENDIF
                  IF (IS_STEP>0 .AND. W_SCAN_Q >= W_FLUE - 1.E-5_EB) EXIT
                  Q_ROW    = Q_ROW + MAX(0._EB, M_LOC%Q(II_S,JJ_S,K)) * DN_S
                  W_SCAN_Q = W_SCAN_Q + DN_S
               ENDDO
               IF (CROSSED_SEAM .AND. W_SCAN_Q >= 0.45_EB*W_FLUE .AND. W_SCAN_Q < W_FLUE - 1.E-4_EB) THEN
                  Q_ROW = Q_ROW * MIN(2.0_EB, W_FLUE / W_SCAN_Q)
               ENDIF
               DN_S = MIN(W_FLUE, 0.15_EB)
            ELSE
               DN_S  = MIN(MERGE(M_LOC%DX(IIG), M_LOC%DY(JJG), ABS(IOR)==1), 0.10_EB)
               Q_ROW = MAX(0._EB, M_LOC%Q(IIG,JJG,K)) * DN_S
            ENDIF
            ! Non-additive lateral flame-edge preheating from adjacent tangential cells (<= DS_TAN_MAX)
            DO IT_S=-1,1,2
               II_T = IIG + MERGE(IT_S, 0, ABS(IOR)==2)
               JJ_T = JJG + MERGE(IT_S, 0, ABS(IOR)==1)
               IF (II_T<0 .OR. II_T>M_LOC%IBP1 .OR. JJ_T<0 .OR. JJ_T>M_LOC%JBP1) CYCLE
               DS_T = MERGE(M_LOC%DX(MAX(1,MIN(M_LOC%IBAR,II_T))), M_LOC%DY(MAX(1,MIN(M_LOC%JBAR,JJ_T))), ABS(IOR)==2)
               IF (DS_T > DS_TAN_MAX) CYCLE
               IF (II_T>=1 .AND. II_T<=M_LOC%IBAR .AND. JJ_T>=1 .AND. JJ_T<=M_LOC%JBAR) THEN
                  IF (M_LOC%CELL(M_LOC%CELL_INDEX(II_T,JJ_T,K))%SOLID) CYCLE
               ELSE
                  X_RAY = M_LOC%XC(IIG) + MERGE(REAL(IT_S,EB)*DS_T, 0._EB, ABS(IOR)==2)
                  Y_RAY = M_LOC%YC(JJG) + MERGE(REAL(IT_S,EB)*DS_T, 0._EB, ABS(IOR)==1)
                  IF (IS_CROSS_MESH_SOLID_POINT(NM, X_RAY, Y_RAY, M_LOC%ZC(K), HAS_NBR_RAY) .OR. .NOT.HAS_NBR_RAY) CYCLE
               ENDIF
               Q_TAN = MAX(0._EB, M_LOC%Q(II_T,JJ_T,K)) * DN_S
               Q_ROW = MAX(Q_ROW, TAN_EDGE_WEIGHT * Q_TAN)
            ENDDO
         ELSE
            DN_S  = SQRT(M_LOC%DX(IIG)*M_LOC%DY(JJG))
            Q_ROW = MAX(0._EB, M_LOC%Q(IIG,JJG,K)) * DN_S
            DO IDIR_H=1,4
               II_T = IIG + MERGE(1, MERGE(-1, 0, IDIR_H==2), IDIR_H==1)
               JJ_T = JJG + MERGE(1, MERGE(-1, 0, IDIR_H==4), IDIR_H==3)
               IF (II_T<1 .OR. II_T>M_LOC%IBAR .OR. JJ_T<1 .OR. JJ_T>M_LOC%JBAR) CYCLE
               IF (M_LOC%CELL(M_LOC%CELL_INDEX(II_T,JJ_T,K))%SOLID) CYCLE
               Q_ROW = MAX(Q_ROW, TAN_EDGE_WEIGHT * MAX(0._EB, M_LOC%Q(II_T,JJ_T,K)) * DN_S)
            ENDDO
         ENDIF
         Q_THRESH = MERGE(1000._EB, 2200._EB, FOUND_OPP_WALL .OR. IOR==-3)
         IF (Q_ROW > Q_THRESH) THEN
            Z_BASE          = M_LOC%ZC(K)
            HAS_ACTIVE_BASE = .TRUE.
         ENDIF
         Q_PRIME = Q_PRIME + Q_ROW * M_LOC%DZ(K)
      ENDDO DOWN_SCAN_LOOP

      ! Continue vertical plume integration into lower Z-stacked mesh across ZMIN seam if open at K=1
      IF (KK_BOT == 1 .AND. M_LOC%ZC(KKG) - M_LOC%ZS < H_PLUME_SCAN_MAX .AND. ALLOCATED(M_LOC%SGS_QPRIME_ZMIN)) THEN
         IF (.NOT.M_LOC%CELL(M_LOC%CELL_INDEX(IIG,JJG,1))%SOLID) THEN
            Q_ZMIN_ROW = 0._EB
            Z_ZMIN_LOC = 1.E6_EB
            IF ((ABS(IOR)==1 .OR. ABS(IOR)==2) .AND. FOUND_OPP_WALL) THEN
               W_SCAN_Q = 0._EB
               DO IS_STEP=0,N_FLUE_STEPS-1
                  II_S = IIG + MERGE(SIGN(IS_STEP, IOR), 0, ABS(IOR)==1)
                  JJ_S = JJG + MERGE(SIGN(IS_STEP, IOR), 0, ABS(IOR)==2)
                  IF (II_S<1 .OR. II_S>M_LOC%IBAR .OR. JJ_S<1 .OR. JJ_S>M_LOC%JBAR) EXIT
                  IF (M_LOC%CELL(M_LOC%CELL_INDEX(II_S,JJ_S,1))%SOLID) EXIT
                  DN_S = MERGE(M_LOC%DX(II_S), M_LOC%DY(JJ_S), ABS(IOR)==1)
                  IF (IS_STEP>0 .AND. W_SCAN_Q >= W_FLUE - 1.E-5_EB) EXIT
                  Q_ZMIN_ROW = Q_ZMIN_ROW + M_LOC%SGS_QPRIME_ZMIN(II_S,JJ_S) * DN_S
                  IF (M_LOC%SGS_QPRIME_ZMIN(II_S,JJ_S) > TWENTY_EPSILON_EB) &
                     Z_ZMIN_LOC = MIN(Z_ZMIN_LOC, M_LOC%SGS_ZBASE_ZMIN(II_S,JJ_S))
                  W_SCAN_Q = W_SCAN_Q + DN_S
               ENDDO
               IF (CROSSED_SEAM .AND. W_SCAN_Q >= 0.45_EB*W_FLUE .AND. W_SCAN_Q < W_FLUE - 1.E-4_EB) THEN
                  Q_ZMIN_ROW = Q_ZMIN_ROW * MIN(2.0_EB, W_FLUE / W_SCAN_Q)
               ENDIF
            ELSE
               DN_S       = MERGE(MIN(MERGE(M_LOC%DX(IIG),M_LOC%DY(JJG),ABS(IOR)==1), 0.10_EB), &
                                  SQRT(M_LOC%DX(IIG)*M_LOC%DY(JJG)), ABS(IOR)<=2)
               Q_ZMIN_ROW = M_LOC%SGS_QPRIME_ZMIN(IIG,JJG) * DN_S
               Z_ZMIN_LOC = M_LOC%SGS_ZBASE_ZMIN(IIG,JJG)
            ENDIF
            IF (Q_ZMIN_ROW > TWENTY_EPSILON_EB) THEN
               Q_PRIME = Q_PRIME + Q_ZMIN_ROW
               IF (Z_ZMIN_LOC < 1.E5_EB) THEN
                  Z_BASE          = MIN(Z_BASE, Z_ZMIN_LOC)
                  HAS_ACTIVE_BASE = .TRUE.
               ENDIF
            ENDIF
         ENDIF
      ENDIF
      DZ_FL = MAX(0._EB, M_LOC%ZC(KKG) - Z_BASE)
   ENDIF ORIENT_SGS_IF

   ! Check for actively flaming orthogonal face sharing this solid corner voxel (energy-conserving corner wrap-around)
   HAS_CORNER_FLAME = .FALSE.
   IF (B2%N_CORNER_EXPOSED >= 2) THEN
      DO K_O=1,4
         IW_O = B2%IW_CORNER_ADJ(K_O)
         IF (IW_O > 0) THEN
            B1_O  => M_LOC%BOUNDARY_PROP1(M_LOC%WALL(IW_O)%B1_INDEX)
            TMP_O = B1_O%TMP_F
            MDOT_O = 0._EB
            IF (ALLOCATED(B1_O%M_DOT_G_PP_ADJUST)) &
               MDOT_O = SUM(MAX(0._EB, B1_O%M_DOT_G_PP_ADJUST(1:N_TRACKED_SPECIES)))
            IF (MDOT_O > 1.E-4_EB .AND. TMP_O > TMPA + 200._EB) THEN
               HAS_CORNER_FLAME = .TRUE.
               EXIT
            ENDIF
         ENDIF
      ENDDO
   ENDIF

   IF ((.NOT.HAS_ACTIVE_BASE .OR. Q_PRIME <= Q_PRIME_MIN) .AND. .NOT.HAS_CORNER_FLAME) CYCLE SGS_WALL_LOOP

   IF (B2%CHI_R_SURF > 0.05_EB) THEN
      CHI_EFF = B2%CHI_R_SURF
   ELSEIF (N_REACTIONS >= 1) THEN
      CHI_EFF = MAX(0.15_EB, MIN(0.50_EB, REACTION(1)%CHI_R))
   ELSE
      CHI_EFF = 0.30_EB
   ENDIF
   EMISS_EFF = MAX(0.05_EB, B1%EMISSIVITY)

   Q_FLAME_PHYS = 0._EB
   IF (HAS_ACTIVE_BASE .AND. Q_PRIME > Q_PRIME_MIN) THEN
      ! Delichatsios / Quintiere wall-flame height and confinement view-factor enhancement
      Z_FLAME = MAX(0.05_EB, C_FLAME_HT_WALL * (Q_PRIME * 0.001_EB)**(2._EB/3._EB))
      Z_RATIO = DZ_FL / Z_FLAME
      IF (Z_RATIO <= 1._EB) THEN
         PHI_Z = 1._EB
      ELSE
         PHI_Z = EXP(-DECAY_PLUME_Z * (Z_RATIO - 1._EB))
      ENDIF
      IF (PHI_Z > 1.E-3_EB) THEN
         IF (IOR == -3) THEN
            F_FLUE = F_FLUE_CEILING
         ELSEIF (IOR == 3) THEN
            F_FLUE = MERGE(F_FLUE_TOP_SLOT, F_FLUE_TOP_OPEN, FOUND_OPP_WALL)
         ELSEIF (FOUND_OPP_WALL .AND. W_FLUE < W_FLUE_MAX_SGS) THEN
            F_FLUE = 1._EB + F_FLUE_CONFINED * (1._EB - W_FLUE / W_FLUE_MAX_SGS)
         ELSE
            F_FLUE = F_FLUE_OPEN
         ENDIF
         RAMP_Q       = MIN(1._EB, (Q_PRIME - Q_PRIME_MIN) / Q_PRIME_RAMP)
         Q_FLAME_PHYS = (Q_FLAME_CONV_BASE + EMISS_EFF * Q_FLAME_RAD_SCALE * CHI_EFF) * F_FLUE * PHI_Z * RAMP_Q
      ENDIF
   ENDIF

   IF (HAS_CORNER_FLAME) THEN
      Q_WRAP_PHYS  = (Q_WRAP_CONV_BASE + EMISS_EFF * Q_WRAP_RAD_SCALE * CHI_EFF) * &
                     MIN(1._EB, L_WRAP_REF / MAX(0.03_EB, DX_CELL))
      Q_FLAME_PHYS = MAX(Q_FLAME_PHYS, Q_WRAP_PHYS)
   ENDIF
   IF (Q_FLAME_PHYS <= TWENTY_EPSILON_EB) CYCLE SGS_WALL_LOOP

   Q_RES_ABS    = MAX(0._EB, B1%Q_RAD_IN - EMISS_EFF * SIGMA * TMPA4) + MAX(0._EB, B1%Q_CON_F)
   Q_SGS_TARGET = ALPHA_SGS * MAX(0._EB, Q_FLAME_PHYS - Q_RES_ABS) * DRY_LOC * PHI_O2 * PHI_SPRAY

   ! Strict gas-cell enthalpy extraction stability cap (energy removed in divg.f90 <= 15% of cell sensible excess)
   Q_GAS_CAP      = SGS_MAX_GAS_FRAC * RHOP_LOC(IIG,JJG,KKG) * CP_GAS_SGS * DX_CELL * &
                    MAX(0._EB, TMP_G_LOC - TMPA) / MAX(DT_BC_IN, TWENTY_EPSILON_EB)
   B2%Q_SGS_FLAME = MIN(Q_SGS_TARGET, Q_GAS_CAP)
ENDDO SGS_WALL_LOOP
!$OMP END PARALLEL DO

END SUBROUTINE UPDATE_SUBGRID_STORAGE_PHYSICS


!> \brief Commit staged SPyro per-face conversion (PHASE=1) and sync EXPOSED total progress post-exchange (PHASE=2)
!> \param PHASE 1 = commit SPYRO_XI_SELF across local meshes before MESH_EXCHANGE(67); 2 = sum EXPOSED SPYRO_XI after exchange

SUBROUTINE FINALIZE_SPYRO_EXPOSED_STEP(PHASE)

INTEGER, INTENT(IN) :: PHASE
INTEGER :: NM,IW,ICF,NW_TOT,ICF_LB,ICF_UB,OD_IDX,B1_IDX,BACK_MSH,BACK_IDX,OD_BACK
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(CFACE_TYPE), POINTER :: CFA
TYPE(SURFACE_TYPE), POINTER :: SF

IF (LEVEL_SET_MODE==1) RETURN

MESH_SPYRO_LOOP: DO NM=LOWER_MESH_INDEX,UPPER_MESH_INDEX
   M => MESHES(NM)
   IF (.NOT.ALLOCATED(M%BOUNDARY_ONE_D) .OR. .NOT.ALLOCATED(M%BOUNDARY_PROP1)) CYCLE MESH_SPYRO_LOOP
   NW_TOT = M%N_EXTERNAL_WALL_CELLS + M%N_INTERNAL_WALL_CELLS

   IF (PHASE == 1) THEN
      IF (ALLOCATED(M%WALL) .AND. NW_TOT > 0) THEN
         !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(IW,WC,OD_IDX) IF(NW_TOT >= 256)
         DO IW=1,NW_TOT
            WC => M%WALL(IW)
            IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. WC%BOUNDARY_TYPE==OPEN_BOUNDARY .OR. &
                WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE
            OD_IDX = WC%OD_INDEX
            IF (OD_IDX > 0 .AND. SURFACE(WC%SURF_INDEX)%N_QDOTPP_REF > 0) THEN
               M%BOUNDARY_ONE_D(OD_IDX)%SPYRO_XI_SELF = M%BOUNDARY_ONE_D(OD_IDX)%SPYRO_XI_NEXT
            ENDIF
         ENDDO
         !$OMP END PARALLEL DO
      ENDIF
      IF (ALLOCATED(M%CFACE) .AND. M%N_INTERNAL_CFACE_CELLS > 0) THEN
         ICF_LB = M%INTERNAL_CFACE_CELLS_LB + 1
         ICF_UB = M%INTERNAL_CFACE_CELLS_LB + M%N_INTERNAL_CFACE_CELLS
         !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(ICF,CFA,OD_IDX) IF(M%N_INTERNAL_CFACE_CELLS >= 256)
         DO ICF=ICF_LB,ICF_UB
            CFA => M%CFACE(ICF)
            IF (CFA%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE
            OD_IDX = CFA%OD_INDEX
            IF (OD_IDX > 0 .AND. SURFACE(CFA%SURF_INDEX)%N_QDOTPP_REF > 0) THEN
               M%BOUNDARY_ONE_D(OD_IDX)%SPYRO_XI_SELF = M%BOUNDARY_ONE_D(OD_IDX)%SPYRO_XI_NEXT
            ENDIF
         ENDDO
         !$OMP END PARALLEL DO
      ENDIF
   ELSEIF (PHASE == 2) THEN
      IF (ALLOCATED(M%WALL) .AND. NW_TOT > 0) THEN
         !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(IW,WC,SF,OD_IDX,B1_IDX,BACK_MSH,BACK_IDX,OD_BACK) IF(NW_TOT >= 256)
         DO IW=1,NW_TOT
            WC => M%WALL(IW)
            IF (WC%BOUNDARY_TYPE==NULL_BOUNDARY .OR. WC%BOUNDARY_TYPE==OPEN_BOUNDARY .OR. &
                WC%BOUNDARY_TYPE==INTERPOLATED_BOUNDARY) CYCLE
            SF => SURFACE(WC%SURF_INDEX)
            OD_IDX = WC%OD_INDEX
            IF (SF%N_QDOTPP_REF > 0 .AND. SF%BACKING == EXPOSED .AND. OD_IDX > 0) THEN
               BACK_IDX = M%BOUNDARY_ONE_D(OD_IDX)%BACK_INDEX
               IF (BACK_IDX > 0) THEN
                  BACK_MSH = M%BOUNDARY_ONE_D(OD_IDX)%BACK_MESH
                  B1_IDX   = WC%B1_INDEX
                  IF (BACK_MSH >= 1 .AND. BACK_MSH <= NMESHES) THEN
                     IF (ALLOCATED(MESHES(BACK_MSH)%WALL) .AND. ALLOCATED(MESHES(BACK_MSH)%BOUNDARY_ONE_D)) THEN
                        IF (BACK_IDX >= LBOUND(MESHES(BACK_MSH)%WALL,1) .AND. &
                            BACK_IDX <= UBOUND(MESHES(BACK_MSH)%WALL,1)) THEN
                           OD_BACK = MESHES(BACK_MSH)%WALL(BACK_IDX)%OD_INDEX
                           IF (OD_BACK > 0 .AND. OD_BACK <= SIZE(MESHES(BACK_MSH)%BOUNDARY_ONE_D)) THEN
                              M%BOUNDARY_PROP1(B1_IDX)%SPYRO_XI = MIN(1._EB, &
                                 MAX(0._EB, M%BOUNDARY_ONE_D(OD_IDX)%SPYRO_XI_SELF) + &
                                 MAX(0._EB, MESHES(BACK_MSH)%BOUNDARY_ONE_D(OD_BACK)%SPYRO_XI_SELF))
                           ENDIF
                        ENDIF
                     ENDIF
                  ENDIF
               ENDIF
            ENDIF
         ENDDO
         !$OMP END PARALLEL DO
      ENDIF
      IF (ALLOCATED(M%CFACE) .AND. M%N_INTERNAL_CFACE_CELLS > 0) THEN
         ICF_LB = M%INTERNAL_CFACE_CELLS_LB + 1
         ICF_UB = M%INTERNAL_CFACE_CELLS_LB + M%N_INTERNAL_CFACE_CELLS
         !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(ICF,CFA,SF,OD_IDX,B1_IDX,BACK_MSH,BACK_IDX,OD_BACK) &
         !$OMP& IF(M%N_INTERNAL_CFACE_CELLS >= 256)
         DO ICF=ICF_LB,ICF_UB
            CFA => M%CFACE(ICF)
            IF (CFA%BOUNDARY_TYPE==NULL_BOUNDARY) CYCLE
            SF => SURFACE(CFA%SURF_INDEX)
            OD_IDX = CFA%OD_INDEX
            IF (SF%N_QDOTPP_REF > 0 .AND. SF%BACKING == EXPOSED .AND. OD_IDX > 0) THEN
               BACK_IDX = M%BOUNDARY_ONE_D(OD_IDX)%BACK_INDEX
               IF (BACK_IDX > 0) THEN
                  BACK_MSH = M%BOUNDARY_ONE_D(OD_IDX)%BACK_MESH
                  B1_IDX   = CFA%B1_INDEX
                  IF (BACK_MSH >= 1 .AND. BACK_MSH <= NMESHES) THEN
                     IF (ALLOCATED(MESHES(BACK_MSH)%CFACE) .AND. ALLOCATED(MESHES(BACK_MSH)%BOUNDARY_ONE_D)) THEN
                        IF (BACK_IDX >= LBOUND(MESHES(BACK_MSH)%CFACE,1) .AND. &
                            BACK_IDX <= UBOUND(MESHES(BACK_MSH)%CFACE,1)) THEN
                           OD_BACK = MESHES(BACK_MSH)%CFACE(BACK_IDX)%OD_INDEX
                           IF (OD_BACK > 0 .AND. OD_BACK <= SIZE(MESHES(BACK_MSH)%BOUNDARY_ONE_D)) THEN
                              M%BOUNDARY_PROP1(B1_IDX)%SPYRO_XI = MIN(1._EB, &
                                 MAX(0._EB, M%BOUNDARY_ONE_D(OD_IDX)%SPYRO_XI_SELF) + &
                                 MAX(0._EB, MESHES(BACK_MSH)%BOUNDARY_ONE_D(OD_BACK)%SPYRO_XI_SELF))
                           ENDIF
                        ENDIF
                     ENDIF
                  ENDIF
               ENDIF
            ENDIF
         ENDDO
         !$OMP END PARALLEL DO
      ENDIF
   ENDIF
ENDDO MESH_SPYRO_LOOP

END SUBROUTINE FINALIZE_SPYRO_EXPOSED_STEP

END MODULE STORAGE_SGS_ROUTINES
