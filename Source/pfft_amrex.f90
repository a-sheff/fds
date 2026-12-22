!> \brief Distributed FFT Poisson solver using AMReX (PFFT)
!> \details Automatically groups compatible contiguous rectangular multi-mesh domains
!>          (uniform or 1-axis stretched) into persistent AMReX distributed FFT solvers
!>          with zero-copy FDS rank alignment, exact inhomogeneous BC lifting, and
!>          fallback to per-mesh Crayfishpak FFT for non-rectangular/cylindrical/2-axis-stretched meshes.

MODULE PFFT_AMREX

USE PRECISION_PARAMETERS
USE ISO_C_BINDING
USE GLOBAL_CONSTANTS
USE MESH_VARIABLES
USE MPI_F08
USE PRES, ONLY: PRESSURE_SOLVER_FFT
USE COMP_FUNCTIONS, ONLY: CURRENT_TIME
USE TRAN, ONLY: TRANS

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

PUBLIC PFFT_SOLVER_SETUP, PRESSURE_SOLVER_PFFT, PFFT_SOLVER_FINALIZE

INTEGER, PARAMETER :: PFFT_BC_PERIODIC  = 0
INTEGER, PARAMETER :: PFFT_BC_DIRICHLET = 1
INTEGER, PARAMETER :: PFFT_BC_NEUMANN   = 2

TYPE PFFT_LOCAL_MESH_TYPE
   INTEGER :: NM = 0
   INTEGER :: BOX_ID = 0              !< 0-based box index inside group's AMReX BoxArray
   INTEGER :: DIM_C(3) = 0            !< (NC1, NC2, NC3) canonical cell dims
   INTEGER :: FACE_MODE(6) = -1       !< -1=internal, 0=periodic, 1=Dirichlet, 2=Neumann on FDS faces (-X,+X,-Y,+Y,-Z,+Z)
   INTEGER :: RHS_OFF = 0             !< 1-based start offset in group RHS_PACKED
   INTEGER :: SOL_OFF = 0             !< 1-based start offset in group SOLN_PACKED
   REAL(EB), ALLOCATABLE :: R_LOC(:,:,:) !< Persistent local RHS scratch buffer
END TYPE PFFT_LOCAL_MESH_TYPE

TYPE PFFT_GROUP_TYPE
   INTEGER :: HANDLE = -1             !< C++ bridge handle (>=0 on participating ranks)
   LOGICAL :: IN_GROUP = .FALSE.
   TYPE(MPI_COMM) :: COMM = MPI_COMM_NULL
   INTEGER :: IPS = 0                 !< 0=uniform, 1=stretch X, 2=stretch Y, 3=stretch Z
   INTEGER :: PERM = 0                !< 0=(X,Y,Z), 1=(Y,Z,X), 2=(X,Z,Y)
   INTEGER :: N_XYZ_G(3) = 0          !< Global cell counts in FDS (X,Y,Z)
   INTEGER :: N_CANON_G(3) = 0        !< Global cell counts in canonical (C1,C2,C3)
   INTEGER :: FDS_BC(6) = PFFT_BC_NEUMANN
   LOGICAL :: IS_SINGULAR = .FALSE.
   INTEGER :: N_LOCAL = 0
   TYPE(PFFT_LOCAL_MESH_TYPE), ALLOCATABLE :: LOCAL(:)
   INTEGER(C_INT), ALLOCATABLE :: LOCAL_BOX_IDS(:)
   INTEGER(C_INT), ALLOCATABLE :: LOCAL_DIMS(:,:)
   REAL(C_DOUBLE), ALLOCATABLE :: RHS_PACKED(:)
   REAL(C_DOUBLE), ALLOCATABLE :: SOLN_PACKED(:)
END TYPE PFFT_GROUP_TYPE

LOGICAL :: PFFT_INITIALIZED = .FALSE.

#ifdef WITH_AMREX_PFFT
INTEGER :: N_PFFT_GROUPS = 0
TYPE(PFFT_GROUP_TYPE), ALLOCATABLE, TARGET :: PFFT_GROUPS(:)
INTEGER, ALLOCATABLE :: MESH_PFFT_GROUP(:)

INTERFACE
   SUBROUTINE FDS_PFFT_INIT_RUNTIME(F_COMM) BIND(C, NAME='fds_pfft_init_runtime')
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: F_COMM
   END SUBROUTINE FDS_PFFT_INIT_RUNTIME

   SUBROUTINE FDS_PFFT_FINALIZE_RUNTIME() BIND(C, NAME='fds_pfft_finalize_runtime')
   END SUBROUTINE FDS_PFFT_FINALIZE_RUNTIME

   FUNCTION FDS_PFFT_CREATE_GROUP(F_GROUP_COMM, N_CELLS_G, PHYS_LO, PHYS_HI, BC_LO, BC_HI, &
                                  N_BOXES, BOX_LO, BOX_HI, BOX_RANK, IS_STRETCHED, DZ_GLOBAL) &
                                  RESULT(HANDLE) BIND(C, NAME='fds_pfft_create_group')
      IMPORT :: C_INT, C_DOUBLE
      INTEGER(C_INT), VALUE :: F_GROUP_COMM, N_BOXES, IS_STRETCHED
      INTEGER(C_INT), INTENT(IN) :: N_CELLS_G(3), BC_LO(3), BC_HI(3)
      REAL(C_DOUBLE), INTENT(IN) :: PHYS_LO(3), PHYS_HI(3)
      INTEGER(C_INT), INTENT(IN) :: BOX_LO(3, N_BOXES), BOX_HI(3, N_BOXES), BOX_RANK(N_BOXES)
      REAL(C_DOUBLE), INTENT(IN) :: DZ_GLOBAL(*)
      INTEGER(C_INT) :: HANDLE
   END FUNCTION FDS_PFFT_CREATE_GROUP

   SUBROUTINE FDS_PFFT_SOLVE_GROUP(GROUP_ID, N_LOCAL, LOCAL_BOX_IDS, LOCAL_DIMS, RHS_PACKED, SOLN_PACKED) &
              BIND(C, NAME='fds_pfft_solve_group')
      IMPORT :: C_INT, C_DOUBLE
      INTEGER(C_INT), VALUE :: GROUP_ID, N_LOCAL
      INTEGER(C_INT), INTENT(IN) :: LOCAL_BOX_IDS(N_LOCAL), LOCAL_DIMS(3, N_LOCAL)
      REAL(C_DOUBLE), INTENT(IN) :: RHS_PACKED(*)
      REAL(C_DOUBLE), INTENT(INOUT) :: SOLN_PACKED(*)
   END SUBROUTINE FDS_PFFT_SOLVE_GROUP

   FUNCTION FDS_PFFT_GET_GROUP_MODE(GROUP_ID) RESULT(MODE) BIND(C, NAME='fds_pfft_get_group_mode')
      IMPORT :: C_INT
      INTEGER(C_INT), VALUE :: GROUP_ID
      INTEGER(C_INT) :: MODE
   END FUNCTION FDS_PFFT_GET_GROUP_MODE
END INTERFACE
#endif

CONTAINS


SUBROUTINE PFFT_SOLVER_SETUP

#ifdef WITH_AMREX_PFFT
INTEGER :: NM, NM2, I, COMP_ID, N_COMP, IG, N_MEM, N_GRPS, IERR
INTEGER :: IPS_ALL(NMESHES), COMP_OF(NMESHES), STACK(NMESHES)
INTEGER :: MEM_LIST(NMESHES), Q_HEAD, Q_TAIL, CUR
INTEGER :: LO_XYZ(3, NMESHES), HI_XYZ(3, NMESHES), N_XYZ_G(3), N_STR
REAL(EB) :: XMIN_G, XMAX_G, YMIN_G, YMAX_G, ZMIN_G, ZMAX_G
REAL(EB), ALLOCATABLE :: DZ_G(:)
LOGICAL :: ELIG(NMESHES), OK_RECT
TYPE(MESH_TYPE), POINTER :: M
TYPE(PFFT_GROUP_TYPE), ALLOCATABLE :: TMP_GROUPS(:)
INTEGER :: N_TOT_PFFT_MESHES

IF (PFFT_INITIALIZED) RETURN
IF (SOLID_PHASE_ONLY .OR. FREEZE_VELOCITY) RETURN

CALL FDS_PFFT_INIT_RUNTIME(INT(MPI_COMM_WORLD%MPI_VAL, C_INT))

IF (ALLOCATED(MESH_PFFT_GROUP)) DEALLOCATE(MESH_PFFT_GROUP)
ALLOCATE(MESH_PFFT_GROUP(NMESHES))
MESH_PFFT_GROUP = 0

! Determine per-mesh stretching code IPS identically on all ranks from TRANS(NM)%NOC
ELIG = .FALSE.
IPS_ALL = 0
DO NM = 1, NMESHES
   M => MESHES(NM)
   IF (TRANS(NM)%NOC(1)==0 .AND. TRANS(NM)%NOC(2)==0 .AND. TRANS(NM)%NOC(3)==0) IPS_ALL(NM) = 0
   IF (TRANS(NM)%NOC(1)/=0 .AND. TRANS(NM)%NOC(2)==0 .AND. TRANS(NM)%NOC(3)==0) IPS_ALL(NM) = 1
   IF (TRANS(NM)%NOC(1)==0 .AND. TRANS(NM)%NOC(2)/=0 .AND. TRANS(NM)%NOC(3)==0) IPS_ALL(NM) = 2
   IF (TRANS(NM)%NOC(1)==0 .AND. TRANS(NM)%NOC(2)==0 .AND. TRANS(NM)%NOC(3)/=0) IPS_ALL(NM) = 3
   IF (TRANS(NM)%NOC(1)/=0 .AND. TRANS(NM)%NOC(2)/=0 .AND. TRANS(NM)%NOC(3)==0) IPS_ALL(NM) = 4
   IF (TRANS(NM)%NOC(1)/=0 .AND. TRANS(NM)%NOC(2)==0 .AND. TRANS(NM)%NOC(3)/=0) IPS_ALL(NM) = 5
   IF (TRANS(NM)%NOC(1)==0 .AND. TRANS(NM)%NOC(2)/=0 .AND. TRANS(NM)%NOC(3)/=0) IPS_ALL(NM) = 6
   IF (TRANS(NM)%NOC(1)/=0 .AND. TRANS(NM)%NOC(2)/=0 .AND. TRANS(NM)%NOC(3)/=0) IPS_ALL(NM) = 7

   IF (CYLINDRICAL) CYCLE
   IF (IPS_ALL(NM) > 3) CYCLE
   IF (IPS_ALL(NM) > 0) THEN
      IF (FISHPAK_BC(IPS_ALL(NM)) == FISHPAK_BC_PERIODIC) CYCLE
   ENDIF
   IF (M%IBAR < 1 .OR. M%JBAR < 1 .OR. M%KBAR < 1) CYCLE
   ELIG(NM) = .TRUE.
ENDDO

! Find connected components of compatible face-abutting eligible meshes
COMP_OF = 0
N_COMP = 0
DO NM = 1, NMESHES
   IF (.NOT. ELIG(NM) .OR. COMP_OF(NM) /= 0) CYCLE
   N_COMP = N_COMP + 1
   COMP_OF(NM) = N_COMP
   Q_HEAD = 1
   Q_TAIL = 1
   STACK(1) = NM
   DO WHILE (Q_HEAD <= Q_TAIL)
      CUR = STACK(Q_HEAD)
      Q_HEAD = Q_HEAD + 1
      DO NM2 = 1, NMESHES
         IF (.NOT. ELIG(NM2) .OR. COMP_OF(NM2) /= 0) CYCLE
         IF (MESHES_PFFT_COMPATIBLE(CUR, NM2, IPS_ALL(CUR), IPS_ALL(NM2))) THEN
            COMP_OF(NM2) = N_COMP
            Q_TAIL = Q_TAIL + 1
            STACK(Q_TAIL) = NM2
         ENDIF
      ENDDO
   ENDDO
ENDDO

ALLOCATE(TMP_GROUPS(MAX(1, N_COMP)))
N_GRPS = 0
N_TOT_PFFT_MESHES = 0

DO COMP_ID = 1, N_COMP
   N_MEM = 0
   DO NM = 1, NMESHES
      IF (COMP_OF(NM) == COMP_ID) THEN
         N_MEM = N_MEM + 1
         MEM_LIST(N_MEM) = NM
      ENDIF
   ENDDO
   IF (N_MEM == 0) CYCLE

   CALL VALIDATE_RECTANGULAR_GROUP(N_MEM, MEM_LIST(1:N_MEM), IPS_ALL(MEM_LIST(1)), &
                                   OK_RECT, N_XYZ_G, LO_XYZ(:,1:N_MEM), HI_XYZ(:,1:N_MEM), &
                                   XMIN_G, XMAX_G, YMIN_G, YMAX_G, ZMIN_G, ZMAX_G, DZ_G)
   IF (.NOT. OK_RECT) THEN
      IF (ALLOCATED(DZ_G)) DEALLOCATE(DZ_G)
      CYCLE
   ENDIF

   ! Verify 2D/3D PoissonHybrid constraint if stretched
   IF (IPS_ALL(MEM_LIST(1)) > 0) THEN
      N_STR = N_XYZ_G(IPS_ALL(MEM_LIST(1)))
      IF (N_STR <= 1) THEN
         IF (ALLOCATED(DZ_G)) DEALLOCATE(DZ_G)
         CYCLE
      ENDIF
   ENDIF

   N_GRPS = N_GRPS + 1
   CALL INIT_PFFT_GROUP(TMP_GROUPS(N_GRPS), N_GRPS, N_MEM, MEM_LIST(1:N_MEM), IPS_ALL(MEM_LIST(1)), &
                        N_XYZ_G, LO_XYZ(:,1:N_MEM), HI_XYZ(:,1:N_MEM), &
                        XMIN_G, XMAX_G, YMIN_G, YMAX_G, ZMIN_G, ZMAX_G, DZ_G)
   DO I = 1, N_MEM
      MESH_PFFT_GROUP(MEM_LIST(I)) = N_GRPS
   ENDDO
   N_TOT_PFFT_MESHES = N_TOT_PFFT_MESHES + N_MEM
   IF (ALLOCATED(DZ_G)) DEALLOCATE(DZ_G)
ENDDO

IF (N_MPI_PROCESSES > 1) THEN
   CALL MPI_ALLREDUCE(MPI_IN_PLACE, ITERATE_PRESSURE, 1, MPI_LOGICAL, MPI_LOR, MPI_COMM_WORLD, IERR)
ENDIF

N_PFFT_GROUPS = N_GRPS
IF (N_PFFT_GROUPS > 0) THEN
   ALLOCATE(PFFT_GROUPS(N_PFFT_GROUPS))
   DO IG = 1, N_PFFT_GROUPS
      PFFT_GROUPS(IG) = TMP_GROUPS(IG)
   ENDDO
ENDIF
DEALLOCATE(TMP_GROUPS)

PFFT_INITIALIZED = .TRUE.

IF (MY_RANK == 0) THEN
   WRITE(LU_ERR,'(A,I0,A,I0,A,I0,A)') ' AMReX PFFT Solver initialized: ', N_PFFT_GROUPS, &
      ' rectangular group(s), ', N_TOT_PFFT_MESHES, '/', NMESHES, ' mesh(es) covered.'
   IF (N_TOT_PFFT_MESHES < NMESHES) THEN
      WRITE(LU_ERR,'(A,I0,A)') ' AMReX PFFT Solver: ', NMESHES - N_TOT_PFFT_MESHES, &
         ' mesh(es) using per-mesh FFT fallback.'
   ENDIF
ENDIF
#else
IF (MY_RANK == 0) THEN
   WRITE(LU_ERR,'(A)') ' WARNING: SOLVER=PFFT requested but FDS was built without WITH_AMREX_PFFT; using FFT fallback.'
ENDIF
PFFT_INITIALIZED = .TRUE.
#endif

END SUBROUTINE PFFT_SOLVER_SETUP


#ifdef WITH_AMREX_PFFT
LOGICAL FUNCTION MESHES_PFFT_COMPATIBLE(NM1, NM2, IPS1, IPS2) RESULT(COMPAT)

INTEGER, INTENT(IN) :: NM1, NM2, IPS1, IPS2
TYPE(MESH_TYPE), POINTER :: M1, M2
REAL(EB) :: TOLX, TOLY, TOLZ
LOGICAL :: TOUCH_X, TOUCH_Y, TOUCH_Z, OVLP_X, OVLP_Y, OVLP_Z

COMPAT = .FALSE.
IF (IPS1 /= IPS2) RETURN
M1 => MESHES(NM1)
M2 => MESHES(NM2)

! Uniform axes must match cell spacing
IF (IPS1 /= 1) THEN
   IF (ABS(M1%DXI - M2%DXI) > 1.E-5_EB * MAX(M1%DXI, M2%DXI)) RETURN
ENDIF
IF (IPS1 /= 2) THEN
   IF (ABS(M1%DETA - M2%DETA) > 1.E-5_EB * MAX(M1%DETA, M2%DETA)) RETURN
ENDIF
IF (IPS1 /= 3) THEN
   IF (ABS(M1%DZETA - M2%DZETA) > 1.E-5_EB * MAX(M1%DZETA, M2%DZETA)) RETURN
ENDIF

TOLX = 1.E-4_EB * MIN(M1%DXI, M2%DXI)
TOLY = 1.E-4_EB * MIN(M1%DETA, M2%DETA)
TOLZ = 1.E-4_EB * MIN(M1%DZETA, M2%DZETA)

TOUCH_X = (ABS(M1%XF - M2%XS) <= TOLX) .OR. (ABS(M2%XF - M1%XS) <= TOLX)
TOUCH_Y = (ABS(M1%YF - M2%YS) <= TOLY) .OR. (ABS(M2%YF - M1%YS) <= TOLY)
TOUCH_Z = (ABS(M1%ZF - M2%ZS) <= TOLZ) .OR. (ABS(M2%ZF - M1%ZS) <= TOLZ)

OVLP_X = (MIN(M1%XF, M2%XF) - MAX(M1%XS, M2%XS)) > TOLX
OVLP_Y = (MIN(M1%YF, M2%YF) - MAX(M1%YS, M2%YS)) > TOLY
OVLP_Z = (MIN(M1%ZF, M2%ZF) - MAX(M1%ZS, M2%ZS)) > TOLZ

! Must share a positive-area face
IF ((TOUCH_X .AND. OVLP_Y .AND. OVLP_Z) .OR. &
    (TOUCH_Y .AND. OVLP_X .AND. OVLP_Z) .OR. &
    (TOUCH_Z .AND. OVLP_X .AND. OVLP_Y)) THEN
   COMPAT = .TRUE.
ENDIF

END FUNCTION MESHES_PFFT_COMPATIBLE


SUBROUTINE VALIDATE_RECTANGULAR_GROUP(N_MEM, MEM_LIST, IPS_G, OK_RECT, N_XYZ_G, LO_XYZ, HI_XYZ, &
                                      XMIN_G, XMAX_G, YMIN_G, YMAX_G, ZMIN_G, ZMAX_G, DZ_G)

INTEGER, INTENT(IN) :: N_MEM, MEM_LIST(N_MEM), IPS_G
LOGICAL, INTENT(OUT) :: OK_RECT
INTEGER, INTENT(OUT) :: N_XYZ_G(3), LO_XYZ(3, N_MEM), HI_XYZ(3, N_MEM)
REAL(EB), INTENT(OUT) :: XMIN_G, XMAX_G, YMIN_G, YMAX_G, ZMIN_G, ZMAX_G
REAL(EB), ALLOCATABLE, INTENT(OUT) :: DZ_G(:)

INTEGER :: I, J, NM, N_NODES_MAX, N_UNIQ, IDX_LO, IDX_HI, K
INTEGER(8) :: VOL_SUM, VOL_RECT
REAL(EB) :: DX_U, DY_U, DZ_U, TOL, V_LO, V_HI, X_LO, X_HI
REAL(EB), ALLOCATABLE :: ALL_NODES(:), UNIQ_NODES(:)
TYPE(MESH_TYPE), POINTER :: M

OK_RECT = .FALSE.
XMIN_G = HUGE_EB ; XMAX_G = -HUGE_EB
YMIN_G = HUGE_EB ; YMAX_G = -HUGE_EB
ZMIN_G = HUGE_EB ; ZMAX_G = -HUGE_EB

DO I = 1, N_MEM
   M => MESHES(MEM_LIST(I))
   XMIN_G = MIN(XMIN_G, M%XS) ; XMAX_G = MAX(XMAX_G, M%XF)
   YMIN_G = MIN(YMIN_G, M%YS) ; YMAX_G = MAX(YMAX_G, M%YF)
   ZMIN_G = MIN(ZMIN_G, M%ZS) ; ZMAX_G = MAX(ZMAX_G, M%ZF)
ENDDO

M => MESHES(MEM_LIST(1))
DX_U = M%DXI
DY_U = M%DETA
DZ_U = M%DZETA

! Compute uniform axis global dimensions and mesh boxes
IF (IPS_G /= 1) THEN
   N_XYZ_G(1) = NINT((XMAX_G - XMIN_G) / DX_U)
   IF (ABS(REAL(N_XYZ_G(1), EB)*DX_U - (XMAX_G - XMIN_G)) > 1.E-4_EB*DX_U) RETURN
   DO I = 1, N_MEM
      M => MESHES(MEM_LIST(I))
      LO_XYZ(1, I) = NINT((M%XS - XMIN_G) / DX_U)
      IF (ABS(XMIN_G + REAL(LO_XYZ(1, I), EB)*DX_U - M%XS) > 1.E-4_EB*DX_U) RETURN
      HI_XYZ(1, I) = LO_XYZ(1, I) + M%IBAR - 1
   ENDDO
ENDIF

IF (IPS_G /= 2) THEN
   N_XYZ_G(2) = NINT((YMAX_G - YMIN_G) / DY_U)
   IF (ABS(REAL(N_XYZ_G(2), EB)*DY_U - (YMAX_G - YMIN_G)) > 1.E-4_EB*DY_U) RETURN
   DO I = 1, N_MEM
      M => MESHES(MEM_LIST(I))
      LO_XYZ(2, I) = NINT((M%YS - YMIN_G) / DY_U)
      IF (ABS(YMIN_G + REAL(LO_XYZ(2, I), EB)*DY_U - M%YS) > 1.E-4_EB*DY_U) RETURN
      HI_XYZ(2, I) = LO_XYZ(2, I) + M%JBAR - 1
   ENDDO
ENDIF

IF (IPS_G /= 3) THEN
   N_XYZ_G(3) = NINT((ZMAX_G - ZMIN_G) / DZ_U)
   IF (ABS(REAL(N_XYZ_G(3), EB)*DZ_U - (ZMAX_G - ZMIN_G)) > 1.E-4_EB*DZ_U) RETURN
   DO I = 1, N_MEM
      M => MESHES(MEM_LIST(I))
      LO_XYZ(3, I) = NINT((M%ZS - ZMIN_G) / DZ_U)
      IF (ABS(ZMIN_G + REAL(LO_XYZ(3, I), EB)*DZ_U - M%ZS) > 1.E-4_EB*DZ_U) RETURN
      HI_XYZ(3, I) = LO_XYZ(3, I) + M%KBAR - 1
   ENDDO
ENDIF

! For stretched axis (IPS_G in 1..3), merge cell-face coordinates across all group meshes
IF (IPS_G >= 1 .AND. IPS_G <= 3) THEN
   N_NODES_MAX = 0
   TOL = HUGE_EB
   DO I = 1, N_MEM
      M => MESHES(MEM_LIST(I))
      SELECT CASE (IPS_G)
         CASE (1)
            N_NODES_MAX = N_NODES_MAX + M%IBAR + 1
            TOL = MIN(TOL, MINVAL(M%DX(1:M%IBAR)))
         CASE (2)
            N_NODES_MAX = N_NODES_MAX + M%JBAR + 1
            TOL = MIN(TOL, MINVAL(M%DY(1:M%JBAR)))
         CASE (3)
            N_NODES_MAX = N_NODES_MAX + M%KBAR + 1
            TOL = MIN(TOL, MINVAL(M%DZ(1:M%KBAR)))
      END SELECT
   ENDDO
   TOL = 1.E-4_EB * TOL

   ALLOCATE(ALL_NODES(N_NODES_MAX))
   K = 0
   DO I = 1, N_MEM
      M => MESHES(MEM_LIST(I))
      SELECT CASE (IPS_G)
         CASE (1)
            ALL_NODES(K+1:K+M%IBAR+1) = M%X(0:M%IBAR)
            K = K + M%IBAR + 1
         CASE (2)
            ALL_NODES(K+1:K+M%JBAR+1) = M%Y(0:M%JBAR)
            K = K + M%JBAR + 1
         CASE (3)
            ALL_NODES(K+1:K+M%KBAR+1) = M%Z(0:M%KBAR)
            K = K + M%KBAR + 1
      END SELECT
   ENDDO

   ! Sort ALL_NODES(1:K) via simple insertion/shell sort (K is typically < 5000)
   CALL SORT_REAL_1D(ALL_NODES, K)

   ALLOCATE(UNIQ_NODES(K))
   N_UNIQ = 1
   UNIQ_NODES(1) = ALL_NODES(1)
   DO I = 2, K
      IF (ALL_NODES(I) - UNIQ_NODES(N_UNIQ) > TOL) THEN
         N_UNIQ = N_UNIQ + 1
         UNIQ_NODES(N_UNIQ) = ALL_NODES(I)
      ENDIF
   ENDDO
   DEALLOCATE(ALL_NODES)

   IF (N_UNIQ < 2) THEN
      DEALLOCATE(UNIQ_NODES)
      RETURN
   ENDIF
   N_XYZ_G(IPS_G) = N_UNIQ - 1
   ALLOCATE(DZ_G(N_XYZ_G(IPS_G)))
   DO I = 1, N_XYZ_G(IPS_G)
      DZ_G(I) = UNIQ_NODES(I+1) - UNIQ_NODES(I)
   ENDDO

   ! Verify every mesh's stretched grid points match UNIQ_NODES consecutively
   DO I = 1, N_MEM
      M => MESHES(MEM_LIST(I))
      SELECT CASE (IPS_G)
         CASE (1) ; X_LO = M%XS ; X_HI = M%XF ; NM = M%IBAR
         CASE (2) ; X_LO = M%YS ; X_HI = M%YF ; NM = M%JBAR
         CASE (3) ; X_LO = M%ZS ; X_HI = M%ZF ; NM = M%KBAR
      END SELECT
      IDX_LO = -1
      IDX_HI = -1
      DO J = 1, N_UNIQ
         IF (ABS(UNIQ_NODES(J) - X_LO) <= TOL) IDX_LO = J - 1
         IF (ABS(UNIQ_NODES(J) - X_HI) <= TOL) IDX_HI = J - 1
      ENDDO
      IF (IDX_LO < 0 .OR. IDX_HI < 0 .OR. (IDX_HI - IDX_LO) /= NM) THEN
         DEALLOCATE(UNIQ_NODES, DZ_G)
         RETURN
      ENDIF
      ! Check every interior face matches UNIQ_NODES
      DO J = 0, NM
         SELECT CASE (IPS_G)
            CASE (1) ; V_LO = M%X(J)
            CASE (2) ; V_LO = M%Y(J)
            CASE (3) ; V_LO = M%Z(J)
         END SELECT
         V_HI = UNIQ_NODES(IDX_LO + J + 1)
         IF (ABS(V_LO - V_HI) > TOL) THEN
            DEALLOCATE(UNIQ_NODES, DZ_G)
            RETURN
         ENDIF
      ENDDO
      LO_XYZ(IPS_G, I) = IDX_LO
      HI_XYZ(IPS_G, I) = IDX_HI - 1
   ENDDO
   DEALLOCATE(UNIQ_NODES)
ELSE
   ALLOCATE(DZ_G(1))
   DZ_G(1) = 1._EB
ENDIF

! Verify exact zero-overlap, zero-hole rectangular tiling
VOL_SUM = 0_8
DO I = 1, N_MEM
   IF (ANY(LO_XYZ(:, I) < 0) .OR. ANY(HI_XYZ(:, I) >= N_XYZ_G(:))) THEN
      IF (ALLOCATED(DZ_G)) DEALLOCATE(DZ_G)
      RETURN
   ENDIF
   VOL_SUM = VOL_SUM + INT(HI_XYZ(1,I)-LO_XYZ(1,I)+1, 8) * &
                       INT(HI_XYZ(2,I)-LO_XYZ(2,I)+1, 8) * &
                       INT(HI_XYZ(3,I)-LO_XYZ(3,I)+1, 8)
   DO J = I + 1, N_MEM
      IF (LO_XYZ(1,I) <= HI_XYZ(1,J) .AND. HI_XYZ(1,I) >= LO_XYZ(1,J) .AND. &
          LO_XYZ(2,I) <= HI_XYZ(2,J) .AND. HI_XYZ(2,I) >= LO_XYZ(2,J) .AND. &
          LO_XYZ(3,I) <= HI_XYZ(3,J) .AND. HI_XYZ(3,I) >= LO_XYZ(3,J)) THEN
         IF (ALLOCATED(DZ_G)) DEALLOCATE(DZ_G)
         RETURN
      ENDIF
   ENDDO
ENDDO

VOL_RECT = INT(N_XYZ_G(1), 8) * INT(N_XYZ_G(2), 8) * INT(N_XYZ_G(3), 8)
IF (VOL_SUM /= VOL_RECT) THEN
   IF (ALLOCATED(DZ_G)) DEALLOCATE(DZ_G)
   RETURN
ENDIF

OK_RECT = .TRUE.

END SUBROUTINE VALIDATE_RECTANGULAR_GROUP


SUBROUTINE SORT_REAL_1D(A, N)

INTEGER, INTENT(IN) :: N
REAL(EB), INTENT(INOUT) :: A(N)
INTEGER :: GAP, I, J
REAL(EB) :: TMP

GAP = N / 2
DO WHILE (GAP > 0)
   DO I = GAP + 1, N
      TMP = A(I)
      J = I
      DO WHILE (J > GAP)
         IF (A(J - GAP) <= TMP) EXIT
         A(J) = A(J - GAP)
         J = J - GAP
      ENDDO
      A(J) = TMP
   ENDDO
   GAP = GAP / 2
ENDDO

END SUBROUTINE SORT_REAL_1D


SUBROUTINE INIT_PFFT_GROUP(GRP, GRP_ID, N_MEM, MEM_LIST, IPS_G, N_XYZ_G, LO_XYZ, HI_XYZ, &
                           XMIN_G, XMAX_G, YMIN_G, YMAX_G, ZMIN_G, ZMAX_G, DZ_G)

TYPE(PFFT_GROUP_TYPE), INTENT(INOUT) :: GRP
INTEGER, INTENT(IN) :: GRP_ID, N_MEM, MEM_LIST(N_MEM), IPS_G, N_XYZ_G(3), LO_XYZ(3, N_MEM), HI_XYZ(3, N_MEM)
REAL(EB), INTENT(IN) :: XMIN_G, XMAX_G, YMIN_G, YMAX_G, ZMIN_G, ZMAX_G, DZ_G(:)

INTEGER :: I, IW, NM, IERR, COLOR, GRP_RANK, GRP_SIZE, N_LOC, LIDX, F, IOR
INTEGER :: TOT_RHS, TOT_SOL, NC1, NC2, NC3
INTEGER(C_INT) :: N_CANON_C(3), BC_LO_C(3), BC_HI_C(3)
REAL(C_DOUBLE) :: PHYS_LO_C(3), PHYS_HI_C(3)
INTEGER(C_INT), ALLOCATABLE :: BOX_LO_C(:,:), BOX_HI_C(:,:), BOX_RANK_C(:)
INTEGER, ALLOCATABLE :: WORLD_RANKS(:)
LOGICAL :: HAS_DIR_LOC(6), HAS_DIR_GLB(6), FULL_DOMAIN_AXIS(3), PROMOTED_SOLID
TYPE(MESH_TYPE), POINTER :: M
TYPE(WALL_TYPE), POINTER :: WC
TYPE(EXTERNAL_WALL_TYPE), POINTER :: EWC
TYPE(BOUNDARY_COORD_TYPE), POINTER :: BC
REAL(EB) :: XMIN_ALL, XMAX_ALL, YMIN_ALL, YMAX_ALL, ZMIN_ALL, ZMAX_ALL

GRP%IPS = IPS_G
IF (IPS_G == 1) THEN
   GRP%PERM = 1
ELSEIF (IPS_G == 2) THEN
   GRP%PERM = 2
ELSE
   GRP%PERM = 0
ENDIF
GRP%N_XYZ_G = N_XYZ_G

! Check whether group spans full global extent along each axis (required for periodic BCs)
XMIN_ALL = MINVAL(MESHES(1:NMESHES)%XS) ; XMAX_ALL = MAXVAL(MESHES(1:NMESHES)%XF)
YMIN_ALL = MINVAL(MESHES(1:NMESHES)%YS) ; YMAX_ALL = MAXVAL(MESHES(1:NMESHES)%YF)
ZMIN_ALL = MINVAL(MESHES(1:NMESHES)%ZS) ; ZMAX_ALL = MAXVAL(MESHES(1:NMESHES)%ZF)
FULL_DOMAIN_AXIS(1) = (ABS(XMIN_G - XMIN_ALL) <= 1.E-5_EB .AND. ABS(XMAX_G - XMAX_ALL) <= 1.E-5_EB)
FULL_DOMAIN_AXIS(2) = (ABS(YMIN_G - YMIN_ALL) <= 1.E-5_EB .AND. ABS(YMAX_G - YMAX_ALL) <= 1.E-5_EB)
FULL_DOMAIN_AXIS(3) = (ABS(ZMIN_G - ZMIN_ALL) <= 1.E-5_EB .AND. ABS(ZMAX_G - ZMAX_ALL) <= 1.E-5_EB)

! Create group MPI sub-communicator
GRP%IN_GROUP = .FALSE.
N_LOC = 0
DO I = 1, N_MEM
   IF (PROCESS(MEM_LIST(I)) == MY_RANK) THEN
      GRP%IN_GROUP = .TRUE.
      N_LOC = N_LOC + 1
   ENDIF
ENDDO

COLOR = MERGE(1, MPI_UNDEFINED, GRP%IN_GROUP)
CALL MPI_COMM_SPLIT(MPI_COMM_WORLD, COLOR, MY_RANK, GRP%COMM, IERR)
IF (.NOT. GRP%IN_GROUP) RETURN

CALL MPI_COMM_RANK(GRP%COMM, GRP_RANK, IERR)
CALL MPI_COMM_SIZE(GRP%COMM, GRP_SIZE, IERR)

! Map world rank -> group rank so AMReX DistributionMapping matches FDS PROCESS(NM) directly
ALLOCATE(WORLD_RANKS(0:GRP_SIZE-1))
CALL MPI_ALLGATHER(MY_RANK, 1, MPI_INTEGER, WORLD_RANKS(0), 1, MPI_INTEGER, GRP%COMM, IERR)

ALLOCATE(BOX_LO_C(3, N_MEM), BOX_HI_C(3, N_MEM), BOX_RANK_C(N_MEM))
DO I = 1, N_MEM
   BOX_RANK_C(I) = 0_C_INT
   DO LIDX = 0, GRP_SIZE - 1
      IF (WORLD_RANKS(LIDX) == PROCESS(MEM_LIST(I))) THEN
         BOX_RANK_C(I) = INT(LIDX, C_INT)
         EXIT
      ENDIF
   ENDDO
   CALL PERMUTE_I3(GRP%PERM, LO_XYZ(:, I), BOX_LO_C(:, I))
   CALL PERMUTE_I3(GRP%PERM, HI_XYZ(:, I), BOX_HI_C(:, I))
ENDDO
DEALLOCATE(WORLD_RANKS)

! Determine global exterior BCs across all meshes touching each of the 6 global faces
HAS_DIR_LOC = .FALSE.
DO I = 1, N_MEM
   NM = MEM_LIST(I)
   IF (PROCESS(NM) /= MY_RANK) CYCLE
   M => MESHES(NM)
   DO IW = 1, M%N_EXTERNAL_WALL_CELLS
      WC  => M%WALL(IW)
      EWC => M%EXTERNAL_WALL(IW)
      BC  => M%BOUNDARY_COORD(WC%BC_INDEX)
      IOR = BC%IOR
      IF (EWC%PRESSURE_BC_TYPE /= DIRICHLET) CYCLE
      IF (IOR ==  1 .AND. LO_XYZ(1, I) == 0)              HAS_DIR_LOC(1) = .TRUE.
      IF (IOR == -1 .AND. HI_XYZ(1, I) == N_XYZ_G(1) - 1) HAS_DIR_LOC(2) = .TRUE.
      IF (IOR ==  2 .AND. LO_XYZ(2, I) == 0)              HAS_DIR_LOC(3) = .TRUE.
      IF (IOR == -2 .AND. HI_XYZ(2, I) == N_XYZ_G(2) - 1) HAS_DIR_LOC(4) = .TRUE.
      IF (IOR ==  3 .AND. LO_XYZ(3, I) == 0)              HAS_DIR_LOC(5) = .TRUE.
      IF (IOR == -3 .AND. HI_XYZ(3, I) == N_XYZ_G(3) - 1) HAS_DIR_LOC(6) = .TRUE.
   ENDDO
ENDDO

CALL MPI_ALLREDUCE(HAS_DIR_LOC, HAS_DIR_GLB, 6, MPI_LOGICAL, MPI_LOR, GRP%COMM, IERR)

DO F = 1, 6
   GRP%FDS_BC(F) = MERGE(PFFT_BC_DIRICHLET, PFFT_BC_NEUMANN, HAS_DIR_GLB(F))
ENDDO
IF (FISHPAK_BC(1) == FISHPAK_BC_PERIODIC .AND. FULL_DOMAIN_AXIS(1)) THEN
   GRP%FDS_BC(1) = PFFT_BC_PERIODIC ; GRP%FDS_BC(2) = PFFT_BC_PERIODIC
ENDIF
IF (FISHPAK_BC(2) == FISHPAK_BC_PERIODIC .AND. FULL_DOMAIN_AXIS(2)) THEN
   GRP%FDS_BC(3) = PFFT_BC_PERIODIC ; GRP%FDS_BC(4) = PFFT_BC_PERIODIC
ENDIF
IF (FISHPAK_BC(3) == FISHPAK_BC_PERIODIC .AND. FULL_DOMAIN_AXIS(3)) THEN
   GRP%FDS_BC(5) = PFFT_BC_PERIODIC ; GRP%FDS_BC(6) = PFFT_BC_PERIODIC
ENDIF

GRP%IS_SINGULAR = ALL(GRP%FDS_BC(:) /= PFFT_BC_DIRICHLET)

! Ensure every local mesh touching a global Dirichlet face has EWC%PRESSURE_BC_TYPE = DIRICHLET
PROMOTED_SOLID = .FALSE.
DO I = 1, N_MEM
   NM = MEM_LIST(I)
   IF (PROCESS(NM) /= MY_RANK) CYCLE
   M => MESHES(NM)
   DO IW = 1, M%N_EXTERNAL_WALL_CELLS
      WC  => M%WALL(IW)
      EWC => M%EXTERNAL_WALL(IW)
      BC  => M%BOUNDARY_COORD(WC%BC_INDEX)
      IOR = BC%IOR
      IF ((IOR ==  1 .AND. LO_XYZ(1,I)==0              .AND. GRP%FDS_BC(1)==PFFT_BC_DIRICHLET) .OR. &
          (IOR == -1 .AND. HI_XYZ(1,I)==N_XYZ_G(1) - 1 .AND. GRP%FDS_BC(2)==PFFT_BC_DIRICHLET) .OR. &
          (IOR ==  2 .AND. LO_XYZ(2,I)==0              .AND. GRP%FDS_BC(3)==PFFT_BC_DIRICHLET) .OR. &
          (IOR == -2 .AND. HI_XYZ(2,I)==N_XYZ_G(2) - 1 .AND. GRP%FDS_BC(4)==PFFT_BC_DIRICHLET) .OR. &
          (IOR ==  3 .AND. LO_XYZ(3,I)==0              .AND. GRP%FDS_BC(5)==PFFT_BC_DIRICHLET) .OR. &
          (IOR == -3 .AND. HI_XYZ(3,I)==N_XYZ_G(3) - 1 .AND. GRP%FDS_BC(6)==PFFT_BC_DIRICHLET)) THEN
         IF (EWC%PRESSURE_BC_TYPE /= DIRICHLET .AND. WC%BOUNDARY_TYPE /= OPEN_BOUNDARY .AND. &
             WC%BOUNDARY_TYPE /= INTERPOLATED_BOUNDARY) PROMOTED_SOLID = .TRUE.
         EWC%PRESSURE_BC_TYPE = DIRICHLET
      ENDIF
   ENDDO
ENDDO
IF (PROMOTED_SOLID) ITERATE_PRESSURE = .TRUE.

! Build local mesh descriptors and packed RHS/SOLN buffers
GRP%N_LOCAL = N_LOC
ALLOCATE(GRP%LOCAL(N_LOC), GRP%LOCAL_BOX_IDS(N_LOC), GRP%LOCAL_DIMS(3, N_LOC))
LIDX = 0
TOT_RHS = 0
TOT_SOL = 0
DO I = 1, N_MEM
   NM = MEM_LIST(I)
   IF (PROCESS(NM) /= MY_RANK) CYCLE
   M => MESHES(NM)
   LIDX = LIDX + 1
   GRP%LOCAL(LIDX)%NM = NM
   GRP%LOCAL(LIDX)%BOX_ID = I - 1
   GRP%LOCAL_BOX_IDS(LIDX) = INT(I - 1, C_INT)

   CALL PERMUTE_I3(GRP%PERM, [M%IBAR, M%JBAR, M%KBAR], GRP%LOCAL_DIMS(:, LIDX))
   GRP%LOCAL(LIDX)%DIM_C(:) = INT(GRP%LOCAL_DIMS(:, LIDX))
   NC1 = GRP%LOCAL(LIDX)%DIM_C(1)
   NC2 = GRP%LOCAL(LIDX)%DIM_C(2)
   NC3 = GRP%LOCAL(LIDX)%DIM_C(3)

   GRP%LOCAL(LIDX)%FACE_MODE = -1
   IF (LO_XYZ(1, I) == 0)              GRP%LOCAL(LIDX)%FACE_MODE(1) = GRP%FDS_BC(1)
   IF (HI_XYZ(1, I) == N_XYZ_G(1) - 1) GRP%LOCAL(LIDX)%FACE_MODE(2) = GRP%FDS_BC(2)
   IF (LO_XYZ(2, I) == 0)              GRP%LOCAL(LIDX)%FACE_MODE(3) = GRP%FDS_BC(3)
   IF (HI_XYZ(2, I) == N_XYZ_G(2) - 1) GRP%LOCAL(LIDX)%FACE_MODE(4) = GRP%FDS_BC(4)
   IF (LO_XYZ(3, I) == 0)              GRP%LOCAL(LIDX)%FACE_MODE(5) = GRP%FDS_BC(5)
   IF (HI_XYZ(3, I) == N_XYZ_G(3) - 1) GRP%LOCAL(LIDX)%FACE_MODE(6) = GRP%FDS_BC(6)

   GRP%LOCAL(LIDX)%RHS_OFF = TOT_RHS + 1
   GRP%LOCAL(LIDX)%SOL_OFF = TOT_SOL + 1
   ALLOCATE(GRP%LOCAL(LIDX)%R_LOC(1:M%IBAR, 1:M%JBAR, 1:M%KBAR))
   TOT_RHS = TOT_RHS + NC1 * NC2 * NC3
   TOT_SOL = TOT_SOL + (NC1 + 2) * (NC2 + 2) * (NC3 + 2)
ENDDO

ALLOCATE(GRP%RHS_PACKED(MAX(1, TOT_RHS)), GRP%SOLN_PACKED(MAX(1, TOT_SOL)))

! Permute global domain dims, bounds, and BCs into canonical (C1,C2,C3)
CALL PERMUTE_I3(GRP%PERM, N_XYZ_G, N_CANON_C)
GRP%N_CANON_G = INT(N_CANON_C)
CALL PERMUTE_R3(GRP%PERM, [XMIN_G, YMIN_G, ZMIN_G], PHYS_LO_C)
CALL PERMUTE_R3(GRP%PERM, [XMAX_G, YMAX_G, ZMAX_G], PHYS_HI_C)
CALL PERMUTE_I3(GRP%PERM, [GRP%FDS_BC(1), GRP%FDS_BC(3), GRP%FDS_BC(5)], BC_LO_C)
CALL PERMUTE_I3(GRP%PERM, [GRP%FDS_BC(2), GRP%FDS_BC(4), GRP%FDS_BC(6)], BC_HI_C)

GRP%HANDLE = INT(FDS_PFFT_CREATE_GROUP( &
   INT(GRP%COMM%MPI_VAL, C_INT), N_CANON_C, PHYS_LO_C, PHYS_HI_C, BC_LO_C, BC_HI_C, &
   INT(N_MEM, C_INT), BOX_LO_C, BOX_HI_C, BOX_RANK_C, &
   MERGE(1_C_INT, 0_C_INT, IPS_G > 0), REAL(DZ_G, C_DOUBLE)))

DEALLOCATE(BOX_LO_C, BOX_HI_C, BOX_RANK_C)

IF (GRP_RANK == 0 .AND. VERBOSE) THEN
   WRITE(LU_ERR,'(A,I0,A,3(I0,1X),A,I0,A,I0)') ' PFFT Group ', GRP_ID, ': cells=(', N_XYZ_G, &
      '), IPS=', IPS_G, ', mode=', FDS_PFFT_GET_GROUP_MODE(INT(GRP%HANDLE, C_INT))
ENDIF

END SUBROUTINE INIT_PFFT_GROUP


SUBROUTINE PERMUTE_I3(PERM, IN3, OUT3)
INTEGER, INTENT(IN) :: PERM, IN3(3)
INTEGER(C_INT), INTENT(OUT) :: OUT3(3)
SELECT CASE (PERM)
   CASE (1) ; OUT3 = INT([IN3(2), IN3(3), IN3(1)], C_INT)
   CASE (2) ; OUT3 = INT([IN3(1), IN3(3), IN3(2)], C_INT)
   CASE DEFAULT ; OUT3 = INT([IN3(1), IN3(2), IN3(3)], C_INT)
END SELECT
END SUBROUTINE PERMUTE_I3


SUBROUTINE PERMUTE_R3(PERM, IN3, OUT3)
INTEGER, INTENT(IN) :: PERM
REAL(EB), INTENT(IN) :: IN3(3)
REAL(C_DOUBLE), INTENT(OUT) :: OUT3(3)
SELECT CASE (PERM)
   CASE (1) ; OUT3 = REAL([IN3(2), IN3(3), IN3(1)], C_DOUBLE)
   CASE (2) ; OUT3 = REAL([IN3(1), IN3(3), IN3(2)], C_DOUBLE)
   CASE DEFAULT ; OUT3 = REAL([IN3(1), IN3(2), IN3(3)], C_DOUBLE)
END SELECT
END SUBROUTINE PERMUTE_R3
#endif


SUBROUTINE PRESSURE_SOLVER_PFFT

INTEGER :: NM
#ifdef WITH_AMREX_PFFT
INTEGER :: IG, L, I, J, K, IBAR, JBAR, KBAR, IBP1, JBP1, KBP1, NC1, NC2
INTEGER :: OFF_R, OFF_S, IERR, FM(6), STR1, STR2
REAL(EB) :: TNOW, LOC_SUM(2), GLB_SUM(2), SUM_R, SUM_V, PTB, MEAN_H, FAC_LO, FAC_HI, VOL_JK, VOL_IJK
REAL(EB), POINTER, DIMENSION(:,:,:) :: HP, R_LOC
TYPE(PFFT_GROUP_TYPE), POINTER :: G
TYPE(MESH_TYPE), POINTER :: M

IF (SOLID_PHASE_ONLY .OR. FREEZE_VELOCITY) RETURN

TNOW = CURRENT_TIME()

! 1. Solve all AMReX PFFT rectangular groups
GROUP_LOOP: DO IG = 1, N_PFFT_GROUPS
   G => PFFT_GROUPS(IG)
   IF (.NOT. G%IN_GROUP) CYCLE GROUP_LOOP

   ! 1a. Prepare local RHS (copy PRHS according to M%IPS, apply inhomogeneous exterior BC lifting)
   LOC_SUM = 0._EB
   DO L = 1, G%N_LOCAL
      NM = G%LOCAL(L)%NM
      M => MESHES(NM)
      IBAR = M%IBAR ; JBAR = M%JBAR ; KBAR = M%KBAR
      FM = G%LOCAL(L)%FACE_MODE

      R_LOC => G%LOCAL(L)%R_LOC
      SELECT CASE (M%IPS)
         CASE (0:1)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  DO I = 1, IBAR
                     R_LOC(I,J,K) = M%PRHS(I,J,K)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
         CASE (2)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  DO I = 1, IBAR
                     R_LOC(I,J,K) = M%PRHS(J,I,K)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
         CASE (3)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  DO I = 1, IBAR
                     R_LOC(I,J,K) = M%PRHS(K,J,I)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
      END SELECT

      ! Lift inhomogeneous BCs on global non-periodic exterior faces of this group
      IF (G%N_XYZ_G(1) > 1) THEN
         IF (FM(1) == PFFT_BC_DIRICHLET) THEN
            FAC_LO = 2._EB * M%RDXN(0) * M%RDX(1)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  R_LOC(1,J,K) = R_LOC(1,J,K) - FAC_LO * M%BXS(J,K)
               ENDDO
            ENDDO
         ELSEIF (FM(1) == PFFT_BC_NEUMANN) THEN
            FAC_LO = M%DXI * M%RDXN(0) * M%RDX(1)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  R_LOC(1,J,K) = R_LOC(1,J,K) + FAC_LO * M%BXS(J,K)
               ENDDO
            ENDDO
         ENDIF
         IF (FM(2) == PFFT_BC_DIRICHLET) THEN
            FAC_HI = 2._EB * M%RDXN(IBAR) * M%RDX(IBAR)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  R_LOC(IBAR,J,K) = R_LOC(IBAR,J,K) - FAC_HI * M%BXF(J,K)
               ENDDO
            ENDDO
         ELSEIF (FM(2) == PFFT_BC_NEUMANN) THEN
            FAC_HI = M%DXI * M%RDXN(IBAR) * M%RDX(IBAR)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  R_LOC(IBAR,J,K) = R_LOC(IBAR,J,K) - FAC_HI * M%BXF(J,K)
               ENDDO
            ENDDO
         ENDIF
      ENDIF

      IF (G%N_XYZ_G(2) > 1) THEN
         IF (FM(3) == PFFT_BC_DIRICHLET) THEN
            FAC_LO = 2._EB * M%RDYN(0) * M%RDY(1)
            DO K = 1, KBAR
               DO I = 1, IBAR
                  R_LOC(I,1,K) = R_LOC(I,1,K) - FAC_LO * M%BYS(I,K)
               ENDDO
            ENDDO
         ELSEIF (FM(3) == PFFT_BC_NEUMANN) THEN
            FAC_LO = M%DETA * M%RDYN(0) * M%RDY(1)
            DO K = 1, KBAR
               DO I = 1, IBAR
                  R_LOC(I,1,K) = R_LOC(I,1,K) + FAC_LO * M%BYS(I,K)
               ENDDO
            ENDDO
         ENDIF
         IF (FM(4) == PFFT_BC_DIRICHLET) THEN
            FAC_HI = 2._EB * M%RDYN(JBAR) * M%RDY(JBAR)
            DO K = 1, KBAR
               DO I = 1, IBAR
                  R_LOC(I,JBAR,K) = R_LOC(I,JBAR,K) - FAC_HI * M%BYF(I,K)
               ENDDO
            ENDDO
         ELSEIF (FM(4) == PFFT_BC_NEUMANN) THEN
            FAC_HI = M%DETA * M%RDYN(JBAR) * M%RDY(JBAR)
            DO K = 1, KBAR
               DO I = 1, IBAR
                  R_LOC(I,JBAR,K) = R_LOC(I,JBAR,K) - FAC_HI * M%BYF(I,K)
               ENDDO
            ENDDO
         ENDIF
      ENDIF

      IF (G%N_XYZ_G(3) > 1) THEN
         IF (FM(5) == PFFT_BC_DIRICHLET) THEN
            FAC_LO = 2._EB * M%RDZN(0) * M%RDZ(1)
            DO J = 1, JBAR
               DO I = 1, IBAR
                  R_LOC(I,J,1) = R_LOC(I,J,1) - FAC_LO * M%BZS(I,J)
               ENDDO
            ENDDO
         ELSEIF (FM(5) == PFFT_BC_NEUMANN) THEN
            FAC_LO = M%DZETA * M%RDZN(0) * M%RDZ(1)
            DO J = 1, JBAR
               DO I = 1, IBAR
                  R_LOC(I,J,1) = R_LOC(I,J,1) + FAC_LO * M%BZS(I,J)
               ENDDO
            ENDDO
         ENDIF
         IF (FM(6) == PFFT_BC_DIRICHLET) THEN
            FAC_HI = 2._EB * M%RDZN(KBAR) * M%RDZ(KBAR)
            DO J = 1, JBAR
               DO I = 1, IBAR
                  R_LOC(I,J,KBAR) = R_LOC(I,J,KBAR) - FAC_HI * M%BZF(I,J)
               ENDDO
            ENDDO
         ELSEIF (FM(6) == PFFT_BC_NEUMANN) THEN
            FAC_HI = M%DZETA * M%RDZN(KBAR) * M%RDZ(KBAR)
            DO J = 1, JBAR
               DO I = 1, IBAR
                  R_LOC(I,J,KBAR) = R_LOC(I,J,KBAR) - FAC_HI * M%BZF(I,J)
               ENDDO
            ENDDO
         ENDIF
      ENDIF

      IF (G%IS_SINGULAR) THEN
         SUM_R = 0._EB ; SUM_V = 0._EB
         !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,VOL_JK,VOL_IJK) REDUCTION(+:SUM_R,SUM_V)
         DO K = 1, KBAR
            DO J = 1, JBAR
               VOL_JK = M%DY(J) * M%DZ(K)
               DO I = 1, IBAR
                  VOL_IJK = M%DX(I) * VOL_JK
                  SUM_R = SUM_R + R_LOC(I,J,K) * VOL_IJK
                  SUM_V = SUM_V + VOL_IJK
               ENDDO
            ENDDO
         ENDDO
         !$OMP END PARALLEL DO
         LOC_SUM(1) = LOC_SUM(1) + SUM_R
         LOC_SUM(2) = LOC_SUM(2) + SUM_V
      ENDIF

      ! Pack R_LOC into G%RHS_PACKED in canonical axis order (C1,C2,C3)
      OFF_R = G%LOCAL(L)%RHS_OFF - 1
      NC1 = G%LOCAL(L)%DIM_C(1)
      NC2 = G%LOCAL(L)%DIM_C(2)
      SELECT CASE (G%PERM)
         CASE (0)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  DO I = 1, IBAR
                     G%RHS_PACKED(OFF_R + I + (J-1)*NC1 + (K-1)*NC1*NC2) = REAL(R_LOC(I,J,K), C_DOUBLE)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
         CASE (1)  ! (C1,C2,C3) = (J,K,I)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  DO I = 1, IBAR
                     G%RHS_PACKED(OFF_R + J + (K-1)*NC1 + (I-1)*NC1*NC2) = REAL(R_LOC(I,J,K), C_DOUBLE)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
         CASE (2)  ! (C1,C2,C3) = (I,K,J)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 1, KBAR
               DO J = 1, JBAR
                  DO I = 1, IBAR
                     G%RHS_PACKED(OFF_R + I + (K-1)*NC1 + (J-1)*NC1*NC2) = REAL(R_LOC(I,J,K), C_DOUBLE)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
      END SELECT
   ENDDO

   ! For singular (pure Neumann / periodic) domains, subtract global volume-weighted RHS mean
   IF (G%IS_SINGULAR) THEN
      CALL MPI_ALLREDUCE(LOC_SUM, GLB_SUM, 2, MPI_DOUBLE_PRECISION, MPI_SUM, G%COMM, IERR)
      PTB = GLB_SUM(1) / MAX(TWENTY_EPSILON_EB, GLB_SUM(2))
      G%RHS_PACKED(:) = G%RHS_PACKED(:) - REAL(PTB, C_DOUBLE)
      DO L = 1, G%N_LOCAL
         MESHES(G%LOCAL(L)%NM)%POIS_PTB = PTB
      ENDDO
   ELSE
      DO L = 1, G%N_LOCAL
         MESHES(G%LOCAL(L)%NM)%POIS_PTB = 0._EB
      ENDDO
   ENDIF

   ! 1b. Run distributed global AMReX FFT solve (fills 1-cell inter-mesh & periodic halos!)
   CALL FDS_PFFT_SOLVE_GROUP(INT(G%HANDLE, C_INT), INT(G%N_LOCAL, C_INT), &
                             G%LOCAL_BOX_IDS, G%LOCAL_DIMS, G%RHS_PACKED, G%SOLN_PACKED)

   ! 1c. Unpack interior + AMReX internal/periodic halos into H/HS
   LOC_SUM = 0._EB
   DO L = 1, G%N_LOCAL
      NM = G%LOCAL(L)%NM
      M => MESHES(NM)
      IBAR = M%IBAR ; JBAR = M%JBAR ; KBAR = M%KBAR
      IBP1 = M%IBP1 ; JBP1 = M%JBP1 ; KBP1 = M%KBP1
      IF (PREDICTOR) THEN
         HP => M%H
      ELSE
         HP => M%HS
      ENDIF

      OFF_S = G%LOCAL(L)%SOL_OFF - 1
      NC1 = G%LOCAL(L)%DIM_C(1)
      NC2 = G%LOCAL(L)%DIM_C(2)
      STR1 = NC1 + 2
      STR2 = STR1 * (NC2 + 2)

      SELECT CASE (G%PERM)
         CASE (0)  ! (C1,C2,C3) = (I,J,K), indices 0..N+1
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 0, KBP1
               DO J = 0, JBP1
                  DO I = 0, IBP1
                     HP(I,J,K) = REAL(G%SOLN_PACKED(OFF_S + (I+1) + J*STR1 + K*STR2), EB)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
         CASE (1)  ! (C1,C2,C3) = (J,K,I)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 0, KBP1
               DO J = 0, JBP1
                  DO I = 0, IBP1
                     HP(I,J,K) = REAL(G%SOLN_PACKED(OFF_S + (J+1) + K*STR1 + I*STR2), EB)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
         CASE (2)  ! (C1,C2,C3) = (I,K,J)
            !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K)
            DO K = 0, KBP1
               DO J = 0, JBP1
                  DO I = 0, IBP1
                     HP(I,J,K) = REAL(G%SOLN_PACKED(OFF_S + (I+1) + K*STR1 + J*STR2), EB)
                  ENDDO
               ENDDO
            ENDDO
            !$OMP END PARALLEL DO
      END SELECT

      IF (G%IS_SINGULAR) THEN
         SUM_R = 0._EB ; SUM_V = 0._EB
         !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(I,J,K,VOL_JK,VOL_IJK) REDUCTION(+:SUM_R,SUM_V)
         DO K = 1, KBAR
            DO J = 1, JBAR
               VOL_JK = M%DY(J) * M%DZ(K)
               DO I = 1, IBAR
                  VOL_IJK = M%DX(I) * VOL_JK
                  SUM_R = SUM_R + HP(I,J,K) * VOL_IJK
                  SUM_V = SUM_V + VOL_IJK
               ENDDO
            ENDDO
         ENDDO
         !$OMP END PARALLEL DO
         LOC_SUM(1) = LOC_SUM(1) + SUM_R
         LOC_SUM(2) = LOC_SUM(2) + SUM_V
      ENDIF
   ENDDO

   ! For singular domains, zero global volume-weighted mean pressure
   IF (G%IS_SINGULAR) THEN
      CALL MPI_ALLREDUCE(LOC_SUM, GLB_SUM, 2, MPI_DOUBLE_PRECISION, MPI_SUM, G%COMM, IERR)
      MEAN_H = GLB_SUM(1) / MAX(TWENTY_EPSILON_EB, GLB_SUM(2))
      DO L = 1, G%N_LOCAL
         M => MESHES(G%LOCAL(L)%NM)
         IF (PREDICTOR) THEN
            M%H(:,:,:) = M%H(:,:,:) - MEAN_H
         ELSE
            M%HS(:,:,:) = M%HS(:,:,:) - MEAN_H
         ENDIF
      ENDDO
   ENDIF

   ! 1d. Overwrite global non-periodic exterior ghost cells with exact FDS inhomogeneous BCs
   !     (Internal inter-mesh & periodic ghosts already hold AMReX's exact halo values!)
   DO L = 1, G%N_LOCAL
      NM = G%LOCAL(L)%NM
      M => MESHES(NM)
      IBAR = M%IBAR ; JBAR = M%JBAR ; KBAR = M%KBAR
      IBP1 = M%IBP1 ; JBP1 = M%JBP1 ; KBP1 = M%KBP1
      FM = G%LOCAL(L)%FACE_MODE
      IF (PREDICTOR) THEN
         HP => M%H
      ELSE
         HP => M%HS
      ENDIF

      IF (G%N_XYZ_G(1) == 1) THEN
         HP(0,   1:JBAR,1:KBAR) = HP(1,1:JBAR,1:KBAR)
         HP(IBP1,1:JBAR,1:KBAR) = HP(1,1:JBAR,1:KBAR)
      ELSE
         IF (FM(1) == PFFT_BC_DIRICHLET) THEN
            DO K = 1, KBAR
               DO J = 1, JBAR
                  HP(0,J,K) = -HP(1,J,K) + 2._EB * M%BXS(J,K)
               ENDDO
            ENDDO
         ELSEIF (FM(1) == PFFT_BC_NEUMANN) THEN
            DO K = 1, KBAR
               DO J = 1, JBAR
                  HP(0,J,K) = HP(1,J,K) - M%DXI * M%BXS(J,K)
               ENDDO
            ENDDO
         ENDIF
         IF (FM(2) == PFFT_BC_DIRICHLET) THEN
            DO K = 1, KBAR
               DO J = 1, JBAR
                  HP(IBP1,J,K) = -HP(IBAR,J,K) + 2._EB * M%BXF(J,K)
               ENDDO
            ENDDO
         ELSEIF (FM(2) == PFFT_BC_NEUMANN) THEN
            DO K = 1, KBAR
               DO J = 1, JBAR
                  HP(IBP1,J,K) = HP(IBAR,J,K) + M%DXI * M%BXF(J,K)
               ENDDO
            ENDDO
         ENDIF
      ENDIF

      IF (G%N_XYZ_G(2) == 1) THEN
         HP(1:IBAR,0,   1:KBAR) = HP(1:IBAR,1,1:KBAR)
         HP(1:IBAR,JBP1,1:KBAR) = HP(1:IBAR,1,1:KBAR)
      ELSE
         IF (FM(3) == PFFT_BC_DIRICHLET) THEN
            DO K = 1, KBAR
               DO I = 1, IBAR
                  HP(I,0,K) = -HP(I,1,K) + 2._EB * M%BYS(I,K)
               ENDDO
            ENDDO
         ELSEIF (FM(3) == PFFT_BC_NEUMANN) THEN
            DO K = 1, KBAR
               DO I = 1, IBAR
                  HP(I,0,K) = HP(I,1,K) - M%DETA * M%BYS(I,K)
               ENDDO
            ENDDO
         ENDIF
         IF (FM(4) == PFFT_BC_DIRICHLET) THEN
            DO K = 1, KBAR
               DO I = 1, IBAR
                  HP(I,JBP1,K) = -HP(I,JBAR,K) + 2._EB * M%BYF(I,K)
               ENDDO
            ENDDO
         ELSEIF (FM(4) == PFFT_BC_NEUMANN) THEN
            DO K = 1, KBAR
               DO I = 1, IBAR
                  HP(I,JBP1,K) = HP(I,JBAR,K) + M%DETA * M%BYF(I,K)
               ENDDO
            ENDDO
         ENDIF
      ENDIF

      IF (G%N_XYZ_G(3) == 1) THEN
         HP(1:IBAR,1:JBAR,0   ) = HP(1:IBAR,1:JBAR,1)
         HP(1:IBAR,1:JBAR,KBP1) = HP(1:IBAR,1:JBAR,1)
      ELSE
         IF (FM(5) == PFFT_BC_DIRICHLET) THEN
            DO J = 1, JBAR
               DO I = 1, IBAR
                  HP(I,J,0) = -HP(I,J,1) + 2._EB * M%BZS(I,J)
               ENDDO
            ENDDO
         ELSEIF (FM(5) == PFFT_BC_NEUMANN) THEN
            DO J = 1, JBAR
               DO I = 1, IBAR
                  HP(I,J,0) = HP(I,J,1) - M%DZETA * M%BZS(I,J)
               ENDDO
            ENDDO
         ENDIF
         IF (FM(6) == PFFT_BC_DIRICHLET) THEN
            DO J = 1, JBAR
               DO I = 1, IBAR
                  HP(I,J,KBP1) = -HP(I,J,KBAR) + 2._EB * M%BZF(I,J)
               ENDDO
            ENDDO
         ELSEIF (FM(6) == PFFT_BC_NEUMANN) THEN
            DO J = 1, JBAR
               DO I = 1, IBAR
                  HP(I,J,KBP1) = HP(I,J,KBAR) + M%DZETA * M%BZF(I,J)
               ENDDO
            ENDDO
         ENDIF
      ENDIF
   ENDDO
ENDDO GROUP_LOOP

T_USED(5) = T_USED(5) + CURRENT_TIME() - TNOW

! 2. Fallback to per-mesh Crayfishpak FFT for any mesh not covered by a PFFT group
DO NM = LOWER_MESH_INDEX, UPPER_MESH_INDEX
   IF (ALLOCATED(MESH_PFFT_GROUP)) THEN
      IF (MESH_PFFT_GROUP(NM) > 0) CYCLE
   ENDIF
   CALL PRESSURE_SOLVER_FFT(NM)
ENDDO
#else
DO NM = LOWER_MESH_INDEX, UPPER_MESH_INDEX
   CALL PRESSURE_SOLVER_FFT(NM)
ENDDO
#endif

END SUBROUTINE PRESSURE_SOLVER_PFFT


SUBROUTINE PFFT_SOLVER_FINALIZE

#ifdef WITH_AMREX_PFFT
INTEGER :: IG, IERR

IF (.NOT. PFFT_INITIALIZED) RETURN

! Finalize AMReX groups and runtime BEFORE freeing MPI sub-communicators
CALL FDS_PFFT_FINALIZE_RUNTIME()

IF (ALLOCATED(PFFT_GROUPS)) THEN
   DO IG = 1, N_PFFT_GROUPS
      IF (PFFT_GROUPS(IG)%IN_GROUP .AND. PFFT_GROUPS(IG)%COMM /= MPI_COMM_NULL) THEN
         CALL MPI_COMM_FREE(PFFT_GROUPS(IG)%COMM, IERR)
      ENDIF
   ENDDO
   DEALLOCATE(PFFT_GROUPS)
ENDIF
IF (ALLOCATED(MESH_PFFT_GROUP)) DEALLOCATE(MESH_PFFT_GROUP)
N_PFFT_GROUPS = 0
PFFT_INITIALIZED = .FALSE.
#else
PFFT_INITIALIZED = .FALSE.
#endif

END SUBROUTINE PFFT_SOLVER_FINALIZE

END MODULE PFFT_AMREX
