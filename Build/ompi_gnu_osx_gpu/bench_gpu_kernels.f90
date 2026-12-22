! =============================================================================
! Prototype 7: Hardware Verification & Performance Benchmark Driver
! File: Build/ompi_gnu_osx_gpu/bench_gpu_kernels.f90
!
! Verifies strict numerical parity (FP32 Apple Metal GPU vs FP64 OpenMP CPU)
! and measures hardware wall-clock & MTLCommandBuffer GPU execution times across:
!   1. Batched 10-band SWG-10 x 32/64/128-angle 3D wavefront RTE sweeps
!      (64^3 and 96^3) vs 1-band Gray FAM & 10-band SWG-10 FAM on CPU
!   2. Backward Target-Patch Reverse Photon Monte Carlo (rPMC):
!      - Exact analytical configuration-factor verification (r/D = 4)
!      - 4,096 facade target cells x 256 R2 rays x 10 bands (10.49M band-rays)
!   3. Batched SoA 1D Solid Arrhenius Pyrolysis + Crank-Nicolson Thomas Solver:
!      - 65,536 pyrolyzing wood & PMMA wall cells x 24 interior nodes
!      - Automatic OpenMP SIMD CPU fallback verification
! =============================================================================

PROGRAM BENCH_GPU_KERNELS

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS, ONLY : SIGMA, GPU_ACCELERATION
USE GPU_ACCEL_BRIDGE
USE ISO_C_BINDING
USE ISO_FORTRAN_ENV, ONLY : INT32, INT64, OUTPUT_UNIT
USE OMP_LIB

IMPLICIT NONE (TYPE,EXTERNAL)

LOGICAL :: GPU_AVAIL, HAS_UMA
CHARACTER(LEN=128) :: GPU_NAME
INTEGER :: MAX_OMP_THREADS
INTEGER(INT64) :: ZC_HITS_TOTAL, STAGING_COPIES_TOTAL
REAL(EB) :: LAST_HW_MS

! Summary metrics written to JSON
REAL(EB) :: SWG64_32_GRAY_CPU1_MS, SWG64_32_GRAY_OMP_MS, SWG64_32_CPU_OMP_MS
REAL(EB) :: SWG64_32_GPU_WALL_MS, SWG64_32_GPU_HW_MS, SWG64_32_L2_UIID, SWG64_32_L2_UII

REAL(EB) :: SWG64_64_GRAY_CPU1_MS, SWG64_64_GRAY_OMP_MS, SWG64_64_CPU_OMP_MS
REAL(EB) :: SWG64_64_GPU_WALL_MS, SWG64_64_GPU_HW_MS, SWG64_64_L2_UIID, SWG64_64_L2_UII

REAL(EB) :: SWG96_64_GRAY_CPU1_MS, SWG96_64_GRAY_OMP_MS, SWG96_64_CPU_OMP_MS
REAL(EB) :: SWG96_64_GPU_WALL_MS, SWG96_64_GPU_HW_MS, SWG96_64_L2_UIID, SWG96_64_L2_UII

REAL(EB) :: SWG96_128_GRAY_CPU1_MS, SWG96_128_GRAY_OMP_MS, SWG96_128_CPU_OMP_MS
REAL(EB) :: SWG96_128_GPU_WALL_MS, SWG96_128_GPU_HW_MS, SWG96_128_L2_UIID, SWG96_128_L2_UII

REAL(EB) :: RPMC_VIEW_EXACT_WM2, RPMC_VIEW_GPU_WM2, RPMC_VIEW_REL_ERR
REAL(EB) :: RPMC_CPU1_MS, RPMC_OMP_MS, RPMC_GPU_WALL_MS, RPMC_GPU_HW_MS
REAL(EB) :: RPMC_L2_BAND, RPMC_L2_TOT, RPMC_MRAYS_SEC, RPMC_MBANDRAYS_SEC

REAL(EB) :: PYRO_CPU1_MS, PYRO_OMP_MS, PYRO_GPU_WALL_MS, PYRO_GPU_HW_MS
REAL(EB) :: PYRO_L2_TMP, PYRO_L2_TMPF, PYRO_L2_RHO, PYRO_L2_MDOT, PYRO_FALLBACK_L2
LOGICAL  :: ALL_PASS

MAX_OMP_THREADS = OMP_GET_MAX_THREADS()
GPU_ACCELERATION = .TRUE.

CALL GPU_BRIDGE_INIT(GPU_AVAIL, HAS_UMA, GPU_NAME)

WRITE(OUTPUT_UNIT,'(A)') '========================================================================'
WRITE(OUTPUT_UNIT,'(A)') ' Prototype 7: Apple Metal GPU + OpenMP SIMD Radiation & Pyrolysis Suite'
WRITE(OUTPUT_UNIT,'(A,A)') ' Metal GPU Device       : ', TRIM(GPU_NAME)
WRITE(OUTPUT_UNIT,'(A,L1)') ' Metal GPU Available    : ', GPU_AVAIL
WRITE(OUTPUT_UNIT,'(A,L1)') ' Unified Shared Memory  : ', HAS_UMA
WRITE(OUTPUT_UNIT,'(A,I0)') ' OpenMP CPU Threads     : ', MAX_OMP_THREADS
WRITE(OUTPUT_UNIT,'(A)') '========================================================================'

IF (.NOT. GPU_AVAIL) THEN
   WRITE(OUTPUT_UNIT,'(A)') 'FATAL: Apple Metal GPU device failed to initialize!'
   STOP 1
ENDIF

! -----------------------------------------------------------------------------
! 1. Batched SWG-10 x Multi-Angle 3D Wavefront RTE Benchmarks
! -----------------------------------------------------------------------------
CALL RUN_SWG10_BENCH(64, 4, 8,  .TRUE.,  SWG64_32_GRAY_CPU1_MS, SWG64_32_GRAY_OMP_MS, &
                     SWG64_32_CPU_OMP_MS, SWG64_32_GPU_WALL_MS, SWG64_32_GPU_HW_MS, &
                     SWG64_32_L2_UIID, SWG64_32_L2_UII)

CALL RUN_SWG10_BENCH(64, 4, 16, .TRUE.,  SWG64_64_GRAY_CPU1_MS, SWG64_64_GRAY_OMP_MS, &
                     SWG64_64_CPU_OMP_MS, SWG64_64_GPU_WALL_MS, SWG64_64_GPU_HW_MS, &
                     SWG64_64_L2_UIID, SWG64_64_L2_UII)

CALL RUN_SWG10_BENCH(96, 4, 16, .TRUE.,  SWG96_64_GRAY_CPU1_MS, SWG96_64_GRAY_OMP_MS, &
                     SWG96_64_CPU_OMP_MS, SWG96_64_GPU_WALL_MS, SWG96_64_GPU_HW_MS, &
                     SWG96_64_L2_UIID, SWG96_64_L2_UII)

CALL RUN_SWG10_BENCH(96, 8, 16, .FALSE., SWG96_128_GRAY_CPU1_MS, SWG96_128_GRAY_OMP_MS, &
                     SWG96_128_CPU_OMP_MS, SWG96_128_GPU_WALL_MS, SWG96_128_GPU_HW_MS, &
                     SWG96_128_L2_UIID, SWG96_128_L2_UII)

! -----------------------------------------------------------------------------
! 2. Target-Patch Backward Reverse Photon Monte Carlo (rPMC) Benchmarks
! -----------------------------------------------------------------------------
CALL RUN_RPMC_ANALYTICAL_VIEWFACTOR(RPMC_VIEW_EXACT_WM2, RPMC_VIEW_GPU_WM2, RPMC_VIEW_REL_ERR)

CALL RUN_RPMC_PLUME_BENCH(RPMC_CPU1_MS, RPMC_OMP_MS, RPMC_GPU_WALL_MS, RPMC_GPU_HW_MS, &
                          RPMC_L2_BAND, RPMC_L2_TOT, RPMC_MRAYS_SEC, RPMC_MBANDRAYS_SEC)

! -----------------------------------------------------------------------------
! 3. Batched SoA 1D Solid Pyrolysis + Crank-Nicolson Thomas Solver Benchmark
! -----------------------------------------------------------------------------
CALL RUN_PYRO_THOMAS_BENCH(PYRO_CPU1_MS, PYRO_OMP_MS, PYRO_GPU_WALL_MS, PYRO_GPU_HW_MS, &
                           PYRO_L2_TMP, PYRO_L2_TMPF, PYRO_L2_RHO, PYRO_L2_MDOT, PYRO_FALLBACK_L2)

CALL GPU_BRIDGE_GET_TELEMETRY(ZC_HITS_TOTAL, STAGING_COPIES_TOTAL, LAST_HW_MS)

ALL_PASS = (SWG64_32_L2_UIID  < 1.E-3_EB) .AND. &
           (SWG64_64_L2_UIID  < 1.E-3_EB) .AND. &
           (SWG96_64_L2_UIID  < 1.E-3_EB) .AND. &
           (SWG96_128_L2_UIID < 1.E-3_EB) .AND. &
           (SWG96_64_GPU_WALL_MS  < 0.25_EB * SWG96_64_CPU_OMP_MS)  .AND. &
           (SWG96_128_GPU_WALL_MS < 0.20_EB * SWG96_128_CPU_OMP_MS) .AND. &
           (RPMC_GPU_WALL_MS      < 0.25_EB * RPMC_OMP_MS)          .AND. &
           (PYRO_GPU_WALL_MS      < 0.25_EB * PYRO_OMP_MS)          .AND. &
           (RPMC_L2_TOT       < 1.E-3_EB) .AND. &
           (RPMC_VIEW_REL_ERR < 2.E-3_EB) .AND. &
           (PYRO_L2_TMP       < 5.E-4_EB) .AND. &
           (PYRO_L2_MDOT      < 5.E-4_EB) .AND. &
           (ZC_HITS_TOTAL > 0_INT64) .AND. (STAGING_COPIES_TOTAL == 0_INT64)

WRITE(OUTPUT_UNIT,'(A)') '------------------------------------------------------------------------'
WRITE(OUTPUT_UNIT,'(A,I0,A,I0)') ' Unified Zero-Copy Buffer Hits: ', ZC_HITS_TOTAL, &
                                 ' | Staging Copies: ', STAGING_COPIES_TOTAL
WRITE(OUTPUT_UNIT,'(A,L1)')      ' ALL PROTOTYPE 7 PARITY & SPEEDUP GATES PASSED: ', ALL_PASS
WRITE(OUTPUT_UNIT,'(A)') '========================================================================'

CALL WRITE_JSON_REPORT()

CALL GPU_BRIDGE_CLEANUP()

IF (.NOT. ALL_PASS) STOP 2

CONTAINS

! =============================================================================
! Helper: Relative L2 error norm ||A - B||_2 / max(||B||_2, 1e-30)
! =============================================================================
PURE REAL(EB) FUNCTION REL_L2_1D(A_F32, B_F64, N)
   INTEGER, INTENT(IN) :: N
   REAL(C_FLOAT), INTENT(IN) :: A_F32(N)
   REAL(EB), INTENT(IN) :: B_F64(N)
   REAL(EB) :: NUM, DEN, DIFF
   INTEGER :: I
   NUM = 0._EB
   DEN = 0._EB
   DO I = 1, N
      DIFF = REAL(A_F32(I), EB) - B_F64(I)
      NUM  = NUM + DIFF * DIFF
      DEN  = DEN + B_F64(I) * B_F64(I)
   ENDDO
   REL_L2_1D = SQRT(NUM / MAX(DEN, 1.E-30_EB))
END FUNCTION REL_L2_1D

! =============================================================================
! Benchmark 1: Batched SWG-10 3D Wavefront RTE Sweep vs 1-Band Gray & 10-Band CPU
! =============================================================================
SUBROUTINE RUN_SWG10_BENCH(NGRID, NRT_IN, NRP_IN, RUN_SERIAL_GRAY, &
                           GRAY_CPU1_MS, GRAY_OMP_MS, SWG_OMP_MS, &
                           GPU_WALL_MS, GPU_HW_MS, L2_UIID, L2_UII)
   INTEGER, INTENT(IN) :: NGRID, NRT_IN, NRP_IN
   LOGICAL, INTENT(IN) :: RUN_SERIAL_GRAY
   REAL(EB), INTENT(OUT) :: GRAY_CPU1_MS, GRAY_OMP_MS, SWG_OMP_MS
   REAL(EB), INTENT(OUT) :: GPU_WALL_MS, GPU_HW_MS, L2_UIID, L2_UII

   INTEGER, PARAMETER :: NBANDS = 10
   REAL(EB), PARAMETER :: SWG_WEIGHTS(10) = [ &
      0.220_EB, 0.185_EB, 0.155_EB, 0.130_EB, 0.105_EB, &
      0.080_EB, 0.055_EB, 0.035_EB, 0.022_EB, 0.013_EB ]
   REAL(EB), PARAMETER :: SWG_KAPPA_SCALE(10) = [ &
      0.04_EB, 0.12_EB, 0.32_EB, 0.75_EB, 1.60_EB, &
      3.40_EB, 6.80_EB, 12.5_EB, 22.0_EB, 38.0_EB ]

   INTEGER :: NX, NY, NZ, N_ANGLES, I, J, K, B, ITER, N_GPU_ITERS
   REAL(EB) :: L_DOM, CELL_DX, XC, YC, ZC, R2_PLUME, T_GAS, SOOT_FV, KAPPA_GRAY, T_WALL, T_COL
   REAL(EB) :: T0, T1, NUM_UII, DEN_UII, U_GPU, U_CPU, HW_SUM, TMP_HW
   INTEGER(INT64) :: ZC_DUM, SC_DUM
   LOGICAL :: RAN_GPU

   ! Zero-copy shared unified memory pointers for GPU
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: EXT_F32(:,:,:,:), SRC_F32(:,:,:,:), UIID_F32(:,:,:,:)
   INTEGER(C_INT), POINTER, CONTIGUOUS :: MASK_I32(:,:,:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: DX_F32(:), DY_F32(:), DZ_F32(:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: DLX_F32(:), DLY_F32(:), DLZ_F32(:), RSA_F32(:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: BND_F32(:,:)
   TYPE(C_PTR) :: P_EXT, P_SRC, P_UIID, P_MSK, P_DX, P_DY, P_DZ, P_DLX, P_DLY, P_DLZ, P_RSA, P_BND

   ! FP64 CPU reference arrays
   REAL(EB), ALLOCATABLE :: EXT_64(:,:,:,:), SRC_64(:,:,:,:), UIID_64(:,:,:,:)
   REAL(EB), ALLOCATABLE :: EXT_GRAY(:,:,:,:), SRC_GRAY(:,:,:,:), UIID_GRAY(:,:,:,:)
   REAL(EB), ALLOCATABLE :: DX_64(:), DY_64(:), DZ_64(:), DLX_64(:), DLY_64(:), DLZ_64(:), RSA_64(:)
   REAL(EB), ALLOCATABLE :: BND_64(:,:), BND_GRAY(:,:)

   NX = NGRID; NY = NGRID; NZ = NGRID
   N_ANGLES = NRT_IN * NRP_IN
   L_DOM    = 3.2_EB
   CELL_DX  = L_DOM / REAL(NGRID, EB)
   T_WALL   = 350._EB
   T_COL    = 520._EB

   CALL GPU_ALLOC_SHARED_F32_4D(NX, NY, NZ, NBANDS, EXT_F32,  P_EXT)
   CALL GPU_ALLOC_SHARED_F32_4D(NX, NY, NZ, NBANDS, SRC_F32,  P_SRC)
   CALL GPU_ALLOC_SHARED_F32_4D(NX, NY, NZ, NBANDS, UIID_F32, P_UIID)
   CALL GPU_ALLOC_SHARED_I32_3D(NX, NY, NZ,         MASK_I32, P_MSK)
   CALL GPU_ALLOC_SHARED_F32_1D(NX,                 DX_F32,   P_DX)
   CALL GPU_ALLOC_SHARED_F32_1D(NY,                 DY_F32,   P_DY)
   CALL GPU_ALLOC_SHARED_F32_1D(NZ,                 DZ_F32,   P_DZ)
   CALL GPU_ALLOC_SHARED_F32_1D(N_ANGLES,           DLX_F32,  P_DLX)
   CALL GPU_ALLOC_SHARED_F32_1D(N_ANGLES,           DLY_F32,  P_DLY)
   CALL GPU_ALLOC_SHARED_F32_1D(N_ANGLES,           DLZ_F32,  P_DLZ)
   CALL GPU_ALLOC_SHARED_F32_1D(N_ANGLES,           RSA_F32,  P_RSA)
   CALL GPU_ALLOC_SHARED_F32_2D(6, NBANDS,          BND_F32,  P_BND)

   ALLOCATE(EXT_64(NX,NY,NZ,NBANDS), SRC_64(NX,NY,NZ,NBANDS), UIID_64(NX,NY,NZ,NBANDS))
   ALLOCATE(EXT_GRAY(NX,NY,NZ,1), SRC_GRAY(NX,NY,NZ,1), UIID_GRAY(NX,NY,NZ,1))
   ALLOCATE(DX_64(NX), DY_64(NY), DZ_64(NZ))
   ALLOCATE(DLX_64(N_ANGLES), DLY_64(N_ANGLES), DLZ_64(N_ANGLES), RSA_64(N_ANGLES))
   ALLOCATE(BND_64(6, NBANDS), BND_GRAY(6, 1))

   DX_64 = CELL_DX; DY_64 = CELL_DX; DZ_64 = CELL_DX
   DX_F32 = REAL(DX_64, C_FLOAT)
   DY_F32 = REAL(DY_64, C_FLOAT)
   DZ_F32 = REAL(DZ_64, C_FLOAT)

   CALL GENERATE_FDS_FVM_ANGLES(NRT_IN, NRP_IN, N_ANGLES, DLX_64, DLY_64, DLZ_64, RSA_64)
   DLX_F32 = REAL(DLX_64, C_FLOAT)
   DLY_F32 = REAL(DLY_64, C_FLOAT)
   DLZ_F32 = REAL(DLZ_64, C_FLOAT)
   RSA_F32 = REAL(RSA_64, C_FLOAT)

   DO B = 1, NBANDS
      BND_64(1:6, B)  = SWG_WEIGHTS(B) * (SIGMA * T_WALL**4 / PI)
      BND_F32(1:6, B) = REAL(BND_64(1:6, B), C_FLOAT)
   ENDDO
   BND_GRAY(1:6, 1) = SIGMA * T_WALL**4 / PI

   ! Construct 3D compartment fire plume + off-center structural column obstacle
   !$OMP PARALLEL DO COLLAPSE(2) SCHEDULE(STATIC) &
   !$OMP& PRIVATE(I, J, K, B, XC, YC, ZC, R2_PLUME, T_GAS, SOOT_FV, KAPPA_GRAY)
   DO K = 1, NZ
      DO J = 1, NY
         DO I = 1, NX
            XC = (REAL(I, EB) - 0.5_EB) * CELL_DX - 1.6_EB
            YC = (REAL(J, EB) - 0.5_EB) * CELL_DX - 1.6_EB
            ZC = (REAL(K, EB) - 0.5_EB) * CELL_DX

            ! Structural column obstruction at x in [0.65, 0.95], y in [0.65, 0.95]
            IF (XC > 0.65_EB .AND. XC < 0.95_EB .AND. YC > 0.65_EB .AND. YC < 0.95_EB .AND. ZC < 2.6_EB) THEN
               MASK_I32(I, J, K) = 1_C_INT
               EXT_GRAY(I, J, K, 1) = 0._EB
               SRC_GRAY(I, J, K, 1) = SIGMA * T_COL**4 / PI
               DO B = 1, NBANDS
                  EXT_64(I, J, K, B)  = 0._EB
                  SRC_64(I, J, K, B)  = SWG_WEIGHTS(B) * (SIGMA * T_COL**4 / PI)
                  EXT_F32(I, J, K, B) = 0._C_FLOAT
                  SRC_F32(I, J, K, B) = REAL(SRC_64(I, J, K, B), C_FLOAT)
               ENDDO
            ELSE
               MASK_I32(I, J, K) = 0_C_INT
               R2_PLUME = (XC**2 + YC**2) / (0.32_EB + 0.12_EB * ZC)**2
               T_GAS    = 300._EB + 1150._EB * EXP(-R2_PLUME) * EXP(-0.22_EB * (ZC - 0.9_EB)**2)
               SOOT_FV  = 2.5E-6_EB * EXP(-1.2_EB * R2_PLUME) * EXP(-0.18_EB * (ZC - 1.1_EB)**2)
               KAPPA_GRAY = 0.15_EB + 1250._EB * SOOT_FV * (T_GAS / 1000._EB)
               EXT_GRAY(I, J, K, 1) = KAPPA_GRAY
               SRC_GRAY(I, J, K, 1) = 4._EB * KAPPA_GRAY * SIGMA * T_GAS**4
               DO B = 1, NBANDS
                  EXT_64(I, J, K, B)  = SWG_KAPPA_SCALE(B) * (0.08_EB + 0.92_EB * EXP(-0.7_EB * R2_PLUME)) &
                                      + 1100._EB * SOOT_FV * (0.5_EB + 0.12_EB * REAL(B, EB))
                  SRC_64(I, J, K, B)  = 4._EB * EXT_64(I, J, K, B) * SWG_WEIGHTS(B) * SIGMA * T_GAS**4
                  EXT_F32(I, J, K, B) = REAL(EXT_64(I, J, K, B), C_FLOAT)
                  SRC_F32(I, J, K, B) = REAL(SRC_64(I, J, K, B), C_FLOAT)
               ENDDO
            ENDIF
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   ! 1-Band Gray FAM on 1 CPU thread (optional for fastest grids)
   GRAY_CPU1_MS = -1._EB
   IF (RUN_SERIAL_GRAY) THEN
      CALL OMP_SET_NUM_THREADS(1)
      T0 = OMP_GET_WTIME()
      CALL CPU_SWG10_WAVEFRONT_SWEEP_FP64(NX, NY, NZ, 1, N_ANGLES, &
         EXT_GRAY, SRC_GRAY, MASK_I32, DX_64, DY_64, DZ_64, &
         DLX_64, DLY_64, DLZ_64, RSA_64, BND_GRAY, UIID_GRAY)
      T1 = OMP_GET_WTIME()
      GRAY_CPU1_MS = (T1 - T0) * 1000._EB
      CALL OMP_SET_NUM_THREADS(MAX_OMP_THREADS)
   ENDIF

   ! 1-Band Gray FAM on all OpenMP CPU threads (warm-up + timed average)
   CALL CPU_SWG10_WAVEFRONT_SWEEP_FP64(NX, NY, NZ, 1, N_ANGLES, &
      EXT_GRAY, SRC_GRAY, MASK_I32, DX_64, DY_64, DZ_64, &
      DLX_64, DLY_64, DLZ_64, RSA_64, BND_GRAY, UIID_GRAY)
   T0 = OMP_GET_WTIME()
   DO ITER = 1, 3
      CALL CPU_SWG10_WAVEFRONT_SWEEP_FP64(NX, NY, NZ, 1, N_ANGLES, &
         EXT_GRAY, SRC_GRAY, MASK_I32, DX_64, DY_64, DZ_64, &
         DLX_64, DLY_64, DLZ_64, RSA_64, BND_GRAY, UIID_GRAY)
   ENDDO
   T1 = OMP_GET_WTIME()
   GRAY_OMP_MS = ((T1 - T0) / 3._EB) * 1000._EB

   ! 10-Band SWG-10 FAM on all OpenMP CPU threads
   T0 = OMP_GET_WTIME()
   CALL CPU_SWG10_WAVEFRONT_SWEEP_FP64(NX, NY, NZ, NBANDS, N_ANGLES, &
      EXT_64, SRC_64, MASK_I32, DX_64, DY_64, DZ_64, &
      DLX_64, DLY_64, DLZ_64, RSA_64, BND_64, UIID_64)
   T1 = OMP_GET_WTIME()
   SWG_OMP_MS = (T1 - T0) * 1000._EB

   ! 10-Band SWG-10 FAM on Apple M5 Pro Metal GPU (1 warm-up + N_GPU_ITERS timed)
   CALL GPU_SWG10_WAVEFRONT_SWEEP(NX, NY, NZ, NBANDS, N_ANGLES, &
      EXT_F32, SRC_F32, MASK_I32, DX_F32, DY_F32, DZ_F32, &
      DLX_F32, DLY_F32, DLZ_F32, RSA_F32, BND_F32, UIID_F32, &
      USE_METAL=.TRUE., RAN_ON_GPU=RAN_GPU)
   IF (.NOT. RAN_GPU) THEN
      WRITE(OUTPUT_UNIT,'(A)') 'ERROR: SWG-10 fell back to CPU unexpectedly!'
      STOP 3
   ENDIF

   N_GPU_ITERS = MERGE(8, 5, NGRID <= 64)
   HW_SUM = 0._EB
   T0 = OMP_GET_WTIME()
   DO ITER = 1, N_GPU_ITERS
      CALL GPU_SWG10_WAVEFRONT_SWEEP(NX, NY, NZ, NBANDS, N_ANGLES, &
         EXT_F32, SRC_F32, MASK_I32, DX_F32, DY_F32, DZ_F32, &
         DLX_F32, DLY_F32, DLZ_F32, RSA_F32, BND_F32, UIID_F32, &
         USE_METAL=.TRUE., RAN_ON_GPU=RAN_GPU)
      CALL GPU_BRIDGE_GET_TELEMETRY(ZC_DUM, SC_DUM, TMP_HW)
      HW_SUM = HW_SUM + TMP_HW
   ENDDO
   T1 = OMP_GET_WTIME()
   GPU_WALL_MS = ((T1 - T0) / REAL(N_GPU_ITERS, EB)) * 1000._EB
   GPU_HW_MS   = HW_SUM / REAL(N_GPU_ITERS, EB)

   ! Compute relative L2 parity over all spectral bands and total irradiance UII
   L2_UIID = REL_L2_1D(UIID_F32, UIID_64, NX * NY * NZ * NBANDS)
   NUM_UII = 0._EB
   DEN_UII = 0._EB
   DO K = 1, NZ
      DO J = 1, NY
         DO I = 1, NX
            U_GPU = SUM(REAL(UIID_F32(I, J, K, 1:NBANDS), EB))
            U_CPU = SUM(UIID_64(I, J, K, 1:NBANDS))
            NUM_UII = NUM_UII + (U_GPU - U_CPU)**2
            DEN_UII = DEN_UII + U_CPU**2
         ENDDO
      ENDDO
   ENDDO
   L2_UII = SQRT(NUM_UII / MAX(DEN_UII, 1.E-30_EB))

   WRITE(OUTPUT_UNIT,'(A,I0,A,I0,A,I0,A,I0,A)') &
      ' [SWG-10 ', NX, '^3 x 10 bands x ', N_ANGLES, ' angles (', &
      NBANDS*(N_ANGLES/8), ' streams/cell)]'
   IF (RUN_SERIAL_GRAY) THEN
      WRITE(OUTPUT_UNIT,'(A,F9.2,A,F9.2,A)') &
         '   1-Band Gray CPU (1T / OMP) : ', GRAY_CPU1_MS, ' ms / ', GRAY_OMP_MS, ' ms'
   ELSE
      WRITE(OUTPUT_UNIT,'(A,F9.2,A)') &
         '   1-Band Gray CPU (OMP)      : ', GRAY_OMP_MS, ' ms'
   ENDIF
   WRITE(OUTPUT_UNIT,'(A,F9.2,A)') &
      '   10-Band SWG-10 CPU (OMP)   : ', SWG_OMP_MS, ' ms'
   WRITE(OUTPUT_UNIT,'(A,F9.2,A,F9.2,A,F6.2,A,F6.2,A)') &
      '   10-Band SWG-10 Metal GPU   : ', GPU_WALL_MS, ' ms (GPU HW: ', GPU_HW_MS, &
      ' ms) => ', SWG_OMP_MS / GPU_WALL_MS, 'x vs SWG-10 OMP, ', &
      GRAY_OMP_MS / GPU_WALL_MS, 'x FASTER than 1-Band Gray OMP!'
   WRITE(OUTPUT_UNIT,'(A,ES10.3,A,ES10.3)') &
      '   Parity L2(UIID_10band)     : ', L2_UIID, ' | L2(UII_total): ', L2_UII

   CALL GPU_FREE_SHARED_PTR(P_EXT)
   CALL GPU_FREE_SHARED_PTR(P_SRC)
   CALL GPU_FREE_SHARED_PTR(P_UIID)
   CALL GPU_FREE_SHARED_PTR(P_MSK)
   CALL GPU_FREE_SHARED_PTR(P_DX)
   CALL GPU_FREE_SHARED_PTR(P_DY)
   CALL GPU_FREE_SHARED_PTR(P_DZ)
   CALL GPU_FREE_SHARED_PTR(P_DLX)
   CALL GPU_FREE_SHARED_PTR(P_DLY)
   CALL GPU_FREE_SHARED_PTR(P_DLZ)
   CALL GPU_FREE_SHARED_PTR(P_RSA)
   CALL GPU_FREE_SHARED_PTR(P_BND)
   DEALLOCATE(EXT_64, SRC_64, UIID_64, EXT_GRAY, SRC_GRAY, UIID_GRAY)
   DEALLOCATE(DX_64, DY_64, DZ_64, DLX_64, DLY_64, DLZ_64, RSA_64, BND_64, BND_GRAY)
END SUBROUTINE RUN_SWG10_BENCH

! =============================================================================
! Benchmark 2A: Exact Analytical View-Factor Verification for rPMC (r/D = 4)
! Differential target patch at (x=4.0, y=2.0, z=2.0) facing -X toward a
! 1.0 m x 1.0 m hot blackbody panel at x_panel = 0.25 m (distance L = 3.75 m).
! Exact parallel differential-to-rectangle view factor (4 equal quadrants a x b):
!   F = (2 / pi) * [ (X/sqrt(1+X^2))*atan(Y/sqrt(1+X^2))
!                  + (Y/sqrt(1+Y^2))*atan(X/sqrt(1+Y^2)) ]
!   with X = (W/2)/L, Y = (H/2)/L.
! =============================================================================
PURE REAL(EB) FUNCTION HOTTEL_CORNER_G(U, V, L)
   REAL(EB), INTENT(IN) :: U, V, L
   REAL(EB) :: AU, AV
   AU = SQRT(L*L + U*U)
   AV = SQRT(L*L + V*V)
   HOTTEL_CORNER_G = (0.5_EB / PI) * ((U / AU) * ATAN(V / AU) + (V / AV) * ATAN(U / AV))
END FUNCTION HOTTEL_CORNER_G

SUBROUTINE RUN_RPMC_ANALYTICAL_VIEWFACTOR(Q_EXACT, Q_GPU, REL_ERR)
   REAL(EB), INTENT(OUT) :: Q_EXACT, Q_GPU, REL_ERR

   ! 8x8 = 64 target facade patches on the x = 4.0 m wall facing a centered
   ! 9x9-cell hot blackbody emitter slab (T = 1200 K, front face x = 2*dx, r/D ~ 3.45).
   ! Verifies BOTH the 2D spatial facade heat-flux profile and integrated facade power
   ! against the exact analytical differential-to-rectangle Hottel view-factor formula.
   INTEGER, PARAMETER :: NX = 33, NY = 33, NZ = 33, NB = 1, NT = 64, NRAYS = 8192
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: XG(:), YG(:), ZG(:), EXT(:,:,:,:), SRC(:,:,:,:)
   INTEGER(C_INT), POINTER, CONTIGUOUS :: MSK(:,:,:), TIJK(:,:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: BND(:,:), TPOS(:,:), TNRM(:,:), INRAD(:,:), QRAD(:)
   TYPE(C_PTR) :: P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12
   INTEGER :: I, J, K, IW, JJ, KK
   REAL(EB) :: DX_C, T_EMIT, L_DIST, Y1_E, Y2_E, Z1_E, Z2_E, YP, ZP, F_IJ
   REAL(EB) :: Q_EXACT_ARR(NT), L2_NUM, L2_DEN
   LOGICAL :: RAN_GPU

   DX_C   = 4.0_EB / REAL(NX, EB)
   T_EMIT = 1200._EB

   CALL GPU_ALLOC_SHARED_F32_1D(NX + 1, XG, P1)
   CALL GPU_ALLOC_SHARED_F32_1D(NY + 1, YG, P2)
   CALL GPU_ALLOC_SHARED_F32_1D(NZ + 1, ZG, P3)
   CALL GPU_ALLOC_SHARED_F32_4D(NX, NY, NZ, NB, EXT, P4)
   CALL GPU_ALLOC_SHARED_F32_4D(NX, NY, NZ, NB, SRC, P5)
   CALL GPU_ALLOC_SHARED_I32_3D(NX, NY, NZ, MSK, P6)
   CALL GPU_ALLOC_SHARED_F32_2D(6, NB, BND, P7)
   CALL GPU_ALLOC_SHARED_F32_2D(3, NT, TPOS, P8)
   CALL GPU_ALLOC_SHARED_F32_2D(3, NT, TNRM, P9)
   CALL GPU_ALLOC_SHARED_I32_2D(3, NT, TIJK, P10)
   CALL GPU_ALLOC_SHARED_F32_2D(NT, NB, INRAD, P11)
   CALL GPU_ALLOC_SHARED_F32_1D(NT, QRAD, P12)

   DO I = 0, NX
      XG(I + 1) = REAL(REAL(I, EB) * DX_C, C_FLOAT)
      YG(I + 1) = REAL(REAL(I, EB) * DX_C, C_FLOAT)
      ZG(I + 1) = REAL(REAL(I, EB) * DX_C, C_FLOAT)
   ENDDO

   EXT = 0._C_FLOAT
   SRC = 0._C_FLOAT
   MSK = 0_C_INT
   BND = 0._C_FLOAT

   ! Centered 9x9 solid hot emitter slab at i=2 (front face x = 2*DX_C), j=13..21, k=13..21
   DO K = 13, 21
      DO J = 13, 21
         MSK(2, J, K)    = 1_C_INT
         SRC(2, J, K, 1) = REAL(SIGMA * T_EMIT**4 / PI, C_FLOAT)
      ENDDO
   ENDDO

   L_DIST = 4.0_EB - 2._EB * DX_C
   Y1_E   = 12._EB * DX_C
   Y2_E   = 21._EB * DX_C
   Z1_E   = 12._EB * DX_C
   Z2_E   = 21._EB * DX_C

   IW = 0
   DO KK = 13, 20
      DO JJ = 13, 20
         IW = IW + 1
         YP = (REAL(JJ, EB) - 0.5_EB) * DX_C
         ZP = (REAL(KK, EB) - 0.5_EB) * DX_C
         TPOS(1:3, IW) = [REAL(4.0_EB - 1.E-5_EB, C_FLOAT), REAL(YP, C_FLOAT), REAL(ZP, C_FLOAT)]
         TNRM(1:3, IW) = [-1._C_FLOAT, 0._C_FLOAT, 0._C_FLOAT]
         TIJK(1:3, IW) = [INT(NX - 1, C_INT), INT(JJ - 1, C_INT), INT(KK - 1, C_INT)]

         F_IJ = HOTTEL_CORNER_G(Y2_E - YP, Z2_E - ZP, L_DIST) &
              - HOTTEL_CORNER_G(Y1_E - YP, Z2_E - ZP, L_DIST) &
              - HOTTEL_CORNER_G(Y2_E - YP, Z1_E - ZP, L_DIST) &
              + HOTTEL_CORNER_G(Y1_E - YP, Z1_E - ZP, L_DIST)
         Q_EXACT_ARR(IW) = F_IJ * SIGMA * T_EMIT**4
      ENDDO
   ENDDO

   CALL GPU_TARGET_REVERSE_PMC(NX, NY, NZ, NT, NRAYS, NB, 42, .TRUE., &
      XG, YG, ZG, EXT, SRC, MSK, BND, TPOS, TNRM, TIJK, INRAD, QRAD, &
      USE_METAL=.TRUE., RAN_ON_GPU=RAN_GPU)
   IF (.NOT. RAN_GPU) STOP 4

   Q_EXACT = SUM(Q_EXACT_ARR) / REAL(NT, EB)
   Q_GPU   = SUM(REAL(QRAD(1:NT), EB)) / REAL(NT, EB)
   L2_NUM  = SUM((REAL(QRAD(1:NT), EB) - Q_EXACT_ARR)**2)
   L2_DEN  = SUM(Q_EXACT_ARR**2)
   REL_ERR = ABS(Q_GPU - Q_EXACT) / Q_EXACT

   WRITE(OUTPUT_UNIT,'(A)') ' [rPMC Exact Analytical View-Factor Check (64 Facade Patches, r/D = 3.45)]'
   WRITE(OUTPUT_UNIT,'(A,F10.4,A,F10.4,A,ES10.3,A,ES10.3)') &
      '   Mean Exact F_12*sigma*T^4  : ', Q_EXACT, ' W/m2 | Metal GPU rPMC: ', Q_GPU, &
      ' W/m2 | Mean Err: ', REL_ERR, ' | Spatial L2: ', SQRT(L2_NUM / L2_DEN)

   CALL GPU_FREE_SHARED_PTR(P1); CALL GPU_FREE_SHARED_PTR(P2); CALL GPU_FREE_SHARED_PTR(P3)
   CALL GPU_FREE_SHARED_PTR(P4); CALL GPU_FREE_SHARED_PTR(P5); CALL GPU_FREE_SHARED_PTR(P6)
   CALL GPU_FREE_SHARED_PTR(P7); CALL GPU_FREE_SHARED_PTR(P8); CALL GPU_FREE_SHARED_PTR(P9)
   CALL GPU_FREE_SHARED_PTR(P10); CALL GPU_FREE_SHARED_PTR(P11); CALL GPU_FREE_SHARED_PTR(P12)
END SUBROUTINE RUN_RPMC_ANALYTICAL_VIEWFACTOR

! =============================================================================
! Benchmark 2B: Full 10-Band Absorbing/Emitting Plume rPMC
! 4,096 facade target cells x 256 rays x 10 bands = 10,485,760 band-rays
! =============================================================================
SUBROUTINE RUN_RPMC_PLUME_BENCH(CPU1_MS, OMP_MS, GPU_WALL_MS, GPU_HW_MS, &
                                L2_BAND, L2_TOT, MRAYS_SEC, MBANDRAYS_SEC)
   REAL(EB), INTENT(OUT) :: CPU1_MS, OMP_MS, GPU_WALL_MS, GPU_HW_MS
   REAL(EB), INTENT(OUT) :: L2_BAND, L2_TOT, MRAYS_SEC, MBANDRAYS_SEC

   INTEGER, PARAMETER :: NX = 64, NY = 64, NZ = 64, NBANDS = 10
   INTEGER, PARAMETER :: N_TARGETS = 4096, N_RAYS = 256, N_GPU_ITERS = 10
   REAL(EB), PARAMETER :: SWG_W(10) = [ &
      0.220_EB, 0.185_EB, 0.155_EB, 0.130_EB, 0.105_EB, &
      0.080_EB, 0.055_EB, 0.035_EB, 0.022_EB, 0.013_EB ]
   REAL(EB), PARAMETER :: SWG_K(10) = [ &
      0.05_EB, 0.14_EB, 0.35_EB, 0.80_EB, 1.75_EB, &
      3.50_EB, 7.00_EB, 13.0_EB, 23.0_EB, 40.0_EB ]

   REAL(C_FLOAT), POINTER, CONTIGUOUS :: XG(:), YG(:), ZG(:), EXT_F32(:,:,:,:), SRC_F32(:,:,:,:)
   INTEGER(C_INT), POINTER, CONTIGUOUS :: MSK_I32(:,:,:), TIJK(:,:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: BND_F32(:,:), TPOS_F32(:,:), TNRM_F32(:,:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: INRAD_F32(:,:), QRAD_F32(:)
   TYPE(C_PTR) :: P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12

   REAL(EB), ALLOCATABLE :: XG64(:), YG64(:), ZG64(:), EXT64(:,:,:,:), SRC64(:,:,:,:)
   REAL(EB), ALLOCATABLE :: BND64(:,:), TPOS64(:,:), TNRM64(:,:), INRAD64(:,:), QRAD64(:)

   INTEGER :: I, J, K, B, IW, ITER
   INTEGER(INT64) :: ZC_DUM, SC_DUM
   REAL(EB) :: DX_C, XC, YC, ZC, R2_P, T_GAS, T0, T1, HW_SUM, TMP_HW
   LOGICAL :: RAN_GPU

   DX_C = 3.2_EB / REAL(NX, EB)

   CALL GPU_ALLOC_SHARED_F32_1D(NX + 1,             XG,        P1)
   CALL GPU_ALLOC_SHARED_F32_1D(NY + 1,             YG,        P2)
   CALL GPU_ALLOC_SHARED_F32_1D(NZ + 1,             ZG,        P3)
   CALL GPU_ALLOC_SHARED_F32_4D(NX, NY, NZ, NBANDS, EXT_F32,   P4)
   CALL GPU_ALLOC_SHARED_F32_4D(NX, NY, NZ, NBANDS, SRC_F32,   P5)
   CALL GPU_ALLOC_SHARED_I32_3D(NX, NY, NZ,         MSK_I32,   P6)
   CALL GPU_ALLOC_SHARED_F32_2D(6, NBANDS,          BND_F32,   P7)
   CALL GPU_ALLOC_SHARED_F32_2D(3, N_TARGETS,       TPOS_F32,  P8)
   CALL GPU_ALLOC_SHARED_F32_2D(3, N_TARGETS,       TNRM_F32,  P9)
   CALL GPU_ALLOC_SHARED_I32_2D(3, N_TARGETS,       TIJK,      P10)
   CALL GPU_ALLOC_SHARED_F32_2D(N_TARGETS, NBANDS,  INRAD_F32, P11)
   CALL GPU_ALLOC_SHARED_F32_1D(N_TARGETS,          QRAD_F32,  P12)

   ALLOCATE(XG64(0:NX), YG64(0:NY), ZG64(0:NZ))
   ALLOCATE(EXT64(NX,NY,NZ,NBANDS), SRC64(NX,NY,NZ,NBANDS), BND64(6,NBANDS))
   ALLOCATE(TPOS64(3,N_TARGETS), TNRM64(3,N_TARGETS), INRAD64(N_TARGETS,NBANDS), QRAD64(N_TARGETS))

   DO I = 0, NX
      XG64(I) = REAL(I, EB) * DX_C
      YG64(I) = REAL(I, EB) * DX_C
      ZG64(I) = REAL(I, EB) * DX_C
      XG(I + 1) = REAL(XG64(I), C_FLOAT)
      YG(I + 1) = REAL(YG64(I), C_FLOAT)
      ZG(I + 1) = REAL(ZG64(I), C_FLOAT)
   ENDDO

   DO B = 1, NBANDS
      BND64(1:6, B)   = SWG_W(B) * (SIGMA * 300._EB**4 / PI)
      BND_F32(1:6, B) = REAL(BND64(1:6, B), C_FLOAT)
   ENDDO

   !$OMP PARALLEL DO COLLAPSE(2) SCHEDULE(STATIC) PRIVATE(I, J, K, B, XC, YC, ZC, R2_P, T_GAS)
   DO K = 1, NZ
      DO J = 1, NY
         DO I = 1, NX
            XC = (REAL(I, EB) - 0.5_EB) * DX_C - 1.6_EB
            YC = (REAL(J, EB) - 0.5_EB) * DX_C - 1.6_EB
            ZC = (REAL(K, EB) - 0.5_EB) * DX_C
            MSK_I32(I, J, K) = 0_C_INT
            R2_P  = (XC**2 + YC**2) / (0.35_EB + 0.10_EB * ZC)**2
            T_GAS = 300._EB + 1100._EB * EXP(-R2_P) * EXP(-0.25_EB * (ZC - 1.0_EB)**2)
            DO B = 1, NBANDS
               EXT64(I, J, K, B)   = SWG_K(B) * (0.05_EB + 0.95_EB * EXP(-0.8_EB * R2_P))
               SRC64(I, J, K, B)   = 4._EB * EXT64(I, J, K, B) * SWG_W(B) * SIGMA * T_GAS**4
               EXT_F32(I, J, K, B) = REAL(EXT64(I, J, K, B), C_FLOAT)
               SRC_F32(I, J, K, B) = REAL(SRC64(I, J, K, B), C_FLOAT)
            ENDDO
         ENDDO
      ENDDO
   ENDDO
   !$OMP END PARALLEL DO

   ! 4,096 target facade wall patches covering the entire +X facade (64 x 64 cells)
   IW = 0
   DO K = 1, NZ
      DO J = 1, NY
         IW = IW + 1
         TPOS64(1, IW) = 3.2_EB - 1.E-5_EB
         TPOS64(2, IW) = (REAL(J, EB) - 0.5_EB) * DX_C
         TPOS64(3, IW) = (REAL(K, EB) - 0.5_EB) * DX_C
         TNRM64(1:3, IW) = [-1._EB, 0._EB, 0._EB]
         TPOS_F32(1:3, IW) = REAL(TPOS64(1:3, IW), C_FLOAT)
         TNRM_F32(1:3, IW) = REAL(TNRM64(1:3, IW), C_FLOAT)
         TIJK(1:3, IW)     = [INT(NX - 1, C_INT), INT(J - 1, C_INT), INT(K - 1, C_INT)]
      ENDDO
   ENDDO

   ! 1-thread CPU reference
   CALL OMP_SET_NUM_THREADS(1)
   T0 = OMP_GET_WTIME()
   CALL CPU_TARGET_REVERSE_PMC_FP64(NX, NY, NZ, N_TARGETS, N_RAYS, NBANDS, 1337, .TRUE., &
      XG64, YG64, ZG64, EXT64, SRC64, MSK_I32, BND64, TPOS64, TNRM64, TIJK, INRAD64, QRAD64)
   T1 = OMP_GET_WTIME()
   CPU1_MS = (T1 - T0) * 1000._EB
   CALL OMP_SET_NUM_THREADS(MAX_OMP_THREADS)

   ! 18-thread OpenMP CPU reference
   CALL CPU_TARGET_REVERSE_PMC_FP64(NX, NY, NZ, N_TARGETS, N_RAYS, NBANDS, 1337, .TRUE., &
      XG64, YG64, ZG64, EXT64, SRC64, MSK_I32, BND64, TPOS64, TNRM64, TIJK, INRAD64, QRAD64)
   T0 = OMP_GET_WTIME()
   DO ITER = 1, 3
      CALL CPU_TARGET_REVERSE_PMC_FP64(NX, NY, NZ, N_TARGETS, N_RAYS, NBANDS, 1337, .TRUE., &
         XG64, YG64, ZG64, EXT64, SRC64, MSK_I32, BND64, TPOS64, TNRM64, TIJK, INRAD64, QRAD64)
   ENDDO
   T1 = OMP_GET_WTIME()
   OMP_MS = ((T1 - T0) / 3._EB) * 1000._EB

   ! Apple M5 Pro Metal GPU (warm-up + N_GPU_ITERS timed)
   CALL GPU_TARGET_REVERSE_PMC(NX, NY, NZ, N_TARGETS, N_RAYS, NBANDS, 1337, .TRUE., &
      XG, YG, ZG, EXT_F32, SRC_F32, MSK_I32, BND_F32, TPOS_F32, TNRM_F32, TIJK, INRAD_F32, QRAD_F32, &
      USE_METAL=.TRUE., RAN_ON_GPU=RAN_GPU)
   IF (.NOT. RAN_GPU) STOP 5

   HW_SUM = 0._EB
   T0 = OMP_GET_WTIME()
   DO ITER = 1, N_GPU_ITERS
      CALL GPU_TARGET_REVERSE_PMC(NX, NY, NZ, N_TARGETS, N_RAYS, NBANDS, 1337, .TRUE., &
         XG, YG, ZG, EXT_F32, SRC_F32, MSK_I32, BND_F32, TPOS_F32, TNRM_F32, TIJK, INRAD_F32, QRAD_F32, &
         USE_METAL=.TRUE., RAN_ON_GPU=RAN_GPU)
      CALL GPU_BRIDGE_GET_TELEMETRY(ZC_DUM, SC_DUM, TMP_HW)
      HW_SUM = HW_SUM + TMP_HW
   ENDDO
   T1 = OMP_GET_WTIME()
   GPU_WALL_MS = ((T1 - T0) / REAL(N_GPU_ITERS, EB)) * 1000._EB
   GPU_HW_MS   = HW_SUM / REAL(N_GPU_ITERS, EB)

   L2_BAND = REL_L2_1D(INRAD_F32, INRAD64, N_TARGETS * NBANDS)
   L2_TOT  = REL_L2_1D(QRAD_F32,  QRAD64,  N_TARGETS)

   MRAYS_SEC     = (REAL(N_TARGETS, EB) * REAL(N_RAYS, EB) / 1.E6_EB) / (GPU_WALL_MS / 1000._EB)
   MBANDRAYS_SEC = MRAYS_SEC * REAL(NBANDS, EB)

   WRITE(OUTPUT_UNIT,'(A)') ' [rPMC 4,096 Facade Targets x 256 Rays x 10 Bands (10.49M Band-Rays)]'
   WRITE(OUTPUT_UNIT,'(A,F9.2,A,F9.2,A)') &
      '   CPU (1-Thread / 18T OMP)   : ', CPU1_MS, ' ms / ', OMP_MS, ' ms'
   WRITE(OUTPUT_UNIT,'(A,F9.2,A,F9.2,A,F6.2,A,F6.2,A)') &
      '   Apple M5 Pro Metal GPU     : ', GPU_WALL_MS, ' ms (GPU HW: ', GPU_HW_MS, &
      ' ms) => ', CPU1_MS / GPU_WALL_MS, 'x vs 1T, ', OMP_MS / GPU_WALL_MS, 'x vs OMP!'
   WRITE(OUTPUT_UNIT,'(A,F9.2,A,F10.2,A)') &
      '   GPU Ray Throughput         : ', MRAYS_SEC, ' M geom-rays/s (', MBANDRAYS_SEC, ' M band-rays/s)'
   WRITE(OUTPUT_UNIT,'(A,ES10.3,A,ES10.3)') &
      '   Parity L2(INRAD_10band)    : ', L2_BAND, ' | L2(Q_RAD_IN): ', L2_TOT

   CALL GPU_FREE_SHARED_PTR(P1); CALL GPU_FREE_SHARED_PTR(P2); CALL GPU_FREE_SHARED_PTR(P3)
   CALL GPU_FREE_SHARED_PTR(P4); CALL GPU_FREE_SHARED_PTR(P5); CALL GPU_FREE_SHARED_PTR(P6)
   CALL GPU_FREE_SHARED_PTR(P7); CALL GPU_FREE_SHARED_PTR(P8); CALL GPU_FREE_SHARED_PTR(P9)
   CALL GPU_FREE_SHARED_PTR(P10); CALL GPU_FREE_SHARED_PTR(P11); CALL GPU_FREE_SHARED_PTR(P12)
   DEALLOCATE(XG64, YG64, ZG64, EXT64, SRC64, BND64, TPOS64, TNRM64, INRAD64, QRAD64)
END SUBROUTINE RUN_RPMC_PLUME_BENCH

! =============================================================================
! Benchmark 3: Batched SoA 1D Solid Pyrolysis + Crank-Nicolson Thomas Solver
! 65,536 pyrolyzing wood & PMMA wall/ceiling cells x 24 interior depth nodes
! =============================================================================
SUBROUTINE RUN_PYRO_THOMAS_BENCH(CPU1_MS, OMP_MS, GPU_WALL_MS, GPU_HW_MS, &
                                 L2_TMP, L2_TMPF, L2_RHO, L2_MDOT, FALLBACK_L2)
   REAL(EB), INTENT(OUT) :: CPU1_MS, OMP_MS, GPU_WALL_MS, GPU_HW_MS
   REAL(EB), INTENT(OUT) :: L2_TMP, L2_TMPF, L2_RHO, L2_MDOT, FALLBACK_L2

   INTEGER, PARAMETER :: N_WALLS = 65536, NWP = 24, N_MATL = 3
   INTEGER, PARAMETER :: N_SUBSTEPS = 50, N_GPU_ITERS = 10
   REAL(EB), PARAMETER :: THICK = 0.024_EB, DT_SUB = 0.05_EB
   REAL(EB), PARAMETER :: TMP_MIN_V = 200._EB, TMP_MAX_V = 3000._EB

   TYPE(GPU_MATL_PROP_TYPE) :: MATLS(N_MATL)

   REAL(C_FLOAT), POINTER, CONTIGUOUS :: TMP_F32(:,:), RHO_F32(:,:,:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: QRAD_IN_F32(:), TGF_F32(:), HTCF_F32(:), EPS_F32(:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: TGB_F32(:), HTCB_F32(:)
   INTEGER(C_INT), POINTER, CONTIGUOUS :: BACK_I32(:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: DXS_F32(:), RDXS_F32(:), RDXNS_F32(:), WGTS_F32(:)
   REAL(C_FLOAT), POINTER, CONTIGUOUS :: TF_F32(:), TB_F32(:), QROUT_F32(:), QCON_F32(:), MDOT_F32(:)
   TYPE(C_PTR) :: P_TMP, P_RHO, P_QIN, P_TGF, P_HF, P_EPS, P_TGB, P_HB, P_BK
   TYPE(C_PTR) :: P_DXS, P_RDXS, P_RDXNS, P_WGT, P_TF, P_TB, P_QRO, P_QC, P_MD

   REAL(EB), ALLOCATABLE :: INIT_TMP(:,:), INIT_RHO(:,:,:)
   REAL(EB), ALLOCATABLE :: TMP64(:,:), RHO64(:,:,:)
   REAL(EB), ALLOCATABLE :: QRAD_IN64(:), TGF64(:), HTCF64(:), EPS64(:), TGB64(:), HTCB64(:)
   REAL(EB), ALLOCATABLE :: DXS64(:), RDXS64(:), RDXNS64(:), WGTS64(:), X_S(:), X_C(:)
   REAL(EB), ALLOCATABLE :: TF64(:), TB64(:), QROUT64(:), QCON64(:), MDOT64(:)
   REAL(C_FLOAT), ALLOCATABLE :: TMP_FB(:,:), RHO_FB(:,:,:), TF_FB(:), TB_FB(:), QRO_FB(:), QC_FB(:), MD_FB(:)

   INTEGER :: IW, I, ITER, NF_SMALL
   INTEGER(INT64) :: ZC_DUM, SC_DUM
   REAL(EB) :: DXF, DXB, S_FRAC, T_SURF_INIT, DEPTH_FRAC, T0, T1, HW_SUM, TMP_HW, MWALLSTEPS_SEC
   LOGICAL :: RAN_GPU

   ! Material 1: Virgin Wood (endothermic pyrolysis -> 22% Char + 78% Pyrolysate gas)
   MATLS(1)%RHO_REF       = 520._EB
   MATLS(1)%K_S0          = 0.13_EB
   MATLS(1)%K_S_SLOPE     = 0.00018_EB
   MATLS(1)%C_S0          = 1350._EB
   MATLS(1)%C_S_SLOPE     = 1.8_EB
   MATLS(1)%A_PYRO        = 1.25E8_EB
   MATLS(1)%E_PYRO        = 1.25E8_EB     ! E/R0 ~ 15,034 K (active pyrolysis at 580-720 K)
   MATLS(1)%N_S_PYRO      = 1.0_EB
   MATLS(1)%NU_CHAR       = 0.22_EB
   MATLS(1)%NU_GAS        = 0.78_EB
   MATLS(1)%H_R_PYRO      = 4.20E5_EB     ! 420 kJ/kg endothermic heat of pyrolysis
   MATLS(1)%CHAR_MATL_IDX = 3

   ! Material 2: Virgin PMMA (non-charring polymer -> 100% monomer gas)
   MATLS(2)%RHO_REF       = 1180._EB
   MATLS(2)%K_S0          = 0.19_EB
   MATLS(2)%K_S_SLOPE     = 0.00010_EB
   MATLS(2)%C_S0          = 1420._EB
   MATLS(2)%C_S_SLOPE     = 1.6_EB
   MATLS(2)%A_PYRO        = 8.50E8_EB
   MATLS(2)%E_PYRO        = 1.32E8_EB     ! E/R0 ~ 15,876 K
   MATLS(2)%N_S_PYRO      = 1.0_EB
   MATLS(2)%NU_CHAR       = 0.0_EB
   MATLS(2)%NU_GAS        = 1.0_EB
   MATLS(2)%H_R_PYRO      = 8.40E5_EB     ! 840 kJ/kg
   MATLS(2)%CHAR_MATL_IDX = 0

   ! Material 3: Porous Carbonaceous Char Residue
   MATLS(3)%RHO_REF       = 140._EB
   MATLS(3)%K_S0          = 0.09_EB
   MATLS(3)%K_S_SLOPE     = 0.00035_EB
   MATLS(3)%C_S0          = 1050._EB
   MATLS(3)%C_S_SLOPE     = 0.9_EB
   MATLS(3)%A_PYRO        = 0._EB
   MATLS(3)%E_PYRO        = 0._EB
   MATLS(3)%N_S_PYRO      = 1.0_EB
   MATLS(3)%NU_CHAR       = 0._EB
   MATLS(3)%NU_GAS        = 0._EB
   MATLS(3)%H_R_PYRO      = 0._EB
   MATLS(3)%CHAR_MATL_IDX = 0

   CALL GPU_ALLOC_SHARED_F32_2D_LB0(N_WALLS, NWP + 1,   TMP_F32,     P_TMP)
   CALL GPU_ALLOC_SHARED_F32_3D(N_WALLS, NWP, N_MATL,   RHO_F32,     P_RHO)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                QRAD_IN_F32, P_QIN)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                TGF_F32,     P_TGF)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                HTCF_F32,    P_HF)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                EPS_F32,     P_EPS)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                TGB_F32,     P_TGB)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                HTCB_F32,    P_HB)
   CALL GPU_ALLOC_SHARED_I32_1D(N_WALLS,                BACK_I32,    P_BK)
   CALL GPU_ALLOC_SHARED_F32_1D(NWP,                    DXS_F32,     P_DXS)
   CALL GPU_ALLOC_SHARED_F32_1D(NWP,                    RDXS_F32,    P_RDXS)
   CALL GPU_ALLOC_SHARED_F32_1D(NWP + 1,                RDXNS_F32,   P_RDXNS)
   CALL GPU_ALLOC_SHARED_F32_1D(NWP - 1,                WGTS_F32,    P_WGT)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                TF_F32,      P_TF)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                TB_F32,      P_TB)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                QROUT_F32,   P_QRO)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                QCON_F32,    P_QC)
   CALL GPU_ALLOC_SHARED_F32_1D(N_WALLS,                MDOT_F32,    P_MD)

   ALLOCATE(INIT_TMP(1:N_WALLS, 0:NWP+1), INIT_RHO(1:N_WALLS, 1:NWP, 1:N_MATL))
   ALLOCATE(TMP64(1:N_WALLS, 0:NWP+1), RHO64(1:N_WALLS, 1:NWP, 1:N_MATL))
   ALLOCATE(QRAD_IN64(N_WALLS), TGF64(N_WALLS), HTCF64(N_WALLS), EPS64(N_WALLS))
   ALLOCATE(TGB64(N_WALLS), HTCB64(N_WALLS))
   ALLOCATE(DXS64(1:NWP), RDXS64(1:NWP), RDXNS64(0:NWP), WGTS64(1:NWP-1), X_S(0:NWP), X_C(0:NWP+1))
   ALLOCATE(TF64(N_WALLS), TB64(N_WALLS), QROUT64(N_WALLS), QCON64(N_WALLS), MDOT64(N_WALLS))

   ! Stretched 1D solid mesh (finer near front heated surface, matching FDS STRETCH_FACTOR)
   X_S(0) = 0._EB
   DO I = 1, NWP
      S_FRAC = REAL(I, EB) / REAL(NWP, EB)
      X_S(I) = THICK * (0.35_EB * S_FRAC + 0.65_EB * S_FRAC**1.6_EB)
      DXS64(I)  = X_S(I) - X_S(I - 1)
      RDXS64(I) = 1._EB / DXS64(I)
      X_C(I)    = 0.5_EB * (X_S(I - 1) + X_S(I))
   ENDDO
   X_C(0)     = -X_C(1)
   X_C(NWP+1) = THICK + (THICK - X_C(NWP))
   DXF        = X_C(1) - X_C(0)
   DXB        = X_C(NWP+1) - X_C(NWP)
   DO I = 0, NWP
      RDXNS64(I) = 1._EB / (X_C(I + 1) - X_C(I))
      RDXNS_F32(I + 1) = REAL(RDXNS64(I), C_FLOAT)
   ENDDO
   DO I = 1, NWP - 1
      WGTS64(I) = 0.5_EB * DXS64(I) * RDXNS64(I)
      WGTS_F32(I) = REAL(WGTS64(I), C_FLOAT)
   ENDDO
   DXS_F32  = REAL(DXS64,  C_FLOAT)
   RDXS_F32 = REAL(RDXS64, C_FLOAT)

   ! Initialize 65,536 pyrolyzing wood & PMMA walls with active fire thermal exposure
   !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(IW, I, S_FRAC, T_SURF_INIT, DEPTH_FRAC)
   DO IW = 1, N_WALLS
      S_FRAC       = REAL(IW - 1, EB) / REAL(N_WALLS - 1, EB)
      QRAD_IN64(IW)= 30000._EB + 55000._EB * (0.5_EB + 0.5_EB * SIN(17._EB * S_FRAC)) ! 30-85 kW/m2
      TGF64(IW)    = 650._EB   + 550._EB   * S_FRAC                                   ! 650-1200 K
      HTCF64(IW)   = 12._EB    + 18._EB    * (1._EB - S_FRAC)
      EPS64(IW)    = 0.88_EB   + 0.08_EB   * S_FRAC
      TGB64(IW)    = 300._EB
      HTCB64(IW)   = 8._EB
      BACK_I32(IW) = MERGE(1_C_INT, 0_C_INT, MOD(IW, 2) == 0)

      QRAD_IN_F32(IW) = REAL(QRAD_IN64(IW), C_FLOAT)
      TGF_F32(IW)     = REAL(TGF64(IW),     C_FLOAT)
      HTCF_F32(IW)    = REAL(HTCF64(IW),    C_FLOAT)
      EPS_F32(IW)     = REAL(EPS64(IW),     C_FLOAT)
      TGB_F32(IW)     = REAL(TGB64(IW),     C_FLOAT)
      HTCB_F32(IW)    = REAL(HTCB64(IW),    C_FLOAT)

      T_SURF_INIT = 560._EB + 130._EB * S_FRAC ! Active pyrolysis thermal front (560-690 K)
      DO I = 1, NWP
         DEPTH_FRAC = X_C(I) / THICK
         INIT_TMP(IW, I) = 300._EB + (T_SURF_INIT - 300._EB) * EXP(-3.8_EB * DEPTH_FRAC)
         IF (MOD(IW, 3) /= 0) THEN
            ! Wood wall (with thin partially charred surface layer)
            INIT_RHO(IW, I, 1) = 520._EB * (1._EB - 0.15_EB * EXP(-8._EB * DEPTH_FRAC))
            INIT_RHO(IW, I, 2) = 0._EB
            INIT_RHO(IW, I, 3) = 520._EB * 0.22_EB * 0.15_EB * EXP(-8._EB * DEPTH_FRAC)
         ELSE
            ! PMMA wall
            INIT_RHO(IW, I, 1) = 0._EB
            INIT_RHO(IW, I, 2) = 1180._EB
            INIT_RHO(IW, I, 3) = 0._EB
         ENDIF
      ENDDO
      INIT_TMP(IW, 0)       = 2._EB * T_SURF_INIT - INIT_TMP(IW, 1)
      INIT_TMP(IW, NWP + 1) = 2._EB * 300._EB     - INIT_TMP(IW, NWP)
   ENDDO
   !$OMP END PARALLEL DO

   ! 1-Thread Serial CPU Baseline
   TMP64 = INIT_TMP
   RHO64 = INIT_RHO
   CALL OMP_SET_NUM_THREADS(1)
   T0 = OMP_GET_WTIME()
   CALL CPU_WALL_PYROLYSIS_THOMAS_SOA_FP64( &
      N_WALLS, NWP, N_MATL, N_SUBSTEPS, DT_SUB, DXF, DXB, TMP_MIN_V, TMP_MAX_V, &
      TMP64, RHO64, QRAD_IN64, TGF64, HTCF64, EPS64, TGB64, HTCB64, BACK_I32, &
      DXS64, RDXS64, RDXNS64, WGTS64, MATLS, TF64, TB64, QROUT64, QCON64, MDOT64)
   T1 = OMP_GET_WTIME()
   CPU1_MS = (T1 - T0) * 1000._EB
   CALL OMP_SET_NUM_THREADS(MAX_OMP_THREADS)

   ! 18-Thread OpenMP SIMD CPU Reference (warm-up + 3 timed runs)
   TMP64 = INIT_TMP
   RHO64 = INIT_RHO
   CALL CPU_WALL_PYROLYSIS_THOMAS_SOA_FP64( &
      N_WALLS, NWP, N_MATL, N_SUBSTEPS, DT_SUB, DXF, DXB, TMP_MIN_V, TMP_MAX_V, &
      TMP64, RHO64, QRAD_IN64, TGF64, HTCF64, EPS64, TGB64, HTCB64, BACK_I32, &
      DXS64, RDXS64, RDXNS64, WGTS64, MATLS, TF64, TB64, QROUT64, QCON64, MDOT64)

   OMP_MS = 0._EB
   DO ITER = 1, 3
      TMP64 = INIT_TMP
      RHO64 = INIT_RHO
      T0 = OMP_GET_WTIME()
      CALL CPU_WALL_PYROLYSIS_THOMAS_SOA_FP64( &
         N_WALLS, NWP, N_MATL, N_SUBSTEPS, DT_SUB, DXF, DXB, TMP_MIN_V, TMP_MAX_V, &
         TMP64, RHO64, QRAD_IN64, TGF64, HTCF64, EPS64, TGB64, HTCB64, BACK_I32, &
         DXS64, RDXS64, RDXNS64, WGTS64, MATLS, TF64, TB64, QROUT64, QCON64, MDOT64)
      T1 = OMP_GET_WTIME()
      OMP_MS = OMP_MS + (T1 - T0) * 1000._EB
   ENDDO
   OMP_MS = OMP_MS / 3._EB

   ! Apple M5 Pro Metal GPU (warm-up + N_GPU_ITERS timed runs, restoring initial state each run)
   TMP_F32 = REAL(INIT_TMP, C_FLOAT)
   RHO_F32 = REAL(INIT_RHO, C_FLOAT)
   CALL GPU_WALL_PYROLYSIS_THOMAS_SOA( &
      N_WALLS, NWP, N_MATL, N_SUBSTEPS, DT_SUB, DXF, DXB, TMP_MIN_V, TMP_MAX_V, &
      TMP_F32, RHO_F32, QRAD_IN_F32, TGF_F32, HTCF_F32, EPS_F32, TGB_F32, HTCB_F32, BACK_I32, &
      DXS_F32, RDXS_F32, RDXNS_F32(1:NWP+1), WGTS_F32, MATLS, &
      TF_F32, TB_F32, QROUT_F32, QCON_F32, MDOT_F32, &
      USE_METAL=.TRUE., RAN_ON_GPU=RAN_GPU)
   IF (.NOT. RAN_GPU) STOP 6

   GPU_WALL_MS = 0._EB
   HW_SUM      = 0._EB
   DO ITER = 1, N_GPU_ITERS
      TMP_F32 = REAL(INIT_TMP, C_FLOAT)
      RHO_F32 = REAL(INIT_RHO, C_FLOAT)
      T0 = OMP_GET_WTIME()
      CALL GPU_WALL_PYROLYSIS_THOMAS_SOA( &
         N_WALLS, NWP, N_MATL, N_SUBSTEPS, DT_SUB, DXF, DXB, TMP_MIN_V, TMP_MAX_V, &
         TMP_F32, RHO_F32, QRAD_IN_F32, TGF_F32, HTCF_F32, EPS_F32, TGB_F32, HTCB_F32, BACK_I32, &
         DXS_F32, RDXS_F32, RDXNS_F32(1:NWP+1), WGTS_F32, MATLS, &
         TF_F32, TB_F32, QROUT_F32, QCON_F32, MDOT_F32, &
         USE_METAL=.TRUE., RAN_ON_GPU=RAN_GPU)
      T1 = OMP_GET_WTIME()
      GPU_WALL_MS = GPU_WALL_MS + (T1 - T0) * 1000._EB
      CALL GPU_BRIDGE_GET_TELEMETRY(ZC_DUM, SC_DUM, TMP_HW)
      HW_SUM = HW_SUM + TMP_HW
   ENDDO
   GPU_WALL_MS = GPU_WALL_MS / REAL(N_GPU_ITERS, EB)
   GPU_HW_MS   = HW_SUM / REAL(N_GPU_ITERS, EB)

   L2_TMP  = REL_L2_1D(TMP_F32(:, 1:NWP), TMP64(:, 1:NWP), N_WALLS * NWP)
   L2_TMPF = REL_L2_1D(TF_F32,            TF64,            N_WALLS)
   L2_RHO  = REL_L2_1D(RHO_F32,           RHO64,           N_WALLS * NWP * N_MATL)
   L2_MDOT = REL_L2_1D(MDOT_F32,          MDOT64,          N_WALLS)

   ! Verify automatic OpenMP SIMD CPU fallback when USE_METAL=.FALSE.
   NF_SMALL = 1024
   ALLOCATE(TMP_FB(1:NF_SMALL, 0:NWP+1), RHO_FB(1:NF_SMALL, 1:NWP, 1:N_MATL))
   ALLOCATE(TF_FB(NF_SMALL), TB_FB(NF_SMALL), QRO_FB(NF_SMALL), QC_FB(NF_SMALL), MD_FB(NF_SMALL))
   TMP_FB = REAL(INIT_TMP(1:NF_SMALL, 0:NWP+1), C_FLOAT)
   RHO_FB = REAL(INIT_RHO(1:NF_SMALL, 1:NWP, 1:N_MATL), C_FLOAT)
   CALL GPU_WALL_PYROLYSIS_THOMAS_SOA( &
      NF_SMALL, NWP, N_MATL, N_SUBSTEPS, DT_SUB, DXF, DXB, TMP_MIN_V, TMP_MAX_V, &
      TMP_FB, RHO_FB, QRAD_IN_F32(1:NF_SMALL), TGF_F32(1:NF_SMALL), HTCF_F32(1:NF_SMALL), &
      EPS_F32(1:NF_SMALL), TGB_F32(1:NF_SMALL), HTCB_F32(1:NF_SMALL), BACK_I32(1:NF_SMALL), &
      DXS_F32, RDXS_F32, RDXNS_F32(1:NWP+1), WGTS_F32, MATLS, &
      TF_FB, TB_FB, QRO_FB, QC_FB, MD_FB, &
      USE_METAL=.FALSE., RAN_ON_GPU=RAN_GPU)
   IF (RAN_GPU) STOP 7
   FALLBACK_L2 = REL_L2_1D(TF_FB, TF64(1:NF_SMALL), NF_SMALL)
   DEALLOCATE(TMP_FB, RHO_FB, TF_FB, TB_FB, QRO_FB, QC_FB, MD_FB)

   MWALLSTEPS_SEC = (REAL(N_WALLS, EB) * REAL(N_SUBSTEPS, EB) / 1.E6_EB) / (GPU_WALL_MS / 1000._EB)

   WRITE(OUTPUT_UNIT,'(A)') ' [Batched SoA 1D Pyrolysis + Thomas: 65,536 Walls x 24 Nodes x 50 Substeps]'
   WRITE(OUTPUT_UNIT,'(A,F9.2,A,F9.2,A)') &
      '   CPU (1-Thread / 18T OMP)   : ', CPU1_MS, ' ms / ', OMP_MS, ' ms'
   WRITE(OUTPUT_UNIT,'(A,F9.2,A,F9.2,A,F6.2,A,F6.2,A)') &
      '   Apple M5 Pro Metal GPU     : ', GPU_WALL_MS, ' ms (GPU HW: ', GPU_HW_MS, &
      ' ms) => ', CPU1_MS / GPU_WALL_MS, 'x vs 1T, ', OMP_MS / GPU_WALL_MS, 'x vs OMP!'
   WRITE(OUTPUT_UNIT,'(A,F10.2,A)') &
      '   GPU Throughput             : ', MWALLSTEPS_SEC, ' M wall-substeps/s'
   WRITE(OUTPUT_UNIT,'(A,ES10.3,A,ES10.3,A,ES10.3,A,ES10.3)') &
      '   Parity L2(T_int): ', L2_TMP, ' | L2(T_surf): ', L2_TMPF, &
      ' | L2(rho): ', L2_RHO, ' | L2(mdot_pyro): ', L2_MDOT
   WRITE(OUTPUT_UNIT,'(A,ES10.3)') &
      '   OpenMP CPU Fallback L2     : ', FALLBACK_L2

   CALL GPU_FREE_SHARED_PTR(P_TMP);   CALL GPU_FREE_SHARED_PTR(P_RHO)
   CALL GPU_FREE_SHARED_PTR(P_QIN);   CALL GPU_FREE_SHARED_PTR(P_TGF)
   CALL GPU_FREE_SHARED_PTR(P_HF);    CALL GPU_FREE_SHARED_PTR(P_EPS)
   CALL GPU_FREE_SHARED_PTR(P_TGB);   CALL GPU_FREE_SHARED_PTR(P_HB)
   CALL GPU_FREE_SHARED_PTR(P_BK);    CALL GPU_FREE_SHARED_PTR(P_DXS)
   CALL GPU_FREE_SHARED_PTR(P_RDXS);  CALL GPU_FREE_SHARED_PTR(P_RDXNS)
   CALL GPU_FREE_SHARED_PTR(P_WGT);   CALL GPU_FREE_SHARED_PTR(P_TF)
   CALL GPU_FREE_SHARED_PTR(P_TB);    CALL GPU_FREE_SHARED_PTR(P_QRO)
   CALL GPU_FREE_SHARED_PTR(P_QC);    CALL GPU_FREE_SHARED_PTR(P_MD)
   DEALLOCATE(INIT_TMP, INIT_RHO, TMP64, RHO64, QRAD_IN64, TGF64, HTCF64, EPS64, TGB64, HTCB64)
   DEALLOCATE(DXS64, RDXS64, RDXNS64, WGTS64, X_S, X_C, TF64, TB64, QROUT64, QCON64, MDOT64)
END SUBROUTINE RUN_PYRO_THOMAS_BENCH

! =============================================================================
! Write Machine-Measured JSON Benchmark Artifact
! =============================================================================
SUBROUTINE WRITE_JSON_REPORT()
   INTEGER :: LU
   CHARACTER(LEN=512) :: JSON_PATH

   JSON_PATH = '../../Prototypes_Output/P7_Workstation_GPU/p7_metal_gpu_benchmark.json'
   OPEN(NEWUNIT=LU, FILE=TRIM(JSON_PATH), STATUS='REPLACE', ACTION='WRITE')

   WRITE(LU,'(A)') '{'
   WRITE(LU,'(A)') '  "prototype": "P7_Workstation_Apple_Metal_GPU_Offload",'
   WRITE(LU,'(A,A,A)') '  "gpu_device_name": "', TRIM(GPU_NAME), '",'
   WRITE(LU,'(A,A,A)') '  "unified_shared_memory": ', MERGE('true ', 'false', HAS_UMA), ','
   WRITE(LU,'(A,I0,A)') '  "cpu_omp_threads": ', MAX_OMP_THREADS, ','
   WRITE(LU,'(A,I0,A)') '  "zero_copy_buffer_hits": ', ZC_HITS_TOTAL, ','
   WRITE(LU,'(A,I0,A)') '  "staging_memcpy_fallbacks": ', STAGING_COPIES_TOTAL, ','
   WRITE(LU,'(A,A,A)') '  "all_parity_and_speedup_gates_passed": ', MERGE('true ', 'false', ALL_PASS), ','

   WRITE(LU,'(A)') '  "swg10_wavefront_benchmarks": {'
   WRITE(LU,'(A)') '    "grid_64x64x64_10bands_32angles": {'
   WRITE(LU,'(A,F12.4,A)') '      "gray_1band_cpu_1thread_ms": ', SWG64_32_GRAY_CPU1_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "gray_1band_cpu_omp_ms": ', SWG64_32_GRAY_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_cpu_omp_ms": ', SWG64_32_CPU_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_wall_ms": ', SWG64_32_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_hw_ms": ', SWG64_32_GPU_HW_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_swg10_cpu_omp": ', SWG64_32_CPU_OMP_MS / SWG64_32_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_1band_gray_cpu_omp": ', SWG64_32_GRAY_OMP_MS / SWG64_32_GPU_WALL_MS, ','
   WRITE(LU,'(A,ES14.6,A)') '      "rel_l2_error_uiid_10band": ', SWG64_32_L2_UIID, ','
   WRITE(LU,'(A,ES14.6)')   '      "rel_l2_error_uii_total": ', SWG64_32_L2_UII
   WRITE(LU,'(A)') '    },'

   WRITE(LU,'(A)') '    "grid_64x64x64_10bands_64angles": {'
   WRITE(LU,'(A,F12.4,A)') '      "gray_1band_cpu_1thread_ms": ', SWG64_64_GRAY_CPU1_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "gray_1band_cpu_omp_ms": ', SWG64_64_GRAY_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_cpu_omp_ms": ', SWG64_64_CPU_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_wall_ms": ', SWG64_64_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_hw_ms": ', SWG64_64_GPU_HW_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_swg10_cpu_omp": ', SWG64_64_CPU_OMP_MS / SWG64_64_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_1band_gray_cpu_omp": ', SWG64_64_GRAY_OMP_MS / SWG64_64_GPU_WALL_MS, ','
   WRITE(LU,'(A,ES14.6,A)') '      "rel_l2_error_uiid_10band": ', SWG64_64_L2_UIID, ','
   WRITE(LU,'(A,ES14.6)')   '      "rel_l2_error_uii_total": ', SWG64_64_L2_UII
   WRITE(LU,'(A)') '    },'

   WRITE(LU,'(A)') '    "grid_96x96x96_10bands_64angles": {'
   WRITE(LU,'(A,F12.4,A)') '      "gray_1band_cpu_1thread_ms": ', SWG96_64_GRAY_CPU1_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "gray_1band_cpu_omp_ms": ', SWG96_64_GRAY_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_cpu_omp_ms": ', SWG96_64_CPU_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_wall_ms": ', SWG96_64_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_hw_ms": ', SWG96_64_GPU_HW_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_swg10_cpu_omp": ', SWG96_64_CPU_OMP_MS / SWG96_64_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_1band_gray_cpu_omp": ', SWG96_64_GRAY_OMP_MS / SWG96_64_GPU_WALL_MS, ','
   WRITE(LU,'(A,A,A)')      '      "swg10_gpu_faster_than_1band_gray_cpu": ', &
                             MERGE('true ', 'false', SWG96_64_GPU_WALL_MS < SWG96_64_GRAY_OMP_MS), ','
   WRITE(LU,'(A,ES14.6,A)') '      "rel_l2_error_uiid_10band": ', SWG96_64_L2_UIID, ','
   WRITE(LU,'(A,ES14.6)')   '      "rel_l2_error_uii_total": ', SWG96_64_L2_UII
   WRITE(LU,'(A)') '    },'

   WRITE(LU,'(A)') '    "grid_96x96x96_10bands_128angles_160streams": {'
   WRITE(LU,'(A,F12.4,A)') '      "gray_1band_cpu_omp_ms": ', SWG96_128_GRAY_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_cpu_omp_ms": ', SWG96_128_CPU_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_wall_ms": ', SWG96_128_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "swg10_10band_metal_gpu_hw_ms": ', SWG96_128_GPU_HW_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_swg10_cpu_omp": ', SWG96_128_CPU_OMP_MS / SWG96_128_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)') '      "speedup_vs_1band_gray_cpu_omp": ', SWG96_128_GRAY_OMP_MS / SWG96_128_GPU_WALL_MS, ','
   WRITE(LU,'(A,ES14.6,A)') '      "rel_l2_error_uiid_10band": ', SWG96_128_L2_UIID, ','
   WRITE(LU,'(A,ES14.6)')   '      "rel_l2_error_uii_total": ', SWG96_128_L2_UII
   WRITE(LU,'(A)') '    }'
   WRITE(LU,'(A)') '  },'

   WRITE(LU,'(A)') '  "target_reverse_pmc_benchmark": {'
   WRITE(LU,'(A,I0,A)')     '    "n_target_cells": ', 4096, ','
   WRITE(LU,'(A,I0,A)')     '    "n_rays_per_target": ', 256, ','
   WRITE(LU,'(A,I0,A)')     '    "n_spectral_bands": ', 10, ','
   WRITE(LU,'(A,I0,A)')     '    "total_band_rays": ', 10485760, ','
   WRITE(LU,'(A,F12.4,A)')  '    "analytical_viewfactor_exact_wm2": ', RPMC_VIEW_EXACT_WM2, ','
   WRITE(LU,'(A,F12.4,A)')  '    "analytical_viewfactor_gpu_wm2": ', RPMC_VIEW_GPU_WM2, ','
   WRITE(LU,'(A,ES14.6,A)') '    "analytical_viewfactor_rel_error": ', RPMC_VIEW_REL_ERR, ','
   WRITE(LU,'(A,F12.4,A)')  '    "cpu_1thread_ms": ', RPMC_CPU1_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "cpu_omp_ms": ', RPMC_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "metal_gpu_wall_ms": ', RPMC_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "metal_gpu_hw_ms": ', RPMC_GPU_HW_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "speedup_vs_cpu_1thread": ', RPMC_CPU1_MS / RPMC_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "speedup_vs_cpu_omp": ', RPMC_OMP_MS / RPMC_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "throughput_million_geom_rays_per_sec": ', RPMC_MRAYS_SEC, ','
   WRITE(LU,'(A,F12.4,A)')  '    "throughput_million_band_rays_per_sec": ', RPMC_MBANDRAYS_SEC, ','
   WRITE(LU,'(A,ES14.6,A)') '    "rel_l2_error_inrad_10band": ', RPMC_L2_BAND, ','
   WRITE(LU,'(A,ES14.6)')   '    "rel_l2_error_q_rad_in_total": ', RPMC_L2_TOT
   WRITE(LU,'(A)') '  },'

   WRITE(LU,'(A)') '  "wall_pyrolysis_thomas_soa_benchmark": {'
   WRITE(LU,'(A,I0,A)')     '    "n_walls": ', 65536, ','
   WRITE(LU,'(A,I0,A)')     '    "nwp_interior_nodes": ', 24, ','
   WRITE(LU,'(A,I0,A)')     '    "n_substeps": ', 50, ','
   WRITE(LU,'(A,F12.4,A)')  '    "cpu_1thread_ms": ', PYRO_CPU1_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "cpu_omp_ms": ', PYRO_OMP_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "metal_gpu_wall_ms": ', PYRO_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "metal_gpu_hw_ms": ', PYRO_GPU_HW_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "speedup_vs_cpu_1thread": ', PYRO_CPU1_MS / PYRO_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "speedup_vs_cpu_omp": ', PYRO_OMP_MS / PYRO_GPU_WALL_MS, ','
   WRITE(LU,'(A,F12.4,A)')  '    "throughput_million_wall_substeps_per_sec": ', &
                            (65536._EB * 50._EB / 1.E6_EB) / (PYRO_GPU_WALL_MS / 1000._EB), ','
   WRITE(LU,'(A,ES14.6,A)') '    "rel_l2_error_interior_tmp": ', PYRO_L2_TMP, ','
   WRITE(LU,'(A,ES14.6,A)') '    "rel_l2_error_surface_tmp_f": ', PYRO_L2_TMPF, ','
   WRITE(LU,'(A,ES14.6,A)') '    "rel_l2_error_material_rho": ', PYRO_L2_RHO, ','
   WRITE(LU,'(A,ES14.6,A)') '    "rel_l2_error_pyrolysis_mdot": ', PYRO_L2_MDOT, ','
   WRITE(LU,'(A,ES14.6)')   '    "cpu_omp_fallback_rel_l2_error": ', PYRO_FALLBACK_L2
   WRITE(LU,'(A)') '  }'
   WRITE(LU,'(A)') '}'

   CLOSE(LU)
   WRITE(OUTPUT_UNIT,'(A,A)') ' Wrote JSON benchmark report: ', TRIM(JSON_PATH)
END SUBROUTINE WRITE_JSON_REPORT

END PROGRAM BENCH_GPU_KERNELS
