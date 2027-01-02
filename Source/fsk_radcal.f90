!> \brief Compact runtime RadCal-derived Full-Spectrum k-Distribution (FSK) lookup builder.
!>
!> Builds Planck-weighted cumulative k-distributions directly from RadCal's narrow-band spectral
!> weak-line absorption coefficients across WAVE_NUMBER(1:NOM) on stretched Gauss-Legendre quadrature
!> nodes (n_g = 4 or 6) during INIT_RADIATION.

MODULE FSK_RADCAL

USE PRECISION_PARAMETERS
USE COMP_FUNCTIONS, ONLY: SHUTDOWN
USE RADCONS, ONLY: RPI_SIGMA
USE RADCAL_VAR, ONLY: NOM, NPT, OMMIN, OMMAX, WAVE_NUMBER
USE RADCAL_CALC, ONLY: INIT_RADCAL, PLANCK_WN, RADCAL_SPECTRAL_KAPPA, RCALLOC, RCDEALLOC, RCDEALLOC2

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

PUBLIC INIT_FSK_RADCAL, FSK_KAPPA, FSK_WEIGHT

INTEGER, PARAMETER :: N_FSK_T  = 23  !< Gas temperature nodes (270..2470 K, 100 K step)
INTEGER, PARAMETER :: N_FSK_TP = 23  !< Planck/emission temperature nodes (270..2470 K, 100 K step)
INTEGER, PARAMETER :: N_FSK_MR = 9   !< Molar ratio m_r = X_H2O/(X_CO2+X_H2O) nodes (0..1)
REAL(EB), PARAMETER :: FSK_TMIN = 270._EB
REAL(EB), PARAMETER :: FSK_TMAX = 2470._EB
REAL(EB), PARAMETER :: FSK_DT      = (FSK_TMAX - FSK_TMIN)/REAL(N_FSK_T - 1, EB)
REAL(EB), PARAMETER :: FSK_DMR     = 1._EB/REAL(N_FSK_MR - 1, EB)
REAL(EB), PARAMETER :: FSK_K_FLOOR = 1.E-6_EB  !< Log-mean floor [1/(m*atm)] avoiding LOG(0) in window bins

! Exact Gauss-Legendre weights mapped to [0, 1] for n_g = 4 and n_g = 6
REAL(EB), PARAMETER :: GL4_W(4)  = (/ &
   0.17392742256872693_EB, 0.32607257743127307_EB, 0.32607257743127307_EB, 0.17392742256872693_EB /)
REAL(EB), PARAMETER :: GL6_W(6)  = (/ &
   0.08566224618958517_EB, 0.18038078652406930_EB, 0.23395696728634552_EB, &
   0.23395696728634552_EB, 0.18038078652406930_EB, 0.08566224618958517_EB /)

INTEGER :: N_FSK_G = 0
LOGICAL :: FSK_INITIALIZED = .FALSE.

REAL(EB), ALLOCATABLE, DIMENSION(:)     :: FSK_G_EDGE  !< Stretched quadrature bin edges g_{q} in [0, 1]
REAL(EB), ALLOCATABLE, DIMENSION(:,:,:) :: FSK_K_TAB   !< Unit-pressure k_q(q, iT, iMr) [1/(m*atm)]
REAL(EB), ALLOCATABLE, DIMENSION(:,:,:) :: FSK_A_TAB   !< Cumulative bin weight A_eff(q, iTp, iMr) [-]

CONTAINS


!> \brief Initialize the compact runtime RadCal-derived FSK tables.
!> \param P_TOT_ATM Total ambient pressure (atm)
!> \param T_REF_IN  Reference Planck temperature (K)
!> \param N_G       Number of FSK quadrature points (4 or 6)

SUBROUTINE INIT_FSK_RADCAL(P_TOT_ATM,T_REF_IN,N_G)

REAL(EB), INTENT(IN) :: P_TOT_ATM, T_REF_IN
INTEGER,  INTENT(IN) :: N_G

REAL(EB), ALLOCATABLE, DIMENSION(:)   :: D_WN, K_MIX, K_SORT, W_REF, W_LOC, G_REF, G_LOC
REAL(EB), ALLOCATABLE, DIMENSION(:,:) :: K_CO2, K_H2O, IB_WN
INTEGER,  ALLOCATABLE, DIMENSION(:)   :: ORD
REAL(EB) :: T_REF, T_CUR, MR, XI_EDGE, IB_NORM, G_TAIL_REF, G_TAIL_LOC, G_LO, G_HI
REAL(EB) :: DG_OVERLAP, W_BIN, K_LOG_SUM, K_BIN_MAX
INTEGER  :: I, IQ, IT, ITP, IMR, IZERO, I_REF

IF (FSK_INITIALIZED) THEN
   IF (ALLOCATED(FSK_G_EDGE)) DEALLOCATE(FSK_G_EDGE)
   IF (ALLOCATED(FSK_K_TAB))  DEALLOCATE(FSK_K_TAB)
   IF (ALLOCATED(FSK_A_TAB))  DEALLOCATE(FSK_A_TAB)
   FSK_INITIALIZED = .FALSE.
ENDIF

IF (N_G /= 4 .AND. N_G /= 6) THEN
   CALL SHUTDOWN('ERROR: NUMBER_FSK_POINTS must be 4 or 6.')
   RETURN
ENDIF

N_FSK_G = N_G
T_REF = MAX(FSK_TMIN, MIN(FSK_TMAX, T_REF_IN))

! Build stretched Gauss-Legendre bin edges on [0, 1]
ALLOCATE(FSK_G_EDGE(0:N_FSK_G), STAT=IZERO)
IF (IZERO/=0) THEN ; CALL SHUTDOWN('ERROR: Out of memory allocating FSK_G_EDGE.') ; RETURN ; ENDIF
ALLOCATE(FSK_K_TAB(N_FSK_G, N_FSK_T, N_FSK_MR), STAT=IZERO)
IF (IZERO/=0) THEN ; CALL SHUTDOWN('ERROR: Out of memory allocating FSK_K_TAB.') ; RETURN ; ENDIF
ALLOCATE(FSK_A_TAB(N_FSK_G, N_FSK_TP, N_FSK_MR), STAT=IZERO)
IF (IZERO/=0) THEN ; CALL SHUTDOWN('ERROR: Out of memory allocating FSK_A_TAB.') ; RETURN ; ENDIF

FSK_G_EDGE(0) = 0._EB
XI_EDGE = 0._EB
IF (N_FSK_G == 4) THEN
   DO IQ = 1, 4
      XI_EDGE = XI_EDGE + GL4_W(IQ)
      FSK_G_EDGE(IQ) = 1._EB - (1._EB - MIN(1._EB, XI_EDGE))**3
   ENDDO
ELSE
   DO IQ = 1, 6
      XI_EDGE = XI_EDGE + GL6_W(IQ)
      FSK_G_EDGE(IQ) = 1._EB - (1._EB - MIN(1._EB, XI_EDGE))**3
   ENDDO
ENDIF
FSK_G_EDGE(N_FSK_G) = 1._EB

! Initialize RadCal spectral grid (50..10000 cm^-1, NOM = 456 intervals)
OMMIN = 50._EB
OMMAX = 10000._EB
NPT   = 1
CALL RCALLOC
CALL INIT_RADCAL

ALLOCATE(D_WN(NOM), K_MIX(NOM), K_SORT(NOM), W_REF(NOM), W_LOC(NOM), G_REF(0:NOM), G_LOC(0:NOM))
ALLOCATE(K_CO2(NOM, N_FSK_T), K_H2O(NOM, N_FSK_T), IB_WN(NOM, N_FSK_TP), ORD(NOM))

! Trapezoidal wavenumber bin widths (cm^-1)
D_WN(1) = 0.5_EB*(WAVE_NUMBER(2) - WAVE_NUMBER(1))
DO I = 2, NOM - 1
   D_WN(I) = 0.5_EB*(WAVE_NUMBER(I+1) - WAVE_NUMBER(I-1))
ENDDO
D_WN(NOM) = 0.5_EB*(WAVE_NUMBER(NOM) - WAVE_NUMBER(NOM-1))

! Tabulate pure CO2 and pure H2O unit-pressure narrow-band weak-line spectra (1/(m*atm))
DO IT = 1, N_FSK_T
   T_CUR = FSK_TMIN + REAL(IT - 1, EB)*FSK_DT
   CALL RADCAL_SPECTRAL_KAPPA(T_CUR, 1._EB, 0._EB, MAX(P_TOT_ATM, 1._EB), K_CO2(:, IT))
   CALL RADCAL_SPECTRAL_KAPPA(T_CUR, 0._EB, 1._EB, MAX(P_TOT_ATM, 1._EB), K_H2O(:, IT))
ENDDO

! Precompute Planck blackbody spectrum I_b(eta, T) [W/(m^2*sr*cm^-1)] on T_P grid
DO ITP = 1, N_FSK_TP
   T_CUR = FSK_TMIN + REAL(ITP - 1, EB)*FSK_DT
   DO I = 1, NOM
      IB_WN(I, ITP) = PLANCK_WN(T_CUR, WAVE_NUMBER(I))
   ENDDO
ENDDO

! Nearest reference gas-temperature index for the shared g-space ordering
I_REF = MAX(1, MIN(N_FSK_T, NINT((T_REF - FSK_TMIN)/FSK_DT) + 1))

MR_LOOP: DO IMR = 1, N_FSK_MR
   MR = REAL(IMR - 1, EB)*FSK_DMR

   ! Build reference Planck weight vector at T_REF (using exact sigma*T^4/pi normalization)
   T_CUR = FSK_TMIN + REAL(I_REF - 1, EB)*FSK_DT
   IB_NORM = RPI_SIGMA*T_CUR**4
   DO I = 1, NOM
      W_REF(I) = IB_WN(I, I_REF)*D_WN(I)/IB_NORM
   ENDDO
   G_TAIL_REF = MAX(0._EB, 1._EB - SUM(W_REF))

   ! Sort reference spectrum ascending by k so transparent out-of-band tail sits at g in [0, G_TAIL_REF]
   DO I = 1, NOM
      K_MIX(I) = (1._EB - MR)*K_CO2(I, I_REF) + MR*K_H2O(I, I_REF)
      ORD(I) = I
   ENDDO
   CALL INDEX_SORT(NOM, K_MIX, ORD)

   G_REF(0) = G_TAIL_REF
   DO I = 1, NOM
      K_SORT(I) = K_MIX(ORD(I))
      G_REF(I)  = G_REF(I-1) + W_REF(ORD(I))
   ENDDO
   G_REF(NOM) = 1._EB

   ! Compute exact cumulative emission bin weights A_eff(q, T_e, m_r) = g_e(g_edge_q) - g_e(g_edge_{q-1})
   ! keeping the reference k-rank permutation so q tracks the same correlated spectral group across T_e.
   DO ITP = 1, N_FSK_TP
      T_CUR = FSK_TMIN + REAL(ITP - 1, EB)*FSK_DT
      IB_NORM = RPI_SIGMA*T_CUR**4
      DO I = 1, NOM
         W_LOC(I) = IB_WN(I, ITP)*D_WN(I)/IB_NORM
      ENDDO
      G_TAIL_LOC = MAX(0._EB, 1._EB - SUM(W_LOC))
      G_LOC(0) = G_TAIL_LOC
      DO I = 1, NOM
         G_LOC(I) = G_LOC(I-1) + W_LOC(ORD(I))
      ENDDO
      G_LOC(NOM) = 1._EB

      G_LO = 0._EB
      DO IQ = 1, N_FSK_G
         IF (IQ == N_FSK_G) THEN
            G_HI = 1._EB
         ELSE
            G_HI = EVAL_CDF(NOM, G_REF, G_LOC, FSK_G_EDGE(IQ))
         ENDIF
         FSK_A_TAB(IQ, ITP, IMR) = MAX(0._EB, G_HI - G_LO)
         G_LO = G_HI
      ENDDO
   ENDDO

   ! Compute unit-pressure correlated k_q(T_g, m_r) on each gas temperature node using the SAME
   ! reference spectral permutation ORD so bin q tracks identical spectral locations across T_g.
   DO IT = 1, N_FSK_T
      DO I = 1, NOM
         K_MIX(I) = (1._EB - MR)*K_CO2(I, IT) + MR*K_H2O(I, IT)
         K_SORT(I) = K_MIX(ORD(I))
      ENDDO

      DO IQ = 1, N_FSK_G
         G_LO = FSK_G_EDGE(IQ-1)
         G_HI = FSK_G_EDGE(IQ)
         W_BIN = 0._EB
         K_LOG_SUM = 0._EB
         K_BIN_MAX = 0._EB
         DO I = 1, NOM
            IF (G_REF(I) <= G_LO .OR. G_REF(I-1) >= G_HI) CYCLE
            DG_OVERLAP = MIN(G_REF(I), G_HI) - MAX(G_REF(I-1), G_LO)
            W_BIN = W_BIN + DG_OVERLAP
            K_LOG_SUM = K_LOG_SUM + DG_OVERLAP*LOG(MAX(K_SORT(I), FSK_K_FLOOR))
            K_BIN_MAX = MAX(K_BIN_MAX, K_SORT(I))
         ENDDO
         IF (W_BIN > TWENTY_EPSILON_EB .AND. K_BIN_MAX > 0._EB) THEN
            FSK_K_TAB(IQ, IT, IMR) = EXP(K_LOG_SUM/W_BIN)
         ELSE
            FSK_K_TAB(IQ, IT, IMR) = 0._EB
         ENDIF
      ENDDO
   ENDDO

ENDDO MR_LOOP

DEALLOCATE(D_WN, K_MIX, K_SORT, W_REF, W_LOC, G_REF, G_LOC, K_CO2, K_H2O, IB_WN, ORD)
CALL RCDEALLOC2
CALL RCDEALLOC

FSK_INITIALIZED = .TRUE.

END SUBROUTINE INIT_FSK_RADCAL


!> \brief Return the FSK gas absorption coefficient [1/m] for quadrature point IQ.
!> \param TEMP_K    Local gas temperature (K)
!> \param P_ABS_ATM Sum of CO2 and H2O partial pressures (atm)
!> \param MOL_RATIO Water vapor mole fraction among absorbers X_H2O/(X_CO2+X_H2O)
!> \param IQ        Quadrature index (1..N_FSK_G)

REAL(EB) FUNCTION FSK_KAPPA(TEMP_K,P_ABS_ATM,MOL_RATIO,IQ)

REAL(EB), INTENT(IN) :: TEMP_K, P_ABS_ATM, MOL_RATIO
INTEGER,  INTENT(IN) :: IQ

REAL(EB) :: FT, FMR, K00, K10, K01, K11
INTEGER  :: IT, IMR

IF (P_ABS_ATM <= TWENTY_EPSILON_EB) THEN
   FSK_KAPPA = 0._EB
   RETURN
ENDIF

CALL INTERP_WEIGHTS(TEMP_K, FSK_TMIN, FSK_DT, N_FSK_T, IT, FT)
CALL INTERP_WEIGHTS(MOL_RATIO, 0._EB, FSK_DMR, N_FSK_MR, IMR, FMR)

K00 = FSK_K_TAB(IQ, IT,   IMR)
K10 = FSK_K_TAB(IQ, IT+1, IMR)
K01 = FSK_K_TAB(IQ, IT,   IMR+1)
K11 = FSK_K_TAB(IQ, IT+1, IMR+1)

FSK_KAPPA = P_ABS_ATM*((1._EB-FT)*(1._EB-FMR)*K00 + FT*(1._EB-FMR)*K10 + &
                       (1._EB-FT)*FMR*K01         + FT*FMR*K11)

END FUNCTION FSK_KAPPA


!> \brief Return the FSK temperature-shifted blackbody weight A_eff(IQ) for quadrature point IQ.
!> \param TEMP_EMIT Emission / wall / Planck temperature (K)
!> \param MOL_RATIO Water vapor mole fraction among absorbers X_H2O/(X_CO2+X_H2O)
!> \param IQ        Quadrature index (1..N_FSK_G)

REAL(EB) FUNCTION FSK_WEIGHT(TEMP_EMIT,MOL_RATIO,IQ)

REAL(EB), INTENT(IN) :: TEMP_EMIT, MOL_RATIO
INTEGER,  INTENT(IN) :: IQ

REAL(EB) :: FT, FMR, A00, A10, A01, A11
INTEGER  :: ITP, IMR

CALL INTERP_WEIGHTS(TEMP_EMIT, FSK_TMIN, FSK_DT, N_FSK_TP, ITP, FT)
CALL INTERP_WEIGHTS(MOL_RATIO, 0._EB, FSK_DMR, N_FSK_MR, IMR, FMR)

A00 = FSK_A_TAB(IQ, ITP,   IMR)
A10 = FSK_A_TAB(IQ, ITP+1, IMR)
A01 = FSK_A_TAB(IQ, ITP,   IMR+1)
A11 = FSK_A_TAB(IQ, ITP+1, IMR+1)

FSK_WEIGHT = (1._EB-FT)*(1._EB-FMR)*A00 + FT*(1._EB-FMR)*A10 + &
             (1._EB-FT)*FMR*A01         + FT*FMR*A11

END FUNCTION FSK_WEIGHT


!> \brief Compute clamped 1D linear interpolation index and fraction.

PURE SUBROUTINE INTERP_WEIGHTS(X,XMIN,DX,N,IDX,FRAC)

REAL(EB), INTENT(IN)  :: X, XMIN, DX
INTEGER,  INTENT(IN)  :: N
INTEGER,  INTENT(OUT) :: IDX
REAL(EB), INTENT(OUT) :: FRAC
REAL(EB) :: POS

POS  = (X - XMIN)/DX
IDX  = MAX(1, MIN(N - 1, INT(POS) + 1))
FRAC = MAX(0._EB, MIN(1._EB, POS - REAL(IDX - 1, EB)))

END SUBROUTINE INTERP_WEIGHTS


!> \brief Piecewise-linear evaluation of g_loc(g_ref) at query point G_Q.

PURE REAL(EB) FUNCTION EVAL_CDF(N,G_REF,G_LOC,G_Q)

INTEGER,  INTENT(IN) :: N
REAL(EB), INTENT(IN) :: G_REF(0:N), G_LOC(0:N), G_Q
INTEGER  :: I
REAL(EB) :: DEN, FRAC

IF (G_Q <= G_REF(0)) THEN
   IF (G_REF(0) > TWENTY_EPSILON_EB) THEN
      EVAL_CDF = G_LOC(0)*(G_Q/G_REF(0))
   ELSE
      EVAL_CDF = 0._EB
   ENDIF
   RETURN
ENDIF

DO I = 1, N
   IF (G_Q <= G_REF(I)) THEN
      DEN = G_REF(I) - G_REF(I-1)
      IF (DEN > TWENTY_EPSILON_EB) THEN
         FRAC = (G_Q - G_REF(I-1))/DEN
         EVAL_CDF = G_LOC(I-1) + FRAC*(G_LOC(I) - G_LOC(I-1))
      ELSE
         EVAL_CDF = G_LOC(I)
      ENDIF
      RETURN
   ENDIF
ENDDO

EVAL_CDF = 1._EB

END FUNCTION EVAL_CDF


!> \brief Stable insertion sort of index array ORD ascending by VAL(ORD(:)).

PURE SUBROUTINE INDEX_SORT(N,VAL,ORD)

INTEGER,  INTENT(IN)    :: N
REAL(EB), INTENT(IN)    :: VAL(N)
INTEGER,  INTENT(INOUT) :: ORD(N)
INTEGER  :: I, J, KEY_IDX
REAL(EB) :: KEY_VAL

DO I = 2, N
   KEY_IDX = ORD(I)
   KEY_VAL = VAL(KEY_IDX)
   J = I - 1
   DO WHILE (J >= 1)
      IF (VAL(ORD(J)) <= KEY_VAL) EXIT
      ORD(J+1) = ORD(J)
      J = J - 1
   ENDDO
   ORD(J+1) = KEY_IDX
ENDDO

END SUBROUTINE INDEX_SORT


END MODULE FSK_RADCAL
