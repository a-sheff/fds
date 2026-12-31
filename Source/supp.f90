!> \brief Physics-based sprinkler and detector thermal-element activation routines.

MODULE SUPPRESSION_ROUTINES

USE PRECISION_PARAMETERS
USE GLOBAL_CONSTANTS
USE DEVICE_VARIABLES, ONLY: PROPERTY_TYPE

IMPLICIT NONE (TYPE,EXTERNAL)
PRIVATE

PUBLIC :: UPDATE_RADIATIVE_LINK

CONTAINS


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
