#!/usr/bin/env python3
"""
clean_agent_designer.py
-----------------------
Prototype 5: Unified Non-Aqueous Clean-Agent, Inert-Gas, Condensed-Aerosol &
Bimodal Fine Water-Mist Suppression Design & Post-Processing Toolkit for FDS.

Standards covered:
  - NFPA 2001 / ISO 14520: Clean Agent Fire Extinguishing Systems
    (IG-100 N2, IG-01 Ar, IG-541 Inergen, HFC-227ea, FK-5-1-12 / Novec 1230)
  - NFPA 12: Carbon Dioxide Extinguishing Systems (CO2)
  - NFPA 2010: Fixed Aerosol Fire-Extinguishing Systems (Condensed K2CO3 aerosol)
  - NFPA 750: Water Mist Fire Protection Systems (Bimodal fine water mist)
  - FSSA PRG-01 / FIA: Enclosure Pressure Relief & Vacuum Breaker Damper Sizing
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

R_UNIV = 8.314462618  # J/(mol*K)
P_ATM = 101325.0      # Pa
MW_AIR = 28.85        # g/mol


@dataclass(frozen=True)
class AgentSpec:
    """Thermophysical, chemical-inhibition, and code-design specification for an agent."""

    key: str
    fds_spec_id: str
    standard: str
    mechanism: str  # "inert_gas", "flashing_liquid", "halocarbon_gas", "condensed_aerosol", "water_mist"
    mw_g_mol: float
    cup_burner_mec_heptane_pct: float  # % vol (or equivalent % vol for aerosol; see mec_density_g_m3)
    design_conc_class_b_pct: float     # NFPA Class B design concentration (% vol)
    discharge_time_s: float            # Standard NFPA discharge duration (10 s or 60 s)
    chem_inhibition_factor: float      # Calibrated EXTINCT_2 CFT elevation factor (K per unit mass fraction)
    cp_gas_ramp: Tuple[Tuple[float, float], ...]  # (T_C, cp_kJ_kg_K)
    formula: str = ""
    t_boil_c: float = -195.8
    h_vap_kj_kg: float = 0.0
    rho_liquid_kg_m3: float = 1000.0
    cp_liquid_kj_kg_k: float = 1.1
    droplet_dv50_um: float = 45.0
    fluorine_atoms: int = 0
    hf_yield_g_per_mj_pct: float = 0.0  # Empirical HF yield factor g_HF / (MW_fire_s * %vol_agent)
    mec_density_g_m3: Optional[float] = None
    design_density_g_m3: Optional[float] = None
    mixture_components_vol: Optional[Dict[str, float]] = None


# Calibrated against ISO 14520 / NFPA 2001 / NFPA 12 / NFPA 2010 heptane cup-burner benchmarks
AGENT_LIBRARY: Dict[str, AgentSpec] = {
    "N2": AgentSpec(
        key="N2",
        fds_spec_id="NITROGEN_AGENT",
        standard="NFPA 2001 (IG-100)",
        mechanism="inert_gas",
        mw_g_mol=28.0134,
        cup_burner_mec_heptane_pct=33.6,
        design_conc_class_b_pct=43.7,
        discharge_time_s=60.0,
        chem_inhibition_factor=0.0,
        cp_gas_ramp=((20.0, 1.040), (500.0, 1.115), (1400.0, 1.260)),
        formula="N2",
    ),
    "Ar": AgentSpec(
        key="Ar",
        fds_spec_id="ARGON_AGENT",
        standard="NFPA 2001 (IG-01)",
        mechanism="inert_gas",
        mw_g_mol=39.948,
        cup_burner_mec_heptane_pct=41.0,
        design_conc_class_b_pct=53.3,
        discharge_time_s=60.0,
        chem_inhibition_factor=0.0,
        cp_gas_ramp=((20.0, 0.5203), (500.0, 0.5203), (1400.0, 0.5203)),
        formula="Ar",
    ),
    "IG-541": AgentSpec(
        key="IG-541",
        fds_spec_id="IG541_AGENT",
        standard="NFPA 2001 (IG-541 Inergen)",
        mechanism="inert_gas",
        mw_g_mol=34.070,
        cup_burner_mec_heptane_pct=33.8,
        design_conc_class_b_pct=43.9,
        discharge_time_s=60.0,
        chem_inhibition_factor=0.0,
        cp_gas_ramp=((20.0, 0.780), (500.0, 0.855), (1400.0, 0.960)),
        mixture_components_vol={"NITROGEN": 0.52, "ARGON": 0.40, "CARBON DIOXIDE": 0.08},
    ),
    "CO2": AgentSpec(
        key="CO2",
        fds_spec_id="CO2_AGENT",
        standard="NFPA 12",
        mechanism="inert_gas",
        mw_g_mol=44.010,
        cup_burner_mec_heptane_pct=21.5,
        design_conc_class_b_pct=34.0,
        discharge_time_s=60.0,
        chem_inhibition_factor=0.0,
        cp_gas_ramp=((20.0, 0.846), (500.0, 1.158), (1400.0, 1.350)),
        formula="CO2",
    ),
    "FK-5-1-12": AgentSpec(
        key="FK-5-1-12",
        fds_spec_id="FK-5-1-12",
        standard="NFPA 2001 (FK-5-1-12 / Novec 1230)",
        mechanism="flashing_liquid",
        mw_g_mol=316.04,
        cup_burner_mec_heptane_pct=4.5,
        design_conc_class_b_pct=5.9,
        discharge_time_s=10.0,
        chem_inhibition_factor=145.0,
        cp_gas_ramp=((20.0, 0.891), (300.0, 1.075), (900.0, 1.175), (1500.0, 1.210)),
        formula="C6F12O",
        t_boil_c=49.2,
        h_vap_kj_kg=88.0,
        rho_liquid_kg_m3=1600.0,
        cp_liquid_kj_kg_k=1.103,
        droplet_dv50_um=38.0,
        fluorine_atoms=12,
        hf_yield_g_per_mj_pct=0.28,
    ),
    "HFC-227ea": AgentSpec(
        key="HFC-227ea",
        fds_spec_id="HFC-227EA",
        standard="NFPA 2001 (HFC-227ea / FM-200)",
        mechanism="halocarbon_gas",
        mw_g_mol=170.03,
        cup_burner_mec_heptane_pct=6.6,
        design_conc_class_b_pct=8.7,
        discharge_time_s=10.0,
        chem_inhibition_factor=510.0,
        cp_gas_ramp=((20.0, 0.808), (300.0, 1.015), (900.0, 1.130), (1500.0, 1.165)),
        formula="C3HF7",
        t_boil_c=-16.4,
        h_vap_kj_kg=132.6,
        rho_liquid_kg_m3=1407.0,
        cp_liquid_kj_kg_k=1.184,
        droplet_dv50_um=30.0,
        fluorine_atoms=7,
        hf_yield_g_per_mj_pct=0.58,
    ),
    "K2CO3_AEROSOL": AgentSpec(
        key="K2CO3_AEROSOL",
        fds_spec_id="K2CO3_AEROSOL",
        standard="NFPA 2010 (Condensed Potassium Aerosol)",
        mechanism="condensed_aerosol",
        mw_g_mol=138.21,
        cup_burner_mec_heptane_pct=1.22,
        design_conc_class_b_pct=1.74,
        discharge_time_s=10.0,
        chem_inhibition_factor=9600.0,
        cp_gas_ramp=((20.0, 0.830), (500.0, 1.020), (1400.0, 1.120)),
        formula="K2CO3",
        mec_density_g_m3=70.0,
        design_density_g_m3=100.0,
    ),
    "WATER_MIST_BIMODAL": AgentSpec(
        key="WATER_MIST_BIMODAL",
        fds_spec_id="WATER VAPOR",
        standard="NFPA 750 (Bimodal Fine Water Mist)",
        mechanism="water_mist",
        mw_g_mol=18.015,
        cup_burner_mec_heptane_pct=29.5,
        design_conc_class_b_pct=35.0,
        discharge_time_s=60.0,
        chem_inhibition_factor=0.0,
        cp_gas_ramp=((20.0, 1.865), (500.0, 2.130), (1400.0, 2.680)),
        formula="H2O",
        t_boil_c=100.0,
        h_vap_kj_kg=2257.0,
        rho_liquid_kg_m3=1000.0,
        cp_liquid_kj_kg_k=4.184,
        droplet_dv50_um=45.0,
    ),
}


@dataclass
class DamperDesign:
    """FSSA PRG-01 / FIA Dual-Direction Enclosure Pressure-Relief Sizing Result."""

    agent_key: str
    volume_m3: float
    flooding_mass_kg: float
    peak_pos_flow_m3_s: float
    peak_neg_flow_m3_s: float
    structural_limit_pa: float
    crack_open_pressure_pa: float
    discharge_coeff_cd: float
    pos_relief_area_m2: float
    neg_relief_area_m2: float
    recommended_total_free_area_m2: float
    background_leak_area_m2: float


@dataclass
class SuppressionMetrics:
    """Post-processed engineering verification & safety metrics from an FDS run."""

    case_id: str
    agent_key: str
    extinguished: bool
    extinction_time_s: Optional[float]
    discharge_start_s: float
    peak_hrr_kw: float
    residual_hrr_kw: float
    measured_mec_or_conc_pct: Optional[float]
    reference_mec_pct: Optional[float]
    mec_rel_error_pct: Optional[float]
    peak_overpressure_pa: float
    peak_underpressure_pa: float
    structural_limit_pa: float
    pressure_within_structural_limit: bool
    hold_lower_conc_initial_pct: Optional[float]
    hold_lower_conc_final_pct: Optional[float]
    hold_upper_conc_final_pct: Optional[float]
    hold_stratification_ratio: Optional[float]
    estimated_hf_mass_g: float
    estimated_hf_ppm: float
    hf_below_idlh_30ppm: bool
    notes: str = ""


class CleanAgentDesigner:
    """Generates NFPA 2001 / 12 / 2010 / 750 FDS blocks and sizes pressure-relief dampers."""

    def __init__(
        self,
        volume_m3: float = 36.0,
        ambient_temp_c: float = 20.0,
        structural_limit_pa: float = 250.0,
        crack_open_pressure_pa: float = 75.0,
        background_leak_area_m2: float = 0.0025,
    ) -> None:
        self.volume_m3 = float(volume_m3)
        self.ambient_temp_c = float(ambient_temp_c)
        self.ambient_temp_k = self.ambient_temp_c + 273.15
        self.structural_limit_pa = float(structural_limit_pa)
        self.crack_open_pressure_pa = float(crack_open_pressure_pa)
        self.background_leak_area_m2 = float(background_leak_area_m2)

    @staticmethod
    def get_agent(agent_key: str) -> AgentSpec:
        if agent_key in AGENT_LIBRARY:
            return AGENT_LIBRARY[agent_key]
        for k, v in AGENT_LIBRARY.items():
            if k.lower() == agent_key.lower():
                return v
        raise KeyError(f"Unknown agent '{agent_key}'. Available: {list(AGENT_LIBRARY.keys())}")

    def compute_flooding_mass_kg(
        self, agent_key: str, target_conc_pct: Optional[float] = None
    ) -> float:
        """Compute total flooding agent mass (kg) per NFPA 2001 / 12 / 2010 / 750."""
        spec = self.get_agent(agent_key)
        c_pct = float(target_conc_pct if target_conc_pct is not None else spec.design_conc_class_b_pct)

        if spec.mechanism == "condensed_aerosol":
            dens_g_m3 = spec.design_density_g_m3 or 100.0
            if target_conc_pct is not None and spec.design_conc_class_b_pct > 0:
                dens_g_m3 *= target_conc_pct / spec.design_conc_class_b_pct
            return (dens_g_m3 * 1.0e-3) * self.volume_m3

        if spec.mechanism == "water_mist":
            # NFPA 750 machinery-space bimodal fine-mist application density (~0.011 kg/(s*m3))
            flow_kg_s = 0.011 * self.volume_m3
            return flow_kg_s * spec.discharge_time_s

        # Specific vapor volume S [m3/kg] at design temperature
        s_spec_vol = (R_UNIV * self.ambient_temp_k) / (P_ATM * (spec.mw_g_mol * 1.0e-3))

        if spec.mechanism == "inert_gas":
            # NFPA 2001 Eq. A.5.5.2 (free-venting exponential flooding factor)
            return (self.volume_m3 / s_spec_vol) * math.log(100.0 / max(1.0, 100.0 - c_pct))
        else:
            # NFPA 2001 Eq. A.5.5.1 (halocarbon / flashing liquid total flooding)
            return (self.volume_m3 / s_spec_vol) * (c_pct / max(1.0, 100.0 - c_pct))

    @staticmethod
    def build_blowdown_ramp(
        ramp_id: str,
        discharge_time_s: float,
        mechanism: str,
        t_start: float = 0.0,
    ) -> Tuple[List[Tuple[float, float]], str]:
        """
        Generate realistic 10 s (halocarbon/flashing liquid/aerosol) or 60 s (inert/CO2)
        normalized blowdown profile whose integral over time equals discharge_time_s.
        """
        td = float(discharge_time_s)
        if mechanism in ("flashing_liquid", "halocarbon_gas", "condensed_aerosol"):
            # 10 s two-phase pipe fill + steady liquid choke + vapor blowdown tail
            rel = [
                (0.00, 0.00),
                (0.08, 0.85),
                (0.20, 1.28),
                (0.75, 1.20),
                (0.92, 0.75),
                (1.00, 0.15),
                (1.12, 0.00),
            ]
        elif mechanism == "water_mist":
            # Constant operating pressure spray over discharge window
            rel = [
                (0.00, 0.00),
                (0.03, 1.00),
                (1.00, 1.00),
                (1.02, 0.00),
            ]
        else:
            # 60 s regulated or exponential orifice blowdown for IG-541 / N2 / Ar / CO2
            rel = [
                (0.00, 0.00),
                (0.04, 1.48),
                (0.20, 1.32),
                (0.50, 1.05),
                (0.80, 0.76),
                (1.00, 0.45),
                (1.10, 0.00),
            ]

        ts = np.array([r[0] * td for r in rel], dtype=float)
        fs = np.array([r[1] for r in rel], dtype=float)
        area = float(np.trapezoid(fs, ts)) if hasattr(np, "trapezoid") else float(np.trapz(fs, ts))
        if area > 0.0:
            fs = fs * (td / area)

        pts = [(round(t_start + float(t), 3), round(float(f), 4)) for t, f in zip(ts, fs)]
        lines = [f"&RAMP ID='{ramp_id}', T={t:.3f}, F={f:.4f} /" for t, f in pts]
        return pts, "\n".join(lines)

    def size_pressure_relief_damper(
        self,
        agent_key: str,
        target_conc_pct: Optional[float] = None,
        cd: float = 0.62,
    ) -> DamperDesign:
        """
        Size dual-acting (overpressure + vacuum relief) enclosure dampers per FSSA PRG-01 / FIA.
        Accounts for both molar gas injection (+dP) and flashing-liquid evaporative cooling (-dP).
        """
        spec = self.get_agent(agent_key)
        mass_kg = self.compute_flooding_mass_kg(agent_key, target_conc_pct)
        pts, _ = self.build_blowdown_ramp("TMP", spec.discharge_time_s, spec.mechanism)
        f_peak = max(f for _, f in pts)
        m_dot_peak = (mass_kg / spec.discharge_time_s) * f_peak  # kg/s

        rho_air = (P_ATM * (MW_AIR * 1.0e-3)) / (R_UNIV * self.ambient_temp_k)
        s_agent = (R_UNIV * self.ambient_temp_k) / (P_ATM * (spec.mw_g_mol * 1.0e-3))

        # Positive volumetric displacement rate [m3/s]
        if spec.mechanism == "condensed_aerosol":
            # Solid K2CO3 particulate occupies negligible volume; only carrier/propellant gas (~15 wt%) expands
            q_disp_pos = 0.15 * m_dot_peak * (
                (R_UNIV * (self.ambient_temp_k + 150.0)) / (P_ATM * (MW_AIR * 1.0e-3))
            )
        else:
            q_disp_pos = m_dot_peak * s_agent

        # Evaporative / cold-discharge thermal contraction rate [m3/s]:
        # dV/dt_cool = - (m_dot * H_vap) / (rho_air * cp_air * T_0)
        cp_air_j = 1005.0
        q_cool_neg = 0.0
        if spec.mechanism in ("flashing_liquid", "halocarbon_gas"):
            q_cool_neg = (m_dot_peak * (spec.h_vap_kj_kg * 1000.0)) / (cp_air_j * P_ATM / ((R_UNIV / (MW_AIR * 1e-3))))
            # Initial 1-3 s flash cooling precedes full vapor accumulation -> transient negative surge;
            # per FSSA PRG-01, size positive relief conservatively without crediting non-simultaneous flash cooling
            peak_neg_flow = max(0.35 * q_cool_neg, max(0.0, q_cool_neg - 0.55 * q_disp_pos))
            peak_pos_flow = q_disp_pos
        elif spec.mechanism == "water_mist":
            # Fine mist cools hot fire plume gases rapidly (-dP) and expands steam in flame (+dP)
            peak_neg_flow = 0.12 * self.volume_m3 / 10.0
            peak_pos_flow = 0.10 * self.volume_m3 / 10.0
        elif spec.mechanism == "condensed_aerosol":
            peak_pos_flow = q_disp_pos
            peak_neg_flow = 0.05 * q_disp_pos
        else:
            peak_pos_flow = q_disp_pos
            peak_neg_flow = 0.05 * q_disp_pos

        dp_avail = max(25.0, self.structural_limit_pa - self.crack_open_pressure_pa)
        v_orifice = cd * math.sqrt(2.0 * dp_avail / rho_air)

        a_pos = 1.35 * max(0.0, (peak_pos_flow / v_orifice) - 0.5 * self.background_leak_area_m2)
        a_neg = 1.35 * max(0.0, (peak_neg_flow / v_orifice) - 0.5 * self.background_leak_area_m2)
        a_rec = max(a_pos, a_neg, 0.008)

        return DamperDesign(
            agent_key=spec.key,
            volume_m3=self.volume_m3,
            flooding_mass_kg=round(mass_kg, 4),
            peak_pos_flow_m3_s=round(peak_pos_flow, 4),
            peak_neg_flow_m3_s=round(peak_neg_flow, 4),
            structural_limit_pa=self.structural_limit_pa,
            crack_open_pressure_pa=self.crack_open_pressure_pa,
            discharge_coeff_cd=cd,
            pos_relief_area_m2=round(a_pos, 5),
            neg_relief_area_m2=round(a_neg, 5),
            recommended_total_free_area_m2=round(a_rec, 5),
            background_leak_area_m2=self.background_leak_area_m2,
        )

    def generate_fds_block(
        self,
        agent_key: str,
        t_discharge_s: float = 15.0,
        target_conc_pct: Optional[float] = None,
        enable_damper: bool = True,
        enable_chem_inhibition: bool = True,
        nozzle_xyz: Tuple[float, float, float] = (1.5, 1.5, 2.2),
        ceiling_z: float = 2.4,
        damper_vent_xb: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 1.2, 1.8, 1.8, 2.2),
        lower_leak_xb: Tuple[float, float, float, float, float, float] = (3.0, 3.0, 1.2, 1.8, 0.0, 0.2),
        upper_leak_xb: Tuple[float, float, float, float, float, float] = (3.0, 3.0, 1.2, 1.8, 2.2, 2.4),
        zone_xb: Tuple[float, float, float, float, float, float] = (0.1, 2.9, 0.1, 2.9, 0.1, 2.3),
    ) -> str:
        """
        Generate a self-contained FDS namelist block (&SPEC, &PART, &PROP, &SURF, &RAMP,
        &ZONE, &HVAC, &DEVC, &CTRL) for the selected suppression system.
        """
        spec = self.get_agent(agent_key)
        mass_kg = self.compute_flooding_mass_kg(agent_key, target_conc_pct)
        damper = self.size_pressure_relief_damper(agent_key, target_conc_pct)
        chem_fac = spec.chem_inhibition_factor if enable_chem_inhibition else 0.0

        lines: List[str] = [
            f"! === Clean-Agent / Mist Suppression Block: {spec.key} ({spec.standard}) ===",
            f"! Enclosure Volume = {self.volume_m3:.2f} m3 | Total Agent Mass = {mass_kg:.3f} kg | "
            f"Blowdown = {spec.discharge_time_s:.1f} s",
        ]

        # 1. &SPEC definition(s) — emit prerequisite lumped component &SPEC lines for standalone decks
        if spec.key == "IG-541":
            lines.extend([
                "&SPEC ID='NITROGEN', LUMPED_COMPONENT_ONLY=.TRUE. /",
                "&SPEC ID='ARGON', LUMPED_COMPONENT_ONLY=.TRUE. /",
                "&SPEC ID='CARBON DIOXIDE', LUMPED_COMPONENT_ONLY=.TRUE. /",
                "&SPEC ID='IG541_AGENT', SPEC_ID(1)='NITROGEN', VOLUME_FRACTION(1)=0.52,",
                "      SPEC_ID(2)='ARGON', VOLUME_FRACTION(2)=0.40,",
                "      SPEC_ID(3)='CARBON DIOXIDE', VOLUME_FRACTION(3)=0.08 /",
            ])
        elif spec.key == "N2":
            lines.extend([
                "&SPEC ID='NITROGEN', LUMPED_COMPONENT_ONLY=.TRUE. /",
                "&SPEC ID='NITROGEN_AGENT', SPEC_ID(1)='NITROGEN', MASS_FRACTION(1)=1.0 /",
            ])
        elif spec.key == "Ar":
            lines.extend([
                "&SPEC ID='ARGON', LUMPED_COMPONENT_ONLY=.TRUE. /",
                "&SPEC ID='ARGON_AGENT', SPEC_ID(1)='ARGON', MASS_FRACTION(1)=1.0 /",
            ])
        elif spec.key == "CO2":
            lines.extend([
                "&SPEC ID='CARBON DIOXIDE', LUMPED_COMPONENT_ONLY=.TRUE. /",
                "&SPEC ID='CO2_AGENT', SPEC_ID(1)='CARBON DIOXIDE', MASS_FRACTION(1)=1.0 /",
            ])
        elif spec.mechanism == "flashing_liquid":
            cp_id = f"CP_{spec.key}"
            lines.append(
                f"&SPEC ID='{spec.fds_spec_id}', MW={spec.mw_g_mol:.2f}, RAMP_CP='{cp_id}', "
                f"VAPORIZATION_TEMPERATURE={spec.t_boil_c:.1f}, MELTING_TEMPERATURE=-108.0, "
                f"HEAT_OF_VAPORIZATION={spec.h_vap_kj_kg:.1f}, H_V_REFERENCE_TEMPERATURE={spec.t_boil_c:.1f}, "
                f"DENSITY_LIQUID={spec.rho_liquid_kg_m3:.1f}, SPECIFIC_HEAT_LIQUID={spec.cp_liquid_kj_kg_k:.3f}, "
                f"CHEM_INHIBITION_FACTOR={chem_fac:.2f} /"
            )
            for tc, cpv in spec.cp_gas_ramp:
                lines.append(f"&RAMP ID='{cp_id}', T={tc:.1f}, F={cpv:.4f} /")
        elif spec.mechanism in ("halocarbon_gas", "condensed_aerosol"):
            cp_id = f"CP_{spec.key}"
            lines.append(
                f"&SPEC ID='{spec.fds_spec_id}', MW={spec.mw_g_mol:.2f}, RAMP_CP='{cp_id}', "
                f"CHEM_INHIBITION_FACTOR={chem_fac:.2f} /"
            )
            for tc, cpv in spec.cp_gas_ramp:
                lines.append(f"&RAMP ID='{cp_id}', T={tc:.1f}, F={cpv:.4f} /")
        elif spec.mechanism == "water_mist":
            lines.append("&SPEC ID='WATER VAPOR' /")

        # 2. Discharge delivery (&PART/&PROP spray or ceiling &SURF/&VENT diffuser) + Blowdown &RAMP
        ramp_id = "AGENT_BLOWDOWN"
        _, ramp_txt = self.build_blowdown_ramp(
            ramp_id,
            spec.discharge_time_s,
            spec.mechanism,
            t_start=0.0 if spec.mechanism in ("flashing_liquid", "water_mist") else t_discharge_s,
        )

        nx, ny, nz = nozzle_xyz
        if spec.mechanism == "flashing_liquid":
            mean_mdot_kg_s = mass_kg / spec.discharge_time_s
            flow_l_min = (mean_mdot_kg_s / spec.rho_liquid_kg_m3) * 60000.0
            lines.extend([
                f"&PART ID='FK_LIQ_DROPS', SPEC_ID='{spec.fds_spec_id}', DIAMETER={spec.droplet_dv50_um:.1f}, "
                f"INITIAL_TEMPERATURE={self.ambient_temp_c:.1f}, SAMPLING_FACTOR=5 /",
                f"&PROP ID='FK_NOZZLE_PROP', PART_ID='FK_LIQ_DROPS', FLOW_RATE={flow_l_min:.4f}, "
                f"FLOW_RAMP='{ramp_id}', PARTICLE_VELOCITY=18.0, SPRAY_ANGLE=15.0,75.0 /",
                ramp_txt,
                f"&DEVC XYZ={nx:.3f},{ny:.3f},{nz:.3f}, PROP_ID='FK_NOZZLE_PROP', QUANTITY='TIME', "
                f"SETPOINT={t_discharge_s:.2f}, ID='AGENT_NOZZLE' /",
            ])
        elif spec.mechanism == "water_mist":
            mean_mdot_kg_s = mass_kg / spec.discharge_time_s
            flow_fine_l_min = 0.65 * (mean_mdot_kg_s / 1000.0) * 60000.0
            flow_coarse_l_min = 0.35 * (mean_mdot_kg_s / 1000.0) * 60000.0
            lines.extend([
                "&PART ID='MIST_FINE_45UM', SPEC_ID='WATER VAPOR', DIAMETER=45.0, "
                "DISTRIBUTION='ROSIN-RAMMLER-LOGNORMAL', GAMMA_D=2.4, SIGMA_D=0.45, SAMPLING_FACTOR=10 /",
                "&PART ID='MIST_COARSE_160UM', SPEC_ID='WATER VAPOR', DIAMETER=160.0, "
                "DISTRIBUTION='ROSIN-RAMMLER-LOGNORMAL', GAMMA_D=2.6, SIGMA_D=0.50, SAMPLING_FACTOR=10 /",
                f"&PROP ID='MIST_PROP_FINE', PART_ID='MIST_FINE_45UM', FLOW_RATE={flow_fine_l_min:.4f}, "
                f"FLOW_RAMP='{ramp_id}', PARTICLE_VELOCITY=32.0, SPRAY_ANGLE=0.0,60.0 /",
                f"&PROP ID='MIST_PROP_COARSE', PART_ID='MIST_COARSE_160UM', FLOW_RATE={flow_coarse_l_min:.4f}, "
                f"FLOW_RAMP='{ramp_id}', PARTICLE_VELOCITY=38.0, SPRAY_ANGLE=0.0,35.0 /",
                ramp_txt,
                f"&DEVC XYZ={nx:.3f},{ny:.3f},{nz:.3f}, PROP_ID='MIST_PROP_FINE', QUANTITY='TIME', "
                f"SETPOINT={t_discharge_s:.2f}, ID='MIST_NOZ_FINE' /",
                f"&DEVC XYZ={nx:.3f},{ny:.3f},{nz - 0.05:.3f}, PROP_ID='MIST_PROP_COARSE', QUANTITY='TIME', "
                f"SETPOINT={t_discharge_s:.2f}, ID='MIST_NOZ_COARSE' /",
            ])
        else:
            # Ceiling diffuser vent (0.40 m x 0.40 m = 0.16 m2, exact alignment on 0.20 m / 0.10 m grids)
            vx0 = round(nx - 0.30, 2)
            vx1 = round(nx + 0.10, 2)
            vy0 = round(ny - 0.30, 2)
            vy1 = round(ny + 0.10, 2)
            nozzle_area = max(1.0e-4, (vx1 - vx0) * (vy1 - vy0))
            mass_flux = (mass_kg / spec.discharge_time_s) / nozzle_area
            lines.extend([
                f"&SURF ID='AGENT_DISCHARGE', SPEC_ID(1)='{spec.fds_spec_id}', "
                f"MASS_FLUX(1)={mass_flux:.5f}, RAMP_MF(1)='{ramp_id}', TMP_FRONT={self.ambient_temp_c:.1f} /",
                ramp_txt,
                f"&VENT XB={vx0:.2f},{vx1:.2f},{vy0:.2f},{vy1:.2f},{ceiling_z:.2f},{ceiling_z:.2f}, SURF_ID='AGENT_DISCHARGE' /",
            ])

        # 3. Sealed &ZONE + NFPA 2001 Appendix C Lower/Upper Door-Crack Leakage + &HVAC Relief Damper
        zx1, zx2, zy1, zy2, zz1, zz2 = zone_xb
        z_cx, z_cy, z_cz = 0.5 * (zx1 + zx2), 0.5 * (zy1 + zy2), 0.5 * (zz1 + zz2)
        lx1, lx2, ly1, ly2, lz1, lz2 = lower_leak_xb
        ux1, ux2, uy1, uy2, uz1, uz2 = upper_leak_xb
        a_low_leak = 0.65 * self.background_leak_area_m2
        a_high_leak = 0.35 * self.background_leak_area_m2
        lines.extend([
            f"&ZONE ID='PROTECTED_ENCLOSURE', XYZ={z_cx:.2f},{z_cy:.2f},{z_cz:.2f} /",
            f"&VENT ID='LEAK_LOW_VENT', XB={lx1:.2f},{lx2:.2f},{ly1:.2f},{ly2:.2f},{lz1:.2f},{lz2:.2f}, SURF_ID='HVAC' /",
            "&HVAC TYPE_ID='NODE', ID='LEAK_LOW_ROOM', VENT_ID='LEAK_LOW_VENT', DUCT_ID='LEAK_LOW_DUCT', LOSS=1.0,1.0 /",
            f"&HVAC TYPE_ID='NODE', ID='LEAK_LOW_AMB', AMBIENT=.TRUE., XYZ={lx1:.2f},{0.5*(ly1+ly2):.2f},{0.5*(lz1+lz2):.2f}, DUCT_ID='LEAK_LOW_DUCT', LOSS=1.0,1.0 /",
            f"&HVAC TYPE_ID='DUCT', ID='LEAK_LOW_DUCT', NODE_ID='LEAK_LOW_ROOM','LEAK_LOW_AMB', AREA={a_low_leak:.6f}, LENGTH=0.10, LOSS=1.5,1.5 /",
            f"&VENT ID='LEAK_HIGH_VENT', XB={ux1:.2f},{ux2:.2f},{uy1:.2f},{uy2:.2f},{uz1:.2f},{uz2:.2f}, SURF_ID='HVAC' /",
            "&HVAC TYPE_ID='NODE', ID='LEAK_HIGH_ROOM', VENT_ID='LEAK_HIGH_VENT', DUCT_ID='LEAK_HIGH_DUCT', LOSS=1.0,1.0 /",
            f"&HVAC TYPE_ID='NODE', ID='LEAK_HIGH_AMB', AMBIENT=.TRUE., XYZ={ux1:.2f},{0.5*(uy1+uy2):.2f},{0.5*(uz1+uz2):.2f}, DUCT_ID='LEAK_HIGH_DUCT', LOSS=1.0,1.0 /",
            f"&HVAC TYPE_ID='DUCT', ID='LEAK_HIGH_DUCT', NODE_ID='LEAK_HIGH_ROOM','LEAK_HIGH_AMB', AREA={a_high_leak:.6f}, LENGTH=0.10, LOSS=1.5,1.5 /",
        ])

        if enable_damper:
            vx1, vx2, vy1, vy2, vz1, vz2 = damper_vent_xb
            a_damp = damper.recommended_total_free_area_m2
            p_open = damper.crack_open_pressure_pa
            lines.extend([
                f"! FSSA PRG-01 Dual-Acting Pressure-Relief & Vacuum-Breaker Damper (A_free = {a_damp:.4f} m2)",
                f"&VENT ID='PRV_ROOM_VENT', XB={vx1:.2f},{vx2:.2f},{vy1:.2f},{vy2:.2f},{vz1:.2f},{vz2:.2f}, SURF_ID='HVAC' /",
                "&HVAC TYPE_ID='NODE', ID='PRV_ROOM_NODE', VENT_ID='PRV_ROOM_VENT', DUCT_ID='PRV_DUCT', LOSS=0.5,0.5 /",
                f"&HVAC TYPE_ID='NODE', ID='PRV_AMB_NODE', AMBIENT=.TRUE., XYZ={vx1:.2f},{0.5*(vy1+vy2):.2f},{0.5*(vz1+vz2):.2f}, "
                "DUCT_ID='PRV_DUCT', LOSS=0.5,0.5 /",
                f"&DEVC ID='PRV_POS_TRIG', XYZ={nx:.2f},{ny:.2f},1.20, QUANTITY='PRESSURE', "
                f"SETPOINT={p_open:.1f}, TRIP_DIRECTION=1, INITIAL_STATE=.FALSE., LATCH=.FALSE. /",
                f"&DEVC ID='PRV_NEG_TRIG', XYZ={nx:.2f},{ny:.2f},1.20, QUANTITY='PRESSURE', "
                f"SETPOINT={-p_open:.1f}, TRIP_DIRECTION=-1, INITIAL_STATE=.FALSE., LATCH=.FALSE. /",
                "&CTRL ID='PRV_OPEN_CTRL', FUNCTION_TYPE='ANY', INPUT_ID='PRV_POS_TRIG','PRV_NEG_TRIG', INITIAL_STATE=.FALSE. /",
                f"&HVAC TYPE_ID='DUCT', ID='PRV_DUCT', NODE_ID='PRV_ROOM_NODE','PRV_AMB_NODE', "
                f"AREA={a_damp:.5f}, LENGTH=0.30, LOSS=0.6,0.6, DAMPER=.TRUE., CTRL_ID='PRV_OPEN_CTRL' /",
            ])

        return "\n".join(lines)


class SuppressionPostProcessor:
    """Post-processes FDS Cup-Burner & Enclosure Suppression runs for Prototype 5."""

    @staticmethod
    def read_fds_csv(csv_path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        with csv_path.open("r", newline="") as f:
            reader = csv.reader(f)
            units_row = next(reader)
            header_row = [h.strip().strip('"') for h in next(reader)]
            rows = []
            for r in reader:
                if not r:
                    continue
                try:
                    rows.append([float(x) for x in r])
                except ValueError:
                    continue
        arr = np.array(rows, dtype=float)
        data = {header_row[i]: arr[:, i] for i in range(len(header_row))}
        time = data.get("Time", arr[:, 0])
        return time, data

    @classmethod
    def analyze_cup_burner(
        cls,
        case_id: str,
        agent_key: str,
        devc_csv: Path,
        hrr_csv: Optional[Path] = None,
        vf_col: str = "VF",
        hrr_col: str = "HRR",
        t_ramp_start: float = 2.0,
    ) -> SuppressionMetrics:
        """Extract cup-burner flame extinction time and Minimum Extinguishing Concentration (MEC)."""
        spec = CleanAgentDesigner.get_agent(agent_key)
        t_devc, devc = cls.read_fds_csv(devc_csv)
        hrr_series = devc.get(hrr_col)
        if hrr_series is None and hrr_csv is not None and hrr_csv.exists():
            _, hrr_data = cls.read_fds_csv(hrr_csv)
            hrr_series = hrr_data.get("HRR")

        peak_hrr = float(np.max(hrr_series)) if hrr_series is not None else 0.0
        res_hrr = float(np.mean(hrr_series[-5:])) if hrr_series is not None and len(hrr_series) >= 5 else 0.0

        extinguished = False
        t_ext: Optional[float] = None
        mec_pct: Optional[float] = None

        if hrr_series is not None and peak_hrr > 1.0e-5:
            thresh = max(1.0e-5, 0.02 * peak_hrr)
            mask_after = t_devc > (t_ramp_start + 0.5)
            idxs = np.where(mask_after & (hrr_series < thresh))[0]
            if len(idxs) > 0 and res_hrr < thresh:
                extinguished = True
                idx_ext = int(idxs[0])
                t_ext = float(t_devc[idx_ext])
                if vf_col in devc:
                    # Take upstream oxidizer-stream volume fraction just at extinction
                    i_sample = max(0, idx_ext - 1)
                    mec_pct = 100.0 * float(devc[vf_col][i_sample])

        ref_mec = spec.cup_burner_mec_heptane_pct
        rel_err = (
            100.0 * abs(mec_pct - ref_mec) / ref_mec
            if (mec_pct is not None and ref_mec > 0.0)
            else None
        )

        return SuppressionMetrics(
            case_id=case_id,
            agent_key=spec.key,
            extinguished=extinguished,
            extinction_time_s=round(t_ext, 3) if t_ext is not None else None,
            discharge_start_s=t_ramp_start,
            peak_hrr_kw=round(peak_hrr, 6),
            residual_hrr_kw=round(res_hrr, 6),
            measured_mec_or_conc_pct=round(mec_pct, 3) if mec_pct is not None else None,
            reference_mec_pct=ref_mec,
            mec_rel_error_pct=round(rel_err, 2) if rel_err is not None else None,
            peak_overpressure_pa=0.0,
            peak_underpressure_pa=0.0,
            structural_limit_pa=250.0,
            pressure_within_structural_limit=True,
            hold_lower_conc_initial_pct=None,
            hold_lower_conc_final_pct=None,
            hold_upper_conc_final_pct=None,
            hold_stratification_ratio=None,
            estimated_hf_mass_g=0.0,
            estimated_hf_ppm=0.0,
            hf_below_idlh_30ppm=True,
            notes=f"Cup-burner MEC verification vs {spec.standard}",
        )

    @classmethod
    def analyze_compartment_run(
        cls,
        case_id: str,
        agent_key: str,
        devc_csv: Path,
        hrr_csv: Path,
        volume_m3: float,
        t_discharge_s: float,
        structural_limit_pa: float = 250.0,
        pressure_col: str = "P_ENC",
        conc_low_col: str = "VF_LOW",
        conc_high_col: str = "VF_HIGH",
    ) -> SuppressionMetrics:
        """
        Post-process an enclosure total-flooding / water-mist FDS run for:
          (a) extinction time & extinguishing concentration
          (b) peak positive & negative enclosure pressure vs structural wall limit
          (c) post-discharge hold-time concentration stratification (lower vs upper zone)
          (d) fluorocarbon HF thermal decomposition byproduct estimate (g & ppm vs 30 ppm IDLH)
        """
        spec = CleanAgentDesigner.get_agent(agent_key)
        t_hrr, hrr_data = cls.read_fds_csv(hrr_csv)
        t_devc, devc = cls.read_fds_csv(devc_csv)

        hrr = hrr_data["HRR"]
        pre_mask = (t_hrr >= max(0.0, t_discharge_s - 3.0)) & (t_hrr <= t_discharge_s)
        pre_hrr = float(np.mean(hrr[pre_mask])) if np.any(pre_mask) else float(np.max(hrr))
        peak_hrr = float(np.max(hrr))
        res_hrr = float(np.mean(hrr[-5:])) if len(hrr) >= 5 else float(hrr[-1])

        thresh = max(0.5, 0.02 * max(pre_hrr, 1.0))
        post_mask = t_hrr > (t_discharge_s + 0.2)
        ext_idxs = np.where(post_mask & (hrr < thresh))[0]
        extinguished = bool(len(ext_idxs) > 0 and res_hrr < thresh)
        t_ext = float(t_hrr[int(ext_idxs[0])]) if extinguished else None

        # Pressure metrics
        p_series = devc.get(pressure_col, np.zeros_like(t_devc))
        p_post = p_series[t_devc >= (t_discharge_s - 0.1)]
        p_max = float(np.max(p_post)) if len(p_post) > 0 else 0.0
        p_min = float(np.min(p_post)) if len(p_post) > 0 else 0.0
        within_limit = (p_max <= structural_limit_pa) and (abs(p_min) <= structural_limit_pa)

        # Concentration & hold-time stratification metrics
        vf_low = 100.0 * devc[conc_low_col] if conc_low_col in devc else None
        vf_high = 100.0 * devc[conc_high_col] if conc_high_col in devc else None

        ext_conc: Optional[float] = None
        hold_low_init: Optional[float] = None
        hold_low_final: Optional[float] = None
        hold_high_final: Optional[float] = None
        strat_ratio: Optional[float] = None

        if vf_low is not None:
            if t_ext is not None:
                ext_conc = float(np.interp(t_ext, t_devc, vf_low))
            else:
                ext_conc = float(np.max(vf_low))

            t_end_dis = t_discharge_s + spec.discharge_time_s
            idx_hold_0 = int(np.argmin(np.abs(t_devc - min(t_end_dis + 2.0, float(t_devc[-1]) * 0.6))))
            hold_low_init = float(vf_low[idx_hold_0])
            hold_low_final = float(vf_low[-1])
            if vf_high is not None:
                hold_high_final = float(vf_high[-1])
                if hold_high_final > 1.0e-3:
                    strat_ratio = hold_low_final / hold_high_final

        # Fluorocarbon HF thermal decomposition byproduct estimate
        # Empirical Su & Kim / NRL correlation: dm_HF/dt = k_HF * Q_fire(MW) * C_agent(%vol)
        hf_mass_g = 0.0
        hf_ppm = 0.0
        if spec.fluorine_atoms > 0 and spec.hf_yield_g_per_mj_pct > 0.0 and vf_low is not None:
            c_on_hrr_t = np.interp(t_hrr, t_devc, vf_low)
            active = t_hrr >= t_discharge_s
            integrand = (hrr[active] * 1.0e-3) * np.maximum(0.0, c_on_hrr_t[active])  # MW * %vol
            exposure_mj_pct = (
                float(np.trapezoid(integrand, t_hrr[active]))
                if hasattr(np, "trapezoid")
                else float(np.trapz(integrand, t_hrr[active]))
            )
            hf_mass_g = spec.hf_yield_g_per_mj_pct * exposure_mj_pct
            # Convert m_HF [g] in enclosure volume V [m3] at 293 K, 1 atm to ppm(v)
            n_total_mol = (P_ATM * volume_m3) / (R_UNIV * 293.15)
            n_hf_mol = hf_mass_g / 20.006
            hf_ppm = 1.0e6 * (n_hf_mol / max(n_total_mol, 1.0e-6))

        return SuppressionMetrics(
            case_id=case_id,
            agent_key=spec.key,
            extinguished=extinguished,
            extinction_time_s=round(t_ext, 3) if t_ext is not None else None,
            discharge_start_s=t_discharge_s,
            peak_hrr_kw=round(peak_hrr, 3),
            residual_hrr_kw=round(res_hrr, 4),
            measured_mec_or_conc_pct=round(ext_conc, 3) if ext_conc is not None else None,
            reference_mec_pct=spec.cup_burner_mec_heptane_pct,
            mec_rel_error_pct=None,
            peak_overpressure_pa=round(p_max, 2),
            peak_underpressure_pa=round(p_min, 2),
            structural_limit_pa=structural_limit_pa,
            pressure_within_structural_limit=within_limit,
            hold_lower_conc_initial_pct=round(hold_low_init, 3) if hold_low_init is not None else None,
            hold_lower_conc_final_pct=round(hold_low_final, 3) if hold_low_final is not None else None,
            hold_upper_conc_final_pct=round(hold_high_final, 3) if hold_high_final is not None else None,
            hold_stratification_ratio=round(strat_ratio, 3) if strat_ratio is not None else None,
            estimated_hf_mass_g=round(hf_mass_g, 4),
            estimated_hf_ppm=round(hf_ppm, 2),
            hf_below_idlh_30ppm=bool(hf_ppm < 30.0),
            notes=f"Enclosure flooding & damper analysis ({spec.standard})",
        )


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Clean-Agent, Inert-Gas, Aerosol & Water-Mist FDS Toolkit"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate NFPA FDS suppression input block")
    p_gen.add_argument("--agent", required=True, choices=list(AGENT_LIBRARY.keys()))
    p_gen.add_argument("--volume", type=float, default=36.0, help="Enclosure volume (m3)")
    p_gen.add_argument("--structural-limit", type=float, default=250.0, help="Wall limit (Pa)")
    p_gen.add_argument("--t-discharge", type=float, default=15.0, help="Discharge start (s)")
    p_gen.add_argument("--no-damper", action="store_true", help="Omit HVAC relief damper")
    p_gen.add_argument("-o", "--output", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "generate":
        designer = CleanAgentDesigner(
            volume_m3=args.volume,
            structural_limit_pa=args.structural_limit,
        )
        block = designer.generate_fds_block(
            agent_key=args.agent,
            t_discharge_s=args.t_discharge,
            enable_damper=not args.no_damper,
        )
        if args.output:
            args.output.write_text(block + "\n")
        else:
            print(block)


if __name__ == "__main__":
    _cli()
