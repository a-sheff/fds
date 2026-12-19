"""
Practicing Building-FPE Tenability & Code-Compliance Engine.

Evaluates live FDS simulation outputs (*_devc.csv, *_hrr.csv, *_hvac.csv) against:
1. Occupant tenability at 1.8 m head height (SFPE / NFPA 92 / ISO 13571):
   - Visibility >= 10.0 m
   - Gas Temperature <= 60.0 C
   - Fractional Effective Dose (FED) < 0.3
   - Available Safe Egress Time: ASET >= 1.5 * RSET
2. NFPA 92 (Section 6.3.2) / IBC (Section 909.6.3) Makeup Air Velocity Limit:
   - v_makeup <= 1.02 m/s (200 ft/min)
3. NFPA 92 (Section 5.7) Exhaust Plugholing Froude Number Check:
   - V_max = 4.16 * gamma * d^(5/2) * sqrt((T_s - T_0) / T_0)  [T_s, T_0 in Kelvin]
   - Fr_plug = V_vent / (gamma * sqrt(g * d^5 * (T_s - T_0) / T_0)) <= Fr_crit (1.3284)
4. Structural Fire Engineering Peak Ceiling / Target Limits:
   - Peak Adiabatic Surface Temperature (AST) <= max_ast_c
   - Peak Target Heat Flux <= max_heat_flux_kwm2
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .parsers import FDSCSVData

GRAVITY_MS2 = 9.80665
NFPA92_PLUG_COEFF = 4.16
NFPA92_FR_CRIT = NFPA92_PLUG_COEFF / math.sqrt(GRAVITY_MS2)  # ~1.32843


@dataclass
class ComplianceConfig:
    """Declarative thresholds and DEVC mappings for FPE code-compliance checks."""

    rset_s: float = 60.0
    aset_safety_factor: float = 1.5
    min_visibility_m: float = 10.0
    max_gas_temp_c: float = 60.0
    max_fed: float = 0.30
    max_makeup_vel_ms: float = 1.02
    plugholing_gamma: float = 1.0
    exhaust_elevation_m: float = 6.0
    design_smoke_interface_m: Optional[float] = None
    max_fr_plugholing: float = NFPA92_FR_CRIT
    max_ast_c: float = 350.0
    max_heat_flux_kwm2: float = 25.0

    # DEVC column ID mappings in *_devc.csv / *_hvac.csv
    visibility_devcs: List[str] = field(default_factory=list)
    temperature_devcs: List[str] = field(default_factory=list)
    fed_devcs: List[str] = field(default_factory=list)
    makeup_vel_devcs: List[str] = field(default_factory=list)
    layer_height_devcs: List[str] = field(default_factory=list)
    upper_temp_devcs: List[str] = field(default_factory=list)
    lower_temp_devcs: List[str] = field(default_factory=list)
    ast_devcs: List[str] = field(default_factory=list)
    heat_flux_devcs: List[str] = field(default_factory=list)
    hvac_exhaust_duct_ids: List[str] = field(default_factory=list)
    hvac_duct_vel_devcs: List[str] = field(default_factory=list)
    hvac_duct_area_m2: float = 0.64

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComplianceConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class ConstraintEval:
    """Result of evaluating a single engineering constraint g(x) >= 0."""

    name: str
    passed: bool
    value: float
    limit: float
    sense: str  # '>=' or '<='
    margin: float  # Positive => feasible, Negative => violated
    normalized_margin: float  # Dimensionless scaled margin for GP/cEI
    units: str
    code_reference: str


@dataclass
class ComplianceResult:
    """Full building-FPE tenability and code-compliance evaluation summary."""

    all_passed: bool
    aset_s: float
    rset_s: float
    required_aset_s: float
    aset_margin_s: float
    governing_tenability_mode: str
    min_visibility_1p8m_m: float
    max_gas_temp_1p8m_c: float
    max_fed_1p8m: float
    makeup_vel_ms: float
    exhaust_flow_total_m3s: float
    exhaust_flow_per_vent_m3s: float
    smoke_layer_height_m: float
    smoke_layer_depth_m: float
    upper_layer_temp_k: float
    lower_layer_temp_k: float
    plugholing_vmax_m3s: float
    plugholing_froude: float
    peak_ast_c: float
    peak_heat_flux_kwm2: float
    peak_hrr_kw: float
    constraints: Dict[str, ConstraintEval]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "all_passed": bool(self.all_passed),
            "aset_s": float(self.aset_s),
            "rset_s": float(self.rset_s),
            "required_aset_s": float(self.required_aset_s),
            "aset_margin_s": float(self.aset_margin_s),
            "governing_tenability_mode": self.governing_tenability_mode,
            "min_visibility_1p8m_m": float(self.min_visibility_1p8m_m),
            "max_gas_temp_1p8m_c": float(self.max_gas_temp_1p8m_c),
            "max_fed_1p8m": float(self.max_fed_1p8m),
            "makeup_vel_ms": float(self.makeup_vel_ms),
            "exhaust_flow_total_m3s": float(self.exhaust_flow_total_m3s),
            "exhaust_flow_per_vent_m3s": float(self.exhaust_flow_per_vent_m3s),
            "smoke_layer_height_m": float(self.smoke_layer_height_m),
            "smoke_layer_depth_m": float(self.smoke_layer_depth_m),
            "upper_layer_temp_k": float(self.upper_layer_temp_k),
            "lower_layer_temp_k": float(self.lower_layer_temp_k),
            "plugholing_vmax_m3s": float(self.plugholing_vmax_m3s),
            "plugholing_froude": float(self.plugholing_froude),
            "peak_ast_c": float(self.peak_ast_c),
            "peak_heat_flux_kwm2": float(self.peak_heat_flux_kwm2),
            "peak_hrr_kw": float(self.peak_hrr_kw),
            "constraints": {
                k: {
                    "passed": bool(v.passed),
                    "value": float(v.value),
                    "limit": float(v.limit),
                    "sense": v.sense,
                    "margin": float(v.margin),
                    "normalized_margin": float(v.normalized_margin),
                    "units": v.units,
                    "code_reference": v.code_reference,
                }
                for k, v in self.constraints.items()
            },
        }


def _first_crossing_time(
    time_s: np.ndarray,
    series: np.ndarray,
    threshold: float,
    sense: str,
) -> Optional[float]:
    """
    Find exact linearly-interpolated first time t at which series violates threshold.
    sense == '>=' means compliant while series >= threshold (violates when series < threshold).
    sense == '<=' means compliant while series <= threshold (violates when series > threshold).
    """
    valid = np.isfinite(time_s) & np.isfinite(series)
    t = time_s[valid]
    y = series[valid]
    if len(t) == 0:
        return None

    if sense == ">=":
        viol_idx = np.where(y < threshold)[0]
    else:
        viol_idx = np.where(y > threshold)[0]

    if len(viol_idx) == 0:
        return None

    i = int(viol_idx[0])
    if i == 0:
        return float(t[0])

    t0, t1 = float(t[i - 1]), float(t[i])
    y0, y1 = float(y[i - 1]), float(y[i])
    if abs(y1 - y0) < 1e-12:
        return t1
    frac = np.clip((threshold - y0) / (y1 - y0), 0.0, 1.0)
    return t0 + float(frac) * (t1 - t0)


def compute_plugholing_froude(
    exhaust_flow_per_vent_m3s: float,
    smoke_depth_m: float,
    upper_temp_k: float,
    lower_temp_k: float,
    gamma: float = 1.0,
) -> Tuple[float, float]:
    """
    Compute NFPA 92 Section 5.7 maximum non-plugholing flow V_max (m3/s) and
    dimensionless exhaust plugholing Froude number Fr_plug.

    Both upper_temp_k and lower_temp_k MUST be in Kelvin.
    Returns (vmax_m3s, fr_plug).
    """
    if upper_temp_k < 200.0 or lower_temp_k < 200.0:
        raise ValueError(
            f"Plugholing temperatures must be in Kelvin (>= 200 K), "
            f"got T_s={upper_temp_k:.2f}, T_0={lower_temp_k:.2f}"
        )
    d_eff = max(float(smoke_depth_m), 0.05)
    t0 = max(float(lower_temp_k), 250.0)
    dt_k = max(float(upper_temp_k) - t0, 0.5)
    gamma_eff = max(float(gamma), 0.1)

    buoyancy_ratio = dt_k / t0
    vmax = NFPA92_PLUG_COEFF * gamma_eff * (d_eff ** 2.5) * math.sqrt(buoyancy_ratio)
    denom = gamma_eff * math.sqrt(GRAVITY_MS2 * (d_eff ** 5) * buoyancy_ratio)
    fr_plug = abs(float(exhaust_flow_per_vent_m3s)) / max(denom, 1e-9)
    return float(vmax), float(fr_plug)


def evaluate_fpe_compliance(
    cfg: ComplianceConfig,
    devc_data: FDSCSVData,
    hrr_data: Optional[FDSCSVData] = None,
    hvac_data: Optional[FDSCSVData] = None,
    design_params: Optional[Dict[str, Any]] = None,
) -> ComplianceResult:
    """
    Evaluate all FPE tenability, NFPA 92 / IBC 909 smoke-control, and structural
    thermal constraints on live FDS output data.
    """
    params = design_params or {}
    time_s = devc_data.get_series("Time", target_unit="s")
    t_end = float(np.nanmax(time_s)) if len(time_s) > 0 else 0.0

    # 1. Occupant Tenability at 1.8 m head height
    aset_s = t_end
    governing_mode = "none (tenable_to_t_end)"

    min_vis_m = 30.0
    for cid in cfg.visibility_devcs:
        if devc_data.has_column(cid):
            vis = devc_data.get_series(cid, target_unit="m")
            v_min_col = float(np.nanmin(vis))
            min_vis_m = min(min_vis_m, v_min_col)
            t_cross = _first_crossing_time(time_s, vis, cfg.min_visibility_m, sense=">=")
            if t_cross is not None and t_cross < aset_s:
                aset_s = t_cross
                governing_mode = f"visibility:{cid}"

    max_tgas_c = 20.0
    for cid in cfg.temperature_devcs:
        if devc_data.has_column(cid):
            tgas_c = devc_data.get_series(cid, target_unit="C")
            max_tgas_c = max(max_tgas_c, float(np.nanmax(tgas_c)))
            t_cross = _first_crossing_time(time_s, tgas_c, cfg.max_gas_temp_c, sense="<=")
            if t_cross is not None and t_cross < aset_s:
                aset_s = t_cross
                governing_mode = f"temperature:{cid}"

    max_fed_val = 0.0
    for cid in cfg.fed_devcs:
        if devc_data.has_column(cid):
            fed = devc_data.get_series(cid)
            max_fed_val = max(max_fed_val, float(np.nanmax(fed)))
            t_cross = _first_crossing_time(time_s, fed, cfg.max_fed, sense="<=")
            if t_cross is not None and t_cross < aset_s:
                aset_s = t_cross
                governing_mode = f"fed:{cid}"

    required_aset_s = cfg.aset_safety_factor * cfg.rset_s
    aset_margin_s = aset_s - required_aset_s

    # 2. NFPA 92 / IBC 909 Makeup Air Velocity Limit (<= 1.02 m/s)
    v_design = float(params.get("makeup_vel_ms", 0.0))
    if v_design <= 0.0 and "makeup_area_m2" in params and "exhaust_flow_m3s" in params:
        area = max(float(params["makeup_area_m2"]), 1e-6)
        v_design = float(params.get("makeup_flow_m3s", params["exhaust_flow_m3s"])) / area

    v_meas_max = 0.0
    # Use quasi-steady window (t >= 0.2 * t_end) to avoid t=0 impulse artifacts if any
    steady_mask = time_s >= 0.20 * t_end
    if not np.any(steady_mask):
        steady_mask = np.ones_like(time_s, dtype=bool)

    for cid in cfg.makeup_vel_devcs:
        if devc_data.has_column(cid):
            vel_arr = np.abs(devc_data.get_series(cid, target_unit="m/s"))
            v_meas_max = max(v_meas_max, float(np.nanmax(vel_arr[steady_mask])))

    v_makeup_ms = max(v_design, v_meas_max)

    # 3. Exhaust Flow & Plugholing Froude Number Check (NFPA 92 Section 5.7)
    q_total_m3s = float(params.get("exhaust_flow_m3s", 0.0))
    if hvac_data is not None and cfg.hvac_exhaust_duct_ids:
        q_hvac_sum = 0.0
        found_duct = False
        for did in cfg.hvac_exhaust_duct_ids:
            # FDS *_hvac.csv names duct volume flow columns e.g. "<DUCT_ID> Volume Flow" or similar
            for hcol in hvac_data.column_order:
                if did in hcol and ("VOLUME" in hcol.upper() or "FLOW" in hcol.upper()):
                    if hvac_data.units.get(hcol, "").lower() == "m3/s":
                        q_series = np.abs(hvac_data.get_series(hcol))
                        q_hvac_sum += float(np.nanmean(q_series[-max(1, len(q_series) // 3):]))
                        found_duct = True
                        break
        if found_duct and q_hvac_sum > 0.0:
            q_total_m3s = q_hvac_sum
    elif cfg.hvac_duct_vel_devcs:
        q_devc_sum = 0.0
        found_v = False
        for vcid in cfg.hvac_duct_vel_devcs:
            if devc_data.has_column(vcid):
                v_duct = np.abs(devc_data.get_series(vcid, target_unit="m/s"))
                q_devc_sum += cfg.hvac_duct_area_m2 * float(np.nanmean(v_duct[steady_mask]))
                found_v = True
        if found_v and q_devc_sum > 0.0:
            q_total_m3s = q_devc_sum

    n_vents = max(int(round(float(params.get("num_exhaust_vents", 1)))), 1)
    q_per_vent_m3s = q_total_m3s / float(n_vents)

    # Smoke layer interface height and upper/lower temperatures over quasi-steady second half
    late_mask = time_s >= 0.50 * t_end
    if not np.any(late_mask):
        late_mask = np.ones_like(time_s, dtype=bool)

    z_exhaust = float(params.get("exhaust_elevation_m", cfg.exhaust_elevation_m))
    z_layers: List[float] = []
    for cid in cfg.layer_height_devcs:
        if devc_data.has_column(cid):
            zl = devc_data.get_series(cid, target_unit="m")
            z_layers.append(float(np.nanmean(zl[late_mask])))
    z_layer_m = min(z_layers) if z_layers else 0.6 * z_exhaust
    # Per NFPA 92 Sec 5.7.1, plugholing smoke depth d is evaluated at the design smoke
    # layer interface elevation z_design whenever exhaust lifts the actual layer higher than z_design
    z_interface_eff = (
        min(z_layer_m, float(cfg.design_smoke_interface_m))
        if cfg.design_smoke_interface_m is not None
        else z_layer_m
    )
    smoke_depth_m = max(z_exhaust - z_interface_eff, 0.05)

    t_uppers_k: List[float] = []
    for cid in cfg.upper_temp_devcs:
        if devc_data.has_column(cid):
            tu_k = devc_data.get_series(cid, target_unit="K")
            t_uppers_k.append(float(np.nanmean(tu_k[late_mask])))
    upper_temp_k = max(t_uppers_k) if t_uppers_k else (273.15 + max(max_tgas_c, 45.0))

    t_lowers_k: List[float] = []
    for cid in cfg.lower_temp_devcs:
        if devc_data.has_column(cid):
            tl_k = devc_data.get_series(cid, target_unit="K")
            t_lowers_k.append(float(np.nanmean(tl_k[late_mask])))
    lower_temp_k = min(t_lowers_k) if t_lowers_k else 293.15

    gamma = float(params.get("plugholing_gamma", cfg.plugholing_gamma))
    vmax_plug_m3s, fr_plug = compute_plugholing_froude(
        exhaust_flow_per_vent_m3s=q_per_vent_m3s,
        smoke_depth_m=smoke_depth_m,
        upper_temp_k=upper_temp_k,
        lower_temp_k=lower_temp_k,
        gamma=gamma,
    )

    # 4. Structural Peak AST and Heat Flux Ceiling
    peak_ast_c = 20.0
    for cid in cfg.ast_devcs:
        if devc_data.has_column(cid):
            ast_c = devc_data.get_series(cid, target_unit="C")
            peak_ast_c = max(peak_ast_c, float(np.nanmax(ast_c)))

    peak_hf_kwm2 = 0.0
    for cid in cfg.heat_flux_devcs:
        if devc_data.has_column(cid):
            hf_kwm2 = np.abs(devc_data.get_series(cid, target_unit="kW/m2"))
            peak_hf_kwm2 = max(peak_hf_kwm2, float(np.nanmax(hf_kwm2)))

    peak_hrr_kw = 0.0
    if hrr_data is not None and hrr_data.has_column("HRR"):
        peak_hrr_kw = float(np.nanmax(hrr_data.get_series("HRR", target_unit="kW")))

    # Assemble individual code-compliance constraint records
    constraints: Dict[str, ConstraintEval] = {}

    constraints["aset_margin"] = ConstraintEval(
        name="aset_margin",
        passed=(aset_s >= required_aset_s),
        value=aset_s,
        limit=required_aset_s,
        sense=">=",
        margin=aset_margin_s,
        normalized_margin=aset_margin_s / max(required_aset_s, 1.0),
        units="s",
        code_reference="NFPA 92 / SFPE Tenability (ASET >= 1.5 * RSET at z = 1.8 m)",
    )

    vis_margin = min_vis_m - cfg.min_visibility_m
    constraints["visibility_1p8m"] = ConstraintEval(
        name="visibility_1p8m",
        passed=(aset_s >= required_aset_s) if governing_mode.startswith("visibility") else (
            _first_crossing_time(
                time_s[time_s <= required_aset_s],
                np.minimum.reduce([
                    devc_data.get_series(c, target_unit="m")[time_s <= required_aset_s]
                    for c in cfg.visibility_devcs if devc_data.has_column(c)
                ]),
                cfg.min_visibility_m,
                ">=",
            ) is None if any(devc_data.has_column(c) for c in cfg.visibility_devcs) else True
        ),
        value=min_vis_m,
        limit=cfg.min_visibility_m,
        sense=">=",
        margin=vis_margin,
        normalized_margin=vis_margin / max(cfg.min_visibility_m, 1.0),
        units="m",
        code_reference="SFPE / ISO 13571 Visibility >= 10 m at 1.8 m head height",
    )

    # Note: strictly enforce visibility, temperature, and FED over [0, required_aset_s] AND report global extrema
    t_req_mask = time_s <= min(required_aset_s, t_end)
    if not np.any(t_req_mask):
        t_req_mask = np.ones_like(time_s, dtype=bool)

    min_vis_req = min(
        (float(np.nanmin(devc_data.get_series(c, target_unit="m")[t_req_mask]))
         for c in cfg.visibility_devcs if devc_data.has_column(c)),
        default=30.0,
    )
    constraints["visibility_1p8m"] = ConstraintEval(
        name="visibility_1p8m",
        passed=(min_vis_req >= cfg.min_visibility_m),
        value=min_vis_req,
        limit=cfg.min_visibility_m,
        sense=">=",
        margin=min_vis_req - cfg.min_visibility_m,
        normalized_margin=(min_vis_req - cfg.min_visibility_m) / max(cfg.min_visibility_m, 1.0),
        units="m",
        code_reference="SFPE / ISO 13571 Visibility >= 10 m at 1.8 m during 1.5*RSET",
    )

    max_tgas_req = max(
        (float(np.nanmax(devc_data.get_series(c, target_unit="C")[t_req_mask]))
         for c in cfg.temperature_devcs if devc_data.has_column(c)),
        default=20.0,
    )
    constraints["gas_temp_1p8m"] = ConstraintEval(
        name="gas_temp_1p8m",
        passed=(max_tgas_req <= cfg.max_gas_temp_c),
        value=max_tgas_req,
        limit=cfg.max_gas_temp_c,
        sense="<=",
        margin=cfg.max_gas_temp_c - max_tgas_req,
        normalized_margin=(cfg.max_gas_temp_c - max_tgas_req) / max(cfg.max_gas_temp_c, 1.0),
        units="C",
        code_reference="SFPE / ISO 13571 T_gas <= 60 C at 1.8 m during 1.5*RSET",
    )

    max_fed_req = max(
        (float(np.nanmax(devc_data.get_series(c)[t_req_mask]))
         for c in cfg.fed_devcs if devc_data.has_column(c)),
        default=0.0,
    )
    constraints["fed_1p8m"] = ConstraintEval(
        name="fed_1p8m",
        passed=(max_fed_req < cfg.max_fed),
        value=max_fed_req,
        limit=cfg.max_fed,
        sense="<=",
        margin=cfg.max_fed - max_fed_req,
        normalized_margin=(cfg.max_fed - max_fed_req) / max(cfg.max_fed, 0.01),
        units="---",
        code_reference="NFPA 101 / ISO 13571 FED < 0.3 at 1.8 m during 1.5*RSET",
    )

    v_margin = cfg.max_makeup_vel_ms - v_makeup_ms
    constraints["makeup_velocity"] = ConstraintEval(
        name="makeup_velocity",
        passed=(v_makeup_ms <= cfg.max_makeup_vel_ms + 1e-6),
        value=v_makeup_ms,
        limit=cfg.max_makeup_vel_ms,
        sense="<=",
        margin=v_margin,
        normalized_margin=v_margin / max(cfg.max_makeup_vel_ms, 0.1),
        units="m/s",
        code_reference="NFPA 92 Sec 6.3.2 / IBC Sec 909.6.3 Makeup Air Velocity <= 1.02 m/s",
    )

    fr_margin = cfg.max_fr_plugholing - fr_plug
    constraints["plugholing_froude"] = ConstraintEval(
        name="plugholing_froude",
        passed=(fr_plug <= cfg.max_fr_plugholing),
        value=fr_plug,
        limit=cfg.max_fr_plugholing,
        sense="<=",
        margin=fr_margin,
        normalized_margin=fr_margin / max(cfg.max_fr_plugholing, 0.1),
        units="---",
        code_reference="NFPA 92 Sec 5.7 Exhaust Plugholing Froude Number <= 1.328",
    )

    if cfg.ast_devcs:
        ast_margin = cfg.max_ast_c - peak_ast_c
        constraints["structural_peak_ast"] = ConstraintEval(
            name="structural_peak_ast",
            passed=(peak_ast_c <= cfg.max_ast_c),
            value=peak_ast_c,
            limit=cfg.max_ast_c,
            sense="<=",
            margin=ast_margin,
            normalized_margin=ast_margin / max(cfg.max_ast_c, 1.0),
            units="C",
            code_reference="SFPE Structural Fire Ceiling Peak AST Limit",
        )

    if cfg.heat_flux_devcs:
        hf_margin = cfg.max_heat_flux_kwm2 - peak_hf_kwm2
        constraints["structural_peak_heat_flux"] = ConstraintEval(
            name="structural_peak_heat_flux",
            passed=(peak_hf_kwm2 <= cfg.max_heat_flux_kwm2),
            value=peak_hf_kwm2,
            limit=cfg.max_heat_flux_kwm2,
            sense="<=",
            margin=hf_margin,
            normalized_margin=hf_margin / max(cfg.max_heat_flux_kwm2, 1.0),
            units="kW/m2",
            code_reference="SFPE Structural Target Peak Heat Flux Limit",
        )

    all_passed = all(c.passed for c in constraints.values())

    return ComplianceResult(
        all_passed=all_passed,
        aset_s=aset_s,
        rset_s=cfg.rset_s,
        required_aset_s=required_aset_s,
        aset_margin_s=aset_margin_s,
        governing_tenability_mode=governing_mode,
        min_visibility_1p8m_m=min_vis_m,
        max_gas_temp_1p8m_c=max_tgas_c,
        max_fed_1p8m=max_fed_val,
        makeup_vel_ms=v_makeup_ms,
        exhaust_flow_total_m3s=q_total_m3s,
        exhaust_flow_per_vent_m3s=q_per_vent_m3s,
        smoke_layer_height_m=z_layer_m,
        smoke_layer_depth_m=smoke_depth_m,
        upper_layer_temp_k=upper_temp_k,
        lower_layer_temp_k=lower_temp_k,
        plugholing_vmax_m3s=vmax_plug_m3s,
        plugholing_froude=fr_plug,
        peak_ast_c=peak_ast_c,
        peak_heat_flux_kwm2=peak_hf_kwm2,
        peak_hrr_kw=peak_hrr_kw,
        constraints=constraints,
    )
