"""
Declarative Parameterized FDS Study Engine (YAML Manifest + Jinja2 .fds.j2 + Live FDS Runner).

Supports:
- Continuous, integer, and discrete parameter spaces mapped cleanly to/from [0, 1]^D;
- Grid-fidelity levels (coarse 2*dx vs fine dx) with arbitrary Jinja2 template context;
- Parallel or sequential live FDS execution with clean environment isolation;
- Built-in evaluators for:
  (a) Building-FPE smoke-control & tenability code compliance ('fpe_smoke_control'), and
  (b) Inverse solid-phase pyrolysis calibration ('pyrolysis_calibration') combining
      FDS TGA_ANALYSIS=.TRUE. and SOLID_PHASE_ONLY=.TRUE. runs against experimental CSVs.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jinja2
import numpy as np
import yaml

from .compliance import ComplianceConfig, ComplianceResult, evaluate_fpe_compliance
from .parsers import FDSCSVData, FDSOutSummary, parse_fds_csv, parse_fds_out


@dataclass
class ParameterSpec:
    """Specification of a single design or calibration parameter."""

    name: str
    param_type: str  # 'continuous', 'integer', 'discrete'
    bounds: Optional[Tuple[float, float]] = None
    values: Optional[List[Any]] = None
    log_scale: bool = False
    units: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        pt = self.param_type.lower()
        self.param_type = pt
        if pt in ("continuous", "integer"):
            if self.bounds is None or len(self.bounds) != 2:
                raise ValueError(f"Parameter '{self.name}' requires [low, high] bounds.")
            low, high = float(self.bounds[0]), float(self.bounds[1])
            if low >= high:
                raise ValueError(f"Parameter '{self.name}' bounds must satisfy low < high.")
            if self.log_scale and low <= 0.0:
                raise ValueError(f"Log-scale parameter '{self.name}' must have low > 0.")
            self.bounds = (low, high)
        elif pt == "discrete":
            if not self.values or len(self.values) < 1:
                raise ValueError(f"Discrete parameter '{self.name}' requires non-empty values.")
        else:
            raise ValueError(f"Unknown param_type '{self.param_type}' for '{self.name}'.")

    def decode(self, u: float) -> Any:
        """Map normalized coordinate u in [0, 1] to physical parameter value."""
        u_c = float(np.clip(u, 0.0, 1.0))
        if self.param_type == "continuous":
            assert self.bounds is not None
            lo, hi = self.bounds
            if self.log_scale:
                return float(10.0 ** (math.log10(lo) + u_c * (math.log10(hi) - math.log10(lo))))
            return float(lo + u_c * (hi - lo))
        elif self.param_type == "integer":
            assert self.bounds is not None
            lo_i, hi_i = int(round(self.bounds[0])), int(round(self.bounds[1]))
            n_vals = hi_i - lo_i + 1
            idx = min(int(math.floor(u_c * n_vals)), n_vals - 1)
            return int(lo_i + idx)
        else:  # discrete
            assert self.values is not None
            n_vals = len(self.values)
            idx = min(int(math.floor(u_c * n_vals)), n_vals - 1)
            return self.values[idx]

    def encode(self, val: Any) -> float:
        """Map physical parameter value to normalized coordinate u in [0, 1]."""
        if self.param_type == "continuous":
            assert self.bounds is not None
            lo, hi = self.bounds
            v = float(val)
            if self.log_scale:
                u = (math.log10(max(v, 1e-30)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
            else:
                u = (v - lo) / (hi - lo)
            return float(np.clip(u, 0.0, 1.0))
        elif self.param_type == "integer":
            assert self.bounds is not None
            lo_i, hi_i = int(round(self.bounds[0])), int(round(self.bounds[1]))
            if hi_i == lo_i:
                return 0.5
            idx = int(round(float(val))) - lo_i
            n_vals = hi_i - lo_i + 1
            return float(np.clip((idx + 0.5) / n_vals, 0.0, 1.0))
        else:
            assert self.values is not None
            n_vals = len(self.values)
            if n_vals == 1:
                return 0.5
            try:
                idx = self.values.index(val)
            except ValueError:
                diffs = [abs(float(v) - float(val)) for v in self.values]
                idx = int(np.argmin(diffs))
            return float(np.clip((idx + 0.5) / n_vals, 0.0, 1.0))


@dataclass
class FidelitySpec:
    """Grid/discretization fidelity definition (e.g., coarse 2*dx vs fine dx)."""

    name: str
    dx: float
    cost_weight: float = 1.0
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StudyManifest:
    """Declarative optimization / calibration study specification parsed from YAML."""

    study_name: str
    study_type: str  # 'fpe_smoke_control' or 'pyrolysis_calibration'
    description: str
    base_dir: Path
    output_dir: Path
    fds_executable: Path
    templates: Dict[str, Path]  # e.g. {'main': Path('atrium.fds.j2')} or {'tga': ..., 'gasif': ...}
    parameters: List[ParameterSpec]
    fidelities: Dict[str, FidelitySpec]
    compliance_config: Optional[ComplianceConfig] = None
    objective_config: Dict[str, Any] = field(default_factory=dict)
    calibration_config: Dict[str, Any] = field(default_factory=dict)
    optimizer_config: Dict[str, Any] = field(default_factory=dict)
    omp_num_threads: int = 1
    max_parallel_runs: int = 4

    @property
    def dim(self) -> int:
        return len(self.parameters)

    @property
    def param_names(self) -> List[str]:
        return [p.name for p in self.parameters]

    def decode_vector(self, u_vec: Sequence[float]) -> Dict[str, Any]:
        if len(u_vec) != len(self.parameters):
            raise ValueError(f"Expected vector of length {len(self.parameters)}, got {len(u_vec)}")
        return {p.name: p.decode(float(u_vec[i])) for i, p in enumerate(self.parameters)}

    def encode_params(self, params: Dict[str, Any]) -> np.ndarray:
        return np.array([p.encode(params[p.name]) for p in self.parameters], dtype=float)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "StudyManifest":
        yp = Path(yaml_path).resolve()
        base = yp.parent
        raw = yaml.safe_load(yp.read_text(encoding="utf-8"))

        def _resolve(p_str: str) -> Path:
            p = Path(p_str)
            return p if p.is_absolute() else (base / p).resolve()

        templates: Dict[str, Path] = {}
        if "template_file" in raw:
            templates["main"] = _resolve(raw["template_file"])
        if "templates" in raw:
            for k, v in raw["templates"].items():
                templates[k] = _resolve(v)
        if not templates:
            raise ValueError(f"Manifest {yp} must define 'template_file' or 'templates'.")

        params: List[ParameterSpec] = []
        for pdict in raw.get("parameters", []):
            bounds = tuple(pdict["bounds"]) if "bounds" in pdict else None
            params.append(
                ParameterSpec(
                    name=pdict["name"],
                    param_type=pdict.get("type", "continuous"),
                    bounds=bounds,  # type: ignore[arg-type]
                    values=pdict.get("values"),
                    log_scale=bool(pdict.get("log_scale", False)),
                    units=pdict.get("units", ""),
                    description=pdict.get("description", ""),
                )
            )

        fids: Dict[str, FidelitySpec] = {}
        for fname, fdict in raw.get("fidelities", {}).items():
            fids[fname] = FidelitySpec(
                name=fname,
                dx=float(fdict.get("dx", 1.0)),
                cost_weight=float(fdict.get("cost_weight", 1.0)),
                context=dict(fdict.get("context", {})),
            )

        comp_cfg = (
            ComplianceConfig.from_dict(raw["compliance"])
            if "compliance" in raw and raw["compliance"]
            else None
        )

        return cls(
            study_name=raw["study_name"],
            study_type=raw.get("study_type", "fpe_smoke_control"),
            description=raw.get("description", ""),
            base_dir=base,
            output_dir=_resolve(raw.get("output_dir", ".")),
            fds_executable=_resolve(raw["fds_executable"]),
            templates=templates,
            parameters=params,
            fidelities=fids,
            compliance_config=comp_cfg,
            objective_config=dict(raw.get("objective", {})),
            calibration_config=dict(raw.get("calibration", {})),
            optimizer_config=dict(raw.get("optimizer", {})),
            omp_num_threads=int(raw.get("omp_num_threads", 1)),
            max_parallel_runs=int(raw.get("max_parallel_runs", 4)),
        )


@dataclass
class SimulationResult:
    """Complete record of one live FDS evaluation (at coarse or fine fidelity)."""

    eval_id: str
    fidelity: str
    u_vector: List[float]
    params: Dict[str, Any]
    objective: float  # Primary scalar objective to MINIMIZE
    feasible: bool
    constraint_margins: Dict[str, float]  # Dimensionless normalized margins g_m(x) >= 0
    secondary_objectives: Dict[str, float]  # For Pareto front extraction
    aset_margin_s: float  # Key engineering margin for Sobol sensitivity analysis
    wall_time_s: float
    fds_cpu_time_s: float
    total_cells: int
    run_dir: Path
    artifacts: Dict[str, str]
    compliance: Optional[ComplianceResult] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "fidelity": self.fidelity,
            "u_vector": [float(v) for v in self.u_vector],
            "params": {k: (float(v) if isinstance(v, (int, float, np.number)) and not isinstance(v, bool) else v)
                       for k, v in self.params.items()},
            "objective": float(self.objective),
            "feasible": bool(self.feasible),
            "constraint_margins": {k: float(v) for k, v in self.constraint_margins.items()},
            "secondary_objectives": {k: float(v) for k, v in self.secondary_objectives.items()},
            "aset_margin_s": float(self.aset_margin_s),
            "wall_time_s": float(self.wall_time_s),
            "fds_cpu_time_s": float(self.fds_cpu_time_s),
            "total_cells": int(self.total_cells),
            "run_dir": str(self.run_dir),
            "artifacts": dict(self.artifacts),
            "compliance": self.compliance.to_dict() if self.compliance else None,
            "metrics": dict(self.metrics),
        }


def _snap_to_grid(val: float, dx: float, lo: float, hi: float) -> float:
    """Snap coordinate cleanly to FDS Cartesian grid multiple dx within [lo, hi]."""
    snapped = round(val / dx) * dx
    return float(np.clip(snapped, lo, hi))


class FDSStudyRunner:
    """Renders Jinja2 .fds.j2 decks, executes live FDS runs, and evaluates objectives/constraints."""

    def __init__(
        self,
        manifest: StudyManifest,
        custom_context_fn: Optional[Callable[[Dict[str, Any], FidelitySpec], Dict[str, Any]]] = None,
        custom_eval_fn: Optional[Callable[[Path, str, Dict[str, Any], FidelitySpec], Tuple[float, bool, Dict[str, float], Dict[str, float], float, Optional[ComplianceResult], Dict[str, Any]]]] = None,
    ) -> None:
        self.manifest = manifest
        self.custom_context_fn = custom_context_fn
        self.custom_eval_fn = custom_eval_fn
        self._eval_counter = 0

        self._jinja_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(
                list({str(p.parent) for p in manifest.templates.values()})
            ),
            undefined=jinja2.StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._jinja_env.globals["snap"] = _snap_to_grid
        self._jinja_env.globals["round"] = round
        self._jinja_env.globals["int"] = int
        self._jinja_env.globals["max"] = max
        self._jinja_env.globals["min"] = min

        # Preload calibration datasets if study_type == 'pyrolysis_calibration'
        self._calib_cache: Dict[str, FDSCSVData] = {}
        if self.manifest.study_type == "pyrolysis_calibration":
            tga_csv = self.manifest.calibration_config.get("tga_exp_csv")
            if tga_csv:
                p = Path(tga_csv)
                if not p.is_absolute():
                    p = (self.manifest.base_dir / p).resolve()
                self._calib_cache["tga"] = parse_fds_csv(p)
            gasif_csv = self.manifest.calibration_config.get("gasification_exp_csv")
            if gasif_csv:
                p = Path(gasif_csv)
                if not p.is_absolute():
                    p = (self.manifest.base_dir / p).resolve()
                self._calib_cache["gasif"] = parse_fds_csv(p)

    def _build_fds_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.pop("OPAL_PREFIX", None)
        env["PATH"] = "/opt/homebrew/bin:" + env.get("PATH", "")
        env["OMP_NUM_THREADS"] = str(self.manifest.omp_num_threads)
        return env

    def _next_eval_id(self, fidelity: str, tag: str = "eval") -> str:
        self._eval_counter += 1
        return f"{tag}_{fidelity}_{self._eval_counter:03d}"

    def evaluate_one(
        self,
        u_vec: Sequence[float],
        fidelity_name: str,
        eval_id: Optional[str] = None,
        tag: str = "bo",
    ) -> SimulationResult:
        """Render FDS deck(s), launch live FDS binary, and compute objectives & code constraints."""
        fid = self.manifest.fidelities[fidelity_name]
        eid = eval_id or self._next_eval_id(fidelity_name, tag=tag)
        params = self.manifest.decode_vector(u_vec)

        run_dir = self.manifest.output_dir / "runs" / eid
        run_dir.mkdir(parents=True, exist_ok=True)

        extra_ctx = self.custom_context_fn(params, fid) if self.custom_context_fn else {}

        env = self._build_fds_env()
        total_wall_s = 0.0
        total_cpu_s = 0.0
        total_cells = 0
        artifacts: Dict[str, str] = {}

        for tkey, tpath in self.manifest.templates.items():
            chid = eid if tkey == "main" else f"{eid}_{tkey}"
            ctx: Dict[str, Any] = {
                "chid": chid,
                "fidelity": fid.name,
                "dx": fid.dx,
                **fid.context,
                **params,
                **extra_ctx,
            }
            tmpl = self._jinja_env.get_template(tpath.name)
            rendered = tmpl.render(**ctx)
            fds_file = run_dir / f"{chid}.fds"
            fds_file.write_text(rendered, encoding="utf-8")
            artifacts[f"fds_{tkey}"] = str(fds_file)

            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(self.manifest.fds_executable), fds_file.name],
                cwd=str(run_dir),
                env=env,
                capture_output=True,
                text=True,
            )
            dt_wall = time.perf_counter() - t0
            out_file = run_dir / f"{chid}.out"
            is_tga = "TGA_ANALYSIS" in rendered.upper()
            out_summary: FDSOutSummary = parse_fds_out(out_file, is_tga=is_tga)

            if not out_summary.completed_normally:
                raise RuntimeError(
                    f"FDS failed on {fds_file} (rc={proc.returncode}): "
                    f"error={out_summary.error_message} stderr={proc.stderr[-400:]}"
                )

            total_wall_s += dt_wall
            total_cpu_s += (
                out_summary.total_cpu_time_s
                if out_summary.total_cpu_time_s is not None
                else (out_summary.total_wall_clock_s or dt_wall)
            )
            total_cells += out_summary.total_cells

            for suffix in ("out", "devc.csv", "hrr.csv", "hvac.csv", "tga.csv"):
                cand = run_dir / (f"{chid}.{suffix}" if suffix == "out" else f"{chid}_{suffix}")
                if cand.exists():
                    artifacts[f"{tkey}_{suffix.replace('.', '_')}"] = str(cand)

        # Evaluate domain physics & code compliance
        if self.custom_eval_fn is not None:
            obj, feas, margins, sec_obj, aset_m, comp_res, metrics = self.custom_eval_fn(
                run_dir, eid, params, fid
            )
        elif self.manifest.study_type == "fpe_smoke_control":
            obj, feas, margins, sec_obj, aset_m, comp_res, metrics = self._eval_fpe_smoke_control(
                run_dir, eid, params
            )
        elif self.manifest.study_type == "pyrolysis_calibration":
            obj, feas, margins, sec_obj, aset_m, comp_res, metrics = self._eval_pyrolysis_calibration(
                run_dir, eid, params
            )
        else:
            raise ValueError(f"Unsupported study_type: {self.manifest.study_type}")

        return SimulationResult(
            eval_id=eid,
            fidelity=fidelity_name,
            u_vector=[float(x) for x in u_vec],
            params=params,
            objective=float(obj),
            feasible=bool(feas),
            constraint_margins=margins,
            secondary_objectives=sec_obj,
            aset_margin_s=float(aset_m),
            wall_time_s=float(total_wall_s),
            fds_cpu_time_s=float(total_cpu_s),
            total_cells=int(total_cells),
            run_dir=run_dir,
            artifacts=artifacts,
            compliance=comp_res,
            metrics=metrics,
        )

    def evaluate_batch(
        self,
        u_batch: Sequence[Sequence[float]],
        fidelity_name: str,
        tag: str = "bo",
    ) -> List[SimulationResult]:
        """Evaluate a batch of parameter vectors in parallel using live FDS processes."""
        n_jobs = min(max(1, self.manifest.max_parallel_runs), len(u_batch))
        eval_ids = [self._next_eval_id(fidelity_name, tag=tag) for _ in u_batch]

        if n_jobs == 1:
            return [
                self.evaluate_one(u_vec, fidelity_name, eval_id=eid, tag=tag)
                for u_vec, eid in zip(u_batch, eval_ids)
            ]

        results: List[Optional[SimulationResult]] = [None] * len(u_batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_jobs) as pool:
            fut_to_idx = {
                pool.submit(self.evaluate_one, u_batch[i], fidelity_name, eval_ids[i], tag): i
                for i in range(len(u_batch))
            }
            for fut in concurrent.futures.as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()

        return [r for r in results if r is not None]

    def _eval_fpe_smoke_control(
        self,
        run_dir: Path,
        chid: str,
        params: Dict[str, Any],
    ) -> Tuple[float, bool, Dict[str, float], Dict[str, float], float, ComplianceResult, Dict[str, Any]]:
        assert self.manifest.compliance_config is not None
        devc = parse_fds_csv(run_dir / f"{chid}_devc.csv")
        hrr_p = run_dir / f"{chid}_hrr.csv"
        hrr = parse_fds_csv(hrr_p) if hrr_p.exists() else None
        hvac_p = run_dir / f"{chid}_hvac.csv"
        hvac = parse_fds_csv(hvac_p) if hvac_p.exists() else None

        comp = evaluate_fpe_compliance(
            cfg=self.manifest.compliance_config,
            devc_data=devc,
            hrr_data=hrr,
            hvac_data=hvac,
            design_params=params,
        )

        # Engineering objective: Minimize mechanical smoke-control system cost / fan capacity
        # while rewarding ASET tenability safety headroom and low smoke-layer hazard!
        # Primary objective (to minimize):
        #   J_eng = w_flow * Q_exhaust (m3/s) + w_vents * num_vents + w_area * makeup_area
        #           - w_vis * min(min_vis_m, 25.0) - w_aset * aset_margin_s
        obj_cfg = self.manifest.objective_config
        w_flow = float(obj_cfg.get("weight_exhaust_flow", 1.0))
        w_vents = float(obj_cfg.get("weight_num_vents", 0.35))
        w_area = float(obj_cfg.get("weight_makeup_area", 0.10))
        w_aset_bonus = float(obj_cfg.get("weight_aset_bonus", 0.04))
        w_vis_bonus = float(obj_cfg.get("weight_vis_bonus", 0.05))

        q_exh = comp.exhaust_flow_total_m3s
        n_vents = float(params.get("num_exhaust_vents", 1))
        m_area = float(params.get("makeup_area_m2", q_exh / max(comp.makeup_vel_ms, 0.1)))

        # Pure engineering cost (smooth across all designs so GP learns clean physical response!)
        raw_cost = (
            w_flow * q_exh
            + w_vents * n_vents
            + w_area * m_area
            - w_aset_bonus * comp.aset_margin_s
            - w_vis_bonus * min(comp.min_visibility_1p8m_m, 25.0)
        )

        margins = {k: c.normalized_margin for k, c in comp.constraints.items()}

        # Continuous tenability response for Sobol sensitivity:
        # Combines ASET margin (s) with normalized visibility headroom when tenable to t_end
        vis_headroom_s = 0.5 * (comp.min_visibility_1p8m_m - self.manifest.compliance_config.min_visibility_m)
        smooth_aset_margin = comp.aset_margin_s + (max(0.0, vis_headroom_s) if comp.aset_margin_s >= 0.0 else 0.0)

        # Secondary Pareto objectives (both formulated for MINIMIZATION in Pareto front extraction):
        # 1) Mechanical fan power & ductwork cost index (exhaust_flow_m3s + 0.35 * num_vents)
        # 2) Negative ASET safety & visibility margin (-smooth_aset_margin)
        fan_cost_index = q_exh + 0.35 * n_vents
        secondary = {
            "fan_capacity_cost_index": float(fan_cost_index),
            "neg_aset_safety_margin_s": float(-smooth_aset_margin),
            "exhaust_flow_m3s": float(q_exh),
            "aset_s": float(comp.aset_s),
        }

        metrics = {
            "raw_engineering_objective": float(raw_cost),
            "fan_capacity_cost_index": float(fan_cost_index),
            "smooth_aset_margin_s": float(smooth_aset_margin),
            "aset_s": float(comp.aset_s),
            "min_visibility_1p8m_m": float(comp.min_visibility_1p8m_m),
            "max_gas_temp_1p8m_c": float(comp.max_gas_temp_1p8m_c),
            "makeup_vel_ms": float(comp.makeup_vel_ms),
            "plugholing_froude": float(comp.plugholing_froude),
            "peak_ast_c": float(comp.peak_ast_c),
        }

        return raw_cost, comp.all_passed, margins, secondary, smooth_aset_margin, comp, metrics

    def _eval_pyrolysis_calibration(
        self,
        run_dir: Path,
        eid: str,
        params: Dict[str, Any],
    ) -> Tuple[float, bool, Dict[str, float], Dict[str, float], float, Optional[ComplianceResult], Dict[str, Any]]:
        """
        Evaluate joint TGA + Anaerobic Gasification inverse calibration loss against
        MaCFP-4 Eastern White Pine experimental benchmarks.
        """
        tga_exp = self._calib_cache["tga"]
        gasif_exp = self._calib_cache["gasif"]

        # 1. Parse FDS TGA output (*_tga_tga.csv)
        tga_sim = parse_fds_csv(run_dir / f"{eid}_tga_tga.csv")
        t_sim_k = tga_sim.get_series("Temp", target_unit="K")
        m_sim_frac = tga_sim.get_series("Total Mass")

        # Experimental multi-lab mean across NIST, UMD, FSRI at 10 K/min in N2
        t_exp_k = tga_exp.get_series("Temperature_K")
        lab_cols = [
            tga_exp.get_series(c)
            for c in ("NIST_Mass_Fraction", "UMD_Mass_Fraction", "FSRI_Mass_Fraction")
            if tga_exp.has_column(c)
        ]
        m_exp_stack = np.vstack(lab_cols)
        m_exp_mean = np.nanmean(m_exp_stack, axis=0)

        valid_tga = np.isfinite(t_exp_k) & np.isfinite(m_exp_mean) & (t_exp_k >= 305.0) & (t_exp_k <= 1040.0)
        t_eval_k = t_exp_k[valid_tga]
        m_eval_exp = m_exp_mean[valid_tga]

        # Sort sim by temperature and interpolate onto experimental grid
        order_t = np.argsort(t_sim_k)
        m_interp_tga = np.interp(t_eval_k, t_sim_k[order_t], m_sim_frac[order_t])
        rmse_tga_mass = float(np.sqrt(np.mean((m_interp_tga - m_eval_exp) ** 2)))

        # Also compare DTG (-dm/dT) peak alignment
        dm_dt_exp = -np.gradient(m_eval_exp, t_eval_k)
        dm_dt_sim = -np.gradient(m_interp_tga, t_eval_k)
        nrmse_tga_dtg = float(
            np.sqrt(np.mean((dm_dt_sim - dm_dt_exp) ** 2)) / max(float(np.max(np.abs(dm_dt_exp))), 1e-5)
        )

        # 2. Parse FDS SOLID_PHASE_ONLY CAPA 50 kW/m2 gasification output (*_gasif_devc.csv)
        gasif_sim = parse_fds_csv(run_dir / f"{eid}_gasif_devc.csv")
        time_sim_s = gasif_sim.get_series("Time", target_unit="s")
        norm_mass_sim = gasif_sim.get_series("NORM_MASS")
        t_back_sim_k = gasif_sim.get_series("T_BACK", target_unit="K")

        time_exp_s = gasif_exp.get_series("Time")
        mass_exp_g = gasif_exp.get_series("Mass")
        t_back_exp_k = gasif_exp.get_series("TC_back_1")  # Already in Kelvin in MaCFP CSV!
        m0_exp_g = float(mass_exp_g[0])

        mass_sim_interp_g = m0_exp_g * np.interp(time_exp_s, time_sim_s, norm_mass_sim)
        t_back_sim_interp_k = np.interp(time_exp_s, time_sim_s, t_back_sim_k)

        rmse_gasif_mass_g = float(np.sqrt(np.mean((mass_sim_interp_g - mass_exp_g) ** 2)))
        nrmse_gasif_mass = rmse_gasif_mass_g / max(m0_exp_g - float(np.min(mass_exp_g)), 1.0)

        rmse_t_back_k = float(np.sqrt(np.mean((t_back_sim_interp_k - t_back_exp_k) ** 2)))
        nrmse_t_back = rmse_t_back_k / max(float(np.max(t_back_exp_k) - np.min(t_back_exp_k)), 10.0)

        # Joint weighted dimensionless calibration objective (NRMSE composite)
        cal_cfg = self.manifest.calibration_config
        w_tga = float(cal_cfg.get("weight_tga_mass", 0.35))
        w_dtg = float(cal_cfg.get("weight_tga_dtg", 0.15))
        w_gmass = float(cal_cfg.get("weight_gasif_mass", 0.25))
        w_tback = float(cal_cfg.get("weight_gasif_tback", 0.25))

        joint_loss = (
            w_tga * rmse_tga_mass
            + w_dtg * (0.25 * nrmse_tga_dtg)
            + w_gmass * nrmse_gasif_mass
            + w_tback * nrmse_t_back
        )

        # Physical char residue consistency constraint (final char fraction within +/- 0.08 of exp)
        char_exp_tga = float(m_eval_exp[-1])
        char_sim_tga = float(m_interp_tga[-1])
        char_tol = float(cal_cfg.get("char_yield_tolerance", 0.08))
        char_margin = (char_tol - abs(char_sim_tga - char_exp_tga)) / char_tol

        margins = {"char_residue_consistency": float(char_margin)}
        feasible = bool(char_margin >= 0.0)

        secondary = {
            "tga_mass_rmse": rmse_tga_mass,
            "gasif_mass_nrmse": nrmse_gasif_mass,
            "gasif_tback_nrmse": nrmse_t_back,
        }
        metrics = {
            "rmse_tga_mass_frac": rmse_tga_mass,
            "nrmse_tga_dtg": nrmse_tga_dtg,
            "rmse_gasif_mass_g": rmse_gasif_mass_g,
            "nrmse_gasif_mass": nrmse_gasif_mass,
            "rmse_gasif_tback_k": rmse_t_back_k,
            "nrmse_gasif_tback": nrmse_t_back,
            "char_yield_exp_tga": char_exp_tga,
            "char_yield_sim_tga": char_sim_tga,
            "joint_calibration_loss": float(joint_loss),
        }

        # Use -joint_loss as accuracy score for Sobol sensitivity analysis
        return float(joint_loss), feasible, margins, secondary, float(-joint_loss), None, metrics
