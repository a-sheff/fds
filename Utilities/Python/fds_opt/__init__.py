"""
fds_opt: Multi-Fidelity Coarse-to-Fine Surrogate-Assisted Bayesian FDS Design Optimizer
& AHJ Sensitivity Suite (Prototype 6).

Submodules:
- parsers: Unit-aware FDS *_devc.csv, *_hrr.csv, *_hvac.csv, *_tga.csv, and *.out parsers.
- compliance: Building-FPE tenability (1.8 m Visibility, T_gas, FED, ASET vs 1.5*RSET),
              NFPA 92 / IBC 909 makeup velocity (<= 1.02 m/s), exhaust plugholing Froude check,
              and structural peak AST / heat flux ceiling checks.
- study: Declarative YAML study manifest + Jinja2 .fds.j2 parameterized template engine
         and live FDS execution runner across coarse (2*dx) and fine (dx) grid fidelities.
- multifidelity_bo: Exact Cholesky Kennedy-O'Hagan autoregressive co-kriging Multi-Fidelity GP
                    (f_fine(x) = rho * f_coarse(x) + delta(x)) with Matern 5/2 ARD kernel,
                    Constrained Expected Improvement (cEI), Pareto front extraction, and
                    Sobol (scipy.stats.qmc.Sobol) variance-based sensitivity indices.
- ahj_report: AHJ Peer-Review Package generator (JSON summary, Pareto & convergence plots,
              Sobol S1/ST sensitivity tornado plots).
"""

from .parsers import FDSCSVData, FDSOutSummary, parse_fds_csv, parse_fds_out
from .compliance import (
    ComplianceConfig,
    ComplianceResult,
    ConstraintEval,
    evaluate_fpe_compliance,
    compute_plugholing_froude,
)
from .study import (
    ParameterSpec,
    FidelitySpec,
    StudyManifest,
    SimulationResult,
    FDSStudyRunner,
)
from .multifidelity_bo import (
    ExactMaternGP,
    KennedyOHaganMFGP,
    MultiFidelityBayesianOptimizer,
    SobolSensitivityResult,
    compute_sobol_indices,
    extract_pareto_front,
)
from .ahj_report import generate_ahj_peer_review_package

__all__ = [
    "FDSCSVData",
    "FDSOutSummary",
    "parse_fds_csv",
    "parse_fds_out",
    "ComplianceConfig",
    "ComplianceResult",
    "ConstraintEval",
    "evaluate_fpe_compliance",
    "compute_plugholing_froude",
    "ParameterSpec",
    "FidelitySpec",
    "StudyManifest",
    "SimulationResult",
    "FDSStudyRunner",
    "ExactMaternGP",
    "KennedyOHaganMFGP",
    "MultiFidelityBayesianOptimizer",
    "SobolSensitivityResult",
    "compute_sobol_indices",
    "extract_pareto_front",
    "generate_ahj_peer_review_package",
]
