# `fds_opt` — Multi-Fidelity Coarse-to-Fine Surrogate-Assisted Bayesian FDS Design Optimizer & AHJ Sensitivity Suite

`fds_opt` (Prototype 6) is a zero-lab Python engineering optimization, code-compliance verification, and global sensitivity analysis package for Fire Dynamics Simulator (FDS).

## Architecture (`Utilities/Python/fds_opt/`)

1. **`parsers.py`**: Unit-aware FDS output parsers for `*_devc.csv`, `*_hrr.csv`, `*_hvac.csv`, `*_tga.csv`, and `*.out` (plus companion `*_cpu.csv`), enforcing strict unit conversions (`C` $\leftrightarrow$ `K`, `W/m2` $\leftrightarrow$ `kW/m2`, `kg` $\leftrightarrow$ `g`).
2. **`compliance.py`**: Building-FPE tenability and code-compliance engine evaluating:
   - Occupant tenability at `1.8 m` head height (`Visibility >= 10 m`, `T_gas <= 60 C`, `FED < 0.3` for `ASET >= 1.5 * RSET`);
   - NFPA 92 §6.3.2 / IBC §909.6.3 makeup air face velocity limit (`<= 1.02 m/s`);
   - NFPA 92 §5.7 exhaust plugholing Froude number check ($\mathrm{Fr}_{\mathrm{plug}} \le 1.328$);
   - Structural peak Adiabatic Surface Temperature (`AST`) and target gauge heat flux ceilings.
3. **`study.py`**: Declarative YAML study manifest (`StudyManifest`) + Jinja2 `.fds.j2` template renderer + parallel live FDS execution engine (`FDSStudyRunner`) supporting continuous, log-scale, integer, discrete, and grid-fidelity (`coarse` $2\Delta x$ vs `fine` $\Delta x$) parameters.
4. **`multifidelity_bo.py`**:
   - Exact Cholesky ARD Matérn 5/2 Gaussian Process (`ExactMaternGP`);
   - Kennedy & O'Hagan (2000) autoregressive co-kriging Multi-Fidelity GP (`KennedyOHaganMFGP`): $f_{\mathrm{fine}}(x) = \rho \, f_{\mathrm{coarse}}(x) + \delta(x)$;
   - Constrained Expected Improvement (`cEI`) + ParEGO multi-objective Pareto acquisition;
   - Variance-based Sobol First-Order ($S_1$) & Total-Effect ($S_T$) sensitivity indices via `scipy.stats.qmc.Sobol` Saltelli/Jansen estimator.
5. **`ahj_report.py` & `fds_opt_cli.py`**: Generates AHJ Peer-Review Packages (JSON audit summary, Pareto front & convergence plot PNG, and Sobol $S_1 / S_T$ sensitivity tornado plot PNG).

## CLI Usage

```bash
python Utilities/Python/fds_opt/fds_opt_cli.py run \
  --manifest Prototypes_Output/P6_Design_Optimizer/Benchmark_A_Atrium_Smoke_Control/study_atrium.yaml \
  --prefix benchmark_a
```
