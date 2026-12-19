# FDS Structural FEM Bridge & Single-File Compressed `VTKHDF` v2.1 Suite (`Utilities/Python/structural_vtkhdf/`)

Open-source fire-structure interaction and high-density ParaView `VTKHDF` v2.1 post-processing toolkit for Fire Dynamics Simulator (FDS), operating without modifying upstream FDS Fortran solver internals.

## Components

1. **`fds_vtkhdf_exporter.py` — Multi-Mesh FDS Binary Reader & Single-File Compressed `VTKHDF` v2.1 Exporter**
   - Parses FDS `.smv` metadata and multi-mesh Fortran sequential unformatted binary files:
     - `.bf` (`BNDF` / `BNDC`: `ADIABATIC SURFACE TEMPERATURE`, `WALL TEMPERATURE`, `HEAT TRANSFER COEFFICIENT`, `NET HEAT FLUX`)
     - `.sf` (`SLCF` / `SLCC`: 2D planar and 3D volumetric structured slices)
     - `.prt5` (`PART`: Lagrangian spray droplets / particles)
   - Consolidates hundreds of per-mesh transient frames into single-file ParaView **VTKHDF v2.1** (`.vtkhdf`) archives (`Type="PolyData"` for `BNDF`/`PRT5`/`SLCF` multi-plane and `Type="ImageData"` for stitched 3D/2D `SLCF`) using `h5py` byte-shuffle + `gzip`/`lzf` chunk compression, IEEE-754 `float32` mantissa quantization, static-mesh deduplication, and `/VTKHDF/Steps` transient indexing.

2. **`bndf_to_fem.py` — Directional `BNDF`-AST to 3D `scikit-fem` Nonlinear Solver & Open-Source FEM Exporters**
   - Replaces manual `DEVC` placement with orientation-aware directional KD-tree projection (`scipy.spatial.cKDTree`) so bottom flange (`-Z`), fire-facing web (`-Y`), shadowed web (`+Y`), and upper flange/slab soffit (`-Z`) receive distinct directional `AST(x,y,z,t)` and `h_c(x,y,z,t)`.
   - Solves 3D transient nonlinear heat conduction (implicit Newton-Raphson with Wickstrom's exact SI boundary heat flux `q'' = eps*sigma*(T_AST_K^4 - T_FEM_K^4) + h_c*(T_AST_K - T_FEM_K)`) and 3D thermomechanical equilibrium (`ElementHexS2` 20-node serendipity brick elements, Eurocode 3 / AISC 360 steel + Eurocode 2/4 concrete `k(T)`, `c_p(T)`, `E(T)`, and nonlinear thermal strain).
   - Emits ready-to-run **CalculiX (`.inp`, 3D `C3D8I` `*COUPLED TEMPERATURE-DISPLACEMENT` with directional `*FILM` + `*RADIATE`)**, **OpenSeesPy (`.py`, `Steel01Thermal` / `Concrete02Thermal` / `FiberThermal` / `dispBeamColumnThermal` + 5-point `-beamThermal`)**, and **SAFIR (`.tem`)** decks.
   - Wires direct subprocess discovery and live execution for **CalculiX (`ccx`)** (`find_ccx_binary`, `run_calculix_subprocess`, `--run-ccx`) and **OpenSeesPy** (`find_openseespy_python`, `run_openseespy_subprocess`, `--run-opensees`, `--run-solvers`), parsing CalculiX `.dat`/`.frd` (`NT`, `U`) and OpenSeesPy transient deflection histories alongside 3D `scikit-fem`.

3. **`twoway_fds_skfem.py` — Live Two-Way Lockstep Coupled FDS `<->` `scikit-fem` Fire-Structure Simulation**
   - Couples upstream FDS (`&TIME DT_EXTERNAL=..., DT_EXTERNAL_HEARTBEAT=..., EXTERNAL_HEARTBEAT_FILENAME='...'/` + `&MISC EXTERNAL_FILENAME='...' /`) in live lockstep with the 3D `scikit-fem` thermal-structural solver, feeding back zoned 3D structural surface temperature `RAMP`s and triggering thermomechanical `CTRL` limit-state `&OBST` breach (IBC `L/175` curtain-wall glazing fallout).
