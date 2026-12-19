"""
Prototype 4: Structural FEM Bridge & Single-File Compressed ParaView VTKHDF v2.1 Suite
for Fire Dynamics Simulator (FDS).
"""

from .bndf_to_fem import (
    DirectionalBNDFMapper,
    Skfem3DThermomechanicalSolver,
    StructuralBeamMesh3D,
    build_3d_structural_beam_mesh,
    export_calculix_inp,
    export_openseespy_script,
    export_safir_tem,
    find_ccx_binary,
    find_openseespy_python,
    run_calculix_subprocess,
    run_oneway_bndf_to_fem,
    run_openseespy_subprocess,
    wickstrom_net_heat_flux_w_m2,
)
from .fds_vtkhdf_exporter import (
    FDSSmvCase,
    benchmark_vtkhdf_vs_legacy,
    export_bndf_to_vtkhdf,
    export_case_to_vtkhdf,
    export_prt5_to_vtkhdf,
    export_slcf_imagedata_to_vtkhdf,
    export_slcf_polydata_to_vtkhdf,
    extract_consolidated_bndf,
    inspect_vtkhdf_compliance,
    parse_smv_file,
    read_bf_binary,
    read_prt5_binary,
    read_sf_binary,
)
from .twoway_fds_skfem import (
    generate_compartment_breach_fds_deck,
    run_twoway_vs_oneway_study,
)

__all__ = [
    "FDSSmvCase",
    "parse_smv_file",
    "read_bf_binary",
    "read_sf_binary",
    "read_prt5_binary",
    "extract_consolidated_bndf",
    "export_bndf_to_vtkhdf",
    "export_slcf_imagedata_to_vtkhdf",
    "export_slcf_polydata_to_vtkhdf",
    "export_prt5_to_vtkhdf",
    "export_case_to_vtkhdf",
    "inspect_vtkhdf_compliance",
    "benchmark_vtkhdf_vs_legacy",
    "DirectionalBNDFMapper",
    "StructuralBeamMesh3D",
    "build_3d_structural_beam_mesh",
    "Skfem3DThermomechanicalSolver",
    "wickstrom_net_heat_flux_w_m2",
    "export_calculix_inp",
    "export_openseespy_script",
    "export_safir_tem",
    "find_ccx_binary",
    "find_openseespy_python",
    "run_calculix_subprocess",
    "run_openseespy_subprocess",
    "run_oneway_bndf_to_fem",
    "generate_compartment_breach_fds_deck",
    "run_twoway_vs_oneway_study",
]
