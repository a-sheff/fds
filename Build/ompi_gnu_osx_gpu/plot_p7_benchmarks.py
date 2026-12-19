#!/usr/bin/env python3
"""
Prototype 7: Generate publication-quality Apple M5 Pro Metal GPU vs OpenMP CPU
performance, throughput, and numerical parity figure from p7_metal_gpu_benchmark.json.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = repo_root / "Prototypes_Output" / "P7_Workstation_GPU"
    json_path = out_dir / "p7_metal_gpu_benchmark.json"
    png_path = out_dir / "p7_metal_gpu_speedup.png"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    gpu_name = data["gpu_device_name"]
    omp_threads = data["cpu_omp_threads"]
    swg = data["swg10_wavefront_benchmarks"]
    rpmc = data["target_reverse_pmc_benchmark"]
    pyro = data["wall_pyrolysis_thomas_soa_benchmark"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=220)
    fig.suptitle(
        f"Prototype 7: Workstation {gpu_name} Metal GPU + Unified Zero-Copy Offload vs {omp_threads}-Core OpenMP CPU",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # -------------------------------------------------------------------------
    # Panel A: SWG-10 Multi-Band Wavefront RTE Solve Time (ms/solve, log scale)
    # Proving 10-band SWG-10 on Metal GPU beats 1-band Gray FAM on CPU!
    # -------------------------------------------------------------------------
    ax = axes[0]
    cases = [
        ("64³ × 32 ang\n(40 streams)", swg["grid_64x64x64_10bands_32angles"]),
        ("64³ × 64 ang\n(80 streams)", swg["grid_64x64x64_10bands_64angles"]),
        ("96³ × 64 ang\n(80 streams)", swg["grid_96x96x96_10bands_64angles"]),
        ("96³ × 128 ang\n(160 streams)", swg["grid_96x96x96_10bands_128angles_160streams"]),
    ]
    x = np.arange(len(cases))
    w = 0.26

    swg_cpu_ms = [c[1]["swg10_10band_cpu_omp_ms"] for c in cases]
    gray_cpu_ms = [c[1]["gray_1band_cpu_omp_ms"] for c in cases]
    swg_gpu_ms = [c[1]["swg10_10band_metal_gpu_wall_ms"] for c in cases]

    b1 = ax.bar(x - w, swg_cpu_ms, width=w, color="#4C72B0", label=f"10-Band SWG-10 CPU ({omp_threads}T OMP)")
    b2 = ax.bar(x, gray_cpu_ms, width=w, color="#DD8452", label=f"1-Band Gray CPU ({omp_threads}T OMP)")
    b3 = ax.bar(x + w, swg_gpu_ms, width=w, color="#2CA02C", label=f"10-Band SWG-10 {gpu_name} GPU")

    ax.set_yscale("log")
    ax.set_ylim(4.0, max(swg_cpu_ms) * 2.8)
    ax.set_ylabel("Wall-Clock Time per Solve (ms, log scale)")
    ax.set_title("A. 3D Wavefront RTE: 10-Band GPU vs 1-Band Gray CPU")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cases], fontsize=8.8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    for idx, rect in enumerate(b3):
        ratio_gray = gray_cpu_ms[idx] / swg_gpu_ms[idx]
        ax.text(
            rect.get_x() + rect.get_width() * 0.58,
            rect.get_height() * 1.18,
            f"{swg_gpu_ms[idx]:.1f} ms\n({ratio_gray:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#1B6E1B",
        )

    # -------------------------------------------------------------------------
    # Panel B: Speedup across all 3 GPU Kernels (vs 1-Thread & OpenMP CPU)
    # -------------------------------------------------------------------------
    ax = axes[1]
    k_labels = [
        "SWG-10 RTE\n(96³×10b×64a)",
        "Target rPMC\n(4096×256r×10b)",
        "SoA Pyro+Thomas\n(65,536w×24n)",
    ]
    xk = np.arange(len(k_labels))
    wk = 0.34

    s96 = swg["grid_96x96x96_10bands_64angles"]
    # For SWG-10 1-thread reference, 10x 1-band Gray 1T is conservative lower bound of 10-band 1T
    swg_1t_est = s96["gray_1band_cpu_1thread_ms"] * 10.0
    speedup_1t = [
        swg_1t_est / s96["swg10_10band_metal_gpu_wall_ms"],
        rpmc["speedup_vs_cpu_1thread"],
        pyro["speedup_vs_cpu_1thread"],
    ]
    speedup_omp = [
        s96["speedup_vs_swg10_cpu_omp"],
        rpmc["speedup_vs_cpu_omp"],
        pyro["speedup_vs_cpu_omp"],
    ]

    r1 = ax.bar(xk - wk / 2, speedup_1t, width=wk, color="#1F77B4", label="Speedup vs 1-Thread CPU")
    r2 = ax.bar(xk + wk / 2, speedup_omp, width=wk, color="#2CA02C", label=f"Speedup vs {omp_threads}T OpenMP CPU")

    ax.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_ylabel("Wall-Clock Speedup Factor (×)")
    ax.set_title(f"B. {gpu_name} Metal GPU Speedup Across Kernels")
    ax.set_xticks(xk)
    ax.set_xticklabels(k_labels, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    max_sp = max(max(speedup_1t), max(speedup_omp))
    ax.set_ylim(0, max_sp * 1.18)
    for bars in (r1, r2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + max_sp * 0.02,
                f"{h:.1f}×",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    # -------------------------------------------------------------------------
    # Panel C: Numerical Parity (FP32 Metal GPU vs FP64 CPU Reference, Log L2)
    # -------------------------------------------------------------------------
    ax = axes[2]
    p_labels = [
        "SWG-10 UIID\n(64³×64a)",
        "SWG-10 UIID\n(96³×64a)",
        "rPMC Q_rad\n(10.5M rays)",
        "Pyro T_int\n(65.5k×24)",
        "Pyro m_dot\n(65.5k walls)",
    ]
    xp = np.arange(len(p_labels))
    l2_vals = [
        max(swg["grid_64x64x64_10bands_64angles"]["rel_l2_error_uiid_10band"], 1e-12),
        max(s96["rel_l2_error_uiid_10band"], 1e-12),
        max(rpmc["rel_l2_error_q_rad_in_total"], 1e-12),
        max(pyro["rel_l2_error_interior_tmp"], 1e-12),
        max(pyro["rel_l2_error_pyrolysis_mdot"], 1e-12),
    ]
    gates = [1e-3, 1e-3, 1e-3, 5e-4, 5e-4]

    bp = ax.bar(xp, l2_vals, width=0.52, color="#6A4C93", label="Measured Rel. L2 Error (FP32 GPU vs FP64 CPU)")
    ax.step(xp, gates, where="mid", color="#D62728", linestyle="--", linewidth=1.8, label="Verification Tolerance Gate")

    ax.set_yscale("log")
    ax.set_ylim(1e-9, 1e-2)
    ax.set_ylabel("Relative L2 Error Norm (log scale)")
    ax.set_title("C. FP32 Metal GPU vs FP64 CPU Numerical Parity")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_labels, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    for rect, val in zip(bp, l2_vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            val * 1.6,
            f"{val:.2e}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved figure: {png_path}")


if __name__ == "__main__":
    main()
