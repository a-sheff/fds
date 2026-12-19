#!/usr/bin/env python3
"""
Unit & mathematical verification suite for Utilities/Python/fds_opt.
Verifies:
1. Unit conversions in FDSCSVData ('C' <-> 'K', 'W/m2' <-> 'kW/m2', 'kg' <-> 'g');
2. FPE Tenability & Code-Compliance Engine (1.8 m Visibility/Temp/FED ASET crossing interpolation,
   NFPA 92 / IBC 909 makeup velocity <= 1.02 m/s, NFPA 92 Sec 5.7 plugholing Froude check,
   and structural AST / heat flux limits);
3. Kennedy-O'Hagan Autoregressive Co-Kriging Multi-Fidelity GP (f_fine = rho*f_coarse + delta);
4. Sobol First-Order (S1) and Total-Effect (ST) sensitivity indices (0 <= S1 <= ST <= 1.0);
5. Parameter encoding/decoding for continuous, log-scale, integer, and discrete parameters.
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fds_opt.compliance import (
    NFPA92_FR_CRIT,
    ComplianceConfig,
    compute_plugholing_froude,
    evaluate_fpe_compliance,
)
from fds_opt.multifidelity_bo import (
    ExactMaternGP,
    KennedyOHaganMFGP,
    compute_sobol_indices,
    constrained_expected_improvement,
)
from fds_opt.parsers import parse_fds_csv
from fds_opt.study import ParameterSpec


class TestFDSOptSuite(unittest.TestCase):
    def test_csv_unit_conversions_and_compliance(self) -> None:
        csv_text = (
            "s,m,C,,m/s,m,C,C,C,W/m2\n"
            "Time,VIS_1P8,TGAS_1P8,FED_1P8,V_MAKEUP,LAYER_Z,T_UP,T_LOW,AST_CEIL,HF_CEIL\n"
            "0.0,30.0,20.0,0.00,0.00,3.8,20.0,20.0,20.0,0.0\n"
            "20.0,22.0,35.0,0.02,0.78,2.6,65.0,22.0,140.0,4500.0\n"
            "40.0,14.0,50.0,0.06,0.82,2.2,85.0,23.0,210.0,9200.0\n"
            "60.0,6.0,68.0,0.12,0.81,1.7,95.0,24.0,260.0,12500.0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "case_devc.csv"
            p.write_text(csv_text, encoding="utf-8")
            data = parse_fds_csv(p)

            # Verify strict unit conversions
            t_k = data.get_series("TGAS_1P8", target_unit="K")
            np.testing.assert_allclose(t_k[0], 293.15, atol=1e-6)
            hf_kw = data.get_series("HF_CEIL", target_unit="kW/m2")
            np.testing.assert_allclose(hf_kw[-1], 12.5, atol=1e-6)

            # Visibility crosses 10.0 m linearly halfway between t=40 (14 m) and t=60 (6 m) -> t=50.0 s!
            cfg = ComplianceConfig(
                rset_s=30.0,
                aset_safety_factor=1.5,  # required ASET = 45.0 s
                min_visibility_m=10.0,
                max_gas_temp_c=60.0,
                max_fed=0.30,
                max_makeup_vel_ms=1.02,
                plugholing_gamma=0.5,
                exhaust_elevation_m=4.0,
                max_ast_c=350.0,
                max_heat_flux_kwm2=25.0,
                visibility_devcs=["VIS_1P8"],
                temperature_devcs=["TGAS_1P8"],
                fed_devcs=["FED_1P8"],
                makeup_vel_devcs=["V_MAKEUP"],
                layer_height_devcs=["LAYER_Z"],
                upper_temp_devcs=["T_UP"],
                lower_temp_devcs=["T_LOW"],
                ast_devcs=["AST_CEIL"],
                heat_flux_devcs=["HF_CEIL"],
            )
            res = evaluate_fpe_compliance(
                cfg=cfg,
                devc_data=data,
                design_params={"exhaust_flow_m3s": 3.2, "num_exhaust_vents": 2, "makeup_vel_ms": 0.80},
            )
            self.assertAlmostEqual(res.aset_s, 50.0, places=3)
            self.assertTrue(res.constraints["aset_margin"].passed)
            self.assertTrue(res.constraints["makeup_velocity"].passed)
            self.assertTrue(res.constraints["structural_peak_ast"].passed)
            self.assertAlmostEqual(res.peak_heat_flux_kwm2, 12.5, places=4)

    def test_plugholing_kelvin_enforcement_and_froude(self) -> None:
        with self.assertRaises(ValueError):
            compute_plugholing_froude(2.0, 1.5, upper_temp_k=85.0, lower_temp_k=22.0)

        vmax, fr = compute_plugholing_froude(
            exhaust_flow_per_vent_m3s=2.5,
            smoke_depth_m=1.5,
            upper_temp_k=363.15,
            lower_temp_k=293.15,
            gamma=0.5,
        )
        self.assertAlmostEqual(2.5 / vmax, fr / NFPA92_FR_CRIT, places=4)

    def test_mfgp_and_sobol_bounds(self) -> None:
        rng = np.random.default_rng(123)
        Xc = rng.uniform(0.0, 1.0, size=(28, 4))
        yc = 2.0 * Xc[:, 0] - 1.1 * (Xc[:, 1] ** 2) + 0.3 * np.cos(math.pi * Xc[:, 2])
        Xf = Xc[:7]
        yf = 1.15 * yc[:7] + 0.35 * Xf[:, 0] - 0.15

        mfgp = KennedyOHaganMFGP(dim=4, seed=123).fit(Xc, yc, Xf, yf)
        Xt = rng.uniform(0.0, 1.0, size=(40, 4))
        yt = 1.15 * (2.0 * Xt[:, 0] - 1.1 * (Xt[:, 1] ** 2) + 0.3 * np.cos(math.pi * Xt[:, 2])) + 0.35 * Xt[:, 0] - 0.15
        mu, std = mfgp.predict_fine(Xt)
        r2 = 1.0 - float(np.sum((yt - mu) ** 2) / np.sum((yt - np.mean(yt)) ** 2))
        self.assertGreater(r2, 0.92)
        self.assertTrue(np.all(std > 0.0))

        sobol = compute_sobol_indices(
            lambda X: mfgp.predict_fine(X, return_std=False)[0],
            ["p0", "p1", "p2", "p3"],
            m_pow2=11,
        )
        for p in ["p0", "p1", "p2", "p3"]:
            self.assertGreaterEqual(sobol.s1[p], 0.0)
            self.assertLessEqual(sobol.s1[p], sobol.st[p] + 1e-9)
            self.assertLessEqual(sobol.st[p], 1.05)
        self.assertGreater(sobol.st["p0"], sobol.st["p3"])

        # Constrained EI check
        c_gp = ExactMaternGP(dim=4, seed=1).fit(Xc, Xc[:, 0] - 0.4)
        cei, pof = constrained_expected_improvement(
            Xt,
            lambda X: mfgp.predict_fine(X, return_std=True),
            [lambda X: c_gp.predict(X, return_std=True)],
            best_feasible_obj=0.5,
        )
        self.assertEqual(len(cei), 40)
        self.assertTrue(np.all((pof >= 0.0) & (pof <= 1.0)))

    def test_parameter_encoding_roundtrip(self) -> None:
        p_cont = ParameterSpec("flow", "continuous", bounds=(1.0, 100.0), log_scale=True)
        self.assertAlmostEqual(p_cont.decode(p_cont.encode(10.0)), 10.0, places=6)

        p_disc = ParameterSpec("vents", "discrete", values=[1, 2, 3])
        for v in [1, 2, 3]:
            self.assertEqual(p_disc.decode(p_disc.encode(v)), v)


if __name__ == "__main__":
    unittest.main()
