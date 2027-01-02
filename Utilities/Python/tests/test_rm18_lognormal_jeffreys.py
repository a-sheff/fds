#!/usr/bin/env python3
"""Unit tests for RM-18 opt-in log-normal regressogram and Jeffreys prior helpers in fdsplotlib.py."""

import math
import os
import sys
import tempfile
import unittest

import numpy as np

PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import fdsplotlib  # noqa: E402


def _simpson(y, x):
    """4th-order composite Simpson quadrature on an odd-length uniform grid."""
    h = (x[-1] - x[0]) / (len(x) - 1)
    return float((h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])))


class TestRM18LogNormalJeffreys(unittest.TestCase):
    """Verify exact log-normal binning/statistics, Jeffreys posteriors, and backward compatibility."""

    def test_cable_damage_worked_example(self):
        """Reproduce Error_Chapter.tex Sec. 4.4 worked example (T0=20 C, TM=175 C, Tc=200 C)."""
        M = 155.0
        theta_c = 180.0
        delta = 1.13
        sigma_m = 0.20

        p_cur = fdsplotlib.compute_jeffreys_exceedance(M, theta_c, delta, sigma_m, model="homoscedastic_plug_in")
        p_hn = fdsplotlib.compute_jeffreys_exceedance(M, theta_c, delta, sigma_m, model="heteroscedastic_normal")
        p_ln = fdsplotlib.compute_jeffreys_exceedance(M, theta_c, delta, sigma_m, model="lognormal")
        p_lnd = fdsplotlib.compute_jeffreys_exceedance(M, theta_c, delta, sigma_m, model="lognormal_delta")

        self.assertAlmostEqual(p_cur, 0.0592, places=4)
        self.assertAlmostEqual(p_hn, 0.1171, places=4)
        self.assertAlmostEqual(p_ln, 0.1015, places=4)
        self.assertAlmostEqual(p_lnd, 0.1041, places=4)

    def test_jeffreys_exact_quadrature_agreement(self):
        """Verify analytical formulas match direct numerical integration of Bayes' theorem with p_J(theta) ~ 1/theta."""
        # Use composite Simpson quadrature on transformed variable x = ln(theta) (no scipy dependency required)
        M = 100.0
        delta = 1.25
        for sigma_m in (0.10, 0.25, 0.60, 1.38):
            theta_c = 1.15 * M / delta
            x_c = math.log(theta_c)
            x_lo = math.log(M / delta) - 16.0
            x_hi = math.log(M / delta) + 30.0
            x_left = np.linspace(x_lo, x_c, 20001)
            x_right = np.linspace(x_c, x_hi, 20001)

            def _hn_density(x_arr):
                th = np.exp(x_arr)
                u = M / (delta * th)
                return (1.0 / th) * np.exp(-0.5 * ((u - 1.0) / sigma_m) ** 2)

            num_hn = _simpson(_hn_density(x_right), x_right)
            den_hn = _simpson(_hn_density(x_left), x_left) + num_hn
            p_num_hn = num_hn / den_hn
            p_ana_hn = fdsplotlib.compute_jeffreys_exceedance(M, theta_c, delta, sigma_m, model="heteroscedastic_normal")
            self.assertAlmostEqual(p_ana_hn, p_num_hn, places=9)

            s_ln = math.sqrt(math.log1p(sigma_m ** 2))

            def _ln_density(x_arr):
                z_ln = (math.log(M) - (x_arr + math.log(delta) - 0.5 * s_ln ** 2)) / s_ln
                return np.exp(-0.5 * z_ln ** 2)

            num_ln = _simpson(_ln_density(x_right), x_right)
            den_ln = _simpson(_ln_density(x_left), x_left) + num_ln
            p_num_ln = num_ln / den_ln
            p_ana_ln = fdsplotlib.compute_jeffreys_exceedance(M, theta_c, delta, sigma_m, model="lognormal")
            self.assertAlmostEqual(p_ana_ln, p_num_ln, places=9)

    def test_jeffreys_vectorized_and_validation(self):
        """Support NumPy array broadcasting and reject invalid inputs."""
        probs = fdsplotlib.compute_jeffreys_exceedance(
            np.array([100.0, 155.0]), 180.0, 1.13, 0.20, model="heteroscedastic_normal"
        )
        self.assertEqual(probs.shape, (2,))
        self.assertTrue(0.0 < probs[0] < probs[1] < 1.0)

        with self.assertRaises(ValueError):
            fdsplotlib.compute_jeffreys_exceedance(-1.0, 10.0, 1.0, 0.2)
        with self.assertRaises(ValueError):
            fdsplotlib.compute_jeffreys_exceedance(10.0, 10.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            fdsplotlib.compute_jeffreys_exceedance(10.0, 10.0, 1.0, 0.2, model="invalid")

    def test_log_spaced_regressogram_equal_decade_weights(self):
        """Log-spaced binning weights each decade equally without dropping endpoints."""
        # 4 decades: 100 points in [1e-3, 1e-2), 20 in [1e-2, 1e-1), 10 in [1e-1, 1), 5 in [1, 10]
        d0 = np.geomspace(1e-3, 9.9e-3, 100)
        d1 = np.geomspace(1.01e-2, 9.9e-2, 20)
        d2 = np.geomspace(1.01e-1, 9.9e-1, 10)
        d3 = np.geomspace(1.01e0, 1e1, 5)
        meas = np.concatenate([d0, d1, d2, d3])

        w_log = fdsplotlib.compute_regressogram_weights(meas, n_bins=4, log_bins=True, normalized=True)
        self.assertTrue(np.all(w_log > 0.0))
        self.assertAlmostEqual(float(np.sum(w_log)), 4.0, places=12)
        # Each decade must have identical total weight 1.0
        self.assertAlmostEqual(float(np.sum(w_log[:100])), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(w_log[100:120])), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(w_log[120:130])), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(w_log[130:])), 1.0, places=12)

        # Contrast: linear binning collapses >95% of points (decades 0..2) into bin 0
        w_lin = fdsplotlib.compute_regressogram_weights(meas, n_bins=10, log_bins=False, normalized=True)
        self.assertGreater(np.sum(meas <= 1.0), 125)
        self.assertAlmostEqual(float(np.sum(w_lin[meas <= 1.0])), 1.0, places=12)

        # Degenerate constant array must not divide by zero
        w_const = fdsplotlib.compute_regressogram_weights(np.array([5.0, 5.0, 5.0]), n_bins=10, log_bins=True)
        self.assertTrue(np.allclose(w_const, 1.0 / 3.0))

    def test_exact_lognormal_vs_delta_method_high_scatter(self):
        """Verify exact log-normal parameterization matches sqrt(1 + sigma_M^2) at high scatter."""
        rng = np.random.default_rng(42)
        sigma_m_true = 1.38
        sigma_ln_true = math.sqrt(math.log1p(sigma_m_true ** 2))
        sigma_e = 0.07
        sigma_ln_e = math.sqrt(math.log1p(sigma_e ** 2))
        delta_true = 1.20

        n = 40000
        theta = np.geomspace(1e-2, 1e2, n)
        E = theta * np.exp(rng.normal(-0.5 * sigma_ln_e ** 2, sigma_ln_e, n))
        M = delta_true * theta * np.exp(rng.normal(-0.5 * sigma_ln_true ** 2, sigma_ln_true, n))

        exact = fdsplotlib.compute_lognormal_stats(E, M, sigma_e=sigma_e, weight_data=False, exact_lognormal=True)
        delta_approx = fdsplotlib.compute_lognormal_stats(E, M, sigma_e=sigma_e, weight_data=False, exact_lognormal=False)

        # Exact log-normal recovers true delta and sigma_M within sampling noise (~2%)
        self.assertAlmostEqual(exact["delta"], delta_true, delta=0.04)
        self.assertAlmostEqual(exact["sigma_M"], sigma_m_true, delta=0.04)
        # Verify exact algebraic identity delta = exp(log_ratio_mean) * sqrt((1 + s_M^2)/(1 + s_E^2))
        expected_delta = math.exp(exact["log_ratio_mean"]) * math.sqrt(
            (1.0 + exact["sigma_M"] ** 2) / (1.0 + exact["sigma_E"] ** 2)
        )
        self.assertAlmostEqual(exact["delta"], expected_delta, places=12)
        # Delta-method sigma_M equals log-space u_m (~1.03) rather than linear CV (~1.38)
        self.assertLess(delta_approx["sigma_M"], exact["sigma_M"])

    def test_scatplot_opt_in_backward_compatibility(self):
        """Ensure scatplot default (Log_Regressogram=False, Exact_LogNormal=False) matches baseline exactly."""
        meas = np.array([1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0])
        pred = np.array([1.1, 2.3, 4.7, 11.5, 22.0, 58.0, 95.0, 240.0])
        saved_data = (
            ["Test Qty"],      # Save_Quantity
            ["ko"],            # Save_Group_Style
            ["none"],          # Save_Fill_Color
            ["Exp1"],          # Save_Group_Key_Label
            [meas],            # Save_Measured_Metric
            [pred],            # Save_Predicted_Metric
            ["test_case"],     # Save_Dataname
            [""],              # Save_Plot_Filename
            [""],              # Save_Dep_Title
            [""],              # Save_Error_Tolerance
            ["max"],           # Save_Metric_Type
            [["val"]],         # Save_Measured_Quantity
            [["val"]],         # Save_Predicted_Quantity
            [1],               # Save_csv_rownum
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_in = os.path.join(tmpdir, "scat_in.csv")
            with open(csv_in, "w", encoding="utf-8", newline="\n") as f:
                f.write(
                    "Scatter_Plot_Title,Ind_Title,Dep_Title,Plot_Min,Plot_Max,"
                    "Title_Position,Key_Position,Paper_Width_Factor,Sigma_2_E,"
                    "Weight_Data,Plot_Type,Plot_Filename\n"
                )
                f.write(
                    "Test Qty,Measured,Predicted,0.1,1000,0.03 0.95,SouthEast,1,10,yes,loglog,"
                    "Test_Out/test_scat\n"
                )

            out_default = os.path.join(tmpdir, "out_default")
            out_optin = os.path.join(tmpdir, "out_optin")
            os.makedirs(os.path.join(tmpdir, "Test_Out"), exist_ok=True)

            fdsplotlib.scatplot(
                saved_data,
                [0],
                Manuals_Dir=tmpdir,
                Scatterplot_Inputs_File=csv_in,
                Stats_Output="Validation",
                Scatterplot_Dir=out_default,
                verbose=False,
            )
            fdsplotlib.scatplot(
                saved_data,
                [0],
                Manuals_Dir=tmpdir,
                Scatterplot_Inputs_File=csv_in,
                Stats_Output="Validation",
                Scatterplot_Dir=out_optin,
                verbose=False,
                Log_Regressogram=True,
                Exact_LogNormal=True,
            )

            with open(os.path.join(out_default, "validation_scatterplot_output.csv"), encoding="utf-8") as f:
                lines_def = f.readlines()
            with open(os.path.join(out_optin, "validation_scatterplot_output.csv"), encoding="utf-8") as f:
                lines_opt = f.readlines()

            self.assertEqual(len(lines_def), 2)
            self.assertEqual(len(lines_opt), 2)
            # Default reproduces exact legacy 10-bin linear formula
            parts_def = lines_def[1].strip().split(",")
            parts_opt = lines_opt[1].strip().split(",")
            # Opt-in log-spaced + exact log-normal produces distinct finite stats
            delta_def, sm_def = float(parts_def[-1]), float(parts_def[-2])
            delta_opt, sm_opt = float(parts_opt[-1]), float(parts_opt[-2])
            self.assertTrue(math.isfinite(delta_def) and math.isfinite(sm_def))
            self.assertTrue(math.isfinite(delta_opt) and math.isfinite(sm_opt))
            # Verify default matches exact legacy 10-bin linear [0, max_meas] formula
            w_leg = fdsplotlib.compute_regressogram_weights(meas, n_bins=10, log_bins=False, normalized=False)
            lr = np.log(pred) - np.log(meas)
            lr_bar = float(np.sum(lr * w_leg) / np.sum(w_leg))
            u_leg = math.sqrt(float(np.sum(((lr - lr_bar) ** 2) * w_leg) / (np.sum(w_leg) - 1.0)))
            se_leg = min(u_leg / math.sqrt(2.0), 0.10)
            sm_leg = math.sqrt(max(0.0, u_leg ** 2 - se_leg ** 2))
            delta_leg = math.exp(lr_bar + 0.5 * sm_leg ** 2 - 0.5 * se_leg ** 2)
            self.assertAlmostEqual(delta_def, delta_leg, places=2)
            self.assertAlmostEqual(sm_def, sm_leg, places=2)
            self.assertNotAlmostEqual(delta_def, delta_opt, places=3)


if __name__ == "__main__":
    unittest.main()
