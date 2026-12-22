"""
Multi-Fidelity Coarse-to-Fine Gaussian Process Bayesian Optimizer & Sobol Sensitivity Engine.

Implements:
1. Exact Cholesky Matern 5/2 ARD Gaussian Process (ExactMaternGP);
2. Kennedy & O'Hagan (2000) Autoregressive Co-Kriging Multi-Fidelity GP (KennedyOHaganMFGP):
       f_fine(x) = rho * f_coarse(x) + delta(x)
   with coupled joint block-Cholesky marginal likelihood optimization via scipy.optimize;
3. Constrained Expected Improvement (cEI) + ParEGO multi-objective Pareto acquisition;
4. Two-stage Coarse (2*dx) -> Fine (dx) Bayesian Optimization campaign with automatic
   Pareto/feasible candidate promotion and discrepancy GP updates;
5. Variance-based Sobol First-Order (S1) and Total-Effect (ST) global sensitivity analysis
   on the trained multi-fidelity GP via scipy.stats.qmc.Sobol Saltelli/Jansen estimator.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erf
from scipy.stats import qmc

from .study import FDSStudyRunner, SimulationResult, StudyManifest

SQRT5 = math.sqrt(5.0)
SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return INV_SQRT2PI * np.exp(-0.5 * np.square(z))


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / SQRT2))


def matern52_ard_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    lengthscales: np.ndarray,
    variance: float,
) -> np.ndarray:
    """
    ARD Matern 5/2 covariance matrix between X1 (N1, D) and X2 (N2, D).
    k(x, x') = sigma^2 * (1 + sqrt(5)*r + (5/3)*r^2) * exp(-sqrt(5)*r)
    """
    ls = np.maximum(np.asarray(lengthscales, dtype=float), 1e-4)
    X1_s = np.asarray(X1, dtype=float) / ls[None, :]
    X2_s = np.asarray(X2, dtype=float) / ls[None, :]
    sq_dist = np.sum(
        np.square(X1_s[:, None, :] - X2_s[None, :, :]),
        axis=-1,
    )
    sq_dist = np.maximum(sq_dist, 0.0)
    r = np.sqrt(sq_dist + 1e-18)
    sr = SQRT5 * r
    return float(variance) * (1.0 + sr + (5.0 / 3.0) * sq_dist) * np.exp(-sr)


class ExactMaternGP:
    """Single-fidelity ARD Matern 5/2 Gaussian Process trained via exact Cholesky MLE."""

    def __init__(self, dim: int, n_restarts: int = 5, seed: int = 42) -> None:
        self.dim = dim
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)

        self.X_train: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.lengthscales: np.ndarray = np.full(dim, 0.35, dtype=float)
        self.variance: float = 1.0
        self.noise_var: float = 1e-4
        self._cho: Optional[Tuple[np.ndarray, bool]] = None
        self._alpha: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExactMaternGP":
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float).ravel()
        n = len(y_arr)
        self.X_train = X_arr

        self.y_mean = float(np.mean(y_arr))
        raw_std = float(np.std(y_arr))
        self.y_std = raw_std if raw_std > 1e-9 else 1.0
        y_norm = (y_arr - self.y_mean) / self.y_std

        if n < 3 or raw_std <= 1e-9:
            self.lengthscales = np.full(self.dim, 0.35)
            self.variance = 1.0
            self.noise_var = 1e-3
            K = matern52_ard_kernel(X_arr, X_arr, self.lengthscales, self.variance)
            K[np.diag_indices_from(K)] += self.noise_var
            self._cho = cho_factor(K, lower=True)
            self._alpha = cho_solve(self._cho, y_norm)
            return self

        # theta = [log_ls_1..D, log_var, log_noise]
        bounds = (
            [(math.log(0.05), math.log(2.5))] * self.dim
            + [(math.log(0.05), math.log(10.0))]
            + [(math.log(1e-5), math.log(0.25))]
        )

        def nll(theta: np.ndarray) -> float:
            ls = np.exp(theta[: self.dim])
            var = float(np.exp(theta[self.dim]))
            noise = float(np.exp(theta[self.dim + 1]))
            K = matern52_ard_kernel(X_arr, X_arr, ls, var)
            K[np.diag_indices_from(K)] += noise + 1e-8
            try:
                c, low = cho_factor(K, lower=True)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve((c, low), y_norm)
            data_fit = 0.5 * float(np.dot(y_norm, alpha))
            complexity = float(np.sum(np.log(np.diag(c))))
            # Mild weakly-informative prior centering lengthscales near 0.35 for small-N stability
            reg = 0.05 * float(np.sum(np.square(theta[: self.dim] - math.log(0.35))))
            return data_fit + complexity + reg

        inits = [
            np.concatenate([
                np.full(self.dim, math.log(0.35)),
                [0.0, math.log(1e-3)],
            ])
        ]
        for _ in range(max(0, self.n_restarts - 1)):
            p0 = np.array([self.rng.uniform(b[0], b[1]) for b in bounds], dtype=float)
            inits.append(p0)

        best_theta = inits[0]
        best_val = float("inf")
        for p0 in inits:
            res = minimize(nll, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 120})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_theta = res.x

        self.lengthscales = np.exp(best_theta[: self.dim])
        self.variance = float(np.exp(best_theta[self.dim]))
        self.noise_var = float(np.exp(best_theta[self.dim + 1])) + 1e-8

        K = matern52_ard_kernel(X_arr, X_arr, self.lengthscales, self.variance)
        K[np.diag_indices_from(K)] += self.noise_var
        self._cho = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._cho, y_norm)
        return self

    def predict(self, X_star: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        assert self.X_train is not None and self._cho is not None and self._alpha is not None
        Xs = np.atleast_2d(np.asarray(X_star, dtype=float))
        K_s = matern52_ard_kernel(Xs, self.X_train, self.lengthscales, self.variance)
        mu_norm = K_s @ self._alpha
        mu = self.y_mean + self.y_std * mu_norm
        if not return_std:
            return mu, np.zeros_like(mu)
        v = cho_solve(self._cho, K_s.T)
        var_norm = np.maximum(self.variance - np.sum(K_s * v.T, axis=1), 1e-10)
        std = self.y_std * np.sqrt(var_norm)
        return mu, std


class KennedyOHaganMFGP:
    """
    Exact Joint Block-Cholesky Kennedy-O'Hagan (2000) Autoregressive Co-Kriging GP:
        f_fine(x) = rho * f_coarse(x) + delta(x)
    where f_coarse ~ GP(mu_c, K_c(ell_c, sigma_c^2)) and delta ~ GP(mu_d, K_d(ell_d, sigma_d^2)).
    """

    def __init__(self, dim: int, n_restarts: int = 6, seed: int = 42) -> None:
        self.dim = dim
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)

        self.coarse_gp = ExactMaternGP(dim=dim, n_restarts=n_restarts, seed=seed)

        self.X_c: Optional[np.ndarray] = None
        self.X_f: Optional[np.ndarray] = None
        self.y_scale_mean: float = 0.0
        self.y_scale_std: float = 1.0

        self.rho: float = 1.0
        self.mu_c: float = 0.0
        self.mu_d: float = 0.0
        self.ls_c: np.ndarray = np.full(dim, 0.35)
        self.var_c: float = 1.0
        self.noise_c: float = 1e-3
        self.ls_d: np.ndarray = np.full(dim, 0.45)
        self.var_d: float = 0.15
        self.noise_f: float = 1e-4

        self._has_fine: bool = False
        self._single_fine_offset: float = 0.0
        self._cho_joint: Optional[Tuple[np.ndarray, bool]] = None
        self._alpha_joint: Optional[np.ndarray] = None

    def fit(
        self,
        X_coarse: np.ndarray,
        y_coarse: np.ndarray,
        X_fine: Optional[np.ndarray] = None,
        y_fine: Optional[np.ndarray] = None,
    ) -> "KennedyOHaganMFGP":
        Xc = np.atleast_2d(np.asarray(X_coarse, dtype=float))
        yc = np.asarray(y_coarse, dtype=float).ravel()
        self.X_c = Xc
        self.coarse_gp.fit(Xc, yc)

        if X_fine is None or y_fine is None or len(y_fine) == 0:
            self._has_fine = False
            self.X_f = None
            self.rho = 1.0
            self.mu_d = 0.0
            return self

        Xf = np.atleast_2d(np.asarray(X_fine, dtype=float))
        yf = np.asarray(y_fine, dtype=float).ravel()
        self.X_f = Xf
        nf = len(yf)

        if nf == 1:
            self._has_fine = False
            mu_c_at_f, _ = self.coarse_gp.predict(Xf, return_std=False)
            self._single_fine_offset = float(yf[0] - mu_c_at_f[0])
            self.rho = 1.0
            self.mu_d = self._single_fine_offset
            return self

        self._has_fine = True
        self._single_fine_offset = 0.0

        all_y = np.concatenate([yc, yf])
        self.y_scale_mean = float(np.mean(all_y))
        s_std = float(np.std(all_y))
        self.y_scale_std = s_std if s_std > 1e-9 else 1.0

        yc_n = (yc - self.y_scale_mean) / self.y_scale_std
        yf_n = (yf - self.y_scale_mean) / self.y_scale_std
        y_joint = np.concatenate([yc_n, yf_n])
        nc = len(yc_n)

        # Initialize coarse kernel from fitted single-fidelity coarse GP (rescaled to joint scale)
        scale_ratio_sq = (self.coarse_gp.y_std / self.y_scale_std) ** 2
        self.ls_c = self.coarse_gp.lengthscales.copy()
        self.var_c = max(self.coarse_gp.variance * scale_ratio_sq, 0.02)
        self.noise_c = max(self.coarse_gp.noise_var * scale_ratio_sq, 1e-5)
        self.mu_c = float(np.mean(yc_n))

        Kc_cc = matern52_ard_kernel(Xc, Xc, self.ls_c, self.var_c)
        Kc_cf = matern52_ard_kernel(Xc, Xf, self.ls_c, self.var_c)
        Kc_ff = matern52_ard_kernel(Xf, Xf, self.ls_c, self.var_c)

        # Optimize [rho, mu_d, log_ls_d (D), log_var_d, log_noise_f] on exact coupled block likelihood
        bounds = (
            [(0.60, 1.65)]  # rho (positive physical correlation across coarse/fine grid resolutions)
            + [(-2.0, 2.0)]  # mu_d (normalized discrepancy mean)
            + [(math.log(0.10), math.log(2.5))] * self.dim  # ell_delta
            + [(math.log(1e-3), math.log(2.0))]  # var_delta
            + [(math.log(1e-6), math.log(0.08))]  # noise_fine
        )

        mean_ratio = self.y_scale_mean / self.y_scale_std

        def joint_nll(phi: np.ndarray) -> float:
            rho = float(phi[0])
            mu_d = float(phi[1])
            ls_d = np.exp(phi[2 : 2 + self.dim])
            var_d = float(np.exp(phi[2 + self.dim]))
            noise_f = float(np.exp(phi[3 + self.dim]))

            Kd_ff = matern52_ard_kernel(Xf, Xf, ls_d, var_d)

            K_top_left = Kc_cc.copy()
            K_top_left[np.diag_indices(nc)] += self.noise_c + 1e-8
            K_top_right = rho * Kc_cf
            K_bot_right = (rho * rho) * Kc_ff + Kd_ff
            K_bot_right[np.diag_indices(nf)] += noise_f + 1e-8

            K_joint = np.block([
                [K_top_left, K_top_right],
                [K_top_right.T, K_bot_right],
            ])

            # Physical f_f = rho * f_c + delta -> y_f,n = rho * y_c,n + delta_n + (rho - 1) * (y_bar / s)
            m_joint = np.concatenate([
                np.full(nc, self.mu_c),
                np.full(nf, rho * self.mu_c + mu_d + (rho - 1.0) * mean_ratio),
            ])
            resid = y_joint - m_joint

            try:
                c, low = cho_factor(K_joint, lower=True)
            except np.linalg.LinAlgError:
                return 1e12

            alpha = cho_solve((c, low), resid)
            data_fit = 0.5 * float(np.dot(resid, alpha))
            complexity = float(np.sum(np.log(np.diag(c))))
            reg = (
                0.25 * ((rho - 1.0) ** 2)
                + 0.05 * float(np.sum(np.square(phi[2 : 2 + self.dim] - math.log(0.45))))
            )
            return data_fit + complexity + reg

        # Estimate empirical initial rho and mu_d from coarse predictions at X_f
        mu_c_on_f_phys, _ = self.coarse_gp.predict(Xf, return_std=False)
        mu_c_on_f_n = (mu_c_on_f_phys - self.y_scale_mean) / self.y_scale_std
        if np.std(mu_c_on_f_n) > 1e-6 and nf >= 3:
            cov_cf = float(np.cov(mu_c_on_f_n, yf_n, bias=True)[0, 1])
            var_cf = float(np.var(mu_c_on_f_n))
            rho_init = float(np.clip(cov_cf / max(var_cf, 1e-6), 0.3, 1.8))
        else:
            rho_init = 1.0
        mu_d_init = float(np.clip(np.mean(yf_n - rho_init * mu_c_on_f_n - (rho_init - 1.0) * mean_ratio), -2.0, 2.0))

        inits = [
            np.concatenate([
                [rho_init, mu_d_init],
                np.full(self.dim, math.log(0.45)),
                [math.log(0.15), math.log(1e-4)],
            ])
        ]
        for _ in range(max(0, self.n_restarts - 1)):
            inits.append(np.array([self.rng.uniform(b[0], b[1]) for b in bounds], dtype=float))

        best_phi = inits[0]
        best_val = float("inf")
        for p0 in inits:
            res = minimize(joint_nll, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 140})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_phi = res.x

        self.rho = float(best_phi[0])
        self.mu_d = float(best_phi[1])
        self.ls_d = np.exp(best_phi[2 : 2 + self.dim])
        self.var_d = float(np.exp(best_phi[2 + self.dim]))
        self.noise_f = float(np.exp(best_phi[3 + self.dim])) + 1e-8

        Kd_ff = matern52_ard_kernel(Xf, Xf, self.ls_d, self.var_d)
        K_top_left = Kc_cc.copy()
        K_top_left[np.diag_indices(nc)] += self.noise_c + 1e-8
        K_top_right = self.rho * Kc_cf
        K_bot_right = (self.rho ** 2) * Kc_ff + Kd_ff
        K_bot_right[np.diag_indices(nf)] += self.noise_f

        K_joint = np.block([
            [K_top_left, K_top_right],
            [K_top_right.T, K_bot_right],
        ])
        m_joint = np.concatenate([
            np.full(nc, self.mu_c),
            np.full(nf, self.rho * self.mu_c + self.mu_d + (self.rho - 1.0) * mean_ratio),
        ])
        self._cho_joint = cho_factor(K_joint, lower=True)
        self._alpha_joint = cho_solve(self._cho_joint, y_joint - m_joint)
        return self

    def predict_fine(self, X_star: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Posterior predictive mean and std of f_fine(X_star) in physical units."""
        Xs = np.atleast_2d(np.asarray(X_star, dtype=float))
        if not self._has_fine:
            mu_c, std_c = self.coarse_gp.predict(Xs, return_std=return_std)
            return mu_c + self._single_fine_offset, std_c

        assert self.X_c is not None and self.X_f is not None
        assert self._cho_joint is not None and self._alpha_joint is not None

        Kc_sc = matern52_ard_kernel(Xs, self.X_c, self.ls_c, self.var_c)
        Kc_sf = matern52_ard_kernel(Xs, self.X_f, self.ls_c, self.var_c)
        Kd_sf = matern52_ard_kernel(Xs, self.X_f, self.ls_d, self.var_d)

        k_star = np.hstack([
            self.rho * Kc_sc,
            (self.rho ** 2) * Kc_sf + Kd_sf,
        ])
        prior_mean_n = (
            self.rho * self.mu_c
            + self.mu_d
            + (self.rho - 1.0) * (self.y_scale_mean / self.y_scale_std)
        )
        mu_n = prior_mean_n + k_star @ self._alpha_joint
        mu = self.y_scale_mean + self.y_scale_std * mu_n

        if not return_std:
            return mu, np.zeros_like(mu)

        v = cho_solve(self._cho_joint, k_star.T)
        prior_var_n = (self.rho ** 2) * self.var_c + self.var_d
        var_n = np.maximum(prior_var_n - np.sum(k_star * v.T, axis=1), 1e-10)
        std = self.y_scale_std * np.sqrt(var_n)
        return mu, std

    def predict_coarse(self, X_star: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        return self.coarse_gp.predict(X_star, return_std=return_std)

    def predict_discrepancy(self, X_star: np.ndarray) -> np.ndarray:
        """Estimate learned grid-resolution discrepancy delta(x) = f_fine(x) - rho * f_coarse(x)."""
        mu_f, _ = self.predict_fine(X_star, return_std=False)
        mu_c, _ = self.predict_coarse(X_star, return_std=False)
        return mu_f - self.rho * mu_c


def constrained_expected_improvement(
    X_cand: np.ndarray,
    obj_gp: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    constraint_gps: List[Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]],
    best_feasible_obj: Optional[float],
    xi: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Constrained Expected Improvement cEI(x) = EI(x) * prod_m P(g_m(x) >= 0)
    for minimization, returning (cei, pof).
    """
    mu, std = obj_gp(X_cand)
    std_safe = np.maximum(std, 1e-9)

    pof = np.ones(len(X_cand), dtype=float)
    expected_viol = np.zeros(len(X_cand), dtype=float)
    for c_pred in constraint_gps:
        c_mu, c_std = c_pred(X_cand)
        c_std_s = np.maximum(c_std, 1e-6)
        z_c = c_mu / c_std_s
        p_m = _norm_cdf(z_c)
        pof *= p_m
        expected_viol += np.maximum(0.0, -c_mu)

    if best_feasible_obj is not None and math.isfinite(best_feasible_obj):
        imp = best_feasible_obj - mu - xi
        z = imp / std_safe
        ei = imp * _norm_cdf(z) + std_safe * _norm_pdf(z)
        ei = np.maximum(ei, 0.0)
        # Standard Gelbart/Gardner Constrained EI: cEI(x) = EI(x) * prod_m Phi(c_mu_m / c_std_m)
        cei = ei * pof
        if float(np.max(cei)) < 1e-12:
            cei = pof / (1.0 + expected_viol) + 0.05 * std_safe
        return cei, pof
    else:
        # Phase before first feasible point: maximize joint probability of feasibility
        # modulated by exploration uncertainty and expected violation reduction
        acq = pof + 1.0 / (1.0 + expected_viol) + 0.10 * (std_safe / (np.max(std_safe) + 1e-9))
        return acq, pof


def extract_pareto_front(
    results: Sequence[SimulationResult],
    obj_keys: Tuple[str, str] = ("fan_capacity_cost_index", "neg_aset_safety_margin_s"),
    feasible_only: bool = True,
) -> List[SimulationResult]:
    """
    Extract non-dominated Pareto-optimal simulation results for simultaneous minimization
    of two engineering objectives (e.g. Fan Cost Index vs -ASET Safety Margin).
    """
    pool = [r for r in results if (r.feasible or not feasible_only)]
    if not pool:
        pool = list(results)
    if not pool:
        return []

    k1, k2 = obj_keys
    pts = np.array(
        [[r.secondary_objectives.get(k1, r.objective), r.secondary_objectives.get(k2, -r.aset_margin_s)]
         for r in pool],
        dtype=float,
    )

    n = len(pool)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (pts[j, 0] <= pts[i, 0] and pts[j, 1] <= pts[i, 1]) and (
                pts[j, 0] < pts[i, 0] or pts[j, 1] < pts[i, 1]
            ):
                is_pareto[i] = False
                break

    pareto = [pool[i] for i in range(n) if is_pareto[i]]
    pareto.sort(key=lambda r: r.secondary_objectives.get(k1, r.objective))
    return pareto


@dataclass
class SobolSensitivityResult:
    """Variance-based global Sobol First-Order (S1) and Total-Effect (ST) sensitivity indices."""

    target_name: str
    param_names: List[str]
    s1: Dict[str, float]
    st: Dict[str, float]
    s1_ci95: Dict[str, float]
    st_ci95: Dict[str, float]
    total_variance: float
    mean_prediction: float
    n_base_samples: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_name": self.target_name,
            "param_names": list(self.param_names),
            "S1": {k: float(v) for k, v in self.s1.items()},
            "ST": {k: float(v) for k, v in self.st.items()},
            "S1_ci95": {k: float(v) for k, v in self.s1_ci95.items()},
            "ST_ci95": {k: float(v) for k, v in self.st_ci95.items()},
            "total_variance": float(self.total_variance),
            "mean_prediction": float(self.mean_prediction),
            "n_base_samples": int(self.n_base_samples),
        }


def compute_sobol_indices(
    surrogate_mean_fn: Callable[[np.ndarray], np.ndarray],
    param_names: List[str],
    target_name: str = "ASET_margin_s",
    m_pow2: int = 12,
    seed: int = 2026,
) -> SobolSensitivityResult:
    """
    Compute variance-based First-Order (S1) and Total-Effect (ST) Sobol sensitivity indices
    on a trained Multi-Fidelity GP using scipy.stats.qmc.Sobol Saltelli/Jansen sampling.

    N = 2^m_pow2 (default 4096 -> 4096*(D+2) surrogate evaluations).
    Guarantees theoretically consistent 0 <= S1_i <= ST_i <= 1.0.
    """
    dim = len(param_names)
    n = 2 ** int(m_pow2)
    sampler = qmc.Sobol(d=2 * dim, scramble=True, seed=seed)
    ab = sampler.random_base2(m=int(m_pow2))
    A = ab[:, :dim]
    B = ab[:, dim:]

    f_A = np.asarray(surrogate_mean_fn(A), dtype=float).ravel()
    f_B = np.asarray(surrogate_mean_fn(B), dtype=float).ravel()

    f_AB_list: List[np.ndarray] = []
    for i in range(dim):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        f_AB_list.append(np.asarray(surrogate_mean_fn(AB_i), dtype=float).ravel())

    pooled = np.concatenate([f_A, f_B])
    mean_pred = float(np.mean(pooled))
    var_y = float(np.var(pooled, ddof=1))
    if var_y < 1e-14:
        zeros = {p: 0.0 for p in param_names}
        return SobolSensitivityResult(
            target_name=target_name,
            param_names=param_names,
            s1=zeros,
            st=zeros,
            s1_ci95=zeros,
            st_ci95=zeros,
            total_variance=var_y,
            mean_prediction=mean_pred,
            n_base_samples=n,
        )

    rng = np.random.default_rng(seed + 17)
    n_boot = 200
    s1_dict: Dict[str, float] = {}
    st_dict: Dict[str, float] = {}
    s1_ci: Dict[str, float] = {}
    st_ci: Dict[str, float] = {}

    for i, pname in enumerate(param_names):
        f_ABi = f_AB_list[i]
        # Jansen (1999) / Saltelli et al. (2010) variance estimators
        diff_total = np.square(f_A - f_ABi)
        diff_first = np.square(f_B - f_ABi)

        st_raw = 0.5 * float(np.mean(diff_total)) / var_y
        s1_raw = (var_y - 0.5 * float(np.mean(diff_first))) / var_y

        st_val = float(np.clip(st_raw, 0.0, 1.0))
        s1_val = float(np.clip(s1_raw, 0.0, st_val))

        # Bootstrap 95% confidence half-widths
        b_s1 = np.empty(n_boot, dtype=float)
        b_st = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            vy_b = max(0.5 * (float(np.var(f_A[idx])) + float(np.var(f_B[idx]))), 1e-14)
            st_b = np.clip(0.5 * float(np.mean(diff_total[idx])) / vy_b, 0.0, 1.0)
            s1_b = np.clip((vy_b - 0.5 * float(np.mean(diff_first[idx]))) / vy_b, 0.0, st_b)
            b_st[b] = st_b
            b_s1[b] = s1_b

        s1_dict[pname] = s1_val
        st_dict[pname] = st_val
        s1_ci[pname] = 1.96 * float(np.std(b_s1, ddof=1))
        st_ci[pname] = 1.96 * float(np.std(b_st, ddof=1))

    return SobolSensitivityResult(
        target_name=target_name,
        param_names=param_names,
        s1=s1_dict,
        st=st_dict,
        s1_ci95=s1_ci,
        st_ci95=st_ci,
        total_variance=var_y,
        mean_prediction=mean_pred,
        n_base_samples=n,
    )


@dataclass
class MFOptimizationSummary:
    """Complete output of a two-stage Multi-Fidelity Coarse-to-Fine BO campaign."""

    study_name: str
    coarse_results: List[SimulationResult]
    fine_results: List[SimulationResult]
    best_fine_result: SimulationResult
    best_coarse_result: SimulationResult
    pareto_fine: List[SimulationResult]
    pareto_all: List[SimulationResult]
    learned_rho_objective: float
    learned_mu_delta_objective: float
    learned_rho_aset: float
    learned_mu_delta_aset: float
    sobol_aset_margin: SobolSensitivityResult
    sobol_objective: SobolSensitivityResult
    stage1_wall_time_s: float
    stage2_wall_time_s: float
    total_wall_time_s: float
    total_fds_cpu_time_s: float
    mean_coarse_run_wall_s: float
    mean_fine_run_wall_s: float
    coarse_to_fine_per_run_speedup: float
    convergence_history: List[Dict[str, Any]] = field(default_factory=list)


class MultiFidelityBayesianOptimizer:
    """
    Two-stage Coarse-to-Fine Multi-Fidelity Bayesian Optimizer for FDS engineering design
    and inverse material calibration.
    """

    def __init__(
        self,
        manifest: StudyManifest,
        runner: FDSStudyRunner,
        seed: int = 42,
    ) -> None:
        self.manifest = manifest
        self.runner = runner
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.obj_mfgp = KennedyOHaganMFGP(dim=manifest.dim, seed=seed)
        self.aset_mfgp = KennedyOHaganMFGP(dim=manifest.dim, seed=seed + 101)
        self.constraint_mfgps: Dict[str, KennedyOHaganMFGP] = {}

        self.coarse_results: List[SimulationResult] = []
        self.fine_results: List[SimulationResult] = []
        self.convergence_history: List[Dict[str, Any]] = []

    def _fit_all_surrogates(self) -> None:
        Xc = np.array([r.u_vector for r in self.coarse_results], dtype=float)
        yc_obj = np.array([r.objective for r in self.coarse_results], dtype=float)
        yc_aset = np.array([r.aset_margin_s for r in self.coarse_results], dtype=float)

        if self.fine_results:
            Xf = np.array([r.u_vector for r in self.fine_results], dtype=float)
            yf_obj = np.array([r.objective for r in self.fine_results], dtype=float)
            yf_aset = np.array([r.aset_margin_s for r in self.fine_results], dtype=float)
        else:
            Xf, yf_obj, yf_aset = None, None, None

        self.obj_mfgp.fit(Xc, yc_obj, Xf, yf_obj)
        self.aset_mfgp.fit(Xc, yc_aset, Xf, yf_aset)

        c_names = list(self.coarse_results[0].constraint_margins.keys())
        for idx, cname in enumerate(c_names):
            if cname not in self.constraint_mfgps:
                self.constraint_mfgps[cname] = KennedyOHaganMFGP(
                    dim=self.manifest.dim, seed=self.seed + 200 + idx
                )
            yc_m = np.array([r.constraint_margins[cname] for r in self.coarse_results], dtype=float)
            yf_m = (
                np.array([r.constraint_margins[cname] for r in self.fine_results], dtype=float)
                if self.fine_results
                else None
            )
            self.constraint_mfgps[cname].fit(Xc, yc_m, Xf, yf_m)

    def _propose_candidates(
        self,
        n_batch: int,
        target_fidelity: str,
        existing_u: np.ndarray,
        use_pareto_scalarization: bool = False,
    ) -> List[np.ndarray]:
        """Select n_batch diverse high-cEI points via scrambled Sobol pool + local L-BFGS-B polish."""
        sampler = qmc.Sobol(d=self.manifest.dim, scramble=True, seed=int(self.rng.integers(1, 1_000_000)))
        pool = sampler.random_base2(m=11)  # 2048 candidates in [0, 1]^D

        if target_fidelity == "fine" and self.fine_results:
            # Center candidate pool with 50% global Sobol + 50% Multi-Fidelity Trust Region
            # around current best fine feasible incumbent (MF-TuRBO boundary refinement)
            best_f_inc = self._best_result(self.fine_results)
            u_center = np.array(best_f_inc.u_vector, dtype=float)
            half = len(pool) // 2
            tr_offsets = (pool[half:] - 0.5) * 0.90  # hypercube radius +/- 0.45 around u_center
            tr_pts = np.clip(u_center[None, :] + tr_offsets, 0.0, 1.0)
            pool = np.vstack([pool[:half], tr_pts])
        if target_fidelity == "fine":
            pool_results = self.fine_results if self.fine_results else self.coarse_results
            pred_obj = lambda X: self.obj_mfgp.predict_fine(X, return_std=True)
            pred_aset = lambda X: self.aset_mfgp.predict_fine(X, return_std=True)
            c_preds = [
                (lambda gp: (lambda X: gp.predict_fine(X, return_std=True)))(gp)
                for gp in self.constraint_mfgps.values()
            ]
        else:
            pool_results = self.coarse_results
            pred_obj = lambda X: self.obj_mfgp.predict_coarse(X, return_std=True)
            pred_aset = lambda X: self.aset_mfgp.predict_coarse(X, return_std=True)
            c_preds = [
                (lambda gp: (lambda X: gp.predict_coarse(X, return_std=True)))(gp)
                for gp in self.constraint_mfgps.values()
            ]

        feas_objs = [r.objective for r in pool_results if r.feasible]
        best_feas = min(feas_objs) if feas_objs else None

        chosen: List[np.ndarray] = []
        occupied = existing_u.copy() if len(existing_u) > 0 else np.empty((0, self.manifest.dim))
        min_dist = 0.06 / math.sqrt(max(1, self.manifest.dim))

        for b_idx in range(n_batch):
            if use_pareto_scalarization and (b_idx % 2 == 1):
                # Knowles (2006) ParEGO augmented Tchebycheff scalarization over normalized [0, 1] objectives
                w = float(self.rng.uniform(0.20, 0.80))
                rho_tcheb = 0.05
                all_o1 = np.array([r.objective for r in pool_results], dtype=float)
                all_o2 = np.array([-r.aset_margin_s for r in pool_results], dtype=float)
                o1_min, o1_rng = float(np.min(all_o1)), max(float(np.ptp(all_o1)), 1e-6)
                o2_min, o2_rng = float(np.min(all_o2)), max(float(np.ptp(all_o2)), 1e-6)

                def scalar_pred(
                    X: np.ndarray,
                    w_val: float = w,
                    r_tc: float = rho_tcheb,
                    a_min: float = o1_min,
                    a_rng: float = o1_rng,
                    b_min: float = o2_min,
                    b_rng: float = o2_rng,
                ) -> Tuple[np.ndarray, np.ndarray]:
                    m1, s1 = pred_obj(X)
                    m2, s2 = pred_aset(X)
                    f1 = (m1 - a_min) / a_rng
                    f2 = (-m2 - b_min) / b_rng
                    sf1 = s1 / a_rng
                    sf2 = s2 / b_rng
                    wf1 = w_val * f1
                    wf2 = (1.0 - w_val) * f2
                    mu_s = np.maximum(wf1, wf2) + r_tc * (wf1 + wf2)
                    dom1 = (wf1 >= wf2).astype(float)
                    std_s = np.sqrt(
                        ((dom1 + r_tc) * w_val * sf1) ** 2
                        + (((1.0 - dom1) + r_tc) * (1.0 - w_val) * sf2) ** 2
                    )
                    return mu_s, std_s

                feas_s = [
                    max(w * (r.objective - o1_min) / o1_rng, (1.0 - w) * (-r.aset_margin_s - o2_min) / o2_rng)
                    + rho_tcheb * (
                        w * (r.objective - o1_min) / o1_rng + (1.0 - w) * (-r.aset_margin_s - o2_min) / o2_rng
                    )
                    for r in pool_results if r.feasible
                ]
                bf_s = min(feas_s) if feas_s else None
                acq, _ = constrained_expected_improvement(pool, scalar_pred, c_preds, bf_s, xi=0.015)
                active_pred, active_bf = scalar_pred, bf_s
            else:
                acq, _ = constrained_expected_improvement(pool, pred_obj, c_preds, best_feas, xi=0.01)
                active_pred, active_bf = pred_obj, best_feas

            # Penalize proximity to already-evaluated or already-chosen batch points
            if len(occupied) > 0:
                dists = np.min(
                    np.linalg.norm(pool[:, None, :] - occupied[None, :, :], axis=-1),
                    axis=1,
                )
                acq = np.where(dists < min_dist, -1e9, acq * np.clip(dists / (2.0 * min_dist), 0.25, 1.0))

            top_indices = np.argsort(acq)[::-1][:4]
            best_u = pool[int(top_indices[0])].copy()
            best_acq_val = float(acq[int(top_indices[0])])

            # Polish top seed with L-BFGS-B
            bounds_01 = [(0.0, 1.0)] * self.manifest.dim
            for seed_idx in top_indices[:2]:
                x0 = pool[int(seed_idx)]
                def neg_acq_single(x: np.ndarray) -> float:
                    X1 = np.atleast_2d(x)
                    val, _ = constrained_expected_improvement(X1, active_pred, c_preds, active_bf, xi=0.01)
                    if len(occupied) > 0:
                        d_min = float(np.min(np.linalg.norm(occupied - x[None, :], axis=1)))
                        if d_min < min_dist:
                            return 1e6 + (min_dist - d_min) * 1e4
                    return -float(val[0])

                res = minimize(neg_acq_single, x0, method="L-BFGS-B", bounds=bounds_01, options={"maxiter": 35})
                if -res.fun > best_acq_val:
                    best_acq_val = -float(res.fun)
                    best_u = np.clip(res.x, 0.0, 1.0)

            chosen.append(best_u)
            occupied = np.vstack([occupied, best_u[None, :]]) if len(occupied) > 0 else best_u[None, :]

        return chosen

    def _select_stage2_promotions(self, n_promote: int) -> List[np.ndarray]:
        """
        Multi-Fidelity Trust-Region (MF-TuRBO) Stage 2 Promotion:
        1) Best Stage 1 coarse-feasible incumbent u_best_c (high-confidence feasible anchor);
        2) Surrogate-guided optimistic-discrepancy trust-region descent points along the
           coarse GP objective gradient around u_best_c (probing where fine-mesh reduced
           numerical diffusion unlocks lower-cost designs);
        3) Diverse Pareto-optimal / top coarse designs to fill remaining slots.
        """
        best_c = self._best_result(self.coarse_results)
        u_best = np.array(best_c.u_vector, dtype=float)
        selected: List[np.ndarray] = [u_best]

        if n_promote >= 2 and self.constraint_mfgps:
            sampler = qmc.Sobol(
                d=self.manifest.dim,
                scramble=True,
                seed=int(self.rng.integers(1, 1_000_000)),
            )
            pool = sampler.random_base2(m=12)  # 4096 candidates
            dists = np.linalg.norm(pool - u_best[None, :], axis=1)
            mu_f, _ = self.obj_mfgp.predict_coarse(pool, return_std=False)
            min_m = np.full(len(pool), np.inf)
            for gp in self.constraint_mfgps.values():
                cm, _ = gp.predict_coarse(pool, return_std=False)
                min_m = np.minimum(min_m, cm)

            # Probe optimistic coarse-to-fine discrepancy trust region (R_tr=0.75, tau=0.50)
            cand_idx = np.where((dists <= 0.78) & (dists >= 0.15) & (min_m + 0.50 >= 0.0))[0]
            if len(cand_idx) > 0:
                u_tr = pool[int(cand_idx[int(np.argmin(mu_f[cand_idx]))])]
                # Midpoint probe (moderate step) and aggressive trust-region boundary probe
                u_mid = np.clip(0.45 * u_best + 0.55 * u_tr, 0.0, 1.0)
                selected.append(u_mid)
                if n_promote >= 3:
                    u_outer = np.clip(0.15 * u_best + 0.85 * u_tr, 0.0, 1.0)
                    if all(float(np.linalg.norm(u_outer - s)) > 0.08 for s in selected):
                        selected.append(u_outer)

        pareto_c = extract_pareto_front(self.coarse_results, feasible_only=True)
        feas_sorted = sorted([r for r in self.coarse_results if r.feasible], key=lambda r: r.objective)
        infeas_sorted = sorted(
            [r for r in self.coarse_results if not r.feasible],
            key=lambda r: (sum(min(0.0, m) for m in r.constraint_margins.values()), -r.objective),
            reverse=True,
        )

        for r in pareto_c + feas_sorted + infeas_sorted:
            if len(selected) >= n_promote:
                break
            u = np.array(r.u_vector, dtype=float)
            if all(float(np.linalg.norm(u - s)) > 0.08 for s in selected):
                selected.append(u)

        return selected[:n_promote]

    @staticmethod
    def _best_result(results: Sequence[SimulationResult]) -> SimulationResult:
        feas = [r for r in results if r.feasible]
        if feas:
            return min(feas, key=lambda r: r.objective)
        return max(
            results,
            key=lambda r: (sum(min(0.0, m) for m in r.constraint_margins.values()), -r.objective),
        )

    def _record_step(self, stage: str, iteration: int, elapsed_s: float) -> None:
        best_c = self._best_result(self.coarse_results) if self.coarse_results else None
        best_f = self._best_result(self.fine_results) if self.fine_results else None
        self.convergence_history.append({
            "stage": stage,
            "iteration": int(iteration),
            "elapsed_wall_s": float(elapsed_s),
            "n_coarse": len(self.coarse_results),
            "n_fine": len(self.fine_results),
            "best_coarse_objective": float(best_c.objective) if best_c else None,
            "best_coarse_feasible": bool(best_c.feasible) if best_c else False,
            "best_fine_objective": float(best_f.objective) if best_f else None,
            "best_fine_feasible": bool(best_f.feasible) if best_f else False,
            "rho_objective": float(self.obj_mfgp.rho),
            "rho_aset": float(self.aset_mfgp.rho),
        })

    def run(self) -> MFOptimizationSummary:
        """Execute Stage 1 (Coarse LHS + BO) and Stage 2 (Fine Promotion + Co-Kriging BO)."""
        opt_cfg = self.manifest.optimizer_config
        n_init_coarse = int(opt_cfg.get("n_init_coarse", 8))
        n_bo_coarse_rounds = int(opt_cfg.get("n_bo_coarse_rounds", 3))
        batch_coarse = int(opt_cfg.get("batch_size_coarse", 3))
        n_promote_fine = int(opt_cfg.get("n_promote_fine", 3))
        n_bo_fine_rounds = int(opt_cfg.get("n_bo_fine_rounds", 2))
        batch_fine = int(opt_cfg.get("batch_size_fine", 1))
        use_pareto = bool(opt_cfg.get("pareto_acquisition", True))

        t_campaign_start = time.perf_counter()

        # --- STAGE 1: Coarse Mesh (2*dx) Latin Hypercube + Active BO ---
        t_s1 = time.perf_counter()
        lhs = qmc.LatinHypercube(d=self.manifest.dim, scramble=True, seed=self.seed)
        u_init = lhs.random(n=n_init_coarse)
        init_res = self.runner.evaluate_batch(u_init, fidelity_name="coarse", tag="s1_lhs")
        self.coarse_results.extend(init_res)
        self._fit_all_surrogates()
        self._record_step("stage1_lhs", 0, time.perf_counter() - t_campaign_start)

        for r_idx in range(1, n_bo_coarse_rounds + 1):
            existing_c = np.array([r.u_vector for r in self.coarse_results], dtype=float)
            u_next = self._propose_candidates(
                n_batch=batch_coarse,
                target_fidelity="coarse",
                existing_u=existing_c,
                use_pareto_scalarization=use_pareto,
            )
            batch_res = self.runner.evaluate_batch(u_next, fidelity_name="coarse", tag=f"s1_bo{r_idx}")
            self.coarse_results.extend(batch_res)
            self._fit_all_surrogates()
            self._record_step("stage1_bo", r_idx, time.perf_counter() - t_campaign_start)

        stage1_wall_s = time.perf_counter() - t_s1

        # --- STAGE 2: Fine AHJ-Resolution (dx) Promotion + Discrepancy Co-Kriging BO ---
        t_s2 = time.perf_counter()
        u_promoted = self._select_stage2_promotions(n_promote=n_promote_fine)
        prom_res = self.runner.evaluate_batch(u_promoted, fidelity_name="fine", tag="s2_prom")
        self.fine_results.extend(prom_res)
        self._fit_all_surrogates()
        self._record_step("stage2_promote", 0, time.perf_counter() - t_campaign_start)

        for r_idx in range(1, n_bo_fine_rounds + 1):
            existing_f = np.array([r.u_vector for r in self.fine_results], dtype=float)
            u_fine_next = self._propose_candidates(
                n_batch=batch_fine,
                target_fidelity="fine",
                existing_u=existing_f,
                use_pareto_scalarization=False,
            )
            fine_batch_res = self.runner.evaluate_batch(
                u_fine_next, fidelity_name="fine", tag=f"s2_bo{r_idx}"
            )
            self.fine_results.extend(fine_batch_res)
            self._fit_all_surrogates()
            self._record_step("stage2_bo", r_idx, time.perf_counter() - t_campaign_start)

        stage2_wall_s = time.perf_counter() - t_s2
        total_wall_s = time.perf_counter() - t_campaign_start

        # Variance-based Sobol Sensitivity Indices on trained Multi-Fidelity GP
        aset_target_label = (
            "ASET_margin_s"
            if self.manifest.study_type == "fpe_smoke_control"
            else "neg_calibration_loss"
        )
        sobol_aset = compute_sobol_indices(
            surrogate_mean_fn=lambda X: self.aset_mfgp.predict_fine(X, return_std=False)[0],
            param_names=self.manifest.param_names,
            target_name=aset_target_label,
            m_pow2=12,
            seed=self.seed + 500,
        )
        sobol_obj = compute_sobol_indices(
            surrogate_mean_fn=lambda X: self.obj_mfgp.predict_fine(X, return_std=False)[0],
            param_names=self.manifest.param_names,
            target_name="primary_objective",
            m_pow2=12,
            seed=self.seed + 600,
        )

        best_fine = self._best_result(self.fine_results)
        best_coarse = self._best_result(self.coarse_results)

        if self.manifest.study_type == "fpe_smoke_control":
            pareto_keys = ("fan_capacity_cost_index", "neg_aset_safety_margin_s")
        else:
            pareto_keys = ("tga_mass_rmse", "gasif_tback_nrmse")

        pareto_fine = extract_pareto_front(self.fine_results, obj_keys=pareto_keys, feasible_only=True)
        pareto_all = extract_pareto_front(
            self.fine_results + self.coarse_results, obj_keys=pareto_keys, feasible_only=True
        )

        all_runs = self.coarse_results + self.fine_results
        total_cpu_s = float(sum(r.fds_cpu_time_s for r in all_runs))
        mean_c_wall = float(np.mean([r.wall_time_s for r in self.coarse_results]))
        mean_f_wall = float(np.mean([r.wall_time_s for r in self.fine_results]))
        per_run_speedup = mean_f_wall / max(mean_c_wall, 1e-6)

        return MFOptimizationSummary(
            study_name=self.manifest.study_name,
            coarse_results=self.coarse_results,
            fine_results=self.fine_results,
            best_fine_result=best_fine,
            best_coarse_result=best_coarse,
            pareto_fine=pareto_fine,
            pareto_all=pareto_all,
            learned_rho_objective=float(self.obj_mfgp.rho),
            learned_mu_delta_objective=float(self.obj_mfgp.mu_d * self.obj_mfgp.y_scale_std),
            learned_rho_aset=float(self.aset_mfgp.rho),
            learned_mu_delta_aset=float(self.aset_mfgp.mu_d * self.aset_mfgp.y_scale_std),
            sobol_aset_margin=sobol_aset,
            sobol_objective=sobol_obj,
            stage1_wall_time_s=float(stage1_wall_s),
            stage2_wall_time_s=float(stage2_wall_s),
            total_wall_time_s=float(total_wall_s),
            total_fds_cpu_time_s=total_cpu_s,
            mean_coarse_run_wall_s=mean_c_wall,
            mean_fine_run_wall_s=mean_f_wall,
            coarse_to_fine_per_run_speedup=float(per_run_speedup),
            convergence_history=self.convergence_history,
        )
