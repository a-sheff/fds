#!/usr/bin/env python3
"""Fit global one-step autoignition parameters (A_AI, E_AI, n_T) for FDS EXTINCTION 3.

Fits the Arrhenius rate inverse of the 0D constant-volume autoignition delay across
950-1600 K:

    tau_ign(T) = 1 / k_AI(T)
    k_AI(T)    = A_AI * T**n_T * [O2] * exp(-E_AI / (R0 * T))

where [O2] = rho * Y_O2 / MW_O2 is in kmol/m^3, R0 = 8314.472 J/(kmol*K),
E_AI is in J/kmol, and A_AI is in m^3/(kmol*s*K**n_T).

Supports three input modes:
  1. Optional Cantera 0D reactor sweep (--mech <file.yaml> --fuel CH4) when Cantera is available.
  2. User-supplied ignition-delay CSV table (--csv <path>) with columns: T_K,tau_ign_s[,O2_kmol_m3].
  3. Built-in reference stoichiometric-air ignition-delay tables (--fuel <NAME> or --all).

Outputs ready-to-use FDS &COMB namelist parameters and fit diagnostics.
"""

import argparse
import csv
import math
import sys

R0 = 8314.472  # J/(kmol*K), matching FDS Source/cons.f90
P_REF = 101325.0  # Pa
X_O2_AIR = 0.21

# Representative 0D constant-volume stoichiometric-air ignition delays (s) at 1 atm, 950-1600 K.
# Values reflect standard shock-tube / detailed-mechanism (GRI-Mech 3.0 / San Diego / Konnov)
# scaling across the high-temperature ignition crossover window.
REFERENCE_TABLES = {
    "METHANE": (
        # (T_K, tau_ign_s)  -- Spadaccini & Colket / GRI-Mech 3.0 stoichiometric CH4/air, 1 atm
        (950.0, 5.2),
        (1000.0, 2.0),
        (1100.0, 0.31),
        (1200.0, 0.056),
        (1300.0, 0.015),
        (1400.0, 0.0044),
        (1500.0, 0.0016),
        (1600.0, 0.00064),
    ),
    "PROPANE": (
        # Stoichiometric C3H8/air, 1 atm
        (950.0, 0.85),
        (1000.0, 0.33),
        (1100.0, 0.062),
        (1200.0, 0.015),
        (1300.0, 0.0046),
        (1400.0, 0.0016),
        (1500.0, 0.00064),
        (1600.0, 0.00029),
    ),
    "N-HEPTANE": (
        # High-T branch stoichiometric C7H16/air, 1 atm
        (950.0, 0.36),
        (1000.0, 0.16),
        (1100.0, 0.036),
        (1200.0, 0.010),
        (1300.0, 0.0033),
        (1400.0, 0.0012),
        (1500.0, 0.00050),
        (1600.0, 0.00023),
    ),
    "ETHYLENE": (
        # Stoichiometric C2H4/air, 1 atm
        (950.0, 0.18),
        (1000.0, 0.075),
        (1100.0, 0.016),
        (1200.0, 0.0043),
        (1300.0, 0.0014),
        (1400.0, 0.00052),
        (1500.0, 0.00022),
        (1600.0, 0.00010),
    ),
    "ETHANOL": (
        # Stoichiometric C2H5OH/air, 1 atm
        (950.0, 0.60),
        (1000.0, 0.24),
        (1100.0, 0.048),
        (1200.0, 0.012),
        (1300.0, 0.0037),
        (1400.0, 0.0013),
        (1500.0, 0.00053),
        (1600.0, 0.00024),
    ),
    "HYDROGEN": (
        # Above second explosion limit, stoichiometric H2/air, 1 atm
        (950.0, 0.0040),
        (1000.0, 0.0018),
        (1100.0, 0.00048),
        (1200.0, 0.00017),
        (1300.0, 0.000075),
        (1400.0, 0.000038),
        (1500.0, 0.000022),
        (1600.0, 0.000014),
    ),
}

# Approximate stoichiometric O2 mole fraction in fuel/air mixture (fuel + nu*O2 + 3.76*nu*N2)
STOICH_X_O2 = {
    "METHANE": 2.0 / 10.52,
    "PROPANE": 5.0 / 24.80,
    "N-HEPTANE": 11.0 / 53.36,
    "ETHYLENE": 3.0 / 15.28,
    "ETHANOL": 3.0 / 15.28,
    "HYDROGEN": 0.5 / 3.38,
}


def o2_conc_kmol_m3(temp_k, pressure_pa=P_REF, x_o2=X_O2_AIR):
    """Ideal-gas molar concentration of O2 in kmol/m^3."""
    return (pressure_pa * x_o2) / (R0 * temp_k)


def solve_linear_system(mat, rhs):
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(rhs)
    aug = [list(mat[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1.0e-30:
            raise ValueError("Singular normal equations matrix in autoignition fit.")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def fit_arrhenius(temps, taus, o2_concs, fit_n_t=False):
    """Fit ln(1/(tau*[O2])) = ln(A_AI) + n_T*ln(T) - E_AI/(R0*T) by least squares."""
    if len(temps) < (3 if fit_n_t else 2):
        raise ValueError("Insufficient data points for Arrhenius fit.")

    y_vals = [math.log(1.0 / (tau * c_o2)) for tau, c_o2 in zip(taus, o2_concs)]
    if fit_n_t:
        design = [[1.0, math.log(t), -1.0 / (R0 * t)] for t in temps]
    else:
        design = [[1.0, -1.0 / (R0 * t)] for t in temps]

    m = len(design[0])
    xtx = [[0.0] * m for _ in range(m)]
    xty = [0.0] * m
    for row, y in zip(design, y_vals):
        for i in range(m):
            xty[i] += row[i] * y
            for j in range(m):
                xtx[i][j] += row[i] * row[j]

    beta = solve_linear_system(xtx, xty)
    if fit_n_t:
        ln_a, n_t, e_ai = beta
    else:
        ln_a, e_ai = beta
        n_t = 0.0
    a_ai = math.exp(ln_a)

    y_mean = sum(y_vals) / len(y_vals)
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    ss_res = 0.0
    max_rel_err = 0.0
    for t, tau, c_o2, y in zip(temps, taus, o2_concs, y_vals):
        k_pred = a_ai * (t ** n_t) * c_o2 * math.exp(-e_ai / (R0 * t))
        tau_pred = 1.0 / k_pred
        y_pred = math.log(k_pred / c_o2)
        ss_res += (y - y_pred) ** 2
        rel_err = abs(tau_pred - tau) / tau
        if rel_err > max_rel_err:
            max_rel_err = rel_err

    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return a_ai, e_ai, n_t, r2, max_rel_err


def load_csv_table(csv_path, pressure_pa, x_o2):
    """Read T_K, tau_ign_s, and optional O2_kmol_m3 columns from a CSV file."""
    temps, taus, o2_concs = [], [], []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row["T_K"])
            tau = float(row["tau_ign_s"])
            if "O2_kmol_m3" in row and row["O2_kmol_m3"].strip():
                c_o2 = float(row["O2_kmol_m3"])
            else:
                c_o2 = o2_conc_kmol_m3(t, pressure_pa, x_o2)
            temps.append(t)
            taus.append(tau)
            o2_concs.append(c_o2)
    return temps, taus, o2_concs


def run_cantera_sweep(mech_path, fuel_species, pressure_pa, phi, t_min, t_max, n_pts):
    """Compute 0D constant-volume autoignition delays using Cantera (optional dependency)."""
    try:
        import cantera as ct
    except ImportError:
        return None

    gas = ct.Solution(mech_path)
    temps, taus, o2_concs = [], [], []
    for idx in range(n_pts):
        t0 = t_min + (t_max - t_min) * idx / max(n_pts - 1, 1)
        gas.TP = t0, pressure_pa
        gas.set_equivalence_ratio(phi, fuel_species, "O2:1.0, N2:3.76")
        idx_o2 = gas.species_index("O2")
        c_o2 = gas.concentrations[idx_o2]  # kmol/m^3 in Cantera
        reactor = ct.IdealGasReactor(gas)
        sim = ct.ReactorNet([reactor])
        t_cur = 0.0
        t_end = 10.0
        t_ign = None
        while t_cur < t_end:
            t_cur = sim.step()
            if reactor.T >= t0 + 400.0:
                t_ign = t_cur
                break
        if t_ign is not None and t_ign > 0.0:
            temps.append(t0)
            taus.append(t_ign)
            o2_concs.append(c_o2)
    return temps, taus, o2_concs


def format_result(label, a_ai, e_ai, n_t, r2, max_rel_err):
    lines = [
        f"[{label}] R^2 = {r2:.5f}, max_rel_tau_err = {100.0 * max_rel_err:.1f}%",
        f"  A_AI = {a_ai:.4E} m^3/(kmol*s*K**n_T)",
        f"  E_AI = {e_ai:.4E} J/kmol (E_AI/R0 = {e_ai / R0:.1f} K)",
        f"  n_T  = {n_t:.4f}",
        f"  &COMB EXTINCTION_MODEL='EXTINCTION 3', AUTOIGNITION_A={a_ai:.4E}, "
        f"AUTOIGNITION_E={e_ai:.4E}, AUTOIGNITION_N_T={n_t:.4f} /",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fuel", default="METHANE", help="Fuel name for reference table or Cantera species.")
    parser.add_argument("--all", action="store_true", help="Fit all built-in reference fuel tables.")
    parser.add_argument("--csv", help="Path to CSV table with T_K,tau_ign_s[,O2_kmol_m3].")
    parser.add_argument("--mech", help="Optional Cantera mechanism (.yaml/.cti) for 0D reactor sweep.")
    parser.add_argument("--pressure", type=float, default=P_REF, help="Pressure in Pa (default: 101325).")
    parser.add_argument("--phi", type=float, default=1.0, help="Equivalence ratio for Cantera sweep.")
    parser.add_argument("--t-min", type=float, default=950.0, help="Minimum temperature in K.")
    parser.add_argument("--t-max", type=float, default=1600.0, help="Maximum temperature in K.")
    parser.add_argument("--n-pts", type=int, default=8, help="Number of temperature points for Cantera sweep.")
    parser.add_argument("--fit-nt", action="store_true", help="Fit temperature exponent n_T as a free parameter.")
    args = parser.parse_args()

    if args.csv:
        temps, taus, o2_concs = load_csv_table(args.csv, args.pressure, X_O2_AIR)
        fit = fit_arrhenius(temps, taus, o2_concs, fit_n_t=args.fit_nt)
        print(format_result(f"CSV:{args.csv}", *fit))
        return 0

    if args.mech:
        result = run_cantera_sweep(args.mech, args.fuel, args.pressure, args.phi, args.t_min, args.t_max, args.n_pts)
        if result is not None:
            temps, taus, o2_concs = result
            fit = fit_arrhenius(temps, taus, o2_concs, fit_n_t=args.fit_nt)
            print(format_result(f"CANTERA:{args.fuel}", *fit))
            return 0
        print("Note: Cantera is not installed; falling back to built-in Arrhenius ignition-delay table.", file=sys.stderr)

    fuels = list(REFERENCE_TABLES.keys()) if args.all else [args.fuel.upper()]
    for fuel in fuels:
        if fuel not in REFERENCE_TABLES:
            raise SystemExit(f"Unknown fuel '{fuel}'. Available: {', '.join(REFERENCE_TABLES.keys())}")
        rows = REFERENCE_TABLES[fuel]
        x_o2 = STOICH_X_O2[fuel]
        temps = [r[0] for r in rows]
        taus = [r[1] for r in rows]
        o2_concs = [o2_conc_kmol_m3(t, args.pressure, x_o2) for t in temps]
        fit = fit_arrhenius(temps, taus, o2_concs, fit_n_t=args.fit_nt)
        print(format_result(fuel, *fit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
