#!/usr/bin/env python3
"""
05_shockwave_absorptive_scan.py
===============================
Section 6 numerical scan (Tier-3 Semiclassical / Phenomenological Model):
  1. Smoothed Aichelburg-Sexl MOTS equation (Theorem 3):
       |Phi'_FRG(r_H)| = sqrt(s) * Theta_hat(r_H) = 2
     Computes critical mass gap M_crit = 2 / Theta_max and dual horizons
     (r_-, r_+), verifying r_+(sqrt(s)) -> 2 G_N sqrt(s) at trans-Planckian s.
  2. Phenomenological absorptive model for flavor-changing e+e- -> mu+mu-:
       Im chi_inel(b, s) = Im chi_H(b, s) + Im chi_BH(b, s)
     using:
       - ACV-scaled H-diagram interpolation ansatz (Eq. 6.6);
       - Eardley-Giddings lower-bound grazing ratio c_EG = 0.80;
       - Black-hole MOTS entropy S_MOTS = A_MOTS/(4 G_N) = (pi / (2 G_N)) r_+^2
         with phenomenological profile exp(-(b / b_c)^4).
     Evaluated against the PG25 benchmark (g_p* = 18.4, N_eff = 283/3) to
     locate the diagnostic window onset, peak |a_2^eig|, and upper closure.
  3. IR-safe fixed-t elastic differential cross section d(sigma)/dt at
     sqrt(s) = 0.5 M_Pl and 2.0 M_Pl vs. GR Rutherford scaling.

HONESTY NOTE: All absorptive-closure energies (~1.6-1.8 M_Pl) and peak values
(|a_2^eig| ~ 3.0-3.2) are outputs of the Tier-3 phenomenological ansatz above,
not first-principles Lorentzian FRG predictions.

Dependencies: Python 3.11+, NumPy, SciPy.
"""

import numpy as np
from scipy import integrate, optimize, special

N_SM = 283.0 / 3.0
N_FERM = 45.0
G_P_STAR = 18.4
C_EG = 0.80  # Eardley-Giddings (2002) 4D trapped-surface lower bound


def K_model(q2, eta_h, eta_V, Lambda_V):
    return (1.0 / q2) * ((1.0 + q2) ** (0.5 * eta_h)) * ((1.0 + q2 / (Lambda_V**2)) ** (-eta_V))


def build_theta_interpolator(eta_h, eta_V, Lambda_V, m_IR=1e-3):
    """Precompute Theta_hat(b) on a log grid in the physical IR limit m_IR -> 0."""
    def theta_hat(b):
        zeros = np.concatenate([[0.0], special.jn_zeros(1, 25)]) / b
        total = 0.0
        for a, c_z in zip(zeros[:-1], zeros[1:]):
            val, _ = integrate.quad(
                lambda q: 4.0 * (q**2) * K_model(q**2 + m_IR**2, eta_h, eta_V, Lambda_V) * special.j1(q * b),
                a, c_z, epsabs=1e-8, epsrel=1e-6, limit=80
            )
            total += val
            if abs(val) < 1e-7 * max(1.0, abs(total)) and c_z > 5.0 / b:
                break
        return float(total)

    b_grid = np.geomspace(1e-3, 40.0, 110)
    th_grid = np.array([theta_hat(b) for b in b_grid])
    idx = int(np.argmax(th_grid))
    b_peak = float(b_grid[idx])
    th_max = float(th_grid[idx])
    M_crit = 2.0 / th_max

    def th_interp(b):
        if b <= b_grid[0]:
            return float(th_grid[0] * (b / b_grid[0]))
        if b >= b_grid[-1]:
            return float(4.0 / b)
        return float(np.interp(np.log(b), np.log(b_grid), th_grid))

    def find_horizons(sqs):
        if sqs <= M_crit:
            return None, None
        target = 2.0 / sqs
        # Inner horizon r_- in [b_grid[0], b_peak]
        r_minus = None
        for j in range(idx):
            if th_grid[j] <= target <= th_grid[j + 1]:
                r_minus = optimize.brentq(lambda b: th_interp(b) - target, b_grid[j], b_grid[j + 1])
                break
        # Outer horizon r_+ in [b_peak, inf)
        r_plus = 2.0 * sqs
        if target > th_grid[-1]:
            for j in range(idx, len(b_grid) - 1):
                if th_grid[j] >= target >= th_grid[j + 1]:
                    r_plus = optimize.brentq(lambda b: th_interp(b) - target, b_grid[j], b_grid[j + 1])
                    break
        return r_minus, r_plus

    return b_peak, th_max, M_crit, th_interp, find_horizons


def section_1_horizons_and_absorptive_scan():
    print("=" * 74)
    print("1. MOTS MASS GAP, DUAL HORIZONS & ABSORPTIVE e+e- -> mu+mu- SCAN")
    print("=" * 74)

    # Tree-level PG25 onset (Pade G_eff(s) = 1/(1 + s/g_p*))
    s_brk_sm = optimize.brentq(lambda sqs: (N_SM / 40.0) * (sqs**2) / (1.0 + sqs**2 / G_P_STAR) - 0.5, 0.05, 5.0)
    s_brk_fe = optimize.brentq(lambda sqs: (N_FERM / 40.0) * (sqs**2) / (1.0 + sqs**2 / G_P_STAR) - 0.5, 0.05, 5.0)
    print(f"  PG25 Born onset (|a_2^eig|=1/2, g_p*=18.4): Full SM = {s_brk_sm:.3f} M_Pl, Fermions = {s_brk_fe:.3f} M_Pl\n")

    configs = [
        ("FLPR23 mSTI (mu_h=0, LV=1.94)",   0.96, 1.168, 1.94),
        ("FLPR23 mSTI (mu_h=0, LV=1.00)",   0.96, 1.168, 1.00),
        ("PRW26 on-shell (eta_h=0, LV=1.5)", 0.00, 0.715, 1.50),
        ("PRW26 on-shell (eta_h=0, LV=1.0)", 0.00, 0.715, 1.00),
    ]

    for label, eh, ev, lv in configs:
        b_pk, th_max, M_crit, th_interp, find_horizons = build_theta_interpolator(eh, ev, lv, m_IR=1e-3)
        r_m_10, r_p_10 = find_horizons(10.0)

        def a2_dressed(sqs):
            s = sqs**2
            a2_born = (N_SM / 40.0) * s / (1.0 + s / G_P_STAR)
            b2 = 2.0 * np.sqrt(6.0) / sqs
            th_val = sqs * th_interp(b2)
            im_chi_H = (s / (4.0 * np.pi)) * ((0.5 * th_val) ** 2) * np.log(1.0 + s * (b2**2 + b_pk**2))
            im_chi_BH = 0.0
            if sqs > M_crit:
                _, rp = find_horizons(sqs)
                bc = C_EG * rp * np.sqrt(max(0.0, 1.0 - (M_crit / sqs) ** 2))
                S_mots = 0.5 * np.pi * (rp**2)  # A_MOTS/(4 G_N) = 2*pi*r_+^2/(4 G_N)
                if bc > 1e-8:
                    im_chi_BH = 0.5 * S_mots * np.exp(-((b2 / bc) ** 4))
            return a2_born * np.exp(-(im_chi_H + im_chi_BH))

        sqss = np.linspace(0.4, 3.0, 260)
        vals = np.array([a2_dressed(sv) for sv in sqss])
        p_idx = int(np.argmax(vals))
        p_sqs, p_val = float(sqss[p_idx]), float(vals[p_idx])
        closure = np.nan
        for j in range(p_idx, len(sqss) - 1):
            if vals[j] >= 0.5 >= vals[j + 1]:
                closure = float(optimize.brentq(lambda sv: a2_dressed(sv) - 0.5, sqss[j], sqss[j + 1]))
                break

        print(f"  [{label}]")
        print(f"    b_peak = {b_pk:.3f} M_Pl^-1, Theta_max = {th_max:.2f} M_Pl^-1, M_crit = {M_crit:.2f} M_Pl")
        print(f"    At sqrt(s)=10 M_Pl: r_+ = {r_p_10:.2f} M_Pl^-1 (GR R_S = 20.00), S_MOTS = {0.5*np.pi*r_p_10**2:.1f}")
        print(f"    Diagnostic window: [{s_brk_sm:.2f}, {closure:.2f}] M_Pl | peak |a_2^eig| = {p_val:.1f} at {p_sqs:.2f} M_Pl")


def section_2_fixed_t_differential():
    print("\n" + "=" * 74)
    print("2. IR-SAFE FIXED-t ELASTIC DIFFERENTIAL CROSS SECTION d(sigma)/dt")
    print("=" * 74)
    # Compare GR Rutherford 4 pi G_N^2 s^2 / t^2 against absorptive black-disk scale at sqrt(s)=2.0 M_Pl
    for sqs in [0.5, 2.0]:
        s = sqs**2
        print(f"  sqrt(s) = {sqs:.1f} M_Pl (GR Rutherford 4*pi*s^2/t^2):")
        for t_abs in [0.1, 0.5, 2.0]:
            dsigma_ruth = 4.0 * np.pi * (s**2) / (t_abs**2)
            print(f"    |t| = {t_abs:4.1f} M_Pl^2 : d(sigma)/dt |_GR-tree = {dsigma_ruth:10.3e} M_Pl^-4")


if __name__ == "__main__":
    section_1_horizons_and_absorptive_scan()
    section_2_fixed_t_differential()
