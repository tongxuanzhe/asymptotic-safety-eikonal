#!/usr/bin/env python3
"""
01_symbolic_amplitudes.py
=========================
Symbolic 4D Minkowski tensor contractions, canonical partial-wave normalizations,
Standard Model rank-one J=2 multi-channel eigenvalue (N_eff = 283/3),
exact Lommel-Bessel projection kernels I_0(z), I_2(z), I_4(z),
and crossing-symmetric Born partial-wave IR-regulator scan.

Dependencies: Python 3.11+, SymPy, NumPy, SciPy.
"""

import numpy as np
import sympy as sp
from scipy import integrate, optimize, special


def section_1_symbolic_contractions():
    print("=" * 72)
    print("1. SYMBOLIC 4D MINKOWSKI CONTRACTIONS & CANONICAL PARTIAL WAVES")
    print("=" * 72)

    E, th, G, s, x = sp.symbols("E th G s x", positive=True)
    eta = sp.diag(1, -1, -1, -1)

    # Center-of-mass massless 4-momenta: p1 + p2 -> p3 + p4, s = 4 E^2
    p1 = sp.Matrix([E, 0, 0, E])
    p2 = sp.Matrix([E, 0, 0, -E])
    p3 = sp.Matrix([E, E * sp.sin(th), 0, E * sp.cos(th)])
    p4 = sp.Matrix([E, -E * sp.sin(th), 0, -E * sp.cos(th)])

    def mdot(a, b):
        return (a.T * eta * b)[0, 0]

    def V_scalar(a, b):
        # Lower-index vertex V_{mu nu}(a, b) = a_mu b_nu + a_nu b_mu - eta_{mu nu} (a.b)
        al = eta * a
        bl = eta * b
        return al * bl.T + bl * al.T - eta * mdot(a, b)

    def de_donder_contract(T_A, T_B):
        # T_A_{mu nu} P^{mu nu, rho sigma} T_B_{rho sigma}
        # = T_A_{mu nu} T_B^{mu nu} - (1/2) Tr(T_A) Tr(T_B)
        T_B_up = eta * T_B * eta
        trA = sp.trace(eta * T_A)
        trB = sp.trace(eta * T_B)
        return sp.simplify(
            sum(T_A[i, j] * T_B_up[i, j] for i in range(4) for j in range(4))
            - sp.Rational(1, 2) * trA * trB
        )

    # 1a. Massless real scalars (s-channel)
    V12 = V_scalar(p1, p2)
    V34 = V_scalar(p3, p4)
    c_scalar = sp.trigsimp(de_donder_contract(V12, V34))
    # Verify c_scalar == -t*u where t = -2 E^2 (1 - cos th), u = -2 E^2 (1 + cos th)
    t_expr = -2 * E**2 * (1 - sp.cos(th))
    u_expr = -2 * E**2 * (1 + sp.cos(th))
    assert sp.simplify(c_scalar - (-t_expr * u_expr)) == 0
    print(f"Scalar V(p1,p2):P:V(p3,p4) = {c_scalar}  [verified == -t*u]")

    # With M = -(kappa^2 / (4 s)) * (V12 : P : V34), kappa^2 = 32 pi G:
    # M_s = +(8 pi G / s) * t*u = 2 pi G s (1 - x^2)
    Ms_scalar = 2 * sp.pi * G * s * (1 - x**2)
    P0 = sp.Integer(1)
    P2 = sp.Rational(1, 2) * (3 * x**2 - 1)
    P4 = sp.Rational(1, 8) * (35 * x**4 - 30 * x**2 + 3)

    for S_fac, label in [(2, "identical (S=2)"), (1, "distinguishable (S=1)")]:
        a0 = sp.integrate(P0 * Ms_scalar, (x, -1, 1)) / (32 * sp.pi * S_fac)
        a2 = sp.integrate(P2 * Ms_scalar, (x, -1, 1)) / (32 * sp.pi * S_fac)
        a4 = sp.integrate(P4 * Ms_scalar, (x, -1, 1)) / (32 * sp.pi * S_fac)
        print(f"  Scalar {label:22s}: a_0 = {a0},  a_2 = {a2},  a_4 = {a4}")

    # 1b. Massless Weyl & Dirac fermions (s-channel, pure J=2)
    # Using Wigner d-functions d^2_{1,1}(x) = (1+x)(2x-1)/2, d^2_{1,-1}(x) = (1-x)(2x+1)/2
    # In the consistent Feynman-rule sign M = -(kappa^2/(4s)) T_A:P:T_B,
    # the diagonal J=2 helicity amplitudes are negative for s > 0 (above the massless pole):
    # M(f_L fbar_R -> f'_L fbar'_R) = -2 pi G s d^2_{1,1}(x)
    d2_11 = sp.Rational(1, 2) * (1 + x) * (2 * x - 1)
    d2_1m1 = sp.Rational(1, 2) * (1 - x) * (2 * x + 1)
    norm_11 = sp.integrate(d2_11**2, (x, -1, 1))
    norm_1m1 = sp.integrate(d2_1m1**2, (x, -1, 1))
    assert norm_11 == sp.Rational(2, 5) and norm_1m1 == sp.Rational(2, 5)

    M_weyl = -2 * sp.pi * G * s * d2_11
    a2_weyl = sp.integrate(d2_11 * M_weyl, (x, -1, 1)) / (32 * sp.pi * 1)
    # Total unpolarized e+e- -> mu+mu- cross section:
    # Average over 4 initial spins, sum over 4 final helicities (LR->LR, LR->RL, RL->LR, RL->RL)
    dsigma_dx = (1 / (32 * sp.pi * s)) * (
        sp.Rational(1, 4) * 2 * ((2 * sp.pi * G * s * d2_11) ** 2 + (2 * sp.pi * G * s * d2_1m1) ** 2)
    )
    sigma_ee_mumu = sp.integrate(dsigma_dx, (x, -1, 1))
    print(f"  Weyl fermion (S=1, 1 hel)     : a_2 = {a2_weyl}  (|a_2| = {abs(a2_weyl)})")
    print(f"  Dirac fermion (2 Weyl ch.)    : |a_2^Dirac| = {2 * abs(a2_weyl)}")
    print(f"  sigma_GR(e+e- -> mu+mu-)      : {sigma_ee_mumu}  [verified == pi G^2 s / 20]")
    assert sp.simplify(sigma_ee_mumu - sp.pi * G**2 * s / 20) == 0

    # 1c. Massless spin-1 gauge bosons (explicit circular polarization contraction)
    # Polarization vectors in CM frame for p1 (along +z) and p2 (along -z):
    # eps_+(p1) = (0, 1, +i, 0)/sqrt(2), eps_-(p2) = (0, 1, +i, 0)/sqrt(2) (since p2 is along -z)
    # For p3 (angle th in xz-plane): eps_+(p3) = (0, cos th, +i, -sin th)/sqrt(2)
    # Maxwell stress-energy tensor amplitude for (p1,eps1) + (p2,eps2) -> graviton:
    # F_{mu nu}(p, eps) = i (p_mu eps_nu - p_nu eps_mu)
    def T_maxwell(pa, ea, pb, eb):
        # T_{mu nu} = F1_{mu alpha} F2_nu^{alpha} + (1 <-> 2) - (1/2) eta_{mu nu} F1_{ab} F2^{ab}
        pa_l, ea_l = eta * pa, eta * ea
        pb_l, eb_l = eta * pb, eta * eb
        F1 = pa_l * ea_l.T - ea_l * pa_l.T
        F2 = pb_l * eb_l.T - eb_l * pb_l.T
        F1_up = eta * F1 * eta
        F2_up = eta * F2 * eta
        F12_trace = sum(F1[a, b] * F2_up[a, b] for a in range(4) for b in range(4))
        T = sp.zeros(4, 4)
        for mu in range(4):
            for nu in range(4):
                term1 = sum(F1[mu, a] * (eta * F2)[a, nu] for a in range(4))
                term2 = sum(F2[mu, a] * (eta * F1)[a, nu] for a in range(4))
                # Wait: F1_{mu alpha} F2_{nu}^{alpha} = sum_a F1[mu, a] * (F2 * eta)[nu, a]
                t1 = sum(F1[mu, a] * F2[nu, b] * eta[a, b] for a in range(4) for b in range(4))
                t2 = sum(F2[mu, a] * F1[nu, b] * eta[a, b] for a in range(4) for b in range(4))
                T[mu, nu] = -(t1 + t2) + sp.Rational(1, 2) * eta[mu, nu] * F12_trace
        return sp.simplify(T)

    inv_rt2 = 1 / sp.sqrt(2)
    ep1 = sp.Matrix([0, 1, sp.I, 0]) * inv_rt2
    em2 = sp.Matrix([0, 1, sp.I, 0]) * inv_rt2  # helicity -1 along -z has same spatial vector as +1 along +z
    ep3_c = sp.Matrix([0, sp.cos(th), -sp.I, -sp.sin(th)]) * inv_rt2  # outgoing conjugate eps_+^*
    em4_c = sp.Matrix([0, sp.cos(th), -sp.I, -sp.sin(th)]) * inv_rt2  # outgoing conjugate eps_-^*

    TV_in = T_maxwell(p1, ep1, p2, em2)
    TV_out = T_maxwell(p3, ep3_c, p4, em4_c)
    c_vec = sp.trigsimp(de_donder_contract(TV_in, TV_out))
    d2_22_th = sp.Rational(1, 4) * (1 + sp.cos(th)) ** 2
    ratio_vec = sp.simplify(c_vec / (4 * E**4 * d2_22_th))
    # M = -(kappa^2 / (4 s)) * c_vec = -(8 pi G / (4 E^2)) * c_vec
    M_vec_th = sp.simplify(-(8 * sp.pi * G / (4 * E**2)) * c_vec)
    M_vec_expected = -8 * sp.pi * G * (4 * E**2) * d2_22_th
    # Check magnitude (phase convention of polarization vectors may give +/- sign, modulus is exact)
    assert sp.simplify(sp.Abs(M_vec_th) - sp.Abs(M_vec_expected)) == 0
    print(f"  Vector T_in:P:T_out / (s^2/4 d^2_22) = {ratio_vec}  [|M| = 8 pi G s d^2_22 verified]")

    d2_22 = sp.Rational(1, 4) * (1 + x) ** 2
    a2_vec_single = sp.integrate(d2_22 * (-8 * sp.pi * G * s * d2_22), (x, -1, 1)) / (32 * sp.pi * 2)
    print(f"  Spin-1 boson (S=2, 1 hel)     : a_2 = {a2_vec_single}")
    print(f"  Spin-1 boson (sum +- and -+)  : Tr_V(a_2) = {2 * a2_vec_single} = 4 * a_2^Weyl")

    # 1d. Rank-one multi-channel eigenvalue & SM fixed-point bounds
    print("\n--- Rank-One J=2 Multi-Channel Eigenvalue & Fixed-Point Bounds ---")
    N_S, N_W, N_V = 4, 45, 12
    # Rank-one vector v_i in canonical basis (A_{ij} = -(G s / 40) v_i v_j):
    # Each real scalar contributes v_S = 1/sqrt(3) -> v_S^2 = 1/3
    # Each Weyl helicity pair contributes v_W = 1 -> v_W^2 = 1
    # Each massless gauge boson has 2 helicity states (+- and -+), each with v_V = sqrt(2) -> 2 * 2 = 4
    w_S, w_W, w_V = sp.Rational(1, 3), sp.Integer(1), sp.Integer(4)
    N_eff_SM = w_S * N_S + w_W * N_W + w_V * N_V
    N_eff_ferm = w_W * N_W
    g_bound_SM = sp.Rational(20, 1) / N_eff_SM
    g_bound_ferm = sp.Rational(20, 1) / N_eff_ferm

    print(f"  Weights (w_S, w_W, w_V)  = ({w_S}, {w_W}, {w_V})")
    print(f"  N_eff (SM fermions only) = {N_eff_ferm}  =>  g_p^* <= {g_bound_ferm} = {float(g_bound_ferm):.6f}")
    print(f"  N_eff (Full SM matter)   = {N_eff_SM} = {float(N_eff_SM):.6f}  =>  g_p^* <= {g_bound_SM} = {float(g_bound_SM):.6f}")
    for gp_val, tag in [(18.4, "PG25 momentum avatar g_p*"), (2.15, "PG25 RG avatar g_k*")]:
        a2_sm = float(N_eff_SM) * gp_val / 40.0
        a2_fe = float(N_eff_ferm) * gp_val / 40.0
        print(f"  At {tag} = {gp_val:4.2f}: |a_2^eig|_UV = {a2_sm:6.2f} (SM, {a2_sm/0.5:5.1f}x bound), {a2_fe:5.2f} (Ferm, {a2_fe/0.5:4.1f}x bound)")


def section_2_lommel_projections():
    print("\n" + "=" * 72)
    print("2. EXACT LOMMEL-BESSEL PROJECTION KERNELS I_0(z), I_2(z), I_4(z)")
    print("=" * 72)

    z, u, x = sp.symbols("z u x", positive=True)
    J = sp.Function("J")

    def F_int(r, k):
        # Exact integration by parts for int_0^1 u^{k + 2r + 1} J_k(z u) du
        if r == 0:
            return J(k + 1, z) / z
        return J(k + 1, z) / z - (2 * r / z) * F_int(r - 1, k + 1)

    def compute_I(P_x):
        P_u = sp.expand(P_x.subs(x, 1 - 2 * u**2))
        poly = sp.Poly(P_u, u)
        res = 0
        for (deg,), coeff in poly.terms():
            res += 4 * coeff * F_int(deg // 2, 0)
        return sp.collect(sp.expand(res), [J(k, z) for k in range(1, 6)])

    P0 = sp.Integer(1)
    P2 = sp.Rational(1, 2) * (3 * x**2 - 1)
    P4 = sp.Rational(1, 8) * (35 * x**4 - 30 * x**2 + 3)

    I0 = compute_I(P0)
    I2 = compute_I(P2)
    I4 = compute_I(P4)
    print(f"  I_0(z) = {I0}")
    print(f"  I_2(z) = {I2}")
    print(f"  I_4(z) = {I4}")

    # Numerical check of I_4(z) against direct quadrature
    max_err = 0.0
    for zv in [0.5, 2.0, 10.0, 50.0]:
        num, _ = integrate.quad(
            lambda uu: 4 * uu * special.eval_legendre(4, 1 - 2 * uu**2) * special.j0(zv * uu),
            0, 1, epsabs=1e-13, epsrel=1e-13
        )
        ana = float(I4.subs({z: zv, **{J(k, z): special.jv(k, zv) for k in range(1, 6)}}))
        max_err = max(max_err, abs(num - ana))
    print(f"  I_4(z) max numerical error vs Gauss-Kronrod quadrature: {max_err:.2e}")


def section_3_crossing_mIR_scan():
    print("\n" + "=" * 72)
    print("3. CROSSING-SYMMETRIC BORN PARTIAL WAVES & m_IR SCAN (TABLE 4/5)")
    print("=" * 72)

    gp = 18.4

    def G_KL_spacelike(q2):
        # Evaluate causal G_KL(z) at z = -q2 < 0 (strictly real and positive)
        z = -q2
        return gp / (z + gp) - 2 * gp * z / (z + gp) ** 2 - 2 * (gp**2) * z / ((z + gp) ** 3) * np.log(q2 / gp)

    # 128-point Gauss-Legendre nodes on [-1, 1]
    xs, ws = np.polynomial.legendre.leggauss(128)
    P_vals = {J: special.eval_legendre(J, xs) for J in [0, 2, 4]}

    def aJ_crossing(sqs, J, m_IR):
        s = sqs**2
        t_abs = 0.5 * s * (1.0 - xs)
        u_abs = 0.5 * s * (1.0 + xs)
        # Note on Eq. (3.1) prefactor:
        # M_GR = 8 pi G (tu/s + su/t + st/u); with S = 2 for identical scalars,
        # a_J^id = 1/(32 pi * 2) * int_{-1}^1 P_J(x) M(s,x) dx = (1/8) * int_{-1}^1 P_J(x) [G*(tu/s + ...)] dx.
        integrand = (
            G_KL_spacelike(s) * (t_abs * u_abs / s)
            + G_KL_spacelike(t_abs + m_IR**2) * (s * u_abs / (t_abs + m_IR**2))
            + G_KL_spacelike(u_abs + m_IR**2) * (s * t_abs / (u_abs + m_IR**2))
        )
        return 0.125 * np.sum(ws * P_vals[J] * integrand)

    print(f"  {'m_IR/M_Pl':>10s} | {'sqrt(s_brk) J=0':>15s} | {'sqrt(s_brk) J=2':>15s} | {'sqrt(s_brk) J=4':>15s}")
    print("  " + "-" * 64)
    for m_IR in [0.001, 0.003, 0.01, 0.0316, 0.05, 0.10]:
        roots = []
        for J in [0, 2, 4]:
            r = optimize.brentq(lambda sqs: aJ_crossing(sqs, J, m_IR) - 0.5, 0.05, 3.0, xtol=1e-10)
            roots.append(r)
        print(f"  {m_IR:10.4f} | {roots[0]:15.4f} | {roots[1]:15.4f} | {roots[2]:15.4f}")


if __name__ == "__main__":
    section_1_symbolic_contractions()
    section_2_lommel_projections()
    section_3_crossing_mIR_scan()
