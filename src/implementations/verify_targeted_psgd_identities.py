#!/usr/bin/env python3
"""Numerical identities for the post "Subspace-Targeted PSGD Is Whitening With a
Second Slot" (on O. Pooladzandi's research note "Subspace-Targeted PSGD:
Retention-Aware Kronecker Preconditioning in Weight-SVD Coordinates", August 2026).

Tags TP1–TP14 are cited in the post.  Double precision; a check that cannot
fail is not a check, so several items measure O(1) gaps where the post claims a
*difference*.  Conventions: column-major vec; the targeted criterion is

    C_A(P) = tr(P Σ) + tr(P⁻¹ A),   Σ = E[g gᵀ] ≻ 0,  A ≻ 0,

whose unique SPD minimiser is the matrix geometric mean P⋆ = Σ⁻¹ # A, the
unique SPD solution of P Σ P = A.

Run:  python3.13 verify_targeted_psgd_identities.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from verify_symmetry_psgd_identities import (  # noqa: E402
    RESULTS, check, note, rel, sym_inv_sqrt, sym_power, random_spd, random_orth, polar, vec, proj_precond,
)

RNG = np.random.default_rng(7)


def crit_A(P: np.ndarray, Sigma: np.ndarray, A: np.ndarray) -> float:
    return float(np.trace(P @ Sigma) + np.trace(np.linalg.solve(P, A)))


def targeted_corner(Sigma: np.ndarray, A: np.ndarray) -> np.ndarray:
    """P⋆ = Σ^{-1/2} (Σ^{1/2} A Σ^{1/2})^{1/2} Σ^{-1/2}."""
    sh, sih = sym_power(Sigma, 0.5), sym_power(Sigma, -0.5)
    return sih @ sym_power(sh @ A @ sh, 0.5) @ sih


def geometric_mean(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """X # Y = X^{1/2} (X^{-1/2} Y X^{-1/2})^{1/2} X^{1/2}."""
    xh, xih = sym_power(X, 0.5), sym_power(X, -0.5)
    return xh @ sym_power(xih @ Y @ xih, 0.5) @ xh


def klt_target_grad(P: np.ndarray, Sigma: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Euclidean gradient of J_A(P) = tr(A⁻¹ P Σ P) − 2 log det P."""
    Ai = np.linalg.inv(A)
    return Ai @ P @ Sigma + Sigma @ P @ Ai - 2 * np.linalg.inv(P)


def quad_hessian_cond(objective, P: np.ndarray, h: float = 1e-5) -> float:
    """Condition number of the Hessian of `objective` at P in the QUAD chart
    P(Z) = (I+Z) P (I+Z), Z symmetric, by central finite differences."""
    n = P.shape[0]
    basis = []
    for i in range(n):
        for j in range(i, n):
            Z = np.zeros((n, n))
            Z[i, j] = Z[j, i] = 1.0 / (math.sqrt(2) if i != j else 1.0)
            basis.append(Z)
    k = len(basis)
    H = np.zeros((k, k))
    f0 = objective(P)

    def f(zs):
        Z = sum(c * B for c, B in zip(zs, basis))
        return objective((np.eye(n) + Z) @ P @ (np.eye(n) + Z))

    for a in range(k):
        for b in range(a, k):
            e = np.zeros(k)
            e[a] += h
            e[b] += h
            fpp = f(e)
            e = np.zeros(k)
            e[a] += h
            e[b] -= h
            fpm = f(e)
            e = np.zeros(k)
            e[a] -= h
            e[b] += h
            fmp = f(e)
            e = np.zeros(k)
            e[a] -= h
            e[b] -= h
            fmm = f(e)
            H[a, b] = H[b, a] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    w = np.linalg.eigvalsh((H + H.T) / 2)
    return float(w.max() / max(w.min(), 1e-300)), float(w.min()), float(w.max())


def main() -> int:
    rng = RNG
    n = 8
    Sigma = random_spd(rng, n, 50.0)
    A = random_spd(rng, n, 20.0)
    assert np.linalg.norm(A @ Sigma - Sigma @ A) > 1e-3  # noncommuting instance

    print("=" * 100)
    print("TP1–TP4  the targeted corner: closed form, stationarity, minimum value, geometric mean")
    print("=" * 100)
    P = targeted_corner(Sigma, A)
    check("TP1a closed form satisfies P Σ P = A", rel(P @ Sigma @ P, A))
    note("TP1b P⋆ is symmetric positive definite", np.allclose(P, P.T) and np.linalg.eigvalsh(P).min() > 0,
         f"λ_min={np.linalg.eigvalsh(P).min():.3e}")
    check("TP2a stationarity ∇C_A = Σ − P⁻¹ A P⁻¹ = 0 at P⋆", rel(Sigma, np.linalg.solve(P, np.linalg.solve(P, A).T)))
    base = crit_A(P, Sigma, A)
    incs = []
    for _ in range(300):
        E = rng.standard_normal((n, n))
        E = (E + E.T) / 2
        E *= 0.05 * np.linalg.norm(P, 2) / np.linalg.norm(E, 2)
        if np.linalg.eigvalsh(P + E).min() > 0:
            incs.append(crit_A(P + E, Sigma, A) - base)
    note("TP2b 300 SPD perturbations of P⋆ all increase C_A (finite differences of the actual criterion)",
         len(incs) > 250 and min(incs) > 0, f"min increase {min(incs):.3e} over {len(incs)} feasible perturbations")
    sh = sym_power(Sigma, 0.5)
    check("TP3a min C_A = 2 tr((Σ^{1/2} A Σ^{1/2})^{1/2})", abs(base - 2 * np.trace(sym_power(sh @ A @ sh, 0.5))) / base)
    check("TP3b … = 2 Σ_i √λ_i(AΣ) (similar matrices share eigenvalues)",
          abs(base - 2 * np.sqrt(np.linalg.eigvals(A @ Sigma).real).sum()) / base)
    check("TP4a P⋆ = Σ⁻¹ # A (matrix geometric mean)", rel(P, geometric_mean(np.linalg.inv(Sigma), A)))
    check("TP4b P⋆⁻¹ = Σ # A⁻¹ (the induced parameter metric)", rel(np.linalg.inv(P), geometric_mean(Sigma, np.linalg.inv(A))))
    check("TP4c A = I recovers the whitening corner Σ^{-1/2}", rel(targeted_corner(Sigma, np.eye(n)), sym_power(Sigma, -0.5)))

    print("=" * 100)
    print("TP5  commuting case and the naive composition")
    print("=" * 100)
    Q = random_orth(rng, n)
    Sc = (Q * np.geomspace(1, 30, n)) @ Q.T
    Ac = (Q * np.geomspace(1, 5, n)[::-1]) @ Q.T           # commutes with Sc (same eigenbasis)
    check("TP5a commuting Σ, A: P⋆ = A^{1/2} Σ^{-1/2}", rel(targeted_corner(Sc, Ac), sym_power(Ac, 0.5) @ sym_power(Sc, -0.5)))
    naive = sym_power(A, 0.5) @ sym_power(Sigma, -0.5)

    def _report_spd(n_, cond, g):
        q, _ = np.linalg.qr(g.standard_normal((n_, n_)))
        return (q * np.logspace(0, math.log10(cond), n_)) @ q.T

    def _report_target(n_, k_, eps, g):
        q, _ = np.linalg.qr(g.standard_normal((n_, n_)))
        h = q[:, :k_] @ q[:, :k_].T
        a = (np.eye(n_) - h) + eps * h
        return a * n_ / np.trace(a)

    counts = {}
    for cond, eps in ((1e2, 1e-2), (1e3, 1e-2), (1e4, 1e-2), (1e5, 1e-3), (1e1, 1e-1)):
        g = np.random.default_rng(int(cond) + int(1 / eps))
        indefinite = 0
        for _ in range(200):
            N_ = sym_power(_report_target(10, 5, eps, g), 0.5) @ sym_power(_report_spd(10, cond, g), -0.5)
            indefinite += np.linalg.eigvalsh((N_ + N_.T) / 2).min() < 0
        counts[(cond, eps)] = indefinite
    note("TP5b noncommuting: the naive A^{1/2} Σ^{-1/2} is nonsymmetric, and with the report's protected targets (k=5 of 10, variance ε) its symmetric part "
         "is indefinite in essentially all trials once κ(Σ) ≥ 100 and ε ≤ 0.01; at mild settings it is often PSD",
         np.linalg.norm(naive - naive.T) / np.linalg.norm(naive) > 0.05
         and all(counts[k] >= 190 for k in ((1e2, 1e-2), (1e3, 1e-2), (1e4, 1e-2), (1e5, 1e-3))) and counts[(1e1, 1e-1)] < 20,
         f"asymmetry {np.linalg.norm(naive - naive.T) / np.linalg.norm(naive):.2f}; indefinite: "
         + ", ".join(f"κ={c:.0e}, ε={e:g}: {v}/200" for (c, e), v in counts.items()))

    print("=" * 100)
    print("TP6  coordinate covariance: the targeted criterion is GL-equivariant when A transports as an update covariance")
    print("=" * 100)
    T = np.eye(n) + 0.5 * rng.standard_normal((n, n))
    Sigma_t = np.linalg.solve(T.T, np.linalg.solve(T.T, Sigma.T).T)  # T^{-T} Σ T^{-1}
    A_t = T @ A @ T.T
    check("TP6a P⋆(T^{-T} Σ T^{-1}, T A Tᵀ) = T P⋆(Σ, A) Tᵀ", rel(targeted_corner(Sigma_t, A_t), T @ P @ T.T), 1e-10)
    O = random_orth(rng, n)
    check("TP6b with A = I pinned, only orthogonal T survive: P⋆(OᵀΣO, I) = Oᵀ P⋆(Σ, I) O",
          rel(targeted_corner(O.T @ Sigma @ O, np.eye(n)), O.T @ sym_power(Sigma, -0.5) @ O))
    gap_pinned = rel(targeted_corner(Sigma_t, np.eye(n)), T @ sym_power(Sigma, -0.5) @ T.T)
    note("TP6c … and a general-linear T breaks the pinned-target corner (the symmetry post's orthogonal restriction)",
         gap_pinned > 0.05, f"relative gap {gap_pinned:.3f}")

    print("=" * 100)
    print("TP7  reduction to ordinary whitening: C_A(S P̃ S) = tr(P̃ SΣS) + tr(P̃⁻¹) with S = A^{1/2}")
    print("=" * 100)
    S = sym_power(A, 0.5)
    Pt = random_spd(rng, n, 5.0)
    check("TP7a the identity for a random P̃", abs(crit_A(S @ Pt @ S, Sigma, A) - (np.trace(Pt @ S @ Sigma @ S) + np.trace(np.linalg.inv(Pt)))) / crit_A(S @ Pt @ S, Sigma, A))
    check("TP7b hence P⋆ = S (SΣS)^{-1/2} S", rel(S @ sym_power(S @ Sigma @ S, -0.5) @ S, P))
    check("TP7c the suffix post's nested whitening T = O P̃ O with T Σ T = O² is the case A = O²",
          rel(targeted_corner(Sigma, S @ S), S @ sym_power(S @ Sigma @ S, -0.5) @ S))

    print("=" * 100)
    print("TP8  the weight-SVD target is Kronecker and its hard projector preserves the anchor triplets")
    print("=" * 100)
    m, d, k = 12, 6, 2
    Wref = rng.standard_normal((m, d))
    U, s, Vt = np.linalg.svd(Wref, full_matrices=False)
    HL, HR = U[:, :k] @ U[:, :k].T, Vt[:k].T @ Vt[:k]
    FL, FR = np.eye(m) - HL, np.eye(d) - HR
    epsL, epsR = 0.3, 0.1
    AL, AR = FL + epsL * HL, FR + epsR * HR
    SL, SR = FL + math.sqrt(epsL) * HL, FR + math.sqrt(epsR) * HR
    check("TP8a modewise square roots: S_L² = A_L, S_R² = A_R", max(rel(SL @ SL, AL), rel(SR @ SR, AR)))
    G = rng.standard_normal((m, d))
    check("TP8b vec(S_L G S_R) = (S_R ⊗ S_L) vec(G): the target A = A_R ⊗ A_L acts through modewise roots",
          rel(np.kron(SR, SL) @ vec(G), vec(SL @ G @ SR)))
    Z = rng.standard_normal((m, d))
    Wp = Wref + FL @ Z @ FR
    check("TP8c anchor triplets are exact under any free–free update: (W+ΔW) v_i = σ_i u_i, (W+ΔW)ᵀ u_i = σ_i v_i",
          max(rel(Wp @ Vt[:k].T, U[:, :k] * s[:k]), rel(Wp.T @ U[:, :k], Vt[:k].T * s[:k])))
    gains = np.array([[1, epsR], [epsL, epsL * epsR]])
    meas = np.array([[np.linalg.norm(SL @ (U[:, -1:] @ Vt[-1:]) @ SR) ** 2, np.linalg.norm(SL @ (U[:, -1:] @ Vt[:1]) @ SR) ** 2],
                     [np.linalg.norm(SL @ (U[:, :1] @ Vt[-1:]) @ SR) ** 2, np.linalg.norm(SL @ (U[:, :1] @ Vt[:1]) @ SR) ** 2]])
    check("TP8d the four SVD blocks receive target energies 1, ε_R, ε_L, ε_L ε_R", rel(meas, gains))

    print("=" * 100)
    print("TP9–TP10  the hard limit is a reduced-coordinate fit, not a projection of the full-space fit")
    print("=" * 100)
    nb = 6
    Sig6 = random_spd(rng, nb, 100.0)
    Bfree = random_orth(rng, nb)[:, :4]          # orthonormal basis of a 4-dimensional free subspace
    Pi = Bfree @ Bfree.T
    P0 = Bfree @ sym_power(Bfree.T @ Sig6 @ Bfree, -0.5) @ Bfree.T
    errs = []
    for eps in (1e-2, 1e-4, 1e-6, 1e-8):
        A_eps = Pi + eps * (np.eye(nb) - Pi)
        errs.append(rel(targeted_corner(Sig6, A_eps), P0))
    slope = np.polyfit(np.log([1e-2, 1e-4, 1e-6, 1e-8]), np.log(errs), 1)[0]
    note("TP9a soft target → reduced-coordinate hard map as ε → 0, at the √ε rate",
         errs[-1] < 1e-3 and abs(slope - 0.5) < 0.1,
         "rel err at ε=1e-2/1e-4/1e-6/1e-8: " + ", ".join(f"{e:.2e}" for e in errs) + f"; log-log slope {slope:.3f}")
    check("TP9b P₀ satisfies the projector constraint exactly: (I−Π) P₀ = 0", np.linalg.norm((np.eye(nb) - Pi) @ P0) / np.linalg.norm(P0))
    check("TP9c P₀ is the symmetry post's quotient corner, S(SᵀP⁻¹S)⁻¹Sᵀ for any ambient P restricting to (BᵀΣB)^{-1/2}",
          rel(proj_precond(P0 + 0.3 * (np.eye(nb) - Pi), (np.eye(nb) - Pi)[:, :2] @ np.linalg.qr(rng.standard_normal((2, 2)))[0]), P0), 1e-10)
    Pfull = sym_power(Sig6, -0.5)
    C = (np.eye(nb) - Pi) @ random_orth(rng, nb)[:, :2]   # two constraint covectors spanning the protected space
    C, _ = np.linalg.qr((np.eye(nb) - Pi) @ rng.standard_normal((nb, 2)))
    P_kkt = proj_precond(Pfull, C)
    P_sand = Pi @ Pfull @ Pi
    P_post = Pi @ Pfull
    gaps = {"KKT projection of the full whitener": rel(P_kkt, P0), "sandwich Π P Π": rel(P_sand, P0), "post-projection Π P": rel(P_post, P0)}
    note("TP10a reduced fit ≠ KKT-projected full fit ≠ sandwich ≠ post-projection: all four differ by O(1)",
         all(g > 0.05 for g in gaps.values()), "; ".join(f"{k}: {g:.2f}" for k, g in gaps.items()))
    check("TP10b the KKT projection of the full whitener is B(Bᵀ Σ^{1/2} B)⁻¹ Bᵀ, a different closed form",
          rel(P_kkt, Bfree @ np.linalg.inv(Bfree.T @ sym_power(Sig6, 0.5) @ Bfree) @ Bfree.T), 1e-10)
    note("TP10c both the reduced fit and the KKT projection are horizontal; only the reduced fit whitens the reduced signal",
         np.linalg.norm(C.T @ P_kkt) < 1e-12 and np.linalg.norm(C.T @ P0) < 1e-12
         and rel(Bfree.T @ P0 @ Sig6 @ P0 @ Bfree, np.eye(4)) < 1e-12 and rel(Bfree.T @ P_kkt @ Sig6 @ P_kkt @ Bfree, np.eye(4)) > 0.05,
         f"reduced whiteness residual: fit {rel(Bfree.T @ P0 @ Sig6 @ P0 @ Bfree, np.eye(4)):.1e}, KKT {rel(Bfree.T @ P_kkt @ Sig6 @ P_kkt @ Bfree, np.eye(4)):.2f}")
    # the report's 2×2 ascent counterexample
    M2 = np.array([[1.0, 0.9], [0.9, 1.0]])
    Pi2 = np.diag([1.0, 0.0])
    symp = (Pi2 @ M2 + M2 @ Pi2) / 2
    w2, V2 = np.linalg.eigh(symp)
    x = V2[:, 0]
    theta = x / np.linalg.norm(x)
    f0 = 0.5 * theta @ theta
    f_post = 0.5 * np.linalg.norm(theta - 0.2 * (Pi2 @ M2) @ theta) ** 2   # one nominal step of size 0.2 along −ΠMg with g = θ (the report's η)
    f_sand = 0.5 * np.linalg.norm(theta - 0.2 * (Pi2 @ M2 @ Pi2) @ theta) ** 2
    note("TP10d the report's 2×2 post-projection counterexample: λ_min(sym ΠM) = −0.17268, and a nominal descent step ascends",
         abs(w2[0] + 0.17268) < 1e-4 and f_post > f0 > f_sand,
         f"λ_min={w2[0]:.5f}; loss {f0:.4f} → post-projection {f_post:.5f}, sandwich {f_sand:.5f} (report: 0.53918 / 0.47690)")

    print("=" * 100)
    print("TP11  the targeted KLT (LogDet) criterion: same corner; the report's 'stiffness' is a chart-and-metric effect")
    print("=" * 100)
    check("TP11a ∇J_A = A⁻¹PΣ + ΣPA⁻¹ − 2P⁻¹ vanishes at the targeted corner", np.linalg.norm(klt_target_grad(P, Sigma, A)) / np.linalg.norm(np.linalg.inv(P)))

    # --- TP11b: the report's own criterion-comparison simulation, rerun in numpy (its one_run: Frobenius-normalised QUAD steps,
    #            600 population updates, best normalised step of its grid, unweighted error ‖PΣP − A‖_F/‖A‖_F).
    def _sym(X):
        return (X + X.T) / 2

    def _spd_like_report(n, cond, g):
        q, _ = np.linalg.qr(g.standard_normal((n, n)))
        return (q * np.logspace(0, math.log10(cond), n)) @ q.T

    def _target_like_report(n, k, eps, g):
        q, _ = np.linalg.qr(g.standard_normal((n, n)))
        h = q[:, :k] @ q[:, :k].T           # k protected directions get eigenvalue ε
        a = (np.eye(n) - h) + eps * h
        return a * n / np.trace(a), h

    def _klt_error(q, s, ainv):
        p = q @ q
        gp = ainv @ p @ s + s @ p @ ainv
        gq = q @ gp + gp @ q
        return _sym((q @ gq + gq @ q) / 8 - np.eye(q.shape[0]))

    def _c3_error(q, s, a):
        p = q @ q
        return _sym(p @ s @ p - a)

    def _one_run(s, a, kind, eta, steps=600):
        n = s.shape[0]
        I = np.eye(n)
        q = I * (np.trace(a) / np.trace(s)) ** 0.25
        an, ainv = np.linalg.norm(a), np.linalg.inv(a)
        for _ in range(steps + 1):
            p = q @ q
            err = np.linalg.norm(p @ s @ p - a) / an
            e = _c3_error(q, s, a) if kind == "c3" else _klt_error(q, s, ainv)
            mm = I - 0.5 * eta * e / max(np.linalg.norm(e), 1e-15)
            q = _sym(mm @ q @ mm)
        return err

    etas = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
    rows = {}
    for cond in (1e2, 1e4):
        for eps in (1e-2, 1e-4):
            med = {}
            for kind in ("c3", "klt"):
                finals = []
                for seed in range(3):
                    g = np.random.default_rng(100000 + seed + int(math.log10(cond)) * 1000 + int(-math.log10(eps)) * 100)
                    s = _spd_like_report(10, cond, g)
                    a, _ = _target_like_report(10, 5, eps, g)
                    finals.append(min(_one_run(s, a, kind, lr) for lr in etas))
                med[kind] = float(np.median(finals))
            rows[(cond, eps)] = med
    note("TP11b the report's simulation, rerun: at ε=1e-4 the unreduced KLT iteration's unweighted target error is worse than criterion 3's (its Table 1 claim)",
         all(rows[(c, 1e-4)]["klt"] > 2 * rows[(c, 1e-4)]["c3"] for c in (1e2, 1e4)),
         "; ".join(f"κ={c:.0e}, ε={e:.0e}: C3 {m['c3']:.3f}, KLT {m['klt']:.3f}" for (c, e), m in rows.items()))
    note("TP11b′ …and not at ε=1e-2, where KLT matches or beats criterion 3: it is a hard-protection effect, not a general one",
         all(rows[(c, 1e-2)]["klt"] < 1.3 * rows[(c, 1e-2)]["c3"] for c in (1e2, 1e4)),
         "; ".join(f"κ={c:.0e}, ε=1e-2: C3 {rows[(c, 1e-2)]['c3']:.3f}, KLT {rows[(c, 1e-2)]['klt']:.3f}" for c in (1e2, 1e4)))

    # --- TP11c: it is not local curvature. QUAD-chart Hessians at the corner: both stiffen as ε → 0 and KLT's is the better conditioned.
    conds = []
    for eps in (1e-1, 1e-2, 1e-3):
        A_eps = Pi + eps * (np.eye(nb) - Pi)
        Pe = targeted_corner(Sig6, A_eps)
        Ai = np.linalg.inv(A_eps)
        c_klt = quad_hessian_cond(lambda X: float(np.trace(Ai @ X @ Sig6 @ X) - 2 * np.linalg.slogdet(X)[1]), Pe)
        c_c3 = quad_hessian_cond(lambda X: crit_A(X, Sig6, A_eps), Pe)
        conds.append((eps, c_klt[0], c_c3[0]))
    note("TP11c QUAD-chart Hessian condition numbers at the corner: both grow as ε → 0 and KLT's is the smaller — the stiffness is not local curvature",
         all(ck < cc for _, ck, cc in conds) and conds[-1][2] > 3 * conds[0][2] and conds[-1][1] > 3 * conds[0][1],
         "; ".join(f"ε={e:g}: KLT {ck:.1e}, C3 {cc:.1e}" for e, ck, cc in conds))

    # --- TP11d: the mechanism.  At the same multiplicative mismatch Q = (I+Z)Q⋆(I+Z) (Z block-diagonal, fixed), criterion 3's
    #            error PΣP − A stays O(1) and lives in the free block, while the KLT error carries A⁻¹ and grows like ε^{-1/2},
    #            with its mass moving into the protected/cross blocks.  A Frobenius-normalised step then spends its budget on
    #            directions the target discards: the report's "1/ε weighting", as a receipt.
    Z0 = _sym(np.random.default_rng(11).standard_normal((nb, nb))) * 0.1
    Pperp = np.eye(nb) - Pi
    Zbd = Pi @ Z0 @ Pi + Pperp @ Z0 @ Pperp
    rows_d = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        A_eps = Pi + eps * Pperp
        Qe = sym_power(targeted_corner(Sig6, A_eps), 0.5)
        Qt = (np.eye(nb) + Zbd) @ Qe @ (np.eye(nb) + Zbd)
        e_c3 = _c3_error(Qt, Sig6, A_eps)
        e_klt = _klt_error(Qt, Sig6, np.linalg.inv(A_eps))
        free_share = lambda E: float(np.linalg.norm(Pi @ E @ Pi) ** 2 / np.linalg.norm(E) ** 2)
        rows_d.append((eps, np.linalg.norm(e_c3), free_share(e_c3), np.linalg.norm(e_klt), free_share(e_klt)))
    slope_klt = np.polyfit(np.log([r[0] for r in rows_d[-3:]]), np.log([r[3] for r in rows_d[-3:]]), 1)[0]
    note("TP11d at a fixed relative mismatch criterion 3's error stays O(1) in the free block while the KLT error grows ∝ ε^{-1/2} outside it: "
         "normalised steps starve the free block (the report's '1/ε weighting')",
         max(r[1] for r in rows_d) / min(r[1] for r in rows_d) < 1.3 and all(r[2] > 0.8 for r in rows_d) and rows_d[-1][2] > 0.95
         and abs(slope_klt + 0.5) < 0.15 and rows_d[-1][4] < 0.1,
         "; ".join(f"ε={r[0]:g}: ‖E3‖ {r[1]:.2f} (free {100*r[2]:.0f}%), ‖E_KLT‖ {r[3]:.2f} (free {100*r[4]:.0f}%)" for r in rows_d)
         + f"; KLT log-log slope {slope_klt:.2f}")

    # --- TP11e: in reduced coordinates the inverse target is gone: J_A(A^{1/2} P̃ A^{1/2}) = J_I(P̃; Σ̃) − 2 log det A, Σ̃ = A^{1/2} Σ A^{1/2}.
    A_eps = Pi + 1e-3 * Pperp
    Ah = sym_power(A_eps, 0.5)
    Sig_t = Ah @ Sig6 @ Ah
    Ai = np.linalg.inv(A_eps)
    J_A = lambda X: float(np.trace(Ai @ X @ Sig6 @ X) - 2 * np.linalg.slogdet(X)[1])
    J_I = lambda X: float(np.trace(X @ Sig_t @ X) - 2 * np.linalg.slogdet(X)[1])
    gaps = []
    for _ in range(3):
        Pt6 = random_spd(rng, nb, 30.0)
        gaps.append(J_A(Ah @ Pt6 @ Ah) - J_I(Pt6))
    ldA = float(np.linalg.slogdet(A_eps)[1])
    check("TP11e the KLT target criterion reduces by the same A^{1/2} transform as criterion 3 (offset −2 log det A, independent of P̃): "
          "'requires inverse-target weighting' is a statement about the unreduced chart only",
          max(abs(gp + 2 * ldA) for gp in gaps) / abs(2 * ldA), 1e-10)

    print("=" * 100)
    print("TP12  receipt on Li's shipped code: whitening the transformed gradient realises the targeted mode condition")
    print("=" * 100)
    try:
        from verify_symmetry_psgd_identities import psgd_fit
        m2, n2 = 6, 40                       # wide: dense factor on the 6 side, diagonal on the 40 side at Li's default dial
        Gw = rng.standard_normal((m2, n2)) * np.exp(0.5 * rng.standard_normal((m2, 1)))
        Uw, sw, Vtw = np.linalg.svd(Gw @ Gw.T)
        HLw = Uw[:, :2] @ Uw[:, :2].T
        ALw = (np.eye(m2) - HLw) + 0.2 * HLw
        SLw = (np.eye(m2) - HLw) + math.sqrt(0.2) * HLw
        Gt = SLw @ Gw                         # left-only target, A_R = I_n
        Pg, dims, ql, _ = psgd_fit(Gt, max_skew=1.0, steps=6000)
        X = SLw @ Pg                         # map the whitened transformed signal back: X = S_L (P̃_L G̃ P̃_R)
        target = np.trace(np.eye(n2)) * ALw  # tr(A_R) A_L with A_R = I_n
        check("TP12a Li's Kron whitening flow on S_L G, mapped back, satisfies E[XXᵀ] = tr(A_R) A_L at its fixed point",
              rel(X @ X.T, target), 1e-8)
        note("TP12b factor structure at the default dial on the 6×40 signal", dims == ["dense", "diag"], str(dims))
    except ImportError as exc:
        note("TP12 SKIPPED: torch/psgd import failed", False, str(exc))

    print("=" * 100)
    print("TP13  the criterion is affine in A: mixed targets are one fit")
    print("=" * 100)
    A1, A2 = random_spd(rng, n, 5.0), random_spd(rng, n, 5.0)
    lam = 0.3
    check("TP13a C_{(1−λ)A₁+λA₂} = (1−λ) C_{A₁} + λ C_{A₂} pointwise in P",
          abs(crit_A(Pt, Sigma, (1 - lam) * A1 + lam * A2) - ((1 - lam) * crit_A(Pt, Sigma, A1) + lam * crit_A(Pt, Sigma, A2))) / crit_A(Pt, Sigma, A1))
    check("TP13b the corner of the mixed target is Σ⁻¹ # ((1−λ)A₁+λA₂), not a mixture of corners",
          rel(targeted_corner(Sigma, (1 - lam) * A1 + lam * A2), geometric_mean(np.linalg.inv(Sigma), (1 - lam) * A1 + lam * A2)))
    gap_mix = rel(targeted_corner(Sigma, (1 - lam) * A1 + lam * A2), (1 - lam) * targeted_corner(Sigma, A1) + lam * targeted_corner(Sigma, A2))
    note("TP13c … and the mixture of corners differs by a measurable amount", gap_mix > 1e-3, f"relative gap {gap_mix:.3f}")

    print("=" * 100)
    print("TP14  the symmetry post's router centering is the hard target A = I ⊗ Π⊥")
    print("=" * 100)
    e, dr = 8, 12
    D = rng.standard_normal((e, dr))
    Pi_e = np.eye(e) - np.ones((e, e)) / e
    Sb, _ = np.linalg.qr(Pi_e[:, : e - 1])
    reduced = Sb @ sym_power(Sb.T @ D @ D.T @ Sb, -0.5) @ Sb.T
    from verify_symmetry_psgd_identities import router_left
    check("TP14a the centered left-spectral router map is the hard-target reduced fit with the shared-shift direction protected",
          rel(reduced @ (Pi_e @ D) / math.sqrt(dr), router_left(D) / math.sqrt(dr)))

    n_ok = sum(ok for _, ok in RESULTS)
    print("=" * 100)
    print(f"PASSED {n_ok}/{len(RESULTS)}")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
