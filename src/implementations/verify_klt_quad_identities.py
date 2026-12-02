#!/usr/bin/env python3
"""Numerical identities for the post "The KLT Objective Is Whitening Reweighted"
(on O. Pooladzandi's technical report "Kronecker KLT-QUAD Preconditioning", August
2026, and Pooladzandi & Li 2024, Appendix H.3).

Tags K1–K13 are cited in the post.  Double precision.  The report's exact
factorwise KLT error is imported from its vendored core (klt_quad_core.py) and
cross-checked against the closed forms derived here.

Run:  python3.13 verify_klt_quad_identities.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from verify_symmetry_psgd_identities import RESULTS, check, note, random_orth, random_spd, rel, sym_power  # noqa: E402

rng = np.random.default_rng(7)


def sym(X: np.ndarray) -> np.ndarray:
    return (X + X.T) / 2


def klt_objective(P: np.ndarray, Sigma: np.ndarray) -> float:
    """J_KLT(P) = tr(P Σ P) − 2 log det P  (Appendix H.3 with P = QᵀQ, up to a positive scalar)."""
    return float(np.trace(P @ Sigma @ P) - 2 * np.linalg.slogdet(P)[1])


def crit3(P: np.ndarray, Sigma: np.ndarray) -> float:
    return float(np.trace(P @ Sigma) + np.trace(np.linalg.inv(P)))


def logdet_div(S: np.ndarray) -> float:
    """D_LD(S, I) = tr S − log det S − N."""
    return float(np.trace(S) - np.linalg.slogdet(S)[1] - S.shape[0])


def klt_error_closed(Q: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """E^KLT = (Q F + F Q)/8 − I with F = Q³Σ + Q²ΣQ + QΣQ² + ΣQ³ (report eq. (71))."""
    Q2, Q3 = Q @ Q, Q @ Q @ Q
    F = Q3 @ Sigma + Q2 @ Sigma @ Q + Q @ Sigma @ Q2 + Sigma @ Q3
    return sym((Q @ F + F @ Q) / 8 - np.eye(Q.shape[0]))


def quad_residual(Q: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """R = Q² Σ Q² − I, the criterion-3 QUAD residual (report eq. (17))."""
    P = Q @ Q
    return sym(P @ Sigma @ P - np.eye(Q.shape[0]))


def amplification(r: np.ndarray) -> np.ndarray:
    """a(r) = (r² + 2r + 2 + 2/r + 1/r²)/8 (report eq. (2))."""
    return (r ** 2 + 2 * r + 2 + 2 / r + 1 / r ** 2) / 8


def amplified_residual(Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """A_Q(R): multiply R by a(q_a/q_b) entrywise in the eigenbasis of Q."""
    w, U = np.linalg.eigh(Q)
    Rb = U.T @ R @ U
    ratio = w[:, None] / w[None, :]
    return U @ (amplification(ratio) * Rb) @ U.T


def main() -> int:
    n = 6
    Sigma = random_spd(rng, n, 200.0)
    Zq = sym(rng.standard_normal((n, n)))
    Q = sym((np.eye(n) + 0.3 * Zq) @ sym_power(Sigma, -0.25) @ (np.eye(n) + 0.3 * Zq))   # an SPD QUAD factor near, not at, the whitening point

    print("=" * 100)
    print("K1  the KLT objective is the LogDet divergence of the preconditioned covariance; same corner as criterion 3")
    print("=" * 100)
    Pstar = sym_power(Sigma, -0.5)
    P = Q @ Q
    check("K1a J_KLT(P) − J_KLT(Σ^{-1/2}) = D_LD(PΣP, I) = tr S − log det S − N with S = PΣP",
          abs((klt_objective(P, Sigma) - klt_objective(Pstar, Sigma)) - logdet_div(P @ Sigma @ P)) / abs(klt_objective(P, Sigma)), 1e-10)
    grad_klt = 2 * sym(Sigma @ Pstar) - 2 * np.linalg.inv(Pstar)           # ∇_P tr(PΣP) − 2 log det P = ΣP + PΣ − 2P⁻¹
    grad_c3 = Sigma - np.linalg.inv(Pstar) @ np.linalg.inv(Pstar)
    check("K1b both Euclidean gradients vanish at Σ^{-1/2}: KLT ΣP + PΣ − 2P⁻¹", np.linalg.norm(grad_klt) / np.linalg.norm(Sigma))
    check("K1b' …and criterion 3's Σ − P⁻²", np.linalg.norm(grad_c3) / np.linalg.norm(Sigma))
    Pd = sym_power(Sigma + 0.3 ** 2 * np.eye(n), -0.5)
    check("K1c damping by isotropic noise of variance η² moves the KLT corner to (Σ + η²I)^{-1/2}",
          np.linalg.norm(2 * sym((Sigma + 0.09 * np.eye(n)) @ Pd) - 2 * np.linalg.inv(Pd)) / np.linalg.norm(Sigma))

    print("=" * 100)
    print("K2  the exact QUAD-chart KLT gradient: dJ/dε at Q(ε) = (I+εZ)Q(I+εZ) equals 8⟨E^KLT, Z⟩")
    print("=" * 100)
    E = klt_error_closed(Q, Sigma)
    worst = 0.0
    for _ in range(5):
        Z = sym(rng.standard_normal((n, n)))
        h = 1e-5
        Qp = (np.eye(n) + h * Z) @ Q @ (np.eye(n) + h * Z)
        Qm = (np.eye(n) - h * Z) @ Q @ (np.eye(n) - h * Z)
        J = lambda q: float(np.trace(q @ q @ q @ q @ Sigma) - 4 * np.linalg.slogdet(q)[1])  # noqa: E731  J(Q) = tr(Q⁴Σ) − 4 log det Q
        fd = (J(Qp) - J(Qm)) / (2 * h)
        worst = max(worst, abs(fd - 8 * np.sum(E * Z)) / abs(fd))
    check("K2a central-difference directional derivative of J(Q) = tr(Q⁴Σ) − 4 log det Q vs 8⟨E, Z⟩ (five random Z)", worst, 1e-7)

    print("=" * 100)
    print("K3  E^KLT = A_Q(R): the KLT gradient is the criterion-3 residual amplified in the eigenbasis of Q")
    print("=" * 100)
    R = quad_residual(Q, Sigma)
    check("K3a closed-form E equals the amplification operator applied to R", rel(E, amplified_residual(Q, R)))
    try:
        import torch
        from klt_quad_core import current_quad_local_errors, klt_quad_local_errors
        torch.set_default_dtype(torch.float64)
        g = rng.standard_normal(n)                         # one-sample Σ = g gᵀ
        Qt = torch.tensor(Q)
        e_theirs = klt_quad_local_errors([Qt], torch.tensor(g))[0].numpy()
        r_theirs = current_quad_local_errors([Qt], torch.tensor(g))[0].numpy()
        check("K3b the report's vendored klt_quad_local_errors equals the closed form on a one-sample covariance", rel(e_theirs, klt_error_closed(Q, np.outer(g, g))), 1e-10)
        check("K3c …and its current_quad_local_errors equals R = Q²ΣQ² − I", rel(r_theirs, quad_residual(Q, np.outer(g, g))), 1e-10)
        # Kronecker matrix case: R_L = X Xᵀ − n I, R_R = Xᵀ X − m I, X = P_L G P_R (psgd.py's term1 − term2·I)
        m_, n_ = 5, 3
        G = rng.standard_normal((m_, n_))
        QL_, QR_ = random_spd(rng, m_, 4.0), random_spd(rng, n_, 4.0)
        X = (QL_ @ QL_) @ G @ (QR_ @ QR_)
        rs = current_quad_local_errors([torch.tensor(QL_), torch.tensor(QR_)], torch.tensor(G))
        check("K3d matrix case, left residual R_L = X Xᵀ − n I with multiplicity n = numel/m (psgd.py's term2)", rel(rs[0].numpy(), X @ X.T - n_ * np.eye(m_)), 1e-10)
        check("K3d' right residual R_R = Xᵀ X − m I", rel(rs[1].numpy(), X.T @ X - m_ * np.eye(n_)), 1e-10)
        es = klt_quad_local_errors([torch.tensor(QL_), torch.tensor(QR_)], torch.tensor(G))
        check("K3e Kronecker: each factor's KLT error is A_{Q_i}(R_i) with the other factor's action folded into the signal",
              max(rel(es[0].numpy(), amplified_residual(QL_, rs[0].numpy())), rel(es[1].numpy(), amplified_residual(QR_, rs[1].numpy()))), 1e-10)
        qd = np.abs(rng.standard_normal(m_)) + 0.5     # diagonal factor
        ed = klt_quad_local_errors([torch.tensor(qd), torch.tensor(QR_)], torch.tensor(G))[0].numpy()
        rd = current_quad_local_errors([torch.tensor(qd), torch.tensor(QR_)], torch.tensor(G))[0].numpy()
        check("K3f a diagonal factor gets the same update under both criteria (a_aa = 1)", rel(ed, rd), 1e-12)
    except ImportError as exc:
        note("K3b–f SKIPPED: torch import failed", False, str(exc))

    print("=" * 100)
    print("K4  the amplification coefficient a(r) ≥ 1 with equality iff r = 1; scale errors unchanged, rotations magnified")
    print("=" * 100)
    rs_ = np.logspace(-3, 3, 601)
    a = amplification(rs_)
    note("K4a a(r) ≥ 1 on r ∈ [1e-3, 1e3], a(1) = 1, and a(r) = a(1/r)",
         np.all(a >= 1 - 1e-12) and abs(amplification(np.array([1.0]))[0] - 1) < 1e-15 and np.allclose(a, amplification(1 / rs_)),
         f"min a = {a.min():.6f} at r = {rs_[np.argmin(a)]:.3f}; a(10) = {amplification(np.array([10.0]))[0]:.3f}")
    check("K4b a(r) − 1 = ((r−1)²(r²+4r+1))/(8r²): the factorised form behind the Lean inequality",
          float(np.max(np.abs((a - 1) - (rs_ - 1) ** 2 * (rs_ ** 2 + 4 * rs_ + 1) / (8 * rs_ ** 2)) / a)))
    note("K4c at a whitening solution κ(Q) = κ(Σ)^{1/4}, so κ(Σ) = 1e4 gives κ(Q) = 10 and a_max = 15.28 (report §5.2)",
         abs(np.linalg.cond(sym_power(Sigma, -0.25)) - np.linalg.cond(Sigma) ** 0.25) < 1e-8 and abs(amplification(np.array([10.0]))[0] - 15.28) < 0.01,
         f"a(10) = {amplification(np.array([10.0]))[0]:.4f}")

    print("=" * 100)
    print("K5  same fixed points, and −R is a descent direction of the KLT objective (QUAD is preconditioned KLT descent)")
    print("=" * 100)
    Qw = sym_power(Sigma, -0.25)
    check("K5a at the whitening point R = 0 and E^KLT = 0", max(np.linalg.norm(quad_residual(Qw, Sigma)), np.linalg.norm(klt_error_closed(Qw, Sigma))))
    ip = float(np.sum(E * R))
    w, U = np.linalg.eigh(Q)
    Rb = U.T @ R @ U
    ip_formula = float(np.sum(amplification(w[:, None] / w[None, :]) * Rb ** 2))
    check("K5b ⟨E, R⟩ = Σ_ab a_ab R_ab² (positive whenever R ≠ 0)", abs(ip - ip_formula) / ip)
    t = 1e-3
    J = lambda q: float(np.trace(q @ q @ q @ q @ Sigma) - 4 * np.linalg.slogdet(q)[1])  # noqa: E731
    step = lambda D: (np.eye(n) - t * D / np.linalg.norm(D, 2)) @ Q @ (np.eye(n) - t * D / np.linalg.norm(D, 2))  # noqa: E731
    note("K5c a small spectrally-normalised QUAD step along −R (criterion 3's direction) and along −E both decrease the KLT objective",
         J(step(R)) < J(Q) and J(step(E)) < J(Q),
         f"J(Q) = {J(Q):.6f}; along −R: {J(step(R)):.6f}; along −E: {J(step(E)):.6f}")
    note("K5d E − R is not small on a noncommuting instance: the two criteria differ off the fixed point", rel(E, R) > 0.05, f"‖E − R‖/‖R‖ = {rel(E, R):.3f}")

    print("=" * 100)
    print("K6  commuting case: if Σ and Q share an eigenbasis, E^KLT = R exactly")
    print("=" * 100)
    Uc = random_orth(rng, n)
    Sc = (Uc * np.geomspace(1, 100, n)) @ Uc.T
    Qc = (Uc * np.geomspace(2, 0.5, n)) @ Uc.T
    check("K6a E = R when [Q, Σ] = 0 (the negative-control regime of the report's §6.1)", rel(klt_error_closed(Qc, Sc), quad_residual(Qc, Sc)))
    Qs = math.sqrt(0.7) * np.eye(n)
    comms, resid = [], []
    for _ in range(3000):                                # population QUAD congruence iteration from an isotropic start on a fixed Σ,
        Rs = quad_residual(Qs, Sigma)                    # with Li's step normalisation lr/(2L), L = ‖PΣP‖₂ + 1, lr = 0.1
        L_ = np.linalg.norm(Rs + np.eye(n), 2) + 1.0
        A_ = np.eye(n) - 0.1 / (2 * L_) * Rs
        Qs = sym(A_ @ Qs @ A_)
        comms.append(np.linalg.norm(Qs @ Sigma - Sigma @ Qs) / (np.linalg.norm(Qs) * np.linalg.norm(Sigma)))
        resid.append(np.linalg.norm(Rs))
    note("K6b an isotropic start on a stationary Σ stays in the algebra of Σ: every iterate of the population QUAD flow (Li's normalisation, lr 0.1) commutes with Σ, so E = R throughout (why full-rank stationary whitening cannot separate the criteria)",
         max(comms) < 1e-12 and resid[-1] < 1e-10 * resid[0],
         f"max ‖QΣ − ΣQ‖/(‖Q‖‖Σ‖) over 3000 steps = {max(comms):.1e}; residual {resid[0]:.2e} → {resid[-1]:.2e}")

    print("=" * 100)
    print("K7  one spectral slot: the two criteria allocate it to opposite tails")
    print("=" * 100)
    lam = np.array([1e-8, 1, 1, 1, 1, 1, 1, 1e2])
    nn = len(lam)

    def restricted(j: int, kind: str):
        rest = lam.sum() - lam[j]
        p, alpha = lam[j] ** -0.5, math.sqrt((nn - 1) / rest)
        pv = np.full(nn, alpha)
        pv[j] = p
        if kind == "klt":
            val = float(np.sum(pv ** 2 * lam) - 2 * np.sum(np.log(pv)))          # J = Σ λ_i p_i² − 2 Σ log p_i
        else:
            val = float(np.sum(pv * lam) + np.sum(1 / pv))                        # C3 = Σ λ_i p_i + Σ 1/p_i
        return pv, val

    # brute force over (p, α) for a fixed slot j confirms the closed-form stationary values
    def brute(j: int, kind: str) -> float:
        best = np.inf
        for p in np.geomspace(1e-3, 1e5, 400):
            for al in np.geomspace(1e-3, 1e5, 400):
                pv = np.full(nn, al)
                pv[j] = p
                v = float(np.sum(pv ** 2 * lam) - 2 * np.sum(np.log(pv))) if kind == "klt" else float(np.sum(pv * lam) + np.sum(1 / pv))
                best = min(best, v)
        return best

    vals_k = [restricted(j, "klt")[1] for j in range(nn)]
    vals_3 = [restricted(j, "c3")[1] for j in range(nn)]
    jk, j3 = int(np.argmin(vals_k)), int(np.argmin(vals_3))
    note("K7a restricted optimum values: KLT picks the smallest-variance direction (λ = 1e-8), criterion 3 the largest (λ = 100)",
         jk == 0 and j3 == nn - 1,
         f"KLT argmin j = {jk}, C3 argmin j = {j3}; KLT values (j=0, j=7): {vals_k[0]:.3f}, {vals_k[-1]:.3f}; C3 values: {vals_3[0]:.3f}, {vals_3[-1]:.3f}")
    check("K7b closed-form restricted values match a brute-force (p, α) grid for the selected slots (KLT j=0)", abs(brute(0, "klt") - vals_k[0]) / abs(vals_k[0]), 1e-2)
    check("K7b' …and for criterion 3 (j=7)", abs(brute(nn - 1, "c3") - vals_3[-1]) / abs(vals_3[-1]), 1e-2)
    kappa = lambda pv: float(np.max(pv * np.sqrt(lam)) / np.min(pv * np.sqrt(lam)))  # noqa: E731  Σ = H² ⇒ κ(P H)
    kk, k3 = kappa(restricted(jk, "klt")[0]), kappa(restricted(j3, "c3")[0])
    steps = lambda c: math.ceil(math.log(1e-6) / (2 * math.log((c - 1) / (c + 1))))  # noqa: E731
    note("K7c downstream condition numbers κ(PH) with Σ = H²: 10 vs 10⁴; worst-case steps to a 1e-6 error ratio 35 vs 34,539",
         abs(kk - 10) < 1e-6 and abs(k3 - 1e4) < 1e-6 and steps(kk) == 35 and steps(k3) == 34539,
         f"κ_KLT = {kk:.1f}, κ_C3 = {k3:.1f}; steps {steps(kk)}, {steps(k3)}")
    path = os.path.join(HERE, "..", "..", "assets", "images", "klt_quad_static_rerun.json")
    if os.path.exists(path):
        rr = json.load(open(path))
        ab = rr["abrupt_rotation"]
        note("K7d the report's abrupt-rotation experiment, rerun from its bundle (200 trials, ranks 1 and 2): KLT wins every trial; median C3/KLT divergence ratios 1.63 and 2.07",
             ab["1"]["klt_win_fraction"] == 1.0 and ab["2"]["klt_win_fraction"] == 1.0
             and abs(ab["1"]["median_ratio_c3_over_klt"] - 1.626) < 0.005 and abs(ab["2"]["median_ratio_c3_over_klt"] - 2.065) < 0.005,
             f"rank 1: median ratio {ab['1']['median_ratio_c3_over_klt']:.3f}, wins {ab['1']['klt_win_fraction']:.3f}; rank 2: {ab['2']['median_ratio_c3_over_klt']:.3f}, wins {ab['2']['klt_win_fraction']:.3f}")
    else:
        note("K7d SKIPPED: rerun summary not found (run exp_klt_quad_figures.py first)", False, path)

    print("=" * 100)
    print("K8  the hybrid direction R + γ Π_r(E − R) is a gated blend of the two criterion gradients")
    print("=" * 100)
    def top_r(M: np.ndarray, r: int) -> np.ndarray:
        w_, V_ = np.linalg.eigh(sym(M))
        idx = np.argsort(np.abs(w_))[::-1][:r]
        return (V_[:, idx] * w_[idx]) @ V_[:, idx].T
    D_full = R + 1.0 * top_r(E - R, n)
    D_zero = R + 0.0 * top_r(E - R, 2)
    check("K8a γ = 1 with a full-rank gate is exact KLT; γ = 0 is criterion 3", max(rel(D_full, E), rel(D_zero, R)))
    D_h = R + 0.25 * top_r(E - R, 2)
    note("K8b at γ = 0.25, rank 2, the blend is a descent direction for both objectives to first order (⟨D, R⟩ > 0 and ⟨D, E⟩ > 0 here)",
         float(np.sum(D_h * R)) > 0 and float(np.sum(D_h * E)) > 0, f"⟨D,R⟩ = {float(np.sum(D_h * R)):.3f}, ⟨D,E⟩ = {float(np.sum(D_h * E)):.3f}")

    n_ok = sum(ok for _, ok in RESULTS)
    print("=" * 100)
    print(f"PASSED {n_ok}/{len(RESULTS)}")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
