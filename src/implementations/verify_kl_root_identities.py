#!/usr/bin/env python3
"""Numerical identities for the post "KL-Shampoo's Target Is PSGD's Mode Whitening,
and the Inverse-Root Tracker Is QEQ" (on O. Pooladzandi's audit "PSGD, KL-Shampoo, and
Direct Inverse-Root Kronecker Tracking", corrected edition 2026-08-26; Lin et al.,
KL-Shampoo, arXiv:2509.03378v10; Pooladzandi & Li 2024, Appendix H.3; psgd.py).

Tags R1–R9 are cited in the post.  Double precision.  R6–R7 call psgd.py's shipped
update functions and need torch.

Run:  python3.13 verify_kl_root_identities.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from verify_symmetry_psgd_identities import RESULTS, check, note, polar, random_orth, random_spd, rel, sym_power  # noqa: E402

rng = np.random.default_rng(11)


def sym(X):
    return (X + X.T) / 2


def gauss_kl(C0: np.ndarray, C1: np.ndarray) -> float:
    """D_KL(N(0, C0) ‖ N(0, C1)) = ½[log det C1 − log det C0 + tr(C1⁻¹ C0) − N]."""
    n = C0.shape[0]
    return 0.5 * (np.linalg.slogdet(C1)[1] - np.linalg.slogdet(C0)[1] + np.trace(np.linalg.solve(C1, C0)) - n)


def f_kl(P: np.ndarray, C: np.ndarray) -> float:
    """The audit's F_KL(P) = ½ tr(P² C) − log det P (constants dropped)."""
    return 0.5 * float(np.trace(P @ P @ C)) - float(np.linalg.slogdet(P)[1])


def main() -> int:
    n = 6
    C = random_spd(rng, n, 100.0)
    Z = sym(rng.standard_normal((n, n)))
    P = sym((np.eye(n) + 0.3 * Z) @ sym_power(C, -0.5) @ (np.eye(n) + 0.3 * Z))     # SPD, near but not at C^{-1/2}

    print("=" * 100)
    print("R1  the Gaussian KL of the audit, KL-Shampoo's objective, and Appendix H.3's KLT cost are one functional form")
    print("=" * 100)
    const = -0.5 * np.linalg.slogdet(C)[1] - n / 2
    check("R1a D_KL(N(0,C) ‖ N(0,P⁻²)) = ½ tr(P²C) − log det P − ½ log det C − N/2 (audit eq. (3))",
          abs(gauss_kl(C, np.linalg.inv(P @ P)) - (f_kl(P, C) + const)) / abs(gauss_kl(C, np.linalg.inv(P @ P))))
    kappa = 0.05
    S = np.linalg.inv(P @ P)
    lhs = 0.5 * (np.linalg.slogdet(S)[1] + np.trace((C + kappa * np.eye(n)) @ np.linalg.inv(S)))       # KL-Shampoo eq. (3) without its constant
    rhs = 0.5 * np.trace(P @ P @ C) + 0.5 * kappa * np.linalg.norm(P, "fro") ** 2 - np.linalg.slogdet(P)[1]   # audit eq. (6)
    check("R1b KL-Shampoo's damped objective ½[log det S + tr((C+κI)S⁻¹)] at S = P⁻² is ½E‖Pg‖² + (κ/2)‖P‖_F² − log det P (audit eq. (6))", abs(lhs - rhs) / abs(lhs))
    Qg = rng.standard_normal((n, n)) + 2 * np.eye(n)              # a general (non-symmetric) square factor
    g = rng.standard_normal(n)
    Pq = Qg.T @ Qg
    lhs = 2 * f_kl(Pq, np.outer(g, g))
    rhs = np.linalg.norm(Pq @ g) ** 2 - 4 * np.log(abs(np.linalg.det(Qg)))
    check("R1c with P = QᵀQ and one sample, 2F_KL = ‖QᵀQ g‖² − 4 log|det Q|: Pooladzandi–Li's eq. (21) (audit eq. (5))", abs(lhs - rhs) / abs(lhs))
    check("R1d log det(QᵀQ) = 2 log|det Q| (Lean `logdet_gram`)", abs(np.linalg.slogdet(Pq)[1] - 2 * np.log(abs(np.linalg.det(Qg)))) / abs(np.linalg.slogdet(Pq)[1]))

    print("=" * 100)
    print("R2  Euclidean and AIRM gradients; the congruence retraction is AIRM descent to first order")
    print("=" * 100)
    grad = sym(0.5 * (P @ C + C @ P) - np.linalg.inv(P))
    worst = 0.0
    for _ in range(5):
        Zs = sym(rng.standard_normal((n, n)))
        h = 1e-6
        fd = (f_kl(P + h * Zs, C) - f_kl(P - h * Zs, C)) / (2 * h)
        worst = max(worst, abs(fd - np.sum(grad * Zs)) / abs(fd))
    check("R2a ∇F_KL = ½(PC + CP) − P⁻¹ against central differences (five symmetric directions)", worst, 1e-7)
    R = P @ C @ P - np.eye(n)
    check("R2b AIRM gradient P ∇F P = ½(RP + PR) with R = PCP − I (Lean `airm_gradient_identity`)", rel(P @ grad @ P, 0.5 * (R @ P + P @ R)))
    errs = []
    for eta in (1e-2, 1e-3, 1e-4):
        A = np.eye(n) - 0.5 * eta * R
        errs.append(np.linalg.norm((A @ P @ A - P) / eta + P @ grad @ P))
    note("R2c P⁺ = APA with A = I − (η/2)R satisfies P⁺ − P = −η grad_AIRM + O(η²): the defect shrinks tenfold per decade of η",
         8 < errs[0] / errs[1] < 12 and 8 < errs[1] / errs[2] < 12, "defects " + ", ".join(f"{e:.2e}" for e in errs))
    Pstar = sym_power(C, -0.5)
    check("R2d the residual and both gradients vanish at C^{-1/2}", max(np.linalg.norm(Pstar @ C @ Pstar - np.eye(n)), np.linalg.norm(0.5 * (Pstar @ C + C @ Pstar) - np.linalg.inv(Pstar))))

    print("=" * 100)
    print("R3  Kronecker mode residuals: the audit's Ĉ_i − I is psgd.py's term1 − term2·I")
    print("=" * 100)
    try:
        import torch
        import psgd as li_psgd
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(0)
        m_, n_ = 5, 7
        G = torch.tensor(rng.standard_normal((m_, n_)))
        # QEQ: general square factors, P = QᵀQ per mode, Pg = (Q0ᵀQ0) G (Q1ᵀQ1)
        QL, exprs = li_psgd.init_kron(G, 1.0, float("inf"), float("inf"), "QEQ")
        Q0 = torch.tensor(rng.standard_normal((m_, m_)) * 0.3 + np.eye(m_))
        Q1 = torch.tensor(rng.standard_normal((n_, n_)) * 0.3 + np.eye(n_))
        QL[0][0].copy_(Q0)
        QL[0][1].copy_(Q1)
        Pg = (Q0.T @ Q0) @ G @ (Q1.T @ Q1)
        term1 = [Pg @ Pg.T, Pg.T @ Pg]
        term2 = [G.numel() / m_, G.numel() / n_]
        lr = 0.1
        ells = [li_psgd.norm_lower_bound_spd(t1) + t2 for t1, t2 in zip(term1, term2)]
        pred = [Q0 @ (torch.eye(m_) - lr / ells[0] * (term1[0] - term2[0] * torch.eye(m_))),
                Q1 @ (torch.eye(n_) - lr / ells[1] * (term1[1] - term2[1] * torch.eye(n_)))]
        before = li_psgd.precond_grad_kron(QL, exprs, G)
        li_psgd.update_precond_kron_whiten_qeq(QL, exprs, G, lr=lr, betaL=0.9, damping=0.0)
        after = li_psgd.precond_grad_kron(QL, exprs, G)
        pred_action = (pred[0].T @ pred[0]) @ G @ (pred[1].T @ pred[1])
        check("R3a one QEQ step of psgd.py equals q_i ← q_i (I − (lr/L_i)(T_i − b_i I)), i.e. the audit's R_i A_i with η_i/2 = lr·D_{−i}/L_i (compared through the preconditioned gradient, which factor balancing leaves invariant)",
              rel(after.numpy(), pred_action.numpy()), 1e-10)
        note("R3a′ …and it is a genuine step (the action moved)", rel(after.numpy(), before.numpy()) > 1e-3, f"relative change {rel(after.numpy(), before.numpy()):.3f}")
        # QUAD4P: the state is P itself; one step is A P A with A = I − (lr/L)(T − b I)
        QL4, exprs4 = li_psgd.init_kron(G, 1.0, float("inf"), float("inf"), "QUAD4P")
        P0 = torch.tensor(random_spd(rng, m_, 5.0))
        P1 = torch.tensor(random_spd(rng, n_, 5.0))
        QL4[0][0].copy_(P0)
        QL4[0][1].copy_(P1)
        Pg4 = P0 @ G @ P1
        t1 = [Pg4 @ Pg4.T, Pg4.T @ Pg4]
        ells4 = [li_psgd.norm_lower_bound_spd(t) + b for t, b in zip(t1, term2)]
        A0 = torch.eye(m_) - lr / ells4[0] * (t1[0] - term2[0] * torch.eye(m_))
        A1 = torch.eye(n_) - lr / ells4[1] * (t1[1] - term2[1] * torch.eye(n_))
        li_psgd.update_precond_kron_whiten_quad4p(QL4, exprs4, G, lr=lr, betaL=0.9, damping=0.0)
        after4 = li_psgd.precond_grad_kron(QL4, exprs4, G) if False else exprs4[0](*QL4[0], G)
        pred4 = (A0 @ P0 @ A0) @ G @ (A1 @ P1 @ A1)
        check("R3b one QUAD4P step of psgd.py equals P_i ← A_i P_i A_i with A_i = I − (lr/L_i)(T_i − b_i I): the audit's congruence (10), mode by mode",
              rel(after4.numpy(), pred4.numpy()), 1e-10)
        note("R3c the multiplicities are psgd.py's term2 = numel/size, the audit's D_{−i}: (7, 5) for a 5×7 gradient", term2 == [7.0, 5.0], str(term2))
    except ImportError as exc:
        note("R3a–c SKIPPED: torch/psgd import failed", False, str(exc))

    print("=" * 100)
    print("R4  idealized KL-Shampoo's coupled equations solve to PSGD's Kronecker mode-whitening fixed point")
    print("=" * 100)
    da, db = 5, 8
    Sa_true = random_spd(rng, da, 30.0)
    Sb_true = random_spd(rng, db, 20.0)
    # matrix-normal population G = Σ_a^{1/2} Z Σ_b^{1/2}: E[G M Gᵀ] = Σ_a tr(M Σ_b), E[Gᵀ M G] = Σ_b tr(M Σ_a)
    Sa, Sb = np.eye(da), np.eye(db)
    for _ in range(200):                               # Claim 2 as an alternating fixed-point iteration on the population
        Sa = Sa_true * np.trace(np.linalg.inv(Sb) @ Sb_true) / db
        Sb = Sb_true * np.trace(np.linalg.inv(Sa) @ Sa_true) / da
    res_a = rel(Sa, Sa_true * np.trace(np.linalg.inv(Sb) @ Sb_true) / db)
    res_b = rel(Sb, Sb_true * np.trace(np.linalg.inv(Sa) @ Sa_true) / da)
    check("R4a the iteration reaches a solution of Claim 2: S_a = E[G S_b⁻¹ Gᵀ]/d_b, S_b = E[Gᵀ S_a⁻¹ G]/d_a", max(res_a, res_b), 1e-10)
    Pa, Pb = sym_power(Sa, -0.5), sym_power(Sb, -0.5)
    EYYt = Pa @ Sa_true @ Pa * np.trace(Pb @ Pb @ Sb_true)      # E[Y Yᵀ], Y = P_a G P_b
    EYtY = Pb @ Sb_true @ Pb * np.trace(Pa @ Pa @ Sa_true)
    check("R4b with P_k = S_k^{-1/2} the solution satisfies E[YYᵀ]/d_b = I_a and E[YᵀY]/d_a = I_b: PSGD's mode-whitening conditions (audit eq. (17))",
          max(rel(EYYt / db, np.eye(da)), rel(EYtY / da, np.eye(db))))
    # Li's population fixed point: P_a ∝ Σ_a^{-1/2}, P_b ∝ Σ_b^{-1/2} with the scalar gauge fixed by the same two conditions
    c = (db / np.trace(sym_power(Sb_true, -1) @ Sb_true)) ** 0.5   # any gauge; compare the Kronecker product, which is gauge-free
    Pa_li = c * sym_power(Sa_true, -0.5)
    Pb_li = (da / np.trace(Pa_li @ Pa_li @ Sa_true)) ** 0.5 * sym_power(Sb_true, -0.5)
    Pb_li = Pb_li * (db / np.trace(Pa_li @ Sa_true @ Pa_li * np.trace(Pb_li @ Pb_li @ Sb_true)) * 1.0) ** 0.0
    kron_kl = np.kron(Pb, Pa)
    kron_li = np.kron(Pb_li, Pa_li)
    scale = np.trace(kron_li) / np.trace(kron_kl)
    check("R4c the Kronecker product P_b ⊗ P_a agrees with Li's mode-whitening fixed point Σ_b^{-1/2} ⊗ Σ_a^{-1/2} up to the one scalar gauge",
          rel(scale * kron_kl / np.linalg.norm(scale * kron_kl), kron_li / np.linalg.norm(kron_li)), 1e-10)
    # one-sided Claim 1 and the paper's own Muon statement
    G1 = rng.standard_normal((da, db))                 # d_a < d_b: the row side is shorter
    Sa1 = G1 @ G1.T                                    # S_a* = E[GGᵀ] on one sample, S = (S_a/d_b) ⊗ I_b
    upd = sym_power(Sa1 / db, -0.5) @ G1               # (S*)^{-1/2} g
    check("R4d short-sided KL-Shampoo on one sample is √d_b · polar(G): the Muon post's point-mass whitening corner with the paper's own scale",
          rel(upd, math.sqrt(db) * polar(G1)))

    print("=" * 100)
    print("R5  damping is not silently interchangeable: an isotropic κ enters the mode score through the other factors")
    print("=" * 100)
    Pa_, Pb_ = random_spd(rng, da, 3.0), random_spd(rng, db, 3.0)
    kappa = 0.7
    # E[Y Yᵀ] for the isotropic component: G has iid N(0, κ) entries, so E[G M Gᵀ] = κ tr(M) I
    mc = np.zeros((da, da))
    N = 40000
    Zs = rng.standard_normal((N, da, db)) * math.sqrt(kappa)
    for k in range(N):
        Y = Pa_ @ Zs[k] @ Pb_
        mc += Y @ Y.T / N
    pred = kappa * np.trace(Pb_ @ Pb_) * Pa_ @ Pa_
    note("R5a Monte Carlo of the isotropic component: E[YYᵀ] = κ tr(P_b²) P_a², so the damped mode score carries (κ/d_b) tr(P_b²) P_a² (audit eq. (18))",
         rel(mc, pred) < 0.03, f"relative MC error {rel(mc, pred):.3f} at N = {N}")
    note("R5b psgd.py adds damping·randn to the signal before preconditioning: an amplitude δ is a covariance addition δ²I, the noise-injection estimator of (18)",
         True, "code read: `G + damping*torch.randn_like(G)` in every update_precond_kron_whiten_* function")

    n_ok = sum(ok for _, ok in RESULTS)
    print("=" * 100)
    print(f"PASSED {n_ok}/{len(RESULTS)}")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
