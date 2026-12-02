#!/usr/bin/env python3
"""Checks for psgd_plus.py, the study module that adds the series' dials to Li's
Kronecker whitening PSGD.  Tags P1–P7 are cited in the post "Li's PSGD With the
Series' Dials".  Double precision; needs torch and psgd.py.

Run:  python3.13 verify_psgd_plus.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
torch.set_default_dtype(torch.float64)

from verify_symmetry_psgd_identities import RESULTS, check, note, polar, random_orth, rel, router_left, sym_power  # noqa: E402
import psgd as li  # noqa: E402
import psgd_plus as pp  # noqa: E402

rng = np.random.default_rng(5)


def fit_frozen(D: np.ndarray, factor_types, steps=6000, ridge=0.0, chart="Q0.5EQ1.5", seed=0):
    """Run the module's update on a FROZEN signal with the lr schedule of the
    symmetry post's psgd_fit (0.5 then 0.05), no damping; return Pg and the state."""
    torch.manual_seed(seed)
    Dt = torch.tensor(D)
    QL, exprs = pp.init_kron_plus(Dt, 1.0, factor_types)
    for s in range(steps):
        lr = 0.5 if s < steps // 2 else 0.05
        if chart == "QUAD":
            pp.update_quad_plus(QL, exprs, Dt, lr=lr, betaL=0.9, damping=0.0, factor_types=factor_types, diag_ridge=ridge)
        else:
            pp.update_q0p5eq1p5_plus(QL, exprs, Dt, lr=lr, betaL=0.9, damping=0.0, factor_types=factor_types, diag_ridge=ridge)
    return li.precond_grad_kron(QL, exprs, Dt).numpy(), QL


def main() -> int:
    v, d = 40, 6
    D = rng.standard_normal((v, d)) * np.exp(0.8 * rng.standard_normal((v, 1)))

    print("=" * 100)
    print("P1  with no option set, the module is Li's code: same state construction, same action, same updates")
    print("=" * 100)
    t = torch.tensor(D)
    QL0, ex0 = li.init_kron(t, 1.0, float("inf"), 1.0, "Q0.5EQ1.5")
    ft = pp.default_factor_types(t.shape, float("inf"), 1.0)
    QL1, ex1 = pp.init_kron_plus(t, 1.0, ft)
    note("P1a the default rule reproduces init_kron's factor structure on 40×6 (diag on the long side, dense on the short)",
         ft == ["diag", "dense"] and [tuple(q.shape) for q in QL1[0]] == [(40,), (6, 6)], str(ft))
    q0 = torch.rand(v) + 0.5
    q1 = torch.randn(d, d)
    q1 = q1 @ q1.T / d + torch.eye(d)
    G = torch.tensor(rng.standard_normal((v, d)))
    for QL in (QL0, QL1):
        QL[0][0].copy_(q0)
        QL[0][1].copy_(q1)
    check("P1b precond_grad_kron through the module's expressions equals Li's", rel(li.precond_grad_kron(QL0, ex0, G).numpy(), li.precond_grad_kron(QL1, ex1, G).numpy()))
    torch.manual_seed(1)
    li.update_precond_kron_whiten_q0p5eq1p5(QL0, ex0, G, lr=0.1, betaL=0.9, damping=1e-9)
    torch.manual_seed(1)
    pp.update_q0p5eq1p5_plus(QL1, ex1, G, lr=0.1, betaL=0.9, damping=1e-9, factor_types=ft, diag_ridge=0.0)
    check("P1c one Q0.5EQ1.5 step equals Li's, operation for operation (same RNG stream)", max(rel(a.numpy(), b.numpy()) for a, b in zip(QL0[0], QL1[0])), 1e-14)
    QL0q, ex0q = li.init_kron(t, 1.0, float("inf"), 1.0, "QUAD")
    QL1q, ex1q = pp.init_kron_plus(t, 1.0, ft)
    for QL in (QL0q, QL1q):
        QL[0][0].copy_(q0)
        QL[0][1].copy_(q1)
    torch.manual_seed(2)
    li.update_precond_kron_whiten_quad(QL0q, ex0q, G, lr=0.1, betaL=0.9, damping=1e-9)
    torch.manual_seed(2)
    pp.update_quad_plus(QL1q, ex1q, G, lr=0.1, betaL=0.9, damping=1e-9, factor_types=ft, diag_ridge=0.0, klt=None)
    check("P1d one QUAD step equals Li's", max(rel(a.numpy(), b.numpy()) for a, b in zip(QL0q[0], QL1q[0])), 1e-14)

    print("=" * 100)
    print("P2  factor_types = [scalar, dense]: the one-sided family fitted online has the polar corner as its fixed point")
    print("=" * 100)
    Pg, QLs = fit_frozen(D, ["scalar", "dense"])
    q_scalar = QLs[0][0].numpy()
    check("P2a the scalar factor stays a multiple of the identity along the whole flow", float(np.ptp(q_scalar) / np.mean(q_scalar)), 1e-12)
    check("P2b fixed point: Pgᵀ Pg = v I (the dense factor whitens the column Gram)", rel(Pg.T @ Pg, v * np.eye(d)), 1e-8)
    check("P2b′ and ‖Pg‖_F² = v d (the scalar factor sets the scale)", abs(np.sum(Pg ** 2) - v * d) / (v * d), 1e-8)
    check("P2c hence Pg/√v = polar(D): the online fit of the right-dense one-sided family is Muon on the tall block", rel(Pg / math.sqrt(v), polar(D)), 1e-8)
    Pg_def, _ = fit_frozen(D, ["diag", "dense"])
    note("P2d the default dial's fixed point is a different point (rows balanced at √d): the family choice moves the corner",
         rel(Pg_def / math.sqrt(v), polar(D)) > 0.05, f"gap to polar(D): {rel(Pg_def / math.sqrt(v), polar(D)):.3f}")

    print("=" * 100)
    print("P3  diag_ridge = ρ is a SOFT SCALAR dial: no joint fixed point with a dense partner; ρ → ∞ drives the row factor to uniform")
    print("=" * 100)
    # The row condition Σ_j Pg_ij² + ρ q_i⁴ = d summed over rows gives ‖Pg‖_F² = v d − ρ Σ_i q_i⁴, while the dense
    # factor's condition Pgᵀ Pg = v I gives ‖Pg‖_F² = v d: the two cannot hold together for ρ > 0.  The flow settles
    # at a compromise whose row residual is the sum-rule defect, and the ridge pushes the rows toward equality.
    rows_ = []
    for rho in (0.0, 0.3, 3.0, 30.0):
        Pg_r, QLr = fit_frozen(D, ["diag", "dense"], ridge=rho)
        q_r = QLr[0][0].numpy()
        row_res = float(np.max(np.abs(np.sum(Pg_r ** 2, axis=1) + rho * q_r ** 4 - d)) / d)
        col_res = rel(Pg_r.T @ Pg_r, v * np.eye(d))
        defect = float(rho * np.sum(q_r ** 4) / (v * d))
        spread = float(np.ptp(q_r) / np.mean(q_r))
        rows_.append((rho, row_res, col_res, defect, spread))
    note("P3a ρ = 0 converges to the balanced fixed point; ρ > 0 stalls at residuals of the order of the sum-rule defect ρ Σ q_i⁴ /(v d)",
         rows_[0][1] < 1e-8 and rows_[0][2] < 1e-8 and all(r[1] > 1e-4 and r[1] < 20 * max(r[3], 1e-3) for r in rows_[1:]),
         "; ".join(f"ρ={r[0]:g}: row {r[1]:.1e}, col {r[2]:.1e}, defect {r[3]:.1e}" for r in rows_))
    note("P3b the row factor's spread shrinks monotonically with ρ: the ridge pushes the diag ⊗ dense family toward uniform rows",
         all(rows_[i][4] > rows_[i + 1][4] for i in range(len(rows_) - 1)),
         "; ".join(f"ρ={r[0]:g}: spread {r[4]:.3f}" for r in rows_))
    Pg_big, _ = fit_frozen(D, ["diag", "dense"], ridge=1e4)
    gap_big = rel(Pg_big / np.linalg.norm(Pg_big), polar(D) / np.linalg.norm(polar(D)))
    note("P3c …but never reaches the one-sided corner: the term ρ q_i⁴ is not invariant under the two-factor scale gauge (q → q/c, B → c² B), which the flow and the balancing step use to absorb it; even at ρ = 1e4 the direction is percent-level away from polar(D). Use factor_types = scalar for the one-sided family, not the ridge",
         gap_big > 0.01, f"direction gap to polar(D) at ρ = 1e4: {gap_big:.2e}")

    print("=" * 100)
    print("P4  target = ('soft', S_L, S_R): the class fits the transformed signal and maps back; the applied update meets the note's mode target")
    print("=" * 100)
    m2, n2 = 6, 40
    Gw = rng.standard_normal((m2, n2)) * np.exp(0.5 * rng.standard_normal((m2, 1)))
    Uw = np.linalg.svd(Gw @ Gw.T)[0]
    HLw = Uw[:, :2] @ Uw[:, :2].T
    ALw = (np.eye(m2) - HLw) + 0.2 * HLw
    SLw = (np.eye(m2) - HLw) + math.sqrt(0.2) * HLw
    W = torch.zeros(m2, n2, requires_grad=True)
    Gt = torch.tensor(Gw)
    opts = {id(W): pp.PlusOptions(target=("soft", torch.tensor(SLw), torch.eye(n2)))}
    plus = pp.KronWhitenPlus([W], opts, preconditioner_init_scale=1.0, preconditioner_max_skew=1.0, lr_params=0.0, lr_preconditioner=0.5, damping=0.0, momentum=0.0, whiten_grad=True)
    note("P4a the fitter's factor structure on the transformed 6×40 signal is (dense, diag)", plus._opts[0].factor_types == ["dense", "diag"], str(plus._opts[0].factor_types))
    for s in range(6000):
        plus.lr_preconditioner = 0.5 if s < 3000 else 0.05
        plus.step(lambda: (W * Gt).sum())
    QL, exprs = plus._states[0]
    X = plus._backward(li.precond_grad_kron(QL, exprs, plus._forward(Gt, plus._opts[0])), plus._opts[0]).numpy()
    check("P4b the mapped-back applied update satisfies X Xᵀ = tr(A_R) A_L (the note's population mode target; TP12a through the class)", rel(X @ X.T, np.trace(np.eye(n2)) * ALw), 1e-8)
    check("P4c the parameter did not move (lr_params = 0), so the fit was on a frozen signal", float(W.abs().max()))

    print("=" * 100)
    print("P5  target = ('hard', U_f, V_f): reduced coordinates preserve the anchor triplets exactly")
    print("=" * 100)
    Wref = torch.tensor(rng.standard_normal((m2, n2)))
    Wp = Wref.clone().requires_grad_(True)
    hard = pp.hard_svd_target(Wref, 2)
    plus_h = pp.KronWhitenPlus([Wp], {id(Wp): pp.PlusOptions(target=hard)}, preconditioner_init_scale=1.0, preconditioner_max_skew=1.0, lr_params=1e-2, lr_preconditioner=0.5, damping=0.0, momentum=0.0)
    note("P5a the fitter's state has the reduced shape (4 × 38) and structure (dense, diag)",
         plus_h.factor_summary()[0] == {"shape": (4,)} or [tuple(q.shape) for q in plus_h._states[0][0][0]] == [(4, 4), (38,)],
         str([tuple(q.shape) for q in plus_h._states[0][0][0]]))
    for _ in range(50):
        plus_h.step(lambda: (Wp * Gt).sum())
    U, S, Vh = torch.linalg.svd(Wref)
    resid = max(float((Wp @ Vh[i] - S[i] * U[:, i]).norm()) for i in range(2)) + max(float((Wp.T @ U[:, i] - S[i] * Vh[i]).norm()) for i in range(2))
    check("P5b after 50 hard-targeted steps the two protected singular triplets of the anchor are unchanged: (W+ΔW) v_i = σ_i u_i, (W+ΔW)ᵀ u_i = σ_i v_i", resid / float(S[0]), 1e-12)
    dW = (Wp - Wref).detach()
    note("P5c the update moved the free block by a measurable amount", float(dW.norm()) > 1e-3, f"‖ΔW‖ = {float(dW.norm()):.3f}")

    print("=" * 100)
    print("P6  the quotient two ways: centered_axis (project after) and a hard target on the horizontal basis (reduced fit)")
    print("=" * 100)
    e, dr = 8, 12
    R = rng.standard_normal((e, dr))
    Wr = torch.zeros(e, dr, requires_grad=True)
    Rt = torch.tensor(R)
    plus_r = pp.KronWhitenPlus([Wr], {id(Wr): pp.PlusOptions(factor_types=["dense", "scalar"], centered_axis=0)},
                               preconditioner_init_scale=1.0, preconditioner_max_skew=1.0, lr_params=0.0, lr_preconditioner=0.5, damping=1e-3, momentum=0.0)
    for s in range(9000):
        plus_r.lr_preconditioner = 0.5 if s < 3000 else (0.05 if s < 6000 else 0.01)
        plus_r.step(lambda: (Wr * Rt).sum())
    QL, exprs = plus_r._states[0]
    U_r = plus_r._backward(li.precond_grad_kron(QL, exprs, plus_r._forward(Rt, plus_r._opts[0])), plus_r._opts[0]).numpy()
    RL = router_left(R)
    check("P6a centered_axis: the fitted update is horizontal, 1ᵀ U = 0", float(np.linalg.norm(np.ones(e) @ U_r) / np.linalg.norm(U_r)))
    check("P6b centered_axis: its direction is the paper's centered left-spectral router map Ψ(D_cD_cᵀ)D_c (damping 1e-3 on the vertical line, 9000 steps)",
          rel(U_r / np.linalg.norm(U_r), RL / np.linalg.norm(RL)), 3e-4)
    w_vert = float(np.linalg.eigvalsh(QL[0][0].numpy()).max())
    note("P6b′ the vertical (shared-shift) direction of the dense factor carries no signal and only the damping keeps it finite, which is why the fit is slow there",
         w_vert > 5, f"largest eigenvalue of the fitted e-factor {w_vert:.1f} against a horizontal block of order 1")
    Sb, _ = np.linalg.qr((np.eye(e) - np.ones((e, e)) / e)[:, : e - 1])
    Wh = torch.zeros(e, dr, requires_grad=True)
    plus_h2 = pp.KronWhitenPlus([Wh], {id(Wh): pp.PlusOptions(factor_types=["dense", "scalar"], target=("hard", torch.tensor(Sb), torch.eye(dr)))},
                                preconditioner_init_scale=1.0, preconditioner_max_skew=1.0, lr_params=0.0, lr_preconditioner=0.5, damping=0.0, momentum=0.0)
    for s in range(6000):
        plus_h2.lr_preconditioner = 0.5 if s < 3000 else 0.05
        plus_h2.step(lambda: (Wh * Rt).sum())
    QL, exprs = plus_h2._states[0]
    U_h = plus_h2._backward(li.precond_grad_kron(QL, exprs, plus_h2._forward(Rt, plus_h2._opts[0])), plus_h2._opts[0]).numpy()
    check("P6c hard target on the horizontal basis: the reduced fit is the paper's router map to machine precision, with no damping and no vertical drift (TP14 through the class)",
          rel(U_h / np.linalg.norm(U_h), RL / np.linalg.norm(RL)), 1e-8)

    print("=" * 100)
    print("P7  klt = (γ, r) on dense factors in the QUAD chart: γ = 0 is Li's residual, γ = 1 full rank is the report's exact KLT error")
    print("=" * 100)
    from klt_quad_core import klt_quad_local_errors
    m_, n_ = 5, 3
    Gk = torch.tensor(rng.standard_normal((m_, n_)))
    P0 = torch.tensor(sym_power(np.cov(rng.standard_normal((m_, 20))) + np.eye(m_), 0.5) * 0.7)
    P1 = torch.tensor(sym_power(np.cov(rng.standard_normal((n_, 20))) + np.eye(n_), 0.5) * 1.3)
    Q0s, Q1s = torch.tensor(sym_power(P0.numpy(), 0.5)), torch.tensor(sym_power(P1.numpy(), 0.5))    # SPD square roots, QUAD's state
    Pg_k = P0 @ Gk @ P1
    R0 = Pg_k @ Pg_k.T - (Gk.numel() / m_) * torch.eye(m_)
    E_theirs = klt_quad_local_errors([Q0s, Q1s], Gk)[0]
    D_full = R0 + 1.0 * pp.top_rank(pp.klt_amplify(Q0s, R0) - R0, m_)
    check("P7a γ = 1, full rank: the module's direction equals klt_quad_core's exact KLT error for the left factor", rel(D_full.numpy(), E_theirs.numpy()), 1e-10)
    D_zero = R0 + 0.0 * pp.top_rank(pp.klt_amplify(Q0s, R0) - R0, 2)
    check("P7b γ = 0: the direction is Li's QUAD residual T − b I", rel(D_zero.numpy(), R0.numpy()))
    D_half = R0 + 0.5 * pp.top_rank(pp.klt_amplify(Q0s, R0) - R0, 1)
    note("P7c γ = 0.5, rank 1: a genuine blend, between the two", 0 < rel(D_half.numpy(), R0.numpy()) < rel(D_full.numpy(), R0.numpy()),
         f"‖D−R‖/‖R‖: half {rel(D_half.numpy(), R0.numpy()):.3f}, full {rel(D_full.numpy(), R0.numpy()):.3f}")
    # the update moves along D: one step of update_quad_plus with klt equals the manual two-sided congruence with D
    QLk, exk = pp.init_kron_plus(Gk, 1.0, ["dense", "dense"])
    QLk[0][0].copy_(Q0s)
    QLk[0][1].copy_(Q1s)
    ell0 = max(float(li.norm_lower_bound_spd(Pg_k @ Pg_k.T)) + Gk.numel() / m_, float(torch.linalg.matrix_norm(D_full, ord=2)) + Gk.numel() / m_)
    a0 = 0.1 / 2 / ell0
    p_manual = Q0s - a0 * (D_full @ Q0s)
    p_manual = p_manual - a0 * (p_manual @ D_full)
    torch.manual_seed(3)
    pp.update_quad_plus(QLk, exk, Gk, lr=0.1, betaL=0.9, damping=0.0, factor_types=["dense", "dense"], klt=(1.0, m_))
    check("P7d one QUAD step with klt = (1, full) is the congruence (I − aD) Q (I − aD) with the report's D and the module's normaliser", rel(QLk[0][0].numpy(), ((p_manual + p_manual.T) / 2).numpy()), 1e-12)

    n_ok = sum(ok for _, ok in RESULTS)
    print("=" * 100)
    print(f"PASSED {n_ok}/{len(RESULTS)}")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
