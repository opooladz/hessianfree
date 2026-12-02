#!/usr/bin/env python3
"""Figures for suffix-trek Posts B, C, D. Protocols follow the wave-1
verification agents' scripts (scratchpad sb2/sc3/d1/d2), re-implemented
compactly with house palette. All numpy float64.

B: probe-variance figure — with the gradient contribution A held fixed,
   k * Var(the conditional probe contribution) is constant (the 1/k law),
   while analytic B has zero conditional probe variance.  The right panel
   uses Gaussian gradients and Gaussian probes; matching fourth-order laws,
   not covariance alone, makes the removed share exactly half at its fixed
   point.
C: conditioning bars — cond(H), Frobenius-nearest Kron (worse than nothing),
   criterion-optimal Kron, QSigmaQ (exactly 1).
D: delegated to exp_where_pairs_secant.py (FD-probe budget, trajectory-secant
   fit error vs lr and vs window length).
"""
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

C_BG, C_TEXT = "#e8e4df", "#12151a"
plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
    "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT,
    "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5,
    "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 180, "lines.solid_capstyle": "round",
})

rng = np.random.default_rng(23)


def sym_pow(M, p):
    w, V = np.linalg.eigh((M + M.T) / 2)
    w = np.maximum(w, 1e-13 * w.max())
    return (V * w ** p) @ V.T


def rand_spd(d, cond=10.0, g=None):
    g = g or rng
    Q = np.linalg.qr(g.standard_normal((d, d)))[0]
    w = np.logspace(0, np.log10(cond), d)
    return (Q * (w / w.mean())) @ Q.T


# ------------------------------------------------------------------ B
def fig_b(N=4000):
    m, n = 8, 6
    gq = np.random.default_rng(5)
    Q0 = np.triu(gq.standard_normal((m, m))) + 3 * np.eye(m)
    Q1 = np.triu(gq.standard_normal((n, n))) + 3 * np.eye(n)
    U = gq.standard_normal((m, n))
    A_ = Q0 @ U @ Q1.T
    AAt = A_ @ A_.T
    Q0i, Q1i = np.linalg.inv(Q0), np.linalg.inv(Q1)
    BBt_an = np.linalg.norm(Q1i) ** 2 * (Q0i.T @ Q0i)

    def D_stoch(k):
        acc = np.zeros((m, m))
        for _ in range(k):
            V = rng.standard_normal((m, n))
            Bm = Q0i.T @ V @ Q1i
            acc += Bm @ Bm.T
        return np.triu(AAt - acc / k)

    ks = [1, 2, 4, 8]
    kvar = []
    for k in ks:
        samples = np.array([D_stoch(k) for _ in range(N)])
        v = samples.var(axis=0).sum()
        kvar.append(k * v)
    # variance split: generic state vs whitening fixed point (U resampled)
    def split(fixed_point):
        gs = np.random.default_rng(9)
        Sl = rand_spd(m, 20, gs)
        Sr = rand_spd(n, 20, gs)
        if fixed_point:
            q0 = sym_pow(sym_pow(Sl, -0.5), 0.5)   # Q0^T Q0 = Sl^{-1/2}
            q1 = sym_pow(sym_pow(Sr, -0.5), 0.5)
        else:                                       # unadapted: Q = 0.3 I
            q0 = 0.3 * np.eye(m)
            q1 = 0.3 * np.eye(n)
        Lc, Rc = np.linalg.cholesky(Sl), np.linalg.cholesky(Sr)
        q0i, q1i = np.linalg.inv(q0), np.linalg.inv(q1)
        DA, DB = [], []
        for _ in range(N):
            Gs = Lc @ rng.standard_normal((m, n)) @ Rc.T
            V = rng.standard_normal((m, n))
            Am = q0 @ Gs @ q1.T
            Bm = q0i.T @ V @ q1i
            DA.append(np.triu(Am @ Am.T))
            DB.append(np.triu(Bm @ Bm.T))
        vA = np.array(DA).var(axis=0).sum()
        vB = np.array(DB).var(axis=0).sum()
        return vA, vB

    vA_g, vB_g = split(False)
    vA_f, vB_f = split(True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.4))
    ax1.bar([str(k) for k in ks], kvar, color="#4c5159", width=0.55)
    ax1.axhline(0, color="#7a3535", lw=2.4, label="analytic B: zero probe variance")
    ax1.set_ylim(0, 1.3 * max(kvar))     # headroom for the legend above the bars
    ax1.legend(frameon=False, fontsize=11, loc="upper center")
    ax1.set_xlabel("probes averaged, $k$")
    ax1.set_ylabel(r"$k \cdot \mathrm{Var}(\mathrm{probe\ term}\mid A)$")
    ax1.set_title("conditional 1/k law with A fixed;\nanalytic B has zero probe variance",
                  fontsize=12)
    labels = ["unadapted state\n($Q \\propto I$, B dominates)", "whitening\nfixed point"]
    fracs = [vB_g / (vA_g + vB_g), vB_f / (vA_f + vB_f)]
    ax2.bar(labels, fracs, color=["#8a6f4d", "#7a3535"], width=0.5)
    ax2.axhline(0.5, color="#12151a", lw=1.0, ls=":")
    for i, f in enumerate(fracs):
        ax2.text(i, f + 0.02, f"{f:.3f}", ha="center", fontsize=11)
    ax2.set_ylim(0, 1.15)                # room for the bar labels below the title
    ax2.set_ylabel("share of update variance removed")
    ax2.set_title("Gaussian controlled protocol; at the fixed point\n"
                  "matching fourth moments give exactly half",
                  fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUT, "trek_analytic_b_variance.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"B: k*Var = {[f'{v:.1f}' for v in kvar]}; removed share "
          f"generic {fracs[0]:.3f}, fixed point {fracs[1]:.3f}; wrote {p}")


# ------------------------------------------------------------------ C
def _kron_fits(H, d1, d2):
    def sp(M, p):
        return sym_pow(M, p)
    Hinv = np.linalg.inv(H)
    Rear = Hinv.reshape(d1, d2, d1, d2).transpose(0, 2, 1, 3).reshape(
        d1 * d1, d2 * d2)
    Uv, sv, Vv = np.linalg.svd(Rear)
    K1 = (np.sqrt(sv[0]) * Uv[:, 0]).reshape(d1, d1)
    K2 = (np.sqrt(sv[0]) * Vv[0]).reshape(d2, d2)
    K1, K2 = (K1 + K1.T) / 2, (K2 + K2.T) / 2
    if np.linalg.eigvalsh(K1).min() < 0:
        K1, K2 = -K1, -K2
    P_fro = np.kron(K1, K2)
    H2 = H @ H
    H2r = H2.reshape(d1, d2, d1, d2)
    Ka, Kb = np.eye(d1), np.eye(d2)
    for _ in range(80):
        M1 = np.einsum("acbd,dc->ab", H2r, Kb)
        Ka = np.sqrt(np.trace(np.linalg.inv(Kb))) * sp(M1, -0.5)
        M2 = np.einsum("acbd,ba->cd", H2r, Ka)
        Kb = np.sqrt(np.trace(np.linalg.inv(Ka))) * sp(M2, -0.5)
    return P_fro, np.kron(Ka, Kb)


def ldl_rearrangement_ratio(Hinv, d1, d2, lower=False):
    """H^{-1} = U^T S U with U unit upper (lower=False) or unit lower
    (lower=True) triangular is unique. A Kronecker triangular Q = T1 (x) T2
    with diagonal Sigma can represent H^{-1} only if U is itself a Kronecker
    product (Q = diag(Q) * unit part, and the unit part of T1 (x) T2 is the
    Kronecker product of the unit parts). Returns sigma2/sigma1 of the Van
    Loan rearrangement of U (0 iff U is an exact Kronecker product)."""
    n = d1 * d2
    J = np.eye(n)[::-1] if lower else np.eye(n)
    # J reverses the index order; J = J_{d1} (x) J_{d2} preserves Kron form
    R = np.linalg.cholesky(J @ Hinv @ J).T          # J Hinv J = R^T R
    U = R / np.diag(R)[:, None]                     # unit upper triangular
    U = J @ U @ J                                   # back: unit lower if J
    Rear = U.reshape(d1, d2, d1, d2).transpose(0, 2, 1, 3).reshape(
        d1 * d1, d2 * d2)
    sv = np.linalg.svd(Rear, compute_uv=False)
    return float(sv[1] / sv[0])


def _fit_rows(H, d1, d2):
    """Fitted Q^T Sigma Q rows (exact Newton statistics) via
    exp_trek_qsq_fit: triangular Kron Q (Cholesky start + 4 random
    restarts, best criterion kept) and dense Kron Q (eigenbasis start)."""
    import torch
    from scipy.optimize import minimize
    import exp_trek_qsq_fit as F
    Ht = torch.from_numpy(H)
    H4 = Ht.reshape(d1, d2, d1, d2)
    Sh4 = (Ht @ Ht).reshape(d1, d2, d1, d2)
    trH = float(np.trace(H))
    K1, K2 = F.kron_fit(Sh4, None, d1, d2)
    m1 = torch.triu(torch.ones(d1, d1))
    m2 = torch.triu(torch.ones(d2, d2))

    def crit(x):
        xt = torch.from_numpy(x).requires_grad_(True)
        A1 = xt[:d1 * d1].reshape(d1, d1) * m1
        A2 = xt[d1 * d1:].reshape(d2, d2) * m2
        a, b = F.ab_terms(Sh4, None, A1, A2)
        v = (a * b).sqrt().sum() / trH
        g, = torch.autograd.grad(v, xt)
        return float(v), g.numpy().copy()

    starts = [np.concatenate([np.linalg.cholesky(K1.numpy()).T.ravel(),
                              np.linalg.cholesky(K2.numpy()).T.ravel()])]
    gr = np.random.default_rng(0)
    for _ in range(4):
        starts.append(np.concatenate([
            (np.eye(d1) + 0.3 * np.triu(gr.standard_normal((d1, d1)))).ravel(),
            (np.eye(d2) + 0.3 * np.triu(gr.standard_normal((d2, d2)))).ravel()]))
    fits = [minimize(crit, x0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=3000, ftol=0, gtol=1e-12))
            for x0 in starts]
    best = min(fits, key=lambda r: r.fun)
    A1 = torch.from_numpy(best.x[:d1 * d1]).reshape(d1, d1) * m1
    A2 = torch.from_numpy(best.x[d1 * d1:]).reshape(d2, d2) * m2
    tri = F.evaluate(H4, trH, d1, d2, A1, A2,
                     F.sigma_star(Sh4, None, A1, A2))
    spread = float(max(r.fun for r in fits) - min(r.fun for r in fits))
    Ss1, Ss2 = F.sym_pow_t(K1, 0.5), F.sym_pow_t(K2, 0.5)
    A1, A2, _ = F.fit_q(Sh4, None, Ss1, Ss2, "sym", 3000)
    sym = F.evaluate(H4, trH, d1, d2, A1, A2,
                     F.sigma_star(Sh4, None, A1, A2))
    _, U1 = torch.linalg.eigh(K1)
    _, U2 = torch.linalg.eigh(K2)
    A1, A2, _ = F.fit_q(Sh4, None, U1.T.contiguous(), U2.T.contiguous(),
                        False, 300)
    dense = F.evaluate(H4, trH, d1, d2, A1, A2,
                       F.sigma_star(Sh4, None, A1, A2))
    return tri, dense, sym, spread


def fig_c(n_shuffles=5):
    import json
    d1, d2 = 4, 5
    conds = {"fro": [], "opt": [], "qsq": [], "tri_fit": [], "sym_fit": [],
             "dense_fit": []}
    rear = {"upper": [], "lower": []}
    excess = {"tri_fit": [], "sym_fit": [], "dense_fit": []}
    restart_spread = []
    for sd in range(n_shuffles):
        g = np.random.default_rng(3 + sd)
        R1 = np.linalg.qr(g.standard_normal((d1, d1)))[0]
        R2 = np.linalg.qr(g.standard_normal((d2, d2)))[0]
        Rk = np.kron(R1, R2)
        D = np.logspace(0, 2, d1 * d2)
        g.shuffle(D)
        H = Rk @ np.diag(D) @ Rk.T

        def cond_precond(P):
            Ph = sym_pow(P, 0.5)
            return np.linalg.cond(Ph @ H @ Ph)

        P_fro, P_opt = _kron_fits(H, d1, d2)
        P_qsq = Rk @ np.diag(1.0 / D) @ Rk.T
        conds["fro"].append(cond_precond(P_fro))
        conds["opt"].append(cond_precond(P_opt))
        conds["qsq"].append(cond_precond(P_qsq))
        Hinv = np.linalg.inv(H)
        rear["upper"].append(ldl_rearrangement_ratio(Hinv, d1, d2))
        rear["lower"].append(ldl_rearrangement_ratio(Hinv, d1, d2, True))
        tri, dense, sym, spread = _fit_rows(H, d1, d2)
        conds["sym_fit"].append(sym[0])
        excess["sym_fit"].append(sym[1])
        conds["tri_fit"].append(tri[0])
        conds["dense_fit"].append(dense[0])
        excess["tri_fit"].append(tri[1])
        excess["dense_fit"].append(dense[1])
        restart_spread.append(spread)
    # control: exactly-Kron H must give cond 1 for the alternation
    gc = np.random.default_rng(3)
    R1 = np.linalg.qr(gc.standard_normal((d1, d1)))[0]
    R2 = np.linalg.qr(gc.standard_normal((d2, d2)))[0]
    Hk = np.kron(R1 @ np.diag(np.logspace(0, 1, d1)) @ R1.T,
                 R2 @ np.diag(np.logspace(0, 1, d2)) @ R2.T)
    _, P_ctrl = _kron_fits(Hk, d1, d2)
    Pc = sym_pow(P_ctrl, 0.5)
    ctrl = np.linalg.cond(Pc @ Hk @ Pc)
    print(f"C control (Kron H): alternation cond = {ctrl:.6f} (must be ~1)")
    Hk_inv = np.linalg.inv(Hk)
    rear_ctrl = (ldl_rearrangement_ratio(Hk_inv, d1, d2),
                 ldl_rearrangement_ratio(Hk_inv, d1, d2, True))
    print("C triangular-Q rearrangement sigma2/sigma1: upper "
          + ", ".join(f"{x:.3f}" for x in rear["upper"]) + "; lower "
          + ", ".join(f"{x:.3f}" for x in rear["lower"])
          + f"; Kron control {rear_ctrl[0]:.1e}, {rear_ctrl[1]:.1e}")
    print("C fitted QSQ cond: triangular "
          + ", ".join(f"{x:.1f}" for x in conds["tri_fit"]) + "; symmetric "
          + ", ".join(f"{x:.1f}" for x in conds["sym_fit"]) + "; dense "
          + ", ".join(f"{x:.6f}" for x in conds["dense_fit"])
          + f"; tri restart spread max {max(restart_spread):.1e}")
    vals = [100.0, float(np.median(conds["fro"])),
            float(np.median(conds["opt"])),
            float(np.median(conds["tri_fit"])),
            float(np.median(conds["sym_fit"])),
            float(np.median(conds["dense_fit"])),
            float(np.median(conds["qsq"]))]
    rng_txt = (f"fro {min(conds['fro']):.0f}-{max(conds['fro']):.0f}, "
               f"opt {min(conds['opt']):.0f}-{max(conds['opt']):.0f}")
    print("C ranges over shuffles:", rng_txt)
    names = ["no preconditioner\n(cond H)", "Frobenius-nearest\nKron",
             "criterion-optimal\nKron",
             "$Q^\\top\\Sigma Q$ fitted,\ntriangular $Q$",
             "$Q^\\top\\Sigma Q$ fitted,\nsymmetric $Q$",
             "$Q^\\top\\Sigma Q$ fitted,\ndense $Q$",
             "$Q^\\top\\Sigma Q$\n(oracle)"]
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    colors = ["#b3a48f", "#8a6f4d", "#4c5159", "#9b8ba5", "#9b8ba5",
              "#a05656", "#7a3535"]
    ax.bar(names, vals, color=colors, width=0.6)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_yscale("log")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.2, f"{v:.3g}", ha="center", fontsize=10)
    ax.set_ylabel(r"cond$(P^{1/2} H P^{1/2})$")
    ax.set_title("Kron basis, non-Kron spectrum ($n=20$): median over 5 "
                 "shuffled spectra", fontsize=11)
    fig.tight_layout()
    p = os.path.join(OUT, "trek_qsq_conditioning.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"C: conds = {[f'{v:.3g}' for v in vals]}; wrote {p}")
    jp = os.path.join(OUT, "trek_qsq_conditioning.json")
    with open(jp, "w") as f:
        json.dump(dict(
            protocol=dict(d1=d1, d2=d2, shuffles=n_shuffles,
                          seeds="default_rng(3+i)",
                          spectrum="logspace(0,2,20) shuffled",
                          fit="exact Newton statistics (Sh=H^2, Sv=I); "
                              "triangular: best of Cholesky start + 4 "
                              "random restarts, L-BFGS"),
            cond=conds, crit_excess=excess, rearrangement_ratio=rear,
            rearrangement_kron_control=rear_ctrl,
            kron_control_cond=float(ctrl),
            tri_restart_spread=restart_spread, medians=vals), f, indent=1)
    print(f"  wrote {jp}")


# ------------------------------------------------------------------ D
def fig_d():
    """Post D's figure (trek_fd_pairs.png) and its JSON are now produced by
    exp_where_pairs_secant.py, which reproduces the original FD panel and
    seven-rate secant sweep exactly and extends the sweep to the heavy-ball
    stability limit and over the window length W."""
    import exp_where_pairs_secant
    exp_where_pairs_secant.main()


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["b", "c", "d"]   # e.g. `python ... c`
    if "b" in which:
        fig_b()
    if "c" in which:
        fig_c()
    if "d" in which:
        fig_d()
