#!/usr/bin/env python3
"""Figures for the "RMNP is PSGD" post. House palette.

E1 (the symmetry photograph): matrix quadratic with row-diagonal left
   curvature, aligned vs rotated left basis. RMNP's diagonal bet pays off
   only in the aligned basis; Muon and dense one-sided PSGD are
   left-orthogonal-equivariant and don't notice the rotation. Every
   optimizer's lr is tuned per problem (best-of-grid, mean over seeds).
   PSGD's criterion price 2 sqrt(n)(||V||_12 - ||V||_*) is reported for
   both bases: the criterion knows which family suffices before training.

E2 (the price curve): sweep Grams from row-correlated through generic to
   near-diagonal, track the paper's own dominance metric r_avg (their
   Eq. (5); restated as App. B Eq. (10)) against (a) the relative
   criterion price and (b) the relative operator gap between unit
   directions; shade the PER-MATRIX r_avg range they measure on
   GPT-2/LLaMA (their Figs. 4-5 and App. B Figs. 7-10: roughly 2-10;
   global averages r̄_avg sit near 3-6). Also fit the r^{-2} tail slope
   on the near-diagonal branch (r >= 10), where the second-order price
   theorem applies.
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

C_PSGD = "#7a3535"      # dense one-sided PSGD (house rose)
C_PSGD_DIAG = "#b07d7d"  # diagonal one-sided PSGD (light rose)
C_MUON = "#4c5159"      # Muon (house slate)
C_RMNP = "#9299a3"      # RMNP (light slate)

rng = np.random.default_rng(3)


def sym_pow(M, p):
    w, V = np.linalg.eigh((M + M.T) / 2)
    w = np.maximum(w, 1e-13 * w.max())
    return (V * w ** p) @ V.T


def msign(X):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = (s > 1e-12 * s.max()).sum()
    return U[:, :r] @ Vt[:r]


def RN(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-30)


def norm_12(V):
    return np.linalg.norm(V, axis=1).sum()


def norm_nuc(V):
    return np.linalg.svd(V, compute_uv=False).sum()


# ------------------------------------------------------------------ E1
M, N = 32, 48
COND = 100.0
SIGMA0 = 0.6          # noise coupled to curvature: s_i = SIGMA0 * lam_i
STEPS = 2500
FLOOR_WIN = 500       # steady-state floor = mean loss over the last window
BETA = 0.95
SEEDS = 3


def lr_at(t, lr):
    return lr            # fixed lr: the steady-state floor is the quantity


def make_problem(rotated, seed):
    """The SAME problem instance in two bases. Draw (lam, Wstar, U) in a
    fixed order so both branches see identical draws; the rotated branch is
    the aligned instance transported by W -> U W: H -> U H U^T,
    Wstar -> U Wstar, and the noise map xi -> U(s * xi) (same xi stream).
    A left-orthogonal-equivariant optimizer (Muon, dense PSGD) therefore
    produces the EXACT unitarily-paired trajectory; the diagonal family
    cannot. Row curvatures lam (cond COND), noise std s_i = SIGMA0*lam_i
    coupled to curvature — the noise is what the whitening families fight
    over: the diagonal family can only whiten row-aligned noise."""
    g = np.random.default_rng(seed)
    lam = np.logspace(0, np.log10(COND), M)
    lam = lam / lam.mean()
    s = SIGMA0 * lam
    Wstar = g.standard_normal((M, N))
    U = np.linalg.qr(g.standard_normal((M, M)))[0]
    if rotated:
        H = (U * lam) @ U.T
        noise_map = lambda xi: U @ (s[:, None] * xi)
        Wstar = U @ Wstar
    else:
        H = np.diag(lam)
        noise_map = lambda xi: s[:, None] * xi
    return H, noise_map, Wstar


def run(opt, H, noise_map, Wstar, lr, plr, seed):
    """opt in {rmnp, muon, psgd_diag, psgd_dense}. One-sided left
    preconditioning throughout; EMA buffer beta=BETA for all four so the
    ONLY degree of freedom is the linear factor's family (diag vs dense)
    and how the element is produced (closed-form corner vs a minimal
    transcription of Li's online QEQ whitening law — instantaneous
    Lipschitz bound, no damping/balancing — fitted on the same stream it
    preconditions, whose fixed point IS the family's corner). All four
    steps are normalized to ||step||_F = sqrt(M) so directions alone
    differ."""
    g = np.random.default_rng(seed)
    W = np.zeros((M, N))
    buf = np.zeros((M, N))
    q_diag = np.ones(M)
    Q_dense = np.eye(M)
    losses = []
    for t in range(STEPS):
        E = W - Wstar
        loss = 0.5 * np.sum(E * (H @ E))
        losses.append(loss)
        G = H @ E + noise_map(g.standard_normal((M, N)))
        buf = BETA * buf + (1 - BETA) * G
        if opt == "rmnp":
            step = RN(buf)
        elif opt == "muon":
            step = msign(buf)
        elif opt == "psgd_diag":
            # Li's QEQ whitening law, diagonal branch (psgd.py
            # update_precond_kron_whiten_qeq), right factor pinned
            Pg = q_diag[:, None] ** 2 * buf
            term1 = np.sum(Pg * Pg, axis=1)
            ell = term1.max() + N
            q_diag = q_diag * (1 - plr / ell * (term1 - N))
            step = q_diag[:, None] ** 2 * buf
        elif opt == "psgd_dense":
            # Li's QEQ whitening law, matrix branch: dQ = -lr/ell Q(term1 - nI)
            P = Q_dense.T @ Q_dense
            Pg = P @ buf
            term1 = Pg @ Pg.T
            ell = np.linalg.norm(term1, 2) + N
            Q_dense = Q_dense - plr / ell * Q_dense @ (term1 - N * np.eye(M))
            step = (Q_dense.T @ Q_dense) @ buf
        step = step / max(np.linalg.norm(step) / np.sqrt(M), 1e-30)
        W = W - lr_at(t, lr) * step
    return np.array(losses)


def tune(opt, rotated):
    lrs = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    plrs = [0.05, 0.2] if opt.startswith("psgd") else [None]
    best = None
    for lr in lrs:
        for plr in plrs:
            finals = []
            for s in range(SEEDS):
                H, nm, Wstar = make_problem(rotated, 100 + s)
                curve = run(opt, H, nm, Wstar, lr, plr, 200 + s)
                finals.append(np.mean(curve[-FLOOR_WIN:]))
            f = np.mean(finals)
            if not np.isfinite(f):
                continue
            if best is None or f < best[0]:
                best = (f, lr, plr)
    return best


def curves_at(opt, rotated, lr, plr):
    cs = []
    for s in range(SEEDS):
        H, nm, Wstar = make_problem(rotated, 100 + s)
        cs.append(run(opt, H, nm, Wstar, lr, plr, 200 + s))
    return np.mean(cs, axis=0)


def fig_e1():
    opts = [("psgd_dense", "PSGD dense one-sided (online)", C_PSGD),
            ("psgd_diag", "PSGD diag one-sided (online)", C_PSGD_DIAG),
            ("muon", "Muon (msign)", C_MUON),
            ("rmnp", "RMNP (row-norm)", C_RMNP)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    price_txt = {}
    for ax, rotated in zip(axes, [False, True]):
        for key, label, color in opts:
            best = tune(key, rotated)
            c = curves_at(key, rotated, best[1], best[2])
            ax.semilogy(c, color=color, lw=2.0, label=label)
            print(f"E1 {'rot' if rotated else 'aligned':7s} {key:11s} "
                  f"lr={best[1]:g} plr={best[2]} floor={np.mean(c[-FLOOR_WIN:]):.3e}")
        # criterion price of the diagonal family on the noiseless initial
        # gradient of the first seed's instance
        H, nm, Wstar = make_problem(rotated, 100)
        E0 = -Wstar
        V0 = H @ E0
        price = 2 * np.sqrt(N) * (norm_12(V0) - norm_nuc(V0))
        rel = price / (2 * np.sqrt(N) * norm_nuc(V0))
        price_txt[rotated] = rel
        ax.set_title(("aligned basis" if not rotated else "rotated basis")
                     + f"  —  criterion price {100*rel:.1f}%", fontsize=12)
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.4)
    axes[0].set_ylabel("loss")
    axes[0].legend(frameon=False, fontsize=11)
    fig.suptitle("The diagonal bet: same corner, two bases (cond 100, tuned lrs)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    path = os.path.join(OUT, "rmnp_rotation_photograph.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path, "| prices:", price_txt)


# ------------------------------------------------------------------ E2
def r_avg_of(Gm):
    m = Gm.shape[0]
    off = (np.abs(Gm).sum(axis=1) - np.abs(np.diag(Gm))) / (m - 1)
    return np.mean(np.diag(Gm) / off)


def fig_e2():
    m, n = 48, 64
    g = np.random.default_rng(9)
    Z = g.standard_normal((m, n))
    w_dir = g.standard_normal(n)
    w_dir /= np.linalg.norm(w_dir)
    B = np.linalg.qr(g.standard_normal((n, n)))[0]   # right basis
    grams = []
    # branch 1: row-correlated (common component) — r_avg sweeps DOWN to ~1
    for c in np.linspace(0.0, 4.0, 25):
        Vc = (Z + c * np.sqrt(n) * np.outer(np.ones(m), w_dir)) / np.sqrt(1 + c**2)
        grams.append(Vc @ Vc.T)
    # branch 2: diagonal interpolation — r_avg sweeps UP from the generic ~10
    G0 = Z @ Z.T
    D0 = np.diag(np.diag(G0))
    for th in np.linspace(1.0, 0.05, 25):
        grams.append(D0 + th * (G0 - D0))
    rs, prices, gaps = [], [], []
    for Gt in grams:
        if np.linalg.eigvalsh(Gt).min() <= 1e-9:
            continue
        Vt = sym_pow(Gt, 0.5) @ B[:m, :]        # V with Gram exactly Gt
        rs.append(r_avg_of(Gt))
        prices.append((norm_12(Vt) - norm_nuc(Vt)) / norm_nuc(Vt))
        gaps.append(np.linalg.norm(RN(Vt) / np.linalg.norm(RN(Vt)) -
                                   msign(Vt) / np.linalg.norm(msign(Vt))))
    rs, prices, gaps = map(np.array, (rs, prices, gaps))
    order = np.argsort(rs)
    rs, prices, gaps = rs[order], prices[order], gaps[order]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.loglog(rs, prices, color=C_PSGD, lw=2.2,
              label="criterion price  (c*diag − c*dense)/c*dense")
    ax.loglog(rs, gaps, color=C_MUON, lw=2.2,
              label="direction gap  ‖RN − msign‖ (unit dirs)")
    ax.axvspan(2, 10, color="#c9b99a", alpha=0.35, lw=0,
               label="per-matrix r_avg range, GPT-2 / LLaMA (their Figs. 4/7/8)")
    ax.set_xlabel("diagonal-dominance ratio  r_avg   (their Eq. 5)")
    ax.set_ylabel("relative price / gap")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("PSGD's criterion prices the diagonal bet before training",
                 fontsize=12)
    fig.tight_layout()
    path = os.path.join(OUT, "rmnp_price_curve.png")
    fig.savefig(path, bbox_inches="tight")
    # anchors + tail slope for the post
    for target in [2.0, 5.0, 10.0]:
        i = np.argmin(np.abs(rs - target))
        print(f"E2 r_avg≈{rs[i]:.1f}: price={100*prices[i]:.1f}%  gap={100*gaps[i]:.1f}%")
    tail = rs >= 10.0
    tail_slope = np.polyfit(np.log(rs[tail]), np.log(prices[tail]), 1)[0]
    band = (rs >= 2.0) & (rs <= 10.0)
    band_slope = np.polyfit(np.log(rs[band]), np.log(prices[band]), 1)[0]
    print(f"E2 price tail slope (r>=10): {tail_slope:.2f}; "
          f"measured-band slope (2<=r<=10): {band_slope:.2f}")
    print("saved", path)


if __name__ == "__main__":
    fig_e2()
    fig_e1()
