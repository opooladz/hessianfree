#!/usr/bin/env python3
"""FD-probe budget and trajectory-secant pairs for the post "Where Do the Pairs
Come From?" (posts/where-do-the-pairs-come-from.qmd).

Model.  A cubic-perturbed quadratic in n = 30 dimensions,
    f(θ) = ½ θᵀHθ + (c3/6) Σ θ_i³,  ∇f = Hθ + (c3/2) θ²,
with H = Q diag(logspace(-1, 1, 30)) Qᵀ (‖H‖₂ = 10, condition number 100),
c3 = 0.3 and additive minibatch noise ξ ~ N(0, σ² I), σ = 0.05.

Panel (a), FD probe.  At a fixed θ, 200 probe draws per ε: same-batch FD
error (truncation only, A ε²) and different-batch FD error (A ε² + B/ε²),
with A = (c3/2)² 3n and B = 2σ² n, ε* = (B/A)^{1/4}.  (Unchanged from the
original exp_trek_bcd_figures.fig_d, same generator.)

Panel (b), trajectory secants against the step size.  Heavy-ball SGD
(β = 0.9) from θ0 = 0.1·N(0, I); after a 3000-step burn-in, W = 200
consecutive pairs (δθ_t, δg_t) are collected and Ĥ is fitted by least squares
(Ĥ = argmin Σ‖Ĥ δθ_t − δg_t‖²); the score is ‖Ĥ − H‖_F/‖H‖_F.  Cross-batch
pairs use the gradients the optimizer already computed (batch t+1 minus batch
t); same-batch replay re-evaluates batch t's noise at θ_{t+1}.  The original
seven rates logspace(-4, -1, 7) (5 seeds, generators 50..54) are reproduced
exactly; the sweep is extended to 0.15 .. 0.37, up to the heavy-ball stability
limit 2(1+β)/λmax = 0.38.

Panel (c), window length.  At fixed rates, the same fit on the first W pairs
after burn-in, W ∈ {50, 200, 800, 3200}, 10 seeds (generators 50..59).  If the
pair errors were independent and unbiased the error would fall as 1/√W.

Writes assets/images/trek_fd_pairs.png and trek_fd_pairs.json.
Run: python3.13 exp_where_pairs_secant.py
"""
from __future__ import annotations

import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_CMP, C_ACC = "#7a3535", "#4c5159", "#8a6f4d"
plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
    "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT,
    "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5,
    "font.family": "sans-serif", "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 180, "lines.solid_capstyle": "round",
})

N = 30
C3, SIGMA, BETA = 0.3, 0.05, 0.9
BURN = 3000
LRS_ORIG = list(np.logspace(-4, -1, 7))
LRS_EXT = [0.15, 0.2, 0.25, 0.3, 0.35, 0.37]
W_GRID = [50, 200, 800, 3200]
W_LRS = [0.01, 0.1, 0.35]
SEEDS_LR = list(range(5))
SEEDS_W = list(range(10))


def problem():
    g = np.random.default_rng(4)
    Qe = np.linalg.qr(g.standard_normal((N, N)))[0]
    evals = np.logspace(-1, 1, N)
    H = (Qe * evals) @ Qe.T
    theta = 0.1 * g.standard_normal(N)
    return g, H, theta


def grad(H, th, noise):
    return H @ th + 0.5 * C3 * th ** 2 + noise


def fd_panel(g, H, theta):
    def hess_v(th, v):
        return (H + C3 * np.diag(th)) @ v
    eps_grid = np.logspace(-6, 0, 13)
    errs_same, errs_diff = [], []
    for eps in eps_grid:
        e_s, e_d = 0.0, 0.0
        for _ in range(200):
            v = g.standard_normal(N)
            xi1 = SIGMA * g.standard_normal(N)
            xi2 = SIGMA * g.standard_normal(N)
            target = hess_v(theta, v)
            h_same = (grad(H, theta + eps * v, xi1) - grad(H, theta, xi1)) / eps
            h_diff = (grad(H, theta + eps * v, xi1) - grad(H, theta, xi2)) / eps
            e_s += ((h_same - target) ** 2).sum()
            e_d += ((h_diff - target) ** 2).sum()
        errs_same.append(e_s / 200)
        errs_diff.append(e_d / 200)
    A = (C3 / 2) ** 2 * 3 * N
    B = 2 * SIGMA ** 2 * N
    return eps_grid, errs_same, errs_diff, A, B, (B / A) ** 0.25


def trajectory(H, lr, seed, npairs):
    """Heavy-ball SGD; returns (dθ, dg_cross, dg_replay, diverged, max|θ|) for npairs pairs after burn-in."""
    gg = np.random.default_rng(50 + seed)
    th = 0.1 * gg.standard_normal(N)
    mom = np.zeros(N)
    dth, dgc, dgr = [], [], []
    g_prev = grad(H, th, SIGMA * gg.standard_normal(N))
    th_prev = th.copy()
    maxabs = 0.0
    for t in range(BURN + npairs):
        xi = SIGMA * gg.standard_normal(N)
        gt = grad(H, th, xi)
        if t >= BURN:
            dth.append(th - th_prev)
            dgc.append(gt - g_prev)
            dgr.append(grad(H, th, xi) - grad(H, th_prev, xi))
            maxabs = max(maxabs, float(np.abs(th).max()))
        mom = BETA * mom + gt
        th_prev = th.copy()
        g_prev = gt
        th = th - lr * mom
        if not np.all(np.isfinite(th)) or np.abs(th).max() > 1e6:
            return None, None, None, True, float("inf")
    return np.array(dth), np.array(dgc), np.array(dgr), False, maxabs


def fit_err(H, X, Y):
    Hhat, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return float(np.linalg.norm(Hhat.T - H) / np.linalg.norm(H))


def main():
    g, H, theta = problem()
    eps_grid, errs_same, errs_diff, A, B, eps_star = fd_panel(g, H, theta)
    lam_max = float(np.linalg.eigvalsh(H).max())
    lr_limit = 2 * (1 + BETA) / lam_max

    lr_rows = []
    for lr in LRS_ORIG + LRS_EXT:
        rc, rr, div, mx = [], [], 0, []
        for sd in SEEDS_LR:
            X, Yc, Yr, diverged, maxabs = trajectory(H, lr, sd, 200)
            if diverged:
                div += 1
                continue
            rc.append(fit_err(H, X, Yc))
            rr.append(fit_err(H, X, Yr))
            mx.append(maxabs)
        lr_rows.append({"lr": float(lr), "cross_per_seed": rc, "replay_per_seed": rr, "diverged_seeds": div,
                        "cross_mean": float(np.mean(rc)) if rc else None,
                        "cross_std": float(np.std(rc, ddof=1)) if len(rc) > 1 else None,
                        "replay_mean": float(np.mean(rr)) if rr else None,
                        "max_abs_theta": float(np.max(mx)) if mx else None})
        print(f"lr {lr:.4g}: cross {lr_rows[-1]['cross_mean']}  replay {lr_rows[-1]['replay_mean']}  diverged {div}", flush=True)

    w_rows = []
    for lr in W_LRS:
        per_w = {W: [] for W in W_GRID}
        per_w_r = {W: [] for W in W_GRID}
        for sd in SEEDS_W:
            X, Yc, Yr, diverged, _ = trajectory(H, lr, sd, max(W_GRID))
            if diverged:
                continue
            for W in W_GRID:
                per_w[W].append(fit_err(H, X[:W], Yc[:W]))
                per_w_r[W].append(fit_err(H, X[:W], Yr[:W]))
        means = [float(np.mean(per_w[W])) for W in W_GRID]
        slope = float(np.polyfit(np.log(W_GRID), np.log(means), 1)[0])
        w_rows.append({"lr": lr, "W": W_GRID, "cross_mean": means,
                       "cross_std": [float(np.std(per_w[W], ddof=1)) for W in W_GRID],
                       "replay_mean": [float(np.mean(per_w_r[W])) for W in W_GRID],
                       "cross_loglog_slope": slope, "n_seeds": len(per_w[W_GRID[0]]),
                       "cross_ratio_per_4x_W": [means[i] / means[i + 1] for i in range(len(W_GRID) - 1)]})
        print(f"W sweep lr {lr}: {['%.3f' % m for m in means]}  slope {slope:.3f}", flush=True)

    out = {"protocol": {"n": N, "c3": C3, "sigma": SIGMA, "beta": BETA, "burn_in": BURN, "H_spectrum": "logspace(-1,1,30), generator 4",
                        "lr_sweep_window": 200, "lr_sweep_seeds": SEEDS_LR, "w_sweep_seeds": SEEDS_W,
                        "trajectory_generators": "default_rng(50 + seed)", "lambda_max": lam_max,
                        "heavy_ball_stability_limit": lr_limit, "score": "||Hhat - H||_F / ||H||_F, least-squares fit"},
           "fd": {"eps": [float(e) for e in eps_grid], "same_batch": [float(x) for x in errs_same],
                  "diff_batch": [float(x) for x in errs_diff], "A": A, "B": B, "eps_star": eps_star},
           "lr_sweep": lr_rows, "w_sweep": w_rows}
    json.dump(out, open(os.path.join(OUT, "trek_fd_pairs.json"), "w"), indent=1)

    plot(out)


def plot(out: dict) -> None:
    """Draw trek_fd_pairs.png from the result dict (also used plot-only from the saved JSON)."""
    fd, lr_rows, w_rows = out["fd"], out["lr_sweep"], out["w_sweep"]
    eps_grid = np.array(fd["eps"])
    errs_same, errs_diff = fd["same_batch"], fd["diff_batch"]
    A, B, eps_star = fd["A"], fd["B"], fd["eps_star"]
    lr_limit = out["protocol"]["heavy_ball_stability_limit"]
    W_GRID = w_rows[0]["W"]
    # (a) | (b) on top, (c) across the bottom: legible at the blog's ~730 px column
    fig = plt.figure(figsize=(10.0, 10.4))
    gs_ = fig.add_gridspec(2, 2, height_ratios=(1.25, 1.0))
    ax1, ax2, ax3 = fig.add_subplot(gs_[0, 0]), fig.add_subplot(gs_[0, 1]), fig.add_subplot(gs_[1, :])
    ax1.loglog(eps_grid, errs_same, "o-", color=C_PSGD, label="same batch (truncation only)")
    ax1.loglog(eps_grid, errs_diff, "o-", color=C_CMP, label="different batches")
    ax1.loglog(eps_grid, A * eps_grid ** 2, "--", color=C_PSGD, lw=1.2, label=r"$A\varepsilon^2$")
    ax1.loglog(eps_grid, A * eps_grid ** 2 + B / eps_grid ** 2, "--", color=C_CMP, lw=1.2,
               label=r"$A\varepsilon^2 + B/\varepsilon^2$")
    ax1.axvline(eps_star, color=C_ACC, lw=1.4, ls=":", label=rf"$\varepsilon^* = (B/A)^{{1/4}} = {eps_star:.2f}$")
    ax1.set_xlabel(r"finite-difference step $\varepsilon$")
    ax1.set_ylabel(r"$\mathbb{E}\|h_\varepsilon - Hv\|^2$")
    ax1.set_title("(a) FD-probe noise budget", fontsize=12.5)
    ax1.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    ok = [r for r in lr_rows if r["cross_mean"] is not None]
    lrs = [r["lr"] for r in ok]
    ax2.loglog(lrs, [r["cross_mean"] for r in ok], "o-", color=C_CMP, label="cross-batch pairs (no extra gradient)")
    ax2.loglog(lrs, [r["replay_mean"] for r in ok], "o-", color=C_PSGD, label="same-batch replay (1 extra grad)")
    ax2.axhline(0.3, color=C_ACC, lw=1.2, ls=":", label="30% reference")
    ax2.axvline(lr_limit, color=C_TEXT, lw=1.0, ls="--", alpha=0.6, label=rf"stability limit $2(1+\beta)/\lambda_{{\max}}$")
    ax2.set_xlabel("heavy-ball SGD learning rate")
    ax2.set_ylabel(r"$\|\hat H - H\|_F / \|H\|_F$  (W = 200, 5 seeds)")
    ax2.set_title("(b) trajectory-secant fit error\nvs step size", fontsize=12.5)
    ax2.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    shades = ["#c0736f", C_PSGD, "#3a1a1a"]
    for r, c in zip(w_rows, shades):
        ax3.loglog(r["W"], r["cross_mean"], "o-", color=c, label=f"cross-batch, lr = {r['lr']:g}")
    ref = w_rows[0]["cross_mean"][0] * (np.array(W_GRID) / W_GRID[0]) ** -0.5
    ax3.loglog(W_GRID, ref, "--", color=C_CMP, lw=1.2, label=r"$1/\sqrt{W}$ reference")
    ax3.axhline(0.3, color=C_ACC, lw=1.2, ls=":")
    ax3.set_xlabel("window length W (pairs)")
    ax3.set_ylabel(r"$\|\hat H - H\|_F / \|H\|_F$  (10 seeds)")
    ax3.set_title("(c) cross-batch fit error vs window length", fontsize=12.5)
    lo, hi = ax3.get_ylim()
    ax3.set_ylim(lo, hi * 12)          # headroom so the legend sits above the curves
    ax3.legend(frameon=False, fontsize=11, loc="upper right", ncol=2)
    fig.tight_layout()
    p = os.path.join(OUT, "trek_fd_pairs.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"A={A:.4f} B={B:.4f} eps*={eps_star:.4f}; stability limit {lr_limit:.4f}; wrote {p}")


if __name__ == "__main__":
    import sys
    if "--plot" in sys.argv:   # plot-only from the saved JSON
        plot(json.load(open(os.path.join(OUT, "trek_fd_pairs.json"))))
    else:
        main()
