#!/usr/bin/env python3
"""Static figures for the post "Orthogonal Slowest Descent Is Point-Mass Whitening".

Figure 1  (assets/images/slowest_descent_lambda.png)
  (a) Λ_T/λmax(H) for a constant H: unrotated (flat), per-step slowest-descent
      rotation on i.i.d. and on slowly varying (AR(1)) gradient directions
      (the suite's streams: generator 4 for i.i.d., generator 5 for AR(1))
  (b) the tuned convergence bound R√(Λ_T S_T)/T of Su's rotated certificate
      divided by the unrotated one, per stream, on a 3000-step horizon, and the
      same ratio for the rotated trajectory's own scalar certificate H_t = λmax I
  (c) the 2×2 condition-number law cond(Φ)/cond(G) = max(κ_G/κ_P, κ_P/κ_G)/κ_G

Figure 2  (assets/images/slowest_descent_quadratic.png)
  (a) a Kronecker quadratic: Newton, Su's rotated Newton, exact-polar Muon, GD
  (b) Λ_T/λmax along the rotated-Newton and the Newton trajectories

Numpy + matplotlib; reuses the suite's constructions.  Run:
    python3.13 exp_slowest_descent_figures.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from verify_slowest_descent_identities import (  # noqa: E402
    aligned_sequence, ar1_stream, lam_max, lambda_T_increments, polar,
    slowest_descent_update, spd_with_spectrum, tuned_bound,
)

ASSETS = os.path.join(HERE, "..", "..", "assets", "images")
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG,
        "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "axes.edgecolor": C_TEXT,
        "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "sans-serif", "font.size": 12,
        "grid.color": "#c9c3bb", "grid.linewidth": 0.6,
        "savefig.dpi": 200, "lines.solid_capstyle": "round",
    })
    return plt


def figure_lambda(path: str) -> dict:
    plt = style()
    rng = np.random.default_rng(11917)
    n, T, T3 = 8, 400, 3000
    lam = np.logspace(0, 2, n)
    H = spd_with_spectrum(rng, lam)                      # the suite's H (first draws of generator 11917)
    rng_ar = np.random.default_rng(5)
    streams = {
        "i.i.d. directions": np.random.default_rng(4).standard_normal((T3, n)),
        "AR(1), ρ = 0.99": ar1_stream(rng_ar, T3, n, 0.99),
        "AR(1), ρ = 0.999": ar1_stream(rng_ar, T3, n, 0.999),
    }
    colors = {"i.i.d. directions": C_MUON, "AR(1), ρ = 0.99": C_HYB, "AR(1), ρ = 0.999": C_ADAM}
    Ts = np.arange(1, T + 1)
    # (a) | (b) on top, (c) across the bottom: legible at the blog's ~730 px column
    fig = plt.figure(figsize=(10.0, 8.4))
    gs_ = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs_[0, 0]), fig.add_subplot(gs_[0, 1]), fig.add_subplot(gs_[1, :])]
    out = {}
    ax = axes[0]
    ax.plot(Ts, np.ones(T), color=C_PSGD, lw=2.2, label="unrotated H (any fixed eigenbasis)")
    for name, gs in streams.items():
        Hs = aligned_sequence(gs[:T], H)
        L = np.cumsum(np.r_[lam_max(H), lambda_T_increments(Hs)]) / lam[-1]
        ax.plot(Ts, L, color=colors[name], lw=2.0, label=f"per-step rotation, {name}")
        out[name] = {"lambda_T_over_lammax_400": float(L[-1]), "slope": float(np.polyfit(Ts, L * lam[-1], 1)[0])}
    ax.set_xlabel("T")
    ax.set_ylabel("Λ_T / λmax(H)")
    ax.set_title("(a) Λ_T is not invariant: it grows linearly", fontsize=12.5)
    ax.grid(True, alpha=0.6)
    ax.legend(frameon=False, fontsize=11, loc="upper left")

    ax = axes[1]
    Ts3 = np.arange(1, T3 + 1)
    for name, gs in streams.items():
        b_fixed = tuned_bound([H] * T3, gs)
        b_rot = tuned_bound(aligned_sequence(gs, H), gs)
        ratio = b_rot / b_fixed
        ax.semilogx(Ts3, ratio, color=colors[name], lw=2.0, label=f"Su's certificate, {name}")
        first = int(np.argmax(ratio > 1)) + 1 if np.any(ratio > 1) else None
        out[name].update({"crossing_T": first, "ratio_3000": float(ratio[-1]), "rotated_bound_3000": float(b_rot[-1]), "unrotated_bound_3000": float(b_fixed[-1])})
    gs0 = streams["i.i.d. directions"]
    b_fixed = tuned_bound([H] * T3, gs0)
    b_scalar = tuned_bound([lam[-1] * np.eye(n)] * T3, gs0)
    ax.semilogx(Ts3, b_scalar / b_fixed, color=C_PSGD, lw=2.2, ls="--", label="scalar certificate H_t = λmax I of\nthe same rotated iterates (i.i.d.)")
    out["scalar_certificate_ratio_3000"] = float((b_scalar / b_fixed)[-1])
    ax.axhline(1.0, color=C_TEXT, lw=0.9, ls=":")
    ax.set_xlabel("T")
    ax.set_ylabel("tuned bound, rotated / unrotated")
    ax.set_title("(b) the certificate's bound crosses 1\nand never returns", fontsize=12.5)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(frameon=False, fontsize=11, loc="upper left")

    ax = axes[2]
    kP = np.logspace(0, 5, 400)
    for kG, col in ((3.0, C_ADAM), (10.0, C_HYB), (30.0, C_MUON)):
        ratio = np.maximum(kG / kP, kP / kG) / kG
        ax.loglog(kP, ratio, color=col, lw=2.0, label=f"κ_G = {kG:g}")
        ax.plot([kG ** 2], [1.0], "o", color=col, ms=5)
    ax.axhline(1.0, color=C_PSGD, lw=1.2, ls="--")
    ax.text(1.3, 1.15, "cond(Φ) = cond(G)", fontsize=11, color=C_PSGD)
    ax.set_xlabel("κ_P  (condition number of the preconditioner)")
    ax.set_ylabel("cond(Φ) / cond(G)")
    ax.set_title("(c) 2×2, Q = I: balance only if κ_P ∈ (1, κ_G²)", fontsize=12.5)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_quadratic(path: str) -> dict:
    plt = style()
    rng = np.random.default_rng(7)
    n, m = 10, 6
    A = spd_with_spectrum(rng, np.logspace(0, 2, n))
    B = spd_with_spectrum(rng, np.logspace(0, 1, m))
    Wstar = rng.standard_normal((n, m))
    W0 = Wstar + rng.standard_normal((n, m))
    Ainv, Binv = np.linalg.inv(A), np.linalg.inv(B)

    def loss(W):
        E = W - Wstar
        return 0.5 * float(np.trace(E.T @ A @ E @ B))

    def grad(W):
        return A @ (W - Wstar) @ B

    def rotated(Gm):
        return slowest_descent_update(Ainv, Gm, Binv, sweeps=40)

    def run(update, eta, steps=40, track=False):
        W, ls, Hs = W0.copy(), [loss(W0)], []
        for _ in range(steps):
            Gm = grad(W)
            if track:
                Phi, X, Y, _ = rotated(Gm)
                Hs.append(np.kron(np.linalg.inv(Y.T @ Binv @ Y), np.linalg.inv(X.T @ Ainv @ X)))
                step = Phi
            else:
                step = update(Gm)
            W = W - eta * step
            ls.append(loss(W))
        return np.array(ls), Hs

    l_newton, _ = run(lambda g: Ainv @ g @ Binv, 1.0)
    etas = np.logspace(-2, 0.5, 26)
    e_rot = min(etas, key=lambda e: run(lambda g: rotated(g)[0], e)[0][-1])
    l_rot, Hs_rot = run(None, e_rot, track=True)
    e_muon = min(etas, key=lambda e: run(polar, e)[0][-1])
    l_muon, _ = run(polar, e_muon)
    e_gd = min(np.logspace(-4, -1, 31), key=lambda e: run(lambda g: g, e)[0][-1])
    l_gd, _ = run(lambda g: g, e_gd)
    Hn = np.kron(B, A)
    L_rot = np.cumsum(np.r_[lam_max(Hs_rot[0]), lambda_T_increments(Hs_rot)]) / lam_max(Hn)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6))
    ax = axes[0]
    ks = np.arange(len(l_newton))
    ax.semilogy(ks, np.maximum(l_newton / l_newton[0], 1e-32), color=C_PSGD, lw=2.4, label="Newton, A⁻¹GB⁻¹ (η = 1)")
    ax.semilogy(ks, l_rot / l_rot[0], color=C_MUON, lw=2.0, label=f"rotated Newton (Su), best η = {e_rot:.2f}")
    ax.semilogy(ks, l_muon / l_muon[0], color=C_RMNP, lw=2.0, label=f"exact-polar Muon, best η = {e_muon:.2f}")
    ax.semilogy(ks, l_gd / l_gd[0], color=C_ADAM, lw=2.0, label=f"gradient descent, best η = {e_gd:.3f}")
    ax.set_ylim(1e-12, 2)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss / initial loss")
    ax.set_title("(a) Kronecker quadratic, cond(A) = 100, cond(B) = 10", fontsize=12.5)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(frameon=False, fontsize=11, loc="lower left")
    ax = axes[1]
    ax.plot(np.arange(1, len(L_rot) + 1), L_rot, color=C_MUON, lw=2.0, label="rotated Newton trajectory")
    ax.plot(np.arange(1, len(L_rot) + 1), np.ones(len(L_rot)), color=C_PSGD, lw=2.2, label="Newton (constant B ⊗ A)")
    ax.set_xlabel("iteration")
    ax.set_ylabel("Λ_T / λmax(B ⊗ A)")
    ax.set_title("(b) Λ_T along the actual trajectory", fontsize=12.5)
    ax.grid(True, alpha=0.6)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {"eta_rot": float(e_rot), "eta_muon": float(e_muon), "eta_gd": float(e_gd),
            "final_ratio": {"newton": float(l_newton[-1] / l_newton[0]), "rotated": float(l_rot[-1] / l_rot[0]),
                            "muon": float(l_muon[-1] / l_muon[0]), "gd": float(l_gd[-1] / l_gd[0])},
            "one_step_ratio_rotated_eta1": float(run(lambda g: rotated(g)[0], 1.0, steps=1)[0][-1] / loss(W0)),
            "lambda_T_over_lammax_rot_40": float(L_rot[-1])}


if __name__ == "__main__":
    os.makedirs(ASSETS, exist_ok=True)
    o1 = figure_lambda(os.path.join(ASSETS, "slowest_descent_lambda.png"))
    print("figure 1:", o1)
    o2 = figure_quadratic(os.path.join(ASSETS, "slowest_descent_quadratic.png"))
    print("figure 2:", o2)
