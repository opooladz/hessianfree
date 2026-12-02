"""Figure for the post "KL-Shampoo's Target Is PSGD's Mode Whitening, and the
Inverse-Root Tracker Is QEQ".

kl_root_trackers.png
    Left: six trackers of the Kronecker inverse root on one matrix-normal sample stream,
    from the same isotropic start: psgd.py's QEQ, QUAD, Q0.5EQ1.5, QUAD4P (nominal lr 0.1
    decayed as 0.1/(1 + t/300), no damping), the report's exact KLT-QUAD (vendored core, same
    schedule), and a KL-Shampoo-style covariance EMA (Lin et al. eq. (5), β₂ = 0.05 with the
    same decay, P = S^{-1/2} by eigendecomposition).
    The population mode-whitening residual max(‖E[YYᵀ]/d_b − I‖, ‖E[YᵀY]/d_a − I‖) is the
    audit's validation-ladder test 3: same fixed point, different transients.
    Right: the audit's scope boundary.  On a non-Kronecker population the mode residuals of
    QEQ still vanish while the full whitening residual ‖PCP − I‖ plateaus; on the
    Kronecker population both vanish.

Run:  python src/implementations/exp_kl_root_figures.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

from verify_symmetry_psgd_identities import random_spd, sym_power  # noqa: E402

C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG,
        "axes.edgecolor": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "text.color": C_TEXT, "font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#c9c3bb", "grid.linewidth": 0.6,
        "figure.dpi": 150, "savefig.dpi": 220,
    })
    return plt


def mode_moments(Pa: np.ndarray, Pb: np.ndarray, C: np.ndarray, da: int, db: int):
    """Population E[YYᵀ] and E[YᵀY] for Y = P_a G P_b, vec(G) ~ N(0, C) (column-major vec)."""
    K = np.kron(Pb, Pa)
    CY = K @ C @ K.T
    CY4 = CY.reshape(da, db, da, db, order="F")           # [(i,k),(j,l)] with i + da*k
    EYYt = np.einsum("ikjk->ij", CY4)
    EYtY = np.einsum("ikil->kl", CY4)
    return EYYt, EYtY


def residuals(Pa, Pb, C, da, db):
    EYYt, EYtY = mode_moments(Pa, Pb, C, da, db)
    ra = np.linalg.norm(EYYt / db - np.eye(da)) / math.sqrt(da)
    rb = np.linalg.norm(EYtY / da - np.eye(db)) / math.sqrt(db)
    K = np.kron(Pb, Pa)
    full = np.linalg.norm(K @ C @ K - np.eye(da * db)) / math.sqrt(da * db)
    return max(ra, rb), full


def run_trackers(C: np.ndarray, Chalf: np.ndarray, da: int, db: int, steps: int, every: int, seed: int = 0):
    import torch
    import psgd as li_psgd
    from klt_quad_core import update_kron_klt_quad
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    lr0 = 0.1                                          # nominal rate, decayed as lr0/(1 + t/300) so the stochastic floor falls
    # psgd.py trackers
    proto = torch.zeros(da, db)
    states = {name: li_psgd.init_kron(proto, 1.0, float("inf"), float("inf"), name) for name in ("QEQ", "QUAD", "Q0.5EQ1.5", "QUAD4P")}
    updaters = {"QEQ": li_psgd.update_precond_kron_whiten_qeq, "QUAD": li_psgd.update_precond_kron_whiten_quad,
                "Q0.5EQ1.5": li_psgd.update_precond_kron_whiten_q0p5eq1p5, "QUAD4P": li_psgd.update_precond_kron_whiten_quad4p}
    # exact KLT-QUAD (report's core)
    klt_q = [torch.eye(da), torch.eye(db)]
    klt_L = [torch.zeros(()), torch.zeros(())]
    # KL-Shampoo-style covariance EMA
    Sa, Sb = np.eye(da), np.eye(db)
    beta2 = 0.05
    hist = {k: [] for k in ("QEQ", "QUAD", "Q0.5EQ1.5", "QUAD4P", "exact KLT-QUAD", "KL-Shampoo EMA")}
    hist_full = {"QEQ": []}
    ts = []

    def factors(name):
        Q = states[name][0][0]
        q0, q1 = Q[0].numpy(), Q[1].numpy()
        if name == "QUAD4P":
            return q0, q1
        return q0.T @ q0, q1.T @ q1

    for t in range(steps + 1):
        if t % every == 0:
            ts.append(t)
            for name in states:
                Pa, Pb = factors(name)
                r, full = residuals(Pa, Pb, C, da, db)
                hist[name].append(r)
                if name == "QEQ":
                    hist_full["QEQ"].append(full)
            Pa = (klt_q[0] @ klt_q[0]).numpy()
            Pb = (klt_q[1] @ klt_q[1]).numpy()
            hist["exact KLT-QUAD"].append(residuals(Pa, Pb, C, da, db)[0])
            hist["KL-Shampoo EMA"].append(residuals(sym_power(Sa, -0.5), sym_power(Sb, -0.5), C, da, db)[0])
        if t == steps:
            break
        gvec = Chalf @ g.standard_normal(da * db)
        G = gvec.reshape(da, db, order="F")
        Gt = torch.tensor(G)
        lr = lr0 / (1 + t / 300)
        bt = beta2 / (1 + t / 300)
        for name, upd in updaters.items():
            upd(states[name][0], states[name][1], Gt, lr=lr, betaL=0.9, damping=0.0)
        update_kron_klt_quad(klt_q, klt_L, Gt, lr=lr, beta_l=0.9, damping=0.0, balance=True)
        Sa_new = (1 - bt) * Sa + bt / db * G @ np.linalg.solve(Sb, G.T)
        Sb = (1 - bt) * Sb + bt / da * G.T @ np.linalg.solve(Sa_new, G)
        Sa = Sa_new
    return ts, hist, hist_full


def main():
    plt = style()
    rng = np.random.default_rng(3)
    da, db = 8, 12
    Sa_true = random_spd(rng, da, 1e3)
    Sb_true = random_spd(rng, db, 1e2)
    Ck = np.kron(Sb_true, Sa_true)                     # Kronecker (matrix-normal) population, column-major vec
    v = rng.standard_normal(da * db)
    v /= np.linalg.norm(v)
    Cm = Ck + 0.5 * np.trace(Ck) / (da * db) * np.outer(v, v) * 20   # a rank-one, non-Kronecker perturbation
    steps, every = 3000, 10
    ts, hist_k, full_k = run_trackers(Ck, sym_power(Ck, 0.5), da, db, steps, every)
    _, hist_m, full_m = run_trackers(Cm, sym_power(Cm, 0.5), da, db, steps, every)
    for name, h in hist_k.items():
        print(f"{name:16s} mode residual: start {h[0]:.3f}, at 500 {h[50]:.2e}, at 1500 {h[150]:.2e}, end {h[-1]:.2e}")
    print(f"misspecified: QEQ mode residual end {hist_m['QEQ'][-1]:.2e}, full residual end {full_m['QEQ'][-1]:.3f}; kron full residual end {full_k['QEQ'][-1]:.2e}")

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "legend.fontsize": 11.5})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.2))
    ax = axes[0]
    cols = {"QEQ": C_PSGD, "QUAD": C_HYB, "Q0.5EQ1.5": "#c48a8a", "QUAD4P": C_ADAM, "exact KLT-QUAD": C_MUON, "KL-Shampoo EMA": C_RMNP}
    lss = {"QEQ": "-", "QUAD": "--", "Q0.5EQ1.5": ":", "QUAD4P": "-.", "exact KLT-QUAD": "-", "KL-Shampoo EMA": "-"}
    for name, h in hist_k.items():
        ax.semilogy(ts, h, color=cols[name], ls=lss[name], lw=1.8, label=name)
    ax.set_xlabel("stochastic updates (one sample each)")
    ax.set_ylabel("population mode-whitening residual")
    ax.set_title(r"six trackers of $\Sigma_b^{-1/2}\otimes\Sigma_a^{-1/2}$ on one sample stream" + "\n" + r"(8×12, $\kappa_a=10^3$, $\kappa_b=10^2$)", fontsize=12)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(frameon=False, ncol=2)
    ax = axes[1]
    ax.semilogy(ts, hist_k["QEQ"], color=C_PSGD, lw=1.8, label="Kronecker population: mode residual")
    ax.semilogy(ts, full_k["QEQ"], color=C_PSGD, lw=1.8, ls="--", label="Kronecker population: full ‖PCP − I‖")
    ax.semilogy(ts, hist_m["QEQ"], color=C_MUON, lw=1.8, label="non-Kronecker population: mode residual")
    ax.semilogy(ts, full_m["QEQ"], color=C_MUON, lw=1.8, ls="--", label="non-Kronecker population: full ‖PCP − I‖")
    ax.set_xlabel("stochastic updates")
    ax.set_ylabel("residual (QEQ)")
    ax.set_title("scope boundary: mode whitening ≠ full\nwhitening under misspecification (QEQ)", fontsize=12)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    fig.tight_layout()
    path = os.path.join(OUT, "kl_root_trackers.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
