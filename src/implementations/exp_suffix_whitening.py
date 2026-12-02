#!/usr/bin/env python3
"""Experiments for the "Suffix Whitening is Whitening Squared" post.

E1 (spread ladder): 3-layer linear network, layer-1 gradient stream
    G = J_s^T e x^T with J_s = W3 W2 and white output errors e. The
    functional second moment of a step rule T is S^{1/2} (T S T) S^{1/2}
    with S = E[G G^T] (proportional to J_s^T J_s here). Ladder:
      raw (T = I)                    -> spread(S^2)
      whitening (T = S^{-1/2}, p=1)  -> spread(S)   [unchanged: the theorem]
      outer-only (T = B^{-1/2})      -> spread(S^{1/2} B^{-1/2} S B^{-1/2} S^{1/2})
      nested (T = O P~ O, O=B^{-1/2})-> spread(S^{1/2} B^{-1} S^{1/2})
                                        [= generalized eigenvalue spread of (S, B):
                                         the middle S vanishes: T S T = B^{-1}]
      full Fisher (T = S^{-1}, p=2)  -> 1 (flat)
    where B = truncated-suffix Gram (W2 only) + damping.

E2 (damping floor): rank-deficient suffix; step-energy fraction in ker(J_s)
    for p in {1, 1.5, 2} x relative damping in {2^-8, 2^-4}: the SA9
    odds-squaring mechanism in vivo.

House palette. Exact operators via eigh (the mathematics, not the kernels).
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

rng = np.random.default_rng(11)


def sym_pow(M, p, floor=1e-13):
    w, V = np.linalg.eigh((M + M.T) / 2)
    w = np.maximum(w, floor * w.max())
    return (V * w ** p) @ V.T


def spread(M, tol=1e-10):
    w = np.linalg.eigvalsh((M + M.T) / 2)
    w = w[w > tol * w.max()]
    return w.max() / w.min()


# ------------------------------------------------------------------ E1
def e1_spread_ladder(seeds=8):
    d0, d1, d2, d3 = 24, 32, 36, 40      # full-rank suffix: d3 >= d1
    rows = {k: [] for k in ["raw (T = I)", "whitening (p=1)", "outer only",
                            "nested", "full Fisher (p=2)"]}
    mp_pred = ((np.sqrt(d3) + np.sqrt(d2)) / (np.sqrt(d3) - np.sqrt(d2))) ** 2
    for sd in range(seeds):
        g = np.random.default_rng(100 + sd)
        W2 = g.standard_normal((d2, d1)) / np.sqrt(d1)
        W3 = g.standard_normal((d3, d2)) / np.sqrt(d2)
        Js = W3 @ W2
        S = Js.T @ Js                    # = E[G G^T] up to a constant (SA3)
        lam = 2.0 ** -8 * np.linalg.eigvalsh(W2.T @ W2).max()
        B = W2.T @ W2 + lam * np.eye(d1)  # truncated-suffix Gram, damped
        Sh = sym_pow(S, 0.5)
        O = sym_pow(B, -0.5)
        # ladder entries: functional moment S^{1/2} (T S T) S^{1/2}
        T_white = sym_pow(S, -0.5)
        T_outer = O                       # outer factor alone
        Pt = sym_pow(O @ S @ O, -0.5)     # inner whitener on transformed stream
        T_nest = O @ Pt @ O
        T_fish = sym_pow(S, -1.0)
        for name, T in [("raw (T = I)", np.eye(d1)),
                        ("whitening (p=1)", T_white),
                        ("outer only", T_outer),
                        ("nested", T_nest),
                        ("full Fisher (p=2)", T_fish)]:
            F = Sh @ (T @ S @ T) @ Sh
            rows[name].append(spread(F))
        # verify the theorem inside the experiment: T_nest S T_nest = B^{-1}
        assert np.abs(T_nest @ S @ T_nest - np.linalg.inv(B)).max() < 1e-8
        # and that p=1 leaves the functional moment equal to S exactly
        assert np.abs(Sh @ (T_white @ S @ T_white) @ Sh - S).max() < 1e-7
    names = list(rows)
    means = [np.exp(np.mean(np.log(rows[k]))) for k in names]
    los = [np.exp(np.percentile(np.log(rows[k]), 10)) for k in names]
    his = [np.exp(np.percentile(np.log(rows[k]), 90)) for k in names]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    xs = np.arange(len(names))
    colors = ["#b3a48f", "#4c5159", "#8a6f4d", "#7a3535", "#a05656"]
    ax.bar(xs, means, color=colors, width=0.62,
           yerr=[np.array(means) - np.array(los),
                 np.array(his) - np.array(means)],
           error_kw=dict(ecolor="#12151a", capsize=4, lw=1.2))
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("functional spread  $\\lambda_{\\max}/\\lambda_{\\min}$")
    ax.set_title("Suffix-weighted step whiteness: the ladder "
                 "(3-layer linear, truncation = next matrix only)", fontsize=11)
    for x, mv in zip(xs, means):
        ax.text(x, mv * 1.25, f"{mv:.3g}", ha="center", fontsize=9)
    fig.tight_layout()
    p = os.path.join(OUT, "suffix_spread_ladder.png")
    fig.savefig(p)
    plt.close(fig)
    print("E1 ladder (geo-mean spreads):",
          {k: f"{v:.3g}" for k, v in zip(names, means)})
    nested_val = dict(zip(names, means))["nested"]
    print(f"E1 nested residual = generalized (S,B) spread: measured "
          f"{nested_val:.3g}.  For zero damping, Ritz-value interlacing "
          f"applies; this run is damped, so MP {mp_pred:.3g} is an "
          f"asymptotic reference, not a deterministic bound.")
    print("wrote", p)
    return dict(zip(names, means))


# ------------------------------------------------------------------ E2
def e2_damping_floor(seeds=8):
    d1, d3 = 32, 30                      # mildly rank-deficient: 2 dead dims
    powers = [1.0, 1.5, 2.0]
    dampings = [2.0 ** -8, 2.0 ** -4]
    frac = {(p, lam): [] for p in powers for lam in dampings}
    for sd in range(seeds):
        g = np.random.default_rng(300 + sd)
        Js = g.standard_normal((d3, d1)) / np.sqrt(d1)
        S0 = Js.T @ Js
        w, V = np.linalg.eigh(S0)
        null_mask = w < 1e-10 * w.max()
        for lam_rel in dampings:
            lam = lam_rel * w.max()
            for p in powers:
                wp = (w + lam) ** (-p / 2)
                # step energy fraction in ker(J_s) for isotropic gradients
                f = (wp[null_mask] ** 2).sum() / (wp ** 2).sum()
                frac[(p, lam_rel)].append(f)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.35
    xs = np.arange(len(powers))
    for k, (lam_rel, color) in enumerate([(2.0 ** -8, "#7a3535"),
                                          (2.0 ** -4, "#4c5159")]):
        vals = [np.mean(frac[(p, lam_rel)]) for p in powers]
        ax.bar(xs + (k - 0.5) * width, vals, width, color=color,
               label=f"relative damping $2^{{{int(np.log2(lam_rel))}}}$")
        for x, v in zip(xs + (k - 0.5) * width, vals):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"p = {p:g}" for p in powers])
    ax.set_ylabel("step-energy fraction in ker(suffix)")
    ax.set_title("Off-model (isotropic-gradient) step energy in ker(suffix)",
                 fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p = os.path.join(OUT, "suffix_damping_floor.png")
    fig.savefig(p)
    plt.close(fig)
    for key, v in frac.items():
        print(f"E2 p={key[0]:.1f} damp=2^{int(np.log2(key[1]))}: "
              f"null-energy fraction {np.mean(v):.3f}")
    print("wrote", p)
    return {f"p{p}_d{lam}": float(np.mean(v)) for (p, lam), v in frac.items()}


if __name__ == "__main__":
    e1_spread_ladder()
    e2_damping_floor()
