#!/usr/bin/env python3
"""Figures for "Symmetry-Compatible Optimizers Are a PSGD Family Choice".

1. symmetry_psgd_flow.png — three panels on one frozen 256×16 matrix with
   heterogeneous row scales:
   (a) Li's shipped Kron whitening flow at his default dial (diagonal factor
       on the long side, dense on the short side) converging to the
       balanced-Stiefel fixed point;
   (b) the paper's hybrid update as sweep 1 of the diag⊗dense alternation,
       both orders, measured as projector distance to that fixed point;
   (c) equivariance gaps of each map under the LPRO transport (row
       permutation × right rotation) and under a generic left rotation.
2. symmetry_psgd_price_ladder.png — the criterion price of each family on
   synthetic Zipf embedding gradients, as excess over the dense⊗dense floor,
   versus Zipf exponent and versus batch size.

Everything is double precision on CPU; nothing here is a training result.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
sys.path.insert(0, HERE)

from verify_symmetry_psgd_identities import (  # noqa: E402
    family_values, hyb_rn_rs, hyb_rs_rn, ideal_alternation, leverage_cv, perm_matrix,
    polar, price, psgd_fit, random_orth, rel, rightspec_map, rownorm_map, rownorms,
    sym_inv_sqrt, vec, whiteness_residuals, zipf_embedding_gradient,
)

C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM = "#7a3535", "#4c5159", "#9299a3", "#b8a06a"
C_PSGD2 = "#a05656"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG,
        "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5,
        "font.family": "sans-serif", "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 180, "lines.solid_capstyle": "round",
    })
    return plt


def fig_flow() -> None:
    rng = np.random.default_rng(7)
    v, d = 256, 16
    D = rng.standard_normal((v, d)) * np.exp(1.0 * rng.standard_normal((v, 1)))

    # (a) Li's flow on the frozen matrix
    Pg, dims, _, hist = psgd_fit(D, max_skew=1.0, steps=4000, trace=True)
    assert dims == ["diag", "dense"], dims
    steps = [s for s, _ in hist]
    res = [max(whiteness_residuals(pg)) for _, pg in hist]
    cv = [leverage_cv(pg) for _, pg in hist]
    U_inf = Pg / math.sqrt(v)
    P_inf = U_inf @ U_inf.T

    # (b) sweeps of the two hybrid orders, projector distance to the fixed point
    ks = list(range(1, 31))
    gap_rn_rs, gap_rs_rn = [], []
    for k in ks:
        Ua = ideal_alternation(D, k, "rn_rs")
        Ub = polar(ideal_alternation(D, k, "rs_rn"))
        gap_rn_rs.append(rel(Ua @ Ua.T, P_inf))
        gap_rs_rn.append(rel(Ub @ Ub.T, P_inf))

    # (c) equivariance gaps under LPRO transport vs a generic left rotation
    Pv = perm_matrix(rng, v)
    Rd = random_orth(rng, d)
    Qv = random_orth(rng, v)
    eps_row = 1e-8
    maps = {
        "row-norm": lambda m: rownorm_map(m, eps_row),
        "hybrid": lambda m: hyb_rn_rs(m, eps_row, 0.0),
        "right-spectral": lambda m: rightspec_map(m, 0.0),
    }
    lpro, rot = [], []
    for f in maps.values():
        lpro.append(rel(f(Pv @ D @ Rd.T), Pv @ f(D) @ Rd.T))
        rot.append(rel(f(Qv @ D), Qv @ f(D)))
    Pg_T, _, _, _ = psgd_fit(Pv @ D @ Rd.T, max_skew=1.0, steps=4000)
    Pg_Q, _, _, _ = psgd_fit(Qv @ D, max_skew=1.0, steps=4000)
    lpro.append(rel(Pg_T, Pv @ Pg @ Rd.T))
    rot.append(rel(Pg_Q, Qv @ Pg))
    labels = list(maps.keys()) + ["psgd.py fit\n(default dial)"]

    plt = style()
    # (a) | (b) on top, (c) across the bottom: legible at the blog's ~730 px column
    fig = plt.figure(figsize=(10.0, 8.8))
    gs_ = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs_[0, 0]), fig.add_subplot(gs_[0, 1]), fig.add_subplot(gs_[1, :])]
    ax = axes[0]
    ax.semilogy(steps, res, color=C_PSGD, lw=2.0, label="whiteness residual of Pg")
    ax.semilogy(steps, cv, color=C_MUON, lw=2.0, label="leverage CV of Pg")
    ax.set_xlabel("Li's Kron whitening update step\n(frozen 256×16 signal)")
    ax.set_ylabel("residual")
    ax.set_title("(a) psgd.py at its default dial:\ndiag(256) ⊗ dense(16)", fontsize=12.5)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(frameon=False, fontsize=11)

    ax = axes[1]
    ax.semilogy(ks, gap_rn_rs, color=C_PSGD, lw=2.0, marker="o", ms=3.5, label="row-norm → right-spectral order")
    ax.semilogy(ks, gap_rs_rn, color=C_MUON, lw=2.0, marker="s", ms=3.5, label="right-spectral → row-norm order")
    ax.annotate("sweep 1 = HybridPolarGradM", xy=(1, gap_rn_rs[0]), xytext=(4.5, gap_rn_rs[0] * 1.6),
                fontsize=11, va="bottom", arrowprops=dict(arrowstyle="->", color=C_TEXT, lw=0.8))
    ax.set_xlabel("alternation sweeps\n(Aurora's ideal map)")
    ax.set_ylabel("projector distance to Li's fixed point")
    ax.set_title("(b) the hybrid is sweep 1;\nthe sweeps converge to (a)", fontsize=12.5)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(frameon=False, fontsize=11, loc="upper right", bbox_to_anchor=(1.03, 0.84), handlelength=1.2)

    ax = axes[2]
    xs = np.arange(len(labels))
    w = 0.36
    ax.bar(xs - w / 2, np.maximum(lpro, 1e-17), w, color=C_PSGD, label="row permutation × right rotation (LPRO)")
    ax.bar(xs + w / 2, np.maximum(rot, 1e-17), w, color=C_MUON, label="generic left rotation")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 3.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("relative equivariance gap")
    ax.set_title("(c) the symmetry group is the family's invariance group", fontsize=12.5)
    ax.grid(True, which="major", axis="y", alpha=0.4)
    ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    path = os.path.join(OUT, "symmetry_psgd_flow.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)
    print(f"  final whiteness residual {res[-1]:.2e}, leverage CV {cv[-1]:.2e}; "
          f"sweep-1 projector gaps {gap_rn_rs[0]:.3f}/{gap_rs_rn[0]:.3f}; "
          f"LPRO gaps {['%.1e' % g for g in lpro]}, rotation gaps {['%.2f' % g for g in rot]}")


def fig_price() -> None:
    v, d = 2048, 32
    seeds = range(5)
    zipfs = [0.8, 1.0, 1.2, 1.4, 1.6]
    batches = [128, 256, 512, 1024, 2048]

    def hybrid_price_cheap(xs):
        """price(B ⊗ A) without forming the Kronecker product:
        tr(P Σ) = tr(A X B Xᵀ), tr(P⁻¹) = tr(A⁻¹) tr(B⁻¹)."""
        A1 = 1.0 / rownorms(xs)
        B1 = sym_inv_sqrt(xs.T @ (A1[:, None] ** 2 * xs))
        t1 = float(np.trace((A1[:, None] * xs) @ B1 @ xs.T))
        t2 = float(np.sum(1.0 / A1) * np.trace(np.linalg.inv(B1)))
        return 2.0 * math.sqrt(t1 * t2)

    def ladder_cheap(x):
        xs = x[rownorms(x) > 0]
        fv = family_values(xs, k=300, rows=x.shape[0])   # every family priced on the full v × d block
        f4 = fv["F4_dense_dense"]
        return (np.array([fv["F1_right_dense"], fv["F2_row_diag"], fv["F3_diag_dense"], hybrid_price_cheap(xs)]) / f4 - 1.0,
                xs.shape[0])

    rows_z = np.zeros((len(zipfs), len(seeds), 4))
    supp_z = np.zeros((len(zipfs), len(seeds)))
    for i, z in enumerate(zipfs):
        for j, sd in enumerate(seeds):
            rng = np.random.default_rng(100 * sd + i)
            rows_z[i, j], supp_z[i, j] = ladder_cheap(zipf_embedding_gradient(rng, v, d, 1024, zipf=z, cond=50.0))
    rows_b = np.zeros((len(batches), len(seeds), 4))
    supp_b = np.zeros((len(batches), len(seeds)))
    for i, b in enumerate(batches):
        for j, sd in enumerate(seeds):
            rng = np.random.default_rng(1000 * sd + i)
            rows_b[i, j], supp_b[i, j] = ladder_cheap(zipf_embedding_gradient(rng, v, d, b, zipf=1.1, cond=50.0))

    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6))
    names = ["right-spectral (RightPolarGradM / Muon on tall)", "row-norm (RowNormM / RMNP)",
             "hybrid one sweep (HybridPolarGradM)", "diag⊗dense argmin (Li's default family, converged)"]
    order = [0, 1, 3, 2]
    cols = [C_MUON, C_RMNP, C_ADAM, C_PSGD]
    axes[1].set_xscale("log")
    for ax, rows, xs_, xlab, supp in ((axes[0], rows_z, zipfs, "Zipf exponent (batch 1024)", supp_z),
                                      (axes[1], rows_b, batches, "batch size (Zipf 1.1)", supp_b)):
        for idx, nm, col in zip(order, names, cols):
            m = 100 * rows[:, :, idx].mean(1)
            s = 100 * rows[:, :, idx].std(1)
            ax.plot(xs_, m, color=col, lw=2.0, marker="o", ms=3.5, label=nm)
            ax.fill_between(xs_, m - s, m + s, color=col, alpha=0.12, lw=0)
        ax.axhline(0, color=C_TEXT, lw=0.8, ls="--", alpha=0.6)
        ax.set_xlabel(xlab)
        ax.set_ylabel("criterion price above\nthe dense⊗dense floor (%)")
        ax.grid(True, alpha=0.4)
        ax2 = ax.twiny()
        ax2.set_xscale(ax.get_xscale())
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(xs_)
        ax2.set_xticklabels([f"{int(sm)}" for sm in supp.mean(1)], fontsize=11)
        ax2.set_xlabel("support rows s (tokens present), d = 32", fontsize=11)
        ax2.xaxis.set_minor_formatter(plt.NullFormatter())
        ax2.spines["top"].set_visible(True)
        ax2.tick_params(axis="x", colors=C_TEXT)
    axes[1].set_xticks(batches)
    axes[1].set_xticklabels([str(b) for b in batches])
    axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=11, loc="lower center", ncol=2)
    fig.suptitle("Pricing the family choice before training:\nsynthetic Zipf embedding gradients (5 seeds, ±1 sd)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    path = os.path.join(OUT, "symmetry_psgd_price_ladder.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)
    for i, z in enumerate(zipfs):
        print(f"  zipf {z}: support {supp_z[i].mean():.0f} rows; % above floor  right-spectral {100*rows_z[i,:,0].mean():.0f}, "
              f"row-norm {100*rows_z[i,:,1].mean():.0f}, hybrid sweep {100*rows_z[i,:,3].mean():.0f}, argmin {100*rows_z[i,:,2].mean():.0f}")
    for i, b in enumerate(batches):
        print(f"  batch {b}: support {supp_b[i].mean():.0f} rows; % above floor  right-spectral {100*rows_b[i,:,0].mean():.0f}, "
              f"row-norm {100*rows_b[i,:,1].mean():.0f}, hybrid sweep {100*rows_b[i,:,3].mean():.0f}, argmin {100*rows_b[i,:,2].mean():.0f}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "flow"):
        fig_flow()
    if which in ("all", "price"):
        fig_price()
