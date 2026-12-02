"""Figures for the post "The KLT Objective Is Whitening Reweighted" and a rerun of the
report's two static experiments (one spectral slot; abrupt noncommuting rotation).

Figure 1  klt_quad_amplification.png
    (a) the amplification coefficient a(r) = (r² + 2r + 2 + 2/r + 1/r²)/8 that the KLT
        gradient applies to each criterion-3 residual entry coupling Q-eigenvalues q_a, q_b
        with r = q_a/q_b;
    (b) the one-slot family: log10 of the downstream condition-number ratio κ_C3/κ_KLT over
        the report's two-tail spectrum family (the report's Figure 4a), house palette.
Figure 2  klt_quad_rotation.png
    the report's abrupt-rotation experiment rerun (200 trials, ranks 1 and 2): distribution
    of the paired post-step LogDet-divergence ratio criterion-3 / KLT.
Also writes assets/images/klt_quad_static_rerun.json (summary numbers read by K7d of the suite).

The experiment logic is a numpy port of the bundle's run_static_experiments.py (same seeds,
same line-search grid), so the summary numbers should match the report's Table 1.

Run:  python src/implementations/exp_klt_quad_figures.py
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

from verify_klt_quad_identities import amplification, klt_error_closed, quad_residual, sym  # noqa: E402

C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM = "#7a3535", "#4c5159", "#9299a3", "#b8a06a"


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


# ------------------------------------------------------------------ report's static experiments, ported
def rank_one_budget_optimum(lambdas: np.ndarray, criterion: str):
    n = len(lambdas)
    total = float(lambdas.sum())
    values, cands = [], []
    for j, lam in enumerate(lambdas):
        rest = total - float(lam)
        alpha = math.sqrt((n - 1) / rest)
        p = np.full(n, alpha)
        p[j] = float(lam) ** -0.5
        cands.append(p)
        if criterion == "klt":
            values.append(1.0 + math.log(float(lam)) + (n - 1) + (n - 1) * math.log(rest / (n - 1)))
        else:
            values.append(2 * math.sqrt(float(lam)) + 2 * math.sqrt((n - 1) * rest))
    j = int(np.argmin(values))
    return j, cands[j], values[j]


def preconditioned_condition(lambdas: np.ndarray, p: np.ndarray) -> float:
    e = p * np.sqrt(lambdas)
    return float(e.max() / e.min())


def steps_to(cond: float, tol: float = 1e-6) -> int:
    if cond <= 1 + 1e-14:
        return 1
    rho = (cond - 1) / (cond + 1)
    return int(math.ceil(math.log(tol) / (2 * math.log(rho))))


def rank_truncate(a: np.ndarray, rank: int) -> np.ndarray:
    a = sym(a)
    if rank >= a.shape[0]:
        return a
    w, V = np.linalg.eigh(a)
    idx = np.argsort(np.abs(w))[::-1][:rank]
    return (V[:, idx] * w[idx]) @ V[:, idx].T


def logdet_divergence(q: np.ndarray, sigma: np.ndarray) -> float:
    p = q @ q
    s = p @ sigma @ p
    sign, ld = np.linalg.slogdet(s)
    if sign <= 0 or not np.isfinite(ld):
        return float("inf")
    return float(np.trace(s) - ld - s.shape[0])


def best_congruence_step(q: np.ndarray, sigma: np.ndarray, direction: np.ndarray, rank: int, alpha_points: int = 180):
    direction = rank_truncate(direction, rank)
    nrm = np.linalg.norm(direction, 2)
    if nrm <= 0:
        return logdet_divergence(q, sigma), 0.0
    direction = direction / nrm
    max_eig = float(np.linalg.eigvalsh(direction).max())
    alpha_max = 1.8 if max_eig <= 0 else min(1.8, 0.98 / max_eig)
    alphas = np.concatenate([[0.0], np.logspace(-5, math.log10(alpha_max), alpha_points)])
    I = np.eye(q.shape[0])
    best_v, best_a = logdet_divergence(q, sigma), 0.0
    for al in alphas:
        A = I - al * direction
        v = logdet_divergence(A @ q @ A, sigma)
        if v < best_v:
            best_v, best_a = v, float(al)
    return best_v, best_a


def run_rank_budget():
    n = 8
    mins, maxs = np.linspace(-8, 0, 65), np.linspace(0, 8, 65)
    grid = np.empty((65, 65))
    for i, mi in enumerate(mins):
        for j, ma in enumerate(maxs):
            lam = np.ones(n)
            lam[0], lam[-1] = 10.0 ** mi, 10.0 ** ma
            _, kp, _ = rank_one_budget_optimum(lam, "klt")
            _, cp, _ = rank_one_budget_optimum(lam, "c3")
            grid[i, j] = preconditioned_condition(lam, cp) / preconditioned_condition(lam, kp)
    lam = np.ones(n)
    lam[0], lam[-1] = 1e-8, 1e2
    jk, kp, _ = rank_one_budget_optimum(lam, "klt")
    j3, cp, _ = rank_one_budget_optimum(lam, "c3")
    kk, k3 = preconditioned_condition(lam, kp), preconditioned_condition(lam, cp)
    summary = {"spectrum": lam.tolist(), "klt_selected_index": jk, "criterion3_selected_index": j3,
               "klt_condition": kk, "criterion3_condition": k3, "steps_klt": steps_to(kk), "steps_c3": steps_to(k3),
               "cells_tied": int(np.sum(np.isclose(grid, 1.0))), "cells_klt_better": int(np.sum(grid > 1 + 1e-9)),
               "cells_c3_better": int(np.sum(grid < 1 - 1e-9)), "cells": int(grid.size)}
    return grid, mins, maxs, summary


def run_abrupt_rotation(trials: int = 200):
    n, condition = 16, 1e4
    ev = np.logspace(0, math.log10(condition), n)
    q0 = np.diag(ev ** -0.25)
    sigma0 = np.diag(ev)
    rows = []
    for seed in range(trials):
        r = random.Random(seed)
        lo = r.randrange(0, n // 4)
        hi = r.randrange(3 * n // 4, n)
        ang = r.uniform(10.0, 35.0)
        a = math.radians(ang)
        sign = -1.0 if r.random() < 0.5 else 1.0
        c, s_ = math.cos(a), sign * math.sin(a)
        rot = np.eye(n)
        rot[lo, lo] = rot[hi, hi] = c
        rot[lo, hi], rot[hi, lo] = -s_, s_
        sigma = rot @ sigma0 @ rot.T
        exact = klt_error_closed(q0, sigma)
        current = quad_residual(q0, sigma)
        for rank in (1, 2):
            kv, _ = best_congruence_step(q0, sigma, exact, rank)
            cv, _ = best_congruence_step(q0, sigma, current, rank)
            rows.append((seed, rank, kv, cv, cv / kv))
    summary = {}
    for rank in (1, 2):
        sub = [x for x in rows if x[1] == rank]
        ratios = np.array([x[4] for x in sub])
        summary[str(rank)] = {"trials": len(sub), "median_klt_post_divergence": float(np.median([x[2] for x in sub])),
                              "median_criterion3_post_divergence": float(np.median([x[3] for x in sub])),
                              "median_ratio_c3_over_klt": float(np.median(ratios)), "ratio_q10": float(np.quantile(ratios, 0.1)),
                              "ratio_q90": float(np.quantile(ratios, 0.9)), "klt_win_fraction": float(np.mean([x[2] < x[3] for x in sub]))}
    return rows, summary


# ------------------------------------------------------------------ figures
def main() -> None:
    plt = style()
    grid, mins, maxs, budget = run_rank_budget()
    rows, rot = run_abrupt_rotation()
    json.dump({"rank_budget": budget, "abrupt_rotation": rot}, open(os.path.join(OUT, "klt_quad_static_rerun.json"), "w"), indent=1)
    print("rank budget:", budget)
    for k, v in rot.items():
        print(f"abrupt rotation rank {k}: median ratio {v['median_ratio_c3_over_klt']:.4f}, q10 {v['ratio_q10']:.3f}, q90 {v['ratio_q90']:.3f}, wins {v['klt_win_fraction']:.3f}")

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "legend.fontsize": 11.5})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.9))
    ax = axes[0]
    r = np.logspace(-2, 2, 400)
    ax.semilogx(r, amplification(r), color=C_PSGD, lw=2.0)
    ax.axhline(1.0, color=C_RMNP, lw=0.9, ls="--")
    for rv in (10.0,):
        ax.plot([rv, 1 / rv], [amplification(np.array([rv]))[0]] * 2, "o", color=C_MUON, ms=5)
        ax.annotate(f"a(10) = a(1/10) = {amplification(np.array([rv]))[0]:.2f}", (rv, amplification(np.array([rv]))[0]), textcoords="offset points", xytext=(-8, -16), ha="right", fontsize=11.5)
    ax.set_yscale("log")
    ax.set_xlabel(r"scale ratio $r = q_a/q_b$ of two coupled" + "\n" + r"eigendirections of $Q$")
    ax.set_ylabel(r"$a(r)$")
    ax.set_title(r"KLT gradient entry =" + "\n" + r"criterion-3 residual entry × $a(q_a/q_b)$", fontsize=12)
    ax.grid(True, which="both", alpha=0.4)
    ax = axes[1]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("house", [C_MUON, C_BG, C_PSGD])
    im = ax.imshow(np.log10(grid), origin="lower", aspect="auto", extent=[maxs[0], maxs[-1], mins[0], mins[-1]], vmin=-4, vmax=4, cmap=cmap)
    ax.scatter([2], [-8], marker="x", s=80, color=C_TEXT, linewidths=1.8)
    ax.set_xlabel(r"$\log_{10}\lambda_{\max}$")
    ax.set_ylabel(r"$\log_{10}\lambda_{\min}$")
    ax.set_title(f"one spectral slot, two-tail spectrum:\nties {budget['cells_tied']}, KLT better {budget['cells_klt_better']} of {budget['cells']} cells", fontsize=12)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(r"$\log_{10}(\kappa_{C3}/\kappa_{KLT})$")
    fig.tight_layout()
    path = os.path.join(OUT, "klt_quad_amplification.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)

    plt = style()
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    bins = np.logspace(-0.2, 1.0, 40)
    for rank, col in ((1, C_MUON), (2, C_PSGD)):
        ratios = np.array([x[4] for x in rows if x[1] == rank])
        ax.hist(ratios, bins=bins, color=col, alpha=0.55, label=f"rank {rank}: median {np.median(ratios):.2f}, KLT better in {100*np.mean(ratios > 1):.0f}% of trials")
    ax.axvline(1.0, color=C_TEXT, lw=1.0, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("paired post-step divergence ratio  D(criterion-3 step) / D(KLT step)   (> 1 favours KLT)")
    ax.set_ylabel("trials")
    ax.set_title("abrupt 10–35° rotation of a κ = 10⁴ covariance; one rank-limited step with an oracle line search (200 trials)", fontsize=9.5)
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = os.path.join(OUT, "klt_quad_rotation.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
