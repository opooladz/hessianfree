"""Figures for the post "Subspace-Targeted PSGD Is Whitening With a Second Slot".

Figure 1  targeted_psgd_hard_limit.png
    (a) the soft target's corner converges to the reduced-coordinate hard map at the
        rate sqrt(eps) as the protected variance eps -> 0;
    (b) the report's 2x2 counterexample: a nominal descent step through the
        post-projected preconditioner Pi M ascends, while the sandwich Pi M Pi and the
        constrained-PSGD projection P_C descend.
Figure 2  targeted_psgd_criteria.png
    (a) the report's criterion-comparison simulation rerun (Frobenius-normalised QUAD
        steps, best step of its grid, 600 population updates, 5 seeds): unweighted
        target error of the unreduced criterion-3 and KLT iterations against the
        protected variance;
    (b) the mechanism: at a fixed relative mismatch, criterion 3's error stays O(1)
        in the free block while the KLT error grows like eps^(-1/2) outside it.

Run:  python src/implementations/exp_targeted_psgd_figures.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

from verify_symmetry_psgd_identities import random_orth, random_spd, sym_power  # noqa: E402
from verify_targeted_psgd_identities import targeted_corner  # noqa: E402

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


def _sym(X):
    return (X + X.T) / 2


# ------------------------------------------------------------------ figure 1
def fig_hard_limit() -> None:
    plt = style()
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "legend.fontsize": 11})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))
    ax = axes[0]
    n, k = 16, 8
    epss = np.logspace(0, -8, 9)
    for kappa, col, lab in ((1e2, C_MUON, r"$\kappa(\Sigma)=10^2$"), (1e5, C_PSGD, r"$\kappa(\Sigma)=10^5$")):
        rng = np.random.default_rng(123)
        Sig = random_spd(rng, n, kappa)
        B = random_orth(rng, n)[:, :k]          # free basis (protect the other k directions)
        Pi = B @ B.T
        P0 = B @ sym_power(B.T @ Sig @ B, -0.5) @ B.T
        errs = [np.linalg.norm(targeted_corner(Sig, Pi + e * (np.eye(n) - Pi)) - P0) / np.linalg.norm(P0) for e in epss]
        ax.loglog(epss, errs, "o-", color=col, lw=1.8, ms=4, label=lab)
    ref = np.sqrt(epss) * 0.8
    ax.loglog(epss, ref, ls="--", color=C_RMNP, lw=1.2, label=r"slope $\frac{1}{2}$ reference")
    ax.set_xlabel(r"protected variance $\varepsilon$")
    ax.set_ylabel(r"$\|P_\varepsilon - P_0\|_F / \|P_0\|_F$")
    ax.set_title(r"soft corner $\Sigma^{-1}$ # $A_\varepsilon$ →" + "\n" + r"reduced hard map $B(B^\top\Sigma B)^{-1/2}B^\top$", fontsize=12)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(frameon=False)

    ax = axes[1]
    M = np.array([[1.0, 0.9], [0.9, 1.0]])
    Pi2 = np.diag([1.0, 0.0])
    S = np.array([[1.0], [0.0]])
    ops = {
        "post-projection ΠM\n(paper-style project-after)": (Pi2 @ M, C_ADAM),
        "sandwich ΠMΠ": (Pi2 @ M @ Pi2, C_MUON),
        "constrained PSGD\nP_C = S(SᵀM⁻¹S)⁻¹Sᵀ": (S @ np.linalg.inv(S.T @ np.linalg.inv(M) @ S) @ S.T, C_PSGD),
    }
    w, V = np.linalg.eigh(_sym(Pi2 @ M))
    theta0 = V[:, 0]                              # worst direction of the symmetric part
    eta = 0.2
    for lab, (op, col) in ops.items():
        x = theta0.copy()
        vals = []
        for _ in range(21):
            vals.append(0.5 * float(x @ x))
            x = x - eta * op @ x
        ax.plot(vals, "o-", ms=3, lw=1.6, color=col, label=lab)
    ax.axhline(0.5, color=C_RMNP, lw=0.8, ls=":")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$\frac{1}{2}\|\theta\|^2$")
    ax.set_title(f"2×2 example: sym(ΠM) has λ_min = {w[0]:.3f};\none nominal step ascends", fontsize=12)
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    path = os.path.join(OUT, "targeted_psgd_hard_limit.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path, f"(λ_min(sym ΠM) = {w[0]:.5f})")


# ------------------------------------------------------------------ figure 2
def _spd(n, cond, g):
    q, _ = np.linalg.qr(g.standard_normal((n, n)))
    return (q * np.logspace(0, math.log10(cond), n)) @ q.T


def _target(n, k, eps, g):
    q, _ = np.linalg.qr(g.standard_normal((n, n)))
    h = q[:, :k] @ q[:, :k].T
    a = (np.eye(n) - h) + eps * h
    return a * n / np.trace(a)


def _klt_error(q, s, ainv):
    p = q @ q
    gp = ainv @ p @ s + s @ p @ ainv
    gq = q @ gp + gp @ q
    return _sym((q @ gq + gq @ q) / 8 - np.eye(q.shape[0]))


def _c3_error(q, s, a):
    p = q @ q
    return _sym(p @ s @ p - a)


def _one_run(s, a, kind, eta, steps=600):
    n = s.shape[0]
    I = np.eye(n)
    q = I * (np.trace(a) / np.trace(s)) ** 0.25
    an, ainv = np.linalg.norm(a), np.linalg.inv(a)
    for _ in range(steps + 1):
        p = q @ q
        err = np.linalg.norm(p @ s @ p - a) / an
        e = _c3_error(q, s, a) if kind == "c3" else _klt_error(q, s, ainv)
        mm = I - 0.5 * eta * e / max(np.linalg.norm(e), 1e-15)
        q = _sym(mm @ q @ mm)
    return err


def fig_criteria() -> None:
    plt = style()
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "legend.fontsize": 11})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))
    ax = axes[0]
    etas = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
    epss = (1.0, 1e-1, 1e-2, 1e-3, 1e-4)
    for cond, ls in ((1e2, "-"), (1e4, "--")):
        for kind, col, lab in (("c3", C_PSGD, "targeted criterion 3"), ("klt", C_MUON, "targeted KLT (LogDet)")):
            med, lo, hi = [], [], []
            for eps in epss:
                finals = []
                for seed in range(5):
                    g = np.random.default_rng(100000 + seed + int(math.log10(cond)) * 1000 + int(-math.log10(eps) if eps < 1 else 0) * 100)
                    s = _spd(10, cond, g)
                    a = _target(10, 5, eps, g)
                    finals.append(min(_one_run(s, a, kind, lr) for lr in etas))
                med.append(np.median(finals))
                lo.append(np.min(finals))
                hi.append(np.max(finals))
            ax.plot(epss, med, "o", ls=ls, color=col, lw=1.8, ms=4, label=f"{lab}, κ(Σ)={cond:.0e}")
            ax.fill_between(epss, lo, hi, color=col, alpha=0.12, lw=0)
            print(f"criteria {kind} κ={cond:.0e}: medians " + ", ".join(f"ε={e:g}: {m:.3f}" for e, m in zip(epss, med)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"protected variance $\varepsilon$")
    ax.set_ylabel(r"median $\|P\Sigma P - A\|_F/\|A\|_F$, 600 updates")
    ax.set_title("the report's simulation, rerun (unreduced\niterations, best step of its grid)", fontsize=12)
    ax.grid(True, which="both", alpha=0.4)
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if round(v / 10 ** math.floor(math.log10(v)), 6) in (2.0, 5.0) else ""))

    ax = axes[1]
    rng = np.random.default_rng(0)
    nb = 6
    Sig6 = random_spd(rng, nb, 100.0)
    B = random_orth(rng, nb)[:, :4]
    Pi = B @ B.T
    Pp = np.eye(nb) - Pi
    Z0 = _sym(np.random.default_rng(11).standard_normal((nb, nb))) * 0.1
    Zbd = Pi @ Z0 @ Pi + Pp @ Z0 @ Pp
    epss2 = np.logspace(-1, -6, 11)
    n3, nk, f3, fk = [], [], [], []
    for eps in epss2:
        A = Pi + eps * Pp
        Qe = sym_power(targeted_corner(Sig6, A), 0.5)
        Qt = (np.eye(nb) + Zbd) @ Qe @ (np.eye(nb) + Zbd)
        e3 = _c3_error(Qt, Sig6, A)
        ek = _klt_error(Qt, Sig6, np.linalg.inv(A))
        n3.append(np.linalg.norm(e3))
        nk.append(np.linalg.norm(ek))
        f3.append(np.linalg.norm(Pi @ e3 @ Pi) ** 2 / np.linalg.norm(e3) ** 2)
        fk.append(np.linalg.norm(Pi @ ek @ Pi) ** 2 / np.linalg.norm(ek) ** 2)
    ax.loglog(epss2, n3, "o-", color=C_PSGD, lw=1.8, ms=4, label="criterion 3 error ‖PΣP − A‖")
    ax.loglog(epss2, nk, "o-", color=C_MUON, lw=1.8, ms=4, label="KLT error (QUAD chart)")
    ax.loglog(epss2, nk[0] * (epss2 / epss2[0]) ** -0.5, ls="--", color=C_RMNP, lw=1.1, label=r"slope $-\frac{1}{2}$ reference")
    for e, y, f in zip(epss2[::2], nk[::2], fk[::2]):
        ax.annotate(f"{100*f:.0f}%", (e, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=10.5, color=C_MUON)
    for e, y, f in zip(epss2[::2], n3[::2], f3[::2]):
        ax.annotate(f"{100*f:.0f}%", (e, y), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=10.5, color=C_PSGD)
    ax.set_xlabel(r"protected variance $\varepsilon$")
    ax.set_ylabel("error norm at a fixed relative mismatch")
    ax.set_title("mechanism: error norm;\nshare in the free block annotated", fontsize=12)
    ax.set_ylim(bottom=0.35 * min(n3))
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=11, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path = os.path.join(OUT, "targeted_psgd_criteria.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    fig_hard_limit()
    fig_criteria()
