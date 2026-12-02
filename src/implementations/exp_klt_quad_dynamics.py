#!/usr/bin/env python3
"""Two dynamic tests for the post "The KLT Objective Is Whitening Reweighted".

A. Largest stable step versus kappa(Sigma).
   Population (noise-free) QUAD-chart iteration on an n = 16 covariance with log-spaced
   spectrum of condition number kappa and a random eigenbasis, started from the whitening
   factor of a randomly rotated copy of Sigma (Q0 = U Sigma^{-1/4} U^T), so that Q0 and the
   residual do not commute.  Update Q <- (I - a D) Q (I - a D), a = eta / (2 L), with
     criterion 3   D = R = Q^2 Sigma Q^2 - I,  L = ||Q^2 Sigma Q^2||_2 + 1  (psgd.py's QUAD normaliser)
     raw KLT       D = E = A_Q(R),  with (i) the same normaliser L, and (ii) the KLT core's own
                   normaliser L = ||E + I||_inf + 1 (klt_quad_core._safe_local_scale)
   "Stable at eta" = the LogDet divergence falls below 1e-8 x its start within 4000 steps
   without blowing up.  eta* is found by bisection in log eta.  Also reported: the local
   (linearised) stability limit at the fixed point, eta_loc = 4 L* min_lambda Re(lambda)/|lambda|^2
   over the eigenvalues lambda of the linearised map dQ -> dD Q* + Q* dD (L* = 2).
   The prediction under test: eta*_C3 / eta*_KLT tracks a(kappa^{1/4}).

B. The abrupt-rotation test, multi-step and full-rank.
   The report's setup (n = 16, kappa = 1e4, Q0 = Sigma0^{-1/4} exact, Sigma rotated by
   10-35 degrees in a plane mixing a bottom-quartile and a top-quartile eigendirection;
   random.Random(seed)), but each criterion now takes k = 1, 10, 100 full-rank steps of the
   update above with its own normaliser (criterion 3: psgd.py's; KLT: the core's), at a fixed
   nominal step tuned per criterion and per k on tuning trials 1000-1049 (median divergence
   after k steps, grid ETA_GRID), then evaluated on trials 0-199.  No line search.

Writes assets/images/klt_quad_dynamics.json and klt_quad_dynamics.png.
Run:  python src/implementations/exp_klt_quad_dynamics.py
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
N = 16


def logdet_div(q, sigma):
    p = q @ q
    s = p @ sigma @ p
    sign, ld = np.linalg.slogdet(s)
    if sign <= 0 or not np.isfinite(ld):
        return float("inf")
    return float(np.trace(s) - ld - s.shape[0])


def direction(q, sigma, crit, norm):
    R = quad_residual(q, sigma)
    D = R if crit == "c3" else klt_error_closed(q, sigma)
    if norm == "c3":
        P = q @ q
        L = np.linalg.norm(P @ sigma @ P, 2) + 1.0
    else:   # the KLT core's normaliser, multiplicity 1
        L = np.abs(D + np.eye(len(q))).sum(1).max() + 1.0
    return D, L


def step(q, sigma, eta, crit, norm):
    D, L = direction(q, sigma, crit, norm)
    A = np.eye(len(q)) - eta / (2 * L) * D
    return sym(A @ q @ A)


def random_orth(g, n):
    q, r = np.linalg.qr(g.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def sym_pow(M, p):
    w, V = np.linalg.eigh(sym(M))
    return (V * w ** p) @ V.T


# ---------------------------------------------------------------- A
def stable(q0, sigma, eta, crit, norm, steps=4000):
    d0 = logdet_div(q0, sigma)
    q = q0.copy()
    for t in range(steps):
        q = step(q, sigma, eta, crit, norm)
        if t % 25 == 0 or t == steps - 1:
            d = logdet_div(q, sigma)
            if not np.isfinite(d) or d > 1e6 * d0 or not np.all(np.isfinite(q)):
                return False
            if d < 1e-8 * d0:
                return True
    return False


def eta_star(q0, sigma, crit, norm, lo=1e-3, hi=8.0, iters=18):
    if not stable(q0, sigma, lo, crit, norm, steps=20000):
        return float("nan")
    if stable(q0, sigma, hi, crit, norm):
        return hi
    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        if stable(q0, sigma, math.exp(m), crit, norm):
            a = m
        else:
            b = m
    return math.exp(a)


def local_limit(sigma, crit):
    """eta limit of the linearised iteration at Q* = Sigma^{-1/4} (normaliser L* = 2 for the C3 normaliser)."""
    qs = sym_pow(sigma, -0.25)
    n = len(qs)
    basis = []
    for i in range(n):
        for j in range(i, n):
            E = np.zeros((n, n))
            E[i, j] = E[j, i] = 1.0 if i != j else 1.0
            basis.append(E / np.linalg.norm(E))
    h = 1e-6
    K = np.zeros((len(basis), len(basis)))
    for c, B in enumerate(basis):
        Dp = (quad_residual if crit == "c3" else klt_error_closed)(qs + h * B, sigma)
        Dm = (quad_residual if crit == "c3" else klt_error_closed)(qs - h * B, sigma)
        dD = (Dp - Dm) / (2 * h)
        img = dD @ qs + qs @ dD
        K[:, c] = [np.sum(img * Bk) for Bk in basis]
    lam = np.linalg.eigvals(K)
    alpha_max = float(np.min(2 * lam.real / np.abs(lam) ** 2))
    return 2 * 2.0 * alpha_max     # eta = 2 L a with L* = 2


def part_a(kappas, seeds=(0, 1, 2, 3, 4)):
    rows = []
    for kappa in kappas:
        for s in seeds:
            g = np.random.default_rng(s)
            V = random_orth(g, N)
            sigma = (V * np.logspace(0, math.log10(kappa), N)) @ V.T
            U = random_orth(g, N)
            q0 = U @ sym_pow(sigma, -0.25) @ U.T
            row = {"kappa": kappa, "seed": s}
            for crit, norm in (("c3", "c3"), ("klt", "c3"), ("klt", "core")):
                row[f"{crit}|{norm}"] = eta_star(q0, sigma, crit, norm)
            if s == seeds[0]:
                row["local_c3"] = local_limit(sigma, "c3")
                row["local_klt"] = local_limit(sigma, "klt")
            rows.append(row)
            print(f"A kappa {kappa:.3g} seed {s}: " + ", ".join(f"{k} {v:.4g}" for k, v in row.items() if isinstance(v, float) and k != "kappa"), flush=True)
    summ = []
    for kappa in kappas:
        rr = [r for r in rows if r["kappa"] == kappa]
        c3 = np.array([r["c3|c3"] for r in rr])
        k1 = np.array([r["klt|c3"] for r in rr])
        k2 = np.array([r["klt|core"] for r in rr])
        rat = c3 / k1
        loc = [r for r in rr if "local_c3" in r][0]
        summ.append({"kappa": kappa, "a_kappa_quarter": float(amplification(np.array([kappa ** 0.25]))[0]),
                     "eta_c3_median": float(np.median(c3)), "eta_klt_samenorm_median": float(np.median(k1)),
                     "eta_klt_corenorm_median": float(np.median(k2)),
                     "ratio_c3_over_klt_samenorm_median": float(np.median(rat)),
                     "ratio_range": [float(rat.min()), float(rat.max())],
                     "local_eta_c3": loc["local_c3"], "local_eta_klt": loc["local_klt"],
                     "local_ratio": loc["local_c3"] / loc["local_klt"]})
        print("A summary", json.dumps(summ[-1]), flush=True)
    return rows, summ


# ---------------------------------------------------------------- B
ETA_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
KS = (1, 10, 100)


def rotation_trial(seed, n=16, condition=1e4):
    ev = np.logspace(0, math.log10(condition), n)
    q0 = np.diag(ev ** -0.25)
    sigma0 = np.diag(ev)
    r = random.Random(seed)
    lo = r.randrange(0, n // 4)
    hi = r.randrange(3 * n // 4, n)
    a = math.radians(r.uniform(10.0, 35.0))
    sign = -1.0 if r.random() < 0.5 else 1.0
    c, s_ = math.cos(a), sign * math.sin(a)
    rot = np.eye(n)
    rot[lo, lo] = rot[hi, hi] = c
    rot[lo, hi], rot[hi, lo] = -s_, s_
    return q0, rot @ sigma0 @ rot.T


def run_k(q0, sigma, eta, crit, norm):
    out, q = {}, q0.copy()
    for t in range(1, max(KS) + 1):
        q = step(q, sigma, eta, crit, norm)
        if t in KS:
            out[t] = logdet_div(q, sigma)
    return out


ARMS = {"criterion 3": ("c3", "c3"), "exact KLT": ("klt", "core")}


def part_b(tune_seeds=range(1000, 1050), eval_seeds=range(200)):
    tune = {arm: {} for arm in ARMS}
    trials_t = [rotation_trial(s) for s in tune_seeds]
    for arm, (crit, norm) in ARMS.items():
        res = {eta: [run_k(q0, sg, eta, crit, norm) for q0, sg in trials_t] for eta in ETA_GRID}
        for k in KS:
            med = {eta: float(np.median([r[k] for r in res[eta]])) for eta in ETA_GRID}
            best = min(med, key=med.get)
            tune[arm][k] = {"eta": best, "median_by_eta": med, "interior": ETA_GRID[0] < best < ETA_GRID[-1]}
            print(f"B tune {arm} k={k}: eta {best} (median {med[best]:.4g}); interior {tune[arm][k]['interior']}", flush=True)
    d0 = []
    ev = {arm: {k: [] for k in KS} for arm in ARMS}
    for s in eval_seeds:
        q0, sg = rotation_trial(s)
        d0.append(logdet_div(q0, sg))
        for arm, (crit, norm) in ARMS.items():
            for k in KS:
                ev[arm][k].append(run_k(q0, sg, tune[arm][k]["eta"], crit, norm)[k])
    summ = {"initial_divergence_median": float(np.median(d0))}
    for k in KS:
        c3, kl = np.array(ev["criterion 3"][k]), np.array(ev["exact KLT"][k])
        ratio = c3 / kl
        summ[str(k)] = {"eta_c3": tune["criterion 3"][k]["eta"], "eta_klt": tune["exact KLT"][k]["eta"],
                        "median_c3": float(np.median(c3)), "median_klt": float(np.median(kl)),
                        "median_ratio_c3_over_klt": float(np.median(ratio)), "ratio_q10": float(np.quantile(ratio, 0.1)),
                        "ratio_q90": float(np.quantile(ratio, 0.9)), "klt_win_fraction": float(np.mean(kl < c3))}
        print(f"B k={k}: " + json.dumps(summ[str(k)]), flush=True)
    return tune, ev, summ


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


def main():
    kappas = [10.0 ** e for e in (0.5, 1, 1.5, 2, 3, 4, 5, 6)]
    rows, summ_a = part_a(kappas, seeds=(0, 1, 2))
    tune, ev, summ_b = part_b()
    json.dump({"A_stable_step": {"rows": rows, "summary": summ_a,
                                 "protocol": "n=16, log-spaced spectrum, random eigenbasis (default_rng(seed)), Q0 = U Sigma^-1/4 U^T; "
                                             "stable = LogDet divergence < 1e-8 x start within 4000 steps; bisection in log eta on [1e-3, 8], 18 halvings"},
               "B_rotation_multistep": {"tune": {a: {str(k): v for k, v in d.items()} for a, d in tune.items()},
                                        "summary": summ_b, "eta_grid": ETA_GRID,
                                        "eval": {a: {str(k): v for k, v in d.items()} for a, d in ev.items()},
                                        "protocol": "report's abrupt-rotation trials (n=16, kappa=1e4), full-rank steps, each criterion with its "
                                                    "own normaliser, eta tuned per criterion and k on trials 1000-1049 (median), evaluated on 0-199"}},
              open(os.path.join(OUT, "klt_quad_dynamics.json"), "w"), indent=1)
    plot()


def plot():
    J = json.load(open(os.path.join(OUT, "klt_quad_dynamics.json")))
    summ_a = J["A_stable_step"]["summary"]
    ev = {a: {int(k): v for k, v in d.items()} for a, d in J["B_rotation_multistep"]["eval"].items()}
    plt = style()
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "legend.fontsize": 11})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))
    ax = axes[0]
    ks = np.array([s["kappa"] for s in summ_a])
    ax.loglog(ks, [s["ratio_c3_over_klt_samenorm_median"] if s["ratio_c3_over_klt_samenorm_median"] == s["ratio_c3_over_klt_samenorm_median"] else np.nan for s in summ_a], "o-", color=C_PSGD, lw=1.8,
              label=r"measured $\eta^*_{C3}/\eta^*_{KLT}$" + "\n(same normaliser, median of 3)")
    ax.loglog(ks, [s["local_ratio"] for s in summ_a], "s--", color=C_MUON, lw=1.4, ms=4, label="linearised limit ratio\nat the fixed point")
    ax.loglog(ks, [s["a_kappa_quarter"] for s in summ_a], color=C_RMNP, lw=1.4, ls=":", label=r"$a(\kappa^{1/4})$")
    ax.set_xlabel(r"$\kappa(\Sigma)$")
    ax.set_ylabel("ratio of largest stable nominal steps")
    ax.set_title("largest stable step, criterion-3 QUAD\nover raw KLT-QUAD (n = 16)", fontsize=12)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(frameon=False, fontsize=11)
    ax = axes[1]
    for i, k in enumerate(KS):
        r = np.maximum(np.array(ev["criterion 3"][k]) / np.array(ev["exact KLT"][k]), 1e-16)
        parts = ax.violinplot([np.log10(r)], positions=[i], widths=0.7, showmedians=True)
        for b in parts["bodies"]:
            b.set_facecolor(C_PSGD)
            b.set_alpha(0.5)
        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            parts[key].set_color(C_TEXT)
    ax.axhline(0, color=C_TEXT, lw=0.9, ls="--")
    ax.set_xticks(range(len(KS)))
    ax.set_xticklabels([f"k = {k}" for k in KS])
    ax.set_ylabel(r"$\log_{10}$ D(C3)/D(KLT), floored at $-16$")
    ax.set_title("abrupt rotation, κ = 10⁴: k full-rank steps at tuned\nfixed rates (200 trials; > 0 favours KLT)", fontsize=12)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "klt_quad_dynamics.png"), bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    plot() if len(sys.argv) > 1 and sys.argv[1] == "plot" else main()
