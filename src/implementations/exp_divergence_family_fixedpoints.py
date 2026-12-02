#!/usr/bin/env python3
"""Where does each divergence put its Kronecker fixed point as C leaves the Kronecker family?

For C(ε) = (1−ε)·Σ_b⊗Σ_a + ε·W (W a random full-rank SPD of equal trace) and for a
rank-one spike C = Σ_b⊗Σ_a + ε·tr(C)/√N·vvᵀ, fit every divergence of
exp_divergence_family_core over K = K_b⊗K_a and report, per fitted point:

  spread   std of log λ(K⁻¹C)            (0 iff K ∝ C; the AIRM fit minimises it by construction)
  kappa    κ(P^{1/2} C^{1/2} P^{1/2})     (P = K^{-1/2}: preconditioned-GD condition number on a
                                           quadratic whose gradient covariance is C = H²)
  d_kl     scale-free AIRM distance to the forward-KL (KL-Shampoo = psgd.py) point
  rf_kl    relative Frobenius distance of P to the forward-KL P (the audit's metric)

plus two non-divergence baselines: Shampoo's one-sided moments K = E[GGᵀ]^{1/2}⊗E[GᵀG]^{1/2}
(up to scale) and the Tyler (angular-Gaussian) Kron M-estimator on a 20 000-sample Gaussian
draw.  Writes assets/images/divergence_family_fixedpoints.{json,png}.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

import exp_divergence_family_core as core  # noqa: E402
from exp_divergence_family_core import DIVERGENCES, fit_kron, flip_flop, kron_distance, mode_grams, rel_frob_P, spd_pow  # noqa: E402
from exp_divergence_family_theory import kron_m_estimator  # noqa: E402

M, N_ = 4, 6
EPS = {"wishart": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9], "spike": [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]}
DRAWS = 5


def shampoo_point(C, m, n):
    A = mode_grams(C, torch.eye(m), torch.eye(n), m, n)[0]
    B = mode_grams(C, torch.eye(m), torch.eye(n), m, n)[1]
    # Shampoo² (Morwani et al. 2024): P = A^{-1/2}⊗B^{-1/2}, i.e. K ∝ A⊗B — one flip-flop sweep from I.
    # (Classic Shampoo's A^{-1/4}⊗B^{-1/4} misses even a Kronecker C by a square root.)
    return core.balance(A, B)


def evaluate(C, K, ref):
    return {"spread": core.whitening_spread(C, *K), "kappa": core.precond_condition(C, *K),
            "d_kl": kron_distance(K, ref), "rf_kl": rel_frob_P(K, ref)}


def run():
    path = os.path.join(OUT, "divergence_family_fixedpoints.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for kind, eps_list in EPS.items():
        for eps in eps_list:
            for d in range(DRAWS):
                if f"{kind}|{eps}|{d}" in res:
                    continue
                t0 = time.time()
                rng = np.random.default_rng(1000 * d + 17)
                Ck = core.kron_population(rng, M, N_)
                C = torch.tensor(core.departure(Ck, eps, kind, rng))
                ref = flip_flop(C, M, N_)
                row = {"full_kappa": core.precond_condition(C, torch.eye(M), torch.eye(N_)) if False else None}
                lam = torch.linalg.eigvalsh(C)
                row["unprecond_kappa"] = float((lam.max() / lam.min()) ** 0.5)
                for div in DIVERGENCES:
                    try:
                        K = fit_kron(div, C, M, N_)[:2]
                        row[div.name] = evaluate(C, K, ref)
                    except Exception as e:   # noqa: BLE001
                        print("   fit failed", div.name, repr(e)[:80])
                        row[div.name] = {k: float("nan") for k in ("spread", "kappa", "d_kl", "rf_kl")}
                row["shampoo"] = evaluate(C, shampoo_point(C, M, N_), ref)
                gen = torch.Generator().manual_seed(d)
                Z = torch.randn(20000, M * N_, generator=gen) @ spd_pow(C, 0.5)
                Gs = Z.reshape(-1, N_, M).transpose(1, 2).contiguous()
                row["tyler"] = evaluate(C, kron_m_estimator(Gs, "tyler", iters=300), ref)
                row["gauss_sample"] = evaluate(C, kron_m_estimator(Gs, "gauss", iters=300), ref)
                res[f"{kind}|{eps}|{d}"] = row
                json.dump(res, open(path, "w"), indent=0)
                print(f"{kind} ε={eps} draw {d}: fwd spread {row['fwd_kl']['spread']:.3f} airm {row['airm']['spread']:.3f} "
                      f"li d_kl {row['li_q1']['d_kl']:.3f} rf {row['li_q1']['rf_kl']:.1%} κ(kl) {row['fwd_kl']['kappa']:.2f} "
                      f"κ(li) {row['li_q1']['kappa']:.2f} κ(airm) {row['airm']['kappa']:.2f} ({time.time() - t0:.1f}s)", flush=True)
    path = os.path.join(OUT, "divergence_family_fixedpoints.json")
    json.dump(res, open(path, "w"), indent=0)
    print("saved", path)
    return res


NAMES = ["fwd_kl", "rev_kl", "jeffreys", "stein", "airm", "log_euclid", "li_q1", "power_q3", "frobenius", "shampoo", "tyler"]
LABELS = {"fwd_kl": "forward KL = KL-Shampoo = psgd.py QEQ", "rev_kl": "reverse KL", "jeffreys": "Jeffreys",
          "stein": "Stein (α=0)", "airm": "AIRM (log²)", "log_euclid": "log-Euclidean", "li_q1": "Li's criterion (psgd.py EQ)",
          "power_q3": "power q=3", "frobenius": "Frobenius NKP", "shampoo": "Shampoo² one-sided moments", "tyler": "Tyler (angular Gaussian)"}
COLORS = {"fwd_kl": core.C_PSGD, "li_q1": core.C_HYB, "airm": core.C_MUON, "rev_kl": core.C_RMNP, "jeffreys": "#8c8478",
          "stein": "#6d7680", "log_euclid": core.C_ADAM, "power_q3": "#c48a8a", "frobenius": "#c9b892", "shampoo": "#a8a39b",
          "tyler": "#5a2525"}
LS = {"fwd_kl": "-", "li_q1": "-", "airm": "-", "rev_kl": "--", "jeffreys": ":", "stein": "-.", "log_euclid": "--",
      "power_q3": ":", "frobenius": "-.", "shampoo": (0, (1, 2)), "tyler": (0, (5, 1))}


def summarize(res):
    out = {}
    for kind, eps_list in EPS.items():
        for eps in eps_list:
            rows = [res[f"{kind}|{eps}|{d}"] for d in range(DRAWS)]
            out[f"{kind}|{eps}"] = {nm: {k: float(np.nanmedian([r[nm][k] for r in rows])) for k in ("spread", "kappa", "d_kl", "rf_kl")}
                                    for nm in NAMES}
            out[f"{kind}|{eps}"]["unprecond_kappa"] = float(np.median([r["unprecond_kappa"] for r in rows]))
    return out


def plot(res):
    s = summarize(res)
    plt = core.style()
    plt.rcParams.update({"font.size": 11.5, "axes.titlesize": 12, "legend.fontsize": 11})
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 8.6))
    for r, kind in enumerate(("wishart", "spike")):
        eps = EPS[kind]
        for c, (key, ylab) in enumerate((("d_kl", "AIRM distance to fwd-KL point"),
                                         ("spread", "std log λ(K⁻¹C)  (0 = whitened)"),
                                         ("kappa", "κ(P½ C½ P½)  (quadratic cond.)"))):
            ax = axes[r, c]
            for nm in NAMES:
                if key == "d_kl" and nm == "fwd_kl":
                    continue
                ys = [s[f"{kind}|{e}"][nm][key] for e in eps]
                ax.plot(eps, ys, color=COLORS[nm], ls=LS[nm], lw=2.0 if nm in ("fwd_kl", "li_q1", "airm") else 1.3,
                        label=LABELS[nm], marker="o", ms=2.5)
            if key == "kappa":
                ax.plot(eps, [s[f"{kind}|{e}"]["unprecond_kappa"] for e in eps], color="#000000", lw=0.8, ls=":", label="no preconditioner")
                ax.set_yscale("log")
            if kind == "spike":
                ax.set_xscale("symlog", linthresh=0.1)
            ax.set_xlabel("ε  (" + ("mix toward random SPD" if kind == "wishart" else "rank-one spike") + ")")
            ax.set_ylabel(ylab, fontsize=10.5)
            ax.grid(True, alpha=0.4)
    h, l = axes[0, 2].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=11, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    for ax in axes[1]:
        ax.set_xlim(left=0)
    fig.suptitle("Kronecker fixed points of eleven criteria as C leaves the Kronecker family\n(4×6, median of 5 draws)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    path = os.path.join(OUT, "divergence_family_fixedpoints.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)
    return s


def redo_shampoo():
    path = os.path.join(OUT, "divergence_family_fixedpoints.json")
    res = json.load(open(path))
    for kind, eps_list in EPS.items():
        for eps in eps_list:
            for d in range(DRAWS):
                rng = np.random.default_rng(1000 * d + 17)
                C = torch.tensor(core.departure(core.kron_population(rng, M, N_), eps, kind, rng))
                res[f"{kind}|{eps}|{d}"]["shampoo"] = evaluate(C, shampoo_point(C, M, N_), flip_flop(C, M, N_))
    json.dump(res, open(path, "w"), indent=0)
    return res


if __name__ == "__main__":
    path = os.path.join(OUT, "divergence_family_fixedpoints.json")
    if len(sys.argv) > 1 and sys.argv[1] == "redo_shampoo":
        res = redo_shampoo()
    elif len(sys.argv) > 1 and sys.argv[1] == "plot":
        res = json.load(open(path))
    else:
        res = run()
    s = plot(res)
    for key in ("wishart|0.0", "wishart|0.2", "wishart|0.5", "wishart|0.9", "spike|1.0", "spike|10.0"):
        print(key, "unprecond κ", f"{s[key]['unprecond_kappa']:.1f}")
        for nm in NAMES:
            v = s[key][nm]
            print(f"   {nm:11s} d_kl {v['d_kl']:.3f}  rf_kl {v['rf_kl']:6.1%}  spread {v['spread']:.3f}  κ {v['kappa']:.2f}")
