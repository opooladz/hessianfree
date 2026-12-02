#!/usr/bin/env python3
"""Benchmark of psgd_plus's `klt = (gamma, rank)` option on an abruptly rotated stream, for
"PSGD With the Series' Dials" (§6).  psgd_plus.py is called, not modified.

Stream (the KLT post's stochastic setting): rank-one gradients G = u v^T with u ~ N(0, Sa),
v ~ N(0, Sb), 8 x 8, factor condition numbers 100 (kappa(C) = 1e4 for C = Sb (x) Sa), random
eigenbases; at step T_SHIFT both factor covariances are replaced by random orthogonal
conjugates.  Fitter: psgd_plus.update_quad_plus (Li's QUAD chart, both factors dense,
betaL 0.9, damping 1e-9) with klt = (gamma, 8) for gamma in {0, 0.5, 1} (gamma = 0 is Li's
QUAD update), from the identity.

Metric: the population LogDet divergence D(PCP, I) = tr(PCP) - log det(PCP) - N (the KLT
objective's excess).  Each gamma's constant preconditioner rate is selected from LR_GRID on
seeds 100-102 by the mean divergence over the post-shift window; reported on seeds 0-4:
pre-shift floor (mean over steps 1500-2000), post-shift mean, and the lag until the
divergence is back below twice the pre-shift floor.  Mean ± sample sd over seeds, and paired
differences against gamma = 0.

The vocabulary-benchmark half of the TODO (a data-distribution switch in the LM benchmark)
was not run: it needs the 1500-step LM harness at roughly ten minutes per run on the shared
machine.

Writes assets/images/psgd_plus_klt_option.json.
Run:  python src/implementations/exp_psgd_plus_klt_option.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

import psgd_plus as pp  # noqa: E402

N_A = N_B = 8
T_SHIFT, T_END = 2000, 3500
LR_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
GAMMAS = [0.0, 0.5, 1.0]


def rorth(g, n):
    q, r = np.linalg.qr(g.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def rspd(g, n, cond):
    U = rorth(g, n)
    return (U * np.logspace(0, math.log10(cond), n)) @ U.T


def sqrtm(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(w)) @ V.T


def divergence(Pa, Pb, Sa, Sb):
    Ma, Mb = Pa @ Sa @ Pa, Pb @ Sb @ Pb            # PCP = Mb (x) Ma
    ta, tb = np.trace(Ma), np.trace(Mb)
    la, lb = np.linalg.slogdet(Ma)[1], np.linalg.slogdet(Mb)[1]
    return float(ta * tb - (N_B * la + N_A * lb) - N_A * N_B)


def run(gamma, lr, seed, every=10):
    g = np.random.default_rng(seed)
    Sa, Sb = rspd(g, N_A, 100.0), rspd(g, N_B, 100.0)
    Ua, Ub = rorth(g, N_A), rorth(g, N_B)
    Sa2, Sb2 = Ua @ Sa @ Ua.T, Ub @ Sb @ Ub.T
    H = {0: (sqrtm(Sa), sqrtm(Sb)), 1: (sqrtm(Sa2), sqrtm(Sb2))}
    torch.manual_seed(seed)
    QL, exprs = pp.init_kron_plus(torch.zeros(N_A, N_B), 1.0, ["dense", "dense"])
    klt = (gamma, N_A) if gamma > 0 else None
    out = []
    for t in range(T_END + 1):
        ph = int(t >= T_SHIFT)
        if t % every == 0:
            Q = [q.numpy() for q in QL[0]]
            Pa, Pb = Q[0].T @ Q[0], Q[1].T @ Q[1]
            d = divergence(Pa, Pb, *((Sa, Sb) if ph == 0 else (Sa2, Sb2)))
            out.append(d if math.isfinite(d) else float("inf"))
        if t == T_END:
            break
        u = H[ph][0] @ g.standard_normal(N_A)
        v = H[ph][1] @ g.standard_normal(N_B)
        pp.update_quad_plus(QL, exprs, torch.tensor(np.outer(u, v)), lr=lr, betaL=0.9, damping=1e-9,
                            factor_types=["dense", "dense"], klt=klt)
    return np.array(out)


def metrics(h, every=10):
    ts = np.arange(len(h)) * every
    floor = float(np.mean(h[(ts >= 1500) & (ts < T_SHIFT)]))
    post = h[ts >= T_SHIFT]
    after = np.where((ts > T_SHIFT) & (h < 2 * floor))[0]
    lag = float(ts[after[0]] - T_SHIFT) if len(after) else float("nan")
    return {"floor": floor, "post_mean": float(np.mean(post)), "lag": lag, "peak": float(post.max())}


def main():
    res = {"protocol": __doc__.strip(), "lr_grid": LR_GRID, "gammas": GAMMAS, "tune_seeds": [100, 101, 102],
           "eval_seeds": [0, 1, 2, 3, 4], "tune": {}, "eval": {}}
    for gm in GAMMAS:
        sc = {}
        for lr in LR_GRID:
            sc[lr] = float(np.mean([metrics(run(gm, lr, s))["post_mean"] for s in (100, 101, 102)]))
            print(f"tune gamma {gm} lr {lr}: post-shift mean divergence {sc[lr]:.4f}", flush=True)
        best = min(sc, key=sc.get)
        res["tune"][str(gm)] = {"lr": best, "scores": {str(k): v for k, v in sc.items()},
                                "interior": LR_GRID[0] < best < LR_GRID[-1]}
        ev = [metrics(run(gm, best, s)) for s in range(5)]
        res["eval"][str(gm)] = ev
        f = lambda k: (float(np.mean([e[k] for e in ev])), float(np.std([e[k] for e in ev], ddof=1)))
        print(f"gamma {gm} lr {best}: floor {f('floor')}, post mean {f('post_mean')}, lag {f('lag')}", flush=True)
    summ = {}
    base = res["eval"]["0.0"]
    for gm in GAMMAS:
        ev = res["eval"][str(gm)]
        summ[str(gm)] = {k: {"mean": float(np.mean([e[k] for e in ev])), "sd": float(np.std([e[k] for e in ev], ddof=1))}
                         for k in ("floor", "post_mean", "lag")}
        d = np.array([e["post_mean"] - b["post_mean"] for e, b in zip(ev, base)])
        summ[str(gm)]["paired_post_mean_minus_gamma0"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if gm else 0.0}
    res["summary"] = summ
    print(json.dumps(summ, indent=1))
    json.dump(res, open(os.path.join(OUT, "psgd_plus_klt_option.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
