"""The streamed SVD baseline as a corner of one-sided PSGD: diagonal whitening in a carried basis.

The Part-1 output is U V^T = M V D^{-1} V^T with D = diag(||M v_i||).  D^{-1} is exactly the
fixed point of one-sided *diagonal* whitening of the rotated matrix M V: a diagonal P with
P diag((MV)^T MV) P = I has p_i = 1/||M v_i||.  So the baseline is "carried basis (one block-power
step per observation) + exact diagonal whitening fit".  This script checks that reading on the
ill-conditioned drifting streams of exp_streaming_kappa.py, with three arms:

  basis_exactdiag  carried basis + exact diagonal fit           (must reproduce the baseline)
  basis_psgddiag   carried basis + k online Q^0.5 E Q^1.5 updates of a *diagonal* Q, k in {1, 2, 4}
                   (psgd.py's diagonal branch: q <- q (1 - lr/L (E_ii - n)), L its running norm bound)
  dense            the dense-Q comparator of the post (numbers read from streaming_kappa.json)

Linearized at its fixed point, every diagonal coordinate contracts by 1 - 2 lr per update whatever
the singular values are, so the diagonal fit has no sqrt(kappa) step bound; the conditioning lives in
the orthonormal frame, which the power step tracks at the spectral-gap rate.

lr and betaL are tuned on seeds 0-9 (lr extended past any edge), reported on held-out seeds 10-29,
score = mean relative polar error over the final 10 of 500 observations, as in streaming_kappa.json.
Writes assets/images/streaming_basis_diag.json.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp_streaming_kappa as K  # noqa: E402
from run_experiments import colnorm, rel_fro_err  # noqa: E402

OUT = HERE.parents[1] / "assets" / "images"
N, M = K.N, K.M
CELLS = [(1e2, "slow_drift"), (1e2, "fast_drift"), (1e3, "slow_drift"), (1e3, "fast_drift")]
KS = [1, 2, 4]
LRS = [0.1, 0.2, 0.4, 0.8]
BETAS = [0.0, 0.5, 0.9]
TUNE, EVAL = list(range(10)), list(range(10, 30))


def power_basis(M_, V_prev):
    A = M_.T @ colnorm(M_ @ V_prev)
    V, _ = np.linalg.qr(A, mode="reduced")
    return V


def run(args):
    kappa, regime, seed, arm, k, lr, betaL = args
    mats, targets = K.make_stream(seed, kappa, K.REGIMES[regime])
    V = np.eye(M)
    q = None
    L = 0.0
    errs = []
    for mt, tt in zip(mats, targets):
        V = power_basis(mt, V)
        MV = mt @ V
        if arm == "basis_exactdiag":
            X = colnorm(MV) @ V.T
        else:
            a = np.sum(MV * MV, axis=0)  # diag((MV)^T MV)
            if q is None:
                q = (np.mean(np.abs(MV) ** 4) + 1e-36) ** (-1 / 8) * np.ones(M)
            for _ in range(k):
                E = q ** 4 * a
                ell = float(np.max(E)) + N
                L = max(betaL * L + (1 - betaL) * ell, ell)
                q = q * (1 - lr / L * (E - N))
            X = (MV * q ** 2) @ V.T / np.sqrt(N)
        e = rel_fro_err(X, tt)
        errs.append(e if np.isfinite(e) else 1e3)
    return float(np.mean(errs[-10:]))


def main():
    out = {"doc": __doc__, "config": {"cells": CELLS, "ks": KS, "lr_grid_initial": LRS, "betaL_grid": BETAS,
                                      "tune_seeds": TUNE, "eval_seeds": EVAL, "steps": K.STEPS}, "cells": {}}
    ctx = mp.get_context("fork")
    with ctx.Pool(10) as pool:
        for kappa, regime in CELLS:
            key = f"{kappa:.0e}_{regime}"
            cell = {}
            ex = pool.map(run, [(kappa, regime, s, "basis_exactdiag", 1, 0, 0) for s in EVAL])
            base = pool.map(lambda_base, [(kappa, regime, s) for s in EVAL])
            cell["basis_exactdiag"] = {"mean": float(np.mean(ex)), "sd": float(np.std(ex, ddof=1))}
            cell["baseline_k1"] = {"mean": float(np.mean(base)), "sd": float(np.std(base, ddof=1)),
                                   "max_abs_diff_vs_exactdiag": float(np.max(np.abs(np.array(ex) - np.array(base))))}
            for k in KS:
                lrs, cache = list(LRS), {}
                for _ in range(8):
                    todo = [(lr, b) for lr in lrs for b in BETAS if (lr, b) not in cache]
                    res = pool.map(run, [(kappa, regime, s, "basis_psgddiag", k, lr, b) for lr, b in todo for s in TUNE])
                    for j, (lr, b) in enumerate(todo):
                        cache[(lr, b)] = float(np.mean(res[j * len(TUNE):(j + 1) * len(TUNE)]))
                    best = min(cache, key=cache.get)
                    if best[0] == max(lrs) and best[0] < 1.0:
                        lrs.append(round(min(best[0] * 1.25, 1.0), 4))
                    elif best[0] == min(lrs) and best[0] > 1e-3:
                        lrs.append(best[0] / 2)
                    else:
                        break
                ev = pool.map(run, [(kappa, regime, s, "basis_psgddiag", k, best[0], best[1]) for s in EVAL])
                cell[f"basis_psgddiag_k{k}"] = {"lr": best[0], "betaL": best[1], "lr_grid": sorted(lrs),
                                                "edge_lr": best[0] in (min(lrs), max(lrs)),
                                                "mean": float(np.mean(ev)), "sd": float(np.std(ev, ddof=1))}
            out["cells"][key] = cell
            print(key, {a: round(v["mean"], 6) for a, v in cell.items()}, flush=True)
    json.dump(out, open(OUT / "streaming_basis_diag.json", "w"), indent=1)


def lambda_base(args):
    kappa, regime, seed = args
    errs = K.run_baseline(K.make_stream(seed, kappa, K.REGIMES[regime]))
    return float(np.mean(errs[-10:]))


if __name__ == "__main__":
    main()
