#!/usr/bin/env python3
"""Aurora's diagonal fit on real momentum buffers.

The 8 matrix momentum buffers (attention qkv/proj, MLP fc1/fc2, 2 layers) at
the end of the char-GPT RMNP run of exp_rmnp_lm.py (lr 0.01, seed 0, 2500
steps; the same trajectory as its `prices` mode, rerun here because MPS runs
are not bit-deterministic and no buffers are stored). For each buffer, in
Aurora's tall orientation (wide matrices transposed), with an exact SVD polar
oracle (verify_compositional_aurora_psgd.released_aurora_exact, beta = 1/2):

  * Muon's row-leverage coefficient of variation (CV of diag(UU^T));
  * diagonal-orbit feasibility: Newton on Barthe's potential from the
    release's cold start; feasible if the max leverage residual reaches
    1e-10 with bounded log-scales (reported: residual, iterations, the
    spread max q - min q of the balancing log-scales, i.e. log cond(D*));
  * for K in {1, 2, 4, 12} inner corrections: leverage CV, cond(D_K) =
    max d / min d of the accumulated diagonal state, and the alignment loss
    1 - <V, U_K> / ||V||_* (Muon has loss 0 by definition).

The square proj blocks reduce to Muon exactly (leverage is identically 1),
and are reported as such.

Output: assets/images/aurora_buffers.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

import verify_compositional_aurora_psgd as va  # noqa: E402

KS = (1, 2, 4, 12)


def released_with_state(x, iterations, beta=0.5, eps=1e-300):
    """released_aurora_exact (tall x), also returning the accumulated d."""
    m, n = x.shape
    target_row_sq = n / m
    d = 1.0 / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)
    u = va.polar(d * x)
    for _ in range(1, iterations):
        row_sq = np.sum(u * u, axis=1, keepdims=True)
        d = d * (target_row_sq / np.maximum(row_sq, eps * eps)) ** beta
        u = va.polar(d * x)
    return u, d.ravel()


def newton_balance(x, iters=100, tol=1e-10):
    m, n = x.shape
    r = n / m
    q = -np.log(np.linalg.norm(x, axis=1))
    res = np.inf
    for k in range(iters):
        lev = va.leverage_at_log_scale(x, q)[1]
        res = float(np.max(np.abs(lev - r)))
        if res < tol:
            return {"feasible": True, "iterations": k, "max_residual": res,
                    "log_scale_spread": float(q.max() - q.min())}
        step = -np.linalg.lstsq(va.barthe_hessian(x, q), 2.0 * (lev - r), rcond=1e-12)[0]
        # damped Newton: keep the step bounded so an infeasible orbit shows up
        # as a diverging log-scale spread instead of an overflow
        s = np.max(np.abs(step))
        q = q + (step if s < 2.0 else step * (2.0 / s))
    return {"feasible": False, "iterations": iters, "max_residual": res,
            "log_scale_spread": float(q.max() - q.min())}


def study(V):
    x = V if V.shape[0] >= V.shape[1] else V.T
    m, n = x.shape
    rec = {"shape_tall": [m, n]}
    muon = va.polar(x)
    rec["muon_leverage_cv"] = va.leverage_cv(muon)
    s = np.linalg.svd(x, compute_uv=False)
    rec["cond_V"] = float(s[0] / s[-1])
    if m == n:
        rec["note"] = "square: Aurora reduces to Muon"
        return rec
    rec["balance"] = newton_balance(x)
    rec["K"] = {}
    for K in KS:
        u, d = released_with_state(x, K)
        rec["K"][str(K)] = {"leverage_cv": va.leverage_cv(u), "cond_D": float(d.max() / d.min()),
                            "alignment": va.alignment_ratio(x, u),
                            "alignment_loss": 1.0 - va.alignment_ratio(x, u),
                            "stiefel_residual": va.stiefel_residual(u)}
    return rec


def main():
    import exp_rmnp_lm as E
    t0 = time.time()
    bufs, track, final_val = E.rmnp_trajectory()
    out = {"protocol": "end-of-training momentum buffers of the exp_rmnp_lm.py RMNP run "
                       "(lr 0.01, seed 0, 2500 steps); exact SVD polar; beta = 1/2; "
                       "wide matrices transposed to Aurora's tall orientation",
           "final_val_loss": final_val, "device": E.DEV, "matrices": {}}
    for name, V in zip(E.MAT_NAMES, bufs):
        out["matrices"][name] = study(V)
        r = out["matrices"][name]
        line = f"{name:8s} {r['shape_tall']}: Muon CV {r['muon_leverage_cv']:.3f}"
        if "K" in r:
            b = r["balance"]
            line += (f" | balance feasible={b['feasible']} res {b['max_residual']:.1e} "
                     f"spread {b['log_scale_spread']:.2f} | " +
                     "  ".join(f"K{K}: CV {r['K'][str(K)]['leverage_cv']:.2e} condD {r['K'][str(K)]['cond_D']:.1f} "
                               f"loss {r['K'][str(K)]['alignment_loss']:.3f}" for K in KS))
        print(line, flush=True)
    rect = [r for r in out["matrices"].values() if "K" in r]
    out["summary"] = {
        "rectangular_count": len(rect),
        "muon_cv_range_rect": [min(r["muon_leverage_cv"] for r in rect), max(r["muon_leverage_cv"] for r in rect)],
        "all_feasible": all(r["balance"]["feasible"] for r in rect),
        **{f"K{K}_median": {k: float(np.median([r["K"][str(K)][k] for r in rect]))
                            for k in ("leverage_cv", "cond_D", "alignment_loss")} for K in KS},
        **{f"K{K}_range": {k: [float(min(r["K"][str(K)][k] for r in rect)),
                               float(max(r["K"][str(K)][k] for r in rect))]
                           for k in ("leverage_cv", "cond_D", "alignment_loss")} for K in KS},
    }
    out["wall_s"] = time.time() - t0
    with open(os.path.join(OUT, "aurora_buffers.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
