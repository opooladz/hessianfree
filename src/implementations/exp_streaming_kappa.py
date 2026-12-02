"""PSGD's one-sided whitening fitter on ill-conditioned matrices: diagnosis and tracking.

Two experiments for the streamed-SVD post, both on 64x32 matrices M = U diag(s) V^T with
a log-spaced spectrum s = geomspace(1, 1/kappa, 32), so kappa_2(M) = kappa exactly.

  A. Fixed-matrix conditioning sweep, kappa in {1e1, 1e2, 1e3, 1e4}, 500 observations.
     Score: "settled steps" = first observation t after which the relative polar error
     stays <= 1e-3 through step 500 (not reached = censored at 501).
  B. Tracking tables at kappa in {1e2, 1e3}: fixed, slow Stiefel drift (0.01 per step) and
     fast Stiefel drift (0.10 per step) of both singular frames, spectrum held fixed.
     Score: relative polar error averaged over the final 10 of 500 observations.

Methods: the Part-1 teaching baseline (one block-power/QR step per observation, the
same streaming_svd_step as run_experiments.py) and the Q^0.5 E Q^1.5 comparator of
run_experiments.py (psgd_step, unchanged) with k in {1, 2, 4} Q updates per observation,
from either the scalar initialization of run_experiments.py (k = 1, 2, 4) or a whitened warm start
(k = 1, 2, 4 in both experiments)
Q0 = n^{1/4} (M0^T M0)^{-1/4} computed with one eigh of the first observation.

Tuning: for every (experiment, kappa, regime, k, init) cell, PSGD's preconditioner lr and
betaL are selected on seeds 0-9 from the grid below; the grid is extended automatically
if the selected value lands on an edge.  Reported numbers use held-out seeds 10-29.

Diagnosis (checked here empirically): near the fixed point, an off-diagonal error between
singular directions i, j of the fitted P contracts by 1 - lr*(r^{1/2} + r^{-1/2}) per
update, r = s_i/s_j, when the running normaliser L is ~2n (its value at the fixed point).
The fit is therefore stable only for lr < 2/(sqrt(kappa) + 1/sqrt(kappa)), and a stable
lr needs O(sqrt(kappa)) updates to fit the weak directions from a scalar start.

Writes assets/images/streaming_kappa.json and assets/images/streaming_kappa.png.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_experiments import psgd_step, init_q0p5eq1p5, streaming_svd_step, rel_fro_err, true_polar_right, norm_lower_bound_spd  # noqa: E402

OUT = HERE.parents[1] / "assets" / "images"
N, M = 64, 32
STEPS = 500
TOL = 1e-3
TUNE_SEEDS = list(range(10))
EVAL_SEEDS = list(range(10, 30))
KS = (1, 2, 4)
LR_GRID = [0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]
BETA_GRID = [0.5, 0.8, 0.95]
SWEEP_KAPPAS = (1e1, 1e2, 1e3, 1e4)
TRACK_KAPPAS = (1e2, 1e3)
REGIMES = {"fixed": 0.0, "slow_drift": 0.01, "fast_drift": 0.10}
TRACK_REGIMES = ("fixed", "slow_drift", "fast_drift")


def reduced_qr(a):
    q, r = np.linalg.qr(a, mode="reduced")
    s = np.sign(np.diag(r)); s[s == 0] = 1
    return q * s


def stiefel_drift(q, scale, rng):
    if scale == 0:
        return q
    z = rng.standard_normal(q.shape)
    qtz = q.T @ z
    z -= q @ (0.5 * (qtz + qtz.T))
    prop = reduced_qr(q + scale * z / np.sqrt(q.shape[0]))
    s = np.sign(np.sum(q * prop, axis=0)); s[s == 0] = 1
    return prop * s


def make_stream(seed, kappa, drift):
    rng = np.random.default_rng(seed)
    u = reduced_qr(rng.standard_normal((N, M)))
    v = reduced_qr(rng.standard_normal((M, M)))
    s = np.geomspace(1.0, 1.0 / kappa, M)
    mats, targets = [], []
    for _ in range(STEPS):
        mats.append((u * s) @ v.T)
        targets.append(u @ v.T)
        u = stiefel_drift(u, drift, rng)
        v = stiefel_drift(v, drift, rng)
    return mats, targets


def warm_q(m0):
    w, vecs = np.linalg.eigh(m0.T @ m0)
    return (N ** 0.25) * (vecs * np.clip(w, 1e-300, None) ** -0.25) @ vecs.T


def run_psgd(stream, seed, k, init, lr, betaL):
    mats, targets = stream
    rng = np.random.default_rng(100_000 + seed)
    q0 = init_q0p5eq1p5(mats[0].T) if init == "scalar" else warm_q(mats[0])
    state = (q0, 0.0)
    errs = np.empty(STEPS)
    for t, (mt, tt) in enumerate(zip(mats, targets)):
        for _ in range(k):
            state, x = psgd_step(mt, state, rng, lr=lr, betaL=betaL)
        e = rel_fro_err(x / np.sqrt(N), tt)
        errs[t] = e if np.isfinite(e) else 1e3
    return errs


def _common_fit_terms(Q, P, G, rng, betaL, L, damping=1e-9):
    noise = rng.standard_normal(G.shape)
    Gd = G + (damping + np.finfo(G.dtype).eps * np.abs(G)) * noise
    Pg = P @ Gd
    E = Pg @ Pg.T
    n = G.shape[1]
    ell = norm_lower_bound_spd(E, rng) + n
    L = max(betaL * L + (1 - betaL) * ell, ell)
    return E, n, L


def quad_step(M, state, rng, lr, betaL):
    """numpy port of psgd.py update_precond_kron_whiten_quad for one dense factor (P = Q^T Q, Q symmetric)."""
    Q, L = state
    G = M.T
    E, n, L = _common_fit_terms(Q, Q.T @ Q, G, rng, betaL, L)
    p = Q - lr / 2 / L * (E @ Q - n * Q)
    p = p - lr / 2 / L * (p @ E - n * p)
    Q = (p + p.T) / 2
    return (Q, L), (Q.T @ Q @ G).T


def quad4p_step(M, state, rng, lr, betaL):
    """numpy port of psgd.py update_precond_kron_whiten_quad4p (fits P directly)."""
    P, L = state
    G = M.T
    E, n, L = _common_fit_terms(P, P, G, rng, betaL, L)
    p = P - lr / L * (E @ P - n * P)
    p = p - lr / L * (p @ E - n * p)
    P = (p + p.T) / 2
    return (P, L), (P @ G).T


def adaptive_step(M, state, rng, c, betaL):
    """Q^0.5 E Q^1.5 step (run_experiments.psgd_step) with lr = c * 2/(sqrt(k)+1/sqrt(k)),
    k = cond(Q^T Q) estimated from the current factor (at the fixed point cond(P) = kappa(M))."""
    Q, L = state
    w = np.linalg.eigvalsh(Q.T @ Q)
    kap = max(w[-1] / max(w[0], 1e-300), 1.0)
    lr = c * 2.0 / (np.sqrt(kap) + 1.0 / np.sqrt(kap))
    return psgd_step(M, state, rng, lr=lr, betaL=betaL)


ARMS = {"quad": quad_step, "quad4p": quad4p_step, "adaptive": adaptive_step}
ADAPT_GRID = [4.0, 2.0, 1.0, 0.5, 0.25]


def run_arm(stream, seed, arm, k, lr, betaL):
    mats, targets = stream
    rng = np.random.default_rng(100_000 + seed)
    q0 = init_q0p5eq1p5(mats[0].T)
    state = (q0 @ q0 if arm == "quad4p" else q0, 0.0)
    step = ARMS[arm]
    errs = np.empty(STEPS)
    for t, (mt, tt) in enumerate(zip(mats, targets)):
        for _ in range(k):
            state, x = step(mt, state, rng, lr, betaL)
        e = rel_fro_err(x / np.sqrt(N), tt)
        errs[t] = e if np.isfinite(e) else 1e3
    return errs


def run_baseline(stream):
    mats, targets = stream
    v = np.eye(M)
    errs = np.empty(STEPS)
    for t, (mt, tt) in enumerate(zip(mats, targets)):
        v, x = streaming_svd_step(mt, v)
        errs[t] = rel_fro_err(x, tt)
    return errs


def settled(errs):
    bad = np.nonzero(errs > TOL)[0]
    if len(bad) == 0:
        return 1
    return int(bad[-1]) + 2 if bad[-1] < STEPS - 1 else STEPS + 1


def score(errs, exp):
    return settled(errs) + 1e-3 * float(np.mean(errs[-10:])) if exp == "sweep" else float(np.mean(errs[-10:]))


BETA_LADDER = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999]


def _pick(cache, lrs, betas, tol=1e-9):
    """Best (lr, betaL); among ties (relative tol) prefer the most central betaL, then larger lr."""
    pts = [(lr, b) for lr in lrs for b in betas]
    best = min(cache[p] for p in pts)
    ties = [p for p in pts if cache[p] <= best + tol * max(1.0, abs(best))]
    bs = sorted(betas)
    mid = bs[len(bs) // 2]
    return min(ties, key=lambda p: (abs(BETA_LADDER.index(p[1]) - BETA_LADDER.index(mid)) if p[1] in BETA_LADDER else 0, -p[0]))


def _extend_beta(best_b, betas):
    """Next ladder value beyond the edge the selection sits on, or None at the ladder's end."""
    bs = sorted(betas)
    if best_b == bs[0]:
        lower = [b for b in BETA_LADDER if b < bs[0]]
        return lower[-1] if lower else None
    if best_b == bs[-1]:
        upper = [b for b in BETA_LADDER if b > bs[-1]]
        return upper[0] if upper else None
    return None


def tune(streams, k, init, exp, runner=None, lr_grid=None):
    """Grid search on the tuning seeds, extending lr past a strictly-better edge and betaL along
    BETA_LADDER past any edge, until the selection is interior or the ladder ends (0 or 0.999)."""
    runner = runner or (lambda st, s, lr, b: run_psgd(st, s, k, init, lr, b))
    lrs, betas = list(lr_grid or LR_GRID), list(BETA_GRID)
    cache = {}
    for _ in range(12):
        for lr in lrs:
            for b in betas:
                if (lr, b) not in cache:
                    cache[(lr, b)] = float(np.mean([score(runner(streams[s], s, lr, b), exp) for s in TUNE_SEEDS]))
        best = _pick(cache, lrs, betas)
        ls, extended = sorted(lrs), False
        if best[0] == ls[-1] and cache[best] < cache.get((ls[-2], best[1]), np.inf) and best[0] < 64:
            lrs.append(best[0] * 2); extended = True
        if best[0] == ls[0] and cache[best] < cache.get((ls[1], best[1]), np.inf) - 1e-12 and best[0] > 1e-4:
            lrs.append(best[0] / 2); extended = True
        nb = _extend_beta(best[1], betas)
        if nb is not None:
            betas.append(nb); extended = True
        if not extended:
            break
    return {"lr": best[0], "betaL": best[1], "tune_score": cache[best],
            "lr_grid": sorted(lrs), "betaL_grid": sorted(betas),
            "edge_lr": best[0] in (min(lrs), max(lrs)), "edge_betaL": best[1] in (min(betas), max(betas)),
            "grid_scores": {f"{a}_{b}": v for (a, b), v in cache.items()}}


def summarize(errs_by_seed):
    fin = np.array([float(np.mean(e[-10:])) for e in errs_by_seed])
    st = np.array([settled(e) for e in errs_by_seed])
    return {"final10_mean": float(fin.mean()), "final10_sd": float(fin.std(ddof=1)),
            "final10_per_seed": fin.tolist(),
            "settled_median": float(np.median(st)), "settled_frac": float(np.mean(st <= STEPS)),
            "settled_per_seed": st.tolist()}


def entries():
    """Every independent job: (exp, kappa, regime, init, k); k = 0 means the baseline."""
    out = []
    cells = [("sweep", k, "fixed") for k in SWEEP_KAPPAS] + [("tracking", k, r) for k in TRACK_KAPPAS for r in TRACK_REGIMES]
    for exp, kappa, regime in cells:
        out.append((exp, kappa, regime, "base", 0))
        for init in ("scalar", "warm"):
            for k in KS:
                out.append((exp, kappa, regime, init, k))
        if exp == "tracking" and regime != "fixed":
            out.append((exp, kappa, regime, "scalar", 8))
            out.append((exp, kappa, regime, "scalar", 16))
            for arm in ARMS:
                for k in (1, 4):
                    out.append((exp, kappa, regime, arm, k))
    return out


def part_name(exp, kappa, regime, init, k):
    return f"{exp}_{kappa:.0e}_{regime}_{init}_k{k}.json"


def run_entry(exp, kappa, regime, init, k):
    drift = REGIMES[regime]
    seeds = EVAL_SEEDS if init == "base" else TUNE_SEEDS + EVAL_SEEDS
    streams = {s: make_stream(s, kappa, drift) for s in seeds}
    if init == "base":
        errs = [run_baseline(streams[s]) for s in EVAL_SEEDS]
        out = summarize(errs)
    elif init in ARMS:
        runner = lambda st, s, lr, b: run_arm(st, s, init, k, lr, b)
        hp = tune(streams, k, init, exp, runner=runner, lr_grid=ADAPT_GRID if init == "adaptive" else None)
        errs = [runner(streams[s], s, hp["lr"], hp["betaL"]) for s in EVAL_SEEDS]
        out = {**hp, **summarize(errs)}
    else:
        hp = tune(streams, k, init, exp)
        errs = [run_psgd(streams[s], s, k, init, hp["lr"], hp["betaL"]) for s in EVAL_SEEDS]
        out = {**hp, **summarize(errs)}
    out["median_curve"] = np.median(np.array(errs), axis=0).tolist()
    return out


def merge(parts_dir):
    res = {"config": CONFIG, "sweep": {}, "tracking": {}}
    for exp, kappa, regime, init, k in entries():
        key = f"{kappa:.0e}" if exp == "sweep" else f"{kappa:.0e}_{regime}"
        cellr = res[exp].setdefault(key, {"kappa": kappa, "regime": regime, "drift": REGIMES[regime],
                                          "stability_bound_lr": 2 / (np.sqrt(kappa) + 1 / np.sqrt(kappa))})
        name = "baseline_k1" if init == "base" else (f"arm_{init}_k{k}" if init in ARMS else f"psgd_{init}_k{k}")
        cellr[name] = json.load(open(Path(parts_dir) / part_name(exp, kappa, regime, init, k)))
    json.dump(res, open(OUT / "streaming_kappa.json", "w"), indent=1)
    plot(res)
    return res


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_BG, C_TEXT, C_PSGD, C_CMP = "#e8e4df", "#12151a", "#7a3535", "#4c5159"
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG,
                         "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
                         "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5, "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    ax = axes[0]
    kap = np.array(SWEEP_KAPPAS)
    ax.plot(kap, [res["sweep"][f"{k:.0e}"]["baseline_k1"]["settled_median"] for k in kap], "o-", color=C_CMP,
            label="Part-1 baseline, one step per observation")
    shades = {1: "#c99a9a", 2: "#a05656", 4: C_PSGD}
    for k in KS:
        ys = [res["sweep"][f"{kk:.0e}"][f"psgd_scalar_k{k}"]["settled_median"] for kk in kap]
        ax.plot(kap, ys, "s-", color=shades[k], label=f"PSGD, scalar start, {k} update{'s' if k > 1 else ''} per observation")
        cens = [(kk, y) for kk, y in zip(kap, ys) if y > STEPS]
        if cens:
            ax.plot(*zip(*cens), "s", mfc="white", mec=shades[k], ms=7)
    ax.plot(kap, 40 * np.sqrt(kap / 10), ":", color=C_TEXT, lw=1, label=r"$\propto\sqrt{\kappa}$")
    ax.axhline(STEPS + 1, color=C_TEXT, lw=0.6, ls="--")
    ax.annotate("not settled within 500 (open marker)", (12, STEPS * 1.08), fontsize=11)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa_2(M)$"); ax.set_ylabel("observations until error stays\nbelow 1e-3 (median)")
    ax.set_title("fixed 64×32 matrix, 20 held-out seeds", fontsize=12)
    ax.grid(True, which="both", alpha=0.3); ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax = axes[1]
    for k in KS:
        lrs = [res["sweep"][f"{kk:.0e}"][f"psgd_scalar_k{k}"]["lr"] for kk in kap]
        ax.plot(kap, lrs, "s", color=shades[k], label=f"selected lr, k={k}")
    kk = np.geomspace(5, 2e4, 100)
    ax.plot(kk, 2 / (np.sqrt(kk) + 1 / np.sqrt(kk)), "-", color=C_CMP, label=r"stability bound $2/(\sqrt{\kappa}+1/\sqrt{\kappa})$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa_2(M)$"); ax.set_ylabel("preconditioner learning rate")
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("selected PSGD learning rate (seeds 0–9)\nand the predicted bound", fontsize=12)
    ax.grid(True, which="both", alpha=0.3); ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(OUT / "streaming_kappa.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


CONFIG = {"n": N, "m": M, "steps": STEPS, "tol": TOL, "tune_seeds": TUNE_SEEDS, "eval_seeds": EVAL_SEEDS,
          "ks": KS, "lr_grid_initial": LR_GRID, "betaL_grid_initial": BETA_GRID,
          "spectrum": "geomspace(1, 1/kappa, 32)", "regimes_stiefel_drift": REGIMES,
          "settled_definition": "first observation after which relative polar error stays <= tol through the last step; 501 = not settled",
          "sweep_selection": "mean settled steps over tuning seeds, unsettled counted as 501 (ties: smaller final-10 error, then larger lr)",
          "tracking_selection": "mean final-10 error over tuning seeds",
          "psgd": "run_experiments.psgd_step, unchanged; X/sqrt(n) scored against polar(M)",
          "data_rng": "seed", "psgd_rng": "100000 + seed",
          "execution": "one process per entry (python exp_streaming_kappa.py entry <index> <parts_dir>), merged with 'merge <parts_dir>'"}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for i, e in enumerate(entries()):
            print(i, *e)
    elif cmd == "entry":
        i, parts = int(sys.argv[2]), Path(sys.argv[3])
        parts.mkdir(parents=True, exist_ok=True)
        e = entries()[i]
        t0 = time.time()
        r = run_entry(*e)
        r["wall_seconds"] = time.time() - t0
        json.dump(r, open(parts / part_name(*e), "w"))
        print(i, *e, f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "merge":
        merge(sys.argv[2])
    elif cmd == "plot":
        plot(json.load(open(OUT / "streaming_kappa.json")))
