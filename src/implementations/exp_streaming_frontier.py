"""Matched-compute drift frontier: Part-1 baseline vs PSGD, both with an iteration knob.

Streams are those of run_experiments.py / streaming_iteration_budget.py (Gaussian matrix,
Gaussian drift M <- (1-d) M + d N, optional observation noise 0.1, 100 observations),
at 64x32 and 512x128, for 5%, 10%, 15% drift and 5% drift + noise.

  baseline k = 1..5   k Part-1 block-power/QR steps on the current observation
  PSGD     k = 1..4   k Q^0.5 E Q^1.5 updates (run_experiments.psgd_step) on the current
                      observation, then the output; scalar initialization from the first
                      observation, scored as X / sqrt(n) against polar(clean M).

PSGD's lr and betaL are selected separately for every (size, scenario, k) on seeds 0-9 by
mean final-10 error, from the grid below, extended automatically past any edge.  Reported
errors use held-out seeds 10-29 (mean, sample sd, and paired difference against the
baseline k whose time is closest from above).

Timing is a NumPy CPU measurement (median of interleaved, randomly ordered blocks on one
fixed matrix, single-threaded BLAS) run as its own job; the cost axis is k times the
measured one-update time of each method family.  It is a same-implementation reference,
not an accelerator benchmark.

Writes assets/images/streaming_frontier.json and assets/images/streaming_iteration_budget.png
(the post's existing figure name).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_experiments import psgd_step, init_q0p5eq1p5, streaming_svd_step, rel_fro_err, true_polar_right  # noqa: E402

OUT = HERE.parents[1] / "assets" / "images"
STEPS = 100
TUNE_SEEDS = list(range(10))
EVAL_SEEDS = list(range(10, 30))
BASE_KS = (1, 2, 3, 4, 5)
PSGD_KS = (1, 2, 3, 4)
LR_GRID = [0.2, 0.35, 0.5, 0.7, 1.0]
BETA_GRID = [0.5, 0.7, 0.9]
SIZES = [(64, 32), (512, 128)]
TITLES = {"drift5": "5% drift", "drift10": "10% drift", "drift15": "15% drift", "drift5_noise": "5% drift + noise"}
SCENARIOS = {"drift5": (0.05, 0.0), "drift10": (0.10, 0.0), "drift15": (0.15, 0.0), "drift5_noise": (0.05, 0.1)}


def make_stream(seed, n, m, drift, noise):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, m))
    out = []
    for t in range(STEPS):
        if t:
            M = (1.0 - drift) * M + drift * rng.standard_normal((n, m))
        clean = M.copy()
        obs = clean + noise * rng.standard_normal((n, m)) if noise else clean
        out.append((obs, true_polar_right(clean)))
    return out


def base_err(stream, k):
    m = stream[0][0].shape[1]
    V = np.eye(m)
    errs = []
    for obs, tgt in stream:
        for _ in range(k):
            V, X = streaming_svd_step(obs, V)
        errs.append(rel_fro_err(X, tgt))
    return float(np.mean(errs[-10:]))


def psgd_err(stream, seed, k, lr, betaL):
    n = stream[0][0].shape[0]
    rng = np.random.default_rng(100_000 + seed)
    st = (init_q0p5eq1p5(stream[0][0].T), 0.0)
    errs = []
    for obs, tgt in stream:
        for _ in range(k):
            st, X = psgd_step(obs, st, rng, lr=lr, betaL=betaL)
        e = rel_fro_err(X / np.sqrt(n), tgt)
        errs.append(e if np.isfinite(e) else 1e3)
    return float(np.mean(errs[-10:]))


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


def tune(streams, k):
    """Grid search on the tuning seeds, extending lr past an edge and betaL along BETA_LADDER past
    any edge, until the selection is interior or the ladder ends (0 or 0.999)."""
    lrs, betas, cache = list(LR_GRID), list(BETA_GRID), {}
    for _ in range(12):
        for lr in lrs:
            for b in betas:
                if (lr, b) not in cache:
                    cache[(lr, b)] = float(np.mean([psgd_err(streams[s], s, k, lr, b) for s in TUNE_SEEDS]))
        best = _pick(cache, lrs, betas)
        ext = False
        if best[0] == max(lrs) and best[0] < 4:
            lrs.append(round(best[0] * 1.4, 4)); ext = True
        if best[0] == min(lrs) and best[0] > 0.02:
            lrs.append(round(best[0] / 1.75, 4)); ext = True
        nb = _extend_beta(best[1], betas)
        if nb is not None:
            betas.append(nb); ext = True
        if not ext:
            break
    return {"lr": best[0], "betaL": best[1], "tune_mean": cache[best], "lr_grid": sorted(lrs), "betaL_grid": sorted(betas),
            "edge": best[0] in (min(lrs), max(lrs)) or best[1] in (min(betas), max(betas)),
            "edge_lr": best[0] in (min(lrs), max(lrs)), "edge_betaL": best[1] in (min(betas), max(betas)),
            "grid_scores": {f"{a}_{b}": v for (a, b), v in cache.items()}}


def timing(n, m, hps, blocks=15, inner=20):
    rng = np.random.default_rng(123)
    M = rng.standard_normal((n, m))
    methods = [f"base_k{k}" for k in BASE_KS] + [f"psgd_k{k}" for k in PSGD_KS]
    samples = {x: [] for x in methods}
    for blk in range(blocks):
        for meth in rng.permutation(methods):
            k = int(meth.split("_k")[1])
            V = np.eye(m)
            st = (init_q0p5eq1p5(M.T), 0.0)
            arng = np.random.default_rng(blk)
            lr, b = (hps[k]["lr"], hps[k]["betaL"]) if meth.startswith("psgd") else (0.5, 0.7)
            t = time.perf_counter()
            for _ in range(inner):
                for _ in range(k):
                    if meth.startswith("base"):
                        V, _x = streaming_svd_step(M, V)
                    else:
                        st, _x = psgd_step(M, st, arng, lr=lr, betaL=b)
            samples[meth].append((time.perf_counter() - t) / inner * 1e6)
    return {x: {"median_us": float(np.median(v)), "q25_us": float(np.quantile(v, 0.25)), "q75_us": float(np.quantile(v, 0.75))}
            for x, v in samples.items()}


CONFIG = {"steps": STEPS, "tune_seeds": TUNE_SEEDS, "eval_seeds": EVAL_SEEDS, "base_ks": BASE_KS, "psgd_ks": PSGD_KS,
          "lr_grid_initial": LR_GRID, "betaL_grid_initial": BETA_GRID, "scenarios": SCENARIOS,
          "sizes": SIZES, "score": "relative polar error, mean over final 10 observations",
          "note": "multi-step outputs: each of the k inner calls reconstructs the output; only the last is scored",
          "execution": "one process per entry (entry <i> <parts_dir>), timing entries run alone afterwards, then merge <parts_dir>"}


def entries():
    out = []
    for n, m in SIZES:
        for name in SCENARIOS:
            out.append(("base", n, m, name, 0))
            for k in PSGD_KS:
                out.append(("psgd", n, m, name, k))
    return out


def run_entry(fam, n, m, name, k):
    drift, noise = SCENARIOS[name]
    seeds = EVAL_SEEDS if fam == "base" else TUNE_SEEDS + EVAL_SEEDS
    streams = {s: make_stream(s, n, m, drift, noise) for s in seeds}
    if fam == "base":
        out = {}
        for kk in BASE_KS:
            v = np.array([base_err(streams[s], kk) for s in EVAL_SEEDS])
            out[f"base_k{kk}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "per_seed": v.tolist()}
        return out
    hp = tune(streams, k)
    v = np.array([psgd_err(streams[s], s, k, hp["lr"], hp["betaL"]) for s in EVAL_SEEDS])
    return {f"psgd_k{k}": {**hp, "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "per_seed": v.tolist()}}


def merge(parts):
    parts = Path(parts)
    res = {"config": CONFIG, "cells": {}}
    for fam, n, m, name, k in entries():
        c = res["cells"].setdefault(f"{n}x{m}_{name}", {"n": n, "m": m, "scenario": name})
        c.update(json.load(open(parts / f"{fam}_{n}x{m}_{name}_k{k}.json")))
    for n, m in SIZES:
        res[f"timing_{n}x{m}"] = json.load(open(parts / f"timing_{n}x{m}.json"))
    finalize(res)


def model_time(res, n, m, meth):
    """k times the measured one-update time of the same family (the raw multi-k timings on the
    shared machine were not monotone in k, so the cost model uses the k = 1 measurement)."""
    fam, k = meth.split("_k")
    return int(k) * res[f"timing_{n}x{m}"][f"{fam}_k1"]["median_us"]


def finalize(res):
    # paired comparisons: each PSGD k against the cheapest baseline k that is at least as slow
    for key, c in res["cells"].items():
        tm = {f"{f}_k{k}": {"median_us": model_time(res, c["n"], c["m"], f"{f}_k{k}")}
              for f, ks in (("base", BASE_KS), ("psgd", PSGD_KS)) for k in ks}
        res[f"model_time_{c['n']}x{c['m']}"] = {k: v["median_us"] for k, v in tm.items()}
        for k in PSGD_KS:
            tp = tm[f"psgd_k{k}"]["median_us"]
            slower = [kk for kk in BASE_KS if tm[f"base_k{kk}"]["median_us"] >= tp]
            kk = min(slower) if slower else max(BASE_KS)
            d = np.array(c[f"base_k{kk}"]["per_seed"]) - np.array(c[f"psgd_k{k}"]["per_seed"])
            c[f"psgd_k{k}"]["matched_base_k"] = kk
            c[f"psgd_k{k}"]["base_minus_psgd"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                                                  "ci95": [float(d.mean() - 2.093 * d.std(ddof=1) / np.sqrt(len(d))),
                                                           float(d.mean() + 2.093 * d.std(ddof=1) / np.sqrt(len(d)))]}
    res["time_model"] = "k x median one-update time (k=1 timing) of the same method family"
    json.dump(res, open(OUT / "streaming_frontier.json", "w"), indent=1)
    plot(res)


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_BG, C_TEXT, C_PSGD, C_CMP = "#e8e4df", "#12151a", "#7a3535", "#4c5159"
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG,
                         "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
                         "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5, "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(4, 2, figsize=(10, 13))
    for row, (n, m) in enumerate(SIZES):
        tm = {k: {"median_us": v} for k, v in res[f"model_time_{n}x{m}"].items()}
        for col, name in enumerate(SCENARIOS):
            ax = axes[col, row]
            c = res["cells"][f"{n}x{m}_{name}"]
            for fam, ks, colr, mk, lab in (("base", BASE_KS, C_CMP, "o", "Part-1 baseline, k steps"),
                                           ("psgd", PSGD_KS, C_PSGD, "s", "PSGD, k Q updates")):
                xs = [tm[f"{fam}_k{k}"]["median_us"] for k in ks]
                ys = [c[f"{fam}_k{k}"]["mean"] for k in ks]
                es = [1.96 * c[f"{fam}_k{k}"]["sd"] / np.sqrt(len(EVAL_SEEDS)) for k in ks]
                ax.errorbar(xs, ys, yerr=es, marker=mk, color=colr, ms=5, capsize=2, lw=1.4, label=lab)
                for k, x, y in zip(ks, xs, ys):
                    ax.annotate(f"k={k}", (x, y), xytext=(3, 3), textcoords="offset points", fontsize=11, color=colr)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 3.0)))
            ax.xaxis.set_major_formatter(matplotlib.ticker.LogFormatterSciNotation(labelOnlyBase=False))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{n}×{m}, {TITLES[name]}", fontsize=12.5)
            if col == len(SCENARIOS) - 1:
                ax.set_xlabel("CPU µs per observation (k × one update)", fontsize=12)
            if row == 0:
                ax.set_ylabel("final-10 relative polar\nerror (held-out)")
            ax.grid(True, which="both", alpha=0.3)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=12, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT / "streaming_iteration_budget.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for i, e in enumerate(entries()):
            print(i, *e)
    elif cmd == "entry":
        i, parts = int(sys.argv[2]), Path(sys.argv[3])
        parts.mkdir(parents=True, exist_ok=True)
        fam, n, m, name, k = entries()[i]
        t0 = time.time()
        json.dump(run_entry(fam, n, m, name, k), open(parts / f"{fam}_{n}x{m}_{name}_k{k}.json", "w"))
        print(i, fam, n, m, name, k, f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "timing":
        n, m, parts = int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
        hps = {k: {"lr": 0.7, "betaL": 0.5} for k in PSGD_KS}
        json.dump(timing(n, m, hps, blocks=31, inner=40), open(parts / f"timing_{n}x{m}.json", "w"))
    elif cmd == "merge":
        merge(sys.argv[2])
    elif cmd == "finalize":
        r = json.load(open(OUT / "streaming_frontier.json"))
        finalize(r)
    elif cmd == "plot":
        plot(json.load(open(OUT / "streaming_frontier.json")))
