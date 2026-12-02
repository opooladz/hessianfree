#!/usr/bin/env python3
"""Family versus preconditioner rate on the symmetry post's vocabulary benchmark, for the
post "PSGD With the Series' Dials".

The benchmark (exp_symmetry_lm.py: word-level GPT on tiny-shakespeare, vocab 4096, d = 64,
2 layers, 1500 steps; body matrices Muon, vectors AdamW) varies only the optimizer of the
two 4096 x 64 vocabulary matrices.  Here every arm goes through the same module
(psgd_plus.KronWhitenPlus, Q0.5EQ1.5 chart, momentum whitening, clip 1.0), and only two
things change:

    family          default dial  (diag on the 4096 side, dense on the 64 side)
                    one-sided     (scalar on the 4096 side, dense on the 64 side)
    lr_precond      0.1, 0.5
    damping         0, 1e-5, 1e-4, 1e-3 (extended upward while the best is the largest)

For each of the 4 (family, lr_precond) cells the parameter learning rate is selected on
seed 0 at damping 0 (LR_GRID, extended by half-decades whenever the best rate is on its
edge), the damping grid is then tried at that rate and the best kept, and the cell is
run at its selected (rate, damping) on seeds 1-5 (disjoint from the selection seed).
Damping is a tuned knob of each cell rather than a third factor with its own five-seed
benchmark.  Each cell can run as its own process with its own cache
(DIALS_JSON=<path> ... bench "<family>|lrp=<x>"), merged with `merge <paths>`.

Writes assets/images/psgd_plus_dials_lm.json (cache of every run; re-running resumes).
Run:  python src/implementations/exp_psgd_plus_dials_lm.py [sweep|bench|summary]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import exp_symmetry_lm as lm  # noqa: E402

torch.set_num_threads(2)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
PATH = os.environ.get("DIALS_JSON", os.path.join(OUT, "psgd_plus_dials_lm.json"))
LR_GRID = [1e-4, 3e-4, 1e-3]
FAMILIES = {"default": "psgd_plus_default", "onesided": "psgd_plus_onesided"}
LRP = [0.1, 0.5]
DAMP = [0.0, 1e-5, 1e-4, 1e-3]     # extended upward by decades while the best damping is the largest tried
SEL_SEED, BENCH_SEEDS = 0, [1, 2, 3, 4, 5]


def load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {"runs": {}}


def save(c):
    json.dump(c, open(PATH, "w"), indent=0)


def cell_key(fam, lrp, damp):
    return f"{fam}|lrp={lrp:g}|damp={damp:g}"


def run(c, fam, lrp, damp, lr, seed):
    key = f"{cell_key(fam, lrp, damp)}|lr={lr:g}|seed={seed}"
    if key in c["runs"]:
        return c["runs"][key]["final"]
    t0 = time.time()
    curve, _, _ = lm.run_lm(FAMILIES[fam], lr, seed=seed, hyper={"lr_precond": lrp, "damping": damp})
    f = float(curve[-1][1])
    c["runs"][key] = {"family": fam, "lr_precond": lrp, "damping": damp, "lr": lr, "seed": seed,
                      "final": f, "curve": curve, "seconds": time.time() - t0}
    save(c)
    print(f"{key}: final {f:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return f


def select(c, fam, lrp, damp):
    grid = list(LR_GRID)
    vals = {lr: run(c, fam, lrp, damp, lr, SEL_SEED) for lr in grid}
    while True:
        best = min(vals, key=lambda k: vals[k] if np.isfinite(vals[k]) else 1e9)
        if best == min(vals):
            nxt = float(f"{best / (10 / 3 if f'{best:g}'.startswith('1') else 3):.0e}")
        elif best == max(vals):
            nxt = float(f"{best * (10 / 3 if f'{best:g}'.startswith('3') else 3):.0e}")
        else:
            return best, vals
        vals[nxt] = run(c, fam, lrp, damp, nxt, SEL_SEED)


def merge(paths):
    """merge per-cell caches (each written by its own process via DIALS_JSON) into PATH."""
    c = load()
    for p in paths:
        d = json.load(open(p))
        c["runs"].update(d["runs"])
        c.setdefault("selected", {}).update(d.get("selected", {}))
    save(c)


def main(mode, only=None):
    c = load()
    sel = c.setdefault("selected", {})
    for fam in FAMILIES:
        for lrp in LRP:
            fk = f"{fam}|lrp={lrp:g}"
            if only is not None and fk != only:
                continue
            if mode in ("sweep", "bench"):
                best, vals = select(c, fam, lrp, DAMP[0])
                cand = {DAMP[0]: (vals[best], best, vals)}
                damps = list(DAMP[1:])
                while damps:                    # damping checked at the rate selected without it
                    damp = damps.pop(0)
                    cand[damp] = (run(c, fam, lrp, damp, best, SEL_SEED), best, {best: run(c, fam, lrp, damp, best, SEL_SEED)})
                    if not damps and min(cand, key=lambda d: cand[d][0]) == max(cand):
                        damps.append(float(f"{10 * max(cand):g}"))
                damp = min(cand, key=lambda d: cand[d][0])
                sel[fk] = {"lr": cand[damp][1], "damping": damp,
                           "sweep_seed0": {f"damp={d:g}": {f"{k:g}": v for k, v in sorted(cand[d][2].items())} for d in cand}}
                save(c)
            if mode == "bench":
                for s in BENCH_SEEDS:
                    run(c, fam, lrp, sel[fk]["damping"], sel[fk]["lr"], s)
    # summary
    def fin(fk):
        sv = sel[fk]
        fam, lrp = fk.split("|")[0], float(fk.split("=")[1])
        return {r["seed"]: r["final"] for r in c["runs"].values()
                if r["family"] == fam and r["lr_precond"] == lrp and r["damping"] == sv["damping"]
                and r["lr"] == sv["lr"] and r["seed"] in BENCH_SEEDS}
    summ, pairs = {}, {}
    for fk, sv in sel.items():
        f = list(fin(fk).values())
        if len(f) >= 2:
            summ[fk] = {"lr": sv["lr"], "damping": sv["damping"], "n": len(f), "mean": float(np.mean(f)),
                        "sd": float(np.std(f, ddof=1)), "finals": f}
            print(f"{fk:22s} lr {sv['lr']:g} damp {sv['damping']:g}: {np.mean(f):.4f} ± {np.std(f, ddof=1):.4f} (n={len(f)})")

    def paired(k1, k2, name):
        if k1 in sel and k2 in sel:
            a, b = fin(k1), fin(k2)
            d = np.array([a[s] - b[s] for s in BENCH_SEEDS if s in a and s in b])
            if len(d) >= 2:
                pairs[name] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n": len(d), "diffs": d.tolist()}
    for lrp in LRP:
        paired(f"default|lrp={lrp:g}", f"onesided|lrp={lrp:g}", f"default - onesided at lrp {lrp:g}")
    for fam in FAMILIES:
        paired(f"{fam}|lrp=0.1", f"{fam}|lrp=0.5", f"{fam}: lrp 0.1 - lrp 0.5")
    paired("default|lrp=0.1", "onesided|lrp=0.5", "default lrp 0.1 - onesided lrp 0.5 (the original comparison's two changes)")
    for k, v in pairs.items():
        print(f"paired {k}: {v['mean']:+.4f} ± {v['sd']:.4f} (n={v['n']})")
    c["summary"], c["paired"] = summ, pairs
    c["protocol"] = {"benchmark": "exp_symmetry_lm.py (vocab 4096, d 64, 2 layers, 1500 steps, cosine, warmup 100)",
                     "module": "psgd_plus.KronWhitenPlus, Q0.5EQ1.5, momentum 0.95 whitened, betaL 0.9, clip 1.0, init scale 1",
                     "lr_grid": LR_GRID, "damping_grid": DAMP, "lr_precond": LRP, "selection_seed": SEL_SEED, "bench_seeds": BENCH_SEEDS,
                     "hardware": "TPU-VM host CPUs (torch CPU, 2 threads per run, one process per cell); earlier laptop runs discarded",
                     "metric": "final validation loss; mean ± sample sd (ddof=1); paired differences over bench seeds"}
    save(c)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(sys.argv[2:])
        main("summary")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "bench", sys.argv[2] if len(sys.argv) > 2 else None)
