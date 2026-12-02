#!/usr/bin/env python3
"""Diagnosis and equal-grid rounds for the language-model benchmark of
"Orthogonal Slowest Descent Is Point-Mass Whitening" (§8), on the harness in
exp_slowest_descent_lm.py.  Each round is a grid over one optimizer's
configuration, run on seed 0; whenever the selected value of a swept axis sits
on the edge of its grid, the axis is extended by one step and the new points
run, until every selection is interior (or an axis hits its hard limit).  The
selected configuration is then run on seeds 0, 1, 2.  Results go to the same
cache files as the original rounds (assets/images/slowest_descent_lm_cache/
<opt><tag>.json) and are merged by `exp_slowest_descent_lm.py --report`
(word level) or `--char --steps=N --report` (character level).

Rounds (full grids, extended at edges)
  fd           KronNewton, finite-difference Hvp (fp32, default probe scale
               δ = sqrt(eps_fp32) = 3.45e-4): rate grid above the original top
               0.016: {0.016, 0.032, 0.064, 0.128}, plr 0.1, damping 1e-5; then at
               the selected rate the probe scale δ ∈ {1e-4, 1e-3, 1e-2} with the
               model in fp32 and in fp64, and fp64 at its default δ = 1.5e-8.
  newton_pd    KronNewton, exact Hvp (no clip, as in the original round 2):
               preconditioner rate {0.03, 0.1, 0.3, 1.0} × damping
               {1e-7, 1e-5, 1e-3}, then rate {0.05, 0.1, 0.2} at the best pair.
  muon_all_g   Muon everywhere: body rate {0.02, 0.04, 0.08} × vocabulary polar
               rate {0.01, 0.03, 0.1} × AdamW (vectors) rate {1e-3, 3e-3, 1e-2}.
  muon_adamw_g Muon + AdamW: body rate {0.01, 0.02, 0.04} × AdamW vocabulary
               rate {3e-3, 1e-2, 3e-2} × AdamW (vectors) rate {1e-3, 3e-3, 1e-2}.
  psgd_g3      PSGD KronWhitenPlus (one-sided vocabulary factor) with three fitters:
               vocabulary rate {3e-4, 6e-4, 1.2e-3} × body rate {3e-3, 6e-3, 1.2e-2}
               × vector rate {1e-3, 3e-3, 1e-2}, preconditioner rate 0.5.
  char_fair    character level, 1500 and 6000 steps: Muon everywhere rate {0.01, 0.02, 0.04}
               × AdamW vector rate {1e-3, 3e-3, 1e-2, 3e-2}; KronWhiten with two fitters
               (body matrices at lr, vocabulary and vectors at lr_other), lr × lr_other
               over {1e-3, 2e-3, 4e-3, 8e-3}², then preconditioner rate {0.2, 0.5, 1.0}.
  char_ma      character level, Muon + AdamW, 1500 steps: Muon rate
               {0.005, 0.01, 0.02, 0.04} × shared AdamW rate {1e-3, 3e-3, 1e-2};
               char_ma_6000: the same at 6000 steps.

Run:  SD_THREADS=2 SD_POOL=8 python3.13 exp_slowest_descent_lm_diag.py <round> [<round> ...]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_slowest_descent_lm as L  # noqa: E402

SEEDS = (0, 1, 2)
POOL = int(os.environ.get("SD_POOL", "1"))        # parallel configurations (each a process with SD_THREADS threads)
_pool = None


def _work(args):
    opt, cfg, seed, char, steps = args
    if char and not L.CHAR:
        L.set_char_mode()
    L.set_steps(steps)
    return L.run(opt, cfg, seed)


def _map(jobs):
    global _pool
    if POOL <= 1:
        return [_work(j) for j in jobs]
    if _pool is None:
        import multiprocessing as mp
        _pool = mp.get_context("spawn").Pool(POOL)
    return _pool.map(_work, jobs, chunksize=1)


def _key(cfg):
    return json.dumps(cfg, sort_keys=True)


class Round:
    def __init__(self, opt: str, tag: str):
        os.makedirs(L.CACHE, exist_ok=True)
        self.opt, self.path = opt, os.path.join(L.CACHE, f"{opt}{tag}.json")
        self.rec = json.load(open(self.path)) if os.path.exists(self.path) else {"sweep": [], "runs": {}}
        self.t0 = time.time()

    def save(self):
        json.dump(self.rec, open(self.path, "w"))

    def cached(self, cfg):
        k = _key(cfg)
        for r in self.rec["sweep"]:
            if _key(r["cfg"]) == k:
                return r
        return None

    def score_many(self, cfgs) -> list[float]:
        """Seed-0 scores of cfgs; uncached ones run in parallel (POOL processes, SD_THREADS threads each)."""
        todo = [c for c in cfgs if self.cached(c) is None]
        todo = [c for i, c in enumerate(todo) if _key(c) not in {_key(x) for x in todo[:i]}]
        if todo:
            curves = _map([(self.opt, c, 0, L.CHAR, L.STEPS) for c in todo])
            for c, curve in zip(todo, curves):
                sc = L.score(curve)
                self.rec["sweep"].append({"cfg": c, "score": sc, "curve": curve})
                print(f"[{time.time() - self.t0:6.0f}s] sweep {self.opt} {c}: {sc:.4f}", flush=True)
            self.save()
        return [self.cached(c)["score"] for c in cfgs]

    def score(self, cfg) -> float:
        return self.score_many([cfg])[0]

    def grid(self, base: dict, axes: dict, limits: dict | None = None, ratio: dict | None = None) -> dict:
        """Full grid over `axes` (name -> sorted list), extended at edges until interior.
        Returns the best cfg (by seed-0 score) among those evaluated in this call."""
        axes = {k: sorted(v) for k, v in axes.items()}
        limits = limits or {}
        ratio = ratio or {}
        for _ in range(6):
            cfgs = [dict(base)]
            for name, vals in axes.items():
                cfgs = [{**c, name: v} for c in cfgs for v in vals]
            scored = list(zip(self.score_many(cfgs), cfgs))
            best = min(scored, key=lambda x: x[0])[1]
            moved = False
            for name, vals in axes.items():
                if len(vals) < 2:
                    continue
                r = ratio.get(name, vals[1] / vals[0])
                lo, hi = limits.get(name, (0.0, float("inf")))
                if best[name] == vals[0] and vals[0] / r >= lo:
                    vals.insert(0, float(f"{vals[0] / r:.3g}")); moved = True
                elif best[name] == vals[-1] and vals[-1] * r <= hi:
                    vals.append(float(f"{vals[-1] * r:.3g}")); moved = True
            if not moved:
                return best
        return best

    def finalize(self):
        best = min(self.rec["sweep"], key=lambda r: r["score"])
        self.rec["best_cfg"] = best["cfg"]
        todo = [s_ for s_ in SEEDS if not (str(s_) in self.rec["runs"] and _key(self.rec["runs"][str(s_)]["cfg"]) == _key(best["cfg"]))]
        extra = [s_ for s_ in todo if s_ != 0]
        curves = dict(zip(extra, _map([(self.opt, best["cfg"], s_, L.CHAR, L.STEPS) for s_ in extra]))) if extra else {}
        for seed in todo:
            curve = best["curve"] if seed == 0 else curves[seed]
            self.rec["runs"][str(seed)] = {"cfg": best["cfg"], "curve": curve, "score": L.score(curve)}
            print(f"[{time.time() - self.t0:6.0f}s] bench {self.opt} seed {seed}: {L.score(curve):.4f}", flush=True)
        self.save()
        f = [self.rec["runs"][str(s)]["score"] for s in SEEDS]
        print(f"{self.opt}: best {best['cfg']}  val {np.mean(f):.4f} ± {np.std(f, ddof=1):.4f}", flush=True)


def fd():
    R = Round("psgd_newton_fd", "_r2")
    best = R.grid({"plr": 0.1}, {"lr": [0.016, 0.032, 0.064, 0.128]}, ratio={"lr": 2.0})
    lr = best["lr"]
    R.score_many([{"plr": 0.1, "lr": lr, "delta": d} for d in (1e-4, 1e-3, 1e-2)]
                 + [{"plr": 0.1, "lr": lr, "fp64": True}]                       # default δ = sqrt(eps_fp64) = 1.5e-8
                 + [{"plr": 0.1, "lr": lr, "delta": d, "fp64": True} for d in (1e-4, 1e-3, 1e-2)])
    R.finalize()


def newton():
    R = Round("psgd_newton", "_r3")
    base = {"lr": 0.1, "clip_norm": 1e9}
    best = R.grid(base, {"plr": [0.03, 0.1, 0.3, 1.0], "damping": [1e-7, 1e-5, 1e-3]},
                  limits={"plr": (1e-3, 3.0), "damping": (1e-11, 1e-1)}, ratio={"damping": 100.0})
    R.grid({k: v for k, v in best.items() if k != "lr"}, {"lr": [0.05, 0.1, 0.2]}, ratio={"lr": 2.0})
    R.finalize()


def muon_all():
    R = Round("muon_all", "_r3")
    R.grid({}, {"lr": [0.02, 0.04, 0.08], "lr_vocab": [0.01, 0.03, 0.1], "lr_rest": [1e-3, 3e-3, 1e-2]},
           ratio={"lr": 2.0, "lr_vocab": 10 ** 0.5, "lr_rest": 10 ** 0.5})
    R.finalize()


def muon_adamw():
    R = Round("muon_adamw", "_r3")
    R.grid({}, {"lr": [0.01, 0.02, 0.04], "lr_vocab": [3e-3, 1e-2, 3e-2], "lr_rest": [1e-3, 3e-3, 1e-2]},
           ratio={"lr": 2.0, "lr_vocab": 10 ** 0.5, "lr_rest": 10 ** 0.5})
    R.finalize()


def psgd_g3():
    # PSGD's per-group fitter given the same three-axis grid as the Muon baselines: vocabulary rate × body
    # rate × vector rate (each group its own KronWhitenPlus fitter; preconditioner rate 0.5, as selected before)
    R = Round("psgd_onesided_g", "_r3")
    R.grid({"plr": 0.5}, {"lr": [3e-4, 6e-4, 1.2e-3], "lr_body": [3e-3, 6e-3, 1.2e-2], "lr_rest": [1e-3, 3e-3, 1e-2]},
           ratio={"lr": 2.0, "lr_body": 2.0, "lr_rest": 10 ** 0.5})
    R.finalize()


def char_ma(steps_list=(1500,)):
    L.set_char_mode()
    for steps in steps_list:
        L.set_steps(steps)
        R = Round("muon_adamw", f"_char_s{steps}_r2")
        R.grid({}, {"lr": [0.005, 0.01, 0.02, 0.04], "lr_adam": [1e-3, 3e-3, 1e-2]}, ratio={"lr": 2.0, "lr_adam": 10 ** 0.5})
        R.finalize()


def char_ma_6000():
    char_ma((6000,))


def char_fair(steps_list=(1500, 6000)):
    """Equal two-rate freedom at character level once Muon + AdamW's AdamW rate is tuned: Muon everywhere gets
    its vector (AdamW) rate swept, KronWhiten gets the Muon + AdamW split (body matrices / everything else) and a
    preconditioner-rate sweep."""
    L.set_char_mode()
    for steps in steps_list:
        L.set_steps(steps)
        R = Round("muon_all", f"_char_s{steps}_r3")
        R.grid({}, {"lr": [0.01, 0.02, 0.04], "lr_rest": [1e-3, 3e-3, 1e-2, 3e-2]}, ratio={"lr": 2.0, "lr_rest": 10 ** 0.5})
        R.finalize()
        R = Round("psgd_whiten", f"_char_s{steps}_r3")
        best = R.grid({"plr": 0.5}, {"lr": [1e-3, 2e-3, 4e-3, 8e-3], "lr_other": [1e-3, 2e-3, 4e-3, 8e-3]}, ratio={"lr": 2.0, "lr_other": 2.0})
        R.grid({k: v for k, v in best.items() if k != "plr"}, {"plr": [0.2, 0.5, 1.0]}, ratio={"plr": 2.0}, limits={"plr": (0.01, 2.0)})
        R.finalize()


ROUNDS = {"fd": fd, "newton_pd": newton, "muon_all_g": muon_all, "muon_adamw_g": muon_adamw, "char_ma": char_ma,
          "char_ma_6000": char_ma_6000, "psgd_g3": psgd_g3, "char_fair": char_fair}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        ROUNDS[name]()
