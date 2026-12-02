"""Reimplementation of the subspace-targeted note's Section-6 digits experiment, with
equal-effort tuning of every arm and retention-plasticity frontiers.

The note's own training code is not in this repository, so this script rebuilds the
experiment from the note's description and from the target-slot implementation in
psgd_plus.KronWhitenPlus:

  data      scikit-learn digits (1797 images, 64 features, 10 classes), standardized with
            training-split statistics.  Each seed draws its own 60/40 train/test split and
            its own fixed random orthogonal rotation R of the 64 input features.
            Domain A = original features, domain B = the same images rotated, x -> R x.
  model     64 -> 64 -> 10 tanh MLP without biases (both parameters are matrices).
  protocol  pretrain on A with AdamW (lr 3e-3, 600 steps, batch 64); adapt on B with each
            optimizer (300 steps, batch 64); retention = test accuracy on A after adaptation,
            plasticity = test accuracy on B.
  soft      AdamW; soft-projected AdamW (update mapped through the same modewise roots
            S_L dW S_R that define ST-PSGD's target, so both have protected-block energy eps
            relative to the free block); Kron-PSGD; soft ST-PSGD (weight-SVD target slot).
  hard      projected AdamW (F_L dW F_R after each step); post-projected Kron-PSGD (full-space
            fit, projector on the update); hard ST-PSGD (fit in reduced free coordinates).

Tuning (selection seeds 0-2, score = harmonic mean of mean retention and mean plasticity), one
joint grid per arm:
  every arm      lr in LR_GRID (half-decades) x protection knobs (fraction x eps, or fraction);
  PSGD arms      lr_preconditioner x damping x init scale x (momentum, whitened signal), dense
                 Kronecker factors on both sides (preconditioner_max_skew = inf), RMS clip 1;
  AdamW arms     beta1 x beta2.
Held-out report: seeds 3-32 at each arm's selection, paired 95% t intervals.
Frontiers: at each arm's selected step hyper-parameters, every (lr, protection) point of the
frontier grid on the held-out seeds; Pareto fronts of the held-out means.

All runs are float64 with one torch thread per process and the global torch RNG seeded per run
(the fitter's damping noise), so a run is a pure function of its key.

Writes assets/images/subspace_digits.json and assets/images/subspace_digits.png.
Needs scikit-learn (load_digits) in addition to torch and opt_einsum.
Run (serial, slow):   python exp_subspace_digits.py all
Sharded:              python exp_subspace_digits.py work <phase> <i> <n> <cache.json> <shard.json>   phase in sel|ext|held|front, in that order
                      python exp_subspace_digits.py merge <cache.json> <shard.json> ...
                      python exp_subspace_digits.py report <cache.json>
Bug checks:           python exp_subspace_digits.py checks
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

import psgd_plus as pp  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402

D_IN, HID, NCLS = 64, 64, 10
PRE_STEPS, ADAPT_STEPS, BATCH = 600, 300, 64
PRE_LR = 3e-3
SEL_SEEDS = [0, 1, 2]
EVAL_SEEDS = list(range(3, 33))
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
SOFT_KNOBS = [(f, e) for f in (0.125, 0.25, 0.5, 0.75) for e in (0.1, 0.4, 0.7)]
HARD_KNOBS = [(f, None) for f in (0.125, 0.25, 0.5, 0.75)]
EXT_SOFT_KNOBS = [(0.0625, e) for e in (0.1, 0.4, 0.7)] + [(f, 0.85) for f in (0.0625, 0.125, 0.25, 0.5, 0.75)]
EXT_HARD_KNOBS = [(0.0625, None)]
EXT_INIT, EXT_DAMP = [0.01], [1e-10]       # coordinate-wise extensions of edge selections (phase "ext")
OLD_SOFT_KNOBS = [(f, e) for f in (0.25, 0.5, 0.75) for e in (0.1, 0.4)]
OLD_HARD_KNOBS = [(f, None) for f in (0.25, 0.5, 0.75)]
OLD_LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
FRONT_SOFT = [(f, e) for f in (0.25, 0.5, 0.75) for e in (0.03, 0.1, 0.2, 0.4, 0.7)]
FRONT_HARD = [(f, None) for f in (0.0625, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75)]
FRONT_LR = sorted(set(LR_GRID) | {float(f"{1e-3 * 10 ** (k / 8):.3g}") for k in range(1, 8)})   # eighth-decades over 1e-3..1e-2
FRONT_MIN_PLASTICITY = 0.85     # matched-plasticity comparisons are averaged over [0.85, the shared maximum]
LRP_GRID = [0.01, 0.03, 0.1, 0.3, 0.5, 1.0]
DAMP_GRID = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1]
INIT_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
MOM_WG = [(0.0, True), (0.9, False), (0.9, True)]          # whitening the momentum needs momentum > 0
B1_GRID = [0.0, 0.25, 0.5, 0.9, 0.95, 0.98]
B2_GRID = [0.95, 0.99, 0.999, 0.9999]
OLD_PSGD = {"lrp": 0.5, "damp": 1e-4, "init": 1.0, "mom": 0.9, "wg": False, "skew": 1.0}   # the first rerun's setting
SOFT = ["adamw", "soft_proj_adamw", "kron_psgd", "soft_st_psgd"]
HARD = ["proj_adamw", "postproj_psgd", "hard_st_psgd"]
METHODS = SOFT + HARD
ADAM = ["adamw", "soft_proj_adamw", "proj_adamw"]
KNOBS = {"adamw": [(None, None)], "kron_psgd": [(None, None)],
         "soft_proj_adamw": SOFT_KNOBS, "soft_st_psgd": SOFT_KNOBS,
         "proj_adamw": HARD_KNOBS, "postproj_psgd": HARD_KNOBS, "hard_st_psgd": HARD_KNOBS}
FRONT = {"adamw": [(None, None)], "kron_psgd": [(None, None)], "soft_proj_adamw": FRONT_SOFT, "soft_st_psgd": FRONT_SOFT,
         "proj_adamw": FRONT_HARD, "postproj_psgd": FRONT_HARD, "hard_st_psgd": FRONT_HARD}
LABELS = {"adamw": "AdamW", "soft_proj_adamw": "soft-projected AdamW", "kron_psgd": "Kron-PSGD",
          "soft_st_psgd": "soft ST-PSGD", "proj_adamw": "projected AdamW",
          "postproj_psgd": "post-projected Kron-PSGD", "hard_st_psgd": "hard ST-PSGD (reduced coordinates)"}
C_BG, C_TEXT, C_GRID = "#f5efe6", "#2b2420", "#ddd2c4"
COLORS = {"adamw": "#9a9ca1", "soft_proj_adamw": "#4c5159", "kron_psgd": "#c49a9a", "soft_st_psgd": "#7a3535",
          "proj_adamw": "#4c5159", "postproj_psgd": "#c49a9a", "hard_st_psgd": "#7a3535"}

_X, _Y = load_digits(return_X_y=True)


def make_task(seed: int):
    g = np.random.default_rng(5000 + seed)
    perm = g.permutation(len(_Y))
    n_tr = int(round(0.6 * len(_Y)))
    tr, te = perm[:n_tr], perm[n_tr:]
    mu, sd = _X[tr].mean(0), _X[tr].std(0) + 1e-1          # constant-zero border pixels get unit-ish scale
    Xs = (_X - mu) / sd
    R, _ = np.linalg.qr(g.standard_normal((D_IN, D_IN)))   # the fixed orthogonal domain shift
    Xb = Xs @ R.T

    def T(X, idx):
        return torch.tensor(X[idx]), torch.tensor(_Y[idx])

    return {"A_train": T(Xs, tr), "A_test": T(Xs, te), "B_train": T(Xb, tr), "B_test": T(Xb, te)}


class MLP(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.W1 = torch.nn.Parameter(torch.randn(HID, D_IN, generator=gen) / math.sqrt(D_IN))
        self.W2 = torch.nn.Parameter(torch.randn(NCLS, HID, generator=gen) / math.sqrt(HID))

    def forward(self, x):
        return torch.tanh(x @ self.W1.T) @ self.W2.T


def accuracy(model, data):
    with torch.no_grad():
        return float((model(data[0]).argmax(1) == data[1]).double().mean())


def batches(data, seed, record=None):
    gen = torch.Generator().manual_seed(seed)
    n = data[0].shape[0]
    while True:
        idx = torch.randperm(n, generator=gen)
        for i in range(0, n - BATCH + 1, BATCH):
            j = idx[i:i + BATCH]
            if record is not None:
                record.append(j)
            yield data[0][j], data[1][j]


def pretrain(seed, task):
    model = MLP(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=PRE_LR, weight_decay=0.0)
    it = batches(task["A_train"], seed)
    for _ in range(PRE_STEPS):
        x, y = next(it)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    return model


_CACHE = {}


def get_seed(s):
    if s not in _CACHE:
        task = make_task(s)
        _CACHE[s] = (task, pretrain(s, task))
    return _CACHE[s]


def svd_maps(anchor, frac, eps):
    """Per matrix: hard projectors F_L, F_R, protected projectors H_L, H_R, soft roots S_L, S_R."""
    out = {}
    for name, W in (("W1", anchor.W1), ("W2", anchor.W2)):
        k = int(round(min(W.shape) * frac))
        U, _, Vh = torch.linalg.svd(W.detach(), full_matrices=True)
        HL, HR = U[:, :k] @ U[:, :k].T, Vh[:k].T @ Vh[:k]
        FL, FR = torch.eye(W.shape[0]) - HL, torch.eye(W.shape[1]) - HR
        se = math.sqrt(eps) if eps is not None else 0.0
        out[name] = {"k": k, "FL": FL, "FR": FR, "HL": HL, "HR": HR, "SL": FL + se * HL, "SR": FR + se * HR}
    return out


def default_hp(m):
    return {"b1": 0.9, "b2": 0.999} if m in ADAM else dict(OLD_PSGD, skew=math.inf)


def hp_key(hp):
    return json.dumps({k: hp[k] for k in sorted(hp)}, sort_keys=True)


def adapt(method, lr, seed, frac=None, eps=None, hp=None, diag=False, record=None):
    """One adaptation run.  Returns (retention, plasticity, constraint residual, block energies or None)."""
    task, anchor = get_seed(seed)
    hp = hp if hp is not None else default_hp(method)
    torch.manual_seed(1_000_003 * seed + 17)            # the fitter's damping noise and balancing coin
    model = copy.deepcopy(anchor)
    params = [model.W1, model.W2]
    names = ("W1", "W2")
    it = batches(task["B_train"], 10_000 + seed, record)
    maps = svd_maps(anchor, frac if frac is not None else 0.5, eps if eps is not None else 1.0)
    adam_like = method in ADAM
    if adam_like:
        opt = torch.optim.AdamW(params, lr=lr, betas=(hp["b1"], hp["b2"]), weight_decay=0.0)
    else:
        opts = {}
        if method in ("soft_st_psgd", "hard_st_psgd"):
            for name, W in zip(names, params):
                k = maps[name]["k"]
                opts[id(W)] = pp.PlusOptions(target=pp.soft_svd_target(W.detach(), k, eps, eps) if method == "soft_st_psgd"
                                             else pp.hard_svd_target(W.detach(), k))
        opt = pp.KronWhitenPlus(params, opts, lr_params=lr, preconditioner_init_scale=hp["init"],
                                lr_preconditioner=hp["lrp"], betaL=0.9, damping=hp["damp"], momentum=hp["mom"],
                                grad_clip_max_amp=1.0, whiten_grad=hp["wg"], preconditioner_max_skew=hp["skew"])
    resid = 0.0
    blocks = {n: np.zeros(4) for n in names} if diag else None      # sum over steps of ||FF||^2, ||HF||^2, ||FH||^2, ||HH||^2
    for _ in range(ADAPT_STEPS):
        x, y = next(it)
        before = [p.detach().clone() for p in params]
        if adam_like:
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            opt.step()
        else:
            opt.step(lambda: torch.nn.functional.cross_entropy(model(x), y))
        with torch.no_grad():
            for p, b, name in zip(params, before, names):
                mp = maps[name]
                if method in ("proj_adamw", "postproj_psgd"):
                    p.copy_(b + mp["FL"] @ (p - b) @ mp["FR"])
                elif method == "soft_proj_adamw":
                    p.copy_(b + mp["SL"] @ (p - b) @ mp["SR"])
                dW = p - b
                if method in HARD:
                    resid = max(resid, float((dW - mp["FL"] @ dW @ mp["FR"]).norm() / (dW.norm() + 1e-30)))
                if diag:
                    blocks[name] += [float((L @ dW @ R).pow(2).sum()) for L, R in
                                     ((mp["FL"], mp["FR"]), (mp["HL"], mp["FR"]), (mp["FL"], mp["HR"]), (mp["HL"], mp["HR"]))]
    if diag:   # per-coordinate energy of each block relative to the free-free block
        out = {}
        for name in names:
            W = getattr(anchor, name)
            k, (mrow, ncol) = maps[name]["k"], W.shape
            dims = np.array([(mrow - k) * (ncol - k), k * (ncol - k), (mrow - k) * k, k * k], dtype=float)
            per = blocks[name] / np.maximum(dims, 1)
            out[name] = {"HF/FF": per[1] / per[0], "FH/FF": per[2] / per[0], "HH/FF": per[3] / per[0]}
        blocks = out
    return accuracy(model, task["A_test"]), accuracy(model, task["B_test"]), resid, blocks


def hm(a, b):
    return 2 * a * b / (a + b + 1e-12)


# ---------------------------------------------------------------- grids and keys
def hp_grid(m):
    if m in ADAM:
        return [{"b1": b1, "b2": b2} for b1 in B1_GRID for b2 in B2_GRID]
    return [{"lrp": lrp, "damp": d, "init": i, "mom": mo, "wg": wg, "skew": math.inf}
            for lrp in LRP_GRID for d in DAMP_GRID for i in INIT_GRID for mo, wg in MOM_WG]


def key(m, lr, seed, frac, eps, hp):
    return f"{m}|{lr:g}|{seed}|{frac}|{eps}|{hp_key(hp)}"


def sel_jobs():
    out = []
    for m in METHODS:
        for hp in hp_grid(m) + [default_hp(m)] + ([] if m in ADAM else [OLD_PSGD]):
            for frac, eps in KNOBS[m]:
                for lr in LR_GRID:
                    for s in SEL_SEEDS:
                        out.append((m, lr, s, frac, eps, hp))
    return out


def select(cache, verbose=False, old=False):
    """old=True: the first rerun's protocol (one fixed PSGD fitter with psgd.py's default factor rule,
    default AdamW betas, the original lr and knob grids)."""
    best = {}
    for m in METHODS:
        scores = {}
        if old:
            hps = [default_hp(m)] if m in ADAM else [OLD_PSGD]
            knobs = {"soft_proj_adamw": OLD_SOFT_KNOBS, "soft_st_psgd": OLD_SOFT_KNOBS}.get(m) or \
                (OLD_HARD_KNOBS if m in HARD else KNOBS[m])
            cands = {(hp_key(hp), lr, f, e) for hp in hps for f, e in knobs for lr in OLD_LR_GRID}
        else:   # every tuned configuration in the cache: the joint grid plus the coordinate-wise extensions
            cands = set()
            for k in cache:
                mm, lr, sd, f, e, hk = k.split("|", 5)
                if mm == m and int(sd) == SEL_SEEDS[0] and (m in ADAM or '"skew": Infinity' in hk):
                    cands.add((hk, float(lr), None if f == "None" else float(f), None if e == "None" else float(e)))
        for hk, lr, frac, eps in sorted(cands, key=str):     # deterministic tie-breaking
            ks = [f"{m}|{lr:g}|{s}|{frac}|{eps}|{hk}" for s in SEL_SEEDS]
            if not all(k in cache for k in ks):
                continue
            a = float(np.mean([cache[k][0] for k in ks]))
            b = float(np.mean([cache[k][1] for k in ks]))
            scores[(hk, lr, frac, eps)] = (hm(a, b), a, b)
        if not scores:
            continue
        hk, lr, frac, eps = max(scores, key=lambda z: scores[z][0])
        hp = json.loads(hk)
        edges = [f"lr {lr:g}"] if lr in (LR_GRID[0], LR_GRID[-1]) else []
        if m not in ADAM:
            edges += [f"{n} {hp[n]:g}" for n, g in (("lrp", LRP_GRID), ("damp", sorted(DAMP_GRID + EXT_DAMP)),
                                                     ("init", sorted(INIT_GRID + EXT_INIT))) if hp[n] in (g[0], g[-1])]
        else:
            edges += [f"{n} {hp[n]:g}" for n, g in (("b1", B1_GRID), ("b2", B2_GRID)) if hp[n] in (g[0], g[-1])]
        kn = sorted({f for f, _ in KNOBS[m] + (EXT_SOFT_KNOBS if m in ("soft_proj_adamw", "soft_st_psgd") else EXT_HARD_KNOBS if m in HARD else []) if f is not None})
        if kn and frac in (kn[0], kn[-1]):
            edges.append(f"fraction {frac:g}")
        if eps is not None and eps in (0.1, 0.85):
            edges.append(f"eps {eps:g}")
        best[m] = {"hp": hp, "lr": lr, "fraction": frac, "eps": eps, "sel_hm": scores[(hk, lr, frac, eps)][0],
                   "sel_retention": scores[(hk, lr, frac, eps)][1], "sel_plasticity": scores[(hk, lr, frac, eps)][2], "edges": edges}
        if verbose:
            print(f"select {m:16s} lr {lr:g} knob ({frac},{eps}) hp {hk}  HM {best[m]['sel_hm']:.4f}  edges {edges}", flush=True)
    return best


def ext_jobs(best):
    """coordinate-wise extensions at each arm's current selection: protection knobs beyond the grid edges, and
    (PSGD) init scale 0.01 and damping 1e-10 with the other fitter settings held at the selection."""
    out = []
    for m, b in best.items():
        hps = [b["hp"]]
        if m not in ADAM:
            hps += [dict(b["hp"], init=v) for v in EXT_INIT] + [dict(b["hp"], damp=v) for v in EXT_DAMP]
        ext = EXT_SOFT_KNOBS if m in ("soft_proj_adamw", "soft_st_psgd") else EXT_HARD_KNOBS if m in HARD else []
        for i, hp in enumerate(hps):
            for frac, eps in (KNOBS[m] + ext if i else ext):
                for lr in LR_GRID:
                    for s in SEL_SEEDS:
                        out.append((m, lr, s, frac, eps, hp))
    return out


def held_jobs(best, old):
    out = []
    for sel in (best, old):
        for m, b in sel.items():
            for s in EVAL_SEEDS:
                out.append((m, b["lr"], s, b["fraction"], b["eps"], b["hp"]))
    return out


def front_jobs(best):
    out = []
    for m, b in best.items():
        for frac, eps in FRONT[m]:
            for lr in FRONT_LR:
                for s in EVAL_SEEDS:
                    out.append((m, lr, s, frac, eps, b["hp"]))
    return out


def run_jobs(jobs, cache):
    for m, lr, s, frac, eps, hp in jobs:
        k = key(m, lr, s, frac, eps, hp)
        if k not in cache:
            a, b, r, _ = adapt(m, lr, s, frac, eps, hp)
            cache[k] = [a, b, r]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def work(phase, i, n, cache_path, shard_path):
    cache = load(cache_path)
    if phase == "sel":
        jobs = sel_jobs()
    else:
        best = select(cache)
        jobs = {"ext": ext_jobs, "front": front_jobs}[phase](best) if phase != "held" else held_jobs(best, select(cache, old=True))
    jobs = [j for j in jobs if key(*j) not in cache][i::n]
    jobs.sort(key=lambda j: j[2])   # group by seed (anchor cache)
    out = {}
    t0 = time.time()
    for c, j in enumerate(jobs):
        run_jobs([j], out)
        if c % 200 == 0:
            print(f"{phase} shard {i}/{n}: {c}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(out, open(shard_path, "w"))
    json.dump(out, open(shard_path, "w"))
    print(f"{phase} shard {i}/{n} done {len(jobs)} ({time.time()-t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- statistics, frontiers
def t975(df):
    return {11: 2.201, 29: 2.045}.get(df) or float(__import__("scipy.stats").stats.t.ppf(0.975, df))


def paired_d(x, y):
    d = np.asarray(x) - np.asarray(y)
    half = t975(len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "ci95": [float(d.mean() - half), float(d.mean() + half)], "n": len(d)}


def pareto(points):
    """points: list of (retention, plasticity, label); returns the non-dominated subset sorted by plasticity."""
    pts = sorted(points, key=lambda p: (-p[1], -p[0]))
    front, best_r = [], -1.0
    for p in pts:
        if p[0] > best_r:
            front.append(p)
            best_r = p[0]
    return sorted(front, key=lambda p: p[1])


def ret_at(front, b):
    """retention of the Pareto staircase's linear interpolation at plasticity b (None outside its plasticity range)."""
    xs = [p[1] for p in front]
    ys = [p[0] for p in front]
    if b < xs[0] - 1e-12 or b > xs[-1] + 1e-12:
        return None
    return float(np.interp(b, xs, ys))


def held_rows(cache, m, lr, frac, eps, hp):
    ks = [key(m, lr, s, frac, eps, hp) for s in EVAL_SEEDS]
    return np.array([cache[k][:2] for k in ks]), max(cache[k][2] for k in ks)


def front_points(cache, m, hp, per_seed=False):
    pts = []
    for frac, eps in FRONT[m]:
        for lr in FRONT_LR:
            ks = [key(m, lr, s, frac, eps, hp) for s in EVAL_SEEDS]
            if not all(k in cache for k in ks):
                continue
            arr = np.array([cache[k][:2] for k in ks])
            pts.append((float(arr[:, 0].mean()), float(arr[:, 1].mean()), {"lr": lr, "fraction": frac, "eps": eps},
                        arr if per_seed else None))
    return pts


def matched(front_a, front_b, grid):
    out = []
    for b in grid:
        ra, rb = ret_at(front_a, b), ret_at(front_b, b)
        if ra is not None and rb is not None:
            out.append({"plasticity": float(b), "retention_psgd": ra, "retention_cmp": rb, "diff": ra - rb})
    return out


def seed_front_gap(cache, m1, hp1, m2, hp2, grid):
    """per-seed Pareto fronts (same (lr, protection) grid) -> per-seed mean retention gap over the shared plasticity range."""
    gaps = []
    for s in EVAL_SEEDS:
        fr = []
        for m, hp in ((m1, hp1), (m2, hp2)):
            pts = [(cache[key(m, lr, s, f, e, hp)][0], cache[key(m, lr, s, f, e, hp)][1], None) for f, e in FRONT[m] for lr in FRONT_LR]
            fr.append(pareto(pts))
        d = [x["diff"] for x in matched(fr[0], fr[1], grid)]
        gaps.append(float(np.mean(d)) if d else float("nan"))
    return gaps


def report(cache_path):
    cache = load(cache_path)
    best = select(cache, verbose=True)
    old = select(cache, old=True)
    summ = {}
    for m, b in best.items():
        arr, res = held_rows(cache, m, b["lr"], b["fraction"], b["eps"], b["hp"])
        e = {"selection": b, "retention_mean": float(arr[:, 0].mean()), "retention_sd": float(arr[:, 0].std(ddof=1)),
             "plasticity_mean": float(arr[:, 1].mean()), "plasticity_sd": float(arr[:, 1].std(ddof=1)),
             "hm_of_means": hm(arr[:, 0].mean(), arr[:, 1].mean()),
             "max_constraint_residual": res if m in HARD else None,
             "per_seed": [{"seed": s, "retention": float(a), "plasticity": float(p)} for s, (a, p) in zip(EVAL_SEEDS, arr)]}
        o = old[m]
        arr0, _ = held_rows(cache, m, o["lr"], o["fraction"], o["eps"], o["hp"])
        e["first_rerun_protocol"] = {"selection": o, "retention_mean": float(arr0[:, 0].mean()), "plasticity_mean": float(arr0[:, 1].mean()),
                                     "retention_sd": float(arr0[:, 0].std(ddof=1)), "plasticity_sd": float(arr0[:, 1].std(ddof=1)),
                                     "per_seed": arr0.tolist()}
        summ[m] = e
        print(f"held {m:16s} R {e['retention_mean']:.4f}±{e['retention_sd']:.4f}  P {e['plasticity_mean']:.4f}±{e['plasticity_sd']:.4f}"
              f"  HM {e['hm_of_means']:.4f}", flush=True)

    def per(m, col):
        return [r[col] for r in ([(x["retention"], x["plasticity"]) for x in summ[m]["per_seed"]])]

    pairs = {}
    for a, b in (("soft_st_psgd", "soft_proj_adamw"), ("soft_st_psgd", "adamw"), ("soft_st_psgd", "kron_psgd"),
                 ("hard_st_psgd", "proj_adamw"), ("hard_st_psgd", "postproj_psgd")):
        for col, nm in ((0, "retention"), (1, "plasticity")):
            pairs[f"{a} - {b} | {nm}"] = paired_d(per(a, col), per(b, col))
        pairs[f"{a} - {b} | hm"] = paired_d([hm(x, y) for x, y in zip(per(a, 0), per(a, 1))],
                                             [hm(x, y) for x, y in zip(per(b, 0), per(b, 1))])

    for a, b in (("soft_st_psgd", "soft_proj_adamw"), ("hard_st_psgd", "proj_adamw")):
        pa, pb = np.array(summ[a]["first_rerun_protocol"]["per_seed"]), np.array(summ[b]["first_rerun_protocol"]["per_seed"])
        for col, nm in ((0, "retention"), (1, "plasticity")):
            pairs[f"first-rerun protocol: {a} - {b} | {nm}"] = paired_d(pa[:, col], pb[:, col])
        pairs[f"first-rerun protocol: {a} - {b} | hm"] = paired_d([hm(x, y) for x, y in pa], [hm(x, y) for x, y in pb])

    fronts, fr_out = {}, {}
    for m in best:
        pts = front_points(cache, m, best[m]["hp"])
        fronts[m] = pareto([(r, p, lab) for r, p, lab, _ in pts])
        fr_out[m] = {"points": [{"retention": r, "plasticity": p, **lab} for r, p, lab, _ in pts],
                     "pareto": [{"retention": r, "plasticity": p, **lab} for r, p, lab in fronts[m]]}
    comps = {}
    for a, b in (("soft_st_psgd", "soft_proj_adamw"), ("soft_st_psgd", "adamw"), ("hard_st_psgd", "proj_adamw"),
                 ("hard_st_psgd", "postproj_psgd")):
        if a not in fronts or b not in fronts:
            continue
        lo = max(fronts[a][0][1], fronts[b][0][1], FRONT_MIN_PLASTICITY)
        hi = min(fronts[a][-1][1], fronts[b][-1][1])
        grid = np.linspace(lo, hi, 41)
        mt = matched(fronts[a], fronts[b], grid)
        probe = [x for x in matched(fronts[a], fronts[b], [0.85, 0.88, 0.9, 0.92, 0.94])]
        gaps = seed_front_gap(cache, a, best[a]["hp"], b, best[b]["hp"], grid)   # each seed: the shared part of this grid
        g = np.array([x for x in gaps if not math.isnan(x)])
        half = t975(len(g) - 1) * g.std(ddof=1) / math.sqrt(len(g))
        comps[f"{a} vs {b}"] = {"plasticity_range": [float(lo), float(hi)],
                                "mean_retention_gap": float(np.mean([x["diff"] for x in mt])),
                                "min_retention_gap": float(min(x["diff"] for x in mt)),
                                "max_retention_gap": float(max(x["diff"] for x in mt)),
                                "at": probe,
                                "per_seed_mean_gap": {"mean": float(g.mean()), "ci95": [float(g.mean() - half), float(g.mean() + half)], "n": len(g)}}
        print(f"front {a} vs {b}: range [{lo:.3f},{hi:.3f}] mean gap {comps[f'{a} vs {b}']['mean_retention_gap']:+.4f} "
              f"min {comps[f'{a} vs {b}']['min_retention_gap']:+.4f}; per-seed {g.mean():+.4f} [{g.mean()-half:+.4f},{g.mean()+half:+.4f}]  "
              + "  ".join(f"@{x['plasticity']:.2f}: {x['diff']:+.4f}" for x in probe), flush=True)

    checks = json.load(open(os.path.join(OUT, "subspace_digits_checks.json"))) if os.path.exists(os.path.join(OUT, "subspace_digits_checks.json")) else None
    task, anchor = get_seed(EVAL_SEEDS[0])
    pre = [(accuracy(get_seed(s)[1], get_seed(s)[0]["A_test"]), accuracy(get_seed(s)[1], get_seed(s)[0]["B_test"])) for s in EVAL_SEEDS]
    summary = {
        "description": __doc__,
        "config": {"pre_steps": PRE_STEPS, "adapt_steps": ADAPT_STEPS, "batch": BATCH, "pre_lr": PRE_LR,
                   "selection_seeds": SEL_SEEDS, "eval_seeds": EVAL_SEEDS, "lr_grid": LR_GRID,
                   "knobs": {m: KNOBS[m] for m in METHODS}, "frontier_knobs": {m: FRONT[m] for m in METHODS}, "frontier_lr_grid": FRONT_LR,
                   "frontier_matched_range": f"plasticity in [{FRONT_MIN_PLASTICITY}, shared maximum]",
                   "psgd_grid": {"lr_preconditioner": LRP_GRID, "damping": DAMP_GRID, "init_scale": INIT_GRID,
                                 "momentum_whiten_grad": MOM_WG, "betaL": 0.9, "grad_clip_max_amp": 1.0,
                                 "preconditioner_max_skew": "inf (dense x dense)"},
                   "adam_grid": {"beta1": B1_GRID, "beta2": B2_GRID}, "first_rerun_psgd_setting": OLD_PSGD,
                   "selection_score": "harmonic mean of retention and plasticity, mean over selection seeds",
                   "stats": "mean and sample sd over held-out seeds; paired 95% t intervals",
                   "dtype": "float64", "torch_threads": 1},
        "pretrained": {"A_mean": float(np.mean([a for a, _ in pre])), "B_before_mean": float(np.mean([b for _, b in pre]))},
        "bug_checks": checks,
        "methods": summ, "paired": pairs, "frontiers": fr_out, "frontier_comparisons": comps,
    }
    with open(os.path.join(OUT, "subspace_digits.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for k, v in pairs.items():
        print(f"{k:50s} {v['mean']:+.4f}  CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    plot(summ, fr_out)


def plot(summ, fr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG, "axes.edgecolor": C_TEXT,
                         "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT, "text.color": C_TEXT, "font.size": 12.5,
                         "axes.spines.top": False, "axes.spines.right": False, "grid.color": C_GRID, "grid.linewidth": 0.6,
                         "savefig.dpi": 220})
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.0))
    for ax, group, title in ((axes[0], ["adamw", "soft_proj_adamw", "soft_st_psgd"], "soft protection"),
                             (axes[1], ["proj_adamw", "postproj_psgd", "hard_st_psgd"], "hard constraint")):
        for m in group:
            if m not in fr:
                continue
            pts = np.array([[p["plasticity"], p["retention"]] for p in fr[m]["points"]])
            pf = np.array([[p["plasticity"], p["retention"]] for p in fr[m]["pareto"]])
            ax.scatter(pts[:, 0], pts[:, 1], s=7, color=COLORS[m], alpha=0.25, lw=0)
            ax.plot(pf[:, 0], pf[:, 1], "-", color=COLORS[m], lw=2.0 if m.endswith("st_psgd") else 1.5,
                    ls="--" if m in ("adamw", "postproj_psgd") else "-", label=f"{LABELS[m]} front")
            s = summ[m]
            ax.plot(s["plasticity_mean"], s["retention_mean"], "o", ms=7, mfc=COLORS[m], mec="white", mew=1.2, zorder=5)
        ax.axvspan(0.78, FRONT_MIN_PLASTICITY, color=C_GRID, alpha=0.35, lw=0)
        ax.set_xlim(0.78, 0.98)
        ax.set_ylim(0.6, 0.97)
        ax.set_xlabel("plasticity: rotated-domain\ntest accuracy")
        ax.set_ylabel("retention: original-domain\ntest accuracy")
        ax.set_title(f"digits, {title}:\nheld-out means over {len(EVAL_SEEDS)} seeds", fontsize=12.5)
        ax.grid(True, alpha=0.6)
        ax.legend(frameon=False, fontsize=11.5, loc="upper center", bbox_to_anchor=(0.5, -0.27))
    fig.tight_layout()
    path = os.path.join(OUT, "subspace_digits.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


# ---------------------------------------------------------------- bug checks
def checks():
    res = {}
    s, lr = 0, 1e-3
    # 1. soft ST-PSGD with target A = I (eps = 1) is Kron-PSGD, bit for bit
    for hp in (OLD_PSGD, default_hp("kron_psgd")):
        out = {}
        for m, frac, eps in (("kron_psgd", None, None), ("soft_st_psgd", 0.5, 1.0), ("soft_st_psgd", 0.0, 0.4)):
            torch.manual_seed(0)
            task, anchor = get_seed(s)
            a, b, _, _ = adapt(m, lr, s, frac, eps, hp)
            out[f"{m}({frac},{eps})"] = (a, b)
        ref = out["kron_psgd(None,None)"]
        res[f"identity_target_skew_{hp['skew']}"] = {k: {"retention": v[0], "plasticity": v[1], "max_abs_diff_vs_kron": max(abs(v[0] - ref[0]), abs(v[1] - ref[1]))}
                                                     for k, v in out.items()}
    # weight-level identity: final parameters
    def final_w(m, frac, eps, hp):
        task, anchor = get_seed(s)
        torch.manual_seed(1_000_003 * s + 17)
        model = copy.deepcopy(anchor)
        opts = {}
        if m == "soft_st_psgd":
            for W in (model.W1, model.W2):
                opts[id(W)] = pp.PlusOptions(target=pp.soft_svd_target(W.detach(), int(round(min(W.shape) * frac)), eps, eps))
        opt = pp.KronWhitenPlus([model.W1, model.W2], opts, lr_params=lr, preconditioner_init_scale=1.0, lr_preconditioner=0.5,
                                betaL=0.9, damping=1e-4, momentum=0.9, grad_clip_max_amp=1.0, whiten_grad=False,
                                preconditioner_max_skew=math.inf)
        it = batches(task["B_train"], 10_000 + s)
        for _ in range(ADAPT_STEPS):
            x, y = next(it)
            opt.step(lambda: torch.nn.functional.cross_entropy(model(x), y))
        return torch.cat([model.W1.detach().reshape(-1), model.W2.detach().reshape(-1)])
    wk, ws = final_w("kron_psgd", None, None, None), final_w("soft_st_psgd", 0.5, 1.0, None)
    res["identity_target_final_weights_rel_diff"] = float((wk - ws).norm() / wk.norm())
    print("check 1 (A = I):", json.dumps(res, indent=1), flush=True)

    # 2. protected-block per-coordinate update energy relative to the free block, both soft methods, eps grid
    en = {}
    for eps in (0.1, 0.4):
        for m, hp in (("soft_proj_adamw", default_hp("soft_proj_adamw")), ("soft_st_psgd", OLD_PSGD),
                      ("soft_st_psgd", default_hp("soft_st_psgd")),
                      ("soft_st_psgd", {"lrp": 1.0, "damp": 1e-4, "init": 100.0, "mom": 0.0, "wg": True, "skew": math.inf})):
            accs = []
            for s2 in SEL_SEEDS:
                a, b, _, bl = adapt(m, lr if m != "soft_proj_adamw" else 3e-3, s2, 0.5, eps, hp, diag=True)
                accs.append(bl)
            agg = {n: {k: float(np.mean([x[n][k] for x in accs])) for k in accs[0][n]} for n in ("W1", "W2")}
            en[f"eps {eps} | {m} | {hp_key(hp)}"] = agg
            print(f"check 2 eps {eps} {m:16s} {hp_key(hp)}: " +
                  "  ".join(f"{n} " + " ".join(f"{k} {v:.3g}" for k, v in agg[n].items()) for n in agg), flush=True)
    res["block_energy_ratio_fraction_0.5"] = en

    # 3. hard constraint residual
    hr = {}
    for m in HARD:
        hp = default_hp(m)
        hr[m] = max(adapt(m, lr, s2, 0.5, None, hp)[2] for s2 in SEL_SEEDS)
    res["hard_constraint_residual"] = hr
    print("check 3 (hard residual):", hr, flush=True)

    # 4. identical data streams, splits, anchors across arms
    streams = {}
    for m in ("adamw", "soft_proj_adamw", "kron_psgd", "soft_st_psgd", "proj_adamw", "postproj_psgd", "hard_st_psgd"):
        rec = []
        adapt(m, lr, 1, 0.25 if m not in ("adamw", "kron_psgd") else None, 0.1 if "soft" in m else None,
              default_hp(m), record=rec)
        streams[m] = hash(torch.stack(rec).numpy().tobytes())
    t1, t2 = make_task(1), make_task(1)
    res["same_minibatch_stream_all_arms"] = len(set(streams.values())) == 1
    res["task_deterministic"] = all(torch.equal(t1[k][0], t2[k][0]) for k in t1)
    a1, a2 = pretrain(1, t1), pretrain(1, t2)
    res["anchor_deterministic"] = bool(torch.equal(a1.W1, a2.W1) and torch.equal(a1.W2, a2.W2))
    res["selection_and_eval_seeds_disjoint"] = not (set(SEL_SEEDS) & set(EVAL_SEEDS))
    print("check 4:", {k: res[k] for k in ("same_minibatch_stream_all_arms", "task_deterministic", "anchor_deterministic",
                                           "selection_and_eval_seeds_disjoint")}, flush=True)
    with open(os.path.join(OUT, "subspace_digits_checks.json"), "w") as f:
        json.dump(res, f, indent=1)


def merge(cache_path, shards):
    cache = load(cache_path)
    for sh in shards:
        cache.update(load(sh))
    json.dump(cache, open(cache_path, "w"))
    print(f"cache {cache_path}: {len(cache)} runs")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "checks":
        checks()
    elif cmd == "work":
        work(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif cmd == "merge":
        merge(sys.argv[2], sys.argv[3:])
    elif cmd == "report":
        report(sys.argv[2])
    elif cmd == "plot":
        _s = json.load(open(os.path.join(OUT, "subspace_digits.json")))
        plot(_s["methods"], _s["frontiers"])
    elif cmd == "select":
        select(load(sys.argv[2]), verbose=True)
    elif cmd == "all":
        path = os.path.join(HERE, "subspace_digits_runs.json")
        cache = load(path)
        run_jobs(sel_jobs(), cache)
        run_jobs(ext_jobs(select(cache)), cache)
        best = select(cache)
        run_jobs(held_jobs(best, select(cache, old=True)), cache)
        run_jobs(front_jobs(best), cache)
        json.dump(cache, open(path, "w"))
        report(path)
