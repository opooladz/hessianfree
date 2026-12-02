#!/usr/bin/env python3
"""Retention diagnosis for the post "PSGD With the Series' Dials" (follows
exp_psgd_plus_retention.py: same task, model, anchors, adapters).

What changes relative to the first experiment:
  * learning rates: 9 points, 8 per decade, over 2e-4 .. 2e-3 (LR_GRID), for every adapter;
  * every PSGD adapter's preconditioner rate and damping are tuned:
    lr_preconditioner in LRP_GRID x damping in DAMP_GRID (the grids of the first diagnosis,
    {0.1, 0.5, 1} x {1e-6, 1e-4, 1e-2}, selected lr_precond 0.1 and damping 1e-2 for every PSGD
    adapter, both edges; the grids are extended downward in lr_precond and upward in damping
    until every selection is interior), selected on seeds 0-2 by the area under the
    retention-plasticity frontier (AUF, below) traced by all nine rates at that setting;
    protection knobs are kept at the first experiment's selections (soft: fraction 0.75,
    eps 0.4; hard / post-projected / projected AdamW: 0.25);
  * a soft-projected AdamW baseline: AdamW's update mapped through the soft projectors
    (F + eps H) on both sides, its knobs selected from the soft ST-PSGD knob set by AUF;
  * second stage, at each adapter's selected (lr_precond, damping, knobs): the remaining step
    hyper-parameters on a joint grid, selected by the same AUF on seeds 0-2 -- for PSGD adapters
    momentum x grad clip x preconditioner init scale (MOM_GRID x CLIP_GRID x INIT_GRID), for the
    AdamW-based adapters beta1 x beta2 (B1_GRID x B2_GRID); grids are extended until every
    selection is interior or on a natural boundary (momentum 0, no clip, beta1 0, and beta2 -> 1:
    over 300 steps beta2 >= 0.9999 makes Adam's bias-corrected second moment the plain running mean
    of g^2, and the selection AUF is flat from 0.999 up);
  * held-out seeds 3-32 (30 seeds), full rate grid at the selected setting;
  * frontier metrics: plasticity at fixed retention r in {0.8, 0.9} = the best plasticity on
    the piecewise-linear rate curve among points with retention >= r (0 if none); AUF = the
    mean over r in [0.5, 1.0] of that envelope;
  * the update's energy in the old task's low-variance subspace: for each layer, the
    fraction of ||W_adapted - W_anchor||_F^2 in the bottom half of the eigenbasis of the
    layer's input second moment on the original domain (inputs for W1, hidden activations
    for W2), recorded for every run.

Writes assets/images/psgd_plus_retention_diag.{json,png}.
Run:  python src/implementations/exp_psgd_plus_retention_diag.py            (serial, everything)
Sharded (one torch thread per process):
      ... work sel <i> <n> <shard.json>     selection runs, every n-th job from i
      ... work held <i> <n> <shard.json>    held-out runs at the selections implied by the merged JSON
      ... merge <shard.json> ...            merge shards into the JSON
      ... select                            print the selections (and grid-edge flags) from the JSON
      then the serial command (all runs cached) selects, summarises and plots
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
import exp_psgd_plus_retention as base  # noqa: E402

LR_GRID = [float(f"{2e-4 * 10 ** (k / 8):.3g}") for k in range(9)]
LRP_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.5, 1.0]
DAMP_GRID = [1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0]
SEL_SEEDS = [0, 1, 2]
HELD = list(range(3, 33))
MOM_GRID = [0.0, 0.5, 0.9, 0.95, 0.99]
CLIP_GRID = [0.1, 0.3, 1.0, 3.0, math.inf]
INIT_GRID = [0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
B1_GRID = [0.0, 0.25, 0.5, 0.9, 0.95]
B2_GRID = [0.95, 0.99, 0.999, 0.9999, 0.99999]
HP_DEFAULT = {"psgd": (0.9, 1.0, 1.0), "adam": (0.9, 0.999)}   # (momentum, clip, init scale); (beta1, beta2)
TUNE_LRS = LR_GRID               # the (lr_precond, damping, knob) selection uses all nine rates
KNOB = {"projected_adamw": (0.25, None), "postproj_psgd": (0.25, None), "soft_st_psgd": (0.75, 0.4),
        "hard_st_psgd": (0.25, None), "kron_psgd": (None, None), "adamw": (None, None)}
SOFT_KNOBS = [(0.5, 0.4), (0.5, 0.1), (0.75, 0.4), (0.25, 0.4)]
PSGD = ["kron_psgd", "diag_psgd", "postproj_psgd", "soft_st_psgd", "hard_st_psgd"]
METHODS = ["adamw", "projected_adamw", "soft_projected_adamw", "kron_psgd", "diag_psgd", "postproj_psgd", "soft_st_psgd", "hard_st_psgd"]
LABELS = dict(base.LABELS, soft_projected_adamw="soft-projected AdamW", diag_psgd="elementwise PSGD (diagonal whitening)")
# blog palette: PSGD adapters in the rose family (#7a3535 = Kron-PSGD), AdamW-based comparisons in greys (#4c5159 = AdamW), dashed
COLORS = {"adamw": "#4c5159", "projected_adamw": "#b3b8bf", "soft_projected_adamw": "#8a919b", "kron_psgd": "#7a3535",
          "diag_psgd": "#c48a8a", "postproj_psgd": "#dbb4b4", "soft_st_psgd": "#a85a5a", "hard_st_psgd": "#4a1f1f"}
LS = {m: ("--" if m in ("adamw", "projected_adamw", "soft_projected_adamw") else "-") for m in COLORS}
KNOB["diag_psgd"] = (None, None)


def low_var_bases(anchor, task):
    """bottom-half eigenvectors of the original-domain input second moment of each layer."""
    x = task["A_train"][0]
    with torch.no_grad():
        h = torch.tanh(x @ anchor.W1.T)
    out = []
    for z in (x, h):
        w, V = torch.linalg.eigh(z.T @ z / len(z))
        out.append(V[:, : z.shape[1] // 2])
    return out


def adapt(method, lr, seed, task, anchor, fraction, eps, lrp=0.5, damping=1e-4, hp=None):
    adam_like = method in ("adamw", "projected_adamw", "soft_projected_adamw")
    hp = hp if hp is not None else HP_DEFAULT["adam" if adam_like else "psgd"]
    model = copy.deepcopy(anchor)
    params = [model.W1, model.W2]
    it = base.batches(task["B_train"], 10_000 + seed)
    proj = base.projectors(anchor, fraction if fraction is not None else 0.5)
    soft = {}
    if method == "soft_projected_adamw":
        for name, W in (("W1", anchor.W1), ("W2", anchor.W2)):
            _, SL, SR = pp.soft_svd_target(W.detach(), proj[name][2], eps, eps)
            soft[name] = (SL @ SL, SR @ SR)          # F + eps H on each side
    if not adam_like:
        mom, clip, init = hp
        common = dict(preconditioner_init_scale=init, preconditioner_max_skew=1.0, lr_params=lr, lr_preconditioner=lrp, betaL=0.9,
                      damping=damping, momentum=mom, grad_clip_max_amp=clip, whiten_grad=(mom == 0))
    opts = {}
    if method in ("soft_st_psgd", "hard_st_psgd"):
        for name, W in (("W1", model.W1), ("W2", model.W2)):
            k = proj[name][2]
            opts[id(W)] = pp.PlusOptions(target=pp.soft_svd_target(W.detach(), k, eps, eps) if method == "soft_st_psgd"
                                         else pp.hard_svd_target(W.detach(), k))
    flat = None
    if method == "diag_psgd":     # PSGD's diagonal (elementwise) whitening: Kron whitening of the flattened parameters
        flat = [p.detach().reshape(-1).clone().requires_grad_(True) for p in params]
        opt = pp.KronWhitenPlus(flat, {}, **common)
    else:
        opt = torch.optim.AdamW(params, lr=lr, betas=tuple(hp), weight_decay=0.0) if adam_like else pp.KronWhitenPlus(params, opts, **common)
    for _ in range(base.ADAPT_STEPS):
        x, y = next(it)
        before = [p.detach().clone() for p in params]
        if flat is not None:
            opt.step(lambda: torch.nn.functional.cross_entropy(
                torch.tanh(x @ flat[0].view_as(params[0]).T) @ flat[1].view_as(params[1]).T, y))
            with torch.no_grad():
                for p, f in zip(params, flat):
                    p.copy_(f.view_as(p))
        elif adam_like:
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            opt.step()
        else:
            opt.step(lambda: torch.nn.functional.cross_entropy(model(x), y))
        if method in ("projected_adamw", "postproj_psgd"):
            with torch.no_grad():
                for p, b, name in zip(params, before, ("W1", "W2")):
                    FL, FR, _ = proj[name]
                    p.copy_(b + FL @ (p - b) @ FR)
        if method == "soft_projected_adamw":
            with torch.no_grad():
                for p, b, name in zip(params, before, ("W1", "W2")):
                    AL, AR = soft[name]
                    p.copy_(b + AL @ (p - b) @ AR)
    lows = low_var_bases(anchor, task)
    energy = []
    for p, a, V in zip(params, (anchor.W1, anchor.W2), lows):
        d = (p - a).detach()
        energy.append(float((d @ V).pow(2).sum() / d.pow(2).sum().clamp_min(1e-300)))
    return base.accuracy(model, task["A_test"]), base.accuracy(model, task["B_test"]), energy


def envelope(points, rs):
    """points: list of (retention, plasticity) in rate order.  Best plasticity at retention >= r on the
    piecewise-linear curve."""
    dense = []
    for (r0, p0), (r1, p1) in zip(points[:-1], points[1:]):
        for w in np.linspace(0, 1, 101):
            dense.append(((1 - w) * r0 + w * r1, (1 - w) * p0 + w * p1))
    if len(points) == 1:
        dense = list(points)
    dense = np.array(dense)
    return np.array([dense[dense[:, 0] >= r, 1].max() if np.any(dense[:, 0] >= r) else 0.0 for r in rs])


R_AUF = np.linspace(0.5, 1.0, 101)


def frontier_metrics(points):
    env = envelope(points, R_AUF)
    return {"auf": float(env.mean()), "p_at_0.8": float(envelope(points, [0.8])[0]), "p_at_0.9": float(envelope(points, [0.9])[0])}


PATH = os.path.join(OUT, "psgd_plus_retention_diag.json")


def candidates(m):
    if m in PSGD:
        return [(KNOB[m][0], KNOB[m][1], lrp, d) for lrp in LRP_GRID for d in DAMP_GRID]
    if m == "soft_projected_adamw":
        return [(f, e, 0.5, 1e-4) for f, e in SOFT_KNOBS]
    return [(KNOB[m][0], KNOB[m][1], 0.5, 1e-4)]


def hp_kind(m):
    return "psgd" if m in PSGD else "adam"


def run_key(m, lr, seed, frac, eps, lrp, damp, hp=None):
    key = f"{m}|lr={lr:g}|seed={seed}|frac={frac}|eps={eps}|lrp={lrp:g}|damp={damp:g}"
    if hp is not None and tuple(hp) != HP_DEFAULT[hp_kind(m)]:
        key += "|hp=" + ",".join(f"{x:g}" for x in hp)
    return key


def hp_candidates(m):
    if m in PSGD:
        return [(a, b, c) for a in MOM_GRID for b in CLIP_GRID for c in INIT_GRID]
    return [(a, b) for a in B1_GRID for b in B2_GRID]


def hp_edges(m, hp):
    if m in PSGD:
        mom, clip, init = hp
        return ([f"momentum {mom:g}"] if mom == MOM_GRID[-1] else []) + ([f"clip {clip:g}"] if clip == CLIP_GRID[0] else []) \
            + ([f"init {init:g}"] if init in (INIT_GRID[0], INIT_GRID[-1]) else [])
    b1, b2 = hp
    return ([f"beta1 {b1:g}"] if b1 == B1_GRID[-1] or (b1 == B1_GRID[0] and b1 > 0) else []) \
        + ([f"beta2 {b2:g}"] if b2 == B2_GRID[0] else [])   # beta2 >= 0.999 is the beta2 -> 1 limit over 300 steps (flat in AUF)


def select_all(J, verbose=True):
    """selection from the cached runs only (every needed run must be present)."""
    sel = {}
    for m in METHODS:
        scores = {}
        for c in candidates(m):
            per = [[J["runs"][run_key(m, lr, s, *c)][:2] for lr in TUNE_LRS] for s in SEL_SEEDS]
            scores[c] = frontier_metrics([tuple(x) for x in np.array(per).mean(0)])["auf"]
        best = max(scores, key=scores.get)
        edge = []
        if m in PSGD:
            if best[2] in (LRP_GRID[0], LRP_GRID[-1]):
                edge.append(f"lr_precond {best[2]:g}")
            if best[3] in (DAMP_GRID[0], DAMP_GRID[-1]):
                edge.append(f"damping {best[3]:g}")
        sel[m] = {"fraction": best[0], "eps": best[1], "lr_precond": best[2], "damping": best[3],
                  "on_grid_edge": edge, "selection_auf": {str(k): v for k, v in scores.items()}}
        if verbose:
            print(f"select {m:22s}: {best} AUF {scores[best]:.4f} edge {edge}", flush=True)
    return sel


def base_cfg(s):
    return (s["fraction"], s["eps"], s["lr_precond"], s["damping"])


def select_hp(J, verbose=True):
    """stage 2: joint grid of the step hyper-parameters at the stage-1 selection."""
    sel1 = select_all(J, verbose=verbose)
    sel = {}
    for m in METHODS:
        c = base_cfg(sel1[m])
        scores = {}
        for hp in hp_candidates(m):
            per = [[J["runs"][run_key(m, lr, s, *c, hp)][:2] for lr in TUNE_LRS] for s in SEL_SEEDS]
            scores[hp] = frontier_metrics([tuple(x) for x in np.array(per).mean(0)])["auf"]
        best = max(scores, key=scores.get)
        sel[m] = dict(sel1[m], hp=list(best), hp_names=["momentum", "grad_clip", "init_scale"] if m in PSGD else ["beta1", "beta2"],
                      hp_on_grid_edge=hp_edges(m, best), stage1_auf=scores[HP_DEFAULT[hp_kind(m)]],
                      hp_selection_auf={",".join(f"{x:g}" for x in k): v for k, v in scores.items()})
        if verbose:
            print(f"select2 {m:22s}: hp {best} AUF {scores[best]:.4f} (default {scores[HP_DEFAULT[hp_kind(m)]]:.4f}) edge {sel[m]['hp_on_grid_edge']}", flush=True)
    return sel


def jobs(phase, J=None):
    if phase == "sel":
        out = [(m, lr, s, *c, None) for m in METHODS for c in candidates(m) for s in SEL_SEEDS for lr in TUNE_LRS]
    elif phase == "sel2":
        sel = select_all(J, verbose=False)
        out = [(m, lr, s, *base_cfg(sel[m]), hp) for m in METHODS for hp in hp_candidates(m) for s in SEL_SEEDS for lr in TUNE_LRS]
    else:
        sel = select_hp(J, verbose=False)
        out = [(m, lr, s, *base_cfg(sel[m]), tuple(sel[m]["hp"])) for m in METHODS for s in HELD for lr in LR_GRID]
    return sorted(set(out), key=lambda j: (j[2], str(j)))


def work(phase, i, n, shard):
    torch.manual_seed(0)
    J = json.load(open(PATH)) if os.path.exists(PATH) else {"runs": {}}
    R = json.load(open(shard)) if os.path.exists(shard) else {"runs": {}}
    tasks, anchors = {}, {}
    todo = [j for j in jobs(phase, J)[i::n] if run_key(*j) not in J["runs"] and run_key(*j) not in R["runs"]]
    t0 = time.time()
    for k, (m, lr, seed, frac, eps, lrp, damp, hp) in enumerate(todo):
        if seed not in tasks:
            tasks.clear(); anchors.clear()
            tasks[seed] = base.make_task(seed)
            anchors[seed] = base.pretrain(seed, tasks[seed])
        R["runs"][run_key(m, lr, seed, frac, eps, lrp, damp, hp)] = adapt(m, lr, seed, tasks[seed], anchors[seed], frac, eps, lrp, damp, hp)
        if k % 20 == 19 or k == len(todo) - 1:
            json.dump(R, open(shard, "w"))
            print(f"{phase} worker {i}/{n}: {k+1}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)


def merge(shards):
    J = json.load(open(PATH)) if os.path.exists(PATH) else {"runs": {}}
    for sh in shards:
        J["runs"].update(json.load(open(sh))["runs"])
    json.dump(J, open(PATH, "w"))


def plot(J):
    """Draw psgd_plus_retention_diag.png from the JSON that main() writes (J["summary"])."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = J["summary"]
    plt.rcParams.update({"figure.facecolor": base.C_BG, "axes.facecolor": base.C_BG, "savefig.facecolor": base.C_BG, "axes.edgecolor": base.C_TEXT,
                         "axes.labelcolor": base.C_TEXT, "xtick.color": base.C_TEXT, "ytick.color": base.C_TEXT, "text.color": base.C_TEXT, "font.size": 12.5,
                         "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#c9c3bb", "grid.linewidth": 0.6, "savefig.dpi": 220})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6))
    ax = axes[0]
    for m in METHODS:
        pts = np.array(summ[m]["mean_curve"])
        ax.plot(pts[:, 0], pts[:, 1], marker="o", ls=LS[m], ms=3, lw=1.6, color=COLORS[m], label=LABELS[m])
    for r in (0.8, 0.9):
        ax.axvline(r, color=base.C_TEXT, lw=0.7, ls=":")
    ax.set_xlabel("retention (original domain)")
    ax.set_ylabel("plasticity (shifted domain)")
    ax.set_title(f"rate curves 2e-4 to 2e-3 at selected\nsettings, {len(HELD)} held-out seeds (mean)", fontsize=12.5)
    ax.grid(True, alpha=0.4)
    ax = axes[1]
    for m in METHODS:
        ax.semilogx(LR_GRID, summ[m]["low_var_energy_W1_by_lr"], marker="o", ls=LS[m], ms=3, lw=1.4, color=COLORS[m], label=LABELS[m])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([2e-4, 5e-4, 1e-3, 2e-3], ["2e-4", "5e-4", "1e-3", "2e-3"])
    ax.set_xlabel("parameter learning rate")
    ax.set_ylabel("fraction of ΔW1 energy in the\nold low-variance half")
    ax.set_title("where the first-layer update lands,\nheld-out seeds (mean)", fontsize=12.5)
    ax.grid(True, which="both", alpha=0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=11.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(OUT, "psgd_plus_retention_diag.png"), bbox_inches="tight")


def main():
    t0 = time.time()
    path = PATH
    J = json.load(open(path)) if os.path.exists(path) else {"runs": {}}
    tasks, anchors = {}, {}

    def get(seed):
        if seed not in tasks:
            tasks[seed] = base.make_task(seed)
            anchors[seed] = base.pretrain(seed, tasks[seed])
        return tasks[seed], anchors[seed]

    def run(m, lr, seed, frac, eps, lrp, damp, hp=None):
        key = run_key(m, lr, seed, frac, eps, lrp, damp, hp)
        if key not in J["runs"]:
            task, anchor = get(seed)
            J["runs"][key] = adapt(m, lr, seed, task, anchor, frac, eps, lrp, damp, hp)
        return J["runs"][key]

    def curve(m, seeds, frac, eps, lrp, damp, hp=None, lrs=LR_GRID):
        """mean (retention, plasticity) per rate over seeds, and per-seed curves."""
        per = [[run(m, lr, s, frac, eps, lrp, damp, hp)[:2] for lr in lrs] for s in seeds]
        mean = np.array(per).mean(0)
        return [tuple(x) for x in mean], per

    for m in METHODS:
        for c in candidates(m):
            curve(m, SEL_SEEDS, *c, lrs=TUNE_LRS)
    json.dump(J, open(path, "w"))
    sel1 = select_all(J)
    for m in METHODS:
        for hp in hp_candidates(m):
            curve(m, SEL_SEEDS, *base_cfg(sel1[m]), hp, lrs=TUNE_LRS)
    json.dump(J, open(path, "w"))
    sel = select_hp(J)
    stage1 = {}
    for m in METHODS:     # held-out AUF at the stage-1 selection (default step hyper-parameters), for the record
        stage1[m] = [frontier_metrics([tuple(x) for x in pc])["auf"] for pc in curve(m, HELD, *base_cfg(sel1[m]))[1]]
    summ = {}
    for m in METHODS:
        c = (*base_cfg(sel[m]), tuple(sel[m]["hp"]))
        pts, per = curve(m, HELD, *c)
        json.dump(J, open(path, "w"))
        per_seed = [frontier_metrics([tuple(x) for x in pc]) for pc in per]
        en = np.array([[run(m, lr, s, *c)[2] for lr in LR_GRID] for s in HELD])   # seeds x rates x layers
        summ[m] = {"selected": dict(sel[m], hp=[x if math.isfinite(x) else "none" for x in sel[m]["hp"]]), "mean_curve": pts,
                   **{f"{k}_mean": float(np.mean([d[k] for d in per_seed])) for k in ("auf", "p_at_0.8", "p_at_0.9")},
                   **{f"{k}_sd": float(np.std([d[k] for d in per_seed], ddof=1)) for k in ("auf", "p_at_0.8", "p_at_0.9")},
                   **{f"{k}_per_seed": [d[k] for d in per_seed] for k in ("auf", "p_at_0.8", "p_at_0.9")},
                   "stage1_auf_per_seed": stage1[m], "stage1_auf_mean": float(np.mean(stage1[m])),
                   "low_var_energy_W1_by_lr": en[:, :, 0].mean(0).tolist(), "low_var_energy_W2_by_lr": en[:, :, 1].mean(0).tolist()}
        print(f"held-out {m:22s}: AUF {summ[m]['auf_mean']:.4f} ± {summ[m]['auf_sd']:.4f}; P@0.8 {summ[m]['p_at_0.8_mean']:.3f} ± {summ[m]['p_at_0.8_sd']:.3f}; "
              f"P@0.9 {summ[m]['p_at_0.9_mean']:.3f} ± {summ[m]['p_at_0.9_sd']:.3f}; low-var energy W1 {np.round(en[:, :, 0].mean(0), 3).tolist()} ({time.time()-t0:.0f}s)", flush=True)

    def paired(m1, m2, k):
        d = np.array(summ[m1][f"{k}_per_seed"]) - np.array(summ[m2][f"{k}_per_seed"])
        from scipy.stats import t as student_t
        h = float(student_t.ppf(0.975, len(d) - 1)) * d.std(ddof=1) / math.sqrt(len(d))
        return {"mean": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)]}
    pairs = {}
    for m1, m2 in (("diag_psgd", "adamw"), ("kron_psgd", "diag_psgd"), ("soft_st_psgd", "adamw"), ("soft_st_psgd", "soft_projected_adamw"), ("kron_psgd", "adamw"),
                   ("kron_psgd", "soft_projected_adamw"), ("soft_st_psgd", "kron_psgd"),
                   ("hard_st_psgd", "postproj_psgd"), ("soft_projected_adamw", "adamw")):
        for k in ("auf", "p_at_0.8", "p_at_0.9"):
            pairs[f"{m1} - {m2} | {k}"] = paired(m1, m2, k)
            print(f"paired {m1} - {m2} {k}: {pairs[f'{m1} - {m2} | {k}']}")
    for m in METHODS:
        d = np.array(summ[m]["auf_per_seed"]) - np.array(stage1[m])
        pairs[f"{m} final - stage1 | auf"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1))}
    J["summary"], J["paired"] = summ, pairs
    J["protocol"] = {"lr_grid": LR_GRID, "lrp_grid": LRP_GRID, "damping_grid": DAMP_GRID,
                     "momentum_grid": MOM_GRID, "clip_grid": [str(x) for x in CLIP_GRID], "init_scale_grid": INIT_GRID,
                     "beta1_grid": B1_GRID, "beta2_grid": B2_GRID, "selection_seeds": SEL_SEEDS,
                     "held_out_seeds": HELD, "selection_metric": "AUF of the seed-mean rate curve on the selection seeds",
                     "auf": "mean over r in linspace(0.5, 1, 101) of the best plasticity with retention >= r on the piecewise-linear rate curve",
                     "stats": "per-seed frontier metrics, mean ± sample sd (ddof=1); paired 95% t intervals over held-out seeds",
                     "hardware": "float64, one torch thread per process; stage 1 on TPU-VM host CPUs, stage 2, the elementwise arm and all "
                                 "held-out runs at the final selections on an Apple M4 Pro (cross-machine differences ~1e-3 in single accuracies)",
                     "note": "protection knobs of PSGD adapters kept at the first experiment's selections; stage 2 tunes the step "
                             "hyper-parameters jointly at the stage-1 (lr_precond, damping, knob) selection"}
    json.dump(J, open(path, "w"))

    plot(J)
    print("saved", time.time() - t0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "work":
        work(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot(json.load(open(PATH)))
    elif len(sys.argv) > 1 and sys.argv[1] == "select":
        select_hp(json.load(open(PATH)))
    else:
        main()
