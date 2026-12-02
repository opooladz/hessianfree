"""Retention experiment for the target slot of psgd_plus.KronWhitenPlus, following the
protocol of the subspace-targeted note on a synthetic domain shift (no external data):

  task      10 Gaussian classes in R^64 with anisotropic within-class covariance and class
            means scaled so that the domains interfere (pretrained accuracy below one);
            domain A = original features, domain B = the same labels under a fixed random
            orthogonal rotation of the inputs (the note's "severe fixed orthogonal rotation")
  model     64 -> 64 -> 10 tanh MLP without biases (every parameter is a matrix)
  protocol  pretrain on A with AdamW; adapt on B with each optimizer; report accuracy on A
            after adaptation (retention) and on B (plasticity).  Learning rates and the
            protection knobs (fraction, eps) are selected on seeds 0-2 by the harmonic mean of
            the two; seeds 3-14 are held out.
  methods   AdamW; projected AdamW (hard); Kron-PSGD (KronWhitenPlus, isotropic target);
            post-projected Kron-PSGD (hard: full-space fit, projector on the update);
            soft ST-PSGD (weight-SVD target, protection fraction 1/2, eps 0.4);
            hard ST-PSGD (reduced coordinates, same protected triples).

Writes assets/images/psgd_plus_retention.png and assets/images/psgd_plus_retention.json.
Run:  python src/implementations/exp_psgd_plus_retention.py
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

import psgd_plus as pp  # noqa: E402

D_IN, HID, NCLS = 64, 64, 10
N_TRAIN, N_TEST = 4000, 2000
PRE_STEPS, ADAPT_STEPS, BATCH = 800, 300, 128
MEAN_SCALE = 0.9                      # class-mean scale; small enough that the two domains interfere
GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
# protection knobs swept per method on the selection seeds, as the note prescribes (fraction, eps)
KNOBS = {"adamw": [(None, None)], "kron_psgd": [(None, None)],
         "projected_adamw": [(0.25, None), (0.5, None), (0.75, None)],
         "postproj_psgd": [(0.25, None), (0.5, None), (0.75, None)],
         "soft_st_psgd": [(0.5, 0.4), (0.5, 0.1), (0.75, 0.4), (0.25, 0.4)],
         "hard_st_psgd": [(0.25, None), (0.5, None), (0.75, None)]}
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"


def make_task(seed: int):
    g = np.random.default_rng(1000 + seed)
    means = g.standard_normal((NCLS, D_IN)) * MEAN_SCALE
    Qw, _ = np.linalg.qr(g.standard_normal((D_IN, D_IN)))
    Lw = Qw * np.sqrt(np.logspace(0, 1, D_IN))                      # within-class covariance of condition 10
    Rrot, _ = np.linalg.qr(g.standard_normal((D_IN, D_IN)))          # the domain shift

    def sample(n, rotate):
        y = g.integers(0, NCLS, n)
        x = means[y] + g.standard_normal((n, D_IN)) @ Lw.T
        if rotate:
            x = x @ Rrot.T
        return torch.tensor(x), torch.tensor(y)

    return {"A_train": sample(N_TRAIN, False), "A_test": sample(N_TEST, False),
            "B_train": sample(N_TRAIN, True), "B_test": sample(N_TEST, True)}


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


def batches(data, seed):
    gen = torch.Generator().manual_seed(seed)
    n = data[0].shape[0]
    while True:
        idx = torch.randperm(n, generator=gen)
        for i in range(0, n - BATCH + 1, BATCH):
            j = idx[i:i + BATCH]
            yield data[0][j], data[1][j]


def pretrain(seed, task):
    model = MLP(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    it = batches(task["A_train"], seed)
    for _ in range(PRE_STEPS):
        x, y = next(it)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    return model


def projectors(model, k_frac):
    """Hard free/protected projectors per matrix from the anchor SVD."""
    out = {}
    for name, W in (("W1", model.W1), ("W2", model.W2)):
        k = int(round(min(W.shape) * k_frac))
        U, _, Vh = torch.linalg.svd(W.detach(), full_matrices=True)
        FL = torch.eye(W.shape[0]) - U[:, :k] @ U[:, :k].T
        FR = torch.eye(W.shape[1]) - Vh[:k].T @ Vh[:k]
        out[name] = (FL, FR, k)
    return out


def adapt(method, lr, seed, task, anchor, fraction=0.5, eps=0.4):
    model = copy.deepcopy(anchor)
    params = [model.W1, model.W2]
    it = batches(task["B_train"], 10_000 + seed)
    proj = projectors(anchor, fraction if fraction is not None else 0.5)
    common = dict(preconditioner_init_scale=1.0, preconditioner_max_skew=1.0, lr_params=lr, lr_preconditioner=0.5, betaL=0.9,
                  damping=1e-4, momentum=0.9, grad_clip_max_amp=1.0, whiten_grad=False)
    opts = {}
    if method in ("soft_st_psgd", "hard_st_psgd"):
        for name, W in (("W1", model.W1), ("W2", model.W2)):
            k = proj[name][2]
            opts[id(W)] = pp.PlusOptions(target=pp.soft_svd_target(W.detach(), k, eps, eps) if method == "soft_st_psgd"
                                         else pp.hard_svd_target(W.detach(), k))
    if method in ("adamw", "projected_adamw"):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    else:
        opt = pp.KronWhitenPlus(params, opts, **common)
    resid = 0.0
    for _ in range(ADAPT_STEPS):
        x, y = next(it)
        before = [p.detach().clone() for p in params]
        if method in ("adamw", "projected_adamw"):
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
        if method in ("projected_adamw", "postproj_psgd", "hard_st_psgd"):
            with torch.no_grad():
                for p, b, name in zip(params, before, ("W1", "W2")):
                    FL, FR, _ = proj[name]
                    dW = p - b
                    resid = max(resid, float(((dW - FL @ dW @ FR).norm() / (dW.norm() + 1e-30))))
    return accuracy(model, task["A_test"]), accuracy(model, task["B_test"]), resid


METHODS = ["adamw", "projected_adamw", "kron_psgd", "postproj_psgd", "soft_st_psgd", "hard_st_psgd"]
LABELS = {"adamw": "AdamW", "projected_adamw": "projected AdamW (hard)", "kron_psgd": "Kron-PSGD (isotropic target)",
          "postproj_psgd": "post-projected Kron-PSGD (hard)", "soft_st_psgd": "soft ST-PSGD (target slot)",
          "hard_st_psgd": "hard ST-PSGD (reduced coordinates)"}
COLORS = {"adamw": C_ADAM, "projected_adamw": "#d3c39a", "kron_psgd": C_MUON, "postproj_psgd": C_RMNP,
          "soft_st_psgd": C_PSGD, "hard_st_psgd": C_HYB}


def plot(summary):
    """Draw psgd_plus_retention.png from the summary dict that main() writes to psgd_plus_retention.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = {m: summary[m]["rows"] for m in METHODS}
    best = {m: (summary[m]["lr"], summary[m]["fraction"], summary[m]["eps"]) for m in METHODS}
    sweep = summary["sweep"]
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG, "axes.edgecolor": C_TEXT,
                         "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT, "text.color": C_TEXT, "font.size": 12.5,
                         "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#c9c3bb", "grid.linewidth": 0.6, "savefig.dpi": 220})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    ax = axes[0]
    for m in METHODS:
        arr = np.array(rows[m])
        ax.errorbar(arr[:, 0].mean(), arr[:, 1].mean(), xerr=arr[:, 0].std(ddof=1), yerr=arr[:, 1].std(ddof=1), fmt="o", ms=6, capsize=4, color=COLORS[m], label=LABELS[m])
    ax.set_xlabel("retention: accuracy on the\noriginal domain after adaptation")
    ax.set_ylabel("plasticity: accuracy on the shifted domain")
    ax.set_title("selected rates and knobs,\n12 held-out seeds (mean ± sd)", fontsize=12.5)
    ax.grid(True, alpha=0.4)
    ax = axes[1]
    placed = []                                   # skip an lr label that would sit on top of one already drawn
    for m in METHODS:
        fb, eb = best[m][1], best[m][2]
        pts = sorted([q for q in sweep[m] if q["fraction"] == fb and q["eps"] == eb], key=lambda q: q["lr"])
        ax.plot([q["retention"] for q in pts], [q["plasticity"] for q in pts], "o-", ms=4, lw=1.6, color=COLORS[m], label=LABELS[m])
        for q in pts:
            if any(abs(q["retention"] - x) < 0.09 and abs(q["plasticity"] - y) < 0.06 for x, y in placed):
                continue
            placed.append((q["retention"], q["plasticity"]))
            ax.annotate(f"{q['lr']:g}", (q["retention"], q["plasticity"]), textcoords="offset points", xytext=(3, 3), fontsize=10, color=COLORS[m])
    ax.set_xlabel("retention (selection seeds 0–2)")
    ax.set_ylabel("plasticity (selection seeds 0–2)")
    ax.set_title("the trade-off traced by the learning rate\n(labels: lr), at each method's selected knobs", fontsize=12.5)
    ax.grid(True, alpha=0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=11.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    path = os.path.join(OUT, "psgd_plus_retention.png")
    fig.savefig(path, bbox_inches="tight")
    return path


def main():
    t0 = time.time()
    tasks, anchors, pre_acc = {}, {}, {}
    for seed in range(15):
        tasks[seed] = make_task(seed)
        anchors[seed] = pretrain(seed, tasks[seed])
        pre_acc[seed] = (accuracy(anchors[seed], tasks[seed]["A_test"]), accuracy(anchors[seed], tasks[seed]["B_test"]))
    print(f"pretrained 15 anchors in {time.time()-t0:.0f}s; mean accuracy on A {np.mean([a for a, _ in pre_acc.values()]):.3f}, on B before adaptation {np.mean([b for _, b in pre_acc.values()]):.3f}", flush=True)
    # selection on seeds 0-2 by the harmonic mean of retention and plasticity, over the rate grid and the protection knobs
    best = {}
    sweep = {m: [] for m in METHODS}          # every (lr, fraction, eps) point on the selection seeds: the frontier
    for m in METHODS:
        scores = {}
        for (frac, eps) in KNOBS[m]:
            for lr in GRID:
                vals = [adapt(m, lr, s, tasks[s], anchors[s], frac, eps)[:2] for s in range(3)]
                a, b = np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])
                scores[(lr, frac, eps)] = 2 * a * b / (a + b + 1e-12)
                sweep[m].append({"lr": lr, "fraction": frac, "eps": eps, "retention": float(a), "plasticity": float(b)})
        best[m] = max(scores, key=scores.get)
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
        print(f"select {m:16s}: best (lr, fraction, eps) = {best[m]} HM {scores[best[m]]:.3f}; next {[(k, round(v, 3)) for k, v in top[1:]]} ({time.time()-t0:.0f}s)", flush=True)
    rows = {m: [] for m in METHODS}
    resids = {m: 0.0 for m in METHODS}
    for m in METHODS:
        for s in range(3, 15):
            a, b, r = adapt(m, best[m][0], s, tasks[s], anchors[s], best[m][1], best[m][2])
            rows[m].append((a, b))
            resids[m] = max(resids[m], r)
        arr = np.array(rows[m])
        print(f"held-out {m:16s}: retention {arr[:,0].mean():.4f} ± {arr[:,0].std(ddof=1):.4f}, plasticity {arr[:,1].mean():.4f} ± {arr[:,1].std(ddof=1):.4f}, max constraint residual {resids[m]:.1e}", flush=True)
    summary = {m: {"lr": best[m][0], "fraction": best[m][1], "eps": best[m][2], "retention_mean": float(np.mean([a for a, _ in rows[m]])), "retention_sd": float(np.std([a for a, _ in rows[m]], ddof=1)),
                   "plasticity_mean": float(np.mean([b for _, b in rows[m]])), "plasticity_sd": float(np.std([b for _, b in rows[m]], ddof=1)),
                   "max_constraint_residual": resids[m], "rows": rows[m]} for m in METHODS}
    # paired differences that the note reports
    def paired(m1, m2, col):
        d = np.array([r1[col] - r2[col] for r1, r2 in zip(rows[m1], rows[m2])])
        return {"mean": float(d.mean()), "ci95": [float(d.mean() - 2.201 * d.std(ddof=1) / math.sqrt(len(d))), float(d.mean() + 2.201 * d.std(ddof=1) / math.sqrt(len(d)))]}
    summary["soft_minus_adamw_retention"] = paired("soft_st_psgd", "adamw", 0)
    summary["soft_minus_adamw_plasticity"] = paired("soft_st_psgd", "adamw", 1)
    summary["hard_minus_postproj_retention"] = paired("hard_st_psgd", "postproj_psgd", 0)
    summary["hard_minus_postproj_plasticity"] = paired("hard_st_psgd", "postproj_psgd", 1)
    summary["pretrained"] = {"A": float(np.mean([a for a, _ in pre_acc.values()])), "B": float(np.mean([b for _, b in pre_acc.values()]))}
    summary["sweep"] = sweep
    json.dump(summary, open(os.path.join(OUT, "psgd_plus_retention.json"), "w"), indent=1)
    for k in ("soft_minus_adamw_retention", "soft_minus_adamw_plasticity", "hard_minus_postproj_retention", "hard_minus_postproj_plasticity"):
        print(k, summary[k])

    path = plot(summary)
    print("saved", path, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot(json.load(open(os.path.join(OUT, "psgd_plus_retention.json"))))
    else:
        main()
