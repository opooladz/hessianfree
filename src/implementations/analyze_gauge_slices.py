"""Gauge-slice sweep: 4 optimizers x 18 constraint configs x 3 learning rates x 2 inits x 3 seeds (+ Li's groups).

Reads output/gauge_slices/*.json (exp_dead_neurons.py runs with DN_ACT=1, CPU) and prints, per optimizer and
config, the learning rate selected on the poor init at seed 0 (the dead-neuron post's protocol), the 3-seed
mean +- std of the final val loss on both inits at that lr, the best 3-seed mean over the lr grid (robustness
check), and the evenness / tail statistics of the selected runs.

usage: python analyze_gauge_slices.py [--csv]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.normpath(os.path.join(HERE, "..", "..", "output", "gauge_slices"))

CFG = [("none", {}), ("aff", {"aff": 1}), ("row", {"ball": "row"}), ("sigma", {"ball": "sigma"}),
       ("csigma", {"aff": 1, "ball": "csigma"}), ("double", {"ball": "double"}), ("ssink", {"ball": "ssink"}),
       ("sigma_out_gain", {"ball": "sigma", "ballout": 1, "gain": 1}),
       ("ortho", {"ball": "ortho"}), ("sortho", {"ball": "sortho"}),
       ("abal", {"attn": "bal"}), ("asbal", {"attn": "sbal"}), ("asbalrot", {"attn": "sbalrot"}),
       ("aqortho", {"attn": "qortho"}),
       ("sigma_asbal", {"ball": "sigma", "attn": "sbal"}), ("sigma_asbalrot", {"ball": "sigma", "attn": "sbalrot"}),
       ("ssink_asbal", {"ball": "ssink", "attn": "sbal"}), ("ssink_asbalrot", {"ball": "ssink", "attn": "sbalrot"}),
       ("row_tr", {"ball": "row", "tr": 1}), ("sigma_tr", {"ball": "sigma", "tr": 1}),
       ("csigma_tr", {"aff": 1, "ball": "csigma", "tr": 1})]
OPT = ["adamw", "muon", "kron", "kron_inf"]
NAME = {"adamw": "AdamW", "muon": "Muon", "kron": "PSGD diag(neuron)", "kron_inf": "PSGD dense"}


def norm_h(h):
    out = {}
    for k, v in h.items():
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        out[k] = v
    return out


def cfg_name(arm, h):
    h = norm_h(h)
    if arm == "plus_li":
        return "li_%s%s" % (h.get("grp"), "+csigma" if h.get("ball") == "csigma" else "")
    hh = {k: v for k, v in h.items()}
    for name, c in CFG:
        if hh == c:
            return name
    return None


def load():
    R = defaultdict(list)       # (arm, cfg, init, lr) -> [(seed, val, act, weights)]
    for f in glob.glob(os.path.join(RUN, "*_s[0-9].json")):
        d = json.load(open(f))
        arm = "kron" if d["arm"] == "plus_li" else d["arm"]
        c = cfg_name(d["arm"], d["hyper"])
        if c is None:
            continue
        last = d["log"][-1]
        R[(arm, c, d["init"], d["lr"])].append((d["seed"], last["val"], last.get("act"), last.get("weights")))
    return R


def evenness(acts):
    """mean over runs and the two layers of: p90/p10 loudness among non-silent neurons, silent fraction,
    activation kurtosis, activation crest."""
    sp, si, ku, cr = [], [], [], []
    for a in acts:
        if a is None:
            continue
        for L in a:
            r = np.asarray(L["r"])
            alive = r >= 0.01 * np.percentile(r, 90)
            ra = r[alive]
            sp.append(np.percentile(ra, 90) / np.percentile(ra, 10))
            si.append(1 - alive.mean())
            ku.append(L["kurt"])
            cr.append(L["crest"])
    m = lambda v: float(np.mean(v)) if v else float("nan")
    return m(sp), m(si), m(ku), m(cr)


def wkurt(ws):
    v = [np.mean([m["kurt"] for n, m in w.items() if n.startswith("blocks")]) for w in ws if w]
    return float(np.mean(v)) if v else float("nan")


def main():
    R = load()
    cfgs = [c for c, _ in CFG] + ["li_dense", "li_scan", "li_tri", "li_dense+csigma", "li_scan+csigma",
                                  "li_tri+csigma"]
    rows = []
    hdr = "%-18s %-16s %8s | %-15s %-15s | %-8s %-8s | %5s %5s %6s %5s %5s" % (
        "optimizer", "config", "lr*", "healthy", "poor", "best_h", "best_p", "sprd", "silnt", "kurt", "crest",
        "wkurt")
    print(hdr)
    for arm in OPT:
        for c in cfgs:
            if c.startswith("li_") and arm != "kron":
                continue
            lrs = sorted({k[3] for k in R if k[0] == arm and k[1] == c})
            if not lrs:
                continue
            # selection: poor init, seed 0
            sel = {}
            for lr in lrs:
                s0 = [v for s, v, *_ in R.get((arm, c, "poor", lr), []) if s == 0]
                if s0 and np.isfinite(s0[0]):
                    sel[lr] = s0[0]
            if not sel:
                continue
            lr_star = min(sel, key=sel.get)
            out = {}
            for init in ("healthy", "poor"):
                runs = R.get((arm, c, init, lr_star), [])
                vals = [v for _, v, *_ in runs]
                out[init] = (np.mean(vals), np.std(vals), len(vals)) if vals else (np.nan, np.nan, 0)
                means = [np.mean([v for _, v, *_ in R[(arm, c, init, lr)]]) for lr in lrs
                         if len(R.get((arm, c, init, lr), [])) >= 3]
                out["best_" + init] = min(means) if means else np.nan
            runs = R.get((arm, c, "poor", lr_star), []) + R.get((arm, c, "healthy", lr_star), [])
            sp, si, ku, cr = evenness([a for *_, a, _ in runs])
            wk = wkurt([w for *_, w in runs])
            rows.append(dict(opt=arm, cfg=c, lr=lr_star, h=out["healthy"], p=out["poor"], bh=out["best_healthy"],
                             bp=out["best_poor"], spread=sp, silent=si, kurt=ku, crest=cr, wkurt=wk))
            print("%-18s %-16s %8.4g | %.4f±%.4f(%d) %.4f±%.4f(%d) | %.4f   %.4f   | %5.2f %5.2f %6.0f %5.1f %5.2f" % (
                NAME[arm], c, lr_star, *out["healthy"], *out["poor"], out["best_healthy"], out["best_poor"],
                sp, si, ku, cr, wk))
        print()
    json.dump(rows, open(os.path.join(RUN, "summary.json"), "w"), default=float, indent=1)


if __name__ == "__main__":
    main()


def plot():
    """Figure 1: loss by optimizer and slice (mean of both inits, all seeds at the selected lr, 1 s.e.).
    Figure 2: sorted loudness profiles, poor init, layer 2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#e8e4df", "axes.facecolor": "#e8e4df", "savefig.facecolor": "#e8e4df",
                         "text.color": "#12151a", "axes.labelcolor": "#12151a", "xtick.color": "#12151a",
                         "ytick.color": "#12151a", "axes.edgecolor": "#12151a", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#d4cfc9", "grid.alpha": 0.5,
                         "legend.frameon": False, "lines.solid_capstyle": "round", "font.size": 10})
    OUTD = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
    R = load()
    rows = {(r["opt"], r["cfg"]): r for r in json.load(open(os.path.join(RUN, "summary.json")))}
    slices = [("none", "none"), ("row", "row sphere"), ("double", "doubly"), ("sigma", "Σ sphere"),
              ("ssink", "Σ-Sinkhorn"), ("sortho", "Σ-orthogonal\n(not a gauge)")]
    cols = {"adamw": "#4c5159", "muon": "#9a9ea6", "kron": "#7a3535", "kron_inf": "#c08a8a"}
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=180)
    w = 0.2
    for k, o in enumerate(OPT):
        xs, ys, es = [], [], []
        for j, (c, _) in enumerate(slices):
            c2 = c + "_tr" if (o.startswith("kron") and c == "sigma") else c
            r = rows.get((o, c2))
            if r is None:
                continue
            vals = [v for init in ("healthy", "poor") for _, v, *_ in R[(o, c2, init, r["lr"])]]
            xs.append(j + (k - 1.5) * w); ys.append(np.mean(vals)); es.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=6, color=cols[o], capsize=2, label=NAME[o])
    ax.set_xticks(range(len(slices))); ax.set_xticklabels([n for _, n in slices])
    ax.set_ylabel("final val loss (both inits, ±1 s.e.)")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(OUTD, "gauge_slices_loss.png")); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=180, sharey=True)
    show = [[("muon", "none", "Muon", "#9a9ea6", "-"), ("muon", "sigma", "Muon + Σ sphere", "#4c5159", "-")],
            [("kron", "none", "PSGD", "#c08a8a", "-"), ("kron", "row", "PSGD + row sphere", "#a05a5a", "--"),
             ("kron", "ssink", "PSGD + Σ-Sinkhorn", "#7a3535", "-")]]
    for ax, grp in zip(axes, show):
        for o, c, name, col, ls in grp:
            r = rows[(o, c)]
            prof = [np.sort(np.asarray(a[1]["r"]))[::-1] / np.percentile(a[1]["r"], 75) for _, _, a, _ in R[(o, c, "poor", r["lr"])]]
            prof = np.mean(prof, 0)
            ax.semilogy(np.linspace(0, 1, prof.size), np.maximum(prof, 1e-6), lw=2.2, color=col, ls=ls, label=name)
        ax.set_xlabel("neuron rank, loudest first"); ax.legend(fontsize=8)
    axes[0].set_ylabel("loudness / 75th percentile (layer 2, poor init)")
    fig.tight_layout(); fig.savefig(os.path.join(OUTD, "gauge_slices_loudness.png")); plt.close(fig)
    print("wrote figures")


if __name__ == "__main__" and "--plot" in sys.argv:
    plot()
