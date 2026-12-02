"""Figures for the Gaussian-orbit post (the preconditioner chooses the weight distribution).

Reads the raw result lines pulled from the TPU runs into output/gauss_orbit/:
  seeds.txt  "gd_<arm> s<k> <loss> <GDIAG json>"      (PSGD, pullpi, pull; seeds 0-2)
  kappa.txt  "K gd_kappa<k>_s<k> <loss> <GDIAG json>"  (finite stiffness)
  more.txt   same "K" format, any extra seeds (optional)
  sym.txt    same "K" format, symmetric projection M P M (gd_sym<k>, gd_syminf)
  sw.txt     "R|G0|G1 <tag> ..."                       (pretrain-then-switch runs)
Writes assets/images/gauss_orbit_kappa.png.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.normpath(os.path.join(HERE, "..", "..", "output", "gauss_orbit"))
OUTD = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
DIVERGED = 3.0   # a final loss above this is a divergence, drawn at the top edge


def load_runs():
    """Return {arm: [(seed, loss, mlp_spec_dev, mlp_exkurt)]}, arm in psgd, kappa3, ..., pullpi, pull."""
    out = {}

    def add(arm, seed, loss, js):
        d = json.loads(js)["w"]
        spec = np.mean([d[k]["spec_dev"] for k in ("wu", "wd")])
        kurt = np.mean([d[k]["exkurt"] for k in ("wu", "wd")])
        out.setdefault(arm, []).append((seed, float(loss), spec, kurt))

    for line in open(os.path.join(RUN, "seeds.txt")):
        p = line.rstrip("\n").split(" ", 3)
        if line.startswith("gd_") and len(p) == 4 and p[3].startswith("{"):
            arm = {"gd_psgd": "psgd", "gd_pullpi_gauss": "pullpi", "gd_pull_gauss": "pull"}[p[0]]
            add(arm, int(p[1][1:]), p[2], p[3])
    for fn in ("kappa.txt", "more.txt", "sym.txt"):
        f = os.path.join(RUN, fn)
        if not os.path.exists(f):
            continue
        for line in open(f):
            p = line.rstrip("\n").split(" ", 3)
            if p[0] != "K" or len(p) < 4 or not p[3].startswith("{"):
                continue
            m = re.match(r"gd_(psgd|kappa\d+|sym\d+|syminf)_s(\d+)", p[1])
            add(m.group(1), int(m.group(2)), p[2], p[3])
    return out


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#e8e4df", "axes.facecolor": "#e8e4df", "savefig.facecolor": "#e8e4df",
                         "text.color": "#12151a", "axes.labelcolor": "#12151a", "xtick.color": "#12151a",
                         "ytick.color": "#12151a", "axes.edgecolor": "#12151a", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#d4cfc9", "grid.alpha": 0.5,
                         "legend.frameon": False, "lines.solid_capstyle": "round", "font.size": 10})
    return plt


def plot_kappa(R):
    """Left: final loss per seed against the stiffness, step projection vs symmetric M P M.
    Right: MLP spectrum distance from Gaussian at the end of training."""
    plt = style()
    ks = ["1\n(PSGD)", "3", "10", "30", "∞\n(frozen)"]
    series = [("step projection", "#7a3535", -0.17, ["psgd", "kappa3", "kappa10", "kappa30", "pullpi"]),
              ("symmetric M P M", "#c08a8a", 0.17, [None, "sym3", "sym10", None, "syminf"])]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=180)
    top = 2.95
    for name, col, off, arms in series:
        for j, a in enumerate(arms):
            if a is None or a not in R:
                continue
            c, o = ("#4c5159", 0.0) if a == "psgd" else (col, off)
            if a == "psgd" and name != "step projection":
                continue
            rs = R[a]
            ok = [r for r in rs if r[1] < DIVERGED]
            bad = [r for r in rs if r[1] >= DIVERGED]
            xs = j + o + np.linspace(-0.07, 0.07, len(ok)) if len(ok) > 1 else [j + o]
            axes[0].plot(xs, [r[1] for r in ok], "o", ms=4, color=c, alpha=0.85,
                         label=name if (j == 1) else None)
            axes[0].hlines(np.median([r[1] for r in ok]), j + o - 0.12, j + o + 0.12, color=c, lw=1.5)
            axes[1].plot(xs, [r[2] for r in ok], "o", ms=4, color=c, alpha=0.85)
    for ax in axes:
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks)
        ax.set_xlabel("spectrum stiffness κ")
    axes[0].set_ylim(2.903, top)
    axes[0].set_ylabel("final val loss (line: median)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].set_ylabel("MLP spectrum distance from Gaussian")
    axes[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTD, "gauss_orbit_kappa.png"))
    plt.close(fig)


def table(R):
    for a in ("psgd", "kappa3", "kappa10", "kappa30", "pullpi", "pull", "sym3", "sym10", "syminf"):
        if a not in R:
            continue
        rs = sorted(R[a])
        ok = [r[1] for r in rs if r[1] < DIVERGED]
        print(f"{a:8s} n={len(rs)} diverged={len(rs) - len(ok)} "
              f"mean(ok)={np.mean(ok):.4f} spec={np.mean([r[2] for r in rs if r[1] < DIVERGED]):.3f} "
              + " ".join(f"s{r[0]}:{r[1]:.4f}" for r in rs))


if __name__ == "__main__":
    R = load_runs()
    table(R)
    plot_kappa(R)
