"""Learning-rate sweeps, PSGD vs Dimuon at 60M (5k and 20k steps). Reads/writes assets/images/dimuon_sweeps.{json,png}."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_BG, C_TEXT, C_PSGD, C_CMP = "#e8e4df", "#12151a", "#7a3535", "#4c5159"
plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG, "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT, "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9",
    "grid.alpha": 0.5, "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "images")
D = json.load(open(os.path.join(ROOT, "dimuon_sweeps.json")))
STY = {"psgd": (C_PSGD, "o", "PSGD Kron (Q0.5EQ1.5 + eigenbasis clip)"), "dimuon": (C_CMP, "s", "Dimuon + Nesterov")}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), dpi=180)
for a, h in zip(ax, ("5k", "20k")):
    for m, (c, mk, lab) in STY.items():
        lrs = sorted(D[h][m], key=float)
        x = np.array([float(l) for l in lrs]); v = [D[h][m][l] for l in lrs]
        a.plot(x, [s[0] for s in v], color=c, marker=mk, lw=2.2, label=lab + " (seed 0)", solid_capstyle="round")
        for xi, s in zip(x, v):
            if len(s) > 1:   # three-seed mean +- std, offset slightly right of the seed-0 point
                a.errorbar([xi * 1.06], [np.mean(s)], yerr=[np.std(s, ddof=1)], color=c, capsize=4, lw=1.4, fmt="D", ms=4,
                           mfc=C_BG, label=None)
    if ("%s_dimuon_wd0.05" % h) in D:   # Dimuon at its tuned weight decay 0.05, three seeds
        lw_, sd = next(iter(D["%s_dimuon_wd0.05" % h].items()))
        lw_ = float(lw_)
        a.errorbar([lw_ * 0.94], [np.mean(sd)], yerr=[np.std(sd, ddof=1)], color=C_CMP, fmt="s", ms=5, mfc="white",
                   capsize=4, lw=1.4, label="Dimuon, wd 0.05 (3 seeds)" if h == "5k" else None)
    a.set_xscale("log", base=2)
    a.set_xlabel("learning rate (hidden matrices)")
    a.set_title("%s steps" % h, fontsize=11)
    a.grid(True)
ax[0].set_ylabel("final validation loss")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=9, loc="lower center", ncol=3)
ax[1].text(0.02, 0.97, "open markers: mean ± std over 3 seeds", transform=ax[1].transAxes, fontsize=8.5, va="top")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(ROOT, "dimuon_sweeps.png"), facecolor=C_BG)
print("wrote dimuon_sweeps.png")
