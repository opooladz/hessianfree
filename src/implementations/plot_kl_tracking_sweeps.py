"""Sweep figure for the PSGD vs coupled KL-Shampoo / SpikeFlat-KL comparison (60M, 5k steps, shared schedule).

Reads assets/images/kl_tracking_sweeps.json:
  {"lr":   {"psgd": {lr: val}, "ckls": {lr: val}, "sfkl": {lr: val}},
   "prec": {"psgd": {lr_p: val}, "ckls": {cov_beta: val}, "sfkl": {cov_beta: val}},
   "seeds": {"psgd": [..], "ckls": [..], "sfkl": [..]}}
Writes assets/images/kl_tracking_sweeps.png.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_BG, C_TEXT, C_PSGD, C_CMP = "#e8e4df", "#12151a", "#7a3535", "#4c5159"
C_CMP2 = "#9a958e"
plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG, "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT, "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9",
    "grid.alpha": 0.5, "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.solid_capstyle": "round",
})
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "images")
D = json.load(open(os.path.join(ROOT, "kl_tracking_sweeps.json")))
STY = {"psgd": (C_PSGD, "o", "PSGD Kron (Q0.5EQ1.5 + eigen clip)"),
       "ckls": (C_CMP, "s", "coupled KL-Shampoo (dense)"),
       "sfkl": (C_CMP2, "^", "SpikeFlat-KL")}


def series(d):
    xs = sorted(float(k) for k in d)
    return np.array(xs), np.array([d[[k for k in d if float(k) == x][0]] for x in xs])


fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), dpi=180)
for m, (c, mk, lab) in STY.items():
    x, y = series(D["lr"][m])
    ax[0].plot(x, y, color=c, marker=mk, lw=2.2, label=lab, solid_capstyle="round")
    sd = D["seeds"].get(m)
    if sd:
        xs = D["seeds_lr"][m] * 1.06   # three-seed mean +- std, offset right of the seed-0 point it belongs to
        ax[0].errorbar([xs], [np.mean(sd)], yerr=[np.std(sd, ddof=1)], color=c, fmt="D", ms=4, mfc=C_BG, capsize=4, lw=1.4)
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("learning rate (hidden matrices)")
ax[0].set_ylabel("final validation loss (5k steps)")
ax[0].set_title("learning rate", fontsize=11)
ax[0].legend(fontsize=9)
lo = min(min(v.values()) for g in ("lr", "prec") for v in D[g].values() if v)
top = lo + 0.040
for m, (c, mk, lab) in STY.items():   # points above the y-range: label at the top edge
    for k, v in D["lr"][m].items():
        if v > top:
            ax[0].annotate("%.3f" % v, (float(k), top), xytext=(4, -12), textcoords="offset points", color=c, fontsize=8.5)
ax[0].text(0.02, 0.02, "lines: seed 0; open diamonds: 3-seed mean ± std", transform=ax[0].transAxes, fontsize=8.5)

# one axis for both preconditioner knobs: update rate relative to each method's default
# (KL methods: covariance EMA rate 1-cov_beta over 0.05; PSGD: lr_p over 0.5); right = adapts faster
for m in ("psgd", "ckls", "sfkl"):
    c, mk, lab = STY[m]
    x, y = series(D["prec"][m])
    r = x / 0.5 if m == "psgd" else (1 - x) / 0.05
    o = np.argsort(r)
    ax[1].plot(r[o], y[o], color=c, marker=mk, lw=2.2, solid_capstyle="round",
               label="PSGD: lr_p (default 0.5)" if m == "psgd" else lab + ": 1-cov_beta (default 0.05)")
ax[1].axvline(1.0, color="#d4cfc9", lw=1.2, zorder=0)
ax[1].set_xscale("log")
ax[1].set_xlabel("preconditioner update rate / default   (right = adapts faster)")
ax[1].set_title("preconditioner rate (PSGD at lr 0.004, KL methods at 0.008)", fontsize=11)
ax[1].legend(fontsize=8.5)

lo = min(min(v.values()) for g in ("lr", "prec") for v in D[g].values())
for a_ in ax:
    a_.grid(True)
    a_.set_ylim(lo - 0.004, lo + 0.040)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "kl_tracking_sweeps.png"), facecolor=C_BG)
print("wrote kl_tracking_sweeps.png")
