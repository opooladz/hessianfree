"""State-versus-loss figure for the KL-tracking post (§6): optimizer state per hidden-matrix parameter against
final validation loss (three-seed mean +- std), PSGD groups against the two KL methods.
Reads assets/images/kl_memory_frontier.json, writes assets/images/kl_memory_frontier.png."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

C_BG, C_TEXT, C_PSGD, C_CMP = "#e8e4df", "#12151a", "#7a3535", "#4c5159"
plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG, "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT, "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9",
    "grid.alpha": 0.5, "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "images")
P = json.load(open(os.path.join(ROOT, "kl_memory_frontier.json")))["points"]

fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=180)
for meth, c, mk, lab in (("psgd", C_PSGD, "o", "PSGD"), ("kl", C_CMP, "s", "KL-Shampoo family")):
    pts = sorted([p for p in P if p["method"] == meth], key=lambda p: p["state"])
    x = np.array([p["state"] for p in pts])
    y = np.array([np.mean(p["seeds"]) for p in pts])
    e = np.array([np.std(p["seeds"], ddof=1) for p in pts])
    ax.plot(x, y, color=c, lw=1.6, alpha=0.6, ls="-" if meth == "psgd" else ":")
    ax.errorbar(x, y, yerr=e, color=c, fmt=mk, ms=7, capsize=4, lw=1.4, label=lab)
    for p, xi, yi in zip(pts, x, y):
        off = {"PSGD max_skew=1, clip on squares": (14, 46), "PSGD dense ⊗ LRA": (10, 22)}
        ox, dy = off.get(p["label"], (8, -14 if meth == "kl" else 9))
        ax.annotate("%s\n%.4f" % (p["label"], yi), (xi, yi), xytext=(ox, dy),
                    textcoords="offset points", ha="right" if ox < 0 else "left", color=c, fontsize=8.5, va="center",
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.7, relpos=(0, 0.2), shrinkA=2, shrinkB=6) if "squares" in p["label"] else None)
ax.set_xscale("log")
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks([1.85, 2.31, 2.70, 4, 6.85])
ax.set_xticklabels(["1.85", "2.31", "2.70", "4", "6.85"])
ax.set_xlim(1.6, 11)
ax.set_xlabel("optimizer state per hidden-matrix parameter (floats, log scale)")
ax.set_ylabel("final validation loss (3-seed mean ± std)")
ax.grid(True, which="major")
ax.legend(loc="upper right", fontsize=9)
ax.set_title("60M, 5k steps: less state and lower loss for PSGD", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "kl_memory_frontier.png"), facecolor=C_BG)
print("wrote kl_memory_frontier.png")
