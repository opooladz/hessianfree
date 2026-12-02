"""Final PRISM vs PSGD benchmark with per-size hyperparameters."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_prism_extended import (
    run_trial, C_PSGD, C_OTHER, C_BG, C_TEXT,
)

plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
    "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT,
    "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5,
    "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

# Per-size best hyperparameters from sweep
HYPERS = {
    (32, 16):   {"lr_psgd": 0.1, "betaL": 0.9},
    (64, 32):   {"lr_psgd": 0.1, "betaL": 0.7},
    (128, 64):  {"lr_psgd": 0.1, "betaL": 0.5},
    (256, 128): {"lr_psgd": 0.1, "betaL": 0.5},
}

sizes = [(32, 16), (64, 32), (128, 64), (256, 128)]
noise_scales = [0.25, 0.5, 1.0, 2.0]
gammas = [0.1, 0.3, 0.5, 1.0]
seeds = list(range(10))
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "assets" / "images"
FIG_PATH = OUT_DIR / "psgd_vs_prism_stationary_noise_best.png"
CSV_PATH = OUT_DIR / "psgd_vs_prism_stationary_noise_best.csv"
META_PATH = OUT_DIR / "psgd_vs_prism_stationary_noise_best_metadata.json"

all_results = []
for n, m in sizes:
    hp = HYPERS[(n, m)]
    print(f"\n{n}×{m}  (lr={hp['lr_psgd']}, betaL={hp['betaL']})")
    for ns in noise_scales:
        best_prism, best_gamma, best_psgd = 1e9, 0, 0
        for gamma in gammas:
            vals = np.array([run_trial(s, n, m, gamma, noise_scale=ns,
                                       **hp) for s in seeds])
            pm, pg = vals[:, 0].mean(), vals[:, 1].mean()
            if pm < best_prism:
                best_prism, best_gamma, best_psgd = pm, gamma, pg
        pct = 100 * (best_prism - best_psgd) / best_prism
        all_results.append({"size": f"{n}×{m}", "noise": ns,
                            "prism": best_prism, "psgd": best_psgd, "pct": pct})
        print(f"  noise={ns:.2f}  PRISM={best_prism:.4f}  PSGD={best_psgd:.4f}  Δ={pct:+.1f}%")

df = pd.DataFrame(all_results)
df.to_csv(CSV_PATH, index=False)

# Plot
fig, axes = plt.subplots(1, len(sizes), figsize=(4 * len(sizes), 4.5), sharey=True)
for ax, (n, m) in zip(axes, sizes):
    sub = df[df["size"] == f"{n}×{m}"]
    x = np.arange(len(noise_scales))
    w = 0.32
    ax.bar(x - w/2, sub["prism"].values, w, color=C_OTHER, alpha=0.75, label="PRISM", edgecolor="none")
    ax.bar(x + w/2, sub["psgd"].values, w, color=C_PSGD, alpha=0.85, label="PSGD Q⁰·⁵ℰQ¹·⁵", edgecolor="none")
    for i, row in enumerate(sub.itertuples()):
        ax.annotate(f"−{row.pct:.0f}%", xy=(x[i] + w/2, row.psgd),
            xytext=(0, 5), textcoords="offset points",
            ha="center", fontsize=8, color=C_PSGD, fontweight="bold")
    ax.set_title(f"{n}×{m}", fontweight="bold", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in noise_scales], fontsize=9)
    ax.set_xlabel("Noise scale")
    ax.grid(True, axis="y", alpha=0.3)
axes[0].set_ylabel("Mean error to oracle")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Stationary noise benchmark — PSGD vs PRISM", fontweight="bold", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(FIG_PATH, dpi=180, bbox_inches="tight")

META_PATH.write_text(
    json.dumps(
        {
            "sizes": [list(size) for size in sizes],
            "noise_scales": noise_scales,
            "gammas": gammas,
            "seeds": seeds,
            "psgd_hypers_by_size": {
                f"{n}x{m}": hypers for (n, m), hypers in HYPERS.items()
            },
            "csv": CSV_PATH.relative_to(ROOT).as_posix(),
            "figure": FIG_PATH.relative_to(ROOT).as_posix(),
        },
        indent=2,
    ),
    encoding="utf-8",
)

print(f"\nSaved {CSV_PATH}")
print(f"Saved {FIG_PATH}")
print(f"Saved {META_PATH}")
