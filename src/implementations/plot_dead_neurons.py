"""Figures for the dead-neuron post. Reads assets/images/dead_neurons_{runs,mechanism}.json (written by
exp_dead_neurons.py), writes assets/images/dead_neurons_{revival,mechanism,sweep}.png and prints the tables."""
import collections
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_BG, C_TEXT, C_PSGD, C_CMP = "#e8e4df", "#12151a", "#7a3535", "#4c5159"
plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG, "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT, "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9",
    "grid.alpha": 0.5, "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "images")
RUNS = json.load(open(os.path.join(ROOT, "dead_neurons_runs.json")))
MECH = json.load(open(os.path.join(ROOT, "dead_neurons_mechanism.json")))

ARMS = [  # arm, lr, label, colour, linestyle
    ("kron", 0.001, "PSGD diag(neurons) ⊗ dense", C_PSGD, "-"),
    ("kron_inf", 0.0015, "PSGD dense ⊗ dense", "#c0736f", "-"),
    ("adamw", 0.006, "AdamW", "#a89f91", "-"),
    ("muon", 0.03, "Muon (Newton–Schulz)", C_CMP, "-"),
    ("muon_svd", 0.03, "Muon (exact polar)", C_CMP, "--"),
    ("plus_scalar", 0.001, "PSGD scalar(neurons) ⊗ dense", "#3a1a1a", ":"),
]


def report(arm, lr, init, frac):
    return [r for r in RUNS if r["role"] == "report" and r["arm"] == arm and abs(r["lr"] - lr) < 1e-9
            and r["init"] == init and abs(r["frac"] - frac) < 1e-9]


def revived_curve(rs):
    steps = [e["step"] for e in rs[0]["log"]]
    y = np.array([[np.mean([l["revived"] for l in e["layers"]]) for e in r["log"]] for r in rs])
    return np.array(steps), y.mean(0)


# ---------------------------------------------------------------- figure 1: revival curves
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=170, sharey=True)
for ax, frac in zip(axs, (0.5, 0.875)):
    for arm, lr, lab, c, ls in ARMS:
        rs = report(arm, lr, "poor", frac)
        if not rs:
            continue
        x, y = revived_curve(rs)
        ax.plot(x, 100 * y, color=c, ls=ls, lw=1.9, label=lab)
    ax.set_title("%d%% of neurons start quiet (s = 0.01)" % round(100 * frac), fontsize=11)
    ax.set_xlabel("step")
    ax.set_xlim(0, 2500)
    ax.grid(True)
axs[0].set_ylabel("quiet neurons revived (%)")
axs[1].legend(loc="center right", fontsize=8.5)
fig.suptitle("ReLU² char-GPT: only a per-neuron factor brings quiet neurons back (3 seeds, both MLP layers)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "dead_neurons_revival.png"), facecolor=C_BG)

# ---------------------------------------------------------------- figure 2: mechanism
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), dpi=170)
for arm, c, lab in (("kron", C_PSGD, "diag(neurons) ⊗ dense"), ("kron_inf", "#c0736f", "dense ⊗ dense")):
    keys = [k for k in MECH if k.startswith(arm + "_s")]
    x = [r["step"] for r in MECH[keys[0]]]
    for ax, f in zip(axs, ("leak_over_own", "cos", "size_ratio")):
        Y = np.array([[r[f] for r in MECH[k]] for k in keys])
        ax.plot(x, Y.mean(0), color=c, lw=1.9, label=lab)
        ax.fill_between(x, Y.min(0), Y.max(0), color=c, alpha=0.18, lw=0)
axs[0].set_title("leaked / own: ‖P_qh M_h‖ / ‖P_qq M_q‖", fontsize=10)
axs[1].set_title("cos(quiet row's update, its own gradient)", fontsize=10)
axs[2].set_title("update size, quiet row / healthy row", fontsize=10)
axs[0].set_yscale("symlog", linthresh=0.1)
for ax in axs:
    ax.set_xlabel("step")
    ax.grid(True)
axs[0].legend(fontsize=9)
fig.suptitle("fc1 of layer 0, half the neurons quiet: the dense factor gives quiet rows a full-size step in the wrong direction",
             fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "dead_neurons_mechanism.png"), facecolor=C_BG)

# ---------------------------------------------------------------- figure 3: s sweep and damping floor
def t50(r, thr=0.5):
    ts = []
    for l in range(2):
        t = next((e["step"] for e in r["log"] if e["layers"][l]["revived"] >= thr), None)
        ts.append(t)
    return ts


fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), dpi=170)
ss = [r for r in RUNS if r["role"] == "s_sweep"]
for arm, c, lab in (("kron", C_PSGD, "PSGD diag(neurons) ⊗ dense"), ("kron_inf", "#c0736f", "PSGD dense ⊗ dense (same lr_precond)")):
    pts = sorted((r["s"], np.mean([t for t in t50(r) if t is not None]) if all(t is not None for t in t50(r)) else np.nan)
                 for r in ss if r["arm"] == arm)
    axs[0].plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, lw=1.8, label=lab)
for arm, lab in (("muon", "Muon"), ("plus_scalar", "scalar(neurons) ⊗ dense")):
    assert all(all(t is None for t in t50(r)) for r in ss if r["arm"] == arm)
axs[0].text(0.03, 0.92, "Muon and scalar(neurons) ⊗ dense: no revival at any s", transform=axs[0].transAxes,
            fontsize=8.5, color=C_CMP)
axs[0].set_xscale("log")
axs[0].set_xlabel("quiet scale s (fc1 row and fc2 column ×s)")
axs[0].set_ylabel("steps until 50% revived (mean of 2 layers)")
axs[0].set_ylim(0, 1000)
axs[0].legend(fontsize=8.5, loc="center right")
axs[0].grid(True)
dm = sorted(((r["hyper"]["damping"], np.mean([l["revived"] for l in r["log"][-1]["layers"]])) for r in RUNS
             if r["role"] == "damping" and r["arm"] == "kron"))
axs[1].plot([d for d, _ in dm], [100 * v for _, v in dm], "o-", color=C_PSGD, lw=1.8)
axs[1].set_xscale("log")
axs[1].set_xlabel("damping (absolute noise in the fit)")
axs[1].set_ylabel("quiet neurons revived at step 2500 (%)")
axs[1].set_title("s = 0.001: the damping floor", fontsize=10.5)
axs[1].grid(True)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "dead_neurons_sweep.png"), facecolor=C_BG)

# ---------------------------------------------------------------- tables
print("final val loss, 3 seeds (mean ± sd) and revived %")
for arm, lr, lab, _, _ in ARMS + [("kron_grow", 0.0015, "grow@100", None, None)]:
    row = []
    for init, frac in (("healthy", 0.5), ("poor", 0.5), ("poor", 0.875)):
        rs = report(arm, lr, init, frac)
        if arm == "kron_grow":
            rs = [r for r in rs if r["hyper"].get("grow") == 100.0]
        if not rs:
            row.append("–")
            continue
        v = [r["log"][-1]["val"] for r in rs]
        rv = np.mean([np.mean([l["revived"] for l in r["log"][-1]["layers"]]) for r in rs])
        row.append("%.4f ± %.4f (%d%%)" % (st.mean(v), st.stdev(v), round(100 * rv)))
    print(lab.ljust(34), " | ".join(row))
print("s sweep t50:", sorted((r["arm"], r["s"], t50(r)) for r in ss))
print("damping:", dm)
