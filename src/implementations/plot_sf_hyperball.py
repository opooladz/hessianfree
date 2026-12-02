"""Figures and table for the Schedule-Free-on-the-hyperball post.
Reads assets/images/sf_hyperball_runs.json; writes sf_hyperball_curves.png, sf_hyperball_lr.png,
sf_hyperball_angle.png; prints the 3-seed table (seeds 1-3 at each arm's seed-0-selected lr)."""
import json, os, sys
from collections import defaultdict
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
D = json.load(open(os.path.join(ROOT, "sf_hyperball_runs.json")))
STYLE = {   # variant (arm + hyper other than lr_rest): (label, colour, linestyle).  PSGD family red, Adam/Muon family grey.
    "sfk_xyz_chord_lr_p0.3_mom0.9_mom_rest0_schedwsd0.25": ("Stacked: SF-PSGD + momentum + WSD, x y z on sphere", "#4a1c1c", "-"),
    "psgd_ball": ("PSGD + cosine, rows on sphere", C_PSGD, "-"),
    "sfk_xyz_slerp_exp_lr_p0.3": ("SF-PSGD, x y z geodesic on sphere", "#a85a5a", "-"),
    "sfk_xyz_chord_lr_p0.3": ("SF-PSGD, z y on sphere, x = chordal mean", "#c98f8f", "--"),
    "sfk": ("SF-PSGD, unconstrained", "#5e2424", ":"),
    "psgd_tau3": ("PSGD + cosine, unconstrained (clip tau 3)", "#5e2424", "-."),
    "psgd_tau1e9": ("PSGD + cosine, unconstrained (no clip)", "#c98f8f", ":"),
    "sf_xyz": ("SF, x y z on sphere (nlerp)", "#6b7078", "-"),
    "sf_xyz_slerp": ("SF, x y z on sphere (slerp)", "#6b7078", "--"),
    "sf_xyz_slerp_exp": ("SF, x y z geodesic on sphere", "#2f3238", "-"),
    "sf_xyz_chord": ("SF, z y on sphere, x = chordal mean", C_CMP, "-."),
    "sf_xyz_chord_exp": ("SF, chordal mean, tangent grad + exp-map z", "#2f3238", (0, (5, 1, 1, 1))),
    "sf_wz": ("SF, x z on sphere, y chord", "#a3a7ad", ":"),
    "sf": ("SF AdamW, unconstrained", "#a3a7ad", "-"),
    "adamw_ball": ("AdamW + cosine, rows on sphere", "#8a8f96", "--"),
    "adamw": ("AdamW + cosine", "#8a8f96", "-"),
    "muon": ("Muon + cosine", C_CMP, ":"),
}
SEL = json.loads(sys.argv[1]) if len(sys.argv) > 1 else None   # optional {variant: lr} override


def variant(r):
    return r["arm"] + "".join("_%s%s" % kv for kv in sorted(r["hyper"].items()) if kv[0] != "lr_rest")


runs = defaultdict(list)
for r in D["runs"]:
    runs[(variant(r), r["lr"], r["seed"])].append(r)


def final(r):
    return r["log"][-1]["val"]


# lr selection on seed 0
best = {}
for arm in STYLE:
    s0 = {k[1]: final(v[0]) for k, v in runs.items() if k[0] == arm and k[2] == 0}
    if s0:
        best[arm] = min(s0, key=s0.get) if not (SEL and arm in SEL) else SEL[arm]

# table
rows = []
for arm, lr in best.items():
    f = [final(runs[(arm, lr, s)][0]) for s in (1, 2, 3) if (arm, lr, s) in runs]
    if len(f) == 3:
        rows.append((np.mean(f), np.std(f, ddof=1), arm, lr, f))
rows.sort()
print("| optimizer | lr | final val (seeds 1-3) | mean ± std |")
print("|---|---|---|---|")
for m, s, arm, lr, f in rows:
    print("| %s | %g | %s | %.4f ± %.4f |" % (STYLE[arm][0], lr, ", ".join("%.4f" % v for v in f), m, s))

# curves (the main comparisons only)
CURVES = ("sfk_xyz_chord_lr_p0.3_mom0.9_mom_rest0_schedwsd0.25", "psgd_ball", "sfk_xyz_slerp_exp_lr_p0.3", "sfk_xyz_chord_lr_p0.3", "adamw_ball", "sf_xyz_chord",
          "sf_xyz_slerp_exp", "muon", "sf")
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=180)
for m, s, arm, lr, f in rows:
    if arm not in CURVES:
        continue
    L = [runs[(arm, lr, sd)][0]["log"] for sd in (1, 2, 3)]
    st = np.array([e["step"] for e in L[0]])
    V = np.array([[e["val"] for e in l] for l in L])
    lab, col, ls = STYLE[arm]
    ax.plot(st, V.mean(0), color=col, ls=ls, lw=1.6, label="%s (%.4f)" % (lab, m))
    ax.fill_between(st, V.mean(0) - V.std(0, ddof=1), V.mean(0) + V.std(0, ddof=1), color=col, alpha=0.12, lw=0)
ax.set_ylim(1.56, 1.9)
ax.set_xlabel("step")
ax.set_ylabel("validation loss (3-seed mean; SF arms evaluated at x)")
ax.grid(True)
ax.legend(fontsize=8, loc="upper right")
ax.set_title("char-GPT, 2500 steps", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "sf_hyperball_curves.png"), facecolor=C_BG)

# lr sweeps (seed 0): Adam/Muon family left, PSGD family right
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), dpi=180, sharey=True)
for arm, (lab, col, ls) in STYLE.items():
    pts = sorted((k[1], final(v[0])) for k, v in runs.items() if k[0] == arm and k[2] == 0)
    if pts:
        ax = axs[1] if arm.startswith(("psgd", "sfk")) else axs[0]
        x, y = zip(*pts)
        ax.plot(x, np.minimum(y, 1.9), color=col, ls=ls, marker="o", ms=4, lw=1.4, label=lab)
for ax, t in zip(axs, ("AdamW / Muon base", "PSGD base")):
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("learning rate (hidden matrices)")
    ax.grid(True)
    ax.legend(fontsize=7)
    ax.set_title(t, fontsize=10)
axs[0].set_ylabel("final validation loss, seed 0 (clipped at 1.9)")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "sf_hyperball_lr.png"), facecolor=C_BG)

# x-z angle and chordal norm
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), dpi=180)
for arm in ("sf_wz", "sf_xyz", "sf_xyz_slerp", "sf_xyz_chord"):  # noqa
    if arm not in best or (arm, best[arm], 1) not in runs:
        continue
    lab, col, ls = STYLE[arm]
    L = [runs[(arm, best[arm], sd)][0]["log"] for sd in (1, 2, 3)]
    st = [e["step"] for e in L[0]]
    A = np.array([[e.get("angle_xz", np.nan) for e in l] for l in L]).mean(0)
    axs[0].plot(st, A, color=col, ls=ls, lw=1.5, label=lab)
    if arm == "sf_xyz_chord":
        Cn = np.array([[e.get("chord_norm") or np.nan for e in l] for l in L]).mean(0)
        axs[1].plot(st, 1 / Cn, color=C_PSGD, lw=1.6, label="nlerp vs chordal mean: 1/‖a‖")
    if arm == "sf_xyz_slerp":
        axs[1].plot(st, A / np.sin(A), color=C_CMP, lw=1.6, ls="--", label="slerp vs nlerp: θ/sin θ")
axs[0].set_xlabel("step"); axs[0].set_ylabel("mean row angle between x and z (rad)")
axs[0].legend(fontsize=7.5); axs[0].grid(True)
axs[1].set_xlabel("step"); axs[1].set_ylabel("per-step weight on the new z, ratio"); axs[1].axhline(1, color="#d4cfc9", lw=1)
axs[1].legend(fontsize=7.5); axs[1].grid(True)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "sf_hyperball_angle.png"), facecolor=C_BG)
print("best lr (seed 0):", best)
