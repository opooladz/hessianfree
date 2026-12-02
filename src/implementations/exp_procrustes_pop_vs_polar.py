#!/usr/bin/env python3
"""Population whitening against the per-sample polar factor during real Muon
training (posts/procrustes-preconditioning.qmd §10 item 1, posts/muon-is-psgd.qmd).

Question.  The point-mass corner of one-sided whitening applied to a gradient
G (m ≤ n) is √n (GGᵀ)^{-1/2} G = √n polar(G).  Dynamic PSGD instead targets the
population whitener P_pop = √n (E[GGᵀ])^{-1/2}.  How close is P_pop G_t to
polar(G_t) along an actual Muon trajectory, per layer, as a function of the
EMA horizon used to estimate E[GGᵀ] and of the batch size?

Harness.  The RMNP post's character-level GPT (exp_rmnp_lm.py, imported, not
modified): tiny-shakespeare, d = 128, 2 layers, 4 heads, block 128, 8 matrix
parameters per model (qkv 384×128, proj 128×128, fc1 512×128, fc2 128×512 per
layer).  Muon (5-step quintic Newton–Schulz of an EMA momentum, β = 0.95) on
the matrices at lr 0.02, AdamW 3e-3 on the rest, warm-up 100 + cosine to zero.
2500 steps (the RMNP benchmark's budget), batch sizes {8, 32, 128}, 3 seeds
each.  This is a small char-GPT, not a nanoGPT-scale run.  PPV_STEPS overrides
the step count (an earlier 1000-step pass gave the same picture); PPV_POOL runs
(batch, seed) pairs in parallel processes.

Measurement.  Every 10 steps, for each matrix parameter, with G_t the raw
minibatch gradient oriented short side first (m ≤ n):
  S_β = bias-corrected EMA of G Gᵀ over the previous steps (excluding G_t, so it
        is a predictive population estimate; the variant including G_t is also
        recorded), β ∈ {0.9, 0.99, 0.999};
  P_pop = (S_β + 1e-8·tr(S_β)/m · I)^{-1/2};
  cos_β = ⟨P_pop G_t, polar(G_t)⟩_F / (‖P_pop G_t‖_F ‖polar(G_t)‖_F)
  (scale-free, so the √n gauge drops out), and the reference
  cos_raw = cos(G_t, polar(G_t)), i.e. no preconditioner.
EMA statistics are computed in float64 on CPU from the gradients of the live
Muon run (the measurement does not affect training).  Summary per (batch, β):
mean over steps 200..STEPS of cos, per layer and averaged over layers, then mean
± sample std (ddof = 1) over the 3 seeds.

Writes assets/images/procrustes_pop_vs_polar.json and .png.
Run: python3.13 exp_procrustes_pop_vs_polar.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_rmnp_lm as R  # noqa: E402

torch.set_num_threads(int(os.environ.get("PPV_THREADS", "2")))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
C_BG, C_TEXT, C_PSGD, C_CMP, C_ACC = "#e8e4df", "#12151a", "#7a3535", "#4c5159", "#8a6f4d"

STEPS = int(os.environ.get("PPV_STEPS", "2500"))
LOG_EVERY = 10
SUMMARY_FROM = 200
LR = 0.02
BETAS_EMA = [0.9, 0.99, 0.999]
BATCHES = [8, 32, 128]
SEEDS = [0, 1, 2]


def inv_sqrt(S: np.ndarray) -> np.ndarray:
    m = S.shape[0]
    w, Q = np.linalg.eigh(S + 1e-8 * np.trace(S) / m * np.eye(m))
    return (Q * np.maximum(w, 1e-300) ** -0.5) @ Q.T


def polar(G: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt


def cos(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B)))


def sched(t: int) -> float:
    w = min(1.0, (t + 1) / R.WARMUP)
    return w * 0.5 * (1 + np.cos(np.pi * t / STEPS))


def run(batch: int, seed: int) -> dict:
    R.BATCH = batch                                  # get_batch reads the module global
    model = R.make_model(1234 + seed)
    mats, rest = model.split_params()
    names = []
    for i in range(R.NL):
        names += [f"L{i}.qkv", f"L{i}.proj", f"L{i}.fc1", f"L{i}.fc2"]
    adam = torch.optim.AdamW(rest, lr=R.LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
    bufs = [torch.zeros_like(p) for p in mats]
    g = torch.Generator().manual_seed(seed)
    S = {b: [None] * len(mats) for b in BETAS_EMA}
    nupd = 0
    log = {"step": [], "cos_raw": [], **{f"cos_{b}": [] for b in BETAS_EMA}, **{f"cos_incl_{b}": [] for b in BETAS_EMA}}
    for t in range(STEPS):
        s = sched(t)
        x, y = R.get_batch("train", g)
        loss = model(x, y)
        for p in model.parameters():
            p.grad = None
        loss.backward()
        Gs = []
        for p in mats:
            G = p.grad.detach().cpu().double().numpy()
            Gs.append(G if G.shape[0] <= G.shape[1] else G.T)
        if t % LOG_EVERY == 0 and nupd > 0:
            log["step"].append(t)
            log["cos_raw"].append([cos(G, polar(G)) for G in Gs])
            for b in BETAS_EMA:
                corr = 1 - b ** nupd
                row, row_incl = [], []
                for j, G in enumerate(Gs):
                    Pg = polar(G)
                    Sh = S[b][j] / corr
                    row.append(cos(inv_sqrt(Sh) @ G, Pg))
                    Si = (b * S[b][j] + (1 - b) * G @ G.T) / (1 - b ** (nupd + 1))
                    row_incl.append(cos(inv_sqrt(Si) @ G, Pg))
                log[f"cos_{b}"].append(row)
                log[f"cos_incl_{b}"].append(row_incl)
        for b in BETAS_EMA:
            for j, G in enumerate(Gs):
                GG = G @ G.T
                S[b][j] = (1 - b) * GG if S[b][j] is None else b * S[b][j] + (1 - b) * GG
        nupd += 1
        with torch.no_grad():
            for p, buf in zip(mats, bufs):
                buf.mul_(R.BETA).add_(p.grad, alpha=1 - R.BETA)
                p.sub_(LR * s * R.ns5(buf))
        for grp in adam.param_groups:
            grp["lr"] = R.LR_ADAMW * s
        adam.step()
    return {"names": names, "log": log, "val_loss": R.val_loss(model)}


def summarize(rec: dict) -> dict:
    steps = np.array(rec["log"]["step"])
    sel = steps >= SUMMARY_FROM
    out = {}
    for k in ["cos_raw"] + [f"cos_{b}" for b in BETAS_EMA] + [f"cos_incl_{b}" for b in BETAS_EMA]:
        arr = np.array(rec["log"][k])[sel]                # steps × layers
        out[k] = {"per_layer": arr.mean(axis=0).tolist(), "mean": float(arr.mean())}
    return out


def main() -> None:
    results = {}
    t0 = time.time()
    pairs = [(b, s) for b in BATCHES for s in SEEDS]
    pool_n = int(os.environ.get("PPV_POOL", "1"))
    if pool_n > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(pool_n) as pool:
            recs = pool.starmap(run, pairs, chunksize=1)
    else:
        recs = [run(b, s) for b, s in pairs]
    for (batch, seed), rec in zip(pairs, recs):
            rec["summary"] = summarize(rec)
            results[f"b{batch}_s{seed}"] = rec
            sm = rec["summary"]
            print(f"[{time.time()-t0:6.0f}s] batch {batch} seed {seed}: val {rec['val_loss']:.3f}  raw {sm['cos_raw']['mean']:.3f}  "
                  + "  ".join(f"β{b}: {sm[f'cos_{b}']['mean']:.3f}" for b in BETAS_EMA), flush=True)
    table = {}
    for batch in BATCHES:
        recs = [results[f"b{batch}_s{s}"]["summary"] for s in SEEDS]
        row = {}
        for k in recs[0]:
            vals = [r[k]["mean"] for r in recs]
            pl = np.array([r[k]["per_layer"] for r in recs])
            row[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
                      "per_layer_mean": pl.mean(axis=0).tolist(), "per_layer_min": float(pl.mean(axis=0).min()),
                      "per_layer_max": float(pl.mean(axis=0).max())}
        row["val_loss"] = [results[f"b{batch}_s{s}"]["val_loss"] for s in SEEDS]
        table[str(batch)] = row
    out = {"protocol": {"harness": "exp_rmnp_lm.py char-GPT (d=128, 2 layers, block 128), imported unchanged",
                        "optimizer": "Muon NS5 on EMA momentum beta 0.95, lr 0.02, AdamW 3e-3 on the rest, warm-up 100 + cosine",
                        "steps": STEPS, "log_every": LOG_EVERY, "summary_from_step": SUMMARY_FROM, "batches": BATCHES,
                        "seeds": SEEDS, "ema_betas": BETAS_EMA, "ridge": "1e-8 tr(S)/m",
                        "cos": "cos_F(P_pop G_t, polar(G_t)), P_pop from bias-corrected EMA of G G^T over previous steps (cos_incl_: including G_t)",
                        "layers": results[f"b{BATCHES[0]}_s0"]["names"]},
           "table": table,
           "runs": {k: {"val_loss": v["val_loss"], "summary": v["summary"], "log": v["log"]} for k, v in results.items()}}
    json.dump(out, open(os.path.join(OUT, "procrustes_pop_vs_polar.json"), "w"))
    plot(out)
    for batch in BATCHES:
        r = table[str(batch)]
        print(batch, " ".join(f"{k}={r[k]['mean']:.3f}±{r[k]['std']:.3f} [{r[k]['per_layer_min']:.3f},{r[k]['per_layer_max']:.3f}]"
                              for k in r if k != "val_loss"))


def plot(out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG, "text.color": C_TEXT,
                         "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT, "axes.edgecolor": "#d4cfc9",
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "sans-serif", "font.size": 12.5,
                         "savefig.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    ax = axes[0]
    batches = out["protocol"]["batches"]
    shades = {"0.9": "#c0736f", "0.99": C_PSGD, "0.999": "#3a1a1a"}
    for b in out["protocol"]["ema_betas"]:
        m = [out["table"][str(B)][f"cos_{b}"]["mean"] for B in batches]
        e = [out["table"][str(B)][f"cos_{b}"]["std"] for B in batches]
        ax.errorbar(batches, m, yerr=e, marker="o", color=shades[str(b)], capsize=3, label=f"P_pop G_t, EMA β = {b}")
    m = [out["table"][str(B)]["cos_raw"]["mean"] for B in batches]
    ax.plot(batches, m, "s--", color=C_CMP, label="G_t itself (no preconditioner)")
    ax.axhline(1.0, color=C_TEXT, lw=0.8, ls=":", alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches, [str(B) for B in batches])
    ax.set_xlabel("batch size\n(sequences of 128 characters)")
    ax.set_ylabel("cos(· , polar(G_t)),\nmean over layers, steps ≥ 200")
    ax.set_title("population whitening vs\nper-sample polar factor", fontsize=12.5)
    ax.legend(frameon=False, fontsize=11.5)
    ax = axes[1]
    rec = out["runs"]["b32_s0"]
    st = rec["log"]["step"]
    for b in out["protocol"]["ema_betas"]:
        ax.plot(st, np.mean(np.array(rec["log"][f"cos_{b}"]), axis=1), color=shades[str(b)], lw=1.5, label=f"EMA β = {b}")
    ax.plot(st, np.mean(np.array(rec["log"]["cos_raw"]), axis=1), color=C_CMP, lw=1.2, ls="--", label="no preconditioner")
    ax.set_xlabel("step")
    ax.set_ylabel("cos, mean over the 8 matrices")
    ax.set_title("along one run\n(batch 32, seed 0)", fontsize=12.5)
    ax.legend(frameon=False, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "procrustes_pop_vs_polar.png"))
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot(json.load(open(os.path.join(OUT, "procrustes_pop_vs_polar.json"))))
    else:
        main()
