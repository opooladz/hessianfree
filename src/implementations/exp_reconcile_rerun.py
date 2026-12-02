#!/usr/bin/env python3
"""Preregistered corrected rerun for "Two Criteria, One Preconditioner" (§4).

Uses the corrected harness exp_reconcile_lm.run_recon (secant stores the
applied displacement new_p - old_p). Every run is cached in
assets/images/reconcile_lm_rerun.json (resumable); the post's tables and the
figure are regenerated from that file (mode `figures`).

Protocol (written into the post before any run):
  arms        white, blend (w = 0.5, untuned), pcgrad, subspace (r = 8)
  model/data  char-GPT of exp_rmnp_lm (2 layers, d 128, block 128), 2500
              steps, warmup 100 + cosine, AdamW 3e-3 on non-matrix params
  Q1 select   seed 0, batch 32, lr grid LR_GRID for every arm; if the best
              lr is on a grid edge the grid is extended by one ladder step
              on that side until interior (same rule for every arm)
     report   seeds 1..5 at each arm's selected lr; paired differences
              vs white per seed, mean and 95% t-interval
  Q2 null     every reconciler run logs observed column-conflict fraction,
              a sign-flip null and a within-support permutation null on the
              same E_fd (norms and triangular support preserved)
  Q3 batch    white and pcgrad, batch in {8, 16, 64, 128} (32 from Q1),
              seeds 1..3, lr fixed at each arm's batch-32 selection, 2500
              steps at every batch size
  Q4 replay   pcgrad with same-batch replay pairs, batch 32, seeds 1..3,
              pcgrad's selected lr
Device: CPU (RMNP_DEV=cpu), 2 threads per run, PROCS parallel runs.
"""
import json
import os
import sys
import time

os.environ.setdefault("RMNP_DEV", "cpu")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
STORE = os.environ.get("RECON_STORE", os.path.join(OUT, "reconcile_lm_rerun.json"))

ARMS = ["white", "blend", "pcgrad", "subspace"]
LR_GRID = [0.005, 0.01, 0.02, 0.05, 0.1]
LADDER = [0.00125, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
SELECT_SEED = 0
REPORT_SEEDS = [1, 2, 3, 4, 5]
BATCH0 = 32
Q3_BATCHES = [8, 128]   # amended from [8, 16, 64, 128] before Q3 ran (wall-clock)
Q3_SEEDS = [1, 2, 3]
Q3_ARMS = ["white", "pcgrad"]
Q4_SEEDS = [1, 2, 3]
POSTHOC_PLR = [0.3, 0.1]
PROCS = int(os.environ.get("RECON_PROCS", 6))


def key(arm, lr, seed, batch, pairs):
    return f"{arm}|{lr:g}|{seed}|{batch}|{pairs}"


def load():
    if os.path.exists(STORE):
        with open(STORE) as f:
            return json.load(f)
    return {"protocol": __doc__, "runs": {}}


def save(store):
    tmp = STORE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(store, f, indent=1)
    os.replace(tmp, STORE)


def worker(job):
    import exp_reconcile_lm as R
    arm, lr, seed, batch, pairs = job
    name = arm
    R.PRECOND_LR = 1.0                  # pool workers are reused: reset
    if "@plr" in arm:                   # post-hoc diagnostic: preconditioner lr
        name, plr = arm.split("@plr")
        R.PRECOND_LR = float(plr)
    diag = {}
    t0 = time.time()
    curve, conf = R.run_recon(name, lr, seed, batch=batch, pairs=pairs,
                              diag=diag)
    return job, {"arm": arm, "lr": lr, "seed": seed, "batch": batch,
                 "pairs": pairs, "final": curve[-1][1], "curve": curve,
                 "conflict": conf, "diag": diag if name != "white" else None,
                 "wall_s": time.time() - t0,
                 "device": os.environ["RMNP_DEV"]}


def run_jobs(jobs, store):
    jobs = [j for j in jobs if key(*j) not in store["runs"]]
    if not jobs:
        return
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    print(f"launching {len(jobs)} runs on {PROCS} procs", flush=True)
    with ctx.Pool(PROCS) as pool:
        for job, rec in pool.imap_unordered(worker, jobs):
            store["runs"][key(*job)] = rec
            save(store)
            print(f"done {key(*job)} final={rec['final']:.4f} "
                  f"({rec['wall_s']:.0f}s)", flush=True)


def finals(store, arm, seeds, batch=BATCH0, pairs="xbatch", lr=None):
    out = {}
    for r in store["runs"].values():
        if (r["arm"] == arm and r["batch"] == batch and r["pairs"] == pairs
                and r["seed"] in seeds and (lr is None or r["lr"] == lr)):
            out[(r["lr"], r["seed"])] = r["final"]
    return out


def select_lr(store, arm):
    f = finals(store, arm, [SELECT_SEED])
    by_lr = {lr: v for (lr, _), v in f.items()}
    lrs = sorted(by_lr)
    best = min(lrs, key=lambda l: by_lr[l] if np.isfinite(by_lr[l]) else 1e9)
    return best, lrs, by_lr


def stage_select(store):
    jobs = [(a, lr, SELECT_SEED, BATCH0, "xbatch") for a in ARMS for lr in LR_GRID]
    run_jobs(jobs, store)
    for _ in range(4):                  # edge-extension rule
        jobs = []
        for a in ARMS:
            best, lrs, _ = select_lr(store, a)
            i = LADDER.index(best)
            if best == lrs[0] and i > 0:
                jobs.append((a, LADDER[i - 1], SELECT_SEED, BATCH0, "xbatch"))
            if best == lrs[-1] and i < len(LADDER) - 1:
                jobs.append((a, LADDER[i + 1], SELECT_SEED, BATCH0, "xbatch"))
        if not jobs:
            break
        run_jobs(jobs, store)
    sel = {a: select_lr(store, a)[0] for a in ARMS}
    store["selected_lr"] = sel
    save(store)
    print("SELECTED", sel, flush=True)
    return sel


def stage_rest(store, sel):
    jobs = [(a, sel[a], s, BATCH0, "xbatch") for a in ARMS for s in REPORT_SEEDS]
    jobs += [(a, sel[a], s, b, "xbatch") for b in Q3_BATCHES
             for a in Q3_ARMS for s in Q3_SEEDS]
    jobs += [("pcgrad", sel["pcgrad"], s, BATCH0, "replay") for s in Q4_SEEDS]
    # post-hoc (not preregistered) undertuning check on blend: smaller
    # preconditioner step, seed 0 only, lr 0.01/0.02
    jobs += [(f"blend@plr{p:g}", lr, SELECT_SEED, BATCH0, "xbatch")
             for p in POSTHOC_PLR for lr in (0.01, 0.02)]
    # longest (largest batch, replay) first for better packing
    jobs.sort(key=lambda j: -(j[3] * (2 if j[4] == "replay" else 1)))
    run_jobs(jobs, store)


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def ci(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = T975[len(x) - 1] * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def late_mean(lst, frac=0.5):
    v = [x for x in lst if x is not None]
    return float(np.mean(v[int(len(v) * (1 - frac)):]))


def run_of(store, arm, lr, seed, batch=BATCH0, pairs="xbatch"):
    return store["runs"][key(arm, lr, seed, batch, pairs)]


def summarize(store):
    sel = store["selected_lr"]
    S = {"selected_lr": sel, "q1": {}, "q2": {}, "q3": {}, "q4": {}}
    # Q1 selection table + report
    for a in ARMS:
        _, lrs, by_lr = select_lr(store, a)
        S["q1"].setdefault("select", {})[a] = {f"{l:g}": by_lr[l] for l in lrs}
        S["q1"].setdefault("report", {})[a] = [
            run_of(store, a, sel[a], s)["final"] for s in REPORT_SEEDS]
    w = np.array(S["q1"]["report"]["white"])
    for a in ARMS[1:]:
        d = np.array(S["q1"]["report"][a]) - w
        m, lo, hi = ci(d)
        S["q1"].setdefault("paired_vs_white", {})[a] = {
            "per_seed": d.tolist(), "mean": m, "ci95": [lo, hi]}
    # Q2 conflict vs matched nulls (second half of training, per seed)
    for a in ARMS[1:]:
        rows = []
        for s in REPORT_SEEDS:
            dg = run_of(store, a, sel[a], s)["diag"]
            rows.append({k: late_mean(dg[k]) for k in
                         ("obs", "null_sign", "null_perm", "cos",
                          "obs_tracefree") if k in dg})
        exc = [r["obs"] - r["null_perm"] for r in rows]
        S["q2"][a] = {"per_seed": rows, "excess_over_perm_null": ci(exc)}
    # Q3 batch scaling
    for b in sorted(Q3_BATCHES + [BATCH0]):
        seeds = Q3_SEEDS
        fw = [run_of(store, "white", sel["white"], s, b)["final"] for s in seeds]
        fp = [run_of(store, "pcgrad", sel["pcgrad"], s, b)["final"] for s in seeds]
        dg = [run_of(store, "pcgrad", sel["pcgrad"], s, b)["diag"] for s in seeds]
        d = np.array(fp) - np.array(fw)
        S["q3"][str(b)] = {
            "white": fw, "pcgrad": fp, "paired": d.tolist(), "paired_ci": ci(d),
            "conflict": [late_mean(x["obs"]) for x in dg],
            "null_perm": [late_mean(x["null_perm"]) for x in dg],
            "cos": [late_mean(x["cos"]) for x in dg],
            "conflict_tracefree": [late_mean(x["obs_tracefree"]) for x in dg
                                   if "obs_tracefree" in x]}
    # Q4 replay vs cross-batch at batch 32
    xb = [run_of(store, "pcgrad", sel["pcgrad"], s) for s in Q4_SEEDS]
    rp = [run_of(store, "pcgrad", sel["pcgrad"], s, pairs="replay") for s in Q4_SEEDS]
    S["q4"] = {
        "seeds": Q4_SEEDS,
        "xbatch_final": [r["final"] for r in xb],
        "replay_final": [r["final"] for r in rp],
        "replay_minus_xbatch": ci([r["final"] - x["final"] for r, x in zip(rp, xb)]),
        "xbatch_conflict": [late_mean(r["diag"]["obs"]) for r in xb],
        "replay_conflict": [late_mean(r["diag"]["obs"]) for r in rp],
        "xbatch_cos": [late_mean(r["diag"]["cos"]) for r in xb],
        "replay_cos": [late_mean(r["diag"]["cos"]) for r in rp],
        "replay_null_perm": [late_mean(r["diag"]["null_perm"]) for r in rp],
        "replay_conflict_tracefree": [late_mean(r["diag"]["obs_tracefree"])
                                      for r in rp]}
    # post-hoc (not preregistered): preconditioner step size
    ph = {}
    for r in store["runs"].values():
        if "@plr" in r["arm"]:
            a, plr = r["arm"].split("@plr")
            ph.setdefault(f"plr{plr}", {}).setdefault(a, {})[
                f"lr{r['lr']:g}_seed{r['seed']}"] = r["final"]
    S["posthoc_precond_lr"] = ph
    W = ph.get("plr0.1", {}).get("white", {})
    for a in ARMS[1:]:
        A = ph.get("plr0.1", {}).get(a, {})
        d = []
        for s_ in Q3_SEEDS:
            ka = [k for k in A if k.endswith(f"seed{s_}")]
            kw = [k for k in W if k.endswith(f"seed{s_}")]
            if s_ and ka and kw:
                d.append(A[ka[0]] - W[kw[0]])
        if len(d) == len(Q3_SEEDS):
            S["posthoc_precond_lr"].setdefault("paired_plr0.1", {})[a] = {
                "per_seed": d, "ci95": ci(d)}
    return S


COL = {"white": "#4c5159", "blend": "#c29a9a", "pcgrad": "#7a3535",
       "subspace": "#a35f5f"}


def figures(store):
    import exp_rmnp_lm as base
    S = summarize(store)
    store["summary"] = S
    save(store)
    print(json.dumps(S, indent=1))
    plt = base.style()
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.0))
    ax = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
    for a in ARMS:
        sl = S["q1"]["select"][a]
        lrs = sorted(sl, key=float)
        ax[0].plot([float(l) for l in lrs], [sl[l] for l in lrs], "o-",
                   color=COL[a], lw=1.8, ms=4, label=a)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("matrix lr (hyperball relative step)")
    ax[0].set_ylabel("final val loss, seed 0")
    ax[0].set_title("Q1 selection: every optimum interior", fontsize=11)
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].grid(True, alpha=0.4)
    for i, a in enumerate(ARMS[1:]):
        p = S["q1"]["paired_vs_white"][a]
        ax[1].scatter([i] * len(p["per_seed"]), p["per_seed"], color=COL[a],
                      alpha=0.55, s=18)
        ax[1].errorbar([i + 0.18], [p["mean"]],
                       yerr=[[p["mean"] - p["ci95"][0]], [p["ci95"][1] - p["mean"]]],
                       fmt="s", color=COL[a], capsize=4, ms=6)
    ax[1].axhline(0, color="#4c5159", lw=1)
    ax[1].set_xticks(range(3), ARMS[1:])
    ax[1].set_ylabel("final val loss minus whitening (paired)")
    ax[1].set_title("Q1: seeds 1–5, mean and 95% CI", fontsize=11)
    ax[1].grid(True, alpha=0.4)
    bs = sorted(Q3_BATCHES + [BATCH0])
    conf = [np.mean(S["q3"][str(b)]["conflict"]) for b in bs]
    nul = [np.mean(S["q3"][str(b)]["null_perm"]) for b in bs]
    ax[2].plot(bs, conf, "o-", color=COL["pcgrad"], lw=1.8, label="observed (cross-batch)")
    ax[2].plot(bs, nul, "o--", color=COL["white"], lw=1.5, label="permutation null")
    ax[2].plot([BATCH0], [np.mean(S["q4"]["replay_conflict"])], "D",
               color=COL["pcgrad"], mfc="none", ms=8, label="observed (replay pairs)")
    tf = [np.mean(S["q3"][str(b)]["conflict_tracefree"]) for b in bs]
    ax[2].plot(bs, tf, "o:", color=COL["subspace"], lw=1.5,
               label="observed, trace-free parts")
    ax[2].plot([BATCH0], [np.mean(S["q4"]["replay_conflict_tracefree"])], "D",
               color=COL["subspace"], mfc="none", ms=8,
               label="trace-free, replay pairs")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks(bs, [str(b) for b in bs])
    ax[2].set_ylim(0, 1.05)
    ax[2].set_xlabel("batch size")
    ax[2].set_ylabel("column-conflict fraction (late training)")
    ax[2].set_title("Q2/Q4: pcgrad conflict vs matched null", fontsize=11)
    ax[2].legend(frameon=False, fontsize=9)
    ax[2].grid(True, alpha=0.4)
    for i, b in enumerate(bs):
        q = S["q3"][str(b)]
        ax[3].scatter([b] * len(q["paired"]), q["paired"], color=COL["pcgrad"],
                      alpha=0.5, s=18)
        m, lo, hi = q["paired_ci"]
        ax[3].errorbar([b * 1.12], [m], yerr=[[m - lo], [hi - m]], fmt="s",
                       color=COL["pcgrad"], capsize=4, ms=6)
    ax[3].axhline(0, color=COL["white"], lw=1)
    ax[3].set_xscale("log", base=2)
    ax[3].set_xticks(bs, [str(b) for b in bs])
    ax[3].set_xlabel("batch size (lr fixed at batch-32 choice)")
    ax[3].set_ylabel("pcgrad minus whitening, final val loss")
    ax[3].set_title("Q3: paired difference, seeds 1–3, 95% CI", fontsize=11)
    ax[3].grid(True, alpha=0.4)
    fig.tight_layout()
    path = os.path.join(OUT, "reconcile_lm_rerun.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    store = load()
    if mode == "posthoc_white":         # symmetric post-hoc check
        run_jobs([(f"white@plr{p:g}", 0.02, SELECT_SEED, BATCH0, "xbatch")
                  for p in POSTHOC_PLR], store)
        sys.exit()
    if mode == "posthoc_plr01":         # 3-seed confirmation at precond step 0.1
        sel = store.get("selected_lr") or {"white": 0.02, "blend": 0.01,
                                           "pcgrad": 0.02, "subspace": 0.01}
        run_jobs([(f"{a}@plr0.1", sel[a], s, BATCH0, "xbatch")
                  for s in Q3_SEEDS for a in ARMS], store)
        sys.exit()
    if mode == "merge":                 # merge a side store into the main one
        with open(sys.argv[2]) as f:
            store["runs"].update(json.load(f)["runs"])
        save(store)
        sys.exit()
    if mode == "figures":
        figures(store)
        sys.exit()
    if mode in ("select", "all"):
        sel = stage_select(store)
    else:
        sel = store["selected_lr"]
    if mode in ("rest", "all"):
        stage_rest(store, sel)
