#!/usr/bin/env python3
"""Compositional Muon (CM) versus independent per-factor Muon versus a carried
(online) Li-criterion fit of the partner target, on the char-GPT of
exp_rmnp_lm.py. Only the attention QK / OV legs vary.

Model, data, schedule, AdamW side group and seeds are those of
exp_rmnp_lm.py (2 layers, d = 128, 4 heads of width r = 32, 2500 steps).
The MLP matrices use Muon (NS5, lr 0.02, the lr selected for Muon in
exp_rmnp_lm.py) in every arm. Each attention head contributes four legs, all
written as a d x r factor A with partner B (M = A B^T):

  Q leg  A = W_Q,h^T  B = W_K,h^T      K leg  A = W_K,h^T  B = W_Q,h^T
  O leg  A = W_O,h    B = W_V,h^T      V leg  A = W_V,h^T  B = W_O,h

(torch's (out, in) weight layout; W_Q,h are the rows of the fused qkv weight
for head h, W_O,h the columns of proj). The signal Z of each leg is the same
slice of an EMA momentum buffer (beta = 0.95) on the fused weights, bias
corrected by 1/(1 - beta^t) (irrelevant to the two scale-free arms).

Arms (exact matrix functions in float64 on CPU, batched over the 32 legs):
  muon_factor  independent Muon per factor:      dA = polar(Z)
  cm_exact     CM half-split leg, exact roots:    dA = polar(Z C^-1) C^-1,
               C = (B^T B)^{1/2}; equivalently Z R* with R* H R* = S^-1
  li_online    carried Li-criterion fit of R toward R H R = S^-1 with
               H = Z^T Z, S = B^T B fresh each step: R = Q^T Q, one
               normalised EQ step per iteration
               Q <- Q - (lr_p / L)(Q H Q^T - Q^-T S^-1 Q^-1) Q,
               L = ||Q H Q^T||_2 + ||Q^-T S^-1 Q^-1||_2, warm-started at
               the exact corner at step 0; dA = Z R.

Measured: the realised product-step ratio ||dA B^T||_2 per leg (the
budget is the step lr, so CM's ideal value is exactly 1), median over legs,
every 50 steps.

Not implemented: the release's finite CANS inverse-root / PE-8 bfloat16
polar approximations (no local implementation exists), and its gauge
corrections. Output: assets/images/compositional_lm_runs.json.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_rmnp_lm as E  # noqa: E402

OUT = E.OUT
RUNS = os.environ.get("CM_RUNS", os.path.join(OUT, "compositional_lm_runs.json"))
LR_MLP = 0.02
SELECT_SEED, REPORT_SEEDS = 0, (1, 2, 3, 4, 5)
D, NH = E.D, E.NH
R = D // NH


def _polar(x):
    u, _, vh = torch.linalg.svd(x, full_matrices=False)
    return u @ vh


def _sym_fn(s, fn):
    w, q = torch.linalg.eigh((s + s.transpose(-1, -2)) / 2)
    return (q * fn(w.clamp_min(1e-300))[..., None, :]) @ q.transpose(-1, -2)


def legs_from(qkv, proj):
    """Stack the 4 * NH legs of one block as (A, B) of shape (L, d, r);
    qkv: (3D, D), proj: (D, D) tensors (weights or momenta)."""
    Wq, Wk, Wv = qkv[:D], qkv[D:2 * D], qkv[2 * D:]
    A, B = [], []
    for h in range(NH):
        sl = slice(h * R, (h + 1) * R)
        q_, k_, v_, o_ = Wq[sl].T, Wk[sl].T, Wv[sl].T, proj[:, sl]
        A += [q_, k_, o_, v_]
        B += [k_, q_, v_, o_]
    return torch.stack(A), torch.stack(B)


def scatter_update(dA, dqkv, dproj):
    """Inverse of legs_from for the A slots: write leg updates (L, d, r)
    into the fused-weight update tensors."""
    for h in range(NH):
        sl = slice(h * R, (h + 1) * R)
        dq, dk, do, dv = dA[4 * h:4 * h + 4]
        dqkv[:D][sl] = dq.T
        dqkv[D:2 * D][sl] = dk.T
        dqkv[2 * D:][sl] = dv.T
        dproj[:, sl] = do


def run(arm, lr, seed, hyper=None):
    hyper = dict(hyper or {})
    model = E.make_model(1234 + seed)
    mats, rest = model.split_params()          # per block: qkv, proj, fc1, fc2
    adam = torch.optim.AdamW(rest, lr=E.LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    bufs = [torch.zeros_like(p) for p in mats]
    Qstate = [None] * E.NL
    curve, ratios = [], []
    lrp = hyper.get("lr_precond", 0.5)
    for t in range(E.STEPS):
        for grp in adam.param_groups:
            grp["lr"] = E.LR_ADAMW * E.sched(t)
        x, y = E.get_batch("train", g)
        loss = model(x, y)
        adam.zero_grad(set_to_none=True)
        for p in mats:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            step_ratios = []
            for blk in range(E.NL):
                pq, pp, pf1, pf2 = mats[4 * blk:4 * blk + 4]
                bq, bp, bf1, bf2 = bufs[4 * blk:4 * blk + 4]
                for p, b in ((pq, bq), (pp, bp), (pf1, bf1), (pf2, bf2)):
                    b.mul_(E.BETA).add_(p.grad, alpha=1 - E.BETA)
                for p, b in ((pf1, bf1), (pf2, bf2)):
                    p.sub_(LR_MLP * E.sched(t) * E.ns5(b))
                Z, _ = legs_from(bq.float().cpu().double(), bp.float().cpu().double())
                Z = Z / (1 - E.BETA ** (t + 1))   # bias-corrected (only matters for li_online)
                _, Bp = legs_from(pq.float().cpu().double(), pp.float().cpu().double())
                S = Bp.transpose(1, 2) @ Bp
                C = _sym_fn(S, torch.sqrt)
                if arm == "muon_factor":
                    dA = _polar(Z)
                elif arm == "cm_exact":
                    Ci = _sym_fn(S, torch.rsqrt)
                    dA = _polar(Z @ Ci) @ Ci
                elif arm == "li_online":
                    Si = _sym_fn(S, lambda w: 1.0 / w)
                    H = Z.transpose(1, 2) @ Z
                    if Qstate[blk] is None:       # warm start at the exact corner R*
                        Ci = _sym_fn(S, torch.rsqrt)
                        Rst = Ci @ _sym_fn(Ci @ H @ Ci, torch.rsqrt) @ Ci
                        Qstate[blk] = _sym_fn(Rst, torch.sqrt)
                    Q = Qstate[blk]
                    Qi = torch.linalg.inv(Q)
                    T1 = Q @ H @ Q.transpose(1, 2)
                    T2 = Qi.transpose(1, 2) @ Si @ Qi
                    Lc = torch.linalg.matrix_norm(T1, ord=2) + torch.linalg.matrix_norm(T2, ord=2)
                    Q = Q - (lrp / Lc)[:, None, None] * ((T1 - T2) @ Q)
                    Qstate[blk] = Q
                    dA = Z @ (Q.transpose(1, 2) @ Q)
                else:
                    raise ValueError(arm)
                if t % 50 == 0:
                    step_ratios.append(torch.linalg.matrix_norm(dA @ C, ord=2))
                dqkv = torch.zeros(3 * D, D, dtype=torch.float64)
                dproj = torch.zeros(D, D, dtype=torch.float64)
                scatter_update(dA, dqkv, dproj)
                pq.sub_(lr * E.sched(t) * dqkv.float().to(pq.device))
                pp.sub_(lr * E.sched(t) * dproj.float().to(pp.device))
            if step_ratios:
                rr = torch.cat(step_ratios)
                ratios.append((t, float(rr.median()), float(rr.min()), float(rr.max())))
            adam.step()
        if t % E.EVAL_EVERY == 0 or t == E.STEPS - 1:
            v = E.val_loss(model)
            curve.append((t, v))
            if not np.isfinite(v):
                return curve + [(E.STEPS - 1, float("inf"))], ratios
    return curve, ratios


def _load():
    return json.load(open(RUNS)) if os.path.exists(RUNS) else {"runs": []}


def run_cached(arm, lr, seed, hyper, role):
    st = _load()
    for r in st["runs"]:
        if r["arm"] == arm and r["lr"] == lr and r["seed"] == seed and r["hyper"] == (hyper or {}):
            return r
    t0 = time.time()
    curve, ratios = run(arm, lr, seed, hyper)
    r = {"arm": arm, "lr": lr, "seed": seed, "hyper": hyper or {}, "role": role, "curve": curve,
         "final": curve[-1][1], "product_ratio": ratios, "wall_s": time.time() - t0}
    st = _load()
    st["runs"].append(r)
    st["protocol"] = {"model": "exp_rmnp_lm.py char-GPT", "steps": E.STEPS, "mlp": f"Muon NS5 lr {LR_MLP}",
                      "side": f"AdamW {E.LR_ADAMW}", "beta": E.BETA, "select_seed": SELECT_SEED,
                      "report_seeds": list(REPORT_SEEDS), "device": E.DEV}
    tmp = RUNS + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, RUNS)
    pr = np.median([x[1] for x in ratios]) if ratios else float("nan")
    print(f"[{role}] {arm:12s} lr={lr:g} {hyper or {}} seed={seed}: {r['final']:.4f} "
          f"(median product ratio {pr:.3f}, {r['wall_s']:.0f}s)", flush=True)
    return r


LADDER = (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08)


def select(arm):
    hyper = {"lr_precond": 0.5} if arm == "li_online" else {}
    for lr in (0.005, 0.01, 0.02):
        run_cached(arm, lr, SELECT_SEED, hyper, "select")
    for _ in range(3):
        rows = [r for r in _load()["runs"] if r["arm"] == arm and r["role"] == "select" and r["hyper"] == hyper]
        best = min(rows, key=lambda r: r["final"])
        tried = sorted(r["lr"] for r in rows)
        i = LADDER.index(best["lr"])
        if best["lr"] == tried[0] and i > 0:
            run_cached(arm, LADDER[i - 1], SELECT_SEED, hyper, "select")
        elif best["lr"] == tried[-1] and i + 1 < len(LADDER):
            run_cached(arm, LADDER[i + 1], SELECT_SEED, hyper, "select")
        else:
            break
    if arm == "li_online":
        lr = best_of(arm)[0]
        for lrp in (0.1, 1.0):
            run_cached(arm, lr, SELECT_SEED, {"lr_precond": lrp}, "select")


def best_of(arm):
    rows = [r for r in _load()["runs"] if r["arm"] == arm and r["role"] == "select"]
    b = min(rows, key=lambda r: r["final"])
    return b["lr"], b["hyper"]


def report(arm):
    lr, h = best_of(arm)
    for s in REPORT_SEEDS:
        run_cached(arm, lr, s, h, "report")


def summary():
    st = _load()
    out = {}
    for arm in ("muon_factor", "cm_exact", "li_online"):
        if not any(r["arm"] == arm for r in st["runs"]):
            continue
        lr, h = best_of(arm)
        rows = sorted([r for r in st["runs"] if r["arm"] == arm and r["role"] == "report"
                       and r["lr"] == lr and r["hyper"] == h], key=lambda r: r["seed"])
        f = np.array([r["final"] for r in rows])
        sel = sorted([(r["lr"], r["hyper"].get("lr_precond"), r["final"]) for r in st["runs"]
                      if r["arm"] == arm and r["role"] == "select"])
        pr = [np.median([x[1] for x in r["product_ratio"]]) for r in rows]
        out[arm] = {"selected_lr": lr, "selected_hyper": h, "select_grid": sel, "seeds": [r["seed"] for r in rows],
                    "finals": f.tolist(), "mean": float(f.mean()) if len(f) else None,
                    "sd_ddof1": float(f.std(ddof=1)) if len(f) > 1 else None,
                    "product_ratio_median_per_seed": [float(x) for x in pr],
                    "wall_s_median": float(np.median([r["wall_s"] for r in rows])) if rows else None}
    base = {s: f for s, f in zip(out.get("cm_exact", {}).get("seeds", []), out.get("cm_exact", {}).get("finals", []))}
    for arm, o in out.items():
        if arm != "cm_exact" and base:
            d = np.array([f - base[s] for s, f in zip(o["seeds"], o["finals"]) if s in base])
            if len(d) >= 2:
                o["paired_minus_cm_exact"] = {"mean": float(d.mean()), "sd_ddof1": float(d.std(ddof=1)),
                                              "diffs": d.tolist()}
    st["summary"] = out
    json.dump(st, open(RUNS, "w"))
    for arm, o in out.items():
        print(arm, {k: v for k, v in o.items() if k not in ("select_grid",)})
        print("   grid:", o["select_grid"])
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "select":
        for a in sys.argv[2:]:
            select(a)
    elif mode == "report":
        for a in sys.argv[2:]:
            report(a)
    elif mode == "all":
        for a in ("muon_factor", "cm_exact", "li_online"):
            select(a)
            report(a)
        summary()
    elif mode == "summary":
        summary()
    elif mode == "one":     # one run into its own CM_RUNS file (parallel workers)
        run_cached(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), json.loads(sys.argv[6]), sys.argv[5])
    elif mode == "merge":   # merge per-worker files into RUNS
        st = _load()
        have = {(r["arm"], r["lr"], r["seed"], json.dumps(r["hyper"], sort_keys=True)) for r in st["runs"]}
        for fn in sys.argv[2:]:
            for r in json.load(open(fn))["runs"]:
                k = (r["arm"], r["lr"], r["seed"], json.dumps(r["hyper"], sort_keys=True))
                if k not in have:
                    st["runs"].append(r)
                    have.add(k)
        json.dump(st, open(RUNS, "w"))
        print(len(st["runs"]), "runs")
