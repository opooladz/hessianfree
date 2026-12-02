#!/usr/bin/env python3
"""Blog-scale reconciliation experiments for "Two Criteria, One
Preconditioner": port of the collaborator's whitening+FD reconciliation
machinery (psgd_hyperball_nesterov_fd child) to the series' char-GPT
harness (model/data/protocol from exp_rmnp_lm).

One triangular-Kron preconditioner Q = (Q0, Q1) learns BOTH criteria:
  whitening : E_w drives P -> E[mm^T]^{-1/2}   (momentum stream)
  FD secant : E_fd receives the CROSS-BATCH pair
              (dg, dtheta) = (g_t - g_{t-1}, actual parameter displacement).
              On a local SPD quadratic this targets H^{-1}; in the language
              model it is a noisy block-secant approximation with cross-block
              and minibatch error.
Per step the two Lie-algebra criterion gradients are combined by a
reconciler, then Q descends multiplicatively at unit spectral norm.

Faithful to their script with three disclosed deviations: (i) single
device (model on MPS, preconditioner math in float32 on CPU); (ii) the
whitening probe term uses Post B's analytic closed form
E[BB^T] = tr((Q1^T Q1)^{-1})(Q0 Q0^T)^{-1} (RC8) instead of sampled
probes — zero variance on the term the surgery compares against; the FD
side keeps real triangular solves (dtheta is data, not a probe);
(iii) the series' warmup+cosine protocol instead of their linear
cooldown.

Methods: white (whitening only), blend (=the LoRA post's lambda-mixed
criterion, RC3), pcgrad, subspace. Conflict fraction (share of columns
where the two criterion gradients anti-align) is logged as the
diagnostic. Predictions mode tests Post D's two claims: the FD boost
should grow with batch size and fade under lr cooldown.
"""
import math
import os
import sys
import time

import numpy as np
import torch

import exp_rmnp_lm as base

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

BETA_Q, NESTEROV = 0.9, True
FD_WARMUP, FD_WEIGHT, RANK_R = 50, 0.5, 8
PRECOND_LR, BETA1 = 1.0, 0.95
CPU = torch.device("cpu")


def get_batch_sized(split, g, batch):
    src = base.train_data if split == "train" else base.val_data
    ix = torch.randint(len(src) - base.BLOCK - 1, (batch,), generator=g)
    x = torch.stack([src[i:i + base.BLOCK] for i in ix]).to(base.DEV)
    y = torch.stack([src[i + 1:i + base.BLOCK + 1] for i in ix]).to(base.DEV)
    return x, y


def op_norm(A, iters=10):
    x = A[:, (A * A).sum(0).argmax()]
    x = x / x.norm().clamp_min(1e-30)
    for _ in range(iters):
        x = A.T @ (A @ x)
        x = x / x.norm().clamp_min(1e-30)
    return (A @ x).norm()


def tri_inv(Q):
    return torch.linalg.solve_triangular(Q, torch.eye(Q.shape[0]), upper=True)


def whitening_E(Q0, Q1, U):
    """Their whitening_E with the analytic probe term (RC8): balances the
    gauge in place, returns curvature-normalized triu Lie gradients."""
    rescale = (Q1.abs().amax() / Q0.abs().amax()).sqrt()
    Q0.mul_(rescale)
    Q1.div_(rescale)
    nu = torch.randn_like(U)
    A = Q0 @ (U + torch.finfo(torch.float32).eps * U.abs() * nu) @ Q1.T
    Q0i, Q1i = tri_inv(Q0), tri_inv(Q1)
    tr0 = (Q0i * Q0i).sum()            # tr((Q0^T Q0)^{-1})
    tr1 = (Q1i * Q1i).sum()
    # Post B's transpose trap, avoided: E[BB^T] needs (Q0 Q0^T)^{-1}
    # = Q0^{-T} Q0^{-1}, NOT (Q0^T Q0)^{-1} — the wrong one converges
    # smoothly to a biased P (integrating-out-the-probe post).
    BBt = tr1 * (Q0i.T @ Q0i)          # E[B B^T] = tr1 * (Q0 Q0^T)^{-1}
    BtB = tr0 * (Q1i.T @ Q1i)          # E[B^T B] = tr0 * (Q1 Q1^T)^{-1}
    AAt, AtA = A @ A.T, A.T @ A
    E0 = torch.triu(AAt - BBt) / op_norm(AAt + BBt).clamp_min(1e-12)
    E1 = torch.triu(AtA - BtB) / op_norm(AtA + BtB).clamp_min(1e-12)
    return E0, E1


def fd_E(Q0, Q1, dg, dth):
    """FD secant criterion gradient: (dg, dtheta) with dg ~ H dtheta."""
    mu = torch.randn_like(dg)
    A = Q0 @ (dg + torch.finfo(torch.float32).eps * dg.abs() * mu) @ Q1.T
    B = torch.linalg.solve_triangular(Q0.T, dth, upper=False, left=True)
    B = torch.linalg.solve_triangular(Q1, B, upper=True, left=False)
    AAt, BBt = A @ A.T, B @ B.T
    AtA, BtB = A.T @ A, B.T @ B
    E0 = torch.triu(AAt - BBt) / op_norm(AAt + BBt).clamp_min(1e-12)
    E1 = torch.triu(AtA - BtB) / op_norm(AtA + BtB).clamp_min(1e-12)
    return E0, E1


def conflict_frac(Ew, Ef):
    return ((Ew * Ef).sum(0) < 0).float().mean().item()


def null_signflip(Ef, gen):
    """Matched null 1: flip the sign of each column of the observed E_fd.
    Preserves every column norm and the triangular support exactly."""
    s = torch.randint(0, 2, (Ef.shape[1],), generator=gen).float() * 2 - 1
    return Ef * s


def null_permute(Ef, gen):
    """Matched null 2: permute the entries of each column of the observed
    E_fd among that column's upper-triangular support (rows 0..j). Preserves
    column norms, entry multisets and the triangular support; destroys the
    row-wise alignment with E_white."""
    n = Ef.shape[0]
    keys = torch.rand(n, n, generator=gen)
    rows = torch.arange(n).unsqueeze(1)
    cols = torch.arange(n).unsqueeze(0)
    keys = torch.where(rows <= cols, keys, torch.full_like(keys, 2.0))
    perm = keys.argsort(dim=0)          # in-support rows first, permuted
    return torch.gather(Ef, 0, perm)


def conflict_stats(Ew, Ef, gen):
    """(observed, sign-flip null, permutation null, column cosine mean,
    observed conflict of the trace-free parts). The trace part of E moves
    only the overall scale of P, which the hyperball step normalizes away."""
    obs = conflict_frac(Ew, Ef)
    n = Ew.shape[0]
    I = torch.eye(n)
    tf = conflict_frac(Ew - Ew.diagonal().mean() * I, Ef - Ef.diagonal().mean() * I)
    ns = conflict_frac(Ew, null_signflip(Ef, gen))
    npm = conflict_frac(Ew, null_permute(Ef, gen))
    d = (Ew * Ef).sum(0)
    cos = d / (Ew.norm(dim=0) * Ef.norm(dim=0)).clamp_min(1e-30)
    return obs, ns, npm, cos.mean().item(), tf


def reconcile(method, Ew, Ef, state, key):
    if method == "blend":
        E = (1 - FD_WEIGHT) * Ew + FD_WEIGHT * Ef
    elif method == "metric":
        Qc = state["Qc" + key]
        dimc = Ew.shape[0]
        for _ in range(2):                       # their PROBES_C default
            v = torch.randn(dimc) * dimc ** -0.5
            a1, a2 = Ew @ v, Ef @ v
            Qa1, Qa2 = Qc @ a1, Qc @ a2
            sig = torch.sigmoid(-(Qa1 * Qa2).sum())
            g_conf = -sig * (torch.outer(Qa1, a2) + torch.outer(Qa2, a1))
            wv = torch.randn(dimc) * dimc ** -0.5
            sv = torch.linalg.solve_triangular(Qc.T, wv.unsqueeze(1),
                                               upper=False, left=True)
            tv = torch.linalg.solve_triangular(Qc, sv, upper=True, left=True)
            g_anchor = 2 * torch.outer(Qc @ wv, wv) - 2 * (sv @ tv.T)
            Qc.sub_(0.01 * torch.triu(g_conf + 1.0 * g_anchor))
        E = Qc.T @ (Qc @ (Ew + Ef))
    elif method == "pcgrad":
        d = (Ew * Ef).sum(0)
        n1 = Ew.square().sum(0).clamp_min(1e-12)
        n2 = Ef.square().sum(0).clamp_min(1e-12)
        mask = (d < 0).float()
        E = (Ew - mask * (d / n2) * Ef) + (Ef - mask * (d / n1) * Ew)
    elif method == "subspace":
        V = state["V" + key]
        smv = lambda X: 0.5 * (Ew.T @ (Ef @ X) + Ef.T @ (Ew @ X))
        c = Ew.norm() * Ef.norm()
        V.copy_(torch.linalg.qr(c * V - smv(V))[0])
        SV = smv(V)
        rho = (V * SV).sum(0)
        A1, A2 = Ew @ V, Ef @ V
        dcol = (A1 * A2).sum(0)
        mask = ((rho < 0) & (dcol < 0)).float()
        A1s = A1 - mask * (dcol / A2.square().sum(0).clamp_min(1e-12)) * A2
        A2s = A2 - mask * (dcol / A1.square().sum(0).clamp_min(1e-12)) * A1
        E = (Ew + Ef) + (A1s - A1) @ V.T + (A2s - A2) @ V.T
    else:
        raise ValueError(method)
    E = torch.triu(E)
    return E / op_norm(E).clamp_min(1e-12)


def run_recon(method, lr_mat, seed, batch=None, steps=None, pairs="xbatch",
              diag=None):
    """method in {white, blend, pcgrad, subspace, metric}. pairs='xbatch'
    uses the free cross-batch secant (dg = g_t - g_{t-1}, different
    batches — Post D's below-the-wall source); pairs='replay' recomputes
    the PREVIOUS batch's gradient at the current parameters (one extra
    forward/backward — Post D's clean, cost-parity-with-hvp source), so
    dg is a genuine same-batch secant. Returns (curve, conflict trace).
    If `diag` is a dict, it is filled with per-eval-window means of the
    observed conflict, the two matched nulls and the mean column cosine
    (keys obs, null_sign, null_perm, cos), averaged over blocks/factors."""
    null_gen = torch.Generator().manual_seed(10_000 + seed)
    dacc = {"obs": 0.0, "null_sign": 0.0, "null_perm": 0.0, "cos": 0.0,
            "obs_tracefree": 0.0}
    if diag is not None:
        for kk in dacc:
            diag[kk] = []
    steps = steps or base.STEPS
    batch = batch or base.BATCH
    model = base.make_model(1234 + seed)
    mats, rest = model.split_params()
    adam = torch.optim.AdamW(rest, lr=base.LR_ADAMW, betas=(0.9, 0.95),
                             weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    st = [None] * len(mats)
    curve, conf_trace = [], []
    conf_acc, conf_n = 0.0, 0
    prev_batch = None          # for pairs='replay'
    replay_grads = None
    for t in range(steps):
        for grp in adam.param_groups:
            grp["lr"] = base.LR_ADAMW * base.sched(t)
        x, y = get_batch_sized("train", g, batch)
        loss = model(x, y)
        adam.zero_grad(set_to_none=True)
        for p in mats:
            p.grad = None
        loss.backward()
        if pairs == "replay" and method != "white" and prev_batch is not None:
            # clean secant: previous batch's gradient at CURRENT params —
            # one extra forward/backward (Post D: cost parity with an hvp)
            main_grads = [p.grad for p in mats]
            rest_grads = [p.grad for p in rest]
            for p in mats:
                p.grad = None
            for p in rest:
                p.grad = None
            model(*prev_batch).backward()
            replay_grads = [p.grad.float().cpu() for p in mats]
            for p, gsave in zip(mats, main_grads):
                p.grad = gsave
            for p, gsave in zip(rest, rest_grads):
                p.grad = gsave
        prev_batch = (x, y)
        with torch.no_grad():
            for k, p in enumerate(mats):
                grad = p.grad.float().cpu()
                if st[k] is None:      # their init_psgd scale, on first grad
                    mm, nn = grad.shape
                    sc = grad.abs().pow(4).mean().clamp(min=1e-24).pow(-1 / 32).item()
                    st[k] = {
                        "Q0": torch.eye(mm) * sc, "Q1": torch.eye(nn) * sc,
                        "exp_avg": torch.zeros(mm, nn),
                        "mE0": torch.zeros(mm, mm), "mE1": torch.zeros(nn, nn),
                        "g_prev": None, "dth_prev": None,
                        "V0": torch.linalg.qr(torch.randn(mm, min(RANK_R, mm)))[0],
                        "V1": torch.linalg.qr(torch.randn(nn, min(RANK_R, nn)))[0],
                        "Qc0": torch.eye(mm), "Qc1": torch.eye(nn),
                    }
                s = st[k]
                s["exp_avg"].lerp_(grad, 1 - BETA1)
                upd = s["exp_avg"] / (1 - BETA1 ** (t + 1))
                Q0, Q1 = s["Q0"], s["Q1"]
                E0w, E1w = whitening_E(Q0, Q1, upd)
                use_fd = (method != "white" and t >= FD_WARMUP
                          and s["g_prev"] is not None
                          and (pairs != "replay" or replay_grads is not None))
                if use_fd:
                    if pairs == "replay":
                        # same-batch pair: grad of batch B_{t-1} at theta_t
                        # minus its grad at theta_{t-1} (stored last step)
                        dg = replay_grads[k] - s["g_prev"]
                    else:
                        dg = grad - s["g_prev"]      # cross-batch (free)
                    E0f, E1f = fd_E(Q0, Q1, dg, s["dth_prev"])
                    conf_acc += 0.5 * (conflict_frac(E0w, E0f)
                                       + conflict_frac(E1w, E1f))
                    conf_n += 1
                    if diag is not None:
                        c0 = conflict_stats(E0w, E0f, null_gen)
                        c1 = conflict_stats(E1w, E1f, null_gen)
                        for kk, a, b in zip(dacc, c0, c1):
                            dacc[kk] += 0.5 * (a + b)
                    E0 = reconcile(method, E0w, E0f, s, "0")
                    E1 = reconcile(method, E1w, E1f, s, "1")
                else:
                    E0 = E0w / op_norm(E0w).clamp_min(1e-12)
                    E1 = E1w / op_norm(E1w).clamp_min(1e-12)
                s["mE0"].lerp_(E0, 1 - BETA_Q)
                s["mE1"].lerp_(E1, 1 - BETA_Q)
                uE0 = E0.lerp(s["mE0"], BETA_Q) if NESTEROV else s["mE0"]
                uE1 = E1.lerp(s["mE1"], BETA_Q) if NESTEROV else s["mE1"]
                Q0.sub_(PRECOND_LR * uE0 @ Q0)
                Q1.sub_(PRECOND_LR * uE1 @ Q1)
                step_upd = (Q0.T @ Q0) @ upd @ (Q1.T @ Q1)
                # hyperball: norm-preserving step (Post B: sphere-constrained
                # PSGD to O(lr^2))
                pf = p.float().cpu()
                p_norm = pf.norm()
                raw = (lr_mat * base.sched(t)) * step_upd \
                    * (p_norm / step_upd.norm().clamp_min(1e-10))
                new_p = pf - raw
                new_p = new_p / new_p.norm().clamp_min(1e-10) * p_norm
                # Store the displacement that was actually applied.  The raw
                # pre-retraction step differs at first order whenever it has a
                # radial component, so using `raw` here corrupts the secant.
                applied_delta = new_p - pf
                p.copy_(new_p.to(p.device, p.dtype))
                s["g_prev"] = grad.clone()
                s["dth_prev"] = applied_delta.clone()
            adam.step()
        if t % base.EVAL_EVERY == 0 or t == steps - 1:
            v = base.val_loss(model)
            curve.append((t, v))
            conf_trace.append(conf_acc / max(conf_n, 1))
            if diag is not None:
                for kk in dacc:
                    diag[kk].append(dacc[kk] / conf_n if conf_n else None)
                    dacc[kk] = 0.0
            conf_acc, conf_n = 0.0, 0
            if not np.isfinite(v):
                return curve + [(steps - 1, float("inf"))], conf_trace
    return curve, conf_trace


# ------------------------------------------------------------------ modes
METHODS = ["white", "blend", "pcgrad", "subspace"]
LRS = [0.01, 0.02, 0.05]


def sweep():
    best = {}
    for name in METHODS:
        for lr in LRS:
            t0 = time.time()
            curve, _ = run_recon(name, lr, seed=0)
            f = curve[-1][1]
            print(f"rsweep {name:9s} lr={lr:g}: {f:.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
            if name not in best or f < best[name][0]:
                best[name] = (f, lr)
    print("RBEST:", {k: v[1] for k, v in best.items()})
    return {k: v[1] for k, v in best.items()}


C_BG, C_TEXT = "#e8e4df", "#12151a"
COLS = {"white": "#4c5159", "blend": "#9299a3", "pcgrad": "#b8a06a",
        "subspace": "#7a3535"}
LABS = {"white": "whitening only", "blend": "blend (= mixed criterion)",
        "pcgrad": "PCGrad surgery", "subspace": "subspace surgery (r=8)"}


def fig_bench(best):
    plt = base.style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
    for name in METHODS:
        cs, confs = [], []
        for seed in range(3):
            curve, conf = run_recon(name, best[name], seed=seed)
            cs.append([v for _, v in curve])
            confs.append(conf)
            print(f"rfinal {name:9s} lr={best[name]:g} seed={seed}: "
                  f"{curve[-1][1]:.4f}", flush=True)
        ts = [t for t, _ in curve]
        mean, sd = np.mean(cs, axis=0), np.std(cs, axis=0)
        print(f"RFINAL {name}: {mean[-1]:.4f} +- {sd[-1]:.4f}", flush=True)
        axes[0].plot(ts, mean, color=COLS[name], lw=2.0,
                     label=f"{LABS[name]}  ({mean[-1]:.3f}±{sd[-1]:.3f})")
        axes[0].fill_between(ts, mean - sd, mean + sd, color=COLS[name],
                             alpha=0.13, lw=0)
        if name != "white":
            axes[1].plot(ts, np.mean(confs, axis=0), color=COLS[name], lw=1.8,
                         label=LABS[name])
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("val loss")
    axes[0].grid(True, alpha=0.4)
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].set_title("one preconditioner, two criteria (3 seeds)", fontsize=11)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("conflict fraction (columns anti-aligned)")
    axes[1].grid(True, alpha=0.4)
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].set_title("how often the criteria fight", fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUT, "reconcile_lm_bench.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


def predictions(best_method, lr):
    """Post D's two predictions: FD boost grows with batch size; boost
    fades under cooldown (read from curve segments)."""
    for batch in [base.BATCH, 3 * base.BATCH]:
        for name in ["white", best_method]:
            fs = []
            for seed in range(2):
                curve, _ = run_recon(name, lr, seed=seed, batch=batch)
                fs.append(curve[-1][1])
            print(f"pred batch={batch} {name:9s}: {np.mean(fs):.4f} "
                  f"(seeds {fs[0]:.4f}/{fs[1]:.4f})", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("sweep", "all"):
        best = sweep()
        fig_bench(best)
    elif mode == "bench":
        best = {m: float(v) for m, v in
                zip(METHODS, sys.argv[2:6])}
        fig_bench(best)
    elif mode == "pred":
        predictions(sys.argv[2], float(sys.argv[3]))
    elif mode == "wave2":
        # clean-pair (replay) variants + the metric reconciler
        combos = [("blend", "replay"), ("subspace", "replay"),
                  ("metric", "xbatch")]
        best2 = {}
        for name, prs in combos:
            for lr in [0.01, 0.02]:
                t0 = time.time()
                curve, _ = run_recon(name, lr, seed=0, pairs=prs)
                f = curve[-1][1]
                print(f"w2sweep {name}/{prs} lr={lr:g}: {f:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                if (name, prs) not in best2 or f < best2[(name, prs)][0]:
                    best2[(name, prs)] = (f, lr)
        print("W2BEST:", {f"{k[0]}/{k[1]}": v[1] for k, v in best2.items()})
        for (name, prs), (_, lr) in best2.items():
            fs, confs = [], []
            for seed in range(3):
                curve, conf = run_recon(name, lr, seed=seed, pairs=prs)
                fs.append(curve[-1][1])
                confs.append(np.mean(conf[2:]))
                print(f"w2final {name}/{prs} lr={lr:g} seed={seed}: "
                      f"{curve[-1][1]:.4f}", flush=True)
            print(f"W2FINAL {name}/{prs}: {np.mean(fs):.4f} +- {np.std(fs):.4f}"
                  f"  conf={np.mean(confs):.3f}", flush=True)
