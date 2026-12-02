"""PRISM, Muon and one-sided whitening PSGD on synthetic noisy-gradient streams.

Replaces the scoring and protocol of run_prism_extended.py / run_prism_final.py with:

  (a) PSGD's Q initialised from the first observed gradient (not the clean signal);
  (b) every hyperparameter selected on seeds 0-9 and every reported number on held-out
      seeds 10-19 (the gamma curves themselves are also reported on seeds 10-19);
  (c) a misaligned-noise variant (noise eigenbasis independent of the signal's V);
  (d) Muon (gamma = 0) and PRISM with an EMA-averaged innovation Gram as extra rows;
  (e) a task-defined score on a noisy quadratic, so the target is not PSGD's fixed point.

Stream.  Signal S = U diag(s) V^T (n x m), s = geomspace(8, 0.25, m).  Gradient
G_t = S_t + E_t, rows of E_t ~ N(0, C), C = W diag(nu) W^T, nu = geomspace(4, 0.05, m) *
noise_scale; W = V ("aligned") or an independent random orthogonal matrix
("misaligned").  Variants:
  iid_aligned, iid_misaligned : E_t IID in time;
  ar1                         : E_t = rho E_{t-1} + sqrt(1 - rho^2) Xi_t, rho = 0.5 (same marginal);
  drift                       : IID noise, the signal frames U, V rotate by a Stiefel step of
                                size 0.02 per observation (drifting mean).
Momentum M_t = beta M_{t-1} + (1 - beta) G_t, beta = 0.9, D_t = G_t - M_t.

Methods (all applied to the momentum M_t):
  Muon         M (M^T M)^{-1/2}                      (PRISM with gamma = 0)
  PRISM(g)     M (M^T M + g^2 D^T D)^{-1/2}
  PRISM-EMA(g) M (M^T M + g^2 B_t)^{-1/2},  B_t = EMA_beta(D^T D)
  PSGD(lr,bL)  Q^T Q M^T with Q fitted by the Q^0.5 E Q^1.5 whitening step on raw G_t
               (the comparator of the original benchmark, unchanged), Q_0 from G_1.
  PSGD-mom     the same fitter fed the momentum M_t instead of G_t (psgd.py's
               whiten_grad=False option), fixed point E[M^T M]^{-1/2}; Q_0 from M_1.

Scores, averaged over observations 151-300:
  task   noisy quadratic L(W) = 1/2 tr(Delta H Delta^T), gradient mean S_t, Hessian
         H = W diag(h) W^T with h = nu / max(nu) (noise covariance proportional to curvature,
         as in the noisy quadratic model).  With one step size eta per run, the expected
         decrease eta * sum<S,X> - eta^2/2 * sum tr(X H X^T) is maximised at
         eta* = sum<S,X> / sum tr(XHX^T); the score is that best decrease divided by the
         Newton decrease 1/2 sum tr(S H^{-1} S^T).  1 = Newton, 0 = no progress; higher is better.
  oracle the original metric: relative error to S (S^T S + n C)^{-1/2} = S E[G^T G]^{-1/2}
         after a per-step least-squares scalar.  This target is PSGD's own population fixed
         point and is kept only for continuity; lower is better.

Gamma calibration.  For each stream the script also records the empirical gamma that makes
tr E[M^T M + g^2 D^T D] = tr E[G^T G] (the stationary IID prediction is 1/sqrt(beta) = 1.054).

Writes assets/images/prism_benchmark.json and assets/images/prism_benchmark.png.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_prism_extended import psgd_step, psgd_apply, init_q, rand_orth  # noqa: E402

OUT = HERE.parents[1] / "assets" / "images"
BETA = 0.9
STEPS, BURN = 300, 150
GAMMAS = [0.0, 0.1, 0.3, 0.5, 0.75, 1.0, 1.054, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0, float("inf")]
# 5 ... 1000 extend the requested grid past its edge; inf is the limit direction M (D^T D)^{-1/2} (resp. M B^{-1/2})
EMA_GAMMAS = [0.1, 0.3, 0.5, 0.75, 1.0, 1.054, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0, float("inf")]
PSGD_GRID = [(lr, b) for lr in (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6) for b in (0.0, 0.02, 0.05, 0.1, 0.3, 0.6, 0.9, 0.97, 0.99, 0.999)]
TUNE_SEEDS = list(range(10))
EVAL_SEEDS = list(range(10, 20))
SIZES = [(32, 16), (64, 32), (128, 64), (256, 128)]
NOISES = [0.25, 0.5, 1.0, 2.0]
VARIANT_SIZES = {"iid_aligned": SIZES, "iid_misaligned": SIZES, "ar1": SIZES, "drift": SIZES}
RHO, DRIFT = 0.5, 0.02


def reduced_qr(a):
    q, r = np.linalg.qr(a)
    s = np.sign(np.diag(r)); s[s == 0] = 1
    return q * s


def stiefel_drift(q, scale, rng):
    z = rng.standard_normal(q.shape)
    qtz = q.T @ z
    z -= q @ (0.5 * (qtz + qtz.T))
    p = reduced_qr(q + scale * z / np.sqrt(q.shape[0]))
    s = np.sign(np.sum(q * p, axis=0)); s[s == 0] = 1
    return p * s


def batched_invsqrt_apply(Mm, Hs, eps=1e-9):
    """M H_k^{-1/2} for a stack of SPD H_k (k, m, m)."""
    Hs = 0.5 * (Hs + np.swapaxes(Hs, 1, 2)) + eps * np.eye(Hs.shape[1])
    w, V = np.linalg.eigh(Hs)
    w = np.clip(w, eps, None) ** -0.5
    return np.einsum("nm,kmj->knj", Mm, (V * w[:, None, :]) @ np.swapaxes(V, 1, 2))


def run_stream(variant, n, m, noise, seed):
    rng = np.random.default_rng(seed)
    U = rand_orth(n, rng)[:, :m]
    V = rand_orth(m, rng)
    W = V if variant != "iid_misaligned" else rand_orth(m, rng)
    s = np.geomspace(8.0, 0.25, m)
    nu0 = np.geomspace(4.0, 0.05, m)
    nu = nu0 * noise
    C = (W * nu) @ W.T
    C_half = (W * np.sqrt(nu)) @ W.T
    h = nu0 / nu0.max()
    H = (W * h) @ W.T
    Hinv = (W / h) @ W.T
    alg = np.random.default_rng(500_000 + seed)

    mom = np.zeros((n, m))
    B = np.zeros((m, m))
    eps_prev = None
    q_states = None
    names = ([f"prism_{g}" for g in GAMMAS] + [f"ema_{g}" for g in EMA_GAMMAS] + [f"psgd_{lr}_{b}" for lr, b in PSGD_GRID]
             + [f"psgdm_{lr}_{b}" for lr, b in PSGD_GRID])
    acc = {k: {"sx": 0.0, "xhx": 0.0, "orc": 0.0} for k in names}
    newton = 0.0
    tr = {"GG": 0.0, "MM": 0.0, "DD": 0.0}
    for t in range(STEPS):
        if variant == "drift" and t > 0:
            U = stiefel_drift(U, DRIFT, rng)
            V = stiefel_drift(V, DRIFT, rng)
        S = (U * s) @ V.T
        xi = rng.standard_normal((n, m)) @ C_half.T
        eps_t = xi if (variant != "ar1" or eps_prev is None) else RHO * eps_prev + np.sqrt(1 - RHO ** 2) * xi
        eps_prev = eps_t
        G = S + eps_t
        mom = BETA * mom + (1 - BETA) * G
        D = G - mom
        DtD = D.T @ D
        B = BETA * B + (1 - BETA) * DtD
        if q_states is None:
            q_states = [(init_q(G.T), 0.0) for _ in PSGD_GRID]
            qm_states = [(init_q(mom.T), 0.0) for _ in PSGD_GRID]
        q_states = [psgd_step(G, st, alg, lr=lr, betaL=b) for st, (lr, b) in zip(q_states, PSGD_GRID)]
        qm_states = [psgd_step(mom, st, alg, lr=lr, betaL=b) for st, (lr, b) in zip(qm_states, PSGD_GRID)]
        if t < BURN:
            continue
        MtM = mom.T @ mom
        tr["GG"] += float(np.sum(G * G)); tr["MM"] += float(np.trace(MtM)); tr["DD"] += float(np.trace(DtD))
        Hs = np.stack([(DtD if np.isinf(g) else MtM + g * g * DtD) for g in GAMMAS] + [(B if np.isinf(g) else MtM + g * g * B) for g in EMA_GAMMAS])
        Xs = list(batched_invsqrt_apply(mom, Hs)) + [psgd_apply(st[0], mom) for st in q_states + qm_states]
        target = S @ batched_invsqrt_apply(np.eye(m), (S.T @ S + n * C)[None])[0]
        newton += 0.5 * float(np.sum((S @ Hinv) * S))
        for k, X in zip(names, Xs):
            a = acc[k]
            a["sx"] += float(np.sum(S * X))
            a["xhx"] += float(np.sum((X @ H) * X))
            c = float(np.sum(X * target) / (np.sum(X * X) + 1e-30))
            a["orc"] += float(np.linalg.norm(c * X - target) / np.linalg.norm(target))
    T = STEPS - BURN
    res = {}
    for k, a in acc.items():
        best = 0.5 * a["sx"] ** 2 / a["xhx"] if a["sx"] > 0 else 0.0
        res[k] = {"task": best / newton, "oracle": a["orc"] / T}
    gamma_match = np.sqrt(max(tr["GG"] - tr["MM"], 0.0) / tr["DD"])
    return res, float(gamma_match)


def mean_sd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "per_seed": v.tolist()}


def settings():
    return [(v, n, m, noise) for v, sizes in VARIANT_SIZES.items() for n, m in sizes for noise in NOISES]


def run_setting(variant, n, m, noise):
    per_seed, gms = {}, {}
    for seed in TUNE_SEEDS + EVAL_SEEDS:
        per_seed[seed], gms[seed] = run_stream(variant, n, m, noise, seed)
    keys = list(per_seed[0].keys())
    rec = {"variant": variant, "n": n, "m": m, "noise": noise,
           "gamma_match": mean_sd([gms[s] for s in EVAL_SEEDS]),
           "curves_eval": {k: {sc: float(np.mean([per_seed[s][k][sc] for s in EVAL_SEEDS])) for sc in ("task", "oracle")} for k in keys},
           "selected": {}}
    for sc, better in (("task", max), ("oracle", min)):
        tune_mean = {k: np.mean([per_seed[s][k][sc] for s in TUNE_SEEDS]) for k in keys}
        fams = {"prism": [k for k in keys if k.startswith("prism_") and k != "prism_0.0"],
                "prism_ema": [k for k in keys if k.startswith("ema_")],
                "psgd": [k for k in keys if k.startswith("psgd_")],
                "psgd_mom": [k for k in keys if k.startswith("psgdm_")]}
        sel = {"muon": "prism_0.0"}
        for f, ks in fams.items():
            sel[f] = better(ks, key=lambda k: tune_mean[k])
        rec["selected"][sc] = {}
        for f, k in sel.items():
            rec["selected"][sc][f] = {"config": k, **mean_sd([per_seed[s][k][sc] for s in EVAL_SEEDS])}
        for f in ("prism", "prism_ema", "muon", "psgd_mom"):
            d = [per_seed[s][sel["psgd"]][sc] - per_seed[s][sel[f]][sc] for s in EVAL_SEEDS]
            rec["selected"][sc][f"psgd_minus_{f}"] = mean_sd(d)
        rec["selected"][sc]["prism_minus_muon"] = mean_sd(
            [per_seed[s][sel["prism"]][sc] - per_seed[s]["prism_0.0"][sc] for s in EVAL_SEEDS])
        rec["selected"][sc]["prism_ema_minus_prism"] = mean_sd(
            [per_seed[s][sel["prism_ema"]][sc] - per_seed[s][sel["prism"]][sc] for s in EVAL_SEEDS])
        rec["selected"][sc]["prism_1.054_minus_muon"] = mean_sd(
            [per_seed[s]["prism_1.054"][sc] - per_seed[s]["prism_0.0"][sc] for s in EVAL_SEEDS])
    return rec


CONFIG = dict(beta=BETA, steps=STEPS, burn=BURN, gammas=GAMMAS, ema_gammas=EMA_GAMMAS, psgd_grid=PSGD_GRID,
              tune_seeds=TUNE_SEEDS, eval_seeds=EVAL_SEEDS, noises=NOISES,
              variant_sizes={k: [list(x) for x in v] for k, v in VARIANT_SIZES.items()}, rho=RHO, drift=DRIFT,
              execution="one process per setting (entry <i> <parts_dir>), merged with merge <parts_dir>")


INNOV_LRS = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
INNOV_BETAS = [0.0, 0.9, 0.999]


def run_stream_innov(variant, n, m, noise, seed, grid):
    """Statistic-matched PSGD arms on the same stream as run_stream (same data rng; the PSGD
    fitter's own rng is separate, so the stream is identical).  The Q^0.5 E Q^1.5 fitter is fed
    the innovation D_t = G_t - M_t instead of G_t; its fixed point is E[D^T D]^{-1/2}, proportional
    to C^{-1/2} under IID noise.  innov_p applies P to the momentum (M P); innov_p2 applies P^2
    (M P^2, proportional to M C^{-1}: the Newton power this task rewards under H proportional to C).
    raw_g reruns the raw-gradient PSGD arm with the same grid as a stream-identity check."""
    rng = np.random.default_rng(seed)
    U = rand_orth(n, rng)[:, :m]
    V = rand_orth(m, rng)
    W = V if variant != "iid_misaligned" else rand_orth(m, rng)
    s = np.geomspace(8.0, 0.25, m)
    nu0 = np.geomspace(4.0, 0.05, m)
    nu = nu0 * noise
    C_half = (W * np.sqrt(nu)) @ W.T
    h = nu0 / nu0.max()
    H = (W * h) @ W.T
    Hinv = (W / h) @ W.T
    alg = np.random.default_rng(500_000 + seed)
    mom = np.zeros((n, m))
    eps_prev, qd = None, None
    names = [f"{a}_{lr}_{b}" for a in ("innov_p", "innov_p2") for lr, b in grid]
    acc = {k: [0.0, 0.0] for k in names}
    newton = 0.0
    for t in range(STEPS):
        if variant == "drift" and t > 0:
            U = stiefel_drift(U, DRIFT, rng)
            V = stiefel_drift(V, DRIFT, rng)
        S = (U * s) @ V.T
        xi = rng.standard_normal((n, m)) @ C_half.T
        eps_t = xi if (variant != "ar1" or eps_prev is None) else RHO * eps_prev + np.sqrt(1 - RHO ** 2) * xi
        eps_prev = eps_t
        G = S + eps_t
        mom = BETA * mom + (1 - BETA) * G
        D = G - mom
        if qd is None:
            qd = [(init_q(D.T), 0.0) for _ in grid]
        qd = [psgd_step(D, st, alg, lr=lr, betaL=b) for st, (lr, b) in zip(qd, grid)]
        if t < BURN:
            continue
        newton += 0.5 * float(np.sum((S @ Hinv) * S))
        for (lr, b), (Q, _) in zip(grid, qd):
            P = Q.T @ Q
            X1 = mom @ P
            for name, X in ((f"innov_p_{lr}_{b}", X1), (f"innov_p2_{lr}_{b}", X1 @ P)):
                acc[name][0] += float(np.sum(S * X))
                acc[name][1] += float(np.sum((X @ H) * X))
    return {k: (0.5 * a[0] ** 2 / a[1] / newton if a[0] > 0 else 0.0) for k, a in acc.items()}


def run_setting_innov(variant, n, m, noise):
    """Tune innov_p / innov_p2 on seeds 0-9 (lr extended downward/upward past any edge until interior),
    report held-out seeds 10-19."""
    lrs = list(INNOV_LRS)
    per_seed = {s: {} for s in TUNE_SEEDS + EVAL_SEEDS}
    done = set()
    for _ in range(8):
        grid = [(lr, b) for lr in lrs for b in INNOV_BETAS if (lr, b) not in done]
        if grid:
            for seed in TUNE_SEEDS + EVAL_SEEDS:
                per_seed[seed].update(run_stream_innov(variant, n, m, noise, seed, grid))
            done.update(grid)
        sel, extended = {}, False
        for arm in ("innov_p", "innov_p2"):
            ks = [f"{arm}_{lr}_{b}" for lr, b in done]
            best = max(ks, key=lambda k: np.mean([per_seed[s][k] for s in TUNE_SEEDS]))
            sel[arm] = best
            lr_best = float(best.split("_")[-2])
            if lr_best == min(lrs) and lr_best > 1e-4:
                lrs.append(lr_best / 2); extended = True
            if lr_best == max(lrs) and lr_best < 3.2:
                lrs.append(lr_best * 2); extended = True
        if not extended:
            break
    rec = {"lr_grid": sorted(set(lrs)), "betaL_grid": INNOV_BETAS, "selected": {}}
    for arm, k in sel.items():
        rec["selected"][arm] = {"config": k, "edge_lr": float(k.split("_")[-2]) in (min(lrs), max(lrs)),
                                **mean_sd([per_seed[s][k] for s in EVAL_SEEDS])}
    return rec


def population_misaligned(n=64, m=32):
    """Population task score of fixed preconditioners on the misaligned streams (noise-free signal S,
    momentum noise share (1-beta)/(1+beta) of C), averaged over the held-out seeds."""
    def mpow(A, p):
        w, Vv = np.linalg.eigh(0.5 * (A + A.T))
        return (Vv * np.clip(w, 1e-12, None) ** p) @ Vv.T
    cm = (1 - BETA) / (1 + BETA)
    out = {}
    for noise in NOISES:
        rows = {}
        for seed in EVAL_SEEDS:
            rng = np.random.default_rng(seed)
            U = rand_orth(n, rng)[:, :m]; V = rand_orth(m, rng); W = rand_orth(m, rng)
            s = np.geomspace(8.0, 0.25, m); nu0 = np.geomspace(4.0, 0.05, m); nu = nu0 * noise
            S = (U * s) @ V.T; C = (W * nu) @ W.T; H = (W * (nu0 / nu0.max())) @ W.T
            newton = np.trace(S @ mpow(H, -1) @ S.T)
            Ps = {"identity": np.eye(m), "muon_fixed_point": mpow(S.T @ S + cm * n * C, -0.5),
                  "raw_psgd_fixed_point": mpow(S.T @ S + n * C, -0.5), "C^-1/2": mpow(C, -0.5), "C^-1": mpow(C, -1)}
            for k, P in Ps.items():
                sx = np.trace(S @ P @ S.T)
                xhx = np.trace(S @ P @ H @ P @ S.T) + cm * n * np.trace(P @ C @ P @ H)
                rows.setdefault(k, []).append(float(sx ** 2 / xhx / newton))
        out[str(noise)] = {k: float(np.mean(v)) for k, v in rows.items()}
    return out


def merge_innov(parts):
    """Add the statistic-matched arms to the existing prism_benchmark.json (key 'innovation')."""
    path = OUT / "prism_benchmark.json"
    out = json.load(open(path))
    for i, st in enumerate(settings()):
        f = Path(parts) / f"innov_{i:03d}.json"
        if f.exists():
            out["settings"][i]["innovation"] = json.load(open(f))
    out["population_misaligned_64x32"] = population_misaligned()
    out["config"]["innovation_arms"] = (
        "PSGD fitted on the innovation D_t = G_t - M_t (fixed point E[D^T D]^{-1/2}); innov_p applies P to M, "
        "innov_p2 applies P^2; run for the iid_misaligned settings with 'innov <i> <parts_dir>' and merged with "
        "'merge_innov <parts_dir>'; lr grid " + str(INNOV_LRS) + " extended past any edge, betaL " + str(INNOV_BETAS))
    json.dump(out, open(path, "w"), indent=1)


def merge(parts):
    out = {"config": CONFIG, "doc": __doc__, "settings": []}
    for i, st in enumerate(settings()):
        out["settings"].append(json.load(open(Path(parts) / f"setting_{i:03d}.json")))
    json.dump(out, open(OUT / "prism_benchmark.json", "w"), indent=1)
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_BG, C_TEXT, C_PSGD, C_CMP = "#e8e4df", "#12151a", "#7a3535", "#4c5159"
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG,
                         "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
                         "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5, "font.size": 12.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    shades = ["#c9c3bb", "#9299a3", "#6b7079", C_CMP]
    for ax, (variant, n, m) in zip(axes, [("iid_aligned", 64, 32), ("iid_misaligned", 64, 32), ("drift", 64, 32)]):
        for noise, col in zip(NOISES, shades):
            rec = next(r for r in out["settings"] if r["variant"] == variant and r["n"] == n and r["noise"] == noise)
            ys = [rec["curves_eval"][f"prism_{g}"]["task"] for g in GAMMAS]
            xs = [g if np.isfinite(g) else 1e4 for g in GAMMAS]
            ax.plot(xs, ys, "o-", ms=3.5, color=col, label=f"PRISM, noise {noise}")
            ax.axhline(rec["selected"]["task"]["psgd"]["mean"], color=C_PSGD, lw=1.2, ls="--", alpha=0.35 + 0.65 * NOISES.index(noise) / 3)
        ax.axvline(1 / np.sqrt(BETA), color=C_TEXT, lw=0.8, ls=":")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xticks([0, 0.1, 1, 10, 100, 1000, 1e4]); ax.set_xticklabels(["0\n(Muon)", "", "1", "", "100", "", "∞"])
        ax.set_xlabel(r"PRISM $\gamma$ (dotted: $1/\sqrt{\beta}$)")
        ax.set_ylabel("fraction of Newton decrease\n(held-out seeds)")
        ax.set_title(f"{variant.replace('_', ' ')}, {n}×{m}\ndashed = tuned PSGD", fontsize=12.5)
        ax.grid(True, alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=11.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT / "prism_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for i, st in enumerate(settings()):
            print(i, *st)
    elif cmd == "entry":
        i, parts = int(sys.argv[2]), Path(sys.argv[3])
        parts.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rec = run_setting(*settings()[i])
        rec["wall_seconds"] = time.time() - t0
        json.dump(rec, open(parts / f"setting_{i:03d}.json", "w"))
        print(i, *settings()[i], f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "entry_lowlr":
        # rerun of a setting whose momentum-fitted PSGD selected the grid's smallest rate:
        # both PSGD grids gain three smaller rates; recorded in the setting's "psgd_grid" field
        i, parts = int(sys.argv[2]), Path(sys.argv[3])
        parts.mkdir(parents=True, exist_ok=True)
        PSGD_GRID[:] = [(lr, b) for lr in (0.0015625, 0.003125, 0.00625) for b in (0.0, 0.02, 0.05, 0.1, 0.3, 0.6, 0.9, 0.97, 0.99, 0.999)] + PSGD_GRID
        t0 = time.time()
        rec = run_setting(*settings()[i])
        rec["wall_seconds"] = time.time() - t0
        rec["psgd_grid"] = PSGD_GRID
        json.dump(rec, open(parts / f"setting_{i:03d}.json", "w"))
        print(i, *settings()[i], f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "innov":
        i, parts = int(sys.argv[2]), Path(sys.argv[3])
        parts.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rec = run_setting_innov(*settings()[i])
        rec["wall_seconds"] = time.time() - t0
        json.dump(rec, open(parts / f"innov_{i:03d}.json", "w"))
        print(i, *settings()[i], f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "merge_innov":
        merge_innov(sys.argv[2])
    elif cmd == "merge":
        merge(sys.argv[2])
    elif cmd == "plot":
        plot(json.load(open(OUT / "prism_benchmark.json")))
