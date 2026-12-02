#!/usr/bin/env python3
"""Experiments for "Whitening Up to a Rotation" (posts/whitening-up-to-a-rotation.qmd).

Noisy quadratic with Fisher = Hessian:  loss(e) = 0.5 e^T H e,  g = H e + A s,  H = A A^T,
A = U diag(sqrt(lam)) V^T with Haar U, V (so second-order statistics carry no information about V),
s = independent sources (Gaussian / Laplace / Student-t_3) or an elliptical multivariate t_3.

Every arm: estimate C from a calibration window of K gradients at the start point, P = C^{-1/2},
choose a gauge R from C (or from the whitened window, for ICA), and step
    theta <- theta - lr_t * R^T f(R P g),       lr_t = lr (1 - t/T),
with an elementwise rule f in {none (plain PSGD), sign, Adam (beta1 = 0), clip(tau)}.
lr (and tau) tuned on 4 tuning seeds, reported on 10 fresh seeds (paired: same problem and noise across arms).

Second experiment: matrix parameter with Kronecker statistics, per-mode rotations.

Run:
  uv run --no-project --with numpy --with torch --with scikit-learn --with scipy --with matplotlib==3.11.0 \
      python src/implementations/exp_whitening_rotations.py
Outputs: assets/images/whitening_rotations.json, whitening_rotations.png, whitening_rotations_kron.png
"""
import json
import os
import time
import warnings

import numpy as np
from scipy.fft import dct
from scipy.linalg import hadamard, polar, cholesky
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "../../assets/images")

D = 64
T = int(os.environ.get("WR_T", 2000))
K_CAL = 2000
COND = 100.0
E0_SCALE = 3.0
TUNE_SEEDS = [100, 101, 102, 103]
EVAL_SEEDS = list(range(int(os.environ.get("WR_EVAL", 10))))
LRS = np.logspace(-3.5, 0.0, 29)
TAUS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
NORM_TAUS = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0]
NOISES = os.environ.get("WR_NOISES", "gauss,ellip_t3,ind_laplace,ind_t3").split(",")
ROTS = ["ZCA", "ZCA-cor", "PCA", "PCA-cor", "Cholesky", "tri-Q (EQ)", "ICA", "ICA oracle",
        "Hadamard", "DCT", "random"]
RULES = ["none", "sign", "adam", "clip"]


def haar(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def msqrt(A, p=0.5):
    w, V = np.linalg.eigh(A)
    return (V * w ** p) @ V.T


def sources(kind, shape, rng):
    if kind == "gauss":
        return rng.standard_normal(shape)
    if kind == "ind_laplace":
        return rng.laplace(size=shape) / np.sqrt(2.0)
    if kind == "ind_t3":
        return rng.standard_t(3, size=shape) / np.sqrt(3.0)
    if kind == "ellip_t3":
        z = rng.standard_normal(shape)
        w = rng.chisquare(3, size=shape[:-1] + (1,))
        return z / np.sqrt(w / 3.0) / np.sqrt(3.0)
    raise ValueError(kind)


def exkurt(X):
    X = X - X.mean(0)
    return (X ** 4).mean(0) / (X ** 2).mean(0) ** 2 - 3.0


def kessy_R(C):
    """Gauge R (W = R C^{-1/2}) of the five Kessy-Lewin-Strimmer whitening matrices."""
    w, U = np.linalg.eigh(C)
    Ch = msqrt(C)
    v = np.diag(C)
    Vmh = np.diag(v ** -0.5)
    Cor = Vmh @ C @ Vmh
    wc, G = np.linalg.eigh(Cor)
    L = np.linalg.cholesky(np.linalg.inv(C))
    W = {"ZCA": msqrt(C, -0.5), "PCA": (U * w ** -0.5).T, "Cholesky": L.T,
         "ZCA-cor": msqrt(Cor, -0.5) @ Vmh, "PCA-cor": (G * wc ** -0.5).T @ Vmh}
    return {k: polar(Wk @ Ch)[0] for k, Wk in W.items()}


def fastica_R(Z, seed, max_iter=400):
    ica = FastICA(whiten=False, fun="logcosh", max_iter=max_iter,
                  tol=1e-5, random_state=seed)
    ica.fit(Z)
    return polar(ica.components_)[0]


def recovery(M):
    """Mean over sources of max_i |M_ij| / ||M_j||: 1 for a signed permutation, ~sqrt(2 log d / d) for random."""
    Mn = M / np.linalg.norm(M, axis=0, keepdims=True)
    return float(np.abs(Mn).max(0).mean())


def make_problem(noise, seed):
    rng = np.random.default_rng(seed)
    U, V = haar(D, rng), haar(D, rng)
    lam = np.logspace(0, np.log10(COND), D)
    A = (U * np.sqrt(lam)) @ V.T
    H = A @ A.T
    e0 = E0_SCALE * rng.standard_normal(D)
    # calibration window at the start point
    t0 = time.perf_counter()
    Gc = e0 @ H + sources(noise, (K_CAL, D), rng) @ A.T
    C = np.cov(Gc, rowvar=False)
    P = msqrt(C, -0.5)
    Zc = (Gc - Gc.mean(0)) @ P
    t_white = time.perf_counter() - t0
    Rs, times = {}, {}
    t0 = time.perf_counter(); kr = kessy_R(C); times["Kessy five (total)"] = time.perf_counter() - t0
    Rs.update(kr)
    t0 = time.perf_counter()
    Rs["tri-Q (EQ)"] = polar(cholesky(P, lower=False) @ msqrt(P, -0.5))[0]
    times["tri-Q (EQ)"] = time.perf_counter() - t0
    t0 = time.perf_counter(); Rs["ICA"] = fastica_R(Zc, seed); times["ICA (FastICA)"] = time.perf_counter() - t0
    Rs["ICA oracle"] = polar((P @ A).T)[0]
    Rs["Hadamard"] = hadamard(D) / np.sqrt(D)
    Rs["DCT"] = dct(np.eye(D), norm="ortho", axis=0)
    Rs["random"] = haar(D, rng)
    # out-of-sample noise in the whitened frame, for the kurtosis statistic
    Zf = sources(noise, (20000, D), rng) @ A.T @ P
    stats = {}
    for k, R in Rs.items():
        stats[k] = {"recovery": recovery(R @ P @ A), "mean_exkurt": float(np.mean(exkurt(Zf @ R.T)))}
    S = sources(noise, (T, D), rng)  # optimisation noise, shared by all arms of this seed
    return dict(A=A, H=H, e0=e0, P=P, Rs=Rs, S=S, stats=stats, times=times, t_white=t_white)


def run(probs, rot, rule, lrs, tau=1.0):
    """probs: list of problems (one per batch row); lrs: array (B,). Returns final losses (B,)."""
    H = np.stack([p["H"] for p in probs]); A = np.stack([p["A"] for p in probs])
    P = np.stack([p["P"] for p in probs]); R = np.stack([p["Rs"][rot] for p in probs])
    S = np.stack([p["S"] for p in probs], 1)  # (T, B, D)
    e = np.stack([p["e0"] for p in probs]).copy()
    M = np.einsum("bij,bkj->bik", R, P)        # z = M g, M = R P
    Rt = np.transpose(R, (0, 2, 1))
    v = np.zeros_like(e)
    for t in range(T):
        g = np.einsum("bij,bj->bi", H, e) + np.einsum("bij,bj->bi", A, S[t])
        z = np.einsum("bij,bj->bi", M, g)
        if rule == "none":
            f = z
        elif rule == "sign":
            f = np.sign(z)
        elif rule == "adam":
            v = 0.99 * v + 0.01 * z * z
            f = z / (np.sqrt(v / (1 - 0.99 ** (t + 1))) + 1e-8)
        elif rule == "clip":
            f = np.clip(z, -tau, tau)
        elif rule == "normclip":  # rotation-equivariant: global norm clipping at tau * sqrt(d)
            nz = np.linalg.norm(z, axis=1, keepdims=True)
            f = z * np.minimum(1.0, tau * np.sqrt(D) / np.maximum(nz, 1e-30))
        e = e - (lrs * (1 - t / T))[:, None] * np.einsum("bij,bj->bi", Rt, f)
        if not np.all(np.isfinite(e)):
            e = np.where(np.isfinite(e), e, 1e30)
    return 0.5 * np.einsum("bi,bij,bj->b", e, H, e)


def tune_and_eval(tune_probs, eval_probs, rot, rule):
    nt = len(tune_probs)
    best = None
    for tau in (TAUS if rule == "clip" else NORM_TAUS if rule == "normclip" else [None]):
        batch = [p for p in tune_probs for _ in LRS]
        lrs = np.tile(LRS, nt)
        L = run(batch, rot, rule, lrs, tau if tau else 1.0).reshape(nt, len(LRS))
        score = np.log10(np.where(np.isfinite(L), np.minimum(L, 1e30), 1e30)).mean(0)
        i = int(np.argmin(score))
        if best is None or score[i] < best[0]:
            best = (score[i], i, tau, score.tolist())
    _, i, tau, curve = best
    lr = LRS[i]
    Lev = run(eval_probs, rot, rule, np.full(len(eval_probs), lr), tau if tau else 1.0)
    return dict(lr=float(lr), lr_index=i, interior=bool(0 < i < len(LRS) - 1), tau=tau,
                tune_curve=curve, final=Lev.tolist())


# ---------------------------------------------------------------- Kronecker experiment
KM, KN = 16, 16
K_CAL_KRON = 1000
KRON_ROTS = ["ZCA", "per-mode PCA", "per-mode ICA", "full ICA", "Hadamard x Hadamard", "random x random"]


def ica_modes(Z, seed, sweeps=2):
    """Alternating per-mode FastICA on whitened matrices Z (K, m, n): R_L from columns, R_R from rows."""
    K, m, n = Z.shape
    RL, RR = np.eye(m), np.eye(n)
    for _ in range(sweeps):
        cols = np.einsum("kjl,ml->kmj", Z, RR).reshape(-1, m)  # columns of Z R_R^T
        RL = fastica_R(cols, seed)
        rows = np.einsum("ij,kjl->kil", RL, Z).reshape(-1, n)   # rows of R_L Z
        RR = fastica_R(rows, seed + 1)
    return RL, RR


def make_kron_problem(noise, seed):
    rng = np.random.default_rng(10_000 + seed)
    def side(k):
        U, V = haar(k, rng), haar(k, rng)
        lam = np.logspace(0, 1, k)
        return (U * np.sqrt(lam)) @ V.T
    AL, AR = side(KM), side(KN)
    HL, HR = AL @ AL.T, AR @ AR.T
    E0 = E0_SCALE * rng.standard_normal((KM, KN))
    Gc = np.einsum("ij,jk,kl->il", HL, E0, HR)[None] + np.einsum("ij,kjl,ml->kim", AL,
                                                                 sources(noise, (K_CAL_KRON, KM, KN), rng), AR)
    Gc = Gc - Gc.mean(0)
    CL = np.einsum("kij,klj->il", Gc, Gc) / (K_CAL_KRON * KN)
    CR = np.einsum("kji,kjl->il", Gc, Gc) / (K_CAL_KRON * KM)
    PL, PR = msqrt(CL, -0.5), msqrt(CR, -0.5)
    Z = np.einsum("ij,kjl,lm->kim", PL, Gc, PR)
    c = 1.0 / np.sqrt((Z ** 2).mean())
    PL = PL * c; Z = Z * c
    Rs, times = {}, {}
    Rs["ZCA"] = (np.eye(KM), np.eye(KN))
    wl, UL = np.linalg.eigh(CL); wr, UR = np.linalg.eigh(CR)
    Rs["per-mode PCA"] = (UL.T, UR.T)
    t0 = time.perf_counter(); Rs["per-mode ICA"] = ica_modes(Z, seed); times["per-mode ICA"] = time.perf_counter() - t0
    t0 = time.perf_counter(); Rfull = fastica_R(Z.reshape(K_CAL_KRON, -1), seed, max_iter=200)
    times["full ICA"] = time.perf_counter() - t0
    Rs["full ICA"] = Rfull
    Hd = hadamard(KM) / np.sqrt(KM)
    Rs["Hadamard x Hadamard"] = (Hd, hadamard(KN) / np.sqrt(KN))
    Rs["random x random"] = (haar(KM, rng), haar(KN, rng))
    Afull = np.kron(PL @ AL, PR @ AR)
    Zf = np.einsum("ij,kjl,lm->kim", PL @ AL, sources(noise, (5000, KM, KN), rng), (PR @ AR).T).reshape(5000, -1)
    stats = {}
    for k, R in Rs.items():
        Rf = R if isinstance(R, np.ndarray) else np.kron(R[0], R[1])
        stats[k] = {"recovery": recovery(Rf @ Afull), "mean_exkurt": float(np.mean(exkurt(Zf @ Rf.T)))}
    S = sources(noise, (T, KM, KN), rng)
    return dict(AL=AL, AR=AR, HL=HL, HR=HR, E0=E0, PL=PL, PR=PR, Rs=Rs, S=S, stats=stats, times=times)


def run_kron(probs, rot, rule, lrs, tau=1.0):
    B = len(probs)
    HL = np.stack([p["HL"] for p in probs]); HR = np.stack([p["HR"] for p in probs])
    AL = np.stack([p["AL"] for p in probs]); AR = np.stack([p["AR"] for p in probs])
    PL = np.stack([p["PL"] for p in probs]); PR = np.stack([p["PR"] for p in probs])
    full = rot == "full ICA"
    if full:
        Rf = np.stack([p["Rs"][rot] for p in probs])
    else:
        RL = np.stack([p["Rs"][rot][0] for p in probs]); RR = np.stack([p["Rs"][rot][1] for p in probs])
    S = np.stack([p["S"] for p in probs], 1)
    E = np.stack([p["E0"] for p in probs]).copy()
    v = np.zeros_like(E)
    for t in range(T):
        G = HL @ E @ HR + AL @ S[t] @ np.transpose(AR, (0, 2, 1))
        U = PL @ G @ PR
        if full:
            z = np.einsum("bij,bj->bi", Rf, U.reshape(B, -1)).reshape(B, KM, KN)
        else:
            z = RL @ U @ np.transpose(RR, (0, 2, 1))
        if rule == "none":
            f = z
        elif rule == "sign":
            f = np.sign(z)
        elif rule == "adam":
            v = 0.99 * v + 0.01 * z * z
            f = z / (np.sqrt(v / (1 - 0.99 ** (t + 1))) + 1e-8)
        else:
            f = np.clip(z, -tau, tau)
        if full:
            back = np.einsum("bji,bj->bi", Rf, f.reshape(B, -1)).reshape(B, KM, KN)
        else:
            back = np.transpose(RL, (0, 2, 1)) @ f @ RR
        E = E - (lrs * (1 - t / T))[:, None, None] * back
        if not np.all(np.isfinite(E)):
            E = np.where(np.isfinite(E), E, 1e30)
    return 0.5 * np.einsum("bij,bij->b", HL @ E @ HR, E)


def tune_and_eval_kron(tune_probs, eval_probs, rot, rule):
    nt = len(tune_probs)
    best = None
    for tau in (TAUS if rule == "clip" else [None]):
        batch = [p for p in tune_probs for _ in LRS]
        L = run_kron(batch, rot, rule, np.tile(LRS, nt), tau if tau else 1.0).reshape(nt, len(LRS))
        score = np.log10(np.where(np.isfinite(L), np.minimum(L, 1e30), 1e30)).mean(0)
        i = int(np.argmin(score))
        if best is None or score[i] < best[0]:
            best = (score[i], i, tau, score.tolist())
    _, i, tau, curve = best
    Lev = run_kron(eval_probs, rot, rule, np.full(len(eval_probs), LRS[i]), tau if tau else 1.0)
    return dict(lr=float(LRS[i]), lr_index=i, interior=bool(0 < i < len(LRS) - 1), tau=tau,
                tune_curve=curve, final=Lev.tolist())


def summarize(res, ref_key):
    out = {}
    for k, r in res.items():
        f = np.array(r["final"])
        out[k] = dict(mean=float(f.mean()), sd=float(f.std(ddof=1)))
    return out


def cost_table():
    rng = np.random.default_rng(7)
    rows = {}
    for d in (64, 256):
        A = rng.standard_normal((d, d)) / np.sqrt(d)
        C = A @ A.T + 0.1 * np.eye(d)
        X = sources("ind_t3", (2000, d), rng)
        def tm(fn, reps=5):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
            return float(np.median(ts))
        r = {}
        r["eigh (ZCA, PCA)"] = tm(lambda: np.linalg.eigh(C))
        r["Cholesky"] = tm(lambda: np.linalg.cholesky(C))
        Cor = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
        r["eigh of correlation (ZCA-cor, PCA-cor)"] = tm(lambda: np.linalg.eigh(Cor))
        r["FastICA, 2000 whitened samples"] = tm(lambda: fastica_R(X, 0), reps=1 if d > 64 else 3)
        r["Hadamard / DCT / random (fixed)"] = 0.0
        rows[d] = r
    return rows


def main():
    results = {"config": dict(D=D, T=T, K_CAL=K_CAL, COND=COND, E0_SCALE=E0_SCALE, TUNE_SEEDS=TUNE_SEEDS,
                              EVAL_SEEDS=EVAL_SEEDS, LRS=LRS.tolist(), TAUS=TAUS, KM=KM, KN=KN,
                              K_CAL_KRON=K_CAL_KRON)}
    t_start = time.perf_counter()
    only_kron = os.environ.get("WR_ONLY") == "kron"
    if only_kron:  # rerun the Kronecker part only, keeping the dense results
        with open(os.path.join(OUT, "whitening_rotations.json")) as fh:
            old = json.load(fh)
    dense = {}
    for noise in ([] if only_kron else NOISES):
        tp = [make_problem(noise, s) for s in TUNE_SEEDS]
        ep = [make_problem(noise, s) for s in EVAL_SEEDS]
        arms = {}
        for rot in ROTS:
            for rule in RULES:
                arms[f"{rot}|{rule}"] = tune_and_eval(tp, ep, rot, rule)
        stats = {k: {"recovery_mean": float(np.mean([p["stats"][k]["recovery"] for p in ep])),
                     "exkurt_mean": float(np.mean([p["stats"][k]["mean_exkurt"] for p in ep]))} for k in ROTS}
        times = {k: float(np.median([p["times"][k] for p in ep])) for k in ep[0]["times"]}
        dense[noise] = dict(arms=arms, stats=stats, times=times)
        print(f"[{time.perf_counter() - t_start:7.1f}s] dense {noise} done")
        for rule in RULES:
            line = "  ".join(f"{rot}:{np.mean(arms[f'{rot}|{rule}']['final']):.4g}" for rot in ROTS)
            print(f"   {rule:5s} {line}", flush=True)
    results["dense"] = old["dense"] if only_kron else dense

    kron = {}
    for noise in ["gauss", "ind_t3"]:
        tp = [make_kron_problem(noise, s) for s in TUNE_SEEDS]
        ep = [make_kron_problem(noise, s) for s in EVAL_SEEDS]
        arms = {}
        for rot in KRON_ROTS:
            for rule in RULES:
                arms[f"{rot}|{rule}"] = tune_and_eval_kron(tp, ep, rot, rule)
        stats = {k: {"recovery_mean": float(np.mean([p["stats"][k]["recovery"] for p in ep])),
                     "exkurt_mean": float(np.mean([p["stats"][k]["mean_exkurt"] for p in ep]))} for k in KRON_ROTS}
        times = {k: float(np.median([p["times"][k] for p in ep])) for k in ep[0]["times"]}
        kron[noise] = dict(arms=arms, stats=stats, times=times)
        print(f"[{time.perf_counter() - t_start:7.1f}s] kron {noise} done")
        for rule in RULES:
            line = "  ".join(f"{rot}:{np.mean(arms[f'{rot}|{rule}']['final']):.4g}" for rot in KRON_ROTS)
            print(f"   {rule:5s} {line}", flush=True)
    results["kron"] = kron
    results["cost_seconds"] = old["cost_seconds"] if only_kron else cost_table()
    results["wall_seconds"] = time.perf_counter() - t_start
    with open(os.path.join(OUT, "whitening_rotations.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote whitening_rotations.json")


BG, PS, CMP = "#e8e4df", "#7a3535", "#4c5159"
RULE_STYLE = {"sign": (CMP, "o", "sign"), "adam": ("#a08c7a", "s", "Adam (β₁ = 0)"), "clip": (PS, "D", "clip(τ)")}
NOISE_TITLE = {"gauss": "Gaussian sources", "ellip_t3": "elliptical t₃ (no independent parts)",
               "ind_laplace": "independent Laplace sources", "ind_t3": "independent t₃ sources"}


def paired_log_ratio(arms, rot, rule):
    base = np.log10(np.array(arms[f"{rot}|none"]["final"]))
    x = np.log10(np.array(arms[f"{rot}|{rule}"]["final"])) - base
    return x.mean(), x.std(ddof=1)


def _panel(ax, arms, rots, title, show_y):
    ax.set_facecolor(BG)
    ax.axvline(0, color=PS, lw=1.6, zorder=1)
    for j, rule in enumerate(["sign", "adam", "clip"]):
        c, mk, lab = RULE_STYLE[rule]
        for i, rot in enumerate(rots):
            m, sd = paired_log_ratio(arms, rot, rule)
            y = i + (j - 1) * 0.22
            ax.errorbar(m, y, xerr=sd, fmt=mk, color=c, ms=4.5, lw=1.0, capsize=0, zorder=3,
                        label=lab if i == 0 else None)
    if show_y:
        ax.set_yticks(range(len(rots)))
        ax.set_yticklabels(rots, fontsize=10)
        ax.invert_yaxis()
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_title(title, fontsize=10.5)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.grid(axis="x", color="#cfc8c0", lw=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dense = results["dense"]
    rots = [r for r in ROTS]
    fig, axes = plt.subplots(1, 4, figsize=(7.3, 5.0), sharey=True, facecolor=BG)
    for k, (ax, noise) in enumerate(zip(axes, NOISES)):
        _panel(ax, dense[noise]["arms"], rots, NOISE_TITLE[noise].replace(" (", "\n("), k == 0)
        ax.title.set_text(NOISE_TITLE[noise].replace("sources", "\nsources").replace(" (no", "\n(no"))
    fig.supxlabel("log₁₀(final loss with rule / plain PSGD), paired by seed; left of the red line beats plain PSGD",
                  fontsize=9.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "whitening_rotations.png"), dpi=200, facecolor=BG)
    plt.close(fig)

    kron = results["kron"]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.4), sharey=True, facecolor=BG)
    for k, (ax, noise) in enumerate(zip(axes, ["gauss", "ind_t3"])):
        _panel(ax, kron[noise]["arms"], KRON_ROTS, NOISE_TITLE[noise] + ", 16×16 matrix", k == 0)
    fig.supxlabel("log₁₀(final loss with rule / plain Kronecker PSGD), paired by seed", fontsize=9.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(OUT, "whitening_rotations_kron.png"), dpi=200, facecolor=BG)
    plt.close(fig)

    print("wrote figures")


def normclip_only():
    """Global norm clipping (rotation-equivariant), ZCA frame only, merged as key "normclip"."""
    path = os.path.join(OUT, "whitening_rotations.json")
    with open(path) as fh:
        results = json.load(fh)
    out = {}
    for noise in NOISES:
        tp = [make_problem(noise, s) for s in TUNE_SEEDS]
        ep = [make_problem(noise, s) for s in EVAL_SEEDS]
        out[noise] = tune_and_eval(tp, ep, "ZCA", "normclip")
        f = np.array(out[noise]["final"])
        print(noise, f"{f.mean():.4f} +- {f.std(ddof=1):.4f}", "tau", out[noise]["tau"], flush=True)
    results["normclip"] = out
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    import sys
    if "--normclip" in sys.argv:
        normclip_only()
    elif "--plot" in sys.argv:
        with open(os.path.join(OUT, "whitening_rotations.json")) as fh:
            plot(json.load(fh))
    else:
        main()
        with open(os.path.join(OUT, "whitening_rotations.json")) as fh:
            plot(json.load(fh))
