#!/usr/bin/env python3
"""Fitted Q^T Sigma Q preconditioners (post: "A Diagonal Between Kronecker
Factors"). Newton criterion c(P) = tr(P Sh) + tr(P^{-1} Sv) with
Sh = E[h h^T], h = H v, Sv = E[v v^T], v ~ N(0, I); P = Q^T diag(s) Q with
Q = Q1 (x) Q2. For fixed Q the diagonal is closed form, s_i = sqrt(b_i/a_i),
a = diag(Q Sh Q^T), b = diag(Q^{-T} Sv Q^{-1}), and the reduced criterion is
2 sum_i sqrt(a_i b_i), which is then minimized over Q1, Q2 (dense GL or
upper-triangular) by L-BFGS.

Rows per instance:
  kron         criterion-optimal pure Kronecker K1 (x) K2 (closed-form
               alternation on the same statistics)
  qsq_eig1     one shot: Q = eigenbasis of the Kron fit (orthogonal), s = s*
  qsq_tri1     one shot: Q = Cholesky factors of the Kron fit (upper
               triangular, Li's EQ chart), s = s*
  qsq_sym1     one shot: Q = symmetric square roots of the Kron fit
               (the chart psgd.py's default Q0.5EQ1.5 keeps), s = s*
  qsq_dense    L-BFGS over dense Q1, Q2 from the qsq_eig1 start
  qsq_sym      L-BFGS over symmetric Q1, Q2 from the qsq_sym1 start
  qsq_tri      L-BFGS over upper-triangular Q1, Q2 from the qsq_tri1 start
  oracle       Q = (R1 (x) R2)^T, s = 1/D (cond 1 by construction)
Statistics: exact (Sh = H^2, Sv = I) or empirical from N Gaussian HVP pairs.
Metrics: cond(P^{1/2} H P^{1/2}) and the EXACT-criterion excess
(c_exact(P) - 2 tr H) / (2 tr H) (2 tr H is the unrestricted minimum).

Usage: python exp_trek_qsq_fit.py [--instances 10] [--maxiter 300]
Writes assets/images/trek_qsq_fitted.{json,png}.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize

torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))


# ------------------------------------------------------------------ helpers
def sym_pow_t(M, p):
    w, V = torch.linalg.eigh((M + M.T) / 2)
    w = w.clamp(min=1e-14 * w.max())
    return (V * w ** p) @ V.T


def kron_contract(S4, A1, A2):
    """diag-free contraction: returns X4 with X = (A1 (x) A2) S (A1 (x) A2)^T,
    S given as S4[k, l, k', l'] (row-major Kron index (k, l))."""
    T = torch.einsum("ik,klmn->ilmn", A1, S4)
    T = torch.einsum("jl,ilmn->ijmn", A2, T)
    T = torch.einsum("ijmn,pm->ijpn", T, A1)
    return torch.einsum("ijpn,qn->ijpq", T, A2)


def kron_diag(S4, A1, A2):
    """diag((A1 (x) A2) S (A1 (x) A2)^T) as a d1 x d2 array."""
    T = torch.einsum("ik,klmn->ilmn", A1, S4)
    T = torch.einsum("jl,ilmn->ijmn", A2, T)
    return torch.einsum("ijmn,im,jn->ij", T, A1, A2)


def ab_terms(Sh4, Sv4, Q1, Q2):
    a = kron_diag(Sh4, Q1, Q2)
    Q1i, Q2i = torch.linalg.inv(Q1), torch.linalg.inv(Q2)
    if Sv4 is None:          # Sv = I: diag(Q^{-T} Q^{-1}) = Kron of col norms
        b = torch.outer((Q1i ** 2).sum(0), (Q2i ** 2).sum(0))
    else:
        b = kron_diag(Sv4, Q1i.T, Q2i.T)
    return a, b


def kron_fit(Sh4, Sv4, d1, d2, iters=60):
    """Criterion-optimal K1 (x) K2: alternate K_i = M_i^{-1} # N_i."""
    K1, K2 = torch.eye(d1), torch.eye(d2)

    def gm_inv(M, N):    # solution of K M K = N
        Mh, Mih = sym_pow_t(M, 0.5), sym_pow_t(M, -0.5)
        return Mih @ sym_pow_t(Mh @ N @ Mh, 0.5) @ Mih

    for _ in range(iters):
        M1 = torch.einsum("bdac,cd->ba", Sh4, K2)
        K2i = torch.linalg.inv(K2)
        N1 = (torch.trace(K2i) * torch.eye(d1) if Sv4 is None
              else torch.einsum("bdac,cd->ba", Sv4, K2i))
        K1 = gm_inv((M1 + M1.T) / 2, (N1 + N1.T) / 2)
        M2 = torch.einsum("bdac,ab->dc", Sh4, K1)
        K1i = torch.linalg.inv(K1)
        N2 = (torch.trace(K1i) * torch.eye(d2) if Sv4 is None
              else torch.einsum("bdac,ab->dc", Sv4, K1i))
        K2 = gm_inv((M2 + M2.T) / 2, (N2 + N2.T) / 2)
    return K1, K2


def evaluate(H4, trH, d1, d2, Q1, Q2, s):
    """cond(P^{1/2} H P^{1/2}) and exact-criterion excess for
    P = Q^T diag(s) Q (s as d1 x d2)."""
    X = kron_contract(H4, Q1, Q2).reshape(d1 * d2, d1 * d2)
    sh = s.reshape(-1).sqrt()
    w = torch.linalg.eigvalsh(sh[:, None] * X * sh[None, :])
    cond = float(w.max() / w.min())
    H2diag = kron_diag(torch.einsum("abcd,cdef->abef", H4, H4), Q1, Q2)
    Q1i, Q2i = torch.linalg.inv(Q1), torch.linalg.inv(Q2)
    binv = torch.outer((Q1i ** 2).sum(0), (Q2i ** 2).sum(0))
    crit = float((s * H2diag).sum() + (binv / s).sum())
    return cond, (crit - 2 * trH) / (2 * trH)


def fit_q(Sh4, Sv4, Q1, Q2, mode, maxiter=300):
    """L-BFGS on the reduced criterion 2 sum sqrt(a b) over Q1, Q2.
    mode: 'dense' (GL), 'tri' (upper triangular, Li's EQ chart) or 'sym'
    (symmetric, the chart psgd.py's default Q0.5EQ1.5 maintains)."""
    if mode is True:
        mode = "tri"
    elif mode is False:
        mode = "dense"
    d1, d2 = Q1.shape[0], Q2.shape[0]
    m1 = torch.triu(torch.ones(d1, d1)) if mode == "tri" else torch.ones(d1, d1)
    m2 = torch.triu(torch.ones(d2, d2)) if mode == "tri" else torch.ones(d2, d2)
    sc = [None]

    def shape(x, d, m):
        X = x.reshape(d, d) * m
        return (X + X.T) / 2 if mode == "sym" else X

    def unpack(x):
        x = torch.from_numpy(x)
        return shape(x[:d1 * d1], d1, m1), shape(x[d1 * d1:], d2, m2)

    def f(x):
        xt = torch.from_numpy(x).requires_grad_(True)
        A1 = shape(xt[:d1 * d1], d1, m1)
        A2 = shape(xt[d1 * d1:], d2, m2)
        a, b = ab_terms(Sh4, Sv4, A1, A2)
        val = 2 * (a * b).clamp(min=1e-300).sqrt().sum()
        if sc[0] is None:
            sc[0] = float(val.detach())
        val = val / sc[0]
        g, = torch.autograd.grad(val, xt)
        return float(val), g.numpy().copy()

    x0 = torch.cat([Q1.reshape(-1), Q2.reshape(-1)]).numpy().copy()
    r = minimize(f, x0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-12, ftol=0))
    A1, A2 = unpack(r.x)
    return A1, A2, int(r.nit)


def sigma_star(Sh4, Sv4, Q1, Q2):
    a, b = ab_terms(Sh4, Sv4, Q1, Q2)
    return (b / a).sqrt()


def all_rows(H4, trH, Sh4, Sv4, d1, d2, R1, R2, D, maxiter, which=None):
    out = {}
    K1, K2 = kron_fit(Sh4, Sv4, d1, d2)
    # pure Kron as Q = K^{1/2}, s = 1
    out["kron"] = evaluate(H4, trH, d1, d2, sym_pow_t(K1, 0.5),
                           sym_pow_t(K2, 0.5), torch.ones(d1, d2))
    w1, U1 = torch.linalg.eigh(K1)
    w2, U2 = torch.linalg.eigh(K2)
    Qe1, Qe2 = U1.T.contiguous(), U2.T.contiguous()
    out["qsq_eig1"] = evaluate(H4, trH, d1, d2, Qe1, Qe2,
                               sigma_star(Sh4, Sv4, Qe1, Qe2))
    Qt1 = torch.linalg.cholesky(K1).T.contiguous()   # K = R^T R, R upper
    Qt2 = torch.linalg.cholesky(K2).T.contiguous()
    out["qsq_tri1"] = evaluate(H4, trH, d1, d2, Qt1, Qt2,
                               sigma_star(Sh4, Sv4, Qt1, Qt2))
    nits = {}
    Qs1, Qs2 = sym_pow_t(K1, 0.5), sym_pow_t(K2, 0.5)
    out["qsq_sym1"] = evaluate(H4, trH, d1, d2, Qs1, Qs2,
                               sigma_star(Sh4, Sv4, Qs1, Qs2))
    A1, A2, nits["sym"] = fit_q(Sh4, Sv4, Qs1, Qs2, "sym", maxiter)
    out["qsq_sym"] = evaluate(H4, trH, d1, d2, A1, A2,
                              sigma_star(Sh4, Sv4, A1, A2))
    A1, A2, nits["dense"] = fit_q(Sh4, Sv4, Qe1, Qe2, False, maxiter)
    out["qsq_dense"] = evaluate(H4, trH, d1, d2, A1, A2,
                                sigma_star(Sh4, Sv4, A1, A2))
    A1, A2, nits["tri"] = fit_q(Sh4, Sv4, Qt1, Qt2, True, maxiter)
    out["qsq_tri"] = evaluate(H4, trH, d1, d2, A1, A2,
                              sigma_star(Sh4, Sv4, A1, A2))
    if R1 is not None:
        out["oracle"] = evaluate(H4, trH, d1, d2, R1.T.contiguous(),
                                 R2.T.contiguous(),
                                 (1.0 / D).reshape(d1, d2))
    else:   # not a Kron-basis Hessian: P = H^{-1} has cond 1 but is not
        out["oracle"] = (float("nan"), float("nan"))   # QSQ-representable
    return out, nits


def make_instance(d1, d2, kind, seed, cond=100.0):
    g = np.random.default_rng(seed)
    R1 = np.linalg.qr(g.standard_normal((d1, d1)))[0]
    R2 = np.linalg.qr(g.standard_normal((d2, d2)))[0]
    n = d1 * d2
    if kind == "shuffled":
        D = np.logspace(0, np.log10(cond), n)
        g.shuffle(D)
    elif kind == "block":
        # piecewise-constant non-Kron spectrum: the (i, j) Kron index grid is
        # cut into 4 x 4 blocks, each block gets a level from
        # logspace(0, log10 cond, 16) in random order, times a 5% log-normal
        # per-coordinate jitter
        lev = np.logspace(0, np.log10(cond), 16)
        g.shuffle(lev)
        bi = (np.arange(d1) * 4) // d1
        bj = (np.arange(d2) * 4) // d2
        D = lev[(bi[:, None] * 4 + bj[None, :]).reshape(-1)]
        D = D * np.exp(0.05 * g.standard_normal(n))
    elif kind == "near_kron":
        # Kron spectrum times a log-normal per-coordinate perturbation
        # (sd 0.5 in natural-log units), rescaled to the same log-range
        base = np.add.outer(np.linspace(0, 1, d1), np.linspace(0, 1, d2))
        base = base.reshape(-1) + 0.5 * g.standard_normal(n) / np.log(cond)
        base = (base - base.min()) / (base.max() - base.min())
        D = cond ** base
    else:
        raise ValueError(kind)
    D = D / D.mean()
    return (torch.from_numpy(R1), torch.from_numpy(R2), torch.from_numpy(D))


def trained_layer_hessian(d1, d2, seed, cond=100.0, S=4096, steps=2000):
    """Gauss-Newton Hessian of a TRAINED layer. Student: y = V tanh(W x),
    W in R^{d1 x d2} (the layer), V in R^{10 x d1}; inputs x ~ N(0, Sx) with
    a decaying spectrum; targets from a random teacher of the same form plus
    noise. W and V are trained with Adam (lr 3e-3, 2000 full-batch steps);
    then H = (1/S) sum_s J_s^T J_s with J_s = d y_s / d vec_row(W). H is
    rescaled to mean eigenvalue 1 and, if its condition number exceeds
    `cond`, damped by a multiple of I to exactly `cond`. Not a
    Kron-basis Hessian, so the QSQ oracle row does not apply."""
    g = torch.Generator().manual_seed(seed)
    Ux = torch.linalg.qr(torch.randn(d2, d2, generator=g))[0]
    sx = torch.logspace(0, -1.5, d2)
    X = (torch.randn(S, d2, generator=g) * sx.sqrt()) @ Ux.T
    Wt = torch.randn(d1, d2, generator=g) / d2 ** 0.5
    Vt = torch.randn(10, d1, generator=g) / d1 ** 0.5
    Y = torch.tanh(X @ Wt.T * 3) @ Vt.T + 0.05 * torch.randn(S, 10, generator=g)
    W = (torch.randn(d1, d2, generator=g) / d2 ** 0.5).requires_grad_(True)
    V = (torch.randn(10, d1, generator=g) / d1 ** 0.5).requires_grad_(True)
    opt = torch.optim.Adam([W, V], lr=3e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((torch.tanh(X @ W.T) @ V.T - Y) ** 2).mean()
        loss.backward()
        opt.step()
    W, V = W.detach(), V.detach()
    tp = 1 - torch.tanh(X @ W.T) ** 2                  # S x d1
    n = d1 * d2
    H = torch.zeros(n, n)
    for c in range(0, S, 512):
        # J[s, k, a*d2 + b] = V[k, a] tp[s, a] x[s, b]
        Jc = torch.einsum("ka,sa,sb->skab", V, tp[c:c + 512],
                          X[c:c + 512]).reshape(-1, n)
        H += Jc.T @ Jc
    H = H / S
    H = (H + H.T) / 2
    w = torch.linalg.eigvalsh(H)
    if w.max() / w.min() > cond:
        lam = (w.max() - cond * w.min()) / (cond - 1)
        H = H + lam * torch.eye(n)
    H = H / torch.linalg.eigvalsh(H).mean()
    return H, float(loss)


def stats_from_pairs(H, n, N, gen, chunk=10_000):
    Sh = torch.zeros(n, n)
    Sv = torch.zeros(n, n)
    done = 0
    while done < N:
        c = min(chunk, N - done)
        V = torch.randn(n, c, generator=gen)
        HV = H @ V
        Sh += HV @ HV.T
        Sv += V @ V.T
        done += c
    return Sh / N, Sv / N


_W = {"fn": None}


def _wcall(t):
    return _W["fn"](*t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--shapes", default="32x32,16x64")
    ap.add_argument("--kinds", default="shuffled,block,trained")
    ap.add_argument("--Ns", default="exact,1000,10000,100000")
    ap.add_argument("--tag", default="trek_qsq_fitted")
    args = ap.parse_args()
    shapes = [tuple(int(t) for t in s.split("x")) for s in args.shapes.split(",")]
    kinds = args.kinds.split(",")
    Ns = args.Ns.split(",")
    tasks = [(d1, d2, kind, inst) for (d1, d2) in shapes for kind in kinds
             for inst in range(args.instances)]
    t0 = time.time()

    def work(d1, d2, kind, inst):
        torch.set_num_threads(1)
        n = d1 * d2
        if kind == "trained":
            H, tl = trained_layer_hessian(d1, d2, seed=1000 + inst)
            R1 = R2 = D = None
        else:
            R1, R2, D = make_instance(d1, d2, kind, seed=1000 + inst)
            Rk = torch.kron(R1, R2)
            H = (Rk * D) @ Rk.T
            H = (H + H.T) / 2
        H4 = H.reshape(d1, d2, d1, d2)
        trH = float(torch.trace(H))
        gen = torch.Generator().manual_seed(5000 + inst)
        res = {}
        for N in Ns:
            if N == "exact":
                Sh4, Sv4 = (H @ H).reshape(d1, d2, d1, d2), None
            else:
                Sh, Sv = stats_from_pairs(H, n, int(N), gen)
                Sh4 = Sh.reshape(d1, d2, d1, d2)
                Sv4 = Sv.reshape(d1, d2, d1, d2)
            rows, nits = all_rows(H4, trH, Sh4, Sv4, d1, d2, R1, R2, D,
                                  args.maxiter)
            res[N] = dict(instance=inst, nits=nits,
                          **{k: dict(cond=v[0], crit_excess=v[1])
                             for k, v in rows.items()})
            print(f"{d1}x{d2}/{kind} inst {inst} N={N}: " + ", ".join(
                f"{k} {v[0]:.3g}" for k, v in rows.items())
                + f"  nits {nits}  [{time.time() - t0:.0f}s]", flush=True)
        return res

    import multiprocessing as mp
    nproc = int(os.environ.get("QSQ_PROCS", "1"))
    _W["fn"] = work
    if nproc > 1:
        with mp.get_context("fork").Pool(nproc) as pool:
            outs = pool.map(_wcall, tasks, chunksize=1)
    else:
        outs = [work(*t) for t in tasks]
    results = {}
    for (d1, d2, kind, inst), res in zip(tasks, outs):
        key = f"{d1}x{d2}/{kind}"
        results.setdefault(key, {N: [] for N in Ns})
        for N in Ns:
            results[key][N].append(res[N])
    summary = {}
    rows_order = ["kron", "qsq_eig1", "qsq_tri1", "qsq_sym1", "qsq_dense",
                  "qsq_tri", "qsq_sym", "oracle"]
    for key, byN in results.items():
        summary[key] = {}
        for N, lst in byN.items():
            summary[key][N] = {}
            for r in rows_order:
                c = np.array([x[r]["cond"] for x in lst])
                e = np.array([x[r]["crit_excess"] for x in lst])
                summary[key][N][r] = dict(
                    cond_median=float(np.median(c)),
                    cond_q25=float(np.quantile(c, 0.25)),
                    cond_q75=float(np.quantile(c, 0.75)),
                    excess_median=float(np.median(e)),
                    excess_q25=float(np.quantile(e, 0.25)),
                    excess_q75=float(np.quantile(e, 0.75)))
    out = dict(protocol=dict(
        shapes=shapes, kinds=kinds, Ns=Ns, instances=args.instances,
        cond_H=100.0, instance_seed="1000+i", pair_seed="5000+i",
        maxiter=args.maxiter, criterion="Newton: Sh = E[hh^T], h = Hv; "
        "Sv = E[vv^T] (I when exact)",
        block="4x4 blocks of the Kron index grid, levels logspace(0,2,16) "
              "shuffled, 5% log-normal jitter",
        trained="GN Hessian of a trained tanh layer (see "
                "trained_layer_hessian), damped to cond <= 100; no oracle"),
        summary=summary, per_instance=results)
    p = os.path.join(OUT, f"{args.tag}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {p}")
    figure(summary, Ns, args.tag)


def figure_from_json(tag="trek_qsq_fitted"):
    with open(os.path.join(OUT, f"{tag}.json")) as f:
        d = json.load(f)
    figure(d["summary"], d["protocol"]["Ns"], tag)


def figure(summary, Ns, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_BG, C_TEXT = "#e8e4df", "#12151a"
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG,
        "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9",
        "grid.alpha": 0.5, "font.family": "sans-serif", "font.size": 12.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 180})
    rows = [("kron", "criterion-optimal Kron", "#4c5159", "o"),
            ("qsq_tri1", r"$Q^\top\Sigma Q$, triangular $Q$, one shot",
             "#8a6f4d", "v"),
            ("qsq_tri", r"$Q^\top\Sigma Q$, triangular $Q$, fitted",
             "#8a6f4d", "s"),
            ("qsq_sym", r"$Q^\top\Sigma Q$, symmetric $Q$, fitted",
             "#9b8ba5", "P"),
            ("qsq_eig1", r"$Q^\top\Sigma Q$, eigenbasis $Q$, one shot",
             "#a05656", "^"),
            ("qsq_dense", r"$Q^\top\Sigma Q$, dense $Q$, fitted",
             "#7a3535", "D")]
    keys = list(summary)
    ncol = min(3, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow + 0.6),
                             sharey=True, squeeze=False)
    axes = axes.ravel()
    xs = np.arange(len(Ns))
    for ax, key in zip(axes, keys):
        for j, (r, lab, col, mk) in enumerate(rows):
            med = [summary[key][N][r]["cond_median"] for N in Ns]
            lo = [summary[key][N][r]["cond_q25"] for N in Ns]
            hi = [summary[key][N][r]["cond_q75"] for N in Ns]
            off = (j - 2.5) * 0.07
            med, lo, hi = map(np.array, (med, lo, hi))
            # exact statistics drawn unconnected from the finite-N points
            ax.errorbar(xs[:1] + off, med[:1],
                        yerr=[np.maximum(med[:1] - lo[:1], 0),
                              np.maximum(hi[:1] - med[:1], 0)],
                        color=col, marker=mk, ms=4.5, lw=0, elinewidth=1.4,
                        capsize=2)
            ax.errorbar(xs[1:] + off, med[1:],
                        yerr=[np.maximum(med[1:] - lo[1:], 0),
                              np.maximum(hi[1:] - med[1:], 0)],
                        color=col, marker=mk, ms=4.5, lw=1.4, capsize=2,
                        label=lab if ax is axes[0] else None)
        ax.axhline(100, color="#b3a48f", lw=1.2, ls=":")
        ax.axhline(1, color="#7a3535", lw=1.0, ls="--")
        ax.set_xticks(xs)
        ax.set_xticklabels([("exact" if N == "exact" else
                             f"$10^{{{int(np.log10(int(N)))}}}$") for N in Ns])
        ax.set_yscale("log")
        ax.set_ylim(0.7, 400)
        ax.set_title(key.replace("/", ", ").replace("_", "-"), fontsize=13)
        ax.set_xlabel("statistics (HVP pairs)")
    for ax in axes[len(keys):]:
        ax.axis("off")
    for k in range(0, len(keys), ncol):
        axes[k].set_ylabel("cond$(P^{1/2}HP^{1/2})$\n(median, IQR)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False,
               fontsize=12, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    p = os.path.join(OUT, f"{tag}.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    if "--plot" in sys.argv:   # plot-only from the saved JSON
        figure_from_json()
    else:
        main()
