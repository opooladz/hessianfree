#!/usr/bin/env python3
"""Off-range energy and the power dial, for "Suffix Whitening is Whitening Squared".

E2b (python ... e2)  -- the E2 rerun with a realistic off-range source.
    Layer-1 gradients G = delta x^T of a network x -> W1 -> phi1 -> W2 -> phi2 -> W3,
    delta = J_s(x)^T e, J_s(x) = W3 D2(x) W2 D1(x), D_k = diag(phi_k'(.)), white output
    errors e.  W2 is a bottleneck (d2 < d1), so every per-sample Jacobian has a kernel of
    dimension d1 - d2, but D1(x) moves that kernel from sample to sample and the averaged
    metric S = E[J_s^T J_s] is full rank with d1 - d2 weak directions ("suffix-weak
    subspace", the bottom d1 - d2 eigenvectors of S estimated from 200k samples).
      prefixes:  phi1(z) = (1 - alpha) z + alpha GELU(z), phi2 = tanh, alpha in {0, 0.05,
                 0.2, 1}.  alpha = 0: the kernel ker(W2) is shared by every sample -- the
                 on-model control, where the theory says the fraction is 0.  alpha > 0:
                 per-sample kernels move, more as alpha grows.
    The factor is fitted from m per-sample gradients (S_hat = mean delta delta^T, "samples
    per refresh"), and the step operator is T = (S_hat + lam I)^{-p/2}, lam = rel x
    lambda_max(S_hat).  Reported: the expected fraction of per-sample step energy in the
    suffix-weak subspace, tr(Pi T S T)/tr(T S T) (exact in the population S), for
    p in {1, 1.5, 2}, rel in {2^-12, 2^-8, 2^-4}, m in M_GRID (+ m = infinity: S_hat = S),
    8 network seeds; plus the isotropic off-model reference of the original E2.
    -> assets/images/suffix_offrange.{json,png}

DIAL (python ... dial)  -- the power dial at optimizer level.
    Teacher-student regression with the same bottlenecked architecture (32 -> 64 -> GELU
    -> 16 -> tanh -> 8; teacher of the same shape, label noise 0.1, fresh batches of 64,
    3000 steps).  Every matrix is preconditioned by psgd.py's Kron whitening with
    max_skew = inf (dense (x) dense; Q0.5EQ1.5 updates of the shipped function, whitening
    the gradient, lr_preconditioner 0.1, betaL 0.9, psgd damping 1e-9, momentum 0.9 on the
    gradient, update RMS clipped at 1 as in KronWhiten).  The step applies, per factor,
    T_i = (S_i + rel*lambda_max(S_i) I)^{-p/2} with S_i = P_i^{-2} read off the fitted
    P_i = Q_i^T Q_i (so p = 1, rel -> 0 is psgd.py's own step).  p in {1, 1.5, 2},
    rel in {2^-12, 2^-8, 2^-4}, plus psgd.py's unmodified step as a reference.  The
    parameter learning rate is selected per (p, rel) on a 5-point half-decade grid on
    seed 100 (extended if the best point is on an edge), and final test loss is reported
    on seeds 0-2.  Also recorded: the fraction of W1's update energy in the bottom
    (d1 - d2) eigenspace of the fitted left factor S_L = P_L^{-2}, averaged over steps
    500-3000.
    -> assets/images/suffix_power_dial.{json,png}
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
torch.set_num_threads(2)

C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM = "#7a3535", "#4c5159", "#9299a3", "#b8a06a"
POWERS = [1.0, 1.5, 2.0]
RELS = [2.0 ** -12, 2.0 ** -8, 2.0 ** -4]


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG,
        "axes.edgecolor": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "text.color": C_TEXT, "font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#c9c3bb", "grid.linewidth": 0.6,
        "figure.dpi": 150, "savefig.dpi": 220,
    })
    return plt


def gelu(z):
    return 0.5 * z * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3)))


def gelu_prime(z):
    t = np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3))
    return 0.5 * (1 + t) + 0.5 * z * (1 - t ** 2) * math.sqrt(2 / math.pi) * (1 + 3 * 0.044715 * z ** 2)


# ---------------------------------------------------------------- E2b
D0, D1, D2, D3 = 32, 64, 16, 8
M_GRID = [16, 32, 64, 128, 256, 1024, 4096]
KINDS = {"linear": 0.0, "gelu-mix 0.05": 0.05, "gelu-mix 0.2": 0.2, "gelu": 1.0}


def deltas(g, W1, W2, W3, n, kind):
    """per-sample backpropagated errors delta = J_s(x)^T e at layer 1's output, shape (n, D1)."""
    x = g.standard_normal((n, D0))
    h1 = x @ W1.T
    alpha = KINDS[kind]                  # phi1(z) = (1 - alpha) z + alpha GELU(z)
    a1, d1 = (1 - alpha) * h1 + alpha * gelu(h1), (1 - alpha) + alpha * gelu_prime(h1)
    h2 = a1 @ W2.T
    d2 = 1 - np.tanh(h2) ** 2
    e = g.standard_normal((n, D3))
    back = ((e @ W3) * d2) @ W2          # (n, D1): e^T W3 D2 W2
    return back * d1


def sym_pow(M, p):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return (V * np.maximum(w, 0) ** p) @ V.T, w, V


def e2():
    res = {"protocol": __doc__.split("DIAL")[0].strip(), "m_grid": M_GRID, "powers": POWERS, "rels": RELS, "seeds": list(range(8)),
           "rows": []}
    for kind in KINDS:
        for seed in range(8):
            g = np.random.default_rng(700 + seed)
            W1 = g.standard_normal((D1, D0)) / math.sqrt(D0)
            W2 = g.standard_normal((D2, D1)) / math.sqrt(D1)
            W3 = g.standard_normal((D3, D2)) / math.sqrt(D2)
            big = np.concatenate([deltas(g, W1, W2, W3, 50_000, kind) for _ in range(4)])
            S = big.T @ big / len(big)
            w, V = np.linalg.eigh(S)
            Pi = V[:, :D1 - D2] @ V[:, :D1 - D2].T
            weak_share = float(w[:D1 - D2].sum() / w.sum())
            row = {"kind": kind, "seed": seed, "weak_eig_share": weak_share, "weak_over_max": float(w[D1 - D2 - 1] / w[-1]),
                   "frac": {}}
            for m in M_GRID + ["inf"]:
                for rep in range(5 if m != "inf" else 1):
                    if m == "inf":
                        Sh = S
                    else:
                        dl = deltas(g, W1, W2, W3, m, kind)
                        Sh = dl.T @ dl / m
                    ws, Vs = np.linalg.eigh(0.5 * (Sh + Sh.T))
                    ws = np.maximum(ws, 0)
                    for p in POWERS:
                        for rel in RELS:
                            lam = rel * ws.max()
                            T = (Vs * (ws + lam) ** (-p / 2)) @ Vs.T
                            TST = T @ S @ T
                            f = float(np.trace(Pi @ TST) / np.trace(TST))
                            row["frac"].setdefault(f"{m}|{p:g}|{rel:g}", []).append(f)
            # isotropic off-model reference (original E2, but on this S's weak subspace with the exact factor)
            for p in POWERS:
                for rel in RELS:
                    lam = rel * w.max()
                    wp = (w + lam) ** (-p / 2)
                    row["frac"][f"iso|{p:g}|{rel:g}"] = [float((wp[:D1 - D2] ** 2).sum() / (wp ** 2).sum())]
            res["rows"].append(row)
            print(f"e2 {kind} seed {seed}: weak share {weak_share:.2e}, weak/max {row['weak_over_max']:.2e}", flush=True)
    summ = {}
    for kind in KINDS:
        rows = [r for r in res["rows"] if r["kind"] == kind]
        summ[kind] = {"weak_eig_share_mean": float(np.mean([r["weak_eig_share"] for r in rows])),
                      "weak_over_max_mean": float(np.mean([r["weak_over_max"] for r in rows]))}
        for key in rows[0]["frac"]:
            per_seed = [np.mean(r["frac"][key]) for r in rows]
            summ[kind][key] = {"mean": float(np.mean(per_seed)), "sd": float(np.std(per_seed, ddof=1))}
    res["summary"] = summ
    json.dump(res, open(os.path.join(OUT, "suffix_offrange.json"), "w"), indent=1)
    for kind in summ:
        for rel in RELS:
            print(kind, f"rel 2^{int(round(math.log2(rel)))}", {p: [round(summ[kind][f'{m}|{p:g}|{rel:g}']['mean'], 4) for m in M_GRID + ['inf', 'iso']] for p in POWERS})
        print(kind, "weak share", summ[kind]["weak_eig_share_mean"], "weak/max", summ[kind]["weak_over_max_mean"])
    plot_e2(summ)


def plot_e2(summ):
    plt = style()
    fs = 11.5   # legible at the blog's ~730 px column (figure is 10.5 in wide)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharey=True)
    xs = M_GRID + [16384]
    rel = 2.0 ** -8
    for ax, kind in zip(axes, ("gelu-mix 0.05", "gelu-mix 0.2", "gelu")):
        for p, col in zip(POWERS, (C_MUON, C_ADAM, C_PSGD)):
            ys = [summ[kind][f"{m}|{p:g}|{rel:g}"]["mean"] for m in M_GRID + ["inf"]]
            sds = [summ[kind][f"{m}|{p:g}|{rel:g}"]["sd"] for m in M_GRID + ["inf"]]
            ax.errorbar(xs, ys, yerr=sds, color=col, marker="o", ms=4, lw=1.6, capsize=2, label=f"step, p = {p:g}")
            ax.axhline(summ[kind][f"iso|{p:g}|{rel:g}"]["mean"], color=col, lw=0.9, ls=":")
        ax.axhline(summ[kind]["weak_eig_share_mean"], color=C_TEXT, lw=1.2, ls="--", label="raw gradient (no preconditioner)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(m) for m in M_GRID] + ["∞"], fontsize=fs - 1, rotation=45)
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.tick_params(axis="y", labelsize=fs)
        ax.set_xlabel("per-sample gradients\nper refresh (m)", fontsize=fs)
        ax.set_title(f"$\\alpha={KINDS[kind]:g}$", fontsize=fs + 1)
        ax.grid(True, which="both", alpha=0.4)
    axes[0].set_ylabel("energy fraction in the weak subspace\n(rel. damping $2^{-8}$)", fontsize=fs)
    fig.suptitle("prefix $\\phi_1=(1-\\alpha)z+\\alpha\\,$GELU$(z)$", fontsize=fs + 1.5)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=fs, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "suffix_offrange.png"), bbox_inches="tight")
    print("saved suffix_offrange.png")


def e2fig():
    """Plot-only: redraw suffix_offrange.png from the saved JSON summary."""
    plot_e2(json.load(open(os.path.join(OUT, "suffix_offrange.json")))["summary"])


# ---------------------------------------------------------------- DIAL
import psgd as li  # noqa: E402

LR_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
STEPS, BATCH, NOISE = 3000, 64, 0.1


class Net(torch.nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.W1 = torch.nn.Parameter(torch.randn(D1, D0, generator=gen, dtype=torch.float64) / math.sqrt(D0))
        self.W2 = torch.nn.Parameter(torch.randn(D2, D1, generator=gen, dtype=torch.float64) / math.sqrt(D1))
        self.W3 = torch.nn.Parameter(torch.randn(D3, D2, generator=gen, dtype=torch.float64) / math.sqrt(D2))

    def forward(self, x):
        return torch.tanh(torch.nn.functional.gelu(x @ self.W1.T, approximate="tanh") @ self.W2.T) @ self.W3.T


def run_dial(p, rel, lr, seed, reference=False):
    gen = torch.Generator().manual_seed(seed)
    teacher = Net(torch.Generator().manual_seed(10_000 + seed))
    with torch.no_grad():
        for W in teacher.parameters():
            W.mul_(2.0)                       # a teacher with more curvature than the student's init
    student = Net(gen)
    params = list(student.parameters())
    torch.manual_seed(seed)
    QLs = [li.init_kron(torch.zeros_like(W), 1.0, float("inf"), float("inf"), "Q0.5EQ1.5") for W in params]
    ms = [torch.zeros_like(W) for W in params]
    xt = torch.randn(4096, D0, generator=torch.Generator().manual_seed(99_000 + seed), dtype=torch.float64)
    with torch.no_grad():
        yt = teacher(xt)
    fracs = []
    nparam = sum(W.numel() for W in params)
    for t in range(STEPS):
        x = torch.randn(BATCH, D0, generator=gen, dtype=torch.float64)
        with torch.no_grad():
            y = teacher(x) + NOISE * torch.randn(BATCH, D3, generator=gen, dtype=torch.float64)
        loss = 0.5 * ((student(x) - y) ** 2).sum(1).mean()
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            beta = min(t / (1 + t), 0.9)
            for m, g in zip(ms, grads):
                m.mul_(beta).add_(g, alpha=1 - beta)
            for (QL, exprs), g in zip(QLs, grads):
                li.update_precond_kron_whiten_q0p5eq1p5(QL, exprs, g, lr=0.1, betaL=0.9, damping=1e-9)
            ups = []
            for (QL, exprs), m in zip(QLs, ms):
                if reference:
                    ups.append(li.precond_grad_kron(QL, exprs, m))
                    continue
                Ts = []
                for q in QL[0]:
                    P = q.T @ q
                    pw, V = torch.linalg.eigh(0.5 * (P + P.T))
                    s = pw.clamp_min(1e-30) ** -2                  # S_i = P_i^{-2}
                    Ts.append((V * (s + rel * s.max()) ** (-p / 2)) @ V.T)
                ups.append(Ts[0] @ m @ Ts[1])
            amp = torch.sqrt(sum((u * u).sum() for u in ups) / nparam)
            step = lr * (1.0 if amp <= 1.0 else 1.0 / amp)
            if t >= 500 and t % 50 == 0:
                q1 = QLs[0][0][0][0]
                P = q1.T @ q1
                pw, V = torch.linalg.eigh(0.5 * (P + P.T))       # ascending P = descending S: weak S at the top of P
                Vw = V[:, -(D1 - D2):]
                u = ups[0]
                fracs.append(float((Vw.T @ u).pow(2).sum() / u.pow(2).sum()))
            for W, u in zip(params, ups):
                W.sub_(step * u)
            if not torch.isfinite(loss):
                return float("inf"), float("nan")
    with torch.no_grad():
        test = float(0.5 * ((student(xt) - yt) ** 2).sum(1).mean())
    return test, float(np.mean(fracs)) if fracs else float("nan")


def dial():
    path = os.path.join(OUT, "suffix_power_dial.json")
    J = json.load(open(path)) if os.path.exists(path) else {"runs": {}}

    def run(p, rel, lr, seed, ref=False):
        key = f"{'ref' if ref else f'{p:g}|{rel:g}'}|lr={lr:g}|seed={seed}"
        if key not in J["runs"]:
            t0 = time.time()
            J["runs"][key] = run_dial(p, rel, lr, seed, ref)
            json.dump(J, open(path, "w"))
            print(f"dial {key}: test {J['runs'][key][0]:.5f}, weak frac {J['runs'][key][1]:.3f} ({time.time()-t0:.0f}s)", flush=True)
        return J["runs"][key]

    cells = [(p, rel, False) for p in POWERS for rel in RELS] + [(1.0, 0.0, True)]
    sel = {}
    for p, rel, ref in cells:
        vals = {lr: run(p, rel, lr, 100, ref)[0] for lr in LR_GRID}
        while True:
            best = min(vals, key=lambda k: vals[k] if np.isfinite(vals[k]) else 1e9)
            if best == min(vals):
                nxt = float(f"{best / (10 / 3 if f'{best:g}'.startswith('1') else 3):.0e}")
            elif best == max(vals):
                nxt = float(f"{best * (10 / 3 if f'{best:g}'.startswith('3') else 3):.0e}")
            else:
                break
            vals[nxt] = run(p, rel, nxt, 100, ref)[0]
        ck = "psgd.py (reference)" if ref else f"p={p:g}|rel={rel:g}"
        out = [run(p, rel, best, s, ref) for s in (0, 1, 2)]
        tl = np.array([o[0] for o in out])
        fr = np.array([o[1] for o in out])
        sel[ck] = {"p": p, "rel": rel, "lr": best, "selection_seed100": {f"{k:g}": v for k, v in sorted(vals.items())},
                   "test_mean": float(tl.mean()), "test_sd": float(tl.std(ddof=1)), "tests": tl.tolist(),
                   "weak_frac_mean": float(fr.mean()), "weak_frac_sd": float(fr.std(ddof=1))}
        print(f"{ck:22s} lr {best:g}: test {tl.mean():.5f} ± {tl.std(ddof=1):.5f}, weak frac {fr.mean():.3f}", flush=True)
    J["selected"] = sel
    J["protocol"] = __doc__.split("DIAL (python ... dial)")[1].strip()
    J["lr_grid"] = LR_GRID
    json.dump(J, open(path, "w"), indent=0)
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for k, (rel, col) in enumerate(zip(RELS, (C_PSGD, C_ADAM, C_MUON))):
        xs = np.arange(len(POWERS)) + (k - 1) * 0.22
        for ax, field in zip(axes, ("test", "weak_frac")):
            ys = [sel[f"p={p:g}|rel={rel:g}"][f"{field}_mean"] for p in POWERS]
            es = [sel[f"p={p:g}|rel={rel:g}"][f"{field}_sd"] for p in POWERS]
            ax.errorbar(xs, ys, yerr=es, fmt="o", color=col, capsize=3, label=f"relative damping $2^{{{int(round(math.log2(rel)))}}}$")
    r = sel["psgd.py (reference)"]
    axes[0].axhline(r["test_mean"], color=C_TEXT, lw=0.9, ls="--", label="psgd.py's own step (p = 1)")
    axes[1].axhline(r["weak_frac_mean"], color=C_TEXT, lw=0.9, ls="--")
    for ax in axes:
        ax.set_xticks(range(len(POWERS)))
        ax.set_xticklabels([f"p = {p:g}" for p in POWERS])
        ax.grid(True, alpha=0.4)
    axes[0].set_ylabel("final test loss (3 seeds, mean ± sd)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("W1 update energy in the fitted weak subspace")
    axes[0].set_title("teacher-student, Kron PSGD (dense⊗dense), step $T_i=(S_i+\\lambda)^{-p/2}$", fontsize=10)
    axes[1].set_title("fraction of W1's step in the bottom 48 directions of the fitted $S_L$", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "suffix_power_dial.png"), bbox_inches="tight")
    print("saved suffix_power_dial.png")


if __name__ == "__main__":
    {"e2": e2, "e2fig": e2fig, "dial": dial}[sys.argv[1]]()
