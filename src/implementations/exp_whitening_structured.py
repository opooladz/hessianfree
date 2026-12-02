#!/usr/bin/env python3
"""Cheap rotations for "Whitening Up to a Rotation": block-diagonal, BOFT-style butterfly and Monarch
orthogonal matrices fitted to (a) the ICA contrast after whitening and (b) the PCA basis before whitening
(SOAP placement), on the same noisy quadratic as exp_whitening_rotations.py (d = 64, blocks of b = 8).

Structures (each stage is block-diagonal in a permuted index order; blocks = indices that differ only in
the listed bits of their 6-bit index, parameterised by exp of a skew-symmetric block):
  block-diag(8):  bits {0,1,2}                        -- 1 stage, 8 MACs/element, 224 angles
  BOFT-style(2,8): bits {0,1,2}, {1,2,3}              -- butterfly-style, shift one bit per stage
  BOFT-style(4,8): bits {0,1,2}, {1,2,3}, {2,3,4}, {3,4,5}
  Monarch(8):     bits {0,1,2}, {3,4,5}               -- two block stages around a stride permutation
The butterfly permutation here is a simplified version of BOFT's (Liu et al., 2023); see the post.

Fits:
  ICA:  minimise mean_i E[log cosh((R z)_i)] over the structure on the whitened calibration window
        (super-Gaussian sources), started at the identity.
  PCA:  minimise sum_i sqrt((R C R^T)_ii), which is Li's criterion for P = R^T diag(.)R with the optimal diagonal;
        the dense minimiser is the eigenbasis.

Run (after exp_whitening_rotations.py; merges key "structured" into whitening_rotations.json):
  uv run --no-project --with numpy --with torch --with scikit-learn --with scipy --with matplotlib==3.11.0 \
      python src/implementations/exp_whitening_structured.py
"""
import json
import os
import time

import numpy as np
import torch

import exp_whitening_rotations as E

torch.set_default_dtype(torch.float64)
D, BITS = 64, 6
STRUCTS = {
    "block-diag(8)": [(0, 1, 2)],
    "BOFT-style(2,8)": [(0, 1, 2), (1, 2, 3)],
    "BOFT-style(4,8)": [(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)],
    "Monarch(8)": [(0, 1, 2), (3, 4, 5)],
    "dense": None,
}


def stage_perm(bits):
    """Permutation that makes the blocks (indices differing only in `bits`) contiguous."""
    other = [k for k in range(BITS) if k not in bits]
    order = sorted(range(D), key=lambda i: ([(i >> k) & 1 for k in reversed(other)],
                                            [(i >> k) & 1 for k in reversed(bits)]))
    return torch.tensor(order)


class Structured(torch.nn.Module):
    def __init__(self, stages):
        super().__init__()
        self.stages = stages
        if stages is None:
            self.X = torch.nn.Parameter(torch.zeros(D, D))
        else:
            b = 2 ** len(stages[0])
            self.perms = [stage_perm(s) for s in stages]
            self.X = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(D // b, b, b)) for _ in stages])

    def matrix(self):
        if self.stages is None:
            return torch.linalg.matrix_exp(self.X - self.X.T)
        R = torch.eye(D)
        for X, p in zip(self.X, self.perms):
            Bk = torch.linalg.matrix_exp(X - X.transpose(1, 2))
            Bd = torch.block_diag(*Bk)
            S = torch.zeros(D, D)
            S[torch.arange(D), p] = 1.0          # (S z) lists z in block order
            R = S.T @ Bd @ S @ R
        return R

    def n_angles(self):
        if self.stages is None:
            return D * (D - 1) // 2
        b = 2 ** len(self.stages[0])
        return len(self.stages) * (D // b) * b * (b - 1) // 2

    def macs(self):
        return D if self.stages is None else len(self.stages) * 2 ** len(self.stages[0])


def fit(stages, loss_fn, iters=600, lr=0.03):
    m = Structured(stages)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        loss = loss_fn(m.matrix())
        loss.backward()
        opt.step()
    return m.matrix().detach().numpy(), float(loss_fn(m.matrix()).detach())


def ica_loss(Z):
    Zt = torch.tensor(Z)
    return lambda R: torch.log(torch.cosh(Zt @ R.T)).mean()


def pca_loss(C):
    Ct = torch.tensor(C / np.trace(C))
    return lambda R: torch.sqrt(torch.diagonal(R @ Ct @ R.T)).sum()


def add_ica_structs(p, noise, seed):
    rng = np.random.default_rng(seed + 555)
    Gc = p["e0"] @ p["H"] + E.sources(noise, (E.K_CAL, D), rng) @ p["A"].T
    Zc = (Gc - Gc.mean(0)) @ p["P"]
    Zf = E.sources(noise, (20000, D), rng) @ p["A"].T @ p["P"]
    for name, st in STRUCTS.items():
        t0 = time.perf_counter()
        R, _ = fit(st, ica_loss(Zc))
        p["Rs"]["ICA " + name] = R
        p["stats"]["ICA " + name] = {"recovery": E.recovery(R @ p["P"] @ p["A"]),
                                     "mean_exkurt": float(np.mean(E.exkurt(Zf @ R.T))),
                                     "fit_seconds": time.perf_counter() - t0}
    p["Rs"]["Hadamard after ICA"] = (E.hadamard(D) / np.sqrt(D)) @ p["Rs"]["ICA"]
    p["stats"]["Hadamard after ICA"] = {"recovery": E.recovery(p["Rs"]["Hadamard after ICA"] @ p["P"] @ p["A"])}
    for k in ["ZCA", "ICA", "ICA oracle", "Hadamard after ICA"]:
        p["stats"][k]["mean_exkurt"] = float(np.mean(E.exkurt(Zf @ p["Rs"][k].T)))


def add_pca_structs(p):
    C = np.linalg.inv(p["P"] @ p["P"])   # the calibration covariance
    p["Vs"] = {"identity (plain Adam)": np.eye(D), "random": E.haar(D, np.random.default_rng(9)),
               "PCA dense (eigh)": np.linalg.eigh(C)[1].T}
    lam = np.linalg.eigvalsh(C / np.trace(C))
    best = np.sqrt(np.clip(lam, 0, None)).sum()
    p["pca_stats"] = {}
    for name, st in STRUCTS.items():
        if st is None:
            continue
        R, val = fit(st, pca_loss(C))
        p["Vs"]["PCA " + name] = R
    for k, R in p["Vs"].items():
        Cn = C / np.trace(C)
        p["pca_stats"][k] = {"criterion_ratio": float(np.sqrt(np.diag(R @ Cn @ R.T)).sum() / best)}


def run_soap(probs, key, lrs):
    """Adam (beta1 = 0, beta2 = 0.99) in basis R on the raw gradient: step = R^T f(R g)."""
    H = np.stack([p["H"] for p in probs]); A = np.stack([p["A"] for p in probs])
    R = np.stack([p["Vs"][key] for p in probs]); Rt = np.transpose(R, (0, 2, 1))
    S = np.stack([p["S"] for p in probs], 1)
    e = np.stack([p["e0"] for p in probs]).copy()
    v = np.zeros_like(e)
    for t in range(E.T):
        g = np.einsum("bij,bj->bi", H, e) + np.einsum("bij,bj->bi", A, S[t])
        z = np.einsum("bij,bj->bi", R, g)
        v = 0.99 * v + 0.01 * z * z
        f = z / (np.sqrt(v / (1 - 0.99 ** (t + 1))) + 1e-12)
        e = e - (lrs * (1 - t / E.T))[:, None] * np.einsum("bij,bj->bi", Rt, f)
        if not np.all(np.isfinite(e)):
            e = np.where(np.isfinite(e), e, 1e30)
    return 0.5 * np.einsum("bi,bij,bj->b", e, H, e)


def tune_eval_soap(tp, ep, key):
    nt = len(tp)
    batch = [p for p in tp for _ in E.LRS]
    L = run_soap(batch, key, np.tile(E.LRS, nt)).reshape(nt, len(E.LRS))
    score = np.log10(np.where(np.isfinite(L), np.minimum(L, 1e30), 1e30)).mean(0)
    i = int(np.argmin(score))
    Lev = run_soap(ep, key, np.full(len(ep), E.LRS[i]))
    return dict(lr=float(E.LRS[i]), lr_index=i, interior=bool(0 < i < len(E.LRS) - 1),
                tune_curve=score.tolist(), final=Lev.tolist())


def main():
    out_path = os.path.join(E.OUT, "whitening_rotations.json")
    with open(out_path) as fh:
        results = json.load(fh)
    t_start = time.perf_counter()
    res = {"structures": {k: {"stages": v, "macs_per_element": Structured(v).macs(),
                               "angles": Structured(v).n_angles()} for k, v in STRUCTS.items()}}
    ica_keys = ["ZCA", "ICA", "ICA oracle", "Hadamard after ICA"] + ["ICA " + k for k in STRUCTS]
    for noise in ["ind_laplace", "ind_t3"]:
        tp = [E.make_problem(noise, s) for s in E.TUNE_SEEDS]
        ep = [E.make_problem(noise, s) for s in E.EVAL_SEEDS]
        for p, s in zip(tp + ep, E.TUNE_SEEDS + E.EVAL_SEEDS):
            add_ica_structs(p, noise, s)
        arms = {}
        for rot in ica_keys:
            for rule in ["none", "clip", "sign"]:
                arms[f"{rot}|{rule}"] = E.tune_and_eval(tp, ep, rot, rule)
        stats = {k: {kk: float(np.mean([p["stats"][k][kk] for p in ep])) for kk in ep[0]["stats"][k]
                     if kk in ("recovery", "mean_exkurt", "fit_seconds")}
                 for k in ica_keys}
        res["ica_" + noise] = dict(arms=arms, stats=stats)
        print(f"[{time.perf_counter() - t_start:6.1f}s] ICA structures {noise}", flush=True)
        for rot in ica_keys:
            print(f"   {rot:22s} rec {stats[rot]['recovery']:.3f} kurt {stats[rot]['mean_exkurt']:.2f} "
                  f"clip {np.mean(arms[rot + '|clip']['final']):.4g} sign {np.mean(arms[rot + '|sign']['final']):.4g}",
                  flush=True)
    # SOAP placement, second order only: Gaussian sources
    tp = [E.make_problem("gauss", s) for s in E.TUNE_SEEDS]
    ep = [E.make_problem("gauss", s) for s in E.EVAL_SEEDS]
    for p in tp + ep:
        add_pca_structs(p)
    arms = {k: tune_eval_soap(tp, ep, k) for k in ep[0]["Vs"]}
    arms["plain PSGD (P g)"] = E.tune_and_eval(tp, ep, "ZCA", "none")
    stats = {k: {"criterion_ratio": float(np.mean([p["pca_stats"][k]["criterion_ratio"] for p in ep]))}
             for k in ep[0]["Vs"]}
    res["soap_gauss"] = dict(arms=arms, stats=stats)
    print(f"[{time.perf_counter() - t_start:6.1f}s] SOAP placement", flush=True)
    for k in arms:
        print(f"   {k:28s} {np.mean(arms[k]['final']):.4g}  ratio {stats.get(k, {}).get('criterion_ratio', float('nan')):.4f}",
              flush=True)
    results["structured"] = res
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1)
    print("merged 'structured' into whitening_rotations.json")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, PS, CMP, MUTE = "#e8e4df", "#7a3535", "#4c5159", "#a08c7a"
    with open(os.path.join(E.OUT, "whitening_rotations.json")) as fh:
        r = json.load(fh)["structured"]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.6), facecolor=BG)
    ax = axes[0]
    A, st = r["ica_ind_t3"]["arms"], r["ica_ind_t3"]["stats"]
    base = np.log10(np.array(A["ZCA|clip"]["final"]))
    rows = [("Hadamard after ICA", "Hadamard after ICA"), ("ZCA", "ZCA (no rotation)"),
            ("ICA block-diag(8)", "block-diag(8)"), ("ICA BOFT-style(2,8)", "BOFT-style(2,8)"),
            ("ICA Monarch(8)", "Monarch(8)"), ("ICA BOFT-style(4,8)", "BOFT-style(4,8)"),
            ("ICA dense", "dense, contrast fit"), ("ICA", "dense, FastICA")]
    for i, (k, lab) in enumerate(rows):
        d = np.log10(np.array(A[k + "|clip"]["final"])) - base
        dense = k in ("ICA", "ICA dense")
        ax.errorbar(d.mean(), i, xerr=d.std(ddof=1) / np.sqrt(len(d)), fmt="D" if dense else "o",
                    color=PS if dense else CMP, ms=5, lw=1.2, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{lab}  ({st[k]['recovery']:.2f})" for k, lab in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTE, lw=1.0, zorder=1)
    ax.set_xlabel("clip: log₁₀ change vs ZCA frame", fontsize=9.5)
    ax.set_title("after whitening, t₃ sources\n(source recovery in brackets)", fontsize=9.5)
    ax = axes[1]
    A, st = r["soap_gauss"]["arms"], r["soap_gauss"]["stats"]
    rows = [("identity (plain Adam)", "identity (Adam)"), ("random", "random"),
            ("PCA block-diag(8)", "block-diag(8)"), ("PCA BOFT-style(2,8)", "BOFT-style(2,8)"),
            ("PCA Monarch(8)", "Monarch(8)"), ("PCA BOFT-style(4,8)", "BOFT-style(4,8)"),
            ("PCA dense (eigh)", "dense PCA")]
    for i, (k, lab) in enumerate(rows):
        f = np.array(A[k]["final"])
        dense = k == "PCA dense (eigh)"
        ax.errorbar(f.mean(), i, xerr=f.std(ddof=1) / np.sqrt(len(f)), fmt="D" if dense else "o",
                    color=PS if dense else CMP, ms=5, lw=1.2, zorder=3)
    pp = np.mean(A["plain PSGD (P g)"]["final"])
    ax.axvline(pp, color=PS, lw=1.4, ls="--", zorder=1)
    ax.annotate("plain PSGD", (pp, 0.5), textcoords="offset points", xytext=(4, 0), fontsize=8.5, color=PS)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{lab}  ({st[k]['criterion_ratio']:.3f})" for k, lab in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("final loss, Adam in basis V", fontsize=9.5)
    ax.set_title("before whitening (SOAP placement)\nGaussian; criterion ratio in brackets", fontsize=9.5, loc="right")
    for ax in axes:
        ax.set_facecolor(BG)
        ax.tick_params(labelsize=9)
        ax.grid(color="#cfc8c0", lw=0.6, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(E.OUT, "whitening_rotations_structured.png"), dpi=200, facecolor=BG)
    print("wrote whitening_rotations_structured.png")


if __name__ == "__main__":
    import sys
    if "--plot" not in sys.argv:
        main()
    plot()
