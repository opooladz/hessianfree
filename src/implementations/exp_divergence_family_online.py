#!/usr/bin/env python3
"""Online Kronecker fitters for the divergence family: tracking, robustness, equivariance.

One m×n gradient per step (m, n = 6, 8).  Estimators (all start from the same isotropic K₀):

  psgd_kl     psgd.py update_precond_kron_whiten_q0p5eq1p5 (shipped; forward-KL target)
  psgd_li     psgd.py update_precond_kron_whiten_eq        (shipped; Li-criterion target)
  easi_kl     relative-gradient (EASI-style) Lie-group fitter of the forward KL in the
              non-symmetric whitener W = W_b⊗W_a, K⁻¹ = WᵀW:  W_a ← (I − η(YYᵀ/n − I))W_a,
              Y = W_a G W_bᵀ; the step size is normalised by an invariant (‖YYᵀ/n − I‖)
  kl_shampoo  KL-Shampoo's EMA of the coupled mode statistics (forward-KL target)
  psgd_tyler  psgd.py Q0.5EQ1.5 on the normalised sample √N·G/‖P_aGP_b‖ (Tyler target)
  plug_<f>    EMA of the full covariance Ĉ (N×N) + one affine-invariant Riemannian step on
              D_f(Ĉ, K_b⊗K_a) per sample, f ∈ {fwd_kl, rev_kl, airm, stein}: the only way to
              fit a criterion that is nonlinear in C online, and it stores Ĉ

Streams: gauss_kron (matrix-normal), gauss_mis (C 50% toward a random SPD), heavy (Student-t
ν = 2.5 scale mixture, same scatter), spikes (1% of steps ×30), drift (Σ_a rotates by
π/2 over the run), switch (Σ_a and Σ_b replaced at the midpoint).

Metrics: AIRM distance (scale-free) of the current K to the estimator's own population
target, and the full-whitening spread std log λ(K⁻¹C) shared by all.  Equivariance: rerun
each estimator on X G Yᵀ (κ(X), κ(Y) ≈ 100) from the transformed start and report
max_t d(K'_t, (Y⊗X)K_t(Y⊗X)ᵀ).

Writes assets/images/divergence_family_online.{json,png}.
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

import exp_divergence_family_core as core  # noqa: E402
import psgd as li  # noqa: E402
from exp_divergence_family_core import DIV_BY_NAME, flip_flop, kron, kron_distance, spd_pow, sym  # noqa: E402

torch.set_num_threads(1)
M, N_ = 6, 8
NN = M * N_
T = 3000
EVERY = 50


# ---------------------------------------------------------------- estimators
class Est:
    def K(self):
        raise NotImplementedError


class PsgdEst(Est):
    def __init__(self, crit, lr, K0, tyler=False):
        self.crit, self.lr, self.tyler = crit, lr, tyler
        dQ = "EQ" if crit == "li" else "Q0.5EQ1.5"
        self.QL, self.ex = li.init_kron(torch.zeros(M, N_), 1.0, float("inf"), float("inf"), dQ)
        Pa, Pb = spd_pow(K0[0], -0.5), spd_pow(K0[1], -0.5)
        if crit == "li":   # EQ keeps Q upper-triangular: Q = chol(P)ᵀ
            self.QL[0][0] = torch.linalg.cholesky(Pa).T.contiguous()
            self.QL[0][1] = torch.linalg.cholesky(Pb).T.contiguous()
        else:
            self.QL[0][0] = spd_pow(Pa, 0.5)
            self.QL[0][1] = spd_pow(Pb, 0.5)
        self.fn = li.update_precond_kron_whiten_eq if crit == "li" else li.update_precond_kron_whiten_q0p5eq1p5

    def step(self, G, t):
        lr = self.lr(t)
        if self.tyler:
            Y = li.precond_grad_kron(self.QL, self.ex, G)
            G = G * math.sqrt(NN) / torch.linalg.norm(Y).clamp_min(1e-30)
        self.fn(self.QL, self.ex, G, lr=lr, betaL=0.9, damping=0.0)

    def K(self):
        Qa, Qb = self.QL[0]
        Pa, Pb = Qa.T @ Qa, Qb.T @ Qb
        return core.balance(torch.linalg.inv(Pa @ Pa), torch.linalg.inv(Pb @ Pb))


class EasiEst(Est):
    def __init__(self, lr, K0):
        self.lr = lr
        self.Wa = torch.linalg.inv(torch.linalg.cholesky(K0[0]))      # W K Wᵀ = I
        self.Wb = torch.linalg.inv(torch.linalg.cholesky(K0[1]))

    def step(self, G, t):
        Y = self.Wa @ G @ self.Wb.T
        Ea = Y @ Y.T / N_ - torch.eye(M)
        Eb = Y.T @ Y / M - torch.eye(N_)
        lr = self.lr(t)
        sa = lr / max(1.0, float(torch.linalg.matrix_norm(Ea, 2)))
        sb = lr / max(1.0, float(torch.linalg.matrix_norm(Eb, 2)))
        self.Wa = self.Wa - sa * Ea @ self.Wa
        self.Wb = self.Wb - sb * Eb @ self.Wb

    def K(self):
        Wai, Wbi = torch.linalg.inv(self.Wa), torch.linalg.inv(self.Wb)
        return core.balance(Wai @ Wai.T, Wbi @ Wbi.T)


class KLShampooEst(Est):
    def __init__(self, beta, K0):
        self.beta = beta
        self.Sa, self.Sb = K0[0].clone(), K0[1].clone()

    def step(self, G, t):
        b = self.beta(t)
        self.Sa = (1 - b) * self.Sa + b / N_ * G @ torch.linalg.solve(self.Sb, G.T)
        self.Sb = (1 - b) * self.Sb + b / M * G.T @ torch.linalg.solve(self.Sa, G)

    def K(self):
        return core.balance(sym(self.Sa), sym(self.Sb))


class PlugInEst(Est):
    """EMA covariance + one affine-invariant Riemannian gradient step on D_f(Ĉ, K) per sample."""

    def __init__(self, div, lr, beta, K0):
        self.div, self.lr, self.beta = DIV_BY_NAME[div], lr, beta
        self.Ka, self.Kb = K0[0].clone(), K0[1].clone()
        self.C = kron(K0[1], K0[0]).clone()

    def step(self, G, t):
        g = G.T.reshape(-1)
        b = self.beta(t)
        self.C = (1 - b) * self.C + b * torch.outer(g, g)
        Ka = self.Ka.clone().requires_grad_()
        Kb = self.Kb.clone().requires_grad_()
        C = self.C + 1e-9 * torch.eye(NN) * torch.trace(self.C) / NN
        ctx = core.context(C)
        val = self.div.fn(C, Ka, Kb, ctx)
        ga, gb = torch.autograd.grad(val, (Ka, Kb))
        lr = self.lr(t)
        new = []
        for K, gr in ((self.Ka, ga), (self.Kb, gb)):
            Kh, Kih = spd_pow(K, 0.5), spd_pow(K, -0.5)
            R = Kh @ sym(gr) @ Kh                                  # Riemannian gradient in the K^{1/2} frame
            s = lr / max(1.0, float(torch.linalg.matrix_norm(R, 2)))
            new.append(sym(Kh @ core.spd_fn(-s * R, torch.exp) @ Kh))
        self.Ka, self.Kb = core.balance(*new)

    def K(self):
        return self.Ka, self.Kb


TARGET_OF = {"psgd_kl": "fwd_kl", "easi_kl": "fwd_kl", "kl_shampoo": "fwd_kl", "plug_fwd_kl": "fwd_kl",
             "psgd_li": "li_q1", "psgd_tyler": "tyler", "plug_rev_kl": "rev_kl", "plug_airm": "airm", "plug_stein": "stein"}


def make(name, K0, hp):
    a = hp["lr"]
    lr = (lambda t: a / (1 + t / 300) ** 0.5)
    if name == "psgd_kl":
        return PsgdEst("kl", lr, K0)
    if name == "psgd_li":
        return PsgdEst("li", lr, K0)
    if name == "psgd_tyler":
        return PsgdEst("kl", lr, K0, tyler=True)
    if name == "easi_kl":
        return EasiEst(lr, K0)
    if name == "kl_shampoo":
        return KLShampooEst(lr, K0)
    if name.startswith("plug_"):
        b = hp.get("beta", 0.02)
        return PlugInEst(name[5:], lr, (lambda t: max(b / (1 + t / 300) ** 0.5, 1.0 / (t + 1))), K0)
    raise ValueError(name)


# ---------------------------------------------------------------- streams
def population(seed):
    rng = np.random.default_rng(seed)
    Sa, Sb = core.random_spd(rng, M, 100.0), core.random_spd(rng, N_, 100.0)
    Ck = np.kron(Sb, Sa)
    Cm = core.departure(Ck, 0.5, "wishart", rng)
    Sa2, Sb2 = core.random_spd(rng, M, 100.0), core.random_spd(rng, N_, 100.0)
    return {"Sa": Sa, "Sb": Sb, "Ck": Ck, "Cm": Cm, "Sa2": Sa2, "Sb2": Sb2}


def rot(theta, m):
    R = np.eye(m)
    c, s = math.cos(theta), math.sin(theta)
    for i in range(0, m - 1, 2):
        R[i:i + 2, i:i + 2] = [[c, -s], [s, c]]
    return R


def stream(kind, pop, seed):
    rng = np.random.default_rng(10_000 + seed)
    ChK = spd_pow(torch.tensor(pop["Ck"]), 0.5)
    ChM = spd_pow(torch.tensor(pop["Cm"]), 0.5)
    Ch2 = spd_pow(torch.tensor(np.kron(pop["Sb2"], pop["Sa2"])), 0.5)
    for t in range(T):
        z = torch.tensor(rng.standard_normal(NN))
        if kind == "gauss_mis":
            g = ChM @ z
            C = pop["Cm"]
        elif kind == "drift":
            Rt = rot(0.5 * math.pi * t / T, M)
            Sa = Rt @ pop["Sa"] @ Rt.T
            C = ("kron", Sa, pop["Sb"])
            g = kron(spd_pow(torch.tensor(pop["Sb"]), 0.5), spd_pow(torch.tensor(Sa), 0.5)) @ z
        elif kind == "switch" and t >= T // 2:
            g = Ch2 @ z
            C = ("kron", pop["Sa2"], pop["Sb2"])
        else:
            g = ChK @ z
            C = ("kron", pop["Sa"], pop["Sb"])
            if kind == "heavy":
                nu = 2.5
                g = g * math.sqrt(nu / rng.chisquare(nu))
            elif kind == "spikes" and rng.random() < 0.01:
                g = g * 30.0
        yield g.reshape(N_, M).T.contiguous(), C


def targets(C, cache):
    key = hash(np.asarray(C).tobytes())
    if key in cache:
        return cache[key]
    Ct = torch.tensor(np.asarray(C))
    from exp_divergence_family_theory import kron_m_estimator
    out = {"fwd_kl": flip_flop(Ct, M, N_)}
    for nm in ("li_q1", "rev_kl", "airm", "stein"):
        out[nm] = core.fit_kron(DIV_BY_NAME[nm], Ct, M, N_)[:2]
    gen = torch.Generator().manual_seed(0)
    Z = torch.randn(40000, NN, generator=gen) @ spd_pow(Ct, 0.5)
    out["tyler"] = kron_m_estimator(Z.reshape(-1, N_, M).transpose(1, 2).contiguous(), "tyler", iters=200)
    cache[key] = out
    return out


def run_one(name, hp, kind, seed, tcache, record_every=EVERY):
    pop = population(seed)
    K0 = (torch.eye(M) * float(np.trace(pop["Sa"]) / M), torch.eye(N_) * float(np.trace(pop["Sb"]) / N_))
    est = make(name, K0, hp)
    errs, spreads, ts = [], [], []
    for t, (G, C) in enumerate(stream(kind, pop, seed)):
        est.step(G, t)
        if (t + 1) % record_every == 0:
            K = est.K()
            if not all(torch.isfinite(k).all() for k in K):
                return ts, errs + [float("nan")], spreads + [float("nan")]
            if isinstance(C, tuple):      # Kronecker scatter: every criterion's target is the true factor pair
                tgt = core.balance(torch.tensor(C[1]), torch.tensor(C[2]))
                Ct = kron(tgt[1], tgt[0])
            else:
                Ct = torch.tensor(C)
                tgt = targets(C, tcache)[TARGET_OF[name]]
            errs.append(kron_distance(K, tgt))
            spreads.append(core.whitening_spread(Ct, *K))
            ts.append(t + 1)
    return ts, errs, spreads


ESTS = ["psgd_kl", "easi_kl", "kl_shampoo", "plug_fwd_kl", "psgd_li", "psgd_tyler", "plug_rev_kl", "plug_airm", "plug_stein"]
LR_GRID = {"psgd_kl": [0.003, 0.01, 0.03, 0.1], "easi_kl": [0.003, 0.01, 0.03, 0.1, 0.3], "kl_shampoo": [0.003, 0.01, 0.03, 0.1, 0.3],
           "plug_fwd_kl": [0.01, 0.03, 0.1, 0.3], "psgd_li": [0.003, 0.01, 0.03, 0.1], "psgd_tyler": [0.003, 0.01, 0.03, 0.1],
           "plug_rev_kl": [0.01, 0.03, 0.1, 0.3], "plug_airm": [0.01, 0.03, 0.1, 0.3], "plug_stein": [0.01, 0.03, 0.1, 0.3]}
TUNE_STREAMS = ["gauss_kron", "drift", "switch"]
STREAMS = ["gauss_kron", "gauss_mis", "heavy", "spikes", "drift", "switch"]


def tune(ests=ESTS):
    """pick each estimator's rate by the mean, over a stationary, a drifting and a switching stream
    (seed 100), of the last 20% of the own-target error: a floor-versus-lag compromise."""
    best = {}
    tcache = {}
    for name in ests:
        scores = {}
        for lr in LR_GRID[name]:
            vals = []
            for kind in TUNE_STREAMS:
                ts, e, _ = run_one(name, {"lr": lr}, kind, 100, tcache)
                vals.append(np.mean(e[-len(e) // 5:]) if np.all(np.isfinite(e)) else np.inf)
            scores[lr] = float(np.mean(vals))
        best[name] = min(scores, key=scores.get)
        print(f"tune {name:12s}: " + ", ".join(f"{k:g}→{v:.4f}" for k, v in scores.items()) + f"  pick {best[name]:g}", flush=True)
    return best


def equivariance(best, seed=0, ests=ESTS):
    """max_t AIRM distance between the run on X G Yᵀ and the transformed run on G."""
    rng = np.random.default_rng(77)
    X = torch.tensor(core.random_spd(rng, M, 100.0)) @ torch.tensor(core.random_orth(rng, M))
    Y = torch.tensor(core.random_spd(rng, N_, 100.0)) @ torch.tensor(core.random_orth(rng, N_))
    Xo, Yo = torch.tensor(core.random_orth(rng, M)), torch.tensor(core.random_orth(rng, N_))
    pop = population(seed)
    K0 = (torch.eye(M) * float(np.trace(pop["Sa"]) / M), torch.eye(N_) * float(np.trace(pop["Sb"]) / N_))
    out = {}
    for name in ests:
        res = {}
        for tag, (A, B) in (("GL", (X, Y)), ("O", (Xo, Yo))):
            e1 = make(name, K0, {"lr": best[name]})
            e2 = make(name, (A @ K0[0] @ A.T, B @ K0[1] @ B.T), {"lr": best[name]})
            dev = 0.0
            for t, (G, _) in enumerate(stream("gauss_kron", pop, seed)):
                if t >= 1000:
                    break
                e1.step(G, t)
                e2.step(A @ G @ B.T, t)
                if (t + 1) % 50 == 0:
                    Ka, Kb = e1.K()
                    dev = max(dev, kron_distance(e2.K(), (A @ Ka @ A.T, B @ Kb @ B.T)))
            res[tag] = dev
        out[name] = res
        print(f"equivariance {name:12s}: GL⊗GL max dev {res['GL']:.2e}   O⊗O max dev {res['O']:.2e}", flush=True)
    return out


def main(ests=ESTS, seeds=(0, 1, 2)):
    t0 = time.time()
    best = tune(ests)
    eq = equivariance(best, ests=ests)
    tcache = {}
    res = {"best": best, "equivariance": eq, "runs": {}}
    for kind in STREAMS:
        for name in ests:
            E, S = [], []
            for s in seeds:
                ts, e, sp = run_one(name, {"lr": best[name]}, kind, s, tcache)
                E.append(e)
                S.append(sp)
            res["runs"][f"{kind}|{name}"] = {"t": ts, "err": np.nanmedian(np.array(E), 0).tolist(),
                                             "spread": np.nanmedian(np.array(S), 0).tolist(),
                                             "err_q": np.nanpercentile(np.array(E), [25, 75], 0).tolist()}
            e = res["runs"][f"{kind}|{name}"]["err"]
            sp = res["runs"][f"{kind}|{name}"]["spread"]
            print(f"{kind:10s} {name:12s}: own-target err @500 {e[9]:.3f} @1500 {e[29]:.3f} end {e[-1]:.3f}; "
                  f"spread end {sp[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    path = os.path.join(OUT, f"divergence_family_online_{'_'.join(ests)}.part.json")
    json.dump(res, open(path, "w"), indent=0)
    print("saved", path)


def merge():
    import glob
    res = {"best": {}, "equivariance": {}, "runs": {}}
    for f in sorted(glob.glob(os.path.join(OUT, "divergence_family_online_*.part.json"))):
        r = json.load(open(f))
        for k in res:
            res[k].update(r[k])
    path = os.path.join(OUT, "divergence_family_online.json")
    json.dump(res, open(path, "w"), indent=0)
    print("saved", path)
    plot(res)


LABELS = {"psgd_kl": "psgd.py Q0.5EQ1.5 (fwd KL)", "easi_kl": "EASI relative gradient (fwd KL)",
          "kl_shampoo": "KL-Shampoo EMA (fwd KL)", "plug_fwd_kl": "plug-in Ĉ + AIRM step (fwd KL)",
          "psgd_li": "psgd.py EQ (Li)", "psgd_tyler": "psgd.py on normalised sample (Tyler)",
          "plug_rev_kl": "plug-in Ĉ (reverse KL)", "plug_airm": "plug-in Ĉ (AIRM)", "plug_stein": "plug-in Ĉ (Stein)"}
COL = {"psgd_kl": core.C_PSGD, "easi_kl": "#c48a8a", "kl_shampoo": core.C_MUON, "plug_fwd_kl": core.C_RMNP,
       "psgd_li": core.C_HYB, "psgd_tyler": "#5a2525", "plug_rev_kl": core.C_ADAM, "plug_airm": "#6d7680", "plug_stein": "#c9b892"}
LST = {"psgd_kl": "-", "easi_kl": "--", "kl_shampoo": "-", "plug_fwd_kl": ":", "psgd_li": (0, (6, 2)), "psgd_tyler": "-.",
       "plug_rev_kl": "--", "plug_airm": "-.", "plug_stein": ":"}


def plot(res):
    plt = core.style()
    plt.rcParams.update({"font.size": 11.5, "axes.titlesize": 11.5, "legend.fontsize": 11})
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 8.4))
    titles = {"gauss_kron": "matrix-normal\n(all targets coincide)", "gauss_mis": "non-Kronecker C\n(each to its own target)",
              "heavy": "Student-t ν=2.5\ngradients", "spikes": "1% of steps\n×30 norm spikes",
              "drift": "Σ_a rotating\n(π/2 over the run)", "switch": "abrupt switch\nat t=1500"}
    for ax, kind in zip(axes.flat, STREAMS):
        for name in ESTS:
            r = res["runs"].get(f"{kind}|{name}")
            if r is None:
                continue
            ax.semilogy(r["t"], r["err"], color=COL[name], ls=LST[name], lw=1.8 if name in ("psgd_kl", "psgd_li", "kl_shampoo", "psgd_tyler") else 1.2,
                        label=LABELS[name])
        ax.set_title(titles[kind], fontsize=11.5)
        ax.set_xlabel("samples")
        ax.set_ylabel("AIRM distance to own target", fontsize=11)
        ax.grid(True, which="both", alpha=0.4)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=11, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Online Kronecker fitters, one 6×8 gradient per step (median of 3 seeds;\nrates tuned on stationary + drift + switch streams, seed 100)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    path = os.path.join(OUT, "divergence_family_online.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
    elif len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot(json.load(open(os.path.join(OUT, "divergence_family_online.json"))))
    elif len(sys.argv) > 1:
        main(sys.argv[1:])
    else:
        main()
