#!/usr/bin/env python3
"""Noisy quadratic, n = 1024 (32 x 32 matrix parameter): PSGD-Kron vs
Q^T Sigma Q-PSGD vs SOAP (post: "A Diagonal Between Kronecker Factors").

f(theta) = 0.5 vec(theta)^T H vec(theta), stochastic gradient
g = H theta + sigma xi (additive isotropic noise), H = (R1 (x) R2) D (R1 (x) R2)^T
with random orthogonal R1, R2 and either
  * "shuffled": D = logspace(0, 3, 1024) randomly permuted (non-Kron
    spectrum; cond 1e3), or
  * "kron": D = d1 (x) d2 with d_i = logspace(0, 1.5, 32) (Kron spectrum,
    cond 1e3; control where a pure Kron preconditioner is exact).
Every instance has mean(D) = 1, theta_0 ~ N(0, I), sigma = 0.1.

Arms (momentum 0.9 on the parameter update for PSGD-family arms; SOAP uses
its own betas (0.95, 0.95)):
  PSGD Kron (Newton)           psgd.py KronNewton, dQ = Q0.5EQ1.5 (default)
  PSGD Kron (whitening)        psgd.py KronWhiten, dQ = Q0.5EQ1.5 (default)
  QSQ-PSGD (Newton, tri)       Kron Q fitted with Li's EQ chart (Q stays
                               upper triangular) + diagonal s* in Q's basis
  QSQ-PSGD (Newton, sym)       Kron Q from the Q0.5EQ1.5 chart (Q symmetric)
                               + diagonal s* in Q's basis
  QSQ-PSGD (Newton, eig)       eigenbasis of the fitted Kron factors
                               (refreshed every 10 steps) + diagonal s*
  QSQ-PSGD (whitening, eig)    same with gradient-whitening statistics
  QSQ-PSGD (Newton, dense Q)   (diagnostic) dense Kron Q fitted online to the
                               full Q^T Sigma Q criterion, diagonal in Q's
                               coordinates (QSQDenseArm)
  SOAP                         soap.py (Vyas et al.), weight decay 0
For the QSQ arms the diagonal is s_i = sqrt(b_i / a_i), a = bias-corrected
EMA (0.99) of (Q h)^2 (Newton: h = H v, v ~ N(0, I)) or (Q g)^2
(whitening), b = diag(Q^{-T} Q^{-1}) exactly (probe covariance I).

Protocol: lr (log grid, extended until interior) and preconditioner lr
(PSGD/QSQ: {0.03, 0.1, 0.3}, extended; SOAP: 1 - shampoo_beta in
{0.01, 0.03, 0.1}, extended) selected on instance seeds 101, 102; reported
on seeds 1-5; 5000 steps; metric = mean f(theta_t) over the last 250 steps.
Runs are distributed over a fork pool (NQ_PROCS workers); every run seeds
its own RNGs, so results do not depend on the worker count.
Also reports cond(P^{1/2} H P^{1/2}) of each arm's final preconditioner.

Usage: python exp_trek_qsq_noisy_quadratic.py [--steps 5000] [--spectra shuffled,kron]
Writes assets/images/trek_qsq_noisy_quadratic.{json,png}.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

import psgd  # noqa: E402  (Li's psgd.py, unmodified)
from soap import SOAP  # noqa: E402

D1 = D2 = 32
N = D1 * D2
SIGMA = 0.1
SEL_SEEDS = (101, 102)
REP_SEEDS = (1, 2, 3, 4, 5)
LR_STEP = math.sqrt(10)


# ------------------------------------------------------------------ problem
class Problem:
    def __init__(self, seed, spectrum):
        g = np.random.default_rng(seed)
        R1 = np.linalg.qr(g.standard_normal((D1, D1)))[0]
        R2 = np.linalg.qr(g.standard_normal((D2, D2)))[0]
        if spectrum == "shuffled":
            D = np.logspace(0, 3, N)
            g.shuffle(D)
        elif spectrum == "kron":
            D = np.kron(np.logspace(0, 1.5, D1), np.logspace(0, 1.5, D2))
        else:
            raise ValueError(spectrum)
        D = D / D.mean()
        Rk = np.kron(R1, R2)
        H = (Rk * D) @ Rk.T
        self.H = torch.from_numpy((H + H.T) / 2)
        self.theta0 = torch.from_numpy(g.standard_normal((D1, D2)))
        self.R = (torch.from_numpy(R1), torch.from_numpy(R2))  # diagnostics
        self.gen = torch.Generator().manual_seed(10_000 + seed)

    def Hv(self, X):
        return (self.H @ X.reshape(-1)).reshape(D1, D2)

    def grad(self, th):
        return self.Hv(th) + SIGMA * torch.randn(D1, D2, generator=self.gen)

    def probe(self):
        return torch.randn(D1, D2, generator=self.gen)

    def f(self, th):
        return float(0.5 * (th.reshape(-1) @ (self.H @ th.reshape(-1))))


def cond_of(apply_P, H):
    """cond(P^{1/2} H P^{1/2}) with P given as a map on 32 x 32 matrices."""
    E = torch.eye(N).reshape(N, D1, D2)
    P = torch.stack([apply_P(E[k]).reshape(-1) for k in range(N)], 1)
    P = (P + P.T) / 2
    w, V = torch.linalg.eigh(P)
    w = w.clamp(min=1e-300)
    Ph = (V * w.sqrt()) @ V.T
    ev = torch.linalg.eigvalsh(Ph @ H @ Ph)
    return float(ev.max() / ev.min())


# ------------------------------------------------------------------ arms
class PSGDArm:
    """Li's KronNewton / KronWhiten, unmodified. The closure's loss is
    0.5 th^T H th + sigma xi^T th, so its gradient is the noisy gradient and
    its Hessian-vector product the exact H v."""

    def __init__(self, prob, lr, lp, whiten):
        self.prob = prob
        self.th = prob.theta0.clone().requires_grad_(True)
        cls = psgd.KronWhiten if whiten else psgd.KronNewton
        kw = dict(preconditioner_max_skew=float("inf"),
                  preconditioner_init_scale=None, lr_params=lr,
                  lr_preconditioner=lp, momentum=0.9)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.opt = cls([self.th], **kw)

    def step(self):
        p = self.prob

        def closure():
            xi = torch.randn(D1, D2, generator=p.gen)
            v = self.th.reshape(-1)
            return 0.5 * v @ (p.H @ v) + SIGMA * (xi * self.th).sum()
        self.opt.step(closure)

    def theta(self):
        return self.th.detach()

    def apply_P(self, X):
        return psgd.precond_grad_kron(*self.opt._QLs_exprs[0], X)


class QSQArm:
    """Q^T Sigma Q-PSGD: Kron Q fitted online with Li's update functions in
    the chosen chart, plus the closed-form diagonal in Q's (or Q's
    eigenbasis') coordinates."""

    UPD = {("newton", "EQ"): psgd.update_precond_kron_newton_eq,
           ("newton", "Q0.5EQ1.5"): psgd.update_precond_kron_newton_q0p5eq1p5,
           ("whiten", "EQ"): psgd.update_precond_kron_whiten_eq,
           ("whiten", "Q0.5EQ1.5"): psgd.update_precond_kron_whiten_q0p5eq1p5}

    def __init__(self, prob, lr, lp, target, chart, basis, ema=0.99,
                 eig_every=10, probes=1):
        self.prob, self.lr, self.lp = prob, lr, lp
        self.probes = probes            # Newton pairs per step (diagnostic)
        self.target, self.chart, self.basis = target, chart, basis
        self.ema, self.eig_every = ema, eig_every
        self.th = prob.theta0.clone()
        self.m = torch.zeros(D1, D2)
        self.a = torch.zeros(D1, D2)
        self.t = 0
        self.QLe = None
        self.U = prob.R if basis == "oracle" else None
        if basis == "oracle":           # true Kronecker eigenbasis
            self.basis = "eig"
            self._frozen = True
        else:
            self._frozen = False

    def _Q(self):
        Q1, Q2 = self.QLe[0][0]
        return Q1, Q2

    def _coords(self, X):            # X -> coordinates of the diagonal
        if self.basis == "eig":
            U1, U2 = self.U
            return U1.T @ X @ U2
        Q1, Q2 = self._Q()
        return Q1 @ X @ Q2.T

    def _back(self, Y):              # adjoint map back to parameter space
        if self.basis == "eig":
            U1, U2 = self.U
            return U1 @ Y @ U2.T
        Q1, Q2 = self._Q()
        return Q1.T @ Y @ Q2

    def _b(self):
        if self.basis == "eig":
            return torch.ones(D1, D2)
        Q1, Q2 = self._Q()
        Q1i, Q2i = torch.linalg.inv(Q1), torch.linalg.inv(Q2)
        return torch.outer((Q1i ** 2).sum(0), (Q2i ** 2).sum(0))

    def _sigma(self):
        ahat = self.a / (1 - self.ema ** self.t)
        return (self._b() / (ahat + 1e-30)).sqrt()

    def step(self):
        p = self.prob
        g = p.grad(self.th)
        if self.target == "newton":
            v = p.probe()
            h = p.Hv(v)
        if self.QLe is None:
            if self.target == "newton":
                scale = (v.pow(2).mean()) ** 0.25 * (h.pow(4).mean()) ** (-1 / 8)
                self.QLe = psgd.init_kron(h, float(scale), float("inf"),
                                          float("inf"), self.chart)
            else:
                scale = (g.pow(4).mean()) ** (-1 / 8)
                self.QLe = psgd.init_kron(g, float(scale), float("inf"),
                                          float("inf"), self.chart)
        upd = self.UPD[(self.target, self.chart)]
        pairs = [(v, h)] if self.target == "newton" else None
        if self.target == "newton":
            for _ in range(self.probes - 1):
                vv = p.probe()
                pairs.append((vv, p.Hv(vv)))
            for vv, hh in pairs:
                upd(*self.QLe, vv, hh, lr=self.lp)
        else:
            upd(*self.QLe, g, lr=self.lp)
        if (self.basis == "eig" and not self._frozen
                and (self.U is None or self.t % self.eig_every == 0)):
            Q1, Q2 = self._Q()
            self.U = (torch.linalg.eigh(Q1.T @ Q1)[1],
                      torch.linalg.eigh(Q2.T @ Q2)[1])
        if self.target == "newton":
            zz = sum(self._coords(hh) ** 2 for _, hh in pairs) / len(pairs)
        else:
            zz = self._coords(g) ** 2
        self.t += 1
        self.a.mul_(self.ema).add_(zz, alpha=1 - self.ema)
        b = min((self.t - 1) / self.t, 0.9)
        self.m.mul_(b).add_(g, alpha=1 - b)
        self.th -= self.lr * self.apply_P(self.m)

    def theta(self):
        return self.th

    def apply_P(self, X):
        return self._back(self._sigma() * self._coords(X))


class QSQDenseArm:
    """Q^T Sigma Q-PSGD with dense Kron Q fitted online to the FULL Q^T Sigma Q
    criterion (not to the pure-Kron criterion): per Newton pair (v, h = H v),
    X = Q1 h Q2^T, Y = Q1^{-T} v Q2^{-1}, c = sum(s * X^2) + sum(Y^2 / s);
    Lie-group step dQ_k = -lp * (T1 - T2) Q_k / ||T1 + T2||_2 on each factor;
    s_i = sqrt(b_i / a_i), a = bias-corrected EMA of X^2 (current coords),
    b = diag(Q^{-T} Q^{-1}) exactly (probe covariance I)."""

    def __init__(self, prob, lr, lp, ema=0.99, probes=1, warm=0):
        self.prob, self.lr, self.lp = prob, lr, lp
        self.ema, self.probes, self.warm = ema, probes, warm
        self.th = prob.theta0.clone()
        self.m = torch.zeros(D1, D2)
        self.a = torch.zeros(D1, D2)
        self.t = 0
        self.Q1 = self.Q2 = None

    def _b(self):
        Q1i, Q2i = torch.linalg.inv(self.Q1), torch.linalg.inv(self.Q2)
        return torch.outer((Q1i ** 2).sum(0), (Q2i ** 2).sum(0)), Q1i, Q2i

    def _sigma(self):
        ahat = self.a / (1 - self.ema ** self.t)
        return (self._b()[0] / (ahat + 1e-30)).sqrt()

    def _fit(self, v, h):
        s = self._sigma() if self.t > 0 else torch.ones_like(self.a)
        _, Q1i, Q2i = self._b()
        X = self.Q1 @ h @ self.Q2.T
        Y = Q1i.T @ v @ Q2i
        SX, YS = s * X, Y / s
        # left factor: X -> (I+E)X, Y -> (I-E^T)Y
        A1, B1 = SX @ X.T, Y @ YS.T
        # right factor: X -> X(I+E)^T, Y -> Y(I-E)
        A2, B2 = SX.T @ X, Y.T @ YS
        for k, (A, B) in enumerate(((A1, B1), (A2, B2))):
            nrm = torch.linalg.matrix_norm(A + B, ord=2) + 1e-30
            G = (A - B) / nrm
            if k == 0:
                self.Q1 = self.Q1 - self.lp * G @ self.Q1
            else:
                self.Q2 = self.Q2 - self.lp * G @ self.Q2

    def _balance(self):
        n1 = self.Q1.abs().max(); n2 = self.Q2.abs().max()
        r = (n1 / n2).sqrt()
        self.Q1 = self.Q1 / r; self.Q2 = self.Q2 * r

    def step(self):
        p = self.prob
        g = p.grad(self.th)
        pairs = []
        for _ in range(self.probes):
            v = p.probe(); pairs.append((v, p.Hv(v)))
        if self.Q1 is None:
            v, h = pairs[0]
            scale = float((v.pow(2).mean()) ** 0.25 * (h.pow(4).mean()) ** (-1 / 8))
            self.Q1 = math.sqrt(scale) * torch.eye(D1)
            self.Q2 = math.sqrt(scale) * torch.eye(D2)
        for v, h in pairs:
            self._fit(v, h)
        # second moment of Q h in the updated coordinates
        zz = sum((self.Q1 @ h @ self.Q2.T) ** 2 for _, h in pairs) / len(pairs)
        if self.t % 100 == 0:
            self._balance()
        self.t += 1
        self.a.mul_(self.ema).add_(zz, alpha=1 - self.ema)
        b = min((self.t - 1) / self.t, 0.9)
        self.m.mul_(b).add_(g, alpha=1 - b)
        if self.t > self.warm:
            self.th -= self.lr * self.apply_P(self.m)

    def theta(self):
        return self.th

    def apply_P(self, X):
        Q1, Q2 = self.Q1, self.Q2
        return Q1.T @ (self._sigma() * (Q1 @ X @ Q2.T)) @ Q2


class SOAPArm:
    def __init__(self, prob, lr, one_minus_sb):
        self.prob = prob
        self.th = prob.theta0.clone().requires_grad_(True)
        self.opt = SOAP([self.th], lr=lr, betas=(0.95, 0.95),
                        shampoo_beta=1 - one_minus_sb, weight_decay=0.0,
                        precondition_frequency=10)

    def step(self):
        with torch.no_grad():
            self.th.grad = self.prob.grad(self.th.detach())
            self.opt.step()

    def theta(self):
        return self.th.detach()

    def apply_P(self, X):
        st = self.opt.state[self.th]
        eps = self.opt.param_groups[0]["eps"]
        Y = self.opt.project(X, st)
        Y = Y / (st["exp_avg_sq"].sqrt() + eps)
        return self.opt.project_back(Y, st)


ARMS = {
    "PSGD Kron (Newton)": lambda pr, lr, lp: PSGDArm(pr, lr, lp, False),
    "PSGD Kron (whitening)": lambda pr, lr, lp: PSGDArm(pr, lr, lp, True),
    "QSQ-PSGD (Newton, triangular Q)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "newton", "EQ", "chart"),
    "QSQ-PSGD (Newton, symmetric Q)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "newton", "Q0.5EQ1.5", "chart"),
    "QSQ-PSGD (Newton, eigenbasis Q)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "newton", "Q0.5EQ1.5", "eig"),
    "QSQ-PSGD (whitening, eigenbasis Q)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "whiten", "Q0.5EQ1.5", "eig"),
    "SOAP": lambda pr, lr, lp: SOAPArm(pr, lr, lp),
}
# Diagnostic arms (not in the default run): does the online QSQ Newton fit
# fail for lack of pairs (basis identifiability) or for another reason?
DIAG_ARMS = {
    "QSQ-PSGD (Newton, eigenbasis Q, 8 probes/step)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "newton", "Q0.5EQ1.5", "eig",
                                  probes=8),
    "QSQ-PSGD (Newton, eigenbasis Q, 32 probes/step)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "newton", "Q0.5EQ1.5", "eig",
                                  probes=32),
    "QSQ-PSGD (Newton, oracle eigenbasis, diagnostic)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "newton", "Q0.5EQ1.5",
                                  "oracle"),
    "QSQ-PSGD (Newton, dense Q)":
        lambda pr, lr, lp: QSQDenseArm(pr, lr, lp),
    "QSQ-PSGD (Newton, dense Q, ema 0.999)":
        lambda pr, lr, lp: QSQDenseArm(pr, lr, lp, ema=0.999),
    "QSQ-PSGD (Newton, eigenbasis Q, 1 probe, ema 0.999)":
        lambda pr, lr, lp: QSQArm(pr, lr, lp, "newton", "Q0.5EQ1.5", "eig",
                                  ema=0.999),
}
ARMS_ALL = dict(ARMS, **DIAG_ARMS)
P_GRID = {"SOAP": [0.01, 0.03, 0.1]}
DEFAULT_P_GRID = [0.03, 0.1, 0.3]


def run(name, spectrum, seed, lr, lp, steps, curve=False):
    torch.manual_seed(30_000 + seed)
    prob = Problem(seed, spectrum)
    arm = ARMS_ALL[name](prob, lr, lp)
    tail, cur = [], []
    for t in range(steps):
        arm.step()
        th = arm.theta()
        if not torch.isfinite(th).all():
            return dict(final=float("inf"), curve=cur, cond=None)
        if t >= steps - 250:
            tail.append(prob.f(th))
        if curve and t % 25 == 0:
            cur.append(prob.f(th))
    out = dict(final=float(np.mean(tail)), curve=cur)
    if curve:
        try:
            out["cond"] = cond_of(arm.apply_P, prob.H)
        except Exception as e:  # noqa: BLE001
            out["cond"] = None
            out["cond_error"] = repr(e)
    return out


_W = {"fn": None, "child": False}


def _wcall(t):
    _W["child"] = True
    torch.set_num_threads(1)
    return _W["fn"](*t)


def pmap(fn, items):
    import multiprocessing as mp
    n = int(os.environ.get("NQ_PROCS", "1"))
    if n <= 1 or _W["child"] or not items:
        return [fn(*a) for a in items]
    _W["fn"] = fn
    with mp.get_context("fork").Pool(min(n, len(items))) as pool:
        return pool.map(_wcall, items, chunksize=1)


def select(name, spectrum, steps, lr_grid, p_grid, max_ext=6):
    table = {}
    lr_grid, p_grid = sorted(lr_grid), sorted(p_grid)
    for _ in range(max_ext + 1):
        todo = [(lp, lr, sd) for lp in p_grid for lr in lr_grid
                for sd in SEL_SEEDS if (lp, lr) not in table]
        outs = pmap(lambda lp, lr, sd: run(name, spectrum, sd, lr, lp,
                                           steps)["final"], todo)
        acc = {}
        for (lp, lr, sd), f in zip(todo, outs):
            acc.setdefault((lp, lr), []).append(f)
        for k, fs in acc.items():
            table[k] = (float(np.mean(fs)) if np.all(np.isfinite(fs))
                        else math.inf)
        blp, blr = min(table, key=lambda k: table[k])
        ext = False
        if blr == lr_grid[0]:
            lr_grid = [lr_grid[0] / LR_STEP] + lr_grid
            ext = True
        elif blr == lr_grid[-1]:
            lr_grid = lr_grid + [lr_grid[-1] * LR_STEP]
            ext = True
        cap = 0.3 if name == "SOAP" else 3.0
        if blp == p_grid[0]:
            p_grid = [p_grid[0] / LR_STEP] + p_grid
            ext = True
        elif blp == p_grid[-1] and p_grid[-1] * LR_STEP <= cap:
            p_grid = p_grid + [p_grid[-1] * LR_STEP]
            ext = True
        if not ext:
            break
    blp, blr = min(table, key=lambda k: table[k])
    edge = dict(lr_edge=blr in (lr_grid[0], lr_grid[-1]),
                p_edge=blp in (p_grid[0], p_grid[-1]))
    return blr, blp, edge, [dict(lp=k[0], lr=k[1], sel=v)
                            for k, v in sorted(table.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--spectra", default="shuffled,kron")
    ap.add_argument("--arms", default="|".join(ARMS),
                    help="arm names separated by |")
    ap.add_argument("--tag", default="trek_qsq_noisy_quadratic")
    ap.add_argument("--merge", default="",
                    help="comma-separated tags to merge into --tag")
    args = ap.parse_args()
    if args.merge:
        res, proto = {}, None
        for t in args.merge.split(","):
            with open(os.path.join(OUT, f"{t}.json")) as f:
                d = json.load(f)
            res.update(d["results"])
            proto = d["protocol"]
        proto["merged_from"] = args.merge
        with open(os.path.join(OUT, f"{args.tag}.json"), "w") as f:
            json.dump(dict(protocol=proto, results=res), f, indent=1)
        figure(res, args.steps, args.tag)
        return
    lr_grid0 = [float(x) for x in np.logspace(-2.5, -0.5, 5)]
    res = {}
    t0 = time.time()
    for spectrum in args.spectra.split(","):
        res[spectrum] = {}
        for name in args.arms.split("|"):
            pg = P_GRID.get(name, DEFAULT_P_GRID)
            blr, blp, edge, tab = select(name, spectrum, args.steps,
                                         lr_grid0, pg)
            reps = pmap(lambda sd: run(name, spectrum, sd, blr, blp,
                                       args.steps, curve=True),
                        [(sd,) for sd in REP_SEEDS])
            fin = np.array([r["final"] for r in reps])
            conds = [r.get("cond") for r in reps]
            res[spectrum][name] = dict(
                lr=blr, precond_lr=blp, edge=edge, grid=tab,
                final_per_seed=[float(x) for x in fin],
                final_mean=float(fin.mean()),
                final_std=float(fin.std(ddof=1)),
                cond_per_seed=conds,
                cond_median=(float(np.median([c for c in conds if c]))
                             if any(conds) else None),
                curve_mean=[float(x) for x in
                            np.mean([r["curve"] for r in reps], 0)]
                if all(len(r["curve"]) for r in reps) else None)
            print(f"{spectrum:9s} {name:36s} lr={blr:.3g} p={blp:.3g} "
                  f"edge={edge} final {fin.mean():.4e} ± "
                  f"{fin.std(ddof=1):.1e} cond med "
                  f"{res[spectrum][name]['cond_median']} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
        # paired differences vs PSGD Kron (Newton)
        from scipy.stats import t as tdist
        ref = res[spectrum].get("PSGD Kron (Newton)")
        if ref:
            for name, r in res[spectrum].items():
                d = np.array(r["final_per_seed"]) - np.array(ref["final_per_seed"])
                if np.all(np.isfinite(d)) and name != "PSGD Kron (Newton)":
                    h = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                    r["paired_vs_kron_newton"] = dict(
                        mean=float(d.mean()), ci95=[float(d.mean() - h),
                                                    float(d.mean() + h)])
    out = dict(protocol=dict(
        n=N, shape=[D1, D2], sigma=SIGMA, steps=args.steps,
        selection_seeds=SEL_SEEDS, report_seeds=REP_SEEDS,
        metric="mean f(theta) over last 250 steps; f* = 0",
        spectra={"shuffled": "logspace(0,3,1024) shuffled, mean 1",
                 "kron": "kron(logspace(0,1.5,32), logspace(0,1.5,32)), mean 1"},
        momentum="0.9 (PSGD/QSQ); SOAP betas (0.95, 0.95)",
        qsq_diag_ema=0.99, eig_refresh=10, std="sample (ddof=1)"),
        results=res)
    p = os.path.join(OUT, f"{args.tag}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {p}")
    figure(res, args.steps, args.tag)


def figure(res, steps, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_BG, C_TEXT = "#e8e4df", "#12151a"
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG,
        "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "axes.edgecolor": "#d4cfc9", "font.family": "sans-serif",
        "font.size": 12, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": 180})
    style = {"PSGD Kron (Newton)": ("#7a3535", "-"),
             "PSGD Kron (whitening)": ("#7a3535", "--"),
             "QSQ-PSGD (Newton, triangular Q)": ("#8a6f4d", "-"),
             "QSQ-PSGD (Newton, symmetric Q)": ("#9b8ba5", "-"),
             "QSQ-PSGD (Newton, eigenbasis Q)": ("#a05656", "-"),
             "QSQ-PSGD (whitening, eigenbasis Q)": ("#a05656", "--"),
             "SOAP": ("#4c5159", "-")}
    specs = list(res)
    fig, axes = plt.subplots(1, len(specs), figsize=(5.0 * len(specs), 5.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sp in zip(axes, specs):
        for name, r in res[sp].items():
            if not r.get("curve_mean"):
                continue
            c, ls = style.get(name, ("#b3a48f", "-"))
            xs = np.arange(len(r["curve_mean"])) * 25
            ax.plot(xs, r["curve_mean"], color=c, ls=ls, lw=1.8,
                    label=f"{name}")
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_title(f"{sp} spectrum, $n=1024$, cond $10^3$ (5 seeds)",
                     fontsize=12.5)
    axes[0].set_ylabel(r"$f(\theta_t)$ (mean over seeds)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False,
               fontsize=11.5, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    p = os.path.join(OUT, f"{tag}.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    if "--plot" in sys.argv:   # plot-only from the saved JSON
        with open(os.path.join(OUT, "trek_qsq_noisy_quadratic.json")) as f:
            d = json.load(f)
        figure(d["results"], d["protocol"]["steps"], "trek_qsq_noisy_quadratic")
    else:
        main()
