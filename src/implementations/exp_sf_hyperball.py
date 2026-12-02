#!/usr/bin/env python3
"""Schedule-Free on the per-row hyperball.

Testbed: the series' char-GPT on tiny-shakespeare (2 layers, d=128, 4 heads, block 128, plain ReLU^2 MLP, healthy
init), imported from exp_dead_neurons.py.  2500 steps, batch 32.  The eight hidden matrices (qkv, proj, fc1, fc2 of
each block) are the blocks that may be constrained; a "row" is one output unit (dim 0 of the nn.Linear weight).

Schedule-Free AdamW (Defazio et al. 2024, arXiv:2405.15682), notation of the paper:
    y_t     = (1 - beta) z_t + beta x_t                gradient point (lives in the model during training)
    z_{t+1} = z_t - gamma_t * adam(g(y_t))             base iterate
    x_{t+1} = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}      average (evaluated / returned)
    c_{t+1} = gamma_t^2 / sum_{i<=t} gamma_i^2         (warmup weighting; gamma_t = lr * min(1, (t+1)/100))

Arms (all matrix blocks; embeddings/LN/head always follow the arm's unconstrained rule):
  adamw         AdamW, warmup + cosine (the series' schedule)
  adamw_ball    AdamW, warmup + cosine, matrix rows retracted to norm 1 after every step
  muon          Muon (NS5 of the Nesterov momentum, lerp form), warmup + cosine, rest on AdamW 3e-3
  sf            Schedule-Free AdamW, unconstrained
  sf_wz         z and x on the row sphere (normalize after the z step and after the average); y = lerp, NOT normalized
  sf_xyz        x, y, z all on the row sphere, normalized-lerp (nlerp) averages
  sf_xyz_slerp  x, y, z all on the row sphere, geodesic (slerp) averages
  sf_xyz_chord  z, y on the sphere; x = row-normalization of the exact weighted chordal mean (accumulator a in the ball)
  sf_xyz_chord_exp  as sf_xyz_chord, but the gradient is the normalization VJP (tangent at y) and z moves by the exact
                exp-map step of the tangent-projected Adam step (Danil Akhtiamov's per-row hyperball z step, pers. comm.)
  sf_xyz_slerp_exp  Akhtiamov's W/Z step extended to all three SF states: tangent gradient, exp-map z step, and x, y
                moved along great circles (slerp), so every sequence moves geodesically on the row sphere
  sfk_xyz_chord_exp, sfk_xyz_slerp_exp   the same two, with the PSGD direction (fitted on the tangent gradient)
  psgd_ball     PSGD (psgd.py KronWhiten fit, Q0.5EQ1.5, max_skew=1, on raw gradients; Nesterov momentum 0.95;
                online eigenbasis clip as in psgd_eigenbasis_clip.py; joint RMS clip 1), warmup + cosine, rows retracted
  psgd          the same PSGD, unconstrained
  sfk_xyz_chord Schedule-Free with the PSGD direction (by default no inner momentum; see mom=) as the base step on z;
                otherwise sf_xyz_chord.  Non-matrix params on SF-Adam as in every sf arm.
  sfk           Schedule-Free PSGD, unconstrained

SF options (key=val): mom=0.9 inner momentum (ScheduleFree+; the base direction is applied to the EMA of g at y),
fitmom=1 fits the PSGD preconditioner on that momentum instead of the raw gradient, beta_end / r = ScheduleFree+'s
upward beta anneal and t^r averaging weights, fstar=F turns on the SF-SPS Polyak step
gamma = lr * min(cap, [f(y) - F + beta<g, z - x>]_+ / sum_i lr_i <g_i, d_i>) (sps_beta: EMA of the denominator),
wmax=1 uses ScheduleFree+'s gamma_max^2 in the averaging weights instead of gamma_t^2;
sched=cos|wsdF multiplies the step (the Polyak cap) by a cosine or a linear decay over the last fraction F.

Readout (every sf/sfk arm, logged as val_eswa): curvature-conditioned average in the base optimizer's own modes, after
PR #434 of modded-nanogpt ("Eigen-SWA"): x_e = z + M (x - z) with per-mode weight
lambda = -0.2 + 1.2 sigmoid(zscore(log v)); modes = coordinates with v = Adam second moment (SF-Adam), or the online
eigenbasis of P_L (x) P_R with v_ij = 1/(p_i q_j)^2 (SF-PSGD, P ~ Sigma^-1/2).  Then rows renormalized on the ball.

Modes:
  run ARM LR SEED [key=val ...]   one run -> RUNDIR/<tag>.json
  consolidate                     RUNDIR/*.json -> assets/images/sf_hyperball_runs.json
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("DN_FRAC", "0.0")
import exp_dead_neurons as base  # noqa: E402
import psgd as li  # noqa: E402

RUNDIR = os.environ.get("SF_RUNDIR", os.path.join(HERE, "..", "..", "output", "sf_hyperball"))
OUT = base.OUT
STEPS, WARMUP = base.STEPS, base.WARMUP
B1, B2, EPS = 0.9, 0.95, 1e-8          # SF interpolation beta = Adam beta1 slot; Adam beta2 as in the series
LR_REST_SCHED = 3e-3                   # the series' AdamW lr for non-matrix params under the cosine schedule


def warm(t):
    return min(1.0, (t + 1) / WARMUP)


def decay(t, kind):
    """Step-size decay on top of the warmup: none, cos (the series' cosine), or wsdF (linear to 0 over the last F)."""
    if kind in (None, "none"):
        return 1.0
    if kind == "cos":
        return 0.5 * (1 + math.cos(math.pi * t / STEPS))
    assert kind.startswith("wsd")
    f = float(kind[3:])
    t0 = (1 - f) * STEPS
    return 1.0 if t < t0 else max(0.0, (STEPS - t) / (STEPS - t0))


def rownorm(W):
    return W / W.norm(dim=1, keepdim=True).clamp_min(1e-12)


def slerp_rows(a, b, s):
    """Geodesic interpolation row by row: s=0 -> a, s=1 -> b (a, b unit rows)."""
    cos = (a * b).sum(1, keepdim=True).clamp(-1.0, 1.0)
    th = torch.acos(cos)
    sin = torch.sin(th)
    small = sin < 1e-6
    wa = torch.where(small, 1 - s, torch.sin((1 - s) * th) / sin.clamp_min(1e-12))
    wb = torch.where(small, torch.full_like(th, s), torch.sin(s * th) / sin.clamp_min(1e-12))
    return rownorm(wa * a + wb * b)


def _skew_lb(A):
    return li.norm_lower_bound_skh(A)


def jacobi_lie_step(R, q, c=0.1, mu_max=0.5):
    """One damped Jacobi/Newton step of R (rows = basis) towards the eigenbasis of P = q^T q (no eigh, no QR)."""
    Bq = q @ R.T
    A = Bq.T @ Bq
    a = torch.diagonal(A)
    D = a[:, None] - a[None, :]
    delta = c * a.abs().mean()
    Om = A * D / (D * D + delta * delta + 1e-30)
    Om.fill_diagonal_(0.0)
    Om = Om * min(1.0, mu_max / max(float(_skew_lb(Om)), 1e-30))
    OR = Om @ R
    R = R + OR + 0.5 * Om @ OR
    return 1.5 * R - 0.5 * R @ (R.T @ R)


class KronEig:
    """Our best PSGD, in torch: psgd.py's KronWhiten fit (Q0.5EQ1.5, max_skew=1: dense on the short side, diagonal on
    the long side of a rectangular block) on raw gradients, then the online-eigenbasis clip of psgd_eigenbasis_clip.py
    (tau=2, s-EMA 0.99, mu_max 0.5, c 0.1) and a joint RMS clip at 1.  direction(grads, ds): fit on grads, return the
    clipped preconditioned ds."""

    def __init__(self, lr_p=1.0, tau=2.0, s_beta=0.99, max_skew=1.0):
        self.lr_p, self.tau, self.s_beta, self.max_skew = lr_p, tau, s_beta, max_skew
        self.QLe, self.t = None, 0

    def factors(self, i):
        return self.QLe[i][0][0]

    def bases(self, i):
        return self.R[i]

    @torch.no_grad()
    def direction(self, grads, ds):
        if self.QLe is None:
            scale = max(float(torch.mean(g.abs() ** 4)) for g in grads)
            scale = (scale + 1e-36) ** (-1 / 8)
            self.QLe = [li.init_kron(g, scale, float("inf"), self.max_skew, "Q0.5EQ1.5") for g in grads]
            self.R = [[torch.eye(q.shape[0], device=q.device, dtype=q.dtype) if q.dim() == 2 else None for q in self.factors(i)] for i in range(len(grads))]
            self.s = [0.0] * len(grads)
        self.t += 1
        us = []
        for i, (g, d) in enumerate(zip(grads, ds)):
            li.update_precond_kron_whiten_q0p5eq1p5(*self.QLe[i], g, lr=self.lr_p, betaL=0.9, damping=1e-9)
            w = li.precond_grad_kron(*self.QLe[i], d)
            for k, q in enumerate(self.factors(i)):
                if q.dim() == 2:
                    self.R[i][k] = jacobi_lie_step(self.R[i][k], q)
            self.s[i] = self.s_beta * self.s[i] + (1 - self.s_beta) * float((w * w).mean())
            sh = self.s[i] / (1 - self.s_beta ** self.t)
            RL, RR = self.R[i]
            W = w / math.sqrt(sh)
            if RL is not None:
                W = RL @ W
            if RR is not None:
                W = W @ RR.T
            W = W.clamp(-self.tau, self.tau)
            if RL is not None:
                W = RL.T @ W
            if RR is not None:
                W = W @ RR
            us.append(W * math.sqrt(sh))
        rms = math.sqrt(sum(float((u * u).sum()) for u in us) / sum(u.numel() for u in us))
        f = min(1.0, 1.0 / max(rms, 1e-30))
        return [u * f for u in us]

    @torch.no_grad()
    def log_var(self, i):
        """log of the per-mode gradient variance implied by P ~ Sigma^-1/2: v_ij = 1/(p_i q_j)^2, in the tracked basis."""
        ps = []
        for q, R in zip(self.factors(i), self.R[i]):
            if q.dim() == 2:
                Bq = q @ R.T
                ps.append(torch.diagonal(Bq.T @ Bq).clamp_min(1e-30))
            else:
                ps.append((q * q).clamp_min(1e-30))
        return -2 * (ps[0].log()[:, None] + ps[1].log()[None, :])

    @torch.no_grad()
    def to_modes(self, i, X, inverse=False):
        RL, RR = self.R[i]
        if not inverse:
            X = RL @ X if RL is not None else X
            return X @ RR.T if RR is not None else X
        X = RL.T @ X if RL is not None else X
        return X @ RR if RR is not None else X


ESWA_LO, ESWA_HI = -0.2, 1.0


def eswa_lambda(logv, lo=None):
    lo = ESWA_LO if lo is None else lo
    sc = (logv - logv.mean()) / logv.std(unbiased=False).clamp_min(1e-12)
    return lo + (ESWA_HI - lo) * torch.sigmoid(sc)


class SFAdam:
    """Schedule-Free AdamW (no weight decay), optional per-row sphere for flagged params.
    The model parameter holds y; self.z and self.x hold the other two sequences."""

    def __init__(self, params, lrs, ball, mode, beta=B1, kron=None, nk=0, mom=0.0, fitmom=0, fstar=None,
                 beta_end=None, r=0.0, sps_beta=0.0, sched=None, wmax=0, mom_rest=None, nmat=0, wpow=2.0):
        self.params, self.lrs, self.ball, self.mode, self.beta = params, lrs, ball, mode, beta
        self.kron, self.nk = kron, nk                             # params[:nk] take the KronEig direction
        self.mom, self.fitmom = mom, fitmom                       # inner momentum (ScheduleFree+): EMA of g at y
        self.m = [torch.zeros_like(p) for p in params]
        self.mom_rest, self.nmat = (mom if mom_rest is None else mom_rest), nmat   # params[nmat:] use mom_rest
        self.fstar, self.sps_beta, self.den = fstar, sps_beta, None   # SF-SPS Polyak step (None: off)
        self.beta0, self.beta_end, self.r = beta, beta_end, r     # SF+ extras: beta annealed upward, t^r weights
        self.wpow = wpow                                          # averaging weight gamma^wpow (SF: 2)
        self.wmax, self.rmax = wmax, 0.0                          # SF+: weights use gamma_max^2 (largest step so far)
        self.sched = sched                                        # optional decay of the step (and of the Polyak cap)
        self.z = [p.detach().clone() for p in params]
        self.x = [p.detach().clone() for p in params]
        self.a = [p.detach().clone() for p in params]          # chordal accumulator (sf_xyz_chord)
        self.v = [torch.zeros_like(p) for p in params]
        self.t, self.wsum = 0, 0.0
        self.diag = {}

    @torch.no_grad()
    def step(self, loss=None):
        t = self.t
        self.t += 1
        if self.beta_end is not None:                         # SF+: interpolation beta annealed upward (linear)
            self.beta = self.beta0 + (self.beta_end - self.beta0) * t / max(1, STEPS - 1)
        bc2 = 1 - B2 ** (t + 1)
        angs, chords = [], []
        exp = self.mode.endswith("_exp")
        avg = self.mode[:-4] if exp else self.mode
        if exp:                                               # VJP of row-normalization at unit y: tangent part
            for i, p in enumerate(self.params):
                if self.ball[i]:
                    p.grad = p.grad - (p.grad * p).sum(1, keepdim=True) * p
        for i, p in enumerate(self.params):
            bt = min(t / (1 + t), self.mom if i < self.nmat else self.mom_rest)   # inner momentum, bias-corrected
            self.m[i].mul_(bt).add_(p.grad, alpha=1 - bt)
            self.v[i].mul_(B2).addcmul_(p.grad, p.grad, value=1 - B2)
        if self.kron is not None:
            gk = [p.grad for p in self.params[:self.nk]]
            mk = self.m[:self.nk]
            self.kdir = self.kron.direction(mk if self.fitmom else gk, mk)
        steps = [self.kdir[i] if i < self.nk else self.m[i] / ((self.v[i] / bc2).sqrt() + EPS)
                 for i in range(len(self.params))]
        cap = warm(t) * decay(t, self.sched)                  # step multiplier on every lr (Polyak: its cap)
        rho = cap
        if self.fstar is not None:                            # SF-SPS: [f(y) - f* + beta<g, z - x>]_+ / sum lr_i <g_i, d_i>
            num = loss - self.fstar + self.beta * sum(float((p.grad * (z - x)).sum())
                                                      for p, z, x in zip(self.params, self.z, self.x))
            den = sum(lr * float((p.grad * d).sum()) for lr, p, d in zip(self.lrs, self.params, steps))
            self.den = den if self.den is None else self.sps_beta * self.den + (1 - self.sps_beta) * den
            sps = max(num, 0.0) / max(self.den, 1e-12)
            rho = min(cap, sps)
            self.diag["sps_capped"] = self.diag.get("sps_capped", 0) + (sps >= cap)
            self.diag["sps_rho_sum"] = self.diag.get("sps_rho_sum", 0.0) + rho
            self.diag["sps_logratio_sum"] = self.diag.get("sps_logratio_sum", 0.0) + math.log(max(sps, 1e-12) / cap)
        self.rmax = max(self.rmax, rho)
        w = (self.rmax if self.wmax else rho) ** self.wpow * (t + 1) ** self.r   # c uses gamma_t^2 (SF+: gamma_max^2 t^r)
        self.wsum += w
        c = w / self.wsum if self.wsum > 0 else 1.0
        for i, p in enumerate(self.params):
            gam = self.lrs[i] * rho
            z, x = self.z[i], self.x[i]
            step = steps[i]
            if self.ball[i] and exp:
                U = -gam * step
                U = U - (U * z).sum(1, keepdim=True) * z          # tangent at z
                n = U.norm(dim=1, keepdim=True)
                z.copy_(rownorm(torch.cos(n) * z + torch.sin(n) * U / n.clamp_min(1e-12)))   # exact geodesic step
            else:
                z.add_(step, alpha=-gam)
            if not self.ball[i]:
                x.lerp_(z, c)
                p.copy_(z.lerp(x, self.beta))
                continue
            z.copy_(rownorm(z))
            if avg == "wz":
                x.copy_(rownorm(x.lerp(z, c)))
                p.copy_(z.lerp(x, self.beta))                  # y off the sphere (rows slightly short)
            elif avg == "xyz":
                x.copy_(rownorm(x.lerp(z, c)))
                p.copy_(rownorm(z.lerp(x, self.beta)))
            elif avg == "slerp":
                x.copy_(slerp_rows(x, z, c))
                p.copy_(slerp_rows(z, x, self.beta))
            elif avg == "chord":
                self.a[i].lerp_(z, c)
                x.copy_(rownorm(self.a[i]))
                p.copy_(rownorm(z.lerp(x, self.beta)))
                chords.append(float(self.a[i].norm(dim=1).mean()))
            angs.append(float(torch.acos((rownorm(x) * z).sum(1).clamp(-1, 1)).mean()))
        if angs:
            self.diag.update(angle_xz=float(np.mean(angs)), chord_norm=float(np.mean(chords)) if chords else None,
                             c=c, rho=rho)

    @torch.no_grad()
    def eswa(self, nmat, lo=None):
        """Curvature-conditioned readout of the first nmat params (PR #434 rule, anchor z): x_e = z + M(x - z)."""
        out = []
        for i in range(nmat):
            z, x = self.z[i], self.x[i]
            if self.kron is not None and i < self.nk:
                lam = eswa_lambda(self.kron.log_var(i), lo)
                xe = z + self.kron.to_modes(i, lam * self.kron.to_modes(i, x - z), inverse=True)
            else:
                lam = eswa_lambda(self.v[i].clamp_min(self.v[i].max().clamp_min(1e-30) * 1e-12).log(), lo)
                xe = z + lam * (x - z)
            out.append(rownorm(xe) if self.ball[i] else xe)
        return out

    @torch.no_grad()
    def swap(self):
        """Exchange model params (y) with x, for evaluation; call twice to restore."""
        for p, x in zip(self.params, self.x):
            tmp = p.detach().clone()
            p.copy_(x)
            x.copy_(tmp)


def run(arm, lr, seed, hyper):
    model, _ = base.make_model(seed, "healthy")
    mats, rest = model.split_params()
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(10_000 + seed)
    log = []
    ball = arm in ("adamw_ball", "psgd_ball") or arm.startswith("sf_") or arm.startswith("sfk_")
    if ball:
        with torch.no_grad():
            for p in mats:
                p.copy_(rownorm(p))

    if arm.startswith("sf"):
        lr_rest = float(hyper.get("lr_rest", lr))
        params = mats + rest
        lrs = [lr] * len(mats) + [lr_rest] * len(rest)
        flags = [ball] * len(mats) + [False] * len(rest)
        mode = {"sf": "none", "sf_wz": "wz", "sf_xyz": "xyz", "sf_xyz_slerp": "slerp", "sf_xyz_chord": "chord",
                "sf_xyz_chord_exp": "chord_exp", "sfk": "none", "sfk_xyz_chord": "chord",
                "sf_xyz_slerp_exp": "slerp_exp", "sfk_xyz_chord_exp": "chord_exp", "sfk_xyz_slerp_exp": "slerp_exp"}[arm]
        kron = KronEig(lr_p=float(hyper.get("lr_p", 1.0)), tau=float(hyper.get("tau", 2.0))) if arm.startswith("sfk") else None
        fs = hyper.get("fstar")
        opt = SFAdam(params, lrs, flags, mode, beta=float(hyper.get("beta", B1)), kron=kron, nk=len(mats) if kron else 0,
                     mom=float(hyper.get("mom", 0.0)), fitmom=int(hyper.get("fitmom", 0)),
                     fstar=None if fs is None else float(fs), sps_beta=float(hyper.get("sps_beta", 0.0)),
                     beta_end=None if "beta_end" not in hyper else float(hyper["beta_end"]), r=float(hyper.get("r", 0.0)),
                     sched=hyper.get("sched"), wmax=int(hyper.get("wmax", 0)), nmat=len(mats),
                     wpow=float(hyper.get("wpow", 2.0)),
                     mom_rest=None if "mom_rest" not in hyper else float(hyper["mom_rest"]))
        for t in range(STEPS):
            loss = model(*base.get_batch("train", g))
            for p in params:
                p.grad = None
            loss.backward()
            opt.step(loss.item())
            if t % base.LOG_EVERY == 0 or t == STEPS - 1:
                opt.swap()
                vx = base.val_loss(model)
                opt.swap()
                vy = base.val_loss(model)
                stash = [p.detach().clone() for p in params]
                los = [ESWA_LO] + ([0.5, 0.8, 0.9] if t == STEPS - 1 else [])
                ves = {}
                for lo in los:
                    with torch.no_grad():
                        for p, xe in zip(mats, opt.eswa(len(mats), lo)):
                            p.copy_(xe)
                        for p, x in zip(rest, opt.x[len(mats):]):
                            p.copy_(x)
                    ves["val_eswa" if lo == ESWA_LO else "val_eswa_lo%g" % lo] = base.val_loss(model)
                with torch.no_grad():
                    for p, st in zip(params, stash):
                        p.copy_(st)
                ve = ves.pop("val_eswa")
                opt.diag.update(ves)
                log.append(dict(step=t, val=vx, val_y=vy, val_eswa=ve, **opt.diag))
                if not math.isfinite(vx):
                    break
        _FINAL[:] = [model, opt]
        return log

    if arm in ("adamw", "adamw_ball"):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(B1, B2), weight_decay=0.0)
        for t in range(STEPS):
            for grp in opt.param_groups:
                grp["lr"] = lr * base.sched(t)
            loss = model(*base.get_batch("train", g))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if ball:
                with torch.no_grad():
                    for p in mats:
                        p.copy_(rownorm(p))
            if t % base.LOG_EVERY == 0 or t == STEPS - 1:
                log.append(dict(step=t, val=base.val_loss(model)))
        _FINAL[:] = [model, None]
        return log

    if arm in ("psgd", "psgd_ball"):
        adam = torch.optim.AdamW(rest, lr=LR_REST_SCHED, betas=(B1, B2), weight_decay=0.0)
        kron = KronEig(lr_p=float(hyper.get("lr_p", 1.0)), tau=float(hyper.get("tau", 2.0)))
        beta = float(hyper.get("mom", base.BETA))
        fitmom = int(hyper.get("fitmom", 0))                 # 1: fit Q on the Nesterov blend (psgd.py whiten_grad=False)
        mus = [torch.zeros_like(p) for p in mats]
        for t in range(STEPS):
            for grp in adam.param_groups:
                grp["lr"] = LR_REST_SCHED * base.sched(t)
            loss = model(*base.get_batch("train", g))
            adam.zero_grad(set_to_none=True)
            for p in mats:
                p.grad = None
            loss.backward()
            with torch.no_grad():
                bt = min(t / (1 + t), beta)
                ds = []
                for p, mu in zip(mats, mus):
                    mu.mul_(bt).add_(p.grad, alpha=1 - bt)
                    ds.append(mu * beta + p.grad * (1 - beta))       # Nesterov blend
                us = kron.direction(ds if fitmom else [p.grad for p in mats], ds)
                for p, u in zip(mats, us):
                    p.sub_(lr * base.sched(t) * u)
                    if ball:
                        p.copy_(rownorm(p))
            adam.step()
            if t % base.LOG_EVERY == 0 or t == STEPS - 1:
                log.append(dict(step=t, val=base.val_loss(model)))
                if not math.isfinite(log[-1]["val"]):
                    break
        _FINAL[:] = [model, None]
        return log

    assert arm == "muon"
    adam = torch.optim.AdamW(rest, lr=LR_REST_SCHED, betas=(B1, B2), weight_decay=0.0)
    bufs = [torch.zeros_like(p) for p in mats]
    for t in range(STEPS):
        for grp in adam.param_groups:
            grp["lr"] = LR_REST_SCHED * base.sched(t)
        loss = model(*base.get_batch("train", g))
        adam.zero_grad(set_to_none=True)
        for p in mats:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            for p, buf in zip(mats, bufs):
                buf.mul_(base.BETA).add_(p.grad, alpha=1 - base.BETA)
                sig = buf.mul(base.BETA).add(p.grad, alpha=1 - base.BETA)
                p.sub_(lr * base.sched(t) * base.ns5(sig))
        adam.step()
        if t % base.LOG_EVERY == 0 or t == STEPS - 1:
            log.append(dict(step=t, val=base.val_loss(model)))
    _FINAL[:] = [model, None]
    return log


_FINAL = []


def _kc(x):
    """kurtosis E x^4/(E x^2)^2 and crest max|x|/rms of a flattened tensor."""
    x = x.detach().float().cpu().double().flatten()
    m2 = float((x * x).mean())
    return float((x ** 4).mean()) / max(m2 * m2, 1e-300), float(x.abs().max()) / max(math.sqrt(m2), 1e-300)


def _p9010(v):
    v = v.detach().float().cpu().double().flatten()
    return float(torch.quantile(v, 0.9) / torch.quantile(v, 0.1).clamp_min(1e-300))


@torch.no_grad()
def outlier_stats(model, opt):
    """Opt-in (SF_OUTLIER=1) end-of-run weight/activation range statistics, on x for the sf arms."""
    if opt is not None:
        opt.swap()
    try:
        W = {}
        for n, p in model.named_parameters():
            if p.dim() != 2:
                continue
            k, c = _kc(p)
            rk = [_kc(r)[0] for r in p]
            rc = [_kc(r)[1] for r in p]
            W[n] = dict(kurt=k, crest=c, row_kurt=float(np.mean(rk)), row_crest=float(np.mean(rc)),
                        rownorm_p90_p10=_p9010(p.norm(dim=1)), colnorm_p90_p10=_p9010(p.norm(dim=0)))
        acts, hooks = {}, []
        for li_, b in enumerate(model.blocks):
            hooks.append(b.register_forward_pre_hook(lambda m, a, li_=li_: acts.__setitem__("resid_in%d" % li_, a[0])))
            hooks.append(b.fc1.register_forward_hook(lambda m, a, o, li_=li_: acts.__setitem__("mlp_pre%d" % li_, o)))
            hooks.append(b.fc2.register_forward_pre_hook(lambda m, a, li_=li_: acts.__setitem__("mlp_act%d" % li_, a[0])))
        x, _ = base.get_batch("val", torch.Generator().manual_seed(4242))
        model(x)
        for h in hooks:
            h.remove()
        A = {}
        for n, a in acts.items():
            k, c = _kc(a)
            ch = a.reshape(-1, a.shape[-1]).float().pow(2).mean(0).sqrt()
            A[n] = dict(kurt=k, crest=c, chanrms_p90_p10=_p9010(ch))
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    finally:
        if opt is not None:
            opt.swap()
    return dict(weights=W, acts=A), sd


def tag(arm, lr, seed, hyper):
    h = "".join("_%s%s" % kv for kv in sorted(hyper.items()))
    return "%s_lr%g_s%d%s" % (arm, lr, seed, h)


def main():
    mode = sys.argv[1]
    if mode == "run":
        arm, lr, seed = sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
        hyper = dict(kv.split("=") for kv in sys.argv[5:])
        os.makedirs(RUNDIR, exist_ok=True)
        path = os.path.join(RUNDIR, tag(arm, lr, seed, hyper) + ".json")
        if os.path.exists(path):
            print("exists", path)
            return
        t0 = time.time()
        log = run(arm, lr, seed, hyper)
        json.dump(dict(arm=arm, lr=lr, seed=seed, hyper=hyper, log=log, secs=time.time() - t0), open(path, "w"))
        if os.environ.get("SF_OUTLIER"):
            od = os.path.join(RUNDIR, "..", "sf_outliers")
            os.makedirs(od, exist_ok=True)
            st, sd = outlier_stats(*_FINAL)
            json.dump(dict(arm=arm, lr=lr, seed=seed, hyper=hyper, val=log[-1]["val"], **st),
                      open(os.path.join(od, tag(arm, lr, seed, hyper) + ".json"), "w"))
            torch.save(sd, os.path.join(od, tag(arm, lr, seed, hyper) + ".pt"))
        print("%s final val %.4f (%.0fs)" % (tag(arm, lr, seed, hyper), log[-1]["val"], time.time() - t0))
    elif mode == "consolidate":
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RUNDIR, "*.json")))]
        json.dump(dict(steps=STEPS, runs=runs), open(os.path.join(OUT, "sf_hyperball_runs.json"), "w"))
        print("consolidated", len(runs))


if __name__ == "__main__":
    main()
