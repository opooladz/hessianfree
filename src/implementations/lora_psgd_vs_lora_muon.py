#!/usr/bin/env python3
"""Experiments for the "LoRA-Muon is PSGD" post.

Compares, on low-rank (LoRA) optimization problems:
  - LoRA-Muon           (Cesista et al. 2026, Alg. 1; exact matrix functions)
  - mixed-criterion PSGD corner (ours; provably identical to LoRA-Muon)
  - PSGD metric fixed point     (Newton criterion on the factor metric: the
                                 gauge-invariant Riemannian update G_A S_B^{-1})
  - PSGD KronNewton     (Xi-Lin Li's psgd.py, unmodified, online fitting)
  - Spectron            (paper Alg. 5)
  - naive factor Muon   (msign per factor, no metric correction)
  - AdamW               (torch built-in, on factors)

plus the OGD comparison:
  - LoRA-Muon-OGD dual ascent (leloykun 2026-06-25 blog)   -- iterative
  - constrained PSGD (closed-form projected preconditioner) -- one shot

Figures follow the blog's dusty-rose house style.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from psgd import (KronNewton, KronWhiten, LRANewton,  # Xi-Lin Li's, unmodified
                  init_kron, precond_grad_kron,
                  update_precond_kron_newton_qeq,
                  update_precond_kron_whiten_qeq)

torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_BG, C_TEXT = "#e8e4df", "#12151a"
plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
    "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT,
    "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5,
    "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 180, "lines.solid_capstyle": "round",
})

STYLE = {  # name -> (color, linestyle)
    "PSGD KronNewton (Li, online)": ("#7a3535", "-"),
    "PSGD KronNewton (joint, deep-tuned)": ("#7a3535", "-."),
    "PSGD KronNewton (rebalanced init)": ("#7a3535", ":"),
    "PSGD KronNewton (block-probed)": ("#5e2828", "--"),
    "PSGD metric fixed point":      ("#a05656", "-"),
    "LoRA-Muon":                    ("#4c5159", "-"),
    "Spectron":                     ("#8a6f4d", "-"),
    "naive factor Muon":            ("#9b8ba5", "-"),
    "AdamW":                        ("#b3a48f", "-"),
    "PSGD-OGD (closed form)":       ("#7a3535", "-"),
    "LoRA-Muon-OGD (J=1, warm Λ)":  ("#4c5159", "-"),
    "LoRA-Muon-OGD (J=5)":          ("#4c5159", "--"),
    "unconstrained":                ("#b3a48f", ":"),
    "PSGD-OGD (sequential A-then-B)": ("#a05656", "--"),
}

# ---------------------------------------------------------------- matrix utils

def msign(X):
    U, s, Vh = torch.linalg.svd(X, full_matrices=False)
    tol = 1e-12 * (s.max() if s.numel() else 1.0)
    r = int((s > tol).sum())
    return U[:, :r] @ Vh[:r]


def inv_sqrt_spd(S, damp=1e-12):
    w, V = torch.linalg.eigh((S + S.T) / 2)
    floor = damp * w.max().clamp(min=1e-300)
    w = w.clamp(min=floor)
    return (V * w.rsqrt()) @ V.T


def inv_spd(S, damp=1e-12):
    w, V = torch.linalg.eigh((S + S.T) / 2)
    floor = damp * w.max().clamp(min=1e-300)
    w = w.clamp(min=floor)
    return (V / w) @ V.T


def spec_norm(X):
    return torch.linalg.matrix_norm(X, ord=2)


# ---------------------------------------------------------------- optimizers
# Uniform interface: opt.step(closure) where closure() returns the loss with
# grad graph. Factor params are opt.A, opt.B (torch tensors, requires_grad).

class FactorOpt:
    def __init__(self, A, B, lr, beta=0.9, weight_decay=0.0):
        self.A, self.B, self.lr, self.beta, self.wd = A, B, lr, beta, weight_decay
        self.mA = torch.zeros_like(A)
        self.mB = torch.zeros_like(B)
        self.t = 0

    def _grads(self, closure):
        with torch.enable_grad():
            loss = closure()
            gA, gB = torch.autograd.grad(loss, [self.A, self.B])
        self.t += 1
        b = min(self.t / (1 + self.t), self.beta)  # same bias handling as psgd.py
        self.mA.mul_(b).add_(gA, alpha=1 - b)
        self.mB.mul_(b).add_(gB, alpha=1 - b)
        return loss

    @torch.no_grad()
    def step(self, closure):
        raise NotImplementedError


class LoRAMuon(FactorOpt):
    """Paper Alg. 1 with exact msign / inverse square roots."""

    @torch.no_grad()
    def step(self, closure):
        loss = self._grads(closure)
        RB = inv_sqrt_spd(self.B.T @ self.B)
        RA = inv_sqrt_spd(self.A.T @ self.A)
        dA = -(self.lr / 2) * msign(self.mA @ RB) @ RB
        dB = -(self.lr / 2) * msign(self.mB @ RA) @ RA
        s = math.sqrt(1 - self.lr * self.wd) if self.wd > 0 else 1.0
        self.A.mul_(s).add_(dA, alpha=1 / s)
        self.B.mul_(s).add_(dB, alpha=1 / s)
        return loss


class MixedCriterionPSGD(FactorOpt):
    """Ours: single affine PSGD element P_L (x) P_R per factor with
    P_R = S_B^{-1} (Newton criterion fixed point on the pullback metric) and
    P_L = (m_A S_B^{-1} m_A^T)^{-1/2} (whitening criterion, expectation dropped).
    Provably identical to LoRA-Muon (identity V2 in verify_identities.py)."""

    @torch.no_grad()
    def step(self, closure):
        loss = self._grads(closure)
        PRB = inv_spd(self.B.T @ self.B)
        PRA = inv_spd(self.A.T @ self.A)
        PLA = inv_sqrt_spd(self.mA @ PRB @ self.mA.T)
        PLB = inv_sqrt_spd(self.mB @ PRA @ self.mB.T)
        s = math.sqrt(1 - self.lr * self.wd) if self.wd > 0 else 1.0
        dA = -(self.lr / 2) * PLA @ self.mA @ PRB
        dB = -(self.lr / 2) * PLB @ self.mB @ PRA
        self.A.mul_(s).add_(dA, alpha=1 / s)
        self.B.mul_(s).add_(dB, alpha=1 / s)
        return loss


class MetricPSGD(FactorOpt):
    """PSGD Newton-criterion fixed point, metric part only:
    dA = -lr * m_A S_B^{-1}  (the gauge-invariant Riemannian update)."""

    @torch.no_grad()
    def step(self, closure):
        loss = self._grads(closure)
        self.A.add_(self.mA @ inv_spd(self.B.T @ self.B), alpha=-self.lr)
        self.B.add_(self.mB @ inv_spd(self.A.T @ self.A), alpha=-self.lr)
        return loss


class NaiveFactorMuon(FactorOpt):
    @torch.no_grad()
    def step(self, closure):
        loss = self._grads(closure)
        self.A.add_(msign(self.mA), alpha=-self.lr)
        self.B.add_(msign(self.mB), alpha=-self.lr)
        return loss


class Spectron(FactorOpt):
    """Paper Alg. 5 (reference Spectron), exact spectral norms."""

    @torch.no_grad()
    def step(self, closure):
        loss = self._grads(closure)
        uA, uB = msign(self.mA), msign(self.mB)
        s = spec_norm(self.A) + spec_norm(self.B)
        rho = 0.5 * (-s + torch.sqrt(s * s + 4 * self.lr))
        self.A.mul_(1 - self.lr * self.wd).add_(uA, alpha=-float(rho))
        self.B.mul_(1 - self.lr * self.wd).add_(uB, alpha=-float(rho))
        return loss


class AdamWFactors:
    def __init__(self, A, B, lr, beta=0.9, weight_decay=0.0):
        self.A, self.B = A, B
        self.opt = torch.optim.AdamW([A, B], lr=lr, betas=(beta, 0.999),
                                     weight_decay=weight_decay)

    def step(self, closure):
        self.opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = closure()
            loss.backward()
        self.opt.step()
        return loss


def precond_lr_schedule(kind, lr0, lr1=0.01, T=600):
    """Preconditioner step-size schedules. Annealing the preconditioner lr is
    Li's own prescription for noisy fitting (Li 2024: fitting error 'can be
    sufficiently small given enough iterations to anneal down the step
    sizes')."""
    if kind == "const":
        return lambda t: lr0
    if kind == "sqrt":     # lr0 / sqrt(1 + t/T0), T0 = T/6
        return lambda t: lr0 / math.sqrt(1.0 + 6.0 * t / T)
    if kind == "exp":      # geometric decay lr0 -> lr1 over T steps, then flat
        return lambda t: lr0 * (lr1 / lr0) ** min(1.0, t / T)
    if kind == "step":     # lr0 for T/4 steps, then lr1
        return lambda t: lr0 if t < T / 4 else lr1
    raise ValueError(kind)


class PSGDKron:
    """Xi-Lin Li's KronNewton (or KronWhiten), unmodified, with an optional
    preconditioner-lr schedule applied through the class's public mutable
    lr_preconditioner attribute."""

    SCHED = ("const", 0.1, 0.01, 600)   # (kind, lr0, lr1, T)
    # max_skew = 1 (Li's upstream default; pinned here) makes the 64-side factor DIAGONAL and the
    # 8-side factor dense; MAX_SKEW = inf gives dense (x) dense.
    MAX_SKEW = 1.0
    KW = {}                              # extra psgd.py kwargs (tune driver)

    def __init__(self, A, B, lr, beta=0.9, whiten=False):
        self.A, self.B = A, B
        self._sched = precond_lr_schedule(*self.SCHED)
        self._t = 0
        if whiten:
            kw = dict(preconditioner_init_scale=1.0, lr_params=lr,
                      lr_preconditioner=self._sched(0), momentum=beta,
                      grad_clip_max_amp=float("inf"), dQ="QEQ",
                      preconditioner_max_skew=self.MAX_SKEW)
            kw.update(self.KW)
            self.opt = KronWhiten([A, B], **kw)
        else:
            kw = dict(preconditioner_init_scale=1.0, lr_params=lr,
                      lr_preconditioner=self._sched(0), momentum=beta,
                      grad_clip_max_norm=10.0, dQ="QEQ",
                      preconditioner_max_skew=self.MAX_SKEW)
            kw.update(self.KW)
            self.opt = KronNewton([A, B], **kw)

    def step(self, closure):
        self.opt.lr_preconditioner = (self._sched(self._t)
                                      * getattr(self, "_lr_scale", 1.0))
        self._t += 1
        return self.opt.step(closure)


class PSGDKronWhitenSched(PSGDKron):
    """Li's KronWhiten (gradient-whitening criterion) with the same schedule
    hook, for completeness of the PSGD-variant sweep."""

    SCHED = ("const", 0.1, 0.01, 600)

    def __init__(self, A, B, lr, beta=0.9):
        super().__init__(A, B, lr, beta=beta, whiten=True)


class PSGDLRAJoint:
    """Li's LRANewton over the concatenated (A, B) parameter vector,
    unmodified: a JOINT preconditioner family (diagonal + rank-k) fitted to
    joint hvp pairs. Unlike any per-tensor Kronecker restriction, this family
    can represent cross-block (A-B coupling) curvature — the H_AB terms that
    carry both the tangent cross-term of V7 and the residual
    (second-fundamental-form) coupling."""

    SCHED = ("const", 0.1, 0.01, 600)
    RANK = 20

    def __init__(self, A, B, lr, beta=0.9):
        self._sched = precond_lr_schedule(*self.SCHED)
        self._t = 0
        self.opt = LRANewton([A, B], rank_of_approximation=self.RANK,
                             preconditioner_init_scale=1.0,
                             lr_params=lr, lr_preconditioner=self._sched(0),
                             momentum=beta, grad_clip_max_norm=100.0)

    def step(self, closure):
        self.opt.lr_preconditioner = (self._sched(self._t)
                                      * getattr(self, "_lr_scale", 1.0))
        self._t += 1
        return self.opt.step(closure)


class PSGDKronJointTuned(PSGDKron):
    """Li's KronNewton with joint probes and EVERY tuning aid found by the
    deep-tune sweep: exp(0.3->0.01) preconditioner-lr schedule, betaL=0.99,
    dQ='Q0.5EQ1.5', on-the-fly init scale, Li's recommended gradient
    clipping, and a 100-step fit-only warm-up at lr_precond=0.5. Exists to
    test whether tuning alone rescues joint probes under gauge imbalance.
    Empirically it rescues the DIVERGENCE (no more nan at c=27) but not the
    DEGRADATION: the fit's target ((H^2)_AA)^{-1/2} is itself corrupted by
    the cross-block term (V13), and no fitting hyperparameter changes the
    target — only block probes or rebalancing do."""

    SCHED = ("exp", 0.3, 0.01, 600)
    WARMUP = 100

    def __init__(self, A, B, lr, beta=0.9):
        self._sched = precond_lr_schedule(*self.SCHED)
        self._t = 0
        self.warmup = self.WARMUP
        self._final_lr = lr
        kw = dict(preconditioner_init_scale=None, lr_params=0.0,
                  lr_preconditioner=0.5, momentum=beta,
                  grad_clip_max_norm=10.0, betaL=0.99, dQ="Q0.5EQ1.5",
                  preconditioner_max_skew=self.MAX_SKEW)
        kw.update(self.KW)
        self.opt = KronNewton([A, B], **kw)
        if self.warmup == 0:
            self.opt.lr_params = lr

    def step(self, closure):
        if self._t < self.warmup:
            self._t += 1
            if self._t == self.warmup:
                self.opt.lr_params = self._final_lr
            return self.opt.step(closure)
        self.opt.lr_preconditioner = (self._sched(self._t - self.warmup)
                                      * getattr(self, "_lr_scale", 1.0))
        self._t += 1
        return self.opt.step(closure)


class PSGDKronRebalanced(PSGDKron):
    """KronNewton preceded by the LoRA-Muon paper's own scalar gauge
    rebalancing (their Algorithm 2) applied once at initialization:
    c = (||B||_2 / ||A||_2)^{1/2}, (A, B) <- (cA, B/c). A pure conditioning
    step that changes the gauge representative, not the induced W."""

    def __init__(self, A, B, lr, beta=0.9):
        with torch.no_grad():
            c = float((spec_norm(B) / spec_norm(A)).sqrt())
            A.mul_(c)
            B.div_(c)
        super().__init__(A, B, lr, beta=beta)


class PSGDKronBlockProbe:
    """PSGD KronNewton assembled from Li's kron primitives (init_kron,
    update_precond_kron_newton_qeq, precond_grad_kron — psgd.py, used
    unmodified) with the probe schedule the cross-block analysis calls for,
    plus standard PSGD conditioning practice:

      * BLOCK PROBES: each step probes ONE parameter tensor (round-robin,
        v_other = 0), so the Hvp pair fed to tensor i's Kron factors is
        exactly (v_i, H_ii v_i) — the diagonal-block pair whose Newton
        fixed point is the GL-equivariant pullback metric (Part 2 of the
        post). Joint Gaussian probes instead deliver
        h_A = H_AA v_A + H_AB v_B, and under gauge imbalance c the O(1)
        cross term buries the O(1/c^2) diagonal signal, which is exactly
        why as-shipped per-tensor fitting fails at large c.
      * WARM-UP: fit Q for `warmup` steps (params frozen) at a fast
        preconditioner rate before taking parameter steps, so the fit
        reaches the c^2-scaled fixed point before the parameters move.
      * INIT SCALE ON THE FLY: Li's own per-tensor scale rule
        (mean|v|^2)^{1/4} (mean|h|^4)^{-1/8} from the first block pair.
      * GRADIENT CLIPPING, GAUGE-INVARIANTLY: a norm-ball clip in factor
        coordinates is a coordinate-pinned trust region (only O-equivariant;
        at gauge imbalance c the correct Newton steps on the large factor
        have norm ~ c^2 and a fixed factor-space cap wrongly truncates
        them). We therefore clip the INDUCED weight-space step
        ||dA B^T + A dB^T||_F, which is gauge-invariant (V3b), with the
        same trust-region semantics as Li's clip.
    """

    CLIP_W = 10.0
    MAX_SKEW = 1.0      # Li's upstream default (pinned): diag 64-side, dense 8-side

    # per-problem preconditioner hyperparameters (tuned; every method's lr is
    # tuned per problem, and this variant exposes these extra knobs —
    # disclosed as such wherever numbers are reported). "sched" is an optional
    # post-warm-up preconditioner-lr schedule (kind, lr0, lr1, T); when set it
    # overrides the constant lr_precond.
    DEFAULTS = dict(warmup=100, lr_precond_warm=0.5, lr_precond=0.1,
                    sched=None)

    def __init__(self, A, B, lr, beta=0.9, warmup=None, lr_precond_warm=None,
                 lr_precond=None, sched=None, betaL=0.9, damping=1e-9):
        d = self.DEFAULTS
        warmup = d["warmup"] if warmup is None else warmup
        lr_precond_warm = (d["lr_precond_warm"] if lr_precond_warm is None
                           else lr_precond_warm)
        lr_precond = d["lr_precond"] if lr_precond is None else lr_precond
        sched = d.get("sched") if sched is None else sched
        self.params = [A, B]
        self.lr, self.beta = lr, beta
        self.warmup, self.lr_pw, self.lr_p = warmup, lr_precond_warm, lr_precond
        self._sched = (precond_lr_schedule(*sched) if sched is not None
                       else (lambda t: lr_precond))
        self.betaL, self.damping = betaL, damping
        self._QLs = [None, None]
        self._ms = [torch.zeros_like(p) for p in self.params]
        self._t = 0

    def _fit_one(self, closure, idx, lr_p):
        with torch.enable_grad():
            loss = closure()
            grads = torch.autograd.grad(loss, self.params, create_graph=True)
            v = torch.randn_like(self.params[idx])
            vs = [torch.zeros_like(p) for p in self.params]
            vs[idx] = v
            Hvs = torch.autograd.grad(grads, self.params, vs)
        h = Hvs[idx]  # = H_{idx,idx} v : pure diagonal-block pair
        if self._QLs[idx] is None:
            scale = (v.pow(2).mean()) ** 0.25 \
                * (h.pow(4).mean() + self.damping ** 4) ** (-1 / 8)
            self._QLs[idx] = init_kron(h.squeeze(), float(scale),
                                       float("inf"), self.MAX_SKEW, "QEQ")
        update_precond_kron_newton_qeq(*self._QLs[idx], v.squeeze(),
                                       h.squeeze(), lr=lr_p,
                                       betaL=self.betaL, damping=self.damping)
        return loss, [g.detach() for g in grads]

    def step(self, closure):
        if self._t < self.warmup:  # preconditioner-only phase
            self._fit_one(closure, self._t % 2, self.lr_pw)
            self._t += 1
            return closure()
        loss, grads = self._fit_one(closure, self._t % 2,
                                    self._sched(self._t - self.warmup)
                                    * getattr(self, "_lr_scale", 1.0))
        self._t += 1
        b = min((self._t - self.warmup) / (1 + self._t - self.warmup),
                self.beta)
        for m, g in zip(self._ms, grads):
            m.mul_(b).add_(g, alpha=1 - b)
        with torch.no_grad():
            self._apply_update()
        return loss

    def _apply_update(self):
        pre = [precond_grad_kron(*QL, m.squeeze()).view_as(p)
               for p, m, QL in zip(self.params, self._ms, self._QLs)]
        A, B = self.params
        dA, dB = pre
        wnorm = float((dA @ B.T + A @ dB.T).norm())   # induced dW, lr = 1
        lr_eff = self.lr * min(1.0, self.CLIP_W / max(wnorm, 1e-30))
        for p, g in zip(self.params, pre):
            p.sub_(lr_eff * g)


class PSGDKronMixed(PSGDKronBlockProbe):
    """MIXED-CRITERION PSGD: one Kron preconditioner state per tensor, fitted
    to a lambda-blend of pair types — block Newton pairs (v, H_ii v) with
    probability (1 - lam), gradient-whitening pairs with probability lam —
    using Li's own QEQ update functions for each. Legitimate because the
    criterion is LINEAR in the pair distribution, so the blended fit
    minimizes (1-lam) c_Newton + lam c_whiten with fixed point
        P = ((1-lam) E[h h^T] + lam E[g g^T])^{-1/2}   (Kron-restricted):
    curvature with gradient-statistics damping inside the square root — Li
    2024 Eq. (5)'s noise damping promoted to a design knob. Equivariance
    prediction: GL at lam = 0, O only for lam > 0 (the two Sigma pieces have
    incompatible equivariant exponents), so gauge robustness should degrade
    continuously in lam."""

    LAM = 0.5

    def step(self, closure):
        lam = self.LAM
        if self._t < self.warmup:
            if torch.rand(()) < lam:
                self._fit_whiten(closure, self._t % 2, self.lr_pw)
            else:
                self._fit_one(closure, self._t % 2, self.lr_pw)
            self._t += 1
            return closure()
        lr_p = (self._sched(self._t - self.warmup)
                * getattr(self, "_lr_scale", 1.0))
        if torch.rand(()) < lam:
            loss, grads = self._fit_whiten(closure, self._t % 2, lr_p)
        else:
            loss, grads = self._fit_one(closure, self._t % 2, lr_p)
        self._t += 1
        b = min((self._t - self.warmup) / (1 + self._t - self.warmup),
                self.beta)
        for m, g in zip(self._ms, grads):
            m.mul_(b).add_(g, alpha=1 - b)
        with torch.no_grad():
            self._apply_update()
        return loss

    def _fit_whiten(self, closure, idx, lr_p):
        with torch.enable_grad():
            loss = closure()
            grads = torch.autograd.grad(loss, self.params)
        g = grads[idx]
        if self._QLs[idx] is None:
            # init from a Newton pair for scale consistency across pair types
            return self._fit_one(closure, idx, lr_p)
        update_precond_kron_whiten_qeq(*self._QLs[idx], g.squeeze(),
                                       lr=lr_p, betaL=self.betaL,
                                       damping=self.damping)
        return loss, [gg.detach() for gg in grads]



def scale_lrs(opt, scale):
    """Uniform terminal-annealing hook: rescale BOTH the parameter lr and the
    preconditioner lr of any optimizer in this file by `scale` (relative to
    the base lr recorded as opt._lr0 by run_one)."""
    base = opt._lr0 * scale
    if isinstance(opt, AdamWFactors):
        for g in opt.opt.param_groups:
            g["lr"] = base
    elif isinstance(opt, (PSGDKron, PSGDLRAJoint)):
        opt.opt.lr_params = base
        opt._lr_scale = scale          # applied to the precond-lr schedule
    elif isinstance(opt, PSGDKronBlockProbe):  # incl. PSGDKronMixed
        opt.lr = base
        opt._lr_scale = scale
    else:                              # FactorOpt family (LoRA-Muon, etc.)
        opt.lr = base


OPTIMIZERS = {
    "LoRA-Muon": LoRAMuon,
    "PSGD metric fixed point": MetricPSGD,
    "PSGD KronNewton (Li, online)": PSGDKron,
    "PSGD KronNewton (joint, deep-tuned)": PSGDKronJointTuned,
    "PSGD KronNewton (rebalanced init)": PSGDKronRebalanced,
    "PSGD KronNewton (block-probed)": PSGDKronBlockProbe,
    "Spectron": Spectron,
    "naive factor Muon": NaiveFactorMuon,
    "AdamW": AdamWFactors,
}

# ---------------------------------------------------------------- problems

class SketchQuadratic:
    """f(A,B) = 0.5/b * || SL^{1/2} (A B^T - T) SR^{1/2} Omega ||_F^2 with a
    fresh Gaussian sketch Omega (n x b) each step. E_Omega f = deterministic
    weighted objective. Optimum over rank-r matrices is a truncated SVD in the
    whitened coordinates (closed form), so we can report exact loss gaps."""

    def __init__(self, m=64, n=64, r=8, cond_L=1.0, cond_R=1.0, batch=16,
                 seed=0, tail=0.3, device="cpu"):
        g = torch.Generator().manual_seed(seed)
        self.m, self.n, self.r, self.batch = m, n, r, batch
        # target with decaying spectrum: r strong directions + a tail
        Um = torch.linalg.qr(torch.randn(m, m, generator=g))[0]
        Vn = torch.linalg.qr(torch.randn(n, n, generator=g))[0]
        k = min(m, n)
        sv = torch.cat([torch.linspace(3.0, 1.0, r),
                        tail * torch.linspace(1.0, 0.05, k - r)])
        self.T = Um[:, :k] @ torch.diag(sv) @ Vn[:, :k].T
        # SPD weights with prescribed condition numbers (Kronecker curvature)
        def spd(d, cond, gen):
            Q = torch.linalg.qr(torch.randn(d, d, generator=gen))[0]
            w = torch.logspace(0, math.log10(cond), d)
            w = w / w.mean()
            return Q @ torch.diag(w) @ Q.T
        self.SL = spd(m, cond_L, g)
        self.SR = spd(n, cond_R, g)
        wL, QL = torch.linalg.eigh(self.SL)
        wR, QR = torch.linalg.eigh(self.SR)
        self.SLh = (QL * wL.sqrt()) @ QL.T
        self.SRh = (QR * wR.sqrt()) @ QR.T
        # optimum of the deterministic weighted objective over rank <= r
        Tt = self.SLh @ self.T @ self.SRh
        s = torch.linalg.svdvals(Tt)
        self.f_star = float(0.5 * (s[r:] ** 2).sum())
        self.gen = g

    def init_factors(self, scale=0.1, gauge=1.0, seed=1):
        g = torch.Generator().manual_seed(seed)
        A = scale * torch.randn(self.m, self.r, generator=g)
        B = scale * torch.randn(self.n, self.r, generator=g)
        A, B = A * gauge, B / gauge
        A.requires_grad_(True)
        B.requires_grad_(True)
        return A, B

    def closure(self, A, B):
        Om = torch.randn(self.n, self.batch, generator=self.gen)
        M = self.SLh @ (A @ B.T - self.T) @ self.SRh
        return 0.5 * (M @ Om).pow(2).sum() / self.batch

    def det_loss(self, A, B):
        with torch.no_grad():
            M = self.SLh @ (A @ B.T - self.T) @ self.SRh
            return float(0.5 * M.pow(2).sum())


# ---------------------------------------------------------------- runners

def run_one(problem, name, lr, steps=600, seed=1, gauge=1.0, beta=0.9,
            eval_every=10, anneal=0, budget=False):
    """Every optimizer takes exactly `steps` PARAMETER steps. Optimizers with a
    preconditioner warm-up (fit-only, no parameter motion) run those extra
    iterations first; the warm-up costs closure/hvp evaluations but no steps —
    disclosed as overhead wherever numbers are reported. With anneal = K > 0,
    the last K parameter steps decay BOTH the parameter lr and the
    preconditioner lr linearly to zero (uniformly for every optimizer)."""
    A, B = problem.init_factors(gauge=gauge, seed=seed)
    torch.manual_seed(20_000 + seed)    # probe / update-probability stream
    factory = OPTIMIZERS[name] if isinstance(name, str) else name
    opt = factory(A, B, lr, beta=beta)
    opt._lr0 = lr
    extra = int(getattr(opt, "warmup", 0))
    if budget:   # equal oracle budget: warm-up evaluations come out of steps
        steps = steps - extra
    closure = lambda: problem.closure(A, B)
    n_evals = steps // eval_every + 1
    gaps = []
    for t in range(steps + extra):
        tp = t - extra          # parameter-step index; negative during warm-up
        if tp >= 0 and tp % eval_every == 0:
            gaps.append(problem.det_loss(A, B) - problem.f_star)
        if anneal > 0 and tp >= steps - anneal:
            scale_lrs(opt, (steps - tp) / anneal)
        loss = opt.step(closure)
        if not torch.isfinite(loss):
            gaps.extend([float("nan")] * (n_evals - len(gaps)))
            break
    gaps.append(problem.det_loss(A, B) - problem.f_star)
    return np.array(gaps[:n_evals])


def sweep(problem_fn, names, lrs, steps, seeds, gauge=1.0, anneal=0):
    """For each optimizer: run all (lr, seed), return dict with best-lr curves.
    Best lr selected by mean final gap across seeds (paper protocol)."""
    out = {}
    for name in names:
        per_lr = []
        for lr in lrs:
            curves = []
            for sd in seeds:
                prob = problem_fn(seed=100 + sd)
                curves.append(run_one(prob, name, lr, steps=steps,
                                      seed=sd, gauge=gauge, anneal=anneal))
            curves = np.stack(curves)
            per_lr.append(curves)
        finals = [np.nanmean(c[:, -1]) if np.isfinite(np.nanmean(c[:, -1]))
                  else np.inf for c in per_lr]
        finals = [f if np.isfinite(f) else np.inf for f in finals]
        i = int(np.argmin(finals))
        out[name] = dict(best_lr=float(lrs[i]), curves=per_lr[i],
                         finals=[float(f) for f in finals])
        print(f"  {name:34s} best lr={lrs[i]:.4g} final gap={finals[i]:.4e}",
              flush=True)
    return out


# ---------------------------------------------------------------- experiments

def exp_identity():
    """LoRA-Muon (paper Alg 1) and the mixed-criterion PSGD corner must produce
    bit-identical trajectories."""
    prob = SketchQuadratic(seed=3)
    A1, B1 = prob.init_factors(seed=5)
    A2 = A1.detach().clone().requires_grad_(True)
    B2 = B1.detach().clone().requires_grad_(True)
    o1 = LoRAMuon(A1, B1, lr=0.05, weight_decay=0.01)
    o2 = MixedCriterionPSGD(A2, B2, lr=0.05, weight_decay=0.01)
    max_dev = 0.0
    for t in range(50):
        Om = torch.randn(prob.n, prob.batch, generator=prob.gen)
        def make_closure(A, B):
            def cl():
                M = prob.SLh @ (A @ B.T - prob.T) @ prob.SRh
                return 0.5 * (M @ Om).pow(2).sum() / prob.batch
            return cl
        o1.step(make_closure(A1, B1))
        o2.step(make_closure(A2, B2))
        dev = max(float((A1 - A2).abs().max()), float((B1 - B2).abs().max()))
        max_dev = max(max_dev, dev)
    scale = float(A1.abs().max())
    print(f"[identity] LoRA-Muon vs mixed-criterion PSGD: max |dev| = "
          f"{max_dev:.3e} (param scale {scale:.2f}) over 50 steps")
    assert max_dev < 1e-8 * max(scale, 1.0), "identity check FAILED"
    return {"max_dev": max_dev}


def exp_benchmark(tag, cond, steps=600, seeds=(1, 2, 3, 4, 5), anneal=0):
    """Loss-gap curves at the best lr per optimizer. With anneal = K, both the
    parameter lr and the preconditioner lr decay linearly to zero over the
    last K parameter steps (uniformly for every optimizer)."""
    print(f"[benchmark:{tag}] cond={cond} anneal={anneal}")
    lrs = np.logspace(-3, 0, 10)
    names = [n for n in OPTIMIZERS if n != "PSGD KronNewton (rebalanced init)"]
    # tuned preconditioner hypers for the block-probed variant (workflow sweep)
    PSGDKronBlockProbe.DEFAULTS = (
        dict(warmup=100, lr_precond_warm=0.5, lr_precond=0.3) if cond <= 1.0
        else dict(warmup=200, lr_precond_warm=0.5, lr_precond=0.03))
    problem_fn = lambda seed: SketchQuadratic(cond_L=cond, cond_R=cond, seed=seed)
    res = sweep(problem_fn, names, lrs, steps, seeds, anneal=anneal)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(0, steps + 1, 10)
    for name in names:
        c, ls = STYLE[name]
        cur = res[name]["curves"]
        mean = np.nanmean(cur, axis=0)
        sd = np.nanstd(cur, axis=0)
        ax.plot(xs[: len(mean)], mean, color=c, ls=ls, lw=2.2,
                label=f"{name} (lr={res[name]['best_lr']:.3g})")
        ax.fill_between(xs[: len(mean)], mean - sd, mean + sd,
                        color=c, alpha=0.12, lw=0)
    ax.set_yscale("log")
    # y-limits from the meaningful span of the mean curves: transient blow-up
    # excursions (bounded-step, stability-edge events that recover) would
    # otherwise flatten every curve into indistinguishability
    inits, finals_m = [], []
    for name in names:
        mcurve = np.nanmean(res[name]["curves"], axis=0)
        if np.isfinite(mcurve[0]):
            inits.append(mcurve[0])
        if np.isfinite(mcurve[-1]):
            finals_m.append(mcurve[-1])
    if inits and finals_m:
        ax.set_ylim(bottom=0.3 * min(finals_m), top=5 * np.median(inits))
    ax.set_xlabel("step")
    ax.set_ylabel(r"loss gap  $f(W) - f^\star_{\mathrm{rank}\,r}$")
    suffix = f", terminal anneal ({anneal} steps)" if anneal else ""
    ax.set_title(f"LoRA rank-8 weighted approximation, cond={cond:g}{suffix}",
                 fontsize=12)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    p = os.path.join(OUT, f"lora_psgd_bench_{tag}.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")
    return {n: {"best_lr": res[n]["best_lr"],
                "final_gap_mean": float(np.nanmean(res[n]["curves"][:, -1])),
                "final_gap_std": float(np.nanstd(res[n]["curves"][:, -1]))}
            for n in names}


def exp_gauge(steps=600, seeds=(1, 2, 3), scales=(1, 3, 9, 27)):
    """Gauge-imbalance robustness: init (A,B) -> (cA, B/c); optimizer state NOT
    transported. Uses each optimizer's best lr found at c=1."""
    print("[gauge]")
    lrs = np.logspace(-3, 0, 10)
    names = ["LoRA-Muon", "PSGD metric fixed point",
             "PSGD KronNewton (Li, online)",
             "PSGD KronNewton (joint, deep-tuned)",
             "PSGD KronNewton (block-probed)",
             "PSGD KronNewton (rebalanced init)", "Spectron", "AdamW"]
    problem_fn = lambda seed: SketchQuadratic(seed=seed)
    base = sweep(problem_fn, names, lrs, steps, seeds)  # picks best lr at c=1
    results = {n: [] for n in names}
    for c in scales:
        for n in names:
            finals = []
            for sd in seeds:
                prob = problem_fn(seed=100 + sd)
                g = run_one(prob, n, base[n]["best_lr"], steps=steps,
                            seed=sd, gauge=float(c))
                finals.append(g[-1])
            results[n].append((float(np.nanmean(finals)),
                               float(np.nanstd(finals))))
            print(f"  c={c:3d} {n:34s} gap={results[n][-1][0]:.4e}", flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in names:
        ccol, ls = STYLE[n]
        m = np.array([x[0] for x in results[n]])
        s = np.array([x[1] for x in results[n]])
        mask = np.isfinite(m)
        lbl = n + ("" if mask.all() else "  (x = diverged)")
        ax.plot(np.array(scales)[mask], m[mask], "o-", color=ccol, ls=ls,
                lw=2.2, ms=5, label=lbl)
        if not mask.all():
            top = np.nanmax([x[0] for nn in names for x in results[nn]
                             if np.isfinite(x[0])])
            ax.plot(np.array(scales)[~mask], [top * 2] * int((~mask).sum()),
                    "x", color=ccol, ms=9, mew=2.5)
        ax.fill_between(np.array(scales)[mask], (m - s)[mask], (m + s)[mask],
                        color=ccol, alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(scales)
    ax.set_xticklabels([str(c) for c in scales])
    ax.set_xlabel(r"initialization gauge imbalance $c$:  $(A,B)\mapsto(cA,\,B/c)$")
    ax.set_ylabel("final loss gap")
    ax.set_title("Gauge robustness (optimizer state not transported)", fontsize=12)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_gauge.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")
    return {n: {str(c): results[n][i] for i, c in enumerate(scales)}
            for n in names}


def exp_lr_transfer(steps=400, seeds=(1, 2, 3), ranks=(2, 4, 8, 16, 32)):
    """Best lr vs rank for each optimizer."""
    print("[lr-transfer]")
    lrs = np.logspace(-3, 0, 10)
    names = ["LoRA-Muon", "PSGD metric fixed point",
             "PSGD KronNewton (Li, online)",
             "PSGD KronNewton (block-probed)", "AdamW"]
    PSGDKronBlockProbe.DEFAULTS = dict(warmup=100, lr_precond_warm=0.5,
                                       lr_precond=0.3)
    best = {n: [] for n in names}
    for r in ranks:
        problem_fn = lambda seed, rr=r: SketchQuadratic(r=rr, seed=seed)
        res = sweep(problem_fn, names, lrs, steps, seeds)
        for n in names:
            best[n].append(res[n]["best_lr"])
        print(f"  rank {r}: " + ", ".join(f"{n}={res[n]['best_lr']:.3g}"
                                          for n in names), flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in names:
        c, ls = STYLE[n]
        ax.plot(ranks, best[n], "o-", color=c, ls=ls, lw=2.2, ms=5, label=n)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlabel("LoRA rank $r$")
    ax.set_ylabel("best tested learning rate")
    ax.set_title("Learning-rate transfer across rank", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_lr_transfer.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")
    return {n: dict(zip(map(str, ranks), map(float, best[n]))) for n in names}


def _run_mixed(prob_fn, lam, lr, cfg, seed, gauge=1.0, steps=600):
    PSGDKronMixed.DEFAULTS = dict(cfg)
    PSGDKronMixed.LAM = lam
    torch.manual_seed(9000 + seed)
    prob = prob_fn(seed=100 + seed)
    A, B = prob.init_factors(gauge=gauge, seed=seed)
    opt = PSGDKronMixed(A, B, lr=lr)
    for t in range(steps + cfg["warmup"]):
        if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
            return float("inf")
        loss = opt.step(lambda: prob.closure(A, B))
        if not torch.isfinite(loss):
            return float("inf")
    g = prob.det_loss(A, B) - prob.f_star
    return g if np.isfinite(g) else float("inf")


def exp_mixed(steps=600):
    """Mixed-criterion sweep: Newton pairs w.p. (1 - lam), whitening pairs
    w.p. lam, one Kron state. Measures (a) best-lr final gap vs lam on iso
    and aniso, (b) gauge-robustness degradation vs lam (gap ratio c=27 / c=1
    at the iso best lr) — the equivariance continuum made visible."""
    print("[mixed-criterion]")
    lams = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]
    lrs = np.logspace(-3, 0, 10)
    cfgs = {
        "iso": (1.0, dict(warmup=100, lr_precond_warm=0.5, lr_precond=0.3,
                          sched=None)),
        "aniso": (100.0, dict(warmup=200, lr_precond_warm=0.5,
                              lr_precond=0.02, sched=None)),
    }
    out = {}
    best_lr_iso = {}
    for tag, (cond, cfg) in cfgs.items():
        prob_fn = lambda seed, c=cond: SketchQuadratic(cond_L=c, cond_R=c,
                                                       seed=seed)
        rows = []
        for lam in lams:
            finals3 = []
            for lr in lrs:
                gaps = [_run_mixed(prob_fn, lam, lr, cfg, sd, steps=steps)
                        for sd in (1, 2, 3)]
                m = np.mean(gaps) if np.all(np.isfinite(gaps)) else np.inf
                finals3.append(m)
            i = int(np.argmin(finals3))
            gaps5 = [_run_mixed(prob_fn, lam, lrs[i], cfg, sd, steps=steps)
                     for sd in (1, 2, 3, 4, 5)]
            rows.append((lam, float(lrs[i]), float(np.mean(gaps5)),
                         float(np.std(gaps5))))
            if tag == "iso":
                best_lr_iso[lam] = float(lrs[i])
            print(f"  {tag} lam={lam:.2f}: best lr={lrs[i]:.4g} "
                  f"gap={rows[-1][2]:.4e} ± {rows[-1][3]:.1e}", flush=True)
        out[tag] = rows
    # gauge degradation at iso config
    cond, cfg = cfgs["iso"]
    prob_fn = lambda seed: SketchQuadratic(seed=seed)
    ratios = []
    for lam in lams:
        lr = best_lr_iso[lam]
        g1 = [_run_mixed(prob_fn, lam, lr, cfg, sd, gauge=1.0, steps=steps)
              for sd in (1, 2, 3)]
        g27 = [_run_mixed(prob_fn, lam, lr, cfg, sd, gauge=27.0, steps=steps)
               for sd in (1, 2, 3)]
        r = (np.mean(g27) / np.mean(g1)
             if np.all(np.isfinite(g1 + g27)) else np.inf)
        ratios.append((lam, float(r)))
        print(f"  gauge lam={lam:.2f}: gap(c=27)/gap(c=1) = {r:.3f}",
              flush=True)
    # figure: two panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for tag, color in (("iso", "#a05656"), ("aniso", "#7a3535")):
        xs = [r[0] for r in out[tag]]
        ms = np.array([r[2] for r in out[tag]])
        ss = np.array([r[3] for r in out[tag]])
        ax1.plot(xs, ms, "o-", color=color, lw=2.2, ms=5,
                 label=f"{tag} (cond={'1' if tag == 'iso' else '100'})")
        ax1.fill_between(xs, ms - ss, ms + ss, color=color, alpha=0.12, lw=0)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"whitening fraction $\lambda$")
    ax1.set_ylabel("final loss gap (best lr)")
    ax1.set_title("mixture quality", fontsize=11)
    ax1.legend(frameon=False, fontsize=9)
    xs = [r[0] for r in ratios]
    rs = np.array([r[1] for r in ratios])
    finite = np.isfinite(rs)
    ax2.plot(np.array(xs)[finite], rs[finite], "o-", color="#4c5159",
             lw=2.2, ms=5)
    if not finite.all():
        top = rs[finite].max() * 2
        ax2.plot(np.array(xs)[~finite], [top] * int((~finite).sum()), "x",
                 color="#4c5159", ms=9, mew=2.5)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"whitening fraction $\lambda$")
    ax2.set_ylabel(r"gauge degradation  gap($c{=}27$) / gap($c{=}1$)")
    ax2.set_title("equivariance continuum (x = diverged)", fontsize=11)
    fig.suptitle(r"Mixed criterion: Newton pairs w.p. $1-\lambda$, "
                 r"whitening pairs w.p. $\lambda$", fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_mixed_criterion.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")
    return {"quality": {t: out[t] for t in out},
            "gauge_ratio": ratios}



class PSGDPerIndexMixed:
    """PER-INDEX mixed criterion: the Newton-metric object on the GAUGE index
    (P_R = S_B^{-1}, exact, GL-equivariant) and a lambda-mixture criterion on
    the FREE index only. All left-index statistics are right-metricized —
    Sigma_W = EMA[G S_B^{-1} G^T], Sigma_N = EMA[h S_B^{-1} h^T] with h a
    block-Newton hvp — hence functions of gauge INVARIANTS: the induced update
    is gauge-invariant for EVERY lambda. (The tensor-level mixture of
    PSGDKronMixed broke gauge robustness at lambda >= 0.5 because whitening
    pairs contaminated the gauge-index fit; per-index assignment quarantines
    the O-equivariant criterion on the index the gauge never touches.)
    P_L = ((1-lam) Sigma_N/tr + lam Sigma_W/tr)^{-1/2}, eigh refit."""

    LAM = 0.5
    REFIT = 10
    CLIP_W = 10.0

    def __init__(self, A, B, lr, beta=0.9, ema=0.99):
        self.A, self.B, self.lr, self.beta, self.ema = A, B, lr, beta, ema
        self.mA, self.mB = torch.zeros_like(A), torch.zeros_like(B)
        m, r = A.shape
        n = B.shape[0]
        self.SN_A = torch.eye(m); self.SW_A = torch.eye(m)
        self.SN_B = torch.eye(n); self.SW_B = torch.eye(n)
        self.PL_A = torch.eye(m); self.PL_B = torch.eye(n)
        self._t = 0

    def _stats(self, closure):
        with torch.enable_grad():
            loss = closure()
            gA, gB = torch.autograd.grad(loss, [self.A, self.B],
                                         create_graph=True)
            vA = torch.randn_like(self.A)
            hA = torch.autograd.grad(gA, self.A, vA, retain_graph=True)[0]
            vB = torch.randn_like(self.B)
            hB = torch.autograd.grad(gB, self.B, vB)[0]
        return loss, gA.detach(), gB.detach(), hA.detach(), hB.detach()

    def step(self, closure):
        loss, gA, gB, hA, hB = self._stats(closure)
        self._t += 1
        b = min(self._t / (1 + self._t), self.beta)
        self.mA.mul_(b).add_(gA, alpha=1 - b)
        self.mB.mul_(b).add_(gB, alpha=1 - b)
        with torch.no_grad():
            PRB = inv_spd(self.B.T @ self.B)      # gauge-index Newton object
            PRA = inv_spd(self.A.T @ self.A)
            e = self.ema
            # right-metricized left statistics: gauge-invariant by construction
            self.SW_A.mul_(e).add_(gA @ PRB @ gA.T, alpha=1 - e)
            self.SN_A.mul_(e).add_(hA @ PRB @ hA.T, alpha=1 - e)
            self.SW_B.mul_(e).add_(gB @ PRA @ gB.T, alpha=1 - e)
            self.SN_B.mul_(e).add_(hB @ PRA @ hB.T, alpha=1 - e)
            if self._t % self.REFIT == 0 or self._t <= 2:
                lam = self.LAM
                for tag in ("A", "B"):
                    SN = getattr(self, f"SN_{tag}")
                    SW = getattr(self, f"SW_{tag}")
                    mix = ((1 - lam) * SN / SN.trace()
                           + lam * SW / SW.trace())
                    setattr(self, f"PL_{tag}", inv_sqrt_spd(mix, damp=1e-10))
            dA = self.PL_A @ self.mA @ PRB
            dB = self.PL_B @ self.mB @ PRA
            wnorm = float((dA @ self.B.T + self.A @ dB.T).norm())
            lr_eff = self.lr * min(1.0, self.CLIP_W / max(wnorm, 1e-30))
            self.A.sub_(lr_eff * dA)
            self.B.sub_(lr_eff * dB)
        return loss


def _run_perindex(prob_fn, lam, lr, seed, gauge=1.0, steps=600):
    PSGDPerIndexMixed.LAM = lam
    torch.manual_seed(9500 + seed)
    prob = prob_fn(seed=100 + seed)
    A, B = prob.init_factors(gauge=gauge, seed=seed)
    opt = PSGDPerIndexMixed(A, B, lr=lr)
    for t in range(steps):
        if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
            return float("inf")
        loss = opt.step(lambda: prob.closure(A, B))
        if not torch.isfinite(loss):
            return float("inf")
    g = prob.det_loss(A, B) - prob.f_star
    return g if np.isfinite(g) else float("inf")


def exp_perindex(steps=600):
    """Per-index vs tensor-level mixing: quality on aniso and the gauge ratio
    across lambda. Theorem prediction: per-index is gauge-flat at EVERY
    lambda (all statistics are gauge invariants), unlike tensor-level mixing
    (ratios 26/87/1071 at lam = 0.5/0.75/0.9)."""
    print("[per-index mixed]")
    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    lrs = np.logspace(-3, 0, 10)
    aniso_fn = lambda seed: SketchQuadratic(cond_L=100.0, cond_R=100.0,
                                            seed=seed)
    iso_fn = lambda seed: SketchQuadratic(seed=seed)
    rows, ratios = [], []
    for lam in lams:
        finals3 = []
        for lr in lrs:
            gaps = [_run_perindex(aniso_fn, lam, lr, sd, steps=steps)
                    for sd in (1, 2, 3)]
            finals3.append(np.mean(gaps) if np.all(np.isfinite(gaps))
                           else np.inf)
        i = int(np.argmin(finals3))
        gaps5 = [_run_perindex(aniso_fn, lam, lrs[i], sd, steps=steps)
                 for sd in (1, 2, 3, 4, 5)]
        rows.append((lam, float(lrs[i]), float(np.mean(gaps5)),
                     float(np.std(gaps5, ddof=1))))
        # gauge ratio on iso at a fixed sensible lr
        g1 = [_run_perindex(iso_fn, lam, 0.02154, sd, gauge=1.0, steps=steps)
              for sd in (1, 2, 3)]
        g27 = [_run_perindex(iso_fn, lam, 0.02154, sd, gauge=27.0,
                             steps=steps) for sd in (1, 2, 3)]
        r = (np.mean(g27) / np.mean(g1)
             if np.all(np.isfinite(g1 + g27)) else np.inf)
        ratios.append((lam, float(r)))
        print(f"  lam={lam:.2f}: aniso best lr={lrs[i]:.4g} "
              f"gap={rows[-1][2]:.4e} ± {rows[-1][3]:.1e}; "
              f"gauge ratio={r:.3f}", flush=True)
    # tensor-level ratios: read from the committed held-out mixed sweep
    with open(os.path.join(OUT, "lora_psgd_mixed.json")) as f:
        gr = json.load(f)["results"]["gauge_ratio"]
    tensor_ratios = {float(k): v["ratio"] for k, v in gr.items()}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    xs = [r[0] for r in rows]
    ms = np.array([r[2] for r in rows])
    ss = np.array([r[3] for r in rows])
    ax1.plot(xs, ms, "o-", color="#7a3535", lw=2.2, ms=5)
    ax1.fill_between(xs, ms - ss, ms + ss, color="#7a3535", alpha=0.12, lw=0)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"whitening fraction $\lambda$ (free index only)")
    ax1.set_ylabel("final gap, aniso (best lr)")
    ax1.set_title("mixture quality, per-index", fontsize=12)
    tx = sorted(tensor_ratios)
    ax2.semilogy(tx, [tensor_ratios[t] for t in tx], "o--", color="#4c5159",
                 lw=1.8, ms=5, label="tensor-level mixing (held-out sweep)")
    ax2.semilogy([r[0] for r in ratios], [max(r[1], 1e-2) for r in ratios],
                 "o-", color="#7a3535", lw=2.2, ms=5,
                 label="per-index mixing")
    ax2.set_xlabel(r"whitening fraction $\lambda$")
    ax2.set_ylabel(r"gauge ratio gap($c{=}27$)/gap($c{=}1$)")
    ax2.set_title("gauge ratio, per-index vs tensor-level", fontsize=12)
    ax2.legend(frameon=False, fontsize=10.5)
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_perindex_mixed.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")
    out = {"aniso": rows, "gauge_ratio": ratios,
           "protocol": "lr selected on seeds 1-3, reported on seeds 1-5 "
                       "(not held out); gauge ratio at lr=0.02154 on seeds "
                       "1-3; std ddof=1"}
    _save("perindex", out)
    return out

def exp_perindex_fig():
    """Regenerate the per-index figure from the committed per-index run
    (legacy lora_psgd_results.json, exp 'perindex'; protocol of exp_perindex)
    with the tensor-level curve read from the held-out mixed sweep. Stds are
    converted from the legacy ddof=0 to ddof=1 (5 seeds)."""
    txt = open(os.path.join(OUT, "lora_psgd_results.json")).read()
    dec, i, objs = json.JSONDecoder(), 0, []
    while i < len(txt):
        while i < len(txt) and txt[i].isspace():
            i += 1
        if i >= len(txt):
            break
        o, i = dec.raw_decode(txt, i)
        objs.append(o)
    leg = [o for o in objs if o["exp"] == "perindex"][-1]["results"][
        "perindex_mixed"]
    rows = [(r[0], r[1], r[2], r[3] * math.sqrt(5 / 4)) for r in leg["aniso"]]
    ratios = [tuple(r) for r in leg["gauge_ratio"]]
    with open(os.path.join(OUT, "lora_psgd_mixed.json")) as f:
        gr = json.load(f)["results"]["gauge_ratio"]
    tensor_ratios = {float(k): v["ratio"] for k, v in gr.items()}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    xs = [r[0] for r in rows]
    ms = np.array([r[2] for r in rows])
    ss = np.array([r[3] for r in rows])
    ax1.plot(xs, ms, "o-", color="#7a3535", lw=2.2, ms=5)
    ax1.fill_between(xs, ms - ss, ms + ss, color="#7a3535", alpha=0.12, lw=0)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"whitening fraction $\lambda$ (free index only)")
    ax1.set_ylabel("final gap, aniso (best lr)")
    ax1.set_title("mixture quality, per-index", fontsize=12)
    tx = sorted(tensor_ratios)
    ax2.semilogy(tx, [tensor_ratios[t] for t in tx], "o--", color="#4c5159",
                 lw=1.8, ms=5, label="tensor-level mixing (held-out sweep)")
    ax2.semilogy([r[0] for r in ratios], [max(r[1], 1e-2) for r in ratios],
                 "o-", color="#7a3535", lw=2.2, ms=5, label="per-index mixing")
    ax2.set_xlabel(r"whitening fraction $\lambda$")
    ax2.set_ylabel(r"gauge ratio gap($c{=}27$)/gap($c{=}1$)")
    ax2.set_title("gauge ratio, per-index vs tensor-level", fontsize=12)
    ax2.legend(frameon=False, fontsize=10.5)
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_perindex_mixed.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")
    _save("perindex", dict(aniso=rows, gauge_ratio=ratios,
                           source="legacy lora_psgd_results.json 'perindex' "
                                  "run; std converted to ddof=1"))


# ---------------------------------------------------------------- OGD

def lora_muon_ogd_inner(mA, mB, A, B, U, V, eta, sigma, J, Lam0=None):
    """leloykun's LoRA-Muon-OGD dual ascent. Returns (hist, Lam) where hist is
    a list of (dA, dB, violation) per inner iteration j=1..J and Lam the final
    multiplier (pass back as Lam0 to warm-start the dual variable across outer
    steps). Momentum-form gradients mA = G B, mB = G^T A are given; the shifted
    gradient adds (U Lam V^T) B and (U Lam V^T)^T A."""
    k = U.shape[1]
    Lam = torch.zeros(k, k) if Lam0 is None else Lam0.clone()
    RB = inv_sqrt_spd(B.T @ B)
    RA = inv_sqrt_spd(A.T @ A)
    VtB = V.T @ B          # k x r
    UtA = U.T @ A          # k x r
    hist = []
    for _ in range(J):
        shiftA = U @ (Lam @ VtB)          # (U Lam V^T) B
        shiftB = V @ (Lam.T @ UtA)        # (U Lam V^T)^T A
        dA = -(eta / 2) * msign((mA + shiftA) @ RB) @ RB
        dB = -(eta / 2) * msign((mB + shiftB) @ RA) @ RA
        viol_mat = (U.T @ dA) @ VtB.T + UtA @ (V.T @ dB).T   # U^T dW V
        Lam = Lam + sigma * viol_mat
        hist.append((dA, dB, float(viol_mat.norm())))
    return hist, Lam


def psgd_ogd_step(mA, mB, A, B, U, V, eta, damp=1e-12):
    """Closed-form constrained PSGD with the metric preconditioner
    P = diag(S_B^{-1} (x) I, S_A^{-1} (x) I) and constraints
    <dA B^T + A dB^T, u_a v_b^T> = 0 for all a,b."""
    k = U.shape[1]
    PRB = inv_spd(B.T @ B, damp)
    PRA = inv_spd(A.T @ A, damp)
    DA = mA @ PRB
    DB = mB @ PRA
    VtB, UtA = V.T @ B, U.T @ A
    # constraint matrices K^A_{ab} = u_a (v_b^T B) in R^{m x r}; idx = a*k+b
    KA = [torch.outer(U[:, a], VtB[b]) for a in range(k) for b in range(k)]
    KB = [torch.outer(V[:, b], UtA[a]) for a in range(k) for b in range(k)]
    PKA = [Ka @ PRB for Ka in KA]
    PKB = [Kb @ PRA for Kb in KB]
    K = len(KA)
    M = torch.zeros(K, K)
    for i in range(K):
        for j in range(K):
            M[i, j] = (KA[i] * PKA[j]).sum() + (KB[i] * PKB[j]).sum()
    b_vec = torch.tensor([(KA[i] * DA).sum() + (KB[i] * DB).sum()
                          for i in range(K)])
    lam = torch.linalg.solve(M + damp * torch.eye(K) * M.diag().max(), b_vec)
    DAc = DA - sum(float(lam[i]) * PKA[i] for i in range(K))
    DBc = DB - sum(float(lam[i]) * PKB[i] for i in range(K))
    dA, dB = -eta * DAc, -eta * DBc
    viol = float(((U.T @ dA) @ VtB.T + UtA @ (V.T @ dB).T).norm())
    return dA, dB, viol


def realized_violation(A, B, dA, dB, U, V):
    """||U^T [(A+dA)(B+dB)^T - A B^T] V||_F: the REALIZED constraint
    violation, including the second-order dA dB^T term that the linearized
    (tangent) constraint drops."""
    return float((U.T @ (dA @ B.T + A @ dB.T + dA @ dB.T) @ V).norm())


def _psgd_ogd_factor(m, Pinv_other, KX, eta, damp=1e-12):
    """One-factor closed-form constrained metric step:
    d = -eta P_C(m), P acting as X -> X Pinv_other, constraints <d, K_i> = 0
    for the constraint matrices KX (K x rows x r)."""
    D = m @ Pinv_other
    PK = KX @ Pinv_other
    M = torch.einsum("iab,jab->ij", KX, PK)
    bvec = torch.einsum("iab,ab->i", KX, D)
    lam = torch.linalg.solve(M + damp * torch.eye(M.shape[0]) * M.diag().max(),
                             bvec)
    return -eta * (D - torch.einsum("i,iab->ab", lam, PK))


def psgd_ogd_sequential(mA, mB, A, B, U, V, eta, damp=1e-12):
    """Sequential (Gauss-Seidel) constrained PSGD: constrain and apply the
    A-step with B fixed (U^T dA B^T V = 0 is LINEAR in dA, hence exact), then
    the B-step with the UPDATED A fixed (U^T (A+dA) dB^T V = 0, again exact).
    The realized change dA B^T + (A+dA) dB^T then satisfies the constraint
    exactly, not just to first order. Uses the same momenta mA, mB (no extra
    gradient evaluation). Returns (dA, dB, realized violation)."""
    k = U.shape[1]
    VtB = V.T @ B
    KA = torch.einsum("ia,jb->ijab", U.T, VtB).reshape(k * k, *A.shape)
    dA = _psgd_ogd_factor(mA, inv_spd(B.T @ B, damp), KA, eta, damp)
    A1 = A + dA
    UtA1 = U.T @ A1
    KB = torch.einsum("jb,ia->ijba", V.T, UtA1).reshape(k * k, *B.shape)
    dB = _psgd_ogd_factor(mB, inv_spd(A1.T @ A1, damp), KB, eta, damp)
    return dA, dB, realized_violation(A, B, dA, dB, U, V)


def exp_ogd_violation():
    """Constraint violation of dual ascent vs inner iterations, against the
    one-shot closed form, on a fixed random instance."""
    print("[ogd-violation]")
    torch.manual_seed(7)
    m, n, r, k = 64, 64, 8, 2
    A = 0.5 * torch.randn(m, r)
    B = 0.5 * torch.randn(n, r)
    G = torch.randn(m, n)
    U = torch.linalg.qr(torch.randn(m, k))[0]
    V = torch.linalg.qr(torch.randn(n, k))[0]
    mA, mB = G @ B, G.T @ A
    eta = 0.1
    J = 60
    fig, ax = plt.subplots(figsize=(8, 4.5))
    shades = ["#4c5159", "#6d737d", "#9099a4"]
    gnorm = float(G.norm())
    for i, mult in enumerate([0.3, 1.0, 3.0]):
        sigma = mult * gnorm / (eta * k)
        hist, _ = lora_muon_ogd_inner(mA, mB, A, B, U, V, eta, sigma, J)
        viols = [h[2] for h in hist]
        ax.semilogy(range(1, J + 1), viols, color=shades[i], lw=2.0,
                    label=fr"LoRA-Muon-OGD dual ascent, $\sigma_\Lambda$={mult:g}$\times$")
    dA_p, dB_p, v_psgd = psgd_ogd_step(mA, mB, A, B, U, V, eta)
    r_psgd = realized_violation(A, B, dA_p, dB_p, U, V)
    _, _, r_seq = psgd_ogd_sequential(mA, mB, A, B, U, V, eta)
    sigma1 = 1.0 * gnorm / (eta * k)
    hist1, _ = lora_muon_ogd_inner(mA, mB, A, B, U, V, eta, sigma1, J)
    r_dual = [realized_violation(A, B, h[0], h[1], U, V) for h in hist1]
    ax.semilogy(range(1, J + 1), r_dual, color="#4c5159", lw=1.3, ls="--",
                label=r"dual ascent ($\sigma_\Lambda$=1$\times$), realized")
    ax.axhline(max(v_psgd, 1e-18), color="#7a3535", lw=2.4,
               label=f"constrained PSGD (closed form), linearized: {v_psgd:.1e}")
    ax.axhline(r_psgd, color="#7a3535", lw=1.6, ls="--",
               label=f"constrained PSGD (closed form), realized: {r_psgd:.1e}")
    ax.axhline(max(r_seq, 1e-18), color="#a05656", lw=1.8, ls=":",
               label=f"sequential A-then-B PSGD, realized: {r_seq:.1e}")
    ax.set_xlabel("inner dual-ascent iteration $j$ (2 msigns each)")
    ax.set_ylabel(r"constraint violation $\|U^\top \Delta W\, V\|_F$")
    ax.set_title("OGD constraint: iterative dual ascent vs closed form",
                 fontsize=12)
    ax.set_ylim(bottom=1e-15)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left",
              bbox_to_anchor=(0.0, 0.1))
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_ogd_violation.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}  (psgd one-shot violation {v_psgd:.2e}; realized "
          f"{r_psgd:.2e}; sequential realized {r_seq:.2e}; dual sigma=1 "
          f"realized at J={J}: {r_dual[-1]:.2e})")
    return {"instance": dict(m=m, n=n, r=r, k=k, eta=eta, seed=7, J=J),
            "psgd_violation": v_psgd, "psgd_realized": r_psgd,
            "sequential_realized": r_seq,
            "dual_sigma1_realized": r_dual,
            "dual_sigma1_linearized": [h[2] for h in hist1]}


def _task2_phase(meth, A1, B1, U, V, T2, p1_loss, eta, steps, beta=0.9,
                 sig_mult=1.0):
    """Run one task-2 training phase. Task-2 loss: 0.5||A B^T - T2||_F^2.
    Returns (forgetting curve, final task-2 loss, mean |violation| per step).
    Dual-ascent variants carry the multiplier Lam across outer steps
    (warm start) — with a cold Lam=0 and J=1, the first inner iterate is
    exactly the unconstrained update and the 'constraint' does nothing."""
    m, r = A1.shape
    n = B1.shape[0]
    k = U.shape[1]
    Ac = A1.clone().requires_grad_(True)
    Bc = B1.clone().requires_grad_(True)
    mAt, mBt = torch.zeros(m, r), torch.zeros(n, r)
    Lam = torch.zeros(k, k)
    loss1_start = p1_loss(Ac, Bc)
    forget, viols, rviols, tcount = [], [], [], 0
    n_evals = steps // 10
    for t in range(steps):
        if not (torch.isfinite(Ac).all() and torch.isfinite(Bc).all()):
            forget.extend([float("nan")] * (n_evals - len(forget)))
            return np.array(forget), float("inf"), float("nan"), float("nan")
        with torch.enable_grad():
            loss2 = 0.5 * (Ac @ Bc.T - T2).pow(2).sum()
            gA, gB = torch.autograd.grad(loss2, [Ac, Bc])
        tcount += 1
        bta = min(tcount / (1 + tcount), beta)
        mAt.mul_(bta).add_(gA, alpha=1 - bta)
        mBt.mul_(bta).add_(gB, alpha=1 - bta)
        with torch.no_grad():
            if meth == "unconstrained":
                RB = inv_sqrt_spd(Bc.T @ Bc)
                RA = inv_sqrt_spd(Ac.T @ Ac)
                dA = -(eta / 2) * msign(mAt @ RB) @ RB
                dB = -(eta / 2) * msign(mBt @ RA) @ RA
                viol = float(((U.T @ dA) @ (V.T @ Bc).T
                              + (U.T @ Ac) @ (V.T @ dB).T).norm())
            elif meth.startswith("PSGD-OGD (sequential"):
                dA, dB, _ = psgd_ogd_sequential(mAt, mBt, Ac, Bc, U, V, eta)
                viol = float(((U.T @ dA) @ (V.T @ Bc).T
                              + (U.T @ Ac) @ (V.T @ dB).T).norm())
            elif meth.startswith("LoRA-Muon-OGD"):
                J = int(meth.split("J=")[1].split(",")[0].rstrip(")"))
                warm = "warm" in meth
                sigma = sig_mult * float(mAt.norm() + mBt.norm()) / (eta * k)
                hist, LamNew = lora_muon_ogd_inner(
                    mAt, mBt, Ac, Bc, U, V, eta, sigma, J,
                    Lam0=Lam if warm else None)
                if warm:
                    Lam = LamNew
                dA, dB, viol = hist[-1]
            else:  # PSGD-OGD closed form
                dA, dB, viol = psgd_ogd_step(mAt, mBt, Ac, Bc, U, V, eta)
            rviols.append(realized_violation(Ac, Bc, dA, dB, U, V))
            Ac.add_(dA)
            Bc.add_(dB)
            viols.append(viol)
        if t % 10 == 0:
            forget.append(max(p1_loss(Ac, Bc) - loss1_start, 1e-18))
    with torch.no_grad():
        final2 = float(0.5 * (Ac @ Bc.T - T2).pow(2).sum())
    return (np.array(forget), final2, float(np.mean(viols)),
            float(np.mean(rviols)))


def exp_ogd_continual(steps=400, seeds=(1, 2, 3, 4, 5)):
    """Two-task continual learning where task-1 knowledge lives exactly in a
    k-dimensional singular block. Task 1: fit the (U1, V1) block of T1.
    Task 2: full-matrix target T2 that conflicts with task 1 inside that
    block. OGD protects the (U1, V1) directions; constraint leakage converts
    directly into forgetting. Per-method lr chosen by task-2 progress."""
    print("[ogd-continual]")
    m = n = 64
    r, k = 8, 4
    beta = 0.9
    methods = ["unconstrained", "LoRA-Muon-OGD (J=1, warm Λ)",
               "LoRA-Muon-OGD (J=5)", "PSGD-OGD (closed form)",
               "PSGD-OGD (sequential A-then-B)"]
    lr_grid = [0.01, 0.02, 0.05, 0.1, 0.2]
    sig_grid = [0.3, 1.0, 3.0]
    curves = {meth: [] for meth in methods}
    task2 = {meth: [] for meth in methods}
    violation = {meth: [] for meth in methods}
    realized = {meth: [] for meth in methods}
    chosen = {meth: [] for meth in methods}
    for sd in seeds:
        g = torch.Generator().manual_seed(500 + sd)
        U = torch.linalg.qr(torch.randn(m, k, generator=g))[0]
        V = torch.linalg.qr(torch.randn(n, k, generator=g))[0]
        T1 = torch.randn(m, n, generator=g) / math.sqrt(n)
        # task-1 loss: only the (U, V) block matters
        def p1_loss(A, B, U=U, V=V, T1=T1):
            with torch.no_grad():
                return float(0.5 * (U.T @ (A @ B.T - T1) @ V).pow(2).sum())
        # task-2 target: conflicts with task 1 inside the protected block
        T2 = torch.randn(m, n, generator=g) / math.sqrt(n)
        # --- train task 1 (unconstrained LoRA-Muon on the block loss) ---
        A = (0.3 * torch.randn(m, r, generator=g)).requires_grad_(True)
        B = (0.3 * torch.randn(n, r, generator=g)).requires_grad_(True)
        opt = LoRAMuon(A, B, lr=0.05, beta=beta)
        for t in range(300):
            opt.step(lambda: 0.5 * (U.T @ (A @ B.T - T1) @ V).pow(2).sum())
        A1, B1 = A.detach().clone(), B.detach().clone()
        # --- task 2 per method: lr selected by final task-2 loss, then the
        # dual step size sigma (dual-ascent methods only) by least forgetting
        for meth in methods:
            best = None
            for lr in lr_grid:
                f, l2, vi, rv = _task2_phase(meth, A1, B1, U, V, T2, p1_loss,
                                             lr, steps, beta)
                if best is None or l2 < best[1]:
                    best = (f, l2, vi, lr, rv, 1.0)
            if meth.startswith("LoRA-Muon-OGD"):
                for sg in sig_grid:
                    if sg == 1.0:
                        continue
                    f, l2, vi, rv = _task2_phase(meth, A1, B1, U, V, T2,
                                                 p1_loss, best[3], steps,
                                                 beta, sig_mult=sg)
                    if np.isfinite(f[-1]) and f[-1] < best[0][-1]:
                        best = (f, l2, vi, best[3], rv, sg)
            curves[meth].append(best[0])
            task2[meth].append(best[1])
            violation[meth].append(best[2])
            realized[meth].append(best[4])
            chosen[meth].append(dict(lr=best[3], sigma_mult=best[5]))
        print(f"  seed {sd}: " + "; ".join(
            f"{meth}: forget={curves[meth][-1][-1]:.2e}, task2={task2[meth][-1]:.3f}"
            for meth in methods), flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(0, steps, 10)
    for meth in methods:
        c, ls = STYLE[meth]
        cur = np.stack(curves[meth])
        gmean = np.exp(np.log(cur).mean(0))
        lo = np.exp(np.log(cur).mean(0) - np.log(cur).std(0))
        hi = np.exp(np.log(cur).mean(0) + np.log(cur).std(0))
        ax.plot(xs, gmean, color=c, ls=ls, lw=2.2, label=meth)
        ax.fill_between(xs, lo, hi, color=c, alpha=0.12, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("task-2 training step")
    ax.set_ylabel("task-1 forgetting (loss increase)")
    ax.set_title("Forgetting under the OGD constraint (protected block toy)",
                 fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_ogd_forgetting.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")
    fin = {meth: np.stack(curves[meth])[:, -1] for meth in methods}
    return {meth: {"task2_final_mean": float(np.mean(task2[meth])),
                   "task2_final_std": float(np.std(task2[meth], ddof=1)),
                   "final_forgetting_mean": float(fin[meth].mean()),
                   "final_forgetting_std": float(fin[meth].std(ddof=1)),
                   "final_forgetting_std_ddof0": float(fin[meth].std()),
                   "final_forgetting_per_seed": [float(x) for x in fin[meth]],
                   "task2_per_seed": [float(x) for x in task2[meth]],
                   "mean_violation": float(np.mean(violation[meth])),
                   "mean_realized_violation": float(np.mean(realized[meth])),
                   "chosen": chosen[meth],
                   "std": "sample (ddof=1)", "seeds": list(seeds)}
            for meth in methods}


# ---------------------------------------------------------------- held-out protocol
# Added 2026-11 (audit follow-up). Every driver below selects hyperparameters
# on SELECTION seeds 1-5 and reports on disjoint HELD-OUT seeds 6-15
# (10 seeds), mean +- sample std (ddof=1). Learning-rate grids start from the
# original 10-point logspace(-3, 0) and are extended automatically (factor
# 10^(1/3) per point) whenever the selected value lands on a grid edge, so
# every selected lr is interior. Numeric preconditioner-lr grids are extended
# the same way. Results go to assets/images/lora_psgd_<exp>.json.

SEL_SEEDS = (1, 2, 3, 4, 5)
REP_SEEDS = tuple(range(6, 16))
INF = float("inf")
BASE_LRS = [float(x) for x in np.logspace(-3, 0, 10)]
LR_STEP = 10 ** (1 / 3)


_PAR = {"fn": None, "child": False}


def _pcall(args):
    _PAR["child"] = True
    torch.set_num_threads(1)
    return _PAR["fn"](*args)


def pmap(fn, items):
    """Map fn over argument tuples with a fork pool of LORA_PROCS workers
    (sequential when LORA_PROCS <= 1 or inside a worker). Results are
    identical to the sequential map: every run seeds its own RNGs."""
    import multiprocessing as mp
    n = int(os.environ.get("LORA_PROCS", "1"))
    if n <= 1 or _PAR["child"] or not items:
        return [fn(*a) for a in items]
    _PAR["fn"] = fn
    with mp.get_context("fork").Pool(min(n, len(items))) as pool:
        return pool.map(_pcall, items, chunksize=1)


def variant(cls, **attrs):
    """Subclass of an optimizer class with class attributes overridden
    (MAX_SKEW, DEFAULTS, KW, SCHED, WARMUP, RANK, ...)."""
    return type(cls.__name__ + "_v", (cls,), dict(attrs))


def _mean_or_inf(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.mean()) if np.all(np.isfinite(xs)) else INF


def _stats(xs):
    xs = np.asarray(xs, dtype=float)
    ok = np.all(np.isfinite(xs))
    return dict(mean=float(xs.mean()) if ok else INF,
                std=float(xs.std(ddof=1)) if ok and len(xs) > 1 else None,
                n=int(len(xs)), per_seed=[float(x) for x in xs])


def paired(a, b):
    """Paired difference a - b over matched seeds: mean, sample std and a
    two-sided 95% t confidence interval."""
    from scipy.stats import t as tdist
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if not np.all(np.isfinite(d)):
        return dict(mean=None, std=None, ci95=None, n=n)
    sd = float(d.std(ddof=1))
    h = float(tdist.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return dict(mean=float(d.mean()), std=sd,
                ci95=[float(d.mean() - h), float(d.mean() + h)], n=n,
                ratio_of_means=float(np.mean(a) / np.mean(b)))


def select_grid(score, lr_grid=None, p_grid=None, max_ext=6):
    """Minimize score(p, lr) (mean final gap on selection seeds) over a
    (p, lr) grid; extend whichever grid the argmin sits on the edge of.
    p_grid=None means no numeric preconditioner knob. Returns
    (best_p, best_lr, table, edge_flags)."""
    lr_grid = sorted(lr_grid or BASE_LRS)
    p_grid = [None] if p_grid is None else sorted(p_grid)
    table = {}
    for _ in range(max_ext + 1):
        todo = [(p, lr) for p in p_grid for lr in lr_grid
                if (p, lr) not in table]
        for k, v in zip(todo, pmap(score, todo)):
            table[k] = v
        (bp, blr) = min(table, key=lambda k: table[k])
        ext = False
        if blr == lr_grid[0]:
            lr_grid = [lr_grid[0] / LR_STEP ** 2, lr_grid[0] / LR_STEP] + lr_grid
            ext = True
        elif blr == lr_grid[-1]:
            lr_grid = lr_grid + [lr_grid[-1] * LR_STEP, lr_grid[-1] * LR_STEP ** 2]
            ext = True
        if len(p_grid) > 1:
            if bp == p_grid[0]:
                p_grid = [p_grid[0] / math.sqrt(10)] + p_grid
                ext = True
            elif bp == p_grid[-1]:
                p_grid = p_grid + [p_grid[-1] * math.sqrt(10)]
                ext = True
        if not ext:
            break
    bp, blr = min(table, key=lambda k: table[k])
    edge = dict(lr_edge=blr in (min(lr_grid), max(lr_grid)),
                p_edge=(len(p_grid) > 1 and bp in (min(p_grid), max(p_grid))))
    tab = [dict(p=k[0], lr=k[1], sel_mean=v) for k, v in sorted(
        table.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1]))]
    return bp, blr, tab, edge


def block_factory(cond, lr_precond, max_skew=1.0, warmup=None):
    wb = (100 if cond <= 1.0 else 200) if warmup is None else warmup
    return variant(PSGDKronBlockProbe, MAX_SKEW=max_skew,
                   DEFAULTS=dict(warmup=wb, lr_precond_warm=0.5,
                                 lr_precond=lr_precond, sched=None))


DD = " [dense⊗dense]"   # label suffix for preconditioner_max_skew = inf


def bench_arms(cond, with_rebalanced=False):
    """name -> (factory_of_p, p_grid). p is the numeric preconditioner-lr knob
    (block-probed variants only)."""
    arms = {
        "PSGD metric fixed point": (lambda p: MetricPSGD, None),
        "PSGD KronNewton (block-probed)":
            (lambda p: block_factory(cond, p), [0.03, 0.1, 0.3]),
        "PSGD KronNewton (block-probed)" + DD:
            (lambda p: block_factory(cond, p, INF), [0.03, 0.1, 0.3]),
        "PSGD KronNewton (joint, deep-tuned)":
            (lambda p: PSGDKronJointTuned, None),
        "PSGD KronNewton (joint, deep-tuned)" + DD:
            (lambda p: variant(PSGDKronJointTuned, MAX_SKEW=INF), None),
        "PSGD KronNewton (Li, online)": (lambda p: PSGDKron, None),
        "PSGD KronNewton (Li, online)" + DD:
            (lambda p: variant(PSGDKron, MAX_SKEW=INF), None),
        "AdamW": (lambda p: AdamWFactors, None),
        "Spectron": (lambda p: Spectron, None),
        "LoRA-Muon": (lambda p: LoRAMuon, None),
        "naive factor Muon": (lambda p: NaiveFactorMuon, None),
    }
    if with_rebalanced:
        arms["PSGD KronNewton (rebalanced init)"] = (
            lambda p: PSGDKronRebalanced, None)
    return arms


def _finals(problem_fn, factory, lr, seeds, gauge=1.0, anneal=0,
            budget=False, steps=600):
    f = lambda sd: float(run_one(problem_fn(seed=100 + sd), factory, lr,
                                 steps=steps, seed=sd, gauge=gauge,
                                 anneal=anneal, budget=budget)[-1])
    return pmap(f, [(sd,) for sd in seeds])


def _curves(problem_fn, factory, lr, seeds, anneal=0, steps=600):
    f = lambda sd: run_one(problem_fn(seed=100 + sd), factory, lr,
                           steps=steps, seed=sd, anneal=anneal)
    return np.stack(pmap(f, [(sd,) for sd in seeds]))


def _save(name, obj):
    p = os.path.join(OUT, f"lora_psgd_{name}.json")
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)
    print(f"  wrote {p}")


def _bench_figure(tag, cond, anneal, res, curves, steps=600):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(0, steps + 1, 10)
    inits, fins = [], []
    for name, cur in curves.items():
        base = name.replace(DD, "")
        c, ls = STYLE[base]
        if name.endswith(DD):
            ls = (0, (1, 1.5))
        mean = np.nanmean(cur, axis=0)
        sd = np.nanstd(cur, axis=0, ddof=1)
        ax.plot(xs[:len(mean)], mean, color=c, ls=ls, lw=2.0,
                label=f"{name} (lr={res[name]['lr']:.3g})")
        ax.fill_between(xs[:len(mean)], mean - sd, mean + sd, color=c,
                        alpha=0.10, lw=0)
        if np.isfinite(mean[0]):
            inits.append(mean[0])
        if np.isfinite(mean[-1]):
            fins.append(mean[-1])
    ax.set_yscale("log")
    if inits and fins:
        ax.set_ylim(bottom=0.3 * min(fins), top=5 * np.median(inits))
    ax.set_xlabel("step")
    ax.set_ylabel(r"loss gap  $f(W) - f^\star_{\mathrm{rank}\,r}$")
    suffix = f", terminal anneal ({anneal} steps)" if anneal else ""
    ax.set_title(f"LoRA rank-8 weighted approximation, cond={cond:g}{suffix}"
                 f" (10 held-out seeds)", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    p = os.path.join(OUT, f"lora_psgd_bench_{tag}.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")


def exp_heldout(tag, cond, anneal=0, steps=600):
    """Benchmark with held-out reporting (TODOs: >=10 seeds, lr selected on
    seeds 1-5 and reported on 6-15; max_skew=inf rows for every KronNewton
    variant; paired differences with 95% CIs)."""
    print(f"[heldout:{tag}] cond={cond} anneal={anneal}")
    problem_fn = lambda seed: SketchQuadratic(cond_L=cond, cond_R=cond,
                                              seed=seed)
    arms = bench_arms(cond, with_rebalanced=(tag == "iso"))
    res, curves = {}, {}
    for name, (fac, pgrid) in arms.items():
        t0 = time.time()
        score = lambda p, lr: _mean_or_inf(_finals(
            problem_fn, fac(p), lr, SEL_SEEDS, anneal=anneal, steps=steps))
        bp, blr, tab, edge = select_grid(score, p_grid=pgrid)
        cur = _curves(problem_fn, fac(bp), blr, REP_SEEDS, anneal=anneal,
                      steps=steps)
        res[name] = dict(lr=blr, lr_precond=bp, edge=edge, grid=tab,
                         heldout=_stats(cur[:, -1]))
        if name != "PSGD KronNewton (rebalanced init)":
            curves[name] = cur
        print(f"  {name:48s} lr={blr:.4g} p={bp} "
              f"held-out {res[name]['heldout']['mean']:.4e} ± "
              f"{(res[name]['heldout']['std'] or 0):.1e} edge={edge} "
              f"({time.time() - t0:.0f}s)", flush=True)
    pairs = {}
    for ref in ("PSGD metric fixed point", "LoRA-Muon"):
        for name in res:
            if name != ref:
                pairs[f"{name} - {ref}"] = paired(
                    res[name]["heldout"]["per_seed"],
                    res[ref]["heldout"]["per_seed"])
    b, bd = ("PSGD KronNewton (block-probed)",
             "PSGD KronNewton (block-probed)" + DD)
    pairs[f"{bd} - {b}"] = paired(res[bd]["heldout"]["per_seed"],
                                  res[b]["heldout"]["per_seed"])
    plot = {k: v for k, v in curves.items()
            if not (k.endswith(DD) and "block" not in k)}
    _bench_figure(tag, cond, anneal, res, plot, steps)
    out = dict(protocol=dict(task="SketchQuadratic 64x64 r=8 batch=16",
                             cond=cond, steps=steps, anneal=anneal,
                             selection_seeds=SEL_SEEDS,
                             heldout_seeds=REP_SEEDS,
                             problem_seed="100+seed", init_seed="seed",
                             probe_seed="torch.manual_seed(20000+seed)",
                             std="sample (ddof=1)",
                             block_probe_warmup=100 if cond <= 1 else 200),
               results=res, paired=pairs)
    _save(f"heldout_{tag}", out)
    return out


def _gauge_figure(results, names, scales):
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    for n in names:
        base = n.replace(DD, "")
        ccol, ls = STYLE[base]
        if n.endswith(DD):
            ls = (0, (4, 1.5, 1, 1.5))
        m = np.array([results[n][str(c)]["mean"] for c in scales])
        mask = np.isfinite(m)
        ax.plot(np.array(scales)[mask], m[mask], marker="o", color=ccol,
                ls=ls, lw=2.0, ms=4,
                label=n + ("" if mask.all() else " (x = diverged)"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(scales)
    ax.set_xticklabels([str(c) for c in scales])
    ax.set_xlabel(r"initialization gauge imbalance $c$:  $(A,B)\mapsto(cA,\,B/c)$")
    ax.set_ylabel("final loss gap (mean over seeds)")
    ax.set_title("Gauge robustness (optimizer state not transported; "
                 "10 held-out seeds)", fontsize=12)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=10,
               loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.24, 1, 1))
    p = os.path.join(OUT, "lora_psgd_gauge.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")


def exp_gauge_heldout(steps=600, scales=(1, 3, 9, 27)):
    """Gauge robustness on the 10 held-out seeds with the iso table's selected
    lrs (and preconditioner lrs), so the c=1 column IS the iso table."""
    print("[gauge-heldout]")
    with open(os.path.join(OUT, "lora_psgd_heldout_iso.json")) as f:
        iso = json.load(f)["results"]
    arms = bench_arms(1.0, with_rebalanced=True)
    names = ["LoRA-Muon", "PSGD metric fixed point",
             "PSGD KronNewton (Li, online)",
             "PSGD KronNewton (Li, online)" + DD,
             "PSGD KronNewton (joint, deep-tuned)",
             "PSGD KronNewton (joint, deep-tuned)" + DD,
             "PSGD KronNewton (block-probed)",
             "PSGD KronNewton (block-probed)" + DD,
             "PSGD KronNewton (rebalanced init)", "Spectron", "AdamW"]
    problem_fn = lambda seed: SketchQuadratic(seed=seed)
    results = {}
    for n in names:
        fac = arms[n][0](iso[n]["lr_precond"])
        results[n] = {}
        for c in scales:
            fin = _finals(problem_fn, fac, iso[n]["lr"], REP_SEEDS,
                          gauge=float(c), steps=steps)
            results[n][str(c)] = _stats(fin)
            print(f"  c={c:3d} {n:48s} gap={results[n][str(c)]['mean']:.4e}",
                  flush=True)
    _gauge_figure(results, names, scales)
    out = dict(protocol=dict(seeds=REP_SEEDS, scales=scales, steps=steps,
                             lrs="from lora_psgd_heldout_iso.json",
                             lr={n: iso[n]["lr"] for n in names},
                             lr_precond={n: iso[n]["lr_precond"] for n in names}),
               results=results)
    _save("gauge", out)
    return out


def exp_budget(steps=600):
    """Equal-oracle-budget control: block-probed KronNewton whose fit-only
    warm-up comes OUT of the 600-evaluation budget (600 - w parameter steps).
    Warm-up length w and lr selected on seeds 1-5, reported on 6-15."""
    print("[budget]")
    out = {}
    for tag, cond in (("iso", 1.0), ("aniso", 100.0)):
        with open(os.path.join(OUT, f"lora_psgd_heldout_{tag}.json")) as f:
            ho = json.load(f)["results"]
        problem_fn = lambda seed, c=cond: SketchQuadratic(cond_L=c, cond_R=c,
                                                          seed=seed)
        out[tag] = {}
        for name, skew in (("PSGD KronNewton (block-probed)", 1.0),
                           ("PSGD KronNewton (block-probed)" + DD, INF)):
            lp = ho[name]["lr_precond"]
            wgrid = [2, 25, 50, 100, 200]   # w=2: one fit per factor (minimum)
            score = lambda w, lr: _mean_or_inf(_finals(
                problem_fn, block_factory(cond, lp, skew, int(w)), lr,
                SEL_SEEDS, budget=True, steps=steps))
            table = {}
            while True:
                for w in wgrid:
                    if w in table:
                        continue
                    s_w = lambda p, lr, w=w: score(w, lr)
                    _, lr_w, tab_w, edge_w = select_grid(s_w)
                    table[w] = dict(lr=lr_w, edge=edge_w,
                                    sel_mean=min(r["sel_mean"] for r in tab_w))
                best = min(table, key=lambda w: table[w]["sel_mean"])
                if best == wgrid[-1] and len(wgrid) < 8:
                    wgrid.append(wgrid[-1] * 2)
                    continue
                break
            best = (best, table[best]["sel_mean"])
            bw = best[0]
            blr = table[bw]["lr"]
            fin = _finals(problem_fn, block_factory(cond, lp, skew, bw), blr,
                          REP_SEEDS, budget=True, steps=steps)
            out[tag][name] = dict(warmup=bw, param_steps=steps - bw, lr=blr,
                                  lr_precond=lp, warmup_table=table,
                                  heldout=_stats(fin),
                                  vs_metric=paired(
                                      fin, ho["PSGD metric fixed point"]
                                      ["heldout"]["per_seed"]),
                                  vs_unbudgeted=paired(
                                      fin, ho[name]["heldout"]["per_seed"]))
            print(f"  {tag} {name}: w={bw} lr={blr:.4g} held-out "
                  f"{out[tag][name]['heldout']['mean']:.4e} ± "
                  f"{out[tag][name]['heldout']['std']:.1e}", flush=True)
    _save("budget", dict(protocol=dict(
        budget="600 closure evaluations = warm-up + parameter steps "
               "(each Newton evaluation also does one Hvp)",
        selection_seeds=SEL_SEEDS, heldout_seeds=REP_SEEDS), results=out))
    return out


def tune_arms():
    """Configurations of the exploratory 'tuning the fit' sweep, now
    committed as a full factorial over the knobs the post discusses.
    Categorical knobs; lr tuned per config (grid extended until interior)."""
    C = ("const", 0.1, 0.01, 600)
    E = ("exp", 0.3, 0.01, 600)
    S = ("step", 0.1, 0.01, 600)
    arms = {}
    for sch in (C, E):
        for bL in (0.9, 0.99):
            for dq in ("QEQ", "Q0.5EQ1.5"):
                arms[f"joint clip-free sched={sch[0]} betaL={bL} dQ={dq}"] = (
                    "KronNewton joint, clip-free",
                    variant(PSGDKronJointTuned, SCHED=sch,
                            KW=dict(grad_clip_max_norm=INF, betaL=bL, dQ=dq)))
    for rank in (10, 20, 40):
        for sch in (C, E):
            arms[f"LRA joint rank={rank} sched={sch[0]}"] = (
                "LRA joint over (A,B)",
                variant(PSGDLRAJoint, RANK=rank, SCHED=sch))
    for sch in (C, S, E):
        for bL in (0.9, 0.99):
            arms[f"KronWhiten sched={sch[0]} betaL={bL}"] = (
                "KronWhiten",
                variant(PSGDKronWhitenSched, SCHED=sch, KW=dict(betaL=bL)))
    return arms


def exp_tune(steps=600):
    print("[tune]")
    arms = tune_arms()
    out = {}
    for tag, cond in (("iso", 1.0), ("aniso", 100.0)):
        problem_fn = lambda seed, c=cond: SketchQuadratic(cond_L=c, cond_R=c,
                                                          seed=seed)
        cfg_res = {}
        for cname, (family, fac) in arms.items():
            t0 = time.time()
            score = lambda p, lr: _mean_or_inf(_finals(
                problem_fn, fac, lr, SEL_SEEDS, steps=steps))
            _, blr, tab, edge = select_grid(score)
            cfg_res[cname] = dict(family=family, lr=blr, edge=edge,
                                  sel_mean=min(r["sel_mean"] for r in tab),
                                  grid=tab)
            print(f"  {tag} {cname:50s} lr={blr:.4g} sel="
                  f"{cfg_res[cname]['sel_mean']:.4e} ({time.time()-t0:.0f}s)",
                  flush=True)
        fam_best = {}
        for cname, r in cfg_res.items():
            f = r["family"]
            if f not in fam_best or r["sel_mean"] < cfg_res[fam_best[f]]["sel_mean"]:
                fam_best[f] = cname
        heldout = {}
        for f, cname in fam_best.items():
            fin = _finals(problem_fn, arms[cname][1], cfg_res[cname]["lr"],
                          REP_SEEDS, steps=steps)
            heldout[f] = dict(config=cname, lr=cfg_res[cname]["lr"],
                              heldout=_stats(fin))
            print(f"  {tag} BEST {f}: {cname} held-out "
                  f"{heldout[f]['heldout']['mean']:.4e} ± "
                  f"{heldout[f]['heldout']['std']:.1e}", flush=True)
        out[tag] = dict(configs=cfg_res, best=heldout)
    _save("tune", dict(protocol=dict(selection_seeds=SEL_SEEDS,
                                     heldout_seeds=REP_SEEDS, steps=steps,
                                     note="config and lr selected on "
                                          "selection seeds; best config per "
                                          "family reported on held-out seeds"),
                       results=out))
    return out


def _precond_fit_error(opt, A, B, nprobe=8):
    """Relative error of the A-side block-probed Kron preconditioner against
    its population Newton fixed point for the sketched iso loss:
    P* = (E[K^2])^{-1/2} on the r-index, I on the m-index, with
    K = B^T W B, W = Omega Omega^T / b, so
    E[K^2] = (1 + 1/b) S_B^2 + tr(S_B) S_B / b (Gaussian Wishart)."""
    if opt._QLs[0] is None:
        return float("nan")
    b = 16
    SB = (B.T @ B).detach()
    EK2 = (1 + 1 / b) * SB @ SB + torch.trace(SB) * SB / b
    w, V = torch.linalg.eigh(EK2)
    Pstar = (V * w.rsqrt()) @ V.T
    g = torch.Generator().manual_seed(77)
    num = den = 0.0
    for _ in range(nprobe):
        X = torch.randn(A.shape, generator=g)
        PX = precond_grad_kron(*opt._QLs[0], X)
        T = X @ Pstar
        num += float((PX - T).pow(2).sum())
        den += float(T.pow(2).sum())
    return math.sqrt(num / den)


def exp_warmup(steps=600):
    """Block-probe warm-up convergence. (a) relative error of the A-side fit
    to its population fixed point during a 300-iteration fit-only phase at
    gauge c = 1 and c = 27; (b) final gap at c = 27 versus warm-up length at
    the iso-selected lr (held-out seeds)."""
    print("[warmup]")
    with open(os.path.join(OUT, "lora_psgd_heldout_iso.json")) as f:
        iso = json.load(f)["results"]
    out = {"fit_error": {}, "gap_vs_warmup": {}}
    W = 300
    for name, skew in (("PSGD KronNewton (block-probed)", 1.0),
                       ("PSGD KronNewton (block-probed)" + DD, INF)):
        lp = iso[name]["lr_precond"]
        out["fit_error"][name] = {}
        for c in (1, 27):
            errs = []
            for sd in REP_SEEDS:
                prob = SketchQuadratic(seed=100 + sd)
                A, B = prob.init_factors(gauge=float(c), seed=sd)
                torch.manual_seed(20_000 + sd)
                opt = block_factory(1.0, lp, skew, W)(A, B, 0.0)
                e = []
                for t in range(W):
                    opt.step(lambda: prob.closure(A, B))
                    if t % 2 == 0:
                        e.append(_precond_fit_error(opt, A, B))
                errs.append(e)
            errs = np.array(errs)
            out["fit_error"][name][str(c)] = dict(
                iters=list(range(1, W + 1, 2)),
                median=[float(x) for x in np.median(errs, 0)],
                q25=[float(x) for x in np.quantile(errs, 0.25, 0)],
                q75=[float(x) for x in np.quantile(errs, 0.75, 0)])
            med = np.median(errs, 0)
            print(f"  {name} c={c}: fit rel err at iters 1/51/101/201/299 = "
                  f"{med[0]:.3f}/{med[25]:.3f}/{med[50]:.3f}/{med[100]:.3f}/"
                  f"{med[-1]:.3f}", flush=True)
        out["gap_vs_warmup"][name] = {}
        for w in (2, 25, 50, 100, 200):
            for c in (1, 27):
                fin = _finals(lambda seed: SketchQuadratic(seed=seed),
                              block_factory(1.0, lp, skew, w), iso[name]["lr"],
                              REP_SEEDS, gauge=float(c), steps=steps)
                out["gap_vs_warmup"][name][f"w={w},c={c}"] = _stats(fin)
                print(f"  {name} w={w} c={c}: gap "
                      f"{_stats(fin)['mean']:.4e}", flush=True)
    _warmup_figure(out)
    _save("warmup", dict(protocol=dict(seeds=REP_SEEDS, fit_iters=W,
                                       lr="iso held-out selection"),
                         results=out))
    return out


def _warmup_figure(out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, ls in (("PSGD KronNewton (block-probed)", "-"),
                     ("PSGD KronNewton (block-probed)" + DD, (0, (1, 1.5)))):
        for c, col in (("1", "#a05656"), ("27", "#7a3535")):
            d = out["fit_error"][name][c]
            ax1.plot(d["iters"], d["median"], color=col, ls=ls, lw=2.0,
                     label=f"c={c}" + (", dense⊗dense" if DD in name else ""))
            ax1.fill_between(d["iters"], d["q25"], d["q75"], color=col,
                             alpha=0.12, lw=0)
        ws = [2, 25, 50, 100, 200]
        for c, col in (("1", "#a05656"), ("27", "#7a3535")):
            m = [out["gap_vs_warmup"][name][f"w={w},c={c}"]["mean"] for w in ws]
            ax2.plot(ws, m, marker="o", color=col, ls=ls, lw=2.0, ms=4,
                     label=f"c={c}" + (", dense⊗dense" if DD in name else ""))
    ax1.set_yscale("log")
    ax1.set_xlabel("fit-only warm-up iteration")
    ax1.set_ylabel("A-side relative error to population fixed point")
    ax1.set_title("warm-up fit error (median, IQR; 10 seeds)", fontsize=12)

    ax2.set_yscale("log")
    ax2.set_xlabel("warm-up length (fit-only iterations)")
    ax2.set_ylabel("final loss gap after 600 parameter steps")
    ax2.set_title("final gap vs warm-up length (iso)", fontsize=12)
    fig.legend(*ax1.get_legend_handles_labels(), frameon=False, fontsize=11,
               loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    p = os.path.join(OUT, "lora_psgd_warmup.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")


def exp_mixed_heldout(steps=600):
    """Mixed-criterion sweep with held-out reporting: lr per lambda and the
    best lambda selected on seeds 1-5; every lambda reported on seeds 6-15
    (iso lambda = 0.5 additionally on seeds 6-25); gauge ratio
    gap(c=27)/gap(c=1) on seeds 6-15 at the iso-selected lrs."""
    print("[mixed-heldout]")
    lams = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]
    cfgs = {
        "iso": (1.0, dict(warmup=100, lr_precond_warm=0.5, lr_precond=0.3,
                          sched=None)),
        "aniso": (100.0, dict(warmup=200, lr_precond_warm=0.5,
                              lr_precond=0.02, sched=None)),
    }
    out = {}
    for tag, (cond, cfg) in cfgs.items():
        prob_fn = lambda seed, c=cond: SketchQuadratic(cond_L=c, cond_R=c,
                                                       seed=seed)
        rows = {}
        for lam in lams:
            score = lambda p, lr: _mean_or_inf(
                [_run_mixed(prob_fn, lam, lr, cfg, sd, steps=steps)
                 for sd in SEL_SEEDS])
            _, blr, tab, edge = select_grid(score)
            rep = REP_SEEDS
            if tag == "iso" and lam == 0.5:
                rep = tuple(range(6, 26))
            fin = [_run_mixed(prob_fn, lam, blr, cfg, sd, steps=steps)
                   for sd in rep]
            rows[str(lam)] = dict(lr=blr, edge=edge,
                                  sel_mean=min(r["sel_mean"] for r in tab),
                                  heldout=_stats(fin))
            print(f"  {tag} lam={lam:.2f}: lr={blr:.4g} sel="
                  f"{rows[str(lam)]['sel_mean']:.4e} held-out "
                  f"{rows[str(lam)]['heldout']['mean']:.4e} ± "
                  f"{(rows[str(lam)]['heldout']['std'] or 0):.1e}", flush=True)
        lam_star = min(rows, key=lambda k: rows[k]["sel_mean"])
        pair0 = {k: paired(rows[k]["heldout"]["per_seed"][:10],
                           rows["0.0"]["heldout"]["per_seed"][:10])
                 for k in rows if k != "0.0"}
        out[tag] = dict(rows=rows, lam_selected=float(lam_star),
                        paired_vs_lam0=pair0, cfg=cfg)
    cond, cfg = cfgs["iso"]
    prob_fn = lambda seed: SketchQuadratic(seed=seed)
    ratios = {}
    for lam in lams:
        lr = out["iso"]["rows"][str(lam)]["lr"]
        g1 = [_run_mixed(prob_fn, lam, lr, cfg, sd, gauge=1.0, steps=steps)
              for sd in REP_SEEDS]
        g27 = [_run_mixed(prob_fn, lam, lr, cfg, sd, gauge=27.0, steps=steps)
               for sd in REP_SEEDS]
        r = (np.mean(g27) / np.mean(g1)
             if np.all(np.isfinite(g1 + g27)) else INF)
        ratios[str(lam)] = dict(ratio=float(r), c1=_stats(g1), c27=_stats(g27))
        print(f"  gauge lam={lam:.2f}: ratio {r:.3f}", flush=True)
    out["gauge_ratio"] = ratios
    _mixed_figure(out, lams)
    _save("mixed", dict(protocol=dict(selection_seeds=SEL_SEEDS,
                                      heldout_seeds=REP_SEEDS,
                                      iso_lam05_seeds=list(range(6, 26)),
                                      lams=lams, steps=steps,
                                      probe_seed="torch.manual_seed(9000+seed)"),
                        results=out))
    return out


def _mixed_figure(out, lams):
    ratios = out["gauge_ratio"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for tag, color in (("iso", "#a05656"), ("aniso", "#7a3535")):
        ms = np.array([out[tag]["rows"][str(l)]["heldout"]["mean"] for l in lams])
        ss = np.array([out[tag]["rows"][str(l)]["heldout"]["std"] or 0
                       for l in lams])
        ax1.plot(lams, ms, "o-", color=color, lw=2.2, ms=5,
                 label=f"{tag} (cond={'1' if tag == 'iso' else '100'})")
        ax1.fill_between(lams, ms - ss, ms + ss, color=color, alpha=0.12, lw=0)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"whitening fraction $\lambda$")
    ax1.set_ylabel("final loss gap (held-out seeds)")
    ax1.set_title("mixture quality", fontsize=12)
    ax1.legend(frameon=False, fontsize=10.5)
    rs = np.array([ratios[str(l)]["ratio"] for l in lams])
    fin = np.isfinite(rs)
    ax2.plot(np.array(lams)[fin], rs[fin], "o-", color="#4c5159", lw=2.2, ms=5)
    if not fin.all():
        ax2.plot(np.array(lams)[~fin], [rs[fin].max() * 2] * int((~fin).sum()),
                 "x", color="#4c5159", ms=9, mew=2.5)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"whitening fraction $\lambda$")
    ax2.set_ylabel(r"gauge degradation  gap($c{=}27$) / gap($c{=}1$)")
    ax2.set_title("gauge ratio vs whitening fraction", fontsize=12)
    fig.suptitle(r"Mixed criterion: Newton pairs w.p. $1-\lambda$, "
                 r"whitening pairs w.p. $\lambda$", fontsize=13)
    fig.tight_layout()
    p = os.path.join(OUT, "lora_psgd_mixed_criterion.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"  wrote {p}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all",
                    choices=["all", "identity", "iso", "aniso", "gauge",
                             "transfer", "ogd", "continual", "mixed",
                             "anneal", "perindex",
                             # 2026-11 held-out drivers (own JSON files)
                             "heldout_iso", "heldout_aniso",
                             "heldout_anneal", "gauge_heldout", "budget",
                             "tune", "warmup", "mixed_heldout",
                             "perindex_fig", "gauge_fig",
                             "warmup_fig", "mixed_fig"])
    args = ap.parse_args()
    t0 = time.time()
    results = {}
    if args.exp in ("all", "identity"):
        results["identity"] = exp_identity()
    if args.exp in ("all", "iso"):
        results["bench_iso"] = exp_benchmark("iso", cond=1.0)
    if args.exp in ("all", "aniso"):
        results["bench_aniso"] = exp_benchmark("aniso", cond=100.0)
    if args.exp in ("all", "gauge"):
        results["gauge"] = exp_gauge()
    if args.exp in ("all", "transfer"):
        results["lr_transfer"] = exp_lr_transfer()
    if args.exp in ("all", "ogd"):
        results["ogd_violation"] = exp_ogd_violation()
    if args.exp in ("all", "continual"):
        results["ogd_continual"] = exp_ogd_continual()
    if args.exp == "mixed":
        results["mixed_criterion"] = exp_mixed()
    if args.exp == "perindex":
        results["perindex_mixed"] = exp_perindex()
    if args.exp == "anneal":
        results["bench_iso_anneal"] = exp_benchmark("iso_anneal", cond=1.0,
                                                    anneal=100)
        results["bench_aniso_anneal"] = exp_benchmark("aniso_anneal",
                                                      cond=100.0, anneal=100)
    if args.exp == "heldout_iso":
        exp_heldout("iso", 1.0)
        return
    if args.exp == "heldout_aniso":
        exp_heldout("aniso", 100.0)
        return
    if args.exp == "heldout_anneal":
        exp_heldout("iso_anneal", 1.0, anneal=100)
        exp_heldout("aniso_anneal", 100.0, anneal=100)
        return
    if args.exp == "gauge_heldout":
        exp_gauge_heldout()
        return
    if args.exp == "gauge_fig":
        with open(os.path.join(OUT, "lora_psgd_gauge.json")) as f:
            g = json.load(f)
        _gauge_figure(g["results"], list(g["results"]),
                      tuple(g["protocol"]["scales"]))
        return
    if args.exp == "perindex_fig":
        exp_perindex_fig()
        return
    if args.exp == "warmup_fig":   # plot-only from the saved JSON
        with open(os.path.join(OUT, "lora_psgd_warmup.json")) as f:
            _warmup_figure(json.load(f)["results"])
        return
    if args.exp == "mixed_fig":    # plot-only from the saved JSON
        with open(os.path.join(OUT, "lora_psgd_mixed.json")) as f:
            g = json.load(f)
        _mixed_figure(g["results"], g["protocol"]["lams"])
        return
    if args.exp == "budget":
        exp_budget()
        return
    if args.exp == "tune":
        exp_tune()
        return
    if args.exp == "warmup":
        exp_warmup()
        return
    if args.exp == "mixed_heldout":
        exp_mixed_heldout()
        return
    if args.exp in ("ogd", "continual"):   # 2026-11: own JSON with realized
        _save(args.exp, results)            # violations; legacy file untouched
        print(f"done in {time.time() - t0:.1f}s")
        return
    path = os.path.join(OUT, "lora_psgd_results.json")
    with open(path, "a") as f:
        f.write(json.dumps({"exp": args.exp, "results": results}, indent=2))
        f.write("\n")
    print(f"done in {time.time() - t0:.1f}s -> {path}")


if __name__ == "__main__":
    main()
