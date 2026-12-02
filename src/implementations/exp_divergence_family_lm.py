#!/usr/bin/env python3
"""Which divergence should a Kronecker optimizer fit?  Small-LM benchmark.

Model, data, schedule and evaluation are exp_symmetry_lm.py's (word-level GPT on
tiny-shakespeare, d = 64, 2 layers, 1500 steps).  Here the optimizer of the BODY
matrices (qkv 192×64, proj 64×64, fc1 256×64, fc2 64×256) varies; vocabulary matrices
and vectors use AdamW (lr 1e-2 / 3e-3) in every arm.  Every Kronecker arm is
dense⊗dense (psgd.py's max_skew = inf), fits its preconditioner on the gradient,
preconditions the momentum (β = 0.95) and clips the joint update RMS at 1, as
KronWhiten does.

  adamw        AdamW on the body
  muon         Newton–Schulz polar of the momentum (the harness's body optimizer)
  psgd_kl      psgd.py Q0.5EQ1.5 update (default dQ): forward-KL / mode-whitening target
  psgd_li      psgd.py EQ update: Li's criterion tr(PC)+tr(P⁻¹) target
  kl_shampoo   KL-Shampoo's estimator of the forward-KL target: EMA of the coupled mode
               statistics S_a ← (1−β₂)S_a + β₂ G S_b⁻¹Gᵀ/n (and S_b), P = (S+κI)^{-1/2} by eigh
               every 10 steps
  psgd_tyler   psgd.py Q0.5EQ1.5 fed the per-sample-normalised gradient √N·G/‖P_aGP_b‖:
               the online fitter of the Tyler (angular-Gaussian) Kronecker M-estimator,
               GL⊗GL-equivariant and invariant to per-step gradient-norm changes; its free
               scale is fixed by an EMA of ‖Pg‖²/N
  psgd_student same with Student-t weight (N+ν)/(ν+‖Pg‖²), ν = 4
  psgd_gamma   Gamma-magnitude × angular-direction (Kotz-type) weight 2α/q̄ − (2α−N)/q, q = ‖Pg‖², with the
               Gamma shape α fitted online from EMAs of q and log q (α = N/2 ⇒ psgd_kl, α → 0 ⇒ Tyler)
  psgd_gvm     Tyler shape + von Mises–Fisher mean direction: the update is √N·EMA(Pg/‖Pg‖), so its
               length is the mean resultant length R̄ (direction consistency); the magnitude is left to the schedule

Modes:  sweep NAME [lr ...] | bench | plot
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

import exp_symmetry_lm as H  # noqa: E402  (model, data, schedule, val_loss, ns5)
import psgd as li  # noqa: E402
import psgd_upstream as lu  # noqa: E402
import psgd_kwns4_upstream as kw  # noqa: E402

# KWNS4's recommended fp32 settings (module docstring): (torch.float32, 32, 2**-126, 2**-24)
kw.PRECONDITIONER_DTYPE, kw.SUBSPACE_DIM, kw.MIN_NORMAL, kw.RELATIVE_DAMPING = torch.float32, 32, 2.0 ** -126, 2.0 ** -24

torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
LR_VOCAB, LR_REST = 1e-2, 3e-3
BETA = 0.95
CACHE = os.path.join(OUT, "divergence_family_lm_runs.json")


class KronArm:
    """Dense⊗dense Kronecker preconditioners for a list of matrices, one criterion per arm."""

    def __init__(self, params, kind: str, lr_precond: float, damping: float = 1e-9, beta2: float = 0.05,
                 kappa: float = 0.0, nu: float = 4.0, freq: int = 10, fit_on: str = "grad", warmup: int = 0, betaL: float = 0.9,
                 kappa_rel: float = 0.0, debias: bool = False, lr_p_warmup: int = 0, warmup_exp: int = 0, damp_sched: float = 0.0, share: str = "", gg_s: float = 1.0, c_couple: float = 1.0, mix_lambda: float = 0.0,
                 diag_struct: str = "mult", blend: str = "", impl: str = "sept2025", lr_p_end: float | None = None, clip: str = "joint"):
        self.params, self.kind = params, kind
        self.fit_on = fit_on          # "grad" (KronWhiten default) or "momentum" (whiten_grad=False)
        self.lr_p, self.damping, self.beta2, self.kappa, self.nu, self.freq = lr_precond, damping, beta2, kappa, nu, freq
        self.impl = impl              # "sept2025" = vendored psgd.py; "upstream" = psgd_torch master (2026-05)
        self.lr_p0, self.lr_p_end = lr_precond, lr_p_end   # lr_p_end: geometric anneal of lr_p over the run
        self.clip = clip              # "joint": RMS ≤ 1 over all body matrices; "normalize": RMS = 1 exactly; "tensor": KWNS4's per-tensor (2.0 avg, 10 elem)
        self.lr_p_warmup = lr_p_warmup  # ramp lr_p linearly from 0: Q stays near its isotropic init early (KL-Shampoo-like start)
        self.warmup_exp = warmup_exp  # exponential lr ramp 0.01 → 1 over warmup_exp steps (KL-Shampoo's measured update-RMS curve)
        self.damp_sched = damp_sched  # >0: damping δ_t = v(1−damp_sched)^t, v = KL-Shampoo's init scale, i.e. the ridge
                                      # v²(1−β₂)^{2t} I that KL-Shampoo's v·I-initialised EMA carries early in training
        self.share = share            # psgd_kl: "" | "type_both" (both factors per matrix type across layers) |
                                      # "type_both_scalar" (same + per-matrix scalar) | "input" (input-side factor by in-dim)
        self.gg_s = gg_s              # psgd_ggamma: power s of the generalised-Gamma magnitude law p(q) ∝ q^a e^{-β q^s}
        self.blend = blend            # psgd_kl: "lin:T" (λ 0→1 linearly over T steps) | "ridge:β" (λ = 1−(1−β)^t);
                                      # update (1−λ)·Muon(m)·rms(u)/rms(Muon(m)) + λ·u, PSGD fitting throughout
        self.mix_lambda = mix_lambda  # psgd_mix: criterion forward KL + λ·Li (both linear in C)
        self.diag_struct = diag_struct  # kl_diag: "mult" (a⊗b) | "multadd" (a⊗b + c⊕e) | "free" (SOAP-like) in KL-Shampoo's basis
        self.c_couple = c_couple      # coupled_caspr: decay c on R (Lemma 3.10)
        self.debias = debias          # kl_shampoo: β₂_t = max(β₂, 1/(t+1)) so the v·I init fades like 1/t, not (1−β₂)^t
        self.kappa_rel = kappa_rel    # kl_shampoo: extra ridge kappa_rel·tr(S)/d before the inverse root
        self.betaL = betaL            # psgd.py Lipschitz-bound smoothing (0.9 shipped)
        self.warmup = warmup          # linear lr warm-up (steps); 0 = off
        self.ms = [torch.zeros_like(p) for p in params]
        self.state = None
        self.count = 0
        self.scale_ema = [None for _ in params]
        self.qstats = [None for _ in params]      # psgd_gamma: EMAs of (q, log q)
        self.udir = [torch.zeros_like(p) for p in params] if kind == "psgd_gvm" else None
        self.nparam = sum(p.numel() for p in params)

    def _init(self, grads):
        s = max(float(torch.mean(g.abs() ** 4)) for g in grads)
        s = (s + self.damping ** 4) ** (-1 / 8)                 # psgd.py's on-the-fly init: P = s² I
        self.v0 = 1.0 / s
        if self.kind in ("shampoo", "caspr", "shampoo2", "caspr2", "coupled_caspr"):
            self.state = []
            for g in grads:
                m, n = g.shape
                v = s ** -1.0
                if self.kind == "coupled_caspr":                 # same v·I start as kl_shampoo; sums, not EMAs
                    self.state.append({"Sa": v * torch.eye(m), "Sb": v * torch.eye(n), "Pa": torch.eye(m), "Pb": torch.eye(n)})
                else:                                            # one-sided moments: E[GGᵀ] ≈ n·v², E[GᵀG] ≈ m·v² at init
                    self.state.append({"Sa": n * v * v * torch.eye(m), "Sb": m * v * v * torch.eye(n), "Pa": torch.eye(m), "Pb": torch.eye(n)})
            if self.clip == "joint":
                self.clip = "normalize"                          # −1/4 roots are not scale-calibrated: graft to RMS 1
            return
        if self.kind == "psgd_mix":
            self.state = []
            for g in grads:
                m, n = g.shape
                self.state.append({"Qa": torch.eye(m) * math.sqrt(s), "Qb": torch.eye(n) * math.sqrt(s),
                                   "La": 0.0, "Lb": 0.0, "ratio": None})
            return
        if self.kind == "kl_diag":
            self.state = []
            for g in grads:
                m, n = g.shape
                v = s ** -1.0
                self.state.append({"Sa": v * torch.eye(m), "Sb": v * torch.eye(n), "U": torch.eye(m), "V": torch.eye(n),
                                   "S": v * v * torch.ones(m, n), "d": v * v * torch.ones(m, n),
                                   "fit": [torch.zeros(m), torch.zeros(n), torch.full((m,), -4.0), torch.full((n,), -4.0)]})
            return
        if self.kind == "kl_shampoo":
            self.state = []
            for g in grads:
                m, n = g.shape
                v = s ** -1.0                                     # S_a = S_b = v I  ⇒  P = 1/v = s²
                self.state.append({"Sa": v * torch.eye(m), "Sb": v * torch.eye(n), "Pa": torch.eye(m) / math.sqrt(v),
                                   "Pb": torch.eye(n) / math.sqrt(v)})
        else:
            dQ = "EQ" if self.kind == "psgd_li" else "Q0.5EQ1.5"
            lib = li if self.impl == "sept2025" else lu
            self.state = [lib.init_kron(g, s, float("inf"), float("inf"), dQ) for g in grads]
            self.update = lib.update_precond_kron_whiten_eq if self.kind == "psgd_li" else lib.update_precond_kron_whiten_q0p5eq1p5
            if self.share:
                lib.balance_kron_precond = lambda Q: None        # balancing one matrix would rescale a factor others share
                shapes = [tuple(g.shape) for g in grads]
                for j in range(len(grads)):
                    for i in range(j):
                        same_type = (i % 4 == j % 4)             # body order per layer: qkv, proj, fc1, fc2
                        if self.share.startswith("type_both") and same_type:
                            for k in (0, 1):
                                self.state[j][0][0][k] = self.state[i][0][0][k]
                                self.state[j][0][1][k] = self.state[i][0][1][k]
                            break
                        if self.share == "input" and shapes[i][1] == shapes[j][1]:
                            self.state[j][0][0][1] = self.state[i][0][0][1]
                            self.state[j][0][1][1] = self.state[i][0][1][1]
                            break

    def _precond(self, i, x):
        if self.kind == "kl_shampoo":
            st = self.state[i]
            return st["Pa"] @ x @ st["Pb"]
        return li.precond_grad_kron(*self.state[i], x)

    def _step_mix(self, i, g, mbuf, damping):
        """Lie-group SGD on Q_a, Q_b (P = QᵀQ per factor) for the per-sample criterion
        KL:  tr(P_a² G P_b² Gᵀ) − 2n log|P_a| − 2m log|P_b|      (forward KL with K = P⁻²)
        Li:  tr(P_a G P_b Gᵀ) + tr(P_a⁻¹) tr(P_b⁻¹)               (Li's criterion, v integrated out)
        Step Q ← Q − μ/L · E Q with E = Q ∇_P Qᵀ (the relative gradient), L a running max of ‖E‖ as in psgd.py.
        The Li term is rescaled by s = ‖data term of KL‖/‖data term of Li‖ (EMA) so λ is dimensionless."""
        st = self.state[i]
        m, n = g.shape
        G = g + damping * torch.randn_like(g)
        Qa, Qb = st["Qa"], st["Qb"]
        Pa, Pb = Qa.T @ Qa, Qb.T @ Qb
        Pb2, Pa2 = Pb @ Pb, Pa @ Pa
        lam = self.mix_lambda
        # factor a
        Ma = G @ Pb2 @ G.T
        Ea_kl = Qa @ (Pa @ Ma + Ma @ Pa) @ Qa.T - 2 * n * torch.eye(m)
        if lam:
            Qai = torch.linalg.inv(Qa)
            trPbi = float(torch.linalg.matrix_norm(torch.linalg.inv(Qb)) ** 2)        # tr(P_b⁻¹) = ‖Q_b⁻¹‖_F²
            Ea_li = Qa @ (G @ Pb @ G.T) @ Qa.T - trPbi * (Qai.T @ Qai)
            r = float(Ea_kl.norm()) / max(float(Ea_li.norm()), 1e-30)
            st["ratio"] = r if st["ratio"] is None else 0.95 * st["ratio"] + 0.05 * r
            Ea = Ea_kl + lam * st["ratio"] * Ea_li
        else:
            Ea = Ea_kl
        Ea = (Ea + Ea.T) / 2
        ell = float(torch.linalg.matrix_norm(Ea, 2))
        st["La"] = max(self.betaL * st["La"] + (1 - self.betaL) * ell, ell)
        Qa = Qa - self.lr_p / max(st["La"], 1e-30) * Ea @ Qa
        Pa = Qa.T @ Qa
        Pa2 = Pa @ Pa
        # factor b
        Mb = G.T @ Pa2 @ G
        Eb_kl = Qb @ (Pb @ Mb + Mb @ Pb) @ Qb.T - 2 * m * torch.eye(n)
        if lam:
            Qbi = torch.linalg.inv(Qb)
            trPai = float(torch.linalg.matrix_norm(torch.linalg.inv(Qa)) ** 2)
            Eb_li = Qb @ (G.T @ Pa @ G) @ Qb.T - trPai * (Qbi.T @ Qbi)
            Eb = Eb_kl + lam * st["ratio"] * Eb_li
        else:
            Eb = Eb_kl
        Eb = (Eb + Eb.T) / 2
        ell = float(torch.linalg.matrix_norm(Eb, 2))
        st["Lb"] = max(self.betaL * st["Lb"] + (1 - self.betaL) * ell, ell)
        Qb = Qb - self.lr_p / max(st["Lb"], 1e-30) * Eb @ Qb
        if self.count % 100 == 0:                         # balance factor norms (the scale gauge)
            rho = math.sqrt(float(Qb.abs().max()) / max(float(Qa.abs().max()), 1e-30))
            Qa, Qb = Qa * rho, Qb / rho
        st["Qa"], st["Qb"] = Qa, Qb
        return (Qa.T @ Qa) @ mbuf @ (Qb.T @ Qb)

    def _step_diag(self, i, g, mbuf):
        """KL-Shampoo's coupled EMA supplies the Kronecker eigenbasis (U, V, refreshed every `freq` steps); an EMA of
        S = (UᵀGV)² (rate 2β₂, so its v²-start decays like KL-Shampoo's ridge) is fitted by Itakura–Saito with
        d = a⊗b | a⊗b + c⊕e | S, and the update is U[(UᵀMV) ⊙ d^{-1/2}]Vᵀ."""
        st = self.state[i]
        m, n = g.shape
        b2 = self.beta2
        st["Sa"] = (1 - b2) * st["Sa"] + b2 / n * g @ torch.linalg.solve(st["Sb"], g.T)
        st["Sb"] = (1 - b2) * st["Sb"] + b2 / m * g.T @ torch.linalg.solve(st["Sa"], g)
        refresh = self.count % self.freq == 1 or self.freq == 1
        if refresh:
            st["U"] = torch.linalg.eigh((st["Sa"] + st["Sa"].T) / 2)[1]
            st["V"] = torch.linalg.eigh((st["Sb"] + st["Sb"].T) / 2)[1]
        R = st["U"].T @ g @ st["V"]
        bS = min(1.0, 2 * b2)
        st["S"] = (1 - bS) * st["S"] + bS * R * R
        if refresh:
            S = st["S"]
            if self.diag_struct == "free":
                st["d"] = S.clone()
            else:
                la, lb, lc, le = [t.clone().requires_grad_() for t in st["fit"]]
                if self.count == 1:
                    with torch.no_grad():
                        la.copy_(torch.log(S.mean(1)) / 2)
                        lb.copy_(torch.log(S.mean(0)) / 2)
                sc = float(S.mean())
                params = [la, lb] if self.diag_struct == "mult" else [la, lb, lc, le]
                opt = torch.optim.LBFGS(params, lr=1.0, max_iter=25, line_search_fn="strong_wolfe")

                def dfun():
                    d = torch.exp(la[:, None] + lb[None, :])
                    if self.diag_struct == "multadd":
                        d = d + sc * (torch.exp(lc)[:, None] + torch.exp(le)[None, :])
                    return d

                def closure():
                    opt.zero_grad()
                    d = dfun()
                    v = (S / d + torch.log(d)).mean()
                    v.backward()
                    return v

                with torch.enable_grad():
                    opt.step(closure)
                st["fit"] = [t.detach() for t in (la, lb, lc, le)]
                st["d"] = dfun().detach()
        D = st["d"].clamp_min(1e-30) ** -0.5
        return st["U"] @ ((st["U"].T @ mbuf @ st["V"]) * D) @ st["V"].T

    @torch.no_grad()
    def step(self, lr):
        grads = [p.grad for p in self.params]
        if self.state is None:
            self._init(grads)
        beta = min(self.count / (1 + self.count), BETA)
        if self.lr_p_end is not None:
            self.lr_p = self.lr_p0 * (self.lr_p_end / self.lr_p0) ** min(1.0, self.count / H.STEPS)
        damping = self.damping
        if self.damp_sched:
            damping = max(self.damping, self.v0 * (1 - self.damp_sched) ** self.count)
        if self.lr_p_warmup:
            self.lr_p = self.lr_p0 * min(1.0, (self.count + 1) / self.lr_p_warmup)
        self.count += 1
        pre = []
        for i, (p, g, mbuf) in enumerate(zip(self.params, grads, self.ms)):
            mbuf.mul_(beta).add_(g, alpha=1 - beta)
            if self.fit_on == "momentum":
                g = mbuf
            m_, n_ = g.shape
            N = g.numel()
            if self.kind in ("shampoo", "caspr", "shampoo2", "caspr2", "coupled_caspr"):
                st = self.state[i]
                b2 = self.beta2
                if self.kind == "coupled_caspr":                 # L ← L + G R⁻¹Gᵀ/n,  R ← cR + Gᵀ L⁻¹ G/m
                    st["Sa"] = st["Sa"] + g @ torch.linalg.solve(st["Sb"], g.T) / n_
                    st["Sb"] = self.c_couple * st["Sb"] + g.T @ torch.linalg.solve(st["Sa"], g) / m_
                    pw = -0.5
                else:
                    if self.debias:
                        b2 = max(b2, 1.0 / (self.count + 1))
                    st["Sa"] = (1 - b2) * st["Sa"] + b2 * g @ g.T
                    st["Sb"] = (1 - b2) * st["Sb"] + b2 * g.T @ g
                    pw = -0.5 if self.kind in ("shampoo2", "caspr2") else -0.25   # Shampoo²/CASPR²: doubled exponent
                if self.count % self.freq == 1 or self.freq == 1:
                    for k, d in (("Pa", m_), ("Pb", n_)):
                        S = st["S" + k[1]]
                        w, q = torch.linalg.eigh((S + S.T) / 2 + max(1e-12, self.kappa_rel) * float(torch.trace(S)) / d * torch.eye(d))
                        st[k] = (q * w.clamp_min(1e-30) ** pw) @ q.T
                if self.kind in ("caspr", "caspr2"):             # (A ⊕ B)² vec M = A²M + 2AMB + MB²
                    J = st["Pa"] @ mbuf + mbuf @ st["Pb"]
                    u = st["Pa"] @ J + J @ st["Pb"]
                else:
                    u = st["Pa"] @ mbuf @ st["Pb"]
            elif self.kind == "psgd_mix":
                u = self._step_mix(i, g, mbuf, damping)
            elif self.kind == "kl_diag":
                u = self._step_diag(i, g, mbuf)
            elif self.kind == "kl_shampoo":
                st = self.state[i]
                b2 = max(self.beta2, 1.0 / (self.count + 1)) if self.debias else self.beta2   # debias: running mean until 1/β₂ steps
                st["Sa"] = (1 - b2) * st["Sa"] + b2 / n_ * g @ torch.linalg.solve(st["Sb"], g.T)
                st["Sb"] = (1 - b2) * st["Sb"] + b2 / m_ * g.T @ torch.linalg.solve(st["Sa"], g)
                if self.count % self.freq == 1 or self.freq == 1:
                    for k, d in (("Pa", m_), ("Pb", n_)):
                        S = st["S" + k[1]]
                        w, q = torch.linalg.eigh((S + S.T) / 2 + (self.kappa + self.kappa_rel * float(torch.trace(S)) / d) * torch.eye(d))
                        st[k] = (q * w.clamp_min(1e-30) ** -0.5) @ q.T
                u = self._precond(i, mbuf)
            elif self.kind in ("psgd_tyler", "psgd_student", "psgd_gamma", "psgd_ggamma", "psgd_gvm"):
                pg = self._precond(i, g)
                r2 = float((pg * pg).sum())
                if self.kind in ("psgd_tyler", "psgd_gvm"):
                    w = N / max(r2, 1e-30)
                elif self.kind == "psgd_ggamma":                 # q^s ~ Gamma(α', β): w = (N − 2sα')/q + 2βs q^{s−1}
                    q = max(r2, 1e-30)
                    xs = q ** self.gg_s
                    st = self.qstats[i]
                    st = [xs, math.log(xs)] if st is None else [0.95 * st[0] + 0.05 * xs, 0.95 * st[1] + 0.05 * math.log(xs)]
                    self.qstats[i] = st
                    sh = max(math.log(st[0]) - st[1], 1e-12)
                    a = (3 - sh + math.sqrt((sh - 3) ** 2 + 24 * sh)) / (12 * sh)
                    qbar = st[0] ** (1 / self.gg_s)
                    beta_ = a / st[0]
                    w = (max((N - 2 * self.gg_s * a) / q + 2 * beta_ * self.gg_s * q ** (self.gg_s - 1), 0.0) * qbar / N
                         if self.count > 20 else 1.0)
                elif self.kind == "psgd_gamma":
                    q = max(r2, 1e-30)
                    st = self.qstats[i]
                    st = [q, math.log(q)] if st is None else [0.95 * st[0] + 0.05 * q, 0.95 * st[1] + 0.05 * math.log(q)]
                    self.qstats[i] = st
                    sh = max(math.log(st[0]) - st[1], 1e-12)
                    a = (3 - sh + math.sqrt((sh - 3) ** 2 + 24 * sh)) / (12 * sh)   # Minka's Gamma-shape MLE
                    w = max(2 * a / st[0] - (2 * a - N) / q, 0.0) * st[0] / N if self.count > 20 else 1.0
                else:
                    w = (N + self.nu) / (self.nu + r2)
                self.update(*self.state[i], g * math.sqrt(w), lr=self.lr_p, betaL=self.betaL, damping=damping)
                if self.kind == "psgd_gvm":
                    z = self._precond(i, g)
                    self.udir[i].mul_(BETA).add_(z * math.sqrt(N) / max(float(z.norm()), 1e-30), alpha=1 - BETA)
                    u = self.udir[i]                # Pg is the whitened gradient and already the PSGD step
                elif self.kind == "psgd_tyler":                     # the Tyler scale is a free gauge: pin E‖Pg‖² = N
                    pg = self._precond(i, g)
                    r = float((pg * pg).sum()) / N
                    self.scale_ema[i] = r if self.scale_ema[i] is None else 0.95 * self.scale_ema[i] + 0.05 * r
                    u = self._precond(i, mbuf) / math.sqrt(self.scale_ema[i])
                else:
                    u = self._precond(i, mbuf)
            else:
                self.update(*self.state[i], g, lr=self.lr_p, betaL=self.betaL, damping=damping)
                u = self._precond(i, mbuf)
                if self.blend:
                    kind_, par = self.blend.split(":")
                    t = self.count - 1
                    lam = min(1.0, t / float(par)) if kind_ == "lin" else 1.0 - (1.0 - float(par)) ** t
                    if lam < 1.0:
                        mu = H.ns5(mbuf)
                        mu = mu * (float(u.pow(2).mean().sqrt()) / max(float(mu.pow(2).mean().sqrt()), 1e-30))
                        u = (1.0 - lam) * mu + lam * u
                if self.share == "type_both_scalar":            # per-matrix scale s_ℓ = E‖Pg‖²/N on a shared K
                    pg = self._precond(i, g)
                    r = float((pg * pg).sum()) / N
                    self.scale_ema[i] = r if self.scale_ema[i] is None else 0.95 * self.scale_ema[i] + 0.05 * r
                    u = u / math.sqrt(self.scale_ema[i])
            pre.append(u)
        if self.clip == "graft":                          # per-matrix RMS = 1 (layer-wise grafting, as Shampoo/CASPR use)
            pre = [u / max(float(u.pow(2).mean().sqrt()), 1e-30) for u in pre]
            amp = 1.0
        elif self.clip == "tensor":
            pre = [(u * min(1.0, 2.0 / max(float(u.pow(2).mean().sqrt()), 1e-30))).clamp(-10.0, 10.0) for u in pre]
            amp = 0.0
        else:
            amp = math.sqrt(sum(float((u * u).sum()) for u in pre) / self.nparam)
        lr_eff = lr / max(amp, 1e-30) if self.clip == "normalize" else lr * min(1.0, 1.0 / max(amp, 1e-30))
        if self.warmup:
            lr_eff *= min(1.0, self.count / self.warmup)
        if self.warmup_exp:
            lr_eff *= min(1.0, 0.01 * 100.0 ** (self.count / self.warmup_exp))
        for p, u in zip(self.params, pre):
            p.sub_(lr_eff * u)


def run(arm: str, lr: float, seed: int, hyper: dict | None = None, steps: int | None = None):
    hyper = hyper or {}
    steps = steps or H.STEPS
    model = H.make_model(1234 + seed)
    vocab, body, rest = model.groups()
    adam = torch.optim.AdamW([{"params": vocab, "lr": LR_VOCAB}, {"params": rest, "lr": LR_REST}],
                             betas=(0.9, 0.95), weight_decay=0.0)
    base = [LR_VOCAB, LR_REST]
    g = torch.Generator().manual_seed(seed)
    if arm == "adamw":
        bopt = torch.optim.AdamW(body, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    elif arm == "muon":
        bufs = [torch.zeros_like(p) for p in body]
    elif arm == "kwns4":                                   # psgd_torch's standalone KWNS4, stock except dense⊗dense
        kh = {"momentum": 0.9, "lr_p0": 0.5, "lr_p_end": 0.1, "anneal": 300, "init_scale": 1.0, **hyper}
        bopt = kw.KWNS4(body, lr=lr, preconditioner_max_skew=float("inf"), momentum=kh["momentum"],
                        lr_preconditioner=kh["lr_p0"], preconditioner_init_scale=kh["init_scale"])
    else:
        bopt = KronArm(body, arm, **hyper)
    curve = []
    for t in range(steps):
        x, y = H.get_batch("train", g)
        loss = model(x, y)
        adam.zero_grad(set_to_none=True)
        for p in body:
            p.grad = None
        loss.backward()
        sc = H.sched(t)
        for grp, b in zip(adam.param_groups, base):
            grp["lr"] = b * sc
        adam.step()
        with torch.no_grad():
            if arm == "adamw":
                for grp in bopt.param_groups:
                    grp["lr"] = lr * sc
                bopt.step()
            elif arm == "kwns4":
                for grp in bopt.param_groups:
                    grp["lr"] = lr * sc
                    grp["lr_preconditioner"] = max(kh["lr_p_end"], kh["lr_p0"] * (kh["lr_p_end"] / kh["lr_p0"]) ** (t / kh["anneal"]))
                bopt.step()
            elif arm == "muon":
                for p, buf in zip(body, bufs):
                    buf.mul_(BETA).add_(p.grad, alpha=1 - BETA)
                    p.sub_(lr * sc * H.ns5(buf))
            else:
                bopt.step(lr * sc)
        if t % H.EVAL_EVERY == 0 or t == steps - 1:
            v = H.val_loss(model)
            curve.append((t, v))
            if not np.isfinite(v):
                return curve + [(steps - 1, float("inf"))]
    return curve


# ---------------------------------------------------------------- cache, sweep, bench
DEFAULT_HYPER = {"psgd_kl": {"lr_precond": 0.1}, "psgd_li": {"lr_precond": 0.1}, "psgd_tyler": {"lr_precond": 0.1},
                 "psgd_student": {"lr_precond": 0.1}, "psgd_gamma": {"lr_precond": 0.3, "fit_on": "momentum"},
                 "psgd_gvm": {"lr_precond": 0.3}, "kwns4": {}, "psgd_ggamma": {"lr_precond": 0.3, "fit_on": "momentum"},
                 "shampoo": {"lr_precond": 0.0, "beta2": 0.01, "fit_on": "momentum"}, "caspr": {"lr_precond": 0.0, "beta2": 0.01, "fit_on": "momentum"},
                 "shampoo2": {"lr_precond": 0.0, "beta2": 0.01, "fit_on": "momentum"}, "caspr2": {"lr_precond": 0.0, "beta2": 0.01, "fit_on": "momentum"},
                 "coupled_caspr": {"lr_precond": 0.0, "fit_on": "momentum"},
                 "psgd_mix": {"lr_precond": 0.3, "fit_on": "momentum"}, "kl_diag": {"lr_precond": 0.0, "beta2": 0.01, "fit_on": "momentum"}, "kl_shampoo": {"lr_precond": 0.0, "beta2": 0.05, "kappa": 1e-12}}


def key(arm, lr, seed, hyper):
    return f"{arm}|{lr:g}|{seed}|{json.dumps(hyper, sort_keys=True)}"


def load():
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def run_cached(arm, lr, seed, hyper=None):
    hyper = DEFAULT_HYPER.get(arm, {}) if hyper is None else hyper
    k = key(arm, lr, seed, hyper)
    cache = load()
    if k in cache:
        return cache[k]["curve"]
    t0 = time.time()
    curve = run(arm, lr, seed, hyper)
    cache = load()                                       # re-read: several workers share the file
    cache[k] = {"arm": arm, "lr": lr, "seed": seed, "hyper": hyper, "curve": curve}
    tmp = CACHE + f".tmp{os.getpid()}"
    json.dump(cache, open(tmp, "w"))
    os.replace(tmp, CACHE)
    print(f"{arm:12s} lr={lr:g} seed={seed} hyper={hyper}: final {curve[-1][1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return curve


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "time":
        t0 = time.time()
        c = run(sys.argv[2], float(sys.argv[3]), 0, DEFAULT_HYPER.get(sys.argv[2], {}), steps=60)
        print(sys.argv[2], f"{(time.time() - t0) / 60:.3f}s/step", c[-1])
    elif mode == "sweep":
        # sweep ARM lr1 lr2 ... [--hyper JSON] [--seed S]
        arm = sys.argv[2]
        args = sys.argv[3:]
        hyper, seed = None, 0
        if "--hyper" in args:
            i = args.index("--hyper")
            hyper = json.loads(args[i + 1])
            args = args[:i] + args[i + 2:]
        if "--seed" in args:
            i = args.index("--seed")
            seed = int(args[i + 1])
            args = args[:i] + args[i + 2:]
        for lr in args:
            run_cached(arm, float(lr), seed, hyper)


# ---------------------------------------------------------------- benchmark selection and figure
# Selected configuration per arm (seed-0 sweeps; every lr optimum is interior, see the results note).
# label -> (arm, lr, hyper); every entry has 3 seeds in the cache. kl_shampoo, muon and psgd_kl_ridge are at
# their 3-seed-best lr; the rest at their seed-0-swept lr (see docs/divergence_family_results.md §5)
BENCH = {
    "adamw": ("adamw", 3e-3, {}),
    "muon": ("muon", 0.03, {}),
    "psgd_kl": ("psgd_kl", 3e-3, {"lr_precond": 0.3, "fit_on": "momentum"}),
    "psgd_kl_ridge": ("psgd_kl", 4e-3, {"lr_precond": 0.3, "lr_p_end": 0.03, "fit_on": "momentum", "damp_sched": 0.01}),
    "psgd_li": ("psgd_li", 3e-3, {"lr_precond": 0.1}),
    "psgd_tyler": ("psgd_tyler", 3e-3, {"lr_precond": 0.3, "fit_on": "momentum"}),
    "psgd_gamma": ("psgd_gamma", 3e-3, {"lr_precond": 0.3, "fit_on": "momentum"}),
    "psgd_gvm": ("psgd_gvm", 3e-3, {"lr_precond": 0.3}),
    "kwns4": ("kwns4", 3e-3, {}),
    "kl_shampoo": ("kl_shampoo", 6e-3, {"lr_precond": 0.0, "beta2": 0.01, "kappa": 1e-12, "fit_on": "momentum"}),
    "kl_shampoo_debias": ("kl_shampoo", 3e-3, {"lr_precond": 0.0, "beta2": 0.01, "kappa": 1e-12, "fit_on": "momentum", "debias": True}),
}
BLABEL = {"adamw": "AdamW", "muon": "Muon (Newton–Schulz polar)",
          "psgd_kl": "psgd.py Q0.5EQ1.5: forward KL", "psgd_kl_ridge": "psgd.py forward KL + decaying ridge + lr_p anneal",
          "psgd_li": "psgd.py EQ: Li's criterion", "psgd_tyler": "psgd.py Tyler (angular Gaussian)",
          "psgd_gamma": "psgd.py Gamma magnitude × angular", "psgd_gvm": "psgd.py Tyler + von Mises–Fisher direction",
          "kwns4": "psgd_torch KWNS4 (stock, 2026-05)",
          "kl_shampoo": "KL-Shampoo EMA (β₂ .01, v·I start)", "kl_shampoo_debias": "KL-Shampoo EMA, debiased start"}


def plot():
    import exp_divergence_family_core as core
    cache = load()
    plt = core.style()
    cols = {"psgd_kl": core.C_PSGD, "psgd_kl_ridge": "#a14a4a", "psgd_li": core.C_HYB, "psgd_tyler": "#5a2525",
            "psgd_gamma": "#c48a8a", "psgd_gvm": "#d8b0a8", "kwns4": "#8c8478",
            "kl_shampoo": core.C_MUON, "kl_shampoo_debias": "#8a9099", "muon": core.C_RMNP, "adamw": core.C_ADAM}
    ls = {"kl_shampoo_debias": "--", "psgd_kl_ridge": "--", "psgd_gvm": ":", "kwns4": "-."}
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    finals = {}
    for lab, (arm, lr, hyper) in BENCH.items():
        runs = [cache[key(arm, lr, s, hyper)]["curve"] for s in (0, 1, 2) if key(arm, lr, s, hyper) in cache]
        if not runs:
            continue
        cs = np.array([[v for _, v in c] for c in runs])
        ts = [t for t, _ in runs[0]]
        mean, sd = cs.mean(0), (cs.std(0, ddof=1) if len(runs) > 1 else np.zeros(cs.shape[1]))
        finals[lab] = (float(mean[-1]), float(sd[-1]), len(runs), [float(c[-1]) for c in cs])
        ax.plot(ts, mean, color=cols[lab], lw=2.0, ls=ls.get(lab, "-"), label=f"{BLABEL[lab]}  {mean[-1]:.3f}±{sd[-1]:.3f}")
        if lab in ("psgd_kl", "kl_shampoo", "muon"):
            ax.fill_between(ts, mean - sd, mean + sd, color=cols[lab], alpha=0.13, lw=0)
    ax.set_ylim(5.15, 5.6)
    ax.set_xlim(250, 1520)
    ax.set_xlabel("step")
    ax.set_ylabel("val loss")
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("Body-matrix optimizer varies (dense⊗dense Kron; vocab + vectors: AdamW); 3 seeds, mean ± sd", fontsize=10)
    fig.tight_layout()
    out = os.path.join(OUT, "divergence_family_lm.png")
    fig.savefig(out, bbox_inches="tight")
    for k, (m, s, n, f) in sorted(finals.items(), key=lambda kv: kv[1][0]):
        print(f"{k:18s} {m:.4f} ± {s:.4f} (n={n}) {[round(x, 4) for x in f]}")
    print("saved", out)
    return finals


if __name__ == "__main__" and sys.argv[1] == "plot":
    plot()
