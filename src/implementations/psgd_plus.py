"""Li's Kronecker whitening PSGD with the dials this series established.

Everything here is psgd.py's shipped machinery (the Kronecker contraction
expressions of ``init_kron``, ``precond_grad_kron``, ``norm_lower_bound_spd``,
``procrustes_step``, ``balance_kron_precond``, the momentum warm-up and joint
RMS clip of ``KronWhiten.step``) plus five options, each the executable form of a
result in the posts:

``factor_types``   per dimension ``"scalar" | "diag" | "dense"`` instead of the
                   size/skew rule.  ``"scalar"`` holds the factor at a multiple of
                   the identity (its residual is replaced by its mean), which fits
                   the ONE-SIDED families online: with a scalar vocabulary factor
                   and a dense hidden factor the fixed point is
                   Pgᵀ Pg = v I, ‖Pg‖_F² = v d, the online version of the corner
                   √v (MᵀM)^{-1/2} (Muon on the tall block; symmetry post §5).
``diag_ridge``     ridge ρ on diagonal factors: fixed point q_i⁴ (‖(M P_R)_i‖² + ρ) = d,
                   the RMNP post's ridged diagonal corner fitted online.
``target``         the criterion's second slot (subspace-targeted post).  Soft:
                   ``("soft", S_L, S_R)`` with S = A^{1/2}; the fitter sees
                   S_L G S_R and the update is mapped back through S_L, S_R.
                   Hard: ``("hard", U_f, V_f)`` orthonormal free bases; the fitter
                   sees U_fᵀ G V_f and the update is U_f Δ V_fᵀ.  Momentum and
                   preconditioner state live in target coordinates.
``centered_axis``  quotient fitting for LM heads and routers (symmetry post §4):
                   the signal is centred along the axis before the fit and the
                   update is projected after.
``klt``            ``(gamma, rank)``: the KLT-QUAD report's rank-gated correction
                   D = R + γ Π_r(A_Q(R) − R) on dense factors, QUAD chart only.

This file is a study implementation for the posts, not a fork of psgd.py.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Sequence

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import opt_einsum  # noqa: E402  (psgd.py depends on it)
import psgd as li  # noqa: E402


# ---------------------------------------------------------------- state construction
def init_kron_plus(t: torch.Tensor, scale: float, factor_types: Sequence[str]):
    """psgd.py's ``init_kron`` with an explicit per-dimension factor type.

    ``"scalar"`` and ``"diag"`` share the diagonal storage and contraction
    expressions; the scalar factor is kept equal across entries by the update.
    Returns ``[[Q, L], (exprP, exprGs)]`` exactly as ``init_kron`` does for the
    non-QUAD4P geometries."""
    shape = t.shape
    assert len(shape) >= 1 and len(factor_types) == len(shape)
    n = len(shape)
    scale_i = scale ** (1 / n)
    Q, L = [], []
    exprGs = []
    piece1P, piece2P, piece3P, piece4P = [], [], "", ""
    for i, (size, ft) in enumerate(zip(shape, factor_types)):
        L.append(li.lift2single(torch.zeros([], dtype=t.real.dtype, device=t.device)))
        if ft in ("scalar", "diag"):
            Q.append(scale_i * torch.ones(size, dtype=t.dtype, device=t.device))
            piece1P.append(opt_einsum.get_symbol(i + 26))
            piece2P.append(opt_einsum.get_symbol(i + 26))
            piece3P = piece3P + opt_einsum.get_symbol(i + 26)
            piece4P = piece4P + opt_einsum.get_symbol(i + 26)
            piece1 = "".join([opt_einsum.get_symbol(i + 26) if j == i else opt_einsum.get_symbol(j) for j in range(n)])
            exprGs.append(opt_einsum.contract_expression(piece1 + "," + piece1 + "->" + opt_einsum.get_symbol(i + 26), t.shape, t.shape))
        elif ft in ("dense", "tri", "scan"):
            # "tri": upper-triangular group; "scan": diagonal + last column (Li 2018, scaling-and-normalization,
            # for an input augmented with 1).  Both are stored as full matrices with the zero pattern kept.
            Q.append(scale_i * torch.eye(size, dtype=t.dtype, device=t.device))
            a, b, c = opt_einsum.get_symbol(i), opt_einsum.get_symbol(i + 26), opt_einsum.get_symbol(i + 805)
            piece1P.append(a + b)
            piece2P.append(a + c)
            piece3P = piece3P + c
            piece4P = piece4P + b
            piece1 = "".join([opt_einsum.get_symbol(i + 26) if j == i else opt_einsum.get_symbol(j) for j in range(n)])
            piece2 = "".join([opt_einsum.get_symbol(i + 805) if j == i else opt_einsum.get_symbol(j) for j in range(n)])
            exprGs.append(opt_einsum.contract_expression(piece1 + "," + piece2 + "->" + opt_einsum.get_symbol(i + 26) + opt_einsum.get_symbol(i + 805), t.shape, t.shape))
        else:
            raise ValueError(f"unknown factor type {ft!r}")
    subscripts = ",".join(piece1P) + "," + ",".join(piece2P) + "," + piece3P + "->" + piece4P
    exprP = opt_einsum.contract_expression(subscripts, *[q.shape for q in Q], *[q.shape for q in Q], t.shape)
    return [[Q, L], (exprP, tuple(exprGs))]


def default_factor_types(shape: Sequence[int], max_size: float = float("inf"), max_skew: float = 4.0) -> list[str]:
    """psgd.py's default rule: diagonal when size > max_size or size² > max_skew · numel."""
    numel = math.prod(shape)
    return ["diag" if (s <= 1 or s > max_size or s * s > max_skew * numel) else "dense" for s in shape]


# ---------------------------------------------------------------- KLT correction (QUAD chart)
def klt_amplify(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """A_Q(R): multiply R's entries in the eigenbasis of the SPD factor q by
    a(q_a/q_b) = (ρ² + 2ρ + 2 + 2/ρ + 1/ρ²)/8 (KLT post, K3)."""
    w, U = torch.linalg.eigh(0.5 * (q + q.H))
    rho = w[:, None] / w[None, :]
    amp = (rho ** 2 + 2 * rho + 2 + 2 / rho + 1 / rho ** 2) / 8
    rb = U.H @ r @ U
    e = U @ (amp * rb) @ U.H
    return 0.5 * (e + e.H)


def top_rank(m: torch.Tensor, rank: int) -> torch.Tensor:
    m = 0.5 * (m + m.H)
    if rank >= m.shape[0]:
        return m
    w, U = torch.linalg.eigh(m)
    idx = torch.argsort(w.abs(), descending=True)[:rank]
    return (U[:, idx] * w[idx]) @ U[:, idx].H


# ---------------------------------------------------------------- updates
@torch.no_grad()
def update_q0p5eq1p5_plus(QL, exprs, G, lr=0.1, betaL=0.9, damping=1e-9, factor_types=None, diag_ridge=0.0):
    """psgd.py's ``update_precond_kron_whiten_q0p5eq1p5`` with the scalar-factor and
    diagonal-ridge options.  With ``factor_types`` all ``"diag"``/``"dense"`` and
    ``diag_ridge = 0`` it is Li's update, operation for operation."""
    Q, L = QL
    exprP, exprGs = exprs
    total = G.numel()
    Pg = exprP(*[q.conj() for q in Q], *Q, G + damping * torch.randn_like(G))
    for i, q in enumerate(Q):
        term1 = exprGs[i](Pg, Pg.conj())
        if q.dim() < 2:
            if factor_types is not None and factor_types[i] == "scalar":
                term1 = torch.full_like(term1, torch.real(term1).mean())
            if diag_ridge:
                term1 = term1 + diag_ridge * q ** 4
            term2 = total / q.numel()
            ell = torch.max(torch.real(term1)) + term2
            L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
            q.mul_(1 - lr / L[i] * (term1 - term2))
        else:
            term2 = total / q.shape[0]
            ell = li.norm_lower_bound_spd(term1) + term2
            L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
            ft = factor_types[i] if factor_types is not None else "dense"
            if ft in ("tri", "scan"):
                # Li (2018): relative-gradient step on a sparse matrix Lie group, Q <- (I - mu Pi(E)) Q with Pi the
                # projection onto the group's Lie algebra.  Same fixed point as dense (E = 0) whenever the group can
                # reach it; tri reaches every SPD P = Q^T Q (Cholesky).  No Procrustes step: Q is not symmetric.
                E = term1 - term2 * torch.eye(q.shape[0], dtype=q.dtype, device=q.device)
                q.sub_(lr / L[i] * (group_project(E, ft) @ q))
            else:
                q.sub_(lr / L[i] * (term1 @ q - term2 * q))
                li.procrustes_step(q)
    if torch.rand([]) < 0.01:
        li.balance_kron_precond(Q)


def group_project(E, ft):
    """Projection onto the Lie algebra of Li's (2018) sparse groups."""
    if ft == "tri":
        return torch.triu(E)
    if ft == "scan":   # diagonal plus last column
        out = torch.diag_embed(torch.diagonal(E))
        out[:, -1] = E[:, -1]
        return out
    return E


@torch.no_grad()
def update_quad_plus(QL, exprs, G, lr=0.1, betaL=0.9, damping=1e-9, factor_types=None, diag_ridge=0.0, klt=None):
    """psgd.py's ``update_precond_kron_whiten_quad`` with the scalar-factor and
    diagonal-ridge options and, on dense factors, the KLT-QUAD report's rank-gated
    correction D = R + γ Π_r(A_Q(R) − R) in place of the residual R = T − b I.
    With ``klt = None`` it is Li's QUAD update, operation for operation."""
    Q, L = QL
    exprP, exprGs = exprs
    total = G.numel()
    Pg = exprP(*[q.conj() for q in Q], *Q, G + damping * torch.randn_like(G))
    for i, q in enumerate(Q):
        term1 = exprGs[i](Pg, Pg.conj())
        if q.dim() < 2:
            if factor_types is not None and factor_types[i] == "scalar":
                term1 = torch.full_like(term1, torch.real(term1).mean())
            if diag_ridge:
                term1 = term1 + diag_ridge * q ** 4
            term2 = total / q.numel()
            ell = torch.max(torch.real(term1)) + term2
            L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
            gain = 1 - lr / 2 / L[i] * (term1 - term2)
            q.mul_(gain * gain)
        else:
            term2 = total / q.shape[0]
            ell = li.norm_lower_bound_spd(term1) + term2
            eye = torch.eye(q.shape[0], dtype=q.dtype, device=q.device)
            R = term1 - term2 * eye
            if klt is not None and klt[0] > 0:
                gamma, rank = klt
                D = R + gamma * top_rank(klt_amplify(q, R) - R, rank)
                ell = torch.maximum(ell, torch.linalg.matrix_norm(D, ord=2) + term2)
            else:
                D = R
            L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
            p = q - lr / 2 / L[i] * (D @ q)
            p = p - lr / 2 / L[i] * (p @ D)
            q.data = (p + p.H) / 2
    if torch.rand([]) < 0.01:
        li.balance_kron_precond(Q)


# ---------------------------------------------------------------- per-parameter options
@dataclass
class PlusOptions:
    factor_types: Sequence[str] | None = None       # per dimension of the (transformed) gradient
    diag_ridge: float = 0.0
    target: tuple | None = None                     # ("soft", S_L, S_R) or ("hard", U_f, V_f)
    centered_axis: int | None = None
    klt: tuple | None = None                        # (gamma, rank), QUAD only
    extra: dict = field(default_factory=dict)


class KronWhitenPlus:
    """``psgd.KronWhiten`` with per-parameter ``PlusOptions``.  Same hyper-parameter
    names and the same step (momentum warm-up, whiten gradient or momentum, joint
    RMS clip), with the target transform applied before the fitter and inverted
    after it, the clip taken in parameter coordinates, and the centring projector
    applied to the signal and to the update."""

    def __init__(self, params, options: dict | None = None, *, preconditioner_init_scale=1.0,
                 preconditioner_max_size=float("inf"), preconditioner_max_skew=4.0,
                 lr_params=1e-3, lr_preconditioner=0.1, betaL=0.9, damping=1e-9, momentum=0.0,
                 grad_clip_max_amp=float("inf"), whiten_grad=True, dQ="Q0.5EQ1.5"):
        params = [params] if isinstance(params, torch.Tensor) else list(params)
        self._params = [p for p in params if p.requires_grad]
        self._opts = [(options or {}).get(id(p), PlusOptions()) for p in self._params]
        self.lr_params, self.lr_preconditioner, self.betaL, self.damping = lr_params, lr_preconditioner, betaL, damping
        self.momentum = momentum if 0 < momentum < 1 else 0.0
        self.grad_clip_max_amp = grad_clip_max_amp
        self._whiten_grad = whiten_grad
        if not whiten_grad:
            assert self.momentum > 0, "cannot whiten momentum with momentum = 0"
        assert dQ in ("Q0.5EQ1.5", "QUAD"), "psgd_plus implements the Q0.5EQ1.5 and QUAD charts"
        self._dQ = dQ
        self._num_params = sum(p.numel() for p in self._params)
        self._states = []
        for p, o in zip(self._params, self._opts):
            shape = self._transformed_shape(p, o)
            ft = list(o.factor_types) if o.factor_types is not None else default_factor_types(shape, preconditioner_max_size, preconditioner_max_skew)
            assert len(ft) == len(shape)
            o.factor_types = ft
            self._states.append(init_kron_plus(torch.zeros(shape, dtype=p.dtype, device=p.device), preconditioner_init_scale, ft))
        self._ms, self._counter_m = None, 0

    # -- target transforms
    @staticmethod
    def _transformed_shape(p, o):
        if o.target is None:
            return tuple(p.shape)
        kind, A, B = o.target
        if kind == "soft":
            return tuple(p.shape)
        if kind == "hard":
            return (A.shape[1], B.shape[1])
        raise ValueError(kind)

    @staticmethod
    def _forward(g, o):
        if o.target is not None:
            kind, A, B = o.target
            g = A @ g @ B if kind == "soft" else A.T @ g @ B
        if o.centered_axis is not None:
            g = g - g.mean(dim=o.centered_axis, keepdim=True)
        return g

    @staticmethod
    def _backward(u, o):
        if o.centered_axis is not None:
            u = u - u.mean(dim=o.centered_axis, keepdim=True)
        if o.target is not None:
            kind, A, B = o.target
            u = A @ u @ B if kind == "soft" else A @ u @ B.T
        return u

    def factor_summary(self):
        return [{"shape": tuple(s[0][0][i].shape) for i in range(len(s[0][0]))} for s in self._states]

    @torch.no_grad()
    def step(self, closure):
        with torch.enable_grad():
            ret = closure()
            loss = ret if isinstance(ret, torch.Tensor) else ret[0]
            grads = [g.squeeze() for g in torch.autograd.grad(loss, self._params)]
        sigs = [self._forward(g, o) for g, o in zip(grads, self._opts)]
        if self.momentum > 0:
            beta = min(self._counter_m / (1 + self._counter_m), self.momentum)
            self._counter_m += 1
            if self._ms is None:
                self._ms = [torch.zeros_like(s) for s in sigs]
            for m, s in zip(self._ms, sigs):
                m.mul_(beta).add_(s, alpha=1 - beta)
        else:
            self._ms, self._counter_m = None, 0
        fit_on = sigs if self._whiten_grad else self._ms
        for (QL, exprs), o, s in zip(self._states, self._opts, fit_on):
            if self._dQ == "QUAD":
                update_quad_plus(QL, exprs, s, lr=self.lr_preconditioner, betaL=self.betaL, damping=self.damping,
                                 factor_types=o.factor_types, diag_ridge=o.diag_ridge, klt=o.klt)
            else:
                update_q0p5eq1p5_plus(QL, exprs, s, lr=self.lr_preconditioner, betaL=self.betaL, damping=self.damping,
                                      factor_types=o.factor_types, diag_ridge=o.diag_ridge)
        apply_to = self._ms if self.momentum > 0 else sigs
        pre = [li.precond_grad_kron(QL, exprs, s) for (QL, exprs), s in zip(self._states, apply_to)]
        ups = [self._backward(u, o).reshape(p.shape) for u, o, p in zip(pre, self._opts, self._params)]
        amp = torch.sqrt(sum(torch.sum(u * u.conj()).real for u in ups) / self._num_params)
        lr = self.lr_params * (1.0 if amp <= self.grad_clip_max_amp else self.grad_clip_max_amp / amp)
        for p, u in zip(self._params, ups):
            p.sub_(lr * u)
        return ret


# ---------------------------------------------------------------- target constructors
def soft_svd_target(W_ref: torch.Tensor, k: int, eps_l: float, eps_r: float):
    """Modewise roots S_L = F_L + √ε_L H_L, S_R = F_R + √ε_R H_R of the note's
    weight-SVD target with k protected singular triples of the anchor W_ref."""
    U, _, Vh = torch.linalg.svd(W_ref, full_matrices=True)
    Uk, Vk = U[:, :k], Vh[:k, :].T
    HL, HR = Uk @ Uk.T, Vk @ Vk.T
    SL = torch.eye(W_ref.shape[0], dtype=W_ref.dtype) - (1 - math.sqrt(eps_l)) * HL
    SR = torch.eye(W_ref.shape[1], dtype=W_ref.dtype) - (1 - math.sqrt(eps_r)) * HR
    return ("soft", SL, SR)


def hard_svd_target(W_ref: torch.Tensor, k: int):
    """Orthonormal free bases U_f, V_f (the complements of the k protected triples)."""
    U, _, Vh = torch.linalg.svd(W_ref, full_matrices=True)
    return ("hard", U[:, k:].contiguous(), Vh[k:, :].T.contiguous())
