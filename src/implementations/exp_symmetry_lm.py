#!/usr/bin/env python3
"""Live-buffer coverage for "Symmetry-Compatible Optimizers Are a PSGD Family
Choice" (Lau & Su, arXiv:2605.18106) on a small word-level language model.

Word-level GPT on tiny-shakespeare (vocab 4096 = 4095 words + <unk>, d = 64,
2 layers, 4 heads, block 64), untied embedding and LM head.  As in the paper,
the body matrices (attention, MLP) use Muon and vector parameters use AdamW;
only the optimizer of the two vocabulary-indexed matrices (v × d = 4096 × 64,
aspect ratio 64) varies:

  adamw      the paper's baseline
  rownorm    RowNormM, Alg. 2 (η(t) = 1/(t+ε), no ν scaling)
  hybrid     HybridPolarGradM, row-norm / right-spectral order, α = 1
  rightspec  RightPolarGradM with α = 0 (Muon on the tall matrix)
  psgd_kron  Li's shipped KronWhiten at its DEFAULT dial: preconditioner_max_skew=1
             gives a diagonal factor on the 4096 side and a dense factor on the
             64 side — the hybrid's family, fitted online on the momentum

Modes
  containment  one HybridPolarGradM run; at every step the update is computed
               twice — as Alg. 2 writes it and as the two-sided Kronecker PSGD
               action (B ⊗ A) vec(M) — and every 50 steps the momentum buffers
               of the two vocabulary matrices are priced under Li's criterion:
               the right-dense, row-diagonal, diag⊗dense-argmin and one-sweep
               hybrid values as excess over the dense⊗dense floor.
  sweep        learning-rate grid per optimizer at seed 0
  bench        3 seeds at each optimizer's selected learning rate
  heldout      the post's benchmark: lr selected on held-out seed 100 (grids
               extended until interior), seeds 0-2 reported, fp64 + Π⊥ KronWhiten
               variants (kw_*) -> symmetry_lm_heldout.json; plot_heldout draws
               symmetry_lm_benchmark.png from it
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "references", "external_sources", "tinyshakespeare.txt"))
sys.path.insert(0, HERE)

DEV = "cpu"
torch.set_num_threads(int(os.environ.get("SYM_THREADS", 2)))
VOCAB, D, NH, NL, BLOCK, BATCH = 4096, 64, 4, 2, 64, 32
STEPS, EVAL_EVERY, VAL_BATCHES = int(os.environ.get("SYM_STEPS", 1500)), 100, 10
BETA = 0.95
LR_ADAMW, LR_MUON = 3e-3, 0.02
WARMUP = 100
EPS_ROW, EPS_SPEC = 1e-8, 1e-8


def sched(t: int) -> float:
    w = min(1.0, (t + 1) / WARMUP)
    return w * 0.5 * (1 + math.cos(math.pi * t / STEPS))


# ---------------------------------------------------------------- data
text = open(DATA).read().lower()
words = re.findall(r"[a-z']+|[^\sa-z']", text)
counts = Counter(words)
itos = ["<unk>"] + [w for w, _ in counts.most_common(VOCAB - 1)]
stoi = {w: i for i, w in enumerate(itos)}
data = torch.tensor([stoi.get(w, 0) for w in words], dtype=torch.long)
ntrain = int(0.95 * len(data))
train_data, val_data = data[:ntrain], data[ntrain:]


def get_batch(split: str, g: torch.Generator):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - BLOCK - 1, (BATCH,), generator=g)
    x = torch.stack([src[i:i + BLOCK] for i in ix])
    y = torch.stack([src[i + 1:i + BLOCK + 1] for i in ix])
    return x, y


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.fc1 = nn.Linear(D, 4 * D, bias=False)
        self.fc2 = nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, NH, C // NH).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(BLOCK, D)
        self.blocks = nn.ModuleList([Block() for _ in range(NL)])
        self.lnf = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, bias=False)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)

    def forward(self, x, y=None):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        for b in self.blocks:
            h = b(h)
        logits = self.head(self.lnf(h))
        if y is None:
            return logits
        return F.cross_entropy(logits.view(-1, VOCAB), y.view(-1))

    def groups(self):
        vocab = [self.tok.weight, self.head.weight]
        body = [p for b in self.blocks for p in (b.qkv.weight, b.proj.weight, b.fc1.weight, b.fc2.weight)]
        ids = {id(p) for p in vocab + body}
        rest = [p for p in self.parameters() if id(p) not in ids]
        return vocab, body, rest


def make_model(seed: int) -> GPT:
    torch.manual_seed(seed)
    return GPT()


def val_loss(model: GPT) -> float:
    g = torch.Generator().manual_seed(999)
    model.eval()
    with torch.no_grad():
        losses = [model(*get_batch("val", g)).item() for _ in range(VAL_BATCHES)]
    model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------- maps (the paper's Alg. 2, exact inverse roots)
def inv_sqrt_spd(c: torch.Tensor, eps: float) -> torch.Tensor:
    w, q = torch.linalg.eigh((c + c.T) / 2)
    w = torch.clamp(w, min=0.0) + eps
    return (q * w.rsqrt()) @ q.T


def sqrt_spd(c: torch.Tensor) -> torch.Tensor:
    w, q = torch.linalg.eigh((c + c.T) / 2)
    return (q * torch.clamp(w, min=0.0).sqrt()) @ q.T


def center_rows(x: torch.Tensor) -> torch.Tensor:
    """Π⊥_v x = x − 1 (mean row): the paper's horizontal projector for the LM head (Alg. 2 line 4)."""
    return x - x.mean(dim=0, keepdim=True)


def rownorm_step(m: torch.Tensor) -> torch.Tensor:
    return m / (m.norm(dim=1, keepdim=True) + EPS_ROW)


def rightspec_step(m: torch.Tensor, alpha: float = 0.0) -> torch.Tensor:
    c = m.T @ m
    r = inv_sqrt_spd(c, EPS_SPEC)
    nu = torch.clamp(torch.trace(c @ r), min=EPS_SPEC)
    return (nu ** alpha) * (m @ r)


def hybrid_step(m: torch.Tensor, alpha: float = 1.0, head: bool = False) -> torch.Tensor:
    """row-norm / right-spectral order (Alg. 2 lines 16-21).  For the LM head the
    working direction is Π⊥_v M and Π⊥_v is re-applied after the row stage
    (Alg. 2 line 4 and line 17); the right-spectral stage preserves horizontality."""
    mb = center_rows(m) if head else m
    z = rownorm_step(mb)
    if head:
        z = center_rows(z)
    return rightspec_step(z, alpha)


def rownorm_head_step(m: torch.Tensor) -> torch.Tensor:
    """RowNormM on the LM head: Π⊥ Diag(η) Π⊥ M (Alg. 2 lines 4, 6, 7)."""
    return center_rows(rownorm_step(center_rows(m)))


_LI_KRON: dict[tuple, object] = {}


def li_kron_action(m: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Diag(a) M B computed by psgd.py's shipped Kronecker action.  `init_kron` at
    the default dial (max_skew = 1) gives a diagonal factor on the vocabulary side
    and a dense factor on the hidden side; the factors are loaded as q0 = √a and
    q1 = B^{1/2}, so that q0² = a and q1ᵀq1 = B, and `precond_grad_kron` applies
    diag(q0²) M (q1ᵀ q1) through Li's einsum contraction."""
    import psgd as li_psgd
    key = tuple(m.shape)
    if key not in _LI_KRON:
        _LI_KRON[key] = li_psgd.init_kron(m, 1.0, float("inf"), 1.0, "QEQ")
    QL, exprs = _LI_KRON[key]
    assert QL[0][0].dim() == 1 and QL[0][1].dim() == 2, "expected diag ⊗ dense at the default dial"
    QL[0][0] = torch.sqrt(a)
    QL[0][1] = sqrt_spd(b)
    return li_psgd.precond_grad_kron(QL, exprs, m)


def hybrid_as_li_action(m: torch.Tensor, alpha: float = 1.0, head: bool = False) -> torch.Tensor:
    """Algorithm 2's hybrid evaluated as ONE Kronecker PSGD action by Li's code:
    A = Diag(η(‖M_i‖)), B = ν^α (Zᵀ Z + εI)^{-1/2}, step = (B ⊗ A) vec(M) = A M B.
    For the LM head the paper's Euclidean projection Π⊥ is applied to the
    working direction and after Li's action (the projected map is outside the
    diag ⊗ dense family; see §4 of the post)."""
    mb = center_rows(m) if head else m
    a = 1.0 / (mb.norm(dim=1) + EPS_ROW)
    z = a[:, None] * mb
    if head:
        z = center_rows(z)
    c = z.T @ z
    b = inv_sqrt_spd(c, EPS_SPEC)
    nu = torch.clamp(torch.trace(c @ b), min=EPS_SPEC)
    out = li_kron_action(mb, a, (nu ** alpha) * b)
    return center_rows(out) if head else out


def ns5(g: torch.Tensor) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(5):
        aa = x @ x.T
        x = a * x + (b * aa + c * aa @ aa) @ x
    return x.T if transposed else x


# ---------------------------------------------------------------- prices on live buffers
def price_ladder(m: np.ndarray, tau: float = 1e-3, k: int = 200) -> dict[str, float]:
    """Criterion values of the four families on the support rows of a momentum
    buffer (rows with norm > tau · max row norm), plus the one-sweep hybrid
    priced as a direction.  All as excess over the dense⊗dense floor."""
    from verify_symmetry_psgd_identities import family_values, rownorms, sym_inv_sqrt
    rn = rownorms(m)
    xs = m[rn > tau * rn.max()]
    fv = family_values(xs, k=k, rows=m.shape[0])   # all four families priced on the full v × d block
    a1 = 1.0 / rownorms(xs)
    b1 = sym_inv_sqrt(xs.T @ (a1[:, None] ** 2 * xs))
    t1 = float(np.trace((a1[:, None] * xs) @ b1 @ xs.T))
    t2 = float(np.sum(1.0 / a1) * np.trace(np.linalg.inv(b1)))
    p_h1 = 2.0 * math.sqrt(t1 * t2)
    f4 = fv["F4_dense_dense"]
    return {"support": xs.shape[0], "right_dense": fv["F1_right_dense"] / f4 - 1, "row_diag": fv["F2_row_diag"] / f4 - 1,
            "diag_dense_argmin": fv["F3_diag_dense"] / f4 - 1, "hybrid_sweep": p_h1 / f4 - 1}


# ---------------------------------------------------------------- training
def run_lm(opt_name: str, lr_vocab: float, seed: int, containment: bool = False, hyper: dict | None = None):
    hyper = hyper or {}
    model = make_model(1234 + seed)
    vocab, body, rest = model.groups()
    adam = torch.optim.AdamW(rest, lr=LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    curve, diffs, ladders = [], [], []
    body_bufs = [torch.zeros_like(p) for p in body]

    def muon_and_adam(t: int):
        with torch.no_grad():
            for p, buf in zip(body, body_bufs):
                buf.mul_(BETA).add_(p.grad, alpha=1 - BETA)
                p.sub_(LR_MUON * sched(t) * ns5(buf))
        for grp in adam.param_groups:
            grp["lr"] = LR_ADAMW * sched(t)
        adam.step()

    if opt_name == "psgd_kron":
        import psgd as li_psgd
        stash = {}

        def closure():
            x, y = get_batch("train", g)
            loss = model(x, y)
            grads = torch.autograd.grad(loss, body + rest, retain_graph=True)
            stash["grads"] = grads
            return loss

        kron = li_psgd.KronWhiten(vocab, preconditioner_init_scale=hyper.get("init_scale", 1.0),
                                  preconditioner_max_size=float("inf"), preconditioner_max_skew=1.0,
                                  lr_params=lr_vocab, lr_preconditioner=hyper.get("lr_precond", 0.2),
                                  momentum=BETA, whiten_grad=False, damping=hyper.get("damping", 1e-9),
                                  grad_clip_max_amp=hyper.get("clip", 1.0), dQ=hyper.get("dQ", "Q0.5EQ1.5"))
        for t in range(STEPS):
            kron.lr_params = lr_vocab * sched(t)
            loss = kron.step(closure)
            for p, gr in zip(body + rest, stash["grads"]):
                p.grad = gr
            muon_and_adam(t)
            adam.zero_grad(set_to_none=True)
            for p in body:
                p.grad = None
            if t % EVAL_EVERY == 0 or t == STEPS - 1:
                v = val_loss(model)
                curve.append((t, v))
                if not np.isfinite(v):
                    return curve + [(STEPS - 1, float("inf"))], diffs, ladders
        return curve, diffs, ladders

    if opt_name in ("psgd_plus_onesided", "psgd_plus_ridge", "psgd_plus_default"):
        # the same three variants through the psgd_plus module (KronWhitenPlus), which
        # wraps Li's shipped machinery with per-parameter options; used to show the
        # module reproduces the harness's hand-written variants.
        import psgd_plus as pp
        opts = {}
        for p in vocab:
            if opt_name == "psgd_plus_onesided":
                opts[id(p)] = pp.PlusOptions(factor_types=["scalar", "dense"])
            elif opt_name == "psgd_plus_ridge":
                opts[id(p)] = pp.PlusOptions(factor_types=["diag", "dense"], diag_ridge=hyper.get("ridge", 1.0))
            else:
                opts[id(p)] = pp.PlusOptions(factor_types=["diag", "dense"])
        stash = {}

        def closure():
            x, y = get_batch("train", g)
            loss = model(x, y)
            grads = torch.autograd.grad(loss, body + rest, retain_graph=True)
            stash["grads"] = grads
            return loss

        plus = pp.KronWhitenPlus(vocab, opts, preconditioner_init_scale=1.0, preconditioner_max_skew=1.0, lr_params=lr_vocab,
                                 lr_preconditioner=hyper.get("lr_precond", 0.1), betaL=0.9,
                                 damping=hyper.get("damping", 0.0), momentum=BETA, grad_clip_max_amp=1.0,
                                 whiten_grad=False, dQ=hyper.get("dQ", "Q0.5EQ1.5"))
        for t in range(STEPS):
            plus.lr_params = lr_vocab * sched(t)
            plus.step(closure)
            for p, gr in zip(body + rest, stash["grads"]):
                p.grad = gr
            muon_and_adam(t)
            adam.zero_grad(set_to_none=True)
            for p in body:
                p.grad = None
            if t % EVAL_EVERY == 0 or t == STEPS - 1:
                v = val_loss(model)
                curve.append((t, v))
                if not np.isfinite(v):
                    return curve + [(STEPS - 1, float("inf"))], diffs, ladders
        return curve, diffs, ladders

    if opt_name in ("psgd_kron_ridge", "psgd_kron_onesided"):
        # Li's Kron whitening at the default dial with two small adaptations of the
        # diagonal (vocabulary-side) factor, everything else copying psgd.py's
        # Q0.5EQ1.5 update and KronWhiten.step (momentum warm-up, momentum whitening,
        # joint RMS clip at 1.0):
        #   ridge > 0     : a RIDGE on the row factor, fixed point q_i^4 (||(M P_R)_i||^2 + ridge) = d
        #                   (the RMNP post's ridged diagonal corner fitted online);
        #   scalar_long   : the row factor is kept SCALAR (its residual is replaced by its mean),
        #                   which fits the right-dense one-sided family online: the fixed point is
        #                   (Pg)^T (Pg) = v I with ||Pg||_F^2 = v d, the online version of the
        #                   restarted corner sqrt(v) (M^T M)^{-1/2} (Muon on the tall matrix).
        import psgd as li_psgd
        ridge = hyper.get("ridge", 1e-5)
        scalar_long = bool(hyper.get("scalar_long", False))
        lr_p = hyper.get("lr_precond", 0.1)
        betaL = hyper.get("betaL", 0.9)
        QLs = [li_psgd.init_kron(p.detach(), 1.0, float("inf"), 1.0, "Q0.5EQ1.5") for p in vocab]
        ms = [torch.zeros_like(p) for p in vocab]

        def update_ridge(QL, exprs, G):
            Q, L = QL
            exprP, exprGs = exprs
            total = G.numel()
            Pg = exprP(*[q.conj() for q in Q], *Q, G)
            for i, q in enumerate(Q):
                term1 = exprGs[i](Pg, Pg.conj())
                if q.dim() < 2:
                    if scalar_long:
                        term1 = torch.full_like(term1, torch.real(term1).mean())
                    term1 = term1 + ridge * q ** 4
                    term2 = total / q.numel()
                    ell = torch.max(torch.real(term1)) + term2
                    L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
                    q.mul_(1 - lr_p / L[i] * (term1 - term2))
                else:
                    term2 = total / q.shape[0]
                    ell = li_psgd.norm_lower_bound_spd(term1) + term2
                    L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
                    q.sub_(lr_p / L[i] * (term1 @ q - term2 * q))
                    li_psgd.procrustes_step(q)
            if torch.rand([]) < 0.01:
                li_psgd.balance_kron_precond(Q)

        counter = 0
        nparam = sum(p.numel() for p in vocab)
        for t in range(STEPS):
            x, y = get_batch("train", g)
            loss = model(x, y)
            adam.zero_grad(set_to_none=True)
            for p in vocab + body:
                p.grad = None
            loss.backward()
            with torch.no_grad():
                beta = min(counter / (1 + counter), BETA)
                counter += 1
                pgs = []
                for p, m, QL in zip(vocab, ms, QLs):
                    m.mul_(beta).add_(p.grad, alpha=1 - beta)
                    update_ridge(*QL, m)
                    pgs.append(li_psgd.precond_grad_kron(*QL, m))
                amp = torch.sqrt(sum((pg * pg).sum() for pg in pgs) / nparam)
                lr_eff = lr_vocab * sched(t) * min(1.0, 1.0 / amp.item())
                for p, pg in zip(vocab, pgs):
                    p.sub_(lr_eff * pg)
            muon_and_adam(t)
            if t % EVAL_EVERY == 0 or t == STEPS - 1:
                v = val_loss(model)
                curve.append((t, v))
                if not np.isfinite(v):
                    return curve + [(STEPS - 1, float("inf"))], diffs, ladders
        return curve, diffs, ladders

    if opt_name in ("kw_default", "kw_ridge", "kw_onesided"):
        # Li's Kron whitening at the default dial (diag on the 4096 side, dense on
        # the 64 side), hand-written exactly as psgd.py's Q0.5EQ1.5 update and
        # KronWhiten.step (momentum warm-up, momentum whitening, damping noise
        # damping*randn added to the fitted signal, joint RMS clip at 1.0), with
        # the two departures the paper's maps already have: (i) float64 state and
        # arithmetic, (ii) for the LM head the paper's projector Π⊥ applied to the
        # whitened signal and to the update (Alg. 2 line 4).
        #   kw_default  : ridge 0, no scalar restriction (the default-dial family)
        #   kw_ridge    : ridge ρ on the row factor, fixed point q_i^4(||(M P_R)_i||^2 + ρ) = d
        #   kw_onesided : row factor held scalar (residual replaced by its mean)
        import psgd as li_psgd
        dt = torch.float64 if hyper.get("fp64", True) else torch.float32
        center = bool(hyper.get("center", True))
        ridge = hyper.get("ridge", 0.0) if opt_name == "kw_ridge" else 0.0
        scalar_long = opt_name == "kw_onesided"
        damping = hyper.get("damping", 1e-5 if opt_name == "kw_default" else 0.0)
        lr_p = hyper.get("lr_precond", 0.5 if scalar_long else 0.1)
        betaL = 0.9
        QLs = [li_psgd.init_kron(torch.zeros(p.shape, dtype=dt), 1.0, float("inf"), 1.0, "Q0.5EQ1.5") for p in vocab]
        ms = [torch.zeros(p.shape, dtype=dt) for p in vocab]
        torch.manual_seed(20_000 + seed)

        def update(QL, exprs, G):
            Q, L = QL
            exprP, exprGs = exprs
            total = G.numel()
            Gd = G + damping * torch.randn_like(G) if damping > 0 else G
            Pg = exprP(*[q.conj() for q in Q], *Q, Gd)
            for i, q in enumerate(Q):
                term1 = exprGs[i](Pg, Pg.conj())
                if q.dim() < 2:
                    if scalar_long:
                        term1 = torch.full_like(term1, torch.real(term1).mean())
                    term1 = term1 + ridge * q ** 4
                    term2 = total / q.numel()
                    ell = torch.max(torch.real(term1)) + term2
                    L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
                    q.mul_(1 - lr_p / L[i] * (term1 - term2))
                else:
                    term2 = total / q.shape[0]
                    ell = li_psgd.norm_lower_bound_spd(term1) + term2
                    L[i].data = torch.max(betaL * L[i] + (1 - betaL) * ell, ell)
                    q.sub_(lr_p / L[i] * (term1 @ q - term2 * q))
                    li_psgd.procrustes_step(q)
            if torch.rand([]) < 0.01:
                li_psgd.balance_kron_precond(Q)

        counter = 0
        nparam = sum(p.numel() for p in vocab)
        for t in range(STEPS):
            x, y = get_batch("train", g)
            loss = model(x, y)
            adam.zero_grad(set_to_none=True)
            for p in vocab + body:
                p.grad = None
            loss.backward()
            with torch.no_grad():
                beta = min(counter / (1 + counter), BETA)
                counter += 1
                pgs = []
                for j, (p, m, QL) in enumerate(zip(vocab, ms, QLs)):
                    head = j == 1
                    m.mul_(beta).add_(p.grad.to(dt), alpha=1 - beta)
                    sig = center_rows(m) if (head and center) else m
                    update(*QL, sig)
                    pg = li_psgd.precond_grad_kron(*QL, sig)
                    pgs.append(center_rows(pg) if (head and center) else pg)
                amp = torch.sqrt(sum((pg * pg).sum() for pg in pgs) / nparam)
                lr_eff = lr_vocab * sched(t) * min(1.0, 1.0 / amp.item())
                for p, pg in zip(vocab, pgs):
                    p.sub_((lr_eff * pg).to(p.dtype))
            muon_and_adam(t)
            if t % EVAL_EVERY == 0 or t == STEPS - 1:
                v = val_loss(model)
                curve.append((t, v))
                if not np.isfinite(v):
                    return curve + [(STEPS - 1, float("inf"))], diffs, ladders
        return curve, diffs, ladders

    if opt_name == "adamw":
        vopt = torch.optim.AdamW(vocab, lr=lr_vocab, betas=(0.9, 0.95), weight_decay=0.0)
    # the vocabulary-matrix maps run in float64: on live buffers the row-normalised
    # Gram has condition numbers of 1e6–1e15, and with the paper's ε = 1e-8 an exact
    # eigendecomposition in single precision amplifies unresolved directions (see
    # the post's numerical footnote).
    bufs = [torch.zeros(p.shape, dtype=torch.float64) for p in vocab]
    alpha_h = hyper.get("alpha", 1.0)
    for t in range(STEPS):
        x, y = get_batch("train", g)
        loss = model(x, y)
        adam.zero_grad(set_to_none=True)
        for p in vocab + body:
            p.grad = None
        loss.backward()
        if opt_name == "adamw":
            for grp in vopt.param_groups:
                grp["lr"] = lr_vocab * sched(t)
            vopt.step()
        else:
            with torch.no_grad():
                step_diff = 0.0
                for j, (p, buf) in enumerate(zip(vocab, bufs)):
                    head = j == 1          # vocab = [embedding, LM head]; Alg. 2 line 4 projects the head
                    buf.mul_(BETA).add_(p.grad.double(), alpha=1 - BETA)
                    if opt_name == "rownorm":
                        u = rownorm_head_step(buf) if head else rownorm_step(buf)
                    elif opt_name == "rightspec":
                        u = rightspec_step(center_rows(buf) if head else buf, 0.0)
                        if head:
                            u = center_rows(u)
                    else:
                        u = hybrid_step(buf, alpha_h, head=head)
                        if containment:
                            u2 = hybrid_as_li_action(buf, alpha_h, head=head)
                            step_diff = max(step_diff, ((u - u2).norm() / u.norm()).item())
                    p.sub_((lr_vocab * sched(t) * u).float())
                if containment:
                    diffs.append(step_diff)
                    if t % 50 == 0 or t == STEPS - 1:
                        ladders.append((t, [price_ladder(buf.numpy()) for buf in bufs]))
        muon_and_adam(t)
        if t % EVAL_EVERY == 0 or t == STEPS - 1:
            v = val_loss(model)
            curve.append((t, v))
            if not np.isfinite(v):
                return curve + [(STEPS - 1, float("inf"))], diffs, ladders
    return curve, diffs, ladders


# ---------------------------------------------------------------- figures
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG,
        "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5,
        "font.family": "sans-serif", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 180, "lines.solid_capstyle": "round",
    })
    return plt


def fig_containment(lr: float = 1e-4):
    t0 = time.time()
    curve, diffs, ladders = run_lm("hybrid", lr, seed=0, containment=True)
    print(f"containment run: {time.time()-t0:.0f}s, final val {curve[-1][1]:.4f}, "
          f"max step rel diff {max(diffs):.3e}, median {np.median(diffs):.3e}")
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    ts, vs = zip(*curve)
    axes[0].plot(ts, vs, color=C_HYB, lw=2.0)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("val loss")
    axes[0].set_title("one HybridPolarGradM run (word-GPT, 4096×64 vocab matrices)", fontsize=10)
    axes[0].grid(True, alpha=0.4)
    axes[1].semilogy(diffs, color=C_PSGD, lw=0.8)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("‖U_Alg2 − psgd.py action‖ / ‖U‖")
    axes[1].set_title(f"Alg. 2 vs psgd.py's Kron action, every state\nmax {max(diffs):.1e}, median {np.median(diffs):.1e} (float64)", fontsize=10)
    axes[1].grid(True, which="both", alpha=0.4)
    lt = [t for t, _ in ladders]
    names = [("right_dense", "right-spectral corner (Muon on tall)", C_MUON), ("row_diag", "row-norm corner (RowNormM)", C_RMNP),
             ("hybrid_sweep", "one hybrid sweep (HybridPolarGradM)", C_ADAM), ("diag_dense_argmin", "diag⊗dense argmin (Li's default family)", C_PSGD)]
    for key, lab, col in names:
        for j, ls in ((0, "-"), (1, "--")):
            y = [100 * L[j][key] for _, L in ladders]
            axes[2].plot(lt, y, color=col, lw=1.8, ls=ls, label=f"{lab}" if j == 0 else None)
    axes[2].set_xlabel("step (solid: embedding, dashed: LM head)")
    axes[2].set_ylabel("criterion price above dense⊗dense floor (%)")
    axes[2].set_title("pricing the family on the live momentum buffers", fontsize=10)
    axes[2].grid(True, alpha=0.4)
    axes[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    path = os.path.join(OUT, "symmetry_lm_containment.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)
    last = ladders[-1][1]
    for j, nm in enumerate(("embedding", "head")):
        print(f"  final prices {nm}: support {last[j]['support']} rows; "
              + ", ".join(f"{k} {100*last[j][k]:.0f}%" for k in ("right_dense", "row_diag", "hybrid_sweep", "diag_dense_argmin")))
    return ladders


GRIDS = {
    "adamw": [1e-3, 3e-3, 1e-2, 3e-2],
    "rownorm": [0.003, 0.01, 0.03, 0.1],
    "hybrid": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 0.003, 0.01, 0.03, 0.1],   # α=1 scales the step by ν ≈ ‖M‖_* ≈ 5e2, hence the small values
    "rightspec": [0.003, 0.01, 0.03, 0.1],
    "psgd_kron": [1e-4, 3e-4, 1e-3, 3e-3],
    "psgd_kron_onesided": [1e-4, 3e-4, 1e-3, 3e-3],
}

# Selected learning rates (seed-0 sweep, final validation loss) and the non-default
# hyper-parameters of the PSGD runs, exactly as the cached benchmark was produced.
BEST = {"adamw": 1e-2, "rownorm": 3e-3, "hybrid": 1e-4, "rightspec": 3e-2, "psgd_kron": 3e-4, "psgd_kron_ridge": 3e-4,
        "psgd_kron_onesided": 3e-4, "psgd_plus_onesided": 3e-4, "psgd_plus_ridge": 3e-4}
HYPERS = {"psgd_kron": {"damping": 1e-5, "lr_precond": 0.1},          # KronWhiten defaults are damping 1e-9, lr_preconditioner 0.1
          "psgd_kron_ridge": {"ridge": 1.0, "lr_precond": 0.1},
          "psgd_kron_onesided": {"ridge": 0.0, "scalar_long": True, "lr_precond": 0.5},
          "psgd_plus_onesided": {"lr_precond": 0.5, "damping": 0.0},
          "psgd_plus_ridge": {"ridge": 1.0, "lr_precond": 0.1, "damping": 0.0}}


def sweep(names=None):
    best = {}
    for name, lrs in GRIDS.items():
        if names and name not in names:
            continue
        for lr in lrs:
            t0 = time.time()
            curve, _, _ = run_lm(name, lr, seed=0)
            f = curve[-1][1]
            print(f"sweep {name:10s} lr={lr:g}: final val {f:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if name not in best or f < best[name][0]:
                best[name] = (f, lr)
    print("BEST:", {k: v[1] for k, v in best.items()})
    return {k: v[1] for k, v in best.items()}


def bench(best: dict, hypers: dict | None = None, tag: str = ""):
    hypers = hypers or {}
    labels = {"psgd_kron": ("Li's KronWhiten, default dial (diag⊗dense, online)", C_PSGD),
              "hybrid": ("HybridPolarGradM (row-norm/right-spectral, α=1)", C_ADAM),
              "rightspec": ("RightPolarGradM α=0 (Muon on the tall matrix)", C_MUON),
              "rownorm": ("RowNormM (= RMNP)", C_RMNP),
              "adamw": ("AdamW", "#c9b892")}
    plt = style()
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    finals = {}
    for name, (lab, col) in labels.items():
        if name not in best:
            continue
        cs = []
        for seed in range(3):
            curve, _, _ = run_lm(name, best[name], seed=seed, hyper=hypers.get(name))
            cs.append([v for _, v in curve])
            print(f"final {name:10s} lr={best[name]:g} seed={seed}: {curve[-1][1]:.4f}", flush=True)
        ts = [t for t, _ in curve]
        mean, sd = np.mean(cs, axis=0), np.std(cs, axis=0)
        finals[name] = (mean[-1], sd[-1])
        ax.plot(ts, mean, color=col, lw=2.0, label=f"{lab}  ({mean[-1]:.3f}±{sd[-1]:.3f})")
        ax.fill_between(ts, mean - sd, mean + sd, color=col, alpha=0.15, lw=0)
    ax.set_xlabel("step")
    ax.set_ylabel("val loss")
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Vocabulary-matrix optimizer only varies (body: Muon, vectors: AdamW); 3 seeds, shared inits/data", fontsize=10.5)
    fig.tight_layout()
    path = os.path.join(OUT, f"symmetry_lm_benchmark{tag}.png")
    fig.savefig(path, bbox_inches="tight")
    print("finals:", {k: f"{m:.4f}+-{s:.4f}" for k, (m, s) in finals.items()})
    print("saved", path)
    return finals


# ---------------------------------------------------------------- cached benchmark
def bench_cached(best: dict, hypers: dict | None = None, path: str | None = None, seeds=(0, 1, 2)) -> dict:
    """Run (optimizer, seed) pairs that are not yet in the JSON cache and store
    their curves, so partial benchmarks can be merged into one figure."""
    import json
    hypers = hypers or {}
    path = path or os.path.join(OUT, "symmetry_lm_bench_curves.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    for name, lr in best.items():
        for seed in seeds:
            key = f"{name}|{seed}"
            if key in cache and cache[key]["lr"] == lr and cache[key].get("hyper") == hypers.get(name):
                continue
            t0 = time.time()
            curve, _, _ = run_lm(name, lr, seed=seed, hyper=hypers.get(name))
            cache[key] = {"name": name, "seed": seed, "lr": lr, "hyper": hypers.get(name), "curve": curve}
            json.dump(cache, open(path, "w"))
            print(f"bench {name:10s} lr={lr:g} seed={seed}: final {curve[-1][1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return cache


def plot_bench(path: str | None = None, tag: str = "") -> dict:
    import json
    path = path or os.path.join(OUT, "symmetry_lm_bench_curves.json")
    cache = json.load(open(path))
    labels = {"psgd_kron": ("Li's KronWhiten, default dial (diag⊗dense, online)", C_PSGD),
              "rightspec": ("RightPolarGradM α=0 (Muon on the tall matrix)", C_MUON),
              "hybrid": ("HybridPolarGradM (row-norm/right-spectral, α=1)", C_ADAM),
              "rownorm": ("RowNormM (= RMNP)", C_RMNP),
              "adamw": ("AdamW", "#c9b892"),
              "psgd_kron_ridge": ("Li's KronWhiten + ridge on the row factor (ρ=1)", C_HYB),
              "psgd_kron_onesided": ("Li's KronWhiten, one-sided family (scalar row factor, online)", C_PSGD)}
    styles = {"psgd_kron_ridge": (0, (4, 2)), "psgd_kron_onesided": (0, (1, 1))}
    plt = style()
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    finals = {}
    for name, (lab, col) in labels.items():
        runs = [v for v in cache.values() if v["name"] == name]
        if not runs:
            continue
        cs = np.array([[x for _, x in r["curve"]] for r in runs])
        ts = [t for t, _ in runs[0]["curve"]]
        mean, sd = cs.mean(0), cs.std(0)
        finals[name] = (float(mean[-1]), float(sd[-1]), runs[0]["lr"], runs[0].get("hyper"), len(runs))
        ax.plot(ts, mean, color=col, lw=2.0, ls=styles.get(name, "-"), label=f"{lab}  ({mean[-1]:.3f}±{sd[-1]:.3f})")
        ax.fill_between(ts, mean - sd, mean + sd, color=col, alpha=0.15, lw=0)
    ax.set_xlabel("step")
    ax.set_ylabel("val loss")
    ax.set_ylim(4.7, 6.6)
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Vocabulary-matrix optimizer only varies (body: Muon, vectors: AdamW); 3 seeds, shared inits/data", fontsize=10.5)
    fig.tight_layout()
    out = os.path.join(OUT, f"symmetry_lm_benchmark{tag}.png")
    fig.savefig(out, bbox_inches="tight")
    print("finals:", {k: f"{m:.4f}+-{s:.4f} (lr {lr:g}, hyper {h}, n={n})" for k, (m, s, lr, h, n) in finals.items()})
    print("saved", out)
    return finals


# ---------------------------------------------------------------- held-out benchmark
# Learning rates are SELECTED on seed 100, which is not among the reported seeds
# 0, 1, 2. Every grid is extended (factor ~3) until its winner is interior. The
# KronWhiten rows are the fp64, Π⊥-centred hand-written variants (kw_*), and the
# ridged arm has its own lr sweep. Report runs whose (arm, lr, code path) match
# the earlier cached benchmark are reused from symmetry_lm_bench_curves.json
# (same code; that cache was produced with 4 CPU threads).
HELDOUT_JSON = os.environ.get("SYM_HELDOUT", os.path.join(OUT, "symmetry_lm_heldout.json"))
SELECT_SEED, REPORT = 100, (0, 1, 2)
HGRIDS = {
    "rightspec": [0.01, 0.03, 0.1],
    "kw_onesided": [1e-4, 3e-4, 1e-3],
    "kw_ridge": [1e-4, 3e-4, 1e-3],
    "hybrid": [3e-5, 1e-4, 3e-4],
    "kw_default": [1e-4, 3e-4, 1e-3],
    "adamw": [3e-3, 1e-2, 3e-2],
    "rownorm": [3e-4, 1e-3, 3e-3, 1e-2],
}
HHYPER = {"kw_ridge": {"ridge": 1.0}, "kw_default": {}, "kw_onesided": {}}
REUSABLE = {"rightspec", "hybrid", "adamw", "rownorm"}   # code path unchanged


def _hstore():
    import json
    if os.path.exists(HELDOUT_JSON):
        return json.load(open(HELDOUT_JSON))
    return {"protocol": {"select_seed": SELECT_SEED, "report_seeds": list(REPORT), "steps": STEPS,
                         "model": f"word-level GPT, {NL} layers, d={D}, {NH} heads, block {BLOCK}, vocab {VOCAB}",
                         "body": f"Muon lr {LR_MUON}", "vectors": f"AdamW lr {LR_ADAMW}", "beta": BETA,
                         "kw": "hand-written psgd.py Q0.5EQ1.5 + KronWhiten.step, float64, Π⊥ on the head; "
                               "kw_default damping 1e-5 lr_precond 0.1; kw_ridge ρ=1 lr_precond 0.1; "
                               "kw_onesided scalar row factor lr_precond 0.5"},
            "runs": []}


def _hsave(st):
    import json
    tmp = HELDOUT_JSON + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, HELDOUT_JSON)


def _hrun(name, lr, seed, role):
    st = _hstore()
    for r in st["runs"]:
        if r["name"] == name and r["lr"] == lr and r["seed"] == seed:
            return r
    hyper = HHYPER.get(name)
    src = "run"
    t0 = time.time()
    if role == "report" and name in REUSABLE:
        import json
        cache = json.load(open(os.path.join(OUT, "symmetry_lm_bench_curves.json")))
        c = cache.get(f"{name}|{seed}")
        if c is not None and c["lr"] == lr and c.get("hyper") is None:
            curve, src = c["curve"], "reused from symmetry_lm_bench_curves.json"
        else:
            curve, _, _ = run_lm(name, lr, seed, hyper=hyper)
    else:
        curve, _, _ = run_lm(name, lr, seed, hyper=hyper)
    r = {"name": name, "lr": lr, "seed": seed, "role": role, "hyper": hyper, "curve": curve,
         "final": curve[-1][1], "wall_s": time.time() - t0, "source": src,
         "host": os.environ.get("SYM_HOST", "local")}
    st = _hstore()
    st["runs"].append(r)
    _hsave(st)
    print(f"[{role}] {name:12s} lr={lr:g} seed={seed}: {r['final']:.4f} ({r['wall_s']:.0f}s, {src})", flush=True)
    return r


def heldout_select(name):
    grid = sorted(HGRIDS[name])
    for _ in range(3):
        res = {lr: _hrun(name, lr, SELECT_SEED, "select")["final"] for lr in grid}
        best = min(res, key=res.get)
        if best == grid[0]:
            grid = [round(grid[0] / 3, 10)] + grid
        elif best == grid[-1]:
            grid = grid + [round(grid[-1] * 3, 10)]
        else:
            return best
    raise SystemExit(f"{name}: no interior optimum after extensions: {res}")


def heldout(names=None):
    for name in (names or HGRIDS):
        lr = heldout_select(name)
        for seed in REPORT:
            _hrun(name, lr, seed, "report")
    heldout_summary()


def heldout_summary():
    import json
    st = _hstore()
    out = {}
    for name in HGRIDS:
        sel = sorted([r for r in st["runs"] if r["name"] == name and r["role"] == "select"], key=lambda r: r["lr"])
        if not sel:
            continue
        best = min(sel, key=lambda r: r["final"])
        rep = sorted([r for r in st["runs"] if r["name"] == name and r["role"] == "report" and r["lr"] == best["lr"]],
                     key=lambda r: r["seed"])
        f = np.array([r["final"] for r in rep])
        lrs = [r["lr"] for r in sel]
        out[name] = {"selected_lr": best["lr"], "select_grid": {str(r["lr"]): r["final"] for r in sel},
                     "interior": lrs[0] < best["lr"] < lrs[-1], "hyper": HHYPER.get(name),
                     "report_finals": f.tolist(), "report_seeds": [r["seed"] for r in rep],
                     "mean": float(f.mean()) if len(f) else None,
                     "sd_ddof1": float(f.std(ddof=1)) if len(f) > 1 else None}
    ref = {r["seed"]: r["final"] for r in st["runs"] if r["name"] == "rightspec" and r["role"] == "report"
           and "rightspec" in out and r["lr"] == out["rightspec"]["selected_lr"]}
    for name, o in out.items():
        mine = dict(zip(o["report_seeds"], o["report_finals"]))
        common = sorted(set(mine) & set(ref))
        if name != "rightspec" and len(common) >= 2:
            d = np.array([mine[k] - ref[k] for k in common])
            o["paired_minus_rightspec"] = {"mean": float(d.mean()), "sd_ddof1": float(d.std(ddof=1)),
                                           "diffs": d.tolist()}
    st["summary"] = out
    _hsave(st)
    for name, o in out.items():
        line = f"{name:12s} lr={o['selected_lr']:g} interior={o['interior']} "
        if o["mean"] is not None and o["sd_ddof1"] is not None:
            line += f"{o['mean']:.4f} ± {o['sd_ddof1']:.4f} (n={len(o['report_finals'])})"
        if "paired_minus_rightspec" in o:
            line += f"  paired vs rightspec {o['paired_minus_rightspec']['mean']:+.4f} ± {o['paired_minus_rightspec']['sd_ddof1']:.4f}"
        print(line)
    return out


def plot_heldout():
    st = _hstore()
    summ = st.get("summary") or heldout_summary()
    labels = {"rightspec": ("RightPolarGradM α=0 (Muon on the tall matrix)", C_MUON, "-"),
              "kw_onesided": ("KronWhiten, one-sided (scalar row factor), fp64 + Π⊥", C_PSGD, (0, (1, 1))),
              "kw_ridge": ("KronWhiten + ridge ρ=1 on the row factor, fp64 + Π⊥", C_HYB, (0, (4, 2))),
              "hybrid": ("HybridPolarGradM (row-norm/right-spectral, α=1)", C_ADAM, "-"),
              "kw_default": ("KronWhiten, default dial (diag⊗dense), fp64 + Π⊥", C_PSGD, "-"),
              "adamw": ("AdamW", "#c9b892", "-"),
              "rownorm": ("RowNormM (= RMNP)", C_RMNP, "-")}
    plt = style()
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for name, (lab, col, ls) in labels.items():
        if name not in summ:
            continue
        lr = summ[name]["selected_lr"]
        runs = [r for r in st["runs"] if r["name"] == name and r["role"] == "report" and r["lr"] == lr]
        if len(runs) < 2:
            continue
        cs = np.array([[x for _, x in r["curve"]] for r in runs])
        ts = [t for t, _ in runs[0]["curve"]]
        mean, sd = cs.mean(0), cs.std(0, ddof=1)
        ax.plot(ts, mean, color=col, lw=2.0, ls=ls, label=f"{lab}  ({mean[-1]:.3f}±{sd[-1]:.3f})")
        ax.fill_between(ts, mean - sd, mean + sd, color=col, alpha=0.13, lw=0)
    ax.set_xlabel("step")
    ax.set_ylabel("val loss")
    ax.set_ylim(4.7, 6.6)
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Vocabulary-matrix optimizer varied; lr selected on seed 100, mean ± sd over seeds 0–2",
                 fontsize=10.5)
    fig.tight_layout()
    out = os.path.join(OUT, "symmetry_lm_benchmark.png")
    fig.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "containment"
    if mode == "containment":
        fig_containment(float(sys.argv[2]) if len(sys.argv) > 2 else 0.02)
    elif mode == "sweep":
        sweep(sys.argv[2:] or None)
    elif mode == "bench":
        # learning rates from the sweep, passed as name=lr pairs
        best = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in sys.argv[2:]}
        bench(best)
    elif mode == "bench_cached":
        # name=lr pairs override BEST; the PSGD hyper-parameters come from HYPERS
        best = dict(BEST)
        best.update({kv.split("=")[0]: float(kv.split("=")[1]) for kv in sys.argv[2:]})
        bench_cached(best, HYPERS)
    elif mode == "plot_bench":
        plot_bench()
    elif mode == "heldout":
        heldout(sys.argv[2:] or None)
    elif mode == "heldout_summary":
        heldout_summary()
    elif mode == "plot_heldout":
        plot_heldout()
    else:
        raise SystemExit(f"unknown mode {mode}")
