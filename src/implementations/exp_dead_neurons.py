#!/usr/bin/env python3
"""Reviving dead ReLU^2 neurons with the right PSGD preconditioner.

Char-level GPT on tiny-shakespeare (2 layers, d=128, 4 heads, block 128; the
RMNP post's testbed) with ReLU^2 MLPs, x -> fc2(relu(fc1 x)^2).

Poor init: in every MLP a fraction FRAC of the hidden neurons start "quiet":
their fc1 row and fc2 column are scaled by S. Such a neuron's gradients are
O(S^2) relative to a healthy one's (fc1 row: 2 relu(h) (w2 . delta) x, both
factors O(S); fc2 column: delta relu(h)^2, O(S^2)), so it receives a tiny
gradient and, under an optimizer that keeps row energy proportional to the
gradient's, a tiny update: Aurora's definition of a dead neuron.

Arms (matrix params; embeddings / norms / head on AdamW, as in the RMNP post):
  adamw     elementwise AdamW on everything
  muon      Muon (NS5 polar of the Nesterov momentum)
  kron      psgd.py KronWhiten, default max_skew=1: on fc1 (512x128) and
            fc2 (128x512) the 512 neuron axis is the longer side, so it gets
            the DIAGONAL factor and the model axis the dense one (diag x dense)
  kron_inf  KronWhiten, max_skew=inf (dense x dense)
Each arm runs from the healthy init and from the poor init, same seed.

Logged every LOG_EVERY steps: val loss, and per MLP layer the residual write
energy of every neuron, c_i = E_tok[relu(h_i)^4] * ||fc2[:, i]||^2, on a fixed
val batch. A quiet neuron counts as revived when c_i exceeds 10% of the median
c over that layer's healthy neurons.

Modes:
  run ARM INIT LR SEED [key=val ...]   one run -> RUNDIR/<tag>.json
  sweep                                the full grid, parallel processes
  consolidate                          RUNDIR/*.json -> assets/images/dead_neurons_runs.json
"""
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "references", "external_sources", "tinyshakespeare.txt"))
RUNDIR = os.environ.get("DN_RUNDIR", os.path.join(HERE, "..", "..", "output", "dead_neurons"))
sys.path.insert(0, HERE)
DEV = os.environ.get("DN_DEV", "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(2)

BLOCK, BATCH, D, NH, NL = 128, 32, 128, 4, 2
STEPS = int(os.environ.get("DN_STEPS", 2500))
LOG_EVERY, VAL_BATCHES = int(os.environ.get("DN_LOG", 100)), 10
BETA, LR_ADAMW, WARMUP = 0.95, 3e-3, 100
FRAC = float(os.environ.get("DN_FRAC", 0.5))
S = float(os.environ.get("DN_S", 1e-2))
REVIVE = 0.1


def sched(t):
    return min(1.0, (t + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * t / STEPS))


text = open(DATA).read()
chars = sorted(set(text))
VOCAB = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
ntrain = int(0.95 * len(data))
train_data, val_data = data[:ntrain], data[ntrain:]


def get_batch(split, g):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - BLOCK - 1, (BATCH,), generator=g)
    x = torch.stack([src[i:i + BLOCK] for i in ix]).to(DEV)
    y = torch.stack([src[i + 1:i + BLOCK + 1] for i in ix]).to(DEV)
    return x, y


class GatedLeakReLU2(torch.autograd.Function):
    """Forward: exact relu(h)^2.  Backward: the exact derivative 2 relu(h) where h > 0, plus a straight-through
    slope alpha_i where h <= 0.  The slope is positive, so a dead neuron is pushed toward firing exactly when its
    output is wanted (-(fc2[:, i] . delta) > 0).  A leaky square max(h, a h)^2 would not do this: its negative branch
    a^2 h^2 grows as h -> -inf, so its gradient can push a dead neuron deeper.  alpha_i is per neuron and nonzero
    only while the neuron is gated as dead."""
    @staticmethod
    def forward(ctx, h, alpha):
        ctx.save_for_backward(h, alpha)
        return F.relu(h).square()

    @staticmethod
    def backward(ctx, g):
        h, alpha = ctx.saved_tensors
        return g * torch.where(h > 0, 2 * h, alpha.to(h.dtype)), None


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.zeros(4 * D))      # fixed (not trained) pre-activation offset
        self.register_buffer("alpha", torch.zeros(4 * D))       # per-neuron backward leak slope
        self.register_buffer("rate", -torch.ones(4 * D))        # EMA of the firing rate on training batches (-1: unset)
        self.leak, self.eps, self.smooth, self.smode = 0.0, 1e-3, 0.0, "std"
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.fc1 = nn.Linear(D, 4 * D, bias=False)
        self.fc2 = nn.Linear(4 * D, D, bias=False)

    def mlp_hidden(self, x):
        u = self.ln2(x)
        if getattr(self, "aff", False):   # input augmented with 1: fc1's last column is the bias (Li 2018 affine form)
            u = torch.cat([u, torch.ones_like(u[..., :1])], dim=-1)
        return self.fc1(u) + self.offset

    def act(self, h):
        if (self.leak > 0 or self.smooth > 0) and torch.is_grad_enabled() and self.training:
            with torch.no_grad():
                r = (h > 0).float().mean(dim=(0, 1))
                self.rate.copy_(torch.where(self.rate < 0, r, 0.9 * self.rate + 0.1 * r))
                gate = (self.rate < self.eps).float()
                self.alpha.copy_(self.leak * gate)
            if self.smooth > 0:
                # randomized smoothing on gated (dead) neurons only: one random pre-activation shift per neuron per
                # step, sigma times the neuron's token std.  The gradient at the shifted point is an unbiased sample
                # of the gradient of the smoothed loss E_z L(h + sigma std z), which is nonzero for a dead neuron.
                with torch.no_grad():
                    z = torch.randn(h.shape[-1], device=h.device, dtype=h.dtype)
                    if self.smode == "gap":   # scale to the neuron's distance from firing, -max_tok h_i
                        scale = (-h.amax(dim=(0, 1))).clamp(min=0) + h.std(dim=(0, 1))
                    else:
                        scale = h.std(dim=(0, 1))
                    shift = gate * self.smooth * scale * z
                h = h + shift
            if self.leak > 0:
                return GatedLeakReLU2.apply(h, self.alpha)
        return F.relu(h).square()

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, NH, C // NH).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, C))
        a = self.act(self.mlp_hidden(x))
        if getattr(self, "gain", None) is not None:   # learnable per-neuron output gain (hyper gain=1)
            a = a * torch.exp(self.gain)
        return x + self.fc2(a)


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(BLOCK, D)
        self.blocks = nn.ModuleList([Block() for _ in range(NL)])
        self.lnf = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, bias=False)

    def forward(self, x, y=None):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            h = b(h)
        logits = self.head(self.lnf(h))
        return logits if y is None else F.cross_entropy(logits.view(-1, VOCAB), y.view(-1))

    def split_params(self):
        mats = [p for b in self.blocks for p in (b.qkv.weight, b.proj.weight, b.fc1.weight, b.fc2.weight)]
        ids = {id(p) for p in mats}
        return mats, [p for p in self.parameters() if id(p) not in ids]


def make_model(seed, init):
    torch.manual_seed(1234 + seed)
    m = GPT()
    quiet = []
    g = torch.Generator().manual_seed(77 + seed)
    for b in m.blocks:
        q = torch.randperm(4 * D, generator=g)[: int(FRAC * 4 * D)].sort().values
        quiet.append(q)
        if init == "dead":
            pass        # offsets set below, once the model is on the device
        if init == "poor":
            with torch.no_grad():
                b.fc1.weight[q, :] *= S
                b.fc2.weight[:, q] *= S
    m = m.to(DEV)
    if init == "dead":
        # exactly dead: a fixed offset -2 max_tok |h_i| on a training batch, so h_i < 0 on every token and both the
        # fc1 row's and the fc2 column's gradients are exactly zero.  Only the matrices can revive the neuron.
        with torch.no_grad():
            x, _ = get_batch("train", torch.Generator().manual_seed(5150 + seed))
            h = m.tok(x) + m.pos(torch.arange(x.shape[1], device=x.device))
            for b, q in zip(m.blocks, quiet):
                hid = b.mlp_hidden(h + b.proj(_attn(b, h)))
                b.offset[q.to(DEV)] = -2.0 * hid.abs().amax(dim=(0, 1))[q.to(DEV)]
                h = b(h)
    return m, quiet


@torch.no_grad()
def neuron_energy(model, x=None):
    """Per layer: c_i = E_tok[relu(h_i)^4] ||fc2[:, i]||^2 on a fixed val batch (or on the batch x)."""
    if x is None:
        x, _ = get_batch("val", torch.Generator().manual_seed(4242))
    h = model.tok(x) + model.pos(torch.arange(x.shape[1], device=x.device))
    out = []
    for b in model.blocks:
        hid = b.mlp_hidden(h + b.proj(_attn(b, h)))
        a4 = F.relu(hid).pow(4).mean(dim=(0, 1))
        out.append((a4 * b.fc2.weight.pow(2).sum(0)).float().cpu().numpy())
        h = b(h)
    return out


@torch.no_grad()
def act_stats(model, quiet):
    """Per layer, on a fixed val batch: how evenly the MLP neurons 'speak'.
    a_i = relu(h_i)^2 (the activation fed to fc2); r_i = RMS_tok a_i (neuron loudness);
    o_i = r_i ||fc2[:, i]|| (loudness after the output weights, what the residual stream hears)."""
    x, _ = get_batch("val", torch.Generator().manual_seed(4242))
    h = model.tok(x) + model.pos(torch.arange(x.shape[1], device=x.device))
    out = []
    for b, q in zip(model.blocks, quiet):
        hid = b.mlp_hidden(h + b.proj(_attn(b, h)))
        a = F.relu(hid).square().float()
        r = a.pow(2).mean(dim=(0, 1)).sqrt().cpu().numpy()
        o = r * b.fc2.weight.float().norm(dim=0).cpu().numpy()
        fire = (hid > 0).float().mean(dim=(0, 1)).cpu().numpy()
        af = a.flatten()
        rms_all = float(af.pow(2).mean().sqrt())
        peak = float(af.max())
        m2 = af.pow(2).mean(); m4 = af.pow(4).mean()
        def spread(v):
            med = float(np.median(v)); alive = v > 1e-3 * max(med, 1e-30)
            lv = np.log10(np.maximum(v, 1e-30))
            return dict(silent=float(np.mean(v < 0.1 * med)) if med > 0 else 1.0,
                        dead=float(np.mean(~alive)),
                        max_over_med=float(v.max() / max(med, 1e-30)),
                        p99_over_p50=float(np.percentile(v, 99) / max(med, 1e-30)),
                        p50_over_p10=float(med / max(np.percentile(v, 10), 1e-30)),
                        std_log10=float(lv[alive].std()) if alive.any() else 0.0,
                        cv=float(v.std() / max(v.mean(), 1e-30)))
        out.append(dict(loud=spread(r), out=spread(o),
                        fire_med=float(np.median(fire)), fire_frac_lt1e3=float(np.mean(fire < 1e-3)),
                        crest=peak / max(rms_all, 1e-30), kurt=float(m4 / max(m2 * m2, 1e-30)),
                        r=r.tolist(), o=o.tolist(), fire=fire.tolist(),
                        quiet=q.tolist()))
        h = b(h)
    return out


@torch.no_grad()
def weight_stats(model):
    """Per 2-D matrix: kurtosis and crest (max|w| / rms) of the whole matrix, the p90/p10 spread of row and
    column norms, and the mean over rows of each row's own crest (what per-row scaling still has to cover)."""
    out = {}
    names = {id(p): n for n, p in model.named_parameters()}
    for p in model.parameters():
        if p.ndim != 2:
            continue
        w = p.detach().float().cpu()
        m2 = w.pow(2).mean(); m4 = w.pow(4).mean()
        rn, cn = w.norm(dim=1).numpy(), w.norm(dim=0).numpy()
        rrms = w.pow(2).mean(dim=1).sqrt().clamp(min=1e-30)
        out[names[id(p)]] = dict(kurt=float(m4 / m2 / m2), crest=float(w.abs().max() / m2.sqrt()),
                                 row_spread=float(np.percentile(rn, 90) / max(np.percentile(rn, 10), 1e-30)),
                                 col_spread=float(np.percentile(cn, 90) / max(np.percentile(cn, 10), 1e-30)),
                                 row_crest=float((w.abs().amax(dim=1) / rrms).mean()),
                                 row_kurt=float((w.pow(4).mean(dim=1) / rrms.pow(4)).mean()))
    return out


def _attn(b, x):
    B, T, C = x.shape
    q, k, v = b.qkv(b.ln1(x)).split(D, dim=2)
    q, k, v = (t.view(B, T, NH, C // NH).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, C)


@torch.no_grad()
def val_loss(model):
    g = torch.Generator().manual_seed(999)
    model.eval()
    v = float(np.mean([model(*get_batch("val", g)).item() for _ in range(VAL_BATCHES)]))
    model.train()
    return v


def ns5(G):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


def stats(model, quiet):
    e = neuron_energy(model)
    rows = []
    for l, (c, q) in enumerate(zip(e, quiet)):
        qn = q.numpy()
        mask = np.zeros(c.size, bool)
        mask[qn] = True
        ref = float(np.median(c[~mask]))
        W1 = model.blocks[l].fc1.weight.detach().float().cpu().numpy()
        rn = np.linalg.norm(W1, axis=1)
        rows.append(dict(revived=float(np.mean(c[mask] > REVIVE * ref)),
                         fire_rate=float(model.blocks[l].rate[q.to(model.blocks[l].rate.device)].mean()),
                         energy_ratio=float(np.median(c[mask]) / max(ref, 1e-30)),
                         rownorm_ratio=float(np.median(rn[mask]) / np.median(rn[~mask])),
                         healthy_alive=float(np.mean(c[~mask] > REVIVE * ref))))
    return rows


def make_ball(model, hyper):
    """Per-neuron spheres for the MLP, applied after every step.
    ball=row:   ||fc1[i, :]|| = R           (plain per-row hyperball on the neuron's input weights)
    ball=sigma: ||Sigma_x^(1/2) fc1[i, :]|| = R  (sphere in the metric of the fc1 input covariance, an EMA over
                training batches): every neuron's pre-activation has the same variance, i.e. equal loudness
    ballout=1:  ||fc2[:, i]|| = R'          (neuron's output weights, so output loudness r_i ||fc2[:, i]|| is equal too)
    R, R' = 75th percentile of the norms at the first projection (so poor-init quiet rows are lifted to healthy size)."""
    mode, out_cols = str(hyper.get("ball", "")), int(hyper.get("ballout", 0))
    attn = str(hyper.get("attn", ""))
    if not mode and not out_cols and not attn:
        return lambda: None
    st_attn = {"S": [None] * NL}
    if attn:
        for l, b in enumerate(model.blocks):
            def ahook(mod, inp, out, l=l):
                if not (mod.training and torch.is_grad_enabled()):
                    return
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                C = x.T @ x / x.shape[0]
                st_attn["S"][l] = C if st_attn["S"][l] is None else 0.99 * st_attn["S"][l] + 0.01 * C
            b.qkv.register_forward_hook(ahook)
    st = {"S": [None] * NL, "G": [None] * NL, "r_in": [None] * NL, "r_out": [None] * NL}
    if mode == "ssink":
        # backward metric: Gamma = EMA of g_h g_h^T, g_h = dL/d(fc1 output) (the other K-FAC factor)
        for l, b in enumerate(model.blocks):
            def bhook(mod, gin, gout, l=l):
                g = gout[0].detach().reshape(-1, gout[0].shape[-1]).float()
                C = g.T @ g / g.shape[0]
                C = C / C.diagonal().mean().clamp(min=1e-30)          # only its shape matters (columns are equalised)
                st["G"][l] = C if st["G"][l] is None else 0.99 * st["G"][l] + 0.01 * C
            b.fc1.register_full_backward_hook(bhook)
    if mode in ("sigma", "ssink", "csigma", "sortho"):
        for l, b in enumerate(model.blocks):
            def hook(mod, inp, out, l=l):
                if not (mod.training and torch.is_grad_enabled()):
                    return
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                C = x.T @ x / x.shape[0]
                st["S"][l] = C if st["S"][l] is None else 0.99 * st["S"][l] + 0.01 * C
            b.fc1.register_forward_hook(hook)

    @torch.no_grad()
    def project():
        for l, b in enumerate(model.blocks):
            if mode:
                W = b.fc1.weight
                if mode == "ssink":
                    # Sigma-Sinkhorn: diagonal row and column scalings (both pure gauge: fc2 absorbs rows, ln2's gain
                    # absorbs columns) such that every neuron has the same forward energy w_i^T Sigma w_i = R^2
                    # (equal loudness) and every input coordinate receives the same backward energy
                    # W[:, j]^T Gamma W[:, j] (balanced gradient flow into the residual stream).
                    if st["S"][l] is None or st["G"][l] is None:
                        continue
                    S, G = st["S"][l], st["G"][l]
                    Wf = W.float()
                    if st["r_in"][l] is None:
                        st["r_in"][l] = torch.quantile(((Wf @ S) * Wf).sum(1).clamp(min=1e-30).sqrt(), 0.75)
                    R = st["r_in"][l]
                    for _ in range(int(hyper.get("sk", 10))):
                        c = ((G @ Wf) * Wf).sum(0).clamp(min=1e-30).sqrt()
                        Wf = Wf * (c.log().mean().exp() / c)          # equal column Gamma-norms (level left free)
                        rn = ((Wf @ S) * Wf).sum(1).clamp(min=1e-30).sqrt()
                        Wf = Wf * (R / rn)[:, None]                    # exact row Sigma-norms
                    W.copy_(Wf.to(W.dtype))
                    n = None
                elif mode == "double":
                    # doubly hyperball: equal row norms AND equal column norms (Sinkhorn on W∘W, warm-started from
                    # the previous step's iterate so a few sweeps suffice).  m R^2 = n C^2 fixes the column radius.
                    if st["r_in"][l] is None:
                        st["r_in"][l] = torch.quantile(W.norm(dim=1), 0.75)
                    R = st["r_in"][l]
                    C = R * (W.shape[0] / W.shape[1]) ** 0.5
                    for _ in range(int(hyper.get("sk", 10))):
                        W.mul_(C / W.norm(dim=0, keepdim=True).clamp(min=1e-30))
                        W.mul_(R / W.norm(dim=1, keepdim=True).clamp(min=1e-30))
                    n = None
                elif mode == "row":
                    n = W.norm(dim=1, keepdim=True)
                elif mode in ("ortho", "sortho"):
                    # NOT a gauge (control): all singular values of W (ortho) or of W Sigma^(1/2) (sortho) equal,
                    # i.e. the dense-dense operator-scaling slice, which for an MLP with an elementwise nonlinearity
                    # between fc1 and fc2 constrains the function class.
                    Wf = W.float()
                    if mode == "sortho":
                        if st["S"][l] is None:
                            continue
                        ev, U = torch.linalg.eigh(st["S"][l])
                        ev = ev.clamp(min=1e-8 * ev.max())
                        Sh, Shi = (U * ev.sqrt()) @ U.T, (U / ev.sqrt()) @ U.T
                        Wf = Wf @ Sh
                    if st["r_in"][l] is None:
                        st["r_in"][l] = Wf.norm() / min(Wf.shape) ** 0.5     # keep the Frobenius norm
                    Uw, _, Vh = torch.linalg.svd(Wf, full_matrices=False)
                    Wf = st["r_in"][l] * (Uw @ Vh)
                    if mode == "sortho":
                        Wf = Wf @ Shi
                    W.copy_(Wf.to(W.dtype))
                    n = None
                elif mode == "csigma":
                    # centred Sigma sphere (needs aff=1): Var(h_i) = w_i^T Cov(x) w_i, Cov from the augmented second
                    # moment (its last row/column is E x); the whole row, bias included, is rescaled (pure gauge).
                    if st["S"][l] is None:
                        continue
                    S = st["S"][l]
                    m = S[:-1, -1]
                    Cov = S[:-1, :-1] - torch.outer(m, m)
                    Wx = W[:, :-1].float()
                    n = ((Wx @ Cov) * Wx).sum(1, keepdim=True).clamp(min=1e-30).sqrt()
                else:
                    if st["S"][l] is None:
                        continue
                    n = ((W.float() @ st["S"][l]) * W.float()).sum(1, keepdim=True).clamp(min=1e-30).sqrt()
                if n is not None:
                    if st["r_in"][l] is None:
                        st["r_in"][l] = torch.quantile(n.flatten(), 0.75)
                    c = (st["r_in"][l] / n.clamp(min=1e-30)).to(W.dtype)
                    W.mul_(c)
                    project.row_scale[l] = c.flatten()
            if attn:
                attn_gauge(b, attn, st_attn["S"][l])
            if out_cols:
                V = b.fc2.weight
                c = V.norm(dim=0, keepdim=True)
                if st["r_out"][l] is None:
                    st["r_out"][l] = torch.quantile(c.flatten(), 0.75)
                V.mul_(st["r_out"][l] / c.clamp(min=1e-30))
    project.row_scale = [None] * NL
    return project


def transport_kron_rows(kron, mats, model, row_scale):
    """Gauge-covariant optimizer state for a row rescaling w_i -> c_i w_i of fc1: the row's gradient scales by
    1/c_i, so momentum rows are divided by c_i, and the left (neuron-axis) preconditioner P = Q^T Q must go to
    D_c P D_c for the update to scale by c_i (diagonal Q: Q_ii *= c_i; dense: Q <- (D_c Q^2 D_c)^(1/2))."""
    ids = {id(p): k for k, p in enumerate(mats)}
    for l, b in enumerate(model.blocks):
        c = row_scale[l]
        if c is None:
            continue
        k = ids[id(b.fc1.weight)]
        Q = kron._QLs_exprs[k][0][0][0]
        if Q.dim() == 1:
            Q.mul_(c)
        else:
            P = c[:, None] * (Q.T @ Q) * c[None, :]
            ev, U = torch.linalg.eigh(0.5 * (P + P.T))
            Q.copy_((U * ev.clamp(min=0).sqrt()) @ U.T)
        if kron._ms is not None:
            kron._ms[k].div_(c[:, None])
        row_scale[l] = None


def _spd_pow(G, p):
    ev, U = torch.linalg.eigh(0.5 * (G + G.T))
    ev = ev.clamp(min=1e-10 * ev.abs().max().clamp(min=1e-30))
    return (U * ev.pow(p)) @ U.T


def _balance(Gq, Gk):
    """A with A Gq A^T = A^-T Gk A^-1 (both equal to Gq # Gk-type balanced Gram): A = X^(1/2),
    X = Gq^(-1/2) (Gq^(1/2) Gk Gq^(1/2))^(1/2) Gq^(-1/2), the solution of X Gq X = Gk."""
    dt, dev = Gq.dtype, Gq.device
    Gq, Gk = Gq.cpu().double(), Gk.cpu().double()          # float64 (on CPU): the Grams can be ill-conditioned
    h, hi = _spd_pow(Gq, 0.5), _spd_pow(Gq, -0.5)
    X = hi @ _spd_pow(h @ Gk @ h, 0.5) @ hi
    return _spd_pow(X, 0.5).to(dev, dt), _spd_pow(X, -0.5).to(dev, dt)


def _continuous_eigvecs(G):
    """Eigenvectors of G with columns permuted and signed to be as close to the identity as possible."""
    _, U = torch.linalg.eigh(0.5 * (G + G.T).cpu().double())
    n = U.shape[0]
    order, used = [0] * n, set()
    for j in sorted(range(n), key=lambda j: -U[:, j].abs().max().item()):
        cand = [i for i in torch.argsort(-U[:, j].abs()).tolist() if i not in used]
        order[cand[0]] = j
        used.add(cand[0])
    U = U[:, order]
    U = U * torch.sign(torch.diagonal(U)).clamp(min=0).mul(2).sub(1)
    return U.to(G.device, G.dtype)


@torch.no_grad()
def attn_gauge(b, kind, S):
    """Per-head gauge slices of attention (pure gauge: the function is unchanged up to the projection).
    QK: scores use Q_h^T K_h, invariant under Q_h -> A Q_h, K_h -> A^-T K_h, A in GL(d_h).
    VO: W_o,h V_h invariant under V_h -> B V_h, W_o,h -> W_o,h B^-1.
    bal:     Euclidean balanced, Q Q^T = K K^T and V V^T = W_o^T W_o (minimum ||Q||^2+||K||^2 on the orbit)
    sbal:    Sigma-balanced, E[q q^T] = E[k k^T] and E[v v^T] = W_o^T W_o (minimum E||q||^2 + E||k||^2)
    sbalrot: sbal, then the residual O(d_h) is fixed by rotating to the eigenbasis of E[q q^T] (E[v v^T]):
             decorrelated, mutually Sigma-orthogonal query/key (value) channels -- the dense-dense slice
    qortho:  NOT a gauge (control): Q_h alone set to equal singular values, K_h untouched."""
    if kind in ("sbal", "sbalrot") and S is None:
        return
    W, O = b.qkv.weight, b.proj.weight
    dh = D // NH
    M = S if kind in ("sbal", "sbalrot") else torch.eye(D, device=W.device)
    for h in range(NH):
        iq, ik, iv = (slice(o * D + h * dh, o * D + (h + 1) * dh) for o in range(3))
        Q, K, V, Oh = W[iq].float(), W[ik].float(), W[iv].float(), O[:, h * dh:(h + 1) * dh].float()
        if kind == "qortho":
            U, sv, Vh = torch.linalg.svd(Q, full_matrices=False)
            W[iq] = (sv.pow(2).mean().sqrt() * (U @ Vh)).to(W.dtype)
            continue
        A, Ai = _balance(Q @ M @ Q.T, K @ M @ K.T)
        Q, K = A @ Q, Ai @ K                       # A^-T = A^-1 (A symmetric)
        B, Bi = _balance(V @ M @ V.T, Oh.T @ Oh)
        V, Oh = B @ V, Oh @ Bi
        if kind == "sbalrot":
            # rotate to the eigenbasis, continuously: once on the slice the Gram is already diagonal and U is a
            # signed permutation; undo it so the coordinates (and the optimizer state that lives in them) stay put
            Uq = _continuous_eigvecs(Q @ M @ Q.T)
            Q, K = Uq.T @ Q, Uq.T @ K
            Uv = _continuous_eigvecs(V @ M @ V.T)
            V, Oh = Uv.T @ V, Oh @ Uv
        W[iq], W[ik], W[iv] = Q.to(W.dtype), K.to(W.dtype), V.to(W.dtype)
        O[:, h * dh:(h + 1) * dh] = Oh.to(O.dtype)


def run(arm, init, lr, seed, hyper):
    model, quiet = make_model(seed, init)
    for b in model.blocks:
        b.leak = float(hyper.get("leak", 0.0))
        b.eps = float(hyper.get("eps", 1e-3))
        b.smooth = float(hyper.get("smooth", 0.0))
        b.smode = str(hyper.get("smode", "std"))
        if int(hyper.get("aff", 0)):
            W = b.fc1.weight.detach()
            b.fc1 = nn.Linear(D + 1, 4 * D, bias=False).to(W.device)
            with torch.no_grad():
                b.fc1.weight.copy_(torch.cat([W, torch.zeros_like(W[:, :1])], dim=1))
            b.aff = True
        if int(hyper.get("gain", 0)):
            b.gain = nn.Parameter(torch.zeros(4 * D, device=b.fc1.weight.device))
        if int(hyper.get("bias", 0)):   # learnable pre-activation offset (trained by AdamW with the other vectors)
            off = b.offset.detach().clone()
            del b._buffers["offset"]
            b.offset = nn.Parameter(off)
    mats, rest = model.split_params()
    ball = make_ball(model, hyper)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(10_000 + seed)
    log = []

    extra = {}

    def record(t):
        e = dict(step=t, val=val_loss(model), layers=stats(model, quiet))
        if t == STEPS - 1 and os.environ.get("DN_ACT", "0") == "1":
            e["act"] = act_stats(model, quiet)
            e["weights"] = weight_stats(model)
            if os.environ.get("DN_SAVE"):
                os.makedirs(os.environ["DN_SAVE"], exist_ok=True)
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                           os.path.join(os.environ["DN_SAVE"], tag(arm, init, lr, seed, hyper) + ".pt"))
        if "health" in extra:
            e["H_frac"] = [float(h.float().mean()) for h in extra["health"]["H"]]
            e["H_true_quiet"] = [float(h[q.to(h.device)].float().mean()) for h, q in zip(extra["health"]["H"], quiet)]
        log.append(e)

    if arm == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        for t in range(STEPS):
            for grp in opt.param_groups:
                grp["lr"] = lr * sched(t)
            loss = model(*get_batch("train", g))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ball()
            if t % LOG_EVERY == 0 or t == STEPS - 1:
                record(t)
        return log

    adam = torch.optim.AdamW(rest, lr=LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
    if arm in ("kron", "kron_inf", "kron_grow", "kron_boost", "kron_smooth", "kron_block", "kron_health", "kron_tri"):
        import psgd as li_psgd
        stash = {}

        def closure():
            loss = model(*get_batch("train", g))
            stash["ag"] = torch.autograd.grad(loss, rest, retain_graph=True)
            return loss
        kron = li_psgd.KronWhiten(mats, preconditioner_max_size=float("inf"),
                                  preconditioner_max_skew=float("inf") if arm in ("kron_inf", "kron_boost", "kron_smooth", "kron_block", "kron_health", "kron_tri") else 1.0,
                                  preconditioner_init_scale=hyper.get("init_scale", 1.0),
                                  lr_preconditioner=hyper.get("lr_precond", 0.5 if arm == "kron_inf" else 1.0),
                                  grad_clip_max_amp=1.0, damping=hyper.get("damping", 1e-9), dQ="Q0.5EQ1.5",
                                  lr_params=lr, momentum=BETA, whiten_grad=False)
        if arm == "kron_boost":
            install_diag_boost(kron, hyper.get("boost", 1.0))
        if arm == "kron_smooth":
            ramp = install_smooth_growth(kron)
            r0, r1 = float(hyper.get("r0", 0)), float(hyper.get("r1", 500))
        if arm == "kron_block":
            chain = install_block_chain(kron)
            t0, dt = int(hyper.get("t0", 100)), int(hyper.get("dt", 50))
        gh = torch.Generator().manual_seed(999 + seed)
        if arm == "kron_tri":
            tri = install_tri_chain(kron, model, int(hyper.get("K1", 100)), int(hyper.get("K2", 600)),
                                    hyper.get("order", "healthy_first"))
        if arm == "kron_health":
            health = install_health_chain(kron, model, ramp=float(hyper.get("R", 0)))
            extra["health"] = health
            tau, every = float(hyper.get("tau", 0.1)), int(hyper.get("every", 50))
            gh = torch.Generator().manual_seed(999 + seed)
        grow = int(hyper.get("grow", 300))
        for t in range(STEPS):
            if arm == "kron_health":
                health["t"] = t
                if t % every == 0:
                    health["refresh"](get_batch("train", gh)[0], tau)
                health["reweight"]()
            if arm == "kron_tri":
                tri["t"] = t
                if t == tri["K1"]:
                    tri["order"](get_batch("train", gh)[0])
            if arm == "kron_block":
                chain["level"] = 0 if t < t0 else 1 + (t - t0) // dt
            if arm == "kron_smooth":
                ramp["lam"] = min(1.0, max(0.0, (t - r0) / max(r1 - r0, 1.0)))
            if arm == "kron_grow" and t == grow:
                grow_to_dense(kron)
            kron.lr_params = lr * sched(t)
            for grp in adam.param_groups:
                grp["lr"] = LR_ADAMW * sched(t)
            kron.step(closure)
            for p, gr in zip(rest, stash["ag"]):
                p.grad = gr
            adam.step()
            ball()
            if int(hyper.get("tr", 0)):
                transport_kron_rows(kron, mats, model, ball.row_scale)
            adam.zero_grad(set_to_none=True)
            if t % LOG_EVERY == 0 or t == STEPS - 1:
                record(t)
        return log

    if arm in ("plus_diag", "plus_scalar", "plus_li"):   # psgd_plus: same fitter, only the neuron-axis factor type changes
        import psgd_plus as pp
        stash = {}

        def closure():
            loss = model(*get_batch("train", g))
            stash["ag"] = torch.autograd.grad(loss, rest, retain_graph=True)
            return loss
        nt = "scalar" if arm == "plus_scalar" else "diag"
        opts = {}
        for b in model.blocks:
            opts[id(b.fc1.weight)] = pp.PlusOptions(factor_types=[nt, str(hyper.get("grp", "dense")) if arm == "plus_li" else "dense"])
            opts[id(b.fc2.weight)] = pp.PlusOptions(factor_types=["dense", nt])
            for w in (b.qkv.weight, b.proj.weight):
                opts[id(w)] = pp.PlusOptions(factor_types=pp.default_factor_types(w.shape, max_skew=1.0))
        kron = pp.KronWhitenPlus(mats, opts, preconditioner_init_scale=hyper.get("init_scale", 1.0),
                                 preconditioner_max_skew=1.0, lr_preconditioner=hyper.get("lr_precond", 1.0),
                                 grad_clip_max_amp=1.0, damping=hyper.get("damping", 1e-9),
                                 lr_params=lr, momentum=BETA, whiten_grad=False)
        for t in range(STEPS):
            kron.lr_params = lr * sched(t)
            for grp in adam.param_groups:
                grp["lr"] = LR_ADAMW * sched(t)
            kron.step(closure)
            for p, gr in zip(rest, stash["ag"]):
                p.grad = gr
            adam.step()
            ball()
            adam.zero_grad(set_to_none=True)
            if t % LOG_EVERY == 0 or t == STEPS - 1:
                record(t)
        return log

    assert arm in ("muon", "muon_svd")
    bufs = [torch.zeros_like(p) for p in mats]
    for t in range(STEPS):
        for grp in adam.param_groups:
            grp["lr"] = LR_ADAMW * sched(t)
        loss = model(*get_batch("train", g))
        adam.zero_grad(set_to_none=True)
        for p in mats:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            for p, buf in zip(mats, bufs):
                buf.mul_(BETA).add_(p.grad, alpha=1 - BETA)
                sig = buf.mul(BETA).add(p.grad, alpha=1 - BETA)   # Nesterov
                if arm == "muon":
                    O = ns5(sig)   # the RMNP post's Muon (lr 0.03 tuned there)
                else:              # exact polar factor (no NS5 gain ceiling near zero)
                    U, _, Vh = torch.linalg.svd(sig.float().cpu(), full_matrices=False)
                    O = (U @ Vh).to(sig.device, sig.dtype)
                p.sub_(lr * sched(t) * O)
            adam.step()
            ball()
        if t % LOG_EVERY == 0 or t == STEPS - 1:
            record(t)
    return log


def install_health_chain(kron, model, ramp=0.0):
    """Neuron-axis factors live in the subgroup GL(H) x Diag(Q): dense on the healthy neurons H, diagonal on the
    quiet ones Q, no coupling between the two sets.  The step is E projected onto that subalgebra, X = M_H * E with
    M_H = (1_H 1_H^T) OR I.  A quiet neuron graduates into H once its write energy c_i (invariant under the
    neuron's (c, c^-2) rescaling) exceeds tau * mean_j c_j on a training batch; H only grows, so the run moves up
    a chain of nested subgroups, each an exact embedding of the last (a graduating row/column of Q is already zero
    off the diagonal).  H = all neurons is dense PSGD; H = empty is diagonal PSGD.  Attention matrices: dense.
    The set H is measured, never read from the experiment's list of quiet neurons."""
    import psgd as li_psgd
    n = model.blocks[0].fc1.weight.shape[0]
    dev = model.blocks[0].fc1.weight.device
    H = [torch.zeros(n, dtype=torch.bool, device=dev) for _ in model.blocks]
    where = {}   # id(QL) -> (layer, factor index on the neuron axis)
    for (QL, _), p in zip(kron._QLs_exprs, kron._params_with_grad):
        for l, b in enumerate(model.blocks):
            if p is b.fc1.weight:
                where[id(QL)] = (l, 0)
            elif p is b.fc2.weight:
                where[id(QL)] = (l, 1)
    eye = torch.eye(n, dtype=torch.bool, device=dev)
    born = [torch.full((n,), float("inf"), device=dev) for _ in model.blocks]   # graduation step per neuron
    state = {"H": H, "masks": [None] * len(H), "t": 0}

    @torch.no_grad()
    def refresh(x, tau):
        for l, c in enumerate(neuron_energy(model, x)):
            c = torch.as_tensor(c, device=dev)
            new = (c > tau * c.mean()) & ~H[l]
            born[l][new] = float(state["t"])
            H[l] |= new

    @torch.no_grad()
    def reweight():
        # W_ij = min(a_i, a_j) off the diagonal, 1 on it, a_i = clamp((t - born_i)/ramp, 0, 1); 0 for quiet neurons.
        # min(a_i, a_j) is a PSD kernel and adding a nonnegative diagonal keeps it PSD, so W * term1 is PSD
        # (Schur product theorem) and the spectral-norm bound below is valid.  ramp = 0: W is the 0/1 mask M_H.
        for l in range(len(H)):
            if not H[l].any():
                state["masks"][l] = None if state["t"] == 0 else eye.float()
                continue
            if ramp <= 0:
                a = H[l].float()
            else:
                a = ((state["t"] - born[l]) / ramp).clamp(0, 1)
                a[~H[l]] = 0.0
            W = torch.minimum(a[:, None], a[None, :])
            W.fill_diagonal_(1.0)
            state["masks"][l] = W
    state["refresh"], state["reweight"] = refresh, reweight

    def upd(QL, exprs, G, lr=0.1, betaL=0.9, damping=1e-9):
        Q, L = QL
        exprP, exprGs = exprs
        total_numel = G.numel()
        Pg = exprP(*[q.conj() for q in Q], *Q, G + damping * torch.randn_like(G))
        lay, ax = where.get(id(QL), (None, None))
        for i, q in enumerate(Q):
            term1 = exprGs[i](Pg, Pg.conj())
            if q.dim() < 2:
                term2 = total_numel / q.numel()
                ell = torch.max(torch.real(term1)) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                q.mul_(1 - lr / L[i] * (term1 - term2))
                continue
            term2 = total_numel / q.shape[0]
            T = term1 * state["masks"][lay] if (i == ax and state["masks"][lay] is not None) else term1
            ell = li_psgd.norm_lower_bound_spd(T) + term2
            L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
            q.sub_(lr / L[i] * (T @ q - term2 * q))
            li_psgd.procrustes_step(q)
        if torch.rand([]) < 0.01:
            li_psgd.balance_kron_precond(Q)
    kron._update_precond = upd
    return state


def install_tri_chain(kron, model, K1, K2, order="healthy_first"):
    """Chain Diag < Borel_pi < GL(n) on each neuron-axis factor.  Steps [0, K1): diagonal (psgd.py's update);
    [K1, K2): upper-triangular in a neuron order pi fixed at K1 (by write energy, healthy first or quiet first,
    or by index), with Li's triangular rule Q <- Q - lr/L triu_pi(E) Q and no Procrustes step (a rotation would
    leave the group); from K2: dense (psgd.py's Q0.5EQ1.5).  Each group contains the previous one, so both switches
    are exact embeddings.  The set {Q : Q_ij = 0 unless pi(i) <= pi(j)} is a conjugate P_pi^T B P_pi of the Borel
    group B, closed under products and inverses."""
    import psgd as li_psgd
    n = model.blocks[0].fc1.weight.shape[0]
    dev = model.blocks[0].fc1.weight.device
    where = {}
    for (QL, _), p in zip(kron._QLs_exprs, kron._params_with_grad):
        for l, b in enumerate(model.blocks):
            if p is b.fc1.weight:
                where[id(QL)] = (l, 0)
            elif p is b.fc2.weight:
                where[id(QL)] = (l, 1)
    state = {"t": 0, "K1": K1, "K2": K2, "tri": [None] * len(model.blocks)}

    @torch.no_grad()
    def set_order(x):
        for l, c in enumerate(neuron_energy(model, x)):
            c = torch.as_tensor(c, device=dev)
            if order == "index":
                rank = torch.arange(n, device=dev)
            else:
                idx = torch.argsort(c, descending=(order == "healthy_first"))
                rank = torch.empty(n, dtype=torch.long, device=dev)
                rank[idx] = torch.arange(n, device=dev)
            state["tri"][l] = (rank[:, None] <= rank[None, :]).float()
    state["order"] = set_order

    def upd(QL, exprs, G, lr=0.1, betaL=0.9, damping=1e-9):
        Q, L = QL
        exprP, exprGs = exprs
        total_numel = G.numel()
        Pg = exprP(*[q.conj() for q in Q], *Q, G + damping * torch.randn_like(G))
        lay, ax = where.get(id(QL), (None, None))
        t = state["t"]
        for i, q in enumerate(Q):
            term1 = exprGs[i](Pg, Pg.conj())
            if q.dim() < 2:
                term2 = total_numel / q.numel()
                ell = torch.max(torch.real(term1)) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                q.mul_(1 - lr / L[i] * (term1 - term2))
                continue
            term2 = total_numel / q.shape[0]
            on_axis = i == ax
            if on_axis and t < K1:                                   # diagonal subgroup
                dg = torch.real(torch.diagonal(term1))
                ell = torch.max(dg) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                q.mul_((1 - lr / L[i] * (dg - term2))[:, None])
            elif on_axis and t < K2:                                 # triangular subgroup (Li's rule)
                ell = li_psgd.norm_lower_bound_spd(term1) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                E = term1 - term2 * torch.eye(q.shape[0], device=q.device, dtype=q.dtype)
                q.sub_(lr / L[i] * (state["tri"][lay] * E) @ q)
            else:                                                    # GL(n), psgd.py's Q0.5EQ1.5
                ell = li_psgd.norm_lower_bound_spd(term1) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                q.sub_(lr / L[i] * (term1 @ q - term2 * q))
                li_psgd.procrustes_step(q)
        if torch.rand([]) < 0.01:
            li_psgd.balance_kron_precond(Q)
    kron._update_precond = upd
    return state


def block_size(n, level):
    """Block size at a chain level: 1, 2, 4, ... while it divides n, then n.  Each block-diagonal group
    GL(b)^(n/b) is a closed subgroup of the next, so the chain diag = GL(1)^n < GL(2)^(n/2) < ... < GL(n) is nested."""
    b = 2 ** level
    return b if b < n and n % b == 0 else n


def install_block_chain(kron):
    """Grow each neuron-axis factor along the block-diagonal subgroup chain.  The Lie-algebra step is the projection
    of PSGD's E onto the block-diagonal subalgebra, X = M_b * E (M_b the 0/1 block mask); a block-diagonal Q times
    (I - mu X) stays block-diagonal, and so does the Procrustes rotation (its generator Q^T - Q is block-diagonal).
    The step normaliser is the spectral-norm bound of M_b * term1, a PSD matrix (principal blocks of a PSD matrix).
    level 0 (b = 1) is exactly psgd.py's diagonal update; b = n is exactly the dense one.  Blocks group contiguous
    neuron indices, which carry no meaning here (quiet neurons were chosen at random).  Returns a dict whose
    'level' the training loop sets each step."""
    import psgd as li_psgd
    chain = {"level": 0}
    masks = {}

    def mask(n, b, dev):
        k = (n, b, str(dev))
        if k not in masks:
            i = torch.arange(n, device=dev) // b
            masks[k] = (i[:, None] == i[None, :]).float()
        return masks[k]

    def upd(QL, exprs, G, lr=0.1, betaL=0.9, damping=1e-9):
        Q, L = QL
        exprP, exprGs = exprs
        total_numel = G.numel()
        Pg = exprP(*[q.conj() for q in Q], *Q, G + damping * torch.randn_like(G))
        long_side = max(G.shape) if G.dim() == 2 and G.shape[0] != G.shape[1] else None
        for i, q in enumerate(Q):
            term1 = exprGs[i](Pg, Pg.conj())
            if q.dim() < 2:
                term2 = total_numel / q.numel()
                ell = torch.max(torch.real(term1)) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                q.mul_(1 - lr / L[i] * (term1 - term2))
                continue
            n = q.shape[0]
            term2 = total_numel / n
            b = block_size(n, chain["level"]) if n == long_side else n
            T = term1 if b == n else term1 * mask(n, b, q.device)
            ell = li_psgd.norm_lower_bound_spd(T) + term2
            L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
            q.sub_(lr / L[i] * (T @ q - term2 * q))
            li_psgd.procrustes_step(q)
        if torch.rand([]) < 0.01:
            li_psgd.balance_kron_precond(Q)
    kron._update_precond = upd
    return chain


def install_smooth_growth(kron):
    """Grow each neuron-axis factor from the diagonal group to GL(n) continuously.  The Lie-algebra step is
    E_lam = Diag(E) + lam * Off(E), E = term1 - term2 I, with normaliser (1-lam) max diag(term1) + lam ||term1|| + term2.
    At lam = 0 a diagonal Q stays diagonal and the update is exactly psgd.py's diagonal one; at lam = 1 it is the
    dense one.  Only the factors that max_skew=1 would make diagonal (the long side of a rectangular matrix) ramp;
    the others are dense throughout.  Returns a dict whose 'lam' the training loop sets each step."""
    import psgd as li_psgd
    ramp = {"lam": 0.0}

    def upd(QL, exprs, G, lr=0.1, betaL=0.9, damping=1e-9):
        Q, L = QL
        exprP, exprGs = exprs
        total_numel = G.numel()
        Pg = exprP(*[q.conj() for q in Q], *Q, G + damping * torch.randn_like(G))
        long_side = max(G.shape) if G.dim() == 2 and G.shape[0] != G.shape[1] else None
        for i, q in enumerate(Q):
            term1 = exprGs[i](Pg, Pg.conj())
            if q.dim() < 2:
                term2 = total_numel / q.numel()
                ell = torch.max(torch.real(term1)) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                q.mul_(1 - lr / L[i] * (term1 - term2))
                continue
            term2 = total_numel / q.shape[0]
            lam = ramp["lam"] if q.shape[0] == long_side else 1.0
            if lam >= 1.0:
                E, ell = term1, li_psgd.norm_lower_bound_spd(term1)
            else:
                dg = torch.diagonal(term1)
                E = lam * term1 + (1 - lam) * torch.diag(dg)
                ell = (1 - lam) * torch.max(torch.real(dg)) + (lam * li_psgd.norm_lower_bound_spd(term1) if lam > 0 else 0.0)
            ell = ell + term2
            L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
            q.sub_(lr / L[i] * (E @ q - term2 * q))
            if lam > 0:
                li_psgd.procrustes_step(q)
        if torch.rand([]) < 0.01:
            li_psgd.balance_kron_precond(Q)
    kron._update_precond = upd
    return ramp


def install_diag_boost(kron, boost=1.0):
    """Dense factors keep their own step and add the diagonal factor's step on the same Lie-algebra
    element E = term1 - term2:  Q <- Q - lr/L E Q - boost lr/L_diag Q Diag(E)  (P = Q^T Q, so the right factor acts in neuron coordinates).  Q stays in GL(n)
    (the product of a diagonal and a dense group element); per-row gains move at the diagonal rate."""
    import psgd as li_psgd
    Ld = {}

    def upd(QL, exprs, G, lr=0.1, betaL=0.9, damping=1e-9):
        Q, L = QL
        exprP, exprGs = exprs
        total_numel = G.numel()
        Pg = exprP(*[q.conj() for q in Q], *Q, G + damping * torch.randn_like(G))
        for i, q in enumerate(Q):
            term1 = exprGs[i](Pg, Pg.conj())
            if q.dim() < 2:
                term2 = total_numel / q.numel()
                ell = torch.max(torch.real(term1)) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                q.mul_(1 - lr / L[i] * (term1 - term2))
            else:
                term2 = total_numel / q.shape[0]
                ell = li_psgd.norm_lower_bound_spd(term1) + term2
                L[i].copy_(torch.max(betaL * L[i] + (1 - betaL) * ell, ell))
                dg = torch.real(torch.diagonal(term1))
                k = (id(q), i)
                elld = torch.max(dg) + term2
                Ld[k] = torch.max(betaL * Ld.get(k, elld) + (1 - betaL) * elld, elld)
                q.sub_(lr / L[i] * (term1 @ q - term2 * q))
                q.sub_((boost * lr / Ld[k]) * (q * (dg - term2)[None, :]))   # Q <- Q (I - mu Diag E): P <- D P D in neuron coordinates
                li_psgd.procrustes_step(q)
        if torch.rand([]) < 0.01:
            li_psgd.balance_kron_precond(Q)
    kron._update_precond = upd


@torch.no_grad()
def grow_to_dense(kron):
    """Grow every diagonal Kronecker factor into the dense group: diag(q) embeds the diagonal
    subgroup in GL(n), so the preconditioner is unchanged at the switch and only the group the
    fit moves in gets larger. L (the normaliser state) and the momentum are carried over."""
    import psgd as li_psgd
    new = []
    for p, (QL, _) in zip(kron._params_with_grad, kron._QLs_exprs):
        Q, L = QL
        QLn, ex = li_psgd.init_kron(p.squeeze(), 1.0, float("inf"), float("inf"), kron._dQ)
        Qn, Ln = QLn
        for i, q in enumerate(Q):
            Qn[i].copy_(torch.diag(q) if q.dim() < 2 else q)
            Ln[i].copy_(L[i])
        new.append([[Qn, Ln], ex])
    kron._QLs_exprs = new


def tag(arm, init, lr, seed, hyper):
    h = "".join("_%s%s" % (k, v) for k, v in sorted(hyper.items()))
    x = ("_f%s" % FRAC if FRAC != 0.5 else "") + ("_S%s" % S if S != 1e-2 else "")
    return "%s_%s%s_lr%s%s_s%d" % (arm, init, x, lr, h, seed)


def main_run(argv):
    arm, init, lr, seed = argv[0], argv[1], float(argv[2]), int(argv[3])
    def val(v):
        try:
            return float(v)
        except ValueError:
            return v
    hyper = {k: val(v) for k, v in (a.split("=") for a in argv[4:])}
    os.makedirs(RUNDIR, exist_ok=True)
    tg = tag(arm, init, lr, seed, hyper)
    path = os.path.join(RUNDIR, tg + ".json")
    if os.path.exists(path):
        return
    t0 = time.time()
    log = run(arm, init, lr, seed, hyper)
    json.dump(dict(tag=tg, arm=arm, init=init, lr=lr, seed=seed, hyper=hyper, frac=FRAC, s=S, steps=STEPS,
                   log=log, wall=time.time() - t0), open(path, "w"))
    last = log[-1]
    print(tg, "val %.4f" % last["val"], "revived", [round(r["revived"], 3) for r in last["layers"]],
          "%.0fs" % (time.time() - t0), flush=True)


def mechanism(steps=600, every=10, seeds=(0, 1, 2)):
    """Why the dense neuron factor does not revive: on fc1 of layer 0, split the quiet rows' left-preconditioned
    momentum into the part from their own rows (P_qq M_q) and the part leaked from healthy rows (P_qh M_h).
    -> assets/images/dead_neurons_mechanism.json"""
    import psgd as li_psgd
    res = {}
    for arm in ("kron", "kron_inf"):
        for seed in seeds:
            model, quiet = make_model(seed, "poor")
            mats, rest = model.split_params()
            g = torch.Generator().manual_seed(seed)
            torch.manual_seed(10_000 + seed)
            kron = li_psgd.KronWhiten(mats, preconditioner_max_size=float("inf"),
                                      preconditioner_max_skew=1.0 if arm == "kron" else float("inf"),
                                      preconditioner_init_scale=1.0, lr_preconditioner=1.0, grad_clip_max_amp=1.0,
                                      damping=1e-9, dQ="Q0.5EQ1.5", lr_params=1.5e-3, momentum=BETA, whiten_grad=False)
            adam = torch.optim.AdamW(rest, lr=LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
            stash = {}

            def closure():
                loss = model(*get_batch("train", g))
                stash["ag"] = torch.autograd.grad(loss, rest, retain_graph=True)
                return loss
            msk = torch.zeros(4 * D, dtype=torch.bool, device=DEV)
            msk[quiet[0].to(DEV)] = True
            rows = []
            for t in range(steps):
                kron.lr_params = 1.5e-3 * sched(t)
                for grp in adam.param_groups:
                    grp["lr"] = LR_ADAMW * sched(t)
                kron.step(closure)
                for p, gr in zip(rest, stash["ag"]):
                    p.grad = gr
                adam.step()
                adam.zero_grad(set_to_none=True)
                if (t + 1) % every == 0:
                    with torch.no_grad():
                        Ql, Qr = kron._QLs_exprs[2][0][0]
                        M = kron._ms[2]
                        Pl = Ql.T @ Ql if Ql.dim() == 2 else torch.diag(Ql * Ql)
                        Pr = Qr.T @ Qr
                        own = (Pl[msk][:, msk] @ M[msk]) @ Pr
                        leak = (Pl[msk][:, ~msk] @ M[~msk]) @ Pr
                        U = own + leak
                        Uh = (Pl[~msk] @ M) @ Pr
                        rows.append(dict(step=t + 1, leak_over_own=float(leak.norm() / own.norm().clamp_min(1e-30)),
                                         cos=float(F.cosine_similarity(U, M[msk] @ Pr, dim=1).median()),
                                         size_ratio=float(U.norm(dim=1).median() / Uh.norm(dim=1).median()),
                                         gain_ratio=float(Pl.diagonal()[msk].median() / Pl.diagonal()[~msk].median())))
            res["%s_s%d" % (arm, seed)] = rows
            print(arm, seed, rows[-1], flush=True)
    json.dump(res, open(os.path.join(OUT, "dead_neurons_mechanism.json"), "w"))


def consolidate():
    root = os.path.join(HERE, "..", "..", "output")
    runs = []
    for sub, role in (("dead_neurons_report", "report"), ("dead_neurons_ssweep", "s_sweep"), ("dead_neurons_damp", "damping"),
                      ("dead_neurons", "select")):
        for p in sorted(glob.glob(os.path.join(root, sub, "*.json"))):
            r = json.load(open(p))
            r["role"] = role
            runs.append(r)
    json.dump(runs, open(os.path.join(OUT, "dead_neurons_runs.json"), "w"))
    print(len(runs), "runs")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        main_run(sys.argv[2:])
    elif mode == "mechanism":
        mechanism()
    elif mode == "consolidate":
        consolidate()
    else:
        raise SystemExit(__doc__)
