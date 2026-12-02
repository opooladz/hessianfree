#!/usr/bin/env python3
"""Empirical coverage of RMNP (arXiv:2603.20527) on a real network.

Char-level GPT on tiny-shakespeare (2-layer, d=128, 4 heads, block 128),
matrix params (attention qkv/proj, MLP fc1/fc2) preconditioned, everything
else (embeddings, head, layernorms) on AdamW: the paper's own decoupled
lr_Matrix / lr_AdamW protocol.

Every training run is stored (arm, lr, hyper-parameters, seed, role, curve,
final loss, wall-clock) in assets/images/rmnp_lm_runs.json, and every figure
and table in the post is regenerated from that file (mode `figures`).
Seed protocol: hyper-parameters are SELECTED at seed 0 (role "select"); the
reported numbers use five fresh seeds 1..5 (role "report"), disjoint from the
selection seed. Init and data order are shared across optimizers per seed.

Modes (run one at a time; MPS)
  containment  one RMNP run; every update computed as RMNP writes it and as
               the PSGD diagonal one-sided corner diag(a*) V / sqrt(n)
               (an implementation sanity check: same algebra, fp32 rounding)
               -> rmnp_lm_containment.json
  prices       one RMNP trajectory (lr 0.01, seed 0); the paper's dominance
               metric r_avg (their Eq. 5) tracked every 100 steps, and the
               four deterministic-corner criterion prices of the final
               momentum buffers -> rmnp_lm_prices.json
  select ARM   the selection grid of ARM at seed 0 (cached; resumable)
  report ARM   seeds 1..5 at ARM's selected configuration
  figures      regenerate rmnp_lm_{containment,benchmark,variants}.png and
               print every table number from the JSON files

Arms
  muon, rmnp, adamw                    the head-to-head baselines
  kron         Li's psgd.py KronWhiten, default dial (max_skew=1:
               diag on the longer side of every rectangular block, dense on
               the shorter; dense x dense on the square proj)
  kron_inf     KronWhiten with preconditioner_max_skew=inf (dense x dense)
  rmnp_ema, rmnp_damp, sinkhorn, kron_diag   the O(mn) variants of Sec. 7
  muon2        the unpinned two-sided dense corner U Sigma^{-1/3} V^T (Sec. 8)

Figures in the house palette.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "references",
                                     "external_sources", "tinyshakespeare.txt"))
RUNS = os.environ.get("RMNP_RUNS", os.path.join(OUT, "rmnp_lm_runs.json"))
sys.path.insert(0, HERE)

DEV = os.environ.get("RMNP_DEV", "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(2)
BLOCK, BATCH, D, NH, NL = 128, 32, 128, 4, 2
STEPS, EVAL_EVERY, VAL_BATCHES = int(os.environ.get("RMNP_STEPS", 2500)), 100, 10
BETA = 0.95          # momentum for RMNP / Muon / KronWhiten alike
LR_ADAMW = 3e-3      # fixed side-group lr (their decoupled protocol)
WARMUP = 100         # their protocol: warmup + cosine decay (App. D.1)
SELECT_SEEDS = (0,)
REPORT_SEEDS = (1, 2, 3, 4, 5)


def sched(t):
    w = min(1.0, (t + 1) / WARMUP)
    return w * 0.5 * (1 + math.cos(math.pi * t / STEPS))

# ---------------------------------------------------------------- data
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

    def forward(self, x, y=None):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            h = b(h)
        logits = self.head(self.lnf(h))
        if y is None:
            return logits
        return F.cross_entropy(logits.view(-1, VOCAB), y.view(-1))

    def split_params(self):
        mats = [p for b in self.blocks for p in
                (b.qkv.weight, b.proj.weight, b.fc1.weight, b.fc2.weight)]
        mat_ids = {id(p) for p in mats}
        rest = [p for p in self.parameters() if id(p) not in mat_ids]
        return mats, rest


MAT_NAMES = [f"L{l}.{n}" for l in range(NL) for n in ("qkv", "proj", "fc1", "fc2")]


def make_model(seed):
    torch.manual_seed(seed)
    return GPT().to(DEV)


def val_loss(model):
    g = torch.Generator().manual_seed(999)
    model.eval()
    with torch.no_grad():
        losses = [model(*get_batch("val", g)).item() for _ in range(VAL_BATCHES)]
    model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------- updates
def rn_step(V):
    """RMNP as the paper writes it: D = (diag(VV^T))^{-1/2} V."""
    return V / V.norm(dim=1, keepdim=True)


def psgd_corner_step(V):
    """The same operator as PSGD writes it: fit the diagonal one-sided
    whitening corner a_i* = sqrt(n)/||V_i||, precondition, undo the
    sqrt(n) lr gauge. Different fp expression order, same mathematics."""
    n = V.shape[1]
    a_star = math.sqrt(n) / V.norm(dim=1)
    return (a_star[:, None] * V) / math.sqrt(n)


def ns5(G):
    """Muon's Newton-Schulz orthogonalization (5 iterations, standard
    coefficients), the paper's comparison."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transposed else X


class Muon2:
    """Free two-sided DENSE Kronecker corner (Sec. 8): one warm damped
    alternation per step on A* = sqrt(tr B^-1) (V B V^T + lam)^{-1/2} and
    its transpose; fixed point -> U Sig^{-1/3} V^T as eps -> 0. lam is eps
    times the mean eigenvalue of the Gram being inverted.

    Thin-Gram implementation (float64, CPU): the factor on the LONG side of a
    rectangular block has rank-deficient Gram V B V^T (rank <= short side),
    so it is stored implicitly as c [U f U^T + g (I - U U^T)] and only
    short-side eigendecompositions / thin SVDs are taken. This is the same
    operator as the dense eigh version (checked by `selftest_muon2`, which
    keeps that reference implementation) at O(mn min(m,n) + min(m,n)^3) cost."""

    def __init__(self, m, n):
        self.m, self.n = m, n
        self.trinvA, self.trinvB = float(m), float(n)
        self.B = np.eye(n) if m >= n else None      # explicit (short side)
        self.Bimp = (1.0, np.zeros((n, 0)), np.zeros(0), 1.0)  # wide: c, U, f, g

    @staticmethod
    def _apply_imp(imp, X):
        c, U, f, g = imp       # c [g I + U diag(f - g) U^T] X
        return c * (g * X + U @ ((f - g)[:, None] * (U.T @ X)))

    @staticmethod
    def _thin(Y):
        """Left singular vectors / squared singular values of a tall Y from
        the eigendecomposition of its small Gram. Directions with tiny s
        are inaccurate but enter only through f - g ~ 0 (damped)."""
        s, W = np.linalg.eigh(Y.T @ Y)
        s = np.maximum(s, 0.0)
        U = (Y @ W) / np.sqrt(np.maximum(s, 1e-300))[None, :]
        return U, s

    def step(self, V, eps):
        D = self._step(V, eps)
        # Gauge fix. c(A, B) is invariant under (A, B) -> (sA, B/s), and the
        # warm alternation drifts geometrically along that orbit (overflow
        # after ~10^3 steps on the wide blocks). Rebalance so that
        # tr(A^-1)/m = tr(B^-1)/n; the next step's D is unchanged.
        m, n = self.m, self.n
        sc = math.sqrt(self.trinvA * n / (self.trinvB * m))
        self.trinvA /= sc
        self.trinvB *= sc
        if self.B is not None:
            self.B = self.B / sc
        c, U, f, g = self.Bimp
        self.Bimp = (c / sc, U, f, g)
        return D

    def _step(self, V, eps):
        m, n = V.shape
        if m >= n:     # A on the long (or equal) side: implicit; B explicit
            cA = math.sqrt(self.trinvB)
            L = np.linalg.cholesky((self.B + self.B.T) / 2)
            Y = V @ L
            U, s = self._thin(Y)
            lam1 = eps * s.sum() / m
            w1 = np.maximum(s + lam1, 1e-30)
            self.trinvA = float((np.sqrt(w1).sum() + (m - n) * math.sqrt(max(lam1, 1e-30))) / cA)
            Aimp = (cA, U, w1 ** -0.5, max(lam1, 1e-30) ** -0.5)
            AV = self._apply_imp(Aimp, V)
            M2 = V.T @ AV
            lam2 = eps * np.trace(M2) / n
            w, Q = np.linalg.eigh((M2 + M2.T) / 2 + lam2 * np.eye(n))
            w = np.maximum(w, 1e-30)
            cB = math.sqrt(self.trinvA)
            self.B = cB * (Q * w ** -0.5) @ Q.T
            self.trinvB = float(np.sqrt(w).sum() / cB)
            return AV @ self.B
        # wide: A explicit (m x m), B on the long side, implicit
        BVt = self._apply_imp(self.Bimp, V.T)
        M1 = V @ BVt
        lam1 = eps * np.trace(M1) / m
        w, Q = np.linalg.eigh((M1 + M1.T) / 2 + lam1 * np.eye(m))
        w = np.maximum(w, 1e-30)
        cA = math.sqrt(self.trinvB)
        A = cA * (Q * w ** -0.5) @ Q.T
        self.trinvA = float(np.sqrt(w).sum() / cA)
        Ahalf = math.sqrt(cA) * (Q * w ** -0.25) @ Q.T
        Y = (Ahalf @ V).T
        U, s = self._thin(Y)
        lam2 = eps * s.sum() / n
        w2 = np.maximum(s + lam2, 1e-30)
        cB = math.sqrt(self.trinvA)
        self.trinvB = float((np.sqrt(w2).sum() + (n - m) * math.sqrt(max(lam2, 1e-30))) / cB)
        self.Bimp = (cB, U, w2 ** -0.5, max(lam2, 1e-30) ** -0.5)
        AV = A @ V
        return self._apply_imp(self.Bimp, AV.T).T


def _muon2_dense_reference(V, st, eps):
    """The original dense-eigh implementation (one warm iteration)."""
    mm, nn_ = V.shape
    M1 = V @ st["B"] @ V.T
    lam = eps * np.trace(M1) / mm
    w, Q = np.linalg.eigh((M1 + M1.T) / 2 + lam * np.eye(mm))
    w = np.maximum(w, 1e-30)
    cA = math.sqrt(st["trinvB"])
    A = cA * (Q * w ** -0.5) @ Q.T
    st["trinvA"] = float(np.sqrt(w).sum() / cA)
    M2 = V.T @ A @ V
    lam = eps * np.trace(M2) / nn_
    w, Q = np.linalg.eigh((M2 + M2.T) / 2 + lam * np.eye(nn_))
    w = np.maximum(w, 1e-30)
    cB = math.sqrt(st["trinvA"])
    B = cB * (Q * w ** -0.5) @ Q.T
    st["trinvB"] = float(np.sqrt(w).sum() / cB)
    st["B"] = B
    return A @ V @ B


def selftest_muon2():
    rng = np.random.default_rng(0)
    worst = 0.0
    for (m, n) in [(48, 16), (16, 48), (24, 24)]:
        for eps in (1e-3, 0.1, 1.0):
            thin = Muon2(m, n)
            ref = {"B": np.eye(n), "trinvA": float(m), "trinvB": float(n)}
            base = rng.standard_normal((m, n)) * np.exp(rng.standard_normal(n))[None, :]
            for _ in range(6):
                V = base + 0.3 * rng.standard_normal((m, n))
                d1, d2 = thin.step(V, eps), _muon2_dense_reference(V, ref, eps)
                worst = max(worst, np.linalg.norm(d1 - d2) / np.linalg.norm(d2))
    print(f"muon2 thin vs dense reference: max rel diff {worst:.2e}")
    assert worst < 1e-8
    return worst


def _kron_kwargs(h):
    return dict(preconditioner_init_scale=None if h.get("init_scale", 1.0) == "auto" else h.get("init_scale", 1.0),
                preconditioner_max_skew=h.get("max_skew", 1.0),
                lr_preconditioner=h.get("lr_precond", 0.2),
                grad_clip_max_amp=h.get("clip", 1.0),
                damping=h.get("damping", 1e-9),
                dQ=h.get("dQ", "Q0.5EQ1.5"))


def run_lm(opt_name, lr_mat, seed, hyper=None, containment=False):
    """One training run. Returns (curve, diffs). `hyper` is a dict."""
    hyper = dict(hyper or {})
    model = make_model(1234 + seed)     # same init across optimizers per seed
    mats, rest = model.split_params()
    adam = torch.optim.AdamW(rest, lr=LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(10_000 + seed)    # psgd.py's damping noise / balancing draws
    curve, diffs = [], []

    if opt_name in ("kron", "kron_inf", "kron_diag"):
        import psgd as li_psgd
        stash = {}

        def closure():
            x, y = get_batch("train", g)
            loss = model(x, y)
            stash["adam_grads"] = torch.autograd.grad(loss, rest, retain_graph=True)
            return loss

        kw = _kron_kwargs(hyper)
        if opt_name == "kron_inf":
            kw["preconditioner_max_skew"] = float("inf")
        # kron_diag = Li's O(mn) dial (both factors diagonal): the two-sided
        # diagonal family, online, damped; RMNP's cost class.
        max_size = 0 if opt_name == "kron_diag" else float("inf")
        kron = li_psgd.KronWhiten(mats, preconditioner_max_size=max_size,
                                  lr_params=lr_mat, momentum=BETA,
                                  whiten_grad=False, **kw)
        for t in range(STEPS):
            kron.lr_params = lr_mat * sched(t)
            for grp in adam.param_groups:
                grp["lr"] = LR_ADAMW * sched(t)
            kron.step(closure)
            for p, gr in zip(rest, stash["adam_grads"]):
                p.grad = gr
            adam.step()
            adam.zero_grad(set_to_none=True)
            if t % EVAL_EVERY == 0 or t == STEPS - 1:
                v = val_loss(model)
                curve.append((t, v))
                if not np.isfinite(v):
                    return curve + [(STEPS - 1, float("inf"))], diffs
        return curve, diffs

    if opt_name == "adamw":
        full = torch.optim.AdamW(model.parameters(), lr=lr_mat,
                                 betas=(0.9, 0.95), weight_decay=0.0)
        for t in range(STEPS):
            for grp in full.param_groups:
                grp["lr"] = lr_mat * sched(t)
            x, y = get_batch("train", g)
            loss = model(x, y)
            full.zero_grad(set_to_none=True)
            loss.backward()
            full.step()
            if t % EVAL_EVERY == 0 or t == STEPS - 1:
                v = val_loss(model)
                curve.append((t, v))
                if not np.isfinite(v):
                    return curve + [(STEPS - 1, float("inf"))], diffs
        return curve, diffs

    # RMNP / Muon / RMNP-spirit variants: EMA buffer (their Alg. 2),
    # preconditioned step on mats. The O(mn) variants differ only in which
    # piece of PSGD they restore: the expectation (rmnp_ema,
    # a_i* = sqrt(n/E[G_ii]) with EMA rate beta2; RMNP is beta2=0), the
    # damping (rmnp_damp, a_i* = sqrt(n/(G_ii+lam)), lam = lam_rel*mean_i G_ii),
    # or the pinned right factor (sinkhorn: the free two-sided diagonal corner
    # via 2 warm-started alternations; step rescaled to ||D||_F = sqrt(m) to
    # match RMNP's step scale).
    beta = hyper.get("beta", BETA)
    nesterov = bool(hyper.get("nesterov", False))
    bufs = [torch.zeros_like(p) for p in mats]
    ema_r = [torch.zeros(p.shape[0], device=p.device) for p in mats]
    sink_a = [torch.ones(p.shape[0], device=p.device) for p in mats]
    sink_b = [torch.ones(p.shape[1], device=p.device) for p in mats]
    m2 = [Muon2(*p.shape) for p in mats]

    for t in range(STEPS):
        for grp in adam.param_groups:
            grp["lr"] = LR_ADAMW * sched(t)
        x, y = get_batch("train", g)
        loss = model(x, y)
        adam.zero_grad(set_to_none=True)
        for p in mats:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            step_diff = 0.0
            for k, (p, buf) in enumerate(zip(mats, bufs)):
                buf.mul_(beta).add_(p.grad, alpha=1 - beta)
                sig = buf.mul(beta).add(p.grad, alpha=1 - beta) if nesterov else buf
                if opt_name == "rmnp":
                    D = rn_step(sig)
                    if containment:   # PSGD corner, dual-computed, every step
                        Dp = psgd_corner_step(sig)
                        step_diff = max(step_diff,
                                        ((D - Dp).norm() / D.norm()).item())
                elif opt_name == "rmnp_ema":
                    beta2 = hyper["beta2"]
                    ema_r[k].mul_(beta2).add_(sig.pow(2).sum(1), alpha=1 - beta2)
                    rhat = ema_r[k] / (1 - beta2 ** (t + 1))
                    D = sig / rhat.sqrt().clamp_min(1e-12)[:, None]
                elif opt_name == "rmnp_damp":
                    rn2 = sig.pow(2).sum(1)
                    lam = hyper["lam_rel"] * rn2.mean()
                    D = sig / (rn2 + lam).sqrt()[:, None]
                elif opt_name == "muon2":
                    Vn = sig.float().cpu().numpy().astype(np.float64)
                    Dn = m2[k].step(Vn, hyper["eps"])
                    Dn *= math.sqrt(min(Vn.shape)) / max(np.linalg.norm(Dn), 1e-30)
                    D = torch.from_numpy(Dn).to(buf.device, buf.dtype)
                elif opt_name == "sinkhorn":
                    W = sig * sig
                    a, b = sink_a[k], sink_b[k]
                    for _ in range(2):
                        a.copy_(((1 / b).sum() / (W @ b).clamp_min(1e-30)).sqrt())
                        b.copy_(((1 / a).sum() / (a[:, None] * W).sum(0).clamp_min(1e-30)).sqrt())
                    D = a[:, None] * sig * b[None, :]
                    D = D * (math.sqrt(sig.shape[0]) / D.norm().clamp_min(1e-30))
                elif opt_name == "muon":
                    D = ns5(sig)
                else:
                    raise ValueError(opt_name)
                p.sub_(lr_mat * sched(t) * D)
            if containment:
                diffs.append(step_diff)
            adam.step()
        if t % EVAL_EVERY == 0 or t == STEPS - 1:
            v = val_loss(model)
            curve.append((t, v))
            if not np.isfinite(v):
                return curve + [(STEPS - 1, float("inf"))], diffs
    return curve, diffs


# ---------------------------------------------------------------- run store
# Runs are stored one file per run in RUNDIR (safe for parallel workers) and
# consolidated into RUNS (assets/images/rmnp_lm_runs.json) by `consolidate`.
RUNDIR = os.environ.get("RMNP_RUNDIR", "")


def _protocol():
    return {
        "model": f"char-GPT, {NL} layers, d={D}, {NH} heads, block {BLOCK}, vocab {VOCAB}",
        "data": "tiny-shakespeare, 95/5 split", "batch": BATCH, "steps": STEPS,
        "schedule": f"linear warmup {WARMUP} + cosine to zero",
        "momentum_beta": BETA, "lr_adamw_side_group": LR_ADAMW,
        "eval": f"val loss every {EVAL_EVERY} steps on {VAL_BATCHES} fixed batches",
        "select_seeds": list(SELECT_SEEDS), "report_seeds": list(REPORT_SEEDS),
        "init": "torch.manual_seed(1234+seed); data order Generator(seed); psgd.py RNG torch.manual_seed(10000+seed)",
        "device": DEV, "torch": torch.__version__, "threads_per_run": torch.get_num_threads(),
    }


def _load(path=RUNS):
    store = {"protocol": {}, "runs": []}
    if os.path.exists(path):
        with open(path) as f:
            store = json.load(f)
    if RUNDIR and os.path.isdir(RUNDIR):
        have = {_rkey(r) for r in store["runs"]}
        for fn in sorted(os.listdir(RUNDIR)):
            if fn.endswith(".json"):
                with open(os.path.join(RUNDIR, fn)) as f:
                    r = json.load(f)
                if _rkey(r) not in have:
                    store["runs"].append(r)
                    have.add(_rkey(r))
    return store


def _save(store, path=RUNS):
    store["protocol"] = _protocol()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(store, f)
    os.replace(tmp, path)


def _hkey(h):
    return json.dumps(h or {}, sort_keys=True)


def _rkey(r):
    return (r["arm"], r["lr"], _hkey(r["hyper"]), r["seed"])


def find(store, arm, lr, hyper, seed):
    for r in store["runs"]:
        if r["arm"] == arm and r["lr"] == lr and _hkey(r["hyper"]) == _hkey(hyper) and r["seed"] == seed:
            return r
    return None


class Pending(Exception):
    pass


PLAN = None          # list of pending jobs when planning (parallel driver)
_PENDING = [False]


def execute(arm, lr, seed, hyper, role, stage):
    t0 = time.time()
    curve, _ = run_lm(arm, lr, seed, hyper)
    wall = time.time() - t0
    r = {"arm": arm, "lr": lr, "hyper": hyper or {}, "seed": seed, "role": role,
         "stage": stage, "final": curve[-1][1], "curve": curve, "wall_s": wall, "device": DEV}
    if RUNDIR:
        import hashlib
        h = hashlib.md5(repr(_rkey(r)).encode()).hexdigest()[:16]
        with open(os.path.join(RUNDIR, f"{arm}_{h}.json"), "w") as f:
            json.dump(r, f)
    else:
        store = _load()
        store["runs"].append(r)
        _save(store)
    print(f"[{role}/{stage}] {arm:10s} lr={lr:g} hyper={_hkey(hyper)} seed={seed}: "
          f"{curve[-1][1]:.4f} ({wall:.0f}s)", flush=True)
    return r


def run_cached(arm, lr, seed, hyper=None, role="select", stage=""):
    r = find(_load(), arm, lr, hyper, seed)
    if r is not None:
        return r
    if PLAN is not None:
        PLAN.append((arm, lr, seed, hyper or {}, role, stage))
        _PENDING[0] = True
        return {"final": float("inf"), "pending": True}
    return execute(arm, lr, seed, hyper, role, stage)


def selection_table(arm, store=None, stage=None):
    store = store or _load()
    rows = [r for r in store["runs"] if r["arm"] == arm and r["role"] == "select"
            and (stage is None or r["stage"] == stage)]
    return sorted(rows, key=lambda r: r["final"])


RESELECT_SEEDS = (6, 7, 8)   # second selection stage; disjoint from the report seeds


def reselect_table(arm, store=None):
    """Configurations re-run on RESELECT_SEEDS, with their mean final loss
    over the selection seed 0 and the re-selection seeds."""
    store = store or _load()
    seeds = (0,) + RESELECT_SEEDS
    cfg = {}
    for r in store["runs"]:
        if r["arm"] == arm and r["role"] in ("select", "select2") and r["seed"] in seeds:
            cfg.setdefault((r["lr"], _hkey(r["hyper"])), {})[r["seed"]] = r["final"]
    out = [(float(np.mean([v[k] for k in seeds])), lr, json.loads(h), [v[k] for k in seeds])
           for (lr, h), v in cfg.items() if all(k in v for k in seeds)]
    return sorted(out, key=lambda x: x[0])


def best_config(arm, store=None):
    """Seed-0 winner; once the top seed-0 configurations have been re-run on
    RESELECT_SEEDS (role "select2"), the winner of the 4-seed mean."""
    if _PENDING[0]:
        raise Pending(arm)        # an adaptive decision must wait for pending runs
    rows = selection_table(arm, store)
    if not rows:
        raise SystemExit(f"no selection runs for {arm}")
    rs = reselect_table(arm, store)
    if rs:
        return rs[0][1], rs[0][2]
    b = rows[0]
    return b["lr"], b["hyper"]


def top_configs(arm, k, store=None):
    seen, out = set(), []
    for r in selection_table(arm, store):
        key = (r["lr"], _hkey(r["hyper"]))
        if key not in seen and np.isfinite(r["final"]):
            seen.add(key)
            out.append((r["lr"], r["hyper"]))
        if len(out) == k:
            break
    return out


def reselect(arms, k_dense=4, k_other=3, procs=30):
    """Stage 2 of selection: re-run each arm's top seed-0 configurations on
    RESELECT_SEEDS and select on the 4-seed mean (a single selection seed
    was too noisy: seed-to-seed sd ~0.01-0.02 at the end of training)."""
    import multiprocessing as mp
    jobs = []
    for arm in arms:
        k = k_dense if arm in ("muon", "kron", "kron_inf", "muon2") else k_other
        for lr, h in top_configs(arm, k):
            for sd in RESELECT_SEEDS:
                if find(_load(), arm, lr, h, sd) is None:
                    jobs.append((arm, lr, sd, h, "select2", "reselect"))
    print(f"reselect: {len(jobs)} runs", flush=True)
    if jobs:
        with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
            pool.map(_worker, jobs, chunksize=1)


def interior_report(arm, store=None):
    """For each swept dimension, is the selected value interior to the
    values tried with all other coordinates held at the selected setting?"""
    store = store or _load()
    rows = selection_table(arm, store)
    lr, h = best_config(arm, store)
    out = {}
    lrs = sorted({r["lr"] for r in rows if _hkey(r["hyper"]) == _hkey(h)})
    out["lr"] = {"selected": lr, "tried": lrs,
                 "interior": len(lrs) >= 3 and lrs[0] < lr < lrs[-1]}
    for key in sorted(h):
        vals = sorted({json.dumps(r["hyper"].get(key)) for r in rows if r["lr"] == lr
                       and all(r["hyper"].get(k2) == h.get(k2) for k2 in h if k2 != key)})
        vals = [json.loads(v) for v in vals]
        num = [v for v in vals if isinstance(v, (int, float)) and v is not None]
        sel = h[key]
        interior = (isinstance(sel, (int, float)) and len(num) >= 3
                    and min(num) < sel < max(num))
        out[key] = {"selected": sel, "tried": vals, "interior": interior}
    return out


# ---------------------------------------------------------------- grids
GRIDS = {   # stage -> list of (lr, hyper)
    "muon": [(lr, {}) for lr in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1)],
    "rmnp": [(lr, {}) for lr in (0.003, 0.005, 0.01, 0.02)],
    "adamw": [(lr, {}) for lr in (1e-3, 3e-3, 6e-3, 1e-2, 2e-2)],
}
LR_LADDER = (0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2)
KRON_LADDER = (2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3)


def _extend_lr(arm, ladder, force=False):
    """If the selected lr sits at an edge of the lrs tried at the selected
    hyper-parameters, run the next ladder value beyond it (repeat until
    interior or the ladder ends). force=True first adds both neighbours."""
    for _ in range(len(ladder) + 1):
        lr, h = best_config(arm)
        tried = sorted({r["lr"] for r in selection_table(arm) if _hkey(r["hyper"]) == _hkey(h)})
        lad = tuple(sorted(set(ladder) | set(tried)))
        i = lad.index(lr)
        todo = []
        if force:
            todo = [lad[j] for j in (i - 1, i + 1) if 0 <= j < len(lad) and lad[j] not in tried]
            force = False
        elif lr == tried[0] and i > 0:
            todo = [lad[i - 1]]
        elif lr == tried[-1] and i + 1 < len(lad):
            todo = [lad[i + 1]]
        if not todo:
            return
        for v in todo:
            run_cached(arm, v, 0, h, "select", "lr edge extension")


def _extend_key(arm, key, ladder, stage, default=None):
    for _ in range(len(ladder) + 1):
        lr, h = best_config(arm)
        others = set(h) | {k for r in selection_table(arm) for k in r["hyper"]}
        others.discard(key)
        tried = sorted({r["hyper"].get(key, default) for r in selection_table(arm)
                        if r["lr"] == lr and all(r["hyper"].get(k) == h.get(k) for k in others)})
        v = h.get(key, default)
        lad = tuple(sorted(set(ladder) | set(tried)))
        i = lad.index(v)
        if v == tried[0] and i > 0:
            nxt = lad[i - 1]
        elif v == tried[-1] and i + 1 < len(lad):
            nxt = lad[i + 1]
        else:
            return
        run_cached(arm, lr, 0, {**h, key: nxt}, "select", stage + " edge extension")


KRON_LRP_LADDER = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
KRON_BASE = {"lr_precond": 0.2, "clip": 1.0, "damping": 1e-9, "init_scale": 1.0}


def select_arm(arm):
    if arm in GRIDS:
        for lr, h in GRIDS[arm]:
            run_cached(arm, lr, 0, h, "select", "lr")
        _extend_lr(arm, LR_LADDER)
        if arm == "muon":   # Muon's own knobs at the best lr: momentum and Nesterov
            lr, _ = best_config("muon")
            for h in ({"beta": 0.9}, {"beta": 0.98}, {"nesterov": True}):
                run_cached("muon", lr, 0, h, "select", "knobs")
            _extend_key("muon", "beta", (0.8, 0.9, 0.95, 0.98, 0.99), "knobs", default=BETA)
        return
    if arm in ("kron", "kron_inf"):
        # stage 1: lr x preconditioner lr (clip 1, damping 1e-9, init 1.0)
        for lrp in (0.2, 0.5, 1.0):
            for lr in (5e-4, 1e-3, 2e-3, 3e-3):
                run_cached(arm, lr, 0, {**KRON_BASE, "lr_precond": lrp}, "select", "lr x lr_precond")
        _extend_key(arm, "lr_precond", (0.1, 0.2, 0.5, 1.0, 2.0), "lr x lr_precond")
        _extend_lr(arm, KRON_LADDER)
        # stage 2: damping x clipping at the stage-1 winner
        lr, h = best_config(arm)
        for clip in (1.0, float("inf")):
            for damp in (1e-9, 1e-6, 1e-4, 1e-3):
                run_cached(arm, lr, 0, {**h, "clip": clip, "damping": damp}, "select", "damping x clip")
        _extend_key(arm, "damping", (1e-9, 1e-6, 1e-4, 1e-3, 1e-2), "damping x clip")
        # stage 3: preconditioner init scale (auto = psgd.py's on-the-fly), then
        # lr re-checked around the final knobs
        lr, h = best_config(arm)
        run_cached(arm, lr, 0, {**h, "init_scale": "auto"}, "select", "init")
        _extend_lr(arm, KRON_LADDER, force=True)
        _extend_lr(arm, KRON_LADDER)
        return
    if arm == "rmnp_ema":
        for lr in (0.005, 0.01, 0.02):
            for b2 in (0.9, 0.99, 0.999):
                run_cached(arm, lr, 0, {"beta2": b2}, "select", "lr x beta2")
        _extend_key(arm, "beta2", (0.5, 0.9, 0.99, 0.999, 0.9999), "lr x beta2")
        _extend_lr(arm, LR_LADDER)
        return
    if arm == "rmnp_damp":
        for lr in (0.005, 0.01, 0.02):
            for lam in (0.01, 0.1, 0.3, 1.0):
                run_cached(arm, lr, 0, {"lam_rel": lam}, "select", "lr x lam")
        _extend_key(arm, "lam_rel", (0.001, 0.01, 0.1, 0.3, 1.0, 3.0), "lr x lam")
        _extend_lr(arm, LR_LADDER)
        return
    if arm == "sinkhorn":
        for lr in (0.005, 0.01, 0.02, 0.05):
            run_cached(arm, lr, 0, {}, "select", "lr")
        _extend_lr(arm, LR_LADDER)
        return
    if arm == "kron_diag":
        for lr in (3e-4, 5e-4, 1e-3, 2e-3, 3e-3):
            run_cached(arm, lr, 0, dict(KRON_BASE), "select", "lr")
        _extend_lr(arm, (1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3))
        lr, h = best_config(arm)
        for lrp in (0.5, 1.0):
            run_cached(arm, lr, 0, {**h, "lr_precond": lrp}, "select", "lr_precond")
        _extend_key(arm, "lr_precond", KRON_LRP_LADDER, "lr_precond")
        _extend_lr(arm, (1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3))
        return
    if arm == "muon2":
        for lr in (0.01, 0.02, 0.03):
            for eps in (0.03, 0.1, 0.3, 1.0):
                run_cached(arm, lr, 0, {"eps": eps}, "select", "lr x eps")
        _extend_key(arm, "eps", (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0), "lr x eps")
        _extend_lr(arm, LR_LADDER)
        return
    raise SystemExit(f"unknown arm {arm}")


def report_arm(arm, seeds=REPORT_SEEDS):
    lr, h = best_config(arm)
    for s in seeds:
        run_cached(arm, lr, s, h, "report", "report")
    if arm == "muon2":   # the TODO's eps sweep: every eps at the selected lr, all seeds
        for eps in (0.03, 0.1, 0.3, 1.0):
            for s in seeds:
                run_cached(arm, lr, s, {**h, "eps": eps}, "report", "eps sweep")


def _worker(job):
    torch.set_num_threads(2)
    try:
        return execute(*job)
    except Exception as e:  # keep the pool alive; the job is retried next round
        print("JOB FAILED", job, repr(e), flush=True)
        return None


def parallel(arms, report=True, procs=24):
    """Plan-and-execute driver: plan every arm's next runs (selection grids,
    edge extensions, reports) and run each round in a process pool."""
    global PLAN
    import multiprocessing as mp
    for rnd in range(40):
        PLAN = []
        for arm in arms:
            _PENDING[0] = False
            try:
                select_arm(arm)
                if report and not _PENDING[0]:
                    report_arm(arm)
            except Pending:
                pass
        jobs = list(dict.fromkeys((a, l, s, json.dumps(h, sort_keys=True), r, st) for a, l, s, h, r, st in PLAN))
        PLAN = None
        _PENDING[0] = False
        if not jobs:
            print("parallel: nothing pending", flush=True)
            return
        print(f"parallel round {rnd}: {len(jobs)} runs", flush=True)
        jobs = [(a, l, s, json.loads(h), r, st) for a, l, s, h, r, st in jobs]
        with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
            pool.map(_worker, jobs, chunksize=1)


def consolidate():
    store = _load()
    _save(store)
    print(f"consolidated {len(store['runs'])} runs into {RUNS}")


def report_runs(arm, store=None):
    store = store or _load()
    if not selection_table(arm, store):
        return []
    lr, h = best_config(arm, store)
    rows = [r for r in store["runs"] if r["arm"] == arm and r["role"] == "report"
            and r["lr"] == lr and _hkey(r["hyper"]) == _hkey(h)]
    return sorted(rows, key=lambda r: r["seed"])


def summary(arm, store=None):
    rows = report_runs(arm, store)
    f = np.array([r["final"] for r in rows])
    return {"n": len(f), "mean": float(f.mean()) if len(f) else None,
            "sd": float(f.std(ddof=1)) if len(f) > 1 else None,
            "seeds": [r["seed"] for r in rows], "finals": f.tolist(),
            "wall_s_median": float(np.median([r["wall_s"] for r in rows])) if rows else None}


def paired(arm, ref, store=None):
    a = {r["seed"]: r["final"] for r in report_runs(arm, store)}
    b = {r["seed"]: r["final"] for r in report_runs(ref, store)}
    s = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in s])
    if len(d) < 2:
        return None
    from scipy import stats
    se = d.std(ddof=1) / math.sqrt(len(d))
    tq = stats.t.ppf(0.975, len(d) - 1)
    return {"seeds": s, "diffs": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "ci95": [float(d.mean() - tq * se), float(d.mean() + tq * se)]}


# ---------------------------------------------------------------- figures
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM = "#7a3535", "#4c5159", "#9299a3", "#b8a06a"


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


def containment():
    t0 = time.time()
    curve, diffs = run_lm("rmnp", 0.01, seed=0, containment=True)
    rec = {"arm": "rmnp", "lr": 0.01, "seed": 0, "device": DEV, "curve": curve, "step_rel_diff": diffs,
           "max": float(max(diffs)), "median": float(np.median(diffs)), "wall_s": time.time() - t0}
    with open(os.path.join(OUT, "rmnp_lm_containment.json"), "w") as f:
        json.dump(rec, f)
    print(f"containment: final val {curve[-1][1]:.4f}, max step rel diff {max(diffs):.3e}, "
          f"median {np.median(diffs):.3e}")


def fig_containment():
    rec = json.load(open(os.path.join(OUT, "rmnp_lm_containment.json")))
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    ts, vs = zip(*rec["curve"])
    axes[0].plot(ts, vs, color=C_RMNP, lw=2.0)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("val loss")
    axes[0].set_title("RMNP training run (char-GPT, lr 0.01, seed 0)", fontsize=11)
    axes[0].grid(True, alpha=0.4)
    axes[1].semilogy(rec["step_rel_diff"], color=C_PSGD, lw=0.8)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("‖D_RMNP − D_PSGD-corner‖ / ‖D‖")
    axes[1].set_title(f"RMNP update vs recomputed diagonal corner\nmax {rec['max']:.1e}",
                      fontsize=11)
    axes[1].grid(True, which="both", alpha=0.4)
    fig.tight_layout()
    path = os.path.join(OUT, "rmnp_lm_containment.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


def _curves(arm, store):
    rows = report_runs(arm, store)
    cs = np.array([[v for _, v in r["curve"]] for r in rows])
    ts = [t for t, _ in rows[0]["curve"]]
    return ts, cs


BENCH_LABELS = {"muon": ("Muon (NS5)", C_MUON, "-"),
                "kron": ("KronWhiten, default dial (diag⊗dense)", C_PSGD, "-"),
                "kron_inf": ("KronWhiten, max_skew=inf (dense⊗dense)", C_PSGD, (0, (4, 2))),
                "adamw": ("AdamW", C_ADAM, "-"),
                "rmnp": ("RMNP (row-norm)", C_RMNP, "-")}
VAR_LABELS = {"rmnp": ("RMNP (baseline)", C_RMNP),
              "rmnp_ema": ("+ expectation (EMA row-RMS)", "#b07d7d"),
              "rmnp_damp": ("+ damping", "#b8a06a"),
              "sinkhorn": ("− pin (two-sided argmin corner)", "#6f8a6f"),
              "kron_diag": ("Li's diag dial (max_size=0, online)", C_PSGD)}


def fig_benchmark(store):
    plt = style()
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for arm, (lab, col, ls) in BENCH_LABELS.items():
        if not report_runs(arm, store):
            continue
        ts, cs = _curves(arm, store)
        mean, sd = cs.mean(0), cs.std(0, ddof=1)
        ax.plot(ts, mean, color=col, lw=2.0, ls=ls,
                label=f"{lab}  ({mean[-1]:.3f}±{sd[-1]:.3f})")
        ax.fill_between(ts, mean - sd, mean + sd, color=col, alpha=0.13, lw=0)
    ax.set_xlabel("step")
    ax.set_ylabel("val loss")
    ax.set_ylim(1.55, 2.6)
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False, fontsize=9)
    n = len(REPORT_SEEDS)
    ax.set_title(f"Char-GPT on tiny-shakespeare: mean ± sd over {n} seeds "
                 "(shared inits/data)", fontsize=11.5)
    fig.tight_layout()
    path = os.path.join(OUT, "rmnp_lm_benchmark.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


def fig_variants(store):
    plt = style()
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for arm, (lab, col) in VAR_LABELS.items():
        if not report_runs(arm, store):
            continue
        ts, cs = _curves(arm, store)
        mean, sd = cs.mean(0), cs.std(0, ddof=1)
        ax.plot(ts, mean, color=col, lw=2.0, label=f"{lab}  ({mean[-1]:.3f}±{sd[-1]:.3f})")
        ax.fill_between(ts, mean - sd, mean + sd, color=col, alpha=0.13, lw=0)
    refs = [("muon", "Muon", "left", 0.01, "top"),
            ("kron", "KronWhiten, default dial (diag⊗dense)", "right", 0.99, "bottom")]
    for arm, name, ha, x, va in refs:
        s = summary(arm, store)
        if s["n"]:
            ax.axhline(s["mean"], color=C_MUON, lw=1.2, ls="--", alpha=0.7)
            ax.annotate(f"{name}  {s['mean']:.3f}", xy=(x, s["mean"]),
                        xycoords=("axes fraction", "data"), ha=ha, va=va, fontsize=8, color=C_MUON)
    ax.set_xlabel("step")
    ax.set_ylabel("val loss")
    ax.set_ylim(1.55, 2.6)
    ax.grid(True, alpha=0.4)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"O(mn) diagonal-family variants vs dense-factor references "
                 f"({len(REPORT_SEEDS)} seeds)", fontsize=11.5)
    fig.tight_layout()
    path = os.path.join(OUT, "rmnp_lm_variants.png")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


def tables():
    store = _load()
    res = {}
    for arm in ["muon", "kron", "kron_inf", "adamw", "rmnp", "rmnp_ema", "rmnp_damp",
                "sinkhorn", "kron_diag", "muon2"]:
        if not selection_table(arm, store):
            continue
        lr, h = best_config(arm, store)
        s = summary(arm, store)
        res[arm] = {"selected_lr": lr, "selected_hyper": h, "interior": interior_report(arm, store),
                    "reselect_4seed_means": [{"mean": m, "lr": l, "hyper": hh, "finals_seeds_0_6_7_8": f}
                                             for m, l, hh, f in reselect_table(arm, store)],
                    "n_select_runs": len(selection_table(arm, store)), **s}
        if arm != "muon" and s["n"] >= 2 and summary("muon", store)["n"] >= 2:
            res[arm]["paired_vs_muon"] = paired(arm, "muon", store)
        if arm in ("rmnp_ema", "rmnp_damp", "sinkhorn", "kron_diag") and summary("rmnp", store)["n"] >= 2:
            res[arm]["paired_vs_rmnp"] = paired(arm, "rmnp", store)
        if arm == "kron_inf" and summary("kron", store)["n"] >= 2:
            res[arm]["paired_vs_kron"] = paired(arm, "kron", store)
    path = os.path.join(OUT, "rmnp_lm_summary.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    for arm, r in res.items():
        line = f"{arm:10s} sel lr={r['selected_lr']:g} {_hkey(r['selected_hyper'])}"
        if r["n"]:
            line += f" | {r['mean']:.4f} ± {r['sd']:.4f} (n={r['n']}, wall {r['wall_s_median']:.0f}s)"
        for k in ("paired_vs_muon", "paired_vs_rmnp", "paired_vs_kron"):
            if r.get(k):
                p = r[k]
                line += f" | {k[7:]} {p['mean']:+.4f} [{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}]"
        print(line)
        print("    interior:", {k: v["interior"] for k, v in r["interior"].items()})
    print("saved", path)
    return res


def figures():
    store = _load()
    if os.path.exists(os.path.join(OUT, "rmnp_lm_containment.json")):
        fig_containment()
    fig_benchmark(store)
    fig_variants(store)
    tables()


# --------------------------------------------------------------- prices
def r_avg(V):
    """The RMNP paper's diagonal-dominance metric (their Eq. 5) on the
    momentum Gram G = V V^T: r_i = G_ii / mean_{j != i} |G_ij|, averaged
    over rows."""
    G = np.abs(V @ V.T)
    m = G.shape[0]
    off = (G.sum(1) - np.diag(G)) / (m - 1)
    return float(np.mean(np.diag(G) / off))


def matrix_prices(V):
    """Four deterministic-corner criterion values of one momentum matrix.

    Conventions: c_dense2 = 2 (sum sigma^{2/3})^{3/2} is an INFIMUM on
    rank-deficient (in particular rectangular) matrices (check R12f);
    Muon is priced at its cheaper pin 2 sqrt(r) ||sigma||_1, r=min(m,n)
    (msign is transpose-symmetric); RMNP at its published row pin
    2 sqrt(n) ||V||_{1,2}; diag2 is the two-sided argmin by alternation."""
    mm, nn_ = V.shape
    r = min(mm, nn_)
    s = np.linalg.svd(V, compute_uv=False)
    cD2 = 2 * (s ** (2.0 / 3.0)).sum() ** 1.5
    cD1_best = 2 * math.sqrt(r) * s.sum()
    cD1_left = 2 * math.sqrt(nn_) * s.sum()
    cd1 = 2 * math.sqrt(nn_) * np.linalg.norm(V, axis=1).sum()
    W = V * V
    a, b = np.ones(mm), np.ones(nn_)
    for _ in range(500):
        a = np.sqrt((1 / b).sum() / (W @ b))
        b = np.sqrt((1 / a).sum() / (a[:, None] * W).sum(0))
    cd2 = (a[:, None] * b[None, :] * W).sum() + (1 / a).sum() * (1 / b).sum()
    return {"shape": [mm, nn_], "c_dense2": cD2, "c_muon_best_pin": cD1_best,
            "c_dense1_left_pin": cD1_left, "c_rmnp": cd1, "c_diag2": cd2}


def rmnp_trajectory(lr=0.01, seed=0, track_every=100):
    """The Sec. 6 RMNP trajectory; returns end-of-training momentum buffers
    (float64 numpy, MAT_NAMES order) and the r_avg track."""
    model = make_model(1234 + seed)
    mats, rest = model.split_params()
    adam = torch.optim.AdamW(rest, lr=LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    bufs = [torch.zeros_like(p) for p in mats]
    track = []
    for t in range(STEPS):
        for grp in adam.param_groups:
            grp["lr"] = LR_ADAMW * sched(t)
        x, y = get_batch("train", g)
        loss = model(x, y)
        adam.zero_grad(set_to_none=True)
        for p in mats:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            for p, buf in zip(mats, bufs):
                buf.mul_(BETA).add_(p.grad, alpha=1 - BETA)
                p.sub_(lr * sched(t) * rn_step(buf))
            adam.step()
        if (t + 1) % track_every == 0:
            track.append({"step": t + 1, "r_avg": [r_avg(b.float().cpu().numpy().astype(np.float64)) for b in bufs]})
    return [b.float().cpu().numpy().astype(np.float64) for b in bufs], track, val_loss(model)


def prices():
    t0 = time.time()
    bufs, track, final_val = rmnp_trajectory()
    rows = []
    for name, V in zip(MAT_NAMES, bufs):
        p = matrix_prices(V)
        p["name"] = name
        p["r_avg"] = r_avg(V)
        p["price_rmnp_over_dense1_left_pct"] = 100 * (p["c_rmnp"] - p["c_dense1_left_pin"]) / p["c_dense1_left_pin"]
        p["price_diag2_over_dense1_left_pct"] = 100 * (p["c_diag2"] - p["c_dense1_left_pin"]) / p["c_dense1_left_pin"]
        p["pin_recovery_pct"] = 100 * (p["c_rmnp"] - p["c_diag2"]) / (p["c_rmnp"] - p["c_dense1_left_pin"])
        for k, key in (("muon_best_pin", "c_muon_best_pin"), ("dense1_left_pin", "c_dense1_left_pin"),
                       ("diag2", "c_diag2"), ("rmnp", "c_rmnp")):
            p[f"over_dense2_{k}_pct"] = 100 * (p[key] - p["c_dense2"]) / p["c_dense2"]
        rows.append(p)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    out = {
        "protocol": "RMNP lr 0.01, seed 0, Sec. 6 protocol; buffers at the end of training; "
                    "r_avg = mean_i G_ii / mean_{j!=i}|G_ij| on G = V V^T (RMNP paper Eq. 5)",
        "final_val_loss": final_val, "device": DEV, "matrices": rows, "r_avg_track": track,
        "summary": {
            "r_avg_global_final": mean("r_avg"),
            "r_avg_range_final": [min(r["r_avg"] for r in rows), max(r["r_avg"] for r in rows)],
            "r_avg_global_from_step500": [float(np.mean(t["r_avg"])) for t in track if t["step"] >= 500],
            "price_one_sided_pct_range": [min(r["price_rmnp_over_dense1_left_pct"] for r in rows),
                                          max(r["price_rmnp_over_dense1_left_pct"] for r in rows)],
            "price_one_sided_pct_mean": mean("price_rmnp_over_dense1_left_pct"),
            "price_two_sided_pct_mean": mean("price_diag2_over_dense1_left_pct"),
            "pin_recovery_pct_mean": mean("pin_recovery_pct"),
            "over_dense2_mean_pct": {k: mean(f"over_dense2_{k}_pct") for k in
                                     ("muon_best_pin", "dense1_left_pin", "diag2", "rmnp")},
        },
        "wall_s": time.time() - t0,
    }
    with open(os.path.join(OUT, "rmnp_lm_prices.json"), "w") as f:
        json.dump(out, f, indent=1)
    s = out["summary"]
    for r in rows:
        print(f"{r['name']:8s} {r['shape']}: r_avg {r['r_avg']:.2f}  1-side {r['price_rmnp_over_dense1_left_pct']:.0f}%  "
              f"over dense2: Muon {r['over_dense2_muon_best_pin_pct']:.0f}% left {r['over_dense2_dense1_left_pin_pct']:.0f}% "
              f"diag2 {r['over_dense2_diag2_pct']:.0f}% RMNP {r['over_dense2_rmnp_pct']:.0f}%")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "figures"
    if mode == "containment":
        containment()
    elif mode == "prices":
        prices()
    elif mode == "select":
        for arm in sys.argv[2:]:
            select_arm(arm)
    elif mode == "report":
        for arm in sys.argv[2:]:
            report_arm(arm)
    elif mode == "parallel":
        parallel(sys.argv[2:], procs=int(os.environ.get("RMNP_PROCS", 24)))
    elif mode == "reselect":
        np_ = int(os.environ.get("RMNP_PROCS", 30))
        parallel(sys.argv[2:], procs=np_)      # finish any seed-0 edge extensions
        reselect(sys.argv[2:], procs=np_)
        parallel(sys.argv[2:], procs=np_)      # reports at the re-selected winners
    elif mode == "consolidate":
        consolidate()
    elif mode == "selftest":
        selftest_muon2()
    elif mode == "figures":
        figures()
    elif mode == "tables":
        tables()
    else:
        raise SystemExit(f"unknown mode {mode}")
