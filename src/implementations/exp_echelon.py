#!/usr/bin/env python3
"""Echelon (T. Jain, Evolving Machines, 2026-11-16) as a corner of PSGD's
one-sided whitening family.  Laptop CPU only.

Echelon, per matrix X (s x l, short side first), keeps a frame U (s x r) and
a vector z (l), and each step does (their Algorithm 1)

    V = CholQR2(X^T U);  U = CholQR2(X V)            one block power step
    H = U^T X;  P = NS5(H)                           head, r x l
    2 power iterations on T = X - U H  ->  e;  tau = 1.05 e
    O = U P + (X - U H) / tau

which is O = Pc X with the low-rank-plus-scalar ("spiked") left factor

    Pc = U (H H^T)^{-1/2} U^T + (1/tau) (I - U U^T).

Li's one-sided whitening criterion  c(Pc) = tr(Pc X X^T) + l tr(Pc^{-1})
restricted to Pc = U A U^T + c (I - U U^T) at a fixed frame U is minimized
at A = sqrt(l) (H H^T)^{-1/2}  (Echelon's head) and
c = sqrt(l) sqrt(s - r) / ||T||_F, i.e. tau_psgd = rms of the tail singular
values over its s - r directions.  Echelon divides the tail by its LARGEST
singular value instead (the score/LMO-optimal choice).  This file checks
the identities, prices the two scalars on live momentum buffers, and runs
the training comparison.

Modes
  verify            numerical identity checks E1-E10 (prints, writes echelon_verify.json)
  bench MODE ...    training runs (see JOBS / `grid`), 4 worker processes, results
                    one-file-per-run in RUNDIR, consolidated into echelon_lm_runs.json
  buffers           Muon and Echelon runs that dump momentum buffers (+ Echelon frame state)
  prices            criterion prices on the dumped buffers -> echelon_prices.json
  figures           all figures + printed tables
"""
import json
import math
import os
import sys
import time

os.environ.setdefault("RMNP_DEV", "cpu")       # laptop CPU only
os.environ.setdefault("RMNP_RUNS", "/dev/null.json")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_rmnp_lm as H        # char-GPT harness: model, data, schedule, NS5, KronWhiten arm
import psgd as li_psgd

OUT = H.OUT
RUNS = os.path.join(OUT, "echelon_lm_runs.json")
RUNDIR = os.environ.get("ECH_RUNDIR", os.path.join(OUT, "..", "..", "output", "echelon_runs"))
BUFDIR = os.environ.get("ECH_BUFDIR", os.path.join(OUT, "..", "..", "output", "echelon_buffers"))
torch.set_num_threads(2)
MU = 0.95


# ============================================================ Echelon pieces
def cholqr(Y, passes=2, shift=1e-6):
    """Shifted CholeskyQR2 (Echelon's orthonormalization)."""
    for _ in range(passes):
        G = Y.T @ Y
        G = G + shift * G.diagonal().mean() * torch.eye(G.shape[0], dtype=Y.dtype)
        L, _ = torch.linalg.cholesky_ex(G)
        Y = torch.linalg.solve_triangular(L, Y.T, upper=False).T
    return Y


def ns5(Hm):
    """Muon's quintic on a (short x long) matrix, Frobenius-normalized input."""
    return H.ns5(Hm)


class EchelonState:
    def __init__(self, s, l, r, gen):
        self.U = torch.randn(s, r, generator=gen)
        self.z = torch.randn(l, 1, generator=gen)
        self.fresh = True


def echelon_step(X, st, tail="spec", iters=2, margin=1.05, head="ns5", lam=0.0, info=None):
    """One Echelon step on X (s x l, s <= l).  tail="spec": published tau =
    1.05 * 2-step power estimate of ||T||_2.  tail="rms": the whitening-
    criterion scalar tau = ||T||_F / sqrt(s - r) (no power iteration needed;
    lam > 0 is the ridged criterion's tau = sqrt(||T||_F^2/(s-r) + lam*ms(X)))."""
    s, l = X.shape
    U = st.U
    for _ in range(3 if st.fresh else 1):            # first call: 3 subspace steps
        V = cholqr(X.T @ U)
        U = cholqr(X @ V)
    st.U, st.fresh = U, False
    Hh = U.T @ X
    P = ns5(Hh) if head == "ns5" else polar(Hh)
    r = U.shape[1]
    if tail == "spec":
        z = st.z
        for _ in range(iters):
            z = z / z.norm().clamp_min(1e-30)
            w = X @ z - U @ (Hh @ z)
            e = w.norm()
            z = X.T @ w - Hh.T @ (U.T @ w)
        st.z = z
        tau = margin * e
    elif tail == "rms":
        tf2 = (X.pow(2).sum() - Hh.pow(2).sum()).clamp_min(0.0)
        tau = torch.sqrt(tf2 / max(s - r, 1) + lam * X.pow(2).mean())
    else:
        raise ValueError(tail)
    tau = tau.clamp_min(1e-30)
    O = X / tau + U @ (P - Hh / tau)
    if info is not None:
        info["tau"] = float(tau)
    return O


def polar(A):
    Uu, S, Vh = torch.linalg.svd(A, full_matrices=False)
    return Uu @ Vh


# ============================================================ one-sided Kron-LRA (Li's LRA law on a matrix factor)
def update_precond_lra_cols(UVd, Luvd, v, h, lr=0.1, betaL=0.9, both=False):
    """psgd.py's update_precond_lra, verbatim except that v and h may carry
    several columns (samples): the d-update sums its per-column gradient
    (psgd.py's line broadcasts only for a single column).  With one column
    this is exactly Li's law."""
    U, V, d = UVd
    Lu, Lv, Ld = Luvd
    UtU, VtV = U.t() @ U, V.t() @ V
    trUtU, trVtV = torch.sum(UtU.diagonal()), torch.sum(VtV.diagonal())
    rho = (trUtU / trVtV) ** (1 / 4)
    rho2 = rho * rho
    E = 0.1 * (UtU / rho2 - VtV * rho2) / (trUtU / rho2 + trVtV * rho2)
    E2 = 0.5 * E @ E
    U.div_(rho), V.mul_(rho)
    U.sub_(U @ (E - E2)), V.add_(V @ (E + E2))
    Qh = li_psgd.IpUVtmatvec(U, V, d * h)
    Ph = d * li_psgd.IpUVtmatvec(V, U, Qh)
    IpVtU = V.t().mm(U)
    IpVtU.diagonal().add_(1)
    invQtv = v / d
    LU, pivots = torch.linalg.lu_factor(li_psgd.lift2single(IpVtU))
    invQtv = invQtv - V.mm(torch.linalg.lu_solve(LU, pivots, li_psgd.lift2single(U.t().mm(invQtv)), adjoint=True).to(V.dtype))
    invPv = invQtv - U.mm(torch.linalg.lu_solve(LU, pivots, li_psgd.lift2single(V.t().mm(invQtv))).to(U.dtype))
    invPv = invPv / d
    Phh, vinvPv = (Ph * h).sum(1, keepdim=True), (v * invPv).sum(1, keepdim=True)   # <- column sum
    ell = torch.max(torch.abs(Phh)) + torch.max(torch.abs(vinvPv))
    Ld.data = torch.max(betaL * Ld + (1 - betaL) * ell, ell)
    d.sub_(lr / Ld * (Phh - vinvPv) * d)
    a, b = Qh, invQtv
    coin = torch.rand([]) < 0.5
    if both or coin:
        atV = a.t().mm(V)
        btV = b.t().mm(V)
        atVVt = atV.mm(V.t())
        btVVt = btV.mm(V.t())
        ell = (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(atVVt) +
               torch.linalg.vector_norm(b) * torch.linalg.vector_norm(btVVt))
        Lu.data = torch.max(betaL * Lu + (1 - betaL) * ell, ell)
        U.sub_(lr / Lu * (a.mm(atV.mm(IpVtU)) - b.mm(btV.mm(IpVtU))))
    if both or not coin:
        atU = a.t().mm(U)
        btU = b.t().mm(U)
        UUta = U.mm(atU.t())
        UUtb = U.mm(btU.t())
        ell = (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(UUta) +
               torch.linalg.vector_norm(b) * torch.linalg.vector_norm(UUtb))
        Lv.data = torch.max(betaL * Lv + (1 - betaL) * ell, ell)
        V.sub_(lr / Lv * ((a + V.mm(atU.t())).mm(atU) - (b + V.mm(btU.t())).mm(btU)))


class LRAOneSided:
    """psgd.py's LRA group Q = (I + U V^T) diag(d) used as the ONE-SIDED left
    Kronecker factor of an s x l matrix: P = Q^T Q acts on the s-dim side,
    fitted by Li's update_precond_lra with h = momentum (l columns = l
    samples) and v ~ N(0, I).  Its criterion is tr(P X X^T) + l tr(P^{-1})
    over P in {(I+UV^T)diag(d)}^T{...}: a superset of Echelon's spiked
    family (vector d instead of a scalar).  Rank r, same as Echelon."""

    def __init__(self, s, r, gen, dtype=torch.float32):
        U = torch.randn(s, r, generator=gen, dtype=dtype)
        V = torch.randn(s, r, generator=gen, dtype=dtype)
        self.UVd = [U * (0.1 ** 0.5 / U.norm()), V * (0.1 ** 0.5 / V.norm()), None]
        self.L = [torch.zeros([], dtype=dtype) for _ in range(3)]

    def warm(self, X):
        """Set Q to the closed-form whitening optimum over the scalar-d spiked family
        at the exact top-r frame of X (= Echelon's head with the criterion's rms tail):
        P = Q^T Q = sqrt(l) [F diag(1/S) F^T + (1/tau)(I - F F^T)], Q = P^{1/2} = d (I + U V^T)."""
        r = self.UVd[0].shape[1]
        F, S, _ = torch.linalg.svd(X, full_matrices=False)
        F, S = F[:, :r], S[:r].clamp_min(1e-30)
        k = max(X.shape[0] - r, 1)
        tau = torch.sqrt((X.pow(2).sum() - S.pow(2).sum()).clamp_min(1e-30) / k)
        c = X.shape[1] ** 0.25 * tau ** -0.5          # Li's criterion with l probe columns: P* carries sqrt(l)
        self.UVd = [F * (torch.sqrt(tau / S) - 1.0), F.clone(), c * torch.ones(X.shape[0], 1, dtype=X.dtype)]

    def step(self, X, lr_pre, damping=1e-9, betaL=0.9, nfit=1, warm=0, t=0, both=False, Xfit=None):
        """Fit on Xfit (default X; Li's whiten_grad=True: Xfit = gradient) and return P X."""
        Xa, X = X, (X if Xfit is None else Xfit)
        if warm and t % warm == 0:
            self.warm(X)
        if self.UVd[2] is None:
            self.UVd[2] = (X.pow(4).mean() + damping ** 4) ** (-1 / 8) * torch.ones(X.shape[0], 1, dtype=X.dtype)
        for _ in range(nfit):
            v = torch.randn_like(X)
            update_precond_lra_cols(self.UVd, self.L, v, X + damping * v, lr=lr_pre, betaL=betaL, both=both)
        return li_psgd.precond_grad_lra(self.UVd, Xa)


# ============================================================ training
def _orient(G):
    return (G, False) if G.shape[0] <= G.shape[1] else (G.T, True)


def _lrp(hyper, t):
    """lra1 preconditioner lr: constant lr_pre, then (if lrp_end is set) linear decay
    from fraction lrp_start of training to lrp_end at the last step."""
    a = hyper.get("lr_pre", 0.1)
    if "lrp_end" not in hyper:
        return a
    t0 = hyper.get("lrp_start", 0.7) * H.STEPS
    if t < t0:
        return a
    f = min(1.0, (t - t0) / max(1.0, H.STEPS - 1 - t0))
    return a + f * (hyper["lrp_end"] - a)


def run_lm(arm, lr, seed, hyper=None, dump=None):
    """Arms (matrix params only; embeddings/head/norms on AdamW 3e-3, as in
    exp_rmnp_lm).  Momentum: Echelon's Nesterov (EMA-normalized; scale-free
    arms are unaffected).  Spectral arms use the published shape factor
    sqrt(max(1, rows/cols)).
      muon        NS5 of the Nesterov momentum
      echelon     Echelon as published (rank r, CholQR2 frame, NS5 head, tau = 1.05*2-iter est.)
      echelon_rms same frame and head, criterion-optimal tail scalar tau = ||T||_F/sqrt(s-r)
      lra1        online Li-LRA one-sided factor (rank r + diag), psgd.py law, RMS clip 1
      kron        psgd.py KronWhiten via exp_rmnp_lm.run_lm (its own EMA momentum)"""
    hyper = dict(hyper or {})
    if arm in ("kron", "kron_inf"):
        curve, _ = H.run_lm(arm, lr, seed, hyper)
        return curve, {}
    model = H.make_model(1234 + seed)
    mats, rest = model.split_params()
    adam = torch.optim.AdamW(rest, lr=H.LR_ADAMW, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    gen = torch.Generator().manual_seed(20_000 + seed)
    torch.manual_seed(10_000 + seed)
    r = int(hyper.get("r", 32))
    bufs = [torch.zeros_like(p) for p in mats]
    states = []
    for p in mats:
        s, l = sorted(p.shape)
        if arm.startswith("echelon"):
            states.append(EchelonState(s, l, r, gen))
        elif arm == "lra1":
            states.append(LRAOneSided(s, r, gen))
        elif arm == "kronN":   # psgd.py's Kron factors + Q0.5EQ1.5 law, fed Echelon's Nesterov stream
            states.append(li_psgd.init_kron(p.detach().squeeze(), hyper.get("init_scale", 1.0), float("inf"),
                                            hyper.get("max_skew", 1.0), "Q0.5EQ1.5"))
        else:
            states.append(None)
    if arm == "lra_net":   # Li's LRAWhiten as published: ONE rank-r + diag preconditioner on all hidden matrices, flattened
        nP = sum(p.numel() for p in mats)
        rr_ = int(hyper.get("r", 10))
        Ug = torch.randn(nP, rr_, generator=gen); Ug *= 0.1 ** 0.5 / Ug.norm()
        Vg = torch.randn(nP, rr_, generator=gen); Vg *= 0.1 ** 0.5 / Vg.norm()
        net = {"UVd": [Ug, Vg], "L": [li_psgd.lift2single(torch.zeros([])) for _ in range(3)]}
    if arm == "lra_grp":   # one-sided LRA with ONE frame shared by a group of matrices (columns stacked side by side)
        roles = [n.split(".")[1] for n in H.MAT_NAMES]          # qkv, proj, fc1, fc2 per layer
        key = (lambda n: n) if hyper.get("grp", "role") == "role" else \
              (lambda n: "read" if n in ("qkv", "fc1") else "write")   # oriented short side: residual input / output
        groups = {}
        for k, n in enumerate(roles):
            groups.setdefault(key(n), []).append(k)
        gstate = {gk: LRAOneSided(sorted(mats[ks[0]].shape)[0], r, gen) for gk, ks in groups.items()}
    curve, diag = [], {"tau_over_true": [], "onorm": []}
    dumps = {}
    for t in range(H.STEPS):
        for grp in adam.param_groups:
            grp["lr"] = H.LR_ADAMW * H.sched(t)
        x, y = H.get_batch("train", g)
        loss = model(x, y)
        adam.zero_grad(set_to_none=True)
        for p in mats:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            if arm == "kronN":
                pres = []
                for p, buf, st in zip(mats, bufs, states):
                    buf.mul_(MU).add_(p.grad, alpha=1 - MU)
                    M = p.grad.mul(1 - MU).add(buf, alpha=MU)
                    li_psgd.update_precond_kron_whiten_q0p5eq1p5(*st, M, lr=hyper.get("lr_pre", 1.0),
                                                                 betaL=0.9, damping=hyper.get("damping", 1e-9))
                    q = li_psgd.precond_grad_kron(*st, M)
                    if hyper.get("shape", 0):    # Echelon/Muon's shape factor sqrt(max(1, rows/cols))
                        q = q * math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                    pres.append(q)
                amp = torch.sqrt(sum((q * q).sum() for q in pres) / sum(q.numel() for q in pres))
                lr_t = lr * H.sched(t) * (min(1.0, 1.0 / float(amp)) if hyper.get("clip", 1.0) else 1.0)
                for p, q in zip(mats, pres):
                    p.sub_(lr_t * q.view_as(p))
                adam.step()
                bufs_done = True
            elif arm == "lra_grp":
                Xs, trs = [], []
                for p, buf in zip(mats, bufs):
                    buf.mul_(MU).add_(p.grad, alpha=1 - MU)
                    X, tr = _orient(p.grad.mul(1 - MU).add(buf, alpha=MU))
                    Xs.append(X); trs.append(tr)
                for gk, ks in groups.items():
                    Xg = torch.cat([Xs[k] for k in ks], dim=1)
                    Og = gstate[gk].step(Xg, _lrp(hyper, t), betaL=hyper.get("betaL", 0.9), nfit=int(hyper.get("nfit", 1)),
                                        warm=int(hyper.get("warm", 0)), t=t)
                    c0 = 0
                    for k in ks:
                        O = Og[:, c0:c0 + Xs[k].shape[1]]; c0 += Xs[k].shape[1]
                        amp = O.pow(2).mean().sqrt()
                        if amp > 1.0:
                            O = O / amp
                        if not torch.isfinite(O).all():
                            O = torch.zeros_like(O)
                        mats[k].sub_(lr * H.sched(t) * (O.T if trs[k] else O))
                adam.step()
                bufs_done = True
            elif arm == "lra_net":
                Ms = []
                for p, buf in zip(mats, bufs):
                    buf.mul_(MU).add_(p.grad, alpha=1 - MU)
                    Ms.append(p.grad.mul(1 - MU).add(buf, alpha=MU).reshape(-1, 1))
                m = torch.cat(Ms)
                if len(net["UVd"]) < 3:   # psgd.py's on-the-fly init of d
                    net["UVd"].append((m.pow(4).mean() + 1e-36) ** (-1 / 8) * torch.ones_like(m))
                for _ in range(int(hyper.get("nfit", 1))):
                    li_psgd.update_precond_lra_whiten(net["UVd"], net["L"], m, lr=_lrp(hyper, t),
                                                      betaL=hyper.get("betaL", 0.9), damping=hyper.get("damping", 1e-9))
                q = li_psgd.precond_grad_lra(net["UVd"], m)
                amp = float(q.pow(2).mean().sqrt())
                lr_t = lr * H.sched(t) * min(1.0, 1.0 / amp)
                if not math.isfinite(amp):
                    lr_t, q = 0.0, torch.zeros_like(q)
                i = 0
                for p in mats:
                    p.sub_(lr_t * q[i:i + p.numel()].view_as(p)); i += p.numel()
                adam.step()
                bufs_done = True
            else:
                bufs_done = False
            for k, (p, buf, st) in enumerate(zip(mats, bufs, states)):
                if bufs_done:
                    break
                buf.mul_(MU).add_(p.grad, alpha=1 - MU)
                M = p.grad.mul(1 - MU).add(buf, alpha=MU)          # Nesterov look-ahead
                X, tr = _orient(M)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                if arm == "muon":
                    O = ns5(X)
                elif arm == "echelon":
                    O = echelon_step(X, st, "spec", iters=hyper.get("iters", 2), margin=hyper.get("margin", 1.05))
                elif arm == "echelon_rms":
                    O = echelon_step(X, st, "rms", lam=hyper.get("lam", 0.0))
                elif arm == "lra1":
                    O = st.step(X, _lrp(hyper, t), betaL=hyper.get("betaL", 0.9), nfit=int(hyper.get("nfit", 1)), warm=int(hyper.get("warm", 0)), t=t,
                                both=bool(hyper.get("both", 0)),
                                Xfit=(_orient(p.grad)[0] if hyper.get("fitgrad", 0) else None))
                    amp = O.pow(2).mean().sqrt()
                    if amp > 1.0:
                        O = O / amp
                    scale = 1.0
                else:
                    raise ValueError(arm)
                if not torch.isfinite(O).all():
                    O = torch.zeros_like(O)
                p.sub_(lr * H.sched(t) * scale * (O.T if tr else O))
            if not bufs_done:
                adam.step()
        if dump is not None and (t + 1) in dump:
            dumps[t + 1] = {"M": [_orient(p.grad.mul(1 - MU).add(b, alpha=MU))[0].numpy().astype(np.float64)
                                  for p, b in zip(mats, bufs)],
                            "U": [st.U.numpy().astype(np.float64) if isinstance(st, EchelonState) else None
                                  for st in states]}
        if t % H.EVAL_EVERY == 0 or t == H.STEPS - 1:
            v = H.val_loss(model)
            curve.append((t, v))
            if not np.isfinite(v):
                return curve + [(H.STEPS - 1, float("inf"))], dumps
    return curve, dumps


# ============================================================ run store / parallel driver
def _key(arm, lr, hyper, seed):
    return json.dumps([arm, lr, hyper or {}, seed], sort_keys=True)


def load_runs():
    runs = {}
    if os.path.exists(RUNS):
        for rr in json.load(open(RUNS))["runs"]:
            runs[_key(rr["arm"], rr["lr"], rr["hyper"], rr["seed"])] = rr
    if os.path.isdir(RUNDIR):
        for fn in os.listdir(RUNDIR):
            if fn.endswith(".json"):
                rr = json.load(open(os.path.join(RUNDIR, fn)))
                runs[_key(rr["arm"], rr["lr"], rr["hyper"], rr["seed"])] = rr
    return runs


def _job(job):
    arm, lr, seed, hyper, role = job
    torch.set_num_threads(2)
    t0 = time.time()
    try:
        curve, _ = run_lm(arm, lr, seed, hyper)
    except Exception as e:
        print("FAILED", job, repr(e), flush=True)
        return None
    rr = {"arm": arm, "lr": lr, "hyper": hyper, "seed": seed, "role": role, "final": curve[-1][1],
          "curve": curve, "wall_s": time.time() - t0}
    import hashlib
    h = hashlib.md5(_key(arm, lr, hyper, seed).encode()).hexdigest()[:16]
    os.makedirs(RUNDIR, exist_ok=True)
    with open(os.path.join(RUNDIR, f"{arm}_{h}.json"), "w") as f:
        json.dump(rr, f)
    print(f"[{role}] {arm:12s} lr={lr:g} {json.dumps(hyper, sort_keys=True)} seed={seed}: "
          f"{rr['final']:.4f} ({rr['wall_s']:.0f}s)", flush=True)
    return rr


def run_jobs(jobs, procs=4):
    have = load_runs()
    todo = [j for j in jobs if _key(j[0], j[1], j[3], j[2]) not in have]
    print(f"{len(todo)} runs to do ({len(jobs) - len(todo)} cached)", flush=True)
    if not todo:
        return
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(procs, len(todo))) as pool:
        pool.map(_job, todo, chunksize=1)
    consolidate()


def consolidate():
    runs = load_runs()
    out = {"protocol": {**H._protocol(), "momentum": "Nesterov, EMA-normalized: Mbar <- 0.95 Mbar + 0.05 G; "
                        "M = 0.05 G + 0.95 Mbar (kron: psgd.py's own EMA)",
                        "spectral_shape_factor": "sqrt(max(1, rows/cols)) for muon/echelon/echelon_rms",
                        "rank": "r = 32 of short side 128 (1/4, the ratio of Echelon's own char model) unless hyper.r"},
           "runs": sorted(runs.values(), key=lambda rr: (rr["arm"], rr["lr"], json.dumps(rr["hyper"], sort_keys=True), rr["seed"]))}
    with open(RUNS, "w") as f:
        json.dump(out, f)
    print(f"consolidated {len(runs)} runs -> {RUNS}")


def table(arm=None, role=None):
    runs = load_runs()
    rows = {}
    for rr in runs.values():
        if (arm and rr["arm"] != arm) or (role and rr["role"] != role):
            continue
        rows.setdefault((rr["arm"], rr["lr"], json.dumps(rr["hyper"], sort_keys=True)), {})[rr["seed"]] = rr["final"]
    for k in sorted(rows):
        v = rows[k]
        print(f"{k[0]:12s} lr={k[1]:<8g} {k[2]:40s} " + " ".join(f"s{s}:{v[s]:.4f}" for s in sorted(v))
              + (f"   mean {np.mean(list(v.values())):.4f}" if len(v) > 1 else ""))


def paired(a, b, seeds):
    """a, b = (arm, lr, hyper)."""
    runs = load_runs()
    fa = [runs[_key(a[0], a[1], a[2], s)]["final"] for s in seeds]
    fb = [runs[_key(b[0], b[1], b[2], s)]["final"] for s in seeds]
    d = np.array(fa) - np.array(fb)
    from scipy import stats
    se = d.std(ddof=1) / math.sqrt(len(d))
    tq = stats.t.ppf(0.975, len(d) - 1)
    return {"a": fa, "b": fb, "diffs": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "ci95": [float(d.mean() - tq * se), float(d.mean() + tq * se)]}


# ============================================================ criterion algebra (numpy, float64)
def crit_terms(X, Pc):
    """(a, b) with c(alpha Pc) = alpha a + b / alpha;  a = tr(Pc X X^T) = <X, Pc X>,
    b = l tr(Pc^{-1}).  Scale-optimized value 2 sqrt(a b)."""
    s, l = X.shape
    a = float(np.sum(X * (Pc @ X)))
    b = l * float(np.trace(np.linalg.inv(Pc)))
    return a, b


def spiked(U, A, c):
    s = U.shape[0]
    return U @ A @ U.T + c * (np.eye(s) - U @ U.T)


def inv_sqrt_psd(G):
    w, Q = np.linalg.eigh((G + G.T) / 2)
    return (Q * np.maximum(w, 1e-300) ** -0.5) @ Q.T


def family_values(X, U, tau):
    """Scale-optimized criterion values / (2 sqrt(l)) for one matrix X (s x l)
    and frame U (s x r):  muon = ||X||_*;  spiked-optimal (frame U) =
    ||H||_* + sqrt(s-r) ||T||_F;  echelon (head + 1/tau tail) =
    sqrt((||H||_* + ||T||_F^2/tau)(||H||_* + (s-r) tau));  scalar-only (r=0) =
    sqrt(s) ||X||_F."""
    s, l = X.shape
    r = U.shape[1]
    Hh = U.T @ X
    T = X - U @ Hh
    hn = np.linalg.svd(Hh, compute_uv=False).sum()
    tf = np.linalg.norm(T)
    k = s - r
    return {"muon": float(np.linalg.svd(X, compute_uv=False).sum()),
            "spiked_opt": float(hn + math.sqrt(k) * tf),
            "echelon": float(math.sqrt((hn + tf ** 2 / tau) * (hn + k * tau))),
            "scalar": float(math.sqrt(s) * np.linalg.norm(X)),
            "tail_rms": float(tf / math.sqrt(k)), "tail_max": float(np.linalg.norm(T, 2)), "tau": float(tau)}


# ============================================================ verification
def verify():
    rng = np.random.default_rng(0)
    res = {}
    tt = lambda a: torch.from_numpy(a)

    def rand_X(s, l, decay=0.6):
        A = rng.standard_normal((s, l))
        Uu, _, Vh = np.linalg.svd(A, full_matrices=False)
        sig = (1 + np.arange(s)) ** -decay * np.exp(0.2 * rng.standard_normal(s))
        return (Uu * np.sort(sig)[::-1]) @ Vh

    s, l, r = 24, 40, 6
    X = rand_X(s, l)
    Ue = np.linalg.svd(X)[0][:, :r]
    Us = np.linalg.qr(Ue + 0.4 * rng.standard_normal((s, r)))[0]       # stale frame
    # E1: Echelon output = spiked left preconditioner applied to X, any orthonormal frame, any tau>0
    worst = 0.0
    for U in (Ue, Us):
        Hh = U.T @ X
        T = X - U @ Hh
        for tau in (np.linalg.norm(T, 2), 0.37):
            O = U @ polar(tt(Hh)).numpy() + T / tau
            Pc = spiked(U, inv_sqrt_psd(Hh @ Hh.T), 1 / tau)
            worst = max(worst, np.linalg.norm(O - Pc @ X) / np.linalg.norm(O))
    res["E1_preconditioner_identity_relerr"] = worst
    # E2: exact frame, tau = sigma_{r+1}: the spectral clip
    Uu, sig, Vh = np.linalg.svd(X, full_matrices=False)
    Hh = Ue.T @ X
    O = Ue @ polar(tt(Hh)).numpy() + (X - Ue @ Hh) / sig[r]
    clip = (Uu * np.minimum(1, sig / sig[r])) @ Vh
    res["E2_spectral_clip_relerr"] = float(np.linalg.norm(O - clip) / np.linalg.norm(clip))
    # E3: criterion minimizer over the spiked family at fixed (stale) frame: closed form vs numerical
    from scipy.optimize import minimize
    U = Us
    Hh = U.T @ X
    T = X - U @ Hh
    k = s - r

    def crit(theta):
        Lm = np.zeros((r, r))
        Lm[np.tril_indices(r)] = theta[:-1]
        A = Lm @ Lm.T + 1e-12 * np.eye(r)
        c = math.exp(theta[-1])
        a, b = crit_terms(X, spiked(U, A, c))
        return a + b
    th0 = np.concatenate([np.eye(r)[np.tril_indices(r)], [0.0]])
    opt = minimize(crit, th0, method="BFGS", options={"gtol": 1e-10, "maxiter": 20000})
    A_cf = math.sqrt(l) * inv_sqrt_psd(Hh @ Hh.T)
    c_cf = math.sqrt(l) * math.sqrt(k) / np.linalg.norm(T)
    v_cf = 2 * math.sqrt(l) * (np.linalg.svd(Hh, compute_uv=False).sum() + math.sqrt(k) * np.linalg.norm(T))
    a, b = crit_terms(X, spiked(U, A_cf, c_cf))
    Lm = np.zeros((r, r)); Lm[np.tril_indices(r)] = opt.x[:-1]
    res["E3_value_closed_form"] = v_cf
    res["E3_value_at_closed_form_relerr"] = abs(a + b - v_cf) / v_cf
    res["E3_numerical_min_relgap"] = (opt.fun - v_cf) / v_cf
    res["E3_c_numerical_over_closed"] = math.exp(opt.x[-1]) / c_cf
    res["E3_A_relerr"] = float(np.linalg.norm(Lm @ Lm.T - A_cf) / np.linalg.norm(A_cf))
    # E4: tau price: scale-optimized value of Echelon's scalar = CS bound, equality iff tau = rms
    hn = np.linalg.svd(Hh, compute_uv=False).sum()
    tf = np.linalg.norm(T)
    taus = np.geomspace(0.2, 5, 400) * tf / math.sqrt(k)
    vals = [2 * math.sqrt(crit_terms(X, spiked(U, inv_sqrt_psd(Hh @ Hh.T), 1 / t))[0]
                          * crit_terms(X, spiked(U, inv_sqrt_psd(Hh @ Hh.T), 1 / t))[1]) for t in taus]
    form = [2 * math.sqrt(l) * math.sqrt((hn + tf ** 2 / t) * (hn + k * t)) for t in taus]
    res["E4_formula_relerr"] = float(np.max(np.abs(np.array(vals) - np.array(form)) / np.array(form)))
    res["E4_argmin_tau_over_rms"] = float(taus[int(np.argmin(vals))] / (tf / math.sqrt(k)))
    res["E4_min_over_closed_form"] = float(min(vals) / v_cf)
    # E5: score kappa = <X,O>/(||X||_* ||O||_2) over tau, exact frame: argmax at tau = sigma_{r+1}
    Hh_e = Ue.T @ X
    Te = X - Ue @ Hh_e
    taus2 = np.geomspace(0.2, 5, 801) * sig[r]
    kap = []
    for t in taus2:
        O = Ue @ polar(tt(Hh_e)).numpy() + Te / t
        kap.append(np.sum(X * O) / (sig.sum() * np.linalg.norm(O, 2)))
    res["E5_score_argmax_tau_over_sigma_r+1"] = float(taus2[int(np.argmax(kap))] / sig[r])
    # E6: ||O||_F^2 = s for the criterion scalar (exact polar head), any frame
    O = Us @ polar(tt(Hh)).numpy() + T / (tf / math.sqrt(k))
    res["E6_frob_sq_over_s"] = float(np.linalg.norm(O) ** 2 / s)
    # E7: spiked factor = an element of Li's LRA group Q=(I+UV^T)diag(d), d scalar
    A = inv_sqrt_psd(Hh @ Hh.T)
    c = 1 / np.linalg.norm(T, 2)
    w, R = np.linalg.eigh(A)
    Uf = U @ R                                   # rotate frame to A's eigenbasis
    sq = np.sqrt(w / c)                          # Q = sqrt(c)(I + Uf diag(sq-1) Uf^T)
    Ul = Uf * (sq - 1)
    Vl = Uf.copy()
    d = math.sqrt(c) * np.ones((s, 1))
    Qli = (np.eye(s) + Ul @ Vl.T) * d.T          # (I + U V^T) diag(d)
    Pc = spiked(U, A, c)
    res["E7_lra_group_relerr"] = float(np.linalg.norm(Qli.T @ Qli - Pc) / np.linalg.norm(Pc))
    pg = li_psgd.precond_grad_lra([tt(Vl), tt(Ul), tt(d)], tt(X)).numpy()   # psgd.py's own apply
    # precond_grad_lra computes (I+UV^T) d (I+VU^T) d g ... check against Pc X with the
    # roles of U,V as psgd.py defines Q = (I + U V^T) diag(d); P = Q^T Q
    pg2 = li_psgd.precond_grad_lra([tt(Ul), tt(Vl), tt(d)], tt(X)).numpy()
    res["E7_psgd_precond_grad_lra_relerr"] = float(min(np.linalg.norm(pg - Pc @ X), np.linalg.norm(pg2 - Pc @ X))
                                                   / np.linalg.norm(Pc @ X))
    # E8: two CholQR half-steps span = orth(X X^T U) span (one block power step)
    U0 = np.linalg.qr(rng.standard_normal((s, r)))[0]
    U1 = cholqr(tt(X @ cholqr(tt(X.T @ U0)).numpy())).numpy()
    U2 = np.linalg.qr(X @ X.T @ U0)[0]
    res["E8_power_step_subspace_dist"] = float(np.linalg.norm(U1 @ U1.T - U2 @ U2.T, 2))
    # E9: price ordering + sqrt(2) bound for the criterion scalar fails, the clip holds
    O_spec = Us @ polar(tt(Hh)).numpy() + T / np.linalg.norm(T, 2)
    res["E9_onorm_spec_stale"] = float(np.linalg.norm(O_spec, 2))
    res["E9_onorm_rms_stale"] = float(np.linalg.norm(O, 2))
    res["E9_rms_tail_ratio_sigmamax_over_rms"] = float(np.linalg.norm(T, 2) / (tf / math.sqrt(k)))
    # E10: Li's LRA law on a frozen X lowers the criterion to at most the spiked optimum
    # (superset family: rank r + vector diag)
    torch.manual_seed(0)
    lra = LRAOneSided(s, r, torch.Generator().manual_seed(1), dtype=torch.float64)
    Xt = tt(X)
    for it in range(20000):
        lra.step(Xt, 0.05 if it < 15000 else 0.01)
    Ul_, Vl_, d_ = [z.numpy() for z in lra.UVd]
    Qf = (np.eye(s) + Ul_ @ Vl_.T) * d_.T
    a, b = crit_terms(X, Qf.T @ Qf)
    Ub = np.linalg.svd(X)[0][:, :r]
    best_spiked = 2 * math.sqrt(l) * family_values(X, Ub, 1.0)["spiked_opt"]
    res["E10_li_lra_value_over_spiked_topr_opt"] = (a + b) / best_spiked
    res["E10_li_lra_value_over_muon"] = (a + b) / (2 * math.sqrt(l) * sig.sum())
    for k_, v_ in res.items():
        print(f"{k_:45s} {v_:.3e}" if isinstance(v_, float) else f"{k_:45s} {v_}")
    with open(os.path.join(OUT, "echelon_verify.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


# ============================================================ live buffers and prices
RANKS = (4, 8, 16, 32, 64, 96)


def dump_buffers(tag, arm, lr, hyper, steps, seed=0, width=None, layers=None, nsteps=None):
    """Train one run and save its Nesterov momentum buffers (oriented s x l)
    and, for Echelon, its live frame, at the given steps."""
    if width:
        H.D, H.NL = width, layers
    if nsteps:
        H.STEPS = nsteps
    t0 = time.time()
    curve, dumps = run_lm(arm, lr, seed, hyper, dump=set(steps))
    os.makedirs(BUFDIR, exist_ok=True)
    arrs = {}
    for st, d in dumps.items():
        for k, M in enumerate(d["M"]):
            arrs[f"s{st}_M{k}"] = M
            if d["U"][k] is not None:
                arrs[f"s{st}_U{k}"] = d["U"][k]
    np.savez_compressed(os.path.join(BUFDIR, f"{tag}.npz"), **arrs)
    meta = {"tag": tag, "arm": arm, "lr": lr, "hyper": hyper, "seed": seed, "steps": list(steps),
            "width": H.D, "layers": H.NL, "train_steps": H.STEPS, "final_val": curve[-1][1],
            "names": [f"L{l}.{n}" for l in range(H.NL) for n in ("qkv", "proj", "fc1", "fc2")],
            "wall_s": time.time() - t0}
    with open(os.path.join(BUFDIR, f"{tag}.json"), "w") as f:
        json.dump(meta, f)
    print(f"dumped {tag}: final val {curve[-1][1]:.4f} ({meta['wall_s']:.0f}s)", flush=True)


def best_aligned_frame_value(sig, r):
    """min over SVD-aligned frames (head = top k + bottom r-k singular
    directions, tail = a contiguous middle block) of ||H||_* + sqrt(s-r)||T||_F."""
    s = len(sig)
    best, kbest = None, None
    for k in range(r + 1):
        head = np.concatenate([sig[:k], sig[s - (r - k):]]) if r - k > 0 else sig[:k]
        tail = sig[k:s - (r - k)]
        v = head.sum() + math.sqrt(s - r) * np.linalg.norm(tail)
        if best is None or v < best:
            best, kbest = v, k
    return best, kbest


def price_matrix(X, U_live=None):
    s, l = X.shape
    Uu, sig, _ = np.linalg.svd(X, full_matrices=False)
    muon = sig.sum()
    out = {"shape": [s, l], "muon": float(muon), "scalar_pct": float(100 * (math.sqrt(s) * np.linalg.norm(X) - muon) / muon),
           "by_r": {}}
    for r in RANKS:
        if r >= s:
            continue
        U = Uu[:, :r]
        fv = family_values(X, U, sig[r])                 # exact frame, tau = sigma_{r+1} = ||T||_2
        ba, kb = best_aligned_frame_value(sig, r)
        tail = sig[r:]
        out["by_r"][r] = {
            "spiked_opt_pct": 100 * (fv["spiked_opt"] - muon) / muon,
            "echelon_pct": 100 * (fv["echelon"] - muon) / muon,
            "rho": fv["tail_max"] / fv["tail_rms"],
            "best_aligned_pct": 100 * (ba - muon) / muon, "best_aligned_k_top": kb,
            # update Frobenius^2 / s and the paper's flatness (stable rank / s), exact polar head
            "frob2_over_s_echelon": float((r + (tail ** 2).sum() / sig[r] ** 2) / s),
            "frob2_over_s_rms": 1.0,
            "srank_over_s_echelon": float((r + (tail ** 2).sum() / sig[r] ** 2) / s),
            "srank_over_s_rms": float(s / (fv["tail_max"] / fv["tail_rms"]) ** 2 / s),
        }
    if U_live is not None:
        r = U_live.shape[1]
        T = X - U_live @ (U_live.T @ X)
        fv = family_values(X, U_live, np.linalg.norm(T, 2))
        # principal angles live frame vs top-r
        cosines = np.linalg.svd(U_live.T @ Uu[:, :r], compute_uv=False)
        out["live"] = {"r": r, "spiked_opt_pct": 100 * (fv["spiked_opt"] - muon) / muon,
                       "echelon_pct": 100 * (fv["echelon"] - muon) / muon,
                       "rho": fv["tail_max"] / fv["tail_rms"],
                       "max_angle_deg": float(np.degrees(np.arccos(np.clip(cosines.min(), -1, 1)))),
                       "mean_cos2": float((cosines ** 2).mean())}
    return out


def prices():
    res = {}
    for fn in sorted(os.listdir(BUFDIR)):
        if not fn.endswith(".json"):
            continue
        meta = json.load(open(os.path.join(BUFDIR, fn)))
        z = np.load(os.path.join(BUFDIR, meta["tag"] + ".npz"))
        res[meta["tag"]] = {"meta": meta, "snapshots": {}}
        for st in meta["steps"]:
            mats = []
            for k, name in enumerate(meta["names"]):
                X = z[f"s{st}_M{k}"]
                U = z[f"s{st}_U{k}"] if f"s{st}_U{k}" in z else None
                pm = price_matrix(X, U)
                pm["name"] = name
                mats.append(pm)
            summ = {}
            for r in RANKS:
                rows = [m["by_r"][r] for m in mats if r in m["by_r"]]
                if not rows:
                    continue
                summ[r] = {key: float(np.mean([q[key] for q in rows])) for key in rows[0]}
                summ[r]["echelon_pct_range"] = [float(min(q["echelon_pct"] for q in rows)), float(max(q["echelon_pct"] for q in rows))]
                summ[r]["spiked_opt_pct_range"] = [float(min(q["spiked_opt_pct"] for q in rows)), float(max(q["spiked_opt_pct"] for q in rows))]
                summ[r]["share_of_echelon_price_from_scalar_pct"] = float(np.mean(
                    [100 * (q["echelon_pct"] - q["spiked_opt_pct"]) / q["echelon_pct"] for q in rows]))
            live = [m["live"] for m in mats if "live" in m]
            if live:
                summ["live"] = {key: float(np.mean([q[key] for q in live])) for key in live[0]}
            summ["scalar_pct"] = float(np.mean([m["scalar_pct"] for m in mats]))
            res[meta["tag"]]["snapshots"][st] = {"matrices": mats, "summary": summ}
            print(f"== {meta['tag']} step {st} (width {meta['width']}, {len(mats)} matrices); r=0 scalar {summ['scalar_pct']:.0f}%")
            for r in RANKS:
                if r in summ:
                    q = summ[r]
                    print(f"  r={r:3d}: spiked-opt {q['spiked_opt_pct']:6.1f}%  Echelon {q['echelon_pct']:6.1f}% "
                          f"(scalar share {q['share_of_echelon_price_from_scalar_pct']:.0f}%)  rho {q['rho']:.2f}  "
                          f"best-aligned {q['best_aligned_pct']:6.1f}%  srank/s ech {q['srank_over_s_echelon']:.2f} rms {q['srank_over_s_rms']:.2f}")
            if live:
                print("  live frame:", {k: round(v, 3) for k, v in summ["live"].items()})
    with open(os.path.join(OUT, "echelon_prices.json"), "w") as f:
        json.dump(res, f, indent=1)


# ============================================================ figures
C_BG, C_TEXT, C_GRID = "#e8e4df", "#12151a", "#d4cfc9"
C_PSGD, C_CMP, C_ALT, C_GOLD = "#7a3535", "#4c5159", "#9299a3", "#b8a06a"


def style():
    return H.style()


def fig_two_charts(tag="muon_d128", step=None, mat="L1.fc1", r=32):
    """Left: the singular-value map of Muon (NS5), Echelon (exact frame, clip at
    sigma_{r+1}) and the whitening corner (tail / rms) on one live buffer.
    Right: criterion excess and score kappa against the tail divisor tau."""
    plt = style()
    meta = json.load(open(os.path.join(BUFDIR, tag + ".json")))
    step = step or meta["steps"][-1]
    z = np.load(os.path.join(BUFDIR, tag + ".npz"))
    X = z[f"s{step}_M{meta['names'].index(mat)}"]
    s, l = X.shape
    Uu, sig, Vh = np.linalg.svd(X, full_matrices=False)
    k = s - r
    ns = np.linalg.svd(ns5(torch.from_numpy(X)).numpy(), compute_uv=False)
    # NS5 acts on singular values monotonically: sort both
    ech = np.minimum(1, sig / sig[r])
    rms = np.linalg.norm(sig[r:]) / math.sqrt(k)
    wht = np.where(np.arange(s) < r, 1.0, sig / rms)
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.4))
    i = np.arange(1, s + 1)
    ax[0].plot(i, np.sort(ns)[::-1], color=C_CMP, lw=1.8, label="Muon (NS5)")
    ax[0].plot(i, ech, color=C_ALT, lw=1.8, ls="--", label=f"Echelon, r={r}: tail / $\\sigma_{{r+1}}$")
    ax[0].plot(i, wht, color=C_PSGD, lw=2.2, label=f"whitening corner, r={r}: tail / rms")
    ax[0].axvline(r + 0.5, color=C_GRID, lw=1)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("singular direction $i$ of the momentum (largest first)")
    ax[0].set_ylabel("output singular value")
    ax[0].set_title(f"{mat} momentum, {s}x{l}, step {step}", fontsize=12)
    ax[0].legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax[0].grid(True)
    Hh = Uu[:, :r].T @ X
    T = X - Uu[:, :r] @ Hh
    hn, tf = sig[:r].sum(), np.linalg.norm(T)
    taus = np.geomspace(0.3, 6, 400) * rms
    crit = np.array([math.sqrt((hn + tf ** 2 / t) * (hn + k * t)) for t in taus])
    opt = hn + math.sqrt(k) * tf
    kap = np.array([(hn + tf ** 2 / t) / (sig.sum() * max(1, sig[r] / t)) for t in taus])
    ax[1].plot(taus / rms, 100 * (crit - opt) / sig.sum(), color=C_PSGD, lw=2.2,
               label="whitening criterion: excess over its\nminimum (% of Muon value)")
    ax2 = ax[1].twinx()
    ax2.plot(taus / rms, kap, color=C_CMP, lw=1.8, ls="--", label="score $\\kappa$ (Echelon's convergence certificate)")
    ax2.set_ylabel("score $\\kappa = \\langle M,O\\rangle/(\\|M\\|_*\\|O\\|_2)$", color=C_CMP)
    ax2.spines["right"].set_visible(True)
    ax[1].axvline(1.0, color=C_PSGD, lw=1, ls=":")
    ax[1].axvline(sig[r] / rms, color=C_CMP, lw=1, ls=":")
    ax[1].text(1.0, ax[1].get_ylim()[1] * 0.55, " rms", color=C_PSGD, fontsize=11.5)
    ax[1].text(sig[r] / rms, ax[1].get_ylim()[1] * 0.45, " $\\|T\\|_2$", color=C_CMP, fontsize=11.5)
    ax[1].set_xscale("log")
    ax[1].set_xticks([0.3, 0.5, 1, 2, 4, 6])
    ax[1].set_xticklabels(["0.3", "0.5", "1", "2", "4", "6"])
    ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
    ax[1].set_xlabel("tail divisor $\\tau$ / rms of the tail singular values")
    ax[1].set_ylabel("criterion excess (%)", color=C_PSGD)
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax[1].grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "echelon_two_scalars.png"))
    print("wrote echelon_two_scalars.png")


def fig_prices():
    plt = style()
    P = json.load(open(os.path.join(OUT, "echelon_prices.json")))
    tpu = os.path.join(OUT, "tpu_echelon_prices_d768.json")
    if os.path.exists(tpu):     # tpu_bench/echelon_price_bufs.py on the 134M Muon buffers
        Q = json.load(open(tpu))
        P["tpu_d768"] = {"meta": {"arm": "Muon (TPU)", "width": 768, "layers": 12},
                         "snapshots": {k: {"summary": v["summary"]} for k, v in Q["snapshots"].items()}}
    tags = [t for t in P if P[t]["snapshots"]]
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, len(tags), figsize=(3.8 * len(tags), 5.2), squeeze=False)
    for ax, tag in zip(axes[0], tags):
        meta = P[tag]["meta"]
        for j, (st, snap) in enumerate(sorted(P[tag]["snapshots"].items(), key=lambda kv: int(kv[0]))):
            sm = snap["summary"]
            rs = [int(r) for r in sm if r.isdigit()]
            last = j == len(P[tag]["snapshots"]) - 1
            ls = "-" if last else ":"
            snap_lab = "final snapshot (solid)" if last else "earlier snapshot (dotted)"
            ax.plot(rs, [sm[str(r)]["echelon_pct"] for r in rs], color=C_CMP, ls=ls, marker="o", ms=3,
                    label=f"Echelon's scalar, {snap_lab}")
            ax.plot(rs, [sm[str(r)]["spiked_opt_pct"] for r in rs], color=C_PSGD, ls=ls, marker="o", ms=3,
                    label=f"criterion scalar, {snap_lab}")
            if "live" in sm:
                ax.plot([sm["live"]["r"]], [sm["live"]["echelon_pct"]], marker="*", ms=12, color=C_CMP, ls="none")
                ax.plot([sm["live"]["r"]], [sm["live"]["spiked_opt_pct"]], marker="*", ms=12, color=C_PSGD, ls="none")
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("frame rank $r$")
        ax.set_ylabel("criterion price over Muon (%)")
        steps_ = " / ".join(sorted(P[tag]["snapshots"], key=int))
        ax.set_title(f"{meta['arm']}-trained buffers,\nwidth {meta['width']}, {meta['layers']} layers\n(steps {steps_})", fontsize=12)
        ax.grid(True)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=11, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(OUT, "echelon_prices.png"))
    print("wrote echelon_prices.png")


def fig_benchmark(spec, seeds, fn="echelon_lm_benchmark.png"):
    """spec: list of (label, arm, lr, hyper, color, ls)."""
    plt = style()
    runs = load_runs()
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for j, (lab, arm, lr, hy, col, ls) in enumerate(spec):
        cs = [runs[_key(arm, lr, hy, sd)]["curve"] for sd in seeds]
        t = np.array([c[0] for c in cs[0]])
        v = np.array([[c[1] for c in cc] for cc in cs])
        m = v.mean(0)
        ax[0].plot(t[2:], m[2:], color=col, ls=ls, lw=2, label=lab)
        fin = v[:, -1]
        ax[1].scatter(np.full(len(fin), j) + np.linspace(-0.12, 0.12, len(fin)), fin, color=col, s=22, zorder=3)
        ax[1].plot([j - 0.25, j + 0.25], [fin.mean()] * 2, color=col, lw=2)
    ax[0].set_xlabel("step")
    ax[0].set_ylabel(f"held-out loss (mean of seeds {seeds[0]}-{seeds[-1]})")
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].grid(True)
    ax[1].set_xticks(range(len(spec)))
    ax[1].set_xticklabels([sp[0].split(" (")[0] for sp in spec], rotation=25, ha="right", fontsize=8.5)
    ax[1].set_ylabel("final held-out loss, per seed")
    ax[1].grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fn))
    print("wrote", fn)


# ============================================================ selection + summary
def best_seed0(arm, where=lambda h: True):
    runs = load_runs()
    rows = [rr for rr in runs.values() if rr["arm"] == arm and rr["seed"] == 0 and rr["role"] == "select" and where(rr["hyper"])]
    rows.sort(key=lambda rr: rr["final"])
    return rows


def summarize(arms, ref, seeds, fn="echelon_lm_summary.json"):
    """arms: dict label -> (arm, lr, hyper).  Paired differences against ref label."""
    runs = load_runs()
    out = {"seeds": list(seeds), "ref": ref, "rows": {}}
    for lab, (arm, lr, hy) in arms.items():
        f = [runs[_key(arm, lr, hy, sd)]["final"] for sd in seeds if _key(arm, lr, hy, sd) in runs]
        sel = sorted([(rr["lr"], rr["hyper"], rr["final"]) for rr in runs.values()
                      if rr["arm"] == arm and rr["seed"] == 0 and rr["role"] == "select"], key=lambda q: (json.dumps(q[1], sort_keys=True), q[0]))
        row = {"arm": arm, "lr": lr, "hyper": hy, "finals": f,
               "mean": float(np.mean(f)) if f else None, "sd": float(np.std(f, ddof=1)) if len(f) > 1 else None,
               "seed0_grid": sel,
               "wall_s_median": float(np.median([runs[_key(arm, lr, hy, sd)]["wall_s"] for sd in seeds
                                                 if _key(arm, lr, hy, sd) in runs])) if f else None}
        if lab != ref and len(f) == len(seeds):
            row["paired_vs_ref"] = paired((arm, lr, hy), arms[ref], seeds)
        out["rows"][lab] = row
    with open(os.path.join(OUT, fn), "w") as fh:
        json.dump(out, fh, indent=1)
    for lab, row in out["rows"].items():
        pr = row.get("paired_vs_ref")
        print(f"{lab:38s} lr={row['lr']:<7g} {json.dumps(row['hyper']):24s} "
              + (f"{row['mean']:.4f} +- {row['sd']:.4f}" if row["sd"] is not None else str(row["finals"]))
              + (f"   paired {pr['mean']:+.4f} [{pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}] diffs {[round(x, 4) for x in pr['diffs']]}" if pr else ""))
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "figures"
    if mode == "verify":
        verify()
    elif mode == "table":
        table(*(sys.argv[2:3] or [None]))
    elif mode == "consolidate":
        consolidate()
    elif mode == "prices":
        prices()
    elif mode == "figures":
        fig_two_charts()
        fig_prices()
    elif mode == "dump":     # dump TAG ARM LR HYPERJSON STEPS(csv) [WIDTH LAYERS NSTEPS]
        a = sys.argv[2:]
        dump_buffers(a[0], a[1], float(a[2]), json.loads(a[3]), [int(x) for x in a[4].split(",")],
                     width=int(a[5]) if len(a) > 5 else None, layers=int(a[6]) if len(a) > 6 else None,
                     nsteps=int(a[7]) if len(a) > 7 else None)
    elif mode == "worker":   # worker QUEUE.json : claim jobs atomically (claim files in RUNDIR/claims)
        cd = os.path.join(RUNDIR, "claims")
        os.makedirs(cd, exist_ok=True)
        import hashlib
        while True:
            jobs = [tuple(j) for j in json.load(open(sys.argv[2]))]
            have = load_runs()
            took = False
            for j in jobs:
                kk = _key(j[0], j[1], j[3], j[2])
                if kk in have:
                    continue
                cf = os.path.join(cd, hashlib.md5(kk.encode()).hexdigest()[:16])
                try:
                    fd = os.open(cf, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                except FileExistsError:
                    continue
                _job(j)
                took = True
                break
            if not took:
                break
        consolidate()
    elif mode == "jobs":     # jobs FILE.json : list of [arm, lr, seed, hyper, role]
        run_jobs([tuple(j) for j in json.load(open(sys.argv[2]))], procs=int(os.environ.get("ECH_PROCS", 4)))
    else:
        raise SystemExit(f"unknown mode {mode}")
