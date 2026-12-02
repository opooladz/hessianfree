#!/usr/bin/env python3
"""Experiments for the post "What Idealized KL-Shampoo Converges To: PSGD's Kronecker Mode
Whitening" (the four experiment TODOs; exp_kl_root_figures.py keeps Figure 1).

Modes (python src/implementations/exp_kl_root_trackers.py <mode>):

  precision  QEQ versus QUAD4P (psgd.py, shipped functions) in float64, float32 and bfloat16,
             10^4 steps at psgd.py's default preconditioner rate 0.1 (constant), no damping,
             isotropic start, 5 seeds, sizes 8x12 (Figure 1's population) and 64x256.
             Records the population mode-whitening residual, each trajectory's distance from
             its own float64 trajectory, and the QEQ-to-QUAD4P distance within each dtype.
             -> assets/images/kl_root_precision.json

  calib N    matched effective step, sizes 64x256 and 256x1024.  For every steady-state arm
             (TRACKERS_ALL + TRACKERS_DIAG) a log grid of rates is run from the exact fixed point
             on a stationary matrix-normal stream (calibration seeds 100-102, disjoint from the
             reported seeds); the stationary floor (mean mode residual over the last 2000 of
             2500 steps) is interpolated in log-log to the rate whose floor equals 0.1.
  boost N    shift-triggered rate boost (Detector + Booster): for QEQ, exact KLT-QUAD and three
             KL-Shampoo arms, and with re-initialisation for QEQ and KL-Shampoo (ideal), every
             boost profile in BOOST_GRID on the calibration seeds' abrupt streams; the profile with
             the lowest post-shift mean residual is selected per family.
  track N    reported seeds 0-19 at the matched rates: stationary floor, abrupt rotation (both
             factor covariances replaced by random orthogonal conjugates at step T_SHIFT; lag =
             steps until the residual is back below 2x target), slow rotation (block-plane
             rotation of both factor eigenbases at OMEGA rad/step; mean residual after T_SHIFT).
             The steady-state diagnosis arms run on all three streams at 64x256 and on the
             abrupt stream at 256x1024.
             Each (size, stream, seed, tracker, rate) is one job on a process pool (N processes),
             cached under runs/kl_jobs (KL_JOBDIR); `assemble` builds
             -> assets/images/kl_root_tracking.json
  timing     wall-clock per step (float32, 2 threads) at both sizes.
  misspec    rank-one-perturbed (non-Kronecker) populations: the mode-whitening fixed point
             (KL-Shampoo Claim 2 / psgd.py's Kron flow), the minimizer of Li's criterion
             tr(PC) + tr(P^-1) over the Kronecker family, and the Kronecker P minimizing
             ||PCP - I||_F, compared as points and as preconditioners of the quadratic with
             Hessian H = C^{1/2} (so that C^{-1/2} = H^{-1}).
             -> assets/images/kl_root_misspec.json
  figures    kl_root_precision.png, kl_root_tracking.png, kl_root_misspec.png

Trackers.  QEQ, QUAD, Q0.5EQ1.5, QUAD4P: psgd.py's shipped Kron whitening updates (betaL 0.9,
no damping, dense both sides).  exact KLT-QUAD: the vendored klt_quad_core update.
KL-Shampoo (ideal): the covariance-factor EMA of Lin et al. with exact inverse roots by
eigendecomposition every step.  KL-Shampoo (QR T): Lin et al.'s practical estimator as in
their Figure 3: factor EMA using the current eigenbasis and eigenvalues, eigenvalue EMA
diag(Q^T Delta Q) in the (possibly stale) basis every step, eigenbasis refreshed by one
QR power step Q <- qr(S Q) every T steps (columns ordered by the eigenvalue estimates, descending,
before the QR, as in SOAP's implementation), P = Q diag(lambda^-1/2) Q^T.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

# single-threaded BLAS/OpenMP in every process (the job pools share host CPUs with other work); must precede numpy/torch
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))

import psgd as li  # noqa: E402
from klt_quad_core import update_kron_klt_quad  # noqa: E402

torch.set_num_threads(2)
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"


# ---------------------------------------------------------------- populations
def random_orth(g: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(g.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def random_spd(g: np.random.Generator, n: int, cond: float) -> np.ndarray:
    U = random_orth(g, n)
    return (U * np.logspace(0, math.log10(cond), n)) @ U.T


def spd_pow(M: torch.Tensor, p: float) -> torch.Tensor:
    w, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * w.clamp_min(1e-300) ** p) @ V.T


def block_rot(theta: float, n: int) -> np.ndarray:
    R = np.eye(n)
    c, s = math.cos(theta), math.sin(theta)
    for i in range(0, n - 1, 2):
        R[i:i + 2, i:i + 2] = [[c, -s], [s, c]]
    return R


def mode_residual(Pa: torch.Tensor, Pb: torch.Tensor, Sa: torch.Tensor, Sb: torch.Tensor) -> float:
    """max(||E[YY^T]/d_b - I||, ||E[Y^T Y]/d_a - I||)/sqrt(d) for Y = Pa G Pb, G matrix-normal(Sa, Sb)."""
    da, db = Sa.shape[0], Sb.shape[0]
    Ma, Mb = Pa @ Sa @ Pa, Pb @ Sb @ Pb
    ta, tb = torch.trace(Ma), torch.trace(Mb)
    ra = torch.linalg.norm(Ma * tb / db - torch.eye(da, dtype=Ma.dtype)) / math.sqrt(da)
    rb = torch.linalg.norm(Mb * ta / da - torch.eye(db, dtype=Mb.dtype)) / math.sqrt(db)
    return float(max(ra, rb))


# ---------------------------------------------------------------- trackers
PSGD_UPD = {"QEQ": li.update_precond_kron_whiten_qeq, "QUAD": li.update_precond_kron_whiten_quad,
            "Q0.5EQ1.5": li.update_precond_kron_whiten_q0p5eq1p5, "QUAD4P": li.update_precond_kron_whiten_quad4p}


class PsgdTracker:
    def __init__(self, name, da, db, rate, dtype, P0=None, betaL=0.9):
        self.name, self.rate, self.dtype, self.betaL = name, rate, dtype, betaL
        self.QL, self.exprs = li.init_kron(torch.zeros(da, db, dtype=dtype), 1.0, float("inf"), float("inf"), name)
        if P0 is not None:
            for i, P in enumerate(P0):
                self.QL[0][i].data = (P if name == "QUAD4P" else spd_pow(P, 0.5)).to(dtype)

    def step(self, G):
        PSGD_UPD[self.name](self.QL, self.exprs, G.to(self.dtype), lr=self.rate, betaL=self.betaL, damping=getattr(self, "damping", 0.0))

    def P(self, dtype=torch.float64):
        Q = [q.to(dtype).clone() for q in self.QL[0]]       # clone: QUAD4P's state is P itself, updated in place
        return (Q[0], Q[1]) if self.name == "QUAD4P" else (Q[0].T @ Q[0], Q[1].T @ Q[1])


class KltTracker:
    def __init__(self, da, db, rate, dtype, P0=None):
        self.rate, self.dtype = rate, dtype
        self.q = [torch.eye(da, dtype=dtype), torch.eye(db, dtype=dtype)] if P0 is None else [spd_pow(P, 0.5).to(dtype) for P in P0]
        self.L = [torch.zeros((), dtype=dtype), torch.zeros((), dtype=dtype)]

    def step(self, G):
        update_kron_klt_quad(self.q, self.L, G.to(self.dtype), lr=self.rate, beta_l=0.9, damping=0.0, balance=True)

    def P(self, dtype=torch.float64):
        q = [x.to(dtype) for x in self.q]
        return q[0] @ q[0], q[1] @ q[1]


class KLShampooIdeal:
    """Covariance-factor EMA with exact inverse roots (eigendecomposition every step)."""

    def __init__(self, da, db, rate, dtype, S0=None):
        self.b, self.dtype = rate, dtype
        self.Sa, self.Sb = (torch.eye(da, dtype=dtype), torch.eye(db, dtype=dtype)) if S0 is None else (S0[0].to(dtype), S0[1].to(dtype))
        self._eig()

    def _eig(self):
        self.ea = torch.linalg.eigh(self.Sa)
        self.eb = torch.linalg.eigh(self.Sb)

    def step(self, G):
        G = G.to(self.dtype)
        wa, Va = self.ea
        wb, Vb = self.eb
        Sa_inv = (Va / wa) @ Va.T
        Sb_inv = (Vb / wb) @ Vb.T
        da, db = G.shape
        Sa_new = (1 - self.b) * self.Sa + self.b / db * G @ Sb_inv @ G.T
        Sb_new = (1 - self.b) * self.Sb + self.b / da * G.T @ Sa_inv @ G
        self.Sa, self.Sb = 0.5 * (Sa_new + Sa_new.T), 0.5 * (Sb_new + Sb_new.T)
        self._eig()

    def P(self, dtype=torch.float64):
        (wa, Va), (wb, Vb) = self.ea, self.eb
        Va, Vb, wa, wb = Va.to(dtype), Vb.to(dtype), wa.to(dtype), wb.to(dtype)
        return (Va * wa ** -0.5) @ Va.T, (Vb * wb ** -0.5) @ Vb.T


class KLShampooQR:
    """Lin et al.'s practical KL-Shampoo (their Figure 3, no momentum/damping): factor EMA with
    the current eigenbasis/eigenvalues, eigenvalue EMA in the stale basis, QR refresh every T."""

    def __init__(self, da, db, rate, dtype, T, S0=None):
        self.b, self.dtype, self.T, self.t = rate, dtype, T, 0
        if S0 is None:
            self.Sa, self.Sb = torch.eye(da, dtype=dtype), torch.eye(db, dtype=dtype)
            self.Qa, self.Qb = torch.eye(da, dtype=dtype), torch.eye(db, dtype=dtype)
            self.la, self.lb = torch.ones(da, dtype=dtype), torch.ones(db, dtype=dtype)
        else:
            self.Sa, self.Sb = S0[0].to(dtype), S0[1].to(dtype)
            wa, Va = torch.linalg.eigh(self.Sa)
            wb, Vb = torch.linalg.eigh(self.Sb)
            self.Qa, self.Qb, self.la, self.lb = Va, Vb, wa, wb

    def step(self, G):
        G = G.to(self.dtype)
        da, db = G.shape
        Sb_inv = (self.Qb / self.lb) @ self.Qb.T
        Sa_inv = (self.Qa / self.la) @ self.Qa.T
        Da = G @ Sb_inv @ G.T / db
        Db = G.T @ Sa_inv @ G / da
        self.Sa = (1 - self.b) * self.Sa + self.b * Da
        self.Sb = (1 - self.b) * self.Sb + self.b * Db
        self.la = (1 - self.b) * self.la + self.b * torch.einsum("ij,ik,kj->j", self.Qa, Da, self.Qa)
        self.lb = (1 - self.b) * self.lb + self.b * torch.einsum("ij,ik,kj->j", self.Qb, Db, self.Qb)
        self.t += 1
        if self.t % self.T == 0:
            # SOAP-style power step: order the basis by the eigenvalue estimates, descending,
            # before QR(S Q), so that Gram-Schmidt starts from the dominant direction
            self.Qa, self.la = self._qr(self.Sa, self.Qa, self.la)
            self.Qb, self.lb = self._qr(self.Sb, self.Qb, self.lb)

    @staticmethod
    def _qr(S, Q, lam):
        idx = torch.argsort(lam, descending=True)
        Q, lam = Q[:, idx], lam[idx]
        Qn, R = torch.linalg.qr(S @ Q)
        return Qn * torch.sign(torch.diagonal(R)), lam

    def P(self, dtype=torch.float64):
        Qa, Qb = self.Qa.to(dtype), self.Qb.to(dtype)
        tiny = torch.finfo(dtype).tiny
        return (Qa * self.la.to(dtype).clamp_min(tiny) ** -0.5) @ Qa.T, (Qb * self.lb.to(dtype).clamp_min(tiny) ** -0.5) @ Qb.T


TRACKERS_ALL = ["QEQ", "QUAD", "Q0.5EQ1.5", "exact KLT-QUAD", "KL-Shampoo (ideal)", "KL-Shampoo (QR 10)", "KL-Shampoo (QR 100)"]
# steady-state diagnosis arms, each re-matched to the common floor:
#   psgd.py: Lipschitz-EMA betaL (psgd.py default 0.9), Li's damping (noise of std `damp` added to G inside the update)
#   KL-Shampoo: eigenbasis refresh period T
TRACKERS_DIAG = ["QEQ {betaL=0}", "QEQ {betaL=0.99}", "QEQ {betaL=0.999}", "QEQ {damp=0.3}", "QEQ {damp=1}", "QEQ {damp=3}",
                 "KL-Shampoo (QR 1)", "KL-Shampoo (QR 3)", "KL-Shampoo (QR 30)"]
# trackers that get the shift-triggered rate boost (and, for QEQ / KL-Shampoo ideal, the re-initialisation)
BOOST_BASES = ["QEQ", "exact KLT-QUAD", "KL-Shampoo (ideal)", "KL-Shampoo (QR 10)", "KL-Shampoo (QR 100)"]
REINIT_BASES = ["QEQ", "KL-Shampoo (ideal)"]
BOOST_M, BOOST_N = (3, 10, 30, 100, 300, 1000), (1, 3, 10, 30, 100, 300, 1000)
BOOST_GRID = [f"{shape}:{m:g}:{n:g}" for shape in ("step", "decay") for m in BOOST_M for n in BOOST_N]


def base_name(spec):
    return spec.split(" {")[0]


def spec_opts(spec):
    if " {" not in spec:
        return {}
    return dict(kv.split("=") for kv in spec.split(" {")[1].rstrip("}").split(","))


def rate_kind(spec):
    return "beta2" if base_name(spec).startswith("KL-Shampoo") else "lr"


def steady_spec(spec):
    """the spec whose constant rate sets this spec's base rate (boost / reinit only act after a detection)."""
    o = {k: v for k, v in spec_opts(spec).items() if k not in ("boost", "reinit", "restart")}
    return base_name(spec) + (" {" + ",".join(f"{k}={v}" for k, v in o.items()) + "}" if o else "")


def make(spec, da, db, rate, dtype, Sa=None, Sb=None):
    """Tracker started at the exact fixed point of (Sa, Sb) if given, else isotropic.
    spec = base name, optionally followed by {key=value,...} with keys betaL, damp (psgd.py trackers),
    boost=<step|decay>:<m>:<n>, reinit=1 (wrapped by Booster)."""
    name, o = base_name(spec), spec_opts(spec)
    P0 = None if Sa is None else (spd_pow(Sa, -0.5), spd_pow(Sb, -0.5))
    if name in PSGD_UPD:
        k = PsgdTracker(name, da, db, rate, dtype, P0, betaL=float(o.get("betaL", 0.9)))
        k.damping = float(o.get("damp", 0.0))
    elif name == "exact KLT-QUAD":
        k = KltTracker(da, db, rate, dtype, P0)
    elif name == "KL-Shampoo (ideal)":
        k = KLShampooIdeal(da, db, rate, dtype, None if Sa is None else (Sa, Sb))
    elif name.startswith("KL-Shampoo (QR"):
        k = KLShampooQR(da, db, rate, dtype, int(name.split()[-1][:-1]), None if Sa is None else (Sa, Sb))
    else:
        raise ValueError(spec)
    if "boost" in o or "reinit" in o or "restart" in o:
        rs = None
        if "restart" in o:     # restart=<shape>:<m>:<n>:<beta2>:<W>:<c|u>  (EMA rate profile, set time, coupled/uncoupled stats)
            a = o["restart"].split(":")
            rs = (a[0], float(a[1]), float(a[2]), float(a[3]), int(a[4]), a[5] == "c")
        k = Booster(k, o.get("boost"), o.get("reinit") == "1", rs)
    return k


class Detector:
    """Shift detector shared by every tracker: from the tracker's current P and the new sample G,
    the one-sample mode statistic r = ||Ma da/tr(Ma) - I||_F/sqrt(da) + ||Mb db/tr(Mb) - I||_F/sqrt(db),
    Ma = Y Y^T, Mb = Y^T Y, Y = Pa G Pb, and a slow EMA (0.01) of r; a detection fires when
    r > 1.5 x the slow EMA, after 100 warm-up steps and outside a refractory window (the boost length
    + 100 steps after a detection).  (At these sizes the one-sample statistic has a few percent
    relative spread at the stationary floor.)"""

    def __init__(self, refractory):
        self.fast = self.slow = None
        self.t, self.last, self.refr = 0, -10 ** 9, refractory

    def __call__(self, Pa, Pb, G):
        Y = Pa.float() @ G.float() @ Pb.float()
        r = 0.0
        for M in (Y @ Y.T, Y.T @ Y):
            n = M.shape[0]
            r += float(torch.linalg.norm(M * n / torch.trace(M) - torch.eye(n)) / math.sqrt(n))
        self.t += 1
        if self.fast is None:
            self.fast = self.slow = r
            return False
        self.fast = r
        fire = self.t > 100 and self.t - self.last > self.refr and r > 1.5 * self.slow
        self.slow = 0.99 * self.slow + 0.01 * r
        if fire:
            self.last = self.t
        return fire


class Booster:
    """Wraps a tracker; on a detection multiplies its rate (lr or beta2) by a boost profile:
    step:m:N  -> m for N steps;  decay:m:tau -> max(1, m tau/(tau + s)) at s steps after the detection.
    beta2 is capped at 0.5.  reinit=1 additionally re-initialises the state at the detection:
    psgd.py / KLT factors to sqrt(s) I with KronWhiten's on-the-fly scale s = (mean|g|^4)^(-1/8)
    (no damping), KL-Shampoo factors to sqrt(mean g^2) I (eigenvalues likewise, basis I)."""

    def __init__(self, inner, boost, reinit, restart=None):
        self.k, self.reinit = inner, reinit or restart is not None
        # restart = (shape, m, n, beta2, W, coupled): closed-form restart for psgd.py / KLT factors (see _restart_step)
        self.rs = restart
        self.ema = None
        self.restart_seconds = 0.0
        self.attr = "b" if isinstance(inner, (KLShampooIdeal, KLShampooQR)) else "rate"
        self.r0 = getattr(inner, self.attr)
        self.shape, self.m, self.n = (boost.split(":")[0], float(boost.split(":")[1]), float(boost.split(":")[2])) if boost else ("step", 1.0, 0.0)
        self.det = Detector(int(self.n) + 100)
        self.since = None
        self.detections = []
        self.t = 0

    def factor(self):
        if self.since is None:
            return 1.0
        s = self.since
        if self.shape == "step":
            return self.m if s < self.n else 1.0
        return max(1.0, self.m * self.n / (self.n + s))

    def _reinit(self, G):
        k = self.k
        G = G.to(torch.float64)
        if isinstance(k, PsgdTracker):
            sc = float(torch.mean(G.abs() ** 4) ** (-1 / 8))
            for q in k.QL[0]:
                q.data = math.sqrt(sc) * torch.eye(q.shape[0], dtype=q.dtype)
            for L in k.QL[1]:
                L.data = torch.zeros_like(L)
        elif isinstance(k, KltTracker):
            sc = float(torch.mean(G.abs() ** 4) ** (-1 / 8))
            k.q = [math.sqrt(sc) * torch.eye(q.shape[0], dtype=q.dtype) for q in k.q]
            k.L = [torch.zeros_like(x) for x in k.L]
        else:
            c = float(torch.mean(G ** 2) ** 0.5)
            da, db = G.shape
            k.Sa, k.Sb = c * torch.eye(da, dtype=k.dtype), c * torch.eye(db, dtype=k.dtype)
            if isinstance(k, KLShampooIdeal):
                k._eig()
            else:
                k.Qa, k.Qb = torch.eye(da, dtype=k.dtype), torch.eye(db, dtype=k.dtype)
                k.la, k.lb = c * torch.ones(da, dtype=k.dtype), c * torch.ones(db, dtype=k.dtype)

    def _restart_step(self, G):
        """Closed-form restart.  At a detection a fresh EMA of the two mode Grams is started from c I (c = rms(G)), as
        KL-Shampoo's re-initialisation does, with KL-Shampoo's selected re-init rate profile beta_s = min(0.5, beta2 f(s));
        the tracker itself keeps its ordinary (boosted) updates meanwhile.  `coupled`: KL-Shampoo's statistics
        Sa <- (1-b) Sa + b G Sb^-1 G^T/db (Cholesky solves); else the uncoupled Grams G G^T/db, G^T G/da with an overall
        scale from the EMA of mean(G^2).  W steps after the detection the factors are set once from the EMA:
        P_k = S_k^{-1/2} (one eigendecomposition per factor), Q_k = P_k^{1/2}, Lipschitz states reset."""
        shape, m, n, b2, W, coupled = self.rs
        G64 = G.to(torch.float64)
        da, db = G64.shape
        e = self.ema
        if e["s"] < W:
            s = e["s"]
            f = (m if s < n else 1.0) if shape == "step" else max(1.0, m * n / (n + s))
            b = min(0.5, b2 * f)
            if coupled:
                La, Lb = torch.linalg.cholesky(e["Sa"]), torch.linalg.cholesky(e["Sb"])
                Xa = torch.linalg.solve_triangular(Lb, G64.T, upper=False)        # Lb^-1 G^T: (G Sb^-1 G^T) = Xa^T Xa
                Xb = torch.linalg.solve_triangular(La, G64, upper=False)          # La^-1 G
                Da, Db = Xa.T @ Xa / db, Xb.T @ Xb / da
            else:
                Da, Db = G64 @ G64.T / db, G64.T @ G64 / da
            e["Sa"] = (1 - b) * e["Sa"] + b * 0.5 * (Da + Da.T)
            e["Sb"] = (1 - b) * e["Sb"] + b * 0.5 * (Db + Db.T)
            e["m"] = (1 - b) * e["m"] + b * float(torch.mean(G64 ** 2))
            e["s"] += 1
        if e["s"] == W:
            t0 = time.perf_counter()
            k = self.k
            sc = 1.0 if coupled else e["m"] ** 0.25     # uncoupled Grams carry tr(S_other)/d_other; restore the whitening scale
            qs = [spd_pow(S, -0.25) * math.sqrt(sc) for S in (e["Sa"], e["Sb"])]     # Q = P^{1/2}, P = sc S^{-1/2}
            if isinstance(k, PsgdTracker):
                for q, qn in zip(k.QL[0], qs):
                    q.data = (qn @ qn if k.name == "QUAD4P" else qn).to(q.dtype)
                for L in k.QL[1]:
                    L.data = torch.zeros_like(L)
            else:
                k.q = [qn.to(k.dtype) for qn in qs]
                k.L = [torch.zeros_like(x) for x in k.L]
            self.restart_seconds += time.perf_counter() - t0
            self.ema = None

    def step(self, G):
        Pa, Pb = self.k.P(torch.float32)              # detector statistic in float32
        if self.det(Pa, Pb, G):
            self.detections.append(self.t)
            self.since = 0
            if self.reinit:
                self._reinit(G)
            if self.rs is not None:
                c = float(torch.mean(G.to(torch.float64) ** 2) ** 0.5)
                da, db = G.shape
                self.ema = {"s": 0, "Sa": c * torch.eye(da, dtype=torch.float64), "Sb": c * torch.eye(db, dtype=torch.float64), "m": c ** 2}
        if self.ema is not None:
            self._restart_step(G)
        f = self.factor()
        r = self.r0 * f
        setattr(self.k, self.attr, min(r, 0.5) if self.attr == "b" else r)
        self.k.step(G)
        self.t += 1
        if self.since is not None:
            self.since += 1

    def P(self):
        return self.k.P()


# ---------------------------------------------------------------- streams
class Population:
    def __init__(self, seed, da, db, cond_a=1e3, cond_b=1e2):
        g = np.random.default_rng(seed)
        self.da, self.db = da, db
        self.Sa0 = torch.tensor(random_spd(g, da, cond_a))
        self.Sb0 = torch.tensor(random_spd(g, db, cond_b))
        self.Ua, self.Ub = torch.tensor(random_orth(g, da)), torch.tensor(random_orth(g, db))   # abrupt shift
        self.g = np.random.default_rng(seed + 50_000)

    def factors(self, kind, t, t_shift=1000, omega=0.0):
        """(Sa, Sb, Sa^{1/2}, Sb^{1/2}) at step t."""
        if not hasattr(self, "_h"):
            self._h = (spd_pow(self.Sa0, 0.5), spd_pow(self.Sb0, 0.5))
        Sa, Sb = self.Sa0, self.Sb0
        Ha, Hb = self._h
        if kind == "abrupt" and t >= t_shift:
            Ra, Rb = self.Ua, self.Ub
        elif kind == "slow":
            Ra, Rb = torch.tensor(block_rot(omega * t, self.da)), torch.tensor(block_rot(omega * t, self.db))
        else:
            return Sa, Sb, Ha, Hb
        return Ra @ Sa @ Ra.T, Rb @ Sb @ Rb.T, Ra @ Ha @ Ra.T, Rb @ Hb @ Rb.T

    def sample(self, Sa_h, Sb_h):
        Z = torch.tensor(self.g.standard_normal((self.da, self.db)))
        return Sa_h @ Z @ Sb_h


def run_stream(names_rates, pop: Population, kind, steps, every, dtype=torch.float32, t_shift=1000, omega=0.0, warm=True):
    Sa, Sb, _, _ = pop.factors(kind, 0, t_shift, omega)
    trk = {n: make(n, pop.da, pop.db, r, dtype, Sa if warm else None, Sb if warm else None) for n, r in names_rates.items()}
    hist = {n: [] for n in trk}
    ts = []
    for t in range(steps + 1):
        Sa, Sb, Ha, Hb = pop.factors(kind, t, t_shift, omega)
        if t % every == 0:
            ts.append(t)
            for n, k in trk.items():
                Pa, Pb = k.P()
                r = mode_residual(Pa, Pb, Sa, Sb)
                hist[n].append(r if math.isfinite(r) else float("inf"))
        if t == steps:
            break
        G = pop.sample(Ha, Hb)
        for k in trk.values():
            k.step(G)
    det = {n: k.detections for n, k in trk.items() if isinstance(k, Booster)}
    return ts, hist, det


# ---------------------------------------------------------------- precision rung
def precision(only=None):
    res = {"protocol": {"selectors": ["QEQ", "QUAD4P"], "dtypes": ["float64", "float32", "bfloat16"], "steps": 10_000,
                        "lr": 0.1, "betaL": 0.9, "damping": 0.0, "start": "isotropic (psgd.py init_kron, scale 1)",
                        "seeds": {"8x12": [0, 1, 2, 3, 4], "64x256": [0]}, "every": 100,
                        "metrics": "mode residual (float64 evaluation of the stored factors); rel. Frobenius distance of P = Pb (x) Pa "
                                   "from the same selector's float64 trajectory; QEQ-vs-QUAD4P distance within a dtype"},
           "runs": {}}
    dts = {"float64": torch.float64, "float32": torch.float32, "bfloat16": torch.bfloat16}
    path = os.path.join(OUT, "kl_root_precision.json")
    if only is not None and os.path.exists(path):
        res = json.load(open(path))
    for (da, db) in [(8, 12), (64, 256)]:
        if only is not None and f"{da}x{db}" != only:
            continue
        for seed in range(5 if da * db <= 96 else 1):
            pop = Population(3 if (da, db) == (8, 12) and seed == 0 else 1000 + seed, da, db)  # noqa
            Sa_h, Sb_h = spd_pow(pop.Sa0, 0.5), spd_pow(pop.Sb0, 0.5)
            Gs = [pop.sample(Sa_h, Sb_h) for _ in range(10_000)]
            traj = {}
            for dn, dt in dts.items():
                for sel in ("QEQ", "QUAD4P"):
                    torch.manual_seed(seed)
                    k = PsgdTracker(sel, da, db, 0.1, dt)
                    rs, Ps, mins = [], [], []
                    t0 = time.time()
                    for t in range(10_001):
                        if t % 100 == 0:
                            Pa, Pb = k.P()
                            rs.append(mode_residual(Pa, Pb, pop.Sa0, pop.Sb0))
                            Ps.append(torch.kron(Pb, Pa) if da * db <= 96 else (Pa, Pb))
                            mins.append(float(min(torch.linalg.eigvalsh(0.5 * (Pa + Pa.T)).min() / torch.linalg.eigvalsh(0.5 * (Pa + Pa.T)).max(),
                                                  torch.linalg.eigvalsh(0.5 * (Pb + Pb.T)).min() / torch.linalg.eigvalsh(0.5 * (Pb + Pb.T)).max())))
                        if t == 10_000:
                            break
                        k.step(Gs[t])
                    traj[(dn, sel)] = (rs, Ps, mins)
                    print(f"{da}x{db} seed {seed} {dn:8s} {sel:6s}: residual t=1e3 {rs[10]:.3e} t=1e4 {rs[-1]:.3e} "
                          f"min eig ratio {min(mins):.2e} ({time.time()-t0:.0f}s)", flush=True)

            probes = torch.randn(16, da, db, generator=torch.Generator().manual_seed(7), dtype=torch.float64)

            def dist(A, B):
                if isinstance(A, tuple):   # ||A - B||_F / ||B||_F for Kronecker operators, estimated with 16 fixed Gaussian probes
                    dA = A[0] @ probes @ A[1] - B[0] @ probes @ B[1]
                    return float(torch.linalg.norm(dA) / torch.linalg.norm(B[0] @ probes @ B[1]))
                return float(torch.linalg.norm(A - B) / torch.linalg.norm(B))
            for dn in dts:
                for sel in ("QEQ", "QUAD4P"):
                    rs, Ps, mins = traj[(dn, sel)]
                    res["runs"][f"{da}x{db}|seed={seed}|{dn}|{sel}"] = {
                        "residual": rs, "min_eig_ratio": mins,
                        "dist_from_fp64": [dist(a, b) for a, b in zip(Ps, traj[("float64", sel)][1])]}
                res["runs"][f"{da}x{db}|seed={seed}|{dn}|QEQ-vs-QUAD4P"] = {
                    "dist": [dist(a, b) for a, b in zip(traj[(dn, "QEQ")][1], traj[(dn, "QUAD4P")][1])]}
            json.dump(res, open(os.path.join(OUT, "kl_root_precision.json"), "w"))
    # summary
    summ = {}
    for (da, db) in [(8, 12), (64, 256)]:
        for dn in dts:
            row = {}
            for sel in ("QEQ", "QUAD4P"):
                ns = 5 if da * db <= 96 else 1
                rr = [res["runs"][f"{da}x{db}|seed={s}|{dn}|{sel}"] for s in range(ns)]
                fin = np.array([r["residual"][-1] for r in rr])
                late = np.array([np.mean(r["residual"][50:]) for r in rr])
                dfp = np.array([max(r["dist_from_fp64"]) for r in rr])
                row[sel] = {"final_residual_mean": float(fin.mean()), "final_residual_sd": float(fin.std(ddof=1)),
                            "mean_residual_5k_10k_mean": float(late.mean()), "mean_residual_5k_10k_sd": float(late.std(ddof=1)),
                            "max_dist_from_fp64_mean": float(dfp.mean()), "max_dist_from_fp64_max": float(dfp.max()),
                            "min_eig_ratio_min": float(min(min(r["min_eig_ratio"]) for r in rr)),
                            "all_finite": bool(all(np.all(np.isfinite(r["residual"])) for r in rr))}
            qq = [max(res["runs"][f"{da}x{db}|seed={s}|{dn}|QEQ-vs-QUAD4P"]["dist"]) for s in range(ns)]
            row["QEQ_vs_QUAD4P_max_dist"] = {"mean": float(np.mean(qq)), "max": float(np.max(qq))}
            summ[f"{da}x{db}|{dn}"] = row
            print(f"{da}x{db} {dn}: " + json.dumps(row))
    res["summary"] = summ
    json.dump(res, open(os.path.join(OUT, "kl_root_precision.json"), "w"))


# ---------------------------------------------------------------- matched step (job pipeline)
CAL_SEEDS = [100, 101, 102]
TRACK_SEEDS = list(range(20))
SIZES = [(64, 256), (256, 1024)]
TARGET = {(64, 256): 0.1, (256, 1024): 0.1}
GRIDS = {"lr": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], "beta2": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]}
CAL_STEPS, CAL_BURN = 2500, 500
OMEGA = 1e-3
T_SHIFT = 500
STEPS = {"stationary": 2000, "abrupt": 2500, "slow": 2500}
JOBDIR = os.environ.get("KL_JOBDIR", os.path.join(HERE, "..", "..", "runs", "kl_jobs"))
TRACK_PATH = os.path.join(OUT, "kl_root_tracking.json")


def job_id(size, kind, seed, spec, rate, steps):
    return f"{size[0]}x{size[1]}|{kind}|{seed}|{spec}|{rate:.6g}|{steps}"


def job_file(jid):
    import hashlib
    return os.path.join(JOBDIR, hashlib.sha1(jid.encode()).hexdigest()[:20] + ".json")


def run_job(jid):
    """one tracker on one stream; result cached in JOBDIR (the stream depends only on the seed, so
    every tracker sees the same samples as in a joint run)."""
    f = job_file(jid)
    if os.path.exists(f):
        return jid
    size, kind, seed, spec, rate, steps = jid.split("|")
    da, db = (int(x) for x in size.split("x"))
    torch.manual_seed(int(seed))
    t0 = time.time()
    pop = Population(int(seed), da, db)
    ts, h, det = run_stream({spec: float(rate)}, pop, kind, int(steps), 10, t_shift=T_SHIFT, omega=OMEGA)
    os.makedirs(JOBDIR, exist_ok=True)
    json.dump({"id": jid, "ts": ts, "residual": h[spec], "detections": det.get(spec), "seconds": time.time() - t0}, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)
    return jid


def load_job(jid):
    f = job_file(jid)
    return json.load(open(f)) if os.path.exists(f) else None


def run_pool(jids, nproc):
    import multiprocessing as mp
    todo = [j for j in jids if not os.path.exists(job_file(j))]
    print(f"{len(todo)} of {len(jids)} jobs to run on {nproc} processes", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(nproc, initializer=torch.set_num_threads, initargs=(1,), maxtasksperchild=20) as pool:
        order = sorted(todo, key=lambda x: -("1024" in x))
        if os.environ.get("KL_REVERSE"):            # a second pool on the same cache works from the other end
            order = order[::-1]
        for i, j in enumerate(pool.imap_unordered(run_job, order)):
            if i % 25 == 0 or i == len(todo) - 1:
                print(f"  {i+1}/{len(todo)} done ({time.time()-t0:.0f}s): {j}", flush=True)


def cal_specs():
    return TRACKERS_ALL + TRACKERS_DIAG


def cal_jobs(size):
    return [job_id(size, "stationary", s, n, r, CAL_STEPS) for n in cal_specs() for r in GRIDS[rate_kind(n)] for s in CAL_SEEDS]


def matched_rates(size, verbose=False):
    """log-log interpolation of the stationary floor (mean residual after CAL_BURN, averaged over CAL_SEEDS)."""
    out = {}
    for n in cal_specs():
        grid = GRIDS[rate_kind(n)]
        floors = {}
        for r in grid:
            v = [load_job(job_id(size, "stationary", s, n, r, CAL_STEPS)) for s in CAL_SEEDS]
            if any(x is None for x in v):
                floors = None
                break
            ts = np.array(v[0]["ts"])
            floors[r] = float(np.mean([np.mean(np.array(x["residual"])[ts >= CAL_BURN]) for x in v]))
        if floors is None:
            continue
        xs, ys, tgt = np.log(grid), np.log([floors[r] for r in grid]), math.log(TARGET[size])
        rate = None
        for i in range(len(grid) - 1):
            if np.isfinite(ys[i]) and np.isfinite(ys[i + 1]) and (ys[i] - tgt) * (ys[i + 1] - tgt) <= 0:
                w = (tgt - ys[i]) / (ys[i + 1] - ys[i])
                rate = float(math.exp(xs[i] + w * (xs[i + 1] - xs[i])))
                break
        out[n] = {"grid": grid, "floors": floors, "target": TARGET[size], "matched_rate": rate, "kind": rate_kind(n),
                  "seeds": CAL_SEEDS, "steps": CAL_STEPS, "burn": CAL_BURN}
        if verbose:
            print(f"calib {size} {n:24s}: " + " ".join(f"{r:g}:{f:.3f}" for r, f in floors.items()) + f" -> {rate}", flush=True)
    return out


RESTART_BASES = ["QEQ", "exact KLT-QUAD"]
RESTART_W = (10, 30, 100)     # steps after the detection at which the factors are set from the restart EMA


def restart_ema(size, rates=None, kl_sel=None):
    """the restart EMA's rate profile = KL-Shampoo (ideal)'s selected re-init profile at its matched beta2."""
    rates = rates or matched_rates(size)
    kl_sel = kl_sel if kl_sel is not None else select_boosts(size, families=[("KL-Shampoo (ideal)", "reinit")])
    prof = [v["boost"] for v in kl_sel.values() if v["family"] == "KL-Shampoo (ideal) + reinit"]
    if not prof:
        return None
    return f"{prof[0]}:{rates['KL-Shampoo (ideal)']['matched_rate']:.6g}"


def restart_ws(size, b):
    """set times W searched at `size`: the full RESTART_W grid at 64x256; at 256x1024 (12-20 CPU-minutes per job) only the
    W selected for the same base at 64x256, with the boost profile still selected over the full grid."""
    if size == SIZES[0]:
        return RESTART_W
    s0 = select_boosts(SIZES[0], families=[(b, "restart")])
    return tuple(v["W"] for v in s0.values()) or ()


def restart_spec(b, g, ema, W):
    return f"{b} {{boost={g},restart={ema}:{W}:c}}"


def boost_specs(size=None):
    out = []
    for b in BOOST_BASES:
        out += [f"{b} {{boost={g}}}" for g in BOOST_GRID]
    for b in REINIT_BASES:
        out += [f"{b} {{boost={g},reinit=1}}" for g in BOOST_GRID]
    ema = restart_ema(size) if size is not None else None
    if ema is not None:
        for b in RESTART_BASES:
            out += [restart_spec(b, g, ema, W) for g in BOOST_GRID for W in restart_ws(size, b)]
    return out


def boost_jobs(size):
    rates = matched_rates(size)
    return [job_id(size, "abrupt", s, n, rates[steady_spec(n)]["matched_rate"], STEPS["abrupt"])
            for n in boost_specs(size) for s in CAL_SEEDS]


def abrupt_metrics(ts, h, tgt):
    ts, h = np.array(ts), np.array(h)
    after = np.where((ts > T_SHIFT) & (h < 2 * tgt))[0]
    lag = float(ts[after[0]] - T_SHIFT) if len(after) else float("nan")
    return lag, float(h[ts > T_SHIFT].mean())


def select_boosts(size, verbose=False, families=None):
    """per boosted family (base, with/without reinit, or with the closed-form restart): the boost profile (and, for the
    restart, the set time W) minimising the post-shift mean residual averaged over the calibration seeds' abrupt streams.
    Flags a selection on the edge of the m or N grid."""
    rates, tgt = matched_rates(size), TARGET[size]
    if families is None:
        families = [(b, "boost") for b in BOOST_BASES] + [(b, "reinit") for b in REINIT_BASES]
        families += [(b, "restart") for b in RESTART_BASES]
    sel = {}
    for b, kind in families:
        if kind == "restart":
            ema = restart_ema(size, rates)
            if ema is None:
                continue
            ws = restart_ws(size, b)
            if not ws:
                continue
            cands = {(g, W): restart_spec(b, g, ema, W) for g in BOOST_GRID for W in ws}
        else:
            cands = {(g, None): f"{b} {{boost={g}" + (",reinit=1}" if kind == "reinit" else "}") for g in BOOST_GRID}
        scores = {}
        for (g, W), n in cands.items():
            v = [load_job(job_id(size, "abrupt", s, n, rates[steady_spec(n)]["matched_rate"], STEPS["abrupt"])) for s in CAL_SEEDS]
            if any(x is None for x in v):
                scores = None
                break
            m = [abrupt_metrics(x["ts"], x["residual"], tgt) for x in v]
            scores[n] = {"boost": g, "W": W, "post_shift_mean_residual": float(np.mean([x[1] for x in m])),
                         "lag_mean": float(np.nanmean([x[0] for x in m])), "detections": [x["detections"] for x in v]}
        if scores is None:
            continue
        key = min(scores, key=lambda n: scores[n]["post_shift_mean_residual"])
        best, W = scores[key]["boost"], scores[key]["W"]
        shape, m, nn = best.split(":")
        edge = [x for x, val, grid in (("m", float(m), (BOOST_M[0], BOOST_M[-1])), ("N", float(nn), (BOOST_N[0], BOOST_N[-1])))
                if float(val) in grid]
        if W is not None and size == SIZES[0] and W in (RESTART_W[0], RESTART_W[-1]):
            edge.append("W")
        fam = b + {"boost": "", "reinit": " + reinit", "restart": " + restart"}[kind]
        sel[key] = {"family": fam, "boost": best, "W": W, "edge": edge,
                    "scores": {(v["boost"] if v["W"] is None else f"{v['boost']}|W={v['W']}"): v for v in scores.values()}}
        if verbose:
            print(f"boost {size} {fam:28s}: {best} W {W} post-shift {scores[key]['post_shift_mean_residual']:.3f} "
                  f"lag {scores[key]['lag_mean']:.0f} edge {edge}", flush=True)
    return sel


def track_specs(size, kind):
    base = list(TRACKERS_ALL) + list(select_boosts(size))
    if kind == "abrupt" or size == (64, 256):
        base += TRACKERS_DIAG
    return base


def track_jobs(size):
    rates = matched_rates(size)
    out = []
    for kind in ("stationary", "abrupt", "slow"):
        for n in track_specs(size, kind):
            r = rates[steady_spec(n)]["matched_rate"]
            if r is None:
                continue
            out += [job_id(size, kind, s, n, r, STEPS[kind]) for s in TRACK_SEEDS]
    return out


def assemble():
    J = json.load(open(TRACK_PATH)) if os.path.exists(TRACK_PATH) else {}
    J = {"timing_s_per_step": J.get("timing_s_per_step"), "restart_cost": J.get("restart_cost")}
    J["calibration"], J["boost_selection"], J["track"], J["summary"], J["paired"] = {}, {}, {}, {}, {}
    for size in SIZES:
        sz = f"{size[0]}x{size[1]}"
        rates = matched_rates(size, verbose=True)
        for n, v in rates.items():
            J["calibration"][f"{sz}|{n}"] = v
        bsel = select_boosts(size, verbose=True)
        for n, v in bsel.items():
            J["boost_selection"][f"{sz}|{n}"] = v
        for kind in ("stationary", "abrupt", "slow"):
            d = {"rates": {}, "seeds": {}, "detections": {}}
            for n in track_specs(size, kind):
                r = rates.get(steady_spec(n), {}).get("matched_rate")
                if r is None:
                    continue
                v = [load_job(job_id(size, kind, s, n, r, STEPS[kind])) for s in TRACK_SEEDS]
                if any(x is None for x in v):
                    continue
                d["rates"][n] = r
                d["ts"] = v[0]["ts"]
                for s, x in zip(TRACK_SEEDS, v):
                    d["seeds"].setdefault(str(s), {})[n] = x["residual"]
                    if x["detections"] is not None:
                        d["detections"].setdefault(n, []).append(x["detections"])
            if d["rates"]:
                J["track"][f"{sz}|{kind}"] = d
    summarize(J)
    json.dump(J, open(TRACK_PATH, "w"))


def _metric(J, key, n):
    """per-seed metric vector for tracker n under track key."""
    size, kind = key.split("|")[:2]
    tgt = TARGET[tuple(int(x) for x in size.split("x"))]
    d = J["track"][key]
    ts = np.array(d["ts"])
    H = np.array([d["seeds"][str(s)][n] for s in TRACK_SEEDS])
    if kind == "stationary":
        return {"floor": H[:, ts >= CAL_BURN].mean(1)}
    if kind == "slow":
        return {"tracking": H[:, ts >= T_SHIFT].mean(1)}
    m = [abrupt_metrics(ts, h, tgt) for h in H]
    return {"lag": np.array([x[0] for x in m]), "post_shift_mean_residual": np.array([x[1] for x in m])}


def summarize(J):
    summ, pairs = {}, {}
    for key, d in J["track"].items():
        row = {}
        for n in d["rates"]:
            ent = {"rate": d["rates"][n], "n_seeds": len(TRACK_SEEDS)}
            for k, v in _metric(J, key, n).items():
                ent[f"{k}_mean"] = float(np.nanmean(v))
                ent[f"{k}_sd"] = float(np.nanstd(v, ddof=1))
                if k == "lag":
                    ent["lag_unrecovered"] = int(np.isnan(v).sum())
                    ent["lags"] = v.tolist()
            if n in d.get("detections", {}):
                ent["detections_per_run_mean"] = float(np.mean([len(x) for x in d["detections"][n]]))
                ent["first_detection_median"] = float(np.median([x[0] for x in d["detections"][n]])) if all(d["detections"][n]) else None
            row[n] = ent
        summ[key] = row
        print(key)
        for n, e in row.items():
            print(f"   {n:44s} " + " ".join(f"{k} {v:.4g}" for k, v in e.items() if isinstance(v, float)), flush=True)
    # paired differences (per seed, same stream): every tracker minus the best KL-Shampoo arm of the same kind
    for key, d in J["track"].items():
        kind = key.split("|")[1]
        mets = {n: _metric(J, key, n) for n in d["rates"]}
        kl = [n for n in d["rates"] if n.startswith("KL-Shampoo")]
        if not kl:
            continue
        mk = {"stationary": "floor", "slow": "tracking", "abrupt": "post_shift_mean_residual"}[kind]
        ref = min(kl, key=lambda n: np.nanmean(mets[n][mk]))
        for n in d["rates"]:
            if n == ref:
                continue
            for k in mets[n]:
                dd = mets[n][k] - mets[ref][k]
                pairs[f"{key}|{n} - {ref}|{k}"] = {"mean": float(np.nanmean(dd)), "sd": float(np.nanstd(dd, ddof=1)),
                                                   "wins": int(np.sum(dd < 0)), "n": int(np.sum(np.isfinite(dd)))}
    J["summary"], J["paired"] = summ, pairs
    J["protocol"] = {"population": "matrix-normal G = Sa^{1/2} Z Sb^{1/2}, cond(Sa)=1e3, cond(Sb)=1e2, random eigenbases",
                     "sizes": ["64x256", "256x1024"], "start": "exact fixed point of the initial population",
                     "dtype": "float32 (residual evaluated in float64)",
                     "metric": "mode-whitening residual max(||E[YY^T]/d_b - I||_F/sqrt(d_a), ||E[Y^T Y]/d_a - I||_F/sqrt(d_b))",
                     "matching": "each steady-state arm's constant rate (psgd/KLT lr, KL-Shampoo beta2) set by log-log interpolation so its "
                                 f"stationary floor (mean residual over steps {CAL_BURN}-{CAL_STEPS}, {CAL_STEPS}-step streams) on calibration "
                                 f"seeds {CAL_SEEDS} equals the target 0.1; grids {GRIDS}",
                     "abrupt": f"Sa -> Ua Sa Ua^T, Sb -> Ub Sb Ub^T (random orthogonal) at step {T_SHIFT}; lag = first step after the shift "
                               "with residual < 2 x target; post-shift mean residual over steps 500-2500",
                     "slow": f"block-plane rotation of both eigenbases at {OMEGA} rad/step; tracking residual = mean over steps {T_SHIFT}-end",
                     "boost": "shift-triggered rate boost (Detector/Booster in the script): the same detector for every tracker; profile "
                              f"selected per family from {BOOST_GRID} by the post-shift mean residual on the calibration seeds' abrupt streams; "
                              "the base rate stays the matched constant rate; reinit = re-initialise the state at the detection",
                     "steps": STEPS, "reported_seeds": TRACK_SEEDS,
                     "paired": "per-seed differences against the best KL-Shampoo arm of the same stream kind (by the kind's main metric); "
                               "wins = seeds on which the tracker is lower",
                     "stats": "mean ± sample sd (ddof=1) over 20 reported seeds", "every": 10,
                     "hardware": "TPU-VM host CPUs, torch CPU, one thread per job"}


# ---------------------------------------------------------------- timing
def timing():
    out = {}
    for (da, db), names in (((64, 256), TRACKERS_ALL), ((256, 1024), TRACKERS_ALL)):
        pop = Population(0, da, db)
        Sa_h, Sb_h = spd_pow(pop.Sa0, 0.5), spd_pow(pop.Sb0, 0.5)
        Gs = [pop.sample(Sa_h, Sb_h).float() for _ in range(60)]
        for n in names:
            k = make(n, da, db, 0.01, torch.float32, pop.Sa0, pop.Sb0)
            for G in Gs[:10]:
                k.step(G)
            t0 = time.perf_counter()
            for G in Gs[10:]:
                k.step(G)
            dt = (time.perf_counter() - t0) / 50
            out[f"{da}x{db}|{n}"] = dt
            print(f"timing {da}x{db} {n}: {1e3*dt:.2f} ms/step", flush=True)
    out["note"] = "float32, torch CPU, 2 threads, Apple M4 Pro, shared machine; mean over 50 steps after 10 warm-up steps; QR-refresh cost amortised"
    path = os.path.join(OUT, "kl_root_tracking.json")
    J = json.load(open(path)) if os.path.exists(path) else {}
    J["timing_s_per_step"] = out
    json.dump(J, open(path, "w"))


def restart_timing():
    """cost of the closed-form restart (window steps: two Cholesky factorisations and solves, float64; set: one
    eigendecomposition per factor) against KL-Shampoo (ideal)'s per-step cost and QEQ's step, same machine/threads as timing."""
    out = {}
    for (da, db) in SIZES:
        pop = Population(0, da, db)
        Gs = [pop.sample(spd_pow(pop.Sa0, 0.5), spd_pow(pop.Sb0, 0.5)).float() for _ in range(60)]
        res = {}
        for n in ("QEQ", "KL-Shampoo (ideal)"):
            k = make(n, da, db, 0.01, torch.float32, pop.Sa0, pop.Sb0)
            for G in Gs[:10]:
                k.step(G)
            t0 = time.perf_counter()
            for G in Gs[10:]:
                k.step(G)
            res[n] = (time.perf_counter() - t0) / 50
        W = 50
        b = Booster(make("QEQ", da, db, 0.01, torch.float32, pop.Sa0, pop.Sb0), None, False, ("decay", 100.0, 3.0, 0.0049, W, True))
        c = float(torch.mean(Gs[0].double() ** 2) ** 0.5)
        b.ema = {"s": 0, "Sa": c * torch.eye(da, dtype=torch.float64), "Sb": c * torch.eye(db, dtype=torch.float64), "m": c ** 2}
        t0 = time.perf_counter()
        for G in Gs[:W]:
            b._restart_step(G)
        win = (time.perf_counter() - t0 - b.restart_seconds) / W
        res["restart window step (extra, float64)"] = win
        res["restart set (one eigh per factor, float64)"] = b.restart_seconds
        for kk, v in res.items():
            out[f"{da}x{db}|{kk}"] = v
            print(f"{da}x{db} {kk}: {1e3 * v:.2f} ms", flush=True)
    out["note"] = "torch CPU, 2 threads, Apple M4 Pro, shared machine; trackers float32 (mean over 50 steps), restart float64"
    J = json.load(open(TRACK_PATH)) if os.path.exists(TRACK_PATH) else {}
    J["restart_cost"] = out
    json.dump(J, open(TRACK_PATH, "w"))


# ---------------------------------------------------------------- misspecification
def kron_np(Pb, Pa):
    return np.kron(Pb, Pa)


def mode_gram_ops(C, da, db):
    C4 = C.reshape(da, db, da, db, order="F")          # C[(i,k),(j,l)], column-major vec: index i + da*k

    def Ea(Mb):    # E[G Mb G^T]_{ij} = sum_{k,l} Mb_{lk} C[(i,k),(j,l)]
        return np.einsum("ikjl,lk->ij", C4, Mb)

    def Eb(Ma):    # E[G^T Ma G]_{kl} = sum_{i,j} Ma_{ij} C[(i,k),(j,l)]
        return np.einsum("ikjl,ij->kl", C4, Ma)
    return Ea, Eb


def sqrtm_np(M, p):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return (V * w ** p) @ V.T


def mode_whitening_point(C, da, db, iters=5000):
    """Claim 2 by alternation: S_a = E[G S_b^-1 G^T]/d_b, S_b = E[G^T S_a^-1 G]/d_a; P_k = S_k^{-1/2}."""
    Ea, Eb = mode_gram_ops(C, da, db)
    Sa, Sb = np.eye(da), np.eye(db)
    for _ in range(iters):
        Sa_new = Ea(np.linalg.inv(Sb)) / db
        Sb_new = Eb(np.linalg.inv(Sa_new)) / da
        if max(np.abs(Sa_new - Sa).max() / np.abs(Sa).max(), np.abs(Sb_new - Sb).max() / np.abs(Sb).max()) < 1e-14:
            Sa, Sb = Sa_new, Sb_new
            break
        Sa, Sb = Sa_new, Sb_new
        c = np.trace(Sa) / da
        Sa, Sb = Sa / c, Sb * c
    return sqrtm_np(Sa, -0.5), sqrtm_np(Sb, -0.5)


def li_criterion_point(C, da, db, iters=20000):
    """argmin over P = Pb (x) Pa of tr(PC) + tr(P^-1) by exact block minimisation:
    Pa = sqrt(tr(Pb^-1)) E[G Pb G^T]^{-1/2}, and likewise for Pb (jointly convex? no; each block step is exact)."""
    Ea, Eb = mode_gram_ops(C, da, db)
    Pa, Pb = np.eye(da), np.eye(db)
    for _ in range(iters):
        Pa_new = math.sqrt(np.trace(np.linalg.inv(Pb))) * sqrtm_np(Ea(Pb), -0.5)
        Pb_new = math.sqrt(np.trace(np.linalg.inv(Pa_new))) * sqrtm_np(Eb(Pa_new), -0.5)
        delta = np.linalg.norm(np.kron(Pb_new, Pa_new) - np.kron(Pb, Pa)) / np.linalg.norm(np.kron(Pb, Pa))
        Pa, Pb = Pa_new, Pb_new
        c = math.sqrt(np.abs(Pa).max() / np.abs(Pb).max())
        Pa, Pb = Pa / c, Pb * c
        if delta < 1e-13:
            break
    return Pa, Pb


def li_value(P, C):
    return float(np.trace(P @ C) + np.trace(np.linalg.inv(P)))


def full_resid(P, C):
    N = C.shape[0]
    return float(np.linalg.norm(P @ C @ P - np.eye(N)) / math.sqrt(N))


def best_scale_full(P, C):
    """min over c>0 of ||c^2 PCP - I||_F: c^2 = tr(M)/tr(M^2), M = PCP."""
    M = P @ C @ P
    c2 = np.trace(M) / np.trace(M @ M)
    return math.sqrt(c2) * P


def best_full_whitening_point(C, da, db, init):
    """argmin over Kronecker P of ||PCP - I||_F, by L-BFGS on Cholesky-like factors (float64)."""
    Ct = torch.tensor(C)
    N = da * db
    La = torch.tensor(np.linalg.cholesky(init[0]), requires_grad=True)
    Lb = torch.tensor(np.linalg.cholesky(init[1]), requires_grad=True)
    opt = torch.optim.LBFGS([La, Lb], lr=1.0, max_iter=1000, tolerance_grad=1e-12, tolerance_change=1e-15, history_size=50,
                            line_search_fn="strong_wolfe")
    I = torch.eye(N, dtype=torch.float64)

    def closure():
        opt.zero_grad()
        Pa = torch.tril(La) @ torch.tril(La).T
        Pb = torch.tril(Lb) @ torch.tril(Lb).T
        P = torch.kron(Pb, Pa)
        loss = torch.sum((P @ Ct @ P - I) ** 2)
        loss.backward()
        return loss
    for _ in range(3):
        opt.step(closure)
    Pa = (torch.tril(La) @ torch.tril(La).T).detach().numpy()
    Pb = (torch.tril(Lb) @ torch.tril(Lb).T).detach().numpy()
    return Pa, Pb


def quad_rates(P, H):
    """Preconditioned GD on f = x^T H x / 2 with step P H: spectrum of P^{1/2} H P^{1/2}; condition number and the
    worst-case number of steps to shrink the loss by 1e-6 with the optimal fixed step."""
    Ph = sqrtm_np(P, 0.5)
    w = np.linalg.eigvalsh(Ph @ H @ Ph)
    k = float(w.max() / w.min())
    rho = (k - 1) / (k + 1)
    steps = 1 if k <= 1 + 1e-12 else int(math.ceil(math.log(1e-6) / (2 * math.log(rho))))
    return k, steps


def rel_dist_scaled(P1, P2):
    """relative Frobenius distance after optimal scaling of P1 onto P2."""
    c = np.sum(P1 * P2) / np.sum(P1 * P1)
    return float(np.linalg.norm(c * P1 - P2) / np.linalg.norm(P2))


def misspec():
    out = {"protocol": {"populations": "C = Sb (x) Sa + eps * tr(Sb (x) Sa)/N * vv^T with a random unit v (column-major vec); "
                                       "3x4: cond 10 each, seeds 0-9, eps in {0.5, 2, 10}; 8x12: Figure 1's non-Kronecker population",
                        "points": {"mode": "KL-Shampoo Claim 2 by alternation = psgd.py Kron-flow fixed point",
                                   "li": "argmin over Kronecker P of tr(PC)+tr(P^-1), exact block minimisation",
                                   "full": "argmin over Kronecker P of ||PCP - I||_F (L-BFGS)"},
                        "quadratic": "H = C^{1/2}; kappa(P^{1/2} H P^{1/2}) and worst-case steps to 1e-6 with the optimal fixed step"},
           "cases": []}

    def one(C, da, db, label):
        Pm = np.kron(*mode_whitening_point(C, da, db)[::-1])
        pa, pb = li_criterion_point(C, da, db)
        Pl = np.kron(pb, pa)
        fa, fb = best_full_whitening_point(C, da, db, mode_whitening_point(C, da, db))
        Pf = np.kron(fb, fa)
        H = sqrtm_np(C, 0.5)
        Cinvh = sqrtm_np(C, -0.5)
        row = {"label": label}
        for name, P in (("mode", Pm), ("li", Pl), ("full", Pf), ("unstructured C^-1/2", Cinvh)):
            k, st = quad_rates(P, H)
            row[name] = {"full_residual_best_scale": full_resid(best_scale_full(P, C), C), "kappa_PH": k, "steps_1e-6": st,
                         "li_value_best_scale": min(li_value(c * P, C) for c in np.exp(np.linspace(-3, 3, 2001)))}
        row["dist_mode_li"] = rel_dist_scaled(Pm, Pl)
        row["dist_mode_full"] = rel_dist_scaled(Pm, Pf)
        row["dist_li_full"] = rel_dist_scaled(Pl, Pf)
        k0, s0 = quad_rates(np.eye(da * db), H)
        row["identity"] = {"kappa_PH": k0, "steps_1e-6": s0}
        out["cases"].append(row)
        print(label, json.dumps({k: (v if not isinstance(v, dict) else {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
                                 for k, v in row.items()}), flush=True)

    for eps in (0.5, 2.0, 10.0):
        for seed in range(10):
            g = np.random.default_rng(seed)
            da, db = 3, 4
            Sa, Sb = random_spd(g, da, 10.0), random_spd(g, db, 10.0)
            Ck = np.kron(Sb, Sa)
            v = g.standard_normal(da * db)
            v /= np.linalg.norm(v)
            C = Ck + eps * np.trace(Ck) / (da * db) * np.outer(v, v)
            one(C, da, db, f"3x4|eps={eps:g}|seed={seed}")
    # Figure 1's non-Kronecker population (exp_kl_root_figures.py, rng 3)
    rng = np.random.default_rng(3)
    da, db = 8, 12
    from verify_symmetry_psgd_identities import random_spd as rs_fig
    Sa_true, Sb_true = rs_fig(rng, da, 1e3), rs_fig(rng, db, 1e2)
    Ck = np.kron(Sb_true, Sa_true)
    v = rng.standard_normal(da * db)
    v /= np.linalg.norm(v)
    Cm = Ck + 0.5 * np.trace(Ck) / (da * db) * np.outer(v, v) * 20
    one(Cm, da, db, "8x12|figure-1 population")
    # summaries for 3x4
    summ = {}
    for eps in (0.5, 2.0, 10.0):
        rows = [r for r in out["cases"] if r["label"].startswith(f"3x4|eps={eps:g}|")]
        summ[f"3x4|eps={eps:g}"] = {
            "dist_mode_li_median": float(np.median([r["dist_mode_li"] for r in rows])),
            "dist_mode_li_range": [float(min(r["dist_mode_li"] for r in rows)), float(max(r["dist_mode_li"] for r in rows))],
            "dist_mode_full_median": float(np.median([r["dist_mode_full"] for r in rows])),
            **{f"kappa_{n}_median": float(np.median([r[n]["kappa_PH"] for r in rows])) for n in ("mode", "li", "full")},
            **{f"fullres_{n}_median": float(np.median([r[n]["full_residual_best_scale"] for r in rows])) for n in ("mode", "li", "full")},
            "mode_beats_li_kappa": int(sum(r["mode"]["kappa_PH"] < r["li"]["kappa_PH"] for r in rows)),
            "n": len(rows)}
        print(f"3x4 eps={eps}: {summ[f'3x4|eps={eps:g}']}")
    out["summary"] = summ
    json.dump(out, open(os.path.join(OUT, "kl_root_misspec.json"), "w"), indent=1)


# ---------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG,
        "axes.edgecolor": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "text.color": C_TEXT, "font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#c9c3bb", "grid.linewidth": 0.6,
        "figure.dpi": 150, "savefig.dpi": 220,
    })
    return plt


# blog palette: psgd.py / KLT trackers in the rose family (#7a3535 = QEQ), KL-Shampoo arms in greys (#4c5159 = ideal)
COLS = {"QEQ": C_PSGD, "QUAD": C_HYB, "Q0.5EQ1.5": "#c48a8a", "QUAD4P": C_ADAM, "exact KLT-QUAD": "#4a1f1f",
        "KL-Shampoo (ideal)": C_MUON, "KL-Shampoo (QR 10)": "#8a919b", "KL-Shampoo (QR 100)": "#b3b8bf"}
LSS = {"QEQ": "-", "QUAD": "--", "Q0.5EQ1.5": ":", "exact KLT-QUAD": "-", "KL-Shampoo (ideal)": "-",
       "KL-Shampoo (QR 10)": "--", "KL-Shampoo (QR 100)": "-."}


def figures():
    plt = style()
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "legend.fontsize": 11.5})
    # precision
    P = json.load(open(os.path.join(OUT, "kl_root_precision.json")))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.9))
    ts = np.arange(0, 10_001, 100)
    for ax, size in zip(axes, ("8x12", "64x256")):
        ns = 5 if size == "8x12" else 1
        for dn, lw in (("float32", 1.8), ("bfloat16", 1.8)):
            for sel, col, ls in (("QEQ", C_PSGD, "-"), ("QUAD4P", C_MUON, "--")):
                H = np.array([P["runs"][f"{size}|seed={s}|{dn}|{sel}"]["dist_from_fp64"] for s in range(ns)])
                ax.semilogy(ts[1:], H.mean(0)[1:], color=col, ls=ls, lw=lw, alpha=1.0 if dn == "bfloat16" else 0.55,
                            label=f"{sel}, {dn}")
            H = np.array([P["runs"][f"{size}|seed={s}|{dn}|QEQ-vs-QUAD4P"]["dist"] for s in range(ns)])
            ax.semilogy(ts[1:], H.mean(0)[1:], color=C_ADAM, ls=":", lw=1.6, alpha=1.0 if dn == "bfloat16" else 0.55,
                        label=f"QEQ vs QUAD4P, {dn}")
        ax.set_xlabel("stochastic updates (lr 0.1, no damping)")
        ax.set_ylabel(r"relative distance of $P$ (mean over seeds)")
        ax.set_title(f"distance from the float64 trajectory,\n{size.replace('x', '×')}", fontsize=12)
        ax.grid(True, which="both", alpha=0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, fontsize=11.5, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(os.path.join(OUT, "kl_root_precision.png"), bbox_inches="tight")
    plt.close(fig)
    # tracking: rows = sizes, columns = stream kinds; the seven base trackers plus the selected boosted arms
    J = json.load(open(os.path.join(OUT, "kl_root_tracking.json")))
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 10.0))
    for row, size in zip(axes, ("64x256", "256x1024")):
        for ax, kind in zip(row, ("stationary", "abrupt", "slow")):
            d = J["track"].get(f"{size}|{kind}")
            if d is None:
                continue
            ts = np.array(d["ts"])
            zoom = []
            for n in d["rates"]:
                bn = base_name(n)
                if n in TRACKERS_ALL:
                    col, ls, lw, lab = COLS[n], LSS[n], 1.5, n
                elif "restart" in spec_opts(n):
                    if kind != "abrupt":
                        continue                  # no detection on these streams: identical to the base tracker
                    col, ls, lw = COLS[bn], "-", 2.4
                    lab = f"{bn} + boost + closed-form restart"
                elif "boost" in spec_opts(n) and bn in ("QEQ", "KL-Shampoo (ideal)"):
                    re = "reinit" in spec_opts(n)
                    col = C_PSGD if bn == "QEQ" else C_MUON
                    ls, lw = (":" if re else (0, (5, 1))), 2.0
                    lab = f"{bn} + boost" + (" + reinit" if re else "")
                else:
                    continue
                H = np.array([d["seeds"][s][n] for s in d["seeds"]])
                ax.semilogy(ts, np.median(H, 0), color=col, ls=ls, lw=lw, label=lab)
                if kind == "abrupt" and ("reinit" in spec_opts(n) or ("restart" in spec_opts(n) and bn == "QEQ")):
                    zoom.append((ts, np.median(H, 0), col, ls, lw))
            ax.axhline(0.1, color=C_TEXT, lw=0.8, ls=":")
            if kind == "abrupt":
                ax.axhline(0.2, color=C_TEXT, lw=0.6, ls="--", alpha=0.5)
                # inset: recovery window, re-initialised arms and the QEQ closed-form restart only
                axi = ax.inset_axes([0.55, 0.38, 0.42, 0.34])
                for zt, zh, zc, zl, zw in sorted(zoom, key=lambda z: z[2] == C_MUON):   # KL-Shampoo drawn last, dashed
                    m = (zt >= 500) & (zt <= 800)
                    kl = zc == C_MUON
                    axi.plot(zt[m], zh[m], color=zc, ls=(0, (3, 2)) if kl else zl, lw=1.3 if kl else zw * 0.8)
                axi.set_yscale("log")
                axi.axhline(0.2, color=C_TEXT, lw=0.6, ls="--", alpha=0.5)
                axi.axhline(0.1, color=C_TEXT, lw=0.6, ls=":")
                axi.set_xlim(500, 800)
                axi.set_ylim(0.09, 2.0)
                axi.tick_params(labelsize=10)
                axi.set_facecolor(C_BG)
                axi.grid(True, which="both", alpha=0.3)
            ax.set_ylim(3e-2, None)
            ax.set_xlabel("stochastic updates")
            ax.set_ylabel("mode residual (median, 20 seeds)")
            ax.set_title({"stationary": "stationary, matched floor 0.1", "abrupt": f"abrupt rotation of both\nfactors at step {T_SHIFT}",
                          "slow": f"both eigenbases rotating\nat {OMEGA:g} rad/step"}[kind] + f", {size.replace('x', '×')}", fontsize=12)
            ax.grid(True, which="both", alpha=0.4)
    h, l = axes[0][1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=11.5)
    fig.savefig(os.path.join(OUT, "kl_root_tracking.png"), bbox_inches="tight")
    plt.close(fig)
    print("saved figures")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "precision":
        precision(sys.argv[2] if len(sys.argv) > 2 else None)
    elif mode in ("calib", "boost", "track"):
        # python exp_kl_root_trackers.py <calib|boost|track> <nproc> [64x256|256x1024]
        nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        sizes = [tuple(int(x) for x in sys.argv[3].split("x"))] if len(sys.argv) > 3 else SIZES
        fn = {"calib": cal_jobs, "boost": boost_jobs, "track": track_jobs}[mode]
        run_pool([j for size in sizes for j in fn(size)], nproc)
    elif mode == "assemble":
        assemble()
    elif mode == "timing":
        timing()
    elif mode == "restart_timing":
        restart_timing()
    elif mode == "misspec":
        misspec()
    elif mode == "figures":
        figures()
    else:
        raise SystemExit(mode)
