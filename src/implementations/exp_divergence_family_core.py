"""Shared machinery for the divergence-family study: which divergence should a
Kronecker preconditioner fit?

Conventions.  G is the m×n gradient, g = vec(G) column-major, so vec(A G B) =
(Bᵀ⊗A) g.  A Kronecker covariance model is K = K_b ⊗ K_a (K_a: m×m rows, K_b: n×n
columns) and the whitening preconditioner is P = K^{-1/2} = P_b ⊗ P_a.  C = E[g gᵀ]
is the full N×N gradient covariance, N = m n.

Every divergence below is a function D(C, K) ≥ 0 with D = 0 iff K = C (for Li's
criterion and its power family: iff K^{-1/2} = C^{-1/2}).  The spectral ones are
Σ_i f(λ_i(K⁻¹C)) with f convex, f(1) = f'(1) = 0.

All fits are over the Kronecker family with a log-Cholesky parameterisation of the
two factors, minimised by L-BFGS in float64.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

# ---------------------------------------------------------------- palette (blog)
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"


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


# ---------------------------------------------------------------- linear algebra helpers
def sym(x):
    return (x + x.T) / 2


def spd_fn(x: torch.Tensor, fn: Callable) -> torch.Tensor:
    w, q = torch.linalg.eigh(sym(x))
    return (q * fn(w)) @ q.T


def spd_pow(x, p):
    return spd_fn(x, lambda w: w.clamp_min(1e-300) ** p)


def spd_log(x):
    return spd_fn(x, lambda w: torch.log(w.clamp_min(1e-300)))


def random_orth(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def random_spd(rng: np.random.Generator, n: int, cond: float) -> np.ndarray:
    q = random_orth(rng, n)
    return (q * np.geomspace(1.0, cond, n)) @ q.T


def kron(b, a):
    return torch.kron(b, a)


def mode_grams(C: torch.Tensor, Wa: torch.Tensor, Wb: torch.Tensor, m: int, n: int):
    """E[G Wb Gᵀ] (m×m) and E[Gᵀ Wa G] (n×n) for vec(G) ~ (0, C), column-major vec."""
    C4 = C.reshape(n, m, n, m)          # index [(k,i),(l,j)] -> C[i + m k, j + m l]
    EGWbGt = torch.einsum("kilj,kl->ij", C4, Wb)
    EGtWaG = torch.einsum("kilj,ij->kl", C4, Wa)
    return EGWbGt, EGtWaG


# ---------------------------------------------------------------- populations
def kron_population(rng, m, n, cond_a=30.0, cond_b=30.0):
    Sa, Sb = random_spd(rng, m, cond_a), random_spd(rng, n, cond_b)
    return np.kron(Sb, Sa)


def departure(Ck: np.ndarray, eps: float, kind: str, rng) -> np.ndarray:
    """Move a Kronecker covariance away from Kronecker structure.
    'wishart': geodesic-free convex mix with a random full-rank SPD of equal trace.
    'spike'  : add ε·tr(C)/N·N^{1/2} × a random rank-one direction (audit's kind)."""
    N = Ck.shape[0]
    if kind == "wishart":
        X = rng.standard_normal((N, 2 * N))
        W = X @ X.T
        W *= np.trace(Ck) / np.trace(W)
        return (1 - eps) * Ck + eps * W
    if kind == "spike":
        v = rng.standard_normal(N)
        v /= np.linalg.norm(v)
        return Ck + eps * np.trace(Ck) / math.sqrt(N) * np.outer(v, v)
    raise ValueError(kind)


# ---------------------------------------------------------------- the divergences
# Each entry: (param, fn).  param = "K": fn(C, Ka, Kb, ctx) with K = Kb⊗Ka the covariance model.
#                           param = "P": fn(C, Pa, Pb, ctx) with P = Pb⊗Pa the preconditioner (K = P^{-2}).
# ctx carries C-only precomputations (C⁻¹, log C, log det C, C^{1/2}).

def _logdet(x):
    return torch.linalg.slogdet(x)[1]


def _kron_logdet(Ka, Kb, m, n):
    return n * _logdet(Ka) + m * _logdet(Kb)


def _inv_kron(Ka, Kb):
    return kron(torch.linalg.inv(Kb), torch.linalg.inv(Ka))


def _eig_KinvC(C, Ka, Kb):
    La, Lb = torch.linalg.cholesky(sym(Ka)), torch.linalg.cholesky(sym(Kb))
    Linv = kron(torch.linalg.inv(Lb), torch.linalg.inv(La))
    return torch.linalg.eigvalsh(sym(Linv @ C @ Linv.T))


def d_fwd_kl(C, Ka, Kb, ctx):
    m, n = Ka.shape[0], Kb.shape[0]
    return torch.trace(_inv_kron(Ka, Kb) @ C) - ctx["logdetC"] + _kron_logdet(Ka, Kb, m, n) - m * n


def d_rev_kl(C, Ka, Kb, ctx):
    m, n = Ka.shape[0], Kb.shape[0]
    return torch.trace(ctx["Cinv"] @ kron(Kb, Ka)) + ctx["logdetC"] - _kron_logdet(Ka, Kb, m, n) - m * n


def d_jeffreys(C, Ka, Kb, ctx):
    return 0.5 * (d_fwd_kl(C, Ka, Kb, ctx) + d_rev_kl(C, Ka, Kb, ctx))


def make_alpha_logdet(alpha: float):
    """Chebbi–Moakher α-log-det: 4/(1-α²) log det[((1-α)C + (1+α)K)/2] / (det C^{(1-α)/2} det K^{(1+α)/2}).
    α→1 gives the forward (Burg/KL) case, α→-1 the reverse, α = 0 is 4× the Stein S-divergence."""
    def d(C, Ka, Kb, ctx):
        m, n = Ka.shape[0], Kb.shape[0]
        mix = 0.5 * (1 - alpha) * C + 0.5 * (1 + alpha) * kron(Kb, Ka)
        return 4 / (1 - alpha ** 2) * (_logdet(mix) - 0.5 * (1 - alpha) * ctx["logdetC"]
                                         - 0.5 * (1 + alpha) * _kron_logdet(Ka, Kb, m, n))
    return d


def d_airm(C, Ka, Kb, ctx):
    lam = _eig_KinvC(C, Ka, Kb)
    return (torch.log(lam) ** 2).sum()


def d_log_euclid(C, Ka, Kb, ctx):
    m, n = Ka.shape[0], Kb.shape[0]
    logK = kron(spd_log(Kb), torch.eye(m)) + kron(torch.eye(n), spd_log(Ka))
    return ((ctx["logC"] - logK) ** 2).sum()


def d_frobenius(C, Ka, Kb, ctx):
    """Van Loan–Pitsianis nearest Kronecker product ‖C − K‖²_F (affine in C up to the C-only ‖C‖²)."""
    return ((C - kron(Kb, Ka)) ** 2).sum()


def make_power(q: int):
    """Li's power family on P: tr(P^q C) + q/(2-q) tr(P^{q-2}) (q = 2: tr(P²C) − 2 log det P).
    q = 1 is Li's whitening criterion tr(PC) + tr(P⁻¹); q = 2 is 2× the forward KL in P.
    Every member's unconstrained minimiser is P = C^{-1/2}."""
    def d(C, Pa, Pb, ctx):
        m, n = Pa.shape[0], Pb.shape[0]
        Pq = kron(torch.linalg.matrix_power(Pb, q), torch.linalg.matrix_power(Pa, q))
        data = torch.trace(Pq @ C)
        if q == 2:
            reg = -2 * (n * _logdet(Pa) + m * _logdet(Pb))
            const = ctx["logdetC"] + m * n
        else:
            r = q - 2
            if r < 0:
                ta, tb = torch.trace(torch.linalg.matrix_power(torch.linalg.inv(Pa), -r)), torch.trace(torch.linalg.matrix_power(torch.linalg.inv(Pb), -r))
            else:
                ta, tb = torch.trace(torch.linalg.matrix_power(Pa, r)), torch.trace(torch.linalg.matrix_power(Pb, r))
            reg = q / (2 - q) * ta * tb
            const = 0.0
            # minimum value: Σ c_i^{(2-q)/2} (1 + q/(2-q)) = 2/(2-q) tr C^{(2-q)/2}
            const = 2 / (2 - q) * ctx["trCpow"][q]
        return data + reg - const
    return d


def make_matrix_beta(beta: float):
    """Matrix β-divergence = Bregman divergence of φ(X) = tr X^β/(β(β−1)) (β = 1: von Neumann,
    φ = tr X log X; β = 2: ½‖·‖²_F; β → 0: Burg/LogDet = matrix Itakura–Saito = forward KL)."""
    def d(C, Ka, Kb, ctx):
        m, n = Ka.shape[0], Kb.shape[0]
        if beta == 1.0:
            logK = kron(spd_log(Kb), torch.eye(m)) + kron(torch.eye(n), spd_log(Ka))
            return torch.trace(C @ ctx["logC"]) - torch.trace(C @ logK) - torch.trace(C) + torch.trace(Ka) * torch.trace(Kb)
        Kpow = kron(spd_pow(Kb, beta - 1), spd_pow(Ka, beta - 1))
        trKb = torch.trace(spd_pow(Ka, beta)) * torch.trace(spd_pow(Kb, beta))
        return (ctx["trCbeta"](beta) + (beta - 1) * trKb - beta * torch.trace(C @ Kpow)) / (beta * (beta - 1))
    return d


def make_ab_logdet(a: float, b: float):
    """Cichocki–Cruces–Amari α-β log-det: Σ 1/(αβ) log[(α x^β + β x^{−α})/(α+β)], x ∈ λ(K⁻¹C)."""
    def d(C, Ka, Kb, ctx):
        x = _eig_KinvC(C, Ka, Kb)
        return (torch.log((a * x ** b + b * x ** (-a)) / (a + b))).sum() / (a * b)
    return d


@dataclass
class Div:
    name: str
    param: str            # "K" or "P"
    fn: Callable
    spectral: bool
    label: str


DIVERGENCES = [
    Div("fwd_kl", "K", d_fwd_kl, True, "forward KL (log-det; KL-Shampoo)"),
    Div("rev_kl", "K", d_rev_kl, True, "reverse KL"),
    Div("jeffreys", "K", d_jeffreys, True, "Jeffreys"),
    Div("alpha_+0.5", "K", make_alpha_logdet(0.5), True, "α-log-det, α=+½"),
    Div("stein", "K", make_alpha_logdet(0.0), True, "Stein / S-divergence (α=0)"),
    Div("alpha_-0.5", "K", make_alpha_logdet(-0.5), True, "α-log-det, α=−½"),
    Div("airm", "K", d_airm, True, "affine-invariant Riemannian (log²)"),
    Div("log_euclid", "K", d_log_euclid, False, "log-Euclidean"),
    Div("li_q1", "P", make_power(1), False, "Li's criterion tr(PC)+tr(P⁻¹)"),
    Div("power_q3", "P", make_power(3), False, "power family q=3"),
    Div("frobenius", "K", d_frobenius, False, "Frobenius (nearest Kron.)"),
    Div("beta_1_vonneumann", "K", make_matrix_beta(1.0), False, "matrix β=1 (von Neumann)"),
    Div("beta_0.5", "K", make_matrix_beta(0.5), False, "matrix β=½"),
    Div("ab_logdet_0.5_0.5", "K", make_ab_logdet(0.5, 0.5), True, "α-β log-det (½,½)"),
]
DIV_BY_NAME = {d.name: d for d in DIVERGENCES}


def context(C: torch.Tensor) -> dict:
    w, q = torch.linalg.eigh(sym(C))
    return {"Cinv": (q / w) @ q.T, "logdetC": torch.log(w).sum(), "logC": (q * torch.log(w)) @ q.T,
            "Chalf": (q * w.sqrt()) @ q.T, "trCpow": {1: (w ** 0.5).sum(), 3: (w ** -0.5).sum()},
            "trCbeta": (lambda b, w=w: (w ** b).sum())}


# ---------------------------------------------------------------- Kronecker fitting
def _tril_param(n):
    return torch.zeros(n * (n + 1) // 2)


def _unpack(theta, n):
    L = torch.zeros(n, n)
    idx = torch.tril_indices(n, n)
    L = L.index_put((idx[0], idx[1]), theta)
    d = torch.diagonal(L)
    L = L - torch.diag(d) + torch.diag(torch.exp(d))
    return L @ L.T


def _pack(M):
    L = torch.linalg.cholesky(sym(M))
    L = L - torch.diag(torch.diagonal(L)) + torch.diag(torch.log(torch.diagonal(L)))
    idx = torch.tril_indices(M.shape[0], M.shape[0])
    return L[idx[0], idx[1]].clone()


def flip_flop(C: torch.Tensor, m: int, n: int, iters: int = 2000, tol: float = 1e-14):
    """Gaussian MLE of a Kronecker covariance (Dutilleul 1999): A = E[G B⁻¹ Gᵀ]/n, B = E[Gᵀ A⁻¹ G]/m.
    Its fixed point is the forward-KL (KL-Shampoo Claim 2) stationarity."""
    Ka, Kb = torch.eye(m), torch.eye(n)
    for _ in range(iters):
        A_new = mode_grams(C, torch.eye(m), torch.linalg.inv(Kb), m, n)[0] / n
        B_new = mode_grams(C, torch.linalg.inv(A_new), torch.eye(n), m, n)[1] / m
        delta = (torch.linalg.norm(A_new - Ka) / torch.linalg.norm(A_new)
                 + torch.linalg.norm(B_new - Kb) / torch.linalg.norm(B_new))
        Ka, Kb = A_new, B_new
        if delta < tol:
            break
    return balance(Ka, Kb)


def balance(Ka, Kb):
    """Fix the scalar gauge K_a → c K_a, K_b → K_b / c by equalising the factors' mean log-eigenvalue."""
    la = torch.linalg.slogdet(sym(Ka))[1] / Ka.shape[0]
    lb = torch.linalg.slogdet(sym(Kb))[1] / Kb.shape[0]
    s = torch.exp((lb - la) / 2)
    return Ka * s, Kb / s


def fit_kron(div: Div, C: torch.Tensor, m: int, n: int, init=None, iters: int = 400):
    """Minimise D(C, K) over K = K_b⊗K_a; returns balanced (K_a, K_b) as covariance factors."""
    ctx = context(C)
    if init is None:
        Ka0, Kb0 = flip_flop(C, m, n, iters=200)
    else:
        Ka0, Kb0 = init
    if div.param == "P":
        Ma0, Mb0 = spd_pow(Ka0, -0.5), spd_pow(Kb0, -0.5)
    else:
        Ma0, Mb0 = Ka0, Kb0
    ta, tb = _pack(Ma0).requires_grad_(), _pack(Mb0).requires_grad_()
    opt = torch.optim.LBFGS([ta, tb], lr=1.0, max_iter=iters, tolerance_grad=1e-13, tolerance_change=1e-16,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        val = div.fn(C, _unpack(ta, m), _unpack(tb, n), ctx)
        val.backward()
        return val

    for _ in range(3):
        opt.step(closure)
    with torch.no_grad():
        Ma, Mb = _unpack(ta, m), _unpack(tb, n)
        val = float(div.fn(C, Ma, Mb, ctx))
        if div.param == "P":
            Ka, Kb = spd_pow(Ma, -2.0), spd_pow(Mb, -2.0)
        else:
            Ka, Kb = Ma, Mb
        Ka, Kb = balance(Ka, Kb)
    return Ka.detach(), Kb.detach(), val


# ---------------------------------------------------------------- scale-free comparisons
def whitening_spread(C, Ka, Kb):
    """std of log λ(K⁻¹C): 0 iff K ∝ C (perfect full whitening up to scale)."""
    lam = _eig_KinvC(C, Ka, Kb)
    return float(torch.log(lam).std(unbiased=False))


def precond_condition(C, Ka, Kb):
    """κ(P^{1/2} C^{1/2} P^{1/2}) with P = K^{-1/2}: the condition number governing
    preconditioned descent on a quadratic whose gradient covariance is C = H²."""
    Pa, Pb = spd_pow(Ka, -0.5), spd_pow(Kb, -0.5)
    P = kron(Pb, Pa)
    Ph = spd_pow(P, 0.5)
    lam = torch.linalg.eigvalsh(sym(Ph @ spd_pow(C, 0.5) @ Ph))
    return float(lam.max() / lam.min())


def kron_distance(K1, K2):
    """scale-free AIRM distance between two Kronecker models: std of log λ(K1⁻¹K2)."""
    (a1, b1), (a2, b2) = K1, K2
    la = torch.linalg.eigvals(torch.linalg.solve(a1, a2)).real.log()
    lb = torch.linalg.eigvals(torch.linalg.solve(b1, b2)).real.log()
    lam = (lb[:, None] + la[None, :]).reshape(-1)
    return float(lam.std(unbiased=False))


def rel_frob_P(K1, K2):
    """the audit's metric: relative Frobenius distance between the preconditioners P = K^{-1/2},
    after the best scalar alignment."""
    P1 = kron(spd_pow(K1[1], -0.5), spd_pow(K1[0], -0.5))
    P2 = kron(spd_pow(K2[1], -0.5), spd_pow(K2[0], -0.5))
    c = (P1 * P2).sum() / (P2 * P2).sum()
    return float(torch.linalg.norm(P1 - c * P2) / torch.linalg.norm(P1))
