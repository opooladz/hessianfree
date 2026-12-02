#!/usr/bin/env python3
"""Numerical identities for the post "Symmetry-Compatible Optimizers Are a
PSGD Family Choice" (Lau & Su, arXiv:2605.18106).

Every check is a finite double-precision identity or counterexample on
stated inputs.  The checks are tagged SC1-SC13 in the post.  Tolerances are
printed with each line; a check that cannot fail is not a check, so the
suite includes measured O(1) gaps where the post claims a *difference*.

Conventions.  vec stacks columns (order="F"), so vec(A X B) = (Bᵀ ⊗ A) vec(X)
and, for symmetric B, = (B ⊗ A) vec(X).  Matrices are v×d "embedding-shaped"
(tall) unless stated.  polar(X) = U Vᵀ on the rank.  "Point-mass criterion"
means Li's whitening criterion with the expectation dropped:
    c(P; x) = xᵀ P x + tr(P⁻¹),   x = vec(D),
and the price of an operator direction P is its scale-optimised value
    price(P) = 2 sqrt( tr(P Σ) tr(P⁻¹) ),   Σ = x xᵀ,
which coincides with the corner value when P is a criterion corner.

Run:  python verify_symmetry_psgd_identities.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(2026)

RESULTS: list[tuple[str, bool]] = []

# Bookkeeping identities: true by construction or by exact algebra (positive-definiteness of a
# product of positive factors, a scalar that cancels, a quantity compared with its own definition,
# a dimension count).  They document conventions but cannot fail in exact arithmetic, so they are
# tagged [id] and counted separately from the falsifiable checks.
BOOKKEEPING = {"SC1a'", "SC1b'", "SC1d'", "SC1g'", "SC1h'", "SC1f", "SC2a", "SC2b", "SC2d",
               "SC3a", "SC3b", "SC3d", "SC5e", "SC7g", "SC7h", "SC13a", "SC13b"}


def _tag(name: str) -> str:
    return "[id] " if name.split()[0] in BOOKKEEPING else ""


def check(name: str, err: float, tol: float = 1e-12) -> None:
    ok = bool(np.isfinite(err)) and err < tol
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL':4s}  {_tag(name)}{name:78s} err={err:.3e} (tol {tol:.0e})")


def note(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL':4s}  {_tag(name)}{name:78s} {detail}")


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


# ------------------------------------------------------------------ algebra
def vec(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).reshape(-1, order="F")


def sym_inv_sqrt(m: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """(M + eps I)^{-1/2} for symmetric PSD M."""
    w, q = np.linalg.eigh((m + m.T) / 2 + eps * np.eye(m.shape[0]))
    w = np.maximum(w, 1e-300)
    return (q * w ** -0.5) @ q.T


def sym_inv_sqrt_rel(m: np.ndarray, rel: float = 1e-12) -> np.ndarray:
    """M^{-1/2} with eigenvalues floored at rel · λ_max: a pseudo-inverse root for
    Gram matrices at the edge of double-precision resolution (live momentum
    buffers reach condition numbers of 1e14–1e15, where a rounding eigenvalue
    of either sign would otherwise be inverted)."""
    w, q = np.linalg.eigh((m + m.T) / 2)
    w = np.maximum(w, rel * max(float(w.max()), 1e-300))
    return (q * w ** -0.5) @ q.T


def sym_power(m: np.ndarray, p: float) -> np.ndarray:
    w, q = np.linalg.eigh((m + m.T) / 2)
    w = np.maximum(w, 1e-300)
    return (q * w ** p) @ q.T


def polar(x: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def rownorms(d: np.ndarray) -> np.ndarray:
    return np.linalg.norm(d, axis=1)


def eta_smooth(t: np.ndarray, eps: float) -> np.ndarray:
    """The paper's smoothed row-scaling rule eta(t) = 1/(t + eps)."""
    return 1.0 / (t + eps)


def rownorm_map(d: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Paper eq. (4): U_row(D) = Diag(eta(||D_i||)) D."""
    return eta_smooth(rownorms(d), eps)[:, None] * d


def rightspec_map(d: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Paper eq. (3) with Phi(X) = (X + eps I)^{-1/2}: D (DᵀD + eps I)^{-1/2}."""
    return d @ sym_inv_sqrt(d.T @ d, eps)


def leftspec_map(d: np.ndarray, eps: float = 0.0) -> np.ndarray:
    return sym_inv_sqrt(d @ d.T, eps) @ d


def hyb_rs_rn(d: np.ndarray, eps_row: float = 1e-8, eps: float = 0.0) -> np.ndarray:
    """right-spectral / row-norm order (Alg. 2, lines 9-14)."""
    return rownorm_map(rightspec_map(d, eps), eps_row)


def hyb_rn_rs(d: np.ndarray, eps_row: float = 1e-8, eps: float = 0.0) -> np.ndarray:
    """row-norm / right-spectral order (Alg. 2, lines 16-21)."""
    return rightspec_map(rownorm_map(d, eps_row), eps)


def centering(e: int) -> np.ndarray:
    return np.eye(e) - np.ones((e, e)) / e


def horiz_basis(e: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Orthonormal basis S (e × (e-1)) of 1_e^⊥."""
    pi = centering(e)
    if rng is None:
        q, _ = np.linalg.qr(pi[:, : e - 1])
    else:
        q, _ = np.linalg.qr(pi @ rng.standard_normal((e, e - 1)))
    return q


def router_left(d: np.ndarray, eps: float = 0.0, basis: np.ndarray | None = None) -> np.ndarray:
    """Centered left-spectral router update Psi(D_c D_cᵀ) D_c with
    Psi = (X + eps Π⊥)^{-1/2} on 1^⊥ (paper §3.5)."""
    e = d.shape[0]
    s = horiz_basis(e) if basis is None else basis
    dc = centering(e) @ d
    psi = s @ sym_inv_sqrt(s.T @ dc @ dc.T @ s, eps) @ s.T
    return psi @ dc


def router_rownorm(d: np.ndarray, eps_row: float = 1e-8) -> np.ndarray:
    """Projected centered row-norm router update Π⊥ Diag(eta(||D_c,i||)) D_c."""
    e = d.shape[0]
    pi = centering(e)
    return pi @ rownorm_map(pi @ d, eps_row)


def perm_matrix(rng: np.random.Generator, n: int, signed: bool = False) -> np.ndarray:
    p = np.eye(n)[rng.permutation(n)]
    if signed:
        p = p * rng.choice([-1.0, 1.0], size=(n, 1))
    return p


def random_orth(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def random_spd(rng: np.random.Generator, n: int, cond: float) -> np.ndarray:
    q = random_orth(rng, n)
    w = np.geomspace(1.0, cond, n)
    return (q * w) @ q.T


def crit(p: np.ndarray, x: np.ndarray) -> float:
    """Point-mass whitening criterion xᵀ P x + tr(P⁻¹)."""
    return float(x @ p @ x + np.trace(np.linalg.inv(p)))


def price(p: np.ndarray, x: np.ndarray) -> float:
    """Scale-optimised criterion value of the operator direction P."""
    return float(2.0 * math.sqrt((x @ p @ x) * np.trace(np.linalg.inv(p))))


def proj_precond(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Constrained-PSGD closed form P_C = P − P C (Cᵀ P C)⁻¹ Cᵀ P (LoRA post)."""
    m = c.T @ p @ c
    return p - p @ c @ np.linalg.solve(m, c.T @ p)


def leverage_cv(u: np.ndarray) -> float:
    lev = np.sum(u * u, axis=1)
    return float(np.std(lev) / max(np.mean(lev), 1e-300))


def stiefel_residual(u: np.ndarray) -> float:
    n = u.shape[1]
    return float(np.linalg.norm(u.T @ u - np.eye(n)) / math.sqrt(n))


def row_projection(x: np.ndarray) -> np.ndarray:
    """Aurora's ideal row projection onto rows of squared norm n/m."""
    m, n = x.shape
    return math.sqrt(n / m) * x / np.maximum(rownorms(x)[:, None], 1e-300)


def ideal_alternation(x: np.ndarray, k: int, order: str = "rn_rs") -> np.ndarray:
    """k exact alternating sweeps (Aurora App. F ideal map)."""
    u = x.copy()
    for _ in range(k):
        if order == "rn_rs":
            u = polar(row_projection(u))
        else:
            u = row_projection(polar(u))
    return u


def aurora_accumulated(x: np.ndarray, k: int, beta: float = 0.5) -> np.ndarray:
    """The released Aurora recurrence with an exact polar oracle: the
    diagonal multiplier is accumulated and re-applied to the ORIGINAL x."""
    m, n = x.shape
    target = n / m
    dvec = 1.0 / np.maximum(rownorms(x), 1e-300)
    u = polar(dvec[:, None] * x)
    for _ in range(1, k):
        lev = np.sum(u * u, axis=1)
        dvec = dvec * (target / np.maximum(lev, 1e-300)) ** beta
        u = polar(dvec[:, None] * x)
    return u


def family_alternation(x: np.ndarray, k: int, start: str = "B") -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Block-coordinate descent of the point-mass criterion
        c(A,B) = tr(A X B Xᵀ) + tr(A⁻¹) tr(B⁻¹)
    over the diag ⊗ dense family (A positive diagonal, B dense SPD).
    Exact factor minimisers:  a_i = sqrt(tr B⁻¹ / (X B Xᵀ)_ii),
                              B   = sqrt(tr A⁻¹) (Xᵀ A X)^{-1/2}."""
    m, n = x.shape
    a = np.ones(m)
    b = np.eye(n)
    vals = []

    def value(a_, b_):
        return float(np.trace((a_[:, None] * x) @ b_ @ x.T) + np.sum(1 / a_) * np.trace(np.linalg.inv(b_)))

    for _ in range(k):
        if start == "B":
            a = np.sqrt(np.trace(np.linalg.inv(b)) / np.maximum(np.sum((x @ b) * x, axis=1), 1e-300))
            b = math.sqrt(np.sum(1 / a)) * sym_inv_sqrt_rel(x.T @ (a[:, None] * x))
        else:
            b = math.sqrt(np.sum(1 / a)) * sym_inv_sqrt_rel(x.T @ (a[:, None] * x))
            a = np.sqrt(np.trace(np.linalg.inv(b)) / np.maximum(np.sum((x @ b) * x, axis=1), 1e-300))
        vals.append(value(a, b))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(vals))):
        raise FloatingPointError("family_alternation: non-finite iterate")
    return a, b, vals


def family_values(x: np.ndarray, k: int = 400, rows: int | None = None) -> dict[str, float]:
    """Criterion optimal values of the four Kronecker families on a frozen
    v × d block whose s × d SUPPORT (the rows carrying signal) is x; `rows` = v
    (default: v = s).  F1 = right dense one-sided (RightPolarGradM),
    F2 = row diagonal one-sided (RowNormM), F3 = diag ⊗ dense (the hybrid
    family; its argmin is a joint corner, obtained here by block-coordinate
    descent of the criterion), F4 = dense ⊗ dense (the two-sided dense floor;
    an infimum on rectangular x, RMNP post §8).
    All four are priced on the SAME v × d block.  F2, F3, F4 contain a row
    factor, which sends an idle row to infinite scale at zero cost, so their
    values on the support equal their values on the full block; F1 has no row
    factor, its tr(P⁻¹) = v tr(B⁻¹) charges every row, and its value is
    2 √v ‖x‖_* on the full block (2 √s ‖x‖_* would be the price of a different
    operator, the right-dense corner of the s × d sub-block alone)."""
    s, d = x.shape
    v = s if rows is None else int(rows)
    if v < s:
        raise ValueError("rows must be at least the number of support rows")
    sig = np.linalg.svd(x, compute_uv=False)
    f1 = 2 * math.sqrt(v) * sig.sum()
    f2 = 2 * math.sqrt(d) * rownorms(x).sum()
    _, _, vb = family_alternation(x, k, "B")
    _, _, va = family_alternation(x, k, "A")
    f3 = min(vb[-1], va[-1])
    f4 = 2 * (np.sum(sig ** (2 / 3))) ** 1.5
    if not all(np.isfinite(f) for f in (f1, f2, f3, f4)):
        raise FloatingPointError("family_values: non-finite price")
    return {"F1_right_dense": f1, "F2_row_diag": f2, "F3_diag_dense": f3,
            "F4_dense_dense": f4, "F3_from_B": vb[-1], "F3_from_A": va[-1],
            "F3_trace_B": vb, "F3_trace_A": va}


def zipf_embedding_gradient(rng: np.random.Generator, v: int, d: int, batch: int,
                            zipf: float = 1.1, cond: float = 50.0) -> np.ndarray:
    """A synthetic embedding/LM-head gradient: X = Sᵀ H with S the one-hot
    token matrix of a Zipf-distributed batch and H anisotropic hidden
    errors.  Rank ≤ min(batch, d); rows of absent tokens are zero."""
    ranks = np.arange(1, v + 1)
    pmf = ranks ** (-zipf)
    pmf /= pmf.sum()
    tokens = rng.choice(v, size=batch, p=pmf)
    h = rng.standard_normal((batch, d)) @ sym_power(random_spd(rng, d, cond), 0.5)
    x = np.zeros((v, d))
    np.add.at(x, tokens, h)
    return x


# ------------------------------------------------------------ psgd.py hooks
def load_psgd():
    import torch  # noqa: F401
    sys.path.insert(0, HERE)
    import psgd as li_psgd
    return li_psgd


def psgd_fit(d: np.ndarray, max_skew: float = 1.0, max_size: float = float("inf"),
             steps: int = 6000, seed: int = 0, trace: bool = False):
    """Run Li's shipped Kron whitening flow (QEQ chart, probe integrated out,
    no damping) on a FROZEN matrix and return the preconditioned matrix
    Pg = P vec(D) unstacked, plus the factor dimensionalities."""
    import torch
    li = load_psgd()
    torch.manual_seed(seed)
    dt = torch.from_numpy(np.ascontiguousarray(d))
    ql, exprs = li.init_kron(dt, Scale=1.0, max_size=max_size, max_skew=max_skew, dQ="QEQ")
    dims = ["diag" if q.dim() == 1 else "dense" for q in ql[0]]
    hist = []
    for step in range(steps):
        lr = 0.5 if step < steps // 2 else 0.05
        li.update_precond_kron_whiten_qeq(ql, exprs, dt, lr=lr, damping=0.0)
        if trace and (step % 10 == 0 or step == steps - 1):
            pg = li.precond_grad_kron(ql, exprs, dt).numpy()
            hist.append((step, pg))
    pg = li.precond_grad_kron(ql, exprs, dt).numpy()
    return pg, dims, ql, hist


def whiteness_residuals(pg: np.ndarray) -> tuple[float, float]:
    """The QEQ fixed-point conditions of Li's flow for a v×d matrix with a
    diagonal v-factor and dense d-factor: rows of Pg at sqrt(d), PgᵀPg = v I."""
    v, d = pg.shape
    row = float(np.max(np.abs(np.sum(pg * pg, axis=1) - d)) / d)
    col = float(np.linalg.norm(pg.T @ pg / v - np.eye(d)) / math.sqrt(d))
    return row, col


# ================================================================== checks
def main() -> int:
    rng = RNG
    v, d = 40, 6
    # heterogeneous row scales make the row-norm maps nontrivial
    D = rng.standard_normal((v, d)) * np.exp(0.8 * rng.standard_normal((v, 1)))
    x = vec(D)
    eps_row = 1e-8
    eps = 1e-3 * np.trace(D.T @ D) / d

    print("=" * 100)
    print("SC1  every map in the paper is PSGD-form: vec(U(D)) = P vec(D), P = Pᵀ ≻ 0")
    print("=" * 100)
    A_rn = np.diag(eta_smooth(rownorms(D), eps_row))
    P_rn = np.kron(np.eye(d), A_rn)
    check("SC1a row-norm: vec(U_row D) = (I_d ⊗ Diag η) vec(D)", rel(P_rn @ x, vec(rownorm_map(D, eps_row))))
    note("SC1a' row-norm operator is symmetric with λ_min = min η > 0",
         np.allclose(P_rn, P_rn.T) and np.linalg.eigvalsh(P_rn).min() > 0,
         f"λ_min={np.linalg.eigvalsh(P_rn).min():.3e}")
    B_rs = sym_inv_sqrt(D.T @ D, eps)
    P_rs = np.kron(B_rs, np.eye(v))
    check("SC1b right-spectral: vec(D(DᵀD+εI)^{-1/2}) = (B ⊗ I_v) vec(D)", rel(P_rs @ x, vec(rightspec_map(D, eps))))
    note("SC1b' right-spectral operator SPD", np.linalg.eigvalsh(P_rs).min() > 0,
         f"λ_min={np.linalg.eigvalsh(P_rs).min():.3e}")
    Z = rightspec_map(D, eps)
    A_z = np.diag(eta_smooth(rownorms(Z), eps_row))
    P_h1 = np.kron(B_rs, A_z)
    check("SC1c hybrid RS/RN: vec(U) = (B(D) ⊗ A(Z)) vec(D)", rel(P_h1 @ x, vec(hyb_rs_rn(D, eps_row, eps))))
    Z2 = rownorm_map(D, eps_row)
    B_z2 = sym_inv_sqrt(Z2.T @ Z2, eps)
    P_h2 = np.kron(B_z2, A_rn)
    check("SC1d hybrid RN/RS: vec(U) = (B(Z) ⊗ A(D)) vec(D)", rel(P_h2 @ x, vec(hyb_rn_rs(D, eps_row, eps))))
    note("SC1d' both hybrid operators are SPD (Kronecker of SPD factors)",
         np.linalg.eigvalsh(P_h1).min() > 0 and np.linalg.eigvalsh(P_h2).min() > 0,
         f"λ_min={min(np.linalg.eigvalsh(P_h1).min(), np.linalg.eigvalsh(P_h2).min()):.3e}")
    check("SC1e (B⊗I)(I⊗A) = B⊗A = (I⊗A)(B⊗I): the two stages compose to one Kronecker operator",
          max(rel(np.kron(B_rs, np.eye(v)) @ np.kron(np.eye(d), A_z), P_h1),
              rel(np.kron(np.eye(d), A_z) @ np.kron(B_rs, np.eye(v)), P_h1)))
    nu = np.trace(D.T @ D @ B_rs)
    for alpha in (0.0, 0.5, 1.0):
        check(f"SC1f ν^α scaling (α={alpha}): still PSGD-form with P = ν^α (B ⊗ I)",
              rel((nu ** alpha) * P_rs @ x, vec((nu ** alpha) * rightspec_map(D, eps))))
    # router maps: PSGD-form on the horizontal quotient
    e, dr = 8, 12   # routers: experts e < hidden d, so the centered Gram has full rank e-1 on 1^perp
    R = rng.standard_normal((e, dr)) * np.exp(0.5 * rng.standard_normal((e, 1)))
    S = horiz_basis(e)
    Rc = centering(e) @ R
    psi = S @ sym_inv_sqrt(S.T @ Rc @ Rc.T @ S, 0.0) @ S.T
    check("SC1g router left-spectral: vec(U) = (I ⊗ Ψ Π⊥) vec(D)", rel(np.kron(np.eye(dr), psi @ centering(e)) @ vec(R), vec(router_left(R))))
    note("SC1g' Ψ restricted to 1^⊥ is SPD (PSGD-form on the quotient)",
         np.linalg.eigvalsh(S.T @ psi @ S).min() > 0, f"λ_min={np.linalg.eigvalsh(S.T @ psi @ S).min():.3e}")
    A_r = np.diag(eta_smooth(rownorms(Rc), eps_row))
    P_rr = centering(e) @ A_r @ centering(e)
    check("SC1h router row-norm: vec(U) = (I ⊗ Π⊥ A Π⊥) vec(D)", rel(np.kron(np.eye(dr), P_rr) @ vec(R), vec(router_rownorm(R, eps_row))))
    note("SC1h' Π⊥ A Π⊥ restricted to 1^⊥ is SPD", np.linalg.eigvalsh(S.T @ P_rr @ S).min() > 0,
         f"λ_min={np.linalg.eigvalsh(S.T @ P_rr @ S).min():.3e}")

    print("=" * 100)
    print("SC2  the right-spectral update is the damped right one-sided whitening corner")
    print("=" * 100)
    # criterion over P = B ⊗ I_v at a point mass: c(B) = tr(B DᵀD) + v tr(B⁻¹);
    # Li's damping (add ρ Ξ to the signal) makes the target Gram DᵀD + ρ² v I.
    rho2 = eps / v
    G_damp = D.T @ D + rho2 * v * np.eye(d)
    B_star = math.sqrt(v) * sym_inv_sqrt(G_damp)
    check("SC2a corner B* = √v (DᵀD + ρ²v I)^{-1/2} reproduces U_R(D) after the √v gauge",
          rel(D @ B_star / math.sqrt(v), rightspec_map(D, eps)))
    check("SC2b Riccati residual B*(DᵀD+εI)B* − v I = 0", np.linalg.norm(B_star @ G_damp @ B_star - v * np.eye(d)) / v)

    def c_right(b):
        return float(np.trace(b @ G_damp) + v * np.trace(np.linalg.inv(b)))

    base = c_right(B_star)
    incs = []
    for _ in range(300):
        E = rng.standard_normal((d, d))
        E = (E + E.T) / 2
        E *= 0.03 * np.linalg.norm(B_star, 2) / np.linalg.norm(E, 2)
        Bp = B_star + E
        if np.linalg.eigvalsh(Bp).min() <= 0:
            continue
        incs.append(c_right(Bp) - base)
    note("SC2c 300 SPD perturbations of B* all increase the actual criterion (FD, not the derivative at its root)",
         len(incs) > 250 and min(incs) > 0, f"min increase={min(incs):.3e} over {len(incs)} feasible perturbations")
    # damping law comparison: Li's constant ridge vs the paper's eps is the same object
    note("SC2d the paper's ε is Li's damping variance ρ² = ε / v (one scalar, same map)",
         abs(rho2 * v - eps) < 1e-15, f"ε={eps:.3e}, ρ²v={rho2 * v:.3e}")

    print("=" * 100)
    print("SC3  row-norm rules are diagonal one-sided corners (RMNP post) with a stated damping law")
    print("=" * 100)
    t = rownorms(D)
    a_rmnp = math.sqrt(d) / t
    check("SC3a η = 1/t: RowNormM is RMNP's operator = Diag(a*) D / √d with a* = √d/‖D_i‖",
          rel(rownorm_map(D, 0.0), (a_rmnp[:, None] * D) / math.sqrt(d)))
    lam_i = 2 * eps_row * t + eps_row ** 2
    a_smooth = np.sqrt(d / (t ** 2 + lam_i))
    check("SC3b η = 1/(t+ε) re-parametrised as the diagonal corner of a row-ridged criterion, λ_i = 2εt_i + ε² (any positive rule admits such a λ)",
          rel(rownorm_map(D, eps_row), (a_smooth[:, None] * D) / math.sqrt(d)))

    def c_diag(a, lam):
        return float(np.sum(a * (t ** 2 + lam) + d / a))

    base = c_diag(a_smooth, lam_i)
    inc = min(c_diag(a_smooth * np.exp(0.05 * rng.standard_normal(v)), lam_i) for _ in range(300)) - base
    note("SC3c 300 positive-diagonal perturbations all increase the ridged criterion at a*", inc > 0, f"min increase={inc:.3e}")
    a_li = np.sqrt(d / (t ** 2 + (eps_row ** 2) * d))
    note("SC3d Li's constant-variance dither gives a different (constant) ridge ρ²d; both are positive diagonals, hence both PSGD-form",
         np.all(a_li > 0) and np.all(a_smooth > 0), f"rel gap between the two damping laws at ε=1e-8: {rel(a_li, a_smooth):.1e}")

    print("=" * 100)
    print("SC4  the hybrid is ONE sweep of the diag⊗dense Kronecker alternation; its limit is Aurora's balanced")
    print("     Stiefel frame, which is the fixed point of Li's shipped Kron whitening flow at his default dial")
    print("=" * 100)
    U1 = hyb_rn_rs(D, 0.0, 0.0)
    check("SC4a hybrid RN/RS (η=1/t, ε=0) = polar(row_projection(D)) = one Aurora sweep (ideal map, K=1)",
          rel(U1, ideal_alternation(D, 1, "rn_rs")))
    check("SC4b hybrid RS/RN (η=1/t, ε=0) = RN(polar(D)) = one sweep of the other order (up to the √(d/v) gauge)",
          rel(hyb_rs_rn(D, 0.0, 0.0), math.sqrt(v / d) * ideal_alternation(D, 1, "rs_rn")))
    gap_orders = rel(hyb_rn_rs(D, 0.0, 0.0), polar(hyb_rs_rn(D, 0.0, 0.0)))
    note("SC4c the two orders differ after one sweep (the paper's Remark F.3), measured", gap_orders > 0.02,
         f"relative gap {gap_orders:.3f}")
    cvs = {k: leverage_cv(ideal_alternation(D, k, "rn_rs")) for k in (1, 2, 12, 300)}
    note("SC4d iterating the sweep drives the leverage CV to zero while staying Stiefel (Aurora)",
         cvs[300] < 1e-8 and stiefel_residual(ideal_alternation(D, 300, "rn_rs")) < 1e-12,
         "CV after 1/2/12/300 sweeps: " + ", ".join(f"{cvs[k]:.2e}" for k in (1, 2, 12, 300)))
    U_acc = aurora_accumulated(D, 400)
    same_proj = rel(ideal_alternation(D, 300, "rn_rs") @ ideal_alternation(D, 300, "rn_rs").T, U_acc @ U_acc.T)
    check("SC4e the X_k alternation and the accumulated-D recurrence converge to the same projector", same_proj, 1e-8)
    # Two different alternations live on the diag⊗dense family.  The hybrid's dense factor (Zᵀ Z)^{-1/2} = (Dᵀ A² D)^{-1/2}
    # is the B-step of the factor-wise WHITENESS equations (Li's fixed point, Aurora's ideal map); block-coordinate descent
    # of the CRITERION c(A,B) = tr(A D B Dᵀ) + tr(A⁻¹) tr(B⁻¹) takes B ∝ (Dᵀ A D)^{-1/2} instead.  Same A, different B.
    A_rn = np.diag(1.0 / rownorms(D))
    B_white = sym_inv_sqrt(D.T @ A_rn @ A_rn @ D)
    B_crit = sym_inv_sqrt(D.T @ A_rn @ D)
    unit = lambda M: M / np.trace(M)  # noqa: E731
    gap_B = rel(unit(B_white), unit(B_crit))
    _, _, vals_c = family_alternation(D, 400, "B")
    p_white_sweep = price(np.kron(B_white, A_rn), vec(D))
    p_crit_sweep = price(np.kron(B_crit, A_rn), vec(D))
    note("SC4o the hybrid is a sweep of the whiteness alternation, not of the criterion's block descent: same A, different B",
         gap_B > 0.05 and p_crit_sweep <= p_white_sweep and vals_c[-1] <= p_crit_sweep + 1e-9,
         f"B directions differ by {gap_B:.3f}; prices: whiteness sweep {p_white_sweep:.1f}, criterion sweep {p_crit_sweep:.1f}, criterion argmin {vals_c[-1]:.1f}")
    try:
        import torch  # noqa: F401
        Pg, dims, ql, hist = psgd_fit(D, max_skew=1.0, steps=6000, trace=True)
        note("SC4f init_kron at Li's DEFAULT max_skew=1 assigns diag to the long side and dense to the short side of a 40×6 matrix",
             dims == ["diag", "dense"], f"factor structure: {dims}")
        rowres, colres = whiteness_residuals(Pg)
        check("SC4g Li's QEQ flow fixed point: rows of Pg at √d (max relative deviation)", rowres, 1e-6)
        check("SC4h Li's QEQ flow fixed point: PgᵀPg = v I_d (Stiefel columns after the √v gauge)", colres, 1e-6)
        U_psgd = Pg / math.sqrt(v)
        check("SC4i Pg/√v is EXACTLY the released-Aurora limit polar(D_∞ D) (unique balanced point of the diagonal orbit)",
              rel(U_psgd, U_acc), 1e-5)
        check("SC4j and shares the projector of the ideal X_k alternation", rel(U_psgd @ U_psgd.T, U_acc @ U_acc.T), 1e-5)
        U12 = ideal_alternation(D, 12, "rn_rs")
        note("SC4k the paper's one sweep sits at a finite distance from that fixed point (it is the first alternation step)",
             rel(U1, U_psgd) > 1e-3, f"‖U_1 − U_∞‖/‖U_∞‖ = {rel(U1, U_psgd):.3f}; projector gap after 12 sweeps "
             f"{rel(U12 @ U12.T, U_psgd @ U_psgd.T):.1e}")
        # the RMNP post's shapes
        li = load_psgd()
        shapes = {(384, 128): None, (128, 128): None, (512, 128): None, (128, 512): None}
        for shp in shapes:
            q0, _ = li.init_kron(torch.zeros(shp), 1.0, float("inf"), 1.0, "QEQ")
            shapes[shp] = ["diag" if q.dim() == 1 else "dense" for q in q0[0]]
        note("SC4l the RMNP post's KronWhiten runs (default max_skew=1) used diag⊗dense on every rectangular block, dense⊗dense only on 128×128",
             shapes[(384, 128)] == ["diag", "dense"] and shapes[(512, 128)] == ["diag", "dense"]
             and shapes[(128, 512)] == ["dense", "diag"] and shapes[(128, 128)] == ["dense", "dense"],
             str(shapes))
        # infeasible heavy-subspace example (Aurora post): no fixed point
        A6 = np.zeros((6, 2))
        A6[0, 0] = 1.0
        A6[1:, 1] = 1.0
        Pg6, dims6, _, hist6 = psgd_fit(A6, max_skew=1.0, steps=6000, trace=True)
        res6 = [max(whiteness_residuals(pg)) for _, pg in hist6]
        r6 = whiteness_residuals(Pg6)
        note("SC4m on the full-rank heavy-subspace 6×2 counterexample the flow has no fixed point: whiteness residual stalls",
             max(r6) > 1e-2, f"row/col residuals after 6000 steps: {r6[0]:.3f}/{r6[1]:.3f}; min over trajectory {min(res6):.3f}")
        # ...but the point-mass CRITERION does have a finite minimiser on the diag⊗dense family there: with
        # s = Σ_{i≥2} a_i and r = √(a_1/s) its value is 2(r+1)√(1+25r²)/r, minimised at r = 25^{-1/3}.
        a6, b6, v6 = family_alternation(A6, 3000, "B")
        c6_star = 2 * (1 + 25 ** (1 / 3)) ** 1.5
        pg6c = (a6[:, None] * A6) @ b6
        r6c = whiteness_residuals(pg6c)
        note("SC4n ...while the point-mass criterion's minimiser on diag⊗dense exists there: block descent reaches 2(1+25^{1/3})^{3/2} with bounded factors",
             abs(v6[-1] - c6_star) / c6_star < 1e-8 and np.all(np.isfinite(a6)) and np.linalg.cond(b6) < 10 and max(r6c) > 0.1,
             f"value {v6[-1]:.6f} vs closed form {c6_star:.6f}; a = ({a6[0]:.3f}, {a6[1]:.3f}×5), cond(B) = {np.linalg.cond(b6):.2f}; "
             f"whiteness residuals AT the criterion argmin {r6c[0]:.2f}/{r6c[1]:.2f}: the two objects differ")
    except ImportError as exc:
        note("SC4f-m SKIPPED: torch/psgd import failed", False, str(exc))

    print("=" * 100)
    print("SC5  equivariance group = invariance group of the preconditioner family")
    print("=" * 100)
    Pv = perm_matrix(rng, v)
    Rd = random_orth(rng, d)
    T = np.kron(Rd, Pv)  # vec(P D Rᵀ) = (R ⊗ P) vec(D)
    check("SC5a the criterion is orthogonally invariant: c(T P Tᵀ; T x) = c(P; x) for T = R ⊗ P_perm",
          abs(crit(T @ P_h2 @ T.T, T @ x) - crit(P_h2, x)) / abs(crit(P_h2, x)))
    maps = {"row-norm": lambda m: rownorm_map(m, eps_row), "right-spectral": lambda m: rightspec_map(m, eps),
            "hybrid RS/RN": lambda m: hyb_rs_rn(m, eps_row, eps), "hybrid RN/RS": lambda m: hyb_rn_rs(m, eps_row, eps)}
    for name, f in maps.items():
        check(f"SC5b LPRO equivariance of {name}: U(P D Rᵀ) = P U(D) Rᵀ", rel(f(Pv @ D @ Rd.T), Pv @ f(D) @ Rd.T))
    Qv = random_orth(rng, v)
    gaps = {name: rel(f(Qv @ D), Qv @ f(D)) for name, f in maps.items()}
    note("SC5c a generic left rotation breaks the row-norm and hybrid maps (O(1) gaps) but not right-spectral (= polar, bi-orthogonal)",
         gaps["row-norm"] > 0.05 and gaps["hybrid RS/RN"] > 0.05 and gaps["hybrid RN/RS"] > 0.05 and gaps["right-spectral"] < 1e-10,
         ", ".join(f"{k}: {g:.2e}" for k, g in gaps.items()))
    Aperm = Pv @ A_rn @ Pv.T
    Arot = Qv @ A_rn @ Qv.T
    off = lambda M: np.linalg.norm(M - np.diag(np.diag(M))) / np.linalg.norm(M)  # noqa: E731
    note("SC5d the family {I⊗diag} is invariant under permutations (P A Pᵀ diagonal) but not under rotations",
         off(Aperm) < 1e-14 and off(Arot) > 0.1, f"off-diagonal mass: perm {off(Aperm):.1e}, rotation {off(Arot):.2f}")
    Sv = perm_matrix(rng, v, signed=True)
    Sd = perm_matrix(rng, d, signed=True)
    note("SC5e the diag⊗diag family (Adam-shaped) is invariant only under signed permutations on BOTH sides",
         off(Sv @ A_rn @ Sv.T) < 1e-14 and off(Sd @ np.diag(rng.random(d) + 0.5) @ Sd.T) < 1e-14
         and off(Rd @ np.diag(rng.random(d) + 0.5) @ Rd.T) > 0.1,
         "signed-perm conjugates stay diagonal; a rotation on the d side does not")
    try:
        import torch  # noqa: F401
        Pg_T, _, _, _ = psgd_fit(Pv @ D @ Rd.T, max_skew=1.0, steps=6000)
        check("SC5f Li's fitted diag⊗dense preconditioner is LPRO-equivariant (refit on P D Rᵀ vs transported fit)",
              rel(Pg_T, Pv @ Pg @ Rd.T), 1e-5)
        Pg_Q, _, _, _ = psgd_fit(Qv @ D, max_skew=1.0, steps=6000)
        note("SC5g and NOT left-rotation equivariant: refit on Q D vs Q·fit(D)", rel(Pg_Q, Qv @ Pg) > 0.05,
             f"relative gap {rel(Pg_Q, Qv @ Pg):.3f}")
    except ImportError as exc:
        note("SC5f-g SKIPPED: torch/psgd import failed", False, str(exc))
    # dense⊗dense corner (RMNP §8): bi-orthogonally equivariant
    def dense2_corner(m):
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        return (u * s ** (-1 / 3)) @ vt

    check("SC5h the dense⊗dense criterion corner U Σ^{-1/3} Vᵀ is bi-orthogonally equivariant (the family is O×O-invariant)",
          rel(dense2_corner(Qv @ D @ Rd.T), Qv @ dense2_corner(D) @ Rd.T))

    print("=" * 100)
    print("SC6  beyond orthogonal groups: the Newton corner is GL-equivariant, spectral maps are not")
    print("=" * 100)
    Pgl = np.eye(v) + 0.4 * rng.standard_normal((v, v))
    Qgl = np.eye(d) + 0.4 * rng.standard_normal((d, d))
    SigL = random_spd(rng, v, 20.0)
    SigR = random_spd(rng, d, 20.0)
    W = rng.standard_normal((v, d))
    G = SigL @ W @ SigR                                   # gradient of ½ tr(Wᵀ Σ_L W Σ_R)
    Gt = np.linalg.solve(Pgl.T, G) @ Qgl.T                # G' = P^{-ᵀ} G Qᵀ under W' = P W Q⁻¹
    SigLt = np.linalg.solve(Pgl.T, np.linalg.solve(Pgl.T, SigL.T).T)  # P^{-ᵀ} Σ_L P⁻¹
    SigRt = Qgl @ SigR @ Qgl.T
    newton = lambda g, sl, sr: -np.linalg.solve(sl, g) @ np.linalg.inv(sr)  # noqa: E731
    check("SC6a Newton/PSGD-Newton corner transports as a tangent vector under GL×GL: Δ' = P Δ Q⁻¹",
          rel(newton(Gt, SigLt, SigRt), Pgl @ newton(G, SigL, SigR) @ np.linalg.inv(Qgl)), 1e-10)
    gap_polar = rel(polar(Gt), Pgl @ polar(G) @ np.linalg.inv(Qgl))
    note("SC6b the polar (spectral) map fails the same transport by an O(1) gap — why the paper stops at orthogonal groups",
         gap_polar > 0.05, f"relative gap {gap_polar:.3f}")
    check("SC6c with orthogonal P, Q the polar map does transport (paper eq. (1))",
          rel(polar(Qv @ G @ Rd.T), Qv @ polar(G) @ Rd.T))
    Gsq = rng.standard_normal((d, d))
    Psq = np.eye(d) + 0.4 * rng.standard_normal((d, d))
    Qsq = np.eye(d) + 0.4 * rng.standard_normal((d, d))
    inv_t = lambda g: np.linalg.inv(g).T  # noqa: E731
    check("SC6d on SQUARE blocks a state-free spectral map CAN be GL-equivariant: ψ(σ) = 1/σ, i.e. G ↦ G^{-ᵀ}, transports as a tangent vector",
          rel(inv_t(np.linalg.solve(Psq.T, Gsq) @ Qsq.T), Psq @ inv_t(Gsq) @ np.linalg.inv(Qsq)), 1e-10)
    Ufull = np.linalg.svd(G, full_matrices=True)[0]
    Zperp = Ufull[:, d:]                                  # basis of col(G)^⊥, v > d
    Pfix = np.eye(v) + Zperp @ rng.standard_normal((v - d, v))
    note("SC6d′ on TALL blocks no nonzero state-free map is GL(v)-equivariant: P = I + ZK with Z ⊥ col(G) fixes G (P^{-ᵀ}G = G) but moves polar(G) by O(1)",
         rel(np.linalg.solve(Pfix.T, G), G) < 1e-12 and rel(polar(G), Pfix @ polar(G)) > 0.05,
         f"‖P^{{-ᵀ}}G − G‖/‖G‖ = {rel(np.linalg.solve(Pfix.T, G), G):.1e}, ‖P·polar(G) − polar(G)‖/‖polar(G)‖ = {rel(Pfix @ polar(G), polar(G)):.2f}")

    print("=" * 100)
    print("SC7  the LM-head / router quotient is constrained PSGD (LoRA post) in closed form")
    print("=" * 100)
    C = np.kron(np.eye(dr), np.ones((e, 1)))              # 1ᵀ U = 0  ⟺  (I ⊗ 1ᵀ) vec(U) = 0
    check("SC7a constrained-PSGD projector at P = I equals the centering: P_C = I ⊗ Π⊥",
          rel(proj_precond(np.eye(e * dr), C), np.kron(np.eye(dr), centering(e))))
    S2 = horiz_basis(e, rng)
    check("SC7b the centered left-spectral map is basis-independent on the quotient (two bases of 1^⊥ agree)",
          rel(router_left(R, 0.0, S2), router_left(R, 0.0, S)))
    # The paper's router map is the whitening corner fitted on the REDUCED signal Sᵀ D_c and embedded.  Constrained
    # PSGD (LoRA post) instead keeps an AMBIENT fit and projects the step, P_C = S(SᵀP⁻¹S)⁻¹Sᵀ.  The two agree when
    # the ambient corner is fitted on the CENTERED signal, because D_c D_cᵀ is then block-diagonal in (S, 1) and the
    # Schur form reduces to the block; fitted on the uncentered signal they are different maps.
    Dc = centering(e) @ R
    Pamb_c = math.sqrt(dr) * sym_inv_sqrt(Dc @ Dc.T, 1e-12)   # ambient whitening corner of the centered signal (ε keeps it SPD on the vertical line)
    PC_c = proj_precond(Pamb_c, np.ones((e, 1)))
    check("SC7c constrained PSGD of the ambient corner fitted on the CENTERED signal is the paper's router map: P_C D/√d = Ψ(D_cD_cᵀ)D_c",
          rel(PC_c @ R / math.sqrt(dr), router_left(R)), 1e-8)
    Pamb_u = math.sqrt(dr) * sym_inv_sqrt(R @ R.T, 1e-12)     # the same corner fitted on the UNCENTERED signal
    gap_u = rel(proj_precond(Pamb_u, np.ones((e, 1))) @ R / math.sqrt(dr), router_left(R))
    note("SC7c′ fitted on the uncentered signal, the KKT-projected corner is a different map: centering belongs to the fit, not only to the step",
         gap_u > 0.01, f"relative gap {gap_u:.3f}")
    Pe = perm_matrix(rng, e)
    a = rng.standard_normal(dr)
    for name, f in {"left-spectral": lambda m: router_left(m), "row-norm": lambda m: router_rownorm(m, eps_row)}.items():
        check(f"SC7d router-compatibility of {name}: U(P D + 1aᵀ) = P U(D)", rel(f(Pe @ R + np.outer(np.ones(e), a)), Pe @ f(R)))
        check(f"SC7e horizontality of {name}: 1ᵀ U(D) = 0", np.linalg.norm(np.ones(e) @ f(R)) / np.linalg.norm(f(R)))
    A_c = np.diag(eta_smooth(rownorms(centering(e) @ R), eps_row))
    P_after = centering(e) @ A_c @ centering(e)           # the paper: project after the diagonal corner
    P_crit = proj_precond(A_c, np.ones((e, 1)))           # constrained PSGD: the corner on the quotient
    gap_q = rel(P_crit @ R, P_after @ R)
    note("SC7f 'project after' (paper) ≠ 'criterion on the quotient' (constrained PSGD) for the diagonal family: both horizontal, different steps",
         gap_q > 1e-3 and np.linalg.norm(np.ones(e) @ P_crit @ R) < 1e-12,
         f"relative gap {gap_q:.3f}; 1ᵀ(P_C D) = {np.linalg.norm(np.ones(e) @ P_crit @ R):.1e}")
    g = vec(R)
    Pfull = np.kron(np.eye(dr), A_c)
    delta = -proj_precond(Pfull, C) @ g
    lam = np.linalg.solve(C.T @ Pfull @ C, C.T @ Pfull @ g)
    check("SC7g KKT: g + P⁻¹δ = C λ for the constrained-PSGD step (exact solution of the quadratic trust-region problem on the quotient)",
          rel(g + np.linalg.solve(Pfull, delta), C @ lam))
    # rank boundary: e-1 > d makes D_c D_cᵀ singular on 1^⊥, so the undamped map has no finite SPD corner
    Rsmall = rng.standard_normal((e, 4))
    Ssm = horiz_basis(e)
    Rc_small = centering(e) @ Rsmall
    wmin = np.linalg.eigvalsh(Ssm.T @ Rc_small @ Rc_small.T @ Ssm).min()
    Ud = router_left(Rsmall, 1e-3 * np.trace(Rsmall.T @ Rsmall) / 4)
    hz = np.linalg.norm(np.ones(e) @ Ud) / np.linalg.norm(Ud)
    note("SC7h rank boundary: with e−1 > d the centered Gram is singular on 1^⊥; only the ε-damped map is a finite SPD corner (Muon post's rank qualification)",
         abs(wmin) < 1e-10 and hz < 1e-12, f"λ_min(SᵀD_cD_cᵀS) = {wmin:.1e} at e=8, d=4; damped map horizontal to {hz:.1e}")

    print("=" * 100)
    print("SC8  PolarGrad's nuclear-norm scale is the criterion's optimal value")
    print("=" * 100)
    nu0 = np.trace(D.T @ D @ sym_inv_sqrt(D.T @ D, 1e-14 * np.trace(D.T @ D) / d))
    nuc = np.linalg.svd(D, compute_uv=False).sum()
    check("SC8a ν = tr(C R) → ‖M‖_* as ε → 0", abs(nu0 - nuc) / nuc, 1e-6)
    B_star_0 = math.sqrt(v) * sym_inv_sqrt(D.T @ D)
    c_star = float(np.trace(B_star_0 @ (D.T @ D)) + v * np.trace(np.linalg.inv(B_star_0)))
    check("SC8b c*_{right one-sided} = 2√v ‖M‖_*, so ν = c*/(2√v): RightPolarGradM(α=1) = (c*/2v)·P*M", abs(c_star - 2 * math.sqrt(v) * nuc) / c_star)

    print("=" * 100)
    print("SC9  momentum: a linear buffer transports exactly (Prop. 3.1) and is the translation-state fit")
    print("=" * 100)
    beta = 0.95
    M = np.zeros((v, d))
    Mt = np.zeros((v, d))
    Mtrans = np.zeros((v, d))
    errs = []
    for _ in range(40):
        Gk = rng.standard_normal((v, d))
        M = beta * M + (1 - beta) * Gk
        Mt = beta * Mt + (1 - beta) * (Pv @ Gk @ Rd.T)
        Mtrans = Mtrans - (1 - beta) * (Mtrans - Gk)       # gradient step on ½‖m − g‖² with lr (1−β)
        errs.append(max(rel(Mt, Pv @ M @ Rd.T), rel(Mtrans, M)))
    check("SC9a EMA of transported gradients = transported EMA; EMA = translation-state squared-tracking step", max(errs), 1e-13)

    print("=" * 100)
    print("SC10 Appendix F's row-norm bounds are the PSGD-form eigenvalue bounds")
    print("=" * 100)
    eta_vals = eta_smooth(rownorms(D), eps_row)
    lo, hi = eta_vals.min(), eta_vals.max()
    ok = True
    for _ in range(50):
        Gr = rng.standard_normal((v, d))
        PG = eta_vals[:, None] * Gr
        ok &= (np.sum(Gr * PG) >= lo * np.sum(Gr * Gr) - 1e-12) and (np.sum(PG * PG) <= hi ** 2 * np.sum(Gr * Gr) + 1e-12)
    note("SC10a ⟨G,PG⟩ ≥ λ_min(P)‖G‖², ‖PG‖² ≤ λ_max(P)²‖G‖² with λ_min = min η, λ_max = max η (Lemma F.18 = SPD-preconditioner descent lemma)",
         ok and abs(np.linalg.eigvalsh(P_rn).min() - lo) < 1e-12 and abs(np.linalg.eigvalsh(P_rn).max() - hi) < 1e-12,
         f"λ_min={lo:.3e}, λ_max={hi:.3e}")

    print("=" * 100)
    print("SC11 the price of the family choice on a synthetic Zipf embedding gradient")
    print("=" * 100)
    X = zipf_embedding_gradient(rng, v=400, d=24, batch=256, zipf=1.1, cond=50.0)
    Xs = X[rownorms(X) > 0]
    fv = family_values(Xs, k=400, rows=X.shape[0])
    note("SC11a F4 (dense⊗dense) ≤ F3 (diag⊗dense argmin) ≤ min(F1 right-dense, F2 row-diag): nested families price monotonically (all on the 400×24 block)",
         fv["F4_dense_dense"] <= fv["F3_diag_dense"] + 1e-9 and fv["F3_diag_dense"] <= min(fv["F1_right_dense"], fv["F2_row_diag"]) + 1e-9,
         f"support rows {Xs.shape[0]} of {X.shape[0]}: F1 {fv['F1_right_dense']:.1f}, F2 {fv['F2_row_diag']:.1f}, F3 {fv['F3_diag_dense']:.1f}, F4 {fv['F4_dense_dense']:.1f}")
    note("SC11b the alternation decreases the criterion monotonically from either one-sided start and both starts agree",
         np.all(np.diff(fv["F3_trace_B"]) <= 1e-9) and np.all(np.diff(fv["F3_trace_A"]) <= 1e-9)
         and abs(fv["F3_from_A"] - fv["F3_from_B"]) / fv["F3_from_B"] < 1e-8,
         f"from B: {fv['F3_from_B']:.4f}, from A: {fv['F3_from_A']:.4f}")
    xs = vec(Xs)
    s_, d_ = Xs.shape
    # one-sweep hybrid operator priced as a direction inside the same family
    A1 = np.diag(1.0 / rownorms(Xs))
    B1 = sym_inv_sqrt(Xs.T @ A1 @ A1 @ Xs)
    p_h1 = price(np.kron(B1, A1), xs)
    p_rn = price(np.kron(np.eye(d_), A1), xs)
    # the right-dense corner priced on the FULL 400×24 block: tr(PΣ) = tr(B XᵀX) (idle rows add nothing), tr(P⁻¹) = v tr(B⁻¹)
    Brs = sym_inv_sqrt(Xs.T @ Xs)
    p_rs = 2.0 * math.sqrt(float(np.trace(Brs @ Xs.T @ Xs)) * X.shape[0] * float(np.trace(np.linalg.inv(Brs))))
    p_rs_support = price(np.kron(Brs, np.eye(s_)), xs)   # the same direction priced on the support sub-block alone
    note("SC11c one-sweep hybrid is a member of the diag⊗dense family, so its price is ≥ the family argmin (theorem)",
         p_h1 >= fv["F3_diag_dense"] - 1e-9,
         f"price(hybrid sweep) {p_h1:.1f} ≥ argmin {fv['F3_diag_dense']:.1f}; measured, not a theorem: "
         f"row-norm corner {p_rn:.1f}, right-spectral corner {p_rs:.1f} (sweep {'below' if p_h1 <= min(p_rn, p_rs) else 'NOT below'} both)")
    check("SC11d price(P) reproduces the corner values: right-dense corner on the full block, 2√v‖X‖_*", abs(p_rs - fv["F1_right_dense"]) / p_rs)
    note("SC11d″ the support-only price of the same direction is smaller by exactly √(s/v): pricing conventions must not be mixed",
         abs(p_rs_support / p_rs - math.sqrt(s_ / X.shape[0])) < 1e-10, f"ratio {p_rs_support / p_rs:.4f} = √({s_}/{X.shape[0]})")
    check("SC11d' price(P) reproduces the corner values: row-diag corner", abs(p_rn - fv["F2_row_diag"]) / p_rn)

    print("=" * 100)
    print("SC12 both hybrid orders converge to the same balanced point")
    print("=" * 100)
    Ua = ideal_alternation(D, 400, "rn_rs")
    Ub = polar(ideal_alternation(D, 400, "rs_rn"))
    check("SC12a projector agreement of the two orders after 400 sweeps", rel(Ua @ Ua.T, Ub @ Ub.T), 1e-8)

    print("=" * 100)
    print("SC13 Theorem 3.7's spectral operators: the PSGD power-criterion corners are U σ^p Vᵀ")
    print("=" * 100)
    u_, s_v, vt_ = np.linalg.svd(D, full_matrices=False)
    for k in (1, 2, 3):
        # one-sided left family I_d ⊗ P with criterion tr(P XXᵀ) + d tr(P^{-k}):  P ∝ (XXᵀ)^{-1/(k+1)} on the range
        Pk = u_ @ np.diag(s_v ** (-2 / (k + 1))) @ u_.T
        applied = Pk @ D
        target = (u_ * s_v ** ((k - 1) / (k + 1))) @ vt_
        check(f"SC13a one-sided k={k} power corner applies U Σ^({k}-1)/({k}+1) Vᵀ (k=1 polar, k→∞ SGD)", rel(applied, target))
        # falsifiable half: the scaled corner (dk)^{1/(k+1)} U σ^{-2/(k+1)} Uᵀ is stationary for tr(P XXᵀ) + d tr(P^{-k}) on range(X)
        scale_k = (d * k) ** (1 / (k + 1))
        P_inv_pow = u_ @ np.diag((scale_k * s_v ** (-2 / (k + 1))) ** (-(k + 1))) @ u_.T
        grad_k = D @ D.T - d * k * P_inv_pow
        check(f"SC13a′ k={k}: the scaled corner (dk)^{{1/(k+1)}} U σ^{{-2/(k+1)}} Uᵀ is stationary for tr(P XXᵀ) + d tr(P^{{-k}}) on range(X)",
              np.linalg.norm(u_.T @ grad_k @ u_) / np.linalg.norm(D @ D.T))
    check("SC13b every such corner is bi-orthogonally equivariant (a spectral operator in the paper's sense)",
          rel(polar(Qv @ D @ Rd.T), Qv @ polar(D) @ Rd.T))

    n_ok = sum(ok for _, ok in RESULTS)
    n_book = sum(1 for name, _ in RESULTS if name.split()[0] in BOOKKEEPING)
    print("=" * 100)
    print(f"PASSED {n_ok}/{len(RESULTS)}  ({len(RESULTS) - n_book} falsifiable checks + {n_book} bookkeeping identities tagged [id])")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
