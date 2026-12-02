#!/usr/bin/env python3
"""Checks for the post "Orthogonal Slowest Descent Is Point-Mass Whitening"
(a reply to Su Jianlin's kexue.fm/archives/11917, "Shampoo's limit is Muon?").

Tags SD1–SD9 are cited in the post.  Double precision, numpy only.  Random
seeds are fixed; every check either compares a closed form against a brute-force
or independent computation, or measures a quantity the prose quotes.

    SD1  the vector case: the slowest-descent rotation turns any preconditioner
         into the scalar 1/λmax(H) on the current gradient (SGD), and the term
         dropped from Λ_T is first order in the rotation angle
    SD2  Λ_T is not invariant under per-step alignment: it grows linearly in T
         for a constant H, for every choice in the fibre (a fibre-independent
         lower bound (λmax−λ₂)sin²φ_t), on i.i.d. and on slowly varying streams
    SD3  the tuned bound R√(Λ_T S_T)/T of Su's rotated certificate exceeds the
         unrotated one after a stream-dependent crossing and plateaus; the
         rotated trajectory's own scalar certificate is lower than both; the
         λmax-form bound is minimised over constant preconditioners by a scalar
         while the trace form (11882) is minimised by Σ^{1/2} with T
    SD4  a constant rotation (where Λ_T is exactly invariant) selects the
         eigenbasis of the accumulated second moment, the basis of the bound's
         own minimiser Σ^{1/2}; Su's second term is Li's data term along the
         stream; the Kronecker version selects the SOAP/Shampoo statistic's basis
    SD5  the Q = I matrix case: Su's closed form, the spectrum λ↑(P)·σ↓(G),
         the 2×2 condition-number law max(κ_G/κ_P, κ_P/κ_G), and when the
         rotated update is a multiple of the polar factor
    SD6  the coupled (X, Y) case: the alternation converges to Φ = U D Vᵀ with
         D diagonal; for wide spectra the optimum is the AM–GM point D ∝ Σ⁻¹
         (Φ ∝ G(GᵀG)⁻¹, Su's permutation structure fails), for narrow spectra
         D is near I
    SD7  a Kronecker quadratic: Newton converges in one step, the rotated
         Newton step does not, and Λ_T along its trajectory grows linearly
    SD8  Li's criteria pin the eigenbasis: rotating P alone raises the
         whitening and the Newton criterion; only joint transport is a symmetry
    SD9  memory versus point mass: instantaneous Shampoo is the polar factor,
         the accumulated Kronecker whitener is not; Su's 11882 minimiser is
         Li's whitening corner

Run:  python3.13 verify_slowest_descent_identities.py
"""
from __future__ import annotations

import sys

import numpy as np

RESULTS: list[tuple[str, bool]] = []
BOOKKEEPING = {"SD1f", "SD2b", "SD2e", "SD3d", "SD4a", "SD4b", "SD4d", "SD4e", "SD5e'", "SD7d", "SD8c", "SD9a", "SD9c"}


def _tag(name: str) -> str:
    key = name.split()[0]
    return "[id] " if key in BOOKKEEPING else "     "


def check(name: str, err: float, tol: float = 1e-12) -> None:
    ok = bool(np.isfinite(err)) and err < tol
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL':4s}  {_tag(name)}{name:88s} err={err:.3e} (tol {tol:.0e})")


def note(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL':4s}  {_tag(name)}{name:88s} {detail}")


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


# ------------------------------------------------------------------ algebra
def random_orth(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def spd_with_spectrum(rng: np.random.Generator, lam: np.ndarray) -> np.ndarray:
    v = random_orth(rng, len(lam))
    return (v * lam) @ v.T


def sym_power(m: np.ndarray, p: float) -> np.ndarray:
    w, q = np.linalg.eigh((m + m.T) / 2)
    return (q * w ** p) @ q.T


def polar(x: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def lam_max(s: np.ndarray) -> float:
    return float(np.linalg.eigvalsh((s + s.T) / 2)[-1])


def lambda_T(Hs: list[np.ndarray]) -> float:
    """Su's Λ_T = λmax(H_1) + Σ_{t≥2} [λmax(H_t − H_{t−1})]_+ (kexue.fm/archives/11885)."""
    out = lam_max(Hs[0])
    for a, b in zip(Hs[1:], Hs[:-1]):
        out += max(lam_max(a - b), 0.0)
    return out


def lambda_T_increments(Hs: list[np.ndarray]) -> np.ndarray:
    return np.array([max(lam_max(a - b), 0.0) for a, b in zip(Hs[1:], Hs[:-1])])


def rotation_taking(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The rotation in span{u, v} taking unit u to unit v (identity on the complement)."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    c = float(np.clip(u @ v, -1.0, 1.0))
    if c > 1 - 1e-15:
        return np.eye(len(u))
    if c < -1 + 1e-15:  # u = -v: reflect through any plane containing u
        return np.eye(len(u)) - 2 * np.outer(u, u)   # a reflection; never reached on the streams below
    w = v - c * u
    w /= np.linalg.norm(w)
    s = np.sqrt(1 - c * c)
    # rotation matrix in the (u, w) plane by angle θ with cos θ = c, sin θ = s
    return np.eye(len(u)) + (c - 1) * (np.outer(u, u) + np.outer(w, w)) + s * (np.outer(w, u) - np.outer(u, w))


def aligned_sequence(gs: np.ndarray, H: np.ndarray, closest: bool = True) -> list[np.ndarray]:
    """Per-step slowest-descent rotations for a constant H: O_t g_t ∝ v_max.
    closest=True picks, within the fibre {O : O g_t ∝ ±v_max}, the plane rotation
    of smallest angle from O_{t−1} (to +v_max or −v_max, whichever is nearer);
    closest=False rotates g_t itself to v_max at every step (the canonical choice)."""
    _, V = np.linalg.eigh(H)
    vmax = V[:, -1]
    Hs, O = [], np.eye(H.shape[0])
    for t, g in enumerate(gs):
        if closest and t > 0:
            u = O @ g
            target = vmax if u @ vmax >= 0 else -vmax
            O = rotation_taking(u, target) @ O
        else:
            O = rotation_taking(g, vmax)
        Hs.append(O.T @ H @ O)
    return Hs


def ar1_stream(rng: np.random.Generator, T: int, n: int, rho: float) -> np.ndarray:
    gs = np.zeros((T, n))
    gs[0] = rng.standard_normal(n)
    for t in range(1, T):
        gs[t] = rho * gs[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    return gs


def tuned_bound(Hs: list[np.ndarray], gs: np.ndarray, R: float = 1.0) -> np.ndarray:
    """min over η_0 of the average-iterate bound with η_t = η_0/√T, for each horizon T:
    B*(T) = R√(Λ_T S_T)/T, S_T = Σ_t g_tᵀ H_t⁻¹ g_t."""
    S = np.cumsum([float(g @ np.linalg.solve(Ht, g)) for g, Ht in zip(gs, Hs)])
    L = np.cumsum(np.r_[lam_max(Hs[0]), lambda_T_increments(Hs)])
    return R * np.sqrt(L * S) / np.arange(1, len(gs) + 1)


def coupled_optimum(P: np.ndarray, G: np.ndarray, Q: np.ndarray, rng: np.random.Generator, restarts: int = 20, sweeps: int = 200):
    """Su's alternating conditions from Y = I and from random Y starts; returns the best
    (objective, Φ, X, Y) and the list of all final objectives."""
    m = Q.shape[0]
    best, finals = None, []
    for r in range(restarts):
        Y = np.eye(m) if r == 0 else random_orth(rng, m)
        X = None
        for _ in range(sweeps):
            X = align_rotation(P, G @ (Y.T @ Q @ Y) @ G.T)
            Y = align_rotation(Q, G.T @ (X.T @ P @ X) @ G)
        Phi = X.T @ P @ X @ G @ Y.T @ Q @ Y
        f = float(np.trace(G.T @ Phi))
        finals.append(f)
        if best is None or f < best[0]:
            best = (f, Phi, X, Y)
    return best, np.array(finals)


def amgm_bound(P: np.ndarray, G: np.ndarray, Q: np.ndarray) -> float:
    """m·(det(Σ²)·Π(m smallest eigenvalues of P)·det Q)^{1/m}: a lower bound on
    tr(GᵀXᵀPXG·YᵀQY) attained iff D ∝ Σ⁻¹ (Cauchy interlacing plus AM–GM)."""
    m = Q.shape[0]
    s = np.linalg.svd(G, compute_uv=False)
    pmin = np.sort(np.linalg.eigvalsh(P))[:m]
    return m * float((np.prod(s ** 2) * np.prod(pmin) * np.prod(np.linalg.eigvalsh(Q))) ** (1.0 / m))


def brockett_gd(A: np.ndarray, B: np.ndarray, rng: np.random.Generator, starts: int = 6, iters: int = 6000) -> tuple[float, np.ndarray]:
    """min_O tr(Oᵀ A O B) over the orthogonal group by Riemannian gradient descent
    with a polar retraction, best of several random starts."""
    n = A.shape[0]
    best, best_O = np.inf, None
    alpha = 0.5 / (np.linalg.norm(A, 2) * np.linalg.norm(B, 2))
    for _ in range(starts):
        O = random_orth(rng, n)
        for _ in range(iters):
            G = 2 * A @ O @ B
            R = G - O @ G.T @ O          # Riemannian gradient on O(n)
            O = polar(O - alpha * R)
        f = float(np.trace(O.T @ A @ O @ B))
        if f < best:
            best, best_O = f, O
    return best, best_O


def bracket(name: str, f_gd: float, f_closed: float, f_attained: float, tol_gd: float = 1e-4) -> None:
    """Brute force never goes below the closed form (the inequality) and converges
    toward it; the closed-form alignment attains it exactly."""
    below = (f_closed - f_gd) / abs(f_closed)
    note(name + " [descent from random starts never goes below the closed form and converges toward it]",
         below < 1e-9 and (f_gd - f_closed) / abs(f_closed) < tol_gd, f"GD/closed − 1 = {(f_gd - f_closed) / abs(f_closed):.2e}")
    check(name + " [the closed-form alignment attains it]", abs(f_attained - f_closed) / abs(f_closed), 1e-10)


def von_neumann_min(A: np.ndarray, B: np.ndarray) -> float:
    a = np.sort(np.linalg.eigvalsh(A))
    b = np.sort(np.linalg.eigvalsh(B))[::-1]
    return float(a @ b)


def align_rotation(P: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Su's stationary point for fixed partner: X with Xᵀ P X = U_B Λ_P^↑ U_Bᵀ,
    U_B the eigenvectors of B with eigenvalues in descending order."""
    lp, vp = np.linalg.eigh(P)                # ascending
    lb, ub = np.linalg.eigh(B)
    ub = ub[:, ::-1]                          # descending
    # Xᵀ P X = ub diag(lp ascending) ubᵀ  with P = vp diag(lp asc) vpᵀ  ⇒  X = vp ubᵀ
    return vp @ ub.T


def slowest_descent_update(P: np.ndarray, G: np.ndarray, Q: np.ndarray, sweeps: int = 60):
    """Alternating von Neumann for min_{X,Y} tr(Gᵀ Xᵀ P X G Yᵀ Q Y); returns Φ, X, Y, objective trace."""
    m = Q.shape[0]
    Y = np.eye(m)
    hist = []
    X = None
    for _ in range(sweeps):
        Qy = Y.T @ Q @ Y
        X = align_rotation(P, G @ Qy @ G.T)
        Px = X.T @ P @ X
        Y = align_rotation(Q, G.T @ Px @ G)
        hist.append(float(np.trace(G.T @ Px @ G @ Y.T @ Q @ Y)))
    Phi = X.T @ P @ X @ G @ Y.T @ Q @ Y
    return Phi, X, Y, np.array(hist)


def kron_whiten_fixed_point(Gs: list[np.ndarray], iters: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Mode-whitening fixed point of Li's Kronecker whitening criterion on the
    accumulated stream: A ∝ (Σ_t G_t B G_tᵀ)^{-1/2}, B ∝ (Σ_t G_tᵀ A G_t)^{-1/2},
    normalised so that ‖A G_t B‖ balance (scale gauge fixed by tr)."""
    n, m = Gs[0].shape
    A, B = np.eye(n), np.eye(m)
    for _ in range(iters):
        L = sum(g @ B @ g.T for g in Gs) / (m * len(Gs))
        A = sym_power(L, -0.5)
        R = sum(g.T @ A @ g for g in Gs) / (n * len(Gs))
        B = sym_power(R, -0.5)
        s = np.sqrt(np.trace(A) / np.trace(B))
        A, B = A / s, B * s
    return A, B


def main() -> int:
    rng = np.random.default_rng(11917)

    # ==================================================================== SD1
    print("=" * 110)
    print("SD1  vector case: the slowest-descent rotation deletes the preconditioner, not just its eigenvectors")
    print("=" * 110)
    n = 8
    lam = np.logspace(0, 2, n)                       # eigenvalues of H, condition number 100
    H = spd_with_spectrum(rng, lam)
    Hinv = np.linalg.inv(H)
    g = rng.standard_normal(n)
    w, V = np.linalg.eigh(H)
    vmax = V[:, -1]
    O_star = rotation_taking(g, vmax)                # O_star g ∝ v_max
    check("SD1a O* is orthogonal and maps g onto the top eigenvector of H", max(rel(O_star.T @ O_star, np.eye(n)), abs(abs((O_star @ g) @ vmax) / np.linalg.norm(g) - 1)))
    f_star = float(g @ O_star.T @ Hinv @ O_star @ g)
    check("SD1b the minimum value is ‖g‖²/λmax(H) (Rayleigh)", abs(f_star - g @ g / lam[-1]) / (g @ g / lam[-1]))
    worst = min(float(g @ O.T @ Hinv @ O @ g) for O in (random_orth(rng, n) for _ in range(2000)))
    note("SD1c 2000 random rotations never go below it", worst >= f_star * (1 - 1e-12), f"min over samples / optimum = {worst / f_star:.4f}")
    f_gd, O_gd = brockett_gd(Hinv, np.outer(g, g), rng, starts=4)
    bracket("SD1d Riemannian descent on O(n) agrees", f_gd, g @ g / lam[-1], f_star)
    step = O_star.T @ Hinv @ O_star @ g
    check("SD1e at the optimum the rotated preconditioner acts on g as the scalar 1/λmax(H): the step is SGD", rel(step, g / lam[-1]))
    cos = float(step @ g / np.linalg.norm(step) / np.linalg.norm(g))
    check("SD1f the slowest-descent direction is the gradient direction (cosine 1)", abs(cos - 1))
    # the dropped term is first order in the rotation angle
    angles = np.array([1e-3, 1e-2, 1e-1, 0.5, 1.0, np.pi / 2])
    vmin = V[:, 0]
    incs = []
    for th in angles:
        Rth = np.eye(n) + (np.cos(th) - 1) * (np.outer(vmax, vmax) + np.outer(vmin, vmin)) + np.sin(th) * (np.outer(vmin, vmax) - np.outer(vmax, vmin))
        incs.append(max(lam_max(H - Rth.T @ H @ Rth), 0.0))
    incs = np.array(incs)
    check("SD1g Λ_T increment for a rotation by θ in the (top, bottom) eigenplane is (λmax−λmin)|sin θ| exactly", float(np.max(np.abs(incs - (lam[-1] - lam[0]) * np.abs(np.sin(angles))) / incs)), 1e-10)
    note("SD1h the increment is first order in θ (ratio increment/θ ≈ λmax−λmin at θ = 10⁻³), not second order", abs(incs[0] / angles[0] / (lam[-1] - lam[0]) - 1) < 1e-5, f"increment/θ = {incs[0] / angles[0]:.6f}, λmax−λmin = {lam[-1] - lam[0]:.6f}")
    # generic plane (i, j)
    i, j = 2, 5
    th = 0.3
    vi, vj = V[:, i], V[:, j]
    R = np.eye(n) + (np.cos(th) - 1) * (np.outer(vi, vi) + np.outer(vj, vj)) + np.sin(th) * (np.outer(vj, vi) - np.outer(vi, vj))
    check("SD1i in a generic eigenplane (i, j) the increment is (λ_j−λ_i)|sin θ|", abs(max(lam_max(H - R.T @ H @ R), 0) - (lam[j] - lam[i]) * abs(np.sin(th))) / ((lam[j] - lam[i]) * abs(np.sin(th))), 1e-10)

    # ==================================================================== SD2
    print("=" * 110)
    print("SD2  Λ_T under per-step alignment grows linearly in T for a constant H")
    print("=" * 110)
    T = 400
    gs_iid = np.random.default_rng(4).standard_normal((T, n))     # same stream as the figure script
    Hs_fixed = [H] * T
    Hs_can = aligned_sequence(gs_iid, H, closest=False)
    Hs_clo = aligned_sequence(gs_iid, H, closest=True)
    L_fixed = lambda_T(Hs_fixed)
    L_can, L_clo = lambda_T(Hs_can), lambda_T(Hs_clo)
    check("SD2a for a constant H the unrotated Λ_T is λmax(H): nothing accumulates", abs(L_fixed - lam[-1]) / lam[-1])
    note("SD2b every rotated step is aligned with g_t (the objective is at its Rayleigh minimum at every t)",
         max(abs(float(g @ np.linalg.inv(Ht) @ g) - g @ g / lam[-1]) / (g @ g / lam[-1]) for g, Ht in zip(gs_iid, Hs_clo)) < 1e-10)
    inc_can, inc_clo = lambda_T_increments(Hs_can), lambda_T_increments(Hs_clo)
    slope_can = np.polyfit(np.arange(1, T + 1), np.cumsum(np.r_[lam[-1], inc_can]), 1)[0]
    slope_clo = np.polyfit(np.arange(1, T + 1), np.cumsum(np.r_[lam[-1], inc_clo]), 1)[0]
    note("SD2c i.i.d. gradient directions: Λ_T grows linearly, canonical fibre choice", slope_can > 0.6 * (lam[-1] - lam[0]),
         f"slope {slope_can:.3f} per step, λmax−λmin = {lam[-1] - lam[0]:.1f}, Λ_T/λmax = {L_can / lam[-1]:.1f} at T={T}")
    note("SD2d i.i.d. gradient directions: Λ_T grows linearly even with the closest choice in the fibre (smallest plane rotation, to ±v_max)", slope_clo > 0.6 * (lam[-1] - lam[0]),
         f"slope {slope_clo:.3f} per step, Λ_T/λmax = {L_clo / lam[-1]:.1f} at T={T}")
    note("SD2e every increment is strictly positive (a traceless nonzero symmetric matrix has a positive eigenvalue)", bool(np.all(inc_clo > 1e-9)),
         f"min increment {inc_clo.min():.3e}")
    # slowly varying streams: AR(1) in direction, same generator as the figure script
    rng_ar = np.random.default_rng(5)
    gs_ar = ar1_stream(rng_ar, T, n, 0.99)
    gs_ar3 = ar1_stream(rng_ar, T, n, 0.999)
    Hs_ar = aligned_sequence(gs_ar, H, closest=True)
    Hs_ar3 = aligned_sequence(gs_ar3, H, closest=True)
    inc_ar, inc_ar3 = lambda_T_increments(Hs_ar), lambda_T_increments(Hs_ar3)
    slope_ar = np.polyfit(np.arange(1, T + 1), np.cumsum(np.r_[lam[-1], inc_ar]), 1)[0]
    slope_ar3 = np.polyfit(np.arange(1, T + 1), np.cumsum(np.r_[lam[-1], inc_ar3]), 1)[0]
    note("SD2f slowly varying streams (AR(1), ρ = 0.99 and 0.999) shrink the slope in proportion to the per-step angle, and Λ_T still grows linearly",
         0 < slope_ar3 < slope_ar < slope_clo and slope_ar > 0.08 * (lam[-1] - lam[0]),
         f"slopes: i.i.d. {slope_clo:.2f}, ρ=0.99 {slope_ar:.2f}, ρ=0.999 {slope_ar3:.2f} per step (gap {lam[-1] - lam[0]:.0f}); Λ_T/λmax at T={T}: {L_clo / lam[-1]:.0f}, {lambda_T(Hs_ar) / lam[-1]:.1f}, {lambda_T(Hs_ar3) / lam[-1]:.1f}")
    note("SD2g the per-step increment is (in expectation, i.i.d. case) a fixed fraction of λmax−λmin: the approximation error is O(1), not o(1)",
         inc_clo.mean() > 0.6 * (lam[-1] - lam[0]), f"mean increment {inc_clo.mean():.3f} = {inc_clo.mean() / (lam[-1] - lam[0]):.2f}·(λmax−λmin)")
    # fibre-independent lower bound: ĝ_tᵀ(M_t − M_{t−1})ĝ_t = λmax − ĝ_tᵀM_{t−1}ĝ_t ≥ (λmax − λ₂) sin²φ_t
    lam2 = np.sort(np.linalg.eigvalsh(H))[-2]
    gh = gs_iid / np.linalg.norm(gs_iid, axis=1, keepdims=True)
    sin2 = 1 - np.sum(gh[1:] * gh[:-1], axis=1) ** 2
    bound = (lam[-1] - lam2) * sin2
    _, V = np.linalg.eigh(H)
    Vc, vmax = V[:, :-1], V[:, -1]
    Os_rand, O = [], np.eye(n)
    for t, g in enumerate(gs_iid):
        O = rotation_taking(O @ g, vmax) @ O if t > 0 else rotation_taking(g, vmax)
        Sfix = np.outer(vmax, vmax) + Vc @ random_orth(rng, n - 1) @ Vc.T   # a random element of the stabiliser of v_max
        Os_rand.append(Sfix @ O)
    inc_rand = lambda_T_increments([o.T @ H @ o for o in Os_rand])
    note("SD2h fibre-independent lower bound: for ANY O_t with O_t g_t ∝ v_max, the increment is ≥ (λmax−λ₂) sin²φ_t (φ_t = angle between consecutive gradient directions); random elements of the fibre give the same slope",
         bool(np.all(inc_clo >= bound - 1e-9)) and bool(np.all(inc_can >= bound - 1e-9)) and bool(np.all(inc_rand >= bound - 1e-9)) and abs(inc_rand.mean() / inc_clo.mean() - 1) < 0.1,
         f"min(increment − bound) = {min((inc_clo - bound).min(), (inc_can - bound).min(), (inc_rand - bound).min()):.2f}; mean increments: closest {inc_clo.mean():.1f}, canonical {inc_can.mean():.1f}, random fibre {inc_rand.mean():.1f}; mean bound {bound.mean():.1f} = (λmax−λ₂)·E[sin²φ] with E[sin²φ] = {sin2.mean():.3f} ≈ 1−1/n")

    # a time-varying certificate: AdaGrad's H_t = (εI + Σ_{s≤t} g_s g_sᵀ)^{1/2}, whose own Λ_T is sublinear
    Hs_ada, acc = [], 1e-2 * np.eye(n)
    for g in gs_iid:
        acc = acc + np.outer(g, g)
        Hs_ada.append(sym_power(acc, 0.5))
    Hs_ada_rot, O = [], np.eye(n)
    for t, (g, Ht) in enumerate(zip(gs_iid, Hs_ada)):
        _, Vt_ = np.linalg.eigh(Ht)
        vt = Vt_[:, -1]
        u = O @ g
        O = rotation_taking(u, vt if u @ vt >= 0 else -vt) @ O if t > 0 else rotation_taking(g, vt)
        Hs_ada_rot.append(O.T @ Ht @ O)
    L_ada = np.cumsum(np.r_[lam_max(Hs_ada[0]), lambda_T_increments(Hs_ada)])
    L_ada_rot = np.cumsum(np.r_[lam_max(Hs_ada_rot[0]), lambda_T_increments(Hs_ada_rot)])
    half = T // 2
    growth_unrot = L_ada[-1] / L_ada[half - 1]
    growth_rot = L_ada_rot[-1] / L_ada_rot[half - 1]
    note("SD2i a time-varying certificate (AdaGrad's H_t, whose own Λ_T grows like √T) rotated per step still accumulates linearly: doubling T multiplies its Λ_T by ≈ 2 while the unrotated one grows by ≈ √2",
         growth_rot > 1.8 and growth_unrot < 1.6 and L_ada_rot[-1] / L_ada[-1] > 5,
         f"Λ_T(400)/Λ_T(200): unrotated {growth_unrot:.2f}, rotated {growth_rot:.2f}; Λ_400 rotated / unrotated = {L_ada_rot[-1] / L_ada[-1]:.1f}")

    # ==================================================================== SD3
    print("=" * 110)
    print("SD3  the tuned bound R√(Λ_T S_T)/T: Su's rotated certificate against the unrotated one, the scalar certificate, and the λmax versus trace forms")
    print("=" * 110)

    # brute check of the tuned form against direct minimisation over η_0 at one horizon
    T0 = 50
    Hs0, gs0 = Hs_clo[:T0], gs_iid[:T0]
    S0 = sum(float(g @ np.linalg.solve(Ht, g)) for g, Ht in zip(gs0, Hs0))
    L0 = lambda_T(Hs0)
    etas = np.logspace(-4, 5, 90001)
    direct = np.min(L0 / (2 * np.sqrt(T0) * etas) + etas * S0 / (2 * T0 * np.sqrt(T0)))
    check("SD3a the tuned bound R√(Λ_T S_T)/T equals the direct minimum over η_0 of the two-term bound", abs(direct - np.sqrt(L0 * S0) / T0) / direct, 1e-6)
    b_fixed = tuned_bound(Hs_fixed, gs_iid)
    b_clo = tuned_bound(Hs_clo, gs_iid)
    b_can = tuned_bound(Hs_can, gs_iid)
    ratio = b_clo / b_fixed
    first_worse = int(np.argmax(ratio > 1)) + 1 if np.any(ratio > 1) else None
    note("SD3b the rotated bound beats the unrotated one only for a few early steps, then loses for every T", first_worse is not None and bool(np.all(ratio[first_worse + 5:] > 1)),
         f"first T with ratio>1: {first_worse}; ratio at T=100: {ratio[99]:.2f}, at T={T}: {ratio[-1]:.2f}")
    note("SD3c with Λ_T linear in T the rotated bound plateaus at a positive constant (no convergence guarantee) while the unrotated one decays like 1/√T",
         b_clo[-1] > 0.8 * b_clo[T // 4 - 1] and abs(b_fixed[-1] / b_fixed[T // 4 - 1] - 0.5) < 0.1,
         f"rotated B*(T/4)={b_clo[T // 4 - 1]:.3f} → B*(T)={b_clo[-1]:.3f}; unrotated {b_fixed[T // 4 - 1]:.4f} → {b_fixed[-1]:.4f} (ratio {b_fixed[-1] / b_fixed[T // 4 - 1]:.3f})")
    note("SD3d the second term alone is indeed smaller after rotation (that is all Su's derivation minimises)",
         sum(float(g @ np.linalg.solve(Ht, g)) for g, Ht in zip(gs_iid, Hs_clo)) < sum(float(g @ np.linalg.solve(H, g)) for g in gs_iid),
         f"S_T rotated / unrotated = {sum(float(g @ np.linalg.solve(Ht, g)) for g, Ht in zip(gs_iid, Hs_clo)) / sum(float(g @ np.linalg.solve(H, g)) for g in gs_iid):.3f}")
    note("SD3e the freedom in the fibre does not rescue the bound: the canonical and the closest choices give the same plateau within 10%",
         abs(b_can[-1] / b_clo[-1] - 1) < 0.1 and slope_can > 0.6 * (lam[-1] - lam[0]), f"ratio canonical/closest at T={T}: {b_can[-1] / b_clo[-1]:.2f}")
    # slowly varying streams on an extended horizon: crossing times and plateaus
    T3 = 3000
    rng_ar = np.random.default_rng(5)
    cross = {}
    for rho in (0.99, 0.999):
        gs3 = ar1_stream(rng_ar, T3, n, rho)
        bf3 = tuned_bound([H] * T3, gs3)
        br3 = tuned_bound(aligned_sequence(gs3, H, closest=True), gs3)
        r3 = br3 / bf3
        first = int(np.argmax(r3 > 1)) + 1 if np.any(r3 > 1) else None
        after = bool(np.all(r3[first + 50:] > 1)) if first is not None else False
        cross[rho] = (first, after, float(r3[-1]), float(br3[-1] / br3[T3 // 4 - 1]), float(bf3[-1] / bf3[T3 // 4 - 1]))
    note("SD3f slowly varying streams cross later but cross: the rotated bound overtakes the unrotated one and stays above it, plateauing while the unrotated one keeps decaying like 1/√T",
         all(v[0] is not None and v[1] and v[3] > 0.8 and abs(v[4] - 0.5) < 0.1 for v in cross.values()),
         "; ".join(f"ρ={rho}: crossing at T={v[0]}, ratio at T=3000 {v[2]:.2f}, rotated B(3000)/B(750) {v[3]:.2f}, unrotated {v[4]:.2f}" for rho, v in cross.items()))
    # the certificate: the rotated vector-case trajectory is SGD, whose own certificate H_t = λmax I is lower than both
    steps_rot = np.array([np.linalg.solve(Ht, g) for g, Ht in zip(gs_iid, Hs_clo)])
    check("SD3g the rotated trajectory is SGD: (O_tᵀHO_t)⁻¹g_t = g_t/λmax(H) at every step", float(np.max(np.linalg.norm(steps_rot - gs_iid / lam[-1], axis=1) / np.linalg.norm(gs_iid / lam[-1], axis=1))), 1e-10)
    Sig_T = gs_iid.T @ gs_iid
    b_scalar = np.sqrt(np.trace(Sig_T)) / T                              # certificate H_t = λmax I: Λ_T = λmax, S_T = tr(Σ_T)/λmax
    b_sgd_seq = tuned_bound([lam[-1] * np.eye(n)] * T, gs_iid)
    check("SD3g' the scalar certificate's tuned bound is R√(tr Σ_T)/T", abs(b_sgd_seq[-1] - b_scalar) / b_scalar, 1e-12)
    note("SD3g'' the same rotated iterates, certified by H_t = λmax I, have a LOWER bound than the unrotated preconditioner: the bound is a property of the certificate, not of the iterates",
         b_scalar < b_fixed[-1] < b_clo[-1], f"scalar certificate {b_scalar:.3f} < unrotated {b_fixed[-1]:.3f} < Su's rotated certificate {b_clo[-1]:.3f} at T={T}")
    vals = []
    for _ in range(2000):
        Hr = spd_with_spectrum(rng, np.exp(rng.uniform(-2, 2, n)))
        vals.append(lam_max(Hr) * np.trace(np.linalg.inv(Hr) @ Sig_T))
    note("SD3h the λmax-form bound with a tuned constant step is minimised over ALL constant preconditioners by a scalar: λmax(H)·tr(H⁻¹Σ_T) ≥ tr(Σ_T), equality at H ∝ I (2000 random H never go below)",
         min(vals) >= np.trace(Sig_T) * (1 - 1e-12), f"min over random H / tr(Σ_T) = {min(vals) / np.trace(Sig_T):.3f}; at H = I exactly 1")
    Hs_half = sym_power(Sig_T, 0.5)
    tf_star = np.trace(Hs_half) * np.trace(np.linalg.inv(Hs_half) @ Sig_T)
    tf_rand = min(np.trace(Hr) * np.trace(np.linalg.inv(Hr) @ Sig_T) for Hr in (spd_with_spectrum(rng, np.exp(rng.uniform(-2, 2, n))) for _ in range(2000)))
    check("SD3h' the trace form of 11882, tr(H)·tr(H⁻¹Σ_T), equals (tr Σ_T^{1/2})² at H = Σ_T^{1/2}", abs(tf_star - np.trace(Hs_half) ** 2) / tf_star, 1e-10)
    note("SD3h'' and no random H goes below it: the eigenbasis content of the bound lives in the trace form (AdaGrad, Li's corner), not in the λmax form", tf_rand >= tf_star * (1 - 1e-12) and np.sqrt(np.trace(Sig_T)) < np.trace(Hs_half),
         f"min random / optimum = {tf_rand / tf_star:.3f}; λmax-form optimum √tr Σ_T = {np.sqrt(np.trace(Sig_T)):.1f} < trace-form optimum tr Σ_T^{{1/2}} = {np.trace(Hs_half):.1f}")

    # the scalar optimum holds for any step-size schedule: with η_t fixed, the two terms are R²λmax(H)/(2Ση_t) and
    # tr(H⁻¹Σ^{(η)})/(2Ση_t) with Σ^{(η)} = Σ_t η_t² g_t g_tᵀ, and the scale of H is the only free tuning
    eta_sched = 1.0 / np.sqrt(np.arange(1, T + 1))
    Sig_eta = (gs_iid * eta_sched[:, None] ** 2).T @ gs_iid
    vals_s = [lam_max(Hr) * np.trace(np.linalg.inv(Hr) @ Sig_eta) for Hr in (spd_with_spectrum(rng, np.exp(rng.uniform(-2, 2, n))) for _ in range(1000))]
    note("SD3i with a decaying schedule η_t ∝ 1/√t the same holds for the η-weighted second moment: λmax(H)·tr(H⁻¹Σ^{(η)}) ≥ tr(Σ^{(η)}), so the scalar wins for any schedule, not only a constant step",
         min(vals_s) >= np.trace(Sig_eta) * (1 - 1e-12), f"min over 1000 random H / tr(Σ^{{(η)}}) = {min(vals_s) / np.trace(Sig_eta):.3f}")

    # ==================================================================== SD4
    print("=" * 110)
    print("SD4  a constant rotation (where Λ_T is invariant) selects the eigenbasis of the accumulated second moment")
    print("=" * 110)
    Sig = gs_iid.T @ gs_iid                      # accumulated second moment Σ_T
    P_t = Hinv
    check("SD4a Su's second-term summand ‖g_t‖²_{H_t⁻¹} is Li's point-mass data term tr(P_t g_t g_tᵀ) with P_t = H_t⁻¹",
          max(abs(float(g @ P_t @ g) - np.trace(P_t @ np.outer(g, g))) for g in gs_iid[:20]))
    rng = np.random.default_rng(44)          # SD4's own generator (instances pinned independently of the sections above)
    Hs_var = [H + 0.3 * t / T * spd_with_spectrum(rng, np.linspace(1, 3, n)) for t in range(T)]
    Oc = random_orth(rng, n)
    check("SD4b with O_t ≡ O constant, Λ_T is exactly invariant for any H_t sequence", abs(lambda_T([Oc.T @ Ht @ Oc for Ht in Hs_var]) - lambda_T(Hs_var)) / lambda_T(Hs_var))
    f_vn = von_neumann_min(Hinv, Sig)
    f_gd, O_gd = brockett_gd(Hinv, Sig, rng, starts=4)
    O_cf = align_rotation(Hinv, Sig)
    bracket("SD4c the constant-rotation optimum of Σ_t ‖g_t‖²_{OᵀH⁻¹O} = tr(OᵀH⁻¹O Σ_T) is the von Neumann pairing", f_gd, f_vn, float(np.trace(O_cf.T @ Hinv @ O_cf @ Sig)))
    Hrot = O_cf.T @ H @ O_cf
    comm = np.linalg.norm(Hrot @ Sig - Sig @ Hrot) / (np.linalg.norm(Hrot) * np.linalg.norm(Sig))
    check("SD4c' at that optimum the rotated H commutes with Σ_T: it shares Σ_T's eigenbasis", comm, 1e-6)
    # ordering: largest eigenvalue of H on the top eigenvector of Σ_T
    ws, Us = np.linalg.eigh(Sig)
    top = Us[:, -1]
    check("SD4c'' and the ordering is large-with-large: Σ_T's top eigenvector carries λmax(H)", abs(float(top @ Hrot @ top) - lam[-1]) / lam[-1], 1e-6)
    Hstar = sym_power(Sig, 0.5)                  # kexue 11882's minimiser of tr(H) + tr(Σ H⁻¹)
    check("SD4d the bound's own minimiser H* = Σ_T^{1/2} (11882) has that same eigenbasis and ordering", np.linalg.norm(Hstar @ Sig - Sig @ Hstar) / np.linalg.norm(Hstar) / np.linalg.norm(Sig))
    note("SD4e the per-step version replaces Σ_T by the single sample g_t g_tᵀ: its 'basis' is rank one and changes every step",
         np.linalg.matrix_rank(np.outer(gs_iid[0], gs_iid[0])) == 1 and abs(float(gs_iid[0] @ gs_iid[1])) / np.linalg.norm(gs_iid[0]) / np.linalg.norm(gs_iid[1]) < 0.9)
    # Kronecker: for fixed Y, the optimal X aligns Xᵀ P X with the accumulated left statistic
    nK, mK, TK = 6, 4, 30
    Gs = [rng.standard_normal((nK, mK)) @ np.diag(np.linspace(1, 3, mK)) for _ in range(TK)]
    PK = spd_with_spectrum(rng, np.logspace(0, 1.5, nK))
    QK = spd_with_spectrum(rng, np.logspace(0, 1.0, mK))
    Y = random_orth(rng, mK)
    Bstat = sum(G @ Y.T @ QK @ Y @ G.T for G in Gs)
    f_vnK = von_neumann_min(PK, Bstat)
    f_gdK, X_gd = brockett_gd(PK, Bstat, rng, starts=4)
    X_cfK = align_rotation(PK, Bstat)
    bracket("SD4f Kronecker, constant (X, Y): for fixed Y the optimal X is the von Neumann pairing with B = Σ_t G_t YᵀQY G_tᵀ", f_gdK, f_vnK, float(np.trace(X_cfK.T @ PK @ X_cfK @ Bstat)))
    PX = X_cfK.T @ PK @ X_cfK
    check("SD4f' and the rotated left preconditioner commutes with that accumulated left Gram (SOAP's/Shampoo's statistic)", np.linalg.norm(PX @ Bstat - Bstat @ PX) / np.linalg.norm(PX) / np.linalg.norm(Bstat), 1e-6)
    lb_, ub_ = np.linalg.eigh(Bstat)
    ub_ = ub_[:, ::-1]
    check("SD4g the closed-form alignment X = V_P J U_Bᵀ satisfies Su's stationary condition Xᵀ P X = U_B Λ_P^↑ U_Bᵀ", rel(PX, (ub_ * np.sort(np.linalg.eigvalsh(PK))) @ ub_.T), 1e-10)

    # ==================================================================== SD5
    print("=" * 110)
    print("SD5  the Q = I matrix case: Su's closed form, the spectrum of the rotated update, the 2×2 condition law")
    print("=" * 110)
    rng = np.random.default_rng(55)          # SD5/SD6's own generator
    nM, mM = 6, 5
    G = rng.standard_normal((nM, mM)) @ np.diag(np.logspace(0, 1, mM))
    P5 = spd_with_spectrum(rng, np.logspace(0, 2, nM))
    GGt = G @ G.T
    f_su = von_neumann_min(P5, GGt)
    f_gd5, X5 = brockett_gd(P5, GGt, rng, starts=4)
    X5c = align_rotation(P5, GGt)
    bracket("SD5a Su's minimum Σ_i λ_i(GGᵀ) λ_{n+1−i}(P) is the optimum over X", f_gd5, f_su, float(np.trace(X5c.T @ P5 @ X5c @ GGt)), tol_gd=3e-3)
    Phi5 = X5c.T @ P5 @ X5c @ G
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    lp = np.sort(np.linalg.eigvalsh(P5))
    D5 = U.T @ Phi5 @ Vt.T
    check("SD5b the rotated update is U (Λ_P^↑ Σ) Vᵀ in G's singular basis (off-diagonal part vanishes)", np.linalg.norm(D5 - np.diag(np.diag(D5))) / np.linalg.norm(D5), 1e-10)
    check("SD5c its singular values are λ_i^↑(P)·σ_i^↓(G), smallest eigenvalue of P on the largest singular value of G", rel(np.diag(D5), lp[:mM] * s), 1e-10)
    # 2×2 condition-number law
    errs, worse = [], 0
    for _ in range(200):
        kP = 10 ** rng.uniform(0, 4)
        kG = 10 ** rng.uniform(0, 2)
        P2 = spd_with_spectrum(rng, np.array([1.0, kP]))
        G2 = random_orth(rng, 2) @ np.diag([kG, 1.0]) @ random_orth(rng, 2)
        X2 = align_rotation(P2, G2 @ G2.T)
        Phi2 = X2.T @ P2 @ X2 @ G2
        sv = np.linalg.svd(Phi2, compute_uv=False)
        cond = sv[0] / sv[-1]
        errs.append(abs(cond - max(kG / kP, kP / kG)) / cond)
        worse += cond > kG * (1 + 1e-9)
    check("SD5d 2×2: cond(Φ) = max(κ_G/κ_P, κ_P/κ_G) on 200 random instances", max(errs), 1e-8)
    note("SD5e the 'balancing' claim fails whenever κ_P > κ_G²: the rotated update is worse conditioned than the raw gradient", worse > 0, f"{worse}/200 instances with cond(Φ) > cond(G)")
    # explicit instance quoted in the post
    P2 = spd_with_spectrum(rng, np.array([1.0, 1e4]))
    G2 = random_orth(rng, 2) @ np.diag([10.0, 1.0]) @ random_orth(rng, 2)
    X2 = align_rotation(P2, G2 @ G2.T)
    sv = np.linalg.svd(X2.T @ P2 @ X2 @ G2, compute_uv=False)
    check("SD5e' the quoted instance: κ_P = 10⁴, κ_G = 10 gives cond(Φ) = 10³", abs(sv[0] / sv[-1] - 1e3) / 1e3, 1e-8)
    # multiple of the polar factor iff P's spectrum is the polar corner's
    lam_pol = np.r_[1 / s[::-1], np.full(nM - mM, 1 / s[-1] * 1.0)]   # eigenvalues 1/σ (reversed order), padded
    Ppol = spd_with_spectrum(rng, np.sort(lam_pol))
    Xp = align_rotation(Ppol, GGt)
    Phip = Xp.T @ Ppol @ Xp @ G
    check("SD5f Φ ∝ UVᵀ exactly when P's spectrum on the range of G is the polar corner's (its m smallest eigenvalues ∝ 1/σ_i reversed); then Φ = polar(G)", rel(Phip, polar(G)), 1e-8)
    Pgen = spd_with_spectrum(rng, np.logspace(0, 1, nM))
    Xg = align_rotation(Pgen, GGt)
    note("SD5f' for a generic spectrum the rotated update is not a multiple of the polar factor", rel(Xg.T @ Pgen @ Xg @ G / np.linalg.norm(Xg.T @ Pgen @ Xg @ G) * np.linalg.norm(polar(G)), polar(G)) > 0.2,
         f"relative distance {rel(Xg.T @ Pgen @ Xg @ G / np.linalg.norm(Xg.T @ Pgen @ Xg @ G) * np.linalg.norm(polar(G)), polar(G)):.3f}")
    # n×n: conditioning of Φ versus G for spectra of increasing width
    kG6 = s[0] / s[-1]
    rows = []
    for kP in (1e1, 1e3, 1e5):
        Pk = spd_with_spectrum(rng, np.logspace(0, np.log10(kP), nM))
        Xk = align_rotation(Pk, GGt)
        svk = np.linalg.svd(Xk.T @ Pk @ Xk @ G, compute_uv=False)
        rows.append((kP, svk[0] / svk[-1]))
    note("SD5g n×n: cond(Φ)/cond(G) is below one only for a narrow P spectrum; a wide one makes the update worse conditioned than G",
         rows[0][1] < kG6 and rows[-1][1] > kG6, "; ".join(f"κ_P={kP:.0e}: cond(Φ)={c:.1f}" for kP, c in rows) + f" (cond(G)={kG6:.1f})")

    # ==================================================================== SD6
    print("=" * 110)
    print("SD6  the coupled (X, Y) case: Φ = U D Vᵀ with D diagonal; wide spectra give the AM–GM point D ∝ Σ⁻¹, narrow spectra D near I")
    print("=" * 110)
    Q6 = spd_with_spectrum(rng, np.logspace(0, 1.2, mM))
    Phi6, X6, Y6, hist = slowest_descent_update(P5, G, Q6, sweeps=1500)
    note("SD6a the alternation is monotone (each half-step is an exact block minimiser)", bool(np.all(np.diff(hist) <= 1e-10 * abs(hist[0]))), f"objective {hist[0]:.4f} → {hist[-1]:.4f}")
    D6 = U.T @ Phi6 @ Vt.T
    check("SD6b at the stationary point Φ = U D Vᵀ with D diagonal (Su's structural result confirmed)", np.linalg.norm(D6 - np.diag(np.diag(D6))) / np.linalg.norm(D6), 1e-7)
    check("SD6c GᵀΦ and ΦGᵀ are symmetric there", max(rel(G.T @ Phi6, (G.T @ Phi6).T), rel(Phi6 @ G.T, (Phi6 @ G.T).T)), 1e-7)
    (f_best, Phi_best, _, _), finals6 = coupled_optimum(P5, G, Q6, rng, restarts=20, sweeps=400)
    note("SD6d 20 random restarts of the alternation reach no lower objective than the Y = I start (the global optimum in practice)", abs(f_best - hist[-1]) / hist[-1] < 1e-8 and finals6.min() >= hist[-1] * (1 - 1e-8),
         f"best of 20 restarts / Y=I start = {f_best / hist[-1]:.10f}")
    d6 = np.abs(np.diag(D6))
    prod6 = d6 * s
    kG6 = s[0] / s[-1]
    ratio6 = hist[-1] / amgm_bound(P5, G, Q6)
    note("SD6d' the suite's instance read against the two regimes (D far from I; its distance from the AM–GM point is set by how wide the preconditioner spectra are relative to the gradient's, which SD6g maps)",
         d6.max() / d6.min() > 2 and ratio6 >= 1 - 1e-12,
         f"κ_P = 100, κ_Q ≈ 16, κ_G = {kG6:.1f}: cond(D) = {d6.max() / d6.min():.2f}, spread of D_iσ_i = {prod6.max() / prod6.min():.2f}, objective / AM–GM bound = {ratio6:.4f}")
    # a designated wide-spectrum instance: the AM–GM point exactly
    Gw = random_orth(rng, nM)[:, :mM] @ np.diag(np.logspace(0, 1, mM)) @ random_orth(rng, mM)
    Pw = spd_with_spectrum(rng, np.logspace(0, 3, nM))
    Qw = spd_with_spectrum(rng, np.logspace(0, 3, mM))
    (fw, Phiw, Xw, Yw), _ = coupled_optimum(Pw, Gw, Qw, rng, restarts=12, sweeps=400)
    Uw, sw, Vtw = np.linalg.svd(Gw, full_matrices=False)
    Dw = np.abs(np.diag(Uw.T @ Phiw @ Vtw.T))
    check("SD6e wide spectra (κ_P = κ_Q = 10³, κ_G = 10): D ∝ Σ⁻¹ exactly, D_i σ_i constant, so cond(D) = cond(Σ_G) and the update inverts the gradient's singular values (Su's 'best case', the opposite of I)", (Dw * sw).max() / (Dw * sw).min() - 1, 1e-8)
    check("SD6e' the objective sits at the AM–GM lower bound m·(det Σ²·Π p_min·det Q)^{1/m} (Cauchy interlacing + AM–GM), attained iff D ∝ Σ⁻¹", abs(fw - amgm_bound(Pw, Gw, Qw)) / fw, 1e-10)
    pinvT = Gw @ np.linalg.inv(Gw.T @ Gw)
    check("SD6e'' hence Φ ∝ G(GᵀG)⁻¹, the pseudo-inverse transpose (the GL-equivariant map of the symmetry post), not the polar factor", rel(Phiw / np.linalg.norm(Phiw), pinvT / np.linalg.norm(pinvT)), 1e-8)
    PXw = Xw.T @ Pw @ Xw
    QYw = Yw.T @ Qw @ Yw
    offU = np.linalg.norm(Uw.T @ PXw @ Uw - np.diag(np.diag(Uw.T @ PXw @ Uw))) / np.linalg.norm(PXw)
    offV = np.linalg.norm(Vtw @ QYw @ Vtw.T - np.diag(np.diag(Vtw @ QYw @ Vtw.T))) / np.linalg.norm(QYw)
    note("SD6f there Su's permuted-pairing form fails: GᵀΦ has a repeated spectrum, the rotated factors are NOT diagonal in G's singular bases, yet D is diagonal (the degenerate case his derivation sets aside)",
         offU > 0.05 and offV > 0.05, f"off-diagonal fractions of XᵀPX in U's basis and of YᵀQY in V's: {offU:.2f}, {offV:.2f}")
    # regime sweep: wide spectra hit the AM–GM point (D ∝ Σ⁻¹), narrow spectra sit near I
    rows6 = []
    for kP, kQ in ((3.0, 3.0), (10.0, 10.0), (30.0, 30.0), (1e3, 1e3)):
        G5 = random_orth(rng, 5) @ np.diag(np.logspace(0, 1, 5)) @ random_orth(rng, 5)
        P5s = spd_with_spectrum(rng, np.logspace(0, np.log10(kP), 5))
        Q5s = spd_with_spectrum(rng, np.logspace(0, np.log10(kQ), 5))
        (f5, Phi5s, _, _), _ = coupled_optimum(P5s, G5, Q5s, rng, restarts=12, sweeps=400)
        U5, s5, Vt5 = np.linalg.svd(G5)
        D5s = np.abs(np.diag(U5.T @ Phi5s @ Vt5.T))
        rows6.append((kP, D5s.max() / D5s.min(), (D5s * s5).max() / (D5s * s5).min(), f5 / amgm_bound(P5s, G5, Q5s)))
    note("SD6g regime sweep (5×5, κ_G = 10): wide preconditioner spectra (κ ≥ 30) reach the AM–GM point with D ∝ Σ⁻¹ (cond(D) = cond(G)); narrow spectra (κ = 3) give D near I; 'tends to I' is the narrow-spectrum regime, not the Newton/Shampoo one",
         rows6[0][1] < 2 and rows6[0][3] > 1.2 and all(abs(r[2] - 1) < 1e-6 and abs(r[3] - 1) < 1e-8 for r in rows6[2:]),
         "; ".join(f"κ_P=κ_Q={r[0]:g}: cond(D)={r[1]:.2f}, spread(D·σ)={r[2]:.3f}, f/AMGM={r[3]:.4f}" for r in rows6))

    # ==================================================================== SD7
    print("=" * 110)
    print("SD7  Kronecker quadratic: Newton is one-step exact, the rotated Newton step is not, and its Λ_T grows linearly")
    print("=" * 110)
    rng = np.random.default_rng(77)          # SD7's own generator
    n7, m7 = 10, 6
    A7 = spd_with_spectrum(rng, np.logspace(0, 2, n7))
    B7 = spd_with_spectrum(rng, np.logspace(0, 1, m7))
    Wstar = rng.standard_normal((n7, m7))
    W0 = Wstar + rng.standard_normal((n7, m7))

    def loss(W):
        E = W - Wstar
        return 0.5 * float(np.trace(E.T @ A7 @ E @ B7))

    def grad(W):
        return A7 @ (W - Wstar) @ B7

    Ainv, Binv = np.linalg.inv(A7), np.linalg.inv(B7)
    W1 = W0 - Ainv @ grad(W0) @ Binv
    check("SD7a Newton with the Kronecker curvature converges in one step", loss(W1) / loss(W0), 1e-20)

    def run(update, eta, steps):
        W, ls = W0.copy(), [loss(W0)]
        for _ in range(steps):
            W = W - eta * update(grad(W))
            ls.append(loss(W))
        return np.array(ls)

    def rotated_newton(Gm):
        Phi, X, Y, _ = slowest_descent_update(Ainv, Gm, Binv, sweeps=40)
        return Phi

    etas = np.logspace(-2, 0.5, 26)
    best_rot = min((run(rotated_newton, e, 30)[-1], e) for e in etas)
    best_muon = min((run(polar, e, 30)[-1], e) for e in etas)
    best_gd = min((run(lambda g: g, e, 30)[-1], e) for e in np.logspace(-4, -1, 31))
    note("SD7b the slowest-descent rotation of the exact Newton preconditioner is no longer one-step; after 30 steps at its best constant rate the loss is far above Newton's",
         best_rot[0] / loss(W0) > 5e-6, f"loss ratio to start: rotated Newton {best_rot[0] / loss(W0):.2e} (η={best_rot[1]:.3f}), Muon {best_muon[0] / loss(W0):.2e}, GD {best_gd[0] / loss(W0):.2e}, Newton 0")
    l_rot1 = loss(W0 - rotated_newton(grad(W0)))
    note("SD7c at Newton's natural step η = 1 one rotated step leaves most of the loss where Newton leaves none", l_rot1 / loss(W0) > 0.1, f"loss after one rotated step / start = {l_rot1 / loss(W0):.2f}")
    # Λ_T along the rotated trajectory
    W, Hs7 = W0.copy(), []
    for _ in range(40):
        Gm = grad(W)
        Phi, X, Y, _ = slowest_descent_update(Ainv, Gm, Binv, sweeps=40)
        Pt = X.T @ Ainv @ X
        Qt = Y.T @ Binv @ Y
        Hs7.append(np.kron(np.linalg.inv(Qt), np.linalg.inv(Pt)))   # H_t = (Q_t ⊗ P_t)⁻¹ in vec convention
        W = W - best_rot[1] * Phi
    inc7 = lambda_T_increments(Hs7)
    Hnewton = np.kron(B7, A7)
    check("SD7d the Newton preconditioner's Λ_T is λmax(B ⊗ A): constant, no increments", abs(lambda_T([Hnewton] * 40) - lam_max(Hnewton)) / lam_max(Hnewton))
    note("SD7e along the rotated-Newton trajectory the increments are O(λmax−λmin) at most steps: Λ_T grows linearly on a real run, not only on a random stream",
         np.median(inc7) > 0.4 * (lam_max(Hnewton) - np.linalg.eigvalsh(Hnewton)[0]),
         f"median increment {np.median(inc7):.1f}, λmax−λmin of B⊗A = {lam_max(Hnewton) - np.linalg.eigvalsh(Hnewton)[0]:.1f}, Λ_40/λmax = {lambda_T(Hs7) / lam_max(Hnewton):.1f}")

    # ==================================================================== SD8
    print("=" * 110)
    print("SD8  Li's criteria pin the eigenbasis: rotating P alone is a criterion ascent; only joint transport is a symmetry")
    print("=" * 110)
    rng = np.random.default_rng(88)          # SD8's own generator
    Sig8 = spd_with_spectrum(rng, np.logspace(0, 2, n))
    Pw = sym_power(Sig8, -0.5)

    def c_whiten(P, S):
        return float(np.trace(P @ S) + np.trace(np.linalg.inv(P)))

    base = c_whiten(Pw, Sig8)
    rots = [c_whiten(O.T @ Pw @ O, Sig8) for O in (random_orth(rng, n) for _ in range(500))]
    note("SD8a whitening criterion: every rotation of P* = Σ^{-1/2} raises tr(PΣ) + tr(P⁻¹) (500 random rotations)", min(rots) > base * 1.2, f"min rotated / optimum = {min(rots) / base:.3f}, median {np.median(rots) / base:.3f}")
    check("SD8a' the orbit minimum of the data term tr(PΣ) is attained at P* itself (von Neumann in the other direction)", abs(von_neumann_min(Pw, Sig8) - np.trace(Pw @ Sig8)) / np.trace(Pw @ Sig8), 1e-10)
    Hn = spd_with_spectrum(rng, np.logspace(0, 2, n))
    Pn = np.linalg.inv(Hn)

    def c_newton(P, Hm):
        return float(np.trace(P @ Hm @ Hm) + np.trace(np.linalg.inv(P)))

    base_n = c_newton(Pn, Hn)
    rots_n = [c_newton(O.T @ Pn @ O, Hn) for O in (random_orth(rng, n) for _ in range(500))]
    note("SD8b Newton criterion: every rotation of P* = |H|⁻¹ raises tr(PH²) + tr(P⁻¹)", min(rots_n) > base_n * 2, f"min rotated / optimum = {min(rots_n) / base_n:.3f}")
    Tj = random_orth(rng, n)
    check("SD8c joint transport (P, Σ) → (TPTᵀ, TΣTᵀ) leaves the criterion unchanged (the symmetry Lean proves)", abs(c_whiten(Tj @ Pw @ Tj.T, Tj @ Sig8 @ Tj.T) - base) / base)
    # the per-step slowest-descent rotation of the population corner is a criterion ascent, quantified
    gs8 = np.linalg.cholesky(Sig8) @ rng.standard_normal((n, 200))
    ups = []
    for g8 in gs8.T:
        Og = align_rotation(Pw, np.outer(g8, g8))
        ups.append(c_whiten(Og.T @ Pw @ Og, Sig8) / base - 1)
    ups = np.array(ups)
    note("SD8d aligning Σ^{-1/2} to each sample g_t (Su's per-step rule on the population corner) raises the population criterion at every step",
         bool(np.all(ups > 0)) and ups.mean() > 0.4, f"mean relative increase {ups.mean():.3f}, min {ups.min():.3f}, max {ups.max():.3f}")

    # ==================================================================== SD9
    print("=" * 110)
    print("SD9  memory versus point mass: instantaneous Shampoo is the polar factor, the accumulated Kronecker whitener is not")
    print("=" * 110)
    rng = np.random.default_rng(99)          # SD9's own generator
    G9 = rng.standard_normal((7, 5)) @ np.diag(np.logspace(0, 0.8, 5))
    L9, R9 = G9 @ G9.T, G9.T @ G9
    shampoo1 = sym_power(L9 + 1e-300 * np.eye(7), -0.25) @ G9 @ sym_power(R9, -0.25)
    # L9 is rank-5 on a 7×7: use the range-restricted root through the SVD
    U9, s9, Vt9 = np.linalg.svd(G9, full_matrices=False)
    Lq = (U9 * s9 ** -0.5) @ U9.T
    Rq = (Vt9.T * s9 ** -0.5) @ Vt9
    check("SD9a instantaneous Shampoo (GGᵀ)^{-1/4} G (GᵀG)^{-1/4} is the polar factor UVᵀ (range-restricted roots on the tall side)", rel(Lq @ G9 @ Rq, polar(G9)))
    B1 = np.sqrt(7) * sym_power(G9.T @ G9, -0.5)          # one-sided (short-side) point-mass corner, T = 1
    check("SD9b at T = 1 the accumulated one-sided whitener applied to its one sample is √n·polar(G_1) (the Muon corner)", rel(G9 @ B1 / np.sqrt(7), polar(G9)), 1e-10)
    Gs9 = [rng.standard_normal((7, 5)) @ np.diag(np.logspace(0, 0.8, 5)) @ random_orth(rng, 5) for _ in range(50)]
    B50 = np.sqrt(7) * sym_power(sum(Gt.T @ Gt for Gt in Gs9) / 50, -0.5)
    gaps = [rel(Gt @ B50 / np.linalg.norm(Gt @ B50) * np.sqrt(5), polar(Gt)) for Gt in Gs9]
    note("SD9b' at T = 50 the whitener with memory applied to the current sample is far from that sample's polar factor", min(gaps) > 0.4, f"relative distance: min {min(gaps):.2f}, median {np.median(gaps):.2f}")
    A50, B50k = kron_whiten_fixed_point(Gs9)
    gaps2 = [rel(A50 @ Gt @ B50k / np.linalg.norm(A50 @ Gt @ B50k) * np.sqrt(5), polar(Gt)) for Gt in Gs9]
    note("SD9b'' the same for the two-sided accumulated Kronecker whitener (mode-whitening fixed point)", min(gaps2) > 0.4, f"relative distance: min {min(gaps2):.2f}, median {np.median(gaps2):.2f}")
    check("SD9c kexue 11882's minimiser H* = Σ^{1/2} of tr(H) + tr(ΣH⁻¹) is the inverse of Li's whitening corner P* = Σ^{-1/2}", rel(np.linalg.inv(sym_power(Sig8, 0.5)), Pw))

    # ================================================================ summary
    npass = sum(ok for _, ok in RESULTS)
    nbook = sum(1 for name, _ in RESULTS if name.split()[0] in BOOKKEEPING)
    print("=" * 110)
    print(f"{npass}/{len(RESULTS)} checks passed ({len(RESULTS) - nbook} falsifiable, {nbook} bookkeeping identities tagged [id])")
    for name, ok in RESULTS:
        if not ok:
            print("  FAILED:", name)
    return 0 if npass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
