#!/usr/bin/env python3
"""Float64 checks for the post "Whitening Up to a Rotation" (posts/whitening-up-to-a-rotation.qmd).

Run:
  uv run --no-project --with numpy --with torch --with opt_einsum --with scipy python src/implementations/verify_whitening_gauge.py

Each check prints an id (G1, G2, ...) used in the post's verification table.
"""
import os
import sys

import numpy as np
from scipy.linalg import sqrtm, polar, hadamard, cholesky, solve_triangular
from scipy.fft import dct

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

rng = np.random.default_rng(0)
results = []


def check(cid, desc, err, tol):
    ok = bool(err <= tol)
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {cid}: {desc}  (err {err:.2e}, tol {tol:.0e})")


def haar(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def spd(d, cond, rng):
    U = haar(d, rng)
    lam = np.logspace(0, np.log10(cond), d)
    return U @ np.diag(lam) @ U.T


def msqrt(A):
    w, V = np.linalg.eigh(A)
    return V @ np.diag(np.sqrt(w)) @ V.T


def minvsqrt(A):
    w, V = np.linalg.eigh(A)
    return V @ np.diag(w ** -0.5) @ V.T


d = 8
C = spd(d, 1e3, rng)
P = minvsqrt(C)                 # minimiser of tr(PC) + tr(P^-1)
Phalf = msqrt(P)


def crit(Q, C):
    Pq = Q.T @ Q
    return np.trace(Pq @ C) + np.trace(np.linalg.inv(Pq))


# G1 gauge invariance of the Gram matrix, the criterion and the step
Q = rng.standard_normal((d, d))
R = haar(d, rng)
g = rng.standard_normal(d)
check("G1a", "(RQ)^T(RQ) = Q^T Q", np.abs((R @ Q).T @ (R @ Q) - Q.T @ Q).max(), 1e-12)
check("G1b", "criterion(RQ) = criterion(Q)", abs(crit(R @ Q, C) - crit(Q, C)) / abs(crit(Q, C)), 1e-9)
check("G1c", "P g unchanged", np.abs((R @ Q).T @ (R @ Q) @ g - Q.T @ Q @ g).max(), 1e-11)
check("G1d", "R^T id(R P g) = P g", np.abs(R.T @ (R @ (P @ g)) - P @ g).max(), 1e-12)
# minimiser
Pinv = np.linalg.inv(P)
check("G1e", "C^{-1/2} is stationary: gradient C - P^-2 = 0", np.abs(C - Pinv @ Pinv).max() / np.abs(C).max(), 1e-10)

# G2 polar decomposition: every factor with Q^TQ = P is R P^{1/2}, R its polar factor
Qs = {
    "symmetric (ZCA)": Phalf,
    "upper triangular (EQ chart)": cholesky(P, lower=False),   # U^T U = P
    "PCA": None,
}
w, U = np.linalg.eigh(C)
Qs["PCA"] = np.diag(w ** -0.25) @ U.T
for name, Qx in Qs.items():
    Rx = Qx @ np.linalg.inv(Phalf)
    e1 = np.abs(Qx.T @ Qx - P).max()
    e2 = np.abs(Rx.T @ Rx - np.eye(d)).max()
    Rpol, _ = polar(Qx)   # Qx = Rpol @ Hpos
    e3 = np.abs(Rpol - Rx).max()
    check("G2", f"{name}: Q^TQ = P, R = Q P^-1/2 orthogonal, equals polar factor", max(e1, e2, e3), 1e-9)
check("G2b", "PCA gauge R = U^T", np.abs(Qs["PCA"] @ np.linalg.inv(Phalf) - U.T).max(), 1e-9)


# G3 Kessy-Lewin-Strimmer five whitening matrices: W^T W = C^-1, W = R C^{-1/2} = R P
def kessy(C):
    w, U = np.linalg.eigh(C)
    v = np.diag(C)
    Vmh = np.diag(v ** -0.5)
    Cor = Vmh @ C @ Vmh
    wc, G = np.linalg.eigh(Cor)
    Lc = np.linalg.cholesky(np.linalg.inv(C))   # L L^T = C^-1
    Ws = {
        "ZCA": minvsqrt(C),
        "PCA": np.diag(w ** -0.5) @ U.T,
        "Cholesky": Lc.T,
        "ZCA-cor": minvsqrt(Cor) @ Vmh,
        "PCA-cor": np.diag(wc ** -0.5) @ G.T @ Vmh,
    }
    return Ws


Ws = kessy(C)
Rs = {}
for k, W in Ws.items():
    e1 = np.abs(W.T @ W - np.linalg.inv(C)).max() / np.abs(np.linalg.inv(C)).max()
    Rk = W @ msqrt(C)
    Rs[k] = Rk
    e2 = np.abs(Rk.T @ Rk - np.eye(d)).max()
    e3 = np.abs(W @ C @ W.T - np.eye(d)).max()
    check("G3", f"Kessy {k}: W^T W = C^-1, W C W^T = I, R = W C^1/2 orthogonal", max(e1, e2, e3), 1e-8)
check("G3b", "ZCA-cor differs from ZCA (non-constant variances)",
      -np.abs(Rs["ZCA-cor"] - Rs["ZCA"]).max(), -1e-2)
# The EQ-chart triangular frame (Cholesky of P) differs from Kessy's Cholesky frame (Cholesky of P^2 = C^-1)
Rtri = cholesky(P, lower=False) @ np.linalg.inv(Phalf)
check("G3c", "triangular-Q frame (chol of P) != Kessy Cholesky frame (chol of C^-1)",
      -np.abs(Rtri - Rs["Cholesky"]).max(), -1e-2)
check("G3d", "ZCA and PCA frames agree at the P and P^2 levels",
      max(np.abs(Phalf @ np.linalg.inv(Phalf) - Rs["ZCA"]).max(),
          np.abs(Qs["PCA"] @ np.linalg.inv(Phalf) - Rs["PCA"]).max()), 1e-9)
# ZCA = Procrustes / maximal cross-covariance: tr(R P) <= tr(P) for orthogonal R
best = max(np.trace(haar(d, rng) @ P) for _ in range(2000))
check("G3e", "ZCA maximises tr(W) = tr(R P) over the gauge (2000 random R)", max(0.0, best - np.trace(P)), 0.0)

# G4 psgd.py's procrustes_step drives Q toward its symmetric polar factor (ZCA gauge) without changing P
try:
    import torch
    from psgd import procrustes_step
    A = rng.standard_normal((d, d)) * 0.3
    R0 = np.linalg.matrix_power(np.eye(d) + (A - A.T) / 8, 1)
    R0, _ = polar(R0)
    Qt = torch.tensor(R0 @ Phalf, dtype=torch.float64)
    asym0 = (Qt - Qt.T).abs().max().item()
    for _ in range(200):
        procrustes_step(Qt)
    Qn = Qt.numpy()
    check("G4a", "procrustes_step: Q -> symmetric (asymmetry 200 steps vs start)",
          np.abs(Qn - Qn.T).max() / asym0, 1e-6)
    check("G4b", "procrustes_step leaves Q^TQ = P up to its 2nd-order rotation error",
          np.abs(Qn.T @ Qn - P).max() / np.abs(P).max(), 1e-3)
    check("G4c", "procrustes_step converges to P^{1/2} (ZCA)", np.abs(Qn - Phalf).max() / np.abs(Phalf).max(), 1e-3)
except ImportError:
    print("[SKIP] G4: torch not available")

# G5 SOAP's diagonal: V diag(V^T C V)^-1/2 V^T = C^-1/2 iff V diagonalises C
def soap_diag(V, C):
    return V @ np.diag(np.diag(V.T @ C @ V) ** -0.5) @ V.T


check("G5a", "eigenbasis: Adam-in-basis equals C^-1/2", np.abs(soap_diag(U, C) - P).max() / np.abs(P).max(), 1e-10)
errs = [np.abs(soap_diag(haar(d, rng), C) - P).max() / np.abs(P).max() for _ in range(50)]
check("G5b", "random basis: Adam-in-basis is not C^-1/2 (min rel err over 50)", -min(errs), -1e-2)
# Li's criterion restricted to {V D V^T : D diagonal} has value 2 sum_i sqrt((V^T C V)_ii) at the optimal D
# (Adam's population denominator); Schur-Horn + concavity => minimised by the eigenbasis.
Vr = haar(d, rng)
a = np.diag(Vr.T @ C @ Vr)
Dopt = Vr @ np.diag(a ** -0.5) @ Vr.T
check("G5d", "criterion at Adam's diagonal = 2 sum sqrt(diag(V^T C V))",
      abs(np.trace(Dopt @ C) + np.trace(np.linalg.inv(Dopt)) - 2 * np.sqrt(a).sum()) / (2 * np.sqrt(a).sum()), 1e-12)
gap = min(np.sqrt(np.diag(V.T @ C @ V)).sum() - np.sqrt(w).sum() for V in (haar(d, rng) for _ in range(2000)))
check("G5e", "sum sqrt(diag(V^T C V)) >= sum sqrt(eig(C)) over 2000 random V (eigenbasis is the minimiser)",
      max(0.0, -gap), 0.0)
# post-whitening: second moments are all one in every frame
for name, Rk in list(Rs.items()) + [("random", haar(d, rng)), ("Hadamard", hadamard(8) / np.sqrt(8))]:
    Sz = Rk @ P @ C @ P @ Rk.T
    check("G5c", f"whitened frame {name}: diag(R PCP R^T) = 1", np.abs(np.diag(Sz) - 1).max(), 1e-9)

# G6 fourth cumulant of a mixture and its bounds
dd = 16
Had = hadamard(dd) / np.sqrt(dd)
Dct = dct(np.eye(dd), norm="ortho", axis=0)
check("G6a", "orthonormal DCT-II is orthogonal", np.abs(Dct.T @ Dct - np.eye(dd)).max(), 1e-12)
check("G6b", "Hadamard columns: sum_i R_ij^4 = 1/d", np.abs((Had ** 4).sum(0) - 1 / dd).max(), 1e-14)
Rr = haar(dd, rng)
col4 = (Rr ** 4).sum(0)
check("G6c", "random orthogonal: 1/d <= sum_i R_ij^4 <= 1", max(0, (1 / dd - col4).max(), (col4 - 1).max()), 0.0)
perm = np.eye(dd)[rng.permutation(dd)] * rng.choice([-1, 1], dd)
check("G6d", "signed permutation: sum_i R_ij^4 = 1", np.abs((perm ** 4).sum(0) - 1).max(), 1e-14)
# Monte Carlo: kurtosis of z = R s for independent Laplace sources (excess kurtosis 3)
N = 2_000_000
s = rng.laplace(size=(N, dd)) / np.sqrt(2.0)


def exkurt(x):
    x = x - x.mean(0)
    return (x ** 4).mean(0) / (x ** 2).mean(0) ** 2 - 3


for name, Rk, tol in [("random", Rr, 0.05), ("Hadamard", Had, 0.05), ("DCT", Dct, 0.05)]:
    pred = (Rk ** 4).sum(1) * 3.0
    meas = exkurt(s @ Rk.T)
    check("G6e", f"kappa4(R s)_i = sum_j R_ij^4 kappa4(s_j), {name} (abs err)", np.abs(pred - meas).max(), tol)

# G7 Kronecker gauges
m, n = 4, 5
RL, RR = haar(m, rng), haar(n, rng)
QL, QR = rng.standard_normal((m, m)), rng.standard_normal((n, n))
K = np.kron(RL, RR)
check("G7a", "R_L kron R_R orthogonal", np.abs(K.T @ K - np.eye(m * n)).max(), 1e-12)
lhs = np.kron(RL @ QL, RR @ QR); rhs = np.kron(QL, QR)
check("G7b", "Kronecker Gram invariant under per-mode rotations", np.abs(lhs.T @ lhs - rhs.T @ rhs).max(), 1e-10)
G = rng.standard_normal((m, n))
# vec convention (row-major): kron(A,B) vec(G) = vec(A G B^T)
check("G7c", "kron(A,B) vec(G) = vec(A G B^T) (row-major)",
      np.abs(np.kron(QL, QR) @ G.ravel() - (QL @ G @ QR.T).ravel()).max(), 1e-12)

# G8 CCA for Newton pairs h = H v + noise, v isotropic
dn = 6
Hm = spd(dn, 50, rng)
lam, Uh = np.linalg.eigh(Hm)
sig2 = 0.7
Chh = Hm @ Hm + sig2 * np.eye(dn)
Chv = Hm
Cvv = np.eye(dn)
M = minvsqrt(Chh) @ Chv @ minvsqrt(Cvv)
Us, rho, Vts = np.linalg.svd(M)
pred = np.sort(np.abs(lam) / np.sqrt(lam ** 2 + sig2))[::-1]
check("G8a", "canonical correlations = |lam|/sqrt(lam^2+sigma^2)", np.abs(rho - pred).max(), 1e-12)
align = np.abs(Us.T @ Uh).max(1)
check("G8b", "CCA basis = eigenbasis of H (distinct correlations)", np.abs(align - 1).max(), 1e-8)
M0 = minvsqrt(Hm @ Hm) @ Hm
check("G8c", "exact pairs: all canonical correlations are 1 (basis undetermined)",
      np.abs(np.linalg.svd(M0, compute_uv=False) - 1).max(), 1e-10)
# Newton criterion minimiser solves P Chh P = Cvv; it never uses Chv
Pn = minvsqrt(Chh) @ msqrt(msqrt(Chh) @ Cvv @ msqrt(Chh)) @ minvsqrt(Chh)
check("G8d", "Newton-criterion corner P Chh P = Cvv", np.abs(Pn @ Chh @ Pn - Cvv).max(), 1e-10)

# G9 Muon's point-mass corner: for one sample C = G G^T, C^{-1/2} G = polar factor of G
Gm = rng.standard_normal((5, 9))
pol = np.linalg.svd(Gm, full_matrices=False)
Ufac = pol[0] @ pol[2]
check("G9", "(G G^T)^{-1/2} G = U V^T (ZCA of a single sample)", np.abs(minvsqrt(Gm @ Gm.T) @ Gm - Ufac).max(), 1e-10)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
