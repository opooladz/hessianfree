"""Machine-precision verification of every identity for the LoRA-Muon-is-PSGD post.

Each check prints PASS/FAIL with the max abs error. All must PASS before any
claim enters the blog. Conventions:
  vec(X) stacks columns; vec(AXB) = (B^T (x) A) vec(X).
  msign(X) = U V^T for thin SVD X = U S V^T (pseudo-inverse convention).
  Gauge action: (A,B) -> (A R, B R^{-T}), W = A B^T invariant.
  LoRA-Muon ideal factor update (paper Eq 14):
      dA = -(eta/2) msign(G_A S_B^{-1/2}) S_B^{-1/2},  G_A = G_W B, S_B = B^T B.
"""
import numpy as np

rng = np.random.default_rng(0)
TOL = 1e-9
results = []


def check(name, err):
    ok = err < TOL
    results.append((name, err, ok))
    print(f"{'PASS' if ok else 'FAIL':4s}  {name:70s} err={err:.3e}")
    return ok


def msign(X):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = (s > 1e-12 * s.max()).sum() if s.size else 0
    return U[:, :r] @ Vt[:r]


def sym_pow(M, p):
    """Symmetric matrix power via eigendecomposition (pseudo for singular)."""
    w, V = np.linalg.eigh((M + M.T) / 2)
    wp = np.where(w > 1e-12 * abs(w).max(), np.sign(w) * np.abs(w) ** p, 0.0)
    return (V * wp) @ V.T


def rand_full_rank(m, r):
    return rng.standard_normal((m, r))


m, n, r = 11, 7, 3
A = rand_full_rank(m, r)
B = rand_full_rank(n, r)
G = rng.standard_normal((m, n))          # ambient gradient G_W
GA = G @ B                                # factor gradient
GB = G.T @ A
SB = B.T @ B
SA = A.T @ A
SBih = sym_pow(SB, -0.5)                  # S_B^{-1/2}
PB = B @ np.linalg.inv(SB) @ B.T          # right projector
PA = A @ np.linalg.inv(SA) @ A.T

# ---------------------------------------------------------------- V1
# Projector form == Gram form:  msign(G_A S_B^{-1/2}) S_B^{-1/2} B^T = msign(G P_B)
lhs = msign(GA @ SBih) @ SBih @ B.T
rhs = msign(G @ PB)
check("V1  LoRA-Muon tangent: msign(G_A S_B^-1/2) S_B^-1/2 B^T == msign(G P_B)",
      np.abs(lhs - rhs).max())

# ---------------------------------------------------------------- V2
# Affine-preconditioner form: msign(G_A S_B^-1/2) S_B^-1/2
#   == (G_A S_B^-1 G_A^T)^{-1/2} G_A S_B^-1   (P_L (x) P_R form, P_R = S_B^-1)
lhs = msign(GA @ SBih) @ SBih
PL = sym_pow(GA @ np.linalg.inv(SB) @ GA.T, -0.5)
rhs = PL @ GA @ np.linalg.inv(SB)
check("V2  LoRA-Muon dA == P_L G_A P_R with P_L=(G_A S_B^-1 G_A^T)^-1/2, P_R=S_B^-1",
      np.abs(lhs - rhs).max())

# ---------------------------------------------------------------- V3
# Gauge equivariance of the Newton-metric update dA = G_A S_B^{-1}
R = rng.standard_normal((r, r)) + 3 * np.eye(r)   # well-conditioned, NOT orthogonal
Rinv = np.linalg.inv(R)
A2, B2 = A @ R, B @ Rinv.T
G2A = G @ B2
S2B = B2.T @ B2
dA_newton = GA @ np.linalg.inv(SB)
dA2_newton = G2A @ np.linalg.inv(S2B)
check("V3a PSGD-Newton factor update equivariance: dA' == dA R",
      np.abs(dA2_newton - dA_newton @ R).max())
check("V3b PSGD-Newton induced dW gauge-invariant",
      np.abs(dA2_newton @ B2.T - dA_newton @ B.T).max())
# LoRA-Muon equivariance (paper Prop 3)
dA_lm = msign(GA @ SBih) @ SBih
S2Bih = sym_pow(S2B, -0.5)
dA2_lm = msign(G2A @ S2Bih) @ S2Bih
check("V3c LoRA-Muon factor equivariance (paper Prop 3): dA' == dA R",
      np.abs(dA2_lm - dA_lm @ R).max())

# ---------------------------------------------------------------- V4
# Whitening (exponent -1/2) is NOT GL-equivariant, IS O-equivariant.
dA_white = GA @ SBih                       # whitened-only right side
dA2_white = G2A @ S2Bih
gauge_gap = np.abs(dA2_white @ B2.T - dA_white @ B.T).max()
print(f"     V4a whitening right-side gauge GAP under GL (should be BIG): {gauge_gap:.3e}")
assert gauge_gap > 1e-2, "expected whitening to break gauge invariance"
results.append(("V4a whitening breaks GL gauge (gap>1e-2)", 0.0, True))
Q, _ = np.linalg.qr(rng.standard_normal((r, r)))   # orthogonal gauge
A3, B3 = A @ Q, B @ Q                     # note R^{-T} = Q for orthogonal
G3A = G @ B3
S3Bih = sym_pow(B3.T @ B3, -0.5)
check("V4b whitening IS O(r)-equivariant: induced dW invariant under orthogonal gauge",
      np.abs((G3A @ S3Bih) @ B3.T - dA_white @ B.T).max())
# congruence vs matrix powers
M = np.cov(rng.standard_normal((r, 5 * r)))
err_inv = np.abs(np.linalg.inv(R.T @ M @ R) - Rinv @ np.linalg.inv(M) @ Rinv.T).max()
check("V4c (R^T M R)^-1 == R^-1 M^-1 R^-T (exponent -1 IS congruence-natural)", err_inv)
gap_half = np.abs(sym_pow(R.T @ M @ R, -0.5) - Rinv @ sym_pow(M, -0.5) @ Rinv.T).max()
print(f"     V4d (R^T M R)^-1/2 vs R^-1 M^-1/2 R^-T GAP (should be BIG): {gap_half:.3e}")
assert gap_half > 1e-2
results.append(("V4d exponent -1/2 NOT congruence-natural (gap>1e-2)", 0.0, True))
err_half_orth = np.abs(sym_pow(Q.T @ M @ Q, -0.5) - Q.T @ sym_pow(M, -0.5) @ Q).max()
check("V4e (Q^T M Q)^-1/2 == Q^T M^-1/2 Q for orthogonal Q", err_half_orth)

# ---------------------------------------------------------------- V5
# Riccati / criterion equivariance: P solves P Sg P = St  =>
#   P' = T^-1 P T^-T solves P' (T^T Sg T) P' = T^-1 St T^-T
d = 6
Sg = np.cov(rng.standard_normal((d, 4 * d)))
St = np.cov(rng.standard_normal((d, 4 * d)))
# geometric mean solution P = Sg^-1/2 (Sg^1/2 St Sg^1/2)^1/2 Sg^-1/2
Sgh = sym_pow(Sg, 0.5)
Sgih = sym_pow(Sg, -0.5)
P = Sgih @ sym_pow(Sgh @ St @ Sgh, 0.5) @ Sgih
check("V5a geometric mean solves Riccati P Sg P = St",
      np.abs(P @ Sg @ P - St).max())
T = rng.standard_normal((d, d)) + 3 * np.eye(d)
Tinv = np.linalg.inv(T)
Pp = Tinv @ P @ Tinv.T
check("V5b Riccati congruence equivariance",
      np.abs(Pp @ (T.T @ Sg @ T) @ Pp - Tinv @ St @ Tinv.T).max())

# ---------------------------------------------------------------- V6
# PSGD-Newton fixed point on the LoRA factor subproblem, isotropic ambient:
# J = B (x) I_m ; H_A = J^T J = S_B (x) I_m ; P = |H_A|^-1 = S_B^-1 (x) I.
# Update G_A S_B^-1; induced tangent dW = G P_B (Riemannian gradient component).
J = np.kron(B, np.eye(m))
HA = J.T @ J
check("V6a J^T J == S_B (x) I_m", np.abs(HA - np.kron(SB, np.eye(m))).max())
Pfix = sym_pow(HA, -1.0)
upd = (Pfix @ GA.reshape(-1, order="F")).reshape(m, r, order="F")
check("V6b (S_B^-1 (x) I) vec(G_A) == vec(G_A S_B^-1)",
      np.abs(upd - GA @ np.linalg.inv(SB)).max())
check("V6c induced tangent == G P_B", np.abs(upd @ B.T - G @ PB).max())

# ---------------------------------------------------------------- V7
# Joint factor Jacobian: kernel dim r^2 (gauge directions), and
# J (J^T J)^+ J^T vec(G) == vec(P_A G + G P_B - P_A G P_B)  (tangent projection)
def commutation(p, q):
    K = np.zeros((p * q, p * q))
    for i in range(p):
        for j in range(q):
            K[j * p + i, i * q + j] = 1
    return K

# vec(A dB^T) = (I_n (x) A) vec(dB^T); commutation(n, r) maps vec(X^T) -> vec(X)
# for X n x r, so vec(dB^T) = commutation(n, r)^T vec(dB).
Kc = commutation(n, r)
J2 = np.kron(np.eye(n), A) @ Kc.T
Jj = np.hstack([J, J2])
sv = np.linalg.svd(Jj, compute_uv=False)
kdim = (sv < 1e-9 * sv.max()).sum()
check("V7a dim ker(J_joint) == r^2", abs(kdim - r * r))
Pi = Jj @ np.linalg.pinv(Jj.T @ Jj) @ Jj.T
proj = (Pi @ G.reshape(-1, order="F")).reshape(m, n, order="F")
proj_formula = PA @ G + G @ PB - PA @ G @ PB
check("V7b joint Gauss-Newton == tangent projection P_A G + G P_B - P_A G P_B",
      np.abs(proj - proj_formula).max())

# ---------------------------------------------------------------- V8
# Constrained PSGD closed form. P SPD (d x d), constraints C^T delta = 0 (d x k).
k = 3
Pspd = np.cov(rng.standard_normal((d, 4 * d)))
C = rng.standard_normal((d, k))
g = rng.standard_normal(d)
PC = Pspd - Pspd @ C @ np.linalg.solve(C.T @ Pspd @ C, C.T @ Pspd)
delta = -PC @ g
check("V8a constraint satisfied exactly: C^T delta == 0", np.abs(C.T @ delta).max())
# KKT stationarity: exists lam with P^-1 delta + g + C lam = 0
resid = np.linalg.inv(Pspd) @ delta + g
lam = -np.linalg.lstsq(C, resid, rcond=None)[0]
check("V8b KKT stationarity residual in range(C)", np.abs(resid + C @ lam).max())
# Schur identity: PC == S (S^T P^-1 S)^-1 S^T for S orthonormal basis of ker(C^T)
Uc, sc, _ = np.linalg.svd(C, full_matrices=True)
S = Uc[:, k:]                              # basis of ker(C^T)
PC2 = S @ np.linalg.inv(S.T @ np.linalg.inv(Pspd) @ S) @ S.T
check("V8c projected preconditioner == subspace-restricted PSGD (Schur identity)",
      np.abs(PC - PC2).max())
# Equivariance of P_C: T acts, C' = T^T C, P' = T^-1 P T^-T  => P_C' = T^-1 P_C T^-T
Cp = T.T @ C
Ppr = Tinv @ Pspd @ Tinv.T
PCp = Ppr - Ppr @ Cp @ np.linalg.solve(Cp.T @ Ppr @ Cp, Cp.T @ Ppr)
check("V8d constrained preconditioner GL-equivariance",
      np.abs(PCp - Tinv @ PC @ Tinv.T).max())

# ---------------------------------------------------------------- V9
# Mixed-criterion composite is ONE affine (Kronecker) preconditioner:
# vec form: dA = -(P_L (x) ... ) careful: dA = P_L G_A P_R  => vec(dA) = (P_R (x) P_L) vec(G_A)
PR = np.linalg.inv(SB)
Pkron = np.kron(PR, PL)
lhs = (Pkron @ GA.reshape(-1, order="F")).reshape(m, r, order="F")
rhs = msign(GA @ SBih) @ SBih
check("V9  (P_R (x) P_L) vec(G_A) == LoRA-Muon dA  (single affine PSGD element)",
      np.abs(lhs - rhs).max())

# ---------------------------------------------------------------- V10
# Whitening fixed point on the factor-gradient stream, isotropic ambient stats.
# Exact: vec(G_A) = (B^T (x) I_m) vec(G_W), so Cov = (B^T (x) I)(B (x) I) = S_B (x) I_m.
check("V10a Cov[vec G_A] == S_B (x) I_m (exact, via vec identity)",
      np.abs(np.kron(B.T, np.eye(m)) @ np.kron(B, np.eye(m))
             - np.kron(SB, np.eye(m))).max())
Nmc = 40_000
vecs = np.array([(rng.standard_normal((m, n)) @ B).reshape(-1, order="F")
                 for _ in range(Nmc)])
Emp = vecs.T @ vecs / Nmc
mc_err = np.abs(Emp - np.kron(SB, np.eye(m))).max()
mc_tol = 6 * np.abs(np.kron(SB, np.eye(m))).max() / np.sqrt(Nmc)  # ~6 sigma
check("V10b Monte Carlo agreement (6-sigma band)", max(0.0, mc_err - mc_tol))

# ---------------------------------------------------------------- V13
# Cross-block obstruction, for f(A,B) = 0.5||AB^T - T||_F^2:
#   H_AA = S_B (x) I_m,   H_AB = (B^T (x) A) K_{n,r} + (I_r (x) R),  R = AB^T - T.
# (a) the analytic H_AB matches central differences of grad_A (exact for a
#     gradient quadratic in B, up to roundoff);
# (b) with joint probes, E[h_A h_A^T] = H_AA^2 + H_AB H_AB^T (exact identity);
# (c) under the gauge (A,B) -> (cA, B/c): ||H_AA|| ~ 1/c^2 while ||H_AB|| = O(1);
# (d) hence the joint-probe fit target ((H^2)_AA)^{-1/2} differs grossly from
#     the Newton metric (H_AA)^{-1} at imbalance -- sub-blocks do not commute
#     with the matrix absolute value.
T_tgt = rng.standard_normal((m, n))
Rres = A @ B.T - T_tgt
HAA = np.kron(SB, np.eye(m))
Kc2 = commutation(n, r).T                  # vec(dB) -> vec(dB^T)
HAB = np.kron(B.T, A) @ Kc2 + np.kron(np.eye(r), Rres)
eps_fd = 1e-4
dB_ = rng.standard_normal((n, r))
gA_fn = lambda A_, B_: (A_ @ B_.T - T_tgt) @ B_
fd = (gA_fn(A, B + eps_fd * dB_) - gA_fn(A, B - eps_fd * dB_)) / (2 * eps_fd)
check("V13a analytic H_AB matches central differences of grad_A",
      np.abs((HAB @ dB_.reshape(-1, order="F")).reshape(m, r, order="F")
             - fd).max() / max(1.0, np.abs(fd).max()))
Njp = 4000
acc = np.zeros((m * r, m * r))
for _ in range(Njp):
    vA_ = rng.standard_normal(m * r)
    vB_ = rng.standard_normal(n * r)
    hA_ = HAA @ vA_ + HAB @ vB_
    acc += np.outer(hA_, hA_)
acc /= Njp
exact_cov = HAA @ HAA + HAB @ HAB.T
check("V13b E[h_A h_A^T] == H_AA^2 + H_AB H_AB^T (MC, 6-sigma band)",
      max(0.0, np.abs(acc - exact_cov).max()
          - 6 * np.abs(exact_cov).max() / np.sqrt(Njp)))
ratios = []
for c_g in [1.0, 3.0, 9.0]:
    Ac_, Bc_ = A * c_g, B / c_g
    HAAc = np.kron(Bc_.T @ Bc_, np.eye(m))
    HABc = np.kron(Bc_.T, Ac_) @ Kc2 + np.kron(np.eye(r), Ac_ @ Bc_.T - T_tgt)
    ratios.append(np.linalg.norm(HABc) / np.linalg.norm(HAAc))
print(f"     V13c ||H_AB||/||H_AA|| at c=1,3,9: "
      f"{ratios[0]:.2f}, {ratios[1]:.2f}, {ratios[2]:.2f} (grows ~c^2)")
assert ratios[2] > 20 * ratios[0], "cross-block domination did not scale"
results.append(("V13c cross-block dominates diagonal ~c^2 under gauge", 0.0, True))
c_g = 9.0
Ac_, Bc_ = A * c_g, B / c_g
HAAc = np.kron(Bc_.T @ Bc_, np.eye(m))
HABc = np.kron(Bc_.T, Ac_) @ Kc2 + np.kron(np.eye(r), Ac_ @ Bc_.T - T_tgt)
joint_target = sym_pow(HAAc @ HAAc + HABc @ HABc.T, -0.5)
newton_target = sym_pow(HAAc, -1.0)
rel_gap = (np.linalg.norm(joint_target - newton_target)
           / np.linalg.norm(newton_target))
print(f"     V13d joint-probe fit target vs Newton metric at c=9: "
      f"relative gap {rel_gap:.3f} (order 1: different objects)")
assert rel_gap > 0.5
results.append(("V13d joint-probe target != Newton metric at imbalance", 0.0, True))

# ---------------------------------------------------------------- V14
# Mixed criterion (Newton pairs w.p. 1-lam, whitening pairs w.p. lam):
# (a) the criterion is linear in the pair distribution:
#     c_mix(P) = (1-lam) c_N(P) + lam c_W(P);
# (b) fixed point P_mix = ((1-lam) Sg_N + lam Sg_W)^{-1/2} solves the blended
#     Riccati equation P Sg_mix P = I;
# (c) equivariance continuum: at lam = 0 the transported fixed point solves
#     the transported equation exactly (Newton, GL); at lam = 1/2 it fails by
#     an O(1) margin (whitening admixture pins coordinates).
dmix = 6
Hm = np.cov(rng.standard_normal((dmix, 4 * dmix))) + 0.5 * np.eye(dmix)
Fm = np.cov(rng.standard_normal((dmix, 4 * dmix))) + 0.5 * np.eye(dmix)
Sg_N, Sg_W = Hm @ Hm, Fm
lam_mix = 0.5
Pt = np.cov(rng.standard_normal((dmix, 4 * dmix))) + 0.5 * np.eye(dmix)
cN = np.trace(Pt @ Sg_N) + np.trace(np.linalg.inv(Pt))
cW = np.trace(Pt @ Sg_W) + np.trace(np.linalg.inv(Pt))
Sg_mix = (1 - lam_mix) * Sg_N + lam_mix * Sg_W
c_mix = np.trace(Pt @ Sg_mix) + np.trace(np.linalg.inv(Pt))
check("V14a mixed criterion == (1-lam) c_N + lam c_W (linearity in pairs)",
      abs(c_mix - ((1 - lam_mix) * cN + lam_mix * cW)))
P_mix = sym_pow(Sg_mix, -0.5)
check("V14b P_mix = ((1-lam)Sg_N + lam Sg_W)^{-1/2} solves blended Riccati",
      np.abs(P_mix @ Sg_mix @ P_mix - np.eye(dmix)).max())
Tm = rng.standard_normal((dmix, dmix)) + 3 * np.eye(dmix)
Tin = np.linalg.inv(Tm)
# lam = 0 (pure Newton): transported fixed point solves transported equation
H_t = Tm.T @ Hm @ Tm                      # curvature transported as H' = T^T H T
P0_t = Tin @ np.linalg.inv(Hm) @ Tin.T    # transported Newton fixed point
check("V14c lam=0: transported Newton fixed point == fixed point of transported H",
      np.abs(P0_t - np.linalg.inv(H_t)).max())
# lam = 1/2: transported mixture fixed point FAILS the transported equation
Sg_mix_t = (1 - lam_mix) * (H_t @ H_t) + lam_mix * (Tm.T @ Fm @ Tm)
Pm_t = Tin @ P_mix @ Tin.T
resid = Pm_t @ Sg_mix_t @ Pm_t - np.eye(dmix)
gap14 = np.abs(resid).max()
print(f"     V14d lam=1/2 transported-mixture residual (should be O(1)): "
      f"{gap14:.3f}")
assert gap14 > 0.05
results.append(("V14d lam>0 mixture breaks GL transport (O(1) residual)",
                0.0, True))

# ---------------------------------------------------------------- V12
# Split weight decay expansion (paper Eq 20/51):
s = np.sqrt(1 - 0.3)
dA_, dB_ = rng.standard_normal((m, r)), rng.standard_normal((n, r))
W1 = (s * A + dA_ / s) @ (s * B + dB_ / s).T
W1_formula = s**2 * A @ B.T + A @ dB_.T + dA_ @ B.T + (1 / s**2) * dA_ @ dB_.T
check("V12 split weight-decay product expansion (paper Eq 51)",
      np.abs(W1 - W1_formula).max())

# ---------------------------------------------------------------- V15
# Geometric-mean (right-sided) form of LoRA-Muon (post Part 3), over 20 random
# 64x48 rank-8 instances, relative errors:
#   V15a  msign(G_A S_B^{-1/2}) S_B^{-1/2} == G_A P_#,  P_# = S_B^{-1} # M_A^{-1}
#   V15b  Riccati residual  P_# M_A P_# == S_B^{-1}
#   V15c  gauge transport: (A,B)->(AR, BR^{-T}) gives P_# -> R^T P_# R and
#         dA -> dA R (R a random well-conditioned non-orthogonal matrix)
def geo_mean(X, Y):
    Xh, Xih = sym_pow(X, 0.5), sym_pow(X, -0.5)
    return Xh @ sym_pow(Xih @ Y @ Xih, 0.5) @ Xh


def relerr(X, Y):
    return np.linalg.norm(X - Y) / np.linalg.norm(Y)


e15a = e15b = e15c = 0.0
for _ in range(20):
    mm, nn, rr = 64, 48, 8
    A15 = rng.standard_normal((mm, rr))
    B15 = rng.standard_normal((nn, rr))
    G15 = rng.standard_normal((mm, nn))
    GA15 = G15 @ B15
    SB15 = B15.T @ B15
    MA15 = GA15.T @ GA15
    SBih15 = sym_pow(SB15, -0.5)
    P15 = geo_mean(np.linalg.inv(SB15), np.linalg.inv(MA15))
    dA_muon = msign(GA15 @ SBih15) @ SBih15
    e15a = max(e15a, relerr(GA15 @ P15, dA_muon))
    e15b = max(e15b, relerr(P15 @ MA15 @ P15, np.linalg.inv(SB15)))
    R15 = np.eye(rr) + 0.5 * rng.standard_normal((rr, rr))
    A2, B2 = A15 @ R15, B15 @ np.linalg.inv(R15).T
    GA2 = G15 @ B2                        # G_W is gauge invariant
    SB2, MA2 = B2.T @ B2, GA2.T @ GA2
    P2 = geo_mean(np.linalg.inv(SB2), np.linalg.inv(MA2))
    e15c = max(e15c, relerr(P2, R15.T @ P15 @ R15),
               relerr(GA2 @ P2, dA_muon @ R15))
check("V15a LoRA-Muon dA == G_A (S_B^-1 # M_A^-1)  [rel, 20x 64x48 r=8]", e15a)
check("V15b geometric mean solves P M_A P == S_B^-1  [rel]", e15b)
check("V15c gauge transport P_# -> R^T P_# R, dA -> dA R  [rel]", e15c)

# ---------------------------------------------------------------- summary
print()
nfail = sum(1 for *_ , ok in results if not ok)
print(f"{len(results) - nfail}/{len(results)} checks passed")
raise SystemExit(1 if nfail else 0)
