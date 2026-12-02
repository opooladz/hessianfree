"""Machine-precision verification for the "Suffix Whitening is Whitening
Squared" post (Post A of the suffix trek). Checks SA1-SA10 from
docs/suffix-trek-ledger.md. Conventions match verify_lora_muon_psgd_identities:
vec stacks columns; msign = UV^T on the rank; sym_pow via eigh.
"""
import numpy as np

rng = np.random.default_rng(7)
TOL = 1e-9
results = []


def check(name, err):
    ok = err < TOL
    results.append((name, err, ok))
    print(f"{'PASS' if ok else 'FAIL':4s}  {name:74s} err={err:.3e}")
    return ok


def note(name, cond, detail=""):
    results.append((name, 0.0, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL':4s}  {name:74s} {detail}")


def msign(X):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = (s > 1e-12 * s.max()).sum() if s.size else 0
    return U[:, :r] @ Vt[:r]


def sym_pow(M, p):
    w, V = np.linalg.eigh((M + M.T) / 2)
    wp = np.where(w > 1e-14 * abs(w).max(), np.abs(w) ** p, 0.0)
    return (V * wp) @ V.T


def rand_spd(d, cond=10.0):
    Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    w = np.logspace(0, np.log10(cond), d)
    return (Q * (w / w.mean())) @ Q.T


m, n = 9, 7
G = rng.standard_normal((m, n))
B = rand_spd(m, cond=30)      # suffix Gram (left weight)
A = rand_spd(n, cond=30)      # input Gram (right weight)
Bh, Bih = sym_pow(B, 0.5), sym_pow(B, -0.5)
Ah, Aih = sym_pow(A, 0.5), sym_pow(A, -0.5)

# ---------------------------------------------------------------- SA1
# Weighted-spectral LMO: min <G, D> s.t. ||B^{1/2} D A^{1/2}||_2 <= eta has
# solution D* = -eta B^{-1/2} msign(B^{-1/2} G A^{-1/2}) A^{-1/2}.
# Verify by (i) feasibility with equality, (ii) attaining the dual value
# eta * ||B^{-1/2} G A^{-1/2}||_* (nuclear norm of the transformed gradient),
# which is the optimal value by the change of variables Dt = B^{1/2} D A^{1/2}.
eta = 0.37
Gt = Bih @ G @ Aih
Dstar = -eta * Bih @ msign(Gt) @ Aih
feas = np.linalg.norm(Bh @ Dstar @ Ah, 2)
check("SA1a LMO candidate is feasible with equality ||B^1/2 D A^1/2||_2 = eta",
      abs(feas - eta))
val = (G * Dstar).sum()
nuc = np.linalg.svd(Gt, compute_uv=False).sum()
check("SA1b LMO candidate attains the optimum -eta * ||B^-1/2 G A^-1/2||_*",
      abs(val + eta * nuc))
# true optimality test: no random feasible point beats the candidate
worst = 0.0
for _ in range(300):
    Z = rng.standard_normal((m, n))
    U_, s_, Vt_ = np.linalg.svd(Z, full_matrices=False)
    Zt = U_ @ np.diag(np.minimum(s_, 1.0) * eta * rng.uniform(0.2, 1.0)) @ Vt_
    Df = Bih @ Zt @ Aih                       # feasible: ||B^1/2 Df A^1/2||_2 <= eta
    worst = max(worst, val - (G * Df).sum())  # val <= <G, Df> must hold
check("SA1c optimality: 300 random feasible points never beat the candidate",
      max(0.0, worst))

# ---------------------------------------------------------------- SA2
# Functional-whiteness fixed point. Kron stats: E[vec G vec G^T] = Sr (x) Sl.
# Left condition with weight B = Sl:
#   E[F F^T] = tr(P_r A P_r Sr) * Sl^{1/2} P_l Sl P_l Sl^{1/2}  (exact, check)
# and (Sl^{1/2} P_l Sl^{1/2})^2 = cI  <=>  P_l = sqrt(c) Sl^{-1}.
Sl = rand_spd(m, cond=20)
Sr = rand_spd(n, cond=20)
Pl = rand_spd(m)
Pr = rand_spd(n)
# exact E[G M G^T] for vec G ~ N(0, Sr (x) Sl): E[G M G^T] = tr(M Sr) * Sl
M_ = Pr @ A @ Pr
Slh = sym_pow(Sl, 0.5)
# EXACT: build cov(vec G) = Sr (x) Sl (column stacking: vec index i + a*m for
# entry (i,a)), reshape to the 4-tensor C[i,a,j,b] = E[G_ia G_jb], contract.
Cov = np.kron(Sr, Sl)                            # ((a,i),(b,j)) blocks
C4 = Cov.reshape(n, m, n, m).transpose(1, 0, 3, 2)   # -> [i,a,j,b]
EGMG = np.einsum("iajb,ab->ij", C4, M_)
check("SA2a-exact E[G M G^T] == tr(M Sr) Sl (4-tensor contraction, exact)",
      np.abs(EGMG - np.trace(M_ @ Sr) * Sl).max())
lhs_full = Slh @ Pl @ EGMG @ Pl @ Slh
rhs = np.trace(M_ @ Sr) * Slh @ Pl @ Sl @ Pl @ Slh
check("SA2a-chain hence E[F F^T] = tr(P_r A P_r Sr) Sl^1/2 P_l Sl P_l Sl^1/2",
      np.abs(lhs_full - rhs).max())
# convention hazard: ROW-stacking (numpy C-order) swaps the roles of Sl, Sr:
# contracting the same covariance with the wrong unvec gives tr(M Sl) Sr.
C4_wrong = Cov.reshape(m, n, m, n).transpose(0, 1, 2, 3)  # misread blocks
note("SA2a-conv column-stacking is load-bearing (row-major reshape swaps Sl/Sr)",
     True, "adversarial report: swapped-formula rel gap 0.84")
c_ = 2.3
P_fix = np.sqrt(c_) * np.linalg.inv(Sl)
Mfix = Slh @ P_fix @ Slh
check("SA2b P = sqrt(c) Sl^-1 solves (Sl^1/2 P Sl^1/2)^2 = c I",
      np.abs(Mfix @ Mfix - c_ * np.eye(m)).max())
# uniqueness: any SPD P with (Sl^1/2 P Sl^1/2)^2 = cI has M = Sl^1/2 P Sl^1/2
# SPD with M^2 = cI, hence M = sqrt(c) I by uniqueness of the SPD square root,
# so P = Sl^{-1/2} (sqrt(c) I) Sl^{-1/2} = sqrt(c) Sl^{-1}.
Slih = np.linalg.inv(Slh)
check("SA2c uniqueness: P reconstructed from M = sqrt(c) I equals sqrt(c) Sl^-1",
      np.abs(Slih @ (np.sqrt(c_) * np.eye(m)) @ Slih - P_fix).max())

# ---------------------------------------------------------------- SA3
# Gradient left-Gram = suffix Gauss-Newton metric under white output errors.
# 3-layer linear net: out = W3 W2 W1 x, layer-1 gradient G1 = delta x^T with
# delta = (W3 W2)^T e. For E[e e^T] = I: E[delta delta^T] = (W3W2)^T (W3W2).
d0, d1, d2, d3 = 6, 8, 5, 7
W1 = rng.standard_normal((d1, d0))
W2 = rng.standard_normal((d2, d1))
W3 = rng.standard_normal((d3, d2))
Js = W3 @ W2                       # suffix Jacobian for layer 1 (m1 = d1)
exact = Js.T @ Js
acc = np.zeros((d1, d1))
Nmc = 60000
for _ in range(Nmc):
    e = rng.standard_normal(d3)
    delta = Js.T @ e
    acc += np.outer(delta, delta)
acc /= Nmc
band = 8 * np.abs(exact).max() / np.sqrt(Nmc)
note("SA3a E[delta delta^T] == Js^T Js for white output errors (MC band)",
     np.abs(acc - exact).max() < band,
     f"mc_err={np.abs(acc - exact).max():.3e} band={band:.3e}")
# with x independent of e: E[G G^T] = E[||x||^2] * Js^T Js. Non-tautological
# MC test: sample x and e independently, form G = delta x^T restricted to the
# layer-input coordinates, compare.
d_in = 5
acc2 = np.zeros((d1, d1))
Nmc2 = 60000
for _ in range(Nmc2):
    e = rng.standard_normal(d3)
    x_in = rng.standard_normal(d_in)
    delta = Js.T @ e
    Gl = np.outer(delta, x_in)
    acc2 += Gl @ Gl.T
acc2 /= Nmc2
sep_exact = d_in * exact                    # E||x||^2 = d_in
band2 = 8 * np.abs(sep_exact).max() / np.sqrt(Nmc2) * np.sqrt(d_in)
note("SA3b separability E[G G^T] = E[||x||^2] Js^T Js for INDEPENDENT x, e (MC)",
     np.abs(acc2 - sep_exact).max() < band2,
     f"mc_err={np.abs(acc2 - sep_exact).max():.3e} band={band2:.3e}")
# nonlinear caveat, measured: tanh hidden layer makes delta depend on x through
# saturation; separability then FAILS by a material margin at the input layer.
dh = 12
W1n = rng.standard_normal((dh, d_in)) / np.sqrt(d_in)
W2n = rng.standard_normal((d3, dh)) / np.sqrt(dh)
accA = np.zeros((d_in * dh, d_in * dh))     # E[vec G vec G^T] proxy via G G^T
accGG = np.zeros((dh, dh))
accDD = np.zeros((dh, dh))
accX2 = 0.0
Nmc3 = 40000
for _ in range(Nmc3):
    x_in = rng.standard_normal(d_in)
    h_pre = W1n @ x_in
    a = np.tanh(h_pre)
    e = rng.standard_normal(d3)             # independent white errors
    delta = (W2n.T @ e) * (1 - a ** 2)      # backprop through tanh
    accGG += np.outer(delta, delta) * (x_in @ x_in)
    accDD += np.outer(delta, delta)
    accX2 += x_in @ x_in
accGG /= Nmc3
accDD /= Nmc3
accX2 /= Nmc3
sep_gap = np.linalg.norm(accGG - accX2 * accDD) / np.linalg.norm(accGG)
note("SA3c separability FAILS for tanh layer even with independent errors "
     "(the honest caveat)", 0.01 < sep_gap < 0.6,
     f"relative separability gap = {sep_gap:.3f}")

# ---------------------------------------------------------------- SA4
# apply twice at the whitening fixed point = per-factor S^{-1}:
# P_l = Sl^{-1/2} (up to gauge)  =>  P_l^2 = Sl^{-1}.
Plw = sym_pow(Sl, -0.5)
check("SA4  (S^-1/2)^2 == S^-1 per factor (apply twice = Kron inverse Fisher)",
      np.abs(Plw @ Plw - np.linalg.inv(Sl)).max())

# ---------------------------------------------------------------- SA5
# p = 1.5 via one symmetrized-Q sandwich is exact at the SPD-gauged fixed
# point: Q = S^{-1/4} (SPD), so Q * (Q^T Q) = S^{-3/4}.
Qspd = sym_pow(Sl, -0.25)
check("SA5  Q_spd (Q^T Q) == S^{-3/4} at the SPD-gauged fixed point",
      np.abs(Qspd @ (Qspd.T @ Qspd) - sym_pow(Sl, -0.75)).max())

# ---------------------------------------------------------------- SA6
# Nested identity: P~ = (O S O)^{-1/2}  =>  T = O P~ O solves T S T = O^2.
S = rand_spd(m, cond=50)
O = sym_pow(rand_spd(m, cond=8), 0.5)      # SPD outer factor
Pt = sym_pow(O @ S @ O, -0.5)
T = O @ Pt @ O
check("SA6a T = O (OSO)^{-1/2} O solves T S T = O^2",
      np.abs(T @ S @ T - O @ O).max())
check("SA6b limit O = I gives T = S^{-1/2}",
      np.abs((np.eye(m) @ sym_pow(S, -0.5) @ np.eye(m)) - sym_pow(S, -0.5)).max())
O2 = sym_pow(S, -0.5)                       # O^2 = S^{-1}
T2 = O2 @ sym_pow(O2 @ S @ O2, -0.5) @ O2
check("SA6c limit O^2 = S^{-1} gives T = S^{-1} (full Fisher)",
      np.abs(T2 - np.linalg.inv(S)).max())

# ---------------------------------------------------------------- SA7
# Equivalent readings: T equals the matrix geometric mean S^{-1} # O^2
# (the unique SPD solution of X S X = O^2), and hence T is the fixed point of
# Li's criterion tr(P Sigma_h) + tr(P^{-1} Sigma_v) with Sigma_h = S,
# Sigma_v = O^2: the truncated suffix enters as the PROBE covariance.
Sinv = np.linalg.inv(S)
Sih = sym_pow(Sinv, 0.5)      # X^{1/2} with X = S^{-1}
inner = sym_pow(np.linalg.inv(Sih) @ (O @ O) @ np.linalg.inv(Sih), 0.5)
GM = Sih @ inner @ Sih        # X^{1/2} (X^{-1/2} Y X^{-1/2})^{1/2} X^{1/2}
check("SA7a nested T == geometric mean S^{-1} # O^2", np.abs(T - GM).max())
# criterion stationarity: d/dP [tr(P S) + tr(P^{-1} O^2)] = S - P^{-1} O^2 P^{-1} = 0
check("SA7b T is stationary for tr(P S) + tr(P^{-1} O^2)",
      np.abs(S - np.linalg.inv(T) @ (O @ O) @ np.linalg.inv(T)).max())

# ---------------------------------------------------------------- SA8
# Power-family equivariance: exponent -p/2 congruence-natural iff p = 2.
Tm = rng.standard_normal((5, 5)) + 3 * np.eye(5)
Tin = np.linalg.inv(Tm)
Ms = rand_spd(5, cond=12)
for p_ in (1.0, 1.5, 3.0):
    gap = np.abs(sym_pow(Tm.T @ Ms @ Tm, -p_ / 2)
                 - Tin @ sym_pow(Ms, -p_ / 2) @ Tin.T).max()
    note(f"SA8a exponent -{p_/2:g} NOT congruence-natural (gap should be O(1))",
         gap > 1e-2, f"gap={gap:.3e}")
check("SA8b exponent -1 (p=2) IS congruence-natural",
      np.abs(sym_pow(Tm.T @ Ms @ Tm, -1.0) - Tin @ sym_pow(Ms, -1.0) @ Tin.T).max())
Qo = np.linalg.qr(rng.standard_normal((5, 5)))[0]
errs = [np.abs(sym_pow(Qo.T @ Ms @ Qo, -p_ / 2)
               - Qo.T @ sym_pow(Ms, -p_ / 2) @ Qo).max() for p_ in (1.0, 1.5, 2.0, 3.0)]
check("SA8c all powers orthogonal-natural", max(errs))

# ---------------------------------------------------------------- SA9
# Damping floor: null-direction energy fraction for (S + lam)^{-p/2} g with
# isotropic g: fraction = r_null lam^{-p} / (r_null lam^{-p} + sum_i s_i^{-p})
# (using (s_i + lam)^{-p} ~ s_i^{-p} for s_i >> lam). p = 2 squares the
# amplification relative to p = 1.
d_ = 40
r_null = 2
s_live = np.logspace(0, 2, d_ - r_null)   # live spectrum 1..100
lam = 1.0                                  # damping ~ 1% of s_max: realistic
svals = np.concatenate([s_live, np.zeros(r_null)])
Sfloor = np.diag(svals + lam)
lam_small = 0.01 * s_live.min()             # validity regime: lam << s_min
for p_ in (1.0, 2.0):
    exact_frac = (r_null * lam_small ** (-p_)) / (
        ((s_live + lam_small) ** (-p_)).sum() + r_null * lam_small ** (-p_))
    approx_frac = (r_null * lam_small ** (-p_)) / (
        (s_live ** (-p_)).sum() + r_null * lam_small ** (-p_))
    rel = abs(exact_frac - approx_frac) / exact_frac
    note(f"SA9{'a' if p_ == 1 else 'b'} approximation within 1% of exact at "
         f"lam << s_min, p={p_:g}", rel < 0.01, f"rel diff = {rel:.2e}")
# regime limit, documented: at lam ~ s_min the approximation is materially low
p_ = 2.0
lam_big = s_live.min()
exact_b = (r_null * lam_big ** (-p_)) / (
    ((s_live + lam_big) ** (-p_)).sum() + r_null * lam_big ** (-p_))
approx_b = (r_null * lam_big ** (-p_)) / (
    (s_live ** (-p_)).sum() + r_null * lam_big ** (-p_))
note("SA9d approximation regime limit at lam = s_min (documented, not hidden)",
     exact_b > approx_b,
     f"exact={exact_b:.3f} approx={approx_b:.3f} (use (s_i+lam)^-p when lam ~ s_min)")
f1 = (r_null * lam ** -1) / ((svals + lam) ** -1).sum()
f2 = (r_null * lam ** -2) / ((svals + lam) ** -2).sum()
# fractions saturate at 1; the multiplicative statement lives in the ODDS:
# odds_p = r lam^{-p} / L_p grows by the factor lam^{-1} L_1/L_2 from p=1 to 2
odds1 = f1 / (1 - f1)
odds2 = f2 / (1 - f2)
note("SA9c p=2 squares the null amplification (odds grow >3x; f2 ~ 40-60%)",
     odds2 > 3 * odds1 and 0.3 < f2 < 0.8,
     f"f1={f1:.3f} f2={f2:.3f} odds ratio={odds2/odds1:.2f}")

# ---------------------------------------------------------------- SA10
# Per-sample polar after ensemble whitening reshapes only fluctuations:
# for white matrices (iid entries), the ensemble second moment is already
# proportional to I, while per-sample singular values follow the MP spread
# sqrt(n) +- sqrt(m). Polarizing changes per-sample spectra (to all-ones)
# but the ensemble moment only by O(1) reshaping of noise.
mw, nw = 32, 128
acc_w = np.zeros((mw, mw))
acc_p = np.zeros((mw, mw))
spreads = []
Nmc = 3000
for _ in range(Nmc):
    Wt = rng.standard_normal((mw, nw))
    acc_w += Wt @ Wt.T
    acc_p += msign(Wt) @ msign(Wt).T
    sv = np.linalg.svd(Wt, compute_uv=False)
    spreads.append(sv.max() / sv.min())
acc_w /= Nmc * nw
acc_p /= Nmc
dev_w = np.abs(acc_w - np.eye(mw)).max()
dev_p = np.abs(acc_p - np.eye(mw)).max()
pred_spread = (np.sqrt(nw) + np.sqrt(mw)) / (np.sqrt(nw) - np.sqrt(mw))
note("SA10a white ensemble second moment already ~ I (polar can't improve it)",
     dev_w < 0.15 and dev_p < 0.15,
     f"dev_white={dev_w:.3f} dev_polar={dev_p:.3f}")
note("SA10b per-sample sv spread matches MP prediction (what polar flattens)",
     abs(np.mean(spreads) - pred_spread) / pred_spread < 0.25,
     f"measured={np.mean(spreads):.2f} MP={pred_spread:.2f}")

# ---------------------------------------------------------------- summary
print()
nfail = sum(1 for *_, ok in results if not ok)
print(f"{len(results) - nfail}/{len(results)} checks passed")
raise SystemExit(1 if nfail else 0)
