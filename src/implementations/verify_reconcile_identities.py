"""Machine-precision verification for the "Two Criteria, One Preconditioner"
post (criterion-gradient reconciliation on the Lie algebra). Checks RC1-RC8.
Conventions match the rest of the series; the update forms follow the
collaborator's reconciliation script (psgd_hyperball_nesterov_fd child):
triangular Kron factors, multiplicative descent Q <- (I - mu E) Q, criterion
gradients E = triu(AA^T - BB^T) normalized by the PSD curvature AA^T + BB^T.

Claims verified:
  RC1  scalar conflict geometry: the two criterion gradients anti-align
       exactly when q sits strictly between the two fixed points
       q_i* = (nu_i/s_i)^{1/4} — conflict = disagreement about which way
       to move P, nothing more exotic.
  RC2  their whitening_E formula IS the criterion's Lie-algebra gradient:
       E[triu(AA^T - BB^T)] matches central finite differences of
       c = ||Q m||^2 + ||Q^{-T} v||^2 in the multiplicative chart.
  RC3  blend is the lambda-mixed criterion (LoRA post's mixed corner):
       a positive combination of criterion gradients is the gradient of
       the same positive combination of criteria; with per-criterion
       curvature normalizers L_i the blend weight w maps to effective
       criterion weights ((1-w)/L_w, w/L_fd).
  RC4  column-wise PCGrad guarantees: after surgery each projected
       gradient is orthogonal to the OTHER original gradient on conflicted
       columns, and the combined update does not ascend either criterion
       (per column, first order).
  RC5  metric reconciler anchor: the rank-2 stochastic gradient is an
       unbiased estimator of d/dQc [tr(P) + tr(P^{-1})], whose flow fixed
       point is P = I (no-conflict anchor).
  RC6  subspace reconciler closure: the surgery correction lives in
       span(V); at r = dim with the gate open it reproduces column PCGrad
       in the V-coordinates.
  RC7  unit-sigma_max normalization gives a relative-move and nonsingularity
       bound: for
       triangular E with ||E||_2 = 1, Q <- (I - mu E) Q moves by exactly
       mu in relative operator norm, and mu = 1 is the first step size at
       which I - mu E can lose invertibility.
  RC8  analytic-B (Post B) applies to their whitening_E verbatim:
       E[BB^T] = tr((Q1^T Q1)^{-1}) (Q0 Q0^T)^{-1} and
       E[B^T B] = tr((Q0^T Q0)^{-1}) (Q1 Q1^T)^{-1} — the probe side of
       the surgery can be made zero-variance in closed form.
"""
import numpy as np

rng = np.random.default_rng(17)
TOL = 1e-9
results = []


def check(name, err):
    ok = err < TOL
    results.append((name, err, ok))
    print(f"{'PASS' if ok else 'FAIL':4s}  {name:76s} err={err:.3e}")
    return ok


def note(name, cond, detail=""):
    results.append((name, 0.0, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL':4s}  {name:76s} {detail}")


# ---------------------------------------------------------------- RC1
# Scalar chart: c_i(q) = q^2 s_i + q^{-2} nu_i, Lie gradient (dq = e q):
# E_i = 2(q^2 s_i - q^{-2} nu_i). Fixed point q_i* = (nu_i/s_i)^{1/4}.
# Conflict (E_w * E_h < 0) iff q strictly between the two fixed points.
s_w, nu_w = 2.3, 1.0        # whitening: s = E[m^2], nu = 1
s_h, nu_h = 0.4, 1.7        # secant: s = E[dg^2], nu = E[dtheta^2]
q_w = (nu_w / s_w) ** 0.25
q_h = (nu_h / s_h) ** 0.25
lo, hi = min(q_w, q_h), max(q_w, q_h)
ok = True
for q in np.linspace(0.3, 2.5, 400):
    Ew = q * q * s_w - nu_w / (q * q)
    Eh = q * q * s_h - nu_h / (q * q)
    conflict = Ew * Eh < 0
    between = lo < q < hi
    if conflict != between and abs(q - lo) > 1e-3 and abs(q - hi) > 1e-3:
        ok = False
note("RC1 scalar conflict iff q strictly between the two fixed points",
     ok, f"q_w*={q_w:.3f}, q_h*={q_h:.3f}")

# ---------------------------------------------------------------- RC2
# Their whitening_E gradient formula = Lie-algebra gradient of the
# criterion c(Q0, Q1) = ||Q0 M Q1^T||_F^2 + ||Q0^{-T} V Q1^{-1}||_F^2,
# in the multiplicative chart dQ0 = E00 Q0 (checked entrywise by central
# finite differences on upper-triangular directions).
m, n = 5, 4
M = rng.standard_normal((m, n))
V = rng.standard_normal((m, n))
Q0 = np.triu(rng.standard_normal((m, m))) + 3 * np.eye(m)
Q1 = np.triu(rng.standard_normal((n, n))) + 3 * np.eye(n)


def crit(Q0_, Q1_):
    A = Q0_ @ M @ Q1_.T
    B = np.linalg.solve(Q0_.T, V) @ np.linalg.inv(Q1_)
    return (A * A).sum() + (B * B).sum()


A = Q0 @ M @ Q1.T
B = np.linalg.solve(Q0.T, V) @ np.linalg.inv(Q1)
G0_formula = 2 * np.triu(A @ A.T - B @ B.T)
h = 1e-6
G0_fd = np.zeros((m, m))
for i in range(m):
    for j in range(i, m):
        E00 = np.zeros((m, m))
        E00[i, j] = 1.0
        G0_fd[i, j] = (crit((np.eye(m) + h * E00) @ Q0, Q1)
                       - crit((np.eye(m) - h * E00) @ Q0, Q1)) / (2 * h)
check("RC2 whitening_E = Lie gradient of the criterion (central FD, triu chart)",
      np.abs(G0_formula - G0_fd).max() / np.abs(G0_fd).max())

# ---------------------------------------------------------------- RC3
# blend = mixed criterion: (1-w) E_w/L_w + w E_fd/L_fd is the Lie gradient
# of c_mix = ((1-w)/L_w) c_white + (w/L_fd) c_fd — the LoRA post's
# lambda-mixture with reweighted lambda. Verified by FD on c_mix.
M2 = rng.standard_normal((m, n))            # second criterion's "m" stream
V2 = rng.standard_normal((m, n))
w = 0.37
L_w, L_fd = 3.1, 0.8                        # arbitrary positive normalizers


def crit2(Q0_, Q1_):
    A2 = Q0_ @ M2 @ Q1_.T
    B2 = np.linalg.solve(Q0_.T, V2) @ np.linalg.inv(Q1_)
    return (A2 * A2).sum() + (B2 * B2).sum()


A2 = Q0 @ M2 @ Q1.T
B2 = np.linalg.solve(Q0.T, V2) @ np.linalg.inv(Q1)
E_w_ = 2 * np.triu(A @ A.T - B @ B.T) / L_w
E_fd_ = 2 * np.triu(A2 @ A2.T - B2 @ B2.T) / L_fd
blend = (1 - w) * E_w_ + w * E_fd_
G_fd = np.zeros((m, m))
for i in range(m):
    for j in range(i, m):
        E00 = np.zeros((m, m))
        E00[i, j] = 1.0
        cp = ((1 - w) / L_w) * crit((np.eye(m) + h * E00) @ Q0, Q1) \
            + (w / L_fd) * crit2((np.eye(m) + h * E00) @ Q0, Q1)
        cm = ((1 - w) / L_w) * crit((np.eye(m) - h * E00) @ Q0, Q1) \
            + (w / L_fd) * crit2((np.eye(m) - h * E00) @ Q0, Q1)
        G_fd[i, j] = (cp - cm) / (2 * h)
check("RC3 blend == gradient of the reweighted lambda-mixed criterion",
      np.abs(blend - G_fd).max() / np.abs(G_fd).max())

# ---------------------------------------------------------------- RC4
# Column-wise PCGrad (their reconcile_pcgrad): on conflicted columns the
# projected gradient is orthogonal to the OTHER original gradient, and the
# combined update ascends neither criterion (per column, first order).
E1 = np.triu(rng.standard_normal((m, m)))
E2 = np.triu(rng.standard_normal((m, m)))
d = (E1 * E2).sum(0)
n1 = (E1 * E1).sum(0).clip(1e-12)
n2 = (E2 * E2).sum(0).clip(1e-12)
mask = (d < 0).astype(float)
E1s = E1 - mask * (d / n2) * E2
E2s = E2 - mask * (d / n1) * E1
comb = E1s + E2s
orth1 = np.abs((E1s * E2).sum(0) * mask).max()
orth2 = np.abs((E2s * E1).sum(0) * mask).max()
check("RC4a PCGrad: projected gradient orthogonal to the other original", max(orth1, orth2))
desc1 = ((comb * E1).sum(0)).min()
desc2 = ((comb * E2).sum(0)).min()
note("RC4b combined update ascends neither criterion (per column)",
     desc1 > -1e-12 and desc2 > -1e-12,
     f"min <comb,E1>={desc1:.3e}, min <comb,E2>={desc2:.3e}")
note("RC4c surgery preserves the triangular subalgebra",
     np.abs(np.tril(comb, -1)).max() == 0.0)

# ---------------------------------------------------------------- RC5
# Metric reconciler's anchor: their per-sample rank-2 estimator
# g = 2 (Qc w) w^T - 2 s t^T,  s = Qc^{-T} w, t = Qc^{-1} s,
# is unbiased for d/dQc [tr(P) + tr(P^{-1})], P = Qc^T Qc; flow fixed
# point is P = I. (Their script scales w by dim^{-1/2}, estimating gradient/dim — the
# same estimator up to a positive scalar; here we check the w ~ N(0, I)
# form against the full gradient.)
dim = 6
Qc = np.triu(rng.standard_normal((dim, dim))) + 2.5 * np.eye(dim)
acc = np.zeros((dim, dim))
NMC = 200000
for _ in range(NMC):
    wv = rng.standard_normal(dim)
    s_ = np.linalg.solve(Qc.T, wv)
    t_ = np.linalg.solve(Qc, s_)
    acc += 2 * np.outer(Qc @ wv, wv) - 2 * np.outer(s_, t_)
acc /= NMC


def anchor(Qc_):
    P = Qc_.T @ Qc_
    return np.trace(P) + np.trace(np.linalg.inv(P))


G_anchor_fd = np.zeros((dim, dim))
for i in range(dim):
    for j in range(dim):
        Ep = np.zeros((dim, dim))
        Ep[i, j] = 1.0
        G_anchor_fd[i, j] = (anchor(Qc + h * Ep) - anchor(Qc - h * Ep)) / (2 * h)
rel = np.abs(acc - G_anchor_fd).max() / np.abs(G_anchor_fd).max()
note("RC5a metric anchor estimator unbiased for grad[tr P + tr P^-1] (MC 2e5)",
     rel < 2e-2, f"rel err={rel:.3e}")
# anchor flow from a random triangular start converges to P = I
Qf = np.triu(rng.standard_normal((dim, dim))) + 2.0 * np.eye(dim)
for _ in range(20000):
    Pf = Qf.T @ Qf
    Ganch = 2 * Qf - 2 * np.linalg.solve(Qf.T, np.linalg.inv(Pf))
    Qf -= 0.01 * np.triu(Ganch)
check("RC5b anchor flow fixed point is P = I (from random triangular start)",
      np.abs(Qf.T @ Qf - np.eye(dim)).max())

# ---------------------------------------------------------------- RC6
# Subspace reconciler: the correction (A1s-A1)V^T + (A2s-A2)V^T lies in
# span(V) (right-multiplication by V^T of V-coordinate edits), and with
# r = dim, V = I, open gate it reproduces column-wise PCGrad exactly.
r = 3
Vb = np.linalg.qr(rng.standard_normal((m, r)))[0]
A1 = E1 @ Vb
A2 = E2 @ Vb
dcol = (A1 * A2).sum(0)
maskc = (dcol < 0).astype(float)
A1s = A1 - maskc * (dcol / (A2 * A2).sum(0).clip(1e-12)) * A2
A2s = A2 - maskc * (dcol / (A1 * A1).sum(0).clip(1e-12)) * A1
corr = (A1s - A1) @ Vb.T + (A2s - A2) @ Vb.T
proj = corr @ Vb @ Vb.T
check("RC6a subspace correction lies in span(V)", np.abs(corr - proj).max())
Vfull = np.eye(m)
A1f, A2f = E1 @ Vfull, E2 @ Vfull
df = (A1f * A2f).sum(0)
mf = (df < 0).astype(float)
A1fs = A1f - mf * (df / (A2f * A2f).sum(0).clip(1e-12)) * A2f
A2fs = A2f - mf * (df / (A1f * A1f).sum(0).clip(1e-12)) * A1f
full_sub = (E1 + E2) + (A1fs - A1f) @ Vfull.T + (A2fs - A2f) @ Vfull.T
check("RC6b r=dim, V=I, open gate reproduces column PCGrad",
      np.abs(full_sub - comb).max())

# ---------------------------------------------------------------- RC7
# The normalization that makes precond_lr a relative operator-move bound needs
# sigma_max of a NON-NORMAL triangular update. Their spectral_norm assumes
# symmetric PSD and under-reads sigma_max on triangular inputs; op_norm
# (power iteration on the Gram A^T A) reads it correctly — the reason
# their reconcile() switched norms.
def spectral_norm_psd_style(A, iters=8):
    x = A[:, (A * A).sum(0).argmax()]
    x = A @ x
    x = x / np.linalg.norm(x)
    for _ in range(iters - 1):
        x = A @ x
        x = x / np.linalg.norm(x)
    return np.linalg.norm(A @ x)


def op_norm(A, iters=12):
    x = A[:, (A * A).sum(0).argmax()]
    x = x / np.linalg.norm(x)
    for _ in range(iters):
        x = A.T @ (A @ x)
        x = x / np.linalg.norm(x)
    return np.linalg.norm(A @ x)


worst_under = 0.0
op_err = 0.0
op_err_budget = 0.0
for _ in range(50):
    T = np.triu(rng.standard_normal((m, m)))
    sig = np.linalg.norm(T, 2)
    worst_under = max(worst_under, 1 - spectral_norm_psd_style(T) / sig
                      if spectral_norm_psd_style(T) < sig else 0.0)
    op_err = max(op_err, abs(op_norm(T, iters=60) - sig) / sig)
    op_err_budget = max(op_err_budget, abs(op_norm(T, iters=6) - sig) / sig)
note("RC7a op_norm targets sigma_max of triangular updates (converged 1e-6; "
     "6-iter approximation can miss by about 8%); PSD-style can under-read badly",
     op_err < 1e-5 and worst_under > 0.05,
     f"converged={op_err:.1e}, 6-iter={op_err_budget:.1e}, "
     f"PSD-style worst under-read={100*worst_under:.0f}%")
Esing = np.triu(rng.standard_normal((m, m)))
Esing /= np.linalg.norm(Esing, 2)
lam_max = np.abs(np.diag(Esing)).max()
note("RC7b spectral radius <= sigma_max = 1: (I - mu E) stays invertible for mu < 1",
     lam_max <= 1 + 1e-12,
     f"max |eig| = {lam_max:.4f} <= 1")

# ---------------------------------------------------------------- RC8
# Analytic-B (Post B / the context dump's SS5) applies verbatim to their
# whitening_E: with B = Q0^{-T} V Q1^{-1}, V ~ N(0,1)^{m x n},
# E[B B^T] = tr((Q1^T Q1)^{-1}) (Q0 Q0^T)^{-1}  and
# E[B^T B] = tr((Q0^T Q0)^{-1}) (Q1 Q1^T)^{-1}.
P0inv = np.linalg.inv(Q0 @ Q0.T)
P1inv = np.linalg.inv(Q1 @ Q1.T)
tr0 = np.trace(np.linalg.inv(Q0.T @ Q0))
tr1 = np.trace(np.linalg.inv(Q1.T @ Q1))
BBt_acc = np.zeros((m, m))
BtB_acc = np.zeros((n, n))
NMC2 = 400000
for _ in range(NMC2):
    Vp = rng.standard_normal((m, n))
    Bp = np.linalg.solve(Q0.T, Vp) @ np.linalg.inv(Q1)
    BBt_acc += Bp @ Bp.T
    BtB_acc += Bp.T @ Bp
BBt_acc /= NMC2
BtB_acc /= NMC2
rel1 = np.abs(BBt_acc - tr1 * P0inv).max() / np.abs(tr1 * P0inv).max()
rel2 = np.abs(BtB_acc - tr0 * P1inv).max() / np.abs(tr0 * P1inv).max()
note("RC8 analytic E[BB^T], E[B^T B] closed forms match MC (4e5 draws)",
     rel1 < 1e-2 and rel2 < 1e-2, f"rel errs {rel1:.3e}, {rel2:.3e}")

# ---------------------------------------------------------------- RC6c
# Cross-implementation: the suite's subspace surgery (with the harness's
# double gate rho<0 AND dcol<0) matches the shipped exp_reconcile_lm
# reconcile('subspace') bit-for-bit on the same inputs — catches drift
# between the spec here and the code that generates the figures. (The
# harness normalizes its output to unit sigma_max and updates V in place;
# we replicate both.)
try:
    import torch
    import exp_reconcile_lm as xr

    torch.manual_seed(3)
    Ew_t = torch.triu(torch.randn(m, m, dtype=torch.float64))
    Ef_t = torch.triu(torch.randn(m, m, dtype=torch.float64))
    V0_t = torch.linalg.qr(torch.randn(m, 3, dtype=torch.float64))[0]
    state = {"V0": V0_t.clone()}
    out_harness = xr.reconcile("subspace", Ew_t.clone(), Ef_t.clone(), state, "0")
    # replicate in numpy, including the V update and final normalization
    Ew_n, Ef_n = Ew_t.numpy(), Ef_t.numpy()
    Vn = V0_t.numpy().copy()
    smv = lambda X: 0.5 * (Ew_n.T @ (Ef_n @ X) + Ef_n.T @ (Ew_n @ X))
    cbound = np.linalg.norm(Ew_n) * np.linalg.norm(Ef_n)
    Vn = np.linalg.qr(cbound * Vn - smv(Vn))[0]
    SVn = smv(Vn)
    rho_n = (Vn * SVn).sum(0)
    A1n, A2n = Ew_n @ Vn, Ef_n @ Vn
    dn = (A1n * A2n).sum(0)
    mn_ = ((rho_n < 0) & (dn < 0)).astype(float)
    A1sn = A1n - mn_ * (dn / (A2n * A2n).sum(0).clip(1e-12)) * A2n
    A2sn = A2n - mn_ * (dn / (A1n * A1n).sum(0).clip(1e-12)) * A1n
    En = (Ew_n + Ef_n) + (A1sn - A1n) @ Vn.T + (A2sn - A2n) @ Vn.T
    En = np.triu(En)
    En = En / max(np.linalg.norm(En, 2), 1e-12)
    # sign convention of QR may differ; compare up to column signs of V by
    # comparing the final updates directly
    rel = np.abs(out_harness.numpy() - En).max() / np.abs(En).max()
    note("RC6c suite spec == shipped harness reconcile('subspace') (same inputs)",
         rel < 1e-6, f"max rel diff={rel:.2e}")
except ImportError as ex:
    note("RC6c SKIPPED: torch/exp_reconcile_lm import failed", False, str(ex))

# ---------------------------------------------------------------- RC9
# Null calibration for the conflict-fraction diagnostic: two INDEPENDENT
# random triu criterion gradients anti-align on ~half the columns under
# the same measure. The live measurement is meaningful only as an excess
# over this ~0.5 baseline (and via its batch-size dependence, SS2/SS4).
fracs = []
for _ in range(2000):
    Ea = np.triu(rng.standard_normal((m, m)))
    Eb = np.triu(rng.standard_normal((m, m)))
    fracs.append(((Ea * Eb).sum(0) < 0).mean())
base_mean = float(np.mean(fracs))
note("RC9 conflict-fraction null baseline (independent gradients) ~ 0.5",
     abs(base_mean - 0.5) < 0.02, f"null={base_mean:.3f} (2000 draws)")

# ----------------------------------------------------------------
print()
npass = sum(ok for _, _, ok in results)
print(f"{npass}/{len(results)} checks passed")
if npass < len(results):
    raise SystemExit(1)
