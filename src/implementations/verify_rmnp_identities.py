"""Machine-precision verification for the "RMNP is PSGD" post.
Checks R1-R10. Conventions match verify_lora_muon_psgd_identities /
verify_suffix_whitening_identities: vec stacks columns; msign = UV^T on the
rank; sym_pow via eigh.

RMNP (arXiv:2603.20527, Alg. 2): V_t = beta*V_{t-1} + (1-beta)*G_t;
D_t = RN(V_t) = (diag(V_t V_t^T))^{-1/2} V_t (row-wise l2 normalization);
W <- W - eta*D_t.  Their preconditioner reading: H_RMNP = diag(VV^T)^{1/2}
(x) I_n, the diagonal restriction of H_MUON = (VV^T)^{1/2} (x) I_n.

PSGD reading verified here: RN is the diagonal one-sided corner of Li's
whitening criterion (the RowNorm base rule of the ARO post; the b==1 pin of
the Muon post), the price of the diagonal restriction is exactly
2*sqrt(n)*(||V||_{1,2} - ||V||_*), and Li's shipped psgd.py diagonal code
path has RN as its literal fixed point.
"""
import numpy as np

rng = np.random.default_rng(11)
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


def msign(X):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = (s > 1e-12 * s.max()).sum() if s.size else 0
    return U[:, :r] @ Vt[:r]


def sym_pow(M, p):
    w, V = np.linalg.eigh((M + M.T) / 2)
    wp = np.where(w > 1e-14 * abs(w).max(), np.abs(w) ** p, 0.0)
    return (V * wp) @ V.T


def RN(V):
    """RMNP's operator: row-wise l2 normalization (paper Eq. 4 / Alg. 2)."""
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def norm_12(V):   # ||V||_{1,2} = sum of row norms
    return np.linalg.norm(V, axis=1).sum()


def norm_nuc(V):  # ||V||_* = sum of singular values
    return np.linalg.svd(V, compute_uv=False).sum()


def crit_left(A_L, G, n):
    """One-sided whitening criterion (deterministic corner, single sample):
    c(A_L) = tr(A_L G G^T) + n tr(A_L^{-1}), the P = I_n (x) A_L slice of
    Li's tr(P Sg) + tr(P^{-1})."""
    return np.trace(A_L @ G @ G.T) + n * np.trace(np.linalg.inv(A_L))


m, n = 9, 13
V = rng.standard_normal((m, n))
G = V @ V.T
rownorms = np.linalg.norm(V, axis=1)

# ---------------------------------------------------------------- R1
# The vec-convention bookkeeping behind "one-sided Kron slice":
# P = I_n (x) A_L acts on vec(X) (columns stacked) as X -> A_L X, and
# tr(P vv^T) = tr(A_L X X^T),  tr(P^{-1}) = n tr(A_L^{-1}).
A_L = sym_pow(rng.standard_normal((m, m)) @ np.eye(m) + 3 * np.eye(m), 1.0)
A_L = A_L @ A_L.T + np.eye(m)          # SPD
P_full = np.kron(np.eye(n), A_L)
v = V.T.reshape(-1)                     # column-stacking vec
check("R1a vec convention: (I_n kron A_L) vec(V) = vec(A_L V)",
      np.linalg.norm(P_full @ v - (A_L @ V).T.reshape(-1)))
check("R1b tr(P vv^T) = tr(A_L V V^T) for P = I_n kron A_L",
      abs(v @ P_full @ v - np.trace(A_L @ G)))
check("R1c tr(P^{-1}) = n tr(A_L^{-1})",
      abs(np.trace(np.linalg.inv(P_full)) - n * np.trace(np.linalg.inv(A_L))))

# ---------------------------------------------------------------- R2
# Diagonal restriction decouples: c(diag(a)) = sum_i (a_i G_ii + n/a_i)
# (Lean: rownorm_criterion_decouples = qsq_criterion_decouples at Q := 1),
# and the coordinatewise optimum is a_i* = sqrt(n/G_ii) with value
# 2 sqrt(n G_ii) (Lean: scalar_diag_lower_bound / scalar_diag_optimum_value).
a = np.abs(rng.standard_normal(m)) + 0.5
check("R2a decoupling: c(diag(a)) = sum_i (a_i G_ii + n/a_i)",
      abs(crit_left(np.diag(a), V, n) - np.sum(a * np.diag(G) + n / a)))
a_star = np.sqrt(n / np.diag(G))
# finite-difference stationarity: perturb each coordinate of the FULL
# matrix criterion crit_left (not a hand-written derivative formula)
h = 1e-4
fd = np.empty(m)
for i in range(m):
    ap, am_ = a_star.copy(), a_star.copy()
    ap[i] += h
    am_[i] -= h
    fd[i] = (crit_left(np.diag(ap), V, n) - crit_left(np.diag(am_), V, n)) / (2 * h)
note("R2b stationarity of a_i* = sqrt(n)/||V_i|| (central FD of crit_left)",
     np.abs(fd).max() < 1e-5, f"max |FD grad|={np.abs(fd).max():.2e}")
check("R2c optimum value c* = 2 sqrt(n) ||V||_{1,2}",
      abs(crit_left(np.diag(a_star), V, n) - 2 * np.sqrt(n) * norm_12(V)))
worse = min(crit_left(np.diag(a_star * np.exp(0.1 * rng.standard_normal(m))), V, n)
            for _ in range(200)) - crit_left(np.diag(a_star), V, n)
note("R2d 200 random diagonal perturbations all increase the criterion",
     worse > 0, f"min increase={worse:.3e}")

# ---------------------------------------------------------------- R3
# The optimal diagonal one-sided preconditioner step IS RMNP's step:
# diag(a*) V = sqrt(n) RN(V); and their H_RMNP = diag(VV^T)^{1/2} (x) I_n
# is the inverse of PSGD's fitted P up to the sqrt(n) gauge.
check("R3a diag(a*) V = sqrt(n) RN(V)  (RMNP direction; algebraic identity)",
      np.linalg.norm(np.diag(a_star) @ V - np.sqrt(n) * RN(V)))
# Their H_RMNP = diag(VV^T)^{1/2} (x) I_n lives in the ROW-stacking vec
# convention; ours is column-stacking, so the preconditioner reading is
# H_RMNP = sqrt(n) K (P*)^{-1} K^T with K the commutation (perfect-shuffle)
# matrix. Verify at the full mn x mn level, both conventions.
H_left = np.diag(np.sqrt(np.diag(G)))   # their diag(VV^T)^{1/2} factor
P_star_inv = np.linalg.inv(np.kron(np.eye(n), np.diag(a_star)))
K = np.zeros((m * n, m * n))
for i in range(m):
    for j in range(n):
        K[i * n + j, j * m + i] = 1.0    # col-stacked index -> row-stacked
check("R3b col-convention: I_n kron H_left = sqrt(n) (P*)^{-1}  (mn x mn)",
      np.linalg.norm(np.kron(np.eye(n), H_left) - np.sqrt(n) * P_star_inv))
check("R3c row-convention: H_left kron I_n = sqrt(n) K (P*)^{-1} K^T",
      np.linalg.norm(np.kron(H_left, np.eye(n))
                     - np.sqrt(n) * K @ P_star_inv @ K.T))
note("R3d the two conventions differ as matrices (K is not a similarity"
     " that can be dropped)",
     np.linalg.norm(np.kron(H_left, np.eye(n))
                    - np.kron(np.eye(n), H_left)) > 1.0,
     "kron orders are only permutation-similar")

# ---------------------------------------------------------------- R4
# Dense one-sided corner (Muon-post receipt, restated for self-containment):
# A_L* = sqrt(n) (VV^T)^{-1/2}, c* = 2 sqrt(n) ||V||_*, step = sqrt(n) msign(V).
A_dense = np.sqrt(n) * sym_pow(G, -0.5)
check("R4a dense corner value c* = 2 sqrt(n) ||V||_*",
      abs(crit_left(A_dense, V, n) - 2 * np.sqrt(n) * norm_nuc(V)))
check("R4b dense corner step = sqrt(n) msign(V)",
      np.linalg.norm(A_dense @ V - np.sqrt(n) * msign(V)))
incs = []
for _ in range(200):
    S = rng.standard_normal((m, m))
    S = 0.05 * (S + S.T) / 2
    Apert = A_dense + S
    if np.linalg.eigvalsh(Apert).min() > 1e-9:      # stay inside SPD
        incs.append(crit_left(Apert, V, n) - crit_left(A_dense, V, n))
note("R4c random symmetric SPD-preserving perturbations all increase c",
     len(incs) > 150 and min(incs) > 0,
     f"{len(incs)} valid draws, min increase={min(incs):.3e}")

# ---------------------------------------------------------------- R5
# THE PRICE THEOREM: c_diag* - c_dense* = 2 sqrt(n) (||V||_{1,2} - ||V||_*)
# >= 0, with equality iff VV^T is diagonal. The diagonal restriction's
# suboptimality inside PSGD's criterion is an exact norm gap.
gaps = []
for _ in range(300):
    mm, nn = rng.integers(3, 12), rng.integers(3, 12)
    W = rng.standard_normal((mm, nn)) * np.exp(rng.standard_normal())
    gaps.append(norm_12(W) - norm_nuc(W))
gaps = np.array(gaps)
note("R5a ||V||_{1,2} >= ||V||_* on 300 random matrices (price >= 0)",
     gaps.min() > -1e-10, f"min gap={gaps.min():.3e}")
c_diag = crit_left(np.diag(a_star), V, n)
c_dense = crit_left(A_dense, V, n)
check("R5b price identity: c_diag* - c_dense* = 2 sqrt(n)(||V||_12 - ||V||_*)",
      abs((c_diag - c_dense) - 2 * np.sqrt(n) * (norm_12(V) - norm_nuc(V))))
# equality case: orthogonal rows => diagonal Gram => zero price
Q_rows = np.linalg.qr(rng.standard_normal((n, m)))[0].T   # m orthonormal rows
V_orth = np.diag(rng.uniform(0.5, 3.0, m)) @ Q_rows
check("R5c equality iff Gram diagonal: orthogonal-row V has zero price",
      abs(norm_12(V_orth) - norm_nuc(V_orth)))
note("R5d generic V pays a strictly positive price",
     norm_12(V) - norm_nuc(V) > 1e-3,
     f"gap={norm_12(V) - norm_nuc(V):.4f}")

# ---------------------------------------------------------------- R6
# Mechanism of R5: Schur-Horn majorization. diag(G) is majorized by the
# spectrum of G; sqrt is concave, so sum sqrt(diag) >= sum sqrt(eigs); and
# multiset equality of diagonal and spectrum forces G diagonal
# (sum G_ii^2 = sum lam_i^2 = ||G||_F^2 kills the off-diagonal mass).
lam = np.linalg.eigvalsh(G)[::-1]
dia = np.sort(np.diag(G))[::-1]
partial_ok = all(dia[:k].sum() <= lam[:k].sum() + 1e-9 for k in range(1, m + 1))
note("R6a diag(G) majorized by spectrum (all partial sums)", partial_ok)
check("R6b majorization totals agree: sum diag = sum eigs (trace)",
      abs(dia.sum() - lam.sum()))
# contrapositive of the equality case: EVERY sampled nondiagonal Gram pays
# a strictly positive price (together with R5c this tests both directions
# of "price = 0 iff Gram diagonal" substantively)
min_price = np.inf
for _ in range(50):
    Dp = np.diag(np.abs(rng.standard_normal(m)) + 0.5)
    Ep = rng.standard_normal((m, m))
    Ep = (Ep + Ep.T) / 2
    np.fill_diagonal(Ep, 0.0)
    Gp = Dp + 0.1 * Ep / max(1e-9, -np.linalg.eigvalsh(0.1 * Ep / np.diag(Dp).min()).min() + 0.5)
    if np.linalg.eigvalsh(Gp).min() <= 1e-9 or np.abs(Gp - np.diag(np.diag(Gp))).max() < 1e-12:
        continue
    min_price = min(min_price,
                    np.sqrt(np.diag(Gp)).sum() - np.trace(sym_pow(Gp, 0.5)))
note("R6c contrapositive: 50 nondiagonal Grams all pay strictly positive price",
     min_price > 1e-10, f"min price={min_price:.3e}")

# ---------------------------------------------------------------- R7
# The second chart (their Lemmas A.1/A.2): RN(V) is the LMO of the
# (inf,2)-ball, msign(V) is the LMO of the spectral ball, and the spectral
# ball NESTS inside the (inf,2)-ball -- the dual-norm face of the same
# family restriction, ||V||_{1,2} >= ||V||_* again.
check("R7a <V, RN(V)> = ||V||_{1,2}   (their Lemma A.1(2)/A.2(2))",
      abs(np.sum(V * RN(V)) - norm_12(V)))
check("R7b ||RN(V)||_{inf,2} = 1      (their Lemma A.2(1))",
      abs(np.linalg.norm(RN(V), axis=1).max() - 1.0))
feas_vals = []
for _ in range(500):
    D = rng.standard_normal((m, n))
    D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1.0)  # ||D||_{inf,2} <= 1
    feas_vals.append(np.sum(V * D))
# structured adversaries, not just isotropic draws: msign(V) (feasible since
# op-ball nests), sign-pattern rows, RN with a flipped row, perturbed RN
adv = [msign(V),
       np.sign(V) / np.sqrt(n),
       RN(V) * np.concatenate([[-1], np.ones(m - 1)])[:, None],
       RN(V + 0.3 * rng.standard_normal((m, n)))]
feas_vals += [np.sum(V * D) for D in adv]
note("R7c RN maximizes <V,.> over 500 random + 4 structured feasible D",
     max(feas_vals) <= norm_12(V) + 1e-9,
     f"max feasible={max(feas_vals):.4f} vs ||V||_12={norm_12(V):.4f}")
check("R7d <V, msign(V)> = ||V||_*   (spectral-ball LMO, Muon chart)",
      abs(np.sum(V * msign(V)) - norm_nuc(V)))
op_ball_ok = True
for _ in range(500):
    D = rng.standard_normal((m, n))
    D = D / max(np.linalg.norm(D, 2), 1.0)   # ||D||_2 <= 1
    if np.linalg.norm(D, axis=1).max() > 1.0 + 1e-12:
        op_ball_ok = False
note("R7e spectral unit ball nests inside (inf,2) unit ball (500 draws)",
     op_ball_ok, "row norms of op-ball matrices <= 1")

# ---------------------------------------------------------------- R8
# The price is SECOND ORDER in off-diagonal Gram mass: G(t) = D + tE with
# E symmetric hollow. d/dt tr((D+tE)^{1/2}) at 0 = (1/2) tr(D^{-1/2} E) = 0,
# so price(t) = O(t^2). This is why RMNP tracks Muon so closely at their
# measured dominance ratios.
D0 = np.diag(np.abs(rng.standard_normal(m)) + 1.0)
E = rng.standard_normal((m, m))
E = (E + E.T) / 2
np.fill_diagonal(E, 0.0)
ts = np.array([1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2])
prices = []
for t in ts:
    Gt = D0 + t * E
    prices.append(np.sqrt(np.diag(Gt)).sum() - np.trace(sym_pow(Gt, 0.5)))
prices = np.array(prices)
slope = np.polyfit(np.log(ts), np.log(prices), 1)[0]
note("R8a price(t) = O(t^2): log-log slope in [1.97, 2.03]",
     1.97 < slope < 2.03, f"slope={slope:.4f}")
note("R8b price at t=0 vanishes and grows monotonically",
     prices[0] < prices[-1] and prices[0] < 1e-4,
     f"price(1e-3)={prices[0]:.2e}")

# ---------------------------------------------------------------- R9
# Li's shipped code contains the operator: psgd.py's QEQ whitening law for a
# DIAGONAL factor (the init_kron max_size path) has fixed point
# sum_j (Pg)_{ij}^2 = n. With the right factor pinned this is exactly
# a_i = sqrt(n)/||V_i||: RN is the literal fixed point of Li's update.
try:
    import torch
    import psgd as li_psgd

    torch.manual_seed(0)
    Vt = torch.tensor(V)
    # (a) one-sided: left factor diagonal (forced by max_size=0), right factor
    # pinned to ones by overwriting it after every update.
    QL, exprs = li_psgd.init_kron(Vt, Scale=1.0, max_size=0, max_skew=1.0, dQ="QEQ")
    note("R9a init_kron(max_size=0) selects diagonal factors (Li's dial)",
         QL[0][0].dim() == 1 and QL[0][1].dim() == 1,
         f"factor dims: {[q.dim() for q in QL[0]]}")
    # Pinning b == 1 is OUR restriction (the post's one-sided corner), not a
    # dial setting of Li's API. Li's occasional factor balancing is a pure
    # P-gauge move in his two-sided dynamics, but under the pin it would
    # become a real multiplicative kick to P, so disable it for this run.
    _balance = li_psgd.balance_kron_precond
    li_psgd.balance_kron_precond = lambda Q: None
    for step in range(4000):
        lr = 0.5 if step < 2000 else 0.05
        li_psgd.update_precond_kron_whiten_qeq(QL, exprs, Vt, lr=lr, damping=0.0)
        with torch.no_grad():
            QL[0][1].fill_(1.0)          # pin b == 1 (the post's one-sided pin)
    li_psgd.balance_kron_precond = _balance
    a_fit = (QL[0][0] ** 2).numpy()       # P's left diagonal = q^2
    rel = np.linalg.norm(a_fit - a_star) / np.linalg.norm(a_star)
    note("R9b Li QEQ diag law converges to a_i = sqrt(n)/||V_i||, rel < 3e-4",
         rel < 3e-4, f"rel err={rel:.2e}")
    Pg = torch.from_numpy(a_fit).unsqueeze(1) * Vt
    rel = np.linalg.norm(Pg.numpy() - np.sqrt(n) * RN(V)) / np.linalg.norm(np.sqrt(n) * RN(V))
    note("R9c preconditioned step = sqrt(n) RN(V) (RMNP direction), rel < 3e-4",
         rel < 3e-4, f"rel err={rel:.2e}")

    # (b) both factors free: Li's fixed point is the doubly-equilibrated
    # (Sinkhorn/SinkGD) corner -- rows of Pg at sqrt(n), cols at sqrt(m).
    QL2, exprs2 = li_psgd.init_kron(Vt, Scale=1.0, max_size=0, max_skew=1.0, dQ="QEQ")
    for step in range(6000):
        lr = 0.5 if step < 3000 else 0.05
        li_psgd.update_precond_kron_whiten_qeq(QL2, exprs2, Vt, lr=lr, damping=0.0)
    Pg2 = li_psgd.precond_grad_kron(QL2, exprs2, Vt).numpy()
    row_dev = np.abs(np.linalg.norm(Pg2, axis=1) - np.sqrt(n)).max()
    col_dev = np.abs(np.linalg.norm(Pg2, axis=0) - np.sqrt(m)).max()
    note("R9d two-sided diag fixed point = Sinkhorn corner (rows sqrt(n), cols sqrt(m))",
         max(row_dev, col_dev) < 2e-3,
         f"max dev: rows {row_dev:.2e}, cols {col_dev:.2e}")
except ImportError as e:
    note("R9 SKIPPED: torch/psgd import failed", False, str(e))

# ---------------------------------------------------------------- R10
# The momentum buffer (their Alg. 2 line: V_t = beta V_{t-1} + (1-beta) G_t)
# is PSGD's translation-subgroup fit with group lr = 1-beta (Muon post,
# Lemmas 1-2). The two recurrences are the same algebra in different
# operation orders, so they agree to fp64 rounding (~1 ulp), not bit-for-bit;
# the mathematical content lives in the Muon post's lemmas.
beta = 0.95
mbuf = np.zeros(5)
mtrans = np.zeros(5)
errs = []
for _ in range(50):
    g = rng.standard_normal(5)
    mbuf = beta * mbuf + (1 - beta) * g
    mtrans = mtrans - (1 - beta) * (mtrans - g)
    errs.append(np.linalg.norm(mbuf - mtrans))
check("R10 EMA buffer == translation-subgroup SGD with lr = 1-beta", max(errs))

# ---------------------------------------------------------------- R11
# The RMNP-spirit tweaks (post SS8): each restores one piece of PSGD that
# the RMNP corner discards, at the same O(mn) cost.
# (a) expectation: on a stream, the criterion optimum is a_i = sqrt(n/E[G_ii])
#     (RMNP is the beta2 -> 0 instantaneous corner of this).
stream = [rng.standard_normal((m, n)) * (1 + 0.5 * np.sin(k)) for k in range(300)]
EG = np.mean([(W * W).sum(1) for W in stream], axis=0)
a_ema = np.sqrt(n / EG)


def c_stream(a):
    return np.mean([(a * (W * W).sum(1)).sum() for W in stream]) + (n / a).sum()


inc = min(c_stream(a_ema * np.exp(0.05 * rng.standard_normal(m)))
          for _ in range(300)) - c_stream(a_ema)
note("R11a stream corner a=sqrt(n/E[G_ii]): 300 perturbations all worse",
     inc > 0, f"min increase={inc:.3e}")

# (b) damping: the ridged criterion optimum is a_i = sqrt(n/(G_ii+lam)),
#     and Li's `damping` knob realizes exactly this ridge: his update adds
#     damping*randn to the gradient, so the fitted stream second moment is
#     G_ii + damping^2 * n. Verified on Li's actual pinned diagonal law.
lam = 0.1 * np.mean(np.diag(G))
a_dmp = np.sqrt(n / (np.diag(G) + lam))


def c_ridge(a):
    return (a * (np.diag(G) + lam)).sum() + (n / a).sum()


inc = min(c_ridge(a_dmp * np.exp(0.05 * rng.standard_normal(m)))
          for _ in range(300)) - c_ridge(a_dmp)
note("R11b ridged corner a=sqrt(n/(G_ii+lam)): 300 perturbations all worse",
     inc > 0, f"min increase={inc:.3e}")
try:
    import torch
    import psgd as li_psgd

    torch.manual_seed(1)
    Vt = torch.tensor(V)
    d_noise = 0.35
    QLd, exprsd = li_psgd.init_kron(Vt, Scale=1.0, max_size=0, max_skew=1.0, dQ="QEQ")
    _balance = li_psgd.balance_kron_precond
    li_psgd.balance_kron_precond = lambda Q: None
    for step in range(30000):
        lr = 0.2 if step < 15000 else 0.02
        li_psgd.update_precond_kron_whiten_qeq(QLd, exprsd, Vt, lr=lr,
                                               damping=d_noise)
        with torch.no_grad():
            QLd[0][1].fill_(1.0)
    li_psgd.balance_kron_precond = _balance
    a_li = (QLd[0][0] ** 2).numpy()
    a_pred = np.sqrt(n / (np.diag(G) + d_noise**2 * n))
    rel = np.linalg.norm(a_li - a_pred) / np.linalg.norm(a_pred)
    note("R11c Li's damping knob = the ridge: pinned law with damping=0.35 "
         "converges to sqrt(n/(G_ii+d^2 n)), rel < 3e-2",
         rel < 3e-2, f"rel err={rel:.2e}")
except ImportError as e:
    note("R11c SKIPPED: torch/psgd import failed", False, str(e))

# (d) unpinning: the two-sided diagonal criterion argmin (alternation on
#     the coupled stationarity) satisfies c*_2side <= c*_1side (b == 1 is
#     feasible), and is a DIFFERENT point from Li's free two-sided flow
#     fixed point (the doubly-equilibrated corner of R9d) — the two
#     coincide only under the one-sided pin (which is why R9b is exact).
W2 = V * V
# start OFF the pinned point (random positive init) so the <= comparison is
# not simply inherited from monotone coordinate descent started at b == 1
aa = np.abs(rng.standard_normal(m)) + 0.3
bb = np.abs(rng.standard_normal(n)) + 0.3
for _ in range(500):
    aa = np.sqrt((1 / bb).sum() / (W2 @ bb))
    bb = np.sqrt((1 / aa).sum() / (aa[:, None] * W2).sum(0))
stat = np.abs(aa**2 * (W2 @ bb) - (1 / bb).sum()).max()
check("R11d two-sided alternation reaches criterion stationarity (scaled)",
      stat / (1 / bb).sum())
c2s = (aa[:, None] * bb[None, :] * W2).sum() + (1 / aa).sum() * (1 / bb).sum()
c1s = 2 * np.sqrt(n) * norm_12(V)
note("R11e pin removal can only help: c*_2side <= c*_1side (random init, "
     "strict on generic V)", c2s < c1s - 1e-6, f"c2={c2s:.2f} < c1={c1s:.2f}")
# heterogeneous rows are where the two fixed points genuinely separate
# (for near-homogeneous V both reduce to the same near-constant scaling)
V_het = rng.standard_normal((m, n)) * np.exp(rng.standard_normal((m, 1)))
W_het = V_het * V_het
ac, bc = np.ones(m), np.ones(n)
ae, be = np.ones(m), np.ones(n)
for _ in range(500):
    ac = np.sqrt((1 / bc).sum() / (W_het @ bc))
    bc = np.sqrt((1 / ac).sum() / (ac[:, None] * W_het).sum(0))
    ae = np.sqrt(n / (be[None, :] ** 2 * W_het).sum(1))
    be = np.sqrt(m / (ae[:, None] ** 2 * W_het).sum(0))
D_crit = ac[:, None] * bc[None, :] * V_het
D_equi = ae[:, None] * be[None, :] * V_het
cosang = np.sum(D_crit * D_equi) / np.linalg.norm(D_crit) / np.linalg.norm(D_equi)
c2c = (ac[:, None] * bc[None, :] * W_het).sum() + (1 / ac).sum() * (1 / bc).sum()
c2e = (ae[:, None] * be[None, :] * W_het).sum() + (1 / ae).sum() * (1 / be).sum()
note("R11f off the pin, Li-flow equilibration != criterion argmin "
     "(cos<1, higher c; heterogeneous rows)",
     cosang < 1 - 1e-3 and c2e > c2c + 1e-6,
     f"cos={cosang:.4f}, c_equi={c2e:.2f} > c_argmin={c2c:.2f}")

# ---------------------------------------------------------------- R12
# Unpinning MUON (post SS8): the free two-sided DENSE Kron corner. For
# P = B (x) A, c(A,B) = tr(A X B X^T) + tr(A^{-1}) tr(B^{-1}); coupled
# stationarity A* = sqrt(tr B^{-1}) (X B X^T)^{-1/2} (and transpose). On
# the SVD the factor powers solve a = b = -2/3, so the update is
# D = A* X B* prop U Sigma^{-1/3} V^T — BEYOND orthogonalization — with
# optimal value c* = 2 (sum_k sigma_k^{2/3})^{3/2}. Muon's pin price,
# priced at its CHEAPER pin (msign is transpose-symmetric, so the update
# is realizable from either side at value 2 sqrt(r) ||sigma||_1 with
# r = min(m, n)):
#   2 [sqrt(r)||sigma||_1 - (sum sigma^{2/3})^{3/2}] >= 0  by Holder over
# the r singular values, equality iff the spectrum is flat (full rank) —
# the mirror of R5's "iff the Gram is diagonal" for RMNP's pin. The naive
# left-pin value 2 sqrt(n)||sigma||_1 adds a pure shape cost
# 2(sqrt(n)-sqrt(r))||sigma||_1 that the transpose-symmetric update never
# pays.
nsq = 8
Xsq = rng.standard_normal((nsq, nsq)) + 3 * np.eye(nsq)
# random SPD init: probe convergence to the SVD-aligned corner from OFF
# the aligned manifold (identity init lands on it after one half-step)
A0 = rng.standard_normal((nsq, nsq))
Asq = A0 @ A0.T + 0.5 * np.eye(nsq)
B0 = rng.standard_normal((nsq, nsq))
Bsq = B0 @ B0.T + 0.5 * np.eye(nsq)
for _ in range(800):
    Asq = np.sqrt(np.trace(np.linalg.inv(Bsq))) * sym_pow(Xsq @ Bsq @ Xsq.T, -0.5)
    Bsq = np.sqrt(np.trace(np.linalg.inv(Asq))) * sym_pow(Xsq.T @ Asq @ Xsq, -0.5)
Dsq = Asq @ Xsq @ Bsq
Usq, ssq, Vtsq = np.linalg.svd(Xsq)
Dpred = Usq @ np.diag(ssq ** (-1.0 / 3.0)) @ Vtsq
check("R12a alternation from random SPD init -> U Sigma^(-1/3) V^T (dirs)",
      np.linalg.norm(Dsq / np.linalg.norm(Dsq) - Dpred / np.linalg.norm(Dpred)))
c2d = (np.trace(Asq @ Xsq @ Bsq @ Xsq.T)
       + np.trace(np.linalg.inv(Asq)) * np.trace(np.linalg.inv(Bsq)))
check("R12b closed form c* = 2 (sum sigma^(2/3))^(3/2)",
      abs(c2d - 2 * (ssq ** (2.0 / 3.0)).sum() ** 1.5) / c2d)
sD = np.linalg.svd(Dsq, compute_uv=False)
slope12 = np.polyfit(np.log(np.sort(ssq)), np.log(np.sort(sD)[::-1]), 1)[0]
note("R12b' independent exponent fit: spectrum of D vs Sigma has slope -1/3",
     -0.34 < slope12 < -0.326, f"slope={slope12:.5f}")
note("R12c Muon's pin has a price: c*_2dense < c*_1dense (strict, generic)",
     c2d < 2 * np.sqrt(nsq) * ssq.sum() - 1e-6,
     f"c2={c2d:.2f} < c1={2*np.sqrt(nsq)*ssq.sum():.2f}")
sflat = np.full(nsq, 2.3)
check("R12d Holder equality at flat spectrum (square)",
      abs((sflat ** (2.0 / 3.0)).sum() ** 1.5 - np.sqrt(nsq) * sflat.sum()))
gaps12 = []
for _ in range(50):
    sr_ = np.abs(rng.standard_normal(nsq)) + 0.05
    if sr_.std() < 1e-3:
        continue
    gaps12.append(np.sqrt(nsq) * sr_.sum() - (sr_ ** (2.0 / 3.0)).sum() ** 1.5)
note("R12d' strictness: 50 random non-flat spectra all pay a positive gap",
     min(gaps12) > 1e-6, f"min gap={min(gaps12):.3e}")
# the corrected shape-aware statement: at a FLAT spectrum a wide matrix
# still pays the naive left-pin sqrt(n) price, but pays ZERO at the
# cheaper sqrt(r) pin — the equality case needs r = min(m, n)
mw, nw = 3, 12
sw = np.full(mw, 2.0)
gap_naive = np.sqrt(nw) * sw.sum() - (sw ** (2.0 / 3.0)).sum() ** 1.5
gap_r = np.sqrt(mw) * sw.sum() - (sw ** (2.0 / 3.0)).sum() ** 1.5
note("R12d'' wide flat matrix: naive sqrt(n) pin pays, sqrt(r) pin is free",
     gap_naive > 1.0 and abs(gap_r) < 1e-9,
     f"naive gap={gap_naive:.2f}, r-pin gap={gap_r:.2e}")
A1step = np.sqrt(np.trace(np.eye(nsq))) * sym_pow(Xsq @ Xsq.T, -0.5)
check("R12e B = I pin of the two-sided corner = Muon's one-sided corner",
      np.linalg.norm(A1step @ Xsq - np.sqrt(nsq) * msign(Xsq)))
# rectangular caveat: the lam -> 0 infimum equals the square-core value
# (the larger side's null block escapes; damping regularizes in practice)
mr, nr = 5, 9
Xr = rng.standard_normal((mr, nr))
sr = np.linalg.svd(Xr, compute_uv=False)
core = 2 * (sr ** (2.0 / 3.0)).sum() ** 1.5
cs = []
for lam in [1e-2, 1e-4, 1e-6]:
    Ar, Br = np.eye(mr), np.eye(nr)
    for _ in range(3000):
        Ar = np.sqrt(np.trace(np.linalg.inv(Br))) * sym_pow(Xr @ Br @ Xr.T + lam * np.eye(mr), -0.5)
        Br = np.sqrt(np.trace(np.linalg.inv(Ar))) * sym_pow(Xr.T @ Ar @ Xr + lam * np.eye(nr), -0.5)
    cs.append(np.trace(Ar @ Xr @ Br @ Xr.T)
              + np.trace(np.linalg.inv(Ar)) * np.trace(np.linalg.inv(Br)))
note("R12f rectangular infimum = square-core closed form (lam -> 0, monotone)",
     cs[0] > cs[1] > cs[2] > core and (cs[2] - core) / core < 1e-3,
     f"c(1e-2,1e-4,1e-6)=({cs[0]:.3f},{cs[1]:.3f},{cs[2]:.3f}) -> core {core:.3f}")

# the corner is CRITERION-ONLY: Li's shipped dense two-sided QEQ flow, run
# on a fixed gradient, equilibrates Pg to a PERFECTLY FLAT spectrum — an
# orthogonalizer in the family {A X B orthogonal, A B SPD}, close to but
# not exactly msign (cos 0.985-0.996 across instances; the fixed-point
# manifold is larger than the polar factor) — and decisively NOT the
# -1/3 corner. The dense analog of R11f: no shipped law fits
# U Sigma^{-1/3} V^T; it is defined by the criterion argmin alone.
try:
    import torch
    import psgd as li_psgd

    torch.manual_seed(2)
    Xt = torch.tensor(Xsq)
    QLf, exprsf = li_psgd.init_kron(Xt, Scale=1.0, max_size=float("inf"), max_skew=1.0, dQ="QEQ")
    for step in range(6000):
        lr = 0.5 if step < 3000 else 0.05
        li_psgd.update_precond_kron_whiten_qeq(QLf, exprsf, Xt, lr=lr, damping=0.0)
    Pgf = li_psgd.precond_grad_kron(QLf, exprsf, Xt).numpy()
    sPg = np.linalg.svd(Pgf, compute_uv=False)
    cos_ms = np.sum(Pgf * msign(Xsq)) / np.linalg.norm(Pgf) / np.linalg.norm(msign(Xsq))
    cos_13 = np.sum(Pgf * Dpred) / np.linalg.norm(Pgf) / np.linalg.norm(Dpred)
    note("R12g Li's dense flow fixes a flat-spectrum orthogonalizer "
         "(~msign), NOT the -1/3 corner: criterion-only",
         sPg.std() / sPg.mean() < 1e-3 and cos_ms > 0.98 and cos_13 < 0.96,
         f"spec cv={sPg.std()/sPg.mean():.1e}, cos(msign)={cos_ms:.5f}, "
         f"cos(-1/3)={cos_13:.3f}")
except ImportError as e:
    note("R12g SKIPPED: torch/psgd import failed", False, str(e))

# ---------------------------------------------------------------- R13
# The criterion POWER FAMILY (@varunneal's steady-state spectral-power
# analysis, posts/whitening-context-dump.md SS6, derived independently and
# concurrently with our R12): replace tr(P^{-1}) with tr(P^{-k}). The
# two-sided dense corner then applies U Sigma^p V^T with p = (k-2)/(k+2):
# k=1 is the whitening corner's -1/3 (R12), and k=2 gives p = 0 — MUON is
# the FREE two-sided corner of the k=2 criterion, not merely the pinned
# corner of k=1.
powers = {}
for kk in [1, 2, 3]:
    Ak, Bk = np.eye(nsq), np.eye(nsq)
    for _ in range(600):
        Ak = (kk * np.trace(np.linalg.matrix_power(np.linalg.inv(Bk), kk))) ** (1 / (kk + 1)) \
            * sym_pow(Xsq @ Bk @ Xsq.T, -1 / (kk + 1))
        Bk = (kk * np.trace(np.linalg.matrix_power(np.linalg.inv(Ak), kk))) ** (1 / (kk + 1)) \
            * sym_pow(Xsq.T @ Ak @ Xsq, -1 / (kk + 1))
    Dk = Ak @ Xsq @ Bk
    sDk = np.linalg.svd(Dk, compute_uv=False)
    pred = (kk - 2) / (kk + 2)
    ordered = np.sort(sDk)[::-1] if pred < 0 else np.sort(sDk)
    powers[kk] = np.polyfit(np.log(np.sort(ssq)), np.log(np.maximum(ordered, 1e-300)), 1)[0]
    if kk == 2:
        D2ms = np.sum(Dk * msign(Xsq)) / np.linalg.norm(Dk) / np.linalg.norm(msign(Xsq))
note("R13a k-family applied powers match (k-2)/(k+2) for k in {1,2,3}",
     all(abs(powers[kk] - (kk - 2) / (kk + 2)) < 1e-3 for kk in [1, 2, 3]),
     f"fitted: {powers[1]:+.4f}, {powers[2]:+.4f}, {powers[3]:+.4f} "
     f"vs -1/3, 0, +1/5")
check("R13b Muon = the FREE two-sided corner of the k=2 criterion (1 - cos)",
      abs(1.0 - D2ms))

# ----------------------------------------------------------------
print()
npass = sum(ok for _, _, ok in results)
print(f"{npass}/{len(results)} checks passed")
if npass < len(results):
    raise SystemExit(1)
