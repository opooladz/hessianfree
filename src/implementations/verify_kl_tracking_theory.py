"""Checks for the theory section of the subspace-tracked KL-Shampoo post.

1. On the family P = tau I + Q diag(w) Q^T with a fixed orthonormal head Q spanning eigenvectors of C,
   Li's criterion tr(PC) + tr(P^-1) is minimised by w_i + tau = lambda_i^{-1/2} and
   tau = (mean tail eigenvalue)^{-1/2}: SpikeFlat-KL's gains.  Checked against a numerical minimiser.
2. The criterion-optimal head is not always the top-r eigenvectors: it picks the eigenvalues whose removal
   leaves the flattest tail.  Brute force over heads.
3. Optimizer state per body parameter on the 60M decoder (width 512, SwiGLU 1536, 8 layers), algorithmic
   minimum of each method at equal precision.
"""
import itertools

import numpy as np
from scipy.optimize import minimize


def crit_eig(lam, head, tau, gains):
    """tr(PC) + tr(P^-1) for P diagonal in C's eigenbasis: gain tau off the head, gains on it."""
    p = np.full(lam.shape, tau)
    p[list(head)] = gains
    return float(np.sum(p * lam) + np.sum(1.0 / p))


def closed_form(lam, head):
    tail = np.setdiff1d(np.arange(lam.size), head)
    tau = np.mean(lam[tail]) ** -0.5
    return tau, lam[list(head)] ** -0.5


def value(lam, head):
    tau, g = closed_form(lam, head)
    return crit_eig(lam, head, tau, g)


rng = np.random.default_rng(0)

# 1. closed form = numerical optimum, and also optimal against a general (non-eigen-aligned) P in the family
d, r = 24, 6
lam = np.sort(rng.pareto(1.5, d) + 0.05)[::-1]
head = list(range(r))
tau, g = closed_form(lam, head)
v_cf = crit_eig(lam, head, tau, g)
res = minimize(lambda x: crit_eig(lam, head, np.exp(x[0]), np.exp(x[1:])), np.zeros(r + 1), method="BFGS",
               options=dict(gtol=1e-10))
print(f"[1] closed form {v_cf:.10f}  numerical {res.fun:.10f}  gap {res.fun - v_cf:.2e}")
assert abs(res.fun - v_cf) < 1e-6
# (an off-diagonal r x r core cannot help: in C's eigenbasis the head block of C is diagonal, so its
#  criterion minimiser C_h^{-1/2} is diagonal too)

# 2. criterion-optimal head vs top-r head
full = 2 * np.sum(np.sqrt(lam))
for name, lam2, r2 in [("power law d=24 r=6", lam, 6),
                       ("two spikes + near-null cluster", np.array([9.0, 8.0] + [1.0] * 6 + [1e-4] * 4), 4)]:
    heads = list(itertools.combinations(range(lam2.size), r2))
    vals = [value(lam2, list(h)) for h in heads]
    hb = heads[int(np.argmin(vals))]
    top = list(np.argsort(-lam2)[:r2])
    print(f"[2] {name}: full whitening {2 * np.sum(np.sqrt(lam2)):.4f}  top-r head {value(lam2, top):.4f}  "
          f"best head {min(vals):.4f} = eigenvalues {np.round(lam2[list(hb)], 4)}")

# 3. state per body parameter (floats, algorithmic minimum, same precision for all)
D, F, NL = 512, 1536, 8
mats = [(D, D)] * 4 + [(D, F)] * 3


def rank_of(dd, frac=0.25, cap=256, over=32):
    rr = min(cap, max(1, round(dd * frac)))
    rr = min(rr, max(1, dd // 2), dd - 1)
    return rr, min(dd, rr + over)


def diag_side(a, b, skew):       # psgd.py init_kron rule, a = this side
    return a * a > skew * a * b


def state(method):
    tot = 0
    for m, n in mats:
        s = m * n                                   # one momentum buffer for every method except AdamW
        if method == "adamw":
            s = 2 * m * n
        elif method == "kl_dense":                  # statistic + eigenbasis per side (inverse root rebuilt from them)
            s += 2 * (m * m + n * n)
        elif method == "spikeflat":                 # sketch Y + basis Q (rank + oversample), gains, row/col moments
            for dd in (m, n):
                rr, ee = rank_of(dd)
                s += 2 * dd * ee + rr
            s += m + n
        elif method == "psgd_lra":                  # (I + U V^T) diag(d) per side at SpikeFlat's ranks (no oversample)
            for dd in (m, n):
                rr, _ = rank_of(dd)
                s += 2 * rr * dd + dd
        elif method.startswith("psgd_kronlra_r"):   # Kronecker of LRA factors, rank r on every side (r=0: diag x diag)
            rr = int(method.split("_r")[1])
            for dd in (m, n):
                s += 2 * min(rr, dd) * dd + dd
        elif method == "psgd_diag":                 # Li's elementwise diagonal whitener
            s += m * n
        elif method == "psgd_xmat":                 # Li's XMat on vec(W): diagonal + anti-diagonal
            s += 2 * m * n
        elif method.startswith("psgd"):
            base = method.split("+")[0]
            for i, (a, b) in enumerate(((m, n), (n, m))):
                if base == "psgd_dense":
                    dg = False
                elif base == "psgd_skew1":
                    dg = diag_side(a, b, 1.0)
                else:                                   # one-sided: dense on the narrow side only (first side if square)
                    dg = a > b or (a == b and i == 1)
                s += a if dg else a * a                       # Q: the whitener itself, no separate statistic
                if method.endswith("+clip") and not dg:
                    s += a * a + a                            # eigenbasis R and its scale d
        tot += s
    return tot / sum(m * n for m, n in mats)


for k in ["adamw", "kl_dense", "spikeflat", "psgd_dense", "psgd_dense+clip", "psgd_skew1", "psgd_skew1+clip",
          "psgd_onesided", "psgd_onesided+clip", "psgd_lra", "psgd_diag", "psgd_xmat",
          "psgd_kronlra_r0", "psgd_kronlra_r8", "psgd_kronlra_r32", "psgd_kronlra_r64", "psgd_kronlra_r128",
          "psgd_kronlra_r256"]:
    print(f"[3] {k:20s} {state(k):5.2f} floats / body parameter")
