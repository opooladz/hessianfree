"""PSGD with an online eigenbasis clip: a self-contained JAX reference.

This is the update behind the "clip, eigenbasis learned online" rows of
"Whitening Up to a Rotation" (§11, At 60M) and "What to Run" (2.7892 ± 0.0013 at
20k steps on the blog's 60M decoder, ahead of KL-SOAP and a matched Muon on
every seed).  It is the same arithmetic as the benchmark harness, written for
one dict of 2-D weight matrices, with no other repo dependencies.

Per weight matrix W (m x n) with gradient G, one step does:

1. Momentum.  mu <- b_t mu + (1 - b_t) G with b_t = min(t / (1 + t), beta), and
   the Nesterov blend d = nu mu + (1 - nu) G (nu = beta = 0.95 is Nesterov).

2. Preconditioner fit (Li's criterion, EQ chart).  P = P_L (x) P_R with
   P_L = Q_L^T Q_L, P_R = Q_R^T Q_R and Q_L, Q_R upper triangular.  One step of
   Lie-group gradient descent on E[g^T P g] + E[v^T P^-1 v] with a random probe v,
   fitted on the raw gradient G:
       A = Q_L G Q_R^T,   B = Q_L^-T V Q_R^-1,
       Q_i <- Q_i - lr_p / L_i triu(A A^T - B B^T) Q_i     (A^T A, B^T B for i = R),
   where L_i is a running Lipschitz bound (max of the current spectral-norm lower
   bound and an EMA of it), so each step moves Q_i by at most lr_p in relative
   size.  Q starts at sqrt(s) I with s chosen from the first gradient.

3. Online eigenbasis.  An orthogonal R_L tracks the eigenbasis of P_L (and R_R
   of P_R) by ONE damped Jacobi/Newton step on SO(d) per training step, with no
   eigendecomposition and no QR:
       A = R P R^T, a = diag(A), D_ij = a_i - a_j,
       Om_ij = A_ij D_ij / (D_ij^2 + delta^2) (i != j), delta = c mean|a|,
   capped at ||Om||_2 <= mu_max, then R <- (I + Om + Om^2 / 2) R plus one
   Newton-Schulz re-orthogonalisation.  Om is the first-order eigenvector
   perturbation that cancels A's off-diagonal part, damped where eigenvalues
   are close, and the cap bounds how far the basis can rotate in one step.

4. Clip in that basis.  w = P d (the preconditioned Nesterov update), s <- EMA of
   mean(w^2), W = w / sqrt(s), z = R_L W R_R^T, and the update is
       u = sqrt(s) R_L^T clip(z, -tau, tau) R_R.
   Plain PSGD cannot tell rotations apart (every frame of the whitened step is a
   gauge); an elementwise stage can, and the eigenbasis of PSGD's own factors is
   the frame where it helps (the post's §3 and §11).

5. Step.  lr_eff = lr min(1, clip / RMS(u over ALL matrices jointly)), and
   W <- (1 - lr wd) W - lr_eff u.

The 20k result used lr 4e-3 (warmup 1000 steps, then cosine to 0), wd 0.3,
lr_p 0.3, beta = nu = 0.95, tau = 2, mu_max = 0.5, c = 0.1, s-EMA 0.99, joint
clip 1, on the hidden matrices of a width-512, 8-layer decoder (embeddings, head
and vectors on AdamW).  These are the defaults below.

Run `python psgd_eigenbasis_clip.py` for a small self-test on a matrix
regression problem (CPU, under a minute).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

_HI = jax.lax.Precision.HIGHEST
TINY = float(jnp.finfo(jnp.float32).tiny)


def _mm(a, b):
    return jnp.matmul(a, b, precision=_HI)


# ----------------------------------------------------------------- spectral-norm lower bounds (as in psgd.py)
def _norm_lower_bound(A, diag_scale):
    safe = jnp.where(diag_scale > TINY, diag_scale, 1.0)
    An = A / safe
    j = jnp.argmax(jnp.sum(An * An, axis=1))
    x = An[j] @ An
    val = safe * jnp.linalg.norm((x / jnp.linalg.norm(x)) @ An)
    return jnp.where(diag_scale > TINY, val, diag_scale)


def norm_lower_bound_spd(A):
    """Cheap lower bound on ||A||_2 for symmetric positive semidefinite A."""
    return _norm_lower_bound(A, jnp.max(jnp.diagonal(A)))


def norm_lower_bound_skew(A):
    """Cheap lower bound on ||A||_2 for skew-symmetric A."""
    return _norm_lower_bound(A, jnp.max(jnp.abs(A)))


# ----------------------------------------------------------------- PSGD Kronecker whitening, Li's criterion, EQ chart
def precond(Q, G):
    """P G = (Q_L^T Q_L) G (Q_R^T Q_R)."""
    qL, qR = Q
    return _mm(_mm(qL.T, _mm(qL, G)), _mm(qR.T, qR))


def _right_solve_upper(B, A):
    """B A^-1 for upper-triangular A."""
    return solve_triangular(A, B.T, trans=1, lower=False).T


def fit_q(Q, L, G, V, lr_p=0.3, betaL=0.9, damping=1e-9, balance=False):
    """One Lie-group step of (Q_L, Q_R) on Li's criterion, gradient-whitening form (h = G + damping V)."""
    qL, qR = Q
    A = _mm(_mm(qL, G + damping * V), qR.T)
    B = _right_solve_upper(_right_solve_upper(V.T, qL).T, qR)       # Q_L^-T V Q_R^-1
    out_Q, out_L = [], []
    for i, q in enumerate(Q):
        t1 = _mm(A, A.T) if i == 0 else _mm(A.T, A)
        t2 = _mm(B, B.T) if i == 0 else _mm(B.T, B)
        ell = norm_lower_bound_spd(t1 + t2)
        Li = jnp.maximum(betaL * L[i] + (1 - betaL) * ell, ell)
        out_Q.append(q - lr_p / Li * _mm(jnp.triu(t1 - t2), q))
        out_L.append(Li)
    # rare factor-norm balancing (the Kronecker product is unchanged)
    norms = [jnp.max(jnp.abs(q)) for q in out_Q]
    g = jnp.sqrt(norms[0] * norms[1])
    out_Q = [jnp.where(balance, q * (g / n), q) for q, n in zip(out_Q, norms)]
    return out_Q, out_L


# ----------------------------------------------------------------- online eigenbasis on SO(d)
def _ns_orth(R):
    """One cubic Newton-Schulz step to the nearest orthogonal matrix (R already near-orthogonal)."""
    return 1.5 * R - 0.5 * _mm(R, _mm(R.T, R))


def jacobi_lie_step(R, q, c=0.1, mu_max=0.5):
    """One damped Jacobi/Newton step of R (rows = basis) towards the eigenbasis of P = q^T q, move capped at mu_max."""
    Bq = _mm(q, R.T)
    A = _mm(Bq.T, Bq)                                               # R P R^T
    a = jnp.diag(A)
    D = a[:, None] - a[None, :]
    delta = c * jnp.mean(jnp.abs(a))
    Om = A * D / (D * D + delta * delta + 1e-30)
    Om = Om * (1.0 - jnp.eye(A.shape[0], dtype=A.dtype))           # skew: A symmetric, D antisymmetric
    Om = Om * jnp.minimum(1.0, mu_max / jnp.maximum(norm_lower_bound_skew(Om), 1e-30))
    OR = _mm(Om, R)
    return _ns_orth(R + OR + 0.5 * _mm(Om, OR))


def offdiag_mass(R, q):
    """||offdiag(R P R^T)||_F / ||R P R^T||_F: 0 when R diagonalises P = q^T q."""
    Bq = _mm(q, R.T)
    A = _mm(Bq.T, Bq)
    return jnp.sqrt(jnp.sum((A - jnp.diag(jnp.diag(A))) ** 2) / jnp.maximum(jnp.sum(A * A), 1e-30))


# ----------------------------------------------------------------- the optimizer
DEFAULTS = dict(lr_p=0.3, betaL=0.9, damping=1e-9, beta=0.95, nu=0.95, tau=2.0, mu_max=0.5, c=0.1,
                s_beta=0.99, clip=1.0, wd=0.3, balance_prob=0.01)


def init(params):
    """params: dict of 2-D arrays (the hidden weight matrices)."""
    st = {"t": jnp.zeros((), jnp.int32)}
    for k, W in params.items():
        m, n = W.shape
        st[k] = {"Q": [jnp.eye(m), jnp.eye(n)], "L": [jnp.zeros(()), jnp.zeros(())],
                 "R": [jnp.eye(m), jnp.eye(n)], "s": jnp.zeros(()), "mu": jnp.zeros((m, n))}
    return st


def update(params, grads, state, key, lr, draws=None, **hp):
    """One step.  Returns (new params, new state, stats).  lr is the scheduled learning rate for this step.
    draws: optional {name: (probe V, balance flag)} replacing the random draws (for parity tests)."""
    h = {**DEFAULTS, **hp}
    t = state["t"]
    first = t == 0
    tf = t.astype(jnp.float32)
    beta_t = jnp.minimum(tf / (1 + tf), h["beta"])
    # first step: Q = sqrt(s) I per factor, s from the largest mean |g|^4 over all matrices
    s0 = (jnp.max(jnp.stack([jnp.mean(jnp.abs(g) ** 4) for g in grads.values()])) + h["damping"] ** 4) ** (-1 / 8)
    f = jnp.where(first, jnp.sqrt(s0), 1.0)
    new, ups, mass = {"t": t + 1}, {}, []
    keys = jax.random.split(key, 2 * len(params))
    for i, k in enumerate(params):
        b, G = state[k], grads[k]
        mu = beta_t * b["mu"] + (1 - beta_t) * G
        d = h["nu"] * mu + (1 - h["nu"]) * G                         # Nesterov blend
        if draws is None:
            V = jax.random.normal(keys[2 * i], G.shape)
            bal = jax.random.uniform(keys[2 * i + 1]) < h["balance_prob"]
        else:
            V, bal = draws[k]
        Q, L = fit_q([q * f for q in b["Q"]], b["L"], G, V, h["lr_p"], h["betaL"], h["damping"], bal)
        RL = jacobi_lie_step(b["R"][0], Q[0], h["c"], h["mu_max"])
        RR = jacobi_lie_step(b["R"][1], Q[1], h["c"], h["mu_max"])
        w = precond(Q, d)
        ms = jnp.mean(w * w)
        s = jnp.where(first, ms, h["s_beta"] * b["s"] + (1 - h["s_beta"]) * ms)
        rs = jnp.sqrt(jnp.maximum(s, 1e-30))
        z = _mm(_mm(RL, w / rs), RR.T)
        ups[k] = rs * _mm(_mm(RL.T, jnp.clip(z, -h["tau"], h["tau"])), RR)
        new[k] = {"Q": Q, "L": L, "R": [RL, RR], "s": s, "mu": mu}
        mass.append(offdiag_mass(RL, Q[0]))
    nparam = sum(u.size for u in ups.values())
    amp = jnp.sqrt(sum(jnp.sum(u * u) for u in ups.values()) / nparam)
    lr_eff = lr * jnp.minimum(1.0, h["clip"] / jnp.maximum(amp, 1e-30))
    out = {k: params[k] * (1 - lr * h["wd"]) - lr_eff * ups[k] for k in params}
    return out, new, {"update_rms": amp, "basis_offdiag": jnp.mean(jnp.stack(mass))}


# ----------------------------------------------------------------- self-test
if __name__ == "__main__":
    # Matrix regression Y = X W* + noise with ill-conditioned inputs and outputs, two weight matrices.
    key = jax.random.PRNGKey(0)
    m, n, N = 48, 32, 4096
    k1, k2, k3, k4 = jax.random.split(key, 4)
    cx = jnp.logspace(0, -2, m)
    Wt = {"a": jax.random.normal(k1, (m, n)) / jnp.sqrt(m), "b": jax.random.normal(k2, (m, n)) / jnp.sqrt(m)}
    X = jax.random.normal(k3, (N, m)) * cx
    Ys = {kk: _mm(X, w) * jnp.logspace(0, -1, n) for kk, w in Wt.items()}

    def loss(p, idx):
        return sum(jnp.mean((_mm(X[idx], p[kk]) * jnp.logspace(0, -1, n) - Ys[kk][idx]) ** 2) for kk in p)

    params = {kk: jnp.zeros((m, n)) for kk in Wt}
    st = init(params)
    step = jax.jit(lambda p, s, kk, lr, idx: (lambda g: update(p, g, s, kk, lr, wd=0.0))(jax.grad(loss)(p, idx)))
    full = jnp.arange(N)
    print(f"step    0  loss {float(loss(params, full)):.3e}")
    for it in range(1, 601):
        key, kb, ku = jax.random.split(key, 3)
        idx = jax.random.choice(kb, N, (256,), replace=False)
        lr = 0.02 * min(1.0, it / 50) * 0.5 * (1 + jnp.cos(jnp.pi * it / 600))
        params, st, info = step(params, st, ku, lr, idx)
        if it % 150 == 0:
            print(f"step {it:4d}  loss {float(loss(params, full)):.3e}  update RMS {float(info['update_rms']):.3f}  "
                  f"basis off-diagonal mass {float(info['basis_offdiag']):.3f}")
