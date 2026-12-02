#!/usr/bin/env python3
"""Numerical checks for the schedule-free / hyperball post.

1. Schedule-Free SGD == momentum form on y (Morwani et al. 2025 algebra), for ANY c_t and ANY gamma_t:
       m_t     = (1 - c_t) (gamma_{t-1}/gamma_t) m_{t-1} + g_t
       y_{t+1} = y_t - gamma_t [ (1 - beta) g_t + beta c_{t+1} m_t ]
2. Constant gamma, constant c = 1 - beta: identical iterates to Nesterov in lerp form (the Muon code's
       mhat = mu mhat + (1 - mu) g ;  theta -= lr [ (1 - mu) g + mu mhat ] ),  mu = beta.
   With c = 1 - mu but beta != mu it is QHM (nu = beta), not Nesterov.
3. nlerp vs slerp on the sphere: normalize((1-c) a + c b) sits at angle phi from a with
       phi / theta = c [ 1 - (1-c)(1-2c) theta^2 / 6 ] + O(theta^4).
4. On one great circle, slerp-Schedule-Free with exp-map steps is Euclidean Schedule-Free on the angle, exactly.
"""
import numpy as np

rng = np.random.default_rng(0)
d, T = 7, 60
H = rng.standard_normal((d, d)); H = H @ H.T / d + 0.1 * np.eye(d)
grad = lambda w, k: H @ w + 0.3 * np.sin(k + np.arange(d))   # deterministic "stochastic" gradient


def sf(beta, cs, gams, w0):
    z = x = w0.copy(); ys = []
    for t in range(T):
        y = (1 - beta) * z + beta * x; ys.append(y)
        z = z - gams[t] * grad(y, t)
        x = (1 - cs[t + 1]) * x + cs[t + 1] * z
    return np.array(ys)


def momentum_form(beta, cs, gams, w0):
    y = w0.copy(); m = np.zeros(d); ys = []
    for t in range(T):
        ys.append(y); g = grad(y, t)
        m = ((1 - cs[t]) * gams[t - 1] / gams[t] * m if t > 0 else 0 * m) + g
        y = y - gams[t] * ((1 - beta) * g + beta * cs[t + 1] * m)
    return np.array(ys)


w0 = rng.standard_normal(d)
cs = np.array([1.0] + [1.0 / (t + 1) for t in range(1, T + 2)])     # c_{t+1} = 1/(t+1), c_1 = 1
gams = 0.05 * np.minimum(1, (np.arange(T) + 1) / 10) * (1 + 0.3 * np.cos(np.arange(T)))   # warmup + wiggle
e1 = np.abs(sf(0.9, cs, gams, w0) - momentum_form(0.9, cs, gams, w0)).max()
print("1. SF == momentum form (c=1/t, varying gamma): max |diff| = %.2e" % e1)


def nesterov_lerp(mu, lr, w0, nu=None):
    nu = mu if nu is None else nu
    w = w0.copy(); mh = np.zeros(d); ws = []
    for t in range(T):
        ws.append(w); g = grad(w, t)
        mh = mu * mh + (1 - mu) * g
        w = w - lr * ((1 - nu) * g + nu * mh)
    return np.array(ws)


mu, lr = 0.9, 0.05
cc = np.full(T + 2, 1 - mu); cc[0] = 1.0
e2 = np.abs(sf(mu, cc, np.full(T, lr), w0) - nesterov_lerp(mu, lr, w0)).max()
e2b = np.abs(sf(0.7, cc, np.full(T, lr), w0) - nesterov_lerp(mu, lr, w0, nu=0.7)).max()
e2c = np.abs(sf(0.7, cc, np.full(T, lr), w0) - nesterov_lerp(mu, lr, w0)).max()
print("2. SF(beta=mu, c=1-mu) == Nesterov-lerp(mu): %.2e ; SF(beta=0.7,c=0.1) == QHM(nu=0.7): %.2e ; vs Nesterov: %.2e"
      % (e2, e2b, e2c))

for c in (0.01, 0.1, 0.3):
    for th in (0.05, 0.2):
        a = np.array([1.0, 0.0]); b = np.array([np.cos(th), np.sin(th)])
        v = (1 - c) * a + c * b
        phi = np.arctan2(v[1], v[0])
        pred = c * (1 - (1 - c) * (1 - 2 * c) * th ** 2 / 6)
        print("3. c=%.2f theta=%.2f: phi/theta=%.6f  prediction=%.6f  slerp=%.6f" % (c, th, phi / th, pred, c))

# 4. great circle: state is an angle; slerp = lerp of angles, exp-map step = angle step
f = lambda a: 1 - np.cos(a - 1.0)            # loss on the circle, minimised at angle 1
df = lambda a, k: np.sin(a - 1.0) + 0.2 * np.sin(k)
P = lambda a: np.array([np.cos(a), np.sin(a), 0.0])
slerp = lambda p, q, s: (np.sin((1 - s) * np.arccos(np.clip(p @ q, -1, 1))) * p + np.sin(s * np.arccos(np.clip(p @ q, -1, 1))) * q) / np.sin(np.arccos(np.clip(p @ q, -1, 1)))
za = xa = 0.0; zs = xs = P(0.0); err = 0.0
for t in range(40):
    beta, c, gam = 0.9, 1.0 / (t + 2), 0.1
    ya = (1 - beta) * za + beta * xa
    ys = slerp(zs, xs, beta) if np.arccos(np.clip(zs @ xs, -1, 1)) > 1e-9 else zs
    ang_y = np.arctan2(ys[1], ys[0]); err = max(err, abs(ang_y - ya))
    gz = df(ya, t)
    za -= gam * gz
    tang = np.array([-np.sin(np.arctan2(zs[1], zs[0])), np.cos(np.arctan2(zs[1], zs[0])), 0.0])
    zs = np.cos(gam * gz) * zs - np.sin(gam * gz) * tang                  # exp map
    xa = (1 - c) * xa + c * za
    xs = slerp(xs, zs, c) if np.arccos(np.clip(zs @ xs, -1, 1)) > 1e-9 else zs
print("4. great circle: max |angle(y_sphere) - y_angle| = %.2e" % err)
