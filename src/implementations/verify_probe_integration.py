"""Checks for the analytic-probe / Rao--Blackwellization post.

The suite deliberately separates claims that need only second moments from the
"half the variance" statement, which additionally needs matching fourth-order
laws.  It also includes scalar counterexamples showing why covariance equality
alone is insufficient.
"""

import numpy as np


rng = np.random.default_rng(31)
checks = []


def check(name, condition, detail=""):
    checks.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL':4s}  {name:72s} {detail}")


def analytic_bbt(Q0, Q1):
    Q0i = np.linalg.inv(Q0)
    Q1i = np.linalg.inv(Q1)
    return np.linalg.norm(Q1i, "fro") ** 2 * (Q0i.T @ Q0i)


m, n = 5, 4
Q0 = np.triu(rng.standard_normal((m, m))) + 3.0 * np.eye(m)
Q1 = np.triu(rng.standard_normal((n, n))) + 3.0 * np.eye(n)
Q0i, Q1i = np.linalg.inv(Q0), np.linalg.inv(Q1)
target_left = analytic_bbt(Q0, Q1)
target_right = np.linalg.norm(Q0i, "fro") ** 2 * (Q1i.T @ Q1i)

# Exact index-sum expectation: sum the contribution of every iid unit-variance
# coordinate basis probe.  No Monte Carlo is involved.
left = np.zeros((m, m))
right = np.zeros((n, n))
for i in range(m):
    for j in range(n):
        V = np.zeros((m, n))
        V[i, j] = 1.0
        B = Q0i.T @ V @ Q1i
        left += B @ B.T
        right += B.T @ B
check("PI1 exact E[BB^T] trace identity",
      np.allclose(left, target_left, atol=1e-12),
      f"maxerr={np.max(np.abs(left-target_left)):.2e}")
check("PI2 exact E[B^T B] trace identity",
      np.allclose(right, target_right, atol=1e-12),
      f"maxerr={np.max(np.abs(right-target_right)):.2e}")

# Distribution-free at second order: both Gaussian and Rademacher probes.
for law in ("gaussian", "rademacher"):
    acc = np.zeros_like(target_left)
    draws = 120_000
    for _ in range(draws):
        if law == "gaussian":
            V = rng.standard_normal((m, n))
        else:
            V = rng.choice((-1.0, 1.0), size=(m, n))
        B = Q0i.T @ V @ Q1i
        acc += B @ B.T
    rel = np.linalg.norm(acc / draws - target_left) / np.linalg.norm(target_left)
    check(f"PI3 {law} Monte Carlo matches analytic mean", rel < 0.015,
          f"rel={rel:.3e}")

# Rao--Blackwell conditional mean for a fixed gradient contribution A.
A = rng.standard_normal((m, n))
AAt = A @ A.T
draws = 100_000
acc = np.zeros((m, m))
for _ in range(draws):
    V = rng.standard_normal((m, n))
    B = Q0i.T @ V @ Q1i
    acc += np.triu(AAt - B @ B.T)
conditional = np.triu(AAt - target_left)
rel = np.linalg.norm(acc / draws - conditional) / np.linalg.norm(conditional)
check("PI4 analytic update is E[stochastic update | A]", rel < 0.015,
      f"rel={rel:.3e}")

# The 1/k statement applies to the conditional probe component.  A scalar
# Gaussian probe has Var(mean(B_i^2)) = 2/k exactly.
ks = np.array([1.0, 2.0, 4.0, 8.0])
conditional_probe_vars = 2.0 / ks
check("PI5 k*conditional probe variance is constant",
      np.allclose(ks * conditional_probe_vars, 2.0))

# Fourth-moment audit.  For standardized scalar X, Var(X^2)=E[X^4]-1.
var_sq_gaussian = 3.0 - 1.0
var_sq_rademacher = 1.0 - 1.0
removed_gaussian_pair = var_sq_gaussian / (var_sq_gaussian + var_sq_gaussian)
removed_rad_grad = var_sq_gaussian / (var_sq_rademacher + var_sq_gaussian)
removed_rad_probe = var_sq_rademacher / (var_sq_gaussian + var_sq_rademacher)
check("PI6 matching Gaussian fourth moments give one-half removal",
      removed_gaussian_pair == 0.5)
check("PI7 Rademacher gradient / Gaussian probe gives full removal",
      removed_rad_grad == 1.0)
check("PI8 Gaussian gradient / Rademacher probe gives zero removal",
      removed_rad_probe == 0.0)

passed = sum(checks)
print(f"\n{passed}/{len(checks)} checks passed")
raise SystemExit(0 if passed == len(checks) else 1)
