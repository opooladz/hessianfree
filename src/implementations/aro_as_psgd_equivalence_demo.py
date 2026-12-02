import numpy as np


def random_rotation(m: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, m))
    Q, R = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def aro_rownorm_update(M: np.ndarray, R: np.ndarray, eta: float = 1.0, eps: float = 1e-12):
    X = R.T @ M
    A = np.diag(np.sqrt(M.shape[1]) / (np.linalg.norm(X, axis=1) + eps))
    return -eta * (R @ (A @ X))


def psgd_rownorm_update(M: np.ndarray, R: np.ndarray, eta: float = 1.0, eps: float = 1e-12):
    X = R.T @ M
    A = np.diag(np.sqrt(M.shape[1]) / (np.linalg.norm(X, axis=1) + eps))
    P_left = R @ A @ R.T
    return -eta * (P_left @ M)


def aro_sign_update(M: np.ndarray, R: np.ndarray, eta: float = 1.0, eps: float = 1e-8):
    X = R.T @ M
    return -eta * (R @ (X / (np.abs(X) + eps)))


def psgd_sign_update(M: np.ndarray, R: np.ndarray, eta: float = 1.0, eps: float = 1e-8):
    m, n = M.shape
    X = R.T @ M
    vecX = X.reshape(-1, order="F")
    vecM = M.reshape(-1, order="F")
    Rbig = np.kron(np.eye(n), R)
    D = np.diag(1.0 / (np.abs(vecX) + eps))
    step = -eta * (Rbig @ D @ Rbig.T @ vecM)
    return step.reshape(m, n, order="F")


def aro_adam_update(M: np.ndarray, R: np.ndarray, V: np.ndarray, eta: float = 1.0, eps: float = 1e-8):
    X = R.T @ M
    return -eta * (R @ (X / np.sqrt(V + eps)))


def psgd_adam_update(M: np.ndarray, R: np.ndarray, V: np.ndarray, eta: float = 1.0, eps: float = 1e-8):
    m, n = M.shape
    vecM = M.reshape(-1, order="F")
    vecV = V.reshape(-1, order="F")
    Rbig = np.kron(np.eye(n), R)
    D = np.diag(1.0 / np.sqrt(vecV + eps))
    step = -eta * (Rbig @ D @ Rbig.T @ vecM)
    return step.reshape(m, n, order="F")


def sinkhorn_base_and_operator(X: np.ndarray, num_iters: int = 5, eps: float = 1e-12):
    """Algorithm 1 in the ARO paper: simultaneous row/column l2 normalization."""
    m, n = X.shape
    X_iter = X.copy()
    D_total = np.eye(m * n)

    for _ in range(num_iters):
        A = np.diag(1.0 / (np.linalg.norm(X_iter, axis=1) + eps))
        B = np.diag(1.0 / (np.linalg.norm(X_iter, axis=0) + eps))
        X_iter = A @ X_iter @ B
        D_total = np.kron(B.T, A) @ D_total

    return X_iter, D_total


def aro_sinkhorn_update(M: np.ndarray, R: np.ndarray, eta: float = 1.0, num_iters: int = 5, eps: float = 1e-12):
    X = R.T @ M
    X_sink, _ = sinkhorn_base_and_operator(X, num_iters=num_iters, eps=eps)
    return -eta * (R @ X_sink)


def psgd_sinkhorn_update(M: np.ndarray, R: np.ndarray, eta: float = 1.0, num_iters: int = 5, eps: float = 1e-12):
    m, n = M.shape
    vecM = M.reshape(-1, order="F")
    X = R.T @ M
    _, D = sinkhorn_base_and_operator(X, num_iters=num_iters, eps=eps)
    Rbig = np.kron(np.eye(n), R)
    step = -eta * (Rbig @ D @ Rbig.T @ vecM)
    return step.reshape(m, n, order="F")


def rel_err(A: np.ndarray, B: np.ndarray) -> float:
    return np.linalg.norm(A - B) / (np.linalg.norm(B) + 1e-12)


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    m, n = 5, 3
    M = rng.standard_normal((m, n))
    R = random_rotation(m, seed=1)
    V = np.abs(rng.standard_normal((m, n))) + 0.1

    results = {}

    d_aro = aro_rownorm_update(M, R)
    d_psgd = psgd_rownorm_update(M, R)
    results["RowNorm"] = rel_err(d_aro, d_psgd)

    d_aro = aro_sign_update(M, R)
    d_psgd = psgd_sign_update(M, R)
    results["Sign"] = rel_err(d_aro, d_psgd)

    d_aro = aro_adam_update(M, R, V)
    d_psgd = psgd_adam_update(M, R, V)
    results["Adam"] = rel_err(d_aro, d_psgd)

    d_aro = aro_sinkhorn_update(M, R)
    d_psgd = psgd_sinkhorn_update(M, R)
    results["Sinkhorn"] = rel_err(d_aro, d_psgd)

    for name, err in results.items():
        print(f"{name} relative error: {err:.3e}")

    failing = {name: err for name, err in results.items() if err > 1e-12}
    if failing:
        raise SystemExit(f"verification failed: {failing}")

    print("Verified base rules at machine precision:", ", ".join(results))
