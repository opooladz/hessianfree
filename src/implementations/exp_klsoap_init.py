#!/usr/bin/env python3
"""KL-SOAP basis tracking from a zero start versus an RMS start (numpy, float64).

KL-SOAP (Khona et al. 2026, arXiv:2607.20548; NVIDIA Emerging-Optimizers) keeps KL-Shampoo factors
    L <- b L + (1-b)/n * G R^{-1} G^T,   R <- b R + (1-b)/m * G^T L^{-1} G,
applying each inverse through the current basis Q and clamped eigenvalue estimates lambda, and refreshes
Q by one QR power-iteration step per step (eigh at step 1). The reference starts lambda at 0, so the
first inverse is clamp(0, eps)^{-1} = 1/eps. This script measures how well the top-k left basis tracks
the true one (mean cosine of principal angles) from that zero start and from lambda_0 = RMS(G_1).

Output: assets/images/klsoap_init.json
"""
import json, os
import numpy as np

STEPS = (1, 10, 50, 100, 200, 400, 800)


def run(m, n, gscale, init, seed, T=800, beta=0.95, eps=1e-8, k=8):
    rng = np.random.default_rng(seed)
    Ua, _ = np.linalg.qr(rng.standard_normal((m, m)))
    Ub, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Ua * np.sqrt(np.logspace(0, -2, m))
    B = Ub * np.sqrt(np.logspace(0, -2, n))
    L = np.zeros((m, m)); R = np.zeros((n, n))
    QL = np.eye(m); QR = np.eye(n); eL = np.zeros(m); eR = np.zeros(n)
    out = {}
    for t in range(1, T + 1):
        G = gscale * A @ rng.standard_normal((m, n)) @ B.T
        if t == 1 and init == "rms":
            eL[:] = eR[:] = np.sqrt(np.mean(G ** 2))
        bh = 1 - (1 - beta) / (1 - beta ** t)
        CL = (QL / np.maximum(eL, eps)) @ QL.T / m
        CR = (QR / np.maximum(eR, eps)) @ QR.T / n
        L = bh * L + (1 - bh) * G @ CR @ G.T
        R = bh * R + (1 - bh) * G.T @ CL @ G
        if t == 1:
            eL, QL = np.linalg.eigh(L); eR, QR = np.linalg.eigh(R)
        else:
            QL = np.linalg.qr(L @ QL)[0]; QR = np.linalg.qr(R @ QR)[0]
            eL = np.einsum("ij,ik,kj->j", QL, L, QL); eR = np.einsum("ij,ik,kj->j", QR, R, QR)
        if t in STEPS:
            idx = np.argsort(-eL)[:k]
            out[t] = float(np.linalg.svd(Ua[:, :k].T @ QL[:, idx], compute_uv=False).mean())
    return out


def main():
    res = {}
    for shape in ((96, 96), (64, 192)):
        for g in (1e-2, 1e-5):
            for init in ("zero", "rms"):
                runs = [run(*shape, g, init, s) for s in range(5)]
                key = f"{shape[0]}x{shape[1]}|g={g:g}|{init}"
                res[key] = {str(t): [round(np.median([r[t] for r in runs]), 3),
                                     round(min(r[t] for r in runs), 3), round(max(r[t] for r in runs), 3)]
                            for t in STEPS}
                print(key, {t: v[0] for t, v in res[key].items()})
    path = os.path.join(os.path.dirname(__file__), "../../assets/images/klsoap_init.json")
    json.dump({"metric": "mean cosine of principal angles, top-8 left basis vs truth; [median, min, max] over 5 seeds",
               "steps": list(STEPS), "results": res}, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
