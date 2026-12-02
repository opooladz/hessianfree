#!/usr/bin/env python3
"""Two numerical checks for posts/procrustes-preconditioning.qmd (§8, §6, §10).

(A) Muon's five-step tuned quintic Newton–Schulz map, coefficients
    (a, b, c) = (3.4445, -4.7750, 2.0315), as a map on normalized singular
    values σ ∈ [1e-3, 1]:
      - the exact scalar map φ⁵(σ), φ(s) = a s + b s³ + c s⁵, in float64;
      - the same five steps run as matrix products on a 512 × 1024 matrix with
        prescribed singular values (log-spaced on [1e-3, 1], random singular
        bases, generator 0), in float64 and in bfloat16 (input cast to bf16,
        every product in bf16 — Muon's usual setting), on CPU; the output's
        singular values are compared with φ⁵ and with 1 (the polar factor).
    Worst-case polar error max |φ⁵(σ) − 1| is reported on [1e-3, 1],
    [1e-2, 1] and [0.1, 1].
(B) Wall clock of the dense residual action (Y Yᵀ) Q (materialized d × d Gram,
    then a d × d product) against the associative Y (Yᵀ Q), for
    d ∈ {1024, 4096, 8192}, r ∈ {1, 16, 128, d}; float32 on CPU (2 threads)
    and on the Apple MPS GPU, float64 on CPU for d ≤ 4096.  Median of
    `reps` timed repetitions after one warm-up.  The machine was shared with
    other jobs, so absolute times are indicative; the ratios are the point.

Writes assets/images/procrustes_ns_timing.json and procrustes_ns_map.png.
Run: python3.13 exp_procrustes_ns_timing.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images"))
torch.set_num_threads(2)

A_, B_, C_ = 3.4445, -4.7750, 2.0315
C_BG, C_TEXT, C_PSGD, C_CMP, C_ACC = "#e8e4df", "#12151a", "#7a3535", "#4c5159", "#8a6f4d"


def phi5(s: np.ndarray) -> np.ndarray:
    for _ in range(5):
        s = A_ * s + B_ * s ** 3 + C_ * s ** 5
    return s


def ns5_matrix(X: torch.Tensor) -> torch.Tensor:
    """Five quintic steps exactly as Muon writes them, without the Frobenius
    normalization (X is already scaled so that its singular values are the test values)."""
    for _ in range(5):
        A = X @ X.T
        X = A_ * X + (B_ * A + C_ * A @ A) @ X
    return X


def ns_map() -> dict:
    s = np.logspace(-3, 0, 400)
    exact = phi5(s.copy())
    m, n = 512, 1024
    g = np.random.default_rng(0)
    U = np.linalg.qr(g.standard_normal((m, m)))[0]
    V = np.linalg.qr(g.standard_normal((n, m)))[0]
    sig = np.logspace(-3, 0, m)[::-1].copy()
    X = (U * sig) @ V.T
    res = {}
    for name, dt in [("fp64", torch.float64), ("bf16", torch.bfloat16)]:
        Y = ns5_matrix(torch.tensor(X).to(dt)).double().numpy()
        # singular values of the output measured in the input's singular basis (diag of UᵀYV);
        # off-diagonal mass = how far the output left the input's singular bases
        D = U.T @ Y @ V
        d = np.diag(D)
        off = np.linalg.norm(D - np.diag(d)) / np.linalg.norm(D)
        polar = U @ V.T
        res[name] = {"sigma_in": sig.tolist(), "sigma_out": d.tolist(),
                     "offdiag_rel": float(off),
                     "polar_err_spec": float(np.linalg.norm(Y - polar, 2)),
                     "max_dev_from_phi5": float(np.max(np.abs(d - phi5(sig.copy()))))}

    def band(lo, vals_in, vals_out):
        mask = vals_in >= lo
        return {"min": float(vals_out[mask].min()), "max": float(vals_out[mask].max()),
                "max_abs_polar_err": float(np.max(np.abs(vals_out[mask] - 1)))}
    out = {"coefficients": [A_, B_, C_], "steps": 5,
           "scalar_fp64": {"sigma": s.tolist(), "phi5": exact.tolist(),
                           "bands": {str(lo): band(lo, s, exact) for lo in (1e-3, 1e-2, 1e-1)}},
           "matrix": {k: {**v, "bands": {str(lo): band(lo, np.array(v["sigma_in"]), np.array(v["sigma_out"]))
                                          for lo in (1e-3, 1e-2, 1e-1)}} for k, v in res.items()},
           "matrix_shape": [m, n]}
    return out


def _time(fn, sync, reps):
    fn(); sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def timing() -> list[dict]:
    rows = []
    configs = [("cpu", torch.float32), ("mps", torch.float32), ("cpu", torch.float64)]
    for dev, dt in configs:
        if dev == "mps" and not torch.backends.mps.is_available():
            continue
        sync = (lambda: torch.mps.synchronize()) if dev == "mps" else (lambda: None)
        for d in (1024, 4096, 8192):
            if dt == torch.float64 and d > 4096:
                continue
            for r in (1, 16, 128, d):
                g = torch.Generator().manual_seed(0)
                Y = torch.randn(d, r, generator=g, dtype=dt).to(dev)
                Q = torch.randn(d, d, generator=g, dtype=dt).to(dev)
                reps = 3 if d * d * min(r, d) > 1e10 or d == 8192 else 7
                t_mat = _time(lambda: (Y @ Y.T) @ Q, sync, reps)
                t_assoc = _time(lambda: Y @ (Y.T @ Q), sync, reps)
                rows.append({"device": dev, "dtype": str(dt).replace("torch.", ""), "d": d, "r": r,
                             "t_materialized_s": t_mat, "t_associative_s": t_assoc, "speedup": t_mat / t_assoc, "reps": reps})
                print(f"{dev} {dt} d={d} r={r}: (YYᵀ)Q {t_mat*1e3:.2f} ms  Y(YᵀQ) {t_assoc*1e3:.2f} ms  ×{t_mat/t_assoc:.1f}", flush=True)
                del Y, Q
    return rows


def plot(nsm: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG, "text.color": C_TEXT,
                         "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT, "axes.edgecolor": "#d4cfc9",
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "sans-serif", "font.size": 11,
                         "savefig.dpi": 180})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sc = nsm["scalar_fp64"]
    ax.semilogx(sc["sigma"], sc["phi5"], color=C_PSGD, lw=2.2, label="scalar map φ⁵(σ), float64")
    for k, c, mk in [("fp64", C_CMP, "o"), ("bf16", C_ACC, "x")]:
        v = nsm["matrix"][k]
        ax.semilogx(v["sigma_in"][::8], v["sigma_out"][::8], mk, color=c, ms=4, alpha=0.85,
                    label=f"512×1024 matrix, {k} products")
    ax.axhline(1.0, color=C_TEXT, lw=0.9, ls="--", alpha=0.6, label="polar factor (σ ↦ 1)")
    ax.set_xlabel("normalized input singular value σ")
    ax.set_ylabel("output singular value after 5 steps")
    ax.set_title("Muon's tuned quintic Newton–Schulz, five steps", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    nsm = ns_map()
    for k in ("1e-3", "0.01", "0.1"):
        key = {"1e-3": "0.001", "0.01": "0.01", "0.1": "0.1"}[k]
        print("band", key, "scalar", nsm["scalar_fp64"]["bands"][key],
              "| fp64", nsm["matrix"]["fp64"]["bands"][key], "| bf16", nsm["matrix"]["bf16"]["bands"][key])
    for k in ("fp64", "bf16"):
        m = nsm["matrix"][k]
        print(k, "offdiag", m["offdiag_rel"], "polar spec err", m["polar_err_spec"], "max dev from phi5", m["max_dev_from_phi5"])
    rows = timing()
    json.dump({"ns_map": nsm, "timing": rows}, open(os.path.join(OUT, "procrustes_ns_timing.json"), "w"))
    plot(nsm, os.path.join(OUT, "procrustes_ns_map.png"))


if __name__ == "__main__":
    main()
