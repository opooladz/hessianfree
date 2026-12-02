"""
Extended PRISM vs PSGD benchmark — bigger matrices, more seeds, multiple sizes.
Uses the blog's standard plot palette.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Blog palette ──
C_PSGD = "#7a3535"
C_OTHER = "#4c5159"
C_BG = "#e8e4df"
C_TEXT = "#12151a"
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "assets" / "images"

plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
    "text.color": C_TEXT, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT, "ytick.color": C_TEXT,
    "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9", "grid.alpha": 0.5,
    "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ── Utilities ──

def rand_orth(n, rng):
    A = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(A)
    s = np.sign(np.diag(R)); s[s == 0] = 1.0
    return Q * s

def invsqrt_spd(A, eps=1e-9):
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A + eps * np.eye(A.shape[0]))
    w = np.clip(w, eps, None)
    return (V * (w ** -0.5)) @ V.T

def best_scale(X, T, eps=1e-12):
    return float((X * T).sum() / ((X * X).sum() + eps))

def rel_fro_err(A, B, eps=1e-12):
    return np.linalg.norm(A - B, "fro") / (np.linalg.norm(B, "fro") + eps)

# ── PRISM ──

def prism_update(M, D, gamma):
    H = M.T @ M + (gamma ** 2) * (D.T @ D)
    return M @ invsqrt_spd(H)

# ── PSGD ──

def norm_lb_spd(A, rng, k=8, hi=1):
    eps = np.finfo(A.dtype).eps
    nf = np.max(np.diag(A).real) + eps
    B = A / nf
    j = np.argmax(np.linalg.norm(B, axis=1))
    V = rng.standard_normal((k, B.shape[1])).astype(B.dtype)
    signs = np.sign(np.sum(B[j] * V, axis=1, keepdims=True)); signs[signs == 0] = 1.0
    V = B[j] + signs * V
    for _ in range(hi):
        V = V @ B; V /= np.linalg.norm(V, axis=1, keepdims=True) + eps; V = V @ B
    return nf * np.max(np.linalg.norm(V, axis=1))

def norm_lb_skh(A, rng, k=8, hi=1):
    eps = np.finfo(A.dtype).eps
    nf = np.max(np.abs(A)) + eps
    B = A / nf
    j = np.argmax(np.linalg.norm(B, axis=1))
    V = rng.standard_normal((k, B.shape[1])).astype(B.dtype)
    signs = np.sign(np.sum(B[j] * V, axis=1, keepdims=True)); signs[signs == 0] = 1.0
    V = B[j] + signs * V
    for _ in range(hi):
        V = V @ B; V /= np.linalg.norm(V, axis=1, keepdims=True) + eps; V = V @ B
    return nf * np.max(np.linalg.norm(V, axis=1))

def procrustes_step(Q, rng):
    R = Q.T - Q
    R /= norm_lb_skh(R, rng) + np.finfo(R.dtype).smallest_normal
    RQ = R @ Q; RRQ = R @ RQ
    tr_RQ = np.trace(RQ).real; tr_RRQ = np.trace(RRQ).real
    a = min(float(-tr_RQ / tr_RRQ), 1/8) if tr_RRQ < 0 else 1/8
    return Q + a * (RQ + 0.5 * a * RRQ)

def init_q(G, damping=1e-9):
    scale = (np.mean(np.abs(G) ** 4) + damping ** 4) ** (-1/8)
    return scale * np.eye(G.shape[0], dtype=G.dtype)

def psgd_step(G_obs, state, rng, lr=0.1, betaL=0.7):
    Q, L = state
    G = G_obs.T.copy()
    ts = G.shape[1]
    noise = rng.standard_normal(G.shape).astype(G.dtype)
    Gd = G + (1e-9 + np.finfo(G.dtype).eps * np.abs(G)) * noise
    Pg = Q.T @ (Q @ Gd)
    E = Pg @ Pg.T
    ell = norm_lb_spd(E, rng) + ts
    L = max(betaL * L + (1 - betaL) * ell, ell)
    Q = Q - (lr / L) * (E @ Q - ts * Q)
    Q = procrustes_step(Q, rng)
    return (Q, L)

def psgd_apply(Q, M):
    G = M.T.copy()
    return (Q.T @ (Q @ G)).T

# ── Trial ──

def run_trial(seed, n, m, gamma, lr_psgd=0.1, betaL=0.7, steps=300, burn=150, beta=0.9, noise_scale=1.0):
    rng = np.random.default_rng(seed)
    U = rand_orth(n, rng)[:, :m]
    V = rand_orth(m, rng)
    s = np.geomspace(8.0, 0.25, m)
    nu = np.geomspace(4.0, 0.05, m) * noise_scale
    C_half = V @ np.diag(np.sqrt(nu)) @ V.T
    signal = U @ np.diag(s) @ V.T
    oracle_pre = invsqrt_spd(signal.T @ signal + n * V @ np.diag(nu) @ V.T)
    target = signal @ oracle_pre

    mom = np.zeros((n, m))
    Q_state = (init_q(signal.T), 0.0)
    errs = []
    for t in range(steps):
        Z = rng.standard_normal((n, m))
        G = signal + Z @ C_half.T
        mom = beta * mom + (1 - beta) * G
        D = G - mom
        Q_state = psgd_step(G, Q_state, rng, lr=lr_psgd, betaL=betaL)
        Q, _ = Q_state
        X_prism = prism_update(mom, D, gamma)
        X_psgd = psgd_apply(Q, mom)
        a = best_scale(X_prism, target)
        b = best_scale(X_psgd, target)
        if t >= burn:
            errs.append((rel_fro_err(a * X_prism, target), rel_fro_err(b * X_psgd, target)))
    arr = np.array(errs)
    return arr[:, 0].mean(), arr[:, 1].mean()

# ── Main ──

def main():
    sizes = [(32, 16), (64, 32), (128, 64), (256, 128)]
    noise_scales = [0.25, 0.5, 1.0, 2.0]
    gammas = [0.1, 0.3, 0.5, 1.0]
    seeds = list(range(10))

    all_results = []

    for n, m in sizes:
        print(f"\n{'='*60}")
        print(f"Matrix size: {n}×{m}")
        print(f"{'='*60}")
        for noise_scale in noise_scales:
            best_prism = 1e9
            best_gamma = 0
            best_psgd = 0
            for gamma in gammas:
                vals = np.array([run_trial(s, n, m, gamma, noise_scale=noise_scale) for s in seeds])
                pm = vals[:, 0].mean()
                pg = vals[:, 1].mean()
                if pm < best_prism:
                    best_prism = pm
                    best_gamma = gamma
                    best_psgd = pg
            pct = 100 * (best_prism - best_psgd) / best_prism
            all_results.append({
                "size": f"{n}×{m}", "noise": noise_scale,
                "prism": best_prism, "psgd": best_psgd,
                "gamma": best_gamma, "pct": pct,
            })
            print(f"  noise={noise_scale:.2f}  PRISM={best_prism:.4f} (γ={best_gamma})  PSGD={best_psgd:.4f}  Δ={pct:+.1f}%")

    df = pd.DataFrame(all_results)
    df.to_csv(OUT_DIR / "prism_extended_results.csv", index=False)

    # ── Plot: one panel per matrix size ──
    fig, axes = plt.subplots(1, len(sizes), figsize=(4 * len(sizes), 4.5), sharey=True)
    for ax, (n, m) in zip(axes, sizes):
        sub = df[df["size"] == f"{n}×{m}"]
        x = np.arange(len(noise_scales))
        w = 0.32
        ax.bar(x - w/2, sub["prism"].values, w, color=C_OTHER, alpha=0.75, label="PRISM", edgecolor="none")
        ax.bar(x + w/2, sub["psgd"].values, w, color=C_PSGD, alpha=0.85, label="PSGD Q⁰·⁵ℰQ¹·⁵", edgecolor="none")
        for i, row in enumerate(sub.itertuples()):
            ax.annotate(f"−{row.pct:.0f}%", xy=(x[i] + w/2, row.psgd),
                xytext=(0, 5), textcoords="offset points",
                ha="center", fontsize=8, color=C_PSGD, fontweight="bold")
        ax.set_title(f"{n}×{m}", fontweight="bold", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in noise_scales], fontsize=9)
        ax.set_xlabel("Noise scale")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Mean error to oracle")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Stationary noise benchmark — PSGD vs PRISM", fontweight="bold", fontsize=14, y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "psgd_vs_prism_stationary_noise_best.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"\nSaved {out}")
    print("\nFull results:")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
