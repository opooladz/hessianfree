"""
Extended experiments: PSGD Q0.5EQ1.5 vs Streaming SVD
Bigger matrices, more drift, additive noise, longer runs.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── palette (match the blog's dusty-rose aesthetic) ──
C_PSGD = "#7a3535"
C_STREAM = "#4c5159"
C_BG = "#e8e4df"
C_TEXT = "#12151a"
ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT,
    "ytick.color": C_TEXT,
    "axes.edgecolor": "#d4cfc9",
    "grid.color": "#d4cfc9",
    "grid.alpha": 0.5,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── Utilities ──

def colnorm(X, eps=1e-12):
    return X / (np.linalg.norm(X, axis=0, keepdims=True) + eps)

def true_polar_right(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt

def rel_fro_err(A, B, eps=1e-12):
    return np.linalg.norm(A - B, ord="fro") / (np.linalg.norm(B, ord="fro") + eps)

# ── Streaming SVD ──

def streaming_svd_step(M, V_prev):
    A = M.T @ colnorm(M @ V_prev)
    V, _ = np.linalg.qr(A, mode="reduced")
    U = colnorm(M @ V)
    return V, U @ V.T

# ── PSGD Q0.5EQ1.5 ──

def norm_lower_bound_spd(A, rng, k=32, half_iters=2):
    eps = np.finfo(A.dtype).eps
    nf = np.max(np.diag(A).real) + eps
    A = A / nf
    j = np.argmax(np.linalg.norm(A, axis=1))
    V = rng.standard_normal((k, A.shape[1])).astype(A.dtype)
    signs = np.sign(np.sum(A[j] * V, axis=1, keepdims=True))
    signs[signs == 0] = 1.0
    V = A[j] + signs * V
    for _ in range(half_iters):
        V = V @ A
        V /= np.linalg.norm(V, axis=1, keepdims=True) + eps
        V = V @ A
    return nf * np.max(np.linalg.norm(V, axis=1))

def norm_lower_bound_skh(A, rng, k=32, half_iters=2):
    eps = np.finfo(A.dtype).eps
    nf = np.max(np.abs(A)) + eps
    A = A / nf
    j = np.argmax(np.linalg.norm(A, axis=1))
    V = rng.standard_normal((k, A.shape[1])).astype(A.dtype)
    signs = np.sign(np.sum(A[j] * V, axis=1, keepdims=True))
    signs[signs == 0] = 1.0
    V = A[j] + signs * V
    for _ in range(half_iters):
        V = V @ A
        V /= np.linalg.norm(V, axis=1, keepdims=True) + eps
        V = V @ A
    return nf * np.max(np.linalg.norm(V, axis=1))

def procrustes_step2(Q, rng, max_step_size=1/8):
    R = Q.T - Q
    R /= norm_lower_bound_skh(R, rng) + np.finfo(R.dtype).smallest_normal
    RQ = R @ Q
    RRQ = R @ RQ
    tr_RQ = np.trace(RQ).real
    tr_RRQ = np.trace(RRQ).real
    a = min(float(-tr_RQ / tr_RRQ), max_step_size) if tr_RRQ < 0 else max_step_size
    return Q + a * (RQ + 0.5 * a * RRQ)

def init_q0p5eq1p5(G, damping=1e-9):
    scale = (np.mean(np.abs(G) ** 4) + damping**4) ** (-1/8)
    return scale * np.eye(G.shape[0], dtype=G.dtype)

def psgd_step(M, state, rng, lr=0.4, betaL=0.80, damping=1e-9):
    Q, L = state
    G = M.T.copy()
    target_scale = G.shape[1]
    noise = rng.standard_normal(G.shape).astype(G.dtype)
    Gd = G + (damping + np.finfo(G.dtype).eps * np.abs(G)) * noise
    Pg = Q.T @ (Q @ Gd)
    E = Pg @ Pg.T
    ell = norm_lower_bound_spd(E, rng) + target_scale
    L = max(betaL * L + (1 - betaL) * ell, ell)
    Q = Q - (lr / L) * (E @ Q - target_scale * Q)
    Q = procrustes_step2(Q, rng)
    X = (Q.T @ (Q @ G)).T
    return (Q, L), X

# ── Experiment runner ──

def run_trial(seed, steps, n, m, drift, obs_noise, lr, betaL):
    # Keep the matrix/observation stream independent of PSGD's internal
    # randomized norm estimator and damping probe.  Both compared methods see
    # exactly the same data, and adding/removing algorithm-side random draws can
    # no longer change the future benchmark stream.
    rng_data = np.random.default_rng(seed)
    rng_alg = np.random.default_rng(100_000 + seed)
    M = rng_data.standard_normal((n, m)).astype(np.float64)
    V = np.eye(m, dtype=np.float64)
    state = None

    rows = []
    for t in range(steps):
        if drift > 0 and t > 0:
            M = (1.0 - drift) * M + drift * rng_data.standard_normal((n, m))

        # Add observation noise (both methods see the same noisy M)
        M_obs = M + obs_noise * rng_data.standard_normal((n, m)) if obs_noise > 0 else M
        target = true_polar_right(M)  # ground truth from clean M

        # Initialize from the first matrix actually observed by both methods.
        # Using clean M here would leak the evaluation target in noisy rows.
        if state is None:
            state = (init_q0p5eq1p5(M_obs.T), 0.0)

        V, X_stream = streaming_svd_step(M_obs, V)
        state, X_psgd = psgd_step(M_obs, state, rng_alg, lr=lr, betaL=betaL)

        # At the whitening fixed point, X_psgd = sqrt(n) * polar(M), where
        # n is the number of columns in G = M.T (equivalently, rows of M).
        # Score with that known scale.  Do not fit a per-step scalar against
        # the clean target: doing so leaks the evaluation target into PSGD's
        # score and makes transient tracking errors look artificially small.
        X_psgd_scaled = X_psgd / np.sqrt(n)

        rows.append({
            "seed": seed, "step": t + 1,
            "stream_err": rel_fro_err(X_stream, target),
            "psgd_err": rel_fro_err(X_psgd_scaled, target),
        })
    return pd.DataFrame(rows)

def run_experiment(name, seeds, steps, n, m, drift, obs_noise, lr, betaL):
    raw = pd.concat([
        run_trial(s, steps, n, m, drift, obs_noise, lr, betaL) for s in seeds
    ], ignore_index=True)
    raw["experiment"] = name

    per_step = raw.groupby(["experiment", "step"], as_index=False).agg(
        stream_mean=("stream_err", "mean"), stream_std=("stream_err", "std"),
        psgd_mean=("psgd_err", "mean"), psgd_std=("psgd_err", "std"),
    )
    last10 = raw.groupby("seed").tail(min(10, steps))
    paired = last10.groupby("seed", as_index=False).agg(
        stream_last10=("stream_err", "mean"),
        psgd_last10=("psgd_err", "mean"),
    )
    paired["gap_stream_minus_psgd"] = paired["stream_last10"] - paired["psgd_last10"]
    gap_mean = float(paired["gap_stream_minus_psgd"].mean())
    gap_se = float(paired["gap_stream_minus_psgd"].std(ddof=1) / np.sqrt(len(paired)))
    summary = {
        "experiment": name, "n": n, "m": m, "drift": drift, "obs_noise": obs_noise,
        "stream_last10": last10["stream_err"].mean(),
        "psgd_last10": last10["psgd_err"].mean(),
        "paired_gap_stream_minus_psgd": gap_mean,
        "paired_gap_ci95_low": gap_mean - 1.96 * gap_se,
        "paired_gap_ci95_high": gap_mean + 1.96 * gap_se,
        "evaluation_seeds": len(paired),
        "evaluation_seed_min": int(paired["seed"].min()),
        "evaluation_seed_max": int(paired["seed"].max()),
    }
    return raw, per_step, summary

def plot_comparison(per_step, title, path, yscale="log"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    s = per_step
    ax.plot(s["step"], s["stream_mean"], color=C_STREAM, lw=2, label="Part-1 baseline (QR)")
    ax.fill_between(s["step"],
        (s["stream_mean"] - s["stream_std"]).clip(lower=1e-15),
        s["stream_mean"] + s["stream_std"], color=C_STREAM, alpha=0.12)
    ax.plot(s["step"], s["psgd_mean"], color=C_PSGD, lw=2, label="PSGD Q⁰·⁵ℰQ¹·⁵")
    ax.fill_between(s["step"],
        (s["psgd_mean"] - s["psgd_std"]).clip(lower=1e-15),
        s["psgd_mean"] + s["psgd_std"], color=C_PSGD, alpha=0.12)
    ax.set_xlabel("Online step")
    ax.set_ylabel("Relative error to exact polar factor")
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_yscale(yscale)
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"  saved {path}")

# ── Main ──

def main():
    out = ROOT / "assets" / "images"
    # Seeds 0--9 are reserved for the small sensitivity/tuning sweep.
    # Reported main-post values use a disjoint evaluation set.
    seeds = list(range(10, 30))

    experiments = [
        # (name, steps, n, m, drift, obs_noise, lr, betaL, yscale)
        # Low-drift / noisy regime: conservative lr=0.4, high smoothing βL=0.80
        # High-drift regime (≥10%): aggressive lr=0.5, low smoothing βL=0.70
        #   — PSGD needs to respond faster to non-stationarity.
        ("fixed_64x32",        100, 64, 32, 0.0,  0.0,  0.4, 0.80, "log"),
        ("fixed_128x64",       100, 128, 64, 0.0,  0.0,  0.4, 0.80, "log"),
        ("drift5pct_64x32",    100, 64, 32, 0.05, 0.0,  0.4, 0.80, "log"),
        ("drift10pct_64x32",   100, 64, 32, 0.10, 0.0,  0.5, 0.70, "log"),
        ("drift5pct_128x64",   100, 128, 64, 0.05, 0.0,  0.4, 0.80, "log"),
        ("noisy_drift_64x32",  100, 64, 32, 0.05, 0.1,  0.4, 0.80, "log"),
        ("noisy_drift_128x64", 100, 128, 64, 0.05, 0.1,  0.4, 0.80, "log"),
        ("heavy_drift_64x32",  100, 64, 32, 0.15, 0.0,  0.5, 0.70, "log"),
    ]

    all_summaries = []
    for name, steps, n, m, drift, obs_noise, lr, betaL, yscale in experiments:
        print(f"Running {name} ({n}x{m}, drift={drift}, noise={obs_noise})...")
        raw, per_step, summary = run_experiment(
            name, seeds, steps, n, m, drift, obs_noise, lr, betaL
        )
        all_summaries.append(summary)
        plot_comparison(per_step,
            f"{n}×{m}  drift={drift}  noise={obs_noise}",
            out / f"exp_{name}.png", yscale=yscale)

    df = pd.DataFrame(all_summaries)
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(df.to_string(index=False))
    df.to_csv(out / "experiment_summary.csv", index=False)

if __name__ == "__main__":
    main()
