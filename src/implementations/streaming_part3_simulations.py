#!/usr/bin/env python3
"""Held-out CPU simulations for Su's Part-3 streamed-SVD reordering.

This is an algorithmic accuracy/stability study, not a training benchmark and
not an accelerator benchmark.  It compares

* the Part-1 teaching QR step;
* the Part-2-style original two-SCQR program;
* Part 3's reordered two-SCQR program; and
* Muon's stateless 5-step quintic Newton--Schulz (Jordan's coefficients) as a
  reference point for what "polar error" means on ill-conditioned matrices.

The PSGD comparator that earlier versions ran here (untuned, 60 steps) is
studied separately and properly tuned in exp_streaming_kappa.py.  Besides the
relative polar error, every method also reports the scale-free direction error
sqrt(1 - cos^2(X, polar(M))).

The Part-2 and Part-3 programs deliberately use the same Part-3 shift
``delta = 1e-7 * H[0, 0]`` so that their difference isolates reassociation.
All target streams are generated in float64 from a data RNG.  Algorithm-side
initialization uses an independent RNG.  Reported seeds 10--29
are held out from the blog's tuning seeds 0--9.

Generated files (all new to the Part-3 simulation):

* assets/images/streaming_part3_trials.csv
* assets/images/streaming_part3_summary.csv
* assets/images/streaming_part3_pairwise.csv
* assets/images/streaming_part3_accuracy.png
* assets/images/streaming_part3_stability.png
* assets/images/streaming_part3_cpu_timing.csv
* assets/images/streaming_part3_cpu_timing.png
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.facecolor": "#e8e4df", "axes.facecolor": "#e8e4df", "savefig.facecolor": "#e8e4df",
    "text.color": "#12151a", "axes.labelcolor": "#12151a", "xtick.color": "#12151a",
    "ytick.color": "#12151a", "axes.edgecolor": "#d4cfc9", "grid.color": "#d4cfc9",
    "font.family": "sans-serif", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})
NS5_COEFFS = (3.4445, -4.7750, 2.0315)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "images"
SEEDS = tuple(range(10, 30))
N, M = 48, 12
STEPS = 60
FINAL_WINDOW = 15
SHIFT_EPS = 1e-7
POOR_ORTHOGONALITY = 1e-2
METHODS = ("part1_qr", "part2_original_scqr", "part3_reordered_scqr", "ns5")
METHOD_LABELS = {
    "part1_qr": "Part 1 QR",
    "part2_original_scqr": "Part 2 original SCQR",
    "part3_reordered_scqr": "Part 3 reordered SCQR",
    "ns5": "Muon NS-5 (stateless)",
}
COLORS = {
    "part1_qr": "#4c5159",
    "part2_original_scqr": "#a9785d",
    "part3_reordered_scqr": "#bf5b5b",
    "ns5": "#7a7f87",
}


@dataclass
class Diagnostics:
    scqr_calls: int = 0
    chol_throws: int = 0
    nonfinite_fallbacks: int = 0
    h00_ratios: list[float] = field(default_factory=list)

    @property
    def fallback(self) -> bool:
        return bool(self.chol_throws or self.nonfinite_fallbacks)

    def merge(self, other: "Diagnostics") -> None:
        self.scqr_calls += other.scqr_calls
        self.chol_throws += other.chol_throws
        self.nonfinite_fallbacks += other.nonfinite_fallbacks
        self.h00_ratios.extend(other.h00_ratios)


def reduced_qr(a: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(a, mode="reduced")
    # Deterministic sign convention makes pairwise comparisons less noisy.
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    return q * signs


def stiefel_drift(q: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    if scale == 0:
        return q
    z = rng.standard_normal(q.shape)
    # Tangent projection on St(n, m).  Using z - q(q^T z) would erase the
    # perturbation entirely when q is square (the right singular basis).
    qtz = q.T @ z
    z -= q @ (0.5 * (qtz + qtz.T))
    proposal = reduced_qr(q + scale * z / np.sqrt(q.shape[0]))
    signs = np.sign(np.sum(q * proposal, axis=0))
    signs[signs == 0] = 1
    return proposal * signs


def spectrum(kind: str, kappa: float, step: int, steps: int) -> np.ndarray:
    if kind == "log":
        return np.geomspace(1.0, 1.0 / kappa, M)
    if kind == "clustered":
        tail = np.geomspace(0.35, 1.0 / kappa, M - 3)
        return np.concatenate(([1.0, 0.9995, 0.9990], tail))
    if kind == "crossing":
        phase = (step / max(steps - 1, 1)) - 0.5
        top = np.array([0.9 - 0.2 * phase, 0.9 + 0.2 * phase])
        return np.concatenate((top, np.geomspace(0.4, 1.0 / kappa, M - 2)))
    raise ValueError(f"unknown spectrum kind: {kind}")


def make_stream(
    seed: int, *, steps: int, drift: float, kind: str, kappa: float
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Generate clean matrices and exact polar factors using only the data RNG."""

    rng = np.random.default_rng(seed)
    u = reduced_qr(rng.standard_normal((N, M)))
    v = reduced_qr(rng.standard_normal((M, M)))
    v0 = v.copy()
    matrices: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for t in range(steps):
        s = spectrum(kind, kappa, t, steps)
        matrices.append((u * s) @ v.T)
        targets.append(u @ v.T)
        u = stiefel_drift(u, drift, rng)
        v = stiefel_drift(v, drift, rng)
    return matrices, targets, v0


def colnorm(a: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(a, axis=0, keepdims=True)
    return a / np.maximum(norms, np.finfo(a.dtype).tiny)


def rel_fro(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(aa - bb, ord="fro") / np.linalg.norm(bb, ord="fro"))


def orth_defect(a: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    eye = np.eye(aa.shape[1])
    return float(np.linalg.norm(aa.T @ aa - eye, ord="fro") / np.sqrt(aa.shape[1]))


def h00_ratio(h: np.ndarray) -> float:
    hh = np.asarray(h, dtype=np.float64)
    hh = 0.5 * (hh + hh.T)
    lmax = float(np.linalg.eigvalsh(hh)[-1])
    if not np.isfinite(lmax) or lmax <= 0:
        return np.nan
    return float(hh[0, 0] / lmax)


def fallback_qr(a: np.ndarray) -> np.ndarray:
    # Framework QR is the production escape hatch in Su's reference path.
    return reduced_qr(a)


def scqr(a: np.ndarray, *, collect: bool = True) -> tuple[np.ndarray, Diagnostics]:
    """Shifted Cholesky QR with distinct throw/non-finite diagnostics."""

    d = Diagnostics(scqr_calls=1)
    h = a.T @ a
    if collect:
        d.h00_ratios.append(h00_ratio(h))
    shifted = h + np.asarray(SHIFT_EPS, dtype=a.dtype) * h[0, 0] * np.eye(
        h.shape[0], dtype=a.dtype
    )
    if not np.all(np.isfinite(shifted)):
        d.nonfinite_fallbacks += 1
        return fallback_qr(a), d
    try:
        r = np.linalg.cholesky(shifted).T
        q = np.linalg.solve(r.T, a.T).T
    except np.linalg.LinAlgError:
        d.chol_throws += 1
        return fallback_qr(a), d
    if not np.all(np.isfinite(q)):
        d.nonfinite_fallbacks += 1
        return fallback_qr(a), d
    return q, d


def part1_step(m: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, Diagnostics]:
    v_next = reduced_qr(m.T @ colnorm(m @ v))
    x = colnorm(m @ v_next) @ v_next.T
    return v_next, x, Diagnostics()


def part2_step(
    m: np.ndarray, v: np.ndarray, *, collect: bool = True
) -> tuple[np.ndarray, np.ndarray, Diagnostics]:
    d = Diagnostics()
    q1, d1 = scqr(m @ v, collect=collect)
    d.merge(d1)
    v_next, d2 = scqr(m.T @ q1, collect=collect)
    d.merge(d2)
    x = colnorm(m @ v_next) @ v_next.T
    return v_next, x, d


def part3_step(
    m: np.ndarray, v: np.ndarray, *, collect: bool = True
) -> tuple[np.ndarray, np.ndarray, Diagnostics]:
    """Su Part 3's reordered v_step with whole-step QR fallback."""

    d = Diagnostics(scqr_calls=1)
    a = (m.T @ m) @ v
    h1 = v.T @ a
    if collect:
        d.h00_ratios.append(h00_ratio(h1))
    shifted1 = h1 + np.asarray(SHIFT_EPS, dtype=m.dtype) * h1[0, 0] * np.eye(
        h1.shape[0], dtype=m.dtype
    )
    if not np.all(np.isfinite(shifted1)):
        d.nonfinite_fallbacks += 1
        v_next = fallback_qr(a)
    else:
        try:
            r1 = np.linalg.cholesky(shifted1).T
            b = np.linalg.solve(r1.T, a.T).T
        except np.linalg.LinAlgError:
            d.chol_throws += 1
            b = None
        if b is None:
            v_next = fallback_qr(a)
        elif not np.all(np.isfinite(b)):
            d.nonfinite_fallbacks += 1
            v_next = fallback_qr(a)
        else:
            h2 = b.T @ b
            d.scqr_calls += 1
            if collect:
                d.h00_ratios.append(h00_ratio(h2))
            shifted2 = h2 + np.asarray(SHIFT_EPS, dtype=m.dtype) * h2[0, 0] * np.eye(
                h2.shape[0], dtype=m.dtype
            )
            if not np.all(np.isfinite(shifted2)):
                d.nonfinite_fallbacks += 1
                v_next = fallback_qr(a)
            else:
                try:
                    r2 = np.linalg.cholesky(shifted2).T
                    v_next = np.linalg.solve(r2.T, b.T).T
                except np.linalg.LinAlgError:
                    d.chol_throws += 1
                    v_next = fallback_qr(a)
                if not np.all(np.isfinite(v_next)):
                    d.nonfinite_fallbacks += 1
                    v_next = fallback_qr(a)
    x = colnorm(m @ v_next) @ v_next.T
    return v_next, x, d


# The following PSGD routines match the NumPy comparator used in
# run_experiments.py, copied here to keep this study self-contained.
def norm_lower_bound_spd(a: np.ndarray, rng: np.random.Generator, k: int = 32) -> float:
    eps = np.finfo(a.dtype).eps
    nf = float(np.max(np.diag(a).real)) + eps
    scaled = a / nf
    j = int(np.argmax(np.linalg.norm(scaled, axis=1)))
    probes = rng.standard_normal((k, a.shape[1])).astype(a.dtype)
    signs = np.sign(np.sum(scaled[j] * probes, axis=1, keepdims=True))
    signs[signs == 0] = 1
    probes = scaled[j] + signs * probes
    for _ in range(2):
        probes = probes @ scaled
        probes /= np.maximum(
            np.linalg.norm(probes, axis=1, keepdims=True), np.finfo(a.dtype).tiny
        )
        probes = probes @ scaled
    return nf * float(np.max(np.linalg.norm(probes, axis=1)))


def norm_lower_bound_skh(a: np.ndarray, rng: np.random.Generator, k: int = 32) -> float:
    eps = np.finfo(a.dtype).eps
    nf = float(np.max(np.abs(a))) + eps
    scaled = a / nf
    j = int(np.argmax(np.linalg.norm(scaled, axis=1)))
    probes = rng.standard_normal((k, a.shape[1])).astype(a.dtype)
    signs = np.sign(np.sum(scaled[j] * probes, axis=1, keepdims=True))
    signs[signs == 0] = 1
    probes = scaled[j] + signs * probes
    for _ in range(2):
        probes = probes @ scaled
        probes /= np.maximum(
            np.linalg.norm(probes, axis=1, keepdims=True), np.finfo(a.dtype).tiny
        )
        probes = probes @ scaled
    return nf * float(np.max(np.linalg.norm(probes, axis=1)))


def procrustes_step(q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r = q.T - q
    r /= norm_lower_bound_skh(r, rng) + np.finfo(q.dtype).smallest_normal
    rq = r @ q
    rrq = r @ rq
    tr_rq = float(np.trace(rq).real)
    tr_rrq = float(np.trace(rrq).real)
    a = min(float(-tr_rq / tr_rrq), 1 / 8) if tr_rrq < 0 else 1 / 8
    return q + a * (rq + 0.5 * a * rrq)


def init_psgd(m: np.ndarray) -> tuple[np.ndarray, float]:
    g = m.T
    scale = (float(np.mean(np.abs(g) ** 4)) + 1e-36) ** (-1 / 8)
    return scale * np.eye(g.shape[0], dtype=m.dtype), 0.0


def psgd_step(
    m: np.ndarray,
    state: tuple[np.ndarray, float],
    rng: np.random.Generator,
    *,
    drift: float,
) -> tuple[tuple[np.ndarray, float], np.ndarray, Diagnostics]:
    q, lipschitz = state
    g = m.T.copy()
    noise = rng.standard_normal(g.shape).astype(g.dtype)
    gd = g + (1e-9 + np.finfo(g.dtype).eps * np.abs(g)) * noise
    pg = q.T @ (q @ gd)
    e = pg @ pg.T
    ell = norm_lower_bound_spd(e, rng) + g.shape[1]
    beta = 0.7 if drift >= 0.08 else 0.8
    lr = 0.5 if drift >= 0.08 else 0.4
    lipschitz = max(beta * lipschitz + (1 - beta) * ell, ell)
    q = q - (lr / lipschitz) * (e @ q - g.shape[1] * q)
    q = procrustes_step(q, rng)
    x = (q.T @ (q @ g)).T / np.sqrt(m.shape[0])
    return (q, lipschitz), x, Diagnostics()


def ns5_step(m: np.ndarray) -> tuple[None, np.ndarray, Diagnostics]:
    """Muon's quintic Newton--Schulz, 5 iterations from X0 = M / ||M||_F (stateless)."""
    a, b, c = NS5_COEFFS
    x = m / (np.linalg.norm(m) + 1e-7)
    for _ in range(5):
        g = x.T @ x
        x = a * x + x @ (b * g + c * (g @ g))
    return None, x, Diagnostics()


def direction_error(a: np.ndarray, b: np.ndarray) -> float:
    cos = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
    return float(np.sqrt(max(0.0, 1.0 - cos * cos)))


def initial_v(
    seed: int, init: str, true_v: np.ndarray, dtype: np.dtype
) -> np.ndarray:
    if init == "random":
        rng = np.random.default_rng(1_000_000 + seed)
        return reduced_qr(rng.standard_normal((M, M))).astype(dtype)
    if init == "weak_first":
        # Deliberate stress test: H[0,0] begins at the weakest spectral mode.
        return true_v[:, ::-1].astype(dtype)
    raise ValueError(init)


def ci95(values: pd.Series) -> tuple[float, float, float]:
    clean = values.dropna().astype(float)
    if clean.empty:
        return np.nan, np.nan, np.nan
    mean = float(clean.mean())
    se = float(clean.std(ddof=1) / np.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return mean, mean - 1.96 * se, mean + 1.96 * se


def run_trial(
    *,
    group: str,
    regime: str,
    seed: int,
    dtype_name: str,
    drift: float,
    kind: str,
    kappa: float,
    init: str,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    dtype = np.dtype(dtype_name)
    matrices, targets, true_v0 = make_stream(
        seed, steps=STEPS, drift=drift, kind=kind, kappa=kappa
    )
    v0 = initial_v(seed, init, true_v0, dtype)
    states: dict[str, object] = {
        "part1_qr": v0.copy(),
        "part2_original_scqr": v0.copy(),
        "part3_reordered_scqr": v0.copy(),
        "ns5": None,
    }
    histories: dict[str, list[dict[str, float]]] = {method: [] for method in METHODS}
    pair_gaps: list[float] = []

    for t, (m64, target) in enumerate(zip(matrices, targets)):
        m = m64.astype(dtype)
        outputs: dict[str, np.ndarray] = {}
        for method in METHODS:
            if method == "part1_qr":
                state, output, d = part1_step(m, states[method])
            elif method == "part2_original_scqr":
                state, output, d = part2_step(m, states[method])
            elif method == "part3_reordered_scqr":
                state, output, d = part3_step(m, states[method])
            else:
                state, output, d = ns5_step(m)
            states[method] = state
            outputs[method] = output
            state_defect = (
                orth_defect(state)
                if isinstance(state, np.ndarray)
                else np.nan
            )
            ratios = [r for r in d.h00_ratios if np.isfinite(r)]
            histories[method].append(
                {
                    "polar_error": rel_fro(output, target),
                    "direction_error": direction_error(output, target),
                    "output_defect": orth_defect(output),
                    "state_defect": state_defect,
                    "fallback": float(d.fallback),
                    "chol_throw": float(d.chol_throws > 0),
                    "nonfinite_fallback": float(d.nonfinite_fallbacks > 0),
                    "finite_poor_orth": float(
                        (not d.fallback)
                        and np.isfinite(state_defect)
                        and state_defect > POOR_ORTHOGONALITY
                    ),
                    "h00_calls": float(len(ratios)),
                    # A ratio below one means H00 underestimates lambda_max,
                    # so delta=eps*H00 misses the *sufficient* ridge bound.
                    # It does not by itself prove that Cholesky must fail.
                    "h00_proxy_underestimate": float(
                        sum(r < 1.0 - 1e-6 for r in ratios)
                    ),
                    "h00_severe_proxy_underestimate": float(
                        sum(r < 0.1 for r in ratios)
                    ),
                    "h00_ratio_sum": float(sum(ratios)),
                }
            )
        pair_gaps.append(
            rel_fro(outputs["part3_reordered_scqr"], outputs["part2_original_scqr"])
        )

    rows: list[dict[str, object]] = []
    common = {
        "group": group,
        "regime": regime,
        "seed": seed,
        "dtype": dtype_name,
        "drift": drift,
        "spectrum": kind,
        "kappa": kappa,
        "init": init,
        "steps": STEPS,
        "final_window": FINAL_WINDOW,
    }
    for method in METHODS:
        frame = pd.DataFrame(histories[method])
        final = frame.tail(FINAL_WINDOW)
        calls = float(frame["h00_calls"].sum())
        rows.append(
            {
                **common,
                "method": method,
                "polar_error": float(final["polar_error"].mean()),
                "direction_error": float(final["direction_error"].mean()),
                "output_defect": float(final["output_defect"].mean()),
                "state_defect": float(final["state_defect"].mean()),
                "fallback_step_rate": float(frame["fallback"].mean()),
                "chol_throw_step_rate": float(frame["chol_throw"].mean()),
                "nonfinite_fallback_step_rate": float(
                    frame["nonfinite_fallback"].mean()
                ),
                "finite_poor_orth_step_rate": float(frame["finite_poor_orth"].mean()),
                "h00_proxy_ratio": (
                    float(frame["h00_ratio_sum"].sum() / calls) if calls else np.nan
                ),
                "h00_proxy_underestimate_rate": (
                    float(frame["h00_proxy_underestimate"].sum() / calls)
                    if calls
                    else np.nan
                ),
                "h00_severe_proxy_underestimate_rate": (
                    float(frame["h00_severe_proxy_underestimate"].sum() / calls)
                    if calls
                    else np.nan
                ),
            }
        )
    pair = {
        **common,
        "part2_part3_gap_final": float(np.mean(pair_gaps[-FINAL_WINDOW:])),
        "part2_part3_gap_max": float(np.max(pair_gaps)),
    }
    return rows, pair


def summarize(trials: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "group", "regime", "dtype", "drift", "spectrum", "kappa", "init", "method"
    ]
    metrics = [
        "polar_error", "direction_error", "output_defect", "state_defect", "fallback_step_rate",
        "chol_throw_step_rate", "nonfinite_fallback_step_rate",
        "finite_poor_orth_step_rate", "h00_proxy_ratio",
        "h00_proxy_underestimate_rate", "h00_severe_proxy_underestimate_rate",
    ]
    rows: list[dict[str, object]] = []
    for values, frame in trials.groupby(keys, dropna=False):
        row = dict(zip(keys, values))
        row["seeds"] = frame["seed"].nunique()
        row["seed_min"] = int(frame["seed"].min())
        row["seed_max"] = int(frame["seed"].max())
        for metric in metrics:
            mean, low, high = ci95(frame[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def validate_results(
    trials: pd.DataFrame,
    summary: pd.DataFrame,
    pairs: pd.DataFrame,
    timing: pd.DataFrame,
) -> None:
    """Fail loudly if the generated study no longer exercises its claims."""

    if len(trials) != 2_400 or len(summary) != 120 or len(pairs) != 600:
        raise RuntimeError(
            "unexpected Part-3 result dimensions: "
            f"trials={len(trials)}, summary={len(summary)}, pairs={len(pairs)}"
        )
    if set(trials["seed"]) != set(SEEDS):
        raise RuntimeError("Part-3 result seeds are not the held-out set 10--29")
    finite_columns = [
        "polar_error", "output_defect", "fallback_step_rate",
        "finite_poor_orth_step_rate",
    ]
    if not np.isfinite(trials[finite_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("Part-3 result ledger contains a non-finite reported metric")

    part1_f64 = trials[(trials["method"] == "part1_qr") & (trials["dtype"] == "float64")]
    if float(part1_f64["state_defect"].max()) > 1e-12:
        raise RuntimeError("Householder-QR baseline lost float64 orthogonality")

    difficult = summary[
        (summary["group"] == "conditioning")
        & (summary["dtype"] == "float64")
        & (summary["init"] == "random")
        & (summary["method"] == "part3_reordered_scqr")
        & (summary["kappa"].isin([1e4, 1e6]))
    ]
    if len(difficult) != 2:
        raise RuntimeError("missing difficult Part-3 conditioning rows")
    if not (
        (difficult["fallback_step_rate_mean"] == 0).all()
        and (difficult["finite_poor_orth_step_rate_mean"] > 0.95).all()
    ):
        raise RuntimeError("Part-3 conditioning test no longer isolates silent finite failure")

    f64_tracking = pairs[(pairs["group"] == "tracking") & (pairs["dtype"] == "float64")]
    if float(f64_tracking["part2_part3_gap_final"].max()) > 1e-9:
        raise RuntimeError("original/reordered float64 tracking programs diverged unexpectedly")
    if len(timing) != len(METHODS) or not (timing["median_ms_per_step"] > 0).all():
        raise RuntimeError("Part-3 CPU timing ledger is incomplete")


def plot_accuracy(summary: pd.DataFrame) -> None:
    frame = summary[summary["group"] == "tracking"].copy()
    regimes = list(dict.fromkeys(frame["regime"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, dtype in zip(axes, ("float64", "float32")):
        sub = frame[frame["dtype"] == dtype]
        x = np.arange(len(regimes), dtype=float)
        offsets = np.linspace(-0.27, 0.27, len(METHODS))
        for offset, method in zip(offsets, METHODS):
            method_frame = sub[sub["method"] == method].set_index("regime").loc[regimes]
            y = method_frame["polar_error_mean"].to_numpy()
            low = method_frame["polar_error_ci95_low"].to_numpy()
            high = method_frame["polar_error_ci95_high"].to_numpy()
            ax.errorbar(
                x + offset, y, yerr=np.vstack((y - low, high - y)), marker="o",
                capsize=2, lw=1.4, color=COLORS[method],
                label=METHOD_LABELS[method],
            )
        ax.set_xticks(x, [r.replace("_", "\n") for r in regimes])
        ax.set_yscale("log")
        ax.set_title(dtype.upper())
        ax.grid(True, which="both", alpha=0.25)
        ax.set_xlabel("controlled stream")
    axes[0].set_ylabel("final-15 relative polar error (mean, 95% CI)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
        ncol=4, frameon=False
    )
    fig.suptitle("Part-3 local simulation: accuracy, separate from timing", y=0.98)
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    fig.savefig(OUT / "streaming_part3_accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_stability(summary: pd.DataFrame) -> None:
    with plt.rc_context({"font.size": 12.5}):
        _plot_stability(summary)


def _plot_stability(summary: pd.DataFrame) -> None:
    frame = summary[
        (summary["group"] == "conditioning")
        & (summary["method"].isin(["part2_original_scqr", "part3_reordered_scqr"]))
    ].copy()
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    panels = [
        ("polar_error_mean", "relative polar error", True),
        ("state_defect_mean", "state orthogonality defect", True),
        ("fallback_step_rate_mean", "fallback step rate", False),
        ("finite_poor_orth_step_rate_mean", "finite poor-orthogonality rate", False),
    ]
    styles = {
        ("part2_original_scqr", "float64"): ("-", "o"),
        ("part3_reordered_scqr", "float64"): ("-", "s"),
        ("part2_original_scqr", "float32"): ("--", "o"),
        ("part3_reordered_scqr", "float32"): ("--", "s"),
    }
    for ax, (metric, ylabel, logy) in zip(axes.flat, panels):
        for (method, dtype), sub in frame.groupby(["method", "dtype"]):
            sub = sub.sort_values("kappa")
            ls, marker = styles[(method, dtype)]
            ax.plot(
                sub["kappa"], sub[metric], ls=ls, marker=marker,
                color=COLORS[method], label=f"{METHOD_LABELS[method]} / {dtype}"
            )
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("prescribed condition number κ(M)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.25)
    refs = summary[(summary["group"] == "conditioning") & (summary["dtype"] == "float64")]
    for method, metric, ls, label in (
        ("part1_qr", "polar_error_mean", "-", "Part 1 QR / float64"),
        ("ns5", "polar_error_mean", "-", "Muon NS-5 / float64"),
        ("ns5", "direction_error_mean", ":", "Muon NS-5 direction error / float64"),
    ):
        sub = refs[refs["method"] == method].sort_values("kappa")
        axes[0, 0].plot(sub["kappa"], sub[metric], ls=ls, marker="^", color=COLORS[method], label=label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
        ncol=2, frameon=False
    )
    fig.suptitle(
        "SCQR stability under slow drift (random initialization; threshold = 1e-2)",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 0.92))
    fig.savefig(OUT / "streaming_part3_stability.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def cpu_timing() -> pd.DataFrame:
    """Separate NumPy/CPU-only microbenchmark; diagnostics are disabled.

    Method order is shuffled within every block so a fixed ordering cannot
    systematically assign warm/cold CPU state to one implementation.  This is
    still only a local eager-NumPy reference, not an accelerator benchmark.
    """

    rng = np.random.default_rng(20260709)
    n, m = 384, 48
    matrix = rng.standard_normal((n, m)).astype(np.float64)
    v0 = reduced_qr(rng.standard_normal((m, m)))
    blocks, repeats = 21, 50
    samples: dict[str, list[float]] = {method: [] for method in METHODS}
    for block in range(blocks):
        for method in rng.permutation(METHODS):
            state: object = v0.copy()
            alg_rng = np.random.default_rng(3_000_000 + block)
            # One unmeasured warm-up exercises the same kernels and branches.
            if method == "part1_qr":
                state, _, _ = part1_step(matrix, state)
            elif method == "part2_original_scqr":
                state, _, _ = part2_step(matrix, state, collect=False)
            elif method == "part3_reordered_scqr":
                state, _, _ = part3_step(matrix, state, collect=False)
            else:
                state, _, _ = ns5_step(matrix)
            start = time.perf_counter_ns()
            for _ in range(repeats):
                if method == "part1_qr":
                    state, _, _ = part1_step(matrix, state)
                elif method == "part2_original_scqr":
                    state, _, _ = part2_step(matrix, state, collect=False)
                elif method == "part3_reordered_scqr":
                    state, _, _ = part3_step(matrix, state, collect=False)
                else:
                    state, _, _ = ns5_step(matrix)
            elapsed = (time.perf_counter_ns() - start) / repeats / 1e6
            samples[str(method)].append(elapsed)

    rows: list[dict[str, object]] = []
    for method in METHODS:
        method_samples = samples[method]
        rows.append(
            {
                "method": method,
                "label": METHOD_LABELS[method],
                "n": n,
                "m": m,
                "dtype": "float64",
                "blocks": blocks,
                "steps_per_block": repeats,
                "median_ms_per_step": float(np.median(method_samples)),
                "q25_ms_per_step": float(np.quantile(method_samples, 0.25)),
                "q75_ms_per_step": float(np.quantile(method_samples, 0.75)),
                "timing_scope": (
                    "NumPy CPU, interleaved randomized method order, "
                    "full update/output, diagnostics disabled"
                ),
                "numpy_version": np.__version__,
                "platform": platform.platform(),
            }
        )
    return pd.DataFrame(rows)


def plot_timing(frame: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(frame))
    y = frame["median_ms_per_step"].to_numpy()
    low = frame["q25_ms_per_step"].to_numpy()
    high = frame["q75_ms_per_step"].to_numpy()
    ax.bar(x, y, color=[COLORS[m] for m in frame["method"]], width=0.68)
    ax.errorbar(x, y, yerr=np.vstack((y - low, high - y)), fmt="none", color="black", capsize=4)
    ax.set_xticks(x, [label.replace(" ", "\n", 1) for label in frame["label"]])
    ax.set_ylabel("milliseconds per full step (median; IQR)")
    ax.set_title("Local NumPy/CPU timing only — not an accelerator benchmark")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "streaming_part3_cpu_timing.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tracking = [
        ("fixed_log", 0.0, "log", 1e3),
        ("slow_drift", 0.01, "log", 1e3),
        ("fast_drift", 0.10, "log", 1e3),
        ("clustered", 0.01, "clustered", 1e3),
        ("crossing", 0.01, "crossing", 1e3),
    ]
    conditioning = [(f"kappa_{k:.0e}", 0.01, "log", k) for k in (1e1, 1e2, 1e3, 1e4, 1e6)]
    configs = [
        ("tracking", name, drift, kind, kappa, "random")
        for name, drift, kind, kappa in tracking
    ] + [
        ("conditioning", name, drift, kind, kappa, init)
        for name, drift, kind, kappa in conditioning
        for init in ("random", "weak_first")
    ]

    trial_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    total = len(configs) * 2 * len(SEEDS)
    done = 0
    for group, name, drift, kind, kappa, init in configs:
        for dtype in ("float64", "float32"):
            for seed in SEEDS:
                rows, pair = run_trial(
                    group=group, regime=name, seed=seed, dtype_name=dtype,
                    drift=drift, kind=kind, kappa=kappa, init=init
                )
                trial_rows.extend(rows)
                pair_rows.append(pair)
                done += 1
                if done % 40 == 0 or done == total:
                    print(f"accuracy simulations: {done}/{total}")

    trials = pd.DataFrame(trial_rows)
    summary = summarize(trials)
    pairs = pd.DataFrame(pair_rows)
    trials.to_csv(OUT / "streaming_part3_trials.csv", index=False)
    summary.to_csv(OUT / "streaming_part3_summary.csv", index=False)
    pairs.to_csv(OUT / "streaming_part3_pairwise.csv", index=False)
    plot_accuracy(summary)
    # Plot only random initialization so each kappa contributes one line point.
    plot_stability(summary[summary["init"] == "random"])

    timing = cpu_timing()
    validate_results(trials, summary, pairs, timing)
    timing.to_csv(OUT / "streaming_part3_cpu_timing.csv", index=False)
    plot_timing(timing)

    part3 = summary[summary["method"] == "part3_reordered_scqr"]
    print("\nPart-3 summary (selected fields):")
    print(
        part3[
            ["group", "regime", "dtype", "init", "polar_error_mean",
             "state_defect_mean", "fallback_step_rate_mean",
             "finite_poor_orth_step_rate_mean", "h00_proxy_ratio_mean",
             "h00_proxy_underestimate_rate_mean",
             "h00_severe_proxy_underestimate_rate_mean"]
        ].to_string(index=False)
    )
    print("\nNumPy/CPU-only timing:")
    print(timing[["label", "median_ms_per_step", "q25_ms_per_step", "q75_ms_per_step"]].to_string(index=False))
    print("\nwrote streaming_part3_{trials,summary,pairwise,cpu_timing}.csv")
    print("wrote streaming_part3_{accuracy,stability,cpu_timing}.png")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "plot_stability":
        # Redraw the stability figure from the saved summary ledger (no simulation).
        _summary = pd.read_csv(OUT / "streaming_part3_summary.csv")
        plot_stability(_summary[_summary["init"] == "random"])
    else:
        main()
