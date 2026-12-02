#!/usr/bin/env python3
"""Local CPU simulations for Su's streaming-correction proposals in Part 5.

This script tests two deliberately limited questions:

1. How does one cubic Stiefel correction compare with doing nothing and with
   an exact SVD polar completion on the *same pre-generated tentative matrix*?
2. How does one carried power-iteration spectral hammer compare with doing
   nothing, an exact leading-triplet hammer, and exact full mclip on the *same
   pre-generated moving matrix stream*?

The experiments are constraint simulations, not optimizer-training evidence.
All target matrices are generated before any method is run.  Evaluation seeds
10--29 match the held-out seed convention used by the streaming-Muon post.
The exact polar reference at rank deficiency is one SVD-selected nearest
Stiefel completion; it is not unique.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "images"
RAW_CSV = OUT / "streaming_part5_simulations.csv"
SUMMARY_CSV = OUT / "streaming_part5_simulations_summary.csv"
FIGURE = OUT / "streaming_part5_simulations.png"

SEEDS = tuple(range(10, 30))
N = 64
STIEFEL_WIDTHS = (4, 16, 32)
HAMMER_WIDTH = 16
HAMMER_STEPS = 80
TAIL_STEPS = 20
TOL = 1e-8


@dataclass(frozen=True)
class HammerScenario:
    name: str
    drift: float
    profile: str


HAMMER_SCENARIOS = (
    HammerScenario("one_violation_slow", 0.02, "one"),
    HammerScenario("four_violations_slow", 0.02, "many"),
    HammerScenario("clustered_crossing_slow", 0.04, "crossing"),
    HammerScenario("repeated_top_fast", 0.18, "repeated"),
)


def orthonormal(rng: np.random.Generator, n: int, m: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((n, m)), mode="reduced")
    return q


def align_columns(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    signs = np.sign(np.sum(reference * candidate, axis=0, keepdims=True))
    signs[signs == 0.0] = 1.0
    return candidate * signs


def rel_fro(actual: np.ndarray, reference: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(reference, ord="fro")), np.finfo(float).tiny)
    return float(np.linalg.norm(actual - reference, ord="fro") / denom)


def singular_values(w: np.ndarray) -> np.ndarray:
    return np.linalg.svd(w, compute_uv=False)


def gram_defect(w: np.ndarray) -> float:
    """Dimension-normalized Frobenius Stiefel defect."""

    m = w.shape[1]
    return float(np.linalg.norm(w.T @ w - np.eye(m), ord="fro") / np.sqrt(m))


def max_gram_violation(w: np.ndarray) -> float:
    return float(np.linalg.norm(w.T @ w - np.eye(w.shape[1]), ord=2))


def max_spectral_violation(w: np.ndarray, ceiling: float = 1.0) -> float:
    return max(float(singular_values(w)[0] - ceiling), 0.0)


def exact_polar_completion(w: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(w, full_matrices=False)
    return u @ vt


def cubic_stiefel(w: np.ndarray) -> np.ndarray:
    return 0.5 * w @ (3.0 * np.eye(w.shape[1]) - w.T @ w)


def exact_mclip(w: np.ndarray, ceiling: float = 1.0) -> np.ndarray:
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    return (u * np.minimum(s, ceiling)) @ vt


def exact_top_hammer(w: np.ndarray, ceiling: float = 1.0) -> np.ndarray:
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    amount = max(float(s[0] - ceiling), 0.0)
    return w - amount * np.outer(u[:, 0], vt[0])


def carried_power_hammer(
    w: np.ndarray,
    v: np.ndarray,
    power_steps: int = 1,
    ceiling: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """One top-mode correction after a fixed carried power-iteration budget."""

    breakdown = False
    for _ in range(power_steps):
        z = w.T @ (w @ v)
        z_norm = float(np.linalg.norm(z))
        if not np.isfinite(z_norm) or z_norm <= np.finfo(float).tiny:
            breakdown = True
            return w.copy(), v, breakdown
        v = z / z_norm

    wv = w @ v
    sigma = float(np.linalg.norm(wv))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).tiny:
        breakdown = True
        return w.copy(), v, breakdown
    u = wv / sigma
    corrected = w - max(sigma - ceiling, 0.0) * np.outer(u, v)
    return corrected, v, breakdown


def stiefel_candidates(seed: int, n: int, m: int) -> list[dict[str, object]]:
    """Generate method-independent tentative matrices with controlled spectra."""

    rng = np.random.default_rng(seed * 10_003 + m)
    left = orthonormal(rng, n, m)
    right = orthonormal(rng, m, m)

    # The same signed spectral direction is reused across update scales.  Its
    # largest entry is +1, so eta is the spectral size of the tentative update
    # from the underlying Stiefel point left @ right.T.
    direction = rng.uniform(-0.4, 0.8, size=m)
    direction[0] = 1.0
    if m > 1:
        direction[1] = -0.4

    cases: list[dict[str, object]] = []
    for label, eta in (
        ("near", 0.02),
        ("moderate", 0.20),
        ("out_of_basin", 1.50),
    ):
        s = 1.0 + eta * direction
        candidate = (left * s) @ right.T
        cases.append(
            {
                "scenario": label,
                "update_scale": eta,
                "rank_profile": "full",
                "candidate": candidate,
            }
        )

    # A cubic polynomial in W cannot create a missing singular direction.  The
    # SVD polar baseline below selects one of the non-unique nearest completions.
    s = 1.0 + 0.08 * direction
    s[-1] = 0.0
    cases.append(
        {
            "scenario": "rank_deficient",
            "update_scale": float(np.max(np.abs(s - 1.0))),
            "rank_profile": f"rank_{m - 1}_of_{m}",
            "candidate": (left * s) @ right.T,
        }
    )
    return cases


def hammer_profile(profile: str, step: int, m: int) -> np.ndarray:
    phase = 2.0 * np.pi * step / 31.0
    tail = np.linspace(0.90, 0.45, m)
    if profile == "one":
        tail[0] = 1.35 + 0.05 * np.sin(phase)
        tail[1] = 0.92
    elif profile == "many":
        tail[:4] = np.array([1.40, 1.30, 1.20, 1.10]) + 0.03 * np.sin(phase)
    elif profile == "crossing":
        # The two leading values exchange order and coincide periodically;
        # three modes violate the ceiling throughout.
        tail[:3] = [1.25 + 0.08 * np.sin(phase),
                    1.25 - 0.08 * np.sin(phase), 1.08]
    elif profile == "repeated":
        tail[:4] = [1.32, 1.32, 1.12, 1.04]
    else:
        raise ValueError(f"unknown profile: {profile}")
    return tail


def moving_hammer_stream(
    seed: int,
    scenario: HammerScenario,
    n: int = N,
    m: int = HAMMER_WIDTH,
    steps: int = HAMMER_STEPS,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Pre-generate a moving matrix stream and the carried-vector cold start."""

    rng_stream = np.random.default_rng(seed * 100_003 + 17)
    left = orthonormal(rng_stream, n, m)
    right = orthonormal(rng_stream, m, m)
    matrices: list[np.ndarray] = []
    for step in range(steps):
        if step:
            left_new = orthonormal(
                rng_stream,
                n,
                m,
            )
            right_new = orthonormal(rng_stream, m, m)
            left_prop, _ = np.linalg.qr(
                left + scenario.drift * left_new, mode="reduced"
            )
            right_prop, _ = np.linalg.qr(
                right + scenario.drift * right_new, mode="reduced"
            )
            left = align_columns(left, left_prop)
            right = align_columns(right, right_prop)
        matrices.append((left * hammer_profile(scenario.profile, step, m)) @ right.T)

    # Algorithm initialization is intentionally independent of stream RNG, so
    # changing how many target matrices are generated cannot silently change v0.
    rng_algorithm = np.random.default_rng(900_000 + seed)
    v0 = rng_algorithm.standard_normal(m)
    v0 /= np.linalg.norm(v0)
    return matrices, v0


def result_row(
    *,
    experiment: str,
    scenario: str,
    seed: int,
    step: int,
    n: int,
    m: int,
    method: str,
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    reference: np.ndarray,
    reference_name: str,
    update_scale: float,
    drift: float,
    rank_profile: str,
    breakdown: bool = False,
) -> dict[str, object]:
    input_g = gram_defect(input_matrix)
    output_g = gram_defect(output_matrix)
    input_spec = max_spectral_violation(input_matrix)
    output_spec = max_spectral_violation(output_matrix)
    finite = bool(np.all(np.isfinite(output_matrix)))
    if finite:
        s_out = singular_values(output_matrix)
        rank_deficient = bool(s_out[-1] <= 1e-10)
        approximation_error = rel_fro(output_matrix, reference)
        max_gram = max_gram_violation(output_matrix)
    else:
        rank_deficient = True
        approximation_error = np.inf
        max_gram = np.inf

    if experiment == "stiefel_one_step":
        strict_failure = (not finite) or max_gram > TOL
        worsened = (not finite) or output_g > input_g + 1e-12
    else:
        strict_failure = (not finite) or output_spec > TOL
        worsened = (not finite) or output_spec > input_spec + 1e-12

    return {
        "experiment": experiment,
        "scenario": scenario,
        "seed": seed,
        "step": step,
        "n": n,
        "m": m,
        "dtype": str(output_matrix.dtype),
        "method": method,
        "reference": reference_name,
        "update_scale": update_scale,
        "drift": drift,
        "rank_profile": rank_profile,
        "input_gram_defect_rms": input_g,
        "gram_defect_rms": output_g,
        "max_gram_violation": max_gram,
        "input_max_spectral_violation": input_spec,
        "max_spectral_violation": output_spec,
        "approximation_error": approximation_error,
        "violating_modes_input": int(np.sum(singular_values(input_matrix) > 1.0 + TOL)),
        "violating_modes_output": (
            int(np.sum(singular_values(output_matrix) > 1.0 + TOL)) if finite else m
        ),
        "nonfinite_failure": not finite,
        "power_breakdown_failure": breakdown,
        "rank_deficient_output": rank_deficient,
        "strict_constraint_failure": strict_failure,
        "worsened_constraint": worsened,
    }


def run_stiefel() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        for m in STIEFEL_WIDTHS:
            for case in stiefel_candidates(seed, N, m):
                candidate = case["candidate"]
                assert isinstance(candidate, np.ndarray)
                polar = exact_polar_completion(candidate)
                outputs = {
                    "no_correction": candidate.copy(),
                    "one_cubic": cubic_stiefel(candidate),
                    "exact_polar_completion": polar,
                }
                for method, output in outputs.items():
                    rows.append(
                        result_row(
                            experiment="stiefel_one_step",
                            scenario=str(case["scenario"]),
                            seed=seed,
                            step=0,
                            n=N,
                            m=m,
                            method=method,
                            input_matrix=candidate,
                            output_matrix=output,
                            reference=polar,
                            reference_name="svd_polar_completion",
                            update_scale=float(case["update_scale"]),
                            drift=0.0,
                            rank_profile=str(case["rank_profile"]),
                        )
                    )
    return rows


def run_hammer() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        for scenario in HAMMER_SCENARIOS:
            stream, v = moving_hammer_stream(seed, scenario)
            # The matrix stream and cold-start vector are fixed before methods
            # run.  Only the approximate hammer carries v from step to step.
            for step, matrix in enumerate(stream):
                clipped = exact_mclip(matrix)
                approximate, v, breakdown = carried_power_hammer(matrix, v, power_steps=1)
                outputs = {
                    "no_correction": (matrix.copy(), False),
                    "carried_power1_hammer": (approximate, breakdown),
                    "exact_top_hammer": (exact_top_hammer(matrix), False),
                    "exact_mclip": (clipped, False),
                }
                for method, (output, method_breakdown) in outputs.items():
                    rows.append(
                        result_row(
                            experiment="moving_spectral_hammer",
                            scenario=scenario.name,
                            seed=seed,
                            step=step,
                            n=N,
                            m=HAMMER_WIDTH,
                            method=method,
                            input_matrix=matrix,
                            output_matrix=output,
                            reference=clipped,
                            reference_name="exact_mclip",
                            update_scale=np.nan,
                            drift=scenario.drift,
                            rank_profile="full",
                            breakdown=method_breakdown,
                        )
                    )
    return rows


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    array = values.to_numpy(dtype=float)
    mean = float(np.mean(array))
    ci = 1.96 * float(np.std(array, ddof=1)) / np.sqrt(array.size) if array.size > 1 else 0.0
    return mean, ci, float(np.max(array))


def make_summary(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "gram_defect_rms",
        "max_gram_violation",
        "max_spectral_violation",
        "approximation_error",
        "nonfinite_failure",
        "power_breakdown_failure",
        "rank_deficient_output",
        "strict_constraint_failure",
        "worsened_constraint",
    )

    # Avoid pretending 80 time steps are independent replicates: reduce each
    # moving run to its final 20-step mean, then compute uncertainty over seeds.
    stiefel = raw[raw.experiment == "stiefel_one_step"].copy()
    stiefel["summary_window"] = "one_step"
    hammer = raw[
        (raw.experiment == "moving_spectral_hammer")
        & (raw.step >= HAMMER_STEPS - TAIL_STEPS)
    ].copy()
    hammer = (
        hammer.groupby(
            ["experiment", "scenario", "seed", "n", "m", "method", "reference",
             "dtype", "update_scale", "drift", "rank_profile"],
            dropna=False,
            as_index=False,
        )[list(metrics)]
        .mean()
    )
    hammer["summary_window"] = f"last_{TAIL_STEPS}_steps"
    combined = pd.concat([stiefel, hammer], ignore_index=True, sort=False)

    keys = [
        "experiment", "scenario", "n", "m", "method", "reference", "dtype",
        "update_scale", "drift", "rank_profile", "summary_window",
    ]
    rows: list[dict[str, object]] = []
    for key, group in combined.groupby(keys, dropna=False, sort=False):
        row = dict(zip(keys, key))
        row["seeds"] = int(group.seed.nunique())
        row["evaluation_seed_min"] = int(group.seed.min())
        row["evaluation_seed_max"] = int(group.seed.max())
        for metric in metrics:
            mean, ci, maximum = mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
            row[f"{metric}_max"] = maximum
        rows.append(row)
    return pd.DataFrame(rows)


def validate_results(raw: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Check that the generated ledger still realizes the intended stress cases."""

    if len(raw) != 26_320 or len(summary) != 52:
        raise RuntimeError(
            f"unexpected Part-5 result dimensions: raw={len(raw)}, summary={len(summary)}"
        )
    if set(raw["seed"]) != set(SEEDS):
        raise RuntimeError("Part-5 result seeds are not the held-out set 10--29")
    if raw[["nonfinite_failure", "power_breakdown_failure"]].to_numpy().any():
        raise RuntimeError("Part-5 simulation contains a non-finite or power breakdown")

    polar = raw[
        (raw["experiment"] == "stiefel_one_step")
        & (raw["method"] == "exact_polar_completion")
    ]
    if float(polar["max_gram_violation"].max()) > 2e-12:
        raise RuntimeError("exact polar baseline is no longer Stiefel to numerical precision")

    mclip = raw[
        (raw["experiment"] == "moving_spectral_hammer")
        & (raw["method"] == "exact_mclip")
    ]
    if float(mclip["max_spectral_violation"].max()) > 2e-12:
        raise RuntimeError("exact mclip baseline violates the spectral ceiling")

    out_cubic = raw[
        (raw["experiment"] == "stiefel_one_step")
        & (raw["scenario"] == "out_of_basin")
        & (raw["method"] == "one_cubic")
    ]
    rank_cubic = raw[
        (raw["experiment"] == "stiefel_one_step")
        & (raw["scenario"] == "rank_deficient")
        & (raw["method"] == "one_cubic")
    ]
    if not out_cubic["worsened_constraint"].all():
        raise RuntimeError("out-of-basin cubic test no longer worsens every controlled input")
    if not rank_cubic["rank_deficient_output"].all():
        raise RuntimeError("rank-deficient cubic test unexpectedly repairs a missing direction")

    exact_top = summary[
        (summary["experiment"] == "moving_spectral_hammer")
        & (summary["method"] == "exact_top_hammer")
    ].set_index("scenario")
    if float(exact_top.loc["one_violation_slow", "max_spectral_violation_mean"]) > 2e-12:
        raise RuntimeError("exact top hammer no longer solves the one-violation control")
    for scenario in ("four_violations_slow", "clustered_crossing_slow", "repeated_top_fast"):
        if float(exact_top.loc[scenario, "max_spectral_violation_mean"]) <= 0.1:
            raise RuntimeError(f"{scenario} no longer exposes the one-mode limitation")


def plot_summary(summary: pd.DataFrame) -> None:
    with plt.rc_context({"font.size": 12.5}):
        _plot_summary(summary)


def _plot_summary(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.8))
    palette = {
        "no_correction": "#9299a3",
        "one_cubic": "#7a3535",
        "exact_polar_completion": "#4c5159",
        "carried_power1_hammer": "#7a3535",
        "exact_top_hammer": "#b8a06a",
        "exact_mclip": "#4c5159",
    }

    # Full-rank Stiefel response across the controlled update sizes.
    ax = axes[0, 0]
    subset = summary[
        (summary.experiment == "stiefel_one_step")
        & (summary.m == 16)
        & (summary.rank_profile == "full")
    ]
    for method, group in subset.groupby("method", sort=False):
        group = group.sort_values("update_scale")
        y = np.maximum(group.gram_defect_rms_mean.to_numpy(), 1e-17)
        ax.plot(group.update_scale, y, marker="o", label=method.replace("_", " "),
                color=palette[method])
    ax.set(xlabel="tentative update spectral size", ylabel="output Gram defect (RMS)",
           title="One Stiefel correction (64×16)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=11.5)

    # Contraction factor exposes dimension sensitivity and the out-of-basin case.
    ax = axes[0, 1]
    cubic = summary[
        (summary.experiment == "stiefel_one_step")
        & (summary.method == "one_cubic")
        & (summary.rank_profile == "full")
    ].copy()
    no_corr = summary[
        (summary.experiment == "stiefel_one_step")
        & (summary.method == "no_correction")
        & (summary.rank_profile == "full")
    ][["scenario", "m", "gram_defect_rms_mean"]].rename(
        columns={"gram_defect_rms_mean": "input_defect"}
    )
    cubic = cubic.merge(no_corr, on=["scenario", "m"], how="left")
    cubic["contraction"] = cubic.gram_defect_rms_mean / cubic.input_defect
    for m, group in cubic.groupby("m"):
        group = group.sort_values("update_scale")
        ax.plot(group.update_scale, group.contraction, marker="o", label=f"m={m}",
                color={4: "#c99a9a", 16: "#a05656", 32: "#7a3535"}.get(m, "#4c5159"))
    ax.axhline(1.0, color="#12151a", linestyle="--", linewidth=1)
    ax.set(xlabel="tentative update spectral size", ylabel="cubic / input Gram defect",
           title="Cubic-step defect ratio vs update size")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=11.5)

    hammer = summary[summary.experiment == "moving_spectral_hammer"].copy()
    methods = ["no_correction", "carried_power1_hammer", "exact_top_hammer", "exact_mclip"]
    scenarios = [scenario.name for scenario in HAMMER_SCENARIOS]
    x = np.arange(len(scenarios))
    width = 0.19

    ax = axes[1, 0]
    for index, method in enumerate(methods):
        group = hammer[hammer.method == method].set_index("scenario").loc[scenarios]
        y = group.max_spectral_violation_mean.to_numpy()
        ax.bar(x + (index - 1.5) * width, y, width=width,
               label=method.replace("_", " "), color=palette[method])
    ax.set_xticks(x, [name.replace("_", "\n") for name in scenarios], fontsize=11.5)
    ax.set(ylabel="max spectral violation", title=f"Moving streams: final {TAIL_STEPS}-step mean")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    for index, method in enumerate(methods):
        group = hammer[hammer.method == method].set_index("scenario").loc[scenarios]
        y = group.approximation_error_mean.to_numpy()
        ax.bar(x + (index - 1.5) * width, np.maximum(y, 1e-17), width=width,
               label=method.replace("_", " "), color=palette[method])
    ax.set_xticks(x, [name.replace("_", "\n") for name in scenarios], fontsize=11.5)
    ax.set(ylabel="relative error to full mclip", title="Distance to full mclip, final 20 steps")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Part 5 local constraint simulations (float64 CPU, seeds 10–29)", fontsize=14)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=12)
    fig.savefig(FIGURE, dpi=180)
    plt.close(fig)


def print_findings(summary: pd.DataFrame) -> None:
    st = summary[
        (summary.experiment == "stiefel_one_step")
        & (summary.method == "one_cubic")
        & (summary.m == 16)
    ][["scenario", "gram_defect_rms_mean", "worsened_constraint_mean",
       "rank_deficient_output_mean"]]
    hm = summary[
        (summary.experiment == "moving_spectral_hammer")
        & summary.method.isin(["carried_power1_hammer", "exact_top_hammer", "exact_mclip"])
    ][["scenario", "method", "max_spectral_violation_mean", "approximation_error_mean",
       "strict_constraint_failure_mean"]]
    print("\nStiefel one-cubic summary (m=16):")
    print(st.to_string(index=False, float_format=lambda x: f"{x:.6e}"))
    print(f"\nSpectral-hammer final-{TAIL_STEPS} summary:")
    print(hm.to_string(index=False, float_format=lambda x: f"{x:.6e}"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(run_stiefel() + run_hammer())
    summary = make_summary(raw)
    validate_results(raw, summary)
    raw.to_csv(RAW_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    plot_summary(summary)
    print_findings(summary)
    print(f"\nwrote {RAW_CSV.relative_to(ROOT)} ({len(raw):,} rows)")
    print(f"wrote {SUMMARY_CSV.relative_to(ROOT)} ({len(summary):,} rows)")
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        # Redraw the figure from the saved summary ledger (no simulation).
        plot_summary(pd.read_csv(SUMMARY_CSV))
    else:
        main()
