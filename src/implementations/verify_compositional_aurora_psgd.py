#!/usr/bin/env python3
"""Numerical audit for the Compositional-Muon and Aurora PSGD case studies.

The script checks exact, finite-dimensional identities.  It does not reproduce
the transformer-training claims in the source posts and deliberately uses an
SVD polar factor rather than either release's finite low-precision polynomial.

Outputs
-------
assets/images/compositional_muon_psgd.csv
assets/images/compositional_muon_psgd.png
assets/images/aurora_psgd.csv
assets/images/aurora_psgd.png
assets/images/aurora_psgd_jacobi.csv
assets/images/aurora_psgd_jacobi.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "images"

C_BG = "#e8e4df"
C_TEXT = "#12151a"
C_GRID = "#d4cfc9"
C_ROSE = "#7a3535"
C_ROSE_LIGHT = "#a05656"
C_ROSE_PALE = "#b07d7d"
C_SLATE = "#4c5159"
C_SLATE_LIGHT = "#9299a3"
C_GOLD = "#8a6f4d"

plt.rcParams.update(
    {
        "figure.facecolor": C_BG,
        "axes.facecolor": C_BG,
        "text.color": C_TEXT,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "axes.edgecolor": C_GRID,
        "grid.color": C_GRID,
        "grid.alpha": 0.55,
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.titlesize": 12.5,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 180,
        "lines.solid_capstyle": "round",
    }
)


def sym_power(a: np.ndarray, exponent: float, floor: float = 1e-14) -> np.ndarray:
    """Spectral power of a symmetric positive-(semi)definite matrix."""

    a = 0.5 * (a + a.T)
    vals, vecs = np.linalg.eigh(a)
    scale = max(float(np.max(np.abs(vals))), 1.0)
    vals = np.maximum(vals, floor * scale)
    return (vecs * vals**exponent) @ vecs.T


def polar(x: np.ndarray) -> np.ndarray:
    """Exact thin polar factor under NumPy's SVD convention."""

    u, _, vh = np.linalg.svd(x, full_matrices=False)
    return u @ vh


def opnorm(x: np.ndarray) -> float:
    return float(np.linalg.svd(x, compute_uv=False)[0])


def relative_error(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))


def full_column_matrix(
    rows: int, cols: int, condition: float, rng: np.random.Generator
) -> np.ndarray:
    """A full-column matrix with geometric-mean singular value one."""

    q_left = np.linalg.qr(rng.standard_normal((rows, cols)), mode="reduced")[0]
    q_right = np.linalg.qr(rng.standard_normal((cols, cols)))[0]
    log_half = 0.5 * np.log(condition)
    singular = np.exp(np.linspace(log_half, -log_half, cols))
    return (q_left * singular) @ q_right.T


def cm_leg(
    signal: np.ndarray, partner: np.ndarray, budget: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact ideal half-split leg and its closed-form PSGD factor.

    Returns ``(delta, P, C, whitened_signal)`` where

        delta = -budget * signal @ P
              = -budget * polar(signal @ C^{-1}) @ C^{-1}.
    """

    gram = partner.T @ partner
    c = sym_power(gram, 0.5)
    c_inv = sym_power(gram, -0.5)
    whitened = signal @ c_inv
    inner_inv_root = sym_power(whitened.T @ whitened, -0.5)
    p = c_inv @ inner_inv_root @ c_inv
    delta = -budget * polar(whitened) @ c_inv
    return delta, p, c, whitened


def run_compositional() -> tuple[pd.DataFrame, dict[str, int]]:
    rows, cols = 32, 8
    budget = 0.5
    conditions = np.logspace(0, 6, 13)
    records: list[dict[str, float | int | str]] = []
    checks = {"passed": 0, "total": 0}

    def check(ok: bool, label: str, value: float) -> None:
        checks["total"] += 1
        if not ok:
            raise AssertionError(f"Compositional-Muon check failed: {label} ({value:.3e})")
        checks["passed"] += 1

    for seed in range(10):
        rng = np.random.default_rng(1000 + seed)
        g_product = rng.standard_normal((rows, rows))
        for condition in conditions:
            partner = full_column_matrix(rows, cols, float(condition), rng)
            signal = g_product @ partner
            delta, p, c, whitened = cm_leg(signal, partner, budget)

            delta_psgd = -budget * signal @ p
            action_error = relative_error(delta, delta_psgd)
            riccati_error = relative_error(
                p @ (signal.T @ signal) @ p, np.linalg.inv(partner.T @ partner)
            )
            chart_error = relative_error(delta @ c, -budget * polar(whitened))
            trust_ratio = opnorm(delta @ partner.T) / budget

            muon_delta = -budget * polar(signal)
            muon_trust_ratio = opnorm(muon_delta @ partner.T) / budget
            p_min_eig = float(np.linalg.eigvalsh(0.5 * (p + p.T))[0])

            # The most ill-conditioned cases reach kappa=1e6, so these are
            # double-precision backward-error thresholds rather than symbolic
            # equality tolerances.
            check(action_error < 2e-5, "PSGD action identity", action_error)
            check(riccati_error < 2e-4, "Riccati stationarity", riccati_error)
            check(chart_error < 2e-5, "partner-chart identity", chart_error)
            check(abs(trust_ratio - 1.0) < 2e-4, "half-split trust budget", trust_ratio - 1.0)
            check(p_min_eig > 0.0, "SPD factor", p_min_eig)

            records.append(
                {
                    "experiment": "partner_condition",
                    "seed": seed,
                    "condition": float(condition),
                    "cm_trust_ratio": trust_ratio,
                    "muon_trust_ratio": muon_trust_ratio,
                    "psgd_action_error": action_error,
                    "riccati_error": riccati_error,
                    "chart_error": chart_error,
                    "gauge_error": np.nan,
                    "p_min_eigenvalue": p_min_eig,
                }
            )

    # Gauge test for the full two-leg first-order product perturbation.
    for seed in range(10):
        rng = np.random.default_rng(2000 + seed)
        a = full_column_matrix(rows, cols, 30.0, rng)
        b = full_column_matrix(rows, cols, 50.0, rng)
        g_product = rng.standard_normal((rows, rows))
        g_a, g_b = g_product @ b, g_product.T @ a
        d_a, _, _, _ = cm_leg(g_a, b, budget)
        d_b, _, _, _ = cm_leg(g_b, a, budget)
        d_product = d_a @ b.T + a @ d_b.T

        for condition in (1.0, 3.0, 10.0, 30.0, 100.0):
            gauge = full_column_matrix(cols, cols, condition, rng)
            gauge_inv_t = np.linalg.inv(gauge).T
            a_g, b_g = a @ gauge, b @ gauge_inv_t
            g_a_g, g_b_g = g_a @ gauge_inv_t, g_b @ gauge
            d_a_g, _, _, _ = cm_leg(g_a_g, b_g, budget)
            d_b_g, _, _, _ = cm_leg(g_b_g, a_g, budget)
            d_product_g = d_a_g @ b_g.T + a_g @ d_b_g.T
            gauge_error = relative_error(d_product_g, d_product)
            check(gauge_error < 3e-7, "GL gauge invariance", gauge_error)

            records.append(
                {
                    "experiment": "gauge",
                    "seed": seed,
                    "condition": condition,
                    "cm_trust_ratio": np.nan,
                    "muon_trust_ratio": np.nan,
                    "psgd_action_error": np.nan,
                    "riccati_error": np.nan,
                    "chart_error": np.nan,
                    "gauge_error": gauge_error,
                    "p_min_eigenvalue": np.nan,
                }
            )

    frame = pd.DataFrame.from_records(records)
    frame.to_csv(OUT / "compositional_muon_psgd.csv", index=False)
    return frame, checks


def plot_compositional(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))

    cond = frame[frame["experiment"] == "partner_condition"]
    summary = cond.groupby("condition", as_index=False).median(numeric_only=True)
    ax = axes[0]
    ax.loglog(
        summary["condition"], summary["cm_trust_ratio"],
        color=C_ROSE, marker="o", lw=2.2, label="Compositional Muon",
    )
    ax.loglog(
        summary["condition"], summary["muon_trust_ratio"],
        color=C_SLATE, marker="s", lw=2.0, label="independent Muon",
    )
    ax.axhline(1.0, color=C_GOLD, ls="--", lw=1.2, label="declared leg budget")
    ax.set_xlabel("partner condition number")
    ax.set_ylabel("realized product norm / leg budget")
    ax.set_title("Realized product norm\nvs partner conditioning")
    ax.grid(True, which="both")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.loglog(
        summary["condition"], np.maximum(summary["psgd_action_error"], 1e-18),
        color=C_ROSE, marker="o", lw=2.2, label="CM = Li-corner action",
    )
    ax.loglog(
        summary["condition"], np.maximum(summary["riccati_error"], 1e-18),
        color=C_ROSE_PALE, marker="^", lw=1.9, label="Riccati residual",
    )
    gauge = frame[frame["experiment"] == "gauge"]
    gauge_summary = gauge.groupby("condition", as_index=False).median(numeric_only=True)
    ax.loglog(
        gauge_summary["condition"], np.maximum(gauge_summary["gauge_error"], 1e-18),
        color=C_SLATE, marker="s", lw=2.0, label="induced-update gauge error",
    )
    ax.axhline(2e-4, color=C_GOLD, ls="--", lw=1.2, label="audit threshold")
    ax.set_xlabel("partner or gauge condition number")
    ax.set_ylabel("relative numerical error")
    ax.set_title("Numerical error\nof the exact identities")
    ax.grid(True, which="both")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))

    fig.suptitle("Compositional Muon half-split leg, exact matrix functions", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "compositional_muon_psgd.png", bbox_inches="tight")
    plt.close(fig)


def row_projection(x: np.ndarray) -> np.ndarray:
    m, n = x.shape
    target = np.sqrt(n / m)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return target * x / np.maximum(norms, 1e-300)


def ideal_aurora(x: np.ndarray, iterations: int) -> np.ndarray:
    """Exact alternating row-oblique/Stiefel projections from Appendix F."""

    u = x.copy()
    for _ in range(iterations):
        u = polar(row_projection(u))
    return u


def released_aurora_exact(
    x: np.ndarray,
    iterations: int,
    beta: float = 0.5,
    eps: float = 1e-300,
) -> np.ndarray:
    """The released diagonal-carried iteration with an exact polar oracle.

    This mirrors aurora-release commit 7303d8c at the mathematical level: the
    diagonal multiplier is applied repeatedly to the original input, not to
    the previous polar iterate.  The release's row and leverage floors are
    retained through ``eps``; the tiny default leaves the positive-row exact
    tests unclipped.  Aspect-ratio scaling is intentionally omitted because it
    is an outer learning-rate convention rather than a feasibility step.
    """

    m, n = x.shape
    if m == n:
        return polar(x)
    if m < n:
        return released_aurora_exact(x.T, iterations, beta, eps).T
    target_row_sq = n / m
    row_norm = np.linalg.norm(x, axis=1, keepdims=True)
    d = 1.0 / np.maximum(row_norm, eps)
    u = polar(d * x)
    for _ in range(1, iterations):
        row_sq = np.sum(u * u, axis=1, keepdims=True)
        d *= (target_row_sq / np.maximum(row_sq, eps * eps)) ** beta
        u = polar(d * x)
    return u


def barthe_objective(x: np.ndarray, q: np.ndarray) -> float:
    """Convex equal-leverage objective for a positive diagonal scaling."""

    m, n = x.shape
    scaled_gram = x.T @ (np.exp(2.0 * q)[:, None] * x)
    sign, logdet = np.linalg.slogdet(scaled_gram)
    if sign <= 0:
        return float("inf")
    return float(logdet - 2.0 * (n / m) * np.sum(q))


def leverage_at_log_scale(x: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = polar(np.exp(q)[:, None] * x)
    return u, np.sum(u * u, axis=1)


def stiefel_residual(x: np.ndarray) -> float:
    n = x.shape[1]
    return float(np.linalg.norm(x.T @ x - np.eye(n), "fro") / np.sqrt(n))


def leverage_cv(x: np.ndarray) -> float:
    leverage = np.sum(x * x, axis=1)
    return float(np.std(leverage) / max(np.mean(leverage), 1e-300))


def alignment_ratio(g: np.ndarray, u: np.ndarray) -> float:
    optimum = float(np.sum(np.linalg.svd(g, compute_uv=False)))
    return float(np.sum(g * u) / max(optimum, 1e-300))


def column_major_vec(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).reshape(-1, order="F")


def run_aurora() -> tuple[pd.DataFrame, dict[str, int]]:
    m, n = 64, 16
    iteration_grid = (0, 1, 2, 4, 8, 12)
    records: list[dict[str, float | int | str]] = []
    checks = {"passed": 0, "total": 0}

    def check(ok: bool, label: str, value: float) -> None:
        checks["total"] += 1
        if not ok:
            raise AssertionError(f"Aurora check failed: {label} ({value:.3e})")
        checks["passed"] += 1

    # A frozen exact-polar Aurora direction is an SPD Kronecker action on the
    # named signal.  Check both the tall release chart and its wide transpose
    # analogue with literal column-major vectorization.
    frozen_rng = np.random.default_rng(2988)
    frozen_tall = frozen_rng.standard_normal((9, 4))
    tall_scale = np.exp(0.35 * frozen_rng.standard_normal(9))
    tall_d = np.diag(tall_scale)
    tall_h = sym_power(frozen_tall.T @ (tall_scale[:, None] ** 2 * frozen_tall), -0.5)
    tall_u = polar(tall_d @ frozen_tall)
    tall_p = np.kron(tall_h, tall_d)
    tall_vec_error = relative_error(
        tall_p @ column_major_vec(frozen_tall), column_major_vec(tall_u)
    )
    tall_p_min_eig = float(np.linalg.eigvalsh(0.5 * (tall_p + tall_p.T))[0])
    check(tall_vec_error < 3e-12, "frozen tall Kronecker action", tall_vec_error)
    check(tall_p_min_eig > 0.0, "frozen tall Kronecker SPD", tall_p_min_eig)
    records.append(
        {
            "seed": -3,
            "method": "frozen tall PSGD audit",
            "iterations": -1,
            "psgd_vec_error": tall_vec_error,
            "psgd_min_eigenvalue": tall_p_min_eig,
        }
    )

    frozen_wide = frozen_rng.standard_normal((4, 9))
    wide_scale = np.exp(0.35 * frozen_rng.standard_normal(9))
    wide_d = np.diag(wide_scale)
    wide_h = sym_power(frozen_wide @ (wide_scale[:, None] ** 2 * frozen_wide.T), -0.5)
    wide_u = polar(wide_d @ frozen_wide.T).T
    wide_p = np.kron(wide_d, wide_h)
    wide_vec_error = relative_error(
        wide_p @ column_major_vec(frozen_wide), column_major_vec(wide_u)
    )
    wide_p_min_eig = float(np.linalg.eigvalsh(0.5 * (wide_p + wide_p.T))[0])
    check(wide_vec_error < 3e-12, "frozen wide Kronecker action", wide_vec_error)
    check(wide_p_min_eig > 0.0, "frozen wide Kronecker SPD", wide_p_min_eig)
    records.append(
        {
            "seed": -3,
            "method": "frozen wide PSGD audit",
            "iterations": -1,
            "psgd_vec_error": wide_vec_error,
            "psgd_min_eigenvalue": wide_p_min_eig,
        }
    )

    # The released multiplier update is an exact variable-metric gradient
    # step on the equal-leverage (Barthe) objective.  Check the analytic
    # gradient, its positive metric, and the update identity independently of
    # the trajectory plots below.
    audit_rng = np.random.default_rng(2999)
    audit_x = audit_rng.standard_normal((12, 4))
    audit_q = 0.2 * audit_rng.standard_normal(12)
    _, audit_leverage = leverage_at_log_scale(audit_x, audit_q)
    target = audit_x.shape[1] / audit_x.shape[0]
    analytic_grad = 2.0 * (audit_leverage - target)
    step = 1e-6
    finite_grad = np.empty_like(audit_q)
    for i in range(audit_q.size):
        direction = np.zeros_like(audit_q)
        direction[i] = step
        finite_grad[i] = (
            barthe_objective(audit_x, audit_q + direction)
            - barthe_objective(audit_x, audit_q - direction)
        ) / (2.0 * step)
    grad_error = relative_error(finite_grad, analytic_grad)
    check(grad_error < 2e-8, "Barthe objective gradient", grad_error)

    log_ratio = np.log(audit_leverage / target)
    metric_diag = np.empty_like(log_ratio)
    close = np.abs(audit_leverage - target) < 1e-12
    metric_diag[close] = 2.0 * target
    metric_diag[~close] = 2.0 * (audit_leverage[~close] - target) / log_ratio[~close]
    check(float(metric_diag.min()) > 0.0, "Barthe metric positivity", float(metric_diag.min()))
    beta = 0.5
    metric_step = audit_q - beta * analytic_grad / metric_diag
    release_step = audit_q - beta * log_ratio
    step_error = relative_error(metric_step, release_step)
    check(step_error < 2e-13, "released multiplier is metric-gradient step", step_error)

    # The pinned release clamps leverage before its log-multiplier update.
    # That branch differs materially from the unclamped logarithmic-mean
    # metric, but it is still an exact variable-metric step when the metric is
    # defined with the same clamped leverage.  Use a full-rank matrix with one
    # tiny, nonzero row so this branch is exercised without a rank boundary.
    clamp_x = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [1e-12, 0.0],
        ]
    )
    clamp_q = np.zeros(clamp_x.shape[0])
    _, clamp_leverage = leverage_at_log_scale(clamp_x, clamp_q)
    clamp_target = clamp_x.shape[1] / clamp_x.shape[0]
    clamp_eps = 1e-3
    clamped_leverage = np.maximum(clamp_leverage, clamp_eps * clamp_eps)
    check(
        float(clamp_leverage.min()) < clamp_eps * clamp_eps,
        "release leverage clamp is active",
        float(clamp_leverage.min() - clamp_eps * clamp_eps),
    )
    unclamped_log_step = clamp_q - beta * np.log(clamp_leverage / clamp_target)
    clamped_log_step = clamp_q - beta * np.log(clamped_leverage / clamp_target)
    clamp_step_difference = relative_error(clamped_log_step, unclamped_log_step)
    check(
        clamp_step_difference > 1e-2,
        "clamped and unclamped multiplier steps differ",
        clamp_step_difference,
    )
    clamp_grad = 2.0 * (clamp_leverage - clamp_target)
    clamp_metric = 2.0 * (clamp_leverage - clamp_target) / np.log(
        clamped_leverage / clamp_target
    )
    clamp_metric_min = float(clamp_metric.min())
    check(clamp_metric_min > 0.0, "clamp-aware metric positivity", clamp_metric_min)
    clamp_metric_step = clamp_q - beta * clamp_grad / clamp_metric
    clamp_metric_step_error = relative_error(clamp_metric_step, clamped_log_step)
    check(
        clamp_metric_step_error < 2e-13,
        "clamped multiplier is clamp-metric gradient step",
        clamp_metric_step_error,
    )
    records.append(
        {
            "seed": -2,
            "method": "clamp-branch audit",
            "iterations": -1,
            "clamp_min_leverage": float(clamp_leverage.min()),
            "clamp_step_difference": clamp_step_difference,
            "clamp_metric_min": clamp_metric_min,
            "clamp_metric_step_error": clamp_metric_step_error,
        }
    )

    for seed in range(20):
        rng = np.random.default_rng(3000 + seed)
        base = rng.standard_normal((m, n))
        # A reproducible tall matrix with strongly nonuniform row energy.
        log_scale = np.linspace(-3.0, 3.0, m)
        rng.shuffle(log_scale)
        g = np.exp(log_scale)[:, None] * base

        muon = polar(g)
        normuon = row_projection(muon)
        check(stiefel_residual(muon) < 2e-12, "exact polar Stiefel residual", stiefel_residual(muon))
        check(leverage_cv(normuon) < 2e-12, "row projection leverage residual", leverage_cv(normuon))

        # The leverage-score bound from the Aurora post.
        sigma_min = float(np.linalg.svd(g, compute_uv=False)[-1])
        leverage = np.sum(muon * muon, axis=1)
        upper = np.sum(g * g, axis=1) / (sigma_min * sigma_min)
        bound_violation = float(np.max(leverage - upper))
        check(bound_violation < 2e-10, "leverage upper bound", bound_violation)

        for method, u in (("Muon", muon), ("row-normalized Muon", normuon)):
            records.append(
                {
                    "seed": seed,
                    "method": method,
                    "iterations": 0,
                    "leverage_cv": leverage_cv(u),
                    "stiefel_residual": stiefel_residual(u),
                    "alignment_ratio": alignment_ratio(g, u),
                    "leverage_bound_violation": bound_violation,
                    "recurrence_difference": np.nan,
                }
            )

        for iterations in iteration_grid[1:]:
            ideal = ideal_aurora(g, iterations)
            released = released_aurora_exact(g, iterations, beta=0.5)
            ideal_st = stiefel_residual(ideal)
            released_st = stiefel_residual(released)
            recurrence_difference = relative_error(released, ideal)
            # If D_k A = U_k H_k is a right polar decomposition, applying the
            # same positive row correction E_k gives
            # col(E_k D_k A) = col(E_k U_k).  Exact polar projectors, and hence
            # leverage vectors, therefore agree even when orientations differ.
            projector_difference = relative_error(
                released @ released.T, ideal @ ideal.T
            )
            leverage_difference = relative_error(
                np.sum(released * released, axis=1),
                np.sum(ideal * ideal, axis=1),
            )
            check(ideal_st < 3e-12, "ideal final Stiefel residual", ideal_st)
            check(released_st < 3e-12, "released exact-oracle Stiefel residual", released_st)
            check(
                projector_difference < 3e-12,
                "ideal/released projector equivalence",
                projector_difference,
            )
            check(
                leverage_difference < 3e-12,
                "ideal/released leverage equivalence",
                leverage_difference,
            )
            for method, u in (
                ("ideal alternating", ideal),
                ("accumulated D-state (exact polar)", released),
            ):
                records.append(
                    {
                        "seed": seed,
                        "method": method,
                        "iterations": iterations,
                        "leverage_cv": leverage_cv(u),
                        "stiefel_residual": stiefel_residual(u),
                        "alignment_ratio": alignment_ratio(g, u),
                        "leverage_bound_violation": bound_violation,
                        "recurrence_difference": recurrence_difference,
                        "projector_difference": projector_difference,
                        "leverage_difference": leverage_difference,
                    }
                )

        square = rng.standard_normal((n, n))
        square_error = relative_error(released_aurora_exact(square, 4), polar(square))
        check(square_error < 2e-12, "square Aurora reduces to Muon", square_error)

    # Full rank does not guarantee that a positive diagonal orbit contains an
    # equal-leverage frame.  This heavy-subspace example is a fixed point with
    # leverage [1, .2, .2, .2, .2, .2], even though the global balanced
    # Stiefel target set for 6x2 matrices is nonempty.
    heavy = np.zeros((6, 2))
    heavy[0, 0] = 1.0
    heavy[1:, 1] = 1.0
    for iterations in iteration_grid[1:]:
        u_heavy = released_aurora_exact(heavy, iterations, beta=0.5)
        records.append(
            {
                "seed": -1,
                "method": "heavy-subspace counterexample",
                "iterations": iterations,
                "leverage_cv": leverage_cv(u_heavy),
                "stiefel_residual": stiefel_residual(u_heavy),
                "alignment_ratio": alignment_ratio(heavy, u_heavy),
                "leverage_bound_violation": np.nan,
                "recurrence_difference": np.nan,
            }
        )
    heavy_cv = leverage_cv(released_aurora_exact(heavy, 12, beta=0.5))
    check(heavy_cv > 0.8, "heavy-subspace nonconvergence witness", heavy_cv)

    frame = pd.DataFrame.from_records(records)
    # A protocol-level statement only: both selected correction sequences lower
    # the median leverage spread between their first and final budgets.
    grouped = frame.groupby(["method", "iterations"], as_index=False).median(numeric_only=True)
    for method in ("ideal alternating", "accumulated D-state (exact polar)"):
        sub = grouped[grouped["method"] == method].sort_values("iterations")
        reduction = float(sub.iloc[-1]["leverage_cv"] / sub.iloc[0]["leverage_cv"])
        check(reduction < 0.25, f"seeded {method} leverage reduction", reduction)

    final_released = frame[
        (frame["method"] == "accumulated D-state (exact polar)")
        & (frame["iterations"] == 12)
    ]
    final_orientation_difference = float(final_released["recurrence_difference"].median())
    check(
        final_orientation_difference > 1e-4,
        "same projector does not imply same orientation",
        final_orientation_difference,
    )

    frame.to_csv(OUT / "aurora_psgd.csv", index=False)
    return frame, checks


def barthe_hessian(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hessian of Phi_A in log coordinates: 4 (diag(l) - P o P), P the
    projector onto the column space of diag(e^q) X."""

    u = polar(np.exp(q)[:, None] * x)
    proj = u @ u.T
    return 4.0 * (np.diag(np.diag(proj)) - proj * proj)


def run_aurora_jacobi() -> tuple[pd.DataFrame, dict[str, float], dict[str, int]]:
    """The release step versus the Jacobi (diagonal-Newton) step on Barthe's
    potential, and a convergence comparison of release / Jacobi / Newton on
    the same 64x16 seeded suite as run_aurora (r = n/m = 1/4)."""

    m, n = 64, 16
    r = n / m
    beta = 0.5
    checks = {"passed": 0, "total": 0}
    summary: dict[str, float] = {}

    def check(ok: bool, label: str, value: float) -> None:
        checks["total"] += 1
        if not ok:
            raise AssertionError(f"Aurora Jacobi check failed: {label} ({value:.3e})")
        checks["passed"] += 1

    def suite_matrix(seed: int) -> np.ndarray:
        rng = np.random.default_rng(3000 + seed)
        base = rng.standard_normal((m, n))
        log_scale = np.linspace(-3.0, 3.0, m)
        rng.shuffle(log_scale)
        return np.exp(log_scale)[:, None] * base

    def leverage(x: np.ndarray, q: np.ndarray) -> np.ndarray:
        return leverage_at_log_scale(x, q)[1]

    def release_step(lev: np.ndarray) -> np.ndarray:
        return -beta * np.log(lev / r)

    def jacobi_step(lev: np.ndarray) -> np.ndarray:
        return -2.0 * (lev - r) / (4.0 * lev * (1.0 - lev))

    def newton_step(x: np.ndarray, q: np.ndarray, lev: np.ndarray) -> np.ndarray:
        # the Hessian is singular along the gauge direction 1; minimum-norm solve
        return -np.linalg.lstsq(barthe_hessian(x, q), 2.0 * (lev - r), rcond=1e-12)[0]

    def balance(x: np.ndarray) -> np.ndarray:
        q = -np.log(np.linalg.norm(x, axis=1))
        for _ in range(60):
            lev = leverage(x, q)
            if np.max(np.abs(lev - r)) < 1e-14:
                break
            q = q + newton_step(x, q, lev)
        return q

    # (a) Hessian formula by finite differences of the analytic gradient
    x0 = suite_matrix(0)
    q0 = -np.log(np.linalg.norm(x0, axis=1)) + 0.1 * np.random.default_rng(1).standard_normal(m)
    h = 1e-6
    fd = np.empty((m, m))
    for i in range(m):
        e = np.zeros(m)
        e[i] = h
        fd[:, i] = (2.0 * (leverage(x0, q0 + e) - r) - 2.0 * (leverage(x0, q0 - e) - r)) / (2 * h)
    hess_error = relative_error(fd, barthe_hessian(x0, q0))
    check(hess_error < 1e-6, "Barthe Hessian 4(diag(l) - PoP) by finite differences", hess_error)
    summary["hessian_fd_error"] = hess_error

    # (b) near balance, release step = 2 beta (1 - r) x Jacobi step, with the
    # deviation shrinking linearly in the perturbation size
    records: list[dict[str, float | int | str]] = []
    deviations = {}
    for delta in (1e-1, 1e-2, 1e-3):
        ratios, devs = [], []
        for seed in range(20):
            x = suite_matrix(seed)
            qs = balance(x)
            balance_residual = float(np.max(np.abs(leverage(x, qs) - r)))
            check(balance_residual < 1e-10, "Newton drives the suite matrix to balance", balance_residual)
            pert = np.random.default_rng(4000 + seed).standard_normal(m)
            q = qs + delta * pert
            lev = leverage(x, q)
            rel, jac = release_step(lev), jacobi_step(lev)
            rel_c, jac_c = rel - rel.mean(), jac - jac.mean()        # gauge-fixed
            ratios.append(float(np.median(rel / jac)))
            devs.append(relative_error(rel_c, 2 * beta * (1 - r) * jac_c))
        deviations[delta] = float(np.median(devs))
        records.append({"experiment": "step_ratio", "delta": delta,
                        "median_ratio": float(np.median(ratios)),
                        "median_rel_deviation": deviations[delta]})
        check(abs(float(np.median(ratios)) - (1 - r)) < 5 * delta, "release/Jacobi ratio near 1 - r",
              abs(float(np.median(ratios)) - (1 - r)))
    slope = float(np.log10(deviations[1e-1] / deviations[1e-3]) / 2.0)
    check(abs(slope - 1.0) < 0.15, "deviation from (1-r) x Jacobi is first order in the perturbation", slope)
    summary.update({"ratio_at_1e-2": records[1]["median_ratio"],
                    "deviation_at_1e-2": deviations[1e-2], "deviation_slope": slope})

    # (c) convergence on the suite from the release's cold start q0 = -log||x_i||
    iters = 12
    for seed in range(20):
        x = suite_matrix(seed)
        for method in ("release (beta=1/2)", "Jacobi (diagonal Newton)", "Newton"):
            q = -np.log(np.linalg.norm(x, axis=1))
            for k in range(iters + 1):
                lev = leverage(x, q)
                records.append({"experiment": "convergence", "seed": seed, "method": method,
                                "iteration": k, "leverage_cv": float(np.std(lev) / np.mean(lev)),
                                "max_abs_residual": float(np.max(np.abs(lev - r)))})
                if k == iters:
                    break
                if method.startswith("release"):
                    q = q + release_step(np.maximum(lev, 1e-300))
                elif method.startswith("Jacobi"):
                    q = q + jacobi_step(lev)
                else:
                    q = q + newton_step(x, q, lev)
    frame = pd.DataFrame.from_records(records)
    conv = frame[frame["experiment"] == "convergence"]
    med = conv.groupby(["method", "iteration"])["leverage_cv"].median()
    for method in ("release (beta=1/2)", "Jacobi (diagonal Newton)", "Newton"):
        summary[f"cv_{method.split()[0].lower()}_k1"] = float(med[(method, 1)])
        summary[f"cv_{method.split()[0].lower()}_k12"] = float(med[(method, 12)])
    check(med[("Newton", 12)] < 1e-12, "Newton reaches balance on the suite", float(med[("Newton", 12)]))
    check(med[("release (beta=1/2)", 12)] < med[("release (beta=1/2)", 1)] * 1e-2,
          "release contracts on the suite", float(med[("release (beta=1/2)", 12)]))
    frame.to_csv(OUT / "aurora_psgd_jacobi.csv", index=False)
    return frame, summary, checks


def plot_aurora_jacobi(frame: pd.DataFrame) -> None:
    conv = frame[frame["experiment"] == "convergence"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))
    ax = axes[0]
    for method, color, marker in (("release (beta=1/2)", C_ROSE, "o"),
                                  ("Jacobi (diagonal Newton)", C_ROSE_PALE, "^"),
                                  ("Newton", C_SLATE, "s")):
        sub = conv[conv["method"] == method]
        q = sub.groupby("iteration")["leverage_cv"]
        med, lo, hi = q.median(), q.quantile(0.1), q.quantile(0.9)
        ax.semilogy(med.index, np.maximum(med.values, 1e-17), color=color, marker=marker, lw=2.0, label=method)
        ax.fill_between(med.index, np.maximum(lo.values, 1e-17), np.maximum(hi.values, 1e-17),
                        color=color, alpha=0.15, lw=0)
    ax.set_xlabel("iteration (from q0 = −log row norm)")
    ax.set_ylabel("row-leverage coefficient of variation")
    ax.set_title("Release, Jacobi and Newton\non Barthe's potential")
    ax.grid(True, which="both")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.4))
    ax = axes[1]
    st = frame[frame["experiment"] == "step_ratio"].sort_values("delta")
    ax.loglog(st["delta"], st["median_rel_deviation"], color=C_ROSE, marker="o", lw=2.0,
              label="‖release − (1−r)·Jacobi‖\n/ ‖(1−r)·Jacobi‖")
    ref = st["median_rel_deviation"].iloc[0] * st["delta"] / st["delta"].iloc[0]
    ax.loglog(st["delta"], ref, color=C_SLATE, ls="--", lw=1.2, label="slope 1")
    ax.set_xlabel("perturbation size around balance")
    ax.set_ylabel("median relative deviation")
    ax.set_title("Release step vs (1−r) × Jacobi step\nnear balance")
    ax.grid(True, which="both")
    ax.legend(frameon=False, loc="upper left")
    fig.suptitle("Aurora's row update on the 64×16 suite (r = 1/4, 20 seeds; band: 10–90%)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "aurora_psgd_jacobi.png", bbox_inches="tight")
    plt.close(fig)


def plot_aurora(frame: pd.DataFrame) -> None:
    grouped = frame.groupby(["method", "iterations"], as_index=False).median(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))

    ax = axes[0]
    for method, color, marker in (
        ("ideal alternating", C_ROSE, "o"),
        ("accumulated D-state (exact polar)", C_ROSE_PALE, "^"),
        ("heavy-subspace counterexample", C_GOLD, "x"),
    ):
        sub = grouped[grouped["method"] == method].sort_values("iterations")
        ax.semilogy(
            sub["iterations"], sub["leverage_cv"], color=color,
            marker=marker, lw=2.2, label=method,
        )
    muon_cv = float(grouped[grouped["method"] == "Muon"]["leverage_cv"].iloc[0])
    ax.axhline(muon_cv, color=C_SLATE, ls="--", lw=1.8, label="Muon")
    ax.set_xlabel("inner correction budget")
    ax.set_ylabel("row-leverage coefficient of variation")
    ax.set_title("Leverage spread\nvs inner correction budget")
    ax.grid(True, which="both")
    ax.legend(frameon=False)

    ax = axes[1]
    styles = {
        "Muon": (C_SLATE, "s"),
        "row-normalized Muon": (C_SLATE_LIGHT, "D"),
        "ideal alternating": (C_ROSE, "o"),
        "accumulated D-state (exact polar)": (C_ROSE_PALE, "^"),
    }
    for method, (color, marker) in styles.items():
        sub = grouped[grouped["method"] == method].sort_values("iterations")
        ax.plot(
            sub["leverage_cv"], sub["alignment_ratio"], color=color,
            marker=marker, lw=2.0, label=method,
        )
        if method in {
            "ideal alternating",
            "accumulated D-state (exact polar)",
        }:
            above = method == "ideal alternating"
            for _, row in sub.iterrows():
                ax.annotate(
                    f"{int(row['iterations'])}",
                    (row["leverage_cv"], row["alignment_ratio"]),
                    xytext=(0, 6 if above else -8), textcoords="offset points", fontsize=10.5, color=color,
                    ha="center", va="bottom" if above else "top",
                )
    ax.set_xscale("log")
    from matplotlib.ticker import LogLocator
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.set_xlabel("row-leverage coefficient of variation")
    ax.set_ylabel("normalized gradient-alignment score")
    ax.set_title("Leverage spread\nvs gradient alignment")
    ax.grid(True, which="both")
    ax.legend(frameon=False)

    fig.suptitle("Aurora with an exact polar oracle: 64×16 seeded suite (median of 20 seeds)\nand a 6×2 heavy-subspace example", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "aurora_psgd.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-figures", action="store_true", help="run checks and write CSVs only")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figures from the saved CSVs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot_compositional(pd.read_csv(OUT / "compositional_muon_psgd.csv"))
        plot_aurora(pd.read_csv(OUT / "aurora_psgd.csv"))
        plot_aurora_jacobi(pd.read_csv(OUT / "aurora_psgd_jacobi.csv"))
        return

    cm_frame, cm_checks = run_compositional()
    aurora_frame, aurora_checks = run_aurora()
    jacobi_frame, jacobi_summary, jacobi_checks = run_aurora_jacobi()
    aurora_checks["passed"] += jacobi_checks["passed"]
    aurora_checks["total"] += jacobi_checks["total"]
    print("Aurora Jacobi/Newton summary:", {k: f"{v:.4g}" for k, v in jacobi_summary.items()})
    if not args.no_figures:
        plot_compositional(cm_frame)
        plot_aurora(aurora_frame)
        plot_aurora_jacobi(jacobi_frame)

    total = cm_checks["total"] + aurora_checks["total"]
    passed = cm_checks["passed"] + aurora_checks["passed"]
    print(f"Compositional-Muon checks: {cm_checks['passed']}/{cm_checks['total']}")
    print(f"Aurora checks: {aurora_checks['passed']}/{aurora_checks['total']}")
    print(f"Combined checks: {passed}/{total}")


if __name__ == "__main__":
    main()
