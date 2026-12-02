"""Regression check for the published streamed-SVD vs PSGD blog numbers.

This pins the main table, paired intervals, iteration-budget table, selected
residuals from the Parts 3--5 identity ledger, and the deterministic values
displayed from the Part-3 and Part-5 local simulation summaries.  Wall-clock
microbenchmarks are deliberately not pinned.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SUMMARY_CSV = ROOT / "assets" / "images" / "experiment_summary.csv"
BUDGET_CSV = ROOT / "assets" / "images" / "streaming_iteration_budget.csv"
EXTENSION_CSV = ROOT / "assets" / "images" / "streaming_parts3_5_validation.csv"
PART3_SIM_CSV = ROOT / "assets" / "images" / "streaming_part3_summary.csv"
PART3_PAIRWISE_CSV = ROOT / "assets" / "images" / "streaming_part3_pairwise.csv"
PART3_TIMING_CSV = ROOT / "assets" / "images" / "streaming_part3_cpu_timing.csv"
PART5_SIM_CSV = ROOT / "assets" / "images" / "streaming_part5_simulations_summary.csv"
PART5_RAW_CSV = ROOT / "assets" / "images" / "streaming_part5_simulations.csv"


EXPECTED = {
    "fixed_64x32": {
        "stream_last10": 0.001491, "psgd_last10": 6.71e-10,
        "paired_gap_ci95_low": 0.00121, "paired_gap_ci95_high": 0.00177,
    },
    "fixed_128x64": {
        "stream_last10": 0.002284, "psgd_last10": 6.56e-10,
        "paired_gap_ci95_low": 0.00214, "paired_gap_ci95_high": 0.00243,
    },
    "drift5pct_64x32": {
        "stream_last10": 0.131816, "psgd_last10": 0.123142,
        "paired_gap_ci95_low": 0.00644, "paired_gap_ci95_high": 0.01091,
    },
    # drift10pct updated after retuning PSGD to (lr=0.5, betaL=0.70), matching
    # the high-drift regime used for heavy_drift_64x32 (15% drift).
    "drift10pct_64x32": {
        "stream_last10": 0.168087, "psgd_last10": 0.152452,
        "paired_gap_ci95_low": 0.01380, "paired_gap_ci95_high": 0.01747,
    },
    "drift5pct_128x64": {
        "stream_last10": 0.134867, "psgd_last10": 0.120285,
        "paired_gap_ci95_low": 0.01302, "paired_gap_ci95_high": 0.01615,
    },
    "noisy_drift_64x32": {
        "stream_last10": 0.636310, "psgd_last10": 0.606824,
        "paired_gap_ci95_low": 0.02874, "paired_gap_ci95_high": 0.03024,
    },
    "noisy_drift_128x64": {
        "stream_last10": 0.635395, "psgd_last10": 0.605927,
        "paired_gap_ci95_low": 0.02913, "paired_gap_ci95_high": 0.02981,
    },
    "heavy_drift_64x32": {
        "stream_last10": 0.191029, "psgd_last10": 0.185161,
        "paired_gap_ci95_low": 0.00379, "paired_gap_ci95_high": 0.00794,
    },
}

BUDGET_EXPECTED = {
    ("drift5pct_64x32", "stream_k1"): 0.132,
    ("drift5pct_64x32", "stream_k2"): 0.084,
    ("drift5pct_64x32", "psgd"): 0.123,
    ("drift10pct_64x32", "stream_k1"): 0.168,
    ("drift10pct_64x32", "stream_k2"): 0.107,
    ("drift10pct_64x32", "psgd"): 0.152,
    ("heavy_drift_64x32", "stream_k1"): 0.191,
    ("heavy_drift_64x32", "stream_k2"): 0.121,
    ("heavy_drift_64x32", "psgd"): 0.185,
    ("noisy_drift_64x32", "stream_k1"): 0.636,
    ("noisy_drift_64x32", "stream_k2"): 0.628,
    ("noisy_drift_64x32", "psgd"): 0.607,
}

EXTENSION_EXPECTED = {
    "part3_reassociation": 2.27e-16,
    "part3_shifted_program_equivalence": 4.92e-16,
    "part3_streamed_output_psgd_form": 1.61e-16,
    "part3_streamed_preconditioner_symmetric": 1.77e-17,
    "part3_streamed_preconditioner_positive_definite": 2.11e-2,
    "part3_streamed_output_vec_column_major": 1.60e-16,
    "part3_h00_shift_is_not_universal": 9.98e4,
    "part4_upper_triangular_qr_gauge": 4.24e-16,
    "part4_scqr_defect_identity": 2.56e-16,
    "part4_later_qr_recovers_basis": 3.31e-16,
    "part4_repeated_spectrum_polar_is_basis_invariant": 3.17e-16,
    "part5_stiefel_defect_recurrence": 2.14e-15,
    "part5_rank_deficiency_persists": 0.0,
    "part5_one_hammer_not_strict_clip": 1.30,
    "part5_repeated_exact_hammers_equal_mclip": 1.14e-15,
    "part5_cubic_right_action": 1.12e-16,
    "part5_cubic_in_basin_factor_positive_definite": 0.52,
    "part5_cubic_out_of_basin_factor_not_positive_definite": -0.50,
    "part5_cubic_indefinite_factor_can_still_contract": -0.50,
    "part5_cubic_between_sqrt3_sqrt5_defect_contracts": 0.0,
    "part5_cubic_beyond_sqrt5_defect_expands": 2.953125,
    "part5_hammer_right_action": 9.82e-17,
    "part5_hammer_factor_positive_definite": 5 / 7,
    "part5_mclip_right_action": 1.35e-15,
    "part5_mclip_factor_positive_definite": 2 / 3,
    "part5_mclip_rank_deficient_right_action": 4.64e-16,
    "part5_mclip_zero_singular_branch_uses_unit_scale": 0.0,
}

PART3_CONDITIONING_EXPECTED = {
    1e2: (9.267493151166e-4, 3.202321095473e-4, 0.0, 0.0),
    1e4: (0.4122074990769377, 0.4210866394900122, 0.0, 1.0),
    1e6: (0.6479471344178807, 0.6534586745723221, 0.0, 1.0),
}

PART3_TRACKING_EXPECTED = {
    ("fixed_log", "part1_qr"): 3.7901223514681275e-14,
    ("fixed_log", "part3_reordered_scqr"): 0.015430205866231,
    ("slow_drift", "part1_qr"): 0.0007370745939,
    ("slow_drift", "part3_reordered_scqr"): 0.0154486753550497,
    ("fast_drift", "part1_qr"): 0.0074049060059837,
    ("fast_drift", "part3_reordered_scqr"): 0.017188558382409,
}

PART3_PAIRWISE_RANGES = {
    # Float32 QR/Cholesky details vary modestly across BLAS/LAPACK builds.
    # These ranges pin the published scale/order, not non-portable last bits.
    ("tracking", "float64"): (0.0, 1e-10),
    ("tracking", "float32"): (5e-4, 2e-3),
    ("kappa_1e+04", "float32"): (8e-3, 1.5e-2),
    ("kappa_1e+06", "float32"): (1.4e-2, 2.5e-2),
}

PART3_H00_EXPECTED = {
    1e4: (0.9856934253663936, 0.00625),
    1e6: (0.9881951788190436, 0.0079166666666666),
}

PART5_STIEFEL_EXPECTED = {
    ("near", "no_correction"): (0.018365091871946, 0.0008531412526564),
    ("near", "one_cubic"): (0.0004032759793661, 1.8672975075500557e-5),
    ("moderate", "no_correction"): (0.1936383559185603, 0.0092803737822831),
    ("moderate", "one_cubic"): (0.0413016877528067, 0.0019243189663901),
    ("out_of_basin", "no_correction"): (2.0303353593858864, 0.1077170101198104),
    ("out_of_basin", "one_cubic"): (3.942257813303659, 0.0128653310705816),
    ("rank_deficient", "no_correction"): (0.2605405127381125, 0.0008844533445821),
    ("rank_deficient", "one_cubic"): (0.250083299333881, 6.8371551230372655e-6),
}

PART5_HAMMER_EXPECTED = {
    ("one_violation_slow", "no_correction"): 0.3721574351602321,
    ("one_violation_slow", "carried_power1_hammer"): 3.71801454407239e-5,
    ("one_violation_slow", "exact_top_hammer"): 3.6137759451548844e-16,
    ("one_violation_slow", "exact_mclip"): 2.2926105458509487e-16,
    ("four_violations_slow", "no_correction"): 0.4132944610961392,
    ("four_violations_slow", "carried_power1_hammer"): 0.3133092677478111,
    ("four_violations_slow", "exact_top_hammer"): 0.3132944610961392,
    ("four_violations_slow", "exact_mclip"): 5.623279619726417e-16,
    ("clustered_crossing_slow", "no_correction"): 0.2934213828176736,
    ("clustered_crossing_slow", "carried_power1_hammer"): 0.2423435012118409,
    ("clustered_crossing_slow", "exact_top_hammer"): 0.2065786171823264,
    ("clustered_crossing_slow", "exact_mclip"): 5.38458166943201e-16,
    ("repeated_top_fast", "no_correction"): 0.3200000000000003,
    ("repeated_top_fast", "carried_power1_hammer"): 0.32,
    ("repeated_top_fast", "exact_top_hammer"): 0.32,
    ("repeated_top_fast", "exact_mclip"): 5.806466418789568e-16,
}

PART5_HAMMER_CI_EXPECTED = {
    "one_violation_slow": 2.0963910220111607e-6,
    "clustered_crossing_slow": 0.0098280192962537,
}


def main():
    df = pd.read_csv(SUMMARY_CSV).set_index("experiment")
    missing = sorted(set(EXPECTED) - set(df.index))
    if missing:
        raise SystemExit(f"missing experiments in summary CSV: {missing}")

    for name, expected in EXPECTED.items():
        row = df.loc[name]
        for key, target in expected.items():
            actual = float(row[key])
            tolerance = 5e-12 if abs(target) < 1e-5 else 5e-6
            if abs(actual - target) > tolerance:
                raise SystemExit(
                    f"{name} {key} drifted: expected about {target}, got {actual}"
                )
        if int(row["evaluation_seeds"]) != 20:
            raise SystemExit(f"{name} no longer uses 20 held-out evaluation seeds")
        if (int(row["evaluation_seed_min"]), int(row["evaluation_seed_max"])) != (10, 29):
            raise SystemExit(f"{name} no longer uses held-out seeds 10--29")
        if float(row["paired_gap_ci95_low"]) <= 0:
            raise SystemExit(f"{name} paired 95% gap interval no longer favors PSGD")

    budget = pd.read_csv(BUDGET_CSV).set_index(["scenario", "method"])
    for key, target in BUDGET_EXPECTED.items():
        actual = float(budget.loc[key, "last10_error_mean"])
        if abs(actual - target) > 5e-4:
            raise SystemExit(f"budget row {key} drifted: expected about {target}, got {actual}")
        if (int(budget.loc[key, "evaluation_seed_min"]),
                int(budget.loc[key, "evaluation_seed_max"])) != (10, 29):
            raise SystemExit(f"budget row {key} no longer uses held-out seeds 10--29")

    extensions = pd.read_csv(EXTENSION_CSV).set_index("check")
    if len(extensions) != 38 or set(extensions["status"]) != {"pass"}:
        raise SystemExit("Parts 3--5 validation ledger is not a clean 38/38")
    for name, target in EXTENSION_EXPECTED.items():
        actual = float(extensions.loc[name, "value"])
        tolerance = 5e-18 if target == 0 else 0.05 * abs(target)
        if abs(actual - target) > tolerance:
            raise SystemExit(
                f"extension row {name} drifted: expected about {target}, got {actual}"
            )

    part3 = pd.read_csv(PART3_SIM_CSV)
    if len(part3) != 120:
        raise SystemExit(f"Part-3 simulation summary should have 120 rows, got {len(part3)}")
    if set(part3["seeds"]) != {20} or set(part3["seed_min"]) != {10} or set(part3["seed_max"]) != {29}:
        raise SystemExit("Part-3 simulations no longer use held-out seeds 10--29")

    for kappa, expected in PART3_CONDITIONING_EXPECTED.items():
        row = part3[
            (part3["group"] == "conditioning")
            & (part3["dtype"] == "float64")
            & (part3["init"] == "random")
            & (part3["method"] == "part3_reordered_scqr")
            & (part3["kappa"] == kappa)
        ]
        if len(row) != 1:
            raise SystemExit(f"missing unique Part-3 conditioning row for kappa={kappa}")
        actual = tuple(
            float(row.iloc[0][column])
            for column in (
                "polar_error_mean", "state_defect_mean", "fallback_step_rate_mean",
                "finite_poor_orth_step_rate_mean",
            )
        )
        for label, got, target in zip(
            ("polar error", "state defect", "fallback rate", "poor-finite rate"),
            actual,
            expected,
        ):
            if abs(got - target) > max(5e-10, 5e-6 * abs(target)):
                raise SystemExit(
                    f"Part-3 kappa={kappa:g} {label} drifted: expected {target}, got {got}"
                )

    for (regime, method), target in PART3_TRACKING_EXPECTED.items():
        row = part3[
            (part3["group"] == "tracking")
            & (part3["dtype"] == "float64")
            & (part3["regime"] == regime)
            & (part3["method"] == method)
        ]
        if len(row) != 1:
            raise SystemExit(f"missing unique Part-3 tracking row {(regime, method)}")
        actual = float(row.iloc[0]["polar_error_mean"])
        if abs(actual - target) > max(5e-12, 5e-6 * abs(target)):
            raise SystemExit(
                f"Part-3 tracking row {(regime, method)} drifted: expected {target}, got {actual}"
            )

    for kappa, target in ((1e4, 1 / 240), (1e6, 1 / 60)):
        row = part3[
            (part3["group"] == "conditioning")
            & (part3["dtype"] == "float32")
            & (part3["init"] == "random")
            & (part3["method"] == "part3_reordered_scqr")
            & (part3["kappa"] == kappa)
        ]
        if len(row) != 1:
            raise SystemExit(f"missing unique Part-3 float32 fallback row for kappa={kappa:g}")
        actual = float(row.iloc[0]["fallback_step_rate_mean"])
        if abs(actual - target) > 5e-12:
            raise SystemExit(f"Part-3 float32 fallback rate drifted at kappa={kappa:g}")

    for kappa, (target_ratio, target_severe) in PART3_H00_EXPECTED.items():
        row = part3[
            (part3["group"] == "conditioning")
            & (part3["dtype"] == "float64")
            & (part3["init"] == "random")
            & (part3["method"] == "part3_reordered_scqr")
            & (part3["kappa"] == kappa)
        ]
        actual_ratio = float(row.iloc[0]["h00_proxy_ratio_mean"])
        actual_severe = float(row.iloc[0]["h00_severe_proxy_underestimate_rate_mean"])
        if abs(actual_ratio - target_ratio) > 5e-6 or abs(actual_severe - target_severe) > 5e-12:
            raise SystemExit(f"Part-3 H00 proxy statistics drifted at kappa={kappa:g}")

    pairwise = pd.read_csv(PART3_PAIRWISE_CSV)
    if len(pairwise) != 600 or set(pairwise["seed"]) != set(range(10, 30)):
        raise SystemExit("Part-3 pairwise ledger has the wrong dimensions or seeds")
    for (regime_or_group, dtype), (low, high) in PART3_PAIRWISE_RANGES.items():
        if regime_or_group == "tracking":
            rows = pairwise[
                (pairwise["group"] == "tracking")
                & (pairwise["dtype"] == dtype)
                & (pairwise["init"] == "random")
            ]
        else:
            rows = pairwise[
                (pairwise["group"] == "conditioning")
                & (pairwise["regime"] == regime_or_group)
                & (pairwise["dtype"] == dtype)
                & (pairwise["init"] == "random")
            ]
        actual = float(rows["part2_part3_gap_final"].mean())
        if not low <= actual <= high:
            raise SystemExit(
                f"Part-3 pairwise gap left its portable range for "
                f"{(regime_or_group, dtype)}: expected [{low}, {high}], got {actual}"
            )

    timing = pd.read_csv(PART3_TIMING_CSV).set_index("method")
    expected_methods = {
        "part1_qr", "part2_original_scqr", "part3_reordered_scqr", "ns5"
    }
    if set(timing.index) != expected_methods:
        raise SystemExit("Part-3 timing ledger has the wrong methods")
    for _, row in timing.iterrows():
        if (
            int(row["n"]) != 384
            or int(row["m"]) != 48
            or row["dtype"] != "float64"
            or int(row["blocks"]) != 21
            or int(row["steps_per_block"]) != 50
            or "randomized method order" not in row["timing_scope"]
        ):
            raise SystemExit("Part-3 timing protocol metadata drifted")
    timing_values = timing["median_ms_per_step"].to_numpy(dtype=float)
    if not ((timing_values > 0).all() and pd.notna(timing_values).all()):
        raise SystemExit("Part-3 timing ledger contains a non-positive or non-finite median")

    part5 = pd.read_csv(PART5_SIM_CSV)
    if len(part5) != 52:
        raise SystemExit(f"Part-5 simulation summary should have 52 rows, got {len(part5)}")
    if (
        set(part5["seeds"]) != {20}
        or set(part5["evaluation_seed_min"]) != {10}
        or set(part5["evaluation_seed_max"]) != {29}
    ):
        raise SystemExit("Part-5 simulations no longer use held-out seeds 10--29")

    stiefel = part5[(part5["experiment"] == "stiefel_one_step") & (part5["m"] == 16)]
    for (scenario, method), (target_mean, target_ci) in PART5_STIEFEL_EXPECTED.items():
        row = stiefel[(stiefel["scenario"] == scenario) & (stiefel["method"] == method)]
        if len(row) != 1:
            raise SystemExit(f"missing unique Part-5 Stiefel row {(scenario, method)}")
        actual_mean = float(row.iloc[0]["gram_defect_rms_mean"])
        actual_ci = float(row.iloc[0]["gram_defect_rms_ci95"])
        if abs(actual_mean - target_mean) > max(5e-10, 5e-6 * abs(target_mean)):
            raise SystemExit(f"Part-5 Stiefel mean drifted for {(scenario, method)}")
        if abs(actual_ci - target_ci) > max(5e-10, 5e-6 * abs(target_ci)):
            raise SystemExit(f"Part-5 Stiefel interval drifted for {(scenario, method)}")

    out_cubic = stiefel[
        (stiefel["scenario"] == "out_of_basin") & (stiefel["method"] == "one_cubic")
    ].iloc[0]
    rank_cubic = stiefel[
        (stiefel["scenario"] == "rank_deficient") & (stiefel["method"] == "one_cubic")
    ].iloc[0]
    if float(out_cubic["worsened_constraint_mean"]) != 1.0:
        raise SystemExit("out-of-basin cubic correction no longer worsens every trial")
    if float(rank_cubic["rank_deficient_output_mean"]) != 1.0:
        raise SystemExit("rank-deficient cubic correction no longer preserves rank failure")

    hammer = part5[part5["experiment"] == "moving_spectral_hammer"]
    for (scenario, method), target in PART5_HAMMER_EXPECTED.items():
        row = hammer[(hammer["scenario"] == scenario) & (hammer["method"] == method)]
        if len(row) != 1:
            raise SystemExit(f"missing unique Part-5 hammer row {(scenario, method)}")
        actual = float(row.iloc[0]["max_spectral_violation_mean"])
        if target < 1e-12:
            if actual > 2e-12:
                raise SystemExit(f"exact Part-5 baseline lost numerical feasibility at {(scenario, method)}")
        elif abs(actual - target) > max(5e-10, 5e-6 * abs(target)):
            raise SystemExit(f"Part-5 hammer value drifted for {(scenario, method)}")

    for scenario, target in PART5_HAMMER_CI_EXPECTED.items():
        row = hammer[
            (hammer["scenario"] == scenario)
            & (hammer["method"] == "carried_power1_hammer")
        ]
        actual = float(row.iloc[0]["max_spectral_violation_ci95"])
        if abs(actual - target) > max(5e-10, 5e-6 * abs(target)):
            raise SystemExit(f"Part-5 hammer interval drifted for {scenario}")
        if float(row.iloc[0]["strict_constraint_failure_mean"]) != 1.0:
            raise SystemExit(f"Part-5 carried hammer no longer fails the strict test for {scenario}")

    part5_raw = pd.read_csv(PART5_RAW_CSV)
    if len(part5_raw) != 26_320 or set(part5_raw["seed"]) != set(range(10, 30)):
        raise SystemExit("Part-5 raw ledger has the wrong dimensions or seeds")
    if set(part5_raw["dtype"]) != {"float64"}:
        raise SystemExit("Part-5 raw ledger is no longer a float64 experiment")

    if part5[["nonfinite_failure_mean", "power_breakdown_failure_mean"]].to_numpy().max() != 0:
        raise SystemExit("Part-5 simulation now contains a non-finite or power breakdown")

    print("streaming-svd-vs-psgd regression check passed")


if __name__ == "__main__":
    main()
