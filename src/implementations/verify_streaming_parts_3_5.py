#!/usr/bin/env python3
"""Numerical identity checks for Su's streaming-Muon Parts 3--5.

These checks validate finite-dimensional algebra used by the companion post.
They are not a tracking theorem, a training benchmark, or an accelerator timing
comparison.  The random examples are deterministic and use float64.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "images" / "streaming_parts3_5_validation.csv"
RNG = np.random.default_rng(20260709)


def relerr(actual: np.ndarray, expected: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(expected, ord="fro")), np.finfo(float).tiny)
    return float(np.linalg.norm(actual - expected, ord="fro") / denom)


def align_column_signs(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    signs = np.sign(np.sum(reference * candidate, axis=0, keepdims=True))
    signs[signs == 0] = 1.0
    return candidate * signs


def shifted_cholesky_q(a: np.ndarray, eps: float) -> np.ndarray:
    """Return A R^{-1}, where R^T R=A^T A+eps*(A^T A)[0,0] I."""

    gram = a.T @ a
    shifted = gram + eps * gram[0, 0] * np.eye(gram.shape[0])
    r = np.linalg.cholesky(shifted).T
    return np.linalg.solve(r.T, a.T).T


def part3_original_v_step(m: np.ndarray, v: np.ndarray, eps: float) -> np.ndarray:
    q1 = shifted_cholesky_q(m @ v, eps)
    return shifted_cholesky_q(m.T @ q1, eps)


def part3_reordered_v_step(m: np.ndarray, v: np.ndarray, eps: float) -> np.ndarray:
    """Part 3's small-Gram reordering, without the production QR fallback."""

    a = (m.T @ m) @ v
    gram1 = v.T @ a
    r1 = np.linalg.cholesky(
        gram1 + eps * gram1[0, 0] * np.eye(gram1.shape[0])
    ).T
    b = np.linalg.solve(r1.T, a.T).T
    return shifted_cholesky_q(b, eps)


def exact_mclip(w: np.ndarray, ceiling: float = 1.0) -> np.ndarray:
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    return (u * np.minimum(s, ceiling)) @ vt


def exact_top_hammer(w: np.ndarray, ceiling: float = 1.0) -> np.ndarray:
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    return w - max(float(s[0] - ceiling), 0.0) * np.outer(u[:, 0], vt[0])


def make_matrix_with_singular_values(values: list[float]) -> np.ndarray:
    m = len(values)
    u, _ = np.linalg.qr(RNG.standard_normal((m + 3, m)), mode="reduced")
    v, _ = np.linalg.qr(RNG.standard_normal((m, m)))
    return (u * np.asarray(values)) @ v.T


def main() -> None:
    rows: list[dict[str, float | str]] = []

    def check(name: str, value: float, relation: str, threshold: float, passed: bool) -> None:
        rows.append(
            {
                "check": name,
                "value": value,
                "relation": relation,
                "threshold": threshold,
                "status": "pass" if passed else "FAIL",
            }
        )
        if not passed:
            raise AssertionError(
                f"{name}: value={value:.6e} did not satisfy {relation} {threshold:.6e}"
            )

    # Part 3: reassociation and the two SCQR programs agree on a well-conditioned
    # float64 example.  This does not claim bitwise equivalence in low precision.
    m = RNG.standard_normal((24, 7))
    v, _ = np.linalg.qr(RNG.standard_normal((7, 7)))
    r_inv = np.linalg.inv(np.triu(RNG.standard_normal((7, 7))) + 4.0 * np.eye(7))
    lhs = m.T @ (m @ (v @ r_inv))
    rhs = ((m.T @ m) @ v) @ r_inv
    value = relerr(lhs, rhs)
    check("part3_reassociation", value, "<=", 5e-15, value <= 5e-15)

    original = part3_original_v_step(m, v, eps=1e-7)
    reordered = part3_reordered_v_step(m, v, eps=1e-7)
    value = relerr(reordered, original)
    check("part3_shifted_program_equivalence", value, "<=", 2e-13, value <= 2e-13)

    # The streamed output is exactly an SPD right-preconditioned action on the
    # named matrix signal.  Let D contain the positive column norms of M V.
    # Then U = M V D^{-1}, hence U V^T = M P_V for
    # P_V = V D^{-1} V^T.  With full-column-rank M and invertible V, every
    # diagonal entry of D is positive and P_V is symmetric positive definite.
    rng_form = np.random.default_rng(20260710)
    left_form, _ = np.linalg.qr(rng_form.standard_normal((13, 5)), mode="reduced")
    right_form, _ = np.linalg.qr(rng_form.standard_normal((5, 5)))
    m_form = (left_form * np.linspace(0.7, 2.1, 5)) @ right_form.T
    frame_form, _ = np.linalg.qr(rng_form.standard_normal((5, 5)))
    upper_form = np.triu(rng_form.standard_normal((5, 5)))
    upper_form[np.diag_indices(5)] = np.linspace(0.8, 1.6, 5)
    v_form = frame_form @ upper_form
    mv_form = m_form @ v_form
    column_norms = np.linalg.norm(mv_form, axis=0)
    d_inv = np.diag(1.0 / column_norms)
    u_form = mv_form @ d_inv
    output_form = u_form @ v_form.T
    p_v = v_form @ d_inv @ v_form.T

    value = relerr(output_form, m_form @ p_v)
    check("part3_streamed_output_psgd_form", value, "<=", 3e-15, value <= 3e-15)

    value = relerr(p_v.T, p_v)
    check("part3_streamed_preconditioner_symmetric", value, "<=", 2e-15, value <= 2e-15)

    min_eigenvalue = float(np.linalg.eigvalsh(p_v)[0])
    check(
        "part3_streamed_preconditioner_positive_definite",
        min_eigenvalue,
        ">",
        0.0,
        min_eigenvalue > 0.0,
    )

    # NumPy's order="F" stacks matrix columns, matching the conventional vec
    # identity vec(M P) = (P^T kron I_n) vec(M).
    vec_output = output_form.reshape(-1, order="F")[:, None]
    vec_action = (
        np.kron(p_v.T, np.eye(m_form.shape[0]))
        @ m_form.reshape(-1, order="F")
    )[:, None]
    value = relerr(vec_output, vec_action)
    check(
        "part3_streamed_output_vec_column_major",
        value,
        "<=",
        3e-15,
        value <= 3e-15,
    )

    # The ridge bound is non-strict for a singular Gram matrix.
    h = np.diag([9.0, 4.0, 1.0, 0.0])
    lam_max = float(np.linalg.eigvalsh(h)[-1])
    eps = 1e-7
    cond = float(np.linalg.cond(h + eps * lam_max * np.eye(4)))
    bound = 1.0 + 1.0 / eps
    check("part3_ridge_condition_bound", cond / bound, "<=", 1.0 + 1e-10, cond <= bound * (1 + 1e-10))

    # H[0,0] is not a universal substitute for lambda_max(H): it only becomes
    # one after the first tracked direction is aligned with the leading mode.
    h_misaligned = np.diag([1e-8, 1.0])
    heuristic_eps = 1e-3
    heuristic_shift = heuristic_eps * h_misaligned[0, 0]
    heuristic_cond = float(
        np.linalg.cond(h_misaligned + heuristic_shift * np.eye(2))
    )
    nominal_bound = 1.0 + 1.0 / heuristic_eps
    ratio = heuristic_cond / nominal_bound
    check("part3_h00_shift_is_not_universal", ratio, ">=", 1e4, ratio >= 1e4)

    # Part 4: right multiplication by an invertible upper-triangular matrix
    # preserves the exact QR basis up to column signs.
    x = RNG.standard_normal((15, 6))
    t = np.triu(RNG.standard_normal((6, 6)))
    t[np.diag_indices(6)] = np.linspace(1.0, 2.0, 6)
    qx, _ = np.linalg.qr(x, mode="reduced")
    qxt, _ = np.linalg.qr(x @ t, mode="reduced")
    qxt = align_column_signs(qx, qxt)
    value = relerr(qxt, qx)
    check("part4_upper_triangular_qr_gauge", value, "<=", 2e-15, value <= 2e-15)

    x_colnorm = x / np.linalg.norm(x, axis=0, keepdims=True)
    q_colnorm, _ = np.linalg.qr(x_colnorm, mode="reduced")
    q_colnorm = align_column_signs(qx, q_colnorm)
    value = relerr(q_colnorm, qx)
    check("part4_colnorm_qr_gauge", value, "<=", 2e-15, value <= 2e-15)

    m_double = RNG.standard_normal((18, 6))
    v_double, _ = np.linalg.qr(RNG.standard_normal((6, 6)))
    q_direct, _ = np.linalg.qr((m_double.T @ m_double) @ v_double)
    q_inner, _ = np.linalg.qr(m_double @ v_double, mode="reduced")
    q_double, _ = np.linalg.qr(m_double.T @ q_inner)
    q_double = align_column_signs(q_direct, q_double)
    value = relerr(q_double, q_direct)
    check("part4_double_qr_same_flag", value, "<=", 3e-15, value <= 3e-15)

    # Shifted Cholesky QR is not orthogonal, but its defect has an exact form
    # and a later exact QR returns the same basis class.
    gram = x.T @ x
    shift = 1e-5 * float(np.linalg.eigvalsh(gram)[-1])
    r = np.linalg.cholesky(gram + shift * np.eye(6)).T
    q_tilde = np.linalg.solve(r.T, x.T).T
    defect = q_tilde.T @ q_tilde
    predicted = np.eye(6) - shift * np.linalg.inv(r).T @ np.linalg.inv(r)
    value = relerr(defect, predicted)
    check("part4_scqr_defect_identity", value, "<=", 3e-15, value <= 3e-15)

    qq, _ = np.linalg.qr(q_tilde, mode="reduced")
    qq = align_column_signs(qx, qq)
    value = relerr(qq, qx)
    check("part4_later_qr_recovers_basis", value, "<=", 2e-15, value <= 2e-15)

    # Strict eigenvalue separation alone is not enough to recover the ordered
    # eigenbasis from V0=I.  A permuted diagonal H leaves that flag unchanged.
    h_bad = np.diag([1.0, 4.0])
    v_bad = np.eye(2)
    for _ in range(8):
        v_bad, _ = np.linalg.qr(h_bad @ v_bad)
    ordered_basis = np.array([[0.0, 1.0], [1.0, 0.0]])
    distance = relerr(v_bad, ordered_basis)
    check("part4_ordered_basis_counterexample", distance, ">=", 0.9, distance >= 0.9)

    # Repeated singular values make the basis non-identifiable, but not the
    # polar output: any orthogonal cached basis reconstructs the same factor.
    q_equal, _ = np.linalg.qr(RNG.standard_normal((11, 4)), mode="reduced")
    v_equal, _ = np.linalg.qr(RNG.standard_normal((4, 4)))
    scale = 2.5
    m_equal = scale * q_equal @ v_equal.T
    v_hat, _ = np.linalg.qr(RNG.standard_normal((4, 4)))
    u_hat_raw = m_equal @ v_hat
    u_hat = u_hat_raw / np.linalg.norm(u_hat_raw, axis=0, keepdims=True)
    value = relerr(u_hat @ v_hat.T, m_equal / scale)
    check("part4_repeated_spectrum_polar_is_basis_invariant", value, "<=", 3e-15, value <= 3e-15)

    # Part 5: one cubic polar correction has an exact Gram-defect recurrence.
    q, _ = np.linalg.qr(RNG.standard_normal((10, 4)), mode="reduced")
    z, _ = np.linalg.qr(RNG.standard_normal((4, 4)))
    w = (q * np.array([0.85, 0.95, 1.05, 1.15])) @ z.T
    eye = np.eye(4)
    e = w.T @ w - eye
    w_plus = 1.5 * w - 0.5 * w @ (w.T @ w)
    e_plus = w_plus.T @ w_plus - eye
    predicted = -0.75 * (e @ e) + 0.25 * (e @ e @ e)
    value = relerr(e_plus, predicted)
    check("part5_stiefel_defect_recurrence", value, "<=", 2e-13, value <= 2e-13)

    contraction_ratio = float(np.linalg.norm(e_plus, ord="fro") / np.linalg.norm(e, ord="fro"))
    check("part5_local_stiefel_contraction", contraction_ratio, "<", 1.0, contraction_ratio < 1.0)

    rank_deficient = np.zeros((6, 3))
    rank_deficient[0, 0] = 0.9
    rank_deficient[1, 1] = 1.1
    for _ in range(8):
        rank_deficient = 1.5 * rank_deficient - 0.5 * rank_deficient @ (
            rank_deficient.T @ rank_deficient
        )
    min_singular = float(np.linalg.svd(rank_deficient, compute_uv=False)[-1])
    check("part5_rank_deficiency_persists", min_singular, "<=", 1e-15, min_singular <= 1e-15)

    # One exact top-mode correction equals full clipping only when at most one
    # singular value violates the ceiling.
    one = make_matrix_with_singular_values([1.4, 0.9, 0.7, 0.4])
    value = relerr(exact_top_hammer(one), exact_mclip(one))
    check("part5_one_violation_equals_mclip", value, "<=", 3e-15, value <= 3e-15)

    many = make_matrix_with_singular_values([1.4, 1.3, 1.2, 0.7])
    one_hammer = exact_top_hammer(many)
    remaining_norm = float(np.linalg.svd(one_hammer, compute_uv=False)[0])
    check("part5_one_hammer_not_strict_clip", remaining_norm, ">", 1.0, remaining_norm > 1.0 + 1e-12)

    repeated = many.copy()
    for _ in range(3):
        repeated = exact_top_hammer(repeated)
    value = relerr(repeated, exact_mclip(many))
    check("part5_repeated_exact_hammers_equal_mclip", value, "<=", 5e-15, value <= 5e-15)

    # The cubic Stiefel correction is a right action by the symmetric factor
    # P_c=(3I-W^T W)/2.  Its smallest eigenvalue is
    # (3-||W||_2^2)/2, so P_c is positive definite exactly when
    # ||W||_2 < sqrt(3).  The two controlled examples check both sides of that
    # boundary; this is a statement about the action factor, not a global
    # convergence theorem for repeated cubic corrections.
    rng_actions = np.random.default_rng(20260711)
    left_cubic, _ = np.linalg.qr(
        rng_actions.standard_normal((10, 4)), mode="reduced"
    )
    right_cubic, _ = np.linalg.qr(rng_actions.standard_normal((4, 4)))
    w_cubic = (left_cubic * np.array([0.70, 0.95, 1.10, 1.40])) @ right_cubic.T
    p_cubic = 0.5 * (3.0 * np.eye(4) - w_cubic.T @ w_cubic)
    cubic_direct = 1.5 * w_cubic - 0.5 * w_cubic @ (w_cubic.T @ w_cubic)
    value = relerr(cubic_direct, w_cubic @ p_cubic)
    check("part5_cubic_right_action", value, "<=", 3e-15, value <= 3e-15)

    value = relerr(p_cubic.T, p_cubic)
    check("part5_cubic_factor_symmetric", value, "<=", 2e-15, value <= 2e-15)

    sigma_max = float(np.linalg.svd(w_cubic, compute_uv=False)[0])
    cubic_min_eigenvalue = float(np.linalg.eigvalsh(p_cubic)[0])
    cubic_expected_margin = 0.5 * (3.0 - sigma_max**2)
    value = abs(cubic_min_eigenvalue - cubic_expected_margin)
    check("part5_cubic_spd_margin_identity", value, "<=", 3e-15, value <= 3e-15)
    check(
        "part5_cubic_in_basin_factor_positive_definite",
        cubic_min_eigenvalue,
        ">",
        0.0,
        sigma_max < np.sqrt(3.0) and cubic_min_eigenvalue > 0.0,
    )

    w_cubic_out = (left_cubic * np.array([0.70, 0.95, 1.10, 2.00])) @ right_cubic.T
    p_cubic_out = 0.5 * (3.0 * np.eye(4) - w_cubic_out.T @ w_cubic_out)
    cubic_out_min_eigenvalue = float(np.linalg.eigvalsh(p_cubic_out)[0])
    check(
        "part5_cubic_out_of_basin_factor_not_positive_definite",
        cubic_out_min_eigenvalue,
        "<",
        0.0,
        float(np.linalg.norm(w_cubic_out, ord=2)) > np.sqrt(3.0)
        and cubic_out_min_eigenvalue < 0.0,
    )

    # Loss of SPD orientation at sqrt(3) is not the same as loss of
    # Gram-defect contraction.  At sigma=2 (between sqrt(3) and sqrt(5)),
    # the right factor is indefinite but the scalar Gram defect contracts to
    # zero.  At sigma=2.5>sqrt(5), the same defect expands.
    sigma_mid = 2.0
    mid_factor = 0.5 * (3.0 - sigma_mid**2)
    mid_defect = sigma_mid**2 - 1.0
    sigma_mid_plus = 0.5 * sigma_mid * (3.0 - sigma_mid**2)
    mid_defect_plus = sigma_mid_plus**2 - 1.0
    check(
        "part5_cubic_indefinite_factor_can_still_contract",
        mid_factor,
        "<",
        0.0,
        mid_factor < 0.0 and abs(mid_defect_plus) < abs(mid_defect),
    )
    mid_contraction_ratio = abs(mid_defect_plus) / abs(mid_defect)
    check(
        "part5_cubic_between_sqrt3_sqrt5_defect_contracts",
        mid_contraction_ratio,
        "<",
        1.0,
        mid_contraction_ratio < 1.0,
    )

    sigma_expanding = 2.5
    expanding_defect = sigma_expanding**2 - 1.0
    sigma_expanding_plus = 0.5 * sigma_expanding * (3.0 - sigma_expanding**2)
    expanding_defect_plus = sigma_expanding_plus**2 - 1.0
    expanding_ratio = abs(expanding_defect_plus) / abs(expanding_defect)
    check(
        "part5_cubic_beyond_sqrt5_defect_expands",
        expanding_ratio,
        ">",
        1.0,
        sigma_expanding > np.sqrt(5.0) and expanding_ratio > 1.0,
    )

    # For any unit carried vector v with sigma=||Wv||>1, the hammer is
    # W^+ = W P_h with P_h=I-(1-1/sigma)vv^T.  P_h has eigenvalue 1/sigma
    # along v and eigenvalue one on its orthogonal complement, hence is SPD.
    w_hammer = rng_actions.standard_normal((9, 4))
    v_hammer = rng_actions.standard_normal(4)
    v_hammer /= np.linalg.norm(v_hammer)
    w_hammer *= 1.4 / np.linalg.norm(w_hammer @ v_hammer)
    sigma_hammer = float(np.linalg.norm(w_hammer @ v_hammer))
    u_hammer = (w_hammer @ v_hammer) / sigma_hammer
    hammer_direct = w_hammer - (sigma_hammer - 1.0) * np.outer(
        u_hammer, v_hammer
    )
    p_hammer = np.eye(4) - (1.0 - 1.0 / sigma_hammer) * np.outer(
        v_hammer, v_hammer
    )
    value = relerr(hammer_direct, w_hammer @ p_hammer)
    check("part5_hammer_right_action", value, "<=", 3e-15, value <= 3e-15)

    value = relerr(p_hammer.T, p_hammer)
    check("part5_hammer_factor_symmetric", value, "<=", 2e-15, value <= 2e-15)

    hammer_min_eigenvalue = float(np.linalg.eigvalsh(p_hammer)[0])
    value = abs(hammer_min_eigenvalue - 1.0 / sigma_hammer)
    check("part5_hammer_selected_eigenvalue", value, "<=", 2e-15, value <= 2e-15)
    check(
        "part5_hammer_factor_positive_definite",
        hammer_min_eigenvalue,
        ">",
        0.0,
        sigma_hammer > 1.0 and hammer_min_eigenvalue > 0.0,
    )

    # Exact mclip applies the same idea to every singular direction.  With
    # V from W=U diag(sigma) V^T, the right factor has diagonal entries
    # min(1, 1/sigma_i) for positive sigma_i and is SPD.
    left_clip, _ = np.linalg.qr(
        rng_actions.standard_normal((10, 4)), mode="reduced"
    )
    right_clip, _ = np.linalg.qr(rng_actions.standard_normal((4, 4)))
    w_clip = (left_clip * np.array([1.50, 1.25, 0.80, 0.40])) @ right_clip.T
    _, singular_clip, vt_clip = np.linalg.svd(w_clip, full_matrices=False)
    clip_scales = np.minimum(1.0, 1.0 / singular_clip)
    p_clip = vt_clip.T @ np.diag(clip_scales) @ vt_clip
    value = relerr(exact_mclip(w_clip), w_clip @ p_clip)
    check("part5_mclip_right_action", value, "<=", 3e-15, value <= 3e-15)

    value = relerr(p_clip.T, p_clip)
    check("part5_mclip_factor_symmetric", value, "<=", 2e-15, value <= 2e-15)

    clip_min_eigenvalue = float(np.linalg.eigvalsh(p_clip)[0])
    check(
        "part5_mclip_factor_positive_definite",
        clip_min_eigenvalue,
        ">",
        0.0,
        clip_min_eigenvalue > 0.0,
    )

    # Exercise the zero-singular-value branch explicitly.  Setting its scale
    # to one keeps the factor positive definite while W P still equals mclip.
    w_clip_rank_deficient = (
        left_clip * np.array([1.50, 1.25, 0.80, 0.0])
    ) @ right_clip.T
    _, singular_rank_deficient, vt_rank_deficient = np.linalg.svd(
        w_clip_rank_deficient, full_matrices=False
    )
    rank_deficient_scales = np.ones_like(singular_rank_deficient)
    positive_mask = singular_rank_deficient > 1e-12
    rank_deficient_scales[positive_mask] = np.minimum(
        1.0, 1.0 / singular_rank_deficient[positive_mask]
    )
    p_clip_rank_deficient = (
        vt_rank_deficient.T
        @ np.diag(rank_deficient_scales)
        @ vt_rank_deficient
    )
    value = relerr(
        exact_mclip(w_clip_rank_deficient),
        w_clip_rank_deficient @ p_clip_rank_deficient,
    )
    check(
        "part5_mclip_rank_deficient_right_action",
        value,
        "<=",
        3e-15,
        value <= 3e-15,
    )
    zero_branch_scale = float(rank_deficient_scales[-1])
    check(
        "part5_mclip_zero_singular_branch_uses_unit_scale",
        abs(zero_branch_scale - 1.0),
        "<=",
        1e-15,
        abs(zero_branch_scale - 1.0) <= 1e-15,
    )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT, index=False)
    print(frame.to_string(index=False))
    print(f"\nstreaming Parts 3--5 identity checks passed: {len(frame)}/{len(frame)}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
