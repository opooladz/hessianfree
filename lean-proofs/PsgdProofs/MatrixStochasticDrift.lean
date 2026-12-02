/-
  # Matrix stochastic QEQ drift inequality
  # ──────────────────────────────────────
  #
  # The matrix analog of `eqStochasticScalar_linear_drift_at_half`
  # (in `PSGDVariants.lean`). For the perturbed update
  # `E_{k+1} = (1-α)·E_k + α·N_k` with bounded noise `‖N_k‖_F ≤ σ`,
  # the Frobenius-squared Lyapunov `V(E) := ‖E‖²_F` satisfies the
  # Robbins–Siegmund linear drift form:
  #
  #   V_{k+1}  ≤  2(1-α)²·V_k  +  2α²·σ²
  #
  # At the critical step α = 1/2, this simplifies to the clean
  # R-S form:
  #
  #   V_{k+1}  ≤  (1/2)·V_k  +  (1/2)·σ²
  #
  # which is exactly `V_k − αc·V_k + α·σ²` with `c = 1, α = 1/2`.
  # Composes with `RobbinsSiegmund` machinery for matrix stochastic
  # PSGD a.s. convergence.
-/
import Mathlib.Analysis.Matrix.Normed
import PsgdProofs.MatrixNSFrobenius

open scoped Matrix.Norms.Frobenius
open Matrix

namespace PsgdProofs

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- **Frobenius parallelogram-like AM-GM inequality.**
    `‖u + v‖_F² ≤ 2‖u‖_F² + 2‖v‖_F²`.

    Derived from the triangle inequality `‖u+v‖ ≤ ‖u‖+‖v‖` combined
    with `(a+b)² ≤ 2(a²+b²)` (which follows from `0 ≤ (a-b)²`).

    Works for any normed space (uses only `norm_add_le`), but stated
    for matrices here as the foundational building block for the
    matrix QEQ stochastic drift. -/
theorem frobenius_add_sq_le_two_mul (u v : Matrix n n ℝ) :
    ‖u + v‖^2 ≤ 2 * ‖u‖^2 + 2 * ‖v‖^2 := by
  have h_tri : ‖u + v‖ ≤ ‖u‖ + ‖v‖ := norm_add_le u v
  have h_nn_uv : 0 ≤ ‖u + v‖ := norm_nonneg _
  have h_sq : ‖u + v‖^2 ≤ (‖u‖ + ‖v‖)^2 := by
    rw [sq, sq]; exact mul_self_le_mul_self h_nn_uv h_tri
  nlinarith [sq_nonneg (‖u‖ - ‖v‖)]

/-- **Matrix stochastic drift at α = 1/2 — R-S linear form.**
    For the update `E_{k+1} = (1/2)·(E_k + N_k)` (stochastic QEQ-like
    update at the critical step), with bounded noise `‖N_k‖_F ≤ σ`:

        ‖E_{k+1}‖²_F  ≤  (1/2)·‖E_k‖²_F  +  (1/2)·σ²

    This is the matrix analog of `eqStochasticScalar_linear_drift_at_half`:
    the Robbins–Siegmund linear drift `V_{k+1} ≤ V_k − αc·V_k + α·σ²`
    with `α = 1/2, c = 1`.

    Composes with `RobbinsSiegmund` for matrix stochastic PSGD a.s.
    convergence to the noise basin. -/
theorem matrix_stochastic_drift_rs_at_half
    (E N : Matrix n n ℝ) (σ : ℝ) (hσ_nn : 0 ≤ σ) (hN : ‖N‖ ≤ σ) :
    ‖((1:ℝ)/2) • (E + N)‖^2 ≤ (1/2) * ‖E‖^2 + (1/2) * σ^2 := by
  have h_scale : ‖((1:ℝ)/2) • (E + N)‖^2 = (1/4) * ‖E + N‖^2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0:ℝ) < 1/2)]
    ring
  rw [h_scale]
  have h_amgm := frobenius_add_sq_le_two_mul E N
  have h_N_nn : 0 ≤ ‖N‖ := norm_nonneg _
  have h_N_sq : ‖N‖^2 ≤ σ^2 := by nlinarith
  linarith

/-- **Matrix stochastic drift — general α form.**
    For the update `E_{k+1} = (1-α)·E_k + α·N_k` with `α ∈ [0, 1]` and
    bounded noise `‖N_k‖_F ≤ σ`, the Frobenius-squared error satisfies:

        ‖E_{k+1}‖²_F  ≤  2(1-α)²·‖E_k‖²_F  +  2α²·σ²

    At α = 1/2 this collapses to `(1/2)‖E_k‖² + (1/2)σ²` (cf.
    `matrix_stochastic_drift_rs_at_half`).

    **Pointwise bound** — no expectation needed, no inner-product
    structure assumed. Works on any normed group. -/
theorem matrix_stochastic_drift_rs_general
    (E N : Matrix n n ℝ) (α σ : ℝ)
    (hα_nn : 0 ≤ α) (hα_le : α ≤ 1)
    (hσ_nn : 0 ≤ σ) (hN : ‖N‖ ≤ σ) :
    ‖(1 - α) • E + α • N‖^2 ≤ 2 * (1 - α)^2 * ‖E‖^2 + 2 * α^2 * σ^2 := by
  have h_1mα_nn : 0 ≤ 1 - α := by linarith
  have h_amgm := frobenius_add_sq_le_two_mul ((1 - α) • E) (α • N)
  have h_scale_E : ‖(1 - α) • E‖^2 = (1 - α)^2 * ‖E‖^2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg h_1mα_nn, mul_pow]
  have h_scale_N : ‖α • N‖^2 = α^2 * ‖N‖^2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hα_nn, mul_pow]
  rw [h_scale_E, h_scale_N] at h_amgm
  have h_N_nn : 0 ≤ ‖N‖ := norm_nonneg _
  have h_N_sq : ‖N‖^2 ≤ σ^2 := by nlinarith
  have h_α_sq_nn : 0 ≤ α^2 := sq_nonneg _
  nlinarith

/-- **Matrix stochastic drift (variance-style form with `α²` scaling).**
    Specializing `matrix_stochastic_drift_rs_general` to the standard
    R-S noise scaling `α²σ²`, valid for `α ∈ [1/2, 1]` where the
    leading coefficient `2(1-α)² ≤ (1-α)`:

        V_{k+1}  ≤  (1-α)·V_k  +  2α²·σ²      (α ∈ [1/2, 1])

    This matches the Robbins–Siegmund drift form precisely. The noise
    term has the α² scaling classical in stochastic approximation. -/
theorem matrix_stochastic_drift_rs_form_half_to_one
    (E N : Matrix n n ℝ) (α σ : ℝ)
    (hα_half : 1/2 ≤ α) (hα_le : α ≤ 1)
    (hσ_nn : 0 ≤ σ) (hN : ‖N‖ ≤ σ) :
    ‖(1 - α) • E + α • N‖^2 ≤ (1 - α) * ‖E‖^2 + 2 * α^2 * σ^2 := by
  have hα_nn : 0 ≤ α := by linarith
  have h_gen := matrix_stochastic_drift_rs_general E N α σ hα_nn hα_le hσ_nn hN
  -- 2(1-α)² ≤ (1-α) when (1-α) ≤ 1/2, i.e., α ≥ 1/2.
  have h_factor_le : 2 * (1 - α)^2 ≤ (1 - α) := by nlinarith
  have h_E_sq_nn : 0 ≤ ‖E‖^2 := sq_nonneg _
  have h_factor_mul : 2 * (1 - α)^2 * ‖E‖^2 ≤ (1 - α) * ‖E‖^2 := by
    have := mul_le_mul_of_nonneg_right h_factor_le h_E_sq_nn
    linarith
  linarith

end PsgdProofs
