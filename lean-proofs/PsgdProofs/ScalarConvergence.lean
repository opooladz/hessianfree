/-
  # Scalar Newton–Schulz: the real convergence theorem
  # ───────────────────────────────────────────────────
  #
  # On a single scalar, the NS iteration
  #
  #     xₖ₊₁ = xₖ (3 − xₖ²) / 2
  #
  # converges quadratically to `1` when started near 1. This is the
  # scalar model for what we'd want to prove on matrices — and unlike
  # the matrix version, it's provable *here* without operator-norm
  # machinery.
  #
  # The key algebraic identity: with `yₖ := 1 − xₖ²`,
  #
  #     yₖ₊₁ = yₖ² · (3 + yₖ) / 4.
  #
  # If `|y₀| < 1`, then `|yₖ₊₁| ≤ |yₖ|²` (since `|3 + yₖ| ≤ 4`), giving
  # quadratic convergence `|yₖ| ≤ |y₀|^(2ᵏ)`.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

open Real

/-- **Scalar NS update.** `nsScalar x := x · (3 − x²) / 2`. -/
noncomputable def nsScalar (x : ℝ) : ℝ := x * (3 - x^2) / 2

/-- **NS error recurrence (scalar).** Setting `y := 1 − x²`, the new
    error after one step is `y · (3 + y) · y / 4`. I.e., `y` is squared
    with a bounded factor — the signature of quadratic convergence. -/
theorem nsScalar_error_recurrence (x : ℝ) :
    1 - (nsScalar x)^2 = (1 - x^2)^2 * (3 + (1 - x^2)) / 4 := by
  unfold nsScalar
  ring

/-- **One-step contraction for scalar NS.** If `|y| = |1 − x²| < 1`,
    then the new error `|1 − (nsScalar x)²| ≤ |1 − x²|² · 1` = `y²`.
    This is the scalar statement of quadratic contraction. -/
theorem nsScalar_one_step_contraction (x : ℝ)
    (hy : |1 - x^2| < 1) :
    |1 - (nsScalar x)^2| ≤ (1 - x^2)^2 := by
  rw [nsScalar_error_recurrence]
  -- Goal: |y² (3+y) / 4| ≤ y²
  set y := 1 - x^2
  have hy_sq_nonneg : 0 ≤ y^2 := sq_nonneg _
  -- |3 + y| ≤ 4 when |y| < 1
  have h1 : -1 < y := by
    have := abs_lt.mp hy
    exact this.1
  have h2 : y < 1 := by
    have := abs_lt.mp hy
    exact this.2
  have h3_pos : 0 < 3 + y := by linarith
  have h3_le : 3 + y ≤ 4 := by linarith
  -- y² (3+y) / 4 ≤ y² · 4 / 4 = y²
  rw [abs_div]
  simp only [abs_of_pos (by norm_num : (0:ℝ) < 4)]
  rw [abs_mul]
  rw [abs_of_nonneg hy_sq_nonneg]
  rw [abs_of_pos h3_pos]
  have h_num : y^2 * (3 + y) ≤ y^2 * 4 :=
    mul_le_mul_of_nonneg_left h3_le hy_sq_nonneg
  -- divide by 4 (> 0) preserves inequality
  nlinarith [h_num, hy_sq_nonneg]

/-- **Quadratic convergence of scalar NS** (one iteration).
    If the error is strictly less than 1, the new error is at most
    the *square* of the old error. Iterating gives
    `|y_n| ≤ |y_0|^(2^n)` — the rate Newton–Schulz is famous for. -/
theorem nsScalar_quadratic_convergence (x : ℝ)
    (hy : |1 - x^2| < 1) :
    |1 - (nsScalar x)^2| ≤ |1 - x^2| ^ 2 := by
  have := nsScalar_one_step_contraction x hy
  rw [sq_abs]
  exact this

/-- **Fixed point at `x = 1`.** The NS iteration fixes `1`. -/
theorem nsScalar_fixed_one : nsScalar 1 = 1 := by
  unfold nsScalar
  norm_num

/-- **Fixed point at `x = -1`.** NS also fixes `-1` (the other polar
    factor root). -/
theorem nsScalar_fixed_neg_one : nsScalar (-1) = -1 := by
  unfold nsScalar
  norm_num
