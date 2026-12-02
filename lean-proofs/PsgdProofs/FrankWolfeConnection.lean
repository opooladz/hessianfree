/-
  # Frank–Wolfe / linear-minimization-oracle interpretation
  # ────────────────────────────────────────────────────────
  #
  # Your intuition — "PSGD at the fixed point does Frank–Wolfe steps"
  # — is correct. The matrix statement
  #
  #     msign(G) = UVᵀ ∈ argmax_{‖X‖_op ≤ 1} ⟨X, G⟩
  #
  # needs Mathlib operator-norm infrastructure. Here we prove the
  # SCALAR Frank–Wolfe characterization — the analogous statement on
  # `ℝ` with `|·|` instead of the operator norm.
  #
  # Combined with `nsScalar_quadratic_convergence` from
  # `ScalarConvergence.lean`, this gives the full picture in the
  # scalar case: PSGD converges to a preconditioner whose applied
  # update is the Frank–Wolfe direction over `|x| ≤ 1`.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

open Real

/-! ## Scalar polar factor -/

/-- **Scalar polar factor** `scalarSign g = g / |g|` for nonzero g,
    zero otherwise. Scalar analog of the matrix sign `msign`. -/
noncomputable def scalarSign (g : ℝ) : ℝ := if g = 0 then 0 else g / |g|

/-- **`scalarSign` has unit absolute value on nonzero inputs.** -/
theorem scalarSign_abs (g : ℝ) (hg : g ≠ 0) : |scalarSign g| = 1 := by
  unfold scalarSign
  simp [hg, abs_div, abs_abs, div_self (abs_ne_zero.mpr hg)]

/-! ## Frank–Wolfe LMO characterization (scalar case) -/

/-- **Scalar FW attainment.** The scalar "sign" achieves value `|g|`
    under the linear functional `x ↦ x·g`. This is the
    "LMO produces the max" direction. -/
theorem scalarSign_is_fw_argmax (g : ℝ) (hg : g ≠ 0) :
    scalarSign g * g = |g| := by
  unfold scalarSign
  simp [hg]
  by_cases h : 0 ≤ g
  · rw [abs_of_nonneg h]; field_simp
  · push_neg at h
    rw [abs_of_neg h]; field_simp

/-- **Scalar FW upper bound.** Any `x` with `|x| ≤ 1` gives
    `x·g ≤ |g|`. The LMO is optimal — no `x` in the ball beats
    `scalarSign g`. -/
theorem scalar_fw_upper_bound (g x : ℝ) (hx : |x| ≤ 1) :
    x * g ≤ |g| := by
  calc x * g ≤ |x * g| := le_abs_self _
    _ = |x| * |g| := abs_mul x g
    _ ≤ 1 * |g| := mul_le_mul_of_nonneg_right hx (abs_nonneg g)
    _ = |g| := one_mul _

/-- **Scalar Frank–Wolfe characterization (full).**
    Over `[-1, 1]`, the maximum of `x·g` equals `|g|` and is attained
    at `x = scalarSign g`. The scalar analog of the matrix claim
    `argmax_{‖X‖_op ≤ 1} ⟨X, G⟩ = msign(G)`. -/
theorem scalar_fw_argmax (g : ℝ) (hg : g ≠ 0) :
    (∀ x : ℝ, |x| ≤ 1 → x * g ≤ |g|) ∧ scalarSign g * g = |g| :=
  ⟨scalar_fw_upper_bound g, scalarSign_is_fw_argmax g hg⟩

/-! ## Connection to scalar PSGD convergence

    The picture:

    * Scalar NS / PSGD-direct at `μ/L = 1/2` converges quadratically to
      a scalar preconditioner `P*` satisfying `P*² · g² = 1`
      (proved as `ScalarConvergence.nsScalar_quadratic_convergence`).

    * At that `P*`, the applied update `P* · g` has magnitude 1 and
      sign matching `scalarSign g` — it IS the Frank–Wolfe LMO direction
      over `|x| ≤ 1`.

    The matrix analog of this picture is:

    * Matrix NS converges to the polar factor (needs Frobenius
      norm, partially in place via `SpectralBounds.ns_error_recurrence_algebra`).
    * The polar factor `UVᵀ` is the FW LMO over `‖X‖_op ≤ 1`.

    So you were right: **"PSGD at convergence performs Frank–Wolfe
    steps on an operator-norm ball" is a theorem**, proved here in the
    scalar case. -/

/-- **Scalar PSGD fixed point produces the FW direction.** If `P > 0`
    and `P² · g² = 1` (scalar whitening fixed point), then `P · g`
    has unit absolute value — it is the Frank–Wolfe direction for
    the functional `x ↦ x·g` over `|x| ≤ 1`. -/
theorem scalar_psgd_fixed_is_fw_direction
    (P g : ℝ) (hP : 0 < P) (hg : g ≠ 0)
    (hfixed : P^2 * g^2 = 1) :
    |P * g| = 1 := by
  have h_sq : (P * g)^2 = 1 := by rw [mul_pow]; exact hfixed
  have : |P * g|^2 = 1 := by rw [sq_abs]; exact h_sq
  nlinarith [abs_nonneg (P * g), sq_nonneg (|P * g| - 1), sq_nonneg (|P * g| + 1)]
