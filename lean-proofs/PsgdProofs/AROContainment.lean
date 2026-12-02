/-
  # ARO containment: R·D·Rᵀ ≻ 0 + legacy aliases
  # ──────────────────────────────────────────────
  #
  # The criterion-structured per-direction positivity lives in
  # `AROBaseRule.lean` (`signScaling_isDiagonalPositive`,
  # `adamScaling_isDiagonalPositive`). This file keeps the scalar
  # legacy aliases and the `R·D·Rᵀ ≻ 0` lemma (uses Mathlib `PosDef`).
-/
import PsgdProofs.WhiteningFramework
import PsgdProofs.AROBaseRule
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Positivity

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **ARO preconditioner SPD** (criterion-structured).
    Blog: "P_t^ARO = R_t D_t R_tᵀ ≻ 0".
    Hypothesis uses `IsOrthogonal` (our framework) and `PosDef` (Mathlib).
    Conclusion is `PosDef`. -/
theorem aro_preconditioner_posDef (R D : Matrix n n ℝ)
    (hR : IsOrthogonal R) (hD : D.PosDef) :
    (R * D * Rᵀ).PosDef := by
  unfold IsOrthogonal at hR
  have hR_det : R.det ≠ 0 := by
    intro h; have := congr_arg det hR; simp [det_mul, det_transpose, h] at this
  rw [show Rᵀ = Rᴴ from rfl]
  exact PosDef.mul_mul_conjTranspose_same hD
    (vecMul_injective_of_isUnit (by rwa [isUnit_iff_isUnit_det, isUnit_iff_ne_zero]))

/-- **Legacy scalar positivity aliases.** The full diagonal-as-function
    versions live in `AROBaseRule.lean`. -/
theorem sign_rule_positive_scaling (x ε : ℝ) (hε : 0 < ε) :
    0 < 1 / (|x| + ε) :=
  div_pos one_pos (add_pos_of_nonneg_of_pos (abs_nonneg x) hε)

theorem adam_rule_positive_scaling (v ε : ℝ) (hv : 0 ≤ v) (hε : 0 < ε) :
    0 < 1 / Real.sqrt (v + ε) :=
  div_pos one_pos (Real.sqrt_pos_of_pos (by linarith))
