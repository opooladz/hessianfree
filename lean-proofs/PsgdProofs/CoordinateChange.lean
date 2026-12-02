/-
  # Coordinate-change + noise-linearity claims from the Procrustes post
  # ────────────────────────────────────────────────────────────────────
  #
  # Criterion-structured versions live in:
  #   * `CoordinateChangeRule.lean` — `isUnit_imp_isCoordinateChange`
  # This file re-exports under legacy names plus adds a `Gram PSD`
  # criterion via Mathlib's `PosSemidef`.
-/
import PsgdProofs.WhiteningFramework
import PsgdProofs.CoordinateChangeRule
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.StarOrdered

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Legacy single-point form.** Derived from the criterion-structured
    [`isUnit_imp_isCoordinateChange`](./CoordinateChangeRule.lean). -/
theorem preconditioned_sgd_is_coord_change
    (Q : Matrix n n ℝ) (θ g : n → ℝ) (η : ℝ) (hQ : IsUnit Q.det) :
    (Qᵀ)⁻¹ *ᵥ (θ - η • (Qᵀ * Q) *ᵥ g) =
    (Qᵀ)⁻¹ *ᵥ θ - η • (Q *ᵥ g) :=
  isUnit_imp_isCoordinateChange Q hQ θ g η

/-- Noise amplification linearity — `H⁻¹` is linear over vectors. This
    is a statement that `mulVec H⁻¹` is `AddHom`-like, but Mathlib
    already has `mulVec_add`; we keep the direct form for citation. -/
theorem noise_amplification_linearity
    (H : Matrix n n ℝ) (g ε : n → ℝ) :
    H⁻¹ *ᵥ (g + ε) = H⁻¹ *ᵥ g + H⁻¹ *ᵥ ε :=
  mulVec_add H⁻¹ g ε

/-- **Gram factorization is positive semidefinite** (Mathlib criterion
    `PosSemidef`). This is the reason writing `P = QᵀQ` automatically
    satisfies `P ≽ 0`. -/
theorem gram_factorization_posSemidef (Q : Matrix n n ℝ) :
    (Qᵀ * Q).PosSemidef := by
  change (Qᴴ * Q).PosSemidef
  rw [show Qᴴ * Q = Qᴴ * (1 : Matrix n n ℝ) * Q from by rw [mul_one]]
  exact (PosSemidef.one (n := n) (R := ℝ)).conjTranspose_mul_mul_same Q
