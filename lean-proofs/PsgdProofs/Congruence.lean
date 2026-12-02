/-
  C3 (Procrustes post): Congruence AQAᵀ preserves positive definiteness.
  C5 (ARO post): RDRᵀ ≻ 0 when D ≻ 0 and R orthogonal.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.Basic

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- C3: Congruence by an invertible matrix preserves positive definiteness.
    Uses Mathlib's PosDef.mul_mul_conjTranspose_same with vecMul injectivity. -/
theorem congruence_preserves_posDef (A Q : Matrix n n ℝ)
    (hQ : Q.PosDef) (hA : A.det ≠ 0) :
    (A * Q * Aᵀ).PosDef := by
  -- For real matrices, ᵀ = ᴴ (conjugate transpose = transpose)
  rw [show Aᵀ = Aᴴ from rfl]
  -- Use Mathlib's built-in: PosDef.mul_mul_conjTranspose_same
  -- It requires Function.Injective (vecMul · A)
  have hUnit : IsUnit A := by
    rwa [isUnit_iff_isUnit_det, isUnit_iff_ne_zero]
  exact PosDef.mul_mul_conjTranspose_same hQ (vecMul_injective_of_isUnit hUnit)

/-- C5: Conjugation by an orthogonal matrix preserves positive definiteness.
    Special case of C3. -/
theorem orthogonal_conjugation_preserves_posDef (R Q : Matrix n n ℝ)
    (hQ : Q.PosDef) (hR : Rᵀ * R = 1) :
    (R * Q * Rᵀ).PosDef := by
  have hdet : R.det ≠ 0 := by
    intro h
    have := congr_arg Matrix.det hR
    simp [Matrix.det_mul, Matrix.det_transpose, h] at this
  exact congruence_preserves_posDef R Q hQ hdet
