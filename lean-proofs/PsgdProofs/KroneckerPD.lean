/-
  # Kronecker preserves positive definiteness
  # ──────────────────────────────────────────
  #
  # Theorems (via Mathlib's `PosSemidef.kronecker` / `PosDef.kronecker`):
  #
  #   A PD ∧ B PD  ⇒  A ⊗ B PD
  #   A PSD ∧ B PSD ⇒ A ⊗ B PSD
  #
  # Immediate application: the Kronecker-factored preconditioner
  # `P = (Q₁ᵀQ₁) ⊗ (Q₂ᵀQ₂)` is positive semi-definite. -/
import PsgdProofs.WhiteningFramework
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.RCLike.Basic

open Matrix

variable {m p : Type*} [DecidableEq m] [DecidableEq p] [Fintype m] [Fintype p]

/-- **Kronecker product of PosDef matrices is PosDef.**
    Mathlib `PosDef.kronecker`, re-exported under our convention. -/
theorem kronecker_posDef
    {A : Matrix m m ℝ} {B : Matrix p p ℝ}
    (hA : A.PosDef) (hB : B.PosDef) :
    (kroneckerMap (· * ·) A B).PosDef :=
  hA.kronecker hB

/-- **Kronecker product of PosSemidef matrices is PosSemidef.** -/
theorem kronecker_posSemidef
    {A : Matrix m m ℝ} {B : Matrix p p ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) :
    (kroneckerMap (· * ·) A B).PosSemidef :=
  hA.kronecker hB

/-- **Kronecker-factored preconditioner is PSD.**
    For any `Q₁, Q₂`, the Kronecker Gram `(Q₁ᵀQ₁) ⊗ (Q₂ᵀQ₂)` is
    positive semi-definite. Follows from Gram PSD + Kronecker PSD. -/
theorem kronecker_gram_posSemidef
    (Q1 : Matrix m m ℝ) (Q2 : Matrix p p ℝ) :
    (kroneckerMap (· * ·) (Q1ᵀ * Q1) (Q2ᵀ * Q2)).PosSemidef := by
  apply kronecker_posSemidef
  · change (Q1ᴴ * Q1).PosSemidef
    rw [show Q1ᴴ * Q1 = Q1ᴴ * 1 * Q1 from by rw [mul_one]]
    exact (PosSemidef.one (n := m) (R := ℝ)).conjTranspose_mul_mul_same Q1
  · change (Q2ᴴ * Q2).PosSemidef
    rw [show Q2ᴴ * Q2 = Q2ᴴ * 1 * Q2 from by rw [mul_one]]
    exact (PosSemidef.one (n := p) (R := ℝ)).conjTranspose_mul_mul_same Q2

/-- **Kronecker-factored preconditioner is PD when each factor is
    invertible.** -/
theorem kronecker_gram_posDef
    (Q1 : Matrix m m ℝ) (Q2 : Matrix p p ℝ)
    (hQ1 : IsUnit Q1.det) (hQ2 : IsUnit Q2.det) :
    (kroneckerMap (· * ·) (Q1ᵀ * Q1) (Q2ᵀ * Q2)).PosDef := by
  apply kronecker_posDef
  · -- Q1ᵀQ1 is PD when Q1 invertible
    have hUnit : IsUnit Q1 := (Matrix.isUnit_iff_isUnit_det Q1).mpr hQ1
    change (Q1ᴴ * Q1).PosDef
    rw [show Q1ᴴ * Q1 = Q1ᴴ * 1 * Q1 from by rw [mul_one]]
    exact PosDef.conjTranspose_mul_mul_same (PosDef.one (n := m) (R := ℝ))
      (mulVec_injective_of_isUnit hUnit)
  · have hUnit : IsUnit Q2 := (Matrix.isUnit_iff_isUnit_det Q2).mpr hQ2
    change (Q2ᴴ * Q2).PosDef
    rw [show Q2ᴴ * Q2 = Q2ᴴ * 1 * Q2 from by rw [mul_one]]
    exact PosDef.conjTranspose_mul_mul_same (PosDef.one (n := p) (R := ℝ))
      (mulVec_injective_of_isUnit hUnit)
