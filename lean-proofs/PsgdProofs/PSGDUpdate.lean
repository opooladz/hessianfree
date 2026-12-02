/-
  # PSGD update algebra (Procrustes post)
  # ─────────────────────────────────────
  #
  # This file contains algebraic building blocks used by the QEQ and NS
  # rule files. Where possible we lift to criterion-structured forms
  # (`IsSymmetricMatrix`, etc.).
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.Trace

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **QEQ update factored as left multiplication.** -/
theorem qeq_update_is_left_mul (Q E : Matrix n n ℝ) (c lam : ℝ) :
    Q - c • ((E - lam • (1 : Matrix n n ℝ)) * Q) =
    ((1 : Matrix n n ℝ) - c • (E - lam • 1)) * Q := by
  simp only [sub_mul, smul_mul_assoc, one_mul]

/-- **Outer product is symmetric (criterion form).** For any vector
    `g`, the rank-one `g · gᵀ` satisfies `IsSymmetricMatrix`. -/
theorem outerProduct_isSymmetricMatrix (g : n → ℝ) :
    IsSymmetricMatrix (vecMulVec g g) := by
  unfold IsSymmetricMatrix
  ext i j; simp [vecMulVec_apply, transpose_apply, mul_comm]

/-- **Legacy alias.** -/
theorem outer_product_symmetric (g : n → ℝ) :
    (vecMulVec g g)ᵀ = vecMulVec g g :=
  outerProduct_isSymmetricMatrix g

/-- **Quadratic form as trace.** `gᵀ P g = tr(P · g gᵀ)`.  This is the
    identity that bridges Li's vector criterion `E[gᵀPg + vᵀP⁻¹v]` and
    the matrix criterion `E[tr(PΣ)] + tr(P⁻¹)` with `Σ = E[ggᵀ]`. -/
theorem quadratic_form_as_trace (P : Matrix n n ℝ) (g : n → ℝ) :
    dotProduct g (P *ᵥ g) = trace (P * vecMulVec g g) := by
  simp only [trace, diag, mul_apply, vecMulVec_apply, dotProduct, mulVec]
  congr 1; ext i
  simp only [Finset.mul_sum]; congr 1; ext j; ring

/-- **Trace × identity.** `tr(P⁻¹ · I) = tr(P⁻¹)`. Used when integrating
    out `v ~ N(0, I)` and replacing `vᵀ P⁻¹ v` with `tr(P⁻¹ E[vvᵀ])`
    = `tr(P⁻¹)`. -/
theorem trace_inverse_identity (P : Matrix n n ℝ) :
    trace (P⁻¹ * (1 : Matrix n n ℝ)) = trace P⁻¹ := by
  rw [mul_one]
