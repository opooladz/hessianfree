/-
  # Streaming SVD post claims
  # ─────────────────────────
  #
  # The strong version — "inverse-sqrt of Gram gives orthogonal columns,
  # which is the matrix-sign claim up to the SVD existence" — lives in
  # `WhiteningFramework.inverse_sqrt_gram_gives_orthogonal_columns`.
  # This file contains the supporting algebra that the blog uses in the
  # derivation (transpose identities, invertible-map injectivity, etc.).
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Transpose algebra under `IsSymmetricMatrix P`.** `(P Mᵀ)ᵀ = M P`. -/
theorem symmetric_whitened_transpose (P M : Matrix n n ℝ)
    (hPsym : IsSymmetricMatrix P) :
    (P * Mᵀ)ᵀ = M * P := by
  unfold IsSymmetricMatrix at hPsym
  rw [transpose_mul, transpose_transpose, hPsym]

/-- **Legacy alias** for `symmetric_whitened_transpose`. -/
theorem whitened_transpose_direction (P M : Matrix n n ℝ) (hPsym : Pᵀ = P) :
    (P * Mᵀ)ᵀ = M * P :=
  symmetric_whitened_transpose P M hPsym

/-- Invertible matrix multiplication is injective: `S V = 0 → V = 0`
    when `S` is invertible. -/
theorem invertible_mul_injective (S V : Matrix n n ℝ) (hS : IsUnit S.det) :
    S * V = 0 → V = 0 := by
  intro h
  calc V = S⁻¹ * (S * V) := by rw [← mul_assoc, nonsing_inv_mul _ hS, one_mul]
    _ = 0 := by rw [h, mul_zero]

/-- **Symmetric Gram factoring (criterion form).** `(A B)ᵀ (A B) = Bᵀ A² B`
    when `A` satisfies `IsSymmetricMatrix`. -/
theorem symmetric_gram_factored_criterion (A B : Matrix n n ℝ)
    (hA : IsSymmetricMatrix A) :
    (A * B)ᵀ * (A * B) = Bᵀ * A * A * B := by
  unfold IsSymmetricMatrix at hA
  rw [transpose_mul, hA, ← mul_assoc (Bᵀ * A)]

/-- **Legacy alias** for `symmetric_gram_factored_criterion`. -/
theorem symmetric_gram_factored (A B : Matrix n n ℝ) (hA : Aᵀ = A) :
    (A * B)ᵀ * (A * B) = Bᵀ * A * A * B :=
  symmetric_gram_factored_criterion A B hA

/-- Non-degeneracy of the QR input in streaming SVD: `MᵀM · V ≠ 0`
    whenever `V ≠ 0` and `MᵀM` is invertible. -/
theorem power_iteration_nondegenerate (M V : Matrix n n ℝ)
    (hM : IsUnit (Mᵀ * M).det) :
    V ≠ 0 → (Mᵀ * M) * V ≠ 0 := by
  intro hV h
  exact hV (invertible_mul_injective (Mᵀ * M) V hM h)

/-- **Part-3 reassociation.** Applying the inverse triangular factor after
    forming the Gram action is algebraically identical to applying it inside
    the two tall-matrix products.  This is exact algebra only; it makes no
    floating-point stability claim. -/
theorem streaming_reordered_power_step {m : Type*} [Fintype m]
    (M : Matrix n m ℝ) (V Rinv : Matrix m m ℝ) :
    Mᵀ * (M * (V * Rinv)) = ((Mᵀ * M) * V) * Rinv := by
  calc
    Mᵀ * (M * (V * Rinv)) = (Mᵀ * M) * (V * Rinv) := by
      rw [← Matrix.mul_assoc]
    _ = ((Mᵀ * M) * V) * Rinv := by
      rw [← Matrix.mul_assoc]

/-- **Streamed output is a right action.** If column normalization is written
    as right multiplication by `Dinv`, then `(M V Dinv) Vᵀ` is exactly
    `M (V Dinv Vᵀ)`.  Positivity of the diagonal normalization is a separate
    hypothesis in the positive-definiteness theorem below. -/
theorem streaming_output_right_action {m : Type*} [Fintype m]
    (M : Matrix n m ℝ) (V Dinv : Matrix m m ℝ) :
    (M * V * Dinv) * Vᵀ = M * (V * Dinv * Vᵀ) := by
  simp only [Matrix.mul_assoc]

/-- The streamed right-action factor `V Dinv Vᵀ` is symmetric whenever its
    diagonal normalization factor is symmetric. -/
theorem streaming_right_preconditioner_symmetric {m : Type*} [Fintype m]
    (V Dinv : Matrix m m ℝ) (hD : IsSymmetricMatrix Dinv) :
    IsSymmetricMatrix (V * Dinv * Vᵀ) := by
  unfold IsSymmetricMatrix at hD ⊢
  simp only [transpose_mul, transpose_transpose, hD, Matrix.mul_assoc]

/-- The streamed right-action factor is positive definite when `Dinv` is
    positive definite and the cached frame `V` is invertible. -/
theorem streaming_right_preconditioner_posDef {m : Type*} [DecidableEq m]
    [Fintype m] (V Dinv : Matrix m m ℝ) (hD : Dinv.PosDef)
    (hV : IsUnit V.det) :
    (V * Dinv * Vᵀ).PosDef := by
  rw [show Vᵀ = Vᴴ from rfl]
  exact PosDef.mul_mul_conjTranspose_same hD
    (vecMul_injective_of_isUnit ((Matrix.isUnit_iff_isUnit_det V).mpr hV))
