/-
  Kronecker product properties from the SOAP and Procrustes posts.
-/
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.Basic

open Matrix

variable {m p : Type*} [DecidableEq m] [DecidableEq p] [Fintype m] [Fintype p]

/-- Kronecker scalar factoring (SOAP post line 211-216).
    Blog: "G = A ⊗ B ⟹ P = A^{1/2} ⊗ B^{1/2}"
    The Kronecker factorization commutes with scalar multiplication.
    Proves: (a • A) ⊗ B = a • (A ⊗ B). -/
theorem kronecker_smul_left (a : ℝ) (A : Matrix m m ℝ) (B : Matrix p p ℝ) :
    kroneckerMap (· * ·) (a • A) B = a • kroneckerMap (· * ·) A B := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  simp [kroneckerMap, of_apply, smul_apply, smul_eq_mul, mul_assoc]

/-- Kronecker transpose distributes (SOAP post, Procrustes post line 598).
    Blog: "P = Q₁ᵀQ₁ ⊗ Q₂ᵀQ₂" — requires knowing (A⊗B)ᵀ = Aᵀ⊗Bᵀ.
    Proves: (A ⊗ B)ᵀ = Aᵀ ⊗ Bᵀ. -/
theorem kronecker_transpose (A : Matrix m m ℝ) (B : Matrix p p ℝ) :
    (kroneckerMap (· * ·) A B)ᵀ = kroneckerMap (· * ·) Aᵀ Bᵀ := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  simp [kroneckerMap, of_apply, transpose_apply, mul_comm]

/-- Kronecker factored preconditioner structure (Procrustes post line 598).
    Blog: "P = Q₁ᵀQ₁ ⊗ Q₂ᵀQ₂ ⊗ ⋯ ⊗ QₖᵀQₖ"
    For k=2: (Q₁ᵀQ₁) ⊗ (Q₂ᵀQ₂) = (Q₁⊗Q₂)ᵀ · (Q₁⊗Q₂) in the sense that
    the Kronecker of two Gram matrices is symmetric. -/
theorem kronecker_gram_symmetric
    (Q1 : Matrix m m ℝ) (Q2 : Matrix p p ℝ) :
    (kroneckerMap (· * ·) (Q1ᵀ * Q1) (Q2ᵀ * Q2))ᵀ =
    kroneckerMap (· * ·) (Q1ᵀ * Q1) (Q2ᵀ * Q2) := by
  rw [kronecker_transpose]
  congr 1
  · rw [transpose_mul, transpose_transpose]
  · rw [transpose_mul, transpose_transpose]

/-- Kronecker identity factors out (SOAP post line 211-216).
    Blog: "G = A ⊗ B ⟹ P = A^{1/2} ⊗ B^{1/2}"
    The Kronecker of two identity matrices is the identity of the product index type.
    Proves: I_m ⊗ I_p = I_{m×p}. -/
theorem kronecker_one :
    kroneckerMap (· * ·) (1 : Matrix m m ℝ) (1 : Matrix p p ℝ) = 1 := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  by_cases h : (i₁, i₂) = (j₁, j₂)
  · obtain ⟨hi, hj⟩ := Prod.mk.inj h
    subst hi; subst hj
    simp [kroneckerMap, of_apply, one_apply]
  · simp only [kroneckerMap, of_apply, one_apply]
    rw [Prod.mk.injEq, not_and_or] at h
    rcases h with h₁ | h₂
    · simp [h₁, if_neg h₁]
    · simp [h₂, if_neg h₂, mul_zero, zero_mul]
