/-
  # Typeclass versions of the core criteria
  # ────────────────────────────────────────
  #
  # The plain `def Is… : Prop` versions in `WhiteningFramework` are
  # still used throughout the codebase. This file adds parallel
  # *typeclass* versions so that Lean's instance resolution can chain
  # facts automatically:
  #
  #     theorem : IsOrthogonalT (M * Q)
  #     — no proof needed if we have
  #     `[IsOrthogonalT M]` and `[IsOrthogonalT Q]` in scope.
  #
  # Convention: the typeclass versions carry a `T` suffix and wrap the
  # plain-Prop version as their only field. This way an `instance :
  # IsOrthogonalT Q` is definitionally the same as a proof of
  # `IsOrthogonal Q`, and we can freely convert.
-/
import PsgdProofs.WhiteningFramework
import PsgdProofs.CayleyRule
import Mathlib.Analysis.Normed.Algebra.MatrixExponential

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## Typeclass-form criteria -/

/-- **Typeclass form of `IsOrthogonal`.** `Qᵀ Q = I`. -/
class IsOrthogonalT (Q : Matrix n n ℝ) : Prop where
  proof : Qᵀ * Q = 1

/-- **Typeclass form of `IsSymmetricMatrix`.** `Aᵀ = A`. -/
class IsSymmetricMatrixT (A : Matrix n n ℝ) : Prop where
  proof : Aᵀ = A

/-- **Typeclass form of `IsSkewSymmetric`.** `Aᵀ = -A`. -/
class IsSkewSymmetricT (A : Matrix n n ℝ) : Prop where
  proof : Aᵀ = -A

/-- **Typeclass form of `IsDiagonalPositive`.** `∀ i, 0 < d i`. -/
class IsDiagonalPositiveT (d : n → ℝ) : Prop where
  proof : ∀ i, 0 < d i

/-- **Typeclass form of `PreservesGramFactorization`.** -/
class PreservesGramFactorizationT (Ω : Matrix n n ℝ) : Prop where
  proof : ∀ Q : Matrix n n ℝ, (Ω * Q)ᵀ * (Ω * Q) = Qᵀ * Q

/-! ## Def ↔ class conversions -/

/-- `IsOrthogonal ↔ IsOrthogonalT`. -/
theorem isOrthogonal_iff_T (Q : Matrix n n ℝ) :
    IsOrthogonal Q ↔ IsOrthogonalT Q :=
  ⟨IsOrthogonalT.mk, fun h => h.proof⟩

/-- `IsSymmetricMatrix ↔ IsSymmetricMatrixT`. -/
theorem isSymmetricMatrix_iff_T (A : Matrix n n ℝ) :
    IsSymmetricMatrix A ↔ IsSymmetricMatrixT A :=
  ⟨IsSymmetricMatrixT.mk, fun h => h.proof⟩

/-- `IsSkewSymmetric ↔ IsSkewSymmetricT`. -/
theorem isSkewSymmetric_iff_T (A : Matrix n n ℝ) :
    IsSkewSymmetric A ↔ IsSkewSymmetricT A :=
  ⟨IsSkewSymmetricT.mk, fun h => h.proof⟩

/-- `IsDiagonalPositive ↔ IsDiagonalPositiveT`. -/
theorem isDiagonalPositive_iff_T (d : n → ℝ) :
    IsDiagonalPositive d ↔ IsDiagonalPositiveT d :=
  ⟨IsDiagonalPositiveT.mk, fun h => h.proof⟩

/-- `PreservesGramFactorization ↔ PreservesGramFactorizationT`. -/
theorem preservesGram_iff_T (Ω : Matrix n n ℝ) :
    PreservesGramFactorization Ω ↔ PreservesGramFactorizationT Ω :=
  ⟨PreservesGramFactorizationT.mk, fun h => h.proof⟩

/-! ## Base instances -/

/-- `I` is orthogonal. -/
instance isOrthogonalT_one : IsOrthogonalT (1 : Matrix n n ℝ) where
  proof := by simp

/-- `I` is symmetric. -/
instance isSymmetricMatrixT_one : IsSymmetricMatrixT (1 : Matrix n n ℝ) where
  proof := by simp

/-- `0` is skew-symmetric. -/
instance isSkewSymmetricT_zero : IsSkewSymmetricT (0 : Matrix n n ℝ) where
  proof := by simp

/-! ## Composition instances — the whole point of the typeclass layer -/

/-- **Orthogonal × Orthogonal = Orthogonal.**
    If `A` and `B` are both orthogonal, so is their product. Automatic
    with Lean's instance resolution. -/
instance isOrthogonalT_mul (A B : Matrix n n ℝ)
    [hA : IsOrthogonalT A] [hB : IsOrthogonalT B] :
    IsOrthogonalT (A * B) where
  proof := by
    rw [transpose_mul, mul_assoc]
    rw [← mul_assoc Aᵀ A B, hA.proof, one_mul, hB.proof]

/-- **Orthogonal transpose is orthogonal.** If `A` is orthogonal, so
    is `Aᵀ`. -/
instance isOrthogonalT_transpose (A : Matrix n n ℝ) [hA : IsOrthogonalT A] :
    IsOrthogonalT Aᵀ where
  proof := by
    -- We have `Aᵀ * A = I`. Need `Aᵀᵀ * Aᵀ = 1`, i.e., `A * Aᵀ = 1`.
    -- For finite square matrices, from Aᵀ*A=1 we get A*Aᵀ=1 via
    -- Dedekind-finiteness.
    rw [transpose_transpose]
    exact mul_eq_one_comm.mp hA.proof

/-- **Skew-symmetric is closed under negation.** -/
instance isSkewSymmetricT_neg (A : Matrix n n ℝ) [hA : IsSkewSymmetricT A] :
    IsSkewSymmetricT (-A) where
  proof := by rw [transpose_neg, hA.proof, neg_neg]

/-- **Skew-symmetric is closed under scalar multiplication.** -/
instance isSkewSymmetricT_smul (c : ℝ) (A : Matrix n n ℝ)
    [hA : IsSkewSymmetricT A] :
    IsSkewSymmetricT (c • A) where
  proof := by rw [transpose_smul, hA.proof, smul_neg]

/-- **Skew-symmetric is closed under addition.** -/
instance isSkewSymmetricT_add (A B : Matrix n n ℝ)
    [hA : IsSkewSymmetricT A] [hB : IsSkewSymmetricT B] :
    IsSkewSymmetricT (A + B) where
  proof := by rw [transpose_add, hA.proof, hB.proof, neg_add]

/-- **Skew-symmetric is closed under subtraction.** -/
instance isSkewSymmetricT_sub (A B : Matrix n n ℝ)
    [hA : IsSkewSymmetricT A] [hB : IsSkewSymmetricT B] :
    IsSkewSymmetricT (A - B) where
  proof := by
    rw [transpose_sub, hA.proof, hB.proof]
    -- Goal: -A - -B = -(A - B)
    abel

/-- **Symmetric is closed under negation, scalar-multiplication, add, sub.** -/
instance isSymmetricMatrixT_neg (A : Matrix n n ℝ) [hA : IsSymmetricMatrixT A] :
    IsSymmetricMatrixT (-A) where
  proof := by rw [transpose_neg, hA.proof]

instance isSymmetricMatrixT_smul (c : ℝ) (A : Matrix n n ℝ)
    [hA : IsSymmetricMatrixT A] :
    IsSymmetricMatrixT (c • A) where
  proof := by rw [transpose_smul, hA.proof]

instance isSymmetricMatrixT_add (A B : Matrix n n ℝ)
    [hA : IsSymmetricMatrixT A] [hB : IsSymmetricMatrixT B] :
    IsSymmetricMatrixT (A + B) where
  proof := by rw [transpose_add, hA.proof, hB.proof]

instance isSymmetricMatrixT_sub (A B : Matrix n n ℝ)
    [hA : IsSymmetricMatrixT A] [hB : IsSymmetricMatrixT B] :
    IsSymmetricMatrixT (A - B) where
  proof := by rw [transpose_sub, hA.proof, hB.proof]

/-- **Outer product `g · gᵀ` is symmetric** (typeclass instance). -/
instance isSymmetricMatrixT_vecMulVec (g : n → ℝ) :
    IsSymmetricMatrixT (vecMulVec g g) where
  proof := by
    ext i j
    simp [vecMulVec_apply, transpose_apply, mul_comm]

/-- **Orthogonal ⇒ PreservesGramFactorization** (typeclass instance).
    This is the class-level version of the same implication in
    `GaugeCorrection.lean`; having it as an `instance` means that
    anywhere we have `[IsOrthogonalT Ω]` in scope, Lean will auto-derive
    `PreservesGramFactorizationT Ω` on demand. -/
instance preservesGramT_of_isOrthogonalT (Ω : Matrix n n ℝ)
    [hΩ : IsOrthogonalT Ω] :
    PreservesGramFactorizationT Ω where
  proof := by
    intro Q
    rw [transpose_mul, mul_assoc, ← mul_assoc Ωᵀ Ω Q, hΩ.proof, one_mul]

/-- **Identity preserves Gram factorization.** -/
instance preservesGramT_one : PreservesGramFactorizationT (1 : Matrix n n ℝ) :=
  preservesGramT_of_isOrthogonalT 1

/-! ## Skew → exp is orthogonal, Cayley is orthogonal (instances) -/

/-- **Matrix exp of any skew is orthogonal** (typeclass instance).
    Generalizes `expGauge_isOrthogonal` — fires for `exp(X)` whenever
    `X` has an `IsSkewSymmetricT` instance, including nontrivial linear
    combinations like `a • R + b • S` which are auto-derived as skew. -/
instance isOrthogonalT_exp_of_skew {k : ℕ}
    (X : Matrix (Fin k) (Fin k) ℝ) [hX : IsSkewSymmetricT X] :
    IsOrthogonalT (NormedSpace.exp X) where
  proof := by
    rw [← exp_transpose, hX.proof]
    have hcomm : Commute (-X) X := Commute.neg_left (Commute.refl _)
    have h := exp_add_of_commute (-X) X hcomm
    rw [neg_add_cancel, NormedSpace.exp_zero] at h
    exact h.symm

/-! ## More composition instances: sums/differences preserving positivity -/

/-- **Pointwise-positive functions are closed under pointwise addition.** -/
instance isDiagonalPositiveT_add (d₁ d₂ : n → ℝ)
    [hd₁ : IsDiagonalPositiveT d₁] [hd₂ : IsDiagonalPositiveT d₂] :
    IsDiagonalPositiveT (d₁ + d₂) where
  proof i := by
    have : (d₁ + d₂) i = d₁ i + d₂ i := rfl
    rw [this]
    exact add_pos (hd₁.proof i) (hd₂.proof i)

/-- **A positive real scalar times a positive-diagonal vector remains
    positive-diagonal.** -/
instance isDiagonalPositiveT_smul_pos (c : ℝ) (hc : 0 < c) (d : n → ℝ)
    [hd : IsDiagonalPositiveT d] :
    IsDiagonalPositiveT (c • d) where
  proof i := by
    have : (c • d) i = c * d i := rfl
    rw [this]
    exact mul_pos hc (hd.proof i)

/-! ## Bridges between criterion classes -/

/-- **Symmetric + orthogonal ⇒ involution.** If `Q` is both symmetric
    and orthogonal, then `Q² = I`. Not a typeclass instance (would
    create a cycle), but a plain lemma derivable from the two classes. -/
theorem involution_of_symmetric_orthogonal (Q : Matrix n n ℝ)
    [hsym : IsSymmetricMatrixT Q] [hort : IsOrthogonalT Q] :
    Q * Q = 1 := by
  have h := hort.proof
  rw [hsym.proof] at h
  exact h

/-- **Any orthogonal matrix is invertible** (criterion → `IsUnit.det`
    bridge). -/
theorem isUnit_det_of_isOrthogonalT (Q : Matrix n n ℝ) [hQ : IsOrthogonalT Q] :
    IsUnit Q.det := by
  have : IsUnit (Qᵀ * Q).det := by rw [hQ.proof]; simp
  rw [det_mul, det_transpose] at this
  exact isUnit_of_mul_isUnit_left this

/-! ## Additional criteria in typeclass form -/

/-- **Typeclass form of `IsWhitening`.** `P Σ P = c • I`. Indexed by
    `c` (and `Sig`) so that different scales live as different
    typeclass facts without conflicting. -/
class IsWhiteningT (P Sig : Matrix n n ℝ) (c : ℝ) : Prop where
  proof : P * Sig * P = c • (1 : Matrix n n ℝ)

/-- **Typeclass form of `IsEmpiricallyWhitening`.** -/
class IsEmpiricallyWhiteningT (P G : Matrix n n ℝ) (c : ℝ) : Prop where
  proof : (P * G) * (P * G)ᵀ = c • (1 : Matrix n n ℝ)

/-- **Typeclass form of `IsInverseSquareRoot`.** -/
class IsInverseSquareRootT (P Sig : Matrix n n ℝ) : Prop where
  proof : P * P = Sig⁻¹

/-- `IsWhitening ↔ IsWhiteningT`. -/
theorem isWhitening_iff_T (P Sig : Matrix n n ℝ) (c : ℝ) :
    IsWhitening P Sig c ↔ IsWhiteningT P Sig c :=
  ⟨IsWhiteningT.mk, fun h => h.proof⟩

/-- `IsEmpiricallyWhitening ↔ IsEmpiricallyWhiteningT`. -/
theorem isEmpiricallyWhitening_iff_T (P G : Matrix n n ℝ) (c : ℝ) :
    IsEmpiricallyWhitening P G c ↔ IsEmpiricallyWhiteningT P G c :=
  ⟨IsEmpiricallyWhiteningT.mk, fun h => h.proof⟩

/-- `IsInverseSquareRoot ↔ IsInverseSquareRootT`. -/
theorem isInverseSquareRoot_iff_T (P Sig : Matrix n n ℝ) :
    IsInverseSquareRoot P Sig ↔ IsInverseSquareRootT P Sig :=
  ⟨IsInverseSquareRootT.mk, fun h => h.proof⟩

/-! ## Bridges: whitening criterion chains -/

/-- **Symmetric + whitening ⇒ empirically whitening** (typeclass form
    of `isWhitening_imp_isEmpiricallyWhitening`). With `P` symmetric
    and `P · GGᵀ · P = cI` recorded as instances, Lean auto-derives
    `IsEmpiricallyWhiteningT P G c`. -/
instance isEmpiricallyWhiteningT_of_whitening
    (P G : Matrix n n ℝ) (c : ℝ)
    [hPsym : IsSymmetricMatrixT P]
    [hW : IsWhiteningT P (G * Gᵀ) c] :
    IsEmpiricallyWhiteningT P G c where
  proof := by
    have hWp := hW.proof
    rw [transpose_mul, hPsym.proof]
    rw [mul_assoc P G (Gᵀ * P), ← mul_assoc G Gᵀ P, ← mul_assoc P (G * Gᵀ) P]
    exact hWp

/-! ## Instance that fires exactly when we *produce* an orthogonal rule
    output. This lets `inferInstance` handle multi-step goals that
    pass through a rule application. -/

/-- **`I` is trivially its own inverse-square-root (when `I` is
    invertible, which it always is).** -/
instance isInverseSquareRootT_one_one :
    IsInverseSquareRootT (1 : Matrix n n ℝ) 1 where
  proof := by simp

/-! ## More composition instances: symmetric × symmetric, Gram matrices -/

/-- **The Gram matrix `QᵀQ` is symmetric.** Adding this as an instance
    lets Lean automatically discharge `IsSymmetricMatrixT (QᵀQ)` for
    any `Q` — essential for the whitening-chain auto-derivation. -/
instance isSymmetricMatrixT_gram (Q : Matrix n n ℝ) :
    IsSymmetricMatrixT (Qᵀ * Q) where
  proof := by rw [transpose_mul, transpose_transpose]

/-- **The outer product `G Gᵀ` is symmetric.** Matrix version of the
    vector outer product instance `isSymmetricMatrixT_vecMulVec`. -/
instance isSymmetricMatrixT_matrixOuter (G : Matrix n n ℝ) :
    IsSymmetricMatrixT (G * Gᵀ) where
  proof := by rw [transpose_mul, transpose_transpose]

/-- **Conjugation of a symmetric matrix by anything is symmetric.**
    `(A S Aᵀ)ᵀ = A Sᵀ Aᵀ = A S Aᵀ` when `S` is symmetric. -/
instance isSymmetricMatrixT_conj (A S : Matrix n n ℝ)
    [hS : IsSymmetricMatrixT S] :
    IsSymmetricMatrixT (A * S * Aᵀ) where
  proof := by
    rw [transpose_mul, transpose_mul, transpose_transpose, hS.proof, mul_assoc]

/-- **If `Sig P P = I` (Riccati form), then `P = P` and we have
    `IsInverseSquareRootT P Sig`.** This is the typeclass bridge
    between the Riccati condition and the inverse-square-root criterion
    for *invertible* Sig. -/
theorem isInverseSquareRootT_of_riccati
    (P Sig : Matrix n n ℝ) (hSig : IsUnit Sig.det)
    (h : Sig * (P * P) = 1) :
    IsInverseSquareRootT P Sig :=
  IsInverseSquareRootT.mk ((sig_mul_sq_iff_inv_sqrt P Sig hSig).mp h)

/-! ## Rule-output typeclass instances
    When a rule's output satisfies a criterion, we register that as an
    instance so downstream code can use `inferInstance` through rule
    applications. -/

/-- **Cayley retraction output is orthogonal** (typeclass instance
    using only typeclass hypotheses). Replaces the Prop-form
    `cayley_isOrthogonal` with an auto-derivable fact. -/
instance isOrthogonalT_cayley (A : Matrix n n ℝ)
    [hA : IsSkewSymmetricT A] (hInv : IsUnit (1 - (2⁻¹ : ℝ) • A)) :
    IsOrthogonalT ((1 - (2⁻¹ : ℝ) • A)⁻¹ * (1 + (2⁻¹ : ℝ) • A)) where
  proof := by
    -- Delegate to the existing criterion-structured theorem
    have : IsOrthogonal ((1 - (2⁻¹ : ℝ) • A)⁻¹ * (1 + (2⁻¹ : ℝ) • A)) := by
      exact cayley_isOrthogonal A hA.proof hInv
    exact this

/-- **Bridge: `PreservesGramFactorizationT Ω ⇒ (ΩQ)ᵀ(ΩQ) = QᵀQ`.**
    Field accessor for convenience. -/
theorem preservesGramT_apply (Ω Q : Matrix n n ℝ)
    [hΩ : PreservesGramFactorizationT Ω] :
    (Ω * Q)ᵀ * (Ω * Q) = Qᵀ * Q := hΩ.proof Q
