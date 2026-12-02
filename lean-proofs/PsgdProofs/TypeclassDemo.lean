/-
  # Demo: Lean auto-chains typeclass facts
  # ───────────────────────────────────────
  #
  # These examples show what you *get for free* now that criteria are
  # typeclasses. An agent writing `theorem ... : IsOrthogonalT _` no
  # longer has to produce a proof term — Lean finds one by instance
  # search.
-/
import PsgdProofs.TypeclassCriteria

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## Zero proofs: Lean finds these by instance resolution -/

/-- **Product of two orthogonals is orthogonal — no proof needed.** -/
example (A B : Matrix n n ℝ) [IsOrthogonalT A] [IsOrthogonalT B] :
    IsOrthogonalT (A * B) := inferInstance

/-- **Triple product is orthogonal — still no proof needed.** -/
example (A B C : Matrix n n ℝ)
    [IsOrthogonalT A] [IsOrthogonalT B] [IsOrthogonalT C] :
    IsOrthogonalT (A * B * C) := inferInstance

/-- **Orthogonal transposes — no proof needed.** -/
example (A : Matrix n n ℝ) [IsOrthogonalT A] :
    IsOrthogonalT Aᵀ := inferInstance

/-- **Skew-symmetric is closed under arbitrary R-linear combinations —
    no proof needed.** -/
example (A B : Matrix n n ℝ) (c d : ℝ)
    [IsSkewSymmetricT A] [IsSkewSymmetricT B] :
    IsSkewSymmetricT (c • A + d • B) := inferInstance

/-- **Symmetric is closed under R-linear combinations.** -/
example (A B : Matrix n n ℝ) (c d : ℝ)
    [IsSymmetricMatrixT A] [IsSymmetricMatrixT B] :
    IsSymmetricMatrixT (c • A - d • B) := inferInstance

/-- **Any orthogonal matrix preserves the Gram factorization — zero proof.**
    This is the auto-derivation path that used to require a manual
    `isOrthogonal_imp_preservesGramFactorization` invocation. -/
example (Ω : Matrix n n ℝ) [IsOrthogonalT Ω] :
    PreservesGramFactorizationT Ω := inferInstance

/-- **Product of orthogonals preserves Gram factorization.** Needs zero
    new theorems: the composition instance plus the OG→PG instance
    compose. -/
example (A B : Matrix n n ℝ) [IsOrthogonalT A] [IsOrthogonalT B] :
    PreservesGramFactorizationT (A * B) := inferInstance

/-- **Outer product `g gᵀ` is symmetric; so is `c • (g gᵀ) + d • (h hᵀ)`.**
    Fully automatic. -/
example (g h : n → ℝ) (c d : ℝ) :
    IsSymmetricMatrixT (c • vecMulVec g g + d • vecMulVec h h) :=
  inferInstance

/-- **Any orthogonal matrix is a unit** — no manual derivation. -/
example (Q : Matrix n n ℝ) [IsOrthogonalT Q] : IsUnit Q.det :=
  isUnit_det_of_isOrthogonalT Q

/-- **matrix exp of a sum of skews is orthogonal** — needs only the
    skew closure instance + the exp instance, chained. Specialize to
    `Fin k` so the normed-algebra instances fire. -/
example {k : ℕ}
    (R S : Matrix (Fin k) (Fin k) ℝ) [IsSkewSymmetricT R] [IsSkewSymmetricT S]
    (a b : ℝ) :
    IsOrthogonalT (NormedSpace.exp (a • R + b • S)) :=
  -- `a • R + b • S` is skew (via smul + add instances); `exp` of a
  -- skew is orthogonal. Both chained automatically.
  inferInstance

/-- **Pointwise-sum of two positive-diagonal functions is positive-diagonal.** -/
example (d₁ d₂ : n → ℝ) [IsDiagonalPositiveT d₁] [IsDiagonalPositiveT d₂] :
    IsDiagonalPositiveT (d₁ + d₂) := inferInstance

/-! ## Whitening-criterion chains -/

/-- **Symmetric `P` + whitening ⇒ empirical whitening.** Auto-chained. -/
example (P G : Matrix n n ℝ) (c : ℝ)
    [IsSymmetricMatrixT P] [IsWhiteningT P (G * Gᵀ) c] :
    IsEmpiricallyWhiteningT P G c := inferInstance

/-- **`(P G)(P G)ᵀ` is symmetric — auto-chained from `matrixOuter` instance.** -/
example (P G : Matrix n n ℝ) :
    IsSymmetricMatrixT ((P * G) * (P * G)ᵀ) := inferInstance

/-- **Any Gram matrix `QᵀQ` is symmetric — zero proof.** -/
example (Q : Matrix n n ℝ) : IsSymmetricMatrixT (Qᵀ * Q) := inferInstance

/-- **Conjugation `A S Aᵀ` of a symmetric `S` is symmetric — zero proof.** -/
example (A S : Matrix n n ℝ) [IsSymmetricMatrixT S] :
    IsSymmetricMatrixT (A * S * Aᵀ) := inferInstance

/-- **Conjugation of a Gram by anything is symmetric** (nested auto-chain). -/
example (A Q : Matrix n n ℝ) :
    IsSymmetricMatrixT (A * (Qᵀ * Q) * Aᵀ) := inferInstance

/-- **Full chain demo: orthogonal product preserves Gram** — calling
    out the typeclass composition that makes this happen:
    `IsOrthogonalT A + IsOrthogonalT B ⇒ IsOrthogonalT (A B) ⇒
     PreservesGramFactorizationT (A B)`. -/
example (A B : Matrix n n ℝ) [IsOrthogonalT A] [IsOrthogonalT B] :
    PreservesGramFactorizationT (A * B) := inferInstance

/-- **Cayley output is orthogonal — auto-chained via
    `isOrthogonalT_cayley`.** -/
example (A : Matrix n n ℝ)
    [IsSkewSymmetricT A] (hInv : IsUnit (1 - (2⁻¹ : ℝ) • A)) :
    IsOrthogonalT ((1 - (2⁻¹ : ℝ) • A)⁻¹ * (1 + (2⁻¹ : ℝ) • A)) :=
  isOrthogonalT_cayley A hInv

/-- **Cayley output preserves Gram factorization — full 2-step chain.** -/
example (A : Matrix n n ℝ)
    [IsSkewSymmetricT A] (hInv : IsUnit (1 - (2⁻¹ : ℝ) • A)) :
    PreservesGramFactorizationT ((1 - (2⁻¹ : ℝ) • A)⁻¹ * (1 + (2⁻¹ : ℝ) • A)) :=
  @preservesGramT_of_isOrthogonalT _ _ _ _ (isOrthogonalT_cayley A hInv)
