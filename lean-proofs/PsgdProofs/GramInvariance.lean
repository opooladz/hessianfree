/-
  # Gram invariance under orthogonal left-multiplication
  # ────────────────────────────────────────────────────
  #
  # Rule: `leftMul Ω : Q ↦ Ω Q`. Criterion:
  # `PreservesGramFactorization Ω` (defined in `WhiteningFramework`).
  #
  # Theorem: if `Ω` is orthogonal (`IsOrthogonal Ω`), then `leftMul Ω`
  # preserves the Gram factorization `P = QᵀQ` for every `Q`. This is
  # the general statement of the single-`Q` gauge identity
  # `(ΩQ)ᵀ(ΩQ) = QᵀQ`.
-/
import PsgdProofs.WhiteningFramework

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Orthogonal left-multiplication preserves Gram factorization
    (criterion form).** This is the general version of the single-Q
    identity: any `Ω` with `IsOrthogonal Ω` satisfies
    `PreservesGramFactorization`. -/
theorem isOrthogonal_imp_preservesGram (Ω : Matrix n n ℝ) (hΩ : IsOrthogonal Ω) :
    PreservesGramFactorization Ω := by
  unfold PreservesGramFactorization
  intro Q
  unfold IsOrthogonal at hΩ
  rw [transpose_mul, mul_assoc, ← mul_assoc Ωᵀ Ω Q, hΩ, one_mul]

/-- **Legacy single-Q form** (algebraic equality used in the blog).
    Direct consequence of `isOrthogonal_imp_preservesGram`. -/
theorem gram_orthogonal_invariant (Ω Q : Matrix n n ℝ)
    (hΩ : Ωᵀ * Ω = 1) :
    (Ω * Q)ᵀ * (Ω * Q) = Qᵀ * Q :=
  isOrthogonal_imp_preservesGram Ω hΩ Q
