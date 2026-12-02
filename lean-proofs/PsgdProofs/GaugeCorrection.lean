/-
  # Gauge corrections preserve the Gram factorization
  # ──────────────────────────────────────────────────
  #
  # A "gauge correction" is a left-multiplication `Q ← Ω Q` that must
  # leave the preconditioner `P = QᵀQ` invariant. The criterion is
  # `PreservesGramFactorization Ω`. This file proves:
  #
  #   IsOrthogonal Ω → PreservesGramFactorization Ω
  #
  # and then specializes: Cayley, expGauge, and any orthogonal Ω
  # produced by the Procrustes micro-step all satisfy this criterion.
-/
import PsgdProofs.WhiteningFramework
import PsgdProofs.CayleyRule
import PsgdProofs.ExpGaugeRule

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Orthogonal ⇒ preserves Gram factorization.** Any orthogonal `Ω`
    satisfies `PreservesGramFactorization`: left-multiplying `Q` by `Ω`
    leaves `P = QᵀQ` unchanged. -/
theorem isOrthogonal_imp_preservesGramFactorization (Ω : Matrix n n ℝ)
    (hΩ : IsOrthogonal Ω) :
    PreservesGramFactorization Ω := by
  unfold IsOrthogonal at hΩ
  unfold PreservesGramFactorization
  intro Q
  rw [transpose_mul, mul_assoc, ← mul_assoc Ωᵀ Ω Q, hΩ, one_mul]

/-- **Cayley retraction preserves Gram factorization.** Combining
    `cayley_isOrthogonal` with the general theorem above: for skew `A`
    with invertible `I − ½A`, the Cayley gauge preserves `QᵀQ`. -/
theorem cayley_preservesGramFactorization (A : Matrix n n ℝ)
    (hA : Aᵀ = -A)
    (hInv : IsUnit (1 - (2⁻¹ : ℝ) • A)) :
    PreservesGramFactorization (cayley A) :=
  isOrthogonal_imp_preservesGramFactorization _ (cayley_isOrthogonal A hA hInv)

/-- **Matrix-exp gauge preserves Gram factorization.** For skew `R` and
    any step `a`, `expGauge R a` is an orthogonal Ω that preserves
    `QᵀQ`. -/
theorem expGauge_preservesGramFactorization {k : ℕ}
    (R : Matrix (Fin k) (Fin k) ℝ) (hR : Rᵀ = -R) (a : ℝ) :
    PreservesGramFactorization (expGauge R a) :=
  isOrthogonal_imp_preservesGramFactorization _ (expGauge_isOrthogonal R hR a)
