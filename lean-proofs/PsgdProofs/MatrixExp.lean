/-
  # Legacy file: matrix-exp and Cayley orthogonality
  # ────────────────────────────────────────────────
  #
  # The criterion-structured rules live in:
  #   * `ExpGaugeRule.lean`  — `expGauge_isOrthogonal`
  #   * `CayleyRule.lean`    — `cayley_isOrthogonal`
  #
  # This file retains the algebraic-equation aliases so blog footnotes
  # keep working.
-/
import PsgdProofs.ExpGaugeRule
import PsgdProofs.CayleyRule

open Matrix

/-- **Legacy alias.** `(exp(aR))ᵀ · exp(aR) = 1` when `R` is skew.
    Derived from [`expGauge_isOrthogonal`](./ExpGaugeRule.lean). -/
theorem exp_skew_orthogonal (k : ℕ) (R : Matrix (Fin k) (Fin k) ℝ)
    (hR : Rᵀ = -R) (a : ℝ) :
    (NormedSpace.exp (a • R))ᵀ * NormedSpace.exp (a • R) = 1 :=
  expGauge_isOrthogonal R hR a

/-- **Legacy alias.** `Cᵀ · C = 1` for the Cayley transform.
    Derived from [`cayley_isOrthogonal`](./CayleyRule.lean). -/
theorem cayley_skew_orthogonal {n : Type*} [DecidableEq n] [Fintype n]
    (A : Matrix n n ℝ) (hA : Aᵀ = -A)
    (hS_unit : IsUnit (1 - (2⁻¹ : ℝ) • A)) :
    let C := (1 - (2⁻¹ : ℝ) • A)⁻¹ * (1 + (2⁻¹ : ℝ) • A)
    Cᵀ * C = 1 :=
  cayley_isOrthogonal A hA hS_unit
