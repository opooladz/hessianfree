/-
  # Whitening criterion — scalar cases + legacy theorems
  # ────────────────────────────────────────────────────
  #
  # The main matrix versions live in `WhiteningFramework.lean` and the
  # per-rule files. This file retains the scalar specializations (useful
  # as warm-up examples) and re-exports the Riccati biconditional under
  # its legacy name so existing blog links keep working.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Positivity

open Matrix Real

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Scalar whitening optimum (criterion form).** A positive scalar
    satisfying the scalar Criterion-3 first-order condition
    `σ − n/p² = 0` satisfies `IsScalarWhiteningOptimum`. -/
theorem scalar_first_order_imp_isScalarWhiteningOptimum
    (p sigma n_val : ℝ)
    (hp : 0 < p) (hsig : 0 < sigma) (hn : 0 < n_val)
    (h_stat : sigma - n_val / p ^ 2 = 0) :
    IsScalarWhiteningOptimum p sigma n_val := by
  unfold IsScalarWhiteningOptimum
  have hp2 : (0 : ℝ) < p ^ 2 := by positivity
  have : sigma = n_val / p ^ 2 := by linarith
  field_simp at this ⊢
  linarith [mul_comm (p ^ 2) sigma]

/-- **Legacy equation form** of the scalar whitening optimum. -/
theorem scalar_whitening_optimality (p sigma n_val : ℝ)
    (hp : 0 < p) (hsig : 0 < sigma) (hn : 0 < n_val)
    (h_stat : sigma - n_val / p ^ 2 = 0) :
    p ^ 2 = n_val / sigma :=
  scalar_first_order_imp_isScalarWhiteningOptimum p sigma n_val hp hsig hn h_stat

/-- **Scalar optimum via sqrt.** `(√(n/σ))² = n/σ`. -/
theorem scalar_whitening_sqrt (sigma n_val : ℝ)
    (hsig : 0 < sigma) (hn : 0 < n_val) :
    Real.sqrt (n_val / sigma) ^ 2 = n_val / sigma :=
  Real.sq_sqrt (div_nonneg (le_of_lt hn) (le_of_lt hsig))

/-- **Legacy alias.** The Riccati-form biconditional
    `Σ · P² = I ↔ P² = Σ⁻¹`. The strong version with criterion names is
    `sig_mul_sq_iff_inv_sqrt` in `WhiteningFramework.lean`. -/
theorem riccati_fixed_point_equiv (P Sig : Matrix n n ℝ) (hSig : IsUnit Sig.det) :
    Sig * (P * P) = 1 ↔ P * P = Sig⁻¹ :=
  sig_mul_sq_iff_inv_sqrt P Sig hSig
