/-
  # Uniqueness + minimality theorems
  # ─────────────────────────────────
  #
  # Theorems strengthening the criterion framework from "this P is a
  # stationary point" to stronger characterizations.
-/
import PsgdProofs.WhiteningFramework
import PsgdProofs.SNRGainRule
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith

open Real

/-! ## Scalar whitening: uniqueness of the positive square root -/

/-- **The positive square root is unique.** If two positive reals both
    satisfy `p² = n/σ`, they are equal. -/
theorem scalar_whitening_uniqueness (p₁ p₂ sigma n_val : ℝ)
    (hp₁ : 0 < p₁) (hp₂ : 0 < p₂)
    (h₁ : p₁ ^ 2 = n_val / sigma) (h₂ : p₂ ^ 2 = n_val / sigma) :
    p₁ = p₂ := by
  have hsq : p₁ ^ 2 = p₂ ^ 2 := by rw [h₁, h₂]
  nlinarith [sq_nonneg (p₁ - p₂), sq_nonneg (p₁ + p₂)]

/-- **Rephrased: two elements satisfying `IsScalarWhiteningOptimum` are
    equal** (criterion-structured uniqueness). -/
theorem isScalarWhiteningOptimum_unique
    (p₁ p₂ sigma n_val : ℝ)
    (hp₁ : 0 < p₁) (hp₂ : 0 < p₂)
    (h₁ : IsScalarWhiteningOptimum p₁ sigma n_val)
    (h₂ : IsScalarWhiteningOptimum p₂ sigma n_val) :
    p₁ = p₂ :=
  scalar_whitening_uniqueness p₁ p₂ sigma n_val hp₁ hp₂ h₁ h₂

/-! ## Scalar whitening: objective has a global lower bound -/

/-- **AM-GM lower bound on the Criterion-3 objective.** For positive
    `p, σ, n`, the objective `f(p) = p σ + n/p` satisfies
    `f(p) ≥ 2 √(n σ)`. Proof is 2-term AM-GM: `(√a - √b)² ≥ 0`.

    This upgrades the Criterion-3 fixed point from "stationary" to
    "global minimum" by showing every admissible `p` is bounded below
    by the value at the optimum. -/
theorem scalar_whitening_objective_lower_bound
    (p sigma n_val : ℝ)
    (hp : 0 < p) (hsig : 0 < sigma) (hn : 0 < n_val) :
    2 * Real.sqrt (n_val * sigma) ≤ p * sigma + n_val / p := by
  have ha : 0 < p * sigma := mul_pos hp hsig
  have hb : 0 < n_val / p := div_pos hn hp
  have ha' : 0 ≤ p * sigma := le_of_lt ha
  have hb' : 0 ≤ n_val / p := le_of_lt hb
  -- (√a − √b)² ≥ 0 ⇒ a + b ≥ 2√a·√b = 2√(ab)
  have hab : p * sigma * (n_val / p) = n_val * sigma := by
    field_simp
  have h_sqrt_ab : Real.sqrt (n_val * sigma) =
                   Real.sqrt (p * sigma) * Real.sqrt (n_val / p) := by
    rw [← hab]; exact Real.sqrt_mul ha' _
  rw [h_sqrt_ab]
  have h_sq_a : Real.sqrt (p * sigma) ^ 2 = p * sigma := Real.sq_sqrt ha'
  have h_sq_b : Real.sqrt (n_val / p) ^ 2 = n_val / p := Real.sq_sqrt hb'
  nlinarith [sq_nonneg (Real.sqrt (p * sigma) - Real.sqrt (n_val / p))]

/-! ## SNR gain uniqueness -/

/-- **The SNR gain is uniquely determined by `(s, n)`.** Two values `ρ₁, ρ₂`
    both satisfying `IsSNRGain` with the same `(s, n)` are equal. -/
theorem isSNRGain_unique (s noise ρ₁ ρ₂ : ℝ)
    (h₁ : IsSNRGain ρ₁ s noise) (h₂ : IsSNRGain ρ₂ s noise) :
    ρ₁ = ρ₂ := by
  unfold IsSNRGain at h₁ h₂
  rw [h₁, h₂]
