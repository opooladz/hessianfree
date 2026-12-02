/-
  # The KLT objective is whitening reweighted
  # ──────────────────────────────────────────────────────────────────────
  Algebra behind the post "The KLT Objective Is Whitening Reweighted"
  (O. Pooladzandi, technical report "Kronecker KLT-QUAD Preconditioning", August
  2026; Pooladzandi & Li 2024, Appendix H.3).

  In the eigenbasis of a symmetric positive-definite QUAD factor `Q`, the
  exact gradient of the PCA/KLT objective `tr(Q⁴Σ) − 4 log det Q` in the
  QUAD chart is the criterion-3 residual `R = Q²ΣQ² − I` with each entry
  coupling eigenvalues `q_a, q_b` multiplied by

      a(r) = (r² + 2r + 2 + 2/r + 1/r²) / 8,   r = q_a / q_b.

  1. `amplification_sub_one`: `a(r) − 1 = (r − 1)² (r² + 4r + 1) / (8 r²)`.
  2. `amplification_ge_one`: `a(r) ≥ 1` for every `r > 0`.
  3. `amplification_eq_one_iff`: `a(r) = 1` exactly when `r = 1`.
  4. `amplification_symm`: `a(r) = a(1/r)`.

  So the KLT gradient leaves pure scale corrections (`r = 1`) unchanged and
  strictly magnifies every rotational residual that couples differently
  scaled eigendirections; the two criteria share their stationary points.
  Nothing here formalises the matrix identity `E = A_Q(R)` itself, the
  Kronecker factorisation, or any convergence statement.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

namespace PsgdProofs.KltAmplification

/-- The amplification coefficient of the report's equation (2). -/
noncomputable def amplification (r : ℝ) : ℝ := (r ^ 2 + 2 * r + 2 + 2 / r + 1 / r ^ 2) / 8

theorem amplification_sub_one (r : ℝ) (hr : 0 < r) :
    amplification r - 1 = (r - 1) ^ 2 * (r ^ 2 + 4 * r + 1) / (8 * r ^ 2) := by
  unfold amplification
  have hr0 : r ≠ 0 := ne_of_gt hr
  field_simp
  ring

/-- `a(r) ≥ 1` for every positive scale ratio. -/
theorem amplification_ge_one (r : ℝ) (hr : 0 < r) : 1 ≤ amplification r := by
  have h := amplification_sub_one r hr
  have hnum : 0 ≤ (r - 1) ^ 2 * (r ^ 2 + 4 * r + 1) := by positivity
  have hden : 0 < 8 * r ^ 2 := by positivity
  have : 0 ≤ amplification r - 1 := by rw [h]; exact div_nonneg hnum (le_of_lt hden)
  linarith

/-- Equality holds exactly for equal scales: pure scale corrections are unchanged. -/
theorem amplification_eq_one_iff (r : ℝ) (hr : 0 < r) : amplification r = 1 ↔ r = 1 := by
  have h := amplification_sub_one r hr
  constructor
  · intro h1
    have h0 : (r - 1) ^ 2 * (r ^ 2 + 4 * r + 1) / (8 * r ^ 2) = 0 := by rw [← h, h1]; ring
    have hden : (8 * r ^ 2) ≠ 0 := by positivity
    have hq : (r - 1) ^ 2 * (r ^ 2 + 4 * r + 1) = 0 := by
      rcases div_eq_zero_iff.mp h0 with h' | h'
      · exact h'
      · exact absurd h' hden
    have hpos : r ^ 2 + 4 * r + 1 ≠ 0 := by positivity
    have hsq : (r - 1) ^ 2 = 0 := by
      rcases mul_eq_zero.mp hq with h' | h'
      · exact h'
      · exact absurd h' hpos
    have : r - 1 = 0 := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hsq
    linarith
  · intro h1
    subst h1
    unfold amplification
    norm_num

/-- The coefficient is symmetric under `r ↦ 1/r`. -/
theorem amplification_symm (r : ℝ) (hr : 0 < r) : amplification r = amplification (1 / r) := by
  unfold amplification
  have hr0 : r ≠ 0 := ne_of_gt hr
  field_simp
  ring

end PsgdProofs.KltAmplification
