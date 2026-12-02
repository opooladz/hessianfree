/-
  # Matrix-exponential gauge correction: definition + orthogonality
  # ────────────────────────────────────────────────────────────────
  #
  # Theorem shape:
  #   `theorem expGauge_X : (skew-symmetry) → IsOrthogonal (expGauge R a)`
  #
  # This is the Procrustes micro-step gauge correction from Li (2024).
  # We wrap the matrix exponential as a rule and prove it satisfies the
  # orthogonality criterion whenever the generator is skew.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.Analysis.Normed.Algebra.MatrixExponential

open Matrix

/-- **Exponential-map gauge rule.** Given a skew-symmetric `R` and step
    size `a`, produce the orthogonal rotation `exp(a • R)`. Specialized
    to `Fin k` so the relevant Mathlib instances fire. -/
noncomputable def expGauge {k : ℕ} (R : Matrix (Fin k) (Fin k) ℝ) (a : ℝ) :
    Matrix (Fin k) (Fin k) ℝ :=
  NormedSpace.exp (a • R)

/-- **Exponential gauge satisfies the orthogonality criterion.**
    If `R` is skew-symmetric (`Rᵀ = −R`), then for every step `a` the
    rule `expGauge R a` produces an orthogonal matrix. -/
theorem expGauge_isOrthogonal {k : ℕ}
    (R : Matrix (Fin k) (Fin k) ℝ) (hR : Rᵀ = -R) (a : ℝ) :
    IsOrthogonal (expGauge R a) := by
  unfold IsOrthogonal expGauge
  rw [← exp_transpose]
  have hskew : (a • R)ᵀ = -(a • R) := by rw [transpose_smul, hR, smul_neg]
  rw [hskew]
  have hcomm : Commute (-(a • R)) (a • R) := Commute.neg_left (Commute.refl _)
  have h := exp_add_of_commute (-(a • R)) (a • R) hcomm
  rw [neg_add_cancel, NormedSpace.exp_zero] at h
  exact h.symm
