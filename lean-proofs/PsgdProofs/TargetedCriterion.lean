/-
  # Targeted PSGD: the criterion's second slot
  # ──────────────────────────────────────────────────────────────────────
  Algebra behind the post "Subspace-Targeted PSGD Is Whitening With a
  Second Slot" (O. Pooladzandi, research note, August 2026).

  Li's whitening criterion `tr(P Σ) + tr(P⁻¹)` has a second slot: the
  identity inside `tr(P⁻¹ · I)` is the covariance of the probe.  Filling it
  with a target covariance `A` gives the *targeted* criterion
  `C_A(P; Σ) = tr(P Σ) + tr(P⁻¹ A)`.

  1. `targeted_criterion_reduces`: with `A = S S` and `P = S P̃ S` for an
     invertible `S` (the report's `S = A^{1/2}`), the targeted criterion of
     `P` on `Σ` is the plain whitening criterion of `P̃` on the transformed
     covariance `S Σ S`.  Targeted PSGD is ordinary PSGD on the transformed
     signal `S g`, mapped back through `S`.
  2. `targeted_criterion_add_target`: the criterion is affine in the target.
  3. `post_projection_indefinite` / `sandwich_psd`: the report's 2 × 2
     counterexample.  Post-projecting an SPD preconditioner gives `Π M`,
     whose quadratic form is `−4/5` at `(1, −2)`, so a nominal descent step
     can ascend; the sandwich `Π M Π` is positive semidefinite.

  Nothing here formalises the closed-form minimizer `Σ⁻¹ # A` (a matrix
  geometric mean), the hard `ε → 0` limit, or any online fitting flow.
-/
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Data.Real.Basic

open Matrix

namespace PsgdProofs.TargetedCriterion

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The targeted whitening criterion `C_A(P; Σ) = tr(P Σ) + tr(P⁻¹ A)`.  With `A = 1`
    it is Li's point-mass / whitening criterion `tr(P Σ) + tr(P⁻¹)`. -/
noncomputable def targetedCriterion (P Sg A : Matrix n n ℝ) : ℝ :=
  trace (P * Sg) + trace (P⁻¹ * A)

/-- **Reduction to ordinary whitening** (the report's Theorem 5.1).  With `A = S * S`
    and `P = S * P̃ * S` for an invertible `S`, the targeted criterion of `P` on the
    signal covariance `Σ` equals the plain whitening criterion of `P̃` on `S Σ S`. -/
theorem targeted_criterion_reduces (S Pt Sg : Matrix n n ℝ) (hS : IsUnit S.det) :
    targetedCriterion (S * Pt * S) Sg (S * S) = targetedCriterion Pt (S * Sg * S) 1 := by
  unfold targetedCriterion
  have h1 : trace (S * Pt * S * Sg) = trace (Pt * (S * Sg * S)) := by
    calc trace (S * Pt * S * Sg)
        = trace (S * (Pt * S * Sg)) := by simp only [Matrix.mul_assoc]
      _ = trace (Pt * S * Sg * S) := by rw [Matrix.trace_mul_comm]
      _ = trace (Pt * (S * Sg * S)) := by simp only [Matrix.mul_assoc]
  have h2 : trace ((S * Pt * S)⁻¹ * (S * S)) = trace (Pt⁻¹ * 1) := by
    calc trace ((S * Pt * S)⁻¹ * (S * S))
        = trace (S⁻¹ * (Pt⁻¹ * (S⁻¹ * S) * S)) := by
          rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev]; simp only [Matrix.mul_assoc]
      _ = trace (S⁻¹ * (Pt⁻¹ * S)) := by rw [Matrix.nonsing_inv_mul S hS, Matrix.mul_one]
      _ = trace (Pt⁻¹ * S * S⁻¹) := by rw [Matrix.trace_mul_comm]
      _ = trace (Pt⁻¹ * 1) := by rw [Matrix.mul_assoc, Matrix.mul_nonsing_inv S hS]
  rw [h1, h2]

/-- The criterion is affine in the target: adding `B` to `A` adds `tr(P⁻¹ B)`. -/
theorem targeted_criterion_add_target (P Sg A B : Matrix n n ℝ) :
    targetedCriterion P Sg (A + B) = targetedCriterion P Sg A + trace (P⁻¹ * B) := by
  unfold targetedCriterion
  rw [Matrix.mul_add, Matrix.trace_add]
  ring

/-- The report's 2 × 2 counterexample, post-projected: `Π M` with
    `M = [[1, 9/10], [9/10, 1]]` (SPD) and `Π = diag(1, 0)`. -/
def postProjected : Matrix (Fin 2) (Fin 2) ℚ := !![1, 9/10; 0, 0]

/-- **Post-projection can ascend.**  The quadratic form of `Π M` (equivalently of its
    symmetric part) is `−4/5` at `g = (1, −2)`, so `−Π M g` is an ascent direction for a
    loss whose gradient is `g`. -/
theorem post_projection_indefinite :
    (![1, -2] : Fin 2 → ℚ) ⬝ᵥ (postProjected *ᵥ ![1, -2]) = -4 / 5 := by
  simp [postProjected, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  norm_num

/-- The sandwich `Π M Π = diag(1, 0)` is positive semidefinite: its quadratic form is
    the square `x₀²`. -/
theorem sandwich_psd (x : Fin 2 → ℚ) :
    0 ≤ x ⬝ᵥ ((!![1, 0; 0, 0] : Matrix (Fin 2) (Fin 2) ℚ) *ᵥ x) := by
  simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  nlinarith [mul_self_nonneg (x 0), mul_self_nonneg (x 1)]

end PsgdProofs.TargetedCriterion
