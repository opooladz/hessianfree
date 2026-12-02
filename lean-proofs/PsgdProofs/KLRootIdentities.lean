/-
  # KL-Shampoo's target is PSGD's mode whitening; the root tracker is QEQ
  # ──────────────────────────────────────────────────────────────────────
  Algebra behind the post "KL-Shampoo's Target Is PSGD's Mode Whitening,
  and the Inverse-Root Tracker Is QEQ" (O. Pooladzandi, audit, corrected edition
  2026-08-26; Lin et al. 2025/2026; Pooladzandi & Li 2024, Appendix H.3).

  1. `logdet_gram`: `log det(Qᵀ Q) = 2 log |det Q|`.  This is the step that
     turns the Gaussian-KL objective `½ tr(P² C) − log det P` in `P = QᵀQ`
     into Appendix H.3's `‖QᵀQ g‖² − 4 log |det Q|` (up to a scalar).
  2. `airm_gradient_identity`: for invertible `P`, with the Euclidean
     gradient `∇ = ½(PC + CP) − P⁻¹` written without the ½ as
     `PC + CP − (P⁻¹ + P⁻¹)`, the affine-invariant (AIRM) gradient `P ∇ P`
     is `(PCP − I) P + P (PCP − I)`: the whitening residual `R = PCP − I`
     that PSGD's inverse-free geometries move along.

  Nothing here formalises KL-Shampoo's coupled equations, the QEQ or
  QUAD4P update rules, or any convergence statement; those are checked
  numerically against psgd.py in verify_kl_root_identities.py.
-/
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open Matrix

namespace PsgdProofs.KLRootIdentities

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- `log det(Qᵀ Q) = 2 log |det Q|` for every square real matrix `Q`. -/
theorem logdet_gram (Q : Matrix n n ℝ) :
    Real.log (Qᵀ * Q).det = 2 * Real.log |Q.det| := by
  rw [Matrix.det_mul, Matrix.det_transpose, Real.log_abs, ← sq, Real.log_pow]
  norm_num

/-- **The AIRM gradient of the Gaussian-KL objective is the whitening residual.**
    With `∇ = P C + C P − (P⁻¹ + P⁻¹)` (twice the Euclidean gradient) and
    `R = P C P − 1`, `P ∇ P = R P + P R`. -/
theorem airm_gradient_identity (P C : Matrix n n ℝ) (hP : IsUnit P.det) :
    P * (P * C + C * P - (P⁻¹ + P⁻¹)) * P = (P * C * P - 1) * P + P * (P * C * P - 1) := by
  have h1 : P * P⁻¹ = 1 := Matrix.mul_nonsing_inv P hP
  calc P * (P * C + C * P - (P⁻¹ + P⁻¹)) * P
      = P * (P * C) * P + P * (C * P) * P - (P * P⁻¹ * P + P * P⁻¹ * P) := by
        simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_sub, Matrix.sub_mul]
    _ = P * (P * C) * P + P * (C * P) * P - (P + P) := by rw [h1, Matrix.one_mul]
    _ = (P * C * P - 1) * P + P * (P * C * P - 1) := by
        simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
        abel

end PsgdProofs.KLRootIdentities
