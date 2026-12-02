/-
  # Preconditioned SGD as coordinate change
  # ────────────────────────────────────────
  #
  # Criterion: `IsCoordinateChange Q` — the invertible matrix `Q`
  # intertwines preconditioned SGD (with `P = QᵀQ`) on `θ` with plain
  # SGD on `φ = Q⁻ᵀ θ` using gradient `Q g`.
  #
  # Theorem: every invertible `Q` satisfies `IsCoordinateChange`.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Every invertible `Q` satisfies `IsCoordinateChange`.**
    Concretely: applying `Q⁻ᵀ` to the preconditioned update
    `θ − η (QᵀQ) g` gives plain SGD `Q⁻ᵀ θ − η (Q g)` on the
    transformed coordinate. This is the proof of "preconditioning IS
    coordinate change." -/
theorem isUnit_imp_isCoordinateChange
    (Q : Matrix n n ℝ) (hQ : IsUnit Q.det) :
    IsCoordinateChange Q := by
  unfold IsCoordinateChange
  intro θ g η
  rw [mulVec_sub, mulVec_smul, mulVec_mulVec]
  congr 1
  -- (Qᵀ)⁻¹ * (Qᵀ * Q) = Q
  have hQt : IsUnit Qᵀ.det := by rwa [det_transpose]
  rw [← mul_assoc, nonsing_inv_mul _ hQt, one_mul]
