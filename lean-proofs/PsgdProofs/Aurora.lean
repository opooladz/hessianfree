/-
  # Aurora: the frozen two-sided PSGD representation
  # ───────────────────────────────────────────────────────
  For a frozen positive diagonal left factor D and symmetric positive-definite
  right factor H, the action D A H is a positive-definite Kronecker action on
  vec(A).  This is the precise algebraic content of the post's frozen
  PSGD-form claim.

  The file deliberately does not define the rectangular polar map, prove that
  H is produced by a finite polar approximation, differentiate the leverage
  objective, or prove convergence of either Aurora recurrence.
-/
import PsgdProofs.KroneckerPD
import Mathlib.LinearAlgebra.Matrix.Vec

open Matrix

variable {m n : Type*}
  [Fintype m] [Fintype n]

/-- **Frozen Aurora is a Kronecker action.** If the right factor `H` is
    symmetric, column-major vectorization gives
    `vec(D A H) = (H ⊗ D) vec(A)`. -/
theorem aurora_frozen_vec_action
    (D : Matrix m m ℝ) (A : Matrix m n ℝ) (H : Matrix n n ℝ)
    (hH : Hᵀ = H) :
    kroneckerMap (· * ·) H D *ᵥ A.vec = (D * A * H).vec := by
  calc
    kroneckerMap (· * ·) H D *ᵥ A.vec = (D * A * Hᵀ).vec :=
      Matrix.kronecker_mulVec_vec D A H
    _ = (D * A * H).vec := by rw [hH]

/-- **The frozen Kronecker operator is positive definite.** Positive-definite
    left and right factors imply `H ⊗ D ≻ 0`; together with
    `aurora_frozen_vec_action`, this is the exact PSGD-form certificate for
    the frozen two-sided action. -/
theorem aurora_frozen_preconditioner_posDef
    [DecidableEq m] [DecidableEq n]
    {D : Matrix m m ℝ} {H : Matrix n n ℝ}
    (hD : D.PosDef) (hH : H.PosDef) :
    (kroneckerMap (· * ·) H D).PosDef :=
  kronecker_posDef hH hD
