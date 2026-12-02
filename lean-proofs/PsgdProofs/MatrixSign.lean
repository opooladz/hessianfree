/-
  # Legacy file: whitening + inverse-sqrt algebraic aliases
  # ────────────────────────────────────────────────────────
  #
  # The criterion-structured versions live in:
  #   * `WhiteningFramework.lean` — `isWhitening_imp_isEmpiricallyWhitening`,
  #                                 `sig_mul_sq_iff_inv_sqrt`.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.Basic

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Legacy alias for `isWhitening_imp_isEmpiricallyWhitening`.** -/
theorem symmetric_whitening (P G : Matrix n n ℝ) (c : ℝ) (hPsym : Pᵀ = P)
    (h : P * (G * Gᵀ) * P = c • (1 : Matrix n n ℝ)) :
    (P * G) * (P * G)ᵀ = c • (1 : Matrix n n ℝ) :=
  isWhitening_imp_isEmpiricallyWhitening P G c hPsym h

/-- **Legacy alias for `sig_mul_sq_iff_inv_sqrt` (mpr direction).**
    `P² = Σ⁻¹ ⇒ Σ · P² = I`. -/
theorem inverse_sqrt_identity (P Sig : Matrix n n ℝ) (hSig : IsUnit Sig.det)
    (h_sq : P * P = Sig⁻¹) :
    Sig * (P * P) = 1 :=
  (sig_mul_sq_iff_inv_sqrt P Sig hSig).mpr h_sq
