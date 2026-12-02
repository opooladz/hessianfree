/-
  # Suffix whitening: the converse (uniqueness among SPD solutions)
  # ────────────────────────────────────────────────────────────────
  Audit 2026-12, post "Suffix Whitening Is Whitening Squared".  The post proves
  (Lean: `SuffixWhitening.suffix_whitening_verifies`) that `P = c (S S)⁻¹`
  satisfies the functional-whiteness fixed point `(S P S)² = c² I`, and cites
  uniqueness of the SPD square root for the converse.  Here the converse is
  proved directly, without square roots:

  * `posDef_sq_eq_scalar` : `M ≻ 0`, `M M = c² I`, `c > 0` ⇒ `M = c I`
    (because `(M − cI)(M + cI) = 0` and `M + cI ≻ 0` is invertible).
  * `suffix_whitening_unique` : for symmetric invertible `S`, SPD `P` with
    `(S P S)(S P S) = c² I` and `c > 0`, `P = c (S S)⁻¹`.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Data.Real.StarOrdered
import Mathlib.Tactic.Module

open Matrix

namespace PsgdProofs.SuffixWhiteningConverse

variable {d : Type*} [Fintype d] [DecidableEq d]

theorem posDef_sq_eq_scalar (M : Matrix d d ℝ) (hM : M.PosDef) (c : ℝ) (hc : 0 < c)
    (h : M * M = (c * c) • (1 : Matrix d d ℝ)) : M = c • (1 : Matrix d d ℝ) := by
  have hpd : (M + c • (1 : Matrix d d ℝ)).PosDef :=
    hM.add_posSemidef (PosSemidef.one.smul hc.le)
  have hu : IsUnit (M + c • (1 : Matrix d d ℝ)).det :=
    (Matrix.isUnit_iff_isUnit_det _).mp hpd.isUnit
  have hprod : (M - c • (1 : Matrix d d ℝ)) * (M + c • (1 : Matrix d d ℝ)) = 0 := by
    simp only [Matrix.sub_mul, Matrix.mul_add, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_one, Matrix.one_mul, h]
    module
  have : M - c • (1 : Matrix d d ℝ) = 0 := by
    have := congrArg (· * (M + c • (1 : Matrix d d ℝ))⁻¹) hprod
    simpa [Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hu] using this
  exact sub_eq_zero.mp this

theorem suffix_whitening_unique (S P : Matrix d d ℝ) (c : ℝ) (hc : 0 < c)
    (hS : IsUnit S.det) (hSs : Sᵀ = S) (hP : P.PosDef)
    (hfix : (S * P * S) * (S * P * S) = (c * c) • (1 : Matrix d d ℝ)) :
    P = c • (S * S)⁻¹ := by
  have hinj : Function.Injective S.mulVec :=
    Matrix.mulVec_injective_iff_isUnit.mpr ((Matrix.isUnit_iff_isUnit_det S).mpr hS)
  have hM : (S * P * S).PosDef := by
    have := hP.conjTranspose_mul_mul_same hinj
    rwa [conjTranspose_eq_transpose_of_trivial, hSs] at this
  have hMc := posDef_sq_eq_scalar _ hM c hc hfix
  have h1 : S⁻¹ * S = 1 := Matrix.nonsing_inv_mul S hS
  have h2 : S * S⁻¹ = 1 := Matrix.mul_nonsing_inv S hS
  calc P = S⁻¹ * (S * P * S) * S⁻¹ := by
        simp only [← Matrix.mul_assoc, h1, Matrix.one_mul]
        rw [Matrix.mul_assoc, h2, Matrix.mul_one]
    _ = c • (S * S)⁻¹ := by
        rw [hMc, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.mul_inv_rev]

end PsgdProofs.SuffixWhiteningConverse
