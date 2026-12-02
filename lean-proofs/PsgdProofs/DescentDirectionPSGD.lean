/-
  # Every strict descent direction is a PSGD step
  # ──────────────────────────────────────────────
  Audit 2026-12.  The posts "ARO is PSGD", "Generalized PSGD", "PRISM is PSGD"
  and "KL-Shampoo's target ..." use the pointwise fact that a direction `d`
  with `⟨d, g⟩ > 0` can be written `d = P g` for some SPD `P` (so any update
  rule producing such a `d` has a pointwise PSGD representation).  Earlier Lean
  coverage was only positivity of diagonal scalings.

  * `exists_posDef_mulVec_eq` : `⟨d, g⟩ > 0` ⇒ `∃ P ≻ 0, P g = d`, with the explicit
    witness `P = c I + s⁻¹ v vᵀ`, `c = ⟨d,g⟩ / (2‖g‖²)`, `v = d − c g`,
    `s = ⟨v, g⟩ = ⟨d,g⟩/2`.
  * `posDef_mulVec_inner_pos` : the converse, `P ≻ 0`, `g ≠ 0` ⇒ `⟨P g, g⟩ > 0`.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.StarOrdered

open Matrix

namespace PsgdProofs.DescentDirectionPSGD

variable {n : Type*} [Fintype n] [DecidableEq n]

theorem exists_posDef_mulVec_eq (g d : n → ℝ) (h : 0 < d ⬝ᵥ g) :
    ∃ P : Matrix n n ℝ, P.PosDef ∧ P *ᵥ g = d := by
  have hg : g ≠ 0 := by rintro rfl; simp at h
  have hgg : 0 < g ⬝ᵥ g := by
    have := (PosDef.one (n := n) (R := ℝ)).dotProduct_mulVec_pos hg
    simpa using this
  set c : ℝ := (d ⬝ᵥ g) / (2 * (g ⬝ᵥ g)) with hc
  have hcpos : 0 < c := div_pos h (by linarith)
  set v : n → ℝ := d - c • g with hv
  have hvg : v ⬝ᵥ g = (d ⬝ᵥ g) / 2 := by
    rw [hv, sub_dotProduct, smul_dotProduct, smul_eq_mul, hc]
    field_simp
    ring
  have hs : 0 < v ⬝ᵥ g := by rw [hvg]; linarith
  refine ⟨c • 1 + (v ⬝ᵥ g)⁻¹ • vecMulVec v v, ?_, ?_⟩
  · refine (PosDef.one.smul hcpos).add_posSemidef ?_
    exact (posSemidef_vecMulVec_self_star v).smul (inv_nonneg.mpr hs.le)
  · rw [add_mulVec, smul_mulVec, one_mulVec, smul_mulVec, vecMulVec_mulVec]
    ext i
    have hvi : v i = d i - c * g i := by simp [hv]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop,
      MulOpposite.unop_op]
    rw [hvi]
    field_simp
    ring

theorem posDef_mulVec_inner_pos (P : Matrix n n ℝ) (hP : P.PosDef) (g : n → ℝ) (hg : g ≠ 0) :
    0 < (P *ᵥ g) ⬝ᵥ g := by
  have := hP.dotProduct_mulVec_pos hg
  simpa [dotProduct_comm] using this

end PsgdProofs.DescentDirectionPSGD
