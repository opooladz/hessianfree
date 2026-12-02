/-
  # SpecHB-SAM audit: tangent projector (eq. 5) and Proposition 1
  # ─────────────────────────────────────────────────────────────
  #
  # Draft: E. Walters, "Sharpness-Aware Minimization on the Hyperball"
  # (docs/spechb-sam/spectral_hyperball_sam.pdf), Section 3.1.
  #
  # Everything is stated in an arbitrary real inner-product space `F`.
  # Matrices with the Frobenius inner product are one instance; nothing in
  # eq. (5) or Proposition 1 uses more than the Hilbert structure.
  #
  #   * `tangentProj W D = D - (⟪D,W⟫/⟪W,W⟫) • W`              (eq. 5)
  #   * tangency, radial annihilation, idempotence, self-adjointness,
  #     Frobenius contraction `‖P_W D‖ ≤ ‖D‖`.
  #   * Proposition 1: for `‖W‖ = R > 0`, the Fréchet derivative of
  #     `Π_R(X) = R • ‖X‖⁻¹ • X` at `W` is `P_W` (`specHB_prop1`).
  #   * Remark 1 triangle inequality, for ANY norm on the space (the
  #     spectral norm in the draft): `|N(Q - c•W) - N(Q)| ≤ |c| N(W)`.
-/
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Inv

open scoped RealInnerProductSpace

namespace SpecHB

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- The Frobenius-orthogonal tangent projector of eq. (5). -/
noncomputable def tangentProj (W D : F) : F := D - (⟪D, W⟫ / ⟪W, W⟫) • W

lemma inner_tangentProj_self (W D : F) (hW : W ≠ 0) : ⟪tangentProj W D, W⟫ = 0 := by
  have h : ⟪W, W⟫ ≠ 0 := by
    rw [real_inner_self_eq_norm_sq]; exact pow_ne_zero 2 (norm_ne_zero_iff.mpr hW)
  simp only [tangentProj, inner_sub_left, inner_smul_left]
  simp only [RCLike.conj_to_real]
  field_simp
  ring

/-- Radial displacements are annihilated: `P_W (a • W) = 0`. -/
lemma tangentProj_radial (W : F) (hW : W ≠ 0) (a : ℝ) : tangentProj W (a • W) = 0 := by
  have h : ⟪W, W⟫ ≠ 0 := by
    rw [real_inner_self_eq_norm_sq]; exact pow_ne_zero 2 (norm_ne_zero_iff.mpr hW)
  simp only [tangentProj, inner_smul_left, RCLike.conj_to_real]
  rw [mul_div_assoc, div_self h, mul_one, sub_self]

/-- Pythagoras for the projector: `‖D‖² = ‖P_W D‖² + ‖D - P_W D‖²`, hence contraction. -/
lemma norm_tangentProj_le (W D : F) (hW : W ≠ 0) : ‖tangentProj W D‖ ≤ ‖D‖ := by
  set c := ⟪D, W⟫ / ⟪W, W⟫
  have hP : ⟪tangentProj W D, c • W⟫ = 0 := by
    rw [real_inner_smul_right, inner_tangentProj_self W D hW, mul_zero]
  have hD : D = tangentProj W D + c • W := by simp [tangentProj, c]
  have h2 : ‖D‖ ^ 2 = ‖tangentProj W D‖ ^ 2 + ‖c • W‖ ^ 2 := by
    conv_lhs => rw [hD]
    rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
      inner_add_left, inner_add_right, inner_add_right, hP, real_inner_comm (tangentProj W D) (c • W),
      hP]
    ring
  have : ‖tangentProj W D‖ ^ 2 ≤ ‖D‖ ^ 2 := by rw [h2]; nlinarith [sq_nonneg ‖c • W‖]
  exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp this

lemma tangentProj_idem (W D : F) (hW : W ≠ 0) :
    tangentProj W (tangentProj W D) = tangentProj W D := by
  have h := inner_tangentProj_self W D hW
  simp only [tangentProj] at h ⊢
  rw [h, zero_div, zero_smul, sub_zero]

lemma tangentProj_selfAdjoint (W D E : F) :
    ⟪tangentProj W D, E⟫ = ⟪D, tangentProj W E⟫ := by
  simp only [tangentProj, inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right,
    RCLike.conj_to_real]
  rw [real_inner_comm W E, real_inner_comm W D]
  ring

/-- The continuous linear map `E ↦ E - R⁻²⟪W,E⟫ W`. -/
noncomputable def projCLM (W : F) (R : ℝ) : F →L[ℝ] F :=
  ContinuousLinearMap.id ℝ F - (R ^ 2)⁻¹ • (innerSL ℝ W).smulRight W

lemma projCLM_apply (W : F) (R : ℝ) (hR : ‖W‖ = R) (E : F) :
    projCLM W R E = tangentProj W E := by
  simp only [projCLM, tangentProj, ContinuousLinearMap.sub_apply, ContinuousLinearMap.id_apply,
    ContinuousLinearMap.smul_apply, ContinuousLinearMap.smulRight_apply, innerSL_apply_apply,
    real_inner_self_eq_norm_sq, hR, smul_smul]
  rw [real_inner_comm W E, div_eq_inv_mul]

/-- **Proposition 1.** On the sphere `‖W‖ = R > 0`, the radial projection
`Π_R(X) = R • ‖X‖⁻¹ • X` has Fréchet derivative `P_W` at `W`. -/
theorem specHB_prop1 (W : F) (R : ℝ) (hR : ‖W‖ = R) (hRpos : 0 < R) :
    HasFDerivAt (fun X : F => (R * ‖X‖⁻¹) • X) (projCLM W R) W := by
  have hW : W ≠ 0 := by
    intro h; rw [h, norm_zero] at hR; linarith
  -- derivative of ‖X‖ = √(‖X‖²)
  have hsq : HasFDerivAt (fun X : F => ‖X‖ ^ 2) (2 • innerSL ℝ W) W :=
    (hasStrictFDerivAt_norm_sq W).hasFDerivAt
  have hne : ‖W‖ ^ 2 ≠ 0 := by rw [hR]; positivity
  have hnorm : HasFDerivAt (fun X : F => √(‖X‖ ^ 2))
      ((1 / (2 * √(‖W‖ ^ 2))) • (2 • innerSL ℝ W)) W := hsq.sqrt hne
  have hnorm' : HasFDerivAt (fun X : F => ‖X‖) ((1 / (2 * R)) • (2 • innerSL ℝ W)) W := by
    have e1 : (fun X : F => √(‖X‖ ^ 2)) = fun X => ‖X‖ := by
      funext X; exact Real.sqrt_sq (norm_nonneg X)
    have e2 : √(‖W‖ ^ 2) = R := by rw [Real.sqrt_sq (norm_nonneg W), hR]
    rw [e1, e2] at hnorm; exact hnorm
  have hinv : HasFDerivAt (fun X : F => ‖X‖⁻¹)
      ((-(R ^ 2)⁻¹) • ((1 / (2 * R)) • (2 • innerSL ℝ W))) W := by
    have h0 : ‖W‖ ≠ 0 := by rw [hR]; exact hRpos.ne'
    have := (hasDerivAt_inv h0).comp_hasFDerivAt W hnorm'
    simpa [hR, Function.comp_def] using this
  have hc : HasFDerivAt (fun X : F => R * ‖X‖⁻¹)
      (R • ((-(R ^ 2)⁻¹) • ((1 / (2 * R)) • (2 • innerSL ℝ W)))) W := hinv.const_mul R
  have hfull := hc.smul (hasFDerivAt_id W)
  convert hfull using 1
  ext E
  have hR0 : R ≠ 0 := hRpos.ne'
  simp [projCLM, hR, smul_smul, sub_eq_add_neg, ← neg_smul]
  rw [mul_inv_cancel₀ hR0, one_smul]
  congr 2
  field_simp

/-- Prop. 1 in the paper's form: `DΠ_R(W)[E] = P_W(E)`. -/
theorem specHB_prop1_apply (W : F) (R : ℝ) (hR : ‖W‖ = R) (hRpos : 0 < R) (E : F) :
    fderiv ℝ (fun X : F => (R * ‖X‖⁻¹) • X) W E = tangentProj W E := by
  have hW : W ≠ 0 := by intro h; rw [h, norm_zero] at hR; linarith
  rw [(specHB_prop1 W R hR hRpos).fderiv, projCLM_apply W R hR]

/-- Remark 1 triangle inequality, valid for any norm `N` (e.g. the spectral norm):
`|N(Q - c•W) - N(Q)| ≤ |c| N(W)`, with `c = ⟪Q,W⟫/R²`. -/
theorem remark1_triangle {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (Q W : V) (c : ℝ) : |‖Q - c • W‖ - ‖Q‖| ≤ |c| * ‖W‖ := by
  have h := abs_norm_sub_norm_le (Q - c • W) Q
  simpa [norm_smul, Real.norm_eq_abs] using h

end SpecHB
