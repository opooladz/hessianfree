/-
  # SpecHB-SAM audit: radius-transfer arithmetic (§3.3), Remark 2, Table 1 footnote
  # ───────────────────────────────────────────────────────────────────────────────
  #
  # Draft: E. Walters, "Sharpness-Aware Minimization on the Hyperball", §3.3.
  #
  #   * `bracket_lower_eq`  : R/√d_min = s √max(1, d_out/d_in) for R = s√d_out
  #                           (the closed form of the lower edge of (13), and of Δ_op
  #                           in Invariant B with R ↦ ηR).
  #   * `init_edge_eq`      : R (d_in^{-1/2} + d_out^{-1/2}) = s (1 + √(d_out/d_in)).
  #   * `vit_intervals`     : the ViT-S/16 intervals [s,2s], [2s,3s], [s,1.5s].
  #   * `remark2_norm`      : layerwise Frobenius ASAM, δ = ρ T² G/‖T G‖ with T = ‖W‖,
  #                           has ‖δ‖ = ρ ‖W‖ (= ρ s √d_out on the sphere).
  #   * `wd_equilibrium`    : fixed point of r² = (1−ηλ)² r² + η² C is
  #                           r² = η C / (λ (2 − ηλ)) ≥ η C/(2λ) (the footnote's formula is
  #                           the first-order approximation, a slight underestimate).
  #   * `moonlight_floor`   : with C = (0.2)² d_max d_min, √(ηC/(2λ))/√d_min
  #                           = 0.2 √d_max √(η/(2λ)).
-/
import Mathlib

namespace SpecHB

lemma bracket_lower_eq (s din dout : ℝ) (hin : 0 < din) (hout : 0 < dout) :
    s * √dout / √(min din dout) = s * √(max 1 (dout / din)) := by
  rcases le_total din dout with h | h
  · rw [min_eq_left h, max_eq_right ((one_le_div hin).mpr h), Real.sqrt_div' _ hin.le]
    ring
  · rw [min_eq_right h, max_eq_left ((div_le_one hin).mpr h), Real.sqrt_one,
      mul_div_assoc, div_self (Real.sqrt_pos.mpr hout).ne', mul_one]

lemma init_edge_eq (s din dout : ℝ) (hin : 0 < din) (hout : 0 < dout) :
    s * √dout * (1 / √din + 1 / √dout) = s * (1 + √(dout / din)) := by
  have h1 : √din ≠ 0 := (Real.sqrt_pos.mpr hin).ne'
  have h2 : √dout ≠ 0 := (Real.sqrt_pos.mpr hout).ne'
  rw [Real.sqrt_div' _ hin.le]
  field_simp
  ring

lemma vit_intervals (s : ℝ) :
    (s * √(max 1 (384 / 384 : ℝ)) = s ∧ s * (1 + √(384 / 384 : ℝ)) = 2 * s) ∧
    (s * √(max 1 (1536 / 384 : ℝ)) = 2 * s ∧ s * (1 + √(1536 / 384 : ℝ)) = 3 * s) ∧
    (s * √(max 1 (384 / 1536 : ℝ)) = s ∧ s * (1 + √(384 / 1536 : ℝ)) = 3 / 2 * s) := by
  have e4 : √(4 : ℝ) = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have eq : √(1 / 4 : ℝ) = 1 / 2 := by
    rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> norm_num [e4, eq] <;> ring

theorem remark2_norm {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (W G : F) (ρ : ℝ) (hρ : 0 ≤ ρ) (hW : W ≠ 0) (hG : G ≠ 0) :
    ‖(ρ * ‖W‖ ^ 2 / ‖‖W‖ • G‖) • G‖ = ρ * ‖W‖ := by
  have hw : 0 < ‖W‖ := norm_pos_iff.mpr hW
  have hg : 0 < ‖G‖ := norm_pos_iff.mpr hG
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hw,
    abs_of_nonneg (by positivity)]
  field_simp

theorem wd_equilibrium (η lam C r2 : ℝ) (hη : 0 < η) (hl : 0 < lam) (hηl : η * lam < 2)
    (hfix : r2 = (1 - η * lam) ^ 2 * r2 + η ^ 2 * C) (hC : 0 ≤ C) :
    r2 = η * C / (lam * (2 - η * lam)) ∧ η * C / (2 * lam) ≤ r2 := by
  have hpos : 0 < lam * (2 - η * lam) := mul_pos hl (by linarith)
  have key : r2 * (η * (lam * (2 - η * lam))) = η * (η * C) := by nlinarith [hfix]
  have hr : r2 = η * C / (lam * (2 - η * lam)) := by
    rw [eq_div_iff hpos.ne']
    have := mul_left_cancel₀ hη.ne' (show η * (r2 * (lam * (2 - η * lam))) = η * (η * C) by
      linarith [key])
    linarith
  refine ⟨hr, ?_⟩
  rw [hr, div_le_div_iff₀ (by positivity) hpos]
  have : 0 ≤ η * C := by positivity
  nlinarith [mul_nonneg this (mul_nonneg hη.le hl.le)]

theorem moonlight_floor (η lam dmax dmin : ℝ) (hη : 0 ≤ η) (hl : 0 < lam) (hmax : 0 ≤ dmax)
    (hmin : 0 < dmin) :
    √(η * ((0.2 : ℝ) ^ 2 * dmax * dmin) / (2 * lam)) / √dmin
      = 0.2 * √dmax * √(η / (2 * lam)) := by
  have hs : 0 < √dmin := Real.sqrt_pos.mpr hmin
  rw [div_eq_iff hs.ne']
  have : η * ((0.2 : ℝ) ^ 2 * dmax * dmin) / (2 * lam)
      = (0.2 : ℝ) ^ 2 * dmax * (η / (2 * lam)) * dmin := by ring
  rw [this, Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity),
    Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]

end SpecHB
