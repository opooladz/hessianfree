/-
  # SpecHB-SAM audit: Proposition 2 (retraction) and the drift chain (10)
  # ─────────────────────────────────────────────────────────────────────
  #
  # Draft: E. Walters, "Sharpness-Aware Minimization on the Hyperball", §3.2.
  #
  # In any real inner-product space (Frobenius matrices are an instance), with
  # `‖W‖ = R > 0` and `⟪W, D⟫ = 0`:
  #
  #   * `retr_norm`             : `‖Retr_W(ρD)‖ = R` exactly            (Prop. 2)
  #   * `norm_add_sq_tangent`   : `‖W + ρD‖² = R² + ρ²‖D‖²`
  #   * `retr_remainder`        : the expansion (9) with an EXPLICIT remainder
  #         ‖Retr − (W + ρD − (x/2) W)‖ ≤ (3/8) x² R + (x/2) |ρ| ‖D‖,
  #         x = ρ²‖D‖²/R².  The dominant remainder term is (x/2)ρD, which is
  #         O(ρ³‖D‖³/R²) as the draft states.
  #   * `drift_le`              : (‖W+ρD‖ − R)/R ≤ ρ²‖D‖²/(2R²)         (first step of (10))
  #   * `drift_chain`           : the rest of (10), with the Frobenius/spectral
  #         comparison ‖Q‖_F² ≤ d_min ‖Q‖_op² taken as a hypothesis (spectral norms
  #         are not available in this abstract setting).
  #   * `min_ratio`             : d_min/d_out = min(1, d_in/d_out).
-/
import PsgdProofs.SpecHB.Projection

open scoped RealInnerProductSpace

namespace SpecHB

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Radial retraction `Retr_W(E) = ‖W‖ • (W + E)/‖W + E‖` of eq. (8). -/
noncomputable def retr (W E : F) : F := (‖W‖ / ‖W + E‖) • (W + E)

lemma norm_add_sq_tangent (W D : F) (ρ : ℝ) (h : ⟪W, D⟫ = 0) :
    ‖W + ρ • D‖ ^ 2 = ‖W‖ ^ 2 + ρ ^ 2 * ‖D‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
  have h' : ⟪D, W⟫ = 0 := by rw [real_inner_comm]; exact h
  simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right, h, h']
  ring

/-- **Proposition 2, exact feasibility.** -/
theorem retr_norm (W D : F) (ρ : ℝ) (hW : W ≠ 0) (h : ⟪W, D⟫ = 0) :
    ‖retr W (ρ • D)‖ = ‖W‖ := by
  have hpos : 0 < ‖W + ρ • D‖ := by
    rcases (norm_nonneg (W + ρ • D)).lt_or_eq with h1 | h1
    · exact h1
    · exfalso
      have h2 := norm_add_sq_tangent W D ρ h
      rw [← h1] at h2
      have := norm_pos_iff.mpr hW
      nlinarith [mul_nonneg (sq_nonneg ρ) (sq_nonneg ‖D‖)]
  unfold retr
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), div_mul_cancel₀ _ hpos.ne']

/-- Scalar core: for `y > 0`, `y² = 1 + x`, `x ≥ 0`:
`1 - x/2 ≤ 1/y ≤ 1` and `1/y ≤ 1 - x/2 + 3x²/8`. -/
lemma inv_sqrt_bounds (x y : ℝ) (hx : 0 ≤ x) (hy : 0 < y) (hyy : y ^ 2 = 1 + x) :
    1 - x / 2 ≤ 1 / y ∧ 1 / y ≤ 1 ∧ 1 / y ≤ 1 - x / 2 + 3 * x ^ 2 / 8 := by
  have hy1 : 1 ≤ y := by nlinarith
  refine ⟨?_, ?_, ?_⟩
  · rw [le_div_iff₀ hy]
    by_cases hx2 : x ≤ 2
    · -- (y(1-x/2))² = (1+x)(1-x/2)² ≤ 1
      have hp : 0 ≤ 1 - x / 2 := by linarith
      have hsq : (y * (1 - x / 2)) ^ 2 ≤ 1 := by
        have : (y * (1 - x / 2)) ^ 2 = (1 + x) * (1 - x / 2) ^ 2 := by rw [mul_pow, hyy]
        rw [this]; nlinarith [sq_nonneg x, mul_nonneg (sq_nonneg x) hx]
      have hnn : 0 ≤ y * (1 - x / 2) := mul_nonneg hy.le hp
      nlinarith [hsq, hnn]
    · have hx2' := not_le.mp hx2
      nlinarith
  · rw [div_le_one hy]; exact hy1
  · set p := 1 - x / 2 + 3 * x ^ 2 / 8 with hpdef
    have hp : 0 < p := by nlinarith [sq_nonneg (x - 2 / 3)]
    rw [div_le_iff₀ hy]
    -- (y p)² = (1+x) p² = 1 + x³(5/8 - 15x/64 + 9x²/64) ≥ 1
    have hq : 0 ≤ 5 / 8 - 15 * x / 64 + 9 * x ^ 2 / 64 := by nlinarith [sq_nonneg (x - 5 / 6)]
    have hsq : 1 ≤ (y * p) ^ 2 := by
      have e : (y * p) ^ 2 = 1 + x ^ 3 * (5 / 8 - 15 * x / 64 + 9 * x ^ 2 / 64) := by
        rw [mul_pow, hyy, hpdef]; ring
      rw [e]; have := pow_nonneg hx 3; nlinarith
    have hnn : 0 ≤ y * p := mul_nonneg hy.le hp.le
    nlinarith [hsq, hnn]

/-- **Proposition 2, expansion (9) with an explicit remainder.** -/
theorem retr_remainder (W D : F) (ρ : ℝ) (hW : W ≠ 0) (h : ⟪W, D⟫ = 0) :
    let R := ‖W‖
    let x := ρ ^ 2 * ‖D‖ ^ 2 / R ^ 2
    ‖retr W (ρ • D) - (W + ρ • D - (x / 2) • W)‖ ≤ 3 / 8 * x ^ 2 * R + x / 2 * (|ρ| * ‖D‖) := by
  intro R x
  have hR : 0 < R := norm_pos_iff.mpr hW
  have hx : 0 ≤ x := by positivity
  set N := ‖W + ρ • D‖ with hN
  have hN2 : N ^ 2 = R ^ 2 * (1 + x) := by
    rw [hN, norm_add_sq_tangent W D ρ h]; simp only [x, R]; field_simp
  have hNpos : 0 < N := by
    have : 0 < N ^ 2 := by rw [hN2]; positivity
    exact lt_of_le_of_ne (norm_nonneg _) (fun h0 => by rw [← h0] at this; simp at this)
  set y := N / R with hy
  have hypos : 0 < y := div_pos hNpos hR
  have hyy : y ^ 2 = 1 + x := by rw [hy, div_pow, hN2]; field_simp
  obtain ⟨b1, b2, b3⟩ := inv_sqrt_bounds x y hx hypos hyy
  have hc : R / N = 1 / y := by rw [hy]; field_simp
  set c := R / N with hcdef
  have hdecomp : retr W (ρ • D) - (W + ρ • D - (x / 2) • W)
      = (c - 1 + x / 2) • W + (c - 1) • (ρ • D) := by
    simp only [retr, sub_smul, add_smul, one_smul, smul_add]
    show c • W + c • ρ • D - (W + ρ • D - (x / 2) • W) = _
    abel
  rw [hdecomp]
  calc ‖(c - 1 + x / 2) • W + (c - 1) • (ρ • D)‖
      ≤ ‖(c - 1 + x / 2) • W‖ + ‖(c - 1) • (ρ • D)‖ := norm_add_le _ _
    _ = |c - 1 + x / 2| * R + |c - 1| * (|ρ| * ‖D‖) := by
        rw [norm_smul, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs]
    _ ≤ 3 / 8 * x ^ 2 * R + x / 2 * (|ρ| * ‖D‖) := by
        have e1 : |c - 1 + x / 2| ≤ 3 / 8 * x ^ 2 := by
          rw [hc, abs_le]; constructor <;> nlinarith
        have e2 : |c - 1| ≤ x / 2 := by
          rw [hc, abs_le]; constructor <;> nlinarith
        have := mul_nonneg (abs_nonneg ρ) (norm_nonneg D)
        gcongr

/-- First inequality of (10): `‖W + ρD‖ − R ≤ ρ²‖D‖²/(2R)`. -/
theorem drift_le (W D : F) (ρ : ℝ) (hW : W ≠ 0) (h : ⟪W, D⟫ = 0) :
    (‖W + ρ • D‖ - ‖W‖) / ‖W‖ ≤ ρ ^ 2 * ‖D‖ ^ 2 / (2 * ‖W‖ ^ 2) := by
  have hR : 0 < ‖W‖ := norm_pos_iff.mpr hW
  set R := ‖W‖
  set yv := ρ ^ 2 * ‖D‖ ^ 2
  have hyv : 0 ≤ yv := by positivity
  have h2 := norm_add_sq_tangent W D ρ h
  -- ‖W+ρD‖ ≤ R + yv/(2R) since (R + yv/(2R))² ≥ R² + yv
  have hle : ‖W + ρ • D‖ ≤ R + yv / (2 * R) := by
    have hnn : 0 ≤ R + yv / (2 * R) := by positivity
    have hsq : ‖W + ρ • D‖ ^ 2 ≤ (R + yv / (2 * R)) ^ 2 := by
      rw [h2]
      have : (R + yv / (2 * R)) ^ 2 = R ^ 2 + yv + (yv / (2 * R)) ^ 2 := by field_simp; ring
      rw [this]; nlinarith [sq_nonneg (yv / (2 * R))]
    exact (sq_le_sq₀ (norm_nonneg _) hnn).mp hsq
  rw [div_le_div_iff₀ hR (by positivity)]
  have : (‖W + ρ • D‖ - R) * (2 * R ^ 2) ≤ (yv / (2 * R)) * (2 * R ^ 2) := by
    apply mul_le_mul_of_nonneg_right _ (by positivity); linarith
  calc (‖W + ρ • D‖ - R) * (2 * R ^ 2) ≤ (yv / (2 * R)) * (2 * R ^ 2) := this
    _ = yv * R := by field_simp

/-- Remaining steps of (10), with `‖D‖ ≤ ‖Q‖`, `‖Q‖_F² ≤ d_min q²` (q = ‖Q‖_op) and
`R = s √d_out` as hypotheses. -/
theorem drift_chain (ρ nD nQ q s dmin dout : ℝ) (hs : 0 < s) (hdout : 0 < dout)
    (hnD : 0 ≤ nD) (hDQ : nD ≤ nQ) (hQ : nQ ^ 2 ≤ dmin * q ^ 2) :
    ρ ^ 2 * nD ^ 2 / (2 * (s * √dout) ^ 2) ≤ ρ ^ 2 * q ^ 2 / (2 * s ^ 2) * (dmin / dout) := by
  have hsd : (s * √dout) ^ 2 = s ^ 2 * dout := by rw [mul_pow, Real.sq_sqrt hdout.le]
  rw [hsd]
  have h1 : nD ^ 2 ≤ dmin * q ^ 2 := le_trans (pow_le_pow_left₀ hnD hDQ 2) hQ
  have : ρ ^ 2 * nD ^ 2 ≤ ρ ^ 2 * (dmin * q ^ 2) := mul_le_mul_of_nonneg_left h1 (sq_nonneg ρ)
  calc ρ ^ 2 * nD ^ 2 / (2 * (s ^ 2 * dout)) ≤ ρ ^ 2 * (dmin * q ^ 2) / (2 * (s ^ 2 * dout)) := by
        gcongr
    _ = ρ ^ 2 * q ^ 2 / (2 * s ^ 2) * (dmin / dout) := by field_simp

/-- `min(din,dout)/dout = min(1, din/dout)`. -/
lemma min_ratio (din dout : ℝ) (hdout : 0 < dout) :
    min din dout / dout = min 1 (din / dout) := by
  rcases le_total din dout with h | h
  · rw [min_eq_left h, min_eq_right ((div_le_one hdout).mpr h)]
  · rw [min_eq_right h, div_self hdout.ne', min_eq_left ((one_le_div hdout).mpr h)]

end SpecHB
