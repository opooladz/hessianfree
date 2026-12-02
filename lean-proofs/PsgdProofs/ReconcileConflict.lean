/-
  # The conflict geometry of two preconditioner criteria
  # ─────────────────────────────────────────────────────────────────────
  # Formal core of the "Two Criteria, One Preconditioner" post (RC1).
  #
  # In the scalar chart, criterion i has Lie-algebra gradient
  #   E_i(q) = q² s_i − ν_i / q²   (s_i = signal second moment, ν_i the
  # probe/step second moment), with fixed point q_i* = (ν_i/s_i)^{1/4}.
  # Substituting x = q⁴ > 0 and multiplying through by q² > 0, the sign
  # of E_i matches the sign of x·s_i − ν_i, so the two criteria CONFLICT
  # (E₁·E₂ < 0) exactly when x lies strictly between the two ratios
  # ν_i/s_i — i.e. the current preconditioner sits strictly between the
  # two criterion fixed points. Conflict is disagreement about the
  # target; nothing more exotic.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Order.MinMax
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-- **Scalar conflict geometry.** For positive signal moments `s₁, s₂`,
    the two criterion gradients (in the `x = q⁴` chart, where the sign of
    `E_i` is the sign of `x·s_i − ν_i`) anti-align iff `x` lies strictly
    between the two fixed-point ratios `ν₁/s₁` and `ν₂/s₂`. -/
theorem conflict_iff_between (s1 s2 n1 n2 x : ℝ)
    (hs1 : 0 < s1) (hs2 : 0 < s2) :
    (x * s1 - n1) * (x * s2 - n2) < 0 ↔
      min (n1 / s1) (n2 / s2) < x ∧ x < max (n1 / s1) (n2 / s2) := by
  have k1neg : x * s1 - n1 < 0 ↔ x < n1 / s1 := by
    rw [sub_neg, lt_div_iff₀ hs1]
  have k1pos : 0 < x * s1 - n1 ↔ n1 / s1 < x := by
    rw [sub_pos, div_lt_iff₀ hs1]
  have k2neg : x * s2 - n2 < 0 ↔ x < n2 / s2 := by
    rw [sub_neg, lt_div_iff₀ hs2]
  have k2pos : 0 < x * s2 - n2 ↔ n2 / s2 < x := by
    rw [sub_pos, div_lt_iff₀ hs2]
  rw [mul_neg_iff]
  constructor
  · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
    · have hx1 := k1pos.mp h1
      have hx2 := k2neg.mp h2
      constructor
      · exact lt_of_le_of_lt (min_le_left _ _) hx1
      · exact lt_of_lt_of_le hx2 (le_max_right _ _)
    · have hx1 := k1neg.mp h1
      have hx2 := k2pos.mp h2
      constructor
      · exact lt_of_le_of_lt (min_le_right _ _) hx2
      · exact lt_of_lt_of_le hx1 (le_max_left _ _)
  · rintro ⟨hmin, hmax⟩
    rcases le_total (n1 / s1) (n2 / s2) with hle | hle
    · left
      rw [min_eq_left hle] at hmin
      rw [max_eq_right hle] at hmax
      exact ⟨k1pos.mpr hmin, k2neg.mpr hmax⟩
    · right
      rw [min_eq_right hle] at hmin
      rw [max_eq_left hle] at hmax
      exact ⟨k1neg.mpr hmax, k2pos.mpr hmin⟩

/-- No conflict at or outside the fixed points: at `x = ν₁/s₁` (criterion
    1's own fixed point) the product vanishes rather than being negative —
    the boundary case of the strict interval. -/
theorem no_conflict_at_fixed_point (s1 s2 n1 n2 : ℝ)
    (hs1 : 0 < s1) :
    ¬ ((n1 / s1) * s1 - n1) * ((n1 / s1) * s2 - n2) < 0 := by
  have h : (n1 / s1) * s1 - n1 = 0 := by
    rw [div_mul_cancel₀ _ (ne_of_gt hs1), sub_self]
  rw [h, zero_mul]
  exact lt_irrefl 0
