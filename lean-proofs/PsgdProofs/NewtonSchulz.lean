/-
  # Legacy NS fixed-point form
  # ───────────────────────────
  #
  # The criterion-structured version lives in `NSRule.lean`:
  #     ns_isFixedPoint_at_orthogonal : IsOrthogonal Q → IsFixedPoint nsOrthogonal Q
  # This file keeps the explicit-equation form used in the blog.
-/
import PsgdProofs.WhiteningFramework
import PsgdProofs.NSRule

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Legacy alias.** At `QᵀQ = I`, the NS update `½Q(3I − QᵀQ) = Q`.
    Derived from the criterion-structured
    [`ns_isFixedPoint_at_orthogonal`](./NSRule.lean). -/
theorem newton_schulz_fixed_point (Q : Matrix n n ℝ)
    (hQ : Qᵀ * Q = 1) :
    (2⁻¹ : ℝ) • (Q * ((3 : ℝ) • (1 : Matrix n n ℝ) - Qᵀ * Q)) = Q :=
  ns_isFixedPoint_at_orthogonal Q hQ
