/-
  # SpecHB-SAM audit: Remark 1 (projection is not a spectral contraction)
  # ─────────────────────────────────────────────────────────────────────
  #
  # Draft: E. Walters, "Sharpness-Aware Minimization on the Hyperball", Remark 1.
  #
  #   * `remark1_example`        : W = diag(2,-1), Q = I₂ ⇒ P_W(Q) = diag(3/5, 6/5).
  #   * `remark1_example_opnorm` : ‖P_W(I₂) v‖² ≤ (6/5)² ‖v‖² for all v, with equality
  #                                at v = e₂, i.e. ‖P_W(I₂)‖_op = 6/5 = 1.2.
  #   * `remark1_core`           : the scalar inequality that closes the proof of the
  #                                upper bound ‖P_W(Q)‖_op ≤ (1+√d_min)/2.
  #   * `remark1_attain_scalar`  : the diagonal construction Q = I, W = diag(-t, b, …, b)
  #                                attains (1+√n)/2 (scalar form).
  #
  # Proof of the upper bound (prose; the SVD/nuclear-norm duality step is not formalised):
  # for unit x, y put B = x yᵀ (‖B‖_F = 1). Then
  #   xᵀ P_A(Q) y = ⟨Q, P_A(B)⟩ ≤ ‖Q‖_op ‖P_A(B)‖_*,   A = W/‖W‖_F.
  # Write A = cos φ B + sin φ C with C ⊥ B, ‖C‖_F = 1; then P_A(B) = sin φ (sin φ B − cos φ C).
  # For ‖U‖_op ≤ 1 let u = ⟨B,U⟩ = xᵀUy ≤ 1 and w = ‖U − uB‖_F, so u² + w² = ‖U‖_F² ≤ d_min.
  # Then ⟨P_A(B), U⟩ ≤ a² u + a b w with a = |sin φ|, b = |cos φ|, and `remark1_core`
  # bounds this by (1+√d_min)/2.
-/
import Mathlib

open Matrix

namespace SpecHB

/-- Frobenius inner product on 2×2 real matrices. -/
def frob2 (A B : Matrix (Fin 2) (Fin 2) ℝ) : ℝ := ∑ i, ∑ j, A i j * B i j

/-- Tangent projector (eq. 5) on 2×2 matrices. -/
noncomputable def proj2 (W D : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  D - (frob2 D W / frob2 W W) • W

theorem remark1_example :
    proj2 !![2, 0; 0, -1] 1 = !![3 / 5, 0; 0, 6 / 5] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [proj2, frob2, Fin.sum_univ_two, Matrix.one_apply] <;> norm_num

theorem remark1_example_opnorm (v : Fin 2 → ℝ) :
    (∑ i, ((!![3 / 5, 0; 0, 6 / 5] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ v) i ^ 2)
      ≤ (6 / 5) ^ 2 * ∑ i, v i ^ 2 ∧
    (∑ i, ((!![3 / 5, 0; 0, 6 / 5] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ ![0, 1]) i ^ 2)
      = (6 / 5) ^ 2 * ∑ i, (![0, 1] : Fin 2 → ℝ) i ^ 2 := by
  constructor
  · simp [Fin.sum_univ_two, Matrix.mulVec, dotProduct]
    nlinarith [sq_nonneg (v 0)]
  · simp [Fin.sum_univ_two, Matrix.mulVec, dotProduct]

/-- Scalar core of Remark 1's upper bound: if `a² + b² = 1`, `u ≤ 1`
and `u² + w² ≤ d`, then `a² u + a b w ≤ (1 + √d)/2`. -/
theorem remark1_core (a b u w d : ℝ) (hab : a ^ 2 + b ^ 2 = 1)
    (hu : u ≤ 1) (huw : u ^ 2 + w ^ 2 ≤ d) :
    a ^ 2 * u + a * b * w ≤ (1 + √d) / 2 := by
  -- a²u + abw = u/2 + (u(a²−b²) + w·2ab)/2 and the bracket is ≤ √(u²+w²) by Cauchy–Schwarz.
  set X := u * (a ^ 2 - b ^ 2) + w * (2 * a * b) with hX
  have hX2 : X ^ 2 ≤ u ^ 2 + w ^ 2 := by
    have hone : (a ^ 2 - b ^ 2) ^ 2 + (2 * a * b) ^ 2 = 1 := by
      have : (a ^ 2 - b ^ 2) ^ 2 + (2 * a * b) ^ 2 = (a ^ 2 + b ^ 2) ^ 2 := by ring
      rw [this, hab]; norm_num
    nlinarith [sq_nonneg (u * (2 * a * b) - w * (a ^ 2 - b ^ 2))]
  have hXle : X ≤ √(u ^ 2 + w ^ 2) := le_trans (le_abs_self X) (Real.abs_le_sqrt hX2)
  have hsq : √(u ^ 2 + w ^ 2) ≤ √d := Real.sqrt_le_sqrt huw
  have hid : a ^ 2 * u + a * b * w = u / 2 + X / 2 := by
    rw [hX]
    have : a ^ 2 = (1 + (a ^ 2 - b ^ 2)) / 2 := by linarith
    nlinarith [this]
  rw [hid]
  linarith

/-- Attainment (scalar form): with `k = √n ≥ 1`, `m = √(n−1)`, `t² = (1 − 1/k)/2`,
`c² = (1 + 1/k)/2` (t, c ≥ 0), the diagonal construction `Q = I`,
`W = diag(−t, c/m, …, c/m)` has `‖W‖_F² = t² + c² = 1` and
`P_W(I)₁₁ = 1 + (m c − t) t = (1 + k)/2`. -/
theorem remark1_attain_scalar (n k m t c : ℝ) (hn : 1 ≤ n) (hk : 0 < k) (hkk : k ^ 2 = n)
    (hm : 0 ≤ m) (hmm : m ^ 2 = n - 1) (ht : 0 ≤ t) (hc : 0 ≤ c)
    (htt : t ^ 2 = (1 - 1 / k) / 2) (hcc : c ^ 2 = (1 + 1 / k) / 2) :
    t ^ 2 + c ^ 2 = 1 ∧ 1 + (m * c - t) * t = (1 + k) / 2 := by
  refine ⟨by rw [htt, hcc]; ring, ?_⟩
  -- t c = m / (2k): both sides nonnegative with equal squares
  have htc : t * c = m / (2 * k) := by
    have hsq : (t * c) ^ 2 = (m / (2 * k)) ^ 2 := by
      rw [mul_pow, htt, hcc, div_pow, hmm, mul_pow, hkk]
      have hn0 : n ≠ 0 := by linarith
      have hk0 : k ≠ 0 := hk.ne'
      field_simp
      nlinarith [hkk]
    have h1 : 0 ≤ t * c := mul_nonneg ht hc
    have h2 : 0 ≤ m / (2 * k) := by positivity
    exact (pow_left_inj₀ h1 h2 two_ne_zero).mp hsq
  have : (m * c - t) * t = m * (t * c) - t ^ 2 := by ring
  rw [this, htc, htt]
  have hk0 : k ≠ 0 := hk.ne'
  field_simp
  nlinarith [hmm, hkk]

end SpecHB
