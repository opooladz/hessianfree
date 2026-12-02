/-
  # Audit 2026-12: rectangular Newton–Schulz Gram law and scalar lemmas
  # ────────────────────────────────────────────────────────────────────
  * `ns_rect_gram`, `ns_rect_gram_half` ("Muon as steepest descent, formally";
    "Streaming SVD vs PSGD"): for RECTANGULAR `X` and the cubic
    `X⁺ = ½ X (3I − XᵀX)`, the Gram defect `E = I − XᵀX` obeys
    `I − X⁺ᵀX⁺ = ¼ E² (3I + E)` — the composed statement; earlier files proved
    the polynomial identity in `E` and the Gram expansion separately, square only.
  * `qeq_scalar_residual`, `qeq_residual_poly`, `qeq_residual_quarter`,
    `qeq_residual_sq_bound`, `qeq_residual_iterate` ("Muon as steepest descent,
    formally", whitening-rule paragraph): `s⁺ = s(1 − α(s⁴−1))`, `e = s⁴ − 1`
    gives `e⁺ = (1+e)(1−αe)⁴ − 1 = (1−4α)e + O(e²)`; at `α = ¼`
    `e⁺ = −⅝e² + ⁵⁄₁₆e³ − ¹⁵⁄₂₅₆e⁴ + ¹⁄₂₅₆e⁵`, `|e⁺| ≤ e²` for `|e| ≤ 1`, and
    `|e_k| ≤ |e₀|^(2^k)`.
  * `probe_amgm`, `probe_ratio` ("Where do the pairs come from?"): `Aε² + B/ε² ≥
    2√(AB)` with equality iff `ε⁴ = B/A`; with `A = (c₃/2)²·3n`, `B = 2σ²n`,
    `B/A = (8/3)(σ/c₃)²`.
  * `sum_sq_lagrange`, `flat_tail_price` ("Echelon is PSGD", tail price):
    `(∑σ)² ≤ k∑σ²` with equality iff all `σᵢ` are equal, and `∑σ ≤ √k √(∑σ²)`.
  * `trace_inv_one_kron` ("Muon is PSGD"): `tr((I_n ⊗ P)⁻¹) = n · tr(P⁻¹)`.
-/
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.NoncommRing

open Matrix

namespace PsgdProofs.AuditScalars

section NS

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]

/-- **Rectangular NS Gram law (integer form).**  With `Y = X (3I − XᵀX)` (twice the
    NS step) and `E = I − XᵀX`: `4I − YᵀY = E² (3I + E)`. -/
theorem ns_rect_gram (X : Matrix m n ℝ) :
    (4 : Matrix n n ℝ) - (X * (3 - Xᵀ * X))ᵀ * (X * (3 - Xᵀ * X)) =
      (1 - Xᵀ * X) * (1 - Xᵀ * X) * (3 + (1 - Xᵀ * X)) := by
  have hT : (3 - Xᵀ * X : Matrix n n ℝ)ᵀ = 3 - Xᵀ * X := by
    rw [transpose_sub, transpose_ofNat, transpose_mul, transpose_transpose]
  rw [transpose_mul, hT]
  have : (3 - Xᵀ * X) * Xᵀ * (X * (3 - Xᵀ * X)) =
      (3 - Xᵀ * X) * (Xᵀ * X) * (3 - Xᵀ * X) := by simp only [Matrix.mul_assoc]
  rw [this]
  generalize Xᵀ * X = M
  noncomm_ring
  simp only [zsmul_eq_mul, nsmul_eq_mul, Int.cast_ofNat, Nat.cast_ofNat, Matrix.mul_one]
  abel

/-- **Rectangular NS Gram law.**  For `X⁺ = ½ X (3I − XᵀX)`,
    `I − X⁺ᵀ X⁺ = ¼ (I − XᵀX)² (3I + (I − XᵀX))`. -/
theorem ns_rect_gram_half (X : Matrix m n ℝ) :
    (1 : Matrix n n ℝ) - ((1 / 2 : ℝ) • (X * (3 - Xᵀ * X)))ᵀ * ((1 / 2 : ℝ) • (X * (3 - Xᵀ * X))) =
      (1 / 4 : ℝ) • ((1 - Xᵀ * X) * (1 - Xᵀ * X) * (3 + (1 - Xᵀ * X))) := by
  rw [← ns_rect_gram X, transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, smul_sub]
  have h4 : (1 / 4 : ℝ) • (4 : Matrix n n ℝ) = 1 := by
    ext i j
    by_cases h : i = j <;> simp [h, Matrix.one_apply, Matrix.ofNat_apply]
  rw [h4]
  norm_num

end NS

section QEQ

/-- The residual `e = s⁴ − 1` of the scalar whitening map `s⁺ = s(1 − α(s⁴−1))`. -/
theorem qeq_scalar_residual (s α : ℝ) :
    (s * (1 - α * (s ^ 4 - 1))) ^ 4 - 1 = (1 + (s ^ 4 - 1)) * (1 - α * (s ^ 4 - 1)) ^ 4 - 1 := by
  ring

/-- Expansion: linear coefficient `1 − 4α`, so the map is linear in `e` unless `α = ¼`. -/
theorem qeq_residual_poly (e α : ℝ) :
    (1 + e) * (1 - α * e) ^ 4 - 1 =
      (1 - 4 * α) * e + e ^ 2 * ((6 * α ^ 2 - 4 * α) + (6 * α ^ 2 - 4 * α ^ 3) * e +
        (α ^ 4 - 4 * α ^ 3) * e ^ 2 + α ^ 4 * e ^ 3) := by
  ring

/-- At `α = ¼`: `e⁺ = −⅝e² + ⁵⁄₁₆e³ − ¹⁵⁄₂₅₆e⁴ + ¹⁄₂₅₆e⁵` (never `¼e²(e−3)`). -/
theorem qeq_residual_quarter (e : ℝ) :
    (1 + e) * (1 - e / 4) ^ 4 - 1 =
      -(5 / 8) * e ^ 2 + 5 / 16 * e ^ 3 - 15 / 256 * e ^ 4 + 1 / 256 * e ^ 5 := by
  ring

/-- The `α = ¼` residual map. -/
noncomputable def qeqRes (e : ℝ) : ℝ := (1 + e) * (1 - e / 4) ^ 4 - 1

/-- `|e⁺| ≤ e²` whenever `|e| ≤ 1` (the coefficient magnitudes sum to exactly 1). -/
theorem qeq_residual_sq_bound (e : ℝ) (he : |e| ≤ 1) : |qeqRes e| ≤ e ^ 2 := by
  obtain ⟨h1, h2⟩ := abs_le.mp he
  have hq : qeqRes e = e ^ 2 * (-(5 / 8) + 5 / 16 * e - 15 / 256 * e ^ 2 + 1 / 256 * e ^ 3) := by
    unfold qeqRes; ring
  have hb : |(-(5 / 8) + 5 / 16 * e - 15 / 256 * e ^ 2 + 1 / 256 * e ^ 3 : ℝ)| ≤ 1 := by
    have e2 : e ^ 2 ≤ 1 := by nlinarith
    have e2' : 0 ≤ e ^ 2 := sq_nonneg e
    have e3 : e ^ 3 ≤ 1 := by nlinarith
    have e3' : -1 ≤ e ^ 3 := by nlinarith
    rw [abs_le]; constructor <;> nlinarith
  rw [hq, abs_mul, abs_of_nonneg (sq_nonneg e)]
  calc e ^ 2 * |(-(5 / 8) + 5 / 16 * e - 15 / 256 * e ^ 2 + 1 / 256 * e ^ 3 : ℝ)|
      ≤ e ^ 2 * 1 := mul_le_mul_of_nonneg_left hb (sq_nonneg e)
    _ = e ^ 2 := mul_one _

/-- **Double-exponential convergence of the residual** from `|e₀| ≤ 1`. -/
theorem qeq_residual_iterate (e₀ : ℝ) (h : |e₀| ≤ 1) (k : ℕ) :
    |qeqRes^[k] e₀| ≤ |e₀| ^ (2 ^ k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hle1 : |qeqRes^[k] e₀| ≤ 1 :=
      ih.trans (pow_le_one₀ (abs_nonneg _) h)
    rw [Function.iterate_succ_apply']
    calc |qeqRes (qeqRes^[k] e₀)| ≤ (qeqRes^[k] e₀) ^ 2 := qeq_residual_sq_bound _ hle1
      _ = |qeqRes^[k] e₀| ^ 2 := (sq_abs _).symm
      _ ≤ (|e₀| ^ (2 ^ k)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) ih 2
      _ = |e₀| ^ (2 ^ (k + 1)) := by rw [← pow_mul, pow_succ]

end QEQ

section Probe

/-- **FD-probe noise budget.**  For `A, B > 0`, `ε ≠ 0`:
    `Aε² + B/ε² ≥ 2√(AB)`, with equality iff `ε⁴ = B/A`. -/
theorem probe_amgm (A B ε : ℝ) (hA : 0 < A) (hB : 0 < B) (hε : ε ≠ 0) :
    2 * Real.sqrt (A * B) ≤ A * ε ^ 2 + B / ε ^ 2 ∧
      (A * ε ^ 2 + B / ε ^ 2 = 2 * Real.sqrt (A * B) ↔ ε ^ 4 = B / A) := by
  set t := ε ^ 2 with ht
  have htp : 0 < t := by positivity
  set a := Real.sqrt A
  set b := Real.sqrt B
  have ha : a ^ 2 = A := Real.sq_sqrt hA.le
  have hb : b ^ 2 = B := Real.sq_sqrt hB.le
  have ha0 : 0 < a := Real.sqrt_pos.mpr hA
  have hb0 : 0 < b := Real.sqrt_pos.mpr hB
  have hab : Real.sqrt (A * B) = a * b := Real.sqrt_mul hA.le B
  have key : A * t + B / t - 2 * Real.sqrt (A * B) = (a * t - b) ^ 2 / t := by
    rw [hab, ← ha, ← hb]; field_simp; ring
  have h4 : ε ^ 4 = t ^ 2 := by rw [ht]; ring
  refine ⟨?_, ⟨fun heq => ?_, fun heq => ?_⟩⟩
  · have : 0 ≤ (a * t - b) ^ 2 / t := div_nonneg (sq_nonneg _) htp.le
    linarith
  · have hz : (a * t - b) ^ 2 / t = 0 := by linarith
    have hz' : a * t - b = 0 := by
      rcases div_eq_zero_iff.mp hz with h | h
      · exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h
      · exact absurd h htp.ne'
    rw [h4, eq_div_iff hA.ne', ← ha, ← hb]
    have : a * t = b := by linarith
    rw [← this]; ring
  · rw [h4, eq_div_iff hA.ne'] at heq
    have hsq : (a * t) ^ 2 = b ^ 2 := by rw [mul_pow, ha, hb, mul_comm]; exact heq
    have hat : a * t = b := by
      have h1 : 0 ≤ a * t := by positivity
      nlinarith [sq_nonneg (a * t - b), sq_nonneg (a * t + b)]
    have : (a * t - b) ^ 2 / t = 0 := by rw [hat, sub_self]; simp
    linarith

/-- The post's constants: `A = (c₃/2)²·3n`, `B = 2σ²n` give `B/A = (8/3)(σ/c₃)²`. -/
theorem probe_ratio (σ c₃ n : ℝ) (hc : c₃ ≠ 0) (hn : n ≠ 0) :
    (2 * σ ^ 2 * n) / ((c₃ / 2) ^ 2 * 3 * n) = 8 / 3 * (σ / c₃) ^ 2 := by
  field_simp; ring

end Probe

section FlatTail

variable {ι : Type*} [Fintype ι]

/-- Lagrange identity: `∑ᵢ∑ⱼ (σᵢ − σⱼ)² = 2(k∑σ² − (∑σ)²)`. -/
theorem sum_sq_lagrange (σ : ι → ℝ) :
    ∑ i, ∑ j, (σ i - σ j) ^ 2 =
      2 * ((Fintype.card ι : ℝ) * ∑ i, σ i ^ 2 - (∑ i, σ i) ^ 2) := by
  have e : ∀ i j, (σ i - σ j) ^ 2 = σ i ^ 2 + σ j ^ 2 - 2 * σ i * σ j := fun i j => by ring
  simp only [e, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul]
  rw [sq (∑ i, σ i), Finset.sum_mul_sum]
  simp only [Finset.mul_sum]
  ring_nf
  rw [Finset.sum_comm]
  simp only [← Finset.mul_sum, ← Finset.sum_mul]

/-- **Flat-tail price (scalar core).**  `(∑σ)² ≤ k ∑σ²`, with equality iff the
    `σᵢ` are all equal; consequently `∑σ ≤ √k · √(∑σ²)`. -/
theorem flat_tail_price (σ : ι → ℝ) :
    (∑ i, σ i) ^ 2 ≤ (Fintype.card ι : ℝ) * ∑ i, σ i ^ 2 ∧
      ((∑ i, σ i) ^ 2 = (Fintype.card ι : ℝ) * ∑ i, σ i ^ 2 ↔ ∀ i j, σ i = σ j) ∧
      ∑ i, σ i ≤ Real.sqrt (Fintype.card ι) * Real.sqrt (∑ i, σ i ^ 2) := by
  have hL := sum_sq_lagrange σ
  have hnn : 0 ≤ ∑ i, ∑ j, (σ i - σ j) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hle : (∑ i, σ i) ^ 2 ≤ (Fintype.card ι : ℝ) * ∑ i, σ i ^ 2 := by linarith
  refine ⟨hle, ⟨fun heq => ?_, fun hall => ?_⟩, ?_⟩
  · have h0 : ∑ i, ∑ j, (σ i - σ j) ^ 2 = 0 := by rw [hL, heq, sub_self, mul_zero]
    intro i j
    have hi := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
      Finset.sum_nonneg fun j _ => sq_nonneg (σ i - σ j))).mp h0 i (Finset.mem_univ _)
    have hij := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (σ i - σ j))).mp hi j
      (Finset.mem_univ _)
    have := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hij
    linarith
  · have h0 : ∑ i, ∑ j, (σ i - σ j) ^ 2 = 0 :=
      Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => by rw [hall i j]; ring
    linarith
  · rw [← Real.sqrt_mul (Nat.cast_nonneg _)]
    calc ∑ i, σ i ≤ |∑ i, σ i| := le_abs_self _
      _ = Real.sqrt ((∑ i, σ i) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
      _ ≤ Real.sqrt ((Fintype.card ι : ℝ) * ∑ i, σ i ^ 2) := Real.sqrt_le_sqrt hle

end FlatTail

section SNRGain

/-- **PRISM post gain law, as stated in the prose.**  For `s > 0` and `n ≥ 0`
    (noise allowed to vanish), `ρ = √s/√(s+n)` satisfies `0 < ρ ≤ 1`, and
    `ρ = 1 ↔ n = 0`.  (`StochasticClaims.snr_gain_bounded` assumes `n > 0` and has
    no equality case.) -/
theorem snr_gain_bounds_nonneg (s n : ℝ) (hs : 0 < s) (hn : 0 ≤ n) :
    0 < Real.sqrt s / Real.sqrt (s + n) ∧ Real.sqrt s / Real.sqrt (s + n) ≤ 1 ∧
      (Real.sqrt s / Real.sqrt (s + n) = 1 ↔ n = 0) := by
  have h1 : 0 < Real.sqrt s := Real.sqrt_pos.mpr hs
  have h2 : 0 < Real.sqrt (s + n) := Real.sqrt_pos.mpr (by linarith)
  have hle : Real.sqrt s ≤ Real.sqrt (s + n) := Real.sqrt_le_sqrt (by linarith)
  refine ⟨div_pos h1 h2, (div_le_one h2).mpr hle, ⟨fun h => ?_, fun h => ?_⟩⟩
  · have heq : Real.sqrt s = Real.sqrt (s + n) := by
      rw [div_eq_one_iff_eq h2.ne'] at h; exact h
    have := congrArg (· ^ 2) heq
    simp only [Real.sq_sqrt hs.le, Real.sq_sqrt (by linarith : (0 : ℝ) ≤ s + n)] at this
    linarith
  · rw [h, add_zero, div_self h1.ne']

end SNRGain

section KronTrace

open scoped Kronecker

variable {ι m : Type*} [Fintype ι] [DecidableEq ι] [Fintype m] [DecidableEq m]

/-- `tr((I ⊗ P)⁻¹) = n · tr(P⁻¹)` (no invertibility needed: both sides use `⁻¹`
    as the Moore-style nonsingular inverse, and `inv_kronecker` holds generally). -/
theorem trace_inv_one_kron (P : Matrix m m ℝ) :
    trace (((1 : Matrix ι ι ℝ) ⊗ₖ P)⁻¹) = (Fintype.card ι : ℝ) * trace P⁻¹ := by
  rw [inv_kronecker, inv_one, trace_kronecker, trace_one]

end KronTrace

end PsgdProofs.AuditScalars
