/-
  # Whitening up to a rotation: the orthogonal gauge of PSGD's factor
  # ─────────────────────────────────────────────────────────────────
  #
  # Li's whitening criterion depends on the factor `Q` only through
  # `P = QᵀQ`. This file proves the algebra behind the post
  # "Whitening Up to a Rotation":
  #
  #   1. `gauge_gram`, `gauge_criterion`, `gauge_precond_mulVec`:
  #      for orthogonal `R`, `(RQ)ᵀ(RQ) = QᵀQ`, so the criterion value
  #      `tr(P C) + tr(P⁻¹)` and the step `P g` are unchanged.
  #   2. `gauge_identity_rule`: the pipeline "rotate by `R`, apply the
  #      identity rule, rotate back" returns `P g` for every orthogonal `R`.
  #   3. `gauge_whitened_cov`, `gauge_whitened_second_moment`: if `P C P = I`
  #      then every rotated frame has covariance `I`, so a per-coordinate
  #      second moment (Adam's population denominator) is `1` in every gauge.
  #   4. `kronecker_orthogonal`: `R ⊗ S` is orthogonal when `R`, `S` are;
  #      hence per-mode rotations are gauges of the Kronecker factor.
  #   5. Kurtosis bounds: for an orthogonal `R` and nonnegative source
  #      kurtoses `κ`, the total coordinate kurtosis weight
  #      `∑ᵢ ∑ⱼ Rᵢⱼ⁴ κⱼ` lies between `(∑ κ)/d` and `∑ κ`;
  #      a flat-modulus matrix (Hadamard) attains the lower bound.
  #
  # Scope: finite-dimensional linear algebra only. Not formalised: the
  # cumulant identity κ₄(∑ⱼ Rᵢⱼ sⱼ) = ∑ⱼ Rᵢⱼ⁴ κ₄(sⱼ) for independent
  # sources (checked numerically), any statement about ICA estimators,
  # and any statement about optimisation performance.
-/
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic

open Matrix Kronecker Finset

namespace WhiteningGauge

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- Li's whitening criterion as a function of the factor `Q`:
    `tr(QᵀQ C) + tr((QᵀQ)⁻¹)`. -/
noncomputable def criterion (Q C : Matrix n n ℝ) : ℝ :=
  trace ((Qᵀ * Q) * C) + trace ((Qᵀ * Q)⁻¹)

/-- **Gauge identity.** `(RQ)ᵀ(RQ) = QᵀQ` for orthogonal `R`. -/
theorem gauge_gram (R Q : Matrix n n ℝ) (hR : Rᵀ * R = 1) :
    (R * Q)ᵀ * (R * Q) = Qᵀ * Q := by
  rw [transpose_mul, mul_assoc, ← mul_assoc Rᵀ R Q, hR, Matrix.one_mul]

/-- The whitening criterion is invariant under `Q ↦ R Q`. -/
theorem gauge_criterion (R Q C : Matrix n n ℝ) (hR : Rᵀ * R = 1) :
    criterion (R * Q) C = criterion Q C := by
  unfold criterion
  rw [gauge_gram R Q hR]

/-- The preconditioned step `P g` is invariant under `Q ↦ R Q`. -/
theorem gauge_precond_mulVec (R Q : Matrix n n ℝ) (g : n → ℝ) (hR : Rᵀ * R = 1) :
    ((R * Q)ᵀ * (R * Q)) *ᵥ g = (Qᵀ * Q) *ᵥ g := by
  rw [gauge_gram R Q hR]

/-- The rotated-elementwise pipeline `Rᵀ f(R P g)`. -/
def rotatedStep (R P : Matrix n n ℝ) (f : (n → ℝ) → (n → ℝ)) (g : n → ℝ) : n → ℝ :=
  Rᵀ *ᵥ f (R *ᵥ (P *ᵥ g))

/-- With the identity rule the pipeline is plain PSGD, `P g`, for every orthogonal `R`. -/
theorem gauge_identity_rule (R P : Matrix n n ℝ) (g : n → ℝ) (hR : Rᵀ * R = 1) :
    rotatedStep R P id g = P *ᵥ g := by
  unfold rotatedStep
  simp only [id, mulVec_mulVec]
  rw [← Matrix.mul_assoc, hR, Matrix.one_mul]

/-- If `P C P = I`, the covariance of the rotated whitened step `R P g`,
    namely `R (P C P) Rᵀ`, is the identity for every orthogonal `R`. -/
theorem gauge_whitened_cov (R P C : Matrix n n ℝ) (hR : Rᵀ * R = 1)
    (hW : P * C * P = 1) : R * (P * C * P) * Rᵀ = 1 := by
  rw [hW, Matrix.mul_one]
  exact mul_eq_one_comm.mp hR

/-- Hence every per-coordinate second moment of the rotated whitened step is `1`:
    Adam's population denominator carries no information about the gauge. -/
theorem gauge_whitened_second_moment (R P C : Matrix n n ℝ) (hR : Rᵀ * R = 1)
    (hW : P * C * P = 1) (i : n) : (R * (P * C * P) * Rᵀ) i i = 1 := by
  rw [gauge_whitened_cov R P C hR hW, one_apply_eq]

/-- **Kronecker gauges.** If `R` and `S` are orthogonal, so is `R ⊗ S`. -/
theorem kronecker_orthogonal {m : Type*} [DecidableEq m] [Fintype m]
    (R : Matrix n n ℝ) (S : Matrix m m ℝ) (hR : Rᵀ * R = 1) (hS : Sᵀ * S = 1) :
    (R ⊗ₖ S)ᵀ * (R ⊗ₖ S) = 1 := by
  have ht : (R ⊗ₖ S)ᵀ = Rᵀ ⊗ₖ Sᵀ := (kroneckerMap_transpose _ R S).symm
  rw [ht, ← mul_kronecker_mul, hR, hS, one_kronecker_one]

/-- Per-mode gauge: the Kronecker Gram is unchanged by `Q_L ↦ R Q_L`, `Q_R ↦ S Q_R`. -/
theorem kronecker_gauge_gram {m : Type*} [DecidableEq m] [Fintype m]
    (R QL : Matrix n n ℝ) (S QR : Matrix m m ℝ) (hR : Rᵀ * R = 1) (hS : Sᵀ * S = 1) :
    ((R * QL) ⊗ₖ (S * QR))ᵀ * ((R * QL) ⊗ₖ (S * QR)) = (QL ⊗ₖ QR)ᵀ * (QL ⊗ₖ QR) := by
  rw [mul_kronecker_mul, gauge_gram _ _ (kronecker_orthogonal R S hR hS)]

/-! ## Kurtosis weights of an orthogonal mixing -/

/-- Each column of an orthogonal matrix has unit squared norm. -/
theorem column_sq_sum (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (j : n) :
    ∑ i, R i j ^ 2 = 1 := by
  have h := congrFun (congrFun hR j) j
  rw [mul_apply, one_apply_eq] at h
  simpa [transpose_apply, sq] using h

/-- Upper bound: `∑ᵢ Rᵢⱼ⁴ ≤ 1`, so mixing can only shrink a source's kurtosis weight. -/
theorem column_fourth_le_one (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (j : n) :
    ∑ i, R i j ^ 4 ≤ 1 := by
  have h := sum_sq_le_sq_sum_of_nonneg (s := univ) (f := fun i => R i j ^ 2)
    (fun i _ => sq_nonneg _)
  rw [column_sq_sum R hR j] at h
  have e : ∀ i, (R i j ^ 2) ^ 2 = R i j ^ 4 := fun i => by ring
  simpa [e] using h

/-- Lower bound: `1 ≤ d · ∑ᵢ Rᵢⱼ⁴`, i.e. `∑ᵢ Rᵢⱼ⁴ ≥ 1/d`. -/
theorem one_le_card_mul_column_fourth (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (j : n) :
    1 ≤ (Fintype.card n : ℝ) * ∑ i, R i j ^ 4 := by
  have h := sq_sum_le_card_mul_sum_sq (s := univ) (f := fun i => R i j ^ 2)
  rw [column_sq_sum R hR j] at h
  have e : ∀ i, (R i j ^ 2) ^ 2 = R i j ^ 4 := fun i => by ring
  simpa [e, card_univ] using h

/-- Total kurtosis weight is at most the sources' total: `∑ᵢ∑ⱼ Rᵢⱼ⁴ κⱼ ≤ ∑ⱼ κⱼ`
    for nonnegative `κ`. Signed permutations (an exact ICA rotation) attain it. -/
theorem total_kurtosis_le (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (κ : n → ℝ)
    (hκ : ∀ j, 0 ≤ κ j) : ∑ i, ∑ j, R i j ^ 4 * κ j ≤ ∑ j, κ j := by
  rw [Finset.sum_comm]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [← Finset.sum_mul]
  calc (∑ i, R i j ^ 4) * κ j ≤ 1 * κ j :=
        mul_le_mul_of_nonneg_right (column_fourth_le_one R hR j) (hκ j)
    _ = κ j := one_mul _

/-- Total kurtosis weight is at least `(∑ⱼ κⱼ)/d`: `∑ⱼ κⱼ ≤ d · ∑ᵢ∑ⱼ Rᵢⱼ⁴ κⱼ`. -/
theorem total_kurtosis_ge (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (κ : n → ℝ)
    (hκ : ∀ j, 0 ≤ κ j) :
    ∑ j, κ j ≤ (Fintype.card n : ℝ) * ∑ i, ∑ j, R i j ^ 4 * κ j := by
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [← Finset.sum_mul, ← mul_assoc]
  calc κ j = 1 * κ j := (one_mul _).symm
    _ ≤ ((Fintype.card n : ℝ) * ∑ i, R i j ^ 4) * κ j :=
        mul_le_mul_of_nonneg_right (one_le_card_mul_column_fourth R hR j) (hκ j)

omit [DecidableEq n] in
/-- A flat-modulus orthogonal matrix (`Rᵢⱼ² = 1/d`, e.g. a normalised Hadamard
    matrix) attains the lower bound: each column's fourth-power sum is `1/d`. -/
theorem flat_column_fourth (R : Matrix n n ℝ) (hflat : ∀ i j, R i j ^ 2 = 1 / (Fintype.card n : ℝ))
    (j : n) : ∑ i, R i j ^ 4 = 1 / (Fintype.card n : ℝ) := by
  have e : ∀ i, R i j ^ 4 = (R i j ^ 2) ^ 2 := fun i => by ring
  simp_rw [e, hflat]
  rw [Finset.sum_const, card_univ, nsmul_eq_mul]
  rcases Nat.eq_zero_or_pos (Fintype.card n) with h0 | hpos
  · simp [h0]
  · have : (Fintype.card n : ℝ) ≠ 0 := by exact_mod_cast hpos.ne'
    field_simp

end WhiteningGauge
