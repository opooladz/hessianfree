/-
  # The QEQ (Q⁰·⁵ℰQ¹·⁵) update rule: definition + fixed-point theorems
  # ─────────────────────────────────────────────────────────────────
  #
  # Theorem shapes in this file:
  #   `theorem qeq_X : (criterion on inputs) → (property of update)`
  #
  # so each theorem reads as a proof that the rule satisfies the criterion
  # under stated assumptions.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## The QEQ update rule -/

/-- **QEQ / `Q⁰·⁵ℰQ¹·⁵` update.** Given current factor `Q`, empirical
    error matrix `E`, scale `c`, and combined rate `α = μ/L`, returns
    the next `Q`. This is the update proved correct by Li (2024 v5):

    `Q⁺ = Q − α (E − c·I) Q = (I − α (E − c·I)) Q`.

    We take `α` as a single parameter to avoid the `μ/L` division
    showing up inside a `def` (Lean does not allow noncomputable
    definitions to participate in reductions without friction). -/
noncomputable def qeqUpdate (Q E : Matrix n n ℝ) (c α : ℝ) : Matrix n n ℝ :=
  Q - α • ((E - c • (1 : Matrix n n ℝ)) * Q)

/-- **Equivalent "left-multiplication" form.** `qeqUpdate Q E c α`
    equals `(I − α (E − c I)) Q`. This is the form used in the
    blog's implementation. -/
theorem qeqUpdate_eq_left_mul (Q E : Matrix n n ℝ) (c α : ℝ) :
    qeqUpdate Q E c α =
    ((1 : Matrix n n ℝ) - α • (E - c • 1)) * Q := by
  unfold qeqUpdate
  simp only [sub_mul, smul_mul_assoc, one_mul]

/-! ## Fixed-point theorems: "at the criterion, the rule stops moving" -/

/-- **QEQ fixed-point at empirical whitening (`IsFixedPoint` form).**
    If the empirical error matrix is at the target `E = c • I`, then
    `Q` satisfies `IsFixedPoint` of the QEQ update for any rate `α`.
    This is the minimal correctness property: "at the criterion, do
    nothing." -/
theorem qeq_isFixedPoint_at_target (Q : Matrix n n ℝ) (c α : ℝ) :
    IsFixedPoint (fun Q' => qeqUpdate Q' (c • (1 : Matrix n n ℝ)) c α) Q := by
  unfold IsFixedPoint qeqUpdate
  simp

/-- **Algebraic form of the same result.** -/
theorem qeq_fixed_at_target (Q : Matrix n n ℝ) (c α : ℝ) :
    qeqUpdate Q (c • (1 : Matrix n n ℝ)) c α = Q :=
  qeq_isFixedPoint_at_target Q c α

/-- **QEQ fixed-point characterization (algebraic form).**
    For any nonzero rate `α ≠ 0` and any invertible `Q`,
    `qeqUpdate Q E c α = Q` holds **iff** `E = c • I`. -/
theorem qeq_fixed_iff (Q E : Matrix n n ℝ) (c α : ℝ)
    (hα : α ≠ 0) (hQ : IsUnit Q.det) :
    qeqUpdate Q E c α = Q ↔ E = c • (1 : Matrix n n ℝ) := by
  unfold qeqUpdate
  constructor
  · -- Fixed point → E = c • I
    intro h
    -- From Q - α • X = Q, conclude α • X = 0
    have hzero : α • ((E - c • (1 : Matrix n n ℝ)) * Q) = 0 := by
      have := sub_eq_self.mp h
      exact this
    -- α ≠ 0, so (E - cI) * Q = 0
    have hmul_zero : (E - c • (1 : Matrix n n ℝ)) * Q = 0 := by
      rcases smul_eq_zero.mp hzero with hr | hm
      · exact absurd hr hα
      · exact hm
    -- Q invertible, so E - cI = 0
    have h1 : (E - c • (1 : Matrix n n ℝ)) * Q * Q⁻¹ = 0 * Q⁻¹ := by
      rw [hmul_zero]
    rw [mul_assoc, mul_nonsing_inv _ hQ, mul_one, zero_mul] at h1
    -- h1 : E - c • 1 = 0
    exact sub_eq_zero.mp h1
  · -- E = c • I → fixed point
    intro hE
    rw [hE, sub_self, zero_mul, smul_zero, sub_zero]

/-- **QEQ fixed-point biconditional (criterion form).** Restated with
    `IsFixedPoint` on the left-hand side. -/
theorem qeq_isFixedPoint_iff (Q E : Matrix n n ℝ) (c α : ℝ)
    (hα : α ≠ 0) (hQ : IsUnit Q.det) :
    IsFixedPoint (fun Q' => qeqUpdate Q' E c α) Q ↔
    E = c • (1 : Matrix n n ℝ) := by
  unfold IsFixedPoint
  exact qeq_fixed_iff Q E c α hα hQ

/-- **Empirical whitening is preserved.** If `Q` is a QEQ fixed point
    under error `E = (P G)(P G)ᵀ` with `P = QᵀQ`, and the rate is
    nonzero, then the preconditioned gradient has the target covariance
    `c • I` — i.e., the empirical whitening criterion holds. -/
theorem qeq_fixed_implies_isEmpiricallyWhitening
    (Q G : Matrix n n ℝ) (c α : ℝ) (hα : α ≠ 0) (hQ : IsUnit Q.det) :
    qeqUpdate Q ((Qᵀ * Q * G) * (Qᵀ * Q * G)ᵀ) c α = Q →
    IsEmpiricallyWhitening (Qᵀ * Q) G c := by
  intro hfix
  unfold IsEmpiricallyWhitening
  -- By qeq_fixed_iff, E = c • I
  have : (Qᵀ * Q * G) * (Qᵀ * Q * G)ᵀ = c • (1 : Matrix n n ℝ) :=
    (qeq_fixed_iff Q _ c α hα hQ).mp hfix
  exact this
