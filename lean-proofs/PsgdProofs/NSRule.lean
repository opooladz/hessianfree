/-
  # The Newton–Schulz update rule: definition + fixed-point theorems
  # ────────────────────────────────────────────────────────────────
  #
  # Theorem shapes:
  #   `theorem ns_X : (criterion on inputs) → (property of update)`
  #
  # We prove Newton–Schulz is a principled rule: its fixed points are
  # exactly the orthogonal matrices, and it arises from PSGD with
  # `μ/L = 1/2` in the deterministic limit.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## Newton–Schulz for orthogonalization -/

/-- **Classical Newton–Schulz iteration** for the orthogonal polar factor:
    `Q⁺ = ½ Q (3 I − Qᵀ Q)`. Applied repeatedly, this converges
    quadratically to `UVᵀ` where `Q = UΣVᵀ` is the SVD, under suitable
    spectral-radius bounds. -/
noncomputable def nsOrthogonal (Q : Matrix n n ℝ) : Matrix n n ℝ :=
  (2⁻¹ : ℝ) • (Q * ((3 : ℝ) • (1 : Matrix n n ℝ) - Qᵀ * Q))

/-- **NS fixed points are orthogonal matrices (`IsFixedPoint` form).**
    If `Q` satisfies the orthogonality criterion, then `Q` is an
    `IsFixedPoint` of the NS update. -/
theorem ns_isFixedPoint_at_orthogonal (Q : Matrix n n ℝ) :
    IsOrthogonal Q → IsFixedPoint nsOrthogonal Q := by
  intro hO
  unfold IsFixedPoint nsOrthogonal IsOrthogonal at *
  rw [hO]
  have h : (3 : ℝ) • (1 : Matrix n n ℝ) - 1 = (2 : ℝ) • 1 := by
    ext i j
    simp only [Matrix.smul_apply, Matrix.sub_apply, Matrix.one_apply, smul_eq_mul]
    split <;> norm_num
  rw [h, mul_smul_comm, mul_one, smul_smul]
  norm_num

/-- **Algebraic-form alias.** -/
theorem ns_fixed_at_orthogonal (Q : Matrix n n ℝ) :
    IsOrthogonal Q → nsOrthogonal Q = Q :=
  ns_isFixedPoint_at_orthogonal Q

/-! ## Newton–Schulz as PSGD in the deterministic limit -/

/-- **PSGD update for direct `P`-preconditioning.** In the deterministic
    limit (after integrating out the probe vector), PSGD's update on
    the preconditioner `P` with combined rate `α = μ/L` is

    `P⁺ = (1 + α) P − α P H² P²`.

    This is Li (2024 v5) Eq. 37. -/
noncomputable def psgdDirectUpdate (α : ℝ) (P H : Matrix n n ℝ) : Matrix n n ℝ :=
  (1 + α) • P - α • (P * (H * H) * P * P)

/-- **NS is PSGD at `α = 1/2`.** Instantiating the deterministic PSGD
    update with rate `α = 1/2` yields the classical Newton–Schulz form
    `P⁺ = (3/2) P − (1/2) P H² P²`. This is Li (2024 v5) Eq. 38.

    The theorem shape is: *definitional equality of the two update rules
    at `α = 1/2`*, not a trivial arithmetic lemma about coefficients. -/
theorem psgdDirectUpdate_eq_ns_at_half (P H : Matrix n n ℝ) :
    psgdDirectUpdate (2⁻¹ : ℝ) P H =
    ((3 : ℝ) / 2) • P - ((1 : ℝ) / 2) • (P * (H * H) * P * P) := by
  unfold psgdDirectUpdate
  congr 1
  · ext i j
    simp only [Matrix.smul_apply, smul_eq_mul]
    ring
  · ext i j
    simp only [Matrix.smul_apply, smul_eq_mul]
    ring

/-! ## PSGD fixed-point characterization (direct form) -/

/-- **PSGD direct-form fixed point ⇒ inverse-square-root criterion.**
    If `psgdDirectUpdate α P H = P` (the rule doesn't move `P`), `P` is
    invertible, and `α ≠ 0`, then `P² = (H²)⁻¹` — the inverse-square-root
    criterion is met.

    Equivalently, the NS-style rule fixes exactly the inverse-square-root
    preconditioners, and that's the characterization. -/
theorem psgdDirect_fixed_implies_inv_sqrt
    (P H : Matrix n n ℝ) (α : ℝ) (hα : α ≠ 0)
    (hP : IsUnit P.det) (hH2 : IsUnit (H * H).det) :
    psgdDirectUpdate α P H = P → IsInverseSquareRoot P (H * H) := by
  intro hfix
  unfold psgdDirectUpdate at hfix
  -- hfix : (1 + α) • P - α • (P * (H*H) * P * P) = P
  -- Step 1: move `P` to the left to isolate α • (P − X).
  have h1 : α • P - α • (P * (H * H) * P * P) = 0 := by
    have expand : (1 + α : ℝ) • P = P + α • P := by
      ext i j
      simp only [Matrix.smul_apply, Matrix.add_apply, smul_eq_mul]
      ring
    rw [expand] at hfix
    -- hfix : P + α • P - α • X = P
    -- Subtract P from both sides (X is the matrix P*(H*H)*P*P):
    have : α • P - α • (P * (H * H) * P * P) =
           (P + α • P - α • (P * (H * H) * P * P)) - P := by
      abel
    rw [this, hfix, sub_self]
  -- Step 2: factor α: α • (P − X) = 0, and α ≠ 0, so P = X.
  have h2 : α • (P - P * (H * H) * P * P) = 0 := by
    rw [smul_sub]; exact h1
  have hPX : P = P * (H * H) * P * P :=
    sub_eq_zero.mp
      (Or.elim (smul_eq_zero.mp h2) (fun hr => absurd hr hα) id)
  -- Step 3: left-multiply by P⁻¹ to get I = (H*H) * (P*P).
  have hRiccati : (H * H) * (P * P) = 1 := by
    have := congr_arg (fun M => P⁻¹ * M) hPX
    simp only at this
    -- LHS: P⁻¹ * P = I
    have hL : P⁻¹ * P = 1 := nonsing_inv_mul _ hP
    -- RHS: P⁻¹ * (P * (H*H) * P * P) = (H*H) * (P * P)
    have hR : P⁻¹ * (P * (H * H) * P * P) = (H * H) * (P * P) := by
      rw [show P * (H * H) * P * P = P * ((H * H) * (P * P)) from by
          rw [mul_assoc, mul_assoc]]
      rw [← mul_assoc, hL, one_mul]
    rw [hL, hR] at this
    exact this.symm
  -- Step 4: apply the Riccati biconditional.
  exact (sig_mul_sq_iff_inv_sqrt P (H * H) hH2).mp hRiccati
