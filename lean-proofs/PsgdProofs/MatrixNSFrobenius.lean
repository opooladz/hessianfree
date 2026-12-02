/-
  # Matrix Newton–Schulz quadratic convergence (Frobenius norm)
  # ──────────────────────────────────────────────────────────
  #
  # Upgrades `MatrixNSConvergence.ns_recurrence_clean` from an *algebraic*
  # identity to a *norm bound*: in Frobenius norm,
  #
  #     ‖E² (3 + E)‖_F  ≤  ‖E‖_F² · (3 + ‖E‖_F)
  #
  # Since the post-NS-step error equals `E² (3 + E) / 4` (see
  # `ns_recurrence_clean`), this gives the full matrix quadratic
  # convergence bound:
  #
  #     ‖E_{k+1}‖_F  ≤  ‖E_k‖_F² · (3 + ‖E_k‖_F) / 4.
  #
  # For `‖E_k‖_F ≤ 1`, the bracket `≤ 4`, giving `‖E_{k+1}‖_F ≤ ‖E_k‖_F²`
  # — matching the scalar NS rate proved in `ScalarConvergence.lean`.
  #
  # This is the matrix analog of `nsScalar_quadratic_convergence`.
-/
import Mathlib.Analysis.Matrix.Normed
import PsgdProofs.MatrixNSConvergence

open scoped Matrix.Norms.Frobenius
open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Frobenius `‖E²‖ ≤ ‖E‖²`.** Submultiplicativity applied to `E * E`. -/
theorem frobenius_norm_sq_le (E : Matrix n n ℝ) :
    ‖E^2‖ ≤ ‖E‖^2 := by
  rw [sq, sq]
  exact norm_mul_le _ _

/-- **Frobenius `‖E³‖ ≤ ‖E‖³`.** Two applications of submultiplicativity. -/
theorem frobenius_norm_cube_le (E : Matrix n n ℝ) :
    ‖E^3‖ ≤ ‖E‖^3 := by
  have hEE_bound : ‖E * E‖ ≤ ‖E‖ * ‖E‖ := norm_mul_le _ _
  have hE_nn : 0 ≤ ‖E‖ := norm_nonneg _
  have hcube : E^3 = E * (E * E) := by noncomm_ring
  rw [hcube]
  calc ‖E * (E * E)‖
      ≤ ‖E‖ * ‖E * E‖        := norm_mul_le _ _
    _ ≤ ‖E‖ * (‖E‖ * ‖E‖)    := by
        have : ‖E * E‖ ≤ ‖E‖ * ‖E‖ := hEE_bound
        nlinarith
    _ = ‖E‖^3                := by ring

/-- **Expansion `3 · E² = E² + E² + E²` in the matrix ring.** -/
theorem matrix_three_mul_sq (E : Matrix n n ℝ) :
    (3 : Matrix n n ℝ) * E^2 = E^2 + E^2 + E^2 := by
  have h : (3 : Matrix n n ℝ) = 1 + 1 + 1 := by norm_num
  rw [h]; noncomm_ring

/-- **Key Frobenius bound for the NS error driver.**
    `‖3 E² + E³‖_F ≤ ‖E‖_F² · (3 + ‖E‖_F)`. The `3` comes out with no
    dimension factor because `3 · E² = E² + E² + E²` and triangle
    inequality gives `3 · ‖E²‖_F`, not `‖3·I‖_F · ‖E²‖_F = 3√n · ‖E²‖_F`. -/
theorem frobenius_norm_ns_drive (E : Matrix n n ℝ) :
    ‖(3 : Matrix n n ℝ) * E^2 + E^3‖ ≤ ‖E‖^2 * (3 + ‖E‖) := by
  rw [matrix_three_mul_sq]
  have hSq : ‖E^2‖ ≤ ‖E‖^2 := frobenius_norm_sq_le E
  have hCube : ‖E^3‖ ≤ ‖E‖^3 := frobenius_norm_cube_le E
  have hE_nn : 0 ≤ ‖E‖ := norm_nonneg _
  have hE2_nn : 0 ≤ ‖E^2‖ := norm_nonneg _
  calc ‖E^2 + E^2 + E^2 + E^3‖
      ≤ ‖E^2 + E^2 + E^2‖ + ‖E^3‖ := norm_add_le _ _
    _ ≤ (‖E^2 + E^2‖ + ‖E^2‖) + ‖E^3‖ := by
        have := norm_add_le (E^2 + E^2) (E^2)
        linarith
    _ ≤ ((‖E^2‖ + ‖E^2‖) + ‖E^2‖) + ‖E^3‖ := by
        have := norm_add_le (E^2) (E^2)
        linarith
    _ = 3 * ‖E^2‖ + ‖E^3‖ := by ring
    _ ≤ 3 * ‖E‖^2 + ‖E‖^3 := by nlinarith
    _ = ‖E‖^2 * (3 + ‖E‖) := by ring

/-- **Matrix NS quadratic-norm bound (factored form).**
    `‖E² · (3 + E)‖_F ≤ ‖E‖_F² · (3 + ‖E‖_F)`. -/
theorem ns_frobenius_quadratic_step (E : Matrix n n ℝ) :
    ‖E^2 * (3 + E)‖ ≤ ‖E‖^2 * (3 + ‖E‖) := by
  have hEq : E^2 * (3 + E) = (3 : Matrix n n ℝ) * E^2 + E^3 := by noncomm_ring
  rw [hEq]
  exact frobenius_norm_ns_drive E

/-- **Matrix NS Frobenius contraction under `‖E‖ ≤ 1`.**
    The post-step error `E² (3 + E) / 4` satisfies
    `‖E² (3 + E) / 4‖_F ≤ ‖E‖_F²`, i.e., norm is at most the
    SQUARE of the old norm. This is the matrix analog of
    `nsScalar_quadratic_convergence`. -/
theorem ns_frobenius_contraction
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) :
    ‖((1 : ℝ)/4) • (E^2 * (3 + E))‖ ≤ ‖E‖^2 := by
  rw [norm_smul]
  simp only [Real.norm_eq_abs]
  rw [abs_of_pos (by norm_num : (0:ℝ) < 1/4)]
  have hstep : ‖E^2 * (3 + E)‖ ≤ ‖E‖^2 * (3 + ‖E‖) :=
    ns_frobenius_quadratic_step E
  have hE_nn : 0 ≤ ‖E‖ := norm_nonneg _
  have hSq_nn : 0 ≤ ‖E‖^2 := sq_nonneg _
  have h4 : 3 + ‖E‖ ≤ 4 := by linarith
  have : ‖E^2 * (3 + E)‖ ≤ ‖E‖^2 * 4 := by
    have := mul_le_mul_of_nonneg_left h4 hSq_nn
    linarith
  linarith

/-! ## Linking to `MatrixNSConvergence.ns_recurrence_clean`

    `ns_recurrence_clean` proved the algebraic identity
    `4 − (2+E)(1−E)(2+E) = E²(3+E)`. Combined with the Frobenius bound
    here, this gives the complete matrix NS quadratic convergence
    statement: if the NS post-step "error" quantity is `E²(3+E)/4`,
    then its Frobenius norm is bounded by `‖E‖_F²(3+‖E‖_F)/4`. -/

/-- **Full matrix NS quadratic convergence (Frobenius).**
    Combining `ns_recurrence_clean` (algebraic form of the error
    update `E_{k+1} = E²(3+E)/4` in one NS step) with the Frobenius
    bound: `‖E_{k+1}‖_F ≤ ‖E_k‖_F² · (3 + ‖E_k‖_F)/4`.

    Written here in terms of the *quantity* `E²(3+E)`, which equals
    `4 · E_{k+1}` by `ns_recurrence_clean`. -/
theorem ns_matrix_quadratic_convergence (X : Matrix n n ℝ) :
    let E : Matrix n n ℝ := 1 - Xᵀ * X
    ‖E^2 * (3 + E)‖ ≤ ‖E‖^2 * (3 + ‖E‖) := by
  simp only
  exact ns_frobenius_quadratic_step (1 - Xᵀ * X)

/-- **Contraction version.** For `‖I − XᵀX‖_F ≤ 1`, the error
    `(1/4) · E²(3+E)` — which equals `4 − (2+E)(1−E)(2+E)` scaled
    by 1/4 per `ns_recurrence_clean` — is at most `‖E‖_F²`. -/
theorem ns_matrix_contraction_from_recurrence
    (X : Matrix n n ℝ)
    (hE : ‖(1 : Matrix n n ℝ) - Xᵀ * X‖ ≤ 1) :
    let E : Matrix n n ℝ := 1 - Xᵀ * X
    ‖((1 : ℝ)/4) • (E^2 * (3 + E))‖ ≤ ‖E‖^2 :=
  ns_frobenius_contraction (1 - Xᵀ * X) hE

/-! ## Iterated NS quadratic convergence

    Define the error iterate `E_{k+1} := (1/4)·E_k²·(3 + E_k)` and show
    that under `‖E_0‖ ≤ 1`, the Frobenius norm exhibits the signature
    Newton–Schulz double-exponential convergence

        ‖E_T‖_F  ≤  ‖E_0‖_F^(2^T).
-/

/-- **NS error iterate**: `E_{k+1} := (1/4)·E_k²·(3 + E_k)`. -/
noncomputable def nsErrorIterate (E : Matrix n n ℝ) : ℕ → Matrix n n ℝ
  | 0 => E
  | k + 1 => (1/4 : ℝ) • ((nsErrorIterate E k)^2 * (3 + nsErrorIterate E k))

/-- **NS error iterate is monotone under `‖E‖ ≤ 1`.** If `‖E_k‖ ≤ 1`,
    then `‖E_{k+1}‖ ≤ ‖E_k‖² ≤ ‖E_k‖ ≤ 1`, so the invariant propagates. -/
theorem nsErrorIterate_norm_monotone
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) (k : ℕ) :
    ‖nsErrorIterate E k‖ ≤ 1 := by
  induction k with
  | zero => exact hE
  | succ n ih =>
      -- ‖E_{n+1}‖ ≤ ‖E_n‖² ≤ ‖E_n‖·1 ≤ ‖E_n‖ ≤ 1.
      have h_contr := ns_frobenius_contraction (nsErrorIterate E n) ih
      have h_nn : 0 ≤ ‖nsErrorIterate E n‖ := norm_nonneg _
      have h_sq_le : ‖nsErrorIterate E n‖^2 ≤ ‖nsErrorIterate E n‖ := by
        have := mul_le_of_le_one_left h_nn ih
        nlinarith
      have h_sq_le_one : ‖nsErrorIterate E n‖^2 ≤ 1 := le_trans h_sq_le ih
      -- ‖nsErrorIterate E (n+1)‖ = ‖(1/4) • ...‖ ≤ ‖nsErrorIterate E n‖² ≤ 1.
      change ‖(1/4 : ℝ) • ((nsErrorIterate E n)^2 * (3 + nsErrorIterate E n))‖ ≤ 1
      linarith

/-- **NS quadratic convergence (one step under ‖E‖ ≤ 1).** -/
theorem nsErrorIterate_succ_bound
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) (k : ℕ) :
    ‖nsErrorIterate E (k + 1)‖ ≤ ‖nsErrorIterate E k‖^2 := by
  have h_bound := nsErrorIterate_norm_monotone E hE k
  have h_contr := ns_frobenius_contraction (nsErrorIterate E k) h_bound
  change ‖(1/4 : ℝ) • ((nsErrorIterate E k)^2 * (3 + nsErrorIterate E k))‖ ≤
         ‖nsErrorIterate E k‖^2
  exact h_contr

/-- **NS double-exponential convergence.** Under `‖E_0‖_F ≤ 1`,
    the iterate `E_k := nsErrorIterate E_0 k` satisfies

        ‖E_k‖_F  ≤  ‖E_0‖_F ^ (2^k).

    This is the signature Newton–Schulz convergence rate: error gets
    squared each step. If `‖E_0‖_F = 1/2`, after 10 steps the error is
    ≤ (1/2)^1024 ≈ 10^(-308) — deep-floating-point precision from a
    constant number of matrix multiplications. -/
theorem ns_double_exponential_convergence
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) (k : ℕ) :
    ‖nsErrorIterate E k‖ ≤ ‖E‖ ^ (2^k) := by
  induction k with
  | zero => simp [nsErrorIterate]
  | succ n ih =>
      -- ‖E_{n+1}‖ ≤ ‖E_n‖² ≤ (‖E₀‖^(2^n))² = ‖E₀‖^(2^(n+1)).
      have h_succ := nsErrorIterate_succ_bound E hE n
      have h_norm_nn : 0 ≤ ‖nsErrorIterate E n‖ := norm_nonneg _
      have h_ih_nn : 0 ≤ ‖E‖ ^ (2^n) := by positivity
      calc ‖nsErrorIterate E (n + 1)‖
          ≤ ‖nsErrorIterate E n‖^2 := h_succ
        _ ≤ (‖E‖ ^ (2^n))^2 :=
            pow_le_pow_left₀ h_norm_nn ih 2
        _ = ‖E‖ ^ (2^(n + 1)) := by
            rw [← pow_mul, Nat.pow_succ, Nat.mul_comm]

/-! ## Matrix QEQ at α = 1/2 — uses the same NS polynomial

    The matrix QEQ iterate `Q_{k+1} := (I - α·E)·Q` at α = 1/2 yields
    the error recurrence `E_{k+1} := (1/4)·E²·(E - 3) = -(1/4)·E²·(3 - E)`.
    In Frobenius norm, this is bounded by exactly the same quantity
    as the NS recurrence `(1/4)·E²·(3 + E)`:

        ‖E²·(E − 3)‖_F ≤ ‖E‖_F² · (3 + ‖E‖_F)

    via `‖E²·(E - 3)‖ = ‖3·E² - E³‖ ≤ 3·‖E²‖ + ‖E³‖` (same bound as
    `ns_frobenius_quadratic_step`). -/

/-- **Matrix QEQ error-product Frobenius bound.**
    `‖E²·(E − 3)‖_F ≤ ‖E‖_F² · (3 + ‖E‖_F)` — the QEQ analog of
    `ns_frobenius_quadratic_step`. Proof: expand and use
    `3·E² = E² + E² + E²` to avoid dimension factor. -/
theorem qeq_frobenius_quadratic_step (E : Matrix n n ℝ) :
    ‖E^2 * (E - 3)‖ ≤ ‖E‖^2 * (3 + ‖E‖) := by
  have hEq : E^2 * (E - 3) = E^3 - (E^2 + E^2 + E^2) := by
    have h_three : (3 : Matrix n n ℝ) = 1 + 1 + 1 := by norm_num
    rw [h_three]; noncomm_ring
  rw [hEq]
  have hSq : ‖E^2‖ ≤ ‖E‖^2 := frobenius_norm_sq_le E
  have hCube : ‖E^3‖ ≤ ‖E‖^3 := frobenius_norm_cube_le E
  have hE_nn : 0 ≤ ‖E‖ := norm_nonneg _
  calc ‖E^3 - (E^2 + E^2 + E^2)‖
      ≤ ‖E^3‖ + ‖E^2 + E^2 + E^2‖ := by
        rw [sub_eq_add_neg, ← norm_neg (E^2 + E^2 + E^2)]
        exact norm_add_le _ _
    _ ≤ ‖E^3‖ + (‖E^2 + E^2‖ + ‖E^2‖) := by
        have := norm_add_le (E^2 + E^2) (E^2); linarith
    _ ≤ ‖E^3‖ + ((‖E^2‖ + ‖E^2‖) + ‖E^2‖) := by
        have := norm_add_le (E^2) (E^2); linarith
    _ = ‖E^3‖ + 3 * ‖E^2‖ := by ring
    _ ≤ ‖E‖^3 + 3 * ‖E‖^2 := by nlinarith
    _ = ‖E‖^2 * (3 + ‖E‖) := by ring

/-- **Matrix QEQ contraction at α = 1/2** under `‖E‖ ≤ 1`:
    `‖(1/4)·E²·(E − 3)‖_F ≤ ‖E‖_F²`. -/
theorem qeq_frobenius_contraction
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) :
    ‖((1 : ℝ)/4) • (E^2 * (E - 3))‖ ≤ ‖E‖^2 := by
  rw [norm_smul]
  simp only [Real.norm_eq_abs]
  rw [abs_of_pos (by norm_num : (0:ℝ) < 1/4)]
  have hstep : ‖E^2 * (E - 3)‖ ≤ ‖E‖^2 * (3 + ‖E‖) := qeq_frobenius_quadratic_step E
  have hE_nn : 0 ≤ ‖E‖ := norm_nonneg _
  have hSq_nn : 0 ≤ ‖E‖^2 := sq_nonneg _
  have h4 : 3 + ‖E‖ ≤ 4 := by linarith
  have : ‖E^2 * (E - 3)‖ ≤ ‖E‖^2 * 4 := by
    have := mul_le_mul_of_nonneg_left h4 hSq_nn
    linarith
  linarith

/-! ## Matrix QEQ iterated double-exponential convergence -/

/-- **Matrix QEQ error iterate**: `E_{k+1} := (1/4)·E_k²·(E_k - 3)`.
    This is the error-update rule for matrix QEQ at α = 1/2 on
    symmetric E. -/
noncomputable def qeqErrorIterate (E : Matrix n n ℝ) : ℕ → Matrix n n ℝ
  | 0 => E
  | k + 1 => (1/4 : ℝ) • ((qeqErrorIterate E k)^2 * (qeqErrorIterate E k - 3))

/-- **Norm invariant** `‖E_k‖ ≤ 1` preserved under `‖E_0‖ ≤ 1`. -/
theorem qeqErrorIterate_norm_monotone
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) (k : ℕ) :
    ‖qeqErrorIterate E k‖ ≤ 1 := by
  induction k with
  | zero => exact hE
  | succ n ih =>
      have h_contr := qeq_frobenius_contraction (qeqErrorIterate E n) ih
      have h_nn : 0 ≤ ‖qeqErrorIterate E n‖ := norm_nonneg _
      have h_sq_le : ‖qeqErrorIterate E n‖^2 ≤ 1 := by nlinarith
      change ‖(1/4 : ℝ) • ((qeqErrorIterate E n)^2 * (qeqErrorIterate E n - 3))‖ ≤ 1
      linarith

/-- **One-step quadratic contraction** under `‖E₀‖ ≤ 1`:
    `‖E_{k+1}‖_F ≤ ‖E_k‖_F²`. -/
theorem qeqErrorIterate_succ_bound
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) (k : ℕ) :
    ‖qeqErrorIterate E (k + 1)‖ ≤ ‖qeqErrorIterate E k‖^2 := by
  have h_bound := qeqErrorIterate_norm_monotone E hE k
  have h_contr := qeq_frobenius_contraction (qeqErrorIterate E k) h_bound
  change ‖(1/4 : ℝ) • ((qeqErrorIterate E k)^2 * (qeqErrorIterate E k - 3))‖ ≤
         ‖qeqErrorIterate E k‖^2
  exact h_contr

/-- **Matrix QEQ double-exponential convergence** (analog of NS):
    under `‖E_0‖_F ≤ 1`, `‖E_k‖_F ≤ ‖E_0‖_F^(2^k)`.

    The iterate `E_{k+1} := (1/4)·E²·(E − 3)` satisfies the same
    double-exponential rate as Newton–Schulz, matching our scalar
    result `qeqScalarIterate_double_exp_bound`. -/
theorem qeq_matrix_double_exponential_convergence
    (E : Matrix n n ℝ) (hE : ‖E‖ ≤ 1) (k : ℕ) :
    ‖qeqErrorIterate E k‖ ≤ ‖E‖ ^ (2^k) := by
  induction k with
  | zero => simp [qeqErrorIterate]
  | succ n ih =>
      have h_succ := qeqErrorIterate_succ_bound E hE n
      have h_norm_nn : 0 ≤ ‖qeqErrorIterate E n‖ := norm_nonneg _
      have h_ih_nn : 0 ≤ ‖E‖ ^ (2^n) := by positivity
      calc ‖qeqErrorIterate E (n + 1)‖
          ≤ ‖qeqErrorIterate E n‖^2 := h_succ
        _ ≤ (‖E‖ ^ (2^n))^2 := pow_le_pow_left₀ h_norm_nn ih 2
        _ = ‖E‖ ^ (2^(n + 1)) := by
            rw [← pow_mul, Nat.pow_succ, Nat.mul_comm]
