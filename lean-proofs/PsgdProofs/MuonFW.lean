/-
  # Muon / operator-norm Frank–Wolfe (diagonal case)
  # ─────────────────────────────────────────────────
  #
  # The Muon-style linear-minimization-oracle claim:
  #
  #     msign(G) ∈ argmax_{‖X‖_op ≤ 1} ⟨X, G⟩_F
  #
  # with optimal value = `‖G‖_*` (nuclear norm, = sum of singular
  # values). For general `G` this requires SVD (not yet in Mathlib).
  #
  # We prove the **diagonal case**, which is the combinatorial heart
  # of the full statement: for any Hermitian `G`, the spectral
  # theorem gives `G = U · diag(λ) · Uᵀ`, and conjugation by a
  # unitary preserves both the Frobenius inner product and the
  # operator norm — so the full Muon claim on a Hermitian G reduces
  # to the diagonal claim proved here.
  #
  # For diagonal `D = diag(d)`:
  #
  #   * `‖D‖_op = max_i |d_i|`                       — Mathlib's `l2_opNorm_diagonal`
  #   * `‖D‖_* := ∑_i |d_i|`                         — defined here
  #   * `msign(D) = diag(sign d_i)`
  #   * `‖X‖_op ≤ 1  ⇒  |X i j| ≤ 1`                  — entry bound
  #   * `⟨X, D⟩_F = ∑ X_ii · d_i ≤ ∑ |d_i| = ‖D‖_*`   — FW upper bound
  #   * Attained at `X = msign(D)`.
-/
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.LinearAlgebra.Matrix.Trace

open scoped Matrix.Norms.L2Operator
open Matrix BigOperators

variable {n : Type*} [Fintype n] [DecidableEq n]

/-! ## Matrix-entry bound under operator norm -/

/-- **Entry bound for L2 operator norm.** For any real matrix `X`,
    `|X i j| ≤ ‖X‖_op`. The j-th column of `X` has Euclidean norm at
    most `‖X‖_op` (image of the basis vector `e_j`), and each entry's
    absolute value is at most the column norm. -/
theorem l2_opNorm_entry_bound (X : Matrix n n ℝ) (i j : n) :
    |X i j| ≤ ‖X‖ := by
  -- Use X *ᵥ (EuclideanSpace.single j 1) = column j of X.
  set v : EuclideanSpace ℝ n := EuclideanSpace.single j (1 : ℝ)
  have hv_norm : ‖v‖ = 1 := by simp [v]
  have hbound := X.l2_opNorm_mulVec v
  rw [hv_norm, mul_one] at hbound
  -- hbound: ‖(EuclideanSpace.equiv n ℝ).symm <| X *ᵥ v‖ ≤ ‖X‖
  -- Enough to show |X i j|² ≤ ‖(EuclideanSpace...).symm (X *ᵥ v)‖² ≤ ‖X‖²
  have hXv_apply : ∀ k, ((EuclideanSpace.equiv n ℝ).symm (X *ᵥ v)) k = X k j := by
    intro k
    simp [v, Matrix.mulVec, dotProduct, EuclideanSpace.single,
          PiLp.single_apply, Finset.sum_ite_eq']
  have hsq :
      |X i j|^2 ≤
      ‖(EuclideanSpace.equiv n ℝ).symm (X *ᵥ v)‖^2 := by
    rw [EuclideanSpace.real_norm_sq_eq, sq_abs]
    refine Finset.single_le_sum
      (f := fun k => ((EuclideanSpace.equiv n ℝ).symm (X *ᵥ v) k)^2)
      (fun k _ => sq_nonneg _) (Finset.mem_univ i) |>.trans_eq' ?_
    rw [hXv_apply]
  -- From |x|² ≤ y² with y ≥ 0 conclude |x| ≤ y.
  have h_nn : (0:ℝ) ≤ |X i j| := abs_nonneg _
  have h_norm_nn : (0:ℝ) ≤ ‖(EuclideanSpace.equiv n ℝ).symm (X *ᵥ v)‖ := norm_nonneg _
  have h_X_nn : (0:ℝ) ≤ ‖X‖ := norm_nonneg _
  nlinarith [hbound, hsq, h_nn, h_norm_nn, h_X_nn]

/-! ## Diagonal Frobenius inner product and nuclear norm -/

/-- **Diagonal Frobenius inner product**: for any `X` and diagonal `D`,
    `tr(Xᵀ · D) = ∑ᵢ Xᵢᵢ · dᵢ`. -/
theorem trace_transpose_mul_diagonal (X : Matrix n n ℝ) (d : n → ℝ) :
    trace (Xᵀ * diagonal d) = ∑ i, X i i * d i := by
  simp [Matrix.trace, Matrix.mul_apply, Matrix.diagonal, Matrix.transpose_apply]

/-- **Diagonal nuclear norm** (`‖diag d‖_* = ∑ |dᵢ|`). For a general
    matrix, the nuclear norm is the sum of singular values; for a
    diagonal matrix, the singular values are `|dᵢ|`. -/
noncomputable def diagNuclearNorm (d : n → ℝ) : ℝ := ∑ i, |d i|

/-! ## Polar-factor / `msign` for diagonal matrices -/

/-- **Scalar sign** (same definition as in `FrankWolfeConnection.lean`). -/
noncomputable def scalarSignR (x : ℝ) : ℝ := if x = 0 then 0 else x / |x|

/-- **Matrix sign for diagonal matrices**: `msign(diag d) = diag(sign d)`. -/
noncomputable def msignDiag (d : n → ℝ) : Matrix n n ℝ :=
  diagonal (fun i => scalarSignR (d i))

/-- `msignDiag d` has operator norm ≤ 1 (each diagonal entry has
    absolute value ≤ 1, with equality when `dᵢ ≠ 0`). -/
theorem msignDiag_opNorm_le_one (d : n → ℝ) :
    ‖msignDiag d‖ ≤ 1 := by
  unfold msignDiag
  rw [l2_opNorm_diagonal]
  -- Goal: ‖fun i => scalarSignR (d i)‖ ≤ 1 (sup norm over `n → ℝ`)
  rw [pi_norm_le_iff_of_nonneg (by norm_num : (0:ℝ) ≤ 1)]
  intro i
  unfold scalarSignR
  split_ifs with h
  · simp
  · rw [Real.norm_eq_abs, abs_div, abs_abs, div_self (abs_ne_zero.mpr h)]

/-! ## Muon Frank–Wolfe: upper bound + attainment (diagonal case) -/

/-- **Upper bound.** For any `X` with `‖X‖_op ≤ 1` and any diagonal `D`,
    the Frobenius pairing is at most the nuclear norm of `D`:
    `⟨X, D⟩_F ≤ ‖D‖_*`. -/
theorem muon_fw_diagonal_upper_bound
    (d : n → ℝ) (X : Matrix n n ℝ) (hX : ‖X‖ ≤ 1) :
    trace (Xᵀ * diagonal d) ≤ diagNuclearNorm d := by
  rw [trace_transpose_mul_diagonal]
  unfold diagNuclearNorm
  -- ∑ X_ii · d_i ≤ ∑ |X_ii| · |d_i| ≤ ∑ 1 · |d_i| = ∑ |d_i|
  calc ∑ i, X i i * d i
      ≤ ∑ i, |X i i * d i| := Finset.sum_le_sum (fun i _ => le_abs_self _)
    _ = ∑ i, |X i i| * |d i| := by
        congr 1; funext i; exact abs_mul _ _
    _ ≤ ∑ i, 1 * |d i| := by
        refine Finset.sum_le_sum (fun i _ => ?_)
        refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
        have := l2_opNorm_entry_bound X i i
        linarith
    _ = ∑ i, |d i| := by simp

/-- **Attainment.** At `X = msignDiag d`, the Frobenius pairing equals
    the nuclear norm `∑ |dᵢ|`. -/
theorem muon_fw_diagonal_attained (d : n → ℝ) :
    trace ((msignDiag d)ᵀ * diagonal d) = diagNuclearNorm d := by
  rw [trace_transpose_mul_diagonal]
  unfold diagNuclearNorm msignDiag
  simp only [diagonal_apply_eq]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  unfold scalarSignR
  split_ifs with h
  · simp [h]
  -- Goal: (d i / |d i|) · d i = |d i|
  -- Rewrite: (d i)² / |d i| = |d i|² / |d i| = |d i|
  · have h_abs_ne : |d i| ≠ 0 := abs_ne_zero.mpr h
    field_simp
    exact (sq_abs (d i)).symm

/-- **Muon Frank–Wolfe theorem (diagonal case).**
    For any diagonal matrix `D = diag(d)`:
    * `⟨X, D⟩_F ≤ ‖D‖_*`  for all `X` with `‖X‖_op ≤ 1`, and
    * the sign matrix `msignDiag d` attains the bound with operator
      norm `≤ 1`.

    This is the formal content of the Muon LMO statement in the
    diagonal (reduced) case. The general Hermitian case reduces to
    this via the spectral theorem. -/
theorem muon_fw_diagonal (d : n → ℝ) :
    (∀ X : Matrix n n ℝ, ‖X‖ ≤ 1 → trace (Xᵀ * diagonal d) ≤ diagNuclearNorm d) ∧
    trace ((msignDiag d)ᵀ * diagonal d) = diagNuclearNorm d ∧
    ‖msignDiag d‖ ≤ 1 :=
  ⟨muon_fw_diagonal_upper_bound d,
   muon_fw_diagonal_attained d,
   msignDiag_opNorm_le_one d⟩
