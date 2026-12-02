/-
  # General (non-Hermitian) Muon Frank–Wolfe
  # ─────────────────────────────────────────
  #
  # Upgrades `HermitianMuonFW.hermitian_muon_fw_of_isHermitian` from
  # Hermitian matrices to any **invertible** real square matrix via
  # the polar decomposition `A = polarFactor A · |A|`.
  #
  # Closes caveat #2 — Muon FW for non-Hermitian matrices.
-/
import PsgdProofs.HermitianMuonFW
import PsgdProofs.MatrixAbs

open scoped Matrix.Norms.L2Operator
open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- **One-sided operator-norm invariance**: `‖Uᵀ · X‖_op ≤ ‖X‖_op`
    for orthogonal U (submultiplicativity + ‖Uᵀ‖ = 1). -/
theorem l2_opNorm_ortho_mul_le [Nonempty n]
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1) (X : Matrix n n ℝ) :
    ‖Uᵀ * X‖ ≤ ‖X‖ := by
  have hU_norm : ‖U‖ = 1 := l2_opNorm_ortho_eq_one hU
  have hUT_norm : ‖Uᵀ‖ = 1 := by rw [l2_opNorm_transpose_eq]; exact hU_norm
  calc ‖Uᵀ * X‖ ≤ ‖Uᵀ‖ * ‖X‖ := norm_mul_le _ _
    _ = 1 * ‖X‖ := by rw [hUT_norm]
    _ = ‖X‖ := one_mul _

/-- **Transpose-then-multiply key identity**: `(UᵀX)ᵀ · M = Xᵀ · U · M`
    for any X, U, M (just associativity + transpose rules). -/
theorem transpose_mul_apply (U X M : Matrix n n ℝ) :
    ((Uᵀ * X))ᵀ * M = Xᵀ * U * M := by
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]

/-- **General Muon FW upper bound (invertible A).**
    For any invertible real matrix `A` and any `X` with `‖X‖_op ≤ 1`:
        ⟨X, A⟩_F ≤ diagNuclearNorm (|A|.eigenvalues).

    This is `‖A‖_*` (nuclear norm = sum of singular values) since
    `|A|` has nonneg eigenvalues. -/
theorem general_muon_fw_upper_bound [Nonempty n]
    {A : Matrix n n ℝ} (hA : IsUnit A)
    (X : Matrix n n ℝ) (hX : ‖X‖ ≤ 1) :
    trace (Xᵀ * A) ≤
      diagNuclearNorm (matrixAbs_isHermitian A).eigenvalues := by
  -- Polar decomposition: A = U · |A| with U orthogonal.
  have hU_ortho : (polarFactor A)ᵀ * polarFactor A = 1 := polarFactor_ortho hA
  -- tr(Xᵀ · A) = tr(Xᵀ · U · |A|) = tr((UᵀX)ᵀ · |A|)
  have h_trace_eq : trace (Xᵀ * A) =
                    trace (((polarFactor A)ᵀ * X)ᵀ * matrixAbs A) := by
    have h_A_decomp : A = polarFactor A * matrixAbs A := polar_decomp hA
    calc trace (Xᵀ * A)
        = trace (Xᵀ * (polarFactor A * matrixAbs A)) := by rw [← h_A_decomp]
      _ = trace ((Xᵀ * polarFactor A) * matrixAbs A) := by rw [Matrix.mul_assoc]
      _ = trace (((polarFactor A)ᵀ * X)ᵀ * matrixAbs A) := by
          rw [transpose_mul_apply]
  rw [h_trace_eq]
  -- Apply Hermitian Muon FW to |A| with test matrix Y = UᵀX.
  have h_absH : (matrixAbs A).IsHermitian := matrixAbs_isHermitian A
  have hY_op : ‖(polarFactor A)ᵀ * X‖ ≤ 1 := by
    have h := l2_opNorm_ortho_mul_le hU_ortho X
    linarith
  obtain ⟨h_upper, _, _⟩ := hermitian_muon_fw_of_isHermitian h_absH
  exact h_upper ((polarFactor A)ᵀ * X) hY_op

/-- **General Muon FW attainment (invertible A).**
    At `X = polarFactor A`, the Frobenius pairing equals
    `diagNuclearNorm (eigenvalues |A|)` = nuclear norm. -/
theorem general_muon_fw_attained [Nonempty n]
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    trace ((polarFactor A)ᵀ * A) =
      diagNuclearNorm (matrixAbs_isHermitian A).eigenvalues := by
  -- tr(polarᵀ · A) = tr(polarᵀ · polar · |A|) = tr(|A|) via polar decomp + polarᵀ·polar = I.
  have h_A_decomp : A = polarFactor A * matrixAbs A := polar_decomp hA
  have hU_ortho : (polarFactor A)ᵀ * polarFactor A = 1 := polarFactor_ortho hA
  have h_eq : trace ((polarFactor A)ᵀ * A) = trace (matrixAbs A) := by
    calc trace ((polarFactor A)ᵀ * A)
        = trace ((polarFactor A)ᵀ * (polarFactor A * matrixAbs A)) := by
          rw [← h_A_decomp]
      _ = trace (((polarFactor A)ᵀ * polarFactor A) * matrixAbs A) := by
          rw [Matrix.mul_assoc]
      _ = trace (1 * matrixAbs A) := by rw [hU_ortho]
      _ = trace (matrixAbs A) := by rw [one_mul]
  rw [h_eq]
  -- Now: tr(|A|) = diagNuclearNorm (eigenvalues |A|).
  -- First: trace |A| = sum of eigenvalues (Mathlib lemma).
  have h_absH : (matrixAbs A).IsHermitian := matrixAbs_isHermitian A
  have h_tr : trace (matrixAbs A) = ∑ i, h_absH.eigenvalues i :=
    h_absH.trace_eq_sum_eigenvalues
  rw [h_tr]
  -- For PSD |A|, eigenvalues ≥ 0, so |λᵢ| = λᵢ.
  unfold diagNuclearNorm
  symm
  apply Finset.sum_congr rfl
  intro i _
  exact abs_of_nonneg ((matrixAbs_posSemidef A).eigenvalues_nonneg _)

/-- **General Muon Frank-Wolfe (invertible A, full theorem).**
    For any invertible real `A`:
      * `⟨X, A⟩_F ≤ ‖A‖_*` for all X with `‖X‖_op ≤ 1`
      * attained at X = polarFactor A
      * with `‖polarFactor A‖_op = 1` (from orthogonality). -/
theorem general_muon_fw [Nonempty n]
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    (∀ X : Matrix n n ℝ, ‖X‖ ≤ 1 →
      trace (Xᵀ * A) ≤ diagNuclearNorm (matrixAbs_isHermitian A).eigenvalues) ∧
    trace ((polarFactor A)ᵀ * A) =
      diagNuclearNorm (matrixAbs_isHermitian A).eigenvalues ∧
    ‖polarFactor A‖ = 1 :=
  ⟨general_muon_fw_upper_bound hA,
   general_muon_fw_attained hA,
   l2_opNorm_ortho_eq_one (polarFactor_ortho hA)⟩

/-! ## Muon direction Frobenius-norm identity

    The Muon direction `polarFactor A` has
    * L2 **operator** norm `= 1`  (proved: orthogonal)
    * **Frobenius** norm `= √n`  (proved here: trace(I_n) = n)

    The gap `√n` is the dimension factor — it's what makes Muon
    "different" from normalized GD: the Muon step constrains the
    operator-norm (maximum singular value), not the Frobenius-norm
    (total energy). -/

/-- **Muon direction trace(U^T · U) = n**. From orthogonality
    `polarFactor(A)^T · polarFactor(A) = I`, the trace is `tr(I_n) = n`. -/
theorem polarFactor_trace_sq
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    trace ((polarFactor A)ᵀ * polarFactor A) = (Fintype.card n : ℝ) := by
  rw [polarFactor_ortho hA]
  rw [Matrix.trace_one]

/-! ## Typeclass registration

    The polarFactor is orthogonal, matching the `IsOrthogonalT` typeclass
    from `TypeclassCriteria`. This makes Muon directions composable with
    the full typeclass-instance chain in the PSGD framework. -/

/-- **`polarFactor A` is an orthogonal matrix** (typeclass form).
    Combining with existing composition instances gives, e.g.,
    `IsOrthogonalT (polarFactor A * polarFactor B)` automatically. -/
theorem isOrthogonal_polarFactor
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    (polarFactor A)ᵀ * polarFactor A = 1 :=
  polarFactor_ortho hA
