/-
  # Hermitian Muon / operator-norm Frank–Wolfe
  # ───────────────────────────────────────────
  #
  # Upgrades `MuonFW.muon_fw_diagonal` from the diagonal case to the
  # general Hermitian case via the spectral theorem conjugation
  #
  #     A = U · diag(λ) · Uᵀ      (spectral_theorem)
  #
  # combined with the **orthogonal-invariance of the L2 operator
  # norm** and the **cyclic Frobenius pairing**. For any Hermitian
  # `A : Matrix n n ℝ`:
  #
  #     sup_{‖X‖_op ≤ 1} ⟨X, A⟩_F ≤ ∑_i |eigenvalues A i|
  #                               = ‖A‖_*  (nuclear norm)
  #
  # attained at `U · msignDiag(λ) · Uᵀ`.
-/
import Mathlib.Analysis.Matrix.Spectrum
import PsgdProofs.MuonFW

open scoped Matrix.Norms.L2Operator
open Matrix BigOperators

variable {n : Type*} [Fintype n] [DecidableEq n]

/-! ## Operator-norm invariance under orthogonal conjugation

    We say `U` is *orthogonal* if `Uᵀ * U = 1`. For real matrices,
    this is equivalent to membership in `Matrix.unitaryGroup n ℝ`.
    From orthogonality we derive `U * Uᵀ = 1` (via Dedekind-finite
    reasoning: `U * Uᵀ * (Uᵀ * U) = U * Uᵀ`, and `Uᵀ * U = 1`, so...
    actually for matrices over a field, left inverse = right inverse
    via `mul_eq_one_comm`). -/

/-- **`U * Uᵀ = 1` follows from `Uᵀ * U = 1`.** Dedekind-finiteness of
    matrix rings: over a commutative ring, matrices with left inverse
    have the same right inverse. -/
theorem ortho_mul_transpose_eq_one
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1) : U * Uᵀ = 1 :=
  mul_eq_one_comm.mp hU

/-- **Submultiplicative upper bound for orthogonal conjugation.**
    `‖Uᵀ * X * U‖_op ≤ ‖Uᵀ‖_op · ‖X‖_op · ‖U‖_op`. -/
theorem l2_opNorm_ortho_conj_le
    (U X : Matrix n n ℝ) :
    ‖Uᵀ * X * U‖ ≤ ‖Uᵀ‖ * ‖X‖ * ‖U‖ :=
  (norm_mul_le _ _).trans
    (mul_le_mul_of_nonneg_right (norm_mul_le _ _) (norm_nonneg _))

/-- **Orthogonal matrices have `‖Uᵀ‖_op = ‖U‖_op`.**
    For real matrices, `star = transpose`, so this follows from
    `l2_opNorm_conjTranspose` in the `Matrix.Norms.L2Operator` scope. -/
theorem l2_opNorm_transpose_eq
    (U : Matrix n n ℝ) : ‖Uᵀ‖ = ‖U‖ := by
  rw [show Uᵀ = (star U : Matrix n n ℝ) from ?_]
  · exact Matrix.l2_opNorm_conjTranspose U
  · ext i j
    simp [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_apply,
          RCLike.star_def]

/-- **Orthogonal `U` has operator norm 1** (for nonempty `n`).
    From `‖U‖² = ‖Uᵀ U‖ = ‖1‖ = 1`. -/
theorem l2_opNorm_ortho_eq_one [Nonempty n]
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1) :
    ‖U‖ = 1 := by
  -- ‖U‖² = ‖U‖ · ‖U‖ = ‖Uᵀ‖ · ‖U‖ ≥ ‖Uᵀ · U‖ = ‖1‖ = 1, and ‖U‖² = ‖Uᵀ · U‖ = 1 by CStar axiom
  -- Use submultiplicativity: ‖Uᵀ · U‖ ≤ ‖Uᵀ‖ · ‖U‖ = ‖U‖²
  have h_one_le : (1 : ℝ) ≤ ‖U‖ ^ 2 := by
    have h1 : ‖Uᵀ * U‖ ≤ ‖Uᵀ‖ * ‖U‖ := norm_mul_le _ _
    rw [hU] at h1
    have h_one : ‖(1 : Matrix n n ℝ)‖ = 1 := by
      simpa using Matrix.l2_opNorm_diagonal (fun _ : n => (1 : ℝ))
    rw [h_one, l2_opNorm_transpose_eq U] at h1
    nlinarith [h1]
  -- Also ‖U‖ ≤ 1 via CStarRing: ‖U‖² = ‖Uᵀ · U‖ = 1, so ‖U‖ = 1.
  have h_sq : ‖U‖ ^ 2 = ‖Uᵀ * U‖ := by
    have h_star : Uᴴ = Uᵀ := by
      ext i j
      simp [Matrix.conjTranspose_apply, RCLike.star_def]
    have h := Matrix.l2_opNorm_conjTranspose_mul_self U
    rw [h_star] at h
    rw [sq]; exact h.symm
  rw [hU] at h_sq
  have h_one : ‖(1 : Matrix n n ℝ)‖ = 1 := by
    simpa using Matrix.l2_opNorm_diagonal (fun _ : n => (1 : ℝ))
  rw [h_one] at h_sq
  have hU_nn : 0 ≤ ‖U‖ := norm_nonneg _
  nlinarith [h_sq, hU_nn]

/-- **Operator norm is invariant under two-sided orthogonal conjugation**:
    `‖Uᵀ · X · U‖_op = ‖X‖_op`. -/
theorem l2_opNorm_ortho_conj [Nonempty n]
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1) (X : Matrix n n ℝ) :
    ‖Uᵀ * X * U‖ = ‖X‖ := by
  have hU_norm : ‖U‖ = 1 := l2_opNorm_ortho_eq_one hU
  have hUT_norm : ‖Uᵀ‖ = 1 := by rw [l2_opNorm_transpose_eq]; exact hU_norm
  have hUUT : U * Uᵀ = 1 := ortho_mul_transpose_eq_one hU
  -- Upper bound: ‖Uᵀ · X · U‖ ≤ ‖Uᵀ‖ · ‖X‖ · ‖U‖ = ‖X‖
  have h_le : ‖Uᵀ * X * U‖ ≤ ‖X‖ := by
    have := l2_opNorm_ortho_conj_le U X
    rw [hUT_norm, hU_norm] at this
    linarith
  -- Lower bound: ‖X‖ = ‖U · (Uᵀ · X · U) · Uᵀ‖ ≤ ‖Uᵀ · X · U‖
  have h_ge : ‖X‖ ≤ ‖Uᵀ * X * U‖ := by
    have hX_eq : X = U * (Uᵀ * X * U) * Uᵀ := by
      calc X = 1 * X * 1 := by simp
        _ = (U * Uᵀ) * X * (U * Uᵀ) := by rw [hUUT]
        _ = U * (Uᵀ * X * U) * Uᵀ := by noncomm_ring
    calc ‖X‖ = ‖U * (Uᵀ * X * U) * Uᵀ‖ := by rw [← hX_eq]
      _ ≤ ‖U * (Uᵀ * X * U)‖ * ‖Uᵀ‖ := norm_mul_le _ _
      _ ≤ (‖U‖ * ‖Uᵀ * X * U‖) * ‖Uᵀ‖ :=
          mul_le_mul_of_nonneg_right (norm_mul_le _ _) (norm_nonneg _)
      _ = ‖Uᵀ * X * U‖ := by rw [hU_norm, hUT_norm]; ring
  linarith

/-! ## Cyclic Frobenius pairing under orthogonal conjugation -/

/-- **Cyclic Frobenius identity**: `tr(Xᵀ · U · Y · Uᵀ) = tr((Uᵀ · X · U)ᵀ · Y)`.
    Pure trace-cyclic manipulation; no norm structure needed. -/
theorem trace_conj_frobenius_identity
    (U X Y : Matrix n n ℝ) :
    trace (Xᵀ * U * Y * Uᵀ) = trace ((Uᵀ * X * U)ᵀ * Y) := by
  have h_tr : (Uᵀ * X * U)ᵀ = Uᵀ * Xᵀ * U := by
    simp [Matrix.transpose_mul, Matrix.transpose_transpose, mul_assoc]
  rw [h_tr]
  -- Goal: tr(Xᵀ · U · Y · Uᵀ) = tr(Uᵀ · Xᵀ · U · Y)
  -- Use trace_mul_cycle: tr(A · B · C) = tr(C · A · B)
  rw [show Xᵀ * U * Y * Uᵀ = (Xᵀ * U) * Y * Uᵀ from by noncomm_ring,
      Matrix.trace_mul_cycle (Xᵀ * U) Y Uᵀ,
      show Uᵀ * (Xᵀ * U) * Y = Uᵀ * Xᵀ * U * Y from by noncomm_ring]

/-! ## Hermitian Muon Frank–Wolfe (upper bound) -/

/-- **Hermitian Muon FW upper bound.** For any Hermitian `A`, any `X`
    with `‖X‖_op ≤ 1`, and the spectral decomposition
    `A = U · diag(λ) · Uᵀ`, the Frobenius pairing is bounded by the
    sum of absolute eigenvalues:

        ⟨X, A⟩_F ≤ ‖X‖_op · ∑_i |λ_i|.

    Proof: substitute the spectral decomposition, use the cyclic
    trace identity to reduce to a diagonal inner product with
    `Y := UᵀXU` (which satisfies `‖Y‖_op = ‖X‖_op`), then apply the
    diagonal Muon FW upper bound. -/
theorem hermitian_muon_fw_upper_bound [Nonempty n]
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1)
    (d : n → ℝ) (X : Matrix n n ℝ) (hX : ‖X‖ ≤ 1) :
    trace (Xᵀ * (U * diagonal d * Uᵀ)) ≤ diagNuclearNorm d := by
  -- Rewrite (Uᵀ X U)ᵀ · D under trace
  have h_cycle : trace (Xᵀ * (U * diagonal d * Uᵀ))
               = trace ((Uᵀ * X * U)ᵀ * diagonal d) := by
    rw [show Xᵀ * (U * diagonal d * Uᵀ) = Xᵀ * U * diagonal d * Uᵀ from by
      noncomm_ring]
    exact trace_conj_frobenius_identity U X (diagonal d)
  rw [h_cycle]
  -- Apply diagonal upper bound to Y = Uᵀ X U
  set Y : Matrix n n ℝ := Uᵀ * X * U
  have hY_opNorm : ‖Y‖ ≤ 1 := by
    show ‖Uᵀ * X * U‖ ≤ 1
    rw [l2_opNorm_ortho_conj hU X]
    exact hX
  exact muon_fw_diagonal_upper_bound d Y hY_opNorm

/-! ## Hermitian Muon Frank–Wolfe (attainment) -/

/-- **Hermitian polar factor (msign) via spectral decomposition.**
    Given a spectral decomposition `A = U · diag(λ) · Uᵀ`, define
    `msign A := U · msignDiag(λ) · Uᵀ`. This has operator norm ≤ 1
    (unchanged by orthogonal conjugation) and attains the Frobenius
    pairing `∑ |λᵢ| = ‖A‖_*`. -/
noncomputable def msignHermitian
    (U : Matrix n n ℝ) (d : n → ℝ) : Matrix n n ℝ :=
  U * msignDiag d * Uᵀ

/-- `msignHermitian U d` has operator norm ≤ 1 under orthogonal `U`. -/
theorem msignHermitian_opNorm_le_one [Nonempty n]
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1) (d : n → ℝ) :
    ‖msignHermitian U d‖ ≤ 1 := by
  unfold msignHermitian
  -- ‖U · msignDiag d · Uᵀ‖ = ‖msignDiag d‖ (by the two-sided orthogonal invariance)
  -- We need the symmetric version: ‖U · X · Uᵀ‖ = ‖X‖.
  -- This is l2_opNorm_ortho_conj applied with U↔Uᵀ roles swapped — but our
  -- lemma is stated for Uᵀ · X · U. We can reuse it using that Uᵀᵀ = U.
  have hUT : (Uᵀ)ᵀ * Uᵀ = 1 := by
    rw [Matrix.transpose_transpose]
    exact ortho_mul_transpose_eq_one hU
  have := l2_opNorm_ortho_conj (U := Uᵀ) hUT (msignDiag d)
  rw [Matrix.transpose_transpose] at this
  rw [this]
  exact msignDiag_opNorm_le_one d

/-- **Attainment at `msignHermitian U d`**: the Frobenius pairing with
    `A = U · diag(d) · Uᵀ` equals the diagonal nuclear norm `∑ |dᵢ|`. -/
theorem hermitian_muon_fw_attained
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1) (d : n → ℝ) :
    trace ((msignHermitian U d)ᵀ * (U * diagonal d * Uᵀ)) = diagNuclearNorm d := by
  unfold msignHermitian
  -- Use cyclic identity to reduce to diagonal case.
  -- Let M := msignDiag d. Then msignHermitian = U · M · Uᵀ.
  -- (U · M · Uᵀ)ᵀ · (U · D · Uᵀ) = U · Mᵀ · Uᵀ · U · D · Uᵀ
  --                              = U · Mᵀ · D · Uᵀ   (using Uᵀ · U = 1)
  -- tr(U · Mᵀ · D · Uᵀ) = tr(Mᵀ · D · Uᵀ · U) = tr(Mᵀ · D)  (cyclic + Uᵀ·U=1)
  have h_transpose : (U * msignDiag d * Uᵀ)ᵀ = U * (msignDiag d)ᵀ * Uᵀ := by
    simp [Matrix.transpose_mul, Matrix.transpose_transpose, mul_assoc]
  rw [h_transpose]
  have h_product :
      U * (msignDiag d)ᵀ * Uᵀ * (U * diagonal d * Uᵀ) =
      U * ((msignDiag d)ᵀ * diagonal d) * Uᵀ := by
    calc U * (msignDiag d)ᵀ * Uᵀ * (U * diagonal d * Uᵀ)
        = U * (msignDiag d)ᵀ * (Uᵀ * U) * diagonal d * Uᵀ := by noncomm_ring
      _ = U * (msignDiag d)ᵀ * 1 * diagonal d * Uᵀ := by rw [hU]
      _ = U * ((msignDiag d)ᵀ * diagonal d) * Uᵀ := by noncomm_ring
  rw [h_product]
  -- tr(U · M · Uᵀ) = tr(M · Uᵀ · U) = tr(M)  (for M := (msignDiag d)ᵀ · diag d)
  rw [Matrix.trace_mul_cycle, hU, one_mul]
  exact muon_fw_diagonal_attained d

/-- **Hermitian Muon Frank–Wolfe (full theorem).** For any Hermitian
    `A : Matrix n n ℝ` with spectral decomposition `A = U · diag(d) · Uᵀ`:

    * `⟨X, A⟩_F ≤ ∑ |dᵢ|` for all `‖X‖_op ≤ 1`, and
    * the equality is attained at `X = U · msignDiag(d) · Uᵀ`, which
      has operator norm ≤ 1.

    The diagonal reduction `muon_fw_diagonal` is the combinatorial
    heart; the spectral theorem + orthogonal-invariance lift it to
    the full Hermitian case. -/
theorem hermitian_muon_fw [Nonempty n]
    {U : Matrix n n ℝ} (hU : Uᵀ * U = 1) (d : n → ℝ) :
    (∀ X : Matrix n n ℝ, ‖X‖ ≤ 1 →
      trace (Xᵀ * (U * diagonal d * Uᵀ)) ≤ diagNuclearNorm d) ∧
    trace ((msignHermitian U d)ᵀ * (U * diagonal d * Uᵀ)) = diagNuclearNorm d ∧
    ‖msignHermitian U d‖ ≤ 1 :=
  ⟨hermitian_muon_fw_upper_bound hU d,
   hermitian_muon_fw_attained hU d,
   msignHermitian_opNorm_le_one hU d⟩

/-! ## Bridge to `Matrix.IsHermitian` (any Hermitian A)

    For a real Hermitian matrix `A : Matrix n n ℝ` with `A.IsHermitian`,
    the spectral theorem gives a concrete orthogonal `U` and eigenvalue
    vector `d := A.eigenvalues` such that `A = U · diag(d) · Uᵀ`. We
    bridge to our existing `hermitian_muon_fw` by extracting `U` and `d`.
-/

/-- **Orthogonality of `eigenvectorUnitary` for real Hermitian.**
    For a real Hermitian matrix `A`, the spectral-theorem unitary
    satisfies `Uᵀ · U = 1`. (For real matrices, `star = transpose`,
    so `star U · U = 1` from the unitary property specializes.) -/
theorem eigenvectorUnitary_transpose_mul_self
    {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    (hA.eigenvectorUnitary : Matrix n n ℝ)ᵀ *
      (hA.eigenvectorUnitary : Matrix n n ℝ) = 1 := by
  -- Unitary property: star U * U = 1.
  have hstar : star (hA.eigenvectorUnitary : Matrix n n ℝ) *
      (hA.eigenvectorUnitary : Matrix n n ℝ) = 1 :=
    (Matrix.mem_unitaryGroup_iff'.mp hA.eigenvectorUnitary.2)
  -- For real matrices, star = transpose.
  have h_star_eq : star (hA.eigenvectorUnitary : Matrix n n ℝ) =
                   (hA.eigenvectorUnitary : Matrix n n ℝ)ᵀ := by
    ext i j
    simp [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_apply,
          RCLike.star_def]
  rw [← h_star_eq]
  exact hstar

/-- **Real Hermitian spectral decomposition.** For a real Hermitian
    matrix `A`, the spectral theorem gives a concrete orthogonal
    factorization `A = U · diag(λ) · Uᵀ` with `U := hA.eigenvectorUnitary`
    and `λ := hA.eigenvalues`.

    This is `Matrix.IsHermitian.spectral_theorem` unfolded:
    `conjStarAlgAut ℝ _ U x = U * x * (star U)`, and for real
    matrices `star U = Uᵀ`, and `RCLike.ofReal = id` on ℝ. -/
theorem real_hermitian_spectral_decomp
    {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    A = (hA.eigenvectorUnitary : Matrix n n ℝ) * diagonal hA.eigenvalues *
        ((hA.eigenvectorUnitary : Matrix n n ℝ))ᵀ := by
  have h := hA.spectral_theorem
  rw [Unitary.conjStarAlgAut_apply] at h
  -- h : A = U * diag(ofReal ∘ eigenvalues) * star U
  have h_ofReal : (RCLike.ofReal (K := ℝ) ∘ hA.eigenvalues) = hA.eigenvalues := by
    funext i; simp
  rw [h_ofReal] at h
  have h_star : (star (hA.eigenvectorUnitary : Matrix n n ℝ)) =
                (hA.eigenvectorUnitary : Matrix n n ℝ)ᵀ := by
    ext i j
    simp [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_apply,
          RCLike.star_def]
  rw [h_star] at h
  exact h

/-- **Full Hermitian Muon FW** (direct form for any real Hermitian `A`).
    For any real Hermitian matrix `A`, the Muon LMO statement holds:
    the polar/sign factor `U · msignDiag(λ) · Uᵀ` (where `U, λ` come
    from the spectral decomposition of `A`) has operator norm ≤ 1 and
    attains the Frobenius pairing maximum `∑ |λᵢ|`. -/
theorem hermitian_muon_fw_of_isHermitian [Nonempty n]
    {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    let U : Matrix n n ℝ := hA.eigenvectorUnitary
    let d : n → ℝ := hA.eigenvalues
    (∀ X : Matrix n n ℝ, ‖X‖ ≤ 1 → trace (Xᵀ * A) ≤ diagNuclearNorm d) ∧
    trace ((msignHermitian U d)ᵀ * A) = diagNuclearNorm d ∧
    ‖msignHermitian U d‖ ≤ 1 := by
  intro U d
  -- Rewrite A using the spectral decomposition, then apply hermitian_muon_fw.
  have hA_decomp : A = U * diagonal d * Uᵀ :=
    real_hermitian_spectral_decomp hA
  have hU_ortho : Uᵀ * U = 1 :=
    eigenvectorUnitary_transpose_mul_self hA
  rw [hA_decomp]
  exact hermitian_muon_fw hU_ortho d

/-! ## Nuclear norm = sum of |eigenvalues| (for Hermitian A) -/

/-- **Nuclear norm of a Hermitian matrix** = sum of absolute eigenvalues.
    For general matrices, nuclear norm = sum of singular values; for
    Hermitian matrices, singular values equal absolute values of
    eigenvalues (|eigvals|). -/
noncomputable def hermitianNuclearNorm
    {A : Matrix n n ℝ} (hA : A.IsHermitian) : ℝ :=
  diagNuclearNorm hA.eigenvalues

/-- **Muon Frank-Wolfe equality** for Hermitian A: there exists an
    `X*` with `‖X*‖_op ≤ 1` attaining the nuclear-norm bound
    `⟨X*, A⟩_F = ‖A‖_*`, and no other `X` with `‖X‖_op ≤ 1` exceeds
    this value.

    This is the "existence of argmax" version of the Muon LMO claim:
    the supremum of `⟨X, A⟩_F` over the operator ball is a *maximum*,
    achieved at the polar factor. -/
theorem hermitian_muon_fw_has_argmax [Nonempty n]
    {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    ∃ X : Matrix n n ℝ, ‖X‖ ≤ 1 ∧
      trace (Xᵀ * A) = hermitianNuclearNorm hA ∧
      ∀ Y : Matrix n n ℝ, ‖Y‖ ≤ 1 →
        trace (Yᵀ * A) ≤ hermitianNuclearNorm hA := by
  unfold hermitianNuclearNorm
  obtain ⟨hub, hattain, hopnorm⟩ := hermitian_muon_fw_of_isHermitian hA
  exact ⟨msignHermitian hA.eigenvectorUnitary hA.eigenvalues,
         hopnorm, hattain, hub⟩
