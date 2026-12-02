/-
  # Matrix absolute value and singular values (via CFC)
  # ────────────────────────────────────────────────────
  #
  # For any real matrix `A`, its "absolute value" is
  #
  #       |A| := √(AᵀA)
  #
  # a positive semidefinite Hermitian matrix whose eigenvalues are
  # the **singular values** of `A`. Using Mathlib's
  # `MatrixOrder + CFC.sqrt`, this is well-defined for any square
  # real matrix (no SVD needed).
  #
  # The nuclear norm of `A` is then `‖A‖_* := tr(|A|)`, and the
  # Muon Frank-Wolfe direction (polar factor) is `A · |A|⁻¹` for
  # invertible A. These are the foundations for extending our
  # Hermitian Muon FW to general (non-Hermitian) real matrices.
-/
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic

open Matrix
open scoped MatrixOrder

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- **Matrix absolute value** `|A| := √(AᵀA)` for any real matrix `A`.
    The `conjTranspose` is `Aᵀ` over ℝ. -/
noncomputable def matrixAbs (A : Matrix n n ℝ) : Matrix n n ℝ :=
  CFC.sqrt (Aᴴ * A)

/-- **`|A|² = AᵀA`** by the CFC square root property applied to the
    PSD matrix `AᵀA`. -/
theorem matrixAbs_sq (A : Matrix n n ℝ) :
    matrixAbs A * matrixAbs A = Aᴴ * A := by
  unfold matrixAbs
  exact CFC.sqrt_mul_sqrt_self (Aᴴ * A) (posSemidef_conjTranspose_mul_self A).nonneg

/-- **`|A|` is nonnegative in the matrix order.** -/
theorem matrixAbs_nonneg (A : Matrix n n ℝ) : 0 ≤ matrixAbs A :=
  CFC.sqrt_nonneg _

/-- **`|A|` is positive semidefinite.** Combining nonnegativity in the
    matrix order with Hermitian structure (`AᵀA` is Hermitian, and
    CFC preserves Hermitian). -/
theorem matrixAbs_posSemidef (A : Matrix n n ℝ) :
    (matrixAbs A).PosSemidef :=
  Matrix.nonneg_iff_posSemidef.mp (matrixAbs_nonneg A)

/-- **`|A|` is Hermitian.** Follows from `PosSemidef ⇒ IsHermitian`. -/
theorem matrixAbs_isHermitian (A : Matrix n n ℝ) :
    (matrixAbs A).IsHermitian :=
  (matrixAbs_posSemidef A).1

/-- **For Hermitian A, `AᴴA = A²`**, so `|A|` relates to `A` by the
    spectral theorem / functional calculus on `A²`. -/
theorem matrixAbs_sq_of_hermitian
    {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    matrixAbs A * matrixAbs A = A * A := by
  rw [matrixAbs_sq, hA]

/-! ## Polar decomposition for invertible matrices

    For an invertible real matrix `A`, define
    `polarFactor A := A * (|A|)⁻¹`.
    Then:
      * `polarFactor A` is orthogonal (`polarᵀ · polar = I`)
      * `A = polarFactor A * |A|` (polar decomposition)
      * `polarFactor A` is invertible

    This is the (SVD-free) definition of the **matrix sign** / polar
    factor, the analog of `msign(G) = UVᵀ` from Muon. -/

/-- **`AᴴA` is `PosDef` when `A` is invertible.** Equivalent characterization
    of PD matrices as `Bᴴ · B` for invertible `B`. -/
theorem posDef_conjTranspose_mul_self_of_isUnit
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    (Aᴴ * A).PosDef :=
  posDef_iff_eq_conjTranspose_mul_self.mpr ⟨A, hA, rfl⟩

/-- **`|A|` is `PosDef` when `A` is invertible.** Taking sqrt of a PD
    matrix preserves positive-definiteness. -/
theorem matrixAbs_posDef_of_invertible
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    (matrixAbs A).PosDef :=
  (posDef_conjTranspose_mul_self_of_isUnit hA).isStrictlyPositive.sqrt.posDef

/-- **`|A|` is invertible when `A` is invertible.** -/
theorem matrixAbs_isUnit_of_invertible
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    IsUnit (matrixAbs A) :=
  (matrixAbs_posDef_of_invertible hA).isUnit

/-- **Polar factor** `polarFactor A := A · (|A|)⁻¹` for invertible A. -/
noncomputable def polarFactor (A : Matrix n n ℝ) : Matrix n n ℝ :=
  A * (matrixAbs A)⁻¹

/-- **Polar decomposition**: `A = polarFactor(A) · |A|` for invertible A. -/
theorem polar_decomp
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    A = polarFactor A * matrixAbs A := by
  unfold polarFactor
  have h_inv : (matrixAbs A)⁻¹ * matrixAbs A = 1 :=
    Matrix.nonsing_inv_mul _
      ((Matrix.isUnit_iff_isUnit_det _).mp (matrixAbs_isUnit_of_invertible hA))
  calc A = A * 1 := by rw [mul_one]
    _ = A * ((matrixAbs A)⁻¹ * matrixAbs A) := by rw [h_inv]
    _ = A * (matrixAbs A)⁻¹ * matrixAbs A := by rw [Matrix.mul_assoc]

/-- **Transpose of `polarFactor`** for invertible A: `polarFactor(A)ᵀ = |A|⁻¹ · Aᵀ`.
    Uses that `|A|` is symmetric (Hermitian over ℝ) and that `(B⁻¹)ᵀ = (Bᵀ)⁻¹ = B⁻¹`. -/
theorem polarFactor_transpose
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    (polarFactor A)ᵀ = (matrixAbs A)⁻¹ * Aᵀ := by
  unfold polarFactor
  rw [Matrix.transpose_mul, Matrix.transpose_nonsing_inv]
  -- Goal: (matrixAbs A)ᵀ⁻¹ * Aᵀ = (matrixAbs A)⁻¹ * Aᵀ
  -- Uses (matrixAbs A)ᵀ = matrixAbs A (Hermitian for real)
  congr 1
  rw [show (matrixAbs A)ᵀ = matrixAbs A from ?_]
  · ext i j
    have := matrixAbs_isHermitian A
    simp [Matrix.IsHermitian, Matrix.conjTranspose_apply, RCLike.star_def] at this
    exact this.symm ▸ rfl

/-- **`polarFactor A` is orthogonal** for invertible A:
    `(polarFactor A)ᵀ · polarFactor A = I`.

    Proof: `|A|⁻¹ · Aᵀ · A · |A|⁻¹ = |A|⁻¹ · |A|² · |A|⁻¹ = I`
    using `|A|² = AᵀA` and `|A|⁻¹ · |A| = I`. -/
theorem polarFactor_ortho
    {A : Matrix n n ℝ} (hA : IsUnit A) :
    (polarFactor A)ᵀ * polarFactor A = 1 := by
  rw [polarFactor_transpose hA]
  unfold polarFactor
  -- Goal: (|A|⁻¹ · Aᵀ) · (A · |A|⁻¹) = I
  have h_abs_det : IsUnit (matrixAbs A).det :=
    (Matrix.isUnit_iff_isUnit_det _).mp (matrixAbs_isUnit_of_invertible hA)
  have h_abs_inv_l : (matrixAbs A)⁻¹ * matrixAbs A = 1 :=
    Matrix.nonsing_inv_mul _ h_abs_det
  have h_abs_inv_r : matrixAbs A * (matrixAbs A)⁻¹ = 1 :=
    Matrix.mul_nonsing_inv _ h_abs_det
  -- For real matrix, Aᴴ = Aᵀ, so matrixAbs_sq gives |A| * |A| = Aᵀ · A
  have h_AH_eq_AT : Aᴴ = Aᵀ := by
    ext i j
    simp [Matrix.conjTranspose_apply, RCLike.star_def]
  have h_abs_sq : matrixAbs A * matrixAbs A = Aᵀ * A := by
    rw [matrixAbs_sq, h_AH_eq_AT]
  calc (matrixAbs A)⁻¹ * Aᵀ * (A * (matrixAbs A)⁻¹)
      = (matrixAbs A)⁻¹ * (Aᵀ * A) * (matrixAbs A)⁻¹ := by noncomm_ring
    _ = (matrixAbs A)⁻¹ * (matrixAbs A * matrixAbs A) * (matrixAbs A)⁻¹ := by
        rw [h_abs_sq]
    _ = ((matrixAbs A)⁻¹ * matrixAbs A) * (matrixAbs A * (matrixAbs A)⁻¹) := by
        noncomm_ring
    _ = 1 * 1 := by rw [h_abs_inv_l, h_abs_inv_r]
    _ = 1 := mul_one _
