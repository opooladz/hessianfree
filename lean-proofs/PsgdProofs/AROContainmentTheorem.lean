/-
  # ARO is PSGD: the full containment theorem
  # ──────────────────────────────────────────
  #
  # Theorem: any ARO base rule `f` with positive linear representation
  # `D_f` (i.e., `vec(f(X)) = D_f · vec(X)` with `D_f ≻ 0`) produces an
  # update that coincides with a PSGD update using the specific
  # preconditioner `P = (I ⊗ R) D_f (I ⊗ Rᵀ)`.
  #
  # The key step — and the one that was previously blocked — is the
  # Kronecker–vec identity `vec(A X B) = (Bᵀ ⊗ A) vec(X)`. Mathlib
  # provides this as `Matrix.kronecker_mulVec_vec`.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.Vec
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Data.Real.Basic

open Matrix

variable {m n : Type*} [DecidableEq m] [DecidableEq n] [Fintype m] [Fintype n]

/-! ## Core identity: vec(R · X) = (I ⊗ R) · vec(X) -/

/-- **`vec(R X) = (I ⊗ R) vec(X)`.** Specialization of Mathlib's
    Kronecker-vec identity to the one-sided case `B = I`. -/
theorem vec_leftMul (R : Matrix m m ℝ) (X : Matrix m n ℝ) :
    (kroneckerMap (· * ·) (1 : Matrix n n ℝ) R) *ᵥ X.vec = (R * X).vec := by
  -- Mathlib: (B ⊗ₖ A) *ᵥ vec X = vec (A * X * Bᵀ)
  -- Setting B = I, A = R: (I ⊗ₖ R) *ᵥ vec X = vec (R * X * Iᵀ) = vec (R * X)
  have h : kroneckerMap (· * ·) (1 : Matrix n n ℝ) R *ᵥ X.vec =
           (R * X * (1 : Matrix n n ℝ)ᵀ).vec :=
    Matrix.kronecker_mulVec_vec R X 1
  rw [h, transpose_one]
  congr 1
  exact Matrix.mul_one _

/-- **`vec(Rᵀ · M) = (I ⊗ Rᵀ) vec(M)`.** -/
theorem vec_leftMul_transpose (R : Matrix m m ℝ) (M : Matrix m n ℝ) :
    (kroneckerMap (· * ·) (1 : Matrix n n ℝ) Rᵀ) *ᵥ M.vec = (Rᵀ * M).vec :=
  vec_leftMul Rᵀ M

/-! ## The ARO containment theorem (main result) -/

/-- **ARO-as-PSGD: full containment theorem.**
    Suppose an ARO base rule `f : Matrix m n ℝ → Matrix m n ℝ` admits a
    *positive linear representation* on `vec`-space:
    `vec (f X) = D · vec X`.
    Then for any rotation `R : Matrix m m ℝ` the ARO update
    `M ↦ R · f(Rᵀ · M)` coincides with a single left-multiplication by
    the PSGD preconditioner `P = (I ⊗ R) · D · (I ⊗ Rᵀ)` on `vec M`.

    I.e.:
    `vec (R · f (Rᵀ · M)) = ((I ⊗ R) · D · (I ⊗ Rᵀ)) · vec M`.

    This is the precise sense in which "ARO is a special case of
    PSGD" (Lie group `SO(m)`, single-sided). -/
theorem aro_is_psgd_vec
    (R : Matrix m m ℝ) (D : Matrix (n × m) (n × m) ℝ)
    (f : Matrix m n ℝ → Matrix m n ℝ)
    (hf : ∀ X, (f X).vec = D *ᵥ X.vec)
    (M : Matrix m n ℝ) :
    (R * f (Rᵀ * M)).vec =
    (kroneckerMap (· * ·) (1 : Matrix n n ℝ) R *
     D *
     kroneckerMap (· * ·) (1 : Matrix n n ℝ) Rᵀ) *ᵥ M.vec := by
  -- Step 1: vec(R · f(Rᵀ M)) = (I ⊗ R) · vec(f(Rᵀ M))
  rw [← vec_leftMul R (f (Rᵀ * M))]
  -- Step 2: vec(f(Rᵀ M)) = D · vec(Rᵀ M)
  rw [hf (Rᵀ * M)]
  -- Step 3: vec(Rᵀ M) = (I ⊗ Rᵀ) · vec(M)
  rw [← vec_leftMul_transpose R M]
  -- Combine
  rw [mulVec_mulVec, mulVec_mulVec]

/-! ## The PSGD preconditioner built from an ARO base rule is PD -/

/-- **The PSGD preconditioner built from a positive ARO base rule is
    positive-definite.**
    If `R` is orthogonal and `D` is PosDef, then the PSGD equivalent
    preconditioner `P = (I ⊗ R) · D · (I ⊗ R)ᵀ` is PosDef.

    Together with `aro_is_psgd_vec` above, this completes the full
    ARO-is-PSGD containment: the ARO update equals a *valid* PSGD
    update (positive-definite preconditioner). -/
theorem aro_preconditioner_posDef_vec
    (R : Matrix m m ℝ) (D : Matrix (n × m) (n × m) ℝ)
    (hR : Rᵀ * R = 1) (hD : D.PosDef) :
    let Rbig := kroneckerMap (· * ·) (1 : Matrix n n ℝ) R
    (Rbig * D * Rbigᵀ).PosDef := by
  simp only
  -- (I ⊗ R) is invertible iff R is (kronecker of units is a unit).
  -- Use `PosDef.mul_mul_conjTranspose_same` with vecMul injectivity.
  set Rbig := kroneckerMap (· * ·) (1 : Matrix n n ℝ) R with hRbig
  -- R orthogonal ⇒ det R ≠ 0
  have hR_det : R.det ≠ 0 := by
    intro h
    have := congr_arg det hR
    simp [det_mul, det_transpose, h] at this
  have hRu : IsUnit R := (Matrix.isUnit_iff_isUnit_det R).mpr
    (by rwa [isUnit_iff_ne_zero])
  -- (I ⊗ R) is a unit
  have hRbig_u : IsUnit Rbig := by
    -- det (I ⊗ R) = det(I)^n * det(R)^m = det(R)^m, nonzero since R is a unit
    rw [Matrix.isUnit_iff_isUnit_det]
    rw [hRbig, Matrix.det_kronecker]
    simp only [Matrix.det_one, one_pow, one_mul]
    exact (Matrix.isUnit_iff_isUnit_det R).mp hRu |>.pow _
  rw [show Rbigᵀ = Rbigᴴ from rfl]
  exact PosDef.mul_mul_conjTranspose_same hD
    (vecMul_injective_of_isUnit hRbig_u)
