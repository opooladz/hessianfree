/-
  # Equivariance is a family choice
  # ──────────────────────────────────────────────────────────────────────
  Algebra behind the post "Symmetry-Compatible Optimizers Are a PSGD Family
  Choice" (Lau & Su, arXiv:2605.18106).

  The paper asks an update map to commute with a symmetry group acting on
  the weight block.  Inside PSGD that requirement is a statement about the
  *family* the preconditioner is fitted over:

  1. `whitening_criterion_orthogonal_invariant`: the point-mass whitening
     criterion `xᵀ P x + tr P⁻¹` is invariant under the orthogonal transport
     `(P, x) ↦ (T P Tᵀ, T x)`.
  2. `minimizer_transports_on_invariant_family`: if a family `F` is closed
     under that transport, a minimizer over `F` at `x` transports to a
     minimizer over `F` at `T x`.  Hence the fitted update `P⋆(x) x` is
     `T`-equivariant: `T P⋆ Tᵀ (T x) = T (P⋆ x)`.
  3. `hybrid_kronecker_composition`: the row-scaling stage `I ⊗ A` and the
     right-spectral stage `B ⊗ I` compose (in either order) to the single
     Kronecker operator `B ⊗ A`, which is positive definite when both
     factors are — the paper's hybrid update is one two-sided Kronecker
     PSGD action.
  4. `diagonal_stays_diagonal_under_permutation` and
     `diagonal_not_preserved_by_rotation`: conjugating a diagonal matrix by
     a permutation keeps it diagonal; a rational rotation does not.  This
     is why the row-diagonal family's symmetry group is a permutation
     group, not the orthogonal group.

  Nothing here formalises the paper's Theorem 3.7, the polar map, Li's
  online flow, or any convergence statement.
-/
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Data.Real.Basic
import PsgdProofs.KroneckerPD

open Matrix

variable {d m p : Type*}
  [DecidableEq d] [Fintype d] [DecidableEq m] [Fintype m] [DecidableEq p] [Fintype p]

/- ──────────────────────────────────────────────────────────────────────
   Part 1: the point-mass whitening criterion and its orthogonal invariance
   ────────────────────────────────────────────────────────────────────── -/

/-- Li's whitening criterion with the expectation replaced by a point mass
    at the vectorised signal `x` (a column matrix): `xᵀ P x + tr P⁻¹`. -/
noncomputable def pointMassCriterion (P : Matrix d d ℝ) (x : Matrix d Unit ℝ) : ℝ :=
  trace (xᵀ * P * x) + trace P⁻¹

/-- For orthogonal `T` (`Tᵀ T = 1`, hence also `T Tᵀ = 1`), the inverse of the
    transported preconditioner is the transported inverse. -/
theorem inv_conj_orthogonal (P T : Matrix d d ℝ) (hT : Tᵀ * T = 1) :
    (T * P * Tᵀ)⁻¹ = T * P⁻¹ * Tᵀ := by
  have hT' : T * Tᵀ = 1 := mul_eq_one_comm.mp hT
  have hTinv : T⁻¹ = Tᵀ := inv_eq_left_inv hT
  have hTtinv : Tᵀ⁻¹ = T := inv_eq_left_inv hT'
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, hTinv, hTtinv, Matrix.mul_assoc]

/-- **The criterion is invariant under orthogonal transport.**
    `c(T P Tᵀ; T x) = c(P; x)` whenever `Tᵀ T = 1`.  This is the reason the
    paper's symmetry groups are orthogonal or permutation groups: the pinned
    probe covariance `I` is invariant under exactly those transports. -/
theorem whitening_criterion_orthogonal_invariant
    (P T : Matrix d d ℝ) (x : Matrix d Unit ℝ) (hT : Tᵀ * T = 1) :
    pointMassCriterion (T * P * Tᵀ) (T * x) = pointMassCriterion P x := by
  unfold pointMassCriterion
  have hT' : T * Tᵀ = 1 := mul_eq_one_comm.mp hT
  have e1 : (T * x)ᵀ * (T * P * Tᵀ) * (T * x) = xᵀ * P * x := by
    rw [transpose_mul]
    calc xᵀ * Tᵀ * (T * P * Tᵀ) * (T * x)
        = xᵀ * ((Tᵀ * T) * P * (Tᵀ * T)) * x := by
          simp only [Matrix.mul_assoc]
      _ = xᵀ * P * x := by rw [hT, Matrix.one_mul, Matrix.mul_one]
  have e2 : trace (T * P * Tᵀ)⁻¹ = trace P⁻¹ := by
    rw [inv_conj_orthogonal P T hT, trace_mul_comm, ← Matrix.mul_assoc, hT, Matrix.one_mul]
  rw [e1, e2]

/- ──────────────────────────────────────────────────────────────────────
   Part 2: minimisers over an invariant family transport
   ────────────────────────────────────────────────────────────────────── -/

/-- A family `F` of candidate preconditioners is `T`-invariant when it is
    closed under conjugation by `T` and by `Tᵀ`. -/
def IsConjInvariant (F : Set (Matrix d d ℝ)) (T : Matrix d d ℝ) : Prop :=
  (∀ P ∈ F, T * P * Tᵀ ∈ F) ∧ (∀ P ∈ F, Tᵀ * P * T ∈ F)

/-- **Minimisers transport on an invariant family.**  If `P⋆ ∈ F` minimises
    the criterion at `x` over `F`, then `T P⋆ Tᵀ` minimises it at `T x`
    over `F`.  Only the criterion invariance and the family invariance
    are used, so the statement is agnostic about uniqueness. -/
theorem minimizer_transports_on_invariant_family
    (F : Set (Matrix d d ℝ)) (T : Matrix d d ℝ) (hT : Tᵀ * T = 1)
    (hF : IsConjInvariant F T)
    (x : Matrix d Unit ℝ) (Pstar : Matrix d d ℝ) (hmem : Pstar ∈ F)
    (hmin : ∀ Q ∈ F, pointMassCriterion Pstar x ≤ pointMassCriterion Q x) :
    T * Pstar * Tᵀ ∈ F ∧
      ∀ Q ∈ F, pointMassCriterion (T * Pstar * Tᵀ) (T * x)
        ≤ pointMassCriterion Q (T * x) := by
  have hT' : T * Tᵀ = 1 := mul_eq_one_comm.mp hT
  refine ⟨hF.1 Pstar hmem, fun Q hQ => ?_⟩
  -- pull Q back to the reference frame: Q = T (Tᵀ Q T) Tᵀ
  have hback : Q = T * (Tᵀ * Q * T) * Tᵀ := by
    calc Q = (T * Tᵀ) * Q * (T * Tᵀ) := by rw [hT', Matrix.one_mul, Matrix.mul_one]
      _ = T * (Tᵀ * Q * T) * Tᵀ := by simp only [Matrix.mul_assoc]
  have hQback : Tᵀ * Q * T ∈ F := hF.2 Q hQ
  calc pointMassCriterion (T * Pstar * Tᵀ) (T * x)
      = pointMassCriterion Pstar x := whitening_criterion_orthogonal_invariant Pstar T x hT
    _ ≤ pointMassCriterion (Tᵀ * Q * T) x := hmin _ hQback
    _ = pointMassCriterion (T * (Tᵀ * Q * T) * Tᵀ) (T * x) :=
        (whitening_criterion_orthogonal_invariant (Tᵀ * Q * T) T x hT).symm
    _ = pointMassCriterion Q (T * x) := by rw [← hback]

/-- **Equivariance of the applied update.**  Applying the transported
    preconditioner to the transported signal transports the step. -/
theorem transported_update_is_equivariant
    (P T : Matrix d d ℝ) (x : Matrix d Unit ℝ) (hT : Tᵀ * T = 1) :
    (T * P * Tᵀ) * (T * x) = T * (P * x) := by
  calc (T * P * Tᵀ) * (T * x) = T * P * ((Tᵀ * T) * x) := by simp only [Matrix.mul_assoc]
    _ = T * (P * x) := by rw [hT, Matrix.one_mul, Matrix.mul_assoc]

/- ──────────────────────────────────────────────────────────────────────
   Part 3: the hybrid update is one Kronecker operator
   ────────────────────────────────────────────────────────────────────── -/

/-- **Row scaling and right-spectral scaling compose to `B ⊗ A`.**
    In column-major vectorisation the row stage is `I ⊗ A` and the right
    stage is `B ⊗ I`; the mixed-product rule collapses either order to the
    single two-sided Kronecker preconditioner `B ⊗ A`. -/
theorem hybrid_kronecker_composition (A : Matrix m m ℝ) (B : Matrix p p ℝ) :
    kroneckerMap (· * ·) B (1 : Matrix m m ℝ) * kroneckerMap (· * ·) (1 : Matrix p p ℝ) A
      = kroneckerMap (· * ·) B A ∧
    kroneckerMap (· * ·) (1 : Matrix p p ℝ) A * kroneckerMap (· * ·) B (1 : Matrix m m ℝ)
      = kroneckerMap (· * ·) B A := by
  constructor
  · rw [← Matrix.mul_kronecker_mul, Matrix.mul_one, Matrix.one_mul]
  · rw [← Matrix.mul_kronecker_mul, Matrix.mul_one, Matrix.one_mul]

/-- **The hybrid operator is positive definite when both factors are.**
    With `A = Diag(η(·)) ≻ 0` and `B = (ZᵀZ + εI)^{-1/2} ≻ 0`, this is the
    PSGD-form certificate for either hybrid order. -/
theorem hybrid_kronecker_posDef {A : Matrix m m ℝ} {B : Matrix p p ℝ}
    (hA : A.PosDef) (hB : B.PosDef) :
    (kroneckerMap (· * ·) B A).PosDef :=
  kronecker_posDef hB hA

/- ──────────────────────────────────────────────────────────────────────
   Part 4: why the row-diagonal family's group is a permutation group
   ────────────────────────────────────────────────────────────────────── -/

omit [Fintype d] in
/-- **Permutations preserve the diagonal family.**  Reindexing a diagonal
    matrix by a permutation `σ` on both sides is again diagonal: the
    conjugate of `diagonal a` by the permutation matrix of `σ` is
    `diagonal (a ∘ σ)`. -/
theorem diagonal_stays_diagonal_under_permutation (a : d → ℝ) (σ : Equiv.Perm d) :
    (Matrix.diagonal a).submatrix σ σ = Matrix.diagonal (a ∘ σ) :=
  Matrix.submatrix_diagonal_equiv a σ

/-- The rational rotation `R = [[3/5, −4/5], [4/5, 3/5]]`. -/
def rot35 : Matrix (Fin 2) (Fin 2) ℚ := !![3/5, -4/5; 4/5, 3/5]

/-- `rot35` is orthogonal: `Rᵀ R = 1`. -/
theorem rot35_orthogonal : rot35ᵀ * rot35 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rot35, Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply] <;> norm_num

/-- **A rotation does not preserve the diagonal family.**  Conjugating
    `diag(1, 0)` by `rot35` produces the off-diagonal entry `12/25 ≠ 0`.
    Hence the largest orthogonal subgroup preserving `{I ⊗ Diag}` is a
    (signed) permutation group, matching the paper's left-permutation
    symmetry for row-diagonal (RowNormM-type) updates. -/
theorem diagonal_not_preserved_by_rotation :
    (rot35 * Matrix.diagonal (![1, 0] : Fin 2 → ℚ) * rot35ᵀ) 0 1 = 12 / 25 := by
  simp [rot35, Matrix.mul_apply, Fin.sum_univ_two, Matrix.vecMul_diagonal, Matrix.transpose_apply]
  norm_num
