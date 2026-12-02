/-
  # Orthogonal slowest descent is point-mass whitening
  # ──────────────────────────────────────────────────────────────────────
  Algebra behind the post replying to Su Jianlin's "Shampoo's limit is Muon?"
  (kexue.fm/archives/11917).  Su conjugates a given preconditioner `H_t` by an
  orthogonal `O_t` chosen per step to minimise `‖g_t‖²_{(OᵀHO)⁻¹}`.

  1. `objective_is_pointmass_data_term`: that per-step objective `xᵀ M x`
     (with `M = (OᵀHO)⁻¹` the rotated preconditioner) is the data term
     `tr(M · x xᵀ)` of Li's point-mass whitening criterion.
  2. `rotated_action_is_scalar`, `slowest_descent_step_is_scalar`: at the
     optimum `O x` is an eigenvector of `H⁻¹`, and then the rotated
     preconditioner acts on `x` as that eigenvalue: the "slowest-descent"
     step is a scalar multiple of the gradient (SGD with step `1/λmax(H)`).
  3. `rotated_H2`, `increment_trace_zero`, `increment_has_positive_eigenvalue`:
     the 2×2 witness that `Λ_T` is not invariant under per-step rotation:
     `H = diag(2,1)` rotated by a quarter turn gives the increment matrix
     `OᵀHO − H = diag(−1, 1)`, traceless, with eigenvalue `+1 = λmax − λmin`.
  4. `svd_root_sandwich_is_polar`: given `G = U S Vᵀ` and `D S D = 1`, the
     sandwich `(U D Uᵀ) G (V D Vᵀ)` is `U Vᵀ` — instantaneous Shampoo
     `(GGᵀ)^{-1/4} G (GᵀG)^{-1/4}` is the polar factor, the point-mass corner.

  Nothing here formalises von Neumann's trace inequality, `λmax`, the
  convergence bound, or any statement about a training trajectory; those are
  checked numerically in `verify_slowest_descent_identities.py`.
-/
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Data.Real.Basic
import PsgdProofs.SymmetryFamily

open Matrix

namespace SlowestDescent

variable {d : Type*} [DecidableEq d] [Fintype d]

/- ──────────────────────────────────────────────────────────────────────
   Part 1: the per-step objective is Li's point-mass data term
   ────────────────────────────────────────────────────────────────────── -/

omit [DecidableEq d] in
/-- Su's summand `‖x‖²_M = xᵀ M x` equals `tr(M · x xᵀ)`, the data term of
    Li's whitening criterion `tr(P Σ) + tr P⁻¹` at the point mass `Σ = x xᵀ`. -/
theorem objective_is_pointmass_data_term (M : Matrix d d ℝ) (x : Matrix d Unit ℝ) :
    trace (xᵀ * M * x) = trace (M * (x * xᵀ)) := by
  rw [Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc]

/- ──────────────────────────────────────────────────────────────────────
   Part 2: at the optimum the rotated preconditioner is a scalar on `x`
   ────────────────────────────────────────────────────────────────────── -/

/-- If `O x` is an eigenvector of `M` with eigenvalue `μ` and `Oᵀ O = 1`, then the
    conjugated matrix `Oᵀ M O` acts on `x` as the scalar `μ`. -/
theorem rotated_action_is_scalar (O M : Matrix d d ℝ) (x : Matrix d Unit ℝ) (μ : ℝ)
    (hO : Oᵀ * O = 1) (h : M * (O * x) = μ • (O * x)) :
    Oᵀ * M * O * x = μ • x := by
  calc Oᵀ * M * O * x = Oᵀ * (M * (O * x)) := by simp only [Matrix.mul_assoc]
    _ = Oᵀ * (μ • (O * x)) := by rw [h]
    _ = μ • (Oᵀ * O * x) := by rw [Matrix.mul_smul, Matrix.mul_assoc]
    _ = μ • x := by rw [hO, Matrix.one_mul]

/-- The inverse of the rotated `H` is the rotated inverse (`Oᵀ O = 1`). -/
theorem inv_rotated (H O : Matrix d d ℝ) (hO : Oᵀ * O = 1) :
    (Oᵀ * H * O)⁻¹ = Oᵀ * H⁻¹ * O := by
  have hO' : Oᵀᵀ * Oᵀ = 1 := by
    rw [transpose_transpose]
    exact mul_eq_one_comm.mp hO
  have h := inv_conj_orthogonal H Oᵀ hO'
  simpa [transpose_transpose] using h

/-- **Slowest descent is SGD on the current gradient.**  Su's rotated step is
    `(OᵀHO)⁻¹ x`.  Whenever `O x` is an eigenvector of `H⁻¹` with eigenvalue `μ`
    (at the slowest-descent optimum `μ = 1/λmax(H)`, a fact checked numerically
    in the suite, not here) the step is `μ x`, a scalar multiple of the gradient.
    The preconditioner's eigenvectors are not "washed out": the whole
    preconditioner is. -/
theorem slowest_descent_step_is_scalar (H O : Matrix d d ℝ) (x : Matrix d Unit ℝ) (μ : ℝ)
    (hO : Oᵀ * O = 1) (h : H⁻¹ * (O * x) = μ • (O * x)) :
    (Oᵀ * H * O)⁻¹ * x = μ • x := by
  rw [inv_rotated H O hO]
  exact rotated_action_is_scalar O H⁻¹ x μ hO h

/- ──────────────────────────────────────────────────────────────────────
   Part 3: the 2×2 witness that Λ_T is not invariant under per-step rotation
   ────────────────────────────────────────────────────────────────────── -/

/-- `H = diag(2, 1)`. -/
def H2 : Matrix (Fin 2) (Fin 2) ℝ := !![2, 0; 0, 1]

/-- A quarter turn. -/
def O2 : Matrix (Fin 2) (Fin 2) ℝ := !![0, -1; 1, 0]

/-- Its transpose, written as a literal. -/
def O2t : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; -1, 0]

theorem O2_transpose : O2ᵀ = O2t := by
  ext i j
  fin_cases i <;> fin_cases j <;> rfl

theorem O2_orthogonal : O2ᵀ * O2 = 1 := by
  rw [O2_transpose]
  unfold O2t O2
  ext i j
  fin_cases i <;> fin_cases j <;> simp

/-- Rotating `diag(2,1)` by a quarter turn gives `diag(1,2)`; the increment
    matrix `OᵀHO − H` that enters `Λ_T` is `diag(−1, 1)`. -/
theorem rotated_H2 : O2ᵀ * H2 * O2 - H2 = !![-1, 0; 0, 1] := by
  rw [O2_transpose]
  unfold O2t O2 H2
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> norm_num

/-- The increment matrix is traceless: a rotation of constant spectrum can
    never contribute zero to `Λ_T` unless it is the identity, because a nonzero
    traceless symmetric matrix has a positive eigenvalue. -/
theorem increment_trace_zero : trace (O2ᵀ * H2 * O2 - H2) = 0 := by
  rw [rotated_H2]
  norm_num [Matrix.trace_fin_two]

/-- `e₂` is an eigenvector of the increment matrix with eigenvalue `1 = λmax(H) − λmin(H)`,
    so `[λmax(OᵀHO − H)]₊ ≥ 1`: one quarter turn adds the full spectral gap to `Λ_T`. -/
theorem increment_has_positive_eigenvalue :
    (O2ᵀ * H2 * O2 - H2) *ᵥ ![0, 1] = ![0, 1] := by
  rw [rotated_H2]
  ext i
  fin_cases i <;> simp [Matrix.mulVec, dotProduct]

/- ──────────────────────────────────────────────────────────────────────
   Part 4: instantaneous Shampoo is the polar factor
   ────────────────────────────────────────────────────────────────────── -/

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- Given an SVD-shaped factorisation `G = U S Vᵀ` (`UᵀU = 1`, `VᵀV = 1`) and a
    matrix `D` with `D S D = 1` (for diagonal `S ≻ 0`, `D = S^{-1/2}`), the
    two-sided sandwich `(U D Uᵀ) G (V D Vᵀ)` equals `U Vᵀ`.  Since
    `GGᵀ = U S² Uᵀ` and `GᵀG = V S² Vᵀ`, the factors are `(GGᵀ)^{-1/4}` and
    `(GᵀG)^{-1/4}`: one step of Shampoo on a single gradient is Muon's polar
    factor, the point-mass corner of Kronecker whitening. -/
theorem svd_root_sandwich_is_polar (U V S D : Matrix n n ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (hD : D * S * D = 1) :
    (U * D * Uᵀ) * (U * S * Vᵀ) * (V * D * Vᵀ) = U * Vᵀ := by
  have e1 : (U * D * Uᵀ) * (U * S * Vᵀ) * (V * D * Vᵀ)
      = U * (D * ((Uᵀ * U) * (S * ((Vᵀ * V) * (D * Vᵀ))))) := by
    simp only [Matrix.mul_assoc]
  rw [e1, hU, hV, Matrix.one_mul, Matrix.one_mul]
  have e2 : U * (D * (S * (D * Vᵀ))) = U * ((D * S * D) * Vᵀ) := by
    simp only [Matrix.mul_assoc]
  rw [e2, hD, Matrix.one_mul]

end SlowestDescent
