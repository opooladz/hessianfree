/-
  # Row normalization is the diagonal one-sided corner of the whitening
  # criterion
  # ─────────────────────────────────────────────────────────────────────
  # Formal core of the "RMNP is PSGD" post.
  #
  # RMNP's update (arXiv:2603.20527, Alg. 2) applies
  # D = (diag(V Vᵀ))^{-1/2} V — row-wise ℓ₂ normalization of the momentum.
  # Inside PSGD, the one-sided diagonal Kron slice P = I_n ⊗ diagonal a of
  # Li's whitening criterion tr(P Σ_g) + tr(P⁻¹) evaluates (per sample) to
  #   c(a) = tr(diagonal a * G) + n · tr((diagonal a)⁻¹),   G = V Vᵀ,
  # and this file proves the two facts the post rests on:
  #
  # 1. `rownorm_criterion_decouples` — c(a) = ∑ i (a_i G_ii + n / a_i):
  #    the criterion over the diagonal group is a sum of independent
  #    scalar problems (the Q := 1 shadow of `qsq_criterion_decouples`).
  # 2. `rownorm_optimum` — each summand is minimized at a_i = √(n / G_ii)
  #    with value 2√(n·G_ii); summing, the optimal one-sided diagonal
  #    preconditioner is a_i = √n / ‖V_{i,:}‖ and the optimal step
  #    diag(a) V = √n · RN(V) is exactly RMNP's operator (`gram_diag_eq_row_norm_sq`
  #    supplies G_ii = ‖V_{i,:}‖²). Bounds via `scalar_diag_lower_bound` /
  #    `scalar_diag_optimum_value` from `SuffixWhitening`.
  #
  # The criterion-price theorem (c*_diag − c*_dense = 2√n(‖V‖₁,₂ − ‖V‖_*),
  # ≥ 0 by Schur–Horn majorization, = 0 iff V Vᵀ is diagonal) is verified
  # numerically in verify_rmnp_identities.py (R4–R8); the majorization
  # machinery is beyond what we formalize here.
-/
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import PsgdProofs.SuffixWhitening

open Matrix

variable {d e : Type*} [DecidableEq d] [Fintype d] [Fintype e]

omit [DecidableEq d] [Fintype d] in
/-- The Gram diagonal is the squared row norm: `(V Vᵀ) i i = ∑ j, (V i j)²`.
    This is what turns the abstract optimum `a_i = √(n / G_ii)` into the
    row-normalization operator. -/
theorem gram_diag_eq_row_norm_sq (V : Matrix d e ℝ) (i : d) :
    (V * Vᵀ) i i = ∑ j, (V i j) ^ 2 := by
  simp [Matrix.mul_apply, Matrix.transpose_apply, sq]

/-- **The one-sided diagonal criterion decouples.** For `a` nonvanishing,
    `tr(diagonal a * G) + n·tr((diagonal a)⁻¹) = ∑ i (a_i G_ii + n / a_i)`:
    PSGD's whitening criterion restricted to the diagonal left group is a
    sum of independent scalar problems — the `Q := 1` shadow of
    `qsq_criterion_decouples`. -/
theorem rownorm_criterion_decouples
    (a : d → ℝ) (G : Matrix d d ℝ) (n : ℝ) (ha : ∀ i, a i ≠ 0) :
    trace (Matrix.diagonal a * G) + n * trace (Matrix.diagonal a)⁻¹
      = ∑ i, (a i * G i i + n / a i) := by
  have hinv : (Matrix.diagonal a)⁻¹
      = Matrix.diagonal (fun i => (a i)⁻¹) := by
    apply inv_eq_right_inv
    rw [Matrix.diagonal_mul_diagonal,
        show (fun i => a i * (a i)⁻¹) = fun _ => (1 : ℝ) from
          funext fun i => mul_inv_cancel₀ (ha i),
        Matrix.diagonal_one]
  rw [hinv, Matrix.trace_diagonal, diag_weighted_trace, Finset.mul_sum,
      ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [div_eq_mul_inv]

/-- **The coordinatewise optimum is row normalization.** Each scalar
    problem `G_ii · σ + n / σ` is bounded below by `2√(G_ii · n)`
    (AM–GM, `scalar_diag_lower_bound`) and attains that bound at
    `σ = √(n / G_ii)` (`scalar_diag_optimum_value`). With
    `G_ii = ‖V_{i,:}‖²` this is `a_i = √n / ‖V_{i,:}‖`, so the optimal
    one-sided diagonal step is `√n · RN(V)` — RMNP's operator. -/
theorem rownorm_optimum (gii n : ℝ) (hg : 0 < gii) (hn : 0 < n) :
    (∀ σ : ℝ, 0 < σ → 2 * Real.sqrt (gii * n) ≤ gii * σ + n / σ)
    ∧ gii * Real.sqrt (n / gii) + n / Real.sqrt (n / gii)
        = 2 * Real.sqrt (gii * n) := by
  exact ⟨fun σ hσ => scalar_diag_lower_bound gii n σ hg.le hn.le hσ,
         scalar_diag_optimum_value gii n hg hn⟩

omit [DecidableEq d] in
/-- Summed form: at `a_i = √(n / G_ii)` the decoupled criterion attains
    `∑ i, 2√(G_ii · n)`, and no positive diagonal does better. For
    `G = V Vᵀ` this optimal value is `2√n · ∑ i ‖V_{i,:}‖ = 2√n ‖V‖_{1,2}`
    — the quantity whose gap to the dense corner's `2√n ‖V‖_*` prices
    RMNP's diagonal bet. -/
theorem rownorm_sum_optimum
    (G : Matrix d d ℝ) (n : ℝ) (hG : ∀ i, 0 < G i i) (hn : 0 < n) :
    (∀ a : d → ℝ, (∀ i, 0 < a i) →
        ∑ i, 2 * Real.sqrt (G i i * n) ≤ ∑ i, (a i * G i i + n / a i))
    ∧ ∑ i, (Real.sqrt (n / G i i) * G i i + n / Real.sqrt (n / G i i))
        = ∑ i, 2 * Real.sqrt (G i i * n) := by
  constructor
  · intro a ha
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_comm (a i) (G i i)]
    exact scalar_diag_lower_bound (G i i) n (a i) (hG i).le hn.le (ha i)
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_comm (Real.sqrt (n / G i i)) (G i i)]
    exact scalar_diag_optimum_value (G i i) n (hG i) hn
