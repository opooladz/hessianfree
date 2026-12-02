/-
  # Suffix whitening, the nested-truncation Riccati identity, and the
  # diagonal-between-triangles decoupling
  # ─────────────────────────────────────────────────────────────────────
  # Formal core of the suffix-trek posts (A and C).
  #
  # Post A:
  # 1. `suffix_whitening_verifies` — with S = Sh·Sh (SPD square root) the
  #    candidate P = c • S⁻¹ satisfies the functional-whiteness equation
  #    (Sh P Sh)² = c² • 1: suffix whitening = whitening squared.
  # 2. `nested_whitening_riccati` — if the inner whitener P̃ solves
  #    P̃ (O S O) P̃ = 1 on the outer-transformed stream, the composite
  #    T = O P̃ O solves T S T = O·O: truncated-suffix knowledge enters
  #    Li's criterion as the probe covariance Σ_v = O².
  # 3. `power_three_half_not_congruence_natural` — the exponent −3/2
  #    (p = 3 in the precond_power family) fails GL transport at a
  #    concrete rational shear, complementing the −1/2 witness in
  #    `LoRAGaugePSGD`; only p = 2 (exponent −1) is congruence-natural.
  #
  # Post C:
  # 4. `diag_weighted_trace`, `qsq_criterion_decouples` — for
  #    P = Qᵀ (diagonal σ) Q the criterion tr(P Sg) + tr(P⁻¹ Sv) is a sum
  #    of independent scalar problems a_i σ_i + b_i / σ_i.
  # 5. `scalar_diag_lower_bound`, `scalar_diag_optimum_value` — each
  #    scalar problem is minimized at σ_i = √(b_i/a_i) with value 2√(a_i b_i).
-/
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Matrix

variable {d : Type*} [DecidableEq d] [Fintype d]

/- ──────────────────────────────────────────────────────────────────────
   Part 1 (Post A): suffix whitening = whitening squared
   ────────────────────────────────────────────────────────────────────── -/

/-- **The functional-whiteness candidate verifies.** If `S = Sh * Sh` with
    `Sh` invertible (the SPD square root), then `P = c • S⁻¹` satisfies
    `(Sh P Sh) * (Sh P Sh) = (c²) • 1` — the fixed point of demanding that
    suffix-weighted steps be white in expectation is the inverse Gram at
    exponent −1, i.e. whitening applied twice. (Uniqueness among SPD
    solutions follows from uniqueness of the SPD square root; cited.) -/
theorem suffix_whitening_verifies
    (Sh : Matrix d d ℝ) (c : ℝ) (hSh : IsUnit Sh.det) :
    (Sh * (c • (Sh * Sh)⁻¹) * Sh) * (Sh * (c • (Sh * Sh)⁻¹) * Sh)
      = (c * c) • (1 : Matrix d d ℝ) := by
  have hinv : (Sh * Sh)⁻¹ = Sh⁻¹ * Sh⁻¹ := by
    rw [Matrix.mul_inv_rev]
  have hcollapse : Sh * (Sh * Sh)⁻¹ * Sh = 1 := by
    rw [hinv]
    calc Sh * (Sh⁻¹ * Sh⁻¹) * Sh
        = (Sh * Sh⁻¹) * (Sh⁻¹ * Sh) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [mul_nonsing_inv _ hSh, nonsing_inv_mul _ hSh, one_mul]
  have hM : Sh * (c • (Sh * Sh)⁻¹) * Sh = c • (1 : Matrix d d ℝ) := by
    rw [Matrix.mul_smul, Matrix.smul_mul, hcollapse]
  rw [hM, smul_mul_smul_comm, one_mul]

/- ──────────────────────────────────────────────────────────────────────
   Part 2 (Post A): the nested-truncation Riccati identity
   ────────────────────────────────────────────────────────────────────── -/

/-- **Nested whitening solves the Riccati equation with probe covariance
    O².** If the inner whitener satisfies `P̃ (O S O) P̃ = 1` (whitening of
    the outer-transformed stream), then the composite operator `T = O P̃ O`
    satisfies `T S T = O * O`. Reading: an explicit truncated-suffix outer
    factor `O` enters Li's criterion `tr(P Σ_h) + tr(P⁻¹ Σ_v)` as the probe
    covariance `Σ_v = O²`; the limits `O = 1` (plain whitening) and
    `O² = S⁻¹` (full Fisher) are immediate, and the unique-SPD-solution /
    geometric-mean characterization `T = S⁻¹ # O²` is cited (Bhatia). -/
theorem nested_whitening_riccati
    (S O Pt : Matrix d d ℝ) (hPt : Pt * (O * S * O) * Pt = 1) :
    (O * Pt * O) * S * (O * Pt * O) = O * O := by
  calc (O * Pt * O) * S * (O * Pt * O)
      = O * (Pt * (O * S * O) * Pt) * O := by
        simp only [Matrix.mul_assoc]
    _ = O * 1 * O := by rw [hPt]
    _ = O * O := by rw [Matrix.mul_one]

/- ──────────────────────────────────────────────────────────────────────
   Part 3 (Post A): only p = 2 in the power family is GL-natural
   ────────────────────────────────────────────────────────────────────── -/

/-- **Exponent −3/2 (p = 3) fails GL transport.** With `M = diag(4,1)`,
    the −3/2 power is `X = diag(1/8, 1)`, characterized by `X·X·M³ = 1`.
    Under the shear `R = [[1,1],[0,1]]`, the transported candidate
    `Y = R⁻¹ X R⁻ᵀ` fails the transported characterization:
    `Y·Y·(RᵀMR)³ ≠ 1`. Together with the −1/2 witness
    (`whitening_not_congruence_natural`) and `inv_congruence_natural`
    (exponent −1), this pins the precond_power family: only p = 2 is
    congruence-natural, so only the Fisher endpoint is gauge-exact. -/
theorem power_three_half_not_congruence_natural :
    ∃ M X R Rinv : Matrix (Fin 2) (Fin 2) ℚ,
      R * Rinv = 1 ∧ Rinv * R = 1 ∧
      X * X * (M * M * M) = 1 ∧
      (Rinv * X * Rinvᵀ) * (Rinv * X * Rinvᵀ)
        * ((Rᵀ * M * R) * (Rᵀ * M * R) * (Rᵀ * M * R)) ≠ 1 := by
  refine ⟨!![4, 0; 0, 1], !![(1:ℚ)/8, 0; 0, 1], !![1, 1; 0, 1],
          !![1, -1; 0, 1], ?_, ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
  · intro h
    have ht1 : (!![1, -1; 0, 1] : Matrix (Fin 2) (Fin 2) ℚ)ᵀ
        = !![1, 0; -1, 1] := by
      ext i j; fin_cases i <;> fin_cases j <;> rfl
    have ht2 : (!![1, 1; 0, 1] : Matrix (Fin 2) (Fin 2) ℚ)ᵀ
        = !![1, 0; 1, 1] := by
      ext i j; fin_cases i <;> fin_cases j <;> rfl
    rw [ht1, ht2, Matrix.one_fin_two] at h
    simp only [Matrix.mul_fin_two] at h
    have h00 := Matrix.ext_iff.mpr h 0 0
    norm_num at h00

/- ──────────────────────────────────────────────────────────────────────
   Part 4 (Post C): the QᵀΣQ criterion decouples coordinatewise
   ────────────────────────────────────────────────────────────────────── -/

/-- Weighted-trace identity: `tr(diagonal σ * M) = ∑ i, σ i * M i i`. -/
theorem diag_weighted_trace (σ : d → ℝ) (M : Matrix d d ℝ) :
    trace (Matrix.diagonal σ * M) = ∑ i, σ i * M i i := by
  simp [Matrix.trace, Matrix.diag, Matrix.diagonal_mul]

/-- **The Q-conjugated-diagonal criterion decouples.** For
    `P = Qᵀ (diagonal σ) Q` with `Q` invertible,
    `tr(P Sg) = ∑ i, σ i * (Q Sg Qᵀ) i i` and
    `tr(P⁻¹ Sv) = ∑ i, (σ i)⁻¹ * (Q⁻ᵀ Sv Q⁻¹) i i` (given each `σ i ≠ 0`):
    the criterion over a FULL diagonal in a fixed Kron(-or-any) basis is a
    sum of independent scalar problems `a_i σ_i + b_i / σ_i` — each with
    the closed-form minimizer of `scalar_diag_optimum_value`. This is the
    mathematical basis of the "diagonal between the triangles" family and
    of SOAP-style methods read inside PSGD's criterion. -/
theorem qsq_criterion_decouples
    (Q Sg Sv : Matrix d d ℝ) (σ : d → ℝ)
    (hQ : IsUnit Q.det) (hσ : ∀ i, σ i ≠ 0) :
    trace ((Qᵀ * Matrix.diagonal σ * Q) * Sg)
        + trace ((Qᵀ * Matrix.diagonal σ * Q)⁻¹ * Sv)
      = (∑ i, σ i * (Q * Sg * Qᵀ) i i)
        + ∑ i, (σ i)⁻¹ * (Q⁻¹ᵀ * Sv * Q⁻¹) i i := by
  -- first trace: cycle Q around
  have e1 : trace ((Qᵀ * Matrix.diagonal σ * Q) * Sg)
      = trace (Matrix.diagonal σ * (Q * Sg * Qᵀ)) := by
    calc trace ((Qᵀ * Matrix.diagonal σ * Q) * Sg)
        = trace (Qᵀ * (Matrix.diagonal σ * Q * Sg)) := by
          simp only [Matrix.mul_assoc]
      _ = trace ((Matrix.diagonal σ * Q * Sg) * Qᵀ) := trace_mul_comm _ _
      _ = trace (Matrix.diagonal σ * (Q * Sg * Qᵀ)) := by
          simp only [Matrix.mul_assoc]
  -- inverse of the conjugated diagonal, via an explicit right inverse
  have hDD : Matrix.diagonal σ * Matrix.diagonal (fun i => (σ i)⁻¹)
      = (1 : Matrix d d ℝ) := by
    rw [Matrix.diagonal_mul_diagonal,
        show (fun i => σ i * (σ i)⁻¹) = fun _ => (1 : ℝ) from
          funext fun i => mul_inv_cancel₀ (hσ i),
        Matrix.diagonal_one]
  have e2 : (Qᵀ * Matrix.diagonal σ * Q)⁻¹
      = Q⁻¹ * Matrix.diagonal (fun i => (σ i)⁻¹) * Q⁻¹ᵀ := by
    apply inv_eq_right_inv
    calc (Qᵀ * Matrix.diagonal σ * Q)
          * (Q⁻¹ * Matrix.diagonal (fun i => (σ i)⁻¹) * Q⁻¹ᵀ)
        = Qᵀ * (Matrix.diagonal σ * ((Q * Q⁻¹)
            * (Matrix.diagonal (fun i => (σ i)⁻¹) * Q⁻¹ᵀ))) := by
          simp only [Matrix.mul_assoc]
      _ = Qᵀ * ((Matrix.diagonal σ * Matrix.diagonal (fun i => (σ i)⁻¹))
            * Q⁻¹ᵀ) := by
          rw [mul_nonsing_inv _ hQ, Matrix.one_mul]
          simp only [Matrix.mul_assoc]
      _ = Qᵀ * Q⁻¹ᵀ := by rw [hDD, Matrix.one_mul]
      _ = 1 := by
          rw [← Matrix.transpose_mul, nonsing_inv_mul _ hQ,
              Matrix.transpose_one]
  have e3 : trace ((Q⁻¹ * Matrix.diagonal (fun i => (σ i)⁻¹) * Q⁻¹ᵀ) * Sv)
      = trace (Matrix.diagonal (fun i => (σ i)⁻¹) * (Q⁻¹ᵀ * Sv * Q⁻¹)) := by
    calc trace ((Q⁻¹ * Matrix.diagonal (fun i => (σ i)⁻¹) * Q⁻¹ᵀ) * Sv)
        = trace (Q⁻¹ * (Matrix.diagonal (fun i => (σ i)⁻¹) * Q⁻¹ᵀ * Sv)) := by
          simp only [Matrix.mul_assoc]
      _ = trace ((Matrix.diagonal (fun i => (σ i)⁻¹) * Q⁻¹ᵀ * Sv) * Q⁻¹) :=
          trace_mul_comm _ _
      _ = trace (Matrix.diagonal (fun i => (σ i)⁻¹) * (Q⁻¹ᵀ * Sv * Q⁻¹)) := by
          simp only [Matrix.mul_assoc]
  rw [e1, e2, e3, diag_weighted_trace, diag_weighted_trace]

/- ──────────────────────────────────────────────────────────────────────
   Part 5 (Post C): the scalar problems have closed-form minimizers
   ────────────────────────────────────────────────────────────────────── -/

/-- AM–GM lower bound for the scalar criterion `a σ + b/σ ≥ 2√(ab)`. -/
theorem scalar_diag_lower_bound (a b σ : ℝ)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hσ : 0 < σ) :
    2 * Real.sqrt (a * b) ≤ a * σ + b / σ := by
  have h1 : 0 ≤ a * σ := mul_nonneg ha hσ.le
  have h2 : 0 ≤ b / σ := div_nonneg hb hσ.le
  have hσ' : σ ≠ 0 := ne_of_gt hσ
  have key := sq_nonneg (Real.sqrt (a * σ) - Real.sqrt (b / σ))
  have hexp : (Real.sqrt (a * σ) - Real.sqrt (b / σ)) ^ 2
      = a * σ + b / σ - 2 * (Real.sqrt (a * σ) * Real.sqrt (b / σ)) := by
    rw [sub_sq, Real.sq_sqrt h1, Real.sq_sqrt h2]
    ring
  have harg : a * σ * (b / σ) = a * b := by
    calc a * σ * (b / σ) = a * b * (σ / σ) := by ring
      _ = a * b := by rw [div_self hσ', mul_one]
  have hprod : Real.sqrt (a * σ) * Real.sqrt (b / σ) = Real.sqrt (a * b) := by
    rw [← Real.sqrt_mul h1, harg]
  rw [hexp, hprod] at key
  linarith

/-- The scalar criterion attains `2√(ab)` at `σ = √(b/a)` (for `a, b > 0`):
    `a·√(b/a) + b/√(b/a) = 2√(ab)`. With `scalar_diag_lower_bound` this
    identifies the coordinatewise closed-form optimum of the decoupled
    QᵀΣQ criterion: `σ_i⋆ = √(b_i/a_i)`. -/
theorem scalar_diag_optimum_value (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    a * Real.sqrt (b / a) + b / Real.sqrt (b / a)
      = 2 * Real.sqrt (a * b) := by
  have hba : 0 < b / a := div_pos hb ha
  have hs : 0 < Real.sqrt (b / a) := Real.sqrt_pos.mpr hba
  have ha' : a ≠ 0 := ne_of_gt ha
  have harg1 : a ^ 2 * (b / a) = a * b := by
    calc a ^ 2 * (b / a) = a * b * (a / a) := by ring
      _ = a * b := by rw [div_self ha', mul_one]
  have h1 : a * Real.sqrt (b / a) = Real.sqrt (a * b) := by
    rw [show a * Real.sqrt (b / a) = Real.sqrt (a ^ 2) * Real.sqrt (b / a) by
          rw [Real.sqrt_sq ha.le],
        ← Real.sqrt_mul (sq_nonneg a), harg1]
  have harg2 : a * b * (b / a) = b ^ 2 := by
    calc a * b * (b / a) = b ^ 2 * (a / a) := by ring
      _ = b ^ 2 := by rw [div_self ha', mul_one]
  have h2 : b / Real.sqrt (b / a) = Real.sqrt (a * b) := by
    rw [div_eq_iff (ne_of_gt hs), ← Real.sqrt_mul
          (by positivity : (0:ℝ) ≤ a * b), harg2, Real.sqrt_sq hb.le]
  rw [h1, h2]
  ring
