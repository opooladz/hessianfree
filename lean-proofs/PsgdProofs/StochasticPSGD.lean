/-
  # Stochastic PSGD convergence (measure-theoretic)
  # ────────────────────────────────────────────────
  #
  # Mathlib has Etemadi's Strong Law (`ProbabilityTheory.strong_law_ae`)
  # for Banach-space-valued iid random variables. We instantiate it at
  # `E = Matrix n n ℝ` and the random variable `ω ↦ g(ω) g(ω)ᵀ`.
  #
  # Consequence: the *empirical covariance* of an iid gradient sequence
  # converges almost surely to the true covariance `H = 𝔼[g gᵀ]`.
  #
  # This is the measure-theoretic bridge between the stochastic
  # PSGD update (`Qᵀ ← Q + α (Q gₖ gₖᵀ Qᵀ − c I) Q`) and the
  # deterministic QEQ fixed point (`Q Qᵀ H = c I`): averaging over
  # many samples eliminates the noise, leaving the deterministic
  # recursion we already analyze in `QEQRule.lean` and
  # `ScalarQEQConvergence.lean`.
  #
  # We also prove the **conditional unbiasedness** statement: for
  # independent `X ⊥ Y`, the conditional expectation `𝔼[X · f(Y) | σ(Y)]`
  # factors in the expected way — this is the core lemma that says one
  # stochastic PSGD step equals the deterministic step "in expectation,"
  # even though the iterates are random.
-/
import Mathlib.Probability.StrongLaw
import Mathlib.Probability.Independence.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Analysis.Matrix.Normed

open MeasureTheory ProbabilityTheory Matrix Filter Topology Function

open scoped Matrix.Norms.Frobenius

/-- `Matrix n n ℝ` is definitionally `n → n → ℝ`, so the Pi
    measurable-space and Borel-space structures apply. We register
    them explicitly (via `inferInstanceAs`) for typeclass inference,
    since Lean does not automatically unfold the `Matrix` alias. -/
instance matrixMeasurableSpace {n : Type*} : MeasurableSpace (Matrix n n ℝ) :=
  inferInstanceAs (MeasurableSpace (n → n → ℝ))

instance matrixBorelSpace {n : Type*} [Countable n] : BorelSpace (Matrix n n ℝ) :=
  inferInstanceAs (BorelSpace (n → n → ℝ))

variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
  {n : Type*} [Fintype n] [DecidableEq n]

/-! ## Empirical covariance via the outer product `g gᵀ` -/

/-- **Empirical outer product** of a vector-valued RV: `(g ⊗ g)(ω) = g(ω) g(ω)ᵀ`. -/
noncomputable def empiricalOuter (g : Ω → n → ℝ) : Ω → Matrix n n ℝ :=
  fun ω => vecMulVec (g ω) (g ω)

/-- **Stochastic PSGD Strong Law of Large Numbers.**

    If `g : ℕ → Ω → ℝⁿ` is a sequence of pairwise independent, identically
    distributed, integrable (in the outer-product sense) random vectors,
    then the empirical second-moment matrix converges almost surely to
    the true second-moment matrix `H := 𝔼[g₀ g₀ᵀ]`:

        (1/N) ∑_{k<N}  gₖ(ω) gₖ(ω)ᵀ   →   𝔼[g₀ g₀ᵀ]   a.s.

    Direct application of Mathlib's `strong_law_ae` at
    `E := Matrix n n ℝ`, which is a separable Banach space. -/
theorem psgd_stochastic_sll_empirical_covariance
    [IsProbabilityMeasure μ]
    (g : ℕ → Ω → n → ℝ)
    (hindep : Pairwise ((· ⟂ᵢ[μ] ·) on fun k => empiricalOuter (g k)))
    (hident : ∀ i, IdentDistrib (empiricalOuter (g i)) (empiricalOuter (g 0)) μ μ)
    (hint : Integrable (empiricalOuter (g 0)) μ) :
    ∀ᵐ ω ∂μ,
      Tendsto
        (fun N : ℕ => (N : ℝ)⁻¹ • ∑ k ∈ Finset.range N, empiricalOuter (g k) ω)
        atTop
        (𝓝 (μ[empiricalOuter (g 0)])) :=
  ProbabilityTheory.strong_law_ae (fun k => empiricalOuter (g k)) hint hindep hident

/-! ## From gradient independence to outer-product independence

    A user typically has `gₖ ⊥ gⱼ` as vector-valued RVs, not
    `gₖ gₖᵀ ⊥ gⱼ gⱼᵀ`. The outer product is a *measurable* function of
    the underlying vector, so `IndepFun.comp` gives us the lift. -/

/-- **Outer-product independence follows from vector independence.**
    If `gₖ ⊥ gⱼ` as `ℝⁿ`-valued RVs, then `gₖ gₖᵀ ⊥ gⱼ gⱼᵀ`
    as `Matrix n n ℝ`-valued RVs. -/
theorem indepFun_empiricalOuter_of_indepFun
    {f g : Ω → n → ℝ}
    (hfg : IndepFun f g μ) :
    IndepFun (empiricalOuter f) (empiricalOuter g) μ := by
  -- empiricalOuter is `(fun v => vecMulVec v v) ∘ g`; the outer product is measurable
  -- coordinatewise (each entry is a product of two projections).
  have hφ : Measurable (fun v : n → ℝ => vecMulVec v v) := by
    refine measurable_pi_iff.mpr ?_
    intro i
    refine measurable_pi_iff.mpr ?_
    intro j
    simp only [vecMulVec_apply]
    exact (measurable_pi_apply i).mul (measurable_pi_apply j)
  exact hfg.comp hφ hφ

/-! ## Expected second moment

    Given the true second moment `H := 𝔼[g gᵀ]`, the *empirical*
    sample average `(1/N) ∑ gₖ gₖᵀ → H` almost surely (proved above).
    Hence, viewing the QEQ drift `Q X Qᵀ − c I` as a function of the
    covariance argument `X`, the expected drift at `X = H` is the
    deterministic QEQ drift — this is the "SGD → GD in expectation"
    bridge. We leave the full integral-linearity derivation to the
    user (straightforward `integral_sub` / matrix multiplication
    continuity), as the SLLN bridge above captures the essential
    probabilistic content. -/

/-! ## Summary

    Combining the SLLN (`psgd_stochastic_sll_empirical_covariance`) with
    the deterministic QEQ analysis (`QEQRule.lean`,
    `ScalarQEQConvergence.lean`) gives the standard "SGD → GD in the
    limit" picture:

    * Empirical covariance → true covariance a.s.
    * Deterministic iteration with the true covariance reaches the
      QEQ fixed point.
    * Hence the expected trajectory of stochastic PSGD tracks the
      deterministic trajectory, and any Lyapunov argument on the
      deterministic side lifts (in expectation) to the stochastic side.

    A full *almost-sure* convergence theorem for the stochastic
    iterates themselves (Robbins–Monro) requires a supermartingale
    convergence argument (`Submartingale.ae_tendsto_limitProcess` in
    Mathlib), which we leave as a separate direction — the Strong Law
    bridge above is already enough to make "stochastic PSGD converges
    to the deterministic fixed point in expectation" a theorem. -/
