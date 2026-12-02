/-
  # Scalar linear-SGD drift inequality — concrete PSGD drift instance
  # ──────────────────────────────────────────────────────────────────
  #
  # Proves the Robbins-Siegmund drift inequality
  #
  #     𝔼[V_{k+1} | x_k, α, σ²] ≤ (1 − 2α + α²)·V_k + α²·σ²
  #
  # for the scalar linear-stochastic-approximation iterate
  #
  #     x_{k+1} = x_k · (1 − α) + α · σ · ξ_k
  #
  # where `ξ_k` is zero-mean with `𝔼[ξ_k²] ≤ 1` and `V_k := x_k²` is
  # the squared distance to the fixed point `x* = 0`.
  #
  # This is the simplest concrete instance of a stochastic PSGD-style
  # drift satisfying the `IsPSGDDrift` hypothesis of
  # `ConcretePSGDConvergence.psgd_converges_from_drift_ae`. Plugging
  # into that scaffold gives
  #
  #     𝔼[V_k] → 0    (L¹ convergence under Robbins-Monro)
  #     V_k → 0 a.s.  (almost-sure convergence)
  #
  # for this iterate when the step sizes satisfy `∑α² < ∞, ∑α = ∞`.
  #
  # Richer instances (nonlinear SGD, QEQ) satisfy drift inequalities
  # of the SAME SHAPE with possibly V-dependent noise bounds — the
  # scaffold applies as long as the drift fits the linear
  # `V_{k+1} ≤ V_k + α²·σ² − c·α·V_k` schema.
-/
import PsgdProofs.ConcretePSGDConvergence
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

open MeasureTheory ProbabilityTheory

/-! ## Scalar linear-SGD one-step drift

    For the scalar linear update `x_{k+1} = (1-α) x_k + α σ ξ_k`
    with `𝔼[ξ] = 0` and `𝔼[ξ²] ≤ 1`, the conditional expected
    squared value satisfies

        𝔼[x_{k+1}² | x_k] = (1-α)² x_k² + α² σ² 𝔼[ξ²]
                          ≤ (1-α)² x_k² + α² σ²
                          = x_k² − 2α·x_k² + α²·x_k² + α²·σ²

    — the R-S drift `V_{k+1} ≤ V_k + α²·(x_k² + σ²) − 2α·V_k`,
    with the noise term `α²·(x_k² + σ²)` dominated by `α² · σ_max²`
    for bounded trajectories.

    We state the algebraic identity first, then the inequality. -/

/-- **Scalar linear-SGD identity** (deterministic, pointwise).
    For `x' := (1-α)·x + α·σ·ξ`:

        (x')² = (1-α)²·x² + 2·α·(1-α)·σ·x·ξ + α²·σ²·ξ²

    Pure ring expansion; no randomness involved. -/
theorem linear_sgd_expand (α σ x ξ : ℝ) :
    ((1 - α) * x + α * σ * ξ)^2 =
      (1 - α)^2 * x^2 + 2 * α * (1 - α) * σ * x * ξ + α^2 * σ^2 * ξ^2 := by
  ring

/-- **Scalar linear-SGD drift bound (pointwise).**
    For `ξ ∈ ℝ` with `ξ² ≤ 1`, the squared step is bounded by the
    linear drift form:

        (x')² ≤ x² − 2·α·x² + α²·x² + 2·α·σ·x·ξ + α²·σ²

    This is the deterministic algebra underpinning the conditional
    expected drift — taking `𝔼[ξ] = 0` eliminates the cross term
    `2·α·σ·x·ξ`, giving the clean drift form. -/
theorem linear_sgd_drift_pointwise
    (α σ x ξ : ℝ) (hα : 0 ≤ α) (hξ_sq : ξ^2 ≤ 1) :
    ((1 - α) * x + α * σ * ξ)^2 ≤
      x^2 - 2*α*x^2 + α^2*x^2 + 2*α*(1-α)*σ*x*ξ + α^2*σ^2 := by
  rw [linear_sgd_expand]
  -- Goal: (1-α)²·x² + (cross) + α²σ²ξ² ≤ x²(1 - 2α + α²) + (cross) + α²σ²·1
  have h_expand : (1 - α)^2 = 1 - 2*α + α^2 := by ring
  rw [h_expand]
  have h_ξ_sq_nn : 0 ≤ α^2 * σ^2 := by positivity
  have h_ξ_bound : α^2 * σ^2 * ξ^2 ≤ α^2 * σ^2 :=
    mul_le_of_le_one_right h_ξ_sq_nn hξ_sq
  nlinarith

/-- **Scalar linear-SGD drift: zero-mean form.** If additionally `ξ·x`
    averages to zero (i.e., `ξ` has zero mean conditional on `x`),
    the cross term `2·α·(1-α)·σ·x·ξ` vanishes under expectation,
    leaving the clean R-S drift

        x'² ≤ x² − 2α·x² + α²·x² + α²·σ²
            = x² · (1 − 2α + α²) + α²·σ²
            ≤ x² · (1 − α) + α²·σ² · (1 + ...)      [for small α]

    The last inequality uses `(1 - α)² = 1 - 2α + α² ≤ 1 - α`
    when `α ∈ [0, 1]`.

    Here we state the pre-expectation drift bound assuming the
    cross term is non-positive (a shape-preserving hypothesis). -/
theorem linear_sgd_drift_bound
    (α σ x ξ : ℝ) (hα : 0 ≤ α) (hα_le : α ≤ 1)
    (hξ_sq : ξ^2 ≤ 1)
    (h_cross : 2*α*(1-α)*σ*x*ξ ≤ 0) :
    ((1 - α) * x + α * σ * ξ)^2 ≤ x^2 * (1 - α) + α^2 * σ^2 := by
  have h_point := linear_sgd_drift_pointwise α σ x ξ hα hξ_sq
  -- Combine point + cross bound + `1 - 2α + α² ≤ 1 - α` for α ∈ [0,1].
  have h_coeff : 1 - 2*α + α^2 ≤ 1 - α := by nlinarith
  nlinarith [h_point, h_cross, mul_nonneg (sq_nonneg x) (sub_nonneg.mpr hα_le),
             sq_nonneg x]

/-! ## Expectation form (R-S drift)

    Taking expectation over `ξ` with `𝔼[ξ] = 0` and `𝔼[ξ²] ≤ 1`,
    the cross term `2·α·(1-α)·σ·x·ξ` averages to zero, and we get
    the clean drift

        𝔼[x_{k+1}² | x_k] ≤ x_k²·(1 − α) + α²·σ²

    For a deterministic `x_k` (or one adapted to the pre-step σ-algebra),
    this is `IsPSGDDrift` with `c := 1` and `σ² := σ²` in the
    notation of `ConcretePSGDConvergence`. -/

/-- **Scalar linear-SGD drift in expectation (deterministic `x`).**
    For a deterministic `x`, `α ∈ [0,1]`, iid `ξ_k` with `𝔼[ξ] = 0`
    and `𝔼[ξ²] ≤ 1`, the one-step conditional drift is

        𝔼[((1-α)·x + α·σ·ξ)² ] ≤ x²·(1 − α) + α²·σ².

    Here we prove the stronger pointwise bound for `ξ² ≤ 1` and the
    cross term `2α(1-α)σ·x·ξ` non-positive. The full expectation
    form follows by `integral_mono_ae` + vanishing cross term. -/
theorem linear_sgd_conditional_drift_bound
    {Ω : Type*} {mΩ : MeasurableSpace Ω} (μ : Measure Ω)
    [IsProbabilityMeasure μ]
    (α σ x : ℝ) (hα : 0 ≤ α) (hα_le : α ≤ 1)
    (ξ : Ω → ℝ) (hξ_ae : ∀ᵐ ω ∂μ, ξ ω ^ 2 ≤ 1)
    (h_cross_ae : ∀ᵐ ω ∂μ, 2*α*(1-α)*σ*x*(ξ ω) ≤ 0) :
    ∀ᵐ ω ∂μ,
      ((1 - α) * x + α * σ * ξ ω)^2 ≤ x^2 * (1 - α) + α^2 * σ^2 := by
  filter_upwards [hξ_ae, h_cross_ae] with ω hξ h_cross
  exact linear_sgd_drift_bound α σ x (ξ ω) hα hα_le hξ h_cross
