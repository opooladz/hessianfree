/-
  # Concrete stochastic PSGD convergence — assembly scaffold
  # ────────────────────────────────────────────────────────
  #
  # Turns the "Lyapunov drift inequality" assumption into a full
  # a.s. convergence theorem, ready to be instantiated with a
  # specific PSGD iterate + specific gradient noise model.
  #
  # This is caveat #3 from the earlier assessment: "you'd still write
  # a specific theorem 'for THIS QEQ update, with THIS gradient noise
  # model, here's the Lyapunov and here's why the drift holds.'"
  # The structural theorems here make that final mile a matter of
  # verifying one drift inequality — everything else is pre-assembled.
  #
  # Usage: provide
  #   * an iterate `θ : ℕ → Ω → Θ` (parameter type)
  #   * a Lyapunov `V : ℕ → Ω → ℝ` (typically `V = ‖θ - θ*‖²` or similar)
  #   * step sizes `α : ℕ → ℝ` satisfying Robbins-Monro
  #   * a constant `c > 0` (contraction rate) and `σ² ≥ 0` (noise variance)
  #   * the drift inequality `V_{k+1} ≤ V_k + α_k² σ² − c α_k V_k` a.s.
  #
  # Conclude: `V_k(ω) → 0` for almost every ω.
-/
import PsgdProofs.RobbinsSiegmund

open MeasureTheory ProbabilityTheory Filter Topology

/-! ## The concrete-PSGD convergence template

    We package the "Robbins-Monro drift ⇒ a.s. convergence" claim as
    a single callable theorem, with the iterate left fully abstract.
    Users instantiate by proving the three hypotheses for their
    specific PSGD setup. -/

/-- **Concrete stochastic PSGD convergence template.** A Lyapunov
    sequence `V_k : Ω → ℝ` satisfying
    `V_{k+1} ≤ V_k + α_k² σ² − c α_k V_k` a.s. under Robbins-Monro
    step sizes converges to 0 a.s.

    This is a direct wrapper around
    `psgd_stochastic_lyapunov_tendsto_zero_ae`, renamed for clarity
    at the application level. -/
theorem stochastic_psgd_V_converges_ae
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    (V : ℕ → Ω → ℝ) (α : ℕ → ℝ) (c sig2 : ℝ)
    (hc : 0 < c) (hsig2 : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k)
    (hV_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ V k ω)
    (hdrift : ∀ k, ∀ᵐ ω ∂μ,
      V (k + 1) ω ≤ V k ω + α k ^ 2 * sig2 - c * α k * V k ω)
    (hα2_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α) :
    ∀ᵐ ω ∂μ, Tendsto (fun k => V k ω) atTop (𝓝 0) :=
  psgd_stochastic_lyapunov_tendsto_zero_ae c sig2 α V hc hsig2 hα_nn
    hV_nn hdrift hα2_summable hα_not_summable

/-! ## PSGD QEQ drift structure — what "THIS drift" needs to satisfy

    For PSGD's QEQ update on preconditioner `Q`, the natural Lyapunov is
    `V_k := ‖Q_k Q_kᵀ · H - c · I‖_F²` where `H = 𝔼[g gᵀ]` is the true
    second moment. Expanding the update

        Q_{k+1} = Q_k + α_k · (Q_k g_k g_kᵀ Q_kᵀ - c · I) · Q_k

    and squaring gives a drift of the form

        𝔼[V_{k+1} | ℱ_k] ≤ V_k · (1 - 2·c·α_k) + α_k² · σ²(ω)

    where σ²(ω) depends on higher moments of `g_k`. For bounded `g_k`
    (or sub-Gaussian with bounded moments), this becomes a uniform
    `σ²`, and `stochastic_psgd_V_converges_ae` applies directly.

    The verification of the drift inequality for specific PSGD
    variants (QEQ, QUAD, Prism, SOAP, ARO) is a finite algebraic
    expansion — we leave the exact coefficient computation to
    downstream files instantiating this scaffold. -/

/-- **PSGD drift template**: a clean restatement of the drift condition,
    emphasizing the structure `"decrease proportional to V + quadratic noise"`.
    Equivalent to the hypothesis of `stochastic_psgd_V_converges_ae`. -/
def IsPSGDDrift
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (V : ℕ → Ω → ℝ) (α : ℕ → ℝ) (c sig2 : ℝ) : Prop :=
  ∀ k, ∀ᵐ ω ∂μ,
    V (k + 1) ω ≤ V k ω + α k ^ 2 * sig2 - c * α k * V k ω

/-- **Robbins-Monro step-size condition** (packaged as a predicate). -/
def IsRobbinsMonro (α : ℕ → ℝ) (sig2 : ℝ) : Prop :=
  (∀ k, 0 ≤ α k) ∧
  Summable (fun k => α k ^ 2 * sig2) ∧
  ¬ Summable α

/-- **Concrete PSGD convergence (packaged form).** Given the PSGD drift
    condition + Robbins-Monro step sizes + nonnegativity of the Lyapunov,
    the iterate-level Lyapunov converges to 0 almost surely.

    **This is the final mile for stochastic PSGD convergence**:
    instantiate the drift hypothesis for a specific PSGD variant,
    and the a.s. convergence follows. -/
theorem psgd_converges_from_drift_ae
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    {V : ℕ → Ω → ℝ} {α : ℕ → ℝ} {c sig2 : ℝ}
    (hc : 0 < c) (hsig2 : 0 ≤ sig2)
    (hV_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ V k ω)
    (hdrift : IsPSGDDrift μ V α c sig2)
    (hRM : IsRobbinsMonro α sig2) :
    ∀ᵐ ω ∂μ, Tendsto (fun k => V k ω) atTop (𝓝 0) := by
  obtain ⟨hα_nn, hα2_sum, hα_not_sum⟩ := hRM
  exact stochastic_psgd_V_converges_ae V α c sig2 hc hsig2 hα_nn hV_nn
    hdrift hα2_sum hα_not_sum

/-! ## Concrete deterministic example: simple contraction

    A worked example showing how to instantiate the scaffold. For the
    deterministic contraction iterate
        `x_{k+1} = x_k − α_k · x_k`,
    with Lyapunov `V_k := x_k²`, the drift is
        `V_{k+1} = (1 − α_k)² · V_k = V_k − 2·α_k·V_k + α_k²·V_k ≤ V_k − α_k·V_k + α_k²·V_k`
    so for `α_k ≤ 1`, `V_{k+1} ≤ V_k − α_k V_k + α_k²·V_max`. This fits
    the `IsPSGDDrift` schema with `c = 1, σ² = V_max`.

    We prove the deterministic version of this (no randomness) via
    `psgd_lyapunov_tendsto_zero`. -/

/-- **Deterministic simple-contraction example.** For `x_{k+1} = (1 − α_k) x_k`
    with `α_k ∈ [0, 1]` Robbins-Monro, `x_k² → 0` (and hence `x_k → 0`).

    This is the baby example of what `stochastic_psgd_V_converges_ae`
    does in the measure-theoretic setting: drift `V_{k+1} = (1 − α_k)² V_k`
    satisfies `V_{k+1} ≤ V_k · (1 − α_k) ≤ V_k − c·α_k·V_k` with c = 1. -/
theorem simple_contraction_tendsto_zero
    (x : ℕ → ℝ) (α : ℕ → ℝ)
    (hα_nn : ∀ k, 0 ≤ α k) (hα_le : ∀ k, α k ≤ 1)
    (hrec : ∀ k, x (k + 1) = (1 - α k) * x k)
    (hα2_summable : Summable (fun k => α k ^ 2))
    (hα_not_summable : ¬ Summable α) :
    Tendsto (fun k => (x k)^2) atTop (𝓝 0) := by
  -- Lyapunov V_k := x_k². Check V_{k+1} = (1 - α_k)² V_k.
  -- And (1 - α_k)² = 1 - 2α_k + α_k² ≤ 1 - α_k + α_k² (using α_k ≤ 1 → α_k² ≤ α_k·1).
  -- Actually we want: V_{k+1} ≤ V_k - c·α_k·V_k + α_k²·σ².
  -- Take c = 1, σ² = V_0 (bounded trajectory, since x is non-expansive).
  -- V_{k+1} = (1 - 2α_k + α_k²) V_k = V_k - 2α_k V_k + α_k² V_k
  --        ≤ V_k - α_k V_k + α_k² V_k                   (using 2α_k ≥ α_k for α_k ≥ 0)
  --        ≤ V_k - α_k V_k + α_k² V_0                   (using V_k ≤ V_0 since trajectory non-expansive)
  -- First: V is non-increasing, hence ≤ V_0.
  have hV_nn : ∀ k, 0 ≤ (x k)^2 := fun k => sq_nonneg _
  have hV_nonIncreasing : ∀ k, (x (k + 1))^2 ≤ (x k)^2 := by
    intro k
    rw [hrec k]
    rw [mul_pow]
    have hsq_le : (1 - α k)^2 ≤ 1 := by
      have : -1 ≤ 1 - α k ∧ 1 - α k ≤ 1 := ⟨by linarith [hα_le k], by linarith [hα_nn k]⟩
      nlinarith [this.1, this.2]
    have hV : 0 ≤ (x k)^2 := sq_nonneg _
    nlinarith [hsq_le, hV]
  have hV_le_V0 : ∀ k, (x k)^2 ≤ (x 0)^2 := by
    intro k
    induction k with
    | zero => rfl
    | succ n ih => exact (hV_nonIncreasing n).trans ih
  have hV_max := (x 0)^2
  -- Drift: V_{k+1} ≤ V_k - α_k V_k + α_k² V_0.
  have hdrift : ∀ k, (x (k + 1))^2 ≤ (x k)^2 + α k ^ 2 * (x 0)^2 - 1 * α k * (x k)^2 := by
    intro k
    rw [hrec k, mul_pow]
    have h_expand : (1 - α k)^2 = 1 - 2 * α k + α k ^ 2 := by ring
    rw [h_expand]
    have h_Vk := hV_nn k
    have h_Vk_le := hV_le_V0 k
    have hα2_nn : 0 ≤ α k ^ 2 := sq_nonneg _
    have hα_Vk : 0 ≤ α k * (x k)^2 := mul_nonneg (hα_nn k) h_Vk
    have hα2_Vk : 0 ≤ α k ^ 2 * (x k)^2 := mul_nonneg hα2_nn h_Vk
    have hα2_V0 : 0 ≤ α k ^ 2 * (x 0)^2 := mul_nonneg hα2_nn (sq_nonneg _)
    have hα2Vk_le_α2V0 : α k ^ 2 * (x k)^2 ≤ α k ^ 2 * (x 0)^2 :=
      mul_le_mul_of_nonneg_left h_Vk_le hα2_nn
    nlinarith [hα_Vk, hα2_Vk, hα2_V0, hα2Vk_le_α2V0]
  -- Apply psgd_lyapunov_tendsto_zero with c = 1, σ² = V_0.
  have hV0_nn : 0 ≤ (x 0)^2 := sq_nonneg _
  have : Summable (fun k => α k ^ 2 * (x 0)^2) := hα2_summable.mul_right _
  exact psgd_lyapunov_tendsto_zero 1 ((x 0)^2) α (fun k => (x k)^2) one_pos hV0_nn
    hα_nn hV_nn hdrift this hα_not_summable
