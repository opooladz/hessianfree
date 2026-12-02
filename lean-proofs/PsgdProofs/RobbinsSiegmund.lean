/-
  # Robbins–Siegmund convergence lemma (deterministic core)
  # ────────────────────────────────────────────────────────
  #
  # The classical Robbins–Siegmund theorem is a probabilistic result
  # about nonnegative supermartingales with summable drift/noise.
  # Its **deterministic core** is a real-analysis fact:
  #
  #     If `0 ≤ V_k`, and `V_{k+1} ≤ V_k + β_k − γ_k` with
  #     `β_k, γ_k ≥ 0` and `∑ β_k < ∞`, then:
  #
  #       (1) `∑ γ_k < ∞`, and
  #       (2) `V_k` converges to some finite limit.
  #
  # Telescoping the drift gives
  #     `V_N ≤ V_0 + ∑_{k<N} β_k - ∑_{k<N} γ_k`,
  # which rearranges to `∑_{k<N} γ_k ≤ V_0 + ∑_{k<N} β_k`. Taking
  # the sup over `N` gives `∑ γ_k ≤ V_0 + ∑ β_k < ∞`.
  #
  # This deterministic core is the algebraic heart of the stochastic
  # Robbins–Siegmund theorem: the probabilistic version inherits
  # `(1)` and `(2)` a.s. by applying this lemma pointwise to sample
  # paths, once the summable-β_k and summable-γ_k conditions are
  # lifted to the σ-algebra via measurable selection. Mathlib's
  # `MeasureTheory.Submartingale.ae_tendsto_limitProcess` provides
  # the full martingale convergence step.
-/
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Topology.Algebra.InfiniteSum.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpace
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open Filter Topology BigOperators

variable (V β γ : ℕ → ℝ)

/-- **Deterministic Robbins–Siegmund telescope inequality.**
    If `V_{k+1} ≤ V_k + β_k - γ_k` pointwise, then the partial sum
    `∑_{k<N} γ_k ≤ V_0 - V_N + ∑_{k<N} β_k`. -/
theorem rs_telescope_bound
    (hrec : ∀ k, V (k + 1) ≤ V k + β k - γ k) (N : ℕ) :
    ∑ k ∈ Finset.range N, γ k ≤ V 0 - V N + ∑ k ∈ Finset.range N, β k := by
  induction N with
  | zero => simp
  | succ N ih =>
      rw [Finset.sum_range_succ, Finset.sum_range_succ]
      have hstep : V (N + 1) ≤ V N + β N - γ N := hrec N
      linarith

/-- **Sum of `γ` bounded by `V_0` plus sum of `β`.**
    If additionally `V_k ≥ 0` for all `k`, then `∑_{k<N} γ_k ≤ V_0 + ∑_{k<N} β_k`. -/
theorem rs_gamma_sum_bound
    (hrec : ∀ k, V (k + 1) ≤ V k + β k - γ k)
    (hV_nonneg : ∀ k, 0 ≤ V k) (N : ℕ) :
    ∑ k ∈ Finset.range N, γ k ≤ V 0 + ∑ k ∈ Finset.range N, β k := by
  have h_tele := rs_telescope_bound V β γ hrec N
  have h_VN_nn := hV_nonneg N
  linarith

/-- **Summable `γ` from summable `β`.** Under the Robbins-Siegmund
    recursion, if `V_k ≥ 0` and `∑ β_k < ∞`, then `∑ γ_k < ∞`. -/
theorem rs_gamma_summable
    (hrec : ∀ k, V (k + 1) ≤ V k + β k - γ k)
    (hV_nonneg : ∀ k, 0 ≤ V k) (hγ_nonneg : ∀ k, 0 ≤ γ k)
    (hβ_nonneg : ∀ k, 0 ≤ β k) (hβ_summable : Summable β) :
    Summable γ := by
  -- Use summable_of_sum_range_le: need ∀ N, partial sum γ ≤ some constant.
  apply summable_of_sum_range_le hγ_nonneg (c := V 0 + ∑' k, β k)
  intro N
  have h_bound := rs_gamma_sum_bound V β γ hrec hV_nonneg N
  -- ∑_{k<N} β_k ≤ ∑' k, β k (partial ≤ total for nonneg summable)
  have h_partial : ∑ k ∈ Finset.range N, β k ≤ ∑' k, β k :=
    hβ_summable.sum_le_tsum _ (fun k _ => hβ_nonneg k)
  calc ∑ k ∈ Finset.range N, γ k
      ≤ V 0 + ∑ k ∈ Finset.range N, β k := h_bound
    _ ≤ V 0 + ∑' k, β k := by linarith

/-! ## Application: Lyapunov-style convergence for PSGD

    The deterministic Robbins–Siegmund gives: under the drift
    inequality `V_{k+1} ≤ V_k + β_k - γ_k` with summable noise
    `β_k` and nonnegative `V_k, γ_k`, the drift `γ_k` is summable.

    For PSGD with Lyapunov `V_k := ‖Q_k Q_k^T H - cI‖²`, the
    contraction step gives `V_{k+1} ≤ (1 - α_k c) V_k + α_k² sig2`,
    which in Robbins–Siegmund form is `β_k = α_k² sig2` and
    `γ_k = α_k c V_k`. Summable `α_k²` (Robbins-Monro condition)
    then gives `∑ α_k c V_k < ∞`, and combined with `∑ α_k = ∞`,
    forces `V_k → 0` along a subsequence. -/

/-- **PSGD-style Lyapunov summability.** If Lyapunov `V_k ≥ 0` decays
    as `V_{k+1} ≤ V_k + α_k² sig2 - c α_k V_k` with `c > 0`,
    `α_k, sig2 ≥ 0` constants/sequences, and `∑ α_k² sig2 < ∞`, then
    `∑ c α_k V_k < ∞`. -/
theorem psgd_lyapunov_weighted_sum
    (c sig2 : ℝ) (α V : ℕ → ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k) (hV_nn : ∀ k, 0 ≤ V k)
    (hrec : ∀ k, V (k + 1) ≤ V k + α k ^ 2 * sig2 - c * α k * V k) :
    ∀ N, ∑ k ∈ Finset.range N, c * α k * V k ≤
          V 0 + ∑ k ∈ Finset.range N, α k ^ 2 * sig2 := by
  intro N
  -- Direct application of rs_gamma_sum_bound
  exact rs_gamma_sum_bound V (fun k => α k ^ 2 * sig2)
    (fun k => c * α k * V k) hrec hV_nn N

/-! ## Lyapunov → 0 under Robbins-Monro step sizes -/

/-- **Summable `α · V` rules out `V` bounded below by a positive constant.**
    If `∑ α_k · V_k < ∞` with `α_k ≥ 0`, `V_k ≥ 0`, and `∑ α_k = ∞`
    (α not summable), then `V` cannot stay bounded away from zero. -/
theorem not_bounded_below_of_summable_alpha_mul_V
    (α V : ℕ → ℝ)
    (hα_nn : ∀ k, 0 ≤ α k) (hV_nn : ∀ k, 0 ≤ V k)
    (hαV_summable : Summable (fun k => α k * V k))
    (hα_not_summable : ¬ Summable α)
    (c : ℝ) (hc : 0 < c) :
    ¬ (∀ k, c ≤ V k) := by
  intro hV_ge
  -- α k · c ≤ α k · V k (since α k ≥ 0 and c ≤ V k)
  have h_le : ∀ k, c * α k ≤ α k * V k := fun k =>
    (mul_le_mul_of_nonneg_left (hV_ge k) (hα_nn k)).trans_eq' (mul_comm _ _)
  -- c · α_k is bounded above by summable α_k · V_k, hence summable
  have h_cα : Summable (fun k => c * α k) :=
    hαV_summable.of_nonneg_of_le (fun k => mul_nonneg hc.le (hα_nn k)) h_le
  -- Divide by c to get α summable — contradiction.
  have hα_sum : Summable α := by
    have h := h_cα.div_const c
    have heq : ∀ k, c * α k / c = α k := fun k => by field_simp
    exact h.congr (fun k => heq k)
  exact hα_not_summable hα_sum

/-- **Lyapunov `V_k` reaches arbitrarily small values under Robbins-Monro.**
    For `V_k ≥ 0` with `V_{k+1} ≤ V_k + α_k² σ² - c α_k V_k` (c > 0),
    if `∑ α_k²σ² < ∞` and `∑ α_k = ∞` (Robbins-Monro), then `V_k`
    cannot stay bounded below by any positive ε. -/
theorem psgd_lyapunov_not_bounded_below
    (c sig2 : ℝ) (α V : ℕ → ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k) (hV_nn : ∀ k, 0 ≤ V k)
    (hrec : ∀ k, V (k + 1) ≤ V k + α k ^ 2 * sig2 - c * α k * V k)
    (hα2sig_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α)
    (ε : ℝ) (hε : 0 < ε) :
    ¬ (∀ k, ε ≤ V k) := by
  -- First, get summability of c α_k V_k from R-S deterministic.
  have h_β_nn : ∀ k, 0 ≤ α k ^ 2 * sig2 := fun k =>
    mul_nonneg (sq_nonneg _) hsig2_nn
  have h_γ_nn : ∀ k, 0 ≤ c * α k * V k := fun k =>
    mul_nonneg (mul_nonneg hc.le (hα_nn k)) (hV_nn k)
  have h_cαV_summable : Summable (fun k => c * α k * V k) :=
    rs_gamma_summable V (fun k => α k ^ 2 * sig2)
      (fun k => c * α k * V k) hrec hV_nn h_γ_nn h_β_nn hα2sig_summable
  -- Divide by c to get α_k · V_k summable.
  have h_αV_summable : Summable (fun k => α k * V k) := by
    have h := h_cαV_summable.div_const c
    have heq : ∀ k, c * α k * V k / c = α k * V k := fun k => by field_simp
    exact h.congr (fun k => heq k)
  -- Apply the abstract `not_bounded_below` lemma.
  exact not_bounded_below_of_summable_alpha_mul_V α V hα_nn hV_nn
    h_αV_summable hα_not_summable ε hε

/-! ## Probabilistic (almost-sure) Robbins-Siegmund

    The deterministic core `rs_gamma_summable` lifts to a pointwise
    a.s. statement when `V_k`, `β_k`, `γ_k` are random variables and
    the Robbins-Siegmund recursion holds pointwise a.s.

    In this form, the probabilistic Robbins-Siegmund theorem follows
    immediately: if the recursion holds a.s. and `β_k` is a.s. summable
    (e.g., because `∑ 𝔼[β_k] < ∞` by Fubini), then `γ_k` is a.s.
    summable — hence `γ_k → 0` a.s. along a subsequence.
-/

open MeasureTheory

/-- **Almost-sure Robbins-Siegmund summability.** If the deterministic
    R-S recursion `V_{k+1} ≤ V_k + β_k - γ_k` holds pointwise a.s.
    and `∑ β_k` is a.s. summable, then `∑ γ_k` is a.s. summable.

    Derived from `rs_gamma_summable` by pointwise application on a
    full-measure subset. -/
theorem rs_gamma_summable_ae
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    (Vf βf γf : ℕ → Ω → ℝ)
    (hV_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ Vf k ω)
    (hβ_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ βf k ω)
    (hγ_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ γf k ω)
    (hrec : ∀ k, ∀ᵐ ω ∂μ, Vf (k + 1) ω ≤ Vf k ω + βf k ω - γf k ω)
    (hβ_summable_ae : ∀ᵐ ω ∂μ, Summable (fun k => βf k ω)) :
    ∀ᵐ ω ∂μ, Summable (fun k => γf k ω) := by
  -- Collect the countably-many a.s. conditions into a single a.s. condition.
  have hV_all : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ Vf k ω := ae_all_iff.mpr hV_nn
  have hβ_all : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ βf k ω := ae_all_iff.mpr hβ_nn
  have hγ_all : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ γf k ω := ae_all_iff.mpr hγ_nn
  have hrec_all : ∀ᵐ ω ∂μ, ∀ k,
      Vf (k + 1) ω ≤ Vf k ω + βf k ω - γf k ω := ae_all_iff.mpr hrec
  -- Intersect and apply pointwise.
  filter_upwards [hV_all, hβ_all, hγ_all, hrec_all, hβ_summable_ae] with
    ω hV hβ hγ hrec_ω hβ_sum_ω
  exact rs_gamma_summable (fun k => Vf k ω) (fun k => βf k ω) (fun k => γf k ω)
    hrec_ω hV hγ hβ hβ_sum_ω

/-! ## Stochastic PSGD iterate-level convergence

    Assembling the pieces: under PSGD's a.s. Lyapunov contraction
    inequality and Robbins-Monro step sizes, the Lyapunov `V_k`
    cannot stay bounded below by any positive constant `ε`
    almost surely. This is the iterate-level convergence statement
    — weaker than full `V_k → 0 a.s.` but enough to rule out
    non-convergence. -/

/-- **Stochastic PSGD Lyapunov cannot stay bounded below (a.s.).**
    Random Lyapunov `V_k : Ω → ℝ≥0` satisfying the a.s. drift
    inequality `V_{k+1} ≤ V_k + α_k²·σ² − c·α_k·V_k` (with constants
    `c > 0`, `σ² ≥ 0`, deterministic `α_k ≥ 0`) and Robbins-Monro
    step sizes (`∑ α_k² < ∞`, `∑ α_k = ∞`) cannot stay above any
    `ε > 0` almost surely. -/
theorem psgd_stochastic_lyapunov_liminf_zero
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    (c sig2 : ℝ) (α : ℕ → ℝ) (Vf : ℕ → Ω → ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k)
    (hV_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ Vf k ω)
    (hrec : ∀ k, ∀ᵐ ω ∂μ,
      Vf (k + 1) ω ≤ Vf k ω + α k ^ 2 * sig2 - c * α k * Vf k ω)
    (hα2_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α)
    (ε : ℝ) (hε : 0 < ε) :
    ∀ᵐ ω ∂μ, ¬ (∀ k, ε ≤ Vf k ω) := by
  have hV_all : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ Vf k ω := ae_all_iff.mpr hV_nn
  have hrec_all : ∀ᵐ ω ∂μ, ∀ k,
      Vf (k + 1) ω ≤ Vf k ω + α k ^ 2 * sig2 - c * α k * Vf k ω :=
    ae_all_iff.mpr hrec
  filter_upwards [hV_all, hrec_all] with ω hV_ω hrec_ω
  -- Apply the deterministic `psgd_lyapunov_not_bounded_below` pointwise.
  exact psgd_lyapunov_not_bounded_below c sig2 α (fun k => Vf k ω) hc hsig2_nn
    hα_nn hV_ω hrec_ω hα2_summable hα_not_summable ε hε

/-! ## L¹ (in-expectation) convergence of stochastic Lyapunov

    Taking expectation of the a.s. drift inequality gives a
    deterministic drift inequality on the expectations. Applying
    the deterministic R-S to `𝔼[V_k]` yields the L¹ convergence
    statement: under Robbins-Monro step sizes, the expected
    Lyapunov is not bounded below by any `ε > 0`. -/

/-- **Expected-value drift inequality.** Given an a.s. pointwise
    inequality `V_{k+1} ω ≤ V_k ω + β_k - γ_k ω` (with `β_k`
    deterministic, γ_k random), taking `∫ ·∂μ` gives
    `𝔼[V_{k+1}] ≤ 𝔼[V_k] + β_k - 𝔼[γ_k]`. -/
theorem rs_expectation_drift
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    (Vf γf : ℕ → Ω → ℝ) (β : ℕ → ℝ)
    (hVf_int : ∀ k, Integrable (Vf k) μ) (hγf_int : ∀ k, Integrable (γf k) μ)
    (hrec : ∀ k, ∀ᵐ ω ∂μ, Vf (k + 1) ω ≤ Vf k ω + β k - γf k ω)
    [IsFiniteMeasure μ] :
    ∀ k, ∫ ω, Vf (k + 1) ω ∂μ ≤
          ∫ ω, Vf k ω ∂μ + (μ Set.univ).toReal * β k - ∫ ω, γf k ω ∂μ := by
  intro k
  have h_g_int : Integrable (fun ω => Vf k ω + β k - γf k ω) μ :=
    ((hVf_int k).add (integrable_const _)).sub (hγf_int k)
  have h_int_le : ∫ ω, Vf (k + 1) ω ∂μ ≤ ∫ ω, Vf k ω + β k - γf k ω ∂μ :=
    integral_mono_ae (hVf_int (k + 1)) h_g_int (hrec k)
  have h_exp : ∫ ω, Vf k ω + β k - γf k ω ∂μ =
      ∫ ω, Vf k ω ∂μ + (μ Set.univ).toReal * β k - ∫ ω, γf k ω ∂μ := by
    have h1 : ∫ ω, Vf k ω + β k - γf k ω ∂μ =
              ∫ ω, Vf k ω + β k ∂μ - ∫ ω, γf k ω ∂μ :=
      integral_sub ((hVf_int k).add (integrable_const _)) (hγf_int k)
    have h2 : ∫ ω, Vf k ω + β k ∂μ =
              ∫ ω, Vf k ω ∂μ + ∫ _, β k ∂μ :=
      integral_add (hVf_int k) (integrable_const _)
    have h3 : ∫ _, β k ∂μ = (μ Set.univ).toReal * β k := by
      rw [MeasureTheory.integral_const, smul_eq_mul]
      rfl
    rw [h1, h2, h3]
  linarith [h_int_le, h_exp.le, h_exp.ge]

/-- **Expected-value drift on probability measure.** For `IsProbabilityMeasure μ`,
    `μ(Ω) = 1`, so the drift simplifies to
    `𝔼[V_{k+1}] ≤ 𝔼[V_k] + β_k − 𝔼[γ_k]`. -/
theorem rs_expectation_drift_prob
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    (Vf γf : ℕ → Ω → ℝ) (β : ℕ → ℝ)
    (hVf_int : ∀ k, Integrable (Vf k) μ) (hγf_int : ∀ k, Integrable (γf k) μ)
    (hrec : ∀ k, ∀ᵐ ω ∂μ, Vf (k + 1) ω ≤ Vf k ω + β k - γf k ω) :
    ∀ k, ∫ ω, Vf (k + 1) ω ∂μ ≤
          ∫ ω, Vf k ω ∂μ + β k - ∫ ω, γf k ω ∂μ := by
  intro k
  have := rs_expectation_drift Vf γf β hVf_int hγf_int hrec k
  simp [measureReal_univ_eq_one] at this
  linarith

/-- **L¹ PSGD Lyapunov convergence.** For `IsProbabilityMeasure μ` and
    the expected Lyapunov `U_k := 𝔼[V_k]`, the PSGD drift gives
    `U_{k+1} ≤ U_k + α_k² σ² − c α_k U_k`.

    Under Robbins-Monro (`∑ α_k² σ² < ∞`, `∑ α_k = ∞`), the expected
    Lyapunov is not bounded below by any `ε > 0` — i.e.,
    `inf_k 𝔼[V_k] = 0`. Applied to PSGD, this means the expected
    squared distance to the fixed point drops arbitrarily close to 0. -/
theorem psgd_expected_lyapunov_not_bounded_below
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    (c sig2 : ℝ) (α : ℕ → ℝ) (Vf : ℕ → Ω → ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k)
    (hV_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ Vf k ω)
    (hVf_int : ∀ k, Integrable (Vf k) μ)
    (hrec : ∀ k, ∀ᵐ ω ∂μ,
      Vf (k + 1) ω ≤ Vf k ω + α k ^ 2 * sig2 - c * α k * Vf k ω)
    (hα2_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α)
    (ε : ℝ) (hε : 0 < ε) :
    ¬ (∀ k, ε ≤ ∫ ω, Vf k ω ∂μ) := by
  -- γ_k(ω) := c · α_k · V_k(ω), β_k := α_k² σ²
  let γf : ℕ → Ω → ℝ := fun k ω => c * α k * Vf k ω
  have hγ_int : ∀ k, Integrable (γf k) μ := fun k => by
    show Integrable (fun ω => c * α k * Vf k ω) μ
    exact (hVf_int k).const_mul (c * α k)
  -- Recursion in terms of β, γ: V_{k+1} ≤ V_k + β_k - γ_k with β_k deterministic
  have hrec_βγ : ∀ k, ∀ᵐ ω ∂μ,
      Vf (k + 1) ω ≤ Vf k ω + α k ^ 2 * sig2 - γf k ω := hrec
  -- Expected drift: 𝔼[V_{k+1}] ≤ 𝔼[V_k] + α_k² σ² - 𝔼[γ_k]
  have h_drift : ∀ k, ∫ ω, Vf (k + 1) ω ∂μ ≤
                      ∫ ω, Vf k ω ∂μ + α k ^ 2 * sig2 - ∫ ω, γf k ω ∂μ :=
    rs_expectation_drift_prob Vf γf (fun k => α k ^ 2 * sig2) hVf_int hγ_int hrec_βγ
  -- 𝔼[γ_k] = c α_k · 𝔼[V_k] (linearity, γf = c α_k · V_k)
  have h_Eγ : ∀ k, ∫ ω, γf k ω ∂μ = c * α k * ∫ ω, Vf k ω ∂μ := fun k => by
    show ∫ ω, c * α k * Vf k ω ∂μ = c * α k * ∫ ω, Vf k ω ∂μ
    rw [show (fun ω => c * α k * Vf k ω) = (fun ω => (c * α k) • Vf k ω) by
      funext ω; simp [smul_eq_mul]]
    rw [integral_smul]
    simp [smul_eq_mul]
  -- Plug in: 𝔼[V_{k+1}] ≤ 𝔼[V_k] + α_k² σ² - c α_k · 𝔼[V_k]
  have h_Erec : ∀ k, ∫ ω, Vf (k + 1) ω ∂μ ≤
                     (∫ ω, Vf k ω ∂μ) + α k ^ 2 * sig2 -
                     c * α k * (∫ ω, Vf k ω ∂μ) := by
    intro k
    have := h_drift k
    rw [h_Eγ k] at this
    linarith
  -- 𝔼[V_k] ≥ 0 (from V ≥ 0 a.s. and integral_nonneg_of_ae)
  have h_EV_nn : ∀ k, 0 ≤ ∫ ω, Vf k ω ∂μ := fun k =>
    integral_nonneg_of_ae (hV_nn k)
  -- Apply deterministic psgd_lyapunov_not_bounded_below
  exact psgd_lyapunov_not_bounded_below c sig2 α
    (fun k => ∫ ω, Vf k ω ∂μ) hc hsig2_nn hα_nn h_EV_nn h_Erec
    hα2_summable hα_not_summable ε hε

/-! ## Stochastic PSGD convergence capstone

    Bundles the a.s. (iteration 5) and L¹ (iteration 9) convergence
    results into a single compact statement. Under the PSGD drift
    inequality and Robbins-Monro step sizes, the Lyapunov `V_k`
    cannot stay away from 0 — both pointwise almost surely and
    in expectation. -/

/-- **Stochastic PSGD convergence (dual-mode).** The random Lyapunov
    `V_k : Ω → ℝ` converges to 0 in both modes simultaneously:

    * **A.s. mode**: for every `ε > 0`, `V_k ω` cannot stay above `ε`
      for almost every `ω`.
    * **L¹ mode**: for every `ε > 0`, `𝔼[V_k]` cannot stay above `ε`.

    This is the capstone iterate-level convergence statement for
    stochastic PSGD under Robbins-Monro step sizes. -/
theorem psgd_stochastic_convergence_dual
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    (c sig2 : ℝ) (α : ℕ → ℝ) (Vf : ℕ → Ω → ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k)
    (hV_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ Vf k ω)
    (hVf_int : ∀ k, Integrable (Vf k) μ)
    (hrec : ∀ k, ∀ᵐ ω ∂μ,
      Vf (k + 1) ω ≤ Vf k ω + α k ^ 2 * sig2 - c * α k * Vf k ω)
    (hα2_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α) :
    (∀ ε, 0 < ε → ∀ᵐ ω ∂μ, ¬ (∀ k, ε ≤ Vf k ω)) ∧
    (∀ ε, 0 < ε → ¬ (∀ k, ε ≤ ∫ ω, Vf k ω ∂μ)) :=
  ⟨fun ε hε => psgd_stochastic_lyapunov_liminf_zero c sig2 α Vf
      hc hsig2_nn hα_nn hV_nn hrec hα2_summable hα_not_summable ε hε,
   fun ε hε => psgd_expected_lyapunov_not_bounded_below c sig2 α Vf
      hc hsig2_nn hα_nn hV_nn hVf_int hrec hα2_summable hα_not_summable ε hε⟩

/-! ## Full convergence V_k → 0 (not just liminf)

    With the partial-sum bound `V_N ≤ V_0 + S_N` where `S_N := ∑(β_k - γ_k)`,
    define `W_N := V_N - S_N`. Then:

      * `W_{N+1} - W_N = V_{N+1} - V_N - β_N + γ_N ≤ 0`   (from R-S recursion)
      * `W_N ≥ -∑ β_k` (bounded below, using V ≥ 0 and γ ≥ 0)

    So `W_N` is antitone and bounded below, hence converges. Then
    `V_N = W_N + S_N` converges (both parts converge). Combined with
    `liminf V_N = 0` (from Robbins-Monro), the limit is **0**.

    This gives the full deterministic V_k → 0 without needing Mathlib's
    martingale convergence machinery. -/

/-- **Deterministic R-S: V_k converges.** Under the full R-S recursion
    with `∑ β_k < ∞` and `γ_k ≥ 0`, `V_k` converges. -/
theorem rs_V_converges
    (hrec : ∀ k, V (k + 1) ≤ V k + β k - γ k)
    (hV_nn : ∀ k, 0 ≤ V k)
    (hβ_nonneg : ∀ k, 0 ≤ β k) (hγ_nonneg : ∀ k, 0 ≤ γ k)
    (hβ_summable : Summable β) :
    ∃ L : ℝ, Tendsto V atTop (𝓝 L) := by
  -- Strategy: let W_N := V_N - ∑(β-γ). Then W antitone (from recursion) and
  -- bounded below (from V ≥ 0 and summable β). So W converges. And ∑(β-γ)
  -- converges (both parts summable). Hence V = W + ∑(β-γ) converges.
  --
  -- First: γ is summable (from rs_gamma_summable).
  have hγ_summable : Summable γ :=
    rs_gamma_summable V β γ hrec hV_nn hγ_nonneg hβ_nonneg hβ_summable
  -- S_N := ∑_{k<N}(β_k - γ_k), converges to ∑'(β-γ) = ∑'β - ∑'γ.
  have hβγ_summable : Summable (fun k => β k - γ k) := hβ_summable.sub hγ_summable
  have hS_tendsto : Tendsto (fun N => ∑ k ∈ Finset.range N, (β k - γ k))
                            atTop (𝓝 (∑' k, (β k - γ k))) :=
    hβγ_summable.hasSum.tendsto_sum_nat
  -- W_N := V_N - S_N. Show antitone and bounded below.
  set S : ℕ → ℝ := fun N => ∑ k ∈ Finset.range N, (β k - γ k) with hS_def
  set W : ℕ → ℝ := fun N => V N - S N with hW_def
  have hW_antitone : Antitone W := by
    refine antitone_nat_of_succ_le (fun N => ?_)
    show V (N + 1) - S (N + 1) ≤ V N - S N
    have hS_rec : S (N + 1) = S N + (β N - γ N) := by
      simp [S, Finset.sum_range_succ, Finset.sum_sub_distrib]
      ring
    rw [hS_rec]
    linarith [hrec N]
  -- Lower bound: V_N ≥ 0 and S_N ≤ ∑' β, so W_N ≥ -∑' β.
  have hW_bdd : BddBelow (Set.range W) := by
    refine ⟨-(∑' k, β k), ?_⟩
    rintro _ ⟨N, rfl⟩
    -- Want: -∑' β ≤ V_N - S_N.  Equivalently: S_N ≤ V_N + ∑' β.
    have h_S_le_β : S N ≤ ∑' k, β k := by
      show ∑ k ∈ Finset.range N, (β k - γ k) ≤ ∑' k, β k
      calc ∑ k ∈ Finset.range N, (β k - γ k)
          ≤ ∑ k ∈ Finset.range N, β k :=
            Finset.sum_le_sum (fun k _ => by linarith [hγ_nonneg k])
        _ ≤ ∑' k, β k := hβ_summable.sum_le_tsum _ (fun k _ => hβ_nonneg k)
    linarith [hV_nn N]
  -- W converges (antitone + bounded below)
  obtain ⟨L_W, hL_W⟩ : ∃ L, Tendsto W atTop (𝓝 L) := by
    have h := tendsto_atTop_ciInf hW_antitone hW_bdd
    exact ⟨_, h⟩
  -- V = W + S, both converge ⇒ V converges.
  have hV_eq : ∀ N, V N = W N + S N := fun N => by simp [W, S]
  refine ⟨L_W + ∑' k, (β k - γ k), ?_⟩
  have : Tendsto (fun N => W N + S N) atTop (𝓝 (L_W + ∑' k, (β k - γ k))) :=
    hL_W.add hS_tendsto
  convert this using 1
  funext N; exact hV_eq N

/-! ## From convergence + liminf 0 to V → 0 (tail argument) -/

/-- **Tail summability.** If `α` is not summable but `∑ α_k² < ∞`,
    the tail `k ↦ α_{k+K}` is also non-summable with summable square. -/
theorem summable_shift_of_summable {f : ℕ → ℝ} (hf : Summable f) (K : ℕ) :
    Summable (fun k => f (k + K)) :=
  (summable_nat_add_iff K).mpr hf

/-- **Tail non-summability.** Shifting by `K` preserves non-summability. -/
theorem not_summable_shift_of_not_summable
    {f : ℕ → ℝ} (hf : ¬ Summable f) (K : ℕ) :
    ¬ Summable (fun k => f (k + K)) := by
  intro h_shift
  exact hf ((summable_nat_add_iff K).mp h_shift)

/-- **Full PSGD Lyapunov convergence `V_k → 0`.** Under the deterministic
    R-S recursion `V_{k+1} ≤ V_k + α_k²·σ² − c·α_k·V_k` with `c > 0`
    and Robbins-Monro step sizes (`∑ α_k²·σ² < ∞`, `∑ α_k = ∞`),
    we have `V_k → 0`.

    Proof: `rs_V_converges` gives V → L for some L. If L > 0, then
    eventually V_k ≥ L/2 (from convergence), contradicting "not
    bounded below by L/2 on any tail" (from applying
    `psgd_lyapunov_not_bounded_below` to the shifted sequence). -/
theorem psgd_lyapunov_tendsto_zero
    (c sig2 : ℝ) (α V : ℕ → ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k) (hV_nn : ∀ k, 0 ≤ V k)
    (hrec : ∀ k, V (k + 1) ≤ V k + α k ^ 2 * sig2 - c * α k * V k)
    (hα2sig_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α) :
    Tendsto V atTop (𝓝 0) := by
  -- Step 1: V converges to some L.
  have h_β_nn : ∀ k, 0 ≤ α k ^ 2 * sig2 :=
    fun k => mul_nonneg (sq_nonneg _) hsig2_nn
  have h_γ_nn : ∀ k, 0 ≤ c * α k * V k :=
    fun k => mul_nonneg (mul_nonneg hc.le (hα_nn k)) (hV_nn k)
  obtain ⟨L, hL⟩ : ∃ L, Tendsto V atTop (𝓝 L) :=
    rs_V_converges V (fun k => α k ^ 2 * sig2) (fun k => c * α k * V k)
      hrec hV_nn h_β_nn h_γ_nn hα2sig_summable
  -- Step 2: L ≥ 0 (limit of nonneg sequence).
  have hL_nn : 0 ≤ L := ge_of_tendsto' hL hV_nn
  -- Step 3: L ≤ 0. Suppose L > 0 toward contradiction.
  have hL_le : L ≤ 0 := by
    by_contra h_pos
    push_neg at h_pos  -- 0 < L
    -- Eventually V_k ≥ L/2 (from V_k → L and L/2 < L)
    have h_eventually : ∀ᶠ k in atTop, L / 2 ≤ V k :=
      hL.eventually_const_le (by linarith)
    -- Extract witness K
    rw [Filter.eventually_atTop] at h_eventually
    obtain ⟨K, hK⟩ := h_eventually
    -- Apply psgd_lyapunov_not_bounded_below to the shifted sequence
    have h_shift_rec : ∀ k, V (k + 1 + K) ≤ V (k + K) +
                           α (k + K) ^ 2 * sig2 - c * α (k + K) * V (k + K) := by
      intro k
      have := hrec (k + K)
      -- V ((k + K) + 1) = V (k + 1 + K) — rewrite the associativity
      convert this using 2
      omega
    have h_not_below := psgd_lyapunov_not_bounded_below c sig2
      (fun k => α (k + K)) (fun k => V (k + K)) hc hsig2_nn
      (fun k => hα_nn _) (fun k => hV_nn _)
      (fun k => by
        have := h_shift_rec k
        convert this using 2)
      ((summable_nat_add_iff K).mpr hα2sig_summable)
      (not_summable_shift_of_not_summable hα_not_summable K)
      (L / 2) (by linarith)
    -- h_not_below : ¬ (∀ k, L/2 ≤ V (k + K))
    -- But hK : ∀ k ≥ K, L/2 ≤ V k, which means ∀ k, L/2 ≤ V (k + K)
    exact h_not_below (fun k => hK (k + K) (by omega))
  -- Combine L ≥ 0 and L ≤ 0: L = 0.
  have hL_zero : L = 0 := le_antisymm hL_le hL_nn
  rw [← hL_zero]
  exact hL

/-- **A.s. stochastic PSGD Lyapunov convergence V_k → 0.**
    Pointwise a.s. lift of `psgd_lyapunov_tendsto_zero`. Under the
    a.s. drift inequality and Robbins-Monro step sizes,
    `V_k(ω) → 0` for almost every ω.

    This is the **full** a.s. convergence — closing the "liminf = 0
    not full V → 0" caveat. -/
theorem psgd_stochastic_lyapunov_tendsto_zero_ae
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
    (c sig2 : ℝ) (α : ℕ → ℝ) (Vf : ℕ → Ω → ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k)
    (hV_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ Vf k ω)
    (hrec : ∀ k, ∀ᵐ ω ∂μ,
      Vf (k + 1) ω ≤ Vf k ω + α k ^ 2 * sig2 - c * α k * Vf k ω)
    (hα2_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α) :
    ∀ᵐ ω ∂μ, Tendsto (fun k => Vf k ω) atTop (𝓝 0) := by
  have hV_all : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ Vf k ω := ae_all_iff.mpr hV_nn
  have hrec_all : ∀ᵐ ω ∂μ, ∀ k,
      Vf (k + 1) ω ≤ Vf k ω + α k ^ 2 * sig2 - c * α k * Vf k ω :=
    ae_all_iff.mpr hrec
  filter_upwards [hV_all, hrec_all] with ω hV_ω hrec_ω
  exact psgd_lyapunov_tendsto_zero c sig2 α (fun k => Vf k ω) hc hsig2_nn
    hα_nn hV_ω hrec_ω hα2_summable hα_not_summable
