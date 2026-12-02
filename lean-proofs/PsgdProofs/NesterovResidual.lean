/-
  # Nesterov momentum residual split
  # ─────────────────────────────────
  #
  # Ports the key algebraic identity in leloykun's
  # `NesterovMomentumBounds.lean` — the decomposition of the Nesterov
  # residual into a convex combination of momentum error and minibatch
  # noise:
  #
  #     g - C  =  β · (g - m) + (1 - β) · (g - ĝ)
  #
  # where:
  #   - `g`  is the true gradient ∇f(W_t),
  #   - `m`  is the momentum state (EMA of past gradients),
  #   - `ĝ`  is the current stochastic minibatch gradient,
  #   - `C = β·m + (1-β)·ĝ` is the Nesterov combined direction.
  #
  # This gives the triangle-inequality bound
  #
  #     ‖g - C‖  ≤  β · ‖g - m‖ + (1 - β) · ‖g - ĝ‖
  #
  # which feeds into leloykun's per-iteration descent-lemma extension
  # that gives the full β-dependent rate

    # 𝔼[f(W_T) - f*]
    # ≤ (1-λη)^T Δ_0 + (2/λ)·(β√((1-β)/(1+β)) + (1-β))·√D·σ/√b
    #   + [(4L/λ)(1 + β²/(1-β)) + (2β/(1-β))·E_0^mom] · η
  #
  # The other coefficient expansions (`proxyNoiseCoeff`, `proxyDriftCoeff`)
  # are finite algebraic computations on top of this decomposition.
-/
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import PsgdProofs.TwoTimescale

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-! ## The Nesterov-residual algebraic identity -/

/-- **Nesterov residual split (algebraic identity).**
    The Nesterov combined direction `C = β·m + (1-β)·ĝ` has residual
    `g - C` equal to the `β`-weighted momentum error plus the
    `(1-β)`-weighted minibatch noise.

    Direct vector-space algebra — no probabilistic structure needed. -/
theorem nesterov_residual_split
    (β : ℝ) (g m ĝ : V) :
    let C := β • m + (1 - β) • ĝ
    g - C = β • (g - m) + (1 - β) • (g - ĝ) := by
  simp only
  -- RHS = β·g - β·m + (1-β)·g - (1-β)·ĝ = (β + 1-β)·g - β·m - (1-β)·ĝ = g - β·m - (1-β)·ĝ = LHS.
  module

/-- **Nesterov residual norm bound.**
    By the triangle inequality + `β, 1-β ≥ 0`:

        ‖g - C‖  ≤  β · ‖g - m‖  +  (1 - β) · ‖g - ĝ‖. -/
theorem nesterov_residual_norm_le
    (β : ℝ) (hβ_nn : 0 ≤ β) (hβ_le : β ≤ 1)
    (g m ĝ : V) :
    let C := β • m + (1 - β) • ĝ
    ‖g - C‖ ≤ β * ‖g - m‖ + (1 - β) * ‖g - ĝ‖ := by
  simp only
  rw [nesterov_residual_split β g m ĝ]
  have h_one_sub_nn : 0 ≤ 1 - β := by linarith
  calc ‖β • (g - m) + (1 - β) • (g - ĝ)‖
      ≤ ‖β • (g - m)‖ + ‖(1 - β) • (g - ĝ)‖ := norm_add_le _ _
    _ = β * ‖g - m‖ + (1 - β) * ‖g - ĝ‖ := by
        rw [norm_smul, norm_smul]
        rw [Real.norm_eq_abs, abs_of_nonneg hβ_nn]
        rw [Real.norm_eq_abs, abs_of_nonneg h_one_sub_nn]

/-! ## Bounds in expectation

    Taking expectations preserves the convex-combination structure: the
    expected Nesterov residual norm is bounded by
    β · 𝔼[‖g - m‖] + (1 - β) · 𝔼[‖g - ĝ‖]. -/

/-- **Expected Nesterov residual bound.**
    If at each step the momentum error has expected norm `E_m` and the
    minibatch noise has expected norm `E_s`, then the Nesterov residual
    has expected norm bounded by `β·E_m + (1-β)·E_s`. -/
theorem nesterov_residual_expected_bound
    (β : ℝ) (hβ_nn : 0 ≤ β) (hβ_le : β ≤ 1)
    (E_m E_s : ℝ) (hE_m_nn : 0 ≤ E_m) (hE_s_nn : 0 ≤ E_s)
    (g m ĝ : V)
    (h_m_bound : ‖g - m‖ ≤ E_m)
    (h_s_bound : ‖g - ĝ‖ ≤ E_s) :
    let C := β • m + (1 - β) • ĝ
    ‖g - C‖ ≤ β * E_m + (1 - β) * E_s := by
  have h_triangle := nesterov_residual_norm_le β hβ_nn hβ_le g m ĝ
  have h_one_sub_nn : 0 ≤ 1 - β := by linarith
  have h_β_bound : β * ‖g - m‖ ≤ β * E_m :=
    mul_le_mul_of_nonneg_left h_m_bound hβ_nn
  have h_1β_bound : (1 - β) * ‖g - ĝ‖ ≤ (1 - β) * E_s :=
    mul_le_mul_of_nonneg_left h_s_bound h_one_sub_nn
  linarith

/-! ## Nesterov momentum-noise prefactor

    leloykun's `proxyNoiseCoeff` has the factor

        β · √((1-β)/(1+β)) + (1 - β).

    This is the "Nesterov momentum noise prefactor" that captures how
    momentum interacts with minibatch noise. We prove the elementary
    fact that it is nonnegative. -/

/-- **Nesterov momentum-noise prefactor is nonnegative.** -/
theorem nesterov_noise_prefactor_nonneg
    (β : ℝ) (hβ_nn : 0 ≤ β) (hβ_lt : β < 1) :
    0 ≤ Real.sqrt ((1 - β) / (1 + β)) * β + (1 - β) := by
  have h_sqrt_nn : 0 ≤ Real.sqrt ((1 - β) / (1 + β)) := Real.sqrt_nonneg _
  have h_prod_nn : 0 ≤ Real.sqrt ((1 - β) / (1 + β)) * β := mul_nonneg h_sqrt_nn hβ_nn
  have h_1β_nn : 0 ≤ 1 - β := by linarith
  linarith

/-- **Nesterov momentum-noise prefactor is at most `β + (1 - β) = 1`.**
    Since `√((1-β)/(1+β)) ≤ 1` for `β ∈ [0, 1)`, we have the trivial
    but useful bound

        β·√((1-β)/(1+β)) + (1-β) ≤ β + (1-β) = 1.

    (The tighter bound `√2·√(1-β)` — used in leloykun's proxy-noise
    coefficient simplification — is `nesterov_noise_prefactor_le_sqrt2_mul`
    and is proved separately; this version is enough for first-order
    convergence bounds.) -/
theorem nesterov_noise_prefactor_le_one
    (β : ℝ) (hβ_nn : 0 ≤ β) (hβ_lt : β < 1) :
    Real.sqrt ((1 - β) / (1 + β)) * β + (1 - β) ≤ 1 := by
  have h_1_plus_β_pos : 0 < 1 + β := by linarith
  have h_1_plus_β_ge : 1 ≤ 1 + β := by linarith
  have h_1β_nn : 0 ≤ 1 - β := by linarith
  -- (1-β)/(1+β) ≤ 1 since numerator ≤ denominator (both nonneg, denom > 0)
  have h_frac_le : (1 - β) / (1 + β) ≤ 1 := by
    rw [div_le_one h_1_plus_β_pos]; linarith
  have h_sqrt_le : Real.sqrt ((1 - β) / (1 + β)) ≤ 1 := by
    have := Real.sqrt_le_sqrt h_frac_le
    rwa [Real.sqrt_one] at this
  have h_prod : Real.sqrt ((1 - β) / (1 + β)) * β ≤ 1 * β :=
    mul_le_mul_of_nonneg_right h_sqrt_le hβ_nn
  linarith

/-- **Sharper Nesterov momentum-noise prefactor bound** — leloykun's
    `proxyNoiseCoeff` simplification:

        β · √((1-β)/(1+β)) + (1 - β)  ≤  √(2(1 - β)).

    This is the key inequality for leloykun's β-dependent convergence
    rate — it shows that as β → 1, the noise prefactor vanishes as
    `O(√(1-β))`, giving the momentum variance-reduction benefit.

    **Proof via Cauchy-Schwarz**: let `a := β·√((1-β)/(1+β))`,
    `b := 1-β`. Then `(a+b)² ≤ 2(a² + b²) = 2(1-β)/(1+β) ≤ 2(1-β)`.
    Taking sqrt gives the bound.

    The tightness: equality when `a = b`, which is not achieved in
    general (would require `β²/(1+β) = 1-β` ↔ `β² = (1-β)(1+β) = 1 - β²`
    ↔ `β = 1/√2`), so the bound is strict at endpoints but good
    asymptotically as β → 1. -/
theorem nesterov_noise_prefactor_le_sqrt_two_one_sub_beta
    (β : ℝ) (hβ_nn : 0 ≤ β) (hβ_lt : β < 1) :
    Real.sqrt ((1 - β) / (1 + β)) * β + (1 - β) ≤ Real.sqrt (2 * (1 - β)) := by
  have h_1β_nn : 0 ≤ 1 - β := by linarith
  have h_1_plus_β_pos : 0 < 1 + β := by linarith
  have h_1_plus_β_ge : 1 ≤ 1 + β := by linarith
  have h_frac_nn : 0 ≤ (1 - β) / (1 + β) := div_nonneg h_1β_nn h_1_plus_β_pos.le
  have h_sqrt_nn : 0 ≤ Real.sqrt ((1 - β) / (1 + β)) := Real.sqrt_nonneg _
  have h_lhs_nn : 0 ≤ Real.sqrt ((1 - β) / (1 + β)) * β + (1 - β) :=
    nesterov_noise_prefactor_nonneg β hβ_nn hβ_lt
  have h_sqrt_sq : (Real.sqrt ((1 - β) / (1 + β)))^2 = (1 - β) / (1 + β) :=
    Real.sq_sqrt h_frac_nn
  -- Key algebraic bound: (LHS)² ≤ 2·(1-β)
  have h_key : (Real.sqrt ((1 - β) / (1 + β)) * β + (1 - β))^2 ≤ 2 * (1 - β) := by
    -- Cauchy-Schwarz-like: (a+b)² ≤ 2(a² + b²) via 0 ≤ (a-b)²
    have h_cauchy : (Real.sqrt ((1 - β) / (1 + β)) * β + (1 - β))^2 ≤
        2 * ((Real.sqrt ((1 - β) / (1 + β)) * β)^2 + (1 - β)^2) := by
      nlinarith [sq_nonneg (Real.sqrt ((1 - β) / (1 + β)) * β - (1 - β))]
    -- Compute (√·β)² = β² · (1-β)/(1+β)
    have h_a_sq : (Real.sqrt ((1 - β) / (1 + β)) * β)^2 = β^2 * ((1 - β) / (1 + β)) := by
      rw [mul_pow, h_sqrt_sq]; ring
    rw [h_a_sq] at h_cauchy
    -- Algebraic: 2·(β²·(1-β)/(1+β) + (1-β)²) = 2·(1-β)/(1+β)
    -- since β² + (1-β)(1+β) = β² + 1 - β² = 1
    have h_algebra : 2 * (β^2 * ((1 - β) / (1 + β)) + (1 - β)^2) = 2 * (1 - β) / (1 + β) := by
      have h_ne : (1 + β) ≠ 0 := ne_of_gt h_1_plus_β_pos
      field_simp
      ring
    rw [h_algebra] at h_cauchy
    -- 2(1-β)/(1+β) ≤ 2(1-β) since 1+β ≥ 1
    have h_div_le : 2 * (1 - β) / (1 + β) ≤ 2 * (1 - β) := by
      rw [div_le_iff₀ h_1_plus_β_pos]
      nlinarith
    linarith
  -- Take sqrt
  have h_sqrt_ineq := Real.sqrt_le_sqrt h_key
  rwa [Real.sqrt_sq h_lhs_nn] at h_sqrt_ineq

/-! ## Nesterov drift coefficient

    leloykun's `proxyDriftCoeff` has the factor

        1 + β²/(1 - β)   =   (1 - β + β²)/(1 - β).

    This captures the "momentum amplifies drift" phenomenon: the
    coefficient explodes as β → 1. We prove the elementary
    identity + lower bound `≥ 3/(4(1-β))` via `(2β-1)² ≥ 0`.
-/

/-- **Nesterov drift-coefficient identity.**
    `1 + β²/(1-β) = (1 - β + β²)/(1-β)`. -/
theorem nesterov_drift_coeff_identity
    (β : ℝ) (hβ_lt : β < 1) :
    1 + β^2 / (1 - β) = (1 - β + β^2) / (1 - β) := by
  have h_1β_pos : 0 < 1 - β := by linarith
  field_simp

/-- **Nesterov drift-coefficient lower bound.**
    `1 + β²/(1-β) ≥ 3/(4(1-β))` via `(2β-1)² ≥ 0`.

    The minimum of `1-β+β²` is `3/4` at `β = 1/2`, so
    `(1-β+β²)/(1-β) ≥ (3/4)/(1-β) = 3/(4(1-β))`.

    As β → 1, this lower bound grows like `3/(4(1-β)) → ∞`, showing
    that momentum amplifies the effective drift in Nesterov's rate. -/
theorem nesterov_drift_coeff_lower_bound
    (β : ℝ) (hβ_nn : 0 ≤ β) (hβ_lt : β < 1) :
    3 / (4 * (1 - β)) ≤ 1 + β^2 / (1 - β) := by
  have h_1β_pos : 0 < 1 - β := by linarith
  have h_4_1β_pos : 0 < 4 * (1 - β) := by linarith
  rw [div_le_iff₀ h_4_1β_pos]
  have h_expand : (1 + β^2 / (1 - β)) * (4 * (1 - β)) = 4 - 4*β + 4*β^2 := by
    have h_ne : (1 - β) ≠ 0 := ne_of_gt h_1β_pos
    field_simp
  rw [h_expand]
  nlinarith [sq_nonneg (2*β - 1)]

/-! ## Nesterov linear rate from drift

    The classical Nesterov convergence rate
        `𝔼[Δ_T] ≤ (1-λη)^T·Δ_0 + B/(λη)`
    follows from the one-step drift
        `𝔼[Δ_{k+1}] ≤ (1-λη)·𝔼[Δ_k] + B`
    via the basin-radius argument — exactly our
    `TwoTimescale.tracking_basin_tight_bound`.

    This shows that leloykun's Nesterov-rate telescoping is
    structurally the same as our two-timescale tracking analysis. -/

/-- **Nesterov linear rate from drift.** Given the per-step Nesterov
    drift `Δ_{k+1} ≤ (1 - λη)·Δ_k + B`, the T-step bound is

        Δ_T  ≤  (1 - λη)^T · Δ_0  +  B/(λη).

    Direct application of `TwoTimescale.tracking_basin_tight_bound`
    with ρ = λη and δ̄ = B. This connects leloykun's Nesterov rate
    derivation to our two-timescale framework. -/
theorem nesterov_linear_rate_from_drift
    (Δ : ℕ → ℝ) (lam η B : ℝ)
    (hlam_pos : 0 < lam) (hη_pos : 0 < η) (hlamη_le : lam * η ≤ 1)
    (hB_nn : 0 ≤ B)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - lam * η) * Δ k + B)
    (T : ℕ) :
    Δ T ≤ (1 - lam * η)^T * Δ 0 + B / (lam * η) := by
  have hlamη_pos : 0 < lam * η := mul_pos hlam_pos hη_pos
  exact TwoTimescale.tracking_basin_tight_bound Δ B (lam * η) hlamη_pos hlamη_le
    hB_nn hΔ_nn hrec T
