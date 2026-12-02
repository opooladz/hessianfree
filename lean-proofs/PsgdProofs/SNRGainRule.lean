/-
  # SNR gain: PSGD's preconditioner satisfies SNR and contracting-gain criteria
  # ─────────────────────────────────────────────────────────────────────────
  #
  # Per-direction rule:
  #   `psgdGain s n := √s / √(s + n)`
  #
  # Criteria:
  #   `IsSNRGain ρ s n := ρ = √s / √(s + n)`    -- the PSGD gain law
  #   `IsContractingGain ρ := 0 < ρ ∧ ρ ≤ 1`    -- the safety criterion
  #
  # Theorems (rule ↔ criterion):
  #   psgdGain_isSNRGain             : psgdGain s n satisfies IsSNRGain
  #   isSNRGain_imp_isContractingGain : any rule satisfying IsSNRGain
  #                                     with s > 0, n > 0 is contracting
  #   psgdGain_isContractingGain     : direct: psgdGain s n is contracting
  #   psgdGain_monotone_in_noise     : psgdGain is strictly decreasing in n
-/
import PsgdProofs.WhiteningFramework
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Positivity
import PsgdProofs.TwoTimescale

open Real

/-- **PSGD per-direction gain.** Given signal energy `s` and noise energy `n`,
    the PSGD preconditioner (under `R_θ = I`) scales direction `k` by
    `√s / √(s + n)` (Li 2015 Criterion 3 → SNR gain law). -/
noncomputable def psgdGain (s noise : ℝ) : ℝ := Real.sqrt s / Real.sqrt (s + noise)

/-- **IsSNRGain criterion.** `ρ` is the SNR gain for signal `s` and noise `n`
    iff `ρ = √s / √(s + n)`. Equivalent form: `ρ = 1/√(1 + n/s)`. -/
def IsSNRGain (ρ s noise : ℝ) : Prop :=
  ρ = Real.sqrt s / Real.sqrt (s + noise)

/-- **IsContractingGain criterion.** `ρ` is a valid contraction: strictly
    positive (not killing the signal) and at most 1 (not amplifying). -/
def IsContractingGain (ρ : ℝ) : Prop := 0 < ρ ∧ ρ ≤ 1

/-! ## Rule ↔ criterion theorems -/

/-- **PSGD gain rule satisfies `IsSNRGain`.** By construction. -/
theorem psgdGain_isSNRGain (s noise : ℝ) :
    IsSNRGain (psgdGain s noise) s noise := rfl

/-- **SNR gain rewritten.** For any rule satisfying `IsSNRGain`, the
    equivalent form `ρ = 1 / √(1 + n/s)` holds. -/
theorem isSNRGain_equiv (ρ s noise : ℝ)
    (hs : 0 < s) (hn : 0 < noise) (hρ : IsSNRGain ρ s noise) :
    ρ = 1 / Real.sqrt (1 + noise / s) := by
  unfold IsSNRGain at hρ
  rw [hρ]
  have hsqrt_ne : Real.sqrt s ≠ 0 := Real.sqrt_ne_zero'.mpr hs
  have h1p_ne : Real.sqrt (1 + noise / s) ≠ 0 :=
    Real.sqrt_ne_zero'.mpr (by positivity)
  have h_sn_ne : Real.sqrt (s + noise) ≠ 0 :=
    Real.sqrt_ne_zero'.mpr (by linarith)
  rw [div_eq_div_iff h_sn_ne h1p_ne, one_mul]
  rw [← Real.sqrt_mul (le_of_lt hs)]
  exact congr_arg Real.sqrt (by field_simp)

/-- **`IsSNRGain` ⇒ `IsContractingGain`.** Any SNR gain with positive
    signal and positive noise is a valid contraction: `0 < ρ ≤ 1`.
    This is what makes the SNR law a *safety* property. -/
theorem isSNRGain_imp_isContractingGain (ρ s noise : ℝ)
    (hs : 0 < s) (hn : 0 < noise) (hρ : IsSNRGain ρ s noise) :
    IsContractingGain ρ := by
  unfold IsSNRGain at hρ
  unfold IsContractingGain
  rw [hρ]
  refine ⟨?_, ?_⟩
  · exact div_pos (Real.sqrt_pos_of_pos hs)
      (Real.sqrt_pos_of_pos (by linarith))
  · rw [div_le_one (Real.sqrt_pos_of_pos (by linarith : (0 : ℝ) < s + noise))]
    exact Real.sqrt_le_sqrt (by linarith)

/-- **PSGD gain is contracting** (direct corollary). -/
theorem psgdGain_isContractingGain (s noise : ℝ)
    (hs : 0 < s) (hn : 0 < noise) :
    IsContractingGain (psgdGain s noise) :=
  isSNRGain_imp_isContractingGain _ s noise hs hn (psgdGain_isSNRGain s noise)

/-- **PSGD gain is monotone in noise.** Increasing noise (with fixed
    signal) strictly decreases the gain — one of the asymptotic limits
    `SNR → 0 ⟹ ρ → 0` from the blog. -/
theorem psgdGain_monotone_in_noise (s n₁ n₂ : ℝ)
    (hs : 0 < s) (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hlt : n₁ < n₂) :
    psgdGain s n₂ < psgdGain s n₁ := by
  unfold psgdGain
  have hs_pos : (0 : ℝ) < Real.sqrt s := Real.sqrt_pos_of_pos hs
  have h1_pos : (0 : ℝ) < Real.sqrt (s + n₁) := Real.sqrt_pos_of_pos (by linarith)
  apply div_lt_div_of_pos_left hs_pos h1_pos
  exact Real.sqrt_lt_sqrt (by linarith) (by linarith)

/-- **`IsSNRGain` monotonicity (criterion form).** If `ρ₁` and `ρ₂` both
    satisfy `IsSNRGain` at fixed signal `s` with noises `n₁ < n₂`, then
    `ρ₂ < ρ₁`. This is the criterion-level statement of the "more noise
    gives less gain" rule. -/
theorem isSNRGain_monotone_in_noise (s n₁ n₂ ρ₁ ρ₂ : ℝ)
    (hs : 0 < s) (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hlt : n₁ < n₂)
    (h₁ : IsSNRGain ρ₁ s n₁) (h₂ : IsSNRGain ρ₂ s n₂) :
    ρ₂ < ρ₁ := by
  unfold IsSNRGain at h₁ h₂
  rw [h₁, h₂]
  exact psgdGain_monotone_in_noise s n₁ n₂ hs hn₁ hn₂ hlt

/-! ## PRISM linear contraction at SNR gain rate

    The PRISM preconditioner gives per-direction gain
    `ρ = √s / √(s + n) ∈ (0, 1]`. Applied to a Lyapunov with drift

        Δ_{k+1} ≤ (1 - ρ) · Δ_k + B    (constant perturbation B ≥ 0)

    we get (via `TwoTimescale.tracking_basin_tight_bound`) the
    classical SNR-rate linear contraction:

        Δ_T  ≤  (1 - ρ)^T · Δ_0  +  B/ρ.

    As SNR → ∞ (low noise), `ρ → 1` and contraction is fast.
    As SNR → 0 (high noise), `ρ → 0` and contraction degenerates.
-/

/-- **PRISM SNR-rate linear contraction.** Under the drift
    `Δ_{k+1} ≤ (1 - ρ) · Δ_k + B` with `ρ = psgdGain s n ∈ (0, 1]`
    (enforced via `psgdGain_isContractingGain`) and `B ≥ 0`:

        Δ_T  ≤  (1 - ρ)^T · Δ_0  +  B/ρ.

    Composes `psgdGain_isContractingGain` with
    `TwoTimescale.tracking_basin_tight_bound`. -/
theorem prism_linear_contraction_at_snr_rate
    (Δ : ℕ → ℝ) (s noise B : ℝ)
    (hs : 0 < s) (hn : 0 < noise) (hB_nn : 0 ≤ B)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - psgdGain s noise) * Δ k + B)
    (T : ℕ) :
    Δ T ≤ (1 - psgdGain s noise)^T * Δ 0 + B / psgdGain s noise := by
  have hρ := psgdGain_isContractingGain s noise hs hn
  exact TwoTimescale.tracking_basin_tight_bound Δ B (psgdGain s noise) hρ.1
    hρ.2 hB_nn hΔ_nn hrec T

/-- **PRISM exact-contraction (no noise drift B=0).** Pure exponential
    decay at SNR rate:

        Δ_T ≤ (1 - ρ)^T · Δ_0,   ρ = √s/√(s+n). -/
theorem prism_pure_contraction
    (Δ : ℕ → ℝ) (s noise : ℝ)
    (hs : 0 < s) (hn : 0 < noise)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - psgdGain s noise) * Δ k) :
    ∀ T, Δ T ≤ (1 - psgdGain s noise)^T * Δ 0 := by
  intro T
  have h := prism_linear_contraction_at_snr_rate Δ s noise 0 hs hn (le_refl _)
    hΔ_nn (fun k => by have := hrec k; linarith) T
  have hρ_pos : 0 < psgdGain s noise := (psgdGain_isContractingGain s noise hs hn).1
  have : (0 : ℝ) / psgdGain s noise = 0 := zero_div _
  linarith [h, this]

/-- **PRISM Tendsto form**: under pure SNR-rate contraction,
    `Δ_k → 0` as `k → ∞` (Mathlib filter API). -/
theorem prism_pure_contraction_tendsto
    (Δ : ℕ → ℝ) (s noise : ℝ)
    (hs : 0 < s) (hn : 0 < noise)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - psgdGain s noise) * Δ k) :
    Filter.Tendsto Δ Filter.atTop (nhds 0) := by
  have hρ := psgdGain_isContractingGain s noise hs hn
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hε2 : 0 < ε / 2 := by linarith
  have h_basin := TwoTimescale.tracking_basin_asymptotic Δ 0 (psgdGain s noise)
    hρ.1 hρ.2 (le_refl _) hΔ_nn
    (fun k => by have := hrec k; linarith) (ε/2) hε2
  obtain ⟨N, hN⟩ := h_basin
  refine ⟨N, fun T hT => ?_⟩
  have h := hN T hT
  have h_zero : (0 : ℝ) / psgdGain s noise = 0 := zero_div _
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (hΔ_nn T)]
  -- h : Δ T ≤ 0/ρ + ε/2 = ε/2 < ε
  linarith
