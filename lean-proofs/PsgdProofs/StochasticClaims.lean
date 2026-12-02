/-
  # Stochastic claims — legacy file
  # ────────────────────────────────
  #
  # The algebraic content migrated to:
  #   * `SNRGainRule.lean`  — `IsSNRGain`, `IsContractingGain`,
  #                           `psgdGain_isSNRGain`, `psgdGain_isContractingGain`,
  #                           `psgdGain_monotone_in_noise`.
  #   * `MomentFramework.lean` — `IsSecondMomentDecomp`,
  #                              `secondMoment_expansion`,
  #                              `signal_outer_product_factors`.
  #
  # This file only re-exports the non-criterion-structured algebraic
  # equalities for backwards compatibility with existing blog links.
-/
import PsgdProofs.SNRGainRule
import PsgdProofs.MomentFramework

open Real Matrix

/-- **Legacy: `snr_gain_formula`.** The equation `√s / √(s+n) = 1/√(1 + n/s)`.
    Derived from the criterion-structured [`isSNRGain_equiv`](./SNRGainRule.lean). -/
theorem snr_gain_formula (s noise : ℝ) (hs : 0 < s) (hn : 0 < noise) :
    Real.sqrt s / Real.sqrt (s + noise) = 1 / Real.sqrt (1 + noise / s) :=
  isSNRGain_equiv (Real.sqrt s / Real.sqrt (s + noise)) s noise hs hn rfl

/-- **Legacy: `snr_gain_bounded`.** The gain is in `(0, 1]`. Derived
    from [`psgdGain_isContractingGain`](./SNRGainRule.lean). -/
theorem snr_gain_bounded (s noise : ℝ) (hs : 0 < s) (hn : 0 < noise) :
    0 < Real.sqrt s / Real.sqrt (s + noise) ∧
    Real.sqrt s / Real.sqrt (s + noise) ≤ 1 :=
  psgdGain_isContractingGain s noise hs hn

/-- **Legacy: `snr_gain_monotone_in_noise`.** Derived from
    [`psgdGain_monotone_in_noise`](./SNRGainRule.lean). -/
theorem snr_gain_monotone_in_noise (s n₁ n₂ : ℝ)
    (hs : 0 < s) (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hlt : n₁ < n₂) :
    Real.sqrt s / Real.sqrt (s + n₂) < Real.sqrt s / Real.sqrt (s + n₁) :=
  psgdGain_monotone_in_noise s n₁ n₂ hs hn₁ hn₂ hlt

/-- **Legacy: `riccati_algebraic_expansion`.** Derived from
    [`secondMoment_expansion`](./MomentFramework.lean). -/
theorem riccati_algebraic_expansion {m : Type*} [DecidableEq m] [Fintype m]
    (H : Matrix m m ℝ) (v ε : m → ℝ) :
    let signal := H *ᵥ v
    let noisy := signal + ε
    vecMulVec noisy noisy =
      vecMulVec signal signal + vecMulVec signal ε +
      vecMulVec ε signal + vecMulVec ε ε :=
  secondMoment_expansion H v ε
