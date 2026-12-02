/-
  # Stochastic online-PSGD a.s. convergence (full capstone)
  # ───────────────────────────────────────────────────────
  #
  # Composes the stochastic inner-iterate convergence
  # (`RobbinsSiegmund.psgd_stochastic_lyapunov_tendsto_zero_ae`)
  # with the deterministic outer composition
  # (`PSGDOuter.psgd_online_outer_convergence`) to give:
  #
  #   **Stochastic online PSGD converges a.s.**: for almost every
  #   sample path ω, if the inner iterate's Lyapunov satisfies the
  #   Robbins-Siegmund drift inequality, and the outer iterate
  #   satisfies the capstone drift inequality (ω-wise), then the
  #   outer iterate converges to f* almost surely.
  #
  # Implementation is a three-line `filter_upwards` lifting the
  # deterministic theorem pointwise over each ω where all hypotheses
  # (countably many a.s. statements) hold simultaneously.
-/
import PsgdProofs.RobbinsSiegmund
import PsgdProofs.PSGDOuterConvergence

open Filter Topology MeasureTheory

namespace PSGDOuter

/-- **Full stochastic online-PSGD a.s. convergence.**
    Given:
    * Stochastic inner iterate `ηf : ℕ → Ω → ℝ` satisfying the
      Robbins-Siegmund drift `V_{k+1} ≤ V_k + α_k²σ² − c·α_k·V_k`
      (in the form that gives a.s. η → 0 via RobbinsSiegmund).
    * Stochastic outer iterate `Δf : ℕ → Ω → ℝ` satisfying the
      capstone drift `Δ_{k+1} ≤ (1 − ρ_k)·Δ_k` with the
      inner-approximated rate `ρ_k = max 0 (ρ* · (1 − C · η_k))`,
      ω-wise.
    * Robbins-Monro step sizes: `∑ α_k² < ∞`, `∑ α_k = ∞`.

    **Conclude:** `Δf k ω → 0` for almost every ω.

    The proof is a clean composition:
      1. R-S a.s. gives `η k ω → 0` a.s.
      2. For each ω in the good set, apply `psgd_online_outer_convergence`
         to get `Δ k ω → 0`.
-/
theorem psgd_stochastic_online_outer_convergence_ae
    {Ω : Type*} {_ : MeasurableSpace Ω} {μ : Measure Ω}
    (Δf ηf : ℕ → Ω → ℝ) (α : ℕ → ℝ)
    (c sig2 : ℝ) (ρ_star C : ℝ)
    -- Inner hypotheses (stochastic R-S form on η)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k)
    (hη_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ ηf k ω)
    (hinner_rec : ∀ k, ∀ᵐ ω ∂μ,
      ηf (k + 1) ω ≤ ηf k ω + α k ^ 2 * sig2 - c * α k * ηf k ω)
    (hα2_summable : Summable (fun k => α k ^ 2 * sig2))
    (hα_not_summable : ¬ Summable α)
    -- Outer hypotheses (capstone drift, ω-wise)
    (hρ_star_pos : 0 < ρ_star) (hρ_star_le : ρ_star ≤ 1) (hC_nn : 0 ≤ C)
    (hΔ_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ Δf k ω)
    (houter_rec : ∀ k, ∀ᵐ ω ∂μ, Δf (k + 1) ω ≤
      (1 - innerApproximatedOuterRate ρ_star C (fun k => ηf k ω) k) * Δf k ω) :
    ∀ᵐ ω ∂μ, Tendsto (fun k => Δf k ω) atTop (𝓝 0) := by
  -- Step 1: stochastic R-S gives a.s. inner convergence
  have h_η_tendsto : ∀ᵐ ω ∂μ, Tendsto (fun k => ηf k ω) atTop (𝓝 0) :=
    psgd_stochastic_lyapunov_tendsto_zero_ae c sig2 α ηf hc hsig2_nn hα_nn
      hη_nn hinner_rec hα2_summable hα_not_summable
  -- Step 2: collect all a.s. hypotheses into per-ω statements
  have h_η_nn_ae : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ ηf k ω := ae_all_iff.mpr hη_nn
  have h_Δ_nn_ae : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ Δf k ω := ae_all_iff.mpr hΔ_nn
  have h_outer_rec_ae : ∀ᵐ ω ∂μ, ∀ k,
      Δf (k + 1) ω ≤
        (1 - innerApproximatedOuterRate ρ_star C (fun k => ηf k ω) k) * Δf k ω :=
    ae_all_iff.mpr houter_rec
  -- Step 3: on the intersection, apply deterministic online-PSGD convergence
  filter_upwards [h_η_tendsto, h_η_nn_ae, h_Δ_nn_ae, h_outer_rec_ae]
    with ω hη_lim hη_nn_ω hΔ_nn_ω houter_ω
  exact psgd_online_outer_convergence (fun k => Δf k ω) (fun k => ηf k ω)
    ρ_star C hρ_star_pos hρ_star_le hC_nn hη_nn_ω hΔ_nn_ω houter_ω hη_lim

/-- **Simpler form using `matrix_stochastic_drift` drift**: for the
    concrete case where `α_k` is a constant-shaped R-M sequence, this
    gives stochastic online PSGD convergence from specific drift
    inequalities known to hold in the QEQ case. -/
theorem psgd_stochastic_online_outer_convergence_ae_RM
    {Ω : Type*} {_ : MeasurableSpace Ω} {μ : Measure Ω}
    (Δf ηf : ℕ → Ω → ℝ) (α : ℕ → ℝ)
    (c sig2 : ℝ) (ρ_star C : ℝ)
    (hc : 0 < c) (hsig2_nn : 0 ≤ sig2)
    (hα_nn : ∀ k, 0 ≤ α k)
    (hη_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ ηf k ω)
    (hinner_rec : ∀ k, ∀ᵐ ω ∂μ,
      ηf (k + 1) ω ≤ ηf k ω + α k ^ 2 * sig2 - c * α k * ηf k ω)
    -- Robbins-Monro step conditions
    (hα2_summable : Summable (fun k => α k ^ 2))
    (hα_not_summable : ¬ Summable α)
    (hρ_star_pos : 0 < ρ_star) (hρ_star_le : ρ_star ≤ 1) (hC_nn : 0 ≤ C)
    (hΔ_nn : ∀ k, ∀ᵐ ω ∂μ, 0 ≤ Δf k ω)
    (houter_rec : ∀ k, ∀ᵐ ω ∂μ, Δf (k + 1) ω ≤
      (1 - innerApproximatedOuterRate ρ_star C (fun k => ηf k ω) k) * Δf k ω) :
    ∀ᵐ ω ∂μ, Tendsto (fun k => Δf k ω) atTop (𝓝 0) := by
  have hα2sig_summable : Summable (fun k => α k ^ 2 * sig2) :=
    hα2_summable.mul_right sig2
  exact psgd_stochastic_online_outer_convergence_ae Δf ηf α c sig2 ρ_star C
    hc hsig2_nn hα_nn hη_nn hinner_rec hα2sig_summable hα_not_summable
    hρ_star_pos hρ_star_le hC_nn hΔ_nn houter_rec

end PSGDOuter
