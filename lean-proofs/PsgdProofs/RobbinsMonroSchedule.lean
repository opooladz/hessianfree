/-
  # Robbins–Monro harmonic step schedule verification
  # ─────────────────────────────────────────────────
  #
  # Verifies that the canonical Robbins–Monro step sequence
  # `α_k = c/(k+1)` satisfies the R-M conditions:
  #
  #   (summable_sq)     ∑ α_k² < ∞
  #   (non-summable)    ∑ α_k  = ∞
  #
  # Under these conditions, `RobbinsSiegmund.psgd_lyapunov_tendsto_zero`
  # gives `V_k → 0` from the drift inequality
  #     `V_{k+1} ≤ V_k + α_k² σ² − c α_k V_k`.
  #
  # Together: **the harmonic schedule drives PSGD's Lyapunov to zero.**
-/
import Mathlib.Analysis.PSeries
import PsgdProofs.RobbinsSiegmund
import PsgdProofs.PSGDOuterConvergence

namespace RobbinsMonroSchedule

/-- **Harmonic step sequence** `α_k := c / (k + 1)`. -/
noncomputable def harmonicStep (c : ℝ) (k : ℕ) : ℝ := c / ((k : ℝ) + 1)

/-- **Harmonic step non-negativity** for c ≥ 0. -/
theorem harmonicStep_nonneg (c : ℝ) (hc_nn : 0 ≤ c) (k : ℕ) :
    0 ≤ harmonicStep c k := by
  unfold harmonicStep
  have h_denom_pos : (0 : ℝ) < (k : ℝ) + 1 := by
    have : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
    linarith
  exact div_nonneg hc_nn h_denom_pos.le

/-- **Harmonic squared-step is summable** (p=2 > 1). -/
theorem summable_harmonicStep_sq (c : ℝ) :
    Summable (fun k => (harmonicStep c k)^2) := by
  -- Key: ∑ 1/n² summable (p=2), shift index by 1, scale by c².
  have h_base : Summable (fun n : ℕ => 1 / ((n : ℝ))^2) :=
    Real.summable_one_div_nat_pow.mpr (by norm_num : (1 : ℕ) < 2)
  have h_shift : Summable (fun k : ℕ => 1 / (((k + 1) : ℕ) : ℝ)^2) :=
    (summable_nat_add_iff 1).mpr h_base
  have h_shift' : Summable (fun k : ℕ => 1 / ((k : ℝ) + 1)^2) := by
    convert h_shift using 1
    funext k; push_cast; ring
  have h_scaled := h_shift'.mul_left (c^2)
  -- Goal: Summable (fun k => (c/((k:ℝ)+1))²); h_scaled has c² · (1/((k:ℝ)+1)²)
  convert h_scaled using 1
  funext k
  unfold harmonicStep
  have h_denom_pos : (0 : ℝ) < (k : ℝ) + 1 := by
    have : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
    linarith
  have h_denom_ne : ((k : ℝ) + 1) ≠ 0 := ne_of_gt h_denom_pos
  rw [div_pow]
  field_simp

/-- **Harmonic step is NOT summable** — the harmonic series diverges. -/
theorem not_summable_harmonicStep_of_pos (c : ℝ) (hc_pos : 0 < c) :
    ¬ Summable (harmonicStep c) := by
  intro h_summ
  -- Scale by 1/c to reduce to Summable (fun k => 1/((k:ℝ)+1))
  have hc_ne : c ≠ 0 := ne_of_gt hc_pos
  have h_scaled : Summable (fun k => (1/c) * harmonicStep c k) := h_summ.mul_left (1/c)
  have h_eq : ∀ k : ℕ, (1/c) * harmonicStep c k = 1 / ((k : ℝ) + 1) := by
    intro k
    unfold harmonicStep
    field_simp
  simp_rw [h_eq] at h_scaled
  -- h_scaled : Summable (fun k => 1/((k:ℝ)+1)), harmonic series, diverges.
  have h_shifted : Summable (fun k : ℕ => 1 / (((k + 1) : ℕ) : ℝ)) := by
    convert h_scaled using 1
    funext k; push_cast; ring
  rw [summable_nat_add_iff (f := fun n : ℕ => 1 / ((n : ℝ))) 1] at h_shifted
  exact Real.not_summable_one_div_natCast h_shifted

/-- **Harmonic schedule satisfies both R-M conditions.** -/
theorem harmonicStep_satisfies_RM
    (c : ℝ) (hc_pos : 0 < c) :
    Summable (fun k => (harmonicStep c k)^2) ∧ ¬ Summable (harmonicStep c) :=
  ⟨summable_harmonicStep_sq c, not_summable_harmonicStep_of_pos c hc_pos⟩

/-- **Concrete harmonic-schedule PSGD convergence.** -/
theorem psgd_harmonic_tendsto_zero
    (c_rm c_rate sig2 : ℝ) (V : ℕ → ℝ)
    (hc_rm_pos : 0 < c_rm) (hc_rate_pos : 0 < c_rate) (hsig2_nn : 0 ≤ sig2)
    (hV_nn : ∀ k, 0 ≤ V k)
    (hrec : ∀ k, V (k + 1) ≤
      V k + (harmonicStep c_rm k)^2 * sig2 - c_rate * harmonicStep c_rm k * V k) :
    Filter.Tendsto V Filter.atTop (nhds 0) := by
  have h_α_nn : ∀ k, 0 ≤ harmonicStep c_rm k := harmonicStep_nonneg c_rm hc_rm_pos.le
  have h_α2sig_summable : Summable (fun k => (harmonicStep c_rm k)^2 * sig2) :=
    (summable_harmonicStep_sq c_rm).mul_right sig2
  have h_α_not_summable : ¬ Summable (harmonicStep c_rm) :=
    not_summable_harmonicStep_of_pos c_rm hc_rm_pos
  exact psgd_lyapunov_tendsto_zero c_rate sig2 (harmonicStep c_rm) V
    hc_rate_pos hsig2_nn h_α_nn hV_nn hrec h_α2sig_summable h_α_not_summable

/-! ## Harmonic step tends to zero (needed for online-PSGD)

    For online-PSGD tracking, the slow step size must tend to zero.
    The harmonic step `α_k = c/(k+1)` satisfies this directly. -/

/-- **Harmonic step tends to zero**: `c/(k+1) → 0` as `k → ∞`. -/
theorem harmonicStep_tendsto_zero (c : ℝ) :
    Filter.Tendsto (harmonicStep c) Filter.atTop (nhds 0) := by
  unfold harmonicStep
  -- c/(k+1) = c * (1/(k+1)) → c * 0 = 0
  have h_denom : Filter.Tendsto (fun k : ℕ => ((k : ℝ) + 1)) Filter.atTop Filter.atTop := by
    have h1 : Filter.Tendsto (fun k : ℕ => (k : ℝ)) Filter.atTop Filter.atTop :=
      tendsto_natCast_atTop_atTop
    exact h1.atTop_add tendsto_const_nhds
  -- 1/(k+1) → 0 from k+1 → ∞
  have h_recip : Filter.Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) Filter.atTop (nhds 0) := by
    simpa using Filter.Tendsto.inv_tendsto_atTop h_denom
  -- c / (k+1) = c · (1/(k+1)) → c * 0 = 0
  have h_mul : Filter.Tendsto (fun k : ℕ => c * (1 / ((k : ℝ) + 1)))
               Filter.atTop (nhds 0) := by
    have := h_recip.const_mul c
    simpa using this
  -- Rewrite the division form to the multiplication form.
  have h_eq : (fun k : ℕ => c / ((k : ℝ) + 1)) = (fun k : ℕ => c * (1 / ((k : ℝ) + 1))) := by
    funext k; ring
  rw [h_eq]
  exact h_mul

/-! ## Online-PSGD with harmonic step converges

    Direct composition: harmonic step α_k = c/(k+1) → 0, so
    `PSGDOuter.psgd_online_full_capstone_step_decay` applies with
    α = harmonicStep to give outer convergence Δ_k → 0. -/

/-- **Online-PSGD with harmonic step → 0.** Under the standard inner
    tracking drift (driven by harmonic step) + outer capstone drift,
    the outer iterate converges:

        `Tendsto Δ atTop (𝓝 0)`.

    This is the fully concrete "online-PSGD with Robbins-Monro step
    schedule converges" theorem, with a specific R-M sequence
    `α_k = c_RM/(k+1)`. -/
theorem psgd_online_harmonic_outer_convergence
    (Δ η : ℕ → ℝ) (c_rm ρ_inner ρ_star C drift_C : ℝ)
    (hc_rm_pos : 0 < c_rm)
    (hρ_inner_pos : 0 < ρ_inner) (hρ_inner_le : ρ_inner ≤ 1)
    (hdrift_C_nn : 0 ≤ drift_C)
    (hη_nn : ∀ k, 0 ≤ η k) (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hinner_rec : ∀ k, η (k + 1) ≤
      (1 - ρ_inner) * η k + drift_C * harmonicStep c_rm k)
    (hρ_star_pos : 0 < ρ_star) (hρ_star_le : ρ_star ≤ 1) (hC_nn : 0 ≤ C)
    (houter_rec : ∀ k, Δ (k + 1) ≤
      (1 - PSGDOuter.innerApproximatedOuterRate ρ_star C η k) * Δ k) :
    Filter.Tendsto Δ Filter.atTop (nhds 0) := by
  have h_α_nn : ∀ k, 0 ≤ harmonicStep c_rm k := harmonicStep_nonneg c_rm hc_rm_pos.le
  have h_α_tendsto : Filter.Tendsto (harmonicStep c_rm) Filter.atTop (nhds 0) :=
    harmonicStep_tendsto_zero c_rm
  exact PSGDOuter.psgd_online_full_capstone_step_decay Δ η (harmonicStep c_rm)
    ρ_inner ρ_star C drift_C hρ_inner_pos hρ_inner_le hdrift_C_nn hη_nn
    h_α_nn hinner_rec h_α_tendsto hρ_star_pos hρ_star_le hC_nn hΔ_nn houter_rec

/-! ## Polynomial step schedules: α_k = c/(k+1)^p

    For natural `p ≥ 2`, the step sequence `α_k = c/(k+1)^p` is
    **summable** (not R-M, since ∑α < ∞). But this means the
    tracking bias is bounded — our `tracking_summable_drift_bounded`
    applies.

    For `p = 1`: harmonic (R-M, ∑α = ∞).

    We formalize the summable case for `p ≥ 2` and derive the
    concrete bounded-tracking bound. -/

/-- **Polynomial step sequence** `α_k := c / (k + 1)^p`. -/
noncomputable def polynomialStep (c : ℝ) (p : ℕ) (k : ℕ) : ℝ :=
  c / ((k : ℝ) + 1)^p

/-- **Polynomial step non-negativity** for c ≥ 0. -/
theorem polynomialStep_nonneg (c : ℝ) (hc_nn : 0 ≤ c) (p k : ℕ) :
    0 ≤ polynomialStep c p k := by
  unfold polynomialStep
  have h_denom_pos : (0 : ℝ) < ((k : ℝ) + 1)^p := by
    apply pow_pos
    have : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
    linarith
  exact div_nonneg hc_nn h_denom_pos.le

/-- **Polynomial step is summable for p ≥ 2.** For natural `p ≥ 2`,
    the p-series `∑ 1/(k+1)^p` converges (since p > 1). Hence
    `α_k = c/(k+1)^p` is summable for any constant `c`. -/
theorem summable_polynomialStep_of_p_ge_two
    (c : ℝ) (p : ℕ) (hp : 2 ≤ p) :
    Summable (polynomialStep c p) := by
  unfold polynomialStep
  have h_base : Summable (fun n : ℕ => 1 / ((n : ℝ))^p) :=
    Real.summable_one_div_nat_pow.mpr (by omega : (1 : ℕ) < p)
  have h_shift : Summable (fun k : ℕ => 1 / (((k + 1) : ℕ) : ℝ)^p) :=
    (summable_nat_add_iff 1).mpr h_base
  have h_shift' : Summable (fun k : ℕ => 1 / ((k : ℝ) + 1)^p) := by
    convert h_shift using 1
    funext k; push_cast; ring
  have h_scaled := h_shift'.mul_left c
  convert h_scaled using 1
  funext k
  rw [mul_one_div]

/-- **Polynomial step squared is summable for p ≥ 1.** For natural
    `p ≥ 1`, the series `∑ (c/(k+1)^p)² = ∑ c²/(k+1)^(2p)` converges
    (since `2p ≥ 2 > 1`). -/
theorem summable_polynomialStep_sq_of_p_ge_one
    (c : ℝ) (p : ℕ) (hp : 1 ≤ p) :
    Summable (fun k => (polynomialStep c p k)^2) := by
  -- (c/(k+1)^p)² = c²/(k+1)^(2p). 2p ≥ 2 > 1, so p-series converges.
  have h_base : Summable (fun n : ℕ => 1 / ((n : ℝ))^(2*p)) :=
    Real.summable_one_div_nat_pow.mpr (by omega : (1 : ℕ) < 2 * p)
  have h_shift : Summable (fun k : ℕ => 1 / (((k + 1) : ℕ) : ℝ)^(2*p)) :=
    (summable_nat_add_iff 1).mpr h_base
  have h_shift' : Summable (fun k : ℕ => 1 / ((k : ℝ) + 1)^(2*p)) := by
    convert h_shift using 1
    funext k; push_cast; ring
  have h_scaled := h_shift'.mul_left (c^2)
  convert h_scaled using 1
  funext k
  unfold polynomialStep
  rw [div_pow, ← pow_mul]
  ring

end RobbinsMonroSchedule
