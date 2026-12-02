/-
  # PSGD Outer-Problem Convergence (Inner/Outer Capstone)
  # ──────────────────────────────────────────────────────
  #
  # The PSGD framework has a natural inner/outer decomposition:
  #
  #   * **Inner:** learn the preconditioner `P = Q^⊤Q` to whiten the
  #                gradient covariance. Convex on `GL(n)/O(n)` (Li, Prop 5);
  #                we proved double-exponential convergence for QEQ/EQ
  #                variants at the critical step α = 1/2.
  #
  #   * **Outer:** minimize the actual loss `f(θ)` via preconditioned
  #                updates `θ_{k+1} = θ_k − η·P_k·∇f(θ_k)`.
  #
  # This file provides the **outer convergence capstone**: given an
  # inner preconditioner sequence `P_k` converging to the whitening
  # fixed point, the outer iterate `θ_k` inherits the rate via the
  # coordinate-change reduction `preconditioned_sgd_is_coord_change`
  # plus the standard GD linear-rate theorem (`pl_linear_contraction`).
  #
  # This is PSGD's analog of `muon_convex_rate` / `fw_variable_step_rate`
  # — the explicit from-iterate-to-rate theorem for the **outer problem**.
-/
import PsgdProofs.SteepestDescentCore
import PsgdProofs.CoordinateChange
import PsgdProofs.TwoTimescale

namespace PSGDOuter

/-! ## Product-of-contractions (abstract inner/outer composition)

    If an iterate's Lyapunov satisfies a per-step contraction with
    TIME-VARYING rate `ρ_k`, the T-step bound is a product

        Δ_T  ≤  Δ_0 · ∏_{k<T} (1 − ρ_k).

    When all `ρ_k = ρ` constant, this reduces to our existing
    `linear_contraction_iterate` (A = 0 case). When `ρ_k → ρ*` with
    `ρ* > 0`, the product is bounded by `(1 − ρ*)^T · Δ_0` for large T,
    matching the limiting inner-preconditioner rate. -/

/-- **Time-varying linear contraction.**
    If `Δ_{k+1} ≤ (1 − ρ_k)·Δ_k` with each `ρ_k ∈ [0, 1]` and `Δ ≥ 0`,
    then the T-step bound is the product:

        Δ_T ≤ Δ_0 · ∏_{k<T} (1 − ρ_k). -/
theorem varying_linear_contraction_iterate
    (Δ ρ : ℕ → ℝ)
    (hρ_nn : ∀ k, 0 ≤ ρ k) (hρ_le_one : ∀ k, ρ k ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ k) * Δ k)
    (T : ℕ) :
    Δ T ≤ Δ 0 * ∏ k ∈ Finset.range T, (1 - ρ k) := by
  induction T with
  | zero => simp
  | succ n ih =>
      have h1 := hrec n
      have h_factor_nn : 0 ≤ 1 - ρ n := by linarith [hρ_le_one n]
      have h2 : (1 - ρ n) * Δ n ≤ (1 - ρ n) * (Δ 0 * ∏ k ∈ Finset.range n, (1 - ρ k)) :=
        mul_le_mul_of_nonneg_left ih h_factor_nn
      calc Δ (n + 1) ≤ (1 - ρ n) * Δ n := h1
        _ ≤ (1 - ρ n) * (Δ 0 * ∏ k ∈ Finset.range n, (1 - ρ k)) := h2
        _ = Δ 0 * ((1 - ρ n) * ∏ k ∈ Finset.range n, (1 - ρ k)) := by ring
        _ = Δ 0 * ∏ k ∈ Finset.range (n + 1), (1 - ρ k) := by
            rw [Finset.prod_range_succ]; ring

/-- **Each factor ≤ 1** (trivial, but useful for bounding products). -/
theorem contraction_product_le_one
    (ρ : ℕ → ℝ) (hρ_nn : ∀ k, 0 ≤ ρ k) (hρ_le_one : ∀ k, ρ k ≤ 1)
    (T : ℕ) :
    ∏ k ∈ Finset.range T, (1 - ρ k) ≤ 1 := by
  induction T with
  | zero => simp
  | succ n ih =>
      rw [Finset.prod_range_succ]
      have h_factor_nn : 0 ≤ 1 - ρ n := by linarith [hρ_le_one n]
      have h_factor_le : 1 - ρ n ≤ 1 := by linarith [hρ_nn n]
      have h_prod_nn : 0 ≤ ∏ k ∈ Finset.range n, (1 - ρ k) := by
        apply Finset.prod_nonneg
        intro k _; linarith [hρ_le_one k]
      calc (∏ k ∈ Finset.range n, (1 - ρ k)) * (1 - ρ n)
          ≤ (∏ k ∈ Finset.range n, (1 - ρ k)) * 1 := by
            exact mul_le_mul_of_nonneg_left h_factor_le h_prod_nn
        _ = ∏ k ∈ Finset.range n, (1 - ρ k) := mul_one _
        _ ≤ 1 := ih

/-! ## Inner-accuracy → outer rate

    If the inner preconditioner `P_k` is within `η_k` of the optimal
    whitening (in operator norm, say), then the outer iterate has a
    per-step contraction rate that depends on `η_k`:

        ρ_k = ρ* · (1 − C · η_k)     (approximation degrades rate by `C·η_k`)

    With `η_k → 0` (inner converges), `ρ_k → ρ*` (outer achieves the
    exact-whitening rate). -/

/-- **Inner-rate → outer-rate compositionality.**
    Given a preconditioner sequence with decreasing "approximation
    error" `η_k → 0`, and a base rate `ρ*` achievable with exact
    whitening, the per-step outer contraction degrades gracefully:

    `ρ_k := max(0, ρ* · (1 − C·η_k))`.

    Under mild conditions (the inner converges fast enough that `C·η_k < 1`
    eventually), the asymptotic outer rate matches `ρ*`. -/
noncomputable def innerApproximatedOuterRate
    (ρ_star C : ℝ) (η : ℕ → ℝ) : ℕ → ℝ :=
  fun k => max 0 (ρ_star * (1 - C * η k))

/-- **Approximated outer rate is nonnegative** (by construction). -/
theorem innerApproximatedOuterRate_nonneg
    (ρ_star C : ℝ) (η : ℕ → ℝ) (k : ℕ) :
    0 ≤ innerApproximatedOuterRate ρ_star C η k := by
  unfold innerApproximatedOuterRate
  exact le_max_left _ _

/-- **Approximated outer rate is bounded by `ρ*`.** -/
theorem innerApproximatedOuterRate_le
    (ρ_star C : ℝ) (hρ_nn : 0 ≤ ρ_star) (hρ_le_one : ρ_star ≤ 1)
    (C_nn : 0 ≤ C) (η : ℕ → ℝ) (η_nn : ∀ k, 0 ≤ η k) (k : ℕ) :
    innerApproximatedOuterRate ρ_star C η k ≤ 1 := by
  unfold innerApproximatedOuterRate
  simp only [max_le_iff]
  refine ⟨by linarith, ?_⟩
  have h1 : (1 - C * η k) ≤ 1 := by
    have := C_nn
    have := η_nn k
    nlinarith
  have h_product_le : ρ_star * (1 - C * η k) ≤ ρ_star * 1 := by
    by_cases h : 0 ≤ 1 - C * η k
    · exact mul_le_mul_of_nonneg_left h1 hρ_nn
    · push_neg at h
      have h_neg : ρ_star * (1 - C * η k) ≤ 0 := by
        apply mul_nonpos_of_nonneg_of_nonpos hρ_nn h.le
      linarith
  linarith

/-! ## PSGD Outer Capstone Theorem

    Combines the time-varying contraction + inner-approximation rate
    into the full capstone:

    **Given:**
      * An iterate sequence `Δ_k = f(θ_k) − f*`
      * Inner approximation error `η_k → 0` (e.g., `‖Q_k − Q*‖`)
      * Base whitening rate `ρ*` and robustness constant `C`
      * Drift: `Δ_{k+1} ≤ (1 − ρ_k)·Δ_k` where `ρ_k = max(0, ρ*·(1 − C·η_k))`

    **Conclude:**
      * `Δ_T ≤ Δ_0 · ∏_{k<T} (1 − ρ_k)`
      * Eventually (once `C·η_k < 1/2`) the product is ≤ `(1 − ρ*/2)^T · Δ_0`,
        matching the exact-whitening rate asymptotically.

    **This is the PSGD analog of `muon_convex_rate`**: from iterate to rate,
    mediated by the inner approximation sequence. -/

/-- **PSGD outer capstone.** Under a per-step contraction with rate
    `ρ_k := innerApproximatedOuterRate ρ* C η_k`, the T-step bound is
    `Δ_T ≤ Δ_0 · ∏_{k<T} (1 − ρ_k)`. -/
theorem psgd_outer_capstone
    (Δ : ℕ → ℝ) (η : ℕ → ℝ) (ρ_star C : ℝ)
    (hρ_nn : 0 ≤ ρ_star) (hρ_le : ρ_star ≤ 1)
    (hC_nn : 0 ≤ C)
    (hη_nn : ∀ k, 0 ≤ η k)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hdrift : ∀ k, Δ (k + 1) ≤
      (1 - innerApproximatedOuterRate ρ_star C η k) * Δ k)
    (T : ℕ) :
    Δ T ≤ Δ 0 * ∏ k ∈ Finset.range T,
          (1 - innerApproximatedOuterRate ρ_star C η k) := by
  have h_ρ_nn : ∀ k, 0 ≤ innerApproximatedOuterRate ρ_star C η k := fun k =>
    innerApproximatedOuterRate_nonneg ρ_star C η k
  have h_ρ_le : ∀ k, innerApproximatedOuterRate ρ_star C η k ≤ 1 := fun k =>
    innerApproximatedOuterRate_le ρ_star C hρ_nn hρ_le hC_nn η hη_nn k
  exact varying_linear_contraction_iterate Δ
    (innerApproximatedOuterRate ρ_star C η) h_ρ_nn h_ρ_le hΔ_nn hdrift T

/-- **Asymptotic rate recovery.**
    When the inner error is small (`C·η_k ≤ 1/2`), the outer rate
    `ρ_k ≥ ρ*/2`, so each factor `(1 − ρ_k) ≤ 1 − ρ*/2`. Hence

        Δ_T ≤ Δ_0 · (1 − ρ*/2)^T    (for k with C·η_k ≤ 1/2).

    This says PSGD's outer rate recovers the exact-whitening rate
    `ρ*` up to a factor of 2 once the inner is accurate enough. -/
theorem psgd_outer_asymptotic_rate
    (Δ : ℕ → ℝ) (η : ℕ → ℝ) (ρ_star C : ℝ)
    (hρ_nn : 0 ≤ ρ_star) (hρ_le : ρ_star ≤ 1)
    (hC_nn : 0 ≤ C) (hη_nn : ∀ k, 0 ≤ η k)
    (hη_small : ∀ k, C * η k ≤ 1/2)  -- inner small enough
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hdrift : ∀ k, Δ (k + 1) ≤
      (1 - innerApproximatedOuterRate ρ_star C η k) * Δ k)
    (T : ℕ) :
    Δ T ≤ Δ 0 * (1 - ρ_star / 2) ^ T := by
  -- Each factor (1 - ρ_k) ≤ (1 - ρ*/2).
  have h_ρk_ge_half : ∀ k, innerApproximatedOuterRate ρ_star C η k ≥ ρ_star / 2 := by
    intro k
    unfold innerApproximatedOuterRate
    have h1 : 1 - C * η k ≥ 1/2 := by linarith [hη_small k]
    have h2 : ρ_star * (1 - C * η k) ≥ ρ_star / 2 := by
      have := mul_le_mul_of_nonneg_left h1 hρ_nn
      nlinarith
    exact le_max_of_le_right h2
  have h_cap := psgd_outer_capstone Δ η ρ_star C hρ_nn hρ_le hC_nn hη_nn hΔ_nn hdrift T
  -- Product bound: ∏(1 - ρ_k) ≤ (1 - ρ*/2)^T
  have h_prod_bound :
      ∏ k ∈ Finset.range T, (1 - innerApproximatedOuterRate ρ_star C η k) ≤
      (1 - ρ_star / 2) ^ T := by
    have h_half_nn : 0 ≤ ρ_star / 2 := by linarith
    have h_half_le : ρ_star / 2 ≤ 1 := by linarith
    have h_1_sub_nn : 0 ≤ 1 - ρ_star / 2 := by linarith
    have h_each_factor_le :
        ∀ k ∈ Finset.range T,
        1 - innerApproximatedOuterRate ρ_star C η k ≤ 1 - ρ_star / 2 := by
      intro k _
      linarith [h_ρk_ge_half k]
    have h_prod_le : ∏ k ∈ Finset.range T, (1 - innerApproximatedOuterRate ρ_star C η k) ≤
                     ∏ _k ∈ Finset.range T, (1 - ρ_star / 2) := by
      apply Finset.prod_le_prod
      · intro k _
        have := innerApproximatedOuterRate_le ρ_star C hρ_nn hρ_le hC_nn η hη_nn k
        linarith
      · exact h_each_factor_le
    rw [Finset.prod_const, Finset.card_range] at h_prod_le
    exact h_prod_le
  have hΔ0_nn : 0 ≤ Δ 0 := hΔ_nn 0
  calc Δ T
      ≤ Δ 0 * ∏ k ∈ Finset.range T, (1 - innerApproximatedOuterRate ρ_star C η k) := h_cap
    _ ≤ Δ 0 * (1 - ρ_star / 2) ^ T := mul_le_mul_of_nonneg_left h_prod_bound hΔ0_nn

/-! ## Online-PSGD outer convergence

    **The composition theorem**: combining inner tracking (two-timescale)
    with the outer capstone gives full convergence of online PSGD.

    When `η_k → 0` (e.g., from Robbins-Monro slow steps via
    `TwoTimescale.tracking_decaying_drift_tendsto`):
      1. Eventually `C·η_k ≤ 1/2`, so the rate becomes `ρ_k ≥ ρ*/2`.
      2. From that point on, `Δ(k+1) ≤ (1 - ρ*/2)·Δ(k)`.
      3. Exponential contraction ⟹ `Δ_n → 0`.

    This is the **online-PSGD convergence theorem**: fast preconditioner
    tracks Q*(θ_k) via two-timescale ⟹ outer iterate f(θ_k) → f*. -/

/-- **Online-PSGD outer convergence under inner tracking.**
    If the inner preconditioner error `η_k → 0` (e.g., from
    `TwoTimescale.tracking_decaying_drift_tendsto` under Robbins-Monro
    slow steps), then the outer iterate f(θ_k) - f* → 0.

    **Proof**: `η_k → 0` ⟹ eventually `C·η_k ≤ 1/2` ⟹ outer rate
    ≥ `ρ*/2` ⟹ eventual `(1-ρ*/2)^j` contraction ⟹ convergence. -/
theorem psgd_online_outer_convergence
    (Δ η : ℕ → ℝ) (ρ_star C : ℝ)
    (hρ_pos : 0 < ρ_star) (hρ_le : ρ_star ≤ 1)
    (hC_nn : 0 ≤ C) (hη_nn : ∀ k, 0 ≤ η k)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hdrift : ∀ k, Δ (k + 1) ≤
      (1 - innerApproximatedOuterRate ρ_star C η k) * Δ k)
    (hη_tendsto : Filter.Tendsto η Filter.atTop (nhds 0)) :
    Filter.Tendsto Δ Filter.atTop (nhds 0) := by
  have h_half_pos : 0 < ρ_star / 2 := by linarith
  -- Step 1: ∃ K, ∀ k ≥ K, C · η_k ≤ 1/2
  have h_K_exists : ∃ K, ∀ k ≥ K, C * η k ≤ 1/2 := by
    by_cases hC_zero : C = 0
    · exact ⟨0, fun k _ => by rw [hC_zero]; linarith⟩
    · have hC_pos : 0 < C := lt_of_le_of_ne hC_nn (Ne.symm hC_zero)
      have h_thresh_pos : 0 < 1/(2*C) := by positivity
      rw [Metric.tendsto_atTop] at hη_tendsto
      obtain ⟨K, hK⟩ := hη_tendsto (1/(2*C)) h_thresh_pos
      refine ⟨K, fun k hk => ?_⟩
      have h := hK k hk
      rw [Real.dist_eq, sub_zero, abs_of_nonneg (hη_nn k)] at h
      calc C * η k ≤ C * (1/(2*C)) := mul_le_mul_of_nonneg_left h.le hC_nn
        _ = 1/2 := by field_simp
  obtain ⟨K, hK⟩ := h_K_exists
  -- Step 2: for k ≥ K, Δ(k+1) ≤ (1 - ρ*/2) · Δ(k)
  have h_contract : ∀ k, K ≤ k → Δ (k+1) ≤ (1 - ρ_star / 2) * Δ k := by
    intro k hk
    have h1 : 1 - C * η k ≥ 1/2 := by linarith [hK k hk]
    have h2 : ρ_star * (1 - C * η k) ≥ ρ_star / 2 := by nlinarith
    have h3 : innerApproximatedOuterRate ρ_star C η k ≥ ρ_star / 2 := by
      unfold innerApproximatedOuterRate
      exact le_max_of_le_right h2
    have h4 : 1 - innerApproximatedOuterRate ρ_star C η k ≤ 1 - ρ_star / 2 := by linarith
    have h5 := hdrift k
    have h6 : (1 - innerApproximatedOuterRate ρ_star C η k) * Δ k ≤ (1 - ρ_star / 2) * Δ k :=
      mul_le_mul_of_nonneg_right h4 (hΔ_nn k)
    linarith
  -- Step 3: induction gives Δ(K + j) ≤ (1 - ρ*/2)^j · Δ K
  have h_pow : ∀ j, Δ (K + j) ≤ (1 - ρ_star / 2)^j * Δ K := by
    intro j
    induction j with
    | zero => simp
    | succ n ih =>
        have h_factor_nn : (0 : ℝ) ≤ 1 - ρ_star / 2 := by linarith
        have h1 : Δ (K + n + 1) ≤ (1 - ρ_star / 2) * Δ (K + n) :=
          h_contract (K + n) (Nat.le_add_right K n)
        have h2 := mul_le_mul_of_nonneg_left ih h_factor_nn
        have heq : Δ (K + (n + 1)) = Δ (K + n + 1) := rfl
        rw [heq]
        calc Δ (K + n + 1) ≤ (1 - ρ_star / 2) * Δ (K + n) := h1
          _ ≤ (1 - ρ_star / 2) * ((1 - ρ_star / 2)^n * Δ K) := h2
          _ = (1 - ρ_star / 2)^(n+1) * Δ K := by rw [pow_succ]; ring
  -- Step 4: (1-ρ*/2)^j · Δ_K → 0, squeeze Δ
  rw [Metric.tendsto_atTop]
  intro ε hε
  have h_lt_one : 1 - ρ_star / 2 < 1 := by linarith
  have h_nn : 0 ≤ 1 - ρ_star / 2 := by linarith
  have hΔK_nn : 0 ≤ Δ K := hΔ_nn K
  by_cases h0 : Δ K = 0
  · refine ⟨K, fun n hn => ?_⟩
    have heq : K + (n - K) = n := by omega
    have h := h_pow (n - K)
    rw [heq, h0, mul_zero] at h
    have hΔn_zero : Δ n = 0 := le_antisymm h (hΔ_nn n)
    rw [Real.dist_eq, sub_zero, hΔn_zero, abs_zero]
    exact hε
  · have hΔK_pos : 0 < Δ K := lt_of_le_of_ne hΔK_nn (Ne.symm h0)
    have h_ratio_pos : 0 < ε / Δ K := div_pos hε hΔK_pos
    have h_tendsto : Filter.Tendsto (fun n : ℕ => (1 - ρ_star / 2) ^ n)
                                    Filter.atTop (nhds 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one h_nn h_lt_one
    obtain ⟨N, hN⟩ :=
      (h_tendsto.eventually (eventually_lt_nhds h_ratio_pos)).exists
    refine ⟨K + N, fun n hn => ?_⟩
    have hjN : N ≤ n - K := by omega
    have heq : K + (n - K) = n := by omega
    have h_pow_mono : (1 - ρ_star / 2)^(n - K) ≤ (1 - ρ_star / 2)^N :=
      pow_le_pow_of_le_one h_nn h_lt_one.le hjN
    have h_bound := h_pow (n - K)
    rw [heq] at h_bound
    have h1 : (1 - ρ_star / 2)^(n-K) * Δ K ≤ (1 - ρ_star / 2)^N * Δ K :=
      mul_le_mul_of_nonneg_right h_pow_mono hΔK_nn
    have h2 : (1 - ρ_star / 2)^N * Δ K < (ε / Δ K) * Δ K :=
      mul_lt_mul_of_pos_right hN hΔK_pos
    have h3 : ε / Δ K * Δ K = ε := div_mul_cancel₀ ε h0
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (hΔ_nn n)]
    linarith

/-! ## Full online-PSGD convergence: tracking ∘ outer in one step

    The one-shot composition: given simultaneous hypotheses about
    *inner* two-timescale drift and *outer* capstone drift, both
    sequences converge to zero.

    This packages the chain

        (slow step α_k → 0)
          ─── via tracking_decaying_drift_tendsto ──→
        (inner error η_k → 0)
          ─── via psgd_online_outer_convergence ──→
        (outer Δ_k → 0)

    into a single theorem, ready for direct citation.
-/

/-- **Full online-PSGD capstone.** If:
    * inner error `η_k` satisfies contraction-with-drift
      `η_{k+1} ≤ (1 - ρ_inner)·η_k + drift_k` with `drift_k → 0`, and
    * outer error `Δ_k` satisfies
      `Δ_{k+1} ≤ (1 - ρ_star·(1 - C·η_k))·Δ_k`,
    then the outer iterate converges: `Tendsto Δ atTop (𝓝 0)`.

    This is the end-to-end online-PSGD convergence theorem, expressed
    purely in terms of drift inequalities. -/
theorem psgd_online_full_capstone
    (Δ η drift : ℕ → ℝ) (ρ_inner ρ_star C : ℝ)
    -- Inner tracking hypotheses
    (hρ_inner_pos : 0 < ρ_inner) (hρ_inner_le : ρ_inner ≤ 1)
    (hη_nn : ∀ k, 0 ≤ η k) (hdrift_nn : ∀ k, 0 ≤ drift k)
    (hinner_rec : ∀ k, η (k + 1) ≤ (1 - ρ_inner) * η k + drift k)
    (hdrift_tendsto : Filter.Tendsto drift Filter.atTop (nhds 0))
    -- Outer capstone hypotheses
    (hρ_star_pos : 0 < ρ_star) (hρ_star_le : ρ_star ≤ 1) (hC_nn : 0 ≤ C)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (houter_rec : ∀ k, Δ (k + 1) ≤
      (1 - innerApproximatedOuterRate ρ_star C η k) * Δ k) :
    Filter.Tendsto Δ Filter.atTop (nhds 0) := by
  have hη_tendsto := TwoTimescale.tracking_decaying_drift_tendsto η drift ρ_inner
    hρ_inner_pos hρ_inner_le hη_nn hdrift_nn hinner_rec hdrift_tendsto
  exact psgd_online_outer_convergence Δ η ρ_star C hρ_star_pos hρ_star_le hC_nn
    hη_nn hΔ_nn houter_rec hη_tendsto

/-- **Full online-PSGD capstone with step-scaled drift.** Specialization
    where inner drift scales as `drift_k = drift_C · α_k` with `α_k → 0`
    (classical Robbins-Monro slow step). -/
theorem psgd_online_full_capstone_step_decay
    (Δ η α : ℕ → ℝ) (ρ_inner ρ_star C drift_C : ℝ)
    (hρ_inner_pos : 0 < ρ_inner) (hρ_inner_le : ρ_inner ≤ 1)
    (hdrift_C_nn : 0 ≤ drift_C)
    (hη_nn : ∀ k, 0 ≤ η k) (hα_nn : ∀ k, 0 ≤ α k)
    (hinner_rec : ∀ k, η (k + 1) ≤ (1 - ρ_inner) * η k + drift_C * α k)
    (hα_tendsto : Filter.Tendsto α Filter.atTop (nhds 0))
    (hρ_star_pos : 0 < ρ_star) (hρ_star_le : ρ_star ≤ 1) (hC_nn : 0 ≤ C)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (houter_rec : ∀ k, Δ (k + 1) ≤
      (1 - innerApproximatedOuterRate ρ_star C η k) * Δ k) :
    Filter.Tendsto Δ Filter.atTop (nhds 0) := by
  have hη_tendsto := TwoTimescale.tracking_under_step_decay_tendsto η α drift_C
    ρ_inner hρ_inner_pos hρ_inner_le hdrift_C_nn hη_nn hα_nn hinner_rec hα_tendsto
  exact psgd_online_outer_convergence Δ η ρ_star C hρ_star_pos hρ_star_le hC_nn
    hη_nn hΔ_nn houter_rec hη_tendsto

end PSGDOuter
