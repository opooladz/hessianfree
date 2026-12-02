/-
  # Perturbed-contraction lemmas for two-timescale tracking
  # ───────────────────────────────────────────────────────
  #
  # In a full PSGD application one would still need to derive the
  # recurrence below from the carried `Q`/`θ` updates and verify the
  # regularity of the moving target. This file proves consequences of
  # the abstract recurrence once those facts are supplied.
  #
  # ## Building blocks
  #
  #   * `perturbed_linear_contraction` — T-step bound for
  #     `Δ_{k+1} ≤ (1 − ρ)·Δ_k + b_k` with summable b.
  #
  #   * `drifting_fixed_point_tracking` — fast iterate Δ := ‖X − γ‖
  #     with moving target γ satisfying per-step bound.
  #
  #   * `two_timescale_drift_bound` — drift proportional to slow step.
  #
  # ## Concrete bias bounds (non-asymptotic, with explicit rates)
  #
  #   * `tracking_basin_linear_bound` — loose `Δ_T ≤ (1-ρ)^T·Δ_0 + T·δ̄`.
  #   * `tracking_basin_tight_bound` — tight `Δ_T ≤ (1-ρ)^T·Δ_0 + δ̄/ρ`.
  #   * `tracking_basin_asymptotic` — ∀ε > 0, eventually Δ ≤ δ̄/ρ + ε.
  #
  # ## Decaying-drift exact tracking for the supplied recurrence
  #
  #   * `tracking_decaying_drift` — δ_k → 0 ⟹ ∀ε > 0, eventually Δ ≤ ε.
  #   * `tracking_under_step_decay` — drift δ_k = C·α_k, α_k → 0.
  #   * `tracking_decaying_drift_tendsto` — Tendsto form (Mathlib API).
  #   * `tracking_under_step_decay_tendsto` — step-decay Tendsto form.
  #
  # ## Energy & rate bounds
  #
  #   * `tracking_bias_bounded_by_sum` — Δ_T ≤ Δ_0 + ∑ δ_k (bias energy).
  #   * `tracking_summable_drift_bounded` — summable drift ⟹ bounded.
  #   * `tracking_geometric_drift_rate` — δ_k ≤ D·(1-ρ)^k ⟹ T·(1-ρ)^T rate.
  #
  # These are reusable deterministic sequence bounds motivated by
  # two-timescale stochastic approximation; they are not a formalization of
  # Borkar's full probabilistic framework or a derivation for PSGD itself.
-/
import PsgdProofs.SteepestDescentCore

namespace TwoTimescale

/-! ## Perturbed linear contraction

    The "contraction with noise" inequality classical in stochastic
    approximation. Unrolling the recurrence gives an explicit bound.
-/

/-- **Perturbed linear contraction (T-step bound).**
    If `Δ_{k+1} ≤ (1 − ρ)·Δ_k + b_k` with `ρ ∈ [0, 1]` and `Δ, b ≥ 0`,
    then

        Δ_T  ≤  (1 − ρ)^T · Δ_0  +  ∑_{k<T} (1 − ρ)^{T-1-k} · b_k.

    The first term decays exponentially; the second is the
    perturbation-induced bias. If `∑ b_k < ∞`, the bias is bounded
    by `(∑ b_k) / (something depending on ρ)`. If `b_k → 0`, the bias
    also decays. -/
theorem perturbed_linear_contraction
    (Δ b : ℕ → ℝ) (ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hb_nn : ∀ k, 0 ≤ b k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + b k)
    (T : ℕ) :
    Δ T ≤ (1 - ρ)^T * Δ 0 + ∑ k ∈ Finset.range T, (1 - ρ)^(T - 1 - k) * b k := by
  induction T with
  | zero => simp
  | succ n ih =>
      have h_factor_nn : 0 ≤ 1 - ρ := by linarith
      have h_pow_nn : 0 ≤ (1 - ρ)^n := pow_nonneg h_factor_nn n
      have h1 := hrec n
      -- Δ(n+1) ≤ (1-ρ)·Δ_n + b_n ≤ (1-ρ)·[(1-ρ)^n·Δ_0 + S_n] + b_n
      --        = (1-ρ)^(n+1)·Δ_0 + (1-ρ)·S_n + b_n
      -- We need to show this ≤ (1-ρ)^(n+1)·Δ_0 + S_{n+1}
      -- where S_{n+1} = ∑_{k<n+1} (1-ρ)^(n-k) b_k = (1-ρ)·S_n + b_n. ✓
      have h_step : (1 - ρ) * Δ n + b n ≤
          (1 - ρ) * ((1 - ρ)^n * Δ 0 + ∑ k ∈ Finset.range n, (1 - ρ)^(n - 1 - k) * b k) + b n := by
        have h_mul_ih := mul_le_mul_of_nonneg_left ih h_factor_nn
        linarith
      calc Δ (n + 1) ≤ (1 - ρ) * Δ n + b n := h1
        _ ≤ (1 - ρ) * ((1 - ρ)^n * Δ 0 + ∑ k ∈ Finset.range n, (1 - ρ)^(n - 1 - k) * b k) + b n := h_step
        _ = (1 - ρ)^(n + 1) * Δ 0 + ((1 - ρ) * ∑ k ∈ Finset.range n, (1 - ρ)^(n - 1 - k) * b k + b n) := by
            rw [pow_succ]; ring
        _ = (1 - ρ)^(n + 1) * Δ 0 + ∑ k ∈ Finset.range (n + 1), (1 - ρ)^(n + 1 - 1 - k) * b k := by
            -- Expand sum via range_succ and simplify pow indices.
            rw [Finset.sum_range_succ, Finset.mul_sum]
            have h_eq : ∀ k ∈ Finset.range n,
                (1 - ρ) * ((1 - ρ)^(n - 1 - k) * b k) = (1 - ρ)^(n + 1 - 1 - k) * b k := by
              intro k hk
              have hk_lt : k < n := Finset.mem_range.mp hk
              have h_nsub : (n - 1 - k) + 1 = n + 1 - 1 - k := by omega
              rw [← h_nsub, pow_succ]
              ring
            rw [Finset.sum_congr rfl h_eq]
            -- Last term: (1-ρ)^((n+1)-1-n) · b n = (1-ρ)^0 · b n = b n.
            have h_last : (1 - ρ)^(n + 1 - 1 - n) * b n = b n := by
              have : n + 1 - 1 - n = 0 := by omega
              rw [this, pow_zero, one_mul]
            rw [h_last]

/-! ## Bounded perturbations

    An *upper* recurrence alone cannot prove that an arbitrary sequence is
    nonnegative.  The theorems below therefore take nonnegativity of a
    tracking-error sequence as an explicit hypothesis whenever it is used.
    For uniform perturbation `b_k ≤ B`, the recurrence gives a basin of size
    `O(B/ρ)`; for decaying perturbation it gives exact tracking under the
    additional hypotheses stated by each theorem.
-/

/-! ## Drifting fixed point: fast iterate tracks a moving target

    For PSGD in non-stationary training: the preconditioner `Q_k` tries
    to match `Q*(θ_k)`, but the target moves as `θ_k` updates. The
    **tracking error** `Δ_k := \|Q_k - Q*(θ_k)\|` satisfies the
    perturbed recurrence:

        Δ_{k+1}  ≤  (1-ρ)·Δ_k  +  \|Q*(θ_{k+1}) - Q*(θ_k)\|

    where the perturbation `\|Q*(θ_{k+1}) - Q*(θ_k)\|` is the **drift
    of the moving target** caused by the slow-iterate update. Under
    Lipschitz `Q*(θ)` and slow drift `\|θ_{k+1} - θ_k\| ≤ L_θ · α`
    (classical two-timescale), the drift perturbation is `O(α)`.

    Composing with `perturbed_linear_contraction`, the tracking
    error has an explicit T-step bound. -/

/-- **Drifting fixed-point tracking bound.**
    If the fast iterate's tracking error `Δ_k := \|X_k - γ_k\|`
    satisfies per-step `Δ_{k+1} ≤ (1-ρ)·Δ_k + δ_k` where
    `δ_k := \|γ_{k+1} - γ_k\|` captures target drift, then

        Δ_T  ≤  (1-ρ)^T · Δ_0  +  ∑_{k<T} (1-ρ)^(T-1-k) · δ_k.

    Specialization of `perturbed_linear_contraction` with
    `b_k := δ_k` (target drift ≡ perturbation). -/
theorem drifting_fixed_point_tracking
    (Δ δ : ℕ → ℝ) (ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hδ_nn : ∀ k, 0 ≤ δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + δ k)
    (T : ℕ) :
    Δ T ≤ (1 - ρ)^T * Δ 0 + ∑ k ∈ Finset.range T, (1 - ρ)^(T - 1 - k) * δ k :=
  perturbed_linear_contraction Δ δ ρ hρ_nn hρ_le hΔ_nn hδ_nn hrec T

/-- **Uniform drift bound** gives explicit basin of attraction size.
    If the target drift is uniformly bounded `δ_k ≤ D` (e.g., under
    bounded slow-iterate gradient updates), then the tracking error
    stays bounded by `(1-ρ)^T · Δ_0 + D · T · (1-ρ)^{T-1}` (growing
    polynomial envelope) — but this grows with T unless drift decays.

    For classical two-timescale `δ_k = O(α_k)` with `α_k → 0`, the
    perturbation decays and tracking converges. -/
theorem drifting_fixed_point_tracking_uniform_drift
    (Δ : ℕ → ℝ) (D ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1) (hD_nn : 0 ≤ D)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + D)
    (T : ℕ) :
    Δ T ≤ (1 - ρ)^T * Δ 0 + ∑ k ∈ Finset.range T, (1 - ρ)^(T - 1 - k) * D :=
  perturbed_linear_contraction Δ (fun _ => D) ρ hρ_nn hρ_le hΔ_nn
    (fun _ => hD_nn) hrec T

/-! ## Two-timescale separation: drift ≤ step-size ratio

    Classical two-timescale assumption: slow step `α_k` much smaller
    than fast step `β_k`. Under Lipschitz `γ(θ)` and gradient-scaled
    slow update `‖θ_{k+1} - θ_k‖ ≤ α_k · K`:

        drift_k = ‖γ(θ_{k+1}) - γ(θ_k)‖ ≤ L_γ · α_k · K

    The perturbation in the fast recurrence becomes `b_k = L_γ · α_k · K`.
    With `∑ α_k < ∞` (Robbins-Monro square-summable), the perturbation
    has bounded accumulation → fast iterate tracks. -/

/-- **Two-timescale perturbation from slow updates.**
    Given `δ_k := C · α_k` (drift proportional to slow step size),
    the tracking error bound becomes:

        Δ_T  ≤  (1-ρ)^T · Δ_0  +  C · ∑_{k<T} (1-ρ)^(T-1-k) · α_k. -/
theorem two_timescale_drift_bound
    (Δ α : ℕ → ℝ) (C ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1) (hC_nn : 0 ≤ C)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hα_nn : ∀ k, 0 ≤ α k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + C * α k)
    (T : ℕ) :
    Δ T ≤ (1 - ρ)^T * Δ 0 + ∑ k ∈ Finset.range T, (1 - ρ)^(T - 1 - k) * (C * α k) :=
  perturbed_linear_contraction Δ (fun k => C * α k) ρ hρ_nn hρ_le hΔ_nn
    (fun k => mul_nonneg hC_nn (hα_nn k)) hrec T

/-! ## Concrete basin-of-attraction bounds under uniform drift

    When the drift is uniformly bounded `δ_k ≤ D`, the perturbed
    recurrence has two explicit bounds:

    **Loose linear bound** (for any ρ ∈ [0, 1]):
        Δ_T  ≤  (1 - ρ)^T · Δ_0  +  T · D

    **Tight basin bound** (for ρ > 0, standard two-timescale):
        Δ_T  ≤  (1 - ρ)^T · Δ_0  +  D / ρ

    The second is the classical "basin of attraction has radius D/ρ"
    result. Under bounded slow-step drift `D = O(α)`, the basin
    shrinks to zero as α → 0. -/

/-- **Loose linear bias bound.** Tracking error stays below
    `(1-ρ)^T · Δ_0 + T · D` under uniform drift `D`. Weak but
    unconditional in ρ ∈ [0, 1] (allows `ρ = 0` degenerate case). -/
theorem tracking_basin_linear_bound
    (Δ : ℕ → ℝ) (D ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1) (hD_nn : 0 ≤ D)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + D)
    (T : ℕ) :
    Δ T ≤ (1 - ρ)^T * Δ 0 + T * D := by
  induction T with
  | zero => simp
  | succ n ih =>
      have h_factor_nn : 0 ≤ 1 - ρ := by linarith
      have h_pow_nn : 0 ≤ (1 - ρ)^n := pow_nonneg h_factor_nn n
      have hn_nn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      have h_step : (1 - ρ) * Δ n + D ≤
          (1 - ρ) * ((1 - ρ)^n * Δ 0 + n * D) + D := by
        have := mul_le_mul_of_nonneg_left ih h_factor_nn
        linarith
      have h_expand : (1 - ρ) * ((1 - ρ)^n * Δ 0 + (n : ℝ) * D) + D
          = (1 - ρ)^(n + 1) * Δ 0 + ((1 - ρ) * (n : ℝ) * D + D) := by
        rw [pow_succ]; ring
      have h_bound : (1 - ρ) * (n : ℝ) * D + D ≤ ((n + 1 : ℕ) : ℝ) * D := by
        have h1 : (1 - ρ) * (n : ℝ) ≤ (n : ℝ) := by nlinarith
        have h2 : (1 - ρ) * (n : ℝ) * D ≤ (n : ℝ) * D :=
          mul_le_mul_of_nonneg_right h1 hD_nn
        push_cast
        linarith
      calc Δ (n + 1) ≤ (1 - ρ) * Δ n + D := hrec n
        _ ≤ (1 - ρ) * ((1 - ρ)^n * Δ 0 + (n : ℝ) * D) + D := h_step
        _ = (1 - ρ)^(n + 1) * Δ 0 + ((1 - ρ) * (n : ℝ) * D + D) := h_expand
        _ ≤ (1 - ρ)^(n + 1) * Δ 0 + ((n + 1 : ℕ) : ℝ) * D := by linarith

/-- **Tight basin-of-attraction bound.** Under uniform drift `D` and
    strictly positive contraction rate `ρ > 0`:

        Δ_T  ≤  (1 - ρ)^T · Δ_0  +  D / ρ.

    The second term is the **steady-state basin radius** — the
    eventual tracking-error floor determined entirely by drift / rate.
    This is the classical two-timescale "fast iterate tracks moving
    target within an O(drift/rate) ball" statement.

    Algebraic key: `(1 - ρ) · D/ρ + D = D/ρ`, so the basin radius
    is an invariant of the recurrence. Iterating preserves it. -/
theorem tracking_basin_tight_bound
    (Δ : ℕ → ℝ) (D ρ : ℝ)
    (hρ_pos : 0 < ρ) (hρ_le : ρ ≤ 1) (hD_nn : 0 ≤ D)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + D)
    (T : ℕ) :
    Δ T ≤ (1 - ρ)^T * Δ 0 + D / ρ := by
  have hρ_ne : ρ ≠ 0 := ne_of_gt hρ_pos
  have hbasin_nn : 0 ≤ D / ρ := div_nonneg hD_nn hρ_pos.le
  induction T with
  | zero => simp; linarith
  | succ n ih =>
      have h_factor_nn : 0 ≤ 1 - ρ := by linarith
      have h_step : (1 - ρ) * Δ n + D ≤
          (1 - ρ) * ((1 - ρ)^n * Δ 0 + D / ρ) + D := by
        have := mul_le_mul_of_nonneg_left ih h_factor_nn
        linarith
      -- Key algebra: (1-ρ) · D/ρ + D = D/ρ (multiply by ρ: (1-ρ)D + ρD = D).
      have h_algebra : (1 - ρ) * ((1 - ρ)^n * Δ 0 + D / ρ) + D
          = (1 - ρ)^(n + 1) * Δ 0 + D / ρ := by
        rw [pow_succ]
        field_simp
        ring
      calc Δ (n + 1) ≤ (1 - ρ) * Δ n + D := hrec n
        _ ≤ (1 - ρ) * ((1 - ρ)^n * Δ 0 + D / ρ) + D := h_step
        _ = (1 - ρ)^(n + 1) * Δ 0 + D / ρ := h_algebra

/-- **Asymptotic basin** — taking `T → ∞` in the tight bound gives
    `limsup Δ_T ≤ D / ρ`. The transient `(1-ρ)^T · Δ_0` decays
    exponentially; the basin radius `D/ρ` is the steady-state floor.

    Stated as "for every `ε > 0`, eventually `Δ_T ≤ D/ρ + ε`." -/
theorem tracking_basin_asymptotic
    (Δ : ℕ → ℝ) (D ρ : ℝ)
    (hρ_pos : 0 < ρ) (hρ_le : ρ ≤ 1) (hD_nn : 0 ≤ D)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + D)
    (ε : ℝ) (hε_pos : 0 < ε) :
    ∃ N, ∀ T ≥ N, Δ T ≤ D / ρ + ε := by
  -- (1-ρ)^T · Δ_0 → 0, so for large T the transient is < ε.
  have h_lt_one : |1 - ρ| < 1 := by
    rw [abs_lt]; constructor <;> linarith
  -- Pick N so (1-ρ)^T · Δ 0 ≤ ε for all T ≥ N.
  by_cases hΔ0 : Δ 0 = 0
  · refine ⟨0, fun T _ => ?_⟩
    have h := tracking_basin_tight_bound Δ D ρ hρ_pos hρ_le hD_nn hΔ_nn hrec T
    rw [hΔ0, mul_zero, zero_add] at h
    linarith
  · have hΔ0_pos : 0 < Δ 0 := lt_of_le_of_ne (hΔ_nn 0) (Ne.symm hΔ0)
    -- geom decay: ∃ N, |1-ρ|^N ≤ ε / Δ 0
    have htarget : 0 < ε / Δ 0 := div_pos hε_pos hΔ0_pos
    obtain ⟨N, hN⟩ := exists_pow_lt_of_lt_one htarget h_lt_one
    have h_abs : |1 - ρ| = 1 - ρ := abs_of_nonneg (by linarith)
    rw [h_abs] at hN
    refine ⟨N, fun T hT => ?_⟩
    have h := tracking_basin_tight_bound Δ D ρ hρ_pos hρ_le hD_nn hΔ_nn hrec T
    have h_pow_nn : 0 ≤ (1 - ρ)^T := pow_nonneg (by linarith) T
    -- (1-ρ)^T ≤ (1-ρ)^N ≤ ε/Δ 0
    have h_mono : (1 - ρ)^T ≤ (1 - ρ)^N := by
      apply pow_le_pow_of_le_one (by linarith) (by linarith) hT
    have h_trans : (1 - ρ)^T * Δ 0 ≤ ε := by
      have h1 : (1 - ρ)^T * Δ 0 ≤ (1 - ρ)^N * Δ 0 :=
        mul_le_mul_of_nonneg_right h_mono hΔ0_pos.le
      have h2 : (1 - ρ)^N * Δ 0 ≤ (ε / Δ 0) * Δ 0 :=
        mul_le_mul_of_nonneg_right hN.le hΔ0_pos.le
      have h3 : (ε / Δ 0) * Δ 0 = ε := div_mul_cancel₀ ε hΔ0
      linarith
    linarith

/-! ## Decaying drift corollary: exact tracking when δ_k → 0

    The classical two-timescale conclusion: if slow-iterate drift
    decays (e.g., Robbins–Monro `α_k → 0`), then the tracking error
    converges to zero — not just to a basin, but to the true target.

    This is stronger than `tracking_basin_asymptotic`: there we fixed
    uniform drift `D`, here we let drift decay and conclude exact
    tracking.
-/

/-- **Decaying-drift exact tracking.** If the drift `δ_k → 0` as
    `k → ∞`, then the tracking error converges to zero:

        ∀ ε > 0, ∃ N, ∀ T ≥ N, Δ_T ≤ ε.

    **Proof strategy**: For any ε, pick K s.t. `δ_k ≤ ρε/2` for
    `k ≥ K`. The shifted sequence `Δ'_j := Δ_{K+j}` satisfies a
    uniform-drift recurrence with `D = ρε/2`. Apply
    `tracking_basin_asymptotic` with tolerance `ε/2`:

        Δ_T  ≤  (ρε/2) / ρ  +  ε/2  =  ε/2 + ε/2  =  ε.

    This is the classical Borkar-style "fast iterate exactly tracks
    moving target when step-sizes obey two-timescale separation"
    statement. -/
theorem tracking_decaying_drift
    (Δ δ : ℕ → ℝ) (ρ : ℝ)
    (hρ_pos : 0 < ρ) (hρ_le : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hδ_nn : ∀ k, 0 ≤ δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + δ k)
    (hδ_lim : ∀ η > 0, ∃ K, ∀ k ≥ K, δ k ≤ η)
    (ε : ℝ) (hε_pos : 0 < ε) :
    ∃ N, ∀ T ≥ N, Δ T ≤ ε := by
  have hη_pos : 0 < ρ * ε / 2 := by positivity
  obtain ⟨K, hK⟩ := hδ_lim (ρ * ε / 2) hη_pos
  -- Shifted sequence Δ' j := Δ (K + j)
  let Δ' : ℕ → ℝ := fun j => Δ (K + j)
  have hΔ'_nn : ∀ j, 0 ≤ Δ' j := fun j => hΔ_nn (K + j)
  have hrec' : ∀ j, Δ' (j + 1) ≤ (1 - ρ) * Δ' j + ρ * ε / 2 := by
    intro j
    have h1 : Δ (K + j + 1) ≤ (1 - ρ) * Δ (K + j) + δ (K + j) := hrec (K + j)
    have h2 : δ (K + j) ≤ ρ * ε / 2 := hK (K + j) (Nat.le_add_right K j)
    have heq : Δ' (j + 1) = Δ (K + j + 1) := rfl
    rw [heq]
    show Δ (K + j + 1) ≤ (1 - ρ) * Δ (K + j) + ρ * ε / 2
    linarith
  have hρε2_nn : (0 : ℝ) ≤ ρ * ε / 2 := by positivity
  have hε2_pos : (0 : ℝ) < ε / 2 := by linarith
  obtain ⟨M, hM⟩ := tracking_basin_asymptotic Δ' (ρ * ε / 2) ρ hρ_pos hρ_le
    hρε2_nn hΔ'_nn hrec' (ε / 2) hε2_pos
  refine ⟨K + M, fun T hT => ?_⟩
  have hKT : K ≤ T := le_trans (Nat.le_add_right K M) hT
  have hTM : M ≤ T - K := by omega
  have h := hM (T - K) hTM
  have hbasin : (ρ * ε / 2) / ρ = ε / 2 := by
    field_simp
  rw [hbasin] at h
  have heq : Δ' (T - K) = Δ T := by
    show Δ (K + (T - K)) = Δ T; congr 1; omega
  linarith

/-- **Summable drift corollary.** Classical Robbins–Monro hypothesis:
    `∑ α_k² < ∞` implies `α_k → 0`. For PSGD two-timescale tracking,
    summable slow-steps give decaying drift, hence exact tracking.

    This is just `tracking_decaying_drift` with the `α_k → 0`
    hypothesis explicit. -/
theorem tracking_under_step_decay
    (Δ α : ℕ → ℝ) (C ρ : ℝ)
    (hρ_pos : 0 < ρ) (hρ_le : ρ ≤ 1) (hC_nn : 0 ≤ C)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hα_nn : ∀ k, 0 ≤ α k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + C * α k)
    (hα_lim : ∀ η > 0, ∃ K, ∀ k ≥ K, α k ≤ η)
    (ε : ℝ) (hε_pos : 0 < ε) :
    ∃ N, ∀ T ≥ N, Δ T ≤ ε := by
  apply tracking_decaying_drift Δ (fun k => C * α k) ρ hρ_pos hρ_le hΔ_nn
    (fun k => mul_nonneg hC_nn (hα_nn k)) hrec
  · intro η hη_pos
    by_cases hC_zero : C = 0
    · exact ⟨0, fun k _ => by simp [hC_zero]; linarith⟩
    · have hC_pos : 0 < C := lt_of_le_of_ne hC_nn (Ne.symm hC_zero)
      have hηC_pos : 0 < η / C := div_pos hη_pos hC_pos
      obtain ⟨K, hK⟩ := hα_lim (η / C) hηC_pos
      refine ⟨K, fun k hk => ?_⟩
      have h := hK k hk
      calc C * α k ≤ C * (η / C) := mul_le_mul_of_nonneg_left h hC_nn
        _ = η := by field_simp
  · exact hε_pos

/-! ## Tendsto formulation: composes with Mathlib filter API

    Same content as `tracking_decaying_drift`, restated in terms of
    `Filter.Tendsto` so it composes with Mathlib's sequential-limit
    machinery (e.g., `Tendsto.comp`, `Tendsto.add`, a.s. convergence
    of stochastic processes).
-/

/-- **Decaying-drift exact tracking, Tendsto form.** If `δ_k → 0`,
    then the tracking error also tends to zero. Restatement of
    `tracking_decaying_drift` in Mathlib's filter language. -/
theorem tracking_decaying_drift_tendsto
    (Δ δ : ℕ → ℝ) (ρ : ℝ)
    (hρ_pos : 0 < ρ) (hρ_le : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hδ_nn : ∀ k, 0 ≤ δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + δ k)
    (hδ_tendsto : Filter.Tendsto δ Filter.atTop (nhds 0)) :
    Filter.Tendsto Δ Filter.atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hε2 : 0 < ε / 2 := by linarith
  have hδ_lim : ∀ η > 0, ∃ K, ∀ k ≥ K, δ k ≤ η := by
    intro η hη
    rw [Metric.tendsto_atTop] at hδ_tendsto
    obtain ⟨K, hK⟩ := hδ_tendsto η hη
    refine ⟨K, fun k hk => ?_⟩
    have hd := hK k hk
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (hδ_nn k)] at hd
    linarith
  obtain ⟨N, hN⟩ := tracking_decaying_drift Δ δ ρ hρ_pos hρ_le hΔ_nn hδ_nn
    hrec hδ_lim (ε / 2) hε2
  refine ⟨N, fun n hn => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (hΔ_nn n)]
  linarith [hN n hn]

/-- **Step-decay tracking, Tendsto form.** Specialization of
    `tracking_decaying_drift_tendsto` to drift `δ_k = C · α_k` where
    `α_k → 0` is a decaying slow-step sequence.

    This is the classical Robbins–Monro two-timescale conclusion for
    online PSGD: the fast preconditioner iterate tracks the moving
    target exactly when the slow-step sequence tends to zero. -/
theorem tracking_under_step_decay_tendsto
    (Δ α : ℕ → ℝ) (C ρ : ℝ)
    (hρ_pos : 0 < ρ) (hρ_le : ρ ≤ 1) (hC_nn : 0 ≤ C)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hα_nn : ∀ k, 0 ≤ α k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + C * α k)
    (hα_tendsto : Filter.Tendsto α Filter.atTop (nhds 0)) :
    Filter.Tendsto Δ Filter.atTop (nhds 0) := by
  apply tracking_decaying_drift_tendsto Δ (fun k => C * α k) ρ hρ_pos hρ_le
    hΔ_nn (fun k => mul_nonneg hC_nn (hα_nn k)) hrec
  -- C · α_k → C · 0 = 0
  have := hα_tendsto.const_mul C
  simpa using this

/-! ## Summable drift corollary: bounded tracking under summable noise

    Classical result: if the perturbation is summable (∑ δ_k < ∞),
    then the tracking error stays bounded for all time:

        Δ_T ≤ Δ_0 + ∑_k δ_k.

    The bias contribution never exceeds the total drift accumulation.
    This is the "drift energy budget" bound.
-/

/-- **Tracking bias bounded by drift sum.** Direct induction from the
    per-step recurrence: dropping the contraction factor `(1-ρ) ≤ 1`
    gives the bias bound `Δ_T ≤ Δ_0 + ∑_{k<T} δ_k`.

    Weaker than `perturbed_linear_contraction` (ignores the exponential
    decay), but uniform in ρ ∈ [0, 1] and makes the summable-drift
    case immediate. -/
theorem tracking_bias_bounded_by_sum
    (Δ δ : ℕ → ℝ) (ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hδ_nn : ∀ k, 0 ≤ δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + δ k)
    (T : ℕ) :
    Δ T ≤ Δ 0 + ∑ k ∈ Finset.range T, δ k := by
  induction T with
  | zero => simp
  | succ n ih =>
      have h_factor_le : (1 - ρ) * Δ n ≤ Δ n := by nlinarith [hΔ_nn n]
      calc Δ (n + 1) ≤ (1 - ρ) * Δ n + δ n := hrec n
        _ ≤ Δ n + δ n := by linarith
        _ ≤ (Δ 0 + ∑ k ∈ Finset.range n, δ k) + δ n := by linarith
        _ = Δ 0 + ∑ k ∈ Finset.range (n + 1), δ k := by
            rw [Finset.sum_range_succ]; ring

/-- **Summable drift ⟹ uniformly bounded tracking.** If the total
    drift sum is finite `∑ δ_k ≤ S`, then the tracking error stays
    bounded for all time: `Δ_T ≤ Δ_0 + S`. -/
theorem tracking_summable_drift_bounded
    (Δ δ : ℕ → ℝ) (ρ S : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hδ_nn : ∀ k, 0 ≤ δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + δ k)
    (hS_bound : ∀ T, ∑ k ∈ Finset.range T, δ k ≤ S)
    (T : ℕ) :
    Δ T ≤ Δ 0 + S := by
  have h := tracking_bias_bounded_by_sum Δ δ ρ hρ_nn hρ_le hΔ_nn hδ_nn hrec T
  linarith [hS_bound T]

/-! ## Geometric drift rate: drift ∝ (1-ρ)^k ⟹ tracking ∝ T·(1-ρ)^T

    Classical rate bound when drift matches the contraction rate.
    If δ_k ≤ D · (1-ρ)^k (geometric decay at contraction rate), then

        Δ_T ≤ (1-ρ)^T · Δ_0  +  D · T · (1-ρ)^(T-1).

    Factor out: `Δ_T ≤ (Δ_0 + D·T) · (1-ρ)^(T-1)` for T ≥ 1.
    Tracking error decays at rate `O(T · (1-ρ)^T)` — polynomial
    factor over the baseline exponential. This is tight: the sum
    equals `D · T · (1-ρ)^(T-1)` exactly when `δ_k = D · (1-ρ)^k`.
-/

/-- **Geometric drift rate (drift matches contraction).** If drift
    decays at the contraction rate `δ_k ≤ D · (1-ρ)^k`, then

        Δ_T ≤ (1-ρ)^T · Δ_0  +  D · T · (1-ρ)^(T-1).

    The polynomial × exponential rate is classical for two-timescale
    tracking when slow-step rate matches fast-step contraction.
-/
theorem tracking_geometric_drift_rate
    (Δ δ : ℕ → ℝ) (D ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le : ρ ≤ 1) (hD_nn : 0 ≤ D)
    (hΔ_nn : ∀ k, 0 ≤ Δ k) (hδ_nn : ∀ k, 0 ≤ δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k + δ k)
    (hδ_geom : ∀ k, δ k ≤ D * (1 - ρ)^k)
    (T : ℕ) :
    Δ T ≤ (1 - ρ)^T * Δ 0 + D * T * (1 - ρ)^(T - 1) := by
  have h_base := perturbed_linear_contraction Δ δ ρ hρ_nn hρ_le hΔ_nn hδ_nn hrec T
  -- Bound the sum: ∑(1-ρ)^(T-1-k) · δ_k ≤ ∑(1-ρ)^(T-1-k) · D · (1-ρ)^k
  --                                      = D · ∑ (1-ρ)^(T-1) = D · T · (1-ρ)^(T-1)
  have h_factor_nn : 0 ≤ 1 - ρ := by linarith
  have h_pow_nn : ∀ k, (0 : ℝ) ≤ (1 - ρ)^k := fun k => pow_nonneg h_factor_nn k
  have h_sum_bound : ∑ k ∈ Finset.range T, (1 - ρ)^(T - 1 - k) * δ k
                  ≤ D * T * (1 - ρ)^(T - 1) := by
    -- Each term: (1-ρ)^(T-1-k) · δ_k ≤ (1-ρ)^(T-1-k) · D · (1-ρ)^k
    have h_term : ∀ k ∈ Finset.range T,
        (1 - ρ)^(T - 1 - k) * δ k ≤ D * (1 - ρ)^(T - 1) := by
      intro k hk
      have hk_lt : k < T := Finset.mem_range.mp hk
      have h1 : (1 - ρ)^(T - 1 - k) * δ k ≤ (1 - ρ)^(T - 1 - k) * (D * (1 - ρ)^k) :=
        mul_le_mul_of_nonneg_left (hδ_geom k) (h_pow_nn _)
      have h2 : (1 - ρ)^(T - 1 - k) * (D * (1 - ρ)^k) =
                D * ((1 - ρ)^(T - 1 - k) * (1 - ρ)^k) := by ring
      rw [h2] at h1
      -- (1-ρ)^(T-1-k) · (1-ρ)^k = (1-ρ)^(T-1) when k ≤ T-1, i.e., k < T.
      have h_exp : (T - 1 - k) + k = T - 1 := by omega
      have h3 : (1 - ρ)^(T - 1 - k) * (1 - ρ)^k = (1 - ρ)^(T - 1) := by
        rw [← pow_add, h_exp]
      rw [h3] at h1
      exact h1
    have h_sum_le := Finset.sum_le_sum h_term
    rw [Finset.sum_const, Finset.card_range] at h_sum_le
    calc ∑ k ∈ Finset.range T, (1 - ρ)^(T - 1 - k) * δ k
        ≤ T • (D * (1 - ρ)^(T - 1)) := h_sum_le
      _ = D * T * (1 - ρ)^(T - 1) := by
          rw [nsmul_eq_mul]; ring
  linarith

end TwoTimescale
