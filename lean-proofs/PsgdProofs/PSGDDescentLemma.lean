/-
  # PSGD descent lemma — honestly derived from the iterate
  # ──────────────────────────────────────────────────────
  #
  # Earlier files in this repo (PSGDOuterConvergence, RobbinsSiegmund,
  # SteepestDescentCore, etc.) prove statements of the form
  #
  #   "IF the drift inequality holds, THEN the iterate converges."
  #
  # The drift inequality is taken as a HYPOTHESIS. A long-standing
  # (and previously under-acknowledged) issue is that for PSGD the
  # drift is not trivially derivable from the iterate: the update
  #
  #   x_{k+1} = x_k − η · P_k · ∇f(x_k),    P_k := Q_k^⊤ Q_k ⪰ 0,
  #
  # is the solution to a *whitening subproblem*, not an LMO problem,
  # so plugging x_{k+1} − x_k into the L-smoothness descent lemma does
  # NOT collapse to a gradient-norm bound the way Frank–Wolfe / Muon
  # does.
  #
  # This file derives the descent lemma from the iterate **honestly**:
  # the conclusion is a bound on the *P-weighted* gradient norm
  #
  #   ⟨∇f, P_k ∇f⟩  =  g_k^⊤ P_k g_k,
  #
  # NOT on the plain gradient norm `‖∇f‖²`. Telescoping gives
  #
  #   ∑_{k<T} g_k^⊤ P_k g_k  ≤  2·(f_0 − f*) / η.
  #
  # Converting to plain gradient convergence `min_k ‖∇f(x_k)‖² → 0`
  # requires the ADDITIONAL structural assumption
  #
  #   λ_min(P_k)  ≥  μ  > 0    uniformly in k,
  #
  # which is **not** enforced by the whitening objective. We state
  # this gap as an explicit hypothesis in
  # `psgd_plain_gradient_rate_from_eigenvalue_bound` rather than
  # absorbing it silently.
  #
  # Scalar version (this file): p_k ≥ 0 a scalar, f : ℝ → ℝ, gradient
  # f'. Extension to vector/matrix PSD operators requires either the
  # spectral inequality `‖P g‖² ≤ λ_max(P) · g^⊤ P g` or direct inner-
  # product manipulation — deferred to a follow-up file.
-/
import PsgdProofs.TwoTimescale

namespace PSGDDescent

/-! ## Scalar one-step descent

    Under L-smoothness (scalar), the update `y := x − η·p·f'(x)` with
    `η·L·p ≤ 1` and `p ≥ 0` satisfies

        f(y) ≤ f(x) − (η·p/2) · (f'(x))².

    This is the DESCENT LEMMA FROM THE PSGD ITERATE, derived directly
    — no drift assumption. The RHS involves `p·(f'(x))²` (the P-weighted
    squared gradient), not `(f'(x))²`. See file header for the reason.
-/

/-- **Scalar PSGD one-step descent from iterate.**

    Given `L`-smoothness
        `f(y) ≤ f(x) + f'(x)·(y − x) + (L/2)·(y − x)²`,
    and the scalar PSGD update `y := x − η·p·f'(x)` with PSD `p ≥ 0`
    and step-size bound `η·L·p ≤ 1`:

        f(x − η·p·f'(x)) ≤ f(x) − (η·p/2) · (f'(x))².

    Pure algebra after substitution. No hypothesis is made on `f`
    beyond the L-smoothness inequality. -/
theorem scalar_psgd_descent_step
    (f f' : ℝ → ℝ) (L : ℝ)
    (h_smooth : ∀ x y, f y ≤ f x + f' x * (y - x) + (L / 2) * (y - x)^2)
    (x η p : ℝ)
    (hη_pos : 0 < η) (hp_nn : 0 ≤ p)
    (hηLp_le : η * L * p ≤ 1) :
    f (x - η * p * f' x) ≤ f x - (η * p / 2) * (f' x)^2 := by
  have h_base := h_smooth x (x - η * p * f' x)
  -- (y − x)   = −η·p·f'(x)
  -- (y − x)²  = η²·p²·(f'(x))²
  -- f'(x)·(y − x) = −η·p·(f'(x))²
  have h_diff : (x - η * p * f' x) - x = -(η * p * f' x) := by ring
  have h_diff_sq : ((x - η * p * f' x) - x)^2 = η^2 * p^2 * (f' x)^2 := by
    rw [h_diff]; ring
  have h_linear : f' x * ((x - η * p * f' x) - x) = -(η * p * (f' x)^2) := by
    rw [h_diff]; ring
  rw [h_linear, h_diff_sq] at h_base
  -- h_base : f(y) ≤ f(x) − η·p·(f'(x))² + (L/2) · η²·p²·(f'(x))²
  -- Want:   f(y) ≤ f(x) − (η·p/2) · (f'(x))²
  -- Equivalent: (L/2)·η²·p²·(f'(x))² ≤ (η·p/2)·(f'(x))², i.e. L·η·p ≤ 1.
  have h_f_sq_nn : 0 ≤ (f' x)^2 := sq_nonneg _
  have hη_p_nn : 0 ≤ η * p := mul_nonneg hη_pos.le hp_nn
  have hηp_sq_f_nn : 0 ≤ (η * p) * (f' x)^2 := mul_nonneg hη_p_nn h_f_sq_nn
  -- Key: (L·η·p) · (η·p/2)·(f'(x))² ≤ 1 · (η·p/2)·(f'(x))²
  have h_key : (L * (η * p)) * ((η * p / 2) * (f' x)^2)
                ≤ 1 * ((η * p / 2) * (f' x)^2) := by
    apply mul_le_mul_of_nonneg_right
    · have : η * L * p = L * (η * p) := by ring
      linarith [hηLp_le, this]
    · positivity
  nlinarith [h_key, hηLp_le, h_f_sq_nn, hη_p_nn]

/-! ## Telescoped P-weighted rate

    Iterating the one-step descent gives
        f(x_T) − f* ≤ f(x_0) − f* − (η/2) · ∑_{k<T} p_k · (f'(x_k))².

    Rearranging (and using `f(x_T) ≥ f*`):

        ∑_{k<T} p_k · (f'(x_k))² ≤ 2·(f(x_0) − f*) / η.

    So `min_{k<T} p_k · (f'(x_k))² ≤ 2·(f_0 − f*) / (η·T)` — the
    classical `O(1/T)` rate on the P-weighted squared gradient.
-/

/-- **Telescoped Lyapunov bound** (used as stepping stone for the
    below theorem). No `hf_star` needed. -/
theorem scalar_psgd_telescoped_aux
    (f f' : ℝ → ℝ) (L η : ℝ) (p : ℕ → ℝ) (x : ℕ → ℝ)
    (h_smooth : ∀ a b, f b ≤ f a + f' a * (b - a) + (L / 2) * (b - a)^2)
    (hη_pos : 0 < η) (hp_nn : ∀ k, 0 ≤ p k)
    (hηLp_le : ∀ k, η * L * p k ≤ 1)
    (hupdate : ∀ k, x (k + 1) = x k - η * p k * f' (x k))
    (T : ℕ) :
    f (x T) ≤ f (x 0) - (η / 2) * ∑ k ∈ Finset.range T, p k * (f' (x k))^2 := by
  induction T with
  | zero => simp
  | succ n ih =>
      have h_step := scalar_psgd_descent_step f f' L h_smooth (x n) η (p n)
        hη_pos (hp_nn n) (hηLp_le n)
      have h_eq : x (n + 1) = x n - η * p n * f' (x n) := hupdate n
      rw [h_eq, Finset.sum_range_succ]
      have key : f (x 0) - η / 2 *
            (∑ k ∈ Finset.range n, p k * (f' (x k))^2 + p n * (f' (x n))^2)
          = f (x 0) - η / 2 * ∑ k ∈ Finset.range n, p k * (f' (x k))^2
            - (η * p n / 2) * (f' (x n))^2 := by ring
      rw [key]
      linarith [h_step, ih]

/-- **Scalar PSGD telescoped descent.**
    Given the per-step descent (from `scalar_psgd_descent_step`) and
    `f_star ≤ f(x_T)`, the partial sum of P-weighted squared gradients
    is bounded by the initial suboptimality:

        ∑_{k<T} p_k · (f'(x_k))² ≤ 2·(f(x_0) − f_star) / η.

    **Honest from-iterate rate**: we do NOT need `f'` to be bounded
    or the iterate to satisfy any pre-existing drift. -/
theorem scalar_psgd_telescoped_pweighted_rate
    (f f' : ℝ → ℝ) (L η : ℝ) (p : ℕ → ℝ) (x : ℕ → ℝ) (f_star : ℝ)
    (h_smooth : ∀ a b, f b ≤ f a + f' a * (b - a) + (L / 2) * (b - a)^2)
    (hη_pos : 0 < η) (hp_nn : ∀ k, 0 ≤ p k)
    (hηLp_le : ∀ k, η * L * p k ≤ 1)
    (hupdate : ∀ k, x (k + 1) = x k - η * p k * f' (x k))
    (T : ℕ) (hf_star : f_star ≤ f (x T)) :
    (η / 2) * ∑ k ∈ Finset.range T, p k * (f' (x k))^2
      ≤ f (x 0) - f_star := by
  have h_telescope := scalar_psgd_telescoped_aux f f' L η p x h_smooth
    hη_pos hp_nn hηLp_le hupdate T
  linarith

/-- **Explicit min-bound form.** At least one step has P-weighted
    squared gradient `≤ 2·(f_0 − f_star) / (η · T)`:

        ∃ k < T,  p_k · (f'(x_k))²  ≤  2·(f_0 − f_star) / (η·T).

    This is the `O(1/T)` rate on the P-weighted gradient — the
    analog of Frank–Wolfe's `O(1/T)` nuclear-norm rate, but with
    the critical caveat that `p_k · (f'(x_k))²` is NOT the plain
    `(f'(x_k))²`. See `psgd_plain_gradient_gap` below. -/
theorem scalar_psgd_min_pweighted_gradient_rate
    (f f' : ℝ → ℝ) (L η : ℝ) (p : ℕ → ℝ) (x : ℕ → ℝ) (f_star : ℝ)
    (h_smooth : ∀ a b, f b ≤ f a + f' a * (b - a) + (L / 2) * (b - a)^2)
    (hη_pos : 0 < η) (hp_nn : ∀ k, 0 ≤ p k)
    (hηLp_le : ∀ k, η * L * p k ≤ 1)
    (hupdate : ∀ k, x (k + 1) = x k - η * p k * f' (x k))
    (T : ℕ) (hT_pos : 0 < T) (hf_star : f_star ≤ f (x T)) :
    ∃ k < T, p k * (f' (x k))^2 ≤ 2 * (f (x 0) - f_star) / (η * T) := by
  by_contra h_all
  push_neg at h_all
  -- h_all : ∀ k < T, 2·Δ/(ηT) < p_k · (f'(x_k))²
  -- Sum: 2·Δ · T/(ηT) = 2Δ/η < ∑ p_k · (f')² ≤ 2Δ/η. Contradiction.
  have h_tele := scalar_psgd_telescoped_pweighted_rate f f' L η p x f_star
    h_smooth hη_pos hp_nn hηLp_le hupdate T hf_star
  -- Each term strictly greater than threshold
  have h_sum_lower :
      (T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)) ≤
      ∑ k ∈ Finset.range T, p k * (f' (x k))^2 := by
    rw [show ((T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)))
            = ∑ _k ∈ Finset.range T, 2 * (f (x 0) - f_star) / (η * T) by
      rw [Finset.sum_const, Finset.card_range]; ring]
    exact Finset.sum_le_sum (fun k hk => (h_all k (Finset.mem_range.mp hk)).le)
  have hT_pos_R : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT_pos
  have hηT_pos : (0 : ℝ) < η * T := mul_pos hη_pos hT_pos_R
  have h_simplify : (T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)) =
                    2 * (f (x 0) - f_star) / η := by
    field_simp
  rw [h_simplify] at h_sum_lower
  -- h_tele: (η/2) · sum ≤ f_0 − f*, i.e., sum ≤ 2(f_0−f*)/η.
  have h_sum_upper : ∑ k ∈ Finset.range T, p k * (f' (x k))^2
                      ≤ 2 * (f (x 0) - f_star) / η := by
    have : (η / 2) * ∑ k ∈ Finset.range T, p k * (f' (x k))^2
         ≤ f (x 0) - f_star := h_tele
    have hη2_pos : 0 < η / 2 := by linarith
    have h := div_le_div_of_nonneg_right this (le_of_lt hη2_pos)
    calc ∑ k ∈ Finset.range T, p k * (f' (x k))^2
        = ((η / 2) * ∑ k ∈ Finset.range T, p k * (f' (x k))^2) / (η / 2) := by
          field_simp
      _ ≤ (f (x 0) - f_star) / (η / 2) := h
      _ = 2 * (f (x 0) - f_star) / η := by field_simp
  -- Strict < vs ≤, but the sum's lower bound equals the upper: need strict
  -- Actually: h_all gives STRICT inequality on each term, but we rounded
  -- to .le above. Let's redo with strict:
  have h_sum_strict :
      (T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)) <
      ∑ k ∈ Finset.range T, p k * (f' (x k))^2 := by
    have h_each_strict : ∀ k ∈ Finset.range T,
        2 * (f (x 0) - f_star) / (η * T) < p k * (f' (x k))^2 :=
      fun k hk => h_all k (Finset.mem_range.mp hk)
    rw [show ((T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)))
            = ∑ _k ∈ Finset.range T, 2 * (f (x 0) - f_star) / (η * T) by
      rw [Finset.sum_const, Finset.card_range]; ring]
    exact Finset.sum_lt_sum_of_nonempty (Finset.nonempty_range_iff.mpr
      (Nat.pos_iff_ne_zero.mp hT_pos)) h_each_strict
  rw [h_simplify] at h_sum_strict
  linarith

/-! ## The gap: P-weighted rate vs plain gradient rate

    The P-weighted quantity `p_k · (f'(x_k))²` is what we actually
    bound. Converting to `(f'(x_k))²` requires `p_k ≥ μ > 0` uniformly
    — a structural assumption on the iterate that is NOT enforced by
    the whitening objective alone.

    We state this gap as an explicit corollary, rather than absorbing
    it silently.
-/

/-- **Plain gradient rate — under `p_k ≥ μ > 0` bound.**

    If the preconditioner eigenvalues are uniformly bounded below by
    `μ > 0`, then the P-weighted rate upgrades to a plain-gradient
    rate:

        ∃ k < T,  (f'(x_k))²  ≤  2·(f_0 − f_star) / (μ·η·T).

    **This is the honest statement**: the `μ > 0` bound is a
    hypothesis, not a theorem. PSGD's whitening subproblem does not
    enforce it in general; it depends on problem structure (the
    signal-to-noise ratio, the gradient covariance geometry, etc.). -/
theorem scalar_psgd_min_plain_gradient_rate_under_eigenvalue_bound
    (f f' : ℝ → ℝ) (L η : ℝ) (p : ℕ → ℝ) (x : ℕ → ℝ) (f_star : ℝ)
    (h_smooth : ∀ a b, f b ≤ f a + f' a * (b - a) + (L / 2) * (b - a)^2)
    (hη_pos : 0 < η) (hp_nn : ∀ k, 0 ≤ p k)
    (hηLp_le : ∀ k, η * L * p k ≤ 1)
    (hupdate : ∀ k, x (k + 1) = x k - η * p k * f' (x k))
    (T : ℕ) (hT_pos : 0 < T) (hf_star : f_star ≤ f (x T))
    -- THE GAP — explicit hypothesis, not a conclusion:
    (μ : ℝ) (hμ_pos : 0 < μ) (hp_lb : ∀ k < T, μ ≤ p k) :
    ∃ k < T, (f' (x k))^2 ≤ 2 * (f (x 0) - f_star) / (μ * η * T) := by
  obtain ⟨k, hk_lt, h_pw⟩ := scalar_psgd_min_pweighted_gradient_rate f f' L η p x
    f_star h_smooth hη_pos hp_nn hηLp_le hupdate T hT_pos hf_star
  refine ⟨k, hk_lt, ?_⟩
  have h_pk_lb : μ ≤ p k := hp_lb k hk_lt
  have h_f_sq_nn : 0 ≤ (f' (x k))^2 := sq_nonneg _
  have h_pk_times_f : μ * (f' (x k))^2 ≤ p k * (f' (x k))^2 :=
    mul_le_mul_of_nonneg_right h_pk_lb h_f_sq_nn
  have h_combined : μ * (f' (x k))^2 ≤ 2 * (f (x 0) - f_star) / (η * T) := by
    linarith
  have hT_pos_R : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT_pos
  have hηT_pos : (0 : ℝ) < η * T := mul_pos hη_pos hT_pos_R
  have hμηT_pos : (0 : ℝ) < μ * η * T := by positivity
  -- μ · (f')² ≤ 2Δ/(ηT) ⟹ (f')² ≤ 2Δ/(μηT)
  rw [le_div_iff₀ hμηT_pos]
  rw [le_div_iff₀ hηT_pos] at h_combined
  -- h_combined : μ · (f')² · (η * T) ≤ 2·(f_0 - f*)
  -- Goal: (f')² · (μ * η * T) ≤ 2·(f_0 - f*)
  nlinarith [h_combined]

/-! ## Documentation of the structural gap

    The hypothesis `hp_lb : ∀ k < T, μ ≤ p k` in
    `scalar_psgd_min_plain_gradient_rate_under_eigenvalue_bound`
    is **exactly** what distinguishes "PSGD has a rate" from "PSGD
    converges in the sense Frank–Wolfe / Muon do".

    Frank–Wolfe / Muon: the LMO structure guarantees
        ⟨∇f, x_{k+1} − x_k⟩ = −η · ‖∇f‖_*         (or `-η · ‖∇f‖²`)
    — a plain gradient-norm quantity, no extra hypothesis needed.

    PSGD: the whitening update only guarantees
        ⟨∇f, x_{k+1} − x_k⟩ = −η · g_k^⊤ P_k g_k
    — a P-weighted quantity. The conversion to plain gradient norm
    requires `λ_min(P_k) ≥ μ > 0`, which is not enforced by whitening.

    This file formalizes the descent lemma HONESTLY: the conclusion
    is in the P-weighted norm, and the lift to the plain norm is
    flagged as a hypothesis, not a theorem. -/

end PSGDDescent
