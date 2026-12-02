/-
  # Steepest descent core: L-smooth descent lemma + LMO rate
  # ─────────────────────────────────────────────────────────
  #
  # The **descent lemma** underlying Muon, PSGD, and all steepest-descent
  # methods. For an L-smooth objective `f : V → ℝ` and an LMO-optimal
  # update direction `aStar` (arg-min of `⟨X, ∇f⟩` over `‖X‖ ≤ 1`):
  #
  #     f(x − η · aStar) ≤ f(x) − η · ‖∇f(x)‖_*   + L η² / 2
  #
  # Here `‖·‖_*` is the DUAL norm (our operator→nuclear pairing in the
  # Muon case). Telescoping over T steps and choosing `η = 1/√T`
  # gives the classical `O(1/√T)` rate on non-convex smooth problems,
  # and `O(1/T)` under convexity.
  #
  # This complements **leloykun's** abstract steepest-descent framework
  # (https://github.com/leloykun/steepest-descent-lean) which proves the
  # full stochastic + momentum + weight-decay version. Our simpler
  # deterministic core suffices to showcase how Muon's FW direction
  # (from `GeneralMuonFW`) fits into the rate story.
-/
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open scoped InnerProductSpace

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-! ## L-smoothness (quadratic upper bound) -/

/-- **L-smoothness via the quadratic upper bound.** Rather than phrasing
    smoothness via gradient-Lipschitz (which requires the full Taylor
    machinery to connect to the descent inequality), we take the
    quadratic upper bound itself as the definition. This is equivalent
    when `f` has a continuous `L`-Lipschitz gradient on the relevant
    set, and is all we need for the descent-step argument. -/
def IsLSmoothAt (f : V → ℝ) (L : ℝ) (x : V) (grad_f_x : V →L[ℝ] ℝ) : Prop :=
  ∀ y : V, f y ≤ f x + grad_f_x (y - x) + (L / 2) * ‖y - x‖ ^ 2

/-! ## LMO optimality (generic dual functional) -/

/-- **LMO-optimal in the dual (arg-min form).** A direction `aStar : V`
    minimizes the linear functional `φ : V →L[ℝ] ℝ` over the closed
    unit ball. This is exactly the data leloykun calls `aStar` in
    `SteepestDescentPathGeometryContext`, and what we proved for the
    matrix operator-norm case in `SteepestDescentLMO`. -/
def IsLMOArgMin (aStar : V) (φ : V →L[ℝ] ℝ) : Prop :=
  ‖aStar‖ ≤ 1 ∧ ∀ X : V, ‖X‖ ≤ 1 → φ aStar ≤ φ X

/-- **LMO-optimal value = `-‖φ‖_*`** where `‖·‖_*` is the dual norm.
    Specifically, `φ aStar = -sup_{‖X‖≤1} (-φ X) = -‖φ‖_{op}` where
    `‖φ‖_{op}` is the operator norm of `φ` as a continuous linear
    functional. We phrase this abstractly — for concrete instances
    (e.g., Muon matrix case) users should supply the dual-norm
    identification. -/
noncomputable def LMOValue (φ : V →L[ℝ] ℝ) (aStar : V) : ℝ := -φ aStar

/-! ## The descent lemma -/

/-- **Steepest-descent one-step decrease (assuming `L ≥ 0`).** -/
theorem steepest_descent_step_bound_nonneg
    (f : V → ℝ) (x : V) (grad_f_x : V →L[ℝ] ℝ) (L : ℝ)
    (hL : 0 ≤ L)
    (hf_smooth : IsLSmoothAt f L x grad_f_x)
    (η : ℝ) (hη : 0 ≤ η)
    (aStar : V) (hAS : ‖aStar‖ ≤ 1) :
    f (x + η • aStar) ≤ f x + η * grad_f_x aStar + (L / 2) * η ^ 2 := by
  have h := hf_smooth (x + η • aStar)
  have h_sub : x + η • aStar - x = η • aStar := by abel
  rw [h_sub] at h
  have h_grad_smul : grad_f_x (η • aStar) = η * grad_f_x aStar := by
    simp [map_smul, smul_eq_mul]
  rw [h_grad_smul] at h
  -- `‖η • aStar‖² = η² · ‖aStar‖² ≤ η² · 1 = η²` since ‖aStar‖ ≤ 1 and η ≥ 0.
  have h_norm_sq : ‖η • aStar‖ ^ 2 ≤ η ^ 2 := by
    rw [norm_smul]
    rw [Real.norm_eq_abs, abs_of_nonneg hη]
    have hAS_sq : ‖aStar‖ ^ 2 ≤ 1 := by
      have hAS_nn : 0 ≤ ‖aStar‖ := norm_nonneg _
      nlinarith
    nlinarith [hAS_sq, sq_nonneg η]
  have h_L_bound : (L / 2) * ‖η • aStar‖ ^ 2 ≤ (L / 2) * η ^ 2 :=
    mul_le_mul_of_nonneg_left h_norm_sq (by linarith)
  linarith

/-- **LMO descent step**: combining LMO-optimality with the descent
    lemma gives the descent inequality

        f(x + η · aStar) ≤ f(x) + η · φ(aStar) + L η² / 2
                         ≤ f(x) − η · ‖φ‖_*   + L η² / 2

    where `‖φ‖_* := -φ(aStar) = max_{‖X‖≤1} −φ(X) = max_{‖X‖≤1} ⟨X, −∇f(x)⟩`
    is the dual norm (LMOValue of the negative functional).

    For Muon / matrix operator-norm: `‖φ‖_* = ‖∇f(x)‖_{nuclear}`, the
    nuclear norm of the gradient. -/
theorem lmo_descent_step
    (f : V → ℝ) (x : V) (grad_f_x : V →L[ℝ] ℝ) (L : ℝ)
    (hL : 0 ≤ L)
    (hf_smooth : IsLSmoothAt f L x grad_f_x)
    (η : ℝ) (hη : 0 ≤ η)
    (aStar : V) (hLMO : IsLMOArgMin aStar grad_f_x) :
    f (x + η • aStar) ≤ f x - η * LMOValue grad_f_x aStar + (L / 2) * η ^ 2 := by
  have h_step := steepest_descent_step_bound_nonneg f x grad_f_x L hL hf_smooth η hη aStar hLMO.1
  -- `η * grad_f_x aStar = -η * (-grad_f_x aStar) = -η * LMOValue`
  have h_eq : η * grad_f_x aStar = -(η * LMOValue grad_f_x aStar) := by
    unfold LMOValue
    ring
  linarith

/-! ## Iterated descent: T-step rate from one-step bound

    Given a sequence of one-step descent inequalities
        `f(x_{k+1}) ≤ f(x_k) − η · Γ_k + L η² / 2`
    where `Γ_k := ‖∇f(x_k)‖_*` is the LMO-value at step `k`, telescoping
    over `T` steps gives

        η · (∑_{k<T} Γ_k) ≤ Δ_0 + T · L η² / 2
        min_{k<T} Γ_k ≤ (1/(η T)) Δ_0 + L η / 2

    Choosing `η ≍ 1/√T` gives `min_k Γ_k = O(√(L Δ_0 / T))`
    — the classical `O(1/√T)` gradient-norm rate for (possibly
    non-convex) L-smooth optimization. -/

/-- **Telescoped gradient-norm rate.** Given `T`-step sequence
    `x : ℕ → V` with initial-value `Δ_0 := f(x 0) − f*` (lower bound)
    and one-step descent `f(x_{k+1}) ≤ f(x_k) − η · Γ k + L η² / 2`,
    the minimum LMO-value over the trajectory is bounded by
        `min_{k<T} Γ_k ≤ Δ_0 / (η T) + L η / 2`. -/
theorem telescoped_min_gradient_norm
    (f_vals : ℕ → ℝ) (Γ : ℕ → ℝ) (L η : ℝ) (T : ℕ)
    (hη_pos : 0 < η) (hT_pos : 0 < T)
    (hstep : ∀ k < T, f_vals (k + 1) ≤ f_vals k - η * Γ k + (L / 2) * η ^ 2)
    (hΓ_nn : ∀ k, 0 ≤ Γ k)
    (f_star : ℝ) (hf_star : ∀ k ≤ T, f_star ≤ f_vals k) :
    (∃ k < T, Γ k ≤ (f_vals 0 - f_star) / (η * T) + L * η / 2) := by
  -- Telescope: sum over k < T of (f k - f (k+1)) ≥ η · ∑ Γ - T L η² / 2
  -- LHS = f 0 - f T ≤ f 0 - f_star = Δ_0.
  -- So η · ∑ Γ ≤ Δ_0 + T L η² / 2. Divide by η T: mean Γ ≤ Δ_0 / (ηT) + Lη/2.
  -- min ≤ mean.
  by_contra h_all
  push_neg at h_all
  -- h_all : ∀ k < T, Γ k > Δ_0 / (η T) + L η / 2
  -- Summing: ∑_{k<T} Γ k > T · (Δ_0 / (η T) + L η / 2) = Δ_0 / η + T L η / 2
  -- Multiplying by η: η · ∑_{k<T} Γ k > Δ_0 + T L η² / 2.
  have h_sum_step : ∀ n, n ≤ T →
      f_vals 0 - f_vals n ≥ η * (∑ k ∈ Finset.range n, Γ k) - (n : ℝ) * (L / 2) * η ^ 2 := by
    intro n hnT
    induction n with
    | zero => simp
    | succ m ih =>
        have hmT : m ≤ T := Nat.le_of_succ_le hnT
        have hm_lt : m < T := hnT
        have hstep_m := hstep m hm_lt
        have ih_m := ih hmT
        rw [Finset.sum_range_succ]
        push_cast
        linarith
  have h_last := h_sum_step T le_rfl
  have h_f_star_le : f_star ≤ f_vals T := hf_star T le_rfl
  -- Strict lower bound on sum from h_all:
  have h_sum_strict_lower :
      (T : ℝ) * ((f_vals 0 - f_star) / (η * T) + L * η / 2)
      < ∑ k ∈ Finset.range T, Γ k := by
    have hT_pos_real : (0 : ℝ) < T := Nat.cast_pos.mpr hT_pos
    have hη_T_ne : η * (T : ℝ) ≠ 0 := mul_ne_zero hη_pos.ne' hT_pos_real.ne'
    calc (T : ℝ) * ((f_vals 0 - f_star) / (η * T) + L * η / 2)
        = ∑ k ∈ Finset.range T, ((f_vals 0 - f_star) / (η * T) + L * η / 2) := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      _ < ∑ k ∈ Finset.range T, Γ k :=
          Finset.sum_lt_sum_of_nonempty
            (Finset.nonempty_range_iff.mpr (Nat.pos_iff_ne_zero.mp hT_pos))
            (fun k hk => h_all k (Finset.mem_range.mp hk))
  -- Combine: η · ∑ Γ > η · T · ((f 0 - f*) / (ηT) + Lη/2) = (f 0 - f*) + T L η² / 2.
  -- And η · ∑ Γ ≤ f 0 - f_T + T L η² / 2 ≤ f 0 - f* + T L η² / 2. Contradiction.
  have hT_pos_real : (0 : ℝ) < T := Nat.cast_pos.mpr hT_pos
  have h_contra : η * ∑ k ∈ Finset.range T, Γ k >
                  (f_vals 0 - f_star) + (T : ℝ) * (L / 2) * η ^ 2 := by
    have h_mul := (mul_lt_mul_of_pos_left h_sum_strict_lower hη_pos)
    have h_rhs_eq : η * ((T : ℝ) * ((f_vals 0 - f_star) / (η * T) + L * η / 2))
                  = (f_vals 0 - f_star) + (T : ℝ) * (L / 2) * η ^ 2 := by
      field_simp
    linarith [h_rhs_eq.symm.trans_le h_mul.le]
  linarith [h_last, h_contra]

/-! ## Linear contraction under weight decay

    When an iteration has the form

        Δ_{k+1} ≤ (1 − λη) · Δ_k + A · η²

    (a linear contraction `Δ · (1 − λη)` plus a constant bias `Aη²`),
    unrolling gives the closed-form bound

        Δ_T ≤ (1 − λη)^T · Δ_0 + A · η²  · (1 − (1 − λη)^T) / (λη)
            ≤ (1 − λη)^T · Δ_0 + A · η / λ.

    This is the exact shape of **leloykun's star-convex weight-decay
    rate**: an exponential contraction factor `(1−λη)^T` plus a
    learning-rate-dependent bias `A·η/λ` (vanishes with η → 0 but
    competes with the contraction). -/

/-- **Linear contraction + geometric-sum bias** (deterministic). -/
theorem linear_contraction_iterate
    (Δ : ℕ → ℝ) (lam η A : ℝ)
    (hlam_pos : 0 < lam) (hη_pos : 0 < η)
    (hlam_η_le_one : lam * η ≤ 1)
    (hA_nn : 0 ≤ A)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - lam * η) * Δ k + A * η ^ 2)
    (T : ℕ) :
    Δ T ≤ (1 - lam * η) ^ T * Δ 0 + A * η / lam := by
  induction T with
  | zero =>
      simp
      have : 0 ≤ A * η / lam :=
        div_nonneg (mul_nonneg hA_nn hη_pos.le) hlam_pos.le
      linarith
  | succ n ih =>
      have hfactor_nn : 0 ≤ 1 - lam * η := by linarith
      -- Step: Δ(n+1) ≤ (1-λη)·Δn + A·η² ≤ (1-λη)·RHS_n + A·η²
      have h1 := hrec n
      have h2 : (1 - lam * η) * Δ n ≤
                (1 - lam * η) * ((1 - lam * η) ^ n * Δ 0 + A * η / lam) :=
        mul_le_mul_of_nonneg_left ih hfactor_nn
      -- Expand: (1-λη)·(1-λη)^n · Δ_0 = (1-λη)^(n+1) · Δ_0
      --         (1-λη)·(A·η/λ) + A·η² = A·η/λ · (1-λη) + A·η² = A·η/λ - A·η² + A·η² = A·η/λ.
      -- So (1-λη)·RHS_n + A·η² = (1-λη)^(n+1) · Δ_0 + A·η/λ.
      have h_coeff : (1 - lam * η) * (A * η / lam) + A * η ^ 2 = A * η / lam := by
        field_simp
        ring
      calc Δ (n + 1) ≤ (1 - lam * η) * Δ n + A * η ^ 2 := h1
        _ ≤ (1 - lam * η) * ((1 - lam * η) ^ n * Δ 0 + A * η / lam) + A * η ^ 2 := by
            linarith
        _ = (1 - lam * η) ^ (n + 1) * Δ 0 +
            ((1 - lam * η) * (A * η / lam) + A * η ^ 2) := by ring
        _ = (1 - lam * η) ^ (n + 1) * Δ 0 + A * η / lam := by rw [h_coeff]

/-- **Exponential form of the linear contraction bound.** Combines
    `linear_contraction_iterate` with the elementary inequality
    `(1 − x)^T ≤ exp(−x·T)` for `x ∈ [0, 1]` to give the cleaner
    closed form:

        Δ_T ≤ exp(−λη·T) · Δ_0  +  A·η/λ.

    This is the shape of leloykun's star-convex rate (minus the noise /
    momentum terms which are orthogonal additive contributions). -/
theorem linear_contraction_iterate_exp
    (Δ : ℕ → ℝ) (lam η A : ℝ)
    (hlam_pos : 0 < lam) (hη_pos : 0 < η)
    (hlam_η_le_one : lam * η ≤ 1)
    (hA_nn : 0 ≤ A)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hΔ0_nn : 0 ≤ Δ 0)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - lam * η) * Δ k + A * η ^ 2)
    (T : ℕ) :
    Δ T ≤ Real.exp (-(lam * η * T)) * Δ 0 + A * η / lam := by
  have h_base := linear_contraction_iterate Δ lam η A hlam_pos hη_pos
    hlam_η_le_one hA_nn hΔ_nn hrec T
  -- Apply `(1-x)^T ≤ exp(-xT)` for x ∈ [0,1].
  have hxη_nn : 0 ≤ lam * η := (mul_pos hlam_pos hη_pos).le
  have h_pow_bound : (1 - lam * η) ^ T ≤ Real.exp (-(lam * η * T)) := by
    have h_one_sub_le : 1 - lam * η ≤ Real.exp (-(lam * η)) := by
      have h_le := Real.add_one_le_exp (-(lam * η))
      linarith
    have h_one_sub_nn : 0 ≤ 1 - lam * η := by linarith
    calc (1 - lam * η) ^ T
        ≤ (Real.exp (-(lam * η))) ^ T := by
          exact pow_le_pow_left₀ h_one_sub_nn h_one_sub_le T
      _ = Real.exp (-(lam * η * T)) := by
          rw [← Real.exp_nat_mul]
          congr 1
          ring
  have h_mul := mul_le_mul_of_nonneg_right h_pow_bound hΔ0_nn
  linarith

/-! ## Optimal step-size / AM-GM lower bound -/

/-- **AM-GM lower bound for the rate function.**
    The rate bound `Δ_0/(ηT) + L·η/2` attains its minimum at
    `η* = √(2Δ_0 / (L·T))`, with minimum value `√(2·L·Δ_0 / T)`.

    This is the classical `O(1/√T)` rate with optimal step-size tuning.
    Applied to our `telescoped_min_gradient_norm`, it gives the best
    achievable gradient-norm bound without fixing η upfront. -/
theorem rate_am_gm_lower_bound
    (Δ₀ L T η : ℝ)
    (hΔ₀_nn : 0 ≤ Δ₀) (hL_nn : 0 ≤ L) (hT_pos : 0 < T) (hη_pos : 0 < η) :
    Real.sqrt (2 * L * Δ₀ / T) ≤ Δ₀ / (η * T) + L * η / 2 := by
  -- AM-GM: a + b ≥ 2·√(a·b), with a = Δ₀/(ηT), b = Lη/2.
  -- Product: ab = Δ₀·L / (2T); 2√(ab) = √(2LΔ₀/T).
  have ha_nn : 0 ≤ Δ₀ / (η * T) := div_nonneg hΔ₀_nn (mul_pos hη_pos hT_pos).le
  have hb_nn : 0 ≤ L * η / 2 := by positivity
  have h_ab : Δ₀ / (η * T) * (L * η / 2) = L * Δ₀ / (2 * T) := by
    field_simp
  have h_am_gm : 2 * Real.sqrt (Δ₀ / (η * T) * (L * η / 2)) ≤
                 Δ₀ / (η * T) + L * η / 2 := by
    -- a + b ≥ 2√(ab): use (√a - √b)² ≥ 0, i.e., a + b - 2·√a·√b ≥ 0.
    have hab_nn : 0 ≤ Δ₀ / (η * T) * (L * η / 2) := mul_nonneg ha_nn hb_nn
    set a := Δ₀ / (η * T)
    set b := L * η / 2
    have h_sa_nn : 0 ≤ Real.sqrt a := Real.sqrt_nonneg _
    have h_sb_nn : 0 ≤ Real.sqrt b := Real.sqrt_nonneg _
    have h_sa_sq : Real.sqrt a ^ 2 = a := Real.sq_sqrt ha_nn
    have h_sb_sq : Real.sqrt b ^ 2 = b := Real.sq_sqrt hb_nn
    have h_sqrt_mul : Real.sqrt (a * b) = Real.sqrt a * Real.sqrt b :=
      Real.sqrt_mul ha_nn b
    rw [h_sqrt_mul]
    nlinarith [sq_nonneg (Real.sqrt a - Real.sqrt b), h_sa_sq, h_sb_sq,
               mul_nonneg h_sa_nn h_sb_nn]
  -- `2 √(ab) = √(4ab) = √(2LΔ₀/T)`
  have h_sqrt_rewrite :
      Real.sqrt (2 * L * Δ₀ / T) = 2 * Real.sqrt (Δ₀ / (η * T) * (L * η / 2)) := by
    rw [h_ab]
    rw [show (2 * L * Δ₀ / T) = 4 * (L * Δ₀ / (2 * T)) by ring]
    rw [Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 4)]
    rw [show Real.sqrt 4 = 2 by
      rw [show (4:ℝ) = 2^2 by norm_num]; exact Real.sqrt_sq (by norm_num : (0:ℝ) ≤ 2)]
  rw [h_sqrt_rewrite]
  exact h_am_gm

/-- **Stochastic AM-GM lower bound.** For the stochastic-rate formula
    `Δ_0/(η·T) + σ + L·η/2`, the minimum achievable value (over η > 0)
    is `√(2·L·Δ_0/T) + σ` — the deterministic optimum plus the variance
    floor.

        √(2·L·Δ_0/T) + σ  ≤  Δ_0/(η·T) + σ + L·η/2.

    This captures the classical bias-variance tradeoff: with optimal
    step-size tuning, the rate is `O(1/√T) + σ`. -/
theorem rate_am_gm_stochastic_lower_bound
    (Δ₀ L T η sigma : ℝ)
    (hΔ₀_nn : 0 ≤ Δ₀) (hL_nn : 0 ≤ L) (hT_pos : 0 < T) (hη_pos : 0 < η)
    (hσ_nn : 0 ≤ sigma) :
    Real.sqrt (2 * L * Δ₀ / T) + sigma ≤ Δ₀ / (η * T) + sigma + L * η / 2 := by
  have h := rate_am_gm_lower_bound Δ₀ L T η hΔ₀_nn hL_nn hT_pos hη_pos
  linarith

/-- **Elementary comparison: `(1-x)^T ≤ exp(-x·T)` for `x ∈ [0, 1]`.**

    Combines `Real.add_one_le_exp` pointwise (`1 - x ≤ exp(-x)`) with
    `pow_le_pow_left₀` for `T`-fold iteration, then `Real.exp_nat_mul`
    to collapse the power of `exp`.

    Connects the discrete `(1-λη)^T`-contraction form (from e.g.
    `tracking_basin_tight_bound`) to the continuous-time exponential
    decay form used in leloykun-style weight-decay bounds and
    continuous-time analysis. -/
theorem one_sub_pow_le_exp_neg_mul_nat
    (x : ℝ) (hx_nn : 0 ≤ x) (hx_le : x ≤ 1) (T : ℕ) :
    (1 - x) ^ T ≤ Real.exp (-(x * T)) := by
  have h_one_sub_le : 1 - x ≤ Real.exp (-x) := by
    have h := Real.add_one_le_exp (-x); linarith
  have h_one_sub_nn : 0 ≤ 1 - x := by linarith
  calc (1 - x) ^ T
      ≤ (Real.exp (-x)) ^ T := pow_le_pow_left₀ h_one_sub_nn h_one_sub_le T
    _ = Real.exp (-(x * T)) := by
        rw [← Real.exp_nat_mul]; congr 1; ring

/-! ## PL / strong-convexity linear rate -/

/-- **Noise-free linear contraction → exponential decay.**
    Specialization of `linear_contraction_iterate` to `A = 0`:
    pure exponential decay `Δ_T ≤ (1-ρ)^T · Δ_0` from the
    one-step contraction `Δ_{k+1} ≤ (1-ρ)·Δ_k`.

    This is the rate one gets under the **Polyak–Łojasiewicz (PL)
    inequality** `‖∇f(x)‖² ≥ 2μ·(f(x)−f*)` combined with `L`-smoothness:
    with step `η = 1/L`, one step of gradient descent yields
    `Δ_{k+1} ≤ (1 − μ/L)·Δ_k`, and this lemma converts to the full
    `Δ_T ≤ (1 − μ/L)^T · Δ_0` rate. -/
theorem pl_linear_contraction
    (Δ : ℕ → ℝ) (ρ : ℝ)
    (hρ_nn : 0 ≤ ρ) (hρ_le_one : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k)
    (T : ℕ) :
    Δ T ≤ (1 - ρ) ^ T * Δ 0 := by
  -- Induction on T; one-step follows from hrec and (1-ρ) ≥ 0.
  induction T with
  | zero => simp
  | succ n ih =>
      have h1 := hrec n
      have hfactor_nn : 0 ≤ 1 - ρ := by linarith
      have h2 : (1 - ρ) * Δ n ≤ (1 - ρ) * ((1 - ρ) ^ n * Δ 0) :=
        mul_le_mul_of_nonneg_left ih hfactor_nn
      calc Δ (n + 1) ≤ (1 - ρ) * Δ n := h1
        _ ≤ (1 - ρ) * ((1 - ρ) ^ n * Δ 0) := h2
        _ = (1 - ρ) ^ (n + 1) * Δ 0 := by ring

/-- **PL → eventual ε-suboptimality.**
    Under pure linear contraction `Δ_{k+1} ≤ (1 − ρ)·Δ_k` with `ρ > 0`,
    `Δ_T → 0` geometrically; explicitly, for any `ε > 0` there exists `T`
    with `Δ_T ≤ ε`. With ρ = μ/L and `Δ_0 = f(W_0) − f*`:

        T ≥ log(Δ_0/ε) / log(1/(1−ρ))  ⇒  Δ_T ≤ ε.

    Stated here as the qualitative "can get arbitrarily small". -/
theorem pl_eventually_small
    (Δ : ℕ → ℝ) (ρ : ℝ)
    (hρ_pos : 0 < ρ) (hρ_le_one : ρ ≤ 1)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - ρ) * Δ k)
    (ε : ℝ) (hε_pos : 0 < ε) :
    ∃ T : ℕ, Δ T ≤ ε := by
  -- Case 1: Δ 0 ≤ ε already.
  by_cases h : Δ 0 ≤ ε
  · exact ⟨0, h⟩
  push_neg at h
  -- Δ 0 > ε. Use (1-ρ)^T · Δ 0 → 0 and pick T large enough.
  have h1_sub : 1 - ρ < 1 := by linarith
  have h1_sub_nn : 0 ≤ 1 - ρ := by linarith
  have h_tendsto : Filter.Tendsto (fun T : ℕ => (1 - ρ) ^ T * Δ 0)
                                    Filter.atTop (nhds (0 * Δ 0)) := by
    have := tendsto_pow_atTop_nhds_zero_of_lt_one h1_sub_nn h1_sub
    exact this.mul_const (Δ 0)
  simp at h_tendsto
  -- Extract T s.t. (1-ρ)^T · Δ 0 < ε.
  obtain ⟨T, hT⟩ := (h_tendsto.eventually (eventually_lt_nhds hε_pos)).exists
  refine ⟨T, ?_⟩
  have h_bound := pl_linear_contraction Δ ρ hρ_pos.le hρ_le_one hΔ_nn hrec T
  linarith

/-! ## Classical Frank–Wolfe O(1/T) rate (variable step size)

    With step size `η_k = 2/(k+2)` (the classical FW rule), the
    convex-L-smooth-bounded-domain rate bumps from O(1/√T) to O(1/T):

        Δ_T ≤ 2·C / (T+2)

    where `C = L·D²/2` bundles the smoothness constant and domain
    diameter. This is the standard rate for Frank-Wolfe on compact
    convex domains. -/

/-- **Frank–Wolfe O(1/T) induction lemma.** If `Δ : ℕ → ℝ` is a
    non-negative sequence satisfying

        Δ_{k+1} ≤ (k/(k+2))·Δ_k + C/(k+2)²

    with `C ≥ Δ_0`, then

        Δ_T ≤ 2C / (T+2).

    Direct induction — at each step `(2k+1)(k+3) ≤ 2(k+2)²` because
    `(2k+1)(k+3) = 2k² + 7k + 3` and `2(k+2)² = 2k² + 8k + 8`, with
    difference `k + 5 > 0`. -/
theorem fw_variable_step_rate
    (Δ : ℕ → ℝ) (C : ℝ)
    (hC_nn : 0 ≤ C) (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hΔ0_le : Δ 0 ≤ C)
    (hrec : ∀ k, Δ (k + 1) ≤ ((k : ℝ) / (k + 2)) * Δ k + C / ((k + 2)^2)) :
    ∀ T : ℕ, Δ T ≤ 2 * C / (T + 2) := by
  intro T
  induction T with
  | zero =>
      -- Δ 0 ≤ C ≤ 2C/2 = C.
      simp; linarith
  | succ n ih =>
      -- Δ(n+1) ≤ (n/(n+2)) Δ_n + C/(n+2)².
      -- With ih: Δ_n ≤ 2C/(n+2).
      -- So Δ(n+1) ≤ (n/(n+2)) · 2C/(n+2) + C/(n+2)² = 2Cn/(n+2)² + C/(n+2)² = (2n+1)C/(n+2)².
      -- Want: (2n+1)C/(n+2)² ≤ 2C/(n+3).
      -- ⟺ (2n+1)(n+3) ≤ 2(n+2)².
      -- Expand: (2n+1)(n+3) = 2n²+7n+3; 2(n+2)² = 2n²+8n+8. Diff: n+5 ≥ 0.
      have h_step := hrec n
      have h_np2_pos : (0 : ℝ) < (n : ℝ) + 2 := by positivity
      have h_np3_pos : (0 : ℝ) < (n : ℝ) + 3 := by positivity
      have h_coeff_nn : (0 : ℝ) ≤ (n : ℝ) / ((n : ℝ) + 2) := by positivity
      have h_ih_scale :
          ((n : ℝ) / ((n : ℝ) + 2)) * Δ n ≤
          ((n : ℝ) / ((n : ℝ) + 2)) * (2 * C / ((n : ℝ) + 2)) :=
        mul_le_mul_of_nonneg_left ih h_coeff_nn
      have h_combined : Δ (n + 1) ≤
          ((n : ℝ) / ((n : ℝ) + 2)) * (2 * C / ((n : ℝ) + 2)) + C / ((n : ℝ) + 2)^2 := by
        linarith
      -- Simplify: (n/(n+2)) · (2C/(n+2)) + C/(n+2)² = (2nC + C)/(n+2)² = (2n+1)C/(n+2)².
      have h_rw :
          ((n : ℝ) / ((n : ℝ) + 2)) * (2 * C / ((n : ℝ) + 2)) + C / ((n : ℝ) + 2)^2 =
          (2 * (n : ℝ) + 1) * C / ((n : ℝ) + 2)^2 := by
        field_simp
      rw [h_rw] at h_combined
      -- Final: (2n+1)C/(n+2)² ≤ 2C/(n+3).
      have h_alg : (2 * (n : ℝ) + 1) * C / ((n : ℝ) + 2)^2 ≤ 2 * C / ((n : ℝ) + 3) := by
        rw [div_le_div_iff₀ (by positivity) h_np3_pos]
        -- Goal: (2n+1)·C·(n+3) ≤ 2·C·(n+2)².
        -- Use C ≥ 0 and (2n+1)(n+3) ≤ 2(n+2)².
        have h_poly : (2 * (n : ℝ) + 1) * ((n : ℝ) + 3) ≤ 2 * ((n : ℝ) + 2)^2 := by
          nlinarith [sq_nonneg ((n : ℝ) + 2), sq_nonneg ((n : ℝ))]
        nlinarith [h_poly, hC_nn]
      have h_cast : ((n : ℝ) + 3) = ((n + 1 : ℕ) : ℝ) + 2 := by push_cast; ring
      rw [h_cast] at h_alg
      exact le_trans h_combined h_alg

/-! ## Stochastic telescoped rate (with variance term) -/

/-- **Stochastic telescoped gradient-norm rate.** The stochastic version
    of `telescoped_min_gradient_norm`: the one-step descent is allowed
    an extra `η · σ` noise term (from noisy gradient estimation), and
    the rate acquires an additional `σ` term:

        min_{k<T} Γ_k ≤ Δ_0 / (η T) + σ + L η / 2.

    This captures the classical bias-variance tradeoff in stochastic
    gradient methods: as step size `η → 0`, the optimization-error
    `Δ_0/(ηT) + Lη/2` increases, but the variance term `σ` stays. -/
theorem telescoped_min_gradient_norm_stochastic
    (f_vals : ℕ → ℝ) (Γ : ℕ → ℝ) (L η sigma : ℝ) (T : ℕ)
    (hη_pos : 0 < η) (hT_pos : 0 < T) (hσ_nn : 0 ≤ sigma)
    (hstep : ∀ k < T,
      f_vals (k + 1) ≤ f_vals k - η * Γ k + η * sigma + (L / 2) * η ^ 2)
    (hΓ_nn : ∀ k, 0 ≤ Γ k)
    (f_star : ℝ) (hf_star : ∀ k ≤ T, f_star ≤ f_vals k) :
    (∃ k < T, Γ k ≤ (f_vals 0 - f_star) / (η * T) + sigma + L * η / 2) := by
  -- Translate to deterministic form: let Γ' k := Γ k - σ. Then
  -- one-step: f_{k+1} ≤ f_k - η (Γ k - σ) + Lη²/2 = f_k - η Γ' k + Lη²/2.
  -- The "Γ' k" may be negative, but the telescoped proof doesn't need Γ ≥ 0
  -- for the forward step; it only uses it at the end. Let's just redo the proof directly.
  by_contra h_all
  push_neg at h_all
  -- h_all : ∀ k < T, Γ k > (f_0 - f*) / (η T) + σ + L η / 2
  -- Sum: ∑ Γ > T · ((f_0 - f*) / (η T) + σ + L η / 2) = (f_0-f*)/η + T σ + T L η / 2
  -- Mult by η: η ∑ Γ > (f_0 - f*) + T η σ + T L η² / 2
  have h_sum_step : ∀ n, n ≤ T →
      f_vals 0 - f_vals n ≥ η * (∑ k ∈ Finset.range n, Γ k)
        - (n : ℝ) * η * sigma - (n : ℝ) * (L / 2) * η ^ 2 := by
    intro n hnT
    induction n with
    | zero => simp
    | succ m ih =>
        have hmT : m ≤ T := Nat.le_of_succ_le hnT
        have hm_lt : m < T := hnT
        have hstep_m := hstep m hm_lt
        have ih_m := ih hmT
        rw [Finset.sum_range_succ]
        push_cast
        linarith
  have h_last := h_sum_step T le_rfl
  have h_f_star_le : f_star ≤ f_vals T := hf_star T le_rfl
  have hT_pos_real : (0 : ℝ) < T := Nat.cast_pos.mpr hT_pos
  have h_sum_strict_lower :
      (T : ℝ) * ((f_vals 0 - f_star) / (η * T) + sigma + L * η / 2)
      < ∑ k ∈ Finset.range T, Γ k := by
    calc (T : ℝ) * ((f_vals 0 - f_star) / (η * T) + sigma + L * η / 2)
        = ∑ k ∈ Finset.range T, ((f_vals 0 - f_star) / (η * T) + sigma + L * η / 2) := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      _ < ∑ k ∈ Finset.range T, Γ k :=
          Finset.sum_lt_sum_of_nonempty
            (Finset.nonempty_range_iff.mpr (Nat.pos_iff_ne_zero.mp hT_pos))
            (fun k hk => h_all k (Finset.mem_range.mp hk))
  have h_contra : η * ∑ k ∈ Finset.range T, Γ k >
                  (f_vals 0 - f_star) + (T : ℝ) * η * sigma + (T : ℝ) * (L / 2) * η ^ 2 := by
    have h_mul := mul_lt_mul_of_pos_left h_sum_strict_lower hη_pos
    have h_rhs_eq : η * ((T : ℝ) * ((f_vals 0 - f_star) / (η * T) + sigma + L * η / 2))
                  = (f_vals 0 - f_star) + (T : ℝ) * η * sigma + (T : ℝ) * (L / 2) * η ^ 2 := by
      field_simp
    linarith [h_rhs_eq.symm.trans_le h_mul.le]
  linarith [h_last, h_contra]
