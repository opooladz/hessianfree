/-
  # Scalar QEQ convergence (algebraic content)
  # ──────────────────────────────────────────
  #
  # In reduced coordinates `s := Q · √|g|`, the scalar QEQ update
  # becomes `s_{k+1} = s · (1 − α(s⁴ − 1))`. Fixed point `s = 1`,
  # local linear rate `|1 − 4α|`. At `α = 1/4` the linear rate
  # vanishes — quadratic convergence, matching NS.
-/
import PsgdProofs.WhiteningFramework

/-- **Scalar QEQ update in reduced coordinates.** -/
noncomputable def qeqScalarReduced (α s : ℝ) : ℝ := s * (1 - α * (s^4 - 1))

/-- **Fixed point at `s = 1`.** -/
theorem qeqScalarReduced_fixed_at_one (α : ℝ) :
    qeqScalarReduced α 1 = 1 := by
  unfold qeqScalarReduced; ring

/-- **Linearized error polynomial.** With `ε := s − 1`:
        `qeqScalarReduced α (1+ε) − 1
         = (1−4α)ε − 10αε² − 10αε³ − 5αε⁴ − αε⁵`.
    The coefficient of `ε` is `1 − 4α` — the linear contraction rate
    at the fixed point. -/
theorem qeqScalarReduced_error_polynomial (α ε : ℝ) :
    qeqScalarReduced α (1 + ε) - 1 =
    (1 - 4*α) * ε - 10*α * ε^2 - 10*α * ε^3 - 5*α * ε^4 - α * ε^5 := by
  unfold qeqScalarReduced; ring

/-- **At `α = 1/4`, the linear coefficient vanishes** — local
    quadratic convergence (matching scalar Newton–Schulz).
    With α = 1/4, the error equals `ε² · (−5/2 − 5ε/2 − 5ε²/4 − ε³/4)`. -/
theorem qeqScalarReduced_quadratic_at_quarter (ε : ℝ) :
    qeqScalarReduced (1/4) (1 + ε) - 1 =
    ε^2 * (-5/2 - 5*ε/2 - 5*ε^2/4 - ε^3/4) := by
  unfold qeqScalarReduced; ring

/-- **Quadratic convergence bound for scalar QEQ at α = 1/4.**
    For `|ε| ≤ 1/2`, the error contraction factor
    `|−5/2 − 5ε/2 − 5ε²/4 − ε³/4|` is bounded by `5`, hence

        |ε_{k+1}| ≤ 5 · ε_k².

    This is the quadratic-convergence statement: squared error decreases
    multiplicatively by a bounded factor each step. Combined with
    `qeqScalarReduced_quadratic_at_quarter` (the exact polynomial), this
    closes the QEQ-drift-from-iterate story (caveat #3) at the level of
    the specific scalar QEQ update. -/
theorem qeqScalarReduced_quadratic_bound
    (ε : ℝ) (hε : |ε| ≤ 1/2) :
    |qeqScalarReduced (1/4) (1 + ε) - 1| ≤ 5 * ε^2 := by
  rw [qeqScalarReduced_quadratic_at_quarter]
  -- |ε² · p(ε)| = ε² · |p(ε)| ≤ ε² · 5
  rw [abs_mul, abs_of_nonneg (sq_nonneg ε)]
  have hε2_nn : 0 ≤ ε^2 := sq_nonneg _
  have h_ε_lo : -(1/2 : ℝ) ≤ ε := (abs_le.mp hε).1
  have h_ε_hi : ε ≤ 1/2 := (abs_le.mp hε).2
  have h_ε_sq_le : ε^2 ≤ 1/4 := by nlinarith
  -- Direct polynomial bound via nlinarith with all the squared hints.
  have h_poly_bound : |(-5/2 - 5*ε/2 - 5*ε^2/4 - ε^3/4)| ≤ 5 := by
    rw [abs_le]
    refine ⟨?_, ?_⟩
    · nlinarith [h_ε_sq_le, sq_nonneg ε, sq_nonneg (ε - 1/2), sq_nonneg (ε + 1/2),
                 mul_self_nonneg ε, h_ε_lo, h_ε_hi]
    · nlinarith [h_ε_sq_le, sq_nonneg ε, sq_nonneg (ε - 1/2), sq_nonneg (ε + 1/2),
                 mul_self_nonneg ε, h_ε_lo, h_ε_hi]
  calc ε^2 * |(-5/2 - 5*ε/2 - 5*ε^2/4 - ε^3/4)|
      ≤ ε^2 * 5 := mul_le_mul_of_nonneg_left h_poly_bound hε2_nn
    _ = 5 * ε^2 := by ring

/-- **Lyapunov quadratic drift at α=1/4.**
    Setting `V(ε) := ε²`, the QEQ Lyapunov satisfies

        V(ε_{k+1}) ≤ 25 · V(ε_k)²    (for |ε_k| ≤ 1/2).

    This is the **quadratic convergence** statement: `V_{k+1} ≤ C · V_k²`
    for some constant `C`. Starting from `V_0 ≤ v_0` small enough that
    `C · v_0 < 1`, the iteration converges double-exponentially fast to 0.

    The specific form `V_{k+1} ≤ C·V_k²` is STRONGER than the linear
    Robbins-Siegmund drift `V_{k+1} ≤ V_k − c·α·V_k + α²·σ²`. It's the
    signature of Newton-Schulz-style iteration, and it's why `α = 1/4`
    is the 'critical' step for the scalar QEQ update. -/
theorem qeqScalarReduced_lyapunov_quadratic_drift
    (ε : ℝ) (hε : |ε| ≤ 1/2) :
    (qeqScalarReduced (1/4) (1 + ε) - 1)^2 ≤ 25 * (ε^2)^2 := by
  have h_bound := qeqScalarReduced_quadratic_bound ε hε
  have h_new_nn : 0 ≤ |qeqScalarReduced (1/4) (1 + ε) - 1| := abs_nonneg _
  have h_5eps2_nn : 0 ≤ 5 * ε^2 := by
    have := sq_nonneg ε; linarith
  calc (qeqScalarReduced (1/4) (1 + ε) - 1)^2
      = |qeqScalarReduced (1/4) (1 + ε) - 1|^2 := (sq_abs _).symm
    _ ≤ (5 * ε^2)^2 := by
        exact pow_le_pow_left₀ h_new_nn h_bound 2
    _ = 25 * (ε^2)^2 := by ring

/-! ## Iterated scalar QEQ quadratic convergence

    From the one-step bound `|ε_{k+1}| ≤ 5·ε_k²`, under the initial
    condition `|ε_0| < 1/5`, the iterate `ε_k := qeqScalarReduced k (1+ε_0) - 1`
    exhibits the Newton–Schulz-style double-exponential convergence

        |ε_k|  ≤  (5·|ε_0|)^(2^k) / 5.

    Starting from `|ε_0| = 1/6`, after 10 steps `|ε_10| ≤ (5/6)^1024 / 5`
    — machine-precision convergence in a constant number of iterations. -/

/-- **Iterated scalar QEQ update at α = 1/4.** -/
noncomputable def qeqScalarIterate : ℕ → ℝ → ℝ
  | 0, s => s
  | k + 1, s => qeqScalarReduced (1/4) (qeqScalarIterate k s)

/-- **Invariant: the error stays ≤ 1/5 under `|ε_0| ≤ 1/5`.**
    From `|ε_{k+1}| ≤ 5·ε_k²` and `|ε_k| ≤ 1/5`:
    `|ε_{k+1}| ≤ 5·(1/5)² = 1/5`. -/
theorem qeqScalarIterate_error_bounded
    (ε : ℝ) (hε : |ε| ≤ 1/5) (k : ℕ) :
    |qeqScalarIterate k (1 + ε) - 1| ≤ 1/5 := by
  induction k with
  | zero =>
      show |(1 + ε) - 1| ≤ 1/5
      simpa using hε
  | succ n ih =>
      -- ε_n has |ε_n| ≤ 1/5 ≤ 1/2, apply qeqScalarReduced_quadratic_bound.
      set ε_n : ℝ := qeqScalarIterate n (1 + ε) - 1 with hε_n_def
      have h_repr : qeqScalarIterate n (1 + ε) = 1 + ε_n := by
        rw [hε_n_def]; ring
      have h_bound_n : |ε_n| ≤ 1/2 := le_trans ih (by norm_num)
      have h_quad := qeqScalarReduced_quadratic_bound ε_n h_bound_n
      -- |ε_{n+1}| = |qeq(1+ε_n) - 1| ≤ 5·ε_n² ≤ 5·(1/5)² = 1/5.
      show |qeqScalarIterate (n + 1) (1 + ε) - 1| ≤ 1/5
      rw [qeqScalarIterate, h_repr]
      have h_ε_n_sq : ε_n^2 ≤ (1/5)^2 := by
        have := sq_nonneg ε_n
        have := sq_abs ε_n
        nlinarith [ih, abs_nonneg ε_n]
      calc |qeqScalarReduced (1/4) (1 + ε_n) - 1|
          ≤ 5 * ε_n^2 := h_quad
        _ ≤ 5 * (1/5)^2 := by linarith [mul_le_mul_of_nonneg_left h_ε_n_sq (by norm_num : (0:ℝ) ≤ 5)]
        _ = 1/5 := by norm_num

/-- **Double-exponential convergence.** Under `|ε_0| ≤ 1/5`,
    the scalar QEQ iterate at α = 1/4 satisfies

        |ε_k|  ≤  (5·|ε_0|)^(2^k) / 5.

    The `(5·|ε_0|)^(2^k)` term goes double-exponentially to 0 when
    `5·|ε_0| < 1` (i.e., `|ε_0| < 1/5`). -/
theorem qeqScalarIterate_double_exp_bound
    (ε : ℝ) (hε : |ε| ≤ 1/5) (k : ℕ) :
    |qeqScalarIterate k (1 + ε) - 1| ≤ (5 * |ε|)^(2^k) / 5 := by
  induction k with
  | zero =>
      have h1 : qeqScalarIterate 0 (1 + ε) - 1 = ε := by simp [qeqScalarIterate]
      have h2 : (5 * |ε|)^(2^0) / 5 = |ε| := by simp
      rw [h1, h2]
  | succ n ih =>
      set ε_n : ℝ := qeqScalarIterate n (1 + ε) - 1 with hε_n_def
      have h_repr : qeqScalarIterate n (1 + ε) = 1 + ε_n := by
        rw [hε_n_def]; ring
      have h_bdd : |ε_n| ≤ 1/5 := qeqScalarIterate_error_bounded ε hε n
      have h_bdd2 : |ε_n| ≤ 1/2 := le_trans h_bdd (by norm_num)
      have h_quad := qeqScalarReduced_quadratic_bound ε_n h_bdd2
      show |qeqScalarIterate (n + 1) (1 + ε) - 1| ≤ (5 * |ε|)^(2^(n+1)) / 5
      rw [qeqScalarIterate, h_repr]
      -- |ε_{n+1}| ≤ 5 · ε_n² ≤ 5 · (|ε_n|)²
      -- IH: |ε_n| ≤ (5|ε|)^(2^n)/5
      -- Square: ε_n² ≤ ((5|ε|)^(2^n)/5)² = (5|ε|)^(2^(n+1))/25
      -- So 5·ε_n² ≤ (5|ε|)^(2^(n+1))/5.
      have h_5abs_nn : 0 ≤ 5 * |ε| := by have := abs_nonneg ε; linarith
      have h_abs_ε_n_nn : 0 ≤ |ε_n| := abs_nonneg _
      have h_pow_nn : 0 ≤ (5 * |ε|)^(2^n) := pow_nonneg h_5abs_nn _
      have h_sq_bound : ε_n^2 ≤ ((5 * |ε|)^(2^n) / 5)^2 := by
        have : |ε_n|^2 ≤ ((5 * |ε|)^(2^n) / 5)^2 :=
          pow_le_pow_left₀ h_abs_ε_n_nn ih 2
        rwa [sq_abs] at this
      calc |qeqScalarReduced (1/4) (1 + ε_n) - 1|
          ≤ 5 * ε_n^2 := h_quad
        _ ≤ 5 * ((5 * |ε|)^(2^n) / 5)^2 :=
            mul_le_mul_of_nonneg_left h_sq_bound (by norm_num)
        _ = (5 * |ε|)^(2^(n+1)) / 5 := by
            rw [div_pow, ← pow_mul]
            have h_pow_eq : (5:ℝ)^2 = 25 := by norm_num
            rw [h_pow_eq]
            have h_nat_mul : 2^n * 2 = 2^(n+1) := by ring
            rw [h_nat_mul]
            ring
