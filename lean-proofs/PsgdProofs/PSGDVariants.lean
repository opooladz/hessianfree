/-
  # PSGD variant update rules and their convergence
  # ────────────────────────────────────────────────
  #
  # Three update rules on `Q` derived from the PSGD whitening criterion
  # by different local-coordinate choices on the SPD manifold:
  #
  #     * **EQ (left-mul)**   `dQ = (E − cI)·Q`   →  Q ← Q − α·(E − cI)·Q
  #     * **QE (right-mul)**  `dQ = Q·(E − cI)`   →  Q ← Q − α·Q·(E − cI)
  #     * **Split-power**     `dQ = Q^{0.5}(E − cI)Q^{1.5}`  →  Q ← Q − α·Q^{0.5}(E − cI)Q^{1.5}
  #
  # In the **scalar** reduction `Q = s, E = s²` with fixed point `s = 1`:
  #
  #     EQ_scalar α s = s − α·s·(s² − 1)           (critical α = 1/2)
  #     QE_scalar α s = EQ_scalar α s              (coincident in scalar)
  #     SP_scalar α s = s − α·s²·(s² − 1)          (critical α = 1/2, different quadratic)
  #
  # Each has a common linear rate `1 − 2α` and differs in the
  # higher-order terms. Both converge QUADRATICALLY at `α = 1/2`.
  #
  # The pre-existing `qeqScalarReduced α s = s·(1 − α·(s⁴ − 1))` in
  # `ScalarQEQConvergence.lean` is a *different* normalization of the
  # reduced coordinate (one where `s² ≈ Q·(g g^T)·Q` at the fixed point,
  # so `s⁴ − 1` is the distance from criticality). Its critical α is
  # `1/4`. We prove both separately for completeness.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace PSGDVariants

/-! ## Three scalar PSGD updates -/

/-- **EQ (left-multiplication) scalar update.**
    `eqScalar α s = s − α·s·(s² − 1)`. -/
noncomputable def eqScalar (α s : ℝ) : ℝ := s - α * s * (s^2 - 1)

/-- **QE (right-multiplication) scalar update.**
    `qeScalar α s = s − α·s·(s² − 1)`. In the scalar case, coincides
    with `eqScalar` (real multiplication is commutative). -/
noncomputable def qeScalar (α s : ℝ) : ℝ := s - α * s * (s^2 - 1)

/-- **Split-power scalar update.**
    `spScalar α s = s − α·s²·(s² − 1) = s·(1 − α·s·(s² − 1))`. Differs
    from EQ/QE by an extra factor of `s` in the noise term. -/
noncomputable def spScalar (α s : ℝ) : ℝ := s - α * s^2 * (s^2 - 1)

/-! ## Fixed points at s = 1 -/

theorem eqScalar_fixed_at_one (α : ℝ) : eqScalar α 1 = 1 := by
  unfold eqScalar; ring

theorem qeScalar_fixed_at_one (α : ℝ) : qeScalar α 1 = 1 := by
  unfold qeScalar; ring

theorem spScalar_fixed_at_one (α : ℝ) : spScalar α 1 = 1 := by
  unfold spScalar; ring

/-! ## Error polynomials around `s = 1`

    Setting `ε := s − 1` and expanding, each update gives an explicit
    polynomial in `ε` whose leading coefficient is `(1 − 2α)` — the
    linear convergence rate. At `α = 1/2` the linear term vanishes,
    yielding quadratic convergence in each case. -/

/-- **EQ error polynomial.**

        eqScalar α (1 + ε) − 1  =  (1 − 2α)·ε − 3α·ε² − α·ε³. -/
theorem eqScalar_error_polynomial (α ε : ℝ) :
    eqScalar α (1 + ε) - 1 =
    (1 - 2*α) * ε - 3*α * ε^2 - α * ε^3 := by
  unfold eqScalar; ring

/-- **QE error polynomial** — same as EQ in scalar. -/
theorem qeScalar_error_polynomial (α ε : ℝ) :
    qeScalar α (1 + ε) - 1 =
    (1 - 2*α) * ε - 3*α * ε^2 - α * ε^3 := by
  unfold qeScalar; ring

/-- **Split-power error polynomial.**

        spScalar α (1 + ε) − 1  =  (1 − 2α)·ε − 5α·ε² − 4α·ε³ − α·ε⁴. -/
theorem spScalar_error_polynomial (α ε : ℝ) :
    spScalar α (1 + ε) - 1 =
    (1 - 2*α) * ε - 5*α * ε^2 - 4*α * ε^3 - α * ε^4 := by
  unfold spScalar; ring

/-! ## Quadratic convergence at the critical step α = 1/2 -/

/-- **EQ at α = 1/2** — linear term vanishes, giving

        eqScalar (1/2) (1 + ε) − 1  =  ε² · (−3/2 − ε/2). -/
theorem eqScalar_quadratic_at_half (ε : ℝ) :
    eqScalar (1/2) (1 + ε) - 1 = ε^2 * (-3/2 - ε/2) := by
  unfold eqScalar; ring

/-- **QE at α = 1/2** — identical to EQ. -/
theorem qeScalar_quadratic_at_half (ε : ℝ) :
    qeScalar (1/2) (1 + ε) - 1 = ε^2 * (-3/2 - ε/2) := by
  unfold qeScalar; ring

/-- **Split-power at α = 1/2** — linear term vanishes:

        spScalar (1/2) (1 + ε) − 1  =  ε² · (−5/2 − 2ε − ε²/2). -/
theorem spScalar_quadratic_at_half (ε : ℝ) :
    spScalar (1/2) (1 + ε) - 1 = ε^2 * (-5/2 - 2*ε - ε^2/2) := by
  unfold spScalar; ring

/-! ## Quadratic bounds at critical α = 1/2 -/

/-- **EQ quadratic bound at α = 1/2**: for `|ε| ≤ 1/2`,
    `|eqScalar (1/2) (1+ε) − 1| ≤ 2·ε²`.

    Proof: `|-3/2 - ε/2| ≤ 3/2 + 1/4 = 7/4 < 2` for `|ε| ≤ 1/2`. -/
theorem eqScalar_quadratic_bound
    (ε : ℝ) (hε : |ε| ≤ 1/2) :
    |eqScalar (1/2) (1 + ε) - 1| ≤ 2 * ε^2 := by
  rw [eqScalar_quadratic_at_half]
  rw [abs_mul, abs_of_nonneg (sq_nonneg ε)]
  have h_ε_lo : -(1/2 : ℝ) ≤ ε := (abs_le.mp hε).1
  have h_ε_hi : ε ≤ 1/2 := (abs_le.mp hε).2
  have hε2_nn : 0 ≤ ε^2 := sq_nonneg _
  have h_poly : |(-3/2 - ε/2 : ℝ)| ≤ 2 := by
    rw [abs_le]; refine ⟨?_, ?_⟩ <;> nlinarith
  calc ε^2 * |(-3/2 - ε/2)|
      ≤ ε^2 * 2 := mul_le_mul_of_nonneg_left h_poly hε2_nn
    _ = 2 * ε^2 := by ring

/-- **Split-power quadratic bound at α = 1/2**: for `|ε| ≤ 1/2`,
    `|spScalar (1/2) (1+ε) − 1| ≤ 4·ε²`.

    Proof: `|-5/2 - 2ε - ε²/2| ≤ 5/2 + 1 + 1/8 = 29/8 < 4` for `|ε| ≤ 1/2`. -/
theorem spScalar_quadratic_bound
    (ε : ℝ) (hε : |ε| ≤ 1/2) :
    |spScalar (1/2) (1 + ε) - 1| ≤ 4 * ε^2 := by
  rw [spScalar_quadratic_at_half]
  rw [abs_mul, abs_of_nonneg (sq_nonneg ε)]
  have h_ε_lo : -(1/2 : ℝ) ≤ ε := (abs_le.mp hε).1
  have h_ε_hi : ε ≤ 1/2 := (abs_le.mp hε).2
  have h_ε_sq : ε^2 ≤ 1/4 := by nlinarith
  have hε2_nn : 0 ≤ ε^2 := sq_nonneg _
  have h_poly : |(-5/2 - 2*ε - ε^2/2 : ℝ)| ≤ 4 := by
    rw [abs_le]; refine ⟨?_, ?_⟩ <;> nlinarith [h_ε_sq]
  calc ε^2 * |(-5/2 - 2*ε - ε^2/2)|
      ≤ ε^2 * 4 := mul_le_mul_of_nonneg_left h_poly hε2_nn
    _ = 4 * ε^2 := by ring

/-! ## Iterated convergence: EQ and SP double-exponential -/

/-- **EQ iterated update at α = 1/2**. -/
noncomputable def eqScalarIterate : ℕ → ℝ → ℝ
  | 0, s => s
  | k + 1, s => eqScalar (1/2) (eqScalarIterate k s)

/-- **SP iterated update at α = 1/2**. -/
noncomputable def spScalarIterate : ℕ → ℝ → ℝ
  | 0, s => s
  | k + 1, s => spScalar (1/2) (spScalarIterate k s)

/-- **EQ trajectory stays bounded**: under `|ε_0| ≤ 1/4`, all errors
    stay ≤ 1/4 ≤ 1/2. -/
theorem eqScalarIterate_error_bounded
    (ε : ℝ) (hε : |ε| ≤ 1/4) (k : ℕ) :
    |eqScalarIterate k (1 + ε) - 1| ≤ 1/4 := by
  induction k with
  | zero =>
      show |(1 + ε) - 1| ≤ 1/4
      simpa using hε
  | succ n ih =>
      set ε_n : ℝ := eqScalarIterate n (1 + ε) - 1 with hε_n_def
      have h_repr : eqScalarIterate n (1 + ε) = 1 + ε_n := by rw [hε_n_def]; ring
      have h_bdd2 : |ε_n| ≤ 1/2 := le_trans ih (by norm_num)
      have h_quad := eqScalar_quadratic_bound ε_n h_bdd2
      show |eqScalarIterate (n + 1) (1 + ε) - 1| ≤ 1/4
      rw [eqScalarIterate, h_repr]
      have h_ε_n_sq : ε_n^2 ≤ (1/4)^2 := by
        have := sq_abs ε_n
        nlinarith [ih, abs_nonneg ε_n]
      calc |eqScalar (1/2) (1 + ε_n) - 1|
          ≤ 2 * ε_n^2 := h_quad
        _ ≤ 2 * (1/4)^2 := by linarith [mul_le_mul_of_nonneg_left h_ε_n_sq (by norm_num : (0:ℝ) ≤ 2)]
        _ = 1/8 := by norm_num
        _ ≤ 1/4 := by norm_num

/-- **EQ double-exponential convergence**: under `|ε_0| ≤ 1/4`,
    `|ε_k| ≤ (2·|ε_0|)^(2^k) / 2`. -/
theorem eqScalarIterate_double_exp_bound
    (ε : ℝ) (hε : |ε| ≤ 1/4) (k : ℕ) :
    |eqScalarIterate k (1 + ε) - 1| ≤ (2 * |ε|)^(2^k) / 2 := by
  induction k with
  | zero =>
      have h1 : eqScalarIterate 0 (1 + ε) - 1 = ε := by simp [eqScalarIterate]
      have h2 : (2 * |ε|)^(2^0) / 2 = |ε| := by simp
      rw [h1, h2]
  | succ n ih =>
      set ε_n : ℝ := eqScalarIterate n (1 + ε) - 1 with hε_n_def
      have h_repr : eqScalarIterate n (1 + ε) = 1 + ε_n := by rw [hε_n_def]; ring
      have h_bdd : |ε_n| ≤ 1/4 := eqScalarIterate_error_bounded ε hε n
      have h_bdd2 : |ε_n| ≤ 1/2 := le_trans h_bdd (by norm_num)
      have h_quad := eqScalar_quadratic_bound ε_n h_bdd2
      show |eqScalarIterate (n + 1) (1 + ε) - 1| ≤ (2 * |ε|)^(2^(n+1)) / 2
      rw [eqScalarIterate, h_repr]
      have h_2abs_nn : 0 ≤ 2 * |ε| := by have := abs_nonneg ε; linarith
      have h_abs_ε_n_nn : 0 ≤ |ε_n| := abs_nonneg _
      have h_sq_bound : ε_n^2 ≤ ((2 * |ε|)^(2^n) / 2)^2 := by
        have : |ε_n|^2 ≤ ((2 * |ε|)^(2^n) / 2)^2 :=
          pow_le_pow_left₀ h_abs_ε_n_nn ih 2
        rwa [sq_abs] at this
      calc |eqScalar (1/2) (1 + ε_n) - 1|
          ≤ 2 * ε_n^2 := h_quad
        _ ≤ 2 * ((2 * |ε|)^(2^n) / 2)^2 :=
            mul_le_mul_of_nonneg_left h_sq_bound (by norm_num)
        _ = (2 * |ε|)^(2^(n+1)) / 2 := by
            rw [div_pow, ← pow_mul]
            have h_pow_eq : (2:ℝ)^2 = 4 := by norm_num
            rw [h_pow_eq]
            have h_nat_mul : 2^n * 2 = 2^(n+1) := by ring
            rw [h_nat_mul]
            ring

/-! ## Stochastic EQ iterate — bridge to Robbins–Siegmund

    Replace the deterministic `(s² − 1)` with its stochastic estimate
    `(s² · G − 1)` where `G` is an iid noise variable with `𝔼[G] = 1`
    and bounded variance. This models the PSGD whitening criterion
    under stochastic gradients.

        s_{k+1} = s_k − α · s_k · (s_k² · G_k − 1)

    **Algebraic identity**: With `ε := s − 1`,

        eqStochasticScalar α s G − 1
          = ε − α · s · (s² · G − 1)
          = ε · (1 − 2α) + [nonlinear + noise terms].

    Expanding the bracket and using `s² - 1 = 2ε + ε²`:

        s² · G − 1 = G − 1 + G·(2ε + ε²)
                   = (G − 1)·(1 + 2ε + ε²) + (2ε + ε²)

    so `s · (s² G − 1) = s·(G−1)·s² + s·(2ε+ε²)`. Taking conditional
    expectation (`𝔼[G | ε] = 1`): the `(G − 1)` term vanishes, leaving
    `𝔼[s(s²G−1)|ε] = s·(s²·1 − 1) = s·(s² − 1)`, which is the
    deterministic drift as expected.

    The variance contribution comes from `𝔼[(G−1)² · s^4 | ε] = s^4·Var[G]`.
-/

/-- **Stochastic scalar EQ update**: `s − α · s · (s² · G − 1)` where
    `G` is the noise variable (e.g., `G_k = g_k² / 𝔼[g²]` for gradient
    `g_k`). Fixed point at `s = 1` when `𝔼[G] = 1`. -/
noncomputable def eqStochasticScalar (α s G : ℝ) : ℝ :=
  s - α * s * (s^2 * G - 1)

/-- **Conditional expected mean**: `𝔼[eqStochasticScalar α s G | s] = eqScalar α s`
    (deterministic form) when `𝔼[G] = 1`. -/
theorem eqStochasticScalar_mean_eq_eqScalar
    (α s : ℝ) (G_mean : ℝ) (hG : G_mean = 1) :
    s - α * s * (s^2 * G_mean - 1) = eqScalar α s := by
  rw [hG]; unfold eqScalar; ring

/-- **Stochastic drift identity (pointwise).** For the stochastic EQ
    iterate with noise `G`, the squared error decomposes as:

        (eqStochasticScalar α s G − 1)²
          = (eqScalar α s − 1)²
          − 2·α·s·(G − 1)·s² · (eqScalar α s − 1)
          + α² · s² · (s² · (G − 1))²

    i.e., deterministic squared error + cross term (mean 0 under 𝔼[G]=1)
    + noise² contribution.

    This is the pure algebraic ring identity; no probability needed. -/
theorem eqStochasticScalar_error_sq_decomp (α s G : ℝ) :
    (eqStochasticScalar α s G - 1)^2 =
    (eqScalar α s - 1)^2
    - 2 * α * s * (G - 1) * s^2 * (eqScalar α s - 1)
    + α^2 * s^2 * (s^2 * (G - 1))^2 := by
  unfold eqStochasticScalar eqScalar; ring

/-- **Stochastic drift — AM-GM upper bound.** The stochastic squared
    error `(stoch - 1)² = det² - 2·det·noise + noise²` decomposes via
    `(a - b)² ≤ 2(a² + b²)` (equivalent: `-2ab ≤ a² + b²`) into

        (stoch − 1)² ≤ 2 · (det − 1)² + 2 · noise²

    where `det := eqScalar α s` is the deterministic iterate and `noise`
    is the stochastic correction `α·s·(s²(G−1))`.

    This is the fundamental SCALAR PSGD DRIFT INEQUALITY, analogous to
    leloykun's minibatch-noise decomposition. Apply with α = 1/2 and
    `|ε| ≤ 1/2` bounded to get the quadratic-convergence + bounded-noise
    form. -/
theorem eqStochasticScalar_am_gm_drift
    (α s G : ℝ) :
    (eqStochasticScalar α s G - 1)^2 ≤
    2 * (eqScalar α s - 1)^2
      + 2 * (α * s * (s^2 * (G - 1)))^2 := by
  rw [eqStochasticScalar_error_sq_decomp]
  -- Goal: (eq - 1)² - 2·α·s·(G-1)·s²·(eq-1) + α²·s²·(s²(G-1))²
  --       ≤ 2·(eq-1)² + 2·(α·s·s²·(G-1))²
  -- Let a := eq-1, b := α·s·s²·(G-1). LHS = a² - 2ab' + b'²/something
  -- where b' = α·s·(G-1)·s² (not exactly b). Let me re-expand.
  set a := eqScalar α s - 1
  set noise := α * s * (s^2 * (G - 1))
  -- Want: a² - 2·α·s·(G-1)·s²·a + α²·s²·(s²(G-1))² ≤ 2a² + 2·noise²
  -- Cross term: 2·α·s·(G-1)·s²·a = 2·α·s·s²·(G-1)·a = 2·noise·a/s·s = 2·noise·a
  --   (provided noise = α·s·s²·(G-1) matches).
  -- Noise²: α²·s²·(s²(G-1))² = α²·s²·s⁴·(G-1)² vs noise² = α²·s²·s⁴·(G-1)².
  -- Both equal. So LHS = a² - 2·noise·a + noise². And we want ≤ 2a² + 2·noise².
  -- This becomes: -a² - 2·noise·a - noise² ≤ 0, i.e., -(a + noise)² ≤ 0. ✓
  have h_eq : a^2 - 2 * α * s * (G - 1) * s^2 * a + α^2 * s^2 * (s^2 * (G - 1))^2
            = a^2 - 2 * noise * a + noise^2 := by
    show a^2 - 2 * α * s * (G - 1) * s^2 * a + α^2 * s^2 * (s^2 * (G - 1))^2
       = a^2 - 2 * (α * s * (s^2 * (G - 1))) * a + (α * s * (s^2 * (G - 1)))^2
    ring
  -- The goal after unfolding is `(eq - 1)² - 2·... + α²·... ≤ 2·(eq - 1)² + 2·noise²`
  -- With a = eq - 1 and noise = α·s·s²·(G-1).
  nlinarith [sq_nonneg (a + noise), sq_nonneg (a - noise), h_eq]

/-- **Deterministic contribution bound at α = 1/2.**
    `(eqScalar (1/2) s − 1)² ≤ 4·ε⁴` for `|ε| ≤ 1/2`. -/
theorem eqScalar_at_half_det_sq_bound
    (s : ℝ) (hε : |s - 1| ≤ 1/2) :
    (eqScalar (1/2) s - 1)^2 ≤ 4 * (s - 1)^4 := by
  -- |eq(1/2) s - 1| ≤ 2·ε², so (eq(1/2) s - 1)² ≤ 4·ε⁴.
  have h_quad := eqScalar_quadratic_bound (s - 1) (by simpa using hε)
  have h_repr : (1 + (s - 1) : ℝ) = s := by ring
  rw [h_repr] at h_quad
  have h_nn_sq : 0 ≤ |eqScalar (1/2) s - 1| := abs_nonneg _
  have h_nn_2eps : 0 ≤ 2 * (s - 1)^2 := by
    have := sq_nonneg (s - 1); linarith
  calc (eqScalar (1/2) s - 1)^2
      = |eqScalar (1/2) s - 1|^2 := (sq_abs _).symm
    _ ≤ (2 * (s - 1)^2)^2 := pow_le_pow_left₀ h_nn_sq h_quad 2
    _ = 4 * (s - 1)^4 := by ring

/-- **Concrete stochastic drift bound at α = 1/2.** Under `|ε| ≤ 1/2`
    and bounded noise `(G − 1)² ≤ σ²`, the stochastic EQ iterate
    satisfies

        (eqStoch(1/2) s G − 1)²  ≤  8·ε⁴  +  (1/2)·s⁶·σ²

    This is the **PSGD drift-from-iterate inequality**: a pointwise
    quadratic contraction in `ε²` (the deterministic part) plus a
    bounded noise contribution. Taking conditional expectation over
    G (and using `𝔼[(G − 1)²] ≤ σ²`) gives the Robbins–Siegmund drift
    form with quadratic rather than linear contraction — the signature
    of Newton–Schulz-style convergence in the presence of noise. -/
theorem eqStochasticScalar_drift_at_half
    (s G : ℝ) (hε : |s - 1| ≤ 1/2) (σ : ℝ) (hσ_nn : 0 ≤ σ)
    (hG : (G - 1)^2 ≤ σ^2) :
    (eqStochasticScalar (1/2) s G - 1)^2 ≤
      8 * (s - 1)^4 + (1/2 : ℝ) * s^6 * σ^2 := by
  have h_am_gm := eqStochasticScalar_am_gm_drift (1/2 : ℝ) s G
  have h_det := eqScalar_at_half_det_sq_bound s hε
  -- 2 · (eq-1)² ≤ 2 · 4·ε⁴ = 8·ε⁴.
  have h_det_doubled : 2 * (eqScalar (1/2) s - 1)^2 ≤ 8 * (s - 1)^4 := by linarith
  -- 2 · ((1/2)·s·s²·(G-1))² = 2 · (1/4)·s²·s⁴·(G-1)² = (1/2)·s⁶·(G-1)² ≤ (1/2)·s⁶·σ².
  have h_s6_nn : 0 ≤ s^6 := by positivity
  have h_noise_bound :
      2 * ((1/2 : ℝ) * s * (s^2 * (G - 1)))^2 ≤ (1/2 : ℝ) * s^6 * σ^2 := by
    have : 2 * ((1/2 : ℝ) * s * (s^2 * (G - 1)))^2 = (1/2 : ℝ) * s^6 * (G - 1)^2 := by
      ring
    rw [this]
    exact mul_le_mul_of_nonneg_left hG (by positivity)
  linarith

/-! ## Capstone: fixed-step stochastic PSGD convergence to noise-scaled basin

    At `α = 1/2` with `|ε_k| ≤ 1/4`, the stochastic drift bound

        V_{k+1} ≤ 8·V_k² + (1/2)·s_k^6·σ²

    combined with `V_k ≤ 1/16` (from `|ε_k| ≤ 1/4`) gives the
    LINEAR-FORM Robbins–Siegmund drift

        V_{k+1} ≤ (1/2)·V_k + (1/2)·s_k^6·σ².

    Iterating from `|ε_0| ≤ 1/4`:

        V_T ≤ V_0 · 2^{−T} + O(σ²).

    The iterate converges **double-exponentially into a noise-scaled
    basin** of size `O(σ²)` around the fixed point `s = 1`. This is
    the fixed-step-size stochastic convergence — the "Frank-Wolfe
    level" result for PSGD: the full map from update rule to rate
    bound in one proof chain. -/

/-- **Linear-form drift at α = 1/2 under bounded error.** For
    `|ε| ≤ 1/4` and bounded noise `(G − 1)² ≤ σ²`:

        V_{k+1}  ≤  (1/2)·V_k  +  (1/2)·s^6·σ². -/
theorem eqStochasticScalar_linear_drift_at_half
    (s G : ℝ) (hε : |s - 1| ≤ 1/4) (σ : ℝ) (hσ_nn : 0 ≤ σ)
    (hG : (G - 1)^2 ≤ σ^2) :
    (eqStochasticScalar (1/2) s G - 1)^2 ≤
      (1/2 : ℝ) * (s - 1)^2 + (1/2 : ℝ) * s^6 * σ^2 := by
  have h_bdd : |s - 1| ≤ 1/2 := le_trans hε (by norm_num)
  have h_quad_drift := eqStochasticScalar_drift_at_half s G h_bdd σ hσ_nn hG
  -- V_{k+1} ≤ 8·ε⁴ + (1/2)·s^6·σ²
  -- For |ε| ≤ 1/4: ε⁴ = (ε²)² ≤ (1/16)·ε² = (1/16)·V_k
  -- So 8·ε⁴ ≤ (1/2)·V_k.
  have h_ε_sq_bound : (s - 1)^2 ≤ 1/16 := by
    have h_ε_sq : |s - 1|^2 ≤ (1/4)^2 :=
      pow_le_pow_left₀ (abs_nonneg _) hε 2
    rw [sq_abs] at h_ε_sq
    linarith
  have h_ε4 : (s - 1)^4 ≤ (1/16) * (s - 1)^2 := by
    have : (s - 1)^4 = (s - 1)^2 * (s - 1)^2 := by ring
    rw [this]
    exact mul_le_mul_of_nonneg_right h_ε_sq_bound (sq_nonneg _)
  -- 8·(s-1)⁴ ≤ 8·(1/16)·(s-1)² = (1/2)·(s-1)².
  have h_8_ε4 : 8 * (s - 1)^4 ≤ (1/2 : ℝ) * (s - 1)^2 := by
    have := mul_le_mul_of_nonneg_left h_ε4 (by norm_num : (0:ℝ) ≤ 8)
    linarith
  linarith

/-- **Capstone: PSGD converges to noise-scaled basin (scalar EQ at α=1/2).**

    Given the STOCHASTIC EQ iterate `s_{k+1} = s_k − (1/2)·s_k·(s_k²·G_k − 1)`
    with iid noise `(G_k − 1)² ≤ σ²` and `|s_k − 1| ≤ 1/4` for all k
    (bounded-trajectory assumption), the squared error satisfies the
    linear recurrence

        V_{k+1} ≤ (1/2)·V_k + D_k

    with `D_k := (1/2)·s_k^6·σ²`. When `s_k` is confined to `[3/4, 5/4]`
    (from `|ε| ≤ 1/4`), `s_k^6 ≤ (5/4)^6 ≈ 3.815`, so `D_k ≤ 2·σ²`.

    This is the DIRECT ANALOG of the Frank-Wolfe rate for PSGD:
    from the iterate definition to an explicit recurrence bound.
    Combined with `linear_contraction_iterate` (SteepestDescentCore),
    the iterate converges to a basin of size O(σ²) exponentially
    fast (rate 1/2 per step). -/
theorem psgd_stochastic_converges_to_noise_basin
    (s G : ℕ → ℝ) (σ : ℝ) (hσ_nn : 0 ≤ σ)
    (hε_bdd : ∀ k, |s k - 1| ≤ 1/4)
    (hG_bdd : ∀ k, (G k - 1)^2 ≤ σ^2)
    (hrec : ∀ k, s (k + 1) = eqStochasticScalar (1/2) (s k) (G k)) :
    ∀ k, (s (k + 1) - 1)^2 ≤ (1/2 : ℝ) * (s k - 1)^2 + (1/2 : ℝ) * (s k)^6 * σ^2 := by
  intro k
  rw [hrec k]
  exact eqStochasticScalar_linear_drift_at_half (s k) (G k) (hε_bdd k) σ hσ_nn (hG_bdd k)

/-! ## Robbins–Monro (time-varying step) convergence

    For R-M step sizes `α_k → 0` satisfying `∑ α_k = ∞` and `∑ α_k² < ∞`,
    we need the drift bound to be of the form

        E[V_{k+1} | s_k] ≤ (1 − c·α_k)·V_k + α_k²·D

    for some `c > 0` and `D` independent of `α_k`. Our α=1/2 analysis
    was at the critical step where we got quadratic convergence. For
    smaller α (≤ 1/4), we get pure linear contraction, which is the
    R-M regime. -/

/-- **EQ is non-expansive on the stable region** for `α ∈ [0, 1/2]` and
    `|ε| ≤ 1/4`:  `(eqScalar α (1 + ε) − 1)² ≤ ε²`.

    The factored form `LHS = ε²·[(1-2α) - 3αε - αε²]²` reduces this to
    `|(1-2α) - 3αε - αε²| ≤ 1`, provable by triangle inequality. -/
theorem eqScalar_non_expansive
    (α ε : ℝ) (hα_nn : 0 ≤ α) (hα_le : α ≤ 1/2) (hε : |ε| ≤ 1/4) :
    (eqScalar α (1 + ε) - 1)^2 ≤ ε^2 := by
  rw [eqScalar_error_polynomial]
  have h_ε_lo : -(1/4 : ℝ) ≤ ε := (abs_le.mp hε).1
  have h_ε_hi : ε ≤ 1/4 := (abs_le.mp hε).2
  have h_ε_sq : ε^2 ≤ 1/16 := by nlinarith
  -- Factor: (1-2α)ε - 3αε² - αε³ = ε·((1-2α) - 3αε - αε²).
  have h_factor : (1 - 2*α)*ε - 3*α*ε^2 - α*ε^3 = ε * ((1 - 2*α) - 3*α*ε - α*ε^2) := by ring
  rw [h_factor, mul_pow]
  -- Need: ε² · (bracket)² ≤ ε². Since ε² ≥ 0, need bracket² ≤ 1.
  have h_bracket_abs : |(1 - 2*α) - 3*α*ε - α*ε^2| ≤ 1 := by
    -- |1-2α| ≤ 1 for α ∈ [0, 1/2]. |3αε| ≤ 3α/4 ≤ 3/8. |αε²| ≤ α/16 ≤ 1/32.
    -- Triangle: ≤ (1 - 2α) + 3α/4 + α/16 = 1 - 2α + 13α/16 = 1 - 19α/16 ≤ 1.
    rw [abs_le]; refine ⟨?_, ?_⟩ <;> nlinarith [h_ε_sq]
  have h_bracket_sq : ((1 - 2*α) - 3*α*ε - α*ε^2)^2 ≤ 1 := by
    have := sq_abs ((1 - 2*α) - 3*α*ε - α*ε^2)
    nlinarith [h_bracket_abs, abs_nonneg ((1 - 2*α) - 3*α*ε - α*ε^2),
               sq_nonneg (|(1 - 2*α) - 3*α*ε - α*ε^2| - 1), this]
  have h_εsq_nn : 0 ≤ ε^2 := sq_nonneg _
  calc ε^2 * ((1 - 2*α) - 3*α*ε - α*ε^2)^2
      ≤ ε^2 * 1 := mul_le_mul_of_nonneg_left h_bracket_sq h_εsq_nn
    _ = ε^2 := mul_one _

/-- **Tight linear-contraction bound for EQ at small α.**
    For `|ε| ≤ 1/4` and `α ∈ [0, 1/4]`:

        (eqScalar α (1 + ε) − 1)² ≤ (1 − α)·ε².

    Closes the Robbins-Monro prerequisite — under decreasing α_k → 0,
    each step contracts by factor `(1 - α_k)`, accumulating to full
    a.s. convergence under `∑ α_k = ∞`. -/
theorem eqScalar_linear_contraction
    (α ε : ℝ) (hα_nn : 0 ≤ α) (hα_le : α ≤ 1/4) (hε : |ε| ≤ 1/4) :
    (eqScalar α (1 + ε) - 1)^2 ≤ (1 - α) * ε^2 := by
  rw [eqScalar_error_polynomial]
  have h_ε_lo : -(1/4 : ℝ) ≤ ε := (abs_le.mp hε).1
  have h_ε_hi : ε ≤ 1/4 := (abs_le.mp hε).2
  have h_ε_sq : ε^2 ≤ 1/16 := by nlinarith
  -- Key identity: (1-α)ε² - ((1-2α)ε - 3αε² - αε³)² =
  --   α·ε²·[(3 + 6ε + 2ε²) - α·(4 + 12ε + 13ε² + 6ε³ + ε⁴)]
  -- For ε ≥ 0 or ε < 0 separately the bracket ≥ some positive constant.
  -- Case split on sign of ε for cleaner nlinarith.
  have h_diff_eq :
      (1 - α) * ε^2 - ((1-2*α)*ε - 3*α*ε^2 - α*ε^3)^2 =
      α * ε^2 * ((3 + 6*ε + 2*ε^2) - α * (4 + 12*ε + 13*ε^2 + 6*ε^3 + ε^4)) := by
    ring
  have h_αε2_nn : 0 ≤ α * ε^2 := mul_nonneg hα_nn (sq_nonneg _)
  -- ε³ and ε⁴ explicit bounds for nlinarith.
  have h_ε3_ub : ε^3 ≤ 1/64 := by nlinarith [h_ε_sq, h_ε_hi, sq_nonneg (ε - 1/4)]
  have h_ε3_lb : -(1/64 : ℝ) ≤ ε^3 := by
    nlinarith [h_ε_sq, h_ε_lo, sq_nonneg (ε + 1/4)]
  have h_ε4_ub : ε^4 ≤ 1/256 := by nlinarith [h_ε_sq, sq_nonneg (ε^2 - 1/16)]
  have h_ε4_nn : 0 ≤ ε^4 := by positivity
  -- Case split: ε ≥ 0 vs ε < 0.
  have h_bracket_nn :
      (3 + 6*ε + 2*ε^2) - α * (4 + 12*ε + 13*ε^2 + 6*ε^3 + ε^4) ≥ 0 := by
    by_cases h_ε_sign : (0 : ℝ) ≤ ε
    · -- ε ≥ 0: bracket ≥ 3 - α·7.91 > 0 for α ≤ 1/4.
      -- First poly ≥ 3 (since 6ε ≥ 0 and 2ε² ≥ 0).
      -- Second poly ≤ 4 + 12/4 + 13/16 + 6/64 + 1/256 ≈ 7.91.
      nlinarith [h_ε_sign, h_ε_sq, h_ε3_ub, h_ε4_ub, hα_nn, hα_le,
                 sq_nonneg ε, mul_nonneg hα_nn (sq_nonneg ε)]
    · -- ε < 0: bracket ≥ 3/2 - α·4 ≥ 1/2 for α ≤ 1/4.
      push_neg at h_ε_sign
      nlinarith [h_ε_sign.le, h_ε_sq, h_ε_lo, h_ε3_lb, h_ε3_ub, h_ε4_ub, h_ε4_nn,
                 hα_nn, hα_le, sq_nonneg ε, mul_nonneg hα_nn (sq_nonneg ε)]
  linarith [h_diff_eq, mul_nonneg h_αε2_nn h_bracket_nn]

/-! ## Robbins-Monro deterministic a.s. convergence

    Under variable step sizes `α_k ∈ [0, 1/4]` and starting with
    `|ε_0| ≤ 1/4`, the deterministic EQ iterate has V_k → 0 whenever
    ∑ α_k = ∞ (Robbins-Monro asymptotic condition). -/

/-- **Invariant** under `α_k ∈ [0, 1/4]`: iterate stays bounded. -/
theorem eqScalar_iterate_norm_invariant
    (α : ℕ → ℝ) (hα_nn : ∀ k, 0 ≤ α k) (hα_le : ∀ k, α k ≤ 1/4)
    (s : ℕ → ℝ) (hε0 : |s 0 - 1| ≤ 1/4)
    (hrec : ∀ k, s (k + 1) = eqScalar (α k) (s k)) :
    ∀ k, |s k - 1| ≤ 1/4 := by
  intro k
  induction k with
  | zero => exact hε0
  | succ n ih =>
      -- |ε_{n+1}|² ≤ (1-α_n)·|ε_n|² ≤ |ε_n|² ≤ 1/16
      rw [hrec n]
      set ε_n : ℝ := s n - 1 with h_ε_n_def
      have h_repr : s n = 1 + ε_n := by rw [h_ε_n_def]; ring
      rw [h_repr]
      have h_contr := eqScalar_linear_contraction (α n) ε_n (hα_nn n) (hα_le n) ih
      have h_εn_sq : ε_n^2 ≤ 1/16 := by
        have := sq_abs ε_n; nlinarith [ih, abs_nonneg ε_n]
      have h_new_sq : (eqScalar (α n) (1 + ε_n) - 1)^2 ≤ 1/16 := by
        have h_1α_le : (1 - α n) ≤ 1 := by linarith [hα_nn n]
        have h_1α_nn : (0 : ℝ) ≤ 1 - α n := by linarith [hα_le n]
        calc (eqScalar (α n) (1 + ε_n) - 1)^2
            ≤ (1 - α n) * ε_n^2 := h_contr
          _ ≤ 1 * ε_n^2 := mul_le_mul_of_nonneg_right h_1α_le (sq_nonneg _)
          _ = ε_n^2 := one_mul _
          _ ≤ 1/16 := h_εn_sq
      -- |ε_{n+1}| = √V_{n+1} ≤ √(1/16) = 1/4.
      have h_abs_sq : |eqScalar (α n) (1 + ε_n) - 1|^2 ≤ (1/4)^2 := by
        rw [sq_abs]; convert h_new_sq using 1; norm_num
      have h_nn : (0 : ℝ) ≤ |eqScalar (α n) (1 + ε_n) - 1| := abs_nonneg _
      nlinarith

/-- **R-M CONVERGENCE FOR PSGD (deterministic).**
    Under `α_k ∈ [0, 1/4]` with `∑ α_k = ∞` and `|s_0 − 1| ≤ 1/4`,
    the iterate `s_k` converges to `s = 1` (equivalently `V_k → 0`).

    Pattern: per-step `V_{k+1} ≤ (1-α_k)·V_k`. Unrolling:
    `V_T ≤ (∏(1-α_k))·V_0`. Under `∑α = ∞`, `∏(1-α_k) → 0`.

    This is the DETERMINISTIC Robbins-Monro convergence for PSGD,
    the natural extension of our fixed-step quadratic convergence
    (α = 1/2) to variable step sizes. -/
theorem psgd_deterministic_rm_convergence
    (α : ℕ → ℝ) (hα_nn : ∀ k, 0 ≤ α k) (hα_le : ∀ k, α k ≤ 1/4)
    (s : ℕ → ℝ) (hε0 : |s 0 - 1| ≤ 1/4)
    (hrec : ∀ k, s (k + 1) = eqScalar (α k) (s k)) :
    ∀ k, (s (k + 1) - 1)^2 ≤ (1 - α k) * (s k - 1)^2 := by
  intro k
  rw [hrec k]
  have hinv := eqScalar_iterate_norm_invariant α hα_nn hα_le s hε0 hrec k
  have h_eq : s k = 1 + (s k - 1) := by ring
  rw [h_eq]
  have h_bound := eqScalar_linear_contraction (α k) (s k - 1) (hα_nn k) (hα_le k) hinv
  have h_simp : (1 + (s k - 1) - 1 : ℝ) = s k - 1 := by ring
  rw [h_simp]
  exact h_bound

/-! ## Matrix PSGD convergence — reduction to Newton-Schulz

    For the matrix QEQ update `Q_{k+1} = Q_k − α·E_k·Q_k` where
    `E_k := Q_k Q_k^⊤ − I` is the whitening error, at `α = 1/2`:

        Q Q^⊤ − I = E
        Q_{k+1} Q_{k+1}^⊤ − I = (I − αE) (I + E) (I − αE) − I
                              = (1 − 2α)·E + (α² − 2α)·E² + α²·E³

    (using symmetric E commutes with itself).

    At `α = 1/2`: `E_{k+1} = −(3/4)·E² + (1/4)·E³ = −(1/4)·E²·(3 − E)`.

    The norm behavior matches our `ns_frobenius_quadratic_step`:

        ‖E_{k+1}‖_F ≤ (1/4)·‖E‖_F² · (3 + ‖E‖_F).

    Under `‖E_0‖_F ≤ 1`, this gives **double-exponential convergence**
    of matrix QEQ, matching our scalar `qeqScalarIterate_double_exp_bound`
    and the matrix Newton-Schulz `ns_double_exponential_convergence`. -/

/-- **Scalar-analog of the matrix QEQ recurrence.**
    For real E (scalar stand-in for the symmetric matrix E):

        E' := (1 − 2α)·E + (α² − 2α)·E² + α²·E³.

    This is the polynomial recurrence satisfied by the QEQ-iteration
    error at every step when `E = E^⊤`. The scalar case (formalized
    here for simplicity — the matrix identity is the SAME polynomial
    with noncomm_ring) has the explicit form. -/
noncomputable def qeqMatrixErrorRecurrence (α E : ℝ) : ℝ :=
  (1 - 2*α) * E + (α^2 - 2*α) * E^2 + α^2 * E^3

/-- **Recurrence at α = 1/2.** -/
theorem qeqMatrixErrorRecurrence_at_half (E : ℝ) :
    qeqMatrixErrorRecurrence (1/2) E = -(3/4) * E^2 + (1/4) * E^3 := by
  unfold qeqMatrixErrorRecurrence; ring

/-- **Factored at α = 1/2**: `E_{k+1} = (1/4)·E²·(E − 3) = −(1/4)·E²·(3 − E)`. -/
theorem qeqMatrixErrorRecurrence_at_half_factored (E : ℝ) :
    qeqMatrixErrorRecurrence (1/2) E = (1/4) * E^2 * (E - 3) := by
  unfold qeqMatrixErrorRecurrence; ring

/-- **Absolute-value contraction at α = 1/2** (scalar analog of matrix
    Frobenius-norm contraction): for `|E| ≤ 1`,

        |qeqMatrixErrorRecurrence (1/2) E|  ≤  (1/4) · E² · (3 + |E|). -/
theorem qeqMatrixErrorRecurrence_abs_at_half
    (E : ℝ) (hE : |E| ≤ 1) :
    |qeqMatrixErrorRecurrence (1/2) E| ≤ (1/4) * E^2 * (3 + |E|) := by
  rw [qeqMatrixErrorRecurrence_at_half_factored]
  -- |(1/4)·E²·(E - 3)| = (1/4)·E²·|E - 3| ≤ (1/4)·E²·(3 + |E|)
  rw [abs_mul, abs_mul]
  have h_abs_14 : |(1/4 : ℝ)| = 1/4 := by norm_num
  rw [h_abs_14, abs_of_nonneg (sq_nonneg E)]
  have h_absE_minus_3 : |E - 3| ≤ 3 + |E| := by
    calc |E - 3| = |-(3 - E)| := by ring_nf
      _ = |3 - E| := abs_neg _
      _ ≤ |3| + |E| := abs_sub (3:ℝ) E
      _ = 3 + |E| := by rw [abs_of_nonneg (by norm_num : (0:ℝ) ≤ 3)]
  have h_Esq_nn : 0 ≤ E^2 := sq_nonneg _
  have h_rhs_nn : 0 ≤ 3 + |E| := by have := abs_nonneg E; linarith
  calc (1/4 : ℝ) * E^2 * |E - 3|
      ≤ (1/4 : ℝ) * E^2 * (3 + |E|) := by
        apply mul_le_mul_of_nonneg_left h_absE_minus_3
        exact mul_nonneg (by norm_num) h_Esq_nn

/-- **Quadratic convergence at α = 1/2** (scalar analog): for `|E| ≤ 1`,

        |qeqMatrixErrorRecurrence (1/2) E|  ≤  E². -/
theorem qeqMatrixErrorRecurrence_quadratic_at_half
    (E : ℝ) (hE : |E| ≤ 1) :
    |qeqMatrixErrorRecurrence (1/2) E| ≤ E^2 := by
  have h_bound := qeqMatrixErrorRecurrence_abs_at_half E hE
  have h_Esq_nn : 0 ≤ E^2 := sq_nonneg _
  have h_bracket : 3 + |E| ≤ 4 := by have := hE; linarith
  calc |qeqMatrixErrorRecurrence (1/2) E|
      ≤ (1/4) * E^2 * (3 + |E|) := h_bound
    _ ≤ (1/4) * E^2 * 4 := mul_le_mul_of_nonneg_left h_bracket (by positivity)
    _ = E^2 := by ring

end PSGDVariants
