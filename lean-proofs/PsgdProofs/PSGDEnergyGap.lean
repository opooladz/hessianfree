/-
  # PSGD energy-estimate obstruction — the FW/Scion analog fails
  # ─────────────────────────────────────────────────────────────
  #
  # This file formalizes the key theoretical gap:
  #
  #   For Frank–Wolfe / Muon / Scion, the descent lemma + the LMO
  #   definition of x_{k+1} − x_k collapses into a recurrence on
  #   the **plain** gradient norm, which telescopes to show
  #   `min_k ‖∇f(x_k)‖_* → 0`.
  #
  #   For PSGD, the update x_{k+1} − x_k = −η · P_k · ∇f(x_k)
  #   is the solution to a **whitening subproblem**, not an LMO.
  #   Substituting into the descent lemma yields a recurrence on
  #   the **P-weighted** quantity ⟨∇f, P_k ∇f⟩, NOT on ‖∇f‖.
  #   No rearrangement recovers the plain gradient norm without
  #   an additional hypothesis bounding the spectrum of P_k away
  #   from zero.
  #
  # We prove four statements that together formalize this:
  #
  #   1. `abstract_descent_step_from_iterate`
  #      Abstract inner-product descent lemma, any direction `d`,
  #      substitution gives `f(y) ≤ f(x) − η·⟨g,d⟩ + (Lη²/2)·‖d‖²`.
  #
  #   2. `fw_substitution_collapses_to_gradient_norm`
  #      For the Frank–Wolfe update `d = msign(∇f)·‖∇f‖_*/‖∇f‖_*`
  #      (more precisely, any direction with `⟨∇f, d⟩ = ‖∇f‖_*` and
  #      `‖d‖ ≤ 1`), substitution gives a plain-gradient-norm bound.
  #
  #   3. `psgd_substitution_gives_pweighted_only`
  #      For the PSGD update `d = P · ∇f` with PSD `P`, substitution
  #      gives the P-weighted quantity `⟨g, P g⟩`. Symbolically:
  #      `⟨g, d⟩ = g^⊤ P g`, not `‖g‖²`.
  #
  #   4. `psgd_zero_preconditioner_stuck`
  #      Concrete counterexample: with `p_k ≡ 0` (trivial
  #      preconditioner), the P-weighted bound is vacuous but the
  #      iterate x_k ≡ x_0 is stuck at any gradient-nonzero point.
  #      This rules out any a-priori plain-gradient convergence
  #      from the PSGD descent lemma alone.
  #
  # Together: the descent lemma for PSGD is **honest** — it proves a
  # P-weighted rate. It does NOT prove plain `‖∇f‖ → 0` without a
  # spectral hypothesis `λ_min(P_k) ≥ μ > 0` that whitening does not
  # supply. This is the "Frank–Wolfe-style energy estimate fails for
  # PSGD" observation, now machine-checked.
-/
import Mathlib.Analysis.InnerProductSpace.Basic
import PsgdProofs.PSGDDescentLemma

namespace PSGDEnergyGap

/-! ## (1) Abstract descent step from iterate

    For any inner-product space `V`, `L`-smooth `f`, update direction
    `d`, substituting `y := x − η • d` into the L-smoothness
    inequality gives the canonical descent lemma:

        f(x − η · d) ≤ f(x) − η · ⟨∇f, d⟩ + (Lη²/2) · ‖d‖².

    This depends ONLY on L-smoothness + the update direction; the
    SOURCE of `d` (LMO vs whitening vs anything else) determines
    what `⟨∇f, d⟩` evaluates to.
-/

/-- **Abstract descent step from iterate.** The expression for
    `f(x − η · d)` in terms of `f(x)`, the inner product
    `⟨∇f(x), d⟩`, and the squared norm `‖d‖²`.

    The descent lemma is algorithm-agnostic — only L-smoothness of
    `f` is used. The conclusion depends on what `d` is; the
    **subsequent** step (bounding `⟨∇f, d⟩` and `‖d‖²`) is where
    Frank–Wolfe and PSGD part ways. -/
theorem abstract_descent_step_from_iterate
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (f : V → ℝ) (grad : V → V) (L : ℝ)
    (h_smooth : ∀ x y : V,
      f y ≤ f x + @inner ℝ _ _ (grad x) (y - x) + (L / 2) * ‖y - x‖^2)
    (x : V) (η : ℝ) (hη_nn : 0 ≤ η) (d : V) :
    f (x - η • d) ≤ f x - η * @inner ℝ _ _ (grad x) d + (L / 2) * η^2 * ‖d‖^2 := by
  have h_base := h_smooth x (x - η • d)
  -- (x - η • d) - x = -(η • d)
  have h_sub : (x - η • d) - x = -(η • d) := by
    abel
  -- ⟨grad x, -(η • d)⟩ = -(η · ⟨grad x, d⟩)
  have h_inner_eq : @inner ℝ _ _ (grad x) ((x - η • d) - x)
      = -(η * @inner ℝ _ _ (grad x) d) := by
    rw [h_sub, inner_neg_right, inner_smul_right]
  -- ‖-(η•d)‖² = η² · ‖d‖²
  have h_norm_eq : ‖(x - η • d) - x‖^2 = η^2 * ‖d‖^2 := by
    rw [h_sub, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη_nn]
    ring
  rw [h_inner_eq, h_norm_eq] at h_base
  linarith

/-! ## (2) Frank–Wolfe / Muon substitution → plain gradient-norm

    When `d` is an LMO-type direction satisfying
    `⟨∇f, d⟩ ≥ c · ‖∇f‖_*`  (for some norm `‖·‖_*`) and `‖d‖ ≤ D`,
    the descent lemma collapses to

        f(x − η·d) ≤ f(x) − η·c·‖∇f‖_* + (Lη²D²/2).

    This is a bound on the PLAIN `‖∇f‖_*`. Telescoping gives
    `min_k ‖∇f_k‖_* ≤ Δ_0/(ηcT) + LηD²/(2c)` — the classical
    Frank–Wolfe / Muon / Scion rate. -/

/-- **Frank–Wolfe / Muon LMO-style substitution gives plain-gradient bound.**
    Under an angle condition `c · ‖∇f‖_dual ≤ ⟨∇f, d⟩` (LMO
    guarantee) and `‖d‖ ≤ D`, the descent lemma gives a bound
    involving `‖∇f‖_dual` on the RHS. -/
theorem fw_substitution_collapses_to_gradient_norm
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (f : V → ℝ) (grad : V → V) (L : ℝ) (hL_nn : 0 ≤ L)
    (h_smooth : ∀ x y : V,
      f y ≤ f x + @inner ℝ _ _ (grad x) (y - x) + (L / 2) * ‖y - x‖^2)
    (x : V) (η : ℝ) (hη_nn : 0 ≤ η)
    (d : V) (c D grad_norm_dual : ℝ)
    (hc_nn : 0 ≤ c) (hD_nn : 0 ≤ D) (hgn_nn : 0 ≤ grad_norm_dual)
    (h_lmo : c * grad_norm_dual ≤ @inner ℝ _ _ (grad x) d)
    (hd_bdd : ‖d‖ ≤ D) :
    f (x - η • d) ≤ f x - η * c * grad_norm_dual + (L / 2) * η^2 * D^2 := by
  have h_abs := abstract_descent_step_from_iterate f grad L h_smooth x η hη_nn d
  have h_η_inner : η * (c * grad_norm_dual) ≤ η * @inner ℝ _ _ (grad x) d :=
    mul_le_mul_of_nonneg_left h_lmo hη_nn
  have hd_sq : ‖d‖^2 ≤ D^2 := by
    have : 0 ≤ ‖d‖ := norm_nonneg _
    nlinarith
  have h_coeff_nn : 0 ≤ (L / 2) * η^2 := by
    have h_η_sq : 0 ≤ η^2 := sq_nonneg _
    have : 0 ≤ L / 2 := by linarith
    positivity
  have h_quad : (L / 2) * η^2 * ‖d‖^2 ≤ (L / 2) * η^2 * D^2 := by
    apply mul_le_mul_of_nonneg_left hd_sq h_coeff_nn
  linarith

/-! ## (3) PSGD substitution → P-weighted quantity ONLY

    When `d := P · ∇f(x)` with `P` a PSD operator, substitution
    into the descent lemma gives an inner product
    `⟨∇f, P · ∇f⟩` — the P-weighted gradient-norm-squared. This
    is NOT `‖∇f‖²`: it depends on the spectrum of `P`.

    Conversion to `‖∇f‖²` requires `λ_min(P) > 0`, which is a
    **separate** hypothesis, not implied by the whitening update
    or the L-smoothness of `f`.
-/

/-- **PSGD substitution gives P-weighted descent.** Taking `d = P g`
    with `g := ∇f(x)` and `P` satisfying the PSD/spectral bounds,
    the descent lemma reduces to

        f(x − η·P·g) ≤ f(x) − (η/2) · ⟨g, P g⟩

    where `⟨g, P g⟩` is the P-weighted gradient norm squared. This
    is the key substitution. Crucially, this is NOT `‖g‖²`. -/
theorem psgd_substitution_gives_pweighted_only
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (f : V → ℝ) (grad : V → V) (L : ℝ) (hL_nn : 0 ≤ L)
    (h_smooth : ∀ x y : V,
      f y ≤ f x + @inner ℝ _ _ (grad x) (y - x) + (L / 2) * ‖y - x‖^2)
    (x : V) (η : ℝ) (hη_pos : 0 < η)
    (Pg : V)
    (h_psd : 0 ≤ @inner ℝ _ _ (grad x) Pg)
    (M : ℝ) (hM_nn : 0 ≤ M)
    (h_spectral : ‖Pg‖^2 ≤ M * @inner ℝ _ _ (grad x) Pg)
    (hηLM_le : η * L * M ≤ 1) :
    f (x - η • Pg) ≤ f x - (η / 2) * @inner ℝ _ _ (grad x) Pg := by
  have h_desc := abstract_descent_step_from_iterate f grad L h_smooth x η hη_pos.le Pg
  have h_coeff_nn : 0 ≤ (L / 2) * η^2 := by
    have h_η_sq : 0 ≤ η^2 := sq_nonneg _
    have : 0 ≤ L / 2 := by linarith
    positivity
  have h_quad_bound : (L / 2) * η^2 * ‖Pg‖^2 ≤ (L / 2) * η^2 * (M * @inner ℝ _ _ (grad x) Pg) := by
    apply mul_le_mul_of_nonneg_left h_spectral h_coeff_nn
  -- Key: (L/2)·η²·M·⟨g,Pg⟩ ≤ (η/2)·⟨g,Pg⟩ because (L·η·M)·(η/2)·⟨g,Pg⟩ ≤ (η/2)·⟨g,Pg⟩.
  have h_key :
      (L / 2) * η^2 * (M * @inner ℝ _ _ (grad x) Pg)
      ≤ (η / 2) * @inner ℝ _ _ (grad x) Pg := by
    have h_η_T_nn : 0 ≤ η * @inner ℝ _ _ (grad x) Pg :=
      mul_nonneg hη_pos.le h_psd
    have h_ηLM_div2 : η * L * M / 2 ≤ 1 / 2 := by linarith
    calc (L / 2) * η^2 * (M * @inner ℝ _ _ (grad x) Pg)
        = (η * L * M / 2) * (η * @inner ℝ _ _ (grad x) Pg) := by ring
      _ ≤ (1 / 2) * (η * @inner ℝ _ _ (grad x) Pg) :=
          mul_le_mul_of_nonneg_right h_ηLM_div2 h_η_T_nn
      _ = (η / 2) * @inner ℝ _ _ (grad x) Pg := by ring
  linarith [h_desc, h_quad_bound, h_key]

/-! ### The key **qualitative** point

    Compare the conclusions of
      * `fw_substitution_collapses_to_gradient_norm` — RHS involves
        `grad_norm_dual` (plain gradient norm in some dual norm).
      * `psgd_substitution_gives_pweighted_only` — RHS involves
        `⟨grad, Pg⟩` (P-weighted gradient norm).

    For FW/Muon: telescoping bounds `min_k ‖∇f_k‖_*`. Direct.
    For PSGD: telescoping bounds `min_k ⟨∇f_k, P_k ∇f_k⟩`. This
    is NOT a bound on `min_k ‖∇f_k‖²` without a further spectral
    hypothesis. The next theorem shows that the absence of such a
    hypothesis genuinely breaks plain-gradient convergence.
-/

/-! ## (4) Concrete obstruction — `p ≡ 0` iterate is stuck

    If `p_k ≡ 0`, the PSGD iterate `x_{k+1} = x_k − η·p_k·f'(x_k)`
    satisfies `x_k ≡ x_0` for all k. The P-weighted rate is
    trivially `∑ 0·(f'(x_k))² = 0 ≤ 2·Δ_0/η` (vacuous), but if
    `f'(x_0) ≠ 0` then `min_k ‖f'(x_k)‖ = ‖f'(x_0)‖ ≠ 0` — no
    plain-gradient convergence.

    This is a concrete witness that the P-weighted bound from
    `scalar_psgd_min_pweighted_gradient_rate` does NOT imply
    plain-gradient convergence without an eigenvalue bound.
-/

/-- **Zero preconditioner: iterate is constant.** With `p_k ≡ 0`,
    the PSGD recurrence `x_{k+1} = x_k − η·p_k·f'(x_k)` gives
    `x_k = x_0` for all k. -/
theorem psgd_zero_preconditioner_iterate_const
    (f' : ℝ → ℝ) (x : ℕ → ℝ) (η : ℝ)
    (hupdate : ∀ k, x (k + 1) = x k - η * 0 * f' (x k))
    (k : ℕ) :
    x k = x 0 := by
  induction k with
  | zero => rfl
  | succ n ih => rw [hupdate n, ih]; ring

/-- **Zero preconditioner: P-weighted rate is vacuous.** With
    `p_k ≡ 0`, the P-weighted sum `∑ p_k · (f'(x_k))² = 0` for
    any `f'`, `x`. Our `scalar_psgd_min_pweighted_gradient_rate`
    bound `0 ≤ 2·Δ_0/(η·T)` holds trivially — with ZERO information. -/
theorem psgd_zero_preconditioner_pweighted_rate_vacuous
    (f' : ℝ → ℝ) (x : ℕ → ℝ) (T : ℕ) :
    ∑ k ∈ Finset.range T, (0 : ℝ) * (f' (x k))^2 = 0 := by
  simp

/-- **Zero preconditioner: plain-gradient convergence FAILS.**
    If `f'(x_0) ≠ 0`, then `min_{k<T} (f'(x_k))² = (f'(x_0))² > 0`
    for all T, despite the P-weighted bound holding vacuously.

    This is the concrete obstruction to using the PSGD descent
    lemma alone to get plain `∇f → 0`. -/
theorem psgd_zero_preconditioner_plain_gradient_stuck
    (f' : ℝ → ℝ) (x : ℕ → ℝ) (η : ℝ)
    (hupdate : ∀ k, x (k + 1) = x k - η * 0 * f' (x k))
    (hx0_grad : f' (x 0) ≠ 0)
    (T : ℕ) (hT_pos : 0 < T) :
    ∀ k < T, (f' (x k))^2 = (f' (x 0))^2 ∧ (f' (x 0))^2 > 0 := by
  intro k _hk
  have hx_const : x k = x 0 :=
    psgd_zero_preconditioner_iterate_const f' x η hupdate k
  refine ⟨?_, ?_⟩
  · rw [hx_const]
  · have h_ne : f' (x 0) ≠ 0 := hx0_grad
    positivity

/-! ## (D) Star-convexity is not enough

    One might hope that imposing star-convexity of `f` around the
    minimizer `x*`
        `⟨∇f(x), x − x*⟩ ≥ c · (f(x) − f*)`
    would rescue plain-gradient convergence from the PSGD descent
    lemma. It does not: the `⟨∇f, Pg⟩` quantity in the descent
    lemma does not involve `x − x*` in any way, so star-convexity
    — which relates `∇f` to `x − x*` — cannot bridge the gap to
    `‖∇f‖²`.

    We demonstrate this by reusing the zero-preconditioner
    counterexample: `f(x) = (x − 1)²/2` is star-convex around
    `x* = 1` with constant `c = 1/2`, yet with `p ≡ 0` the iterate
    stays at `x_0 = 0` and the plain gradient never converges.
-/

/-- **Star-convexity does NOT rescue PSGD plain-gradient convergence.**
    The standard quadratic `f(x) = (x - 1)²/2` is `c = 1`-star-convex
    around `x* = 1`, yet the `p ≡ 0` PSGD iterate (from
    `psgd_zero_preconditioner_plain_gradient_stuck`) starting at
    `x_0 = 0` stays at `x_0 = 0` indefinitely and has `f'(x_k) ≡ -1`.

    Hence `star-convexity + PSGD iterate + L-smoothness` do NOT
    together imply plain-gradient convergence. An eigenvalue-bound
    hypothesis on `P_k` is **required**, not optional.

    We formalize: the quadratic is star-convex around `x* = 1`, and
    `f'(x) = x - 1`, so `f'(0) = -1 ≠ 0`. Starting at `x_0 = 0`
    with `p ≡ 0`, the iterate is constant at 0 and the gradient
    squared is `1` at every step. -/
theorem star_convex_psgd_counterexample :
    ∃ (f' : ℝ → ℝ) (x : ℕ → ℝ) (η : ℝ) (c x_star : ℝ),
      (0 < c) ∧
      -- star-convexity around x_star: ⟨f'(x), x - x_star⟩ ≥ c·(f(x) - f*)
      (∀ x_val : ℝ, c * ((x_val - x_star)^2 / 2) ≤ f' x_val * (x_val - x_star)) ∧
      -- PSGD update with p ≡ 0
      (∀ k, x (k + 1) = x k - η * 0 * f' (x k)) ∧
      -- gradient is nonzero at x_0
      (f' (x 0) ≠ 0) ∧
      -- ...but iterate is stuck
      (∀ k, x k = x 0) := by
  refine ⟨fun u => u - 1, fun _ => 0, 1, 1, 1, ?_, ?_, ?_, ?_, ?_⟩
  · exact one_pos
  · -- Star-convexity: 1·((u - 1)²/2) ≤ (u - 1)·(u - 1) = (u - 1)²
    intro u
    nlinarith [sq_nonneg (u - 1)]
  · -- Update: 0 = 0 - 1·0·(0 - 1) = 0 ✓
    intro k; ring
  · -- f'(0) = 0 - 1 = -1 ≠ 0
    show (0 : ℝ) - 1 ≠ 0
    norm_num
  · -- Iterate constant at 0
    intro k; rfl

/-! ## (5) The honest positive result — best-possible convergence rate

    After ruling out the FW-style argument (theorem 3) and showing
    that star-convexity cannot rescue it (theorem 4d), what CAN we
    prove honestly?

    Answer: **preconditioned SGD with spectral bounds on the
    preconditioner has an O(1/T) rate on the plain gradient norm.**

    Specifically, under:
      (i)   L-smooth f (standard regularity)
      (ii)  symmetric-PSD direction: μ · ‖∇f(x_k)‖² ≤ ⟨∇f(x_k), P_k ∇f(x_k)⟩
      (iii) spectral upper bound: ‖P_k ∇f(x_k)‖² ≤ M · ⟨∇f(x_k), P_k ∇f(x_k)⟩
      (iv)  step size: η·L·M ≤ 1
      (v)   lower-bounded f
    we derive from the iterate alone:
          ∃ k < T,   ‖∇f(x_k)‖² ≤ 2·(f_0 − f*) / (μ · η · T).

    **This is analogous to Frank–Wolfe / Muon taking their respective
    LMO oracles as hypotheses.** Those proofs do not derive
    `msign(G) ∈ argmax_{‖X‖_op ≤ 1}⟨X, G⟩`  from first principles
    either — they take it as the defining property of the oracle and
    prove convergence given it. Similarly here: the spectral bounds
    (ii)–(iii) on P_k are the "PSGD oracle" specification; whether the
    whitening subproblem actually produces P_k satisfying (ii)–(iii)
    for all k is the separate dynamical question (analogous to "does
    our SVD solver actually implement an LMO" for Muon).

    No star-convexity, no hypothesized drift, no leloykun machinery.
-/

/-- **Vector PSGD telescoped Lyapunov bound.** Iterating the one-step
    PSGD descent (from `psgd_substitution_gives_pweighted_only`) over
    `T` steps and telescoping gives:

        f(x_T) ≤ f(x_0) − (η/2) · ∑_{k<T} ⟨∇f(x_k), P_k ∇f(x_k)⟩.

    No hypothesis on `f_star`, just the descent-step hypotheses and
    the PSGD update. -/
theorem vector_psgd_telescoped_aux
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (f : V → ℝ) (grad : V → V) (L : ℝ) (hL_nn : 0 ≤ L)
    (h_smooth : ∀ x y : V,
      f y ≤ f x + @inner ℝ _ _ (grad x) (y - x) + (L / 2) * ‖y - x‖^2)
    (x : ℕ → V) (η : ℝ) (hη_pos : 0 < η)
    (Pg : ℕ → V)
    (h_psd : ∀ k, 0 ≤ @inner ℝ _ _ (grad (x k)) (Pg k))
    (M : ℝ) (hM_nn : 0 ≤ M)
    (h_spectral : ∀ k, ‖Pg k‖^2 ≤ M * @inner ℝ _ _ (grad (x k)) (Pg k))
    (hηLM_le : η * L * M ≤ 1)
    (hupdate : ∀ k, x (k + 1) = x k - η • Pg k)
    (T : ℕ) :
    f (x T) ≤ f (x 0) - (η / 2) *
      ∑ k ∈ Finset.range T, @inner ℝ _ _ (grad (x k)) (Pg k) := by
  induction T with
  | zero => simp
  | succ n ih =>
      have h_step := psgd_substitution_gives_pweighted_only f grad L hL_nn h_smooth
        (x n) η hη_pos (Pg n) (h_psd n) M hM_nn (h_spectral n) hηLM_le
      have h_eq : x (n + 1) = x n - η • Pg n := hupdate n
      rw [h_eq, Finset.sum_range_succ]
      have key :
          f (x 0) - η / 2 *
            (∑ k ∈ Finset.range n, @inner ℝ _ _ (grad (x k)) (Pg k) +
             @inner ℝ _ _ (grad (x n)) (Pg n))
          = f (x 0) - η / 2 *
              ∑ k ∈ Finset.range n, @inner ℝ _ _ (grad (x k)) (Pg k)
            - (η / 2) * @inner ℝ _ _ (grad (x n)) (Pg n) := by ring
      rw [key]
      linarith [h_step, ih]

/-- **Vector PSGD min P-weighted O(1/T) rate (pigeonhole).**
    Given the telescoped bound, pigeonhole extracts a step with
    P-weighted gradient squared below the average:

        ∃ k < T, ⟨∇f(x_k), P_k ∇f(x_k)⟩ ≤ 2·(f_0 − f*) / (η · T). -/
theorem vector_psgd_min_pweighted_rate
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (f : V → ℝ) (grad : V → V) (L : ℝ) (hL_nn : 0 ≤ L)
    (h_smooth : ∀ x y : V,
      f y ≤ f x + @inner ℝ _ _ (grad x) (y - x) + (L / 2) * ‖y - x‖^2)
    (x : ℕ → V) (η : ℝ) (hη_pos : 0 < η)
    (Pg : ℕ → V)
    (h_psd : ∀ k, 0 ≤ @inner ℝ _ _ (grad (x k)) (Pg k))
    (M : ℝ) (hM_nn : 0 ≤ M)
    (h_spectral : ∀ k, ‖Pg k‖^2 ≤ M * @inner ℝ _ _ (grad (x k)) (Pg k))
    (hηLM_le : η * L * M ≤ 1)
    (hupdate : ∀ k, x (k + 1) = x k - η • Pg k)
    (f_star : ℝ) (T : ℕ) (hT_pos : 0 < T) (hf_star : f_star ≤ f (x T)) :
    ∃ k < T, @inner ℝ _ _ (grad (x k)) (Pg k) ≤
             2 * (f (x 0) - f_star) / (η * T) := by
  by_contra h_all
  push_neg at h_all
  -- Sum bound: ∑ ⟨g_k, Pg_k⟩ ≤ 2·(f_0 - f*) / η via telescope
  have h_tele := vector_psgd_telescoped_aux f grad L hL_nn h_smooth x η hη_pos
    Pg h_psd M hM_nn h_spectral hηLM_le hupdate T
  have h_sum_upper :
      ∑ k ∈ Finset.range T, @inner ℝ _ _ (grad (x k)) (Pg k)
      ≤ 2 * (f (x 0) - f_star) / η := by
    have h_ineq : (η / 2) * ∑ k ∈ Finset.range T, @inner ℝ _ _ (grad (x k)) (Pg k)
                  ≤ f (x 0) - f_star := by linarith
    rw [le_div_iff₀ hη_pos]
    linarith
  -- Lower bound: ∑ > T · 2·(f_0 - f*)/(ηT) = 2·(f_0 - f*)/η (strict)
  have hT_pos_R : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT_pos
  have h_sum_lower :
      (T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)) <
      ∑ k ∈ Finset.range T, @inner ℝ _ _ (grad (x k)) (Pg k) := by
    rw [show ((T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)))
            = ∑ _k ∈ Finset.range T, 2 * (f (x 0) - f_star) / (η * T) by
      rw [Finset.sum_const, Finset.card_range]; ring]
    exact Finset.sum_lt_sum_of_nonempty
      (Finset.nonempty_range_iff.mpr (Nat.pos_iff_ne_zero.mp hT_pos))
      (fun k hk => h_all k (Finset.mem_range.mp hk))
  have h_simplify :
      (T : ℝ) * (2 * (f (x 0) - f_star) / (η * T)) = 2 * (f (x 0) - f_star) / η := by
    field_simp
  linarith [h_sum_upper, h_sum_lower, h_simplify]

/-- **MAIN: Honest PSGD O(1/T) plain-gradient rate.**

    Under:
      • L-smoothness of `f`  (standard regularity)
      • `μ · ‖∇f(x_k)‖² ≤ ⟨∇f(x_k), P_k ∇f(x_k)⟩`  (λ_min(P_k) ≥ μ)
      • `‖P_k ∇f(x_k)‖² ≤ M · ⟨∇f(x_k), P_k ∇f(x_k)⟩`  (spectral upper)
      • step size `η · L · M ≤ 1`
      • `f_star ≤ f(x_T)`,
    the PSGD iterate `x_{k+1} = x_k − η · P_k ∇f(x_k)` satisfies

        ∃ k < T,  ‖∇f(x_k)‖² ≤ 2 · (f(x_0) − f_star) / (μ · η · T).

    **This is the classical O(1/T) rate on plain gradient norm for
    preconditioned SGD under non-convex L-smooth objectives.**

    No star-convexity, no hypothesized drift, no PL condition — just
    L-smoothness + preconditioner spectral bounds, analogous to how
    Frank–Wolfe / Muon take their LMO oracle specifications as
    hypotheses. -/
theorem vector_psgd_plain_gradient_rate_under_spectral_bounds
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (f : V → ℝ) (grad : V → V) (L : ℝ) (hL_nn : 0 ≤ L)
    (h_smooth : ∀ x y : V,
      f y ≤ f x + @inner ℝ _ _ (grad x) (y - x) + (L / 2) * ‖y - x‖^2)
    (x : ℕ → V) (η : ℝ) (hη_pos : 0 < η)
    (Pg : ℕ → V)
    -- PSD with λ_min(P) ≥ μ (the "good preconditioner" hypothesis):
    (μ : ℝ) (hμ_pos : 0 < μ)
    (h_mu_lb : ∀ k, μ * ‖grad (x k)‖^2 ≤ @inner ℝ _ _ (grad (x k)) (Pg k))
    -- Spectral upper bound M ≥ λ_max(P):
    (M : ℝ) (hM_nn : 0 ≤ M)
    (h_spectral : ∀ k, ‖Pg k‖^2 ≤ M * @inner ℝ _ _ (grad (x k)) (Pg k))
    (hηLM_le : η * L * M ≤ 1)
    (hupdate : ∀ k, x (k + 1) = x k - η • Pg k)
    (f_star : ℝ) (T : ℕ) (hT_pos : 0 < T) (hf_star : f_star ≤ f (x T)) :
    ∃ k < T, ‖grad (x k)‖^2 ≤ 2 * (f (x 0) - f_star) / (μ * η * T) := by
  -- h_psd follows from h_mu_lb: μ · ‖g‖² ≥ 0
  have h_psd : ∀ k, 0 ≤ @inner ℝ _ _ (grad (x k)) (Pg k) := by
    intro k
    have := h_mu_lb k
    have hg_sq_nn : 0 ≤ ‖grad (x k)‖^2 := sq_nonneg _
    have hμg_nn : 0 ≤ μ * ‖grad (x k)‖^2 := mul_nonneg hμ_pos.le hg_sq_nn
    linarith
  -- Get the P-weighted rate first
  obtain ⟨k, hk_lt, h_pw⟩ := vector_psgd_min_pweighted_rate f grad L hL_nn
    h_smooth x η hη_pos Pg h_psd M hM_nn h_spectral hηLM_le hupdate
    f_star T hT_pos hf_star
  -- Now: μ · ‖g_k‖² ≤ ⟨g_k, Pg_k⟩ ≤ 2·(f_0 - f*)/(ηT)
  -- So ‖g_k‖² ≤ 2·(f_0 - f*)/(μηT)
  refine ⟨k, hk_lt, ?_⟩
  have h_chain : μ * ‖grad (x k)‖^2 ≤ 2 * (f (x 0) - f_star) / (η * T) := by
    linarith [h_mu_lb k]
  have hT_pos_R : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT_pos
  have hηT_pos : (0 : ℝ) < η * T := mul_pos hη_pos hT_pos_R
  have hμηT_pos : (0 : ℝ) < μ * η * T := by positivity
  rw [le_div_iff₀ hμηT_pos]
  rw [le_div_iff₀ hηT_pos] at h_chain
  nlinarith [h_chain]

/-! ### Interpretation

    This theorem is the honest analog of, e.g., the Frank-Wolfe
    `O(1/√T)` stationary-point rate for non-convex smooth objectives.
    It says: **given a preconditioner oracle with the two spectral
    bounds, PSGD converges**. The rate is `2·(f_0 − f*)/(μ·η·T)` on
    the *minimum* `‖∇f(x_k)‖²` over the trajectory.

    The spectral-bound hypotheses (h_mu_lb and h_spectral) play the
    role that "msign(G) is the LMO over the operator-norm unit ball"
    plays for Muon: they specify what the preconditioning oracle does.

    What is left OPEN (by design — it is a separate dynamical
    question):
      * Does PSGD's whitening subproblem produce `P_k` satisfying
        `h_mu_lb` with some uniform `μ > 0` on real training?
      * If so, what `μ` does it achieve, and how does it depend on
        gradient-covariance structure / SNR / batch size?

    These questions are analogous to "does the SVD solver actually
    give `UVᵀ`" — they depend on the oracle implementation, not on
    the convergence theorem. The honest statement is that **if the
    oracle works as advertised**, the iterate converges at the rate
    above. -/

end PSGDEnergyGap
