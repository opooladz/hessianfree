/-
  # Muon convergence rate for matrix optimization
  # ──────────────────────────────────────────────
  #
  # Applies our Muon LMO theorem (`neg_polarFactor_is_muon_LMO`) to the
  # matrix steepest-descent descent lemma to get the explicit one-step
  # bound:
  #
  #     f(W + η · (-polarFactor G)) ≤ f(W) - η · tr|G| + L η² / 2
  #
  # where `‖·‖_op` is the L2 operator norm, `G = ∇f(W)` is the matrix
  # gradient (via the Frobenius inner product), and `tr|G|` is the
  # nuclear norm (sum of singular values) of `G`.
  #
  # Telescoping over T steps and choosing `η ≍ 1/√T` gives
  # `min_{k<T} tr|∇f(W_k)| = O(√(L Δ_0 / T))`.
-/
import PsgdProofs.SteepestDescentLMO
import PsgdProofs.SteepestDescentCore

open scoped Matrix.Norms.L2Operator
open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-! ## Muon L-smoothness (matrix-native, via Frobenius gradient) -/

/-- **Matrix L-smoothness** for `f : Matrix n n ℝ → ℝ` at `W` with
    gradient matrix `grad`, w.r.t. the L2 operator norm (Muon's norm):

        f(Y) ≤ f(W) + tr((Y-W)ᵀ · grad) + (L/2) · ‖Y-W‖_op²

    (Using operator norm — not Frobenius norm — as the Muon-relevant
    geometry.) -/
def IsLSmoothMuon
    (f : Matrix n n ℝ → ℝ) (L : ℝ) (W : Matrix n n ℝ)
    (grad : Matrix n n ℝ) : Prop :=
  ∀ Y : Matrix n n ℝ,
    f Y ≤ f W + trace ((Y - W)ᵀ * grad) + (L / 2) * ‖Y - W‖ ^ 2

/-! ## Muon descent step (concrete) -/

/-- **Muon one-step descent bound.** Under L-smoothness in operator norm
    and the Muon update `W' := W + η · (-polarFactor G)` (where
    `G = ∇f(W)` is the matrix gradient and `polarFactor G` is the polar
    factor for invertible G):

        f(W') ≤ f(W) − η · tr|G|  + L η² / 2

    where `tr|G|` is the nuclear norm `diagNuclearNorm (eigvals |G|)`
    (sum of singular values of G).

    Proof: the Muon direction `-polarFactor G` has operator norm = 1
    (orthogonal), so the smooth step bound gives
    `f(W') ≤ f(W) + η · tr((-polar)ᵀ · G) + L η² / 2`. Attainment
    of the LMO bound (from `general_muon_fw_attained`) gives
    `tr((-polar)ᵀ · G) = -tr((polar)ᵀ · G) = -diagNuclearNorm(eigvals |G|)`. -/
theorem muon_descent_step [Nonempty n]
    (f : Matrix n n ℝ → ℝ) (L : ℝ) (hL : 0 ≤ L)
    (W G : Matrix n n ℝ) (hG : IsUnit G)
    (hf_smooth : IsLSmoothMuon f L W G)
    (η : ℝ) (hη : 0 ≤ η) :
    f (W + η • (-polarFactor G)) ≤
      f W - η * diagNuclearNorm (matrixAbs_isHermitian G).eigenvalues
        + (L / 2) * η ^ 2 := by
  -- Unfold the smoothness hypothesis at Y := W + η • (-polarFactor G).
  have h_smooth := hf_smooth (W + η • (-polarFactor G))
  -- Simplify (Y - W) = η • (-polarFactor G).
  have h_sub : W + η • (-polarFactor G) - W = η • (-polarFactor G) := by abel
  rw [h_sub] at h_smooth
  -- Compute tr((η • (-polar))ᵀ · G) = η · tr((-polar)ᵀ · G) = -η · tr((polar)ᵀ · G)
  -- and tr((polar)ᵀ · G) = diagNuclearNorm (eigvals |G|) by general_muon_fw_attained.
  have h_attain : trace ((polarFactor G)ᵀ * G) =
                  diagNuclearNorm (matrixAbs_isHermitian G).eigenvalues :=
    general_muon_fw_attained hG
  have h_trace_step :
      trace ((η • (-polarFactor G))ᵀ * G) =
      -η * diagNuclearNorm (matrixAbs_isHermitian G).eigenvalues := by
    rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.trace_smul]
    rw [Matrix.transpose_neg, Matrix.neg_mul, Matrix.trace_neg]
    rw [h_attain]
    simp [smul_eq_mul]
  rw [h_trace_step] at h_smooth
  -- Bound `‖η • (-polarFactor G)‖^2 ≤ η^2`.
  have h_polar_norm : ‖polarFactor G‖ = 1 :=
    l2_opNorm_ortho_eq_one (polarFactor_ortho hG)
  have h_neg_polar_norm : ‖-polarFactor G‖ = 1 := by rw [norm_neg]; exact h_polar_norm
  have h_norm_step : ‖η • (-polarFactor G)‖ ^ 2 = η ^ 2 := by
    rw [norm_smul, h_neg_polar_norm, Real.norm_eq_abs, abs_of_nonneg hη]
    ring
  rw [h_norm_step] at h_smooth
  linarith

/-! ## Muon iterate convergence rate (non-convex L-smooth) -/

/-- **Muon T-step gradient-norm rate.** Given a trajectory `W : ℕ → Matrix n n ℝ`
    where each gradient `G k : Matrix n n ℝ` is invertible and the
    one-step Muon descent bound holds:

        min_{k<T} tr|∇f(W_k)| ≤ Δ_0 / (η T) + L η / 2

    where `Δ_0 := f(W 0) − f*` is the initial suboptimality. This is the
    CLASSICAL `O(1/√T)` rate for non-convex L-smooth optimization
    under steepest descent with LMO oracle, specialized to Muon (L2
    operator-norm steepest descent). Choosing `η ≍ 1/√T` gives
    `min_k tr|G_k| = O(√(LΔ_0/T))`. -/
theorem muon_min_gradient_norm_rate [Nonempty n]
    (f : Matrix n n ℝ → ℝ)
    (W : ℕ → Matrix n n ℝ)
    (G : ℕ → Matrix n n ℝ)
    (hG_unit : ∀ k, IsUnit (G k))
    (L η : ℝ) (hL : 0 ≤ L) (hη_pos : 0 < η)
    (T : ℕ) (hT_pos : 0 < T)
    (hf_smooth : ∀ k < T, IsLSmoothMuon f L (W k) (G k))
    (hW_update : ∀ k < T, W (k + 1) = W k + η • (-polarFactor (G k)))
    (f_star : ℝ) (hf_star : ∀ k ≤ T, f_star ≤ f (W k)) :
    ∃ k < T,
      diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues ≤
        (f (W 0) - f_star) / (η * T) + L * η / 2 := by
  -- Apply `telescoped_min_gradient_norm` with:
  --   f_vals k := f (W k)
  --   Γ k := diagNuclearNorm (eigvals |G k|)
  -- Step inequality: from muon_descent_step applied at each k.
  set f_vals : ℕ → ℝ := fun k => f (W k) with hf_vals_def
  set Γ : ℕ → ℝ := fun k => diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues
    with hΓ_def
  have hstep : ∀ k < T, f_vals (k + 1) ≤ f_vals k - η * Γ k + (L / 2) * η ^ 2 := by
    intro k hk
    have h_step := muon_descent_step f L hL (W k) (G k) (hG_unit k) (hf_smooth k hk) η hη_pos.le
    rw [← hW_update k hk] at h_step
    exact h_step
  have hΓ_nn : ∀ k, 0 ≤ Γ k := by
    intro k
    show 0 ≤ diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues
    unfold diagNuclearNorm
    exact Finset.sum_nonneg (fun i _ => abs_nonneg _)
  exact telescoped_min_gradient_norm f_vals Γ L η T hη_pos hT_pos hstep hΓ_nn
    f_star hf_star

/-! ## Convex-case Muon rate via Hölder / FW duality -/

/-- **Convex-case Hölder lower bound on the dual gradient norm.**
    If `f` is convex with gradient `G = ∇f(W)`, `W*` is a minimizer,
    and the iterate is within operator-norm distance `D` of `W*`, then
        tr|G|  ≥  (f(W) - f(W*)) / D.

    Derivation: convexity gives `f(W*) ≥ f(W) + tr((W* - W)ᵀ · G)`,
    i.e., `f(W) - f(W*) ≤ tr((W - W*)ᵀ · G) ≤ ‖W - W*‖_op · tr|G|`
    by our `general_muon_fw_upper_bound` applied to `X := (W - W*) / D`.

    We formalize the inequality; the convexity assumption is
    left as a hypothesis on the specific `f` and `W*`. -/
theorem holder_nuclear_lower_bound [Nonempty n]
    (W W_star : Matrix n n ℝ)
    (G : Matrix n n ℝ) (hG : IsUnit G)
    (delta : ℝ)  -- the "duality gap" f(W) - f(W*)
    (h_convex : delta ≤ trace ((W - W_star)ᵀ * G))
    (D : ℝ) (hD_pos : 0 < D)
    (hW_bdd : ‖W - W_star‖ ≤ D) :
    delta ≤ D * diagNuclearNorm (matrixAbs_isHermitian G).eigenvalues := by
  -- Apply general_muon_fw_upper_bound to (1/D) • (W - W*), which has op-norm ≤ 1.
  have h_norm : ‖(1 / D) • (W - W_star)‖ ≤ 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (one_div_pos.mpr hD_pos)]
    calc (1 / D) * ‖W - W_star‖
        ≤ (1 / D) * D :=
          mul_le_mul_of_nonneg_left hW_bdd (one_div_nonneg.mpr hD_pos.le)
      _ = 1 := by field_simp
  have h_upper := general_muon_fw_upper_bound hG ((1 / D) • (W - W_star)) h_norm
  -- h_upper: tr(((1/D) • (W - W*))ᵀ · G) ≤ diagNuclearNorm eigvals
  -- Compute LHS: ((1/D) • (W - W*))ᵀ · G = (1/D) • ((W - W*)ᵀ · G)
  have h_scale : trace (((1 / D) • (W - W_star))ᵀ * G) =
                 (1 / D) * trace ((W - W_star)ᵀ * G) := by
    rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.trace_smul]
    simp [smul_eq_mul]
  rw [h_scale] at h_upper
  -- h_upper: (1/D) * trace ((W - W*)ᵀ · G) ≤ diagNuclearNorm
  -- Combine with h_convex: delta ≤ trace ((W - W*)ᵀ · G) ≤ D · diagNuclearNorm.
  have hD_ne : D ≠ 0 := hD_pos.ne'
  have h_inner : trace ((W - W_star)ᵀ * G) ≤ D * diagNuclearNorm (matrixAbs_isHermitian G).eigenvalues := by
    have := mul_le_mul_of_nonneg_left h_upper hD_pos.le
    rw [← mul_assoc, mul_one_div, div_self hD_ne, one_mul] at this
    exact this
  linarith

/-- **Convex Muon rate.** For convex L-smooth `f` with minimizer `W_*`
    and iterates staying within operator-norm radius `D` of `W_*`,
    the **minimum suboptimality** over the T-step trajectory satisfies

        min_{k<T} (f(W_k) - f*) ≤ D · [Δ_0 / (η T) + L η / 2]

    Choosing `η ≍ √(2Δ_0 / (LT))` gives the classical O(√(LΔ_0·D²/T))
    rate for convex L-smooth optimization with LMO.

    Hypothesis `h_convex_bound` captures the convexity condition
    `f(W) - f* ≤ tr((W - W*)ᵀ · ∇f(W))` (first-order convexity). -/
theorem muon_convex_rate [Nonempty n]
    (f : Matrix n n ℝ → ℝ)
    (W : ℕ → Matrix n n ℝ)
    (G : ℕ → Matrix n n ℝ) (hG_unit : ∀ k, IsUnit (G k))
    (L η D : ℝ) (hL : 0 ≤ L) (hη_pos : 0 < η) (hD_pos : 0 < D)
    (T : ℕ) (hT_pos : 0 < T)
    (hf_smooth : ∀ k < T, IsLSmoothMuon f L (W k) (G k))
    (hW_update : ∀ k < T, W (k + 1) = W k + η • (-polarFactor (G k)))
    (W_star : Matrix n n ℝ) (hW_min : ∀ k ≤ T, f W_star ≤ f (W k))
    (hW_bdd : ∀ k < T, ‖W k - W_star‖ ≤ D)
    (h_convex_bound : ∀ k < T, f (W k) - f W_star ≤ trace ((W k - W_star)ᵀ * G k)) :
    ∃ k < T,
      f (W k) - f W_star ≤ D * ((f (W 0) - f W_star) / (η * T) + L * η / 2) := by
  -- Apply muon_min_gradient_norm_rate to get min_k tr|G_k| ≤ (f_0-f*)/(ηT) + Lη/2.
  have ⟨k, hk_lt, h_grad_bound⟩ :=
    muon_min_gradient_norm_rate f W G hG_unit L η hL hη_pos T hT_pos
      hf_smooth hW_update (f W_star) hW_min
  refine ⟨k, hk_lt, ?_⟩
  -- Apply Hölder: f(W_k) - f* ≤ D · tr|G_k|
  have h_holder := holder_nuclear_lower_bound (W k) W_star (G k) (hG_unit k)
    (f (W k) - f W_star) (h_convex_bound k hk_lt) D hD_pos (hW_bdd k hk_lt)
  -- Combine: f(W_k) - f* ≤ D · tr|G_k| ≤ D · ((f(W_0) - f*) / (ηT) + Lη/2)
  have : D * diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues ≤
         D * ((f (W 0) - f W_star) / (η * T) + L * η / 2) :=
    mul_le_mul_of_nonneg_left h_grad_bound hD_pos.le
  linarith

/-! ## Muon weight-decay capstone rate

    Composes the abstract `linear_contraction_iterate_exp`
    (`SteepestDescentCore`) with a hypothesized Muon weight-decay
    recurrence to give the CAPSTONE form of leloykun's rate:

        Δ_T ≤ exp(−λη·T) · Δ_0 + A·η/λ

    where `Δ_k := f(W_k) − f*` is the suboptimality and `A` bundles the
    noise/smoothness constant (`A·η² ≈ 2L·η² + O(β)·η² + σ²·η/b`
    in leloykun's full statement). -/

/-- **Muon + weight-decay capstone rate.** Given any iterate whose
    suboptimality satisfies the weight-decay linear-contraction
    recurrence `Δ_{k+1} ≤ (1-λη)·Δ_k + A·η²`, the expected
    suboptimality at step `T` is at most

        exp(-λη·T) · Δ_0 + A·η/λ.

    This is the SHAPE of leloykun's Theorem 1 (star-convex expected
    suboptimality). The hypothesis `hrec` captures the per-step
    descent inequality — in leloykun's analysis, it is derived from
    star-convexity + L-smoothness + the Nesterov residual split
    (`NesterovResidual.lean`). -/
theorem muon_weight_decay_rate
    (Δ : ℕ → ℝ) (lam eta A : ℝ)
    (hlam_pos : 0 < lam) (heta_pos : 0 < eta)
    (hlam_eta_le_one : lam * eta ≤ 1)
    (hA_nn : 0 ≤ A)
    (hΔ_nn : ∀ k, 0 ≤ Δ k)
    (hΔ0_nn : 0 ≤ Δ 0)
    (hrec : ∀ k, Δ (k + 1) ≤ (1 - lam * eta) * Δ k + A * eta ^ 2)
    (T : ℕ) :
    Δ T ≤ Real.exp (-(lam * eta * T)) * Δ 0 + A * eta / lam :=
  linear_contraction_iterate_exp Δ lam eta A hlam_pos heta_pos
    hlam_eta_le_one hA_nn hΔ_nn hΔ0_nn hrec T

/-! ## Stochastic Muon nuclear-norm rate

    Composes `telescoped_min_gradient_norm_stochastic` with the Muon
    nuclear-norm gradient setup. Given a stochastic descent inequality
    (the Muon step on noisy gradient estimates), the rate on the
    nuclear norm of the true gradients matches the deterministic case
    plus a variance-induced `σ` offset.

    This is the stochastic analog of `muon_min_gradient_norm_rate`. -/

/-- **Stochastic Muon nuclear-norm rate.** Under the per-step
    stochastic descent
        f(W_{k+1}) ≤ f(W_k) − η·‖G_k‖_* + η·σ + (L/2)·η²
    (the deterministic Muon descent with a noise allowance), the min
    nuclear-norm gradient over `k < T` satisfies:

        min_{k<T} ‖G_k‖_* ≤ (f(W_0) − f*)/(η·T) + σ + L·η/2.

    Direct application of `telescoped_min_gradient_norm_stochastic`. -/
theorem muon_min_gradient_norm_rate_stochastic [Nonempty n]
    (f : Matrix n n ℝ → ℝ)
    (W : ℕ → Matrix n n ℝ)
    (G : ℕ → Matrix n n ℝ)
    (L eta sigma : ℝ)
    (hη_pos : 0 < eta) (hσ_nn : 0 ≤ sigma)
    (T : ℕ) (hT_pos : 0 < T)
    (hstep : ∀ k < T, f (W (k + 1)) ≤ f (W k)
              - eta * diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues
              + eta * sigma + (L / 2) * eta ^ 2)
    (f_star : ℝ) (hf_star : ∀ k ≤ T, f_star ≤ f (W k)) :
    ∃ k < T,
      diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues ≤
        (f (W 0) - f_star) / (eta * T) + sigma + L * eta / 2 := by
  set f_vals : ℕ → ℝ := fun k => f (W k)
  set Γ : ℕ → ℝ := fun k => diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues
  have hΓ_nn : ∀ k, 0 ≤ Γ k := fun k => by
    show 0 ≤ diagNuclearNorm (matrixAbs_isHermitian (G k)).eigenvalues
    unfold diagNuclearNorm
    exact Finset.sum_nonneg (fun i _ => abs_nonneg _)
  exact telescoped_min_gradient_norm_stochastic f_vals Γ L eta sigma T
    hη_pos hT_pos hσ_nn hstep hΓ_nn f_star hf_star
