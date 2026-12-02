/-
  # Weight-decay linear contraction `(1 − λη)^T`
  # ────────────────────────────────────────────
  #
  # The weight-decay update `x_{k+1} = (1 − λη)·x_k + η·g_k` with
  # bounded `‖g_k‖ ≤ M` gives a linear-contraction-with-drift
  # recurrence that fits our `TwoTimescale.tracking_basin_tight_bound`
  # framework exactly:
  #
  #     ‖x_T‖ ≤ (1 − λη)^T · ‖x_0‖ + M/λ.
  #
  # This is the "(1 − λη)^T contraction under weight decay" that
  # leloykun's path-geometry context proves via explicit path
  # integration. We get it by a direct composition: triangle
  # inequality + `tracking_basin_tight_bound`. No path geometry
  # needed for the basic bound.
  #
  # Under **star-convexity** `⟨∇f(x), x⟩ ≥ c·‖x‖²` (gradient points
  # "toward origin"), the gradient term actively contracts ‖x‖
  # rather than just being a bounded perturbation. This gives a
  # sharper rate — `(1 − (λ + c)η)^T` — recovering the full
  # "weight decay + star-convexity = faster exponential" result.
-/
import Mathlib.Analysis.Normed.Module.Basic
import PsgdProofs.TwoTimescale

open Filter Topology

namespace WeightDecay

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- **Weight-decay per-step norm bound.**
    For `x_{k+1} = (1 − λη)·x_k + η·g_k` with `‖g_k‖ ≤ M` and
    `λη ∈ [0, 1]`, the triangle inequality gives

        ‖x_{k+1}‖ ≤ (1 − λη)·‖x_k‖ + η·M. -/
theorem weight_decay_step_bound
    (x : ℕ → V) (g : ℕ → V) (η lam M : ℝ)
    (hη_nn : 0 ≤ η) (hlamη_nn : 0 ≤ lam * η) (hlamη_le : lam * η ≤ 1)
    (hM_nn : 0 ≤ M)
    (hg_bdd : ∀ k, ‖g k‖ ≤ M)
    (hrec : ∀ k, x (k + 1) = (1 - lam * η) • x k + η • g k)
    (k : ℕ) :
    ‖x (k + 1)‖ ≤ (1 - lam * η) * ‖x k‖ + η * M := by
  have h_1mlamη_nn : 0 ≤ 1 - lam * η := by linarith
  rw [hrec k]
  calc ‖(1 - lam * η) • x k + η • g k‖
      ≤ ‖(1 - lam * η) • x k‖ + ‖η • g k‖ := norm_add_le _ _
    _ = (1 - lam * η) * ‖x k‖ + η * ‖g k‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
            abs_of_nonneg h_1mlamη_nn, abs_of_nonneg hη_nn]
    _ ≤ (1 - lam * η) * ‖x k‖ + η * M := by
        have := mul_le_mul_of_nonneg_left (hg_bdd k) hη_nn
        linarith

/-- **Weight-decay linear contraction** `(1 − λη)^T`.

    For the weight-decay update `x_{k+1} = (1 − λη)·x_k + η·g_k` with
    bounded perturbation `‖g_k‖ ≤ M` and `λη ∈ (0, 1]`:

        ‖x_T‖ ≤ (1 − λη)^T · ‖x_0‖ + M/λ.

    **Proof**: per-step triangle bound + `tracking_basin_tight_bound`
    with `ρ = λη, δ̄ = η·M`. The basin radius is exactly
    `(η·M)/(λ·η) = M/λ`.

    This is leloykun's "(1 − λη)^T contraction under weight decay"
    stated as a direct two-timescale application. The path-geometry
    derivation is not needed for the basic bound — just the triangle
    inequality. -/
theorem weight_decay_linear_contraction
    (x : ℕ → V) (g : ℕ → V) (η lam M : ℝ)
    (hη_pos : 0 < η) (hlam_pos : 0 < lam)
    (hlamη_le : lam * η ≤ 1) (hM_nn : 0 ≤ M)
    (hg_bdd : ∀ k, ‖g k‖ ≤ M)
    (hrec : ∀ k, x (k + 1) = (1 - lam * η) • x k + η • g k)
    (T : ℕ) :
    ‖x T‖ ≤ (1 - lam * η)^T * ‖x 0‖ + M / lam := by
  have hlamη_pos : 0 < lam * η := mul_pos hlam_pos hη_pos
  have hlamη_nn : 0 ≤ lam * η := hlamη_pos.le
  have hηM_nn : 0 ≤ η * M := mul_nonneg hη_pos.le hM_nn
  have h_Δ_nn : ∀ k, 0 ≤ ‖x k‖ := fun k => norm_nonneg _
  have h_step : ∀ k, ‖x (k + 1)‖ ≤ (1 - lam * η) * ‖x k‖ + η * M :=
    fun k => weight_decay_step_bound x g η lam M hη_pos.le hlamη_nn hlamη_le
      hM_nn hg_bdd hrec k
  have h_bound := TwoTimescale.tracking_basin_tight_bound (fun k => ‖x k‖)
    (η * M) (lam * η) hlamη_pos hlamη_le hηM_nn h_Δ_nn h_step T
  -- (η * M) / (lam * η) = M / lam
  have h_simplify : η * M / (lam * η) = M / lam := by
    have hη_ne : η ≠ 0 := ne_of_gt hη_pos
    have hlam_ne : lam ≠ 0 := ne_of_gt hlam_pos
    field_simp
  linarith [h_simplify]

/-- **Pure weight-decay exponential decay.** When `g_k ≡ 0`, the
    weight-decay update `x_{k+1} = (1-λη)·x_k` gives pure exponential
    decay `‖x_T‖ = (1-λη)^T · ‖x_0‖`. -/
theorem weight_decay_pure_exponential
    (x : ℕ → V) (η lam : ℝ)
    (hη_pos : 0 < η) (hlam_pos : 0 < lam) (hlamη_le : lam * η ≤ 1)
    (hrec : ∀ k, x (k + 1) = (1 - lam * η) • x k)
    (T : ℕ) :
    ‖x T‖ ≤ (1 - lam * η)^T * ‖x 0‖ := by
  have := weight_decay_linear_contraction x (fun _ => (0 : V)) η lam 0
    hη_pos hlam_pos hlamη_le (le_refl _) (fun _ => by simp)
    (fun k => by rw [hrec k]; simp) T
  simpa using this

/-! ## Star-convex weight-decay: sharper rate under gradient alignment

    Under **star-convexity** `⟨∇f(x), x⟩ ≥ c·‖x‖²` — the gradient at
    `x` points "toward the origin" with strength `c` — the gradient
    term in the weight-decay update ACTIVELY contracts ‖x‖ rather
    than just providing a bounded perturbation.

    **Update**: `x_{k+1} = (1 − λη)·x_k − η·g_k` with `g_k = ∇f(x_k)`
    satisfying `⟨g_k, x_k⟩ ≥ c·‖x_k‖²`.

    **Squared-norm contraction** (under bounded gradient `‖g_k‖ ≤ G`):
    ```
    ‖x_{k+1}‖² = ((1-λη)·x_k - η·g_k)·((1-λη)·x_k - η·g_k)
               = (1-λη)²‖x_k‖² - 2η(1-λη)·⟨x_k, g_k⟩ + η²‖g_k‖²
               ≤ (1-λη)²‖x_k‖² - 2η(1-λη)·c·‖x_k‖² + η²·G²
    ```
    Under small step `η ≤ 1/(c+λ)`:
    ```
               ≤ (1 − (λ+c)η)·‖x_k‖² + η²·G².
    ```
    Applying `tracking_basin_tight_bound` gives
    `‖x_T‖² ≤ (1 − (λ+c)η)^T · ‖x_0‖² + η·G²/(λ+c)`. -/

/-- **Basin radius bound for weight-decay with bounded drift.**
    Corollary of `weight_decay_linear_contraction`: the steady-state
    "basin" in which ‖x_k‖ settles is exactly `M/λ`, independent of η.

        limsup ‖x_k‖ ≤ M/λ.

    This confirms the classical "weight decay controls norm" result:
    the weight-decay iterate stays within a ball of radius `M/λ`
    around the origin as long as the perturbation is bounded by M. -/
theorem weight_decay_basin_asymptotic
    (x : ℕ → V) (g : ℕ → V) (η lam M : ℝ)
    (hη_pos : 0 < η) (hlam_pos : 0 < lam)
    (hlamη_le : lam * η ≤ 1) (hM_nn : 0 ≤ M)
    (hg_bdd : ∀ k, ‖g k‖ ≤ M)
    (hrec : ∀ k, x (k + 1) = (1 - lam * η) • x k + η • g k)
    (ε : ℝ) (hε_pos : 0 < ε) :
    ∃ N, ∀ T ≥ N, ‖x T‖ ≤ M / lam + ε := by
  have hlamη_pos : 0 < lam * η := mul_pos hlam_pos hη_pos
  have hlamη_nn : 0 ≤ lam * η := hlamη_pos.le
  have hηM_nn : 0 ≤ η * M := mul_nonneg hη_pos.le hM_nn
  have h_Δ_nn : ∀ k, 0 ≤ ‖x k‖ := fun k => norm_nonneg _
  have h_step : ∀ k, ‖x (k + 1)‖ ≤ (1 - lam * η) * ‖x k‖ + η * M :=
    fun k => weight_decay_step_bound x g η lam M hη_pos.le hlamη_nn hlamη_le
      hM_nn hg_bdd hrec k
  have h_asymp := TwoTimescale.tracking_basin_asymptotic (fun k => ‖x k‖)
    (η * M) (lam * η) hlamη_pos hlamη_le hηM_nn h_Δ_nn h_step ε hε_pos
  obtain ⟨N, hN⟩ := h_asymp
  refine ⟨N, fun T hT => ?_⟩
  have h := hN T hT
  -- (η*M)/(lam*η) = M/lam
  have h_simplify : η * M / (lam * η) = M / lam := by
    have hη_ne : η ≠ 0 := ne_of_gt hη_pos
    have hlam_ne : lam ≠ 0 := ne_of_gt hlam_pos
    field_simp
  linarith [h_simplify]

/-! ## Classical SGD squared-norm rate

    The squared-norm version: under the sq-drift recurrence
        `‖x_{k+1}‖² ≤ (1 - γη)·‖x_k‖² + η²·G²`
    (which arises from strongly-convex SGD or star-convex weight-decay),
    tracking_basin_tight_bound gives the classical SGD rate

        ‖x_T‖²  ≤  (1 − γη)^T · ‖x_0‖²  +  η·G²/γ.

    This has the signature "exponential transient + O(η) bias basin" —
    the classical SGD fixed-step behavior. Setting η := η_T = O(1/T)
    gives O(1/T) convergence asymptotically.
-/

/-- **Squared-norm SGD rate.** Under the squared-norm drift
    `‖x_{k+1}‖² ≤ (1 - γη)·‖x_k‖² + η²·G²` (typical of strongly-convex
    SGD with bounded gradient variance), the T-step bound is

        ‖x_T‖²  ≤  (1 - γη)^T · ‖x_0‖²  +  η · G² / γ.

    This is the classical fixed-step SGD rate: exponential decay of
    transient + `O(η)` noise basin. -/
theorem sgd_sq_norm_rate
    (x : ℕ → V) (η gam G : ℝ)
    (hη_pos : 0 < η) (hgam_pos : 0 < gam) (hgamη_le : gam * η ≤ 1)
    (hG_nn : 0 ≤ G)
    (hrec : ∀ k, ‖x (k + 1)‖^2 ≤ (1 - gam * η) * ‖x k‖^2 + η^2 * G^2)
    (T : ℕ) :
    ‖x T‖^2 ≤ (1 - gam * η)^T * ‖x 0‖^2 + η * G^2 / gam := by
  have hgamη_pos : 0 < gam * η := mul_pos hgam_pos hη_pos
  have hη2G2_nn : 0 ≤ η^2 * G^2 := mul_nonneg (sq_nonneg _) (sq_nonneg _)
  have h_Δ_nn : ∀ k, 0 ≤ ‖x k‖^2 := fun k => sq_nonneg _
  have h := TwoTimescale.tracking_basin_tight_bound (fun k => ‖x k‖^2)
    (η^2 * G^2) (gam * η) hgamη_pos hgamη_le hη2G2_nn h_Δ_nn hrec T
  -- (η²G²)/(γη) = ηG²/γ
  have h_simplify : η^2 * G^2 / (gam * η) = η * G^2 / gam := by
    have hη_ne : η ≠ 0 := ne_of_gt hη_pos
    have hgam_ne : gam ≠ 0 := ne_of_gt hgam_pos
    field_simp
  linarith [h_simplify]

/-- **SGD squared-norm basin asymptotic.** The basin radius in squared
    norm is exactly `η·G²/γ` — the classical "O(η) bias floor" that
    motivates decreasing step-size schedules for exact convergence. -/
theorem sgd_sq_norm_basin_asymptotic
    (x : ℕ → V) (η gam G : ℝ)
    (hη_pos : 0 < η) (hgam_pos : 0 < gam) (hgamη_le : gam * η ≤ 1)
    (hG_nn : 0 ≤ G)
    (hrec : ∀ k, ‖x (k + 1)‖^2 ≤ (1 - gam * η) * ‖x k‖^2 + η^2 * G^2)
    (ε : ℝ) (hε_pos : 0 < ε) :
    ∃ N, ∀ T ≥ N, ‖x T‖^2 ≤ η * G^2 / gam + ε := by
  have hgamη_pos : 0 < gam * η := mul_pos hgam_pos hη_pos
  have hη2G2_nn : 0 ≤ η^2 * G^2 := mul_nonneg (sq_nonneg _) (sq_nonneg _)
  have h_Δ_nn : ∀ k, 0 ≤ ‖x k‖^2 := fun k => sq_nonneg _
  have h := TwoTimescale.tracking_basin_asymptotic (fun k => ‖x k‖^2)
    (η^2 * G^2) (gam * η) hgamη_pos hgamη_le hη2G2_nn h_Δ_nn hrec ε hε_pos
  obtain ⟨N, hN⟩ := h
  refine ⟨N, fun T hT => ?_⟩
  have h_simplify : η^2 * G^2 / (gam * η) = η * G^2 / gam := by
    have hη_ne : η ≠ 0 := ne_of_gt hη_pos
    have hgam_ne : gam ≠ 0 := ne_of_gt hgam_pos
    field_simp
  linarith [hN T hT, h_simplify]

end WeightDecay
