import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# A small algebraic core for the generalized-PSGD terminology

This file deliberately proves only the identities used by the blog's
translation-state example.  It does **not** claim that the tracking loss is
Li's balanced PSGD criterion, nor that every affine-state optimizer is an
instance of the published PSGD algorithm.
-/

namespace GeneralizedPSGD

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The squared error used to fit a translation state to a sample. -/
def trackingCriterion (m g : V) : ℝ :=
  @inner ℝ _ _ (m - g) (m - g)

/-- The gradient represented by the linear term in the exact increment
formula for `trackingCriterion`. -/
def squaredTrackingGradient (m g : V) : V :=
  (2 : ℝ) • (m - g)

/-- Exact first-order-plus-quadratic expansion of the tracking criterion. -/
theorem trackingCriterion_increment (m g δ : V) :
    trackingCriterion (m + δ) g - trackingCriterion m g =
      2 * @inner ℝ _ _ (m - g) δ + @inner ℝ _ _ δ δ := by
  have h : m + δ - g = (m - g) + δ := by abel
  rw [trackingCriterion, trackingCriterion, h]
  simp only [inner_add_left, inner_add_right]
  rw [real_inner_comm δ (m - g)]
  ring

/-- The vector above represents the linear term of the squared-loss
increment under the real inner product. -/
theorem squaredTrackingGradient_inner (m g δ : V) :
    @inner ℝ _ _ (squaredTrackingGradient m g) δ =
      2 * @inner ℝ _ _ (m - g) δ := by
  rw [squaredTrackingGradient, inner_smul_left]
  norm_num

/-- One gradient step on the squared tracking criterion. -/
noncomputable def trackingStep (μ : ℝ) (m g : V) : V :=
  m - (μ / 2) • squaredTrackingGradient m g

/-- A step of size `μ / 2` on the squared tracking loss is exactly an EMA
update with sample weight `μ`. -/
theorem trackingStep_eq_ema (μ : ℝ) (m g : V) :
    trackingStep μ m g = (1 - μ) • m + μ • g := by
  simp [trackingStep, squaredTrackingGradient]
  module

/-- The conventional momentum notation `β = 1 - μ`. -/
theorem trackingStep_eq_beta_ema (β : ℝ) (m g : V) :
    trackingStep (1 - β) m g = β • m + (1 - β) • g := by
  rw [trackingStep_eq_ema]
  module

/-- Normalizing the unnormalised buffer `V⁺ = βV + g` by `1-β` gives the
usual EMA recurrence.  No probabilistic or convergence claim is hidden in
this identity. -/
theorem normalized_buffer_update (β : ℝ) (vbuf g : V) :
    β • ((1 - β) • vbuf) + (1 - β) • g =
      (1 - β) • (β • vbuf + g) := by
  module

/-- Homogeneous-coordinate action of a pure translation. -/
def translationAction (b : V) (x : V × ℝ) : V × ℝ :=
  (x.1 + x.2 • b, x.2)

/-- Pure translations compose according to vector addition. -/
theorem translationAction_comp (b₁ b₂ : V) (x : V × ℝ) :
    translationAction b₁ (translationAction b₂ x) =
      translationAction (b₁ + b₂) x := by
  rcases x with ⟨x, r⟩
  ext
  · simp [translationAction]
    module
  · simp [translationAction]

/-- On the affine slice with last coordinate one, the action adds the
translation state to the fresh sample. -/
theorem translationAction_affine_slice (b g : V) :
    translationAction b (g, 1) = (g + b, 1) := by
  simp [translationAction]

/-- Choosing the translation state `βV` yields the Nesterov-style algebraic
direction `g + βV`.  This is an application-chart identity, not a
containment theorem for Li's balanced criterion. -/
theorem translationAction_nesterov_direction (β : ℝ) (vbuf g : V) :
    translationAction (β • vbuf) (g, 1) = (g + β • vbuf, 1) := by
  simp [translationAction]

end GeneralizedPSGD
