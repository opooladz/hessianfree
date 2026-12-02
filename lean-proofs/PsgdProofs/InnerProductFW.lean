/-
  # Frank–Wolfe / LMO over Euclidean (inner-product-space) balls
  # ─────────────────────────────────────────────────────────────
  #
  # Lifts the scalar Frank–Wolfe statement (in `FrankWolfeConnection.lean`)
  # to any real inner-product space `E`. Over the unit ball `‖x‖ ≤ 1`,
  #
  #     ⟨x, g⟩ ≤ ‖g‖      (upper bound, Cauchy–Schwarz)
  #     ⟨g/‖g‖, g⟩ = ‖g‖  (attainment at the unit direction)
  #
  # This specializes to:
  #
  #   * `E = ℝ` — recovers `FrankWolfeConnection.scalar_fw_argmax`.
  #   * `E = EuclideanSpace ℝ n` — the classical vector LMO.
  #   * `E = Matrix n n ℝ` with Frobenius norm (= PiLp 2 on `n × n → ℝ`)
  #     — the matrix Frobenius-ball Frank–Wolfe direction is `G/‖G‖_F`.
  #
  # This is NOT the operator-norm statement `msign(G) = UVᵀ ∈
  # argmax_{‖X‖_op ≤ 1} ⟨X, G⟩`; that requires SVD and spectral-norm
  # infrastructure beyond what we currently import. See the docstring
  # on `ipfw_matrix_frobenius_direction` below.
-/
import Mathlib.Analysis.InnerProductSpace.Basic

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Inner-product-space Frank–Wolfe upper bound.**
    Over the unit ball of any real inner-product space, the linear
    functional `x ↦ ⟨x, g⟩` is bounded by `‖g‖`. -/
theorem ipfw_upper_bound (x g : E) (hx : ‖x‖ ≤ 1) :
    ⟪x, g⟫_ℝ ≤ ‖g‖ := by
  calc ⟪x, g⟫_ℝ
      ≤ |⟪x, g⟫_ℝ|       := le_abs_self _
    _ ≤ ‖x‖ * ‖g‖         := abs_real_inner_le_norm x g
    _ ≤ 1 * ‖g‖           := mul_le_mul_of_nonneg_right hx (norm_nonneg _)
    _ = ‖g‖               := one_mul _

/-- **Inner-product-space Frank–Wolfe attainment.**
    The unit direction `g/‖g‖` achieves the maximum of
    `x ↦ ⟨x, g⟩` over the unit ball, with value exactly `‖g‖`.

    For `g = 0` the direction is undefined; we state this for
    nonzero `g`. -/
theorem ipfw_attained (g : E) (hg : g ≠ 0) :
    ⟪(‖g‖⁻¹) • g, g⟫_ℝ = ‖g‖ := by
  have h_pos : 0 < ‖g‖ := norm_pos_iff.mpr hg
  rw [real_inner_smul_left, real_inner_self_eq_norm_mul_norm]
  field_simp

/-- **The FW direction sits on the unit sphere.** `‖(g/‖g‖)‖ = 1`. -/
theorem ipfw_direction_norm (g : E) (hg : g ≠ 0) :
    ‖((‖g‖⁻¹) • g)‖ = 1 := by
  have h_pos : 0 < ‖g‖ := norm_pos_iff.mpr hg
  rw [norm_smul, norm_inv, Real.norm_eq_abs, abs_of_pos h_pos]
  field_simp

/-- **Full Frank–Wolfe LMO characterization over inner-product-space
    unit ball.** For nonzero `g ∈ E`:

    * the bound `⟨x, g⟩ ≤ ‖g‖` holds for all `x` with `‖x‖ ≤ 1`, and
    * the direction `g/‖g‖` attains the bound (and has unit norm).

    Combined, this is the general inner-product analog of
    `FrankWolfeConnection.scalar_fw_argmax`. -/
theorem ipfw_argmax (g : E) (hg : g ≠ 0) :
    (∀ x : E, ‖x‖ ≤ 1 → ⟪x, g⟫_ℝ ≤ ‖g‖) ∧
    ⟪(‖g‖⁻¹) • g, g⟫_ℝ = ‖g‖ ∧
    ‖((‖g‖⁻¹) • g)‖ = 1 :=
  ⟨fun x hx => ipfw_upper_bound x g hx, ipfw_attained g hg, ipfw_direction_norm g hg⟩

/-! ## Matrix Frobenius-ball specialization

    `Matrix n n ℝ` with Frobenius norm is definitionally
    `PiLp 2 (fun _ : n ↦ PiLp 2 (fun _ : n ↦ ℝ))`, hence an inner
    product space with the Frobenius inner product
    `⟨A, B⟩_F = tr(AᵀB) = ∑_{i,j} A_ij B_ij`.

    The `ipfw_*` theorems immediately give:

        argmax_{‖X‖_F ≤ 1} ⟨X, G⟩_F = G / ‖G‖_F, max value = ‖G‖_F.

    This is the Frobenius-ball analog of the Muon claim. The
    *operator-norm* analog `argmax_{‖X‖_op ≤ 1} ⟨X, G⟩ = UVᵀ`
    requires SVD and is a different (deeper) statement. -/

/-- **Matrix Frobenius FW direction = `G/‖G‖_F`** (stated abstractly
    as a corollary of `ipfw_argmax` on an inner product space).
    Users can apply `ipfw_argmax` directly to any concrete matrix
    Frobenius-norm setup — we don't commit to a specific Frobenius
    scope instantiation here. -/
theorem ipfw_matrix_frobenius_direction
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (G : E) (hG : G ≠ 0) :
    ⟪(‖G‖⁻¹) • G, G⟫_ℝ = ‖G‖ :=
  ipfw_attained G hG
