/-
# Looped transformers: the per-iteration fit (looped-transformers-psgd, §2)

Formalises the algebra behind "the per-iteration fit sees the summed gradient's second
moment plus every pairwise disagreement", in full generality (any number `H` of
iterations, rectangular pieces, no commutation assumptions):

* `pair_sum_symm`            — a symmetric, zero-diagonal double sum is twice the `j<k` sum.
* `lagrange_outer`           — `H Σⱼ XⱼXⱼᵀ = (ΣXⱼ)(ΣXⱼ)ᵀ + Σ_{j<k}(Xⱼ−Xₖ)(Xⱼ−Xₖ)ᵀ`.
* `lagrange_gram`            — the same for the other-side Gram `XᵀX`.
* `fit_second_moment`        — `(1/H) Σⱼ (H mⱼ)(H mⱼ)ᵀ = H Σⱼ mⱼmⱼᵀ`.
* `per_iteration_ge_plain`   — the per-iteration statistic dominates `MMᵀ` (Loewner).
* `inv_antitone`             — `S ⪯ T` (both ≻ 0) ⇒ `T⁻¹ ⪯ S⁻¹`.
* `sq_le_sq_imp_le`          — `X, Y ≻ 0`, `X² ⪯ Y²` ⇒ `X ⪯ Y` (square root is operator monotone).
* `whitening_antitone`       — `S ⪯ T`, `P_S S P_S = I`, `P_T T P_T = I` (SPD) ⇒ `P_T ⪯ P_S`.
* `per_iteration_precond_le` — the per-iteration whitening preconditioner is `⪯` the plain one.
* `scaled_whitening`         — whitening `c S` is `c^{-1/2}` times whitening `S` (unique SPD).
* `ema_pieces_sum`           — per-piece linear EMAs sum to the EMA of the sum.
* `tied_gradient_sum`        — chain rule: the tied-weight gradient is the sum of per-copy partials.
* `iteration_axis_projection`— `Σⱼ Σₖ P_iter[j,k] P_in Gₖ P_out = P_in (Σₖ cₖGₖ) P_out`,
                               `c = P_iterᵀ𝟙` (`= P_iter 𝟙` when `P_iter` is symmetric).
* `summed_function_blind`    — a two-piece witness: equal sums, different fit statistics.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Data.Real.StarOrdered
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.Calculus.FDeriv.Pi
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Linear
import PsgdProofs.WhiteningGlobalMin

open Matrix Finset

set_option linter.unusedSectionVars false

namespace PsgdProofs.LoopedLagrange

variable {d k ι : Type*} [Fintype d] [Fintype k] [Fintype ι] [DecidableEq d]

/-! ## The Lagrange identity -/

/-- A symmetric double sum with zero diagonal is twice the sum over `j < k`. -/
theorem pair_sum_symm [LinearOrder ι] {M : Type*} [AddCommMonoid M] (f : ι → ι → M)
    (hsym : ∀ j k, f j k = f k j) (hdiag : ∀ j, f j j = 0) :
    ∑ j, ∑ k, f j k =
      2 • ∑ p ∈ (univ : Finset (ι × ι)).filter (fun p => p.1 < p.2), f p.1 p.2 := by
  rw [← Fintype.sum_prod_type' (f := f)]
  rw [← sum_filter_add_sum_filter_not (univ : Finset (ι × ι)) (fun p => p.1 < p.2)]
  rw [← sum_filter_add_sum_filter_not ((univ : Finset (ι × ι)).filter (fun p => ¬ p.1 < p.2))
    (fun p => p.2 < p.1)]
  have hz : ∑ p ∈ ((univ : Finset (ι × ι)).filter (fun p => ¬ p.1 < p.2)).filter
      (fun p => ¬ p.2 < p.1), f p.1 p.2 = 0 := by
    refine sum_eq_zero fun p hp => ?_
    simp only [mem_filter, mem_univ, true_and, not_lt] at hp
    have : p.1 = p.2 := le_antisymm hp.2 hp.1
    rw [this, hdiag]
  have hswap : ∑ p ∈ ((univ : Finset (ι × ι)).filter (fun p => ¬ p.1 < p.2)).filter
      (fun p => p.2 < p.1), f p.1 p.2 =
      ∑ p ∈ (univ : Finset (ι × ι)).filter (fun p => p.1 < p.2), f p.1 p.2 := by
    refine sum_nbij' Prod.swap Prod.swap ?_ ?_ ?_ ?_ ?_
    · intro p hp
      simp only [mem_filter, mem_univ, true_and, not_lt] at hp ⊢
      exact hp.2
    · intro p hp
      simp only [mem_filter, mem_univ, true_and, not_lt] at hp ⊢
      exact ⟨hp.le, hp⟩
    · intro p _; rfl
    · intro p _; rfl
    · intro p _; exact hsym _ _
  rw [hz, hswap, add_zero, two_nsmul]

/-- **Lagrange identity (outer-product form), general `H`.** -/
theorem lagrange_outer [LinearOrder ι] (X : ι → Matrix d k ℝ) :
    (Fintype.card ι : ℝ) • ∑ j, X j * (X j)ᵀ =
      (∑ j, X j) * (∑ j, X j)ᵀ +
        ∑ p ∈ (univ : Finset (ι × ι)).filter (fun p => p.1 < p.2),
          (X p.1 - X p.2) * (X p.1 - X p.2)ᵀ := by
  set D := ∑ j, ∑ l, (X j - X l) * (X j - X l)ᵀ with hD
  have h2 := pair_sum_symm (fun j l => (X j - X l) * (X j - X l)ᵀ)
    (fun j l => by
      show (X j - X l) * (X j - X l)ᵀ = (X l - X j) * (X l - X j)ᵀ
      rw [show X l - X j = -(X j - X l) by abel, transpose_neg, Matrix.neg_mul,
        Matrix.mul_neg, neg_neg])
    (fun j => by simp)
  simp only at h2
  have hexp : D = (2 : ℝ) • ((Fintype.card ι : ℝ) • ∑ j, X j * (X j)ᵀ -
      (∑ j, X j) * (∑ j, X j)ᵀ) := by
    rw [hD]
    simp only [transpose_sub, Matrix.sub_mul, Matrix.mul_sub, sum_sub_distrib,
      sum_const, card_univ, transpose_sum, Matrix.sum_mul, Matrix.mul_sum]
    rw [sum_comm (f := fun j l => X l * (X j)ᵀ)]
    simp only [← Nat.cast_smul_eq_nsmul ℝ, smul_sum]
    module
  rw [hD, h2] at hexp
  have : ∑ p ∈ (univ : Finset (ι × ι)).filter (fun p => p.1 < p.2),
      (X p.1 - X p.2) * (X p.1 - X p.2)ᵀ =
      (Fintype.card ι : ℝ) • ∑ j, X j * (X j)ᵀ - (∑ j, X j) * (∑ j, X j)ᵀ := by
    have h' := congrArg (fun A => (1 / 2 : ℝ) • A) hexp
    simp only [← Nat.cast_smul_eq_nsmul ℝ, smul_smul] at h'
    norm_num at h'
    exact h'
  rw [this]; abel

/-- The per-side Gram version, `XᵀX`, from `lagrange_outer` applied to the transposes. -/
theorem lagrange_gram [LinearOrder ι] [DecidableEq k] (X : ι → Matrix d k ℝ) :
    (Fintype.card ι : ℝ) • ∑ j, (X j)ᵀ * X j =
      (∑ j, X j)ᵀ * (∑ j, X j) +
        ∑ p ∈ (univ : Finset (ι × ι)).filter (fun p => p.1 < p.2),
          (X p.1 - X p.2)ᵀ * (X p.1 - X p.2) := by
  have h := lagrange_outer (fun j => (X j)ᵀ)
  simp only [transpose_transpose, ← transpose_sum, ← transpose_sub] at h
  exact h

/-- The fit's averaged second moment with samples `h_j = H m_j`. -/
theorem fit_second_moment [Nonempty ι] (m : ι → Matrix d k ℝ) :
    (1 / (Fintype.card ι : ℝ)) •
        ∑ j, ((Fintype.card ι : ℝ) • m j) * ((Fintype.card ι : ℝ) • m j)ᵀ =
      (Fintype.card ι : ℝ) • ∑ j, m j * (m j)ᵀ := by
  have hH : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp only [transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← smul_sum]
  congr 1
  field_simp

/-- **Loewner corollary.**  The per-iteration statistic `H Σ mⱼmⱼᵀ` dominates the plain
    statistic `m mᵀ` of the summed momentum. -/
theorem per_iteration_ge_plain [LinearOrder ι] (X : ι → Matrix d k ℝ) :
    ((Fintype.card ι : ℝ) • ∑ j, X j * (X j)ᵀ - (∑ j, X j) * (∑ j, X j)ᵀ).PosSemidef := by
  rw [lagrange_outer, add_sub_cancel_left]
  refine posSemidef_sum _ fun p _ => ?_
  have := posSemidef_self_mul_conjTranspose (X p.1 - X p.2)
  simpa [conjTranspose_eq_transpose_of_trivial] using this

/-! ## Operator monotonicity, elementary proofs -/

omit [Fintype k] in
lemma quad_symm (A : Matrix d d ℝ) (hA : Aᵀ = A) (u v : d → ℝ) :
    u ⬝ᵥ (A *ᵥ v) = v ⬝ᵥ (A *ᵥ u) := by
  rw [dotProduct_mulVec, dotProduct_comm, ← mulVec_transpose, hA]

omit [Fintype k] in
/-- Variational bound: `xᵀS⁻¹x ≥ 2xᵀy − yᵀSy` for `S ≻ 0`. -/
lemma inv_quad_ge (S : Matrix d d ℝ) (hS : S.PosDef) (x y : d → ℝ) :
    2 * (x ⬝ᵥ y) - y ⬝ᵥ (S *ᵥ y) ≤ x ⬝ᵥ (S⁻¹ *ᵥ x) := by
  have hdet : IsUnit S.det := (Matrix.isUnit_iff_isUnit_det S).mp hS.isUnit
  have hSt : Sᵀ = S := hS.isHermitian.eq
  set u := S⁻¹ *ᵥ x with hu
  have hSu : S *ᵥ u = x := by rw [hu, mulVec_mulVec, mul_nonsing_inv _ hdet, one_mulVec]
  have h0 := hS.posSemidef.dotProduct_mulVec_nonneg (y - u)
  simp only [star_trivial] at h0
  rw [mulVec_sub, hSu, dotProduct_sub, sub_dotProduct, sub_dotProduct] at h0
  have e1 : u ⬝ᵥ (S *ᵥ y) = y ⬝ᵥ x := by rw [quad_symm S hSt, hSu]
  have e2 : u ⬝ᵥ x = x ⬝ᵥ u := dotProduct_comm _ _
  rw [e1, e2, dotProduct_comm y x] at h0
  linarith

omit [Fintype k] in
/-- **Inversion is operator antitone:** `S ⪯ T` (both `≻ 0`) ⇒ `T⁻¹ ⪯ S⁻¹`. -/
theorem inv_antitone (S T : Matrix d d ℝ) (hS : S.PosDef) (hT : T.PosDef)
    (hST : (T - S).PosSemidef) : (S⁻¹ - T⁻¹).PosSemidef := by
  have hTdet : IsUnit T.det := (Matrix.isUnit_iff_isUnit_det T).mp hT.isUnit
  have hTt : Tᵀ = T := hT.isHermitian.eq
  have hSt : Sᵀ = S := hS.isHermitian.eq
  refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
  · have h1 : (S⁻¹)ᵀ = S⁻¹ := by rw [transpose_nonsing_inv, hSt]
    have h2 : (T⁻¹)ᵀ = T⁻¹ := by rw [transpose_nonsing_inv, hTt]
    unfold IsHermitian
    rw [conjTranspose_eq_transpose_of_trivial, transpose_sub, h1, h2]
  · simp only [star_trivial]
    set y := T⁻¹ *ᵥ x with hy
    have hTy : T *ᵥ y = x := by rw [hy, mulVec_mulVec, mul_nonsing_inv _ hTdet, one_mulVec]
    have hb := inv_quad_ge S hS x y
    have hd := hST.dotProduct_mulVec_nonneg y
    simp only [star_trivial, sub_mulVec, dotProduct_sub] at hd
    rw [hTy] at hd
    have hxy : x ⬝ᵥ y = x ⬝ᵥ (T⁻¹ *ᵥ x) := rfl
    rw [sub_mulVec, dotProduct_sub]
    have : y ⬝ᵥ x = x ⬝ᵥ y := dotProduct_comm _ _
    linarith

omit [Fintype k] in
/-- **The square root is operator monotone:** `X, Y ≻ 0` and `X² ⪯ Y²` give `X ⪯ Y`. -/
theorem sq_le_sq_imp_le (X Y : Matrix d d ℝ) (hX : X.PosDef) (hY : Y.PosDef)
    (h : (Y * Y - X * X).PosSemidef) : (Y - X).PosSemidef := by
  have hXt : Xᵀ = X := hX.isHermitian.eq
  have hYt : Yᵀ = Y := hY.isHermitian.eq
  have hA : (Y - X).IsHermitian := by
    unfold IsHermitian
    rw [conjTranspose_eq_transpose_of_trivial, transpose_sub, hXt, hYt]
  rw [hA.posSemidef_iff_eigenvalues_nonneg]
  intro j
  show 0 ≤ hA.eigenvalues j
  set v : d → ℝ := ⇑(hA.eigenvectorBasis j) with hv
  set μ := hA.eigenvalues j
  have hev : (Y - X) *ᵥ v = μ • v := hA.mulVec_eigenvectorBasis j
  have hv0 : v ≠ 0 := by
    intro h0
    have hne := (hA.eigenvectorBasis).orthonormal.ne_zero j
    apply hne
    ext i
    simpa [hv] using congrFun h0 i
  have hq := h.dotProduct_mulVec_nonneg v
  simp only [star_trivial] at hq
  -- (Y² − X²) = Y (Y − X) + (Y − X) X
  have hsplit : (Y * Y - X * X) *ᵥ v = Y *ᵥ ((Y - X) *ᵥ v) + (Y - X) *ᵥ (X *ᵥ v) := by
    rw [mulVec_mulVec, mulVec_mulVec, ← add_mulVec]
    congr 1
    simp only [Matrix.mul_sub, Matrix.sub_mul]; abel
  rw [hsplit, dotProduct_add, hev, quad_symm (Y - X) (by rw [transpose_sub, hXt, hYt]) v,
    hev, mulVec_smul] at hq
  simp only [dotProduct_smul, smul_eq_mul] at hq
  rw [dotProduct_comm (X *ᵥ v) v] at hq
  have hpX := hX.dotProduct_mulVec_pos hv0
  have hpY := hY.dotProduct_mulVec_pos hv0
  simp only [star_trivial] at hpX hpY
  by_contra hneg
  have hneg := lt_of_not_ge hneg
  nlinarith

omit [Fintype k] in
/-- **Whitening is operator antitone.**  If `S ⪯ T` and `P_S, P_T ≻ 0` whiten them
    (`P_S S P_S = I`, `P_T T P_T = I`), then `P_T ⪯ P_S`. -/
theorem whitening_antitone (S T PS PT : Matrix d d ℝ) (hPS : PS.PosDef) (hPT : PT.PosDef)
    (hwS : PS * S * PS = 1) (hwT : PT * T * PT = 1) (hST : (T - S).PosSemidef) :
    (PS - PT).PosSemidef := by
  have dS : IsUnit PS.det := (Matrix.isUnit_iff_isUnit_det PS).mp hPS.isUnit
  have dT : IsUnit PT.det := (Matrix.isUnit_iff_isUnit_det PT).mp hPT.isUnit
  have eS : S = PS⁻¹ * PS⁻¹ := by
    have := congrArg (fun A => PS⁻¹ * A * PS⁻¹) hwS
    simp only [Matrix.mul_one] at this
    rw [← this, ← Matrix.mul_assoc, ← Matrix.mul_assoc, nonsing_inv_mul _ dS, Matrix.one_mul,
      Matrix.mul_assoc, mul_nonsing_inv _ dS, Matrix.mul_one]
  have eT : T = PT⁻¹ * PT⁻¹ := by
    have := congrArg (fun A => PT⁻¹ * A * PT⁻¹) hwT
    simp only [Matrix.mul_one] at this
    rw [← this, ← Matrix.mul_assoc, ← Matrix.mul_assoc, nonsing_inv_mul _ dT, Matrix.one_mul,
      Matrix.mul_assoc, mul_nonsing_inv _ dT, Matrix.mul_one]
  have hle : (PT⁻¹ - PS⁻¹).PosSemidef :=
    sq_le_sq_imp_le PS⁻¹ PT⁻¹ hPS.inv hPT.inv (by rw [← eS, ← eT]; exact hST)
  have := inv_antitone PS⁻¹ PT⁻¹ hPS.inv hPT.inv hle
  rwa [Matrix.nonsing_inv_nonsing_inv _ dS, Matrix.nonsing_inv_nonsing_inv _ dT] at this

/-- **The per-iteration preconditioner is at most the plain one (dense `P`).**  If
    `P_plain` whitens `M Mᵀ` and `P_iter` whitens `H Σ mⱼmⱼᵀ` (both SPD), then
    `P_iter ⪯ P_plain`. -/
theorem per_iteration_precond_le [LinearOrder ι] (m : ι → Matrix d k ℝ)
    (Pplain Piter : Matrix d d ℝ) (hp : Pplain.PosDef) (hi : Piter.PosDef)
    (hwp : Pplain * ((∑ j, m j) * (∑ j, m j)ᵀ) * Pplain = 1)
    (hwi : Piter * ((Fintype.card ι : ℝ) • ∑ j, m j * (m j)ᵀ) * Piter = 1) :
    (Pplain - Piter).PosSemidef :=
  whitening_antitone _ _ Pplain Piter hp hi hwp hwi (per_iteration_ge_plain m)

omit [Fintype k] in
/-- **Uniform shrink.**  If `P ≻ 0` whitens `S`, then for `c > 0` the unique SPD whitener
    of `c S` is `c^{-1/2} P` (so doubling the second moment shrinks `P` by `2^{-1/2}`). -/
theorem scaled_whitening (S P P' : Matrix d d ℝ) (c : ℝ) (hc : 0 < c) (hP : P.PosDef)
    (hP' : P'.PosDef) (hw : P * S * P = 1) (hw' : P' * (c • S) * P' = 1) :
    P' = (Real.sqrt c)⁻¹ • P := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  have dP : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
  have hPt : Pᵀ = P := hP.isHermitian.eq
  have hcand : ((Real.sqrt c)⁻¹ • P).PosDef := hP.smul (inv_pos.mpr hs)
  have hwc : ((Real.sqrt c)⁻¹ • P) * (c • S) * ((Real.sqrt c)⁻¹ • P) = 1 := by
    simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul, hw]
    have : (Real.sqrt c)⁻¹ * (c * (Real.sqrt c)⁻¹) = 1 := by
      have := Real.mul_self_sqrt hc.le
      field_simp; linarith
    rw [this, one_smul]
  -- `c S = B Bᵀ` with `B = √c P⁻¹`
  have eS : S = P⁻¹ * P⁻¹ := by
    have := congrArg (fun A => P⁻¹ * A * P⁻¹) hw
    simp only [Matrix.mul_one] at this
    rw [← this, ← Matrix.mul_assoc, ← Matrix.mul_assoc, nonsing_inv_mul _ dP, Matrix.one_mul,
      Matrix.mul_assoc, mul_nonsing_inv _ dP, Matrix.mul_one]
  have hB : c • S = (Real.sqrt c • P⁻¹) * (Real.sqrt c • P⁻¹)ᵀ := by
    rw [transpose_smul, transpose_nonsing_inv, hPt, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      Real.mul_self_sqrt hc.le, eS]
  have hdetc : IsUnit (c • S).det := by
    rw [eS, Matrix.det_smul, Matrix.det_mul]
    have : IsUnit (P⁻¹).det := (Matrix.isUnit_nonsing_inv_det P dP)
    exact (IsUnit.mk0 _ (pow_ne_zero _ hc.ne')).mul (this.mul this)
  exact PsgdProofs.WhiteningGlobalMin.targeted_corner_unique P' _ (c • S) 1
    (Real.sqrt c • P⁻¹) hB hdetc hP' hcand hw' hwc

/-! ## Bookkeeping facts of §2 -/

/-- **Per-piece EMAs sum to the EMA.**  With the same linear EMA on every piece and on the
    summed gradient, and matching initial states, `Σⱼ mⱼ(t) = m(t)` for all `t`. -/
theorem ema_pieces_sum {V : Type*} [AddCommGroup V] [Module ℝ V] (β : ℝ)
    (g : ℕ → ι → V) (mj : ℕ → ι → V) (m : ℕ → V)
    (hj : ∀ t j, mj (t + 1) j = β • mj t j + (1 - β) • g t j)
    (hm : ∀ t, m (t + 1) = β • m t + (1 - β) • ∑ j, g t j)
    (h0 : ∑ j, mj 0 j = m 0) : ∀ t, ∑ j, mj t j = m t := by
  intro t
  induction t with
  | zero => exact h0
  | succ t ih =>
    simp only [hj, hm, sum_add_distrib, ← smul_sum, ih]

/-- **Tied weights.**  If `θ ↦ F(θ, …, θ)` ties `H` private copies, its derivative is the
    sum of the per-copy partial derivatives `gⱼ = ∂F/∂θ⁽ʲ⁾`. -/
theorem tied_gradient_sum [DecidableEq ι] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (F : (ι → E) → ℝ) (F' : (ι → E) →L[ℝ] ℝ) (θ : E) (hF : HasFDerivAt F F' (fun _ => θ)) :
    ∃ f' : E →L[ℝ] ℝ, HasFDerivAt (fun x => F (fun _ => x)) f' θ ∧
      ∀ v, f' v = ∑ j, F' (Pi.single j v) := by
  let Δ : E →L[ℝ] (ι → E) := ContinuousLinearMap.pi fun _ => ContinuousLinearMap.id ℝ E
  refine ⟨F'.comp Δ, hF.comp θ Δ.hasFDerivAt, fun v => ?_⟩
  have : Δ v = ∑ j, Pi.single j v := by
    ext i; simp [Δ, Finset.sum_apply, Pi.single_apply]
  rw [ContinuousLinearMap.comp_apply, this, map_sum]

/-- **Iteration axis, projected back onto the tied weights.**  Applying
    `P_iter ⊗ P_in ⊗ P_out` to the stacked pieces and summing over the copies gives
    `P_in (Σₖ cₖ Gₖ) P_out` with `cₖ = Σⱼ P_iter[j,k] = (P_iterᵀ 𝟙)ₖ`. -/
theorem iteration_axis_projection {a b : Type*} [Fintype a] [Fintype b]
    (Pit : Matrix ι ι ℝ) (Pin : Matrix d d ℝ) (Pout : Matrix b b ℝ) (G : ι → Matrix d b ℝ) :
    ∑ j, ∑ l, Pit j l • (Pin * G l * Pout) =
      Pin * (∑ l, (Pitᵀ *ᵥ (fun _ => (1 : ℝ))) l • G l) * Pout := by
  rw [Matrix.mul_sum, Matrix.sum_mul, sum_comm]
  refine sum_congr rfl fun l _ => ?_
  rw [← sum_smul]
  simp only [mulVec, dotProduct, transpose_apply, mul_one, Matrix.mul_smul, Matrix.smul_mul]

/-- With `P_iter` symmetric the weights are `c = P_iter 𝟙`, as the post writes. -/
theorem iteration_weights_symm (Pit : Matrix ι ι ℝ) (h : Pitᵀ = Pit) :
    Pitᵀ *ᵥ (fun _ => (1 : ℝ)) = Pit *ᵥ (fun _ => (1 : ℝ)) := by rw [h]

/-- **A fixed function of the summed gradient cannot see the disagreement term.**
    Two-piece witness (`1×1`): pieces `(1,1)` and `(2,0)` have the same sum, so any
    `f(Σ mⱼ)` agrees on them, but the per-iteration statistics `H Σ mⱼ²` are 4 and 8. -/
theorem summed_function_blind {β : Type*} (f : ℝ → β) :
    f ((1 : ℝ) + 1) = f (2 + 0) ∧ (2 : ℝ) * (1 ^ 2 + 1 ^ 2) ≠ 2 * (2 ^ 2 + 0 ^ 2) := by
  constructor
  · norm_num
  · norm_num

end PsgdProofs.LoopedLagrange
