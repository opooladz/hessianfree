/-
# Whitening up to a rotation: the catalogue algebra (whitening-up-to-a-rotation)

General `d × d` real matrices, no commutation assumptions unless stated.

* `whitening_is_gauge`        — Kessy et al.: `W C Wᵀ = I`, `C = S S` (`S` symmetric invertible)
                                ⇒ `R = W S` is orthogonal and `W = R S⁻¹`; conversely.
* `whitening_iff_gram`        — for square `W`, `W C Wᵀ = I ⇔ Wᵀ W = C⁻¹` (`C` invertible).
* `whitened_step_is_rotation` — `W g = R (S⁻¹ g)`: every whitening of `g` rotates PSGD's step.
* `polar_form`                — `QᵀQ = P = S S` ⇒ `R = Q S⁻¹` orthogonal and `Q = R S`.
* `minimiser_orbit`           — `QᵀQ = K K` iff `Q = R K` for some orthogonal `R`.
* `factor_frame`              — `Q = R S` ⇒ `W = Q S = R (S S)` and `WᵀW = (SS)(SS)`.
* `trace_rot_le`              — `M ⪰ 0`, `R` orthogonal ⇒ `tr(RM) ≤ tr M`;
                                for `M ≻ 0` equality iff `R = I` (ZCA is the trace maximiser).
* `procrustes_min`            — `‖UQ − I‖_F² ≥ ‖RᵀQ − I‖_F²` over orthogonal `U`, equality iff
                                `U = Rᵀ`, and `RᵀQ = S ≻ 0` (the Procrustes step's target is ZCA).
* `diag_in_basis_criterion`   — `c(V D Vᵀ) = Σᵢ (δᵢ aᵢ + 1/δᵢ)`, `a = diag(VᵀCV)`.
* `diag_in_basis_opt`         — per-coordinate optimum `δᵢ = aᵢ^{-1/2}`, value `2Σ√aᵢ`.
* `pca_basis_minimises`       — `Σ√aᵢ ≥ tr C^{1/2}` for every orthogonal `V`, with equality iff
                                `VᵀCV` is diagonal (replaces the Schur–Horn argument).
* `two_sided_transform`, `kron_vec_two_sided`, `two_sided_gradient`
                              — `W' = U W Tᵀ`, `x' = T x` ⇒ `W'x' = U W x`; the gradient moves as
                                `G ↦ U G Tᵀ`, which is `U ⊗ T` on the row-major `vec G`.
* `equivariant_rule_invariant`, `norm_clip_equivariant`
                              — rotation-equivariant rules leave the step gauge-invariant;
                                global norm clipping is equivariant.
* `fourth_eq_one_iff`, `total_kurtosis_eq_iff` — the ICA (upper) kurtosis bound is attained
                                only when every column of the mixing has one nonzero entry.
* `cca_isotropic`             — `H = U diag(λ) Uᵀ`, `C_hh = HHᵀ + σ²I`: the whitened
                                cross-covariance is `U diag(λᵢ/√(λᵢ²+σ²)) Uᵀ`.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Order
import Mathlib.Data.Real.StarOrdered
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import PsgdProofs.WhiteningGlobalMin
import PsgdProofs.KLSoapMoments
import PsgdProofs.SPDSquareRoot
import PsgdProofs.WhiteningGauge

open Matrix Finset Kronecker

set_option linter.unusedSectionVars false

namespace PsgdProofs.GaugeCatalogue

variable {d : Type*} [Fintype d] [DecidableEq d]

/-! ## Helpers -/

lemma diag_inv (δ : d → ℝ) (hδ : ∀ i, δ i ≠ 0) :
    (diagonal δ)⁻¹ = diagonal (fun i => (δ i)⁻¹) := by
  apply inv_eq_right_inv
  rw [diagonal_mul_diagonal, ← diagonal_one]
  congr 1; ext i; exact mul_inv_cancel₀ (hδ i)

lemma mulVec_inj_of_left_inv (A B : Matrix d d ℝ) (h : B * A = 1) :
    Function.Injective A.mulVec := by
  intro x y hxy
  have := congrArg (fun v => B *ᵥ v) hxy
  simp only [mulVec_mulVec, h, one_mulVec] at this
  exact this

/-! ## Every whitening is a gauge -/

/-- **Kessy et al. (2018), Lemma.**  If `W C Wᵀ = I` and `C = S S` with `S` symmetric and
    invertible, then `R = W S` is orthogonal and `W = R S⁻¹`. -/
theorem whitening_is_gauge (W C S : Matrix d d ℝ) (hS : Sᵀ = S) (hSu : IsUnit S.det)
    (hC : C = S * S) (hW : W * C * Wᵀ = 1) :
    (W * S)ᵀ * (W * S) = 1 ∧ (W * S) * (W * S)ᵀ = 1 ∧ W = (W * S) * S⁻¹ := by
  have h1 : (W * S) * (W * S)ᵀ = 1 := by
    rw [transpose_mul, hS, ← hW, hC]; simp only [Matrix.mul_assoc]
  refine ⟨mul_eq_one_comm.mp h1, h1, ?_⟩
  rw [Matrix.mul_assoc, mul_nonsing_inv _ hSu, Matrix.mul_one]

/-- Conversely every `R S⁻¹` with `R` orthogonal whitens `C = S S`. -/
theorem gauge_is_whitening (R C S : Matrix d d ℝ) (hS : Sᵀ = S) (hSu : IsUnit S.det)
    (hC : C = S * S) (hR : R * Rᵀ = 1) : (R * S⁻¹) * C * (R * S⁻¹)ᵀ = 1 := by
  have hSi : (S⁻¹)ᵀ = S⁻¹ := by rw [transpose_nonsing_inv, hS]
  rw [transpose_mul, hSi, hC]
  calc R * S⁻¹ * (S * S) * (S⁻¹ * Rᵀ) = R * ((S⁻¹ * S) * (S * S⁻¹)) * Rᵀ := by
        simp only [Matrix.mul_assoc]
    _ = 1 := by rw [nonsing_inv_mul _ hSu, mul_nonsing_inv _ hSu, Matrix.mul_one,
        Matrix.mul_one, hR]

/-- For square `W` and invertible `C`: `W C Wᵀ = I ⇔ Wᵀ W = C⁻¹`. -/
theorem whitening_iff_gram (W C : Matrix d d ℝ) (hC : IsUnit C.det) :
    W * C * Wᵀ = 1 ↔ Wᵀ * W = C⁻¹ := by
  constructor
  · intro h
    -- `W (C Wᵀ) = 1` makes `C Wᵀ` a two-sided inverse of `W`
    have h2 : (C * Wᵀ) * W = 1 := mul_eq_one_comm.mp (by rw [← Matrix.mul_assoc]; exact h)
    have h3 : C * (Wᵀ * W) = 1 := by rw [← Matrix.mul_assoc]; exact h2
    have := congrArg (fun A => C⁻¹ * A) h3
    simp only [← Matrix.mul_assoc, nonsing_inv_mul _ hC, Matrix.one_mul, Matrix.mul_one] at this
    exact this
  · intro h
    have h3 : C * (Wᵀ * W) = 1 := by rw [h, mul_nonsing_inv _ hC]
    have h2 : (C * Wᵀ) * W = 1 := by rw [Matrix.mul_assoc]; exact h3
    rw [Matrix.mul_assoc]; exact mul_eq_one_comm.mp h2

/-- Every whitening of the gradient is a rotation of PSGD's step `P g`, `P = S⁻¹`. -/
theorem whitened_step_is_rotation (W S : Matrix d d ℝ) (hSu : IsUnit S.det) (g : d → ℝ) :
    W *ᵥ g = (W * S) *ᵥ (S⁻¹ *ᵥ g) := by
  rw [mulVec_mulVec, Matrix.mul_assoc, mul_nonsing_inv _ hSu, Matrix.mul_one]

/-! ## Polar form and the orbit of minimisers -/

/-- **Polar form.**  If `QᵀQ = S S` with `S` symmetric invertible, then `R = Q S⁻¹` is
    orthogonal and `Q = R S`. -/
theorem polar_form (Q S : Matrix d d ℝ) (hS : Sᵀ = S) (hSu : IsUnit S.det)
    (hQ : Qᵀ * Q = S * S) :
    (Q * S⁻¹)ᵀ * (Q * S⁻¹) = 1 ∧ Q = (Q * S⁻¹) * S := by
  have hSi : (S⁻¹)ᵀ = S⁻¹ := by rw [transpose_nonsing_inv, hS]
  refine ⟨?_, ?_⟩
  · rw [transpose_mul, hSi]
    calc S⁻¹ * Qᵀ * (Q * S⁻¹) = S⁻¹ * (Qᵀ * Q) * S⁻¹ := by simp only [Matrix.mul_assoc]
      _ = (S⁻¹ * S) * (S * S⁻¹) := by rw [hQ]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [nonsing_inv_mul _ hSu, mul_nonsing_inv _ hSu, Matrix.mul_one]
  · rw [Matrix.mul_assoc, nonsing_inv_mul _ hSu, Matrix.mul_one]

/-- **The criterion's minimisers in `Q` form one orbit.**  With `K` symmetric invertible
    (`K = C^{-1/4}`, `P⋆ = K K`): `QᵀQ = P⋆` iff `Q = R K` for an orthogonal `R`. -/
theorem minimiser_orbit (Q K : Matrix d d ℝ) (hK : Kᵀ = K) (hKu : IsUnit K.det) :
    Qᵀ * Q = K * K ↔ ∃ R : Matrix d d ℝ, Rᵀ * R = 1 ∧ Q = R * K := by
  constructor
  · intro h
    obtain ⟨h1, h2⟩ := polar_form Q K hK hKu h
    exact ⟨_, h1, h2⟩
  · rintro ⟨R, hR, rfl⟩
    rw [transpose_mul, hK, Matrix.mul_assoc, ← Matrix.mul_assoc Rᵀ, hR, Matrix.one_mul]

/-- **The factor's gauge is the step's frame.**  For `Q = R S` (`S` symmetric, `P = S S`),
    `W = Q S = R P` and `Wᵀ W = P P`; if `P C P = I` with `P` invertible, `P P = C⁻¹`. -/
theorem factor_frame (R S C : Matrix d d ℝ) (hS : Sᵀ = S) (hR : Rᵀ * R = 1)
    (hPu : IsUnit (S * S).det) (hW : (S * S) * C * (S * S) = 1) :
    R * S * S = R * (S * S) ∧
      (R * S * S)ᵀ * (R * S * S) = (S * S) * (S * S) ∧ (S * S) * (S * S) = C⁻¹ := by
  refine ⟨Matrix.mul_assoc _ _ _, ?_, ?_⟩
  · rw [Matrix.mul_assoc, transpose_mul, transpose_mul, hS, Matrix.mul_assoc,
      ← Matrix.mul_assoc Rᵀ R, hR, Matrix.one_mul, Matrix.mul_assoc]
  · set P := S * S with hP
    have hCP : C * (P * P) = 1 := by
      have e : C * (P * P) = P⁻¹ * (P * C * P) * P := by
        rw [show P⁻¹ * (P * C * P) * P = (P⁻¹ * P) * C * (P * P) by
          simp only [Matrix.mul_assoc], nonsing_inv_mul _ hPu, Matrix.one_mul]
      rw [e, hW, Matrix.mul_one, nonsing_inv_mul _ hPu]
    exact (inv_eq_right_inv hCP).symm

/-! ## ZCA maximises the trace: Procrustes, Kessy's ZCA criterion and `tr W` -/

/-- **`tr(RM) ≤ tr M`** for orthogonal `R` and `M ⪰ 0`, via
    `tr M − tr(RM) = ½ tr((I−R) M (I−R)ᵀ)`; for `M ≻ 0` equality forces `R = I`. -/
theorem trace_rot_le (R M : Matrix d d ℝ) (hR : Rᵀ * R = 1) (hM : M.PosSemidef) :
    trace (R * M) ≤ trace M ∧ (M.PosDef → (trace (R * M) = trace M ↔ R = 1)) := by
  have hMt : Mᵀ = M := hM.isHermitian.eq
  set X := (1 - R)ᵀ with hX
  have key : trace (Xᵀ * M * X) = 2 * (trace M - trace (R * M)) := by
    rw [hX, transpose_transpose, transpose_sub, transpose_one]
    have e : (1 - R) * M * (1 - Rᵀ) = M - R * M - M * Rᵀ + R * M * Rᵀ := by
      simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]; abel
    have t1 : trace (M * Rᵀ) = trace (R * M) := by
      rw [← trace_transpose, transpose_mul, transpose_transpose, hMt]
    have t2 : trace (R * M * Rᵀ) = trace M := by
      rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, hR, Matrix.one_mul]
    rw [e, trace_add, trace_sub, trace_sub, t1, t2]; ring
  have hnn := PsgdProofs.WhiteningGlobalMin.trace_conj_nonneg M hM X
  refine ⟨by linarith, fun hpd => ⟨fun heq => ?_, fun h1 => by rw [h1, Matrix.one_mul]⟩⟩
  have h0 : trace (Xᵀ * M * X) = 0 := by rw [key, heq, sub_self, mul_zero]
  have := PsgdProofs.WhiteningGlobalMin.trace_conj_eq_zero M hpd X h0
  rw [hX] at this
  have := congrArg transpose this
  rw [transpose_transpose, transpose_zero] at this
  exact (sub_eq_zero.mp this).symm

/-- Squared Frobenius distance `‖A − I‖_F² = tr((A − I)ᵀ(A − I))`. -/
noncomputable def frobDistSq (A : Matrix d d ℝ) : ℝ := trace ((A - 1)ᵀ * (A - 1))

/-- **Procrustes.**  With `Q = R S` (`R` orthogonal, `S ≻ 0`): over orthogonal `U`,
    `‖UQ − I‖_F² ≥ ‖RᵀQ − I‖_F²` with equality iff `U = Rᵀ`, and `RᵀQ = S`. -/
theorem procrustes_min (Q R S U : Matrix d d ℝ) (hR : Rᵀ * R = 1) (hS : S.PosDef)
    (hQ : Q = R * S) (hU : Uᵀ * U = 1) :
    frobDistSq (Rᵀ * Q) ≤ frobDistSq (U * Q) ∧
      (frobDistSq (U * Q) = frobDistSq (Rᵀ * Q) ↔ U = Rᵀ) ∧ Rᵀ * Q = S := by
  have hRQ : Rᵀ * Q = S := by rw [hQ, ← Matrix.mul_assoc, hR, Matrix.one_mul]
  have hR' : R * Rᵀ = 1 := mul_eq_one_comm.mp hR
  have hSt : Sᵀ = S := hS.isHermitian.eq
  -- `‖VQ − I‖² = tr(QᵀQ) − 2 tr(VQ) + tr I` for orthogonal `V`
  have expand : ∀ V : Matrix d d ℝ, Vᵀ * V = 1 →
      frobDistSq (V * Q) = trace (Qᵀ * Q) - 2 * trace (V * Q) + trace (1 : Matrix d d ℝ) := by
    intro V hV
    unfold frobDistSq
    rw [transpose_sub, transpose_one, transpose_mul]
    have e : (Qᵀ * Vᵀ - 1) * (V * Q - 1) = Qᵀ * (Vᵀ * V) * Q - Qᵀ * Vᵀ - V * Q + 1 := by
      simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
        Matrix.mul_assoc]; abel
    have t : trace (Qᵀ * Vᵀ) = trace (V * Q) := by
      rw [← trace_transpose, transpose_mul, transpose_transpose, transpose_transpose]
    rw [e, hV, Matrix.mul_one, trace_add, trace_sub, trace_sub, t]; ring
  have hRtR : (Rᵀ)ᵀ * Rᵀ = 1 := by rw [transpose_transpose]; exact hR'
  rw [expand U hU, expand Rᵀ hRtR, hRQ]
  have hUR : (U * R)ᵀ * (U * R) = 1 := by
    rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Uᵀ, hU, Matrix.one_mul, hR]
  have tr := trace_rot_le (U * R) S hUR hS.posSemidef
  have hUQ : U * Q = (U * R) * S := by rw [hQ, Matrix.mul_assoc]
  rw [hUQ]
  refine ⟨by linarith [tr.1], ⟨fun h => ?_, fun h => by rw [h, hR, Matrix.one_mul]⟩, rfl⟩
  have : trace (U * R * S) = trace S := by linarith
  have h1 := (tr.2 hS).mp this
  have := congrArg (fun A => A * Rᵀ) h1
  simp only [Matrix.mul_assoc, hR', Matrix.mul_one, Matrix.one_mul] at this
  exact this

/-! ## SOAP's placement: Li's criterion restricted to "diagonal in basis `V`" -/

/-- **Decoupling.**  For orthogonal `V` and `δ > 0`,
    `tr(V diag(δ) Vᵀ C) + tr((V diag(δ) Vᵀ)⁻¹) = Σᵢ (δᵢ aᵢ + 1/δᵢ)`, `aᵢ = (VᵀCV)ᵢᵢ`. -/
theorem diag_in_basis_criterion (V C : Matrix d d ℝ) (δ : d → ℝ) (hV : Vᵀ * V = 1)
    (hδ : ∀ i, δ i ≠ 0) :
    trace (V * diagonal δ * Vᵀ * C) + trace ((V * diagonal δ * Vᵀ)⁻¹) =
      ∑ i, (δ i * (Vᵀ * C * V) i i + 1 / δ i) := by
  have hdu : IsUnit (diagonal δ).det := by
    rw [det_diagonal]; exact (IsUnit.mk0 _ (prod_ne_zero_iff.mpr fun i _ => hδ i))
  rw [PsgdProofs.KLSoapMoments.conj_inv _ V hV hdu, diag_inv δ hδ]
  have t1 : trace (V * diagonal δ * Vᵀ * C) = trace (diagonal δ * (Vᵀ * C * V)) := by
    rw [Matrix.mul_assoc, Matrix.mul_assoc, Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  have t2 : trace (V * diagonal (fun i => (δ i)⁻¹) * Vᵀ) =
      trace (diagonal (fun i => (δ i)⁻¹)) := by
    rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, hV, Matrix.one_mul]
  rw [t1, t2]
  simp only [trace, Matrix.diag, diagonal_mul, diagonal_apply_eq]
  rw [← sum_add_distrib]
  simp [one_div]

/-- Per-coordinate optimum: `δ a + 1/δ ≥ 2√a` for `δ > 0`, with equality iff `δ = a^{-1/2}`. -/
theorem diag_in_basis_opt (a δ : ℝ) (ha : 0 < a) (hδ : 0 < δ) :
    2 * Real.sqrt a ≤ δ * a + 1 / δ ∧
      (δ * a + 1 / δ = 2 * Real.sqrt a ↔ δ = 1 / Real.sqrt a) := by
  have hs : 0 < Real.sqrt a := Real.sqrt_pos.mpr ha
  have hsq : Real.sqrt a * Real.sqrt a = a := Real.mul_self_sqrt ha.le
  generalize Real.sqrt a = s at hs hsq ⊢
  subst hsq
  have key : δ * (s * s) + 1 / δ - 2 * s = (δ * s - 1) ^ 2 / δ := by
    field_simp; ring
  have hnn : 0 ≤ (δ * s - 1) ^ 2 / δ := div_nonneg (sq_nonneg _) hδ.le
  refine ⟨by linarith, ⟨fun h => ?_, fun h => ?_⟩⟩
  · have h0 : (δ * s - 1) ^ 2 / δ = 0 := by linarith
    rcases div_eq_zero_iff.mp h0 with h1 | h1
    · have := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h1
      field_simp; linarith
    · exact absurd h1 hδ.ne'
  · have : (δ * s - 1) ^ 2 / δ = 0 := by
      rw [h]; field_simp; ring
    linarith

open scoped MatrixOrder in
/-- **The PCA basis minimises the restricted criterion (no Schur–Horn needed).**  Let
    `S ≻ 0`, `C = S S`, `V` orthogonal and `aᵢ = (VᵀCV)ᵢᵢ`.  Then `Σᵢ √aᵢ ≥ tr S`
    (`= tr C^{1/2}`), with equality iff `VᵀCV` is diagonal. -/
theorem pca_basis_minimises (S C V : Matrix d d ℝ) (hS : S.PosDef) (hC : C = S * S)
    (hV : Vᵀ * V = 1) :
    trace S ≤ ∑ i, Real.sqrt ((Vᵀ * C * V) i i) ∧
      (∑ i, Real.sqrt ((Vᵀ * C * V) i i) = trace S ↔
        Vᵀ * C * V = diagonal (fun i => (Vᵀ * C * V) i i)) := by
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.mp hV
  have hSt : Sᵀ = S := hS.isHermitian.eq
  set a : d → ℝ := fun i => (Vᵀ * C * V) i i with ha_def
  -- `VᵀCV = (SV)ᵀ(SV) ≻ 0`
  have hSdet : IsUnit S.det := (Matrix.isUnit_iff_isUnit_det S).mp hS.isUnit
  have hpd : (Vᵀ * C * V).PosDef := by
    have hCpd : C.PosDef := by
      have := (PosDef.one (n := d) (R := ℝ)).conjTranspose_mul_mul_same (B := S)
        (mulVec_inj_of_left_inv S S⁻¹ (nonsing_inv_mul _ hSdet))
      rw [conjTranspose_eq_transpose_of_trivial, hSt, Matrix.mul_one] at this
      rw [hC]; exact this
    have := hCpd.conjTranspose_mul_mul_same (B := V) (mulVec_inj_of_left_inv V Vᵀ hV)
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  have ha : ∀ i, 0 < a i := fun i => hpd.diag_pos
  set δ : d → ℝ := fun i => 1 / Real.sqrt (a i) with hδ_def
  have hδ : ∀ i, 0 < δ i := fun i => one_div_pos.mpr (Real.sqrt_pos.mpr (ha i))
  set P := V * diagonal δ * Vᵀ with hP_def
  have hPpd : P.PosDef := by
    have hd : (diagonal δ).PosDef := PosDef.diagonal (fun i => hδ i)
    have := hd.conjTranspose_mul_mul_same (B := Vᵀ)
      (mulVec_inj_of_left_inv Vᵀ V hV')
    rwa [conjTranspose_eq_transpose_of_trivial, transpose_transpose] at this
  have hcrit := diag_in_basis_criterion V C δ hV (fun i => (hδ i).ne')
  have hval : ∑ i, (δ i * a i + 1 / δ i) = 2 * ∑ i, Real.sqrt (a i) := by
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    have := (diag_in_basis_opt (a i) (δ i) (ha i) (hδ i)).2.mpr rfl
    exact this
  have hgm := PsgdProofs.WhiteningGlobalMin.whitening_global_min P C S hPpd hSt hC
  have hPC : trace (P * C) + trace P⁻¹ = 2 * ∑ i, Real.sqrt (a i) := by
    rw [hP_def, hcrit]; exact hval
  rw [hPC] at hgm
  refine ⟨by linarith [hgm.1], ⟨fun heq => ?_, fun hdiag => ?_⟩⟩
  · -- equality ⇒ `S = P⁻¹ = V diag(√a) Vᵀ` ⇒ `VᵀCV = diag(a)`
    have hSP : S = P⁻¹ := hgm.2.mp (congrArg (fun x => 2 * x) heq)
    have hdu : IsUnit (diagonal δ).det := by
      rw [det_diagonal]; exact IsUnit.mk0 _ (prod_ne_zero_iff.mpr fun i _ => (hδ i).ne')
    have hPinv : P⁻¹ = V * diagonal (fun i => Real.sqrt (a i)) * Vᵀ := by
      rw [hP_def, PsgdProofs.KLSoapMoments.conj_inv _ V hV hdu, diag_inv δ (fun i => (hδ i).ne')]
      congr 2
      refine diagonal_eq_diagonal_iff.mpr fun i => ?_; simp [hδ_def]
    show Vᵀ * C * V = diagonal a
    rw [hC, hSP, hPinv]
    have e : Vᵀ * (V * diagonal (fun i => Real.sqrt (a i)) * Vᵀ *
        (V * diagonal (fun i => Real.sqrt (a i)) * Vᵀ)) * V =
        (Vᵀ * V) * diagonal (fun i => Real.sqrt (a i)) * (Vᵀ * V) *
          diagonal (fun i => Real.sqrt (a i)) * (Vᵀ * V) := by
      simp only [Matrix.mul_assoc]
    rw [e, hV, Matrix.one_mul, Matrix.mul_one, Matrix.mul_one, diagonal_mul_diagonal]
    refine diagonal_eq_diagonal_iff.mpr fun i => ?_
    exact Real.mul_self_sqrt (ha i).le
  · -- `VᵀCV = diag(a)` ⇒ `S' = V diag(√a) Vᵀ` is a PSD square root of `C`, hence `= S`
    set S' := V * diagonal (fun i => Real.sqrt (a i)) * Vᵀ with hS'_def
    have hS'sq : S' * S' = C := by
      have hCV : C = V * (Vᵀ * C * V) * Vᵀ := by
        simp only [← Matrix.mul_assoc, hV', Matrix.one_mul]
        rw [Matrix.mul_assoc, hV', Matrix.mul_one]
      rw [hCV, hdiag, hS'_def]
      have e : V * diagonal (fun i => Real.sqrt (a i)) * Vᵀ *
          (V * diagonal (fun i => Real.sqrt (a i)) * Vᵀ) =
          V * (diagonal (fun i => Real.sqrt (a i)) * (Vᵀ * V) *
            diagonal (fun i => Real.sqrt (a i))) * Vᵀ := by simp only [Matrix.mul_assoc]
      rw [e, hV, Matrix.mul_one, diagonal_mul_diagonal]
      congr 2; refine diagonal_eq_diagonal_iff.mpr fun i => ?_
      exact Real.mul_self_sqrt (ha i).le
    have hS'psd : S'.PosSemidef := by
      have hd : (diagonal (fun i => Real.sqrt (a i))).PosSemidef :=
        PosSemidef.diagonal (fun i => Real.sqrt_nonneg _)
      have := hd.mul_mul_conjTranspose_same V
      simpa [conjTranspose_eq_transpose_of_trivial, hS'_def, Matrix.mul_assoc] using this
    have hCpsd : C.PosSemidef := by
      rw [← hS'sq]
      have := hS'psd.mul_mul_conjTranspose_same S'
      have hS't : S'ᵀ = S' := hS'psd.isHermitian.eq
      have h1 := posSemidef_self_mul_conjTranspose S'
      simpa [conjTranspose_eq_transpose_of_trivial, hS't] using h1
    have huniq : S = S' := by
      exact sqrt_unique (n := d) C S S'
        (nonneg_iff_posSemidef.mpr hS.posSemidef) (nonneg_iff_posSemidef.mpr hS'psd)
        (nonneg_iff_posSemidef.mpr hCpsd) hC.symm hS'sq
    -- `tr S' = Σ √aᵢ`
    rw [huniq, hS'_def, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hV, Matrix.one_mul,
      trace_diagonal]

/-! ## Two-sided weight transforms are the per-mode gauge -/

/-- `W' = U W Tᵀ` and `x' = T x` (orthogonal `T`) give `W' x' = U (W x)`. -/
theorem two_sided_transform {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]
    (U : Matrix m m ℝ) (T : Matrix n n ℝ) (W : Matrix m n ℝ) (x : n → ℝ) (hT : Tᵀ * T = 1) :
    (U * W * Tᵀ) *ᵥ (T *ᵥ x) = U *ᵥ (W *ᵥ x) := by
  rw [mulVec_mulVec, Matrix.mul_assoc, Matrix.mul_assoc, hT, Matrix.mul_one, ← mulVec_mulVec]

/-- **Gradient transport.**  If `L'(W') = L(Uᵀ W' T)`, the Frobenius pairing gives
    `⟨G, Uᵀ Δ T⟩ = ⟨U G Tᵀ, Δ⟩`: the gradient in the new coordinates is `U G Tᵀ`. -/
theorem two_sided_gradient {m n : Type*} [Fintype m] [Fintype n]
    (U : Matrix m m ℝ) (T : Matrix n n ℝ) (G Δ : Matrix m n ℝ) :
    trace (Gᵀ * (Uᵀ * Δ * T)) = trace ((U * G * Tᵀ)ᵀ * Δ) := by
  rw [transpose_mul, transpose_mul, transpose_transpose]
  rw [show T * (Gᵀ * Uᵀ) * Δ = T * ((Gᵀ * Uᵀ) * Δ) by rw [Matrix.mul_assoc]]
  rw [Matrix.trace_mul_comm T, ← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.mul_assoc Gᵀ]

/-- On the row-major `vec G` (`(i,j) ↦ G i j`), `G ↦ U G Tᵀ` is `U ⊗ T`. -/
theorem kron_vec_two_sided {m n : Type*} [Fintype m] [Fintype n]
    (U : Matrix m m ℝ) (T : Matrix n n ℝ) (G : Matrix m n ℝ) :
    (U ⊗ₖ T) *ᵥ (fun p : m × n => G p.1 p.2) = fun p => (U * G * Tᵀ) p.1 p.2 := by
  ext ⟨i, j⟩
  simp only [mulVec, dotProduct, kroneckerMap_apply, Matrix.mul_apply, transpose_apply,
    Fintype.sum_prod_type, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-! ## Rotation-equivariant rules -/

/-- If `f (R u) = R (f u)` for the orthogonal `R`, the rotated pipeline is the unrotated one:
    `Rᵀ f(R P g) = f(P g)`. -/
theorem equivariant_rule_invariant (R P : Matrix d d ℝ) (f : (d → ℝ) → (d → ℝ))
    (hR : Rᵀ * R = 1) (hf : ∀ u, f (R *ᵥ u) = R *ᵥ f u) (g : d → ℝ) :
    Rᵀ *ᵥ f (R *ᵥ (P *ᵥ g)) = f (P *ᵥ g) := by
  rw [hf, mulVec_mulVec, hR, one_mulVec]

/-- Global norm clipping `u ↦ min(1, τ/‖u‖) u` (with `‖u‖² = u ⬝ u`). -/
noncomputable def normClip (τ : ℝ) (u : d → ℝ) : d → ℝ :=
  min 1 (τ / Real.sqrt (u ⬝ᵥ u)) • u

/-- Global norm clipping is rotation-equivariant. -/
theorem norm_clip_equivariant (R : Matrix d d ℝ) (hR : Rᵀ * R = 1) (τ : ℝ) (u : d → ℝ) :
    normClip τ (R *ᵥ u) = R *ᵥ normClip τ u := by
  have hn : (R *ᵥ u) ⬝ᵥ (R *ᵥ u) = u ⬝ᵥ u := by
    rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, hR, one_mulVec]
  unfold normClip
  rw [hn, mulVec_smul]

/-! ## CCA of Newton pairs with isotropic probes and noise -/

/-- **Canonical correlations of Newton pairs.**  With `H = U diag(λ) Uᵀ` (`U` orthogonal),
    `C_vv = I`, `C_hv = H` and `C_hh = HHᵀ + σ²I` (`σ ≠ 0`), the symmetric square root of
    `C_hh` is `S = U diag(√(λ²+σ²)) Uᵀ` and the whitened cross-covariance is
    `S⁻¹ H = U diag(λᵢ/√(λᵢ²+σ²)) Uᵀ`: canonical basis `U`, correlations
    `|λᵢ|/√(λᵢ²+σ²)`.  With exact pairs (`σ = 0`) and `λᵢ ≠ 0` it is `U diag(sign λ) Uᵀ`,
    an orthogonal matrix, so every canonical correlation is 1. -/
theorem cca_isotropic (U : Matrix d d ℝ) (lam : d → ℝ) (σ : ℝ) (hU : Uᵀ * U = 1)
    (hpos : ∀ i, 0 < lam i ^ 2 + σ ^ 2) :
    let H := U * diagonal lam * Uᵀ
    let S := U * diagonal (fun i => Real.sqrt (lam i ^ 2 + σ ^ 2)) * Uᵀ
    S * S = H * Hᵀ + σ ^ 2 • (1 : Matrix d d ℝ) ∧ Sᵀ = S ∧
      S⁻¹ * H = U * diagonal (fun i => lam i / Real.sqrt (lam i ^ 2 + σ ^ 2)) * Uᵀ ∧
      (S⁻¹ * H)ᵀ * (S⁻¹ * H) =
        U * diagonal (fun i => lam i ^ 2 / (lam i ^ 2 + σ ^ 2)) * Uᵀ := by
  intro H S
  have hU' : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  have hsq : ∀ i, Real.sqrt (lam i ^ 2 + σ ^ 2) * Real.sqrt (lam i ^ 2 + σ ^ 2) =
      lam i ^ 2 + σ ^ 2 := fun i => Real.mul_self_sqrt (hpos i).le
  have hsp : ∀ i, 0 < Real.sqrt (lam i ^ 2 + σ ^ 2) := fun i => Real.sqrt_pos.mpr (hpos i)
  -- conjugation by `U` is multiplicative on diagonals
  have conj : ∀ a b : d → ℝ, (U * diagonal a * Uᵀ) * (U * diagonal b * Uᵀ) =
      U * diagonal (a * b) * Uᵀ := by
    intro a b
    have : (U * diagonal a * Uᵀ) * (U * diagonal b * Uᵀ) =
        U * (diagonal a * (Uᵀ * U) * diagonal b) * Uᵀ := by simp only [Matrix.mul_assoc]
    rw [this, hU, Matrix.mul_one, diagonal_mul_diagonal]; rfl
  have tr : ∀ a : d → ℝ, (U * diagonal a * Uᵀ)ᵀ = U * diagonal a * Uᵀ := by
    intro a; rw [transpose_mul, transpose_mul, transpose_transpose, diagonal_transpose,
      Matrix.mul_assoc]
  have hdu : IsUnit (diagonal (fun i => Real.sqrt (lam i ^ 2 + σ ^ 2))).det := by
    rw [det_diagonal]; exact IsUnit.mk0 _ (prod_ne_zero_iff.mpr fun i _ => (hsp i).ne')
  have hSinv : S⁻¹ = U * diagonal (fun i => 1 / Real.sqrt (lam i ^ 2 + σ ^ 2)) * Uᵀ := by
    show (U * diagonal _ * Uᵀ)⁻¹ = _
    rw [PsgdProofs.KLSoapMoments.conj_inv _ U hU hdu, diag_inv _ (fun i => (hsp i).ne')]
    congr 2; refine diagonal_eq_diagonal_iff.mpr fun i => ?_; simp
  have hK : S⁻¹ * H = U * diagonal (fun i => lam i / Real.sqrt (lam i ^ 2 + σ ^ 2)) * Uᵀ := by
    rw [hSinv]; show _ * (U * diagonal lam * Uᵀ) = _
    rw [conj]; congr 2; refine diagonal_eq_diagonal_iff.mpr fun i => ?_
    simp [div_eq_inv_mul]
  refine ⟨?_, tr _, hK, ?_⟩
  · show (U * diagonal _ * Uᵀ) * (U * diagonal _ * Uᵀ) = (U * diagonal lam * Uᵀ) *
      (U * diagonal lam * Uᵀ)ᵀ + _
    rw [tr lam, conj, conj]
    have : σ ^ 2 • (1 : Matrix d d ℝ) = U * diagonal (fun _ => σ ^ 2) * Uᵀ := by
      rw [← smul_one_eq_diagonal, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hU']
    rw [this, ← Matrix.add_mul, ← Matrix.mul_add, diagonal_add]
    congr 2; refine diagonal_eq_diagonal_iff.mpr fun i => ?_
    simp only [Pi.mul_apply]; rw [hsq]; ring
  · rw [hK, tr, conj]
    congr 2; refine diagonal_eq_diagonal_iff.mpr fun i => ?_
    simp only [Pi.mul_apply]
    rw [div_mul_div_comm, hsq]; ring

/-! ## The ICA pole is attained only at signed permutations -/

/-- For a unit vector (`Σ xᵢ² = 1`), `Σ xᵢ⁴ = 1` iff `x` has a single nonzero entry. -/
theorem fourth_eq_one_iff (x : d → ℝ) (hx : ∑ i, x i ^ 2 = 1) :
    ∑ i, x i ^ 4 = 1 ↔ ∃ k, ∀ i, i ≠ k → x i = 0 := by
  have hle : ∀ i, x i ^ 2 ≤ 1 := fun i => by
    have := Finset.single_le_sum (f := fun i => x i ^ 2) (fun i _ => sq_nonneg (x i))
      (Finset.mem_univ i)
    rw [hx] at this; exact this
  constructor
  · intro h4
    have hsum : ∑ i, x i ^ 2 * (1 - x i ^ 2) = 0 := by
      have : ∑ i, x i ^ 2 * (1 - x i ^ 2) = ∑ i, x i ^ 2 - ∑ i, x i ^ 4 := by
        rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
      rw [this, hx, h4, sub_self]
    have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
      mul_nonneg (sq_nonneg (x i)) (sub_nonneg.mpr (hle i)))).mp hsum
    obtain ⟨k, hk⟩ : ∃ k, x k ≠ 0 := by
      by_contra hc; push Not at hc
      simp [hc] at hx
    have hk1 : x k ^ 2 = 1 := by
      rcases mul_eq_zero.mp (hz k (Finset.mem_univ k)) with h | h
      · exact absurd (pow_eq_zero_iff (n := 2) two_ne_zero |>.mp h) hk
      · linarith
    refine ⟨k, fun i hi => ?_⟩
    have hrest : ∑ i ∈ Finset.univ.erase k, x i ^ 2 = 0 := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hk1] at hx; linarith
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (x i))).mp hrest i
      (Finset.mem_erase.mpr ⟨hi, Finset.mem_univ i⟩)
    exact pow_eq_zero_iff (n := 2) two_ne_zero |>.mp this
  · rintro ⟨k, hk⟩
    have h2 : ∀ i, x i ^ 4 = (x i ^ 2) ^ 2 := fun i => by ring
    have hx' : x k ^ 2 = 1 := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k),
        Finset.sum_eq_zero (fun i hi => by rw [hk i (Finset.ne_of_mem_erase hi)]; ring),
        add_zero] at hx
      exact hx
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k),
      Finset.sum_eq_zero (fun i hi => by rw [hk i (Finset.ne_of_mem_erase hi)]; ring),
      add_zero, h2, hx', one_pow]

/-- **The upper kurtosis bound is attained only at signed permutations.**  For orthogonal `R`
    and strictly positive source kurtoses, `Σᵢⱼ Rᵢⱼ⁴ κⱼ = Σⱼ κⱼ` iff every column of `R` has a
    single nonzero entry. -/
theorem total_kurtosis_eq_iff (R : Matrix d d ℝ) (hR : Rᵀ * R = 1) (κ : d → ℝ)
    (hκ : ∀ j, 0 < κ j) :
    ∑ i, ∑ j, R i j ^ 4 * κ j = ∑ j, κ j ↔ ∀ j, ∃ k, ∀ i, i ≠ k → R i j = 0 := by
  have hcol := WhiteningGauge.column_sq_sum R hR
  have hle := WhiteningGauge.column_fourth_le_one R hR
  have hswap : ∑ i, ∑ j, R i j ^ 4 * κ j = ∑ j, (∑ i, R i j ^ 4) * κ j := by
    rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm
  rw [hswap]
  constructor
  · intro h j
    have hsum : ∑ j, (1 - ∑ i, R i j ^ 4) * κ j = 0 := by
      have : ∑ j, (1 - ∑ i, R i j ^ 4) * κ j = ∑ j, κ j - ∑ j, (∑ i, R i j ^ 4) * κ j := by
        rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun j _ => by ring
      rw [this, h, sub_self]
    have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ =>
      mul_nonneg (sub_nonneg.mpr (hle j)) (hκ j).le)).mp hsum j (Finset.mem_univ j)
    have h1 : ∑ i, R i j ^ 4 = 1 := by
      rcases mul_eq_zero.mp hz with h0 | h0
      · linarith
      · exact absurd h0 (hκ j).ne'
    exact (fourth_eq_one_iff (fun i => R i j) (hcol j)).mp h1
  · intro h
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [(fourth_eq_one_iff (fun i => R i j) (hcol j)).mpr (h j), one_mul]

end PsgdProofs.GaugeCatalogue
