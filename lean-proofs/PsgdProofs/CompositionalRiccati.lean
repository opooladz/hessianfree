/-
# Riccati existence/uniqueness, Compositional-Muon gauge and budget, the PSD sandwich

Closes items the first audit listed as "feasible next targets" or "weaker than prose":

* `sandwich_psd_general`     — `Π` symmetric, `M ⪰ 0` ⇒ `Π M Π ⪰ 0`: the sandwich can never ascend
                               (subspace-targeted; previously one literal 2×2 example).
* `riccati_exists_unique`    — `H, A ≻ 0` ⇒ there is exactly one `R ≻ 0` with `R H R = A`
                               (removes the square-root-uniqueness *hypothesis* of
                               `RiccatiReduction.riccati_unique_of_sqrt_unique`).
* `riccati_global_min`       — that `R` is the unique minimiser of `tr(RH) + tr(R⁻¹A)` over SPD `R`.
* `cm_gauge_equivariant`     — GL(r) gauge `Z' = Z T⁻ᵀ`, `S' = T⁻¹ S T⁻ᵀ`: `R' = Tᵀ R T` solves the
                               transported Riccati equation, `Z'R' = (ZR)T`, and the product update
                               `Z'R'B'ᵀ = Z R Bᵀ` is invariant.
* `cm_budget_gram`, `cm_budget_projector`, `cm_budget_norm`
                             — `(ZRBᵀ)ᵀ(ZRBᵀ) = B S⁻¹ Bᵀ`, an orthogonal projector, so
                               `‖(ε/2) Z R Bᵀ‖₂ = ε/2` exactly (spectral norm, `B ≠ 0`).
* `pair_law_moment`          — `(1/d) Σᵢ (√d zᵢ)(√d zᵢ)ᵀ = ZᵀZ` for the rows `zᵢ` of `Z`.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic
import Mathlib.Data.Real.StarOrdered
import PsgdProofs.WhiteningGlobalMin

open Matrix

set_option linter.unusedSectionVars false

namespace PsgdProofs.CompositionalRiccati

variable {r : Type*} [Fintype r] [DecidableEq r]

/-! ## The PSD sandwich -/

/-- **The sandwich cannot ascend.**  For symmetric `Π` and `M ⪰ 0`, `Π M Π ⪰ 0`, so
    `gᵀ (Π M Π) g ≥ 0` for every gradient `g`. -/
theorem sandwich_psd_general (Pi M : Matrix r r ℝ) (hPi : Piᵀ = Pi) (hM : M.PosSemidef) :
    (Pi * M * Pi).PosSemidef := by
  have := hM.conjTranspose_mul_mul_same Pi
  rwa [conjTranspose_eq_transpose_of_trivial, hPi] at this

/-! ## Riccati: existence, uniqueness, minimality -/

lemma posDef_sq_root (H : Matrix r r ℝ) (hH : H.PosDef) :
    ∃ K : Matrix r r ℝ, K.PosDef ∧ K * K = H := by
  open scoped MatrixOrder in
  exact ⟨CFC.sqrt H, hH.posDef_sqrt, CFC.sqrt_mul_sqrt_self H hH.posSemidef.nonneg⟩

lemma posDef_congr (K L : Matrix r r ℝ) (hK : Kᵀ = K) (hKu : IsUnit K.det) (hL : L.PosDef) :
    (K * L * K).PosDef := by
  have hinj : Function.Injective K.mulVec := by
    intro x y hxy
    have := congrArg (fun v => K⁻¹ *ᵥ v) hxy
    simp only [mulVec_mulVec, nonsing_inv_mul _ hKu, one_mulVec] at this
    exact this
  have := hL.conjTranspose_mul_mul_same hinj
  rwa [conjTranspose_eq_transpose_of_trivial, hK] at this

/-- **Existence and uniqueness of the SPD Riccati solution.**  For `H, A ≻ 0` there is
    exactly one `R ≻ 0` with `R H R = A`; explicitly `R = K⁻¹ (K A K)^{1/2} K⁻¹`,
    `K = H^{1/2}` (the matrix geometric mean `H⁻¹ # A`). -/
theorem riccati_exists_unique (H A : Matrix r r ℝ) (hH : H.PosDef) (hA : A.PosDef) :
    ∃! R : Matrix r r ℝ, R.PosDef ∧ R * H * R = A := by
  obtain ⟨K, hK, hKK⟩ := posDef_sq_root H hH
  have hKt : Kᵀ = K := hK.isHermitian.eq
  have hKu : IsUnit K.det := (Matrix.isUnit_iff_isUnit_det K).mp hK.isUnit
  have hKi : (K⁻¹)ᵀ = K⁻¹ := by rw [transpose_nonsing_inv, hKt]
  have hKiu : IsUnit (K⁻¹).det := isUnit_nonsing_inv_det K hKu
  obtain ⟨L, hL, hLL⟩ := posDef_sq_root (K * A * K) (posDef_congr K A hKt hKu hA)
  have h1 : K * K⁻¹ = 1 := mul_nonsing_inv _ hKu
  have h2 : K⁻¹ * K = 1 := nonsing_inv_mul _ hKu
  refine ⟨K⁻¹ * L * K⁻¹, ⟨posDef_congr _ _ hKi hKiu hL, ?_⟩, ?_⟩
  · rw [← hKK]
    calc K⁻¹ * L * K⁻¹ * (K * K) * (K⁻¹ * L * K⁻¹)
        = K⁻¹ * L * ((K⁻¹ * K) * (K * K⁻¹)) * L * K⁻¹ := by simp only [Matrix.mul_assoc]
      _ = K⁻¹ * (L * L) * K⁻¹ := by rw [h1, h2, Matrix.mul_one]; simp only [Matrix.mul_assoc, Matrix.one_mul]
      _ = A := by
        rw [hLL]
        calc K⁻¹ * (K * A * K) * K⁻¹ = (K⁻¹ * K) * A * (K * K⁻¹) := by
              simp only [Matrix.mul_assoc]
          _ = A := by rw [h1, h2, Matrix.one_mul, Matrix.mul_one]
  · rintro R' ⟨hR', hR'eq⟩
    have hHB : H = K * Kᵀ := by rw [hKt, hKK]
    have hHu : IsUnit H.det := (Matrix.isUnit_iff_isUnit_det H).mp hH.isUnit
    have hsol : (K⁻¹ * L * K⁻¹) * H * (K⁻¹ * L * K⁻¹) = A := by
      rw [← hKK]
      calc K⁻¹ * L * K⁻¹ * (K * K) * (K⁻¹ * L * K⁻¹)
          = K⁻¹ * L * ((K⁻¹ * K) * (K * K⁻¹)) * L * K⁻¹ := by simp only [Matrix.mul_assoc]
        _ = K⁻¹ * (L * L) * K⁻¹ := by rw [h1, h2, Matrix.mul_one]; simp only [Matrix.mul_assoc, Matrix.one_mul]
        _ = A := by
          rw [hLL]
          calc K⁻¹ * (K * A * K) * K⁻¹ = (K⁻¹ * K) * A * (K * K⁻¹) := by
                simp only [Matrix.mul_assoc]
            _ = A := by rw [h1, h2, Matrix.one_mul, Matrix.mul_one]
    exact PsgdProofs.WhiteningGlobalMin.targeted_corner_unique R' _ H A K hHB hHu hR'
      (posDef_congr _ _ hKi hKiu hL) hR'eq hsol

/-- **The Riccati solution is the unique global minimiser** of `tr(RH) + tr(R⁻¹A)` over SPD
    `R` (with `H, A ≻ 0`): stationary ⇒ minimum, no commutation assumption. -/
theorem riccati_global_min (H A Rs : Matrix r r ℝ) (hH : H.PosDef) (hRs : Rs.PosDef)
    (hsol : Rs * H * Rs = A) (R : Matrix r r ℝ) (hR : R.PosDef) :
    trace (Rs * H) + trace (Rs⁻¹ * A) ≤ trace (R * H) + trace (R⁻¹ * A) ∧
      (trace (R * H) + trace (R⁻¹ * A) = trace (Rs * H) + trace (Rs⁻¹ * A) → R = Rs) := by
  obtain ⟨K, hK, hKK⟩ := posDef_sq_root H hH
  have hKt : Kᵀ = K := hK.isHermitian.eq
  have hHB : H = K * Kᵀ := by rw [hKt, hKK]
  have hRsu : IsUnit Rs.det := (Matrix.isUnit_iff_isUnit_det Rs).mp hRs.isUnit
  have hHu : IsUnit H.det := (Matrix.isUnit_iff_isUnit_det H).mp hH.isUnit
  have h := PsgdProofs.WhiteningGlobalMin.targeted_global_min R Rs H A K hHB hR hRsu
    hRs.isHermitian.eq hsol
  refine ⟨h.1, fun heq => ?_⟩
  have hz := h.2 heq
  have : R - Rs = 0 := by
    have := congrArg (· * H⁻¹) hz
    simpa [Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hHu] using this
  exact sub_eq_zero.mp this

/-! ## Compositional Muon: the GL(r) gauge -/

/-- **Gauge equivariance of the Compositional-Muon leg.**  Under `Z' = Z T⁻ᵀ`,
    `B' = B T⁻ᵀ` (so `S' = B'ᵀB' = T⁻¹ S T⁻ᵀ`), the transported solution `R' = Tᵀ R T`
    solves `R' (Z'ᵀZ') R' = S'⁻¹`, the factor update is `Z'R' = (ZR)T`, and the induced
    product update `Z'R'B'ᵀ = Z R Bᵀ` is gauge invariant. -/
theorem cm_gauge_equivariant {d e : Type*} [Fintype d] [Fintype e]
    (Z : Matrix d r ℝ) (B : Matrix e r ℝ) (R T : Matrix r r ℝ) (hT : IsUnit T.det)
    (hS : IsUnit (Bᵀ * B).det) (hR : R * (Zᵀ * Z) * R = (Bᵀ * B)⁻¹) :
    let Z' := Z * (T⁻¹)ᵀ
    let B' := B * (T⁻¹)ᵀ
    let R' := Tᵀ * R * T
    R' * (Z'ᵀ * Z') * R' = (B'ᵀ * B')⁻¹ ∧ Z' * R' = (Z * R) * T ∧ (Z' * R') * B'ᵀ = Z * R * Bᵀ := by
  intro Z' B' R'
  have h1 : T * T⁻¹ = 1 := mul_nonsing_inv _ hT
  have h2 : T⁻¹ * T = 1 := nonsing_inv_mul _ hT
  have h3 : (T⁻¹)ᵀ * Tᵀ = 1 := by rw [← transpose_mul, h1, transpose_one]
  have h4 : Tᵀ * (T⁻¹)ᵀ = 1 := by rw [← transpose_mul, h2, transpose_one]
  have hZR : Z' * R' = (Z * R) * T := by
    show Z * (T⁻¹)ᵀ * (Tᵀ * R * T) = Z * R * T
    calc Z * (T⁻¹)ᵀ * (Tᵀ * R * T) = Z * ((T⁻¹)ᵀ * Tᵀ) * R * T := by
          simp only [Matrix.mul_assoc]
      _ = Z * R * T := by rw [h3, Matrix.mul_one]
  refine ⟨?_, hZR, ?_⟩
  · -- `B'ᵀB' = T⁻¹ (BᵀB) T⁻ᵀ`, inverse `Tᵀ (BᵀB)⁻¹ T`
    have hB' : B'ᵀ * B' = T⁻¹ * (Bᵀ * B) * (T⁻¹)ᵀ := by
      show (B * (T⁻¹)ᵀ)ᵀ * (B * (T⁻¹)ᵀ) = _
      rw [transpose_mul, transpose_transpose]; simp only [Matrix.mul_assoc]
    have hinv : (B'ᵀ * B')⁻¹ = Tᵀ * (Bᵀ * B)⁻¹ * T := by
      rw [hB']
      apply inv_eq_right_inv
      calc T⁻¹ * (Bᵀ * B) * (T⁻¹)ᵀ * (Tᵀ * (Bᵀ * B)⁻¹ * T)
          = T⁻¹ * ((Bᵀ * B) * ((T⁻¹)ᵀ * Tᵀ) * (Bᵀ * B)⁻¹) * T := by
            simp only [Matrix.mul_assoc]
        _ = 1 := by rw [h3, Matrix.mul_one, mul_nonsing_inv _ hS, Matrix.mul_one, h2]
    rw [hinv, ← hR]
    show Tᵀ * R * T * ((Z * (T⁻¹)ᵀ)ᵀ * (Z * (T⁻¹)ᵀ)) * (Tᵀ * R * T) = Tᵀ * (R * (Zᵀ * Z) * R) * T
    rw [transpose_mul, transpose_transpose]
    calc Tᵀ * R * T * (T⁻¹ * Zᵀ * (Z * (T⁻¹)ᵀ)) * (Tᵀ * R * T)
        = Tᵀ * R * (T * T⁻¹) * (Zᵀ * Z) * ((T⁻¹)ᵀ * Tᵀ) * R * T := by
          simp only [Matrix.mul_assoc]
      _ = Tᵀ * (R * (Zᵀ * Z) * R) * T := by
          rw [h1, h3, Matrix.mul_one, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  · rw [hZR]
    show Z * R * T * (B * (T⁻¹)ᵀ)ᵀ = Z * R * Bᵀ
    rw [transpose_mul, transpose_transpose]
    calc Z * R * T * (T⁻¹ * Bᵀ) = Z * R * (T * T⁻¹) * Bᵀ := by simp only [Matrix.mul_assoc]
      _ = Z * R * Bᵀ := by rw [h1, Matrix.mul_one]

/-! ## Compositional Muon: the half-split trust budget -/

/-- `(Z R Bᵀ)ᵀ (Z R Bᵀ) = B S⁻¹ Bᵀ` for symmetric `R` with `R (ZᵀZ) R = S⁻¹`, `S = BᵀB`. -/
theorem cm_budget_gram {d e : Type*} [Fintype d] [Fintype e]
    (Z : Matrix d r ℝ) (B : Matrix e r ℝ) (R : Matrix r r ℝ) (hRt : Rᵀ = R)
    (hR : R * (Zᵀ * Z) * R = (Bᵀ * B)⁻¹) :
    (Z * R * Bᵀ)ᵀ * (Z * R * Bᵀ) = B * (Bᵀ * B)⁻¹ * Bᵀ := by
  rw [transpose_mul, transpose_mul, transpose_transpose, hRt, ← hR]
  simp only [Matrix.mul_assoc]

/-- `B S⁻¹ Bᵀ` is an orthogonal projector (symmetric idempotent). -/
theorem cm_budget_projector {e : Type*} [Fintype e] (B : Matrix e r ℝ)
    (hS : IsUnit (Bᵀ * B).det) :
    (B * (Bᵀ * B)⁻¹ * Bᵀ) * (B * (Bᵀ * B)⁻¹ * Bᵀ) = B * (Bᵀ * B)⁻¹ * Bᵀ ∧
      (B * (Bᵀ * B)⁻¹ * Bᵀ)ᵀ = B * (Bᵀ * B)⁻¹ * Bᵀ := by
  refine ⟨?_, ?_⟩
  · calc B * (Bᵀ * B)⁻¹ * Bᵀ * (B * (Bᵀ * B)⁻¹ * Bᵀ)
        = B * ((Bᵀ * B)⁻¹ * (Bᵀ * B)) * (Bᵀ * B)⁻¹ * Bᵀ := by simp only [Matrix.mul_assoc]
      _ = B * (Bᵀ * B)⁻¹ * Bᵀ := by rw [nonsing_inv_mul _ hS, Matrix.mul_one]
  · rw [transpose_mul, transpose_mul, transpose_transpose, transpose_nonsing_inv,
      transpose_mul, transpose_transpose, Matrix.mul_assoc]

open scoped Matrix.Norms.L2Operator in
/-- **The budget is spent exactly.**  With the spectral norm, `‖Z R Bᵀ‖₂ = 1` whenever
    `B ≠ 0`, so the Compositional-Muon leg `ΔA = −(ε/2) Z R` has `‖ΔA Bᵀ‖₂ = ε/2`. -/
theorem cm_budget_norm {d e : Type*} [Fintype d] [Fintype e] [DecidableEq e]
    (Z : Matrix d r ℝ) (B : Matrix e r ℝ) (R : Matrix r r ℝ) (hRt : Rᵀ = R)
    (hS : IsUnit (Bᵀ * B).det) (hR : R * (Zᵀ * Z) * R = (Bᵀ * B)⁻¹) (hB : B ≠ 0)
    (ε : ℝ) (hε : 0 ≤ ε) :
    ‖Z * R * Bᵀ‖ = 1 ∧ ‖(-(ε / 2)) • (Z * R) * Bᵀ‖ = ε / 2 := by
  set X := Z * R * Bᵀ with hX
  set Pr := B * (Bᵀ * B)⁻¹ * Bᵀ with hPr
  have hG : Xᴴ * X = Pr := by
    rw [conjTranspose_eq_transpose_of_trivial]; exact cm_budget_gram Z B R hRt hR
  obtain ⟨hidem, hsym⟩ := cm_budget_projector B hS
  -- `‖Pr‖ = ‖Pr‖²`
  have hPn : ‖Pr‖ = ‖Pr‖ * ‖Pr‖ := by
    have := l2_opNorm_conjTranspose_mul_self Pr
    rwa [conjTranspose_eq_transpose_of_trivial, hsym, hidem] at this
  -- `Pr ≠ 0` since `Pr B = B ≠ 0`
  have hPB : Pr * B = B := by
    rw [hPr]
    calc B * (Bᵀ * B)⁻¹ * Bᵀ * B = B * ((Bᵀ * B)⁻¹ * (Bᵀ * B)) := by
          simp only [Matrix.mul_assoc]
      _ = B := by rw [nonsing_inv_mul _ hS, Matrix.mul_one]
  have hP0 : Pr ≠ 0 := by
    intro h0; apply hB; rw [← hPB, h0, Matrix.zero_mul]
  have hPpos : 0 < ‖Pr‖ := norm_pos_iff.mpr hP0
  have hP1 : ‖Pr‖ = 1 := by
    have := hPn
    field_simp at this
    nlinarith [this]
  have hX1 : ‖X‖ = 1 := by
    have h := l2_opNorm_conjTranspose_mul_self X
    rw [hG, hP1] at h
    have hnn : 0 ≤ ‖X‖ := norm_nonneg _
    nlinarith [h]
  refine ⟨hX1, ?_⟩
  rw [Matrix.smul_mul, norm_smul, ← hX, hX1, mul_one, Real.norm_eq_abs, abs_neg,
    abs_of_nonneg (by linarith)]

/-! ## The pair law -/

/-- **Pair law.**  Sampling a row `i` uniformly and setting `h = √d zᵢ` gives
    `E[h hᵀ] = (1/d) Σᵢ (√d zᵢ)(√d zᵢ)ᵀ = ZᵀZ`. -/
theorem pair_law_moment {d : Type*} [Fintype d] [Nonempty d] (Z : Matrix d r ℝ) :
    (1 / (Fintype.card d : ℝ)) • ∑ i, vecMulVec (Real.sqrt (Fintype.card d) • Z i)
      (Real.sqrt (Fintype.card d) • Z i) = Zᵀ * Z := by
  have hd : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have hs : Real.sqrt (Fintype.card d) * Real.sqrt (Fintype.card d) = Fintype.card d :=
    Real.mul_self_sqrt hd.le
  ext a b
  simp only [smul_apply, Matrix.sum_apply, vecMulVec_apply, Pi.smul_apply, smul_eq_mul,
    Matrix.mul_apply, transpose_apply]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have : 1 / (Fintype.card d : ℝ) * (Real.sqrt (Fintype.card d) * Z i a *
      (Real.sqrt (Fintype.card d) * Z i b)) =
      (Real.sqrt (Fintype.card d) * Real.sqrt (Fintype.card d)) / (Fintype.card d : ℝ) *
        (Z i a * Z i b) := by ring
  rw [this, hs, div_self hd.ne', one_mul]

end PsgdProofs.CompositionalRiccati
