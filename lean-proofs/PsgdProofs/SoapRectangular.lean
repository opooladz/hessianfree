/-
# SOAP, KL-SOAP and PSGD: the single-gradient and Kronecker claims (soap-qeq-comparison)

* `single_gradient_rect` — **rectangular, rank-deficient** single gradient.  For a thin SVD
  `G = U S Vᵀ` (`U : m×r`, `V : n×r` with orthonormal columns, `S` symmetric invertible
  `r×r`, any `r`), `R = V S Vᵀ` satisfies `GᵀG = R R`, its Moore–Penrose pseudo-inverse is
  `R⁺ = V S⁻¹ Vᵀ` (all four Penrose conditions), Shampoo's factor is `GGᵀ = U S² Uᵀ` and the
  KL factor is `G R⁺ Gᵀ = U S Uᵀ`.  (`KLSoapMoments.single_gradient_factors` was the square,
  invertible case.)
* `rayleigh_scale` — positive multiples have identical Rayleigh-quotient ratios, hence the
  same condition number (closing "both are multiples of `A`, same condition number").
* `kronecker_covariance_minimiser` — if the gradient covariance is a Kronecker product
  `C = A ⊗ B` (`A = S_A S_A`, `B = S_B S_B`, `S_A, S_B ≻ 0`), Li's criterion's unique global
  minimiser over **all** SPD `P` is the Kronecker matrix `S_A⁻¹ ⊗ S_B⁻¹`, with value
  `2 tr(S_A) tr(S_B)`.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Data.Real.StarOrdered
import PsgdProofs.WhiteningGlobalMin

open Matrix Kronecker

set_option linter.unusedSectionVars false

namespace PsgdProofs.SoapRectangular

variable {m n r : Type*} [Fintype m] [Fintype n] [Fintype r] [DecidableEq r]

/-- **Single gradient, rectangular and rank-deficient.** -/
theorem single_gradient_rect (U : Matrix m r ℝ) (V : Matrix n r ℝ) (S : Matrix r r ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (hS : Sᵀ = S) (hSu : IsUnit S.det) :
    let G := U * S * Vᵀ
    let R := V * S * Vᵀ
    let Rp := V * S⁻¹ * Vᵀ
    Gᵀ * G = R * R ∧
      R * Rp * R = R ∧ Rp * R * Rp = Rp ∧ (R * Rp)ᵀ = R * Rp ∧ (Rp * R)ᵀ = Rp * R ∧
      G * Gᵀ = U * (S * S) * Uᵀ ∧ G * Rp * Gᵀ = U * S * Uᵀ := by
  intro G R Rp
  have hSi : (S⁻¹)ᵀ = S⁻¹ := by rw [transpose_nonsing_inv, hS]
  have h1 : S * S⁻¹ = 1 := mul_nonsing_inv _ hSu
  have h2 : S⁻¹ * S = 1 := nonsing_inv_mul _ hSu
  have tG : Gᵀ = V * S * Uᵀ := by
    show (U * S * Vᵀ)ᵀ = _
    rw [transpose_mul, transpose_mul, transpose_transpose, hS, Matrix.mul_assoc]
  -- `V X Vᵀ * V Y Vᵀ = V (X Y) Vᵀ`
  have cV : ∀ X Y : Matrix r r ℝ, (V * X * Vᵀ) * (V * Y * Vᵀ) = V * (X * Y) * Vᵀ := by
    intro X Y
    calc (V * X * Vᵀ) * (V * Y * Vᵀ) = V * (X * (Vᵀ * V) * Y) * Vᵀ := by
          simp only [Matrix.mul_assoc]
      _ = V * (X * Y) * Vᵀ := by rw [hV, Matrix.mul_one]
  have hRRp : R * Rp = V * Vᵀ := by
    show (V * S * Vᵀ) * (V * S⁻¹ * Vᵀ) = _
    rw [cV, h1, Matrix.mul_one]
  have hRpR : Rp * R = V * Vᵀ := by
    show (V * S⁻¹ * Vᵀ) * (V * S * Vᵀ) = _
    rw [cV, h2, Matrix.mul_one]
  have hVV : (V * Vᵀ)ᵀ = V * Vᵀ := by rw [transpose_mul, transpose_transpose]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [tG]
    show V * S * Uᵀ * (U * S * Vᵀ) = (V * S * Vᵀ) * (V * S * Vᵀ)
    rw [cV]
    calc V * S * Uᵀ * (U * S * Vᵀ) = V * (S * (Uᵀ * U) * S) * Vᵀ := by
          simp only [Matrix.mul_assoc]
      _ = V * (S * S) * Vᵀ := by rw [hU, Matrix.mul_one]
  · rw [hRRp]; show V * Vᵀ * (V * S * Vᵀ) = V * S * Vᵀ
    rw [show V * Vᵀ * (V * S * Vᵀ) = V * (Vᵀ * V) * S * Vᵀ by simp only [Matrix.mul_assoc],
      hV, Matrix.mul_one]
  · rw [hRpR]; show V * Vᵀ * (V * S⁻¹ * Vᵀ) = V * S⁻¹ * Vᵀ
    rw [show V * Vᵀ * (V * S⁻¹ * Vᵀ) = V * (Vᵀ * V) * S⁻¹ * Vᵀ by simp only [Matrix.mul_assoc],
      hV, Matrix.mul_one]
  · rw [hRRp, hVV]
  · rw [hRpR, hVV]
  · rw [tG]
    show U * S * Vᵀ * (V * S * Uᵀ) = U * (S * S) * Uᵀ
    calc U * S * Vᵀ * (V * S * Uᵀ) = U * (S * (Vᵀ * V) * S) * Uᵀ := by
          simp only [Matrix.mul_assoc]
      _ = U * (S * S) * Uᵀ := by rw [hV, Matrix.mul_one]
  · rw [tG]
    show U * S * Vᵀ * (V * S⁻¹ * Vᵀ) * (V * S * Uᵀ) = U * S * Uᵀ
    calc U * S * Vᵀ * (V * S⁻¹ * Vᵀ) * (V * S * Uᵀ) =
        U * (S * (Vᵀ * V) * S⁻¹ * (Vᵀ * V) * S) * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = U * S * Uᵀ := by rw [hV, Matrix.mul_one, Matrix.mul_one, h1, Matrix.one_mul]

/-- **Same condition number.**  For `c > 0`, Rayleigh quotients of `c A` have the same
    ratios as those of `A`; in particular `λ_max/λ_min` is unchanged. -/
theorem rayleigh_scale (A : Matrix m m ℝ) (c : ℝ) (x y : m → ℝ) :
    (x ⬝ᵥ ((c • A) *ᵥ x)) * (y ⬝ᵥ (A *ᵥ y)) = (x ⬝ᵥ (A *ᵥ x)) * (y ⬝ᵥ ((c • A) *ᵥ y)) := by
  simp only [smul_mulVec, dotProduct_smul, smul_eq_mul]; ring

variable [DecidableEq m] [DecidableEq n]

/-- **Kronecker covariance ⇒ Kronecker minimiser.**  If `C = A ⊗ B` with `A = S_A S_A`,
    `B = S_B S_B` and `S_A, S_B ≻ 0`, then for every SPD `P` on the `m n`-dimensional space,
    `tr(PC) + tr(P⁻¹) ≥ 2 tr(S_A) tr(S_B)`, attained exactly at the Kronecker matrix
    `P = S_A⁻¹ ⊗ S_B⁻¹` (= `A^{-1/2} ⊗ B^{-1/2}`). -/
theorem kronecker_covariance_minimiser (SA : Matrix m m ℝ) (SB : Matrix n n ℝ)
    (hA : SA.PosDef) (hB : SB.PosDef) (P : Matrix (m × n) (m × n) ℝ) (hP : P.PosDef) :
    2 * (trace SA * trace SB) ≤ trace (P * ((SA * SA) ⊗ₖ (SB * SB))) + trace P⁻¹ ∧
      (trace (P * ((SA * SA) ⊗ₖ (SB * SB))) + trace P⁻¹ = 2 * (trace SA * trace SB) ↔
        P = SA⁻¹ ⊗ₖ SB⁻¹) := by
  have hAt : SAᵀ = SA := hA.isHermitian.eq
  have hBt : SBᵀ = SB := hB.isHermitian.eq
  have dA : IsUnit SA.det := (Matrix.isUnit_iff_isUnit_det SA).mp hA.isUnit
  have dB : IsUnit SB.det := (Matrix.isUnit_iff_isUnit_det SB).mp hB.isUnit
  set S := SA ⊗ₖ SB with hSdef
  have hSt : Sᵀ = S := by rw [hSdef, ← kroneckerMap_transpose, hAt, hBt]
  have hC : (SA * SA) ⊗ₖ (SB * SB) = S * S := by rw [hSdef, mul_kronecker_mul]
  have htr : trace S = trace SA * trace SB := trace_kronecker SA SB
  have h := PsgdProofs.WhiteningGlobalMin.whitening_global_min P _ S hP hSt hC
  rw [htr] at h
  refine ⟨h.1, ?_⟩
  rw [h.2]
  have hdP : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
  have hinvS : S⁻¹ = SA⁻¹ ⊗ₖ SB⁻¹ := by rw [hSdef, inv_kronecker]
  constructor
  · intro hS
    rw [← hinvS, hS, nonsing_inv_nonsing_inv _ hdP]
  · intro hPe
    have hSu : IsUnit S.det := by
      rw [hSdef, det_kronecker]; exact (dA.pow _).mul (dB.pow _)
    rw [hPe, ← hinvS, nonsing_inv_nonsing_inv _ hSu]

end PsgdProofs.SoapRectangular
