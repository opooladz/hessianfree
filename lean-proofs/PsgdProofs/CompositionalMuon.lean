/-
  # Compositional Muon: the partner-targeted algebraic core
  # ────────────────────────────────────────────────────────────────
  This file formalizes only the finite-dimensional algebra behind one exact
  half-split leg.  It does not formalize a rectangular polar LMO, the
  released finite-precision matrix-function approximations, or convergence.

  If K whitens the partner-chart Gram C⁻¹ H C⁻¹, then

      R = C⁻¹ K C⁻¹

  solves the partner-targeted Riccati equation

      R H R = (C C)⁻¹.

  For a rectangular signal Z, the same hypothesis also proves that
  Z C⁻¹ K has orthonormal columns, and the applied PSGD action reassociates
  as ZR = (Z C⁻¹ K) C⁻¹.
-/
import PsgdProofs.SuffixWhitening
import PsgdProofs.WhiteningFramework
import PsgdProofs.Congruence

open Matrix

variable {d r : Type*} [DecidableEq r] [Fintype r]

/-- **Partner-targeted Riccati identity.** If `K` whitens the Gram matrix
    expressed in the partner chart `C⁻¹`, then the sandwiched operator
    `R = C⁻¹ K C⁻¹` solves `R H R = (C C)⁻¹`.

    This is the Compositional-Muon specialization of
    `nested_whitening_riccati`; the theorem is conditional on the displayed
    whitening equation and makes no convergence claim. -/
theorem compositional_muon_partner_riccati
    (C K H : Matrix r r ℝ)
    (hK : K * (C⁻¹ * H * C⁻¹) * K = 1) :
    (C⁻¹ * K * C⁻¹) * H * (C⁻¹ * K * C⁻¹) = (C * C)⁻¹ := by
  rw [Matrix.mul_inv_rev]
  exact nested_whitening_riccati H C⁻¹ K hK

/-- **Inverse-root specialization.** If `K` satisfies the existing
    `IsInverseSquareRoot` criterion for the partner-chart Gram, then it
    satisfies the whitening hypothesis above and therefore yields the same
    partner-targeted Riccati solution.  Invertibility is stated explicitly
    because `sig_mul_sq_iff_inv_sqrt` uses it to pass from the inverse-root
    equation to the whitening equation. -/
theorem compositional_muon_partner_riccati_of_inverse_sqrt
    (C K H : Matrix r r ℝ)
    (hChart : IsUnit (C⁻¹ * H * C⁻¹).det)
    (hK : IsInverseSquareRoot K (C⁻¹ * H * C⁻¹)) :
    (C⁻¹ * K * C⁻¹) * H * (C⁻¹ * K * C⁻¹) = (C * C)⁻¹ := by
  apply compositional_muon_partner_riccati C K H
  have hRight :
      (C⁻¹ * H * C⁻¹) * (K * K) = 1 :=
    (sig_mul_sq_iff_inv_sqrt K (C⁻¹ * H * C⁻¹) hChart).mpr hK
  have hGrouped :
      ((C⁻¹ * H * C⁻¹) * K) * K = 1 := by
    simpa only [Matrix.mul_assoc] using hRight
  have hReversed :
      K * ((C⁻¹ * H * C⁻¹) * K) = 1 :=
    mul_eq_one_comm.mp hGrouped
  simpa only [Matrix.mul_assoc] using hReversed

/-- **PSGD action equals the partner-chart action.** The right-preconditioned
    signal `Z R` with `R = C⁻¹ K C⁻¹` is exactly the whitened chart signal
    `Z C⁻¹ K`, mapped back by the partner inverse root. -/
theorem compositional_muon_action_factorization
    (Z : Matrix d r ℝ) (C K : Matrix r r ℝ) :
    Z * (C⁻¹ * K * C⁻¹) = (Z * C⁻¹ * K) * C⁻¹ := by
  simp only [Matrix.mul_assoc]

/-- **The partner-targeted operator is positive definite.** A symmetric,
    invertible partner inverse root sandwiches a positive-definite chart
    whitener by congruence, so `C⁻¹ K C⁻¹ ≻ 0`. -/
theorem compositional_muon_preconditioner_posDef
    (Cinv K : Matrix r r ℝ)
    (hCinvSym : Cinvᵀ = Cinv) (hCinvDet : Cinv.det ≠ 0)
    (hK : K.PosDef) :
    (Cinv * K * Cinv).PosDef := by
  have h := congruence_preserves_posDef Cinv K hK hCinvDet
  rw [hCinvSym] at h
  exact h

/-- **The partner-chart factor has orthonormal columns.** For a rectangular
    signal `Z`, symmetry of `C⁻¹` and `K` plus the chart-whitening equation
    imply `(Z C⁻¹ K)ᵀ (Z C⁻¹ K) = I`.  This is the exact algebraic
    property needed to identify the middle factor with a thin polar factor
    on the full-column-rank branch; that analytic uniqueness statement is
    deliberately not asserted here. -/
theorem compositional_muon_partner_chart_orthogonal_columns
    [Fintype d]
    (Z : Matrix d r ℝ) (C K : Matrix r r ℝ)
    (hC : C⁻¹ᵀ = C⁻¹) (hKsym : Kᵀ = K)
    (hK : K * (C⁻¹ * (Zᵀ * Z) * C⁻¹) * K = 1) :
    (Z * C⁻¹ * K)ᵀ * (Z * C⁻¹ * K) = 1 := by
  rw [Matrix.transpose_mul, Matrix.transpose_mul, hKsym, hC]
  calc
    (K * (C⁻¹ * Zᵀ)) * (Z * C⁻¹ * K)
        = K * (C⁻¹ * (Zᵀ * Z) * C⁻¹) * K := by
            simp only [Matrix.mul_assoc]
    _ = 1 := hK
