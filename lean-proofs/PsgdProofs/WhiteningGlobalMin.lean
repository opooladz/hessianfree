/-
  # Global minimality of the whitening corner (general matrices)
  # ─────────────────────────────────────────────────────────────
  Audit 2026-12.  The posts "Why log det?" (§4), "Muon is PSGD",
  "Procrustes preconditioning" and "Subspace-targeted PSGD" state that the
  whitening criterion `tr(PC) + tr(P⁻¹)` (and its targeted form
  `C_A(P) = tr(PΣ) + tr(P⁻¹A)`) is minimised over SPD `P` exactly at the
  corner `PCP = I` (resp. `PΣP = A`).  Earlier Lean coverage was scalar
  (`Uniqueness.scalar_whitening_objective_lower_bound`).  This file proves
  the general finite-dimensional statements with no commutation assumption.

  * `trace_conj_eq_zero`        : `P ≻ 0`, `tr(XᵀPX) = 0` ⇒ `X = 0`.
  * `whitening_chi_sq`          : `tr(PC)+tr(P⁻¹)−2 tr S = tr(P(S−P⁻¹)²)`
                                  for any `S` with `S S = C` and invertible `P`.
  * `whitening_global_min`      : `P ≻ 0`, `S` symmetric, `SS = C` ⇒
                                  `tr(PC)+tr(P⁻¹) ≥ 2 tr S`, equality iff `S = P⁻¹`.
  * `whitening_min_whitens`     : at equality, `PCP = I`.
  * `targeted_excess_identity`  : `C_A(P) − C_A(P⋆) = tr(P⁻¹(P−P⋆)Σ(P−P⋆))`
                                  whenever `P⋆ΣP⋆ = A` (both invertible).
  * `targeted_global_min`       : with `Σ = BBᵀ`, `P ≻ 0`, `P, P⋆` symmetric,
                                  the excess is `≥ 0`, and `= 0` forces
                                  `(P−P⋆)Σ = 0`, hence `P = P⋆` if `Σ` is invertible.
  * `targeted_corner_unique`    : two SPD solutions of `PΣP = A` coincide
                                  (`Σ = BBᵀ` invertible) — no square-root
                                  uniqueness hypothesis needed.
  * `lyapunov_zero`             : `P ≻ 0`, `R` symmetric, `RP + PR = 0` ⇒ `R = 0`.
  * `logdet_stationary_whitens` : `P ≻ 0`, `C` symmetric, Euclidean gradient
                                  of `½tr(P²C) − log det P`, i.e.
                                  `PC + CP − 2P⁻¹ = 0`, forces `PCP = I`.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import PsgdProofs.KLRootIdentities

open Matrix

namespace PsgdProofs.WhiteningGlobalMin

variable {n m : Type*} [Fintype n] [DecidableEq n] [Fintype m]

/-- The `j`-th diagonal entry of `XᵀPX` is the quadratic form of `P` on column `j`. -/
lemma diag_conj_eq (P : Matrix n n ℝ) (X : Matrix n m ℝ) (j : m) :
    (Xᵀ * P * X) j j = star (fun k => X k j) ⬝ᵥ (P *ᵥ fun k => X k j) := by
  simp only [Matrix.mul_apply, transpose_apply, dotProduct, mulVec, star_trivial,
    Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  ring

lemma trace_conj_nonneg (P : Matrix n n ℝ) (hP : P.PosSemidef) (X : Matrix n m ℝ) :
    0 ≤ trace (Xᵀ * P * X) := by
  have h := hP.conjTranspose_mul_mul_same X
  rw [conjTranspose_eq_transpose_of_trivial] at h
  exact h.trace_nonneg

/-- **Definiteness of the trace form.**  `P ≻ 0` and `tr(XᵀPX) = 0` force `X = 0`. -/
theorem trace_conj_eq_zero (P : Matrix n n ℝ) (hP : P.PosDef) (X : Matrix n m ℝ)
    (h : trace (Xᵀ * P * X) = 0) : X = 0 := by
  have hnn : ∀ j ∈ Finset.univ, 0 ≤ (Xᵀ * P * X) j j := fun j _ => by
    rw [diag_conj_eq]; exact hP.posSemidef.dotProduct_mulVec_nonneg _
  have hz := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp (by simpa [trace] using h)
  ext k j
  by_contra hne
  have hx : (fun k => X k j) ≠ 0 := fun h0 => hne (by simpa using congrFun h0 k)
  have := hP.dotProduct_mulVec_pos hx
  rw [← diag_conj_eq, hz j (Finset.mem_univ _)] at this
  exact lt_irrefl _ this

/-- **χ² identity (no commutation).**  For invertible `P` and any `S` with `S S = C`,
    `tr(PC) + tr(P⁻¹) − 2 tr S = tr(P (S − P⁻¹)(S − P⁻¹))`. -/
theorem whitening_chi_sq (P C S : Matrix n n ℝ) (hP : IsUnit P.det) (hC : C = S * S) :
    trace (P * C) + trace P⁻¹ - 2 * trace S = trace (P * (S - P⁻¹) * (S - P⁻¹)) := by
  have h1 : P * P⁻¹ = 1 := Matrix.mul_nonsing_inv P hP
  have h2 : P⁻¹ * P = 1 := Matrix.nonsing_inv_mul P hP
  have e : P * (S - P⁻¹) * (S - P⁻¹) = P * C - P * S * P⁻¹ - S + P⁻¹ := by
    subst hC
    simp only [Matrix.mul_sub, Matrix.sub_mul]
    simp only [← Matrix.mul_assoc, h1, Matrix.one_mul]
    abel
  have h3 : trace (P * S * P⁻¹) = trace S := by
    rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, h2, Matrix.one_mul]
  rw [e, trace_add, trace_sub, trace_sub, h3]
  ring

/-- **Global minimum of the whitening criterion.**  For `P ≻ 0` and any symmetric
    square root `S` of `C`, `tr(PC) + tr(P⁻¹) ≥ 2 tr S`, with equality iff `S = P⁻¹`.
    (Taking `S = C^{1/2} ≻ 0`, the unique minimiser over SPD `P` is `C^{-1/2}`.) -/
theorem whitening_global_min (P C S : Matrix n n ℝ) (hP : P.PosDef) (hS : Sᵀ = S)
    (hC : C = S * S) :
    2 * trace S ≤ trace (P * C) + trace P⁻¹ ∧
      (trace (P * C) + trace P⁻¹ = 2 * trace S ↔ S = P⁻¹) := by
  have hdet : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
  have hPs : Pᵀ = P := hP.isHermitian.eq
  have hPis : (P⁻¹)ᵀ = P⁻¹ := by rw [Matrix.transpose_nonsing_inv, hPs]
  set X := S - P⁻¹ with hX
  have hXs : Xᵀ = X := by rw [hX, transpose_sub, hS, hPis]
  have key := whitening_chi_sq P C S hdet hC
  have hcyc : trace (P * X * X) = trace (Xᵀ * P * X) := by
    rw [hXs, Matrix.trace_mul_comm, ← Matrix.mul_assoc]
  rw [hcyc] at key
  have hnn := trace_conj_nonneg P hP.posSemidef X
  refine ⟨by linarith, ⟨fun heq => ?_, fun heq => ?_⟩⟩
  · have h0 : trace (Xᵀ * P * X) = 0 := by linarith
    have := trace_conj_eq_zero P hP X h0
    exact sub_eq_zero.mp this
  · have : X = 0 := by rw [hX, heq, sub_self]
    rw [this] at key
    simp at key
    linarith

/-- At the minimiser `S = P⁻¹` the preconditioner whitens: `P C P = I`. -/
theorem whitening_min_whitens (P C S : Matrix n n ℝ) (hP : IsUnit P.det)
    (hC : C = S * S) (hSP : S = P⁻¹) : P * C * P = 1 := by
  subst hC; subst hSP
  have h1 : P * P⁻¹ = 1 := Matrix.mul_nonsing_inv P hP
  have h2 : P⁻¹ * P = 1 := Matrix.nonsing_inv_mul P hP
  rw [← Matrix.mul_assoc, h1, Matrix.one_mul, h2]

/-- **Excess identity for the targeted criterion** `C_A(P) = tr(PΣ) + tr(P⁻¹A)`.
    If `P⋆ Σ P⋆ = A` with `P, P⋆` invertible, then
    `C_A(P) − C_A(P⋆) = tr(P⁻¹ (P − P⋆) Σ (P − P⋆))`. -/
theorem targeted_excess_identity (P Ps Sg A : Matrix n n ℝ) (hP : IsUnit P.det)
    (hPs : IsUnit Ps.det) (hA : Ps * Sg * Ps = A) :
    (trace (P * Sg) + trace (P⁻¹ * A)) - (trace (Ps * Sg) + trace (Ps⁻¹ * A)) =
      trace (P⁻¹ * (P - Ps) * Sg * (P - Ps)) := by
  have h2 : P⁻¹ * P = 1 := Matrix.nonsing_inv_mul P hP
  have h1' : P * P⁻¹ = 1 := Matrix.mul_nonsing_inv P hP
  have hs2 : Ps⁻¹ * Ps = 1 := Matrix.nonsing_inv_mul Ps hPs
  subst hA
  have e : P⁻¹ * (P - Ps) * Sg * (P - Ps) =
      Sg * P - Sg * Ps - P⁻¹ * Ps * Sg * P + P⁻¹ * (Ps * Sg * Ps) := by
    simp only [Matrix.mul_sub, Matrix.sub_mul, ← Matrix.mul_assoc, h2, Matrix.one_mul]
    abel
  have t1 : trace (P⁻¹ * Ps * Sg * P) = trace (Ps * Sg) := by
    rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, ← Matrix.mul_assoc, h1', Matrix.one_mul]
  have t2 : trace (Ps⁻¹ * (Ps * Sg * Ps)) = trace (Ps * Sg) := by
    rw [Matrix.mul_assoc Ps, ← Matrix.mul_assoc, hs2, Matrix.one_mul, Matrix.trace_mul_comm]
  rw [e, trace_add, trace_sub, trace_sub, t1, t2, Matrix.trace_mul_comm Sg P,
    Matrix.trace_mul_comm Sg Ps]
  ring

/-- **Global minimum and uniqueness for the targeted corner.**  With `Σ = BBᵀ` (any
    second moment), `P ≻ 0`, `P⋆` symmetric invertible and `P⋆ Σ P⋆ = A`:
    `C_A(P) ≥ C_A(P⋆)`, and equality forces `(P − P⋆) Σ = 0`. -/
theorem targeted_global_min (P Ps Sg A : Matrix n n ℝ) {k : Type*} [Fintype k]
    (B : Matrix n k ℝ) (hSg : Sg = B * Bᵀ) (hP : P.PosDef) (hPs : IsUnit Ps.det)
    (hPsym : Psᵀ = Ps) (hA : Ps * Sg * Ps = A) :
    trace (Ps * Sg) + trace (Ps⁻¹ * A) ≤ trace (P * Sg) + trace (P⁻¹ * A) ∧
      (trace (P * Sg) + trace (P⁻¹ * A) = trace (Ps * Sg) + trace (Ps⁻¹ * A) →
        (P - Ps) * Sg = 0) := by
  have hdet : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
  have key := targeted_excess_identity P Ps Sg A hdet hPs hA
  have hPt : Pᵀ = P := hP.isHermitian.eq
  set D := P - Ps with hD
  have hDs : Dᵀ = D := by rw [hD, transpose_sub, hPt, hPsym]
  have hcyc : trace (P⁻¹ * D * Sg * D) = trace ((D * B)ᵀ * P⁻¹ * (D * B)) := by
    rw [hSg, transpose_mul, hDs]
    rw [show P⁻¹ * D * (B * Bᵀ) * D = P⁻¹ * (D * B) * (Bᵀ * D) by
      simp only [Matrix.mul_assoc]]
    rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc]
  rw [hcyc] at key
  have hinv : (P⁻¹).PosDef := hP.inv
  have hnn := trace_conj_nonneg P⁻¹ hinv.posSemidef (D * B)
  refine ⟨by linarith, fun heq => ?_⟩
  have h0 : trace ((D * B)ᵀ * P⁻¹ * (D * B)) = 0 := by linarith
  have hDB := trace_conj_eq_zero P⁻¹ hinv (D * B) h0
  rw [hSg, ← Matrix.mul_assoc, hDB, Matrix.zero_mul]

/-- **Uniqueness of the SPD solution of `P Σ P = A`** for invertible `Σ = BBᵀ`,
    derived from the excess identity (no square-root uniqueness hypothesis). -/
theorem targeted_corner_unique (P₁ P₂ Sg A : Matrix n n ℝ) {k : Type*} [Fintype k]
    (B : Matrix n k ℝ) (hSg : Sg = B * Bᵀ) (hSgu : IsUnit Sg.det)
    (h₁ : P₁.PosDef) (h₂ : P₂.PosDef) (hA₁ : P₁ * Sg * P₁ = A) (hA₂ : P₂ * Sg * P₂ = A) :
    P₁ = P₂ := by
  have d₁ : IsUnit P₁.det := (Matrix.isUnit_iff_isUnit_det P₁).mp h₁.isUnit
  have d₂ : IsUnit P₂.det := (Matrix.isUnit_iff_isUnit_det P₂).mp h₂.isUnit
  have a := targeted_global_min P₁ P₂ Sg A B hSg h₁ d₂ h₂.isHermitian.eq hA₂
  have b := targeted_global_min P₂ P₁ Sg A B hSg h₂ d₁ h₁.isHermitian.eq hA₁
  have hz := a.2 (le_antisymm b.1 a.1)
  have : P₁ - P₂ = 0 := by
    have := congrArg (· * Sg⁻¹) hz
    simpa [Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hSgu] using this
  exact sub_eq_zero.mp this

/-- **Lyapunov uniqueness.**  `P ≻ 0`, `R` symmetric and `RP + PR = 0` force `R = 0`. -/
theorem lyapunov_zero (P R : Matrix n n ℝ) (hP : P.PosDef) (hR : Rᵀ = R)
    (h : R * P + P * R = 0) : R = 0 := by
  have h0 : trace (R * (R * P + P * R)) = 0 := by rw [h, Matrix.mul_zero, trace_zero]
  rw [Matrix.mul_add, trace_add] at h0
  have hc : trace (R * (R * P)) = trace (R * (P * R)) := by
    rw [Matrix.trace_mul_comm, Matrix.mul_assoc]
  have h1 : trace (Rᵀ * P * R) = 0 := by
    rw [hR, Matrix.mul_assoc]; linarith
  exact trace_conj_eq_zero P hP R h1

/-- **Log-det stationarity ⇒ whitening (general `C`).**  For `P ≻ 0` and symmetric `C`,
    if the (doubled) Euclidean gradient `PC + CP − 2P⁻¹` of `½tr(P²C) − log det P`
    vanishes, then `P C P = I`.  Combines `KLRootIdentities.airm_gradient_identity`
    with `lyapunov_zero`. -/
theorem logdet_stationary_whitens (P C : Matrix n n ℝ) (hP : P.PosDef) (hC : Cᵀ = C)
    (hgrad : P * C + C * P - (P⁻¹ + P⁻¹) = 0) : P * C * P = 1 := by
  have hdet : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
  have hair := PsgdProofs.KLRootIdentities.airm_gradient_identity P C hdet
  rw [hgrad, Matrix.mul_zero, Matrix.zero_mul] at hair
  have hPt : Pᵀ = P := hP.isHermitian.eq
  have hRs : (P * C * P - 1)ᵀ = P * C * P - 1 := by
    rw [transpose_sub, transpose_one, transpose_mul, transpose_mul, hC, hPt,
      Matrix.mul_assoc]
  have := lyapunov_zero P (P * C * P - 1) hP hRs hair.symm
  exact sub_eq_zero.mp this

end PsgdProofs.WhiteningGlobalMin
