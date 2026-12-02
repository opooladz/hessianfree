/-
# Gradients of Li's whitening criterion (general `n × n`, no commutation)

The posts state the criterion's gradient and read off its stationary point; earlier files
proved the global minimum but not the gradient.  Here, by differentiating along lines
(directional derivatives, exact):

* `hasDerivAt_inv_comp`   — `(f t)⁻¹` has derivative `−f(0)⁻¹ f'(0) f(0)⁻¹`.
* `criterion_gradient`    — `d/dt [tr((P+tE)C) + tr((P+tE)⁻¹)]|₀ = tr(E (C − P⁻¹P⁻¹))`:
                            the Frobenius gradient is `∇c = C − P⁻²` (whitening-up-to-a-rotation §1).
* `stationary_whitens`    — `P ≻ 0`, `C` symmetric, derivative zero in every symmetric direction
                            ⇒ `P C P = I` (looped-transformers §2, "setting the gradient to zero").
* `targeted_gradient`, `targeted_stationary_iff` — two-slot criterion `tr(PΣ) + tr(P⁻¹A)`:
                            gradient `Σ − P⁻¹AP⁻¹`; zero in all symmetric directions iff `PΣP = A`.
* `anchor_gradient`       — for `P = QᵀQ`, `d/dt [tr P_t + tr P_t⁻¹]` along `Q + tE` is
                            `tr(Eᵀ (2Q − 2Q P⁻¹P⁻¹))` (two-criteria §3, RC5a with
                            `ReconcileSurgery.anchor_estimator_mean`: the rank-2 estimator is unbiased).
* `lie_gradient`          — along the Lie direction `Q ↦ (I + tE)Q`, for symmetric `C`,
                            `d/dt c|₀ = 2 tr(Eᵀ (Q C Qᵀ − Q⁻ᵀQ⁻¹))`: the whitening criterion's
                            Lie-algebra gradient is `2(AAᵀ − BBᵀ)` with `E[AAᵀ] = QCQᵀ`,
                            `E[BBᵀ] = Q⁻ᵀQ⁻¹` (two-criteria RC2, before the triangular projection).
* `triu_pairing`          — for upper-triangular `E`, `⟨G, E⟩ = ⟨triu G, E⟩`, so `triu(G)` is the
                            gradient restricted to the triangular Lie algebra.
-/
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Normed.Operator.Mul
import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.Data.Real.StarOrdered
import PsgdProofs.WhiteningGlobalMin

open Matrix

set_option linter.unusedSectionVars false

namespace PsgdProofs.CriterionGradient

variable {n : Type*} [Fintype n] [DecidableEq n]

section Calculus

attribute [local instance] Matrix.linftyOpNormedRing Matrix.linftyOpNormedAlgebra

/-- Derivative of the trace along a differentiable matrix curve. -/
lemma hasDerivAt_trace {f : ℝ → Matrix n n ℝ} {f' : Matrix n n ℝ} {x : ℝ}
    (hf : HasDerivAt f f' x) : HasDerivAt (fun t => trace (f t)) (trace f') x := by
  let T : Matrix n n ℝ →L[ℝ] ℝ := LinearMap.toContinuousLinearMap (traceLinearMap n ℝ ℝ)
  have := T.hasFDerivAt.comp_hasDerivAt x hf
  simpa [T] using this

/-- **Derivative of the inverse along a curve.** -/
theorem hasDerivAt_inv_comp {f : ℝ → Matrix n n ℝ} {f' : Matrix n n ℝ} {x : ℝ}
    (hf : HasDerivAt f f' x) (hu : IsUnit (f x).det) :
    HasDerivAt (fun t => (f t)⁻¹) (-((f x)⁻¹ * f' * (f x)⁻¹)) x := by
  obtain ⟨u, hu'⟩ := (Matrix.isUnit_iff_isUnit_det (f x)).mpr hu
  have hinv := hasFDerivAt_ringInverse (𝕜 := ℝ) u
  have h := hinv.comp_hasDerivAt_of_eq x hf hu'
  have hfun : (fun t => (f t)⁻¹) = Ring.inverse ∘ f := by
    funext t; simp [Function.comp, Matrix.nonsing_inv_eq_ringInverse]
  rw [hfun]
  convert h using 1
  rw [ContinuousLinearMap.neg_apply, ContinuousLinearMap.mulLeftRight_apply, coe_units_inv, hu']

lemma hasDerivAt_line (A B : Matrix n n ℝ) (x : ℝ) :
    HasDerivAt (fun t : ℝ => A + t • B) B x := by
  simpa using ((hasDerivAt_id x).smul_const B).const_add A

/-- **The criterion's gradient.**  For invertible `P` and any `C`, `E`,
    `d/dt [tr((P+tE)C) + tr((P+tE)⁻¹)]` at `t = 0` is `tr(E (C − P⁻¹P⁻¹))`. -/
theorem criterion_gradient (P C E : Matrix n n ℝ) (hP : IsUnit P.det) :
    HasDerivAt (fun t : ℝ => trace ((P + t • E) * C) + trace ((P + t • E)⁻¹))
      (trace (E * (C - P⁻¹ * P⁻¹))) 0 := by
  have h1 : HasDerivAt (fun t : ℝ => trace ((P + t • E) * C)) (trace (E * C)) 0 := by
    have := ((hasDerivAt_line P E 0).mul_const C)
    exact hasDerivAt_trace this
  have hu : IsUnit ((fun t : ℝ => P + t • E) 0).det := by simpa using hP
  have h2 := hasDerivAt_trace (hasDerivAt_inv_comp (hasDerivAt_line P E 0) hu)
  convert h1.add h2 using 1
  simp only [zero_smul, add_zero, trace_neg, Matrix.mul_sub, trace_sub]
  have hc : trace (P⁻¹ * E * P⁻¹) = trace (E * (P⁻¹ * P⁻¹)) := by
    rw [Matrix.trace_mul_cycle, Matrix.trace_mul_cycle, Matrix.mul_assoc]
  rw [hc]; ring

/-- **Stationarity ⇒ whitening.**  If `P ≻ 0`, `C` is symmetric and the directional
    derivative of the criterion vanishes in every symmetric direction, then `P C P = I`. -/
theorem stationary_whitens (P C : Matrix n n ℝ) (hP : P.PosDef) (hC : Cᵀ = C)
    (hstat : ∀ E : Matrix n n ℝ, Eᵀ = E → trace (E * (C - P⁻¹ * P⁻¹)) = 0) :
    P * C * P = 1 := by
  have hdet : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
  have hPt : Pᵀ = P := hP.isHermitian.eq
  have hPi : (P⁻¹)ᵀ = P⁻¹ := by rw [transpose_nonsing_inv, hPt]
  set G := C - P⁻¹ * P⁻¹ with hG
  have hGt : Gᵀ = G := by rw [hG, transpose_sub, transpose_mul, hPi, hC]
  have h0 := hstat G hGt
  have : G = 0 := by
    apply PsgdProofs.WhiteningGlobalMin.trace_conj_eq_zero 1 PosDef.one G
    rw [Matrix.mul_one, hGt]; exact h0
  have hCe : C = P⁻¹ * P⁻¹ := sub_eq_zero.mp this
  rw [hCe, ← Matrix.mul_assoc, mul_nonsing_inv _ hdet, Matrix.one_mul, nonsing_inv_mul _ hdet]

/-- **Gradient of the two-slot (Newton / targeted) criterion.**  For invertible `P`,
    `d/dt [tr((P+tE)Σ) + tr((P+tE)⁻¹A)]` at `t = 0` is `tr(E (Σ − P⁻¹AP⁻¹))`. -/
theorem targeted_gradient (P Sg A E : Matrix n n ℝ) (hP : IsUnit P.det) :
    HasDerivAt (fun t : ℝ => trace ((P + t • E) * Sg) + trace ((P + t • E)⁻¹ * A))
      (trace (E * (Sg - P⁻¹ * A * P⁻¹))) 0 := by
  have h1 : HasDerivAt (fun t : ℝ => trace ((P + t • E) * Sg)) (trace (E * Sg)) 0 :=
    hasDerivAt_trace ((hasDerivAt_line P E 0).mul_const Sg)
  have hu : IsUnit ((fun t : ℝ => P + t • E) 0).det := by simpa using hP
  have h2 := hasDerivAt_trace ((hasDerivAt_inv_comp (hasDerivAt_line P E 0) hu).mul_const A)
  convert h1.add h2 using 1
  simp only [zero_smul, add_zero, Matrix.neg_mul, trace_neg, Matrix.mul_sub, trace_sub]
  have hc : trace (P⁻¹ * E * P⁻¹ * A) = trace (E * (P⁻¹ * A * P⁻¹)) := by
    rw [show P⁻¹ * E * P⁻¹ * A = (P⁻¹ * E) * (P⁻¹ * A) by simp only [Matrix.mul_assoc],
      Matrix.trace_mul_comm,
      show P⁻¹ * A * (P⁻¹ * E) = (P⁻¹ * A * P⁻¹) * E by simp only [Matrix.mul_assoc],
      Matrix.trace_mul_comm]
  rw [hc]; ring

/-- **Stationarity of the two-slot criterion.**  For `P ≻ 0` and symmetric `Σ`, `A`: the
    directional derivative vanishes in every symmetric direction iff `P Σ P = A`
    (prism-is-psgd: `∇c₃ = 0 ⇔ P R_g P = R_θ`). -/
theorem targeted_stationary_iff (P Sg A : Matrix n n ℝ) (hP : P.PosDef) (hS : Sgᵀ = Sg)
    (hA : Aᵀ = A) :
    (∀ E : Matrix n n ℝ, Eᵀ = E → trace (E * (Sg - P⁻¹ * A * P⁻¹)) = 0) ↔ P * Sg * P = A := by
  have hdet : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
  have hPt : Pᵀ = P := hP.isHermitian.eq
  have hPi : (P⁻¹)ᵀ = P⁻¹ := by rw [transpose_nonsing_inv, hPt]
  have h1 : P * P⁻¹ = 1 := mul_nonsing_inv _ hdet
  have h2 : P⁻¹ * P = 1 := nonsing_inv_mul _ hdet
  constructor
  · intro hstat
    set G := Sg - P⁻¹ * A * P⁻¹ with hG
    have hGt : Gᵀ = G := by
      rw [hG, transpose_sub, transpose_mul, transpose_mul, hPi, hA, hS, Matrix.mul_assoc]
    have : G = 0 := by
      apply PsgdProofs.WhiteningGlobalMin.trace_conj_eq_zero 1 PosDef.one G
      rw [Matrix.mul_one, hGt]; exact hstat G hGt
    rw [sub_eq_zero.mp this]
    calc P * (P⁻¹ * A * P⁻¹) * P = (P * P⁻¹) * A * (P⁻¹ * P) := by simp only [Matrix.mul_assoc]
      _ = A := by rw [h1, h2, Matrix.one_mul, Matrix.mul_one]
  · intro hw E _
    have : Sg - P⁻¹ * A * P⁻¹ = 0 := by
      rw [← hw]
      calc Sg - P⁻¹ * (P * Sg * P) * P⁻¹ = Sg - (P⁻¹ * P) * Sg * (P * P⁻¹) := by
            simp only [Matrix.mul_assoc]
        _ = 0 := by rw [h1, h2, Matrix.one_mul, Matrix.mul_one, sub_self]
    rw [this, Matrix.mul_zero, trace_zero]

/-- **The anchor's gradient.**  For invertible `Q`, `P = QᵀQ` and any `E`, the derivative of
    `tr(P_t) + tr(P_t⁻¹)` along `Q + tE` is `tr(Eᵀ (2Q − 2Q P⁻¹ P⁻¹))`. -/
theorem anchor_gradient (Q E : Matrix n n ℝ) (hQ : IsUnit Q.det) :
    HasDerivAt (fun t : ℝ => trace ((Q + t • E)ᵀ * (Q + t • E)) +
        trace (((Q + t • E)ᵀ * (Q + t • E))⁻¹))
      (trace (Eᵀ * ((2 : ℝ) • Q - (2 : ℝ) • (Q * ((Qᵀ * Q)⁻¹ * (Qᵀ * Q)⁻¹))))) 0 := by
  have hfun : (fun t : ℝ => (Q + t • E)ᵀ * (Q + t • E)) =
      fun t => (Qᵀ + t • Eᵀ) * (Q + t • E) := by
    funext t; rw [transpose_add, transpose_smul]
  have hd : HasDerivAt (fun t : ℝ => (Q + t • E)ᵀ * (Q + t • E)) (Eᵀ * Q + Qᵀ * E) 0 := by
    rw [hfun]
    have := (hasDerivAt_line Qᵀ Eᵀ 0).mul (hasDerivAt_line Q E 0)
    simpa using this
  have hPu : IsUnit ((fun t : ℝ => (Q + t • E)ᵀ * (Q + t • E)) 0).det := by
    simp only [zero_smul, add_zero, det_mul, det_transpose]; exact hQ.mul hQ
  have h1 := hasDerivAt_trace hd
  have h2 := hasDerivAt_trace (hasDerivAt_inv_comp hd hPu)
  convert h1.add h2 using 1
  simp only [zero_smul, add_zero, trace_neg]
  set Pi := (Qᵀ * Q)⁻¹ with hPi
  have hQQ : IsUnit (Qᵀ * Q).det := by rw [det_mul, det_transpose]; exact hQ.mul hQ
  have hPit : Piᵀ = Pi := by
    rw [hPi, transpose_nonsing_inv, transpose_mul, transpose_transpose]
  -- tr(EᵀQ + QᵀE) = 2 tr(EᵀQ)
  have t1 : trace (Qᵀ * E) = trace (Eᵀ * Q) := by
    rw [← trace_transpose, transpose_mul, transpose_transpose]
  -- tr(Pi (EᵀQ + QᵀE) Pi) = 2 tr(Eᵀ Q Pi Pi)
  have t2 : trace (Pi * (Eᵀ * Q) * Pi) = trace (Eᵀ * (Q * (Pi * Pi))) := by
    rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  have t3 : trace (Pi * (Qᵀ * E) * Pi) = trace (Eᵀ * (Q * (Pi * Pi))) := by
    rw [← trace_transpose]
    simp only [transpose_mul, hPit, transpose_transpose]
    rw [← Matrix.mul_assoc, t2]
  simp only [Matrix.mul_add, Matrix.add_mul, trace_add, Matrix.mul_sub, trace_sub,
    Matrix.mul_smul, trace_smul, smul_eq_mul, t1, t2, t3]
  ring

/-- **The Lie-algebra gradient.**  For invertible `Q` and symmetric `C`, along
    `Q_t = (I + tE) Q` the criterion `tr(Q_tᵀQ_t C) + tr((Q_tᵀQ_t)⁻¹)` has derivative
    `2 tr(Eᵀ (Q C Qᵀ − Q⁻ᵀ Q⁻¹))` at `t = 0`. -/
theorem lie_gradient (Q C E : Matrix n n ℝ) (hQ : IsUnit Q.det) (hC : Cᵀ = C) :
    HasDerivAt (fun t : ℝ => trace (((1 + t • E) * Q)ᵀ * ((1 + t • E) * Q) * C) +
        trace ((((1 + t • E) * Q)ᵀ * ((1 + t • E) * Q))⁻¹))
      (2 * trace (Eᵀ * (Q * C * Qᵀ - (Q⁻¹)ᵀ * Q⁻¹))) 0 := by
  have hfun : (fun t : ℝ => ((1 + t • E) * Q)ᵀ * ((1 + t • E) * Q)) =
      fun t => (Qᵀ + t • (Qᵀ * Eᵀ)) * (Q + t • (E * Q)) := by
    funext t
    simp only [transpose_mul, transpose_add, transpose_smul, Matrix.add_mul,
      Matrix.mul_add, Matrix.one_mul, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.mul_assoc]
  have hd : HasDerivAt (fun t : ℝ => ((1 + t • E) * Q)ᵀ * ((1 + t • E) * Q))
      (Qᵀ * Eᵀ * Q + Qᵀ * (E * Q)) 0 := by
    rw [hfun]
    have := (hasDerivAt_line Qᵀ (Qᵀ * Eᵀ) 0).mul (hasDerivAt_line Q (E * Q) 0)
    simpa using this
  have hPu : IsUnit ((fun t : ℝ => ((1 + t • E) * Q)ᵀ * ((1 + t • E) * Q)) 0).det := by
    simp only [zero_smul, add_zero, Matrix.one_mul, det_mul, det_transpose]; exact hQ.mul hQ
  have h1 := hasDerivAt_trace (hd.mul_const C)
  have h2 := hasDerivAt_trace (hasDerivAt_inv_comp hd hPu)
  convert h1.add h2 using 1
  simp only [zero_smul, add_zero, Matrix.one_mul, trace_neg]
  have hQi : Q * Q⁻¹ = 1 := mul_nonsing_inv _ hQ
  have hiQ : Q⁻¹ * Q = 1 := nonsing_inv_mul _ hQ
  have hQti : Qᵀ * (Q⁻¹)ᵀ = 1 := by rw [← transpose_mul, hiQ, transpose_one]
  have hiQt : (Q⁻¹)ᵀ * Qᵀ = 1 := by rw [← transpose_mul, hQi, transpose_one]
  have hP : (Qᵀ * Q)⁻¹ = Q⁻¹ * (Q⁻¹)ᵀ := by
    rw [Matrix.mul_inv_rev, transpose_nonsing_inv]
  rw [hP]
  -- data term: tr((QᵀEᵀQ + QᵀEQ) C) = 2 tr(Eᵀ QCQᵀ)
  have d1 : trace (Qᵀ * Eᵀ * Q * C) = trace (Eᵀ * (Q * C * Qᵀ)) := by
    rw [show Qᵀ * Eᵀ * Q * C = Qᵀ * (Eᵀ * Q * C) by simp only [Matrix.mul_assoc],
      Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  have d2 : trace (Qᵀ * (E * Q) * C) = trace (Eᵀ * (Q * C * Qᵀ)) := by
    rw [← trace_transpose]
    simp only [transpose_mul, transpose_transpose, hC]
    rw [Matrix.trace_mul_comm, ← d1]
  -- probe term: tr(P⁻¹ (QᵀEᵀQ + QᵀEQ) P⁻¹) = 2 tr(Eᵀ Q⁻ᵀQ⁻¹)
  have p1 : trace (Q⁻¹ * (Q⁻¹)ᵀ * (Qᵀ * Eᵀ * Q) * (Q⁻¹ * (Q⁻¹)ᵀ)) =
      trace (Eᵀ * ((Q⁻¹)ᵀ * Q⁻¹)) := by
    have e : Q⁻¹ * (Q⁻¹)ᵀ * (Qᵀ * Eᵀ * Q) * (Q⁻¹ * (Q⁻¹)ᵀ) =
        Q⁻¹ * ((Q⁻¹)ᵀ * Qᵀ) * Eᵀ * (Q * Q⁻¹) * (Q⁻¹)ᵀ := by simp only [Matrix.mul_assoc]
    rw [e, hiQt, hQi, Matrix.mul_one, Matrix.mul_one, Matrix.trace_mul_comm,
      ← Matrix.mul_assoc, Matrix.trace_mul_comm]
  have p2 : trace (Q⁻¹ * (Q⁻¹)ᵀ * (Qᵀ * (E * Q)) * (Q⁻¹ * (Q⁻¹)ᵀ)) =
      trace (Eᵀ * ((Q⁻¹)ᵀ * Q⁻¹)) := by
    have e : Q⁻¹ * (Q⁻¹)ᵀ * (Qᵀ * (E * Q)) * (Q⁻¹ * (Q⁻¹)ᵀ) =
        Q⁻¹ * ((Q⁻¹)ᵀ * Qᵀ) * E * (Q * Q⁻¹) * (Q⁻¹)ᵀ := by simp only [Matrix.mul_assoc]
    rw [e, hiQt, hQi, Matrix.mul_one, Matrix.mul_one, ← trace_transpose]
    simp only [transpose_mul, transpose_transpose]
    rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, Matrix.trace_mul_comm]
  simp only [Matrix.add_mul, Matrix.mul_add, trace_add, Matrix.mul_sub, trace_sub]
  rw [d1, d2, p1, p2]
  ring

end Calculus

/-- Upper-triangular projection `triu G` (entries with `i ≤ j`). -/
def triu [LinearOrder n] (G : Matrix n n ℝ) : Matrix n n ℝ :=
  Matrix.of fun i j => if i ≤ j then G i j else 0

/-- **Restriction to the triangular Lie algebra.**  For upper-triangular `E`,
    `tr(Eᵀ G) = tr(Eᵀ triu G)`: `triu` of the full gradient is the gradient over the group of
    upper-triangular factors. -/
theorem triu_pairing [LinearOrder n] (G E : Matrix n n ℝ) (hE : ∀ i j, j < i → E i j = 0) :
    trace (Eᵀ * G) = trace (Eᵀ * triu G) := by
  simp only [trace, Matrix.diag, Matrix.mul_apply, transpose_apply, triu, of_apply]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  by_cases h : i ≤ j
  · rw [if_pos h]
  · rw [if_neg h, hE i j (lt_of_not_ge h), zero_mul, zero_mul]

end PsgdProofs.CriterionGradient
