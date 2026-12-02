/-
# Remaining finite-algebra gaps from the first audit (general dimension unless stated)

* Echelon: `spiked_inverse`, `spiked_criterion_split`, `lra_membership`.
* Aurora: `balanced_stiefel` (`‖U‖₂ ≤ 1` in Loewner form and rows of squared norm `n/m` ⇒
  `UᵀU = I`), `laplacian_null_vector`.
* Where-do-the-pairs: `fd_truncation_cubic`, `escape_barrier`.
* Integrating-out-the-probe: `probe_fixed_point_pins` (G2), `probe_matching_moments` (G3).
* KL-Shampoo: `congruence_retraction` (K1), `li_vs_mode_kronecker` (K3: on a Kronecker
  covariance Li's stationary point and the mode-whitening point coincide).
* ARO: `sinkhorn_vec`, `rownorm_vec`, `exact_sign_rep`.
* Generalized-PSGD: `buffer_normalization`, `batchnorm_mul`, `batchnorm_inv`.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Data.Matrix.Block
import Mathlib.Data.Real.StarOrdered
import Mathlib.Data.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Matrix Kronecker

set_option linter.unusedSectionVars false

namespace PsgdProofs.ExtraGaps

variable {s r : Type*} [Fintype s] [Fintype r] [DecidableEq s] [DecidableEq r]

/-! ## Echelon: the spiked preconditioner -/

/-- `Π = I − QQᵀ` is a symmetric idempotent annihilating `Q` (for `QᵀQ = I`). -/
lemma spiked_proj (Q : Matrix s r ℝ) (hQ : Qᵀ * Q = 1) :
    (1 - Q * Qᵀ) * Q = 0 ∧ Qᵀ * (1 - Q * Qᵀ) = 0 ∧
      (1 - Q * Qᵀ) * (1 - Q * Qᵀ) = 1 - Q * Qᵀ ∧ (1 - Q * Qᵀ)ᵀ = 1 - Q * Qᵀ := by
  have h1 : (1 - Q * Qᵀ) * Q = 0 := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hQ, Matrix.mul_one, sub_self]
  have h2 : Qᵀ * (1 - Q * Qᵀ) = 0 := by
    rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]
  refine ⟨h1, h2, ?_, ?_⟩
  · rw [Matrix.mul_sub (1 - Q * Qᵀ), Matrix.mul_one, ← Matrix.mul_assoc, h1, Matrix.zero_mul,
      sub_zero]
  · rw [transpose_sub, transpose_one, transpose_mul, transpose_transpose]

/-- **Spiked inverse.**  `(Q A Qᵀ + τ⁻¹Π)(Q A⁻¹ Qᵀ + τΠ) = I`. -/
theorem spiked_inverse (Q : Matrix s r ℝ) (A : Matrix r r ℝ) (τ : ℝ) (hQ : Qᵀ * Q = 1)
    (hA : IsUnit A.det) (hτ : τ ≠ 0) :
    (Q * A * Qᵀ + τ⁻¹ • (1 - Q * Qᵀ)) * (Q * A⁻¹ * Qᵀ + τ • (1 - Q * Qᵀ)) = 1 := by
  obtain ⟨h1, h2, h3, _⟩ := spiked_proj Q hQ
  have hAA : Q * A * Qᵀ * (Q * A⁻¹ * Qᵀ) = Q * Qᵀ := by
    calc Q * A * Qᵀ * (Q * A⁻¹ * Qᵀ) = Q * (A * (Qᵀ * Q) * A⁻¹) * Qᵀ := by
          simp only [Matrix.mul_assoc]
      _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one, mul_nonsing_inv _ hA, Matrix.mul_one]
  have hx1 : Q * A * Qᵀ * (1 - Q * Qᵀ) = 0 := by rw [Matrix.mul_assoc, h2, Matrix.mul_zero]
  have hx2 : (1 - Q * Qᵀ) * (Q * A⁻¹ * Qᵀ) = 0 := by
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, h1, Matrix.zero_mul, Matrix.zero_mul]
  rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add, hAA, Matrix.mul_smul, hx1, smul_zero,
    Matrix.smul_mul, hx2, smul_zero, Matrix.smul_mul, Matrix.mul_smul, h3, smul_smul,
    inv_mul_cancel₀ hτ, one_smul]
  abel

/-- **Spiked criterion split.**  With `H = QᵀX`, `T = ΠX`:
    `tr((QAQᵀ + cΠ) XXᵀ) = tr(A HHᵀ) + c tr(TTᵀ)` and
    `tr(QA⁻¹Qᵀ + c⁻¹Π) = tr A⁻¹ + (s − r)/c`. -/
theorem spiked_criterion_split {l : Type*} [Fintype l] (Q : Matrix s r ℝ) (A Ai : Matrix r r ℝ)
    (c : ℝ) (hQ : Qᵀ * Q = 1) (X : Matrix s l ℝ) :
    trace ((Q * A * Qᵀ + c • (1 - Q * Qᵀ)) * (X * Xᵀ)) =
        trace (A * ((Qᵀ * X) * (Qᵀ * X)ᵀ)) + c * trace (((1 - Q * Qᵀ) * X) * ((1 - Q * Qᵀ) * X)ᵀ) ∧
      trace (Q * Ai * Qᵀ + c⁻¹ • (1 - Q * Qᵀ)) =
        trace Ai + c⁻¹ * ((Fintype.card s : ℝ) - Fintype.card r) := by
  obtain ⟨_, _, h3, h4⟩ := spiked_proj Q hQ
  constructor
  · rw [Matrix.add_mul, trace_add, Matrix.smul_mul, trace_smul, smul_eq_mul]
    congr 1
    · rw [transpose_mul, transpose_transpose]
      rw [show Q * A * Qᵀ * (X * Xᵀ) = Q * (A * (Qᵀ * X * Xᵀ)) by simp only [Matrix.mul_assoc],
        Matrix.trace_mul_comm Q]
      simp only [Matrix.mul_assoc]
    · congr 1
      set Pi := 1 - Q * Qᵀ
      symm
      calc trace ((Pi * X) * (Pi * X)ᵀ) = trace (Pi * (X * Xᵀ * Pi)) := by
            rw [transpose_mul, h4]; simp only [Matrix.mul_assoc]
        _ = trace ((X * Xᵀ * Pi) * Pi) := Matrix.trace_mul_comm _ _
        _ = trace ((X * Xᵀ) * (Pi * Pi)) := by simp only [Matrix.mul_assoc]
        _ = trace (Pi * (X * Xᵀ)) := by rw [h3, Matrix.trace_mul_comm]
  · rw [trace_add, trace_smul, smul_eq_mul, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hQ,
      Matrix.one_mul, trace_sub, trace_one, Matrix.trace_mul_comm, hQ, trace_one]

/-- **LRA-group membership.**  `Q_Li = τ^{-1/2}(I + U Q_Aᵀ)` with
    `U = Q_A diag(√(aτ) − 1)` gives `Q_Liᵀ Q_Li = Q_A diag(a) Q_Aᵀ + τ⁻¹(I − Q_A Q_Aᵀ)`. -/
theorem lra_membership (QA : Matrix s r ℝ) (a : r → ℝ) (τ : ℝ) (hQ : QAᵀ * QA = 1) (hτ : 0 < τ)
    (ha : ∀ j, 0 ≤ a j * τ) :
    let U := QA * diagonal (fun j => Real.sqrt (a j * τ) - 1)
    let QLi := (Real.sqrt τ)⁻¹ • (1 + U * QAᵀ)
    QLiᵀ * QLi = QA * diagonal a * QAᵀ + τ⁻¹ • (1 - QA * QAᵀ) := by
  intro U QLi
  set D := diagonal (fun j => Real.sqrt (a j * τ) - 1) with hD
  have hs : Real.sqrt τ * Real.sqrt τ = τ := Real.mul_self_sqrt hτ.le
  have hst : (Real.sqrt τ)⁻¹ * (Real.sqrt τ)⁻¹ = τ⁻¹ := by rw [← mul_inv, hs]
  have hDt : Dᵀ = D := by rw [hD, diagonal_transpose]
  -- `(I + QA D QAᵀ)ᵀ (I + QA D QAᵀ) = I + QA (2D + D²) QAᵀ`
  have hsq : (1 + QA * D * QAᵀ)ᵀ * (1 + QA * D * QAᵀ) =
      1 + QA * (D + D + D * D) * QAᵀ := by
    have hMt : (QA * D * QAᵀ)ᵀ = QA * D * QAᵀ := by
      rw [transpose_mul, transpose_mul, transpose_transpose, hDt, Matrix.mul_assoc]
    have e : QA * D * QAᵀ * (QA * D * QAᵀ) = QA * (D * D) * QAᵀ := by
      calc QA * D * QAᵀ * (QA * D * QAᵀ) = QA * (D * (QAᵀ * QA) * D) * QAᵀ := by
            simp only [Matrix.mul_assoc]
        _ = QA * (D * D) * QAᵀ := by rw [hQ, Matrix.mul_one]
    rw [transpose_add, transpose_one, hMt, Matrix.add_mul, Matrix.one_mul, Matrix.mul_add,
      Matrix.mul_one, e, Matrix.mul_add, Matrix.mul_add, Matrix.add_mul, Matrix.add_mul]
    abel
  have hD2 : D + D + D * D = diagonal (fun j => a j * τ) - 1 := by
    rw [hD, diagonal_mul_diagonal, ← diagonal_one, diagonal_add, diagonal_add, diagonal_sub]
    refine congrArg diagonal (funext fun j => ?_)
    have := Real.mul_self_sqrt (ha j)
    try simp only [Pi.add_apply, Pi.sub_apply, Pi.mul_apply, Pi.one_apply]
    nlinarith [this]
  show ((Real.sqrt τ)⁻¹ • (1 + QA * D * QAᵀ))ᵀ * ((Real.sqrt τ)⁻¹ • (1 + QA * D * QAᵀ)) = _
  rw [transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, hst, hsq, hD2]
  have hdiag : diagonal (fun j => a j * τ) = τ • diagonal a := by
    ext i j; by_cases h : i = j <;> simp [h, diagonal_apply, mul_comm]
  rw [hdiag, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.mul_smul, Matrix.smul_mul]
  rw [smul_add, smul_sub, smul_smul, inv_mul_cancel₀ hτ.ne', one_smul]
  module

/-! ## Aurora -/

/-- **Balanced Stiefel set.**  If `UᵀU ⪯ I` (spectral norm ≤ 1) and every row has squared
    norm `n/m`, then `UᵀU = I`. -/
theorem balanced_stiefel {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n] [Nonempty m]
    (U : Matrix m n ℝ) (hrow : ∀ i, ∑ j, U i j ^ 2 = (Fintype.card n : ℝ) / Fintype.card m)
    (hop : (1 - Uᵀ * U).PosSemidef) : Uᵀ * U = 1 := by
  have hm : (0 : ℝ) < Fintype.card m := by exact_mod_cast Fintype.card_pos
  have htr : trace (1 - Uᵀ * U) = 0 := by
    rw [trace_sub, trace_one]
    have : trace (Uᵀ * U) = ∑ i, ∑ j, U i j ^ 2 := by
      simp only [trace, Matrix.diag, Matrix.mul_apply, transpose_apply]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [this, Finset.sum_congr rfl fun i _ => hrow i, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul]
    field_simp; ring
  have := (hop.trace_eq_zero_iff).mp htr
  exact (sub_eq_zero.mp this).symm

/-- **Laplacian null vector.**  For a symmetric idempotent `P` with constant diagonal `r`,
    `(rI − P∘P) 𝟙 = 0`. -/
theorem laplacian_null_vector {m : Type*} [Fintype m] [DecidableEq m] (P : Matrix m m ℝ)
    (rr : ℝ) (hP : Pᵀ = P) (hidem : P * P = P) (hdiag : ∀ i, P i i = rr) :
    (rr • (1 : Matrix m m ℝ) - Matrix.of (fun i j => P i j * P i j)) *ᵥ (fun _ => 1) = 0 := by
  ext i
  have hrow : ∑ j, P i j * P i j = rr := by
    have := congrFun (congrFun hidem i) i
    rw [Matrix.mul_apply, hdiag] at this
    rw [← this]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← transpose_apply P j i, hP]
  simp [mulVec, dotProduct, sub_apply, Matrix.one_apply, Finset.sum_sub_distrib, hrow]

/-! ## Where do the pairs come from -/

/-- **FD truncation for the cubic.**  For `g θ = Hθ + (c₃/2) θ⊙θ` and `ε ≠ 0`,
    `(g(θ+εv) − gθ)/ε − (H + c₃ diag θ) v = (c₃ε/2) v⊙v`. -/
theorem fd_truncation_cubic {m : Type*} [Fintype m] [DecidableEq m] (H : Matrix m m ℝ)
    (c3 ε : ℝ) (hε : ε ≠ 0) (θ v : m → ℝ) :
    let g := fun x : m → ℝ => H *ᵥ x + (c3 / 2) • (x * x)
    ε⁻¹ • (g (θ + ε • v) - g θ) - (H + c3 • diagonal θ) *ᵥ v = (c3 * ε / 2) • (v * v) := by
  intro g
  ext i
  simp only [g, Pi.sub_apply, Pi.smul_apply, Pi.add_apply, Pi.mul_apply, smul_eq_mul,
    mulVec_add, mulVec_smul, add_mulVec, smul_mulVec, mulVec_diagonal]
  field_simp
  ring

/-- **Escape barrier.**  `λθ + (c₃/2)θ² = 0 ⇔ θ = 0 ∨ θ = −2λ/c₃` (`c₃ ≠ 0`). -/
theorem escape_barrier (lam c3 θ : ℝ) (hc : c3 ≠ 0) :
    lam * θ + c3 / 2 * θ ^ 2 = 0 ↔ θ = 0 ∨ θ = -2 * lam / c3 := by
  have : lam * θ + c3 / 2 * θ ^ 2 = θ * (c3 / 2) * (θ - (-2 * lam / c3)) := by
    field_simp; ring
  rw [this]
  constructor
  · intro h
    rcases mul_eq_zero.mp h with h1 | h1
    · rcases mul_eq_zero.mp h1 with h2 | h2
      · exact Or.inl h2
      · exact absurd h2 (div_ne_zero hc two_ne_zero)
    · exact Or.inr (sub_eq_zero.mp h1)
  · rintro (h | h)
    · rw [h]; ring
    · rw [h, sub_self, mul_zero]

/-! ## Integrating out the probe -/

/-- **G2: the probe fixed point pins `cc' = ±1`.**  With `K_l² = S_l`, `K_r² = S_r`
    (symmetric invertible), `tr K_r ≠ 0`, `P₀ = c K_l⁻¹`, `P₁ = c' K_r⁻¹`:
    `tr(P₁S_r) P₀S_lP₀ = tr(P₁⁻¹) I ⇔ (cc')² = 1`. -/
theorem probe_fixed_point_pins {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    [DecidableEq n] [Nonempty m] (Kl : Matrix m m ℝ) (Kr : Matrix n n ℝ)
    (hKl : IsUnit Kl.det) (hKr : IsUnit Kr.det) (htr : trace Kr ≠ 0) (c c' : ℝ)
    (hc' : c' ≠ 0) :
    trace ((c' • Kr⁻¹) * (Kr * Kr)) • ((c • Kl⁻¹) * (Kl * Kl) * (c • Kl⁻¹)) =
        trace (c' • Kr⁻¹)⁻¹ • (1 : Matrix m m ℝ) ↔ (c * c') ^ 2 = 1 := by
  have e1 : trace ((c' • Kr⁻¹) * (Kr * Kr)) = c' * trace Kr := by
    rw [Matrix.smul_mul, trace_smul, ← Matrix.mul_assoc, nonsing_inv_mul _ hKr, Matrix.one_mul,
      smul_eq_mul]
  have e2 : (c • Kl⁻¹) * (Kl * Kl) * (c • Kl⁻¹) = (c * c) • (1 : Matrix m m ℝ) := by
    rw [Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    congr 1
    calc Kl⁻¹ * (Kl * Kl) * Kl⁻¹ = (Kl⁻¹ * Kl) * (Kl * Kl⁻¹) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [nonsing_inv_mul _ hKl, mul_nonsing_inv _ hKl, Matrix.one_mul]
  have e3 : (c' • Kr⁻¹)⁻¹ = c'⁻¹ • Kr := by
    apply inv_eq_right_inv
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hc', one_smul,
      nonsing_inv_mul _ hKr]
  rw [e1, e2, e3, trace_smul, smul_smul, smul_eq_mul]
  have hinj : ∀ x y : ℝ, x • (1 : Matrix m m ℝ) = y • 1 ↔ x = y := by
    intro x y; constructor
    · intro h
      obtain ⟨i⟩ := (inferInstance : Nonempty m)
      have := congrFun (congrFun h i) i
      simpa using this
    · rintro rfl; rfl
  rw [hinj, eq_inv_mul_iff_mul_eq₀ hc']
  constructor
  · intro h
    have h2 : trace Kr * ((c * c') ^ 2 - 1) = 0 := by linear_combination h
    rcases mul_eq_zero.mp h2 with h3 | h3
    · exact absurd h3 htr
    · linarith
  · intro h
    linear_combination (trace Kr) * h

/-- **G3: matching second moments at the fixed point.**  If `QᵀQ S QᵀQ = κ I` with `Q`
    invertible, then `Q S Qᵀ = κ Q⁻ᵀQ⁻¹`. -/
theorem probe_matching_moments {m : Type*} [Fintype m] [DecidableEq m] (Q S : Matrix m m ℝ)
    (κ : ℝ) (hQ : IsUnit Q.det) (h : Qᵀ * Q * S * (Qᵀ * Q) = κ • 1) :
    Q * S * Qᵀ = κ • ((Q⁻¹)ᵀ * Q⁻¹) := by
  have h1 : Q * Q⁻¹ = 1 := mul_nonsing_inv _ hQ
  have h2 : (Q⁻¹)ᵀ * Qᵀ = 1 := by rw [← transpose_mul, h1, transpose_one]
  have := congrArg (fun X => (Q⁻¹)ᵀ * X * Q⁻¹) h
  simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one] at this
  rw [← this]
  calc Q * S * Qᵀ = ((Q⁻¹)ᵀ * Qᵀ) * Q * S * Qᵀ * (Q * Q⁻¹) := by
        rw [h1, h2, Matrix.one_mul, Matrix.mul_one]
    _ = (Q⁻¹)ᵀ * (Qᵀ * Q * S * (Qᵀ * Q)) * Q⁻¹ := by simp only [Matrix.mul_assoc]

/-! ## KL-Shampoo -/

/-- **K1: the congruence retraction.**  With `A = I − (η/2)R`,
    `A P A − P = −(η/2)(RP + PR) + (η²/4) RPR`. -/
theorem congruence_retraction {m : Type*} [Fintype m] [DecidableEq m] (P R : Matrix m m ℝ)
    (η : ℝ) :
    (1 - (η / 2) • R) * P * (1 - (η / 2) • R) - P =
      -(η / 2) • (R * P + P * R) + (η ^ 2 / 4) • (R * P * R) := by
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, Matrix.smul_mul,
    Matrix.mul_smul, smul_smul]
  module

/-- **K3: Li vs mode whitening agree on a Kronecker covariance.**  Encode the expectations
    `E_a X = tr(X Σ_b) Σ_a`.  With `K_a² = Σ_a`, `K_b² = Σ_b` (invertible), `P_a = α K_a⁻¹`,
    `P_b = β K_b⁻¹` and `tr K_b ≠ 0`: Li's stationarity `P_a E_a(P_b) P_a = tr(P_b⁻¹) I` and
    mode whitening `P_a E_a(P_b²) P_a = d_b I` both hold iff `(αβ)² = 1`. -/
theorem li_vs_mode_kronecker {a b : Type*} [Fintype a] [Fintype b] [DecidableEq a]
    [DecidableEq b] [Nonempty a] (Ka : Matrix a a ℝ) (Kb : Matrix b b ℝ) (hKa : IsUnit Ka.det)
    (hKb : IsUnit Kb.det) (htr : trace Kb ≠ 0) (α β : ℝ) (hβ : β ≠ 0) :
    let Ea := fun X : Matrix b b ℝ => trace (X * (Kb * Kb)) • (Ka * Ka)
    ((α • Ka⁻¹) * Ea (β • Kb⁻¹) * (α • Ka⁻¹) = trace (β • Kb⁻¹)⁻¹ • (1 : Matrix a a ℝ) ↔
        (α * β) ^ 2 = 1) ∧
      ((α • Ka⁻¹) * Ea ((β • Kb⁻¹) * (β • Kb⁻¹)) * (α • Ka⁻¹) =
          (Fintype.card b : ℝ) • (1 : Matrix a a ℝ) ↔ (α * β) ^ 2 = 1) := by
  intro Ea
  have hinj : ∀ x y : ℝ, x • (1 : Matrix a a ℝ) = y • 1 ↔ x = y := by
    intro x y; constructor
    · intro h
      obtain ⟨i⟩ := (inferInstance : Nonempty a)
      have := congrFun (congrFun h i) i
      simpa using this
    · rintro rfl; rfl
  have hA : (α • Ka⁻¹) * (Ka * Ka) * (α • Ka⁻¹) = (α * α) • (1 : Matrix a a ℝ) := by
    rw [Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    congr 1
    calc Ka⁻¹ * (Ka * Ka) * Ka⁻¹ = (Ka⁻¹ * Ka) * (Ka * Ka⁻¹) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [nonsing_inv_mul _ hKa, mul_nonsing_inv _ hKa, Matrix.one_mul]
  have conj : ∀ t : ℝ, (α • Ka⁻¹) * (t • (Ka * Ka)) * (α • Ka⁻¹) = (t * (α * α)) • 1 := by
    intro t
    rw [Matrix.mul_smul (α • Ka⁻¹) t (Ka * Ka), Matrix.smul_mul t, hA, smul_smul]
  have hcard : (Fintype.card b : ℝ) ≠ 0 := by
    intro h0
    have : trace (1 : Matrix b b ℝ) = 0 := by rw [trace_one]; exact h0
    have hb : IsEmpty b := Fintype.card_eq_zero_iff.mp (by exact_mod_cast h0)
    exact htr (by simp [trace])
  constructor
  · show (α • Ka⁻¹) * (trace ((β • Kb⁻¹) * (Kb * Kb)) • (Ka * Ka)) * (α • Ka⁻¹) = _ ↔ _
    rw [conj, hinj]
    have e1 : trace ((β • Kb⁻¹) * (Kb * Kb)) = β * trace Kb := by
      rw [Matrix.smul_mul, trace_smul, ← Matrix.mul_assoc, nonsing_inv_mul _ hKb, Matrix.one_mul,
        smul_eq_mul]
    have e3 : (β • Kb⁻¹)⁻¹ = β⁻¹ • Kb := by
      apply inv_eq_right_inv
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hβ, one_smul,
        nonsing_inv_mul _ hKb]
    rw [e1, e3, trace_smul, smul_eq_mul, eq_inv_mul_iff_mul_eq₀ hβ]
    constructor
    · intro h
      have h2 : trace Kb * ((α * β) ^ 2 - 1) = 0 := by linear_combination h
      rcases mul_eq_zero.mp h2 with h3 | h3
      · exact absurd h3 htr
      · linarith
    · intro h; linear_combination (trace Kb) * h
  · show (α • Ka⁻¹) * (trace ((β • Kb⁻¹) * (β • Kb⁻¹) * (Kb * Kb)) • (Ka * Ka)) * (α • Ka⁻¹) = _ ↔ _
    rw [conj, hinj]
    have e1 : trace ((β • Kb⁻¹) * (β • Kb⁻¹) * (Kb * Kb)) = β * β * Fintype.card b := by
      have hI : Kb⁻¹ * Kb⁻¹ * (Kb * Kb) = 1 := by
        calc Kb⁻¹ * Kb⁻¹ * (Kb * Kb) = Kb⁻¹ * (Kb⁻¹ * Kb) * Kb := by simp only [Matrix.mul_assoc]
          _ = 1 := by rw [nonsing_inv_mul _ hKb, Matrix.mul_one, nonsing_inv_mul _ hKb]
      have hs : (β • Kb⁻¹) * (β • Kb⁻¹) * (Kb * Kb) = (β * β) • (Kb⁻¹ * Kb⁻¹ * (Kb * Kb)) := by
        simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul]
      rw [hs, hI, trace_smul, trace_one, smul_eq_mul]
    rw [e1]
    constructor
    · intro h
      have h2 : (Fintype.card b : ℝ) * ((α * β) ^ 2 - 1) = 0 := by linear_combination h
      rcases mul_eq_zero.mp h2 with h3 | h3
      · exact absurd h3 hcard
      · linarith
    · intro h; linear_combination (Fintype.card b : ℝ) * h

/-! ## ARO: diagonal scalings are PSGD operators -/

/-- **Sinkhorn (two-sided diagonal) scaling** on the row-major `vec`:
    `vec(diag(a) X diag(b)) = diag(a ⊗ b) vec X`. -/
theorem sinkhorn_vec {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (a : m → ℝ) (b : n → ℝ) (X : Matrix m n ℝ) :
    diagonal (fun p : m × n => a p.1 * b p.2) *ᵥ (fun p => X p.1 p.2) =
      fun p => (diagonal a * X * diagonal b) p.1 p.2 := by
  ext ⟨i, j⟩
  simp [mulVec_diagonal, diagonal_mul, mul_diagonal]
  ring

/-- `diag(a ⊗ b)` is positive definite for positive `a`, `b`. -/
theorem sinkhorn_posDef {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (a : m → ℝ) (b : n → ℝ) (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) :
    (diagonal (fun p : m × n => a p.1 * b p.2)).PosDef :=
  PosDef.diagonal fun p => mul_pos (ha p.1) (hb p.2)

/-- **Row normalization** is the case `b = 1`. -/
theorem rownorm_vec {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (a : m → ℝ) (X : Matrix m n ℝ) :
    diagonal (fun p : m × n => a p.1) *ᵥ (fun p => X p.1 p.2) =
      fun p => (diagonal a * X) p.1 p.2 := by
  ext ⟨i, j⟩
  simp [mulVec_diagonal, diagonal_mul]

/-- **Exact sign is a positive diagonal scaling.**  `dᵢ = 1` if `xᵢ = 0`, else `|xᵢ|⁻¹`. -/
theorem exact_sign_rep {m : Type*} (x : m → ℝ) :
    let d := fun i => if x i = 0 then (1 : ℝ) else |x i|⁻¹
    (∀ i, 0 < d i) ∧ ∀ i, d i * x i = (SignType.sign (x i) : ℝ) := by
  intro d
  refine ⟨fun i => ?_, fun i => ?_⟩
  · show 0 < (if x i = 0 then (1 : ℝ) else |x i|⁻¹)
    split_ifs with h
    · exact one_pos
    · exact inv_pos.mpr (abs_pos.mpr h)
  · show (if x i = 0 then (1 : ℝ) else |x i|⁻¹) * x i = _
    rcases lt_trichotomy (x i) 0 with h | h | h
    · rw [if_neg h.ne, abs_of_neg h, sign_neg h]
      field_simp [h.ne]; simp
    · rw [if_pos h, h, sign_zero]; simp
    · rw [if_neg h.ne', abs_of_pos h, sign_pos h]
      field_simp [h.ne']; simp

/-! ## Generalized PSGD bookkeeping -/

/-- **All-`t` buffer normalization.**  The un-normalized buffer `V_{t+1} = βV_t + g_{t+1}`
    and the EMA `m_{t+1} = βm_t + (1−β)g_{t+1}` satisfy `m_t = (1−β)V_t` for all `t` once
    they agree at `t = 0`. -/
theorem buffer_normalization {V : Type*} [AddCommGroup V] [Module ℝ V] (β : ℝ)
    (g Vb m : ℕ → V) (hV : ∀ t, Vb (t + 1) = β • Vb t + g (t + 1))
    (hm : ∀ t, m (t + 1) = β • m t + (1 - β) • g (t + 1)) (h0 : m 0 = (1 - β) • Vb 0) :
    ∀ t, m t = (1 - β) • Vb t := by
  intro t
  induction t with
  | zero => exact h0
  | succ t ih => rw [hm, hV, ih, smul_add, smul_comm β (1 - β)]

/-- **BatchNorm subgroup: closure.** -/
theorem batchnorm_mul {m o : Type*} [Fintype m] [Fintype o] [DecidableEq m] [DecidableEq o]
    (sv sv' : m → ℝ) (c c' : Matrix m o ℝ) :
    fromBlocks (diagonal sv) c 0 (1 : Matrix o o ℝ) * fromBlocks (diagonal sv') c' 0 1 =
      fromBlocks (diagonal (sv * sv')) (diagonal sv * c' + c) 0 1 := by
  rw [fromBlocks_multiply]
  simp only [Matrix.mul_zero, Matrix.zero_mul, add_zero, Matrix.mul_one, Matrix.one_mul,
    zero_add, diagonal_mul_diagonal]
  rfl

/-- **BatchNorm subgroup: inverses.** -/
theorem batchnorm_inv {m o : Type*} [Fintype m] [Fintype o] [DecidableEq m] [DecidableEq o]
    (sv : m → ℝ) (hs : ∀ i, sv i ≠ 0) (c : Matrix m o ℝ) :
    fromBlocks (diagonal sv) c 0 (1 : Matrix o o ℝ) *
        fromBlocks (diagonal (fun i => (sv i)⁻¹)) (-(diagonal (fun i => (sv i)⁻¹) * c)) 0 1 = 1 := by
  rw [batchnorm_mul, ← fromBlocks_one]
  congr 1
  · rw [← diagonal_one]; congr 1; ext i; exact mul_inv_cancel₀ (hs i)
  · rw [Matrix.mul_neg, ← Matrix.mul_assoc, diagonal_mul_diagonal]
    have : (fun i => sv i * (sv i)⁻¹) = fun _ => (1 : ℝ) := by
      funext i; exact mul_inv_cancel₀ (hs i)
    rw [this, diagonal_one, Matrix.one_mul, neg_add_cancel]

end PsgdProofs.ExtraGaps
