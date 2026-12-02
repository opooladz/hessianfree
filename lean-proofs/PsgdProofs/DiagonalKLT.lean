/-
# Diagonal between Kronecker factors; KLT = whitening reweighted; mode whitening

* Diagonal-between-the-triangles:
  `exact_representation` (`H = R diag(d) Rᵀ`, `R` orthogonal ⇒ `Q = Rᵀ`, `Σ = diag(d)⁻¹`
  gives `QᵀΣQ = H⁻¹`, with the Kronecker instance `kron_exact_representation`);
  `kron_diag_rigid` (`A ⊗ B` diagonal with `A, B ≻ 0` ⇒ `A`, `B` diagonal: no pure Kronecker
  preconditioner is `H⁻¹` unless the spectrum is Kronecker);
  `newton_pair_stationary`; `diag_gauge_invariant`, `diag_gauge_stats`
  (the diagonal gauge `(Q, σ) ↦ (DQ, σ/δ²)` leaves `P` and the closed-form refit fixed);
  `kron_upper_triangular` (Kronecker of upper-triangular is upper-triangular, lexicographic).
* KLT (`klt_amplification_identity`): for `Q = U diag(q) Uᵀ` (`U` orthogonal, `q > 0`) and any
  symmetric `Σ`, `[UᵀEU]_ab = a(q_a/q_b) [UᵀRU]_ab` with `E = ⅛(QF + FQ) − I`,
  `R = Q²ΣQ² − I`; consequences `klt_inner_pos` (`⟨E,R⟩ = Σ a R² > 0` for `R ≠ 0`),
  `klt_same_stationary` (`E = 0 ⇔ R = 0`) and `klt_commuting` (`E = R` when `UᵀΣU` is diagonal).
* Mode whitening (`mode_whitening_iff`): with `P_a² = S_a⁻¹`, the KL-Shampoo fixed point
  `S_a = M_a / d_b` holds iff `P_a M_a P_a = d_b I` (the soap-qeq / KL-Shampoo "same target").
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.IsDiag
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Data.Real.StarOrdered
import PsgdProofs.KLSoapMoments
import PsgdProofs.KltAmplification
import PsgdProofs.WhiteningGauge

open Matrix Kronecker

set_option linter.unusedSectionVars false

namespace PsgdProofs.DiagonalKLT

variable {n : Type*} [Fintype n] [DecidableEq n]

lemma diag_inv' (δ : n → ℝ) (hδ : ∀ i, δ i ≠ 0) :
    (diagonal δ)⁻¹ = diagonal (fun i => (δ i)⁻¹) := by
  apply inv_eq_right_inv
  rw [diagonal_mul_diagonal, ← diagonal_one]
  congr 1; ext i; exact mul_inv_cancel₀ (hδ i)

/-! ## Diagonal between Kronecker factors -/

/-- **Exact representation.**  If `H = R diag(d) Rᵀ` with `R` orthogonal and `dᵢ ≠ 0`, then
    `Q = Rᵀ`, `Σ = diag(d)⁻¹` give `QᵀΣQ = H⁻¹`. -/
theorem exact_representation (R : Matrix n n ℝ) (d : n → ℝ) (hR : Rᵀ * R = 1)
    (hd : ∀ i, d i ≠ 0) :
    (Rᵀ)ᵀ * (diagonal d)⁻¹ * Rᵀ = (R * diagonal d * Rᵀ)⁻¹ := by
  have hdu : IsUnit (diagonal d).det := by
    rw [det_diagonal]; exact IsUnit.mk0 _ (Finset.prod_ne_zero_iff.mpr fun i _ => hd i)
  rw [transpose_transpose, PsgdProofs.KLSoapMoments.conj_inv _ R hR hdu]

/-- Kronecker instance: `R = R₁ ⊗ R₂` with orthogonal factors. -/
theorem kron_exact_representation {m : Type*} [Fintype m] [DecidableEq m]
    (R₁ : Matrix n n ℝ) (R₂ : Matrix m m ℝ) (d : n × m → ℝ) (h₁ : R₁ᵀ * R₁ = 1)
    (h₂ : R₂ᵀ * R₂ = 1) (hd : ∀ i, d i ≠ 0) :
    ((R₁ ⊗ₖ R₂)ᵀ)ᵀ * (diagonal d)⁻¹ * (R₁ ⊗ₖ R₂)ᵀ =
      ((R₁ ⊗ₖ R₂) * diagonal d * (R₁ ⊗ₖ R₂)ᵀ)⁻¹ :=
  exact_representation _ d (WhiteningGauge.kronecker_orthogonal R₁ R₂ h₁ h₂) hd

/-- **Kronecker diagonal rigidity.**  If `A ⊗ B` is diagonal with `A, B ≻ 0`, both factors are
    diagonal.  Hence a pure Kronecker `K₁ ⊗ K₂` equals `(R₁⊗R₂) diag(d) (R₁⊗R₂)ᵀ` in the
    `R₁ ⊗ R₂` basis only if `d` is a Kronecker (outer-product) vector. -/
theorem kron_diag_rigid {m : Type*} [Fintype m] [DecidableEq m] [Nonempty n] [Nonempty m]
    (A : Matrix n n ℝ) (B : Matrix m m ℝ) (hA : A.PosDef) (hB : B.PosDef)
    (h : (A ⊗ₖ B).IsDiag) : A.IsDiag ∧ B.IsDiag := by
  obtain ⟨j0⟩ := (inferInstance : Nonempty m)
  obtain ⟨i0⟩ := (inferInstance : Nonempty n)
  refine ⟨fun i i' hii => ?_, fun j j' hjj => ?_⟩
  · have := @h (i, j0) (i', j0) (fun e => hii (Prod.ext_iff.mp e).1)
    simp only [kroneckerMap_apply] at this
    beta_reduce
    exact (mul_eq_zero.mp this).resolve_right (hB.diag_pos).ne'
  · have := @h (i0, j) (i0, j') (fun e => hjj (Prod.ext_iff.mp e).2)
    simp only [kroneckerMap_apply] at this
    beta_reduce
    exact (mul_eq_zero.mp this).resolve_left (hA.diag_pos).ne'

/-- **Newton pairs.**  `P = H⁻¹` solves `P (H Σ̂ H) P = Σ̂` for every `Σ̂`. -/
theorem newton_pair_stationary (H Sg : Matrix n n ℝ) (hH : IsUnit H.det) :
    H⁻¹ * (H * Sg * H) * H⁻¹ = Sg := by
  calc H⁻¹ * (H * Sg * H) * H⁻¹ = (H⁻¹ * H) * Sg * (H * H⁻¹) := by simp only [Matrix.mul_assoc]
    _ = Sg := by rw [nonsing_inv_mul _ hH, mul_nonsing_inv _ hH, Matrix.one_mul, Matrix.mul_one]

/-- **Diagonal gauge.**  `(DQ)ᵀ diag(σ/δ²) (DQ) = Qᵀ diag(σ) Q` for `D = diag(δ)`, `δᵢ ≠ 0`. -/
theorem diag_gauge_invariant (Q : Matrix n n ℝ) (σ δ : n → ℝ) (hδ : ∀ i, δ i ≠ 0) :
    (diagonal δ * Q)ᵀ * diagonal (fun i => σ i / δ i ^ 2) * (diagonal δ * Q) =
      Qᵀ * diagonal σ * Q := by
  rw [transpose_mul, diagonal_transpose]
  have : diagonal δ * diagonal (fun i => σ i / δ i ^ 2) * diagonal δ = diagonal σ := by
    rw [diagonal_mul_diagonal, diagonal_mul_diagonal]
    congr 1; ext i; field_simp [hδ i]
  calc Qᵀ * diagonal δ * diagonal (fun i => σ i / δ i ^ 2) * (diagonal δ * Q)
      = Qᵀ * (diagonal δ * diagonal (fun i => σ i / δ i ^ 2) * diagonal δ) * Q := by
        simp only [Matrix.mul_assoc]
    _ = Qᵀ * diagonal σ * Q := by rw [this]

/-- The refit statistics transform as `a' = δ² a` and `b' = b/δ²`, so the closed-form refit
    `σ⋆ = √(b/a)` becomes `σ⋆/δ²`, which `diag_gauge_invariant` maps back to the same `P`. -/
theorem diag_gauge_stats (Q Sg Sv : Matrix n n ℝ) (δ : n → ℝ) (hδ : ∀ i, δ i ≠ 0) (i : n) :
    (diagonal δ * Q * Sg * (diagonal δ * Q)ᵀ) i i = δ i ^ 2 * (Q * Sg * Qᵀ) i i ∧
      (((diagonal δ * Q)⁻¹)ᵀ * Sv * (diagonal δ * Q)⁻¹) i i =
        ((Q⁻¹)ᵀ * Sv * Q⁻¹) i i / δ i ^ 2 := by
  have hdu : IsUnit (diagonal δ).det := by
    rw [det_diagonal]; exact IsUnit.mk0 _ (Finset.prod_ne_zero_iff.mpr fun i _ => hδ i)
  constructor
  · rw [transpose_mul, diagonal_transpose]
    have : diagonal δ * Q * Sg * (Qᵀ * diagonal δ) = diagonal δ * (Q * Sg * Qᵀ) * diagonal δ := by
      simp only [Matrix.mul_assoc]
    rw [this, mul_diagonal, diagonal_mul]; ring
  · rw [Matrix.mul_inv_rev, diag_inv' δ hδ, transpose_mul, diagonal_transpose]
    have : diagonal (fun i => (δ i)⁻¹) * (Q⁻¹)ᵀ * Sv * (Q⁻¹ * diagonal (fun i => (δ i)⁻¹)) =
        diagonal (fun i => (δ i)⁻¹) * ((Q⁻¹)ᵀ * Sv * Q⁻¹) * diagonal (fun i => (δ i)⁻¹) := by
      simp only [Matrix.mul_assoc]
    rw [this, mul_diagonal, diagonal_mul]
    field_simp [hδ i]

/-- **Triangular Kronecker.**  If `T₁`, `T₂` are upper triangular then `T₁ ⊗ T₂` is upper
    triangular for the lexicographic order on pairs, with diagonal `T₁ᵢᵢ T₂ⱼⱼ`. -/
theorem kron_upper_triangular {m : Type*} [LinearOrder n] [LinearOrder m]
    (T₁ : Matrix n n ℝ) (T₂ : Matrix m m ℝ) (h₁ : ∀ i i', i' < i → T₁ i i' = 0)
    (h₂ : ∀ j j', j' < j → T₂ j j' = 0) (i i' : n) (j j' : m)
    (hlex : i' < i ∨ (i' = i ∧ j' < j)) :
    (T₁ ⊗ₖ T₂) (i, j) (i', j') = 0 := by
  rw [kroneckerMap_apply]
  rcases hlex with h | ⟨rfl, h⟩
  · rw [h₁ i i' h, zero_mul]
  · rw [h₂ j j' h, mul_zero]

/-! ## KLT: the amplification identity -/

/-- `F = Q³Σ + Q²ΣQ + QΣQ² + ΣQ³`. -/
def kltF (Q Sg : Matrix n n ℝ) : Matrix n n ℝ :=
  Q * Q * Q * Sg + Q * Q * Sg * Q + Q * Sg * Q * Q + Sg * Q * Q * Q

/-- The KLT gradient in the QUAD chart, `E = ⅛(QF + FQ) − I`. -/
noncomputable def kltE (Q Sg : Matrix n n ℝ) : Matrix n n ℝ :=
  (1 / 8 : ℝ) • (Q * kltF Q Sg + kltF Q Sg * Q) - 1

/-- Criterion 3's QUAD residual `R = Q²ΣQ² − I`. -/
def quadR (Q Sg : Matrix n n ℝ) : Matrix n n ℝ := Q * Q * Sg * Q * Q - 1

/-- Conjugation by an orthogonal `U` (with `U Uᵀ = I`) is multiplicative. -/
lemma cU (U X Y : Matrix n n ℝ) (hU : Uᵀ * U = 1) :
    U * X * Uᵀ * (U * Y * Uᵀ) = U * (X * Y) * Uᵀ := by
  calc U * X * Uᵀ * (U * Y * Uᵀ) = U * (X * (Uᵀ * U) * Y) * Uᵀ := by
        simp only [Matrix.mul_assoc]
    _ = U * (X * Y) * Uᵀ := by rw [hU, Matrix.mul_one]

lemma kltE_conj (U D S : Matrix n n ℝ) (hU : Uᵀ * U = 1) (hU' : U * Uᵀ = 1) :
    kltE (U * D * Uᵀ) (U * S * Uᵀ) = U * kltE D S * Uᵀ := by
  have c := fun X Y => cU U X Y hU
  unfold kltE kltF
  simp only [c, Matrix.mul_add, Matrix.add_mul, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul,
    Matrix.smul_mul, Matrix.mul_one, hU']

lemma quadR_conj (U D S : Matrix n n ℝ) (hU : Uᵀ * U = 1) (hU' : U * Uᵀ = 1) :
    quadR (U * D * Uᵀ) (U * S * Uᵀ) = U * quadR D S * Uᵀ := by
  have c := fun X Y => cU U X Y hU
  unfold quadR
  simp only [c, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, hU']

lemma kltE_diag_apply (q : n → ℝ) (S : Matrix n n ℝ) (a b : n) :
    kltE (diagonal q) S a b =
      (1 / 8 : ℝ) * ((q a + q b) * (q a ^ 3 + q a ^ 2 * q b + q a * q b ^ 2 + q b ^ 3)) * S a b -
        (1 : Matrix n n ℝ) a b := by
  unfold kltE kltF
  simp only [Matrix.mul_add, Matrix.add_mul, diagonal_mul_diagonal, sub_apply, smul_apply,
    add_apply, diagonal_mul, mul_diagonal, smul_eq_mul]
  ring

lemma quadR_diag_apply (q : n → ℝ) (S : Matrix n n ℝ) (a b : n) :
    quadR (diagonal q) S a b = q a ^ 2 * q b ^ 2 * S a b - (1 : Matrix n n ℝ) a b := by
  unfold quadR
  simp only [diagonal_mul_diagonal, sub_apply, diagonal_mul, mul_diagonal]
  ring

/-- **The amplification identity, eigenbasis form** (KLT post, eq. after line 62).  For
    `Q = U diag(q) Uᵀ` with `U` orthogonal and `q > 0`, and any `Σ`,
    `[UᵀEU]_ab = a(q_a/q_b) [UᵀRU]_ab`. -/
theorem klt_amplification_identity (U Sg : Matrix n n ℝ) (q : n → ℝ) (hU : Uᵀ * U = 1)
    (hq : ∀ i, 0 < q i) (a b : n) :
    (Uᵀ * kltE (U * diagonal q * Uᵀ) Sg * U) a b =
      PsgdProofs.KltAmplification.amplification (q a / q b) * (Uᵀ * quadR (U * diagonal q * Uᵀ) Sg * U) a b := by
  have hU' : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  have hS : Sg = U * (Uᵀ * Sg * U) * Uᵀ := by
    simp only [← Matrix.mul_assoc, hU', Matrix.one_mul]
    rw [Matrix.mul_assoc, hU', Matrix.mul_one]
  have strip : ∀ X : Matrix n n ℝ, Uᵀ * (U * X * Uᵀ) * U = X := by
    intro X
    calc Uᵀ * (U * X * Uᵀ) * U = (Uᵀ * U) * X * (Uᵀ * U) := by simp only [Matrix.mul_assoc]
      _ = X := by rw [hU, Matrix.one_mul, Matrix.mul_one]
  rw [hS, kltE_conj U _ _ hU hU', quadR_conj U _ _ hU hU', strip, strip, kltE_diag_apply,
    quadR_diag_apply]
  have ha := hq a
  have hb := hq b
  by_cases hab : a = b
  · subst hab
    rw [div_self ha.ne', one_apply_eq]
    unfold PsgdProofs.KltAmplification.amplification
    ring
  · rw [one_apply_ne hab, sub_zero, sub_zero]
    unfold PsgdProofs.KltAmplification.amplification
    field_simp
    ring

/-- `E` and `R` in `Q`'s eigen-coordinates. -/
noncomputable def kltEe (U Sg : Matrix n n ℝ) (q : n → ℝ) : Matrix n n ℝ :=
  Uᵀ * kltE (U * diagonal q * Uᵀ) Sg * U

/-- `R` in `Q`'s eigen-coordinates. -/
def quadRe (U Sg : Matrix n n ℝ) (q : n → ℝ) : Matrix n n ℝ :=
  Uᵀ * quadR (U * diagonal q * Uᵀ) Sg * U

/-- Frobenius pairings are invariant under orthogonal conjugation. -/
theorem frob_conj_invariant (U E R : Matrix n n ℝ) (hU : Uᵀ * U = 1) :
    trace ((Uᵀ * E * U)ᵀ * (Uᵀ * R * U)) = trace (Eᵀ * R) := by
  have hU' : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  rw [transpose_mul, transpose_mul, transpose_transpose]
  calc trace (Uᵀ * (Eᵀ * U) * (Uᵀ * R * U)) = trace (Uᵀ * (Eᵀ * (U * Uᵀ) * R) * U) := by
        simp only [Matrix.mul_assoc]
    _ = trace (Eᵀ * R) := by
        rw [hU', Matrix.mul_one, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hU', Matrix.one_mul]

/-- **QUAD descends KLT.**  `⟨E, R⟩ = Σ_ab a(q_a/q_b) R_ab² ≥ Σ R_ab²`, strictly positive
    whenever `R ≠ 0` (eigen-coordinates; `frob_conj_invariant` transports it back). -/
theorem klt_inner_pos (U Sg : Matrix n n ℝ) (q : n → ℝ) (hU : Uᵀ * U = 1)
    (hq : ∀ i, 0 < q i) :
    ∑ a, ∑ b, kltEe U Sg q a b * quadRe U Sg q a b =
        ∑ a, ∑ b, PsgdProofs.KltAmplification.amplification (q a / q b) * quadRe U Sg q a b ^ 2 ∧
      (quadRe U Sg q ≠ 0 → 0 < ∑ a, ∑ b, kltEe U Sg q a b * quadRe U Sg q a b) := by
  have hid : ∀ a b, kltEe U Sg q a b = PsgdProofs.KltAmplification.amplification (q a / q b) * quadRe U Sg q a b :=
    fun a b => klt_amplification_identity U Sg q hU hq a b
  have heq : ∑ a, ∑ b, kltEe U Sg q a b * quadRe U Sg q a b =
      ∑ a, ∑ b, PsgdProofs.KltAmplification.amplification (q a / q b) * quadRe U Sg q a b ^ 2 := by
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    rw [hid]; ring
  refine ⟨heq, fun hR => ?_⟩
  rw [heq]
  obtain ⟨a0, b0, hne⟩ : ∃ a b, quadRe U Sg q a b ≠ 0 := by
    by_contra h; push Not at h; exact hR (Matrix.ext h)
  have hterm : ∀ a b, 0 ≤ PsgdProofs.KltAmplification.amplification (q a / q b) * quadRe U Sg q a b ^ 2 :=
    fun a b => mul_nonneg (le_trans zero_le_one
      (PsgdProofs.KltAmplification.amplification_ge_one _ (div_pos (hq a) (hq b)))) (sq_nonneg _)
  have hpos : 0 < PsgdProofs.KltAmplification.amplification (q a0 / q b0) * quadRe U Sg q a0 b0 ^ 2 :=
    mul_pos (lt_of_lt_of_le zero_lt_one
      (PsgdProofs.KltAmplification.amplification_ge_one _ (div_pos (hq a0) (hq b0)))) (by positivity)
  calc (0 : ℝ) < ∑ b, PsgdProofs.KltAmplification.amplification (q a0 / q b) * quadRe U Sg q a0 b ^ 2 :=
        lt_of_lt_of_le hpos (Finset.single_le_sum (fun b _ => hterm a0 b) (Finset.mem_univ b0))
    _ ≤ ∑ a, ∑ b, PsgdProofs.KltAmplification.amplification (q a / q b) * quadRe U Sg q a b ^ 2 :=
        Finset.single_le_sum (fun a _ => Finset.sum_nonneg fun b _ => hterm a b)
          (Finset.mem_univ a0)

/-- **Same stationary points.**  `E = 0 ⇔ R = 0`. -/
theorem klt_same_stationary (U Sg : Matrix n n ℝ) (q : n → ℝ) (hU : Uᵀ * U = 1)
    (hq : ∀ i, 0 < q i) :
    kltE (U * diagonal q * Uᵀ) Sg = 0 ↔ quadR (U * diagonal q * Uᵀ) Sg = 0 := by
  have hU' : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  have back : ∀ X : Matrix n n ℝ, U * (Uᵀ * X * U) * Uᵀ = X := by
    intro X
    calc U * (Uᵀ * X * U) * Uᵀ = (U * Uᵀ) * X * (U * Uᵀ) := by simp only [Matrix.mul_assoc]
      _ = X := by rw [hU', Matrix.one_mul, Matrix.mul_one]
  have hid := klt_amplification_identity U Sg q hU hq
  constructor
  · intro hE
    have h0 : quadRe U Sg q = 0 := by
      ext a b
      have := hid a b
      rw [hE, Matrix.mul_zero, Matrix.zero_mul, zero_apply] at this
      have hpos := lt_of_lt_of_le zero_lt_one
        (PsgdProofs.KltAmplification.amplification_ge_one _ (div_pos (hq a) (hq b)))
      exact (mul_eq_zero.mp this.symm).resolve_left hpos.ne'
    rw [← back (quadR _ Sg)]
    show U * quadRe U Sg q * Uᵀ = 0
    rw [h0, Matrix.mul_zero, Matrix.zero_mul]
  · intro hR
    have h0 : kltEe U Sg q = 0 := by
      ext a b
      have := hid a b
      rw [hR, Matrix.mul_zero, Matrix.zero_mul, zero_apply, mul_zero] at this
      exact this
    rw [← back (kltE _ Sg)]
    show U * kltEe U Sg q * Uᵀ = 0
    rw [h0, Matrix.mul_zero, Matrix.zero_mul]

/-- **Commuting case.**  If `Σ` is diagonal in `Q`'s eigenbasis, then `E = R`. -/
theorem klt_commuting (U Sg : Matrix n n ℝ) (q : n → ℝ) (hU : Uᵀ * U = 1)
    (hdiag : ∀ a b, a ≠ b → (Uᵀ * Sg * U) a b = 0) :
    kltE (U * diagonal q * Uᵀ) Sg = quadR (U * diagonal q * Uᵀ) Sg := by
  have hU' : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  have hS : Sg = U * (Uᵀ * Sg * U) * Uᵀ := by
    simp only [← Matrix.mul_assoc, hU', Matrix.one_mul]
    rw [Matrix.mul_assoc, hU', Matrix.mul_one]
  rw [hS, kltE_conj U _ _ hU hU', quadR_conj U _ _ hU hU']
  congr 2
  ext a b
  rw [kltE_diag_apply, quadR_diag_apply]
  by_cases hab : a = b
  · subst hab; ring
  · rw [hdiag a b hab]; ring

/-! ## Mode whitening (KL-Shampoo / KL-SOAP fixed point) -/

/-- **Claim 2 ⇔ mode whitening, general `C`.**  With `P_a` symmetric, `P_a P_a = S_a⁻¹`
    (`S_a` invertible) and `d_b ≠ 0`: the KL-Shampoo fixed point `S_a = M_a / d_b` holds iff
    `P_a M_a P_a = d_b I`. -/
theorem mode_whitening_iff {a : Type*} [Fintype a] [DecidableEq a]
    (Ma Sa Pa : Matrix a a ℝ) (db : ℝ) (hSa : IsUnit Sa.det)
    (hPa : Pa * Pa = Sa⁻¹) (hdb : db ≠ 0) :
    Sa = (1 / db) • Ma ↔ Pa * Ma * Pa = db • 1 := by
  have hPPu : IsUnit (Pa * Pa).det := by rw [hPa]; exact isUnit_nonsing_inv_det Sa hSa
  have hPu : IsUnit Pa.det := by
    rw [det_mul] at hPPu; exact isUnit_of_mul_isUnit_left hPPu
  have hSaPP : Sa = (Pa * Pa)⁻¹ := by rw [hPa, nonsing_inv_nonsing_inv _ hSa]
  have hp1 : Pa * Pa⁻¹ = 1 := mul_nonsing_inv _ hPu
  have hp2 : Pa⁻¹ * Pa = 1 := nonsing_inv_mul _ hPu
  have key : Pa * Sa * Pa = 1 := by
    rw [hSaPP, Matrix.mul_inv_rev]
    calc Pa * (Pa⁻¹ * Pa⁻¹) * Pa = (Pa * Pa⁻¹) * (Pa⁻¹ * Pa) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hp1, hp2, Matrix.one_mul]
  constructor
  · intro h
    have hM : Ma = db • Sa := by rw [h, smul_smul, mul_one_div_cancel hdb, one_smul]
    rw [hM, Matrix.mul_smul, Matrix.smul_mul, key]
  · intro h
    have hM : Ma = db • (Pa⁻¹ * Pa⁻¹) := by
      have := congrArg (fun X => Pa⁻¹ * X * Pa⁻¹) h
      simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one] at this
      rw [← this]
      calc Ma = (Pa⁻¹ * Pa) * Ma * (Pa * Pa⁻¹) := by rw [hp1, hp2, Matrix.one_mul, Matrix.mul_one]
        _ = Pa⁻¹ * (Pa * Ma * Pa) * Pa⁻¹ := by simp only [Matrix.mul_assoc]
    rw [hM, smul_smul, one_div_mul_cancel hdb, one_smul, hSaPP, Matrix.mul_inv_rev]

end PsgdProofs.DiagonalKLT
