/-
# Rectangular Newton–Schulz, rectangular polar action, stability scalars, tall-block obstruction

* `ns_rect_strict_contraction` — rectangular `X`, `E = I − XᵀX`, `X⁺ = ½X(3I − XᵀX)`:
  in the **spectral norm** `‖E⁺‖ ≤ ¾‖E‖² + ¼‖E‖³`, and `0 < ‖E‖ < 1 ⇒ ‖E⁺‖ < ‖E‖`
  (generalized-psgd / muon-steepest / streaming-svd: rectangular, spectral, strict).
* `polar_identification` — `P` symmetric, `P (MᵀM) P = c I` ⇒ `(MP)ᵀ(MP) = c I` (rectangular `M`).
* `rect_polar_action` — thin SVD `X = U diag(s) Vᵀ` (`U` square orthogonal, `VᵀV = I`, `s > 0`):
  the unique SPD `K` with `K (XXᵀ) K = I` is `U diag(1/s) Uᵀ`, and `K X = U Vᵀ`
  (muon-is-psgd: `√n (XXᵀ)^{-1/2} X = √n U Vᵀ`, now rectangular).
* `scqr_defect` — `RᵀR = XᵀX + δI` ⇒ `(XR⁻¹)ᵀ(XR⁻¹) = I − δ R⁻ᵀR⁻¹`.
* `mode_contracts_iff`, `damped_step_stable_iff`, `damping_ratio_bound` — streaming-svd scalars.
* `tall_block_fixes`, `tall_block_kills` — symmetry-compatible tall-block obstruction.
* `one_sided_corner_value` — `B = √v R⁻¹`, `R R = DᵀD`: `B DᵀD B = v I` and value `2√v tr R`.
* `signed_perm_diag` — signed permutations conjugate diagonals to diagonals.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.IsDiag
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Data.Real.StarOrdered
import PsgdProofs.AuditScalars
import PsgdProofs.CompositionalRiccati
import PsgdProofs.KLSoapMoments

open Matrix

set_option linter.unusedSectionVars false

namespace PsgdProofs.StiefelPolarGaps

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-! ## Rectangular Newton–Schulz in the spectral norm -/

open scoped Matrix.Norms.L2Operator in
/-- **Strict contraction, rectangular, spectral norm.** -/
theorem ns_rect_strict_contraction (X : Matrix m n ℝ) :
    ‖(1 : Matrix n n ℝ) - ((1 / 2 : ℝ) • (X * (3 - Xᵀ * X)))ᵀ * ((1 / 2 : ℝ) • (X * (3 - Xᵀ * X)))‖
        ≤ 3 / 4 * ‖1 - Xᵀ * X‖ ^ 2 + 1 / 4 * ‖1 - Xᵀ * X‖ ^ 3 ∧
      (0 < ‖1 - Xᵀ * X‖ → ‖1 - Xᵀ * X‖ < 1 →
        ‖(1 : Matrix n n ℝ) - ((1 / 2 : ℝ) • (X * (3 - Xᵀ * X)))ᵀ *
          ((1 / 2 : ℝ) • (X * (3 - Xᵀ * X)))‖ < ‖1 - Xᵀ * X‖) := by
  rw [PsgdProofs.AuditScalars.ns_rect_gram_half]
  set E := (1 : Matrix n n ℝ) - Xᵀ * X
  have e3 : E * E * (3 + E) = (3 : ℝ) • (E * E) + E * E * E := by
    rw [Matrix.mul_add]
    congr 1
    rw [show (3 : Matrix n n ℝ) = (3 : ℝ) • (1 : Matrix n n ℝ) by
      ext i j; by_cases h : i = j <;> simp [h, Matrix.ofNat_apply]]
    rw [Matrix.mul_smul, Matrix.mul_one]
  have hb : ‖(1 / 4 : ℝ) • (E * E * (3 + E))‖ ≤ 3 / 4 * ‖E‖ ^ 2 + 1 / 4 * ‖E‖ ^ 3 := by
    rw [e3, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 4)]
    have h1 : ‖(3 : ℝ) • (E * E)‖ ≤ 3 * (‖E‖ * ‖E‖) := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      exact mul_le_mul_of_nonneg_left (norm_mul_le E E) (by norm_num)
    have h2 : ‖E * E * E‖ ≤ ‖E‖ * ‖E‖ * ‖E‖ :=
      (norm_mul_le _ _).trans (mul_le_mul_of_nonneg_right (norm_mul_le E E) (norm_nonneg _))
    have h3 := norm_add_le ((3 : ℝ) • (E * E)) (E * E * E)
    nlinarith [norm_nonneg E]
  refine ⟨hb, fun h0 h1 => lt_of_le_of_lt hb ?_⟩
  nlinarith [mul_pos h0 h0, mul_pos (mul_pos h0 h0) (sub_pos.mpr h1)]

/-! ## Rectangular polar action -/

/-- **Polar identification (rectangular).**  If `P` is symmetric and `P (MᵀM) P = c I`, the
    columns of `MP` are orthogonal with squared norm `c`. -/
theorem polar_identification (M : Matrix m n ℝ) (P : Matrix n n ℝ) (c : ℝ) (hP : Pᵀ = P)
    (h : P * (Mᵀ * M) * P = c • 1) : (M * P)ᵀ * (M * P) = c • 1 ∧ (P * Mᵀ)ᵀ = M * P := by
  refine ⟨?_, by rw [transpose_mul, hP, transpose_transpose]⟩
  rw [transpose_mul, hP, ← h]; simp only [Matrix.mul_assoc]

/-- **The rectangular polar action** (full row rank, thin SVD `X = U diag(s) Vᵀ` with
    `U` orthogonal `m×m`, `VᵀV = I`, `s > 0`): `K = U diag(1/s) Uᵀ` is the unique SPD solution
    of `K (XXᵀ) K = I` (i.e. `K = (XXᵀ)^{-1/2}`), and `K X = U Vᵀ`. -/
theorem rect_polar_action (U : Matrix m m ℝ) (V : Matrix n m ℝ) (s : m → ℝ) (hU : Uᵀ * U = 1)
    (hV : Vᵀ * V = 1) (hs : ∀ i, 0 < s i) :
    let X := U * diagonal s * Vᵀ
    let K := U * diagonal (fun i => (s i)⁻¹) * Uᵀ
    K.PosDef ∧ K * (X * Xᵀ) * K = 1 ∧ K * X = U * Vᵀ ∧
      ∀ K' : Matrix m m ℝ, K'.PosDef → K' * (X * Xᵀ) * K' = 1 → K' = K := by
  intro X K
  have hU' : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  have cU : ∀ a b : m → ℝ, (U * diagonal a * Uᵀ) * (U * diagonal b * Uᵀ) =
      U * diagonal (a * b) * Uᵀ := by
    intro a b
    calc (U * diagonal a * Uᵀ) * (U * diagonal b * Uᵀ) =
        U * (diagonal a * (Uᵀ * U) * diagonal b) * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = U * diagonal (a * b) * Uᵀ := by rw [hU, Matrix.mul_one, diagonal_mul_diagonal]; rfl
  have hXX : X * Xᵀ = U * diagonal (s * s) * Uᵀ := by
    show U * diagonal s * Vᵀ * (U * diagonal s * Vᵀ)ᵀ = _
    rw [transpose_mul, transpose_mul, transpose_transpose, diagonal_transpose]
    calc U * diagonal s * Vᵀ * (V * (diagonal s * Uᵀ)) =
        U * (diagonal s * (Vᵀ * V) * diagonal s) * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = U * diagonal (s * s) * Uᵀ := by rw [hV, Matrix.mul_one, diagonal_mul_diagonal]; rfl
  have hinj : ∀ (W : Matrix m m ℝ), Wᵀ * W = 1 → Function.Injective W.mulVec := by
    intro W hW x y hxy
    have := congrArg (fun v => Wᵀ *ᵥ v) hxy
    simp only [mulVec_mulVec, hW, one_mulVec] at this
    exact this
  have conjPD : ∀ a : m → ℝ, (∀ i, 0 < a i) → (U * diagonal a * Uᵀ).PosDef := by
    intro a ha
    have hd : (diagonal a).PosDef := PosDef.diagonal ha
    have := hd.conjTranspose_mul_mul_same (B := Uᵀ) (hinj Uᵀ (by rw [transpose_transpose]; exact hU'))
    rwa [conjTranspose_eq_transpose_of_trivial, transpose_transpose] at this
  have hK : K.PosDef := conjPD _ (fun i => inv_pos.mpr (hs i))
  have hKeq : K * (X * Xᵀ) * K = 1 := by
    show U * diagonal (fun i => (s i)⁻¹) * Uᵀ * (X * Xᵀ) * (U * diagonal (fun i => (s i)⁻¹) * Uᵀ) = 1
    rw [hXX, cU, cU]
    have : ((fun i => (s i)⁻¹) * (s * s) * fun i => (s i)⁻¹) = fun _ => (1 : ℝ) := by
      funext i; simp only [Pi.mul_apply]; field_simp [(hs i).ne']
    rw [this, diagonal_one, Matrix.mul_one, hU']
  refine ⟨hK, hKeq, ?_, fun K' hK' hK'eq => ?_⟩
  · show U * diagonal (fun i => (s i)⁻¹) * Uᵀ * (U * diagonal s * Vᵀ) = U * Vᵀ
    calc U * diagonal (fun i => (s i)⁻¹) * Uᵀ * (U * diagonal s * Vᵀ) =
        U * (diagonal (fun i => (s i)⁻¹) * (Uᵀ * U) * diagonal s) * Vᵀ := by
          simp only [Matrix.mul_assoc]
      _ = U * Vᵀ := by
          rw [hU, Matrix.mul_one, diagonal_mul_diagonal]
          have : (fun i => (s i)⁻¹ * s i) = fun _ => (1 : ℝ) := by
            funext i; exact inv_mul_cancel₀ (hs i).ne'
          rw [this, diagonal_one, Matrix.mul_one]
  · have hH : (X * Xᵀ).PosDef := by rw [hXX]; exact conjPD _ (fun i => mul_pos (hs i) (hs i))
    obtain ⟨R, _, huniq⟩ := PsgdProofs.CompositionalRiccati.riccati_exists_unique (X * Xᵀ) 1 hH
      PosDef.one
    exact (huniq K' ⟨hK', hK'eq⟩).trans (huniq K ⟨hK, hKeq⟩).symm

/-! ## Shifted Cholesky-QR defect -/

/-- **SCQR defect.**  If `RᵀR = XᵀX + δI` (`R` invertible), then
    `(XR⁻¹)ᵀ(XR⁻¹) = I − δ R⁻ᵀR⁻¹`. -/
theorem scqr_defect (X : Matrix m n ℝ) (R : Matrix n n ℝ) (δ : ℝ) (hR : IsUnit R.det)
    (h : Rᵀ * R = Xᵀ * X + δ • 1) :
    (X * R⁻¹)ᵀ * (X * R⁻¹) = 1 - δ • ((R⁻¹)ᵀ * R⁻¹) := by
  have hXX : Xᵀ * X = Rᵀ * R - δ • 1 := by rw [h]; abel
  have h1 : R * R⁻¹ = 1 := mul_nonsing_inv _ hR
  have h2 : (R⁻¹)ᵀ * Rᵀ = 1 := by rw [← transpose_mul, h1, transpose_one]
  rw [transpose_mul]
  calc (R⁻¹)ᵀ * Xᵀ * (X * R⁻¹) = (R⁻¹)ᵀ * (Xᵀ * X) * R⁻¹ := by simp only [Matrix.mul_assoc]
    _ = 1 - δ • ((R⁻¹)ᵀ * R⁻¹) := by
        rw [hXX, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul]
        congr 1
        calc (R⁻¹)ᵀ * (Rᵀ * R) * R⁻¹ = ((R⁻¹)ᵀ * Rᵀ) * (R * R⁻¹) := by
              simp only [Matrix.mul_assoc]
          _ = 1 := by rw [h1, h2, Matrix.one_mul]

/-! ## Streaming-svd stability scalars -/

/-- **One mode of the cubic.**  For `σ > 0` and `e = σ² − 1`, `e⁺ = ¼e²(e − 3)` contracts,
    `|e⁺| < |e|`, iff `σ < √5` and `σ ≠ 1`. -/
theorem mode_contracts_iff (σ : ℝ) (hσ : 0 < σ) :
    |(σ ^ 2 - 1) ^ 2 * ((σ ^ 2 - 1) - 3) / 4| < |σ ^ 2 - 1| ↔ σ < Real.sqrt 5 ∧ σ ≠ 1 := by
  set e := σ ^ 2 - 1 with he
  have hrewrite : e ^ 2 * (e - 3) / 4 = e * (e * (e - 3) / 4) := by ring
  rw [hrewrite, abs_mul]
  have h5 : σ < Real.sqrt 5 ↔ σ ^ 2 < 5 := by
    constructor
    · intro h
      have := mul_self_lt_mul_self hσ.le h
      rw [Real.mul_self_sqrt (by norm_num)] at this; nlinarith
    · intro h; exact Real.lt_sqrt_of_sq_lt h
  rw [h5]
  by_cases he0 : e = 0
  · have : σ = 1 := by
      have : σ ^ 2 = 1 := by linarith
      nlinarith [sq_nonneg (σ - 1), sq_nonneg (σ + 1)]
    simp [he0, this]
  · have hpos : 0 < |e| := abs_pos.mpr he0
    have hne1 : σ ≠ 1 := fun h1 => he0 (by rw [he, h1]; norm_num)
    rw [mul_lt_iff_lt_one_right hpos, abs_lt]
    constructor
    · rintro ⟨_, h2⟩
      refine ⟨?_, hne1⟩
      nlinarith
    · rintro ⟨h2, _⟩
      constructor
      · nlinarith [sq_nonneg (e - 3 / 2)]
      · have h4 : (0 : ℝ) < 4 - e := by rw [he]; linarith
        have h5' : (0 : ℝ) < e + 1 := by rw [he]; nlinarith
        nlinarith [mul_pos h4 h5']

/-- **Damped scalar step.**  With `c = √r + 1/√r` (`r > 0`) and `μ > 0`,
    `|1 − μc| < 1 ⇔ μ < 2/c`. -/
theorem damped_step_stable_iff (r μ : ℝ) (hr : 0 < r) (hμ : 0 < μ) :
    |1 - μ * (Real.sqrt r + 1 / Real.sqrt r)| < 1 ↔ μ < 2 / (Real.sqrt r + 1 / Real.sqrt r) := by
  have hs : 0 < Real.sqrt r := Real.sqrt_pos.mpr hr
  set c := Real.sqrt r + 1 / Real.sqrt r with hc
  have hcpos : 0 < c := by positivity
  rw [abs_lt, lt_div_iff₀ hcpos]
  constructor
  · rintro ⟨h1, _⟩; linarith
  · intro h; constructor
    · linarith
    · nlinarith [mul_pos hμ hcpos]

/-- **Damping ratio.**  For `0 ≤ b ≤ a` and `δ > 0`, `(a+δ)/(b+δ) ≤ 1 + a/δ`. -/
theorem damping_ratio_bound (a b δ : ℝ) (hb : 0 ≤ b) (hba : b ≤ a) (hδ : 0 < δ) :
    (a + δ) / (b + δ) ≤ 1 + a / δ := by
  have h : 0 ≤ a + δ := by linarith
  rw [div_le_iff₀ (by linarith)]
  · have : (1 + a / δ) * (b + δ) = (a + δ) + (a + δ) * b / δ := by field_simp; ring
    rw [this]
    have : 0 ≤ (a + δ) * b / δ := div_nonneg (mul_nonneg h hb) hδ.le
    linarith

/-! ## The tall-block obstruction (symmetry-compatible) -/

/-- (i) If `ZᵀG = 0`, every group element `I + ZK` fixes `G` under `G ↦ P⁻ᵀ`-type action:
    `(I + ZK)ᵀ G = G`. -/
theorem tall_block_fixes {v k d : Type*} [Fintype v] [Fintype k] [DecidableEq v]
    (Z : Matrix v k ℝ) (G : Matrix v d ℝ) (hZG : Zᵀ * G = 0) (K : Matrix k v ℝ) :
    (1 + Z * K)ᵀ * G = G := by
  rw [transpose_add, transpose_one, Matrix.add_mul, Matrix.one_mul, transpose_mul,
    Matrix.mul_assoc, hZG, Matrix.mul_zero, add_zero]

/-- (ii) If `Z ≠ 0` and `Z K Δ = 0` for every `K`, then `Δ = 0`.  Together with (i): an
    equivariant state-free map must vanish on every gradient with `col(G)^⊥ ≠ 0`. -/
theorem tall_block_kills {v k d : Type*} [Fintype v] [Fintype k] [DecidableEq k] [DecidableEq v]
    (Z : Matrix v k ℝ) (Δ : Matrix v d ℝ) (hZ : Z ≠ 0) (h : ∀ K : Matrix k v ℝ, Z * K * Δ = 0) :
    Δ = 0 := by
  obtain ⟨a, b, hab⟩ : ∃ a b, Z a b ≠ 0 := by
    by_contra hc; push Not at hc; exact hZ (Matrix.ext hc)
  ext c e
  have := congrFun (congrFun (h (single b c 1)) a) e
  rw [Matrix.mul_assoc, Matrix.mul_apply, Finset.sum_eq_single b
    (fun x _ hx => by simp [hx]) (by simp),
    single_mul_apply_same, one_mul, zero_apply] at this
  rw [zero_apply]
  exact (mul_eq_zero.mp this).resolve_left hab

/-! ## One-sided dense corner value -/

/-- `B = √v R⁻¹` with `R` symmetric invertible and `R R = DᵀD` gives `B DᵀD B = v I` and
    `tr(B DᵀD) + v tr B⁻¹ = 2√v tr R`. -/
theorem one_sided_corner_value (R G : Matrix n n ℝ) (v : ℝ) (hv : 0 < v) (hR : IsUnit R.det)
    (hRG : R * R = G) :
    let B := Real.sqrt v • R⁻¹
    B * G * B = v • 1 ∧ trace (B * G) + v * trace B⁻¹ = 2 * Real.sqrt v * trace R := by
  intro B
  have hs : 0 < Real.sqrt v := Real.sqrt_pos.mpr hv
  have hss : Real.sqrt v * Real.sqrt v = v := Real.mul_self_sqrt hv.le
  have h1 : R * R⁻¹ = 1 := mul_nonsing_inv _ hR
  have h2 : R⁻¹ * R = 1 := nonsing_inv_mul _ hR
  have hBinv : B⁻¹ = (Real.sqrt v)⁻¹ • R := by
    apply inv_eq_right_inv
    show Real.sqrt v • R⁻¹ * ((Real.sqrt v)⁻¹ • R) = 1
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hs.ne', one_smul, h2]
  constructor
  · show Real.sqrt v • R⁻¹ * G * (Real.sqrt v • R⁻¹) = v • 1
    rw [← hRG, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, hss]
    congr 1
    calc R⁻¹ * (R * R) * R⁻¹ = (R⁻¹ * R) * (R * R⁻¹) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [h1, h2, Matrix.one_mul]
  · rw [hBinv, trace_smul, smul_eq_mul]
    show trace (Real.sqrt v • R⁻¹ * G) + _ = _
    rw [← hRG, Matrix.smul_mul, trace_smul, smul_eq_mul, ← Matrix.mul_assoc, h2, Matrix.one_mul]
    have : v * ((Real.sqrt v)⁻¹ * trace R) = Real.sqrt v * trace R := by
      calc v * ((Real.sqrt v)⁻¹ * trace R) =
          (Real.sqrt v * Real.sqrt v) * ((Real.sqrt v)⁻¹ * trace R) := by rw [hss]
        _ = Real.sqrt v * trace R := by field_simp
    rw [this]; ring

/-! ## Signed permutations preserve the diagonal family -/

/-- `M = D_s P_σ` (entries `s i · [σ i = k]`) conjugates every diagonal to a diagonal. -/
theorem signed_perm_diag (σ : Equiv.Perm n) (s a : n → ℝ) :
    (Matrix.of (fun i k => if σ i = k then s i else 0) * diagonal a *
      (Matrix.of (fun i k => if σ i = k then s i else 0))ᵀ).IsDiag := by
  intro i j hij
  simp only [Matrix.mul_apply, of_apply, transpose_apply]
  refine Finset.sum_eq_zero fun k _ => ?_
  by_cases h1 : σ i = k
  · by_cases h2 : σ j = k
    · exact absurd (σ.injective (h1.trans h2.symm)) hij
    · simp [h2]
  · simp [h1]

end PsgdProofs.StiefelPolarGaps
