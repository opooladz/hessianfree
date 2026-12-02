/-
# Two criteria, one preconditioner: the surgery algebra (two-criteria-one-preconditioner)

General statements (any dimension, no commutation assumptions):

* PCGrad on vectors (`proj`, `surgery`): each projected gradient is orthogonal to the
  *other* original (`proj_orth`); the combined update ascends neither criterion to first
  order (`surgery_no_ascent`), in the conflicting and the non-conflicting case.
* Column-wise PCGrad on matrices (`colSurgery`): the per-column guarantees
  (`colSurgery_no_ascent`) and closure of the upper-triangular subalgebra
  (`colSurgery_triangular`).
* Subspace reconciler: the correction `(A₁ˢ − A₁)Vᵀ + (A₂ˢ − A₂)Vᵀ` lies in `span V` when
  `VᵀV = I` (`subspace_correction_in_span`); at `V = I` it reproduces column PCGrad
  (`subspace_full_rank`).
* Metric anchor: `tr P + tr P⁻¹ ≥ 2 dim` with equality iff `P = I` (`anchor_unique_min`), and
  the rank-2 estimator's mean is `2Q − 2Q⁻ᵀQ⁻¹Q⁻ᵀ` under `E[wwᵀ] = I`
  (`anchor_estimator_mean`; that this is the gradient is `CriterionGradient.anchor_gradient`).
* Nonsingularity bound: `‖E‖ ≤ 1`, `|μ| < 1` ⇒ `I − μE` invertible in any complete normed
  algebra (`one_sub_smul_isUnit`), in particular for the spectral norm
  (`one_sub_smul_isUnit_l2`); `‖Q₊Q⁻¹ − I‖ = |μ|‖E‖` (`relative_move`); `μ = 1` can be
  singular (`mu_one_singular`).
* Analytic probe moments (`probe_moment_left`, `probe_moment_right`) and the transpose trap
  (`transpose_trap`).
* Secant noise model: the general second-moment expansion (`secant_moment_expand`), the clean
  `H E[δθδθᵀ] Hᵀ + 2σ²I` law (`secant_moment_clean`) and the SGD cross term
  `+ησ²(HP + PHᵀ)` (`secant_moment_sgd`); the noise moves the scalar secant target down
  (`secant_target_decreases`).
* `blend_is_mixed_gradient`: a fixed positive combination of criterion gradients is the
  gradient of the same combination of criteria.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.FDeriv.Add
import PsgdProofs.WhiteningGlobalMin

open Matrix Finset

set_option linter.unusedSectionVars false

/-- Expectation commutes with fixed left/right factors. -/
lemma sum_conj {Ω a b c e : Type*} [Fintype Ω] [Fintype b] [Fintype c] (p : Ω → ℝ)
    (A : Matrix a b ℝ) (X : Ω → Matrix b c ℝ) (B : Matrix c e ℝ) :
    ∑ ω, p ω • (A * X ω * B) = A * (∑ ω, p ω • X ω) * B := by
  rw [Matrix.mul_sum, Matrix.sum_mul]
  refine Finset.sum_congr rfl fun ω _ => ?_
  rw [Matrix.mul_smul, Matrix.smul_mul]

namespace PsgdProofs.ReconcileSurgery

variable {m : Type*} [Fintype m]

/-! ## PCGrad on vectors -/

/-- Project `u` off `v`: `u − (u·v / v·v) v`. -/
noncomputable def proj (u v : m → ℝ) : m → ℝ := u - ((u ⬝ᵥ v) / (v ⬝ᵥ v)) • v

/-- PCGrad on a pair: on conflict (`u·v < 0`) project each off the other and add;
    otherwise add. -/
noncomputable def surgery (u v : m → ℝ) : m → ℝ :=
  if u ⬝ᵥ v < 0 then proj u v + proj v u else u + v

lemma self_ne_zero_of_neg {u v : m → ℝ} (h : u ⬝ᵥ v < 0) : v ⬝ᵥ v ≠ 0 := by
  intro h0
  have : v = 0 := dotProduct_self_eq_zero.mp h0
  rw [this, dotProduct_zero] at h
  exact lt_irrefl _ h

/-- The projected gradient is orthogonal to the other original gradient. -/
theorem proj_orth (u v : m → ℝ) (hv : v ⬝ᵥ v ≠ 0) : proj u v ⬝ᵥ v = 0 := by
  unfold proj
  rw [sub_dotProduct, smul_dotProduct, smul_eq_mul, div_mul_cancel₀ _ hv, sub_self]

/-- `proj u v · u = ‖proj u v‖² ≥ 0`. -/
theorem proj_dot_self (u v : m → ℝ) (hv : v ⬝ᵥ v ≠ 0) :
    proj u v ⬝ᵥ u = proj u v ⬝ᵥ proj u v := by
  have hu : u = proj u v + ((u ⬝ᵥ v) / (v ⬝ᵥ v)) • v := by unfold proj; abel
  rw [show proj u v ⬝ᵥ u = proj u v ⬝ᵥ (proj u v + ((u ⬝ᵥ v) / (v ⬝ᵥ v)) • v) by rw [← hu]]
  rw [dotProduct_add, dotProduct_smul, proj_orth u v hv, smul_zero, add_zero]

lemma dot_self_nonneg (x : m → ℝ) : 0 ≤ x ⬝ᵥ x :=
  sum_nonneg fun i _ => mul_self_nonneg (x i)

/-- **PCGrad ascends neither criterion (first order).**  The combined update `c` satisfies
    `c·u ≥ 0` and `c·v ≥ 0`, so the step `−μc` does not increase either criterion to first
    order.  General dimension, both branches. -/
theorem surgery_no_ascent (u v : m → ℝ) :
    0 ≤ surgery u v ⬝ᵥ u ∧ 0 ≤ surgery u v ⬝ᵥ v := by
  unfold surgery
  split_ifs with h
  · have hv := self_ne_zero_of_neg h
    have hu : u ⬝ᵥ u ≠ 0 := self_ne_zero_of_neg (u := v) (by rw [dotProduct_comm]; exact h)
    refine ⟨?_, ?_⟩
    · rw [add_dotProduct, proj_dot_self u v hv, proj_orth v u hu, add_zero]
      exact dot_self_nonneg _
    · rw [add_dotProduct, proj_dot_self v u hu, proj_orth u v hv, zero_add]
      exact dot_self_nonneg _
  · push Not at h
    refine ⟨?_, ?_⟩
    · rw [add_dotProduct, dotProduct_comm v u]
      linarith [dot_self_nonneg u]
    · rw [add_dotProduct]
      linarith [dot_self_nonneg v]

/-- On conflict, each projected gradient is orthogonal to the other original. -/
theorem surgery_orth (u v : m → ℝ) (h : u ⬝ᵥ v < 0) :
    proj u v ⬝ᵥ v = 0 ∧ proj v u ⬝ᵥ u = 0 :=
  ⟨proj_orth u v (self_ne_zero_of_neg h),
    proj_orth v u (self_ne_zero_of_neg (u := v) (by rw [dotProduct_comm]; exact h))⟩

/-! ## Column-wise PCGrad on matrices -/

/-- Column `j` of a matrix. -/
def col {n : Type*} (E : Matrix m n ℝ) (j : n) : m → ℝ := fun i => E i j

/-- Column-wise PCGrad: apply `surgery` to each pair of columns. -/
noncomputable def colSurgery {n : Type*} (E₁ E₂ : Matrix m n ℝ) : Matrix m n ℝ :=
  Matrix.of fun i j => surgery (col E₁ j) (col E₂ j) i

theorem colSurgery_no_ascent {n : Type*} (E₁ E₂ : Matrix m n ℝ) (j : n) :
    0 ≤ col (colSurgery E₁ E₂) j ⬝ᵥ col E₁ j ∧ 0 ≤ col (colSurgery E₁ E₂) j ⬝ᵥ col E₂ j :=
  surgery_no_ascent (col E₁ j) (col E₂ j)

/-- The surgery is a per-entry combination of the two inputs, so it vanishes where both do. -/
lemma surgery_apply_zero (u v : m → ℝ) (i : m) (hu : u i = 0) (hv : v i = 0) :
    surgery u v i = 0 := by
  unfold surgery proj
  split_ifs <;> simp [hu, hv]

/-- **Triangular closure.**  If both gradients are upper triangular, so is the
    column-wise PCGrad combination: the group constraint is never violated. -/
theorem colSurgery_triangular [LinearOrder m] (E₁ E₂ : Matrix m m ℝ)
    (h₁ : ∀ i j, j < i → E₁ i j = 0) (h₂ : ∀ i j, j < i → E₂ i j = 0) :
    ∀ i j, j < i → colSurgery E₁ E₂ i j = 0 := fun i j hij =>
  surgery_apply_zero _ _ i (h₁ i j hij) (h₂ i j hij)

/-! ## The subspace reconciler -/

/-- **Closure in `span V`.**  With orthonormal columns (`VᵀV = I`), the correction
    `(A₁ˢ − A₁)Vᵀ + (A₂ˢ − A₂)Vᵀ` is unchanged by the projector `V Vᵀ`. -/
theorem subspace_correction_in_span {r : Type*} [Fintype r] [DecidableEq r]
    (V : Matrix m r ℝ) (hV : Vᵀ * V = 1) (A₁ A₁s A₂ A₂s : Matrix m r ℝ) :
    ((A₁s - A₁) * Vᵀ + (A₂s - A₂) * Vᵀ) * V * Vᵀ = (A₁s - A₁) * Vᵀ + (A₂s - A₂) * Vᵀ := by
  rw [Matrix.add_mul, Matrix.add_mul, Matrix.mul_assoc (A₁s - A₁), hV, Matrix.mul_assoc (A₂s - A₂),
    hV, Matrix.mul_one, Matrix.mul_one]

/-- **Full rank, `V = I`, gate open:** the subspace reconciler (column mask `dⱼ < 0`, as in
    column PCGrad) reproduces column PCGrad exactly, for every pattern of conflicting columns. -/
theorem subspace_full_rank [DecidableEq m] (E₁ E₂ : Matrix m m ℝ) :
    let A₁s := Matrix.of fun i j =>
      if col E₁ j ⬝ᵥ col E₂ j < 0 then proj (col E₁ j) (col E₂ j) i else E₁ i j
    let A₂s := Matrix.of fun i j =>
      if col E₁ j ⬝ᵥ col E₂ j < 0 then proj (col E₂ j) (col E₁ j) i else E₂ i j
    (E₁ + E₂) + (A₁s - E₁ * 1) * (1 : Matrix m m ℝ)ᵀ + (A₂s - E₂ * 1) * (1 : Matrix m m ℝ)ᵀ =
      colSurgery E₁ E₂ := by
  intro A₁s A₂s
  ext i j
  simp only [transpose_one, Matrix.mul_one, add_apply, sub_apply, colSurgery, of_apply, surgery,
    A₁s, A₂s]
  split_ifs with h
  · simp only [Pi.add_apply]; ring
  · simp only [Pi.add_apply, col]; ring

/-! ## The metric anchor is Li's criterion one level up -/

/-- `tr P + tr P⁻¹ ≥ 2 tr I`, with equality iff `P = I`. -/
theorem anchor_unique_min [DecidableEq m] (P : Matrix m m ℝ) (hP : P.PosDef) :
    2 * trace (1 : Matrix m m ℝ) ≤ trace P + trace P⁻¹ ∧
      (trace P + trace P⁻¹ = 2 * trace (1 : Matrix m m ℝ) ↔ P = 1) := by
  have h := PsgdProofs.WhiteningGlobalMin.whitening_global_min P 1 1 hP transpose_one
    (by rw [Matrix.mul_one])
  rw [Matrix.mul_one] at h
  refine ⟨h.1, ⟨fun heq => ?_, fun h1 => ?_⟩⟩
  · have := h.2.mp heq
    have hdet : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det P).mp hP.isUnit
    have := congrArg (fun A => A⁻¹) this
    simp only [inv_one, Matrix.nonsing_inv_nonsing_inv _ hdet] at this
    exact this.symm
  · rw [h1, inv_one]; ring

/-- **The rank-2 estimator's mean.**  If `E[w wᵀ] = I` (finite weighted sum over
    `Ω`, `w` as a column), then for invertible `Q`, with `s = Q⁻ᵀ w`, `t = Q⁻¹ s`,
    `E[2 (Qw) wᵀ − 2 s tᵀ] = 2Q − 2 Q⁻ᵀ Q⁻¹ Q⁻ᵀ` (`= 2Q − 2Q(QᵀQ)⁻²`). -/
theorem anchor_estimator_mean [DecidableEq m] {Ω k : Type*} [Fintype Ω] [Fintype k]
    (p : Ω → ℝ) (w : Ω → Matrix m k ℝ) (hw : ∑ ω, p ω • (w ω * (w ω)ᵀ) = 1)
    (Q : Matrix m m ℝ) :
    ∑ ω, p ω • ((2 : ℝ) • (Q * w ω) * (w ω)ᵀ -
        (2 : ℝ) • ((Q⁻¹)ᵀ * w ω) * (Q⁻¹ * ((Q⁻¹)ᵀ * w ω))ᵀ) =
      (2 : ℝ) • Q - (2 : ℝ) • ((Q⁻¹)ᵀ * Q⁻¹ * (Q⁻¹)ᵀ) := by
  have e : ∀ ω, (2 : ℝ) • (Q * w ω) * (w ω)ᵀ -
      (2 : ℝ) • ((Q⁻¹)ᵀ * w ω) * (Q⁻¹ * ((Q⁻¹)ᵀ * w ω))ᵀ =
      (2 : ℝ) • (Q * (w ω * (w ω)ᵀ)) -
        (2 : ℝ) • ((Q⁻¹)ᵀ * (w ω * (w ω)ᵀ) * (Q⁻¹ * (Q⁻¹)ᵀ)ᵀ) := by
    intro ω
    rw [transpose_mul, transpose_mul, transpose_mul]
    simp only [Matrix.smul_mul, Matrix.mul_assoc]
  simp_rw [e, smul_sub, sum_sub_distrib, smul_comm (p _) (2 : ℝ), ← smul_sum]
  have l1 : ∑ ω, p ω • (Q * (w ω * (w ω)ᵀ)) = Q := by
    have := sum_conj p Q (fun ω => w ω * (w ω)ᵀ) (1 : Matrix m m ℝ)
    simp only [Matrix.mul_one] at this
    rw [this, hw, Matrix.mul_one]
  have l2 : ∑ ω, p ω • ((Q⁻¹)ᵀ * (w ω * (w ω)ᵀ) * (Q⁻¹ * (Q⁻¹)ᵀ)ᵀ) =
      (Q⁻¹)ᵀ * Q⁻¹ * (Q⁻¹)ᵀ := by
    rw [sum_conj p (Q⁻¹)ᵀ (fun ω => w ω * (w ω)ᵀ), hw, Matrix.mul_one, transpose_mul,
      transpose_transpose, Matrix.mul_assoc]
  rw [l1, l2]

/-- The mean equals `2Q − 2 Q (QᵀQ)⁻¹ (QᵀQ)⁻¹`, the form of the anchor's gradient. -/
theorem anchor_mean_form [DecidableEq m] (Q : Matrix m m ℝ) (hQ : IsUnit Q.det) :
    (Q⁻¹)ᵀ * Q⁻¹ * (Q⁻¹)ᵀ = Q * ((Qᵀ * Q)⁻¹ * (Qᵀ * Q)⁻¹) := by
  rw [Matrix.mul_inv_rev, ← transpose_nonsing_inv]
  have h1 : Q * Q⁻¹ = 1 := mul_nonsing_inv _ hQ
  simp only [← Matrix.mul_assoc, h1, Matrix.one_mul]

/-! ## The nonsingularity bound -/

/-- **Nonsingularity bound.**  In any complete normed `ℝ`-algebra, `‖E‖ ≤ 1` and `|μ| < 1`
    make `1 − μE` invertible. -/
theorem one_sub_smul_isUnit {R : Type*} [NormedRing R] [NormedAlgebra ℝ R] [CompleteSpace R]
    (E : R) (hE : ‖E‖ ≤ 1) (μ : ℝ) (hμ : |μ| < 1) : IsUnit (1 - μ • E) := by
  apply isUnit_one_sub_of_norm_lt_one
  calc ‖μ • E‖ ≤ ‖μ‖ * ‖E‖ := norm_smul_le μ E
    _ ≤ |μ| * 1 := by rw [Real.norm_eq_abs]; exact mul_le_mul_of_nonneg_left hE (abs_nonneg μ)
    _ < 1 := by rw [mul_one]; exact hμ

open scoped Matrix.Norms.L2Operator in
/-- The same bound for real matrices with the spectral (`ℓ²` operator) norm. -/
theorem one_sub_smul_isUnit_l2 [DecidableEq m] (E : Matrix m m ℝ) (hE : ‖E‖ ≤ 1) (μ : ℝ)
    (hμ : |μ| < 1) : IsUnit (1 - μ • E) :=
  one_sub_smul_isUnit E hE μ hμ

/-- **Relative move.**  For `Q₊ = (I − μE)Q` with `Q` invertible, `Q₊Q⁻¹ − I = −μE`,
    so in any normed algebra norm `‖Q₊Q⁻¹ − I‖ = |μ| ‖E‖` (`= μ` at `‖E‖ = 1`, `μ ≥ 0`). -/
theorem relative_move {R : Type*} [NormedRing R] [NormedAlgebra ℝ R] (E Q Qi : R)
    (hQ : Q * Qi = 1) (μ : ℝ) :
    (1 - μ • E) * Q * Qi - 1 = -(μ • E) ∧ ‖(1 - μ • E) * Q * Qi - 1‖ = |μ| * ‖E‖ := by
  have h : (1 - μ • E) * Q * Qi - 1 = -(μ • E) := by
    rw [mul_assoc, hQ, mul_one]; abel
  refine ⟨h, ?_⟩
  rw [h, norm_neg, norm_smul, Real.norm_eq_abs]

/-- The bound is sharp: at `μ = 1` with `E = I` (`‖E‖ = 1`), `I − μE = 0` is singular. -/
theorem mu_one_singular [DecidableEq m] [Nonempty m] :
    ¬ IsUnit ((1 : Matrix m m ℝ) - (1 : ℝ) • (1 : Matrix m m ℝ)) := by
  rw [one_smul, sub_self]
  exact not_isUnit_zero

/-! ## Analytic probe moments (`B = Q₀⁻ᵀ V Q₁⁻¹`) -/

section Probe

variable {n Ω : Type*} [Fintype n] [DecidableEq m] [DecidableEq n] [Fintype Ω]

/-- `E[BBᵀ] = tr((Q₁ᵀQ₁)⁻¹) (Q₀Q₀ᵀ)⁻¹` under the isotropic-probe law `E[V M Vᵀ] = tr(M) I`. -/
theorem probe_moment_left (p : Ω → ℝ) (V : Ω → Matrix m n ℝ)
    (hV : ∀ M : Matrix n n ℝ, ∑ ω, p ω • (V ω * M * (V ω)ᵀ) = trace M • (1 : Matrix m m ℝ))
    (Q₀ : Matrix m m ℝ) (Q₁ : Matrix n n ℝ) :
    ∑ ω, p ω • (((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹) * ((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹)ᵀ) =
      trace ((Q₁ᵀ * Q₁)⁻¹) • (Q₀ * Q₀ᵀ)⁻¹ := by
  have e : ∀ ω, ((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹) * ((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹)ᵀ =
      (Q₀⁻¹)ᵀ * (V ω * (Q₁⁻¹ * (Q₁⁻¹)ᵀ) * (V ω)ᵀ) * Q₀⁻¹ := by
    intro ω
    rw [transpose_mul, transpose_mul, transpose_transpose]
    simp only [Matrix.mul_assoc]
  simp_rw [e]
  rw [sum_conj p (Q₀⁻¹)ᵀ (fun ω => V ω * (Q₁⁻¹ * (Q₁⁻¹)ᵀ) * (V ω)ᵀ), hV,
    Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
  rw [Matrix.mul_inv_rev Q₁ᵀ, Matrix.mul_inv_rev Q₀, transpose_nonsing_inv, transpose_nonsing_inv]

/-- `E[BᵀB] = tr((Q₀ᵀQ₀)⁻¹) (Q₁Q₁ᵀ)⁻¹` under `E[Vᵀ M V] = tr(M) I`. -/
theorem probe_moment_right (p : Ω → ℝ) (V : Ω → Matrix m n ℝ)
    (hV : ∀ M : Matrix m m ℝ, ∑ ω, p ω • ((V ω)ᵀ * M * V ω) = trace M • (1 : Matrix n n ℝ))
    (Q₀ : Matrix m m ℝ) (Q₁ : Matrix n n ℝ) :
    ∑ ω, p ω • (((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹)ᵀ * ((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹)) =
      trace ((Q₀ᵀ * Q₀)⁻¹) • (Q₁ * Q₁ᵀ)⁻¹ := by
  have e : ∀ ω, ((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹)ᵀ * ((Q₀⁻¹)ᵀ * V ω * Q₁⁻¹) =
      (Q₁⁻¹)ᵀ * ((V ω)ᵀ * (Q₀⁻¹ * (Q₀⁻¹)ᵀ) * V ω) * Q₁⁻¹ := by
    intro ω
    rw [transpose_mul, transpose_mul, transpose_transpose]
    simp only [Matrix.mul_assoc]
  simp_rw [e]
  rw [sum_conj p (Q₁⁻¹)ᵀ (fun ω => (V ω)ᵀ * (Q₀⁻¹ * (Q₀⁻¹)ᵀ) * V ω), hV,
    Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
  rw [Matrix.mul_inv_rev Q₀ᵀ, Matrix.mul_inv_rev Q₁, transpose_nonsing_inv, transpose_nonsing_inv]

end Probe

/-- **The transpose trap.**  `Q₀Q₀ᵀ ≠ Q₀ᵀQ₀` in general (`Q₀ = [[1,1],[0,1]]`), so
    `(Q₀Q₀ᵀ)⁻¹` and `(Q₀ᵀQ₀)⁻¹` differ. -/
theorem transpose_trap :
    let Q₀ : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of ![![1, 1], ![0, 1]]
    Q₀ * Q₀ᵀ ≠ Q₀ᵀ * Q₀ := by
  intro Q₀ h
  have := congrFun (congrFun h 0) 0
  simp [Q₀, Matrix.mul_apply, Fin.sum_univ_two] at this

/-! ## The secant noise model -/

section Secant

variable {k Ω : Type*} [Fintype k] [Fintype Ω]

/-- Finite weighted cross-moment `E[X Yᵀ]`. -/
def cross (p : Ω → ℝ) (X Y : Ω → Matrix m k ℝ) : Matrix m m ℝ :=
  ∑ ω, p ω • (X ω * (Y ω)ᵀ)

lemma cross_add_left (p : Ω → ℝ) (X X' Y : Ω → Matrix m k ℝ) :
    cross p (X + X') Y = cross p X Y + cross p X' Y := by
  simp [cross, Matrix.add_mul, smul_add, sum_add_distrib]

lemma cross_add_right (p : Ω → ℝ) (X Y Y' : Ω → Matrix m k ℝ) :
    cross p X (Y + Y') = cross p X Y + cross p X Y' := by
  simp [cross, transpose_add, Matrix.mul_add, smul_add, sum_add_distrib]

lemma cross_neg_left (p : Ω → ℝ) (X Y : Ω → Matrix m k ℝ) :
    cross p (-X) Y = -cross p X Y := by
  simp [cross, Matrix.neg_mul, smul_neg, sum_neg_distrib]

lemma cross_neg_right (p : Ω → ℝ) (X Y : Ω → Matrix m k ℝ) :
    cross p X (-Y) = -cross p X Y := by
  simp [cross, transpose_neg, Matrix.mul_neg, smul_neg, sum_neg_distrib]

lemma cross_mul_left (p : Ω → ℝ) (H : Matrix m m ℝ) (X Y : Ω → Matrix m k ℝ) :
    cross p (fun ω => H * X ω) Y = H * cross p X Y := by
  simp [cross, Matrix.mul_sum, Matrix.mul_smul, Matrix.mul_assoc]

lemma cross_mul_right (p : Ω → ℝ) (H : Matrix m m ℝ) (X Y : Ω → Matrix m k ℝ) :
    cross p X (fun ω => H * Y ω) = cross p X Y * Hᵀ := by
  simp [cross, Matrix.sum_mul, Matrix.smul_mul, transpose_mul, Matrix.mul_assoc]

/-- **General expansion.**  For `δg = H δθ + ξ − ξ'` (`ξ` the current, `ξ'` the previous
    batch noise), `E[δg δgᵀ]` splits into nine cross-moments. -/
theorem secant_moment_expand (p : Ω → ℝ) (H : Matrix m m ℝ) (dθ ξ ξ' : Ω → Matrix m k ℝ) :
    cross p (fun ω => H * dθ ω + ξ ω - ξ' ω) (fun ω => H * dθ ω + ξ ω - ξ' ω) =
      H * cross p dθ dθ * Hᵀ + H * cross p dθ ξ - H * cross p dθ ξ' +
        cross p ξ dθ * Hᵀ + cross p ξ ξ - cross p ξ ξ' -
        cross p ξ' dθ * Hᵀ - cross p ξ' ξ + cross p ξ' ξ' := by
  have hsplit : (fun ω => H * dθ ω + ξ ω - ξ' ω) = (fun ω => H * dθ ω) + ξ + -ξ' := by
    funext ω; simp [sub_eq_add_neg]
  rw [hsplit]
  simp only [cross_add_left, cross_add_right, cross_neg_left, cross_neg_right, cross_mul_left,
    cross_mul_right]
  simp only [Matrix.add_mul, Matrix.neg_mul]
  abel

/-- **Clean law** (independent, isotropic, no cross terms):
    `E[δg δgᵀ] = H E[δθ δθᵀ] Hᵀ + 2σ² I`. -/
theorem secant_moment_clean [DecidableEq m] (p : Ω → ℝ) (H : Matrix m m ℝ)
    (dθ ξ ξ' : Ω → Matrix m k ℝ) (σ : ℝ)
    (h1 : cross p dθ ξ = 0) (h2 : cross p dθ ξ' = 0) (h3 : cross p ξ dθ = 0)
    (h4 : cross p ξ' dθ = 0) (h5 : cross p ξ ξ' = 0) (h6 : cross p ξ' ξ = 0)
    (hξ : cross p ξ ξ = σ ^ 2 • (1 : Matrix m m ℝ))
    (hξ' : cross p ξ' ξ' = σ ^ 2 • (1 : Matrix m m ℝ)) :
    cross p (fun ω => H * dθ ω + ξ ω - ξ' ω) (fun ω => H * dθ ω + ξ ω - ξ' ω) =
      H * cross p dθ dθ * Hᵀ + (2 * σ ^ 2) • (1 : Matrix m m ℝ) := by
  rw [secant_moment_expand, h1, h2, h3, h4, h5, h6, hξ, hξ']
  simp only [Matrix.mul_zero, Matrix.zero_mul]
  module

/-- **The SGD cross term.**  If `δθ = −ηP g_{t−1}` makes `E[δθ ξ'ᵀ] = −ησ² P` (and
    `E[ξ' δθᵀ] = −ησ² Pᵀ`), with the other cross terms zero, then
    `E[δg δgᵀ] = H E[δθδθᵀ] Hᵀ + 2σ²I + ησ²(HP + PᵀHᵀ)`. -/
theorem secant_moment_sgd [DecidableEq m] (p : Ω → ℝ) (H P : Matrix m m ℝ)
    (dθ ξ ξ' : Ω → Matrix m k ℝ) (σ η : ℝ)
    (h1 : cross p dθ ξ = 0) (h3 : cross p ξ dθ = 0) (h5 : cross p ξ ξ' = 0)
    (h6 : cross p ξ' ξ = 0) (hξ : cross p ξ ξ = σ ^ 2 • (1 : Matrix m m ℝ))
    (hξ' : cross p ξ' ξ' = σ ^ 2 • (1 : Matrix m m ℝ))
    (h2 : cross p dθ ξ' = -(η * σ ^ 2) • P) (h4 : cross p ξ' dθ = -(η * σ ^ 2) • Pᵀ) :
    cross p (fun ω => H * dθ ω + ξ ω - ξ' ω) (fun ω => H * dθ ω + ξ ω - ξ' ω) =
      H * cross p dθ dθ * Hᵀ + (2 * σ ^ 2) • (1 : Matrix m m ℝ) +
        (η * σ ^ 2) • (H * P + Pᵀ * Hᵀ) := by
  rw [secant_moment_expand, h1, h2, h3, h4, h5, h6, hξ, hξ']
  simp only [Matrix.mul_zero, Matrix.zero_mul, Matrix.mul_smul, Matrix.smul_mul]
  module

end Secant

/-- In the scalar chart the noise term moves the secant target `q⋆ = (ν/s)^{1/4}` down:
    `s ↦ s + 2σ²` with `σ ≠ 0` strictly decreases it. -/
theorem secant_target_decreases (ν s σ : ℝ) (hν : 0 < ν) (hs : 0 < s) (hσ : σ ≠ 0) :
    (ν / (s + 2 * σ ^ 2)) ^ ((1 : ℝ) / 4) < (ν / s) ^ ((1 : ℝ) / 4) := by
  have hσ2 : 0 < σ ^ 2 := by positivity
  apply Real.rpow_lt_rpow (by positivity) _ (by norm_num)
  exact div_lt_div_of_pos_left hν hs (by linarith)

/-- **`blend` is the λ-mixed criterion's gradient** (per step, normalizers frozen):
    if `c₁, c₂` have derivatives `E₁, E₂` at `x`, then `α c₁ + β c₂` has `α E₁ + β E₂`. -/
theorem blend_is_mixed_gradient {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    (c₁ c₂ : X → ℝ) (E₁ E₂ : X →L[ℝ] ℝ) (x : X) (h₁ : HasFDerivAt c₁ E₁ x)
    (h₂ : HasFDerivAt c₂ E₂ x) (α β : ℝ) :
    HasFDerivAt (fun y => α • c₁ y + β • c₂ y) (α • E₁ + β • E₂) x :=
  (h₁.const_smul α).add (h₂.const_smul β)

end PsgdProofs.ReconcileSurgery
