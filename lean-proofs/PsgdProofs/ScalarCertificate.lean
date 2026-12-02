/-
  # Slowest descent §3: the λ_max certificate prefers a scalar
  # ───────────────────────────────────────────────────────────
  Audit 2026-12, post "Slowest Descent Is Point-Mass Whitening" §3, which states
  `λ_max(H) · tr(H⁻¹ Σ) ≥ tr Σ` for every constant `H ≻ 0`, "with equality exactly
  when `H` is a multiple of the identity on the range of `Σ`".

  * `scaled_inverse_sub_one` : with `K = λI − H`, `λH⁻¹ − I = λ⁻¹ (K + K H⁻¹ K)`.
  * `scalar_certificate`     : for `H ≻ 0`, `λI − H ⪰ 0` (so `λ ≥ λ_max(H)`),
                               `Σ = BBᵀ`:  `tr Σ ≤ λ tr(H⁻¹Σ)`, with equality
                               **iff `H Σ = λ Σ`**, i.e. `H` acts as `λ·I` on the
                               range of `Σ` (range inside the top eigenspace when
                               `λ = λ_max`).
  * `post_equality_condition_counterexample` : `H = diag(1,2)`, `Σ = diag(1,0)`,
                               `λ_max = 2`.  `H` is `1·I` on `range Σ`, yet
                               `λ_max tr(H⁻¹Σ) = 2 ≠ 1 = tr Σ`.  So "a multiple of
                               the identity" must read "`λ_max(H)` times the identity".
  * `traceless_symm_pos_direction` : a nonzero traceless symmetric matrix has a
                               direction with positive Rayleigh quotient (general `n`;
                               the post's footnote proves the 2×2 instance).
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.Module
import Mathlib.Data.Real.StarOrdered
import PsgdProofs.WhiteningGlobalMin

open Matrix

namespace PsgdProofs.ScalarCertificate

open PsgdProofs.WhiteningGlobalMin

variable {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k]

theorem scaled_inverse_sub_one (H : Matrix n n ℝ) (hH : IsUnit H.det) (lam : ℝ)
    (hlam : lam ≠ 0) :
    lam • H⁻¹ - 1 = lam⁻¹ • ((lam • 1 - H) + (lam • 1 - H) * H⁻¹ * (lam • 1 - H)) := by
  have h1 : H * H⁻¹ = 1 := Matrix.mul_nonsing_inv H hH
  have h2 : H⁻¹ * H = 1 := Matrix.nonsing_inv_mul H hH
  have e : (lam • 1 - H) * H⁻¹ * (lam • 1 - H) = (lam * lam) • H⁻¹ - (2 * lam) • 1 + H := by
    simp only [Matrix.sub_mul, Matrix.mul_sub, smul_mul_assoc, mul_smul_comm, Matrix.one_mul,
      Matrix.mul_one, h1, h2, smul_smul, Matrix.mul_assoc]
    module
  rw [e]
  have : lam⁻¹ * lam = 1 := inv_mul_cancel₀ hlam
  have : lam⁻¹ * (lam * lam) = lam := by field_simp
  simp only [smul_add, smul_sub, smul_smul]
  rw [‹lam⁻¹ * (lam * lam) = lam›, inv_mul_cancel₀ hlam,
    show lam⁻¹ * (2 * lam) = 2 by field_simp]
  module

/-- **The scalar-certificate inequality with its exact equality case.** -/
theorem scalar_certificate (H : Matrix n n ℝ) (hH : H.PosDef) (lam : ℝ) (hlam : 0 < lam)
    (hK : (lam • 1 - H).PosSemidef) (B : Matrix n k ℝ) (Sg : Matrix n n ℝ)
    (hSg : Sg = B * Bᵀ) :
    trace Sg ≤ lam * trace (H⁻¹ * Sg) ∧
      (lam * trace (H⁻¹ * Sg) = trace Sg ↔ H * Sg = lam • Sg) := by
  have hdet : IsUnit H.det := (Matrix.isUnit_iff_isUnit_det H).mp hH.isUnit
  set K := lam • (1 : Matrix n n ℝ) - H with hKdef
  have hKs : Kᵀ = K := hK.isHermitian.eq
  have hid := scaled_inverse_sub_one H hdet lam hlam.ne'
  rw [← hKdef] at hid
  -- the gap as a trace
  have hgap : lam * trace (H⁻¹ * Sg) - trace Sg =
      lam⁻¹ * (trace (Bᵀ * K * B) + trace ((K * B)ᵀ * H⁻¹ * (K * B))) := by
    have : lam * trace (H⁻¹ * Sg) - trace Sg = trace ((lam • H⁻¹ - 1) * Sg) := by
      rw [Matrix.sub_mul, trace_sub, smul_mul_assoc, trace_smul, Matrix.one_mul, smul_eq_mul]
    rw [this, hid, smul_mul_assoc, trace_smul, smul_eq_mul, Matrix.add_mul, trace_add, hSg]
    congr 2
    · rw [← Matrix.mul_assoc, Matrix.trace_mul_comm, ← Matrix.mul_assoc]
    · rw [transpose_mul, hKs, ← Matrix.mul_assoc, Matrix.trace_mul_comm]
      simp only [Matrix.mul_assoc]
  have n1 : 0 ≤ trace (Bᵀ * K * B) := trace_conj_nonneg K hK B
  have n2 : 0 ≤ trace ((K * B)ᵀ * H⁻¹ * (K * B)) :=
    trace_conj_nonneg H⁻¹ hH.inv.posSemidef (K * B)
  have hli : 0 < lam⁻¹ := inv_pos.mpr hlam
  refine ⟨by nlinarith, ⟨fun heq => ?_, fun hHS => ?_⟩⟩
  · have hz : lam⁻¹ * (trace (Bᵀ * K * B) + trace ((K * B)ᵀ * H⁻¹ * (K * B))) = 0 := by
      linarith
    have hsum : trace (Bᵀ * K * B) + trace ((K * B)ᵀ * H⁻¹ * (K * B)) = 0 := by
      rcases mul_eq_zero.mp hz with h | h
      · exact absurd h hli.ne'
      · exact h
    have hKB : K * B = 0 := trace_conj_eq_zero H⁻¹ hH.inv (K * B) (by linarith)
    have hKS : K * Sg = 0 := by rw [hSg, ← Matrix.mul_assoc, hKB, Matrix.zero_mul]
    rw [hKdef, Matrix.sub_mul, smul_mul_assoc, Matrix.one_mul] at hKS
    exact (sub_eq_zero.mp hKS).symm
  · have hKS : K * Sg = 0 := by
      rw [hKdef, Matrix.sub_mul, smul_mul_assoc, Matrix.one_mul, hHS, sub_self]
    have : lam * trace (H⁻¹ * Sg) - trace Sg = 0 := by
      have e2 : lam * trace (H⁻¹ * Sg) - trace Sg = trace ((lam • H⁻¹ - 1) * Sg) := by
        rw [Matrix.sub_mul, trace_sub, smul_mul_assoc, trace_smul, Matrix.one_mul, smul_eq_mul]
      rw [e2, hid, smul_mul_assoc, Matrix.add_mul, Matrix.mul_assoc (K * H⁻¹), hKS]
      simp
    linarith

/-- **Counterexample to the post's equality condition as worded.** -/
theorem post_equality_condition_counterexample :
    let H : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![1, 2]
    let Sg : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![1, 0]
    -- `λ_max(H) = 2`: `2I − H ⪰ 0` and `2` is attained on `e₂`
    ((2 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) - H).PosSemidef ∧
      H *ᵥ ![0, 1] = (2 : ℝ) • ![0, 1] ∧
      -- `H` is a multiple (1) of the identity on the range of `Σ`
      H * Sg = (1 : ℝ) • Sg ∧
      -- yet the bound is strict
      2 * trace (H⁻¹ * Sg) = 2 ∧ trace Sg = 1 := by
  intro H Sg
  have hinv : H⁻¹ = diagonal ![1, 1 / 2] := by
    apply Matrix.inv_eq_left_inv
    simp only [H, diagonal_mul_diagonal]
    rw [← diagonal_one]
    congr 1
    ext i; fin_cases i <;> norm_num
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have : (2 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) - H = diagonal ![1, 0] := by
      ext i j; fin_cases i <;> fin_cases j <;> simp [H] <;> norm_num
    rw [this]
    apply PosSemidef.diagonal
    intro i; fin_cases i <;> simp
  · ext i; fin_cases i <;> simp [H, mulVec, dotProduct, Fin.sum_univ_two]
  · ext i j; fin_cases i <;> fin_cases j <;> simp [H, Sg]
  · rw [hinv]; simp [Sg, trace, Fin.sum_univ_two]
  · simp [Sg, trace, Fin.sum_univ_two]

/-- **Traceless symmetric ⇒ positive direction (general `n`).**  A nonzero symmetric
    matrix with zero trace has a vector with `vᵀ A v > 0`, hence (being symmetric) a
    positive eigenvalue. -/
theorem traceless_symm_pos_direction (A : Matrix n n ℝ) (hA : Aᵀ = A) (htr : trace A = 0)
    (hne : A ≠ 0) : ∃ v : n → ℝ, 0 < v ⬝ᵥ (A *ᵥ v) := by
  by_cases hd : ∃ i, 0 < A i i
  · obtain ⟨i, hi⟩ := hd
    refine ⟨Pi.single i 1, ?_⟩
    simpa [mulVec_single, single_dotProduct] using hi
  · push_neg at hd
    have hz : ∀ i, A i i = 0 := by
      have hsum : ∑ i, (-A i i) = 0 := by
        have h0 : ∑ i, A i i = 0 := htr
        rw [Finset.sum_neg_distrib, h0, neg_zero]
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => neg_nonneg.mpr (hd i))).mp hsum
      intro i; linarith [this i (Finset.mem_univ _)]
    obtain ⟨i, j, hij⟩ : ∃ i j, A i j ≠ 0 := by
      by_contra h; push_neg at h; exact hne (Matrix.ext h)
    have hji : A j i = A i j := by
      have := congrFun (congrFun hA i) j; simpa [transpose_apply] using this
    have hne' : i ≠ j := fun h => hij (by subst h; exact hz i)
    refine ⟨Pi.single i 1 + Pi.single j (A i j), ?_⟩
    simp only [mulVec_add, dotProduct_add, add_dotProduct, mulVec_single, single_dotProduct,
      Pi.single_apply, if_neg hne', if_neg (Ne.symm hne'), if_pos rfl]
    simp only [mul_one, one_mul, hz, hji, mul_zero, zero_mul, add_zero, zero_add]
    have : 0 < A i j * A i j := mul_self_pos.mpr hij
    simp [Matrix.col_apply, hz, hji]
    nlinarith

end PsgdProofs.ScalarCertificate
