/-
  # KL-SOAP condition-number claim: the matrix-normal moments
  # ─────────────────────────────────────────────────────────
  Audit 2026-12, post "KL-Shampoo's Target Is PSGD's Mode Whitening" (KL-SOAP
  paragraph).  The post says the paper's Eq. 13 (KL factor has the square root
  of Shampoo's condition number) is exact for a single gradient but fails on
  average: for `G = A^{1/2} Z B^{1/2}`, `E[GGᵀ] = tr(B) A` and, at `R ∝ B`,
  `E[G B⁻¹ Gᵀ] = n A`, both proportional to `A`.

  Expectation is modelled as a finite weighted sum `∑ ω, w ω • X ω` and the
  only property of `Z` used is its second-moment law
      `E[Z M Zᵀ] = tr(M) • I`   for every `M`,
  which holds for i.i.d. standard Gaussian (and Rademacher) entries.  A
  Gaussian is not a finite distribution, so this is stated as a hypothesis;
  `basis_second_moment` shows it is satisfiable (uniform over the scaled
  matrix units `√(mn)·E_ij`, written with unit weights on `E_ij`).

  * `basis_second_moment`  : `∑_{i,j} E_ij M E_ijᵀ = tr(M) • I`.
  * `matrix_normal_moment` : `E[G M Gᵀ] = tr(M B) • A` for `G = S_A Z S_B`.
  * `shampoo_factor`       : `E[G Gᵀ] = tr(B) • A`.
  * `kl_factor`            : `E[G B⁻¹ Gᵀ] = n • A`  (`B` invertible).
  * `kl_soap_same_shape`   : both are positive multiples of `A` (`B ≻ 0`).
  * `single_gradient_kl`   : square case of the single-gradient half,
                             `G = U S Vᵀ`, `R = V S Vᵀ` ⇒ `GᵀG = R R`,
                             `G Gᵀ = U S² Uᵀ`, `G R⁻¹ Gᵀ = U S Uᵀ`.
  Condition numbers are not formalised: "same condition number" is read off
  from proportionality to `A` with a positive constant.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Data.Matrix.Basis

open Matrix

namespace PsgdProofs.KLSoapMoments

variable {m n Ω : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n] [Fintype Ω]

/-- Matrix units realise the second-moment law: `∑_{i,j} E_ij M E_ijᵀ = tr(M) • I`. -/
theorem basis_second_moment (M : Matrix n n ℝ) :
    ∑ p : m × n, single p.1 p.2 (1 : ℝ) * M * (single p.1 p.2 (1 : ℝ))ᵀ =
      trace M • (1 : Matrix m m ℝ) := by
  rw [Fintype.sum_prod_type]
  simp only [transpose_single, single_mul_mul_single, one_mul, mul_one]
  have h : ∀ i : m, ∑ j : n, single i i (M j j) = single i i (trace M) := fun i => by
    ext a b
    simp only [Matrix.sum_apply, single_apply, trace, diag]
    split_ifs <;> simp
  rw [Finset.sum_congr rfl (fun i _ => h i), sum_single_eq_diagonal]
  ext a b
  simp [diagonal, one_apply]

/-- **Matrix-normal second moment.**  If `E[Z M Zᵀ] = tr(M) I` for all `M`, then for
    `G = S_A Z S_B` with symmetric `S_A, S_B`, `E[G M Gᵀ] = tr(M S_B S_B) • (S_A S_A)`. -/
theorem matrix_normal_moment (w : Ω → ℝ) (Z : Ω → Matrix m n ℝ)
    (hZ : ∀ M : Matrix n n ℝ, ∑ ω, w ω • (Z ω * M * (Z ω)ᵀ) = trace M • (1 : Matrix m m ℝ))
    (SA : Matrix m m ℝ) (SB : Matrix n n ℝ) (hSA : SAᵀ = SA) (hSB : SBᵀ = SB)
    (M : Matrix n n ℝ) :
    ∑ ω, w ω • ((SA * Z ω * SB) * M * (SA * Z ω * SB)ᵀ) =
      trace (M * (SB * SB)) • (SA * SA) := by
  have e : ∀ ω, (SA * Z ω * SB) * M * (SA * Z ω * SB)ᵀ =
      SA * (Z ω * (SB * M * SB) * (Z ω)ᵀ) * SA := fun ω => by
    rw [transpose_mul, transpose_mul, hSA, hSB]
    simp only [Matrix.mul_assoc]
  simp_rw [e]
  have hlin : ∑ ω, w ω • (SA * (Z ω * (SB * M * SB) * (Z ω)ᵀ) * SA) =
      SA * (∑ ω, w ω • (Z ω * (SB * M * SB) * (Z ω)ᵀ)) * SA := by
    rw [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [mul_smul_comm, smul_mul_assoc]
  rw [hlin, hZ, mul_smul_comm, smul_mul_assoc, Matrix.mul_one]
  congr 1
  rw [Matrix.mul_assoc SB M SB, Matrix.trace_mul_comm SB (M * SB), Matrix.mul_assoc]

/-- Shampoo's left factor: `E[G Gᵀ] = tr(B) • A`. -/
theorem shampoo_factor (w : Ω → ℝ) (Z : Ω → Matrix m n ℝ)
    (hZ : ∀ M : Matrix n n ℝ, ∑ ω, w ω • (Z ω * M * (Z ω)ᵀ) = trace M • (1 : Matrix m m ℝ))
    (SA : Matrix m m ℝ) (SB : Matrix n n ℝ) (hSA : SAᵀ = SA) (hSB : SBᵀ = SB) :
    ∑ ω, w ω • ((SA * Z ω * SB) * (SA * Z ω * SB)ᵀ) = trace (SB * SB) • (SA * SA) := by
  have := matrix_normal_moment w Z hZ SA SB hSA hSB 1
  simpa only [Matrix.mul_one, Matrix.one_mul] using this

/-- The KL factor at `R = B`: `E[G B⁻¹ Gᵀ] = n • A`, `n` the number of columns. -/
theorem kl_factor (w : Ω → ℝ) (Z : Ω → Matrix m n ℝ)
    (hZ : ∀ M : Matrix n n ℝ, ∑ ω, w ω • (Z ω * M * (Z ω)ᵀ) = trace M • (1 : Matrix m m ℝ))
    (SA : Matrix m m ℝ) (SB : Matrix n n ℝ) (hSA : SAᵀ = SA) (hSB : SBᵀ = SB)
    (hB : IsUnit (SB * SB).det) :
    ∑ ω, w ω • ((SA * Z ω * SB) * (SB * SB)⁻¹ * (SA * Z ω * SB)ᵀ) =
      (Fintype.card n : ℝ) • (SA * SA) := by
  rw [matrix_normal_moment w Z hZ SA SB hSA hSB, Matrix.nonsing_inv_mul _ hB, trace_one]

/-- **Same shape.**  For `B = S_B S_B ≻ 0` (nonempty column index), Shampoo's factor and
    the KL factor are both *positive* multiples of `A = S_A S_A`; hence they have the
    same eigenvectors and the same eigenvalue ratios (condition number). -/
theorem kl_soap_same_shape [Nonempty n] (w : Ω → ℝ) (Z : Ω → Matrix m n ℝ)
    (hZ : ∀ M : Matrix n n ℝ, ∑ ω, w ω • (Z ω * M * (Z ω)ᵀ) = trace M • (1 : Matrix m m ℝ))
    (SA : Matrix m m ℝ) (SB : Matrix n n ℝ) (hSA : SAᵀ = SA) (hSB : SBᵀ = SB)
    (hBpd : (SB * SB).PosDef) :
    (∃ c₁ : ℝ, 0 < c₁ ∧
        ∑ ω, w ω • ((SA * Z ω * SB) * (SA * Z ω * SB)ᵀ) = c₁ • (SA * SA)) ∧
      (∃ c₂ : ℝ, 0 < c₂ ∧
        ∑ ω, w ω • ((SA * Z ω * SB) * (SB * SB)⁻¹ * (SA * Z ω * SB)ᵀ) = c₂ • (SA * SA)) := by
  have hB : IsUnit (SB * SB).det := (Matrix.isUnit_iff_isUnit_det _).mp hBpd.isUnit
  refine ⟨⟨_, hBpd.trace_pos, shampoo_factor w Z hZ SA SB hSA hSB⟩,
    ⟨_, ?_, kl_factor w Z hZ SA SB hSA hSB hB⟩⟩
  exact_mod_cast Fintype.card_pos

/-- `R = V S Vᵀ` has inverse `V S⁻¹ Vᵀ` when `V` is orthogonal. -/
theorem conj_inv (S V : Matrix n n ℝ) (hV : Vᵀ * V = 1) (hS : IsUnit S.det) :
    (V * S * Vᵀ)⁻¹ = V * S⁻¹ * Vᵀ := by
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.mp hV
  apply Matrix.inv_eq_right_inv
  calc V * S * Vᵀ * (V * S⁻¹ * Vᵀ) = V * (S * (Vᵀ * V) * S⁻¹) * Vᵀ := by
        simp only [Matrix.mul_assoc]
    _ = 1 := by rw [hV, Matrix.mul_one, Matrix.mul_nonsing_inv _ hS, Matrix.mul_one, hV']

/-- **Single-gradient half (square case).**  For `G = U S Vᵀ` with `U, V` orthogonal and
    `S` symmetric invertible, `R = V S Vᵀ` satisfies `Gᵀ G = R R`
    (so `R = (GᵀG)^{1/2}` when `S ⪰ 0`), Shampoo's factor is `G Gᵀ = U S² Uᵀ` and the KL
    factor is `G R⁻¹ Gᵀ = U S Uᵀ`. -/
theorem single_gradient_factors (U S V : Matrix n n ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1)
    (hSs : Sᵀ = S) (hS : IsUnit S.det) :
    (U * S * Vᵀ)ᵀ * (U * S * Vᵀ) = (V * S * Vᵀ) * (V * S * Vᵀ) ∧
      (U * S * Vᵀ) * (U * S * Vᵀ)ᵀ = U * (S * S) * Uᵀ ∧
      (U * S * Vᵀ) * (V * S * Vᵀ)⁻¹ * (U * S * Vᵀ)ᵀ = U * S * Uᵀ := by
  have hU' : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  have tG : (U * S * Vᵀ)ᵀ = V * S * Uᵀ := by
    rw [transpose_mul, transpose_mul, transpose_transpose, hSs, Matrix.mul_assoc]
  rw [tG, conj_inv S V hV hS]
  refine ⟨?_, ?_, ?_⟩
  · calc V * S * Uᵀ * (U * S * Vᵀ) = V * S * (Uᵀ * U) * S * Vᵀ := by simp only [Matrix.mul_assoc]
      _ = V * S * (Vᵀ * V) * S * Vᵀ := by rw [hU, hV]
      _ = V * S * Vᵀ * (V * S * Vᵀ) := by simp only [Matrix.mul_assoc]
  · calc U * S * Vᵀ * (V * S * Uᵀ) = U * S * (Vᵀ * V) * S * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = U * (S * S) * Uᵀ := by rw [hV, Matrix.mul_one, Matrix.mul_assoc U S S]
  · calc U * S * Vᵀ * (V * S⁻¹ * Vᵀ) * (V * S * Uᵀ)
          = U * S * (Vᵀ * V) * S⁻¹ * (Vᵀ * V) * S * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = U * (S * S⁻¹) * S * Uᵀ := by rw [hV, Matrix.mul_one, Matrix.mul_one,
            Matrix.mul_assoc U S S⁻¹]
      _ = U * S * Uᵀ := by rw [Matrix.mul_nonsing_inv _ hS, Matrix.mul_one]

end PsgdProofs.KLSoapMoments
