/-
  # The Cayley retraction: definition + orthogonality criterion
  # ───────────────────────────────────────────────────────────
  #
  # Theorem shape:
  #   `theorem cayley_X : (skew-symmetry + invertibility) → IsOrthogonal (cay A)`
  #
  # The Cayley retraction is a concrete "rule" (not in-place like QEQ; it
  # takes the skew-symmetric step `A` and returns an orthogonal rotation)
  # that satisfies the orthogonality criterion under stated assumptions.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Cayley retraction.** `cay A = (I − ½A)⁻¹ (I + ½A)`. -/
noncomputable def cayley (A : Matrix n n ℝ) : Matrix n n ℝ :=
  (1 - (2⁻¹ : ℝ) • A)⁻¹ * (1 + (2⁻¹ : ℝ) • A)

/-- **Cayley satisfies the orthogonality criterion.** Under skew-symmetry
    of `A` and invertibility of `I − ½A`, the Cayley retraction produces
    an orthogonal matrix:
        `IsOrthogonal (cayley A)`.

    This is the criterion-structured version of `cayley_skew_orthogonal`. -/
theorem cayley_isOrthogonal (A : Matrix n n ℝ)
    (hA : Aᵀ = -A)
    (hInv : IsUnit (1 - (2⁻¹ : ℝ) • A)) :
    IsOrthogonal (cayley A) := by
  unfold IsOrthogonal cayley
  set S := (1 : Matrix n n ℝ) - (2⁻¹ : ℝ) • A
  set T := (1 : Matrix n n ℝ) + (2⁻¹ : ℝ) • A
  -- Transpose identities from Aᵀ = −A
  have hTt : Tᵀ = S := by
    simp only [T, S, transpose_add, transpose_sub, transpose_one, transpose_smul,
               hA, smul_neg, sub_eq_add_neg]
  have hSt : Sᵀ = T := by
    simp only [S, T, transpose_sub, transpose_add, transpose_one, transpose_smul,
               transpose_neg, hA, smul_neg, neg_neg, sub_eq_add_neg]
  -- Invertibility transfers
  have hS_det : IsUnit S.det := (isUnit_iff_isUnit_det S).mp hInv
  have hT_det : IsUnit T.det := by rw [← hSt, det_transpose]; exact hS_det
  -- S and T commute (both are 1 ± c·A)
  have hST : Commute S T := by
    have h1 : Commute (1 : Matrix n n ℝ) ((2⁻¹ : ℝ) • A) := Commute.one_left _
    have h2 : Commute ((2⁻¹ : ℝ) • A) ((2⁻¹ : ℝ) • A) := Commute.refl _
    exact (Commute.one_right _).add_right (h1.sub_left h2)
  -- Compute (S⁻¹ T)ᵀ (S⁻¹ T)
  show (S⁻¹ * T)ᵀ * (S⁻¹ * T) = 1
  rw [transpose_mul, transpose_nonsing_inv, hTt, hSt]
  -- Goal: S * T⁻¹ * (S⁻¹ * T) = 1
  -- Show reverse product = 1 (T,S cancel neatly), then use Dedekind-finiteness
  have h1 : (S⁻¹ * T) * (S * T⁻¹) = 1 := by
    rw [mul_assoc, ← mul_assoc T S T⁻¹, hST.eq.symm, mul_assoc,
        mul_nonsing_inv T hT_det, mul_one, nonsing_inv_mul S hS_det]
  exact mul_eq_one_comm.mp h1
