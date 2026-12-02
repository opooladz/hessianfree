/-
  # Existence and the unique SPD square root
  # ─────────────────────────────────────────
  #
  # Using Mathlib's continuous functional calculus (`CFC.sqrt`), we can
  # now state existence of the SPD square root for any `PosSemidef`
  # matrix, plus the criterion-structured forms:
  #
  #   Every PosSemidef matrix has an SPD square root  (CFC.sqrt)
  #   The square root produced satisfies IsInverseSquareRoot when Σ
  #     is invertible and we take `P = (CFC.sqrt Σ)⁻¹`
  #
  # This was previously the #1 "blocked" frontier item.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic

open Matrix
open scoped MatrixOrder

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## Existence: every PosSemidef matrix has a square root -/

/-- **Existence of the SPD square root.** For every `PosSemidef`
    matrix `A`, there exists a matrix `B = CFC.sqrt A` with
    `B * B = A`. This is the *spectral-theorem square root*, proved
    in Mathlib via continuous functional calculus. -/
theorem exists_square_root (A : Matrix n n ℝ) (hA : A.PosSemidef) :
    ∃ B : Matrix n n ℝ, B * B = A :=
  ⟨CFC.sqrt A, CFC.sqrt_mul_sqrt_self A hA.nonneg⟩

/-- **The square root is nonnegative.** `CFC.sqrt` of any element is
    nonnegative in the `MatrixOrder`. (Conversion to `PosSemidef`
    requires an extra step that depends on the local `MatrixOrder`
    scope being active.) -/
theorem cfc_sqrt_nonneg (A : Matrix n n ℝ) : 0 ≤ CFC.sqrt A :=
  CFC.sqrt_nonneg A

/-! ## The inverse square root — our `IsInverseSquareRoot` criterion -/

/-- **The inverse of the square root is a square root of the inverse.**
    This is Mathlib's `Matrix.PosSemidef.inv_sqrt`. -/
theorem inv_sqrt_eq_sqrt_inv
    {A : Matrix n n ℝ} (hA : A.PosSemidef) :
    (CFC.sqrt A)⁻¹ = CFC.sqrt A⁻¹ :=
  hA.inv_sqrt

/-- **The inverse square root satisfies `IsInverseSquareRoot`.**
    For invertible PosDef `Sig`, setting `P := CFC.sqrt Sig⁻¹` gives
    `P² = Sig⁻¹`, i.e., `P` is the inverse square root of `Sig`. -/
theorem cfc_sqrt_inv_isInverseSquareRoot
    {Sig : Matrix n n ℝ} (hSig : Sig.PosDef) :
    IsInverseSquareRoot (CFC.sqrt Sig⁻¹) Sig := by
  unfold IsInverseSquareRoot
  -- Need: (CFC.sqrt Sig⁻¹) * (CFC.sqrt Sig⁻¹) = Sig⁻¹
  have h_psd_inv : (Sig⁻¹).PosSemidef := hSig.inv.posSemidef
  exact CFC.sqrt_mul_sqrt_self Sig⁻¹ h_psd_inv.nonneg

/-- **Existence of the PSGD optimal preconditioner** (the big win).
    For any invertible PosDef `Sig`, there *exists* a matrix `P`
    satisfying `IsInverseSquareRoot P Sig`. Previously we only knew
    this conditionally; now we have an explicit witness via CFC. -/
theorem exists_isInverseSquareRoot {Sig : Matrix n n ℝ} (hSig : Sig.PosDef) :
    ∃ P : Matrix n n ℝ, IsInverseSquareRoot P Sig :=
  ⟨CFC.sqrt Sig⁻¹, cfc_sqrt_inv_isInverseSquareRoot hSig⟩

/-! ## Uniqueness of the *nonneg* square root -/

/-- **The nonneg square root is unique.** Two nonneg elements with the
    same square are equal. This is a direct consequence of
    `CFC.sqrt_eq_iff`. -/
theorem sqrt_unique (A B₁ B₂ : Matrix n n ℝ)
    (hB₁_nonneg : 0 ≤ B₁) (hB₂_nonneg : 0 ≤ B₂)
    (hA_nonneg : 0 ≤ A)
    (hB₁_sq : B₁ * B₁ = A) (hB₂_sq : B₂ * B₂ = A) :
    B₁ = B₂ := by
  have h₁ : CFC.sqrt A = B₁ := (CFC.sqrt_eq_iff A B₁ hA_nonneg hB₁_nonneg).mpr hB₁_sq
  have h₂ : CFC.sqrt A = B₂ := (CFC.sqrt_eq_iff A B₂ hA_nonneg hB₂_nonneg).mpr hB₂_sq
  rw [← h₁, h₂]

/-- **Uniqueness of `IsInverseSquareRoot` among nonneg matrices.**
    If `P₁, P₂` are both nonneg and both satisfy
    `IsInverseSquareRoot · Sig`, then `P₁ = P₂`. This upgrades our
    framework from "there exists a solution" to "there is a unique
    nonneg solution". -/
theorem isInverseSquareRoot_unique_nonneg
    (P₁ P₂ Sig : Matrix n n ℝ)
    (hP₁ : 0 ≤ P₁) (hP₂ : 0 ≤ P₂)
    (hSig_nonneg : 0 ≤ Sig⁻¹)
    (h₁ : IsInverseSquareRoot P₁ Sig) (h₂ : IsInverseSquareRoot P₂ Sig) :
    P₁ = P₂ :=
  sqrt_unique Sig⁻¹ P₁ P₂ hP₁ hP₂ hSig_nonneg h₁ h₂
