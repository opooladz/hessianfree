/-
  # Steepest Descent LMO interface + Muon instance
  # ───────────────────────────────────────────────
  #
  # Bridge between our Muon FW theorems (`GeneralMuonFW`, `HermitianMuonFW`)
  # and the abstract steepest-descent / Frank–Wolfe framework developed by
  # Franz Cesista in
  #
  #     https://github.com/leloykun/steepest-descent-lean
  #
  # which derives convergence bounds and hyperparameter scaling laws for
  # steepest descent under arbitrary norm pairs `(‖·‖, ‖·‖†)` on any
  # real normed space `V`. Their formalization is abstract; our work
  # provides the concrete LMO witness for the matrix / operator-norm
  # case, namely `polarFactor A = A · |A|⁻¹` (the matrix sign / Muon
  # direction).
  #
  # The LMO condition they use (their `aStar_optimal`) is:
  #
  #     ∀ X with ‖X‖ ≤ 1, ⟨aStar, C⟩ ≤ ⟨X, C⟩    (MINIMIZATION)
  #
  # We prove MAXIMIZATION (FW-style, `general_muon_fw_upper_bound`):
  #
  #     ∀ X with ‖X‖_op ≤ 1, ⟨X, A⟩_F ≤ ⟨polarFactor A, A⟩_F = tr|A|
  #
  # Related by symmetry of the unit ball: `argmin ⟨X, G⟩ = -argmax ⟨X, G⟩`
  # over a centrally symmetric ball, so `aStar_Muon G := -polarFactor G`
  # satisfies their `aStar_optimal`. Below we state this connection.
-/
import PsgdProofs.GeneralMuonFW

open scoped Matrix.Norms.L2Operator
open Matrix BigOperators

variable {n : Type*} [Fintype n] [DecidableEq n]

/-! ## Abstract LMO-optimality predicate -/

/-- **LMO-optimality** over the L2-operator-norm ball: a matrix `aStar`
    minimizes the linear functional `X ↦ tr(Xᵀ · C)` over the closed
    unit ball `{X : ‖X‖_op ≤ 1}`.

    This matches (in the matrix case) the abstract `aStar_optimal`
    condition in leloykun's `SteepestDescentPathGeometryContext V`:

        (S.C t) (S.aStar t) ≤ (S.C t) A    for all A with ‖A‖ ≤ 1

    where `S.C t : V →L[ℝ] ℝ` is the (dual) linear functional being
    minimized at step `t`. -/
def IsMuonLMO (aStar C : Matrix n n ℝ) : Prop :=
  ‖aStar‖ ≤ 1 ∧ ∀ X : Matrix n n ℝ, ‖X‖ ≤ 1 → trace (aStarᵀ * C) ≤ trace (Xᵀ * C)

/-- **`-polarFactor C` is the Muon LMO direction** for invertible `C`.

    By `general_muon_fw`, the MAXIMIZER of `X ↦ tr(Xᵀ · C)` over the
    unit operator-norm ball is `polarFactor C`, with max value `‖C‖_*`.
    Negating the argmax gives the MINIMIZER (descent direction), which
    is the natural Muon-update direction for minimizing a linear
    objective in the current gradient `C`. -/
theorem neg_polarFactor_is_muon_LMO [Nonempty n]
    {C : Matrix n n ℝ} (hC : IsUnit C) :
    IsMuonLMO (-polarFactor C) C := by
  refine ⟨?_, ?_⟩
  · -- ‖-polarFactor C‖ = ‖polarFactor C‖ = 1 (from orthogonality).
    rw [norm_neg]
    exact le_of_eq (l2_opNorm_ortho_eq_one (polarFactor_ortho hC))
  · -- ∀ X with ‖X‖ ≤ 1, tr((-polar)ᵀ · C) ≤ tr(Xᵀ · C)
    intro X hX
    -- tr((-polar)ᵀ · C) = -tr(polarᵀ · C) = -‖C‖_* (by attainment)
    -- tr(Xᵀ · C) ≥ -‖C‖_* since ⟨X, C⟩ ≥ -‖C‖_* ⇔ ⟨-X, C⟩ ≤ ‖C‖_*
    -- Apply upper bound to `-X`: ‖-X‖ = ‖X‖ ≤ 1, so tr((-X)ᵀ · C) ≤ ‖C‖_*.
    -- Hence tr(-Xᵀ · C) ≤ ‖C‖_*, i.e., -tr(Xᵀ · C) ≤ ‖C‖_*, i.e., tr(Xᵀ·C) ≥ -‖C‖_*.
    have h_neg_X_op : ‖-X‖ ≤ 1 := by rw [norm_neg]; exact hX
    have h_upper := general_muon_fw_upper_bound hC (-X) h_neg_X_op
    have h_attain := general_muon_fw_attained hC
    -- h_upper: tr((-X)ᵀ · C) ≤ ‖C‖_*
    -- h_attain: tr((polar C)ᵀ · C) = ‖C‖_*
    have h1 : trace ((-X)ᵀ * C) = -trace (Xᵀ * C) := by
      rw [Matrix.transpose_neg, Matrix.neg_mul, Matrix.trace_neg]
    have h2 : trace ((-polarFactor C)ᵀ * C) = -trace ((polarFactor C)ᵀ * C) := by
      rw [Matrix.transpose_neg, Matrix.neg_mul, Matrix.trace_neg]
    rw [h2, h_attain]
    -- Goal: -diagNuclearNorm (eigvals |C|) ≤ tr(Xᵀ · C)
    linarith [h_upper, h1.symm.trans_le h_upper]

/-! ## Summary

    This module packages our Muon FW results as a **concrete witness**
    for the LMO-optimality condition required by leloykun's steepest
    descent framework. Specifically:

      * Their framework is abstract over any normed space `V`.
      * Their `aStar_optimal` requires a witness `aStar : V` with
        `‖aStar‖ ≤ 1` such that `⟨aStar, C⟩ ≤ ⟨X, C⟩` for all `X`
        with `‖X‖ ≤ 1`.
      * For `V = Matrix n n ℝ` with L2 operator norm, `aStar := -polarFactor C`
        is this witness (Theorem `neg_polarFactor_is_muon_LMO`).
      * With their convergence theorems on top, this gives explicit
        rate bounds `E[f(W_T) - f(W_*)] ≤ (1-λη)^T Δ_0 + noise_term`
        for Muon.

    Attribution: the abstract steepest-descent + FW-gap + convergence
    rate framework is due to Franz Cesista (leloykun) — we only
    provide the concrete Muon LMO witness here.

    Note: their code uses Lean 4.28.0; ours uses 4.30.0-rc1. Direct
    Lake-dependency wiring would require toolchain alignment;
    for now this module stands as a conceptual interface. -/
