/-
  # ARO base rules: Sign, Adam, RowNorm satisfy IsDiagonalPositive
  # ───────────────────────────────────────────────────────────────
  #
  # The ARO paper's four concrete base rules (RowNorm, Sign, Adam,
  # Sinkhorn) each reduce to "scale each direction by a positive
  # number". We formalize the scaling functions and prove each
  # satisfies `IsDiagonalPositive` (defined in `WhiteningFramework`).
  #
  # From `IsDiagonalPositive`, the associated diagonal matrix is PD
  # (standard Mathlib fact, proved via `PosSemidef.posDef_of_diagonal`
  # where available, or by congruence with `AROContainment`).
-/
import PsgdProofs.WhiteningFramework
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Positivity

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## Scaling functions used by ARO's base rules -/

/-- **Sign rule per-direction scaling.** Maps `x ↦ 1/(|x| + ε)` for
    regularization `ε > 0`. -/
noncomputable def signScaling (ε : ℝ) (x : ℝ) : ℝ := 1 / (|x| + ε)

/-- **Adam rule per-direction scaling.** Maps `v ↦ 1/√(v + ε)` for
    regularization `ε > 0` and variance estimate `v ≥ 0`. -/
noncomputable def adamScaling (ε : ℝ) (v : ℝ) : ℝ := 1 / Real.sqrt (v + ε)

/-- **RowNorm rule per-direction scaling.** Maps row norm `r ↦ √k / r`
    (with smoothing `ε ≥ 0` so `r + ε > 0`). -/
noncomputable def rowNormScaling (k : ℕ) (ε : ℝ) (r : ℝ) : ℝ :=
  Real.sqrt k / (r + ε)

/-! ## Rule ↔ criterion theorems -/

/-- **Sign scaling satisfies `IsDiagonalPositive`.** For any vector `x`,
    the diagonal with `i`-th entry `1/(|x i| + ε)` has strictly positive
    entries whenever `ε > 0`. -/
theorem signScaling_isDiagonalPositive (ε : ℝ) (hε : 0 < ε) (x : n → ℝ) :
    IsDiagonalPositive (fun i => signScaling ε (x i)) := by
  intro i
  unfold signScaling
  exact div_pos one_pos (add_pos_of_nonneg_of_pos (abs_nonneg _) hε)

/-- **Adam scaling satisfies `IsDiagonalPositive`.** For any `v` with
    all entries `≥ 0`, the diagonal with `i`-th entry `1/√(v i + ε)`
    has strictly positive entries whenever `ε > 0`. -/
theorem adamScaling_isDiagonalPositive
    (ε : ℝ) (hε : 0 < ε) (v : n → ℝ) (hv : ∀ i, 0 ≤ v i) :
    IsDiagonalPositive (fun i => adamScaling ε (v i)) := by
  intro i
  unfold adamScaling
  exact div_pos one_pos (Real.sqrt_pos_of_pos (by have := hv i; linarith))

/-- **RowNorm scaling satisfies `IsDiagonalPositive`.** For positive
    row-norm sequence `r` with smoothing `ε ≥ 0` and `1 ≤ k` (so
    `√k > 0`), the diagonal is strictly positive. -/
theorem rowNormScaling_isDiagonalPositive
    (k : ℕ) (hk : 1 ≤ k) (ε : ℝ) (hε : 0 ≤ ε)
    (r : n → ℝ) (hr : ∀ i, 0 < r i) :
    IsDiagonalPositive (fun i => rowNormScaling k ε (r i)) := by
  intro i
  unfold rowNormScaling
  have hsqrt : (0 : ℝ) < Real.sqrt k := by
    apply Real.sqrt_pos_of_pos
    exact_mod_cast hk
  exact div_pos hsqrt (by have := hr i; linarith)
