/-
  # Bridge to Mathlib's `Matrix.orthogonalGroup`
  # ─────────────────────────────────────────────
  #
  # Mathlib has `Matrix.orthogonalGroup n R` as a subgroup of the
  # unitary group. Our `IsOrthogonalT` class is equivalent to membership.
  # This bridge anchors our framework to Mathlib's proven group
  # structure.
-/
import PsgdProofs.TypeclassCriteria
import Mathlib.LinearAlgebra.UnitaryGroup

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **Our `IsOrthogonalT` agrees with Mathlib's `orthogonalGroup`
    membership** (for real entries). Mathlib's convention is
    `Q * Qᵀ = 1`; ours is `Qᵀ * Q = 1`. In finite-dimensional matrix
    rings these are equivalent (Dedekind-finiteness). -/
theorem isOrthogonalT_iff_mem_orthogonalGroup (Q : Matrix n n ℝ) :
    IsOrthogonalT Q ↔ Q ∈ Matrix.orthogonalGroup n ℝ := by
  rw [Matrix.mem_orthogonalGroup_iff]
  constructor
  · intro h
    -- Qᵀ * Q = 1 ⇒ Q * Qᵀ = 1 via Dedekind-finiteness
    have : Q * Qᵀ = 1 := mul_eq_one_comm.mp h.proof
    simpa [star_trivial] using this
  · intro h
    -- Q * Qᵀ = 1 ⇒ Qᵀ * Q = 1
    have h' : Q * Qᵀ = 1 := by simpa [star_trivial] using h
    exact ⟨mul_eq_one_comm.mp h'⟩

/-- **`IsOrthogonalT Q ⇒ Q ∈ orthogonalGroup`** (forward direction). -/
theorem mem_orthogonalGroup_of_isOrthogonalT (Q : Matrix n n ℝ)
    [hQ : IsOrthogonalT Q] :
    Q ∈ Matrix.orthogonalGroup n ℝ :=
  (isOrthogonalT_iff_mem_orthogonalGroup Q).mp hQ

/-- **Mathlib's orthogonal-group multiplication respects our typeclass.**
    A cross-check: our composition instance + Mathlib's subgroup
    closure agree. -/
theorem composition_agrees_with_mathlib (A B : Matrix n n ℝ)
    [IsOrthogonalT A] [IsOrthogonalT B] :
    A * B ∈ Matrix.orthogonalGroup n ℝ := by
  -- Mathlib subgroup closure
  have hA : A ∈ Matrix.orthogonalGroup n ℝ :=
    mem_orthogonalGroup_of_isOrthogonalT A
  have hB : B ∈ Matrix.orthogonalGroup n ℝ :=
    mem_orthogonalGroup_of_isOrthogonalT B
  exact Submonoid.mul_mem _ hA hB

/-- **Identity matrix is in orthogonalGroup.** Sanity-check bridge. -/
theorem one_mem_orthogonalGroup :
    (1 : Matrix n n ℝ) ∈ Matrix.orthogonalGroup n ℝ :=
  mem_orthogonalGroup_of_isOrthogonalT 1
