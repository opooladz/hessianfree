/-
  C7 (SOAP post): tr(A ⊗ B) = tr(A) · tr(B)
  Blog: "Using tr(A ⊗ B) = tr(A)tr(B)"
-/
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

open Matrix

variable {m p : Type*} [DecidableEq m] [DecidableEq p] [Fintype m] [Fintype p]

/-- C7: Trace of Kronecker product equals product of traces.
    Used in deriving the one-sided whitening criterion from Kronecker factorization. -/
theorem trace_kronecker_eq_mul_trace (A : Matrix m m ℝ) (B : Matrix p p ℝ) :
    trace (kroneckerMap (· * ·) A B) = trace A * trace B := by
  simp only [trace, diag, kroneckerMap, of_apply]
  -- LHS: ∑ (x : m × p), A x.1 x.1 * B x.2 x.2
  -- RHS: (∑ i, A i i) * (∑ j, B j j) = ∑ i, ∑ j, A i i * B j j
  rw [Fintype.sum_mul_sum]
  -- Both sides: ∑ i, ∑ j, A i i * B j j
  -- but LHS is indexed by m × p, RHS by m then p
  rw [← Fintype.sum_prod_type']
