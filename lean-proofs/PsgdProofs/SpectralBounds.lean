/-
  # Spectral bounds for Newton–Schulz
  # ─────────────────────────────────
  #
  # The full quadratic convergence theorem of Newton–Schulz says:
  # if `X₀` is near the polar factor with `‖I − X₀ᵀ X₀‖ < 1`, then the
  # iterates `X_{k+1} = ½ X_k (3I − X_kᵀ X_k)` converge quadratically
  # to the polar factor.
  #
  # This legacy file records the first Gram-expansion identity used in the
  # quadratic argument.  The clean polynomial recurrence and a Frobenius-norm
  # convergence bound are now formalized in `MatrixNSConvergence.lean` and
  # `MatrixNSFrobenius.lean`:
  #
  #   E_{k+1} = I − X_{k+1}ᵀ X_{k+1} = E_k² (3I + E_k) / 4
  #
  # where E_k := I − X_kᵀ X_k. So if E_k is small, E_{k+1} is O(E_k²) —
  # quadratic convergence.
-/
import PsgdProofs.WhiteningFramework

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-- **NS error-matrix recurrence.** Define `E := I − XᵀX`. After the
    NS step `X⁺ = ½ X (3I − XᵀX)`, the error satisfies
        `I − (X⁺)ᵀ X⁺ = E² (3I + E) / 4`.

    Here we prove only the algebraic Gram-expansion first step
    `X⁺ᵀ X⁺ = (3I−XᵀX)ᵀ XᵀX (3I−XᵀX) / 4`. -/
theorem ns_error_recurrence_algebra (X : Matrix n n ℝ) :
    let Xnew : Matrix n n ℝ := (2⁻¹ : ℝ) • (X * ((3 : ℝ) • (1 : Matrix n n ℝ) - Xᵀ * X))
    Xnewᵀ * Xnew =
    ((2⁻¹ : ℝ) ^ 2) • ((((3 : ℝ) • (1 : Matrix n n ℝ) - Xᵀ * X)ᵀ * Xᵀ) *
                      (X * ((3 : ℝ) • (1 : Matrix n n ℝ) - Xᵀ * X))) := by
  simp only
  rw [transpose_smul, smul_mul_assoc, mul_smul_comm, smul_smul]
  congr 1
  · norm_num
  · rw [transpose_mul]
