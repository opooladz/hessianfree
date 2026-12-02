/-
  # Echelon's tail scalar inside the spiked whitening family
  # ─────────────────────────────────────────────────────────────────────
  # Scalar core of the "Echelon is PSGD" post (draft, 2026-11-16).
  #
  # Echelon (T. Jain, Evolving Machines) outputs O = Q P + T / τ with
  # P = polar(QᵀM), T = (I − QQᵀ)M.  As a one-sided preconditioner that is
  # 𝒫 = Q (HHᵀ)^{-1/2} Qᵀ + τ⁻¹ (I − QQᵀ).  On that family Li's criterion
  # tr(𝒫 M Mᵀ) + l·tr(𝒫⁻¹) splits into a head problem and a tail problem
  # (checked numerically, E1/E3 in exp_echelon.py).  With h = ‖H‖_*,
  # f = ‖T‖_F, k = s − r tail directions and s₀ = √k:
  #
  # 1. `tail_scalar_optimum` — the tail problem f²·c + k/c is minimized at
  #    c = √(k / f²), i.e. τ = f/√k = rms of the tail singular values,
  #    with value 2√(f²k).
  # 2. `echelon_scalar_gap` — with Echelon's head and tail weight 1/τ, the
  #    scale-optimized criterion is 2√((h + f²/τ)(h + kτ)); the exact
  #    excess of that product over the optimum (h + √k f)² is
  #    h (f − √k τ)² / τ  ≥ 0, zero iff τ is the rms (for h > 0).
  # 3. `echelon_scalar_price_nonneg` — the inequality form.
  #
  # The matrix-level split, the polar head, and the price against Muon
  # (‖X‖_* ≤ ‖H‖_* + √k‖T‖_F) are checked numerically, not formalised.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import PsgdProofs.SuffixWhitening

/-- **The criterion's tail scalar is the rms.** For tail energy `f2 = ‖T‖_F² > 0`
    over `k > 0` directions, `f2·c + k/c ≥ 2√(f2·k)` with equality at
    `c = √(k/f2)`, i.e. tail divisor `τ = 1/c = √(f2/k)`, the rms tail
    singular value (Echelon uses the largest one). -/
theorem tail_scalar_optimum (f2 k : ℝ) (hf : 0 < f2) (hk : 0 < k) :
    (∀ c : ℝ, 0 < c → 2 * Real.sqrt (f2 * k) ≤ f2 * c + k / c)
    ∧ f2 * Real.sqrt (k / f2) + k / Real.sqrt (k / f2) = 2 * Real.sqrt (f2 * k) :=
  ⟨fun c hc => scalar_diag_lower_bound f2 k c hf.le hk.le hc,
   scalar_diag_optimum_value f2 k hf hk⟩

/-- **Exact gap of Echelon's tail scalar.** With head nuclear norm `h`, tail
    Frobenius norm `f`, `sk = √(number of tail directions)` and tail divisor
    `τ > 0`, the scale-optimized criterion product exceeds its optimum by
    `h (f − sk τ)² / τ`. -/
theorem echelon_scalar_gap (h f sk τ : ℝ) (hτ : τ ≠ 0) :
    (h + f ^ 2 / τ) * (h + sk ^ 2 * τ) - (h + sk * f) ^ 2
      = h * (f - sk * τ) ^ 2 / τ := by
  field_simp
  ring

/-- The gap is nonnegative, so the rms divisor `τ = f / sk` is optimal
    among all tail divisors (for `h ≥ 0`). -/
theorem echelon_scalar_price_nonneg (h f sk τ : ℝ) (hh : 0 ≤ h) (hτ : 0 < τ) :
    (h + sk * f) ^ 2 ≤ (h + f ^ 2 / τ) * (h + sk ^ 2 * τ) := by
  have hgap := echelon_scalar_gap h f sk τ (ne_of_gt hτ)
  have hnn : 0 ≤ h * (f - sk * τ) ^ 2 / τ :=
    div_nonneg (mul_nonneg hh (sq_nonneg _)) hτ.le
  linarith
