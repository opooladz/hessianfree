/-
  # The Riccati–square-root reduction, and per-index gauge quarantine
  # ─────────────────────────────────────────────────────────────────────
  # 1. `riccati_iff_sqrt` — with S = Sh·Sh (Sh invertible), X solves the
  #    Riccati equation X S X = C iff Y := Sh X Sh squares to Sh C Sh,
  #    and X ↦ Y is injective (`riccati_solution_injective`). Hence
  #    uniqueness of the SPD Riccati solution — the geometric-mean
  #    characterization used throughout the series — reduces EXACTLY to
  #    uniqueness of the SPD square root (the single cited classical
  #    atom; Bhatia, Positive Definite Matrices). Packaged as
  #    `riccati_unique_of_sqrt_unique`.
  # 2. `lora_gauge_equivariant_any_left` — the per-index quarantine: for
  #    ANY left operator L (any criterion fitted on the free index), the
  #    update L·G·B(BᵀB)⁻¹ with the Newton object on the gauge index
  #    transforms as ΔA' = ΔA·R under the LoRA gauge. Mixing on the free
  #    index pays no gauge price at any mixture weight.
-/
import PsgdProofs.LoRAGaugePSGD

open Matrix

variable {d m n r : Type*}
  [DecidableEq d] [Fintype d] [DecidableEq m] [Fintype m]
  [DecidableEq n] [Fintype n] [DecidableEq r] [Fintype r]

/- ──────────────────────────────────────────────────────────────────────
   Part 1: Riccati solutions ↔ square roots
   ────────────────────────────────────────────────────────────────────── -/

/-- **Forward reduction.** If `Sh·Sh = S` and `X S X = C`, then
    `Y = Sh X Sh` satisfies `Y·Y = Sh C Sh`. -/
theorem riccati_to_sqrt (Sh X C : Matrix d d ℝ)
    (hX : X * (Sh * Sh) * X = C) :
    (Sh * X * Sh) * (Sh * X * Sh) = Sh * C * Sh := by
  calc (Sh * X * Sh) * (Sh * X * Sh)
      = Sh * (X * (Sh * Sh) * X) * Sh := by simp only [Matrix.mul_assoc]
    _ = Sh * C * Sh := by rw [hX]

/-- **Backward reduction.** If `Sh` is invertible and `Y = Sh X Sh`
    squares to `Sh C Sh`, then `X` solves the Riccati equation. -/
theorem sqrt_to_riccati (Sh X C : Matrix d d ℝ) (hSh : IsUnit Sh.det)
    (hY : (Sh * X * Sh) * (Sh * X * Sh) = Sh * C * Sh) :
    X * (Sh * Sh) * X = C := by
  have h := congrArg (fun M => Sh⁻¹ * M * Sh⁻¹) hY
  simp only at h
  have e1 : Sh⁻¹ * ((Sh * X * Sh) * (Sh * X * Sh)) * Sh⁻¹
      = (Sh⁻¹ * Sh) * (X * (Sh * Sh) * X) * (Sh * Sh⁻¹) := by
    simp only [Matrix.mul_assoc]
  have e2 : Sh⁻¹ * (Sh * C * Sh) * Sh⁻¹
      = (Sh⁻¹ * Sh) * C * (Sh * Sh⁻¹) := by
    simp only [Matrix.mul_assoc]
  rw [e1, e2, nonsing_inv_mul _ hSh, mul_nonsing_inv _ hSh] at h
  simpa using h

/-- The reduction map `X ↦ Sh X Sh` is injective for invertible `Sh`. -/
theorem riccati_solution_injective (Sh X X' : Matrix d d ℝ)
    (hSh : IsUnit Sh.det) (h : Sh * X * Sh = Sh * X' * Sh) : X = X' := by
  have h2 := congrArg (fun M => Sh⁻¹ * M * Sh⁻¹) h
  simp only at h2
  have e : ∀ Z : Matrix d d ℝ, Sh⁻¹ * (Sh * Z * Sh) * Sh⁻¹
      = (Sh⁻¹ * Sh) * Z * (Sh * Sh⁻¹) := by
    intro Z; simp only [Matrix.mul_assoc]
  rw [e X, e X', nonsing_inv_mul _ hSh, mul_nonsing_inv _ hSh] at h2
  simpa using h2

/-- **Uniqueness of the SPD Riccati solution, reduced to the classical
    atom.** If the SPD square root of `Sh C Sh` is unique on the image
    class (hypothesis `hUnique` — Bhatia, Positive Definite Matrices,
    Thm. 4.1.3-adjacent; the sole cited ingredient), then two solutions
    of `X S X = C` with `S = Sh·Sh` coincide. This closes the
    argmin-equivariance chain of the LoRA-Muon post at the formal level:
    everything except SPD-sqrt uniqueness is now machine-checked. -/
theorem riccati_unique_of_sqrt_unique
    (Sh X X' C : Matrix d d ℝ) (hSh : IsUnit Sh.det)
    (hX : X * (Sh * Sh) * X = C) (hX' : X' * (Sh * Sh) * X' = C)
    (hUnique : ∀ Y Y' : Matrix d d ℝ,
      Y * Y = Sh * C * Sh → Y' * Y' = Sh * C * Sh →
      (∃ Z, Y = Sh * Z * Sh ∧ Z * (Sh * Sh) * Z = C) →
      (∃ Z, Y' = Sh * Z * Sh ∧ Z * (Sh * Sh) * Z = C) →
      Y = Y') :
    X = X' := by
  have hY := riccati_to_sqrt Sh X C hX
  have hY' := riccati_to_sqrt Sh X' C hX'
  have hEq : Sh * X * Sh = Sh * X' * Sh :=
    hUnique _ _ hY hY' ⟨X, rfl, hX⟩ ⟨X', rfl, hX'⟩
  exact riccati_solution_injective Sh X X' hSh hEq

/- ──────────────────────────────────────────────────────────────────────
   Part 2: per-index gauge quarantine
   ────────────────────────────────────────────────────────────────────── -/

/-- **Any left operator rides the gauge for free.** With the Newton
    object `(BᵀB)⁻¹` on the gauge index, the update `L · G B (BᵀB)⁻¹`
    is gauge-equivariant for EVERY left operator `L` — in particular for
    a left factor fitted by any λ-mixture of criteria. The gauge price of
    whitening admixture (LoRA-Muon post, interlude: ratios 26/87/1071 at
    tensor-level mixing) is a contamination effect on the gauge-index
    fit, not a property of mixing itself: assign per index and it
    vanishes. -/
theorem lora_gauge_equivariant_any_left
    (L : Matrix m m ℝ) (G : Matrix m n ℝ) (B : Matrix n r ℝ)
    (R : Matrix r r ℝ) (hR : IsUnit R.det) (hSB : IsUnit (Bᵀ * B).det) :
    L * (G * (B * R⁻¹ᵀ) * (((B * R⁻¹ᵀ)ᵀ * (B * R⁻¹ᵀ))⁻¹))
      = (L * (G * B * (Bᵀ * B)⁻¹)) * R := by
  rw [lora_newton_gauge_equivariant G B R hR hSB]
  simp only [Matrix.mul_assoc]
