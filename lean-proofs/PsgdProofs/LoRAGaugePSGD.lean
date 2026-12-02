/-
  # Gauge equivariance of PSGD's criterion + closed-form constrained PSGD
  # ─────────────────────────────────────────────────────────────────────
  # Formal core of the "LoRA-Muon is PSGD" post.
  #
  # 1. `psgd_criterion_GL_invariant` — Li's preconditioner-fitting loss
  #    tr(P Sg) + tr(P⁻¹ St) is invariant under the GL action
  #    (P, Sg, St) ↦ (T⁻¹ P T⁻ᵀ, Tᵀ Sg T, T⁻¹ St T⁻ᵀ).
  # 2. `riccati_congruence_equivariant` (+ `_iff`) — the stationarity
  #    equation P Sg P = St transforms covariantly under the same action,
  #    so PSGD's Newton-type fixed point is a GL-equivariant object.
  # 3. `inv_congruence_natural` vs `whitening_not_congruence_natural` —
  #    exponent −1 commutes with congruence for every invertible T;
  #    exponent −1/2 (the whitening fixed point) already fails for a
  #    concrete 2×2 rational shear, but holds for orthogonal T
  #    (`whitening_orthogonal_natural`). This is the structural reason
  #    Muon-style whitening needs LoRA-Muon's Gram-metric gauge fixing
  #    while PSGD's Newton criterion needs none.
  # 4. `lora_newton_gauge_equivariant` (+ `_induced`) — the PSGD
  #    Newton-metric factor update ΔA = G B (BᵀB)⁻¹ satisfies
  #    ΔA' = ΔA·R under the LoRA gauge action (A,B) ↦ (A R, B R⁻ᵀ),
  #    hence the induced weight-space update ΔA·Bᵀ is gauge-invariant.
  # 5. `constrained_*` — the projected preconditioner
  #    P_C = P − P C (Cᵀ P C)⁻¹ Cᵀ P solves the linearly constrained
  #    trust-region problem exactly: the update annihilates the
  #    constraints (`constrained_update_in_kernel`), satisfies KKT
  #    stationarity (`constrained_update_kkt`), and P_C itself is
  #    GL-equivariant (`constrained_preconditioner_equivariant`).
  #    At P = 1 it is the OGD projector (`ogd_projector_idempotent`).
  #
  # `lake build` must succeed with 0 sorry.
-/
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Notation

open Matrix

variable {d k m n r : Type*}
  [DecidableEq d] [Fintype d] [DecidableEq k] [Fintype k]
  [DecidableEq m] [Fintype m] [DecidableEq n] [Fintype n]
  [DecidableEq r] [Fintype r]

/- ──────────────────────────────────────────────────────────────────────
   Part 1: GL-invariance of Li's fitting criterion (trace form)
   ────────────────────────────────────────────────────────────────────── -/

/-- **Li's preconditioner-fitting criterion is GL-invariant.**
    For invertible `T` and `P`, the criterion `tr(P Sg) + tr(P⁻¹ St)`
    is unchanged by the coordinate change
    `(P, Sg, St) ↦ (T⁻¹ P T⁻ᵀ, Tᵀ Sg T, T⁻¹ St T⁻ᵀ)`.
    Since the action is a bijection of SPD matrices, the argmin is
    GL-equivariant: `P⋆ ↦ T⁻¹ P⋆ T⁻ᵀ`. -/
theorem psgd_criterion_GL_invariant
    (P Sg St T : Matrix d d ℝ) (hT : IsUnit T.det) (hP : IsUnit P.det) :
    trace ((T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * Sg * T))
      + trace ((T⁻¹ * P * T⁻¹ᵀ)⁻¹ * (T⁻¹ * St * T⁻¹ᵀ))
      = trace (P * Sg) + trace (P⁻¹ * St) := by
  have hTt : IsUnit Tᵀ.det := by rwa [det_transpose]
  have h1 : T⁻¹ᵀ * Tᵀ = 1 := by
    rw [transpose_nonsing_inv]; exact nonsing_inv_mul _ hTt
  -- first trace: collapse T⁻¹ᵀ * Tᵀ, then cycle T around
  have e1 : (T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * Sg * T) = T⁻¹ * (P * Sg * T) := by
    calc (T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * Sg * T)
        = T⁻¹ * P * ((T⁻¹ᵀ * Tᵀ) * (Sg * T)) := by
          simp only [Matrix.mul_assoc]
      _ = T⁻¹ * (P * Sg * T) := by
          rw [h1, one_mul]; simp only [Matrix.mul_assoc]
  -- second trace: invert the transported P
  have e2 : (T⁻¹ * P * T⁻¹ᵀ)⁻¹ = Tᵀ * P⁻¹ * T := by
    rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev,
        transpose_nonsing_inv, nonsing_inv_nonsing_inv _ hTt,
        nonsing_inv_nonsing_inv _ hT, Matrix.mul_assoc]
  have e3 : (Tᵀ * P⁻¹ * T) * (T⁻¹ * St * T⁻¹ᵀ) = Tᵀ * (P⁻¹ * St * T⁻¹ᵀ) := by
    calc (Tᵀ * P⁻¹ * T) * (T⁻¹ * St * T⁻¹ᵀ)
        = Tᵀ * P⁻¹ * ((T * T⁻¹) * (St * T⁻¹ᵀ)) := by
          simp only [Matrix.mul_assoc]
      _ = Tᵀ * (P⁻¹ * St * T⁻¹ᵀ) := by
          rw [mul_nonsing_inv _ hT, one_mul]; simp only [Matrix.mul_assoc]
  rw [e1, e2, e3]
  -- cycle the traces
  have t1 : trace (T⁻¹ * (P * Sg * T)) = trace (P * Sg) := by
    rw [trace_mul_comm, Matrix.mul_assoc, mul_nonsing_inv _ hT, mul_one]
  have t2 : trace (Tᵀ * (P⁻¹ * St * T⁻¹ᵀ)) = trace (P⁻¹ * St) := by
    rw [trace_mul_comm, Matrix.mul_assoc, transpose_nonsing_inv,
        nonsing_inv_mul _ hTt, mul_one]
  rw [t1, t2]

/- ──────────────────────────────────────────────────────────────────────
   Part 2: the Riccati stationarity equation is congruence-equivariant
   ────────────────────────────────────────────────────────────────────── -/

/-- **Riccati equivariance (forward).** If `P Sg P = St`, then the
    GL-transported triple satisfies the transported Riccati equation. -/
theorem riccati_congruence_equivariant
    (P Sg St T : Matrix d d ℝ) (hT : IsUnit T.det)
    (hric : P * Sg * P = St) :
    (T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * Sg * T) * (T⁻¹ * P * T⁻¹ᵀ)
      = T⁻¹ * St * T⁻¹ᵀ := by
  have hTt : IsUnit Tᵀ.det := by rwa [det_transpose]
  have h1 : T⁻¹ᵀ * Tᵀ = 1 := by
    rw [transpose_nonsing_inv]; exact nonsing_inv_mul _ hTt
  calc (T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * Sg * T) * (T⁻¹ * P * T⁻¹ᵀ)
      = T⁻¹ * P * ((T⁻¹ᵀ * Tᵀ) * (Sg * ((T * T⁻¹) * (P * T⁻¹ᵀ)))) := by
        simp only [Matrix.mul_assoc]
    _ = T⁻¹ * (P * Sg * P) * T⁻¹ᵀ := by
        rw [h1, mul_nonsing_inv _ hT, one_mul, one_mul]
        simp only [Matrix.mul_assoc]
    _ = T⁻¹ * St * T⁻¹ᵀ := by rw [hric]

/-- **Riccati equivariance (iff form).** The GL action is a bijection on
    solutions: `P` solves the original equation iff its transport solves
    the transported one. Combined with uniqueness of the SPD solution
    (the geometric mean), this makes PSGD's Newton-type fixed point a
    fully GL-equivariant object. -/
theorem riccati_congruence_equivariant_iff
    (P Sg St T : Matrix d d ℝ) (hT : IsUnit T.det) :
    P * Sg * P = St ↔
    (T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * Sg * T) * (T⁻¹ * P * T⁻¹ᵀ)
      = T⁻¹ * St * T⁻¹ᵀ := by
  constructor
  · exact riccati_congruence_equivariant P Sg St T hT
  · intro h
    have hTt : IsUnit Tᵀ.det := by rwa [det_transpose]
    -- transport back with T⁻¹
    have h' := riccati_congruence_equivariant _ _ _ T⁻¹
      (isUnit_nonsing_inv_det T hT) h
    -- simplify (T⁻¹)⁻¹ = T (also rewrites inside the transposes)
    have e1 : T⁻¹⁻¹ = T := nonsing_inv_nonsing_inv _ hT
    rw [e1] at h'
    -- h' : (T * (T⁻¹PT⁻¹ᵀ) * Tᵀ) * (T⁻¹ᵀ * (TᵀSgT) * T⁻¹) * (...) = T * (T⁻¹StT⁻¹ᵀ) * Tᵀ
    have h3 : T⁻¹ᵀ * Tᵀ = 1 := by
      rw [transpose_nonsing_inv]; exact nonsing_inv_mul _ hTt
    have h4 : Tᵀ * T⁻¹ᵀ = 1 := by
      rw [transpose_nonsing_inv]; exact mul_nonsing_inv _ hTt
    have c1 : T * (T⁻¹ * P * T⁻¹ᵀ) * Tᵀ = P := by
      calc T * (T⁻¹ * P * T⁻¹ᵀ) * Tᵀ
          = (T * T⁻¹) * P * (T⁻¹ᵀ * Tᵀ) := by simp only [Matrix.mul_assoc]
        _ = P := by rw [mul_nonsing_inv _ hT, h3, one_mul, mul_one]
    have c2 : T⁻¹ᵀ * (Tᵀ * Sg * T) * T⁻¹ = Sg := by
      calc T⁻¹ᵀ * (Tᵀ * Sg * T) * T⁻¹
          = (T⁻¹ᵀ * Tᵀ) * Sg * (T * T⁻¹) := by simp only [Matrix.mul_assoc]
        _ = Sg := by rw [h3, mul_nonsing_inv _ hT, one_mul, mul_one]
    have c3 : T * (T⁻¹ * St * T⁻¹ᵀ) * Tᵀ = St := by
      calc T * (T⁻¹ * St * T⁻¹ᵀ) * Tᵀ
          = (T * T⁻¹) * St * (T⁻¹ᵀ * Tᵀ) := by simp only [Matrix.mul_assoc]
        _ = St := by rw [mul_nonsing_inv _ hT, h3, one_mul, mul_one]
    rwa [c1, c2, c3] at h'

/- ──────────────────────────────────────────────────────────────────────
   Part 3: exponent −1 is congruence-natural; exponent −1/2 is not
   ────────────────────────────────────────────────────────────────────── -/

/-- **Exponent −1 is congruence-natural for every invertible `T`.**
    `(Tᵀ M T)⁻¹ = T⁻¹ M⁻¹ T⁻¹ᵀ`. This is why the Newton-type fixed
    point `P = H⁻¹` transports correctly under any GL gauge action. -/
theorem inv_congruence_natural (M T : Matrix d d ℝ) (hT : IsUnit T.det) :
    (Tᵀ * M * T)⁻¹ = T⁻¹ * M⁻¹ * T⁻¹ᵀ := by
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, transpose_nonsing_inv,
      Matrix.mul_assoc]

/-- **Whitening transport succeeds for orthogonal gauges.** If `P` whitens
    `M` (`P M P = 1`) and `Q` is orthogonal, then the transported
    `Qᵀ P Q` whitens the transported `Qᵀ M Q`. Whitening's equivariance
    group contains O(d). -/
theorem whitening_orthogonal_natural (P M Q : Matrix d d ℝ)
    (hQ : Qᵀ * Q = 1) (hQ' : Q * Qᵀ = 1) (hw : P * M * P = 1) :
    (Qᵀ * P * Q) * (Qᵀ * M * Q) * (Qᵀ * P * Q) = 1 := by
  calc (Qᵀ * P * Q) * (Qᵀ * M * Q) * (Qᵀ * P * Q)
      = Qᵀ * P * ((Q * Qᵀ) * (M * ((Q * Qᵀ) * (P * Q)))) := by
        simp only [Matrix.mul_assoc]
    _ = Qᵀ * (P * M * P) * Q := by
        rw [hQ', one_mul, one_mul]; simp only [Matrix.mul_assoc]
    _ = Qᵀ * Q := by rw [hw, mul_one]
    _ = 1 := hQ

/-- **Whitening transport fails for a GL gauge: concrete 2×2 witness.**
    Take `M = diag(4,1)` with whitener `P = diag(1/2,1)` (`P M P = 1`),
    and the shear `R = [[1,1],[0,1]]`. The GL-transported whitener
    `R⁻¹ P R⁻ᵀ` does NOT whiten the transported data `Rᵀ M R`:
    the product is `[[2,-1],[-1,1]] ≠ 1`. Hence the whitening fixed
    point (exponent −1/2) is not GL-equivariant, and Muon-style
    whitening cannot be gauge-invariant without a gauge fixing. -/
theorem whitening_not_congruence_natural :
    ∃ P M R Rinv : Matrix (Fin 2) (Fin 2) ℚ,
      R * Rinv = 1 ∧ Rinv * R = 1 ∧ P * M * P = 1 ∧
      (Rinv * P * Rinvᵀ) * (Rᵀ * M * R) * (Rinv * P * Rinvᵀ) ≠ 1 := by
  refine ⟨!![1/2, 0; 0, 1], !![4, 0; 0, 1], !![1, 1; 0, 1], !![1, -1; 0, 1],
          ?_, ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
  · intro h
    -- replace transposes by literals, then collapse the 2x2 products;
    -- the (0,0) entry of the transported-whitening product is 2, not 1
    have ht1 : (!![1, -1; 0, 1] : Matrix (Fin 2) (Fin 2) ℚ)ᵀ
        = !![1, 0; -1, 1] := by
      ext i j; fin_cases i <;> fin_cases j <;> rfl
    have ht2 : (!![1, 1; 0, 1] : Matrix (Fin 2) (Fin 2) ℚ)ᵀ
        = !![1, 0; 1, 1] := by
      ext i j; fin_cases i <;> fin_cases j <;> rfl
    rw [ht1, ht2, Matrix.one_fin_two] at h
    simp only [Matrix.mul_fin_two] at h
    have h00 := Matrix.ext_iff.mpr h 0 0
    norm_num at h00

/- ──────────────────────────────────────────────────────────────────────
   Part 4: LoRA gauge equivariance of the PSGD Newton-metric update
   ────────────────────────────────────────────────────────────────────── -/

/-- **PSGD's Newton-metric factor update is LoRA-gauge-equivariant.**
    Under the gauge action `B' = B R⁻¹ᵀ` (so `A' = A R` and
    `W = A Bᵀ = A' B'ᵀ`), the update `ΔA = G B (BᵀB)⁻¹` transforms as
    `ΔA' = ΔA · R` — the exact factor-form equivariance that Cesista
    et al. prove for LoRA-Muon (their Prop. 3), obtained here for the
    fixed point of PSGD's Newton criterion with no gauge fixing. -/
theorem lora_newton_gauge_equivariant
    (G : Matrix m n ℝ) (B : Matrix n r ℝ) (R : Matrix r r ℝ)
    (hR : IsUnit R.det) (hSB : IsUnit (Bᵀ * B).det) :
    G * (B * R⁻¹ᵀ) * (((B * R⁻¹ᵀ)ᵀ * (B * R⁻¹ᵀ))⁻¹)
      = (G * B * (Bᵀ * B)⁻¹) * R := by
  have hRt : IsUnit Rᵀ.det := by rwa [det_transpose]
  have hRinvT : R⁻¹ᵀ = Rᵀ⁻¹ := transpose_nonsing_inv R
  -- Gram transport: (B R⁻¹ᵀ)ᵀ (B R⁻¹ᵀ) = R⁻¹ (BᵀB) Rᵀ⁻¹
  have hGram : (B * R⁻¹ᵀ)ᵀ * (B * R⁻¹ᵀ) = R⁻¹ * (Bᵀ * B) * Rᵀ⁻¹ := by
    rw [transpose_mul, transpose_transpose]
    calc R⁻¹ * Bᵀ * (B * R⁻¹ᵀ)
        = R⁻¹ * (Bᵀ * B) * R⁻¹ᵀ := by simp only [Matrix.mul_assoc]
      _ = R⁻¹ * (Bᵀ * B) * Rᵀ⁻¹ := by rw [hRinvT]
  have hGramInv : ((B * R⁻¹ᵀ)ᵀ * (B * R⁻¹ᵀ))⁻¹ = Rᵀ * (Bᵀ * B)⁻¹ * R := by
    rw [hGram, Matrix.mul_inv_rev, Matrix.mul_inv_rev,
        nonsing_inv_nonsing_inv _ hRt, nonsing_inv_nonsing_inv _ hR,
        Matrix.mul_assoc]
  rw [hGramInv, hRinvT]
  calc G * (B * Rᵀ⁻¹) * (Rᵀ * (Bᵀ * B)⁻¹ * R)
      = G * B * ((Rᵀ⁻¹ * Rᵀ) * ((Bᵀ * B)⁻¹ * R)) := by
        simp only [Matrix.mul_assoc]
    _ = G * B * ((Bᵀ * B)⁻¹ * R) := by
        rw [nonsing_inv_mul _ hRt, Matrix.one_mul]
    _ = G * B * (Bᵀ * B)⁻¹ * R := by
        simp only [Matrix.mul_assoc]

/-- **Corollary: the induced weight-space update is gauge-invariant.**
    `ΔA' · B'ᵀ = ΔA · Bᵀ` — the same weight-space step from every
    representative of the gauge class. -/
theorem lora_newton_gauge_invariant_induced
    (G : Matrix m n ℝ) (B : Matrix n r ℝ) (R : Matrix r r ℝ)
    (hR : IsUnit R.det) (hSB : IsUnit (Bᵀ * B).det) :
    (G * (B * R⁻¹ᵀ) * (((B * R⁻¹ᵀ)ᵀ * (B * R⁻¹ᵀ))⁻¹)) * (B * R⁻¹ᵀ)ᵀ
      = (G * B * (Bᵀ * B)⁻¹) * Bᵀ := by
  rw [lora_newton_gauge_equivariant G B R hR hSB, transpose_mul,
      transpose_transpose]
  calc G * B * (Bᵀ * B)⁻¹ * R * (R⁻¹ * Bᵀ)
      = G * B * (Bᵀ * B)⁻¹ * ((R * R⁻¹) * Bᵀ) := by
        simp only [Matrix.mul_assoc]
    _ = G * B * (Bᵀ * B)⁻¹ * Bᵀ := by
        rw [mul_nonsing_inv _ hR, Matrix.one_mul]

/- ──────────────────────────────────────────────────────────────────────
   Part 5: constrained PSGD in closed form (the OGD family)
   ────────────────────────────────────────────────────────────────────── -/

section Constrained

variable (P : Matrix d d ℝ) (C : Matrix d k ℝ)

/-- The projected preconditioner `P_C = P − P C (Cᵀ P C)⁻¹ Cᵀ P`. -/
noncomputable def projPrecond : Matrix d d ℝ :=
  P - P * C * (Cᵀ * P * C)⁻¹ * (Cᵀ * P)

/-- **The constrained update satisfies the constraints exactly:**
    `Cᵀ P_C = 0`, hence `Cᵀ (P_C g) = 0` for every gradient `g` —
    machine-precision OGD in one shot, no dual ascent. -/
theorem constrained_update_in_kernel (hM : IsUnit (Cᵀ * P * C).det) :
    Cᵀ * projPrecond P C = 0 := by
  unfold projPrecond
  rw [Matrix.mul_sub]
  have e : Cᵀ * (P * C * (Cᵀ * P * C)⁻¹ * (Cᵀ * P))
      = (Cᵀ * P * C) * (Cᵀ * P * C)⁻¹ * (Cᵀ * P) := by
    simp only [Matrix.mul_assoc]
  rw [e, mul_nonsing_inv _ hM, Matrix.one_mul, sub_self]

/-- **KKT stationarity of the constrained update.** With `δ = −(P_C g)`,
    there is an explicit multiplier `λ = (Cᵀ P C)⁻¹ Cᵀ P g` with
    `g + P⁻¹ δ = C λ`: the closed form is the exact solution of
    `min ⟨g, δ⟩ + ½ δᵀ P⁻¹ δ  s.t.  Cᵀ δ = 0`. -/
theorem constrained_update_kkt (hP : IsUnit P.det) (g : Matrix d Unit ℝ) :
    g + P⁻¹ * (-(projPrecond P C * g))
      = C * ((Cᵀ * P * C)⁻¹ * (Cᵀ * P) * g) := by
  unfold projPrecond
  rw [Matrix.mul_neg, Matrix.sub_mul, Matrix.mul_sub, neg_sub]
  have e1 : P⁻¹ * (P * g) = g := by
    rw [← Matrix.mul_assoc, nonsing_inv_mul _ hP, Matrix.one_mul]
  have e2 : P⁻¹ * (P * C * (Cᵀ * P * C)⁻¹ * (Cᵀ * P) * g)
      = C * ((Cᵀ * P * C)⁻¹ * (Cᵀ * P) * g) := by
    calc P⁻¹ * (P * C * (Cᵀ * P * C)⁻¹ * (Cᵀ * P) * g)
        = (P⁻¹ * P) * (C * ((Cᵀ * P * C)⁻¹ * ((Cᵀ * P) * g))) := by
          simp only [Matrix.mul_assoc]
      _ = C * ((Cᵀ * P * C)⁻¹ * ((Cᵀ * P) * g)) := by
          rw [nonsing_inv_mul _ hP, Matrix.one_mul]
      _ = C * ((Cᵀ * P * C)⁻¹ * (Cᵀ * P) * g) := by
          simp only [Matrix.mul_assoc]
  rw [e1, e2]
  abel

/-- **The projected preconditioner is GL-equivariant.** Under
    `P' = T⁻¹ P T⁻¹ᵀ` and `C' = Tᵀ C` (covector transport), the Gram
    matrix `Cᵀ P C` is invariant and `P_C` transports exactly like `P`:
    `P'_{C'} = T⁻¹ P_C T⁻¹ᵀ`. Constrained PSGD therefore inherits the
    full gauge invariance of unconstrained PSGD. -/
theorem constrained_preconditioner_equivariant
    (T : Matrix d d ℝ) (hT : IsUnit T.det) :
    projPrecond (T⁻¹ * P * T⁻¹ᵀ) (Tᵀ * C)
      = T⁻¹ * projPrecond P C * T⁻¹ᵀ := by
  have hTt : IsUnit Tᵀ.det := by rwa [det_transpose]
  have h1 : T⁻¹ᵀ * Tᵀ = 1 := by
    rw [transpose_nonsing_inv]; exact nonsing_inv_mul _ hTt
  have h2 : (Tᵀ * C)ᵀ = Cᵀ * T := by rw [transpose_mul, transpose_transpose]
  -- the Gram matrix is gauge-invariant
  have hGram : (Tᵀ * C)ᵀ * (T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * C) = Cᵀ * P * C := by
    rw [h2]
    calc Cᵀ * T * (T⁻¹ * P * T⁻¹ᵀ) * (Tᵀ * C)
        = Cᵀ * ((T * T⁻¹) * (P * ((T⁻¹ᵀ * Tᵀ) * C))) := by
          simp only [Matrix.mul_assoc]
      _ = Cᵀ * P * C := by
          rw [mul_nonsing_inv _ hT, h1, Matrix.one_mul, Matrix.one_mul]
          simp only [Matrix.mul_assoc]
  unfold projPrecond
  rw [hGram, h2]
  have e : T⁻¹ * P * T⁻¹ᵀ * (Tᵀ * C) * (Cᵀ * P * C)⁻¹ * (Cᵀ * T * (T⁻¹ * P * T⁻¹ᵀ))
      = T⁻¹ * (P * C * (Cᵀ * P * C)⁻¹ * (Cᵀ * P)) * T⁻¹ᵀ := by
    calc T⁻¹ * P * T⁻¹ᵀ * (Tᵀ * C) * (Cᵀ * P * C)⁻¹ * (Cᵀ * T * (T⁻¹ * P * T⁻¹ᵀ))
        = T⁻¹ * (P * ((T⁻¹ᵀ * Tᵀ) * (C * ((Cᵀ * P * C)⁻¹
            * (Cᵀ * ((T * T⁻¹) * (P * T⁻¹ᵀ))))))) := by
          simp only [Matrix.mul_assoc]
      _ = T⁻¹ * (P * C * (Cᵀ * P * C)⁻¹ * (Cᵀ * P)) * T⁻¹ᵀ := by
          rw [h1, mul_nonsing_inv _ hT, one_mul, one_mul]
          simp only [Matrix.mul_assoc]
  rw [e, Matrix.mul_sub, Matrix.sub_mul]

/-- **OGD is the `P = 1` corner.** The projected preconditioner reduces
    to the orthogonal projector onto `ker Cᵀ`, and it is idempotent —
    Farajtabar et al.'s Orthogonal Gradient Descent is constrained PSGD
    with the identity preconditioner. -/
theorem ogd_projector_idempotent (hC : IsUnit (Cᵀ * C).det) :
    projPrecond (1 : Matrix d d ℝ) C * projPrecond 1 C
      = projPrecond 1 C := by
  have hproj : projPrecond (1 : Matrix d d ℝ) C
      = 1 - C * (Cᵀ * C)⁻¹ * Cᵀ := by
    unfold projPrecond
    simp only [Matrix.one_mul, Matrix.mul_one]
  have hPi : (C * (Cᵀ * C)⁻¹ * Cᵀ) * (C * (Cᵀ * C)⁻¹ * Cᵀ)
      = C * (Cᵀ * C)⁻¹ * Cᵀ := by
    calc (C * (Cᵀ * C)⁻¹ * Cᵀ) * (C * (Cᵀ * C)⁻¹ * Cᵀ)
        = C * (((Cᵀ * C)⁻¹ * (Cᵀ * C)) * ((Cᵀ * C)⁻¹ * Cᵀ)) := by
          simp only [Matrix.mul_assoc]
      _ = C * ((Cᵀ * C)⁻¹ * Cᵀ) := by
          rw [nonsing_inv_mul _ hC, Matrix.one_mul]
      _ = C * (Cᵀ * C)⁻¹ * Cᵀ := by simp only [Matrix.mul_assoc]
  rw [hproj]
  have hzero : (C * (Cᵀ * C)⁻¹ * Cᵀ) * (1 - C * (Cᵀ * C)⁻¹ * Cᵀ) = 0 := by
    rw [Matrix.mul_sub, Matrix.mul_one, hPi, sub_self]
  rw [Matrix.sub_mul, Matrix.one_mul, hzero, sub_zero]

end Constrained

/- ──────────────────────────────────────────────────────────────────────
   Part 6: the block-diagonal restriction and the "joint criterion"
   question. For P = diag(P_A, P_B), Li's criterion only sees the
   DIAGONAL blocks of the pair statistics: fitting per-tensor
   preconditioners to joint pairs already IS the joint-criterion optimum
   over the block-diagonal family. The design choice therefore lives in
   the pairs (joint vs block probes), not in the criterion; representing
   cross-block curvature requires enlarging the preconditioner family
   (e.g. Li's LRA over the concatenated parameters), not the loss.
   ────────────────────────────────────────────────────────────────────── -/

/-- Trace of a 2×2 block matrix is the sum of the diagonal-block traces. -/
theorem trace_fromBlocks_eq
    (A : Matrix m m ℝ) (B : Matrix m n ℝ) (C : Matrix n m ℝ)
    (D : Matrix n n ℝ) :
    trace (fromBlocks A B C D) = trace A + trace D := by
  simp [Matrix.trace, Matrix.diag, Fintype.sum_sum_type]

/-- Inverse of a block-diagonal matrix, blockwise. -/
theorem blockdiag_inv (PA : Matrix m m ℝ) (PB : Matrix n n ℝ)
    (hA : IsUnit PA.det) (hB : IsUnit PB.det) :
    (fromBlocks PA 0 0 PB)⁻¹ = fromBlocks PA⁻¹ 0 0 PB⁻¹ := by
  apply inv_eq_right_inv
  rw [fromBlocks_multiply]
  simp [mul_nonsing_inv _ hA, mul_nonsing_inv _ hB, fromBlocks_one]

/-- **The block-diagonal restriction of Li's criterion decouples through
    the diagonal blocks of the pair statistics.** In particular the
    off-diagonal blocks of Σ_h and Σ_v are invisible to a block-diagonal
    preconditioner: minimizing the joint criterion over diag(P_A, P_B)
    is exactly two independent per-block fits to ((Σ_h)_ii, (Σ_v)_ii).
    With joint probes, (Σ_h)_AA = H_AA² + H_AB·H_ABᵀ (check V13b), which
    is why the "joint criterion" cannot rescue joint probing: the pairs,
    not the criterion, decide the fixed point. -/
theorem blockdiag_criterion_decouples
    (PA Sh11 Sv11 : Matrix m m ℝ) (PB Sh22 Sv22 : Matrix n n ℝ)
    (Sh12 Sv12 : Matrix m n ℝ) (Sh21 Sv21 : Matrix n m ℝ)
    (hA : IsUnit PA.det) (hB : IsUnit PB.det) :
    trace (fromBlocks PA 0 0 PB * fromBlocks Sh11 Sh12 Sh21 Sh22)
      + trace ((fromBlocks PA 0 0 PB)⁻¹ * fromBlocks Sv11 Sv12 Sv21 Sv22)
      = (trace (PA * Sh11) + trace (PA⁻¹ * Sv11))
        + (trace (PB * Sh22) + trace (PB⁻¹ * Sv22)) := by
  rw [blockdiag_inv PA PB hA hB, fromBlocks_multiply, fromBlocks_multiply,
      trace_fromBlocks_eq, trace_fromBlocks_eq]
  simp only [Matrix.zero_mul, Matrix.mul_zero, add_zero, zero_add]
  ring
