/-
  # Whitening framework: criteria, update rules, and fixed-point theorems
  # ──────────────────────────────────────────────────────────────────────
  #
  # Goal: express every PSGD result as
  #
  #     "under assumptions X, update rule Y satisfies criterion Z."
  #
  # A new criterion = a new `Prop`. A new update rule = a new function.
  # A new theorem = a proof that the two compose. If you add a criterion
  # file that mirrors this one, you should be able to drop it into
  # `PsgdProofs.lean` and have everything compose automatically.
-/
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.Basic

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## Criteria — Props we want update rules to satisfy -/

/-- **Whitening criterion.** `P` whitens the covariance `Sig` at scale `c`:
    `P · Sig · P = c • I`. With `Sig = 𝔼[ggᵀ]` and `c = n` this is the
    fixed-point condition Li (2015) derives from the balanced criterion
    `tr(P Σ) + tr(P⁻¹)`. -/
def IsWhitening (P Sig : Matrix n n ℝ) (c : ℝ) : Prop :=
  P * Sig * P = c • (1 : Matrix n n ℝ)

/-- **Empirical whitening criterion.** The preconditioned gradient has
    covariance `c • I`: `(P G)(P G)ᵀ = c • I`. This is the blog's
    `ℰ* = c·I` condition, stated in terms of the gradient `G` rather than
    its covariance. -/
def IsEmpiricallyWhitening (P G : Matrix n n ℝ) (c : ℝ) : Prop :=
  (P * G) * (P * G)ᵀ = c • (1 : Matrix n n ℝ)

/-- **Orthogonality criterion.** `Q` has orthonormal columns. -/
def IsOrthogonal (Q : Matrix n n ℝ) : Prop := Qᵀ * Q = 1

/-- **Inverse-square-root criterion.** `P` is a square root of `Sig⁻¹`.
    For SPD `Sig` this is the unique SPD solution. -/
def IsInverseSquareRoot (P Sig : Matrix n n ℝ) : Prop :=
  P * P = Sig⁻¹

/-- **Fixed point of an update rule.** `update x = x`. -/
def IsFixedPoint {α : Type*} (update : α → α) (x : α) : Prop := update x = x

/-- **Preserves Gram factorization.** A rule `Ω` (thought of as a left-
    multiplication gauge correction) preserves the Gram matrix `QᵀQ` of
    every `Q`: `(Ω Q)ᵀ (Ω Q) = QᵀQ`. This is the criterion a gauge
    correction must satisfy to be a "pure gauge" — it doesn't perturb the
    preconditioner `P = QᵀQ`, only its representation. -/
def PreservesGramFactorization (Ω : Matrix n n ℝ) : Prop :=
  ∀ Q : Matrix n n ℝ, (Ω * Q)ᵀ * (Ω * Q) = Qᵀ * Q

/-- **Coordinate-change equivalence.** Given an invertible `Q`, the
    preconditioned update `θ − η (QᵀQ) g` on `θ` is equivalent to plain
    SGD with gradient `Q g` on the transformed coordinate `φ = Q⁻ᵀ θ`.
    I.e., applying the coordinate change `Q⁻ᵀ` intertwines the two
    updates.  This is "preconditioning is coordinate change" as a
    criterion. -/
def IsCoordinateChange (Q : Matrix n n ℝ) : Prop :=
  ∀ (θ g : n → ℝ) (η : ℝ),
    (Qᵀ)⁻¹ *ᵥ (θ - η • (Qᵀ * Q) *ᵥ g) = (Qᵀ)⁻¹ *ᵥ θ - η • (Q *ᵥ g)

/-- **Diagonal with strictly positive entries.** A diagonal matrix
    `D` has `0 < D i i` for every `i`. (Off-diagonal entries are zero by
    the `diagonal` constructor.) This is the criterion ARO's base-rule
    preconditioners must satisfy for the `R D Rᵀ ≻ 0` argument. -/
def IsDiagonalPositive (d : n → ℝ) : Prop := ∀ i, 0 < d i

/-- **Symmetric matrix criterion.** `Aᵀ = A`. Distinct from
    Mathlib's `IsSymm` (which uses `conjTranspose` and carries
    star-ring typeclasses); we state the real-valued version directly
    so proofs in this project don't need to unfold the star machinery. -/
def IsSymmetricMatrix (A : Matrix n n ℝ) : Prop := Aᵀ = A

/-- **Skew-symmetric matrix criterion.** `Aᵀ = -A`. -/
def IsSkewSymmetric (A : Matrix n n ℝ) : Prop := Aᵀ = -A

/-- **Second-moment criterion.** `R` decomposes as signal covariance
    plus noise covariance with an explicit cross term. Independence
    makes the cross term zero, but that is outside this algebraic
    layer. -/
def IsSignalNoiseCovariance (R : Matrix n n ℝ) (H : Matrix n n ℝ)
    (Rθ Rε C : Matrix n n ℝ) : Prop :=
  R = H * Rθ * Hᵀ + C + Rε

/-- **Scalar whitening optimum criterion.** A positive scalar `p` is
    the optimum of `f(p) = p·σ + n/p` (the scalar Criterion 3) iff
    `p² = n/σ`, i.e., `p = √(n/σ)`. -/
def IsScalarWhiteningOptimum (p sigma n_val : ℝ) : Prop :=
  p ^ 2 = n_val / sigma

/-! ## Criterion equivalences -/

/-- **Riccati form ↔ inverse-square-root.** When `Sig` is invertible,
    `Sig · P² = I` is equivalent to `P² = Sig⁻¹`. This is the reason
    the PSGD whitening criterion and the matrix-sign preconditioner
    coincide: the Riccati stationary condition *is* the
    inverse-square-root condition. -/
theorem sig_mul_sq_iff_inv_sqrt (P Sig : Matrix n n ℝ)
    (hSig : IsUnit Sig.det) :
    Sig * (P * P) = 1 ↔ IsInverseSquareRoot P Sig := by
  unfold IsInverseSquareRoot
  constructor
  · intro h
    calc P * P = Sig⁻¹ * (Sig * (P * P)) := by
          rw [← mul_assoc, nonsing_inv_mul _ hSig, one_mul]
      _ = Sig⁻¹ := by rw [h, mul_one]
  · intro h
    rw [h, mul_nonsing_inv _ hSig]

/-- **Symmetric whitening ⇒ empirical whitening.** If `P` is symmetric
    and `P · (G Gᵀ) · P = c • I` (covariance whitening), then
    `(P G)(P G)ᵀ = c • I` (empirical whitening of the gradient). The
    implication holds for any symmetric `P` and any `G`; no invertibility
    needed. -/
theorem isWhitening_imp_isEmpiricallyWhitening
    (P G : Matrix n n ℝ) (c : ℝ) (hPsym : Pᵀ = P)
    (hW : IsWhitening P (G * Gᵀ) c) :
    IsEmpiricallyWhitening P G c := by
  unfold IsWhitening at hW
  unfold IsEmpiricallyWhitening
  rw [transpose_mul, hPsym]
  rw [mul_assoc P G (Gᵀ * P), ← mul_assoc G Gᵀ P, ← mul_assoc P (G * Gᵀ) P]
  exact hW

/-- **Polar-factor criterion implies orthogonality.** If `P² = (MᵀM)⁻¹`
    (so `P` is the inverse square root of the Gram matrix), and `P` is
    symmetric, then `M · P` has orthonormal columns. This is the
    algebraic heart of the matrix-sign / polar-factor connection: *the
    whitened gradient is orthogonal*.

    The blog's `msign(M) = M(MᵀM)^{-1/2}` claim decomposes into this
    theorem plus the existence of the SPD square root. Existence is
    not yet in Mathlib; the algebraic step is formalized here. -/
theorem inverse_sqrt_gram_gives_orthogonal_columns
    (P M : Matrix n n ℝ) (hPsym : Pᵀ = P)
    (hSqrt : IsInverseSquareRoot P (Mᵀ * M))
    (hInvertible : IsUnit (Mᵀ * M).det) :
    IsOrthogonal (M * P) := by
  unfold IsInverseSquareRoot at hSqrt
  unfold IsOrthogonal
  -- (MP)ᵀ(MP) = Pᵀ Mᵀ M P = P (MᵀM) P  [using Pᵀ = P]
  rw [transpose_mul, hPsym]
  -- Now: P * Mᵀ * M * (M * P wait, structure is (Pᵀ Mᵀ)(M P))
  -- After transpose_mul: (M*P)ᵀ = Pᵀ * Mᵀ = P * Mᵀ
  -- Goal: P * Mᵀ * (M * P) = 1
  -- Reassociate to P * (MᵀM) * P:
  rw [mul_assoc P Mᵀ (M * P), ← mul_assoc Mᵀ M P, ← mul_assoc P (Mᵀ * M) P]
  -- Goal: P * (MᵀM) * P = 1.
  -- From hSqrt: P*P = (MᵀM)⁻¹, so (MᵀM) * (P*P) = I.
  -- Equivalently P * (MᵀM) * P = I follows if P and (MᵀM) commute, which
  -- they do because (MᵀM) = P⁻² is a polynomial in P. We prove this
  -- directly via the biconditional `sig_mul_sq_iff_inv_sqrt`.
  have h_riccati : (Mᵀ * M) * (P * P) = 1 :=
    (sig_mul_sq_iff_inv_sqrt P (Mᵀ * M) hInvertible).mpr hSqrt
  -- (MᵀM) · P² = I ⟹ (MᵀM) · P = P⁻¹ ⟹ P · (MᵀM) · P = P · P⁻¹ = I
  have hP_unit : IsUnit P.det := by
    -- P² = (MᵀM)⁻¹ is invertible since (MᵀM) is, hence P is invertible
    have hPP_unit : IsUnit (P * P).det := by
      rw [hSqrt]
      exact isUnit_nonsing_inv_det _ hInvertible
    rw [det_mul] at hPP_unit
    exact isUnit_of_mul_isUnit_left hPP_unit
  have h_sigP_eq_invP : (Mᵀ * M) * P = P⁻¹ := by
    have h_mul : ((Mᵀ * M) * P) * P = 1 := by rw [mul_assoc]; exact h_riccati
    -- X * P = 1 ⟹ X = P⁻¹ (for units in Dedekind-finite matrix ring)
    have : P * ((Mᵀ * M) * P) = 1 := mul_eq_one_comm.mp h_mul
    calc (Mᵀ * M) * P = 1 * ((Mᵀ * M) * P) := by rw [one_mul]
      _ = (P⁻¹ * P) * ((Mᵀ * M) * P) := by rw [nonsing_inv_mul _ hP_unit]
      _ = P⁻¹ * (P * ((Mᵀ * M) * P)) := by rw [mul_assoc]
      _ = P⁻¹ * 1 := by rw [this]
      _ = P⁻¹ := mul_one _
  calc P * (Mᵀ * M) * P
      = P * ((Mᵀ * M) * P) := by rw [mul_assoc]
    _ = P * P⁻¹ := by rw [h_sigP_eq_invP]
    _ = 1 := mul_nonsing_inv _ hP_unit
