/-
  # Moment decomposition framework
  # ───────────────────────────────
  #
  # Criteria:
  #   IsSecondMomentDecomp M signal noise
  #     := M = signal·signalᵀ + signal·noiseᵀ + noise·signalᵀ + noise·noiseᵀ
  #   IsSignalPlusNoiseCovariance R signal noise cross
  #     := R = signal·signalᵀ + cross + noise·noiseᵀ
  #
  # These are the algebraic skeleton of Li's Riccati decomposition
  #     R_g = H R_θ Hᵀ + R_ε
  # with `cross = 0` under independence (a probabilistic step that
  # lives outside this formalization).
  #
  # Theorems:
  #   secondMoment_expansion : for any H, v, ε, the outer product of
  #     (Hv + ε) satisfies `IsSecondMomentDecomp`.
  #   signal_factors : the signal term (Hv)(Hv)ᵀ factors as H·(vvᵀ)·Hᵀ.
-/
import PsgdProofs.WhiteningFramework
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

open Matrix

variable {m : Type*} [DecidableEq m] [Fintype m]

/-! ## Criteria -/

/-- **Second-moment decomposition criterion.** `M` decomposes into the
    four outer-product blocks of signal + noise. This is the
    pre-expectation algebraic form of Li's Riccati identity. -/
def IsSecondMomentDecomp (M : Matrix m m ℝ) (signal noise : m → ℝ) : Prop :=
  M = vecMulVec signal signal + vecMulVec signal noise +
      vecMulVec noise signal + vecMulVec noise noise

/-- **Signal-plus-noise covariance criterion.** `R` equals the pure
    signal term plus pure noise term plus an explicit cross term. Under
    independence the cross term vanishes; otherwise it is `E[sig εᵀ] +
    E[ε sigᵀ]`. -/
def IsSignalPlusNoiseCovariance (R : Matrix m m ℝ)
    (signal noise : m → ℝ) (cross : Matrix m m ℝ) : Prop :=
  R = vecMulVec signal signal + cross + vecMulVec noise noise

/-! ## Rule ↔ criterion theorems -/

/-- **Outer product of (Hv + ε) satisfies `IsSecondMomentDecomp`.**
    For any `H : Matrix m m ℝ`, vector `v`, and noise `ε`, the
    instantaneous outer product of `Hv + ε` with itself decomposes
    into the four expected blocks. -/
theorem secondMoment_expansion (H : Matrix m m ℝ) (v ε : m → ℝ) :
    IsSecondMomentDecomp
      (vecMulVec (H *ᵥ v + ε) (H *ᵥ v + ε))
      (H *ᵥ v) ε := by
  unfold IsSecondMomentDecomp
  ext i j
  simp only [vecMulVec_apply, Pi.add_apply, add_apply]
  ring

/-- **Signal term factors.** The outer product `(Hv)(Hv)ᵀ` equals
    `H · (vvᵀ) · Hᵀ`. This is the step by which `E[(Hv)(Hv)ᵀ] = H R_θ Hᵀ`
    when `R_θ = E[vvᵀ]`. -/
theorem signal_outer_product_factors (H : Matrix m m ℝ) (v : m → ℝ) :
    vecMulVec (H *ᵥ v) (H *ᵥ v) = H * vecMulVec v v * Hᵀ := by
  ext i j
  simp only [vecMulVec_apply, mul_apply, mulVec, dotProduct, transpose_apply]
  rw [Finset.sum_mul_sum, Finset.sum_comm]
  apply Finset.sum_congr rfl; intro l _
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl; intro k _; ring

/-- **Second-moment identity (criterion form).** For deterministic
    `H, v, ε`, the rank-one outer product `(Hv+ε)(Hv+ε)ᵀ` satisfies
    `IsSignalNoiseCovariance` with `Rθ = vvᵀ`, `Rε = εεᵀ`, and cross
    term `C = H·v·εᵀ + ε·(Hv)ᵀ`. Under expectation with independence
    and zero-mean ε, `C → 0` and we recover Li's Riccati. -/
theorem secondMoment_isSignalNoiseCovariance
    (H : Matrix m m ℝ) (v ε : m → ℝ) :
    IsSignalNoiseCovariance
      (vecMulVec (H *ᵥ v + ε) (H *ᵥ v + ε))
      H
      (vecMulVec v v)
      (vecMulVec ε ε)
      (vecMulVec (H *ᵥ v) ε + vecMulVec ε (H *ᵥ v)) := by
  unfold IsSignalNoiseCovariance
  rw [← signal_outer_product_factors]
  ext i j
  simp only [vecMulVec_apply, Pi.add_apply, add_apply]
  ring
