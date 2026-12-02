/-
  # SpecHB-SAM audit: Appendix A (exact tangent spectral ascent)
  # ─────────────────────────────────────────────────────────────
  #
  # Draft: E. Walters, "Sharpness-Aware Minimization on the Hyperball", Appendix A.
  #
  # Abstract setting: a real inner-product space `F` (Frobenius matrices), a feasible
  # set `C` (the spectral unit ball) and a function `N` (the nuclear norm) obeying the
  # Hölder inequality `⟪M, E⟫ ≤ N M` for `E ∈ C`. The SVD facts (Hölder for
  # spectral/nuclear, `⟪M, Ortho M⟫ = ‖M‖_*`) enter only as hypotheses.
  #
  #   * `weak_duality`      : h(G;W) ≤ N(G − λW) for every λ (the "≤" half of (15)).
  #   * `lagrangian_tangent`: ⟪G − λW, E⟫ = ⟪G, E⟫ on the tangent space.
  #   * `primal_certificate`: a feasible tangent E with ⟪G,E⟫ = N(G − λW) is optimal
  #                           and λ is dual-optimal (how E* = Ortho(G − λ*W) is certified).
  #   * `bracket_theta`     : the tangent convex combination weight θ ∈ [0,1].
  #   * `bracket_feasible`  : the combination stays in any norm ball (‖Ẽ‖_op ≤ 1).
  #   * `certified_gap`     : φ(λ*) − ⟪G, Ẽ⟫ ≤ N_W (λ_hi − λ_lo), N_W ≥ ⟪O_lo, W⟫.
  #   * `kink_Z`            : the rank-deficient completion Z has ⟪Z, W⊥⟫ = −a and
  #                           coefficient |a|/N(W⊥) ≤ 1 under the optimality condition.
  #
  # Strong duality (Slater) and uniqueness at full rank are NOT formalised (they need
  # the nuclear-norm subdifferential); they were checked numerically with CVXPY.
-/
import Mathlib

open scoped RealInnerProductSpace

namespace SpecHB

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

lemma lagrangian_tangent (G W E : F) (lam : ℝ) (hE : ⟪E, W⟫ = 0) :
    ⟪G - lam • W, E⟫ = ⟪G, E⟫ := by
  rw [inner_sub_left, real_inner_smul_left, real_inner_comm E W, hE, mul_zero, sub_zero]

/-- Weak duality: every feasible tangent `E` satisfies `⟪G,E⟫ ≤ N(G − λW)`. -/
theorem weak_duality (N : F → ℝ) (C : Set F) (hHolder : ∀ M, ∀ E ∈ C, ⟪M, E⟫ ≤ N M)
    (G W E : F) (hEC : E ∈ C) (hE : ⟪E, W⟫ = 0) (lam : ℝ) :
    ⟪G, E⟫ ≤ N (G - lam • W) := by
  rw [← lagrangian_tangent G W E lam hE]; exact hHolder _ _ hEC

/-- Certificate: a feasible tangent `E⋆` achieving `N(G − λ⋆W)` is primal optimal and
`λ⋆` is dual optimal. -/
theorem primal_certificate (N : F → ℝ) (C : Set F) (hHolder : ∀ M, ∀ E ∈ C, ⟪M, E⟫ ≤ N M)
    (G W Es : F) (lams : ℝ) (hEC : Es ∈ C) (hE : ⟪Es, W⟫ = 0) (hval : ⟪G, Es⟫ = N (G - lams • W)) :
    (∀ E ∈ C, ⟪E, W⟫ = 0 → ⟪G, E⟫ ≤ ⟪G, Es⟫) ∧ (∀ lam : ℝ, N (G - lams • W) ≤ N (G - lam • W)) := by
  refine ⟨fun E hEC' hE' => ?_, fun lam => ?_⟩
  · rw [hval]; exact weak_duality N C hHolder G W E hEC' hE' lams
  · rw [← hval]; exact weak_duality N C hHolder G W Es hEC hE lam

/-- The bracket weight `θ = −g_hi/(g_lo − g_hi)` lies in `[0,1]` and makes the
combination tangent. -/
lemma bracket_theta (glo ghi : ℝ) (hlo : 0 ≤ glo) (hhi : ghi ≤ 0) (hne : glo ≠ ghi) :
    let θ := -ghi / (glo - ghi)
    0 ≤ θ ∧ θ ≤ 1 ∧ θ * glo + (1 - θ) * ghi = 0 := by
  intro θ
  have hpos : 0 < glo - ghi := lt_of_le_of_ne (by linarith) (fun h => hne (by linarith))
  refine ⟨div_nonneg (by linarith) hpos.le, (div_le_one hpos).mpr (by linarith), ?_⟩
  simp only [θ]; field_simp; ring

/-- Convex combinations stay in any norm ball (`‖Ẽ‖_op ≤ 1`). -/
lemma bracket_feasible {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] (A B : V) (θ : ℝ)
    (h0 : 0 ≤ θ) (h1 : θ ≤ 1) (hA : ‖A‖ ≤ 1) (hB : ‖B‖ ≤ 1) : ‖θ • A + (1 - θ) • B‖ ≤ 1 := by
  calc ‖θ • A + (1 - θ) • B‖ ≤ ‖θ • A‖ + ‖(1 - θ) • B‖ := norm_add_le _ _
    _ = θ * ‖A‖ + (1 - θ) * ‖B‖ := by
        rw [norm_smul, norm_smul, Real.norm_of_nonneg h0, Real.norm_of_nonneg (by linarith)]
    _ ≤ θ * 1 + (1 - θ) * 1 := by gcongr; linarith
    _ = 1 := by ring

/-- **Certified duality gap.** Let `O_lo, O_hi` be dual-norm maximisers at `λ_lo ≤ λ_hi`
(`⟪G − λW, O⟫ = φ(λ)`), with `g_lo = ⟪O_lo,W⟫ ≥ 0 ≥ g_hi = ⟪O_hi,W⟫`, `g_lo ≤ N_W`
(e.g. `N_W = ‖W‖_*`), and let `φ⋆ ≤ φ(λ_lo), φ(λ_hi)` (φ⋆ is the minimum). With the
tangent weight `θ`, `Ẽ = θ O_lo + (1−θ) O_hi` satisfies `φ⋆ − ⟪G, Ẽ⟫ ≤ N_W (λ_hi − λ_lo)`. -/
theorem certified_gap (G W Olo Ohi : F) (llo lhi φlo φhi φs NW θ : ℝ)
    (hl : llo ≤ lhi) (hφlo : ⟪G - llo • W, Olo⟫ = φlo) (hφhi : ⟪G - lhi • W, Ohi⟫ = φhi)
    (hglo : 0 ≤ ⟪Olo, W⟫) (hNW : ⟪Olo, W⟫ ≤ NW)
    (hs_lo : φs ≤ φlo) (hs_hi : φs ≤ φhi) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (htan : θ * ⟪Olo, W⟫ + (1 - θ) * ⟪Ohi, W⟫ = 0) :
    φs - ⟪G, θ • Olo + (1 - θ) • Ohi⟫ ≤ NW * (lhi - llo) := by
  have elo : ⟪G, Olo⟫ = φlo + llo * ⟪Olo, W⟫ := by
    rw [← hφlo, inner_sub_left, real_inner_smul_left, real_inner_comm Olo W]; ring
  have ehi : ⟪G, Ohi⟫ = φhi + lhi * ⟪Ohi, W⟫ := by
    rw [← hφhi, inner_sub_left, real_inner_smul_left, real_inner_comm Ohi W]; ring
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, elo, ehi]
  set κ := θ * ⟪Olo, W⟫
  have hκ : (1 - θ) * ⟪Ohi, W⟫ = -κ := by linarith
  have hκ0 : 0 ≤ κ := mul_nonneg hθ0 hglo
  have hκN : κ ≤ NW := by
    calc κ ≤ 1 * ⟪Olo, W⟫ := mul_le_mul_of_nonneg_right hθ1 hglo
      _ ≤ NW := by linarith
  have expand : θ * (φlo + llo * ⟪Olo, W⟫) + (1 - θ) * (φhi + lhi * ⟪Ohi, W⟫)
      = θ * φlo + (1 - θ) * φhi + llo * κ + lhi * ((1 - θ) * ⟪Ohi, W⟫) := by ring
  rw [expand, hκ]
  have hconv : φs ≤ θ * φlo + (1 - θ) * φhi := by nlinarith
  have hd : 0 ≤ lhi - llo := by linarith
  nlinarith [mul_le_mul_of_nonneg_right hκN hd]

/-- Rank-deficient completion: `Z = −(a/N(W⊥)) • Ortho(W⊥)` with `⟪Ortho(W⊥), W⊥⟫ = N(W⊥) > 0`
gives `⟪Z, W⊥⟫ = −a`, and its scale `|a|/N(W⊥)` is ≤ 1 iff `|a| ≤ N(W⊥)`. -/
lemma kink_Z (O Wp : F) (a NWp : ℝ) (hN : 0 < NWp) (hO : ⟪O, Wp⟫ = NWp) :
    ⟪(-(a / NWp)) • O, Wp⟫ = -a ∧ (|a| ≤ NWp ↔ |-(a / NWp)| ≤ 1) := by
  refine ⟨?_, ?_⟩
  · rw [real_inner_smul_left, hO]; field_simp
  · rw [abs_neg, abs_div, abs_of_pos hN, div_le_one hN]

end SpecHB
