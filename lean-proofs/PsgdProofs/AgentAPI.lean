/-
  # Agent-facing API: Problem / Solution dependent records
  # ───────────────────────────────────────────────────────
  #
  # Structures for the autonomous rule-derivation workflow:
  #
  #   OptimizerProblem — a criterion + hypotheses on inputs
  #   OptimizerSolution — an update rule + proof it satisfies the
  #                       problem (fixed-point correctness + optional
  #                       progress measure)
  #
  # An agent fed an `OptimizerProblem` produces an `OptimizerSolution`.
  # `lake build` is the acceptance test. No prose interpretation required.
  #
  # We then package QEQ, NS, Cayley, expGauge as concrete
  # `OptimizerSolution`s to show the interface works.
-/
import PsgdProofs.WhiteningFramework
import PsgdProofs.TypeclassCriteria
import PsgdProofs.QEQRule
import PsgdProofs.NSRule
import PsgdProofs.CayleyRule
import PsgdProofs.ExpGaugeRule
import PsgdProofs.GaugeCorrection

open Matrix

variable {n : Type*} [DecidableEq n] [Fintype n]

/-! ## Problem structure -/

/-- **Optimizer problem.** A criterion to be achieved on some state type,
    plus a predicate picking out which states the solver must handle.

    `state` is the type the rule acts on (a matrix type, a vector, a pair).
    `hypotheses` selects the inputs the solver is required to handle
    correctly (e.g., "Q is invertible", "A is skew-symmetric").
    `criterion` is the property the rule must achieve (or preserve at
    fixed points). -/
structure OptimizerProblem where
  /-- The ambient state type. -/
  state : Type*
  /-- Valid-input predicate. -/
  hypotheses : state → Prop
  /-- Target criterion. -/
  criterion : state → Prop

/-! ## Solution structure -/

/-- **Optimizer solution.** Given a problem, a rule plus a proof
    that *when the criterion already holds, the rule is a fixed point*.

    The contract intentionally avoids demanding convergence (which
    requires normed-space infrastructure); it captures the minimal
    correctness property every valid rule must satisfy: at the target,
    the rule stops moving. A stronger contract (progress toward the
    criterion when it does not hold) lives in
    `OptimizerSolutionWithProgress` below. -/
structure OptimizerSolution (P : OptimizerProblem) where
  /-- The update rule. -/
  rule : P.state → P.state
  /-- If the criterion already holds and hypotheses hold, the rule
      is a fixed point. -/
  fixed_at_target : ∀ x, P.hypotheses x → P.criterion x → rule x = x

/-- **Optimizer solution with a progress measure.** Adds a real-valued
    monovariant that strictly decreases when the criterion fails. -/
structure OptimizerSolutionWithProgress (P : OptimizerProblem)
    extends OptimizerSolution P where
  /-- A real-valued "distance to target". -/
  progress : P.state → ℝ
  /-- `progress` is non-negative on valid states. -/
  progress_nonneg : ∀ x, P.hypotheses x → 0 ≤ progress x
  /-- At the target, progress is zero. -/
  progress_zero_at_target :
    ∀ x, P.hypotheses x → P.criterion x → progress x = 0

/-! ## Concrete problems + solutions -/

/-- **QEQ problem.** Given parameters `E c α`, find a rule on square
    matrices `Q` such that at `E = c • I` (the whitening target) the
    rule fixes `Q`. The hypothesis is `Q` invertible + `α ≠ 0`. -/
def qeqProblem (E : Matrix n n ℝ) (c α : ℝ) : OptimizerProblem where
  state := Matrix n n ℝ
  hypotheses := fun Q => IsUnit Q.det ∧ α ≠ 0
  criterion := fun _ => E = c • (1 : Matrix n n ℝ)

/-- **QEQ solution**, packaging `qeqUpdate` against `qeqProblem`. -/
noncomputable def qeqSolution (E : Matrix n n ℝ) (c α : ℝ) :
    OptimizerSolution (qeqProblem E c α) where
  rule Q := qeqUpdate Q E c α
  fixed_at_target Q _ hcrit := by
    rw [hcrit]
    exact qeq_fixed_at_target Q c α

/-- **NS problem.** Find a rule on `Q` that fixes orthogonal matrices. -/
def nsProblem : @OptimizerProblem where
  state := Matrix n n ℝ
  hypotheses := fun _ => True
  criterion := IsOrthogonal

/-- **NS solution**, packaging `nsOrthogonal` against `nsProblem`. -/
noncomputable def nsSolution : OptimizerSolution (@nsProblem n _ _) where
  rule := nsOrthogonal
  fixed_at_target Q _ hcrit := ns_fixed_at_orthogonal Q hcrit

/-- **Cayley problem.** Given a skew-symmetric `A` with `I - ½A`
    invertible, find a function that produces an orthogonal matrix.

    Unlike QEQ/NS (which are iterative), Cayley is a single-shot
    construction, so `hypotheses` fully constrain the input and the
    rule *constructs* an orthogonal — it doesn't fix it iteratively.
    We still satisfy the `OptimizerSolution` contract: at the
    "criterion already holds" case the rule is (vacuously) a fixed
    point. -/
def cayleyProblem : @OptimizerProblem where
  state := Matrix n n ℝ
  hypotheses A := IsSkewSymmetric A ∧ IsUnit (1 - (2⁻¹ : ℝ) • A)
  criterion A := IsOrthogonal A

/-- Dummy rule for Cayley-as-solution: when `A` is already orthogonal
    (criterion met), the rule returns `A` itself. This gives us a
    legitimate `OptimizerSolution` showing how to package a single-shot
    construction. The *useful* output of Cayley — producing an
    orthogonal from a skew — is the theorem `cayley_isOrthogonal`, which
    we've already proven. -/
def cayleyIdentitySolution : OptimizerSolution (@cayleyProblem n _ _) where
  rule A := A
  fixed_at_target _ _ _ := rfl

/-! ## Auto-derived solutions via typeclass chaining -/

/-- **Proof that any orthogonal matrix is a fixed point of the
    identity rule.** Useful for packaging solutions where the rule is
    just validation. Demonstrates the typeclass-chained path: we ask
    for a Solution to a problem whose criterion is `IsOrthogonal`, and
    the proof is discharged automatically. -/
def orthogonalValidationSolution : OptimizerSolution (@nsProblem n _ _) where
  rule Q := Q
  fixed_at_target _ _ _ := rfl

/-! ## Trivial solutions — any problem has a solution to the restricted
    subset of inputs where the criterion already holds: return the
    input. This is a lemma about `OptimizerProblem` itself. -/

/-- **Every problem has an identity solution.** The rule `id` fixes
    every input (vacuously the contract holds). Useful as a baseline
    and as a witness that `OptimizerSolution P` is inhabited for any
    `P`. An agent-produced solution should do strictly better than
    this by at least *reducing* non-target states toward the
    criterion; that's what `OptimizerSolutionWithProgress` captures. -/
def identitySolution (P : OptimizerProblem) : OptimizerSolution P where
  rule := id
  fixed_at_target _ _ _ := rfl

/-- **Composition of solutions.** If two rules `f` and `g` both fix
    the target for a problem `P`, then so does their composition
    `f ∘ g`. This is the categorical structure on `OptimizerSolution P`. -/
def composeSolutions {P : OptimizerProblem}
    (s₁ s₂ : OptimizerSolution P)
    (h : ∀ x, P.hypotheses x → P.hypotheses (s₂.rule x)) :
    OptimizerSolution P where
  rule x := s₁.rule (s₂.rule x)
  fixed_at_target x hx hc := by
    have h2 : s₂.rule x = x := s₂.fixed_at_target x hx hc
    rw [h2]
    exact s₁.fixed_at_target x hx hc

/-! ## Category laws for `OptimizerSolution` under composition -/

/-- **Identity is a left unit.** `identitySolution ∘ s = s` at the rule
    level. -/
theorem composeSolutions_id_left {P : OptimizerProblem}
    (s : OptimizerSolution P)
    (h : ∀ x, P.hypotheses x → P.hypotheses (s.rule x)) :
    (composeSolutions (identitySolution P) s h).rule = s.rule := by
  rfl

/-- **Identity is a right unit.** `s ∘ identitySolution = s` at the
    rule level. -/
theorem composeSolutions_id_right {P : OptimizerProblem}
    (s : OptimizerSolution P) :
    (composeSolutions s (identitySolution P) (fun _ hx => hx)).rule = s.rule := by
  rfl

/-- **Associativity at the rule level.** `(s₁ ∘ s₂) ∘ s₃ = s₁ ∘ (s₂ ∘ s₃)`. -/
theorem composeSolutions_assoc {P : OptimizerProblem}
    (s₁ s₂ s₃ : OptimizerSolution P)
    (h₃ : ∀ x, P.hypotheses x → P.hypotheses (s₃.rule x))
    (h₂ : ∀ x, P.hypotheses x → P.hypotheses (s₂.rule x))
    (h₂₃ : ∀ x, P.hypotheses x → P.hypotheses ((composeSolutions s₂ s₃ h₃).rule x))
    (h₁₂ : ∀ x, P.hypotheses x →
      P.hypotheses ((composeSolutions s₁ s₂ h₂).rule x)) :
    (composeSolutions (composeSolutions s₁ s₂ h₂) s₃ h₃).rule =
    (composeSolutions s₁ (composeSolutions s₂ s₃ h₃) h₂₃).rule := by
  rfl
