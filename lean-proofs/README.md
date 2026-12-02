# PsgdProofs — Lean 4 formalization for the PSGD blog series

A Lean 4 + Mathlib project that formalizes selected algebraic and convergence
claims from the PSGD optimizer blog series.

```
$ lake build
...
Build completed successfully.
```

**Status.** `lake build` is the acceptance test.  At this revision the
comment-stripped audit below reports **415 named theorem declarations** and no
lemma declarations.  A successful build checks the written statements; it does not
discharge their hypotheses or certify a stronger prose summary.

```bash
python ../src/implementations/validate_publication.py --lean-only
```

- **15 criteria** (`Prop`s): 12 in `WhiteningFramework.lean`, `IsSNRGain` and
  `IsContractingGain` in `SNRGainRule.lean`, and `IsSecondMomentDecomp` in
  `MomentFramework.lean`.
- **8 typeclass criteria** (`IsOrthogonalT`, `IsSymmetricMatrixT`,
  `IsSkewSymmetricT`, `IsDiagonalPositiveT`, `PreservesGramFactorizationT`,
  `IsWhiteningT`, `IsEmpiricallyWhiteningT`, `IsInverseSquareRootT`)
  in `TypeclassCriteria.lean` with **25 instance declarations**. Lean's
  instance resolution chains facts automatically (see `TypeclassDemo.lean`
  for examples).
- **3 agent-facing structures** (`OptimizerProblem`, `OptimizerSolution`,
  `OptimizerSolutionWithProgress`) in `AgentAPI.lean`, packaging QEQ,
  NS, and Cayley as concrete `OptimizerSolution`s.
- **A compact generalized-PSGD algebra module** proving only the squared
  tracking/EMA and homogeneous translation-action identities used by the
  momentum discussion.

## Framework shape

The criterion-structured core aims for the form

> **"under assumptions X, rule (or function) Y satisfies criterion Z."**

Criteria are `Prop`s defined in `PsgdProofs/WhiteningFramework.lean`.
Update rules are plain functions. The framework is designed so that
adding a new criterion and a new rule is a matter of writing one new
file that mirrors the others.

Later recurrence and rate files also contain ordinary implication theorems.
Some take the desired drift or contraction recurrence as a hypothesis; their
names are not evidence that the recurrence has been derived from a concrete
optimizer trajectory.

### Criteria (15 total: 12 in `WhiteningFramework.lean`, 2 in `SNRGainRule.lean`, 1 in `MomentFramework.lean`)

| `Prop` | Meaning |
|--------|---------|
| `IsWhitening P Σ c` | `P Σ P = c I` — `P` whitens covariance `Σ` at scale `c` |
| `IsEmpiricallyWhitening P G c` | `(PG)(PG)ᵀ = c I` — preconditioned gradient covariance is `cI` |
| `IsOrthogonal Q` | `Qᵀ Q = I` |
| `IsInverseSquareRoot P Σ` | `P² = Σ⁻¹` |
| `IsFixedPoint update x` | `update x = x` |
| `PreservesGramFactorization Ω` | `∀ Q, (Ω Q)ᵀ (Ω Q) = Qᵀ Q` |
| `IsCoordinateChange Q` | invertible `Q` intertwines preconditioned/plain SGD |
| `IsDiagonalPositive d` | `∀ i, 0 < d i` |
| `IsSymmetricMatrix A` | `Aᵀ = A` |
| `IsSkewSymmetric A` | `Aᵀ = -A` |
| `IsScalarWhiteningOptimum p σ n` | `p² = n/σ` |
| `IsSignalNoiseCovariance R H Rθ Rε C` | Riccati decomposition with cross term |
| `IsSNRGain ρ s n` | `ρ = √s / √(s+n)` — PSGD's per-direction gain law |
| `IsContractingGain ρ` | `0 < ρ ≤ 1` — safety condition |
| `IsSecondMomentDecomp M sig noise` | 4-term outer-product split of `(sig + noise)(sig + noise)ᵀ` |

### Rule files: each proves a rule ↔ criterion contract

| File | Rule | Theorem |
|------|------|---------|
| `QEQRule.lean` | `qeqUpdate Q E c α` | `qeq_fixed_iff` / `qeq_isFixedPoint_iff`: `IsFixedPoint ↔ E = cI` |
| `QEQRule.lean` | `qeqUpdate` in-loop | `qeq_fixed_implies_isEmpiricallyWhitening` |
| `NSRule.lean` | `nsOrthogonal Q` | `ns_isFixedPoint_at_orthogonal`: `IsOrthogonal Q ⇒ IsFixedPoint` |
| `NSRule.lean` | `psgdDirectUpdate α P H` | `psgdDirect_fixed_implies_inv_sqrt`: fixed ⇒ `IsInverseSquareRoot P (H²)` |
| `NSRule.lean` | `psgdDirectUpdate` at `α = 1/2` | `psgdDirectUpdate_eq_ns_at_half` |
| `CayleyRule.lean` | `cayley A` | `cayley_isOrthogonal`: skew `A` + invertible ⇒ `IsOrthogonal` |
| `ExpGaugeRule.lean` | `expGauge R a = exp(a•R)` | `expGauge_isOrthogonal`: skew `R` ⇒ `IsOrthogonal` |
| `GaugeCorrection.lean` | any orthogonal `Ω` | `isOrthogonal_imp_preservesGramFactorization` |
| `SNRGainRule.lean` | `psgdGain s n = √s/√(s+n)` | `psgdGain_isSNRGain`, `psgdGain_isContractingGain`, `isSNRGain_imp_isContractingGain` |
| `AROBaseRule.lean` | `signScaling ε x` | `signScaling_isDiagonalPositive` |
| `AROBaseRule.lean` | `adamScaling ε v` | `adamScaling_isDiagonalPositive` |
| `AROBaseRule.lean` | `rowNormScaling k ε r` | `rowNormScaling_isDiagonalPositive` |
| `MomentFramework.lean` | outer product `(Hv+ε)(Hv+ε)ᵀ` | `secondMoment_expansion` + `secondMoment_isSignalNoiseCovariance` |
| `CoordinateChangeRule.lean` | any invertible `Q` | `isUnit_imp_isCoordinateChange` |

### Criterion equivalences (`WhiteningFramework.lean`)

| Theorem | Statement |
|---------|-----------|
| `sig_mul_sq_iff_inv_sqrt` | `Σ · P² = I ↔ IsInverseSquareRoot P Σ` |
| `isWhitening_imp_isEmpiricallyWhitening` | `IsSymmetric P + IsWhitening P (GGᵀ) c ⇒ IsEmpiricallyWhitening P G c` |
| `inverse_sqrt_gram_gives_orthogonal_columns` | `IsInverseSquareRoot P (MᵀM) + IsSymmetric P ⇒ IsOrthogonal (M P)` |

The last one is the algebraic core of the matrix-sign / polar-factor
claim: whenever the preconditioner is the inverse square root of the
Gram matrix, the whitened gradient has orthonormal columns.

`StreamingSVD.lean` additionally checks the reassociation from Part 3 of Su
Jianlin's streaming-SVD series and the
streamed-output factorization
`(M V D⁻¹)Vᵀ = M(V D⁻¹Vᵀ)`.  It proves that the right-action factor is
symmetric when `D⁻¹` is symmetric and positive definite when `D⁻¹` is
positive definite and the cached frame `V` is invertible.  The numerical
validation ledger separately instantiates `D` with the positive column norms
of `M V` and checks the conventional column-major `vec`/Kronecker identity.

`CompositionalMuon.lean` proves five conditional theorems covering four
algebraic statements for an exact half-split leg: the partner-targeted Riccati
identity (including a direct inverse-square-root specialization), the
corresponding right-preconditioned action factorization, positive definiteness
of the sandwiched operator, and orthonormality of the rectangular partner-chart
columns.  It does not prove a rectangular polar LMO, matrix objective
minimality, finite-precision approximation guarantees, or convergence.

`Aurora.lean` proves the frozen two-sided action identity
`vec(D A H) = (H ⊗ D) vec(A)` for symmetric `H` and proves that the
Kronecker operator is positive definite when both factors are.  This certifies
the frozen PSGD-form claim only; leverage-objective derivatives, rectangular
polar construction, finite inner iterations, and convergence remain outside
that formal statement.

`SymmetryFamily.lean` proves that the point-mass whitening criterion
`xᵀ P x + tr P⁻¹` is invariant under orthogonal transport
`(P, x) ↦ (T P Tᵀ, T x)`, that a minimizer over a conjugation-invariant family
transports to a minimizer at the transported signal (so the fitted update is
equivariant), that the row-scaling and right-spectral stages compose to the
single Kronecker operator `B ⊗ A` (positive definite when both factors are),
and that conjugation by a permutation preserves diagonal matrices while a
rational rotation does not.  It does not formalise the spectral-operator
characterisation, the polar map, Li's online flow, uniqueness of the balanced
point, or convergence.

`TargetedCriterion.lean` proves that the targeted whitening criterion
`tr(P Σ) + tr(P⁻¹ A)` reduces to plain whitening on the transformed covariance
`S Σ S` when `A = S S` and `P = S P̃ S` for invertible `S`, that the criterion
is affine in the target, and that the two-by-two post-projection
counterexample has an indefinite quadratic form (`−4/5` at `(1, −2)`) while
the sandwich `Π M Π` is positive semidefinite.  It does not formalise the
geometric-mean minimizer, the hard limit, or any fitting flow.

`KltAmplification.lean` proves that the KLT-QUAD amplification coefficient
`a(r) = (r² + 2r + 2 + 2/r + 1/r²)/8` satisfies
`a(r) − 1 = (r − 1)²(r² + 4r + 1)/(8r²)`, hence `a(r) ≥ 1` with equality
exactly at `r = 1`, and `a(r) = a(1/r)`.  The matrix identity `E = A_Q(R)`
is checked numerically, not formalised.

`KLRootIdentities.lean` proves `log det(Qᵀ Q) = 2 log |det Q|` and that the
affine-invariant gradient of the Gaussian-KL objective is the whitening
residual, `P (PC + CP − 2P⁻¹) P = RP + PR` with `R = PCP − I`, for invertible
`P`.  Coupled equations, QEQ/QUAD4P steps, and convergence are checked
numerically against `psgd.py`, not formalised.

`SlowestDescent.lean` (reply to Su Jianlin's "Shampoo's limit is Muon?",
kexue.fm 11917) proves that the per-step slowest-descent objective `xᵀ M x`
is the point-mass whitening data term `tr(M · x xᵀ)`, that
`(Oᵀ H O)⁻¹ = Oᵀ H⁻¹ O` for orthogonal `O`, that when `O x` is an eigenvector
of `H⁻¹` the rotated step `(Oᵀ H O)⁻¹ x` is a scalar multiple of `x` (the
slowest-descent step is SGD), the two-by-two witness that a quarter turn of
`diag(2, 1)` produces the traceless increment `diag(−1, 1)` with eigenvalue
`+1` (so `Λ_T` is not invariant under per-step rotation), and that the
SVD-root sandwich `(U D Uᵀ)(U S Vᵀ)(V D Vᵀ) = U Vᵀ` when `D S D = 1`
(instantaneous Shampoo is the polar factor).  Von Neumann's inequality,
`λmax`, the convergence bound, and trajectories are checked numerically,
not formalised.

## Legacy aliases

Each legacy file (`MatrixExp`, `MatrixSign`, `NewtonSchulz`,
`CoordinateChange`, `StochasticClaims`, `AROContainment`,
`GramInvariance`) now consists of thin one-line aliases that delegate
to the criterion-structured theorems above. They exist so blog
footnotes and external citations keep resolving.

## Compositional chaining (typeclasses)

Criteria also come in typeclass form (`IsOrthogonalT`,
`IsSymmetricMatrixT`, `IsSkewSymmetricT`, `IsDiagonalPositiveT`,
`PreservesGramFactorizationT`, `IsWhiteningT`, `IsEmpiricallyWhiteningT`,
`IsInverseSquareRootT`). The composition instances mean Lean
can discharge many goals without any user-supplied proof:

```lean
-- All of these compile with `inferInstance` alone:

example (A B : Matrix n n ℝ) [IsOrthogonalT A] [IsOrthogonalT B] :
    IsOrthogonalT (A * B) := inferInstance

example (A B : Matrix n n ℝ) (c d : ℝ)
    [IsSkewSymmetricT A] [IsSkewSymmetricT B] :
    IsSkewSymmetricT (c • A - d • B) := inferInstance

example {k : ℕ} (R S : Matrix (Fin k) (Fin k) ℝ)
    [IsSkewSymmetricT R] [IsSkewSymmetricT S] (a b : ℝ) :
    IsOrthogonalT (NormedSpace.exp (a • R + b • S)) := inferInstance
```

The last example composes **six** facts: `smul` preserves skew, `add`
preserves skew, then `exp` of a skew is orthogonal — all resolved by
the compiler.

## Agent API (`AgentAPI.lean`)

For autonomous rule derivation, we expose structures:

```lean
structure OptimizerProblem where
  state : Type*
  hypotheses : state → Prop
  criterion : state → Prop

structure OptimizerSolution (P : OptimizerProblem) where
  rule : P.state → P.state
  fixed_at_target : ∀ x, P.hypotheses x → P.criterion x → rule x = x
```

An agent handed an `OptimizerProblem` produces an `OptimizerSolution`;
`lake build` is the acceptance test. `AgentAPI.lean` packages QEQ, NS,
Cayley as concrete solutions showing the interface works:

```lean
noncomputable def qeqSolution (E : Matrix n n ℝ) (c α : ℝ) :
    OptimizerSolution (qeqProblem E c α) where
  rule Q := qeqUpdate Q E c α
  fixed_at_target Q _ hcrit := by
    rw [hcrit]; exact qeq_fixed_at_target Q c α
```

## Adding a new criterion + rule

1. Add a new `Prop` in `WhiteningFramework.lean` (or in a new file):

   ```lean
   def IsYourCriterion (X : Matrix n n ℝ) (params : ...) : Prop := ...
   ```

2. Create `YourRule.lean` importing `PsgdProofs.WhiteningFramework`:

   ```lean
   noncomputable def yourRule (inputs...) : Matrix n n ℝ := ...

   theorem yourRule_satisfies_criterion
       (hypotheses...) :
       IsYourCriterion (yourRule inputs) params := by
     ...
   ```

3. Add `import PsgdProofs.YourRule` to `PsgdProofs.lean`.

4. `lake build`.

A coding agent handed an empty `IsYourCriterion` definition has a
concrete goal — produce a function plus a proof of the contract — with
`lake build` as the acceptance test. The interface is experimental and is
not used by any blog post.

## Current boundaries

* **Rectangular/singular polar LMO.** `SPDSquareRoot.lean` now proves the
  relevant SPD square-root existence/uniqueness result, and the project uses
  continuous functional calculus to construct the polar factor for invertible
  square matrices.  The general Muon LMO theorem still assumes a square
  invertible matrix; a rank-aware rectangular/singular theorem remains open.
* **Measure-theoretic Riccati decomposition.** We formalize the
  criterion-structured algebraic expansion of `(Hδθ + ε)(Hδθ + ε)ᵀ`
  (`secondMoment_isSignalNoiseCovariance`); the independence argument
  that makes the cross terms vanish under `E[·]` needs measure theory
  beyond the current scope.
* **Matrix Fréchet derivatives.** The formal step from "minimize
  `tr(P Σ) + tr(P⁻¹)`" to "first-order condition is `Σ = P⁻²`" needs a
  Fréchet derivative calculus for matrix-valued functions on the SPD
  cone. We formalize the scalar case via
  `IsScalarWhiteningOptimum`.
* **Model-specific stochastic dynamics.** The generic Robbins--Siegmund,
  outer-contraction, and two-timescale modules prove consequences of supplied
  recurrences.  Deriving those recurrences from a concrete carried matrix PSGD
  trajectory remains a separate obligation.

## Links

* Blog: the entry point is `posts/generalized-psgd.qmd`, which explains the
  framework in prose; `posts/procrustes-preconditioning.qmd` is the technical
  foundation.
* Mathlib docs: <https://leanprover-community.github.io/mathlib4_docs/>
