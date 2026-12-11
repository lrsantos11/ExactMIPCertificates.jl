# ExactMIPCertificates.jl

Exact rational verification over $\mathbb{Q}$, singleton-peeled FLINT basis rationalization, **Neumaier–Shcherbina (2004)** safe bounding & cutting-plane certification, and **VIPR 1.0 / 1.1** oracle-guided proof synthesis and verification for Mixed-Integer Linear Programming (MILP) in Julia.

Powered natively by [`Nemo.jl`](https://github.com/Nemocas/Nemo.jl) (FLINT `fmpq`-backed `NemoRational` / `ExactRational`), [`JuMP.jl`](https://github.com/jump-dev/JuMP.jl) (`GenericModel{ExactRational}`), [`MathOptInterface.jl`](https://github.com/jump-dev/MathOptInterface.jl), and parametric `QPSData{ExactRational}` in [`QPSReader.jl`](https://github.com/JuliaSmoothOptimizers/QPSReader.jl) ([PR #67](https://github.com/JuliaSmoothOptimizers/QPSReader.jl/pull/67) & [PR #68](https://github.com/JuliaSmoothOptimizers/QPSReader.jl/pull/68)).

## Installation & Quick Start

On Julia 1.11+, `[sources]` in `Project.toml` automatically fetches the parametric `ExactMIPCert-dev` branch of `QPSReader.jl` until upstream PRs #67 and #68 are tagged:

```julia
using Pkg
Pkg.add(url = "https://github.com/lrsantos11/QPSReader.jl", rev = "ExactMIPCert-dev")
Pkg.add(url = "https://github.com/lrsantos11/ExactMIPCertificates.jl")
```

```julia
using ExactMIPCertificates

# Fetch a MIPLIB 2017 model on demand into Scratch.jl (outside Git) and load losslessly over Q
em = load_exact_model(fetch_miplib_mps("cbs-cta"))
sol = read_solution(em, fetch_miplib_sol("cbs-cta"))

# Reconstruct an exact 0//1-violation rational witness via singleton peeling + FLINT fmpq_mat
rat = rationalize_primal(em, sol.x)
@assert rat.audit.is_exact_feasible

# Synthesize and independently verify a self-contained VIPR 1.1 optimality or infeasibility proof
res = synthesize_vipr(em; x_star = rat.x_exact, propagate = true, strong_branching = true, cut_rounds = 5)
@assert res.verification.is_valid
```

## Key Features

- **Native FLINT `fmpq` Exact Rational Engine (`NemoRational` / `ExactRational`):**
  - Zero IEEE-754 `Float64` contamination during decimal `.mps` / `.mps.gz` or `.vipr` ingestion (string-to-`Nemo.ZZ`/`Nemo.QQ` decimal and fraction parsing) and lossless `JuMP.GenericModel{ExactRational}` interoperability.
  - Word-packed immediate FLINT `fmpq` arithmetic eliminates `Rational{BigInt}` heap-allocation and garbage-collection overhead, accelerating proof synthesis and standalone `VIPR` proof checking (`verify_vipr`) by up to an order of magnitude on multi-megabyte certificates.
- **Primal Auditing, Degeneracy-Repaired Basis Rationalization & Unbounded Rays:**
  - `audit_primal`: Exact rational max-norm auditing of integrality, box bounds, linear rows, and indicator constraints across MIPLIB `=obj=`, Gurobi/COPT `.sol`/`.mst`, CPLEX XML, and JSON solution files.
  - `rationalize_primal`: Projects floating-point incumbents onto exact zero-violation (`0 // 1`) rational points $x^\star \in \mathbb{Z}^{|\mathcal{I}|} \times \mathbb{Q}^{|\mathcal{C}|}$ via Tarjan two-queue row/column singleton peeling, FLINT `Nemo.solve` / `Nemo.can_solve_with_solution` rectangular core factorization, iterative warm-started degeneracy-repair pivots, and an exact rational Bland's-rule Phase-I/II simplex fallback.
  - `verify_unbounded_ray`: Certifies mixed-integer improving rays $(x^\star, d^\star)$ for discrete steps $\alpha \in \mathbb{Z}_+$.
- **Oracle-Guided `VIPR 1.0 / 1.1` Proof Synthesis (`synthesize_vipr`) & Standalone Checker (`verify_vipr`):**
  - Extends Stefan Szeider's (*CP 2026*, `VORC`) black-box proof architecture across arbitrary `MathOptInterface` LP/MIP oracles (`HiGHS`, `Gurobi`, `COPT`, GPU `cuOpt`, etc.):
    - **Construction A:** Two-line (`1 lin + 1 rnd`) GCD-strengthened fractional-shift Chvátal–Gomory root cutting planes on pure-integer subsystems.
    - **Construction B:** Five-line (`2 asm + 2 lin + 1 uns`) rank-1 Gomory Mixed-Integer (GMI) split-disjunction root cuts for general MILPs ($\mathcal{C} \neq \emptyset$).
    - **Active-Cut DAG Proof Compression:** Virtual multi-round separation emitting only the backward dependency closure of cuts active at the post-cut root LP optimum.
    - **Linear-Time $\mathcal{O}(\operatorname{nnz}(A))$ Certified Root Propagation**, zero-objective `{ lin 0 }` pruning, unpropagated 1-node screening with cold-basis oracle reset, scale-aware reliability branching, and exact FLINT basis dual / Farkas fallbacks for ill-conditioned big-$M$ subproblems.
- **Complete Neumaier & Shcherbina (*Math. Program.*, 99:283–296, 2004) Safety Suite:**
  - `neumaier_shcherbina_mip`, `safe_objective_bound`, `compute_safe_lp_bound` (exact $\mathbb{Q}$ and outward-rounded `IntervalArithmetic`, plus pure-Julia `Tulip.Optimizer{BigFloat}` support), `safe_infeasibility_certificate`, `certify_lp_infeasibility`, `mir_rounding_lemma`, `safe_mir_pair_cut`, and `safe_generalized_gomory_cut`.
- **On-Demand MIPLIB 2017 Fetcher:** `Scratch.jl`-backed `fetch_miplib_mps` and `fetch_miplib_sol` with gzip header validation.

## Oracle provenance, strict mode and ε-optimality

```julia
# Strict mode: every floating-point hint behind the certificate comes from `lp_optimizer`
res = synthesize_vipr(em; lp_optimizer = my_lp, fallback_optimizer = nothing, root_margin_probe = true)
oracle_pure(res.stats)            # true iff no fallback solver was consulted
res.stats.bound_src_exact_face    # bound steps recovered exactly (FLINT) on the oracle's active face
res.stats.root_margin             # unit-margin diagnostic of the root duals

# Basis-free first-order oracles (e.g. crossover-free PDLP): ignore oracle duals entirely and
# recover multipliers exactly from the primal active face
res = synthesize_vipr(em; lp_optimizer = pdlp, fallback_optimizer = nothing, primal_only = true)

# ε-optimality: certify RTP range [t, z̃] for a witness that is only ε-optimal
res = synthesize_vipr(em; x_star = x̃, dual_target = t)   # res.status == :range_certified

# A witness beaten by an exact-feasible point found during the search raises
# SuboptimalWitnessError(obj_claimed, obj_better, x_better)
```

`verify_vipr` performs explicit structural checks (variable and constraint indices in range,
references only to strictly earlier constraints, no duplicate coefficients, valid senses, finite
data) before any arithmetic. Certificates should additionally be validated with the official
`viprchk` (see `scripts/06_viprchk.jl` in ExactMIPCertificatesExperiments).
