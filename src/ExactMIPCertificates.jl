module ExactMIPCertificates

using CodecZlib
using Downloads
using HiGHS
using IntervalArithmetic
using JSON3
using JuMP
using LinearAlgebra
using MathOptInterface
import Nemo
using QPSReader
using SHA
using Scratch
using SparseArrays

const MOI = MathOptInterface

include("nemo_rational.jl")

abstract type AbstractExactLinearBackend end
struct NemoFLINTBackend <: AbstractExactLinearBackend end

const _ACTIVE_LINEAR_BACKEND = Ref{AbstractExactLinearBackend}(NemoFLINTBackend())
active_linear_backend() = _ACTIVE_LINEAR_BACKEND[]
function _set_linear_backend!(b::AbstractExactLinearBackend)
  _ACTIVE_LINEAR_BACKEND[] = b
  return b
end

# Optional hook `fn(model::JuMP.Model, cref_map) -> Union{Nothing, Dict{Int, Float64}}` for native Farkas extraction
const _CUSTOM_FARKAS_EXTRACTOR = Ref{Union{Nothing, Function}}(nothing)
function register_farkas_extractor!(fn::Union{Nothing, Function})
  _CUSTOM_FARKAS_EXTRACTOR[] = fn
  return fn
end

function _solve_dense_exact(
  ::AbstractExactLinearBackend,
  B::Matrix{ExactRational},
  rhs::Vector{ExactRational},
)
  k = length(rhs)
  k == 0 && return ExactRational[]
  M = Nemo.zero_matrix(Nemo.QQ, k, k)
  for j = 1:k
    for i = 1:k
      v = B[i, j]
      iszero(v) && continue
      M[i, j] = v.val
    end
  end
  b_mat = Nemo.zero_matrix(Nemo.QQ, k, 1)
  for i = 1:k
    v = rhs[i]
    iszero(v) && continue
    b_mat[i, 1] = v.val
  end
  flint_sol = Nemo.solve(M, b_mat; side = :right)
  out = Vector{ExactRational}(undef, k)
  for i = 1:k
    out[i] = NemoRational(flint_sol[i, 1], Int8(0))
  end
  return out
end

"""
    solve_exact_rectangular_system(A_sub::AbstractMatrix{ExactRational}, rhs::AbstractVector{ExactRational})
      -> (Bool, Vector{ExactRational})

Solve a possibly rectangular or rank-deficient exact rational system `A_sub * x = rhs` over `ℚ`
using row-singleton peeling followed by FLINT's exact `Nemo.can_solve_with_solution` (`fmpq_mat`),
recovering exact primal vertices even when degenerate active rows or redundant equalities cause
`size(A_sub, 1) != size(A_sub, 2)`.
"""
function solve_exact_rectangular_system(
  A_sub::AbstractMatrix{ExactRational},
  rhs::AbstractVector{ExactRational},
)
  m, n = size(A_sub)
  length(rhs) == m || throw(DimensionMismatch("rhs length $(length(rhs)) != $m"))
  n == 0 && return (all(iszero, rhs), ExactRational[])
  m == 0 && return (true, zeros(ExactRational, n))

  S = A_sub isa SparseMatrixCSC ? A_sub : sparse(A_sub)
  ST = sparse(transpose(S))

  row_active = trues(m)
  col_active = trues(n)
  row_deg = zeros(Int, m)
  for j = 1:n
    for p in nzrange(S, j)
      row_deg[S.rowval[p]] += 1
    end
  end

  row_q = Int[i for i = 1:m if row_deg[i] == 1]
  x = zeros(ExactRational, n)
  rhs_work = Vector{ExactRational}(rhs)

  while !isempty(row_q)
    i = pop!(row_q)
    row_active[i] || continue
    if row_deg[i] == 0
      iszero(rhs_work[i]) || return (false, ExactRational[])
      row_active[i] = false
      continue
    end
    row_deg[i] == 1 || continue

    j_piv = 0
    piv_val = zero(ExactRational)
    for p in nzrange(ST, i)
      j = ST.rowval[p]
      if col_active[j]
        j_piv = j
        piv_val = ST.nzval[p]
        break
      end
    end
    (j_piv == 0 || iszero(piv_val)) && return (false, ExactRational[])

    xj = rhs_work[i] / piv_val
    x[j_piv] = xj
    row_active[i] = false
    col_active[j_piv] = false

    for p in nzrange(S, j_piv)
      i2 = S.rowval[p]
      if row_active[i2]
        rhs_work[i2] -= S.nzval[p] * xj
        row_deg[i2] -= 1
        row_deg[i2] == 1 && push!(row_q, i2)
      end
    end
  end

  for i = 1:m
    if row_active[i] && row_deg[i] == 0
      iszero(rhs_work[i]) || return (false, ExactRational[])
      row_active[i] = false
    end
  end

  rem_rows = findall(row_active)
  rem_cols = findall(col_active)
  isempty(rem_rows) && return (true, x)
  isempty(rem_cols) && return (all(i -> iszero(rhs_work[i]), rem_rows), x)

  mr = length(rem_rows)
  nr = length(rem_cols)
  M = Nemo.zero_matrix(Nemo.QQ, mr, nr)
  col_remap = Dict{Int, Int}(rem_cols[c] => c for c = 1:nr)
  row_remap = Dict{Int, Int}(rem_rows[r] => r for r = 1:mr)
  for (c_pos, j) in enumerate(rem_cols)
    for p in nzrange(S, j)
      r_pos = get(row_remap, S.rowval[p], 0)
      r_pos > 0 || continue
      v = S.nzval[p]
      !iszero(v) && (M[r_pos, c_pos] = v.val)
    end
  end
  b_mat = Nemo.zero_matrix(Nemo.QQ, mr, 1)
  for (r_pos, i) in enumerate(rem_rows)
    v = rhs_work[i]
    !iszero(v) && (b_mat[r_pos, 1] = v.val)
  end

  ok, sol_mat = Nemo.can_solve_with_solution(M, b_mat; side = :right)
  ok || return (false, ExactRational[])
  for (c_pos, j) in enumerate(rem_cols)
    x[j] = NemoRational(sol_mat[c_pos, 1], Int8(0))
  end
  return (true, x)
end

"""
    solve_exact_linear_system(B::AbstractMatrix{ExactRational}, rhs::AbstractVector{ExactRational})

Solve the square nonsingular rational system `B * x = rhs` over `ℚ` with zero rounding error.
Performs Tarjan/Dulmage-Mendelsohn row- and column-singleton peeling ("bump-and-spike" reduction)
in `O(nnz(B))` in native FLINT `fmpq` arithmetic before factoring only the irreducible dense core
via `Nemo.solve`.
"""
function solve_exact_linear_system(
  B::AbstractMatrix{ExactRational},
  rhs::AbstractVector{ExactRational};
  max_core_dim::Union{Nothing, Int} = nothing,
)
  k = size(B, 1)
  size(B, 2) == k || throw(DimensionMismatch("Basis matrix B must be square, got $(size(B))"))
  length(rhs) == k || throw(DimensionMismatch("rhs length $(length(rhs)) != $k"))
  k == 0 && return ExactRational[]

  S = B isa SparseMatrixCSC ? B : sparse(B)
  ST = sparse(transpose(S))

  row_active = trues(k)
  col_active = trues(k)
  row_deg = zeros(Int, k)
  col_deg = zeros(Int, k)

  for j = 1:k
    col_deg[j] = length(nzrange(S, j))
    for p in nzrange(S, j)
      row_deg[S.rowval[p]] += 1
    end
  end

  row_q = Int[i for i = 1:k if row_deg[i] == 1]
  col_q = Int[j for j = 1:k if col_deg[j] == 1]

  x = zeros(ExactRational, k)
  rhs_work = Vector{ExactRational}(rhs)
  post_stack = Tuple{Int, Int}[]

  while !isempty(row_q) || !isempty(col_q)
    while !isempty(row_q)
      i = pop!(row_q)
      row_active[i] || continue
      row_deg[i] == 0 && throw(SingularException(i))
      row_deg[i] == 1 || continue

      j_piv = 0
      piv_val = zero(ExactRational)
      for p in nzrange(ST, i)
        j = ST.rowval[p]
        if col_active[j]
          j_piv = j
          piv_val = ST.nzval[p]
          break
        end
      end
      (j_piv == 0 || iszero(piv_val)) && throw(SingularException(i))

      xj = rhs_work[i] / piv_val
      x[j_piv] = xj
      row_active[i] = false
      col_active[j_piv] = false

      for p in nzrange(S, j_piv)
        i2 = S.rowval[p]
        if row_active[i2]
          rhs_work[i2] -= S.nzval[p] * xj
          row_deg[i2] -= 1
          row_deg[i2] == 1 && push!(row_q, i2)
        end
      end
    end

    while !isempty(col_q)
      j = pop!(col_q)
      col_active[j] || continue
      col_deg[j] == 0 && throw(SingularException(j))
      col_deg[j] == 1 || continue

      i_piv = 0
      for p in nzrange(S, j)
        i = S.rowval[p]
        if row_active[i]
          i_piv = i
          break
        end
      end
      i_piv == 0 && throw(SingularException(j))

      push!(post_stack, (i_piv, j))
      row_active[i_piv] = false
      col_active[j] = false

      for p in nzrange(ST, i_piv)
        j2 = ST.rowval[p]
        if col_active[j2]
          col_deg[j2] -= 1
          col_deg[j2] == 1 && push!(col_q, j2)
        end
      end
      !isempty(row_q) && break
    end
  end

  rem_rows = findall(row_active)
  rem_cols = findall(col_active)
  length(rem_rows) == length(rem_cols) || throw(SingularException(1))

  if !isempty(rem_rows)
    B_core = Matrix{ExactRational}(S[rem_rows, rem_cols])
    rhs_core = rhs_work[rem_rows]
    x_core = _solve_dense_exact(active_linear_backend(), B_core, rhs_core)
    for (idx, j) in enumerate(rem_cols)
      x[j] = x_core[idx]
    end
  end

  for idx = length(post_stack):-1:1
    (i, j_piv) = post_stack[idx]
    acc = ExactRational(rhs[i])
    piv_val = zero(ExactRational)
    for p in nzrange(ST, i)
      j2 = ST.rowval[p]
      if j2 == j_piv
        piv_val = ST.nzval[p]
      else
        acc -= ST.nzval[p] * x[j2]
      end
    end
    iszero(piv_val) && throw(SingularException(j_piv))
    x[j_piv] = acc / piv_val
  end

  return x
end

include("model.jl")
include("cache.jl")
include("solutions.jl")
include("primal.jl")
include("neumaier_shcherbina.jl")
include("vipr.jl")
include("vorc.jl")

export NemoRational,
  ExactRational,
  POS_INF,
  NEG_INF,
  IndicatorRow,
  ExactModel,
  load_exact_model,
  to_jump_exact,
  neumaier_shcherbina_mip,
  miplib_cache_dir,
  fetch_miplib_mps,
  fetch_miplib_sol,
  ParsedSolution,
  read_solution,
  write_exact_solution,
  PrimalAuditReport,
  RationalizeReport,
  UnboundedRayReport,
  audit_primal,
  rationalize_primal,
  verify_unbounded_ray,
  solve_exact_linear_system,
  solve_exact_rectangular_system,
  SafeBoundReport,
  InfeasibilityCertReport,
  MIRCut,
  GeneralizedGomoryCut,
  safe_objective_bound,
  propagate_exact_bounds,
  compute_safe_lp_bound,
  safe_infeasibility_certificate,
  certify_lp_infeasibility,
  mir_rounding_lemma,
  safe_aggregate_row,
  safe_mir_pair_cut,
  safe_generalized_gomory_cut,
  certify_optimality,
  VIPRBuilder,
  VIPRVerifyReport,
  add_lincomb!,
  add_cg_round!,
  add_assumption!,
  add_unsplit!,
  set_vipr_bound_target!,
  set_vipr_infeasible_target!,
  add_vipr_solution!,
  write_vipr,
  verify_vipr,
  VORC_CASCADE_DENOMS,
  VORCStats,
  VORCResult,
  oracle_pure,
  SuboptimalWitnessError,
  continued_fraction_rational,
  vorc_derive_bound,
  vorc_derive_farkas,
  vorc_propagate_bounds!,
  vorc_generate_root_cuts!,
  synthesize_vipr

end # module ExactMIPCertificates
