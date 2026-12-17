# Implementation of Stefan Szeider (CP 2026), "VIPR Certificate Construction from Black-Box ILP Solvers"
# (VORC: VIPR Oracle Construction — cascaded continued-fraction rationalization, LHS repair,
# certified root bound propagation, CP node pruning, reliability/strong branching, DFS + backjumping,
# and Best-First B&B proof synthesis over any JuMP LP/MIP black-box oracle such as HiGHS).

"""
    VORC_CASCADE_DENOMS

The 13 denominator bounds `10^6, 10^7, ..., 10^18` used by Szeider (CP 2026, Section 4.3) for
cascaded continued-fraction rationalization of floating-point LP dual multipliers.
"""
const VORC_CASCADE_DENOMS = Int64[
  1_000_000,
  10_000_000,
  100_000_000,
  1_000_000_000,
  10_000_000_000,
  100_000_000_000,
  1_000_000_000_000,
  10_000_000_000_000,
  100_000_000_000_000,
  1_000_000_000_000_000,
  10_000_000_000_000_000,
  100_000_000_000_000_000,
  1_000_000_000_000_000_000,
]

const _VORC_INT_TOL = 1e-6
const _VORC_TIGHT_INT_TOL = 1e-12
const _VORC_RELIABILITY_THRESH = 2
const _VORC_MAX_STRONG_CANDS = 2
const _VORC_STRONG_START_NODES = 100
const _VORC_RELIABILITY_MU = 0.2

"""
    continued_fraction_rational(x::Real, max_denom::Integer) -> ExactRational

Approximate finite floating-point scalar `x` by a reduced rational `p // q` with `1 <= q <= max_denom`
using the classical bounded-denominator continued-fraction recurrence in `Int128` arithmetic
(Szeider 2026, Section 4.1; Gleixner & Steffy 2020).
"""
function continued_fraction_rational(x_in::Real, max_denom_in::Integer)
  x = Float64(x_in)
  isfinite(x) || throw(ArgumentError("continued_fraction_rational: input must be finite, got $x"))
  max_denom_in >= 1 || throw(ArgumentError("max_denom must be >= 1, got $max_denom_in"))
  iszero(x) && return zero(ExactRational)

  sgn = x < 0.0 ? Int128(-1) : Int128(1)
  ax = abs(x)
  # Fall back to exact decimal parsing if magnitude exceeds Int64 range
  ax > 4.0e18 && return _to_exact_rational(x)

  max_d = Int128(max_denom_in)
  p0, q0 = Int128(0), Int128(1)
  p1, q1 = Int128(1), Int128(0)
  val = ax

  while true
    a = floor(Int128, val)
    mp, ov_p1 = Base.Checked.mul_with_overflow(a, p1)
    ov_p1 && break
    p2, ov_p2 = Base.Checked.add_with_overflow(mp, p0)
    ov_p2 && break

    mq, ov_q1 = Base.Checked.mul_with_overflow(a, q1)
    ov_q1 && break
    q2, ov_q2 = Base.Checked.add_with_overflow(mq, q0)
    ov_q2 && break

    q2 > max_d && break

    p0, q0 = p1, q1
    p1, q1 = p2, q2

    frac = val - Float64(a)
    frac < 1e-15 && break
    val = 1.0 / frac
    val > 1e15 && break
  end

  q1 == 0 && return zero(ExactRational)
  return NemoRational(sgn * p1, q1)
end

@inline function _vorc_suitability_sign(lam::ExactRational, sense::Char)
  iszero(lam) && return 0
  sense == 'E' && return 0
  if sense == 'G'
    return lam > 0 ? 1 : -1
  else # 'L'
    return lam > 0 ? -1 : 1
  end
end

"""
    VORCStats

Execution and certificate compactness statistics collected during Szeider `VORC` proof synthesis.
"""
Base.@kwdef mutable struct VORCStats
  num_bnb_nodes::Int = 0
  max_depth::Int = 0       # deepest B&B node visited (recursive DFS: also its recursion depth)
  num_lp_solves::Int = 0
  num_lin_steps::Int = 0
  num_rnd_steps::Int = 0
  num_asm_steps::Int = 0
  num_uns_steps::Int = 0
  num_propagated_bounds::Int = 0
  num_cg_cuts::Int = 0
  num_gmi_cuts::Int = 0
  num_cp_domain_pruned::Int = 0
  num_cp_bound_pruned::Int = 0
  num_backjumps::Int = 0
  quick_count::Int = 0
  cascade_count::Int = 0
  max_cascade_denom::Int64 = Int64(0)

  # --- Oracle provenance -------------------------------------------------------------------
  # Which solver supplied the floating-point information behind each certified step. A run is
  # "oracle-pure" iff all `*_fallback*` counters are zero (see `oracle_pure(::VORCStats)`).
  num_fallback_lp_solves::Int = 0       # node LPs re-solved by `fallback_optimizer`
  num_aux_farkas_solves::Int = 0        # auxiliary Farkas LPs solved by the primary oracle
  num_fallback_farkas_solves::Int = 0   # auxiliary Farkas LPs solved by `fallback_optimizer`
  num_oracle_inexact::Int = 0           # oracle returned ALMOST_OPTIMAL / limits / numerical status
  bound_src_oracle::Int = 0             # bound steps rationalized from primary-oracle duals
  bound_src_exact_face::Int = 0         # bound steps from exact FLINT dual solve on the oracle's active face
  bound_src_fallback::Int = 0           # bound steps from fallback-oracle duals or primals
  farkas_src_oracle::Int = 0            # Farkas steps from a ray returned by the primary oracle
  farkas_src_aux_oracle::Int = 0        # Farkas steps from the auxiliary Farkas LP on the primary oracle
  farkas_src_fallback::Int = 0          # Farkas steps from fallback-oracle rays
  farkas_src_exact::Int = 0             # Farkas steps from an exact FLINT solve on the ray support

  # --- Root dual-margin telemetry (unit-margin criterion; only when `root_margin_probe = true`) ---
  root_probe_done::Bool = false
  root_lp_status::Symbol = :none
  root_lp_src::Symbol = :none
  root_lp_obj::Float64 = NaN
  root_dual_resid_inf::Float64 = NaN    # ‖c − Σᵢ λ̃ᵢ aᵢ‖∞ of the raw floating-point root duals
  root_best_lin_bound::Float64 = NaN    # best repaired (unrounded) root bound over the 13 cascade levels
  root_best_level::Int = 0
  root_rnd_applicable::Bool = false
  root_margin::Float64 = NaN            # > 0 (rnd) / >= 0 (no rnd) iff the root duals alone certify z*
  root_probe_time_s::Float64 = 0.0      # time spent in the probe (subtract from synthesis time)
  root_probe_enabled::Bool = false
  # Why `root_margin` is NaN, if it is: :not_requested, :no_root_lp (closed by bound propagation, or
  # stopped before the first root LP), :lp_infeasible, :no_witness_bound, :empty_objective,
  # :no_cascade_level (no level of the cascade gave a valid bound), or :ok when the margin was computed.
  root_probe_skip::Symbol = :not_requested
end

"""
    oracle_pure(stats::VORCStats) -> Bool

`true` iff no floating-point information used during synthesis came from the fallback optimizer,
i.e. every certified step is derived from the primary LP oracle (or from exact rational algebra
applied to the primary oracle's output).
"""
oracle_pure(s::VORCStats) =
  s.num_fallback_lp_solves == 0 &&
  s.num_fallback_farkas_solves == 0 &&
  s.bound_src_fallback == 0 &&
  s.farkas_src_fallback == 0

"""
    SuboptimalWitnessError(obj_claimed, obj_better, x_better)

Thrown by `synthesize_vipr` when the proof search encounters an exact-feasible point whose
objective strictly improves the claimed optimum `obj_claimed` (both values include `c0`). The
claimed optimality status is therefore provably false: `x_better` satisfies every constraint with
zero rational violation and can be audited independently with `audit_primal`.
"""
struct SuboptimalWitnessError <: Exception
  obj_claimed::ExactRational
  obj_better::ExactRational
  x_better::Vector{ExactRational}
end

Base.showerror(io::IO, e::SuboptimalWitnessError) = print(
  io,
  "SuboptimalWitnessError: exact-feasible point with objective $(e.obj_better) strictly improves ",
  "the claimed optimum $(e.obj_claimed)",
)

const _VORC_TIME_LIMIT_MSG = "VORC time limit reached"

@inline function _vorc_check_deadline(deadline_ns::UInt64, stats, depth::Int = 0)
  if deadline_ns > UInt64(0) && time_ns() > deadline_ns
    nodes = stats === nothing ? 0 : stats.num_bnb_nodes
    error("$(_VORC_TIME_LIMIT_MSG) after $nodes nodes at depth $depth")
  end
  return nothing
end

# Cap the solver time limit of `m` by the remaining synthesis budget (never raising an existing cap).
function _cap_time_limit!(m::Model, deadline_ns::UInt64)
  deadline_ns > UInt64(0) || return nothing
  now_ns = time_ns()
  rem_s = now_ns >= deadline_ns ? 1.0 : max(1.0, Float64(deadline_ns - now_ns) / 1e9)
  try
    prev = time_limit_sec(m)
    if prev === nothing || !isfinite(prev) || prev <= 0.0 || rem_s < prev
      set_time_limit_sec(m, rem_s)
    end
  catch
  end
  return nothing
end

"""
    VORCResult

Complete result of `synthesize_vipr`, containing the populated `VIPRBuilder`, certified status
(`:optimal_certified` or `:infeasible_certified`), exact objective value (including `c0`),
exact rational primal witness (for optimal instances), synthesis statistics, and optional
`VIPRVerifyReport` from independent `verify_vipr` checking.
"""
struct VORCResult
  status::Symbol
  builder::VIPRBuilder
  obj_exact::ExactRational
  x_exact::Union{Nothing, Vector{ExactRational}}
  final_der_index::Int
  stats::VORCStats
  verification::Union{Nothing, VIPRVerifyReport}
end

function Base.show(io::IO, r::VORCResult)
  nd = length(r.builder.derivations)
  v_ok =
    r.verification === nothing ? "unverified" : (r.verification.is_valid ? "VERIFIED" : "INVALID")
  print(
    io,
    "VORCResult($(r.status), obj=$(Float64(r.obj_exact)), nodes=$(r.stats.num_bnb_nodes), ",
    "ders=$nd [lin=$(r.stats.num_lin_steps), rnd=$(r.stats.num_rnd_steps), ",
    "asm=$(r.stats.num_asm_steps), uns=$(r.stats.num_uns_steps), ",
    "cg=$(r.stats.num_cg_cuts), gmi=$(r.stats.num_gmi_cuts)], $v_ok)",
  )
end

@inline function _get_vorc_con(
  vb::VIPRBuilder,
  idx0::Int,
  virt_cons::Union{Nothing, Dict{Int, _VIPRCon}} = nothing,
)
  (virt_cons !== nothing && haskey(virt_cons, idx0)) && return virt_cons[idx0]
  return _get_vipr_con(vb, idx0)
end

# Core Section 4 unified {lin} derivation: exact linear combination + free-var elimination + LHS repair + suitability
function _vorc_derive_lin_core(
  vb::VIPRBuilder,
  rat_mults_in::Dict{Int, ExactRational},
  target_lhs::Dict{Int, ExactRational},
  target_sense::Char,
  bound_map::Vector{Tuple{Int, Int}}; # 1-based var j => (lb_idx0, ub_idx0), -1 if absent
  virt_cons::Union{Nothing, Dict{Int, _VIPRCon}} = nothing,
)
  rat_mults = Dict{Int, ExactRational}(k => v for (k, v) in rat_mults_in if !iszero(v))
  isempty(rat_mults) && return nothing

  # Step 1: Compute exact LHS and RHS
  lhs = Dict{Int, ExactRational}()
  rhs = zero(ExactRational)
  for (idx0, lam) in rat_mults
    con = _get_vorc_con(vb, idx0, virt_cons)
    for (j, aij) in con.coeffs
      nv = get(lhs, j, zero(ExactRational)) + lam * aij
      iszero(nv) ? delete!(lhs, j) : (lhs[j] = nv)
    end
    rhs += lam * con.rhs
  end

  # Step 2: Free / missing-bound constraint elimination (up to 50 rounds)
  for _round = 1:50
    elim_vars = Tuple{Int, ExactRational}[]
    all_vars = union(keys(lhs), keys(target_lhs))
    for j in all_vars
      deficit = get(target_lhs, j, zero(ExactRational)) - get(lhs, j, zero(ExactRational))
      iszero(deficit) && continue
      (lb_i, ub_i) = bound_map[j]
      has_bnd = if target_sense == 'G'
        deficit > 0 ? (lb_i >= 0) : (ub_i >= 0)
      else
        deficit < 0 ? (lb_i >= 0) : (ub_i >= 0)
      end
      !has_bnd && push!(elim_vars, (j, deficit))
    end
    isempty(elim_vars) && break

    for (j, _) in elim_vars
      # Recompute current deficit since previous adjustments in this round may have altered lhs[j]
      deficit = get(target_lhs, j, zero(ExactRational)) - get(lhs, j, zero(ExactRational))
      iszero(deficit) && continue
      best_idx = -1
      best_coeff = zero(ExactRational)
      best_weight = NEG_INF
      for (idx0, lam) in rat_mults
        iszero(lam) && continue
        con = _get_vorc_con(vb, idx0, virt_cons)
        aij = get(con.coeffs, j, zero(ExactRational))
        if !iszero(aij)
          w = abs(lam * aij)
          if w > best_weight
            best_weight = w
            best_idx = idx0
            best_coeff = aij
          end
        end
      end
      best_idx < 0 && return nothing
      adj = deficit / best_coeff
      con = _get_vorc_con(vb, best_idx, virt_cons)
      for (v, cv) in con.coeffs
        nv = get(lhs, v, zero(ExactRational)) + adj * cv
        iszero(nv) ? delete!(lhs, v) : (lhs[v] = nv)
      end
      rhs += adj * con.rhs
      new_m = get(rat_mults, best_idx, zero(ExactRational)) + adj
      iszero(new_m) ? delete!(rat_mults, best_idx) : (rat_mults[best_idx] = new_m)
    end
  end

  # Step 3: LHS Repair via node-effective variable bounds (Section 4.2)
  repairs = Tuple{Int, ExactRational}[]
  for (j, t_coeff) in target_lhs
    d = t_coeff - get(lhs, j, zero(ExactRational))
    !iszero(d) && push!(repairs, (j, d))
  end
  for (j, l_coeff) in lhs
    if !haskey(target_lhs, j) && !iszero(l_coeff)
      push!(repairs, (j, -l_coeff))
    end
  end

  for (j, deficit) in repairs
    (lb_i, ub_i) = bound_map[j]
    con_idx = if target_sense == 'G'
      deficit > 0 ? lb_i : ub_i
    else
      deficit < 0 ? lb_i : ub_i
    end
    con_idx < 0 && return nothing
    new_m = get(rat_mults, con_idx, zero(ExactRational)) + deficit
    iszero(new_m) ? delete!(rat_mults, con_idx) : (rat_mults[con_idx] = new_m)
    nv = get(lhs, j, zero(ExactRational)) + deficit
    iszero(nv) ? delete!(lhs, j) : (lhs[j] = nv)
    rhs += deficit * _get_vorc_con(vb, con_idx, virt_cons).rhs
  end

  # Step 4: Exact LHS verification
  lhs == target_lhs || return nothing
  isempty(rat_mults) && return nothing

  # Step 5: Suitability verification (Section 4.4)
  for (idx0, lam) in rat_mults
    con = _get_vorc_con(vb, idx0, virt_cons)
    s = _vorc_suitability_sign(lam, con.sense)
    (target_sense == 'G' && s < 0) && return nothing
    (target_sense == 'L' && s > 0) && return nothing
  end

  terms =
    Tuple{Int, ExactRational}[(idx0, rat_mults[idx0]) for idx0 in sort!(collect(keys(rat_mults)))]
  return (lhs, rhs, terms)
end

function _vorc_cascade_rationalize(
  attempt_fn::Function,
  float_mults::Dict{Int, Float64};
  denoms::AbstractVector{Int64} = VORC_CASCADE_DENOMS,
)
  for (level, max_d) in enumerate(denoms)
    rat_mults = Dict{Int, ExactRational}()
    for (idx0, val) in float_mults
      isfinite(val) || continue
      r = continued_fraction_rational(val, max_d)
      !iszero(r) && (rat_mults[idx0] = r)
    end
    isempty(rat_mults) && continue
    res = attempt_fn(rat_mults)
    res !== nothing && return (res, level, max_d)
  end
  return nothing
end

function _vorc_default_bound_map(vb::VIPRBuilder)
  n = length(vb.em.c)
  bm = Vector{Tuple{Int, Int}}(undef, n)
  for j = 1:n
    bm[j] = (get(vb.var_lb_to_vipr, j, -1), get(vb.var_ub_to_vipr, j, -1))
  end
  return bm
end

# True iff every objective term is an integer coefficient on an integer variable, so the objective
# value of any feasible point is integral up to the constant c0 (enables `rnd` on bound rows).
function _obj_integral(em::ExactModel)
  any_term = false
  for j in eachindex(em.c)
    c = em.c[j]
    iszero(c) && continue
    (em.is_integer[j] && denominator(c) == 1) || return false
    any_term = true
  end
  return any_term
end

function _is_obj_rnd_applicable(em::ExactModel, lhs::Dict{Int, ExactRational})
  for (j, c) in lhs
    iszero(c) && continue
    (em.is_integer[j] && denominator(c) == 1) || return false
  end
  return true
end

"""
    vorc_derive_bound(
      vb::VIPRBuilder,
      float_duals::Dict{Int, Float64};
      bound_map = nothing,
      pruning_target = nothing,
      denoms = VORC_CASCADE_DENOMS,
    )

Translate floating-point LP dual multipliers `float_duals` (indexed by 0-based VIPR constraint index,
with sign convention `>= 0` on `'G'` rows for `:min` and `<= 0` on `'G'` rows for `:max`) into an
exact verified `{ lin }` bound step (plus `{ rnd }` applicability flag) via Szeider's 13-level
cascaded continued-fraction rationalization. Returns `nothing` if all levels fail.
"""
function vorc_derive_bound(
  vb::VIPRBuilder,
  float_duals::Dict{Int, Float64};
  bound_map::Union{Nothing, Vector{Tuple{Int, Int}}} = nothing,
  pruning_target::Union{Nothing, ExactRational} = nothing,
  denoms::AbstractVector{Int64} = VORC_CASCADE_DENOMS,
)
  em = vb.em
  n = length(em.c)
  bm = bound_map === nothing ? _vorc_default_bound_map(vb) : bound_map
  target_sense = em.objsense == :max ? 'L' : 'G'
  obj_terms = Dict{Int, ExactRational}(j => em.c[j] for j = 1:n if !iszero(em.c[j]))
  if isempty(obj_terms)
    rhs = zero(ExactRational)
    if pruning_target !== nothing
      meets = em.objsense == :max ? (rhs <= pruning_target) : (rhs >= pruning_target)
      meets || return nothing
    end
    return ((target_sense, obj_terms, rhs, Tuple{Int, ExactRational}[], true), 1, denoms[1])
  end

  casc = _vorc_cascade_rationalize(float_duals; denoms = denoms) do rat_duals
    core = _vorc_derive_lin_core(vb, rat_duals, obj_terms, target_sense, bm)
    core === nothing && return nothing
    (lhs, rhs, terms) = core
    rnd_app = _is_obj_rnd_applicable(em, lhs)
    if pruning_target !== nothing
      eff_rhs = if rnd_app
        target_sense == 'G' ? ceil(rhs) : floor(rhs)
      else
        rhs
      end
      meets = em.objsense == :max ? (eff_rhs <= pruning_target) : (eff_rhs >= pruning_target)
      meets || return nothing
    end
    return (target_sense, lhs, rhs, terms, rnd_app)
  end
  return casc
end

# Root dual-margin probe (unit-margin criterion). Records, for the first root LP answer only:
#   * the repaired, unrounded bound z_lin obtained from the raw oracle duals at every cascade level
#     (keeping the best one), whether `rnd` applies to the objective row, and the signed margin
#       margin = z_lin − (z* − 1)   if rnd applies   (root certified  ⇔ margin > 0),
#       margin = z_lin − z*         otherwise        (root certified  ⇔ margin ≥ 0),
#     stated for minimization (signs mirrored for maximization; all values exclude c0);
#   * the floating-point dual residual ‖c − Σᵢ λ̃ᵢ aᵢ‖∞.
# Diagnostic only: nothing is emitted into the certificate; its cost is reported separately.
function _maybe_root_probe!(
  orac, # ::_VORCOracle (declared later in this file)
  stats::VORCStats,
  st::Symbol,
  obj_val::Float64,
  mults::Dict{Int, Float64},
  bm::Vector{Tuple{Int, Int}},
  z_lin_star::Union{Nothing, ExactRational},
)
  (stats.root_probe_enabled && !stats.root_probe_done) || return nothing
  t0 = time_ns()
  stats.root_probe_done = true
  stats.root_lp_status = st
  stats.root_lp_src = orac.last_lp_src
  stats.root_lp_obj = obj_val
  try
    if st == :infeasible
      stats.root_probe_skip = :lp_infeasible
      return nothing
    end
    if z_lin_star === nothing
      stats.root_probe_skip = :no_witness_bound
      return nothing
    end
    vb = orac.vb
    em = vb.em
    n = length(em.c)
    is_max = em.objsense == :max
    target_sense = is_max ? 'L' : 'G'
    obj_terms = Dict{Int, ExactRational}(j => em.c[j] for j = 1:n if !iszero(em.c[j]))
    if isempty(obj_terms)
      stats.root_probe_skip = :empty_objective
      return nothing
    end

    resid = Float64[Float64(em.c[j]) for j = 1:n]
    for (idx0, lam) in mults
      isfinite(lam) || continue
      for (j, aij) in _get_vipr_con(vb, idx0).coeffs
        resid[j] -= lam * Float64(aij)
      end
    end
    stats.root_dual_resid_inf = isempty(resid) ? 0.0 : maximum(abs, resid)

    best = nothing
    for (level, max_d) in enumerate(VORC_CASCADE_DENOMS)
      _vorc_check_deadline(orac.deadline_ns, stats)
      rat = Dict{Int, ExactRational}()
      for (idx0, v) in mults
        isfinite(v) || continue
        r = continued_fraction_rational(v, max_d)
        !iszero(r) && (rat[idx0] = r)
      end
      isempty(rat) && continue
      core = _vorc_derive_lin_core(vb, rat, obj_terms, target_sense, bm)
      core === nothing && continue
      (lhs, rhs, _) = core
      if best === nothing || (is_max ? rhs < best : rhs > best)
        best = rhs
        stats.root_best_level = level
        stats.root_rnd_applicable = _is_obj_rnd_applicable(em, lhs)
      end
    end
    if best === nothing
      stats.root_probe_skip = :no_cascade_level
      return nothing
    end
    stats.root_best_lin_bound = Float64(best)
    one_q = one(ExactRational)
    margin = if is_max
      stats.root_rnd_applicable ? (z_lin_star + one_q) - best : z_lin_star - best
    else
      stats.root_rnd_applicable ? best - (z_lin_star - one_q) : best - z_lin_star
    end
    stats.root_margin = Float64(margin)
    stats.root_probe_skip = :ok
  finally
    stats.root_probe_time_s += (time_ns() - t0) / 1e9
  end
  return nothing
end

function _vorc_determine_combo_sense(vb::VIPRBuilder, mults::Dict{Int, ExactRational})
  all_nonneg = true
  all_nonpos = true
  any_pos = false
  any_neg = false
  for (idx0, lam) in mults
    con = _get_vipr_con(vb, idx0)
    s = _vorc_suitability_sign(lam, con.sense)
    if s > 0
      all_nonpos = false
      any_pos = true
    elseif s < 0
      all_nonneg = false
      any_neg = true
    end
  end
  (all_nonneg && any_pos) && return 'G'
  (all_nonpos && any_neg) && return 'L'
  return nothing
end

"""
    vorc_derive_farkas(
      vb::VIPRBuilder,
      float_farkas::Dict{Int, Float64};
      bound_map = nothing,
      denoms = VORC_CASCADE_DENOMS,
    )

Translate a floating-point Farkas ray `float_farkas` into an exact `{ lin }` absurdity (`0 >= beta > 0`
or `0 <= beta < 0`) via Szeider's 13-level cascaded rationalization, testing both `+rat_farkas` and
`-rat_farkas` at each cascade level. Returns `nothing` if all levels fail.
"""
function vorc_derive_farkas(
  vb::VIPRBuilder,
  float_farkas::Dict{Int, Float64};
  bound_map::Union{Nothing, Vector{Tuple{Int, Int}}} = nothing,
  denoms::AbstractVector{Int64} = VORC_CASCADE_DENOMS,
)
  bm = bound_map === nothing ? _vorc_default_bound_map(vb) : bound_map
  empty_target = Dict{Int, ExactRational}()

  casc = _vorc_cascade_rationalize(float_farkas; denoms = denoms) do rat_farkas
    neg_farkas = Dict{Int, ExactRational}(k => -v for (k, v) in rat_farkas)
    for cand in (rat_farkas, neg_farkas)
      csense = _vorc_determine_combo_sense(vb, cand)
      csense === nothing && continue
      core = _vorc_derive_lin_core(vb, cand, empty_target, csense, bm)
      core === nothing && continue
      (lhs, rhs, terms) = core
      if (csense == 'G' && rhs > 0) || (csense == 'L' && rhs < 0)
        return (csense, lhs, rhs, terms)
      end
    end
    return nothing
  end
  return casc
end

# ---------------------------------------------------------------------------
# Explicit-Bound JuMP Black-Box LP Oracle (Szeider 2026, Section 3, p. 4)
# ---------------------------------------------------------------------------

mutable struct _VORCOracle
  vb::VIPRBuilder
  lp_optimizer::Any
  model::Model
  vars::Vector{VariableRef}
  cref_map::Dict{Int, ConstraintRef} # 0-based VIPR constraint index => explicit LP ConstraintRef
  branch_stack::Vector{Tuple{Int, ConstraintRef}}
  # Secondary LP optimizer used only when the primary oracle returns no usable answer
  # (`nothing` = strict mode: never consult another solver).
  fallback_optimizer::Any
  deadline_ns::UInt64
  last_lp_src::Symbol     # :oracle or :fallback — source of the most recent node LP answer
  last_farkas_src::Symbol # :oracle, :aux_oracle, :fallback — source of the most recent Farkas ray
  # Primal-only mode: discard the oracle's dual vector on feasible LPs and recover multipliers
  # exactly (FLINT) from the primal active face instead (Farkas rays are still used on infeasible LPs).
  primal_only::Bool
  exact_face_max::Int     # largest active face passed to the exact FLINT dual solve
end

function _default_vorc_lp_optimizer()
  return optimizer_with_attributes(
    HiGHS.Optimizer,
    "presolve" => "off",
    "solver" => "simplex",
    "simplex_strategy" => 1,
    "primal_feasibility_tolerance" => 1e-9,
    "dual_feasibility_tolerance" => 1e-9,
  )
end

function _add_explicit_vipr_con!(model::Model, vars::Vector{VariableRef}, con::_VIPRCon)
  expr = AffExpr(0.0)
  for (j, aij) in con.coeffs
    add_to_expression!(expr, Float64(aij), vars[j])
  end
  r = Float64(con.rhs)
  if con.sense == 'G'
    return @constraint(model, expr >= r)
  elseif con.sense == 'L'
    return @constraint(model, expr <= r)
  else
    return @constraint(model, expr == r)
  end
end

function _VORCOracle(
  vb::VIPRBuilder,
  lp_opt_in;
  fallback_optimizer = HiGHS.Optimizer,
  deadline_ns::UInt64 = UInt64(0),
  primal_only::Bool = false,
  exact_face_max::Int = 800,
)
  lp_opt = lp_opt_in === nothing ? _default_vorc_lp_optimizer() : lp_opt_in
  em = vb.em
  n = length(em.c)
  m = Model(lp_opt)
  set_silent(m)
  # Szeider Section 3: all variables are free internally; bounds are explicit constraint rows!
  vars = [@variable(m) for _ = 1:n]
  cref_map = Dict{Int, ConstraintRef}()
  for (k, con) in enumerate(vb.base_cons)
    cref_map[k - 1] = _add_explicit_vipr_con!(m, vars, con)
  end
  obj_e = AffExpr(0.0)
  for j = 1:n
    !iszero(em.c[j]) && add_to_expression!(obj_e, Float64(em.c[j]), vars[j])
  end
  if em.objsense == :max
    @objective(m, Max, obj_e)
  else
    @objective(m, Min, obj_e)
  end
  return _VORCOracle(
    vb,
    lp_opt,
    m,
    vars,
    cref_map,
    Tuple{Int, ConstraintRef}[],
    fallback_optimizer,
    deadline_ns,
    :oracle,
    :oracle,
    primal_only,
    exact_face_max,
  )
end

function _oracle_add_permanent_con!(orac::_VORCOracle, idx0::Int)
  con = _get_vipr_con(orac.vb, idx0)
  orac.cref_map[idx0] = _add_explicit_vipr_con!(orac.model, orac.vars, con)
  return nothing
end

function _oracle_push_branch!(orac::_VORCOracle, asm_idx0::Int)
  con = _get_vipr_con(orac.vb, asm_idx0)
  cref = _add_explicit_vipr_con!(orac.model, orac.vars, con)
  orac.cref_map[asm_idx0] = cref
  push!(orac.branch_stack, (asm_idx0, cref))
  return nothing
end

function _oracle_pop_branch!(orac::_VORCOracle)
  (asm_idx0, cref) = pop!(orac.branch_stack)
  delete!(orac.cref_map, asm_idx0)
  delete(orac.model, cref)
  return nothing
end

# Auxiliary bounded Farkas LP over active node constraints whenever direct MOI Farkas extraction is unavailable
function _solve_auxiliary_farkas(orac::_VORCOracle; opt_override = nothing, stats = nothing)
  vb = orac.vb
  n = length(vb.em.c)
  act_idxs = sort!(collect(keys(orac.cref_map)))
  m_act = length(act_idxs)

  _vorc_check_deadline(orac.deadline_ns, stats)
  is_fallback = opt_override !== nothing
  if stats !== nothing
    is_fallback ? (stats.num_fallback_farkas_solves += 1) : (stats.num_aux_farkas_solves += 1)
  end
  orac.last_farkas_src = is_fallback ? :fallback : :aux_oracle

  opt_use = is_fallback ? opt_override : orac.lp_optimizer
  flp = Model(opt_use)
  set_silent(flp)
  _cap_time_limit!(flp, orac.deadline_ns)
  lam = Vector{VariableRef}(undef, m_act)
  for (p, idx0) in enumerate(act_idxs)
    cs = _get_vipr_con(vb, idx0).sense
    if cs == 'G'
      lam[p] = @variable(flp, lower_bound = 0.0, upper_bound = 1.0)
    elseif cs == 'L'
      lam[p] = @variable(flp, lower_bound = -1.0, upper_bound = 0.0)
    else
      lam[p] = @variable(flp, lower_bound = -1.0, upper_bound = 1.0)
    end
  end

  col_exprs = [AffExpr(0.0) for _ = 1:n]
  rhs_obj = AffExpr(0.0)
  for (p, idx0) in enumerate(act_idxs)
    con = _get_vipr_con(vb, idx0)
    for (j, aij) in con.coeffs
      add_to_expression!(col_exprs[j], Float64(aij), lam[p])
    end
    !iszero(con.rhs) && add_to_expression!(rhs_obj, Float64(con.rhs), lam[p])
  end
  for j = 1:n
    @constraint(flp, col_exprs[j] == 0.0)
  end
  @objective(flp, Max, rhs_obj)
  optimize!(flp)

  out = Dict{Int, Float64}()
  can_read =
    has_values(flp) || (
      try
        MOI.get(flp, MOI.ResultCount()) >= 1
      catch
        false
      end
    )
  if can_read
    try
      for (p, idx0) in enumerate(act_idxs)
        v = value(lam[p])
        (isfinite(v) && abs(v) > 0.0) && (out[idx0] = v)
      end
    catch
      empty!(out)
    end
  end
  if isempty(out) && !is_fallback && orac.fallback_optimizer !== nothing
    return _solve_auxiliary_farkas(orac; opt_override = orac.fallback_optimizer, stats = stats)
  end
  return out
end

function _safe_extract_duals(m::Model, cref_map::Dict{Int, ConstraintRef}, negate::Bool)
  duals = Dict{Int, Float64}()
  try
    for (idx0, cref) in cref_map
      d = negate ? -dual(cref) : dual(cref)
      (isfinite(d) && abs(d) > 0.0) && (duals[idx0] = d)
    end
  catch
    empty!(duals)
  end
  return duals
end

# Secondary-solver rescue used only if the primary oracle stalls, hits NUMERICAL_ERROR, or returns an
# integral-but-uncertifiable point. Every call is counted in `stats.num_fallback_lp_solves`; in strict
# mode (`orac.fallback_optimizer === nothing`) it is never reached.
function _solve_fallback_lp(orac::_VORCOracle, stats::VORCStats)
  orac.fallback_optimizer === nothing && error(
    "VORC strict oracle mode: the primary LP oracle returned no usable answer and no fallback optimizer is configured",
  )
  vb = orac.vb
  em = vb.em
  n = length(em.c)
  _vorc_check_deadline(orac.deadline_ns, stats)
  m_fb = Model(orac.fallback_optimizer)
  set_silent(m_fb)
  _cap_time_limit!(m_fb, orac.deadline_ns)
  stats.num_fallback_lp_solves += 1
  orac.last_lp_src = :fallback
  vars_fb = [@variable(m_fb) for _ = 1:n]
  cref_fb = Dict{Int, ConstraintRef}()
  for idx0 in sort!(collect(keys(orac.cref_map)))
    cref_fb[idx0] = _add_explicit_vipr_con!(m_fb, vars_fb, _get_vipr_con(vb, idx0))
  end
  obj_e = AffExpr(0.0)
  for j = 1:n
    !iszero(em.c[j]) && add_to_expression!(obj_e, Float64(em.c[j]), vars_fb[j])
  end
  em.objsense == :max ? @objective(m_fb, Max, obj_e) : @objective(m_fb, Min, obj_e)
  stats.num_lp_solves += 1
  optimize!(m_fb)
  t_fb = termination_status(m_fb)
  if t_fb == MOI.INFEASIBLE || t_fb == MOI.INFEASIBLE_OR_UNBOUNDED
    farkas = _safe_extract_duals(m_fb, cref_fb, false)
    orac.last_farkas_src = :fallback
    isempty(farkas) && (
      farkas = _solve_auxiliary_farkas(orac; opt_override = orac.fallback_optimizer, stats = stats)
    )
    return (:infeasible, 0.0, Float64[], farkas)
  elseif t_fb == MOI.OPTIMAL || t_fb == MOI.LOCALLY_SOLVED
    primals = Float64[value(v) for v in vars_fb]
    duals = _safe_extract_duals(m_fb, cref_fb, em.objsense == :max)
    return (:optimal, objective_value(m_fb), primals, duals)
  else
    error("Fallback LP oracle returned unexpected status: $t_fb")
  end
end

function _oracle_solve_lp!(
  orac::_VORCOracle,
  stats::VORCStats,
  deadline_ns::UInt64 = UInt64(0),
  depth::Int = 0,
)
  m = orac.model
  if deadline_ns > UInt64(0)
    now_ns = time_ns()
    now_ns > deadline_ns &&
      error("VORC time limit reached after $(stats.num_bnb_nodes) nodes at depth $depth")
    rem_s = max(1.0, Float64(deadline_ns - now_ns) / 1e9)
    if rem_s <= 15.0 || stats.num_lp_solves == 0
      try
        prev_tl = time_limit_sec(m)
        if prev_tl === nothing || !isfinite(prev_tl) || prev_tl <= 0.0 || rem_s + 0.5 < prev_tl
          set_time_limit_sec(m, rem_s)
        end
      catch
      end
    end
  end
  stats.num_lp_solves += 1
  orac.last_lp_src = :oracle
  optimize!(m)
  term = termination_status(m)
  term == MOI.INTERRUPTED && throw(InterruptException())
  if term == MOI.TIME_LIMIT
    if deadline_ns > UInt64(0) && time_ns() + UInt64(1_500_000_000) >= deadline_ns
      error("VORC time limit reached after $(stats.num_bnb_nodes) nodes at depth $depth")
    end
  end

  if term == MOI.INFEASIBLE || term == MOI.INFEASIBLE_OR_UNBOUNDED
    farkas = Dict{Int, Float64}()
    has_cert =
      dual_status(m) == MOI.INFEASIBILITY_CERTIFICATE || (
        try
          MOI.get(m, MOI.ResultCount()) >= 1
        catch
          false
        end
      )
    # NB: some MOI wrappers (e.g. cuOpt.jl) report INFEASIBILITY_CERTIFICATE but return the last
    # dual iterate rather than a verified ray; it is only a hint, checked exactly downstream.
    orac.last_farkas_src = :oracle
    if has_cert
      farkas = _safe_extract_duals(m, orac.cref_map, false)
    end
    if isempty(farkas) && _CUSTOM_FARKAS_EXTRACTOR[] !== nothing
      ext_f = _CUSTOM_FARKAS_EXTRACTOR[](m, orac.cref_map)
      ext_f !== nothing && (farkas = ext_f)
    end
    isempty(farkas) && (farkas = _solve_auxiliary_farkas(orac; stats = stats))
    return (:infeasible, 0.0, Float64[], farkas)
  elseif term == MOI.OPTIMAL || term == MOI.LOCALLY_SOLVED
    primals = Float64[value(v) for v in orac.vars]
    is_max = orac.vb.em.objsense == :max
    duals = orac.primal_only ? Dict{Int, Float64}() : _safe_extract_duals(m, orac.cref_map, is_max)
    return (:optimal, objective_value(m), primals, duals)
  elseif term in (
    MOI.ALMOST_OPTIMAL,
    MOI.ALMOST_LOCALLY_SOLVED,
    MOI.ITERATION_LIMIT,
    MOI.TIME_LIMIT,
    MOI.OTHER_LIMIT,
    MOI.SLOW_PROGRESS,
    MOI.NUMERICAL_ERROR,
    MOI.OTHER_ERROR,
  )
    res_cnt = try
      MOI.get(m, MOI.ResultCount())
    catch
      0
    end
    if res_cnt >= 1
      primals = try
        Float64[value(v) for v in orac.vars]
      catch
        Float64[]
      end
      if length(primals) == length(orac.vars) && all(isfinite, primals)
        is_max = orac.vb.em.objsense == :max
        duals = orac.primal_only ? Dict{Int, Float64}() : _safe_extract_duals(m, orac.cref_map, is_max)
        obj_v = try
          objective_value(m)
        catch
          dot(Float64.(orac.vb.em.c), primals)
        end
        stats.num_oracle_inexact += 1
        return (:suboptimal, obj_v, primals, duals)
      end
    end
    if orac.fallback_optimizer !== nothing
      return _solve_fallback_lp(orac, stats)
    end
    error("VORC LP oracle returned unexpected status: $term (strict oracle mode, no fallback)")
  else
    error("VORC LP oracle returned unexpected status: $term")
  end
end

# ---------------------------------------------------------------------------
# Certified VIPR Root Bound Propagation (vorc/src/propagate.rs)
# ---------------------------------------------------------------------------

mutable struct _EffVarBound
  has_lb::Bool
  lb_val::ExactRational
  lb_idx0::Int
  has_ub::Bool
  ub_val::ExactRational
  ub_idx0::Int
end

function _init_eff_bounds(vb::VIPRBuilder)
  n = length(vb.em.c)
  eff = Vector{_EffVarBound}(undef, n)
  for j = 1:n
    l_i = get(vb.var_lb_to_vipr, j, -1)
    u_i = get(vb.var_ub_to_vipr, j, -1)
    eff[j] = _EffVarBound(
      l_i >= 0,
      l_i >= 0 ? _get_vipr_con(vb, l_i).rhs : NEG_INF,
      l_i,
      u_i >= 0,
      u_i >= 0 ? _get_vipr_con(vb, u_i).rhs : POS_INF,
      u_i,
    )
  end
  return eff
end

function _eff_to_bound_map(eff::Vector{_EffVarBound})
  return Tuple{Int, Int}[(b.has_lb ? b.lb_idx0 : -1, b.has_ub ? b.ub_idx0 : -1) for b in eff]
end

function _apply_branch_eff!(
  eff::Vector{_EffVarBound},
  j::Int,
  sense::Char,
  rhs::ExactRational,
  idx0::Int,
)
  b = eff[j]
  if sense == 'L'
    if !b.has_ub || rhs < b.ub_val
      eff[j] = _EffVarBound(b.has_lb, b.lb_val, b.lb_idx0, true, rhs, idx0)
    end
  elseif sense == 'G'
    if !b.has_lb || rhs > b.lb_val
      eff[j] = _EffVarBound(true, rhs, idx0, b.has_ub, b.ub_val, b.ub_idx0)
    end
  end
  return nothing
end

"""
    vorc_propagate_bounds!(
      vb::VIPRBuilder;
      max_rounds::Int = 10,
      max_row_nnz::Int = 500,
      stats::VORCStats = VORCStats(),
    ) -> Vector{Tuple{Int, Char, Int}}

Run certified root bound propagation directly inside `vb` in `O(nnz(A))` operations per round via
two-pass activity-residual evaluation:
1. Pass 1 computes the row's extreme cancelling activity `M` and counts unbounded support entries
   (`n_inf`); rows with `n_inf >= 2` are skipped in `O(|supp(a_i)|)` without rational divisions.
2. Pass 2 evaluates each pivot candidate's exact bound `cand_rhs` in `O(1)` from `M` and allocates
   `{ lin }` / `{ rnd }` proof lines only when `final_rhs` strictly tightens the current domain.
"""
function vorc_propagate_bounds!(
  vb::VIPRBuilder;
  max_rounds::Int = 10,
  max_row_nnz::Int = 500,
  stats::VORCStats = VORCStats(),
)
  em = vb.em
  eff = _init_eff_bounds(vb)
  added = Tuple{Int, Char, Int}[]
  n_base = length(vb.base_cons)

  for _rnd = 1:max_rounds
    changed_in_round = 0
    for con_idx0 = 0:(n_base - 1)
      con = vb.base_cons[con_idx0 + 1]
      L = length(con.coeffs)
      # Skip 1-variable box rows and ultra-dense global rows that would bloat certificate lines
      (L <= 1 || (max_row_nnz > 0 && L > max_row_nnz)) && continue

      directions = if con.sense == 'E'
        (('G', true), ('L', false))
      elseif con.sense == 'G'
        (('G', true),)
      else
        (('L', false),)
      end

      for (_, as_ge) in directions
        # Pass 1: O(L) extreme cancelling activity M_fin and unbounded-variable count n_inf
        # For as_ge (sum a_k x_k >= b), cancelling k != j uses ub_k if a_k > 0, lb_k if a_k < 0.
        # For !as_ge (sum a_k x_k <= b), cancelling k != j uses lb_k if a_k > 0, ub_k if a_k < 0.
        n_inf = 0
        inf_var = 0
        act_fin = zero(ExactRational)
        for (k, a_k) in con.coeffs
          iszero(a_k) && continue
          bk = eff[k]
          use_ub = as_ge ? (a_k > 0) : (a_k < 0)
          if use_ub
            if bk.has_ub
              act_fin += a_k * bk.ub_val
            else
              n_inf += 1
              inf_var = k
              n_inf >= 2 && break
            end
          else
            if bk.has_lb
              act_fin += a_k * bk.lb_val
            else
              n_inf += 1
              inf_var = k
              n_inf >= 2 && break
            end
          end
        end
        n_inf >= 2 && continue

        # Pass 2: O(1) exact candidate bound evaluation per eligible pivot variable
        for (j_piv, a_j) in con.coeffs
          iszero(a_j) && continue
          (n_inf == 1 && j_piv != inf_var) && continue

          bj = eff[j_piv]
          if n_inf == 1
            res_other = act_fin
          else
            use_ub_j = as_ge ? (a_j > 0) : (a_j < 0)
            vj_cancel = use_ub_j ? bj.ub_val : bj.lb_val
            res_other = act_fin - a_j * vj_cancel
          end

          cand_rhs = (con.rhs - res_other) / a_j
          is_ub = as_ge ? (a_j < 0) : (a_j > 0)
          derived_sense = is_ub ? 'L' : 'G'

          final_rhs = if em.is_integer[j_piv]
            is_ub ? floor(cand_rhs) : ceil(cand_rhs)
          else
            cand_rhs
          end

          strictly_tighter =
            is_ub ? (!bj.has_ub || final_rhs < bj.ub_val) : (!bj.has_lb || final_rhs > bj.lb_val)
          strictly_tighter || continue

          # Only construct and emit {lin}/{rnd} terms when a bound strictly improves!
          merged_dict = Dict{Int, ExactRational}(con_idx0 => one(ExactRational) / a_j)
          for (k, a_k) in con.coeffs
            (k == j_piv || iszero(a_k)) && continue
            bk = eff[k]
            use_ub_k = as_ge ? (a_k > 0) : (a_k < 0)
            bnd_idx0 = use_ub_k ? bk.ub_idx0 : bk.lb_idx0
            mult_k = -(a_k / a_j)
            nv = get(merged_dict, bnd_idx0, zero(ExactRational)) + mult_k
            iszero(nv) ? delete!(merged_dict, bnd_idx0) : (merged_dict[bnd_idx0] = nv)
          end
          clean_terms = Tuple{Int, ExactRational}[
            (ci, merged_dict[ci]) for ci in sort!(collect(keys(merged_dict)))
          ]

          dname = "d$(length(vb.derivations))"
          lin_idx0 = add_lincomb!(vb, derived_sense, clean_terms; name = dname)
          stats.num_lin_steps += 1
          use_idx0 = lin_idx0

          if em.is_integer[j_piv] && final_rhs != cand_rhs
            rname = "d$(length(vb.derivations))"
            use_idx0 = add_cg_round!(vb, derived_sense, [(lin_idx0, 1 // 1)]; name = rname)
            stats.num_rnd_steps += 1
          end

          if is_ub
            eff[j_piv] = _EffVarBound(bj.has_lb, bj.lb_val, bj.lb_idx0, true, final_rhs, use_idx0)
            vb.var_ub_to_vipr[j_piv] = use_idx0
          else
            eff[j_piv] = _EffVarBound(true, final_rhs, use_idx0, bj.has_ub, bj.ub_val, bj.ub_idx0)
            vb.var_lb_to_vipr[j_piv] = use_idx0
          end
          # Update act_fin in O(1) if j_piv's newly tightened bound is its cancelling bound in this direction!
          if n_inf == 0
            use_ub_j = as_ge ? (a_j > 0) : (a_j < 0)
            if use_ub_j && is_ub
              act_fin += a_j * (final_rhs - bj.ub_val)
            elseif !use_ub_j && !is_ub
              act_fin += a_j * (final_rhs - bj.lb_val)
            end
          elseif n_inf == 1 && j_piv == inf_var
            use_ub_j = as_ge ? (a_j > 0) : (a_j < 0)
            if (use_ub_j && is_ub) || (!use_ub_j && !is_ub)
              act_fin += a_j * final_rhs
              n_inf = 0
              inf_var = 0
            end
          end

          stats.num_propagated_bounds += 1
          changed_in_round += 1
          push!(added, (j_piv, derived_sense, use_idx0))
        end
      end
    end
    changed_in_round == 0 && break
  end
  return added
end

# ---------------------------------------------------------------------------
# CP Node Pruning, Branch Variable Selection & Tree Traversals (vorc/src/bnb.rs)
# ---------------------------------------------------------------------------

mutable struct _PseudocostEntry
  down_sum::Float64
  down_cnt::Int
  up_sum::Float64
  up_cnt::Int
end
_PseudocostEntry() = _PseudocostEntry(0.0, 0, 0.0, 0)

function _try_cp_pruning!(
  vb::VIPRBuilder,
  eff::Vector{_EffVarBound},
  z_lin_star::Union{Nothing, ExactRational},
  stats::VORCStats,
)
  em = vb.em
  n = length(em.c)

  # Check 1: Domain infeasibility (lb > ub on any variable)
  for j = 1:n
    bj = eff[j]
    if bj.has_lb && bj.has_ub && bj.lb_val > bj.ub_val
      dname = "d$(length(vb.derivations))"
      idx0 = add_lincomb!(vb, 'G', [(bj.lb_idx0, 1 // 1), (bj.ub_idx0, -1 // 1)]; name = dname)
      stats.num_lin_steps += 1
      stats.num_cp_domain_pruned += 1
      return idx0
    end
  end

  # Check 2: Objective bound directly from effective variable bounds
  z_lin_star === nothing && return nothing
  terms = Tuple{Int, ExactRational}[]
  bnd_sum = zero(ExactRational)
  for j = 1:n
    cj = em.c[j]
    iszero(cj) && continue
    bj = eff[j]
    if em.objsense == :min
      if cj > 0
        bj.has_lb || return nothing
        push!(terms, (bj.lb_idx0, cj))
        bnd_sum += cj * bj.lb_val
      else
        bj.has_ub || return nothing
        push!(terms, (bj.ub_idx0, cj))
        bnd_sum += cj * bj.ub_val
      end
    else
      if cj > 0
        bj.has_ub || return nothing
        push!(terms, (bj.ub_idx0, cj))
        bnd_sum += cj * bj.ub_val
      else
        bj.has_lb || return nothing
        push!(terms, (bj.lb_idx0, cj))
        bnd_sum += cj * bj.lb_val
      end
    end
  end

  obj_dict = Dict{Int, ExactRational}(j => em.c[j] for j = 1:n if !iszero(em.c[j]))
  rnd_app = _is_obj_rnd_applicable(em, obj_dict)
  chk = if rnd_app
    em.objsense == :max ? floor(bnd_sum) : ceil(bnd_sum)
  else
    bnd_sum
  end
  can_prune = em.objsense == :max ? (chk <= z_lin_star) : (chk >= z_lin_star)
  can_prune || return nothing

  tsense = em.objsense == :max ? 'L' : 'G'
  merged_dict = Dict{Int, ExactRational}()
  for (ci, mv) in terms
    nv = get(merged_dict, ci, zero(ExactRational)) + mv
    iszero(nv) ? delete!(merged_dict, ci) : (merged_dict[ci] = nv)
  end
  clean_terms =
    Tuple{Int, ExactRational}[(ci, merged_dict[ci]) for ci in sort!(collect(keys(merged_dict)))]

  lin_idx0 = add_lincomb!(vb, tsense, clean_terms; name = "d$(length(vb.derivations))")
  stats.num_lin_steps += 1
  final_idx0 = lin_idx0
  if rnd_app && chk != bnd_sum
    final_idx0 =
      add_cg_round!(vb, tsense, [(lin_idx0, 1 // 1)]; name = "d$(length(vb.derivations))")
    stats.num_rnd_steps += 1
  end
  stats.num_cp_bound_pruned += 1
  return final_idx0
end

function _select_branch_var(primals::Vector{Float64}, is_integer::BitVector, tol::Float64)
  best_j = 0
  best_val = 0.0
  best_frac = -1.0
  for j in eachindex(primals)
    is_integer[j] || continue
    v = primals[j]
    f = abs(v - round(v))
    if f > tol && f > best_frac
      best_frac = f
      best_j = j
      best_val = v
    end
  end
  return best_j == 0 ? nothing : (best_j, best_val)
end

function _reliability_branch_select!(
  orac::_VORCOracle,
  primals::Vector{Float64},
  parent_obj::Float64,
  pseudocosts::Dict{Int, _PseudocostEntry},
  stats::VORCStats,
  depth::Int = 0,
  deadline_ns::UInt64 = UInt64(0),
  z_lin_star::Union{Nothing, ExactRational} = nothing,
)
  em = orac.vb.em
  cands = Tuple{Int, Float64, Float64}[]
  for j in eachindex(primals)
    em.is_integer[j] || continue
    v = primals[j]
    f = abs(v - round(v))
    f > _VORC_INT_TOL && push!(cands, (j, v, f))
  end
  isempty(cands) && return nothing
  length(cands) == 1 && return (cands[1][1], cands[1][2])

  # For infeasibility certificates (`RTP infeas`), zero-objective feasibility MIPs, or huge LPs where
  # strong-branching probes are disabled (`n > 15_000` or `m > 15_000`), fall back directly to
  # deterministic most-fractional selection (`_select_branch_var`).
  huge_lp = length(em.c) > 15_000 || length(em.lin_rows) > 15_000
  if orac.vb.rtp_infeasible || all(iszero, em.c) || huge_lp
    return _select_branch_var(primals, em.is_integer, _VORC_INT_TOL)
  end

  # Zero-overhead phase on small/fast synthetic trees (`m < 150`, `prop <= 20`, `<= 100` nodes),
  # while running full depth-adaptive reliability probing (including Farkas infeasibility probes at
  # all depths) on larger/propagated MILPs (`miplib_scale`, e.g. app1-1).
  miplib_scale = length(em.lin_rows) >= 150 || stats.num_propagated_bounds > 20
  root_micro_probe = depth == 0 && length(cands) <= 15 && length(em.c) <= 100
  do_probes =
    miplib_scale ||
    root_micro_probe ||
    (stats.num_bnb_nodes > _VORC_STRONG_START_NODES && depth <= 10)
  if !do_probes
    n_obs = count(c -> begin
      pc = get(pseudocosts, c[1], nothing)
      pc !== nothing && pc.down_cnt > 0 && pc.up_cnt > 0
    end, cands)
    if n_obs < 3 || 2 * n_obs < length(cands)
      return _select_branch_var(primals, em.is_integer, _VORC_INT_TOL)
    end
  end

  n_strong = 0
  unrel = Tuple{Int, Float64, Float64}[]
  if do_probes
    rel_thresh = miplib_scale ? 5 : _VORC_RELIABILITY_THRESH
    for c in cands
      pc = get(pseudocosts, c[1], nothing)
      rel =
        pc !== nothing &&
        pc.down_cnt >= rel_thresh &&
        pc.up_cnt >= rel_thresh
      !rel && push!(unrel, c)
    end
    sort!(unrel; by = x -> x[3], rev = true)
    large_lp = length(em.c) > 5_000 || length(em.lin_rows) > 5_000
    max_probes = if large_lp
      depth == 0 ? 4 : (depth <= 2 ? 2 : 0)
    elseif miplib_scale
      depth == 0 ? 5 : (depth <= 5 ? 4 : 2)
    else
      depth <= 4 ? _VORC_MAX_STRONG_CANDS : 1
    end
    n_strong = min(length(unrel), max_probes)
  end

  # Certification-aware selection: prefer a candidate one of whose children is already pruned by the
  # target. Applied in every regime (it used to be disabled on `miplib_scale`, which also captured
  # small but row-heavy synthetic models such as set cover with conflict rows). For an integral
  # objective, `rnd` prunes a child as soon as its LP bound exceeds z* - 1, so the threshold moves.
  has_target = z_lin_star !== nothing
  z_target_f = has_target ? Float64(z_lin_star) : NaN
  if has_target && _obj_integral(em)
    z_target_f = em.objsense == :max ? z_target_f + 1.0 : z_target_f - 1.0
  end
  prune_tol = 1e-6 * max(1.0, abs(z_target_f))
  best_one_side_prune = (0, 0.0, -1.0)

  for i = 1:n_strong
    if deadline_ns > UInt64(0)
      now_ns = time_ns()
      now_ns > deadline_ns &&
        error("VORC time limit reached after $(stats.num_bnb_nodes) nodes at depth $depth")
      try
        rem_sb = max(1.0, Float64(deadline_ns - now_ns) / 1e9)
        prev_tl = time_limit_sec(orac.model)
        eff_tl = (prev_tl !== nothing && isfinite(prev_tl) && prev_tl > 0.0) ? min(prev_tl, rem_sb) : rem_sb
        set_time_limit_sec(orac.model, eff_tl)
      catch
      end
    end
    (j, val, _) = unrel[i]
    qval = continued_fraction_rational(val, 1_000_000)
    flo = Float64(floor(qval))
    chi = Float64(ceil(qval))
    fpart = val - floor(val)

    c_dn = @constraint(orac.model, orac.vars[j] <= flo)
    stats.num_lp_solves += 1
    optimize!(orac.model)
    t_dn = termination_status(orac.model)
    t_dn == MOI.INTERRUPTED && (delete(orac.model, c_dn); throw(InterruptException()))
    if t_dn == MOI.TIME_LIMIT && deadline_ns > UInt64(0) && time_ns() + UInt64(1_500_000_000) >= deadline_ns
      delete(orac.model, c_dn)
      error("VORC time limit reached after $(stats.num_bnb_nodes) nodes at depth $depth")
    end
    dn_infeas = (t_dn == MOI.INFEASIBLE || t_dn == MOI.INFEASIBLE_OR_UNBOUNDED)
    dn_obj =
      (!dn_infeas && (t_dn == MOI.OPTIMAL || t_dn == MOI.LOCALLY_SOLVED) && has_values(orac.model)) ?
      objective_value(orac.model) : parent_obj
    delete(orac.model, c_dn)
    dn_infeas && return (j, val)

    c_up = @constraint(orac.model, orac.vars[j] >= chi)
    stats.num_lp_solves += 1
    optimize!(orac.model)
    t_up = termination_status(orac.model)
    t_up == MOI.INTERRUPTED && (delete(orac.model, c_up); throw(InterruptException()))
    if t_up == MOI.TIME_LIMIT && deadline_ns > UInt64(0) && time_ns() + UInt64(1_500_000_000) >= deadline_ns
      delete(orac.model, c_up)
      error("VORC time limit reached after $(stats.num_bnb_nodes) nodes at depth $depth")
    end
    up_infeas = (t_up == MOI.INFEASIBLE || t_up == MOI.INFEASIBLE_OR_UNBOUNDED)
    up_obj =
      (!up_infeas && (t_up == MOI.OPTIMAL || t_up == MOI.LOCALLY_SOLVED) && has_values(orac.model)) ?
      objective_value(orac.model) : parent_obj
    delete(orac.model, c_up)
    up_infeas && return (j, val)

    if has_target
      # strict with a margin: a child is counted as pruned only if its LP bound clears the threshold
      dn_prunes = em.objsense == :max ? (dn_obj < z_target_f - prune_tol) : (dn_obj > z_target_f + prune_tol)
      up_prunes = em.objsense == :max ? (up_obj < z_target_f - prune_tol) : (up_obj > z_target_f + prune_tol)
      (dn_prunes && up_prunes) && return (j, val)
      if dn_prunes || up_prunes
        other_gain = dn_prunes ? abs(up_obj - parent_obj) : abs(dn_obj - parent_obj)
        other_gain > best_one_side_prune[3] && (best_one_side_prune = (j, val, other_gain))
      end
    end

    pc = get!(pseudocosts, j) do
      _PseudocostEntry()
    end
    if fpart > 1e-12
      pc.down_sum += abs(dn_obj - parent_obj) / fpart
      pc.down_cnt += 1
    end
    if (1.0 - fpart) > 1e-12
      pc.up_sum += abs(up_obj - parent_obj) / (1.0 - fpart)
      pc.up_cnt += 1
    end
  end

  best_one_side_prune[1] > 0 && return (best_one_side_prune[1], best_one_side_prune[2])

  # Global mean pseudocosts in objective units for uninitialized variable directions
  tot_dn_sum = 0.0
  tot_dn_cnt = 0
  tot_up_sum = 0.0
  tot_up_cnt = 0
  for pc_v in values(pseudocosts)
    tot_dn_sum += pc_v.down_sum
    tot_dn_cnt += pc_v.down_cnt
    tot_up_sum += pc_v.up_sum
    tot_up_cnt += pc_v.up_cnt
  end
  avg_dn = tot_dn_cnt > 0 ? (tot_dn_sum / tot_dn_cnt) : 1.0
  avg_up = tot_up_cnt > 0 ? (tot_up_sum / tot_up_cnt) : 1.0
  if avg_dn < 1e-12 && avg_up < 1e-12
    avg_dn = 1.0
    avg_up = 1.0
  end

  # Score ties (typical on dual-degenerate LPs, where probes report ~zero objective gain) are broken
  # by fractionality min(f, 1-f), never by variable index; if every score is ~zero the pseudocosts
  # carry no information and the rule reduces to most-fractional branching (the VORC-base rule).
  best_j, best_val = cands[1][1], cands[1][2]
  best_score = -1.0
  best_frac = -1.0
  max_score = 0.0
  for (j, val, f) in cands
    fpart = val - floor(val)
    pc = get(pseudocosts, j, nothing)
    psi_dn = (pc !== nothing && pc.down_cnt > 0) ? (pc.down_sum / pc.down_cnt) : avg_dn
    psi_up = (pc !== nothing && pc.up_cnt > 0) ? (pc.up_sum / pc.up_cnt) : avg_up
    q_dn = psi_dn * fpart
    q_up = psi_up * (1.0 - fpart)
    sc = (1.0 - _VORC_RELIABILITY_MU) * min(q_dn, q_up) + _VORC_RELIABILITY_MU * max(q_dn, q_up)
    max_score = max(max_score, sc)
    tie_tol = 1e-9 * max(1.0, abs(best_score))
    if sc > best_score + tie_tol || (abs(sc - best_score) <= tie_tol && f > best_frac)
      best_score = sc
      best_j = j
      best_val = val
      best_frac = f
    end
  end
  max_score <= 1e-12 && return _select_branch_var(primals, em.is_integer, _VORC_INT_TOL)
  return (best_j, best_val)
end

function _exact_flint_farkas_fallback(
  vb::VIPRBuilder,
  float_farkas::Dict{Int, Float64},
  bm::Vector{Tuple{Int, Int}},
)
  supp = Int[idx0 for (idx0, v) in float_farkas if isfinite(v) && abs(v) > 1e-12]
  (2 <= length(supp) <= 800) || return nothing
  sort!(supp)

  piv_idx0 = supp[1]
  piv_abs = abs(float_farkas[piv_idx0])
  for idx0 in supp
    a = abs(float_farkas[idx0])
    if a > piv_abs
      piv_abs = a
      piv_idx0 = idx0
    end
  end
  piv_val = float_farkas[piv_idx0] >= 0.0 ? one(ExactRational) : -one(ExactRational)
  other = Int[idx0 for idx0 in supp if idx0 != piv_idx0]
  k_oth = length(other)
  n = length(vb.em.c)

  I_idx = Int[]
  J_idx = Int[]
  V_ex = ExactRational[]
  for (p, idx0) in enumerate(other)
    con = _get_vipr_con(vb, idx0)
    for (j, aij) in con.coeffs
      if !iszero(aij)
        push!(I_idx, j)
        push!(J_idx, p)
        push!(V_ex, aij)
      end
    end
  end
  AT_oth = sparse(I_idx, J_idx, V_ex, n, k_oth)
  rhs = zeros(ExactRational, n)
  for (j, aij) in _get_vipr_con(vb, piv_idx0).coeffs
    rhs[j] = -piv_val * aij
  end

  (ok, y_sub) = try
    solve_exact_rectangular_system(AT_oth, rhs)
  catch
    (false, ExactRational[])
  end
  ok || return nothing

  rat_f = Dict{Int, ExactRational}(piv_idx0 => piv_val)
  for (p, idx0) in enumerate(other)
    !iszero(y_sub[p]) && (rat_f[idx0] = y_sub[p])
  end
  neg_f = Dict{Int, ExactRational}(k => -v for (k, v) in rat_f)
  empty_target = Dict{Int, ExactRational}()

  for cand in (rat_f, neg_f)
    for csense in ('G', 'L')
      cand_s = Dict{Int, ExactRational}()
      for (idx0, lam) in cand
        s = _vorc_suitability_sign(lam, _get_vipr_con(vb, idx0).sense)
        ((csense == 'G' && s >= 0) || (csense == 'L' && s <= 0)) && (cand_s[idx0] = lam)
      end
      isempty(cand_s) && continue
      core = _vorc_derive_lin_core(vb, cand_s, empty_target, csense, bm)
      core === nothing && continue
      (lhs, rhs_c, terms) = core
      if (csense == 'G' && rhs_c > 0) || (csense == 'L' && rhs_c < 0)
        return ((csense, lhs, rhs_c, terms), 1, Int64(0))
      end
    end
  end
  return nothing
end

function _exact_flint_bound_fallback(
  orac::_VORCOracle,
  primals::Vector{Float64},
  duals::Dict{Int, Float64},
  bm::Vector{Tuple{Int, Int}},
  pruning_target::Union{Nothing, ExactRational},
)
  vb = orac.vb
  em = vb.em
  n = length(em.c)
  cand_sets = Vector{Vector{Int}}()

  nb_basis = Int[]
  try
    for (idx0, cref) in orac.cref_map
      MOI.get(orac.model, MOI.ConstraintBasisStatus(), cref) != MOI.BASIC && push!(nb_basis, idx0)
    end
  catch
    empty!(nb_basis)
  end
  (1 <= length(nb_basis) <= orac.exact_face_max) && push!(cand_sets, sort!(nb_basis))

  # Complementary-slackness primal-tight active face for basis-free / PDLP / GPU solvers
  if isempty(cand_sets) && length(primals) == n
    nb_tight = Int[]
    for idx0 in keys(orac.cref_map)
      con = _get_vipr_con(vb, idx0)
      if con.sense == 'E'
        push!(nb_tight, idx0)
      else
        act = sum((Float64(aij) * primals[j] for (j, aij) in con.coeffs); init = 0.0)
        rf = Float64(con.rhs)
        rn = 1.0 + abs(rf) + maximum((abs(Float64(aij)) for (_, aij) in con.coeffs); init = 0.0)
        slk = abs(act - rf) / rn
        d_abs = abs(get(duals, idx0, 0.0))
        if slk <= 1e-6 || (slk <= 1e-4 && d_abs > 1e-9)
          push!(nb_tight, idx0)
        end
      end
    end
    (1 <= length(nb_tight) <= orac.exact_face_max) && push!(cand_sets, sort!(nb_tight))
  end

  nb_d8 = Int[idx0 for (idx0, v) in duals if isfinite(v) && abs(v) > 1e-8]
  (1 <= length(nb_d8) <= orac.exact_face_max) && push!(cand_sets, sort!(nb_d8))
  nb_d12 = Int[idx0 for (idx0, v) in duals if isfinite(v) && abs(v) > 1e-12]
  (1 <= length(nb_d12) <= orac.exact_face_max) && push!(cand_sets, sort!(nb_d12))

  target_sense = em.objsense == :max ? 'L' : 'G'
  obj_terms = Dict{Int, ExactRational}(j => em.c[j] for j = 1:n if !iszero(em.c[j]))

  for nb_cons in cand_sets
    _vorc_check_deadline(orac.deadline_ns, nothing)
    I_idx = Int[]
    J_idx = Int[]
    V_ex = ExactRational[]
    for (p, idx0) in enumerate(nb_cons)
      con = _get_vipr_con(vb, idx0)
      for (j, aij) in con.coeffs
        if !iszero(aij)
          push!(I_idx, j)
          push!(J_idx, p)
          push!(V_ex, aij)
        end
      end
    end
    AT_nb = sparse(I_idx, J_idx, V_ex, n, length(nb_cons))
    (ok, y_vec) = try
      solve_exact_rectangular_system(AT_nb, em.c)
    catch
      (false, ExactRational[])
    end
    ok || continue

    rat_duals = Dict{Int, ExactRational}()
    for (p, idx0) in enumerate(nb_cons)
      yv = y_vec[p]
      iszero(yv) && continue
      s = _vorc_suitability_sign(yv, _get_vipr_con(vb, idx0).sense)
      ((target_sense == 'G' && s >= 0) || (target_sense == 'L' && s <= 0)) && (rat_duals[idx0] = yv)
    end
    isempty(rat_duals) && continue

    core = _vorc_derive_lin_core(vb, rat_duals, obj_terms, target_sense, bm)
    core === nothing && continue
    (lhs, rhs, terms) = core
    rnd_app = _is_obj_rnd_applicable(em, lhs)
    if pruning_target !== nothing
      eff_rhs = rnd_app ? (target_sense == 'G' ? ceil(rhs) : floor(rhs)) : rhs
      meets = em.objsense == :max ? (eff_rhs <= pruning_target) : (eff_rhs >= pruning_target)
      meets || continue
    end
    return ((target_sense, lhs, rhs, terms, rnd_app), 1, Int64(0))
  end
  return nothing
end

"""
    _exact_projected_farkas(vb, float_farkas, bm; max_support = 2000) -> casc or nothing

Exact repair of a floating-point Farkas ray `float_farkas` by projection. A column `j` whose node
bound map `bm` lacks a lower or an upper bound cannot absorb a residual of either sign, so the
exact combination must cancel it. Rounding the ray (continued fractions, as in the cascade) leaves
tiny exact residuals on such columns, and the greedy elimination of `_vorc_derive_lin_core` can
cycle between columns that share rows (seen on `tr12-30`). Here, for the rounded multipliers
`λ` on the support `S`, the correction `δ` solves the exact system `A[S,F]ᵀ δ = −A[S,F]ᵀ λ` over
the set `F` of such columns, and `λ + δ` goes to `_vorc_derive_lin_core`, which absorbs the
residuals left on doubly bounded columns with bound rows. Three denominators are tried (10^6,
10^12, 10^18). Returns the cascade tuple `((sense, lhs, rhs, terms), level, max_denom)`.
"""
function _exact_projected_farkas(
  vb::VIPRBuilder,
  float_farkas::Dict{Int, Float64},
  bm::Vector{Tuple{Int, Int}};
  max_support::Int = 2000,
)
  S = sort!(Int[k for (k, v) in float_farkas if isfinite(v) && abs(v) > 1e-12])
  (2 <= length(S) <= max_support) || return nothing
  F_set = Set{Int}()
  for idx0 in S, (j, a) in _get_vipr_con(vb, idx0).coeffs
    (!iszero(a) && (bm[j][1] < 0 || bm[j][2] < 0)) && push!(F_set, j)
  end
  F = sort!(collect(F_set))
  length(F) <= max_support || return nothing
  fpos = Dict{Int, Int}(j => t for (t, j) in enumerate(F))
  I_idx = Int[]
  J_idx = Int[]
  V_ex = ExactRational[]
  for (p, idx0) in enumerate(S), (j, a) in _get_vipr_con(vb, idx0).coeffs
    t = get(fpos, j, 0)
    if t > 0 && !iszero(a)
      push!(I_idx, t)
      push!(J_idx, p)
      push!(V_ex, a)
    end
  end
  M = sparse(I_idx, J_idx, V_ex, length(F), length(S))
  empty_target = Dict{Int, ExactRational}()
  for level in (1, 7, length(VORC_CASCADE_DENOMS))
    max_d = VORC_CASCADE_DENOMS[level]
    lam = ExactRational[continued_fraction_rational(float_farkas[k], max_d) for k in S]
    if !isempty(F)
      r = M * lam
      if !all(iszero, r)
        (ok, delta) = try
          solve_exact_rectangular_system(M, -r)
        catch
          (false, ExactRational[])
        end
        ok || continue
        lam = lam .+ delta
      end
    end
    cand = Dict{Int, ExactRational}(S[p] => lam[p] for p in eachindex(S) if !iszero(lam[p]))
    isempty(cand) && continue
    for c in (cand, Dict{Int, ExactRational}(k => -v for (k, v) in cand))
      csense = _vorc_determine_combo_sense(vb, c)
      csense === nothing && continue
      core = _vorc_derive_lin_core(vb, c, empty_target, csense, bm)
      core === nothing && continue
      (lhs, rhs, terms) = core
      if (csense == 'G' && rhs > 0) || (csense == 'L' && rhs < 0)
        return ((csense, lhs, rhs, terms), level, Int64(max_d))
      end
    end
  end
  return nothing
end

function _emit_node_farkas!(
  orac::_VORCOracle,
  farkas::Dict{Int, Float64},
  bm::Vector{Tuple{Int, Int}},
  stats::VORCStats,
)
  vb = orac.vb
  # Source of the ray handed in by the node LP solve (:oracle, :aux_oracle or :fallback)
  src0 = orac.last_lp_src == :fallback ? :fallback : orac.last_farkas_src
  src = src0
  casc = vorc_derive_farkas(vb, farkas; bound_map = bm)
  alt_farkas = nothing
  alt_src = src0
  if casc === nothing && src0 != :aux_oracle
    alt_farkas = _solve_auxiliary_farkas(orac; stats = stats) # may itself defer to the fallback
    alt_src = orac.last_farkas_src
    casc = vorc_derive_farkas(vb, alt_farkas; bound_map = bm)
    src = alt_src
  end
  if casc === nothing && orac.fallback_optimizer !== nothing && alt_src != :fallback
    alt_hi = _solve_auxiliary_farkas(orac; opt_override = orac.fallback_optimizer, stats = stats)
    if !isempty(alt_hi)
      alt_farkas = alt_hi
      alt_src = :fallback
    end
    casc = vorc_derive_farkas(vb, alt_hi; bound_map = bm)
    src = :fallback
  end
  # Exact FLINT solve on the support of a ray: attributed to :exact only if the ray that seeded
  # the support came from the primary oracle, otherwise to :fallback.
  if casc === nothing
    casc = _exact_flint_farkas_fallback(vb, farkas, bm)
    src = src0 == :fallback ? :fallback : :exact
  end
  if casc === nothing && alt_farkas !== nothing
    casc = _exact_flint_farkas_fallback(vb, alt_farkas, bm)
    src = alt_src == :fallback ? :fallback : :exact
  end
  # Exact projection that cancels the residual on columns lacking a bound (same attribution rule)
  if casc === nothing
    casc = _exact_projected_farkas(vb, farkas, bm)
    src = src0 == :fallback ? :fallback : :exact
  end
  if casc === nothing && alt_farkas !== nothing
    casc = _exact_projected_farkas(vb, alt_farkas, bm)
    src = alt_src == :fallback ? :fallback : :exact
  end
  if casc === nothing
    nsupp(f) = count(v -> isfinite(v) && abs(v) > 1e-12, values(f))
    alt_txt = alt_farkas === nothing ? "not solved, the ray was already auxiliary" :
              "support $(nsupp(alt_farkas))"
    error(
      "VORC Farkas cascaded rationalization failed across all levels 10^6..10^18 " *
      "(ray support $(nsupp(farkas)); auxiliary ray: $alt_txt; exact repairs failed)",
    )
  end
  if src == :oracle
    stats.farkas_src_oracle += 1
  elseif src == :aux_oracle
    stats.farkas_src_aux_oracle += 1
  elseif src == :fallback
    stats.farkas_src_fallback += 1
  else
    stats.farkas_src_exact += 1
  end
  ((csense, _, _, terms), level, max_d) = casc
  level == 1 ? (stats.quick_count += 1) : (stats.cascade_count += 1)
  stats.max_cascade_denom = max(stats.max_cascade_denom, max_d)
  stats.num_lin_steps += 1
  return add_lincomb!(vb, csense, terms; name = "d$(length(vb.derivations))")
end

function _try_emit_node_bound!(
  vb::VIPRBuilder,
  primals::Vector{Float64},
  duals::Dict{Int, Float64},
  bm::Vector{Tuple{Int, Int}},
  z_lin_star::ExactRational,
  stats::VORCStats,
  orac::Union{Nothing, _VORCOracle} = nothing;
  allow_integral_unpruned::Bool = false,
)
  em = vb.em
  is_int_norm = _select_branch_var(primals, em.is_integer, _VORC_INT_TOL) === nothing
  ptarget = is_int_norm ? z_lin_star : nothing
  casc = vorc_derive_bound(vb, duals; bound_map = bm, pruning_target = ptarget)

  is_int = if is_int_norm && casc === nothing
    if _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL) !== nothing
      casc = vorc_derive_bound(vb, duals; bound_map = bm, pruning_target = nothing)
      false
    else
      true
    end
  else
    is_int_norm
  end

  from_fallback = orac !== nothing && orac.last_lp_src == :fallback
  used_exact_face = false
  if casc === nothing && orac !== nothing && (is_int || orac.primal_only)
    casc = _exact_flint_bound_fallback(orac, primals, duals, bm, z_lin_star)
    used_exact_face = casc !== nothing
  end

  if casc === nothing
    # An integral LP point the duals cannot prune may be an exact-feasible point that strictly
    # improves the claimed optimum: if so, the claimed optimality is provably false.
    is_int && orac !== nothing && _detect_improving_witness!(orac, primals, z_lin_star)
    if is_int && !allow_integral_unpruned
      error("LP solution is integral at node, but dual bound could not certify z* = $z_lin_star")
    end
    return (false, -1)
  end

  ((tsense, _, rhs, terms, rnd_app), level, max_d) = casc
  level == 1 ? (stats.quick_count += 1) : (stats.cascade_count += 1)
  stats.max_cascade_denom = max(stats.max_cascade_denom, max_d)
  if from_fallback
    stats.bound_src_fallback += 1
  elseif used_exact_face
    stats.bound_src_exact_face += 1
  else
    stats.bound_src_oracle += 1
  end

  lin_idx0 = add_lincomb!(vb, tsense, terms; name = "d$(length(vb.derivations))")
  stats.num_lin_steps += 1
  final_idx0 = lin_idx0
  final_rhs = rhs

  if rnd_app
    new_rhs = tsense == 'G' ? ceil(rhs) : floor(rhs)
    if new_rhs != rhs
      final_idx0 =
        add_cg_round!(vb, tsense, [(lin_idx0, 1 // 1)]; name = "d$(length(vb.derivations))")
      stats.num_rnd_steps += 1
      final_rhs = new_rhs
    end
  end

  pruned = em.objsense == :max ? (final_rhs <= z_lin_star) : (final_rhs >= z_lin_star)
  if pruned
    return (true, final_idx0)
  end
  is_int && orac !== nothing && _detect_improving_witness!(orac, primals, z_lin_star)
  if is_int && !allow_integral_unpruned
    error("LP solution is integral with bound $final_rhs, contradicting target z* = $z_lin_star")
  end
  return (false, final_idx0)
end

# If the (numerically) integral node LP point `primals` can be repaired into an exact-feasible point
# whose objective strictly beats the target, throw `SuboptimalWitnessError`. Uses only the primary
# oracle (plus exact rational algebra) and never certifies anything by itself: the returned point
# is re-audited with `audit_primal` before the error is raised.
function _detect_improving_witness!(
  orac::_VORCOracle,
  primals::Vector{Float64},
  z_lin_star::ExactRational,
)
  em = orac.vb.em
  length(primals) == length(em.c) || return nothing
  all(isfinite, primals) || return nothing
  rep = try
    rationalize_primal(em, primals; lp_optimizer = orac.lp_optimizer)
  catch
    nothing
  end
  (rep === nothing || !rep.audit.is_exact_feasible) && return nothing
  x_new = rep.x_exact
  au = audit_primal(em, x_new)
  au.is_exact_feasible || return nothing
  z_new_lin = au.obj_exact - em.c0
  better = em.objsense == :max ? (z_new_lin > z_lin_star) : (z_new_lin < z_lin_star)
  better || return nothing
  throw(SuboptimalWitnessError(z_lin_star + em.c0, au.obj_exact, x_new))
end

function _emit_unsplit!(
  vb::VIPRBuilder,
  z_lin_star::Union{Nothing, ExactRational},
  left_res::Int,
  left_asm::Int,
  right_res::Int,
  right_asm::Int,
  stats::VORCStats,
)
  em = vb.em
  stats.num_uns_steps += 1
  dname = "d$(length(vb.derivations))"
  if z_lin_star !== nothing
    tsense = em.objsense == :max ? 'L' : 'G'
    return add_unsplit!(
      vb,
      em.c,
      tsense,
      z_lin_star,
      left_res,
      left_asm,
      right_res,
      right_asm;
      name = dname,
    )
  else
    return add_unsplit!(
      vb,
      Dict{Int, ExactRational}(),
      'G',
      one(ExactRational),
      left_res,
      left_asm,
      right_res,
      right_asm;
      name = dname,
    )
  end
end

const _VORC_DFS_STACK_BYTES = 1 << 30  # reserved (virtual) stack; only touched pages are committed

"""
    _run_with_large_stack(f; stack_bytes = $(1 << 30)) -> f()

Run `f` on a sticky task (same OS thread, so solver handles stay valid) with `stack_bytes` of
reserved stack and wait for it. The task's exception is rethrown as is, so callers that match on
its type (`SuboptimalWitnessError`) or message ("VORC time limit reached") keep working.
"""
function _run_with_large_stack(f; stack_bytes::Int = _VORC_DFS_STACK_BYTES)
  t = Task(f, stack_bytes)
  t.sticky = true
  schedule(t)
  try
    return fetch(t)
  catch e
    e isa TaskFailedException && throw(e.task.exception)
    rethrow()
  end
end

# DFS B&B solver with Szeider's assumption-independence backjumping + free DFS pseudocost learning
function _vorc_solve_dfs!(
  orac::_VORCOracle,
  eff::Vector{_EffVarBound},
  z_lin_star::Union{Nothing, ExactRational},
  depth::Int,
  max_nodes::Int,
  strong::Bool,
  pseudocosts::Dict{Int, _PseudocostEntry},
  stats::VORCStats,
  deadline_ns::UInt64 = UInt64(0);
  cached_lp = nothing,
  parent_branch::Union{Nothing, Tuple{Int, Bool, Float64, Float64}} = nothing,
)
  if deadline_ns > UInt64(0) && time_ns() > deadline_ns
    error("VORC time limit reached after $(stats.num_bnb_nodes) nodes at depth $depth")
  end
  vb = orac.vb
  em = vb.em
  stats.num_bnb_nodes += 1
  depth > stats.max_depth && (stats.max_depth = depth)
  if max_nodes > 0 && stats.num_bnb_nodes > max_nodes
    error("VORC node limit ($max_nodes) reached at depth $depth")
  end

  cp_idx = _try_cp_pruning!(vb, eff, z_lin_star, stats)
  cp_idx !== nothing && return cp_idx

  (st, obj_val, primals, mults) =
    cached_lp !== nothing ? cached_lp : _oracle_solve_lp!(orac, stats, deadline_ns, depth)

  # Free pseudocost update from actual child LP solve on synthetic trees (skipped on miplib_scale
  # so degenerate zero-gain pivots do not suppress reliability infeasibility probing).
  miplib_dfs = length(em.lin_rows) >= 150 || stats.num_propagated_bounds > 20
  if strong && !miplib_dfs && parent_branch !== nothing && st == :optimal && isfinite(obj_val)
    (p_var, p_is_down, p_obj, p_span) = parent_branch
    if isfinite(p_obj) && p_span > 1e-9
      pc = get!(pseudocosts, p_var) do
        _PseudocostEntry()
      end
      gain = abs(obj_val - p_obj) / p_span
      if p_is_down
        pc.down_sum += gain
        pc.down_cnt += 1
      else
        pc.up_sum += gain
        pc.up_cnt += 1
      end
    end
  end

  bm = _eff_to_bound_map(eff)
  depth == 0 && _maybe_root_probe!(orac, stats, st, obj_val, mults, bm, z_lin_star)

  if st == :infeasible
    return _emit_node_farkas!(orac, mults, bm, stats)
  end

  can_fallback_lp = orac.fallback_optimizer !== nothing
  if z_lin_star === nothing
    # Infeasibility mode: check for unexpected integral point (re-verify via simplex if approximate oracle stalled)
    if _select_branch_var(primals, em.is_integer, _VORC_INT_TOL) === nothing &&
       _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL) === nothing
      if can_fallback_lp
        (st, obj_val, primals, mults) = _solve_fallback_lp(orac, stats)
        st == :infeasible && return _emit_node_farkas!(orac, mults, bm, stats)
      end
      if _select_branch_var(primals, em.is_integer, _VORC_INT_TOL) === nothing &&
         _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL) === nothing
        error("LP solution at depth $depth is integral, contradicting MIP infeasibility")
      end
    end
  else
    (pruned, pr_idx) = _try_emit_node_bound!(
      vb,
      primals,
      mults,
      bm,
      z_lin_star,
      stats,
      orac;
      allow_integral_unpruned = can_fallback_lp,
    )
    pruned && return pr_idx
    if can_fallback_lp && (
         st == :suboptimal || (
         _select_branch_var(primals, em.is_integer, _VORC_INT_TOL) === nothing &&
         _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL) === nothing)
       )
      (st, obj_val, primals, mults) = _solve_fallback_lp(orac, stats)
      st == :infeasible && return _emit_node_farkas!(orac, mults, bm, stats)
      (pruned_fb, pr_idx_fb) = _try_emit_node_bound!(vb, primals, mults, bm, z_lin_star, stats, orac)
      pruned_fb && return pr_idx_fb
    end
  end

  br = if strong
    _reliability_branch_select!(
      orac,
      primals,
      obj_val,
      pseudocosts,
      stats,
      depth,
      deadline_ns,
      z_lin_star,
    )
  else
    _select_branch_var(primals, em.is_integer, _VORC_INT_TOL)
  end
  br === nothing && (br = _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL))
  br === nothing && error("No fractional integer variable found for branching at depth $depth")

  (bvar, bval) = br
  qval = continued_fraction_rational(bval, 1_000_000)
  split_lo = floor(qval)
  split_hi = split_lo + one(ExactRational)
  f_dn = max(1e-6, bval - Float64(split_lo))
  f_up = max(1e-6, Float64(split_hi) - bval)

  # Left child: x_bvar <= split_lo
  left_asm = add_assumption!(
    vb,
    Dict(bvar => one(ExactRational)),
    'L',
    split_lo;
    name = "d$(length(vb.derivations))",
  )
  stats.num_asm_steps += 1
  saved_b = eff[bvar]
  _apply_branch_eff!(eff, bvar, 'L', split_lo, left_asm)
  _oracle_push_branch!(orac, left_asm)
  left_res = try
    _vorc_solve_dfs!(
      orac,
      eff,
      z_lin_star,
      depth + 1,
      max_nodes,
      strong,
      pseudocosts,
      stats,
      deadline_ns;
      parent_branch = (bvar, true, obj_val, f_dn),
    )
  finally
    _oracle_pop_branch!(orac)
    eff[bvar] = saved_b
  end

  # Szeider backjump optimization: if left derivation doesn't depend on left_asm, skip right subtree!
  if !(left_asm in vb.assumptions[left_res + 1])
    stats.num_backjumps += 1
    return left_res
  end

  # Right child: x_bvar >= split_hi
  right_asm = add_assumption!(
    vb,
    Dict(bvar => one(ExactRational)),
    'G',
    split_hi;
    name = "d$(length(vb.derivations))",
  )
  stats.num_asm_steps += 1
  saved_b2 = eff[bvar]
  _apply_branch_eff!(eff, bvar, 'G', split_hi, right_asm)
  _oracle_push_branch!(orac, right_asm)
  right_res = try
    _vorc_solve_dfs!(
      orac,
      eff,
      z_lin_star,
      depth + 1,
      max_nodes,
      strong,
      pseudocosts,
      stats,
      deadline_ns;
      parent_branch = (bvar, false, obj_val, f_up),
    )
  finally
    _oracle_pop_branch!(orac)
    eff[bvar] = saved_b2
  end

  if !(right_asm in vb.assumptions[right_res + 1])
    stats.num_backjumps += 1
    return right_res
  end

  return _emit_unsplit!(vb, z_lin_star, left_res, left_asm, right_res, right_asm, stats)
end

# Best-First B&B solver with priority queue and cascading UnsplitSlot resolution (vorc/src/bnb.rs)
struct _BranchSpec
  var::Int
  sense::Char
  rhs::ExactRational
  asm_idx0::Int
end

mutable struct _UnsplitSlot
  left_asm::Int
  right_asm::Int
  left_result::Int  # -1 if pending
  right_result::Int # -1 if pending
  parent_slot::Int  # 0 if root
  parent_is_left::Bool
end

struct _BfsNode
  branches::Vector{_BranchSpec}
  primals::Vector{Float64}
  obj_val::Float64
  priority::Float64
  parent_slot::Int
  is_left::Bool
end

function _heap_push!(heap::Vector{_BfsNode}, node::_BfsNode)
  push!(heap, node)
  i = length(heap)
  while i > 1
    p = i >> 1
    heap[p].priority >= heap[i].priority && break
    heap[p], heap[i] = heap[i], heap[p]
    i = p
  end
  return nothing
end

function _heap_pop!(heap::Vector{_BfsNode})
  top = heap[1]
  last_n = pop!(heap)
  if !isempty(heap)
    heap[1] = last_n
    n = length(heap)
    i = 1
    while true
      l = i << 1
      r = l + 1
      best = i
      (l <= n && heap[l].priority > heap[best].priority) && (best = l)
      (r <= n && heap[r].priority > heap[best].priority) && (best = r)
      best == i && break
      heap[i], heap[best] = heap[best], heap[i]
      i = best
    end
  end
  return top
end

function _cascade_unsplit_slots!(
  slots::Vector{_UnsplitSlot},
  slot_id::Int,
  vb::VIPRBuilder,
  z_lin_star::Union{Nothing, ExactRational},
  stats::VORCStats,
)
  cur = slot_id
  while true
    s = slots[cur]
    (s.left_result >= 0 && s.right_result >= 0) || return -1
    uns_idx =
      _emit_unsplit!(vb, z_lin_star, s.left_result, s.left_asm, s.right_result, s.right_asm, stats)
    s.parent_slot == 0 && return uns_idx
    ps = slots[s.parent_slot]
    if s.parent_is_left
      ps.left_result = uns_idx
    else
      ps.right_result = uns_idx
    end
    (ps.left_result >= 0 && ps.right_result >= 0) || return -1
    cur = s.parent_slot
  end
end

function _bfs_eval_node!(
  orac::_VORCOracle,
  eff::Vector{_EffVarBound},
  z_lin_star::Union{Nothing, ExactRational},
  depth::Int,
  max_nodes::Int,
  stats::VORCStats,
  deadline_ns::UInt64 = UInt64(0),
)
  if deadline_ns > UInt64(0) && time_ns() > deadline_ns
    error("VORC time limit reached after $(stats.num_bnb_nodes) nodes at depth $depth")
  end
  vb = orac.vb
  em = vb.em
  stats.num_bnb_nodes += 1
  depth > stats.max_depth && (stats.max_depth = depth)
  if max_nodes > 0 && stats.num_bnb_nodes > max_nodes
    error("VORC node limit ($max_nodes) reached at depth $depth")
  end

  cp_idx = _try_cp_pruning!(vb, eff, z_lin_star, stats)
  cp_idx !== nothing && return (:pruned, cp_idx, Float64[], 0.0)

  (st, obj_val, primals, mults) = _oracle_solve_lp!(orac, stats, deadline_ns, depth)
  bm = _eff_to_bound_map(eff)
  depth == 0 && _maybe_root_probe!(orac, stats, st, obj_val, mults, bm, z_lin_star)
  if st == :infeasible
    return (:pruned, _emit_node_farkas!(orac, mults, bm, stats), Float64[], 0.0)
  end

  can_fallback_lp = orac.fallback_optimizer !== nothing
  if z_lin_star === nothing
    if _select_branch_var(primals, em.is_integer, _VORC_INT_TOL) === nothing &&
       _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL) === nothing
      if can_fallback_lp
        (st, obj_val, primals, mults) = _solve_fallback_lp(orac, stats)
        st == :infeasible &&
          return (:pruned, _emit_node_farkas!(orac, mults, bm, stats), Float64[], 0.0)
      end
      if _select_branch_var(primals, em.is_integer, _VORC_INT_TOL) === nothing &&
         _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL) === nothing
        error("LP solution at depth $depth is integral, contradicting MIP infeasibility")
      end
    end
  else
    (pruned, pr_idx) = _try_emit_node_bound!(
      vb,
      primals,
      mults,
      bm,
      z_lin_star,
      stats,
      orac;
      allow_integral_unpruned = can_fallback_lp,
    )
    pruned && return (:pruned, pr_idx, Float64[], 0.0)
    if can_fallback_lp && (
         st == :suboptimal || (
         _select_branch_var(primals, em.is_integer, _VORC_INT_TOL) === nothing &&
         _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL) === nothing)
       )
      (st, obj_val, primals, mults) = _solve_fallback_lp(orac, stats)
      st == :infeasible &&
        return (:pruned, _emit_node_farkas!(orac, mults, bm, stats), Float64[], 0.0)
      (pruned_fb, pr_idx_fb) = _try_emit_node_bound!(vb, primals, mults, bm, z_lin_star, stats, orac)
      pruned_fb && return (:pruned, pr_idx_fb, Float64[], 0.0)
    end
  end

  return (:branch, -1, primals, obj_val)
end

function _vorc_solve_bestfs!(
  orac::_VORCOracle,
  z_lin_star::Union{Nothing, ExactRational},
  max_nodes::Int,
  strong::Bool,
  stats::VORCStats,
  deadline_ns::UInt64 = UInt64(0),
)
  vb = orac.vb
  em = vb.em
  prio_fn(o::Float64) = em.objsense == :max ? -o : o
  pseudocosts = Dict{Int, _PseudocostEntry}()
  slots = _UnsplitSlot[]
  heap = _BfsNode[]

  root_eff = _init_eff_bounds(vb)
  (r_kind, r_idx, r_prim, r_obj) =
    _bfs_eval_node!(orac, root_eff, z_lin_star, 0, max_nodes, stats, deadline_ns)
  r_kind == :pruned && return r_idx

  function _expand_node!(
    branches::Vector{_BranchSpec},
    primals::Vector{Float64},
    obj_val::Float64,
    parent_slot::Int,
    parent_is_left::Bool,
  )
    for b in branches
      _oracle_push_branch!(orac, b.asm_idx0)
    end
    local res_root = -1
    try
      br = if strong
        _reliability_branch_select!(
          orac,
          primals,
          obj_val,
          pseudocosts,
          stats,
          length(branches),
          deadline_ns,
          z_lin_star,
        )
      else
        _select_branch_var(primals, em.is_integer, _VORC_INT_TOL)
      end
      br === nothing && (br = _select_branch_var(primals, em.is_integer, _VORC_TIGHT_INT_TOL))
      br === nothing &&
        error("No fractional integer variable found in BestFS at depth $(length(branches))")
      (bvar, bval) = br
      qval = continued_fraction_rational(bval, 1_000_000)
      split_lo = floor(qval)
      split_hi = split_lo + one(ExactRational)

      left_asm = add_assumption!(
        vb,
        Dict(bvar => one(ExactRational)),
        'L',
        split_lo;
        name = "d$(length(vb.derivations))",
      )
      stats.num_asm_steps += 1
      right_asm = add_assumption!(
        vb,
        Dict(bvar => one(ExactRational)),
        'G',
        split_hi;
        name = "d$(length(vb.derivations))",
      )
      stats.num_asm_steps += 1

      push!(slots, _UnsplitSlot(left_asm, right_asm, -1, -1, parent_slot, parent_is_left))
      my_slot = length(slots)

      base_eff = _init_eff_bounds(vb)
      for b in branches
        _apply_branch_eff!(base_eff, b.var, b.sense, b.rhs, b.asm_idx0)
      end

      for (is_l, sense_c, rhs_c, asm_c) in
          ((true, 'L', split_lo, left_asm), (false, 'G', split_hi, right_asm))
        child_eff = copy(base_eff)
        _apply_branch_eff!(child_eff, bvar, sense_c, rhs_c, asm_c)
        _oracle_push_branch!(orac, asm_c)
        (ck, cidx, cp, co) = try
          _bfs_eval_node!(
            orac,
            child_eff,
            z_lin_star,
            length(branches) + 1,
            max_nodes,
            stats,
            deadline_ns,
          )
        finally
          _oracle_pop_branch!(orac)
        end
        if ck == :pruned
          is_l ? (slots[my_slot].left_result = cidx) : (slots[my_slot].right_result = cidx)
        else
          cbr = copy(branches)
          push!(cbr, _BranchSpec(bvar, sense_c, rhs_c, asm_c))
          _heap_push!(heap, _BfsNode(cbr, cp, co, prio_fn(co), my_slot, is_l))
        end
      end

      if slots[my_slot].left_result >= 0 && slots[my_slot].right_result >= 0
        res_root = _cascade_unsplit_slots!(slots, my_slot, vb, z_lin_star, stats)
      end
    finally
      for _ = 1:length(branches)
        _oracle_pop_branch!(orac)
      end
    end
    return res_root
  end

  fin = _expand_node!(_BranchSpec[], r_prim, r_obj, 0, true)
  fin >= 0 && return fin

  while !isempty(heap)
    nd = _heap_pop!(heap)
    fin = _expand_node!(nd.branches, nd.primals, nd.obj_val, nd.parent_slot, nd.is_left)
    fin >= 0 && return fin
  end

  error("VORC BestFS queue exhausted before root unsplit completed")
end

# ---------------------------------------------------------------------------
# Certified Root Cutting Planes:
#   Construction A: 2-line Fractional-Shift Chvátal–Gomory Cut (1 lin + 1 rnd)
#   Construction B: 5-line GMI / MIR Split-Disjunction Cut (2 asm + 2 lin + 1 uns)
# ---------------------------------------------------------------------------

const _VORC_CUT_DENOMS = Int64[10_000, 1_000_000, 100_000_000]
const _VORC_MAX_CUT_COEFF = Int128(1_000_000_000_000)
const _VORC_MAX_CUT_NNZ = 250

function _is_compact_cut(lhs::Dict{Int, ExactRational}, rhs::ExactRational)
  length(lhs) <= _VORC_MAX_CUT_NNZ || return false
  (
    abs(numerator(rhs)) <= _VORC_MAX_CUT_COEFF * 1_000 &&
    denominator(rhs) <= _VORC_MAX_CUT_COEFF
  ) || return false
  for (_, c) in lhs
    (abs(numerator(c)) <= _VORC_MAX_CUT_COEFF && denominator(c) <= _VORC_MAX_CUT_COEFF) ||
      return false
  end
  return true
end

# Basis-free active-face basis reconstruction for GPU / first-order / barrier LP oracles (e.g. cuOpt)
# Exploits block triangularity by peeling tight singleton variable-bound rows and applying weighted
# column-pivoted QR only on the compact interior/active structural core (`k_I <= 800`).
function _reconstruct_active_basis_cols(
  vb::VIPRBuilder,
  cref_map::Dict{Int, ConstraintRef},
  virt_cons::Union{Nothing, Dict{Int, _VIPRCon}},
  primals::Vector{Float64},
  duals::Union{Nothing, Dict{Int, Float64}},
)
  em = vb.em
  n = length(em.c)
  length(primals) == n || return nothing

  best_bnd_idx = fill(-1, n)
  best_bnd_slk = fill(Inf, n)
  best_bnd_dual = zeros(Float64, n)
  struct_cands = Tuple{Int, Float64, Float64, Float64}[] # (idx0, weight, slk_abs, -d_abs)

  for idx0 in keys(cref_map)
    con = _get_vorc_con(vb, idx0, virt_cons)
    isempty(con.coeffs) && continue
    act = sum((Float64(aij) * primals[j] for (j, aij) in con.coeffs); init = 0.0)
    rf = Float64(con.rhs)
    rn = 1.0 + abs(rf) + maximum((abs(Float64(aij)) for (_, aij) in con.coeffs); init = 0.0)
    slk =
      con.sense == 'E' ? abs(act - rf) / rn :
      (con.sense == 'G' ? (act - rf) / rn : (rf - act) / rn)
    (con.sense != 'E' && slk > 1e-2) && continue
    slk_abs = abs(slk)
    d_abs = duals === nothing ? 0.0 : abs(get(duals, idx0, 0.0))

    if length(con.coeffs) == 1
      j_only = first(keys(con.coeffs))
      if con.sense == 'E' || slk_abs <= 1e-4 || d_abs > 1e-9
        better =
          best_bnd_idx[j_only] < 0 ||
          (d_abs > best_bnd_dual[j_only] + 1e-9) ||
          (abs(d_abs - best_bnd_dual[j_only]) <= 1e-9 && slk_abs < best_bnd_slk[j_only])
        if better
          best_bnd_idx[j_only] = idx0
          best_bnd_slk[j_only] = slk_abs
          best_bnd_dual[j_only] = d_abs
        end
      end
    else
      if con.sense == 'E' || d_abs > 1e-9 || slk_abs <= 1e-4
        w = if con.sense == 'E'
          200.0
        elseif d_abs > 1e-8 && slk_abs <= 1e-3
          100.0
        elseif slk_abs <= 1e-6
          20.0
        else
          2.0
        end
        push!(struct_cands, (idx0, w, slk_abs, -d_abs))
      end
    end
  end

  m_dual_struct = count(c -> c[2] >= 20.0, struct_cands)
  in_I = falses(n)
  peelable = Int[]
  for j = 1:n
    f0 = primals[j] - floor(primals[j])
    is_frac_int = em.is_integer[j] && (1e-4 < f0 < 1.0 - 1e-4)
    if best_bnd_idx[j] < 0 ||
       is_frac_int ||
       (best_bnd_slk[j] > 1e-6 && best_bnd_dual[j] <= 1e-9)
      in_I[j] = true
    else
      push!(peelable, j)
    end
  end

  cur_I_cnt = count(in_I)
  target_I = min(n, max(cur_I_cnt, m_dual_struct))
  if cur_I_cnt < target_I && !isempty(peelable)
    sort!(peelable; by = j -> (best_bnd_dual[j], -best_bnd_slk[j], j))
    take_p = min(length(peelable), target_I - cur_I_cnt)
    for k = 1:take_p
      in_I[peelable[k]] = true
    end
  end

  I_vars = findall(in_I)
  B_vars = Int[j for j = 1:n if !in_I[j]]
  k_I = length(I_vars)
  k_I > 800 && return nothing
  if k_I == 0
    return (collect(1:n), sort!(Int[best_bnd_idx[j] for j in B_vars]))
  end

  sort!(struct_cands; by = c -> (-c[2], c[3], c[4], c[1]))
  max_s = min(length(struct_cands), 2 * k_I + 200)
  cands_I = Tuple{Int, Float64}[(struct_cands[p][1], struct_cands[p][2]) for p = 1:max_s]
  for j in I_vars
    best_bnd_idx[j] >= 0 && push!(cands_I, (best_bnd_idx[j], 0.25))
  end
  length(cands_I) < k_I && return nothing

  pos_in_I = zeros(Int, n)
  for (r, j) in enumerate(I_vars)
    pos_in_I[j] = r
  end

  m_cand = length(cands_I)
  W_I = zeros(Float64, k_I, m_cand)
  for (p, (idx0, wt)) in enumerate(cands_I)
    con = _get_vorc_con(vb, idx0, virt_cons)
    col_sq = 0.0
    for (j, aij) in con.coeffs
      r = pos_in_I[j]
      if r > 0
        vf = Float64(aij)
        W_I[r, p] = vf
        col_sq += vf * vf
      end
    end
    if col_sq > 0.0
      scale = wt / sqrt(col_sq)
      for r = 1:k_I
        W_I[r, p] *= scale
      end
    end
  end

  qrf = qr(W_I, ColumnNorm())
  (size(qrf.R, 1) >= k_I && abs(qrf.R[k_I, k_I]) > 1e-10) || return nothing
  sel_I = Int[cands_I[qrf.p[t]][1] for t = 1:k_I]
  nb_cons = sort!(vcat(sel_I, Int[best_bnd_idx[j] for j in B_vars]))
  length(nb_cons) == n || return nothing
  return (collect(1:n), nb_cons)
end

function _extract_oracle_basis_lu(
  orac::_VORCOracle,
  virt_cons::Union{Nothing, Dict{Int, _VIPRCon}} = nothing,
  primals::Union{Nothing, Vector{Float64}} = nothing,
  duals::Union{Nothing, Dict{Int, Float64}} = nothing,
)
  vb = orac.vb
  n = length(vb.em.c)
  basic_vars = Int[]
  nb_cons = Int[]
  basis_ok = true
  try
    for j = 1:n
      MOI.get(orac.model, MOI.VariableBasisStatus(), orac.vars[j]) == MOI.BASIC &&
        push!(basic_vars, j)
    end
    for (idx0, cref) in orac.cref_map
      MOI.get(orac.model, MOI.ConstraintBasisStatus(), cref) != MOI.BASIC && push!(nb_cons, idx0)
    end
    sort!(nb_cons)
  catch
    basis_ok = false
    empty!(basic_vars)
    empty!(nb_cons)
  end

  if !basis_ok || isempty(basic_vars) || length(basic_vars) != length(nb_cons)
    primals === nothing && return nothing
    rec = _reconstruct_active_basis_cols(vb, orac.cref_map, virt_cons, primals, duals)
    rec === nothing && return nothing
    (basic_vars, nb_cons) = rec
  end

  kb = length(basic_vars)
  (kb == 0 || kb != length(nb_cons)) && return nothing

  var_to_bpos = zeros(Int, n)
  for (q, j) in enumerate(basic_vars)
    var_to_bpos[j] = q
  end

  I_idx = Int[]
  J_idx = Int[]
  V_val = Float64[]
  V_ex = ExactRational[]
  for (p, idx0) in enumerate(nb_cons)
    con = _get_vorc_con(vb, idx0, virt_cons)
    for (j, aij) in con.coeffs
      q = var_to_bpos[j]
      if q > 0 && !iszero(aij)
        push!(I_idx, q)
        push!(J_idx, p)
        push!(V_val, Float64(aij))
        push!(V_ex, aij)
      end
    end
  end

  AT_B = sparse(I_idx, J_idx, V_val, kb, kb)
  F = lu(AT_B; check = false)
  issuccess(F) || return nothing
  AT_B_ex = kb <= 800 ? sparse(I_idx, J_idx, V_ex, kb, kb) : nothing
  return (F, AT_B_ex, basic_vars, var_to_bpos, nb_cons)
end

function _build_vorc_cg_candidate(
  vb::VIPRBuilder,
  k_var::Int,
  f0::Float64,
  y_float::Dict{Int, Float64},
  primals::Vector{Float64},
  bm::Vector{Tuple{Int, Int}},
  min_efficacy::Float64,
  virt_cons::Union{Nothing, Dict{Int, _VIPRCon}} = nothing;
  exact_y::Union{Nothing, Dict{Int, ExactRational}} = nothing,
)
  em = vb.em
  row_keys = exact_y === nothing ? keys(y_float) : keys(exact_y)
  # Construction A requires zero continuous support on all participating rows
  for idx0 in row_keys
    con = _get_vorc_con(vb, idx0, virt_cons)
    all(j -> em.is_integer[j], keys(con.coeffs)) || return nothing
  end

  tau1 = f0 <= 0.5 ? 1 : -1
  denom_trials = exact_y === nothing ? _VORC_CUT_DENOMS : Int64[0]
  for tau in (tau1, -tau1)
    for max_d in denom_trials
      y_hat = Dict{Int, ExactRational}()
      if exact_y !== nothing
        for (idx0, rq) in exact_y
          r = ExactRational(tau) * rq
          !iszero(r) && (y_hat[idx0] = r)
        end
      else
        for (idx0, val) in y_float
          r = ExactRational(tau) * continued_fraction_rational(val, max_d)
          !iszero(r) && (y_hat[idx0] = r)
        end
      end
      isempty(y_hat) && continue

      d_target = Dict{Int, ExactRational}(k_var => ExactRational(tau))
      lam_init = Dict{Int, ExactRational}()
      ok_row = true

      for (idx0, yi) in y_hat
        con = _get_vorc_con(vb, idx0, virt_cons)
        if con.sense == 'E'
          lam_init[idx0] = yi
        else
          sig = con.sense == 'G' ? Nemo.ZZ(1) : Nemo.ZZ(-1)
          di = Nemo.ZZ(1)
          for (_, aij) in con.coeffs
            di = lcm(di, denominator(aij))
            if di > 1_000_000
              ok_row = false
              break
            end
          end
          ok_row || break
          gp = (ExactRational(sig) * yi) / ExactRational(di)
          mi = floor(gp)
          fi = gp - mi
          scale_m = mi * ExactRational(sig * di)
          if !iszero(scale_m)
            for (j, aij) in con.coeffs
              nv = get(d_target, j, zero(ExactRational)) - scale_m * aij
              iszero(nv) ? delete!(d_target, j) : (d_target[j] = nv)
            end
          end
          if !iszero(fi)
            lam_init[idx0] = fi * ExactRational(di * sig)
          end
        end
      end

      (!ok_row || isempty(d_target) || isempty(lam_init)) && continue
      _is_obj_rnd_applicable(em, d_target) || continue

      # GCD Strengthening: divide integer target LHS and multipliers by g = gcd(|d_j|) >= 1 before {rnd}
      g_lhs = Nemo.ZZ(0)
      for (_, cj) in d_target
        g_lhs = gcd(g_lhs, abs(numerator(cj)))
        g_lhs == 1 && break
      end
      if g_lhs > 1
        g_rat = ExactRational(g_lhs)
        for j in collect(keys(d_target))
          d_target[j] /= g_rat
        end
        for idx0 in collect(keys(lam_init))
          lam_init[idx0] /= g_rat
        end
      end

      core = _vorc_derive_lin_core(vb, lam_init, d_target, 'G', bm; virt_cons = virt_cons)
      core === nothing && continue
      (lhs_c, rhs_lin, terms_c) = core
      rhs_rnd = ceil(rhs_lin)
      rhs_rnd > rhs_lin || continue
      _is_compact_cut(lhs_c, rhs_rnd) || continue

      act_x = sum((Float64(cj) * primals[j] for (j, cj) in lhs_c); init = 0.0)
      viol = Float64(rhs_rnd) - act_x
      # Scale-invariant fractional violation check with mild sparsity preference
      score = viol / (1.0 + 0.08 * sqrt(length(lhs_c)))
      if viol >= min_efficacy
        return (score, :cg, lhs_c, rhs_rnd, terms_c, nothing)
      end
    end
  end
  return nothing
end

function _build_vorc_gmi_candidate(
  vb::VIPRBuilder,
  k_var::Int,
  y_float::Dict{Int, Float64},
  primals::Vector{Float64},
  bm::Vector{Tuple{Int, Int}},
  min_efficacy::Float64,
  virt_cons::Union{Nothing, Dict{Int, _VIPRCon}} = nothing;
  exact_y::Union{Nothing, Dict{Int, ExactRational}} = nothing,
)
  em = vb.em
  target_ek = Dict{Int, ExactRational}(k_var => one(ExactRational))
  denom_trials = exact_y === nothing ? _VORC_CUT_DENOMS : Int64[0]

  for max_d in denom_trials
    y_hat = if exact_y !== nothing
      copy(exact_y)
    else
      yh = Dict{Int, ExactRational}()
      for (idx0, val) in y_float
        r = continued_fraction_rational(val, max_d)
        !iszero(r) && (yh[idx0] = r)
      end
      yh
    end
    isempty(y_hat) && continue

    sum_a = Dict{Int, ExactRational}()
    beta = zero(ExactRational)
    for (idx0, yi) in y_hat
      con = _get_vorc_con(vb, idx0, virt_cons)
      for (j, aij) in con.coeffs
        nv = get(sum_a, j, zero(ExactRational)) + yi * aij
        iszero(nv) ? delete!(sum_a, j) : (sum_a[j] = nv)
      end
      beta += yi * con.rhs
    end

    # Free-variable elimination for variables lacking any bound row
    elim_ok = true
    for _rnd = 1:30
      unbnd_j = 0
      for j in union(keys(sum_a), keys(target_ek))
        def_j = get(target_ek, j, zero(ExactRational)) - get(sum_a, j, zero(ExactRational))
        iszero(def_j) && continue
        (lb_i, ub_i) = bm[j]
        if lb_i < 0 && ub_i < 0
          unbnd_j = j
          break
        end
      end
      unbnd_j == 0 && break
      def_j =
        get(target_ek, unbnd_j, zero(ExactRational)) - get(sum_a, unbnd_j, zero(ExactRational))
      best_idx = -1
      best_aij = zero(ExactRational)
      best_w = NEG_INF
      for (idx0, yi) in y_hat
        con = _get_vorc_con(vb, idx0, virt_cons)
        aij = get(con.coeffs, unbnd_j, zero(ExactRational))
        if !iszero(aij) && abs(yi * aij) > best_w
          best_w = abs(yi * aij)
          best_idx = idx0
          best_aij = aij
        end
      end
      if best_idx < 0
        elim_ok = false
        break
      end
      adj = def_j / best_aij
      con = _get_vorc_con(vb, best_idx, virt_cons)
      for (v, cv) in con.coeffs
        nv = get(sum_a, v, zero(ExactRational)) + adj * cv
        iszero(nv) ? delete!(sum_a, v) : (sum_a[v] = nv)
      end
      beta += adj * con.rhs
      ny = get(y_hat, best_idx, zero(ExactRational)) + adj
      iszero(ny) ? delete!(y_hat, best_idx) : (y_hat[best_idx] = ny)
    end
    elim_ok || continue

    # Absorb remaining rationalization residuals into closest available bound slack (Neumaier & Shcherbina Sec. 8)
    rep_ok = true
    for j in collect(union(keys(sum_a), keys(target_ek)))
      def_j = get(target_ek, j, zero(ExactRational)) - get(sum_a, j, zero(ExactRational))
      iszero(def_j) && continue
      (lb_i, ub_i) = bm[j]
      bnd_idx = if lb_i >= 0 && ub_i >= 0
        dl = abs(primals[j] - Float64(_get_vorc_con(vb, lb_i, virt_cons).rhs))
        du = abs(primals[j] - Float64(_get_vorc_con(vb, ub_i, virt_cons).rhs))
        dl <= du ? lb_i : ub_i
      elseif lb_i >= 0
        lb_i
      elseif ub_i >= 0
        ub_i
      else
        -1
      end
      if bnd_idx < 0
        rep_ok = false
        break
      end
      ny = get(y_hat, bnd_idx, zero(ExactRational)) + def_j
      iszero(ny) ? delete!(y_hat, bnd_idx) : (y_hat[bnd_idx] = ny)
      nv = get(sum_a, j, zero(ExactRational)) + def_j
      iszero(nv) ? delete!(sum_a, j) : (sum_a[j] = nv)
      beta += def_j * _get_vorc_con(vb, bnd_idx, virt_cons).rhs
    end
    (rep_ok && sum_a == target_ek) || continue

    f0_q = beta - floor(beta)
    (f0_q <= ExactRational(1, 100_000) || f0_q >= ExactRational(99_999, 100_000)) && continue

    d_split = Dict{Int, ExactRational}(k_var => one(ExactRational))
    beta_tilde = beta
    eq_mults = Tuple{Int, ExactRational}[]
    npos_rows = Tuple{Int, ExactRational, Int}[]
    nneg_rows = Tuple{Int, ExactRational, Int}[]

    for idx0 in sort!(collect(keys(y_hat)))
      yi = y_hat[idx0]
      iszero(yi) && continue
      con = _get_vorc_con(vb, idx0, virt_cons)
      if con.sense == 'E'
        push!(eq_mults, (idx0, yi))
      else
        sig = con.sense == 'G' ? 1 : -1
        gam = -ExactRational(sig) * yi
        is_int_row =
          denominator(con.rhs) == 1 &&
          all(kv -> em.is_integer[kv[1]] && denominator(kv[2]) == 1, con.coeffs)
        ni = is_int_row ? floor(gam + (one(ExactRational) - f0_q)) : zero(ExactRational)
        if !iszero(ni)
          n_sig = ni * ExactRational(sig)
          for (j, aij) in con.coeffs
            nv = get(d_split, j, zero(ExactRational)) + n_sig * aij
            iszero(nv) ? delete!(d_split, j) : (d_split[j] = nv)
          end
          beta_tilde += n_sig * con.rhs
        end
        gam_tilde = gam - ni
        if gam_tilde > zero(ExactRational)
          push!(npos_rows, (idx0, gam_tilde, sig))
        elseif gam_tilde < zero(ExactRational)
          push!(nneg_rows, (idx0, -gam_tilde, sig))
        end
      end
    end

    (isempty(d_split) || (isempty(npos_rows) && isempty(nneg_rows))) && continue
    _is_obj_rnd_applicable(em, d_split) || continue

    pi0 = floor(beta_tilde)
    f_tilde = beta_tilde - pi0
    one_minus_f = one(ExactRational) - f_tilde
    (f_tilde <= 0 || one_minus_f <= 0) && continue

    a_gmi = Dict{Int, ExactRational}()
    b_gmi = one(ExactRational)
    for (idx0, gt, sig) in npos_rows
      con = _get_vorc_con(vb, idx0, virt_cons)
      w = (gt / f_tilde) * ExactRational(sig)
      for (j, aij) in con.coeffs
        nv = get(a_gmi, j, zero(ExactRational)) + w * aij
        iszero(nv) ? delete!(a_gmi, j) : (a_gmi[j] = nv)
      end
      b_gmi += w * con.rhs
    end
    for (idx0, gt_abs, sig) in nneg_rows
      con = _get_vorc_con(vb, idx0, virt_cons)
      w = (gt_abs / one_minus_f) * ExactRational(sig)
      for (j, aij) in con.coeffs
        nv = get(a_gmi, j, zero(ExactRational)) + w * aij
        iszero(nv) ? delete!(a_gmi, j) : (a_gmi[j] = nv)
      end
      b_gmi += w * con.rhs
    end
    isempty(a_gmi) && continue
    _is_compact_cut(a_gmi, b_gmi) || continue

    act_x = sum((Float64(cj) * primals[j] for (j, cj) in a_gmi); init = 0.0)
    viol = Float64(b_gmi) - act_x
    nrm = max(1.0, sqrt(sum((Float64(cj)^2 for (_, cj) in a_gmi); init = 0.0)))
    euclid_viol = viol / nrm
    split_bal = min(Float64(f_tilde), Float64(one_minus_f))
    # Canonical GMI slack-space RHS is normalized to 1, so `viol` (~1.0) is scale-invariant
    score = (viol * (0.5 + split_bal)) / (1.0 + 0.08 * sqrt(length(a_gmi)))
    if viol >= min_efficacy && euclid_viol >= 1e-3
      recipe = (d_split, pi0, f_tilde, one_minus_f, eq_mults, npos_rows, nneg_rows)
      return (score, :gmi, a_gmi, b_gmi, Tuple{Int, ExactRational}[], recipe)
    end
  end
  return nothing
end

function _referenced_indices_of_cut(cand)
  (_, kind, _, _, terms_cg, recipe) = cand
  refs = Int[]
  if kind == :cg
    for (ci, _) in terms_cg
      push!(refs, ci)
    end
  else
    (_, _, _, _, eq_mults, npos_rows, nneg_rows) = recipe
    for (ci, _) in eq_mults
      push!(refs, ci)
    end
    for (ci, _, _) in npos_rows
      push!(refs, ci)
    end
    for (ci, _, _) in nneg_rows
      push!(refs, ci)
    end
  end
  return refs
end

function _remap_cut_candidate(cand, idx_remap::Dict{Int, Int})
  (sc, kind, lhs_cut, rhs_cut, terms_cg, recipe) = cand
  mp(ci::Int) = get(idx_remap, ci, ci)
  if kind == :cg
    merged = Dict{Int, ExactRational}()
    for (ci, mv) in terms_cg
      rci = mp(ci)
      nv = get(merged, rci, zero(ExactRational)) + mv
      iszero(nv) ? delete!(merged, rci) : (merged[rci] = nv)
    end
    new_terms = Tuple{Int, ExactRational}[(ci, merged[ci]) for ci in sort!(collect(keys(merged)))]
    return (sc, :cg, lhs_cut, rhs_cut, new_terms, nothing)
  else
    (d_split, pi0, f_tilde, one_minus_f, eq_mults, npos_rows, nneg_rows) = recipe
    new_eq = Tuple{Int, ExactRational}[(mp(ci), v) for (ci, v) in eq_mults]
    new_np = Tuple{Int, ExactRational, Int}[(mp(ci), v, s) for (ci, v, s) in npos_rows]
    new_nn = Tuple{Int, ExactRational, Int}[(mp(ci), v, s) for (ci, v, s) in nneg_rows]
    new_rec = (d_split, pi0, f_tilde, one_minus_f, new_eq, new_np, new_nn)
    return (sc, :gmi, lhs_cut, rhs_cut, Tuple{Int, ExactRational}[], new_rec)
  end
end

function _emit_vorc_cut_candidate!(
  orac::_VORCOracle,
  cand,
  stats::VORCStats;
  existing_cref::Union{Nothing, ConstraintRef} = nothing,
)
  vb = orac.vb
  (_, kind, lhs_cut, rhs_cut, terms_cg, recipe) = cand
  if kind == :cg
    lin_idx0 = add_lincomb!(vb, 'G', terms_cg; name = "d$(length(vb.derivations))")
    stats.num_lin_steps += 1
    rnd_idx0 = add_cg_round!(vb, 'G', [(lin_idx0, 1 // 1)]; name = "d$(length(vb.derivations))")
    stats.num_rnd_steps += 1
    stats.num_cg_cuts += 1
    if existing_cref !== nothing
      orac.cref_map[rnd_idx0] = existing_cref
    else
      _oracle_add_permanent_con!(orac, rnd_idx0)
    end
    return rnd_idx0
  else
    (d_split, pi0, f_tilde, one_minus_f, eq_mults, npos_rows, nneg_rows) = recipe
    denom_prod = f_tilde * one_minus_f

    # 1. Left branch assumption: d'x <= pi0 ('L')
    asm1 = add_assumption!(vb, d_split, 'L', pi0; name = "d$(length(vb.derivations))")
    stats.num_asm_steps += 1

    # 2. Left branch linear combination
    b1 = Dict{Int, ExactRational}(asm1 => -one(ExactRational) / f_tilde)
    for (idx0, yi) in eq_mults
      nv = get(b1, idx0, zero(ExactRational)) + (yi / f_tilde)
      iszero(nv) ? delete!(b1, idx0) : (b1[idx0] = nv)
    end
    for (idx0, gt_abs, sig) in nneg_rows
      nv = get(b1, idx0, zero(ExactRational)) + (gt_abs / denom_prod) * ExactRational(sig)
      iszero(nv) ? delete!(b1, idx0) : (b1[idx0] = nv)
    end
    t1 = Tuple{Int, ExactRational}[(ci, b1[ci]) for ci in sort!(collect(keys(b1)))]
    lin1 = add_lincomb!(vb, 'G', t1; name = "d$(length(vb.derivations))")
    stats.num_lin_steps += 1

    # 3. Right branch assumption: d'x >= pi0 + 1 ('G')
    asm2 = add_assumption!(
      vb,
      d_split,
      'G',
      pi0 + one(ExactRational);
      name = "d$(length(vb.derivations))",
    )
    stats.num_asm_steps += 1

    # 4. Right branch linear combination
    b2 = Dict{Int, ExactRational}(asm2 => one(ExactRational) / one_minus_f)
    for (idx0, yi) in eq_mults
      nv = get(b2, idx0, zero(ExactRational)) - (yi / one_minus_f)
      iszero(nv) ? delete!(b2, idx0) : (b2[idx0] = nv)
    end
    for (idx0, gt, sig) in npos_rows
      nv = get(b2, idx0, zero(ExactRational)) + (gt / denom_prod) * ExactRational(sig)
      iszero(nv) ? delete!(b2, idx0) : (b2[idx0] = nv)
    end
    t2 = Tuple{Int, ExactRational}[(ci, b2[ci]) for ci in sort!(collect(keys(b2)))]
    lin2 = add_lincomb!(vb, 'G', t2; name = "d$(length(vb.derivations))")
    stats.num_lin_steps += 1

    # 5. Unsplit discharging both assumptions into globally valid GMI cut
    uns_idx = add_unsplit!(
      vb,
      lhs_cut,
      'G',
      rhs_cut,
      lin1,
      asm1,
      lin2,
      asm2;
      name = "d$(length(vb.derivations))",
    )
    stats.num_uns_steps += 1
    stats.num_gmi_cuts += 1
    if existing_cref !== nothing
      orac.cref_map[uns_idx] = existing_cref
    else
      _oracle_add_permanent_con!(orac, uns_idx)
    end
    return uns_idx
  end
end

"""
    vorc_generate_root_cuts!(
      orac::_VORCOracle;
      z_lin_star = nothing,
      cut_rounds::Int = 5,
      cut_mode::Symbol = :auto,
      max_cuts_per_round::Int = 15,
      min_cut_efficacy::Float64 = 0.08,
      active_cuts_only::Bool = true,
      stats::VORCStats = VORCStats(),
    ) -> Int

Generate certified root cutting planes inside `orac.vb` and append them permanently to `orac`:
- `:cg` uses 2-line GCD-strengthened fractional-shift Chvátal–Gomory derivations (`1 lin + 1 rnd`).
- `:gmi` uses 5-line GMI split-disjunction derivations (`2 asm + 2 lin + 1 uns`), supporting
  continuous variables without weakening via box bounds.
- `:auto` prefers `:cg` when pure-integer and falls back to `:gmi` whenever continuous variables appear.
- When `active_cuts_only = true` (default), cuts are first separated tentatively in the LP oracle
  across all rounds, and only the cuts that are active/binding (`dual != 0`) at the final post-cut
  root LP optimum—plus their DAG ancestors—are emitted into `VIPRBuilder`, eliminating dead-cut bloat.
"""
function _vorc_generate_root_cuts_core!(
  orac::_VORCOracle;
  z_lin_star::Union{Nothing, ExactRational} = nothing,
  cut_rounds::Int = 5,
  cut_mode::Symbol = :auto,
  max_cuts_per_round::Int = 15,
  max_gmi_cuts::Int = 25,
  min_cut_efficacy::Float64 = 0.08,
  active_cuts_only::Bool = true,
  deadline_ns::UInt64 = UInt64(0),
  cut_time_budget_sec::Float64 = 15.0,
  stats::VORCStats = VORCStats(),
  initial_lp = nothing,
)
  cut_mode in (:auto, :cg, :gmi) ||
    throw(ArgumentError("cut_mode must be :auto, :cg, or :gmi, got $cut_mode"))
  cut_rounds <= 0 && return (0, initial_lp)

  vb = orac.vb
  em = vb.em
  n_pre = length(vb.base_cons) + length(vb.derivations)
  virt_cons = Dict{Int, _VIPRCon}()
  tentative = Vector{Tuple{Int, ConstraintRef, Any}}() # (virt_idx, cref, cand)
  gmi_tent_cnt = 0
  gmi_rounds_used = 0
  cut_deadline_ns = if cut_time_budget_sec > 0.0
    t_cap = time_ns() + round(UInt64, cut_time_budget_sec * 1e9)
    deadline_ns > UInt64(0) ? min(deadline_ns, t_cap) : t_cap
  else
    deadline_ns
  end

  initial_lp_obj = NaN
  prev_lp_obj = em.objsense == :max ? Inf : -Inf
  last_solved_lp = initial_lp

  for rnd = 1:cut_rounds
    (cut_deadline_ns > UInt64(0) && time_ns() > cut_deadline_ns) && break
    (st, lp_obj, primals, mults_rnd) =
      (rnd == 1 && initial_lp !== nothing) ? initial_lp :
      _oracle_solve_lp!(orac, stats, deadline_ns, 0)
    last_solved_lp = (st, lp_obj, primals, mults_rnd)
    st == :infeasible && break
    isnan(initial_lp_obj) && (initial_lp_obj = lp_obj)

    # Stop early if root LP bound already meets target optimum z_lin_star
    if z_lin_star !== nothing
      z_f = Float64(z_lin_star)
      obj_dict = Dict{Int, ExactRational}(j => em.c[j] for j = 1:length(em.c) if !iszero(em.c[j]))
      rnd_obj = _is_obj_rnd_applicable(em, obj_dict)
      meets = if em.objsense == :max
        (rnd_obj ? floor(lp_obj + 1e-7) : lp_obj) <= z_f + 1e-7
      else
        (rnd_obj ? ceil(lp_obj - 1e-7) : lp_obj) >= z_f - 1e-7
      end
      meets && break
    end

    if rnd >= 3
      imp = em.objsense == :max ? (prev_lp_obj - lp_obj) : (lp_obj - prev_lp_obj)
      imp < 1e-4 * max(1.0, abs(lp_obj)) && break
    end
    prev_lp_obj = lp_obj

    bas = _extract_oracle_basis_lu(orac, virt_cons, primals, mults_rnd)
    bas === nothing && break
    (F, AT_B_ex, basic_vars, var_to_bpos, nb_cons) = bas
    kb = length(basic_vars)
    bm = _eff_to_bound_map(_init_eff_bounds(vb))

    frac_vars = Tuple{Int, Int, Float64}[]
    for j in em.int_vars
      pos_j = var_to_bpos[j]
      pos_j > 0 || continue
      f0 = primals[j] - floor(primals[j])
      if 1e-4 < f0 < 1.0 - 1e-4
        push!(frac_vars, (j, pos_j, f0))
      end
    end
    isempty(frac_vars) && break
    sort!(frac_vars; by = x -> (!iszero(em.c[x[1]]) ? 0 : 1, abs(x[3] - 0.5)))
    length(frac_vars) > 80 && resize!(frac_vars, 80)

    allow_gmi_round = gmi_rounds_used == 0
    cands = Any[]
    seen_lhs = Set{Tuple{Dict{Int, ExactRational}, ExactRational}}()
    rhs_e = zeros(Float64, kb)
    for (k_var, pos_k, f0) in frac_vars
      (cut_deadline_ns > UInt64(0) && time_ns() > cut_deadline_ns) && break
      fill!(rhs_e, 0.0)
      rhs_e[pos_k] = 1.0
      y_vec = F \ rhs_e
      y_float = Dict{Int, Float64}()
      for (p, idx0) in enumerate(nb_cons)
        v = y_vec[p]
        (isfinite(v) && abs(v) > 1e-13) && (y_float[idx0] = v)
      end
      (isempty(y_float) || length(y_float) > 1_500) && continue

      can_try_gmi = allow_gmi_round && gmi_tent_cnt < max_gmi_cuts
      cand = if cut_mode == :cg
        _build_vorc_cg_candidate(vb, k_var, f0, y_float, primals, bm, min_cut_efficacy, virt_cons)
      elseif cut_mode == :gmi
        can_try_gmi ?
        _build_vorc_gmi_candidate(vb, k_var, y_float, primals, bm, min_cut_efficacy, virt_cons) :
        nothing
      else
        c_cg = _build_vorc_cg_candidate(
          vb,
          k_var,
          f0,
          y_float,
          primals,
          bm,
          min_cut_efficacy,
          virt_cons,
        )
        c_cg !== nothing ? c_cg :
        (
          can_try_gmi ?
          _build_vorc_gmi_candidate(vb, k_var, y_float, primals, bm, min_cut_efficacy, virt_cons) : nothing
        )
      end

      # FLINT exact basis tableau row fallback whenever continued-fraction rationalization fails
      if cand === nothing && AT_B_ex !== nothing
        y_ex_dict = try
          rhs_q = zeros(ExactRational, kb)
          rhs_q[pos_k] = one(ExactRational)
          yq_vec = solve_exact_linear_system(AT_B_ex, rhs_q)
          d_ex = Dict{Int, ExactRational}()
          for (p, idx0) in enumerate(nb_cons)
            !iszero(yq_vec[p]) && (d_ex[idx0] = yq_vec[p])
          end
          d_ex
        catch
          nothing
        end
        if y_ex_dict !== nothing && !isempty(y_ex_dict)
          cand = if cut_mode == :cg
            _build_vorc_cg_candidate(
              vb,
              k_var,
              f0,
              y_float,
              primals,
              bm,
              min_cut_efficacy,
              virt_cons;
              exact_y = y_ex_dict,
            )
          elseif cut_mode == :gmi
            can_try_gmi ?
            _build_vorc_gmi_candidate(
              vb,
              k_var,
              y_float,
              primals,
              bm,
              min_cut_efficacy,
              virt_cons;
              exact_y = y_ex_dict,
            ) : nothing
          else
            c_cg_ex = _build_vorc_cg_candidate(
              vb,
              k_var,
              f0,
              y_float,
              primals,
              bm,
              min_cut_efficacy,
              virt_cons;
              exact_y = y_ex_dict,
            )
            c_cg_ex !== nothing ? c_cg_ex :
            (
              can_try_gmi ?
              _build_vorc_gmi_candidate(
                vb,
                k_var,
                y_float,
                primals,
                bm,
                min_cut_efficacy,
                virt_cons;
                exact_y = y_ex_dict,
              ) : nothing
            )
          end
        end
      end
      if cand !== nothing
        sig_key = (cand[3], cand[4])
        if !(sig_key in seen_lhs)
          push!(seen_lhs, sig_key)
          push!(cands, cand)
        end
      end
    end

    isempty(cands) && break
    sort!(cands; by = c -> c[1], rev = true)
    taken_this_round = 0
    gmi_added_this_round = 0
    for cand in cands
      taken_this_round >= max_cuts_per_round && break
      if cand[2] == :gmi
        gmi_tent_cnt >= max_gmi_cuts && continue
        gmi_tent_cnt += 1
        gmi_added_this_round += 1
      end
      taken_this_round += 1
      virt_idx = n_pre + length(tentative)
      vcon = _VIPRCon("_tent_$virt_idx", 'G', cand[4], cand[3])
      virt_cons[virt_idx] = vcon
      cref = _add_explicit_vipr_con!(orac.model, orac.vars, vcon)
      orac.cref_map[virt_idx] = cref
      push!(tentative, (virt_idx, cref, cand))
    end
    taken_this_round == 0 && break
    # Keep GMI cuts strictly rank-1 (over original rows) once a round of GMI cuts is separated
    gmi_added_this_round > 0 && (gmi_rounds_used += 1)
  end

  isempty(tentative) && return (0, last_solved_lp)

  # Determine active/binding cuts at final post-cut root LP
  T_cnt = length(tentative)
  keep = trues(T_cnt)
  post_lp = nothing
  if active_cuts_only
    fill!(keep, false)
    (st_end, end_lp_obj, end_primals, end_mults) = _oracle_solve_lp!(orac, stats, deadline_ns, 0)
    post_lp = (st_end, end_lp_obj, end_primals, end_mults)
    if st_end == :infeasible
      for t = 1:T_cnt
        v_idx = tentative[t][1]
        abs(get(end_mults, v_idx, 0.0)) > 1e-10 && (keep[t] = true)
      end
      !any(keep) && fill!(keep, true)
    elseif vb.rtp_infeasible
      # On infeasibility proofs (`RTP infeas`), only keep root cuts if they prove root LP infeasibility;
      # otherwise cuts separated along a dummy objective perturb the dual simplex basis without bound pruning.
      fill!(keep, false)
    else
      zero_obj = all(iszero, em.c)
      for t = 1:T_cnt
        (v_idx, cref, _) = tentative[t]
        is_act = if zero_obj
          try
            MOI.get(orac.model, MOI.ConstraintBasisStatus(), cref) != MOI.BASIC
          catch
            if length(end_primals) == length(em.c)
              vcon = virt_cons[v_idx]
              act_v = sum((Float64(cj) * end_primals[j] for (j, cj) in vcon.coeffs); init = 0.0)
              rf_v = Float64(vcon.rhs)
              abs(act_v - rf_v) <= 1e-5 * (1.0 + abs(rf_v))
            else
              true
            end
          end
        else
          abs(get(end_mults, v_idx, 0.0)) > 1e-9
        end
        is_act && (keep[t] = true)
      end

      # Only drop dense cut batches (`mean_nnz > 40`) when they close `< 5%` of root gap (preventing
      # dense multi-knapsack byte/LP bloat), while keeping all sparse active CG/GMI cuts that strictly
      # move the root LP bound!
      if any(keep) && !isnan(initial_lp_obj) && z_lin_star !== nothing && !zero_obj
        init_gap = abs(Float64(z_lin_star) - initial_lp_obj)
        imp = em.objsense == :max ? (initial_lp_obj - end_lp_obj) : (end_lp_obj - initial_lp_obj)
        act_nnz = 0
        act_cnt = 0
        for t = 1:T_cnt
          if keep[t]
            act_nnz += length(tentative[t][3][3])
            act_cnt += 1
          end
        end
        mean_nnz = act_cnt > 0 ? (act_nnz / act_cnt) : 0.0
        noise_tol = 1e-5 * max(1.0, abs(initial_lp_obj))
        is_dense_batch = mean_nnz >= 12.0 && mean_nnz > 0.25 * length(em.c)
        heavily_propagated = stats.num_propagated_bounds > 50
        if imp <= noise_tol ||
           (is_dense_batch && init_gap > 1e-6 && imp < 0.12 * init_gap) ||
           (heavily_propagated && init_gap > 1e-6 && imp < 0.05 * init_gap)
          fill!(keep, false)
        end
      end
    end

    # Backward DAG closure: keep any ancestor tentative cut referenced by an active cut
    for t = T_cnt:-1:1
      keep[t] || continue
      for ref_i in _referenced_indices_of_cut(tentative[t][3])
        if ref_i >= n_pre
          anc_t = ref_i - n_pre + 1
          (1 <= anc_t <= T_cnt) && (keep[anc_t] = true)
        end
      end
    end
  end

  # Delete ONLY inactive tentative cuts (basic slacks!) from orac.model to preserve warm optimal basis,
  # and remap kept active ConstraintRefs in-place to their emitted VIPR derivation indices!
  for t = 1:T_cnt
    (v_idx, cref, _) = tentative[t]
    delete!(orac.cref_map, v_idx)
    if !keep[t]
      delete(orac.model, cref)
    end
  end

  idx_remap = Dict{Int, Int}()
  total_emitted = 0
  for t = 1:T_cnt
    keep[t] || continue
    (v_idx, cref, cand) = tentative[t]
    remapped_cand = _remap_cut_candidate(cand, idx_remap)
    real_idx0 = _emit_vorc_cut_candidate!(orac, remapped_cand, stats; existing_cref = cref)
    idx_remap[v_idx] = real_idx0
    total_emitted += 1
  end

  # Remap dual keys in post_lp if all tentative cuts were kept so depth-0 DFS reuses post_lp in 0 LP solves
  cached_out = nothing
  if post_lp !== nothing && all(keep)
    (st_e, obj_e, prim_e, mults_e) = post_lp
    remapped_mults = Dict{Int, Float64}()
    for (k_i, v_m) in mults_e
      remapped_mults[get(idx_remap, k_i, k_i)] = v_m
    end
    cached_out = (st_e, obj_e, prim_e, remapped_mults)
  end

  return (total_emitted, cached_out)
end

function vorc_generate_root_cuts!(
  orac::_VORCOracle;
  z_lin_star::Union{Nothing, ExactRational} = nothing,
  cut_rounds::Int = 5,
  cut_mode::Symbol = :auto,
  max_cuts_per_round::Int = 15,
  max_gmi_cuts::Int = 25,
  min_cut_efficacy::Float64 = 0.08,
  active_cuts_only::Bool = true,
  deadline_ns::UInt64 = UInt64(0),
  cut_time_budget_sec::Float64 = 15.0,
  stats::VORCStats = VORCStats(),
)
  (emitted, _) = _vorc_generate_root_cuts_core!(
    orac;
    z_lin_star = z_lin_star,
    cut_rounds = cut_rounds,
    cut_mode = cut_mode,
    max_cuts_per_round = max_cuts_per_round,
    max_gmi_cuts = max_gmi_cuts,
    min_cut_efficacy = min_cut_efficacy,
    active_cuts_only = active_cuts_only,
    deadline_ns = deadline_ns,
    cut_time_budget_sec = cut_time_budget_sec,
    stats = stats,
  )
  return emitted
end

# Solver parameters equivalent to `MOI.RelativeGapTolerance` / `MOI.AbsoluteGapTolerance`, keyed by
# `MOI.SolverName`, for wrappers that reject the MOI attributes. COPT.jl does: without this, a requested
# gap of 0 was silently replaced by COPT's default RelGap of 1e-4.
const _RAW_GAP_PARAMS = Dict{String, NamedTuple{(:rel, :abs), Tuple{String, String}}}(
  "COPT" => (rel = "RelGap", abs = "AbsGap"),
)

"""
    _set_mip_gap!(mip, kind::Symbol, value) -> Symbol

Set the relative (`kind = :rel`) or absolute (`:abs`) MIP gap of the oracle model `mip`: first as the MOI
attribute, then, if the wrapper rejects it, as the solver parameter listed in `_RAW_GAP_PARAMS`. Returns
`:moi` or `:raw` for the route that was applied, or `:none` (with a warning) if the solver keeps its
default.
"""
function _set_mip_gap!(mip, kind::Symbol, value::Float64)
  attr = kind === :rel ? MOI.RelativeGapTolerance() : MOI.AbsoluteGapTolerance()
  first_err = nothing
  try
    set_attribute(mip, attr, value)
    return :moi
  catch err
    first_err = err
  end
  name = try
    solver_name(mip)
  catch
    ""
  end
  raw = get(_RAW_GAP_PARAMS, name, nothing)
  if raw !== nothing
    pname = kind === :rel ? raw.rel : raw.abs
    try
      set_attribute(mip, pname, value)
      return :raw
    catch err
      @warn "MIP oracle $name rejected $attr($value) and its parameter $pname; using its default" exception = err
      return :none
    end
  end
  @warn "MIP oracle rejected $attr($value); using its default" exception = first_err
  return :none
end

# Helper: solve initial MIP via black-box solver when x_star is not supplied
"""
    _solve_initial_mip_oracle(em, mip_optimizer; mip_time_limit_sec = 0.0,
                              mip_rel_gap = nothing, mip_abs_gap = nothing)
      -> (status, x, info)

Solve the floating-point MIP with the black-box oracle. `mip_rel_gap` / `mip_abs_gap`, when given,
are passed as `MOI.RelativeGapTolerance` / `MOI.AbsoluteGapTolerance` (e.g. `0.0` asks the oracle for
a proven optimum instead of its default ε-optimal stop). A wrapper that rejects these attributes (e.g.
`COPT.jl`) gets the solver's own parameter instead, from `_RAW_GAP_PARAMS`. `info` is a `NamedTuple`
with the oracle's `objective_bound` (NaN if unavailable), `objective_value`, whether each gap setting was
applied (`rel_gap_set`, `abs_gap_set`), and how (`rel_gap_via`, `abs_gap_via`: `:moi`, `:raw`, or
`:none`).
"""
function _solve_initial_mip_oracle(
  em::ExactModel,
  mip_optimizer;
  mip_time_limit_sec::Float64 = 0.0,
  mip_rel_gap::Union{Nothing, Float64} = nothing,
  mip_abs_gap::Union{Nothing, Float64} = nothing,
)
  n = length(em.c)
  mip = Model(mip_optimizer)
  set_silent(mip)
  mip_time_limit_sec > 0.0 && set_time_limit_sec(mip, mip_time_limit_sec)
  rel_via = mip_rel_gap === nothing ? :none : _set_mip_gap!(mip, :rel, mip_rel_gap)
  abs_via = mip_abs_gap === nothing ? :none : _set_mip_gap!(mip, :abs, mip_abs_gap)
  rel_ok = rel_via !== :none
  abs_ok = abs_via !== :none
  x = Vector{VariableRef}(undef, n)
  for j = 1:n
    v = @variable(mip)
    isfinite(em.lvar[j]) && set_lower_bound(v, Float64(em.lvar[j]))
    isfinite(em.uvar[j]) && set_upper_bound(v, Float64(em.uvar[j]))
    em.is_integer[j] && set_integer(v)
    x[j] = v
  end
  for r in em.lin_rows
    expr = AffExpr(0.0)
    for p in nzrange(em.AT, r)
      add_to_expression!(expr, Float64(em.AT.nzval[p]), x[em.AT.rowval[p]])
    end
    lo, hi = em.lcon[r], em.ucon[r]
    if lo == hi
      @constraint(mip, expr == Float64(lo))
    elseif isfinite(lo) && isfinite(hi)
      @constraint(mip, Float64(lo) <= expr <= Float64(hi))
    elseif isfinite(lo)
      @constraint(mip, expr >= Float64(lo))
    else
      @constraint(mip, expr <= Float64(hi))
    end
  end
  obj_e = AffExpr(Float64(em.c0))
  for j = 1:n
    !iszero(em.c[j]) && add_to_expression!(obj_e, Float64(em.c[j]), x[j])
  end
  em.objsense == :max ? @objective(mip, Max, obj_e) : @objective(mip, Min, obj_e)
  optimize!(mip)

  term = termination_status(mip)
  obj_bnd = try
    Float64(objective_bound(mip))
  catch
    NaN
  end
  obj_val = try
    has_values(mip) ? Float64(objective_value(mip)) : NaN
  catch
    NaN
  end
  info = (
    objective_bound = obj_bnd,
    objective_value = obj_val,
    rel_gap_set = rel_ok,
    abs_gap_set = abs_ok,
    rel_gap_via = rel_via,
    abs_gap_via = abs_via,
    termination = term,
  )
  if term == MOI.INFEASIBLE
    return (:infeasible, nothing, info)
  elseif (term == MOI.OPTIMAL || term == MOI.LOCALLY_SOLVED) && has_values(mip)
    return (:optimal, Float64[value(v) for v in x], info)
  elseif has_values(mip)
    return (:suboptimal, Float64[value(v) for v in x], info)
  else
    error("Initial black-box MIP oracle failed with status: $term")
  end
end

"""
    synthesize_vipr(
      em::ExactModel;
      x_star = nothing,
      prove_infeasible::Bool = false,
      lp_optimizer = nothing,
      mip_optimizer = HiGHS.Optimizer,
      search::Symbol = :dfs,
      strong_branching::Bool = false,
      propagate::Bool = false,
      max_nodes::Int = 50_000,
      vipr_path::Union{Nothing, AbstractString} = nothing,
      version::AbstractString = "1.1",
      verify::Bool = true,
    ) -> VORCResult

Construct a complete, self-contained `VIPR 1.1` (or `1.0`) optimality or infeasibility certificate
for `em` from a black-box floating-point solver using Stefan Szeider's CP 2026 `VORC` method:
1. Obtains or rationalizes an exact `0 // 1` primal witness `x*` via `rationalize_primal` (solving
   mixed-integer continuous subproblems over `ℚ` automatically, or detecting MIP infeasibility).
2. Optionally runs certified root bound propagation (`propagate = true`) inside the `VIPR` proof.
3. Drives an external branch-and-bound proof tree (`:dfs` with assumption-set backjumping or
   `:bestfs` priority-queue search, with optional reliability/strong branching), translating node
   LP duals and Farkas rays into exact `{ lin }` / `{ rnd }` / `{ asm }` / `{ uns }` steps via
   13-level cascaded continued-fraction rationalization (`10^6 .. 10^18`) and LHS repair.
4. Optionally serializes the certificate to `vipr_path` (`.vipr` or `.vipr.gz`) and independently
   verifies every inference step in exact rational arithmetic via `verify_vipr`.

Oracle provenance:
- `fallback_optimizer` (default `HiGHS.Optimizer`) is consulted only when the primary LP oracle
  returns no usable answer, an inexact status, or an integral point it cannot certify. Pass
  `fallback_optimizer = nothing` for *strict* mode, in which every floating-point hint behind the
  certificate comes from `lp_optimizer`. `oracle_pure(res.stats)` reports whether a run was pure, and
  the `bound_src_*` / `farkas_src_*` counters in `VORCStats` attribute every emitted step.
- `root_margin_probe = true` records the unit-margin diagnostics of the first root LP
  (`root_margin`, `root_best_lin_bound`, `root_dual_resid_inf`, …); its cost is reported in
  `stats.root_probe_time_s` and should be subtracted from synthesis time; `stats.root_probe_skip`
  says why the margin is missing when it is (e.g. `:no_root_lp` when bound propagation closes the
  root before any LP is solved).
- `stats_out`, if given, is the `VORCStats` object the run fills in, so that the counters and the
  root diagnostics remain available to the caller when synthesis throws (time or node limit, failed
  repair).
- `primal_only = true` discards the oracle's dual vector on feasible node LPs and recovers the
  multipliers exactly (FLINT) on the primal active face of size at most `exact_face_max`; root cuts
  are disabled in this mode. Farkas rays are still taken from the oracle on infeasible LPs.

ε-optimality: with `dual_target = t` (objective value including `c0`; `t <= z*` for minimization,
`t >= z*` for maximization) the proof targets the bound `t` instead of `z*` and the certificate states
`RTP range [t, z*]` (resp. `[z*, t]`), certifying that the witness is optimal within `|z* − t|`; the
result status is then `:range_certified`. `mip_rel_gap` / `mip_abs_gap` set the gap tolerances of the
witness MIP oracle (e.g. `0.0`).

Throws `SuboptimalWitnessError` when the search finds an exact-feasible point strictly better than
the claimed optimum, proving that the claimed optimality status is false.
"""
function synthesize_vipr(
  em::ExactModel;
  x_star = nothing,
  prove_infeasible::Bool = false,
  lp_optimizer = nothing,
  mip_optimizer = HiGHS.Optimizer,
  mip_time_limit_sec::Float64 = 0.0,
  search::Symbol = :dfs,
  strong_branching::Bool = false,
  propagate::Bool = false,
  cut_rounds::Int = 0,
  cut_mode::Symbol = :auto,
  max_cuts_per_round::Int = 15,
  max_gmi_cuts::Int = 25,
  min_cut_efficacy::Float64 = 0.08,
  active_cuts_only::Bool = true,
  max_nodes::Int = 50_000,
  time_limit_sec::Float64 = 0.0,
  vipr_path::Union{Nothing, AbstractString} = nothing,
  version::AbstractString = "1.1",
  verify::Bool = true,
  fallback_optimizer = HiGHS.Optimizer,
  root_margin_probe::Bool = false,
  primal_only::Bool = false,
  exact_face_max::Int = 800,
  dual_target = nothing,
  mip_rel_gap::Union{Nothing, Float64} = nothing,
  mip_abs_gap::Union{Nothing, Float64} = nothing,
  stats_out::Union{Nothing, VORCStats} = nothing,
)
  search in (:dfs, :bestfs) || throw(ArgumentError("search must be :dfs or :bestfs, got $search"))
  isempty(em.indicators) || throw(
    ArgumentError(
      "VIPR 1.0/1.1 specification does not support conditional INDICATORS rows for full optimality equivalence",
    ),
  )

  is_infeas = prove_infeasible
  x_cert = nothing
  z_full_star = zero(ExactRational)
  z_lin_star = nothing

  if !is_infeas
    x_cand = if x_star !== nothing
      x_star
    else
      (st_mip, x_mip, _) = _solve_initial_mip_oracle(
        em,
        mip_optimizer;
        mip_time_limit_sec = mip_time_limit_sec,
        mip_rel_gap = mip_rel_gap,
        mip_abs_gap = mip_abs_gap,
      )
      if st_mip == :infeasible
        is_infeas = true
        nothing
      elseif st_mip == :optimal
        x_mip
      else
        error(
          "Initial black-box MIP oracle stopped without proving optimality ($st_mip); increase mip_time_limit_sec or pass optimal x_star",
        )
      end
    end

    if !is_infeas
      au_raw = audit_primal(em, x_cand)
      if au_raw.is_exact_feasible
        x_cert = _extract_x_vector(em, x_cand)
        z_full_star = au_raw.obj_exact
      else
        rat = rationalize_primal(em, x_cand; lp_optimizer = mip_optimizer)
        if !rat.audit.is_exact_feasible && fallback_optimizer !== nothing &&
           fallback_optimizer !== mip_optimizer
          rat = rationalize_primal(em, x_cand; lp_optimizer = fallback_optimizer)
        end
        rat.audit.is_exact_feasible || error(
          "Could not recover exact 0//1 rational primal witness for SOL section (max_viol = $(rat.audit.max_violation))",
        )
        x_cert = rat.x_exact
        z_full_star = rat.audit.obj_exact
      end
      z_lin_star = z_full_star - em.c0
    end
  end

  # ε-optimality mode: prove the dual bound `dual_target` (a lower bound for :min, an upper bound
  # for :max, objective incl. c0) instead of z*, and emit `RTP range` between it and the witness.
  z_dual_full = z_full_star
  if dual_target !== nothing && !is_infeas
    z_dual_full = _to_exact_rational(dual_target)
    ok_side = em.objsense == :max ? (z_dual_full >= z_full_star) : (z_dual_full <= z_full_star)
    ok_side || throw(
      ArgumentError(
        "dual_target $(z_dual_full) must be $(em.objsense == :max ? ">=" : "<=") the witness objective $(z_full_star)",
      ),
    )
    z_lin_star = z_dual_full - em.c0
  end

  vb = VIPRBuilder(em)
  if is_infeas
    set_vipr_infeasible_target!(vb)
  else
    if em.objsense == :max
      set_vipr_bound_target!(vb; lb = z_full_star, ub = z_dual_full)
    else
      set_vipr_bound_target!(vb; lb = z_dual_full, ub = z_full_star)
    end
    add_vipr_solution!(vb, "opt_sol", x_cert)
  end

  stats = stats_out === nothing ? VORCStats() : stats_out
  stats.root_probe_enabled = root_margin_probe
  stats.root_probe_skip = root_margin_probe ? :no_root_lp : :not_requested
  deadline_ns =
    time_limit_sec > 0.0 ? (time_ns() + round(UInt64, time_limit_sec * 1e9)) : UInt64(0)
  mk_oracle() = _VORCOracle(
    vb,
    lp_optimizer;
    fallback_optimizer = fallback_optimizer,
    deadline_ns = deadline_ns,
    primal_only = primal_only,
    exact_face_max = exact_face_max,
  )
  # Root cuts need tableau multipliers (dual information), which primal-only mode forgoes by design
  primal_only && (cut_rounds = 0)
  eff0 = _init_eff_bounds(vb)
  cp_root = _try_cp_pruning!(vb, eff0, z_lin_star, stats)
  final_idx0 = if cp_root !== nothing
    stats.num_bnb_nodes += 1
    cp_root
  else
    orac = mk_oracle()
    root_closed_idx0 = -1
    huge_lp = length(em.c) > 15_000 || length(em.lin_rows) > 15_000
    do_propagate = propagate && !huge_lp
    root_lp0 = nothing

    # Single upfront root-LP solve whenever propagation or root cuts are active:
    # 1) Closes 1-node instances immediately in 1 LP solve with zero redundant propagation/cut work;
    # 2) Otherwise passes `root_lp0` directly into Round 1 of `vorc_generate_root_cuts!` (or depth-0 DFS)
    #    whenever `prop_bounds` is empty, eliminating duplicate root LP solves!
    if do_propagate || cut_rounds > 0
      root_lp0 = _oracle_solve_lp!(orac, stats, deadline_ns, 0)
      (st0, obj0, prim0, mults0) = root_lp0
      bm0 = _eff_to_bound_map(eff0)
      _maybe_root_probe!(orac, stats, st0, obj0, mults0, bm0, z_lin_star)
      root_from_fallback = orac.last_lp_src == :fallback
      if st0 == :infeasible
        casc_f = vorc_derive_farkas(vb, mults0; bound_map = bm0)
        if casc_f !== nothing
          ((csense, _, _, terms_f), level_f, max_df) = casc_f
          level_f == 1 ? (stats.quick_count += 1) : (stats.cascade_count += 1)
          stats.max_cascade_denom = max(stats.max_cascade_denom, max_df)
          stats.num_lin_steps += 1
          if root_from_fallback || orac.last_farkas_src == :fallback
            stats.farkas_src_fallback += 1
          elseif orac.last_farkas_src == :aux_oracle
            stats.farkas_src_aux_oracle += 1
          else
            stats.farkas_src_oracle += 1
          end
          stats.num_bnb_nodes += 1
          root_closed_idx0 = add_lincomb!(vb, csense, terms_f; name = "d$(length(vb.derivations))")
        end
      elseif z_lin_star !== nothing
        casc_b = vorc_derive_bound(vb, mults0; bound_map = bm0, pruning_target = z_lin_star)
        root_exact_face = false
        if casc_b === nothing &&
           (orac.primal_only || _select_branch_var(prim0, em.is_integer, _VORC_INT_TOL) === nothing)
          casc_b = _exact_flint_bound_fallback(orac, prim0, mults0, bm0, z_lin_star)
          root_exact_face = casc_b !== nothing
        end
        if casc_b !== nothing
          if root_from_fallback
            stats.bound_src_fallback += 1
          elseif root_exact_face
            stats.bound_src_exact_face += 1
          else
            stats.bound_src_oracle += 1
          end
          ((tsense, _, rhs0, terms0, rnd_app0), level_b, max_db) = casc_b
          level_b == 1 ? (stats.quick_count += 1) : (stats.cascade_count += 1)
          stats.max_cascade_denom = max(stats.max_cascade_denom, max_db)
          lin0 = add_lincomb!(vb, tsense, terms0; name = "d$(length(vb.derivations))")
          stats.num_lin_steps += 1
          final0 = lin0
          if rnd_app0
            nrhs0 = tsense == 'G' ? ceil(rhs0) : floor(rhs0)
            if nrhs0 != rhs0
              final0 =
                add_cg_round!(vb, tsense, [(lin0, 1 // 1)]; name = "d$(length(vb.derivations))")
              stats.num_rnd_steps += 1
            end
          end
          stats.num_bnb_nodes += 1
          root_closed_idx0 = final0
        end
      end
    end

    if root_closed_idx0 >= 0
      root_closed_idx0
    else
      prop_bounds =
        do_propagate ? vorc_propagate_bounds!(vb; stats = stats) : Tuple{Int, Char, Int}[]
      cached_root_lp = root_lp0
      if !isempty(prop_bounds)
        cached_root_lp = nothing
        if length(prop_bounds) > 50
          # Rebuild fresh LP oracle when many bounds tighten (e.g. app1-1) so simplex starts from a clean cold crash basis
          orac = mk_oracle()
          for (_, _, der_idx0) in prop_bounds
            _oracle_add_permanent_con!(orac, der_idx0)
          end
        else
          # Incremental bound addition preserves the warm root simplex basis on moderate tightenings
          for (_, _, der_idx0) in prop_bounds
            _oracle_add_permanent_con!(orac, der_idx0)
          end
        end
      end

      if cut_rounds > 0
        cut_budget = time_limit_sec > 0.0 ? min(15.0, 0.15 * time_limit_sec) : 15.0
        n_lp_before_cuts = stats.num_lp_solves
        (emitted_cuts, cached_root_lp) = _vorc_generate_root_cuts_core!(
          orac;
          z_lin_star = z_lin_star,
          cut_rounds = cut_rounds,
          cut_mode = cut_mode,
          max_cuts_per_round = max_cuts_per_round,
          max_gmi_cuts = max_gmi_cuts,
          min_cut_efficacy = min_cut_efficacy,
          active_cuts_only = active_cuts_only,
          deadline_ns = deadline_ns,
          cut_time_budget_sec = cut_budget,
          stats = stats,
          initial_lp = cached_root_lp,
        )
        # If tentative cuts were added and all discarded on a heavily propagated model (e.g. app1-1),
        # restore a clean cold crash basis so discarded tentative pivots do not trap DFS on a degenerate face.
        if emitted_cuts == 0 && length(prop_bounds) > 50 && stats.num_lp_solves > n_lp_before_cuts + 1
          orac = mk_oracle()
          for (_, _, der_idx0) in prop_bounds
            _oracle_add_permanent_con!(orac, der_idx0)
          end
          cached_root_lp = nothing
        end
      end

      if search == :dfs
        eff = _init_eff_bounds(vb)
        pseudocosts = Dict{Int, _PseudocostEntry}()
        # The DFS is recursive (one frame chain per tree level); deep trees on general-integer
        # models (glass4 reaches depth > 2000) exhaust the default 8 MB thread stack inside the
        # oracle's C call. Run it on a task with a large reserved stack.
        _run_with_large_stack() do
          _vorc_solve_dfs!(
            orac,
            eff,
            z_lin_star,
            0,
            max_nodes,
            strong_branching,
            pseudocosts,
            stats,
            deadline_ns;
            cached_lp = cached_root_lp,
          )
        end
      else
        _vorc_solve_bestfs!(orac, z_lin_star, max_nodes, strong_branching, stats, deadline_ns)
      end
    end
  end

  isempty(vb.assumptions[final_idx0 + 1]) || error(
    "Final VORC derivation $final_idx0 has undischarged assumptions: $(vb.assumptions[final_idx0 + 1])",
  )

  vipr_path !== nothing && write_vipr(vipr_path, vb; version = version)

  ver_rep = if verify
    if vipr_path !== nothing
      verify_vipr(vipr_path)
    else
      buf = IOBuffer()
      write_vipr(buf, vb; version = version)
      seekstart(buf)
      verify_vipr(buf)
    end
  else
    nothing
  end

  if ver_rep !== nothing && !ver_rep.is_valid
    error(
      "Generated VORC certificate failed independent verify_vipr check: $(ver_rep.failure_reason)",
    )
  end

  status_sym = if is_infeas
    :infeasible_certified
  elseif z_dual_full != z_full_star
    :range_certified
  else
    :optimal_certified
  end
  rep_obj = is_infeas ? (em.objsense == :max ? NEG_INF : POS_INF) : z_full_star
  return VORCResult(status_sym, vb, rep_obj, x_cert, final_idx0, stats, ver_rep)
end
