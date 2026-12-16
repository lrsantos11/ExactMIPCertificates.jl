"""
    PrimalAuditReport

Complete exact rational feasibility report over `ℚ` for a candidate primal vector `x`.
`is_exact_feasible` holds iff every integrality, variable bound, linear constraint, and
active indicator constraint has exact violation `0 // 1`.
"""
struct PrimalAuditReport
  is_exact_feasible::Bool
  is_tol_feasible::Bool
  tol::ExactRational
  max_violation::ExactRational
  int_violation::ExactRational
  box_violation::ExactRational
  lin_violation::ExactRational
  ind_violation::ExactRational
  obj_exact::ExactRational
  obj_float::Float64
  worst_int_var::String
  worst_box_var::String
  worst_lin_con::String
  worst_ind_con::String
  active_indicators::Int
end

function Base.show(io::IO, r::PrimalAuditReport)
  status =
    r.is_exact_feasible ? "EXACT_FEASIBLE (0//1)" :
    (r.is_tol_feasible ? "TOL_FEASIBLE (<= $(r.tol))" : "INFEASIBLE")
  print(
    io,
    "PrimalAuditReport($status, obj_float=$(r.obj_float), max_viol=$(Float64(r.max_violation)) ",
    "[int=$(Float64(r.int_violation)), box=$(Float64(r.box_violation)), ",
    "lin=$(Float64(r.lin_violation)), ind=$(Float64(r.ind_violation))])",
  )
end

function _extract_x_vector(em::ExactModel, x_in::Vector{ExactRational})
  length(x_in) == length(em.c) ||
    throw(DimensionMismatch("Expected length $(length(em.c)), got $(length(x_in))"))
  return x_in
end
_extract_x_vector(em::ExactModel, ps::ParsedSolution) = _extract_x_vector(em, ps.x)
_extract_x_vector(em::ExactModel, x_in) = read_solution(em, x_in).x

"""
    audit_primal(em::ExactModel, x_in; tol::Rational{BigInt} = 1 // 1_000_000) -> PrimalAuditReport

Audit a primal candidate `x_in` (vector, `ParsedSolution`, `Dict`, or `.sol`/`.sol.gz` path)
against the raw, unpresolved rational model `em` in exact arithmetic over `ℚ`.
"""
function audit_primal(em::ExactModel, x_in; tol::Real = ExactRational(1, 1_000_000))
  tol_q = _to_exact_rational(tol)
  x = _extract_x_vector(em, x_in)
  n = length(em.c)

  int_viol = zero(ExactRational)
  worst_int = ""
  for j in em.int_vars
    v = abs(x[j] - round(x[j]))
    if v > int_viol
      int_viol = v
      worst_int = em.varnames[j]
    end
  end

  box_viol = zero(ExactRational)
  worst_box = ""
  for j = 1:n
    lo = em.lvar[j]
    hi = em.uvar[j]
    v_lo = isfinite(lo) ? max(zero(ExactRational), lo - x[j]) : zero(ExactRational)
    v_hi = isfinite(hi) ? max(zero(ExactRational), x[j] - hi) : zero(ExactRational)
    v = max(v_lo, v_hi)
    if v > box_viol
      box_viol = v
      worst_box = em.varnames[j]
    end
  end

  Ax = em.A * x

  lin_viol = zero(ExactRational)
  worst_lin = ""
  for i in em.lin_rows
    lo = em.lcon[i]
    hi = em.ucon[i]
    v_lo = isfinite(lo) ? max(zero(ExactRational), lo - Ax[i]) : zero(ExactRational)
    v_hi = isfinite(hi) ? max(zero(ExactRational), Ax[i] - hi) : zero(ExactRational)
    v = max(v_lo, v_hi)
    if v > lin_viol
      lin_viol = v
      worst_lin = em.connames[i]
    end
  end

  ind_viol = zero(ExactRational)
  worst_ind = ""
  n_active_ind = 0
  for ind in em.indicators
    z_snap = round(x[ind.binvar])
    if z_snap == ind.active_val
      n_active_ind += 1
      act_val = Ax[ind.row]
      v_lo = isfinite(ind.lhs) ? max(zero(ExactRational), ind.lhs - act_val) : zero(ExactRational)
      v_hi = isfinite(ind.rhs) ? max(zero(ExactRational), act_val - ind.rhs) : zero(ExactRational)
      v = max(v_lo, v_hi)
      if v > ind_viol
        ind_viol = v
        worst_ind = em.connames[ind.row]
      end
    end
  end

  max_viol = max(int_viol, box_viol, lin_viol, ind_viol)
  obj_ex = em.c0 + dot(em.c, x)
  return PrimalAuditReport(
    iszero(max_viol),
    max_viol <= tol_q,
    tol_q,
    max_viol,
    int_viol,
    box_viol,
    lin_viol,
    ind_viol,
    obj_ex,
    Float64(obj_ex),
    worst_int,
    worst_box,
    worst_lin,
    worst_ind,
    n_active_ind,
  )
end

"""
    RationalizeReport

Result of `rationalize_primal`, holding the rationalized vector `x_exact`, its exact
`PrimalAuditReport`, status symbol, and the dimension of the rationalized continuous LP basis.
"""
struct RationalizeReport
  x_exact::Vector{ExactRational}
  audit::PrimalAuditReport
  status::Symbol
  basis_dim::Int
end

"""
    rationalize_primal(em::ExactModel, x_approx; lp_optimizer = HiGHS.Optimizer, optimize_continuous::Bool = true) -> RationalizeReport

Project an approximate floating-point solution `x_approx` onto an exact rational point
`x* in ℤ^|I| × ℚ^|C|` with zero constraint violation (`0 // 1`):
1. Snaps discrete variables `x_I*` to integers within their exact bounds.
2. Evaluates all binary indicator controllers deterministically.
3. Solves the resulting continuous LP over `x_C` with `lp_optimizer` to identify an optimal vertex
   basis `B`, solves `B * x_B* = rhs_B` in exact rational arithmetic over `ℚ`, and verifies `0 // 1`
   violation via `audit_primal`.
"""
function rationalize_primal(
  em::ExactModel,
  x_approx;
  lp_optimizer = HiGHS.Optimizer,
  optimize_continuous::Bool = true,
  tol::Real = ExactRational(1, 1_000_000),
)
  tol_q = _to_exact_rational(tol)
  x_cand = copy(_extract_x_vector(em, x_approx))
  n = length(em.c)

  # Snap discrete variables to exact integers clamped to exact bounds
  x_star = copy(x_cand)
  for j in em.int_vars
    z = round(x_star[j])
    if isfinite(em.lvar[j])
      z = max(z, ceil(em.lvar[j]))
    end
    if isfinite(em.uvar[j])
      z = min(z, floor(em.uvar[j]))
    end
    x_star[j] = z
  end

  if isempty(em.cont_vars)
    rep = audit_primal(em, x_star; tol = tol_q)
    st = rep.is_exact_feasible ? :exact_pure_integer : :infeasible_integer_assignment
    return RationalizeReport(x_star, rep, st, 0)
  end

  # If already exact and caller does not request continuous re-optimization, return immediately
  if !optimize_continuous
    rep0 = audit_primal(em, x_star; tol = tol_q)
    rep0.is_exact_feasible && return RationalizeReport(x_star, rep0, :already_exact, 0)
  end

  # Determine all active rows (unconditional linear rows + triggered indicators)
  active_rows = copy(em.lin_rows)
  for ind in em.indicators
    if x_star[ind.binvar] == ind.active_val
      push!(active_rows, ind.row)
    end
  end

  nC = length(em.cont_vars)
  is_cont = falses(n)
  cont_pos = zeros(Int, n)
  for (q, j) in enumerate(em.cont_vars)
    is_cont[j] = true
    cont_pos[j] = q
  end

  # Compute exact RHS shifts from fixed discrete variables and filter rows touching C
  cont_rows_idx = Int[]
  rhs_lo = ExactRational[]
  rhs_hi = ExactRational[]
  row_triplets_I = Int[]
  row_triplets_J = Int[]
  row_triplets_V = ExactRational[]

  for r in active_rows
    int_contrib = zero(ExactRational)
    has_cont_nz = false
    for p in nzrange(em.AT, r)
      j = em.AT.rowval[p]
      val = em.AT.nzval[p]
      if is_cont[j]
        has_cont_nz = true
      elseif !iszero(x_star[j])
        int_contrib += val * x_star[j]
      end
    end
    has_cont_nz || continue

    push!(cont_rows_idx, r)
    p_row = length(cont_rows_idx)
    lo_r = isfinite(em.lcon[r]) ? (em.lcon[r] - int_contrib) : NEG_INF
    hi_r = isfinite(em.ucon[r]) ? (em.ucon[r] - int_contrib) : POS_INF
    push!(rhs_lo, lo_r)
    push!(rhs_hi, hi_r)

    for p in nzrange(em.AT, r)
      j = em.AT.rowval[p]
      if is_cont[j]
        push!(row_triplets_I, p_row)
        push!(row_triplets_J, cont_pos[j])
        push!(row_triplets_V, em.AT.nzval[p])
      end
    end
  end

  mC = length(cont_rows_idx)
  AC = sparse(row_triplets_I, row_triplets_J, row_triplets_V, mC, nC)

  # Build and solve floating-point continuous LP
  lp = Model(lp_optimizer)
  set_silent(lp)

  w = Vector{VariableRef}(undef, nC)
  for q = 1:nC
    j = em.cont_vars[q]
    v = @variable(lp)
    isfinite(em.lvar[j]) && set_lower_bound(v, Float64(em.lvar[j]))
    isfinite(em.uvar[j]) && set_upper_bound(v, Float64(em.uvar[j]))
    w[q] = v
  end

  ACT = sparse(transpose(AC))
  con_refs = Vector{ConstraintRef}(undef, mC)
  con_kinds = Vector{Symbol}(undef, mC)
  for p_row = 1:mC
    expr = AffExpr(0.0)
    for nz_p in nzrange(ACT, p_row)
      q = ACT.rowval[nz_p]
      add_to_expression!(expr, Float64(ACT.nzval[nz_p]), w[q])
    end
    lo_p = rhs_lo[p_row]
    hi_p = rhs_hi[p_row]
    if lo_p == hi_p
      con_refs[p_row] = @constraint(lp, expr == Float64(lo_p))
      con_kinds[p_row] = :eq
    elseif isfinite(lo_p) && isfinite(hi_p)
      con_refs[p_row] = @constraint(lp, Float64(lo_p) <= expr <= Float64(hi_p))
      con_kinds[p_row] = :interval
    elseif isfinite(lo_p)
      con_refs[p_row] = @constraint(lp, expr >= Float64(lo_p))
      con_kinds[p_row] = :ge
    else
      con_refs[p_row] = @constraint(lp, expr <= Float64(hi_p))
      con_kinds[p_row] = :le
    end
  end

  obj_c = AffExpr(0.0)
  if optimize_continuous
    for q = 1:nC
      cj = em.c[em.cont_vars[q]]
      !iszero(cj) && add_to_expression!(obj_c, Float64(cj), w[q])
    end
  end
  if em.objsense == :max
    @objective(lp, Max, obj_c)
  else
    @objective(lp, Min, obj_c)
  end

  optimize!(lp)
  term = termination_status(lp)
  has_lp_sol =
    has_values(lp) || (
      try
        MOI.get(lp, MOI.ResultCount()) >= 1
      catch
        false
      end
    )
  if term != MOI.OPTIMAL &&
     term != MOI.LOCALLY_SOLVED &&
     !(
       has_lp_sol && term in (
         MOI.ALMOST_OPTIMAL,
         MOI.ALMOST_LOCALLY_SOLVED,
         MOI.ITERATION_LIMIT,
         MOI.OTHER_LIMIT,
       )
     )
    rep_fail = audit_primal(em, x_star; tol = tol_q)
    return RationalizeReport(x_star, rep_fail, :continuous_lp_infeasible, 0)
  end

  function _row_activity_float(p_row::Int, w_f::Vector{Float64})
    acc = 0.0
    for nz_p in nzrange(ACT, p_row)
      acc += Float64(ACT.nzval[nz_p]) * w_f[ACT.rowval[nz_p]]
    end
    return acc
  end

  # Extract basis statuses (or reconstruct active tight face for basis-free / GPU solvers like cuOpt)
  # and assemble exact rational system B * w_B = b_B in FLINT, with up to 6 warm-started
  # degeneracy-repair pivots if an exact basic variable/slack sits at -eps within FeasibilityTol
  function _extract_exact_basis_vertex()
    w_ex = zeros(ExactRational, nC)
    b_vars = Int[]
    w_f = try
      Float64[value(w[q]) for q = 1:nC]
    catch
      return (false, w_ex, b_vars)
    end
    all(isfinite, w_f) || return (false, w_ex, b_vars)

    basis_supported = true
    vst_vec = Vector{MOI.BasisStatusCode}(undef, nC)
    cst_vec = Vector{MOI.BasisStatusCode}(undef, mC)
    try
      for q = 1:nC
        vst_vec[q] = MOI.get(lp, MOI.VariableBasisStatus(), w[q])
      end
      for p_row = 1:mC
        cst_vec[p_row] = MOI.get(lp, MOI.ConstraintBasisStatus(), con_refs[p_row])
      end
    catch
      basis_supported = false
    end

    if basis_supported
      b_ok = true
      try
        for q = 1:nC
          j = em.cont_vars[q]
          vst = vst_vec[q]
          if vst == MOI.BASIC
            push!(b_vars, q)
          elseif vst == MOI.NONBASIC_AT_LOWER
            w_ex[q] = isfinite(em.lvar[j]) ? em.lvar[j] : zero(ExactRational)
          elseif vst == MOI.NONBASIC_AT_UPPER
            w_ex[q] = isfinite(em.uvar[j]) ? em.uvar[j] : zero(ExactRational)
          elseif vst == MOI.NONBASIC
            if isfinite(em.lvar[j]) && em.lvar[j] == em.uvar[j]
              w_ex[q] = em.lvar[j]
            elseif isfinite(em.lvar[j]) && isfinite(em.uvar[j])
              vq = w_f[q]
              dl = abs(vq - Float64(em.lvar[j]))
              du = abs(vq - Float64(em.uvar[j]))
              w_ex[q] = dl <= du ? em.lvar[j] : em.uvar[j]
            elseif isfinite(em.lvar[j])
              w_ex[q] = em.lvar[j]
            elseif isfinite(em.uvar[j])
              w_ex[q] = em.uvar[j]
            else
              w_ex[q] = zero(ExactRational)
            end
          else
            # SUPER_BASIC
            w_ex[q] = continued_fraction_rational(w_f[q], 1_000_000_000)
          end
        end

        t_rows = Int[]
        t_rhs = ExactRational[]
        for p_row = 1:mC
          cst = cst_vec[p_row]
          if cst != MOI.BASIC
            push!(t_rows, p_row)
            kind = con_kinds[p_row]
            if kind == :eq || kind == :ge
              push!(t_rhs, rhs_lo[p_row])
            elseif kind == :le
              push!(t_rhs, rhs_hi[p_row])
            else
              if cst == MOI.NONBASIC_AT_LOWER
                push!(t_rhs, rhs_lo[p_row])
              elseif cst == MOI.NONBASIC_AT_UPPER
                push!(t_rhs, rhs_hi[p_row])
              else
                val_f = _row_activity_float(p_row, w_f)
                d_lo = abs(val_f - Float64(rhs_lo[p_row]))
                d_hi = abs(val_f - Float64(rhs_hi[p_row]))
                push!(t_rhs, d_lo <= d_hi ? rhs_lo[p_row] : rhs_hi[p_row])
              end
            end
          end
        end

        k = length(b_vars)
        if k > 0
          w_nb = copy(w_ex)
          for q in b_vars
            w_nb[q] = zero(ExactRational)
          end
          nonbasic_contrib = AC[t_rows, :] * w_nb
          rhs_B = t_rhs .- nonbasic_contrib
          B_mat = AC[t_rows, b_vars]
          w_B = if k == length(t_rows)
            try
              solve_exact_linear_system(B_mat, rhs_B)
            catch
              ok_r, sol_r = solve_exact_rectangular_system(B_mat, rhs_B)
              ok_r || error("Singular rectangular basis fallback failed")
              sol_r
            end
          else
            ok_r, sol_r = solve_exact_rectangular_system(B_mat, rhs_B)
            ok_r || error("Rectangular basis system inconsistent")
            sol_r
          end
          for (idx, q) in enumerate(b_vars)
            w_ex[q] = w_B[idx]
          end
        end
      catch
        b_ok = false
      end
      return (b_ok, w_ex, b_vars)
    end

    # Basis-free active-set FLINT projection for first-order / barrier / GPU solvers (e.g. cuOpt)
    # Restricted to moderate continuous subproblems (`nC <= 4_000`) so huge bridged simplex models
    # (e.g. COPT interval rows on `cbs-cta` with `nC = 22326`) return cleanly to simplex fallback.
    nC <= 4_000 || return (false, w_ex, b_vars)
    best_ok = false
    best_viol = POS_INF
    best_w = copy(w_ex)
    best_bvars = Int[]

    try
    for tol_af in (1e-7, 1e-5, 1e-4)
      w_cur = zeros(ExactRational, nC)
      bv_cur = Int[]
      for q = 1:nC
        j = em.cont_vars[q]
        lo_j, hi_j = em.lvar[j], em.uvar[j]
        vq = w_f[q]
        dl = isfinite(lo_j) ? abs(vq - Float64(lo_j)) / (1.0 + abs(Float64(lo_j))) : Inf
        du = isfinite(hi_j) ? abs(vq - Float64(hi_j)) / (1.0 + abs(Float64(hi_j))) : Inf
        if isfinite(lo_j) && lo_j == hi_j
          w_cur[q] = lo_j
        elseif dl <= tol_af && dl <= du
          w_cur[q] = lo_j
        elseif du <= tol_af
          w_cur[q] = hi_j
        else
          push!(bv_cur, q)
        end
      end

      t_rows = Int[]
      t_rhs = ExactRational[]
      for p_row = 1:mC
        kind = con_kinds[p_row]
        if kind == :eq
          push!(t_rows, p_row)
          push!(t_rhs, rhs_lo[p_row])
        else
          act_f = _row_activity_float(p_row, w_f)
          if kind == :ge
            rf = Float64(rhs_lo[p_row])
            if abs(act_f - rf) <= tol_af * (1.0 + abs(rf))
              push!(t_rows, p_row)
              push!(t_rhs, rhs_lo[p_row])
            end
          elseif kind == :le
            rf = Float64(rhs_hi[p_row])
            if abs(act_f - rf) <= tol_af * (1.0 + abs(rf))
              push!(t_rows, p_row)
              push!(t_rhs, rhs_hi[p_row])
            end
          else
            rlo_f = Float64(rhs_lo[p_row])
            rhi_f = Float64(rhs_hi[p_row])
            dlo = abs(act_f - rlo_f) / (1.0 + abs(rlo_f))
            dhi = abs(act_f - rhi_f) / (1.0 + abs(rhi_f))
            if dlo <= tol_af && dlo <= dhi
              push!(t_rows, p_row)
              push!(t_rhs, rhs_lo[p_row])
            elseif dhi <= tol_af
              push!(t_rows, p_row)
              push!(t_rhs, rhs_hi[p_row])
            end
          end
        end
      end

      k = length(bv_cur)
      proj_ok = true
      if k > 0
        w_0 = Vector{ExactRational}(undef, k)
        for (idx, q) in enumerate(bv_cur)
          j = em.cont_vars[q]
          rq = continued_fraction_rational(w_f[q], 1_000_000)
          isfinite(em.lvar[j]) && (rq = max(rq, em.lvar[j]))
          isfinite(em.uvar[j]) && (rq = min(rq, em.uvar[j]))
          w_0[idx] = rq
        end
        if isempty(t_rows)
          for (idx, q) in enumerate(bv_cur)
            w_cur[q] = w_0[idx]
          end
        else
          w_nb = copy(w_cur)
          for q in bv_cur
            w_nb[q] = zero(ExactRational)
          end
          B_mat = AC[t_rows, bv_cur]
          rhs_res = (t_rhs .- (AC[t_rows, :] * w_nb)) .- (B_mat * w_0)
          ok_r, delta = try
            solve_exact_rectangular_system(B_mat, rhs_res)
          catch
            (false, ExactRational[])
          end
          if ok_r
            for (idx, q) in enumerate(bv_cur)
              w_cur[q] = w_0[idx] + delta[idx]
            end
          else
            proj_ok = false
          end
        end
      end

      proj_ok || continue
      x_chk = copy(x_star)
      for q = 1:nC
        x_chk[em.cont_vars[q]] = w_cur[q]
      end
      rep_chk = audit_primal(em, x_chk; tol = tol_q)
      if rep_chk.is_exact_feasible
        return (true, w_cur, bv_cur)
      end
      if !best_ok || rep_chk.max_violation < best_viol
        best_ok = true
        best_viol = rep_chk.max_violation
        best_w = w_cur
        best_bvars = bv_cur
      end
    end
    catch
      return (false, w_ex, b_vars)
    end

    return (best_ok, best_w, best_bvars)
  end

  # Degeneracy repair: when the exact vertex of the oracle's basis misses feasibility by a hair, shift
  # the violated bounds and rows of the floating-point LP inward and re-solve, so that the oracle moves
  # to another basis. The exact vertex always uses the original data, so the shifts only steer the
  # basis. Margins 1e-8 * 2^(k-1) for k = 1..6 come first; three more, up to 2.56e-5, follow because a
  # shift below the oracle's feasibility tolerance (1e-6 for COPT and Gurobi) can leave its basis
  # unchanged, which is what happened on cbs-cta with COPT.
  _REPAIR_MARGINS = (1e-8, 2e-8, 4e-8, 8e-8, 1.6e-7, 3.2e-7, 2.56e-6, 6.4e-6, 2.56e-5)
  (basis_ok, w_exact, basic_vars) = _extract_exact_basis_vertex()
  for _rep_it = 1:(length(_REPAIR_MARGINS) + 1)
    basis_ok || break
    x_try = copy(x_star)
    for q = 1:nC
      x_try[em.cont_vars[q]] = w_exact[q]
    end
    rep_try = audit_primal(em, x_try; tol = tol_q)
    if rep_try.is_exact_feasible
      return RationalizeReport(x_try, rep_try, :exact_basis_rationalized, length(basic_vars))
    end
    (_rep_it > length(_REPAIR_MARGINS) || rep_try.max_violation > ExactRational(1, 100_000)) && break

    nudged = 0
    margin = _REPAIR_MARGINS[_rep_it]
    for q = 1:nC
      j = em.cont_vars[q]
      if isfinite(em.lvar[j]) && w_exact[q] < em.lvar[j] && has_lower_bound(w[q])
        new_lb = lower_bound(w[q]) + margin
        if !has_upper_bound(w[q]) || new_lb <= upper_bound(w[q])
          set_lower_bound(w[q], new_lb)
          nudged += 1
        end
      elseif isfinite(em.uvar[j]) && w_exact[q] > em.uvar[j] && has_upper_bound(w[q])
        new_ub = upper_bound(w[q]) - margin
        if !has_lower_bound(w[q]) || new_ub >= lower_bound(w[q])
          set_upper_bound(w[q], new_ub)
          nudged += 1
        end
      end
    end
    for p_row = 1:mC
      kind = con_kinds[p_row]
      (kind == :ge || kind == :le) || continue
      act_p = zero(ExactRational)
      for nz_p in nzrange(ACT, p_row)
        act_p += ACT.nzval[nz_p] * w_exact[ACT.rowval[nz_p]]
      end
      if kind == :ge && act_p < rhs_lo[p_row]
        set_normalized_rhs(con_refs[p_row], normalized_rhs(con_refs[p_row]) + margin)
        nudged += 1
      elseif kind == :le && act_p > rhs_hi[p_row]
        set_normalized_rhs(con_refs[p_row], normalized_rhs(con_refs[p_row]) - margin)
        nudged += 1
      end
    end
    nudged == 0 && break
    optimize!(lp)
    t_rep = termination_status(lp)
    (t_rep == MOI.OPTIMAL || t_rep == MOI.LOCALLY_SOLVED) || break
    (basis_ok, w_exact, basic_vars) = _extract_exact_basis_vertex()
  end

  # Fallback: use GenericModel{Rational{BigInt}} exact active-set Phase-I/II simplex on moderate nC
  if nC <= 200 && mC <= 400
    w_simp, ok_simp = _exact_rational_lp_fallback(
      AC,
      rhs_lo,
      rhs_hi,
      em.lvar[em.cont_vars],
      em.uvar[em.cont_vars],
      optimize_continuous ? (em.objsense == :max ? -em.c[em.cont_vars] : em.c[em.cont_vars]) :
      zeros(ExactRational, nC),
    )
    if ok_simp
      for q = 1:nC
        x_star[em.cont_vars[q]] = w_simp[q]
      end
      rep_fb = audit_primal(em, x_star; tol = tol_q)
      if rep_fb.is_exact_feasible
        return RationalizeReport(x_star, rep_fb, :exact_simplex_rationalized, nC)
      end
    end
  end

  # Last resort: convert solver Float64 primal values and report exact violation
  for q = 1:nC
    x_star[em.cont_vars[q]] = _to_exact_rational(value(w[q]))
  end
  rep_float = audit_primal(em, x_star; tol = tol_q)
  return RationalizeReport(x_star, rep_float, :float_fallback, length(basic_vars))
end

# Compact exact rational two-phase Bland's-rule simplex over Q for degenerate continuous subproblems
function _exact_rational_lp_fallback(
  AC::SparseMatrixCSC{ExactRational, Int},
  r_lo::Vector{ExactRational},
  r_hi::Vector{ExactRational},
  v_lo::Vector{ExactRational},
  v_hi::Vector{ExactRational},
  c_min::Vector{ExactRational},
)
  mC, nC = size(AC)
  # Express each variable w_q in standard non-negative form:
  # - lower-bounded l_q > -Inf: w_q = l_q + y_q^+ (y_q^+ >= 0), plus upper bound y_q^+ <= u_q - l_q if u_q < Inf
  # - only upper-bounded u_q < Inf: w_q = u_q - y_q^- (y_q^- >= 0)
  # - free: w_q = y_q^+ - y_q^- (y_q^+, y_q^- >= 0)
  col_map = Vector{Tuple{Symbol, ExactRational, Int, Int}}(undef, nC)
  std_cols = Vector{Vector{ExactRational}}()
  std_c = ExactRational[]
  ub_rows = Tuple{Int, ExactRational}[]

  # Accumulate constant shift from variable offsets
  offset_w = zeros(ExactRational, nC)
  for q = 1:nC
    lo, hi = v_lo[q], v_hi[q]
    col_vec = Vector{ExactRational}(AC[:, q])
    if isfinite(lo)
      offset_w[q] = lo
      push!(std_cols, col_vec)
      idx_pos = length(std_cols)
      push!(std_c, c_min[q])
      col_map[q] = (:shift_lo, lo, idx_pos, 0)
      if isfinite(hi)
        hi < lo && return (zeros(ExactRational, nC), false)
        push!(ub_rows, (idx_pos, hi - lo))
      end
    elseif isfinite(hi)
      offset_w[q] = hi
      push!(std_cols, -col_vec)
      idx_neg = length(std_cols)
      push!(std_c, -c_min[q])
      col_map[q] = (:shift_hi, hi, idx_neg, 0)
    else
      push!(std_cols, col_vec)
      idx_pos = length(std_cols)
      push!(std_c, c_min[q])
      push!(std_cols, -col_vec)
      idx_neg = length(std_cols)
      push!(std_c, -c_min[q])
      col_map[q] = (:free, zero(ExactRational), idx_pos, idx_neg)
    end
  end

  shift_rhs = AC * offset_w
  # Build equality system M * y = b, y >= 0 by adding slacks
  eq_rows = Vector{Tuple{Int, ExactRational, Symbol}}() # (orig_row_or_ub, rhs, :eq | :le | :ge | :ub)
  for i = 1:mC
    lo_s = isfinite(r_lo[i]) ? (r_lo[i] - shift_rhs[i]) : NEG_INF
    hi_s = isfinite(r_hi[i]) ? (r_hi[i] - shift_rhs[i]) : POS_INF
    if lo_s == hi_s
      push!(eq_rows, (i, lo_s, :eq))
    else
      isfinite(lo_s) && push!(eq_rows, (i, lo_s, :ge))
      isfinite(hi_s) && push!(eq_rows, (i, hi_s, :le))
    end
  end
  for (u_idx, u_val) in ub_rows
    push!(eq_rows, (u_idx, u_val, :ub))
  end

  m_eq = length(eq_rows)
  n_struct = length(std_cols)
  n_slacks = count(e -> e[3] != :eq, eq_rows)
  n_tot = n_struct + n_slacks

  M = zeros(ExactRational, m_eq, n_tot)
  b = zeros(ExactRational, m_eq)
  c_full = vcat(std_c, zeros(ExactRational, n_slacks))

  slack_cursor = n_struct
  for (r_idx, (src_i, rhs_val, kind)) in enumerate(eq_rows)
    if kind == :ub
      M[r_idx, src_i] = one(ExactRational)
      slack_cursor += 1
      M[r_idx, slack_cursor] = one(ExactRational)
      b[r_idx] = rhs_val
    else
      for j = 1:n_struct
        M[r_idx, j] = std_cols[j][src_i]
      end
      if kind == :le
        slack_cursor += 1
        M[r_idx, slack_cursor] = one(ExactRational)
      elseif kind == :ge
        slack_cursor += 1
        M[r_idx, slack_cursor] = ExactRational(-1)
      end
      b[r_idx] = rhs_val
    end
    if b[r_idx] < zero(ExactRational)
      M[r_idx, :] .*= ExactRational(-1)
      b[r_idx] = -b[r_idx]
    end
  end

  if m_eq == 0
    y_zero = zeros(ExactRational, n_tot)
    return (_reconstruct_w(col_map, y_zero), true)
  end

  # Phase I: append m_eq artificial variables
  M_p1 = hcat(M, Matrix{ExactRational}(I, m_eq, m_eq))
  basis = collect((n_tot + 1):(n_tot + m_eq))
  c_p1 = vcat(zeros(ExactRational, n_tot), ones(ExactRational, m_eq))

  ok1, basis, y_p1 = _bland_simplex!(M_p1, b, c_p1, basis, 5_000)
  (!ok1 || dot(c_p1, y_p1) > zero(ExactRational)) && return (zeros(ExactRational, nC), false)

  # Pivot any zero-valued artificial variable out of the basis or drop redundant rows
  keep_rows = Int[]
  clean_basis = Int[]
  for i = 1:m_eq
    if basis[i] > n_tot
      ei = zeros(ExactRational, m_eq)
      ei[i] = one(ExactRational)
      ok_inv, B_inv_row = solve_exact_rectangular_system(transpose(M_p1[:, basis]), ei)
      ok_inv || continue
      piv_j = 0
      for j = 1:n_tot
        if !iszero(dot(B_inv_row, M_p1[:, j])) && !(j in basis)
          piv_j = j
          break
        end
      end
      if piv_j > 0
        basis[i] = piv_j
        push!(keep_rows, i)
        push!(clean_basis, piv_j)
      end
    else
      push!(keep_rows, i)
      push!(clean_basis, basis[i])
    end
  end

  if isempty(keep_rows)
    y_zero = zeros(ExactRational, n_tot)
    return (_reconstruct_w(col_map, y_zero), true)
  end

  M_p2 = M[keep_rows, :]
  b_p2 = b[keep_rows]
  ok2, _, y_p2 = _bland_simplex!(M_p2, b_p2, c_full, clean_basis, 5_000)
  ok2 || return (zeros(ExactRational, nC), false)

  return (_reconstruct_w(col_map, y_p2), true)
end

function _reconstruct_w(col_map, y::Vector{ExactRational})
  nC = length(col_map)
  w = Vector{ExactRational}(undef, nC)
  for q = 1:nC
    kind, off, idx1, idx2 = col_map[q]
    if kind == :shift_lo
      w[q] = off + y[idx1]
    elseif kind == :shift_hi
      w[q] = off - y[idx1]
    else
      w[q] = y[idx1] - y[idx2]
    end
  end
  return w
end

function _bland_simplex!(
  M::Matrix{ExactRational},
  b::Vector{ExactRational},
  c::Vector{ExactRational},
  basis::Vector{Int},
  max_iter::Int,
)
  m, n = size(M)
  in_basis = falses(n)
  for j in basis
    in_basis[j] = true
  end

  for _ = 1:max_iter
    B_sub = M[:, basis]
    ok_xb, x_B = solve_exact_rectangular_system(B_sub, b)
    ok_xb || return (false, basis, zeros(ExactRational, n))
    ok_yd, y_dual = solve_exact_rectangular_system(transpose(B_sub), c[basis])
    ok_yd || return (false, basis, zeros(ExactRational, n))

    # Bland's rule: smallest index j with negative reduced cost
    enter_j = 0
    for j = 1:n
      in_basis[j] && continue
      rc = c[j] - dot(M[:, j], y_dual)
      if rc < zero(ExactRational)
        enter_j = j
        break
      end
    end

    if enter_j == 0
      x_full = zeros(ExactRational, n)
      x_full[basis] = x_B
      return (true, basis, x_full)
    end

    ok_d, d = solve_exact_rectangular_system(B_sub, M[:, enter_j])
    ok_d || return (false, basis, zeros(ExactRational, n))
    leave_pos = 0
    min_ratio = POS_INF
    for i = 1:m
      if d[i] > zero(ExactRational)
        ratio = x_B[i] / d[i]
        if ratio < min_ratio || (ratio == min_ratio && basis[i] < basis[leave_pos])
          min_ratio = ratio
          leave_pos = i
        end
      end
    end
    leave_pos == 0 && return (false, basis, zeros(ExactRational, n))

    in_basis[basis[leave_pos]] = false
    basis[leave_pos] = enter_j
    in_basis[enter_j] = true
  end

  return (false, basis, zeros(ExactRational, n))
end

"""
    UnboundedRayReport

Exact rational certification result for an unbounded mixed-integer ray `x* + alpha * d*`
(`alpha in ℤ_+` when discrete variables participate in `d*`, or `alpha in ℝ_+` when `supp(d*) ⊆ C`).
"""
struct UnboundedRayReport
  is_valid_unbounded_ray::Bool
  primal_feasible::Bool
  ray_discrete_valid::Bool
  ray_bounds_valid::Bool
  ray_recession_valid::Bool
  ray_improves_objective::Bool
  is_continuous_ray::Bool
  directional_slope::ExactRational
  failure_reason::String
end

"""
    verify_unbounded_ray(em::ExactModel, x_in, d_in) -> UnboundedRayReport

Certify in exact arithmetic over `ℚ` that `x*` is feasible for `em` and `d*` is a valid
mixed-integer recession ray (`d_I* in ℤ^|I|`, compatible with variable bounds, indicator
activations, and constraint recession cone) along which the objective diverges strictly
towards `-∞` (for `:min`) or `+∞` (for `:max`) for all steps `alpha in ℤ_+`.
"""
function verify_unbounded_ray(em::ExactModel, x_in, d_in)
  x = _extract_x_vector(em, x_in)
  d = _extract_x_vector(em, d_in)
  n = length(em.c)

  p_rep = audit_primal(em, x)
  if !p_rep.is_exact_feasible
    return UnboundedRayReport(
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      zero(ExactRational),
      "Base point x* is not exact-feasible (max_violation = $(p_rep.max_violation))",
    )
  end

  # Check integrality of ray on discrete variables
  is_cont_ray = true
  for j in em.int_vars
    if !iszero(d[j])
      is_cont_ray = false
      if denominator(d[j]) != 1
        return UnboundedRayReport(
          false,
          true,
          false,
          false,
          false,
          false,
          false,
          zero(ExactRational),
          "Integer variable $(em.varnames[j]) has non-integral ray component $(d[j])",
        )
      end
    end
  end

  # Check variable bounds recession cone (automatically forces d[binvar] == 0 on [0, 1] indicators!)
  for j = 1:n
    if isfinite(em.lvar[j]) && d[j] < zero(ExactRational)
      return UnboundedRayReport(
        false,
        true,
        true,
        false,
        false,
        false,
        is_cont_ray,
        zero(ExactRational),
        "Variable $(em.varnames[j]) has finite lower bound $(em.lvar[j]) but d[j] = $(d[j]) < 0",
      )
    end
    if isfinite(em.uvar[j]) && d[j] > zero(ExactRational)
      return UnboundedRayReport(
        false,
        true,
        true,
        false,
        false,
        false,
        is_cont_ray,
        zero(ExactRational),
        "Variable $(em.varnames[j]) has finite upper bound $(em.uvar[j]) but d[j] = $(d[j]) > 0",
      )
    end
  end

  # Check recession cone on unconditional rows and active indicator rows
  Ad = em.A * d
  active_rows = copy(em.lin_rows)
  for ind in em.indicators
    if !iszero(d[ind.binvar])
      return UnboundedRayReport(
        false,
        true,
        true,
        false,
        false,
        false,
        is_cont_ray,
        zero(ExactRational),
        "Indicator binary controller $(em.varnames[ind.binvar]) has nonzero ray step $(d[ind.binvar])",
      )
    end
    x[ind.binvar] == ind.active_val && push!(active_rows, ind.row)
  end

  for i in active_rows
    if isfinite(em.lcon[i]) && Ad[i] < zero(ExactRational)
      return UnboundedRayReport(
        false,
        true,
        true,
        true,
        false,
        false,
        is_cont_ray,
        zero(ExactRational),
        "Row $(em.connames[i]) has finite lower bound $(em.lcon[i]) but (A*d)[i] = $(Ad[i]) < 0",
      )
    end
    if isfinite(em.ucon[i]) && Ad[i] > zero(ExactRational)
      return UnboundedRayReport(
        false,
        true,
        true,
        true,
        false,
        false,
        is_cont_ray,
        zero(ExactRational),
        "Row $(em.connames[i]) has finite upper bound $(em.ucon[i]) but (A*d)[i] = $(Ad[i]) > 0",
      )
    end
  end

  slope = dot(em.c, d)
  improves = em.objsense == :max ? (slope > zero(ExactRational)) : (slope < zero(ExactRational))
  reason =
    improves ? "" : "Objective directional slope c'd = $slope does not improve $(em.objsense)"

  return UnboundedRayReport(improves, true, true, true, true, improves, is_cont_ray, slope, reason)
end
