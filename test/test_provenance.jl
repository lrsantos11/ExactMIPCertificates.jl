# Oracle provenance (strict mode), primal-only dual recovery, ε-optimality (RTP range),
# suboptimal-witness detection, and structural index checks in `verify_vipr`.
# Relies on `_BasisFreePDLPMock` defined in test_vorc.jl.

function _szeider_example()
  jm = GenericModel{ExactRational}()
  @variable(jm, x[1:2], Bin)
  @constraint(jm, 3 * x[1] + 2 * x[2] >= 4)
  @objective(jm, Min, 2 * x[1] + 3 * x[2])
  return ExactModel(jm; name = "szeider_prov")
end

function _small_mdk()
  jm = GenericModel{ExactRational}()
  @variable(jm, y[1:6], Bin)
  w1 = [5, 7, 4, 3, 6, 2]
  w2 = [3, 4, 6, 5, 2, 7]
  p = [9, 11, 8, 6, 10, 5]
  @constraint(jm, sum(w1[i] * y[i] for i = 1:6) <= 13)
  @constraint(jm, sum(w2[i] * y[i] for i = 1:6) <= 12)
  @objective(jm, Max, sum(p[i] * y[i] for i = 1:6))
  return ExactModel(jm; name = "mdk_prov")
end

@testset "Oracle provenance, strict mode, ε-range and verify_vipr index checks" begin
  @testset "Strict mode (no fallback) is oracle-pure and attributes every step" begin
    em = _szeider_example()
    res = synthesize_vipr(em; fallback_optimizer = nothing)
    @test res.verification.is_valid
    @test res.status == :optimal_certified
    @test oracle_pure(res.stats)
    @test res.stats.num_fallback_lp_solves == 0
    @test res.stats.num_fallback_farkas_solves == 0
    s = res.stats
    @test s.bound_src_oracle + s.bound_src_exact_face + s.farkas_src_oracle +
          s.farkas_src_aux_oracle + s.farkas_src_exact >= 1

    em2 = _small_mdk()
    res2 = synthesize_vipr(em2; fallback_optimizer = nothing, cut_rounds = 3, propagate = true)
    @test res2.verification.is_valid
    @test oracle_pure(res2.stats)
  end

  @testset "Root-margin probe records the unit-margin diagnostics" begin
    em = _small_mdk()
    res = synthesize_vipr(em; fallback_optimizer = nothing, root_margin_probe = true)
    @test res.verification.is_valid
    @test res.stats.root_probe_done
    @test res.stats.root_lp_src == :oracle
    @test isfinite(res.stats.root_lp_obj)
  end

  @testset "Primal-only mode on a basis-free PDLP-like oracle ignores oracle duals" begin
    gpu_mock_opt = () -> _BasisFreePDLPMock(; noise = 1e-7)
    em = _small_mdk()
    res = synthesize_vipr(
      em;
      lp_optimizer = gpu_mock_opt,
      fallback_optimizer = nothing,
      primal_only = true,
    )
    @test res.verification.is_valid
    @test res.stats.bound_src_oracle == 0     # no bound step came from oracle duals
    @test oracle_pure(res.stats)
  end

  @testset "ε-optimality: RTP range [t, z*] certificate" begin
    em = _szeider_example() # z* = 5 at x = (1, 1)
    xs = ExactRational[1 // 1, 1 // 1]
    res = synthesize_vipr(em; x_star = xs, dual_target = 4 // 1, fallback_optimizer = nothing)
    @test res.status == :range_certified
    @test res.verification.is_valid
    @test res.verification.certified_lb == 4
    @test res.verification.certified_ub == 5
    @test_throws ArgumentError synthesize_vipr(em; x_star = xs, dual_target = 6 // 1)

    em_max = _small_mdk()
    exact = synthesize_vipr(em_max; fallback_optimizer = nothing)
    z = exact.obj_exact
    res_max = synthesize_vipr(
      em_max;
      x_star = exact.x_exact,
      dual_target = z + 1 // 2,
      fallback_optimizer = nothing,
    )
    @test res_max.status == :range_certified
    @test res_max.verification.is_valid
    @test res_max.verification.certified_lb == z
    @test res_max.verification.certified_ub == z + 1 // 2
  end

  @testset "Suboptimal witness is disproved by an exact-feasible improving point" begin
    jm = GenericModel{ExactRational}()
    @variable(jm, 0 <= u[1:2] <= 2, Int)
    @constraint(jm, u[1] + u[2] >= 1)
    @objective(jm, Min, u[1] + u[2])
    em = ExactModel(jm; name = "subopt_witness")
    err = try
      synthesize_vipr(em; x_star = ExactRational[2 // 1, 0 // 1], fallback_optimizer = nothing)
      nothing
    catch e
      e
    end
    @test err isa SuboptimalWitnessError
    if err isa SuboptimalWitnessError
      @test err.obj_claimed == 2
      @test err.obj_better < err.obj_claimed
      @test audit_primal(em, err.x_better).is_exact_feasible
    end
  end

  @testset "Reliability branching: integral-objective detection and row-heavy models" begin
    @test ExactMIPCertificates._obj_integral(_szeider_example())
    jm = GenericModel{ExactRational}()
    @variable(jm, z[1:2], Bin)
    @variable(jm, w >= 0)
    @constraint(jm, z[1] + z[2] + w >= 1)
    @objective(jm, Min, z[1] + z[2] + w)
    @test !ExactMIPCertificates._obj_integral(ExactModel(jm; name = "mixed_obj"))
    jm2 = GenericModel{ExactRational}()
    @variable(jm2, v[1:2], Bin)
    @constraint(jm2, v[1] + v[2] >= 1)
    @objective(jm2, Min, (1 // 2) * v[1] + v[2])
    @test !ExactMIPCertificates._obj_integral(ExactModel(jm2; name = "frac_obj"))

    # Set cover with > 150 conflict rows: exercises the row-heavy regime with strong branching
    rng = Random.MersenneTwister(7)
    nI, nS = 12, 24
    cov = [Set(i for i = 1:nI if rand(rng) < 0.3) for _ = 1:nS]
    for i = 1:nI
      any(c -> i in c, cov) || push!(cov[rand(rng, 1:nS)], i)
    end
    jm3 = GenericModel{ExactRational}()
    @variable(jm3, s[1:nS], Bin)
    for i = 1:nI
      @constraint(jm3, sum(s[j] for j = 1:nS if i in cov[j]) >= 1)
    end
    nconf = 0
    for j1 = 1:nS, j2 = (j1 + 1):nS
      if length(intersect(cov[j1], cov[j2])) >= 2 && nconf < 170
        @constraint(jm3, s[j1] + s[j2] <= 1)
        nconf += 1
      end
    end
    @objective(jm3, Min, sum(ExactRational(rand(rng, 1:20)) * s[j] for j = 1:nS))
    em3 = ExactModel(jm3; name = "sc_rowheavy")
    r_base = synthesize_vipr(em3; fallback_optimizer = nothing)
    r_sb = synthesize_vipr(em3; fallback_optimizer = nothing, strong_branching = true, propagate = true)
    @test r_base.verification.is_valid
    @test r_sb.verification.is_valid
    @test r_sb.obj_exact == r_base.obj_exact
  end

  @testset "verify_vipr rejects malformed indices explicitly" begin
    hdr = """
    VER 1.1
    VAR 1 x
    INT 1 0
    OBJ min 1 0 1
    """
    ok_txt = hdr * """
    CON 1 0
    c1 G 1 1 0 1
    RTP range 1 1
    SOL 1 s 1 0 1
    DER 1
    d1 G 1 1 0 1 { lin 1 0 1 } -1
    """
    @test verify_vipr(IOBuffer(ok_txt)).is_valid

    # Self/forward reference in a lin step
    fwd = replace(ok_txt, "{ lin 1 0 1 }" => "{ lin 1 1 1 }")
    r_fwd = verify_vipr(IOBuffer(fwd))
    @test !r_fwd.is_valid
    @test occursin("outside", r_fwd.failure_reason)

    # Negative reference
    neg = replace(ok_txt, "{ lin 1 0 1 }" => "{ lin 1 -1 1 }")
    @test !verify_vipr(IOBuffer(neg)).is_valid

    # Variable index out of range and duplicate variable in a constraint
    bad_var = replace(ok_txt, "c1 G 1 1 0 1" => "c1 G 1 1 5 1")
    r_bv = verify_vipr(IOBuffer(bad_var))
    @test !r_bv.is_valid
    @test occursin("out of range", r_bv.failure_reason)
    dup = replace(ok_txt, "c1 G 1 1 0 1" => "c1 G 1 2 0 1 0 1")
    r_dup = verify_vipr(IOBuffer(dup))
    @test !r_dup.is_valid
    @test occursin("duplicate", r_dup.failure_reason)

    # Invalid sense and rnd with an equality target
    bad_sense = replace(ok_txt, "c1 G 1 1 0 1" => "c1 X 1 1 0 1")
    @test !verify_vipr(IOBuffer(bad_sense)).is_valid
    rnd_e = replace(ok_txt, "d1 G 1 1 0 1 { lin 1 0 1 }" => "d1 E 1 1 0 1 { rnd 1 0 1 }")
    @test !verify_vipr(IOBuffer(rnd_e)).is_valid

    # uns referencing a future index
    uns_fwd = hdr * """
    CON 1 0
    c1 G 1 1 0 1
    RTP range 1 1
    SOL 1 s 1 0 1
    DER 1
    d1 G 1 1 0 1 { uns 3 4 5 6 } -1
    """
    @test !verify_vipr(IOBuffer(uns_fwd)).is_valid

    # Truncated file
    @test !verify_vipr(IOBuffer("VER 1.1\nVAR 1")).is_valid
  end

  @testset "MIP gap reaches the oracle (MOI attribute or solver parameter)" begin
    em = _szeider_example()
    st, x, info = ExactMIPCertificates._solve_initial_mip_oracle(em, HiGHS.Optimizer; mip_rel_gap = 0.0)
    @test st == :optimal
    @test info.rel_gap_set && info.rel_gap_via === :moi
    @test info.abs_gap_via === :none && !info.abs_gap_set
    # COPT.jl rejects MOI.RelativeGapTolerance; its own parameter must be used instead
    @test ExactMIPCertificates._RAW_GAP_PARAMS["COPT"] == (rel = "RelGap", abs = "AbsGap")
  end

  @testset "Root probe records why the margin is missing; stats_out survives a throw" begin
    for em in (_szeider_example(), _small_mdk())
      for (prop, cuts) in ((false, 0), (true, 0), (true, 2))
        st = VORCStats()
        res = synthesize_vipr(em; fallback_optimizer = nothing, root_margin_probe = true,
                              propagate = prop, cut_rounds = cuts, stats_out = st)
        @test res.stats === st
        @test st.root_probe_skip in (:ok, :no_root_lp, :lp_infeasible, :no_witness_bound,
                                     :empty_objective, :no_cascade_level)
        @test (st.root_probe_skip === :ok) == isfinite(st.root_margin)
        st.root_probe_skip === :no_root_lp && @test st.root_lp_status === :none
      end
    end
    st = VORCStats()
    res = synthesize_vipr(_small_mdk(); fallback_optimizer = nothing)
    @test res.stats.root_probe_skip === :not_requested
    # The running example needs 3 nodes; with a limit of 1 the caller still sees the counters and
    # the root diagnostics of the partial run
    st = VORCStats()
    @test_throws ErrorException synthesize_vipr(_szeider_example(); fallback_optimizer = nothing,
                                                root_margin_probe = true, max_nodes = 1,
                                                stats_out = st)
    @test st.num_bnb_nodes >= 1
    @test st.root_probe_skip in (:ok, :no_cascade_level)
    @test st.root_lp_status !== :none
  end

  @testset "Exact projected Farkas repair cancels the residual on unbounded columns" begin
    # Free x1, x2:  x1 + x2 >= 3  and  q x1 + q x2 <= 2q  with q = 1 + 7e-19, so the exact ray
    # (1, -1/q) is not representable in Float64 and rounding leaves a residual on free columns.
    q = ExactRational(big(10)^19 + 7, big(10)^19)
    jm = GenericModel{ExactRational}()
    @variable(jm, x[1:2])
    @constraint(jm, x[1] + x[2] >= 3)
    @constraint(jm, q * x[1] + q * x[2] <= 2 * q)
    @objective(jm, Min, x[1])
    em = ExactModel(jm; name = "proj_farkas")
    vb = VIPRBuilder(em)
    i1 = vb.lin_row_to_vipr[(1, 'G')]
    i2 = vb.lin_row_to_vipr[(2, 'L')]
    bm = ExactMIPCertificates._vorc_default_bound_map(vb)
    @test all(b -> b == (-1, -1), bm)
    ray = Dict{Int, Float64}(i1 => 1.0, i2 => -1.0)
    casc = ExactMIPCertificates._exact_projected_farkas(vb, ray, bm)
    @test casc !== nothing
    ((cs, lhs, rhs, terms), _, _) = casc
    @test cs == 'G' && isempty(lhs) && rhs > 0
    # The returned multipliers reproduce 0 >= rhs exactly
    acc = Dict{Int, ExactRational}()
    tot = zero(ExactRational)
    for (idx0, lam) in terms
      con = ExactMIPCertificates._get_vipr_con(vb, idx0)
      for (j, a) in con.coeffs
        acc[j] = get(acc, j, zero(ExactRational)) + lam * a
      end
      tot += lam * con.rhs
    end
    @test all(iszero, values(acc)) && tot == rhs
  end
end
