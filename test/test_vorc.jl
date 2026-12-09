# Mock MOI optimizer replicating cuOpt.Optimizer's exact basis-free first-order contract:
# - throws MOI.UnsupportedAttribute on VariableBasisStatus, ConstraintBasisStatus, ConstraintPrimal
# - injects deterministic ~1e-7 PDLP-like primal/dual perturbation and interior 1e-11 dual noise
mutable struct _BasisFreePDLPMock <: MathOptInterface.AbstractOptimizer
  inner::HiGHS.Optimizer
  noise::Float64
end
_BasisFreePDLPMock(; noise::Float64 = 1e-7) = _BasisFreePDLPMock(HiGHS.Optimizer(), noise)

MathOptInterface.is_empty(m::_BasisFreePDLPMock) = MathOptInterface.is_empty(m.inner)
MathOptInterface.empty!(m::_BasisFreePDLPMock) = MathOptInterface.empty!(m.inner)
MathOptInterface.supports_incremental_interface(::_BasisFreePDLPMock) = true
MathOptInterface.copy_to(m::_BasisFreePDLPMock, src::MathOptInterface.ModelLike) =
  MathOptInterface.Utilities.default_copy_to(m, src)
MathOptInterface.optimize!(m::_BasisFreePDLPMock) = MathOptInterface.optimize!(m.inner)
MathOptInterface.add_variable(m::_BasisFreePDLPMock) = MathOptInterface.add_variable(m.inner)
MathOptInterface.add_variables(m::_BasisFreePDLPMock, n::Int) =
  MathOptInterface.add_variables(m.inner, n)
MathOptInterface.is_valid(m::_BasisFreePDLPMock, idx::MathOptInterface.Index) =
  MathOptInterface.is_valid(m.inner, idx)
MathOptInterface.delete(m::_BasisFreePDLPMock, idx::MathOptInterface.Index) =
  MathOptInterface.delete(m.inner, idx)
MathOptInterface.supports_constraint(
  m::_BasisFreePDLPMock,
  ::Type{F},
  ::Type{S},
) where {F <: MathOptInterface.AbstractFunction, S <: MathOptInterface.AbstractSet} =
  MathOptInterface.supports_constraint(m.inner, F, S)
MathOptInterface.add_constraint(
  m::_BasisFreePDLPMock,
  f::MathOptInterface.AbstractFunction,
  s::MathOptInterface.AbstractSet,
) = MathOptInterface.add_constraint(m.inner, f, s)
MathOptInterface.supports(
  m::_BasisFreePDLPMock,
  attr::Union{MathOptInterface.AbstractModelAttribute, MathOptInterface.AbstractOptimizerAttribute},
) = MathOptInterface.supports(m.inner, attr)
MathOptInterface.supports(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.AbstractVariableAttribute,
  ::Type{MathOptInterface.VariableIndex},
) = MathOptInterface.supports(m.inner, attr, MathOptInterface.VariableIndex)
MathOptInterface.supports(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.AbstractConstraintAttribute,
  ::Type{C},
) where {C <: MathOptInterface.ConstraintIndex} = MathOptInterface.supports(m.inner, attr, C)
MathOptInterface.set(
  m::_BasisFreePDLPMock,
  attr::Union{MathOptInterface.AbstractModelAttribute, MathOptInterface.AbstractOptimizerAttribute},
  val,
) = MathOptInterface.set(m.inner, attr, val)
MathOptInterface.set(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.AbstractVariableAttribute,
  v::MathOptInterface.VariableIndex,
  val,
) = MathOptInterface.set(m.inner, attr, v, val)
MathOptInterface.set(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.AbstractConstraintAttribute,
  c::MathOptInterface.ConstraintIndex,
  val,
) = MathOptInterface.set(m.inner, attr, c, val)
MathOptInterface.set(
  m::_BasisFreePDLPMock,
  ::MathOptInterface.ConstraintSet,
  c::MathOptInterface.ConstraintIndex{F, S},
  s::S,
) where {F, S} = MathOptInterface.set(m.inner, MathOptInterface.ConstraintSet(), c, s)
MathOptInterface.get(
  m::_BasisFreePDLPMock,
  attr::Union{MathOptInterface.AbstractModelAttribute, MathOptInterface.AbstractOptimizerAttribute},
) = MathOptInterface.get(m.inner, attr)
MathOptInterface.get(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.AbstractVariableAttribute,
  v::MathOptInterface.VariableIndex,
) = MathOptInterface.get(m.inner, attr, v)
MathOptInterface.get(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.AbstractConstraintAttribute,
  c::MathOptInterface.ConstraintIndex,
) = MathOptInterface.get(m.inner, attr, c)

MathOptInterface.get(
  ::_BasisFreePDLPMock,
  attr::MathOptInterface.VariableBasisStatus,
  ::MathOptInterface.VariableIndex,
) = throw(MathOptInterface.UnsupportedAttribute(attr))
MathOptInterface.get(
  ::_BasisFreePDLPMock,
  attr::MathOptInterface.ConstraintBasisStatus,
  ::MathOptInterface.ConstraintIndex,
) = throw(MathOptInterface.UnsupportedAttribute(attr))
MathOptInterface.get(
  ::_BasisFreePDLPMock,
  attr::MathOptInterface.ConstraintPrimal,
  ::MathOptInterface.ConstraintIndex,
) = throw(MathOptInterface.UnsupportedAttribute(attr))

function MathOptInterface.get(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.VariablePrimal,
  v::MathOptInterface.VariableIndex,
)
  val = MathOptInterface.get(m.inner, attr, v)
  return val + m.noise * (isodd(v.value) ? 1.0 : -0.7)
end
function MathOptInterface.get(
  m::_BasisFreePDLPMock,
  attr::MathOptInterface.ConstraintDual,
  c::MathOptInterface.ConstraintIndex,
)
  d = MathOptInterface.get(m.inner, attr, c)
  abs(d) == 0.0 && return 1e-11 * (isodd(c.value) ? 1.0 : -1.0)
  return d * (1.0 + m.noise * (isodd(c.value) ? 0.5 : -0.5))
end

@testset "Stefan Szeider (CP 2026) VORC Black-Box VIPR Synthesis" begin
  @testset "Continued-fraction bounded-denominator rationalization" begin
    @test continued_fraction_rational(0.0, 1_000_000) == 0 // 1
    @test continued_fraction_rational(0.5, 1_000_000) == 1 // 2
    @test continued_fraction_rational(0.333333333, 1_000_000) == 1 // 3
    @test continued_fraction_rational(-0.25, 1_000_000) == -1 // 4
    @test continued_fraction_rational(2.0 / 3.0, 1_000_000) == 2 // 3
    @test continued_fraction_rational(-5.0 / 3.0, 1_000_000) == -5 // 3

    # Verify Int128 safety at max_denom = 10^18 (highest cascade level)
    q_pi = continued_fraction_rational(Float64(pi), VORC_CASCADE_DENOMS[end])
    @test abs(Float64(q_pi) - Float64(pi)) < 1e-15
    @test_throws ArgumentError continued_fraction_rational(NaN, 1_000_000)
    @test_throws ArgumentError continued_fraction_rational(Inf, 1_000_000)
  end

  @testset "Szeider (2026, pp. 6–7) Running Example: 8-step binary VIPR proof" begin
    # min 2 x1 + 3 x2  s.t.  3 x1 + 2 x2 >= 4,  x1, x2 in {0, 1}
    # Unique optimal solution (x1, x2) = (1, 1) with z* = 5.
    mps_szeider = """
NAME SzeiderRunningExample
ROWS
 N OBJ
 G C4
COLUMNS
 x1 OBJ 2 C4 3
 x2 OBJ 3 C4 2
RHS
 rhs C4 4
BOUNDS
 BV bnd x1
 BV bnd x2
ENDATA
"""
    em_sz = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_szeider))
    end

    mktempdir() do tmp
      vipr_file = joinpath(tmp, "szeider_pp6_7.vipr")
      res = synthesize_vipr(em_sz; vipr_path = vipr_file, verify = true)

      @test res.status == :optimal_certified
      @test res.obj_exact == 5 // 1
      @test res.x_exact == ExactRational[1 // 1, 1 // 1]
      @test res.verification !== nothing && res.verification.is_valid

      # Verify exact structural correspondence with Szeider pp. 6–7:
      # 3 B&B nodes (root, left child x2 <= 0 Farkas, right child x2 >= 1 bound+rnd),
      # 8 DER lines (D0..D7: 3 lin, 2 rnd, 2 asm, 1 uns), all solved at lowest cascade level (D = 10^6)!
      @test res.stats.num_bnb_nodes == 3
      @test length(res.builder.derivations) == 8
      @test res.stats.num_lin_steps == 3
      @test res.stats.num_rnd_steps == 2
      @test res.stats.num_asm_steps == 2
      @test res.stats.num_uns_steps == 1
      @test res.stats.cascade_count == 0
      @test res.stats.max_cascade_denom == 1_000_000

      # Check denominators <= 3 across all derived {lin} multipliers, matching p. 7 of Szeider (2026)
      for d in res.builder.derivations
        if d.rule == :lin
          for (_, mult) in d.terms
            @test denominator(mult) <= 3
          end
        end
      end

      # Check VIPR 1.1 OBJ shorthand and independent file re-verification
      txt = read(vipr_file, String)
      @test occursin("VER 1.1", txt)
      @test occursin("RTP range 5 5", txt)
      @test occursin(" OBJ {", txt)
      v_disk = verify_vipr(vipr_file)
      @test v_disk.is_valid
      @test v_disk.certified_lb == 5 // 1
      @test v_disk.certified_ub == 5 // 1

      # Also verify VIPR 1.0 serialization compatibility (explicit LHS instead of OBJ shorthand)
      vipr_v10 = joinpath(tmp, "szeider_v10.vipr.gz")
      write_vipr(vipr_v10, res.builder; version = "1.0")
      @test verify_vipr(vipr_v10).is_valid
    end
  end

  @testset "Mixed-Integer Continuous SOL Rationalization + Free-Variable Elimination" begin
    # MIP with non-dyadic continuous variable y and free continuous variable w:
    # min 3 z + 7 y + 0 w
    # s.t. 2 z + 3 y >= 4
    #      w - y == 2       (w is FR / free! Tests Step 2 free-variable constraint elimination)
    #      z in {0, 1, 2},  y >= 0
    # Integer choices:
    # - z = 0 => 3 y >= 4 => y = 4/3, w = 10/3 => obj = 28/3 = 9.333...
    # - z = 1 => 3 y >= 2 => y = 2/3, w = 8/3  => obj = 3 + 14/3 = 23/3 = 7.666...
    # - z = 2 => 3 y >= 0 => y = 0,   w = 2    => obj = 6 (unique optimum, non-trivial B&B!)
    mps_mip = """
NAME MixedFreeVORC
ROWS
 N OBJ
 G c1
 E c2
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    z         OBJ       3.0            c1        2.0
    MARK0001  'MARKER'                 'INTEND'
    y         OBJ       7.0            c1        3.0
    y         c2        -1.0
    w         c2        1.0
RHS
    rhs       c1        4.0            c2        2.0
BOUNDS
 UP bnd       z         2.0
 FR bnd       w
ENDATA
"""
    em_mip = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_mip))
    end
    res_mip = synthesize_vipr(em_mip; search = :bestfs, strong_branching = true, verify = true)
    @test res_mip.status == :optimal_certified
    @test res_mip.obj_exact == 6 // 1
    @test res_mip.x_exact == ExactRational[2 // 1, 0 // 1, 2 // 1]
    @test res_mip.verification.is_valid
  end

  @testset "Maximization ILP with Root Propagation & Nonzero c0 Offset" begin
    # max 10 + 5 x1 + 4 x2  s.t.  6 x1 + 4 x2 <= 24,  x1 + 2 x2 <= 6,  x1, x2 in Z_+ (unbounded UP in BOUNDS!)
    # Certified root propagation (`propagate = true`) must deduce finite upper bounds x1 <= 4, x2 <= 3
    # inside VIPR before B&B!
    # Feasible integers: (3, 1) -> 10 + 19 = 29; (2, 2) -> 10 + 18 = 28; (4, 0) -> 10 + 20 = 30 (optimal!)
    mps_max = """
NAME MaxPropVORC
OBJSENSE MAX
ROWS
 N OBJ
 L c1
 L c2
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x1        OBJ       5              c1        6
    x1        c2        1
    x2        OBJ       4              c1        4
    x2        c2        2
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs       OBJ       -10
    rhs       c1        24             c2        6
BOUNDS
 PL bnd       x1
 PL bnd       x2
ENDATA
"""
    em_max = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_max))
    end
    @test em_max.objsense == :max
    @test em_max.c0 == 10 // 1

    res_max = synthesize_vipr(em_max; propagate = true, search = :dfs, verify = true)
    @test res_max.status == :optimal_certified
    @test res_max.obj_exact == 30 // 1
    @test res_max.stats.num_propagated_bounds >= 2
    @test res_max.verification.is_valid
  end

  @testset "MIP Infeasibility Certificate (`RTP infeas`) with Feasible LP Relaxation" begin
    # LP-feasible but integer-infeasible binary system:
    # 2 x1 + 2 x2 == 3,  x1, x2 in {0, 1}  (LP feasible at x1 = 1, x2 = 1/2!)
    mps_inf = """
NAME InfeasMIPVORC
ROWS
 N OBJ
 E c1
COLUMNS
 x1 OBJ 1 c1 2
 x2 OBJ 1 c1 2
RHS
 rhs c1 3
BOUNDS
 BV bnd x1
 BV bnd x2
ENDATA
"""
    em_inf = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_inf))
    end
    mktempdir() do tmp
      inf_vipr = joinpath(tmp, "infeas_mip.vipr")
      # Let synthesize_vipr auto-detect MIP infeasibility from HiGHS and construct RTP infeas proof!
      res_inf = synthesize_vipr(em_inf; vipr_path = inf_vipr, verify = true)
      @test res_inf.status == :infeasible_certified
      @test res_inf.verification.is_valid
      @test res_inf.verification.rtp_kind == :infeasible
      @test occursin("RTP infeas", read(inf_vipr, String))
    end
  end

  @testset "Neumaier & Shcherbina (2004) Pathological 20-var MIP (`ns20`) VIPR Optimality Proof" begin
    ns20 = neumaier_shcherbina_mip(; n = 20, s = 6)
    x_true = ExactRational[isodd(j) ? 1 // 1 : 2 // 1 for j = 1:20]
    res_ns = synthesize_vipr(
      ns20;
      x_star = x_true,
      propagate = true,
      strong_branching = true,
      verify = true,
    )
    @test res_ns.status == :optimal_certified
    @test res_ns.obj_exact == -2 // 1
    @test res_ns.verification !== nothing && res_ns.verification.is_valid
  end

  @testset "Root Cutting Planes: Construction A (2-line CG) & Construction B (5-line GMI)" begin
    # 1. Construction A (:cg) on Szeider pp. 6–7 running example:
    #    1 fractional-shift CG cut (x1 + x2 >= 2) solves the problem at the ROOT NODE (1 B&B node,
    #    ZERO branching assumptions!) in fewer DER lines than pure VORC's 8-step tree!
    mps_sz = """
NAME SzeiderWithCG
ROWS
 N OBJ
 G C4
COLUMNS
 x1 OBJ 2 C4 3
 x2 OBJ 3 C4 2
RHS
 rhs C4 4
BOUNDS
 BV bnd x1
 BV bnd x2
ENDATA
"""
    em_sz = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_sz))
    end
    res_cg = synthesize_vipr(em_sz; cut_rounds = 3, cut_mode = :cg, verify = true)
    @test res_cg.status == :optimal_certified
    @test res_cg.obj_exact == 5 // 1
    @test res_cg.stats.num_cg_cuts >= 1
    @test res_cg.stats.num_bnb_nodes == 1
    @test res_cg.stats.num_asm_steps == 0
    @test res_cg.verification.is_valid

    # 2. Construction B (:gmi) on a Mixed-Integer Program with continuous y >= 0 and free w:
    #    min 3 z + 7 y  s.t.  2 z + 3 y >= 4, w - y == 2, z in {0, 1, 2}, y >= 0, w free
    #    LP optimum has y = 0, z = 2? Wait: test a MIP with fractional LP optimum z* = 3/2, y* = 0:
    #    min 2 z + 10 y  s.t.  2 z + 5 y >= 3,  w - y == 1,  z in {0, 1, 2},  y >= 0, w free
    #    - LP optimum: y = 0, z = 3/2 (obj = 3.0)
    #    - Integer z = 1 => 5 y >= 1 => y = 1/5 => obj = 2 + 2 = 4
    #    - Integer z = 2 => y = 0   => obj = 4 (OPT = 4!)
    #    One 5-line GMI cut on z + 5/2 y >= 3/2 derives z + 5 y >= 2 (valid for both z <= 1 and z >= 2!),
    #    raising the root LP bound directly to 4.0 and closing at the ROOT NODE (1 B&B node)!
    mps_gmi = """
NAME MixedGMIRoot
ROWS
 N OBJ
 G c1
 E c2
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    z         OBJ       2.0            c1        2.0
    MARK0001  'MARKER'                 'INTEND'
    y         OBJ       10.0           c1        5.0
    y         c2        -1.0
    w         c2        1.0
RHS
    rhs       c1        3.0            c2        1.0
BOUNDS
 UP bnd       z         2.0
 FR bnd       w
ENDATA
"""
    em_gmi = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_gmi))
    end
    res_gmi = synthesize_vipr(em_gmi; cut_rounds = 2, cut_mode = :gmi, verify = true)
    @test res_gmi.status == :optimal_certified
    @test res_gmi.obj_exact == 4 // 1
    @test res_gmi.stats.num_gmi_cuts >= 1
    @test res_gmi.stats.num_bnb_nodes == 1
    @test res_gmi.verification.is_valid

    # 3. GCD Strengthening (3 x1 + 6 x2 -> x1 + 2 x2 >= 2) + Active-Cut DAG Compression via ExactModel(JuMP):
    jm_gcd = GenericModel{ExactRational}()
    @variable(jm_gcd, 0 <= x_g[1:2] <= 3, Int)
    @constraint(jm_gcd, 2 * x_g[1] + 6 * x_g[2] >= 3)
    @constraint(jm_gcd, 6 * x_g[1] + 2 * x_g[2] >= 3)
    @objective(jm_gcd, Min, x_g[1] + x_g[2])
    em_gcd = ExactModel(jm_gcd; name = "GCDSymmetric")
    res_gcd = synthesize_vipr(
      em_gcd;
      cut_rounds = 2,
      cut_mode = :cg,
      active_cuts_only = true,
      verify = true,
    )
    @test res_gcd.status == :optimal_certified
    @test res_gcd.obj_exact == 2 // 1
    @test res_gcd.stats.num_bnb_nodes == 1
    @test res_gcd.stats.num_asm_steps == 0
    @test res_gcd.verification.is_valid
  end

  @testset "Zero-Objective Feasibility MIP (`c == 0`) & Unpropagated 1-Node Early Check" begin
    # Pure feasibility MIP where x = 0 is infeasible and LP optimum is fractional with empty duals:
    # min 0  s.t.  2 x1 + 2 x2 >= 3,  x1, x2 in {0, 1}
    jm_z = GenericModel{ExactRational}()
    @variable(jm_z, x_z[1:2], Bin)
    @constraint(jm_z, 2 * x_z[1] + 2 * x_z[2] >= 3)
    @objective(jm_z, Min, zero(ExactRational))
    em_z = ExactModel(jm_z; name = "ZeroObjFeasibility")

    for (srch, prop, cuts) in ((:dfs, false, 0), (:dfs, true, 3), (:bestfs, false, 0))
      res_z =
        synthesize_vipr(em_z; search = srch, propagate = prop, cut_rounds = cuts, verify = true)
      @test res_z.status == :optimal_certified
      @test res_z.obj_exact == 0 // 1
      @test res_z.stats.num_bnb_nodes == 1
      @test length(res_z.builder.derivations) == 1
      @test res_z.verification !== nothing && res_z.verification.is_valid
    end
  end

  @testset "Basis-Free / GPU First-Order Oracle Compatibility (cuOpt MOI Contract)" begin
    gpu_mock_opt = () -> _BasisFreePDLPMock(; noise = 1e-7)

    # 1. Basis-free rationalize_primal on non-dyadic continuous + free variable MIP (y = 2/3, w = 8/3)
    jm_rat = GenericModel{ExactRational}()
    @variable(jm_rat, 0 <= z_r <= 2, Int)
    @variable(jm_rat, y_r >= 0)
    @variable(jm_rat, w_r)
    @constraint(jm_rat, 2 * z_r + 3 * y_r >= 4)
    @constraint(jm_rat, w_r - y_r == 2)
    @objective(jm_rat, Min, 3 * z_r + 7 * y_r)
    em_rat = ExactModel(jm_rat; name = "BasisFreeRat")

    # Fix z_r = 1 => continuous LP optimum is non-dyadic y_r = 2/3, w_r = 8/3
    rep_bf = rationalize_primal(
      em_rat,
      ExactRational[1 // 1, 666_667 // 1_000_000, 2_666_667 // 1_000_000];
      lp_optimizer = gpu_mock_opt,
    )
    @test rep_bf.audit.is_exact_feasible
    @test rep_bf.x_exact == ExactRational[1 // 1, 2 // 3, 8 // 3]

    # 2. Basis-free Construction A (2-line CG cut) on pure-integer Szeider running example
    jm_cg_bf = GenericModel{ExactRational}()
    @variable(jm_cg_bf, x_bf[1:2], Bin)
    @constraint(jm_cg_bf, 3 * x_bf[1] + 2 * x_bf[2] >= 4)
    @objective(jm_cg_bf, Min, 2 * x_bf[1] + 3 * x_bf[2])
    em_cg_bf = ExactModel(jm_cg_bf; name = "BasisFreeCG")
    res_cg_bf = synthesize_vipr(
      em_cg_bf;
      lp_optimizer = gpu_mock_opt,
      mip_optimizer = gpu_mock_opt,
      cut_rounds = 3,
      cut_mode = :cg,
      verify = true,
    )
    @test res_cg_bf.status == :optimal_certified
    @test res_cg_bf.obj_exact == 5 // 1
    @test res_cg_bf.stats.num_cg_cuts >= 1
    @test res_cg_bf.stats.num_bnb_nodes == 1
    @test res_cg_bf.verification.is_valid

    # 3. Basis-free Construction B (5-line GMI cut) + continuous witness on mixed-integer MIP
    jm_gmi_bf = GenericModel{ExactRational}()
    @variable(jm_gmi_bf, 0 <= z_g <= 2, Int)
    @variable(jm_gmi_bf, y_g >= 0)
    @variable(jm_gmi_bf, w_g)
    @constraint(jm_gmi_bf, 2 * z_g + 5 * y_g >= 3)
    @constraint(jm_gmi_bf, w_g - y_g == 1)
    @objective(jm_gmi_bf, Min, 2 * z_g + 10 * y_g)
    em_gmi_bf = ExactModel(jm_gmi_bf; name = "BasisFreeGMI")
    res_gmi_bf = synthesize_vipr(
      em_gmi_bf;
      lp_optimizer = gpu_mock_opt,
      mip_optimizer = gpu_mock_opt,
      cut_rounds = 2,
      cut_mode = :gmi,
      verify = true,
    )
    @test res_gmi_bf.status == :optimal_certified
    @test res_gmi_bf.obj_exact == 4 // 1
    @test res_gmi_bf.stats.num_gmi_cuts >= 1
    @test res_gmi_bf.stats.num_bnb_nodes == 1
    @test res_gmi_bf.verification.is_valid

    # 4. Basis-free multi-node B&B (:bestfs + strong branching + propagation) and infeasibility proof
    res_mip_bf = synthesize_vipr(
      em_rat;
      lp_optimizer = gpu_mock_opt,
      mip_optimizer = gpu_mock_opt,
      search = :bestfs,
      strong_branching = true,
      propagate = true,
      verify = true,
    )
    @test res_mip_bf.status == :optimal_certified
    @test res_mip_bf.obj_exact == 6 // 1
    @test res_mip_bf.verification.is_valid

    jm_inf_bf = GenericModel{ExactRational}()
    @variable(jm_inf_bf, x_ibf[1:2], Bin)
    @constraint(jm_inf_bf, 2 * x_ibf[1] + 2 * x_ibf[2] == 3)
    @objective(jm_inf_bf, Min, x_ibf[1] + x_ibf[2])
    em_inf_bf = ExactModel(jm_inf_bf; name = "BasisFreeInfeas")
    res_inf_bf = synthesize_vipr(
      em_inf_bf;
      lp_optimizer = gpu_mock_opt,
      mip_optimizer = gpu_mock_opt,
      cut_rounds = 2,
      verify = true,
    )
    @test res_inf_bf.status == :infeasible_certified
    @test res_inf_bf.verification.is_valid

    # 5. Basis-free zero-objective feasibility MIP with active_cuts_only = true
    jm_z_bf = GenericModel{ExactRational}()
    @variable(jm_z_bf, x_zbf[1:2], Bin)
    @constraint(jm_z_bf, 2 * x_zbf[1] + 2 * x_zbf[2] >= 3)
    @objective(jm_z_bf, Min, zero(ExactRational))
    em_z_bf = ExactModel(jm_z_bf; name = "BasisFreeZeroObj")
    res_zero_bf = synthesize_vipr(
      em_z_bf;
      lp_optimizer = gpu_mock_opt,
      mip_optimizer = gpu_mock_opt,
      cut_rounds = 3,
      active_cuts_only = true,
      verify = true,
    )
    @test res_zero_bf.status == :optimal_certified
    @test res_zero_bf.verification.is_valid
  end

  @testset "High-Denominator GMI Split Cut & Root LP Reuse Regressions" begin
    # 1. Mixed-integer split with coefficients > 10^5 where CG cannot separate (continuous y)
    #    and Construction B (5-line GMI) closes the entire gap at the root in 1 B&B node
    jm_hd = GenericModel{ExactRational}()
    @variable(jm_hd, x_hd, Bin)
    @variable(jm_hd, y_hd >= 0)
    @constraint(jm_hd, -200_003 * x_hd + 400_007 * y_hd >= -100_001)
    @objective(jm_hd, Min, -x_hd + 10 * y_hd)
    em_hd = ExactModel(jm_hd; name = "HighDenomGMI")

    res_hd = synthesize_vipr(
      em_hd;
      cut_rounds = 3,
      cut_mode = :auto,
      propagate = true,
      strong_branching = true,
      verify = true,
    )
    @test res_hd.status == :optimal_certified
    @test res_hd.obj_exact == 0 // 1
    @test res_hd.stats.num_gmi_cuts >= 1
    @test res_hd.stats.num_bnb_nodes == 1
    @test res_hd.verification.is_valid

    # 2. LP-tight exemplar solves root LP exactly once even when propagate + cut_rounds + strong_branching are all enabled
    jm_t1 = GenericModel{ExactRational}()
    @variable(jm_t1, x_t1[1:2], Bin)
    @constraint(jm_t1, x_t1[1] + x_t1[2] <= 1)
    @objective(jm_t1, Max, 2 * x_t1[1] + x_t1[2])
    em_t1 = ExactModel(jm_t1; name = "SingleRootLPSolve")

    res_t1 = synthesize_vipr(
      em_t1;
      propagate = true,
      cut_rounds = 5,
      strong_branching = true,
      verify = true,
    )
    @test res_t1.status == :optimal_certified
    @test res_t1.obj_exact == 2 // 1
    @test res_t1.stats.num_bnb_nodes == 1
    @test res_t1.stats.num_lp_solves == 1
    @test res_t1.verification.is_valid
  end
end
