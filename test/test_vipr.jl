@testset "VIPR 1.0/1.1 Proof Certificates & MIPLIB Cache Safety" begin
  @testset "VIPR 1.0 optimality proof (CG cut + integer disjunction unsplitting + SOL)" begin
    # Classic fractional triangle IP:
    # min -x1 - x2
    # s.t. 2 x1 + 2 x2 <= 3   (c1)
    #      0 <= x1, x2 <= 1,  x1, x2 in Z
    # LP optimum is (3/4, 3/4) with value -3/2, while integer optimum is 1 (value -1)!
    # CG cut: 1/2 * (2 x1 + 2 x2 <= 3) => x1 + x2 <= floor(3/2) = 1 => -x1 - x2 >= -1!
    mps_cg = """
NAME          CGTriangle
ROWS
 N  OBJ
 L  c1
COLUMNS
    MARK0     'MARKER'  'INTORG'
    x1        OBJ               -1.0    c1                 2.0
    x2        OBJ               -1.0    c1                 2.0
    MARK1     'MARKER'  'INTEND'
RHS
    rhs       c1                 3.0
BOUNDS
 BV bnd       x1
 BV bnd       x2
ENDATA
"""
    em = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_cg))
    end

    vb = VIPRBuilder(em)
    set_vipr_bound_target!(vb; lb = -1, ub = -1)
    add_vipr_solution!(vb, "opt_sol", [1 // 1, 0 // 1])

    c1_idx = vb.lin_row_to_vipr[(1, 'L')]
    cg_idx = add_cg_round!(vb, 'L', [(c1_idx, 1 // 2)]; name = "cg_cut")
    add_lincomb!(vb, 'G', [(cg_idx, -1 // 1)]; name = "obj_lb")

    mktempdir() do tmp
      vpath = joinpath(tmp, "triangle.vipr.gz")
      write_vipr(vpath, vb)
      vrep = verify_vipr(vpath)
      @test vrep.is_valid
      @test vrep.rtp_kind == :range
      @test vrep.certified_lb == -1 // 1
      @test vrep.certified_ub == -1 // 1
    end

    mps_inf_ip = """
NAME          OddEvenInf
ROWS
 N  OBJ
 E  c1
COLUMNS
    x1        OBJ                1.0    c1                 2.0
RHS
    rhs       c1                 1.0
BOUNDS
 BV bnd       x1
ENDATA
"""
    em_inf = with_logger(Logging.NullLogger()) do
      load_exact_model(IOBuffer(mps_inf_ip))
    end
    vb_inf = VIPRBuilder(em_inf)
    set_vipr_infeasible_target!(vb_inf)
    eq_idx = vb_inf.lin_row_to_vipr[(1, 'E')]

    l1 = add_assumption!(vb_inf, Dict(1 => 1), 'L', 0; name = "branch_x1_le_0")
    i1 = add_lincomb!(vb_inf, 'G', [(eq_idx, 1), (l1, -2)]; name = "absurd_b1")
    l2 = add_assumption!(vb_inf, Dict(1 => 1), 'G', 1; name = "branch_x1_ge_1")
    i2 = add_lincomb!(vb_inf, 'G', [(eq_idx, -1), (l2, 2)]; name = "absurd_b2")
    add_unsplit!(vb_inf, Dict{Int, ExactRational}(), 'G', 1, i1, l1, i2, l2; name = "root_absurd")

    mktempdir() do tmp
      ipath = joinpath(tmp, "infeas.vipr")
      write_vipr(ipath, vb_inf)
      irep = verify_vipr(ipath)
      @test irep.is_valid
      @test irep.rtp_kind == :infeasible

      fake_html = joinpath(tmp, "redirect.sol.gz.part")
      write(fake_html, "<!DOCTYPE html><html><body>Redirect</body></html>")
      @test_throws ArgumentError ExactMIPCertificates._verify_gzip_header(
        fake_html,
        "https://miplib.zib.de/downloads/solutions/fake/1/fake.sol.gz",
      )
      @test !isfile(fake_html)
    end
  end
end
