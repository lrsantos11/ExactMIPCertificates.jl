using Test
using Logging
using Random
using LinearAlgebra
using SparseArrays
using JuMP
import MathOptInterface
using HiGHS
using IntervalArithmetic
using ExactMIPCertificates

@testset "ExactMIPCertificates.jl" begin
  include("test_neumaier_shcherbina.jl")
  include("test_primal_and_indicators.jl")
  include("test_vipr.jl")
  include("test_vorc.jl")
  include("test_provenance.jl")
end
