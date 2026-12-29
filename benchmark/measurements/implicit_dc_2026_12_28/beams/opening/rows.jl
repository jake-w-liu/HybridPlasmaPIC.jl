using HybridPlasmaPIC, FFTW, LinearAlgebra, Test
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using Main.TestSupport
@show VERSION Base.JLOptions().opt_level Sys.CPU_NAME Threads.nthreads() FFTW.get_num_threads()
source = joinpath(pwd(), "test", "models", "implicit_em.jl")
code = read(source, String)
start = first(findfirst("@testset \"Counterstreaming markers", code))
stop = first(findfirst("@testset \"Longitudinal means", code))
Base.include_string(Main, code[start:prevind(code, stop)], source)
