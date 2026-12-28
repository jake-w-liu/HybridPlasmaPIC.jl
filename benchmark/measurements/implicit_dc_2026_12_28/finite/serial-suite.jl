using Test, HybridPlasmaPIC, FFTW, LinearAlgebra, Serialization
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
@testset "P18 Serial ordinary solves, rollover, and restart" begin
    mod = @eval(Main, module SerialCases end)
    Base.include(mod, joinpath(pwd(), "test/models/implicit_em.jl"))
end
@testset "P18 Signed moment checks" begin
    mod = @eval(Main, module MomentCases end)
    Base.include(mod, joinpath(pwd(), "test/models/implicit_em_moments.jl"))
end
