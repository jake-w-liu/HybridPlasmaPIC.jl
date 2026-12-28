using Test, HybridPlasmaPIC, FFTW, LinearAlgebra
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
for file in ("implicit_em", "implicit_em_moments", "spectral_projection", "full_pic")
    @testset "P18 $file" begin
        name = Symbol("Cases_" * file)
        mod = @eval(Main, module $name end)
        Base.include(mod, joinpath(pwd(), "test/models/$file.jl"))
    end
    flush(stdout)
end
