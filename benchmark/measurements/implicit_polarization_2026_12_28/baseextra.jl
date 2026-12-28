using HybridPlasmaPIC, Test
import CUDA
@testset verbose = true "Independent loading and conditioning on baseline" begin
    for (name, file) in (("Loading", "loading.jl"), ("Sensitivity", "sensitivity.jl"))
        @testset "$name" begin
            m = Module(Symbol(name))
            Core.eval(m, :(include(path) = Base.include($m, path)))
            @time Base.include(m, joinpath(@__DIR__, file))
            flush(stdout)
        end
    end
end
