using HybridPlasmaPIC, Test, Serialization, Random
const H91 = HybridPlasmaPIC
const HOME91 = @__DIR__
const WRITER91 = ENV["HPIC_DRIVER"] == "cpuold"
const ROOT91 = joinpath(HOME91, WRITER91 ? "orig91" : "src91")
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1
@assert pathof(H91) == joinpath(ROOT91, "src", "HybridPlasmaPIC.jl")
println("Path ", pathof(H91), " spectral ", pkgversion(H91.SpectralOperators))
flush(stdout)
include(joinpath(HOME91, "collrestart91.jl"))
if !WRITER91
    include(joinpath(ROOT91, "test", "support", "TestSupport.jl"))
    module_source = :(module SerialCollisionTests91
    using Test
    @testset "serial collisional CGL and closures" begin
        include(joinpath(Main.ROOT91, "test", "integrators", "collisional_hybrid.jl"))
    end
    end)
    Core.eval(Main, module_source)
end
