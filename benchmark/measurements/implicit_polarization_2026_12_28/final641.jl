using HybridPlasmaPIC, Test
import CUDA
@testset verbose = true "Follow-up sign and numerical controls on 6.4.1" begin
    for (file, name) in (
        ("smallbias.jl", "Mean"),
        ("src/test/device/cuda_implicit_fixed_charge.jl", "FixedCharge"),
        ("loading.jl", "Loading"),
        ("walls.jl", "Pressure"),
        ("signedextra.jl", "Signed"),
        ("sensitivity.jl", "Sensitivity"),
        ("monitor.jl", "Monitor"),
        ("continuation.jl", "Fresh"),
    )
        empty!(ARGS)
        append!(ARGS, ["read", "fixed660"])
        @testset "$name" begin
            m = Module(Symbol(name))
            Core.eval(m, :(using HybridPlasmaPIC, Test))
            Core.eval(m, :(import CUDA))
            Core.eval(m, :(include(path) = Base.include($m, path)))
            @time Base.include(m, joinpath(@__DIR__, file))
            flush(stdout)
        end
    end
end
