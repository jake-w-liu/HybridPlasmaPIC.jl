using HybridPlasmaPIC, Test
import CUDA
function section(file, name, args...)
    empty!(ARGS)
    append!(ARGS, args)
    println("starting ", name)
    flush(stdout)
    m = Module(Symbol(name))
    Core.eval(m, :(using HybridPlasmaPIC, Test))
    Core.eval(m, :(import CUDA))
    Core.eval(m, :(include(path) = Base.include($m, path)))
    @time Base.include(m, joinpath(@__DIR__, file))
    flush(stdout)
end
@testset "Combined P18 CUDA independent trial" begin
    for (file, name, args) in [
        ("again.jl", "Probe", ()),
        ("refined.jl", "Refined", ()),
        ("oracle.jl", "Oracle", ()),
        (
            "continuation.jl",
            "History",
            pkgversion(CUDA) == v"6.4.1" ? ("read", "history") : ("read", "fixed641"),
        ),
        (
            "continuation.jl",
            "Writer",
            pkgversion(CUDA) == v"6.4.1" ? ("write", "fixed641") : ("write", "fixed660"),
        ),
        ("suite.jl", "Device", ()),
    ]
        @testset "$name" begin
            section(file, name, args...)
        end
    end
end
