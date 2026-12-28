@testset "P18 D1 on CUDA" begin
    for file in (
        "cuda_implicit_yee_em",
        "cuda_implicit_yee_em_turns",
        "cuda_implicit_fixed_charge",
        "cuda_implicit_origin",
        "cuda_pec_midpoint",
        "cuda_pec_origin",
    )
        println(file)
        flush(stdout)
        m = Module(Symbol("Suite_", file))
        Core.eval(m, :(include(path) = Base.include($m, path)))
        @time Base.include(m, joinpath(@__DIR__, "baseline", "test", "device", file * ".jl"))
    end
end
