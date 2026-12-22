# Temporary: print the methods that the files of the implicit models compile, with their time.
using HybridPlasmaPIC, Test
ccall(:jl_force_trace_compile_timing_enable, Cvoid, ())
for name in ("yee_em", "yee_em_pec", "hybrid", "hybrid_solver", "em")
    path = joinpath(@__DIR__, "implicit_$name.jl")
    mark = s"@testset \"\1\"\2
    println(stderr, \"MARK \1\")"
    text = replace(read(path, String), r"^@testset \"([^\"]*)\"(.*)$"m => mark)
    sandbox = Core.eval(@__MODULE__, :(module $(Symbol(:File_, name)) end))
    println(stderr, "FILE $name")
    @testset "$name" begin
        Base.include_string(sandbox, text, path)
    end
end
ccall(:jl_force_trace_compile_timing_disable, Cvoid, ())
