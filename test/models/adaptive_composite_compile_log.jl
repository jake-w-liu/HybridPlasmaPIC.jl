# Temporary: print the methods that the adaptive composite files compile, with their time.
using HybridPlasmaPIC, Test
include("support/source_changes.jl")
without_counts()
without_pairs()
without_record_types()
ccall(:jl_force_trace_compile_timing_enable, Cvoid, ())
for name in ("profile_transition", "material_transition")
    path = joinpath(@__DIR__, "adaptive_composite_$name.jl")
    mark = s"@testset \"\1\"\2
    println(stderr, \"MARK \1\")"
    text = replace(read(path, String), r"^@testset \"([^\"]*)\"(.*)$"m => mark)
    sandbox = Core.eval(@__MODULE__, :(module $(Symbol(:File_, name)) end))
    @testset "$name" begin
        Base.include_string(sandbox, text, path)
    end
end
ccall(:jl_force_trace_compile_timing_disable, Cvoid, ())
