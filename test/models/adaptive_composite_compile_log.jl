# Temporary: print the methods that the adaptive composite files compile, with their time.
using HybridPlasmaPIC, Test
ccall(:jl_force_trace_compile_timing_enable, Cvoid, ())
for name in ("electrostatic", "harmonic_profile", "profile_transition")
    path = joinpath(@__DIR__, "adaptive_composite_$name.jl")
    mark = s"@testset \"\1\"\2
    println(stderr, \"MARK \1\")"
    text = replace(read(path, String), r"^@testset \"([^\"]*)\"(.*)$"m => mark)
    sandbox = Core.eval(@__MODULE__, :(module $(Symbol(:File_, name)) end))
    @testset "$name" begin
        Base.include_string(sandbox, text, path)
    end
end
# Is a mesh with another number of refinements another type for the compiler?
@testset "regrids" begin
    file = getfield(@__MODULE__, :File_electrostatic)
    st, species = Base.invokelatest(file.model)
    a, b, c, d = (0, (1, 1)), (0, (1, 2)), (0, (2, 1)), (0, (2, 2))
    for split in ((a,), (d,), (a, d), (b, c), (a, b, c), (a, b, d), (a, b, c, d), (a,), (b, c))
        mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0), split)
        t = @elapsed Base.invokelatest(regrid!, st, species, mesh)
        println(stderr, "REGRID $(length(split)) refinements $(round(t; digits = 3)) s")
    end
end
ccall(:jl_force_trace_compile_timing_disable, Cvoid, ())
