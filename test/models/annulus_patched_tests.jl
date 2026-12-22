# Temporary: the tests of the annulus and the static analysis of the package with both patches.
include("support/annulus_patched.jl")
const ROOT, ENVIRONMENT = patched("annulus_types.patch", "annulus_offset.patch")
const OWN = ["$name/toroidal_annulus" for name in ("models", "meshes", "initial_conditions")]
const ANALYSIS, OLD = ["test_quality.jl", "test_jet.jl"], "test_raycon_annulus_power_envelope.jl"
for tests in (OWN, ANALYSIS, ["test_adaptive_hybrid_models.jl"], [OLD])
    println("PATCHED ", join(tests, " "))
    seconds = @elapsed @test julia(ENVIRONMENT, [joinpath(ROOT, "test", "runtests.jl"), tests...])
    println("PATCHED ", first(tests), " took ", round(seconds), " s")
end
