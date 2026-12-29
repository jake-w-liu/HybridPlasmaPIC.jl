using HybridPlasmaPIC, FFTW, LinearAlgebra
const ROOT = joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28")
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
push!(ARGS, "check")
for (n, script) in enumerate((
    joinpath(@__DIR__, "probe.jl"),
    joinpath(@__DIR__, "product.jl"),
    joinpath(ROOT, "probability/survivors/late.jl"),
))
    mod = @eval Main module $(Symbol("Audit202", n)) end
    Base.include(mod, script)
    flush(stdout)
end
empty!(ARGS)
append!(
    ARGS,
    [
        "particles/collisions",
        "particles/ionization_bounds",
        "integrators/ionizing_e",
        "models/paired_empic",
        "integrators/collisional_electrostatic",
        "models/electrostatic",
    ],
)
include(joinpath(pwd(), "test/runtests.jl"))
@show Sys.maxrss()
