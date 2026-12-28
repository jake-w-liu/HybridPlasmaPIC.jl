include("verify.jl")
using LinearAlgebra
BLAS.set_num_threads(1)
HybridPlasmaPIC.FFTW.set_num_threads(1)
empty!(ARGS)
append!(
    ARGS,
    [
        "particles/collisions.jl",
        "integrators/ionizing_electrostatic.jl",
        "models/paired_empic.jl",
        "models/full_pic.jl",
        "models/electrostatic.jl",
        "models/empic.jl",
        "models/empic_species.jl",
        "models/implicit_em",
    ],
)
@time include("src/test/runtests.jl")
@show Sys.maxrss()
