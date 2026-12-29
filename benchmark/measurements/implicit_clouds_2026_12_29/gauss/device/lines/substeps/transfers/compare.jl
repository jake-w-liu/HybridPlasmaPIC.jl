include(joinpath(@__DIR__, "..", "setup.jl"))
module TransferMeasurements
using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "cuda_spectral_implicit_wave.jl"))
include(
    joinpath(
        pkgdir(HybridPlasmaPIC),
        "benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps",
        "resources.jl",
    ),
)
end
include(joinpath(@__DIR__, "..", "cross.jl"))
