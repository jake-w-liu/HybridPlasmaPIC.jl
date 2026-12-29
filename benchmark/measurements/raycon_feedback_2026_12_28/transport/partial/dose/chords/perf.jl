using Test, LinearAlgebra
BLAS.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(Base.find_package("HybridPlasmaPIC")) ==
        realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@show VERSION Threads.nthreads() BLAS.get_num_threads() Base.find_package("HybridPlasmaPIC") Base.active_project() Sys.maxrss()
flush(stdout)
module HybridPlasmaPIC
using LinearAlgebra
include(joinpath(pwd(), "src", "utils", "exact_arithmetic.jl"))
include(joinpath(pwd(), "src", "verification", "normalization.jl"))
include(joinpath(pwd(), "src", "raycon", "Raycon.jl"))
end
using .HybridPlasmaPIC: PlasmaUnits, inertial_length
const R = HybridPlasmaPIC.Raycon
const p = R.cmod_parameters(; model = :cld3x3)
p.t0 .= (1.1, 0.0, 0.0)
const units = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7pi, p.cnst.c)
const di = inertial_length(units)
module Control
import ..HybridPlasmaPIC: Raycon
end
module Revision
import ..HybridPlasmaPIC: Raycon
end
for (m, file) in ((Control, "treeBase"), (Revision, "treeNew"))
    path = joinpath(
        file == "treeBase" ? ENV["RAYCON_OLD"] : pwd(),
        "src",
        "raycon",
        "annulus_heating.jl",
    )
    src = read(path, String)
    subset = src[first(findfirst("function _tah_ray_dose_limit", src)):prevind(
        src,
        first(findfirst("function _tah_ray_absorption_ledger", src)),
    )]
    @show m path
    Base.include_string(m, subset, path)
end
const data = R.trace_rays(
    units,
    p;
    s = 0.4,
    theta = 0.001,
    kr = -31.5di,
    kz = 0.0,
    amplitude = true,
    sigma_span = 0.02,
    max_conversions = 1,
)
@show Sys.maxrss()
flush(stdout)
short(w) = (; w.sigma, w.y, w.dep, w.status)
function workload(validate, d)
    for i = 1:4096
        validate(d.rays, d.conversions, d.amplitude)
    end
end
function benchmark()
    root, leaf = data.amplitude
    branches = Any[root, short(leaf)]
    partial = (; data..., amplitude = branches)
    nolog = (; data..., amplitude = Any[short(root), short(leaf)])
    stub =
        (; sigma = leaf.sigma[1:1], y = leaf.y[:, 1:1], dep = leaf.dep[:, 1:1], status = :absorbed)
    original = Control._tah_ray_conversion_tree
    candidate = Revision._tah_ray_conversion_tree
    @test_throws "absorbed branch" original(data.rays, data.conversions, Any[root, stub])
    @test_throws "absorbed branch" candidate(data.rays, data.conversions, Any[root, stub])
    for (name, d) in pairs((; logged = data, partial, nolog))
        for rep = 0:10
            for validate in (iseven(rep) ? (original, candidate) : (candidate, original))
                cost = @timed workload(validate, d)
                println(
                    join(
                        (
                            "sample",
                            name,
                            validate === original ? "original" : "candidate",
                            rep,
                            cost.time,
                            cost.bytes,
                            cost.gctime,
                            cost.compile_time,
                            Sys.maxrss(),
                        ),
                        ",",
                    ),
                )
            end
        end
    end
end
benchmark()
