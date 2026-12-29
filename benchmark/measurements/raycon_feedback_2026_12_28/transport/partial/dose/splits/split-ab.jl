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
function trial(H, fixed)
    event = only(data.conversions)
    root, leaf = data.amplitude
    a, b = data.rays
    c = event.conversion
    k = searchsortedfirst(root.sigma, event.sigma)
    transmitted = exp(first(leaf.lnP))
    @test transmitted > 0
    @test isapprox(
        BigFloat(transmitted),
        exp(BigFloat(root.lnP[k])) * exp(-2big(pi) * BigFloat(c.eta2));
        rtol = 1e-14,
    )
    @test isapprox(sum(w -> exp(last(w.lnP)) + sum(w.dep[:, end]), data.amplitude), 1; atol = 1e-12)
    partial = (; data..., amplitude = Any[root, short(leaf)])
    function direct(r)
        d = deepcopy(partial)
        w = last(d.amplitude)
        fill!(w.dep, 0)
        w.dep[1, end] = r * transmitted / 2
        w.dep[2, end] = r * transmitted / 2
        d
    end
    less = direct(0.75)
    full = direct(1.0)
    over = direct(1.25)
    control = (; over.rays, over.amplitude)
    unknown = (; over..., amplitude = Any[short(root), last(over.amplitude)])
    t = (event.sigma + last(leaf.sigma)) / 2
    sigma = [event.sigma, t, t, last(leaf.sigma)]
    y = hcat(collect(c.transmitted), collect(c.incoming), collect(c.converted), leaf.y[:, end])
    mid = (; b..., sigma, y)
    later(x) = t .+ (x .- event.sigma) ./ 2
    grand = (; b..., parent = 2, sigma = later(b.sigma))
    function cascade(post, child; unlogged = false)
        # Half was absorbed before the second split. Each later fraction
        # refers to a continuation of the *undamped* transmitted power.
        dep = zeros(3, 4)
        dep[1, 2:4] .= transmitted / 2
        dep[1, 4] += post * transmitted * abs2(c.beta)
        wave = (; sigma, y, dep, status = :end_of_span)
        final = (; sigma = later(leaf.sigma), leaf.y, dep = zero(leaf.dep), leaf.status)
        if unlogged
            final.dep[1, end] = child * transmitted * c.tau^2
        else
            final = (;
                final...,
                lnP = fill(first(leaf.lnP) - 2π * c.eta2 + log(child), length(leaf.sigma)),
            )
        end
        return (
            rays = [a, mid, grand],
            conversions = [event, (; event..., ray = 2, sigma = t)],
            amplitude = Any[root, wave, final],
        )
    end
    good = cascade(0.5, 0.5)
    both = cascade(0.5, 0.5; unlogged = true)
    child = cascade(0.4, 0.9)
    parent = cascade(0.9, 0.4)
    hidden = cascade(0.3, 0.95; unlogged = true)
    println((;
        event.sigma,
        transmitted,
        prior = sum(leaf.dep[:, end]),
        claimed = sum(last(over.amplitude).dep[:, end]),
        converted = abs2(c.beta),
        fraction = c.tau^2,
    ))
    f(t) = H._tah_ray_absorption_paths(t, 3)
    for d in (data, partial, less, full, good, both, control, unknown)
        @test f(d) !== nothing
    end
    for (key, d) in
        ((:direct, over), (:logged_child, child), (:converted, parent), (:unlogged_child, hidden))
        status = try
            f(d)
            "accepted"
        catch err
            err isa ArgumentError || rethrow()
            sprint(showerror, err)
        end
        println((; H, key, status))
        @test fixed ? occursin("power", status) : status == "accepted"
    end
    return (; native = data, partial, split = both)
end
function measure(f, d)
    for _ = 1:1024
        f(d.rays, d.conversions, d.amplitude)
    end
end
@testset "Bounded missing-log split evidence" begin
    trial(Control, false)
    values = trial(Revision, true)
    for (name, d) in pairs(values)
        for sample = 0:6
            for path in (iseven(sample) ? (Control, Revision) : (Revision, Control))
                cost = @timed Base.invokelatest(measure, path._tah_ray_conversion_tree, d)
                println((;
                    path,
                    name,
                    sample,
                    cost.time,
                    cost.bytes,
                    cost.gctime,
                    rss = Int(Sys.maxrss()),
                ))
            end
        end
    end
end
include("stress-tree.jl")
