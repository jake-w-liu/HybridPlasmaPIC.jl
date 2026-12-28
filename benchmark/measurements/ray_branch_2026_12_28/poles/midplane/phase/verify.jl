using HybridPlasmaPIC, LinearAlgebra, Test, Random
const H = HybridPlasmaPIC
const R = HybridPlasmaPIC.Raycon
const Q = Rational{BigInt}
@show VERSION, pathof(H), BLAS.get_num_threads(), Threads.nthreads()
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
module Legacy
using Main: R
using LinearAlgebra
const _hdet = R._hdet
let file = joinpath(@__DIR__, "before.jl")
    lines = readlines(file)
    lo = findfirst(startswith("function _detU_bilinear"), lines)
    hi = findfirst(startswith("# Osculating-plane quantities"), lines)
    include_string(@__MODULE__, join(lines[lo:hi-1], "\n"), file)
end
end
function symmetry()
    p = R.cmod_parameters(model = :cld3x3, kphi = 0.0)
    args = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb, :kphi, :model)
    low = R.RayconProblem(; (name => getfield(p, name) for name in args)..., freq = 1.0e6)
    core = R._detU_core(low, (0.77, 0.0, -31.5, 0.0); need2nd = true)
    old = Legacy._detU_bilinear(core.DD, core.U, core.G[2], core.G[2], true)
    oldd = Legacy._detU_directional(core.DD, core.G[2])
    @show old, oldd
    println(
        "high index symmetric Hessian ",
        norm(core.DD),
        " Gz=",
        norm(core.G[2]),
        " T2=",
        core.T2[2, :],
        " dU=",
        R._detU_directional(core.DD, core.G[2]),
    )
end
symmetry()
flush(stdout)
function clockchecks(T)
    rng = Xoshiro(1032)
    n = 0
    for j = 1:3000
        count = rand(rng, 3:10)
        scale = exp2(T(rand(rng, exponent(floatmin(T)):exponent(floatmax(T))-6)))
        ts = T[0]
        es = Q[0]
        for i = 1:count
            dt =
                rand(rng, Bool) ? scale * rand(rng, T) :
                max(nextfloat(zero(T)), eps(max(last(ts), scale)) * rand(rng, T) * T(3))
            if last(ts) + dt <= last(ts)
                dt = eps(last(ts))
            end
            push!(ts, last(ts) + dt)
            push!(es, last(es) + Q(dt))
        end
        exact = [(x, x) for x in es[2:end-1]]
        publictimes = [(Q(x), Q(x)) for x in ts[2:end-1]]
        plateau = copy(publictimes)
        j0 = rand(rng, 2:count)
        lo = max(nextfloat(ts[j0-1]), prevfloat(ts[j0], 4))
        hi = min(prevfloat(ts[j0+1]), nextfloat(ts[j0], 4))
        plateau[j0-1] = (Q(lo), Q(hi))
        for (bound, schedule) in ((exact, false), (publictimes, true), (plateau, true))
            if !H._tah_ion_rf_release_clock(T, reverse(bound), last(es), last(ts), schedule)
                @show T, j, bound, ts, es
                error("false rejection")
            end
            n += 1
        end
    end
    println("genuine schedules ", T, " ", n)
end
for T in (Float32, Float64)
    clockchecks(T)
end
function phasechecks()
    rng = Xoshiro(91571)
    V = ComplexF64[1 0; 0 1; 0 0]
    G = ComplexF64[1 im; -im 1]
    ref = [1, -im, 0] / sqrt(2)
    peak = 0.0
    for i = 1:500
        U = Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
        basis = V * U
        p = R._conversion_polarization(transpose(U) * G * conj(U), basis)
        peak = max(peak, norm(conj(basis) * p - ref))
    end
    @show peak
    @test peak < 1e-13
end
phasechecks()
flush(stdout)
function thermal(T)
    rng = Xoshiro(128)
    emax = 0.0
    pmax = 0.0
    for i = 1:64, thermal in (0.0, 0.125)
        p = ParticleSet{3,T}(6; q = 1, m = 2)
        p.weight .= T[1, 2, 3, 1, 2, 3] ./ 4
        foreach(v -> v .= T(0.1) .+ T(thermal) .* randn(rng, T, 6), p.v)
        before = map(copy, p.v)
        energy = Q(1 // 10)
        w = H._tah_ion_rf_deposit!(p, collect(1:6), energy, Q(p.m), before)
        m = Q(p.m) .* Q.(p.weight)
        v0 = map(v -> Q.(v), before)
        v1 = map(v -> Q.(v), p.v)
        E(x) = sum(v -> dot(m, v .^ 2), x) / 2
        P(x) = map(v -> dot(m, v), x)
        @assert w.ideal == energy && w.stored == E(v1) - E(v0) && w.momentum == map(-, P(v1), P(v0))
        emax = max(emax, Float64(abs(w.stored - energy)) / eps(T))
        pmax = max(pmax, Float64(maximum(abs, w.momentum)) / eps(T))
    end
    @show T, emax, pmax
end
thermal(Float32)
thermal(Float64)
flush(stdout)
module Ions
using Test
Base.Experimental.@compiler_options optimize = 0
@testset "IonRF" begin
    include(joinpath(pwd(), "test", "models", "toroidal_annulus_ion_rf.jl"))
end
end
flush(stdout)
module Rays
using Test
Base.Experimental.@compiler_options optimize = 0
@testset "Raycon" begin
    include(joinpath(pwd(), "test", "raycon", "raycon.jl"))
end
end
flush(stdout)
module Feedback
using Test
Base.Experimental.@compiler_options optimize = 0
@testset "Feedback" begin
    include(joinpath(pwd(), "test", "raycon", "annulus_feedback.jl"))
end
end
flush(stdout)
module PerpendicularCheck
include(joinpath(@__DIR__, "oracle.jl"))
end
