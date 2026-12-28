using HybridPlasmaPIC, LinearAlgebra, Test, Random
const H = HybridPlasmaPIC
const R = HybridPlasmaPIC.Raycon
const Q = Rational{BigInt}
@show VERSION, pathof(H), BLAS.get_num_threads(), Threads.nthreads()
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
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
