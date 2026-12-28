# Compare against the full rational and 192-bit azimuth path in the same build.
include("startup.jl")
using Random, Test, Statistics
const H = HybridPlasmaPIC

function sample(T, rng, i, group)
    v = ntuple(_ -> randn(rng, T), 3)
    u = ntuple(_ -> randn(rng, T), 3)
    mp, mn = T(0.5) + rand(rng, T), T(0.5) + rand(rng, T)
    z = 2rand(rng, T) - one(T)
    t = rand(rng, T)
    if group == :quadrants
        edge = T(mod(i, 8)) / 8
        t = iszero(edge) ? edge : (prevfloat(edge), edge, nextfloat(edge))[mod1(i, 3)]
        z = (z, one(T), -one(T), zero(T), prevfloat(one(T)))[mod1(i, 5)]
    elseif group == :scales
        step = T === Float32 ? 16 : 128
        v = ldexp.(v, step * (mod(i, 15) - 7))
        u = ldexp.(u, step * (mod(i + 5, 15) - 7))
        mp, mn = ldexp(mp, step * (mod(i, 11) - 5)), ldexp(mn, step * (mod(i + 7, 11) - 5))
    end
    s, c = sincospi(2t)
    r = sqrt(one(T) - z * z)
    direction = (r * c, r * s, z)
    if group == :oblique
        mp = mn = one(T)
        v = ntuple(d -> d == mod1(i, 3) ? zero(T) : T(4), 3)
        u = v .- direction
    end
    return (v, u, direction, t, mp, mn)
end

function block(f, packets, out)
    for i in eachindex(packets)
        out[i] = f(packets[i]...)
    end
end

function costs(f, packets, out)
    block(f, packets, out)
    bytes = @allocated block(f, packets, out)
    trials = map(1:7) do _
        @elapsed block(f, packets, out)
    end
    return (; bytes, median_ms = median(trials) * 1e3)
end

function sweep(T, group)
    rng = Xoshiro(11729)
    packets = [sample(T, rng, i, group) for i = 1:1024]
    decided = 0
    for (v, u, d, t, mp, mn) in packets
        trial = H._neutral_bounded_scatter(v, u, d[3], t, mp, mn)
        value = H._neutral_precise_scatter(v, u, d, t, mp, mn)
        reference = H._neutral_exact_scatter(v, u, d, t, mp, mn)
        @test isequal(value, reference)
        if trial !== nothing
            @test isequal(trial, reference)
            decided += 1
        end
    end
    println((; T, group, decided))
    if group in (:ordinary, :oblique)
        out = Vector{NTuple{3,T}}(undef, length(packets))
        baseline = costs(H._neutral_exact_scatter, packets, out)
        current = costs(H._neutral_precise_scatter, packets, out)
        println((; T, group, baseline, current))
    end
    flush(stdout)
end

@testset "Round the centre and relative velocity together" begin
    @test H._boris_accuracy_mode()
    for T in (Float32, Float64), group in (:ordinary, :oblique, :quadrants, :scales)
        sweep(T, group)
    end
end
