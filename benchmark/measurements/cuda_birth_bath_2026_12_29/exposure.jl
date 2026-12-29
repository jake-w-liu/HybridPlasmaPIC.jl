# The earlier order and the new order use the same component,
# transfer and kinetic tests. Run both in the same Julia process.
include("../cuda_bath_birth_2026_12_28/exposure.jl")
const IMMEDIATE = :birth_then_bath

function drag(n, T, steps, order)
    h = 1 / steps
    state = make(n, T, :pairs; rate = 64, cap = 64, weight = 1 / 64, bath = COLD, order, dt = h)
    for _ = 1:steps
        step!(state)
    end
    s = snapshot(state)
    @test s.step == steps && s.time == 1
    @test s.pair_source.born == 64
    @test all(iszero, s.fields.rho) && all(a -> all(iszero, a), s.fields.E)
    @test isequal(s.species[1].v, s.species[2].v)
    @test isequal(s.species[1].x, s.species[2].x)

    # The exact endpoint for each injection rule is a geometric sum
    # over equal-weight cohorts. Their continuous limit is the same.
    r = exp(-2BigFloat(h))
    integrated = -expm1(big(-2.0)) / 2
    discrete = (1 - r^steps) / (steps * (1 - r)) * (order === IMMEDIATE ? r : 1)
    means = ntuple(d -> sum(BigFloat, s.species[1].v[d]) / (64 * DRIFT[d]), 3)
    @test maximum(abs, means .- discrete) <= 8eps(T)
    @test order === IMMEDIATE ? all(<(integrated), means) : all(>(integrated), means)
    return Float64(abs(means[1] - integrated))
end

@testset "Endpoint injection then relaxation" begin
    for n in ((7,), (7, 5), (7, 5, 3)), T in (Float32, Float64)
        @testset "$n $T" begin
            cooling(n, T; order = IMMEDIATE)
            for kind in (:pairs, :photo)
                exposed(n, T, kind; order = IMMEDIATE)
            end
            for order in (:bath_then_birth, IMMEDIATE)
                errors = map(steps -> drag(n, T, steps, order), (8, 16, 32, 64))
                slopes = log2.(errors[1:3] ./ errors[2:4])
                @test all(s -> 0.90 <= s <= 1.10, slopes)
                println((; n, T, order, errors, slopes))
                flush(stdout)
            end
        end
        GC.gc()
        CUDA.reclaim()
    end
end
@show Sys.maxrss()
