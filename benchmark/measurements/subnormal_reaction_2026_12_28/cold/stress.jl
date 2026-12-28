using Test, HybridPlasmaPIC, Random, FFTW, LinearAlgebra
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/integrators/support/ionizing.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
module Fixtures
using Test, HybridPlasmaPIC
include(joinpath(pwd(), "test/particles/support/collisions.jl"))
end
include("diagonal.jl")
println((pathof(H), VERSION, Threads.nthreads(), BLAS.get_num_threads()))
function livebeam(T, n, mass, exponent, recoil, id)
    g = FourierGrid((2,), (one(T),))
    ps = together(g, spread(n); speed = 0)
    for j = 1:n
        ps[1].weight[j] = ps[2].weight[j] = T(j / 8)
    end
    s = ldexp(one(T), exponent)
    ps[1].v[2] .= s
    ps[1].v[3] .= -s / 4
    drift = (0, s / 4, s / 2)
    rate = T(64) / s
    law =
        recoil ? (; inventory = 512, cross_section = rate / 512, thermal_energy = 0) : (; nσ = rate)
    gas = (; law..., mass, velocity = drift, rng = Xoshiro(295 + id))
    run = started(g, ps; neutral_inventory = 0, cross_section = 0, E_iz = 0, elastic_neutral = gas)
    st = first(run)
    step!(run..., one(T))
    @test H._validate_checkpoint_state(H._checkpoint_state(run...), st) !== missing
    if n > 1 && mass > eps(T)
        @test length(unique(ps[1].v[2])) > 1
    end
    if recoil
        @test H._ionizing_es_recoil_state(st.elastic, st.elastic.total).thermal_energy > 0
        step!(run..., T(1 / 8))
        H._validate_checkpoint_state(H._checkpoint_state(run...), st)
    end
end
function rollback(T)
    g = FourierGrid((2,), (one(T),))
    ps = together(g, spread(1); speed = 0)
    half = floatmax(T) / 2
    ps[1].v[1][1] = -half
    before = deepcopy(ps[1].v)
    rng = Fixtures.Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => 0.5, :uniform => 0)
    @test_throws ArgumentError collide_neutral_mcc!(
        ps[1],
        1;
        nσ = 1,
        T_n = 0,
        m_n = 10,
        u_n = (half, zero(T), zero(T)),
        rng,
    )
    @test isequal(before, ps[1].v)
    @test length(rng.record) == 6
    if T == Float32
        ps[1].v[1][1] = 0
        ps[1].v[3][1] = ldexp(one(T), 28)
        gas = (; nσ = 1, mass = 1, velocity = (0, 0, 1), rng = Xoshiro(4, 4, 4, 0))
        run = started(
            g,
            ps;
            neutral_inventory = 1 / 2,
            cross_section = CERTAIN,
            E_iz = T(3 / 8),
            elastic_neutral = gas,
        )
        saved = deepcopy(H._checkpoint_state(run...))
        for k = 1:2
            @test_throws ArgumentError step!(run..., 1)
            @test same(saved, H._checkpoint_state(run...))
        end
    end
end
@testset "Live beam restart and transactional exceptions" begin
    for T in (Float32, Float64)
        limit = T == Float32 ? 100 : 900
        k = 0
        for n in (1, 8),
            mass in (ldexp(one(T), -limit), one(T), T(2), T(4), ldexp(one(T), limit)),
            e in (-limit, 0, limit)

            k += 1
            livebeam(T, n, mass, e, false, k)
        end
        for n in (1, 8), mass in (1, 2, 4)
            k += 1
            livebeam(T, n, mass, 0, true, k)
        end
        rollback(T)
        println((T, k, "beam trials done"))
    end
end
include("angular.jl")
include("exact.jl")
