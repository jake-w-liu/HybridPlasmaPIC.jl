# Tight-tolerance historical behavior is a compatibility check on this host.
using HybridPlasmaPIC, Test, FFTW
include("../../../test/models/support/coupled_empic.jl")
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

function admission(T, plan, stable)
    ps = ParticleSet{1,T}(1; q = 1, m = 1)
    ps.weight[1], ps.x[1][1] = zero(T), T(1 / 4)
    projection = stable ? (; source_projection = :stable_v1) : (;)
    ctl = control(; atol = allowed(; E = 1e-4), plan..., projection...)
    g = FourierGrid((4,), (one(T),))
    es = EMPIC(g, [ps]; c = 1, species_dt = [1], event_budget = 32, error_control = ctl)
    A = T === Float32 ? ldexp(T(1 + 70 / 256), 28) : ldexp(T(1 + 76 / 256), 57)
    es.E[1] .= T[0, A, 0, -A]
    if stable
        init_empic!(es, [ps])
        @test all(iszero, es.E)
        step_empic!(es, [ps], T(1 / 32))
        @test all(iszero, ps.v)
    else
        before = map(copy, es.E)
        @test_throws "coupled ending field constraint differs" init_empic!(es, [ps])
        @test isequal(before, es.E)
    end
    println((; T, plan, stable))
end

@testset "Admission at absolute field tolerance 1e-4" begin
    plans = (
        (;),
        (; extended_spectral_range = true),
        (; extended_spectral_range = :integer_fft_v1),
        (; spectral_plan = :fixed_radix2_v1),
    )
    for T in (Float32, Float64), plan in plans, stable in (false, true)
        admission(T, plan, stable)
    end
end
