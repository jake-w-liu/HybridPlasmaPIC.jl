using HybridPlasmaPIC, Test, Serialization
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
function opposition(order)
    n = 8
    layers = length(order)
    x = repeat(collect(0:n-1); inner = layers)
    weights = repeat([0x1p59, 1.0, 0x1p59][order], n)
    velocity = repeat([0.5, 0.5, -1.5][order], n)
    p = ParticleSet{1,Float64}(length(x); q = 0x1p-30, m = 0x1p-10)
    ions = ParticleSet{1,Float64}(length(x); q = -ldexp(1.0, -30), m = 0x1p100)
    for ps in (p, ions)
        ps.x[1] .= x
        ps.weight .= weights
    end
    p.v[2] .= velocity
    return init!(
        cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            [resident(p), resident(ions)];
            E = map(device, (zeros(n), fill(0x1p20, n), zeros(n))),
            dt = 1.0,
            response_frequency = 32.0,
            c = 2.0,
            max_iterations = 48,
        ),
    )
end
function exposure(order)
    st = opposition(order)
    a = snapshot(step!(st))
    b = BigFloat
    q, m, n = 2^-30, 2^-10, 8
    wt = big(2)^60 + 1
    e0 = b(2)^20
    current0 = (b(0.5) - b(2)^59) * q
    freq2 = wt * b(q)^2 * (1 / b(m) + b(2)^-100)
    em = (e0 - current0 / 2) / (1 + freq2 / 4)
    e1 = 2em - e0
    velocity = lorentz = impulse = absimp = kinetic = opening = b(0)
    for (s, p) in enumerate(a.species)
        v0 = b.(a.opening.particles[s][3])
        v1 = b.(p.v[2])
        w = b.(p.weight)
        v = (v0 + v1) / 2
        exact = v0 .+ b(p.q) * em / p.m
        velocity = max(velocity, maximum(abs, v1 - exact))
        terms = w .* v .* p.q
        impulse += sum(terms)
        absimp += sum(abs, terms)
        kinetic += sum((v1 - v0) .* v .* w .* p.m)
        opening += sum(v0 .^ 2 .* w .* p.m) / 2
    end
    de = maximum(abs, b.(a.fields.E[2]) .- e1)
    stored = sum(b, a.impulse[2])
    field = sum((b.(a.fields.E[2]) .^ 2 .- e0^2)) / 2
    opening += n * e0^2 / 2
    resid = abs(kinetic + field) / opening
    @test velocity <= b(1e-13) + b(1e-11)
    @test de / e0 <= b(1e-13) + b(1e-11)
    @test abs(stored - impulse) <= 8eps() * absimp
    @test resid < 64eps()
    r = map(
        Float64,
        (;
            velocity,
            normalized_e = de / e0,
            ideal_I = n * (e0 - e1),
            from_endpoints = impulse,
            deposited = stored,
            kinetic,
            reported_K = a.latest.work[1],
            field,
            relative_energy_error = resid,
        ),
    )
    println((; sensitivity = order, r))
end
@testset "Cold opposing populations, conditioning of aggregate work" begin
    for order in ([1, 2, 3], [1, 3, 2], [2, 3, 1])
        exposure(order)
    end
end
