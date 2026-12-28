using HybridPlasmaPIC, Test
include(joinpath(pwd(), "test/particles/support/collisions.jl"))
function kicked(T, v, u, p, t)
    rng = Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => p, :uniform => t)
    ps = particles(T, collect(v); m = 1, q = -1)
    collide_neutral_mcc!(ps, 1; nσ = 1, T_n = 0, m_n = 1, u_n = u, rng)
    @test length(rng.record) == 6
    return ps
end
function oracle(T, v, u, p, t)
    setprecision(BigFloat, 3400) do
        z = 2BigFloat(p) - 1
        angle = 2big(pi) * BigFloat(t)
        s = sqrt(1 - z * z)
        n = (s * cos(angle), s * sin(angle), z)
        g = sqrt(sum(abs2, BigFloat.(v) .- BigFloat.(u)))
        T.((BigFloat.(v) .+ BigFloat.(u) .+ g .* n) ./ 2)
    end
end
@testset "Direction and secondary" begin
    for T in (Float32, Float64)
        t = nextfloat(zero(T))
        h = T === Float32 ? 95 : 900
        p = prevfloat(one(T))
        v = (ldexp(one(T), h), zero(T), zero(T))
        u = ntuple(_ -> zero(T), 3)
        got = map(only, kicked(T, v, u, p, t).v)
        target = oracle(T, v, u, p, t)
        println("Signed transverse check T=", T, " t=", t, " got=", got, " target=", target)
        @test got === target
    end
    T = Float64
    p = 0.5
    for k in (100, 101, 102, 103, 104)
        t = ldexp(1.0, -k)
        v = (-1.0, -2pi * t, 0.0)
        u = (0.0, Float64(-2big(pi) * t - v[2]), 0.0)
        primary = kicked(T, v, u, p, t)
        target = oracle(T, v, u, p, t)
        got = map(only, primary.v)
        println("Two-step T=", T, " k=", k, " v=", v, " u=", u, " got=", got, " target=", target)
        threshold = ldexp(1.0, -4k)
        expected = sum(abs2, BigFloat.(target)) / 2 > threshold
        actual = ionize_mcc!(
            primary,
            ParticleSet{1,T}(0; q = 1, m = 2),
            1;
            nσ_iz = ldexp(1.0, 2k),
            E_iz = threshold,
            rng = Draws(:uniform => 0),
        )
        println("Threshold ", threshold, " expected=", Int(expected), " actual=", actual)
        @test got === target
        @test !expected
        @test actual == Int(expected)
    end
end
