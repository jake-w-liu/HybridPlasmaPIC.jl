include("setup.jl")
@testset "Vanishing mass fraction with a large common drift" begin
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        u = ldexp(one(T), exponent(floatmax(T)) - 3)
        mp = u / 2
        mn = tiny
        @test iszero(mn / mp)
        common = floatmax(T) / 2
        drift = (u, -u / 4, common)
        v = (tiny, -tiny, common)
        g = big.(v) .- big.(drift)
        speed = sqrt(sum(abs2, g))
        mu = big(mn) / (big(mp) + big(mn))
        println((; T, mp, mn, radius_in_units = Float64(mu * speed / big(tiny))))
        for k = 1:256
            rng = Xoshiro(k)
            ntuple(_ -> randn(rng, T), 3)
            rand(rng, T)
            c = 2big(rand(rng, T)) - 1
            phi = 2big(pi) * big(rand(rng, T))
            n = (sqrt(1 - c^2) * cos(phi), sqrt(1 - c^2) * sin(phi), c)
            expected = ntuple(d -> T(big(v[d]) + mu * (speed * n[d] - g[d])), 3)
            p = ParticleSet{1,T}(1; q = -1, m = mp)
            for d = 1:3
                p.v[d][1] = v[d]
            end
            other = Xoshiro(k)
            collide_neutral_mcc!(p, 1; nσ = 1, T_n = 0, m_n = mn, u_n = drift, rng = other)
            @test map(only, p.v) == expected
            @test other == rng
        end
    end
end
