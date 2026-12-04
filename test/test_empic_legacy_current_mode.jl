module LegacyCurrentModeTests
using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

original(source, k, dt) = -(source / dt) / complex(zero(k), k)
function exact(source::Complex{T}, k, dt) where {T}
    denominator = Q(dt) * Q(k)
    return complex(T(-Q(imag(source)) / denominator), T(Q(real(source)) / denominator))
end
cost(source, k, dt) = @allocated H._spectral_longitudinal_current(source, k, dt)

# The modal quotient is generic in T; Float64 carries every range case.
const LCM_SHIFT = 900 # 2^±900 overflows/underflows Float64 products but is representable.

@testset "Legacy current retains complete modal quotients" begin
    T = Float64
    large, small = ldexp(1.0, LCM_SHIFT), ldexp(1.0, -LCM_SHIFT)
    qmin = nextfloat(0.0)
    cases = (
        (complex(1.0, 0.75), large, floatmin(T) / 128),
        (complex(small, -small / 2), small, large),
        (complex(floatmax(T) / 8, floatmax(T) / 16), large, large),
        (complex(small, small / 2), small, small),
        (complex(floatmax(T), 1.0), small, floatmin(T)),
        (complex(qmin, 0.0), 1.0, 2.0),
        (complex(qmin, 0.0), 1.0, prevfloat(2.0)),
        (complex(qmin, 0.0), 1.0, nextfloat(2.0)),
        (zero(Complex{T}), large, floatmin(T) / 128),
    )
    for (source, k, dt) in cases, sign_source in (-1, 1), sign_k in (-1, 1)
        z, wave = sign_source * source, sign_k * k
        @test H._spectral_longitudinal_current(z, wave, dt) == exact(z, wave, dt)
        rotated = complex(-imag(z), real(z))
        @test H._spectral_longitudinal_current(rotated, wave, dt) == exact(rotated, wave, dt)
    end
    # The first two rows reject the old independently narrowed quotients.
    for (source, k, dt) in cases[1:2]
        @test !isequal(original(source, k, dt), exact(source, k, dt))
    end
    results = Vector{Complex{T}}(undef, 2length(cases))
    Threads.@threads for index in eachindex(results)
        source, k, dt = cases[mod1(index, length(cases))]
        results[index] = H._spectral_longitudinal_current(source, k, dt)
    end
    @test all(results[i] == exact(cases[mod1(i, length(cases))]...) for i in eachindex(results))
end

@testset "Legacy current preserves ordinary and ineligible arithmetic" begin
    rng = MersenneTwister(820917)
    for _ = 1:16
        source = complex(2rand(rng) - 1, 2rand(rng) - 1)
        k = (0.5 + rand(rng)) * (rand(rng, Bool) ? 1.0 : -1.0)
        dt = 0.1 + rand(rng)
        @test isequal(H._spectral_longitudinal_current(source, k, dt), original(source, k, dt))
        cost(source, k, dt)
        @test cost(source, k, dt) == 0
    end
    for source in (complex(NaN, 0.0), complex(Inf, 1.0), complex(1.0, -Inf)),
        k in (1.0, -1.0),
        dt in (1.0, Inf, 0.0)

        @test isequal(H._spectral_longitudinal_current(source, k, dt), original(source, k, dt))
    end
    for k in (Inf, -Inf, NaN), dt in (1.0, Inf, 0.0)
        source = complex(1.0, 0.5)
        @test isequal(H._spectral_longitudinal_current(source, k, dt), original(source, k, dt))
    end
end

@testset "Legacy current completes finite four-point Fourier modes" begin
    T = Float64
    for profile in (:ordinary, :overflow, :underflow), sign_source in (-1, 1), sine in (false, true)
        wave =
            profile === :ordinary ? 1.0 :
            ldexp(1.0, profile === :overflow ? LCM_SHIFT : -LCM_SHIFT)
        dt =
            profile === :ordinary ? 0.125 :
            profile === :overflow ? floatmin(T) / 128 : ldexp(1.0, LCM_SHIFT)
        amplitude = profile === :underflow ? ldexp(1.0, -LCM_SHIFT) : 1.0
        g = FourierGrid((4,), (2pi / wave,))
        es = EMPIC1D(g, 0)
        e = ParticleSet{1,T}(0; q = -1.0)
        shape = sine ? T[0, 1, 0, -1] : T[1, 0, -1, 0]
        es.rho_np1 .= sign_source * amplitude .* shape
        before = (copy(es.rho_n), copy(es.rho_np1), copy(es.Ex), copy(es.Ey), copy(es.Bz))
        scale = T(sign_source * Q(amplitude) / (Q(dt) * Q(g.kvec[1][2])))
        expected = scale .* (sine ? T[1, 0, -1, 0] : T[0, -1, 0, 1])
        @test isfinite(scale) && !iszero(scale)
        @test H._esirkepov_Jx!(es, e, nothing, dt) == expected
        @test isequal(before, (es.rho_n, es.rho_np1, es.Ex, es.Ey, es.Bz))
    end
end

@testset "Legacy current retains physical DC and excludes Nyquist sources" begin
    T = Float64
    for mobile in (false, true)
        g = FourierGrid((4,), (4.0,))
        es = EMPIC1D(g, 1; mobile)
        e = ParticleSet{1,T}(1; q = -1.0)
        e.weight[1] = 2
        e.v[1][1] = 0.5
        ions = mobile ? ParticleSet{1,T}(1; q = 1.0, m = es.mi) : nothing
        if mobile
            ions.weight[1] = 1
            ions.v[1][1] = 2
        end
        expected = mobile ? 0.25 : -0.25
        for source in (ones(T, 4), T[1, -1, 1, -1], zeros(T, 4))
            es.rho_np1 .= source
            @test all(==(expected), H._esirkepov_Jx!(es, e, ions, 0.125))
        end
    end
end
end
