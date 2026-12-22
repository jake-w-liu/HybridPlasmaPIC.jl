# Crank-Nicolson and Euler steps of a parallel whistler packet.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational

# (1 - ih)/(1 + ih) with h = w*dt/2, as exact real and imaginary parts.
function parts(w, dt)
    h = Q(w) * Q(dt) / 2
    return (1 - h^2) / (1 + h^2), -2h / (1 + h^2)
end

function check_factor(w, dt, T; exact = parts(w, dt))
    factor = cn_multiplier(w, dt)
    @test factor isa Complex{T}
    @test real(factor) ≈ T(exact[1]) rtol = 8eps(T)
    @test imag(factor) ≈ T(exact[2]) rtol = 8eps(T)
    return nothing
end

@testset "Both parts of the Crank-Nicolson factor are accurate over the whole range" begin
    for T in (Float16, Float64)
        sizes = T[0, nextfloat(zero(T)), floatmin(T), sqrt(floatmin(T)), 0.125, prevfloat(one(T))]
        # The real part vanishes at w*dt = 2.
        append!(sizes, T[1, nextfloat(one(T)), prevfloat(T(2)), 2, nextfloat(T(2)), 4])
        append!(sizes, T[sqrt(floatmax(T)), floatmax(T)])
        for w in sizes, dt in sizes, s in (-1, 1)
            check_factor(s * w, dt, T)
        end
        for s in (-1, 1)
            @test isequal(cn_multiplier(s * zero(T), one(T)), complex(one(T), -s * zero(T)))
        end
    end
    # Other numbers use the promoted float, but a value that it cannot hold stays exact.
    check_factor(3.0, 2, Float64)
    check_factor(typemax(Int8), Int8(2), Float64)
    check_factor(typemax(UInt128), -2, Float64)
    check_factor(3 // 5, 0.25f0, Float32)
    check_factor(big(3), 0.25, BigFloat)
    check_factor(pi, 0.5, Float64; exact = parts(Float64(pi), 0.5))
    for (w, dt) in ((1, Inf), (Inf, 0.5), (0.5, Inf), (big(-Inf), big(1.0)), (big(0.5), big(Inf)))
        @test all(isnan, reim(cn_multiplier(w, dt)))
    end
end

@testset "Rational factors are exact" begin
    @test cn_multiplier(1 // 2, 3 // 4) === complex(247 // 265, -96 // 265)
    @test cn_multiplier(-3 // 2, 2) === complex(-5 // 13, 12 // 13)
    # The square of the numerator does not fit in Int.
    wide = cn_multiplier(typemax(Int) // 1, 2)
    @test wide isa Complex{Rational{BigInt}} && reim(wide) == parts(typemax(Int), 2)
    @test cn_multiplier(big(1) // 2, 3 // 4) isa Complex{Rational{BigInt}}
end

@testset "BigFloat factors are rounded once in the current precision and direction" begin
    # Both integers fit into 4096 bits, so MPFR rounds only their quotient.
    once(q) = BigFloat(numerator(q); precision = 4096) / BigFloat(denominator(q); precision = 4096)
    # All bits of these factors are one, so the square of their product needs its full width.
    dense(bits, scale) = BigFloat(scale * (1 - 2.0^-bits); precision = bits)
    cases = [(dense(24, s), dense(30, 2.0^n)) for n in (-600, -2, 1, 3, 30, 600) for s in (-1, 1)]
    # The real part vanishes at the product 2. A small product 2^n gives an imaginary part that
    # lies just below 2^n and therefore belongs to the numbers with the next smaller exponent.
    append!(cases, [(big(1.0), big(2.0)), (big(1.0), big(2.0^-600))])
    for bits in (3, 53, 256),
        direction in (RoundNearest, RoundDown, RoundUp, RoundToZero, RoundFromZero)

        setprecision(BigFloat, bits) do
            setrounding(BigFloat, direction) do
                for (frequency, step) in cases
                    a, b = parts(frequency, step)
                    @test isequal(cn_multiplier(frequency, step), complex(once(a), once(b)))
                end
            end
        end
    end
    @test isequal(cn_multiplier(big(-1.0), big(0.0)), complex(big(1.0), big(0.0)))
    # The squares of these numbers are far outside the range of MPFR.
    far = ldexp(big(1.0), 2^60)
    @test cn_multiplier(far, far) == complex(big(-1.0), -ldexp(big(4.0), -2^61))
    @test cn_multiplier(inv(far), inv(far)) == complex(big(1.0), -ldexp(big(1.0), -2^61))
    @test cn_multiplier(far, inv(far)) == complex(big(3) / 5, big(-4) / 5)
    # In the first range of exponents w^4 underflows, in the second one 4 + w^4 overflows. The
    # smallest number of the third range is 8, so both parts are rounded to zero.
    lowest, highest = Base.MPFR.get_emin(), Base.MPFR.get_emax()
    for (low, high, bits, w) in ((-2, 4, 1, 0.5), (-11, 4, 4, 1.875), (4, 16, 1, 8.0))
        w = BigFloat(w; precision = bits)
        factor = try
            Base.MPFR.set_emin!(low)
            Base.MPFR.set_emax!(high)
            cn_multiplier(w, w)
        finally
            Base.MPFR.set_emin!(lowest)
            Base.MPFR.set_emax!(highest)
        end
        expected = low == 4 ? (big(-0.0), big(-0.0)) : once.(parts(w, w))
        @test isequal(factor, complex(expected...))
    end
end

@testset "Whistler frequencies are accurate over the whole range" begin
    cases = (
        (1.0, 1.0, 2pi),
        (Float16(1), Float16(3), 2pi),
        # A factor, the wave number or their product leaves the range of Float64.
        (floatmax(), floatmin(), floatmax()),
        (-floatmin(), 1.0, sqrt(floatmin())),
        (typemax(Int64), typemax(UInt64), typemax(Int32)),
        (1 // 3, 7 // 11, 2pi),
        (0.0, 1.0, floatmin()),
    )
    for (B0, n0, L) in cases, n in (1, 7, 8)
        # The packet is complex, so the last mode of an even grid keeps its frequency.
        modes = [m <= n ÷ 2 ? m : m - n for m = 0:n-1]
        exact = [Float64(Q(B0) / Q(n0) * (Q(2pi) * m / Q(L))^2) for m in modes]
        frequencies = run_whistler(; n, L, B0, n0, nsteps = 0).ω
        @test all(isapprox.(frequencies, exact; rtol = 16eps()))
    end
    # An irrational length is rounded to Float64.
    @test run_whistler(; n = 3, L = pi, B0 = 1 // 3, nsteps = 0).ω == [0, 4 / 3, 4 / 3]
end

@testset "A packet is multiplied by the factor of its mode once per step" begin
    for (method, factor) in ((:cn, cn_multiplier), (:euler, (w, dt) -> 1 - im * w * dt)),
        dt in (0.05, Float16(0.05), 1 // 20, floatmax())

        options = (; method, dt, n = 7, seed = 3)
        start = run_whistler(; options..., nsteps = 0)
        step = factor.(start.ω, dt)
        packet = run_whistler(; options..., nsteps = 3)
        @test isequal(packet.bhat, start.bhat .* step .* step .* step)
        @test packet.energy0 == start.energyN == sum(abs2, start.bhat)
        @test isequal(packet.energyN, sum(abs2, packet.bhat))
        @test isequal(packet.energy_ratio, packet.energyN / packet.energy0)
        method === :cn && @test packet.energy_ratio ≈ 1 rtol = 64eps()
        @test isequal(run_whistler(; options..., nsteps = big(3)), packet)
    end
    full, band = run_whistler(; n = 7), run_whistler(; n = 7, band = 1)
    @test band.bhat == full.bhat .* [1, 1, 0, 0, 0, 0, 1]
    @test run_whistler(; n = 7, seed = 2).bhat != full.bhat
    defaults = (; method = :cn, n = 128, L = 2pi, B0 = 1.0, n0 = 1.0, dt = 0.05, nsteps = 400)
    @test run_whistler() == run_whistler(; defaults..., seed = 1)
end

@testset "The comparison reports the agreement and the growth of the energy" begin
    # The modes 0, 1, 2 and -1 have the frequencies 0, 1, 4 and 1.
    options = (; n = 4, seed = 5)
    energy = abs2.(run_whistler(; options..., nsteps = 0).bhat)
    settings = (; nsteps = 2, dt_resolved = 0.1, dt_stiff = 0.5, band_resolved = 1)
    result = compare_integrators_whistler(; options..., settings...)
    difference = abs(((1 - 0.05im) / (1 + 0.05im))^2 - (1 - 0.1im)^2)
    kept = energy[[1, 2, 4]]
    @test result.agree_resolved ≈ difference * sqrt(maximum(kept[2:3]) / sum(kept)) rtol = 1e-12
    @test result.cn_ratio_stiff ≈ 1 rtol = 64eps()
    growth = (1 .+ [0, 1, 4, 1] .^ 2 ./ 4) .^ 2
    @test result.euler_ratio_stiff ≈ sum(growth .* energy) / sum(energy) rtol = 64eps()
    start = compare_integrators_whistler(; options..., nsteps = 0, band_resolved = 0)
    @test values(start) == (0, 1, 1)
end

@testset "Invalid packets are rejected" begin
    check_inputs(
        "n must be positive" => () -> run_whistler(; n = 0),
        "L must be finite and positive" => () -> run_whistler(; L = 0),
        "L must be finite and positive" => () -> run_whistler(; L = Inf),
        "B0 must be finite" => () -> run_whistler(; B0 = NaN),
        "n0 must be finite and positive" => () -> run_whistler(; n0 = 0),
        "n0 must be finite and positive" => () -> run_whistler(; n0 = Inf),
        "dt must be finite" => () -> run_whistler(; dt = Inf),
        "nsteps must be non-negative" => () -> run_whistler(; nsteps = -1),
        "band must be non-negative" => () -> run_whistler(; band = -1),
        "method must be :cn or :euler" => () -> run_whistler(; method = :rk4, nsteps = 0),
        "not representable" => () -> run_whistler(; B0 = floatmax(), L = floatmin()),
        "dt_resolved must be finite" => () -> compare_integrators_whistler(; dt_resolved = NaN),
        "dt_stiff must be finite" => () -> compare_integrators_whistler(; dt_stiff = NaN),
        "nsteps must be non-negative" => () -> compare_integrators_whistler(; nsteps = -1),
        "band_resolved must be" => () -> compare_integrators_whistler(; band_resolved = -1),
    )
end
