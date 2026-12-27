# Flux-weighted injection of a drifting Maxwellian through one face of a box.
using HybridPlasmaPIC, Random, Statistics, Test, Main.TestSupport
const H = HybridPlasmaPIC

# With d = drift/spread, the flux of the particles slower than x*spread is the integral of
# s*phi(s - d) from 0 to x in units of the spread, where phi is the normal density. Its
# integral Phi has the series 1/2 + phi(z)*(z + z^3/3 + z^5/(3*5) + ...).
density(z) = exp(-z^2 / 2) / sqrt(2big(pi))
function distribution(z)
    term = total = BigFloat(z)
    n = 1
    while abs(term) > eps(total)
        n += 2
        term *= z^2 / n
        total += term
    end
    return 1 // 2 + density(z) * total
end
slower_flux(x, d) = density(d) - density(x - d) + d * (distribution(x - d) - distribution(-d))
total_flux(d) = density(d) + d * distribution(d)
# For d = -55 the two terms cancel to exp(-d^2/2) = 2^-2182 of their size.
exact_flux(d) = setprecision(() -> total_flux(big(d)), BigFloat, 4096)

# Hand out the given uniform numbers.
struct Script <: AbstractRNG
    numbers::Vector{Float64}
end
Random.rand(rng::Script, ::Type{T}) where {T<:AbstractFloat} = T(popfirst!(rng.numbers))

@testset "The inward flux equals the half-space integral of the Maxwellian" begin
    # The Gaussian exp(-d^2/2) is normal for the first drift of the tail and subnormal for
    # the second one. The flux is subnormal for the third one and zero for the last one.
    for (T, spread, tail) in
        ((Float32, 0x1p100, (-10, -14, -18, -21)), (Float64, 0x1p1000, (-30, -38, -53, -55)))
        rate(drift, spread) = flux_per_density(T(drift), T(spread))
        for d in (0, 0.5, 3, 10, -0.5, -1, -3, -5.5)
            # The rational error function has an error of 1.5e-7. The scaled one for outward
            # drifts has 1.2e-7, and a subtraction magnifies it by less than d^2 + 2.
            bound = (d < 0 ? d^2 + 2 : 1) * (2e-7 + 8eps(T))
            @test rate(d * spread, spread) ≈ exact_flux(d) * spread rtol = bound
        end
        for d in (-6, -8, tail...)
            exact = T(exact_flux(d) * spread)
            # The series in 1/d^2 stops at its smallest term, sqrt(2)*d^2*exp(-d^2/2).
            bound = max(16eps(T), 2d^2 * exp(-d^2 / 2))
            @test abs(rate(d * spread, spread) - exact) <= max(bound * exact, 2nextfloat(zero(T)))
        end
        @test rate(last(tail) * spread, spread) == 0
        # A beam without spread, and both ends of the range.
        huge, tiny = floatmax(T), nextfloat(zero(T))
        @test (rate(2, 0), rate(0, 0), rate(-2, 0)) == (2, 0, 0)
        @test (rate(huge, 1), rate(-huge, 1)) == (huge, 0)
        @test (rate(1, tiny), rate(-1, tiny)) == (1, 0)
    end
end

@testset "A represented incident flux at the bottom of the speed range" begin
    for T in (Float32, Float64)
        u = nextfloat(zero(T))
        for a = -6:7, s = 1:7
            expected = T(BigFloat(u) * s * exact_flux(BigFloat(a) / s))
            @test flux_per_density(T(a) * u, T(s) * u) == expected
        end
        ps = ParticleSet{1,T}(0)
        carry = Ref(0.0)
        id = Ref(UInt64(1))
        n = inject_face_1d!(
            ps,
            Xoshiro(31),
            zero(T),
            1,
            one(T),
            u,
            u,
            (zero(T), zero(T)),
            zero(T),
            one(T),
            u,
            carry,
            id,
        )
        @test n == 1 && ps.weight == [u]
        @test carry[] == 0 && id[] == 2
        @test all(>(zero(T)), ps.v[1])
    end
end

@testset "A uniform number selects the speed below which that share of the flux lies" begin
    for T in (Float32, Float64)
        for d in (0, 0.25, 3, 40, -0.5), share in (0.01, 0.5, 0.99), spread in (1, floatmax(T) / 64)
            speed = flux_speed(Script([share]), T(d * spread), T(spread))
            found = slower_flux(big(speed) / spread, big(d)) / total_flux(big(d))
            # Without drift the inverse is a logarithm. Otherwise the error function enters
            # twice, and the speed is stored with a relative error of eps(T).
            @test abs(found - T(share)) <= (d == 0 ? 4eps(T) : 5e-7 + 4(abs(d) + 4) * eps(T))
        end
        # A uniform number can be zero, but a particle that crosses the face has a speed.
        for d in (0, 1, -0.5)
            @test flux_speed(Script([0]), T(d), one(T)) > 0
        end
        # No spread, one below the resolution of the drift, and an overflow of drift/spread.
        for (drift, spread) in ((2, 0), (1, eps(T)^2), (floatmax(T), eps(T)))
            @test flux_speed(Script([]), T(drift), T(spread)) == drift
        end
        @test flux_speed(Script([]), -one(T), zero(T)) == 0
    end
    top = Script([prevfloat(1.0)])
    check_inputs(
        "a must be finite" => () -> flux_speed(top, NaN, 1.0),
        "σ must be finite and non-negative" => () -> flux_speed(top, 1.0, -1.0),
        "speed exceeds numeric range" => () -> flux_speed(top, floatmax() / 2, floatmax() / 4),
        # The normalization, 2.5*drift/spread, exceeds the largest Float16.
        "must be finite and positive" => () -> flux_speed(top, Float16(30000), Float16(1)),
    )
end

@testset "Speeds against an outward drift have the moments of the flux" begin
    # K[n] is the integral of s^n*exp(-b*s - s^2/2). Partial integration gives K[0] from the
    # normal distribution, K[1] = 1 - b*K[0] and K[n+1] = n*K[n-1] - b*K[n].
    for T in (Float32, Float64), b in (1, 5)
        rng = Xoshiro(11)
        speeds = [flux_speed(rng, -T(b) / 2, T(1 / 2)) for _ = 1:20_000]
        K0 = distribution(-big(b)) / density(big(b))
        K1 = 1 - b * K0
        K2 = K0 - b * K1
        K3 = 2K1 - b * K2
        for (sample, exact) in ((speeds, K2 / 2K1), (speeds .^ 2, K3 / 4K1))
            @test abs(mean(sample) - exact) <= 5std(sample) / sqrt(length(sample))
        end
    end
end

# By default, n0*a*dt/w = 3 particles of a cold beam cross the face in one step.
function inject!(
    ps;
    rng = Xoshiro(3),
    face = 1,
    inward = 1,
    n0 = 2,
    a = 3,
    σ = 0,
    ut = (5, 7),
    σt = 0,
    dt = 0.25,
    w = 0.5,
    acc = Ref(0.5),
    nextid = Ref(UInt64(11)),
)
    return inject_face_1d!(ps, rng, face, inward, n0, a, σ, ut, σt, dt, w, acc, nextid)
end

@testset "Each step injects the metered number of particles into the swept slab" begin
    for T in (Float32, Float64), inward in (1, -1)
        ps = ParticleSet{1,T}(0; q = 2, m = 4)
        acc, nextid = Ref(0.5), Ref(UInt64(11))
        @test inject!(ps; inward, acc, nextid) == 3
        @test (acc[], nextid[]) == (0.5, 14)
        @test ps.v == (fill(3inward, 3), fill(5, 3), fill(7, 3))
        # During the step the beam moves by 3/4.
        @test all(x -> 0 <= inward * (x - 1) <= 3 / 4, ps.x[1]) && allunique(ps.x[1])
        @test (ps.weight, ps.id, ps.tag) == (fill(0.5, 3), 11:13, ones(3))
        # With 3/8 of a particle in each step, the fractions add up to one in the second step.
        @test [inject!(ps; w = 4, acc, nextid) for _ = 1:3] == [0, 1, 0]
        # Nothing crosses the face without a density or a time step, even if the flux overflows.
        fast = (; a = floatmax(T), σ = floatmax(T), acc, nextid)
        @test inject!(ps; n0 = 0, fast...) == inject!(ps; dt = 0, fast...) == 0
        @test (acc[], nextid[], nparticles(ps)) == (0.625, 15, 4)
    end
    ps = ParticleSet{1,Float64}(0)
    # The product n0*a overflows before the subnormal step reduces it to one particle.
    @test inject!(ps; n0 = 1e200, a = 1e120, dt = 1e-320, w = 1, nextid = Ref(UInt64(1))) == 1
    @test inject!(ps; nextid = Ref(typemax(UInt64) - 3)) == 3

    # A thermal plasma at rest gives Rayleigh speeds, and uniform shares of the slab that a
    # particle sweeps during the step.
    N, σ, σt = 4096, 1.5, 2
    ps = ParticleSet{1,Float64}(0)
    @test inject!(ps; a = 0, σ, σt, w = flux_per_density(0.0, σ) / 2N) == N
    near(sample, average, spread) = abs(mean(sample) - average) <= 5spread / sqrt(N)
    @test near(ps.v[1], σ * sqrt(pi / 2), σ * sqrt(2 - pi / 2))
    @test near((ps.x[1] .- 1) ./ (ps.v[1] / 4), 1 / 2, 1 / sqrt(12))
    for (v, drift) in ((ps.v[2], 5), (ps.v[3], 7))
        @test near(v, drift, σt) && near((v .- drift) .^ 2, σt^2, sqrt(2) * σt^2)
    end
end

@testset "The sampled flight fits even when the full slab overflows ($T)" for T in
                                                                              (Float32, Float64)
    ps = ParticleSet{1,T}(0)
    top = floatmax(T)
    rng = Xoshiro(1)
    age = rand(Xoshiro(1), T)
    @test inject!(ps; rng, face = top, inward = -1, n0 = 0.5, a = top, dt = 2, w = top) == 1
    @test only(ps.x[1]) == T(Rational{BigInt}(top) * (1 - 2Rational{BigInt}(age)))
    @test only(ps.v[1]) == -top

    # A marker beyond the range itself still rejects the entire batch.
    stream, before = copy(rng), contents(ps)
    @test_throws "particle state must be finite" inject!(
        ps;
        rng,
        face = top,
        inward = 1,
        n0 = 0.5,
        a = top,
        dt = 2,
        w = top,
        nextid = Ref(UInt64(12)),
    )
    @test stream == rng && isempty(differences(contents(ps), before))
end

@testset "A rejected injection changes neither the particles nor the counters" begin
    ps = ParticleSet{1,Float64}(0)
    fixed = ParticleSet{1,Float64}(ps.x, ps.v, ps.weight, ps.id, view(ps.tag, :), 1, 1)
    acc, nextid = Ref(0.5), Ref(UInt64(11))
    case(message; ps = ps, options...) = message => () -> inject!(ps; acc, nextid, options...)
    top, fastest = Script([prevfloat(1.0)]), flux_per_density(0.0, floatmax())
    check_inputs(
        case("inward must be +1 or -1"; inward = 0),
        case("face_x must be finite"; face = NaN),
        case("n0 must be finite and non-negative"; n0 = -1),
        case("ut[1] must be finite"; ut = (Inf, 0.0)),
        case("ut[2] must be finite"; ut = (0.0, Inf)),
        case("σt must be finite and non-negative"; σt = -1),
        case("requires nonnegative dt"; dt = -1),
        case("nonzero dt must survive"; dt = big"1e-400"),
        case("w must be finite and positive"; w = 0),
        case("acc[] must be finite and non-negative"; acc = Ref(-0.5)),
        case("particle count must be finite"; n0 = 1e300, a = 1e300),
        case("exceeds Int capacity"; n0 = 1e19),
        case("nextid[] must be positive"; nextid = Ref(UInt64(0))),
        case("id counter exhausted"; nextid = Ref(typemax(UInt64) - 2)),
        case("invalid speed"; rng = top, a = 0, σ = floatmax(), w = fastest / 2),
        case("particle state must be finite"; σt = floatmax(), w = 0.005),
        case("cannot resize"; ps = fixed),
    )
    @test nparticles(ps) == 0 && (acc[], nextid[]) == (0.5, 11)
end

@testset "The whole id interval and the trial draws are checked before publication" begin
    for rng in (Xoshiro(3), MersenneTwister(3))
        ps = ParticleSet{1,Float64}(1)
        ps.x[1][1] = 0.25
        ps.id[1] = 12 # The middle of the proposed batch, 11:13.
        acc, nextid = Ref(0.5), Ref(UInt64(11))
        before, stream = contents(ps), copy(rng)
        @test_throws "overlaps a live particle" inject!(ps; acc, nextid, rng)
        @test nextid[] == 11
        nextid[] = 13
        @test_throws "particle state must be finite" inject!(
            ps;
            rng,
            acc,
            nextid,
            σt = floatmax(),
            w = 0.005,
        )
        @test isempty(differences(contents(ps), before))
        @test rng == stream && (acc[], nextid[]) == (0.5, 13)
        @test inject!(ps; rng, acc, nextid) == 3
        @test ps.id == 12:15 && rng != stream
    end
end

@testset "A draw budget limits the uniform numbers without changing them" begin
    plain = Xoshiro(7)
    limited = H._ReservoirDrawView(copy(plain), 100, 0)
    @test rand(limited) == rand(plain) && limited.used == 1
    @test rand(limited, Float32) == rand(plain, Float32) && limited.used == 2
    @test rand(limited, Float64) == rand(plain, Float64) && limited.used == 3
    @test randn(limited) == randn(plain) && limited.used >= 4
    limited.limit = limited.used
    message = "reservoir uniform-request budget exhausted (limit $(limited.limit))"
    @test_throws message rand(limited)
    @test_throws ReservoirDrawBudgetError(limited.limit) rand(limited)
    @test limited.rng == plain && limited.used == limited.limit
end
