# Relaxation of one population, collisions with a neutral gas and ionization.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/collisions.jl")

const CLOUD = [[3, -2, 9], [-11, 4, 2], [8, 8, -5], [0, -6, 1], [2, 1, 13], [-7, 5, 3]] ./ 10
const WEIGHTS = [0, 1, 0.5, 2, 0.7, 3]

mean(v, w) = sum(w .* v) / sum(w)
spread(v, w) = sum(w .* map(u -> sum(abs2, u - mean(v, w)), v)) / sum(w)

# Each particle takes a new velocity of the common Maxwellian with the probability 1-exp(-n).
# Then a shift and a factor give the chosen particles their old mean velocity and energy back.
function relaxed(ps, depth, rng)
    v, weight, draw = velocities(ps), big.(ps.weight), Replay(rng)
    chosen = findall(_ -> draw(:uniform) < -expm1(-depth), v)
    if length(chosen) >= 2
        u, thermal = mean(v, weight), sqrt(spread(v, weight) / 3)
        new = [u + thermal * [draw(:normal) for _ = 1:3] for _ in chosen]
        old, w = v[chosen], weight[chosen]
        factor = sqrt(spread(old, w) / spread(new, w))
        v[chosen] = [mean(old, w) + factor * (s - mean(new, w)) for s in new]
    end
    isempty(draw.left) || error("the source drew more numbers than the formula")
    return v
end

@testset "Relaxation keeps the momentum and the energy, $T" for T in (Float32, Float64)
    e = T === Float32 ? 1e18 : 1e153 # The squares almost reach the ends of the range.
    for (speed, size) in ((1, 1), (e, 1 / e^2), (1 / e, e^2)), seed = 1:4
        ps = particles(T, speed .* CLOUD; weight = size .* WEIGHTS)
        start, rng = deepcopy(ps), Draws(; seed)
        work = ntuple(_ -> zeros(T, 6), 3)
        options = seed == 1 ? (;) : (; work, selection_work = fill(true, 6))
        @test collide_bgk!(ps, 0.7, 2; rng, options...) === ps
        @test worst(ps, wide(() -> relaxed(start, big(T(0.7)) * 2, rng))) <= 64
        seed == 1 && @test ps.v != start.v
    end
    # A particle is chosen if its number lies below the probability.
    p = -expm1(-0.7)
    for (factor, changes) in ((1 - 8eps(T), true), (1 + 8eps(T), false))
        ps, chosen = particles(T, CLOUD), [:uniform => k < 3 ? factor * p : 1 for k = 1:6]
        collide_bgk!(ps, 0.7, 1; rng = Draws(chosen...))
        @test (ps.v[1] != getindex.(CLOUD, 1) .|> T) == changes
    end
end

@testset "Relaxation can leave the particles as they are" begin
    always(count, draws...) = Draws(fill(:uniform => 0, count)..., draws...)
    same(ps, rng, rate = 1, dt = 1) =
        contents(ps) == contents(collide_bgk!(deepcopy(ps), rate, dt; rng))
    cloud(weight = WEIGHTS) = particles(Float64, CLOUD; weight)
    rng = Draws()
    @test same(cloud(), rng, 0) && same(cloud(), rng, 1, 0) && same(cloud(0), rng)
    @test same(particles(Float64, CLOUD[1:1]), rng)
    @test isempty(rng.record)
    # One particle alone has no spread, equal new velocities cannot get one, and equal old
    # velocities keep theirs.
    @test same(cloud(), Draws(:uniform => 0, fill(:uniform => 0.9, 5)...))
    @test same(cloud(), always(6, fill(:normal => 1, 18)...))
    @test same(particles(Float64, CLOUD[[1, 1, 2]]), always(2, :uniform => 0.9))
    # The chosen particles have no weight.
    @test same(cloud([0, 0, 1, 1, 1, 1]), always(2, fill(:uniform => 0.9, 4)...))
end

# The particle and a neutral one scatter with the probability 1-exp(-n) into any direction, seen
# from their centre of mass.
function scattered(ps, dt, (; nσ, T_n, m_n, u_n), rng)
    draw, thermal = Replay(rng), sqrt(big(T_n) / m_n)
    v = map(velocities(ps)) do v
        neutral = big.(collect(u_n)) + thermal * [draw(:normal) for _ = 1:3]
        speed = norm(v - neutral)
        iszero(speed) && return v
        draw(:uniform) < -expm1(-big(nσ) * speed * dt) || return v
        cosine, angle = 2draw(:uniform) - 1, 2 * big(pi) * draw(:uniform)
        direction = [sqrt(1 - cosine^2) .* reverse(sincos(angle))...; cosine]
        (big(ps.m) * v + m_n * neutral + m_n * speed * direction) / (big(ps.m) + m_n)
    end
    isempty(draw.left) || error("the source drew more numbers than the formula")
    return v
end

@testset "Neutral particles scatter in the centre of mass, $T" for T in (Float32, Float64)
    e = T === Float32 ? 1e30 : 1e250
    usual = (; nσ = 0.8, T_n = 0.6, m_n = 2, u_n = (0.1, -0.3, 0.2))
    for (m, dt, changes) in (
        (0.5, 1.5, (;)),
        (3, 1.5, (; T_n = 0)),
        # Masses, rates and temperatures at both ends of the range.
        (e, 1.5, (; m_n = e / 2)),
        (e, 1.5, (; m_n = 1 / e, T_n = 1 / e)),
        (1 / e, 1.5, (; m_n = e, T_n = e)),
        (1, e, (; nσ = 1 / e)),
        (1, 1 / e, (; nσ = e)),
        (1, 1, (; T_n = e, m_n = 1 / e, nσ = 1 / e)),
        (1, 1, (; T_n = 1 / e, m_n = e, nσ = 1)),
    )
        settings, ps = map(x -> T.(x), (; usual..., changes...)), particles(T, CLOUD; m)
        for seed = 1:3
            start, rng = deepcopy(ps), Draws(; seed)
            work = seed == 1 ? nothing : ntuple(_ -> zeros(T, 6), 3)
            @test collide_neutral_mcc!(ps, dt; settings..., rng, work) === ps
            @test worst(ps, wide(() -> scattered(start, T(dt), settings, rng))) <= 64
        end
    end
    # Both equal a neutral particle at rest, so only the first one can collide.
    rng, ps = Draws(; seed = 2), particles(T, [1, 0, 0], [0, 0, 0])
    collide_neutral_mcc!(ps, 1; nσ = 1, T_n = 0, rng)
    @test count(==(:uniform), first.(rng.record)) in (1, 3)
    # A single particle collides too.
    rng = Draws()
    collide_neutral_mcc!(particles(T, [1, 0, 0]), 1; nσ = 1, T_n = 0, rng)
    @test !isempty(rng.record)
    # A drift brings an overflowing product back into the range.
    M = floatmax(T)
    @test H._neutral_sample(-M, M / 2, T(3)) == M / 2
end

@testset "Thermal motion nearly cancels the neutral drift, $T" for T in (Float32, Float64)
    # 3(1 + eps)/2 rounds to 1.5 + 2eps. The true z component is -eps/2.
    drift = (zero(T), zero(T), -(T(1.5) + 2eps(T)))
    draws = (:normal => 0, :normal => 0, :normal => nextfloat(one(T)))
    gas = (; T_n = T(2.25), m_n = one(T), u_n = drift)
    # Reversal for equal masses transfers the target velocity to the electron.
    rng = Draws(draws..., fill(:uniform => 0, 3)...)
    p = particles(T, [0, 0, 0])
    collide_neutral_mcc!(p, one(T); nσ = 128 / eps(T), gas..., rng)
    @test map(only, p.v) == (0, 0, -eps(T) / 2)
    @test isempty(rng.chosen)
    e = particles(T, [1, 0, 0]; q = -1)
    i = particles(T, [0, 0, 0])
    rng = Draws(:uniform => 0, draws..., draws...)
    @test ionize_mcc!(e, i, one(T); nσ_iz = 128, E_iz = 0, gas..., rng) == 1
    @test map(last, e.v) == map(last, i.v) == (0, 0, -eps(T) / 2)
    @test isempty(rng.chosen)
end

@testset "A subnormal impulse can move a normal drift, $T" for T in (Float32, Float64)
    unit = floatmin(T)
    drift = T(5 / 4) * unit
    u_n = (drift - unit / 8, drift, drift)
    gas = (; nσ = inv(unit), T_n = zero(T), m_n = T(0.3), u_n)
    ps = particles(T, fill(drift, 3))
    before, rng = deepcopy(ps), Draws(; seed = T === Float32 ? 7 : 8)
    collide_neutral_mcc!(ps, 1024; gas..., rng)
    result = wide(() -> scattered(before, T(1024), gas, rng))
    @test map(only, ps.v) == Tuple(T.(only(result)))
end

@testset "Elastic scattering preserves a shared velocity normal to the kick" begin
    # The relative speed is 3/2. With masses 1 and 2 the scattering
    # radius is one. On the selected axis the centre is exactly 7/8.
    for T in (Float32, Float64), d = 1:3, offset in (-1, 0, 1)
        polar, turn = T.(((3 / 4, 1 / 4), (1 / 4, 1 / 2), (1 / 2, 1 / 16))[d])
        if d == 3
            polar += offset * eps(T) / 2
        else
            turn += offset * eps(T) / 2
        end
        draw = Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => polar, :uniform => turn)
        v = fill(T(7 / 8), 3)
        gas = ntuple(c -> c == mod1(d + 1, 3) ? T(-5 / 8) : v[c], 3)
        ps = particles(T, v)
        collide_neutral_mcc!(ps, 1; nσ = 64, T_n = 0, m_n = 2, u_n = gas, rng = draw)
        z = 2big(polar) - 1
        s, c = sincospi(2big(turn))
        r = sqrt(1 - z^2)
        expected = T(big(v[d]) + (r * c, r * s, z)[d])
        @test only(ps.v[d]) == expected
        @test iszero(offset) == (expected == v[d])
        @test isempty(draw.chosen)
    end
end

@testset "Only the final scattered velocity has to fit" begin
    for T in (Float32, Float64), turn in (0, 1 / 2)
        M = floatmax(T)
        v = T[M, M/2, M/2]
        gas = (M, zero(T), M / 2)
        ps = particles(T, v; m = 3)
        rng = Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => 3 / 4, :uniform => turn)
        op() = collide_neutral_mcc!(ps, 1; nσ = 1, T_n = 0, m_n = 20, u_n = gas, rng)
        if iszero(turn)
            @test_throws "scattered velocity must be finite" op()
            @test map(only, ps.v) == Tuple(v)
        else
            op()
            # Centre x is exactly M. Its two rounded terms overflow before
            # the negative radial contribution can reduce the velocity.
            @test only(ps.v[1]) == T(big(M) * (1 - 5sqrt(big(3)) / 23))
            @test all(isfinite, map(only, ps.v))
        end
        @test isempty(rng.chosen)
    end
end

@testset "Collinear elastic collisions keep the smaller speed, $T" for T in (Float32, Float64)
    fast = ldexp(one(T), precision(T) + 4)
    angles = (
        ((0, 0, -1), 0.125),
        ((1, 0, 0), 0),
        ((1, 1, 0), 1 / 8),
        ((0, 1, 0), 2 / 8),
        ((-1, 1, 0), 3 / 8),
        ((-1, 0, 0), 4 / 8),
        ((-1, -1, 0), 5 / 8),
        ((0, -1, 0), 6 / 8),
        ((1, -1, 0), 7 / 8),
    )
    for (direction, turn) in angles
        axial(speed) = map(component -> T(-component * speed), direction)
        for (speed, partner, m, n) in
            ((1, fast, 1, 1), (fast, 1, 1, 1), (1, fast, 1, 3), (fast, 1, 3, 1))
            ps = particles(T, collect(axial(speed)); m)
            rng = Draws(
                fill(:normal => 0, 3)...,
                :uniform => 0.5,
                :uniform => (iszero(direction[3]) ? 0.5 : 0),
                :uniform => turn,
            )
            collide_neutral_mcc!(ps, 1; nσ = 1, T_n = 0, m_n = n, u_n = axial(partner), rng)
            # Forward scattering preserves the incident speed. For a reversal
            # the relative velocity changes sign about the common centre.
            expected = if speed < partner
                speed
            else
                center = (m * BigFloat(speed) + n * partner) / (m + n)
                2center - speed
            end
            @test map(only, ps.v) == axial(expected)
            @test length(rng.record) == 6
        end
    end
end

@testset "Resolved oblique scattering near each quarter turn, $T" for T in (Float32, Float64)
    v = (T(1), T(-2), T(3))
    u = (T(-4), T(5), T(-6))
    z = T(-3 / 8)
    for quarter = 0:4, t in (prevfloat(T(quarter) / 4), T(quarter) / 4, nextfloat(T(quarter) / 4))
        0 <= t < 1 || continue
        s, c = sincospi(2t)
        r = sqrt(1 - z * z)
        direction = (r * c, r * s, z)
        reference = H._neutral_exact_scatter(v, u, direction, t, T(2), T(3))
        @test isequal(H._neutral_precise_scatter(v, u, direction, t, T(2), T(3)), reference)
        if H._boris_accuracy_mode()
            bounded = H._neutral_bounded_scatter(v, u, z, t, T(2), T(3))
            @test bounded === nothing || isequal(bounded, reference)
        end
    end
end

@testset "A small azimuth retains the direction of the impulse, $T" for T in (Float32, Float64)
    turn, draw = nextfloat(zero(T)), prevfloat(one(T))
    speed = ldexp(one(T), T === Float32 ? 95 : 900)
    ps = particles(T, T[speed, 0, 0])
    rng = Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => draw, :uniform => turn)
    collide_neutral_mcc!(ps, 1; nσ = 1, T_n = 0, rng)
    expected = wide() do
        z = 2BigFloat(draw) - 1
        T(BigFloat(speed) * sqrt(1 - z^2) * sinpi(2BigFloat(turn)) / 2)
    end
    @test only(ps.v[2]) === expected && expected > 0
end

@testset "A small azimuth can decide a subsequent ionization" begin
    turn = 0x1p-100
    # The two transverse velocities cancel the first-order deflection.
    v = [-1.0, -2pi * turn, 0.0]
    u = (0.0, Float64(-2big(pi) * turn - v[2]), 0.0)
    gas = (; nσ = 1.0, T_n = 0.0, m_n = 1.0, u_n = u)
    ps = particles(Float64, v; q = -1)
    before = deepcopy(ps)
    rng = Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => 0.5, :uniform => turn)
    collide_neutral_mcc!(ps, 1; gas..., rng)
    expected = wide(() -> only(scattered(before, 1.0, gas, rng)))
    @test map(only, ps.v) === Tuple(Float64.(expected))
    @test sum(abs2, expected) / 2 < 0x1p-400
    ions = ParticleSet{1,Float64}(0; q = 1, m = 2)
    @test ionize_mcc!(ps, ions, 1; nσ_iz = 0x1p200, E_iz = 0x1p-400, rng = Draws()) == 0
end

@testset "Small mass fractions can transfer a resolved velocity, $T" for T in (Float32, Float64)
    high, low = T == Float32 ? (100, -60) : (900, -190)
    m = ldexp(one(T), high)
    for exponent in (low, high + Base.exponent(floatmin(T)) - 5)
        m_n = ldexp(one(T), exponent)
        gas = (; nσ = one(T), T_n = zero(T), m_n, u_n = (m, zero(T), zero(T)))
        ps = particles(T, [0, 0, 0]; m)
        start, rng = deepcopy(ps), Draws(; seed = 5)
        collide_neutral_mcc!(ps, 1; gas..., rng)
        @test worst(ps, wide(() -> scattered(start, one(T), gas, rng))) <= 64
    end
end

# The first particle has no weight, but it takes part.
function electrons(::Type{T}, v; weight = 0:length(v)-1, q = -2, m = 0.5) where {T}
    ps = particles(T, v; weight, q, m)
    ps.x[1] .= eachindex(ps.weight) ./ 8
    ps.id .= 10 .+ eachindex(ps.weight)
    return ps
end
ions(T; count = 0, q = 2) = electrons(T, fill([0.0, 0, 0], count); q, m = 100)

@testset "A subnormal relative speed gives an ordinary collision probability" begin
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        v = T[tiny, tiny, 0]
        rate, dt = inv(floatmin(T)), ldexp(one(T), precision(T) - 2)
        # The optical depth is √2/2, so a draw of 1/2 collides. Rounding
        # the speed to one subnormal unit first gives a depth of 1/2.
        e = electrons(T, [v]; weight = 1)
        rng = Draws(:uniform => 0.5)
        @test ionize_mcc!(e, ions(T), dt; nσ_iz = rate, E_iz = 0, rng) == 1
        # Equal masses, cos(χ) = 3/4 and φ = π/4 give three components
        # between half and one unit. The centre and radius must add first.
        ps = particles(T, v)
        rng = Draws(fill(:normal => 0, 3)..., :uniform => 0.5, :uniform => 0.875, :uniform => 0.125)
        collide_neutral_mcc!(ps, dt; nσ = rate, T_n = 0, rng)
        @test map(first, ps.v) == (tiny, tiny, tiny)
    end
    # Positive threshold. The energy is twice the smallest Float32.
    # The same depth gives 0.5069313, or 0.5069543 after premature rounding.
    tiny = nextfloat(0.0f0)
    mass, v = inv(floatmin(Float32)), ldexp(tiny, 12)
    e = electrons(Float32, [[v, v, 0.0f0]]; weight = 1, m = mass)
    rng = Draws(:uniform => 0.50694)
    @test ionize_mcc!(e, ions(Float32), 1024; nσ_iz = mass, E_iz = tiny, rng) == 0
end

@testset "The optical depth rounds only once at the first midpoint" begin
    for T in (Float32, Float64)
        q = nextfloat(zero(T))
        # The norm or the product rounds to 1/2 before the last scaling.
        # Use the stored velocities, rate and interval for the decision.
        for (v, dt) in
            ((T[0, 5/8, 0], T(4 / 5)), (T[0, 1/2, eps(T)], one(T)), (T[0, 1/2, 0], one(T)))
            Q = Rational{BigInt}
            hit = Q(dt)^2 * sum(x -> Q(x)^2, v) > 1 // 4
            e = electrons(T, [v]; weight = 1)
            rng = Draws(:uniform => 0)
            @test ionize_mcc!(e, ions(T), dt; nσ_iz = q, E_iz = 0, rng) == hit
            @test length(rng.record) == (hit ? 7 : 1)
            p = particles(T, v)
            rng = Draws(fill(:normal => 0, 3)..., :uniform => 0)
            collide_neutral_mcc!(p, dt; nσ = q, T_n = 0, rng)
            @test length(rng.record) == (hit ? 6 : 4)
        end
        for v in ((q, q, q), (3q, -q, 2q), (q, floatmin(T) / 4, -q)),
            dt in (eps(T), one(T), inv(eps(T)))

            rate = inv(floatmin(T))
            expected = H._collision_exact_probability(v, rate, dt)
            @test H._collision_probability(rate, hypot(v...), dt, v) === expected
        end
    end
end

@testset "An electron pays for each new pair, $T" for T in (Float32, Float64)
    # Half the mass times the squared speed is 1/4 times 14, 4, 6, 9 and 0.
    speeds = [[1, -2, 3], [0, 2, 0], [2, 1, -1], [1, 2, 2], [0, 0, 0.0]]
    gas = (; T_n = 0.6, m_n = 2, u_n = (0.1, -0.3, 0.2))
    for E_iz in (1, 0), seed = 1:4
        e, i, rng = electrons(T, speeds), ions(T; count = 1), Draws(; seed)
        born = ionize_mcc!(e, i, 0.5; nσ_iz = 0.6, E_iz, gas..., rng)
        draw, allowed = Replay(rng), E_iz == 1 ? (1, 3, 4) : (1, 2, 3, 4)
        # The electron with exactly the energy 1 does not ionize.
        paid = filter(p -> draw(:uniform) < -expm1(-T(0.6) * norm(speeds[p]) / 2), allowed)
        @test (born, nparticles(e), nparticles(i)) == (length(paid), 5 + born, 1 + born)
        thermal = sqrt(T(0.6) / 2)
        for (k, p) in enumerate(paid)
            left = sqrt(1 - E_iz / (sum(abs2, speeds[p]) / 4))
            @test [v[p] for v in e.v] ≈ left * speeds[p] rtol = 8eps(T)
            for (ps, at) in ((e, 5 + k), (i, 1 + k))
                neutral = collect(gas.u_n) + thermal * [draw(:normal) for _ = 1:3]
                @test [v[at] for v in ps.v] ≈ neutral rtol = 8eps(T)
                @test (ps.x[1][at], ps.weight[at]) == (p / 8, p - 1)
            end
        end
        @test isempty(draw.left)
        others = setdiff(1:5, paid)
        @test [[v[p] for v in e.v] for p in others] == speeds[others]
        @test e.id == [11:15; 16:15+born]
        @test i.id == [11; 12:11+born]
    end
end

@testset "Numbers at the limits decide correctly, $T" for T in (Float32, Float64)
    function after(v, E_iz; m = 2, nσ_iz = 1, dt = 1, rng = Draws(:uniform => 0))
        e, i = electrons(T, [v]; m), ions(T)
        return ionize_mcc!(e, i, dt; nσ_iz, E_iz, rng) == 1 ? [v[1] for v in e.v] : nothing
    end
    # With the mass two the energy is the squared speed.
    speed = T(1.1)
    limit = Rational{BigInt}(speed)^2
    below, above = T(limit, RoundDown), T(limit, RoundUp)
    @test after([speed, 0, 0], above) === nothing
    for loss in (below, below * (1 - T(2)^-8), below * (1 - T(2)^-10))
        cooled = wide(() -> sqrt(BigFloat(limit - Rational{BigInt}(loss))))
        @test after([speed, 0, 0], loss)[1] ≈ cooled rtol = 2eps(T)
    end
    @test after([T(1.5), 0, 0], T(2.25)) === nothing
    # The square of the speed or even the speed is too large to be stored. The energies are the
    # square of M/2, then 2M and 6M.
    M = floatmax(T)
    @test after([M / 2, 0, 0], 1) == [M / 2, 0, 0]
    @test after([-M / 2, 0, 0], M; m = 16 / M)[1] ≈ -M / 2 * sqrt(T(1) / 2) rtol = 4eps(T)
    @test after([M, -M, M], M; m = 4 / M) / M ≈ [1, -1, 1] * sqrt(5 / 6) rtol = 4eps(T)
    # The speed cannot be stored, but the probability is 1-exp(-1/2).
    rate, dt = 1 / 2sqrt(3) / 1024, 1024 / M
    for (factor, ionizes) in ((1 - 8eps(T), true), (1 + 8eps(T), false))
        rng = Draws(:uniform => -factor * expm1(-0.5))
        @test (after([M, M, M], 1; nσ_iz = rate, dt, rng) !== nothing) == ionizes
    end
end

@testset "New particles take the next free numbers" begin
    function ids(e_next, i_next)
        e, i = electrons(Float64, [[2, 0, 0], [3.0, 0, 0]]), ions(Float64; count = 3)
        law = (; nσ_iz = 1, E_iz = 0.1, rng = Draws(:uniform => 0, :uniform => 0))
        ionize_mcc!(e, i, 1; law..., e_nextid = e_next, i_nextid = i_next)
        left = map(counter -> counter === nothing ? 0 : counter[], (e_next, i_next))
        return e.id[3:4], i.id[4:5], left
    end
    @test ids(nothing, nothing) == ([13, 14], [14, 15], (0, 0))
    @test ids(Ref(UInt64(40)), Ref(UInt64(0))) == ([40, 41], [14, 15], (42, 16))
    # One counter for both species gives each pair neighbouring numbers.
    shared = Ref(UInt64(1))
    @test ids(shared, shared) == ([14, 16], [15, 17], (18, 18))
end

@testset "Refused collisions change nothing" begin
    M, space = floatmax(), ntuple(_ -> zeros(2), 3)
    pair(a = [1, 0, 0], b = [0, 1, 0]; weight = 1, m = 1) = particles(Float64, a, b; weight, m)
    always(draws...) = Draws(:uniform => 0, :uniform => 0, draws...)
    relax(rate = 1, dt = 1; rng = always(), options...) =
        ps -> collide_bgk!(ps, rate, dt; rng, options...)
    neutral(dt = 1; options...) =
        ps -> collide_neutral_mcc!(ps, dt; nσ = 1, T_n = 1, rng = Draws(), options...)
    # The third uniform number is the angle around the axis, and the second one its cosine.
    sideways = Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => 0.5, :uniform => 0)
    shared = pair()
    (; x, v, weight, id, tag, q, m) = pair()
    overlapping = ParticleSet{1,Float64}(x, (v[1], v[1], v[2]), weight, id, tag, q, m)
    light = particles(Float64, [1e170, 0, 0], [-1e170, 0, 0], [0, 0, 0]; weight = [1e-40, 1e-40, 1])
    check_unchanged(
        "collision frequency ν must be finite and non-negative" => (relax(-1), pair()),
        "requires nonnegative dt" => (relax(1, -1), pair()),
        "nonzero dt must survive" => (relax(1, big"1e-400"), pair()),
        "particle 2 velocity component 3 must be finite" => (relax(), pair([1, 0, 0], [0, 0, NaN])),
        "particle 2 weight must be finite" => (relax(), pair(; weight = [1, Inf])),
        "below the normalized numeric range" => (relax(), pair(; weight = [1e-200, 1e200])),
        "thermal energy exceeds" => (relax(), pair([1e200, 0, 0], [-1e200, 0, 0])),
        "selected thermal energy exceeds" => (relax(; rng = always(:uniform => 0.9)), light),
        "corrected thermal energy exceeds" => (
            relax(; rng = always(fill(:normal => 1e10, 3)..., fill(:normal => -1e10, 3)...)),
            pair([1e150, 0, 0], [-1e150, 0, 0]),
        ),
        "sampled velocity must be finite" => (relax(; rng = always(:normal => Inf)), pair()),
        "selection_work must be an AbstractVector{Bool}" =>
            (relax(; selection_work = [1, 2]), pair()),
        "selection_work axes" => (relax(; selection_work = [true]), pair()),
        "work must be a 3-tuple" => (relax(; work = space[1]), pair()),
        "nσ (density×cross-section) must be finite and non-negative" =>
            (neutral(; nσ = -1), pair()),
        "requires nonnegative dt" => (neutral(-1), pair()),
        "nonzero dt must survive" => (neutral(big"1e-400"), pair()),
        "T_n must be finite and non-negative" => (neutral(; T_n = -1), pair()),
        "m_n must be finite and positive" => (neutral(; m_n = 0), pair()),
        "particle mass ps.m must be finite and positive" => (neutral(), pair(; m = 0)),
        "u_n[2] must be finite" => (neutral(; u_n = (0.0, Inf, 0.0)), pair()),
        "particle 1 velocity component 1 must be finite" => (neutral(), pair([Inf, 0, 0])),
        "neutral thermal speed exceeds" => (neutral(; T_n = 1e300, m_n = nextfloat(0.0)), pair()),
        "sampled neutral velocity must be finite" =>
            (neutral(; rng = Draws(:normal => Inf)), pair()),
        "relative velocity exceeds" => (neutral(; T_n = 0, u_n = (-M, 0.0, 0.0)), pair([M, 0, 0])),
        "relative speed exceeds" => (neutral(; T_n = 0), pair([M, M, 0])),
        "scattered velocity must be finite" => (
            neutral(; T_n = 0, m_n = 1e3, u_n = (0.9M, 0.0, 0.0), rng = sideways),
            pair([0.9M, 0.9M, 0]),
        ),
        "work must not alias particle storage" => (neutral(; work = shared.v), shared),
        "collide_bgk!: particle velocities must not overlap" => (relax(), overlapping),
        "collide_neutral_mcc!: particle velocities must not overlap" => (neutral(), overlapping),
    )
end

@testset "Refused ionization changes nothing" begin
    ionize(dt = 1; rng = Draws(:uniform => 0), options...) =
        (e, i) -> ionize_mcc!(e, i, dt; nσ_iz = 1, E_iz = 0.5, rng, options...)
    fast(; options...) = electrons(Float64, [[2.0, 0, 0]]; options...)
    function changed(change!, ps = fast())
        change!(ps)
        return ps
    end
    # The arrays of the last component cannot grow, or two components share one.
    function stored(ps; tag = ps.tag, weight = ps.weight)
        (; x, v, id, q, m) = ps
        return ParticleSet{1,Float64}(x, v, weight, id, tag, q, m)
    end
    usual, top, fixed = ions(Float64), typemax(UInt64), view(zeros(UInt32, 1), :)
    both, heavy, last_id = fast(), ions(Float64; count = 1), Ref(top - 1)
    alike = ParticleSet{1,Float64}(both.x, both.v, both.weight, both.id, both.tag, 2.0, 100.0)
    check_unchanged(
        "nσ_iz must be finite and non-negative" => (ionize(; nσ_iz = -1), fast(), usual),
        "requires nonnegative dt" => (ionize(-1), fast(), usual),
        "nonzero dt must survive" => (ionize(big"1e-400"), fast(), usual),
        "E_iz must be finite and non-negative" => (ionize(; E_iz = -1), fast(), usual),
        "T_n must be finite and non-negative" => (ionize(; T_n = -1), fast(), usual),
        "m_n must be finite and positive" => (ionize(; m_n = 0), fast(), usual),
        "u_n[3] must be finite" => (ionize(; u_n = (0.0, 0.0, NaN)), fast(), usual),
        "electron mass must be finite and positive" => (ionize(), fast(; m = 0), usual),
        "ion mass must be finite and positive" =>
            (ionize(), fast(), changed(i -> i.m = -1, ions(Float64))),
        "electron charge must be finite" => (ionize(), fast(; q = -Inf), usual),
        "ion charge must be finite" => (ionize(), fast(), ions(Float64; q = Inf)),
        "electron species charge must be negative" => (ionize(), fast(; q = 2), usual),
        "ion species charge must be positive" => (ionize(), fast(), ions(Float64; q = -2)),
        "charges must be exactly opposite" => (ionize(), fast(), ions(Float64; q = 3)),
        "storage must not alias" => (ionize(), both, alike),
        "particle 1 velocity component 2 must be finite" =>
            (ionize(), changed(e -> e.v[2][1] = NaN), usual),
        "ionized electron 1 weight must be finite" => (ionize(), fast(; weight = -1), usual),
        "ionized electron 1 position component 1 must be finite" =>
            (ionize(), changed(e -> e.x[1][1] = NaN), usual),
        "electron destination" => (ionize(), stored(fast(); tag = fixed), usual),
        "ion destination" => (ionize(), fast(), stored(heavy; weight = heavy.x[1])),
        "electron particle id space is exhausted" => (ionize(), changed(e -> e.id[1] = top), usual),
        "electron particle id counter is exhausted" =>
            (ionize(; e_nextid = Ref(top)), fast(), usual),
        "global pair id space is exhausted" =>
            (ionize(; e_nextid = last_id, i_nextid = last_id), fast(), usual),
        "ion particle id space is exhausted" =>
            (ionize(), fast(), changed(i -> i.id[1] = top, ions(Float64; count = 1))),
        "newborn velocities must be finite" =>
            (ionize(; rng = Draws(:uniform => 0, :normal => Inf)), fast(), usual),
    )
    # Slow electrons, a zero rate and a zero time draw nothing.
    rng = Draws()
    slow = electrons(Float64, [[1.0, 0, 0]])
    @test ionize(; rng)(slow, usual) == ionize(0; rng)(fast(), usual) == 0
    @test ionize(; rng, nσ_iz = 0)(fast(), usual) == 0
    @test ionize(; rng)(ions(Float64; q = -2), usual) == 0
    @test isempty(rng.record)
end

@testset "A nonzero MCC input must survive conversion, $T" for T in (Float32, Float64)
    tiny = BigFloat(nextfloat(zero(T))) / 4
    # This primary has roughly half the binding energy. Losing the threshold
    # would make the large hazard create a pair with probability one.
    speed = T(sqrt(tiny))
    e = electrons(T, [[speed, zero(T), zero(T)]]; m = 1)
    @test big(speed)^2 < 2tiny
    i, rng = ions(T), Draws()
    for value in (tiny, -tiny)
        drift = (value, zero(value), zero(value))
        for change in ((nσ_iz = value,), (T_n = value,), (E_iz = value,), (u_n = drift,))
            law = (; nσ_iz = T(1024) / speed, E_iz = 0, rng, change...)
            @test_throws "must survive conversion" ionize_mcc!(e, i, 1; law...)
        end
        for change in ((nσ = value,), (T_n = value,), (u_n = drift,))
            law = (; nσ = 1, T_n = 0, rng, change...)
            @test_throws "must survive conversion" collide_neutral_mcc!(e, 1; law...)
        end
    end
    @test isempty(rng.record) && (nparticles(e), nparticles(i)) == (1, 0)
    @test ionize_mcc!(e, i, 1; nσ_iz = -0.0, E_iz = -0.0, rng) == 0
end

@testset "Collisions with given work arrays allocate nothing, $T" for T in (Float32, Float64)
    ps, work, rng = particles(T, CLOUD), ntuple(_ -> zeros(T, 6), 3), Xoshiro(1)
    options = (; rng, work, selection_work = fill(false, 6))
    @test allocations(collide_bgk!, ps, 0.5, 1; options...) == 0
    @test allocations(collide_neutral_mcc!, ps, 0.5; nσ = 1, T_n = 1, rng, work) == 0
end
