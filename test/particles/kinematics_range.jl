# The shared particle kinematics up to the limits of the number range: drifts, the Lorentz factor,
# Euler half steps, full Lorentz steps, and the certificates that admit a batch of particles.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/exact_steps.jl")

const FLOATS = (Float16, Float32, Float64)

# Numbers for which x + partner * factor lies halfway between the largest number and the next
# power of two. The exact value rounds to infinity, but both rounded operations stay below.
function overflow_tie(::Type{T}) where {T}
    step, half = eps(floatmax(T)), ldexp(one(T), exponent(floatmax(T)))
    # The partner is a number of type T, because 2^11 + 1 and 2^53 + 1 are multiples of 3 and
    # 2^24 + 1 is one of 97.
    factor = T(T === Float32 ? 97 / 64 : 3 / 2)
    return half - step, nearest(T, (Q(half) + Q(step) / 2) / Q(factor)), factor
end

@testset "A drift overflows only where the exact position does" begin
    drift = H._particle_coordinate
    for T in FLOATS
        top = floatmax(T)
        @test drift(T(3), T(-5), T(1 / 4)) === T(7 / 4)
        # The displacement alone leaves the range, or the position does.
        @test drift(top, -top, T(2)) === -top && drift(top, top, one(T)) === T(Inf)
        x, v, dt = overflow_tie(T)
        @test drift(x, v, dt) === T(Inf) && drift(-x, -v, dt) === T(-Inf)
        # One step lower the exact position is the largest number, and the plain sum is kept.
        @test drift(prevfloat(x), v, dt) === prevfloat(top)
        @test isnan(drift(T(Inf), T(-Inf), one(T)))
    end
    @test drift(1 // 3, 1 // 2, 1 // 5) === 13 // 30
end

@testset "The Lorentz factor is accurate up to the speed of light" begin
    for T in FLOATS
        reach = (8, 60, 500)[findfirst(==(T), FLOATS)]
        for s in (-reach, 0, reach), k = 1:(precision(T)-2)
            # The direction (0.6, -0.48, 0.64) has the length 1.
            c = ldexp(T(1.5), s)
            v = T.(c .* (0.6, -0.48, 0.64) .* (1 - exp2(-k)))
            exact = inv(sqrt(1 - BigFloat(dot(Q.(v), Q.(v)) / Q(c)^2)))
            square, valid = H._subluminal_velocity_parts(v, c)
            gamma, resolved = H._conditioned_lorentz_factor(v, c, square)
            # The plain formula serves up to v²/c² = 1/2, where it is good to three units.
            limit = (square <= 1 / 2 ? 3 : 1) * eps(nearest(T, exact))
            @test valid && resolved && abs(gamma - exact) <= limit
        end
        # The gap 1 - v²/c² vanishes, or v/c leaves the range.
        for (v, c) in ((one(T), one(T)), (floatmax(T), nextfloat(zero(T))))
            @test H._scaled_lorentz_factor(T(7), (v, zero(T), zero(T)), c) === (T(7), false)
        end
    end
end

@testset "A velocity is accepted only if its exact length is below the speed of light" begin
    for T in (Float32, Float64)
        rng = Xoshiro(1)
        cases = map(1:4000) do _
            direction = randn(rng, 3)
            v = Tuple(T.(direction ./ magnitude(direction)))
            square, valid = H._subluminal_velocity_parts(v, one(T))
            return square < 1, dot(Q.(v), Q.(v)) < 1, valid
        end
        @test all(((rounded, exact, valid),) -> valid == (rounded && exact), cases)
        # Rounding alone would accept some velocities that are too fast.
        @test (true, false, false) in cases && (true, true, true) in cases
        # The length of (7, 14, 22) is exactly 27.
        square, valid = H._subluminal_velocity_parts(T.((7, 14, 22)), T(27))
        @test square < 1 && !valid
    end
    fast, message = (2.0, 0.0, 0.0), "rounded output is outside the supported subluminal"
    publish = H._publish_relativistic_velocity
    check_inputs(
        "step: $message" => () -> publish(fast, 1.0, "step", (1.0,)),
        "step particle 3: $message" => () -> publish(fast, 1.0, "step", (1.0,), 3),
    )
    # Below c, from input that is not finite, and in exact arithmetic the result passes.
    for (c, input) in ((3.0, 1.0), (1.0, NaN), (1 // 1, 1.0))
        @test publish(fast, c, "step", (input,)) === fast
    end
end

# A half step with its certificates. Priming goes back in time and prediction goes forward.
function check_euler(v::NTuple{3,T}, E, B, h::T, factor, mode) where {T}
    hq, forward = h * factor.qm, mode === :prime ? -1 : 1
    ratio = Q(factor.q) / Q(factor.m)
    exact, scale = exact_euler(v, E, B, ratio, forward * Q(h))
    plain, parts = H._euler_kick_parts(v..., E..., B..., hq, Val(mode))
    eligible, coefficient, _ = H._boris_coefficient(factor, h, hq)
    if eligible && all(isfinite, plain)
        largest = map(x -> maximum(abs, x), (v, E, B))
        output, kick, radius = H._euler_accuracy_bounds(hq, largest..., coefficient)
        within(a, b, (size, distance)) =
            maximum(abs, a) <= size && maximum(abs, Q.(a) .- b) <= distance
        @test within(plain, exact, output) && abs(Q(hq) - ratio * Q(h)) <= radius
        @test within(parts[4:6], forward .* (exact .- Q.(v)), kick)
    end
    first_order = H._euler_first_order_accurate(v, E, B, h, factor, hq, Val(mode))
    scalar = H._euler_accuracy_scalar(plain, v, E, B, h, factor, hq)
    scales = H._euler_batch_scales(v, E, B, hq, 1:1, T)
    batch = H._euler_batch_certificate(h, factor, hq, scales...)
    out = H._euler_kick(v, E, B, h, factor, hq, Val(mode))
    return check_update(out, plain, (exact, scale); first_order, scalar, batch)
end

# An electrostatic half step back. Without a magnetic field each component is a step of its own.
function check_electrostatic(v::T, E::T, h::T, factor) where {T}
    z, hq = zero(T), h * factor.qm
    along(x) = (x, z, z)
    exact = exact_euler(along(v), along(E), along(z), Q(factor.q) / Q(factor.m), -Q(h))
    plain, out = along(v - hq * E), along(H._es_prime_component(v, E, h, factor, hq))
    return check_update(out, plain, exact)
end

@testset "A $T Euler half step is the plain one if that is accurate" for T in FLOATS
    rng = Xoshiro(2)
    for mode in (:prime, :predict)
        ordinary = map(1:60) do i
            kick, angle = (0.001, 1, 30)[mod1(i, 3)], (0.001, 0.25)[mod1(i, 2)]
            q, m, v, E, B, h = draw(rng, T, kick, angle)
            return check_euler(v, E, B, h, species(q, m), mode)
        end
        # Ordinary numbers stay in range, so the accuracy alone decides. The certificates admit
        # these steps, or the loops would lose their speed.
        @test all(case -> case.kept == case.good, ordinary)
        @test all(case -> case.scalar && case.batch, ordinary[1:6:end])
        @test T === Float16 || count(case -> case.first_order, ordinary) >= 58
        # Three terms of equal length and sign have the largest error, and some of these results
        # miss the accuracy.
        aligned = map(1:400) do _
            q, m, _, _, _, h = draw(rng, T, 1, 1)
            a, b, size = 1.4rand(rng), 2pi * rand(rng), 0.9 + 0.1rand(rng)
            field = (mode === :prime ? -size : size) / (q / m * h)
            v = T.(size .* (cos(a), sin(a) * cos(b), sin(a) * sin(b)))
            E, B = T.((field, 0, 0)), T.(field .* (0, -sin(b), cos(b)))
            return check_euler(v, E, B, h, species(q, m), mode)
        end
        @test !all(case -> case.good, aligned)
    end
end

@testset "An electrostatic half step back within the range is the plain one" begin
    # Four roundings cannot exceed four units. Two terms of equal length and sign come closest.
    rng = Xoshiro(4)
    for T in FLOATS, _ = 1:100
        q, m, _, _, _, h = draw(rng, T, 1, 1)
        size = 0.9 + 0.1rand(rng)
        @test check_electrostatic(T(size), T(-size / (q / m * h)), h, species(q, m)).kept
    end
end

@testset "An Euler half step survives overflow and underflow of its intermediate results" begin
    for T in (Float32, Float64)
        root, quantum, z = sqrt(floatmax(T)), nextfloat(zero(T)), T.((0, 0, 0))
        plain = species(one(T), one(T))
        for (q, m, v, E, B, h) in extreme_factors(T)
            @test !check_euler(v, E, B, h, species(q, m), :prime).good
            @test !check_euler(v, E, B, h, species(q, m), :predict).good
            @test !check_electrostatic(v[1], maximum(E), h, species(q, m)).good
        end
        # The product v x B overflows, but the kick is a quarter of the largest number.
        @test !check_euler(T.((0, root, 0)), z, T.((0, 0, 4root)), T(1 / 16), plain, :prime).good
        # E cancels the product v x B = 2^s (1 + eps/2) up to half a step of the largest number, so
        # that the exact velocity is the tie that rounds to infinity. The rounded product lacks its
        # last bit, which keeps the plain velocity below the tie. Here v is a number of type T,
        # because 2^53 + 1 is a multiple of 3 and 2^24 + 1 is one of 97.
        top, third = floatmax(T), Q(T === Float32 ? 97 // 128 : 3 // 4)
        product = Q(2)^(exponent(top) - 13) * (1 + Q(eps(T)) / 2)
        v = nearest.(T, (Q(top), 2^13 * product / third, 0))
        E, B = nearest.(T, (Q(eps(top)) / 2 - product, 0, 0)), T.((0, 0, third / 2^13))
        @test !check_euler(v, E, B, one(T), plain, :predict).good
        # Subnormal velocities, no charge and no time step.
        v, E, B = T.((0.5, 0.25, 1)), T.((1, 2, 3)), T.((1, 1, 0.5))
        check_euler(quantum .* T.((3, 5, 7)), z, B, one(T), plain, :predict)
        check_electrostatic(3quantum, 5quantum, T(1 / 2), plain)
        @test check_euler(v, E, B, one(T), species(zero(T), one(T)), :prime).kept
        @test check_euler(v, E, B, zero(T), plain, :prime).kept
        @test check_electrostatic(v[1], E[1], one(T), species(zero(T), one(T))).kept
        # Input that is not finite spreads as in the plain formula.
        @test all(isnan, H._euler_kick(T.((NaN, 1, 1)), z, z, one(T), plain, one(T), Val(:prime)))
        @test isnan(H._es_prime_component(T(Inf), T(Inf), one(T), plain, one(T)))
        # Priming has no use for an infinite velocity. Prediction returns it.
        x, partner, h = overflow_tie(T)
        kick(E, mode) = H._euler_kick((x, z[1:2]...), (E, z[1:2]...), z, h, plain, h, Val(mode))
        @test kick(partner, :predict) === T.((Inf, 0, 0))
        message = "priming: the half-step backed-up velocity exceeds the range of $T"
        check_inputs(
            "leapfrog $message" => () -> kick(-partner, :prime),
            "electrostatic $message" => () -> H._es_prime_component(x, -partner, h, plain, h),
        )
    end
end

@testset "No Euler certificate holds while subnormal numbers are flushed to zero" begin
    for T in (Float32, Float64)
        v, z, h, factor = T.((1, 2, 3)), T.((0, 0, 0)), one(T), species(one(T), one(T))
        function certificates()
            case = check_euler(v, z, z, h, factor, :prime)
            a = (([v...],), ([z...],), h, factor, h, 1, 1:3)
            electrostatic = H._es_prime_batch_certificate(a...)
            return case.first_order, case.scalar, case.batch, electrostatic
        end
        @test all(certificates()) && !any(without_subnormals(certificates))
    end
end

@testset "The scales of a batch cover each component of each particle" begin
    n = 5
    for p = 1:n, c = 1:3
        v, E, B = ntuple(_ -> ntuple(_ -> ones(n), 3), 3)
        boris() = H._boris_batch_scales(v, E, B, 2.0, 1:n)
        euler(factor) = H._euler_batch_scales(v, E, B, factor, 1:n, Float64)
        uniform(smallest) = H._uniform_batch_scales(v, E, 0.25, 1:n, Val(smallest))
        v[c][p], E[c][p], B[c][p] = -8, -6, -4
        @test boris() == (8, 6, 4, 2) && euler(2.0) == (8, 6, 4, 1)
        @test uniform(true) == (8, 1, 6) && uniform(false) == (8, 0.25, 6)
        # The smallest scale is that of a particle at rest, which only has its kick.
        foreach(a -> a[p] = 0, (v..., E...))
        @test boris() == (1, 1, 4, 2) && euler(2.0) == (1, 1, 4, 1) # It has none yet.
        E[c][p] = -1 / 8
        @test boris()[4] == euler(2.0)[4] == 1 / 4 == uniform(true)[2]
    end
end

# Each pair holds arguments inside a limit of the certificate and arguments beyond it.
function check_limits(certificate, limits...)
    for (inside, beyond) in limits
        @test first(certificate(inside...)) && !first(certificate(beyond...))
    end
end

@testset "A batch is admitted up to each limit and not beyond" begin
    for T in (Float32, Float64)
        top, tiny, root, low = floatmax(T), floatmin(T), sqrt(floatmax(T)), sqrt(floatmin(T))
        plain, half, z = species(one(T), one(T)), T(1 / 2), zero(T)
        # The last arguments are max|v|, max|E|, max|B| and the smallest scale of a particle.
        boris(qm, h, scales...) = H._boris_batch_certificate(T(h), T(qm), one(T), T.(scales)...)
        check_limits(
            boris,
            (1, half, 1 / 64, 0, root / 4, 1 / 64) => (1, half, 1 / 64, 0, root / 2, 1 / 64),
            (1, half, top / 16, 0, 0, 1) => (1, half, top / 8, 0, 0, 1),
            (1, half, 0, top / 16, 0, 1) => (1, half, 0, top / 8, 0, 1),
            (1, half, 1, 0, 0, 256tiny) => (1, half, 1, 0, 0, 255tiny),
            (0, 0, 1, 1, 1, 1) => (tiny, 0, 1, 1, 1, 1),
        )
        euler(scales...; factor = plain, h = half) =
            H._euler_batch_certificate(h, factor, h * factor.qm, T.(scales)...)
        check_limits(
            euler,
            (1, 1 / 8, 1 / 8, 1) => (1, 1, 1, 1), # The accuracy ends here.
            (top / 16, 0, 0, 1) => (top / 8, 0, 0, 1),
            (0, top / 8, 0, top / 16) => (0, top / 4, 0, top / 8),
            (1, 0, 0, 384tiny) => (1, 0, 0, 383tiny),
        )
        function electrostatic(v, E; factor = plain, h = half)
            # The second component is not part of the step.
            velocity, field = (T[v, 0], T[top, top]), (T[E, 0], T[top, top])
            return H._es_prime_batch_certificate(velocity, field, h, factor, h * factor.qm, 1, 1:2)
        end
        check_limits(
            electrostatic,
            (top / 16, 0) => (top / 8, 0),
            (0, top / 8) => (0, top / 4),
            (256tiny, 0) => (255tiny, 0),
            (0, 512tiny) => (0, 510tiny),
        )
        # The factor h q/m = 2tiny is a normal number, but the quotient q/m has lost digits. Then
        # the factor itself is subnormal, or vanishes for numbers that are not zero.
        weak, small = species(tiny, T(4)), species(tiny, one(T))
        for (factor, h) in ((weak, T(8)), (small, half), (small, tiny))
            @test !euler(1, 0, 0, 1; factor, h) && !electrostatic(1, 0; factor, h)
        end
        # Positions and the grid fields of a shock, which reach a particle with at most twice
        # their largest value.
        drift(x, dt, v) = H._coordinate_batch_certified(T(x), T(dt), T(v))
        check_limits(drift, (top / 4, -1, top / 4) => (top / 4, -2, top / 4))
    end
end

@testset "A batch needs storage that its own results do not change" begin
    vectors() = ntuple(_ -> fill(1.5, 2), 3)
    v, E, B = vectors(), vectors(), vectors()
    safe(output, velocity = v, field = E) = H._euler_batch_storage_safe(output, velocity, field, B)
    # Results may replace the velocities or go elsewhere, and a field may be a number.
    @test safe(v) && safe(vectors()) && safe(v, v, (0.0, 0.0, 0.0))
    # They may not replace another component or a field, or meet in one element.
    twice = ntuple(_ -> view([1.5], [1, 1]), 3)
    @test !safe((v[2], v[1], v[3])) && !safe((v[1], v[2], E[3])) && !safe((v[1], B[1], v[3]))
    @test !safe(twice, twice)

    population(x, v) =
        ParticleSet{1,Float64}((x,), v, ones(2), UInt64.(1:2), zeros(UInt32, 2), 1, 1)
    moves(ps) = H._coordinate_batch_certified(ps, 1.0, 1.0, 1.0)
    turns(ps) =
        first(H._boris_batch_admission(ps, 0.5, species(1.0, 1.0), 1.0, 1.5, 0.125, 0.03125, 1.5))
    grid(ps, E, B = [1 / 64]) = H._shock_batch_certified(ps, (E,), (B,), 1.0)
    ps = population(zeros(2), v)
    @test moves(ps) && turns(ps) && grid(ps, [1 / 16])
    @test !moves(population(twice[1], v)) && !turns(population(zeros(2), twice))
    overlapping = population(zeros(2), (v[1], v[1], v[3]))
    @test !moves(overlapping) && !turns(overlapping)
    # The fields of a shock may not share the memory of the particles either.
    @test !grid(ps, ps.x[1]) && !grid(ps, [0.0], ps.x[1])
    @test !grid(population(fill(floatmax(), 2), v), [1 / 16])
    # The kick of a particle at rest is not known in advance.
    resting = population(zeros(2), ntuple(_ -> [1.5, 0.0], 3))
    @test grid(resting, [0.0]) && !grid(resting, [1 / 16])
    @test H._shock_batch_certified(ParticleSet{1,BigFloat}(1), (big.([1.0]),), (), big(1.0))
end

# The increment of a full step h, by default at v = 3c/5 with the Lorentz factor 5/4. There the
# force F = E + v x B = (1, -1, 0) does the work v.E = 3, so that the velocity changes by
# h (q/m) (F - v (v.E)/c²) / (5/4) = (16/25, -1, 0) / 10. All speeds are in units of 1/8.
function increment(
    T = Float64;
    v = (3, 0, 0),
    E = (1, 2, 0),
    m = 8,
    h = 1 // 1,
    c = 5,
    relativistic = true,
    options...,
)
    a = (T.(v) ./ 8, T.(E) ./ 8, T.((0, 0, 1)), species(one(T), T(m)), big(h), T(c) / 8)
    return H._em_lorentz_scaled_parts(a..., Val(relativistic); options...)
end
advanced(T, parts...; v = (3, 0, 0), relativistic = true) =
    8 .* H._em_lorentz_pair_output(T.(v) ./ 8, parts..., Val(relativistic))

@testset "A full Lorentz step rounds the exact velocity once" begin
    for T in (Float32, Float64)
        first, second = increment(T), increment(T; v = (4, 0, 0), E = (0, 1, 0))
        @test advanced(T, first, nothing) === T.((3.064, -0.1, 0))
        # The second increment is (0, -3, 0) / 8 at the Lorentz factor 5/3. Heun's method takes
        # the mean of both.
        @test advanced(T, first, second) === T.((3.032, -0.1625, 0))
        field = T.((0, 0, 1))
        initial = (T.((3, 0, 0)) ./ 8, T.((1, 2, 0)) ./ 8, field)
        trial = (T.((4, 0, 0)) ./ 8, T.((0, 1, 0)) ./ 8, field)
        factor = species(one(T), T(8))
        push = H._EMLorentzSpecies(factor, big(1 // 1), T(5) / 8, Val(true))
        @test 8 .* H._em_lorentz_velocity(push, (initial,)) === advanced(T, first, nothing)
        @test 8 .* H._em_lorentz_velocity(push, (initial, trial)) === advanced(T, first, second)
        plain = increment(T; relativistic = false)
        for parts in ((plain, nothing), (plain, plain))
            @test advanced(T, parts...; relativistic = false) === T.((3.125, -0.125, 0))
        end
        # Without a force each component keeps its bits.
        for relativistic in (true, false)
            still, v = increment(T; v = (0, 0, 0), E = (0, 0, 0), relativistic), T.((-0.0, 3, 0))
            @test advanced(T, still, nothing; v, relativistic) === v
            push = H._EMLorentzSpecies(factor, big(1 // 1), T(5) / 8, Val(relativistic))
            z = ntuple(_ -> zero(T), 3)
            rest = (v ./ 8, z, z)
            @test H._em_lorentz_velocity(push, (rest, rest)) === rest[1]
            # The x component is within one ulp of cancellation. The two transverse
            # contributions cancel exactly, including for a subnormal field.
            for force in (prevfloat(T(3)), T(3), nextfloat(T(3)))
                u = T.((3, 0, -0.0)) ./ 8
                e = (-force, nextfloat(zero(T)), zero(T))
                stages = ((u, e, z), (u, (e[1], -e[2], e[3]), z))
                @test H._em_lorentz_velocity(push, stages) ===
                      H._exact_lorentz_velocity(push, stages)
            end
        end
        # Radiation takes h K chi² v / (5/4) with chi² = F² - (v.E/c)² = 41/25 from the velocity,
        # which is h K chi² (5/4)² v of momentum and v times as much energy.
        packet, transfer = increment(T; radiation = T(8))
        @test advanced(T, packet, nothing) === T.((2.572, -0.1, 0))
        @test transfer == (energy = 369 // 128 // 64, momentum = (123 // 128 // 8, 0, 0))
        @test increment(T; radiation = zero(T)).packet == first
    end
end

@testset "A full Lorentz step refuses invalid operands" begin
    operands = "full-time Lorentz operands must be finite with positive c and interval"
    radiation = "full-time radiation coefficient must be finite and nonnegative"
    layout, valid = "full-time Lorentz increment layout differs", increment()
    infinite = big.((1 // 0, 0 // 1, 0 // 1))
    check_inputs(
        operands => () -> increment(; v = (NaN, 0, 0)),
        operands => () -> increment(; c = 0, relativistic = false),
        operands => () -> increment(; h = 0 // 1),
        operands => () -> increment(; h = 1 // 0),
        "full-time Lorentz mass must be positive" => () -> increment(; m = -1),
        "full-time Lorentz input is outside the supported velocity" => () -> increment(; c = 3),
        radiation => () -> increment(; radiation = -1.0),
        radiation => () -> increment(; radiation = Inf),
        "full-time radiation requires relativistic motion" =>
            () -> increment(; relativistic = false, radiation = 1.0),
        layout => () -> advanced(Float64, (; valid..., coefficient = (1, 2, 3)), nothing),
        layout => () -> advanced(Float64, (; valid..., coefficient = infinite), nothing),
        layout => () -> advanced(Float64, valid, (; valid..., gap = big(0 // 1))),
        layout => () -> advanced(Float64, valid, (; valid..., gap = big(3 // 2))),
        layout => () -> advanced(Float64, valid, nothing; relativistic = false),
    )
end
