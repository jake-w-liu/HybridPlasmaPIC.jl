# The relativistic Boris kick and the relativistic half step back in time against exact steps,
# and the enclosures and certificates that decide about their plain formulas.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/exact_steps.jl")

lorentz(p, c) = sqrt(1 + dot(p, p) / BigFloat(Q(c)^2))
# The velocity that belongs to the momentum p per mass, and the scale of its error: the largest
# length among p and the terms that were added to it, divided by the same Lorentz factor.
function velocity(p, c, terms...)
    gamma = lorentz(p, c)
    return Tuple(p / gamma), maximum(magnitude, (p, terms...)) / gamma
end

"The relativistic Boris step in 512 bits. It is the Boris step of the momentum."
function exact_relativistic_kick(v, E, B, factor, dt, c)
    v, E, B = map(x -> collect(Q, x), (v, E, B))
    h = Q(factor.q) / Q(factor.m) * Q(dt) / 2
    return setprecision(BigFloat, 512) do
        start, k = v / sqrt(BigFloat(1 - dot(v, v) / Q(c)^2)), h * E
        middle = start + k
        return velocity(turn(middle, h * B / lorentz(middle, c)) + k, c, start, k)
    end
end

"The momentum minus `h (q/m) (E + v x B)` in 512 bits, as a velocity."
function exact_relativistic_priming(v, E, B, factor, h, c)
    v, E, B = map(x -> collect(Q, x), (v, E, B))
    return setprecision(BigFloat, 512) do
        start = v / sqrt(BigFloat(1 - dot(v, v) / Q(c)^2))
        k = Q(factor.q) / Q(factor.m) * Q(h) * (E + cross(v, B))
        return velocity(start - k, c, start, k)
    end
end

# A kick with its certificates, and whether the double-double arithmetic resolves it.
function check_kick(v::NTuple{3,T}, E, B, factor, dt::T, c::T) where {T}
    a, h = (v..., E..., B...), factor.qm * dt / 2
    plain, _, _, _, _, gamma = H._boris_rel_parts(a..., factor.qm, dt, c, Val(true), Val(true))
    first_order = H._boris_rel_first_order_accurate(gamma, v, E, B, factor, dt, c)
    residual = H._boris_rel_accuracy_native(plain, gamma, v, E, B, factor, dt, c)
    scales = H._boris_batch_scales(v, E, B, h, 1:1)
    batch = H._boris_rel_batch_admission(h, factor, dt, c, scales...)
    exact = exact_relativistic_kick(v, E, B, factor, dt, c)
    replayed, resolved = H._boris_rel_dd_attempt(plain, v, E, B, factor, dt, c)
    @test !resolved || accurate(replayed, exact...)
    out = H._boris_rel(a..., factor, dt, c)
    return (; check_update(out, plain, exact; first_order, residual, batch)..., resolved)
end

# A half step back in time with its certificate, for a population of one particle. The plain
# formula serves as long as both squared speeds are at most c²/2. A faster particle gets the
# exact velocity, rounded once, because the next step magnifies the error of its Lorentz factor.
function check_priming(v::NTuple{3,T}, E, B, factor, h::T, c::T) where {T}
    boxes(x) = map(a -> [a], x)
    function prime(guard)
        a = (boxes(v), boxes(E), boxes(B), factor, h, 1, c)
        return only.(H._prime_leapfrog_loop!(a..., Val(true), Val(guard)))
    end
    out, (exact, scale) = prime(true), exact_relativistic_priming(v, E, B, factor, h, c)
    slow = all(w -> 2dot(w, w) <= Q(c)^2, (Q.(v), exact))
    rounded = out == nearest.(T, exact)
    @test rounded || (slow && accurate(out, exact, scale))
    scales = H._euler_batch_scales(v, E, B, (h, factor.qm), 1:1, T)
    batch = H._rel_prime_batch_certificate(h, factor, c, scales...)
    @test !batch || (slow && prime(false) === out)
    # The double-double arithmetic rounds the exact result for the stored quotient.
    stored = species(factor.qm, one(T))
    once, resolved = H._rel_prime_dd_attempt(out, v, E, B, factor.qm, h, c)
    @test !resolved || once == nearest.(T, first(exact_relativistic_priming(v, E, B, stored, h, c)))
    return (; rounded, slow, batch, resolved)
end

const FLOATS = (Float32, Float64)
@testset "A relativistic $T kick turns and accelerates the momentum" for T in FLOATS
    z = (0, 0, 0)
    kick(v, E, B) = H._boris_rel(T.((v..., E..., B...))..., species(one(T), T(2)), one(T), T(5))
    near(v, expected) = maximum(abs, v .- expected) <= 4eps(T(3))
    # From rest q E dt/m = 15/4 is the momentum. At c = 5 its Lorentz factor is 5/4.
    @test near(kick(z, (15 / 2, 0, 0), z), (3, 0, 0))
    # The same factor reduces the rotation vector q B dt/2m = 5/8 to 1/2, which turns the
    # velocity by 2atan(1/2) with the cosine 3/5 and the sine 4/5.
    @test near(kick((3, 0, 0), z, (0, 0, 5 / 2)), (9 / 5, -12 / 5, 0))
end

# Velocities at a given speed in random directions with fields of the given strength.
function draw_fast(rng, ::Type{T}, speed, kick, angle, c) where {T}
    q, m, _, E, B, dt = draw(rng, T, kick, angle)
    direction = randn(rng, 3)
    v = Tuple(T.(speed * c * direction / magnitude(direction)))
    return v, E, B, q, m, dt
end
const SPEEDS, STRENGTHS = (0.05, 0.5, 0.99, 0.9999), ((0.01, 0.01), (1, 0.3), (30, 20))

@testset "A $T relativistic kick is accurate at every speed" for T in FLOATS
    rng, c = Xoshiro(1), T(3)
    for speed in SPEEDS, (kick, angle) in STRENGTHS
        cases = map(1:15) do _
            v, E, B, q, m, dt = draw_fast(rng, T, speed, kick, angle, c)
            return check_kick(v, E, B, species(q, m), dt, c)
        end
        @test all(case -> case.resolved, cases)
        # The certificates admit ordinary steps, or the push would lose its speed.
        good = count(case -> case.good, cases)
        @test angle > 1 || count(case -> case.first_order, cases) >= 0.9good
        @test kick > 0.01 || speed > 0.7 || count(case -> case.residual, cases) > 7
    end
    # The certificate for a whole population admits a free flight, and particles at rest whose
    # kick is half the smallest number.
    z, unit = T.((0, 0, 0)), species(one(T), one(T))
    @test check_kick(T.((0.5, 0.25, 0)), z, z, unit, one(T), c).batch
    @test check_kick(z, T.((eps(T) / 4, 0, 0)), z, unit, 2floatmin(T), c).batch
end

@testset "A $T relativistic half step back is accurate at every speed" for T in FLOATS
    rng, c = Xoshiro(2), T(3)
    for speed in (0, SPEEDS...), (kick, angle) in STRENGTHS
        cases = map(1:15) do i
            v, E, B, q, m, h = draw_fast(rng, T, speed, kick, angle, c)
            # The quotient q/m is exact for every other particle.
            return check_priming(v, E, B, species(q, isodd(i) ? m : one(T)), h, c)
        end
        @test all(case -> case.resolved, cases)
        # Weak forces keep slow particles slow. The certificate only admits particles at rest.
        @test kick > 0.01 || all(case -> case.slow == (speed < 0.7), cases)
        @test kick > 0.01 || all(case -> case.batch == iszero(speed), cases)
    end
end

@testset "Relativistic steps survive overflow and underflow of their intermediate results" begin
    # In units 2^s the squares of velocities leave the range of the type, or the numbers
    # themselves leave the window [2^-100, 2^100] of the double-double arithmetic.
    for (T, powers) in ((Float32, (-110, -70, 70, 110)), (Float64, (-600, 600)))
        rng = Xoshiro(3)
        for power in powers, speed in (0.5, 0.99)
            unit, c = ldexp(one(T), power), T(3)
            v, E, B, q, m, dt = draw_fast(rng, T, speed, 1, 1, c)
            a = (unit .* v, unit .* E, B, species(q, m), dt, unit * c)
            @test !check_kick(a...).kept && check_priming(a...).rounded
        end
        for (q, m, v, E, B, dt) in extreme_factors(T)
            a = (v, E, B, species(q, m), dt, ldexp(one(T), 70))
            @test !check_kick(a...).kept && check_priming(a...).rounded
        end
        # No charge, no time step, and components that vanish exactly.
        v, z = T.((2.9, 0, 0)), T.((0, 0, 0))
        for (q, dt) in ((0, 1), (1, 0))
            a = (v, T.((1, 2, 3)), T.((1, 1, 1)), species(T(q), one(T)), T(dt), T(3))
            @test check_kick(a...).good && check_priming(a...).rounded
        end
        back = H._rel_prime_repair(v, v, T.((1, 0, 0)), z, species(one(T), one(T)), one(T), T(3))
        @test back[2:3] === (zero(T), zero(T))
    end
    # For these numbers the plain kick stays in range and still misses the accuracy.
    words(x...) = Float32.(reinterpret.(Float16, x))
    q, m = words(0x3af5, 0x38c1)
    v, E = words(0xbefd, 0x3fa6, 0x3ab6) ./ 4, words(0xb8e1, 0x3e23, 0x3ebb) ./ 4
    @test !check_kick(v, E, words(0xbaf9, 0x3ec5, 0xbff8), species(q, m), 2.0f0, 128.0f0).good
end

@testset "No certificate holds while subnormal numbers are flushed to zero" begin
    for T in FLOATS
        a, still = (species(one(T), one(T)), one(T), T(3)), T.((0, 0, 0))
        function certificates()
            kick = check_kick(T.((0.5, 0.25, 0)), still, still, a...)
            back = check_priming(still, still, still, a...)
            return (kick.first_order, kick.residual, kick.batch, kick.resolved, back.batch)
        end
        flushed = try
            set_zero_subnormals(true)
            certificates()
        finally
            set_zero_subnormals(false)
        end
        @test all(certificates()) && !any(flushed)
    end
end

@testset "Relativistic steps refuse velocities at the speed of light" begin
    z, unit = (0.0, 0.0, 0.0), species(1.0, 1.0)
    kick(v, E = 0.0) = H._boris_rel(v, 0.0, 0.0, E, z[2:3]..., z..., unit, 1.0, 1.0)
    input = "_boris_rel: input velocity must be finite and satisfy the supported subluminal range"
    check_inputs(
        input => () -> kick(1.0),
        input => () -> kick(NaN),
        "_boris_rel: rounded output is outside the supported" => () -> kick(0.0, 1e30),
        "leapfrog priming: input velocity must satisfy |v| < c" =>
            () -> H._rel_prime_repair(z, (1.0, 0.0, 0.0), z, z, unit, 1.0, 1.0),
    )
    # Input that is not finite spreads as in the plain formula.
    @test all(isnan, kick(0.5, NaN))
    @test H._rel_prime_repair(z, z, (Inf, 0.0, 0.0), z, unit, 1.0, 1.0) === z
end

# Enclosed numbers have one word, or two words of which the second is a rounding error.
const DOUBLE = H._DoubleFloat64
enclosed(::Type{T}, x, radius) where {T<:AbstractFloat} = H._RelBorisBound(T(x), radius)
enclosed(::Type{DOUBLE}, x, radius) = H._RelBorisBound((x, eps(x) / 3), radius)
center(x) = sum(Q, x.center)

# The radius holds the exact results for both ends of each operand, and hardly more.
function check_enclosure(operation, operands...; slack = 1.01)
    z = operation(operands...)
    ends = map(x -> BigFloat.(center(x) .+ (-1, 1) .* Q(x.radius)), operands)
    largest = maximum(a -> abs(operation(a...) - center(z)), Iterators.product(ends...))
    @test largest <= z.radius <= slack * largest + 1e-300
end

@testset "Every operation on enclosed numbers is sound and sharp" begin
    for T in (Float32, Float64, DOUBLE)
        rng = Xoshiro(4)
        # Radii far above the rounding errors, or none.
        wide = T === DOUBLE ? 1e-20 : 1e-3
        for (r, s) in ((0, 0), (wide, 0), (0, wide), (wide, wide)), _ = 1:20
            x, y = randn(rng, 2) .* exp2.(4 .* randn(rng, 2))
            a, b = enclosed(T, x, r * abs(x)), enclosed(T, y, s * abs(y))
            # The error of two rounded words is only bounded by the sum of several parts.
            slack = T === DOUBLE && r == s == 0 ? 10 : 1.01
            foreach(operation -> check_enclosure(operation, a, b; slack), (+, -, *, /))
            # The bound of a root divides by one root in place of the sum of two.
            check_enclosure(sqrt, enclosed(T, abs(x), r * abs(x)); slack = 2slack)
        end
        for _ = 1:20
            x = 1 + rand(rng)
            check_enclosure(u -> (5 - 2 / (1 + u * u)) * 3 / 7, enclosed(T, x, wide * x))
        end
        exact, hole = enclosed(T, 0.0, 0.0), enclosed(T, 1.0, 1.0)
        # A quotient or a root of numbers that may vanish has no bound. An exact zero has.
        @test !H._rel_boris_valid(hole / hole) && !H._rel_boris_valid(sqrt(exact + hole - hole))
        for z in (exact / enclosed(T, 1.0, 0.5), exact * enclosed(T, 1.0, Inf), sqrt(exact))
            @test center(z) == z.radius == 0
        end
        # Distances and lengths include the radius.
        x, near = enclosed(T, -1.0, 0.25), T === DOUBLE ? Float64 : T
        @test H._rel_boris_distance(x, near(-1.5)) ≈ 0.75 && H._rel_boris_lower(x) ≈ 0.75
        @test H._rel_boris_distance(x, near(Inf)) == Inf && H._rel_boris_upper(x) ≈ 1.25
        @test H._rel_boris_distance(x, near(-1)) ≈ 0.25 && H._rel_boris_lower(hole) == 0
    end
    # Products near the smallest number lose their rounding error.
    for T in (Float64, DOUBLE), k = 1:20
        small, large = map(n -> enclosed(T, ldexp(1 + k / 21, n), 0.0), (-530, 530))
        check_enclosure(*, small, small)
        check_enclosure(/, small, large)
        check_enclosure(sqrt, small * small; slack = 20)
    end
end

@testset "A number is rounded only if its whole enclosure rounds to the same value" begin
    for T in FLOATS
        half = Float64(eps(T)) / 2
        near(offset, radius) = H._rel_prime_round_cell(T, (1.0, offset), radius)
        for (sign, width) in ((1, half), (-1, half / 2)) # Below 1 the numbers are twice as dense.
            offset = sign * width * 31 / 32
            @test near(offset, 0.0) === (one(T), true)
            @test near(offset, width / 64) === (one(T), true)
            @test near(offset, width / 32) === (one(T), false)
        end
        top = floatmax(T)
        @test H._rel_prime_round_cell(T, (Float64(top), 0.0), 0.0) === (top, false)
    end
    @test H._rel_prime_round_cell(Float32, (1e300, 0.0), 0.0) === (Inf32, false)
end
