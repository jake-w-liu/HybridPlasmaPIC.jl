# The Boris push of particles: closed-form orbits, storage and invalid input.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Particles with the given velocities at the position (1, 2, 3).
function population(::Type{T}, velocities...; q = 1, m = 1) where {T}
    ps = ParticleSet{3,T}(length(velocities); q, m)
    for (p, v) in enumerate(velocities), c = 1:3
        ps.x[c][p], ps.v[c][p] = c, v[c]
    end
    return ps
end
components(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
uniform!(ps, E, B, dt) = push_uniform!(ps, E, B, dt)
# The same step from fields that are stored for each particle.
function gathered!(ps::ParticleSet{D,T}, E, B, dt; xmid = map(similar, ps.x)) where {D,T}
    at_particles(field) = map(f -> fill(T(f), nparticles(ps)), field)
    return push_gathered!(ps, at_particles(E), at_particles(B), dt; xmid)
end

const STILL = (0.0, 0.0, 0.0)
# For q/m = 1/2 and dt = 1 these fields turn the velocity clockwise by 2atan(qB dt/2m) =
# 2atan(1/2), with cosine 3/5 and sine 4/5, about the drift E x B/B² = (0, -1/2, 0). Along B
# the velocity grows by qE dt/m = 1/4.
const E1, B1 = (1.0, 0.0, 0.5), (0.0, 0.0, 2.0)
const BEFORE, AFTER = (1 // 2, -1 // 2, 1 // 1), (3 // 10, -9 // 10, 5 // 4)

@testset "The kick is exact in rational arithmetic" begin
    @test boris_kick(BEFORE..., Rational.(E1)..., Rational.(B1)..., 1 // 2, 1 // 1) === AFTER
end

const TYPES = (Float32, Float64, BigFloat)
@testset "A uniform $T field turns the velocity about the drift and accelerates it" for T in TYPES
    ps = population(T, BEFORE, BEFORE; m = 2)
    @test push_uniform!(ps, E1, B1, 1) === ps
    for c = 1:3
        # A kick is accurate to four units in the last place of the speed, here 1.2.
        @test all(v -> abs(Q(v) - AFTER[c]) <= 4eps(T), ps.v[c])
        @test all(x -> abs(Q(x) - c - AFTER[c]) <= 8eps(T), ps.x[c])
    end
    # Without a time step nothing moves.
    before = deepcopy((ps.x, ps.v))
    push_uniform!(ps, E1, B1, 0)
    @test (ps.x, ps.v) == before
end

@testset "Fields stored for each $T particle give the same step and its midpoint" for T in TYPES
    ps, other = population(T, BEFORE, BEFORE; m = 2), population(T, BEFORE, BEFORE; m = 2)
    push_uniform!(other, E1, B1, 1)
    middle = map(similar, ps.x)
    @test gathered!(ps, E1, B1, 1; xmid = middle) === ps
    @test (ps.x, ps.v) == (other.x, other.v)
    for c = 1:3
        @test all(x -> abs(Q(x) - c - AFTER[c] / 2) <= 8eps(T), middle[c])
    end
end

@testset "The interval is resolved before conversion to particle precision" begin
    # Losing the sign and magnitude of ±2^-151 here erases an impulse of ±1/2.
    E = (2.0^75, 0.0, 0.0)
    limit = Float64(2floatmin(Float32))
    for sign in (-1, 1), advance! in (uniform!, gathered!)
        ps = population(Float32, STILL; q = E[1])
        opening = deepcopy(components(ps))
        for h in (2.0^-151, prevfloat(limit), Q(limit) - big(1) // big(2)^256)
            @test_throws "requires dt = 0 or" advance!(ps, E, STILL, sign * h)
            @test isequal(components(ps), opening)
        end
        @test advance!(ps, E, STILL, sign * 0.0) === ps
        @test components(ps) == opening
        for h in (limit, nextfloat(limit))
            first(ps.v) .= 0
            advance!(ps, E, STILL, sign * h)
            @test only(first(ps.v)) == sign * 2.0^25
        end
    end
end

@testset "Many steps follow the exact gyration, drift and parallel acceleration" begin
    # In complex notation the velocity normal to B = e_z, relative to the drift -iE, turns by
    # -2atan(dt/2) in each step. The positions add up to a geometric sum.
    steps = 2000
    for (dt, E) in ((0.05, STILL), (3.0, (0.1, 0.0, 1e-4)))
        ps = population(Float64, (0.8, 0.0, 0.6))
        for _ = 1:steps
            push_uniform!(ps, E, (0.0, 0.0, 1.0), dt)
        end
        rotation(k) = ComplexF64(cis(-2k * atan(big(dt) / 2)))
        drift = -im * E[1]
        start = 0.8 - drift
        velocity = complex(ps.v[1][1], ps.v[2][1])
        moved = complex(ps.x[1][1] - 1, ps.x[2][1] - 2)
        # Each step may be off by four units in the last place of the speed.
        @test velocity ≈ drift + start * rotation(steps) rtol = 0 atol = 4steps * eps()
        @test abs(velocity - drift) ≈ abs(start) rtol = 1e-12
        @test ps.v[3][1] ≈ 0.6 + steps * dt * E[3] rtol = 1e-12
        gyration = start * rotation(1) * (1 - rotation(steps)) / (1 - rotation(1))
        @test moved ≈ steps * dt * drift + dt * gyration rtol = 0 atol = 1e-10
    end
end

@testset "One extreme particle does not disturb its neighbors" begin
    for T in (Float32, Float64), advance! in (uniform!, gathered!)
        top = floatmax(T)
        ps = population(T, BEFORE, (top, top, 0), BEFORE; m = 2)
        advance!(ps, E1, B1, 1)
        # The turn gives (3/5 + 4/5) and (3/5 - 4/5) of the largest number.
        @test ps.v[1][2] == ps.x[1][2] == Inf && ps.v[2][2] ≈ ps.x[2][2] ≈ -top / 5
        for c = 1:3, p in (1, 3)
            @test abs(Q(ps.v[c][p]) - AFTER[c]) <= 4eps(T)
        end
        # A neutral particle crosses twice the range of the type within one step.
        neutral = population(T, (-top, 0, 0); q = 0)
        neutral.x[1] .= top
        advance!(neutral, E1, B1, 2)
        @test only(neutral.x[1]) == only(neutral.v[1]) == -top
    end
end

@testset "Particles that share one velocity are pushed one after the other" begin
    # All particles but the last gain qE dt/m = (16, 1/2, 0) * 2^1007 and so bring the common
    # velocity to (131008, 4094, 0) * 2^1007, which is atan(1/32) away from the x axis. The last
    # one turns it by -2atan(1/32) to the other side of this axis. There the plain formula
    # overflows, although the bounds that follow from the first velocity exclude it.
    N, scale = 8053, ldexp(1.0, 1007)
    v = map(value -> view([value * scale], fill(1, N)), (2176.0, 68.0, 0.0))
    ps = ParticleSet{1,Float64}((zeros(N),), v, ones(N), UInt64.(1:N), zeros(UInt32, N), 1, 1)
    field(value, last) = [fill(value, N - 1); last]
    E = (field(16scale, 0.0), field(scale / 2, 0.0), zeros(N))
    push_gathered!(ps, E, (zeros(N), zeros(N), field(0.0, 1 / 16)), 1)
    @test first.(ps.v) == (131008scale, -4094scale, 0)
    @test ps.x[1] == [2176scale .+ 16scale .* (1:(N-1)); 131008scale]
end

@testset "Each particle of a population takes the step that it takes alone" begin
    # These strong fields give the second rotation vector so large a rounding error that the plain
    # formula misses the accuracy for about every sixth particle. No estimate for the whole
    # population may admit it.
    for (T, field) in ((Float32, 117), (Float64, 141)), E in (STILL, (exp2(-40), 0.0, 0.0))
        rng, B = Xoshiro(1), field .* (0.6, -0.48, 0.64)
        directions = [randn(rng, 3) for _ = 1:100]
        velocities = [Tuple(T.(0.99 .* a ./ hypot(a...))) for a in directions]
        steps(kick) = map(v -> kick(v..., T.(E)..., T.(B)..., one(T), T(2)), velocities)
        alone = steps(boris_kick)
        @test alone != steps(H._boris_kick_native)
        for advance! in (uniform!, gathered!)
            ps = ParticleSet{3,T}(100; q = 1, m = 1)
            foreach((a, c) -> a .= getindex.(velocities, c), ps.v, 1:3)
            advance!(ps, E, B, 2)
            @test collect(zip(ps.v...)) == alone
        end
    end
end

@testset "The push does not depend on the treatment of subnormal numbers" begin
    for T in (Float32, Float64)
        # An ordinary particle, a neutral one with a subnormal velocity, and one whose charge
        # and mass are equal although their flushed quotient is not a number.
        tiny = nextfloat(zero(T))
        particles() = (
            population(T, BEFORE; m = 2),
            population(T, (5tiny, 0, 0); q = 0),
            population(T, STILL; q = tiny, m = tiny),
        )
        function advance(sets)
            foreach(ps -> push_uniform!(ps, (0.5, 0.0, 0.25), B1, 1), sets)
            return map(ps -> only.((ps.v..., ps.x...)), sets)
        end
        ordinary, others = advance(particles()), particles()
        flushed, mode = without_subnormals(() -> (advance(others), H._boris_accuracy_mode()))
        @test flushed === ordinary && !mode && H._boris_accuracy_mode()
        # The last particle turns by a right angle between the halves (1/4, 0, 1/8) of its kick.
        @test ordinary[2] == (5tiny, 0, 0, 1, 2, 3)
        @test ordinary[3] == (1 / 4, -1 / 4, 1 / 4, 5 / 4, 7 / 4, 13 / 4)
    end
end

@testset "The push of ordinary particles needs no memory of its own" begin
    for T in (Float32, Float64)
        # Exact arithmetic would allocate numbers for each particle that it repeats.
        function bytes(N)
            ps, fields = ParticleSet{3,T}(N), ntuple(c -> fill(T(c / 10), N), 6)
            foreach((v, k) -> v .= cos.(k .* (1:N)), ps.v, (1, 2, 3))
            E, B, xmid = fields[1:3], fields[4:6], map(similar, ps.x)
            alike = allocations(push_uniform!, ps, E1, B1, 0.1)
            return alike + allocations(push_gathered!, ps, E, B, 0.1; xmid)
        end
        @test bytes(100) == bytes(1)
    end
end

@testset "Invalid input is refused before any particle moves" begin
    ps = population(Float64, (4, 5, 6), (7, 8, 9))
    before = deepcopy(components(ps))
    shifted, a, b = view(zeros(3), Base.IdentityUnitRange(2:3)), zeros(2), ones(2)
    m, n, fixed = zeros(2), zeros(2), Base.Experimental.Const(zeros(2))
    fields, resolved = (a, b, a, b, a, b), "requires dt = 0 or |dt| >= 2*floatmin"
    taken = (ps.weight, m, n)
    push(f...; dt = 1, xmid = (m, n, zeros(2))) = push_gathered!(ps, f[1:3], f[4:6], dt; xmid)
    # The storage check alone, because the push is compiled again for each type of array.
    check(f...; xmid = nothing) = H._check_gathered_field_storage(ps, f[1:3], f[4:6], xmid)
    middle(xmid...) = check(fields...; xmid)
    beside(f...) = check(f...; xmid = (m, n, zeros(2)))
    for (k, name) in enumerate(("E[1]", "E[2]", "E[3]", "B[1]", "B[2]", "B[3]"))
        with(component; f = push) = f(Base.setindex(fields, component, k)...)
        check_inputs(
            "$(first(name)) component length must match" => () -> with(zeros(3)),
            "$name must use the one-based particle index range" => () -> with(shifted; f = check),
            "$name must not alias particle position or velocity" => () -> with(ps.x[2]),
            "$name must not alias particle position or velocity" => () -> with(ps.v[3]),
            "$name must contain only finite values" => () -> with([0.0, NaN]),
            "xmid[2] must not alias gathered E or B storage" => () -> with(n; f = beside),
        )
    end
    check_inputs(
        "E[2] must be finite" => () -> push_uniform!(ps, (0.0, Inf, 0.0), STILL, 1),
        "B[3] must be finite" => () -> push_uniform!(ps, STILL, (0.0, 0.0, NaN), 1),
        "dt must be finite" => () -> push_uniform!(ps, STILL, STILL, Inf),
        "push_uniform! $resolved" => () -> push_uniform!(ps, STILL, STILL, floatmin()),
        "dt must be finite" => () -> push(fields...; dt = NaN),
        "push_gathered! $resolved" => () -> push(fields...; dt = floatmin()),
        "xmid[1] must not alias particle storage" => () -> push(fields...; xmid = taken),
        "xmid must have one component per spatial dimension" => () -> middle(m, n),
        "xmid components must be vectors" => () -> middle(m, n, zeros(2, 1)),
        "xmid component length must match" => () -> middle(m, n, zeros(3)),
        "xmid[3] must use the one-based particle index range" => () -> middle(m, n, shifted),
        "xmid[3] must support ordinary writes" => () -> middle(m, n, 1.0:2.0),
        "xmid[3] must support ordinary writes" => () -> middle(m, n, fixed),
        "xmid[2] must not alias xmid[1]" => () -> middle(m, m, n),
        "xmid[3] must not alias xmid[2]" => () -> middle(m, n, n),
    )
    @test components(ps) == before

    # MPFR's exponent range depends on the platform. Only the ratio should overflow.
    huge = ldexp(big(1.0), cld(Int(Base.MPFR.get_emax()), 2))
    @test isfinite(huge) && inv(huge) > 0
    @test isinf(huge / inv(huge))
    for (T, q, m, message) in (
        (Float64, Inf, 1, "particle charge q must be finite"),
        (Float64, 1, NaN, "particle mass m must be finite"),
        (Float64, 1, 0, "particle mass m must be finite and positive"),
        (BigFloat, huge, inv(huge), "particle charge-to-mass ratio q/m must be finite"),
    )
        species = population(T, STILL; q, m)
        @test_throws message push_uniform!(species, STILL, STILL, 1)
    end
end

@testset "A device without range repair refuses factors and fields that need it" begin
    for T in (Float32, Float64)
        top, tiny = floatmax(T), floatmin(T)
        along(c, value) = ntuple(i -> i == c ? T(value) : zero(T), 3)
        admit(qm, dt; E = along(1, 0), B = along(1, 0)) =
            H._require_native_uniform_boris(T(qm), T(dt), E, B)
        @test admit(1, 1; E = along(1, 1), B = along(2, 1)) === admit(0, 1) === nothing
        # The half step is subnormal or infinite, a kick overflows, the square of the rotation
        # vector overflows, or it is finite and only its reciprocal is subnormal.
        message = "native device Boris push requires finite normal q/m*dt/2"
        check_inputs(
            message => () -> admit(tiny, 1),
            message => () -> admit(top, 4),
            (message => () -> admit(1, 4; E = along(c, top)) for c = 1:3)...,
            message => () -> admit(1, 2; B = along(3, top)),
            message => () -> admit(1, 2; B = along(3, 0.87 * sqrt(top))),
        )
        ratio(q, m) = H._validated_native_boris_qm(ParticleSet{1,T}(1; q, m))
        @test ratio(3, 2) === T(3 / 2) && ratio(-zero(T), 1) === -zero(T)
        message = "native device Boris push requires finite normal q/m for nonzero charge"
        check_inputs(message => () -> ratio(tiny, 4), message => () -> ratio(top, 1 / 4))
    end
end
