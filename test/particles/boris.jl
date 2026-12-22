# The Boris push of particles: closed-form orbits, storage and invalid input.
using HybridPlasmaPIC, Test, Main.TestSupport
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
@testset "A $T step turns the velocity about the drift and accelerates it along B" for T in TYPES
    ps, other = population(T, BEFORE, BEFORE; m = 2), population(T, BEFORE, BEFORE; m = 2)
    middle = ntuple(_ -> zeros(T, 2), 3)
    @test push_uniform!(ps, E1, B1, 1) === ps
    @test gathered!(other, E1, B1, 1; xmid = middle) === other
    @test other.v == ps.v && other.x == ps.x
    for c = 1:3
        # A kick is accurate to four units in the last place of the speed, here 1.2.
        @test all(v -> abs(Q(v) - AFTER[c]) <= 4eps(T), ps.v[c])
        @test all(x -> abs(Q(x) - c - AFTER[c]) <= 8eps(T), ps.x[c])
        @test all(x -> abs(Q(x) - c - AFTER[c] / 2) <= 8eps(T), middle[c])
    end
    # Without a time step nothing moves.
    before = deepcopy((ps.x, ps.v))
    push_uniform!(ps, E1, B1, 0)
    @test (ps.x, ps.v) == before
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

@testset "Particles that share storage move one after the other" begin
    # Four particles share each element. A kick adds qE dt/m = 1/256, and all sums are exact.
    for uniform in (true, false)
        shared(value) = view([value], fill(1, 4))
        x, v = (shared(1 / 4),), (shared(1 / 2), shared(0.0), shared(0.0))
        ps = ParticleSet{1,Float64}(x, v, ones(4), UInt64.(1:4), zeros(UInt32, 4), 1, 2)
        fields = ((1 / 8, 0.0, 0.0), STILL, 1 / 16)
        uniform ? push_uniform!(ps, fields...) : gathered!(ps, fields...; xmid = nothing)
        speeds = [1 / 2 + k / 256 for k = 1:4]
        # The uniform push completes all kicks before the first drift.
        path = uniform ? 4last(speeds) : sum(speeds)
        @test all(==(last(speeds)), ps.v[1]) && all(iszero, ps.v[2]) && all(iszero, ps.v[3])
        @test all(==(1 / 4 + path / 16), ps.x[1])
    end
end

@testset "The push does not depend on the treatment of subnormal numbers" begin
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        moving = T.((0.3, -0.5, 0.7, 0.2, 0.4, -0.1, 0.9, 0.6, -0.8, 1.3, 0.5))
        coasting = T.((5tiny, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1))
        # A call without inlining, because each inlined copy of the kick would be compiled again.
        kick(a) = Base.invokelatest(boris_kick, a...)
        ordinary = kick(moving)
        # The stored charge and mass are equal, but their flushed quotient is not a number.
        ps = population(T, STILL; q = tiny, m = tiny)
        flushed = try
            set_zero_subnormals(true)
            push_uniform!(ps, (1 / 8, 0.0, 0.0), STILL, 1)
            (kick(moving), kick(coasting), H._boris_accuracy_mode())
        finally
            set_zero_subnormals(false)
        end
        @test flushed === (ordinary, coasting[1:3], false) && H._boris_accuracy_mode()
        @test only.(ps.v) == (1 / 8, 0, 0) && only.(ps.x) == (9 / 8, 2, 3)
    end
end

@testset "Invalid input is refused before any particle moves" begin
    ps = population(Float64, (4, 5, 6), (7, 8, 9))
    before = deepcopy(components(ps))
    shifted, a, b = view(zeros(3), Base.IdentityUnitRange(2:3)), zeros(2), ones(2)
    m, n, fixed = zeros(2), zeros(2), Base.Experimental.Const(zeros(2))
    fields, resolved = (a, b, a, b, a, b), "requires dt = 0 or |dt| >= 2*floatmin"
    push(f...; dt = 1, xmid = (m, n, zeros(2))) = push_gathered!(ps, f[1:3], f[4:6], dt; xmid)
    # The storage check alone, because the push is compiled again for each type of array.
    check(f...; xmid = nothing) = H._check_gathered_field_storage(ps, f[1:3], f[4:6], xmid)
    middle(xmid...) = check(fields...; xmid)
    for (k, name) in enumerate(("E[1]", "E[2]", "E[3]", "B[1]", "B[2]", "B[3]"))
        with(component; f = push) = f(Base.setindex(fields, component, k)...)
        check_inputs(
            "$(first(name)) component length must match" => () -> with(zeros(3)),
            "$name must use the one-based particle index range" => () -> with(shifted; f = check),
            "$name must not alias particle position or velocity" => () -> with(ps.x[2]),
            "$name must not alias particle position or velocity" => () -> with(ps.v[3]),
            "$name must contain only finite values" => () -> with([0.0, NaN]),
        )
    end
    check_inputs(
        "E[2] must be finite" => () -> push_uniform!(ps, (0.0, Inf, 0.0), STILL, 1),
        "B[3] must be finite" => () -> push_uniform!(ps, STILL, (0.0, 0.0, NaN), 1),
        "dt must be finite" => () -> push_uniform!(ps, STILL, STILL, Inf),
        "push_uniform! $resolved" => () -> push_uniform!(ps, STILL, STILL, floatmin()),
        "dt must be finite" => () -> push(fields...; dt = NaN),
        "push_gathered! $resolved" => () -> push(fields...; dt = floatmin()),
        "xmid[1] must not alias particle storage" => () -> push(fields...; xmid = (ps.tag, m, n)),
        "xmid must have one component per spatial dimension" => () -> middle(m, n),
        "xmid components must be vectors" => () -> middle(m, n, zeros(2, 1)),
        "xmid component length must match" => () -> middle(m, n, zeros(3)),
        "xmid[3] must use the one-based particle index range" => () -> middle(m, n, shifted),
        "xmid[3] must support ordinary writes" => () -> middle(m, n, 1.0:2.0),
        "xmid[3] must support ordinary writes" => () -> middle(m, n, fixed),
        "xmid[2] must not alias gathered E or B" => () -> middle(m, a, n),
        "xmid[2] must not alias gathered E or B" => () -> check(m, m, m, b, b, b; xmid = (n, b, a)),
        "xmid[3] must not alias xmid[2]" => () -> middle(m, n, n),
    )
    @test components(ps) == before

    huge = ldexp(big(1.0), 2^61) # The square of this number exceeds the range of BigFloat.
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
