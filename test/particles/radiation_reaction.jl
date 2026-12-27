# The radiation reaction: exact decay of the momentum, synchrotron cooling, and every tier of
# the arithmetic at the limits of the number range and close to the speed of light.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/exact_steps.jl")

function radiate(v::NTuple{3,T}, E, B, dt, K, c) where {T}
    ps = ParticleSet{1,T}(1)
    foreach(fill!, ps.v, v)
    @test apply_radiation_reaction!(ps, E, B, dt; K, c) === ps
    return only.(ps.v)
end

# The Lorentz factor and the invariant chi² = |E + v x B|² - (v.E/c)² of the force.
function invariants(v, E, B, c)
    v, E, B = map(x -> collect(Q, x), (v, E, B))
    force = E + cross(v, B)
    gamma = 1 / sqrt(BigFloat(1 - dot(v, v) / Q(c)^2))
    return gamma, dot(force, force) - dot(v, E)^2 / Q(c)^2
end

"The velocity after the momentum `gamma v` has decayed by `exp(-K dt gamma chi²)`."
function exact_radiation(v, E, B, dt, K, c)
    gamma, invariant = invariants(v, E, B, c)
    p = gamma * exp(-gamma * Q(K) * Q(dt) * invariant) * collect(Q, v)
    return Tuple(p / sqrt(1 + dot(p, p) / Q(c)^2))
end

# One particle in all tiers of the arithmetic. Each multiplies the velocity by a factor.
function check_radiation(v::NTuple{3,T}, E, B, dt::T, K::T, c::T) where {T}
    out, exact = radiate(v, E, B, dt, K, c), exact_radiation(v, E, B, dt, K, c)
    speed = magnitude(Q.(v))
    @test all(((a, x),) -> abs(Q(a) - x) <= 8unit(T, speed), zip(out, exact))
    # The drag slows every component down and turns none around.
    @test all(((a, b),) -> abs(a) <= abs(b) && signbit(a) == signbit(b), zip(out, v))
    factor = magnitude(exact) / speed
    near(x, limit) = abs(x - factor) <= limit
    plan = H._radiation_plan(H._radiation_constants(T, K, dt, c), E, B)
    function admitted(tier, tight)
        value, good = H._radiation_native_factor(typeof(tier.Kdt).(v), tier, Val(tight))
        @test !(tier.usable && good) || near(value, 8eps(T))
        return tier.usable && good
    end
    wide = T === Float64 ? plan.native : plan.wide
    # The two last tiers only round their final formula.
    @test near(H._radiation_scaled_factor(Float64.(v), plan.scaled), 2eps())
    @test near(H._radiation_exact_factor(Float64.(v), plan.scaled), 2eps())
    return admitted(plan.native, false), admitted(wide, false), admitted(wide, true)
end

@testset "The momentum decays exponentially at a frozen rate" begin
    # For c = 2 and v = 6/5 the momentum is 3/2. The force E + v x B = (5/2, 2, 0) and
    # v.E/c = 3/2 give chi² = 8, so the momentum decays by exp(-10K dt). A factor 5/9 leaves
    # 5/6, which belongs to the velocity 10/13.
    for T in (Float16, Float32, Float64, BigFloat)
        E, B, K, c = (2.5, 8.0, 0.0), (0, 0, 5), log(T(9) / 5) / 5, 2
        v = radiate((T(6) / 5, zero(T), zero(T)), E, B, 1 / 2, K, c)
        @test abs(v[1] - T(10) / 13) <= 8eps(T) && all(iszero, v[2:3])
    end
end

@testset "The drag converges to the synchrotron cooling of a gyrating particle" begin
    # Without E the inverse Lorentz factor y grows as dy/dt = K c² B² (1 - y²)², so that
    # y/(2(1 - y²)) + atanh(y)/2 grows at the constant rate K c² B².
    K, B, c, v0, duration = 0.08, 0.7, 2.0, 1.6, 2.0
    primitive(y) = y / (1 - y^2) / 2 + atanh(y) / 2
    clock(v) = primitive(sqrt(1 - (v / c)^2)) / (K * c^2 * B^2)
    errors = map((16, 32)) do steps
        v = (v0, 0.0, 0.0)
        for _ = 1:steps
            v = radiate(v, (0, 0, 0), (0.0, 0.0, B), duration / steps, K, c)
        end
        return clock(v[1]) - clock(v0) - duration
    end
    # The rate is frozen during a step, which makes the method first order in dt.
    @test 1.9 < errors[1] / errors[2] < 2.1 && abs(errors[2]) < 0.05
end

# The squares of these components add up to 1 - 2^-40 and to 1 - 2^-100.
near_light(::Type{Float32}) = Float32.((0x1.4c0ab2p-1, 0x1.85bbcap-1, 0x1.070306p-12))
near_light(::Type{Float64}) = (0x1.3d02c0ac5fea5p-1, 0x1.920e11341ab6dp-1, 0x1.a3129120b830ep-27)
near_light(::Type{Float16}) = (prevfloat(one(Float16)), zero(Float16), zero(Float16))

# Velocities, fields and speeds of light. The squares of 2^±80 and 2^±600 leave the range of
# Float32 and Float64.
function geometries(::Type{T}) where {T}
    limit = T === Float16 ? 6 : T === Float32 ? 80 : 600
    s, L, z, half = T(2)^-limit, T(2)^limit, T.((0, 0, 0)), T.((1 / 2, 0, 0))
    v, inexact, fast = T.((0.3, 0.3, 0)), T(0.7), near_light(T)
    return (
        # A slow particle, and one with v²/c² = 0.78, for which 1 - v²/c² needs more digits.
        (T.((0.3, 0.2, -0.1)), T.((0.1, -0.2, 0.4)), T.((0.5, 1.1, -0.7)), one(T)),
        (T.((0.2, 0.5, 0.7)), T.((0.5, 0.3, -0.4)), T.((0.9, -0.7, 0.5)), one(T)),
        (L .* half, z, T.((0, 1, 0)), L),
        (s .* half, z, T.((0, 1, 0)), s),
        (half, L .* T.((1, 0, 1)), z, one(T)),
        (half, s .* T.((1, 0, 1)), z, one(T)),
        # The large transverse force vanishes, exactly or up to the rounding of E.
        (half, (s, L / 2, zero(T)), (zero(T), zero(T), L), one(T)),
        (v, (-v[1] * inexact, v[1] * inexact, zero(T)), (zero(T), zero(T), inexact), one(T)),
        # Synchrotron radiation, and a field along the motion.
        (fast, z, T.((0, 0, 1)), one(T)),
        (fast, fast .+ T.((0, 0, 1 / 64)), z, one(T)),
    )
end

const FLOATS = (Float16, Float32, Float64)
@testset "Every tier gives the exact factor for a $T particle at any optical depth" for T in FLOATS
    for (case, (v, E, B, c)) in enumerate(geometries(T))
        gamma, invariant = invariants(v, E, B, c)
        # The factor changes most at depths of about log(gamma). The axes take turns, except next
        # to the speed of light, where the rounded square of v depends on the order of its terms.
        depths = (0x1p-70, 0x1p-20, 0.5, 1.0, 2.0, 20.0, 30.0, 400.0, 5000.0)
        for (turns, depth) in enumerate(depths)
            K = T(sqrt(depth * max(log(gamma), 1) / (gamma * invariant)))
            (isfinite(K) && K > 0) || continue
            turned = map(x -> v === near_light(T) ? x : circshift(x, turns), (v, E, B))
            tiers = check_radiation(turned..., K, K, c)
            # An ordinary particle needs only the fastest tier.
            @test case > 2 || all(tiers)
        end
    end
    # Fields close to -v x B make the invariant uncertain.
    rng = Xoshiro(1)
    for _ = 1:40
        v, B = Tuple(T.(rand(rng, 3) .- 0.5)), Tuple(T.(randn(rng, 3)))
        rest = exp2(-(precision(T) - 1) * rand(rng))
        E = Tuple(T.(-cross(collect(v), collect(B)) .+ rest .* randn(rng, 3)))
        K = T(min(rand(rng) / rest^2, floatmax(T) / 4))
        check_radiation(v, E, B, one(T), K, one(T))
    end
end

@testset "A force that vanishes or underflows leaves the velocity alone" begin
    z, B, v = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.0, 0.0)
    for (velocity, E, magnetic) in (
        (v, z, z),
        (z, B, B),
        (v, (0.0, 0.5, 0.0), B),
        # The square of the force, or its product with K dt, underflows.
        (v, (0x1p-600, 0.5, 0.0), B),
        (v, (0x1p-536, 0.5, 0.0), B),
    )
        @test radiate(velocity, E, magnetic, 1.0, 1.0, 1.0) === velocity
        scaled = H._radiation_scaled_constants(1.0, 1.0, 1.0)
        plan = H._radiation_scaled(E, magnetic, scaled)
        @test H._radiation_scaled_factor(velocity, plan) === 1.0
        velocity === z || @test H._radiation_exact_factor(velocity, plan) === 1.0
    end
    # A motion along B feels no force and keeps all digits.
    for k = 2:9
        along = (1 / big(k), big(1.0) / 7, big(0.0))
        @test radiate(along, (0, 0, 0), along, 1, 1, 1) == along
    end
    # No coefficient or no time means no drag, even for a velocity that is not a number.
    @test isnan(first(radiate((NaN, 0.0, 0.0), z, B, 1.0, 0.0, 1.0)))
    @test isnan(first(radiate((NaN, 0.0, 0.0), z, B, 0.0, 1.0, 1.0)))
end

@testset "The integer series encloses the exponential" begin
    for bits = 3:12, k = 1:8
        lower, upper = H._radiation_decay_interval(k, 16, bits)
        @test lower <= 2^bits * exp(-big(k) / 16) <= upper
    end
end

@testset "The BigFloat decay is the rounded exponential in every rounding mode" begin
    decay = H._radiation_decay
    modes = (RoundNearest, RoundDown, RoundUp, RoundToZero, RoundFromZero)
    for bits in (24, 113), mode in modes
        setprecision(BigFloat, bits) do
            tiny = ldexp(big(1.0), -bits)
            # A result next to 1, results that need more digits to be rounded, ordinary ones,
            # and results below the smallest number.
            exponents = (tiny / 16, 3tiny / 2, 1 / 2 + tiny, 1 / 2, 17, 13big(2.0)^58, big(2.0)^80)
            setrounding(BigFloat, mode) do
                @test all(x -> decay(-BigFloat(x)) == exp(-BigFloat(x)), exponents)
            end
        end
    end
    @test decay(-big(0.0)) == 1 && decay(big(-Inf)) == 0 && isnan(decay(big(NaN)))
    @test_throws "radiation decay exponent must be nonpositive" decay(big(1.0))
    @test decay(-log(4.0)) ≈ 1 / 4 rtol = 2eps()
end

@testset "Invalid input is refused before any particle slows down" begin
    z, up = (0, 0, 0), (0, 0, 1)
    ps = ParticleSet{1,Float64}(2)
    ps.v[1] .= (0.5, 0.25)
    radiation(E = z, B = up, dt = 1; K = 1, c = 1) = apply_radiation_reaction!(ps, E, B, dt; K, c)
    name, before = "apply_radiation_reaction!", deepcopy(ps.v)
    check_inputs(
        "radiation-reaction coefficient K must be ≥ 0" => () -> radiation(; K = -1),
        "radiation-reaction coefficient K must be finite" => () -> radiation(; K = Inf),
        "dt must be ≥ 0" => () -> radiation(z, up, -1),
        "$name requires finite dt" => () -> radiation(z, up, Inf),
        "nonzero dt must survive" => () -> radiation(z, up, big"1e-400"),
        "c must be finite and positive" => () -> radiation(; c = 0),
        "E[2] must be finite" => () -> radiation((0.0, NaN, 0.0); K = 0),
        "B[3] must be finite" => () -> radiation(z, (0.0, 0.0, Inf), 0),
        "$name: particle 1 is outside the supported subluminal range" => () -> radiation(; c = 0.5),
    )
    @test ps.v == before
    ps.v[1][2] = NaN
    check_inputs("$name: particle 2 velocity must be finite" => radiation)
    @test ps.v[1][1] == 0.5
end

@testset "A particle that is rounded across the speed of light stops the whole update" begin
    # The force on the second particle is so weak that it does not slow down in 24 digits,
    # whereas the first one does.
    setprecision(BigFloat, 24) do
        fast, z = big.((0x1.665b9ap-1, 0x1.6daeb4p-1, 0.0)), (0, 0, 0)
        ps = ParticleSet{1,BigFloat}(2)
        foreach((v, a, b) -> v .= (a, b), ps.v, (0.5, 0.0, 0.0), fast)
        before, B = deepcopy(ps.v), (fast[1], fast[2], big(0x1p-14))
        radiation() = apply_radiation_reaction!(ps, z, B, 0x1p-10; K = 1)
        name = "apply_radiation_reaction! particle 2"
        check_inputs("$name: rounded output is outside the supported subluminal" => radiation)
        @test ps.v == before
        foreach(v -> v[2] = 0, ps.v)
        radiation()
        @test ps.v[1][1] < 0.5
    end
end

@testset "The drag of hardware numbers allocates nothing" begin
    # An ordinary particle, and one that needs double-double arithmetic. The drag is too weak
    # to change them, so that both calls do the same.
    ps = ParticleSet{1,Float64}(2)
    foreach((v, a, b) -> v .= (a, b), ps.v, (0.5, 0.0, 0.0), near_light(Float64))
    E, B = (0.1, 0.2, 0.3), (0.0, 0.0, 1.0)
    @test allocations(apply_radiation_reaction!, ps, E, B, 1.0; K = 0x1p-105) == 0
end
