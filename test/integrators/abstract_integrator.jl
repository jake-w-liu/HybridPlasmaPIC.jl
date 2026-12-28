# The recommended time step and the clocks of all integrators.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Corners of a polygon in the plane of damping and frequency, each times the time step.
const DECIMALS = ((0, 2800), (1000, 2500), (1850, 1850), (2500, 1000), (2785, 0))
const CORNERS = map(corner -> corner .// 1000, DECIMALS)

@testset "No mode in the polygon grows in the classical Runge-Kutta method" begin
    # The largest amplification of a polynomial lies on the boundary of a region. The region
    # consists of the polygon and its mirror image, so the damping axis is not a boundary.
    function amplification(a, b)
        z = complex(-big(a), big(b))
        return abs2(1 + z + z^2 // 2 + z^3 // 6 + z^4 // 24)
    end
    for (from, to) in zip(((0 // 1, 0 // 1), CORNERS...), CORNERS)
        edge = [from .+ (to .- from) .* (i // 64) for i = 0:64]
        @test maximum(point -> amplification(point...), edge) <= 1
    end
end

# The largest step in closed form, from the mode with the largest wavenumber.
function largest(dx; NB = 1, integrator = :rk4, safety = 0.8, d_i = 1, Ω_ci = 1, η = 0, ηH = 0)
    k2 = sum(d -> (big(pi) / big(d))^2, dx)
    x = k2 * big(d_i)^2
    wave, damping = big(Ω_ci) * (x + sqrt(x^2 + 4x)) / 2, big(η) * k2 + big(ηH) * k2^2
    magnetic = if integrator === :cn
        big(Inf)
    elseif iszero(damping)
        big(integrator === :rk4 ? 2.8 : 2.0) / wave
    elseif integrator === :rk4
        minimum(zip(CORNERS, CORNERS[2:end])) do ((a, b), (c, d))
            (b * c - a * d) / ((b - d) * damping + (c - a) * wave)
        end
    else
        min(big(0.3) / wave, big(0.25) / damping)
    end
    return big(safety) * min(big(0.3) / big(Ω_ci), big(NB) * magnetic)
end

const STEPS = (
    ((8.0,), (;)), # Here the gyration limits the step.
    ((0.5,), (;)),
    ((0.5, 0.25), (; NB = 3, safety = 1, d_i = 2)),
    ((2.0, 0.5, 1.0), (; Ω_ci = 2, integrator = :leapfrog)),
    ((0.5,), (; integrator = :cn, η = 100)),
    ((0.5f0, 0.25f0), (; integrator = :camcl)),
    ((0.5,), (; integrator = :camcl, η = 0.01)), # The wave limits the step.
    ((4.0,), (; integrator = :camcl, η = 1e-3)), # The wavenumber is less than one.
    ((0.5,), (; integrator = :leapfrog, d_i = 0.1, η = 1, ηH = 0.5)), # The damping limits it.
    # The four edges of the polygon.
    ((0.5,), (; η = 0.1, NB = 2)),
    ((0.5,), (; ηH = 0.018)),
    ((0.5,), (; η = 0.5, ηH = 0.03)),
    ((0.5, 0.25), (; d_i = 0.1, η = 1)),
    # Powers of the wavenumber, or the number of substeps times the step, leave the range.
    ((1e-100,), (; d_i = 1e-100, ηH = 1e-300, Ω_ci = 1e101)),
    ((0.5,), (; NB = typemax(Int), Ω_ci = 1e-300)),
    # The ratio of damping and frequency leaves the range.
    ((0.5,), (; η = 1e-300, Ω_ci = 1e15)),
)
grid(dx) = FourierGrid(map(_ -> 4, dx), 4 .* dx)

@testset "The largest safe step of cells $dx, $options" for (dx, options) in STEPS
    dt = recommended_dt(grid(dx); options...)
    @test dt isa Float64
    @test dt ≈ largest(dx; options...) rtol = 1e-12
    # One extended number is enough for a step that is certainly not too long.
    number(x) = x isa Symbol ? x : big(x)
    extended = map(number, (; safety = 0.8, options...))
    damped = haskey(options, :η) || haskey(options, :ηH)
    for bits in (40, 300), mode in (RoundNearest, RoundUp)
        # The corners of the polygon are decimal numbers, which the source keeps in Float64.
        bits == 300 && damped && !haskey(options, :integrator) && continue
        certain = setprecision(BigFloat, bits) do
            setrounding(BigFloat, mode) do
                found = recommended_dt(grid(dx); extended...)
                @test precision(found) == precision(BigFloat) == bits
                @test rounding(BigFloat) == mode
                return found
            end
        end
        lost = setprecision(() -> 1 - certain / largest(dx; options...), BigFloat, 2048)
        @test 0 <= Float64(ldexp(lost, bits - 1)) <= 1.01
    end
end

@testset "A huge number of substeps needs extended numbers" begin
    dt = recommended_dt(grid((0.5,)); NB = big(10)^400)
    @test dt isa BigFloat
    @test dt ≈ 0.8 * 0.3 rtol = 1e-15
    fraction(safety) = recommended_dt(grid((0.5,)); η = 1 // 2, safety)
    plain, extended = fraction(0.8), fraction(big(0.8))
    @test extended ≈ plain rtol = 1e-12
end

@testset "A step that the range of extended numbers cannot certify is refused" begin
    g, η, small = grid((pi,)), big(2.0), ldexp(big(1.0), -100)
    limits = Base.MPFR.get_emin(), Base.MPFR.get_emax()
    dt = recommended_dt(g; η)
    message = "in the current BigFloat exponent range"
    try
        Base.MPFR.set_emin!(-3)
        Base.MPFR.set_emax!(128)
        @test 0 < recommended_dt(g; η) <= dt
        check_inputs(
            message => () -> recommended_dt(g; η = small),
            message => () -> recommended_dt(grid((1e-100,)); η),
        )
        Base.MPFR.set_emin!(2)
        @test_throws message recommended_dt(g; η)
    finally
        Base.MPFR.set_emin!(limits[1])
        Base.MPFR.set_emax!(limits[2])
    end
end

@testset "Refused options" begin
    refused(message; options...) = message => () -> recommended_dt(grid((0.5,)); options...)
    check_inputs(
        refused("NB must be ≥ 1"; NB = 0),
        refused("safety must be in (0, 1]"; safety = 0),
        refused("safety must be in (0, 1]"; safety = 1.5),
        refused("d_i must be finite and > 0"; d_i = 0),
        refused("Ω_ci must be finite and > 0"; Ω_ci = Inf),
        refused("η must be finite and ≥ 0"; η = -1),
        refused("ηH must be finite and ≥ 0"; ηH = NaN),
        refused("integrator must be :rk4"; integrator = :euler),
    )
end

@testset "A step must advance the clock" begin
    clock = H._validated_step_clock
    @test clock(1.0, 3, 0.25) == (1.25, 4)
    @test clock(0.0, 0, 0.1, 3) == (0.1 + 0.1 + 0.1, 1) != (0.3, 1)
    @test clock(1.0, 0, 0.0) == (1.0, 1)
    check_inputs(
        "must use the clock's precision" => () -> clock(1.0, 0, 0.5f0),
        "time must be finite and nonnegative" => () -> clock(NaN, 0, 0.5),
        "time must be finite and nonnegative" => () -> clock(-1.0, 0, 0.5),
        "step count cannot advance" => () -> clock(1.0, -1, 0.5),
        "step count cannot advance" => () -> clock(1.0, typemax(Int), 0.5),
        "does not advance the clock" => () -> clock(1.0, 0, eps() / 4),
        # The second of two short steps stalls at a power of two.
        "does not advance the clock" => () -> clock(prevfloat(1.0), 0, eps() / 2, 2),
        "must be finite and representable" => () -> clock(floatmax(), 0, floatmax()),
    )
end

@testset "A saved clock must agree with the last step" begin
    hybrid, empic = H._validate_hybrid_clock_phase, H._validate_empic_clock_phase
    # Before the first step the clock can have any origin.
    @test hybrid(0.25, 1, 0.25) === hybrid(2.0, 0, 0.0) === nothing
    # Rounded sums of short substeps can stay below the whole step.
    @test empic(1.0, 1, 4.0, 0.25) === empic(2.0, 0, 0.0, 0.0) === nothing
    check_inputs(
        "hybrid clock must be finite" => () -> hybrid(-1.0, 1, 0.25),
        "previous hybrid timestep must be finite" => () -> hybrid(1.0, 1, Inf),
        "hybrid timestep history is inconsistent" => () -> hybrid(0.125, 1, 0.25),
        "hybrid timestep history is inconsistent" => () -> hybrid(1.0, 0, 0.25),
        "electromagnetic clock must be finite" => () -> empic(1.0, -1, 0.5, 0.5),
        "history is inconsistent with its phase" => () -> empic(1.0, 1, 0.25, 0.5),
        "history is inconsistent with its phase" => () -> empic(1.0, 1, 0.5, 0.0),
        "inconsistent with its completed clock" => () -> empic(0.125, 1, 0.5, 0.25),
    )
end

@testset "A resolved half interval bounds the opening time in $T" for T in (Float32, Float64)
    earliest = H._resolved_clock_lower_bound
    n = Int(1) << precision(T)
    unit = 2 * floatmin(T)
    @test earliest(T, 0) === zero(T)
    @test earliest(T, 3) === 3unit
    @test earliest(T, n) === n * unit
    @test earliest(T, n + 1) === nextfloat(n * unit)
    @test isinf(earliest(T, typemax(Int)))
end

@testset "Many equal steps are repeated at once in $T" for T in (Float32, Float64)
    replay, bits = H._fixed_step_replayed_time, precision(T)
    # The last three steps are a few units or half units of the clock.
    for (dt, count, start) in (
        (T(1 // 10), 30_000, zero(T)),
        (nextfloat(zero(T)), 1000, zero(T)),
        (T(3 // 2), 5000, T(2)^(bits - 1) - 100),
        (T(3), 5000, T(2)^bits - 100),
        (T(5), 5000, T(2)^(bits + 1) - 1000),
    )
        @test replay(dt, count, start) === foldl((time, _) -> time + dt, 1:count; init = start)
    end
    @test replay(one(T), 2^bits) === T(2)^bits
    for (count, start) in ((2^bits + 3, zero(T)), (5, T(2)^bits + 2))
        stalled = replay(one(T), count, start; saturate = true)
        advanced = replay(one(T), count, start; saturate = true, lower_bound = true)
        @test stalled === (iszero(start) ? T(2)^bits : nextfloat(start))
        @test advanced === nextfloat(stalled, iszero(start) ? 3 : 4)
    end
    @test replay(one(T), 0) === zero(T)
    other = T === Float32 ? 0.0 : 0.0f0
    @test_throws "requires the clock's precision" replay(one(T), 1, other)
    @test_throws "requires the clock's precision" replay(one(T), 1, other; saturate = true)
    @test (@inferred replay(one(T), 1, zero(T); saturate = true)) === one(T)
    message = "fixed timestep clock cannot reach the saved step"
    check_inputs(
        message => () -> replay(one(T), 2^bits + 1),
        # Half a unit advances only a clock whose last digit is odd.
        message => () -> replay(one(T), 5, T(2)^bits + 2),
        message => () -> replay(floatmax(T), 2),
        message => () -> replay(zero(T), 1),
    )
end
