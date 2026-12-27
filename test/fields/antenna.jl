# Magnetic field change by a prescribed antenna field.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC

# On four points of a box of length 2pi, the derivative of the sine is the cosine.
const GRID = FourierGrid((4,), (2pi,))
const SINE, COSINE = [0.0, 1.0, 0.0, -1.0], [1.0, 0.0, -1.0, 0.0]
uniform(values...) = map(value -> fill(float(value), 4), values)

# The curl of this field is (0, -8, 4) times the cosine.
antenna() = (fill(5.0, 4), 4 .* SINE, 8 .* SINE)

@testset "The field changes by -dt times the curl of the antenna field" begin
    for options in ((;), (; work = uniform(7, 7, 7)))
        B = uniform(1, 2, 3)
        @test apply_antenna!(B, antenna(), 1 / 8, GRID; options...) === B
        expected = (fill(1.0, 4), 2 .+ COSINE, 3 .- COSINE ./ 2)
        @test all(isapprox.(B, expected; atol = 16eps()))
    end
    # The magnetic field may share its storage with the antenna field.
    B = antenna()
    apply_antenna!(B, B, 1 / 8, GRID)
    expected = (fill(5.0, 4), 4 .* SINE .+ COSINE, 8 .* SINE .- COSINE ./ 2)
    @test all(isapprox.(B, expected; atol = 32eps()))
    before = map(copy, B)
    @test apply_antenna!(B, uniform(NaN, NaN, NaN), -0.0, GRID) == before
end

@testset "Only an overflow of the exact result is an error" begin
    electric = (zeros(4), 0.75 * 2.0^1023 .* SINE, zeros(4))
    curl = curl!(uniform(0, 0, 0), electric, GRID)
    largest = maximum(curl[3])
    @test isfinite(largest) && isinf(3largest)
    # b - 3b = -2b is finite although 3b is not, and -b - 3b = -4b is not finite.
    B = map(copy, curl)
    @test apply_antenna!(B, electric, 3, GRID) == map(c -> -2c, curl)
    B = map(c -> -c, curl)
    @test_throws "not finite" apply_antenna!(B, electric, 3, GRID)
    @test B == map(c -> -c, curl)
    # The same holds for an exact time integral of the antenna amplitude.
    integral = H._exact_rational(3)
    @test H._antenna_update_value(largest, largest, integral) == -2largest
    @test_throws "not finite" H._antenna_update_value(-largest, largest, integral)
    # Without a curl even the sign of a zero stays.
    @test H._antenna_update_value(-0.0, 0.0, integral) === -0.0
end

@testset "A recorded endpoint bounds the possible opening energy" begin
    # A uniform single-component field fills a box of volume two. Its
    # magnetic energy equals the square of the represented amplitude.
    Q = H._exact_rational
    for T in (Float32, Float64)
        g = FourierGrid((4,), (T(2),))
        tiny = nextfloat(zero(T))
        huge = ldexp(T(3 / 4), exponent(floatmax(T)))
        # A subtraction tie, a product that rounds to zero and the
        # overflow repair of b - 3b all have finite stored endpoints.
        for (b, c, dt, endpoint) in (
            (one(T), eps(T) / 4, one(T), one(T)),
            (zero(T), tiny, T(1 / 2), zero(T)),
            (huge, huge, T(3), -2huge),
        )
            @test H._antenna_update_value(b, c, dt) == endpoint
            function possible(energy)
                work = (energy_before = energy, energy_after = Q(endpoint)^2)
                dot = 2Q(endpoint) * Q(c)
                return H._antenna_opening_energy_possible(g, work, Q(dt), dot, 2Q(c)^2)
            end
            @test possible(Q(b)^2)
            @test !possible(2Q(b)^2 + 1)
        end
        # Opposite products cancel even though each exceeds the grid
        # range. The surviving subnormal fixes the sign of the overlap.
        B = (T[huge, huge, tiny],)
        mode = (T[huge, -huge, -1],)
        @test H._antenna_overlap(B, mode, Q(1 / 2)) == -Q(tiny) / 2
    end
end

@testset "A rejected update leaves the field unchanged" begin
    B, E, scratch = uniform(1, 2, 3), antenna(), uniform(7, 7, 7)
    lost = uniform(1, NaN, 3)
    # Doubling the wave number eight times takes the curl out of range.
    short = FourierGrid((4,), (2pi / 256,))
    huge = (zeros(4), 2.0^1020 .* SINE, zeros(4))
    for (message, operation) in (
        "dt must be ≥ 0" => () -> apply_antenna!(B, E, -1, GRID),
        "requires finite dt" => () -> apply_antenna!(B, E, Inf, GRID),
        "nonzero dt must survive" => () -> apply_antenna!(B, E, big"1e-400", GRID),
        "B[2] size (5,) does not match" => () -> apply_antenna!((B[1], zeros(5), B[3]), E, 1, GRID),
        "must not alias each other" => () -> apply_antenna!((B[1], B[2], B[1]), E, 1, GRID),
        "must not alias the magnetic field" =>
            () -> apply_antenna!(B, E, 1, GRID; work = (scratch[1], scratch[2], B[1])),
        "must not alias Fourier metadata" =>
            () -> apply_antenna!((B[1], B[2], GRID.kvec[1]), E, 1, GRID),
        "must not alias Fourier metadata" =>
            () -> apply_antenna!(B, E, 1, GRID; work = (GRID.kvec[1], scratch[2:3]...)),
        "B[2][1] must be finite" => () -> apply_antenna!(lost, E, 1, GRID),
        "finite materialized curl" => () -> apply_antenna!(B, huge, 2.0^-20, short),
        "gradual underflow" => () -> without_subnormals(() -> apply_antenna!(B, E, 1, GRID)),
    )
        @test_throws message operation()
        @test B == uniform(1, 2, 3)
    end
end
