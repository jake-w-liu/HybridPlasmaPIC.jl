# Drifts, push and gyroaverage of one guiding centre against exact rational arithmetic.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# One rounding costs half a unit in the last place. The compensated products add a little.
function rounded_once(value, exact)
    iszero(value) && return iszero(exact)
    return abs(Q(value) - exact) <= Q(eps(value)) * 501 // 1000
end

function cross(a, b)
    product(i, j) = Q(a[i]) * Q(b[j]) - Q(a[j]) * Q(b[i])
    return product(2, 3), product(3, 1), product(1, 2)
end

# Squares of numbers near 2^90 or 2^760 leave the range, while the drifts below stay near one.
const RANGES = ((Float32, 90), (Float64, 760), (BigFloat, 90))
draw(rng, T, power) = T(ldexp(rand(rng) - 0.5, power + rand(rng, -3:3)))
vector(rng, T, power) = ntuple(_ -> draw(rng, T, power), 3)
# The components 3, 4 and 0 in any order and with any sign give the exact length 5.
direction(rng) = Tuple(shuffle(rng, [3, 4, 0]) .* rand(rng, (-1, 1), 3))

@testset "Drifts and the push are rounded once from the exact expressions" begin
    rng = Xoshiro(0x61)
    for (T, span) in RANGES, trial = 1:60
        b, c = rand(rng, -span:span), rand(rng, -15:15)
        B, strength = T.(ldexp.(float.(direction(rng)), b)), 5 * Q(2)^b
        # Every second field is parallel to B up to its last bits.
        E = iseven(trial) ? vector(rng, T, b) : B .* draw(rng, T, 0)
        gradB, κ, dt = vector(rng, T, b), vector(rng, T, 0), abs(draw(rng, T, 0))
        vpar, vperp = draw(rng, T, 0), abs(draw(rng, T, 0))
        q, m, μ = draw(rng, T, c), abs(draw(rng, T, b + c)), abs(draw(rng, T, c))
        electric = exb_drift(E, B)
        @test all(rounded_once.(electric, cross(E, B) ./ strength^2))
        T === BigFloat && continue
        gradient = gradb_drift(vperp, q, m, B, gradB)
        moment = Q(m) * Q(vperp)^2 / 2strength
        @test all(rounded_once.(gradient, moment / Q(q) / strength^2 .* cross(B, gradB)))
        curvature = curvature_drift(vpar, q, m, B, κ)
        parallel = Q(m) * Q(vpar)^2
        @test all(rounded_once.(curvature, parallel / Q(q) / strength^2 .* cross(B, κ)))
        # The sum rounds the scaled terms, their sum and the result.
        total = drift_velocity(; vpar, vperp, q, m, E, B, gradB, κ)
        exact = Q.(electric) .+ Q.(gradient) .+ Q.(curvature)
        @test all(abs.(Q.(total) .- exact) .<= 3Q(eps(T)) / 2 .* abs.(exact))

        # The push uses the magnetic moment and rounds only the final position and velocity.
        drift = cross(E, B) .+ (Q(μ) .* cross(B, gradB) .+ parallel .* cross(B, κ)) ./ Q(q)
        velocity = Q(vpar) / strength .* Q.(B) .+ drift ./ strength^2
        force = Q(q) * sum(Q.(E) .* Q.(B)) / strength
        X, gradpar_B = vector(rng, T, 0), draw(rng, T, b)
        if isodd(trial)
            # The step cancels the initial position and velocity up to their last bits.
            X = T.(-Q(dt) .* velocity)
            gradpar_B = T((Q(vpar) * Q(m) / Q(dt) + force) / Q(μ))
        end
        gc = GuidingCentre(X, vpar, μ, q, m)
        @test push_guiding_centre!(gc; dt, E, B, gradB, κ, gradpar_B) === gc
        @test all(rounded_once.(gc.X, Q.(X) .+ Q(dt) .* velocity))
        acceleration = (force - Q(μ) * Q(gradpar_B)) / Q(m)
        @test rounded_once(gc.vpar, Q(vpar) + Q(dt) * acceleration)
        state = (gc.X, gc.vpar, gc.μ)
        push_guiding_centre!(gc; dt = 0, E, B, gradB, κ, gradpar_B)
        @test (gc.X, gc.vpar, gc.μ) == state
    end
end

@testset "The sum of the drifts depends neither on their order nor on overflow" begin
    for T in (Float32, Float64)
        z, o, M = zero(T), one(T), floatmax(T)
        # The x components of the electric, gradient and curvature drift are a, b and c.
        function total(a, b, c)
            fields = (; E = (z, a, z), B = (z, z, o), gradB = (z, -b, z), κ = (z, -c / 2, z))
            return first(drift_velocity(; vpar = o, vperp = o, q = o, m = T(2), fields...))
        end
        for order in ([1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1])
            @test total((M / 4 * 3, M / 4 * 3, -M / 4 * 3)[order]...) == M / 4 * 3
            @test total((o, eps(T) / 4 * 3, -o)[order]...) == eps(T) / 4 * 3
            @test total((o, T(2), T(4))[order]...) == 7
        end
        @test total(z, z, z) == 0
        @test_throws "total drift[1] must be finite" total(M, M, z)
    end
    @test exb_drift((1, 2, 0), (0, 0, 2)) === (1.0, -0.5, 0.0)
    # Stored digits beyond the working precision remain after the other digits cancel.
    small = big(2.0)^-200
    E, B = (3 + 25small, big(4.0), big(0.0)), (big(3.0), big(4.0), big(0.0))
    @test setprecision(() -> exb_drift(E, B), 64) == (0, 0, 4small)
end

@testset "Ordinary values need no exact arithmetic, which would allocate" begin
    X, B, marker = (0.1, 0.2, 0.3), (0.3, -1.2, 2.0), (; vpar = 0.7, vperp = 1.1, q = 1.0, m = 1.0)
    gc = GuidingCentre(X, 0.7, 1.1, 1.0, 1.0)
    # The fields of the second row give no drift at all.
    for (E, gradB, κ) in (
        ((0.5, 0.2, -0.1), (0.4, 0.0, 0.3), (0.1, -0.2, 0.05)),
        (2 .* B, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    )
        @test allocations(drift_velocity; marker..., E, B, gradB, κ) == 0
        @test allocations(push_guiding_centre!, gc; dt = 0.1, E, B, gradB, κ, gradpar_B = 0.2) == 0
    end
    @test allocations(gyroaverage, first, X, 0.7, B) == 0
    # On this ring, some coordinates are zero because all of their terms are.
    @test allocations(gyroaverage, last, (0.0, 0.0, 0.3), 0.7, (0.0, 0.0, 1.0)) == 0
end

# The points of the ring in the order of the calls.
function ring(X, ρ, B, n)
    points = typeof(X)[]
    gyroaverage(point -> (push!(points, point); zero(ρ)), X, ρ, B; n)
    return points
end

@testset "The ring turns about the field, starting at the projection of an axis" begin
    rng = Xoshiro(0x62)
    for (T, span) in RANGES, trial = 1:30
        power = rand(rng, -span:span)
        axis = trial % 5 == 0 ? (-1, 0, 0) : direction(rng)
        b = axis .// isqrt(sum(abs2, axis))
        # The x axis is projected, or the y axis if the field is almost parallel to x.
        reference = abs(b[1]) < 0.9 ? 1 : 2
        square = 1 - b[reference]^2
        across = isqrt(numerator(square)) // isqrt(denominator(square))
        first_axis = ntuple(i -> ((i == reference) - b[reference] * b[i]) / across, 3)
        second_axis = cross(b, first_axis)
        ρ, X = abs(draw(rng, T, power)), vector(rng, T, power)
        # For every second centre, a point at the start or after a quarter of the turn is only the
        # rounding error of the centre.
        isodd(trial) && (X = T.(-Q(ρ) .* (trial % 3 == 0 ? second_axis : first_axis)))
        B = T.(ldexp.(float.(axis), rand(rng, -span:span)))
        for (k, point) in enumerate(ring(X, ρ, B, 12))
            sine, cosine = T.(sincospi((k - 1) / promote_type(T, Float64)(6)))
            turn = Q(cosine) .* first_axis .+ Q(sine) .* second_axis
            @test all(rounded_once.(point, Q.(X) .+ Q(ρ) .* turn))
        end
    end
end

@testset "A plane wave is averaged to its Bessel function" begin
    bessel(x) = sum(j -> (-x^2 / 4)^j / prod(1.0:j)^2, 0:25)
    k, X, ρ = (1.5, -0.5, 2.0), (0.1, 0.2, 0.3), 1.25
    for B in ((24.0, 7.0, 3.0), (-1.0, 2.0, 3.0))
        across = hypot(Float64.(cross(k, B))...) / hypot(B...)
        average = gyroaverage(x -> cos(sum(k .* x)), X, ρ, B; n = 32)
        @test average ≈ bessel(across * ρ) * cos(sum(k .* X)) atol = 8eps()
    end
end

@testset "Samples are averaged exactly, each from a single call" begin
    rng = Xoshiro(0x63)
    function average(samples)
        T, calls = eltype(samples), Ref(0)
        next(_) = (calls[] += 1; samples[calls[]])
        mean = gyroaverage(next, T.((1, 2, 3)), zero(T), T.((0, 0, 1)); n = length(samples))
        @test calls[] == length(samples)
        return mean
    end
    for T in (Float32, Float64)
        wide = [draw(rng, T, power) for power in rand(rng, -80:80, 9)]
        for samples in (fill(floatmax(T), 16), T[1, eps(T)^3, -1], wide, zeros(T, 3))
            @test rounded_once(average(samples), sum(Q, samples) / length(samples))
        end
    end
    # The number of samples 2049 is not a Float16. The result takes the wider type.
    @test average(ones(Float16, 2049)) === one(Float16)
    @test gyroaverage(_ -> 0.1, (0.0f0, 0.0f0, 0.0f0), 1.0f0, (0, 0, 1)) === 0.1
end

@testset "Invalid input stops before the state changes or the function is called" begin
    E, B, G, M = (1.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 1.0, 0.0), floatmax()
    centre(; X = (0.0, 0.0, 0.0), vpar = 1.0, μ = 1.0, q = 1.0, m = 1.0) =
        GuidingCentre(X, vpar, μ, q, m)
    function push(change = identity; gc = centre(), options...)
        change(gc)
        before = (gc.X, gc.vpar, gc.μ, gc.q, gc.m)
        try
            push_guiding_centre!(gc; dt = 1, E, B, gradB = G, κ = G, gradpar_B = 0, options...)
        finally
            @test isequal((gc.X, gc.vpar, gc.μ, gc.q, gc.m), before)
        end
    end
    calls = Ref(0)
    count(result) = _ -> (calls[] += 1; result)
    average(f, X = E, ρ = 1.0; field = B, n = 4) = gyroaverage(f, X, ρ, field; n)
    data = [NaN, B...]
    shifted = view(data, Base.IdentityUnitRange(2:4))
    @test exb_drift(E, view(data, 2:4)) === exb_drift(E, B)
    check_inputs(
        "offset arrays are not supported" => () -> exb_drift(shifted, B),
        "offset arrays are not supported" => () -> gradb_drift(1, 1, 1, B, shifted),
        "offset arrays are not supported" => () -> curvature_drift(1, 1, 1, shifted, G),
        "offset arrays are not supported" => () -> push(; κ = shifted),
        "offset arrays are not supported" => () -> average(count(1.0); field = shifted),
        "E must have exactly three" => () -> exb_drift((1.0, 0.0), B),
        "E[1] must be real" => () -> exb_drift((1.0im, 0.0, 0.0), B),
        "B[3] must be finite" => () -> exb_drift(E, (0.0, 0.0, Inf)),
        "magnitude must be finite and positive" => () -> exb_drift(E, (0.0, 0.0, 0.0)),
        "E×B drift[2]" => () -> exb_drift((M, 0.0, 0.0), B),
        "vperp must be real" => () -> gradb_drift(1.0im, 1.0, 1.0, B, G),
        "vperp must be nonnegative" => () -> gradb_drift(-1.0, 1.0, 1.0, B, G),
        "q must be finite" => () -> gradb_drift(1.0, Inf, 1.0, B, G),
        "q must be nonzero" => () -> gradb_drift(1.0, 0.0, 1.0, B, G),
        "m must be finite" => () -> gradb_drift(1.0, 1.0, Inf, B, G),
        "m must be positive" => () -> gradb_drift(1.0, 1.0, 0.0, B, G),
        "gradB[2] must be finite" => () -> gradb_drift(1.0, 1.0, 1.0, B, (0.0, NaN, 0.0)),
        "grad-B drift[1]" => () -> gradb_drift(1.0, 1.0, M, B, G),
        "vpar must be finite" => () -> curvature_drift(NaN, 1.0, 1.0, B, G),
        "q must be finite" => () -> curvature_drift(1.0, Inf, 1.0, B, G),
        "q must be nonzero" => () -> curvature_drift(1.0, 0.0, 1.0, B, G),
        "m must be positive" => () -> curvature_drift(1.0, 1.0, -1.0, B, G),
        "κ[1] must be finite" => () -> curvature_drift(1.0, 1.0, 1.0, B, (Inf, 0.0, 0.0)),
        "curvature drift[1]" => () -> curvature_drift(1.0, 1.0, M, B, G),
        "μ must be nonnegative" => () -> centre(; μ = -1.0),
        "vpar must be finite" => () -> centre(; vpar = Inf),
        "q must be finite" => () -> centre(; q = Inf),
        "q must be nonzero" => () -> centre(; q = 0.0),
        "m must be positive" => () -> centre(; m = 0.0),
        "X[1] must be finite" => () -> push(gc -> gc.X = (NaN, 0.0, 0.0)),
        "vpar must be finite" => () -> push(gc -> gc.vpar = NaN),
        "μ must be nonnegative" => () -> push(gc -> gc.μ = -1),
        "q must be finite" => () -> push(gc -> gc.q = Inf),
        "q must be nonzero" => () -> push(gc -> gc.q = 0),
        "m must be positive" => () -> push(gc -> gc.m = 0),
        "B must have exactly three" => () -> push(; B = (B..., 0.0)),
        "dt must be finite and representable" =>
            () -> push(; gc = GuidingCentre((0.0f0, 0.0f0, 0.0f0), 0, 0, 1, 1), dt = 1e-60),
        "E[1] must be finite and representable" =>
            () -> push(; gc = GuidingCentre((0.0f0, 0.0f0, 0.0f0), 0, 0, 1, 1), E = (1e60, 0, 0)),
        "updated X[2]" => () -> push(; E = (M, 0.0, 0.0)),
        "updated vpar" => () -> push(; gradpar_B = M, dt = 2),
        "n >= 3" => () -> average(count(1.0); n = 2),
        "B must have exactly three" => () -> average(count(1.0); field = (B..., 0.0)),
        "ρ must be nonnegative" => () -> average(count(1.0), E, -1.0),
        "ring point[1] must be finite" => () -> average(count(1.0), (M, 0.0, 0.0), M),
    )
    @test calls[] == 0
    @test_throws "real scalar values" average(count(1im))
    @test_throws "finite values" average(count(NaN))
    @test calls[] == 2
    @test GuidingCentre((0, 0, 0), 0, 0, 1, 1) isa GuidingCentre{Float64}
end
