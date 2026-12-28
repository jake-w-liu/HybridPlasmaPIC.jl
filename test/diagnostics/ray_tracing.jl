# Waves of the hybrid model and their rays through a plasma that varies slowly.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../oracles/hybrid_dispersion_oracle.jl")
using .HybridDispersionOracle: dispersion_frequencies

const BRANCHES = (:slow, :intermediate, :fast)
const HERE, ALONG, ACROSS = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
# The square of the sound speed.
sound(n; Te, γe, Ti, γi) = γe * Te * n^(γe - 1) + γi * Ti * n^(γi - 1)
const WARM = (Te = 0.36, γe = 2.0, Ti = 0.2, γi = 3.0)

@testset "The frequencies of the three waves" begin
    # Along the field of a cold plasma the waves turn with the ions or against them.
    k, turn = 2.5, 2.5^2 / 2
    slow, left, right = hybrid_wave_frequencies((k, 0.0, 0.0), 1, ALONG)
    @test slow <= 1e-10
    @test left ≈ -turn + k * sqrt(1 + k^2 / 4) rtol = 1e-10
    @test right ≈ turn + k * sqrt(1 + k^2 / 4) rtol = 1e-10
    # Across the field the fast wave moves with the Alfven speed and the sound speed.
    speed, B = sqrt(1.5^2 / 2 + sound(2; WARM...)), (0.0, 0.0, 1.5)
    fast = hybrid_wave_frequencies((1.7, 0.0, 0.0), 2, B; WARM...)[3]
    @test fast ≈ 1.7 * speed rtol = 1e-10
    wave = only(hybrid_wavenumbers(fast, (2, 0, 0), 2, B; WARM...))
    @test wave.kmag ≈ 1.7 rtol = 1e-10

    rng = Xoshiro(7)
    for _ = 1:40
        k, B = Tuple(0.7 .* randn(rng, 3)), Tuple(randn(rng, 3) .+ (0, 0, 1))
        n = 0.4 + 2rand(rng)
        found = hybrid_wave_frequencies(k, n, B; WARM...)
        # An eigenvalue solver for the linear equations finds the same frequencies.
        cs = sqrt(sound(n; WARM...))
        expected = dispersion_frequencies(k, B; cs, n0 = n, rho0 = n)
        errors = abs.(found .- expected) ./ (1e-8 .+ 1e-7 .* expected)
        @test all(<=(1), errors)
        # The dispersion function is the cubic polynomial of the squares with these roots.
        w = 0.7 * found[3]
        product = prod(w^2 .- found .^ 2)
        @test hybrid_wave_dispersion(w, k, n, B; WARM...) ≈ product atol = 1e-10 * found[3]^6
        # Each frequency leads back to the wave number.
        for (b, branch) in enumerate(BRANCHES)
            frequency = found[b]
            frequency > 1e-3 || continue
            waves = hybrid_wavenumbers(frequency, k, n, B; WARM...)
            same(wave) = wave.branch === branch && isapprox(wave.kmag, hypot(k...); rtol = 1e-8)
            @test count(same, waves) == 1
            @test issorted(map(wave -> wave.kmag, waves))
            # The energy moves with the slope of the frequency.
            moved(d, h) = ntuple(i -> k[i] + (i == d) * h, 3)
            at(d, h) = hybrid_wave_frequencies(moved(d, h), n, B; WARM...)[b]
            slopes = ntuple(d -> (at(d, 1e-5) - at(d, -1e-5)) / 2e-5, 3)
            group = wave_group_velocity(k, n, B; branch, WARM...)
            @test group.ω == frequency
            @test collect(group.vg) ≈ collect(slopes) rtol = 1e-5 atol = 1e-6
        end
    end
end

@testset "Separated and nearly coincident parallel branches" begin
    # In a cold parallel plasma the two nonzero frequencies have product k²
    # and difference k². At high k the smaller square is below one spacing
    # of the larger. At low k their difference is small.
    for k in (1e-9, 1e-3, 100.0, 1e4)
        slow, left, right = hybrid_wave_frequencies((k, 0.0, 0.0), 1, ALONG)
        expected = k * (hypot(1, k / 2) + k / 2)
        @test iszero(slow)
        @test right ≈ expected rtol = 1e-13
        @test left ≈ k^2 / expected rtol = 1e-13
        # Parallel sound decouples, so all three frequencies are known.
        warm = hybrid_wave_frequencies((k, 0.0, 0.0), 1, ALONG; Te = 0.25)
        @test all(isapprox.(warm, sort([left, right, k / 2]); rtol = 1e-13))
        # For an oblique cold wave the product is |k| times |k_parallel|.
        _, ion, fast = hybrid_wave_frequencies((k, k, 0.0), 1, ALONG)
        @test ion * fast ≈ sqrt(2) * k^2 rtol = 1e-13
        @test ion^2 + fast^2 ≈ 3k^2 + 2k^4 rtol = 1e-13
    end
    for ω in (1e-9, 0.5, 1e8)
        expected = ω < 1 ? [ω / sqrt(1 + ω), ω / sqrt(1 - ω)] : [ω / sqrt(1 + ω)]
        for scale in (1.0, 1e200, 1e-200)
            waves = hybrid_wavenumbers(ω, scale .* ALONG, 1, ALONG)
            @test first(waves).branch === :fast
            @test [wave.kmag for wave in waves] ≈ expected rtol = 1e-13
        end
    end
end

@testset "Both low frequencies launch near perpendicular incidence" begin
    for angle in (1e-5, 1e-9)
        k = (angle, 1.0, 0.0)
        ω = hybrid_wave_frequencies(k, 1, ALONG; Te = 0.25)
        for j = 1:2
            waves = hybrid_wavenumbers(ω[j], k, 1, ALONG; Te = 0.25)
            @test any(w -> w.branch === BRANCHES[j] && w.kmag ≈ hypot(k...), waves)
        end
    end
end

# Trace the fast wave. The frequency at every place of the ray must be the one of the launch.
function traced(medium::RayMedium, x, k; steps, dt, limit, options...)
    ray = trace_ray(medium, x, k; dt, nsteps = steps, options...)
    @test ray.status === :ok
    @test ray.t ≈ dt .* (0:steps) rtol = 1e-14
    @test maximum(ray.residual) <= limit
    return ray
end

@testset "A uniform plasma keeps the ray straight" begin
    x, k, B = (0.5, -1.0, 2.0), (0.6, 0.2, 0.3), (0.9, 0.1, 0.4)
    medium = AnalyticRayMedium((x, y, z) -> 2, (x, y, z) -> B; WARM...)
    for branch in BRANCHES
        ray = traced(medium, x, k; dt = 0.05, steps = 20, limit = 1e-10, branch)
        group = wave_group_velocity(k, 2, B; branch, WARM...)
        @test ray.ω ≈ group.ω rtol = 1e-12
        @test ray.vg ≈ repeat(collect(group.vg), 1, 21) rtol = 1e-10
        @test ray.k ≈ repeat(collect(k), 1, 21) rtol = 1e-10
        @test ray.x[:, end] ≈ collect(x .+ group.vg) atol = 1e-8
    end
end

@testset "A layered plasma changes the wave number along its slope" begin
    # Across the field the wave number is the frequency divided by the local speed.
    layers(x) = 1 + 0.3 * sinpi(x / 10)
    cells = 256
    grid = HybridPlasmaPIC.SpectralOperators.FourierGrid((cells,), (20.0,))
    nodes, zero_field = layers.(20 .* (0:(cells-1)) ./ cells), zeros(cells)
    warm = AnalyticRayMedium((x, y, z) -> layers(x), (x, y, z) -> ACROSS; WARM...)
    stored = GridRayMedium(grid, nodes, (zero_field, zero_field, ones(cells)); WARM...)
    # The grid interpolates linearly between its nodes.
    for (medium, limit) in ((warm, 2e-6), (stored, 1e-3))
        ray = traced(medium, HERE, (0.7, 0.0, 0.0); dt = 0.02, steps = 300, limit)
        speeds = map(n -> sqrt(1 / n + sound(n; WARM...)), layers.(ray.x[1, :]))
        @test maximum(abs, ray.k[1, :] .* speeds ./ ray.ω .- 1) <= limit
        @test maximum(abs, ray.k[2:3, :]) <= 1e-12
        # The ray crosses a good part of a layer.
        @test ray.x[1, end] > 5
    end
end

@testset "The frequency stays constant in a plasma that varies in space" begin
    density(x, y, z) = 1 + 0.2 * sin(0.4x) * cos(0.3y) + 0.1 * sin(0.5z)
    field(x, y, z) =
        (0.8 + 0.1 * sin(0.3y), 0.1 + 0.15 * cos(0.4x + 0.2z), 1 + 0.1 * sin(0.2x - 0.3y))
    medium = AnalyticRayMedium(density, field; WARM...)
    x, k = (1.0, 0.0, 0.5), (0.4, 0.3, 0.2)
    ray = traced(medium, x, k; dt = 0.02, steps = 300, limit = 1e-6)
    for m in (100, 200, 301)
        place, wave = Tuple(ray.x[:, m]), Tuple(ray.k[:, m])
        local_frequency =
            hybrid_wave_frequencies(wave, density(place...), field(place...); WARM...)[3]
        @test local_frequency ≈ ray.ω rtol = 1e-6
    end
    # The wave number changes, and the reversed wave returns to the start.
    @test maximum(abs, ray.k[:, end] .- k) > 0.01
    turned = (Tuple(ray.x[:, end]), Tuple(-ray.k[:, end]))
    back = traced(medium, turned...; dt = 0.02, steps = 300, limit = 1e-6)
    @test back.x[:, end] ≈ collect(x) atol = 1e-6
end

@testset "A grid with more dimensions repeats a layered plasma" begin
    count, lengths = (32, 6, 4), (18.0, 6.0, 4.0)
    rays = map(((1, Float64), (2, Float64), (3, Float64), (2, Float32))) do (D, T)
        grid = HybridPlasmaPIC.SpectralOperators.FourierGrid(count[1:D], T.(lengths[1:D]))
        layers = [T(1 + sinpi(2(I[1] - 1) / 32) / 4) for I in CartesianIndices(count[1:D])]
        field = (fill(T(0.1), size(layers)), layers ./ 4, fill(T(1), size(layers)))
        medium = GridRayMedium(grid, layers, field; Te = 0.04)
        start = ((17.0, 1.0, 1.0), (0.5, 0.2, 0.1))
        return traced(medium, start...; dt = 0.05, steps = 60, limit = 1e-2)
    end
    # The ray leaves the box, whose fields are periodic.
    @test rays[1].x[1, end] > 18
    for (ray, rtol) in zip(rays[2:4], (1e-9, 1e-9, 1e-5))
        @test ray.x ≈ rays[1].x rtol = rtol
        @test ray.k ≈ rays[1].k rtol = rtol
    end
end

@testset "A ray stops where it cannot go on" begin
    short(density, field; k = (0.7, 0.0, 0.0), options...) = trace_ray(
        AnalyticRayMedium((x, y, z) -> density(x), (x, y, z) -> field(x)),
        HERE,
        k;
        dt = 0.1,
        nsteps = 200,
        options...,
    )
    # The plasma or its magnetic field ends at x = 3.
    for (density, field) in
        ((x -> x < 3 ? 1.0 : NaN, x -> ALONG), (x -> 1.0, x -> x < 3 ? ALONG : HERE))
        ended = short(density, field)
        @test ended.status === :invalid_medium
        @test 2 < ended.x[1, end] < 3
        @test size(ended.k, 2) == size(ended.vg, 2) == length(ended.t)
    end
    # A step over a whole layer misses the change of the wave number.
    coarse = short(x -> 1 + 0.3 * sin(x), x -> ACROSS; dt = 8.0)
    @test coarse.status === :residual
    @test coarse.residual[end] > 1e-2 >= maximum(coarse.residual[1:(end-1)])
end

@testset "Refused inputs" begin
    frequencies(k = ALONG, n = 1, B = ALONG; options...) =
        () -> hybrid_wave_frequencies(k, n, B; options...)
    waves(ω = 0.5, k = ALONG) = () -> hybrid_wavenumbers(ω, k, 1, ALONG)
    group(; options...) = () -> wave_group_velocity(ALONG, 1, ACROSS; options...)
    function ray(x = HERE, k = ALONG; density = 1, field = ALONG, options...)
        medium = AnalyticRayMedium((x, y, z) -> density, (x, y, z) -> field)
        return () -> trace_ray(medium, x, k; dt = 0.1, nsteps = 5, options...)
    end
    grid = HybridPlasmaPIC.SpectralOperators.FourierGrid((16,), (8.0,))
    stored(n, b) = () -> GridRayMedium(grid, n, (b, ones(16), ones(16)))
    check_inputs(
        "n must be finite and positive" => frequencies(ALONG, 0),
        "B must be nonzero" => frequencies(ALONG, 1, HERE),
        "k[1] must be finite" => frequencies((NaN, 0.0, 0.0)),
        "Te must be finite and non-negative" => frequencies(; Te = -0.1),
        "γe must be finite and positive" => frequencies(; γe = 0),
        "Ti must be finite and non-negative" => frequencies(; Ti = -0.1),
        "γi must be finite and positive" => frequencies(; γi = 0),
        "ω must be finite and positive" => waves(0),
        "khat must be a nonzero direction" => waves(0.5, HERE),
        "branch must be :slow" => group(; branch = :other),
        "degenerate (ω = 0) at this point" => group(; branch = :slow),
        "h must be finite and positive" => () -> AnalyticRayMedium(identity, identity; h = 0),
        "density size (8,)" => stored(ones(8), ones(16)),
        "B[1] size (8,)" => stored(ones(16), ones(8)),
        "density must be positive" => stored(zeros(16), ones(16)),
        "B[1]" => stored(ones(16), fill(NaN, 16)),
        "k0 must be nonzero" => ray(HERE, HERE),
        "x0[1] must be finite" => ray((NaN, 0.0, 0.0)),
        "dt must be finite and positive" => ray(; dt = 0),
        "nsteps must be a positive integer" => ray(; nsteps = 0),
        "Bmin must be finite and non-negative" => ray(; Bmin = -1),
        "residual_max must be finite and positive" => ray(; residual_max = 0),
        "branch must be :slow" => ray(; branch = :other),
        "invalid at the launch point" => ray(; density = -1),
        "require a magnetized medium" => ray(; Bmin = 2),
        "degenerate (ω = 0) at the launch point" => ray(; field = ACROSS, branch = :slow),
    )
end
