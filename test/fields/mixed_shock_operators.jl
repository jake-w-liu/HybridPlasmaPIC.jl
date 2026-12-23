# Derivatives between walls along x and periodic along the other axes, and the Hall rate.
using HybridPlasmaPIC, Random, Test, Main.TestSupport

noise(T, n; seed) = (rng = Xoshiro(seed); () -> randn(rng, T, n))
triple(f) = ntuple(_ -> f(), 3)
const PLANE_AND_BOX = ((5, 4), (4, 3, 3))

@testset "Derivatives on $n cells in $T" for T in (Float32, Float64),
    n in ((5, 6), (4, 5, 3), (3, 1))

    D = length(n)
    op = MixedShockOperators(n, ntuple(d -> T(d + 1), D))
    x = op.coordinates
    # Along x the operator is exact for lines, and across it for one wave.
    wave(d) = i -> n[d] == 1 ? one(T) : sinpi(2 * (i - 1) / T(n[d]) + T(0.1))
    slope(d) = i -> n[d] == 1 ? zero(T) : T(2pi) / op.L[d] * cospi(2 * (i - 1) / T(n[d]) + T(0.1))
    line(i) = 2 + 3x[1][i]
    field(factors) = T[prod(d -> factors[d](I[d]), 1:D) for I in CartesianIndices(n)]
    waves, slopes = ntuple(wave, D), ntuple(slope, D)
    factors(d) = ntuple(c -> c == 1 ? (d == 1 ? (_ -> 3) : line) : c == d ? slopes[c] : waves[c], D)
    f = field(factors(0))
    out = ntuple(_ -> zeros(T, n), D)
    @test mixed_gradient!(out, f, op) === out
    for d = 1:D
        @test out[d] ≈ field(factors(d)) atol = 1000eps(T)
    end
end

@testset "The derivatives of SpectralOperators are exported" begin
    s = SBP1D(5, 2.0) # It is exact for lines, and in the middle also for parabolas.
    x = 0:0.5:2
    @test sbp_deriv(collect(3x), s) ≈ fill(3, 5)
    @test sbp_deriv!(zeros(5), collect(x .^ 2), s) ≈ [0.5, 1, 2, 3, 3.5]
    wave = [i * cospi(j / 2) for i = 0:4, j = 0:3]
    slope = [-pi / 6 * i * sinpi(j / 2) for i = 0:4, j = 0:3]
    @test sbp_deriv_x!(zeros(5, 4), wave, s) ≈ [2 * cospi(j / 2) for i = 0:4, j = 0:3]
    @test fourier_deriv_y!(zeros(5, 4), wave, 12.0) ≈ slope
    @test fourier_deriv_y!(zeros(5, 4), wave, FourierDerivYWorkspace(5, 4, 12.0)) ≈ slope
end

@testset "The transposed derivative is the adjoint on $n cells" for n in PLANE_AND_BOX
    D = length(n)
    op = MixedShockOperators(n, ntuple(d -> d + 1.0, D))
    next = noise(Float64, n; seed = 19)
    a, b = next(), next()
    gradient, transposed = ntuple(_ -> zeros(n), D), zeros(n)
    mixed_gradient!(gradient, a, op)
    for d = 1:D
        @test mixed_derivative_transpose!(transposed, b, op, d) === transposed
        @test sum(gradient[d] .* b) ≈ sum(a .* transposed) atol = 1e-13
    end
end

@testset "The operators obey the vector identities on $n cells" for n in PLANE_AND_BOX
    D = length(n)
    op = MixedShockOperators(n, ntuple(d -> d + 1.0, D))
    next = noise(Float64, n; seed = 19)
    B, E = triple(next), triple(next)
    curl_B, curl_E = triple(() -> zeros(n)), triple(() -> zeros(n))
    @test mixed_curl!(curl_B, B, op) === curl_B
    mixed_curl!(curl_E, E, op)
    divergence = zeros(n)
    @test mixed_divergence!(divergence, curl_B, op) === divergence
    @test maximum(abs, divergence) < 1e-13
    # The components of the curl of A = (0, 0, f) are derivatives of f.
    gradient, f = ntuple(_ -> zeros(n), D), next()
    mixed_gradient!(gradient, f, op)
    curl_f = triple(() -> zeros(n))
    mixed_curl!(curl_f, (zeros(n), zeros(n), f), op)
    @test curl_f == (gradient[2], .-gradient[1], zeros(n))
    vector = ntuple(c -> c <= D ? gradient[c] : zeros(n), 3)
    mixed_curl!(curl_f, vector, op)
    @test all(a -> maximum(abs, a) < 1e-13, curl_f)
    # Poynting's theorem: the magnetic energy changes by the work and the flux through both walls.
    rate = map(a -> -a, curl_E)
    budget = mixed_magnetic_rate_budget(B, E, curl_B, rate, op)
    dx, area = op.dx[1], prod(op.dx[2:D])
    product(a, b) = sum(
        area * dx * (I[1] in (1, n[1]) ? 0.5 : 1) * a[c][I] * b[c][I] for c = 1:3 for
        I in CartesianIndices(n)
    )
    outward(i, sign) = sign * area * sum(selectdim(E[2] .* B[3] .- E[3] .* B[2], 1, i))
    @test Float64(budget.magnetic_power) ≈ product(B, rate) rtol = 1e-13
    @test Float64(budget.current_work) ≈ product(curl_B, E) rtol = 1e-13
    @test Float64(budget.outward_poynting) ≈ outward(n[1], 1) + outward(1, -1) rtol = 1e-13
    @test abs(budget.identity_residual) < 1e-12
end

@testset "The Hall rate is the curl of Ohm's law" begin
    n = (5, 4)
    op = MixedShockOperators(n, (2.0, 3.0))
    next = noise(Float64, n; seed = 7)
    B, u = triple(next), triple(next)
    density, pressure = 1 .+ rand(Xoshiro(1), n...), 1 .+ rand(Xoshiro(2), n...)
    J, gradient = triple(() -> zeros(n)), (zeros(n), zeros(n))
    mixed_curl!(J, B, op)
    cross(a, b, i, j) = a[i] .* b[j] .- a[j] .* b[i]
    out, rate = triple(() -> zeros(n)), triple(() -> zeros(n))
    cases = (
        (HybridModel(IsothermalElectrons(0.2)), 0.2 .* density, (;)),
        (HybridModel(PolytropicElectrons(0.5, 2.0, 2.0)), 0.5 .* (density ./ 2) .^ 2, (;)),
        (HybridModel(EvolvingElectrons()), pressure, (; pressure)),
    )
    for (physics, pe, options) in cases
        mixed_gradient!(gradient, pe, op)
        E = map(((1, 2, 3), (2, 3, 1), (3, 1, 2))) do (c, i, j)
            force = cross(J, B, i, j) .- (c == 3 ? 0 : gradient[c])
            force ./ density .- cross(u, B, i, j)
        end
        work = MixedHallWorkspace(op)
        report = mixed_hall_rhs!(out, B, density, u, physics, op, work; options...)
        mixed_curl!(rate, E, op)
        for c = 1:3
            @test report.E[c] ≈ E[c] rtol = 1e-13
            @test out[c] ≈ -rate[c] rtol = 1e-12
        end
        @test report.J == J
        @test report.pe ≈ pe rtol = 1e-15
        @test abs(report.budget.identity_residual) < 1e-11
    end
    # A pressure that is constant on cells pulls with the mean of its two jumps, and the walls
    # have half a cell.
    physics = HybridModel(EvolvingElectrons())
    steps = [Float64(i^2 + 10j) for i = 1:5, j = 1:4]
    options = (pressure = steps, donor_pressure = true)
    report = mixed_hall_rhs!(out, B, density, u, physics, op, MixedHallWorkspace(op); options...)
    @test report.gradp[1] == repeat([6, 8, 12, 16, 18], 1, 4)
    @test report.gradp[2] ≈ repeat([-20 20 20 -20] ./ 1.5, 5)
end

@testset "Products outside the normal range in $T" for T in (Float32, Float64)
    op = MixedShockOperators((5, 4), (T(3), T(4)))
    tiny = sqrt(floatmin(T)) / 1024
    uniform(values) = map(value -> fill(T(value), op.n), values)
    physics, out = HybridModel(IsothermalElectrons(zero(T))), uniform((1, 1, 1))
    rate!(B, u) = mixed_hall_rhs!(
        out,
        uniform(B),
        ones(T, op.n),
        uniform(u),
        physics,
        op,
        MixedHallWorkspace(op),
    )
    # A field of subnormal products cannot be differentiated accurately.
    @test_throws "underflows" rate!((0, 0, tiny), (tiny, 0, 0))
    @test all(a -> all(isone, a), out)
    # One product underflows beside a normal one, so the field keeps its full accuracy.
    report = rate!((1, 0, tiny), (tiny, 0, 1 / 8))
    @test all(==(-T(1 / 8)), report.E[2])
    @test all(a -> all(iszero, a), out)
end

@testset "Invalid grids, fields and models are rejected" begin
    op = MixedShockOperators((3, 4), (1.0, 1.0))
    field(value = 1.0) = fill(value, 3, 4)
    v, B, out, density = triple(field), triple(field), triple(field), field()
    build(n, L) = () -> MixedShockOperators(n, L)
    cold = HybridModel(IsothermalElectrons(0.0))
    warm = HybridModel(EvolvingElectrons())
    rate(physics = cold; n = density, B = B, work = MixedHallWorkspace(op), options...) =
        () -> mixed_hall_rhs!(out, B, n, v, physics, op, work; options...)
    curl(out, v) = () -> mixed_curl!(out, v, op)
    small = MixedShockOperators((3, 2), (1.0, 1.0))
    steep = [(-1)^i * 1e308 for i = 1:3, j = 1:4]
    line, uniform = MixedShockOperators((3, 1), (1.0, 1.0)), () -> triple(() -> ones(3, 1))
    planar(; pressure) = mixed_hall_rhs!(
        uniform(),
        uniform(),
        ones(3, 1),
        uniform(),
        warm,
        line,
        MixedHallWorkspace(line);
        pressure,
        planar_pressure = true,
    )
    @test all(iszero, planar(; pressure = zeros(3, 1)).pe)
    check_inputs(
        "require two or three spatial dimensions" => build((3,), (1.0,)),
        "mixed SBP x needs at least three nodes" => build((2, 4), (1.0, 1.0)),
        "n[2] must be a positive integer" => build((3, 0), (1.0, 1.0)),
        "L[1] must be finite and positive" => build((3, 4), (0.0, 1.0)),
        "dx and half dx must be normal" => build((3, 4), (3floatmin(), 1.0)),
        "nearest rounding and gradual underflow" =>
            () -> without_subnormals(build((3, 4), (1.0, 1.0))),
        "axis must be between 1 and 2" => () -> mixed_derivative_transpose!(out[1], v[1], op, 3),
        "mixed input shape must be" => curl(out, triple(() -> ones(4, 3))),
        "mixed output shape must be" => curl(triple(() -> ones(4, 3)), v),
        "mixed input crosses a finite" => curl(out, (field(), field(Inf), field())),
        "mixed derivative axis 1 crosses" => () -> mixed_gradient!(out[1:2], steep, op),
        "storage roles must be independent" => curl(v, v),
        "storage roles must be independent" => curl((out[1], out[2], out[2]), v),
        "storage roles must be independent" => curl(out, (v[1], reshape(vec(out[1]), 3, 4), v[3])),
        "requires isothermal or polytropic electrons" => rate(warm),
        "requires isothermal or polytropic electrons" =>
            rate(HybridModel(PolytropicElectrons(1.0f0, 1.0f0, 2.0f0))),
        "requires grid-precision EvolvingElectrons" => rate(; pressure = field()),
        "requires original" => rate(HybridModel(IsothermalElectrons(0.0); η = 0.1)),
        "density must be at least nfloor" => rate(; n = field(1e-7)),
        "stored pressure must be strictly positive" => rate(warm; pressure = field(0.0)),
        "donor pressure must be nonnegative" =>
            rate(warm; pressure = field(-1.0), donor_pressure = true),
        "donor gradient requires explicit nonplanar pressure" => rate(warm; donor_pressure = true),
        "requires explicit pressure and singleton transverse axes" =>
            rate(warm; pressure = field(), planar_pressure = true),
        "workspace geometry changed" => rate(; work = MixedHallWorkspace(small)),
        "mixed input crosses a finite" => rate(; B = (field(), field(), field(NaN))),
    )
    @test all(a -> all(isone, a), out)
end
