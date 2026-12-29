# The toroidal grid and its derivatives. The fields are polynomials of the radius times waves in the
# angles, for which the finite differences have closed forms.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

on(f, g) = [f(r, θ, φ) for r in g.r, θ in g.θ, φ in g.φ]
# A central difference multiplies the derivative of a wave by this factor.
damping(h) = sin(h) / h

@testset "A toroidal grid has cell centres along the radius and nodes along the angles" begin
    g = ToroidalGrid(3, 1.5, 3, 4, 6)
    @test gridsize(g) == (3, 4, 6)
    @test (g.R0, g.dr, g.dθ, g.dφ) == (3, 0.5, 2pi / 4, 2pi / 6)
    @test g.r == [0.25, 0.75, 1.25]
    @test g.θ ≈ [0, pi / 2, pi, 3pi / 2] rtol = 4eps()
    @test g.φ ≈ (0:5) .* (pi / 3) rtol = 4eps()
    @test scale_factors(g, 2, 1) == (1, 0.75, 3.75)
    @test jacobian(g, 2, 1) == 0.75 * 3.75
    R = 3 + sqrt(3) / 4
    point = collect(to_cartesian(g, 0.5, pi / 6, pi / 3))
    @test point ≈ [R / 2, R * sqrt(3) / 2, 0.25] rtol = 8eps()
end

@testset "Differences on a torus of size $scale in $T with $Nr radii" for (T, scale) in (
        (Float32, 1),
        (Float64, 1),
        (Float64, 1e200),
    ),
    Nr = 3:6

    g = ToroidalGrid(3scale, scale, Nr, 5, 7; T)
    R(r, θ) = g.R0 + r * cos(θ)
    close(a, b) = maximum(abs, a .- b) <= 256eps(T) * maximum(abs, b)
    sθ, sφ = damping(g.dθ), damping(g.dφ)

    # Three points give the exact slope of a parabola.
    p(r) = 1 + r / g.R0 + (r / g.R0)^2
    gr, gθ, gφ = metric_gradient(g, on((r, θ, φ) -> p(r) * cos(θ) * sin(φ), g))
    @test eltype(gr) == T
    @test close(gr, on((r, θ, φ) -> (1 + 2r / g.R0) / g.R0 * cos(θ) * sin(φ), g))
    @test close(gθ, on((r, θ, φ) -> -sθ * p(r) / r * sin(θ) * sin(φ), g))
    @test close(gφ, on((r, θ, φ) -> sφ * p(r) / R(r, θ) * cos(θ) * cos(φ), g))

    zero_field = zeros(T, gridsize(g))
    # The radial flux is R0*(r^2 + r^3/2) in units of the minor radius. All stencils are exact for a
    # cubic that vanishes at the axis, except that of the last radius. It misses twice the square of
    # the spacing times the coefficient of the cubic term.
    x(r) = r / T(scale)
    Ar = on((r, θ, φ) -> (x(r) + x(r)^2 / 2) * g.R0 / R(r, θ) * cos(φ), g)
    radial = on(g) do r, θ, φ
        missed = r == g.r[end] ? inv(T(Nr)^2 * x(r)) : zero(T)
        return (2 + 3x(r) / 2 - missed) * (g.R0 / R(r, θ)) / T(scale) * cos(φ)
    end
    @test close(metric_divergence(g, Ar, zero_field, zero_field), radial)
    Aθ = on((r, θ, φ) -> g.R0 / R(r, θ) * cos(θ) * sin(φ), g)
    poloidal = on((r, θ, φ) -> -sθ * (g.R0 / R(r, θ)) / r * sin(θ) * sin(φ), g)
    @test close(metric_divergence(g, zero_field, Aθ, zero_field), poloidal)
    Aφ = on((r, θ, φ) -> cos(θ) * sin(φ), g)
    toroidal = on((r, θ, φ) -> sφ / R(r, θ) * cos(θ) * cos(φ), g)
    @test close(metric_divergence(g, zero_field, zero_field, Aφ), toroidal)
    @test close(metric_divergence(g, Ar, Aθ, Aφ), radial .+ poloidal .+ toroidal)
end

@testset "Representable toroidal gradients near the range limit in $T" for T in (Float32, Float64)
    g = ToroidalGrid(3e6, 1e6, 4, 5, 3; T)
    for level in (T(0.1), floatmax(T) / 2)
        @test all(a -> all(iszero, a), metric_gradient(g, fill(level, gridsize(g))))
    end
    ramp = on((r, θ, φ) -> floatmax(T) * (T(0.35) + r / T(5e6)), g)
    radial = first(metric_gradient(g, ramp))
    slope = floatmax(T) / T(5e6)
    @test maximum(abs, radial .- slope) <= 64eps(T) * slope
    for d = 1:3
        peak = T(0.75) * floatmax(T)
        field = [peak * sign(I[d] - 2) for I in CartesianIndices(gridsize(g))]
        h = (g.dr, g.dθ, g.dφ)[d]
        expected = peak / (h * scale_factors(g, 2, 2)[d])
        @test metric_gradient(g, field)[d][2, 2, 2] ≈ expected rtol = 4eps(T)
    end
end

@testset "Toroidal divergence scales with the field in $T" for T in (Float32, Float64)
    g = ToroidalGrid(3e6, 1e6, 4, 5, 3; T)
    empty = zeros(T, gridsize(g))
    for d = 1:3
        profile = [T(0.75) * sign(I[d] - 2) for I in CartesianIndices(gridsize(g))]
        components(a) = ntuple(i -> i == d ? a : empty, 3)
        small = metric_divergence(g, components(profile)...)
        large = metric_divergence(g, components(floatmax(T) .* profile)...)
        @test all(isfinite, large)
        @test large ./ floatmax(T) ≈ small rtol = 64eps(T)
    end
end

@testset "Small variations and extreme toroidal scales in $T" for T in (Float32, Float64)
    n = (5, 5, 3)
    baseline = T(0.1)
    h = eps(baseline)
    grid = ToroidalGrid(10h, 5h, n...; T)
    ramp = [baseline + T(I[1] - 1) * h for I in CartesianIndices(n)]
    @test all(isone, first(metric_gradient(grid, ramp)))

    # The radial flux r²(R₀ + r)/8 is cubic. Its fourth-order difference
    # is exact, even when the represented denominator 12dr would overflow.
    top = floatmax(T)
    grid = ToroidalGrid(T(0.53) * top, T(0.45) * top, n...; T)
    z = zeros(T, n)
    radial = [grid.r[I[1]] / 8 for I in CartesianIndices(n)]
    expected = (2 + grid.r[3] / (grid.R0 + grid.r[3])) / 8
    @test metric_divergence(grid, radial, z, z)[3, 1, 1] ≈ expected rtol = 16eps(T)

    # A major radius outside the precision range can still divide a
    # representable difference to give a finite physical slope.
    grid = ToroidalGrid(T(0.75) * top, top / 2, n...; T)
    azimuthal = zeros(T, n)
    azimuthal[5, 1, 3] = top / 2
    expected = T(BigFloat(top) / (4 * BigFloat(grid.dφ) * (BigFloat(grid.R0) + grid.r[5])))
    @test metric_gradient(grid, azimuthal)[3][5, 1, 2] == expected

    # A constant poloidal component has a nonzero divergence on a thin torus.
    grid = ToroidalGrid(ldexp(one(T), precision(T)), 1, n...; T)
    expected = -sin(grid.θ[2]) * damping(grid.dθ) / scale_factors(grid, 2, 2)[3]
    @test metric_divergence(grid, z, ones(T, n), z)[2, 2, 2] ≈ expected rtol = 8eps(T)
    for side in (1, 3)
        perturbed = ones(T, n)
        perturbed[2, side, 2] = nextfloat(one(T))
        major(j) = BigFloat(grid.R0) + BigFloat(grid.r[2]) * cos(grid.θ[j])
        flux(j) = major(j) * perturbed[2, j, 2]
        exact = (flux(3) - flux(1)) / (2 * BigFloat(grid.dθ) * grid.r[2] * major(2))
        @test metric_divergence(grid, z, perturbed, z)[2, 2, 2] ≈ T(exact) rtol = 8eps(T)
    end

    # Away from the collapsed face, r*Ar = 315 gives a linear radial
    # flux 315*(R0 + r). Its derivative survives even when R0 + r == R0.
    grid = ToroidalGrid(ldexp(one(T), precision(T) + 4), 5, n...; T)
    radial = on((r, θ, φ) -> T(315) / r, grid)
    divergence = metric_divergence(grid, radial, z, z)
    for i = 2:5
        expected = T(BigFloat(radial[i, 1, 1]) / (BigFloat(grid.R0) + grid.r[i]))
        @test divergence[i, 1, 1] ≈ expected rtol = 32eps(T)
    end
    # A one-spacing perturbation also enters the five-point derivative.
    radial[2, 1, 1] = nextfloat(radial[2, 1, 1])
    radial_flux(i) = BigFloat(grid.r[i]) * (BigFloat(grid.R0) + grid.r[i]) * radial[i, 1, 1]
    difference = radial_flux(1) - 8radial_flux(2) + 8radial_flux(4) - radial_flux(5)
    expected = T(difference / (12 * grid.r[3] * (BigFloat(grid.R0) + grid.r[3])))
    @test metric_divergence(grid, radial, z, z)[3, 1, 1] ≈ expected rtol = 32eps(T)
    radial[3, 1, 1] = 0
    @test metric_divergence(grid, radial, z, z)[3, 1, 1] ≈ expected rtol = 32eps(T)

    # Subnormal samples divided by a small length give normal derivatives.
    grid = ToroidalGrid(16floatmin(T), 8floatmin(T), n...; T)
    small = 3nextfloat(zero(T))
    for d = 1:3
        field = [I[d] == 3 ? small : zero(T) for I in CartesianIndices(n)]
        components = ntuple(k -> k == d ? field : z, 3)
        h = (grid.dr, grid.dθ, grid.dφ)[d]
        scale = scale_factors(grid, 2, 2)[d]
        slope = BigFloat(small) / (2 * BigFloat(h) * scale)
        @test metric_gradient(grid, field)[d][2, 2, 2] ≈ T(slope) rtol = 4eps(T)
        R(i, j) = BigFloat(grid.R0) + BigFloat(grid.r[i]) * cos(grid.θ[j])
        factor = if d == 1
            2 * BigFloat(grid.r[3]) * R(3, 2) / (BigFloat(grid.r[2]) * R(2, 2))
        elseif d == 2
            R(2, 3) / R(2, 2)
        else
            1
        end
        @test metric_divergence(grid, components...)[2, 2, 2] ≈ T(slope * factor) rtol = 4eps(T)
    end
end

@testset "Invalid grids, points and fields are refused" begin
    g = ToroidalGrid(3, 1, 3, 4, 5)
    a = ones(3, 4, 5)
    shifted = view(ones(4, 4, 5), Base.IdentityUnitRange(2:4), :, :)
    short = deepcopy(g)
    resize!(short.r, 2)
    f = ones(gridsize(short))
    check_inputs(
        "at least three nodes" => () -> metric_gradient(short, f),
        "at least three nodes" => () -> metric_divergence(short, f, f, f),
        "need Nr >= 3" => () -> ToroidalGrid(3, 1, 2, 8, 8),
        "Nθ,Nφ >= 3" => () -> ToroidalGrid(3, 1, 8, 2, 8),
        "need Nr >= 3" => () -> ToroidalGrid(3, 1, 8, 8, big(typemax(Int)) + 1),
        "major radius R0 must be finite" => () -> ToroidalGrid(Inf, 1, 8, 8, 8),
        "minor radius a must be finite" => () -> ToroidalGrid(3, 0, 8, 8, 8),
        "R0 must exceed a" => () -> ToroidalGrid(1, 1, 8, 8, 8),
        "concrete AbstractFloat" => () -> ToroidalGrid(3, 1, 8, 8, 8; T = AbstractFloat),
        "spacings must remain" => () -> ToroidalGrid(3, 1.0f-45, 8, 8, 8; T = Float32),
        "unresolved" => () -> ToroidalGrid(1, 3nextfloat(0.0f0), 3, 4, 5; T = Float32),
        "unresolved" => () -> ToroidalGrid(1, 3nextfloat(0.0), 3, 4, 5),
        "unresolved" => () -> ToroidalGrid(3, 1, 3, 4096, 4; T = Float16),
        "r must be finite" => () -> to_cartesian(g, Inf, 0, 0),
        "θ must be finite" => () -> to_cartesian(g, 0.5, NaN, 0),
        "φ must be finite" => () -> to_cartesian(g, 0.5, 0, Inf),
        "f must be (3, 4, 5)" => () -> metric_gradient(g, ones(3, 4, 4)),
        "f must use one-based axes" => () -> metric_gradient(g, shifted),
        "Ar must be (3, 4, 5)" => () -> metric_divergence(g, ones(2, 4, 5), a, a),
        "Aθ must use one-based axes" => () -> metric_divergence(g, a, shifted, a),
        "Aφ must be (3, 4, 5)" => () -> metric_divergence(g, a, a, ones(3, 5, 5)),
    )
end
