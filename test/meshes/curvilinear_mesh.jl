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

@testset "Invalid grids, points and fields are refused" begin
    g = ToroidalGrid(3, 1, 3, 4, 5)
    a = ones(3, 4, 5)
    shifted = view(ones(4, 4, 5), Base.IdentityUnitRange(2:4), :, :)
    check_inputs(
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
