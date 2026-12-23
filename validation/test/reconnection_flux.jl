module ReconnectionFluxTests
using FFTW, HybridPlasmaPIC, Test
include(joinpath(@__DIR__, "..", "32_magnetic_reconnection", "flux_law.jl"))

@testset "Flux, current and field at the X and O points" begin
    # A = sin(q(y - s)) (δ cos(k(x - r)) - 1) has its valley at y = s + Ly/4, the X point at x = r
    # and the O point half a wave away. Every field is an eigenfunction, so the differences follow.
    n, (Lx, Ly), δ = (16, 32), (4.0, 7.0), 0.3
    k, q, r, s = 2pi / Lx, 2pi / Ly, 0.37, 0.13
    grid(f) = [f((i - 1) * Lx / n[1], (j - 1) * Ly / n[2]) for i = 1:n[1], j = 1:n[2]]
    Bx = grid((x, y) -> q * cos(q * (y - s)) * (δ * cos(k * (x - r)) - 1))
    By = grid((x, y) -> k * δ * sin(q * (y - s)) * sin(k * (x - r)))
    A = grid((x, y) -> sin(q * (y - s)) * (δ * cos(k * (x - r)) - 1))
    mesh = _FluxMesh(n, (Lx, Ly))
    wave = grid((x, y) -> cos(k * x) * sin(2q * y))
    @test _flux_laplacian(mesh, wave) ≈ -(k^2 + 4q^2) * wave
    points = _flux_points(mesh, Bx, By, 3A)
    @test points.flux ≈ 2δ rtol = 1e-4
    # The current is -∇²A. Slopes over one fine cell leave errors below 0.3 percent.
    @test points.current ≈ 2δ * (k^2 + q^2) rtol = 3e-3
    @test points.electric ≈ 6δ rtol = 3e-3
    @test points.laplacian ≈ -6δ * (k^2 + q^2) rtol = 3e-3
    @test points.j_laplacian ≈ -2δ * (k^2 + q^2)^2 rtol = 3e-3
end

@testset "The law and the laws that miss a term" begin
    row(flux, terms...) = (; flux, NamedTuple{_FLUX_TERMS}(terms)...)
    # The change is -3 at last, and the terms add up to -2.75.
    errors = _flux_errors([row(1.0, 0.0, 0.0, 0.0), row(-2.0, -4.0, 0.5, 0.75)])
    @test errors.law == 0.25
    @test errors.without == (; resistive = 4.25, hyperresistive = 0.25, inertial = 0.5)
end

@testset "A few steps of a resistive sheet" begin
    p = merge(
        first(_flux_profiles()),
        (;
            cells = (16, 32),
            particles_per_cell = 16,
            eta = 0.05,
            eta_h = 1e-4,
            duration = 0.1,
            dt = 0.05,
        ),
    )
    history = _flux_history(p)
    opening = first(history.rows)
    # The seed 0.1 cos(kx) sech² puts twice its height between the points. The coarse cells
    # resolve the sheet to a few percent.
    @test opening.flux ≈ 0.2 rtol = 0.05
    @test [row.time for row in history.rows] ≈ [0.0, 0.05, 0.1]
    @test last(history.rows).inertial == 0
    currents = [row.current for row in history.rows]
    @test last(history.rows).resistive ≈ -0.05^2 * (currents[1] / 2 + currents[2] + currents[3] / 2)
    bends = [row.j_laplacian for row in history.rows]
    @test last(history.rows).hyperresistive ≈ 5e-6 * (bends[1] / 2 + bends[2] + bends[3] / 2)
    @test last(history.rows).ohmic > 0
    @test last(history.rows).power_ratio != 1
end
end # module
