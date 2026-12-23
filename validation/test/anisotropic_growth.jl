module AnisotropicGrowthTests
using HybridPlasmaPIC, LinearAlgebra, Test
include(joinpath(@__DIR__, "..", "mode_history.jl"))
include(joinpath(@__DIR__, "..", "anisotropic_growth.jl"))

# Roots of the same equation written with the plasma dispersion function, found with mpmath 1.3 at
# 30 digits: w + k^2 + 1 - Z(z)/(k s) - R (1 + z Z(z)) = 0 with s = sqrt(2) vpar, z = (w - 1)/(k s).
@testset "Growing waves of a bi-Maxwellian" begin
    for (vpar, vperp, k, root) in (
        (1.5, 0.3, 0.3, -0.2602740423152524 + 0.2573045101194267im),
        (1.5, 0.3, 0.9, -1.344128173825371 + 0.2102112602858534im),
        (0.4, 1.3, 0.5, 0.7102587506802315 + 0.342683568113004im),
        (0.4, 1.3, 1.4, 0.8931065146871788 + 0.5316372850081757im),
    )
        @test _anisotropic_reference(k, vpar, vperp).omega ≈ root rtol = 1e-10
    end
    # Equal temperatures feed no wave.
    @test_throws "no growing wave" _anisotropic_reference(0.5, 1.0, 1.0)
    # Double-adiabatic pressure: w^2 + k^2 w = k^2 (1 - Tpar + Tperp).
    @test _anisotropic_reference(0.5, 1.5, 0.3).fluid_rate ≈ sqrt(0.25 * 1.16 - 0.5^4 / 4)
    @test _anisotropic_reference(0.5, 0.4, 1.3).fluid_rate == 0
end

@testset "The loaded ions have the two temperatures and no noise" begin
    grid = FourierGrid((8,), (5.0,))
    ps = _anisotropic_particles(grid, 1.5, 0.3, 2, 8)
    average(f) = sum(f.(ps.v...) .* ps.weight) / 5
    @test sum(ps.weight) ≈ 5
    @test average((x, y, z) -> x^2) ≈ 1.5^2 rtol = 1e-6
    @test average((x, y, z) -> y^2) ≈ 0.3^2 rtol = 1e-12
    @test average((x, y, z) -> z^2) ≈ 0.3^2 rtol = 1e-12
    @test abs(average((x, y, z) -> x)) < 1e-14
    density = zeros(8)
    deposit_scalar!(density, ps, ps.weight ./ grid.dx[1], grid, CIC())
    @test density ≈ ones(8) rtol = 1e-13
end

@testset "A short run grows at the kinetic rate" begin
    wave = ("cyclotron", 0.4, 1.3, 1.4, 14.0)
    p = first(_anisotropic_profiles((wave,); refined = "none"))
    coarse = merge(p, (; cells = 16, beams_per_width = 8, dt = 0.04))
    history = _anisotropic_history(coarse)
    reference = _anisotropic_reference(1.4, 0.4, 1.3)
    fit = _fit_mode_history(history.samples[(end-125):end], 0.04)
    # Sixteen cells and this step leave an error of a few percent, far less than the difference
    # between the kinetic rate and the fluid rate of zero.
    @test fit.gamma ≈ imag(reference.omega) rtol = 0.05
    @test fit.omega ≈ real(reference.omega) rtol = 0.05
    @test history.response ≈ reference.response rtol = 0.05
    @test_throws "back into phase" _anisotropic_history(merge(coarse, (; beams_per_width = 1)))
    @test length(_anisotropic_profiles((wave,); refined = "cyclotron")) == 6
end
end # module
