# The electrostatic potential of charges in a solid torus with a conducting wall.
using HybridPlasmaPIC, LinearAlgebra, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../models/support/toroidal_solid.jl")

@testset "The potential satisfies the law of Gauss at every vertex" begin
    mesh = disk((2, 5))
    t = toroidal_solid_topology(mesh)
    charge, potential = randn(Xoshiro(1), length(t.meridian)), zeros(length(t.meridian))
    epsilon, wall = 3 / 4, 5
    options = (; permittivity = epsilon, wall_potential = wall, rtol = 1e-13)
    r = toroidal_solid_poisson!(potential, mesh, charge; options...)
    flux, energy = zeros(length(charge)), 0.0
    for (k, nodes) in enumerate(t.triangles)
        gradient, volume = functions_at(t, k, POINTS[1]).gradient, triangle_volume(t, k)
        field = mixture(map(i -> potential[i], nodes), gradient)
        for (i, g) in zip(nodes, gradient)
            flux[i] += epsilon * volume * along(field, g)
        end
        energy += epsilon * volume * along(field, field) / 2
    end
    # The wall takes up the flux that the charge does not explain.
    reaction = [zeros(length(t.free)); Float64.(r.wall_reaction)]
    @test maximum(abs, flux .- charge .- reaction) <= 1e-12
    @test all(==(wall), potential[t.wall])
    @test Float64(r.energy) ≈ energy rtol = 1e-12
    @test Float64(r.total_charge) ≈ sum(charge) atol = 1e-14
    @test r.residual <= r.tolerance == H._exact_rational(1e-13) * maximum(abs, big.(charge[t.free]))
    @test abs(r.charge_balance_defect) <= length(t.free) * r.tolerance
    @test abs(r.source_pairing_defect) <= 1e-12
    # Without charge the wall sets the potential.
    toroidal_solid_poisson!(potential, mesh, zero(charge); wall_potential = wall, atol = 1)
    @test all(==(wall), potential)
end

@testset "The product with the stiffness matrix is rounded once, $T" for T in (Float32, Float64)
    mesh = disk((2, 5), T)
    A = H._TSMPoissonOperator(mesh)
    n = size(A, 1)
    x = randn(Xoshiro(2), T, n)
    exact = H._tsm_stiffness!(zeros(Rational{BigInt}, n), mesh, H._exact_rational.(x))
    @test mul!(similar(x), A, x) == T.(exact ./ mesh._operator_scale)
end

# phi = 1 - x^2 - z^2 solves -div(grad(phi)) = 4 + 2x/R and vanishes at the wall vertices. The
# field energy in the round torus is 6*pi^2.
function manufactured(counts, T)
    mesh = disk(counts, T)
    t = toroidal_solid_topology(mesh)
    charge = [(4 + 2x / (3 + x)) * v for ((x, z), v) in zip(t.meridian, t.volume)]
    potential = zeros(T, length(charge))
    r = toroidal_solid_poisson!(potential, mesh, charge)
    exact = [Float64(1 - x^2 - z^2) for (x, z) in t.meridian]
    return maximum(abs, (potential.-exact)[t.free]), 1 - Float64(r.energy) / (6pi^2)
end

@testset "The solution converges with the second order in $T" for T in (Float32, Float64)
    coarse, fine = manufactured((3, 12), T), manufactured((6, 24), T)
    # An independent port gives the errors 0.0429 and 0.0107, and 0.1244 and 0.0326.
    @test all(fine .< (0.011, 0.033))
    @test all(log2.(coarse ./ fine) .> 1.9)
end

@testset "Refused input leaves the potential unchanged" begin
    potential, charge = fill(7.0, 7), Float64.(1:7)
    solve(; charge = charge, options...) =
        toroidal_solid_poisson!(potential, BOX, charge; options...)
    refused(message; options...) = message => () -> solve(; options...)
    check_inputs(
        refused("must match the vertex count"; charge = ones(6)),
        refused("storage must be independent"; charge = potential),
        refused("integrated charge must be finite"; charge = fill(NaN, 7)),
        refused("permittivity must be positive"; permittivity = 0),
        refused("wall potential must be a finite real"; wall_potential = Inf),
        refused("requires a positive residual tolerance"; rtol = 0),
        refused("requires a positive residual tolerance"; rtol = 1),
        refused("iterations must be a positive integer"; maxiter = -1),
        refused("original free-row residual gate"; rtol = 1e-12, maxiter = 1),
    )
    @test all(==(7), potential)
end
