# Rotating plasmas in electrostatic equilibrium in the solid torus.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../models/support/toroidal_solid.jl")

const LAWS = (
    (q = 1, m = 1, temperature = 0.3, reference_density = 1, angular_velocity = 0.1),
    (q = -1, m = 0.1, temperature = 0.2, reference_density = 1, angular_velocity = 0),
)

@testset "Each population follows its Maxwell-Boltzmann law" begin
    mesh = disk((2, 6))
    t = toroidal_solid_topology(mesh)
    seed = toroidal_solid_rotating_equilibrium(mesh, LAWS; toroidal_samples = 2, permittivity = 2)
    cells, tolerance = length(t.triangles), 64eps()
    for (p, law) in zip(seed.species, LAWS), (s, turn) in enumerate((1 / 4, 3 / 4)), k = 1:cells
        # The 27 markers of a point carry the moments of the Maxwellian.
        rows = 27 * ((s - 1) * cells + k - 1) .+ (1:27)
        point = ntuple(d -> only(unique(p.x[d][rows])), 3)
        @test point[3] == turn
        R, w, thermal = 3 + point[1], p.weight[rows], law.temperature / law.m
        phi = toroidal_solid_gather(mesh, seed.potential, point)
        exponent = law.m * law.angular_velocity^2 * (R^2 - 9) / 2 - law.q * phi
        volume = functions_at(t, k, POINTS[1]).volume
        @test sum(w) ≈ volume / 2 * exp(Float64(exponent / law.temperature)) rtol = tolerance
        # At a quarter turn the toroidal direction is -x, and at three quarters it is x.
        drift = (turn < 1 / 2 ? -1 : 1) * law.angular_velocity * R
        for (d, bulk) in enumerate((drift, 0, 0))
            v = p.v[d][rows]
            @test sum(w .* v) / sum(w) ≈ bulk atol = tolerance * sqrt(thermal)
            @test sum(w .* (v .- bulk) .^ 2) / sum(w) ≈ thermal rtol = tolerance
        end
    end
    # The potential belongs to the charge of these markers.
    @test seed.charge == toroidal_solid_charge(mesh, seed.species)
    solved = zero(seed.potential)
    toroidal_solid_poisson!(solved, mesh, seed.charge; permittivity = 2)
    @test maximum(abs, seed.potential) > 1e-3
    @test maximum(abs, seed.potential .- solved) <= 1e-6 * maximum(abs, solved)
end

@testset "Refused laws and options" begin
    change(; new...) = [merge(LAWS[1], (; new...)), LAWS[2]]
    refused(message, laws = LAWS; options...) =
        message => () -> toroidal_solid_rotating_equilibrium(BOX, laws; options...)
    check_inputs(
        refused("requires ordered population laws", ()),
        refused("requires q, m, temperature", [(q = 1, m = 1)]),
        refused("mass must be positive", change(; m = 0)),
        refused("temperature must be positive", change(; temperature = -1)),
        refused("reference density must be positive", change(; reference_density = 0)),
        refused("thermal speed is outside", change(; temperature = 1e308, m = 1e-320)),
        refused("opening weights are outside", change(; angular_velocity = 100)),
        refused("toroidal samples must be a positive integer"; toroidal_samples = 0),
        refused("Newton iterations must be a positive integer"; maxiter = 0),
        refused("permittivity must be positive"; permittivity = 0),
        refused("requires a positive residual tolerance"; rtol = 0),
        refused("within maxiter"; maxiter = 1),
        refused("stalled at the represented potential precision"; rtol = 0, atol = 1e-300),
    )
end
