module ToroidalAnnulusWallsTests
using Test
include(joinpath(@__DIR__, "..", "44_toroidal_annulus_walls", "run.jl"))

@testset "The polynomial interpolation of the reference" begin
    # The tabulated rule with five nodes.
    nodes, weights, D = _lobatto_rule(5)
    @test nodes ≈ [-1, -sqrt(3 / 7), 0, sqrt(3 / 7), 1] atol = 1e-15
    @test weights ≈ [1 / 10, 49 / 90, 32 / 45, 49 / 90, 1 / 10] rtol = 1e-14
    @test D * nodes .^ 4 ≈ 4 .* nodes .^ 3 atol = 1e-13
    @test weights .* D + (weights .* D)' ≈ Diagonal([-1, 0, 0, 0, 1]) atol = 1e-14
end

@testset "The waves agree with a separate program" begin
    # A Python program gave these values in the directions of R, ϕ and Z at one node.
    for (mode, section, velocity, field) in (
        (
            0,
            _ANNULUS_CIRCLE,
            [-0.358479848222, 0.692700517867, -0.742341100288],
            [0, -0.237574641331, 0],
        ),
        (
            1,
            _ANNULUS_SHAPE,
            [-0.294042911446, 0.692700517867, 0.075172896560],
            [0.062418384586im, -0.619400771921, 0.036410893174im],
        ),
    )
        wave = _annulus_wave(mode, section)
        reference = _annulus_wave_reference(wave, (9, 13))
        (; r, θ, values) = reference
        @test values[4, 3, :] ≈ [velocity; field] atol = 1e-10
        turned = real.(cis(0.3mode) .* values[4, 3, :])
        @test [_annulus_wave_at(reference, r[4], θ[3], 0.3)...] ≈ turned atol = 1e-13
        # Nothing passes through the walls, so the energy of the start remains.
        points = [_annulus_section(section, wave.R0, a, b) for a in r, b in θ]
        volume = [p.R * (p.Rr * p.Zθ - p.Rθ * p.Zr) for p in points] .* _lobatto_rule(9)[2]
        energy(a) = sum(volume .* sum(abs2, a; dims = 3))
        opening = stack([_annulus_start(wave, a, b)[c] for a in r, b in θ] for c = 1:3)
        @test energy(values) ≈ energy(opening) rtol = 1e-11
    end
end

@testset "The markers start with the wave" begin
    wave = (; _annulus_wave(1, _ANNULUS_SHAPE)..., duration = 0.0)
    reference = _annulus_wave_reference(wave, (13, 13))
    run = _annulus_wave_run((cells = (5, 7, 5), per_cell = (2, 2, 2), steps = 0), reference)
    @test run.velocity < 1e-9
    @test run.energy == 0
end

@testset "Resolved shares of a rotating shaped gas" begin
    gas = _ANNULUS_GAS
    fine = _annulus_gas_shares(gas, gas.edges)
    # Independent integration in the original (r,θ) variables splitting at each bin.
    target = [
        0.0562069034588992,
        0.0573490317950214,
        0.0612402264503794,
        0.0805429229711692,
        0.1267225144844172,
        0.6179384008401135,
    ]
    @test fine ≈ target atol = 1e-12
    @test _annulus_gas_shares(gas, gas.edges; panels = 1024) ≈ fine atol = 1e-12
    @test _annulus_gas_shares((; gas..., angular_velocity = -0.5), gas.edges) == fine
    @test_throws ErrorException _annulus_gas_shares(gas, (2.0, 3.0, 4.0))
    @test_throws ArgumentError _annulus_gas_shares(gas, gas.edges; panels = 3)
end

@testset "The shares of a gas at rest are those of the volume" begin
    circle = (; _ANNULUS_GAS..., section = _ANNULUS_CIRCLE, angular_velocity = 0.0)
    (; R0, r_inner, r_outer) = circle
    # The outer half of a torus is larger by the first moment of a half disc.
    outer = 1 / 2 + 2 * (r_outer^3 - r_inner^3) / (3π * R0 * (r_outer^2 - r_inner^2))
    @test _annulus_gas_shares(circle, (2.0, R0, 4.0)) ≈ [1 - outer, outer] rtol = 1e-5
    # The markers of a uniform gas have these shares, and twice the temperature of the walls. The
    # walls hardly turn here. The markers start on a lattice, which needs many columns in θ to
    # resolve the ranges of R.
    slow = (; angular_velocity = 2.0^-10, step = 2.0^-10, settling = 0, samples = 1)
    gas = (; _ANNULUS_GAS..., slow..., per_cell = (4, 16, 1))
    result = _annulus_gas_run(gas)
    @test result.shares ≈ _annulus_gas_shares(gas, gas.edges) rtol = 0.05
    @test sum(result.shares .* result.temperatures) ≈ 2 rtol = 0.03
    @test result.field == 0
end

@testset "The four annulus jobs retain all comparisons" begin
    names = (:ring, :circle, :shaped, :gas)
    @test _annulus_parts("") == names
    @test_throws ArgumentError _annulus_case("unknown")
    # Two meshes still exercise the order and both refinements of the second mesh.
    meshes = ((3, 5, 3), (4, 5, 3))
    waves = map(_ANNULUS_WAVES) do study
        wave = (; study.wave..., duration = 1 / 64)
        (; study..., wave, meshes)
    end
    # A short step keeps the quiet load in its initial cells.
    gas = (;
        _ANNULUS_GAS...,
        cells = first(meshes),
        per_cell = (2, 2, 2),
        step = 2.0^-10,
        settling = 0,
        samples = 1,
    )
    options = (; waves, gas, resolutions = ((4, 5), (5, 7)))
    mktempdir() do directory
        results = case_44_toroidal_annulus_walls(directory; options...)
        # Ten checks per wave and three per gas bin plus the zero-field check.
        @test length(results) == 3 * 10 + 6 * 3 + 1
        combined = String[]
        file = "44_toroidal_annulus_walls.csv"
        for name in names
            part = joinpath(directory, string(name))
            parts = _annulus_parts(string(name))
            case_44_toroidal_annulus_walls(part; options..., parts)
            append!(combined, readlines(joinpath(part, file))[2:end])
            expected = name === :gas ? 1 : length(meshes) + 2
            @test countlines(joinpath(part, "44_toroidal_annulus_walls_runs.csv")) == 1 + expected
        end
        @test combined == readlines(joinpath(directory, file))[2:end]
    end
end
end
