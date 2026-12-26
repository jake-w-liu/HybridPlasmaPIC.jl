module OpenHallShockTests
using Test
include(joinpath(@__DIR__, "..", "41_open_hall_shock", "run.jl"))
include(joinpath(@__DIR__, "..", "45_open_hall_shock_plane", "run.jl"))

# A uniform shocked state behind a front with the speed v. Mass and magnetic flux give the
# compression (4 + v)/v, and the momentum gives the pressure P behind the front.
function shocked_history(v; pressure_error = 0.0)
    X, inflow = (4 + v) / v, 4 + v
    P = inflow^2 + 1 + 1 / 2 - X * v^2 - X^2 / 2
    x, times = collect(0:0.25:50), 12.0:20.0
    history = map(times) do time
        front, raw = v * time, zeros(_SHOCK_PROFILE_LENGTH, length(x))
        for i in eachindex(x)
            n, ux, thermal = x[i] < front ? (X, 0.0, P + pressure_error) : (1.0, -4.0, 1.0)
            # Half of the pressure belongs to the electrons.
            raw[[1, 4, 5, 8, 14], i] .= (n, n, n * ux, n * ux^2 + thermal / 2, thermal / 2)
        end
        _ShockProfileSnapshot(time, x, raw)
    end
    stresses = [s.raw[4, :] .^ 2 ./ 2 for s in history]
    # Here Bz = n, so the ideal transverse field ux Bz is the momentum density.
    return history, stresses, [s.raw[5, :] for s in history], v .* times
end

@testset "The jump conditions of a front" begin
    for v in (1.5, 2.0)
        history, stresses, electric, fronts = shocked_history(v)
        @test maximum(abs, _open_shock_jumps(history, stresses, electric, fronts, v)) <= 1e-13
        # Another speed changes the mass flux and both estimates of the magnetic flux.
        jumps = _open_shock_jumps(history, stresses, electric, fronts, 1.1v)
        @test jumps[[1, 2, 4]] ≈ fill(1.1 * (4 + v) / (4 + 1.1v) - 1, 3) rtol = 1e-12
        # A nonideal electric field changes the Faraday flux alone.
        foreach(ey -> ey .+= 1, electric)
        jumps = _open_shock_jumps(history, stresses, electric, fronts, v)
        @test maximum(abs, jumps[1:3]) <= 1e-13
        @test jumps[4] ≈ -1 / (4 + v) rtol = 1e-12
        # Another pressure changes the momentum flux alone.
        history, stresses, electric, fronts = shocked_history(v; pressure_error = 1.0)
        jumps = _open_shock_jumps(history, stresses, electric, fronts, v)
        @test maximum(abs, jumps[[1, 2, 4]]) <= 1e-13
        @test jumps[3] ≈ 1 / ((4 + v)^2 + 3 / 2) rtol = 1e-10
    end
end

@testset "Mesh, timestep, marker and birth refinements" begin
    setting = (cells = (6, 1), markers = 3, births = 3, steps = 5)
    refined = _open_shock_refinements(setting)
    @test refined.base == setting
    @test refined.mesh == (cells = (12, 1), markers = 6, births = 6, steps = 10)
    @test refined.steps == (; setting..., steps = 10)
    @test refined.markers == (; setting..., markers = 6, births = 6)
    @test refined.births == (; setting..., births = 6)
    # In a plane four fine cells with half of the markers replace a coarse one.
    plane = (cells = (6, 4), markers = 4, births = 2, steps = 5)
    fine = (cells = (12, 8), markers = 2, births = 1, steps = 10)
    @test _open_shock_refinements(plane).mesh == fine
    @test _open_shock_refinements((; plane..., markers = 3, births = 1)).mesh == fine
end

@testset "A coarse run completes every check" begin
    # Far too coarse and noisy for the limits, so only the form of the result is tested.
    resistive = (cells = (96, 1), markers = 20, births = 20, steps = 25)
    # The finer mesh has half as many markers in each cell, and none of its cells may be empty.
    hall = (cells = (64, 4), markers = 12, births = 12, steps = 25)
    # Five runs have four flux checks and an energy check. Each refinement adds eleven differences.
    # The separate model adds eleven differences and the resistivity.
    for (id, runner, settings, seeds, count) in (
        ("41_open_hall_shock", case_41_open_hall_shock, (; resistive), (; resistive = 1:2), 81),
        ("45_open_hall_shock_plane", case_45_open_hall_shock_plane, (; hall), (; hall = 1:1), 69),
    )
        mktempdir() do dir
            checks = runner(dir; settings, seeds)
            @test length(checks) == count
            @test allunique(check.metric for check in checks)
            @test all(check -> isfinite(check.error), checks)
            files = map(part -> "$id$part.csv", ("", "_profiles", "_scalars"))
            @test all(isfile(joinpath(dir, name)) for name in files)
        end
    end
end
end
