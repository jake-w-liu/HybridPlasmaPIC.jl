module OpenHallShockTests
using Test
include(joinpath(@__DIR__, "..", "41_open_hall_shock", "run.jl"))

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
    return history, [s.raw[4, :] .^ 2 ./ 2 for s in history], v .* times
end

@testset "The jump conditions of a front" begin
    for v in (1.5, 2.0)
        history, stresses, fronts = shocked_history(v)
        @test maximum(abs, _open_shock_jumps(history, stresses, fronts, v)) <= 1e-13
        # Another speed breaks the first two laws: the shocked plasma is at rest there.
        mass, flux, _ = _open_shock_jumps(history, stresses, fronts, 1.1v)
        @test [mass, flux] ≈ fill(1.1 * (4 + v) / (4 + 1.1v) - 1, 2) rtol = 1e-12
        # Another pressure breaks only the last one.
        history, stresses, fronts = shocked_history(v; pressure_error = 1.0)
        jumps = _open_shock_jumps(history, stresses, fronts, v)
        @test maximum(abs, jumps[1:2]) <= 1e-13
        @test jumps[3] ≈ 1 / ((4 + v)^2 + 3 / 2) rtol = 1e-10
    end
end

@testset "Each refinement doubles one part of a setting" begin
    setting = (cells = (6, 1), markers = 3, births = 3, steps = 5)
    refined = _open_shock_refinements(setting)
    @test refined.base == setting
    @test refined.mesh == (; setting..., cells = (12, 1))
    @test refined.steps == (; setting..., steps = 10)
    @test refined.markers == (; setting..., markers = 6, births = 6)
    @test refined.births == (; setting..., births = 6)
    @test _open_shock_refinements((; setting..., cells = (6, 4))).mesh.cells == (12, 8)
end

@testset "A coarse run completes every check" begin
    # Far too coarse and noisy for the limits, so only the form of the result is tested.
    settings = (
        resistive = (cells = (96, 1), markers = 20, births = 20, steps = 25),
        hall = (cells = (64, 4), markers = 6, births = 6, steps = 25),
    )
    mktempdir() do dir
        checks = case_41_open_hall_shock(dir; settings, seeds = (resistive = 1:2, hall = 1:1))
        # Each kind has five runs with four laws, and four refinements with eleven differences.
        # The separate model adds eleven differences and the resistivity.
        @test length(checks) == 2 * (5 * 4 + 4 * 11) + 12
        @test allunique(check.metric for check in checks)
        @test all(check -> isfinite(check.error), checks)
        files = map(part -> "41_open_hall_shock$(part).csv", ("", "_profiles", "_scalars"))
        @test all(isfile(joinpath(dir, name)) for name in files)
    end
end
end
