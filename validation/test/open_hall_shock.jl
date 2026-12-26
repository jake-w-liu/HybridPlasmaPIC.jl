module OpenHallShockTests
using Test
include(joinpath(@__DIR__, "..", "41_open_hall_shock", "run.jl"))
include(joinpath(@__DIR__, "..", "45_open_hall_shock_plane", "run.jl"))
include(joinpath(@__DIR__, "..", "45_open_hall_shock_plane", "ensemble.jl"))
include(joinpath(@__DIR__, "..", "..", "benchmark", "open_hall_shock_diffusion.jl"))

@testset "Resistive flux at the two faces of case 41" begin
    for n in (3, 7, 8)
        # Use dyadic numbers to check the rates and total flux without a rounding allowance.
        dx = 1 / 2
        sh = PerpShock(n, (n - 1) * dx; η = 0.5, τ = 0.25, B0 = 0.0)
        sh.ux .= (1:n) ./ 8
        H = fill(dx, n)
        H[[1, end]] ./= 2
        D = zeros(n, n)
        for i = 1:n
            a, b = max(1, i - 1), min(n, i + 1)
            D[i, [a, b]] .= (-1, 1) ./ ((b - a) * dx)
        end
        # The narrow flux is a first difference between neighbours. The wide flux uses
        # the interior rows of D and their negative adjoint in the volume norm.
        G = diff(Matrix{Float64}(I, n, n); dims = 1) ./ dx
        narrow = -dx * (G' * G) ./ H
        original = copy(narrow)
        original[[1, end], :] .= 0
        interior = D[2:end-1, :]
        wide = -dx * (interior' * interior) ./ H
        alternating = (-1.0) .^ (1:n)
        @test all(iszero, wide * alternating)
        @test dot(alternating .* H, narrow * alternating) < 0
        for (stencil, L) in (
            (HybridPlasmaPIC._shock_diffusion!, original),
            (_narrow_ideal_faces!, narrow),
            (_wide_ideal_faces!, wide),
        )
            B = alternating .+ (1:n) .^ 2
            A = -D * Diagonal(sh.ux) + sh.η * L
            A[end, end] -= sh.τ / H[end]
            rate = HybridPlasmaPIC._bz_rhs!(similar(B), B, sh, stencil)
            @test rate == A * B
            boundary = sh.ux[1] * B[1] - sh.ux[end] * B[end] - sh.τ * B[end]
            slope_change = (B[end] - B[end-1] - B[2] + B[1]) / dx
            @test dot(H, rate) == boundary + (L === original ? sh.η * slope_change : 0.0)
            # The same stencil must be used at every RK stage. For fixed flow the step
            # is the fourth-degree Taylor polynomial of the matrix exponential.
            h = 1 / 64
            sh.Bz .= B
            HybridPlasmaPIC._rk4_bz!(sh, h, stencil)
            @test sh.Bz ≈ sum((h * A)^k * B / factorial(k) for k = 0:4) rtol = 1e-14
        end
    end
end

@testset "Archived ensembles and fixed normalization of the diffusion controls" begin
    (; hall, original) = _diffusion_archive()
    gaps = _diffusion_gaps(hall, original, original)
    # The three failed metrics of job 160382990272, from 41_open_hall_shock.csv.
    @test gaps.n_i ≈ 0.0775281901435627 rtol = 1e-14
    @test gaps.pe ≈ 0.07752819014356267 rtol = 1e-14
    @test gaps.Bz ≈ 0.06670125750070162 rtol = 1e-14
    # Swapping the measurements must leave every gap unchanged on the frozen scale.
    @test _diffusion_gaps(original, hall, original) == gaps
    @test all(iszero, _diffusion_gaps(hall, hall, original))
end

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
            checks = if id == "45_open_hall_shock_plane"
                # Save and collect the real five runs in different orders.
                function record(plan)
                    results = _open_shock_runs(plan)
                    for k in reverse(eachindex(plan))
                        _plane_write(dir, plan[k], results[k], "test")
                    end
                    return results
                end
                direct = runner(dir; settings, seeds, measure = record)
                replay(plan) = [_plane_read(dir, job, "test") for job in plan]
                collected = joinpath(dir, "collected")
                runner(collected; settings, seeds, measure = replay)
                for suffix in ("", "_profiles", "_scalars")
                    filename = "$id$suffix.csv"
                    @test read(joinpath(dir, filename)) == read(joinpath(collected, filename))
                end
                job = first(_open_shock_plan(settings, seeds))
                @test_throws "input mismatch" _plane_read(dir, job, "different")
                path = _plane_file(dir, job)
                data = TOML.parsefile(path)
                pop!(data["jumps"])
                open(io -> TOML.print(io, data), path, "w")
                @test_throws "incomplete" _plane_read(dir, job, "test")
                direct
            else
                runner(dir; settings, seeds)
            end
            @test length(checks) == count
            @test allunique(check.metric for check in checks)
            @test all(check -> isfinite(check.error), checks)
            files = map(part -> "$id$part.csv", ("", "_profiles", "_scalars"))
            @test all(isfile(joinpath(dir, name)) for name in files)
        end
    end
end
end
