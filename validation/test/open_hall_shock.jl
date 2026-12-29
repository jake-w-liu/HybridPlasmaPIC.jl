module OpenHallShockTests
using Test
include(joinpath(@__DIR__, "..", "41_open_hall_shock", "run.jl"))
include(joinpath(@__DIR__, "..", "45_open_hall_shock_plane", "run.jl"))
include(joinpath(@__DIR__, "..", "45_open_hall_shock_plane", "ensemble.jl"))
include(joinpath(@__DIR__, "..", "..", "benchmark", "open_hall_shock_diffusion.jl"))

# Replay the retained seeds and profiles from a clean checkout. The three
# failed comparisons are part of the reference record.
module ArchivedHallShock
include(joinpath(@__DIR__, "..", "41_open_hall_shock", "run_51974675496", "check.jl"))
end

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
            (HybridPlasmaPIC._shock_zero_flux_diffusion!, narrow),
            (_wide_ideal_faces!, wide),
        )
            B = alternating .+ (1:n) .^ 2
            A = -D * Diagonal(sh.ux) + sh.η * L
            A[end, end] -= sh.τ / H[end]
            rate = HybridPlasmaPIC._bz_rhs!(similar(B), B, sh, stencil)
            @test rate == A * B
            if L === narrow
                # The sum over nodes must equal the negative edge energy.
                @test dot(B .* H, sh.d2) == -sum(abs2, diff(B)) / dx
            end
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

@testset "Case 45 combines three distinct seeds for all five settings" begin
    names = (:base, :mesh, :steps, :markers, :births)
    columns = split("n_i Bx By Bz ux_shock uy uz Pxx Pyy Pzz Pxy Pyz Pzx pe")
    window = -12.0:0.5:12.0
    # These synthetic observations test the reduction independently of the solver.
    # The three offsets sum to zero and their squares sum to 294. A quantity
    # perturbed by offset * d therefore has standard error sqrt(294 / 6) * d = 7d.
    # The offsets are asymmetric, so taking the middle seed gives the wrong mean.
    function observation(job)
        r = findfirst(==(job.name), names) - 1
        offset = (-11, -2, 13)[job.seed]
        noise = offset * (r + 1) / 1024
        profile = [
            k * (16 - window[j]) / 8 + (k + 1) * r / 32 + (k + j) * noise / 4 for
            k in eachindex(columns), j in eachindex(window)
        ]
        return (;
            profile,
            speed = 2 - r / 32 + noise,
            compression = 3 + r / 16 + 2noise,
            overshoot = 1 - 3r / 32 + 3noise,
            resistivity = 1 / 2 + r / 8 + 4noise,
            jumps = [-1, 2, -3, 4] .* ((r + 1) / 256) .+ offset / 64,
            created_energy = -(r + 1) / 128 + offset / 64,
        )
    end
    mktempdir() do dir
        # Mirror the three producers, each with its own plan. Reverse the
        # settings and write seeds out of order before invoking the assembly job.
        settings = (; _OPEN_SHOCK_SETTINGS.hall)
        for seed in (3, 1, 2)
            plan = _open_shock_plan(settings, (; hall = seed:seed))
            for job in reverse(plan)
                _plane_write(dir, job, observation(job), "fixture")
            end
        end
        @test length(readdir(dir)) == 15
        case_dir = normpath(@__DIR__, "..", "45_open_hall_shock_plane", "artifacts")
        @test _plane_output("1") == joinpath(case_dir, "observations")
        @test _plane_output("assemble") == joinpath(case_dir, "ensemble")
        collected = joinpath(dir, "collected")
        status = withenv(
            "GITHUB_SHA" => "fixture",
            "HPIC_PLANE_TASK" => "assemble",
            "HPIC_PLANE_INPUT" => dir,
        ) do
            # Some fixture differences deliberately exceed the original limits.
            open(joinpath(dir, "assembly.log"), "w") do log
                redirect_stdout(log) do
                    _plane_batch(["--artifact-dir", collected])
                end
            end
        end
        @test status == 1
        @test countlines(joinpath(collected, "validation_summary.csv")) == 1 + 69
        runner = case_45_open_hall_shock_plane
        direct = runner(dir; measure = plan -> map(observation, plan))
        @test length(direct) == 69
        id = "45_open_hall_shock_plane"
        for suffix in ("", "_profiles", "_scalars")
            file = "$id$suffix.csv"
            @test read(joinpath(dir, file)) == read(joinpath(collected, file))
        end

        # Check every published row against the analytic fixture. The means,
        # variances and RMS differences are small exact dyadics. Only the final
        # normalization can round, and it uses the same exact operands on both sides.
        table(suffix) = IOBuffer(read(joinpath(collected, "$id$suffix.csv")))
        metrics, scalars, profiles = map(table, ("", "_scalars", "_profiles"))
        @test readline(metrics) == "metric,measured,expected,error_kind,error,tolerance,status"
        @test readline(scalars) == "code,cells,quantity,mean,standard_error"
        @test readline(profiles) == "code,cells,observable,x_from_front_di,mean,standard_error"
        function row(io, fields...)
            @test readline(io) == join(string.(fields), ",")
        end
        function metric(label, measured, expected, gap, limit)
            result = gap <= limit ? "pass" : "fail"
            row(metrics, label, measured, expected, "relative", gap, limit, result)
        end
        laws = (:mass_flux, :magnetic_flux, :momentum_flux, :faraday_flux)
        quantities = (:speed, :compression, :overshoot, :resistivity)
        base = (2.0, 3.0, 1.0, 0.5)
        for (index, name) in enumerate(names)
            r, code = index - 1, "hall_$name"
            # Case 45 doubles the 256 axial cells only in its mesh refinement.
            cells = name === :mesh ? 512 : 256
            # Each seed set straddles zero. The gate takes the magnitude
            # after averaging the signed jump or energy change.
            for (i, law) in enumerate(laws)
                mean = (-1)^i * i * index / 256
                metric("$(code)_$law", mean, 0.0, abs(mean), 0.05)
            end
            energy = -index / 128
            metric("$(code)_created_energy", energy, 0.0, abs(energy), 0.02)
            for (i, quantity) in enumerate(quantities)
                change = (-1)^i * i * r / 32
                mean = base[i] + change
                row(scalars, code, cells, quantity, mean, 7 * index * i / 1024)
                if r > 0 && quantity !== :resistivity
                    metric("$(code)_$quantity", mean, base[i], abs(change) / base[i], 0.05)
                end
            end
            for (k, field) in enumerate(columns), (j, x) in enumerate(window)
                mean = k * (2 - x / 8) + r * (k + 1) / 32
                row(profiles, code, cells, field, x, mean, 7 * index * (k + j) / 4096)
            end
            r == 0 && continue
            # The two end windows are centered at ±11. The jump of the linear
            # profile is 22k/8. Only uy uses its peak magnitude, attained at −12.
            for k in (1, 4, 5, 6, 14, 8, 9, 10)
                field = columns[k]
                scale = field == "uy" ? 7k / 2 : 11k / 4
                gap = (r * (k + 1) / 32) / scale
                limit = field in ("Pxx", "Pyy", "Pzz") ? 0.10 : 0.05
                metric("$(code)_$field", gap, 0.0, gap, limit)
            end
        end
        @test all(eof, (metrics, scalars, profiles))

        plan = _open_shock_plan(settings, (; hall = 1:3))
        runs = map(observation, plan)
        for bad in (runs[2:end], [runs; runs[1:1]])
            @test_throws "incomplete shock campaign" runner(dir; measure = _ -> bad)
        end
        job = first(plan)
        path = _plane_file(dir, job)
        extra = joinpath(dir, "plane-extra.toml")
        cp(path, extra)
        @test_throws "unexpected plane shock" _plane_collect(dir, plan, "fixture")
        rm(extra)
        mv(path, path * ".saved")
        @test_throws "missing or unexpected" _plane_collect(dir, plan, "fixture")
        summary = joinpath(collected, "validation_summary.csv")
        previous = read(summary)
        withenv(
            "GITHUB_SHA" => "fixture",
            "HPIC_PLANE_TASK" => "assemble",
            "HPIC_PLANE_INPUT" => dir,
        ) do
            @test_throws "missing or unexpected" _plane_batch(["--artifact-dir", collected])
        end
        @test read(summary) == previous
        mv(path * ".saved", path)
        @test isequal(_plane_collect(dir, plan, "fixture"), runs)
        published = read(path)
        damaged = observation(job)
        damaged.profile[1] = -1.0
        @test_throws "nonpositive plane shock density" _plane_publish(dir, job, damaged, "fixture")
        @test read(path) == published
        original = TOML.parsefile(path)
        cold = deepcopy(original)
        for column in ("Pxx", "Pyy", "Pzz", "pe")
            index = findfirst(==(column), columns)
            cold["profile"][index] = 0.0
            bad = deepcopy(cold)
            bad["profile"][index] = -eps()
            open(io -> TOML.print(io, bad), path, "w")
            @test_throws "negative plane shock pressure $column" _plane_read(dir, job, "fixture")
        end
        shear = findfirst(==("Pxy"), columns)
        cold["profile"][shear] = -0.5
        open(io -> TOML.print(io, cold), path, "w")
        @test _plane_read(dir, job, "fixture").profile[shear] == -0.5
        for (message, damage!) in (
            ("input mismatch", d -> (d["input"]["julia"] = "different")),
            ("input mismatch", d -> (d["input"]["seed"] += 1)),
            ("input mismatch", d -> (d["input"]["seed"] = Float64(job.seed))),
            ("input mismatch", d -> (d["input"]["cells"] = Float64.(d["input"]["cells"]))),
            ("input mismatch", d -> (d["input"]["births"] += 1)),
            (KeyError, d -> delete!(d, "speed")),
            ("unexpected plane shock field", d -> (d["extra"] = 0.0)),
            ("incomplete", d -> (d["speed"] = true)),
            ("incomplete", d -> (d["created_energy"] = 0)),
            ("incomplete", d -> (d["jumps"] = fill(false, length(d["jumps"])))),
            ("incomplete", d -> pop!(d["profile"])),
            ("nonpositive plane shock density", d -> (d["profile"][1] = 0.0)),
            ("nonpositive plane shock density", d -> (d["profile"][1] = -1.0)),
            ("incomplete", d -> push!(d["jumps"], 0.0)),
            ("nonfinite", d -> (d["profile"][1] = Inf)),
            ("nonfinite", d -> (d["created_energy"] = NaN)),
        )
            data = deepcopy(original)
            damage!(data)
            open(io -> TOML.print(io, data), path, "w")
            @test_throws message _plane_read(dir, job, "fixture")
        end
    end
end

@testset "A coarse run completes every check" begin
    # Far too coarse and noisy for the limits, so only the form of the result is tested.
    resistive = (cells = (96, 1), markers = 20, births = 20, steps = 25)
    # The finer mesh has half as many markers in each cell, and none of its cells may be empty.
    hall = (cells = (64, 4), markers = 12, births = 12, steps = 25)
    # Five runs have four flux checks and an energy check. Each refinement adds eleven differences.
    # The two separate-model boundary conditions each add eleven differences.
    # The fine open Hall run also checks the resistivity.
    for (id, runner, settings, seeds, count) in (
        ("41_open_hall_shock", case_41_open_hall_shock, (; resistive), (; resistive = 1:2), 92),
        ("45_open_hall_shock_plane", case_45_open_hall_shock_plane, (; hall), (; hall = 1:1), 69),
    )
        mktempdir() do dir
            checks = if id == "45_open_hall_shock_plane"
                # Save each real run as it completes and collect in plan order.
                function record(plan)
                    save(job, result) = _plane_publish(dir, job, result, "test")
                    return _open_shock_runs(plan; record = save)
                end
                direct = runner(dir; settings, seeds, measure = record)
                replay(plan) = _plane_collect(dir, plan, "test")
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
                result = runner(dir; settings, seeds)
                original = filter(r -> startswith(r.metric, "between_models_"), result)
                extra = filter(r -> startswith(r.metric, "zero_flux_"), result)
                @test length(original) == length(extra) == 11
                @test all(r -> occursin("different resistive", r.reference), original)
                @test all(r -> occursin("zero exterior resistive", r.reference), extra)
                @test [r.tolerance for r in original] == [r.tolerance for r in extra]
                @test any(a.error != b.error for (a, b) in zip(original, extra))
                result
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
