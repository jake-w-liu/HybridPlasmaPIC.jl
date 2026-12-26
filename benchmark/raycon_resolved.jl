# julia --startup-file=no --threads=1 --project=. benchmark/raycon_resolved.jl
# Then run with "write PATH" and "read PATH" in separate processes.
include("raycon_history.jl")

# Use the independent SI ray, bisect both wall hits, then integrate each
# species against the nodal hat functions on a very fine, fixed sigma grid.
# No chord cuts, cubic fits or production shape and volume helpers.
function reference_map(m, steps, correction; fault = :none)
    nt = 2m + 1
    maps = ntuple(_ -> zeros(m + 1, nt), 2)
    y = (RefRay.launch(correction)..., 0.0, 0.0, 0.0)
    h = 0.008 / steps
    crossings = 0
    for _ = 1:steps
        old = y
        y = RefRay.rk4(old, correction, h)
        RefRay.radius(y) < OUTER || error("SI ray left the outer wall")
        a, b = old, y
        if (RefRay.radius(old) >= INNER) != (RefRay.radius(y) >= INNER)
            t = RefRay.root(dt -> RefRay.radius(RefRay.rk4(old, correction, dt)) - INNER, 0.0, h)
            hit = RefRay.rk4(old, correction, t)
            a, b = RefRay.radius(old) >= INNER ? (old, hit) : (hit, y)
            crossings += 1
        elseif RefRay.radius(old) < INNER
            continue
        end
        x = (a[1] + b[1]) / 2 - RefRay.R0
        z = (a[2] + b[2]) / (2 * RefRay.ELONGATION)
        radial = (hypot(x, z) - INNER) / (OUTER - INNER) * m
        angle = atan(z, x) / (2pi) * nt
        fault == :sign && (angle = -angle)
        i, j = floor(Int, radial), floor(Int, angle)
        f, g = radial - i, angle - j
        fault == :shape && (f = 0.0)
        for (ii, u) in ((i + 1, 1 - f), (i + 2, f))
            fault == :wall && ii == 1 && continue
            for k = 1:2
                dose = u * (b[5+k] - a[5+k])
                maps[k][ii, mod1(j + 1, nt)] += (1 - g) * dose
                maps[k][ii, mod1(j + 2, nt)] += g * dose
            end
        end
    end
    crossings == 2 || error("expected two SI inner wall crossings")
    return maps
end

# Separately reproduce the documented default map from the accepted
# adaptive samples. This distinguishes quadrature error from failure to
# implement the specified midpoint method.
function midpoint_control(m, wave, di, species)
    nt = 2m + 1
    result = zeros(m + 1, nt)
    for s = 2:length(wave.sigma)
        x = (wave.y[1, s] + wave.y[1, s-1]) * di / 2 - RefRay.R0
        z = (wave.y[2, s] + wave.y[2, s-1]) * di / (2 * RefRay.ELONGATION)
        r = hypot(x, z)
        INNER <= r <= OUTER || continue
        radial = (r - INNER) / (OUTER - INNER) * m
        angle = atan(z, x) / (2pi) * nt
        i, j = min(floor(Int, radial), m - 1), floor(Int, angle)
        f, g = radial - i, angle - j
        dose = wave.dep[species, s] - wave.dep[species, s-1]
        for (ii, weight) in ((i + 1, 1 - f), (i + 2, f))
            result[ii, mod1(j + 1, nt)] += weight * (1 - g) * dose
            result[ii, mod1(j + 2, nt)] += weight * g * dose
        end
    end
    return result
end

function check_maps(case)
    levels = (2, 4, 8, 16, 32)
    reference = map(levels) do cells
        a, b = map(n -> reference_map(cells, n, RefRay.gains()), (65536, 131072))
        for k = 1:2
            l1 = sum(abs, a[k] - b[k])
            println((;
                cells,
                species = k,
                reference_l1 = l1,
                mapped = sum(b[k]),
                change = sum(a[k]) - sum(b[k]),
                peak = maximum(b[k]),
            ))
            @test abs(sum(a[k]) - sum(b[k])) <= 2e-8
            @test l1 <= 2e-5
        end
        b
    end
    for fault in (:sign, :shape, :wall)
        changed = reference_map(8, 65536, RefRay.gains(); fault)
        for k = 1:2
            l1 = sum(abs, changed[k] - reference[3][k])
            println((; fault, species = k, l1))
            @test l1 > (k == 1 ? 0.002 : 0.00008)
        end
    end
    for rtol in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
        _, heat = source(case, (3, 5, 3), Float64; rtol)
        trace = H.Raycon.trace_rays(case.units, case.problem; heat.ray.launch..., amplitude = true)
        for (cells, targets) in zip(levels, reference)
            mesh, _ = source(case, (cells + 1, 2cells + 1, 3), Float64; rtol)
            for k = 1:2
                errors = map((:midpoint, :resolved)) do rule
                    sample = @timed H._tah_ray_absorption(mesh, case.problem, trace, k, rule)
                    nodes, absorbed, mapped = sample.value
                    @test all(>=(0), nodes) && sum(nodes) == mapped && 0 <= mapped <= absorbed <= 1
                    if rule === :midpoint
                        control = midpoint_control(
                            cells,
                            only(trace.amplitude),
                            inertial_length(case.units),
                            k,
                        )
                        @test sum(abs, Float64.(nodes) - control) < 1e-11
                    end
                    delta = Float64.(nodes) - targets[k]
                    l1 = sum(abs, delta)
                    println((;
                        rtol,
                        cells,
                        species = k,
                        rule,
                        net = sum(delta),
                        l1,
                        peak = maximum(abs, delta),
                        sample.time,
                        sample.bytes,
                    ))
                    l1
                end
                if rtol == 1e-9
                    @test last(errors) < (k == 1 ? 0.002 : 0.00008)
                    if cells == 32
                        @test (k == 1 ? 10 : 4) * last(errors) < first(errors)
                    end
                end
            end
        end
        flush(stdout)
    end
end

function check_opening(case)
    for cells in (4, 8, 16)
        st = live(case, cells, 1; deposition = :resolved)
        sample = @timed step!(st, st.owners, 1 / 16384)
        report = observed(st)
        @test report.energy.kinetic > 0
        pressure = pressure_response(case, report, cells)
        heat = report.rf_heating
        ne, te = only(heat.opening_density_and_temperature)
        expected = first(reference_map(cells, 131072, RefRay.gains(ne, te)))
        check_electron(case, st.rf_heating, report, 1e-9)
        # Recover the deposited work from the actual pressure response.
        di, eq = inertial_length(case.units), case.problem.eq
        dr = (OUTER - INNER) / (di * cells)
        ntheta, nphi = size(expected, 2), 3
        measured = zero(expected)
        for I in CartesianIndices(report.fields.pe)
            i, j, _ = Tuple(I)
            r = INNER / di + (i - 1) * dr
            R = eq.r0 / di + r * cospi(2 * (j - 1) / ntheta)
            width = i in (1, cells + 1) ? dr / 2 : dr
            volume = width * (2pi)^2 * R * r * eq.elong / (ntheta * nphi)
            change = report.fields.pe[I] - case.temperature / case.kev
            measured[i, j] += change * volume / ((5 / 3 - 1) * report.last_dt * POWER)
        end
        l1 = sum(abs, measured - expected)
        println((; cells, pressure, response_l1 = l1, sample.time, sample.bytes))
        @test l1 < 0.002
    end
end

receiver(case, warm, deposition) = live(case, 2, warm ? 2 : 1; warm, deposition)

function measure_receiver(case, path, warm, deposition, trial)
    setup_cost = @timed receiver(case, warm, deposition)
    st = setup_cost.value
    evolution = @timed advance!(st, 4)
    diagnostic = @timed toroidal_annulus_diagnostics(st)
    @test iszero(diagnostic.value.accounting_defect)
    doses = budget(diagnostic.value, warm)
    prefix = joinpath(path, "$(warm)-$(deposition)-$(trial)")
    raw_path, archive_path = prefix * ".raw", prefix * ".arc"
    raw_save = @timed save_checkpoint(raw_path, st)
    archive_save = @timed archive_run(archive_path, st)
    fresh = receiver(case, warm, deposition)
    raw_load = @timed load_checkpoint!(fresh, raw_path)
    @test agrees(H._checkpoint_state(fresh), H._checkpoint_state(st))
    other = receiver(case, warm, deposition)
    archive_load = @timed load_archive!(other, archive_path)
    @test agrees(H._checkpoint_state(other), H._checkpoint_state(st))
    advance!(st, 2)
    save_checkpoint(prefix * ".end", st)
    cost(x) = (seconds = x.time, bytes = x.bytes)
    result = map(
        cost,
        (; setup_cost, evolution, diagnostic, raw_save, archive_save, raw_load, archive_load),
    )
    println((;
        trial,
        warm,
        deposition,
        costs = result,
        doses,
        raw = filesize(raw_path),
        archive = filesize(archive_path),
        peak = Int(Sys.maxrss()),
    ))
    flush(stdout)
    return result
end

function compare_receivers(case, path)
    mkpath(path)
    rules = (:midpoint, :resolved)
    middle(v) = sort(collect(v))[2]
    for warm in (false, true)
        samples = Dict()
        for trial = 0:3, rule in (iseven(trial) ? reverse(rules) : rules)
            samples[rule, trial] = measure_receiver(case, path, warm, rule, trial)
        end
        for name in keys(samples[:resolved, 1]), metric in (:seconds, :bytes)
            series(rule) = [samples[rule, j][name][metric] for j = 1:3]
            a, b = map(series, rules)
            ratio = middle(b) / middle(a)
            paired = middle(b ./ a)
            println((; warm, name, metric, ratio, paired, screen = max(ratio, paired) <= 1.5))
        end
    end
end

function continue_receivers(case, path)
    for warm in (false, true), rule in (:midpoint, :resolved)
        prefix = joinpath(path, "$(warm)-$(rule)-3")
        expected = deserialize(prefix * ".end")
        for (reader, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
            restored = receiver(case, warm, rule)
            reader(restored, prefix * suffix)
            @test agrees(H._checkpoint_state(restored), deserialize(prefix * ".raw"))
            advance!(restored, 2)
            @test agrees(H._checkpoint_state(restored), expected)
            @test iszero(toroidal_annulus_diagnostics(restored).accounting_defect)
            println((; warm, rule, suffix, step = restored.step))
        end
    end
end

function resolved_main()
    println((;
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    @testset "Resolved Raycon chords" begin
        case = setup()
        if isempty(ARGS)
            check_maps(case)
            check_opening(case)
        elseif length(ARGS) == 2 && first(ARGS) == "write"
            compare_receivers(case, last(ARGS))
        elseif length(ARGS) == 2 && first(ARGS) == "read"
            continue_receivers(case, last(ARGS))
        else
            error("Expected no arguments, write PATH or read PATH")
        end
    end
    println((; peak_bytes = Int(Sys.maxrss())))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    resolved_main()
end
