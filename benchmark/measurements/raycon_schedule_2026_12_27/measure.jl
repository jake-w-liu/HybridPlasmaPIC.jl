# See contract.md for the workload, budgets and exact work checks.
include("../../raycon_history.jl")

const HSTEP = 1 / 1024
const KNOTS = (3, 257)
const RULES = (:midpoint, :resolved)

function scheduled(knots, deposition)
    problem = H.Raycon.cmod_parameters()
    c = problem.cnst
    units = PlasmaUnits(1e20, 1.0, c.mp, c.e, 4e-7 * pi, c.c)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2)
    ions = ParticleSet{3,Float64}(240; q = 1, m = 2)
    load_toroidal_annulus_cold!(ions, mesh; number_density = 1, particles_per_cell = (2, 2, 2))
    path = (
        status = :end_of_span,
        sigma = [0.0, 1.0],
        y = [2.3 2.4; 0 0; 0 0; 0 0],
        dep = [0.0 0.5; 0 0.25; 0 0],
    )
    rays = (rays = [(; path.status)], amplitude = [path])
    times = collect(range(0.0, 4HSTEP; length = knots))
    gains = [1 - abs(t / (2HSTEP) - 1) for t in times]
    options = (; power_envelope = (; times, gains), deposition)
    rf_heating = raycon_annulus_heating(
        mesh,
        problem,
        rays;
        electron_species = 1,
        electron_power = 1,
        options...,
    )
    ion_rf_heating = raycon_annulus_ion_heating(
        mesh,
        units,
        problem,
        rays;
        ion_species = 2,
        population = 1,
        ion_power = 1,
        deposition_scale = 1,
        options...,
    )
    st = ToroidalAnnulusHybridPIC(
        mesh,
        [ions];
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0),
        pe0 = fill(1 / 8, mesh.n),
        pressure_reservoir = (1 / 8, 1 / 8),
        rf_heating,
        ion_rf_heating,
    )
    return init!(st, [ions])
end

function advance_pair!(st)
    for _ = 1:2
        step!(st, st.owners, HSTEP)
    end
end

function verify_work(d, expected)
    @test iszero(d.accounting_defect)
    @test d.rf_heating.cumulative_work == expected
    ions = d.ion_rf_heating
    @test ions.cumulative_work.ideal + ions.total_pending == expected / 4
end

function record_run(dir, knots, rule, trial)
    setup_cost = @timed scheduled(knots, rule)
    st = setup_cost.value
    steps = @timed advance_pair!(st)
    diagnostic = @timed toroidal_annulus_diagnostics(st)
    verify_work(diagnostic.value, HSTEP)
    base = joinpath(dir, "$knots-$rule")
    raw_file, archive_file = base * ".raw", base * ".arc"
    raw_save = @timed save_checkpoint(raw_file, st)
    archive_save = @timed archive_run(archive_file, st)
    a, b = scheduled(knots, rule), scheduled(knots, rule)
    raw_load = @timed load_checkpoint!(a, raw_file)
    archive_load = @timed load_archive!(b, archive_file)
    state = deserialize(raw_file)
    for restored in (a, b)
        @test agrees(H._checkpoint_state(restored), state)
    end
    if trial == 5
        advance_pair!(st)
        verify_work(toroidal_annulus_diagnostics(st), 2HSTEP)
        save_checkpoint(base * ".end", st)
    end
    costs = (; setup_cost, steps, diagnostic, raw_save, archive_save, raw_load, archive_load)
    for (name, expense) in pairs(costs)
        csv = (knots, rule, trial, name, expense.time, expense.bytes)
        get(ENV, "RAYCON_TIMING_GC", "0") == "1" && (csv = (csv..., expense.gctime))
        println(join(csv, ','))
    end
    println((; knots, rule, trial, raw = filesize(raw_file), archive = filesize(archive_file)))
    flush(stdout)
end

function check_run(dir, knots, rule, others)
    base = joinpath(dir, "$knots-$rule")
    before = deserialize(base * ".raw")
    after = deserialize(base * ".end")
    for other in others
        previous = joinpath(other, "$knots-$rule")
        @test agrees(before, deserialize(previous * ".raw"))
        @test agrees(after, deserialize(previous * ".end"))
    end
    for (loader, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
        st = scheduled(knots, rule)
        loader(st, base * suffix)
        @test agrees(H._checkpoint_state(st), before)
        advance_pair!(st)
        @test agrees(H._checkpoint_state(st), after)
        verify_work(toroidal_annulus_diagnostics(st), 2HSTEP)
        println((; knots, rule, suffix, st.step))
    end
end

function timings(log)
    result = Dict{Tuple{Int,String,String,Symbol},Vector{Float64}}()
    for line in eachline(log)
        occursin(r"^(3|257),", line) || continue
        count, rule, trial, name, time, bytes = split(line, ',')
        trial == "0" && continue
        for (metric, value) in ((:seconds, time), (:bytes, bytes))
            key = (parse(Int, count), rule, name, metric)
            series = get!(Vector{Float64}, result, key)
            @assert length(series) + 1 == parse(Int, trial)
            push!(series, parse(Float64, value))
        end
    end
    @assert length(result) == 56 && all(x -> length(x) == 5, values(result))
    return result
end

function compare_costs(a, b)
    middle(v) = sort(v)[3]
    parent, candidate = timings(a), timings(b)
    for key in sort!(collect(keys(parent)))
        x, y = parent[key], candidate[key]
        ratio = middle(y) / middle(x)
        paired = middle(y ./ x)
        println((;
            key,
            a = middle(x),
            b = middle(y),
            ratio,
            paired,
            screen = max(ratio, paired) <= 1.5,
        ))
    end
end

function main()
    println((;
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    @testset "Scheduled electron and ion heating" begin
        mode, path = ARGS
        if mode == "write"
            mkpath(path)
            for i = 0:5, knots in KNOTS, rule in (iseven(i) ? RULES : reverse(RULES))
                record_run(path, knots, rule, i)
            end
        elseif mode == "read"
            for knots in KNOTS, rule in RULES
                check_run(path, knots, rule, ARGS[3:end])
            end
        elseif mode == "compare"
            compare_costs(path, ARGS[3])
        else
            error("expected write PATH, read PATH [PARENT] or compare BEFORE.log AFTER.log")
        end
    end
    println((; peak_bytes = Sys.maxrss()))
end

main()
