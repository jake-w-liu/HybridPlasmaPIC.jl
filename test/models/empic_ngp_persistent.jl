# Particles that carry their charge from node to node, with the complete Maxwell equations.
# A step ends its smooth intervals where a particle changes its nearest node or, on request,
# at a deadline of a species.
using HybridPlasmaPIC, Serialization, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
grid() = FourierGrid((4,), (4.0,))
largest(f) = maximum(abs, f)

function particles(x, u; w = zero(u), weight = 1, q = 1, m = 1)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    foreach(copyto!, (ps.x[1], ps.v[1], ps.v[2]), (x, u, w))
    ps.weight .= weight
    return ps
end
# Two charges leave a node in opposite directions, and a fixed charge balances them there.
charged_pair() = [particles([0, 0], [1, -1]), particles([0], [0]; q = -2)]
# Coincident streams of opposite charge feel no field, so all their motion is rational.
streams() = [particles([1 / 2, 7 / 2], [1, -1]; q) for q in (1, -1)]

# An interval is accepted if its two stages agree within `tol`.
control(tol = 1 / 2; h_min = 1 / 128, h_max = 1 / 2, trials = 128) = (
    pair = :projected_euler_heun_v1,
    metric = :component_max_v1,
    domain = :ngp_planar_one_sided_v1,
    atol = (x = tol, v = tol, E = tol, B = tol, clock = 128eps()),
    rtol = (x = 0.0, v = 0.0, E = 0.0, B = 0.0, clock = 0.0),
    h_min = h_min,
    h_max = h_max,
    max_trials = trials,
    max_force_evals = 100_000,
    max_deposits = 1_000_000,
    max_fft_calls = 100_000,
    max_report_cells = 2_000_000,
)
stepper(species; error_control = control(), options...) =
    PlanarNGPEMPICStepper(grid(), species; error_control, options...)

# On four cells of unit size the central difference, times pi/2, is the exact derivative of
# every mode, except for the mean and the alternating part, which it cannot see. Its inverse
# has the same form and gives the field of a density.
slope(f) = pi / 4 .* (circshift(f, -1) .- circshift(f, 1))
field(density) = (circshift(density, 1) .- circshift(density, -1)) ./ pi
nodal(amount, node) = [sum(amount[node.==j]) for j = 1:4]

# The rates of change of both velocities, of Ex, Ey and Bz, and of the time integral of Jy
# while every particle keeps its node. Ex loses the mean current. The alternating part of Jy
# drops out, because the derivatives cannot balance it.
function rates((u, w, Ex, Ey, Bz), node, charge, force, c)
    Jy, alternating = nodal(charge .* w, node), [1, -1, 1, -1]
    Jy .-= alternating .* sum(alternating .* Jy) ./ 4
    return (
        force .* (Ex[node] .+ w .* Bz[node]),
        force .* (Ey[node] .- u .* Bz[node]),
        fill(-sum(charge .* u) / 4, 4),
        -c^2 .* slope(Bz) .- Jy,
        -slope(Ey),
        Jy,
    )
end
function heun(y, h, system...)
    first_rates = rates(y, system...)
    return y .+ h / 2 .* (first_rates .+ rates(y .+ h .* first_rates, system...))
end

# The time at which a particle at the distance d from its node leaves the cell on side s.
function leaving(d, u, a, s)
    discriminant = u^2 + 2 * s * a * (1 / 2 - s * d)
    root = discriminant < 0 ? 0.0 : s * u + sqrt(discriminant)
    return root > 0 ? (1 - 2 * s * d) / root : Inf
end

@testset "Particles follow Heun's method between the changes of their nodes" begin
    electrons = particles(
        [0.1, 1.4, 2.7],
        [1, -0.8, 0.9];
        w = [0.3, -0.2, 0.5],
        weight = [1 / 2, 3 / 4, 1],
        q = -1,
    )
    ions = particles([0.9, 3.2], [-0.7, 0.6]; w = [0.2, -0.4], weight = [5 / 4, 1 / 2], m = 4)
    species, c = [electrons, ions], 2
    # Two particles may change their nodes shortly after one another.
    error_control = control(; h_min = 2.0^-20)
    st = stepper(species; c, neutrality = :neutralize, error_control)
    inner = st.inner
    fill!(inner.Ex, 1 / 8)
    copyto!(inner.Ey, [0.2, -0.1, 0.3, 0.05])
    copyto!(inner.Bz, [0.1, 0.3, -0.2, 0.15])
    init_empic!(st)

    all_of(f) = reduce(vcat, map(f, species))
    charge, mass = all_of(ps -> ps.q .* ps.weight), all_of(ps -> ps.m .* ps.weight)
    force = all_of(ps -> fill(ps.q / ps.m, length(ps.weight)))
    x, node = all_of(ps -> ps.x[1]), [1, 2, 4, 2, 4]
    velocity(k) = all_of(ps -> ps.v[k])
    state() = map(copy, (velocity(1), velocity(2), inner.Ex, inner.Ey, inner.Bz))
    energy((u, w, Ex, Ey, Bz)) =
        sum(mass .* (u .^ 2 .+ w .^ 2)) / 2 + sum(Ex .^ 2 .+ Ey .^ 2 .+ c^2 .* Bz .^ 2) / 2
    y = (state()..., zeros(4))
    @test largest(inner.Ex .- 1 / 8 .- field(nodal(charge, node))) <= 8eps()
    seed = charge_conservation_residual(st, 0; details = true)
    @test iszero(seed.absolute) && iszero(seed.duration) && iszero(charge_conservation_residual(st))
    changed = 0
    for step = 1:2
        before, rho = state(), copy(inner.rho_np1)
        step_empic!(st, 1 / 2)
        report = electromagnetic_diagnostics(st; macro_continuity = true)
        Jx = Jy = zeros(4)
        for row in report.last_ngp_macro.accepted
            h, d = row.duration, rem.(x .- node .+ 1, 4, RoundNearest)
            a = force .* (y[3][node] .+ y[2] .* y[5][node])
            time = min.(leaving.(d, y[1], a, 1), leaving.(d, y[1], a, -1))
            x = mod.(x .+ h .* y[1] .+ h^2 / 2 .* a, 4)
            smooth = heun(y, h, node, charge, force, c)
            Jx, Jy = (y[3] .- smooth[3]) ./ h, (smooth[6] .- y[6]) ./ h
            old, after = nodal(charge, node), copy(node)
            for change in row.crossings
                p = change.particle + 3 * (change.population - 1)
                after[p] = mod1(node[p] + change.direction, 4)
                @test (change.from, change.to) == (node[p], after[p])
                @test abs(time[p] - h) <= 32eps()
                x[p] = mod(node[p] - 1 + change.direction / 2, 4)
            end
            @test all(time[node.==after] .> h)
            changed += count(node .!= after)
            node = after
            jump = field(nodal(charge, node) .- old)
            y = (smooth[1], smooth[2], smooth[3] .+ jump, smooth[4:6]...)
        end
        @test largest(rem.(all_of(ps -> ps.x[1]) .- x, 4, RoundNearest)) <= 64eps()
        @test maximum(map((a, b) -> largest(a .- b), state(), y[1:5])) <= 64eps()
        @test max(largest(inner.Jx .- Jx), largest(inner.Jy .- Jy)) <= 1024eps()
        density = nodal(charge, node) .- sum(charge) / 4
        @test largest(inner.rho_np1 .- density) <= 8eps() && inner.rho_n == inner.rho_np1
        @test reduce(vcat, report.owners) == node
        clock, gained = report.clock, energy(state()) - energy(before)
        @test (clock.source_time, clock.step) == (step // 2, step)
        @test abs(clock.time - step / 2) <= 8eps() && clock.elapsed ≈ step / 2
        @test Float64(report.last_ngp_macro.work.total_defect) ≈ gained atol = 64eps()

        # The smooth current and the jumps together change the longitudinal field.
        receipt = report.macro_continuity
        @test receipt.charge_delta == Q.(inner.rho_np1) .- Q.(rho)
        @test largest(Float64.(receipt.impulse) .- before[3] .+ inner.Ex) <= 64eps()
        @test receipt.absolute <= 16eps() && receipt.duration == 1 / 2
        @test isequal(charge_conservation_residual(st, 1 / 2; details = true), receipt)
        @test charge_conservation_residual(st) == receipt.relative
    end
    @test changed >= 3
end

@testset "An interval is repeated with half its length if it fails" begin
    # The pair reaches the cuts at t = 1/2. The charge at the nodes is then (-2, 1, 0, 1) and
    # the field 2/pi slows both particles. Its Euler and Heun positions differ by h^2/pi.
    tol = 0.006
    st = stepper(charged_pair(); error_control = control(tol), mobile = [true, false])
    init!(st)
    step!(st, 1)
    report = electromagnetic_diagnostics(st)
    history = report.last_ngp_macro
    @test [row.duration for row in history.accepted] == [1 / 2; fill(1 / 8, 4)]
    @test [row.horizon for row in history.rejected] == [1 / 2, 1 / 4]
    for (row, h) in zip(history.rejected, (1 / 2, 1 / 4))
        @test row.failure.reason === :embedded_defect && row.failure.duration == h
        @test Float64(row.failure.defect) ≈ h^2 / pi / tol rtol = 1e-12
    end
    @test (history.accepted_totals.costs.trials, history.rejected_totals.costs.trials) == (5, 2)
    @test (history.attempts, report.localization.root_candidates) == (7, 2)
    @test report.owners == [[2, 4], [1]]
    x, v = 1 - 1 / 4pi, 1 - 1 / pi
    @test largest(st.species[1].x[1] .- [x, 4 - x]) <= 8eps()
    @test largest(st.species[1].v[1] .- [v, -v]) <= 8eps()
    # The jump creates the energy 4/pi^2 of the field. Later the mean current is zero, so the
    # particles do work on nothing, and the ledger shows the difference.
    work = map(Float64, report.work)
    @test work.work_used ≈ -4 / pi^2 atol = 8eps()
    @test work.particle_work ≈ v^2 - 1 atol = 16eps()
    @test work.coupling_defect ≈ 4 / pi^2 + v^2 - 1 atol = 16eps()
    @test work.total_defect ≈ work.coupling_defect atol = 16eps()

    # A particle must not travel a quarter of the period in one interval.
    st = stepper(streams(); error_control = control(; h_max = 1))
    init!(st)
    step!(st, 1)
    history = electromagnetic_diagnostics(st).last_ngp_macro
    @test [row.duration for row in history.accepted] == [0, 1 / 2, 1 / 2]
    failure = only(history.rejected).failure
    @test (failure.reason, failure.population, failure.particle) == (:travel, 1, 1)
    @test failure.duration == 1
end

calendar(; options...) =
    stepper(streams(); species_dt = [1 / 2, 3 / 4], event_budget = 64, options...)

@testset "Each species follows its own deadlines" begin
    st = init!(calendar())
    look() = electromagnetic_diagnostics(st)
    deadlines(report) = (report.last_deadline, report.next_deadline)
    @test look().owners == [[2, 1], [2, 1]]
    step!(st, 0)
    step!(st, 1 / 2)
    report = look()
    # The second particle of each stream starts on the edge of the cell that it leaves.
    first_row = first(report.last_ngp_macro.accepted)
    @test first_row.duration == 0
    @test [(row.from, row.to) for row in first_row.crossings] == [(1, 4), (1, 4)]
    @test deadlines(report) == ([0, 0], [1 // 2, 3 // 4]) && report.owners == [[2, 4], [2, 4]]
    @test (report.species_dt, report.event_budget) == ((1 / 2, 3 / 4), 64)

    # A new interval begins at the next deadline. The budget counts decisions and intervals.
    set_empic1d_schedule!(st; species_dt = [3 / 4, 1 / 2], event_budget = 2)
    @test look().pending_species_dt == (1 / 2, 3 / 4)
    check_rejected(() -> step!(st, 1 / 2), "decision/interval budget exhausted", st)
    set_empic1d_schedule!(st; event_budget = 64)
    step!(st, 1 / 2)
    report = look()
    @test deadlines(report) == ([1 // 2, 3 // 4], [5 // 4, 5 // 4])
    @test report.owners == [[3, 3], [3, 3]] && report.pending_species_dt == (3 / 4, 1 / 2)
    @test report.admission_schedule.interval == (3 / 4, 1 / 2)
    # After four units of time every particle is back. Nodes change at each unit of time.
    step!(st, 3)
    report = look()
    @test all(ps -> ps.x[1] == [1 / 2, 7 / 2] && ps.v[1] == [1, -1], st.species)
    rows = report.last_ngp_macro.accepted
    edges = [5 // 4, 7 // 4, 2, 9 // 4, 11 // 4, 3, 13 // 4, 7 // 2, 15 // 4, 4]
    @test [row.source_after for row in rows] == edges
    @test [row.source_after for row in rows if !isempty(row.crossings)] == [2, 3, 4]
    @test deadlines(report) == ([7 // 2, 15 // 4], [17 // 4, 17 // 4])
    @test all(iszero, report.work)

    # Intervals that follow the accuracy of the last step stay on multiples of a quantum.
    st = init!(calendar(; adaptive_nominal_quantum = 1 / 8))
    step!(st, 1 / 8)
    report = look()
    @test (report.nominal_sample, report.next_nominal_species_dt) == (1 / 4, (1 / 4, 1 / 4))
    @test deadlines(report) == ([0, 0], [1 // 2, 1 // 2])
    check_rejected(() -> step!(st, 1 / 16), "exact multiple of its quantum", st)
    step!(st, 1 / 2)
    report = look()
    @test deadlines(report) == ([1 // 2, 1 // 2], [3 // 4, 3 // 4])
    @test report.last_nominal_species_dt == report.pending_species_dt == (1 / 4, 1 / 4)
end

@testset "One attempt and an empty step do not change the input" begin
    species, still = charged_pair(), zeros(4)
    fields, mobile = (Ex = still, Ey = still, Bz = still), [true, false]
    trial = empic1d_ngp_trial(grid(), species, nothing, fields, 1 / 2, control(); mobile)
    @test (trial.smooth.dt, trial.phase.source_time) == (1 / 2, 1 // 2)
    @test largest(trial.phase.fields.Ex .- field([-2, 1, 0, 1])) <= 4eps()
    @test trial.phase.owners == [[2, 4], [1]] && trial.phase.species[1].x[1] == [1 / 2, 7 / 2]
    @test species[1].x[1] == [0, 0] && still == zeros(4)

    # A summed spectrum is off by its largest distance from the sum over all jumps.
    g, meter = grid(), H._ec_meter(control())
    accepted = empic1d_ngp_macro(g, species, nothing, fields, 1 / 2, control(); mobile).accepted
    jump = only(accepted).result.jump
    spectra = map((jump.charge_delta, Q.(jump.impulse))) do values
        spectrum = H._empic1d_jump_spectrum(values, g, meter)
        spectrum[2] += 1
        return spectrum
    end
    closure = H._empic1d_ngp_macro_fft_closure(g, accepted, spectra..., meter)
    @test closure == (charge = 1 // 4, divergence = Q(imag(g.ik[1][2])) / 4)

    # An empty step takes no pending event. It works with and without deadlines.
    nominal = (interval = (1 / 2, 0.0), budget = 8)
    for options in ((;), (; nominal, pending = (0.0, 0.0)))
        species[1].x[1] .= [7 / 2, 0]
        held = empic1d_ngp_macro(
            grid(),
            species,
            [[4, 1], [1]],
            (Ex = field([-1, 0, 0, 1]), Ey = still, Bz = still),
            0,
            control();
            mobile,
            options...,
        )
        @test held.attempts == 0 && isempty(held.accepted) && held.source_finish == 0
        @test held.phase.owners == [[4, 1], [1]] && held.phase.charge == [-1, 0, 0, 1]
        @test held.phase.species[1].x[1] == [7 / 2, 0] && held.work.kinetic_after == 1
        @test haskey(held, :decisions) == haskey(options, :nominal)
    end
end

# Replace one entry of nested named tuples.
damage(value, name, rest...) = state -> merge(
    state,
    (; name => isempty(rest) ? value : damage(value, rest...)(state[name])),
)
function spoil(edit!)
    return state -> (edit!(state.state.current); state)
end

@testset "Restart, rejected steps and invalid input" begin
    now(value, path...) = damage(value, :state, :current, path...)
    plain = [
        "missing required fields" => state -> Base.structdiff(state, (; geometry = 0)),
        "schema, grid or configuration differs" => damage(2, :schema_version),
        "checkpoint phase layout differs" => damage(nothing, :state),
        "checkpoint phase layout differs" => damage(1, :state, :remark),
        "boundary layout differs" => now(1, :remark),
        "clock layout differs" => now(1.0, :clock, :next_h),
        "work layout differs" => now(0, :work, :work_used),
        "cost layout differs" => now(-1, :costs, :trials),
        "localization costs differ" => now(-1, :localization, :evaluations),
        "counts or charge/mass differ" =>
            spoil(now -> now.species[1] = merge(now.species[1], (; m = 2.0))),
        "canonical node owners" => now(([2, 4], [1]), :owners),
        "range charge or mean current differs" => spoil(current -> current.fields.Jx[1] += 1),
        "field constraint differs" => spoil(current -> current.fields.Ex[1] += 9),
        "measured energy or defect differs" => now(Q(3), :initial_energy),
        "requires advancing exact clocks" => now(Q(0), :clock, :elapsed),
        "requires its previous macro boundary" => damage(nothing, :state, :previous),
        "replay macro duration differs" => damage(0.0, :state, :report, :requested),
        "differs from exact macro replay" => damage(9, :state, :report, :attempts),
    ]
    retimed = [
        "retimed checkpoint witnesses differ" => damage(nothing, :state, :retiming, :pending),
        "lacks its historical nominal proposal" => damage(nothing, :state, :retiming, :admission),
        "nominal calendar rows differ" => now((last = Q[0], next = Q[1]), :calendar),
        "phase differs from its pending interval" =>
            spoil(current -> current.calendar.last[1] -= 1 // 8),
    ]
    sampled = [
        "deadlines must lie on their exact quantum" =>
            spoil(current -> foreach(times -> times .+= 1 // 64, current.calendar)),
    ]
    unstepped = [
        "initialized seed phase differs" => now(1 / 4, :clock, :next_h),
        "unexpected macro history" => damage((;), :state, :report),
    ]
    pair() = init!(stepper(charged_pair(); mobile = [true, false]))
    check_restart(pair, st -> step!(st, 5 / 8); refused = plain)
    check_restart(() -> init!(calendar()), st -> step!(st, 1 / 2))
    function retime!(st)
        step!(st, 1 / 8)
        return step!(set_empic1d_schedule!(st; species_dt = [1 / 4, 1 / 4]), 1 / 2)
    end
    check_restart(() -> init!(calendar()), retime!; refused = retimed)
    quantum() = init!(calendar(; adaptive_nominal_quantum = 1 / 8))
    check_restart(quantum, st -> step!(st, 3 / 8); refused = sampled)
    mktempdir() do directory
        path, st = joinpath(directory, "seed"), pair()
        save_checkpoint(path, st)
        seed = deserialize(path)
        for (message, change) in unstepped
            serialize(path, change(seed))
            check_rejected(() -> load_checkpoint!(st, path), message, st)
        end
    end

    # Edit a new model, then advance it.
    function after(edit!; act! = st -> step!(st, 1 / 2))
        return function ()
            st = pair()
            edit!(st)
            return act!(st)
        end
    end
    unchanged(st) = nothing
    build(species = charged_pair(); options...) =
        () -> stepper(species; mobile = [true, false], options...)
    nominal, vectors = (; species_dt = [1 / 2, 0], event_budget = 8), charged_pair()
    views = map(vectors) do ps
        x = map(array -> view(array, :), ps.x)
        return ParticleSet{1,Float64}(x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    narrow = FourierGrid((4,), (3.0,))
    tiny = big"1e-400"
    check_inputs(
        "initialize the persistent NGP collection" => () -> step!(build()(), 1 / 2),
        "already has an active operation" => after(st -> st.busy[] = true),
        "population count is fixed" => after(unchanged; act! = st -> step!(st, st.species[1:1], 1)),
        "population or backing identity changed" =>
            after(unchanged; act! = st -> step_empic!(st, charged_pair(), 1)),
        "charges and masses are fixed" => after(st -> st.species[1].m = 2),
        "collection or Fourier configuration changed" => after(st -> st.inner.c = 3),
        "field and clock identities are fixed" => after(st -> st.inner.Ey = zeros(4)),
        "published state changed" => after(st -> st.inner.Ey[1] = 1),
        "seed fields must be finite" => after(st -> st.inner.Ey[1] = NaN; act! = init!),
        "duration must remain represented" => after(unchanged; act! = st -> step!(st, tiny)),
        "requires the last macro duration" =>
            after(unchanged; act! = st -> charge_conservation_residual(st, 1 / 4)),
        "construct persistent NGP with species_dt" =>
            after(unchanged; act! = st -> set_empic1d_schedule!(st; event_budget = 4)),
        "ordinary Vector particle storage" => build(views),
        "exact power-of-two periodic spacing" =>
            () -> PlanarNGPEMPICStepper(narrow, vectors; error_control = control()),
        "unsupported coupled pair/metric/domain" =>
            build(; error_control = merge(control(), (; domain = :cic_tsc_continuous_v1))),
        "localization budgets must be positive" => build(; max_crossings = 0),
        "charge atol must remain represented" => build(; charge_atol = tiny),
        "impulse rtol must be below one" => build(; jump_rtol = 1),
        "event_budget requires nominal species_dt" => build(; event_budget = 8),
        "below the minimum shared interval" => build(; species_dt = [1 / 256, 0], event_budget = 8),
        "requires species_dt and event_budget" => build(; adaptive_nominal_quantum = 1 / 8),
        "quantum must be real" => build(; nominal..., adaptive_nominal_quantum = "1/8"),
        "exact power of two within h_min" => build(; nominal..., adaptive_nominal_quantum = 3 / 16),
    )

    still, mobile = zeros(4), [true, false]
    fields = (Ex = still, Ey = still, Bz = still)
    advance(dt = 1 / 2; owners = nothing, seed = fields, proposal = control(), options...) =
        () -> empic1d_ngp_macro(grid(), vectors, owners, seed, dt, proposal; mobile, options...)
    trial(species, horizon) =
        () -> empic1d_ngp_trial(grid(), species, nothing, fields, horizon, control(; h_max = 1))
    rows(last, next) = (last = Q[last, 0], next = Q[next, 0])
    interval, start = (interval = (1 / 2, 0.0), budget = 8), Q(1 // 4)
    planned(; options...) = advance(; nominal = interval, options...)
    check_inputs(
        "not uniquely lifted for population 1" => trial([particles([1 / 2], [1])], 1),
        "horizon exceeds its represented bounds" => trial(streams(), 2),
        "macro duration must remain represented" => advance(tiny),
        "time must remain represented" => advance(; time = tiny),
        "clocks must be finite and nonnegative" => advance(; source_time = Q(-1)),
        "next interval is outside its proposal" => advance(; next_h = 1),
        "must match the finite planar grid" => advance(; charge_before = zeros(3)),
        "changed the carried owner charge" => advance(; charge_before = ones(4)),
        "macro mobility rows differ" => advance(; mobile = [true]),
        "macro owner rows differ" => advance(; owners = [[1], [1]]),
        "attempt budget exhausted" => advance(1; proposal = control(; trials = 1)),
        "below its represented h_min" => advance(1 / 256),
        "finite planar grid vectors" => advance(; seed = merge(fields, (; Ey = fill(NaN, 4)))),
        "field_constraint at origin" => advance(; seed = merge(fields, (; Ex = [9.0, 0, 0, 0]))),
        "requires a represented species proposal" => advance(; pending = (0.0, 0.0)),
        "requires a closed nominal proposal" => advance(; nominal = (; budget = 8)),
        "proposal is not represented" => advance(; nominal = (interval = (1 // 2, 0), budget = 8)),
        "nominal calendar rows differ" => planned(; source_time = start),
        "pending interval rows differ" => planned(; pending = (0.0,)),
        "require zero calendar entries" => planned(; calendar = rows(0, 1)),
        "nominal deadlines must be finite" =>
            planned(; source_time = start, calendar = rows(1 // big(0), 1)),
        "differs from the represented bounds" =>
            planned(; source_time = start, calendar = rows(0, 1 // 2), pending = (0.0, 0.0)),
    )
end
