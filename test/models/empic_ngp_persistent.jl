# Particles that carry their charge from node to node, with the complete Maxwell equations.
# A step ends its smooth intervals where a particle changes its nearest node or, on request,
# at a deadline of a species.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/planar_ngp.jl")
include("support/saved_states.jl")

# On four cells of size 2: the derivative without the alternating part, the density of an amount
# at each node, and the larger part of the only Fourier coefficient with a derivative.
const CELL, ALTERNATING = 2, [1, -1, 1, -1]
slope(f) = pi / 4CELL .* (circshift(f, -1) .- circshift(f, 1))
nodal(amount, node) = [sum(amount[node.==j]) for j = 1:4] ./ CELL
coefficient(f) = max(abs(f[1] - f[3]), abs(f[2] - f[4])) / 4
# The number of entries in all arrays of a record.
entries(x::AbstractArray) = length(x) + sum(entries, x; init = 0)
entries(x) = sum(i -> entries(getfield(x, i)), 1:nfields(x); init = 0)

# The rates of change of both velocities, of Ex, Ey and Bz, and of the time integral of Jy
# while every particle keeps its node. Ex loses the mean current. The alternating part of Jy
# drops out, because the derivatives cannot balance it.
function rates((u, w, Ex, Ey, Bz), node, charge, force, c)
    Jy = nodal(charge .* w, node)
    Jy .-= ALTERNATING .* sum(ALTERNATING .* Jy) ./ 4
    return (
        force .* (Ex[node] .+ w .* Bz[node]),
        force .* (Ey[node] .- u .* Bz[node]),
        fill(-sum(charge .* u) / 4CELL, 4),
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
    rest = CELL / 2 - s * d
    discriminant = u^2 + 2 * s * a * rest
    root = discriminant < 0 ? 0.0 : s * u + sqrt(discriminant)
    return root > 0 ? 2rest / root : Inf
end

@testset "Particles follow Heun's method between the changes of their nodes" begin
    # The last electron starts beyond the end of the domain.
    electrons = particles(
        [0.1, 1.4, 6.7],
        [1, -0.8, 0.9];
        w = [0.3, -0.2, 0.5],
        weight = [1 / 2, 3 / 4, 1],
        q = -1,
        cell = CELL,
    )
    others = (; w = [0.2, -0.4], weight = [5 / 4, 1 / 2], m = 4, cell = CELL)
    ions = particles([0.9, 3.2], [-0.7, 0.6]; others...)
    species, cells, c = [electrons, ions], grid(; cell = CELL), 4
    # Two particles may change their nodes shortly after one another.
    error_control = control(1; h_min = 2.0^-20)
    st = stepper(species; cells, c, background_charge = 1 / 8, error_control)
    inner = st.inner
    fill!(inner.Ex, 1 / 4)
    copyto!(inner.Ey, [0.4, -0.2, 0.6, 0.1])
    copyto!(inner.Bz, [0.1, 0.3, -0.2, 0.15])
    init_empic!(st)

    all_of(f) = reduce(vcat, map(f, species))
    charge, mass = all_of(ps -> ps.q .* ps.weight), all_of(ps -> ps.m .* ps.weight)
    force = all_of(ps -> fill(ps.q / ps.m, length(ps.weight)))
    x, node = all_of(ps -> ps.x[1]), [1, 2, 4, 2, 4]
    velocity(k) = all_of(ps -> ps.v[k])
    state() = map(copy, (velocity(1), velocity(2), inner.Ex, inner.Ey, inner.Bz))
    energy((u, w, Ex, Ey, Bz)) =
        sum(mass .* (u .^ 2 .+ w .^ 2)) / 2 + CELL * sum(Ex .^ 2 .+ Ey .^ 2 .+ c^2 .* Bz .^ 2) / 2
    y = (state()..., zeros(4))
    @test largest(inner.Ex .- 1 / 4 .- CELL .* field(nodal(charge, node))) <= 16eps()
    seed = charge_conservation_residual(st, 0; details = true)
    @test iszero(seed.absolute) && iszero(seed.duration) && iszero(charge_conservation_residual(st))
    # The sum reads the change of the charge and the current at each node.
    @test seed.fft_closure === nothing && seed.observation_costs.report_cells == 8
    changed, costs, searches = 0, seed.replay_costs, (evaluations = 0, root_candidates = 0)
    for step = 1:2
        before, rho, scale = state(), copy(inner.rho_np1), 0.0
        step_empic!(st, 1 / 2)
        report = electromagnetic_diagnostics(st; macro_continuity = true)
        history = report.last_ngp_macro
        Jx = Jy = zeros(4)
        for row in history.accepted
            h, d = row.duration, rem.(x .- CELL .* (node .- 1), 4CELL, RoundNearest)
            a = force .* (y[3][node] .+ y[2] .* y[5][node])
            time = min.(leaving.(d, y[1], a, 1), leaving.(d, y[1], a, -1))
            x = mod.(x .+ h .* y[1] .+ h^2 / 2 .* a, 4CELL)
            smooth = heun(y, h, node, charge, force, c)
            Jx, Jy = (y[3] .- smooth[3]) ./ h, (smooth[6] .- y[6]) ./ h
            old, after = nodal(charge, node), copy(node)
            for change in row.crossings
                p = change.particle + 3 * (change.population - 1)
                after[p] = mod1(node[p] + change.direction, 4)
                @test (change.from, change.to) == (node[p], after[p])
                @test abs(time[p] - h) <= 32eps()
                x[p] = CELL * mod(node[p] - 1 + change.direction / 2, 4)
            end
            @test all(time[node.==after] .> h)
            changed += count(node .!= after)
            node = after
            jump = nodal(charge, node) .- old
            scale += coefficient(jump)
            y = (smooth[1], smooth[2], smooth[3] .+ CELL .* field(jump), smooth[4:6]...)
        end
        @test largest(rem.(all_of(ps -> ps.x[1]) .- x, 4CELL, RoundNearest)) <= 128eps()
        @test maximum(map((a, b) -> largest(a .- b), state(), y[1:5])) <= 128eps()
        @test max(largest(inner.Jx .- Jx), largest(inner.Jy .- Jy)) <= 2048eps()
        density = nodal(charge, node) .- sum(charge) / 4CELL
        @test largest(inner.rho_np1 .- density) <= 8eps() && inner.rho_n == inner.rho_np1
        @test reduce(vcat, report.owners) == node
        clock, gained = report.clock, energy(state()) - energy(before)
        @test (clock.source_time, clock.step) == (step // 2, step)
        @test abs(clock.time - step / 2) <= 8eps() && clock.elapsed ≈ step / 2
        @test Float64(history.work.total_defect) ≈ gained atol = 512eps()

        # The smooth current and the jumps together change the longitudinal field.
        receipt, delta = report.macro_continuity, Q.(inner.rho_np1) .- Q.(rho)
        @test receipt.charge_delta == delta
        @test receipt.dc.charge_delta == sum(delta) / 4
        @test receipt.nyquist.charge_delta == sum(ALTERNATING .* delta) / 4
        @test largest(Float64.(receipt.impulse) .- before[3] .+ inner.Ex) <= 128eps()
        @test receipt.dc.impulse == sum(receipt.impulse) / 4
        @test receipt.duration == 1 / 2
        @test receipt.elapsed == sum(row -> Q(row.duration), history.accepted)
        @test receipt.absolute <= 16eps() && receipt.relative * receipt.scale == receipt.absolute
        @test Float64(receipt.scale) ≈ scale rtol = 64eps()
        @test receipt.component_bound == 64Q(eps()) * receipt.scale
        @test isequal(charge_conservation_residual(st, 1 / 2; details = true), receipt)
        @test charge_conservation_residual(st) == receipt.relative

        # The costs of the steps add up. At the end of each step 13 transforms check the
        # divergence: the charge, all parts of E and B, and back. The sum over a step repeats it.
        check = history.publication_costs
        @test check == merge(map(zero, check), (; fft_calls = 13))
        spent = map(+, history.costs, check)
        costs, searches = map(+, costs, spent), map(+, searches, history.localization)
        @test report.costs == costs && report.localization == searches
        @test receipt.replay_costs == spent && receipt.observation_costs.report_cells == 8
    end
    @test changed >= 3

    # Two cells have no derivative. The charge feels only the field of the mean current 1/2.
    pair = [particles([1], [0]; q = -1), particles([0], [1])]
    step!(init!(stepper(pair; cells = grid(2), mobile = [false, true])), 1 / 4)
    @test pair[2].x[1] == [1 / 4] && pair[2].v[1] == [1 - 1 / 64]
end

last_step(st) = electromagnetic_diagnostics(st).last_ngp_macro

@testset "An early crossing can preserve the next trial horizon" begin
    ordinary = control()
    recovery = (; ordinary..., event_growth = :recover_horizon_v1)
    # Two co-moving opposite charges cancel exactly. The first crossing
    # cuts the half-unit proposal down to 1/16 without a smooth defect.
    function flight(settings)
        ps = [particles([7 / 16], [1.0]; q) for q in (1, -1)]
        st = init!(stepper(ps; error_control = settings))
        step!(st, 9 / 16)
        return st, last_step(st)
    end
    a, baseline = flight(ordinary)
    b, recovered = flight(recovery)
    @test [r.duration for r in baseline.accepted] == [1 / 16, 1 / 8, 1 / 4, 1 / 8]
    @test [r.duration for r in recovered.accepted] == [1 / 16, 1 / 2]
    @test length(first(recovered.accepted).crossings) == 2
    @test isempty(recovered.rejected)
    @test baseline.source_finish == recovered.source_finish == 9 // 16
    @test [p.x for p in a.species] == [p.x for p in b.species] == [([1.0],), ([1.0],)]
    @test iszero(charge_conservation_residual(b))

    # Quadratic extrapolation hits one exactly at 1/64. Even a smaller
    # than grid-precision excess must keep the ordinary doubling rule.
    limit = Q(1 // 64)
    proposal(norm, jump) =
        H._empic1d_ngp_recommend((; dt = 1 / 16, norm), jump, 1 / 2, recovery)
    jump = first(recovered.accepted).jump
    @test proposal(limit, jump) == 1 / 2
    @test proposal(limit + Q(eps()^2), jump) == 1 / 8
    @test proposal(limit, nothing) == 1 / 8
    @test_throws ArgumentError flight((; ordinary..., event_growth = true))
end

@testset "An interval is repeated with half its length if it fails" begin
    # The pair reaches the cuts at t = 1/2. The charge at the nodes is then (-2, 1, 0, 1) and
    # the field 2/pi slows both particles. Its Euler and Heun positions differ by h^2/pi.
    tol = 0.006
    st = stepper(charged_pair(); error_control = control(tol), mobile = [true, false])
    step!(init!(st), 1)
    report, history = electromagnetic_diagnostics(st), last_step(st)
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

    # A change after t = 1/4 shortens the first attempt. The mean current 1/4 slows the particle
    # by 1/128 in this time, but only in the second stage. The next attempt lasts 1/8. Two such
    # intervals end just before the change.
    options = (; error_control = control(1 / 256; h_min = 2.0^-20), neutrality = :neutralize)
    history = last_step(step!(init!(stepper([particles([1 / 4], [1])]; options...)), 1 / 2))
    row = first(history.rejected)
    @test (row.horizon, row.failure.duration) == (1 / 2, 1 / 4)
    @test Float64(row.failure.defect) ≈ 2 && first(history.accepted).horizon == 1 / 8

    # A particle must not travel a quarter of the period in one interval. Such an attempt only
    # reads the charge of the four particles and fills one entry of the report.
    long = control(; h_max = 1)
    history = last_step(step!(init!(stepper(streams(); error_control = long)), 1))
    @test [row.duration for row in history.accepted] == [0, 1 / 2, 1 / 2]
    row = only(history.rejected)
    failure = row.failure
    @test (failure.reason, failure.population, failure.particle) == (:travel, 1, 1)
    @test failure.duration == 1
    @test row.costs == merge(map(zero, row.costs), (deposits = 4, report_cells = 1))

    # The rest of the step after a change lies between two numbers, here closer to the upper or
    # to the lower one. The next interval takes the lower one, but the exact clock counts all.
    for (start, closer) in ((0.2, >), (0.21, <))
        pair = [particles([start], [3 / 4]; q) for q in (1, -1)]
        st = step!(init!(stepper(pair; error_control = long)), 1)
        change, rest = last_step(st).accepted
        @test rest.gap == 1 - Q(change.duration) && closer(Q(Float64(rest.gap)), rest.gap)
        @test rest.duration < rest.gap < nextfloat(rest.duration)
        @test electromagnetic_diagnostics(st).clock.source_time == 1
    end
end

@testset "Each species follows its own deadlines" begin
    # The first step makes two decisions, the pending change at its start and one interval.
    st = init!(calendar(; event_budget = 3))
    check_rejected(() -> step!(st, 1 / 2), "decision/interval budget exhausted", st)
    st = init!(calendar(; event_budget = 4))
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
    @test (report.species_dt, report.event_budget) == ((1 / 2, 3 / 4), 4)

    # A new interval begins at the next deadline. Without a change the model stays the same.
    set_empic1d_schedule!(st; species_dt = [1 / 2, 3 / 4])
    @test !haskey(look(), :pending_species_dt)
    set_empic1d_schedule!(st; species_dt = [3 / 4, 1 / 2], event_budget = 63)
    set_empic1d_schedule!(st; event_budget = 64)
    @test (look().pending_species_dt, look().event_budget) == ((1 / 2, 3 / 4), 64)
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

    # A change before the first step holds from the start.
    st = set_empic1d_schedule!(init!(calendar()); species_dt = [1 / 4, 1 / 4])
    @test look().pending_species_dt == (0, 0) && look().admission_schedule === nothing
    step!(st, 1 / 2)
    @test deadlines(look()) == ([1 // 4, 1 // 4], [1 // 2, 1 // 2])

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

    # A neutral particle changes its node at t = 13/32, so the last interval takes 3/32. The next
    # one may take twice as long, but not on this quantum. A fixed species has no deadline.
    species = [particles([3 / 32], [1]; q = 0), particles([0], [0]; q = 0)]
    options = (; species_dt = [1 / 2, 0], event_budget = 8, adaptive_nominal_quantum = 1 / 8)
    st = step!(init!(stepper(species; mobile = [true, false], options...)), 1 / 2)
    report = look()
    @test (report.nominal_sample, report.next_nominal_species_dt) == (3 / 16, (1 / 8, 0))
    @test [row.species for row in report.last_ngp_macro.decisions] == [1]
    # The report keeps two intervals and their budget.
    @test report.last_ngp_macro.publication_costs.report_cells == 3
end

@testset "One attempt and an empty step do not change the input" begin
    # In cells of half the size the pair leaves its node at t = 1/4, which is also the shortest
    # interval. Its transverse current 2 * (1 + 1) loses the alternating part 1.
    cells, pair, still, mobile = grid(; cell = 1 / 2), charged_pair(), zeros(4), [true, false]
    foreach(ps -> fill!(ps.x[1], 1), pair)
    fill!(pair[1].v[2], 1)
    fields, shortest = (Ex = still, Ey = still, Bz = still), control(; h_min = 1 / 4)
    options = (; mobile, c = 2, time = 3)
    trial = empic1d_ngp_trial(cells, pair, nothing, fields, 1 / 2, shortest; options...)
    smooth, phase = trial.smooth, trial.phase
    @test (smooth.dt, phase.elapsed) == (1 / 4, 1 // 4)
    @test (phase.time, phase.source_time) == (13 / 4, 13 // 4)
    @test phase.owners == [[4, 2], [3]] && phase.species[1].x[1] == [5 / 4, 3 / 4]
    @test phase.charge == [0, 2, -4, 2]
    @test largest(phase.fields.Ex .- field([0, 1, -2, 1])) <= 4eps()
    @test largest(smooth.high.fields.Jy .- [-1, 1, 3, 1]) <= 4eps()
    @test largest(phase.fields.Ey .+ [-1, 1, 3, 1] ./ 4) <= 4eps()
    # The second stage keeps the node of the particles at the ends of its cell.
    places = [(row.coordinate, row.base, row.weights) for (row,) in smooth.stage1.stencil[1]]
    @test places == [(5 / 2, 2, (1.0,)), (3 / 2, 2, (1.0,))]
    # In such cells the energy is a quarter of the sum of the squares.
    @test Float64(trial.jump.work.used) ≈ -2 / pi^2 rtol = 16eps()
    stored = sum(phase.fields.Ex .^ 2 .+ phase.fields.Ey .^ 2 .+ 4 .* phase.fields.Bz .^ 2) / 4
    @test Float64(trial.work.field_after) ≈ stored rtol = 16eps()
    # All three particles give their charge before and after the smooth part. Each of the two
    # stages gathers one force and gives two currents for both mobile particles. The jump
    # takes two charges out and puts them back in.
    costs = trial.costs
    @test (costs.trials, costs.force_evals, costs.deposits) == (1, 4, 3 + 8 + 3 + 4)
    @test costs.report_cells == entries(trial)
    @test pair[1].x[1] == [1, 1] && still == zeros(4)

    # An empty step takes no pending event. It works with and without deadlines. Its report
    # holds 7 numbers of 3 particles, 4 fields in 4 cells, 3 nodes and 4 entries of lists.
    # Deadlines add 4 numbers, and their schedule adds two intervals of each species and the
    # budget.
    species, nominal = charged_pair(), (interval = (1 / 2, 0.0), budget = 8)
    species[1].x[1] .= [7 / 2, 0]
    for (options, count) in ((;) => 44, (; nominal, pending = (0.0, 0.0)) => 53)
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
        @test (held.costs.deposits, held.costs.report_cells) == (3, count)
        @test haskey(held, :decisions) == haskey(options, :nominal)
    end
end

@testset "The sum over a step refuses rows that do not belong together" begin
    g, still, meter = grid(), zeros(4), H._ec_meter(control())
    fields, mobile = (Ex = still, Ey = still, Bz = still), [true, false]
    # The particles change their nodes at the end of the first row, but not in the second one.
    rows = empic1d_ngp_macro(g, charged_pair(), nothing, fields, 1, control(); mobile).accepted
    row = first(rows)
    jump = row.result.jump
    @test last(rows).result.jump === nothing
    for (; result, costs, localization) in rows
        @test costs.report_cells == entries(result) + 1
        @test result.plan.phase.evaluations == localization.evaluations > 0
    end
    # A summed spectrum is off by its largest distance from the sum over all jumps.
    spectra = map((jump.charge_delta, Q.(jump.impulse))) do values
        spectrum = H._empic1d_jump_spectrum(values, g, meter)
        spectrum[2] += 1
        return spectrum
    end
    closure = H._empic1d_ngp_macro_fft_closure(g, rows, spectra..., meter)
    @test closure == (charge = 1 // 4, divergence = Q(imag(g.ik[1][2])) / 4)

    # A jump there and back moves no charge in total. The scale still counts both of them.
    result = row.result
    returned = (; jump..., charge_before = jump.charge_after, charge_after = still)
    returned = (; returned..., charge_delta = -jump.charge_delta, impulse = -jump.impulse)
    phase = (; result.phase..., charge = still)
    back = (; result = (; result..., smooth = nothing, jump = returned, phase))
    receipt = H._empic1d_ngp_macro_continuity(g, still, still, (row, back), meter)
    @test (receipt.scale, receipt.observed_scale) == (2 * jump.continuity.scale, 0)

    # The currents of these two jumps balance their charges exactly. In the sum of both, the
    # transform loses the small numbers next to 1 and -1, and the bound includes this error.
    k, tiny = Q(imag(g.ik[1][2])), Q(2)^-60
    function move(before, after, impulse, scale)
        admitted = (;
            charge_before = before,
            charge_after = after,
            charge_delta = Q.(after) .- Q.(before),
            impulse,
            continuity = (; residual = 0, scale, bound = 0),
            dc_charge = (; admission = (; bound = 0)),
            excluded = (; impulse = (; bound = 1)),
        )
        return (; result = (; smooth = nothing, jump = admitted, phase = (; charge = after)))
    end
    old, new = Float64.(k .* [1, -1, 0, 0]), Float64.(k * tiny .* [1 // 2, -1, -1 // 2, 1])
    moves = (
        move(old, still, [1.0, 1, 0, 0], k / 4),
        move(still, new, Float64.([0, 0, 2tiny, tiny]), k * tiny / 2),
    )
    receipt = H._empic1d_ngp_macro_continuity(g, old, new, moves, meter)
    @test receipt.fft_closure == (charge = 0, divergence = k * tiny / 2)
    @test receipt.absolute == receipt.bound == k * tiny / 2
    @test (receipt.dc.impulse, receipt.nyquist.impulse) == ((2 + 3tiny) / 4, tiny / 4)

    leaking = grid()
    leaking.ik[1][1] = 1im
    add(row; cells = g, last = [-2.0, 1, 0, 1]) =
        () -> H._empic1d_ngp_macro_continuity(cells, still, last, (row,), meter)
    altered(value, path...) = add(put(value, :result, path...)(row))
    function record(time, jump = nothing)
        changed, accepted = Set{Tuple{Int,Int,UInt64}}(), (; phase = (; source_time = time), jump)
        return () -> foreach(_ -> H._empic1d_ngp_macro_record!(changed, accepted, 1), 1:2)
    end
    again = (; crossings = [(population = 1, particle = 2, id = UInt64(3))])
    check_inputs(
        "a derivative with zero DC" => add(row; cells = leaking),
        "smooth macro charge or current differs" =>
            altered([1.0, 0, 0, 0], :smooth, :high, :fields, :Jx),
        "jump has a different opening charge" => altered(ones(4), :jump, :charge_before),
        "jump charge delta differs" => altered(zeros(Q, 4), :jump, :charge_delta),
        "row has a different closing charge" => altered(still, :phase, :charge),
        "endpoint charge does not telescope" => add(row; last = still),
        "differs from its accepted receipt" => altered(2 .* jump.impulse, :jump, :impulse),
        "DC charge or jump leakage exceeds" => altered(jump.impulse .+ 1, :jump, :impulse),
        "Nyquist impulse exceeds" => altered(jump.impulse .+ ALTERNATING, :jump, :impulse),
        "source clock moved backward" => record(0),
        "made no source progress" => record(1),
        "changed owner twice at one source time" => record(1, again),
        "work history is discontinuous" => () -> H._empic1d_ngp_macro_work([row, row]),
        "must carry an accepted smooth interval" => () -> H._planar_ngp_final_current([]),
    )
end
