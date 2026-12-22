# Ordered particle species with the complete Maxwell equations. The species share each field
# step, take dividing strides of it, or follow persistent deadlines of their own.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
struct OtherShape <: H.ShapeFunction end

electric(es::EMPIC) = es.E
electric(es::EMPIC1D) = (es.Ex, es.Ey, zero(es.Ex))
magnetic(es::EMPIC) = es.B
magnetic(es::EMPIC1D) = (zero(es.Bz), zero(es.Bz), es.Bz)
cross(a, b) = ntuple(3) do c
    i, j = mod1(c + 1, 3), mod1(c + 2, 3)
    return a[i] * b[j] - a[j] * b[i]
end
grid(Model) = Model === EMPIC1D ? FourierGrid((4,), (4.0,)) : FourierGrid((4, 4), (4.0, 4.0))

# Uniform electrons, ions and fixed charges in uniform fields. The planar model has no v_z.
const LIGHT, CHARGE, MASS, DENSITY = 2.5, [-1.0, 1.0, 0.5], [1.0, 4.0, 1.0], [1.0, 0.75, 0.25]
const PLANAR = (
    E = (0.0, 0.25, 0.0),
    B = (0.0, 0.0, 1.0),
    v = [(1.2, -0.9, 0.0), (-0.3, 0.6, 0.0), (0.0, 0.0, 0.0)],
)
const SPATIAL = (
    E = (0.125, 0.25, -0.5),
    B = (0.5, -0.25, 1.0),
    v = [(1.2, -0.9, 0.6), (-0.3, 0.6, 0.2), (0.0, 0.0, 0.0)],
)

gamma(u, c) = sqrt(1 + sum(abs2, u) / c^2)

# Half of the electric impulse, a rotation about B by 2*atan(q*B*T/(2*gamma*m)), and the
# other half. T is the duration times q/m.
function kick(u, E, B, T, c)
    w = u .+ T / 2 .* E
    along = sum(w .* B) / sum(abs2, B) .* B
    angle = 2atan(T / 2 * hypot(B...) / gamma(w, c))
    turned = cos(angle) .* (w .- along) .+ sin(angle) / hypot(B...) .* cross(w, B)
    return along .+ turned .+ T / 2 .* E
end

# Uniform beams stay uniform, so their complete motion reduces to a few numbers. A species is
# kicked when its interval is over, from the middle of that interval to the middle of the next
# one. In between all species drift, and E loses sum(q*n*v) times the elapsed time. A field
# interval ends at an equal part of the step or at a deadline of a species.
function reference(count, start, c)
    E, time, last, next = start.E, 0.0, zeros(count), zeros(count)
    u = [v ./ sqrt(1 - sum(abs2, v) / c^2) for v in start.v[1:count]]
    x = [(0.0, 0.0, 0.0) for _ in u]
    velocity() = [w ./ gamma(w, c) for w in u]
    return function (dt, parts, longest, limits = nothing)
        partition = [time + k * dt / parts for k = 1:parts]
        edges, kicks = [time], Tuple{Int,Float64}[]
        while time < partition[end]
            for i = 1:count
                longest[i] > 0 && next[i] == time || continue
                interval, rate, v = longest[i], CHARGE[i] / MASS[i], velocity()[i]
                if limits !== nothing && i == 1
                    # The electrons halve their interval until all three bounds hold.
                    next[i] > last[i] && (interval = min(interval, 2 * (next[i] - last[i])))
                    bound = min(
                        limits.rotation / sum(abs, start.B),
                        limits.electric * LIGHT / sum(abs, E),
                        limits.travel / sum(abs, v),
                    )
                    interval /= 2.0^max(0, ceil(Int, log2(interval / bound)))
                end
                if next[i] == last[i]
                    # The loaded velocity belongs to the middle of the first kick.
                    u[i] = u[i] .- rate * interval / 2 .* (E .+ cross(v, start.B))
                    last[i] = -interval
                end
                duration = (next[i] - last[i] + interval) / 2
                u[i] = kick(u[i], E, start.B, rate * duration, c)
                last[i], next[i] = time, time + interval
                push!(kicks, (i, time))
            end
            edge = minimum(filter(>(time), [partition; next]))
            for (i, v) in enumerate(velocity())
                x[i] = x[i] .+ (edge - time) .* v
                E = E .- (edge - time) * CHARGE[i] * DENSITY[i] .* v
            end
            time = edge
            push!(edges, time)
        end
        offsets = [longest[i] > 0 ? (last[i] + next[i]) / 2 - time : 0.0 for i = 1:count]
        return (; time, x, u, v = velocity(), E, offsets, edges, kicks, last, next)
    end
end

const LIMITS = (rotation = 1.0, electric = 1.0, travel = 1.0, growth = 2.0)
const OPTIONS = (
    scalar = (;),
    common = (;),
    strides = (; species_stride = [1, 1, 0]),
    calendar = (; species_dt = [1, 1, 0], event_budget = 64),
    adaptive = (;
        species_dt = [1, 1, 0],
        event_budget = 64,
        species_adaptive = [true, false, false],
        species_dt_min = [2.0^-10, 0, 0],
        schedule_limits = LIMITS,
    ),
)
# Each step has a length, a number of equal parts and the longest interval of each species.
const PROGRAMS = (
    scalar = [(1 / 4, 2, [1 / 8, 1 / 4]), (1 / 16, 1, [1 / 16, 1 / 16])],
    common = [(1 / 4, 2, [1 / 8, 1 / 8, 0]), (1 / 16, 1, [1 / 16, 1 / 16, 0])],
    strides = [(3 / 16, 6, [1 / 16, 3 / 32, 0]), (1 / 8, 4, [1 / 8, 1 / 16, 0])],
    calendar = [
        (3 / 32, 1, [1 / 16, 5 / 32, 0]),
        (1 / 16, 4, [3 / 32, 3 / 16, 0]),
        (1 / 32, 1, [3 / 32, 3 / 16, 0]),
    ],
    # First each of the three bounds is the shortest one, then the growth by a factor of two.
    adaptive = [
        (1 / 4, 1, [1 / 4, 1 / 4, 0], merge(LIMITS, (; rotation = 0.07))),
        (1 / 4, 1, [1 / 4, 1 / 4, 0], merge(LIMITS, (; electric = 0.02))),
        (1 / 4, 1, [1 / 4, 1 / 4, 0], merge(LIMITS, (; travel = 0.07))),
        (1 / 4, 1, [1 / 4, 1 / 4, 0], LIMITS),
    ],
)

function build(Model, kind; relativistic = false, options...)
    g, start = grid(Model), Model === EMPIC1D ? PLANAR : SPATIAL
    species = map(1:(kind === :scalar ? 2 : 3)) do i
        ps = ParticleSet{length(g.n),Float64}(prod(g.n); q = CHARGE[i], m = MASS[i])
        load_lattice!(ps, zero.(g.L), g.L, g.n)
        foreach((v, value) -> fill!(v, value), ps.v, start.v[i])
        return set_density_weight!(ps, DENSITY[i], g)
    end
    common = (; c = LIGHT, relativistic, OPTIONS[kind]..., options...)
    es = if kind === :scalar
        Model(g, 1; mobile = true, mi = MASS[2], common...)
    else
        background_charge = -sum(CHARGE .* DENSITY)
        Model(g, species; mobile = [true, true, false], background_charge, common...)
    end
    foreach((F, value) -> fill!(F, value), electric(es), start.E)
    foreach((F, value) -> fill!(F, value), magnetic(es), start.B)
    init_empic!(es, (kind === :scalar ? species : (species,))...)
    return es, species
end
advance!(es, species, dt) =
    step_empic!(es, (es.collection === nothing ? species : (species,))..., dt)
schedule!(es::EMPIC; options...) = set_empic_schedule!(es; options...)
schedule!(es::EMPIC1D; options...) = set_empic1d_schedule!(es; options...)
function configure!(es, kind, dt, parts, longest, limits...)
    if kind === :strides
        schedule!(es; n_sub = parts, species_stride = Int.(longest .* parts ./ dt))
    elseif kind in (:calendar, :adaptive)
        schedule_limits = kind === :adaptive ? only(limits) : nothing
        schedule!(es; n_sub = parts, species_dt = longest, schedule_limits)
    else
        es.n_sub = parts
    end
    return es
end

# The planar collection always owns strides.
const RUNS = filter(
    !=((EMPIC1D, :common)),
    [(Model, kind) for Model in (EMPIC1D, EMPIC) for kind in keys(PROGRAMS)],
)

@testset "Uniform beams follow their exact motion $run" for run in RUNS
    Model, kind = run
    for relativistic in (false, true)
        es, species = build(Model, kind; relativistic)
        start, c = Model === EMPIC1D ? PLANAR : SPATIAL, relativistic ? LIGHT : Inf
        advance = reference(length(species), start, c)
        origin, E, volume = map(ps -> map(copy, ps.x), species), start.E, prod(es.g.L)
        for (count, (dt, parts, longest, limits...)) in enumerate(PROGRAMS[kind])
            configure!(es, kind, dt, parts, longest, limits...)
            advance!(es, species, dt)
            now = advance(dt, parts, longest, limits...)
            h = now.edges[end] - now.edges[end-1]
            @test (es.time[], es.step[], es.last_dt[], es.last_sub_dt[]) == (now.time, count, dt, h)
            defect = 0.0
            for (field, value) in zip((electric(es)..., magnetic(es)...), (now.E..., start.B...))
                defect = max(defect, maximum(abs, field .- value))
            end
            for (i, ps) in enumerate(species), j = 1:3
                defect = max(defect, maximum(abs, ps.v[j] .- now.v[i][j]))
                j <= length(es.g.n) || continue
                moved = ps.x[j] .- origin[i][j] .- now.x[i][j]
                defect = max(defect, maximum(abs, rem.(moved, es.g.L[j], RoundNearest)))
            end
            @test defect <= 256eps()
            kind === :scalar && continue

            report = electromagnetic_diagnostics(es, species)
            @test report.velocity_time_offsets == now.offsets
            @test report.magnetic_time_offset == -h / 2
            @test report.particle_charge == -report.background_charge == -volume / 8
            @test report.net_charge == 0 && abs(report.deposited_charge) <= 64eps()
            mass = volume .* MASS .* DENSITY
            energy = sum(mass .* [sum(abs2, u) / (1 + gamma(u, c)) for u in now.u])
            @test report.kinetic ≈ energy rtol = 256eps()
            @test collect(report.momentum) ≈ sum(mass .* collect.(now.u)) rtol = 256eps()
            field = volume / 2 * (sum(abs2, now.E) + LIGHT^2 * sum(abs2, start.B))
            @test report.field ≈ field rtol = 256eps()
            @test report.total == report.kinetic + report.field
            kind === :strides && @test report.last_species_dt == -2 .* now.offsets
            kind in (:calendar, :adaptive) || continue

            @test (report.source_time, report.public_clock_defect) == (now.time, 0)
            @test report.last_kick == now.last && report.next_kick == now.next
            events = report.last_schedule_report
            @test events.edges == now.edges
            @test [(kick.species, kick.time) for kick in events.kicks] == now.kicks
            # B has no curl, so the current alone changes E and takes the energy of the field.
            for (impulse, change) in zip(events.impulse, E .- now.E)
                @test maximum(abs, impulse .- change) <= 256eps()
            end
            work = volume / 2 * (sum(abs2, E) - sum(abs2, now.E))
            @test events.work_used ≈ work atol = 256eps() * volume
            @test abs(events.field_defect) <= 256eps() * volume
            E = now.E
        end
    end
end

# test/models/empic.jl checks the scalar model against the discrete equations.
@testset "Scattered species move like the electrons and ions of the scalar model" begin
    schedules = (
        (1, (;)),
        (2, (; species_stride = [1, 2])),
        (2, (; species_dt = [1 / 8, 1 / 4], event_budget = 16)),
    )
    @testset "$Model $options" for Model in (EMPIC1D, EMPIC), (n_sub, options) in schedules
        g, rng = grid(Model), Xoshiro(0x5c)
        pair = map(((-1, 1, 7), (1, 4, 5))) do (q, m, count)
            ps = ParticleSet{length(g.n),Float64}(count; q, m)
            foreach((x, L) -> x .= L .* rand(rng, count), ps.x, g.L)
            foreach(v -> randn!(rng, v), Model === EMPIC1D ? ps.v[1:2] : ps.v)
            rand!(rng, ps.weight)
            return ps
        end
        species = collect(deepcopy(pair))
        scalar = Model(g, 1; mobile = true, mi = 4, n_sub)
        es = Model(g, species; neutrality = :neutralize, n_sub, options...)
        fields(model) = (electric(model)..., magnetic(model)...)
        foreach((a, b) -> copyto!(b, randn!(rng, a)), fields(es), fields(scalar))
        init_empic!(scalar, pair...)
        init_empic!(es, species)
        for _ = 1:2
            step_empic!(scalar, pair..., 1 / 4)
            step_empic!(es, species, 1 / 4)
        end
        current(model) = model isa EMPIC ? model.J : (model.Jx, model.Jy)
        particles(sets) = (array for ps in sets for array in (ps.x..., ps.v...))
        state(model, sets) = (fields(model)..., current(model)..., particles(sets)...)
        defects = map((a, b) -> maximum(abs, a .- b), state(es, species), state(scalar, pair))
        @test maximum(defects) <= 1e-12
        @test charge_conservation_residual(es, 1 / 4 / n_sub) <= 1e-12
        report = electromagnetic_diagnostics(es, species)
        @test report.neutralizing_charge == -report.particle_charge != 0
        @test report.net_charge == 0
    end
end

# At a node, a charge feels no force of its own. Two opposite charges there with the same
# velocity then have no effect, although each of their currents exceeds the number range.
@testset "Charges and currents are added over the species before rounding" begin
    @testset "$Model" for Model in (EMPIC1D, EMPIC)
        fields = map((0.0, floatmax())) do weight
            g = grid(Model)
            species = map([(1, weight, 2), (-1, weight, 2), (1, 1, 1 / 4)]) do (q, w, speed)
                ps = ParticleSet{length(g.n),Float64}(1; q)
                foreach(x -> fill!(x, 1), ps.x)
                fill!(ps.v[2], speed)
                fill!(ps.weight, w)
                return ps
            end
            es = Model(g, species; neutrality = :neutralize)
            init_empic!(es, species)
            step_empic!(es, species, 1 / 4)
            electric(es)
        end
        @test fields[1] == fields[2]
        @test any(!iszero, fields[1][2])
    end
end

@testset "Restart, rejected steps and invalid input" begin
    change(; values...) = state -> merge(state, values)
    within(name; values...) = state -> merge(state, (; name => merge(state[name], values)))
    function spoil(edit!)
        return state -> (edit!(state); state)
    end
    refused = (
        common = [
            "missing required fields" => state -> Base.structdiff(state, (; particle_layout = 1)),
            "collection checkpoint schema" => change(; integrator = :empic),
            "background_charge does not match" => change(; n0 = 1.0),
            "neutrality policy does not match" => change(; neutrality = :neutralize),
            "charge_rtol does not match" => change(; charge_rtol = 1.0),
            "mobility does not match" => change(; mobile = trues(3)),
            "relativistic flag must be Bool" => change(; relativistic = 1),
            "shape does not match" => change(; shape = TSC()),
            "c precision does not match" => change(; c = 2.5f0),
            "c must be" => change(; c = 0.0),
            "n_sub must be a positive Int" => change(; n_sub = 0),
            "initialized flag must be Bool" => change(; initialized = 1),
            "must be initialized" => change(; initialized = false),
            "fast timestep history is inconsistent" => change(; last_sub_dt = 1.0),
            "inconsistent with its completed clock" => change(; time = 1 / 16),
            "ordered one-based vector" => change(; species = nothing),
            "supported subluminal range" => spoil(state -> state.species[1].v[1][1] = LIGHT),
            "original stored zero velocity" => spoil(state -> state.species[3].v[1][1] = 1),
            "neutral total charge" => spoil(state -> state.species[1].weight[1] = 3),
            "fields must be finite" => spoil(state -> state.fields.E[1][1] = NaN),
            "fields must be independent" =>
                state -> within(:fields; B = state.fields.E)(state),
            "cannot contain schedule fields" => change(; species_stride = [1, 1, 0]),
            "requires an event-schedule destination" => change(; event_phase = nothing),
        ],
        strides = [
            "collection checkpoint polarization" => change(; polarization = :ex_ey),
            "checkpoint schedule policy" => change(; schedule_policy = 2),
            "positive divisors of n_sub" => change(; species_stride = [4, 1, 0]),
            "between previous fast and full" => change(; last_species_dt = [1.0, 1 / 16, 0]),
            "cannot contain schedule fields" => change(; schema_version = 1),
            "particles must not alias fields" => function (state)
                electrons = merge(state.species[1], (; x = (state.fields.Ey,)))
                return merge(state, (; species = [electrons, state.species[2:3]...]))
            end,
        ],
        calendar = [
            "without phase migration" => change(; schedule_policy = 1),
            "closed schema3 layout" => change(; remark = 1),
            "field inventory differs" => within(:fields; remark = 1),
            "phase layout differs" => within(:event_phase; primed = 1),
            "proposal layout differs" => within(:event_proposal; budget = 64.0),
            "roles must be independent" =>
                state -> within(:event_phase; next = state.event_phase.last)(state),
            "deadline/half phase differs" => spoil(state -> state.event_phase.next[1] += 1 // 64),
            "impulse/work differs" =>
                spoil(state -> state.event_phase.report.impulse[1][1] += 1 // 64),
        ],
    )
    cases = ((EMPIC, :common), (EMPIC1D, :strides), (EMPIC, :calendar))
    @testset "$Model $kind" for (Model, kind) in cases
        first_step = first(PROGRAMS[kind])
        function fresh(; relativistic = true)
            model = build(Model, kind; relativistic)
            configure!(first(model), kind, first_step...)
            return model
        end
        check_restart(
            fresh,
            (es, species) -> step_empic!(es, species, first(first_step));
            refused = refused[kind],
        )
        es, species = run = fresh()
        before = saved_state(run...)
        step_empic!(es, species, 0)
        @test isempty(differences(saved_state(run...), before))
        # The electrons have their first kick when the velocity of the ions overflows.
        es, (electrons, ions, _) = run = fresh(; relativistic = false)
        electrons.weight ./= 4
        fill!(ions.weight, 0)
        ions.q, ions.m = floatmax(), floatmin()
        init_empic!(run...)
        check_rejected(() -> step_empic!(run..., 1 / 4), "exceeds the range", run...)
    end

    # A file without strides continues with a kick of every species in each field interval.
    plain, strided = build(EMPIC, :common; n_sub = 2), build(EMPIC, :strides)
    mktempdir() do directory
        path = joinpath(directory, "plain")
        step_empic!(plain..., 1 / 4)
        save_checkpoint(path, plain...)
        load_checkpoint!(strided..., path)
    end
    foreach(run -> step_empic!(run..., 1 / 8), (plain, strided))
    @test strided[1].E == plain[1].E && strided[1].time[] == plain[1].time[]
    @test all(a.v == b.v && a.x == b.x for (a, b) in zip(strided[2], plain[2]))

    # Without particles a uniform field does not change.
    for Model in (EMPIC1D, EMPIC)
        es, species = build(Model, :strides)
        empty = Model(es.g, species[1:0]; species_stride = Int[])
        fill!(electric(empty)[2], 1 / 2)
        init_empic!(empty, species[1:0])
        step_empic!(empty, species[1:0], 1 / 4)
        @test electromagnetic_diagnostics(empty, species[1:0]).total == prod(es.g.L) / 8
    end
end

@testset "Invalid options and altered collections are rejected" begin
    closed = (; mobile = [true, true, false], background_charge = 1 / 8)
    calendar = (; closed..., species_dt = [1, 1, 0], event_budget = 8)
    adaptive = (;
        calendar...,
        species_adaptive = [true, false, false],
        species_dt_min = [2.0^-10, 0, 0],
        schedule_limits = LIMITS,
    )
    for Model in (EMPIC1D, EMPIC)
        es, species = build(Model, :strides)
        other = ParticleSet{3,Float64}[]
        either(options; changes...) = () -> Model(es.g, species; options..., changes...)
        check_inputs(
            "require NGP, CIC, TSC or PCS" => either(closed; shape = OtherShape()),
            "neutrality must be" => either(closed; neutrality = :ignore),
            "typed vector matching the grid" => () -> Model(es.g, other),
            "one Boolean per species" => either(closed; mobile = [true]),
            "n_sub must be" => either(closed; n_sub = 0),
            "persistent n_sub must be" => either(calendar; n_sub = true),
            "background_charge must be" => either(closed; background_charge = NaN),
            "charge_rtol must be" => either(closed; charge_rtol = -1),
            "c must be" => either(closed; c = 0),
            "neutral total charge" => either(closed; background_charge = 0),
        )
    end

    es, species = build(EMPIC1D, :strides)
    electrons, ions, fixed = species
    with(options; changes...) = () -> EMPIC1D(es.g, species; options..., changes...)
    check_inputs(
        "must have one integer row" => with(closed; species_stride = [1]),
        "nonnegative integers" => with(closed; species_stride = [1.0, 1.0, 0.0]),
        "positive divisors of n_sub" => with(closed; species_stride = [2, 1, 0]),
        "fixed species strides must be zero" => with(closed; species_stride = [1, 1, 1]),
        "options require species_dt" => with(closed; event_budget = 8),
        "mutually exclusive" => with(calendar; species_stride = [1, 1, 0]),
        "exceeds persistent event budget" => with(calendar; n_sub = 9),
        "species_dt must have one row" => with(calendar; species_dt = [1]),
        "species_adaptive must have" => with(adaptive; species_adaptive = [true]),
        "species_dt_min must have" => with(adaptive; species_dt_min = [1]),
        "positive Int event_budget" => with(calendar; event_budget = 0),
        "must be finite and real" => with(calendar; species_dt = [Inf, 1, 0]),
        "disappears during conversion" => with(calendar; species_dt = [big"1e-400", 1, 0]),
        "mobile species_dt must be positive" => with(calendar; species_dt = [0, 1, 0]),
        "species_dt requires dt = 0 or" => with(calendar; species_dt = [floatmin(), 1, 0]),
        "adaptive rows require species_dt_min" => with(adaptive; species_dt_min = nothing),
        "no larger than its cap" => with(adaptive; species_dt_min = [2, 0, 0]),
        "species_dt_min requires dt = 0 or" => with(adaptive; species_dt_min = [floatmin(), 0, 0]),
        "nonadaptive species_dt_min rows" => with(adaptive; species_dt_min = [1, 1, 0]),
        "fixed species require zero intervals" => with(calendar; species_dt = [1, 1, 1]),
        "require explicit schedule_limits" => with(adaptive; schedule_limits = nothing),
        "requires rotation/electric" => with(adaptive; schedule_limits = (; growth = 2)),
        "growth at least one" =>
            with(adaptive; schedule_limits = merge(LIMITS, (; growth = 1 / 2))),
    )

    # Edit a new model, then advance it.
    function after(edit!, kind = :strides; act! = (model, sets) -> step_empic!(model, sets, 1 / 4))
        return function ()
            model, sets = build(EMPIC1D, kind)
            edit!(model, sets)
            return act!(model, sets)
        end
    end
    limited(; travel = 1e-6, options...) = after(:adaptive) do es, _
        set_empic1d_schedule!(es; schedule_limits = merge(LIMITS, (; travel)), options...)
    end
    read_only = map(species) do ps
        x = map(Base.Experimental.Const, ps.x)
        return ParticleSet{1,Float64}(x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    scalar, idle = EMPIC1D(es.g, 1), EMPIC1D(es.g, species; closed...)
    calm, (plain, parts) = first(build(EMPIC1D, :calendar)), build(EMPIC, :common; n_sub = 2)
    rows = [1, 1, 0]
    check_inputs(
        "supporting ordinary writes" => () -> EMPIC1D(es.g, read_only; closed...),
        "storage type changed" => () -> init_empic!(es, read_only),
        "require an electromagnetic collection state" => () -> step_empic!(scalar, species, 1),
        "requires its ordered species vector" => () -> init_empic!(es, electrons, ions),
        "before stepping" => () -> step_empic!(idle, species, 1),
        "before diagnostics" => () -> electromagnetic_diagnostics(idle, species),
        "count must match mobility flags" => () -> step_empic!(es, species[1:2], 1),
        "membership/order changed" => () -> step_empic!(es, [ions, electrons, fixed], 1),
        "substep dt/n_sub requires dt = 0" => () -> step_empic!(plain, parts, 2floatmin()),
        "specified per population" => after((es, _) -> es.mobile = true),
        "share its owning grid" => after((es, _) -> es.g = grid(EMPIC1D)),
        "public and staged fields must not alias" => after((es, _) -> es.Ex = es.Ey),
        "must not alias Fourier storage" => after((es, _) -> es.Ex = es.g.kfull[1]),
        "gather storage must be independent" => after((es, _) -> es.Exp = es.Ey),
        "clock storage must be independent" => after((es, _) -> es.last_dt = es.time),
        "schedule storage must be independent" => after() do es, _
            schedule = es.collection.schedule
            schedule.last_species_dt = schedule.new_species_dt
        end,
        "components must not alias" => after((_, sets) -> sets[1].x = (sets[1].v[1],)),
        "must have independent storage" => after((_, sets) -> sets[1].weight = sets[2].weight),
        "must not alias solver storage" => after((es, sets) -> sets[1].x = (es.Ex,)),
        "must not alias staged particles" =>
            after((es, sets) -> sets[1].x = es.collection.staged[1].x),
        "must not alias midpoint storage" =>
            after((es, sets) -> sets[1].x = es.collection.midpoints[1]),
        "weights must be finite and nonnegative" => after((_, sets) -> sets[1].weight[1] = -1),
        "zero velocity" => after((_, sets) -> sets[3].v[1][1] = 1),
        "stored v_z = 0" => after((_, sets) -> sets[1].v[3][1] = 1),
        "physical fields must be finite" => after((es, _) -> es.Ey[1] = NaN),
        "electromagnetic fields must be finite" =>
            after((es, _) -> es.Ey[1] = NaN; act! = init_empic!),
        "source/field/clock changed" => after((es, _) -> es.Ey[1] = 1, :calendar),
        "source/phase/provenance changed" => after((_, sets) -> sets[1].x[1][1] = 1, :calendar),
        "event/counter budget exhausted" =>
            after((es, _) -> set_empic1d_schedule!(es; event_budget = 2), :calendar),
        "below species_dt_min" => limited(),
        "halving budget exhausted" =>
            limited(; event_budget = 2, species_dt_min = [2.0^-40, 0, 0]),
        "explicit species_stride before" => () -> set_empic_schedule!(plain; species_stride = rows),
        "require construction with species_dt" =>
            () -> set_empic1d_schedule!(es; species_dt = rows),
        "do not use species_stride" => () -> set_empic1d_schedule!(calm; species_stride = rows),
        "error-control owner" => () -> set_empic1d_schedule!(es; error_control = (;)),
        "positive Int for persistent" => () -> set_empic1d_schedule!(calm; n_sub = 0),
        "exceeds persistent event budget" => () -> set_empic1d_schedule!(calm; n_sub = 65),
        "n_sub must be positive and fit Int" => () -> set_empic1d_schedule!(es; n_sub = 0),
    )
end
