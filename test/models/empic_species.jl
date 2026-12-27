# Ordered particle species with the complete Maxwell equations. The species share each field
# step, take dividing strides of it, or follow persistent deadlines of their own.
using HybridPlasmaPIC, Random, Test, Main.TestSupport, Serialization
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/four_cells.jl")
include("support/saved_states.jl")
struct OtherShape <: H.ShapeFunction end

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
# interval ends at an equal part of the step or at a deadline of a species. No cell is shorter
# than `side`.
function reference(count, start, c, side)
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
                if limits !== nothing && i == 2
                    # The ions halve their interval until all three bounds hold.
                    previous = next[i] - last[i]
                    previous > 0 && (interval = min(interval, limits.growth * previous))
                    bound = min(
                        limits.rotation / sum(abs, rate .* start.B),
                        limits.electric * LIGHT / sum(abs, rate .* E),
                        limits.travel * side / sum(abs, v),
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
        species_adaptive = [false, true, false],
        species_dt_min = [0, 2.0^-10, 0],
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
    # First each of the three bounds is the shortest one, then the growth by a factor of 3/2.
    adaptive = [
        (1 / 4, 1, [1 / 4, 1 / 4, 0], merge(LIMITS, (; rotation = 0.02))),
        (1 / 4, 1, [1 / 4, 1 / 4, 0], merge(LIMITS, (; electric = 0.004))),
        (1 / 4, 1, [1 / 4, 1 / 4, 0], merge(LIMITS, (; travel = 0.07))),
        (1 / 4, 1, [1 / 4, 1 / 4, 0], merge(LIMITS, (; growth = 3 / 2))),
    ],
)

function build(Model, kind; relativistic = false, options...)
    g, start = cells(Model), Model === EMPIC1D ? PLANAR : SPATIAL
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
        advance = reference(length(species), start, c, minimum(es.g.dx))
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

# test/models/empic.jl checks the scalar model against the discrete equations. Tracers have no
# charge, so they fly straight and change nothing.
@testset "Scattered species move like the electrons and ions of the scalar model" begin
    schedules = (
        (NGP(), 1, (;)),
        (TSC(), 2, (; species_stride = [1, 2, 1])),
        (PCS(), 2, (; species_dt = [1 / 8, 1 / 4, 1 / 8], event_budget = 16)),
    )
    @testset "$Model, $T, $shape" for Model in (EMPIC1D, EMPIC),
        T in (Float32, Float64),
        (shape, n_sub, options) in schedules

        g, rng, tolerance = cells(Model, T), Xoshiro(0x5c), 1e-12 * eps(T) / eps()
        pair, (tracers, _) = scattered(rng, g, 4), scattered(rng, g, 4)
        tracers.q = 0
        start = deepcopy([pair..., tracers])
        scalar = Model(g, 1; mobile = true, mi = 4, n_sub, shape)
        fields(model) = (electric(model)..., magnetic(model)...)
        waves = map(field -> randn(rng, size(field)), fields(scalar))
        foreach(copyto!, fields(scalar), waves)
        init_empic!(scalar, pair...)
        foreach(_ -> step_empic!(scalar, pair..., 1 / 4), 1:2)
        particles(sets) = (array for ps in sets for array in (ps.x..., ps.v...))
        state(model, sets) = (fields(model)..., current(model)..., particles(sets)...)
        for order in ([1, 2, 3], [3, 1, 2])
            species = deepcopy(start[order])
            rows = map(value -> value isa Vector ? value[order] : value, options)
            es = Model(g, species; neutrality = :neutralize, n_sub, shape, rows...)
            foreach(copyto!, fields(es), waves)
            init_empic!(es, species)
            foreach(_ -> step_empic!(es, species, 1 / 4), 1:2)
            electrons, ions, passive = species[invperm(order)]
            states = (state(es, (electrons, ions)), state(scalar, pair))
            @test maximum(map((a, b) -> maximum(abs, a .- b), states...)) <= tolerance
            @test passive.v == tracers.v
            for (x, origin, v, L) in zip(passive.x, tracers.x, tracers.v, g.L)
                @test maximum(abs, rem.(x .- origin .- v ./ 2, L, RoundNearest)) <= tolerance
            end
            @test charge_conservation_residual(es, 1 / 4 / n_sub) <= tolerance
            report = electromagnetic_diagnostics(es, species)
            @test report.neutralizing_charge == -report.particle_charge != 0
            @test report.net_charge == 0
        end
    end
end

# At a node, a charge feels no force of its own. Opposite charges there with the same velocity
# then have no effect, although the densities and currents of each species exceed the number
# range. One more electron makes the field.
@testset "Charges and currents are added over the species before rounding" begin
    @testset "$Model, scalar = $scalar" for Model in (EMPIC1D, EMPIC), scalar in (false, true)
        fields = map((0.0, 3 / 4 * floatmax())) do density
            g = cells(Model)
            species = map([(-1, [density, density, 1]), (1, [density, density, 0])]) do (q, n)
                ps = ParticleSet{length(g.n),Float64}(3; q)
                foreach(fill!, ps.x, g.dx)
                foreach(v -> v .= [4, 4, 1 / 4], ps.v[1:2])
                ps.weight .= n .* prod(g.dx)
                return ps
            end
            es =
                scalar ? Model(g, 1; mobile = true, mi = 1) :
                Model(g, species; neutrality = :neutralize)
            sets = scalar ? species : (species,)
            init_empic!(es, sets...)
            step_empic!(es, sets..., 1 / 4)
            electric(es)[1:2]
        end
        for (ordinary, extreme) in zip(fields...)
            @test maximum(abs, extreme .- ordinary) <= 16eps() * maximum(abs, ordinary) != 0
        end
    end
end

@testset "The first charges and magnetic fields agree: $Model" for Model in (EMPIC1D, EMPIC)
    es, species = build(Model, :strides)
    species[1].x[1][1] += es.g.L[1] / 16
    init_empic!(es, species)
    @test es.rho_np1 == es.rho_n && maximum(abs, es.rho_n) > 1e-2
    # The planar model keeps its centered field private.
    @test Model === EMPIC1D || es.Bc == es.B
end

@testset "Pending species keep their deadlines across field thirds" begin
    run = build(EMPIC1D, :calendar; n_sub = 3)
    advance!(run..., 1 / 8)
    schedule!(first(run); species_dt = [1 / 2, 3 / 4, 0])
    advance!(run..., 1 / 8)
    saved = H._checkpoint_state(run...)
    phase = saved.event_phase
    @test phase.report.edges[2] == 1 // 6
    @test isempty(phase.report.kicks)
    @test (phase.last[1], phase.next[1]) == (0, 1)
    H._restore_checkpoint_state!(run..., saved)

    # The next kick lies beyond both macros. Moving its whole interval in
    # both records preserves the last field partition and the interval length.
    function moved(amount)
        shift(path...) = put(t -> t + amount, :event_phase, path..., 1)
        row(path...) = shift(path..., :last) ∘ shift(path..., :next)
        return row() ∘ row(:report, :initial)
    end
    # Translating all the field edges together also preserves the durations.
    function translated(amount)
        later(t) = t + amount
        report(change, key) = put(change, :event_phase, :report, key)
        return put(later, :event_phase, :time) ∘ report(later, :start) ∘ report(later, :finish) ∘
               report(edges -> later.(edges), :edges)
    end
    origin = "source origin differs from its macro history"
    check_damage(
        run,
        "deadline/half phase differs" => moved(1 // 48),
        "deadline/half phase differs" => moved(-1 // 16),
        origin => translated(1 // 48),
        origin => translated(Q(2.0^-80)),
    )
end

@testset "A previous field partition must accommodate every retained kick" begin
    for Model in (EMPIC1D, EMPIC)
        es, species = build(Model, :strides; n_sub = 2, species_stride = [1, 2, 0])
        step_empic!(es, species, 1 / 4)
        # The current proposal can have no relation to the preceding two fields.
        schedule!(es; n_sub = 3, species_stride = [3, 1, 0])
        saved = H._checkpoint_state(es, species)
        bad = "prior kick interval has no admissible stride"
        # The forged intervals divide perfectly, but even the largest possible
        # opening of the final addition cannot advance to the saved time.
        h = eps(saved.time) / 16
        @test prevfloat(saved.time) + h < saved.time
        stalled(s) = (; s..., last_dt = 2h, last_sub_dt = h, last_species_dt = [h, 2h, 0])
        check_damage(
            (es, species),
            bad => put(3 / 16, :last_species_dt, 2),
            bad => put(1 / 8, :time),
            bad => stalled,
        )
        es, species = build(Model, :strides)
        H._restore_checkpoint_state!(es, species, saved)
        @test electromagnetic_diagnostics(es, species).last_species_dt == [1 / 8, 1 / 4, 0]
        es.collection.schedule.last_species_dt[2] = 3 / 16
        @test_throws bad step_empic!(es, species, 1 / 4)
        @test_throws bad H._checkpoint_state(es, species)
    end
    # Adjacent large counts round to the same Float32 divisor. Only the
    # second is divisible by 97, and only the first by 2.
    full = 1.5f0
    fast = full / (2^24)
    odd = full / 97
    @test full / (2^24 + 1) == fast
    @test H._empic_dividing_history(Float32[odd], full, fast, 2.0f0)
    @test !H._empic_dividing_history(Float32[odd, full/2], full, fast, 2.0f0)
    for T in (Float32, Float64)
        # At half a spacing the odd predecessor rounds up to the even target.
        # No predecessor can round to that odd value in a preceding addition.
        target = T(1.5)
        tie = eps(target) / 2
        @test H._empic_dividing_history((), tie, tie, target)
        @test !H._empic_dividing_history((), 2tie, tie, target)
        # Nonzero origins are legal. The represented clock need not equal
        # the sum of this origin and the requested macro duration.
        h = T(0.1)
        time = foldl((x, _) -> x + h, 1:10; init = T(2))
        @test time != T(3)
        @test H._empic_dividing_history((), one(T), h, time)
    end
    plain = build(EMPIC, :common; n_sub = 2)
    step_empic!(plain..., 1 / 4)
    check_damage(plain, "no admissible previous field count" => put(3 / 16, :last_sub_dt))
end

@testset "Moving charge at every fast interval, including skipped ion kicks" begin
    for Model in (EMPIC1D, EMPIC)
        g = cells(Model)
        initial = collect(scattered(Xoshiro(0x89), g, 4))
        function advance(options)
            sets = deepcopy(initial)
            es = Model(g, sets; n_sub = 4, neutrality = :neutralize, options...)
            init_empic!(es, sets)
            step_empic!(es, sets, 1 / 4)
            return es, sets
        end
        fast, a = advance((; species_stride = [1, 4]))
        timed, b = advance((; species_dt = [1 / 16, 1 / 4], event_budget = 16))
        @test electric(fast) == electric(timed) && magnetic(fast) == magnetic(timed)
        @test all(p.x == q.x && p.v == q.v for (p, q) in zip(a, b))
        report = electromagnetic_diagnostics(timed, b).last_schedule_report
        @test report.intervals == fill(1 / 16, 4)
        @test count(k -> k.species == 2, report.kicks) == 1
        for segment in report.segments
            delta = segment.rho_after .- segment.rho_before
            # Remove only the unrepresented Nyquist corners. Keep the DC
            # residual. Four cells make the scaled central difference exact.
            represented = delta .- hidden(delta) .+ sum(delta) / length(delta)
            div = sum(slope(segment.current[d], d, g) for d = 1:length(g.n))
            @test maximum(abs, represented) > 1e-4
            @test maximum(abs, represented .+ div ./ 16) <= 1e-12
        end
    end
end

@testset "Saved continuity belongs to each actual segment" begin
    for Model in (EMPIC1D, EMPIC)
        es, species = build(Model, :calendar; n_sub = 2, species_dt = [1 / 8, 3 / 16, 0])
        step_empic!(es, species, 1 / 4)
        bad = "persistent continuity differs"
        check_damage(
            (es, species),
            bad => put(0.5, :event_phase, :report, :continuity, 1),
            bad => put(0.5, :event_phase, :report, :continuity, 3),
        )
        es.collection.schedule.phase.report.continuity[1] = 0.5
        @test_throws bad electromagnetic_diagnostics(es, species)
        @test_throws bad H._checkpoint_state(es, species)
    end
end

@testset "Persistent restart cannot introduce a charge jump" begin
    in_directory() do directory
        path, meta = joinpath(directory, "state"), capture_metadata(; rng_seed = 1)
        for Model in (EMPIC1D, EMPIC)
            run = build(Model, :calendar)
            seed = H._checkpoint_state(run...)
            step_empic!(run..., 1 / 16)
            saved = H._checkpoint_state(run...)
            step_empic!(run..., 1 / 16)
            # Both markers contribute charge. Moving one preserves the exact
            # total, every deadline and every recorded segment residual.
            for (state, row) in ((seed, 1), (saved, 1), (saved, 3))
                stale = put(raise, :species, row, :x, 1, 1)(state)
                message = "persistent ending charge"
                serialize(path, stale)
                check_rejected(() -> load_checkpoint!(run..., path), message, run...)
                save_run(path, stale, meta)
                check_rejected(() -> load_archive!(run..., path), message, run...)
            end
            message = "persistent step-zero"
            original = seed.fields.rho_n[1]
            seed.fields.rho_n[1] += 1
            @test_throws message H._restore_checkpoint_state!(run..., seed)
            seed.fields.rho_n[1] = original
            J = Model === EMPIC1D ? seed.fields.Jx : seed.fields.Jraw[1]
            J[1] += 1
            @test_throws message H._restore_checkpoint_state!(run..., seed)
        end
    end
end

@testset "Restart, rejected steps and invalid input" begin
    add(; values...) = state -> (; state..., values...)
    later(time) = time + 1 // 64
    refused = (
        common = [
            "missing required fields" =>
                state -> Base.structdiff(state, (; particle_layout = 1)),
            "collection checkpoint schema" => put(:empic, :integrator),
            "background_charge does not match" => put(1.0, :n0),
            "neutrality policy does not match" => put(:neutralize, :neutrality),
            "charge_rtol does not match" => put(1.0, :charge_rtol),
            "mobility does not match" => put(trues(3), :mobile),
            "relativistic flag must be Bool" => put(1, :relativistic),
            "shape does not match" => put(TSC(), :shape),
            "c precision does not match" => put(2.5f0, :c),
            "c must be" => put(0.0, :c),
            "n_sub must be a positive Int" => put(0, :n_sub),
            "initialized flag must be Bool" => put(1, :initialized),
            "must be initialized" => put(false, :initialized),
            "fast timestep history is inconsistent" => put(1.0, :last_sub_dt),
            "inconsistent with its completed clock" => put(1 / 16, :time),
            "ordered one-based vector" => put(nothing, :species),
            "supported subluminal range" => put(LIGHT, :species, 1, :v, 1, 1),
            "original stored zero velocity" => put(1.0, :species, 3, :v, 1, 1),
            "neutral total charge" => put(3.0, :species, 1, :weight, 1),
            "fields must be finite" => put(E -> NaN * E, :fields, :E, 1),
            "fields must be independent" => state -> put(state.fields.E, :fields, :B)(state),
            "cannot contain schedule fields" => add(; species_stride = [1, 1, 0]),
            "requires an event-schedule destination" => add(; event_phase = nothing),
        ],
        strides = [
            "collection checkpoint polarization" => put(:ex_ey, :polarization),
            "checkpoint schedule policy" => put(2, :schedule_policy),
            "positive divisors of n_sub" => put([4, 1, 0], :species_stride),
            "requires a dividing stride" => put(3 / 64, :last_species_dt, 1),
            "between previous fast and full" => put(1.0, :last_species_dt, 1),
            "must match population count" => put([1 / 16], :last_species_dt),
            "cannot contain schedule fields" => put(1, :schema_version),
            "particles must not alias fields" =>
                state -> put((state.fields.Ey,), :species, 1, :x)(state),
        ],
        calendar = [
            "without phase migration" => put(1, :schedule_policy),
            "closed schema3 layout" => add(; remark = 1),
            "field inventory differs" => put(add(; remark = 1), :fields),
            "exceeds its saved event budget" => put(65, :n_sub),
            "phase layout differs" => put(1, :event_phase, :primed),
            "proposal layout differs" => put(64.0, :event_proposal, :budget),
            "roles must be independent" =>
                state -> put(state.event_phase.last, :event_phase, :next)(state),
            "deadline/half phase differs" => put(later, :event_phase, :next, 1),
            "differs from its actual decisions" =>
                state -> put(later, :event_phase, :last, 1)(
                    put(later, :event_phase, :next, 1)(state),
                ),
            "checkpoint E1 axes" => put(E -> E[1:2, :], :fields, :E, 1),
            "ordinary grid arrays" => put(E -> view(E, axes(E)...), :fields, :E, 1),
            "report layout differs" => put(add(; remark = 1), :event_phase, :report),
            "report initial phase differs" =>
                put(NaN, :event_phase, :report, :initial, :interval, 1),
            "charge snapshots differ" => put(ρ -> NaN .* ρ, :event_phase, :report, :rho_start),
            "growth cap differs" => put(later, :event_phase, :report, :kicks, 1, :cap),
            "impulse/work differs" => put(p -> later.(p), :event_phase, :report, :impulse, 1),
            "persistent continuity differs" => put(0.5, :event_phase, :report, :continuity, 1),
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

    # Ordinary vectors take the particle count of the file, and views of fixed length refuse it.
    for kind in (:strides, :calendar)
        es, species = build(EMPIC, kind)
        step_empic!(es, species, 1 / 4)
        single = map(ps -> ParticleSet{2,Float64}(1; ps.q, ps.m), species)
        foreach((ps, density) -> fill!(ps.weight, density * prod(es.g.L)), single, DENSITY)
        fixed = map(single) do ps
            arrays = map(a -> view(copy(a), :), (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
            return ParticleSet{2,Float64}(arrays[1:2], arrays[3:5], arrays[6:8]..., ps.q, ps.m)
        end
        options = (; mobile = [true, true, false], background_charge = 1 / 8, OPTIONS[kind]...)
        mktempdir() do directory
            path = joinpath(directory, "file")
            save_checkpoint(path, es, species)
            other = EMPIC(es.g, single; options...)
            init_empic!(other, single)
            load_checkpoint!(other, single, path)
            foreach(run -> step_empic!(run..., 1 / 4), ((es, species), (other, single)))
            @test isempty(differences(saved_state(other, single), saved_state(es, species)))
            run = (EMPIC(es.g, fixed; options...), fixed)
            init_empic!(run...)
            check_rejected(() -> load_checkpoint!(run..., path), "cannot resize", run...)
        end
    end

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
            "requires its ordered species vector" => () -> init_empic!(es, species[1:2]...),
            "requires its ordered species vector" => () -> step_empic!(es, species[1:2]..., 1),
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
        "before conversion" =>
            with(calendar; species_dt = [prevfloat(BigFloat(2floatmin())), 1, 0]),
        "adaptive rows require species_dt_min" => with(adaptive; species_dt_min = nothing),
        "no larger than its cap" => with(adaptive; species_dt_min = [2, 0, 0]),
        "species_dt_min requires dt = 0 or" => with(adaptive; species_dt_min = [floatmin(), 0, 0]),
        "before conversion" =>
            with(adaptive; species_dt_min = [prevfloat(BigFloat(2floatmin())), 0, 0]),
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
    limited(; travel = 1e-6, options...) =
        after(:adaptive) do es, _
            set_empic1d_schedule!(es; schedule_limits = merge(LIMITS, (; travel)), options...)
        end
    read_only = map(species) do ps
        x = map(Base.Experimental.Const, ps.x)
        return ParticleSet{1,Float64}(x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    # The field accelerates electrons so far that their speed rounds to that of light.
    function strong(Model)
        model, sets = build(Model, :strides; relativistic = true)
        fill!(electric(model)[1], 2.0^60)
        return () -> step_empic!(model, sets, 1 / 4)
    end
    scalar, idle = EMPIC1D(es.g, 1), EMPIC1D(es.g, species; closed...)
    calm, (plain, parts) = first(build(EMPIC1D, :calendar)), build(EMPIC, :common; n_sub = 2)
    rows = [1, 1, 0]
    check_inputs(
        "supporting ordinary writes" => () -> EMPIC1D(es.g, read_only; closed...),
        "storage type changed" => () -> init_empic!(es, read_only),
        "require an electromagnetic collection state" => () -> step_empic!(scalar, species, 1),
        "before stepping" => () -> step_empic!(idle, species, 1),
        "before diagnostics" => () -> electromagnetic_diagnostics(idle, species),
        "count must match mobility flags" => () -> step_empic!(es, species[1:2], 1),
        "membership/order changed" => () -> step_empic!(es, [ions, electrons, fixed], 1),
        "substep dt/n_sub requires dt = 0" => () -> step_empic!(plain, parts, 2floatmin()),
        "specified per population" => after((es, _) -> es.mobile = true),
        "share its owning grid" => after((es, _) -> es.g = cells(EMPIC1D)),
        "public and staged fields must not alias" => after((es, _) -> es.Ex = es.Ey),
        "must not alias Fourier storage" => after((es, _) -> es.Ex = es.g.kfull[1]),
        "gather storage must be independent" => after((es, _) -> es.Exp = es.Ey),
        "gather storage must be independent" => after((es, _) -> es.Eyp = es.Exp = [0.0]),
        "n_sub must be ≥ 1" => after((es, _) -> es.n_sub = 0),
        "clock storage must be independent" => after((es, _) -> es.last_dt = es.time),
        "schedule storage must be independent" => after() do es, _
            schedule = es.collection.schedule
            schedule.last_species_dt = schedule.new_species_dt
        end,
        "schedule storage must be independent" => after(:calendar) do es, sets
            step_empic!(es, sets, 1 / 4)
            es.Ey = es.collection.schedule.phase.report.rho_start
        end,
        "components must not alias" => after((_, sets) -> sets[1].x = (sets[1].v[1],)),
        "must have independent storage" => after((_, sets) -> sets[1].weight = sets[2].weight),
        "must not alias solver storage" => after((es, sets) -> sets[1].x = (es.Ex,)),
        "must not alias staged particles" =>
            after((es, sets) -> sets[1].x = es.collection.staged[1].x),
        "must not alias midpoint storage" =>
            after((es, sets) -> sets[1].x = es.collection.midpoints[1]),
        "candidate arrays must be independent" =>
            after((es, _) -> es.collection.midpoints[1] = es.collection.staged[1].x),
        "must not alias other solver storage" =>
            after((es, _) -> es.collection.midpoints[1] = (es.Ex,), :common),
        "must not alias other solver storage" =>
            after((es, _) -> es.collection.staged[1].x = (es.Ey,), :calendar),
        "weights must be finite and nonnegative" => after((_, sets) -> sets[1].weight[1] = -1),
        "zero velocity" => after((_, sets) -> sets[3].v[1][1] = 1),
        "stored v_z = 0" => after((_, sets) -> sets[1].v[3][1] = 1),
        "physical fields must be finite" => after((es, _) -> es.Ey[1] = NaN),
        "electromagnetic fields must be finite" =>
            after((es, _) -> es.Ey[1] = NaN; act! = init_empic!),
        "outside the supported subluminal" => strong(EMPIC1D),
        "outside the supported subluminal" => strong(EMPIC),
        "source/field/clock changed" => after((es, _) -> es.Ey[1] = 1, :calendar),
        "carries an advanced phase" =>
            after((es, _) -> es.collection.schedule.phase.next[1] = 1, :calendar),
        "source/phase/provenance changed" => after((_, sets) -> sets[1].x[1][1] = 1, :calendar),
        "event/counter budget exhausted" =>
            after((es, _) -> set_empic1d_schedule!(es; event_budget = 2), :calendar),
        "below species_dt_min" => limited(),
        "halving budget exhausted" => limited(; event_budget = 2, species_dt_min = [0, 2.0^-40, 0]),
        "explicit species_stride before" => () -> set_empic_schedule!(plain; species_stride = rows),
        "require construction with species_dt" =>
            () -> set_empic1d_schedule!(es; species_dt = rows),
        "do not use species_stride" => () -> set_empic1d_schedule!(calm; species_stride = rows),
        "error-control owner" => () -> set_empic1d_schedule!(es; error_control = (;)),
        "positive Int for persistent" => () -> set_empic1d_schedule!(calm; n_sub = 0),
        "exceeds persistent event budget" => () -> set_empic1d_schedule!(calm; n_sub = 65),
        "n_sub must be positive and fit Int" => () -> set_empic1d_schedule!(es; n_sub = 0),
    )

    # The budget and the shortest interval are themselves allowed.
    @test with(calendar; n_sub = 8)().n_sub == 8
    schedule_limits = merge(LIMITS, (; growth = 1))
    options = (; species_dt = [2.0^-10, 2.0^-10, 0], event_budget = 64, schedule_limits)
    level = with(adaptive; options...)()
    init_empic!(level, species)
    foreach(_ -> step_empic!(level, species, 2.0^-10), 1:2)
    @test level.time[] == 2.0^-9
    hyper = FourierGrid((2, 2, 2, 2), (1.0, 1.0, 1.0, 1.0))
    check_inputs("supports D = 1, 2, or 3" => () -> EMPIC(hyper, ParticleSet{4,Float64}[]))
end

@testset "Identical moving distributions cancel before current rounding" begin
    for T in (Float32, Float64), model in (:implicit, :general, :planar), axis = 1:2
        g = FourierGrid((3,), (T(3),))
        e, i = [ParticleSet{1,T}(3; q, m = 1) for q in (-1, 1)]
        i.id .= 4:6
        e.weight .= T[ldexp(one(T), precision(T)), 1, 1]
        i.weight .= reverse(e.weight)
        e.v[axis] .= one(T)
        i.v[axis] .= one(T)
        h = T(1 / 32)
        species = [e, i]
        if model === :implicit
            st = init!(ImplicitEMPICStepper(g, CIC(), species; c = 2), species)
            step!(st, species, h)
            a = st.fields
            @test all(iszero, (a.Jraw..., a.J..., a.E..., a.B...))
        else
            solver = model === :general ? EMPIC : EMPIC1D
            st = init_empic!(solver(g, species; c = 2), species)
            step_empic!(st, species, h)
            if model === :general
                @test all(iszero, (st.Jraw..., st.J..., st.E..., st.B...))
            else
                @test all(iszero, (st.Jx, st.Jy, st.Ex, st.Ey, st.Bz))
            end
        end
        for ps in species
            @test all(==(axis == 1 ? h : zero(T)), only(ps.x))
            @test all(isone, ps.v[axis])
        end
    end
end
