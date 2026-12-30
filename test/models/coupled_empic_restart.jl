# Checkpoints of the electromagnetic collections that choose their intervals by an error
# estimate. A file holds the last step, and loading repeats it.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/coupled_empic.jl")
include("support/saved_states.jl")

# A step of 1/4 first refuses the interval 1/8, because a particle of the second population then
# crosses more than a quarter of the box. The first population adapts its deadlines.
const CALENDAR = (
    species_dt = [1 / 4, 3 / 16, 0, 1 / 4],
    species_adaptive = [true, false, false, false],
    species_dt_min = [1 / 1024, 0, 0, 0],
    schedule_limits = (rotation = 1, electric = 1, travel = 3 / 8, growth = 2),
    event_budget = 32,
    error_control = control(; h_max = 1 / 8),
)
function line(; start = true, options...)
    species = plasma((2.0,); fast = -9 / 2)
    fixed = (; c = 2, mobile = MOBILE, CALENDAR...)
    es = EMPIC1D(FourierGrid((4,), (2.0,)), species; fixed..., options...)
    es.Ey .= [1, -2, 3, 1] ./ 16
    es.Bz .= [3, 2, -1, 1] ./ 8
    start && init_empic!(es, species)
    return es, species
end
function plane()
    n, L = (4, 3), (2.0, 0.75)
    v = (1 / 4, 1 / 2, 1, 1)
    settings = control(; atol = allowed(; v), extended_spectral_range = :integer_fft_v1)
    calendar = (; species_dt = [1 / 16, 1, 0, 1], event_budget = 32, error_control = settings)
    options = (; c = 2, shape = TSC(), relativistic = true, n_sub = 2, calendar...)
    species = plasma(L)
    es = EMPIC(FourierGrid(n, L), species; mobile = MOBILE, options...)
    es.E[2] .= [1, -2, 3, 1] ./ 16
    es.B[3] .= [3, 2, -1, 1] ./ 8
    return init_empic!(es, species), species
end

# Count actual dispatches to the native plans independently of the work meter.
struct CountedPlan{P}
    plan::P
    calls::Base.RefValue{Int}
end
function Base.:*(p::CountedPlan, a::AbstractArray)
    p.calls[] += 1
    return p.plan * a
end

@testset "One replay per coupled checkpoint operation" begin
    calls = Ref(0)
    g = FourierGrid((4,), (2.0,))
    f, b = CountedPlan(g.plan, calls), CountedPlan(g.iplan, calls)
    grid = FourierGrid{1,Float64,typeof(f),typeof(b)}(
        g.n,
        g.L,
        g.dx,
        g.midx,
        g.kfull,
        g.ik,
        g.kvec,
        f,
        b,
        ntuple(_ -> zeros(ComplexF64, g.n), 4)...,
    )
    ps = plasma(g.L; fast = -9 / 2)
    settings = control(; h_max = 1 / 8, max_trials = 5, max_fft_calls = 214)
    es = EMPIC1D(
        grid,
        ps;
        c = 2,
        mobile = MOBILE,
        species_dt = [1 / 4, 3 / 16, 0, 1 / 4],
        event_budget = 128,
        error_control = settings,
    )
    es.Ey .= [1, -2, 3, 1] ./ 16
    es.Bz .= [3, 2, -1, 1] ./ 8
    init_empic!(es, ps)
    calls[] = 0
    step_empic!(es, ps, 5 / 32)
    @test calls[] == es.collection.schedule.phase.report.costs.fft_calls
    calls[] = 0
    d = electromagnetic_diagnostics(es, ps)
    replay = d.observation_costs.fft_calls
    @test calls[] == replay && 2replay > settings.max_fft_calls
    @test length(d.last_error_control_report.rejections) == 1
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        for operation in (
            () -> save_checkpoint(raw, es, ps),
            () -> archive_run(archive, es, ps; rng_seed = 1),
            () -> load_checkpoint!(es, ps, raw),
            () -> load_archive!(es, ps, archive),
        )
            calls[] = 0
            operation()
            @test calls[] == replay
        end
        # A snapshot can change after the lock is released. Writers receiving
        # a record must still inspect it, even if it came from this model.
        changed = H._checkpoint_state(es, ps)
        rejected = changed.coupled_phase.report.rejections
        row = only(rejected)
        rejected[1] = merge(row, (defect = row.defect + 1,))
        files = read(raw), read(archive)
        @test_throws "rejected trial differs" H._save_checkpoint(raw, es, changed)
        @test_throws "rejected trial differs" H._archive_run(archive, es, changed; rng_seed = 1)
        @test (read(raw), read(archive)) == files
        @test_throws "rejected trial differs" H._restore_checkpoint_state!(es, ps, changed)
        @test !es.collection.schedule.busy[]
        @test H._ec_identical(H._checkpoint_state(es, ps), load_archive(archive).state)
    end
end

@testset "Coupled controller checks both interval precisions" begin
    h = 2floatmin()
    short = prevfloat(BigFloat(h))
    @test Float64(short) == h
    @test_throws "before conversion" line(; error_control = control(; h_min = short))
    @test_throws "before conversion" line(; error_control = control(; h_min = h, h_max = short))
    model, particles = line(; error_control = control(; h_min = h))
    check_rejected(
        () -> step_empic!(model, particles, short),
        "before conversion",
        model,
        particles,
    )
end

@testset "Documented format numbers" begin
    # docs/EMPIC_COUPLED_ERROR_CONTROL.md lists them for two groups of shapes, for one tolerance
    # or one for each population, and for the two ways to extend the range of the transforms.
    extend(extended_spectral_range) = (; extended_spectral_range)
    numbers = [
        H._ec_checkpoint_version(control(; domain, atol = allowed(; x), extension...)) for
        extension in ((;), extend(true), extend(:integer_fft_v1)), x in (1, (1, 1)),
        domain in (:cic_tsc_continuous_v1, :pcs_continuous_v1)
    ]
    @test numbers == [4 6; 5 7; 12 13;;; 8 10; 9 11; 14 15]
    pair = :projected_euler_heun_icn_v1
    corrected = [
        H._ec_checkpoint_version(control(; pair, domain, atol = allowed(; x), extension...)) for
        extension in ((;), extend(true), extend(:integer_fft_v1)), x in (1, (1, 1)),
        domain in (:cic_tsc_continuous_v1, :pcs_continuous_v1)
    ]
    @test corrected == numbers .+ 12
    fixed = [
        H._ec_checkpoint_version(
            control(; pair, domain, atol = allowed(; x), spectral_plan = :fixed_radix2_v1),
        ) for x in (1, (1, 1)), domain in (:cic_tsc_continuous_v1, :pcs_continuous_v1),
        pair in (:projected_euler_heun_v1, :projected_euler_heun_icn_v1)
    ]
    @test fixed == [28 30; 29 31;;; 32 34; 33 35]
end

include("support/empic_radix_fft.jl")

@testset "Stable projection has separate histories for each transform and pair" begin
    versions = Int[]
    plans = (
        (;),
        (; extended_spectral_range = true),
        (; extended_spectral_range = :integer_fft_v1),
        (; spectral_plan = :fixed_radix2_v1),
    )
    for plan in plans,
        domain in (:cic_tsc_continuous_v1, :pcs_continuous_v1),
        pair in (:projected_euler_heun_v1, :projected_euler_heun_icn_v1),
        x in (1, (1, 1))

        original = control(; pair, domain, atol = allowed(; x), plan...)
        stable = (; original..., source_projection = :stable_v1)
        version = H._ec_checkpoint_version(H._ec_control(stable, Float64, domain))
        @test version == H._ec_checkpoint_version(original) + 32
        push!(versions, version)
    end
    @test sort(versions) == collect(36:67)
    bad = "supported projected-pair proposal"
    @test_throws bad marker(; error_control = control(; source_projection = :unknown))
    @test_throws bad marker(;
        error_control = control(; source_projection = :stable_v1, extended_spectral_range = true),
    )
    ngp = :ngp_planar_one_sided_v1
    @test_throws bad H._ec_control(
        control(; domain = ngp, source_projection = :stable_v1),
        Float64,
        ngp,
    )
    fixed = (; RADIX..., source_projection = :stable_v1)
    make() = line(; error_control = fixed)
    check_restart(make, (run...) -> step_empic!(run..., 1 / 16))
    new, old = make(), line(; error_control = RADIX)
    for (source, target) in ((new, old), (old, new))
        proposal = first(source).collection.schedule.control
        check_rejected(
            () -> set_empic1d_schedule!(first(target); error_control = proposal),
            "must match construction",
            target...,
        )
        saved = H._checkpoint_state(source...)
        check_rejected(
            () -> H._restore_checkpoint_state!(target..., saved),
            "coupled saved pair",
            target...,
        )
        version = H._checkpoint_state(target...).schema_version
        mistagged = merge(saved, (schema_version = version,))
        check_rejected(
            () -> H._restore_checkpoint_state!(source..., mistagged),
            "coupled saved pair",
            source...,
        )
    end
end

@testset "A discarded field cannot accelerate a tracer, $T" for T in (Float32, Float64)
    ps = ParticleSet{1,T}(1; q = 1, m = 1)
    ps.weight[1], ps.x[1][1] = zero(T), T(1 / 4)
    # There is no DC or Nyquist input and no source. On this four-cell
    # grid the only axial solution of the active modes is zero.
    amplitude = T === Float32 ? ldexp(T(1 + 70 / 256), 28) : ldexp(T(1 + 76 / 256), 57)
    seed = T[0, amplitude, 0, -amplitude]
    for plan in (
        (;),
        (; extended_spectral_range = true),
        (; extended_spectral_range = :integer_fft_v1),
        (; spectral_plan = :fixed_radix2_v1),
    )
        ctl = control(; atol = allowed(; E = 1e-4), plan..., source_projection = :stable_v1)
        g = FourierGrid((4,), (one(T),))
        es = EMPIC(g, [ps]; c = 1, species_dt = [1], event_budget = 64, error_control = ctl)
        es.E[1] .= seed
        init_empic!(es, [ps])
        @test all(iszero, es.E)
        step_empic!(es, [ps], T(1 / 32))
        @test all(iszero, ps.v)
        @test only(ps.x[1]) == T(1 / 4)
        meter = H._ec_meter(es.collection.schedule.control)
        raw = (copy(seed), zero(seed), zero(seed))
        density = zero(seed)
        J = H._empic_correct_current!(
            map(similar, raw),
            raw,
            density,
            density,
            es.g,
            T(1 / 4),
            meter,
        )
        @test all(iszero, J)
        @test meter.fft_calls == 7
        @test all(iszero, H._spectral_divergence_project!(raw, nothing, es.g, meter))
        @test meter.fft_calls == (haskey(plan, :extended_spectral_range) ? 9 : 13)
    end
end

@testset "Reordering identical fixed charge cannot drive a tracer, $T" for T in (Float32, Float64)
    e, i = [ParticleSet{1,T}(3; q, m = 1) for q in (-1, 1)]
    e.weight .= (ldexp(one(T), precision(T)), 1, 1)
    i.weight .= reverse(e.weight)
    p = ParticleSet{1,T}(1; q = 1, m = 1)
    p.weight[1], p.x[1][1] = zero(T), one(T)
    species = [e, i, p]
    es = EMPIC(
        FourierGrid((3,), (T(3),)),
        species;
        mobile = [false, false, true],
        species_dt = [0, 0, 1],
        event_budget = 64,
        error_control = control(; source_projection = :stable_v1),
    )
    init_empic!(es, species)
    @test all(iszero, es.rho_np1)
    step_empic!(es, species, T(1 / 32))
    @test all(iszero, es.E)
    @test all(iszero, p.v)
end

@testset "A neutral drift leaves E, B and J at zero, $T" for T in (Float32, Float64)
    for Model in (EMPIC, EMPIC1D), direction = 1:2
        e, i = [ParticleSet{1,T}(3; q, m = 1) for q in (-1, 1)]
        e.weight .= (ldexp(one(T), precision(T)), 1, 1)
        i.weight .= reverse(e.weight)
        e.v[direction] .= i.v[direction] .= one(T)
        species = [e, i]
        es = Model(
            FourierGrid((4,), (T(4),)),
            species;
            c = 1,
            species_dt = [1, 1],
            event_budget = 64,
            error_control = control(; source_projection = :stable_v1),
        )
        # Stopping one unit electron must preserve exactly one uncompensated
        # unit of current at the origin, or 1/L in the planar mean.
        e.v[direction][2] = zero(T)
        work = es.collection
        meter = H._ec_meter(work.schedule.control)
        raw = H._ec_current!(work.stage, species, work.mobile, meter)
        if Model === EMPIC1D && direction == 1
            @test raw.dc == T(1 / 4)
        else
            @test raw.current[Model === EMPIC ? direction : 1] == T[1, 0, 0, 0]
        end
        @test meter.deposits == (Model === EMPIC ? 18 : 12)
        e.v[direction][2] = one(T)
        init_empic!(es, species)
        step_empic!(es, species, T(1 / 32))
        @test all(iszero, es.rho_np1)
        @test all(iszero, electric(es))
        @test all(iszero, magnetic(es))
        @test all(iszero, current(es))
        @test all(ps -> all(isone, ps.v[direction]), species)
    end
end

@testset "The iterated Maxwell pair replays its intermediate field rows" begin
    settings = control(; pair = :projected_euler_heun_icn_v1, h_max = 1 / 8)
    fresh() = line(; error_control = settings)
    check_restart(fresh, (run...) -> step_empic!(run..., 1 / 16))
    run = fresh()
    step_empic!(run..., 1 / 16)
    saved = H._checkpoint_state(run...)
    @test saved.schema_version == 16
    @test_throws ArgumentError H._restore_checkpoint_state!(line()..., saved)
    row = (:coupled_phase, :report, :intervals, 1, :rows)
    check_damage(
        run,
        "population tolerance policy differs" => put(4, :schema_version),
        "source/force/field/rounding replay" => put(raise, row..., :predictor, :electric, 2, 1),
    )
end

@testset "A restart repeats the run" begin
    other = () -> line(; c = 3, n_sub = 2, event_budget = 40)
    runs = [line(), other(), other()]
    push!(runs[2][2][1].weight, 1) # A restart also replaces the number of particles.
    foreach(a -> push!(a, 0), (runs[2][2][1].x..., runs[2][2][1].v...))
    push!(runs[2][2][1].id, 9)
    push!(runs[2][2][1].tag, 0)
    check_restart(() -> popfirst!(runs), (run...) -> step_empic!(run..., 1 / 4))
    check_restart(plane, (run...) -> step_empic!(run..., 1 / 8))
end

# A delayed read can fail even when every particle leaf is an ordinary Vector.
struct DelayedList{P} <: AbstractVector{P}
    data::Vector{P}
end
Base.size(list::DelayedList) = size(list.data)
Base.getindex(list::DelayedList, i::Int) = list.data[i]
Base.copyto!(::Vector, ::DelayedList) = error("population read failed")
Base.copyto!(::Vector, ::Int, ::DelayedList, ::Int, ::Int) = error("population read failed")

mutable struct ChangingList{P} <: AbstractVector{P}
    first::Vector{P}
    later::Vector{P}
    reads::Int
end
Base.size(list::ChangingList) = size(list.first)
function Base.getindex(list::ChangingList, i::Int)
    list.reads += 1
    return (list.reads == 1 ? list.first : list.later)[i]
end

@testset "Keep the selected populations through publication" begin
    st, ps = marker()
    step_empic!(st, ps, 1 / 16)
    destination = marker()
    other, particles = destination
    delayed = DelayedList(particles)
    changed = deepcopy(ps)
    changed[1].tag[1] += 1
    in_directory() do dir
        path = joinpath(dir, "raw")
        list = ChangingList(ps, changed, 0)
        save_checkpoint(path, st, list)
        @test list.reads == 1
        list.reads = 0
        @test electromagnetic_diagnostics(st, list) == electromagnetic_diagnostics(st, ps)
        @test list.reads == 1
        list.reads = 0
        observed = empic_error_effectivity(st, list; refinements = 2)
        @test list.reads == 1
        @test observed == empic_error_effectivity(st, ps; refinements = 2)
        message = "population read failed"
        check_rejected(() -> empic_error_effectivity(st, DelayedList(ps)), message, st, ps)
        check_rejected(() -> load_checkpoint!(other, delayed, path), message, destination...)
        load_checkpoint!(other, other.collection.owners, path)
        @test H._ec_identical(H._checkpoint_state(destination...), H._checkpoint_state(st, ps))
        check_rejected(() -> init_empic!(other, delayed), message, destination...)
        init_empic!(other, other.collection.owners)
        @test step_empic!(destination..., 0) === other
    end
end

@testset "An accepted report starts with the initialized sources" begin
    for run in (line(), plane())
        st, ps = run
        step_empic!(st, ps, 1 / 16)
        row = first(st.collection.schedule.phase.report.intervals)
        fields = row.origin.fields
        in_directory() do dir
            path = joinpath(dir, "raw")
            save_checkpoint(path, st, ps)
            old = read(path)
            for source in (fields.rho_n, H._ec_phase_currents(fields)...)
                before = source[1]
                source[1] += 1
                @test_throws "step-zero source/current inventory" save_checkpoint(path, st, ps)
                @test read(path) == old
                source[1] = before
            end
        end
        check_damage(
            run,
            "step-zero source/current inventory" =>
                put(a -> a .+ 1, :coupled_phase, :report, :intervals, 1, :origin, :fields, :rho_n),
        )
    end
end

@testset "Prior work includes the preceding trial and its verification" begin
    run = marker()
    phase(change, path...) = put(change, :coupled_phase, path...)
    report(change, path...) = phase(change, :report, path...)
    check_damage(
        run,
        "step-zero work counters differ" => phase(1, :admission_control, :max_deposits),
        "step-zero work counters differ" => phase(lower, :costs, :fft_calls),
    )
    step_empic!(run..., 1 / 16)
    check_damage(
        run,
        "historical calendar proposal differs" => report(x -> UInt64(x), :event_proposal, :budget),
        "work aggregate differs" => report(x -> Float64(x), :work_used),
        "first-step work counters differ" =>
            report(lower, :admission_costs, :fft_calls) ∘ report(lower, :costs, :fft_calls) ∘
            report(lower, :cost_after, :fft_calls) ∘ phase(lower, :costs, :fft_calls),
    )
    step_empic!(run..., 1 / 16)
    previous = first(run).collection.schedule.phase.report.cost_before
    # The first call took one trial and verified it. The second
    # replays that trial. No extra trial fits the charge visits, and
    # neither forces nor deposits can exceed the full two-stage count.
    @test (previous.trials, previous.force_evals, previous.deposits) == (2, 5, 18)
    for name in (:trials, :force_evals, :deposits)
        change =
            phase(raise, :costs, name) ∘ report(raise, :cost_after, name) ∘
            report(raise, :cost_before, name)
        check_damage(run, "prior work counters differ" => change)
    end
    for name in keys(previous)
        trials = name === :trials
        remove(x) = x - getproperty(previous, name) + Int(trials)
        change =
            phase(remove, :costs, name) ∘ report(remove, :cost_after, name) ∘
            report(remove, :cost_before, name)
        message = trials ? "prior trial counters differ" : "prior work counters differ"
        check_damage(run, message => change)
    end
    # With two earlier steps, the first trial was run, verified and read
    # by the second step. The second trial was run and verified. Even
    # nonzero totals that hide one of these operations are inadmissible.
    step_empic!(run..., 1 / 16)
    before = first(run).collection.schedule.phase.report.cost_before
    for (name, value) in ((:trials, 4), (:force_evals, 8), (:deposits, 32), (:fft_calls, 59))
        reduce_cost(x) = x - getproperty(before, name) + value
        change =
            phase(reduce_cost, :costs, name) ∘ report(reduce_cost, :cost_after, name) ∘
            report(reduce_cost, :cost_before, name)
        message = name === :trials ? "prior trial counters differ" : "prior work counters differ"
        check_damage(run, message => change)
    end
end

@testset "Historical clocks include the earlier represented intervals" begin
    settings = control(; pair = :projected_euler_heun_icn_v1)
    run = marker(; n_sub = 3, error_control = settings)
    step_empic!(run..., 1 / 8)
    set_empic1d_schedule!(first(run); species_dt = [1 / 2])
    step_empic!(run..., 1 / 8)
    saved = H._checkpoint_state(run...)
    history = saved.coupled_phase
    @test history.time == 1 // 4
    @test history.elapsed == 6 * Q(1 / 24) != history.time
    @test (history.last[1], history.next[1]) == (0, 1)
    H._restore_checkpoint_state!(run..., saved)

    # Shift every elapsed receipt together. The latest macro still replays
    # from this fictitious origin, even when its change is below one ulp.
    phase(change, path...) = put(change, :coupled_phase, path...)
    report(change, path...) = phase(change, :report, path...)
    function shifted(amount)
        later(t) = t + amount
        times(row) = merge(
            row,
            (elapsed_before = later(row.elapsed_before), elapsed_after = later(row.elapsed_after)),
        )
        intervals(rows) = NamedTuple[times(row) for row in rows]
        return phase(later, :elapsed) ∘ report(times) ∘ report(intervals, :intervals)
    end
    count = history.report.cost_before.trials + 1
    extra = put(count + 1, :step) ∘ report(count + 1, :step_after) ∘ report(count, :step_before)
    shift(path...) = phase(t -> t + 1 // 48, path..., 1)
    row(path...) = shift(path..., :last) ∘ shift(path..., :next)
    message = "clocks differ from represented interval history"
    check_damage(
        run,
        message => shifted(Q(1 // 3)),
        message => shifted(Q(nextfloat(0.0))),
        "prior trial counters differ" => extra,
        "nominal deadline history differs" => row() ∘ row(:report, :initial_calendar),
    )
end

@testset "Earlier field work has a binary denominator" begin
    run = marker()
    step_empic!(run..., 1 / 16)
    step_empic!(run..., 1 / 16)
    phase(change, path...) = put(change, :coupled_phase, path...)
    report(change, path...) = phase(change, :report, path...)
    shift = x -> x + Q(1 // 3)
    undo = x -> x - Q(1 // 3)
    # Both the aggregate defect and the latest increment are unchanged.
    change =
        phase(shift, :field_defect) ∘ phase(undo, :particle_defect) ∘
        report(shift, :defects_before, :field) ∘ report(undo, :defects_before, :particle)
    check_damage(run, "cumulative work requires power-of-two denominators" => change)
end

@testset "A file from before the start or the first step" begin
    seeds = line(; start = false)
    saved = H._checkpoint_state(seeds...)
    es, species = line()
    H._restore_checkpoint_state!(es, species, saved)
    @test_throws "initialize coupled full-time data" step_empic!(es, species, 1 / 4)
    init_empic!(es, species)
    @test isempty(differences(saved_state(es, species), saved_state(line()...)))
    phase(change, path...) = put(change, :coupled_phase, path...)
    check_damage(seeds, "must retain an empty zero-time history" => phase(Q(1), :initial_energy))
    check_damage(
        (es, species),
        "step-zero phase is advanced" => phase(Q(1), :time),
        "step-zero source/current inventory" => put(1.0, :fields, :Jx, 1),
        "step-zero work counters differ" => phase(raise, :costs, :trials),
        "step-zero work counters differ" => phase(raise, :costs, :force_evals),
        "step-zero work counters differ" => phase(lower, :costs, :deposits),
        "step-zero work counters differ" => phase(raise, :costs, :report_cells),
        "step-zero work counters differ" => phase(CONTROL.max_fft_calls + 1, :costs, :fft_calls),
    )
end

@testset "Damaged files" begin
    es, species = line()
    step_empic!(es, species, 1 / 4)
    call = electromagnetic_diagnostics(es, species).last_error_control_report
    @test [trial.reason for trial in call.rejections] == [:travel]
    @test [interval.dt for interval in call.intervals] == fill(1 / 16, 4)
    deadlines = [(1, 0), (2, 0), (4, 0), (1, 1 // 8), (2, 3 // 16)]
    @test [(row.species, row.time) for row in call.decisions] == deadlines

    phase(change, path...) = put(change, :coupled_phase, path...)
    report(change, path...) = phase(change, :report, path...)
    interval(change, path...) = report(change, :intervals, 1, path...)
    trial(change, path...) = report(change, :rejections, 1, path...)
    longer(record) = (; record..., other = 1)
    # Counters that agree with each other but not with the work of the step.
    counter(change, name) =
        phase(change, :costs, name) ∘ report(change, :costs, name) ∘
        report(change, :cost_after, name)
    plain = EMPIC1D(es.g, species; mobile = MOBILE)
    check_inputs(
        "requires a coupled destination" =>
            () -> H._restore_checkpoint_state!(plain, species, H._checkpoint_state(es, species)),
    )
    check_damage(
        (es, species),
        "require schemas 4" => put(3, :schema_version),
        "envelope has noncanonical fields" => put(:other, :particle_layout),
        "particle record has noncanonical" => put(longer, :species, 1),
        "field inventory differs" => put(longer, :fields),
        "storage roles overlap" => state -> put(state.fields.Ex, :fields, :Ey)(state),
        "numeric receipt is nonfinite" => put(NaN, :fields, :Ex, 1),
        "future control is not canonical" => put(Q(1 // 8), :coupled_control, :h_max),
        "base/event budget differs" => put(0, :n_sub),
        "saved phase has noncanonical fields" => phase(longer),
        "exact canonical scalar/vector types" => phase(0.25, :time),
        "historical admission control is not canonical" =>
            phase(Q(1 // 8), :admission_control, :h_max),
        "cost layout differs" => phase(-1, :costs, :trials),
        "population tolerance policy differs" => put(5, :schema_version),
        "spectral operator signature differs" => put("", :spectral_signature),
        "differs from its historical recommendation" => phase(1 / 64, :next_h),
        "phase exact scalars differ" => phase(Q(-1), :elapsed),
        "nominal deadline history differs" => phase(raise, :last, 1),
        "fixed coupled population has an active calendar" => phase(raise, :next, 3),
        "measured-energy ledger differs" => phase(raise, :field_defect),
        "ending charge/source differs" => put(raise, :fields, :rho_np1, 1),
        "report has noncanonical fields" => report(longer),
        "report policy/source differs" => report(:vector, :kind),
        "historical calendar proposal differs" => report(nothing, :event_proposal),
        "report clocks differ" => report(0, :step_after),
        "report clocks differ" => report(nextfloat(0.0), :public_before),
        "report differs from complete phase" => report(raise, :initial_energy),
        "initial calendar/controller differs" => report(1.0, :initial_next_h),
        "cumulative work counters differ" => report(raise, :cost_after, :trials),
        "replay cannot reserve report cells" => report(raise, :admission_costs, :report_cells),
        "first-step work counters differ" =>
            phase(raise, :costs, :trials) ∘ report(raise, :cost_after, :trials) ∘
            report(raise, :cost_before, :trials),
        "first-step work counters differ" => report(lower, :admission_costs, :deposits),
        "exceeded its historical work cap" => counter(2000, :trials),
        "history containers differ" => report(nothing, :decisions),
        "event/cell bound differs" => report(rows -> rows[1:0], :rejections),
        "initial inactive calendar differs" => report(1.0, :initial_calendar, :interval, 1),
        "interval fields differ" => interval(longer),
        "physical history is discontinuous" =>
            report(raise, :intervals, 2, :origin, :fields, :Ex, 1),
        "interval origins differ" => interval(raise, :source_before),
        "nominal decision ordering differs" => report(2, :decisions, 1, :species),
        "differs from canonical sampled policy" => report(raise, :decisions, 1, :halvings),
        "rejected-trial receipt differs" => trial(:other, :reason),
        "rejected-trial counters differ" => trial(2, :costs, :trials),
        "no failed measured defect" => trial(:embedded_defect, :reason) ∘ trial(Q(1), :defect),
        "no failed travel ratio" => trial(Q(1 // 2), :defect),
        "rejected trial differs from canonical replay" => trial(raise, :defect),
        "rejected trial differs from canonical replay" => trial(raise, :particle),
        "rejected trial differs from canonical replay" => trial(raise, :costs, :force_evals),
        "trial/halving/defect differs" => interval(raise, :norm),
        "interval clock/materialization differs" => interval(raise, :addition_defect),
        "accepted-trial work counters differ" => interval(2, :costs, :trials),
        "source/force/field/rounding replay" => interval(raise, :work, :particle_work),
        "calendar/retry history differs" => phase(1 / 8, :interval, 4) ∘ phase(Q(1 // 8), :last, 4),
        "ending physical fields differ" => put(raise, :fields, :Jx, 1),
        "ending particles differ" => put(raise, :species, 1, :tag, 1),
        "counters omit actual" => counter(raise, :trials),
        "work aggregate differs" => report(raise, :work_used),
        "work/clock receipt differs" => report(raise, :clock_defect),
        "work/clock receipt differs" =>
            phase(raise, :field_defect) ∘ phase(lower, :particle_defect) ∘
            report(raise, :defects_before, :field) ∘ report(lower, :defects_before, :particle),
        "verification costs differ from replay" =>
            counter(lower, :force_evals) ∘ report(lower, :verification_costs, :force_evals),
    )
    step_empic!(es, species, 1 / 4)
    pending = report(raise, :initial_calendar, :next, 1)
    check_damage(
        (es, species),
        "initial pending calendar differs" => pending,
        "prior trial counters differ" => report(0, :admission_costs, :trials),
    )
end
