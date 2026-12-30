const _PLANAR_NGP_WORK_KEYS = (
    :work_used,
    :work_raw_transverse,
    :particle_work,
    :field_defect,
    :particle_defect,
    :coupling_defect,
    :total_defect,
)

function _planar_ngp_schema(settings, state)
    # Preserve the original four calendar layouts for the ordinary doubling rule.
    offset = _ec_recover_horizon(settings.control) ? 4 : 0
    if haskey(settings, :adaptive_nominal_quantum)
        return offset + 4, :full_time_one_sided_ngp_sampled_nominal
    end
    if haskey(settings, :nominal)
        if haskey(state, :retiming)
            return offset + 3, :full_time_one_sided_ngp_retimed
        end
        return offset + 2, :full_time_one_sided_ngp_nominal
    end
    return offset + 1, :full_time_one_sided_ngp
end

_planar_ngp_nominal_minimum(settings) =
    get(settings, :adaptive_nominal_quantum, settings.control.h_min)

function _planar_ngp_future(settings, state)
    retiming = get(state, :retiming, nothing)
    return retiming === nothing ? (proposal = get(settings, :nominal, nothing), pending = nothing) :
           (proposal = retiming.future, pending = retiming.pending)
end

function _planar_ngp_fixed_pending(::Type{T}, settings, clock) where {T}
    return ntuple(length(settings.mobile)) do i
        return settings.mobile[i] && clock.step > 0 ? settings.nominal.interval[i] : zero(T)
    end
end

"""
    PlanarNGPEMPICStepper(g, species; error_control, kwargs...)

Persistent periodic, nonrelativistic planar NGP evolution on the common
full-time clock. Seed Ex, Ey and Bz in `state.inner` and call `init!`
with physical velocities. The canonical EMPIC1D collection provides the
field and particle storage. A full macro candidate retains one-sided node
ownership, admits its smooth Euler–Heun stages and applies signed current
impulses at the localized cuts before publication.

Use the closed `:ngp_planar_one_sided_v1` error-control proposal. The
population objects, counts, charge and mass are fixed. Initial weights,
IDs and tags persist through each evolution. All mobile populations use a
synchronous common clock. With `species_dt` and `event_budget`, independent
fixed nominal cadences partition the shared clock at their exact deadlines.
With an `adaptive_nominal_quantum`, the supplied intervals are caps and
the last accepted macro's shared duration hint sets the next macro's due
intervals on the exact nominal lattice.
"""
mutable struct PlanarNGPEMPICStepper{
    T<:Union{Float32,Float64},
    S<:EMPIC1D{T},
    B<:Tuple,
    F<:NamedTuple,
    C<:NamedTuple,
}
    const inner::S
    const species::Vector{_ElectrostaticHostParticle{1,T}}
    const bindings::B
    const fields::F
    const configuration::C
    const spectral_signature::String
    const busy::Threads.Atomic{Bool}
    state::Union{Nothing,NamedTuple}

    function PlanarNGPEMPICStepper(
        inner::S,
        species::Vector{_ElectrostaticHostParticle{1,T}},
        bindings::B,
        fields::F,
        configuration::C,
        signature::String,
    ) where {T<:Union{Float32,Float64},S<:EMPIC1D{T},B<:Tuple,F<:NamedTuple,C<:NamedTuple}
        return new{T,S,B,F,C}(
            inner,
            species,
            bindings,
            fields,
            configuration,
            signature,
            Threads.Atomic{Bool}(false),
            nothing,
        )
    end
end

function PlanarNGPEMPICStepper(
    g::FourierGrid{1,T},
    species::AbstractVector;
    error_control,
    mobile::AbstractVector{Bool} = trues(length(species)),
    background_charge::Real = zero(T),
    neutrality::Symbol = :require,
    charge_rtol::Real = 64eps(T),
    c::Real = T(5),
    charge_atol::Real = zero(T),
    field_atol::Real = zero(T),
    jump_rtol::Real = 64eps(T),
    max_evaluations::Int = 100_000,
    max_crossings::Int = 1024,
    species_dt = nothing,
    event_budget = nothing,
    adaptive_nominal_quantum = nothing,
) where {T<:Union{Float32,Float64}}
    _ec_mode(T)
    _espic_validate_collection_type(species, g)
    all(ps -> ps isa _ElectrostaticHostParticle{1,T}, species) ||
        throw(ArgumentError("persistent NGP requires ordinary Vector particle storage"))
    d, n = only(g.dx), only(g.n)
    n >= 2 &&
        isfinite(d) &&
        d > zero(T) &&
        frexp(d)[1] == T(0.5) &&
        _exact_rational(only(g.L)) == n * _exact_rational(d) ||
        throw(ArgumentError("persistent NGP requires exact power-of-two periodic spacing"))
    control = _ec_control(error_control, T, :ngp_planar_one_sided_v1)
    max_evaluations > 0 && max_crossings > 0 ||
        throw(ArgumentError("persistent NGP localization budgets must be positive"))
    charge_tol = _from_exact(T, _empic1d_ngp_tolerance("NGP charge atol", charge_atol, T))
    field_tol = _from_exact(T, _empic1d_ngp_tolerance("NGP field atol", field_atol, T))
    relative = _from_exact(T, _empic1d_ngp_tolerance("NGP impulse rtol", jump_rtol, T))
    relative < one(T) || throw(ArgumentError("NGP impulse rtol must be below one"))
    populations = Vector{_ElectrostaticHostParticle{1,T}}(species)
    inner = _empic1d_collection(
        g,
        populations,
        false;
        mobile,
        background_charge,
        neutrality,
        charge_rtol,
        c,
        shape = NGP(),
    )
    work = _empic_collection(inner)
    nominal = _empic1d_ngp_nominal_proposal(T, work.mobile, species_dt, event_budget)
    quantum = _empic1d_ngp_nominal_quantum(T, adaptive_nominal_quantum, control)
    quantum === nothing ||
        nominal !== nothing ||
        throw(ArgumentError("adaptive_nominal_quantum requires species_dt and event_budget"))
    if nominal !== nothing
        minimum = quantum === nothing ? control.h_min : quantum
        _empic1d_ngp_nominal_check_minimum(nominal, work.mobile, minimum)
    end
    configuration = (
        control = control,
        mobile = Tuple(work.mobile),
        background = inner.n0,
        neutrality = work.neutrality,
        charge_rtol = work.charge_rtol,
        c = inner.c,
        charge_atol = charge_tol,
        field_atol = field_tol,
        jump_rtol = relative,
        max_evaluations = max_evaluations,
        max_crossings = max_crossings,
    )
    if nominal !== nothing
        configuration = merge(configuration, (nominal = nominal,))
    end
    if quantum !== nothing
        configuration = merge(configuration, (adaptive_nominal_quantum = quantum,))
    end
    bindings = Tuple(
        (owner = ps, leaves = _empic_event_arrays(ps), count = nparticles(ps), q = ps.q, m = ps.m) for ps in populations
    )
    fields = _empic_physical_fields(inner)
    field_bindings =
        (physical = fields, Bzc = inner.Bzc, clocks = _planar_ngp_clock_refs(inner), grid = inner.g)
    return PlanarNGPEMPICStepper(
        inner,
        populations,
        bindings,
        field_bindings,
        configuration,
        _ec_spectral_signature(g),
    )
end

_planar_ngp_clock_refs(inner) = (inner.time, inner.step, inner.last_dt, inner.last_sub_dt)
_planar_ngp_clock(inner) = map(r -> r[], _planar_ngp_clock_refs(inner))
_planar_ngp_zero_work() = NamedTuple{_PLANAR_NGP_WORK_KEYS}(
    ntuple(_ -> zero(_EMPIC1DNGPQ), length(_PLANAR_NGP_WORK_KEYS)),
)
_planar_ngp_zero_localization() = (evaluations = 0, root_candidates = 0)
_planar_ngp_particle_records(species) =
    NamedTuple[deepcopy(_checkpoint_particle_state(ps)) for ps in species]

function _planar_ngp_acquire!(st::PlanarNGPEMPICStepper)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("persistent NGP state already has an active operation"))
    return nothing
end

function _planar_ngp_binding(st::PlanarNGPEMPICStepper{T}, species; values = true) where {T}
    _ec_mode(T)
    inner = st.inner
    work = _empic_collection(inner)
    config = st.configuration
    _espic_validate_collection_type(species, inner.g)
    length(species) == length(st.species) == length(st.bindings) ||
        throw(DimensionMismatch("persistent NGP population count is fixed"))
    inner.g === st.fields.grid &&
        inner.shape isa NGP &&
        !inner.relativistic &&
        inner.n_sub == 1 &&
        work.schedule === nothing &&
        Tuple(work.mobile) == config.mobile &&
        work.neutrality === config.neutrality &&
        isequal(
            (inner.n0, inner.c, work.charge_rtol),
            (config.background, config.c, config.charge_rtol),
        ) &&
        st.spectral_signature == _ec_spectral_signature(inner.g) ||
        throw(ArgumentError("persistent NGP collection or Fourier configuration changed"))
    fields = _empic_physical_fields(inner)
    all(pair -> pair[1] === pair[2], zip(fields, st.fields.physical)) &&
        inner.Bzc === st.fields.Bzc &&
        all(pair -> pair[1] === pair[2], zip(_planar_ngp_clock_refs(inner), st.fields.clocks)) ||
        throw(ArgumentError("persistent NGP field and clock identities are fixed"))
    for (i, ps) in enumerate(species)
        binding = st.bindings[i]
        ps === st.species[i] &&
            ps === binding.owner &&
            nparticles(ps) == binding.count &&
            all(pair -> pair[1] === pair[2], zip(_empic_event_arrays(ps), binding.leaves)) ||
            throw(ArgumentError("persistent NGP population or backing identity changed"))
        values &&
            !isequal((ps.q, ps.m), (binding.q, binding.m)) &&
            throw(ArgumentError("persistent NGP charges and masses are fixed"))
        _mightalias_particle_storage(work.mobile.chunks, ps) &&
            throw(ArgumentError("persistent NGP mobility and particle storage must be independent"))
    end
    if values
        return _empic_collection_validate_species(inner, st.species)
    end
    _empic_collection_validate_storage(inner, st.species)
    return nothing
end

# Coincident opposite charges can hide a wrong ownership choice at an
# exact cut. Initialization always chooses the upper node, including at
# the periodic seam. This check does not deposit the charges again.
function _planar_ngp_initial_owners(g, boundary)
    n, period, spacing = only(g.n), only(g.L), _exact_rational(only(g.dx))
    boundary.owners isa Vector{Vector{Int}} &&
        length(boundary.owners) == length(boundary.species) || return false
    for (owners, ps) in zip(boundary.owners, boundary.species)
        length(owners) == length(ps.x[1]) || return false
        for (owner, x) in zip(owners, ps.x[1])
            _, upper = _empic1d_ngp_node_sides(x, spacing, period, n)
            owner == upper || return false
        end
    end
    return true
end

function _planar_ngp_history(st, boundary)
    settings = st.configuration
    control = settings.control
    clock = boundary.clock
    if iszero(clock.step)
        all(iszero, (clock.time, clock.source_time, clock.elapsed)) &&
            isequal(clock.next_h, control.h_max) &&
            all(iszero, boundary.fields.Jx) &&
            all(iszero, boundary.fields.Jy) &&
            _ec_identical(boundary.work, _planar_ngp_zero_work()) &&
            _ec_identical(boundary.costs, _ec_zero_costs()) &&
            _ec_identical(boundary.localization, _planar_ngp_zero_localization()) &&
            _planar_ngp_initial_owners(st.inner.g, boundary) ||
            throw(ArgumentError("persistent NGP initialized seed phase differs"))
        return nothing
    end
    # The persistent stepper always seeds its own calendar at zero. Detached
    # macro calls can instead supply an arbitrary rational origin.
    if haskey(boundary, :calendar)
        all(t -> _empic_valid_interval_sum(t, typeof(clock.time)), boundary.calendar.last) ||
            throw(ArgumentError("persistent NGP deadlines differ from represented intervals"))
    end
    Q = _exact_rational
    earlier = clock.source_time - Q(clock.last_dt)
    lower = (clock.step - 1) * Q(control.h_min)
    # Each macro contains a positive smooth flight. A jump by itself cannot
    # account for a completed step or advance the represented clock.
    control.h_min <= clock.last_sub_dt <= control.h_max &&
        earlier >= lower &&
        _empic_valid_macro_sum(earlier, clock.step - 1, typeof(clock.time)) &&
        Q(clock.last_sub_dt) + lower <= clock.elapsed <= clock.source_time &&
        _ec_clock_totals(
            clock.time,
            clock.step,
            clock.source_time,
            clock.elapsed,
            boundary.costs.trials,
        ) || throw(ArgumentError("persistent NGP clocks differ from represented interval history"))
    # The final smooth flight uses one trial. Every other flight costs
    # another trial and advances by a represented interval within the caps.
    dt = clock.last_sub_dt
    earlier_elapsed = clock.elapsed - Q(dt)
    (iszero(earlier_elapsed) || earlier_elapsed >= Q(control.h_min)) &&
        earlier_elapsed <= (boundary.costs.trials - 1) * Q(control.h_max) ||
        throw(ArgumentError("persistent NGP clocks differ from represented interval history"))
    # Only a localized crossing can replace the normal recommendation
    # with a larger horizon, and that horizon fits in the macro request.
    hint = clock.next_h
    hint == dt ||
        hint == _ec_recommend(dt, zero(_EMPIC1DNGPQ), control) ||
        (
            _ec_recover_horizon(control) &&
            boundary.localization.root_candidates > 0 &&
            dt < hint <= min(clock.last_dt, control.h_max)
        ) ||
        throw(ArgumentError("persistent NGP prior recommendation differs"))
    # Each smooth trial reaches the first force and current evaluation.
    # Reaching the second requires passing the low field constraint.
    # Each stage pays four derivative transforms and one constraint check.
    # A completed macro also checks the high branch and publication.
    steps, costs = clock.step, boundary.costs
    mobile = _ec_count_particles(st.species, settings.mobile)
    count = _ec_count_particles(st.species)
    minimum_stages = widen(costs.trials) + steps
    stages = iszero(mobile) ? minimum_stages : widen(costs.force_evals ÷ mobile)
    minimum_stages <= stages <= 2 * widen(costs.trials) &&
        costs.force_evals == stages * mobile &&
        costs.deposits >= widemul(count, costs.trials) + 2 * widen(costs.force_evals) &&
        costs.fft_calls >= 17 * stages + 26 * widen(steps) &&
        costs.report_cells >= costs.trials &&
        all(_EC_COST_KEYS) do name
            cap = getproperty(control, Symbol("max_", name))
            getproperty(costs, name) <= widemul(steps, cap)
        end &&
        boundary.localization.evaluations <= widemul(steps, settings.max_evaluations) &&
        boundary.localization.root_candidates <= widemul(steps, settings.max_crossings) ||
        throw(ArgumentError("persistent NGP prior work counters differ"))
    return nothing
end

function _planar_ngp_add_work(previous, increment)
    return NamedTuple{_PLANAR_NGP_WORK_KEYS}(
        map(_PLANAR_NGP_WORK_KEYS) do name
            getproperty(previous, name) + getproperty(increment, name)
        end,
    )
end

# At a tie either neighboring node touches the position. A tracer carries
# no charge, so the deposited density cannot identify which force to use.
# Follow all transfers from the preceding boundary, including zero-time
# jumps. Copy the owner rows only when a transfer actually occurs.
function _planar_ngp_carried_owners(st, earlier, current, report)
    expected = earlier.owners
    actual = current.owners
    expected isa Vector{Vector{Int}} &&
        actual isa Vector{Vector{Int}} &&
        length(expected) == length(actual) == length(st.bindings) || return false
    for s in eachindex(expected)
        length(expected[s]) == length(actual[s]) == st.bindings[s].count || return false
    end
    n = only(st.inner.g.n)
    for flight in report.accepted
        rows = flight.crossings
        rows isa Vector{_EMPIC1DNGPCrossing} && length(rows) == length(flight.roots) || return false
        isempty(rows) && continue
        expected === earlier.owners && (expected = map(copy, expected))
        previous = (0, 0)
        for (row, root) in zip(rows, flight.roots)
            s, p, d = row.population, row.particle, row.direction
            (s, p) > previous &&
                (s, p, d) == (root.population, root.particle, root.direction) &&
                checkbounds(Bool, expected, s) &&
                checkbounds(Bool, expected[s], p) &&
                st.configuration.mobile[s] &&
                st.species[s].id[p] == row.id &&
                d in (-1, 1) &&
                1 <= row.from <= n &&
                row.from == expected[s][p] &&
                row.to == mod1(row.from + d, n) || return false
            expected[s][p] = row.to
            previous = (s, p)
        end
    end
    return isequal(expected, actual)
end

# An unchanged pending interval can be shifted bodily inside a
# retimed calendar. The decisions determine its absolute endpoints.
function _planar_ngp_carried_calendar(st, earlier, current, report)
    haskey(st.configuration, :nominal) || return true
    initial = earlier.calendar
    isempty(report.decisions) && return _ec_identical(initial, current.calendar)
    admitted = get(report, :nominal_admission, st.configuration.nominal)
    last, next = copy(initial.last), copy(initial.next)
    length(last) == length(next) == length(st.bindings) || return false
    for decision in report.decisions
        i = decision.species
        checkbounds(Bool, next, i) &&
            st.configuration.mobile[i] &&
            next[i] == decision.time &&
            report.source_start <= decision.time < report.source_finish &&
            isequal(decision.interval, admitted.interval[i]) &&
            decision.deadline == decision.time + _exact_rational(decision.interval) || return false
        last[i], next[i] = decision.time, decision.deadline
    end
    return _ec_identical((; last, next), current.calendar)
end

# Smooth work and the jump impulse use stored binary values. The particle
# equation also determines the initial kinetic energy separately from
# the total, even after earlier macros have been discarded.
function _planar_ngp_balanced(boundary, kinetic, field)
    w = boundary.work
    initial_kinetic = kinetic - w.particle_work - w.particle_defect
    return 0 <= initial_kinetic <= boundary.initial_energy &&
           all(x -> ispow2(denominator(x)), values(w)) &&
           w.total_defect == w.field_defect + w.particle_defect + w.coupling_defect &&
           w.coupling_defect == w.particle_work - w.work_used &&
           w.total_defect == kinetic + field - boundary.initial_energy
end

# The current boundary becomes the next replay origin. Check the carried
# totals and recommendation against the report before discarding it. This
# requires no additional force, deposition or Fourier work.
function _planar_ngp_carried(st, state, control)
    current, earlier, report = state.current, state.previous, state.report
    iszero(current.clock.step) && return nothing
    earlier isa NamedTuple ||
        throw(ArgumentError("persistent NGP continuity needs the preceding macro boundary"))
    report isa NamedTuple && !isempty(report.accepted) ||
        throw(ArgumentError("persistent NGP replay lacks the last macro report"))
    _planar_ngp_carried_owners(st, earlier, current, report) ||
        throw(ArgumentError("persistent NGP carried owners differ from the accepted crossings"))
    _planar_ngp_carried_calendar(st, earlier, current, report) ||
        throw(ArgumentError("persistent NGP carried calendar differs from the accepted decisions"))
    # A zero-time jump cannot reach the end of a positive request.
    last_row = last(report.accepted)
    last_row.smooth === nothing &&
        throw(ArgumentError("persistent NGP macro lacks a final smooth flight"))
    smooth = (dt = last_row.duration, norm = last_row.smooth.norm)
    hint = _empic1d_ngp_recommend(smooth, last_row.jump, last_row.horizon, control)
    charged = _ec_cost_add(report.costs, report.publication_costs)
    _ec_identical(current.clock.source_time, last_row.source_after) &&
        _ec_identical(current.clock.elapsed, last_row.elapsed_after) &&
        isequal(current.clock.next_h, hint) &&
        _ec_identical(current.work, _planar_ngp_add_work(earlier.work, report.work)) &&
        _ec_identical(current.costs, _ec_cost_add(earlier.costs, charged)) &&
        _ec_identical(
            current.localization,
            map(Base.checked_add, earlier.localization, report.localization),
        ) || throw(ArgumentError("persistent NGP carried history differs from its macro report"))
    _planar_ngp_balanced(current, report.work.kinetic_after, report.work.field_after) ||
        throw(ArgumentError("persistent NGP cumulative work differs from its final energy"))
    return nothing
end

function _planar_ngp_ready(st::PlanarNGPEMPICStepper{T}, species) where {T}
    charges = _planar_ngp_binding(st, species)
    state = st.state
    state === nothing && throw(ArgumentError("initialize the persistent NGP collection before use"))
    current = state.current
    clock = current.clock
    settings = st.configuration
    future = _planar_ngp_future(settings, state)
    quantum = get(settings, :adaptive_nominal_quantum, nothing)
    if quantum !== nothing
        hint = clock.next_h
        future.pending isa Tuple &&
            hint isa T &&
            settings.control.h_min <= hint <= settings.control.h_max ||
            throw(ArgumentError("adaptive NGP requires represented pending intervals and sample"))
        _empic1d_ngp_nominal_check_proposal(T, future.proposal, settings.mobile, quantum)
    end
    if future.proposal !== nothing
        _empic1d_ngp_nominal_validate(
            T,
            current.calendar,
            future.proposal,
            settings.mobile,
            clock.source_time,
            _planar_ngp_nominal_minimum(settings);
            pending = future.pending,
        )
        quantum === nothing || _empic1d_ngp_nominal_check_lattice(clock, current.calendar, quantum)
    end
    published_clock = (clock.time, clock.step, clock.last_dt, clock.last_sub_dt)
    inner = st.inner
    work = _empic_collection(inner)
    work.initialized[] &&
        length(work.owners) == length(st.species) == length(current.species) &&
        all(p -> p[1] === p[2], zip(work.owners, st.species)) &&
        isequal(_planar_ngp_clock(inner), published_clock) &&
        isequal(inner.Bz, inner.Bzc) &&
        isequal(_empic_physical_fields(inner), current.fields) &&
        all(
            pair -> isequal(_checkpoint_particle_state(pair[1]), pair[2]),
            zip(st.species, current.species),
        ) || throw(ArgumentError("persistent NGP published state changed outside its phase owner"))
    _planar_ngp_history(st, current)
    _planar_ngp_carried(st, state, settings.control)
    return charges, current
end

function _planar_ngp_publish!(st, state)
    current = state.current
    inner = st.inner
    work = _empic_collection(inner)
    # Reserve mutable owner inventory before writing any of the completed phase.
    sizehint!(work.owners, length(st.species); shrink = false)
    for (ps, row) in zip(st.species, current.species)
        foreach(copyto!, ps.x, row.x)
        foreach(copyto!, ps.v, row.v)
        copyto!(ps.weight, row.weight)
        copyto!(ps.id, row.id)
        copyto!(ps.tag, row.tag)
        ps.q, ps.m = row.q, row.m
    end
    _copy_checkpoint_fields!(_empic_physical_fields(inner), current.fields)
    _ec_sync_magnetic!(inner)
    clock = current.clock
    inner.time[], inner.step[] = clock.time, clock.step
    inner.last_dt[], inner.last_sub_dt[] = clock.last_dt, clock.last_sub_dt
    empty!(work.owners)
    append!(work.owners, st.species)
    work.initialized[] = true
    st.state = state
    return st
end

function _planar_ngp_constraint!(stage, fields, control, meter)
    constraint = _ec_constraint(stage, meter)
    norm = _ec_observed_constraint_norm(constraint, fields, stage, stage, control)
    max(norm.electric, norm.magnetic) <= 1 ||
        throw(ArgumentError("persistent NGP full-time field constraint differs"))
    return nothing
end

function init!(st::PlanarNGPEMPICStepper{T}, species::AbstractVector = st.species) where {T}
    _planar_ngp_acquire!(st)
    try
        charges = _planar_ngp_binding(st, species)
        inner = st.inner
        g = inner.g
        settings = st.configuration
        source = _empic1d_ngp_input_species(g, st.species)
        for ps in source
            apply_periodic!(ps, (zero(T),), g.L)
        end
        meter = _ec_meter(settings.control)
        _empic1d_ngp_charge_visits!(meter, source)
        inventory = _empic1d_ngp_inventory(source, nothing, g, inner.n0)
        target = _empic_collection_charge_target(inner, _empic_collection(inner), charges)
        rho = _empic1d_ngp_materialize(T, inventory.charge, target)
        stage = _ec_new_stage(inner)
        seeds = _empic_collection_seed_fields(inner)
        all(a -> all(isfinite, a), seeds) ||
            throw(ArgumentError("persistent NGP full-time seed fields must be finite"))
        foreach(copyto!, _empic_collection_seed_fields(stage), seeds)
        copyto!(stage.rho_n, rho)
        _ec_initialize_fields!(stage, meter)
        fields = _ec_copy_fields(_empic_physical_fields(stage))
        _planar_ngp_constraint!(stage, fields, settings.control, meter)
        K, U = _ec_energy(stage, source)
        z = zero(_EMPIC1DNGPQ)
        current = (
            species = _planar_ngp_particle_records(source),
            fields = fields,
            owners = inventory.nodes,
            clock = (
                time = zero(T),
                step = 0,
                last_dt = zero(T),
                last_sub_dt = zero(T),
                source_time = z,
                elapsed = z,
                next_h = settings.control.h_max,
            ),
            initial_energy = K + U,
            work = _planar_ngp_zero_work(),
            costs = _ec_zero_costs(),
            localization = _planar_ngp_zero_localization(),
        )
        if haskey(settings, :nominal)
            calendar = _empic1d_ngp_nominal_seed(length(source))
            current = merge(current, (calendar = calendar,))
        end
        state = (current = current, previous = nothing, report = nothing)
        if haskey(settings, :adaptive_nominal_quantum)
            pending = _planar_ngp_fixed_pending(T, settings, current.clock)
            retiming = (future = settings.nominal, pending = pending, admission = nothing)
            state = merge(state, (; retiming))
        end
        return _planar_ngp_publish!(st, state)
    finally
        st.busy[] = false
    end
end

function _planar_ngp_run(
    st::PlanarNGPEMPICStepper{T},
    origin,
    species,
    duration,
    schedule,
) where {T}
    settings = st.configuration
    clock = origin.clock
    fields = (Ex = origin.fields.Ex, Ey = origin.fields.Ey, Bz = origin.fields.Bz)
    quantum = get(settings, :adaptive_nominal_quantum, nothing)
    nominal = if quantum === nothing
        schedule.proposal
    else
        isinteger(_exact_rational(duration) / _exact_rational(quantum)) || throw(
            ArgumentError("adaptive NGP macro duration must be an exact multiple of its quantum"),
        )
        _empic1d_ngp_nominal_sample(schedule.proposal, settings.mobile, clock.next_h::T, quantum)
    end
    return empic1d_ngp_macro(
        st.inner.g,
        species,
        origin.owners,
        fields,
        duration,
        settings.control;
        mobile = Bool[settings.mobile...],
        c = settings.c,
        time = clock.time,
        source_time = clock.source_time,
        elapsed = clock.elapsed,
        next_h = clock.next_h,
        charge_before = origin.fields.rho_np1,
        background_charge = settings.background,
        neutralize = settings.neutrality === :neutralize,
        charge_atol = settings.charge_atol,
        field_atol = settings.field_atol,
        jump_rtol = settings.jump_rtol,
        max_evaluations = settings.max_evaluations,
        max_crossings = settings.max_crossings,
        nominal,
        calendar = get(origin, :calendar, nothing),
        pending = schedule.pending,
    )
end

function _planar_ngp_final_current(accepted)
    for i = length(accepted):-1:1
        smooth = accepted[i].result.smooth
        smooth === nothing || return smooth
    end
    throw(ArgumentError("positive NGP macro must carry an accepted smooth interval"))
end

function _planar_ngp_candidate(st, origin, replay)
    phase = replay.phase
    smooth = _planar_ngp_final_current(replay.accepted)
    fields = (
        Ex = copy(phase.fields.Ex),
        Ey = copy(phase.fields.Ey),
        Bz = copy(phase.fields.Bz),
        Jx = copy(smooth.high.fields.Jx),
        Jy = copy(smooth.high.fields.Jy),
        rho_n = copy(phase.charge),
        rho_np1 = copy(phase.charge),
    )
    totals = _planar_ngp_add_work(origin.work, replay.work)
    control = st.configuration.control
    meter = _ec_meter(control)
    for name in _EC_COST_KEYS
        _ec_charge!(meter, name, getproperty(replay.costs, name))
    end
    if haskey(st.configuration, :adaptive_nominal_quantum)
        # The macro meters the sampled proposal and pending rows. The original
        # interval caps and event budget are a separate replay operand.
        _ec_charge!(meter, :report_cells, Base.checked_add(length(st.configuration.mobile), 1))
    end
    probe = _ec_new_stage(st.inner)
    _ec_restore_fields!(probe, fields)
    _planar_ngp_constraint!(probe, fields, control, meter)
    costs = _ec_costs(meter)
    end_energy = replay.work.field_after + replay.work.kinetic_after
    end_energy - origin.initial_energy == totals.total_defect ||
        throw(ArgumentError("persistent NGP cumulative work differs from its final energy"))
    current = (
        species = _planar_ngp_particle_records(phase.species),
        fields = fields,
        owners = map(copy, phase.owners),
        clock = (
            time = phase.time,
            step = Base.checked_add(origin.clock.step, 1),
            last_dt = replay.requested,
            last_sub_dt = smooth.dt,
            source_time = phase.source_time,
            elapsed = phase.elapsed,
            next_h = phase.next_h,
        ),
        initial_energy = origin.initial_energy,
        work = totals,
        costs = _ec_cost_add(origin.costs, costs),
        localization = map(Base.checked_add, origin.localization, replay.localization),
    )
    if haskey(origin, :calendar)
        current = merge(current, (calendar = deepcopy(phase.calendar),))
    end
    return current, _ec_cost_sub(costs, replay.costs)
end

function _planar_ngp_report(replay, publication_costs)
    accepted = map(replay.accepted) do row
        result = row.result
        smooth = result.smooth
        jump = result.jump
        roots = map(result.plan.phase.roots) do root
            return (
                population = root.population,
                particle = root.particle,
                direction = root.direction,
                cut = root.cut,
                coefficients = root.coefficients,
                bracket = root.bracket,
                exact = root.exact,
            )
        end
        return (
            attempt = row.attempt,
            source = row.source,
            gap = row.gap,
            horizon = row.horizon,
            duration = result.plan.duration,
            bracket = result.plan.phase.bracket,
            crossings = jump === nothing ? _EMPIC1DNGPCrossing[] : copy(jump.crossings),
            roots = roots,
            smooth = smooth === nothing ? nothing :
                     (norm = smooth.norm, continuity = smooth.continuity, work = smooth.work),
            jump = jump === nothing ? nothing :
                   (work = jump.work, continuity = jump.continuity, gauss = jump.gauss),
            source_after = result.phase.source_time,
            public_after = result.phase.time,
            elapsed_after = result.phase.elapsed,
            costs = row.costs,
            localization = row.localization,
        )
    end
    report = (
        requested = replay.requested,
        source_start = replay.source_start,
        source_finish = replay.source_finish,
        attempts = replay.attempts,
        accepted = accepted,
        rejected = deepcopy(replay.rejected),
        work = replay.work,
        costs = replay.costs,
        publication_costs = publication_costs,
        accepted_totals = replay.accepted_totals,
        rejected_totals = replay.rejected_totals,
        localization = replay.localization,
    )
    decisions = get(replay, :decisions, nothing)
    decisions === nothing && return report
    admitted = merge(report, (decisions = copy(decisions),))
    if haskey(replay, :admission)
        return merge(admitted, (nominal_admission = replay.admission,))
    end
    return admitted
end

function _planar_ngp_historical_schedule(st::PlanarNGPEMPICStepper{T}, state) where {T}
    settings = st.configuration
    retiming = get(state, :retiming, nothing)
    retiming === nothing && return _planar_ngp_future(settings, state)
    admitted = retiming.admission
    admitted isa NamedTuple{(:proposal, :pending)} && (
        admitted.pending isa Tuple || (
            !haskey(settings, :adaptive_nominal_quantum) &&
            admitted.pending === nothing &&
            _ec_identical(admitted.proposal, settings.nominal)
        )
    ) || throw(ArgumentError("persistent NGP replay lacks its historical nominal proposal"))
    _empic1d_ngp_nominal_check_proposal(
        T,
        admitted.proposal,
        settings.mobile,
        _planar_ngp_nominal_minimum(settings),
    )
    return admitted
end

function _planar_ngp_replay_completed(
    st::PlanarNGPEMPICStepper{T},
    state,
    particles,
    admission,
) where {T}
    previous, report = state.previous, state.report
    report isa NamedTuple ||
        throw(ArgumentError("persistent NGP replay lacks the last macro report"))
    duration = get(report, :requested, nothing)
    duration isa T && isfinite(duration) && duration > 0 ||
        throw(ArgumentError("persistent NGP replay macro duration differs"))
    replay = _planar_ngp_run(st, previous, particles, duration, admission)
    candidate, publication_costs = _planar_ngp_candidate(st, previous, replay)
    _ec_identical(candidate, state.current) &&
        _ec_identical(_planar_ngp_report(replay, publication_costs), report) ||
        throw(ArgumentError("persistent NGP state differs from exact macro replay"))
    retiming = get(state, :retiming, nothing)
    if retiming !== nothing
        pending =
            admission.pending === nothing ?
            _planar_ngp_fixed_pending(T, st.configuration, candidate.clock) : replay.pending
        _ec_identical(pending, retiming.pending) ||
            throw(ArgumentError("persistent NGP pending intervals differ from exact macro replay"))
    end
    return replay, publication_costs
end

function _planar_ngp_observe_continuity(st, state, current)
    meter = _ec_meter(st.configuration.control)
    rho = current.fields.rho_np1
    if iszero(current.clock.step)
        receipt = _empic1d_ngp_macro_continuity(st.inner.g, rho, rho, (), meter)
        return merge(
            receipt,
            (
                duration = current.clock.last_dt,
                replay_costs = _ec_zero_costs(),
                observation_costs = _ec_costs(meter),
            ),
        )
    end

    previous = state.previous
    previous isa NamedTuple ||
        throw(ArgumentError("persistent NGP continuity needs the preceding macro boundary"))
    admission = _planar_ngp_historical_schedule(st, state)
    particles = _ec_snapshot_check(st.inner, (species = previous.species, fields = previous.fields))
    replay, publication = _planar_ngp_replay_completed(st, state, particles, admission)
    replay_costs = _ec_cost_add(replay.costs, publication)
    for key in _EC_COST_KEYS
        _ec_charge!(meter, key, getproperty(replay_costs, key))
    end
    receipt = _empic1d_ngp_macro_continuity(
        st.inner.g,
        previous.fields.rho_np1,
        rho,
        replay.accepted,
        meter,
    )
    receipt.elapsed == current.clock.elapsed - previous.clock.elapsed ||
        throw(ArgumentError("persistent NGP continuity elapsed duration differs from its macro"))
    return merge(
        receipt,
        (
            duration = replay.requested,
            replay_costs = replay_costs,
            observation_costs = _ec_cost_sub(_ec_costs(meter), replay_costs),
        ),
    )
end

"""
    charge_conservation_residual(st::PlanarNGPEMPICStepper, [dt]; details=false)

Observe the last completed macro's continuity on the represented Fourier
derivative range. The accepted smooth current and zero-time impulses are
composed from a metered replay of the accepted macro. If supplied, `dt`
must match the represented duration of that macro. An initialized seed
returns zero. With `details=true`, return the exact charge difference and
integrated current, absolute residual, component bound, excluded DC and
Nyquist observations, and observation and replay costs along with the
relative residual.
"""
function charge_conservation_residual(
    st::PlanarNGPEMPICStepper{T},
    dt::Union{Nothing,Real} = nothing;
    details::Bool = false,
) where {T}
    _planar_ngp_acquire!(st)
    try
        _, current = _planar_ngp_ready(st, st.species)
        if dt !== nothing
            h = _validated_nonnegative_dt(T, dt; name = "persistent NGP continuity duration")
            isfinite(dt) && h == current.clock.last_dt && (iszero(dt) || !iszero(h)) ||
                throw(ArgumentError("persistent NGP continuity requires the last macro duration"))
        end
        !details && iszero(current.clock.step) && return zero(_EMPIC1DNGPQ)
        observation = _planar_ngp_observe_continuity(st, st.state::NamedTuple, current)
        return details ? observation : observation.relative
    finally
        st.busy[] = false
    end
end

function step!(st::PlanarNGPEMPICStepper{T}, species::AbstractVector, dt::Real) where {T}
    _planar_ngp_acquire!(st)
    try
        _, current = _planar_ngp_ready(st, species)
        context = "persistent NGP macro duration"
        duration = _require_resolved_dt(context, _validated_nonnegative_dt(T, dt; name = context))
        isfinite(dt) && _stored_nonnegative(dt) && (iszero(dt) || !iszero(duration)) ||
            throw(ArgumentError("persistent NGP macro duration must remain represented"))
        _require_original_dt(context, duration, dt)
        iszero(duration) && return st
        state = st.state::NamedTuple
        schedule = _planar_ngp_future(st.configuration, state)
        replay = _planar_ngp_run(st, current, st.species, duration, schedule)
        candidate, publication_costs = _planar_ngp_candidate(st, current, replay)
        report = _planar_ngp_report(replay, publication_costs)
        completed = (current = candidate, previous = current, report = report)
        if schedule.pending !== nothing
            retiming = (future = schedule.proposal, pending = replay.pending, admission = schedule)
            completed = merge(completed, (retiming = retiming,))
        end
        return _planar_ngp_publish!(st, completed)
    finally
        st.busy[] = false
    end
end

"""
    set_empic1d_schedule!(st::PlanarNGPEMPICStepper; species_dt=nothing, event_budget=nothing)

Replace the future nominal intervals or event budget at an initialized
boundary. Supply a vector of represented intervals in population order.
`nothing` retains the current value. In adaptive nominal mode the intervals
are future caps. Each mobile population keeps its pending interval and
deadline and uses the new cadence when next due.
The accepted field, particle, calendar and replay state stay at their
completed phase. Construct with a nominal schedule before calling this
method.
"""
function set_empic1d_schedule!(
    st::PlanarNGPEMPICStepper{T};
    species_dt = nothing,
    event_budget = nothing,
) where {T}
    _planar_ngp_acquire!(st)
    try
        _, current = _planar_ngp_ready(st, st.species)
        settings = st.configuration
        haskey(settings, :nominal) || throw(
            ArgumentError("construct persistent NGP with species_dt before updating its schedule"),
        )
        state = st.state::NamedTuple
        old = _planar_ngp_future(settings, state)
        intervals = species_dt === nothing ? collect(old.proposal.interval) : species_dt
        budget = event_budget === nothing ? old.proposal.budget : event_budget
        future = _empic1d_ngp_nominal_proposal(T, settings.mobile, intervals, budget)
        _empic1d_ngp_nominal_check_minimum(
            future,
            settings.mobile,
            _planar_ngp_nominal_minimum(settings),
        )
        _ec_identical(future, old.proposal) && return st
        retiming = if old.pending === nothing
            pending = _planar_ngp_fixed_pending(T, settings, current.clock)
            admission = state.report === nothing ? nothing : old
            (future = future, pending = pending, admission = admission)
        else
            merge(state.retiming, (future = future,))
        end
        st.state = merge(state, (retiming = retiming,))
        return st
    finally
        st.busy[] = false
    end
end

step!(st::PlanarNGPEMPICStepper, dt::Real) = step!(st, st.species, dt)
init_empic!(st::PlanarNGPEMPICStepper, species::AbstractVector = st.species) = init!(st, species)
step_empic!(st::PlanarNGPEMPICStepper, species::AbstractVector, dt::Real) = step!(st, species, dt)
step_empic!(st::PlanarNGPEMPICStepper, dt::Real) = step!(st, dt)

function electromagnetic_diagnostics(
    st::PlanarNGPEMPICStepper{T},
    species::AbstractVector = st.species;
    macro_continuity::Bool = false,
) where {T}
    _planar_ngp_acquire!(st)
    try
        charges, current = _planar_ngp_ready(st, species)
        inner = st.inner
        moments = _empic_collection_moment_diagnostics(
            inner,
            st.species,
            charges,
            _empic_collection(inner),
        )
        state = st.state::NamedTuple
        _, policy = _planar_ngp_schema(st.configuration, state)
        result = merge(
            moments,
            (
                phase_policy = policy,
                velocity_time_offsets = zeros(T, length(st.species)),
                magnetic_time_offset = zero(T),
                clock = current.clock,
                owners = deepcopy(current.owners),
                work = deepcopy(current.work),
                costs = current.costs,
                localization = current.localization,
                last_ngp_macro = deepcopy(state.report),
            ),
        )
        if macro_continuity
            continuity = _planar_ngp_observe_continuity(st, state, current)
            result = merge(result, (macro_continuity = continuity,))
        end
        future = _planar_ngp_future(st.configuration, state)
        if future.proposal === nothing
            return result
        end
        result = merge(
            result,
            (
                species_dt = future.proposal.interval,
                event_budget = future.proposal.budget,
                last_deadline = copy(current.calendar.last),
                next_deadline = copy(current.calendar.next),
            ),
        )
        if future.pending === nothing
            return result
        end
        admission = state.retiming.admission
        result = merge(
            result,
            (
                pending_species_dt = future.pending,
                admission_schedule = admission === nothing ? nothing : admission.proposal,
            ),
        )
        quantum = get(st.configuration, :adaptive_nominal_quantum, nothing)
        if quantum !== nothing
            sample = current.clock.next_h::T
            next = _empic1d_ngp_nominal_sample(
                future.proposal,
                st.configuration.mobile,
                sample,
                quantum,
            )
            prior = state.report
            admitted = prior === nothing ? nothing : prior.nominal_admission.interval
            result = merge(
                result,
                (
                    adaptive_nominal_quantum = quantum,
                    nominal_sample = sample,
                    next_nominal_species_dt = next.interval,
                    last_nominal_species_dt = admitted,
                ),
            )
        end
        return result
    finally
        st.busy[] = false
    end
end
