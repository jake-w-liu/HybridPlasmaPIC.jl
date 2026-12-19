function _aep_initial_emission(::Type{T}, particles) where {T}
    seed = zero(UInt64)
    seen = Set{UInt64}()
    for ps in particles, id in ps.id
        id > 0 && !(id in seen) || throw(
            ArgumentError("adaptive EMPIC emission requires globally unique positive initial IDs"),
        )
        push!(seen, id)
        seed = max(seed, id)
    end
    return _AdaptiveYeeEmissionState(
        seed,
        seed,
        zeros(Int, length(particles)),
        zeros(_CompositeQ, length(particles)),
        fill(_aep_zero_capture_amounts(), 2, 3),
        0,
        _AdaptiveYeeEmissionEvent{T}[],
    )
end

function _aep_emission_flight(event::_AdaptiveYeeEmissionEvent{T}, h, topology) where {T}
    Q = _exact_rational
    all(isfinite, event.point) &&
        all(isfinite, event.velocity) &&
        isfinite(event.weight) &&
        _stored_positive(event.weight) &&
        h > 0 || throw(
        ArgumentError(
            "adaptive EMPIC emission requires finite positions and velocities, positive weight and time",
        ),
    )
    point, velocity = map(Q, event.point), map(Q, event.velocity)
    lengths, periodic = map(Q, topology.L), topology.periodic_axes
    all(d -> periodic[d] ? 0 <= point[d] < lengths[d] : 0 <= point[d] <= lengths[d], 1:3) ||
        throw(ArgumentError("adaptive EMPIC emission point is outside the represented domain"))
    sides = _aep_touching_pec_faces(point, lengths, periodic)
    any(!iszero, sides) && all(d -> iszero(sides[d]) || sides[d] * velocity[d] < 0, 1:3) || throw(
        ArgumentError(
            "adaptive EMPIC emission must start on PEC and point inward on each touched face",
        ),
    )
    interval, hit = _aep_next_contact(point, velocity, lengths, periodic, h)
    endpoint = map((x, v) -> x + interval * v, point, velocity)
    if any(!iszero, hit)
        interval > 0 ||
            throw(ArgumentError("adaptive EMPIC emission has no positive opening flight"))
        site = _aep_canonical_wall_point(endpoint, lengths, periodic)
        contact = (parameter = interval / h, sides = hit, point = site)
        return (; point, sides, stored = nothing, lifted = endpoint, contact)
    end
    landing = ntuple(3) do d
        periodic[d] && return _periodic_represented_lift(endpoint[d], topology.L[d])
        0 < endpoint[d] < lengths[d] ||
            throw(ArgumentError("adaptive EMPIC surviving emission leaves the strict interior"))
        stored = _aep_wall_endpoint(T, endpoint[d], lengths[d])
        return (wrapped = stored, lifted = Q(stored))
    end
    return (;
        point,
        sides,
        stored = map(x -> x.wrapped, landing),
        lifted = map(x -> x.lifted, landing),
        contact = nothing,
    )
end

function _aep_prepare_emission(
    model::AdaptiveYeeEMPIC{T},
    particles,
    request,
    step,
    h;
    old = model._emission,
    trace = nothing,
) where {T}
    request === nothing ||
        _aep_open(model) ||
        throw(ArgumentError("emissions require particle_boundary=:open"))
    old === nothing && return nothing
    request === nothing && (request = ())
    request isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("emissions must be an ordered tuple or one-based vector"))
    request isa AbstractVector && Base.require_one_based_indexing(request)
    prescribed = length(request)
    iszero(prescribed) ||
        !_aep_finite_thermal(model._thermal_inflow) ||
        throw(
            ArgumentError(
                "adaptive EMPIC finite thermal stock cannot be bypassed by prescribed emission",
            ),
        )
    prescribed <= model.max_wall_contacts ||
        throw(ArgumentError("adaptive EMPIC emissions exceed the contact budget"))

    thermal_count, thermal_rows = 0, ()
    if trace !== nothing
        inflow = model._thermal_inflow
        schedule = _aep_thermal_schedule(inflow, model.coupling.topology, step, h)
        thermal_count = _aep_thermal_birth_count(schedule)
        thermal_count <= inflow.max_births || throw(
            ArgumentError(
                "adaptive EMPIC thermal inflow exceeds the configured per-inner birth limit",
            ),
        )
        thermal_rows = _aep_thermal_birth_rows(model, particles, schedule, step, h)
    end
    total = prescribed + thermal_count
    total <= model.max_wall_contacts ||
        throw(ArgumentError("adaptive EMPIC emissions exceed the contact budget"))
    total <= typemax(UInt64) - old.last_id ||
        throw(OverflowError("adaptive EMPIC emission exhausted particle IDs"))
    if iszero(total)
        result =
            isempty(old.opening) ? old :
            _AdaptiveYeeEmissionState(
                old.seed_last_id,
                old.last_id,
                old.counts,
                old.charge,
                old.faces,
                0,
                _AdaptiveYeeEmissionEvent{T}[],
            )
        return _aep_trace_opening!(trace, step, prescribed, result)
    end

    counts, charge, faces = copy(old.counts), copy(old.charge), copy(old.faces)
    events = _AdaptiveYeeEmissionEvent{T}[]
    sizehint!(events, Int(total))
    id, budget = old.last_id, model.max_wall_contacts
    for source in Iterators.flatten((request, thermal_rows))
        fields = (:population, :position, :velocity, :weight)
        source isa NamedTuple &&
            all(key -> haskey(source, key), fields) &&
            all(key -> key in (fields..., :tag), keys(source)) || throw(
            ArgumentError(
                "emission rows require population, position, velocity and weight, with optional tag",
            ),
        )
        source.population isa Integer && 1 <= source.population <= length(particles) ||
            throw(ArgumentError("emission requires an existing adaptive EMPIC population"))
        source.position isa NTuple{3,Real} &&
            source.velocity isa NTuple{3,Real} &&
            source.weight isa Real || throw(
            ArgumentError(
                "emission position and velocity require three real components and a real weight",
            ),
        )
        tag = get(source, :tag, UInt32(0))
        tag isa Integer && 0 <= tag <= typemax(UInt32) ||
            throw(ArgumentError("emission tag must fit in UInt32"))
        s = Int(source.population)
        weight = _require_finite_positive_real("emission weight", source.weight, T)
        point = map(value -> _require_finite_real("emission position", value, T), source.position)
        velocity =
            map(value -> _require_finite_real("emission velocity", value, T), source.velocity)
        id = Base.checked_add(id, one(UInt64))
        event = _AdaptiveYeeEmissionEvent(s, id, UInt32(tag), weight, point, velocity)
        flight = _aep_emission_flight(event, h, model.coupling.topology)
        budget -= count(!iszero, flight.sides)
        contact = flight.contact
        if contact !== nothing
            budget -= count(!iszero, contact.sides)
        end
        budget >= 0 || throw(ArgumentError("adaptive EMPIC emissions exceed the contact budget"))
        amount = _aep_wall_amount(particles[s], weight, velocity)
        _aep_add_capture_faces!(faces, flight.sides, amount)
        counts[s] = Base.checked_add(counts[s], 1)
        charge[s] += amount.charge
        push!(events, event)
    end
    result = _AdaptiveYeeEmissionState(old.seed_last_id, id, counts, charge, faces, step, events)
    return _aep_trace_opening!(trace, step, prescribed, result)
end

_aep_trace_opening!(::Nothing, step, prescribed, state) = state
function _aep_trace_opening!(trace, step, prescribed, state)
    trace.batches[step-trace.first_step+1] =
        _AdaptiveYeeOpeningBatch(prescribed, copy(state.opening))
    return state
end

function _aep_opening_rows(emission, step)
    (emission === nothing || emission.opening_step != step) && return ()
    return emission.opening
end

function _aep_opening_context(model, emission, step, species; trace = model._thermal_openings)
    rows = trace === nothing ? _aep_opening_rows(emission, step) : _aep_trace_rows(trace, step)
    return isempty(rows) ? nothing : _aep_opening_account(rows, species, model.coupling.topology)
end

function _aep_emit_particles!(
    model::AdaptiveYeeEMPIC{T},
    source,
    destination,
    capture,
    surface,
    after,
    impulse,
    rows,
    opening,
    h,
    events,
    budget,
) where {T}
    Q = _exact_rational
    coupling = model.coupling
    topology = coupling.topology
    lengths, periodic = map(Q, topology.L), topology.periodic_axes
    for event in rows
        s = event.population
        ps = destination[s]
        flight = _aep_emission_flight(event, h, topology)
        contact = flight.contact
        budget -= contact === nothing ? 0 : count(!iszero, contact.sides)
        budget >= 0 ||
            throw(ArgumentError("adaptive EMPIC newborn capture exceeds the contact budget"))
        charge = Q(ps.q) * Q(event.weight)
        _aep_collect_surface!(capture, surface, coupling, flight.point, -charge)
        if !iszero(charge)
            _ayc_lifted_segment_current!(
                impulse,
                coupling,
                flight.point,
                flight.lifted,
                charge,
                lengths,
                periodic,
            )
        end
        if contact !== nothing
            # Opening slots follow all residents and keep their launch order
            # even when a previous newborn was captured before publication.
            opening === nothing &&
                throw(ArgumentError("adaptive EMPIC newborn contact requires its opening receipt"))
            slot = Base.checked_add(length(source[s].weight), opening.births[event.id].ordinal)
            impact = _AdaptiveYeeCaptureEvent(
                s,
                slot,
                contact.parameter,
                contact.sides,
                event.point,
                contact.point,
                event.velocity,
                event.id,
                event.tag,
                event.weight,
            )
            _aep_record_capture!(model, capture, surface, impact, ps, coupling)
            push!(events, impact)
            continue
        end
        stored = flight.stored::NTuple{3,T}
        foreach(push!, ps.x, stored)
        foreach(push!, ps.v, event.velocity)
        push!(ps.weight, event.weight)
        push!(ps.id, event.id)
        push!(ps.tag, event.tag)
        if !iszero(charge)
            _ayc_nodal_charge!(after, coupling, map(Q, stored), charge)
        end
    end
    return nothing
end

function _aep_opening_account(rows, species, topology::AdaptiveYeeTopology{T}) where {T}
    Birth = NamedTuple{(:launch, :ordinal),Tuple{_AdaptiveYeeEmissionEvent{T},Int}}
    births = Dict{UInt64,Birth}()
    counts = zeros(Int, length(species))
    charge = zeros(_CompositeQ, length(species))
    faces = fill(_aep_zero_capture_amounts(), 2, 3)
    contact_count = 0
    lengths = map(_exact_rational, topology.L)
    for event in rows
        s = event.population
        1 <= s <= length(species) ||
            throw(ArgumentError("invalid adaptive EMPIC emission population"))
        point = map(_exact_rational, event.point)
        sides = _aep_touching_pec_faces(point, lengths, topology.periodic_axes)
        count_faces = count(!iszero, sides)
        count_faces > 0 || throw(ArgumentError("adaptive EMPIC emission lacks a PEC face"))
        contact_count = Base.checked_add(contact_count, count_faces)
        amount = _aep_wall_amount(species[s], event.weight, event.velocity)
        _aep_add_capture_faces!(faces, sides, amount)
        counts[s] = Base.checked_add(counts[s], 1)
        haskey(births, event.id) &&
            throw(ArgumentError("adaptive EMPIC opening repeats an issued ID"))
        births[event.id] = (launch = event, ordinal = counts[s])
        charge[s] += amount.charge
    end
    return (; counts, charge, faces, contact_count, births, energy = sum(a -> a.energy, faces))
end

function _aep_validate_emission(
    model::AdaptiveYeeEMPIC{T},
    state,
    species,
    events,
    report,
    step,
    dt;
    trace = model._thermal_openings,
    replay = false,
    opening_capture = true,
) where {T}
    if !_aep_open(model)
        state === nothing && trace === nothing ||
            throw(ArgumentError("adaptive EMPIC policy has an unexpected emission ledger"))
        return zero(_CompositeQ)
    end
    state isa _AdaptiveYeeEmissionState{T} &&
        length(state.counts) == length(state.charge) == length(species) &&
        size(state.faces) == (2, 3) ||
        throw(ArgumentError("invalid adaptive EMPIC emission ledger dimensions"))
    _aep_validate_thermal_openings(model, state, species, trace, report, step, dt; replay)
    total = sum(BigInt, state.counts; init = BigInt(0))
    recent_count = _aep_recent_emission_count(state, trace)
    all(>=(0), state.counts) &&
        BigInt(state.seed_last_id) + total == state.last_id &&
        recent_count <= total <= BigInt(step) * model.max_wall_contacts ||
        throw(ArgumentError("adaptive EMPIC emission count or ID phase differs"))
    if trace === nothing
        expected_step = report === nothing ? step : report.field.start_step + 1
        state.opening_step == (isempty(state.opening) ? 0 : expected_step) ||
            throw(ArgumentError("adaptive EMPIC emission is outside the last opening phase"))
    end
    topology = model.coupling.topology
    for (s, ps) in enumerate(species)
        q = state.charge[s]
        isfinite(q) && (iszero(q) || (state.counts[s] > 0 && sign(q) == sign(ps.q))) ||
            throw(ArgumentError("adaptive EMPIC emission population charge differs"))
    end
    sum(a -> a.charge, state.faces) == sum(state.charge; init = zero(_CompositeQ)) ||
        throw(ArgumentError("adaptive EMPIC emission face and population charges differ"))
    for d = 1:3, f = 1:2
        a = state.faces[f, d]
        isfinite(a.charge) &&
            all(isfinite, a.momentum) &&
            isfinite(a.energy) &&
            a.energy >= 0 &&
            (f == 1 ? a.momentum[d] >= 0 : a.momentum[d] <= 0) ||
            throw(ArgumentError("adaptive EMPIC emission has invalid face amounts"))
        if iszero(total) || topology.periodic_axes[d]
            iszero(a.charge) && all(iszero, a.momentum) && iszero(a.energy) ||
                throw(ArgumentError("adaptive EMPIC emission has a receipt on an inactive face"))
        end
    end
    return _aep_verify_opening(
        model,
        state,
        species,
        events,
        report,
        step,
        dt,
        trace,
        recent_count,
        opening_capture,
    )
end

function _aep_verify_opening(
    model,
    state,
    species,
    events,
    report,
    step,
    dt,
    trace,
    recent_count,
    opening_capture,
)
    topology = model.coupling.topology
    live = Dict{UInt64,Tuple{Int,Int}}()
    for (s, ps) in enumerate(species), p in eachindex(ps.id)
        id = ps.id[p]
        0 < id <= state.last_id && !haskey(live, id) ||
            throw(ArgumentError("adaptive EMPIC live particle has a duplicate or unissued ID"))
        live[id] = (s, p)
    end
    if step == 0
        maximum(keys(live); init = zero(UInt64)) == state.seed_last_id ||
            throw(ArgumentError("adaptive EMPIC initial emission namespace differs"))
    end
    captures = Dict{UInt64,Tuple{Int,eltype(events)}}()
    capture_first = report === nothing ? step : report.field.start_step + 1
    capture_groups = report === nothing ? (events,) : (entry.wall_events for entry in report.inner)
    for (i, group) in enumerate(capture_groups), event in group
        0 < event.id <= state.last_id && !haskey(captures, event.id) && !haskey(live, event.id) ||
            throw(ArgumentError("adaptive EMPIC captured ID is invalid, repeated or still live"))
        captures[event.id] = (capture_first + (i - 1), event)
    end
    iszero(recent_count) && return zero(_CompositeQ)
    recent = _aep_opening_account(_aep_recent_opening_rows(state, trace), species, topology)
    for (s, ps) in enumerate(species)
        remaining = state.counts[s] - recent.counts[s]
        charge = state.charge[s] - recent.charge[s]
        remaining >= 0 && (iszero(charge) || (remaining > 0 && sign(charge) == sign(ps.q))) ||
            throw(ArgumentError("adaptive EMPIC recent emission exceeds the population history"))
    end
    for (receipt, saved) in zip(recent.faces, state.faces)
        receipt.energy <= saved.energy ||
            throw(ArgumentError("adaptive EMPIC recent emission exceeds its energy ledger"))
        if recent.counts == state.counts
            receipt.charge == saved.charge &&
                receipt.momentum == saved.momentum &&
                receipt.energy == saved.energy || throw(
                ArgumentError("adaptive EMPIC complete emission differs from its face ledger"),
            )
        end
    end
    id = state.last_id - UInt64(recent_count)
    h = _exact_rational(dt)
    batch_count = trace === nothing ? 1 : length(trace.batches)
    for i = 1:batch_count
        opening_step = trace === nothing ? state.opening_step : trace.first_step + (i - 1)
        rows = trace === nothing ? state.opening : trace.batches[i].rows
        contacts = model.max_wall_contacts
        for event in rows
            id += one(UInt64)
            event.id == id || throw(ArgumentError("adaptive EMPIC emission IDs changed order"))
            flight = _aep_emission_flight(event, h, topology)
            contacts -= count(!iszero, flight.sides)
            contacts >= 0 ||
                throw(ArgumentError("adaptive EMPIC emission exceeds its opening contact budget"))
            capture = get(captures, event.id, nothing)
            contact = flight.contact
            if contact !== nothing
                opening_capture && capture !== nothing && capture[1] == opening_step || throw(
                    ArgumentError("adaptive EMPIC terminal opening lacks a same-interval capture"),
                )
                contacts -= count(!iszero, contact.sides)
                contacts >= 0 || throw(
                    ArgumentError("adaptive EMPIC terminal opening exceeds the contact budget"),
                )
            elseif haskey(live, event.id)
                s, p = live[event.id]
                ps = species[s]
                s == event.population &&
                    ps.tag[p] == event.tag &&
                    isequal(ps.weight[p], event.weight) || throw(
                    ArgumentError("adaptive EMPIC emitted particle identity or weight differs"),
                )
                if opening_step == step
                    isequal(ntuple(d -> ps.x[d][p], 3), flight.stored) || throw(
                        ArgumentError(
                            "adaptive EMPIC emitted particle endpoint differs from its opening flight",
                        ),
                    )
                end
            else
                capture !== nothing &&
                    capture[1] > opening_step &&
                    capture[2].population == event.population &&
                    capture[2].tag == event.tag &&
                    isequal(capture[2].weight, event.weight) || throw(
                    ArgumentError(
                        "adaptive EMPIC emitted particle is missing or captured before its first completed flight",
                    ),
                )
            end
        end
    end
    return recent.energy
end

function _aep_emission_diagnostics(model, wall, state, step)
    latest = _aep_opening_account(state.opening, model._particles, model.coupling.topology)
    wall = merge(
        wall,
        (
            emitted = (
                opening_step = state.opening_step,
                events = deepcopy(state.opening),
                last_faces = latest.faces,
                launch_energy = latest.energy,
                cumulative_count = copy(state.counts),
                cumulative_population_charge = deepcopy(state.charge),
                cumulative_faces = deepcopy(state.faces),
                last_issued_id = state.last_id,
            ),
        ),
    )
    state.opening_step == step && !isempty(state.opening) || return wall
    impulse = ntuple(3) do d
        ntuple(f -> map(-, wall.wall_vector_impulse[d][f], latest.faces[f, d].momentum), 2)
    end
    return merge(
        wall,
        (
            wall_contact_count = Base.checked_add(wall.wall_contact_count, latest.contact_count),
            wall_vector_impulse = impulse,
            wall_impulse = ntuple(d -> ntuple(f -> impulse[d][f][d], 2), 3),
            wall_work = wall.wall_work + latest.energy,
            wall_energy = wall.wall_energy - latest.energy,
        ),
    )
end
