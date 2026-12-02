struct _AdaptiveYeeWallEvent{T<:Union{Float32,Float64}}
    population::Int
    particle::Int
    parameter::_CompositeQ
    sides::NTuple{3,Int8}
    incoming_normal::NTuple{3,T}
end

"""
    AdaptiveYeeEMPIC(coupling, species; c=1, background_density=0,
                    electric=nothing, magnetic=nothing, particle_boundary=:reject,
                    max_wall_contacts=4096)

Own a fixed-topology CPU 3D3V nonrelativistic particle and electromagnetic
state. Periodic paths wind explicitly. The default requires strictly interior
PEC particle trajectories. The specular policy reflects at PEC faces and
admits closed-wall endpoints. The contact budget counts faces per step.
The field and particles commit at one synchronized phase.
"""
mutable struct AdaptiveYeeEMPIC{T<:Union{Float32,Float64},R<:Tuple}
    const coupling::AdaptiveYeeCoupling{T,R}
    const _sourced::AdaptiveMaxwellSourced{T}
    const background_density::_CompositeQ
    const _background::Vector{_CompositeQ}
    const particle_boundary::Symbol
    const max_wall_contacts::Int
    _particles::Vector{_ElectrostaticHostParticle{3,T}}
    _candidate::Vector{_ElectrostaticHostParticle{3,T}}
    _wall_events::Vector{_AdaptiveYeeWallEvent{T}}
    _candidate_wall_events::Vector{_AdaptiveYeeWallEvent{T}}
    last_kinetic_change::_CompositeQ

    function AdaptiveYeeEMPIC(
        coupling::AdaptiveYeeCoupling{T,R},
        species::AbstractVector;
        c = 1,
        background_density::_AycScalar = 0,
        electric = nothing,
        magnetic = nothing,
        particle_boundary::Symbol = :reject,
        max_wall_contacts::Integer = 4096,
    ) where {T,R}
        isfinite(background_density) ||
            throw(ArgumentError("adaptive EMPIC background density must be finite"))
        particle_boundary in (:reject, :specular) ||
            throw(ArgumentError("adaptive EMPIC particle boundary must be :reject or :specular"))
        0 <= max_wall_contacts <= typemax(Int) ||
            throw(ArgumentError("adaptive EMPIC wall contact budget must be a nonnegative Int"))
        density = _exact_rational(background_density)
        model = new{T,R}(
            coupling,
            AdaptiveMaxwellSourced(coupling.topology; c),
            density,
            _aep_background(coupling, density),
            particle_boundary,
            Int(max_wall_contacts),
            _ElectrostaticHostParticle{3,T}[],
            _ElectrostaticHostParticle{3,T}[],
            _AdaptiveYeeWallEvent{T}[],
            _AdaptiveYeeWallEvent{T}[],
            zero(_CompositeQ),
        )
        return init!(model, species; electric, magnetic)
    end
end

maxwell_cfl(model::AdaptiveYeeEMPIC) = maxwell_cfl(model._sourced)
_aep_specular(model) = model.particle_boundary === :specular

function _aep_background(coupling, density)
    values = fill(zero(_CompositeQ), length(coupling.topology.vertices))
    if !iszero(density)
        for leaf in coupling.tetrahedra, tet in leaf, row in tet.nodal, (id, weight) in row
            values[id] += density * tet.volume * weight / 4
        end
        sum(values; init = zero(_CompositeQ)) ==
            density * sum(coupling.topology.cell_volumes; init = zero(_CompositeQ)) ||
            throw(ArgumentError("adaptive EMPIC uniform background lost nodal charge"))
    end
    return values
end

function _aep_copy(species, ::Type{T}) where {T}
    result = _ElectrostaticHostParticle{3,T}[]
    return _pic_prepare_species_stages!(result, species)
end

_aep_arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)

function _aep_validate_particles(
    coupling::AdaptiveYeeCoupling{T},
    species;
    wall_trace = false,
) where {T}
    Base.require_one_based_indexing(species)
    arrays = Any[]
    for ps in species
        ps isa _ElectrostaticHostParticle{3,T} ||
            throw(ArgumentError("adaptive EMPIC requires ordinary 3D particle vectors at mesh precision"))
        _check_particle_storage_axes(ps)
        _validated_boris_factor(ps)
        for a in ps.v
            all(isfinite, a) || throw(ArgumentError("adaptive EMPIC velocity must be finite"))
        end
        all(w -> isfinite(w) && w >= 0, ps.weight) ||
            throw(ArgumentError("adaptive EMPIC weights must be finite and nonnegative"))
        for p in eachindex(ps.weight)
            x = ntuple(d -> ps.x[d][p], 3)
            all(isfinite, x) ||
                throw(ArgumentError("adaptive EMPIC position must be finite"))
            _ayc_locate(coupling, map(_exact_rational, x), wall_trace)
        end
        append!(arrays, _aep_arrays(ps))
    end
    _yee_check_independent_arrays(arrays)
    return nothing
end

function _aep_charge(model, species)
    charge = copy(model._background)
    wall_trace = _aep_specular(model)
    for ps in species, p in eachindex(ps.weight)
        q = _yee_macrocharge(ps, p, Val(true))
        iszero(q) && continue
        point = ntuple(d -> _exact_rational(ps.x[d][p]), 3)
        _ayc_nodal_charge!(charge, model.coupling, point, q; wall_trace)
    end
    return _ams_charge(model.coupling.topology, charge)
end

function _aep_initial_fields(field, charge, electric, magnetic)
    topology = field.topology
    b = magnetic === nothing ? fill(zero(_CompositeQ), length(topology.faces)) :
        _ayt_values(magnetic, length(topology.faces))
    if electric === nothing
        e = _ams_gauss_electric(field, charge)
    else
        e = _ayt_values(electric, length(topology.edges))
        measured = _amv_electric_charge(field, _ayh_apply(field._hodge.electric, e))
        free = field._hodge.free_vertices
        all(i -> !free[i] || measured[i] == charge[i], eachindex(free)) ||
            throw(ArgumentError("adaptive EMPIC initial electric field violates bulk Gauss"))
    end
    _amv_pec(field._hodge, e, b)
    return e, b
end

"""Replace the owned particle state and initialize its synchronized fields."""
function init!(
    model::AdaptiveYeeEMPIC{T},
    species::AbstractVector;
    electric = nothing,
    magnetic = nothing,
) where {T}
    sourced = model._sourced
    field = sourced._field
    _amv_acquire(field)
    try
        _ams_storage(sourced)
        _aep_validate_particles(model.coupling, species; wall_trace = _aep_specular(model))
        particles = _aep_copy(species, T)
        candidate = _aep_copy(particles, T)
        charge = _aep_charge(model, particles)
        e, b = _aep_initial_fields(field, charge, electric, magnetic)
        _ams_initialize!(sourced, e, b, charge)
        model._particles, model._candidate = particles, candidate
        empty!(model._wall_events)
        empty!(model._candidate_wall_events)
        model.last_kinetic_change = zero(_CompositeQ)
        return model
    finally
        _amv_release(field)
    end
end

function _aep_clock(model)
    step = model._sourced._field.step
    _ams_work(step, model._sourced.last_current_work)
    _aep_kinetic_phase(step, model.last_kinetic_change)
    return nothing
end

function _aep_kinetic_phase(step, delta)
    delta isa _CompositeQ && isfinite(delta) && (!iszero(step) || iszero(delta)) ||
        throw(ArgumentError("adaptive EMPIC kinetic receipt differs from its clock"))
    return nothing
end

function _aep_gather(coupling, e, b, point, wall_trace)
    tet, weights = _ayc_point_tetrahedron(coupling, point; wall_trace)
    return _ayc_electric(tet, weights, e), _ayc_magnetic(tet, point, b)
end

function _aep_kick(coupling, e, b, point, velocity, factor, half, wall_trace)
    iszero(factor) && return velocity
    electric, magnetic = _aep_gather(coupling, e, b, point, wall_trace)
    result = _yee_particle_half_kick(velocity, electric, magnetic, factor, half)
    all(isfinite, result) ||
        throw(ArgumentError("adaptive EMPIC Boris kick exceeds represented range"))
    return result
end

function _aep_wall_schedule(point, displacement, lengths, periodic, remaining)
    bounds = ntuple(3) do d
        x, delta, L = point[d], displacement[d], lengths[d]
        (periodic[d] || iszero(delta)) && return (one(BigInt), zero(BigInt))
        finish = x + delta
        0 < finish < L && return (one(BigInt), zero(BigInt))
        lo, hi = minmax(x, finish)
        lower, upper = ceil(BigInt, lo / L), floor(BigInt, hi / L)
        # A start on a wall counts only if its first motion points outward.
        iszero(x) && delta > 0 && (lower += 1)
        x == L && delta < 0 && (upper -= 1)
        return lower, upper
    end
    contacts = sum(range -> max(zero(BigInt), range[2] - range[1] + 1), bounds)
    contacts <= remaining ||
        throw(ArgumentError("adaptive EMPIC step exceeds its PEC wall contact budget"))
    iszero(contacts) && return Pair{_CompositeQ,NTuple{3,Int8}}[], 0
    schedule = Dict{_CompositeQ,NTuple{3,Int8}}()
    empty_sides = ntuple(_ -> Int8(0), 3)
    for d = 1:3
        for wall in bounds[d][1]:bounds[d][2]
            parameter = (wall * lengths[d] - point[d]) / displacement[d]
            side = iseven(wall) ? Int8(-1) : Int8(1)
            schedule[parameter] = Base.setindex(get(schedule, parameter, empty_sides), side, d)
        end
    end
    return sort!(collect(schedule); by = first), Int(contacts)
end

function _aep_fold(x, length)
    period = 2 * length
    position = mod(x, period)
    return position > length ? period - position : position
end

function _aep_wall_endpoint(::Type{T}, exact, length) where {T}
    0 <= exact <= length ||
        throw(ArgumentError("adaptive EMPIC specular endpoint lies outside its PEC interval"))
    position = _from_exact(T, exact)
    if 0 < exact < length
        0 < _exact_rational(position) < length ||
            throw(ArgumentError("adaptive EMPIC interior endpoint rounds onto a PEC wall"))
    end
    return position
end

function _aep_verify_last_contacts(species, key, recent, h, lengths)
    iszero(key[1]) && return nothing
    ps = species[key[1]]
    for d = 1:3
        last = recent[d]
        last === nothing && continue
        parameter, side, incoming = last
        wall = side < 0 ? zero(_CompositeQ) : lengths[d]
        exact = wall - (1 - parameter) * h * _exact_rational(incoming)
        (isone(parameter) || 0 < exact < lengths[d]) ||
            throw(ArgumentError("adaptive EMPIC wall history misses the terminal contact"))
        position = _aep_wall_endpoint(typeof(incoming), exact, lengths[d])
        isequal(position, ps.x[d][key[2]]) ||
            throw(ArgumentError("adaptive EMPIC wall history differs from its ending position"))
    end
    return nothing
end

function _aep_validate_wall_events(model::AdaptiveYeeEMPIC{T}, events, species, step, dt) where {T}
    events isa Vector{_AdaptiveYeeWallEvent{T}} ||
        throw(ArgumentError("adaptive EMPIC wall history requires canonical event records"))
    isempty(events) && return nothing
    _aep_specular(model) && step > 0 && dt > 0 ||
        throw(ArgumentError("adaptive EMPIC wall history does not match the completed phase"))
    lengths = map(_exact_rational, model.coupling.topology.L)
    periodic = model.coupling.topology.periodic_axes
    h = _exact_rational(dt)
    key = (0, 0)
    latest = zero(_CompositeQ)
    recent = ntuple(_ -> nothing, 3)
    remaining = model.max_wall_contacts
    for event in events
        s, p = event.population, event.particle
        1 <= s <= length(species) && 1 <= p <= length(species[s].weight) ||
            throw(ArgumentError("adaptive EMPIC wall history particle index is invalid"))
        parameter = event.parameter
        isfinite(parameter) && 0 <= parameter <= 1 ||
            throw(ArgumentError("adaptive EMPIC wall history parameter is invalid"))
        if (s, p) == key
            parameter > latest ||
                throw(ArgumentError("adaptive EMPIC wall history did not group simultaneous faces"))
        else
            isless(key, (s, p)) ||
                throw(ArgumentError("adaptive EMPIC wall history particle order changed"))
            _aep_verify_last_contacts(species, key, recent, h, lengths)
            key = (s, p)
            recent = ntuple(_ -> nothing, 3)
        end
        latest = parameter
        contacts = count(side -> !iszero(side), event.sides)
        0 < contacts <= remaining ||
            throw(ArgumentError("adaptive EMPIC wall history exceeds its contact budget"))
        remaining -= contacts
        for d = 1:3
            side, incoming = event.sides[d], event.incoming_normal[d]
            if iszero(side)
                isequal(incoming, zero(T)) ||
                    throw(ArgumentError("adaptive EMPIC noncontact normal receipt must be zero"))
                continue
            end
            side in (-1, 1) && !periodic[d] && isfinite(incoming) && side * incoming > 0 ||
                throw(ArgumentError("adaptive EMPIC wall history incoming direction is invalid"))
            previous = recent[d]
            if previous === nothing
                wall = side < 0 ? zero(_CompositeQ) : lengths[d]
                start = wall - parameter * h * _exact_rational(incoming)
                0 <= start <= lengths[d] && _exact_rational(_from_exact(T, start)) == start ||
                    throw(ArgumentError("adaptive EMPIC wall history has no represented starting point"))
            else
                prior_time, prior_side, prior_incoming = previous
                side == -prior_side && isequal(incoming, -prior_incoming) &&
                    (parameter - prior_time) * h * abs(_exact_rational(incoming)) == lengths[d] ||
                    throw(ArgumentError("adaptive EMPIC repeated contacts differ from the drift"))
            end
            recent = Base.setindex(recent, (parameter, side, incoming), d)
        end
    end
    _aep_verify_last_contacts(species, key, recent, h, lengths)
    return nothing
end

function _aep_wall_receipts(model)
    impulse = fill(zero(_CompositeQ), 2, 3)
    work = zero(_CompositeQ)
    contacts = 0
    for event in model._wall_events
        ps = model._particles[event.population]
        mass = _exact_rational(ps.m) * _exact_rational(ps.weight[event.particle])
        for d = 1:3
            side = event.sides[d]
            iszero(side) && continue
            contacts += 1
            incoming = _exact_rational(event.incoming_normal[d])
            outgoing = -incoming
            impulse[side < 0 ? 1 : 2, d] += mass * (incoming - outgoing)
            work += mass * (outgoing - incoming) * (outgoing + incoming) / 2
        end
    end
    return (
        wall_contact_count = contacts,
        wall_impulse = ntuple(d -> (impulse[1, d], impulse[2, d]), 3),
        wall_work = work,
        wall_events = deepcopy(model._wall_events),
    )
end

function _aep_specular_drift!(
    model::AdaptiveYeeEMPIC{T},
    output,
    population,
    p,
    point,
    velocity,
    h,
    impulse,
    charge,
    lengths,
    periodic,
    remaining,
) where {T}
    displacement = map(v -> _exact_rational(v) * h, velocity)
    schedule, used = _aep_wall_schedule(point, displacement, lengths, periodic, remaining)
    function position(parameter)
        return ntuple(3) do d
            unfolded = point[d] + parameter * displacement[d]
            return periodic[d] ? unfolded : _aep_fold(unfolded, lengths[d])
        end
    end
    exact = position(one(_CompositeQ))
    finish = ntuple(3) do d
        if periodic[d]
            endpoint = _periodic_represented_lift(exact[d], model.coupling.topology.L[d])
            output.x[d][p] = endpoint.wrapped
            return endpoint.lifted
        end
        stored = _aep_wall_endpoint(T, exact[d], lengths[d])
        output.x[d][p] = stored
        return _exact_rational(stored)
    end

    start = point
    reflected = velocity
    for (parameter, sides) in schedule
        contact = isone(parameter) ? finish : position(parameter)
        if !iszero(charge)
            _ayc_lifted_segment_current!(
                impulse, model.coupling, start, contact, charge, lengths, periodic,
            )
        end
        incoming = ntuple(d -> iszero(sides[d]) ? zero(T) : reflected[d], 3)
        push!(
            model._candidate_wall_events,
            _AdaptiveYeeWallEvent(population, p, parameter, sides, incoming),
        )
        reflected = ntuple(d -> iszero(sides[d]) ? reflected[d] : -reflected[d], 3)
        start = contact
    end
    if !iszero(charge)
        _ayc_lifted_segment_current!(
            impulse, model.coupling, start, finish, charge, lengths, periodic,
        )
    end
    return reflected, used
end

function _aep_drift!(output, p, before, velocity, tau, h, lengths, periodic)
    exact = map(_exact_rational, before)
    return ntuple(3) do d
        ideal = _particle_coordinate(exact[d], _exact_rational(velocity[d]), h)
        if periodic[d]
            endpoint = _periodic_represented_lift(ideal, lengths[d])
            output.x[d][p] = endpoint.wrapped
            return endpoint.lifted
        end
        0 < ideal < _exact_rational(lengths[d]) ||
            throw(ArgumentError("adaptive EMPIC ideal drift touches or crosses a PEC wall"))
        position = _particle_coordinate(before[d], velocity[d], tau)
        0 < position < lengths[d] ||
            throw(ArgumentError("adaptive EMPIC represented drift touches or crosses a PEC wall"))
        output.x[d][p] = position
        return _exact_rational(position)
    end
end

function _aep_begin_particles!(model, e, b, tau, h, factors)
    coupling = model.coupling
    lengths, periodic = coupling.topology.L, coupling.topology.periodic_axes
    exact_lengths = map(_exact_rational, lengths)
    wall_trace = _aep_specular(model)
    remaining = model.max_wall_contacts
    empty!(model._candidate_wall_events)
    before_charge = copy(model._background)
    after_charge = copy(before_charge)
    impulse = fill(zero(_CompositeQ), length(coupling.topology.edges))
    half = h / 2
    for (s, (old, next, factor)) in enumerate(zip(model._particles, model._candidate, factors))
        for p in eachindex(old.weight)
            x = ntuple(d -> old.x[d][p], 3)
            point = map(_exact_rational, x)
            velocity = ntuple(d -> old.v[d][p], 3)
            kicked = _aep_kick(coupling, e, b, point, velocity, factor, half, wall_trace)
            charge = _yee_macrocharge(old, p, Val(true))
            if wall_trace
                kicked, used = _aep_specular_drift!(
                    model, next, s, p, point, kicked, h, impulse, charge,
                    exact_lengths, periodic, remaining,
                )
                remaining -= used
            else
                finish = _aep_drift!(next, p, x, kicked, tau, h, lengths, periodic)
                if !iszero(charge)
                    _ayc_lifted_segment_current!(
                        impulse, coupling, point, finish, charge, exact_lengths, periodic,
                    )
                end
            end
            for d = 1:3
                next.v[d][p] = kicked[d]
            end
            if !iszero(charge)
                endpoint = ntuple(d -> _exact_rational(next.x[d][p]), 3)
                _ayc_nodal_charge!(before_charge, coupling, point, charge; wall_trace)
                _ayc_nodal_charge!(after_charge, coupling, endpoint, charge; wall_trace)
            end
        end
    end
    return AdaptiveYeeCurrent(coupling.topology, before_charge, after_charge, impulse)
end

function _aep_finish_particles!(model, e, b, half, factors)
    Q = _exact_rational
    change = zero(_CompositeQ)
    wall_trace = _aep_specular(model)
    for (old, next, factor) in zip(model._particles, model._candidate, factors)
        half_mass = Q(old.m) / 2
        for p in eachindex(old.weight)
            point = ntuple(d -> Q(next.x[d][p]), 3)
            velocity = ntuple(d -> next.v[d][p], 3)
            kicked = _aep_kick(model.coupling, e, b, point, velocity, factor, half, wall_trace)
            delta_speed_squared = zero(_CompositeQ)
            for d = 1:3
                before, after = old.v[d][p], kicked[d]
                next.v[d][p] = after
                if !iszero(old.weight[p]) && before != after
                    u, v = Q(before), Q(after)
                    delta_speed_squared += (v - u) * (v + u)
                end
            end
            iszero(delta_speed_squared) ||
                (change += half_mass * Q(old.weight[p]) * delta_speed_squared)
        end
    end
    return change
end

"""
    step!(model::AdaptiveYeeEMPIC, dt)

Advance the owned particles and Maxwell cochains together. The represented
drift supplies the exact Whitney current for the same field step.
"""
function step!(model::AdaptiveYeeEMPIC, dt::Real)
    sourced = model._sourced
    field = sourced._field
    _amv_acquire(field)
    try
        _ams_storage(sourced)
        tau = _amv_duration(field, dt)
        _aep_clock(model)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        charge = _ams_charge(field.topology, sourced._charge)
        if iszero(tau)
            isequal(_aep_charge(model, model._particles), charge) ||
                throw(ArgumentError("adaptive EMPIC particle and field charge differ"))
            return model
        end

        clock = _amv_positive_clock(field, tau)
        h = _exact_rational(tau)
        factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in model._particles]
        current = _aep_begin_particles!(model, e, b, tau, h, factors)
        after, impulse = _ams_transition(sourced, charge, current)
        candidate = _amv_step_candidate(field, tau, e, b, impulse; clock)
        _ams_verify_gauss(field, e, candidate.electric_exact, charge, after)
        delta = _aep_finish_particles!(
            model, candidate.electric_stored, candidate.magnetic_stored, h / 2, factors,
        )
        _aep_validate_wall_events(
            model, model._candidate_wall_events, model._candidate, candidate.step, tau,
        )

        _amv_publish!(
            field,
            candidate.electric,
            candidate.magnetic,
            candidate.time,
            candidate.step,
            tau,
            candidate.roundoff_work,
        )
        _ams_publish_charge!(sourced, after, candidate.current_work)
        model._particles, model._candidate = model._candidate, model._particles
        model._wall_events, model._candidate_wall_events =
            model._candidate_wall_events, model._wall_events
        model.last_kinetic_change = delta
        return model
    finally
        _amv_release(field)
    end
end

"""Return detached snapshots of the owned particle populations."""
function adaptive_yee_particles(model::AdaptiveYeeEMPIC{T}) where {T}
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _aep_copy(model._particles, T)
    finally
        _amv_release(field)
    end
end

"""Return the represented field, charge and signed particle/field work ledger."""
function adaptive_maxwell_diagnostics(model::AdaptiveYeeEMPIC)
    field = model._sourced._field
    _amv_acquire(field)
    try
        _aep_clock(model)
        _aep_validate_wall_events(model, model._wall_events, model._particles, field.step, field.last_dt)
        diagnostics = _ams_diagnostics_locked(model._sourced)
        kinetic = _kinetic_energy_rational(model._particles)
        particle_work_defect = model.last_kinetic_change - diagnostics.last_current_work
        account = merge(
            diagnostics,
            (
                kinetic_energy = kinetic,
                last_kinetic_change = model.last_kinetic_change,
                particle_work_defect = particle_work_defect,
                last_modified_total_energy_defect = particle_work_defect + diagnostics.last_roundoff_work,
            ),
        )
        return _aep_specular(model) ? merge(account, _aep_wall_receipts(model)) : account
    finally
        _amv_release(field)
    end
end
