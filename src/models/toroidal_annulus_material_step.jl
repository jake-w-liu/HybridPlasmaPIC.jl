const _TAHMaterialWallTotals = NamedTuple{
    (:count, :impulse, :rounding),
    Tuple{NTuple{2,Int},NTuple{2,_TAHDriftPoint},NTuple{2,_CompositeQ}},
}

struct _TAHMaterialWallEvent{T}
    population::Int
    marker::Int
    contact::_TAHSpecularDriftEvent{T}
end

struct _TAHMaterialHistory{T}
    phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}}
    wall::_TAHMaterialWallTotals

    function _TAHMaterialHistory(
        phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}},
        wall::_TAHMaterialWallTotals,
    ) where {T}
        return new{T}(phases, wall)
    end
end

mutable struct _TAHMaterialPolicy{T}
    const max_wall_contacts::Int
    history::Union{Nothing,_TAHMaterialHistory{T}}
end

struct _TAHMaterialStepReport{T}
    time::T
    step::Int
    dt::T
    before::NTuple{3,_CompositeQ}
    after::NTuple{3,_CompositeQ}
    stages::NTuple{2,NTuple{4,ToroidalAnnulusStageReport{T}}}
    endpoint::ToroidalAnnulusStageReport{T}
    events::Vector{_TAHMaterialWallEvent{T}}
    wall::_TAHMaterialWallTotals
    outward_work::_CompositeQ
    controller_work::_CompositeQ
    stage_defect::_CompositeQ
    rk_defect::_CompositeQ
end

const _TAHMaterialRecord = Union{
    ToroidalAnnulusMaterialPhase,
    _TAHSpecularDriftEvent,
    _TAHMaterialWallEvent,
    _TAHMaterialHistory,
    _TAHMaterialStepReport,
}
Base.isequal(a::_TAHMaterialRecord, b::_TAHMaterialRecord) =
    typeof(a) === typeof(b) &&
    all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
Base.hash(report::_TAHMaterialRecord, seed::UInt) =
    hash((typeof(report), ntuple(i -> getfield(report, i), fieldcount(typeof(report)))), seed)

function _tah_material_zero_wall()
    z = zero(_CompositeQ)
    return (count = (0, 0), impulse = ((z, z, z), (z, z, z)), rounding = (z, z))
end

_tah_material_rounding(history) =
    history === nothing ? zero(_CompositeQ) : sum(history.wall.rounding)

function _tah_material_add_wall(a, b)
    return (
        count = map(Base.checked_add, a.count, b.count),
        impulse = map((x, y) -> map(+, x, y), a.impulse, b.impulse),
        rounding = map(+, a.rounding, b.rounding),
    )
end

function _tah_material_policy(::Type{T}, boundary, max_wall_contacts) where {T}
    boundary === :reject && return nothing
    boundary === :specular ||
        throw(ArgumentError("annular particle_boundary must be :reject or :specular"))
    0 <= max_wall_contacts <= typemax(Int) ||
        throw(ArgumentError("annular wall contact limit must be a nonnegative Int"))
    return _TAHMaterialPolicy{T}(Int(max_wall_contacts), nothing)
end

function _tah_material_start!(st, stage)
    st.material === nothing && return nothing
    T = eltype(st.beta[1])
    phases = [ToroidalAnnulusMaterialPhase{T}[] for _ in stage.species]
    for (k, p) in enumerate(stage.species), i in eachindex(p.weight)
        point = _tah_material_embed(st.mesh, ntuple(d -> p.x[d][i], 3))
        phase = _tah_material_phase(st.mesh, point)
        for d = 1:3
            p.x[d][i] = phase.logical[d]
        end
        push!(phases[k], phase)
    end
    return _TAHMaterialHistory(phases, _tah_material_zero_wall())
end

function _tah_material_positions(st, history, species)
    if st.material === nothing
        history === nothing ||
            throw(ArgumentError("smooth annular phase carries material positions"))
        return nothing
    end
    T = eltype(st.beta[1])
    history isa _TAHMaterialHistory{T} && length(history.phases) == length(species) ||
        throw(ArgumentError("annular material phase lacks its ordered Cartesian positions"))
    for (k, population) in enumerate(species)
        isassigned(history.phases, k) ||
            throw(ArgumentError("annular material population is unset"))
        row = history.phases[k]
        length(row) == length(population.weight) ||
            throw(DimensionMismatch("annular material marker count differs"))
        for i in eachindex(row)
            isassigned(row, i) || throw(ArgumentError("annular material marker is unset"))
            phase = row[i]
            _tah_material_validate(st.mesh, phase)
            isequal(phase.logical, ntuple(d -> population.x[d][i], 3)) ||
                throw(ArgumentError("annular material Cartesian phase and marker view differ"))
        end
    end
    return nothing
end

function _tah_material_wall_ledger(st, events, h)
    Q = _exact_rational
    duration = Q(h)
    previous = (0, 0, -one(_CompositeQ))
    totals = _tah_material_zero_wall()
    budget = _tah_drift_anchor_budget(st.mesh)
    length(events) <= st.material.max_wall_contacts ||
        throw(ArgumentError("annular material event count exceeds its contact budget"))
    all(i -> isassigned(events, i), eachindex(events)) ||
        throw(ArgumentError("annular material contact trace contains an unset event"))
    for entry in events
        k, i, event = entry.population, entry.marker, entry.contact
        1 <= k <= length(st._counts) && 1 <= i <= st._counts[k] ||
            throw(ArgumentError("annular material event marker slot differs"))
        face = event.face
        key = (k, i, event.time)
        lo, hi = event.exact_contact_time
        face in (1, 2) &&
            event.wall === (face == 1 ? :inner : :outer) &&
            0 <= lo == event.time <= hi <= duration &&
            isless(previous, key) &&
            all(
                isfinite,
                (
                    event.position...,
                    event.anchor_displacement...,
                    event.incoming_velocity...,
                    event.outgoing_velocity...,
                ),
            ) &&
            all(
                d ->
                    -budget[d] <=
                    event.anchor_error[d][1] <=
                    event.anchor_displacement[d] <=
                    event.anchor_error[d][2] <=
                    budget[d],
                1:3,
            ) || throw(ArgumentError("annular material event phase or anchor receipt is invalid"))
        vin, vout = map(Q, event.incoming_velocity), map(Q, event.outgoing_velocity)
        wall = map(-, vin, vout)
        rounding = (sum(abs2, vout) - sum(abs2, vin)) / 2
        isequal(wall, event.specific_wall_impulse) &&
            rounding == event.specific_velocity_rounding_work ||
            throw(ArgumentError("annular material event impulse or kinetic receipt differs"))
        mw = Q(st._qm[k][2]) * Q(st._weights[k][i])
        prior = totals
        totals = (
            count = ntuple(s -> prior.count[s] + (s == face), 2),
            impulse = ntuple(
                s ->
                    s == face ? map((a, b) -> a + mw * b, prior.impulse[s], wall) :
                    prior.impulse[s],
                2,
            ),
            rounding = ntuple(
                s -> prior.rounding[s] + (s == face ? mw * rounding : zero(_CompositeQ)),
                2,
            ),
        )
        previous = key
    end
    return totals
end

function _tah_material_replay(st, history, events, h)
    Q = _exact_rational
    first_event = 1
    while first_event <= length(events)
        entry = events[first_event]
        k, i = entry.population, entry.marker
        last_event = first_event
        while last_event < length(events)
            next = events[last_event+1]
            (next.population, next.marker) == (k, i) || break
            last_event += 1
        end
        contact = entry.contact
        v = map(Q, contact.incoming_velocity)
        ray = map(-, contact.position, contact.anchor_displacement)
        start = _tah_drift_point(ray, v, -contact.time)
        replayed = _tah_run_specular_drift(st.mesh, start, v, Q(h), last_event - first_event + 1)
        length(replayed.events) == last_event - first_event + 1 &&
            isequal(replayed.position, history.phases[k][i].position) ||
            throw(ArgumentError("annular material trace does not reproduce its Cartesian endpoint"))
        for (record, j) in zip(replayed.events, first_event:last_event)
            observed = events[j].contact
            isequal(record, observed) || throw(
                ArgumentError("annular material trace differs from its physical contact replay"),
            )
        end
        first_event = last_event + 1
    end
    return nothing
end

function _tah_material_drift!(st, stage, h)
    Q = _exact_rational
    T = eltype(st.beta[1])
    old = st.material.history
    phases = [ToroidalAnnulusMaterialPhase{T}[] for _ in stage.species]
    events = _TAHMaterialWallEvent{T}[]
    before = _kinetic_energy_rational(stage.species)
    for (k, p) in enumerate(stage.species), i in eachindex(p.weight)
        v = ntuple(d -> Q(p.v[d][i]), 3)
        left = st.material.max_wall_contacts - length(events)
        drift = _tah_run_specular_drift(st.mesh, old.phases[k][i].position, v, Q(h), left)
        phase = _tah_material_phase(st.mesh, drift.position)
        for d = 1:3
            p.x[d][i] = phase.logical[d]
            p.v[d][i] = drift.velocity[d]
        end
        push!(phases[k], phase)
        for contact in drift.events
            push!(events, _TAHMaterialWallEvent(k, i, contact))
        end
    end
    wall = _tah_material_wall_ledger(st, events, h)
    _kinetic_energy_rational(stage.species) - before == sum(wall.rounding) ||
        throw(ArgumentError("annular material drift kinetic change differs from the wall receipts"))
    return _TAHMaterialHistory(phases, _tah_material_add_wall(old.wall, wall)), events, wall
end

function _tah_material_half_time(h::T) where {T}
    Q = _exact_rational
    half = _from_exact(T, Q(h) / 2)
    half > 0 && 2 * Q(half) == Q(h) || throw(
        ArgumentError(
            "annular material source halves require exactly representable positive duration",
        ),
    )
    return half
end

function _tah_material_report(time, count, h, before, after, stages, endpoint, events, wall)
    half = _tah_material_half_time(h)
    integrate(value) = _tah_integral(stages[1], half, value) + _tah_integral(stages[2], half, value)
    outward = integrate(r -> sum(r.poynting) + sum(r.enthalpy))
    controller = integrate(r -> sum(r.electric_controller) + sum(r.thermal_controller))
    defect = integrate(r -> r.balance_defect)
    powers = integrate(r -> r.kinetic_power + r.magnetic_power + r.thermal_power)
    rk = sum(after) - sum(before) - sum(wall.rounding) - powers
    return _TAHMaterialStepReport(
        time,
        count,
        h,
        before,
        after,
        stages,
        endpoint,
        events,
        wall,
        outward,
        controller,
        defect,
        rk,
    )
end

function _tah_step_valid(report::_TAHMaterialStepReport{T}, time, count, h) where {T}
    isequal(report.time, time) &&
        report.step == count &&
        isequal(report.dt, h) &&
        all(x -> _sce_q_finite(x) && x >= 0, (report.before..., report.after...)) ||
        throw(ArgumentError("annular material step phase or primary reservoirs differ"))
    half = _tah_material_half_time(h)
    for stages in report.stages, stage in stages
        _tah_report_valid(stage)
        isequal(stage.dt, half) ||
            throw(ArgumentError("annular material source stage duration differs"))
    end
    _tah_report_valid(report.endpoint)
    isequal(report.endpoint.dt, h) ||
        throw(ArgumentError("annular material endpoint duration differs"))
    expected = _tah_material_report(
        time,
        count,
        h,
        report.before,
        report.after,
        report.stages,
        report.endpoint,
        report.events,
        report.wall,
    )
    all(
        name -> getfield(report, name) == getfield(expected, name),
        (:outward_work, :controller_work, :stage_defect, :rk_defect),
    ) &&
        sum(report.after) - sum(report.before) + report.outward_work - report.controller_work -
        sum(report.wall.rounding) == report.stage_defect + report.rk_defect ||
        throw(ArgumentError("annular material complete-step work receipt differs"))
    return nothing
end

function _tah_material_history_valid(st, history, report, count, h)
    st.material === nothing && return nothing
    history isa _TAHMaterialHistory{eltype(st.beta[1])} ||
        throw(ArgumentError("annular material history type differs"))
    if count == 0
        isequal(history.wall, _tah_material_zero_wall()) ||
            throw(ArgumentError("unadvanced annular material phase carries wall work"))
        return nothing
    end
    report isa _TAHMaterialStepReport ||
        throw(ArgumentError("annular material history requires its material step report"))
    wall = _tah_material_wall_ledger(st, report.events, h)
    isequal(wall, report.wall) &&
        all(s -> history.wall.count[s] >= wall.count[s], 1:2) &&
        sum(BigInt, history.wall.count) <= BigInt(count) * st.material.max_wall_contacts &&
        all(
            s ->
                history.wall.count[s] != 0 ||
                    (all(iszero, history.wall.impulse[s]) && iszero(history.wall.rounding[s])),
            1:2,
        ) &&
        all(
            _sce_q_finite,
            (Iterators.flatten(history.wall.impulse)..., history.wall.rounding...),
        ) &&
        (count != 1 || isequal(history.wall, wall)) ||
        throw(ArgumentError("annular material completed wall history differs"))
    return nothing
end

function _tah_material_advance!(st, species, h, time, count)
    w = st.work
    half = _tah_material_half_time(h)
    before = _tah_reservoirs(st, species, st.beta, st.fields.pe)
    _tah_copy!(w.old, species, st.beta, st.fields.pe)
    first = _tah_rk4_stages!(st, half)
    history, events, wall = _tah_material_drift!(st, w.endpoint, h)
    _tah_copy!(w.old, w.endpoint.species, w.endpoint.beta, w.endpoint.pe)
    second = _tah_rk4_stages!(st, half)
    endpoint = _tah_rhs!(w.endpoint_rate, st, w.endpoint, h)
    _tah_material_positions(st, history, w.endpoint.species)
    after = _tah_reservoirs(st, w.endpoint.species, w.endpoint.beta, w.endpoint.pe)
    report =
        _tah_material_report(time, count, h, before, after, (first, second), endpoint, events, wall)
    outward = st.outward_work + report.outward_work
    controller = st.controller_work + report.controller_work
    defect = st.stage_defect + report.stage_defect
    rk = st.rk_defect + report.rk_defect
    rf_elapsed = st.rf_heating === nothing ? st.rf_elapsed : st.rf_elapsed + _exact_rational(h)
    _tah_phase(
        st,
        after,
        true,
        time,
        count,
        h,
        st.initial_energy,
        outward,
        controller,
        defect,
        rk,
        report,
        endpoint,
        rf_elapsed;
        material_history = history,
    )
    _tah_storage(st, species)
    return _tah_publish!(
        st,
        w.endpoint,
        w.fields,
        time,
        count,
        h,
        st.initial_energy,
        outward,
        controller,
        defect,
        rk,
        report,
        endpoint,
        rf_elapsed;
        material_history = history,
    )
end
