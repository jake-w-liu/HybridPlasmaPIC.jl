const _TAHMaterialWallTotals = NamedTuple{
    (:count, :impulse, :rounding),
    Tuple{NTuple{2,Int},NTuple{2,_TAHDriftPoint},NTuple{2,_CompositeQ}},
}
const _TAHThermalWallTotals = NamedTuple{
    (:count, :impulse, :rounding, :heat),
    Tuple{NTuple{2,Int},NTuple{2,_TAHDriftPoint},NTuple{2,_CompositeQ},NTuple{2,_CompositeQ}},
}
const _TAHRotatingWallTotals = NamedTuple{
    (:count, :impulse, :rounding, :heat, :mechanical),
    Tuple{
        NTuple{2,Int},
        NTuple{2,_TAHDriftPoint},
        NTuple{2,_CompositeQ},
        NTuple{2,_CompositeQ},
        NTuple{2,_CompositeQ},
    },
}
const _TAHWallAxialImpulse = NTuple{2,_CompositeQ}

struct _TAHMaterialWallEvent{T}
    population::Int
    marker::Int
    contact::_TAHSpecularDriftEvent{T}
end

struct _TAHMaterialHistory{T}
    phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}}
    wall::_TAHMaterialWallTotals

    function _TAHMaterialHistory{T}(
        phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}},
        wall::_TAHMaterialWallTotals,
    ) where {T}
        return new{T}(phases, wall)
    end
end

struct _TAHThermalMaterialWallEvent{T}
    population::Int
    marker::Int
    contact::_TAHSpecularDriftEvent{T}
    specific_ion_heat::_CompositeQ
end

struct _TAHThermalMaterialHistory{T}
    phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}}
    wall::_TAHThermalWallTotals

    function _TAHThermalMaterialHistory{T}(
        phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}},
        wall::_TAHThermalWallTotals,
    ) where {T}
        return new{T}(phases, wall)
    end
end

struct _TAHRotatingMaterialHistory{T}
    phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}}
    wall::_TAHRotatingWallTotals

    function _TAHRotatingMaterialHistory{T}(
        phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}},
        wall::_TAHRotatingWallTotals,
    ) where {T}
        return new{T}(phases, wall)
    end
end

struct _TAHRotatingMixedMaterialHistory{T}
    phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}}
    wall::_TAHRotatingWallTotals
    opening_wall::_TAHRotatingWallTotals
    axial_impulse::_TAHWallAxialImpulse
    opening_axial_impulse::_TAHWallAxialImpulse

    function _TAHRotatingMixedMaterialHistory{T}(
        phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}},
        wall::_TAHRotatingWallTotals,
        opening_wall::_TAHRotatingWallTotals,
        axial_impulse::_TAHWallAxialImpulse,
        opening_axial_impulse::_TAHWallAxialImpulse,
    ) where {T}
        return new{T}(phases, wall, opening_wall, axial_impulse, opening_axial_impulse)
    end
end

function _TAHRotatingMixedMaterialHistory{T}(
    phases::Vector{Vector{ToroidalAnnulusMaterialPhase{T}}},
    wall::_TAHRotatingWallTotals,
) where {T}
    z = (zero(_CompositeQ), zero(_CompositeQ))
    return _TAHRotatingMixedMaterialHistory{T}(phases, wall, wall, z, z)
end

const _TAHWallRestitutionFace{T} = @NamedTuple{law::Symbol, coefficient::T}
const _TAHWallThermalFace{T} = @NamedTuple{law::Symbol, temperature::T, seed::UInt64}
const _TAHWallRotatingThermalFace{T} =
    @NamedTuple{law::Symbol, temperature::T, seed::UInt64, angular_velocity::T}
const _TAHThermalMixedWallFace{T} = Union{_TAHWallThermalFace{T},_TAHWallRotatingThermalFace{T}}
const _TAHMixedWallFace{T} = Union{Symbol,_TAHWallRestitutionFace{T},_TAHThermalMixedWallFace{T}}
const _TAHMixedWalls{T} = NTuple{2,_TAHMixedWallFace{T}}

struct _TAHMixedFlight{T}
    walls::_TAHMixedWalls{T}
    mass::_CompositeQ
    step::Int
    population::Int
    marker::Int
    id::UInt64
end

mutable struct _TAHMaterialPolicy{T}
    const max_wall_contacts::Int
    const thermal::Union{Nothing,_TAHAnnulusThermal{T}}
    const restitution::Union{Nothing,_TAHAnnulusRestitution{T}}
    const mixed::Union{Nothing,_TAHMixedWalls{T}}
    history::Union{
        Nothing,
        _TAHMaterialHistory{T},
        _TAHThermalMaterialHistory{T},
        _TAHRotatingMaterialHistory{T},
        _TAHRotatingMixedMaterialHistory{T},
    }
end

struct _TAHThermalMaterialStepReport{T}
    time::T
    step::Int
    dt::T
    before::NTuple{3,_CompositeQ}
    after::NTuple{3,_CompositeQ}
    stages::NTuple{2,NTuple{4,ToroidalAnnulusStageReport{T}}}
    endpoint::ToroidalAnnulusStageReport{T}
    events::Vector{_TAHThermalMaterialWallEvent{T}}
    wall::_TAHThermalWallTotals
    controller_work::_CompositeQ
    stage_defect::_CompositeQ
    rk_defect::_CompositeQ

    function _TAHThermalMaterialStepReport(
        time::T,
        step::Int,
        dt::T,
        before::NTuple{3,_CompositeQ},
        after::NTuple{3,_CompositeQ},
        stages::NTuple{2,NTuple{4,ToroidalAnnulusStageReport{T}}},
        endpoint::ToroidalAnnulusStageReport{T},
        events::Vector{_TAHThermalMaterialWallEvent{T}},
        wall::_TAHThermalWallTotals,
        controller_work::_CompositeQ,
        stage_defect::_CompositeQ,
        rk_defect::_CompositeQ,
    ) where {T}
        return new{T}(
            time,
            step,
            dt,
            before,
            after,
            stages,
            endpoint,
            events,
            wall,
            controller_work,
            stage_defect,
            rk_defect,
        )
    end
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
    controller_work::_CompositeQ
    stage_defect::_CompositeQ
    rk_defect::_CompositeQ

    function _TAHMaterialStepReport(
        time::T,
        step::Int,
        dt::T,
        before::NTuple{3,_CompositeQ},
        after::NTuple{3,_CompositeQ},
        stages::NTuple{2,NTuple{4,ToroidalAnnulusStageReport{T}}},
        endpoint::ToroidalAnnulusStageReport{T},
        events::Vector{_TAHMaterialWallEvent{T}},
        wall::_TAHMaterialWallTotals,
        controller_work::_CompositeQ,
        stage_defect::_CompositeQ,
        rk_defect::_CompositeQ,
    ) where {T}
        return new{T}(
            time,
            step,
            dt,
            before,
            after,
            stages,
            endpoint,
            events,
            wall,
            controller_work,
            stage_defect,
            rk_defect,
        )
    end
end

struct _TAHRotatingMaterialStepReport{T}
    time::T
    step::Int
    dt::T
    before::NTuple{3,_CompositeQ}
    after::NTuple{3,_CompositeQ}
    stages::NTuple{2,NTuple{4,ToroidalAnnulusStageReport{T}}}
    endpoint::ToroidalAnnulusStageReport{T}
    events::Vector{_TAHThermalMaterialWallEvent{T}}
    wall::_TAHRotatingWallTotals
    controller_work::_CompositeQ
    stage_defect::_CompositeQ
    rk_defect::_CompositeQ
end

const _TAHMaterialReport{T} = Union{
    _TAHMaterialStepReport{T},
    _TAHThermalMaterialStepReport{T},
    _TAHRotatingMaterialStepReport{T},
}

const _TAHMaterialRecord = Union{
    ToroidalAnnulusMaterialPhase,
    _TAHSpecularDriftEvent,
    _TAHMaterialWallEvent,
    _TAHMaterialHistory,
    _TAHMaterialReport,
    _TAHThermalMaterialWallEvent,
    _TAHThermalMaterialHistory,
    _TAHRotatingMaterialHistory,
    _TAHRotatingMixedMaterialHistory,
}
Base.isequal(a::_TAHMaterialRecord, b::_TAHMaterialRecord) =
    typeof(a) === typeof(b) &&
    all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
Base.hash(report::_TAHMaterialRecord, seed::UInt) =
    hash((typeof(report), ntuple(i -> getfield(report, i), fieldcount(typeof(report)))), seed)

_tah_thermal_enabled(st) = st.material !== nothing && st.material.thermal !== nothing
_tah_restitution(st) = st.material === nothing ? nothing : st.material.restitution
_tah_restitution_enabled(st) = _tah_restitution(st) !== nothing
_tah_mixed_walls(st) = st.material === nothing ? nothing : st.material.mixed
_tah_mixed_rotating(::Nothing) = false
_tah_mixed_rotating(walls) = any(face -> face isa _TAHWallRotatingThermalFace, walls)
_tah_mixed_angular_velocity(::Type{T}, face) where {T} =
    face isa _TAHWallRotatingThermalFace{T} ? face.angular_velocity : zero(T)

function _tah_material_has_heat(st)
    mixed = _tah_mixed_walls(st)
    mixed === nothing || return mixed !== (:specular, :specular)
    return _tah_thermal_enabled(st) || _tah_restitution_enabled(st)
end

function _tah_thermal_rotation(st)
    mixed = _tah_mixed_walls(st)
    if mixed !== nothing && _tah_mixed_rotating(mixed)
        T = eltype(st.beta[1])
        return map(face -> _tah_mixed_angular_velocity(T, face), mixed)
    end
    thermal = st.material === nothing ? nothing : st.material.thermal
    return thermal === nothing ? nothing : thermal.angular_velocity
end

function _tah_rotating_thermal(st)
    rotation = _tah_thermal_rotation(st)
    return rotation !== nothing && any(!_particle_stored_zero, rotation)
end

function _tah_stationary_thermal_face(st, side)
    if _tah_thermal_enabled(st)
        return _particle_stored_zero(st.material.thermal.angular_velocity[side])
    end
    # A mixed thermal face with zero angular velocity stores the stationary law.
    mixed = _tah_mixed_walls(st)
    return mixed !== nothing && mixed[side] isa _TAHWallThermalFace
end

function _tah_material_history_type(st, ::Type{T}) where {T}
    _tah_mixed_rotating(_tah_mixed_walls(st)) && return _TAHRotatingMixedMaterialHistory{T}
    _tah_rotating_thermal(st) && return _TAHRotatingMaterialHistory{T}
    return _tah_material_has_heat(st) ? _TAHThermalMaterialHistory{T} : _TAHMaterialHistory{T}
end

function _tah_material_report_type(st, ::Type{T}) where {T}
    st.material === nothing && return ToroidalAnnulusStepReport{T}
    _tah_rotating_thermal(st) && return _TAHRotatingMaterialStepReport{T}
    return _tah_material_has_heat(st) ? _TAHThermalMaterialStepReport{T} : _TAHMaterialStepReport{T}
end

function _tah_material_zero_wall(st)
    z = zero(_CompositeQ)
    wall = (count = (0, 0), impulse = ((z, z, z), (z, z, z)), rounding = (z, z))
    _tah_material_has_heat(st) || return wall
    with_heat = merge(wall, (; heat = (z, z)))
    return _tah_rotating_thermal(st) ? merge(with_heat, (; mechanical = (z, z))) : with_heat
end

_tah_material_heat(::_TAHMaterialWallTotals) = (zero(_CompositeQ), zero(_CompositeQ))
_tah_material_heat(wall::Union{_TAHThermalWallTotals,_TAHRotatingWallTotals}) = wall.heat
_tah_material_mechanical(::Union{_TAHMaterialWallTotals,_TAHThermalWallTotals}) =
    (zero(_CompositeQ), zero(_CompositeQ))
_tah_material_mechanical(wall::_TAHRotatingWallTotals) = wall.mechanical
_tah_face_energies(wall::_TAHMaterialWallTotals) = wall.rounding
_tah_face_energies(wall::_TAHThermalWallTotals) = map(+, wall.rounding, wall.heat)
# The anchor enters all three terms. Reducing rounding + heat by itself requires
# a gcd before mechanical work cancels the remaining anchor factors. Combine the
# numerators first. Their sum represents a kinetic change formed from binary
# masses, weights and velocities, so its reduced denominator is a power of two.
function _tah_rotating_face_energy(rounding, heat, mechanical)
    if iszero(mechanical) || !all(_sce_q_finite, (rounding, heat, mechanical))
        return rounding + heat + mechanical
    end
    dr, dh, dw = denominator(rounding), denominator(heat), denominator(mechanical)
    common = lcm(dr, dh)
    bits = trailing_zeros(common)
    shift = max(0, trailing_zeros(dw) - bits)
    den = common << shift
    # The odd part of dw must divide common. Verify both cancellations, retaining
    # the full rational result even for a damaged live or checkpoint receipt.
    factor, rest = divrem(den, dw)
    iszero(rest) || return rounding + heat + mechanical
    num = numerator(rounding) * div(den, dr) + numerator(heat) * div(den, dh)
    num += numerator(mechanical) * factor
    total, remainder = divrem(num, common >> bits)
    return iszero(remainder) ? total // (one(BigInt) << (bits + shift)) : num // den
end

_tah_face_energies(wall::_TAHRotatingWallTotals) =
    map(_tah_rotating_face_energy, wall.rounding, wall.heat, wall.mechanical)
_tah_wall_energy(wall) = sum(_tah_face_energies(wall))

function _tah_material_energy(history)
    history === nothing && return zero(_CompositeQ)
    # Every contact contributes its entire stored kinetic change to one
    # face. Odd factors must cancel there, even for rotating walls.
    changes = _tah_face_energies(history.wall)
    all(x -> ispow2(denominator(x)), changes) ||
        throw(ArgumentError("annular synchronous energy ledger is inconsistent at a wall"))
    return sum(changes)
end

# Each exact direction on a circle can bring its own odd denominator. Adding each term to
# the entire running sum copies all earlier denominator bits at every contact or marker.
# Level i holds a block of 2^(i-1) terms. Merge equal-sized blocks, so each term participates
# in at most one addition per level and only logarithmically many partial sums stay live.
const _TAHPartialSums = Vector{Union{Nothing,_CompositeQ}}
function _tah_add_term!(levels::_TAHPartialSums, term::_CompositeQ)
    for i in eachindex(levels)
        value = levels[i]
        if value === nothing
            levels[i] = term
            return nothing
        end
        term += value
        levels[i] = nothing
    end
    push!(levels, term)
    return nothing
end

function _tah_sum_terms(levels::_TAHPartialSums)
    result = zero(_CompositeQ)
    for term in levels
        term === nothing || (result += term)
    end
    return result
end

function _tah_material_add_wall(a, b)
    wall = (
        count = map(Base.checked_add, a.count, b.count),
        impulse = map((x, y) -> map(+, x, y), a.impulse, b.impulse),
        rounding = map(+, a.rounding, b.rounding),
    )
    haskey(a, :heat) || return wall
    with_heat = merge(wall, (; heat = map(+, a.heat, b.heat)))
    haskey(a, :mechanical) || return with_heat
    return merge(with_heat, (; mechanical = map(+, a.mechanical, b.mechanical)))
end

function _tah_mixed_wall_face(::Type{T}, face) where {T}
    face === :specular && return face
    face isa NamedTuple ||
        throw(ArgumentError("annular wall face requires :specular or a restitution or thermal law"))
    law = get(face, :law, nothing)
    if law === :restitution && length(face) == 2 && haskey(face, :coefficient)
        return (; law, coefficient = _tah_restitution_coefficient(T, face.coefficient))
    end
    has_rotation = haskey(face, :angular_velocity)
    if law === :thermal &&
       length(face) == 3 + has_rotation &&
       haskey(face, :temperature) &&
       haskey(face, :seed)
        value = face.temperature
        value isa Real || throw(ArgumentError("annular wall temperature must be real"))
        temperature = _require_finite_positive_real("annular wall temperature", value, T)
        thermal = (; law, temperature, seed = _tah_thermal_seed(face.seed))
        has_rotation || return thermal
        omega = face.angular_velocity
        omega isa Real || throw(ArgumentError("annular wall angular velocity must be real"))
        stored = _tah_thermal_angular_velocity(T, omega)
        return _particle_stored_zero(stored) ? thermal :
               merge(thermal, (angular_velocity = stored,))
    end
    throw(ArgumentError("annular wall face requires only the parameters of its selected law"))
end

function _tah_mixed_wall_policy(::Type{T}, walls) where {T}
    walls isa NamedTuple && length(walls) == 2 && haskey(walls, :inner) && haskey(walls, :outer) ||
        throw(ArgumentError("annular wall_laws requires named inner and outer wall faces"))
    return (_tah_mixed_wall_face(T, walls.inner), _tah_mixed_wall_face(T, walls.outer))
end

function _tah_material_policy(
    ::Type{T},
    boundary,
    max_wall_contacts,
    temperature,
    seed,
    angular_velocity,
    coefficient,
    wall_laws,
) where {T}
    boundary in (:reject, :specular, :thermal, :restitution, :mixed) || throw(
        ArgumentError(
            "annular particle_boundary must be :reject, :specular, :thermal, :restitution or :mixed",
        ),
    )
    thermal = if boundary === :thermal
        _tah_thermal_wall(T, temperature, seed, angular_velocity)
    else
        temperature === nothing && seed === nothing && angular_velocity === nothing || throw(
            ArgumentError("annular wall temperature, seed and angular velocity require :thermal"),
        )
        nothing
    end
    mixed = if boundary === :mixed
        _tah_mixed_wall_policy(T, wall_laws)
    else
        wall_laws === nothing ||
            throw(ArgumentError("annular wall_laws requires particle_boundary=:mixed"))
        nothing
    end
    restitution = if boundary === :restitution
        _tah_restitution_wall(T, coefficient)
    else
        coefficient === nothing || throw(
            ArgumentError("annular wall_restitution requires particle_boundary=:restitution"),
        )
        nothing
    end
    boundary === :reject && return nothing
    0 <= max_wall_contacts <= typemax(Int) ||
        throw(ArgumentError("annular wall contact limit must be a nonnegative Int"))
    return _TAHMaterialPolicy{T}(Int(max_wall_contacts), thermal, restitution, mixed, nothing)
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
    history_type = _tah_material_history_type(st, T)
    return history_type(phases, _tah_material_zero_wall(st))
end

function _tah_material_positions(st, history, species; fresh = false)
    if st.material === nothing
        history === nothing ||
            throw(ArgumentError("smooth annular phase carries material positions"))
        return nothing
    end
    T = eltype(st.beta[1])
    history_type = _tah_material_history_type(st, T)
    history isa history_type && length(history.phases) == length(species) ||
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
            # The drift just computed these immutable views from their Cartesian
            # owners. Reconstruct them on every later call and on checkpoint input.
            fresh || _tah_material_validate(st.mesh, phase)
            isequal(phase.logical, ntuple(d -> population.x[d][i], 3)) ||
                throw(ArgumentError("annular material Cartesian phase and marker view differ"))
        end
    end
    return nothing
end

_tah_event_heat(::_TAHMaterialWallEvent) = zero(_CompositeQ)
_tah_event_heat(event::_TAHThermalMaterialWallEvent) = event.specific_ion_heat
_tah_material_event(k, i, event::_TAHSpecularDriftEvent) = _TAHMaterialWallEvent(k, i, event)
_tah_material_event(k, i, event::_TAHThermalDriftEvent) =
    _TAHThermalMaterialWallEvent(k, i, event.contact, event.specific_ion_heat)

_tah_drift_events(::Type{T}, ::_TAHMixedFlight{T}) where {T} = _TAHThermalDriftEvent{T}[]
_tah_drift_event(event, heat, ::_TAHMixedFlight) = _TAHThermalDriftEvent(event, heat)

function _tah_drift_contact(
    mesh::ToroidalAnnulusGrid{T},
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    h::_CompositeQ,
    result,
    budget::_TAHDriftPoint,
    flight::_TAHMixedFlight{T},
    ordinal::Int,
) where {T}
    wall = flight.walls[first(result).face]
    if wall isa _TAHThermalMixedWallFace{T}
        return _tah_thermal_contact(
            mesh,
            p,
            v,
            result,
            budget,
            flight,
            wall.temperature,
            wall.seed,
            _tah_mixed_angular_velocity(T, wall),
            ordinal,
        )
    elseif wall isa _TAHWallRestitutionFace{T}
        return _tah_restitution_contact(mesh, p, v, h, result, budget, wall.coefficient, ordinal)
    end
    return _tah_drift_contact(mesh, p, v, h, result, budget, nothing, ordinal)
end

function _tah_material_flight(
    st,
    p::_ElectrostaticHostParticle{3,T},
    mass::_CompositeQ,
    k,
    i,
    step,
) where {T}
    material = st.material
    material === nothing && return nothing
    restitution = material.restitution
    restitution === nothing || return restitution
    walls = material.mixed
    if walls !== nothing
        walls === (:specular, :specular) && return nothing
        return _TAHMixedFlight{T}(walls, mass, step, k, i, p.id[i])
    end
    thermal = material.thermal
    thermal === nothing && return nothing
    return _TAHThermalFlight(thermal, mass, step, k, i, p.id[i])
end

function _tah_wall_face_coefficient(restitution, wall, face)
    restitution === nothing || return restitution.coefficient[face]
    wall isa _TAHWallRestitutionFace && return wall.coefficient
    return nothing
end

function _tah_material_wall_ledger(st, events, h)
    Q = _exact_rational
    duration = Q(h)
    previous = (0, 0, -one(_CompositeQ))
    rotation = _tah_thermal_rotation(st)
    restitution = _tah_restitution(st)
    mixed = _tah_mixed_walls(st)
    rotating = rotation !== nothing && any(!_particle_stored_zero, rotation)
    by_face() = (_TAHPartialSums(), _TAHPartialSums())
    axial = _tah_mixed_rotating(mixed) ? by_face() : nothing
    heat_terms = _tah_material_has_heat(st) ? by_face() : nothing
    work_terms = rotating ? by_face() : nothing
    rounding_terms = by_face()
    (; count, impulse) = _tah_material_zero_wall(st)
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
        heat = _tah_event_heat(entry)
        isfinite(heat) || throw(ArgumentError("annular material contact heat is nonfinite"))
        material_face = mixed === nothing ? nothing : mixed[face]
        coefficient = _tah_wall_face_coefficient(restitution, material_face, face)
        if material_face === :specular
            iszero(heat) || throw(ArgumentError("annular specular contact must have zero heat"))
        elseif coefficient !== nothing
            elastic = isone(coefficient)
            (elastic ? iszero(heat) : heat < 0) ||
                throw(ArgumentError("annular restitution heat must match a passive wall"))
        end
        omega = rotation === nothing ? zero(eltype(st.beta[1])) : rotation[face]
        moving = !_particle_stored_zero(omega)
        specific_axial_impulse = if moving || axial !== nothing
            x, y, _ = event.position
            x * wall[2] - y * wall[1]
        else
            zero(_CompositeQ)
        end
        # Axial impulse is the reaction on the wall. Mechanical work is supplied to the ion.
        specific_mechanical = moving ? -Q(omega) * specific_axial_impulse : zero(_CompositeQ)
        specific_rounding = (sum(abs2, vout) - sum(abs2, vin)) / 2 - heat - specific_mechanical
        isequal(wall, event.specific_wall_impulse) &&
            specific_rounding == event.specific_velocity_rounding_work ||
            throw(ArgumentError("annular material event impulse or kinetic receipt differs"))
        mass = Q(st._qm[k][2])
        if _tah_stationary_thermal_face(st, face)
            # The sampled specific energy is a binary draw times temperature / mass.
            # Multiplying by mass cancels that division. Check before a zero marker
            # weight or another event can hide a nonbinary contribution.
            ispow2(denominator(mass * heat)) ||
                throw(ArgumentError("annular stationary thermal contact heat must be dyadic"))
        end
        mw = mass * Q(st._weights[k][i])
        count = Base.setindex(count, count[face] + 1, face)
        face_impulse = map((a, b) -> a + mw * b, impulse[face], wall)
        impulse = Base.setindex(impulse, face_impulse, face)
        _tah_add_term!(rounding_terms[face], mw * specific_rounding)
        heat_terms === nothing || _tah_add_term!(heat_terms[face], mw * heat)
        work_terms === nothing || _tah_add_term!(work_terms[face], mw * specific_mechanical)
        axial === nothing || _tah_add_term!(axial[face], mw * specific_axial_impulse)
        previous = key
    end
    totals = (; count, impulse, rounding = map(_tah_sum_terms, rounding_terms))
    if heat_terms !== nothing
        totals = merge(totals, (; heat = map(_tah_sum_terms, heat_terms)))
    end
    if work_terms !== nothing
        totals = merge(totals, (; mechanical = map(_tah_sum_terms, work_terms)))
    end
    axial_impulse = axial === nothing ? nothing : map(_tah_sum_terms, axial)
    return (wall = totals, axial_impulse = axial_impulse)
end

function _tah_material_replay(st, history, events, h, step, species)
    isempty(events) && return nothing
    Q = _exact_rational
    duration = Q(h)
    budget = _tah_drift_anchor_budget(st.mesh)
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
        population = species[k]
        law = _tah_material_flight(st, population, Q(population.m), k, i, step)
        replayed = _tah_run_wall_drift(
            st.mesh,
            start,
            v,
            duration,
            last_event - first_event + 1,
            law,
            budget,
        )
        length(replayed.events) == last_event - first_event + 1 &&
            isequal(replayed.position, history.phases[k][i].position) ||
            throw(ArgumentError("annular material trace does not reproduce its Cartesian endpoint"))
        for (record, j) in zip(replayed.events, first_event:last_event)
            isequal(_tah_material_event(k, i, record), events[j]) || throw(
                ArgumentError("annular material trace differs from its physical contact replay"),
            )
        end
        first_event = last_event + 1
    end
    return nothing
end

function _tah_drift_rows!(events, batch, rows, allowance = nothing)
    (; st, p, k, step, mass, old, phases, duration, budget) = batch
    Q = _exact_rational
    kinetic = zero(_CompositeQ)
    for i in rows
        opening = ntuple(d -> p.v[d][i], 3)
        v = map(Q, opening)
        left = st.material.max_wall_contacts - length(events)
        law = _tah_material_flight(st, p, mass, k, i, step)
        drift =
            _tah_run_wall_drift(st.mesh, old[i].position, v, duration, left, law, budget, allowance)
        drift === nothing && return kinetic, i
        phase = _tah_material_phase(st.mesh, drift.position)
        # Compare the actual stored velocities independently of the event ledger.
        if drift.velocity != opening && !iszero(mass) && !iszero(p.weight[i])
            closing = map(Q, drift.velocity)
            kinetic += mass * Q(p.weight[i]) * (sum(abs2, closing) - sum(abs2, v)) / 2
        end
        for d = 1:3
            p.x[d][i] = phase.logical[d]
            p.v[d][i] = drift.velocity[d]
        end
        phases[i] = phase
        for contact in drift.events
            push!(events, _tah_material_event(k, i, contact))
        end
    end
    return kinetic, last(rows) + 1
end

function _tah_drift_population!(events, batch, workers)
    n = length(batch.phases)
    groups = min(n, workers)
    groups <= 1 && return first(_tah_drift_rows!(events, batch, 1:n))
    limit = batch.st.material.max_wall_contacts
    share, spare = divrem(limit - length(events), groups)
    width, extra = divrem(n, groups)
    ranges = map(1:groups) do j
        before = (j - 1) * width + min(j - 1, extra)
        rows = (before+1):(before+width+(j<=extra))
        reserved = share + (j <= spare)
        (; rows, reserved, left = Ref(reserved), events = similar(events, 0))
    end
    progress = Vector{Tuple{_CompositeQ,Int}}(undef, groups)
    failures = Vector{Union{Nothing,Exception}}(nothing, groups)
    # Each range owns disjoint marker slots in the private endpoint and a private
    # event vector. Thermal draws depend on the original slot, never the task.
    Threads.@threads :dynamic for j in eachindex(ranges)
        trial = ranges[j]
        try
            progress[j] = _tah_drift_rows!(trial.events, batch, trial.rows, trial.left)
        catch err
            failures[j] = err
        end
    end
    # Fold in marker order after every worker has joined. An earlier range may
    # have needed more than its share. In that case the global budget can run
    # out before a later worker's error, even partway through a single flight.
    kinetic = zero(_CompositeQ)
    for j in eachindex(ranges)
        r = ranges[j]
        r.reserved - r.left[] <= limit - length(events) ||
            throw(ArgumentError("annular wall contact budget exhausted"))
        failure = failures[j]
        failure === nothing || throw(failure)
        subtotal, next = progress[j]
        append!(events, r.events)
        kinetic += subtotal
        if next <= last(r.rows)
            # The unfinished marker and its successors still have opening data.
            kinetic += first(_tah_drift_rows!(events, batch, next:last(r.rows)))
        end
    end
    return kinetic
end

function _tah_material_drift!(st, stage, h, step, workers = Threads.nthreads())
    Q = _exact_rational
    T = eltype(st.beta[1])
    old = st.material.history
    duration = Q(h)
    budget = _tah_drift_anchor_budget(st.mesh)
    phases =
        [Vector{ToroidalAnnulusMaterialPhase{T}}(undef, length(p.weight)) for p in stage.species]
    events =
        _tah_material_has_heat(st) ? _TAHThermalMaterialWallEvent{T}[] : _TAHMaterialWallEvent{T}[]
    kinetic_change = zero(_CompositeQ)
    for (k, p) in enumerate(stage.species)
        batch = (;
            st,
            p,
            k,
            step,
            mass = Q(p.m),
            old = old.phases[k],
            phases = phases[k],
            duration,
            budget,
        )
        kinetic_change += _tah_drift_population!(events, batch, workers)
    end
    receipt = _tah_material_wall_ledger(st, events, h)
    wall = receipt.wall
    kinetic_change == _tah_wall_energy(wall) ||
        throw(ArgumentError("annular material drift kinetic change differs from the wall receipts"))
    cumulative = _tah_material_add_wall(old.wall, wall)
    history = if old isa _TAHRotatingMixedMaterialHistory{T}
        axial = receipt.axial_impulse::_TAHWallAxialImpulse
        _TAHRotatingMixedMaterialHistory{T}(
            phases,
            cumulative,
            old.wall,
            map(+, old.axial_impulse, axial),
            old.axial_impulse,
        )
    else
        history_type = _tah_material_history_type(st, T)
        history_type(phases, cumulative)
    end
    return history, events, wall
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

function _tah_material_report(
    time::T,
    count,
    h::T,
    before,
    after,
    stages,
    endpoint,
    events,
    wall::Union{_TAHMaterialWallTotals,_TAHThermalWallTotals,_TAHRotatingWallTotals},
    ion_work = zero(_CompositeQ),
) where {T}
    half = _tah_material_half_time(h)
    integrate(value) = _tah_integral(stages[1], half, value) + _tah_integral(stages[2], half, value)
    controller = integrate(r -> sum(r.thermal_controller))
    defect = integrate(r -> r.balance_defect)
    powers = integrate(r -> r.kinetic_power + r.magnetic_power + r.thermal_power)
    rk = sum(after) - sum(before) - _tah_wall_energy(wall) - ion_work - powers
    work = (controller, defect, rk)
    if wall isa _TAHMaterialWallTotals
        events isa Vector{_TAHMaterialWallEvent{T}} ||
            throw(ArgumentError("annular material events differ from their wall receipt"))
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
            work...,
        )
    end
    events isa Vector{_TAHThermalMaterialWallEvent{T}} ||
        throw(ArgumentError("annular thermal material events differ from their wall receipt"))
    if wall isa _TAHRotatingWallTotals
        return _TAHRotatingMaterialStepReport{T}(
            time,
            count,
            h,
            before,
            after,
            stages,
            endpoint,
            events,
            wall,
            work...,
        )
    end
    return _TAHThermalMaterialStepReport(
        time,
        count,
        h,
        before,
        after,
        stages,
        endpoint,
        events,
        wall,
        work...,
    )
end

function _tah_step_valid(report::_TAHMaterialReport, time, count, h, ion_work = zero(_CompositeQ))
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
        ion_work,
    )
    all(
        name -> getfield(report, name) == getfield(expected, name),
        (:controller_work, :stage_defect, :rk_defect),
    ) &&
        sum(report.after) - sum(report.before) - report.controller_work -
        _tah_wall_energy(report.wall) - ion_work == report.stage_defect + report.rk_defect ||
        throw(ArgumentError("annular material complete-step work receipt differs"))
    return nothing
end

function _tah_mixed_rotation_history_valid(
    history::_TAHRotatingMixedMaterialHistory{T},
    receipt,
    rotation,
    count::Int,
    max_contacts::Int,
) where {T}
    opening = history.opening_wall
    axial = receipt.axial_impulse
    axial isa _TAHWallAxialImpulse && rotation isa NTuple{2,T} ||
        throw(ArgumentError("annular mixed rotating wall lacks its rotation receipt"))
    all(>=(0), opening.count) &&
        sum(BigInt, opening.count) <= BigInt(count - 1) * max_contacts &&
        all(
            _sce_q_finite,
            (
                Iterators.flatten(opening.impulse)...,
                opening.rounding...,
                opening.heat...,
                opening.mechanical...,
                history.opening_axial_impulse...,
                history.axial_impulse...,
            ),
        ) || throw(ArgumentError("annular mixed rotating wall opening receipt differs"))
    for side = 1:2
        omega = _exact_rational(rotation[side])
        opened = history.opening_axial_impulse[side]
        current = history.axial_impulse[side]
        if iszero(opening.count[side])
            all(iszero, opening.impulse[side]) &&
                iszero(opening.rounding[side]) &&
                iszero(opening.heat[side]) &&
                iszero(opening.mechanical[side]) &&
                iszero(opened) ||
                throw(ArgumentError("annular opening reaction has no recorded contacts"))
        end
        opening.mechanical[side] == -omega * opened &&
            history.wall.mechanical[side] == -omega * current ||
            throw(ArgumentError("annular cumulative axial reaction or mechanical work differs"))
    end
    isequal(_tah_material_add_wall(opening, receipt.wall), history.wall) && isequal(
        map(+, history.opening_axial_impulse, axial::_TAHWallAxialImpulse),
        history.axial_impulse,
    ) || throw(
        ArgumentError("annular latest contacts do not close the cumulative mixed wall ledger"),
    )
    return nothing
end

function _tah_material_history_valid(st, history, report, count, h)
    st.material === nothing && return nothing
    history_type = _tah_material_history_type(st, eltype(st.beta[1]))
    history isa history_type || throw(ArgumentError("annular material history type differs"))
    if count == 0
        isequal(history.wall, _tah_material_zero_wall(st)) ||
            throw(ArgumentError("unadvanced annular material phase carries wall work"))
        if history isa _TAHRotatingMixedMaterialHistory
            isequal(history.opening_wall, history.wall) &&
                all(iszero, history.axial_impulse) &&
                all(iszero, history.opening_axial_impulse) ||
                throw(ArgumentError("unadvanced annular mixed wall phase carries axial reaction"))
        end
        return nothing
    end
    report isa _TAHMaterialReport ||
        throw(ArgumentError("annular material history requires its material step report"))
    receipt = _tah_material_wall_ledger(st, report.events, h)
    wall = receipt.wall
    heat = _tah_material_heat(history.wall)
    mechanical = _tah_material_mechanical(history.wall)
    recent_heat = _tah_material_heat(wall)
    recent_mechanical = _tah_material_mechanical(wall)
    rotation = _tah_thermal_rotation(st)
    restitution = _tah_restitution(st)
    mixed = _tah_mixed_walls(st)
    for side = 1:2
        _tah_stationary_thermal_face(st, side) || continue
        # Weights and stored kinetic changes are also dyadic. Check the two
        # cumulative terms separately before opposite errors can cancel.
        ispow2(denominator(heat[side])) && ispow2(denominator(history.wall.rounding[side])) ||
            throw(ArgumentError("annular stationary thermal heat and rounding must be dyadic"))
    end
    if restitution !== nothing || mixed !== nothing
        for side = 1:2
            material_face = mixed === nothing ? nothing : mixed[side]
            coefficient = _tah_wall_face_coefficient(restitution, material_face, side)
            material_face !== :specular && coefficient === nothing && continue
            elastic = material_face === :specular || isone(coefficient)
            (elastic ? iszero(heat[side]) : heat[side] <= recent_heat[side] <= 0) ||
                throw(ArgumentError("annular cumulative stationary heat differs from its face law"))
        end
    end
    # Remove the replayed contacts before bounding earlier steps. On a face
    # with no earlier contacts the replay accounts for the whole transfer.
    prior_count = sum(BigInt, history.wall.count) - length(report.events)
    isequal(wall, report.wall) &&
        all(s -> history.wall.count[s] >= wall.count[s], 1:2) &&
        prior_count <= BigInt(count - 1) * st.material.max_wall_contacts &&
        all(x -> ispow2(denominator(x)), Iterators.flatten(history.wall.impulse)) &&
        all(
            s ->
                iszero(mechanical[s]) ||
                    (rotation !== nothing && !_particle_stored_zero(rotation[s])),
            1:2,
        ) &&
        all(
            s ->
                history.wall.count[s] != wall.count[s] || (
                    history.wall.impulse[s] == wall.impulse[s] &&
                    history.wall.rounding[s] == wall.rounding[s] &&
                    heat[s] == recent_heat[s] &&
                    mechanical[s] == recent_mechanical[s]
                ),
            1:2,
        ) &&
        all(
            _sce_q_finite,
            (
                Iterators.flatten(history.wall.impulse)...,
                history.wall.rounding...,
                heat...,
                mechanical...,
            ),
        ) &&
        (count != 1 || isequal(history.wall, wall)) ||
        throw(ArgumentError("annular material completed wall history differs"))
    if history isa _TAHRotatingMixedMaterialHistory
        _tah_mixed_rotation_history_valid(
            history,
            receipt,
            rotation,
            count,
            st.material.max_wall_contacts,
        )
    end
    return nothing
end

function _tah_material_advance!(st, species, h, time, count, metric)
    w = st.work
    half = _tah_material_half_time(h)
    # Both halves integrate the same RF load and 2*half == h exactly, so their
    # combined RF work matches the delivered exposure over the full step.
    rf_opening = _tah_rf_next_opening(st, st.time)
    rf_elapsed = _tah_rf_next_elapsed(st, h)
    rf_gain, rf_feedback = _tah_rf_step_control(st, time, h, rf_elapsed, rf_opening)
    before = _tah_reservoirs(st, species, st.beta, st.fields.pe, metric)
    _tah_copy!(w.old, species, st.beta, st.fields.pe)
    bath_opening = _tah_bath_energy(st.pressure_bath)
    first, bath_mid = _tah_rk4_stages!(st, half, rf_gain, metric, bath_opening)
    history, events, wall = _tah_material_drift!(st, w.endpoint, h, count)
    _tah_copy!(w.old, w.endpoint.species, w.endpoint.beta, w.endpoint.pe)
    second, bath_end = _tah_rk4_stages!(st, half, rf_gain, metric, bath_mid)
    pressure_bath = _tah_pressure_bath_close(bath_opening, bath_end)
    ion_rf_phase = _tah_ion_rf_step!(st, w.endpoint, time, h)
    endpoint = _tah_rhs!(
        w.endpoint_rate,
        st,
        w.endpoint,
        h,
        _tah_rf_instant_gain(st, time, rf_elapsed),
        metric,
        bath_end,
    )
    _tah_material_positions(st, history, w.endpoint.species; fresh = true)
    after = _tah_reservoirs(st, w.endpoint.species, w.endpoint.beta, w.endpoint.pe, metric)
    report = _tah_material_report(
        time,
        count,
        h,
        before,
        after,
        (first, second),
        endpoint,
        events,
        wall,
        _tah_ion_rf_last_stored(ion_rf_phase),
    )
    controller = st.controller_work + report.controller_work
    defect = st.stage_defect + report.stage_defect
    rk = st.rk_defect + report.rk_defect
    _tah_phase(
        st,
        after,
        true,
        time,
        count,
        h,
        st.initial_energy,
        controller,
        defect,
        rk,
        report,
        endpoint,
        rf_elapsed;
        rf_opening,
        rf_feedback,
        pressure_bath,
        ion_rf_phase,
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
        controller,
        defect,
        rk,
        report,
        endpoint,
        rf_elapsed;
        rf_opening,
        rf_feedback,
        pressure_bath,
        ion_rf_phase,
        material_history = history,
    )
end
