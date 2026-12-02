function _ams_continuity(topology, charge_before, charge_after, impulse)
    before = _ayt_values(charge_before, length(topology.vertices))
    after = _ayt_values(charge_after, length(topology.vertices))
    current = _ayt_values(impulse, length(topology.edges))
    divergence = _amv_nodal_divergence(topology, current)
    all(i -> after[i] + divergence[i] == before[i], eachindex(before)) ||
        throw(ArgumentError("adaptive Yee current does not close exact nodal continuity"))
    return before, after, current
end

"""
    AdaptiveYeeCurrent(topology, charge_before, charge_after, impulse)

Own endpoint extensive nodal charges and an integrated, oriented edge current.
All rows must satisfy `charge_after - charge_before = G' * impulse` exactly.
"""
struct AdaptiveYeeCurrent{T<:Union{Float32,Float64}}
    topology::AdaptiveYeeTopology{T}
    charge_before::Vector{_CompositeQ}
    charge_after::Vector{_CompositeQ}
    impulse::Vector{_CompositeQ}

    function AdaptiveYeeCurrent(
        topology::AdaptiveYeeTopology{T},
        charge_before::AbstractVector,
        charge_after::AbstractVector,
        impulse::AbstractVector,
    ) where {T}
        before, after, current = _ams_continuity(topology, charge_before, charge_after, impulse)
        return new{T}(topology, collect(before), collect(after), collect(current))
    end
end

struct _AdaptiveMaxwellSubcycleReport{T}
    start_time::T
    start_step::Int
    duration::T
    substeps::Int
    current_work::_CompositeQ
    roundoff_work::_CompositeQ
    modified_before::_CompositeQ
    modified_after::_CompositeQ
end

struct _AdaptiveOhmicStep{T}
    electric_before::Vector{T}
    magnetic_before::Vector{T}
    prescribed_impulse::Union{Nothing,Vector{_CompositeQ}}
    charge_before::Vector{_CompositeQ}
    joule_work::_CompositeQ
end

mutable struct _AdaptiveOhmicMaterial{T}
    const conductivity::Vector{_CompositeQ}
    const charge::Vector{_CompositeQ}
    last_step::Union{Nothing,_AdaptiveOhmicStep{T}}
    subcycle_work::Union{Nothing,Vector{_CompositeQ}}
end

function _ams_material(field::AdaptiveMaxwellVacuum{T}, conductivity) where {T}
    conductivity === nothing && return nothing
    leaves = length(field.topology.addresses)
    values = if conductivity isa Union{Integer,Rational,Float32,Float64}
        isfinite(conductivity) || throw(ArgumentError("adaptive Maxwell conductivity must be finite"))
        fill(_exact_rational(conductivity), leaves)
    elseif conductivity isa AbstractVector
        collect(_ayt_values(conductivity, leaves))
    else
        throw(ArgumentError("adaptive Maxwell conductivity requires a scalar or one value per leaf"))
    end
    all(>=(zero(_CompositeQ)), values) ||
        throw(ArgumentError("adaptive Maxwell conductivity must be nonnegative"))
    all(iszero, values) && return nothing
    charge = fill(zero(_CompositeQ), length(field.topology.vertices))
    return _AdaptiveOhmicMaterial{T}(deepcopy(values), charge, nothing, nothing)
end

"""
    AdaptiveMaxwellSourced(topology::AdaptiveYeeTopology; c=1, conductivity=nothing)

Fixed-topology 3D adaptive Maxwell evolution with prescribed, charge-conserving
current impulses. Optional nonnegative conductivity is uniform or one scalar
per leaf in topology address order. The model owns its prescribed and material
nodal charges and synchronized field state.
Use `init!` and `step_maxwell!` to replace and advance the physical state.
"""
mutable struct AdaptiveMaxwellSourced{T<:Union{Float32,Float64}}
    const _field::AdaptiveMaxwellVacuum{T}
    const _charge::Vector{_CompositeQ}
    const _material::Union{Nothing,_AdaptiveOhmicMaterial{T}}
    last_current_work::_CompositeQ
    _last_subcycle::Union{Nothing,_AdaptiveMaxwellSubcycleReport{T}}

    function AdaptiveMaxwellSourced(
        topology::AdaptiveYeeTopology{T}; c = 1, conductivity = nothing,
    ) where {T}
        field = AdaptiveMaxwellVacuum(topology; c)
        return new{T}(
            field,
            fill(zero(_CompositeQ), length(topology.vertices)),
            _ams_material(field, conductivity),
            zero(_CompositeQ),
            nothing,
        )
    end
end

maxwell_cfl(model::AdaptiveMaxwellSourced) = maxwell_cfl(model._field)

function _ams_charge(topology, charge)
    q = _ayt_values(charge, length(topology.vertices))
    all(topology.periodic_axes) && !iszero(sum(q; init = zero(_CompositeQ))) &&
        throw(ArgumentError("fully periodic adaptive Maxwell requires exact total neutrality"))
    return q
end

function _ams_work(step, work)
    work isa _CompositeQ && isfinite(work) && (!iszero(step) || iszero(work)) ||
        throw(ArgumentError("adaptive Maxwell sourced work is inconsistent with its phase"))
    return nothing
end

function _ams_storage(model)
    field = model._field
    _amv_storage(field)
    length(model._charge) == length(field.topology.vertices) ||
        throw(DimensionMismatch("adaptive Maxwell nodal charge storage size differs"))
    material = model._material
    if material !== nothing
        length(material.charge) == length(model._charge) &&
            length(material.conductivity) == length(field.topology.addresses) ||
            throw(DimensionMismatch("adaptive Maxwell material storage does not match its topology"))
        all(value -> isfinite(value) && value >= 0, material.conductivity) &&
            any(>(zero(_CompositeQ)), material.conductivity) ||
            throw(ArgumentError("adaptive Maxwell material conductivity is invalid"))
        all(isfinite, material.charge) && iszero(sum(material.charge)) ||
            throw(ArgumentError("adaptive Maxwell material charge must be finite and neutral"))
    end
    return nothing
end

function _ams_publish_charge!(model, charge, work, subcycle = nothing)
    copyto!(model._charge, charge)
    model.last_current_work, model._last_subcycle = work, subcycle
    return model
end

_ams_material_charge(::Nothing) = nothing
_ams_material_charge(material::_AdaptiveOhmicMaterial) = material.charge

_ams_publish_material!(::Nothing, charge, step, subcycle_work = nothing) = nothing
function _ams_publish_material!(material::_AdaptiveOhmicMaterial, charge, step, subcycle_work = nothing)
    copyto!(material.charge, charge)
    material.last_step, material.subcycle_work = step, subcycle_work
    return nothing
end

function _ams_material_phase(step, group, charge, last_step, work)
    if iszero(step)
        last_step === nothing && work === nothing && all(iszero, charge) ||
            throw(ArgumentError("adaptive Maxwell initial material phase must be empty"))
        return nothing
    end
    last_step !== nothing && isfinite(last_step.joule_work) && last_step.joule_work >= 0 ||
        throw(ArgumentError("adaptive Maxwell last Joule work is missing or invalid"))
    if group === nothing
        work === nothing ||
            throw(ArgumentError("adaptive Maxwell material subcycle work requires a grouped step"))
    else
        work !== nothing && !isempty(work) && length(work) == group.substeps &&
            all(value -> isfinite(value) && value >= 0, work) &&
            last(work) == last_step.joule_work ||
            throw(ArgumentError("adaptive Maxwell material subcycle work differs from its phase"))
    end
    return nothing
end

function _ams_material_phase(model)
    material = model._material
    material === nothing && return nothing
    return _ams_material_phase(
        model._field.step, model._last_subcycle, material.charge, material.last_step,
        material.subcycle_work,
    )
end

function _ams_initialize!(model::AdaptiveMaxwellSourced{T}, e, b, charge) where {T}
    stored_e, stored_b = _amv_materialize(T, e), _amv_materialize(T, b)
    z = zero(_CompositeQ)
    _amv_publish!(model._field, stored_e, stored_b, zero(T), 0, zero(T), z)
    material = model._material
    if material !== nothing
        fill!(material.charge, z)
        material.last_step, material.subcycle_work = nothing, nothing
    end
    return _ams_publish_charge!(model, charge, z)
end

"""Replace sourced fields and nodal charge and reset the synchronized clock."""
function init!(
    model::AdaptiveMaxwellSourced,
    electric::AbstractVector,
    magnetic::AbstractVector,
    charge::AbstractVector,
)
    field = model._field
    _amv_acquire(field)
    try
        _ams_storage(model)
        q = _ams_charge(field.topology, charge)
        e, b = _amv_fields(field, electric, magnetic)
        return _ams_initialize!(model, e, b, q)
    finally
        _amv_release(field)
    end
end

function _ams_gauss_electric(field, charge)
    topology, hodge = field.topology, field._hodge
    free = copy(hodge.free_vertices)
    all(topology.periodic_axes) && (free[1] = false)
    diagonal = fill(zero(_CompositeQ), length(free))
    for (i, edge) in enumerate(topology.edges)
        tail, head = edge.vertices
        tail == head && continue
        weight = hodge.electric.diagonal[i]
        diagonal[tail] += weight
        diagonal[head] += weight
    end
    all(i -> !free[i] || diagonal[i] > 0, eachindex(free)) ||
        throw(ArgumentError("adaptive Yee Gauss solve has a free vertex without edge support"))
    function apply(potential)
        gradient = adaptive_yee_gradient(topology, potential)
        return -_amv_electric_charge(field, _ayh_apply(hodge.electric, gradient))
    end
    potential = _ayh_positive_solve(apply, diagonal, free, charge)
    electric = -adaptive_yee_gradient(topology, potential)
    represented = _amv_electric_charge(field, _ayh_apply(hodge.electric, electric))
    all(
        i -> !hodge.free_vertices[i] || represented[i] == charge[i],
        eachindex(charge),
    ) || throw(ArgumentError("adaptive Yee initial electric solve violates an original Gauss row"))
    return electric
end

"""
    init!(model::AdaptiveMaxwellSourced, charge; magnetic=nothing)

Solve the original bulk Gauss equation and initialize its curl-free electric
field. A fully periodic topology requires exact neutrality and pins its first
vertex potential. Grounded potentials remain zero. An optional magnetic field
is a vector of oriented face fluxes.
"""
function init!(
    model::AdaptiveMaxwellSourced,
    charge::AbstractVector;
    magnetic = nothing,
)
    field = model._field
    _amv_acquire(field)
    try
        _ams_storage(model)
        topology = field.topology
        q = _ams_charge(topology, charge)
        b = magnetic === nothing ? fill(zero(_CompositeQ), length(topology.faces)) :
            _ayt_values(magnetic, length(topology.faces))
        e = _ams_gauss_electric(field, q)
        _amv_pec(field._hodge, e, b)
        return _ams_initialize!(model, e, b, q)
    finally
        _amv_release(field)
    end
end

function _ams_same_topology(a, b)
    a === b && return true
    same_geometry = typeof(a) === typeof(b) && a.nbase == b.nbase && isequal(a.L, b.L) &&
        a.periodic_axes == b.periodic_axes &&
        isequal(a.addresses, b.addresses) && isequal(a.vertices, b.vertices) &&
        length(a.edges) == length(b.edges)
    same_geometry || return false
    # A current is indexed by ordered, oriented edges. Matching leaf addresses
    # alone cannot admit a payload whose edge slots or orientation differ.
    return all(zip(a.edges, b.edges)) do pair
        left, right = pair
        left.axis == right.axis && left.vertices == right.vertices &&
            isequal(left.lower, right.lower) && isequal(left.upper, right.upper)
    end
end

function _ams_transition(model, charge, current::AdaptiveYeeCurrent)
    topology = model._field.topology
    _ams_same_topology(topology, current.topology) ||
        throw(ArgumentError("adaptive Maxwell current belongs to a different topology"))
    before, after, impulse = _ams_continuity(
        topology,
        current.charge_before,
        current.charge_after,
        current.impulse,
    )
    isequal(before, charge) ||
        throw(ArgumentError("adaptive Maxwell current starts at a different nodal charge"))
    return after, impulse
end

_ams_transition(model, charge, ::Nothing) = (charge, nothing)

function _ams_verify_gauss(field, old_e, exact_e, old_q, new_q)
    hodge = field._hodge
    difference = _amv_electric_charge(field, _ayh_apply(hodge.electric, exact_e - old_e))
    all(
        i -> !hodge.free_vertices[i] || difference[i] == new_q[i] - old_q[i],
        eachindex(difference),
    ) || throw(ArgumentError("adaptive Maxwell exact Ampère update violates sourced bulk Gauss"))
    return nothing
end

function _ams_field_candidate(field, h, e, b, before, after, impulse, clock)
    candidate = _amv_step_candidate(field, h, e, b, impulse; clock)
    _ams_verify_gauss(field, e, candidate.electric_exact, before, after)
    return candidate
end

function _ams_material_candidate(field, conductivity, charge_before, h, e, b, impulse, clock)
    candidate = _amv_step_candidate(field, h, e, b, impulse; clock, conductivity)
    charge = charge_before - _amv_nodal_divergence(field.topology, candidate.ohmic)
    # Oriented incidence moves charge between endpoints. An initially
    # neutral material therefore remains neutral even against a PEC wall.
    sum(charge) == sum(charge_before) ||
        throw(ArgumentError("adaptive Maxwell Ohmic nodal charge is not conserved"))
    return candidate, charge
end

function _ams_field_candidate(
    model::AdaptiveMaxwellSourced{T}, h, e, b, before, after, impulse, material_charge, clock;
    retain_material = true,
) where {T}
    field, material = model._field, model._material
    if material === nothing
        return _ams_field_candidate(field, h, e, b, before, after, impulse, clock), nothing, nothing
    end
    candidate, charge = _ams_material_candidate(
        field, material.conductivity, material_charge, h, e, b, impulse, clock,
    )
    _ams_verify_gauss(field, e, candidate.electric_exact, before + material_charge, after + charge)
    retain_material || return candidate, charge, nothing
    saved_impulse = impulse === nothing ? nothing : collect(impulse)
    receipt = _AdaptiveOhmicStep{T}(
        _amv_materialize(T, e), _amv_materialize(T, b), saved_impulse, copy(material_charge),
        candidate.joule_work,
    )
    return candidate, charge, receipt
end

function _ams_subcycle_report(field, duration, count, work, roundoff, before, after)
    after - before == roundoff - work ||
        throw(ArgumentError("adaptive Maxwell subcycle modified-energy balance differs"))
    return _AdaptiveMaxwellSubcycleReport(
        field.time, field.step, duration, count, work, roundoff, before, after,
    )
end

function _ams_validate_subcycle(report, time::T, step, h, modified) where {T}
    report isa _AdaptiveMaxwellSubcycleReport{T} ||
        throw(ArgumentError("adaptive Maxwell subcycle report has the wrong precision"))
    0 <= report.start_step < step && report.substeps >= 2 &&
        step - report.start_step == report.substeps && isfinite(report.duration) &&
        isfinite(report.start_time) &&
        _exact_rational(report.duration) == report.substeps * _exact_rational(h) ||
        throw(ArgumentError("adaptive Maxwell subcycle report has an inconsistent duration or count"))
    isequal(report.start_time, _fixed_step_replayed_time(h, report.start_step)) &&
        isequal(time, _fixed_step_replayed_time(h, step)) ||
        throw(ArgumentError("adaptive Maxwell subcycle report differs from its inner clock"))
    energies = (report.current_work, report.roundoff_work, report.modified_before, report.modified_after)
    all(isfinite, energies) && report.modified_after == modified &&
        report.modified_after - report.modified_before == report.roundoff_work - report.current_work ||
        throw(ArgumentError("adaptive Maxwell subcycle report has an inconsistent energy balance"))
    return nothing
end

"""
    step_maxwell!(model::AdaptiveMaxwellSourced, dt[, current])

Advance one synchronized step with an optional integrated `AdaptiveYeeCurrent`.
A missing current leaves the prescribed nodal charge unchanged. For positive
steps the duration is fixed and must be strictly below `maxwell_cfl(model)`.
"""
function step_maxwell!(
    model::AdaptiveMaxwellSourced,
    dt::Real,
    current::Union{Nothing,AdaptiveYeeCurrent} = nothing,
)
    field = model._field
    _amv_acquire(field)
    try
        _ams_storage(model)
        tau = _amv_duration(field, dt)
        _ams_work(field.step, model.last_current_work)
        _ams_material_phase(model)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        charge = _ams_charge(field.topology, model._charge)
        after, impulse = _ams_transition(model, charge, current)
        if iszero(tau)
            (impulse === nothing || all(iszero, impulse)) ||
                throw(ArgumentError("zero duration cannot apply a nonzero adaptive Maxwell impulse"))
            return model
        end
        clock = _amv_positive_clock(field, tau)
        material_charge = _ams_material_charge(model._material)
        candidate, material_after, receipt =
            _ams_field_candidate(model, tau, e, b, charge, after, impulse, material_charge, clock)
        _amv_publish!(
            field,
            candidate.electric,
            candidate.magnetic,
            candidate.time,
            candidate.step,
            tau,
            candidate.roundoff_work,
        )
        _ams_publish_charge!(model, after, candidate.current_work)
        _ams_publish_material!(model._material, material_after, receipt)
        return model
    finally
        _amv_release(field)
    end
end

step!(model::AdaptiveMaxwellSourced, dt::Real, current::Union{Nothing,AdaptiveYeeCurrent} = nothing) =
    step_maxwell!(model, dt, current)

function _ams_substep(model, h, e, b, charge, material_charge, current, clock; retain_material)
    after, impulse = _ams_transition(model, charge, current)
    candidate, material_after, receipt = _ams_field_candidate(
        model, h, e, b, charge, after, impulse, material_charge, clock; retain_material,
    )
    return after, material_after, candidate, receipt
end

"""
    step_maxwell!(model::AdaptiveMaxwellSourced, dt, currents::AbstractVector{<:AdaptiveYeeCurrent})

Advance a synchronized group of two or more equal global intervals. Each
current is integrated over its own interval and starts at the preceding
endpoint charge. The represented full duration must split exactly into
positive intervals below the field CFL and equal to any previous inner step.
Only the final synchronized state is published.
"""
function step_maxwell!(
    model::AdaptiveMaxwellSourced,
    dt::Real,
    currents::AbstractVector{<:AdaptiveYeeCurrent},
)
    field = model._field
    _amv_acquire(field)
    try
        Base.require_one_based_indexing(currents)
        _ams_storage(model)
        _ams_work(field.step, model.last_current_work)
        _ams_material_phase(model)
        count = length(currents)
        duration, h, clock = _amv_subcycle_phase(field, dt, count)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        charge = _ams_charge(field.topology, model._charge)
        material_charge = _ams_material_charge(model._material)
        material_work = model._material === nothing ? nothing : Vector{_CompositeQ}(undef, count)
        charge, material_charge, candidate, receipt = _ams_substep(
            model, h, e, b, charge, material_charge, currents[1], clock; retain_material = false,
        )
        material_work === nothing || (material_work[1] = candidate.joule_work)
        before = candidate.modified_before
        work, roundoff = candidate.current_work, candidate.roundoff_work
        for i in 2:count
            clock = _amv_advance_clock(candidate.time, candidate.step, h)
            charge, material_charge, candidate, receipt = _ams_substep(
                model, h, candidate.electric_stored, candidate.magnetic_stored, charge,
                material_charge, currents[i], clock; retain_material = i == count,
            )
            material_work === nothing || (material_work[i] = candidate.joule_work)
            work += candidate.current_work
            roundoff += candidate.roundoff_work
        end
        report = _ams_subcycle_report(
            field, duration, count, work, roundoff, before, candidate.modified_after,
        )
        _ams_validate_subcycle(report, candidate.time, candidate.step, h, candidate.modified_after)
        material_work === nothing ||
            _ams_material_phase(candidate.step, report, material_charge, receipt, material_work)
        _amv_publish!(
            field, candidate.electric, candidate.magnetic, candidate.time, candidate.step, h,
            candidate.roundoff_work,
        )
        _ams_publish_charge!(model, charge, candidate.current_work, report)
        _ams_publish_material!(model._material, material_charge, receipt, material_work)
        return model
    finally
        _amv_release(field)
    end
end

step!(model::AdaptiveMaxwellSourced, dt::Real, currents::AbstractVector{<:AdaptiveYeeCurrent}) =
    step_maxwell!(model, dt, currents)

"""Show synchronized fields, prescribed charge, bulk Gauss defect and signed current work."""
function adaptive_maxwell_diagnostics(model::AdaptiveMaxwellSourced)
    field = model._field
    _amv_acquire(field)
    try
        return _ams_diagnostics_locked(model)
    finally
        _amv_release(field)
    end
end

function _ams_diagnostics_locked(model)
    field = model._field
    _ams_storage(model)
    _ams_work(field.step, model.last_current_work)
    _ams_material_phase(model)
    prescribed = _ams_charge(field.topology, model._charge)
    material = model._material
    charge = material === nothing ? prescribed : prescribed + material.charge
    diagnostic = _amv_diagnostics_locked(field)
    out = merge(
        diagnostic,
        (
            electric = copy(field.electric),
            magnetic = copy(field.magnetic),
            charge = copy(charge),
            electric_gauss_defect = diagnostic.electric_gauss - charge[diagnostic.electric_nodes],
            last_current_work = model.last_current_work,
        ),
    )
    report = model._last_subcycle
    if material !== nothing
        joule_work = material.last_step === nothing ? zero(_CompositeQ) : material.last_step.joule_work
        group_work = material.subcycle_work === nothing ? nothing : sum(material.subcycle_work)
        out = merge(
            out,
            (
                prescribed_charge = copy(prescribed),
                material_charge = copy(material.charge),
                conductivity = copy(material.conductivity),
                last_joule_work = joule_work,
                last_prescribed_work = model.last_current_work - joule_work,
                subcycle_joule_work = group_work,
            ),
        )
    end
    report === nothing && return out
    _ams_validate_subcycle(report, field.time, field.step, field.last_dt, diagnostic.modified_energy)
    return merge(out, (; last_subcycle = deepcopy(report)))
end
