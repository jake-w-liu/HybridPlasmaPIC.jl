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

struct _AdaptiveMaxwellRegridReport{T}
    time::T
    step::Int
    before_refinements::Tuple
    after_refinements::Tuple
    field_before::_CompositeQ
    field_transferred::_CompositeQ
    field_corrected::_CompositeQ
    field_after::_CompositeQ
end

struct _AdaptiveMaxwellRegridHistory{T}
    count::Int
    work::_CompositeQ
    last::_AdaptiveMaxwellRegridReport{T}
    physical::Union{Nothing,NamedTuple}
    meshes::Vector{Tuple}
    physical_energy::_CompositeQ

    function _AdaptiveMaxwellRegridHistory(
        count::Int,
        work::_CompositeQ,
        last::_AdaptiveMaxwellRegridReport{T},
        physical::Union{Nothing,NamedTuple},
        meshes::Vector{Tuple},
        physical_energy::_CompositeQ,
    ) where {T}
        return new{T}(count, work, last, physical, meshes, physical_energy)
    end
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
    values = _amv_leaf_values(conductivity, length(field.topology.addresses), "conductivity")
    all(>=(zero(_CompositeQ)), values) ||
        throw(ArgumentError("adaptive Maxwell conductivity must be nonnegative"))
    all(iszero, values) && return nothing
    _amv_fan_medium(field) &&
        throw(ArgumentError("adaptive Maxwell fan diagonal media require zero conductivity"))
    charge = fill(zero(_CompositeQ), length(field.topology.vertices))
    return _AdaptiveOhmicMaterial{T}(values, charge, nothing, nothing)
end

"""
    AdaptiveMaxwellSourced(topology::AdaptiveYeeTopology; c=1, conductivity=nothing,
                          permittivity=nothing, permeability=nothing)

Three-dimensional adaptive Maxwell evolution with prescribed, charge-conserving
current impulses. Relative permittivity and permeability accept scalars,
Cartesian diagonal triples, or vectors of these in canonical leaf order.
A genuine diagonal profile requires zero conductivity. Electric
Gauss uses free nodal charge from the prescribed and Ohmic currents, with
polarization included in the displacement Hodge.
Use `init!` and `step_maxwell!` to replace and advance the physical state.
Use `regrid!` at a completed boundary to transfer fields and charge across a
material-compatible dyadic mesh change.
"""
mutable struct AdaptiveMaxwellSourced{T<:Union{Float32,Float64}}
    _field::AdaptiveMaxwellVacuum{T}
    _charge::Vector{_CompositeQ}
    _material::Union{Nothing,_AdaptiveOhmicMaterial{T}}
    const _busy::Threads.Atomic{Bool}
    last_current_work::_CompositeQ
    _last_subcycle::Union{Nothing,_AdaptiveMaxwellSubcycleReport{T}}
    _regrid::Union{Nothing,_AdaptiveMaxwellRegridHistory{T}}

    function AdaptiveMaxwellSourced(
        topology::AdaptiveYeeTopology{T};
        c = 1,
        conductivity = nothing,
        permittivity = nothing,
        permeability = nothing,
    ) where {T}
        field = AdaptiveMaxwellVacuum(topology; c, permittivity, permeability)
        return new{T}(
            field,
            fill(zero(_CompositeQ), length(topology.vertices)),
            _ams_material(field, conductivity),
            Threads.Atomic{Bool}(false),
            zero(_CompositeQ),
            nothing,
            nothing,
        )
    end
end

function _ams_acquire(model::AdaptiveMaxwellSourced)
    Threads.atomic_cas!(model._busy, false, true) == false ||
        throw(ArgumentError("adaptive sourced Maxwell already has an active operation"))
    return nothing
end

function maxwell_cfl(model::AdaptiveMaxwellSourced)
    _ams_acquire(model)
    try
        return maxwell_cfl(model._field)
    finally
        _amv_release(model)
    end
end

function _ams_charge(topology, charge)
    q = _ayt_values(charge, length(topology.vertices))
    all(topology.periodic_axes) &&
        !iszero(sum(q; init = zero(_CompositeQ))) &&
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
        _amv_fan_medium(field) &&
            throw(ArgumentError("adaptive Maxwell fan diagonal media require zero conductivity"))
        length(material.charge) == length(model._charge) &&
            length(material.conductivity) == length(field.topology.addresses) || throw(
            DimensionMismatch("adaptive Maxwell material storage does not match its topology"),
        )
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
function _ams_publish_material!(
    material::_AdaptiveOhmicMaterial,
    charge,
    step,
    subcycle_work = nothing,
)
    charge isa Vector{_CompositeQ} || throw(
        ArgumentError("adaptive Maxwell material publication requires a staged charge cochain"),
    )
    copyto!(material.charge, charge)
    material.last_step, material.subcycle_work = step, subcycle_work
    return nothing
end

function _ams_material_phase(step, group, charge, last_step, work)
    charge isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive Maxwell material phase requires an exact charge cochain"))
    if iszero(step)
        last_step === nothing && work === nothing && all(iszero, charge) ||
            throw(ArgumentError("adaptive Maxwell initial material phase must be empty"))
        return nothing
    end
    last_step === nothing &&
        throw(ArgumentError("adaptive Maxwell last Joule work is missing or invalid"))
    ohmic_step = last_step::_AdaptiveOhmicStep
    joule_work = ohmic_step.joule_work
    isfinite(joule_work) && joule_work >= 0 ||
        throw(ArgumentError("adaptive Maxwell last Joule work is missing or invalid"))
    if group === nothing
        work === nothing ||
            throw(ArgumentError("adaptive Maxwell material subcycle work requires a grouped step"))
    else
        work !== nothing &&
            !isempty(work) &&
            length(work) == group.substeps &&
            all(value -> isfinite(value) && value >= 0, work) &&
            last(work) == joule_work ||
            throw(ArgumentError("adaptive Maxwell material subcycle work differs from its phase"))
    end
    return nothing
end

function _ams_material_phase(model)
    material = model._material
    material === nothing && return nothing
    return _ams_material_phase(
        model._field.step,
        model._last_subcycle,
        material.charge,
        material.last_step,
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
    model._regrid = nothing
    return _ams_publish_charge!(model, charge, z)
end

"""Replace sourced fields and nodal charge and reset the synchronized clock."""
function init!(
    model::AdaptiveMaxwellSourced,
    electric::AbstractVector,
    magnetic::AbstractVector,
    charge::AbstractVector,
)
    _ams_acquire(model)
    try
        field = model._field
        _ams_storage(model)
        q = _ams_charge(field.topology, charge)
        e, b = _amv_fields(field, electric, magnetic)
        return _ams_initialize!(model, e, b, q)
    finally
        _amv_release(model)
    end
end

# Sparse rows of the nodal operator Gᵀ M G on the free vertices. An edge on a
# grounded wall joins two grounded vertices and so has no gradient.
function _ams_gauss_rows(field, free)
    topology, hodge = field.topology, field._hodge
    rows = [Dict{Int,_CompositeQ}() for _ in eachindex(free)]
    for (i, mass) in enumerate(_ayh_mass_rows(hodge.electric, hodge.free_edges))
        ends = topology.edges[i].vertices
        ends[1] == ends[2] && continue
        for (j, weight) in mass
            others = topology.edges[j].vertices
            others[1] == others[2] && continue
            for a = 1:2, b = 1:2
                v, w = ends[a], others[b]
                free[v] && free[w] || continue
                value = a == b ? weight : -weight
                rows[v][w] = get(rows[v], w, zero(_CompositeQ)) + value
            end
        end
    end
    all(i -> !free[i] || !isempty(rows[i]), eachindex(free)) ||
        throw(ArgumentError("adaptive Yee Gauss solve has a free vertex without edge support"))
    return rows
end

function _ams_gauss_electric(field, charge)
    topology, hodge = field.topology, field._hodge
    free = copy(hodge.free_vertices)
    all(topology.periodic_axes) && (free[1] = false)
    potential = if all(i -> !free[i] || iszero(charge[i]), eachindex(free))
        fill(zero(_CompositeQ), length(free))
    else
        _exact_linear_solve(_exact_linear_blocks(_ams_gauss_rows(field, free)), charge)
    end
    electric = -adaptive_yee_gradient(topology, potential)
    represented = _amv_electric_charge(field, _ayh_apply(hodge.electric, electric))
    all(i -> !hodge.free_vertices[i] || represented[i] == charge[i], eachindex(charge)) ||
        throw(ArgumentError("adaptive Yee initial electric solve violates an original Gauss row"))
    return electric
end

"""
    init!(model::AdaptiveMaxwellSourced, charge; magnetic=nothing)

Solve the original bulk Gauss equation and initialize its curl-free electric
field. A fully periodic topology requires exact neutrality and pins its first
vertex potential. Grounded potentials remain zero. An optional magnetic field
is a vector of oriented face fluxes.
"""
function init!(model::AdaptiveMaxwellSourced, charge::AbstractVector; magnetic = nothing)
    _ams_acquire(model)
    try
        field = model._field
        _ams_storage(model)
        topology = field.topology
        q = _ams_charge(topology, charge)
        b =
            magnetic === nothing ? fill(zero(_CompositeQ), length(topology.faces)) :
            _ayt_values(magnetic, length(topology.faces))
        e = _ams_gauss_electric(field, q)
        _amv_pec(field._hodge, e, b)
        return _ams_initialize!(model, e, b, q)
    finally
        _amv_release(model)
    end
end

function _ams_same_topology(a, b)
    a === b && return true
    same_geometry =
        typeof(a) === typeof(b) &&
        a.legacy_numbering == b.legacy_numbering &&
        a.nbase == b.nbase &&
        isequal(a.L, b.L) &&
        a.periodic_axes == b.periodic_axes &&
        isequal(a.addresses, b.addresses) &&
        isequal(a.vertices, b.vertices) &&
        length(a.edges) == length(b.edges)
    same_geometry || return false
    # A current is indexed by ordered, oriented edges. Matching leaf addresses
    # alone cannot admit a payload whose edge slots or orientation differ.
    return all(zip(a.edges, b.edges)) do pair
        left, right = pair
        left.axis == right.axis &&
            left.vertices == right.vertices &&
            isequal(left.lower, right.lower) &&
            isequal(left.upper, right.upper)
    end
end

function _ams_transition(model, charge, current::AdaptiveYeeCurrent)
    topology = model._field.topology
    _ams_same_topology(topology, current.topology) ||
        throw(ArgumentError("adaptive Maxwell current belongs to a different topology"))
    before, after, impulse =
        _ams_continuity(topology, current.charge_before, current.charge_after, current.impulse)
    isequal(before, charge) ||
        throw(ArgumentError("adaptive Maxwell current starts at a different nodal charge"))
    return after, impulse
end

_ams_transition(model, charge, ::Nothing) = (charge, nothing)

function _ams_verify_gauss(
    field,
    old_e::AbstractVector{_CompositeQ},
    exact_e::Vector{_CompositeQ},
    old_q,
    new_q,
)
    hodge = field._hodge
    edges = axes(exact_e, 1)
    axes(old_e, 1) == edges ||
        throw(DimensionMismatch("adaptive Maxwell electric cochain axes differ"))
    delta = _CompositeQ[exact_e[i] - old_e[i] for i in edges]
    difference = _amv_electric_charge(field, _ayh_apply(hodge.electric, delta))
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
    ohmic = candidate.ohmic
    ohmic isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive Maxwell conductivity requires a staged Ohmic impulse"))
    divergence = _amv_nodal_divergence(field.topology, ohmic)
    charge =
        _CompositeQ[charge_before[i] - divergence[i] for i in eachindex(charge_before, divergence)]
    # Oriented incidence moves charge between endpoints. An initially
    # neutral material therefore remains neutral even against a PEC wall.
    sum(charge) == sum(charge_before) ||
        throw(ArgumentError("adaptive Maxwell Ohmic nodal charge is not conserved"))
    return candidate, charge
end

function _ams_field_candidate(
    model::AdaptiveMaxwellSourced{T},
    h,
    e,
    b,
    before::Vector{_CompositeQ},
    after::Vector{_CompositeQ},
    impulse,
    material_charge,
    clock;
    retain_material = true,
) where {T}
    field, material = model._field, model._material
    if material === nothing
        return _ams_field_candidate(field, h, e, b, before, after, impulse, clock), nothing, nothing
    end
    material_charge isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive Maxwell conductivity requires its preceding material charge"))
    candidate, charge = _ams_material_candidate(
        field,
        material.conductivity,
        material_charge,
        h,
        e,
        b,
        impulse,
        clock,
    )
    _ams_verify_gauss(field, e, candidate.electric_exact, before + material_charge, after + charge)
    retain_material || return candidate, charge, nothing
    saved_impulse = impulse === nothing ? nothing : collect(impulse)
    receipt = _AdaptiveOhmicStep{T}(
        _amv_materialize(T, e),
        _amv_materialize(T, b),
        saved_impulse,
        copy(material_charge),
        candidate.joule_work,
    )
    return candidate, charge, receipt
end

function _ams_subcycle_report(field, duration, count, work, roundoff, before, after)
    after - before == roundoff - work ||
        throw(ArgumentError("adaptive Maxwell subcycle modified-energy balance differs"))
    return _AdaptiveMaxwellSubcycleReport(
        field.time,
        field.step,
        duration,
        count,
        work,
        roundoff,
        before,
        after,
    )
end

function _ams_validate_subcycle(report, time::T, step, h, modified) where {T}
    report isa _AdaptiveMaxwellSubcycleReport{T} ||
        throw(ArgumentError("adaptive Maxwell subcycle report has the wrong precision"))
    0 <= report.start_step < step &&
        report.substeps >= 2 &&
        step - report.start_step == report.substeps &&
        isfinite(report.duration) &&
        isfinite(report.start_time) &&
        _exact_rational(report.duration) == report.substeps * _exact_rational(h) || throw(
        ArgumentError("adaptive Maxwell subcycle report has an inconsistent duration or count"),
    )
    isequal(report.start_time, _fixed_step_replayed_time(h, report.start_step)) &&
        isequal(time, _fixed_step_replayed_time(h, step)) ||
        throw(ArgumentError("adaptive Maxwell subcycle report differs from its inner clock"))
    energies =
        (report.current_work, report.roundoff_work, report.modified_before, report.modified_after)
    # The strict CFL bound makes the modified field energy nonnegative at both ends.
    all(isfinite, energies) &&
        report.modified_before >= 0 &&
        report.modified_after >= 0 &&
        report.modified_after == modified &&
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
    model::AdaptiveMaxwellSourced{T},
    dt::Real,
    current::Union{Nothing,AdaptiveYeeCurrent} = nothing,
) where {T}
    _ams_acquire(model)
    try
        field = model._field
        _ams_storage(model)
        tau = _amv_duration(field, dt)
        _ams_work(field.step, model.last_current_work)
        _ams_material_phase(model)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        charge = _ams_charge(field.topology, model._charge)
        after, impulse = _ams_transition(model, charge, current)
        if iszero(tau)
            (impulse === nothing || all(iszero, impulse)) || throw(
                ArgumentError("zero duration cannot apply a nonzero adaptive Maxwell impulse"),
            )
            return model
        end
        clock = _amv_positive_clock(field, tau::T)
        material_charge = _ams_material_charge(model._material)
        candidate, material_after, receipt =
            _ams_field_candidate(model, tau, e, b, charge, after, impulse, material_charge, clock)
        regrid = _ams_next_regrid_phase(model)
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
        model._regrid = regrid
        return model
    finally
        _amv_release(model)
    end
end

step!(
    model::AdaptiveMaxwellSourced,
    dt::Real,
    current::Union{Nothing,AdaptiveYeeCurrent} = nothing,
) = step_maxwell!(model, dt, current)

function _ams_substep(model, h, e, b, charge, material_charge, current, clock; retain_material)
    after, impulse = _ams_transition(model, charge, current)
    candidate, material_after, receipt = _ams_field_candidate(
        model,
        h,
        e,
        b,
        charge,
        after,
        impulse,
        material_charge,
        clock;
        retain_material,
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
    model::AdaptiveMaxwellSourced{T},
    dt::Real,
    currents::AbstractVector{<:AdaptiveYeeCurrent},
) where {T}
    _ams_acquire(model)
    try
        field = model._field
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
            model,
            h,
            e,
            b,
            charge,
            material_charge,
            currents[1],
            clock;
            retain_material = false,
        )
        material_work === nothing || (material_work[1] = candidate.joule_work)
        before = candidate.modified_before
        work, roundoff = candidate.current_work, candidate.roundoff_work
        for i = 2:count
            clock = _validated_step_clock(candidate.time::T, candidate.step, h::T)
            charge, material_charge, candidate, receipt = _ams_substep(
                model,
                h,
                candidate.electric_stored,
                candidate.magnetic_stored,
                charge,
                material_charge,
                currents[i],
                clock;
                retain_material = i == count,
            )
            material_work === nothing || (material_work[i] = candidate.joule_work)
            work += candidate.current_work
            roundoff += candidate.roundoff_work
        end
        report = _ams_subcycle_report(
            field,
            duration,
            count,
            work,
            roundoff,
            before,
            candidate.modified_after,
        )
        _ams_validate_subcycle(report, candidate.time, candidate.step, h, candidate.modified_after)
        material_work === nothing ||
            _ams_material_phase(candidate.step, report, material_charge, receipt, material_work)
        regrid = _ams_next_regrid_phase(model)
        _amv_publish!(
            field,
            candidate.electric,
            candidate.magnetic,
            candidate.time,
            candidate.step,
            h,
            candidate.roundoff_work,
        )
        _ams_publish_charge!(model, charge, candidate.current_work, report)
        _ams_publish_material!(model._material, material_charge, receipt, material_work)
        model._regrid = regrid
        return model
    finally
        _amv_release(model)
    end
end

step!(model::AdaptiveMaxwellSourced, dt::Real, currents::AbstractVector{<:AdaptiveYeeCurrent}) =
    step_maxwell!(model, dt, currents)

"""Show synchronized fields, prescribed charge, bulk Gauss defect and signed current work."""
function adaptive_maxwell_diagnostics(model::AdaptiveMaxwellSourced)
    _ams_acquire(model)
    try
        return _ams_diagnostics_locked(model)
    finally
        _amv_release(model)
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
        joule_work =
            material.last_step === nothing ? zero(_CompositeQ) : material.last_step.joule_work
        interval_work = material.subcycle_work
        group_work = interval_work === nothing ? nothing : sum(interval_work)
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
    regrid = model._regrid
    if regrid !== nothing
        out = merge(
            out,
            (
                regrid_count = regrid.count,
                mesh_work = deepcopy(regrid.work),
                last_regrid = deepcopy(regrid.last),
            ),
        )
    end
    physical_energy = _ams_validate_regrid_endpoint(model, diagnostic.modified_energy)
    report === nothing && return out
    _ams_validate_subcycle(report, field.time, field.step, field.last_dt, physical_energy)
    return merge(out, (; last_subcycle = deepcopy(report)))
end

_ams_transfer_profile(::Nothing, matches) = nothing

function _ams_transfer_profile(values::Vector{C}, matches) where {C}
    mapped = Vector{C}(undef, length(matches))
    for (i, sources) in enumerate(matches)
        value = values[first(sources)]
        all(j -> values[j] == value, sources) ||
            throw(ArgumentError("adaptive Maxwell regrid would merge distinct material regions"))
        mapped[i] = value
    end
    return mapped
end

function _ams_regrid_model(model, old_mesh, new_mesh, topology)
    field, material = model._field, model._material
    e = field._hodge.electric.scales
    inverse_mu = field._hodge.magnetic.scales
    mu = _amv_reciprocal_profile(inverse_mu)
    sigma = material === nothing ? nothing : material.conductivity
    coefficients = (e, mu, sigma)
    mapped = if any(!isnothing, coefficients)
        matches = [
            _camr_query(old_mesh, new_mesh.lower[i], new_mesh.upper[i]) for
            i in eachindex(new_mesh.addresses)
        ]
        any(isempty, matches) &&
            throw(ArgumentError("adaptive Maxwell regrid leaf has no physical material source"))
        map(values -> _ams_transfer_profile(values, matches), coefficients)
    else
        coefficients
    end
    return AdaptiveMaxwellSourced(
        topology;
        c = field.c,
        permittivity = mapped[1],
        permeability = mapped[2],
        conductivity = mapped[3],
    )
end

function _ams_wall_stratum(point, lengths, periodic)
    return ntuple(3) do d
        periodic[d] && return 0
        return iszero(point[d]) ? -1 : Int(point[d] == lengths[d])
    end
end

function _ams_regrid_charge!(next, next_coupling, model; transfer_prescribed = true)
    old = model._field.topology
    new = next._field.topology
    lengths = map(_exact_rational, old.L)
    ids = Dict(point => i for (i, point) in enumerate(new.vertices))
    old_material = _ams_material_charge(model._material)
    material = _ams_material_charge(next._material)
    z = zero(_CompositeQ)
    function deposit!(id, weight, prescribed, conducted)
        next._charge[id] += prescribed * weight
        material === nothing || (material[id] += conducted * weight)
        return nothing
    end
    for (i, point) in enumerate(old.vertices)
        # EMPIC redeposits its physical source on the destination basis.
        prescribed = transfer_prescribed ? model._charge[i] : z
        conducted = old_material === nothing ? z : old_material[i]
        iszero(prescribed) && iszero(conducted) && continue
        id = get(ids, point, 0)
        if !iszero(id)
            deposit!(id, one(_CompositeQ), prescribed, conducted)
            continue
        end
        region = _ams_wall_stratum(point, lengths, old.periodic_axes)
        tet, barycentric = _ayc_point_tetrahedron(next_coupling, point; wall_trace = true)
        for (row, coefficient) in zip(tet.nodal, barycentric)
            iszero(coefficient) && continue
            for (id, share) in row
                iszero(share) && continue
                _ams_wall_stratum(new.vertices[id], lengths, new.periodic_axes) == region || throw(
                    ArgumentError(
                        "adaptive Maxwell regrid would move charge across PEC wall strata",
                    ),
                )
                deposit!(id, coefficient * share, prescribed, conducted)
            end
        end
    end
    !transfer_prescribed ||
        sum(next._charge) == sum(model._charge) ||
        throw(ArgumentError("adaptive Maxwell regrid changed a free charge inventory"))
    if material === nothing
        old_material === nothing ||
            throw(ArgumentError("adaptive Maxwell regrid dropped its material charge"))
    elseif old_material === nothing || sum(material) != sum(old_material)
        throw(ArgumentError("adaptive Maxwell regrid changed its material charge inventory"))
    end
    return nothing
end

function _ams_stored_modified_energy(field)
    e, b = _amv_fields(field, field.electric, field.magnetic)
    curl = adaptive_yee_curl(field.topology, e)
    return _amv_energies(field, e, b, curl, _exact_rational(field.last_dt)).modified
end

function _ams_validate_regrid_endpoint(model, modified)
    history = model._regrid
    history === nothing && return modified
    step = model._field.step
    pending = history.physical !== nothing
    work = history.work
    report = history.last
    history.count > 0 &&
        isfinite(work) &&
        all(
            x -> isfinite(x) && x >= 0,
            (
                report.field_before,
                report.field_transferred,
                report.field_corrected,
                report.field_after,
            ),
        ) &&
        report.step >= 0 &&
        report.step <= step &&
        report.before_refinements != report.after_refinements &&
        isequal(report.time, _fixed_step_replayed_time(model._field.last_dt, report.step)) &&
        pending == (report.step == step) &&
        pending == !isempty(history.meshes) &&
        history.count >= length(history.meshes) &&
        (!iszero(step) || history.count == length(history.meshes)) ||
        throw(ArgumentError("adaptive Maxwell regrid history differs from its phase"))
    if pending
        modified == report.field_after &&
            last(history.meshes) == report.after_refinements &&
            isfinite(history.physical_energy) &&
            history.physical_energy >= 0 &&
            (length(history.meshes) != history.count || work == modified - history.physical_energy) ||
            throw(ArgumentError("adaptive Maxwell regrid work does not match the current fields"))
        return history.physical_energy
    end
    # The next physical step drops the transfer chain but keeps the last energy change.
    if history.count == 1 && work != report.field_after - report.field_before
        throw(ArgumentError("adaptive Maxwell mesh work differs from its only regrid"))
    end
    return modified
end

function _ams_next_regrid_phase(model)
    history = model._regrid
    (history === nothing || history.physical === nothing) && return history
    return _AdaptiveMaxwellRegridHistory(
        history.count,
        history.work,
        history.last,
        nothing,
        Tuple[],
        zero(_CompositeQ),
    )
end

function _ams_adopt!(model, next)
    model._field, model._charge, model._material = next._field, next._charge, next._material
    model.last_current_work, model._last_subcycle = next.last_current_work, next._last_subcycle
    model._regrid = next._regrid
    return model
end

"""
    regrid!(model::AdaptiveMaxwellSourced, mesh::CartesianAMRHierarchy{3})

Transfer a completed state to a dyadic mesh with the same domain and boundary
axes. New leaves inherit their physical material coefficients. A coarsening
must preserve distinct material regions and the PEC strata of nonzero free
charge. The original material and source work stays tied to the physical
step. Mesh work records the separate field-energy change from regridding.
"""
function regrid!(model::AdaptiveMaxwellSourced{T}, mesh::CartesianAMRHierarchy{3,T}) where {T}
    _ams_acquire(model)
    try
        return _ams_regrid_locked!(model, mesh)
    finally
        _amv_release(model)
    end
end

function _ams_leaf_energy_density(model)
    field = model._field
    _ams_storage(model)
    e, b = _amv_fields(field, field.electric, field.magnetic)
    hodge = field._hodge
    volumes = field.topology.cell_volumes
    density = Vector{_CompositeQ}(undef, length(volumes))
    for leaf in eachindex(volumes)
        energy =
            _ayh_leaf_square(hodge.electric, e, leaf) +
            field._speed_squared * _ayh_leaf_square(hodge.magnetic, b, leaf)
        energy >= 0 || throw(ArgumentError("adaptive Maxwell leaf energy must be nonnegative"))
        density[leaf] = energy / (2 * volumes[leaf])
    end
    return density
end

"""
    adaptive_maxwell_leaf_energy_density(model::AdaptiveMaxwellSourced)

Return exact detached physical electric plus magnetic energy per unit volume
in canonical leaf order. Contributions use the same constitutive Hodge as
the field solve. This indicator excludes the time discretization correction
and does not update the state.
"""
function adaptive_maxwell_leaf_energy_density(model::AdaptiveMaxwellSourced)
    _ams_acquire(model)
    try
        return _ams_leaf_energy_density(model)
    finally
        _amv_release(model)
    end
end

"""
    adapt!(model::AdaptiveMaxwellSourced; refine_threshold, coarsen_threshold,
           max_level, buffer=0, max_leaves=nothing)

Refine leaves with physical field energy density above `refine_threshold`.
Coarsen complete sibling groups when all are at or below `coarsen_threshold`
and share the same material. Each call changes one tagged level at a time,
plus the optional same-level buffer and 2:1 balance closure. Phase, charge,
mesh work and stability use the same transaction as `regrid!`. The accepted
field interval must still fit the refined mesh's CFL limit.
"""
function adapt!(
    model::AdaptiveMaxwellSourced{T};
    refine_threshold::Real,
    coarsen_threshold::Real,
    max_level::Integer,
    buffer::Integer = 0,
    max_leaves::Union{Nothing,Integer} = nothing,
) where {T}
    _ams_acquire(model)
    try
        high = _require_finite_nonnegative_real(
            "adaptive Maxwell refine threshold",
            refine_threshold,
            T,
        )
        low = _require_finite_nonnegative_real(
            "adaptive Maxwell coarsen threshold",
            coarsen_threshold,
            T,
        )
        iszero(refine_threshold) == iszero(high) && iszero(coarsen_threshold) == iszero(low) ||
            throw(ArgumentError("adaptive Maxwell nonzero thresholds must survive grid conversion"))
        (low < high || iszero(high) && iszero(low)) || throw(
            ArgumentError("adaptive Maxwell coarsen threshold must be below the refine threshold"),
        )
        field = model._field
        _amv_phase(field, field.time, field.step, field.last_dt, field.last_roundoff_work)
        topology = field.topology
        depth = maximum(first, topology.addresses)
        depth <= max_level <= typemax(Int) && 0 <= buffer <= typemax(Int) ||
            throw(ArgumentError("adaptive Maxwell level or buffer is outside the admitted range"))
        limit, margin = Int(max_level), Int(buffer)
        mesh = _ayt_topology_mesh(topology)
        isequal(mesh.addresses, topology.addresses) ||
            throw(ArgumentError("adaptive Maxwell topology and leaf energy ordering differ"))
        denominators = _aca_denominators(mesh.nbase, limit)
        base_count = foldl(Base.checked_mul, mesh.nbase; init = 1)
        cap = if max_leaves === nothing
            nothing
        else
            base_count <= max_leaves <= typemax(Int) || throw(
                ArgumentError("adaptive Maxwell leaf limit must cover the base mesh and fit Int"),
            )
            # In 3D one split replaces a leaf with its eight children.
            div(Int(max_leaves) - base_count, 7)
        end
        density = _ams_leaf_energy_density(model)
        high_exact, low_exact = _exact_rational(high), _exact_rational(low)
        hodge = field._hodge
        sigma = model._material === nothing ? nothing : model._material.conductivity
        materials = (hodge.electric.scales, hodge.magnetic.scales, sigma)
        refined = Set{eltype(mesh.addresses)}(mesh.refinements)
        for address in mesh.refinements
            children = _camr_children(address)
            all(child -> haskey(mesh.leaf_index, child), children) || continue
            indices = map(child -> mesh.leaf_index[child], children)
            all(i -> density[i] <= low_exact, indices) || continue
            same_material = all(materials) do profile
                profile === nothing || all(i -> profile[i] == profile[first(indices)], indices)
            end
            same_material && delete!(refined, address)
        end
        tags = [
            address for (address, value) in zip(mesh.addresses, density) if
            first(address) < limit && value > high_exact
        ]
        _aca_buffer_tags!(refined, mesh, tags, denominators, margin; cap)
        _aca_balance!(refined, mesh, denominators, limit; cap)
        proposal = Tuple(sort!(collect(refined)))
        isequal(proposal, mesh.refinements) && return model
        return _ams_regrid_locked!(model, _camr_rebuild(mesh, proposal))
    finally
        _amv_release(model)
    end
end

function _ams_regrid_locked!(model::AdaptiveMaxwellSourced{T}, mesh) where {T}
    field = model._field
    topology = field.topology
    mesh.nbase == topology.nbase &&
        isequal(mesh.L, topology.L) &&
        mesh.periodic_axes == topology.periodic_axes &&
        !any(mesh.neumann_axes) || throw(
        ArgumentError("adaptive Maxwell regrid must preserve domain and PEC or periodic axes"),
    )
    _ams_storage(model)
    _amv_phase(field, field.time, field.step, field.last_dt, field.last_roundoff_work)
    _ams_work(field.step, model.last_current_work)
    _ams_material_phase(model)
    _ams_charge(topology, model._charge)
    old_e, old_b = _amv_fields(field, field.electric, field.magnetic)
    _camr_validate(mesh)
    isequal(mesh.addresses, topology.addresses) && return model
    old_mesh = _ayt_topology_mesh(topology)
    legacy_numbering = topology.legacy_numbering
    before = AdaptiveYeeCoupling(old_mesh; legacy_numbering)
    after = AdaptiveYeeCoupling(mesh; legacy_numbering)
    canonical = before.topology
    _ams_same_topology(canonical, topology) &&
        canonical.cell_faces == topology.cell_faces &&
        length(canonical.faces) == length(topology.faces) ||
        throw(ArgumentError("adaptive Maxwell topology differs from its canonical field transfer"))
    same_faces = all(zip(canonical.faces, topology.faces)) do (a, b)
        (a.axis, a.lower, a.upper, a.cells, a.edges) == (b.axis, b.lower, b.upper, b.cells, b.edges)
    end
    same_faces ||
        throw(ArgumentError("adaptive Maxwell face order differs from canonical transfer"))
    next = _ams_regrid_model(model, old_mesh, mesh, after.topology)
    destination = next._field
    _amv_phase(destination, field.time, field.step, field.last_dt, field.last_roundoff_work)
    _ams_regrid_charge!(next, after, model)

    h = _exact_rational(field.last_dt)
    old_curl = adaptive_yee_curl(topology, old_e)
    field_before = _amv_energies(field, old_e, old_b, old_curl, h).modified
    physical_energy = _ams_validate_regrid_endpoint(model, field_before)
    subcycle = model._last_subcycle
    subcycle === nothing ||
        _ams_validate_subcycle(subcycle, field.time, field.step, field.last_dt, physical_energy)
    e, b, curl = _ayc_transfer_fields(before, after, old_e, old_b, old_curl)
    adaptive_yee_curl(after.topology, e) == curl ||
        throw(ArgumentError("adaptive Maxwell electric transfer does not commute with curl"))
    _ayc_verify_divergence_transfer(before, after, old_b, b)
    _amv_magnetic_periods(after.topology, b) == _amv_magnetic_periods(topology, old_b) ||
        throw(ArgumentError("adaptive Maxwell magnetic transfer changed its seam flux"))
    _amv_pec(destination._hodge, e, b)

    charge = next._material === nothing ? next._charge : next._charge + next._material.charge
    represented = _amv_electric_charge(destination, _ayh_apply(destination._hodge.electric, e))
    corrected = e + _ams_gauss_electric(destination, charge - represented)
    adaptive_yee_curl(after.topology, corrected) == curl ||
        throw(ArgumentError("adaptive Maxwell Gauss correction changed the transferred curl"))
    _amv_pec(destination._hodge, corrected, b)
    electric, magnetic = _amv_materialize(T, corrected), _amv_materialize(T, b)
    stored_e, stored_b = _amv_fields(destination, electric, magnetic)
    stored_curl = adaptive_yee_curl(after.topology, stored_e)
    transferred = _amv_energies(destination, e, b, curl, h)
    corrected_energy =
        transferred.modified - transferred.electric +
        _ayh_square(destination._hodge.electric, corrected) / 2
    report = _AdaptiveMaxwellRegridReport(
        field.time,
        field.step,
        old_mesh.refinements,
        mesh.refinements,
        field_before,
        transferred.modified,
        corrected_energy,
        _amv_energies(destination, stored_e, stored_b, stored_curl, h).modified,
    )

    history = model._regrid
    count = history === nothing ? 1 : Base.checked_add(history.count, 1)
    prior_work = history === nothing ? zero(_CompositeQ) : history.work
    recorded = history !== nothing && history.physical !== nothing
    physical = recorded ? history.physical : _ams_fixed_checkpoint_snapshot(model)
    meshes = recorded ? Tuple[history.meshes..., mesh.refinements] : Tuple[mesh.refinements]
    work = prior_work + report.field_after - field_before
    next._regrid =
        _AdaptiveMaxwellRegridHistory(count, work, report, physical, meshes, physical_energy)
    if next._material !== nothing
        next._material.last_step = model._material.last_step
        next._material.subcycle_work = model._material.subcycle_work
    end
    next.last_current_work, next._last_subcycle = model.last_current_work, subcycle
    _amv_publish!(
        destination,
        electric,
        magnetic,
        field.time,
        field.step,
        field.last_dt,
        field.last_roundoff_work,
    )
    _ams_validate_regrid_endpoint(next, report.field_after)
    return _ams_adopt!(model, next)
end
